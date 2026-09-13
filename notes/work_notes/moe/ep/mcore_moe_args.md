# MCore MoE：CLI 选项 ↔ TransformerConfig ↔ 功能对照

> 对照来源：
> - 笔记 [`mcore_moe.md`](./mcore_moe.md)（论文 *Scalable Training of Mixture-of-Experts Models with Megatron Core*）
> - `megatron/training/arguments.py`
> - `megatron/core/transformer/transformer_config.py`
> - `megatron/core/model_parallel_config.py`
> - 官方 `megatron/core/transformer/moe/README.md`
>
> 目标：把论文里的技术点落到 **可开关的 CLI** 和 **MCore 配置字段**，并标出默认值、约束、互斥。

## 0. 代码版本（本文对照的仓库快照）

本文读的是本地 NVIDIA 官方 Megatron-LM 的 **`main` 分支**，不是某个已发布 tag，也不是 `dev`。

| 项 | 值 |
|---|---|
| 路径 | `/home/cailun/codes/deep_learning/mlsys/megatron_codes/Megatron-LM` |
| Remote | `https://github.com/NVIDIA/Megatron-LM` |
| 分支 | `main`（与 `origin/main` 对齐） |
| Commit | `b1fe7599e18a213292600177ad7ff290a1127160` |
| 提交 | 2026-09-05，`Update copy-pr-bot.yaml [skip ci]` |
| 包版本 | `megatron/core/package_info.py` → **MCore `0.20.0`**（开发中） |
| README badge | 仓库 README 仍标最新 release **0.19.0** |
| `git describe` | `core_v0.14.0rc6-2755-gb1fe7599e` |

**不要把 `git describe` 当成 0.14。** 这份 clone 里本地最新 tag 还停在 `core_v0.14.0rc6`，其后大约 2755 个 commit 没有打进本地 tag。以 `package_info.py` 的 **0.20.0** 和上面的 commit 为准。

未使用的邻近引用：

- 同仓库 `dev`：`1ff25ca7e`（2026-09-05，稍晚于本次 `main`）
- 论文评测快照：Megatron-Core **v0.16**（比这份 `main` 旧）

---

## 1. 配置是怎么串起来的

MCore 的 MoE 选项不是只写在 `arguments.py` 的 `_add_moe_args()` 里。真正的结构是两层：

```
CLI (--foo-bar)
    ↓ ArgumentGroupFactory / 手工 add_argument
args.Namespace  (megatron/training/arguments.py)
    ↓ core_transformer_config_from_args()
TransformerConfig  (继承 ModelParallelConfig)
    ↓ MoELayer / TopKRouter / TokenDispatcher / Experts
运行时行为
```

### 1.1 两套入口

| 入口 | 位置 | 作用 |
|---|---|---|
| **自动生成** | `ArgumentGroupFactory(TransformerConfig)`，在 `_add_network_size_args()` | 绝大多数 `TransformerConfig` / `ModelParallelConfig` 字段变成 `--kebab-case` CLI |
| **手工补充** | `_add_moe_args()`、`_add_distributed_args()`、`_add_experimental_args()` | 特殊类型、改名、训练专用、不进 config 的开关 |

手工 MoE 组其实很少，只有：

```text
--num-experts
--moe-layer-freq
--moe-use-upcycling
--moe-router-load-balancing-type
--moe-aux-loss-coeff
--moe-upcycling-granularity
```

其余 `--moe-*`、`--expert-*`、`--overlap-moe-*`、`--recompute-*`、`--cuda-graph-*` 几乎都是从 dataclass 自动长出来的。

### 1.2 命名规则

| CLI | args | TransformerConfig |
|---|---|---|
| `--moe-router-topk` | `args.moe_router_topk` | `config.moe_router_topk` |
| `--expert-model-parallel-size` | `args.expert_model_parallel_size` | `config.expert_model_parallel_size` |
| `--num-experts` | `args.num_experts` | **`config.num_moe_experts`**（唯一改名） |
| `--fp8-format` | `args.fp8` | `config.fp8`（`argparse_meta` 改了 flag 名） |
| `--fp8-param-gather` | `args.fp8_param_gather` | **`config.fp8_param`** |
| `--expert-tensor-parallel-num-weight-shards` | 同名 | 推导出内部字段 `expert_gtp_weight_remat_size`（无 CLI） |

`core_transformer_config_from_args()` 的核心逻辑：

1. 按 `TransformerConfig` 字段名，从 `args` 同名属性拷贝。
2. 再做若干强制映射，其中 MoE 相关只有一句：
   `kw_args['num_moe_experts'] = args.num_experts`。

因此：**论文/笔记里的功能，优先去 `TransformerConfig` 找字段；CLI 默认就是把下划线换成连字符。**

### 1.3 不会自动生成 CLI 的字段（exclude）

`arguments.py` 里有一份 `exclude`，MoE 相关包括：

| Config 字段 | 原因 | 实际入口 |
|---|---|---|
| `num_moe_experts` | 与 `--num-experts` 同义，避免双 flag | `_add_moe_args` |
| `moe_layer_freq` | 自定义 parser `moe_freq_type` | `_add_moe_args` |
| `moe_router_load_balancing_type` | `nargs='+'` 列表 | `_add_moe_args` |
| `moe_aux_loss_coeff` | `nargs='+'` 列表 | `_add_moe_args` |
| `moe_token_dropping` | 当前不支持，必须保持 False | 无 CLI |
| `moe_router_topk_limited_devices` | 已废弃 | 用 `--moe-router-num-groups` + `--moe-router-group-topk` |
| `expert_gtp_weight_remat_size` | 内部推导 | `--expert-tensor-parallel-num-weight-shards` |
| `moe_grad_scale_func` | callable，不能走 CLI | 代码注入 |

---

## 2. 架构总览：四阶段流水线对应哪些开关

论文第 2 章的 MoE 前向四阶段，和代码组件、关键开关一一对应：

```
输入 [B×S, H]
    ↓
[Route]   TopKRouter          --moe-router-* / --moe-aux-loss-* / --moe-z-loss-*
    ↓
[Dispatch] Token Dispatcher   --moe-token-dispatcher-type / --moe-flex-dispatcher-backend
    ↓
[Compute]  Experts (GroupedGEMM) --moe-grouped-gemm / --moe-ffn-hidden-size / Shared Expert
    ↓
[Combine]  Unpermute + 加权合并 --moe-permute-fusion / --moe-apply-probs-on-input
    ↓
输出 [B×S, H]
```

| 阶段 | 默认实现 | 论文说法 | 主要开关 |
|---|---|---|---|
| Route | `TopKRouter` | Softmax / Sigmoid + Top-k | `--moe-router-score-function`、`--moe-router-topk`、`--moe-router-dtype` |
| Dispatch | `allgather`（默认，简单但吃显存） | AllGather / All-to-All / Flex(DeepEP/HybridEP) | `--moe-token-dispatcher-type` |
| Compute | SequentialMLP（未开 grouped gemm 时） | TEGroupedMLP 一次 Grouped GEMM | `--moe-grouped-gemm` |
| Combine | 与 dispatcher 对称 | Unpermute + 加权；Shared Expert 在此叠加 | `--moe-shared-expert-*` |

---

## 3. 并行折叠（第 3 章）

论文：**Attention 用 `TP × CP × DP × PP`，MoE 用 `ETP × EP × EDP × PP`，只要求 PP 一致。**

### 3.1 维度对照

| 论文维度 | CLI | Config 字段 | 默认 | 作用层 |
|---|---|---|---|---|
| TP | `--tensor-model-parallel-size` | `tensor_model_parallel_size` | 1 | Attention（以及未单独设 ETP 时的 Expert） |
| CP | `--context-parallel-size` | `context_parallel_size` | 1 | Attention 序列切分 |
| DP | 由 `world_size / (TP×CP×PP)` 推导 | 无独立字段 | — | Attention 数据并行 |
| PP | `--pipeline-model-parallel-size` | `pipeline_model_parallel_size` | 1 | **两套配置必须一致** |
| VPP | `--num-layers-per-virtual-pipeline-stage` 或 `--num-virtual-stages-per-pipeline-rank` | `virtual_pipeline_model_parallel_size` | None | 减 PP bubble |
| **EP** | `--expert-model-parallel-size` | `expert_model_parallel_size` | 1 | MoE 专家分布 |
| **ETP** | `--expert-tensor-parallel-size` | `expert_tensor_parallel_size` | **None → 回落到 TP** | Expert 内部切分 |
| **EDP** | 由 `world_size / (ETP×EP×PP)` 推导 | 无独立字段 | — | 专家副本 / 梯度同步范围 |

关键默认行为（`validate_args` + `ModelParallelConfig.__post_init__`）：

```text
if expert_tensor_parallel_size is None:
    expert_tensor_parallel_size = tensor_model_parallel_size
```

**论文推荐细粒度 MoE 设 `--expert-tensor-parallel-size 1`。** 不设的话，Attention 的高 TP 会原样切碎 Expert，GEMM 变小、通信变差——这正是 Parallel Folding 要避免的。

### 3.2 约束

```text
num_experts % expert_model_parallel_size == 0
expert_model_parallel_size > 1  ⇒  num_experts 必须非空
```

### 3.3 与 Distributed Optimizer / FSDP

| 论文技术 | CLI | 说明 |
|---|---|---|
| Distributed Optimizer + EP | `--use-distributed-optimizer` | 优化器状态只在 **EDP** 组内分片，非本地专家不同步 |
| HSDP（组内分片、组间复制） | `--num-distributed-optimizer-instances` | MoE README 明确用于 MoE Hybrid Shard DP |
| Megatron-FSDP 双 DeviceMesh | `--use-megatron-fsdp` + `--data-parallel-sharding-strategy` | 稠密层走主 mesh，Expert 走 EP×EDP mesh |
| Expert 单独分片策略 | `--expert-data-parallel-sharding-strategy` | 与非专家参数解耦；可选 `no_shard / optim / optim_grads / optim_grads_params` |
| 外层 HSDP | `--outer-dp-sharding-strategy {no_shard,optim}` | 组间复制或只分片优化器状态 |

### 3.4 Expert GTP（权重重物化切分）

| CLI | Config | 说明 |
|---|---|---|
| `--expert-tensor-parallel-num-weight-shards` | `expert_tensor_parallel_num_weight_shards` | 用户面；内部推出 `expert_gtp_weight_remat_size` |
| 无 | `expert_gtp_weight_remat_size` | 内部字段，exclude，不要直接设 |
| `--gtp-expert-remat-nccl-ub` | `gtp_expert_remat_nccl_ub` | EGTP 组的 NCCL symmetric memory |

---

## 4. 内存墙（第 4.1 章）

### 4.1 Memory-Efficient Permutation（零开销）

论文把路由权重乘法从专家输出后移到激活后，反向不必存完整专家输出。

| CLI | Config | 默认 | 对应 |
|---|---|---|---|
| `--moe-apply-probs-on-input` | `moe_apply_probs_on_input` | False | **不是**论文那一招。它把 probs 乘在 **专家输入** 上，且 **只支持 topk=1** |
| （无单独 flag，v0.13 起默认路径） | TEGroupedMLP 激活后乘 probs | — | 论文 4.1.2 的真正实现 |

当前代码里，标准路径已经是「激活后乘 probs」；`--moe-apply-probs-on-input` 是另一条实验路径。

### 4.2 细粒度激活重计算

论文：只重算「显存大、重算便宜」的子模块（MLA up-proj、SwiGLU、LayerNorm）。

| CLI | Config | 默认 |
|---|---|---|
| `--recompute-granularity selective` | `recompute_granularity` | None |
| `--recompute-modules mla_up_proj layernorm moe_act ...` | `recompute_modules` | `["core_attn"]` |
| `--moe-layer-recompute` | `moe_layer_recompute` | False，**已废弃** |

`--moe-layer-recompute` 会被改写成：

```text
recompute_granularity = "selective"
recompute_modules.append("moe")
```

`recompute_modules` 可选值：

| 模块 | 机制 | 论文/笔记对应 |
|---|---|---|
| `mla_up_proj` | output-discarding | MLA Up-Projection，DeepSeek-V3 约 30.4 GB |
| `moe_act` | output-discarding | SwiGLU/激活，约 3.8 GB；**要求 `--moe-grouped-gemm`** |
| `layernorm` | output-discarding | LayerNorm，约 8.2 GB |
| `mlp` | 标准 checkpoint | 稠密 MLP（DeepSeek 前几层） |
| `moe` | 标准 checkpoint | 整层 MoE；与 EP A2A overlap **互斥** |
| `shared_experts` | 标准 checkpoint | 与 `--moe-shared-expert-overlap` **互斥** |
| `core_attn` | 标准 checkpoint | 长文本时论文建议 **不要** 重算 Attention |

FP8 下 `moe_act` / `layernorm` 重算需要 TE ≥ 2.6，且不能用 `delayed` recipe。

### 4.3 细粒度激活 Offloading

| CLI | Config | 默认 |
|---|---|---|
| `--fine-grained-activation-offloading` | `fine_grained_activation_offloading` | False |
| `--offload-modules expert_fc1 moe_act ...` | `offload_modules` | `[]` |
| `--min-offloaded-tensor-size` | `min_offloaded_tensor_size` | 1,048,576 |
| `--activation-offload-fraction` | `activation_offload_fraction` | 1.0 |
| `--delay-offload-until-cuda-graph` | `delay_offload_until_cuda_graph` | False |
| `--delta-offload-bytes-across-pp-ranks` | `delta_offload_bytes_across_pp_ranks` | 0 |
| `--fine-grained-offloading-max-inflight-offloads` | `fine_grained_offloading_max_inflight_offloads` | None |

`offload_modules` 可选：`attn_norm`、`qkv_linear`、`core_attn`、`attn_proj`、`mlp_norm`、`expert_fc1`、`moe_act`、`fused_group_mlp`、`gdp_qkv`。

约束：

- 必须 `--transformer-impl transformer_engine`
- 不能与粗粒度 `--cpu-offloading` 同时开
- `attn_proj` 必须搭配 `core_attn`
- 与 `moe_paged_stash` 同时开时，offload 列表不能包含专家激活相关模块

粗粒度层 offload（论文对比对象，一般不优先）：

| CLI | 说明 |
|---|---|
| `--cpu-offloading-num-layers N` | 打开 `cpu_offloading`，按层卸载 |

### 4.4 精度感知优化器 + 状态 Offload

| 论文技术 | CLI | Config / 位置 |
|---|---|---|
| Adam 动量/方差降到 BF16/FP8 | `--use-precision-aware-optimizer --exp-avg-dtype bf16 --exp-avg-sq-dtype bf16` | experimental args，不在 TransformerConfig |
| 主权重/主梯度精度 | `--main-params-dtype`、`--main-grads-dtype` | 同上 |
| 优化器状态 CPU offload | `--optimizer-cpu-offload` | 要求同时开 precision-aware optimizer |
| offload 比例 | `--optimizer-offload-fraction` | 默认 1.0 |

### 4.5 Paged Stashing（第 4.3.7，也是内存优化）

论文：各层共享一份 worst-case tmp buffer，实际 token 按 64/page stash。

| CLI | Config | 默认 |
|---|---|---|
| `--moe-paged-stash` | `moe_paged_stash` | False |
| `--moe-paged-stash-page-size` | `moe_paged_stash_page_size` | **64**（与论文一致） |
| `--moe-paged-stash-buffer-size-factor-cuda` | `moe_paged_stash_buffer_size_factor_cuda` | 1.10 |
| `--moe-paged-stash-buffer-size-factor-cpu` | `moe_paged_stash_buffer_size_factor_cpu` | 0.0（0 = 不用 host buffer） |

约束：必须设 `--moe-expert-rank-capacity-factor`；不能与 `cpu_offloading` 同时开。

**ECHO（热门专家弹性克隆）**：论文 4.3.7 有完整描述，当前 `TransformerConfig` / `arguments.py` **没有对应 CLI**。代码库里也搜不到 planner/clone 实现。把它当成论文能力，尚未落地到本仓库开关。

---

## 5. 通信墙（第 4.2 章）

### 5.1 Dispatcher 后端

| 论文后端 | CLI | Config | 适用 |
|---|---|---|---|
| AllGather | `--moe-token-dispatcher-type allgather` | 默认 | EP 小 / 只要 TP、实现简单、显存大 |
| All-to-All | `--moe-token-dispatcher-type alltoall` | | 标准 NCCL，可扩展 |
| DeepEP | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep` | `moe_flex_dispatcher_backend="deepep"` | 跨节点、细粒度 MoE（H100 DeepSeek-V3） |
| HybridEP | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep` | `"hybridep"` | GB200 NVL72 / MNNVL |
| NCCL EP | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend ncclep` | `"ncclep"` | TE `transformer_engine.pytorch.ep` |

废弃别名：

```text
--moe-enable-deepep   →  强制 flex + deepep，并 warning
--moe-deepep-num-sms / --moe-hybridep-num-sms  →  --moe-flex-dispatcher-num-sms
```

| CLI | Config | 说明 |
|---|---|---|
| `--moe-flex-dispatcher-num-sms` | `moe_flex_dispatcher_num_sms` | 通信占用 SM 数，三后端共用 |
| `--moe-hybridep-num-blocks-permute` | `moe_hybridep_num_blocks_permute` | HybridEP permute 线程块 |
| `--moe-hybridep-num-blocks-unpermute` | `moe_hybridep_num_blocks_unpermute` | HybridEP unpermute 线程块 |
| `--moe-hybridep-num-sms-preprocessing` | `moe_hybridep_num_sms_preprocessing` | 默认 108 |
| `--moe-permute-fusion-into-hybridep` | `moe_permute_fusion_into_hybridep` | 把 permute 融进 HybridEP kernel |
| `--moe-hybridep-pad-uneven-dispatch-inputs` | `moe_hybridep_pad_uneven_dispatch_inputs` | 动态 THD packing 时 pad 到组内最大 |
| `--moe-ncclep-zero-copy` | `moe_ncclep_zero_copy` | NCCL symmetric memory 零拷贝；要求 capacity factor + TE op fuser |
| `--moe-dispatch-fwd-dtype {bf16,mxfp8}` | `moe_dispatch_fwd_dtype` | 仅 ncclep：线上量化 dispatch |
| `--moe-combine-bwd-dtype {bf16,mxfp8}` | `moe_combine_bwd_dtype` | 仅 ncclep：反向 combine 线上量化 |

### 5.2 EP A2A Overlap（1F1B FWD-BWD + W/D Split）

论文首选 Merged FWD-BWD（DualPipe 等价）+ W/D Split。

| 论文 | CLI | Config |
|---|---|---|
| 1F1B all-to-all overlap | `--overlap-moe-expert-parallel-comm` | `overlap_moe_expert_parallel_comm` |
| W/D Split（权重梯度延后） | `--delay-wgrad-compute` | `delay_wgrad_compute` |
| Shared Expert 与 dispatch 重叠 | `--moe-shared-expert-overlap` | `moe_shared_expert_overlap` |
| 另一种 wgrad 重叠（与上一组互斥） | `--overlap-dispatch-backward-with-experts-wgrad` | `overlap_dispatch_backward_with_experts_wgrad` |
| overlap 时提前释放 Attention 激活 | `--ep-overlap-early-attn-memory-release` | `ep_overlap_early_attn_memory_release` |
| 1F1B A2A 通信流高优先级 | `--high-priority-a2a-comm-stream` | `high_priority_a2a_comm_stream` |

`--overlap-moe-expert-parallel-comm` 硬约束（`TransformerConfig.__post_init__`）：

```text
torch >= 2.6.0
expert_model_parallel_size > 1
dispatcher ∈ {alltoall, flex}
不能 full recompute，不能把 moe 放进 recompute_modules
必须 bf16 或 fp16
不能同时 --moe-shared-expert-overlap
PP>1 时必须开 VPP
MTP 最多 1 层
CUDA graph 不能 capture moe / mlp（TE 路径）
ncclep 不能同时 offload expert_fc1
```

`--delay-wgrad-compute` 必须搭配 overlap；`--overlap-dispatch-backward-with-experts-wgrad` 与 overlap / delay_wgrad **互斥**。

Hopper 上 overlap 与 TP/CP 对 `CUDA_DEVICE_MAX_CONNECTIONS` 的需求相反（overlap 希望 >1，TP/CP 希望 =1）。Blackwell 不再强制。

### 5.3 其它通信 overlap（非 EP，但调优会一起开）

| 通信 | CLI |
|---|---|
| DP gradient reduce-scatter | `--overlap-grad-reduce` |
| DP param all-gather | `--overlap-param-gather` |
| TP AG/RS | `--tp-comm-overlap`（需 SP） |
| PP P2P | `--overlap-p2p-comm`（VPP 常自动开） |

---

## 6. 计算效率墙（第 4.3 章）

### 6.1 Grouped GEMM 与融合

| 论文 | CLI | Config | 默认 |
|---|---|---|---|
| Grouped GEMM | `--moe-grouped-gemm` | `moe_grouped_gemm` | False |
| CUDA-graph 安全 GroupedTensor | `--moe-use-grouped-tensor` | `moe_use_grouped_tensor` | False；TE op fuser 也会打开 |
| 专家权重合成一个 GroupedTensor | `--moe-single-grouped-weight` | `moe_single_grouped_weight` | False；FSDP 不支持 |
| 专家 bias 合成一个 | `--moe-single-grouped-bias` | `moe_single_grouped_bias` | 需 `add_bias_linear` |
| Permute 融合 | `--moe-permute-fusion` | `moe_permute_fusion` | False；需 TE ≥ 2.1 |
| Router + Aux-Loss 融合 | `--moe-router-fusion` | `moe_router_fusion` | False；需 TE ≥ 2.7 |
| Shared Expert 走 GroupedLinear | `--use-grouped-gemm-for-shared-expert` | `use_grouped_gemm_for_shared_expert` | False |
| GLU block-interleave（实验融合） | `--moe-mlp-glu-interleave-size` | `moe_mlp_glu_interleave_size` | None |

### 6.2 CUDA Graphs

论文：Full Graph 要静态形状（token drop + pad）；Dropless 用 Partial Graph 只捕 Attention / Router / preprocess。

| CLI | Config | 含义 |
|---|---|---|
| `--cuda-graph-impl {none,local,transformer_engine,full_iteration}` | `cuda_graph_impl` | 捕获实现；旧 `--enable-cuda-graph` / `--external-cuda-graph` 会迁移到这里 |
| `--cuda-graph-modules attn moe_router moe_preprocess` | `cuda_graph_modules` | Partial 范围 |
| `--cuda-graph-warmup-steps` | `cuda_graph_warmup_steps` | 默认 3 |
| `--moe-expert-capacity-factor` + `--moe-pad-expert-input-to-capacity` | 见下节 | 把形状做静态，才能把整个 MoE 抓进图 |
| `--moe-pad-experts-for-cuda-graph-inference` | `moe_pad_experts_for_cuda_graph_inference` | 推理 decode：按最大容量 pad，避免 D2H |

`cuda_graph_modules` 取值：

| 值 | 捕获范围 |
|---|---|
| `attn` | `TransformerLayer._forward_attention()` |
| `mlp` | 稠密 `_forward_mlp()` |
| `moe` | 整段 MoE `_forward_mlp()`（动态形状时常抓不住） |
| `moe_router` | 到 `MoELayer.router()`；Shared Expert 未 overlap 时也算进去 |
| `moe_preprocess` | `MoELayer.preprocess()`，必须和 `moe_router` 一起 |
| `mamba` | Mamba 层 |
| 空列表 / 旧值 `full` | 整层 Transformer |

Dropless 生产推荐（与 README / 论文 Partial Graphs 一致）：

```bash
--cuda-graph-impl transformer_engine
--cuda-graph-modules attn moe_router moe_preprocess
```

---

## 7. 低精度（第 5 章）

论文策略：Router / Embedding / LM Head / 主梯度 / 主权重保持高精度；Expert GEMM 走 FP8/FP4。

| 论文方案 | CLI | Config |
|---|---|---|
| Per-tensor FP8 | `--fp8-format e4m3\|hybrid --fp8-recipe tensorwise` | `fp8` + `fp8_recipe` |
| Blockwise FP8（Hopper 推荐，DeepSeek-V3） | `--fp8-format e4m3 --fp8-recipe blockwise` | |
| MXFP8（Blackwell） | `--fp8-format e4m3 --fp8-recipe mxfp8` | |
| NVFP4 | `--fp4-format ... --fp4-recipe ...` | `fp4` / `fp4_recipe`；与 FP8 **互斥** |
| 原生低精度主权重 | `--fp8-param-gather` / `--fp4-param-gather` | `fp8_param` / `fp4_param` |
| MXFP8 复用 grad buf 做 AG | `--reuse-grad-buf-for-mxfp8-param-ag` | 仅 MXFP8 |
| Router 高精度 | `--moe-router-dtype fp32` | `moe_router_dtype`；论文明确建议细粒度 MoE 用 FP32 |
| Routing map padding | `--moe-router-padding-for-quantization` | `moe_router_padding_for_quantization` |
| 旧名 | `--moe-router-padding-for-fp8` | 自动打开上一行；allgather dispatcher 不支持 |

`--fp8-format` 的 argparse 名来自 `argparse_meta`，字段本身叫 `fp8`。

---

## 8. 长文本（第 6 章）

| 论文技术 | CLI | Config |
|---|---|---|
| Context Parallel | `--context-parallel-size` | `context_parallel_size` |
| Hierarchical CP | `--hierarchical-context-parallel-sizes 2 4` + `--cp-comm-type a2a+p2p` | `hierarchical_context_parallel_sizes`、`cp_comm_type` |
| CP 通信类型 | `--cp-comm-type {p2p,all_gather,a2a,a2a+p2p}` | 可 per-layer 列表 |
| 选择性重算（避开 SDPA） | `--recompute-granularity selective --recompute-modules layernorm moe_act mlp` | 不要加 `core_attn` |
| 优化器 offload | `--optimizer-cpu-offload` | |
| THD packed sequence | `--use-varlen-dataset` + `--sequence-packing-scheduler dp_balanced` | `sequence_packing_scheduler` |
| Dynamic-CP / Hybrid CP | `--hybrid-context-parallel --max-seqlen-per-dp-cp-rank N` | `hybrid_context_parallel`、`max_seqlen_per_dp_cp_rank` |

`hybrid_context_parallel` 在 TransformerConfig 的 exclude 里，CLI 由其它配置组提供。论文里的 Dynamic-CP 对应这里的 hybrid CP + packing scheduler：按 micro-batch 实际长度调整 CP 工作划分。

---

## 9. 生产特性（第 7 章）

### 9.1 Router 与负载均衡

| 论文策略 | CLI | Config | 备注 |
|---|---|---|---|
| Aux Loss（GShard / Switch） | `--moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-2` | 默认 type=`aux_loss`，coeff=0.0 | **coeff 默认 0，等于没开** |
| Seq Aux Loss（DeepSeek-V2/V3） | `seq_aux_loss` | | 按 sample 算 |
| Global Aux Loss | `global_aux_loss` | | 按 global batch |
| Sinkhorn | `sinkhorn` | | S-BASE |
| Quantile Balancing | `quantile_balancing` | | 必须 `moe_aux_loss_coeff=0` |
| 无均衡 | `none` | | |
| Aux-Loss-Free（Expert Bias） | `--moe-router-enable-expert-bias --moe-router-bias-update-rate 1e-3` | | **score function 只能是 sigmoid / sqrtsoftplus** |
| QB 的 EMA | `--moe-router-quantile-balancing-ema` | 默认 0（无记忆） | |
| 可组合多种 aux | type 和 coeff 都接受列表 | | |

其它 Router 开关：

| CLI | Config | 默认 | 功能 |
|---|---|---|---|
| `--moe-router-topk` | `moe_router_topk` | 2 | 每 token 选几个专家 |
| `--moe-router-score-function {softmax,sigmoid,sqrtsoftplus}` | `moe_router_score_function` | softmax | DeepSeek-V3 用 sigmoid |
| `--moe-router-pre-softmax` | `moe_router_pre_softmax` | False | True = softmax/sigmoid 在 top-k 前；**topk=1 + softmax 必须开** |
| `--moe-router-topk-scaling-factor` | `moe_router_topk_scaling_factor` | None | 路由分缩放 |
| `--moe-router-num-groups` / `--moe-router-group-topk` | 同名 | None | Device/Node-limited routing（DeepSeek-V2/V3） |
| `--moe-router-dtype {fp32,fp64}` | `moe_router_dtype` | None | 细粒度 MoE 建议 fp32 |
| `--moe-z-loss-coeff` | `moe_z_loss_coeff` | None | z-loss，建议 1e-3 |
| `--moe-input-jitter-eps` | `moe_input_jitter_eps` | None | 输入抖动 |
| `--moe-router-skip-muon` | `moe_router_skip_muon` | False | Router 参数不用 Muon |
| `--moe-router-force-load-balancing` | `moe_router_force_load_balancing` | False | 随机 logits，仅 benchmark |
| `--moe-enable-routing-replay` | `moe_enable_routing_replay` | False | **第 10 章 Router Replay** |
| `--moe-per-layer-logging` | `moe_per_layer_logging` | False | 每层 aux/z-loss |

Device-limited：`--moe-router-num-groups=$EP`。  
Node-limited（DeepSeek-V3）：`--moe-router-num-groups=$EP节点数`。

### 9.2 Token Drop / Capacity

| 论文模式 | CLI | 行为 |
|---|---|---|
| Dropless（默认） | 不设 capacity | 处理全部 token，形状动态 |
| Droppable | `--moe-expert-capacity-factor F` | 超容量丢弃 |
| Drop + Pad（静态形状 / CUDA Graph） | 再加上 `--moe-pad-expert-input-to-capacity` | 每个专家 pad 到容量 |
| 丢弃策略 | `--moe-token-drop-policy {probs,position}` | 默认按概率最低丢 |
| 每 rank 容量（HybridEP drop / ncclep 静态 buffer） | `--moe-expert-rank-capacity-factor` | Paged Stash、ncclep zero-copy 都依赖它 |
| `moe_token_dropping` | 无 CLI | 字段存在但 **当前必须 False** |

### 9.3 Shared Expert

| CLI | Config | 说明 |
|---|---|---|
| `--moe-shared-expert-intermediate-size` | `moe_shared_expert_intermediate_size` | `num_shared × 每个 shared 的 ffn`；None = 无 shared |
| `--moe-shared-expert-gate` | `moe_shared_expert_gate` | 给 shared 加 gate |
| `--moe-shared-expert-overlap` | `moe_shared_expert_overlap` | 与 EP dispatch 重叠；与 EP A2A overlap **互斥** |
| `--use-grouped-gemm-for-shared-expert` | 同名 | TE grouped SwiGLU 融合 |
| `--moe-shared-expert-glu-interleave-size` | 同名 | 配合上一行 |

默认 Shared Expert **在 Router 之前**执行；打开 overlap 或 EP A2A overlap 后改到 Router 之后、routed experts 之前（梯度累加顺序会有微小数值差）。

### 9.4 Latent MoE

| CLI | Config | 说明 |
|---|---|---|
| `--moe-latent-size L` | `moe_latent_size` | Dispatch 前投影到隐空间 \(l\) |
| `--moe-use-norm-before-up-proj` | `moe_use_norm_before_up_proj` | 上投影前做 norm，必须先设 latent size |
| `--gtp-remat-opt-in-modules moe_latent_proj` | `gtp_remat_opt_in_modules` | 隐空间投影也走 GTP 分片 |

### 9.5 Upcycling / 非对称 VPP / MTP / Muon

| 论文 | CLI | 是否进 TransformerConfig |
|---|---|---|
| Dense→MoE Upcycling | `--moe-use-upcycling --save PATH --load DENSE_CKPT` | **否**，训练脚本行为 |
| 细粒度 upcycling | `--moe-upcycling-granularity N` | **否**；N=1 为默认复制 MLP |
| 灵活非对称 VPP | `--pipeline-model-parallel-layout "E\|(t\|)*3,m\|m\|\|L"` | `pipeline_model_parallel_layout`（手工 flag，类型特殊） |
| Hybrid 层型 + fVPP | `--hybrid-layer-pattern "M-M-\|M-M*-/MM"` | `E`=MoE，`\|`=PP 边界，`/`=MTP |
| MTP | `--mtp-num-layers 1 --mtp-loss-scaling-factor 0.1` | `mtp_num_layers` 等 |
| 重复使用同一 MTP 层 | `--mtp-use-repeated-layer` | |
| Muon | `--optimizer muon --use-distributed-optimizer` | 优化器，不在 TransformerConfig |
| Router 不用 Muon | `--moe-router-skip-muon` | 在 TransformerConfig |

分布式检查点本身不需要 MoE 专用 flag：`--ckpt-format torch_dist --auto-detect-ckpt-format`，加载时可改 TP/PP/EP/DP。

### 9.6 结构：专家数、层型、宽度

| CLI | Config | 默认 | 说明 |
|---|---|---|---|
| `--num-experts` | `num_moe_experts` | None（非 MoE） | 0 会被改成 None |
| `--moe-ffn-hidden-size` | `moe_ffn_hidden_size` | 回落到 `--ffn-hidden-size` | 专家 MLP 中间维 |
| `--moe-layer-freq` | `moe_layer_freq` | 1 | 整数 N = 每 N 层一个 MoE；或 `"([0]+[1]*23)"` 这种 list 表达式 |

DeepSeek-V3 典型：第一层 dense，后面全 MoE → `--moe-layer-freq "([0]+[1]*23)"`（层数要对齐）。

---

## 10. RL 后训练（第 10 章）

| 论文 | CLI / Config | 说明 |
|---|---|---|
| Router Replay | `--moe-enable-routing-replay` | 推理 RECORD，训练 REPLAY，消 off-policy 路由漂移 |
| Optimizer Offload（给推理腾显存） | `--optimizer-cpu-offload`；RL 还有 `--rl-offload-optimizer-during-inference` | 训练脚本侧 |
| Packed Sequence + 蛇形调度 | `--use-varlen-dataset --sequence-packing-scheduler dp_balanced` | Attention 成本感知的 packing |
| Dynamic-CP | `--hybrid-context-parallel` | |
| FP16 + loss scale | `--fp16 --loss-scale ...` | PPO 等算法的数值路径 |
| 推理 EP/ETP 可与训练不同 | `--rl-inference-expert-model-parallel-size` 等 | 只影响推理引擎 |

Megatron-Bridge（HF↔Megatron 权重）不在这两个文件里，是独立组件。

---

## 11. 按论文章节的速查总表

| 章节 | 技术 | 推荐 CLI（最小集合） |
|---|---|---|
| 2 架构 | 打开 MoE | `--num-experts 256 --moe-router-topk 8 --moe-ffn-hidden-size ...` |
| 2 Router 精度 | FP32 路由 | `--moe-router-dtype fp32` |
| 3 Folding | 解耦 ETP | `--expert-model-parallel-size 64 --expert-tensor-parallel-size 1` |
| 3 Folding | DistOpt | `--use-distributed-optimizer --overlap-param-gather --overlap-grad-reduce` |
| 4.1 内存 | 选择性重算 | `--recompute-granularity selective --recompute-modules mla_up_proj layernorm moe_act` |
| 4.1 内存 | 细粒度 offload | `--fine-grained-activation-offloading --offload-modules expert_fc1 moe_act` |
| 4.1 内存 | 优化器 | `--use-precision-aware-optimizer --exp-avg-dtype bf16 --optimizer-cpu-offload` |
| 4.1 内存 | Paged Stash | `--moe-paged-stash --moe-expert-rank-capacity-factor ...` |
| 4.2 通信 | DeepEP | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep` |
| 4.2 通信 | HybridEP | `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend hybridep` |
| 4.2 通信 | 1F1B overlap | `--overlap-moe-expert-parallel-comm --delay-wgrad-compute` |
| 4.2 通信 | Shared overlap | `--moe-shared-expert-overlap`（不要和上一行一起开） |
| 4.3 计算 | GroupedGEMM + 融合 | `--moe-grouped-gemm --moe-router-fusion --moe-permute-fusion` |
| 4.3 计算 | Partial CUDA Graph | `--cuda-graph-impl transformer_engine --cuda-graph-modules attn moe_router moe_preprocess` |
| 5 精度 | Hopper blockwise | `--fp8-format e4m3 --fp8-recipe blockwise --fp8-param-gather --moe-router-padding-for-quantization` |
| 5 精度 | Blackwell MXFP8 | `--fp8-format e4m3 --fp8-recipe mxfp8 --moe-router-padding-for-quantization --fp8-param-gather --reuse-grad-buf-for-mxfp8-param-ag` |
| 6 长文本 | CP + 不重算 Attn | `--context-parallel-size 4 --cp-comm-type p2p` 或 `a2a+p2p` |
| 6 长文本 | Dynamic-CP | `--hybrid-context-parallel --max-seqlen-per-dp-cp-rank ...` |
| 7 均衡 | DeepSeek aux-free | `--moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-load-balancing-type none` |
| 7 Shared | DeepSeek/Qwen | `--moe-shared-expert-intermediate-size ...` |
| 7 Latent | l-MoE | `--moe-latent-size L` |
| 7 VPP | 非对称布局 | `--pipeline-model-parallel-layout ...` |
| 7 MTP | | `--mtp-num-layers 1` |
| 7 Upcycle | | `--moe-use-upcycling --moe-upcycling-granularity 1` |
| 10 RL | Replay | `--moe-enable-routing-replay` |

---

## 12. 字段归属：谁在哪个文件里

### 12.1 只在 `arguments.py` 手工声明（训练编排，多数不进 TransformerConfig）

```text
--num-experts                          → config.num_moe_experts
--moe-layer-freq                       → config.moe_layer_freq
--moe-router-load-balancing-type       → config.moe_router_load_balancing_type
--moe-aux-loss-coeff                   → config.moe_aux_loss_coeff
--moe-use-upcycling                    训练行为
--moe-upcycling-granularity            训练行为
--pipeline-model-parallel-layout       → config（手工，因类型特殊被 exclude）
--hybrid-layer-pattern                 实验组
--use-distributed-optimizer
--optimizer-cpu-offload / --optimizer-offload-fraction
--use-precision-aware-optimizer / --exp-avg-dtype / --main-params-dtype
--expert-data-parallel-sharding-strategy
--num-distributed-optimizer-instances
--overlap-grad-reduce / --overlap-param-gather
--rl-inference-expert-model-parallel-size
```

### 12.2 `ModelParallelConfig`（并行 + EP overlap）

```text
expert_model_parallel_size
expert_tensor_parallel_size            # None → 等于 TP
expert_tensor_parallel_num_weight_shards
expert_gtp_weight_remat_size           # 内部
overlap_moe_expert_parallel_comm
delay_wgrad_compute
overlap_dispatch_backward_with_experts_wgrad
ep_overlap_early_attn_memory_release
context_parallel_size
hierarchical_context_parallel_sizes
```

### 12.3 `TransformerConfig` MoE 段（约 L734–L1066）+ 内存/图

完整字段按功能分组见第 3–10 节。核心前缀：

```text
moe_*                  Router / Dispatcher / Expert / Fusion / Latent / Flex
num_moe_experts        专家数（CLI 叫 --num-experts）
recompute_modules      细粒度重算
fine_grained_activation_offloading / offload_modules
moe_paged_stash*
cuda_graph_impl / cuda_graph_modules
fp8 / fp8_recipe / fp4
mtp_*
```

---

## 13. 常见互斥与易踩坑

1. **ETP 默认等于 TP。** 只加大 `--tensor-model-parallel-size` 而不设 `--expert-tensor-parallel-size 1`，等于没做 Parallel Folding。
2. **`--moe-aux-loss-coeff` 默认 0。** 只写 `aux_loss` 不会真的加损失。
3. **Expert Bias 只能配 sigmoid / sqrtsoftplus**，不能配 softmax。
4. **topk=1 + softmax** 必须 `--moe-router-pre-softmax`。
5. **EP A2A overlap** 与 Shared Expert overlap、full/`moe` recompute、MTP>1 互斥。
6. **`--moe-enable-deepep` 已废弃**，改 `--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend deepep`。
7. **`--moe-layer-recompute` 已废弃**，改 `--recompute-granularity selective --recompute-modules moe`。
8. **`--moe-router-padding-for-fp8` 已废弃**，改 `--moe-router-padding-for-quantization`；allgather dispatcher 不支持。
9. **flex + deepep** 不支持 `--moe-pad-expert-input-to-capacity`。
10. **Paged Stash** 必须带 `--moe-expert-rank-capacity-factor`。
11. **`moe_act` 重算** 必须 `--moe-grouped-gemm`。
12. **FSDP 不支持** `moe_single_grouped_weight/bias`。
13. **ECHO 尚无开关。** 论文有、本仓库当前没有。
14. **`moe_token_dropping` 字段存在但禁用**，真正的 drop 走 capacity factor。

---

## 14. 和官方 README 的差异（以源码为准）

官方 `moe/README.md` 的参数表偏旧，源码已多出这些（写配置时以源码为准）：

- Flex 三后端：`deepep` / `hybridep` / `ncclep`，以及 SM、zero-copy、线上 MXFP8
- `moe_paged_stash*`、`moe_latent_size`、`moe_enable_routing_replay`
- `moe_use_grouped_tensor`、`moe_single_grouped_*`
- `quantile_balancing`、`sqrtsoftplus`
- `overlap_dispatch_backward_with_experts_wgrad`、`ep_overlap_early_attn_memory_release`
- `--expert-data-parallel-sharding-strategy`
- CUDA Graph 的 `moe_router` / `moe_preprocess` / `full_iteration`

---

## 15. 一条可跑的「论文对齐」骨架

DeepSeek-V3 风格、Parallel Folding、通信隐藏、细粒度 MoE（具体数字按集群改）：

```bash
# 结构
--num-experts 256
--moe-router-topk 8
--moe-layer-freq "([0]+[1]*57)"          # 按实际层数改
--moe-shared-expert-intermediate-size ...
--moe-ffn-hidden-size ...
--swiglu

# Router（aux-loss-free + sigmoid，论文 DeepSeek-V3）
--moe-router-score-function sigmoid
--moe-router-enable-expert-bias
--moe-router-bias-update-rate 1e-3
--moe-router-load-balancing-type none
--moe-router-dtype fp32
--moe-router-pre-softmax
--moe-router-num-groups <EP节点数>       # node-limited
--moe-router-group-topk 4

# Parallel Folding
--tensor-model-parallel-size 4
--expert-tensor-parallel-size 1
--expert-model-parallel-size 64
--context-parallel-size 2
--pipeline-model-parallel-size 4
--num-layers-per-virtual-pipeline-stage ...
--use-distributed-optimizer

# Dispatcher + overlap（H100 用 deepep，GB200 用 hybridep）
--moe-token-dispatcher-type flex
--moe-flex-dispatcher-backend hybridep   # 或 deepep
--overlap-moe-expert-parallel-comm
--delay-wgrad-compute
# 不要同时开 --moe-shared-expert-overlap

# 计算
--moe-grouped-gemm
--moe-router-fusion
--moe-permute-fusion

# 内存
--recompute-granularity selective
--recompute-modules mla_up_proj layernorm moe_act
--use-precision-aware-optimizer
--exp-avg-dtype bf16
--exp-avg-sq-dtype bf16

# 精度（Hopper）
--fp8-format e4m3
--fp8-recipe blockwise
--fp8-param-gather
--moe-router-padding-for-quantization

# Partial CUDA Graph（Blackwell / CPU 墙）
--cuda-graph-impl transformer_engine
--cuda-graph-modules attn moe_router moe_preprocess
```

H100 跨节点：优先 DeepEP + overlap，更激进的 selective recompute。  
GB200 NVL72：HybridEP，通信往往不再是墙，把精力放在 CUDA Graphs 和 optimizer offload。
