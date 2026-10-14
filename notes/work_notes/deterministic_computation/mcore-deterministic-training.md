# Megatron Core 确定性训练全流程

> 主线：`--deterministic-mode` 如何从 CLI 走到 env / torch / config，再落到 MoE、Attention、SSM、Embedding 的确定性分支。  
> 代码以 Megatron-LM 当前树为准：`megatron/training/determinism.py`、`docs/user-guide/deterministic-training.md`、`docs/developer/determinism/`。  
> 博客：[Scale Bitwise-Deterministic Pretraining with NVIDIA Megatron Core](../../../markdowns/blog/Scale_Bitwise-Deterministic_Pretraining_with_NVIDIA_Megatron_Core.md)  
> 排查不确定性的skill：https://github.com/NVIDIA/Megatron-LM/pull/7262/changes
> 跟进确定性计算工作的issue：https://github.com/NVIDIA/Megatron-LM/issues/5785

## 总览

Mcore 的确定性不是单个 kernel 开关，而是一套 **fail-closed**（遇不能保证的情况就失败退出）的执行策略：能保证的路径必须 bit-wise 一致；不能保证的特征在启动时直接拒绝，而不是继续跑出“看起来差不多”的非确定结果。

官方对确定性的约定（术语表称为 Determinism Contract，见 `docs/developer/determinism/glossary.md`）比“loss 大致一致”更严：

> 固定输入、种子、数据顺序、模型 recipe、并行布局（TP/PP/DP/EP/CP/VPP）、容器与库版本（Mcore / CUDA / cuDNN / NCCL / TE / PyTorch / driver）、NCCL 设置、硬件类型和拓扑后，两次 run 的数值结果必须 bit-wise 相同。

这条约定约束的是**数值结果**，不是计算图。kernel 调度可以变化，但每一次浮点 reduction 的顺序必须固定。浮点加法不满足结合律，**reduction 顺序是训练非确定性的主要来源**。

Megatron Core 要同时满足两点：

| 保证 | 含义 |
|------|------|
| Independent reproducibility | 从同一初始状态启动的两次独立训练，每一步都 bit-wise 相同 |
| Bitwise checkpoint resume | 保存 checkpoint 再恢复后，结果与从未中断的那条 run 完全一致 |

这套设计对应四个工程目标：复现 loss spike、从断点续训且不改变数值轨迹、发现 checkpoint 损坏或软硬件异常，以及把“修改代码带来的数值变化”和“两次运行之间的固有漂移”区分开。

```
                    --deterministic-mode
                            │
                            ▼
              validate_args()  (arguments.py)
                            │
                            ▼
              apply_determinism_to_args()
                 ┌──────────┼──────────┐
                 ▼          ▼          ▼
          拒掉无确定性路径   填 env     torch 全局开关
          (CE fusion /      (NCCL /    use_deterministic_
           TP overlap /     cuBLAS /   algorithms(True)
           fused aux loss)  TE / Triton)
                            │
                            ▼
          TransformerConfig.deterministic_mode
                            │
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
   config.deterministic_  torch.are_         外部库读 env
   mode  (构造期选路)      deterministic_     (NCCL / TE /
                          algorithms_        cuBLAS / Mamba
                          enabled()          在首次使用时捕获)
                          (运行期选路)
```

---

## 一、确定性约定：什么算 bit-wise 确定

### 1.1 必须固定的条件

| 维度 | 为什么必须固定 |
|------|----------------|
| 数据顺序与 batch | 输入不同，后续计算全部漂移 |
| 模型 architecture / recipe | 计算图和数值路径不同 |
| 并行布局 | collective 拓扑和 reduction 树不同 |
| 种子与全部 RNG stream | dropout、采样、stochastic rounding 会走不同随机路径 |
| 容器与库版本 | kernel 实现、workspace、算法选择可能不同 |
| NCCL 算法与拓扑 | AllReduce / ReduceScatter 的加法顺序会变 |
| 硬件类型与拓扑 | 跨 GPU 代际、跨 allocation 不在约定范围内 |

术语表里有一个容易忽略的概念：**cross-allocation**。同一 allocation 里重跑成功，只说明“这批机器上可以复现”；换一批物理节点或换一套网络 ring 后，NCCL 的物理环可能改变。真正满足约定的证据，是跨 allocation 仍然 bit-wise 一致。当前 `NCCL_ALGO=Ring` 只固定算法，**并不固定某次 allocation 分到的物理环**，因此跨 allocation 的 TP all-reduce / DP grad reduce-scatter 仍是已知缺口。

### 1.2 打印 loss 不够

控制台打印的 loss 是四舍五入后的 checksum。两次 run 可以打印出同一个 5 位小数 loss，梯度或参数的低位 bit 却已经分叉。严格比较应当使用：

- TensorBoard 里的 **full-precision** scalar
- functional test 的 golden 值：带 `"value_precision": "full"` 标记时做 bit-wise 比较；旧 golden 没有这个标记，只比较 5 位小数

博客 Figure 2 的例子：step 376 的 LM loss 和 zero count 仍然对齐，到 step 377 才在 full-precision 指标上第一次出现不一致。可见数值分叉往往早于肉眼可见的 loss spike。

### 1.3 和邻近概念的边界

| 概念 | 问的问题 | Mcore 里对应什么 |
|------|----------|------------------|
| Bitwise determinism | 同一输入、同一配置下，多次运行是否 bit-wise 相同 | `--deterministic-mode` |
| Batch invariance | 同一个 token 换到不同 batch 位置后，输出是否仍 bit-wise 相同 | `TransformerConfig` 的 batch invariant mode，属于另一套机制 |
| Reproducible（较弱） | 同一 allocation / cache 下能否复现 | 弱于这条约定，不能当作满足约定的证明 |

batch invariant mode 在 hybrid 模型上会**检查** `MAMBA_DETERMINISTIC=1` 是否在 import 之前就已经设置，因为 SSM Triton 的 autotune 配置列表在 import 时就会固定。它依赖确定性基础设施，但目标不同：它约束的是 batch 组成变化后的结果，而不是“两次独立训练是否对齐”。

---

## 二、开关如何落地：从 CLI 到全局状态

### 2.1 入口

```bash
python pretrain_hybrid.py --deterministic-mode <other args>
```

`--deterministic-mode` 来自 `ModelParallelConfig.deterministic_mode`（`megatron/core/model_parallel_config.py`），经 dataclass → argparse 暴露成 CLI。`validate_args()` 发现该选项为真后，会调用：

```python
# megatron/training/arguments.py
if args.deterministic_mode:
    from megatron.training.determinism import apply_determinism_to_args
    apply_determinism_to_args(args)
```

实现集中在 `megatron/training/determinism.py`。测试和 profiling 脚本可以不经过 argparse，直接调用 `apply_determinism_env` / `apply_determinism_to_args`。

`core_transformer_config_from_args()` 按 dataclass 字段名把 `args.deterministic_mode` 复制进 `TransformerConfig`。之后库代码有两种读取方式：

| 读法 | 用在哪里 | 时机 |
|------|----------|------|
| `config.deterministic_mode` | Embedding、GDN、TE attention 构造期断言、fused gated-norm 拒绝 | 模块构造期 |
| `torch.are_deterministic_algorithms_enabled()` | MoE unpermute / routing map、SSM autotune、RL rollout 排序、inference DP 调度 | 运行期 |

这两种读法必须同时为真。只设置 config、不打开 torch 全局开关时，MoE 仍会走 `scatter_add_`；只打开 torch 开关、不设置 config 时，Embedding 仍会走非确定的 `F.embedding` backward。`--deterministic-mode` 的作用，就是把这两边一起打开。

### 2.2 `apply_determinism_to_args` 做的三件事

执行顺序固定，并且**不会在后台悄悄改写用户配置**：

1. **校验 args**。`cross_entropy_loss_fusion`、`tp_comm_overlap` 必须为 `False`；`moe_router_aux_loss_fusion` 必须关闭（未显式设置时跟随 `moe_router_fusion`）。不匹配则 `assert` 失败，需要用户自行关闭这些选项后再启动。
2. **校验并补全 env**。`apply_determinism_env(os.environ)`：已经设置的值必须落在白名单内；未设置的项填入规范默认值。
3. **打开 torch 全局开关**，然后立刻关掉不需要的副作用：

```python
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory = False
```

`fill_uninitialized_memory` 会把每个 `torch.empty` 填成 NaN / MAX_INT。这对“bit-wise 复现计算结果”并不是必需的：确定性来自**独立的 output buffer 加上固定的 reduction 顺序**，而不是把未初始化内存填成同一个 NaN。这个 fill 会给每次 empty allocation 多一次 kernel，并打散 compute-comm overlap；官方估计大约损失 **15% TFLOP/s**。默认关闭。只有怀疑某个 kernel 读取了未初始化内存时，才临时打开，把随机垃圾变成可稳定复现的 NaN，便于定位。

一个细节：padding 字节可能出现在 checkpoint 文件里，但没有 kernel 读取它们。这种情况是无害的——训练值 bit-wise 相同，文件字节可以不同。有害的情况是 reduction、GEMM 或未 mask 的 attention 读到了 padding。

### 2.3 为什么必须在首次使用之前设置

这些环境变量会被各自的库在第一次使用时捕获：

| 库 | 捕获时机 |
|----|----------|
| NCCL | communicator 初始化 |
| cuBLAS | handle 创建 |
| Transformer Engine | 第一次 attention forward |
| Mamba / causal_conv1d Triton | **模块 import 时**固定 autotune 配置列表 |

因此 `apply_determinism_to_args` 放在 `validate_args` 很靠前的位置。SSM 更严格：`MAMBA_DETERMINISTIC=1` 必须在 `import megatron` 之前设好，之后再设置无效。unit test 的 `tests/unit_tests/determinism/kernels/__init__.py` 和 `correctness/__init__.py` 因此在 import 时就调用 `apply_determinism_env`。

---

## 三、环境变量：把算法选择固定下来

`DETERMINISM_ENV_VAR_DEFAULTS` 和白名单如下。

| 变量 | 未设置时的默认值 | 允许值 | 作用 |
|------|------------------|--------|------|
| `NCCL_ALGO` | `Ring` | `Ring`, `CollnetDirect`, `CollnetChain`, `^NVLS` | 固定 collective 算法。`Tree` 被明确拒绝：节点内 chain 的归约顺序用户不可控；没有 topology file 时，跨节点树拓扑可能在不同 run 之间变化 |
| `NCCL_EP_HT_EM_AG_SCAN_MODE` | `1` | 仅 `1` | NCCL EP 的 count-exchange 默认用 atomic counter 分配 expert slot。Scan mode 保持 token 顺序，从而保持 expert wgrad 的 reduction 顺序。NCCL EP 在创建 group 时快照保存这个值 |
| `NVTE_ALLOW_NONDETERMINISTIC_ALGO` | `0` | 仅 `0` | TE 按 `int(value)` 读取；非 0 就允许非确定算法。为 `0` 时，TE 只选择支持确定性的 backend，包括确定性 FlashAttention backward |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` | `:4096:8` 或 `:16:8` | NVIDIA 文档里只有这两种 workspace 能保证 GEMM 可复现。`:4096:8` 更快，`:16:8` 更省内存 |
| `TRITON_CACHE_AUTOTUNING` | 不填（可选开启） | `0` 或 `1` | 见下一节 |
| `MAMBA_DETERMINISTIC` | 不填，跟随 torch | 若设置则必须以 `'1'` 开头 | 显式写成 `'0...'` 会被拒绝 |
| `CAUSAL_CONV1D_DETERMINISTIC` | 不填，跟随 torch | 若设置则必须以 `'1'` 开头 | 需要 causal_conv1d ≥ 1.6.0 |

`^NVLS` 的含义是“禁止 NVLS”，而不是选定某个算法。禁止之后，NCCL 会回退到当时硬件上的其他算法；确定性取决于回退结果，仍有残余风险。

### Triton autotune：两种固定方式

Triton 默认按现场测时选择 config，不同 rank、不同 run 可能选出不同的最优配置。确定性模式提供两条路径：

| 策略 | 如何开启 | 确定性依赖于 |
|------|----------|--------------|
| **Pinned config**（默认） | 不设置 `TRITON_CACHE_AUTOTUNING` | 无外部状态。`autotune_configs()` 用纯函数挑选代价最低的 config（`BLOCK*` 乘积 × stages；并列时比较 warps） |
| **Cached autotuning** | `TRITON_CACHE_AUTOTUNING=1` **并且** `TRITON_CACHE_DIR=<共享盘>` | 所有 rank 读取同一份已写好的共享 cache。某个 rank 发生 cache miss 时会在本地重新测时，可能选出不同 config |

实现位于 `megatron/core/ssm/ops/common/determinism.py`：

```python
def autotune_configs(configs):
    if not configs or not use_deterministic_mode():
        return configs
    if TRITON_HAS_CACHE_RESULTS and os.environ.get("TRITON_CACHE_AUTOTUNING") == "1":
        return configs          # 交给 Triton cache
    # 否则固定为代价最低的那一个
    return [min(configs, key=_estimate_config_cost)]
```

只开启 cache、却不提供共享的 `TRITON_CACHE_DIR`，会被直接拒绝：未设置时 Triton 使用节点本地目录，每个节点各自 autotune，而这正是需要避免的情况。`TRITON_PRINT_AUTOTUNING=1` 不改变数值，只让每个 rank 打印出所选 config，用来核对不同 rank 是否一致。注意：命中 cache 的 rank 不会打印日志；一部分 rank 命中 cache、另一部分 miss 的 run，无法用这种方式比对。

SSM 还有第二处确定性处理：`alloc_tile_workspace` / `finalize_tile_workspace`。确定性路径给每个 program 分配私有 tile，先 zero-init，最后用 `sum(dim=-1)` 按固定顺序归约；默认路径使用未初始化 workspace，并做无序累加。

---

## 四、Fail-closed：没有确定性路径的特征直接拒绝

`apply_determinism_to_args` 和模块构造期分别拦截一类不兼容特征。原则是：**宁可启动失败，也不在后台继续走非确定路径**。

| 特征 | 拦截点 | 原因 |
|------|--------|------|
| `--cross-entropy-loss-fusion` | `apply_determinism_to_args` | fused CE kernel 非确定；改走 native vocab-parallel |
| `--tp-comm-overlap` | 同上 | overlap 后的 collective 顺序不可复现 |
| `moe_router_aux_loss_fusion` | 同上（未设置则跟随 `moe_router_fusion`） | TE fused aux-loss 对同一输入每次返回不同 aux loss；fused TopK routing 目前没有同样的报告，所以不强制关闭 |
| `--gdn-pre-gated-delta-rule-fusion` | `GatedDeltaNet._setup_variant_attrs` | 使用 atomic 参数梯度，以及基于测时的 Triton autotune |
| `--gdn-gated-output-norm-fusion` / fused gated-norm | `validate_gated_norm` | 要求 `deterministic_mode=False` |
| GDN packed sequence (`thd`) | `gated_delta_net.py` 中的 assert | 还没有确定性的 packed-sequence SSM 路径 |
| `NVTE_ALLOW_NONDETERMINISTIC_ALGO != 0` | TE `DotProductAttention` 构造 | config 已打开确定性，TE 却仍被允许选择非确定 backend |
| 旧版 causal_conv1d（< 1.6.0）或显式关闭确定性 | `assert_causal_conv1d_deterministic` | 旧实现用 `atomicAdd` 累加 wgrad / bias grad，并且忽略环境变量 |

FlashAttention **可以保留**。当 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` 时，TE 的 FlashAttention 在支持的配置上是确定的，也被 bit-exact correctness suite 覆盖。

---

## 五、库代码如何选择确定性分支

op catalog（`docs/developer/determinism/op-catalog.md`）只列出“需要做选择”的算子。下面这些默认就是确定的，不必特殊处理：

- elementwise
- 固定 cuBLAS workspace 之后的 GEMM
- 按 rank 索引的 collective（all-gather、all-to-all、broadcast）——它们是置换，不是浮点 reduction
- stable sort
- 无冲突的 unique-index write（`index_put_(accumulate=False)`）

需要切换实现路径的算子如下。

### 5.1 MoE token combine：`scatter_add_` → `index_add_`

`megatron/core/transformer/moe/moe_utils.py` 中的 unpermute：

```python
if torch.are_deterministic_algorithms_enabled():
    output_tokens.index_add_(0, sorted_indices, permuted_tokens)
else:
    output_tokens.scatter_add_(
        0, sorted_indices.unsqueeze(1).expand(-1, hidden), permuted_tokens
    )
```

`scatter_add_` 是 atomic accumulation，CTA 到达顺序决定加法顺序。`index_add_` 在 `use_deterministic_algorithms(True)` 下走确定归约，并且对 CUDA graph 安全。这是 MoE 上最贵的确定性额外开销之一。

Router 统计每个 expert 的 local token 数也采用同一模式：`index_add_` 对比 `scatter_add_`（`router.py`）。

### 5.2 MoE routing map：`scatter` → `index_put_(accumulate=False)`

把 `[num_tokens, topk]` 展开成 `[num_tokens, num_experts]` 时：

```python
if torch.are_deterministic_algorithms_enabled():
    routing_probs.index_put_((rows, top_indices), probs, accumulate=False)
    routing_map.index_put_((rows, top_indices), ones, accumulate=False)
else:
    routing_probs = zeros.scatter(1, top_indices, probs)
    routing_map = zeros.int().scatter(1, top_indices, 1).bool()
```

这里 `accumulate=False`，且每行的 topk 下标互异，属于无冲突写入，本身不依赖特殊 kernel。选择 `index_put_` 是为了避开某些 `scatter` 实现中的非确定路径，并让 CUDA graph 与确定性算法开关下的行为一致。

### 5.3 Vocab-parallel embedding：`F.embedding` → 直接索引

`megatron/core/tensor_parallel/layers.py`：

```python
if self.deterministic_mode:
    output_parallel = weight[masked_input]
else:
    output_parallel = F.embedding(masked_input, weight)
```

`F.embedding` 的 backward 对重复 index 做 atomic 累加，顺序不固定。直接索引把 gather 变成普通 indexing，backward 是确定的。这里读取的是 `config.deterministic_mode`，而不是 torch 全局开关；路径在构造时就已经确定。

### 5.4 Transformer Engine attention

构造 `DotProductAttention` 时，如果 `config.deterministic_mode` 为真，就强制 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`。此后 TE 只选择支持确定性的 backend，包括确定性 FlashAttention backward。默认模式下 TE 可以自由选择，其中包含使用 atomic accumulation 的 attention backward。

这是典型做法：Mcore 不重写 kernel，而是把外部库限制在已验证的确定性子集上。

### 5.5 SSM / Mamba / GDN

三条线：

1. **Mamba Triton ops**（`ssm/ops/common/determinism.py`）：确定性模式下固定 autotune config，workspace 先 zero-init，再用有序 `sum` 归约。
2. **causal_conv1d**（Dao-AILab，Mamba / GDP 使用）：1.6.0 及以上版本用 per-block workspace 加有序 reduce，替换 `atomicAdd`。`assert_causal_conv1d_deterministic(config.deterministic_mode)` 在 mixer 构造时检查。
3. **Gated Delta Net**：确定性模式不使用 FLA fused kernel，改走 torch-native `chunk_gated_delta_rule`；causal conv 不使用 FLA 的 `causal_conv1d`，改走 `F.conv1d` 加 transpose。FLA 那条路径没有确定性 reduction。

不要把两个 conv 混为一谈：Mamba/GDP 的 `causal_conv1d` 和 GDN 使用的 FLA `causal_conv1d` 是不同实现。

### 5.6 Inference / RL 的调度顺序

除了数值 kernel，完成顺序也会引入非确定性：

- Dynamic inference coordinator：确定性模式下先把 DP rank identity **排序**，再调度（`coordinator.py`）。
- RL rollout：`torch.are_deterministic_algorithms_enabled()` 为真时，按 `problem_id` 做稳定排序，消除 timing jitter 造成的完成顺序差异（`rl_utils.py`）。

这不是浮点 reduction；但“同一个 step 看到的样本顺序”一旦变化，数值轨迹同样会分叉。

### 5.7 博客里的 kernel 级例子：grouped-GEMM wgrad

博客 Figure 7：grouped-GEMM epilogue 里，多个 N-tile 原本用 atomic-add 写入同一个 `dprob[token]`，结果依赖到达顺序。把这些 writer 串行化可以得到确定性结果，但会损失并行度。做法是：

```
每个 N-tile 写入私有 output slot  →  全部写完后按固定顺序 reduce
```

这和 SSM 的 tile workspace、causal_conv1d 的 per-block workspace 是同一模式：**隔离并发写，再用有序 reduction 合并**。官方 catalog 把 grouped-GEMM wgrad 列为当前性能热点之一。

---

## 六、RNG、数据顺序、Checkpoint：resume 对齐的另一半

`--deterministic-mode` 只保证“算子结果 bit-wise 确定”。如果种子、数据位置、optimizer 状态没有对齐，两次 run 仍然会分叉。这部分不在 `determinism.py` 里，但属于完整流程。

### 6.1 Seed

`initialize.py` 的 `_set_random_seed`：

```
seed = user_seed + 100 * pp_rank
if data_parallel_random_init:
    seed = seed + 10 * dp_rank
```

然后分别设置 `random` / `numpy` / `torch` 的种子，再调用 `tensor_parallel.model_parallel_cuda_manual_seed(...)`，按 TP / EP / ETP / GTP remat rank 展开 CUDA RNG tracker 的多条 stream。

`data_parallel_random_init=True` 时，不同 DP rank 的初始化不同，checkpoint 必须把**每个 DP rank 的 RNG** 都保存下来（`get_rng_state` 会调用 `all_gather_object`）。Resume 时按当前 DP rank 取回对应那一份。这个开关本身和确定性不矛盾，但 **checkpoint 与当前 run 的取值必须一致**；`check_checkpoint_args` 会校验二者是否相同。

推理采样另有 `--use-same-sampling-seed-across-dp-ranks`。帮助文本写明：`--deterministic-mode` 也会在每个 DP rank 上使用同一采样种子。

### 6.2 Checkpoint 必须恢复的状态

`checkpointing.py` 里与 bit-wise resume 相关的状态：

| 状态 | 保存 / 读取方式 | 遗漏后的后果 |
|------|-----------------|--------------|
| 参数 | model state_dict | 起点就不同 |
| Optimizer | 含 main param / master weight | Adam/Muon 的后续更新会漂移 |
| `random` / `numpy` / `torch` / `cuda` RNG | `get_rng_state` / `set_rng_state` | dropout 等随机路径会漂移 |
| CUDA RNG tracker 各 stream | `rng_tracker_states` | TP/EP 上的独立 RNG 会漂移 |
| `consumed_train_samples` / `skipped_train_samples` | checkpoint args | dataloader 从错误 offset 继续读取 |
| dataloader `save_state` | 每个 DP rank 一份 `train_dataloader_dprank{rank}.pt` | 异步 prefetch 队列无法对齐 |
| Rerun state machine | 可选 | 结果校验或跳过 iteration 的状态丢失 |
| FP8 / FP4 scale | 量化 recipe 自己的 state | delayed scaling 的 amax 历史丢失，后续量化尺度改变 |

低精度有一个明确陷阱：只 load 量化后的 param、不 load optimizer main param 时，实现会从 dequant 值重新量化，block scale 不必等于保存时的 scale，**权重不保证和存盘时 bit-wise 相同**。代码会打印 warning，要求把 optimizer state 一起 load。

博客对万亿参数 Nemotron 的表述是：checkpoint 保留 **full-precision source of truth**，runtime 表示沿着与训练时相同的 conversion path 重建。这比“存一份 FP8 权重再随意 dequant”更严格。

`--no-load-rng` / `--finetune` 会跳过 RNG 恢复。做确定性 resume 实验时不要打开这两项。

### 6.3 数据顺序

Megatron 内置 dataloader 用预先生成的 index 文件跟踪进度；外部 dataloader 走 `save_state`。写入规则：

- 默认每个 DP rank 写自己的 `train_dataloader_dprank{rank}.pt`
- 若 iterable 标记了 `is_save_state_rank_independent = True`，只让 DP0 写一份，所有 rank 从这份文件恢复

确定性 resume 要求：restore 之后的**下一个 micro-batch**，必须就是从未中断的 run 在该 step 会看到的那个 batch。异步 prefetch 可以存在，但不能让 pending queue 的内容和顺序变成随 run 变化。这和 MAI-Thinking-1 笔记里“固定 micro-batch 顺序”是同一问题。

---

## 七、如何验证：四层测试，而不是看打印 loss

```
E2E functional test          两条独立 run / golden，比较 full-precision loss、num-zeros
        ▲
Module / model suite         GPT / TransformerBlock / Hybrid，覆盖 TP/PP/VPP/EP/FSDP，含 FP8/FP4
        ▲
Kernel replay suite          同一输入重放 3 次，输出和梯度 byte-identical
        ▲
Manifest / PR gate           每个 kernel-bearing 文件必须注册；改 kernel 必须改测试
```

### 7.1 Kernel 层

`tests/unit_tests/determinism/kernels/`。`harness.assert_replays_bit_exact`：

- 构造一份输入，clone 后重放若干次
- `bytes_equal`：shape、dtype 和 **bit pattern** 都必须相同（`+0` / `-0`、NaN payload 也计入比较）
- `contention=True` 时，在旁路 stream 上施加 GEMM 负载，使顺序依赖的 reduction 暴露出来
- 输入规模要足够大，让很多 CTA 竞争同一输出；只有两三个 block 的 reduction 可能碰巧得到确定结果

`manifest.py` 用内容正则判断文件是否属于 kernel-bearing：Triton `@jit`、`torch.compile`、`scatter_add_`、`F.embedding`、TE `tex.*`、causal_conv1d、mamba_ssm、DeepEP、FlashInfer、apex multi-tensor 等。每个文件必须绑定测试，或写明 `exempt_reason`。CI 检查包括：

1. `test_manifest.py`：未注册、路径不存在、既无测试也无 exemption 时，测试失败
2. `tools/check_kernel_determinism_coverage.py`（linting job）：修改了已注册 kernel，就必须同时修改对应测试；纯注释改动可以使用 `determinism-exempt` label

### 7.2 Module 层

`tests/unit_tests/determinism/correctness/`。`BitExactRunner` 在恢复同一份 RNG 后做两次 forward+backward，断言 output 和 gradient bit-identical。覆盖范围包括：

- GPTModel、TransformerBlock、HybridModel
- TP / EP / FSDP / PP / VPP
- FP8 / FP4 recipe（`tensorwise`、`delayed`、`mxfp8`、`nvfp4`；仅 Blackwell 的 recipe 在 Hopper 上 skip）
- 调度压力用例，用来暴露潜伏的顺序竞争

### 7.3 E2E

functional test 打开 `--deterministic-mode` 后，`DeterministicTest` 用 TensorBoard scalar 和 golden 做 bit-wise 比较。`model_config.yaml` 里写了 `NON_DETERMINSTIC_RESULTS: 1` 或 `NVTE_ALLOW_NONDETERMINISTIC_ALGO: 1` 的 case，会改成近似比较。

博客建议的手工验证：

1. 用同一配置跑两次独立 run，逐步比较 training loss、LM loss、load-balancing loss、MTP loss、grad norm 的 fingerprint，找出**第一个 mismatch step**
2. 再比较从未中断的 run 和从 checkpoint resume 的 run：restore 后的参数、optimizer、RNG、data position 以及后续输出都必须 bit-wise 相同

### 7.4 性能门槛

`tests/performance_tests/shell_test_utils/determinism/` 用 nsys 对同一 recipe 分别跑确定性模式和默认模式，输出按 NVTX range 对照的排行。确定性模式的 step time 超过阈值时，测试失败。这只负责守住回归，不负责解释如何把开销压下去；优化方法见下一节。

---

## 八、性能优化：把确定性额外开销压到可上生产

调试用的确定性 recipe 可以接受两位数开销；生产预训练不行。万亿参数规模上，多出来的几个百分点就是成千上万 GPU-day。博客的原则是：**确定性和非确定路径从一开始一起优化**，而不是先做成“正确但很慢”，再回头补性能。

覆盖范围必须完整。Nemotron 万亿模型同时有 Mamba 风格的 SSM 层和 Transformer attention 层，确定性路径要覆盖 SSM kernel、attention kernel、低精度计算、分布式通信，以及两类层之间的衔接。

### 8.1 先定可控的 baseline

拿确定性执行，和当前支持的**最快非确定 recipe** 对比。两侧必须使用同一套：

- 模型
- 硬件
- batch size
- 并行策略
- 精度格式
- 软件环境
- 测量窗口

测量项：

- 吞吐和 step time
- 峰值显存和 GPU 利用率
- 暴露出来的通信时间
- 主要 kernel 组耗时

额外开销（determinism tax）定义为：

$$
\text{Determinism tax} = \left(\frac{\text{deterministic step time}}{\text{baseline step time}} - 1\right) \times 100\%
$$

只在训练性能稳定之后采集数据。小规模上的低开销，不能外推到生产规模；通信、同步、pipeline bubble、expert routing 和负载不均衡都会改变相对开销。

官方文档对当前默认确定性路径的估计大约是 **15%**（dense 约 4%，hybrid MoE 约 17%）。目标是低于 10%，进取目标接近 5%，才能在生产 run 上默认打开确定性。博客的 Nemotron 专项优化把稳态开销压到约 **2%**。两者描述的不是同一条路径：前者是现状，后者是优化后的结果。

### 8.2 Nemotron 上的三条优化路径

博客 Figure 6 给出三条 workload。共同模式是：先量化税从哪里来，再改具体 kernel 或 recipe，而不是整条路径降级成串行。

| 路径 | 起点 | 关键手段 | 结果 |
|------|------|----------|------|
| Nemotron 3 Ultra | 约 17% | 优化 buffer-fill（关掉不必要的未初始化内存填充，见 2.2） | 降到约 2%；3072 GPU 上到约 1.5% |
| hybrid Triton proxy | 约 60% | 在确定性前提下恢复 MoE-MLP fusion | 先到约 37%，再到约 2% |
| CuTeDSL weight-gradient | 确定性被破坏 | 重写 wgrad，隔离并发写后再做有序 reduce | 256 GPU 约 3.6%；2432 GPU 稳态约 2%，并保持 800 step bit-wise 一致 |

大规模 Nemotron recipe 在 2432 GPU 上的稳态额外开销约为 2%。假设非确定基线是 10000 GPU 跑 100 天，把开销从 15% 降到 5%，可以少跑 10 天，也就是 100000 GPU-day。

### 8.3 优化手法：不要用串行化换确定性

确定性变慢，通常是因为并发写被收成一条有序链。正确方向是**保住并行，只固定归约顺序**。

博客 Figure 7 的 grouped-GEMM epilogue 是标准例子（实现层面的对应见 5.7）：

```
无序 atomic-add 到同一 dprob[token]     →  快，但结果依赖到达顺序
把多个 writer 串行化                   →  bit-wise 确定，但丢掉并行
每个 N-tile 写私有 slot，再按固定顺序 reduce  →  bit-exact，并且保住并行
```

同一模式也出现在：

- SSM 的 tile workspace：每个 program 私有 tile，最后 `sum(dim=-1)`（见第三节）
- causal_conv1d ≥ 1.6.0：per-block workspace 加有序 reduce，替换 `atomicAdd`（见 5.5）
- 关掉 `fill_uninitialized_memory`：确定性不依赖把 `torch.empty` 填成 NaN；这个 fill 本身大约损失 15% TFLOP/s（见 2.2）

recipe 层还有几条不降低确定性、但能收回性能的选择：

- 能保留的 fusion 尽量保留。hybrid Triton proxy 把税从约 60% 压下来，靠的就是在确定性前提下恢复 MoE-MLP fusion；反过来，TE fused aux-loss 没有确定性路径，必须关。
- Triton 默认用 pinned config，保证各 rank 选同一个配置，但未必是最快的。若要接近非确定路径的吞吐，使用共享盘上的 `TRITON_CACHE_AUTOTUNING=1`（见第三节）。
- FlashAttention 可以留着。`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` 时，TE 会走确定性 FA，不必退回更慢的实现。

### 8.4 当前热点和必须在规模上复测

op catalog 里仍然偏贵的确定性路径：

- 确定性 MoE scatter / unpermute
- sorted router top-k
- attention backward
- grouped-GEMM wgrad

这些项的优化进度跟踪在 [issue #5785](https://github.com/NVIDIA/Megatron-LM/issues/5785)。改其中任何一行，都需要补 bit-exact 测试，并用 `tests/performance_tests/shell_test_utils/determinism/` 对比确定性模式和默认模式的耗时。

几张卡上额外开销很低，不代表万卡上也低。优化之后必须在目标规模上重新测量，并同时确认独立 run 与 checkpoint resume 仍然 bit-wise 一致。

---

## 九、确定性被破坏之后如何定位：从 metric 缩小到 kernel

博客描述的工作流来自 [Megatron-LM PR #7262](https://github.com/NVIDIA/Megatron-LM/pull/7262)。当前代码树里还没有完整的 `torch.hash_tensor` 在线 tracing 实现，但方法论已经确定，可以按这个漏斗缩小范围。

先确认种子、数据顺序、batch、并行、容器、软件栈完全相同，然后：

```
end-to-end metrics          第一次 serialized metric 分叉的 iteration
        ▼
broad semantic tracing      collective / PP comm / recompute / optimizer / grad reduce
        ▼
module / layer              哪一层、哪个 MoE block、哪个 optimizer stage
        ▼
operation                   第一个「输入 hash 相同、输出 hash 不同」的 ATen / 扩展
        ▼
kernel                      哪个 kernel、哪种 algo config、哪种非确定机制
```

不要只 trace 肉眼看出 loss 分叉的那个 iteration。第一个不同的 bit 往往出现得更早。

每个 rank **自己写 trace 文件**，不要额外加入 collective，也不要强加跨 rank 排序，以免掩盖正在排查的竞争。事件用与具体 run 无关的 identity 对齐：op 名 + occurrence count + module scope。

判定规则：

```
hash(input_A)  == hash(input_B)
hash(output_A) != hash(output_B)    →  候选源头，检查这个 op 或其隐藏的生产者

两边 input / output 都不同          →  下游接收者，继续向上游追查

被 trace 的 rank 上都没有源头      →  扩大 iteration 窗口或 rank 集合
```

“first mismatch” 是 **per-rank** 的。sequence number 不能建立跨 rank 顺序。如果很多 rank 指向同一个 op，多半是该 op 本身非确定；如果只有一部分 rank 指向它，则应检查 topology、rank 放置、输入分布和 reduction 顺序。

指纹使用 `torch.hash_tensor`，同时记录 shape / dtype / numel。MXFP8 / NVFP4 要同时对 encoded value 和 scale buffer 做指纹。整 tensor 的 XOR **看不出 permutation**——routing map、MoE dispatch 这类对顺序敏感的数据，要按 row / chunk 使用 `dim` 做指纹。fingerprint 匹配也不等于 bit-wise 相同，最终确认仍要用 byte-level 比较。

两类假警报：

1. **Dispatcher 盲区**。`TorchDispatchMode` 只观察进入 PyTorch dispatcher 的 ATen。custom kernel 可以绕过这层观察。如果第一次 mismatch 出现在看似无害的 `view` / `slice` / `add`，应去检查生产其输入的那个 custom kernel。
2. **探测引入的假象**。未初始化 tensor、尚未完成的异步 collective、nonblocking copy，可能在内容有效之前被读到。先排除这些情况，再判定生产者非确定。

修复后的验收：原来的 pair 仍能复现分叉；打过补丁的 pair bit-wise 相同；分清是修正了实现，还是绕开了它；并测量修复后的额外开销。

确定性只在**同一硬件和同一软件**下验证。跨 GPU 代际、跨网络、跨库版本不在约定范围内。

---

## 十、常见分叉症状

下表摘自博客 Table 2，并对照 Mcore 中的实际开关：

| 看到什么 | 更可能的原因 | 下一步 |
|----------|--------------|--------|
| 第一步就分叉，但不稳定 | Triton 或其他 runtime autotune 选择了不同 config | 对比各 rank 选出的 config；确定性模式使用 pinned config 或共享 cache |
| 只在 fused aux loss 打开时 MoE 分叉 | TE fused aux-loss 的 reduce 顺序不固定 | `--deterministic-mode` 会直接拒绝该 fusion |
| resume 后逐渐偏离连续 run | 某条 RNG stream 没有恢复 | 对比 resume 前后的 tracker states；不要使用 `--no-load-rng` |
| 更换容器或库版本后分叉 | 底层 kernel 实现发生了变化 | 对软件栈做二分，构造最小 kernel 复现 |
| load checkpoint 后参数立刻不同 | 低精度 weight / scale 的重建路径不同 | 保留 full-precision source of truth，并把 optimizer 一起 load |
| 小规模通过、大规模失败 | 与规模相关的通信或 EP 路径 | 逐步增大规模，只 trace 一部分 rank；注意 NCCL 物理环和 `NCCL_EP_HT_EM_AG_SCAN_MODE` |

---

## 十一、和目录里其他笔记的对照

| | Mcore | [MAI-Thinking-1](./mai-thinking-1-deterministic-training.md) | [DeepSeek-V4](./deepseek-v4-batch-invariant-deterministic-kernels.md) | [LongCat-Flash](./longcat-flash-precision-determinism.md) |
|--|--------|--------------------------------------------------------------|----------------------------------------------------------------------|----------------------------------------------------------|
| 目标 | 同配置下两次 run / resume bit-wise 相同 | 同硬件拓扑和软件版本下，整个预训练 bit-wise 相同 | batch invariance 加训练确定性 | loss bit-wise 对齐，并覆盖 ULP / SDC |
| 开关形态 | `--deterministic-mode`，fail-closed | 作为一等基础设施，覆盖数据、checkpoint、kernel、网络和集群健康 | 重写关键 kernel 的划分和归约 | 强制所有计算和通信算子确定 |
| 典型手法 | 切换到确定 op、固定 env、拒绝没有确定性路径的特征 | 固定 micro-batch、保存完整 checkpoint、固定 collective 拓扑 | 使用私有 buffer 加有序 reduce，而不是禁用并行 | FAG / ScatterAdd 等确定 kernel |
| 额外开销 | 文档约 15%，Nemotron 案例约 2% | 计入 goodput | 用双 kernel / buffer 隔离把性能损失补回来 | 先保证正确，再做优化 |

Mcore 的特点是**工程闭环**：启动期校验、运行期分支选择、kernel / module / e2e 三层测试，以及“改 kernel 必须改测试”。它不追求“所有高性能路径都确定”，而是拒绝不能保证的特征，并持续优化已保证路径的性能。

---

## 十二、自己启动一条确定性 run 时的检查清单

1. 命令行加上 `--deterministic-mode`，并手动关闭 `--cross-entropy-loss-fusion`、`--tp-comm-overlap` 以及 MoE fused aux loss。
2. 不要在 import Megatron 之后再设置 `MAMBA_DETERMINISTIC` / `CAUSAL_CONV1D_DETERMINISTIC`；需要的话放在 launcher 环境里。
3. 默认不要设置 `TRITON_CACHE_AUTOTUNING`。如果要走性能更好的 cached 路径，必须给所有 rank 一个共享的 `TRITON_CACHE_DIR`，并建议打开 `TRITON_PRINT_AUTOTUNING=1`。
4. 不要设置 `NCCL_ALGO=Tree`。默认 `Ring` 即可。
5. causal_conv1d 版本 ≥ 1.6.0；不要把 TE 的 `NVTE_ALLOW_NONDETERMINISTIC_ALGO` 手动改成非 0。
6. 做 resume 实验时，load optimizer、RNG 和 dataloader state，不要打开 `--no-load-rng` / `--finetune`。
7. 对比两条 run 时使用 full-precision metric，不要使用打印出来的 loss。
8. 修改任何会启动 GPU kernel 的文件：先在 `manifest.py` 注册，再补充 `tests/unit_tests/determinism/kernels/` 里的 replay 测试。

官方入口：

- 用户指南：`docs/user-guide/deterministic-training.md`
- 状态与额外开销：`docs/developer/determinism/status.md`
- 算子目录：`docs/developer/determinism/op-catalog.md`
- 测试要求：`docs/developer/determinism/testing.md`
- 实现：`megatron/training/determinism.py`
- 路线图看板：[issue #5785](https://github.com/NVIDIA/Megatron-LM/issues/5785)

---

## 十三、Issue #5785：确定性路线图看板

博客和开发者文档都指向 [Determinism roadmap tracking #5785](https://github.com/NVIDIA/Megatron-LM/issues/5785)。它记录确定性项目的进度和决策：用户文档说明约定的内容，这个 issue 说明当前完成了哪些工作、还缺什么、下一步要满足哪项条件。下面按 2026-10 该 issue 仍开放时的正文整理。

### 13.1 三项必须同时满足的条件

确定性声明被拆成三项必须同时成立的条件：

1. **固定环境下可重复。** 模型、数据、种子、软件、硬件类型和拓扑都相同时，两次 run 的训练指标和 semantic trace 都必须 bit-exact。
2. **相对既定 baseline 等价。** 一项优化即使自身可以重复，也必须与已经接受的确定性 baseline 比较数值结果。如果优化改变了数值轨迹，就必须单独做收敛验证，不能直接当作“不改变 baseline 的优化”投入生产。
3. **Restart replay。** 从 checkpoint 恢复后，从该边界起的后续结果必须与从未中断的 run 一致。

生产目标是：在固定环境下得到 bit-exact 结果，稳态 step-time 额外开销低于 **10%**，进取目标约为 **5%**。性能只在稳态窗口内统计，并排除初始化、第一个 iteration 的编译，以及 profiler 导出。额外开销 **低于 1% 可以接受，高于 7% 视为必须修复的阻塞，介于 1% 和 7% 之间需要产品决定是否接受**。

### 13.2 已经落地和当时仍在审查的部分

| 状态 | 条目 | 内容 |
|------|------|------|
| 已落地 | [#5041](https://github.com/NVIDIA/Megatron-LM/pull/5041) | 汇总 `--deterministic-mode` 的校验和 env 默认值；为 GPT、TransformerBlock、Hybrid 提供 module 级 bit-exact 覆盖；增加确定性模式与非确定性模式的 profiling 对比门槛 |
| 当时审查中 | [#5718](https://github.com/NVIDIA/Megatron-LM/pull/5718) | 开发者文档：约定、训练路径、算子目录、验证证据、术语表 |
| 当时审查中 | [#5729](https://github.com/NVIDIA/Megatron-LM/pull/5729) | DeepSeek-V4 / DSA 的 module 级确定性缩小版模型 |

本地树里已经能看到 `docs/developer/determinism/` 和 `megatron/training/determinism.py`，说明文档和开关本身后来已经合入。issue 正文里的 “In review” 反映的是 2026-07 创建该 issue 时的状态，阅读时应以当前代码树为准。

### 13.3 已核实的发现

- DeepSeek-V3 / V4 风格的 32 GPU 缩小版模型可以得到 bit-exact 的重复结果。
- Nemotron-3 Ultra 在 48 节点上完成过 50 个 iteration 的配对实验，semantic trace 也一致：没有在 recompute、collective、TE backend 或 optimizer 边界上分叉。在宣布大规模验证通过之前，还要在原来的启动环境中再复测一次。
- 关掉 `torch.utils.deterministic.fill_uninitialized_memory` 之后，各跑 20 个 iteration 的 DeepSeek-V3 风格实验和 Nemotron-3 Ultra 实验仍与 baseline bit-exact，稳态性能分别大约提升 **16%** 和 **18%**。博客和第八节里的 buffer-fill 优化就来自这里。
- `--moe-router-fusion` 自身可以重复，但从最初几个 iteration 起就会改变既定的确定性 baseline。因此当时不把它当作“不改变 baseline 的优化”；投入生产前必须先完成收敛验证。
- Nemotron-3 Ultra 当时的主要缺陷有两处：最终梯度 reduction 依赖于拓扑，以及外部 Mamba 的省显存 Triton autotune。候选修复已经在工作分支上，仍需要按范围拆成可以单独审查的上游变更。
- Nemotron-4 的 debug 配置可以重复，生产 recipe 尚未通过验证。剩余阻塞包括：确定且足够快的 FLA/GDN 路径、上游 cuDNN 的 dropout 概率问题，以及 SM100 上 head-dimension 为 256 时的 kernel 限制。

### 13.4 五条工作流和下一步

1. **规模有效性。** 先完成 48 节点 Nemotron-3 Ultra 的独立复测，再在已经预约到机器的前提下，运行准备好的 3072 GPU 验证。更小规模上通过，只能作为旁证，不能证明 3072 GPU 拓扑也成立。
2. **规模安全的定位。** 使用分层 tracing：所有 rank 先记录低成本的 iteration / phase / collective 摘要；出现 mismatch 之后，再对目标 rank 计算 device-side digest；只在第一次分叉边界附近做全字节或全 op tracing。采样匹配或 digest 匹配只用于诊断，不能当作密码学意义上的证明。
3. **模型覆盖。** 为 DeepSeek-V3、DeepSeek-V4 和 Nemotron hybrid proxy 补充可以合入上游的正确性测试，并周期性地比较确定性模式与非确定性模式的性能。
4. **性能。** 按稳态窗口和配对顺序报告额外开销，判定阈值见 13.1。
5. **Nemotron-4 解除阻塞。** FLA/GDN、cuDNN dropout、SM100 head-dimension 这三项要分别关闭；不要把“debug kernel 可以重复”写成“生产 recipe 已经通过验证”。

当时列出的立即行动是：完成 48 节点上两次独立 run 的对照验证；把与拓扑无关的梯度 reduction 修复、Mamba autotuner 固定配置、分层 tracer 拆成可以单独审查的变更，并附带测试；补充定期的模型级正确性和性能实验；3072 GPU 验证材料保持就绪，没有预约到机器就不要启动。

### 13.5 和 tracing 的关系

2026-08，评论区有人提出 rank-local JSONL tracing 原型，对应 [#6610](https://github.com/NVIDIA/Megatron-LM/pull/6610)。维护者确认它和本 issue 中的规模安全定位工作一致，但提出以下要求：

- tracer 应保持为独立的、默认关闭的诊断工具。不要并入 `RerunStateMachine`（该组件负责校验失败后的恢复和重跑），也不要并入 `megatron.training.determinism`（该模块只负责配置确定性执行）。
- 可复用的记录接口应放在 Megatron Core 中不依赖训练循环的位置；训练循环只做一层很薄的适配。
- “不增加额外 collective”是必要的，但还不够。device 上的计算、内存分配、stream 顺序和 host 同步都可能改变被观察的执行。因此，每一种会读取数值的 tracing 模式都要写明观察者自身的开销，并用 A/B 对照确认：加上探测之后，原来的“分叉或相等”结论仍然成立，才能把 trace 当作因果证据。

这与第九节、以及博客中 [PR #7262](https://github.com/NVIDIA/Megatron-LM/pull/7262) 描述的漏斗是同一条工作流。#5785 记录这项工作尚未完成；#7262 和 #6610 是具体的实现提案。
