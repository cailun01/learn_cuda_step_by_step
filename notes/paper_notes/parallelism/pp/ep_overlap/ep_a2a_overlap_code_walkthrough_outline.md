# `--overlap-moe-expert-parallel-comm` 源码详解提纲

本文是 **EP A2A Overlap（MoE Expert Parallel All-to-All 通信隐藏）** 的代码阅读提纲，用于分章节展开详解。  
概览性说明（含文献背景与 DualPipe 对比）见同目录：[overlap_moe_expert_parallel_comm.md](./overlap_moe_expert_parallel_comm.md)。

**参考文献（OCR Markdown，位于 Megatron 仓库外）：**

- [基于 1F1B 的 MoE A2A 通信计算 Overlap - NVIDIA 技术博客](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/基于%201F1B%20的%20MoE%20A2A%20通信计算%20Overlap%20-%20NVIDIA%20技术博客.pdf_by_PaddleOCR-VL-1.6.md)
- [dots.llm1 Technical Report §3.1](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/dots.llm1%20Technical%20Report.pdf_by_PaddleOCR-VL-1.6.md)
- [MoE Training Best Practices on AMD GPUs — Feature 4](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/MoE%20Training%20Best%20Practices%20on%20AMD%20GPUs%20—%20ROCm%20Blogs.pdf_by_PaddleOCR-VL-1.6.md)

---

## 阅读目标

读完全部章节后，应能回答：

1. 开启 `--overlap-moe-expert-parallel-comm` 后，一次 training iteration 的调用链从哪里分叉、在哪里汇合？
2. 「batch 级 1F1B」「chunk 级 1F1B」「layer 级 1F1B」分别在哪个文件、哪个函数实现？
3. MoE 的 dispatch/combine A2A 如何与另一个 microbatch 的 attn/MLP 计算并行？
4. `schedule_plan` 如何在 forward 与 backward 之间传递？Loss 何时计算？
5. `--delay-wgrad-compute` 如何改变 autograd 与 DDP grad sync 时机？
6. VPP / `overlap_p2p_comm` 如何与 MoE overlap 叠加？
7. 文献中的 warmup +1、delay-wgrad、选型理由分别对应哪段源码？

---

## 源码地图（按层次）

```text
配置层
  megatron/training/arguments.py
  megatron/core/transformer/transformer_config.py
  megatron/core/model_parallel_config.py

训练入口
  pretrain_gpt.py :: forward_step(return_schedule_plan=True)

调度分叉
  megatron/core/pipeline_parallel/schedules.py
  megatron/core/pipeline_parallel/combined_1f1b.py

Schedule 基础设施
  megatron/core/pipeline_parallel/utils.py

Plan 构建
  megatron/core/models/gpt/gpt_model.py :: build_schedule_plan()
  megatron/core/models/gpt/fine_grained_callables.py
  megatron/core/models/common/model_chunk_schedule_plan.py

Plan 执行
  model_chunk_schedule_plan.py :: TransformerModelChunkSchedulePlan.run()
  model_chunk_schedule_plan.py :: TransformerLayerSchedulePlan.run()

配套：wgrad 延迟 + DDP
  megatron/core/extensions/transformer_engine.py
  megatron/core/distributed/distributed_data_parallel.py

验证
  tests/unit_tests/a2a_overlap/
```

---

## 第 0 章：前置知识、文献背景与对照基线

**目的**：建立「不开 overlap 时是什么样」的对照，并从文献理解 **为何选 Interleaved 1F1B + VPP** 路线，避免直接在 fine-grained 调度里迷路。

### 0.0 术语与文献名称对照

| 文献 / 文档中的叫法 | Megatron 中的对应 |
| --- | --- |
| Interleaved 1F1B based A2A communication and computation overlap | `--overlap-moe-expert-parallel-comm` |
| 1F1B A2A Overlap（ROCm Feature 4） | 同上 |
| Batch-Level EP-A2A hiding（MoE README） | 同上 |
| DualPipe（DeepSeek-V3） | **不同实现**；本功能借鉴其 batch 间 overlap 思想，但走 1F1B 调度 |

### 0.1 问题规模（文献）

- Fine-grained MoE、EP 较大 → 跨机 A2A 难避免（NVIDIA 博客）
- DeepSeek-V3：EP A2A 可占端到端约 **50%**（NVIDIA 博客引用）
- dots.llm1：128 routed + 2 shared experts，在 Cybertron（Megatron-Core）上训练，§3.1 使用本 overlap

**读源码前应先接受**：优化目标是 **用 attn/MLP 计算掩盖 EP A2A**，不是改 EP 算法本身。

### 0.2 业界方案谱系（读代码时的定位）

| 类型 | 代表 | 与本提纲的关系 |
| --- | --- | --- |
| microbatch **内** A2A ∥ expert GEMM | Tutel、FasterMoE | **正交**；本功能解决 A2A **长于** expert 计算时 batch 内 overlap 不够 |
| microbatch **内** block 级 | AMPipe | **不同路线**；需改 attention 分块 |
| microbatch **间** | DualPipe | **对照组**；本实现是 1F1B 版 batch 间 overlap |
| microbatch **间** | **本功能** | 提纲主体：combined 1F1B + schedule plan |

### 0.3 为何 Megatron 选 VPP + warmup +1（文献 → 后续章节）

NVIDIA 博客 / dots.llm1 的关键设计链（读代码时按此顺序验证）：

1. **non-interleaved 1F1B 不行**：末 stage 稳态 F/B 有依赖；warmup +1 会导致 activation 峰值过高 → 对应 **§1.4 必须 VPP**
2. **Interleaved 1F1B + warmup +1**：稳态第一个 microbatch 的 F 提前到 warmup → **§2.5** `num_warmup_microbatches += 1`
3. **bubble 与 vanilla VPP 相同、activation 峰值基本不变** → 读 `get_pp_rank_microbatches()` 时对照文献
4. **Fine-grained F/B 交错 + 可选 dw 拆分** → **§8–§9** layer/chunk `run()`，**§12** delay-wgrad

### 0.4 与 DualPipe 的 trade-off（读代码时的预期）

| 维度 | DualPipe | 本功能（源码实现） |
| --- | --- | --- |
| 参数内存 | ~2× | 无额外 weight 副本 |
| Activation | ~PP+1 | VPP 下 warmup +1 但峰值基本不变 |
| Pipeline bubble | 文献估算较低 | 与 vanilla VPP **相同** |
| 调度复杂度 | 新调度器 | 扩展 `schedules.py` + `combined_1f1b.py` |

详见概览文档 **§9**。

### 0.5 代码对照基线（必读）

| 小节 | 内容 | 主要源码 / 文档 |
| --- | --- | --- |
| 0.5.1 | MoE EP 的 dispatch / combine 与普通 forward 路径 | `megatron/core/transformer/moe/moe_layer.py` |
| 0.5.2 | 普通 1F1B 在 pipeline 维度如何重叠 microbatch | `schedules.py`；`../1f1b_pipeline_parallel_schedule.md` |
| 0.5.3 | VPP 与 virtual microbatch 索引 | `schedules.py`；`../interleaved_1f1b_vpp_schedule.md` |
| 0.5.4 | `combined_1f1b.py` 文件头注释与 MoE README §Batch-Level EP-A2A | 本功能在 MCore 中的官方描述 |

**读完应理解**：overlap 不是新并行维度，而是在现有 1F1B 上再拆细 MoE 层内部计算/通信；文献解释 **为什么** 必须 VPP + warmup +1，源码解释 **怎么实现**。

---

## 第 1 章：配置、Flag 与启用约束

**目的**：弄清 flag 如何流入 runtime，以及哪些组合合法。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 1.1 | CLI flag 定义与 `delay_wgrad_compute` | `arguments.py`：`--overlap-moe-expert-parallel-comm` |
| 1.2 | `TransformerConfig` / `ModelParallelConfig` 字段 | `transformer_config.py`，`model_parallel_config.py` |
| 1.3 | 启动时 assert：EP、dispatcher、精度、torch 版本 | `TransformerConfig.__post_init__()` |
| 1.4 | PP>1 必须 VPP；与 recompute / shared-expert overlap 互斥 | 同上；**文献**：non-interleaved warmup 膨胀 → 概览 §3.3 |
| 1.5 | `CUDA_DEVICE_MAX_CONNECTIONS` 与 TP/CP 的 warning | `arguments.py` validate 段 |
| 1.6 | functional test 中的典型配置 | `tests/functional_tests/test_cases/moe/*a2a_ovlp*` |

**读完应理解**：为什么 `allgather` dispatcher、non-interleaved PP、full recompute 不能开 overlap。

---

## 第 2 章：调度入口——从哪里切到 combined 路径

**目的**：跟踪 `get_forward_backward_func()` 到 combined 1F1B 的分叉条件。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 2.1 | 三种 forward-backward 调度入口总览 | `schedules.py :: get_forward_backward_func()` |
| 2.2 | PP=1：`forward_backward_no_pipelining()` 中的 flag 判断 | `schedules.py` ~L575 |
| 2.3 | VPP：`forward_backward_helper_wrapper()` 中的 flag 判断 | `schedules.py` ~L1302 |
| 2.4 | `forward_only` 为何不走 combined 路径 | 上述两处 `and not forward_only` |
| 2.5 | VPP warmup 多 1 个 virtual microbatch 的原因 | `schedules.py :: get_pp_rank_microbatches()`；**文献**：NVIDIA 博客图 2、dots.llm1 §3.1、ROCm Feature 4 |

**读完应理解**：combined 路径只替换 **steady 阶段的 forward/backward 计算原语**，warmup/cooldown 框架不变；**warmup +1 是文献与源码的交汇点**，不是随意 magic number。

---

## 第 3 章：Batch 级 combined 1F1B

**目的**：理解「哪两个 microbatch 被合并到同一步」。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 3.1 | PP=1 四阶段 schedule（F0 / B0+F1 / … / BN） | `combined_1f1b.py :: combined_1f1b_schedule_for_no_pipelining()` |
| 3.2 | 首、末 microbatch 为何不 overlap | 同上：第一次只 f_model，最后一次只 b_model |
| 3.3 | 中间步的 `no_sync_func()` 与 DDP grad sync | 同上 `with no_sync_func()` |
| 3.4 | VPP：`combined_1f1b_schedule_for_interleaved_pipelining()` | 如何把 helper preprocess/postprocess 与 combined step 合并 |
| 3.5 | `combined_forward_backward_step()` 总览 | 函数签名、输入输出、与 `forward_step`/`backward_step` 的对应 |

**读完应理解**：batch 级只决定 `(f_microbatch, b_microbatch)` 配对；层内 overlap 在下一层实现。

---

## 第 4 章：Schedule 基础设施——Node、Stream、Event

**目的**：读懂 fine-grained 调度的「运行时原语」。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 4.1 | `AbstractSchedulePlan` 协议 | `utils.py :: AbstractSchedulePlan` |
| 4.2 | `set_streams()` / `get_comp_stream()` / `get_comm_stream()` | 全局双 stream 初始化（只 init 一次） |
| 4.3 | `stream_acquire_context()` 与共享 `Event` | 跨 stream 保序机制 |
| 4.4 | `ScheduleNode`：forward / backward / `free_input` | detach input、viewless tensor、`resize_(0)` 释显存 |
| 4.5 | `NoopScheduleNode`：Dense 层的占位 node | 为何 dispatch/combine 为空操作 |
| 4.6 | NVTX range 与 profiling 切入点 | 各 node / layer 上的 `nvtx.range_push` |

**读完应理解**：每个 sub-module 不是直接调 `layer.forward()`，而是包在 `ScheduleNode` 里按 stream 调度。

---

## 第 5 章：Plan 构建（一）——训练脚本与 GPTModel 入口

**目的**：从 `pretrain_gpt.py` 到 `build_schedule_plan()` 的衔接。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 5.1 | `forward_step(..., return_schedule_plan=True)` 分支 | `pretrain_gpt.py` |
| 5.2 | 为何只有 GPT 预训练接入；`GPTModel` assert | `combined_1f1b.py` |
| 5.3 | `GPTModel.build_schedule_plan()` | 返回 `TransformerModelChunkSchedulePlan` |
| 5.4 | `build_schedule_plan()` vs `model()`：构建 plan 时做了什么、没做什么 | `TransformerModelChunkSchedulePlan.__init__()` |

**读完应理解**：forward preprocess 阶段得到的是 **plan 对象**，不是最终 logits；计算推迟到 `run()`。

---

## 第 6 章：Plan 构建（二）——fine_grained_callables

**目的**：弄清一层 Transformer/MoE 如何拆成 5～6 个 callable。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 6.1 | `build_layer_callables()` 总览 | 支持的 layer 类型：`TransformerLayer`、`MultiTokenPredictionLayer` |
| 6.2 | MoE 五段：`attn / post_attn / dispatch / mlp / combine` | `build_transformer_layer_callables()` |
| 6.3 | Dense 层：`mlp_wrapper` + Noop dispatch/combine | 同上 |
| 6.4 | 各 submodule 调用的底层方法 | `_forward_attention`、`router_and_preprocess`、`dispatch`、`combine` 等 |
| 6.5 | `submodule_combine_forward` 中 combine 与 `mlp_bda` 的顺序 | 注释：combine 必须先于 bda，否则 SM 竞争 |
| 6.6 | `TransformerLayerNode`：`detach()`、autograd 局部反传 | `backward_impl`、`backward_dw()` |
| 6.7 | `should_free_input()` 与显存策略 | MoE vs DeepEP 差异 |
| 6.8 | MTP layer：`build_mtp_layer_callables()` 额外 preprocess/postprocess | MTP 约束（MoE only、无 cross-attn） |
| 6.9 | Shared expert 执行顺序变化 | `transformer_config.py` 注释；`post_attn` / `shared_experts_compute` |

**读完应理解**：callable 是「可被 ScheduleNode 调度的函数片段」，不是新的 Module 类。

---

## 第 7 章：Plan 构建（三）——ModelChunkSchedulePlan 组装

**目的**：理解 chunk 级 plan 如何把多层 node 串起来。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 7.1 | `ModelChunkState`：跨 node 共享的状态 | input_ids、rotary emb、mtp_hidden_states 等 |
| 7.2 | `PreProcessNode`：embedding + RoPE | `fine_grained_callables.py` |
| 7.3 | `PostProcessNode`：final layernorm + output layer | forward；backward 在 chunk `run()` 开头 |
| 7.4 | `TransformerLayerSchedulePlan.__init__()` | 为每层创建 node 并绑定 stream |
| 7.5 | MTP layer 追加到 `_transformer_layers` | `is_first_layer` / `is_last_layer` extra_args |
| 7.6 | `delay_wgrad_compute` 如何传入 node | `extra_args["delay_wgrad_compute"]` |

**读完应理解**：一个 microbatch 对应一个 `TransformerModelChunkSchedulePlan` 实例（含该 chunk 全部 layer plan）。

---

## 第 8 章：Plan 执行（一）——Layer 级 1F1B

**目的**：精读 MoE A2A overlap 的核心循环。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 8.1 | `TransformerLayerSchedulePlan.run(f_layer, b_layer, ...)` 签名与返回值 | |
| 8.2 | 逐步骤对照：comm_stream vs comp_stream 时间线 | 源码 ~L198–L236 |
| 8.3 | 关键 overlap 窗口 1：`dispatch_fwd` ∥ `mlp_bwd` | 步骤 5–6 |
| 8.4 | 关键 overlap 窗口 2：`mlp_fwd` ∥ `combine_bwd` | 步骤 2–9 |
| 8.5 | `delay_wgrad` 插入点：`mlp.backward_dw()` 在 dispatch 之间 | 步骤 7；**文献**：NVIDIA 博客图 3（A2A > 计算时 dw 拆分） |
| 8.6 | `attn.backward_dw()` 延迟到 chunk 末尾的原因 | `is_last_layer_in_bwd` 参数 |
| 8.7 | FP8：`get_fp8_context()`  per-layer 包装 | delayed vs 非 delayed recipe |
| 8.8 | 仅 f_layer 或仅 b_layer 的路径（首/末 microbatch） | `f_layer=None` 或 `b_layer=None` |

**建议配图**：每层一条双 stream 甘特图（forward microbatch vs backward microbatch）。

---

## 第 9 章：Plan 执行（二）——Chunk 级 1F1B

**目的**：理解多层如何镜像配对，以及与 P2P hook 的挂接。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 9.1 | `TransformerModelChunkSchedulePlan.run()` 六阶段总览 | Phase 0–6 注释 |
| 9.2 | Phase 0：pre_forward → pre_process.forward → pre_backward → post_process.backward | |
| 9.3 | Phase 1–4：layer 镜像配对 `forward[i]` + `backward[L-1-i]` | `overlapped_layers` 循环 |
| 9.4 | 剩余层：仅 backward 或仅 forward 的尾循环 | |
| 9.5 | Phase 5：`post_forward` on **comm_stream**；`post_backward` on **comp_stream** | VPP P2P overlap |
| 9.6 | Phase 6：first layer `attn.backward_dw()` → post_process.forward → pre_process.backward | |
| 9.7 | `record_current_stream()` / `wait_current_stream()` / `release_state()` | 同步与内存释放 |

**读完应理解**：chunk 级负责「哪两层在同一时刻配对」；layer 级负责「配对层内部如何交错」。

---

## 第 10 章：Loss、Backward 与 Forward 后处理

**目的**：补齐 schedule plan 之外的 autograd 链路。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 10.1 | combined compute 之后才算 loss | `combined_forward_backward_step()` forward postprocess |
| 10.2 | `ScheduleNode(loss_func)` 包装 loss | 与 transformer body 分离的原因 |
| 10.3 | `output_tensor.schedule_plan` / `output_tensor.loss_func` 挂载 | 供后续 backward 取回 |
| 10.4 | backward preprocess：从 `b_output_tensor` 恢复 plan | `schedule_plan = None` 防止重复 use |
| 10.5 | 先 `torch.autograd.backward(loss)`，再 `loss_node.get_grad()` | loss head 与 body 反传顺序 |
| 10.6 | `forward_step_calc_loss()` 与 token 计数 | 与普通 forward_step 的一致性 |
| 10.7 | outer FP8 context（delayed recipe） | `use_outer_fp8_context` |

**读完应理解**：Loss 不在 `TransformerModelChunkSchedulePlan.run()` 内部；body 与 head 分两段反传。

---

## 第 11 章：与 VPP / Pipeline P2P 的集成

**目的**：三重 overlap——PP P2P + EP A2A + 计算。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 11.1 | `forward_backward_helper_wrapper` 如何把 hook 传给 combined 路径 | `schedules.py` |
| 11.2 | `pp_pre_forward` / `pp_post_forward`：recv 同步 + async send | steady 阶段 ~L1564 |
| 11.3 | `pp_pre_backward` / `pp_post_backward` | |
| 11.4 | 开 `overlap_p2p_comm` vs 不开的行为差异 | combined 路径均生效，hook 可选 |
| 11.5 | `deallocate_output_tensor` 与 schedule plan 的交互 | |
| 11.6 | virtual microbatch id → model chunk id 映射 | `get_model_chunk_id()` |

**关联文档**：`../interleaved_1f1b_vpp_schedule.md`

---

## 第 12 章：`--delay-wgrad-compute` 全链路

**目的**：wgrad 拆分如何服务 overlap 窗口。

**文献动机（先读再读源码）**：NVIDIA 博客图 3 — 当 EP A2A 耗时超过 attn/MLP 时，仅交错 F/B 计算仍无法盖住反向 dispatch/combine；`B/dispatch` 只依赖 **dx**，拆分 **dw** 后可把反向 A2A 提前，comp stream 上增加 **W/mlp** 参与 overlap。ROCm Feature 4 同样建议在通信主导规模下拆分 dgrad/wgrad。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 12.0 | 文献中的 dw 拆分 vs DualPipe 的 W 阶段 | 概览 §7.1、§9.1 |
| 12.1 | TE 层 `delay_wgrad_compute` 参数传递 | `transformer_engine.py` |
| 12.2 | `backward()` 只算 dgrad；`backward_dw()` 算 wgrad | TE Module API |
| 12.3 | schedule 中 `mlp.backward` / `mlp.backward_dw` 拆分插入点 | `TransformerLayerSchedulePlan.run()` |
| 12.4 | first layer `attn.backward_dw()` 延迟到 chunk Phase 6 | 与 P2P overlap |
| 12.5 | DDP：`skip_backward_post_hook` 与 hook 注册迁移 | `distributed_data_parallel.py` |
| 12.6 | `overlap_grad_reduce` + delay_wgrad 的 TE 版本要求 | `arguments.py` |

**读完应理解**：delay-wgrad 是可选优化，但改变了 grad sync 触发点，必须与 DDP/TE 配合读。

---

## 第 13 章：DeepEP、Mixed Dense/MoE、Selective Recompute

**目的**：覆盖特殊模型配置下的分支行为。

| 小节 | 内容 | 主要源码 / 函数 |
| --- | --- | --- |
| 13.1 | `moe_enable_deepep`：dispatch input 不 free、autograd 边切断 | `fine_grained_callables.py` |
| 13.2 | `flex` dispatcher 与 DeepEP | `moe_layer.py` |
| 13.3 | `moe_layer_freq` 混合 Dense/MoE 层 | Noop dispatch/combine |
| 13.4 | selective recompute + overlap 共存 | functional test；禁止 full recompute 的原因 |
| 13.5 | `recompute_pre_mlp_layernorm` 在 overlap 路径下的行为 | dispatch forward 段 |

---

## 第 14 章：单元测试与调试

**目的**：用测试反向理解语义正确性。

| 小节 | 内容 | 主要源码 |
| --- | --- | --- |
| 14.1 | `test_schedule_layer_1f1b.py`：单层 capture 对比 | layer 级数值等价 |
| 14.2 | `test_schedule_chunk_1f1b.py`：chunk + 双 microbatch | chunk 级数值等价 |
| 14.3 | `a2a_overlap/utils.py :: compare_captures()` | 梯度逐 tensor 对比 |
| 14.4 | deterministic 测试环境变量 | `deterministic_mode()` context |
| 14.5 | 推荐 profiling：NVTX、`iteration-time` metric | functional test YAML |

---

## 第 15 章：端到端时序串讲（综合案例）

**目的**：用具体配置把各章串起来。

| 小节 | 场景 | 要点 |
| --- | --- | --- |
| 15.1 | PP=1, EP=4, 4 microbatches | 最简单：仅 batch + layer 两级 overlap |
| 15.2 | PP=2, VPP=2, EP=4, overlap_p2p | 三重 overlap + 额外 warmup；对照 NVIDIA 博客 interleaved 图 |
| 15.3 | 开 delay-wgrad + overlap_grad_reduce | wgrad / DP 通信时机；对照 NVIDIA 图 3 |
| 15.4 | MTP num_layers=1 + MoE | 六段 callable + mtp_post_process |
| 15.5 | dots.llm1 量级 MoE（128 experts, EP 跨机） | 文献 §3.1 与 MCore flag 的配置映射 |

**建议**：每案例画一张「macro（pipeline step）→ meso（chunk phase）→ micro（layer stream）」三层时序图。

---

## 附录 A：关键数据结构速查

| 名称 | 文件 | 含义 |
| --- | --- | --- |
| `TransformerModelChunkSchedulePlan` | `model_chunk_schedule_plan.py` | 一个 microbatch 在一个 model chunk 上的完整 plan |
| `TransformerLayerSchedulePlan` | 同上 | 单层上的 5～6 个 node |
| `TransformerLayerNode` | `fine_grained_callables.py` | 绑定 callable + stream 的可调度 node |
| `ModelChunkState` / `TransformerLayerState` | 同上 / `model_chunk_schedule_plan.py` | node 间共享的中间状态 |
| `AbstractSchedulePlan` | `utils.py` | combined 1F1B 与 model 的协议接口 |

---

## 附录 B：关键函数调用链（简表）

```text
training loop
  └─ get_forward_backward_func()
       ├─ [PP=1] forward_backward_no_pipelining
       │    └─ combined_1f1b_schedule_for_no_pipelining
       │         └─ combined_forward_backward_step (×N)
       └─ [VPP] forward_backward_pipelining_with_interleaving
            └─ forward_backward_helper_wrapper (steady)
                 └─ combined_1f1b_schedule_for_interleaved_pipelining
                      └─ combined_forward_backward_step
                           ├─ forward_step_func(..., return_schedule_plan=True)
                           │    └─ GPTModel.build_schedule_plan()
                           └─ TransformerModelChunkSchedulePlan.run(f, b)
                                └─ TransformerLayerSchedulePlan.run(f_layer, b_layer) × layers
```

---

## 附录 C：分章文档规划（待写）

| 章节 | 建议文件名 | 状态 |
| --- | --- | --- |
| 概览 | `overlap_moe_expert_parallel_comm.md` | 已有 |
| 提纲 | `ep_a2a_overlap_code_walkthrough_outline.md` | 本文 |
| 第 0 章（文献） | 含于概览 + 本文 §0 | 已有 |
| 第 1–2 章 | `01_config_and_entry.md` | 待写 |
| 第 3–4 章 | `02_combined_1f1b_and_schedule_node.md` | 待写 |
| 第 5–7 章 | `03_schedule_plan_build.md` | 待写 |
| 第 8–9 章 | `04_schedule_plan_run.md` | 待写 |
| 第 10–11 章 | `05_loss_p2p_integration.md` | 待写 |
| 第 12–13 章 | `06_delay_wgrad_and_special_cases.md` | 待写 |
| 第 14–15 章 | `07_tests_and_e2e_examples.md` | 待写 |

---

## 附录 D：文献段落 ↔ 源码章节对照

读文献时可直接跳到对应源码章节：

| 文献位置 | 论述要点 | 本提纲章节 | 概览文档 |
| --- | --- | --- | --- |
| NVIDIA 博客 §microbatch 内/间方案对比 | 为何选 batch 间 1F1B | **§0.2** | §1.2 |
| NVIDIA 博客 §Interleaved 1F1B | warmup +1、bubble/显存不变 | **§0.3、§2.5** | §6.1–6.2 |
| NVIDIA 博客 §Fine-grained + 图 3 | comp/comm 双 stream、dw 拆分 | **§4、§8、§12** | §4.3、§7.1 |
| NVIDIA 博客 §与 DualPipe 对比 | bubble、内存 trade-off | **§0.4** | §9.1 |
| dots.llm1 §3.1 | MCore 合入、生产验证 | **§0.1、§15.5** | 文首、§9.3 |
| ROCm Feature 4 | warmup +1、dgrad/wgrad 拆分 | **§2.5、§12** | §6、§7 |
| MoE README Batch-Level EP-A2A | flag 与 `--delay-wgrad-compute` | **§1.1、§12** | §7、§8.2 |

---

## 建议阅读顺序

```text
已有概览 (overlap_moe_expert_parallel_comm.md) — 含文献背景与 DualPipe 对比
    → 第 0 章（文献 + 对照基线；附录 D 作速查）
    → 第 1–2 章（配置与入口；重点 §2.5 warmup +1）
    → 第 4 章（ScheduleNode 原语，否则后面 run() 难读）
    → 第 3 章（batch 级 combined）
    → 第 5–7 章（plan 构建）
    → 第 8–9 章（plan 执行，核心；对照 NVIDIA 图 3 理解 §8.5）
    → 第 10–11 章（loss + P2P）
    → 第 12 章（delay-wgrad；通信主导时建议必读）
    → 第 14–15 章（测试与串讲）
```

若时间有限，**最小核心路径**：概览 §1–§3 → 提纲 **§0.3** → **§2 → §4 → §3 → §8 → §9 → §10**。

若从文献入手：**NVIDIA 博客全文 → 附录 D → §2.5 + §8 + §12**。
