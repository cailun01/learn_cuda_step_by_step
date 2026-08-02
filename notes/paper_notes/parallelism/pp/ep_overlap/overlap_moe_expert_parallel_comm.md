# `--overlap-moe-expert-parallel-comm` 详解

本文解释 Megatron-LM 中 `--overlap-moe-expert-parallel-comm` 的作用、实现路径和启用约束。该功能在 Megatron-Core 中称为 **Interleaved 1F1B based A2A communication and computation overlap**（NVIDIA 技术博客 / dots.llm1 技术报告中的同一方案），核心思路是：在 1F1B 稳态阶段把 **相邻 microbatch 之间的 EP All-to-All 通信**与 **另一个 microbatch 的 attention / MLP 计算**交错执行；细粒度调度借鉴 DeepSeek-V3 **DualPipe** 的 batch 间 overlap 思想，但实现上基于现有 **Interleaved 1F1B（VPP）** 框架扩展，而非重写 DualPipe 调度器。

> 分章源码详解提纲见：[ep_a2a_overlap_code_walkthrough_outline.md](./ep_a2a_overlap_code_walkthrough_outline.md)

**参考文献（OCR Markdown，位于 Megatron 仓库外）：**

- [基于 1F1B 的 MoE A2A 通信计算 Overlap - NVIDIA 技术博客](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/基于%201F1B%20的%20MoE%20A2A%20通信计算%20Overlap%20-%20NVIDIA%20技术博客.pdf_by_PaddleOCR-VL-1.6.md)（NVIDIA × 小红书 Agi Infra，Megatron-Core 合入说明）
- [dots.llm1 Technical Report §3.1](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/dots.llm1%20Technical%20Report.pdf_by_PaddleOCR-VL-1.6.md)（Cybertron / Megatron-Core 生产实践）
- [MoE Training Best Practices on AMD GPUs — Feature 4: 1F1B A2A Overlap](/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/MoE%20Training%20Best%20Practices%20on%20AMD%20GPUs%20—%20ROCm%20Blogs.pdf_by_PaddleOCR-VL-1.6.md)（ROCm 侧功能说明与配置指引；Primus 侧对应文档见 [`Primus/examples/moe_package/README.md`](file:///home/cailun/codes/deep_learning/mlsys/Primus/examples/moe_package/README.md) §Feature 4）

对应源码：

- `megatron/training/arguments.py`
- `megatron/core/pipeline_parallel/combined_1f1b.py`
- `megatron/core/pipeline_parallel/utils.py`（`ScheduleNode`、双 stream、Event 同步）
- `megatron/core/models/common/model_chunk_schedule_plan.py`
- `megatron/core/models/gpt/fine_grained_callables.py`
- `megatron/core/pipeline_parallel/schedules.py`
- `megatron/core/distributed/distributed_data_parallel.py`（`delay_wgrad_compute` 与 DDP hook）
- `tests/unit_tests/a2a_overlap/`（数值正确性单测）

## 1. 它解决什么问题

MoE 训练里，Expert Parallelism 需要在不同 EP rank 之间做 token dispatch / combine，底层通常是 All-to-All。这类通信往往和 attention、MLP 计算串行执行，GPU 会在通信阶段空等。

普通 1F1B 只在 pipeline 维度重叠 microbatch：一个 microbatch forward 的同时，另一个 microbatch backward。MoE 层内部的 EP A2A 仍然嵌在单个 forward/backward 里，无法和别的 microbatch 的计算重叠。

`--overlap-moe-expert-parallel-comm` 在 batch 级别进一步重叠：

```text
microbatch i+1 的 forward 中的 EP A2A
    与
microbatch i 的 backward 中的 attention / MLP 计算
```

`combined_1f1b.py` 的注释写得很直接：

```text
EP A2A in forward step is hidden by the attention/mlp computation in the backward step,
and vice versa.
```

### 1.1 问题规模（为何值得做）

文献中的共同判断：

- Fine-grained MoE、EP size 较大时，**跨机 A2A 几乎不可避免**；
- DeepSeek-V3 训练统计显示，EP A2A 可占端到端时间约 **50%** 量级；
- 传统做法下 dispatch / combine 与 forward/backward **串行**，通信阶段 GPU 空等。

因此优化方向是：在 **不改动 EP 算法本身** 的前提下，用 **计算掩盖通信**。

### 1.2 业界相关方案（文献归纳）

| 类型 | 代表 | 思路 | 主要局限（文献观点） |
| --- | --- | --- | --- |
| **microbatch 内** overlap | MiniMax-01、FasterMoE、Tutel | EP A2A 与 **expert MLP** 重叠 | 计算需长于通信；跨机 A2A 更长时效果下降 |
| **microbatch 内** block 级 | AMPipe | Attention+MLP 分 block，block 间 A2A 与计算重叠 | 需改 attention 分块；可能与 CP 等策略冲突 |
| **microbatch 间** overlap | DeepSeek-V3 **DualPipe** | 两 microbatch 的 F/B 之间 A2A 与 attn/MLP 精细交错 | 调度复杂、难 debug；Megatron 接入需大范围重构；**参数内存约 2×** |
| **microbatch 间** overlap | **本功能（1F1B + A2A overlap）** | 在 Interleaved 1F1B 稳态做相邻 microbatch F/B 间 overlap | PP>1 必须 VPP；bubble 略高于 DualPipe，但 **无额外参数副本** |

Megatron 选型逻辑（NVIDIA 博客 / dots.llm1）：DualPipe 的核心价值是创造 batch 间 overlap **机会**；同等机会下，**基于现有 1F1B + VPP 扩展** 更易维护，且 activation 峰值可控。

### 1.3 本 flag 在 Megatron 中的名称

CLI 为 `--overlap-moe-expert-parallel-comm`；MoE README 中亦称 **Batch-Level EP-A2A hiding**。与文献中 “Interleaved 1F1B based communication and computation overlap”“1F1B A2A Overlap” 指同一实现。

## 2. 一句话定义

开启 `--overlap-moe-expert-parallel-comm` 后，Megatron 不再走“整层 forward 再整层 backward”的路径，而是：

1. 把 Transformer/MoE 层拆成更细粒度的 schedule node。
2. 用 `comp_stream` 和 `comm_stream` 两条 CUDA stream 分别跑计算和通信。
3. 在 1F1B steady 阶段，把两个不同 microbatch 的 forward/backward 合并调度。

因此它是 **MoE EP A2A 通信隐藏**，叠加在 **1F1B batch 级重叠** 之上。

## 3. 它会改哪条调度路径

`schedules.py` 里，只有开启该 flag 且不是 `forward_only` 时，才会进入 combined 1F1B 路径。

### 3.1 无 pipeline（PP=1）

`forward_backward_no_pipelining()` 会调用：

```text
combined_1f1b_schedule_for_no_pipelining()
```

调度模式：

```text
Phase 0: microbatch 0 forward
Phase 1: microbatch 0 backward + microbatch 1 forward
Phase 2: microbatch 1 backward + microbatch 2 forward
...
Phase N: microbatch N-1 backward
```

第一个 microbatch 只 forward，最后一个 microbatch 只 backward，中间每一步都是 1F1B。

### 3.2 Interleaved pipeline / VPP

`forward_backward_pipelining_with_interleaving()` 的 `forward_backward_helper_wrapper()` 会调用：

```python
combined_1f1b_schedule_for_interleaved_pipelining()
```

它把 VPP 里的 `forward_step_helper()` 和 `backward_step_helper()` 合并成一次 `combined_forward_backward_step()`。pipeline 维度的 warmup/steady/cooldown 不变，但 steady 中每个 virtual microbatch 的 forward/backward 内部会走 fine-grained MoE overlap 调度。

### 3.3 普通 non-interleaved PP（PP>1 且无 VPP）

**不支持**（配置校验会直接拒绝）。文献解释了 **工程原因**，不仅是「未实现」：

1. **数据依赖**：原始 1F1B 在最后一个 PP stage 的稳态阶段，相邻 microbatch 的 forward 与 backward 之间存在依赖，**无法**在稳态做 F/B 间的 EP A2A overlap。
2. **warmup +1 的代价**：若在 non-interleaved 1F1B 上强行把稳态第一个 microbatch 的 forward 提前到 warmup（warmup +1），由于 stage 间仍有 pipeline 依赖，各 rank 需同步增大 warmup，**activation 峰值显存过高**。
3. **Interleaved 1F1B 为何可行**：VPP 下 F 增 activation 的同时 B 在释放 activation；文献结论：**bubble rate 与 vanilla VPP 一致**，**峰值 activation 基本不变**（NVIDIA 博客图 2；dots.llm1 §3.1）。

配置校验：

```python
if pipeline_model_parallel_size > 1:
    virtual_pipeline_model_parallel_size must be specified
```

也就是说，开启 EP A2A overlap 时，若使用 pipeline parallelism，必须同时开 VPP。

## 4. 核心实现：Schedule Plan

`megatron/core/models/common/model_chunk_schedule_plan.py` 与本功能**联系非常紧密**：它是 `--overlap-moe-expert-parallel-comm` 的**核心执行引擎**，不是旁路辅助代码。没有它，combined 1F1B 只有 batch 级框架，无法实现 MoE EP A2A 的层内细粒度重叠。

### 4.0 `model_chunk_schedule_plan.py` 与 overlap 的关系

#### 文件本身不读 flag，但只在开 flag 时被调用

`model_chunk_schedule_plan.py` 内部**没有**直接检查 `overlap_moe_expert_parallel_comm`。但整条 combined 路径**只有**开启该 flag 且非 `forward_only` 时才会走到这里：

```text
不开 flag  →  model(...) 普通 forward/backward，本文件不会被实例化或调用
开 flag    →  build_schedule_plan() + TransformerModelChunkSchedulePlan.run()
```

#### 完整调用链

```text
--overlap-moe-expert-parallel-comm
    ↓
schedules.py
  forward_backward_no_pipelining()                    [PP=1]
  forward_backward_pipelining_with_interleaving()     [PP>1 + VPP]
    ↓
combined_1f1b.py
  combined_1f1b_schedule_for_*()
  combined_forward_backward_step()
    ↓
pretrain_gpt.py  forward_step(return_schedule_plan=True)
    ↓
GPTModel.build_schedule_plan()
    ↓
model_chunk_schedule_plan.py          ← 核心执行引擎
  TransformerModelChunkSchedulePlan   (chunk 级 1F1B)
  TransformerLayerSchedulePlan.run()  (layer 级 MoE A2A overlap)
```

`combined_1f1b.py` 在 combined compute 阶段显式调用该文件的 `run()`：

```python
# combined_1f1b.py
output_tensor = type(f_schedule_plan or b_schedule_plan).run(
    f_schedule_plan,
    b_schedule_plan,
    b_grad=b_grad,
    pre_forward=pre_forward,
    pre_backward=pre_backward,
    post_forward=post_forward,
    post_backward=post_backward,
)
```

其中 `f_schedule_plan` / `b_schedule_plan` 的类型就是 `TransformerModelChunkSchedulePlan`（实现 `AbstractSchedulePlan` 接口）。

#### 文件内两个类的分工

| 类 | 作用 | 与 overlap 的关系 |
| --- | --- | --- |
| `TransformerLayerSchedulePlan` | 把一层拆成 `attn / post_attn / moe_dispatch / mlp / moe_combine`，分别绑定 `comp_stream` 和 `comm_stream` | `run()` 实现 **MoE A2A 与 attn/MLP 的层内交错** |
| `TransformerModelChunkSchedulePlan` | 管理 chunk 的 preprocess、各 layer plan、postprocess | `run()` 实现 **chunk 级 F+B 配对**，并挂接 VPP 的 P2P hook |

层内 overlap 的注释直接写在该文件的 `TransformerLayerSchedulePlan.run()` 里：

```text
comm_stream: combine_bwd            | dispatch_fwd->dispatch_bwd  | combine_fwd
comp_stream: attn_fwd->post_attn_fwd| mlp_bwd->mlp_bwd_dw->mlp_fwd| post_attn_bwd->attn_bwd
```

#### 三层实现分工

可以把 overlap 实现拆成三层，职责边界清晰：

```text
combined_1f1b.py              batch 级：哪个 microbatch forward，哪个 backward（F(i+1)+B(i)）
model_chunk_schedule_plan.py  chunk/layer 级：F/B 配对后，层内/层间如何细粒度调度
fine_grained_callables.py     node 级：attn / dispatch / mlp 各自 forward/backward 算什么
```

- `combined_1f1b.py` 决定 **F(i+1) + B(i)** 在哪个 pipeline step 发生
- `model_chunk_schedule_plan.py` 决定 **F/B 配对之后，层内/层间怎么交错执行**
- `fine_grained_callables.py` 提供每个 schedule node 的具体计算函数

#### forward 产出的 schedule plan 如何跨 step 传递

forward 阶段 `build_schedule_plan()` 只**构建计划、不立即执行**；执行发生在 `combined_forward_backward_step()` 里。forward 完成后，`f_schedule_plan` 会被挂到 `output_tensor` 上：

```text
output_tensor.schedule_plan = f_schedule_plan
output_tensor.loss_func = loss_node
```

后续 backward 同一 microbatch 时，从 `b_output_tensor[0].schedule_plan` 取回，保证 forward/backward 使用同一套细粒度计算图。

### 4.1 从 `build_schedule_plan()` 开始

开启该选项后，`pretrain_gpt.py` 的 `forward_step()` 不再直接 `model(...)`，而是：

```python
schedule_plan = model.build_schedule_plan(...)
return schedule_plan, loss_func
```

`GPTModel.build_schedule_plan()` 返回 `TransformerModelChunkSchedulePlan`，里面保存：

- 输入 token / label / mask
- 每个 Transformer layer 的细粒度 schedule node
- preprocess / postprocess node

forward 不再立即算完整输出，而是先构建“可调度计划”。

### 4.2 一个 MoE Transformer Layer 被拆成 5 段

`build_transformer_layer_callables()` 把一层拆成：

```text
1. attn              计算
2. post_attn         计算（layernorm -> router -> dispatch preprocess）
3. moe_dispatch      通信（dispatch All2All）
4. mlp               计算（experts GEMM）
5. moe_combine       通信（combine All2All）
```

对应 `TransformerLayerSchedulePlan` 的 node：

```text
attn          -> comp_stream
post_attn     -> comp_stream
moe_dispatch  -> comm_stream
mlp           -> comp_stream
moe_combine   -> comm_stream
```

Dense 层没有 MoE，`moe_dispatch` / `moe_combine` 会变成 `NoopScheduleNode`。

### 4.3 层内 1F1B：两个 microbatch 交错执行

`TransformerLayerSchedulePlan.run(f_layer, b_layer, ...)` 是核心。当 forward 层和 backward 层都存在时，执行顺序是：

```text
comm_stream: combine_bwd            | dispatch_fwd -> dispatch_bwd | combine_fwd
comp_stream: attn_fwd -> post_attn_fwd | mlp_bwd -> mlp_bwd_dw -> mlp_fwd | post_attn_bwd -> attn_bwd
```

对应代码顺序：

```text
1. b_layer.mtp_post_process.backward
2. b_layer.moe_combine.backward
3. f_layer.attn.forward
4. f_layer.post_attn.forward
5. b_layer.mlp.backward
6. f_layer.moe_dispatch.forward
7. b_layer.mlp.backward_dw
8. b_layer.moe_dispatch.backward
9. f_layer.mlp.forward
10. f_layer.moe_combine.forward
11. f_layer.mtp_post_process.forward
12. b_layer.post_attn.backward
13. b_layer.attn.backward
14. b_layer.attn.backward_dw   # 非最后一层时
```

直观理解：

- 新 microbatch 的 `dispatch_fwd` 可以和旧 microbatch 的 `mlp_bwd` 并行。
- 新 microbatch 的 `mlp_fwd` 可以和旧 microbatch 的 `combine_bwd` 并行。

这就是 EP A2A 被 attention/MLP 计算“藏”起来的地方。

### 4.4 Model Chunk 级 1F1B

`TransformerModelChunkSchedulePlan.run()` 再往上包一层，对 chunk 内所有 layer 做 forward/backward 配对：

```text
Phase 0: p2p sync -> forward_preprocess -> p2p sync -> backward_postprocess
Phase 1: forward_layer[0] + backward_layer[L-1]
Phase 2: forward_layer[1] + backward_layer[L-2]
...
Phase 5: send_forward_recv_backward -> send_backward_recv_forward
Phase 6: backward_dw(first layer) -> forward_postprocess -> backward_preprocess
```

VPP 场景下，`pre_forward/post_forward/pre_backward/post_backward` hook 还会把 pipeline P2P 通信和 layer 内 overlap 叠在一起。例如 `post_forward()` 在 `comm_stream` 上执行，以便和 backward 的 attention wgrad 重叠。

## 5. `combined_forward_backward_step()` 做了什么

`combined_1f1b.py` 里的 `combined_forward_backward_step()` 把原来的 `forward_step()` 和 `backward_step()` 合并：

```text
forward preprocess
  -> build f_schedule_plan
backward preprocess
  -> 从 b_output_tensor 取出之前保存的 b_schedule_plan
combined compute
  -> TransformerModelChunkSchedulePlan.run(f_plan, b_plan, ...)
forward postprocess
  -> forward_step_calc_loss()
  -> 把 schedule_plan 和 loss_func 挂到 output_tensor 上，供后续 backward 使用
backward postprocess
  -> 收集 input_tensor.grad
```

一个重要细节：forward 输出的 `output_tensor` 会附带：

```text
output_tensor.schedule_plan = f_schedule_plan
output_tensor.loss_func = loss_node
```

backward 阶段再从 `b_output_tensor[0].schedule_plan` 取回计划，保证 forward/backward 使用同一套细粒度图。

## 6. 与 VPP warmup 的额外改动

VPP 下，`get_pp_rank_microbatches()` 在开启该 flag 时会 **多 warmup 1 个 virtual microbatch**：

```text
if overlap_moe_expert_parallel_comm:
    num_warmup_microbatches += 1
```

### 6.1 为什么要 warmup +1（文献 + 源码）

NVIDIA 博客与 dots.llm1 的表述一致：

- 目标：在 **steady 1F1B 阶段**，让参与 overlap 的 **forward microbatch** 与 **backward microbatch** 在 MoE A2A 上 **彼此独立**，从而可以把 `F(i+1)` 的 dispatch/combine 与 `B(i)` 的 attn/MLP 并行。
- 做法：把稳态阶段 **第一个 microbatch 的 forward 提前一个 step** 到 warmup 末尾执行（等价于 warmup +1）。
- non-interleaved 1F1B 上该思路会因 pipeline 依赖导致 warmup 膨胀、显存过高；**Interleaved 1F1B + VPP** 是文献推荐的最终方案。

源码注释（`schedules.py`）与上述一致：额外 forward 用于保证 steady 中每个 F/B 对的计算独立，避免 MoE overlap 调度依赖冲突。

### 6.2 对 bubble 与显存的影响（文献结论）

| 指标 | 相对 vanilla Interleaved 1F1B | 相对 DualPipe |
| --- | --- | --- |
| Pipeline bubble rate | **相同** | 多数 VPP 配置下 **接近**（VPP≈8 附近为 bubble 比值分界点） |
| Activation 峰值 | **基本不变**（F 增、B 减相抵） | DualPipe activation 约 **PP+1** 量级；本方案通常更省 |
| 参数内存 | 无额外副本 | DualPipe 约 **2× 参数**（双 weight 版本） |

ROCm 博客同样强调：warmup 多一次 forward 后，**bubble 不变、峰值显存几乎不变**，稳态 1F1B 阶段 communication 与 computation 可重叠。

## 7. 配套选项：`--delay-wgrad-compute`

`--delay-wgrad-compute` 是**可选**配套项：开 overlap **不必须**开 delay-wgrad；但反过来，开 delay-wgrad **必须**先开 `--overlap-moe-expert-parallel-comm`。

ROCm 博客与 NVIDIA 博客均指出：**通信占比更大时**，应进一步拆分 **input gradient（dgrad）** 与 **weight gradient（wgrad）** 计算，以扩大 overlap 窗口。Megatron 中对应 `--delay-wgrad-compute`。

### 7.1 何时需要拆分 wgrad（文献动机）

NVIDIA 技术博客（图 3）的核心论点：

- Baseline：comp stream 跑 F/B 计算，comm stream 跑 A2A；通过 module 级交错实现 batch 间 overlap。
- 当 **EP A2A 耗时 > 对应计算**（跨机常见）时，仅靠前向 attn/MLP 仍 **盖不住** 反向 dispatch/combine，通信会 **暴露**。
- **拆分 dw（wgrad）**：`B/dispatch`、`B/combine` 只依赖 **dx（dgrad）**，不依赖 wgrad；把 `mlp/attn` 的 wgrad 延后后，反向 dispatch 可 **提前启动**，comp stream 上可用于 overlap 的计算包括 **F/mlp + 部分 W/mlp**。

这与 DualPipe 中单独调度 “backward for weight（W）” 的思路一致；Megatron 通过 TE 的 `delay_wgrad_compute` + schedule plan 中的 `backward_dw()` 实现。

### 7.2 实现要点

它把 weight gradient 计算从 activation gradient 中拆出来，延迟到 `backward_dw()` 再执行。

普通 backward：

```text
backward() 同时算 dgrad 和 wgrad
```

开启 delay 后：

```text
backward() 只算 dgrad
backward_dw() 单独算 wgrad
```

在 `TransformerLayerSchedulePlan.run()` 里，`mlp.backward()` 和 `mlp.backward_dw()` 被拆开，中间插入 forward 的 `moe_dispatch`。这样 wgrad GEMM 不会占用 comp_stream 上与 A2A 重叠的窗口。

`TransformerModelChunkSchedulePlan.run()` 还会把第一个 layer 的 `attn.backward_dw()` 延迟到最后，以便和 pipeline P2P 通信重叠。

## 8. 启用约束

本节汇总源码里所有与 `--overlap-moe-expert-parallel-comm` 相关的约束。校验分散在 `transformer_config.py`、`arguments.py`、`combined_1f1b.py`、`pretrain_gpt.py` 等处；不满足硬性约束会在启动时直接 `assert` 失败。

### 8.1 硬性约束（启动时必须满足）

这些条件在 `TransformerConfig.__post_init__()` 里检查，任一不满足即报错退出。

#### MoE / EP 前提

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `expert_model_parallel_size > 1` | 必须开启 Expert Parallelism；`EP=1` 时没有跨 rank 的 A2A，overlap 无意义 |
| `num_experts` 已配置 | 必须是 MoE 模型（由 EP>1 间接要求） |
| `moe_token_dispatcher_type in ['alltoall', 'flex']` | 不支持默认的 `allgather` dispatcher；EP 场景本就用 alltoall/flex |

#### 精度与框架

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `bf16=True` 或 `fp16=True` | 不支持 fp32 纯精度训练 |
| `torch >= 2.6.0` | 低版本 A2A overlap 可能 hang（源码 TODO 标注待修复） |
| 不使用 `--use-legacy-models` | legacy 模型没有 `build_schedule_plan()`；combined 路径会调用 `return_schedule_plan=True`，legacy 路径无法工作 |

> MoE README 写明也支持 FP8 训练；`transformer_config` 未单独 assert fp8，但需配合 TE 的 FP8 路径。

#### Pipeline 调度

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `PP > 1` 时必须指定 VPP | `virtual_pipeline_model_parallel_size must be specified when pipeline_model_parallel_size > 1` |
| 不支持 non-interleaved PP | `PP>1` 且无 VPP 时，`get_forward_backward_func()` 仍走 `forward_backward_pipelining_without_interleaving()`，combined 路径不会被调用；配置校验会在启动阶段直接拒绝 |

支持的调度组合：

```text
PP=1                          -> combined_1f1b_schedule_for_no_pipelining()
PP>1 + VPP (interleaved)      -> combined_1f1b_schedule_for_interleaved_pipelining()
PP>1, 无 VPP                  -> 不支持
```

#### Activation Recompute

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `recompute_granularity != 'full'` | 禁止 full-layer activation checkpoint |
| `recompute_method is None` | 禁止 uniform/block 等 layer-block recompute |
| `recompute_num_layers is None` | 禁止指定 recompute 层数 |

**允许** selective recompute（`--recompute-granularity selective --recompute-modules ...`），functional test 已有 `PP=2 + VPP + selective recompute + overlap` 的配置。禁止的是 full / block 级整层重算，因其与 fine-grained schedule node 的执行顺序冲突。

#### 与其他 MoE overlap 互斥

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `moe_shared_expert_overlap=False` | 不能与 `--moe-shared-expert-overlap` 同时开；两种 overlap 调度逻辑冲突 |

Shared expert 本身可以存在（`--moe-shared-expert-intermediate-size`），只是不能开 shared-expert overlap。

#### MTP（Multi-Token Prediction）

| 条件 | 错误信息 / 说明 |
| --- | --- |
| `mtp_num_layers is None` 或 `== 1` | 只支持 1 层 MTP；多层 MTP 未实现 |
| MTP 层必须是 MoE | `MTP layer in a2a overlap only supports MoE layer for now` |
| 不支持 cross attention | `multi token prediction + cross attention is not yet supported` |
| 不支持 sequence packing | `multi token prediction + sequence packing is not yet supported` |

#### 支持的 Layer 类型

`build_layer_callables()` 只支持：

- `TransformerLayer`
- `MultiTokenPredictionLayer`

其他 layer 类型会 `raise ValueError("Unsupported layer type: ...")`。

### 8.2 `--delay-wgrad-compute` 的附加约束

`--delay-wgrad-compute` 是**可选**配套项（functional test 里也有只开 overlap、不开 delay-wgrad 的配置），但一旦开启，还有额外约束：

| 条件 | 来源 | 说明 |
| --- | --- | --- |
| 必须先开 `--overlap-moe-expert-parallel-comm` | `transformer_config.py` | 二者绑定，不能单独开 delay-wgrad |
| `transformer_impl == 'transformer_engine'` | `arguments.py` | local 实现不支持拆分 wgrad |
| `moe_use_legacy_grouped_gemm=False` | `transformer_config.py` | legacy GroupedMLP 不支持 delay wgrad |
| TE >= 2.3.0 | `transformer_engine.py` | `delay_wgrad_compute` 依赖 TE 的 delayed wgrad API |
| 若同时开 `--overlap-grad-reduce`：TE >= 2.8.0 | `arguments.py` | overlap grad reduce + delay wgrad 需要更新 TE |
| 若关闭 `--gradient-accumulation-fusion`：TE >= 2.7.0 | `arguments.py` | 无 grad acc fusion 时需要 TE 2.7+ |

不开 `--delay-wgrad-compute` 时，overlap 仍可工作，但 wgrad GEMM 与 dgrad 同在 `backward()` 里执行，comp_stream 上与 A2A 重叠的窗口更小。

### 8.3 运行时 / 调度行为约束

这些不一定在启动时 assert，但影响 overlap 是否真正生效。

| 约束 | 说明 |
| --- | --- |
| `forward_only=True` 时不走 combined 路径 | inference / eval 的 `forward_only` 模式忽略 overlap flag，仍用普通 forward |
| `num_microbatches >= 2` 才有实际 overlap | PP=1 时第一个 microbatch 只 forward、最后一个只 backward；`num_microbatches=1` 不会触发 F+B 配对 |
| VPP 下多 warmup 1 个 virtual microbatch | `num_warmup_microbatches += 1`，保证 steady 1F1B 中 forward/backward 计算彼此独立 |
| `checkpoint_activations_microbatch` 不支持 | `combined_forward_backward_step()` 直接 assert；与 per-microbatch activation checkpoint 冲突 |
| 必须走 Megatron-Core GPT 的 schedule plan 路径 | `pretrain_gpt.py` 在 `return_schedule_plan=True` 时 assert 本 flag 已开 |

### 8.4 环境变量与硬件（警告，不阻断启动）

`arguments.py` 在 **Hopper 及更早架构**（`get_device_arch_version() < 10`）上，若同时开 TP 或 CP，会 **warn** 而非 assert：

```text
TP/CP 推荐 CUDA_DEVICE_MAX_CONNECTIONS=1（最大化 TP/CP 性能）
EP A2A overlap 推荐更大的 CUDA_DEVICE_MAX_CONNECTIONS（并行发起更多 kernel/通信）
二者存在冲突，可按优先级设为 1 或 32
```

functional test 参考：

- `gpt3_mr_mcore_te_tp2_pp1_...`：`CUDA_DEVICE_MAX_CONNECTIONS=1`（PP=1，无 VPP）
- `gpt3_mr_mcore_te_tp2_pp2_ep4_...`：`CUDA_DEVICE_MAX_CONNECTIONS=32`（PP=2 + VPP + TP=2）

Blackwell（arch >= 10）上 TP/CP 不再强制 `CUDA_DEVICE_MAX_CONNECTIONS=1`，冲突减轻。

### 8.5 数值 / 语义副作用（非错误，但需知晓）

| 项 | 说明 |
| --- | --- |
| Shared expert 执行顺序变化 | 开启本 flag 后，shared expert 从「router 之前」变为「router 之后、routed experts 之前」，与 router 梯度的累加顺序不同，hidden_states 梯度会有微小数值差异 |
| `--moe-permute-fusion` 依赖 TE >= 2.1.0 | 非 overlap 专属，但 MoE 配置里常见；fused permute 不可用时 startup 会报错 |

### 8.6 约束速查表

```text
必须:
  EP > 1
  dispatcher = alltoall | flex
  bf16 | fp16
  torch >= 2.6.0
  Megatron-Core 模型（非 legacy）
  非 forward_only 训练

PP 相关:
  PP=1     OK
  PP>1     必须 VPP（interleaved）
  PP>1 无 VPP  -> 不支持

Recompute:
  禁止 full / block recompute
  允许 selective recompute

互斥:
  moe_shared_expert_overlap
  checkpoint_activations_microbatch

MTP:
  最多 1 层，且必须是 MoE layer

delay-wgrad（可选）:
  必须先开本 flag
  必须 transformer_engine
  禁止 moe_use_legacy_grouped_gemm
  TE >= 2.3.0（overlap-grad-reduce 时需 >= 2.8.0）
```

### 8.7 最小可用配置示例

**PP=1（最简单）**

```bash
--use-mcore-models
--transformer-impl transformer_engine
--expert-model-parallel-size 4
--moe-token-dispatcher-type alltoall
--bf16
--overlap-moe-expert-parallel-comm
# 可选，进一步拆分 wgrad 以增大 overlap 窗口
--delay-wgrad-compute
```

**PP>1（必须 VPP）**

```bash
--pipeline-model-parallel-size 2
--num-layers-per-virtual-pipeline-stage 2   # 或 --num-virtual-stages-per-pipeline-rank
--overlap-moe-expert-parallel-comm
# ... 其余 MoE / 精度参数同上
```

## 9. 与 DualPipe 及业界方案的对比

本节综合 NVIDIA 博客、dots.llm1 与 ROCm 文档，与 Megatron 实现对照（非严格性能 benchmark）。

### 9.1 与 DualPipe

| 维度 | DualPipe（DeepSeek-V3） | `--overlap-moe-expert-parallel-comm` |
| --- | --- | --- |
| Overlap 粒度 | microbatch 间 F/B 与 EP A2A 精细交错 | 相同目标；layer 内 comp/comm 双 stream |
| 调度基础 | 新 DualPipe 调度器 | **现有 Interleaved 1F1B + combined 1F1B** |
| 参数内存 | 约 **2×**（双 weight 版本） | **无额外参数副本** |
| Activation 内存 | 约 **PP+1** 量级 | warmup +1 但 VPP 下峰值 **基本不变** |
| Pipeline bubble | 约 `(PP/2-1)×F`（文献估算） | 与 vanilla VPP **相同**；相对 DualPipe 多数配置 **接近** |
| Megatron 接入成本 | 大范围重构 | **兼容现有 MCore 并行策略**（TP/DP/CP/VPP 等） |
| wgrad 拆分 | 内置 W 阶段 | 可选 `--delay-wgrad-compute` |

dots.llm1 结论：相对 DualPipe **内存更优**，bubble **略高**；NVIDIA 博客认为典型 MoE 训练 microbatch 数多、PP bubble 占比低时，二者端到端差距有限。

### 9.2 与其他 EP overlap 手段的关系

- **microbatch 内 A2A + expert GEMM overlap**（Tutel 等）：与本功能 **正交**，可叠加；本功能解决的是 **A2A 长于 expert 计算** 时 batch 内 overlap 不足的问题。
- **DeepEP**：优化 A2A **本身**（机内/机间 overlap）；本功能优化 **A2A 与 attn/MLP 的时间线**。ROCm 文档将 DeepEP 与 1F1B A2A Overlap 列为不同 Feature。
- **DualPipe**：可视为同一问题空间的另一种调度答案；Megatron 选择 **1F1B 路线** 以保留框架可维护性。

### 9.3 生产案例

- **dots.llm1**（128 routed experts + 2 shared experts，Cybertron / Megatron-Core）：§3.1 明确使用本 overlap 方案并与 NVIDIA 合入 MCore。
- **ROCm MoE Best Practices / AMD Primus**：Feature 4 描述相同 warmup +1 与 dgrad/wgrad 拆分策略；Primus 作为 AMD 训练框架层，**直接复用 Megatron-Core 的 `--overlap-moe-expert-parallel-comm`**，并在自有 patch 层提供可选扩展（见 §9.4）。

### 9.4 AMD Primus 框架中的对应实现

Primus 代码库（[`/home/cailun/codes/deep_learning/mlsys/Primus`](file:///home/cailun/codes/deep_learning/mlsys/Primus)）**包含与 ROCm blog Feature 4 相同的功能**，并非独立重写调度器，而是基于 Megatron-Core backend patch 接入。

#### 9.4.1 与 Megatron 相同的入口 flag

| 配置 / flag | Primus 位置 | 说明 |
| --- | --- | --- |
| `overlap_moe_expert_parallel_comm` | `primus/configs/modules/megatron/trainer_base.yaml` | 默认 `false`；与 Megatron `--overlap-moe-expert-parallel-comm` 一一对应 |
| `return_schedule_plan=True` | `primus/modules/trainer/megatron/pre_trainer.py` | 开 overlap 时走 `combined_1f1b` + schedule plan 路径（与 Megatron `pretrain_gpt.py` 相同） |
| Primus-pipeline 联动 | `primuspipe/pipeline_launcher.py` | `pp_algorithm=zbv-formatted` 时 `combined_forward_backward = overlap_moe_expert_parallel_comm` |

MI355X 示例脚本（如 `examples/customer_package/run_qwen3_30b_a3b_pretrain_mi355x.sh`）在 **Feature 6** 中开启 `--overlap_moe_expert_parallel_comm True`；脚本内 Feature 编号与 `moe_package/README.md` 的 Feature 4 不同，但指向同一能力。

#### 9.4.2 Primus 自有扩展：`patch_moe_overlap`

除 upstream Megatron schedule plan（`model.build_schedule_plan()`）外，Primus 提供可选 patch：

| 配置 | 默认 | 作用 |
| --- | --- | --- |
| `patch_moe_overlap` | `false`（`primus_megatron_module.yaml`） | `true` 时使用 Primus 版 `TransformerModelChunkSchedulePlan`，`execute_overlapped_1f1b()` 配合 ZeroBubble 的 `WeightGradStore.split_bw()` 做 wgrad 拆分 |
| `ep_overlap_early_attn_memory_release` | layer config | 控制 attn backward 与 MLP/A2A 的交错顺序，以 trade-off 峰值显存 |

要点：

- **`patch_moe_overlap` 与 `delay_wgrad_compute` 互斥**（Primus 用 `WeightGradStore` 替代 Megatron 的 delay-wgrad 路径）。
- 当前 customer 脚本显式设 `patch_moe_overlap=False`（注释 `# TODO: error`），**生产默认走 upstream Megatron 实现**；PR #672 曾修复 patch 路径与 upstream 移除 `post_attn` 节点后的对齐问题。
- 实现文件：`primus/backends/megatron/core/models/common/model_chunk_schedule_plan.py`；单测：`tests/unit_tests/backends/megatron/test_model_chunk_schedule_plan.py`。

#### 9.4.3 与 blog 其他 Feature 的区分

Primus `moe_package/README.md` 还将下列能力列为**不同 Feature**（与本 flag 正交或可叠加）：

- **DeepEP / SyncFree MoE**（customer 脚本 Feature 4/5）：microbatch **内部** A2A 与 expert GEMM overlap（`use_turbo_deepep`、`turbo_sync_free_moe_stage`）。
- **Primus-pipeline**（`patch_primus_pipeline`）：替换 Megatron 原生 `get_forward_backward_func`，走 ZeroBubble / V-schedule 等 PP 算法，与 native interleaved 1F1B 是不同调度框架。

#### 9.4.4 DualPipe 在 Primus 中的位置

搜索 `dualpipe` 可知：**DualPipe 并未作为 Megatron MoE A2A overlap 的等价实现合入 Primus**。

- `docs/tech_blogs/primus_pipeline/primus_pipeline.md` 仅将 DualPipe/DualPipe-V 列为 SOTA PP 方法，并说明开源框架因调度逻辑固定而**难以直接集成**。
- `primus/backends/torchtitan/patches/pipelining_schedule_patches.py` 为 **TorchTitan** 路径提供 `ScheduleDualPipeV` 的 **fallback stub**（非 Megatron MoE overlap 的生产路径）。

因此：ROCm blog Feature 4 ↔ Megatron `--overlap-moe-expert-parallel-comm` ↔ Primus 同名 flag + 可选 `patch_moe_overlap`；DualPipe 在 Primus 中仅为文档提及与 TorchTitan 兼容垫片，**不是** Feature 4 的实现载体。

## 10. 和现有流水并行文档的关系

可以把几层 overlap 分开理解：

```text
Pipeline 1F1B
  重叠对象: 不同 microbatch 的 stage 间 forward/backward
  文档: notes/pp/1f1b_pipeline_parallel_schedule.md

VPP / Interleaved 1F1B
  重叠对象: 进一步缩小 pipeline bubble
  文档: notes/pp/interleaved_1f1b_vpp_schedule.md

overlap_moe_expert_parallel_comm
  重叠对象: 同一 1F1B step 内，MoE EP A2A 与另一个 microbatch 的 attn/MLP 计算
  依赖: 通常需要 VPP；PP=1 时也可单独使用
```

三者不是互斥关系。典型 MoE 大模型配置会同时开 VPP 和 `--overlap-moe-expert-parallel-comm`，在 pipeline bubble 和 MoE 通信两个维度同时做 overlap。

## 11. 一个 PP=1、4 microbatch 的例子

假设 `PP=1, EP>1, num_microbatches=4`，开启该 flag 后：

```text
Step 0: F0
Step 1: B0 + F1
Step 2: B1 + F2
Step 3: B2 + F3
Step 4: B3
```

在 Step 2 的 `B1 + F2` 内部，对每一层 MoE block：

```text
F2 的 dispatch/combine A2A
    与
B1 的 attention / expert MLP backward
```

并行执行。相比普通路径“整层 F2 做完再做整层 B1”，EP 通信等待时间更短。

## 12. 读源码的建议顺序

1. `arguments.py`：flag 定义和 CUDA 环境警告。
2. `transformer_config.py`：启用约束。
3. `schedules.py`：在哪些调度入口切换到 combined path。
4. `combined_1f1b.py`：batch 级 1F1B 合并逻辑；注意它如何调用 `TransformerModelChunkSchedulePlan.run()`。
5. **`model_chunk_schedule_plan.py`**：**overlap 的执行核心**，优先读 `TransformerLayerSchedulePlan.run()` 和 `TransformerModelChunkSchedulePlan.run()`。
6. `fine_grained_callables.py`：MoE layer 如何拆 node，为 schedule plan 提供 callable。
7. `pretrain_gpt.py`：`return_schedule_plan=True` 的 forward_step 分支。
8. `gpt_model.py`：`build_schedule_plan()` 入口，返回 `TransformerModelChunkSchedulePlan` 实例。
9. `pipeline_parallel/utils.py`：`ScheduleNode`、`set_streams()`、`stream_acquire_context()`。
10. `tests/unit_tests/a2a_overlap/`：对照普通路径验证 overlap 数值正确性。

## 13. 源码中其他值得关注的细节

本节汇总前文未展开、但在读源码时会遇到的关键实现点。

### 12.1 仅支持 `GPTModel`

`combined_forward_backward_step()` 硬编码：

```python
assert isinstance(unwrapped_model, GPTModel), (
    "The final unwrapped model must be a GPTModel instance "
    "since only GPTModel is supported for EP A2A overlapping."
)
```

目前只有 `pretrain_gpt.py` 的 `forward_step(..., return_schedule_plan=True)` 会走 schedule plan 路径。T5、BERT、Retro 等训练脚本**未接入**该功能，即使模型含 MoE 层也无法直接复用。

### 12.2 `ScheduleNode` 与双 stream 同步机制

`pipeline_parallel/utils.py` 提供 schedule node 的基础设施，文档前文只提了 `comp_stream` / `comm_stream`，未展开同步机制：

**`set_streams()`**：全局只初始化一次。`comp_stream` 取当前默认 stream，`comm_stream` 新建独立 stream。

**`stream_acquire_context(stream, event)`**：每个 node 的 forward/backward 入口都会 `event.wait(stream)`，执行完后 `event.record(stream)`。同一 microbatch 的所有 node 共享一个 `torch.cuda.Event`，用于跨 stream 保序。

**`ScheduleNode.forward()`** 还会把 input detach 成 viewless tensor 再算，避免 autograd 视图问题；`free_input=True` 的 node 在 forward 后立刻 `resize_(0)` 释放 input 显存。

### 12.3 Loss 计算不在 schedule plan 内部

Loss 与 transformer 主体是**两阶段**：

```text
1. TransformerModelChunkSchedulePlan.run()  →  产出 hidden states / logits 中间结果
2. forward postprocess:
     loss_node = ScheduleNode(loss_func, current_stream, f_schedule_plan.event)
     forward_step_calc_loss(...)             →  算 loss，挂到 output_tensor
```

Backward 时顺序相反：

```text
1. torch.autograd.backward(loss_tensor)      →  先对 loss 本身反传
2. b_grad = loss_node.get_grad()            →  取出传给 chunk 的 grad
3. TransformerModelChunkSchedulePlan.run(f=None, b=plan, b_grad=...)  →  再跑细粒度 layer backward
```

因此 schedule plan 负责 **transformer body**，loss head 仍走常规 autograd + `ScheduleNode` 包装。

### 12.4 FP8 的分层 context

`combined_forward_backward_step()` 对 FP8 做两层处理：

- **`Fp8Recipe.delayed`**：整个 combined compute 外包一层 `get_fp8_context(config)`
- **其他 FP8 recipe**：不在外层包，改由 `TransformerLayerSchedulePlan.get_fp8_context()` 在**每个 layer 的 forward 段**单独包

这样可以在 layer 粒度控制哪些层走 FP8、哪些走 bf16，与 MoE README 中「Support FP8 training」一致。

### 12.5 Autograd 图拆分与显存优化

`fine_grained_callables.py` 把一层拆成多个 node 后，必须手动管理 autograd 依赖：

**`TransformerLayerNode.detach()`**：在 node 边界把 tensor detach 再 `requires_grad=True`，让各 sub-module 的 backward 通过 `ScheduleNode.default_backward_func` 局部反传，而不是整层一次性 `model.backward()`。

**`should_free_input()`**：MoE 层中 `mlp`、`moe_combine` 的 input 在 forward 后即可释放；`moe_dispatch` 在非 DeepEP 模式下也可释放（A2A 前后 tensor 不再需要）。Dense 层不释放 input，因为 backward 仍需要。

**`submodule_combine_forward()` 注释**：`mlp.combine`（通信）必须排在 `mlp_bda`（计算）之前，否则 combine 通信会与另一 microbatch 的计算抢 SM，overlap 效果变差。

**`release_state()`**：backward 结束后清掉 plan 上的 model 引用和 node 状态，防止跨 microbatch 内存泄漏。`TransformerLayerNode` 还用 `weakref.WeakMethod` 避免 node 与 callable 循环引用。

### 12.6 DeepEP（`--moe-enable-deepep`）特殊路径

开启 DeepEP + flex dispatcher 时，`fine_grained_callables.py` 对 dispatch backward 有额外处理：

- `moe_dispatch` 的 input **不能** `free_input`（backward 仍需要 undispatch 前的 token/probs）
- forward 中通过 `token_dispatcher._comm_manager.token_probs = probs` 等赋值，**切断 dispatch node 与 attn node 的 autograd 边**，避免 backward 图串扰

文档约束里允许 `flex` dispatcher，DeepEP 是其中一种实现，调度框架相同但内存/图拆分策略不同。

### 12.7 VPP 下 Pipeline P2P 与 MoE A2A 的三重 overlap

VPP steady 阶段若同时开 `--overlap-p2p-comm`，`schedules.py` 会把 PP P2P hook 注入 schedule plan：

| Hook | 作用 | 运行 stream |
| --- | --- | --- |
| `pp_pre_forward` | 等待 forward recv 完成 | 默认 |
| `pp_post_forward` | async send_forward_recv_forward | **`comm_stream`**（在 `TransformerModelChunkSchedulePlan.run()` 内） |
| `pp_pre_backward` | 等待 backward recv 完成 | 默认 |
| `pp_post_backward` | async send_backward_recv_backward | **`comp_stream`** |

再叠加 layer 内的 MoE A2A overlap，形成 **PP P2P + EP A2A + attn/MLP 计算** 三重重叠。若不开 `overlap_p2p_comm`，combined MoE overlap 仍生效，但 P2P 在 helper wrapper 外层同步完成。

Chunk 内 layer 配对策略：forward 的第 `i` 层与 backward 的第 `L-1-i` 层配对（镜像配对）。overlap 层跑完后，剩余未配对的层单独 forward 或 backward。

### 12.8 DDP 与 `delay_wgrad_compute` 的衔接

开 `--delay-wgrad-compute` 时，TE 模块的参数会标记 `skip_backward_post_hook`。`distributed_data_parallel.py` 不再给这些 param 注册普通 grad hook，而是给模块注册 `register_wgrad_accumulation_and_reduce_hooks`，把 grad all-reduce 推迟到 `module.backward_dw()`。

这与 schedule plan 里把 `mlp.backward()` / `mlp.backward_dw()` 拆开的设计一致：dgrad 在 overlap 窗口内完成，wgrad + DP 通信在 `backward_dw()` 专门时机触发。

### 12.9 PP=1 下的 `no_sync_func`

`combined_1f1b_schedule_for_no_pipelining()` 中，中间 `num_microbatches - 1` 步包在 `with no_sync_func()` 里（通常是 DDP 的 `no_sync`），只有最后一个 microbatch 的 backward 在 context 外执行以触发 grad sync。这与普通 1F1B 的 grad all-reduce 时机一致。

### 12.10 `build_schedule_plan()` 的实际含义

名字像「只建计划不执行」，但 `TransformerModelChunkSchedulePlan.__init__()` 会**立即构造**所有 `PreProcessNode`、`TransformerLayerSchedulePlan`、MTP layer plan 和 `PostProcessNode`，把 callable 和 stream 都绑好。真正延迟到 `run()` 的，是 embedding / transformer / loss 的实际 GPU 计算。

### 12.11 单元测试

`tests/unit_tests/a2a_overlap/` 提供两层验证：

- `test_schedule_layer_1f1b.py`：单层 `TransformerLayerSchedulePlan.run()` 的 capture 对比
- `test_schedule_chunk_1f1b.py`：整 chunk + 双 microbatch 1F1B 对比

测试通过 `compare_captures()` 逐 tensor 对比普通路径与 overlap 路径的 forward 输出和 param grad，确保调度重排不改变数值语义（在 deterministic 模式下）。

### 12.12 文档未涉及项速查

| 主题 | 源码位置 | 文档原状态 |
| --- | --- | --- |
| 仅 GPTModel / pretrain_gpt | `combined_1f1b.py`, `pretrain_gpt.py` | 未写 |
| ScheduleNode + Event 同步 | `utils.py` | 未写 |
| Loss 两阶段调度 | `combined_1f1b.py` | 未写 |
| FP8 分层 context | `combined_1f1b.py`, `model_chunk_schedule_plan.py` | 仅约束节提及 FP8 |
| detach / free_input 内存策略 | `fine_grained_callables.py` | 未写 |
| mlp_bda 与 combine 顺序 | `fine_grained_callables.py` | 未写 |
| DeepEP 特殊路径 | `fine_grained_callables.py` | 未写 |
| VPP + overlap_p2p 三重 overlap | `schedules.py`, `model_chunk_schedule_plan.py` | 仅一笔带过 |
| Layer 镜像配对 + 剩余层 | `model_chunk_schedule_plan.py` | 部分提及 |
| DDP + delay_wgrad hook 迁移 | `distributed_data_parallel.py` | 未写 |
| PP=1 no_sync_func | `combined_1f1b.py` | 未写 |
| a2a_overlap 单测 | `tests/unit_tests/a2a_overlap/` | 未写 |
| `AbstractSchedulePlan` 扩展协议 | `utils.py` | 未写 |
| delay-wgrad 可选（非必须） | `transformer_config.py` | 第 7 节原表述有误，已修正 |

## 14. 一句话总结

`--overlap-moe-expert-parallel-comm` 实现的是文献中的 **Interleaved 1F1B based EP A2A overlap**：通过 **warmup +1 + fine-grained schedule plan + dual CUDA streams + combined 1F1B**，在 VPP 稳态把 MoE EP All-to-All 藏到相邻 microbatch 的 attention/MLP 计算后面；可选 `--delay-wgrad-compute` 在通信主导时进一步拆分 wgrad。相对 DualPipe，它以 **略高的 bubble 换取更低内存与更好的 Megatron 兼容性**；`model_chunk_schedule_plan.py` 是核心执行引擎；当前实现**仅支持 GPT 预训练路径**（`GPTModel` + `pretrain_gpt.py`）。
