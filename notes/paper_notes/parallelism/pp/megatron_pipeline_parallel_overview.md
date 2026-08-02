# Megatron-LM 流水并行调度概览

本文基于 `megatron/core/pipeline_parallel/schedules.py`，目标是帮你先建立阅读主线。这个模块不负责切模型本身，而是负责在一次 training iteration 内，如何把 microbatch 的 forward/backward 计算和相邻 pipeline stage 之间的 P2P 通信排起来。

## 1. 调度入口

核心入口是 `get_forward_backward_func()`。它根据 `parallel_state` 里的并行配置返回不同的 forward-backward 调度函数：

- `pipeline_model_parallel_size == 1`：使用 `forward_backward_no_pipelining()`。
- `pipeline_model_parallel_size > 1` 且没有 virtual pipeline size：使用 `forward_backward_pipelining_without_interleaving()`，也就是普通 1F1B。
- `pipeline_model_parallel_size > 1` 且存在 virtual pipeline size：使用 `forward_backward_pipelining_with_interleaving()`，也就是 interleaved 1F1B / VPP。

`arguments.py` 中会从命令行参数推导 `args.virtual_pipeline_model_parallel_size`。常见来源有：

- `--num-layers-per-virtual-pipeline-stage`
- `--num-virtual-stages-per-pipeline-rank`
- `--pipeline-model-parallel-layout`

如果推导出的 virtual size 为 1，会被置回 `None`，等价于不开 VPP。不开 VPP 时，`arguments.py` 还会把 `overlap_p2p_comm` 和 `align_param_gather` 关掉，因为当前普通 1F1B 不支持 P2P overlap。

## 2. 基本概念

流水并行把模型按层切到多个 PP rank 上。一个 global batch 会拆成多个 microbatch，让不同 stage 同时处理不同 microbatch，从而减少设备空闲。

几个常见变量：

- `num_microbatches`：一个 iteration 内的 microbatch 数。
- `pipeline_model_parallel_size`：真实 PP stage 数，也就是 PP rank 数。
- `pipeline_model_parallel_rank`：当前进程在 PP group 内的位置。
- `virtual_pipeline_model_parallel_size`：每个真实 PP rank 内进一步切出的 model chunk 数。
- `model`：不开 VPP 时通常只有一个 module；开 VPP 时是多个 model chunk 组成的 list。
- `data_iterator`：开 VPP 时也要求是 list，与 model chunk 对齐。

通信主要通过 `P2PCommunicator` 完成：

- forward 方向传 activation：`recv_forward()`、`send_forward()`、`send_forward_recv_forward()`。
- backward 方向传 activation gradient：`recv_backward()`、`send_backward()`、`send_backward_recv_forward()` 等。
- 一些组合接口会在同一步同时发送 forward 输出、发送 backward 梯度、接收下一份输入或梯度。

## 3. 公共计算原语

三个调度函数都会复用两个核心 helper：

`forward_step()` 负责：

- 调用用户传入的 `forward_step_func(data_iterator, model)`。
- 把上一个 PP stage 传来的 activation 放进当前模型的 `set_input_tensor()`。
- 在最后一个 PP stage 上调用 loss 函数，并把日志需要的数据放进 `forward_data_store`。
- 处理 autocast、activation checkpoint 标记、当前 microbatch id、MoE/MTP loss scale 等细节。

`backward_step()` 负责：

- 对当前 stage 的 output tensor 执行 backward。
- 如果不是最后一个 PP stage，会使用从后一个 stage 收到的 `output_tensor_grad`。
- 返回当前 stage 输入 tensor 的梯度，用于继续发给前一个 PP stage。

还有一个重要的内存优化是 `deallocate_output_tensor()`。当某个 activation 已经发给下一个 stage 后，它的 `.data` 会被替换成一个标量 tensor，只保留 autograd 图需要的 `grad_fn`。对应地，`custom_backward()` 会直接调用 PyTorch C++ autograd engine，绕过常规 `torch.autograd.backward()` 对 output/grad shape 一致性的检查。

## 4. 无流水：`forward_backward_no_pipelining`

这个函数用于 `PP=1`。它的逻辑最简单：

1. 关闭 DDP 的异步梯度同步，避免每个 microbatch 都触发同步。
2. 对前 `num_microbatches - 1` 个 microbatch 依次执行 forward 和 backward。
3. 最后一个 microbatch 跳出 `no_sync` 上下文执行，让梯度同步在最后发生。
4. 调用 `finalize_model_grads_func()` 做 DP/TP/sequence parallel 等最终梯度处理。

因为没有流水通信，所以 `input_tensor` 和 `output_tensor_grad` 都是 `None`。这里仍然保留了和 PP 调度类似的函数签名，方便上层训练循环统一调用。

## 5. 普通 1F1B：`forward_backward_pipelining_without_interleaving`

普通 1F1B 是单个真实 PP rank 只持有一个连续模型分片。它分成三个阶段。

### Warmup

warmup 只做 forward，把流水线灌满。当前 rank 需要 warmup 的数量为：

```text
num_warmup_microbatches = pp_world_size - pp_rank - 1
```

越靠前的 stage 越需要提前多跑几个 forward，因为它要给后面的 stage 提供输入；最后一个 stage 不需要 warmup，可以更早开始 backward。

每个 warmup microbatch 的流程是：

1. 从前一个 stage 接收 activation，第一 stage 会收到 `None`。
2. 执行 `forward_step()`。
3. 把输出 activation 发给下一个 stage，最后 stage 不发送。
4. 保存 `input_tensor` 和 `output_tensor`，因为后续 backward 还要用。

### Steady 1F1B

steady 阶段每轮做一个 forward 和一个 backward：

1. 对当前新 microbatch 执行 forward。
2. 把 forward 输出发给下一个 stage，并从下一个 stage 接收当前待 backward 的 output grad。
3. 把新 forward 的 `input_tensor/output_tensor` 入队。
4. 从队头取出最早完成 forward 的 microbatch，执行 backward。
5. 把 backward 得到的 `input_tensor_grad` 发给前一个 stage，同时接收下一轮 forward 输入。

这里的 `input_tensors` 和 `output_tensors` 是 FIFO 队列。它们保存已经 forward 完、但还没 backward 的 microbatch activation。1F1B 的关键就是：新 microbatch 的 forward 与旧 microbatch 的 backward 交替发生。

### Cooldown

steady 结束后，还有 warmup 阶段留下的 forward 结果没有 backward。cooldown 阶段不再做新的 forward，只继续：

1. 接收后一个 stage 传回来的 output grad。
2. 从队列中取出对应的 input/output tensor。
3. 执行 backward。
4. 把 input grad 发送给前一个 stage。

最后再打开梯度同步，并调用 `finalize_model_grads_func()`。

## 6. Interleaved 1F1B / VPP：`forward_backward_pipelining_with_interleaving`

VPP 的核心思想是：一个真实 PP rank 上不再只有一个模型分片，而是有多个 model chunk。这样可以把原来较粗的 pipeline stage 再细分，降低 bubble。

例如 `PP=2, VPP=2` 时，每个真实 rank 可能持有两个 chunk：

```text
rank 0: chunk 0, chunk 2
rank 1: chunk 1, chunk 3
```

代码里 `model` 是 chunk list，`len(model)` 就是 `num_model_chunks`。调度时引入一个 `virtual_microbatch_id`，它不是单纯的 microbatch id，而是 `(microbatch_id, model_chunk_id)` 的展开索引。

### Schedule table

`get_schedule_table()` 会生成 `virtual_microbatch_id -> (microbatch_id, model_chunk_id)` 的映射。随后：

- forward 时，`get_model_chunk_id(..., forward=True)` 直接取表里的 chunk。
- backward 时，chunk 顺序反过来，因为反向传播从后面的 chunk 往前面的 chunk 走。

`convert_schedule_table_to_order()` 则把表转换成更紧凑的执行 order 表，注释里给了 `PP2 N3M5 VP2` 的例子。正数表示 forward chunk，负数表示 backward chunk。

### Warmup 数量

VPP 下 warmup 数量比普通 1F1B 更复杂，由 `get_pp_rank_microbatches()` 计算：

```text
num_warmup =
  (pp_world_size - pp_rank - 1) * 2
  + (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
```

直观理解：

- `pp_world_size - pp_rank - 1` 仍然来自真实 PP stage 的距离。
- 乘以 2 是因为 interleaved 调度中 forward/backward 的相对错位更细。
- `(num_model_chunks - 1) * microbatch_group_size_per_vp_stage` 用来让一个 rank 上后续 model chunk 也被填起来。

### 三阶段仍然存在

VPP 主循环仍然是 warmup、steady、cooldown：

- warmup：只跑 forward，但每一步可能是不同 model chunk 的 forward。
- steady：每步执行一个 forward virtual microbatch 和一个 backward virtual microbatch。
- cooldown：清空剩余 backward。

区别在于，VPP 为每个 model chunk 都维护独立队列：

```text
input_tensors[model_chunk_id]
output_tensors[model_chunk_id]
output_tensor_grads[model_chunk_id]
```

这样同一个真实 rank 上的不同 chunk 可以各自保存尚未 backward 的 activation 和收到的 gradient。

### 通信边界

VPP 中并不是每个 chunk 都需要跨 rank 通信：

- 当前 chunk 是 virtual first stage 且当前 rank 是真实 PP first stage 时，forward 输入来自数据，不需要 `recv_forward`。
- 当前 chunk 是 virtual last stage 且当前 rank 是真实 PP last stage 时，forward 输出就是 loss 端，不需要 `send_forward`。
- backward 方向反过来：virtual last stage + 真实 last stage 不需要接收 output grad；virtual first stage + 真实 first stage 不需要发送 input grad。

这些判断通过 `is_vp_first_stage()`、`is_vp_last_stage()`、`is_pp_first_stage()`、`is_pp_last_stage()` 组合完成。

### P2P overlap

VPP 支持 `overlap_p2p_comm`。开启后，主循环会把通信拆成 pre/post hook：

- `pp_pre_forward()` 等待上一轮异步 `recv_forward` 完成。
- `pp_post_forward()` 异步发送当前 forward 输出，并预取下一份 forward 输入。
- `pp_pre_backward()` 等待异步 `recv_backward` 完成。
- `pp_post_backward()` 异步发送当前 backward 输入梯度，并预取下一份 backward 梯度。

不开 overlap 时，则使用组合通信接口 `send_forward_backward_recv_forward_backward()`，在一次调用里完成 forward/backward 两个方向的收发。

## 7. 阅读代码的建议顺序

建议按下面顺序读 `schedules.py`：

1. 先读 `get_forward_backward_func()`，明确三种调度如何被选择。
2. 读 `forward_step()` 和 `backward_step()`，理解调度函数每一步实际调用的计算原语。
3. 读 `forward_backward_pipelining_without_interleaving()`，重点看 warmup、steady、cooldown 三段。
4. 再读 `get_pp_rank_microbatches()`、`get_schedule_table()`、`get_model_chunk_id()`，理解 VPP 的索引体系。
5. 最后读 `forward_backward_pipelining_with_interleaving()`，把普通 1F1B 的三阶段结构映射到 model chunk 维度。

如果只想先抓主干，可以暂时跳过这些细节：

- `overlap_moe_expert_parallel_comm`
- `defer_embedding_wgrad_compute`
- CUDA graph capture
- 自定义 `pg_collection`
- encoder-decoder 特殊模型类型

这些都是工程优化或扩展路径，不影响对 1F1B/VPP 主调度的第一层理解。

## 8. 一句话总结

Megatron-LM 的流水调度可以理解为：把一次 iteration 拆成多个 microbatch，并用 warmup 填满流水线、用 steady 交替执行 forward/backward、用 cooldown 排空 backward；VPP 进一步把每个 PP rank 内的模型切成多个 chunk，用 `virtual_microbatch_id` 在 microbatch 和 chunk 两个维度上安排同样的三阶段流程。
