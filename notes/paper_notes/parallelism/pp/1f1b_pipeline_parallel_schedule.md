# Megatron-LM 普通 1F1B 流水并行调度详解

本文结合论文 `Memory-Efficient Pipeline-Parallel DNN Training` 和 Megatron-LM 中的 `forward_backward_pipelining_without_interleaving()`，解释不带 interleaving 的 1F1B 流水并行调度。

对应源码范围：

- `megatron/core/pipeline_parallel/schedules.py`
- `forward_backward_pipelining_without_interleaving()`

## 1. 论文里的背景：为什么需要 1F1B

传统 inter-layer model parallelism 把模型切到多个设备上，但如果每次只处理一个输入，同一时刻通常只有一个 stage 在工作，其他 stage 等待 activation 或 gradient，设备利用率很低。

Pipeline parallelism 的核心改进是：把一个 batch 拆成多个 microbatch，并把多个 microbatch 连续注入流水线。这样 stage 0 处理 microbatch 1 时，stage 1 可以处理 microbatch 0，多个 stage 可以并行工作。

论文把几种方案的取舍讲得很清楚：

- GPipe：一个 batch 内先做很多 forward，再统一做 backward。它只维护一个权重版本，语义接近 data parallelism，但每个 batch 末尾要 flush pipeline，而且要缓存很多 microbatch 的 activation。
- PipeDream：不周期性 flush，吞吐更高，但为了保证同一个 microbatch 的 forward/backward 使用同一版本权重，需要 weight stashing，最坏要保存 pipeline depth `d` 份权重版本。
- PipeDream-2BW：在 1F1B 调度上叠加 double-buffered weights，只保留 2 份权重版本，避免 GPipe 的 flush，同时比 PipeDream 更省权重内存。
- PipeDream-Flush：仍然使用 1F1B，但周期性 flush，保持单权重版本和 vanilla optimizer 语义，吞吐低于 2BW，但内存更低、语义更简单。

Megatron-LM 这里的普通 1F1B 更接近论文里的 PipeDream-Flush：一个 training iteration 内用 1F1B 提高 pipeline 利用率；iteration 结束后 pipeline 被排空，再统一做梯度 finalize 和 optimizer step。因此它不需要 PipeDream 的多版本权重，也没有 2BW 的双缓冲权重机制。

## 2. 1F1B 的一句话定义

1F1B 是 one-forward-one-backward。流水线填满之后，每个 stage 在 steady state 中反复执行：

```text
对一个新的 microbatch 做 forward
对一个较早的 microbatch 做 backward
```

这和 GPipe 的 “先全部 forward，再全部 backward” 不同。1F1B 的好处是每个 stage 上未 backward 的 activation 数量受到 pipeline depth 限制，论文中称为只需要保存 in-flight microbatches 的 activation stash；而 GPipe 的 activation stash 往往和 batch 内累计的 microbatch 数 `m` 成正比。

## 3. Megatron 中的基本记号

在 `forward_backward_pipelining_without_interleaving()` 中，普通 1F1B 不支持 model chunking：

```text
model: 单个 pipeline stage 上的模型分片
data_iterator: 单个数据迭代器
num_microbatches: 当前 iteration 拆出的 microbatch 数
pp_world_size: pipeline stage 数
pp_rank: 当前 stage 编号
```

当前 rank 的 warmup 数量是：

```text
num_warmup_microbatches = pp_world_size - pp_rank - 1
num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
num_microbatches_remaining = num_microbatches - num_warmup_microbatches
```

含义是：越靠前的 stage 越要先多跑几个 forward，给后面的 stage 提供 activation；最后一个 stage 的 `num_warmup_microbatches = 0`，它最早可以开始 backward。

例如 `PP=4, num_microbatches=8`：

```text
rank 0 warmup = 3
rank 1 warmup = 2
rank 2 warmup = 1
rank 3 warmup = 0
```

这正是为了让 microbatch 的 forward 逐级向后传播，直到最后一个 stage 可以计算 loss 并发起 backward。

## 4. 函数总体结构

源码可以按下面几段读：

1. 校验普通 1F1B 不接受多个 model chunk。
2. 构造 `P2PCommunicator` 和各种 process group。
3. 关闭梯度同步，让多个 microbatch 先本地累计梯度。
4. 计算 warmup / remaining 数量。
5. 计算收发 tensor shape。
6. warmup：只 forward。
7. steady：每轮一个 forward 加一个 backward。
8. cooldown：只 backward，把剩余 in-flight microbatch 排空。
9. 重新打开梯度同步并 finalize gradients。

从调度视角看，最关键的是第 6、7、8 步。

## 5. Warmup：只做 forward，把流水线灌满

warmup 对应源码中的：

```text
for i in range(num_warmup_microbatches):
    input_tensor = recv_forward(...)
    output_tensor, num_tokens = forward_step(...)
    send_forward(output_tensor, ...)
    input_tensors.append(input_tensor)
    output_tensors.append(output_tensor)
```

每个 warmup microbatch 做四件事：

1. `recv_forward()`：从前一个 stage 接收 activation。第一个 PP stage 没有前驱，所以这个接收逻辑会返回 `None` 或跳过真实通信。
2. `forward_step()`：执行当前 stage 的 forward。最后一个 stage 还会计算 loss，并把 loss 相关信息写入 `forward_data_store`。
3. `send_forward()`：把当前 stage 的输出 activation 发给后一个 stage。最后一个 PP stage 没有后继，所以不发送。
4. 保存 `input_tensor` 和 `output_tensor`：后续 backward 需要用它们恢复 autograd 链路。

这里保存的两个列表就是 activation stash：

```text
input_tensors: 当前 stage forward 的输入 activation
output_tensors: 当前 stage forward 的输出 activation
```

warmup 完成后，这个 rank 已经持有若干个已经 forward、但还没有 backward 的 microbatch。

## 6. Steady：真正的 1F1B

warmup 后，代码先额外接收第一份 steady forward 输入：

```text
if num_microbatches_remaining > 0:
    input_tensor = recv_forward(...)
```

随后进入 steady loop：

```text
for i in range(num_microbatches_remaining):
    output_tensor = forward_step(input_tensor)
    output_tensor_grad = send_forward_recv_backward(output_tensor)
    input_tensors.append(input_tensor)
    output_tensors.append(output_tensor)
    input_tensor = input_tensors.pop(0)
    output_tensor = output_tensors.pop(0)
    input_tensor_grad = backward_step(input_tensor, output_tensor, output_tensor_grad)
    input_tensor = send_backward_recv_forward(input_tensor_grad)
```

这段就是 Megatron 普通 1F1B 的核心。

### 6.1 先 forward 一个新的 microbatch

当前 stage 使用上一轮准备好的 `input_tensor` 执行 forward：

```text
output_tensor, num_tokens = forward_step(...)
```

这个 forward 属于一个较新的 microbatch。执行完后，`output_tensor` 要发给下一个 stage。

### 6.2 同时发送 forward 输出并接收 backward 梯度

训练模式下，代码调用：

```text
output_tensor_grad = p2p_communicator.send_forward_recv_backward(...)
```

它做的是：

- forward 方向：把当前新 microbatch 的 activation 发给下一个 stage。
- backward 方向：从下一个 stage 接收某个较早 microbatch 的 `output_tensor_grad`。

最后一个 stage 不需要从后继接收 gradient；它的 backward 起点是 loss，所以 `output_tensor_grad` 可以是 `None`。

### 6.3 新 forward 的 activation 入队

```text
input_tensors.append(input_tensor)
output_tensors.append(output_tensor)
deallocate_output_tensor(output_tensor[0], config.deallocate_pipeline_outputs)
```

这表示新 microbatch 已经完成 forward，但它的 backward 还没轮到。它的 input/output tensor 先进入 FIFO 队列。

`deallocate_output_tensor()` 是 Megatron 的内存优化：forward 输出已经发送给下一个 stage 后，本地只需要保留 autograd 图中的 `grad_fn`，不再需要完整 `.data`。开启 `deallocate_pipeline_outputs` 时，会把 `.data` 替换成一个标量 tensor，降低 activation 数据占用。

### 6.4 从队头取一个旧 microbatch 做 backward

```text
input_tensor = input_tensors.pop(0)
output_tensor = output_tensors.pop(0)
input_tensor_grad = backward_step(
    input_tensor, output_tensor, output_tensor_grad, model_type, config
)
```

FIFO 的含义很重要：先 forward 的 microbatch 先 backward。这样可以让每个 microbatch 的 forward/backward 配对，同时限制 in-flight activation 数量。

`backward_step()` 会：

- 对 `output_tensor` 调 autograd backward。
- 使用从下游 stage 收到的 `output_tensor_grad`。
- 得到当前 stage 输入 activation 的梯度 `input_tensor_grad`。

这个 `input_tensor_grad` 之后要发给上一个 stage。

### 6.5 发送 backward 梯度并接收下一份 forward 输入

如果不是 steady 的最后一轮，代码调用：

```text
input_tensor = p2p_communicator.send_backward_recv_forward(...)
```

这一步同时完成：

- backward 方向：把 `input_tensor_grad` 发给前一个 stage。
- forward 方向：从前一个 stage 接收下一轮要 forward 的 activation。

如果是最后一轮，则只需要：

```text
send_backward(input_tensor_grad, ...)
input_tensor = None
```

因为已经没有新的 forward microbatch 要进入 steady loop。

## 7. Cooldown：只做 backward，把流水线排空

steady 结束后，队列中还剩下一些 warmup 阶段留下的 microbatch。它们已经 forward 完成，但还没有 backward。

cooldown loop 是：

```text
for i in range(num_warmup_microbatches):
    input_tensor = input_tensors.pop(0)
    output_tensor = output_tensors.pop(0)
    output_tensor_grad = recv_backward(...)
    input_tensor_grad = backward_step(...)
    send_backward(input_tensor_grad, ...)
```

这段不再接收新的 forward input，也不再执行新的 forward。它只做三件事：

1. 从后一个 stage 接收旧 microbatch 的 output gradient。
2. 对队列中最早的 activation 做 backward。
3. 把得到的 input gradient 发给前一个 stage。

cooldown 结束后，当前 iteration 的所有 microbatch 都完成 backward，流水线被 flush 为空。下一次 optimizer step 不会遇到 “某些 microbatch 还在用旧权重” 的问题。

## 8. 一个 `PP=4, M=8` 的本地视角例子

设 pipeline depth `d=4`，microbatch 数 `M=8`。只看每个 rank 本地的计算类型，忽略通信延迟，可以得到这种结构：

```text
rank 0: F0 F1 F2 | F3/B0 F4/B1 F5/B2 F6/B3 F7/B4 | B5 B6 B7
rank 1: F0 F1    | F2/B0 F3/B1 F4/B2 F5/B3 F6/B4 F7/B5 | B6 B7
rank 2: F0       | F1/B0 F2/B1 F3/B2 F4/B3 F5/B4 F6/B5 F7/B6 | B7
rank 3:          | F0/B0 F1/B1 F2/B2 F3/B3 F4/B4 F5/B5 F6/B6 F7/B7 |
```

竖线左边是 warmup，中间是 steady，右边是 cooldown。

注意这张表是“每个 rank 自己看到的 microbatch 顺序”，不是全局同一时刻的精确通信时序。真实执行中，`F0` 会从 rank 0 逐级传到 rank 3，rank 3 计算 loss 后，`B0` 再把 gradient 逐级传回 rank 0。

这张表能说明两个关键点：

- rank 越靠前，warmup 越长，cooldown 也越长。
- steady 阶段每个 rank 都在交替做 forward 和 backward，设备利用率明显高于普通 model parallelism。

## 9. 内存行为：为什么 1F1B 更省 activation

论文强调，PipeDream-Flush/1F1B 的 activation stash 只和 in-flight microbatch 数相关，最多不超过 pipeline depth `d`。Megatron 的实现也正是这样：

- warmup 阶段持续 `append()`，队列长度增加。
- steady 阶段每轮先 `append()` 新 forward，再 `pop(0)` 一个旧 microbatch 去 backward，队列长度基本稳定。
- cooldown 阶段只 `pop(0)`，队列逐步清空。

对 `PP=4` 的 rank 0 来说，warmup 后队列长度是 3；steady 每轮先入队变成 4，再出队回到 3。因此峰值约为 pipeline depth。越靠后的 rank，warmup 更短，队列峰值也更小。

这和 GPipe 有本质区别。GPipe 如果一个 batch 内有 `M` 个 microbatch，通常要等所有 forward 都完成后再 backward，因此早期 stage 可能要保存接近 `M` 个 microbatch 的 activation。论文指出，当为了摊薄 pipeline flush 成本而增大 `M` 时，GPipe 的 activation memory 会显著增加。

## 10. 权重版本和训练语义

论文讨论 pipeline parallelism 时，一个核心问题是 weight version mismatch：如果某个 microbatch 的 forward 用了旧权重，而 backward 时权重已经更新，就会得到不一致的梯度。

Megatron 这个函数通过“iteration 内不更新权重，iteration 末尾 flush”避免这个问题：

1. 进入函数后，所有 microbatch 使用同一份当前权重做 forward/backward。
2. 函数内部只累计梯度，不调用 optimizer step。
3. cooldown 把所有 in-flight microbatch 的 backward 都排空。
4. `finalize_model_grads_func()` 做梯度归约、reduce-scatter、embedding grad 等收尾。
5. optimizer step 在训练循环的后续阶段发生。

因此，Megatron 普通 1F1B 保持单权重版本，语义更接近 data parallel 的 gradient accumulation。它没有 PipeDream 的多版本 weight stashing，也没有 PipeDream-2BW 的双缓冲权重延迟更新。

## 11. 梯度同步为什么要延后

函数一开始调用 `disable_grad_sync()`，进入 `no_sync_func()` 上下文。原因是 microbatch 级别的 backward 会多次发生，如果每个 microbatch 都触发 data parallel 梯度同步，通信开销会很高，也不符合“一个 global batch 累计一次梯度”的语义。

Megatron 的策略是：

- 在大部分 microbatch backward 期间关闭异步梯度同步。
- 到最后一个能够完成完整 backward 的位置，再 `enable_grad_sync()`。
- 如果有自定义 `grad_sync_func`，在最后补一次 `config.grad_sync_func(model.parameters())`。
- 最后调用 `finalize_model_grads_func()` 统一处理 DP/TP/sequence parallel/embedding 相关梯度。

这对应论文里 “gradients are computed at the granularity of smaller microbatches” 和 “updates are accumulated over multiple microbatches before being applied at the granularity of a batch” 的思路。

## 12. `finalize_model_grads_func()` 什么时候调用

在 `forward_backward_pipelining_without_interleaving()` 中，`finalize_model_grads_func()` 的调用位置非常靠后，发生在：

1. warmup forward 完成。
2. steady 1F1B 完成。
3. cooldown backward 完成，也就是所有 in-flight microbatch 都已经 backward。
4. 必要时重新打开 grad sync，并补做自定义 `grad_sync_func(model.parameters())`。
5. 如果开启 `defer_embedding_wgrad_compute`，先调用 `finish_embedding_wgrad_compute()` 完成 embedding weight gradient GEMM。
6. 最后才调用 `config.finalize_model_grads_func(...)`。

源码条件是：

```text
if config.finalize_model_grads_func is not None and not forward_only:
    finish_embedding_wgrad_compute(...)
    config.finalize_model_grads_func(
        [model],
        total_num_tokens if config.calculate_per_token_loss else None,
        pg_collection=pg_collection,
    )
```

所以它只在训练路径调用，`forward_only=True` 时不会调用。它也不是每个 microbatch 调一次，而是每次 `forward_backward_pipelining_without_interleaving()` 调度完整个 microbatch batch 后调用一次。

从训练语义上看，调用点位于“本轮所有 microbatch 梯度已经在本 PP rank 上算完”之后、“optimizer step 真正更新参数”之前。它不是 backward 本身，而是 backward 之后的跨并行域梯度收尾。

`finalize_model_grads()` 的主要工作包括：

- 对数据并行副本之间的梯度做 all-reduce 或 reduce-scatter，对应 `model_chunk.finish_grad_sync()`。
- 对 DiT 里的 conditional embedding grads 做 PP/VPP all-reduce。
- 对 sequence parallelism 相关的 layernorm grads，以及非 tensor-parallel 参数梯度做 all-reduce。
- 对 pipeline parallelism 下首尾 stage 的 word embedding / position embedding grads 做 all-reduce。
- 更新 MoE router expert bias，并清理模型上的临时 tensor。
- 如果使用 per-token loss normalization，把最后一个 PP stage 上统计到的 `num_tokens` 广播到其他 PP rank，再跨 DP/CP rank all-reduce，最后按 `1 / num_tokens` 缩放梯度。

这解释了为什么 `forward_backward_pipelining_without_interleaving()` 要累积 `total_num_tokens`：普通 loss 平均时传 `None`；开启 `calculate_per_token_loss` 时，把全局有效 token 数交给 `finalize_model_grads()` 做最终梯度缩放。

### `defer_embedding_wgrad_compute` 的作用

`--defer-embedding-wgrad-compute` 的含义是：把最后一个 pipeline stage 上词表投影线性层的 weight gradient GEMM 延迟到 pipeline flush 阶段再做。命令行参数的 help 也写得很直接：`defers the vocabulary projection linear layer weight gradient compute to pipeline flush`。

这里的“词表投影线性层”通常就是 GPT 最后把 hidden states 投影到 vocab logits 的 `output_layer`。在 GPT model 初始化时，如果开启这个选项，最后 stage 会创建两个 buffer：

```text
embedding_activation_buffer: 保存 output_layer 的输入 activation
grad_output_buffer: 保存 output_layer backward 时的 grad output
```

forward 经过 `ColumnParallelLinear` 时，代码会把 `input_parallel` 放进 `embedding_activation_buffer`。backward 到这个线性层时，如果还在 deferral limit 内，就不立刻计算该层 weight gradient，而是把 `grad_output` 放进 `grad_output_buffer`，并跳过本次 wgrad GEMM。

等 `forward_backward_pipelining_without_interleaving()` 完成 cooldown，进入最终收尾阶段时，会先调用：

```text
finish_embedding_wgrad_compute(
    config, embedding_module, is_pp_last_stage(...), tp_group
)
```

`finish_embedding_wgrad_compute()` 只有在“当前 rank 是最后一个 PP stage 且开启 `defer_embedding_wgrad_compute`”时才真正工作。它会取出两个 buffer：

```text
embedding_activation_buffer
grad_output_buffer
weight
```

然后调用 `drain_embedding_wgrad_compute()`，用保存下来的 activation 和 grad output 补算 output embedding / vocab projection 的 weight gradient，并累积到 `weight.main_grad`。

这样做的目的不是改变数学结果，而是调度优化：1F1B steady 阶段设备通常比较忙，最后 stage 的 vocab projection wgrad GEMM 又很重。把这部分 wgrad 推迟到 pipeline flush/cooldown 之后，可以利用流水线排空阶段的空闲窗口，把一部分计算藏在 flush latency 里，提高整体吞吐。

它有几个约束和注意点：

- 只在 pipeline parallelism 下有意义；`pipeline_model_parallel_size == 1` 时配置会报错。
- 依赖 `gradient_accumulation_fusion`，因为 drain 阶段使用 fused wgrad accumulation GEMM 直接累积到主梯度。
- `wgrad_deferral_limit == 0` 表示所有 microbatch 的该层 wgrad 都延迟；大于 0 时只延迟指定数量的 microbatch。
- 因为会额外保存 activation 和 grad output buffer，它用内存换调度空间；是否划算取决于 vocab projection 的计算量、microbatch 数、pipeline bubble 和显存余量。

如果不调用 `finish_embedding_wgrad_compute()`，这些被延迟的 vocab projection wgrad 就不会被补算，`finalize_model_grads()` 和 optimizer 后续看到的 embedding/output layer 梯度会缺失或不完整。因此 Megatron 把它放在 `finalize_model_grads_func()` 之前：先把被延迟的本地 wgrad GEMM 全部 drain 完，再做跨 DP/TP/PP 的梯度同步和归约。

`finish_grad_sync()` 的作用是：确保本轮所有 microbatch 累积出来的模型梯度，已经在数据并行相关 group 里完成同步，之后 optimizer 才能拿到正确梯度。

在 `finalize_model_grads()` 里这一步是：

```python
for model_chunk in model:
    model_chunk.finish_grad_sync()
```

这里的 `model_chunk` 通常是 Megatron 的 distributed wrapper。它内部会对参数梯度 bucket 做 DP 维度的 `all-reduce` 或 distributed optimizer 场景下的 `reduce-scatter`。

为什么必须调用：

- 如果 `overlap_grad_reduce=True`，梯度同步可能在 backward 过程中已经异步发起了，`finish_grad_sync()` 负责 `wait`，保证通信完成。
- 如果 `overlap_grad_reduce=False`，同步通信反而是在 `finish_grad_sync()` 里触发的；不调用就根本不会做 DP 梯度同步。
- Megatron 前面用 `no_sync()` 避免每个 microbatch 都同步梯度，所以最后必须集中同步一次。

如果不调用，后果通常是严重错误：

- 普通 DP 下，每个 DP replica 只拿到自己数据 shard 的本地梯度，optimizer step 后不同 DP rank 的参数会发散。
- distributed optimizer 下，梯度没有完成 `reduce-scatter`，optimizer 看到的 grad shard 可能缺失、不完整或还在异步通信中。
- 后续的 per-token loss scaling、embedding/layernorm grad all-reduce、optimizer step 都建立在“主梯度已经同步完成”的前提上，不调用会导致梯度数值错误，甚至异步通信和下一轮训练产生 race。

一句话：`backward_step()` 只是把每个 microbatch 的梯度算出来并累积到本 rank；`finish_grad_sync()` 才把这些梯度变成跨 DP replica 一致、可供 optimizer 使用的最终梯度。

## 13. P2P 通信接口如何对应流水线边

普通 1F1B 中 activation 和 activation gradient 都只在相邻 stage 间传递：

```text
forward:  rank r -> rank r+1
backward: rank r <- rank r+1
```

源码里的几个 P2P 接口对应关系如下：

- `recv_forward()`：从前一个 stage 收 activation。
- `send_forward()`：向后一个 stage 发 activation。
- `send_forward_recv_backward()`：发当前 forward activation，同时收旧 microbatch 的 output gradient。
- `send_backward_recv_forward()`：发当前 backward input gradient，同时收下一轮 forward activation。
- `recv_backward()`：cooldown 阶段从后一个 stage 收 output gradient。
- `send_backward()`：把 input gradient 发给前一个 stage。

普通 1F1B 明确禁止 `config.overlap_p2p_comm`。也就是说，这个函数没有把 P2P 通信拆成异步 pre/post hook；通信 overlap 主要在 interleaved 1F1B 路径里支持。

## 14. Forward-only 分支

`forward_only=True` 时，函数仍然会使用 pipeline forward，但不保存 activation 队列，也不执行 backward/cooldown。

steady 中的逻辑变成：

```text
forward_step()
send_forward()
recv_forward()  # 如果后面还有 microbatch
```

这适用于 evaluation/inference 或只收集 forward 输出的场景。由于没有 backward，也不需要 `input_tensors`、`output_tensors`、`output_tensor_grad`。

## 15. 读源码时的关键不变量

理解这个函数可以抓住几个不变量：

- 一个真实 PP rank 只持有一个模型分片，不涉及 VPP chunk。
- 当前 rank 的 warmup 数量等于它距离最后一个 stage 的距离。
- `input_tensors` 和 `output_tensors` 是 FIFO，保证 microbatch forward/backward 配对。
- steady 中每轮都是“新 microbatch forward + 旧 microbatch backward”。
- cooldown 结束后 pipeline 中没有 in-flight microbatch。
- optimizer 不在这个函数内部更新权重，因此不需要保存多版本权重。
- activation stash 的峰值与 pipeline depth 相关，而不是与全部 microbatch 数线性相关。

## 16. 和论文概念的对应

可以把 Megatron 普通 1F1B 映射到论文术语：

```text
pipeline depth d
  -> pipeline_model_parallel_size

microbatch
  -> num_microbatches 中的一个切片

in-flight microbatches
  -> input_tensors / output_tensors 队列中尚未 backward 的项

1F1B steady state
  -> steady loop 中 forward_step + backward_step 的交替

pipeline flush
  -> cooldown 把剩余 backward 全部跑完

single weight version
  -> iteration 内不 optimizer step，所有 microbatch 梯度累计后统一更新
```

所以，Megatron-LM 的 `forward_backward_pipelining_without_interleaving()` 可以理解为一个工程化的 PipeDream-Flush 风格 1F1B：保留 1F1B 的高利用率和低 activation stash，同时通过 iteration 级 flush 和梯度累计保持简单稳定的单权重版本训练语义。
