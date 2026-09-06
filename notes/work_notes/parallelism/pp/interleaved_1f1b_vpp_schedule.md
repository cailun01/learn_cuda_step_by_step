# Megatron-LM Interleaved 1F1B / VPP 流水并行调度详解

本文结合论文 `Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM` 和 `megatron/core/pipeline_parallel/schedules.py` 中的 `forward_backward_pipelining_with_interleaving()`，解释 Megatron-LM 的 interleaved 1F1B，也就是 virtual pipeline parallelism，简称 VPP。

对应源码范围：

- `megatron/core/pipeline_parallel/schedules.py`
- `forward_backward_pipelining_with_interleaving()`
- 辅助函数：`get_pp_rank_microbatches()`、`get_schedule_table()`、`convert_schedule_table_to_order()`

## 1. 论文里的动机

论文第 2.2 节讨论 pipeline model parallelism。普通 pipeline parallelism 会把模型层切到多个设备上，一个 batch 再切成多个 microbatch，通过流水线执行。为了保持严格 optimizer 语义，每个 batch 末尾需要 pipeline flush：不再注入新 microbatch，等所有 in-flight microbatch 完成 backward，然后各设备同步 optimizer step。

普通 1F1B 已经比 GPipe 更省 activation memory：它在 warmup 后进入 steady state，每个 worker 执行一个 forward 再执行一个 backward，让 outstanding activation 数量最多约等于 pipeline depth，而不是 microbatch 总数。

但普通 1F1B 的 pipeline bubble 仍然和真实 pipeline stage 数 `p` 相关。论文给出的 bubble fraction 近似是：

```text
普通 1F1B bubble fraction ~= (p - 1) / m
```

其中：

- `p` 是 pipeline-model-parallel size。
- `m` 是每个 pipeline 中的 microbatch 数。

VPP 的核心想法是：每个设备不只负责一个连续模型段，而是负责多个更小的 model chunk。论文里的例子是，假设原来每个设备有 4 层：

```text
device 0: layers 1-4
device 1: layers 5-8
...
```

开启 interleaving 后，每个设备可以有两个 chunk：

```text
device 0: layers 1-2, 9-10
device 1: layers 3-4, 11-12
...
```

这样每个真实设备上有 `v` 个虚拟 pipeline stage，每个 chunk 的计算量约变成原来的 `1/v`。论文给出的 bubble 时间约缩小 `v` 倍：

```text
interleaved bubble fraction ~= (1 / v) * (p - 1) / m
```

代价是通信次数也大约增加 `v` 倍，因为原来一个 stage 边界被拆成了更多更小的 chunk 边界。论文总结得很直接：interleaved schedule 能减少 pipeline bubble，但不是免费的，它增加了 pipeline 通信量。

## 2. VPP 和普通 1F1B 的关系

普通 1F1B：

```text
每个真实 PP rank 持有 1 个 model partition
调度单位 = microbatch
```

Interleaved 1F1B / VPP：

```text
每个真实 PP rank 持有多个 model chunk
调度单位 = virtual microbatch = (microbatch_id, model_chunk_id)
```

Megatron 代码里的约定是：

```text
num_microbatches: 每个 model chunk 要处理的 microbatch 数
num_model_chunks: 当前 rank 上的 model chunk 数，也就是 virtual pipeline size
total_num_microbatches = num_microbatches * num_model_chunks

microbatch_id:        [0, num_microbatches)
model_chunk_id:       [0, num_model_chunks)
virtual_microbatch_id:[0, total_num_microbatches)
```

所以 VPP 不是多出一批数据，而是把同一批 microbatch 在多个 model chunk 上的执行展开成更细粒度的虚拟步骤。

## 3. 进入 VPP 的前提

`forward_backward_pipelining_with_interleaving()` 假设：

- `model` 必须是 list，每个元素是一个 model chunk。
- `data_iterator` 必须是 list，与 model chunk 对齐。
- 不支持 `adjust_tensor_shapes_fn`。
- `config.virtual_pipeline_model_parallel_size` 非空。

在参数层面，通常通过下面几种方式得到 virtual pipeline size：

- `--num-layers-per-virtual-pipeline-stage`
- `--num-virtual-stages-per-pipeline-rank`
- `--pipeline-model-parallel-layout`

如果 virtual size 最终为 1，Megatron 会把它当成不开 VPP。

## 4. Model Chunk 如何改变流水线

设真实 PP size 为 `p=4`，每个 rank 上有 `v=2` 个 chunk。论文中的直觉是：原来 4 个真实 stage，每个 stage 较大；现在可以理解成有 `p * v = 8` 个更小的虚拟 stage，但这些虚拟 stage 映射回 4 个真实设备。

一种典型交错映射可以理解为：

```text
rank 0: chunk 0, chunk 4
rank 1: chunk 1, chunk 5
rank 2: chunk 2, chunk 6
rank 3: chunk 3, chunk 7
```

Megatron 代码里当前 rank 只看到自己的 chunk list：

```text
model[0], model[1], ..., model[num_model_chunks - 1]
```

forward 时 chunk id 从小到大；backward 时方向反过来。源码里：

```text
def get_model_chunk_id(virtual_microbatch_id, forward):
    model_chunk_id = model_chunk_id_table[virtual_microbatch_id % total_num_microbatches]
    if not forward:
        model_chunk_id = num_model_chunks - model_chunk_id - 1
    return model_chunk_id
```

也就是说，同一个 `virtual_microbatch_id` 在 forward 和 backward 中会映射到相反方向的 chunk。

## 5. Schedule Table：把二维调度展开成一维

VPP 的关键数据结构是 `schedule_table`。它把 `virtual_microbatch_id` 映射到：

```text
(microbatch_id, model_chunk_id)
```

`get_schedule_table()` 按 `microbatch_group_size_per_vp_stage` 分组生成表。源码注释给了一个例子：`PP2 N3M5 VP2`，也就是 microbatch group size 为 3、总 microbatch 数为 5、VP 为 2：

```text
virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
microbatch_id         | 0 1 2 0 1 2 3 4 3 4
model_chunk_id        | 0 0 0 1 1 1 0 0 1 1
```

这张表说明：

- 前 3 个 virtual step 跑 chunk 0 的 microbatch 0、1、2。
- 接着跑 chunk 1 的 microbatch 0、1、2。
- 最后一组不足 3 个 microbatch，所以 chunk 0 跑 3、4，chunk 1 跑 3、4。

`microbatch_group_size_per_vp_stage` 越大，越倾向于连续跑同一个 chunk 的多个 microbatch；越小，chunk 切换更频繁。Megatron 对它有约束：

```text
pipeline_parallel_size <= microbatch_group_size_per_vp_stage <= num_microbatches
```

并且最后一组余数不能小于 `pipeline_parallel_size`，否则会引入 dependency bubble。

## 6. Warmup 数量

VPP 复用 `get_pp_rank_microbatches()` 计算当前 rank 需要多少 warmup virtual microbatch：

```text
num_warmup_microbatches =
    (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
    + (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
```

直观理解：

- `(pipeline_parallel_size - pipeline_parallel_rank - 1)` 仍然表示当前 rank 到最后真实 PP rank 的距离。
- `* 2` 来自 interleaved 1F1B 中 forward/backward 在虚拟 stage 上的相对错位。
- `(num_model_chunks - 1) * microbatch_group_size_per_vp_stage` 用来把当前 rank 上后续 model chunk 的 forward 也预热起来。

如果 `forward_only=True`，所有 virtual microbatch 都被视为 warmup，因为不需要 backward。

## 7. 每个 Chunk 独立维护队列

普通 1F1B 只有一组 FIFO：

```text
input_tensors
output_tensors
output_tensor_grads
```

VPP 变成每个 model chunk 一组 FIFO：

```text
input_tensors       = [[] for _ in range(len(model))]
output_tensors      = [[] for _ in range(len(model))]
output_tensor_grads = [[] for _ in range(len(model))]
```

原因是：同一个真实 rank 上的不同 chunk 处于不同的虚拟 pipeline 位置。某个 chunk 可能已经收到 activation 等待 forward，另一个 chunk 可能已经 forward 完等待 backward，还有一个 chunk 可能正在等待下游传回 gradient。

所以所有 activation stash 都要按 `model_chunk_id` 分开存。

## 8. Helper：Forward 和 Backward 如何选 Chunk

`forward_step_helper()` 做三件事：

1. 通过 `get_model_chunk_id(virtual_microbatch_id, forward=True)` 找当前 forward 要跑哪个 chunk。
2. 通过 `get_microbatch_id_in_model_chunk()` 找当前 chunk 内的 microbatch id。
3. 从 `input_tensors[model_chunk_id]` 里取正确的 input tensor，然后调用通用 `forward_step()`。

关键细节是 `num_released_microbatches()`。因为 VPP 不是严格 depth-first，同一个 chunk 的 input queue 里可能缓存了多个尚未使用或尚未释放的 activation。代码用：

```text
offset = num_released_microbatches(virtual_microbatch_id, model_chunk_id)
input_tensor = input_tensors[model_chunk_id][microbatch_id - offset]
```

来定位当前 microbatch 对应的 input。

`backward_step_helper()` 则反过来：

1. 用 `get_model_chunk_id(virtual_microbatch_id, forward=False)` 找 backward chunk。
2. 从该 chunk 的 `input_tensors/output_tensors/output_tensor_grads` 队头 pop。
3. 调用 `backward_step()` 得到 `input_tensor_grad`。

这仍然是 FIFO 思想，只是 FIFO 从一组变成了按 chunk 分组的多组。

## 9. 通信边界：PP first/last 和 VP first/last 同时判断

VPP 中“是否要通信”不能只看真实 PP rank，还要看当前 chunk 是否是虚拟首尾 stage。

forward 方向：

- 如果当前是 `vp_first_stage` 且真实 rank 是 `pp_first_stage`，forward 输入来自数据，不需要从前一个 rank 收 activation。
- 如果当前是 `vp_last_stage` 且真实 rank 是 `pp_last_stage`，forward 输出进入 loss，不需要发给下一个 rank。

backward 方向：

- 如果当前是 `vp_last_stage` 且真实 rank 是 `pp_last_stage`，backward 起点来自 loss，不需要从后一个 rank 收 output grad。
- 如果当前是 `vp_first_stage` 且真实 rank 是 `pp_first_stage`，backward 到头，不需要向前一个 rank 发 input grad。

源码用这些组合判断：

```text
_is_vp_first_stage(vp_stage=model_chunk_id) and is_pp_first_stage(pp_group)
_is_vp_last_stage(vp_stage=model_chunk_id) and is_pp_last_stage(pp_group)
```

`recv_tensor_from_previous_stage()` 负责根据当前 `virtual_microbatch_id`、forward/backward 方向和 rank 位置，判断下一次是否需要接收，以及收到的 tensor 应该放到哪个 `model_chunk_id` 的队列里。

## 10. Warmup 阶段

主循环第一段是 warmup：

```text
for k in range(num_warmup_microbatches):
    cur_model_chunk_id = get_model_chunk_id(k, forward=True)
    recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(k, forward=True)
    output_tensor = forward_backward_helper_wrapper(f_virtual_microbatch_id=k)
    send forward output and maybe recv next forward input
```

warmup 只执行 forward，不做 backward。它的作用和普通 1F1B 一样：先把 virtual pipeline 填起来，让后面的真实 rank 和后面的 virtual chunk 有足够的 activation 可以开始工作。

区别是：warmup 的每个 `k` 是 virtual microbatch id，不再只是普通 microbatch id。因此 warmup 可能在当前 rank 上切换不同 model chunk。

如果不开 P2P overlap，warmup 主要用：

```text
send_forward_recv_forward()
```

在最后一个 warmup step、即将进入 steady 且训练模式下，可能用：

```text
send_forward_backward_recv_forward_backward()
```

提前接收第一份 backward gradient，放进 `output_tensor_grads[num_model_chunks - 1]`。

## 11. Steady 阶段：Interleaved 1F1B

steady loop 是：

```text
for k in range(num_microbatches_remaining):
    forward_k = k + num_warmup_microbatches
    backward_k = k
    run forward virtual microbatch forward_k
    run backward virtual microbatch backward_k
    communicate forward activation and backward gradient
```

这就是 VPP 版 1F1B：

- forward 处理的是更靠后的 virtual microbatch。
- backward 处理的是较早的 virtual microbatch。
- 两者可能属于不同 model chunk。

不开 P2P overlap 时，代码逻辑比较集中：

```text
output_tensor, input_tensor_grad = forward_backward_helper_wrapper(
    f_virtual_microbatch_id=forward_k,
    b_virtual_microbatch_id=backward_k,
)

send_forward_backward_recv_forward_backward(...)
```

`forward_backward_helper_wrapper()` 先 forward，再 backward。随后组合通信函数同时做四件事：

- 发送 forward activation 到下游。
- 发送 backward input gradient 到上游。
- 从上游接收下一份 forward activation。
- 从下游接收下一份 backward output gradient。

收到的 activation 会放入：

```text
input_tensors[next_forward_model_chunk_id]
```

收到的 output gradient 会放入：

```text
output_tensor_grads[next_backward_model_chunk_id]
```

这就是 interleaving 的核心：计算和通信都围绕 virtual microbatch id 推进，而 tensor 缓存按 model chunk 拆开。

## 12. P2P Overlap 路径

VPP 支持 `config.overlap_p2p_comm`，普通 non-interleaved 1F1B 不支持。

开启 overlap 后，steady 中的通信被拆成四个 hook：

- `pp_pre_forward()`：等待上一轮异步 forward recv 完成。
- `pp_post_forward()`：异步发送 forward 输出，并预取下一份 forward 输入。
- `pp_pre_backward()`：等待上一轮异步 backward recv 完成。
- `pp_post_backward()`：异步发送 backward input grad，并预取下一份 backward gradient。

然后调用：

```text
forward_backward_helper_wrapper(
    f_virtual_microbatch_id=forward_k,
    b_virtual_microbatch_id=backward_k,
    pre_forward=pp_pre_forward,
    pre_backward=pp_pre_backward,
    post_forward=pp_post_forward,
    post_backward=pp_post_backward,
)
```

这样做的目的不是改变调度语义，而是把 P2P 通信和当前 rank 的 compute 尽量重叠。代价是代码里要维护更多 wait handle 和临时 recv buffer：

```text
recv_prev_wait_handles
recv_next_wait_handles
send_next_wait_handle
send_prev_wait_handle
fwd_recv_buffer
bwd_recv_buffer
```

`overlap_p2p_comm_warmup_flush` 进一步把 warmup/cooldown 的收发也做成 prefetch/async 风格。

## 13. Cooldown 阶段

steady 结束后，还有 warmup 留下来的 virtual microbatch 没有 backward。cooldown 从：

```text
k = num_microbatches_remaining
```

一直跑到：

```text
k = total_num_microbatches - 1
```

每步只做 backward：

```text
cur_model_chunk_id = get_model_chunk_id(k, forward=False)
recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(k, forward=False)
_, input_tensor_grad = forward_backward_helper_wrapper(b_virtual_microbatch_id=k)
send_backward_recv_backward(...)
```

这和普通 1F1B 的 cooldown 一样，是为了把 pipeline drain 干净。只是 VPP drain 的对象是剩余 virtual microbatch，并且 backward chunk 顺序是反向 chunk id。

cooldown 结束后，代码会：

- 等待剩余 send/recv handle。
- 打开 grad sync。
- 对尚未同步的 model chunk 调用 `grad_sync_func`。
- 调用 `finish_embedding_wgrad_compute()`。
- 调用 `finalize_model_grads_func(model, ...)`。

注意这里传入的是整个 `model` list，而普通 1F1B 传的是 `[model]`。

## 14. 梯度同步和参数同步

VPP 下每个 rank 有多个 model chunk，所以 `grad_sync_func` 和 `param_sync_func` 都可能是 list：

```text
config.grad_sync_func = [func_for_chunk0, func_for_chunk1, ...]
config.param_sync_func = [func_for_chunk0, func_for_chunk1, ...]
```

函数开始时会关闭 grad sync：

```text
disable_grad_sync()
```

每个 chunk 最后一个 microbatch backward 到来时，才开启或触发对应 chunk 的梯度同步：

```text
if is_last_microbatch_for_model_chunk(...):
    enable_grad_sync()
    config.grad_sync_func[grad_sync_chunk_id](model[grad_sync_chunk_id].parameters())
```

如果某些 chunk 没有在主循环中触发同步，cooldown 末尾会补上：

```text
for model_chunk_id in range(num_model_chunks):
    if model_chunk_id not in synchronized_model_chunks:
        config.grad_sync_func[model_chunk_id](model[model_chunk_id].parameters())
```

参数同步也类似。开头会先同步前两个 chunk，之后在 `forward_step_helper_preprocess()` 中根据即将进入的 chunk 预取参数。这样做通常服务于 distributed optimizer / parameter gather overlap。

## 15. 为什么 VPP 能降低 Bubble

论文中的核心结论是：如果每个设备有 `v` 个 model chunk，每个 chunk 的 forward/backward 时间近似是普通 stage 的 `1/v`，那么 pipeline bubble 的时间也约缩小 `v` 倍：

```text
普通 1F1B bubble ~= (p - 1) * (t_f + t_b)
VPP bubble       ~= (p - 1) * (t_f + t_b) / v
```

换成 fraction：

```text
普通 1F1B: (p - 1) / m
VPP:       (1 / v) * (p - 1) / m
```

Megatron 代码中对应的实现是：真实 rank 上多个 chunk 交错执行，让一个真实 rank 在等待某个虚拟 stage 的通信或依赖时，可以处理另一个 chunk 的 microbatch，从而让 flush 更早发生、减少空闲时间。

## 16. 代价和约束

VPP 的收益不是免费的。

主要代价：

- 通信次数增加约 `v` 倍，因为原来一个大 stage 边界拆成多个小 chunk 边界。
- 调度复杂度明显增加，需要 `schedule_table`、多个 tensor queue、更多 P2P wait handle。
- 每个 rank 上会有多个 model chunk，参数同步和梯度同步都要按 chunk 管理。

主要约束：

- microbatch 数需要和 PP/VPP 调度兼容。论文里说 interleaved schedule 要求 microbatch 数是 pipeline parallel degree 的整数倍；代码进一步用 `microbatch_group_size_per_vp_stage` 检查最后一组是否会产生 dependency bubbles。
- 每个 chunk 的计算量最好均衡，否则 interleaving 不能有效减少等待。
- 通信带宽必须足够，否则额外通信可能抵消 bubble 减少带来的收益。

## 17. 和普通 1F1B 的对照

```text
普通 1F1B
  调度单位: microbatch
  每个 rank 的模型: 一个连续 partition
  队列: input_tensors/output_tensors 各一组
  bubble: 约 (p - 1) / m
  通信: 每个 stage 边界一次

Interleaved 1F1B / VPP
  调度单位: virtual_microbatch_id = (microbatch_id, model_chunk_id)
  每个 rank 的模型: 多个 model chunk
  队列: 每个 chunk 一组 input/output/grad queue
  bubble: 约 (1 / v) * (p - 1) / m
  通信: chunk 边界更多，约增加 v 倍
```

一句话总结：VPP 是把普通 1F1B 的 stage 再切细，并把一个真实 rank 上的多个 chunk 交错调度。它用更多、更细的 P2P 通信换更小的 pipeline bubble，在大规模训练中可以提升吞吐；Megatron 的实现核心就是 `schedule_table + virtual_microbatch_id + per-chunk FIFO + warmup/steady/cooldown`。
