# Layer-wise optimizer：数据并行里按整张矩阵切优化器状态

> 博客：[Advancing Emerging Optimizers for Accelerated LLM Training with NVIDIA Megatron](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)（Hao Wu 等，NVIDIA，2026-04-22）
> 本地摘录：[`Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md`](../../../../markdowns/blog/Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md)，对应原文 “Layer-wise distributed optimizer” 一节
> Megatron Core：`megatron/core/optimizer/layer_wise_optimizer.py` 的 `LayerWiseDistributedOptimizer`
> 从 Muon 读过来：[`layer_wise_optimizer.md`](../../optim/muon/layer_wise_optimizer.md)

前五节写场景：做数据并行时，优化器状态怎样分到各张卡上。第 6 节按当前 Megatron Core 的 `layer_wise_optimizer.py` 写实现。Muon 的更新公式、Newton-Schulz 迭代和 Emerging-Optimizers 库，写在 Muon 目录的笔记里。张量并行还会把同一张矩阵切到多张卡上，博客把那一部分放在后面的 “Distributed Newton-Schulz” 一节，这里不展开。和 Megatron-Canzona 的差别写在 [`canzona.md`](./canzona.md) 末尾。

## 1. 场景

大规模训练里，AdamW 常用按元素切分的分布式优化器。数据并行是指每张卡各看一份不同的数据，梯度要在这些卡之间相加。这种优化器把优化器状态均匀切到数据并行组的各张卡上，一步更新是：

1. 每张卡只保存自己那一段参数的优化器状态。
2. 梯度先在各卡之间相加，再按段分发。这个操作叫 reduce-scatter。每张卡只收到自己负责的那一段梯度。
3. 每张卡只更新自己负责的那一段参数。
4. 每张卡把自己更新后的那一段发给组里所有卡，使每张卡都得到完整权重。这个操作叫 all-gather。完整权重用于下一次前向计算。

Adam 对每个元素单独缩放。更新一个元素只需要这个元素自己的梯度，所以每张卡只拿到这一段梯度就够算出更新。

Muon 需要整张矩阵。它用 Newton-Schulz 迭代把动量矩阵近似成正交矩阵，这一步的输入是整张二维权重的梯度。博客还举了 SOAP。SOAP 先对整张梯度做特征分解，再在分解得到的坐标系里做 Adam，同样要看到整张矩阵才能算出更新。如果仍按元素把同一张矩阵切到多张数据并行卡上，任何一张卡都看不到完整梯度，算不出这次更新。要算的话，得先把散落在各卡上的梯度收集到同一张卡。

Layer-wise optimizer 仍在数据并行组里分摊优化器状态和更新，但每次分出去的是整张矩阵。不同的矩阵分给不同的卡。每张卡拿到若干张完整矩阵，在本地做完 Newton-Schulz 或特征分解，再把更新后的权重发给同组的其它卡。

同目录的 [Megatron DDP 笔记](./megatron_ddp_paper_code_walkthrough.md) 写的是另一件事：把多个小梯度拼成一批再通信，以及按元素切分的分布式优化器。Layer-wise optimizer 继续使用那套数据并行通信，改的是每张矩阵归哪张卡保存和更新。

## 2. 博客里的 layer 指一张权重矩阵

博客里的 layer，指的是一张要一起做正交化或特征分解的权重。对 Muon 来说，这就是一个线性层的二维权重矩阵。一个 Transformer 层里有多张这样的矩阵：注意力的 \(W_q, W_k, W_v, W_o\)，以及 MLP 的 up、gate、down。每张矩阵单独正交化，计算时只用它自己的梯度。

所以每次分给一张卡的是一个参数。同一个 Transformer 层里的 \(W_q\) 和 up 可以分到不同的卡上。嵌入、输出头、bias 和一维向量不做 Newton-Schulz，这些参数继续用 AdamW，按元素更新。

Megatron 用 `is_managed_by_layer_wise_optimizer` 决定一个参数由哪个优化器更新。三个条件同时满足才由 Layer-wise optimizer 更新：参数是二维的；调用方没有把它排除出 Muon；它不是嵌入层或输出层的参数。这些参数放进哪一个优化器，由下面的预计算布局决定。

### 预计算布局

预计算布局是训练开始前算好的一张位置表。对每个需要梯度的参数，它记下三件事：这个参数在连续的参数与梯度缓冲区里从哪个下标开始、到哪个下标结束；它属于哪一个数据并行分片；它落在哪一个 bucket。代码里的开关是 `use_layer_wise_param_layout`，默认打开。计算函数是 `LayerWiseDistributedOptimizer.compute_full_param_layout`。DDP 封装模型之前就得到这张表，并按它分配缓冲区。优化器步里只查表，不再重新决定切分。

这张表直接决定后面几节里的三条行为：

1. 一个参数的全部元素落在同一个数据并行分片上。沿数据并行，矩阵不会被切成几段。
2. 同一个 bucket 里，各分片被补到同样长度。梯度因此可以做等长的 reduce-scatter，每张卡只收到自己负责的那些矩阵的完整梯度。
3. 符合上面三个条件的二维矩阵进入 `LayerWiseDistributedOptimizer`。嵌入、bias 和 LayerNorm 进入另一块缓冲区，由另一个 `DistributedOptimizer` 按元素更新。

`--no-use-layer-wise-param-layout` 关掉这张表。分配改由 `_shard_params_ping_pong` 在优化器创建时按元素个数来回进行。梯度改为先在数据并行组里全部相加。Muon 和 AdamW 都留在 `LayerWiseDistributedOptimizer` 里。装箱算法和通信细节在第 6.1 与 6.4 节。

## 3. 一次更新在数据并行组里怎么走

`LayerWiseDistributedOptimizer` 的实现说明写了六步：

1. 这些矩阵被分成若干组。每个数据并行进程的优化器只保留分给自己的矩阵。沿数据并行，一个矩阵的全部元素都落在同一个进程上，不会被切成几段。默认布局在 `compute_full_param_layout` 里保证参数不跨过 shard 边界；旧布局 `_shard_params_ping_pong` 也是把整个参数分给一个进程。若张量并行已经把这个权重切开，这里保留的是本进程参数张量的全部元素，不是把各张量并行分片拼起来之后的逻辑矩阵。拼不拼回去，由第 5 节的正交化方式决定。
2. 数据并行下，每张卡本来就保存着完整模型。梯度怎样到达本卡，由参数布局决定，两条路径都在第 6 节。当前默认打开预计算布局 `use_layer_wise_param_layout`（第 6.1–6.3 节）：DDP 做 reduce-scatter，每张卡只收到自己负责的那些矩阵的梯度，而且每张矩阵的梯度仍然是完整的。加上 `--no-use-layer-wise-param-layout` 则用第 6.4 节的旧布局 `_shard_params_ping_pong`：梯度先在组里全部相加，每张卡都能看到完整梯度，只有分到该矩阵的卡更新它。
3. 只有负责这张矩阵的进程更新它。
4. 计算梯度范数，并统计梯度里有多少个零。这两项在 `step` 里对所有卡做一次全局求和。
5. 默认布局下，`LayerWiseDistributedOptimizer` 只持有 Muon，并且只更新本进程分到的矩阵。嵌入、bias、LayerNorm 的 AdamW 由外层 `ChainedOptimizer` 里的另一个 `DistributedOptimizer` 更新，同样只改本进程负责的那一段。关掉预计算布局时，AdamW 的优化器和 Muon 一起放进 `LayerWiseDistributedOptimizer`：它继承 `ChainedOptimizer`，`step` 时按顺序调用这些子优化器。类说明里的 “muon + adamW” 指的是这条旧路径。
6. 把更新后的参数发回每一张卡。这一步调用 `torch.distributed.all_gather`。

按元素切分时，同一张矩阵的梯度会被切成几段，每段落在不同的卡上。Layer-wise optimizer 保持每张矩阵完整。各卡负责的矩阵不一样大，所以收齐参数时，每张卡发出的数据长度也不一样。长度不同时，接收缓冲按各卡的实际元素个数切开。PyTorch 的 NCCL 后端发现各段长度不等，就在内部改成一组点对点的发送和接收。博客把这种不等长收集叫做 `all_gatherv`。代码里没有这个名字的函数。如果分片事先补齐到同样长度，这一步就是普通的等长 all-gather。

命令行同时打开 `--optimizer muon` 和 `--use-distributed-optimizer` 时，`megatron/training/arguments.py` 会打开 `use_layer_wise_distributed_optimizer`，并关掉原来的 `use_distributed_optimizer`。这样 Muon 使用按矩阵切分的优化器，不再使用按元素切分的那一个。`--optimizer dist_muon` 是旧写法，解析之后也进入同一套配置。

## 4. 各卡收集的数据长度不同

按元素切分时，可以把每张卡分到的元素个数做成一样，all-gather 的每一段长度相同。按整张矩阵分时，注意力矩阵和 MLP 矩阵大小不同，每张卡要发出的更新长度也不同。博客因此写成 `all_gatherv`。当前代码仍调用 `torch.distributed.all_gather`，靠不等长的接收缓冲得到同样的效果。另一种做法是先把每个分片补齐到相同长度，再做等长的 all-gather，用的是 DDP 参数缓冲区上的 `start_param_sync`。

博客写，他们当时的实现会在优化器步骤结束时立刻把参数收齐。这段通信单独占用一段时间，不能和前向或反向计算同时进行。按元素切分的优化器里已经有一种做法：把 all-gather 推迟到下一批数据的前向计算，让通信和计算重叠。博客把这列为后续工作。

各卡的计算时间也不容易一样长。注意力矩阵和 MLP 矩阵的 Newton-Schulz 计算量不同，所以即使分配再仔细，各卡的耗时也不会完全相同。博客当时按轮转分配：第 1 张矩阵给第 1 张卡，第 2 张给第 2 张卡，分完一圈再回到第 1 张卡。当前这份 Megatron Core 在 `_compute_per_buffer_param_layout` 里按估计计算量分配。一张 \(m \times n\) 的矩阵，估计代价大约是 \(\max(m,n)\cdot\min(m,n)^2\)。每张新矩阵都分给当前累计代价最小的那张卡，并且矩阵保持完整，不会从中间切开。

## 5. 和张量并行各管什么

数据并行决定这张矩阵归哪张卡更新。张量并行是另一件事：训练时已经把同一张矩阵沿某一维切到多张卡上，正交化时要怎样处理这些碎片。

博客在 `TensorParallelMuon` 里给了三种做法。

- duplicated：先用 all-gather 把动量收成整张矩阵，然后每张卡各自做完整的 Newton-Schulz，最后只把自己负责的那一块写回权重。无论迭代几步，通信只有开始时的这一次。
- distributed：把 Newton-Schulz 里的矩阵乘法分到张量并行组的各张卡上。每一步迭代里，第一次矩阵乘法之后要做一次 all-reduce。每张卡只算其中一部分乘法，通信次数变多。
- blockwise：每张卡只用自己手里的那一块动量和权重做正交化，不再为这一步通信。这样算出的更新，和把整张动量矩阵放在一起正交化，结果不一样。

两种并行同时使用时，Layer-wise optimizer 只决定每个参数归哪个数据并行进程，不再沿数据并行把这个参数切开。这个参数如果已经被张量并行切开，整张矩阵的正交化交给上面三种做法。

## 6. Megatron 里怎么实现

下面按一次启动和一步迭代的调用顺序，对着 `megatron/training/training.py` 与 `megatron/core/optimizer/layer_wise_optimizer.py` 来看。`LayerWiseDistributedOptimizer` 继承 `ChainedOptimizer`。它自己不算 Newton-Schulz，只决定每个矩阵归哪个数据并行进程，再调用里面的优化器更新本进程的参数。

### 6.1 封装 DDP 之前算出布局

`wrap_model_chunks_with_ddp` 在构造 `DistributedDataParallel` 之前分支。两条条件都成立时，它把 `ddp_config.use_distributed_optimizer` 设回真，打上归属标记，并把布局函数换成 Layer-wise 的版本。命令行解析时曾经关掉 `use_distributed_optimizer`，这里打开，是为了让梯度走 reduce-scatter。

```python
# megatron/training/training.py, wrap_model_chunks_with_ddp
if use_layer_wise_distributed_optimizer and use_layer_wise_param_layout:
    ddp_config.use_distributed_optimizer = True
    compute_layout = LayerWiseDistributedOptimizer.compute_full_param_layout
    tag_params_for_buffer_routing(model_chunks)
elif not use_layer_wise_distributed_optimizer and ddp_config.use_distributed_optimizer:
    compute_layout = DistributedOptimizer.compute_full_param_layout
else:
    compute_layout = None
```

`tag_params_for_buffer_routing` 给每个需要梯度的参数写入 `is_managed_by_layer_wise_optimizer`。DDP 按这个标记把参数放进不同的连续缓冲区：二维 Muon 矩阵一块，嵌入、bias、LayerNorm 另一块。

接着对每个 model chunk 调用 `compute_layout`。Layer-wise 的 `compute_full_param_layout` 再按缓冲区分开：标记为 Layer-wise 的缓冲区用自己的 `_compute_per_buffer_param_layout`，其余缓冲区用 `DistributedOptimizer` 的按元素布局。算完的 `FullParamLayout` 传进 DDP，挂在 `model_chunk.full_param_layout` 上。DDP 按这张表分配缓冲区。

优化器对象在 DDP 封装之后才创建。`LayerWiseDistributedOptimizer.__init__` 从每个 chunk 取出这张表，交给 `shard_params`：

```python
# layer_wise_optimizer.py, LayerWiseDistributedOptimizer.__init__
full_param_layouts = [
    chunk.full_param_layout
    for chunk in model_chunks
    if hasattr(chunk, 'full_param_layout') and chunk.full_param_layout is not None
] or None
self.shard_params(optimizers, full_param_layouts)
self.use_buffer_param_sync = full_param_layouts is not None
```

有表时 `use_buffer_param_sync` 为真，更新后的参数收集走 DDP 缓冲区上的 `start_param_sync`。没有表时为假，走后面的 `_shard_params_ping_pong` 和 `allgather_params`。

`shard_params` 本身只有一个分支。数据并行进程数为 1 时直接返回，不做切分。否则有表就查表，没有表就走旧的来回分配：

```python
if full_param_layouts is not None:
    self._shard_params_from_layout(...)
else:
    self._shard_params_ping_pong(...)
```

同一段 `__init__` 里还有一条断言：`intra_dp_cp` 的进程数必须等于 `dp_cp`。Layer-wise 按整个数据并行组分配矩阵，而 `num_distributed_optimizer_instances > 1` 时，梯度的 reduce-scatter 发生在更小的组里。本进程可能要更新一个矩阵，却没有这个矩阵的完整梯度，所以这里直接报错。

Muon 的参数组交给 `LayerWiseDistributedOptimizer`。嵌入、bias、LayerNorm 另建一个 `DistributedOptimizer`。`_shard_params_from_layout` 遇到 `buffer_key.is_managed_by_layer_wise_optimizer` 为假的缓冲区就 `continue`，不把它们收进自己的参数组。

`--no-use-layer-wise-param-layout` 使上面的 `if` 不进入，`compute_layout` 保持 `None`，DDP 拿不到 `full_param_layout`。见 6.4。

### 6.2 布局怎样保证矩阵不被切开

`_compute_per_buffer_param_layout` 收到的参数列表是模型定义的前向顺序。函数内部用 `reversed(params)` 按反向传播顺序走。`bucket_size` 是一个桶大约装多少个元素。它为 `None` 时不切开，全部参数合成一个桶。

沿反向顺序，参数先进入临时列表 `chunk_params`。列表里的元素个数达到 `bucket_size`，或者参数已经走完，才调用 `_emit_bucket`。桶就是这段连续缓冲区。打开 `overlap_grad_reduce` 时，这段反向一结束就可以对这个桶做 reduce-scatter，不必等整个模型的反向结束。

`_emit_bucket` 把这一段里的参数按 Newton-Schulz 估计计算量从大到小排序，再放到当前累计计算量最小、并且还放得下的分片上。计算量跨 bucket 保留在 `shard_compute_loads` 里，避免大矩阵挤在同一个桶里。

```python
# _compute_per_buffer_param_layout 内部的 _ns_compute_cost 与 _emit_bucket
if param.dim() != 2:
    return param.data.nelement()
m, n = param.data.shape
if getattr(param, 'is_gtp_weight_remat', False):
    m = m * getattr(param, 'gtp_remat_size', 1)
small = min(m, n)
return m * n * small

for param in sorted(chunk_params, key=lambda p: -_ns_compute_cost(p)):
    numel = param.data.nelement()
    candidates = [
        s for s in range(dp_size)
        if pad_param_start(shard_cursors[s]) + numel <= max_shard_numel
    ]
    min_shard = (
        min(candidates, key=lambda s: shard_compute_loads[s])
        if candidates
        else min(range(dp_size), key=lambda s: shard_cursors[s])
    )
    shard_assignments[min_shard].append((param, numel))
    shard_compute_loads[min_shard] += _ns_compute_cost(param)
```

二维参数的估计量是 \(m \cdot n \cdot \min(m, n)\)。权重若沿第 0 维被 GTP 切开，正交化前会先把这些行拼回来，估计时就把行数乘上 `gtp_remat_size`。非二维参数没有 Newton-Schulz，估计量就是元素个数。`max_shard_numel` 大约是这段平均值的 1.3 倍（`_NUMEL_EPSILON = 0.3`）。每个候选分片都放不下时，放到当前元素最少的分片。

放入之前，分片里已有元素的末尾先对齐到 64 个元素的倍数，这是 `pad_param_start`。一个参数只调用一次 `append`，所以它的全部元素进同一个分片。一个桶里，各分片再补到同样长，并对齐到 `_shard_divisor`。这个数是 64 与「桶尾对齐长度除以数据并行进程数」的最小公倍数。共享的嵌入单独占一个桶，只放在 0 号分片，其余分片补上同样长度的空位，供跨流水线阶段的 all-reduce 使用。

优化器创建时，`_shard_params_from_layout` 用缓冲区下标反推分片号，并检查参数没有越过该分片的终点：

```python
shard_size = (bucket_end_index - bucket_start_index) // layout.num_optimizer_shards
shard_id = (param_start_index - bucket_start_index) // shard_size
assert param_end_index <= shard_end_index, (
    "... The layout must keep every param fully within one shard."
)
if shard_id == local_rank:
    param_groups_this_rank[group_index].append(param)
# ...
group["params"] = local_params
```

稠密参数的 `local_rank` 是 `dp_cp` 里的进程号，专家参数是 `expt_dp` 里的进程号。替换之后，内部优化器的 `step` 只能看见本进程的矩阵。半精度封装在这次替换之后才做：`Float16OptimizerWithFloat16Params` 包住原始优化器，FP32 主权重和动量只为本进程的参数创建。

### 6.3 梯度怎样到本卡，更新后又怎样发出去

默认布局下，DDP 对这个缓冲区做 reduce-scatter。每个分片里的矩阵是完整的，所以本进程收到的是这些矩阵的完整梯度。

外层 `ChainedOptimizer` 对每个子优化器调用的是 `step_with_ready_grads`，不会走到子类自己的 `step`。所以参数收集写在这个方法里。它先调用 `super().step_with_ready_grads()`，里面的 Muon 只更新本进程的矩阵。梯度范数和梯度里的零元素个数由 `_get_grad_norm_for_group` 与 `count_zeros` 对 `grad_stats_parallel_group` 做全局归约。

```python
def step_with_ready_grads(self) -> bool:
    success = super().step_with_ready_grads()
    if not self.overlap_param_gather:
        if self.layerwise_param_sync_via_bucket_group:
            self.start_param_sync_for_bucket_group_subset()
        else:
            self.allgather_params()
    return success
```

`overlap_param_gather` 为真时，这个函数在更新之后直接返回。all-gather 推迟到下一次前向的 DDP 钩子。为假、并且由各个桶发起同步时，`start_param_sync_for_bucket_group_subset` 只遍历 `is_managed_by_layer_wise_optimizer` 为真的 bucket group，避免和另一个 `DistributedOptimizer` 对同一块缓冲区通信两次。分片事先补齐到同样长度，这是等长的 all-gather，结果直接写进参数缓冲区。两条都不成立时，`allgather_params` 把本进程的参数拉成一维，调用 `torch.distributed.all_gather`。各进程的长度可以不同，接收缓冲按实际长度切开，再拆回各个矩阵。

### 6.4 旧实现：按元素个数来回分配

没有 `full_param_layout` 时，`shard_params` 进入 `_shard_params_ping_pong`。全部参数按元素个数从小到大排序，再按来回的顺序分给各进程。4 个进程、10 个参数时，下标序列是 0、1、2、3、3、2、1、0，再重复。排好序的 p0 到 p9 会变成：进程 0 拿到 p0、p7、p8，进程 1 拿到 p1、p6、p9，进程 2 拿到 p2、p5，进程 3 拿到 p3、p4。每个参数仍然整块分给一个进程。

这条路径上 DDP 不做 reduce-scatter。梯度先在组里全部相加，每个进程都有完整梯度，只有分到该矩阵的进程更新它。Muon 矩阵和 AdamW 参数都留在这一个优化器里。更新后的参数用 6.3 里的 `allgather_params` 发回。

### 6.5 保存检查点时怎样避免多个进程写同一份状态

每个进程只保存自己那些矩阵的优化器状态。`sharded_state_dict` 把区分副本的 `replica_id` 收成一份写入者。整数形式直接写成 0。三元组 `(PP, TP, DP)` 交给 `_fold_replica_id`，数据并行那一维写成 0；GTP 上各进程持有相同副本时，再把 GTP 的进程号折进另一维，避免多个进程被当成同一份状态的写入者。

```python
# sharded_state_dict
if isinstance(sh_base.replica_id, int):
    sh_base.replica_id = 0
else:
    sh_base.replica_id = _fold_replica_id(
        sh_base.replica_id, getattr(sh_base, 'key', ''), gtp_fold
    )
```

某一进程上的参数组可能是空的，超参数却要和别的进程一致。保存前 `_all_gather_param_group_metadata` 用 `all_gather_object` 收集各组的超参数，取第一份非空的写进检查点。空的 FP32 主权重列表会换成一个不写入文件的占位对象，并把列表改成按下标索引的字典。分布式检查点不接受这种空列表，`load_state_dict` 再按下标排序改回列表。

### 6.6 和 overlap_param_gather、overlap_grad_reduce 一起用时，一次迭代里发生什么

下面按默认布局来写：`use_layer_wise_param_layout` 打开，DDP 的 `use_distributed_optimizer` 被重新打开。梯度通信因此是 reduce-scatter，参数通信是补齐之后的等长 all-gather。`overlap_param_gather` 必须和 `overlap_grad_reduce` 一起开。`overlap_param_gather_with_optimizer_step` 与 Layer-wise optimizer 不能同时用，这里不写。`align_param_gather` 改由流水线调度直接发出 all-gather，前向钩子不再负责发出下一个桶，这里也不写。

一次迭代的调用顺序是：

```text
train 的一步
├─ 前向
│   └─ 每个子模块的 forward 之前
│       DistributedDataParallel 注册的 forward pre-hook
│       └─ _finish_param_sync_for_bucket_group
│           └─ _ParamAndGradBucketGroup.finish_param_sync
│               ├─ 本桶还没发出：start_param_sync
│               │   └─ all_gather_into_tensor，异步，写入参数缓冲区
│               ├─ 等待本桶的 all-gather 结束
│               └─ next_param_gather_bucket_group.start_param_sync
│                   提前发出下一个桶，和后面的前向计算重叠
├─ 反向
│   └─ 某个参数的梯度算完
│       AccumulateGrad 上的 hook
│       └─ DistributedDataParallel._make_backward_post_hook
│           ├─ 把 param.grad 加进 param.main_grad，然后丢掉 param.grad
│           └─ 仅最后一个 microbatch：
│               _ParamAndGradBucketGroup.register_grad_ready
│               └─ 这个桶里的梯度都齐了：start_grad_sync
│                   └─ reduce_scatter，异步
│                       结果写进本进程那一段梯度缓冲
├─ 反向结束
│   finalize_model_grads
│   └─ DistributedDataParallel.finish_grad_sync
│       └─ _ParamAndGradBucketGroup.finish_grad_sync
│           ├─ 等待还没结束的 reduce-scatter
│           └─ 把 param_gather_dispatched 清掉
│               下一次前向才会重新发出参数 all-gather
└─ optimizer.step
    ChainedOptimizer._step
    ├─ LayerWiseDistributedOptimizer.step_with_ready_grads
    │   ├─ super().step_with_ready_grads() 只更新本进程的矩阵
    │   └─ overlap_param_gather 为真：跳过 start_param_sync 与 allgather_params
    └─ DistributedOptimizer.step_with_ready_grads
        ├─ 更新嵌入、bias、LayerNorm 在本进程的那一段
        └─ 同样跳过这里的参数收集
```

前向钩子是在用 DDP 封装模型时注册的。`overlap_param_gather` 为真时，`DistributedDataParallel.__init__` 调用 `enable_forward_pre_hook`，给每个子模块挂上这个钩子。钩子只看该模块自己直接持有的参数，找到参数所在的桶，先等这个桶的 all-gather 结束，再发出下一个桶。DDP 初始化时已经把桶按前向顺序连成一条链，连到 `next_param_gather_bucket_group`。模型参数是参数缓冲区上的视图，all-gather 直接写进这块缓冲区。

反向钩子也是封装时注册的，挂在每个参数的梯度累加节点上。梯度先加进 `main_grad`。前面的 microbatch 被 `no_sync` 包住，桶上的 `is_last_microbatch` 为假，`register_grad_ready` 不计数，也不发通信，梯度只在本地累加。最后一个 microbatch 里，一个桶的参数梯度都到齐后，`start_grad_sync` 对这块梯度缓冲做异步 reduce-scatter。默认布局下每个分片里的矩阵是完整的，所以本进程收到的是自己负责的那些矩阵的完整梯度。

第一次迭代还没有「一个桶里每个参数会出现几次梯度」的记录，反向钩子先不发 reduce-scatter。这次的 `finish_grad_sync` 里才调用 `start_grad_sync`，并发出通信、当场等待。从第二次迭代起，反向中途发出，反向结束时只等待。

优化器步骤发生在梯度已经收齐之后。`step_with_ready_grads` 看到 `overlap_param_gather` 为真，就停在 `super().step_with_ready_grads()` 的返回处。链上的另一个 `DistributedOptimizer` 同样跳过自己那几块缓冲区的同步。更新后的权重留在本进程的分片里，下一次前向的钩子才把各进程的分片 all-gather 回完整参数。

### 6.1 默认用预计算布局

第 2 节的预计算布局在封装 DDP 时落地。`use_layer_wise_param_layout` 默认打开。`wrap_model_chunks_with_ddp` 做三件事：

1. 重新打开 `ddp_config.use_distributed_optimizer`。命令行解析时曾把它关掉，这里打开，是为了让梯度走 reduce-scatter，并使用按分片对齐的参数布局。
2. 调用 `LayerWiseDistributedOptimizer.compute_full_param_layout`，算出每个参数在连续缓冲区里的起止位置。
3. 把这份布局交给 DDP。DDP 按布局分配缓冲区，不在优化器里再决定切法。

优化器创建时，Muon 的参数组交给 `LayerWiseDistributedOptimizer`。嵌入、bias、LayerNorm 另建一个 `DistributedOptimizer`，按元素切分。`LayerWiseDistributedOptimizer` 遇到不属于自己的缓冲区就跳过。

数据并行进程数等于 1 时不做切分。`num_distributed_optimizer_instances > 1` 会直接报错。矩阵是按整个数据并行组分配的，梯度的 reduce-scatter 却发生在更小的组里。本卡可能要更新一张矩阵，却没有这张矩阵的完整梯度。

加上 `--no-use-layer-wise-param-layout` 就回到旧实现，见 6.4。

### 6.2 布局怎样保证矩阵不被切开

`_compute_per_buffer_param_layout` 的参数列表按模型定义的前向顺序传入，函数内部再倒过来，按反向传播的顺序处理。`bucket_size` 是一个桶大约装多少个元素。它为 `None` 时不切开，全部参数合成一个桶。函数沿反向顺序走参数，把路过的参数放进一个临时列表，代码里叫 `chunk_params`。列表里的参数在反向中是连续的一段，此时还没有拼成一个张量。列表里的元素个数达到 `bucket_size`，或者参数已经走完，才把这个列表里的矩阵分到与数据并行进程数相同的若干个分片里，放进一个桶。桶就是这段连续缓冲区。打开 `overlap_grad_reduce` 时，这段反向一结束就可以对这个桶做 reduce-scatter，不必等整个模型的反向结束。各层结构相同，并且每层参数个数乘以层数能被数据并行进程数整除时，下面的贪心分配可以把各卡分匀。

切分片时，先按 Newton-Schulz 的估计计算量从大到小排序，再把每张矩阵放到当前累计计算量最小的那张卡上。已经分出去的计算量会保留下来，下一块继续用这个累计值，避免大矩阵挤在同一个桶里。二维矩阵的估计量是 \(m \cdot n \cdot \min(m, n)\)。如果这张权重沿第 0 维被另一组并行切开，正交化前会先把这些行拼回来，估计时就把行数乘上那一组的进程数。非二维参数没有 Newton-Schulz，估计量就是元素个数。

一张矩阵只会放进一个分片。放入之前，分片里已有元素的末尾先对齐到 64 个元素的倍数，这是 `pad_param_start`。每个分片的元素个数还有一个上限，大约是这块平均值的 1.3 倍，用来限制为了补齐而多出来的空位。如果加上这张矩阵后每张卡都会超过这个上限，就放到当前元素最少的那张卡。

一个桶里，各分片先补到同样长，再对齐到 `_shard_divisor`。这个数是 64 与「桶尾对齐长度除以数据并行进程数」的最小公倍数。这样每个分片的起点对齐，整个桶的长度也能被数据并行进程数整除。共享的嵌入单独占一个桶，只放在 0 号分片，其余分片补上同样长度的空位。跨流水线阶段对这份嵌入做 all-reduce 时，它要完整地落在一个分片里。

`_shard_params_from_layout` 用缓冲区下标反推分片号：分片号等于（参数起点 − 桶起点）除以分片长度。这里会检查参数的终点不超过该分片的终点，超过就报错。然后把优化器参数组里的 `params` 换成本进程这一片。稠密参数看普通数据并行组里的进程号，专家参数看专家数据并行组里的进程号。之后内部优化器的 `step` 只能看见本卡的矩阵。

半精度封装在这次替换之后才做。FP32 主权重和动量只为本卡的参数创建。

### 6.3 梯度怎样到本卡，更新后又怎样发出去

默认布局下，DDP 对这个缓冲区做 reduce-scatter。每个分片里的矩阵是完整的，所以本卡收到的是这些矩阵的完整梯度，不是同一张矩阵的一段。

`step_with_ready_grads` 先调用内部优化器完成本卡的更新，再把新参数发给其它卡。梯度范数和梯度里的零元素个数在这一步里对所有卡做全局求和，用的是 `all_reduce`。

参数发回有三种做法，由 DDP 的配置决定：

- 打开 `overlap_param_gather` 时，这一步不通信。all-gather 推迟到下一次前向开始之前，由 DDP 的钩子发起，从而和计算重叠。
- 如果由各个桶发起参数同步，并且已经有预计算布局，就调用 `start_param_sync`。分片事先补齐到同样长度，这是等长的 all-gather，结果直接写进参数缓冲区。只同步 Layer-wise optimizer 自己的桶，避免和另一个 `DistributedOptimizer` 对同一块缓冲区通信两次。
- 没有预计算布局时，`allgather_params` 把本卡的参数拉成一维，调用 `torch.distributed.all_gather`。各卡的长度可以不同，接收缓冲按实际长度切开。收到之后再拆回各张矩阵，拷进模型参数。

### 6.4 旧实现：按元素个数来回分配

没有 `full_param_layout` 时走 `_shard_params_ping_pong`。全部参数按元素个数从小到大排序，再按来回的顺序分给各卡。4 张卡、10 个参数时，顺序是 0、1、2、3、3、2、1、0，再重复。排好序的 p0 到 p9 会变成：卡 0 拿到 p0、p7、p8，卡 1 拿到 p1、p6、p9，卡 2 拿到 p2、p5，卡 3 拿到 p3、p4。大矩阵和小矩阵交错，各卡的元素个数比较接近。

这条实现里，DDP 不做 reduce-scatter。梯度先在组里全部相加，每张卡都有完整梯度，但只有分到该矩阵的卡更新它。Muon 矩阵和 AdamW 参数都留在这一个优化器里。更新后的参数用 6.3 里最后那种不等长 `all_gather` 发回。

### 6.5 保存检查点时怎样避免多张卡写同一份状态

每张卡只保存自己那几张矩阵的优化器状态。`sharded_state_dict` 把检查点里区分副本的编号中、表示数据并行的那一项写成 0。这样同一份状态只有一张卡负责写入。

某一张卡上的参数组可能是空的，超参数却要和别的卡一致。保存前先用 `all_gather_object` 收集各组的超参数，取第一份非空的写进检查点。空的 FP32 主权重列表会换成一个不写入文件的占位对象，并把列表改成按下标索引的字典。分布式检查点不接受这种空列表，加载时再改回列表。

### 6.6 和overlap_param_gather、overlap_grad_reduce两种重叠一起用时，一次迭代里发生什么

下面按默认布局来写：`use_layer_wise_param_layout` 打开，DDP 的 `use_distributed_optimizer` 被重新打开。梯度通信因此是 reduce-scatter，参数通信是补齐之后的等长 all-gather。`overlap_param_gather` 必须和 `overlap_grad_reduce` 一起开。这里不写 `overlap_param_gather_with_optimizer_step`，那个开关和 Layer-wise optimizer 不能同时用。也不写 `align_param_gather`：它改由流水线调度直接发出 all-gather，前向钩子不再负责发出下一个桶。

一次迭代的调用顺序是：

```text
train 的一步
├─ 前向
│   └─ 每个子模块的 forward 之前
│       DistributedDataParallel 注册的 forward pre-hook
│       └─ _finish_param_sync_for_bucket_group
│           └─ _ParamAndGradBucketGroup.finish_param_sync
│               ├─ 本桶还没发出：start_param_sync
│               │   └─ all_gather_into_tensor，异步，写入参数缓冲区
│               ├─ 等待本桶的 all-gather 结束
│               └─ next_param_gather_bucket_group.start_param_sync
│                   提前发出下一个桶，和后面的前向计算重叠
├─ 反向
│   └─ 某个参数的梯度算完
│       AccumulateGrad 上的 hook
│       └─ DistributedDataParallel._make_backward_post_hook
│           ├─ 把 param.grad 加进 param.main_grad，然后丢掉 param.grad
│           └─ 仅最后一个 microbatch：
│               _ParamAndGradBucketGroup.register_grad_ready
│               └─ 这个桶里的梯度都齐了：start_grad_sync
│                   └─ reduce_scatter，异步
│                       结果写进本卡那一段梯度缓冲
├─ 反向结束
│   finalize_model_grads
│   └─ DistributedDataParallel.finish_grad_sync
│       └─ _ParamAndGradBucketGroup.finish_grad_sync
│           ├─ 等待还没结束的 reduce-scatter
│           └─ 把 param_gather_dispatched 清掉
│               下一次前向才会重新发出参数 all-gather
└─ optimizer.step
    ChainedOptimizer._step
    ├─ LayerWiseDistributedOptimizer.step_with_ready_grads
    │   ├─ 内部优化器只更新本卡的矩阵
    │   └─ overlap_param_gather 为真：这里不发 all-gather
    └─ DistributedOptimizer.step_with_ready_grads
        ├─ 更新嵌入、bias、LayerNorm 在本卡的那一段
        └─ 同样不在这里发 all-gather
```

前向钩子是在用 DDP 封装模型时注册的。`overlap_param_gather` 为真时，`DistributedDataParallel.__init__` 调用 `enable_forward_pre_hook`，给每个子模块挂上这个钩子。钩子只看该模块自己直接持有的参数，找到参数所在的桶，先等这个桶的 all-gather 结束，再发出下一个桶。DDP 初始化时已经把桶按前向顺序连成一条链，连到 `next_param_gather_bucket_group`。模型参数是参数缓冲区上的视图，all-gather 直接写进这块缓冲区，默认布局下不用再把结果拷回每张矩阵。

反向钩子也是封装时注册的，挂在每个参数的梯度累加节点上。梯度先加进 `main_grad`。前面的 microbatch 被 `no_sync` 包住，桶上的 `is_last_microbatch` 为假，`register_grad_ready` 不计数，也不发通信，梯度只在本地累加。最后一个 microbatch 里，一个桶的参数梯度都到齐后，`start_grad_sync` 对这块梯度缓冲做异步 reduce-scatter。默认布局下每个分片里的矩阵是完整的，所以本卡收到的是自己负责的那些矩阵的完整梯度。

第一次迭代还没有「一个桶里每个参数会出现几次梯度」的记录，反向钩子先不发 reduce-scatter。这次的 `finish_grad_sync` 里才调用 `start_grad_sync`，并发出通信、当场等待。从第二次迭代起，才是上面写的：反向中途发出，反向结束时只等待。

优化器步骤发生在梯度已经收齐之后。`LayerWiseDistributedOptimizer.step_with_ready_grads` 看到 `overlap_param_gather` 为真就返回，不调用 `start_param_sync_for_bucket_group_subset`，也不调用 `allgather_params`。旁边的 `DistributedOptimizer` 同样跳过自己那几块缓冲区的同步。更新后的权重留在本卡的分片里，下一次前向的钩子才把各卡的分片 all-gather 回完整参数。


## 附录 Megatron-LM 相关 PR

## 2241：先把优化器状态和更新分到各卡

[PR 2241](https://github.com/NVIDIA/Megatron-LM/pull/2241)，合入提交 `5548cdc57`（2026-01-14）。相对「每张卡都保存全部优化器状态、都做一次 Muon」，这一版已经少做了两件事：优化器状态按整张矩阵分给数据并行组里的各卡，只有拥有者更新。

通信还是贵的。类说明写明梯度由 DDP 做 All-Reduce，每张卡都有完整梯度；`step` 结束再 `allgather_params()`。参数按元素个数排序后乒乓球式分配，不按 buffer 里的位置。`arguments.py` 直接禁止 `overlap_grad_reduce`、`overlap_param_gather` 和 `use_distributed_optimizer`。

## 3524：先让参数收集和梯度 All-Reduce 能重叠

[PR 3524](https://github.com/NVIDIA/Megatron-LM/pull/3524)（`a2381d800`，2026-03-04）只对当时的 `--optimizer dist_muon` 放开这两个开关。`--optimizer muon`（每张卡都更新）仍然禁止。

- `overlap_param_gather`：更新后的参数不再在优化器步末尾同步 `all_gather`。DDP 的前向预钩子去收集，从而和下一轮前向叠在一起。
- `overlap_grad_reduce`：梯度 All-Reduce 可以异步，和反向叠在一起。

此时 `use_distributed_optimizer` 仍被禁止，所以梯度通信还是 All-Reduce，数据量没有减半。

## 4509：梯度改走 Reduce-Scatter

[PR 4509](https://github.com/NVIDIA/Megatron-LM/pull/4509)（`c1e938b03`，2026-05-13）接上 DDP 的 buffer。`use_layer_wise_param_layout` 为真时，封装 DDP 会把 `ddp_config.use_distributed_optimizer` 设回真，并事先算出每张矩阵落在哪一段。

切分保证一张矩阵不跨过 shard 边界，各 shard 补齐到同样长度。梯度因此可以走桶级 Reduce-Scatter：每张卡只收到自己那几张完整矩阵的梯度，通信量是 All-Reduce 的一半。等长 shard 也能用现成的 `all_gather_into_tensor`，继续走 3524 的前向预钩子。关掉布局则退回 2241 的 `allgather_params()`。

`overlap_grad_reduce` 从这一版起重叠的是 Reduce-Scatter，不再是全量 All-Reduce。

## 4771、6379、5415、6683：继续减空转和重复计算

- [PR 4771](https://github.com/NVIDIA/Megatron-LM/pull/4771)（2026-05-20）：嵌入、bias、LayerNorm 改由旁边的 `DistributedOptimizer` 管，和 Muon 矩阵共用同一套 Reduce-Scatter / 参数收集。`overlap_param_gather_with_optimizer_step` 仍然不支持，因为 layer-wise 不把 model chunk 拆成「第一段 + 其余」。
- [PR 6379](https://github.com/NVIDIA/Megatron-LM/pull/6379)（2026-08-12）：装箱代价从元素个数改成 Newton-Schulz 的计算量 \(m \cdot n \cdot \min(m,n)\)。元素个数上限大约是平均值的 1.3 倍，避免为了均衡计算把 shard 垫得过长。
- [PR 5415](https://github.com/NVIDIA/Megatron-LM/pull/5415)（2026-08-11）：`bucket_size` 变成软下限。达到下限后，只要下一个参数还能塞进已有填充，就继续放进去，少传纯填充。
- [PR 6683](https://github.com/NVIDIA/Megatron-LM/pull/6683)（2026-09-23）：张量并行上的另一条路。`muon_tp_mode=layer_sharded` 时，每张二维权重指定一个 home rank 做 Newton-Schulz，动量和结果用 All-to-All 在 TP × GTP-remat 组里搬运。这减少的是每张卡重复做正交化，不是数据并行的那两个 overlap 开关。

[PR 3618](https://github.com/NVIDIA/Megatron-LM/pull/3618) 里有一句和性能有关的接线：`--optimizer muon` 加上 `--use-distributed-optimizer` 会记下 `use_layer_wise_distributed_optimizer`，再把 `use_distributed_optimizer` 清掉，避免误入按元素切分的路径。真正把 Reduce-Scatter 开回来的是 4509 在封装 DDP 时的那一次赋值。