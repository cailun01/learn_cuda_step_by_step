# Sequence Parallelism 下的 ColumnParallelLinear 与 RowParallelLinear

这篇笔记结合论文 *Reducing Activation Recomputation in Large Transformer Models*，讲解 `megatron/core/tensor_parallel/layers.py` 中：

- `ColumnParallelLinear`
- `RowParallelLinear`

在 `sequence_parallel=True` 时是如何工作的。

本文聚焦：

- sequence parallelism 的核心思想
- 它与普通 tensor parallel 的关系
- `ColumnParallelLinear` 和 `RowParallelLinear` 在 SP 场景下分别扮演什么角色

不重点展开：

- `sequence_parallel=False` 的普通 TP 路径
- expert parallel 特殊分支
- selective activation recomputation 的其他实现细节

相关文件：

- `megatron/core/tensor_parallel/layers.py`
- `megatron/core/tensor_parallel/mappings.py`
- `megatron/core/utils.py`
- `/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/Reducing Activation Recomputation in Large Transformer Models.pdf_by_PaddleOCR-VL-1.5.md`

## 1. 先看 sequence parallelism 想解决什么问题

那篇论文的核心出发点是：

- 大模型训练里 activation memory 很大
- 常见做法是 activation recomputation
- 但 full recomputation 会带来明显的额外计算开销

论文提出的 sequence parallelism 观察到：

- Transformer 中并不是所有区域都适合普通 tensor parallel
- 特别是 layernorm、dropout、residual 这些“非 TP 计算区”，虽然计算量小，但激活在 TP rank 间是复制的
- 这些区域其实在 sequence 维上是独立的

所以可以把这些区域的激活按 sequence 维切分，减少每张卡保存的 activation。

论文把这个思想说得很明确：

- 普通 tensor parallel 只把 TP 区域里的激活按 hidden 维切分
- 非 TP 区域仍然是 replicated
- sequence parallelism 则把这些非 TP 区域也按 sequence 维切开

这样 activation memory 就能进一步按 TP size 缩小。

## 2. sequence parallelism 的核心难点：TP 区域和非 TP 区域的表示不同

一旦做了 sequence parallel，就会出现一个新的问题：

- 非 TP 区域里，激活按 sequence 维切分
- 但 TP GEMM 区域内部，Megatron 的 tensor parallel 仍然主要沿 hidden 维工作

所以进入 TP 区域和离开 TP 区域时，都需要做表示转换。

论文把这两个转换器定义成：

- `g`
- `ḡ`

它们的语义是：

- `g`：forward all-gather，backward reduce-scatter
- `ḡ`：forward reduce-scatter，backward all-gather

这两个算子正是 sequence parallelism 的关键。

## 3. 普通 TP 里的 `f / f̄` 与 SP 里的 `g / ḡ`

在最初 Megatron-LM 论文中，MLP 两层的 TP 结构可以概括成：

- 第一层 column parallel
- 第二层 row parallel

其共轭通信算子是：

- `f`：forward identity，backward all-reduce
- `f̄`：forward all-reduce，backward identity

而在 sequence parallelism 论文里，又额外引入：

- `g`：forward all-gather，backward reduce-scatter
- `ḡ`：forward reduce-scatter，backward all-gather

于是 sequence parallel 场景下，`ColumnParallelLinear` 和 `RowParallelLinear` 不再只是普通 TP 层，而变成了：

- `ColumnParallelLinear`：TP 区域入口，对应 `g`
- `RowParallelLinear`：TP 区域出口，对应 `ḡ`

## 4. 先建立一个最重要的数据形态图

理解 SP 的第一步，是搞清楚激活在不同阶段如何切分。

```mermaid
flowchart LR
    seqShardIn[SequenceShardedInput]
    gatherG[gForwardAllGather]
    tpRegion[FullSequenceTensorParallelRegion]
    reduceScatterGBar[gBarForwardReduceScatter]
    seqShardOut[SequenceShardedOutput]

    seqShardIn --> gatherG
    gatherG --> tpRegion
    tpRegion --> reduceScatterGBar
    reduceScatterGBar --> seqShardOut
```

也就是说：

1. 层外部激活是 sequence-sharded
2. 进入 TP GEMM 前，先 all-gather 成 full sequence
3. TP GEMM 内部继续做 hidden-dimension tensor parallel
4. 离开 TP 区域后，再 reduce-scatter 回 sequence-sharded

这正是论文 Figure 5 / Figure 6 的主线。

## 5. `ColumnParallelLinear(sequence_parallel=True)` 的角色：`g`

## 5.1 为什么说它对应 `g`

论文里对 `g` 的定义是：

- forward：all-gather
- backward：reduce-scatter

而 `ColumnParallelLinear` 在 `sequence_parallel=True` 时，正是这么做的。

### 5.1.1 初始化阶段先关掉普通 TP 的 dgrad all-reduce

在 `ColumnParallelLinear.__init__()` 中：

- `self.sequence_parallel = config.sequence_parallel`
- `self.allreduce_dgrad = world_size > 1 and not self.sequence_parallel and not self.disable_grad_reduce`

所以一旦 `sequence_parallel=True`：

- `self.allreduce_dgrad = False`

这说明：

- 普通 TP 中那条“backward 对输入梯度做 all-reduce”的路径，在 SP 场景下被替换掉了

### 5.1.2 forward：先把 sequence shard all-gather 成 full sequence

在 `ColumnParallelLinear.forward()` 中，SP 打开时：

- 不走 `copy_to_tensor_model_parallel_region()`
- 直接把 `input_` 交给 `_forward_impl()`

真正关键的是 `LinearWithGradAccumulationAndAsyncCommunication.forward()`：

```python
if sequence_parallel:
    dim_size = list(input.size())
    dim_size[0] = dim_size[0] * tp_group.size()

    all_gather_buffer = get_global_memory_buffer().get_tensor(dim_size, input.dtype, "mpu")
    dist_all_gather_func(all_gather_buffer, input, group=tp_group)
    total_input = all_gather_buffer
else:
    total_input = input
```

这段逻辑非常直白：

- 当前 `input` 是 sequence-sharded
- 但第一层 GEMM 需要 full-sequence 输入
- 所以先沿 sequence 维 all-gather

然后再做：

- `output = torch.matmul(total_input, weight.t())`

因为这是 `ColumnParallelLinear`，输出仍然是：

- full sequence
- hidden 维分片

也就是 TP 区域内部的标准表示。

### 5.1.3 backward：把 full-sequence `grad_input` reduce-scatter 回 sequence shard

在 `LinearWithGradAccumulationAndAsyncCommunication.backward()` 中，SP 分支会走：

```python
grad_input = grad_output.matmul(weight)
...
sub_grad_input = torch.empty(...)
handle = dist_reduce_scatter_func(
    sub_grad_input, grad_input, group=tp_group, async_op=True
)
```

这意味着：

1. 先本地算出 full-sequence 的 `grad_input`
2. 再沿 sequence 维 reduce-scatter
3. 返回 sequence-sharded 的输入梯度

这正对应论文中 `g.backward` 的定义。

### 5.1.4 一句话理解 `ColumnParallelLinear(sequence_parallel=True)`

可以概括成：

> 它把 sequence-sharded 的层外输入转换成 TP 区域所需的 full-sequence 表示，并在 backward 中再把 full-sequence 输入梯度切回 sequence shard。

## 6. `RowParallelLinear(sequence_parallel=True)` 的角色：`ḡ`

## 6.1 为什么说它对应 `ḡ`

论文里 `ḡ` 的定义是：

- forward：reduce-scatter
- backward：all-gather

而 `RowParallelLinear` 在 SP 场景下正是在 TP 区域出口做这件事。

### 6.1.1 先看一个重要约束：`input_is_parallel=True`

在 `RowParallelLinear.__init__()` 中：

```python
if self.sequence_parallel and not self.input_is_parallel:
    raise RuntimeError("To enable `sequence_parallel`, `input_is_parallel` must be `True`")
```

这说明：

- SP 下的 `RowParallelLinear` 不能自己再去准备输入
- 它要求输入已经是 TP 区域内部的 hidden-sharded 形式

这与标准 MLP 结构完全一致：

- `ColumnParallelLinear` 输出本来就是 hidden-sharded
- 第二层 `RowParallelLinear` 直接消费这份局部 hidden shard

### 6.1.2 forward：本地 GEMM 后，不再 all-reduce，而是 reduce-scatter

在 `RowParallelLinear.forward()` 中，本地 GEMM 后：

- 普通 TP 路径是 `reduce_from_tensor_model_parallel_region(output_parallel)`
- SP 路径则是 `reduce_scatter_to_sequence_parallel_region(output_parallel)`

也就是：

```python
elif self.sequence_parallel:
    output_ = reduce_scatter_to_sequence_parallel_region(
        output_parallel, group=self.tp_group
    )
```

这非常重要，因为它对应了论文里的关键优化：

- 不要先 all-reduce 成完整输出，再重新切回 sequence 维
- 直接把“求和 + sequence 维切分”合并为一次 reduce-scatter

这就是 `ḡ.forward`。

### 6.1.3 backward：`reduce_scatter_to_sequence_parallel_region` 的反向会做 all-gather

`RowParallelLinear` 本体传给 `_forward_impl()` 的参数里：

- `sequence_parallel=False`

所以自定义 linear backward 自己不会走 SP 分支。  
它的 SP backward 发生在外层 mapping：

- `reduce_scatter_to_sequence_parallel_region`

这个映射的 autograd 语义正是：

- forward：reduce-scatter
- backward：all-gather

也就是论文里的 `ḡ.backward`。

所以 `RowParallelLinear(sequence_parallel=True)` 的实际效果是：

- forward 把 TP 区域内部的 full-sequence partial outputs 变成层外需要的 sequence-sharded 输出
- backward 再把 sequence-sharded 梯度还原成 TP 区域内部可消费的 full-sequence 梯度

### 6.1.4 一句话理解 `RowParallelLinear(sequence_parallel=True)`

可以概括成：

> 它把 TP 区域内部的 full-sequence 结果在 forward 末尾变成 sequence shard，并在 backward 入口把这些 sequence-sharded 梯度重新 all-gather 回来。

## 7. 把两者连起来：这就是论文 Figure 6 的 MLP

sequence parallel 下，MLP 两层可以这样理解。

### 7.1 forward

假设 layernorm 输出是 sequence-sharded 的：

- `Y_1^s, Y_2^s, ..., Y_t^s`

执行流是：

1. `ColumnParallelLinear`
   - 先 all-gather，得到 full-sequence 输入
   - 再做 `h -> 4h/t` 的 column-parallel GEMM

2. GeLU
   - 本地执行，不通信

3. `RowParallelLinear`
   - 直接吃 hidden-sharded 输入
   - 做 `4h/t -> h` 的 row-parallel GEMM
   - 最后 reduce-scatter 回 sequence shard

所以层外部看起来，这个 MLP block 的输入和输出都是：

- sequence-sharded

而 TP GEMM 区域只在内部临时使用 full-sequence 表示。

### 7.2 backward

反向时顺序正好是共轭的：

1. `RowParallelLinear` 外层的 `reduce_scatter_to_sequence_parallel_region` 先 all-gather
2. `RowParallelLinear` 自定义 backward 本地算梯度
3. `ColumnParallelLinear` backward 最后 reduce-scatter 回 sequence shard

这正是论文中：

- `g` 与 `ḡ` 互为共轭

的具体代码落地。

## 8. 为什么 sequence parallelism 能减少 activation memory

论文给出的关键结论是：

- 普通 TP 只把 TP 区域内的激活按 tensor parallel size 切开
- layernorm、dropout、residual 等非 TP 区域的激活依然在各 rank 上复制
- sequence parallelism 则把这些层外激活按 sequence 维也切开

因此：

- activation 不再在 TP rank 上冗余保存整份
- 每张卡只保存自己那段 sequence 的激活

只有在进入 TP GEMM 时，才临时 all-gather 成 full sequence。  
而一旦离开 TP 区域，又立刻 reduce-scatter 回 sequence shard。

这就把 full activation 的驻留时间缩到了最短。

## 9. 为什么论文说 SP 不会增加总通信带宽

论文有一个很关键的论断：

- 看起来 SP 把普通 TP 的 all-reduce 变成了更多的 all-gather / reduce-scatter
- 但 ring all-reduce 本来就是 reduce-scatter + all-gather 两步组成

所以从总通信带宽看：

- 普通 TP
- TP + SP

本质是同量级的。

SP 的真正收益不在“减少总通信量”，而在：

- 改变激活的存储形态
- 减少冗余 activation 占用
- 从而降低 activation recomputation 的需要

## 10. 代码里几个容易忽略但非常关键的点

### 10.1 `ColumnParallelLinear` 在 SP 下不再走普通 dgrad all-reduce

因为：

- `self.allreduce_dgrad = ... and not self.sequence_parallel`

SP 打开后，这条路径被：

- `reduce-scatter`

替代。

### 10.2 `RowParallelLinear` 的 SP 是模块外层 mapping 实现的

它不是靠 `_forward_impl(..., sequence_parallel=True)` 做转换，而是靠：

- `reduce_scatter_to_sequence_parallel_region(...)`

来完成 forward reduce-scatter / backward all-gather。

### 10.3 `prepare_input_tensors_for_wgrad_compute()` 仍然重要

SP 下的 wgrad 计算并没有消失。  
为了算权重梯度，仍然要把：

- `grad_output`
- `all_gathered_input`

整理成 contiguous 的二维张量，便于 GEMM 执行。

这也是论文中提到的一个细节：

- full tensor 不必长期保存
- backward 需要时可以额外 all-gather，再与计算重叠

### 10.4 LayerNorm 前的 sequence shard 不是在 LayerNorm 门口才切的

这是一个非常容易误解的点。

在 SP 场景里，LayerNorm 之前看到的 sequence-sharded 激活，通常不是在 LayerNorm 调用前“临时现切”的，而是更早就在数据流里形成了。

第一次形成 sequence shard 的典型位置是 embedding 输出后：

- `LanguageModelEmbedding.forward()` 在 `config.sequence_parallel=True` 时，会调用
- `scatter_to_sequence_parallel_region(...)`

这样进入第一个 Transformer layer 的 `hidden_states` 就已经是按 sequence 维切分的。

之后在每个 Transformer layer 内部，TP 子层出口还会再次把表示切回 sequence shard。  
最典型的是：

- `RowParallelLinear(sequence_parallel=True)` 在 forward 末尾调用
- `reduce_scatter_to_sequence_parallel_region(...)`

这会把 TP 区域里的 full-sequence 输出重新变成 sequence-sharded 激活，供后续：

- dropout
- residual
- 下一个 LayerNorm

继续使用。

因此，更准确的说法是：

> LayerNorm 前的 sequence shard 不是在 LayerNorm 门口现切的，而是在更早的 block 边界就形成了：第一次来自 embedding 的 `scatter_to_sequence_parallel_region`，之后来自 TP 子层出口的 `reduce_scatter_to_sequence_parallel_region`。

这也解释了为什么 `FusedLayerNorm` 自己并不负责切激活：

- 它只是消费已经切好的 sequence-sharded 输入
- 并给自己的参数打上 `sequence_parallel` 标记
- 真正的激活切分发生在 embedding 或 TP 子层边界，而不是 LayerNorm 内部

## 11. 最后用一句最短的话总结

如果只记一句话，可以记成：

> `ColumnParallelLinear(sequence_parallel=True)` 是 sequence shard 进入 TP 区域的入口，做的是 `g`；`RowParallelLinear(sequence_parallel=True)` 是 TP 区域离开 sequence shard 的出口，做的是 `ḡ`。

展开写就是：

- `ColumnParallelLinear`
  - forward：all-gather
  - backward：reduce-scatter

- `RowParallelLinear`
  - forward：reduce-scatter
  - backward：all-gather

而这正是 sequence parallelism 论文中 Figure 5 / Figure 6 的核心思想在 Megatron 源码中的直接落地。

## 12. 如果继续深挖，下一步看什么

如果你后面想把这部分彻底吃透，建议继续看两个方向：

1. `mappings.py` 中：
   - `gather_from_sequence_parallel_region`
   - `reduce_scatter_to_sequence_parallel_region`
   理解它们的 autograd 共轭关系。

2. `LinearWithGradAccumulationAndAsyncCommunication.backward()`
   进一步理解：
   - SP 下为什么 forward 要 all-gather input
   - backward 又为什么要 reduce-scatter `grad_input`
   - 以及这和 `main_grad`、wgrad GEMM、activation memory 的关系。
