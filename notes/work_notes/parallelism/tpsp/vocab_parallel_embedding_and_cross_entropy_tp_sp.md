# VocabParallelEmbedding 讲解：TP 与 SP 场景

这篇笔记专门讲解 `megatron/core/tensor_parallel/layers.py` 里的 `VocabParallelEmbedding`，并结合 `megatron/core/models/common/embeddings/language_model_embedding.py` 说明它在：

- tensor parallel（TP）
- sequence parallel（SP）

场景下分别如何工作。

相关源码：

- `megatron/core/tensor_parallel/layers.py`
- `megatron/core/models/common/embeddings/language_model_embedding.py`

参考论文：

- `/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/Megatron-LM- Training Multi-Billion Parameter Language Models Using Model Parallelism.pdf_by_PaddleOCR-VL-1.5.md`

## 1. 先看论文里 embedding 并行的出发点

Megatron-LM 论文在讲完 attention 和 MLP 的 tensor parallel 之后，专门讨论了 embedding 层。

核心动机很简单：

- 语言模型的 embedding 矩阵大小是 `vocab_size x hidden_size`
- `vocab_size` 往往非常大，常见是几万甚至更高
- 这块参数不仅占显存，也影响输出层 logits 计算

因此论文选择把输入 embedding 表沿 **vocabulary dimension** 切开。  
也就是：

$$
E = [E_1, E_2, \dots, E_p]
$$

每个 TP rank 只持有词表的一段。

论文还特别指出：

- 由于每张卡只持有 embedding 表的一部分
- 输入 embedding lookup 之后需要一个 `g` 算子
- 也就是一次跨 TP group 的汇总

这一点在源码中的 `VocabParallelEmbedding.forward()` 里有非常直接的体现。

## 2. `VocabParallelEmbedding` 的本质是什么

可以先用一句话概括：

> `VocabParallelEmbedding` 是“按词表维切分权重”的 embedding 层。每个 TP rank 只保存一段词表，对输入 token 做局部 lookup，然后把各 rank 的局部结果汇总成完整 embedding。

和普通 `nn.Embedding` 相比，它最大的差别不是查表算法，而是：

- 权重不完整
- 每张卡只覆盖一个 vocab 区间
- 本地查表后必须借助 collective 把完整输出还原出来

## 3. 初始化阶段：先把词表切成多个区间

初始化时，`VocabParallelEmbedding` 会根据当前 TP group 的 rank 和 size，计算：

- `self.vocab_start_index`
- `self.vocab_end_index`
- `self.num_embeddings_per_partition`

这意味着对每个 TP rank 而言：

- 它只负责词表中的一段连续范围

例如如果：

- 总词表大小是 `50000`
- TP size 是 `4`

那么每张卡可能各自负责：

- rank0: `[0, 12500)`
- rank1: `[12500, 25000)`
- rank2: `[25000, 37500)`
- rank3: `[37500, 50000)`

于是：

- 每张卡只分配 `num_embeddings_per_partition x hidden_size` 大小的权重
- 而不是完整 `vocab_size x hidden_size`

这就是 TP 下 embedding 参数切分的来源。

## 4. 前向主线：本地只查自己那段词表

`VocabParallelEmbedding.forward()` 的关键思路是：

1. 判断输入 token 是否属于本 rank 的 vocab 区间
2. 只对属于本 rank 的 token 做有效查表
3. 不属于本 rank 的 token 用零向量占位
4. 最后跨 TP rank 汇总

这套逻辑看起来有点绕，但其实很巧妙。

### 4.1 先构造 mask

当 TP size > 1 时，代码先做：

- `input_mask = (input_ < vocab_start_index) | (input_ >= vocab_end_index)`

这表示：

- 如果某个 token id 不在本 rank 管的词表范围里，就标成 `True`

也就是说，每张卡都先回答一个问题：

> 这个 token 是不是我负责的？

### 4.2 再把全局 token id 映射成本地索引

接着代码做：

- `masked_input = input_.clone() - self.vocab_start_index`
- `masked_input[input_mask] = 0`

这里有两个作用：

1. 对属于本 rank 的 token，把全局 id 映射到本地词表偏移
2. 对不属于本 rank 的 token，统一改成 0，避免越界

例如 rank1 负责 `[12500, 25000)`，如果输入里某个 token 是 `13005`，那么本地索引就是：

- `13005 - 12500 = 505`

如果输入 token 不在这个区间，那它会被改成 0，但后面又会被 mask 掉，所以这个 0 只是一个安全占位。

### 4.3 本地执行 embedding lookup

然后代码调用：

- `self.weight[masked_input]`
或
- `F.embedding(masked_input, self.weight)`

这一步是普通 embedding lookup，但只在本地词表分片上进行。

因此每张卡得到的 `output_parallel` 可以这样理解：

- 对属于本 rank 的 token，位置上是正确 embedding
- 对不属于本 rank 的 token，位置上暂时是“无意义值”

### 4.4 把不属于本 rank 的输出清零

接着代码做：

- `output_parallel[input_mask, :] = 0.0`

于是每张卡的结果变成：

- 只有自己负责的 token 位置是有效 embedding
- 其他位置全是零向量

这一步非常关键，因为它让后面的跨卡汇总变得简单：

- 同一个 token 只会在一个 rank 上有非零 embedding
- 其他 rank 对同一位置都是 0

于是，只要把所有 rank 的结果加起来，就等于完整输出。

## 5. TP 场景：最后用一次 all-reduce 汇总完整 embedding

在普通 TP 场景下，`reduce_scatter_embeddings=False`，代码会走：

- `output = reduce_from_tensor_model_parallel_region(output_parallel, group=self.tp_group)`

这个 mapping 的 forward 语义是：

- all-reduce

因为每个 rank 对每个 token 位置的结果满足：

- 正确 rank 给出真实 embedding
- 其他 rank 给出零向量

所以 all-reduce 之后，每个 rank 都会得到完整 embedding。

这就正对应论文里说的：

- 输入 embedding 被按 vocab 切分后，需要一个 `g` 算子

在这里：

- 本地查表是分布式的
- 结果汇总用的是一次 all-reduce

## 6. 为什么这里用 all-reduce，而不是 all-gather

这个问题很值得专门说一下。

直觉上你可能会想：

- 每张卡有一部分 embedding 表
- 那是不是应该把各卡查到的 embedding gather 起来？

但这里并不是把 hidden 维分片，而是把 **词表维** 分片。  
对每个具体 token 来说，它只属于一个 rank 的 vocab 范围，所以：

- 每张卡输出张量的形状其实已经一样了
- 只是有些位置有效，有些位置是 0

于是最自然的汇总方式就是：

- 按元素求和

这也是为什么这里用的是 all-reduce，而不是 all-gather。

## 7. 从论文角度看，这和 MLP / attention 的 TP 不一样

虽然 embedding 也叫 model parallel，但它和 MLP / attention 的张量并行方式有本质区别。

### MLP / attention 的 TP

- 主要沿 hidden / head 维切
- 每个 rank 输出的是部分特征
- 后面靠 all-reduce / all-gather / reduce-scatter 把特征维重新组织起来

### VocabParallelEmbedding 的 TP

- 沿 vocabulary 维切
- 每个 rank 只负责一部分 token id 的查表
- 输出张量形状已经完整，只是内容是“稀疏有效 + 其余为零”
- 所以后面只需要 all-reduce 把非零结果合起来

也就是说：

> `VocabParallelEmbedding` 的并行不是“输出特征分片”，而是“词表索引空间分片”。

## 8. `LanguageModelEmbedding` 在外层又做了什么

单看 `VocabParallelEmbedding`，你看到的是：

- 输入 token id
- 输出完整 embedding

但真正送进 Transformer block 的 embedding，不只是词嵌入，还可能加上：

- position embedding
- tokentype embedding
- dropout

这些逻辑都在 `LanguageModelEmbedding` 里包了一层。

### 8.1 它先调用 `self.word_embeddings(input_ids)`

也就是先走 `VocabParallelEmbedding`，得到词嵌入。

### 8.2 然后可能再加 position embedding / tokentype embedding

注意一个关键现实：

- position embedding 和 tokentype embedding 默认不是 vocab-parallel 的

因此很多时候，`VocabParallelEmbedding` 输出后，外层还需要先把这些额外 embedding 加上，再考虑是否切到 sequence parallel 形式。

这正是为什么 SP 场景里有两条不同路径。

## 9. SP 场景下，`VocabParallelEmbedding` 有两种行为

这是这篇笔记最需要看清楚的地方。

不要把 “SP 开了” 简化成 “`VocabParallelEmbedding` 一定直接输出 sequence shard”。  
真实情况更细。

### 路径 A：默认路径，先完整输出，再由 `LanguageModelEmbedding` 去 scatter

这是更常见、也更通用的路径。

在 `LanguageModelEmbedding.__init__()` 里，`reduce_scatter_embeddings` 只有在下面条件都满足时才为真：

- 没有 position embedding
- 没有 tokentype embedding
- `config.sequence_parallel=True`
- `scatter_to_sequence_parallel=True`

如果这些条件不同时满足，那么：

- `reduce_scatter_embeddings=False`

于是 `VocabParallelEmbedding.forward()` 还是走普通 TP 路径：

- 本地查表
- mask 非本地 token
- all-reduce 得到完整 embedding

然后在 `LanguageModelEmbedding.forward()` 里：

- 可能加 position embedding
- 可能加 tokentype embedding
- 再做 transpose 成 `[s, b, h]`
- 如果 `config.sequence_parallel=True`，调用
  - `scatter_to_sequence_parallel_region(...)`

因此这条路径可以概括成：

> 先在 `VocabParallelEmbedding` 内完成 vocab-parallel 的 all-reduce，还原完整词嵌入；再在 `LanguageModelEmbedding` 外层把最终 embedding 按 sequence 维切开。

这也是为什么前面我们说：

- LayerNorm 前的 sequence shard，第一次通常来自 embedding 输出后的 `scatter_to_sequence_parallel_region`

### 路径 B：特殊快路径，`VocabParallelEmbedding` 直接 reduce-scatter 成 sequence shard

如果满足：

- 没有 position embedding
- 没有 tokentype embedding
- 开启 sequence parallel
- 允许 scatter embedding

那么 `LanguageModelEmbedding` 会设置：

- `self.reduce_scatter_embeddings = True`

并把这个 flag 传给：

- `VocabParallelEmbedding(reduce_scatter_embeddings=True, ...)`

这时 `VocabParallelEmbedding.forward()` 里会走：

```python
output_parallel = output_parallel.transpose(0, 1).contiguous()
output = reduce_scatter_to_sequence_parallel_region(output_parallel, group=self.tp_group)
```

这条路径的含义是：

1. 本地查表、mask、清零
2. 输出从 `[b, s, h]` 转成 `[s, b, h]`
3. 不再做普通 all-reduce
4. 直接做 `reduce_scatter_to_sequence_parallel_region(...)`

这就把两件事合成了一步：

- 跨 TP rank 求和，恢复正确 embedding
- 按 sequence 维切成 sequence shard

所以这是一条更“SP 原生”的 embedding 输出路径。

## 10. 为什么会需要这条 `reduce_scatter_embeddings` 快路径

原因很简单：

如果：

- 没有 position embedding
- 没有 tokentype embedding

那么词嵌入本身就是最终 embedding，不需要外层再叠加别的东西。  
这时完全没必要：

1. 先 all-reduce 得到完整 embedding
2. 再 scatter 成 sequence shard

因为这两步可以合成一次：

- reduce-scatter

所以 `reduce_scatter_embeddings=True` 本质上是一个优化：

> 当词嵌入本身已经是最终 embedding 时，直接把 TP 汇总和 SP 切分合成一步。

## 11. TP 场景与 SP 场景的对照总结

把 `VocabParallelEmbedding` 在两种场景下的行为并排看，会更清楚。

### 11.1 纯 TP 场景

- 每张卡持有一段 vocab 分片
- 本地只查自己那段词表
- 对不属于自己的 token 位置输出零向量
- 最后 all-reduce，得到完整 embedding
- 每个 TP rank 都拿到同样的完整输出

### 11.2 TP + SP 默认路径

- `VocabParallelEmbedding` 先按纯 TP 路径 all-reduce，得到完整词嵌入
- 外层 `LanguageModelEmbedding` 再加位置编码/类型编码
- 最后在 embedding 输出处做 `scatter_to_sequence_parallel_region`
- 送入 Transformer block 的输入变成 sequence-sharded

### 11.3 TP + SP 快路径

- `VocabParallelEmbedding` 内部直接做 `reduce_scatter_to_sequence_parallel_region`
- 同时完成：
  - embedding 汇总
  - sequence 维切分
- 外层不再需要额外 scatter

## 12. 和论文的关系应该怎么理解

Megatron-LM 原始论文里关于 input embedding 的描述，强调的是：

- 按 vocab 维切 embedding 表
- 查表后需要一个汇总操作

在今天的源码里，这个基本思想没有变，变的是：

- 又叠加了 sequence parallelism
- 于是汇总后的表示不一定还停留在“完整 embedding”
- 还可能顺势变成 sequence shard

所以可以这样理解源码和论文的关系：

- 论文提供了 `VocabParallelEmbedding` 的基本 TP 原理
- 现代 Megatron 源码在此基础上，又根据 SP 场景增加了
  - embedding 输出后 scatter
  - 或 embedding 内部直接 reduce-scatter

也就是说：

> 论文中的 input embedding 并行是今天 `VocabParallelEmbedding` 的基础骨架，而 SP 相关逻辑是在这个骨架上继续演化出来的。

## 13. 几个源码里很容易忽略的细节

### 13.1 `input_.clone()` 不只是多余操作

这里先做：

- `masked_input = input_.clone() - self.vocab_start_index`

是因为后面需要把不属于本 rank 的 token 位置改成 0。  
如果直接改 `input_`，就会污染原输入。

### 13.2 `output_parallel[input_mask, :] = 0.0` 是 all-reduce 正确性的关键

如果不把这些位置清零，那么最后 all-reduce 后每个位置都会混进错误 rank 的垃圾值。

### 13.3 `reduce_scatter_embeddings` 只在非常特定条件下才开启

这说明源码作者很清楚：

- 只有当词嵌入已经是最终 embedding 时，才能安全地把“汇总 + sequence 切分”合并
- 一旦后面还要加位置嵌入或 tokentype 嵌入，就必须先保留完整 embedding，再由外层处理

### 13.4 `scatter_to_sequence_parallel_region` 返回的是 view

`LanguageModelEmbedding` 里专门提到：

- 这个 scatter 返回 view
- 可能影响垃圾回收
- 所以有一个可选 clone

这说明 embedding 输出处的 SP 切分，不只是数学语义问题，也和内存生命周期有关。

## 14. 一句话总结

如果只记一句话，可以记成：

> `VocabParallelEmbedding` 做的是“按词表维切分参数、按元素求和汇总输出”的 embedding tensor parallel；在 SP 场景下，它要么先按 TP 语义恢复完整词嵌入、再由 `LanguageModelEmbedding` 切成 sequence shard，要么在满足条件时直接用一次 reduce-scatter 同时完成汇总和 sequence 切分。

再压缩一点就是：

- TP：切 vocab，all-reduce 汇总 embedding
- TP + SP 默认：先 all-reduce，再 scatter to sequence parallel
- TP + SP 快路径：直接 reduce-scatter 成 sequence shard

## 15. 如果继续深挖，下一步看什么

如果你后面还想继续深入，最自然的两个方向是：

1. 继续看 `LanguageModelEmbedding.forward()`，理解：
   - position embedding
   - tokentype embedding
   - dropout
   - sequence scatter
   是如何围绕 `VocabParallelEmbedding` 组织起来的。

2. 再和 `sequence_parallel_column_row_linear.md` 对照起来看：
   - embedding 输出后的 sequence shard
   - 如何进入第一个 LayerNorm
   - 又如何通过 `ColumnParallelLinear` / `RowParallelLinear` 在 TP 区域和 sequence-parallel 区域之间来回转换。

## 16. `VocabParallelCrossEntropy`：词表并行输出层如何适配 TP

如果说 `VocabParallelEmbedding` 解决的是：

- 输入端如何把大词表 embedding 表按 vocab 维切开

那么 `VocabParallelCrossEntropy` 解决的就是输出端的对偶问题：

- logits 已经按 vocab 维切在各个 TP rank 上
- 如何在不先 all-gather 成完整 `[s, b, vocab]` 的前提下，直接计算 cross entropy

这正对应 Megatron-LM 原始论文里讲 output embedding / output logits 那段思想。

论文指出：

- 输出层 logits 的形状是 `b x s x v`
- 如果先把 `[Y_1, Y_2, ..., Y_p]` all-gather 成完整 logits 再送进 cross entropy
- 通信量会非常大

因此更高效的做法是：

- 保持 logits 在 vocab 维分片
- 直接在分片上完成 loss 计算

`VocabParallelCrossEntropy` 就是在实现这件事。

## 17. 它和 `VocabParallelEmbedding` 是输入/输出两端的对偶

从概念上看，这两个组件非常对称。

### 17.1 `VocabParallelEmbedding`

- 参数按 vocab 维切分
- 输入是 token id
- 每个 rank 只负责一段词表
- 本地 lookup 后，用 all-reduce 或 reduce-scatter 汇总 embedding

### 17.2 `VocabParallelCrossEntropy`

- logits 按 vocab 维切分
- 输入是每个 rank 的局部 logits 分片
- 每个 rank 只负责 vocab 的一个区间
- 本地算局部 softmax 贡献和目标项，再通过少量 all-reduce 合成全局 loss

所以可以把它记成：

> `VocabParallelEmbedding` 处理“从词表空间读向量”，`VocabParallelCrossEntropy` 处理“把 hidden 投影回词表空间后计算 loss”。

## 18. `VocabParallelCrossEntropy` 的输入到底是什么

它的接口是：

- `vocab_parallel_logits`
- `target`
- `label_smoothing`

其中：

- `vocab_parallel_logits.shape = [sequence_length, batch_size, vocab_size / tp_size]`
- `target.shape = [sequence_length, batch_size]`

这意味着：

- logits 的最后一维不是完整词表，而只是本 rank 负责的那一段 vocab
- target 仍然是全局 token id

所以 `VocabParallelCrossEntropy` 的本质任务是：

1. 在每个 rank 上处理自己那一段局部 logits
2. 利用全局 target 找出真正目标 token 属于哪个 rank 的 vocab 区间
3. 通过少量 all-reduce 拼出正确的全局 loss

## 19. TP 场景：它是怎么在 vocab 分片上算 cross entropy 的

整个 forward 可以分成四步理解。

### 19.1 先做数值稳定化：全局 `logits_max`

代码先在本地做：

- `logits_max = torch.max(vocab_parallel_logits, dim=-1)[0]`

这只是本 rank 上局部 vocab 分片的最大值。  
但 softmax 需要全局 vocab 上的最大值来做稳定化，所以紧接着会：

- `all_reduce(MAX)` across TP group

得到全局 `logits_max`。

然后对局部 logits 原地做：

- `vocab_parallel_logits -= logits_max.unsqueeze(dim=-1)`

这一步和普通 softmax 的数值稳定处理一致，只不过这里的“max”是跨 vocab 分片全局求出来的。

### 19.2 找出目标 token 在不在本 rank 的 vocab 分片里

和 `VocabParallelEmbedding` 非常像，代码会根据：

- `vocab_start_index`
- `vocab_end_index`

构造：

- `target_mask`
- `masked_target`

语义也几乎一样：

- 如果 target token 不在本 rank 的 vocab 区间，就 mask 掉
- 如果在本 rank 区间里，就把全局 id 转成本地 vocab 偏移

所以这里也能看出 embedding 和 cross entropy 的对偶关系：

- 输入 embedding 时，问“这个 token 该不该由我查”
- 输出 cross entropy 时，问“这个 target 该不该由我负责取 logit”

### 19.3 本地取出“目标类别 logit”，再全局求和

接下来代码会在本地 logits 分片里取：

- `predicted_logits`

但只有真正包含目标词的那个 rank 才会取到真实值，其他 rank 上这个位置会被置成 0。

于是后面直接做：

- `all_reduce(SUM)` on `predicted_logits`

就能得到完整的目标类别 logit。

这和 `VocabParallelEmbedding` 的模式几乎完全一致：

- 正确 rank 上有真实值
- 其他 rank 上是 0
- 一次求和就能得到全局结果

### 19.4 本地算 `exp(logits)` 和局部求和，再全局求和

代码会继续做：

- `exp_logits = exp(vocab_parallel_logits)`
- `sum_exp_logits = exp_logits.sum(dim=-1)`

但这仍然只是本 rank 这段 vocab 的局部和。  
因此还需要：

- `all_reduce(SUM)` on `sum_exp_logits`

这样每个 rank 都拿到完整 softmax 分母：

$$
\sum_{v \in \text{global vocab}} e^{z_v}
$$

有了：

- 全局目标类别 logit
- 全局 softmax 分母

就能在每个 rank 本地算出相同的 loss：

$$
\text{loss} = \log\left(\sum e^{z_v}\right) - z_{target}
$$

这就是 `calculate_cross_entropy_loss()` 做的事。

## 20. 为什么它不需要先 all-gather 完整 logits

这是这个实现最重要的价值。

如果不做 vocab-parallel cross entropy，一个很直接但很笨的做法是：

1. 先把各 rank 的 logits 分片 all-gather 成完整 `[s, b, vocab]`
2. 再调用普通 cross entropy

问题在于：

- vocab 非常大
- logits 张量很大
- all-gather 代价高

而 `VocabParallelCrossEntropy` 只通信了几个“小得多”的张量：

1. `logits_max`
2. `predicted_logits`
3. `sum_exp_logits`

它们的形状都是：

- `[sequence_length, batch_size]`

而不是：

- `[sequence_length, batch_size, vocab_size]`

这正是论文说的那个关键优化方向：  
尽量不要 materialize 完整 logits。

## 21. backward：为什么它也天然适配 TP

反向部分更简洁一些。

在 forward 结束时，代码已经保存了：

- `softmax`（实际上是归一化后的局部 softmax 分片）
- `target_mask`
- `masked_target_1d`

接下来 backward 的核心就是：

- 对 softmax 减去 one-hot 目标项
- 再乘上上游 `grad_output`

因为 softmax 本身就是局部 vocab 分片上的 softmax 概率，所以：

- 每个 rank 只需要更新自己那一段 vocab 分片对应的梯度

对于真正目标类别所在的那个 rank：

- `grad_2d[arange_1d, masked_target_1d] -= 1`

对于不包含目标类别的 rank：

- `softmax_update = 0`

所以它不需要再做额外的跨 rank 同步来生成 logits 梯度。  
最终返回的 `grad_input` 仍然是：

- `[s, b, vocab_size / tp_size]`

也就是和输入 logits 分片同形状的局部梯度。

这也是为什么它和 TP 输出层天然配套。

## 22. label smoothing 在 vocab-parallel 上怎么处理

这份实现还支持 `label_smoothing`。

关键点在于：

- forward 中它先得到标准 cross entropy loss
- 再基于归一化概率 `exp_logits` 计算 `log_probs.mean(dim=-1)`
- 用论文 / NeMo 常见的 smoothing 公式修正 loss

反向中则会：

- 对目标类别减 `(1 - smoothing)`
- 再对所有类别减去 `smoothing / vocab_size`

这说明：

- 虽然 logits 是分片的
- 但 smoothing 语义仍然按“全局 vocab”定义

实现时依赖的是：

- 每个 rank 持有自己的局部 softmax 分片
- `vocab_size` 是全局词表大小

因此整体数学语义和非 TP 版本是一致的。

## 23. SP 场景：`VocabParallelCrossEntropy` 自己并不直接做 sequence scatter/gather

这是最容易误解的一点。

`VocabParallelCrossEntropy` 的源码里没有：

- `scatter_to_sequence_parallel_region`
- `gather_from_sequence_parallel_region`
- `reduce_scatter_to_sequence_parallel_region`

它关心的只是：

- logits 是否按 vocab 维切分

也就是说，它本身是 **TP-aware** 的，但不是直接 **SP-transformer-aware** 的。

那它怎么适配 SP 呢？

答案是：

- SP 的 sequence 维表示转换，通常在进入输出层之前就已经处理好了
- 一旦传到 `VocabParallelCrossEntropy`，它看到的张量形状仍然是 `[s, b, vocab/p]`

所以从 `VocabParallelCrossEntropy` 视角看：

- 不管上游是不是 SP
- 只要给它的是 sequence 维上排列好的 logits 分片，它就能直接工作

## 24. SP 场景下，输出层前通常会先 gather sequence

虽然 `VocabParallelCrossEntropy` 自己不做 SP 转换，但在完整模型里，SP 会影响 output layer 的输入准备方式。

在 `gpt_model.py` 里可以看到：

- 某些输出层场景下，如果 `self.output_layer.sequence_parallel` 为真
- 会先调用 `gather_from_sequence_parallel_region(hidden_states, ...)`

这说明一个重要事实：

- output layer 往往需要 full-sequence 视图来生成 logits
- 然后 logits 仍然保持 vocab-parallel 分片
- 最后交给 `vocab_parallel_cross_entropy(...)`

所以更准确地说：

> SP 对 cross entropy 的适配，不是通过修改 `VocabParallelCrossEntropy` 本体实现的，而是通过在输出层前后把 hidden/logits 组织成它期望的张量形状来实现的。

## 25. 从系统角度看：它如何同时适配 TP 和 SP

可以把它分成两层理解。

### 25.1 TP 适配：由 `VocabParallelCrossEntropy` 自己负责

它自己显式处理了：

- vocab 分片的最大值规约
- 目标类别所在 rank 的定位
- softmax 分母全局求和
- 局部 logits 梯度构造

所以它是一个真正意义上的 TP-aware loss。

### 25.2 SP 适配：由外层张量布局保证

它并不自己做 sequence 维通信，而是假定上游已经把：

- hidden states
- output logits

整理成当前 loss 所需的 sequence 形状。

所以它对 SP 的适配方式更像是：

- “兼容 SP 上游输出的张量布局”
- 而不是“自己内部显式实现 SP 转换”

## 26. `VocabParallelEmbedding` 和 `VocabParallelCrossEntropy` 合起来看

把输入端和输出端连起来看，会更容易抓住整体图像。

### 输入端：`VocabParallelEmbedding`

- 参数按 vocab 维切分
- 本地查表
- 用 all-reduce 或 reduce-scatter 汇总 embedding

### 输出端：`VocabParallelCrossEntropy`

- logits 按 vocab 维切分
- 不 all-gather 完整 logits
- 只通过若干 `[s, b]` 级别的 all-reduce 完成 loss 计算

这两端形成了一个很漂亮的对偶：

- 输入端避免保存完整 embedding 表
- 输出端避免 materialize 完整 logits 张量

这正是论文在 embedding / output projection 那部分想表达的系统设计思想。

## 27. 这篇文档改名后应该怎么理解

原来这篇文档只聚焦 `VocabParallelEmbedding`。  
补上 `VocabParallelCrossEntropy` 之后，它的主题其实已经变成：

- 词表维张量并行在输入端和输出端的完整路径

因此更合适的名字应该体现：

- embedding
- output logits / cross entropy
- TP + SP

## 28. 一句话总结

可以把 `VocabParallelCrossEntropy` 概括成：

> 它是在 vocab 维分片的 logits 上直接计算 cross entropy，通过少量 `[s, b]` 级别的 all-reduce 拼出全局 softmax 所需的信息，从而避免先 all-gather 完整 logits；在 SP 场景下，它本身不负责 sequence 维转换，而是消费外层已经整理好的 logits 分片。

再和前半篇合起来压缩成一句更完整的话：

> `VocabParallelEmbedding` 和 `VocabParallelCrossEntropy` 分别是词表维并行在输入端和输出端的两半：前者避免完整 embedding 查表，后者避免完整 logits materialization；SP 只是在它们前后进一步改变 sequence 维的存储形态。
