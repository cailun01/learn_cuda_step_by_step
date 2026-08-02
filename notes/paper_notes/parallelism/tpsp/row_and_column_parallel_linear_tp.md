# Megatron-LM 中 RowParallelLinear 与 ColumnParallelLinear 讲解

这篇笔记结合论文 *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*，解释 `megatron/core/tensor_parallel/layers.py` 里的 `ColumnParallelLinear` 和 `RowParallelLinear` 是怎么工作的。

本文只讨论：

- `sequence_parallel = False`
- 常规 tensor parallel 语义
- 重点放在 `ColumnParallelLinear` / `RowParallelLinear` 本身及其与论文的对应关系

不重点展开：

- sequence parallel
- expert parallel 的特殊通信
- Transformer Engine 特殊路径

相关文件：

- `megatron/core/tensor_parallel/layers.py`
- `megatron/core/tensor_parallel/mappings.py`
- `/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/Megatron-LM- Training Multi-Billion Parameter Language Models Using Model Parallelism.pdf_by_PaddleOCR-VL-1.5.md`

## 1. 先看论文的核心思想

这篇论文最经典的贡献之一，就是把 Transformer 里的一个两层 MLP block 拆成：

1. 第一层线性层做 **column parallel**
2. 第二层线性层做 **row parallel**

论文里的关键观察是：

### 1.1 第一层 GEMM 如果按行切，会在 GeLU 前产生同步点

论文先讨论了第一层：

$$
Y = \text{GeLU}(X A)
$$

如果把 `A` 按行切，同时把 `X` 按列切，那么会变成：

$$
Y = \text{GeLU}(X_1 A_1 + X_2 A_2)
$$

问题在于 GeLU 是非线性的，所以：

$$
\text{GeLU}(X_1 A_1 + X_2 A_2) \neq \text{GeLU}(X_1 A_1) + \text{GeLU}(X_2 A_2)
$$

这意味着在 GeLU 之前就得把各卡部分和起来，也就是要一个额外同步点。

### 1.2 第一层 GEMM 按列切，就可以把 GeLU 留在本地

论文因此选择把第一层权重矩阵按列切：

$$
A = [A_1, A_2, \dots, A_p]
$$

这样每张卡做的是：

$$
Y_i = \text{GeLU}(X A_i)
$$

这一步完全本地完成，不需要在 GeLU 前同步。

### 1.3 第二层 GEMM 再按行切，和第一层无缝对接

第一层 GeLU 的输出本来就是按 hidden 维分片的，于是第二层可以自然地按行切权重，让每张卡只消费自己那份输入分片。这样第二层本地算出一个部分输出，最后再做一次规约。

于是 MLP 两层的整体通信模式变成：

- 第一层前向：不用同步
- 第二层前向结束：做一次 all-reduce
- 第二层反向：本地算 wgrad
- 第一层反向回传到输入时：做一次 all-reduce

论文把这个抽象成一对共轭算子：

- `f`：forward 恒等，backward all-reduce
- `g`：forward all-reduce，backward 恒等

这正是 Megatron 源码里 `ColumnParallelLinear` 和 `RowParallelLinear` 的理论基础。

## 2. 用一句话记住两个类

先给最简版定义：

- `ColumnParallelLinear`：把输出维切开，每张卡算一部分输出
- `RowParallelLinear`：把输入维切开，每张卡吃一部分输入，最后把部分结果加起来

把矩阵记成 PyTorch `linear` 常用形式：

$$
Y = X A^T + b
$$

那么：

- `ColumnParallelLinear` 里，`A` 的“行数”被切开，对应输出维被切开
- `RowParallelLinear` 里，`A` 的“列数”被切开，对应输入维被切开

这和源码注释是一致的。

## 3. 先理解两个通信原语：论文的 `f/g` 在代码里怎么落地

在 `mappings.py` 里，有两个非常关键的 autograd function。

### 3.1 `copy_to_tensor_model_parallel_region()` 对应论文里的 `f`

它的语义是：

- forward：identity
- backward：all-reduce

这正是论文中的 `f` 算子。

也就是说，如果某个张量在前向只是“原样进入 model-parallel 区域”，那它在反向离开这个区域时，就要把多个 rank 上的梯度加起来。

### 3.2 `reduce_from_tensor_model_parallel_region()` 对应论文里的 `g`

它的语义是：

- forward：all-reduce
- backward：identity

这正是论文中的 `g` 算子。

也就是说，如果某个张量在前向离开 model-parallel 区域时被汇总了，那它在反向回来时不需要再做额外同步。

所以从更高一层看：

- `ColumnParallelLinear` 更接近论文里的 `f`
- `RowParallelLinear` 更接近论文里的 `g`

不过 Megatron 的实际实现没有只靠这两个小算子，而是把一部分通信逻辑直接写进了自定义 autograd linear 里。

## 4. 真正执行线性层的是两个自定义 autograd Function

`ColumnParallelLinear` 和 `RowParallelLinear` 自己并不直接写 GEMM 和 backward 细节。真正干活的是：

- `LinearWithFrozenWeight`
- `LinearWithGradAccumulationAndAsyncCommunication`

普通可训练场景下，走的是：

- `linear_with_grad_accumulation_and_async_allreduce(...)`
- 它最终调用 `LinearWithGradAccumulationAndAsyncCommunication.apply(...)`

这层设计的原因是：

1. backward 可以手工插入 TP 通信
2. 可以把 dgrad 通信和 wgrad 计算重叠
3. 可以和 Megatron 的 `main_grad` / grad accumulation fusion 融合

所以 `ColumnParallelLinear` / `RowParallelLinear` 可以理解为：

- 模块壳子负责参数布局和前向接口
- 真正的前反向算子由自定义 autograd function 完成

## 5. ColumnParallelLinear：按输出维切分

## 5.1 参数是怎么切的

`ColumnParallelLinear` 的权重形状是：

- `self.weight.shape = [output_size_per_partition, input_size]`

这里：

- 总输出维是 `output_size`
- 按 TP world size 切开后，每张卡持有 `output_size_per_partition`

所以每张卡都拿完整输入 `X`，但只持有一部分输出通道的权重。

从数学上看，相当于：

$$
A = \begin{bmatrix}
A_1 \\
A_2 \\
\dots \\
A_p
\end{bmatrix}
$$

因为 PyTorch `linear` 实际做的是 `X A^T`，所以从实现形状上它看起来像“按行切 weight”，但从“原始线性映射的输出维被切开”这个角度讲，它就是 column parallel。

这也是为什么类注释里说：

- `A` is parallelized along its second dimension
- 但代码里权重形状是 `[output_per_partition, input]`

二者并不矛盾，只是矩阵记号和 PyTorch 存储形式不同。

## 5.2 初始化阶段做了什么

初始化时的关键点有：

1. 根据 TP world size 计算 `output_size_per_partition`
2. 每张卡只分配属于自己的那一片权重和 bias
3. 给参数打上模型并行属性
4. 设置 `weight.allreduce` / `bias.allreduce`

尤其要注意这句：

- `setattr(self.weight, "allreduce", not (self.is_expert and self.expert_parallel))`

这会影响后面 DDP 如何处理这些参数。也就是说，TP 层在初始化参数时，已经提前告诉外层 DDP：这个参数是不是应该走常规 all-reduce 路径。

## 5.3 前向时到底算了什么

在不考虑 `sequence_parallel=True` 的场景下，前向逻辑可以分成两种理解：

### 5.3.1 典型场景：每张卡都持有完整输入

当 `self.allreduce_dgrad = True` 时，代码直接：

- `input_parallel = input_`

也就是每张卡都拿完整输入，不做输入切分。

然后本地算：

$$
Y_i = X A_i^T + b_i
$$

这里每张卡只得到一部分输出通道，对应论文中的：

$$
[Y_1, Y_2, \dots, Y_p] = [X A_1, X A_2, \dots, X A_p]
$$

这一步不需要通信。

### 5.3.2 `gather_output` 决定要不要把局部输出拼回完整输出

前向最后：

- 如果 `gather_output=False`，直接返回局部输出 `output_parallel`
- 如果 `gather_output=True`，调用 `gather_from_tensor_model_parallel_region(...)`

在论文 MLP 的标准用法里，第一层 column-parallel linear 后面通常立刻接 GeLU，再接 row-parallel linear，所以一般 **不需要 gather**。  
因为下一层正好就能消费这个“按 hidden 维切开的局部输出”。

这正是论文的关键优化点：  
**第一层的局部输出不先通信，而是直接进入本地 GeLU 和下一层。**

## 5.4 backward 时通信发生在哪里

这是 `ColumnParallelLinear` 最关键的地方。

在 `LinearWithGradAccumulationAndAsyncCommunication.backward()` 中，先算：

$$
\text{grad\_input} = \text{grad\_output} \cdot W
$$

然后如果 `ctx.allreduce_dgrad` 为真，就执行：

- `torch.distributed.all_reduce(grad_input, async_op=True)`

也就是说：

- 前向不通信
- 反向在输入梯度上 all-reduce

这正对应论文的 `f` 算子。

所以你可以把 `ColumnParallelLinear` 的通信语义记成：

> forward 本地分头算，backward 把流回输入的梯度加起来。

## 5.5 为什么这正好适合 MLP 第一层和注意力里的 QKV 投影

原因是它们后面都接一个可以局部进行的计算：

- MLP 第一层后面接 GeLU
- Attention 里的 Q/K/V 投影后面接每个 head 的局部注意力计算

这类场景都符合论文中的思路：

- 先按输出通道切开
- 让后续非线性或局部注意力在每张卡独立完成
- 不要过早同步

所以：

- MLP 的第一层常用 `ColumnParallelLinear`
- 自注意力里 `QKV` 投影也常用 `ColumnParallelLinear`

## 6. RowParallelLinear：按输入维切分

## 6.1 参数是怎么切的

`RowParallelLinear` 的权重形状是：

- `self.weight.shape = [output_size, input_size_per_partition]`

也就是说：

- 总输入维 `input_size` 被切开
- 每张卡只持有和本地输入分片对应的那一块权重

从数学上看，相当于：

$$
X = [X_1, X_2, \dots, X_p]
$$

$$
A = [A_1, A_2, \dots, A_p]
$$

每张卡本地做：

$$
Y_i = X_i A_i^T
$$

最后把所有 `Y_i` 相加，得到完整输出：

$$
Y = \sum_i Y_i
$$

这就是论文里的第二层 GEMM。

## 6.2 前向时为什么常常先切输入

`RowParallelLinear.forward()` 一开始就处理输入：

- 如果 `input_is_parallel=True`，说明输入已经按 hidden 维切好了，直接用
- 否则调用 `scatter_to_tensor_model_parallel_region(...)`

在论文对应的标准 MLP 结构中，`RowParallelLinear` 的输入正好来自前一个 `ColumnParallelLinear + GeLU` 的局部输出，所以通常它已经天然是 partitioned 的。

换句话说：

- 第一层输出每卡一段 hidden
- 第二层正好吃这一段 hidden

这就是“两个 GEMM 能拼起来，中间不需要通信”的真正原因。

## 6.3 前向时通信发生在哪里

本地 GEMM 完成后，`RowParallelLinear` 会做：

- `reduce_from_tensor_model_parallel_region(output_parallel, group=self.tp_group)`

这个函数的 forward 是 all-reduce，因此每张卡都会拿到完整输出。

这正对应论文里的 `g` 算子：

- forward all-reduce
- backward identity

因此可以把 `RowParallelLinear` 的通信语义记成：

> forward 把本地部分结果求和，backward 不需要额外把输入梯度再同步一次。

## 6.4 bias 为什么不分片

`RowParallelLinear` 的 bias 形状是：

- `[output_size]`

也就是完整 bias，不做张量并行切分。

原因很简单：

- 经过前向的 all-reduce 之后，输出已经是完整的 `output_size`
- 这时每张卡都能独立加上同一份 bias

而 `ColumnParallelLinear` 的 bias 则是按输出分片的，因为它的局部输出本来就是分片的。

## 6.5 为什么它正好适合 MLP 第二层和注意力输出投影

这类层的共同特点是：

- 输入已经自然按 hidden 维切开
- 但输出要回到完整 hidden 表示

所以：

- 每张卡先本地算一部分贡献
- 再用一次 all-reduce 把完整输出还原出来

这和论文图 3(a)、3(b) 的第二个 GEMM 完全一致。

因此：

- MLP 第二层常用 `RowParallelLinear`
- Attention 输出投影也常用 `RowParallelLinear`

## 7. 把两层拼起来看：这就是论文图 3(a)

最关键的不是分别理解两个类，而是看它们如何配对。

在标准 MLP 中：

1. `ColumnParallelLinear`
2. GeLU
3. `RowParallelLinear`

如果 TP size 是 `p`，那么执行流可以写成：

### 7.1 前向

每张卡先算：

$$
H_i = X A_i
$$

然后本地 GeLU：

$$
\tilde{H}_i = \text{GeLU}(H_i)
$$

再本地做第二层：

$$
Z_i = \tilde{H}_i B_i
$$

最后 all-reduce：

$$
Z = \sum_i Z_i
$$

### 7.2 backward

第二层 backward 不需要在 `RowParallelLinear` 里额外搞一个和前向对称的通信算子，因为它前向已经通过 `g` 汇总过了。

第一层 backward 则需要把流回输入的梯度加起来，这就是 `ColumnParallelLinear` 中的 dgrad all-reduce。

于是整个两层块只需要：

- 一个前向 all-reduce
- 一个反向 all-reduce

这正是论文强调的结论。

## 8. 用论文的 `f/g` 再看一遍两者分工

可以把这两个类记成下面这张表。

- `ColumnParallelLinear`
  - 前向：局部输出，不同步
  - 反向：输入梯度 all-reduce
  - 对应论文：`f`

- `RowParallelLinear`
  - 前向：输出 all-reduce
  - 反向：恒等传播
  - 对应论文：`g`

所以它们在 MLP 中不是两个孤立的 layer，而是一对互补结构：

- 第一个 layer 尽量推迟通信
- 第二个 layer 在最合适的地方完成通信

## 9. 代码里比论文多出来的工程细节

论文给的是核心思想，Megatron 源码则加入了很多工程增强。理解这些增强，才能知道为什么真实代码比论文图示复杂得多。

### 9.1 自定义 autograd backward，不只是为了“能反传”

`LinearWithGradAccumulationAndAsyncCommunication` 的 backward 不只是机械地求梯度，它还负责：

- dgrad all-reduce 的异步发起
- wgrad 计算与通信重叠
- gradient accumulation fusion
- 与 `weight.main_grad` 对接

也就是说，这里的 backward 已经和 DDP / grad buffer 机制耦合起来了。

这和论文中“只需加少量 PyTorch 通信调用”的精神一致，但工程强度更高。

### 9.2 `gradient_accumulation_fusion`

如果开启了 `gradient_accumulation_fusion`，权重梯度不会先生成一个普通 `grad_weight` 再额外做加法，而是尽可能直接累加到：

- `weight.main_grad`

这和 Megatron DDP 里的连续 grad buffer 是一脉相承的设计：  
**梯度一旦产生，就尽量直接进入最终存储位置。**

### 9.3 `weight.requires_grad == False` 的冻结路径

代码专门实现了 `LinearWithFrozenWeight`，用于冻结权重时的更简洁路径：

- forward 只保存 weight
- backward 只算 `grad_input`
- 不算 `grad_weight`

这说明 TP 线性层不仅是并行算子，也是训练系统的一部分，要兼容冻结参数、适配器等场景。

### 9.4 `gather_output` 和 `input_is_parallel`

这两个参数让同一种基础算子可以适配不同上下文：

- `ColumnParallelLinear.gather_output`
  - 决定局部输出是否马上 all-gather 成完整输出

- `RowParallelLinear.input_is_parallel`
  - 决定输入是否已经是按 hidden 维切好的分片

论文讲的是最优配对场景，而源码要服务整个框架，所以接口更灵活。

### 9.5 参数打标记，服务于外层系统

例如：

- `tensor_model_parallel`
- `partition_dim`
- `partition_stride`
- `allreduce`
- `sequence_parallel`

这些属性不是线性层数学本身必需的，而是为了告诉：

- checkpoint 系统如何切分参数
- DDP 如何处理这些参数
- 上层框架如何识别并行语义

## 10. 不考虑 sequence_parallel 时，最应该抓住的执行流

如果你只想抓住主干，可以只记下面这两条。

### 10.1 ColumnParallelLinear

- 输入通常是完整的
- 权重按输出维切
- 每张卡只算部分输出
- 前向默认不通信
- backward 对输入梯度做 all-reduce

### 10.2 RowParallelLinear

- 输入通常已经是分片的
- 权重按输入维切
- 每张卡算自己的部分贡献
- 前向末尾 all-reduce 得到完整输出
- backward 不再额外做那一类汇总

这两条合起来就是论文的模型并行 MLP。

## 11. 它们在 self-attention 里也遵循同样规律

论文还指出，自注意力块可以按相同原则做：

- `Q/K/V` 投影：用 column parallel
- 输出投影：用 row parallel

原因和 MLP 一样：

- `Q/K/V` 的每个 head 可以本地独立算
- 输出投影需要把各卡结果汇总回完整 hidden

所以这两个类不是只服务 MLP，而是 Megatron tensor parallel 的两个基础积木。

## 12. 为什么这种设计通信少

论文的目标不是“把矩阵拆开”本身，而是 **把同步点放在最少且最合理的位置**。

`ColumnParallelLinear + RowParallelLinear` 之所以经典，就是因为它利用了 Transformer 的结构特点：

1. 第一层后面接非线性或 head-local 计算，可以先不通信
2. 第二层前的输入天然就是分片形式，可以直接接起来
3. 只在真正需要完整输出时才 all-reduce

所以相比“每层线性都单独并行然后立即同步”的朴素方案，这种设计减少了中间同步点，也更容易让 GPU 保持 compute bound。

## 13. 从源码角度理解两者最重要的区别

如果从代码阅读角度，只看一条最关键区别，可以这样记：

- `ColumnParallelLinear` 的通信重点在 **backward 的 dgrad all-reduce**
- `RowParallelLinear` 的通信重点在 **forward 的 output all-reduce**

这正好对应论文的 `f/g` 共轭关系。

## 14. 读源码时建议的顺序

如果你想重新顺一遍源码，建议这样看：

1. 先看论文第 3 节 MLP 并行化那几段，建立“先 column 后 row”的整体图像。
2. 再看 `mappings.py` 里 `copy_to_tensor_model_parallel_region()` 和 `reduce_from_tensor_model_parallel_region()` 的前后向语义。
3. 然后看 `LinearWithGradAccumulationAndAsyncCommunication.backward()`，重点抓：
   - `grad_input = grad_output.matmul(weight)`
   - `all_reduce(grad_input)`
   - `grad_weight` / `main_grad`
4. 最后分别看 `ColumnParallelLinear.forward()` 和 `RowParallelLinear.forward()`，把它们放回论文中的两层 GEMM 配对里理解。

这样你看到的就不是两个零散模块，而是一套完整的张量并行策略。

## 15. 一句话总结

可以把这两个类概括成：

> `ColumnParallelLinear` 负责把“输出通道并行化”并把同步推迟到 backward；`RowParallelLinear` 负责把“输入通道并行化”并在 forward 末尾把部分结果汇总回来。两者串起来，正是论文中 Megatron-LM 张量并行 MLP 和 attention block 的核心结构。

如果你后面要继续深挖，这里最值得接着看的两个点是：

1. `LinearWithGradAccumulationAndAsyncCommunication.backward()` 如何把 TP 通信和 wgrad 计算重叠。
2. 这些 TP 参数上的 `allreduce` / `main_grad` 标记如何与外层 `DistributedDataParallel` 对接。

## 16. `LinearWithGradAccumulationAndAsyncCommunication.backward()` 精读

前面我们已经知道：

- `ColumnParallelLinear` 和 `RowParallelLinear` 最终都走 `LinearWithGradAccumulationAndAsyncCommunication`
- 这个自定义 autograd Function 才是真正执行 TP 反向逻辑的地方

如果说 `ColumnParallelLinear` / `RowParallelLinear` 是“并行布局壳子”，那么这个 `backward()` 就是“通信、梯度和性能优化真正交汇的核心”。

本文仍然只讨论：

- `sequence_parallel = False`

这样能把主线抓得更清楚。

## 17. 先从函数目标看：它到底要解决什么问题

一个普通线性层 backward 至少要产出三样东西：

1. `grad_input`
2. `grad_weight`
3. `grad_bias`

但在 Megatron 的 TP 场景里，这三样东西并不是简单地“各算各的”。

它还要同时处理：

- tensor parallel 下输入梯度是否需要 all-reduce
- 权重梯度是返回一个普通 `grad_weight`，还是直接累加进 `weight.main_grad`
- 通信和 wgrad 计算是否可以重叠
- 是否要和 DDP 的 hook / `main_grad` 机制兼容

所以这个 `backward()` 实际上做的是一件更复杂的事：

> 在一次 backward 调用里，同时安排数学梯度计算、张量并行通信、主梯度缓冲区写入，以及若干性能优化。

## 18. 先建立一个总流程图

不考虑 `sequence_parallel=True` 时，这个 backward 的主线可以概括为：

```mermaid
flowchart TD
    gradOutput[grad_output] --> gradInput[grad_input = grad_output.matmul(weight)]
    gradOutput --> maybeWgrad[PrepareWgradInputs]
    maybeWgrad --> gradWeightPath[ComputeOrAccumulateWeightGrad]
    gradInput --> maybeAllReduce{allreduce_dgrad?}
    maybeAllReduce -->|yes| asyncAR[AsyncAllReduceGradInput]
    maybeAllReduce -->|no| keepLocal[KeepLocalGradInput]
    gradWeightPath --> gradBias[grad_bias = grad_output.sum(dim=0)]
    asyncAR --> waitComm[WaitHandle]
    keepLocal --> finishReturn[ReturnGradients]
    gradBias --> finishReturn
    waitComm --> finishReturn
```

这里最关键的是顺序：

1. 先本地算 `grad_input`
2. 如果需要，立刻发起 `grad_input` 的异步 all-reduce
3. 在通信进行时，本地继续做 `grad_weight`
4. 最后在返回前等待通信完成

这就是“通信和计算重叠”的具体实现。

## 19. backward 开头先恢复上下文

函数一开始会从 `ctx` 中拿回 forward 保存的信息：

- `input`
- `weight`
- `main_grad`
- `use_bias`
- `grad_output_buffer`
- `wgrad_deferral_limit`
- `tp_group`

其中最重要的是：

- `input, weight = ctx.saved_tensors`
- `main_grad = ctx.main_grad`

这里要特别注意一个细节：

- `main_grad` 没有通过 `save_for_backward()` 保存
- 而是直接挂在 `ctx.main_grad`

源码注释已经解释了原因：

- 这个模块可能被复用
- 直接走 `save_for_backward()` 可能触发不希望发生的 inplace modification checks

这说明作者对 PyTorch autograd 的保存语义和 inplace 检查机制是很敏感的。

## 20. 第一步：先决定要不要恢复 `weight.main_grad`

如果开启了 `gradient_accumulation_fusion`，代码会先做：

- `weight.main_grad = main_grad`

这一步很关键，因为后面如果走 fused wgrad 路径，权重梯度不会先生成一个普通临时 tensor，而是要直接写到 `weight.main_grad` 指向的缓冲区里。

这和前面 DDP 章节里讲的思想完全一致：

- 梯度一旦产生，就尽量直接落到“最终该去的地方”

## 21. 第二步：决定这次是否真的要算 wgrad

代码里有一段：

- `wgrad_compute = True`
- 如果 `grad_output_buffer is not None` 且还没到 `wgrad_deferral_limit`，就先把 `grad_output` 存起来，然后暂时不算 wgrad

这主要是为了某些 embedding wgrad 延迟计算场景。

如果只看主线，可以先把它理解为：

- 大多数普通场景下，`wgrad_compute = True`

所以后面默认都进入真正的权重梯度计算。

## 22. 第三步：先本地算 `grad_input`

核心公式是：

$$
\text{grad\_input} = \text{grad\_output} \cdot W
$$

源码里就是：

- `grad_input = grad_output.matmul(weight)`

这一步是所有路径都要走的。

从张量并行角度看，这个 `grad_input` 是否已经是“最终完整输入梯度”，取决于当前层是哪种并行布局。

### 22.1 对 `ColumnParallelLinear`

对于 `ColumnParallelLinear`：

- 每张卡持有输出通道的一部分权重
- 所以本地算出的 `grad_input` 只是完整输入梯度的一部分贡献
- 需要在 TP group 内把这些部分贡献加起来

因此它会开启：

- `allreduce_dgrad = True`

### 22.2 对 `RowParallelLinear`

对于 `RowParallelLinear`：

- 输入本来就是按 hidden 维切开的
- 本地算出的 `grad_input` 对应的就是本地那一段输入分片

所以这里通常：

- `allreduce_dgrad = False`

这正好和前面讲的 `ColumnParallelLinear` / `RowParallelLinear` 区别呼应起来。

## 23. 第四步：如果需要，立刻异步 all-reduce `grad_input`

当 `ctx.allreduce_dgrad` 为真时，代码会做：

- `handle = torch.distributed.all_reduce(grad_input, group=tp_group, async_op=True)`

这一步就是最核心的 TP 反向通信点。

### 23.1 为什么它要尽早发起

因为后面还有一大块本地计算可以和它重叠：

- `grad_weight`
- `grad_bias`

所以作者刻意把 all-reduce 放在 wgrad 计算之前发起，这样 NCCL 可以在后台跑，而 GPU 继续做 GEMM。

这就是论文里“尽量减少同步阻塞”的工程化版本。

### 23.2 为什么文档里反复提 `CUDA_DEVICE_MAX_CONNECTIONS=1`

源码多次强调：

- 依赖 `CUDA_DEVICE_MAX_CONNECTIONS=1`

原因不是为了 correctness，而是为了让调度顺序更可控。  
作者希望：

1. 先把异步通信 kernel 排上去
2. 再启动 wgrad 计算 kernel

这样二者更容易真正 overlap。

如果调度器自由重排，这种“先发通信、后算 wgrad”的意图可能就不稳定了。

## 24. 第五步：准备 wgrad 的输入张量

如果要算 wgrad，代码会调用：

- `prepare_input_tensors_for_wgrad_compute(grad_output, total_input)`

这个函数的目的可以理解为：

- 把参与权重梯度 GEMM 的两个输入整理成最适合计算的布局

从数学上看，权重梯度对应：

$$
\text{grad\_weight} = \text{grad\_output}^T \cdot \text{input}
$$

所以这一步是在为后面的 GEMM 做准备。

## 25. 第六步：算 `grad_weight`，但有两条完全不同的路径

这是整个 backward 最值得细看的地方之一。

### 25.1 普通路径：返回一个普通 `grad_weight`

如果没有开启 `gradient_accumulation_fusion`，代码直接做：

- `grad_weight = grad_output.t().matmul(total_input)`

这就是最普通、最直观的权重梯度计算。

这种情况下：

- backward 会返回一个真正的 `grad_weight`
- 后续再由外层系统处理它

### 25.2 融合路径：直接写入 `weight.main_grad`

如果开启了 `gradient_accumulation_fusion`，逻辑就完全不一样了。

代码会尽量把 wgrad 直接累加进：

- `weight.main_grad`

具体又分几种情况：

1. Megatron-FSDP 特殊路径：`torch.matmul(..., out=weight.main_grad)`
2. 普通 Megatron 路径：调用 fused CUDA kernel
   - `wgrad_gemm_accum_fp32(...)`
   - `wgrad_gemm_accum_fp16(...)`

这意味着：

- 不是“先算一个 `grad_weight`，再加到主梯度”
- 而是“把 GEMM 的结果直接写进主梯度缓冲区”

这是一个非常典型的 Megatron 风格优化：

> 把梯度计算和梯度累加融合，省掉额外的加法 kernel 和临时梯度 tensor。

## 26. 为什么这里会生成一个 `dummy grad_weight`

如果开启了 fused accumulation，代码后面还会构造一个 `grad_weight`，但它很多时候并不承载真正的权重梯度数据，而只是一个 dummy tensor。

这段逻辑的目的不是数值计算，而是调度控制：

- 当 `overlap_grad_reduce=True` 时，要确保 backward hooks 在主 backprop 线程上运行
- 避免某些 hook 被后台线程触发，从而引发死锁

所以它构造 dummy `grad_weight` 的作用更接近：

- 维持 autograd / hook 的线程与依赖关系

这属于纯工程层面的细节。如果只从数学角度看这段代码，会很难理解它为什么“已经把 wgrad 写进 `main_grad` 了，还要返回一个 `grad_weight`”。

答案是：

- 这个返回值未必主要是为了携带数值
- 还可能是为了保证 hook 行为和线程语义正确

## 27. 第七步：算 `grad_bias`

偏置梯度非常直接：

- `grad_bias = grad_output.sum(dim=0) if use_bias else None`

之所以简单，是因为偏置梯度本来就和并行矩阵乘法主逻辑关系不大。

不过要结合前面的 layer 语义来理解：

- `ColumnParallelLinear` 的 bias 是分片 bias，因此本地 `grad_bias` 也是局部的
- `RowParallelLinear` 的 bias 是完整 bias，因为它的前向输出已经 all-reduce 成完整输出

所以这里虽然都是同一行代码，但放到不同模块里，语义并不完全一样。

## 28. 第八步：在返回前等待异步通信完成

如果前面发起了：

- `all_reduce(grad_input, async_op=True)`

那最后返回前必须：

- `handle.wait()`

否则 autograd 会在通信尚未完成时就把 `grad_input` 往上游交出去，结果就错了。

所以这段 backward 的完整策略是：

1. 尽早发起异步通信
2. 立刻利用空档做 wgrad 计算
3. 最后在真正返回前再同步等待

这正是标准的 overlap 模式。

## 29. 用 `ColumnParallelLinear` 看一遍完整 backward

现在把它放回 `ColumnParallelLinear` 的语境里，执行流就很清楚了。

### 29.1 前向

每张卡本地算：

$$
Y_i = X A_i^T
$$

没有前向规约。

### 29.2 backward

收到局部 `grad_output_i` 后：

1. 本地算输入梯度贡献
   $$
   \text{grad\_input}_i = \text{grad\_output}_i A_i
   $$
2. 异步 all-reduce 把所有卡的 `grad_input_i` 加起来
3. 与此同时，本地算本卡那部分权重梯度
4. 返回前等待 all-reduce 完成

所以 `ColumnParallelLinear.backward()` 的本质就是：

> 输入梯度需要跨卡求和，权重梯度只负责本卡那部分参数。

这和论文里的 `f` 完全一致。

## 30. 用 `RowParallelLinear` 看一遍完整 backward

再把它放回 `RowParallelLinear` 的语境里。

### 30.1 前向

每张卡本地算：

$$
Y_i = X_i A_i^T
$$

然后前向做 all-reduce：

$$
Y = \sum_i Y_i
$$

### 30.2 backward

因为前向已经通过 `g` 汇总了完整输出，反向回传时：

- 每张卡拿到的 `grad_output` 已经适合本地计算其对应输入分片的梯度
- 不需要再做 `grad_input` all-reduce

于是：

1. 本地算 `grad_input`
2. 不发 dgrad all-reduce
3. 本地算本卡那部分 `grad_weight`

所以 `RowParallelLinear` 的 backward 更“安静”，它的关键通信点在 forward，而不是 backward。

## 31. 这段 backward 如何和 DDP 的 `main_grad` 对接

这是把 TP 和前面 DDP 笔记连起来的关键点。

前面你已经看到，Megatron DDP 会给参数挂上：

- `param.main_grad`
- `param.grad_added_to_main_grad`

而在这里，TP 自定义 backward 会检查：

- `hasattr(weight, "main_grad")`
- `hasattr(weight, "grad_added_to_main_grad")`

这说明：

- TP 层并不是独立于 DDP 之外的
- 它知道外层 DDP 可能已经为参数准备好了连续梯度缓冲区

于是最优路径就变成：

1. TP backward 直接把 wgrad 累加到 `weight.main_grad`
2. backward 返回一个 dummy `grad_weight` 维持 hook / autograd 行为
3. DDP hook 看到这个参数后，不再重复把真实 wgrad 加第二遍

这就是 Megatron 里 TP 和 DDP 的衔接方式之一：

> TP 层尽量直接生产 `main_grad`，DDP 层负责更高一层的 bucket / overlap / data-parallel 通信。

## 32. 为什么这段代码这么“Megatron”

如果只看数学，`backward()` 可以写得更短。  
但 Megatron 写成现在这样，是因为它同时追求三件事：

1. 正确的 tensor parallel 梯度语义
2. 更少的额外 kernel 和更少的临时 tensor
3. 通信和计算尽量重叠

这就导致它会出现很多“不是为了数学，而是为了系统”的代码，比如：

- `async_op=True`
- `handle.wait()`
- `main_grad`
- fused wgrad kernel
- dummy `grad_weight`
- 对 hook 线程语义的特殊处理

这些东西共同说明：

> Megatron 的 TP backward 不只是一个求导函数，而是一个经过系统级性能调优的调度点。

## 33. 读这段 backward 时最应该抓住的三件事

如果你以后再回来看源码，最值得盯住的是下面三条主线。

### 33.1 哪些层会开启 `allreduce_dgrad`

这决定了当前层的关键通信点是在 backward 还是在 forward。

- `ColumnParallelLinear`：通常会开启
- `RowParallelLinear`：通常不会开启

### 33.2 wgrad 是“返回普通 grad”还是“直接写 main_grad”

这决定了它只是一个普通 autograd backward，还是已经和 Megatron 的 grad buffer / DDP 深度融合。

### 33.3 通信和 wgrad 计算是怎么 overlap 的

核心顺序就是：

1. 先发 dgrad all-reduce
2. 再算 wgrad
3. 最后 wait

你只要抓住这个顺序，就能看懂这段代码的性能意图。

## 34. 一句话总结这段 backward

可以把 `LinearWithGradAccumulationAndAsyncCommunication.backward()` 概括为：

> 它先本地算输入梯度，再在需要时尽早发起异步 dgrad all-reduce，同时把权重梯度尽量直接累加进 `main_grad`，最后在返回前等待通信完成。这样就把 TP 梯度语义、梯度累加融合和通信计算重叠压缩进了同一个 backward 调度点里。
