
# 概述
本文介绍了 **Canzona**，这是一个针对矩阵优化器（如 Muon、Shampoo、SOAP）设计的统一、异步且负载均衡的分布式训练框架，旨在解决这类优化器在 Megatron 等大规模并行训练系统中的效率与原子性冲突问题。Figure 4 的对比用了 256 张 GPU（DP=32，TP=8）：端到端一步从 1.381s 降到 0.877s（\(1.57\times\)），优化器一步从 0.383s 降到 0.066s（\(5.8\times\)）。第 5 节写的集群规模最大到 512 张 GPU，和这组 \(1.57\times\) 不是同一次实验。Muon 的损失曲线与同步基线不可区分；Shampoo 和 SOAP 的损失曲线与同步基线重合。论文代码开源地址：https://github.com/liangyuwang/Megatron-Canzona

### 问题和动机
该论文解决了**矩阵型优化器（Matrix-based Optimizers）与现代大规模并行框架（如 Megatron-LM）之间的系统性冲突**。矩阵型优化器（如 Shampoo 或 Muon）需要访问完整的张量维度（原子性约束）来执行二阶信息计算或正交化。然而，Megatron 为了节省显存，会通过 ZeRO-1 进行优化器状态分片，或通过张量并行（TP）将权重切分到不同设备上。
*   **重要性**：随着 LLM 规模扩大，AdamW 等逐元素优化器的收敛效率遇到瓶颈。矩阵优化器虽然收敛更快，但现有的分布式实现要么存在计算冗余（同步计算），要么破坏了 ZeRO 的几何约束（导致通信效率大幅下降），使得这些先进算法难以在超大规模生产环境中高效落地。

### 假设
该研究的核心假设是：**分布式系统的“逻辑优化器分配”与“物理参数分布”可以且应当被解耦**。作者假设通过静态的、负载均衡的任务划分和异步计算流水线，可以在不改优化器公式的前提下，减轻整张矩阵不能切开带来的计算不均衡，并保住 ZeRO-1 的 Reduce-Scatter。精度实验见后面一节，不能写成逐位相同。

### 解决方案概述
作者提出了 **Canzona** 框架，核心包含两个针对不同并行维度的策略：
*   **针对数据并行（DP）**：引入 **$\alpha$-平衡静态划分**。参数在 `param_and_grad_buffer` 里的物理顺序不动。算法在每个 bucket 内平移切分边界 \(s_{i,r}\)，让每张卡分到的仍是若干张完整矩阵，同时这块数据仍落在 ZeRO-1 交给该 rank 的那一段几何切片上，桶级 Reduce-Scatter 可以继续用。这不是把一张矩阵派给任意 rank。
*   **针对张量并行（TP）**：设计了**异步计算流水线与微组调度（Micro-Group Scheduling）**。同一组里的多张梯度合成一次 All-to-All，送到指定的 Host Rank。优化器状态放在这个 Host Rank 上，Newton-Schulz 或其他矩阵更新就在这张卡上算。重叠的是这次重构通信和各 rank 上的更新，Newton-Schulz 本身就是更新计算。
*   **代价函数**：论文把每个参数的代价写成任意的 \(\mathcal{W}(p)\)。正文里的算法为了写清楚，用 \(\mathcal{W}(p)=\mathrm{numel}(p)\)。附录 D.5 说明这是代理：Qwen3-32B、DP=16、TP=8 上，用 FLOPs 和用元素个数调度，优化器一步大约是 0.0717s 和 0.0718s。

### 消融：\(\alpha\) 和 \(C_{\max}\)
附录 C.5 在 128 张 GPU（PP=8，DP=16）上扫描 \(\alpha\)。\(\alpha\to 0\) 让各桶的通信量更接近标准 ZeRO 的等长切分，\(\alpha\to 1\) 让优化器计算更均衡。\(\alpha\) 从 0 增到 1 时，Muon 时间单调下降，前向反向时间基本不动。作者因此取 \(\alpha=1.0\)。这篇消融没有要求按硬件再调 \(\alpha\)。

附录 C.6 在 128 张 GPU（DP=16，TP=8）上扫描微组容量 \(C_{\max}\)。不融合时优化器时间约 0.11s；打开融合后降到约 0.073s。\(C_{\max}\) 增大到 512MB 附近后趋于平稳，1024MB 和 2048MB 不再下降。论文据此认为，微组只要大到能喂饱 All-to-All 即可。


# 数学上是否等价？
Canzona 不改 Muon、Shampoo、SOAP 的更新公式。它和附录 E 里的近似方法不同：MuonBP 只在本地那一片权重上做正交化，块对角方法用小块代替整张预条件矩阵。Canzona 要求每次更新看到的是整张矩阵。

实验对照的是同步基线 SC，也就是每张卡都做完整更新的那条路径，不是单机训练的逐位对比。

*   第 5.3 节：Qwen3-1.7B、Muon、400B token、DP=8、TP=4。LB-ASC 的损失曲线与 SC **不可区分**（indistinguishable）。
*   附录 C.4：同一模型规模和同一组 DP/TP 下，Shampoo 与 SOAP 的损失曲线与 SC **重合**（overlap perfectly）。这里论文写了 zero mathematical precision loss，意思是没有为了省时间去近似曲率或跳过更新。

调度改变的是数据送到哪张卡、以及哪张卡执行这次更新。


# 论文怎样描述 PR 2241 的 layerwise_optimizer

下面是 Canzona 对 [Megatron-LM PR 2241](https://github.com/NVIDIA/Megatron-LM/pull/2241) 的描述，论文称这条路径为 NV-layerwise。当前 Megatron Core 的默认布局写在 [`layer_wise_optimizer.md`](./layer_wise_optimizer.md)：在 bucket 内按反向顺序装箱，一张矩阵不跨卡切开，梯度走 Reduce-Scatter。那份笔记里的默认实现，和这里说的「按全局负载把整张矩阵派给任意 rank」不是同一条路径。

**论文认为这条路径牺牲了效率：**
*   **梯度通信：** 所有权和 bucket 的几何切片对不齐，桶级 Reduce-Scatter 用不了，梯度同步退回 All-Reduce。All-Reduce 的通信量是 ZeRO-1 Reduce-Scatter 的 2 倍。
*   **优化器步里的额外通信：** 更新后的参数不在几何切片对应的那张卡上，优化器步里还要做一次 Broadcast 或 All-Gather 把权重发回去。

**Canzona 的做法：**
*   在每个 bucket 内平移切分边界，参数的物理顺序保持不变。每张卡分到的是完整矩阵，这块数据仍然落在该 rank 的几何切片上。
*   数据并行的优化器步因此可以继续用与 ZeRO-1 相同通信量的 Reduce-Scatter，不必在优化器步里再做一次权重重分发。张量并行仍要在节点内做 All-to-All。
*   负载没有被抹平。Figure 3 里，数据并行的 FLOPs 比值从 \(3.24\times\) 降到 \(1.43\times\)，显存从 \(2.46\times\) 降到 \(1.11\times\)；张量并行的 FLOPs 从 \(3.24\times\) 降到 \(2.46\times\)，显存降到 \(1.16\times\)。


# Muon等矩阵型优化器和Megatron-LM的Zero-1存在哪些冲突？

矩阵型优化器（如 Muon, Shampoo, SOAP）与 Megatron-LM 中的 ZeRO-1 之间存在三个核心冲突，这使得在标准分布式框架下直接运行这些算法非常低效甚至无法运行：

### 1. 原子性约束 vs. 碎片化分片 (Atomicity vs. Fragmentation)
这是最根本的冲突。
*   **矩阵型优化器**：在数学上具有**不可分割性**。例如 Muon 需要进行 Newton-Schulz 迭代，Shampoo 需要计算 Kronecker 乘积的逆。这些操作需要访问权重的**完整维度**（例如 $d_{in} \times d_{out}$ 的完整矩阵）。
*   **ZeRO-1 (Megatron)**：为了显存效率，ZeRO-1 采用**等长切分（Equal Chunk）**规则。它将所有参数拉平后，机械地按 Rank 数量平均切分。
*   **结果**：一个完整的权重矩阵经常被切断，分布在两个甚至多个 Rank 上。由于 Rank 只能看到碎片化的数据，无法在本地执行 SVD 或矩阵乘法等整体运算。
> 矩阵优化器数学上需要访问完整的张量维度进行整体更新，但分布式系统物理上将这些张量分割到了不同的 rank 中。 [Conflict](https://alphaxiv.org/abs/2602.06079v1?page=1)

### 2. 几何约束 vs. 逻辑分配 (Geometric vs. Logical Constraint)
这涉及到通信效率的冲突。
*   **ZeRO-1 的几何对齐**：Megatron 依赖一种严格的物理位置映射。为了使用最高效的连续内存通信（如 `Reduce-Scatter` 和 `All-Gather`），它要求第 $r$ 个 Rank 必须负责更新连续缓冲区中第 $r$ 个位置的数据块。
*   **论文里的 layerwise 路径（PR 2241）**：为了满足原子性，不再把一张矩阵切开，而是按全局负载把整张矩阵分给某个 rank。当前 Megatron 默认布局不是这条路径，见上面「论文怎样描述 PR 2241」和 [`layer_wise_optimizer.md`](./layer_wise_optimizer.md)。
*   **结果**：这种基于负载的分配方案打破了物理位置的连续性（即数据-任务不匹配）。这导致系统无法执行高效的桶（Bucket）级通信，不得不回退到 `All-Reduce`，这会产生 **2 倍的通信量**，显著降低吞吐量。
> 如果保持 Megatron 的参数和梯度缓冲区以及桶级聚合通信，这种几何不兼容性在结构上阻止了高效的、基于桶的 Reduce-Scatter 流水线的使用。 [Geometric Conflict](https://alphaxiv.org/abs/2602.06079v1?page=3)

### 3. 非线性计算复杂度 vs. 负载均衡 (Non-linear Complexity vs. Load Balance)
这涉及到硬件利用率的冲突。
*   **AdamW (逐元素优化器)**：其计算量与参数量成正比（线性关系）。只要每个 Rank 分到的参数量差不多，计算时间就一致。
*   **矩阵型优化器**：其计算成本往往是**非线性的**（如立方级复杂度 $O(N^3)$）。
*   **结果**：在分配任务时，如果仅仅保证每个 Rank 拿到的参数个数相同，那么分到大矩阵的 Rank 计算时间会远超分到小矩阵的 Rank。论文 Figure 1 里的例子是某一张卡上的大块参数。Muon 路径下，嵌入通常不做 Newton-Schulz。这会产生计算上的长尾，其他卡在优化器步里等待最慢的那张卡。
> 矩阵优化器的非线性计算复杂度（如立方级增长）引入了严重的负载异构性，而朴素的划分策略无法处理这一问题。 [Load Imbalance](https://alphaxiv.org/abs/2602.06079v1?page=2)


# Megatron-LM实现了Muon的zero-1版本，本文是否提到，Megatron-LM在实现Muon的zero-1版本时，做了哪些取舍？

是的。论文对比的对象叫 **NV-layerwise**（Layerwise Partitioning），脚注指向 [Megatron-LM PR 2241](https://github.com/NVIDIA/Megatron-LM/pull/2241)。下面三点和当前仓库里的默认布局不是同一件事，默认布局见 [`layer_wise_optimizer.md`](./layer_wise_optimizer.md)。

### 1. 论文测到的路径：梯度用 All-Reduce
*   论文的说法：为了不把一张矩阵切开，NV-layerwise 按全局负载把整张矩阵分给某个 rank，这个所有权和 bucket 里的几何切片对不齐。
*   后果：桶级 Reduce-Scatter 用不了。Figure 7 里，NV-layerwise 的前向反向延迟贴着 AdamW 的 All-Reduce 基线，Canzona 贴着 AdamW 的 Reduce-Scatter 基线。
*   代价：All-Reduce 的通信量是 ZeRO-1 Reduce-Scatter 的 2 倍。Figure 4 里，前向反向从 0.998s 降到 0.811s（\(1.23\times\)），论文把这归到少掉的这一份通信量。

### 2. 优化器步里多一次权重重分发
*   更新后的参数不在几何切片对应的那张卡上。
*   论文写 NV-layerwise 在优化器步里还要做 Broadcast 或 All-Gather，把更新后的权重发回去。这段通信落在优化器步里，前向开始之前就得做完。
*   同一组 Figure 4 里，优化器一步从 0.383s 降到 0.066s。

### 3. 附录 D.2 的另一条路：拆桶之后再做 Reduce-Scatter
*   这是论文写的两难里的 Option B，不是 Figure 7 测到的那条实现。
*   若坚持用 Reduce-Scatter，又不把切分边界对齐到整张矩阵，目的 rank 在桶里是交错的，一次桶级通信发不出去。系统得拆开桶，按参数分别启动通信。
*   论文认为这会把瓶颈从带宽换成内核启动延迟。他们观测到的 NV-layerwise 走的是上面的 All-Reduce，也就是 Option A。

### 总结
论文把 PR 2241 这条路径概括成：矩阵没有被切开，但桶级 Reduce-Scatter 和与前向重叠的 All-Gather 都用不成。Canzona 的 \(\alpha\)-平衡划分是在 bucket 内平移边界，使所有权仍然落在几何切片上。这样数据并行可以继续用 Reduce-Scatter，通信量与 ZeRO-1 相同。端到端的 \(1.57\times\) 是 256 张 GPU、DP=32、TP=8 这一组，见概述里的两个时间。



# 本文和deepseek-V4的对比

这一节不是 Canzona 论文里的内容，下面的做法和数字也还没有标到 DeepSeek-V4 报告的章节。它不能当成 Canzona 的实验结论。

这份 DeepSeek-V4 技术报告中关于 Muon 的实现方案非常精妙，它与本文（Canzona）在**核心哲学上高度一致**，但在**工程落地路径**上选择了不同的权衡。

以下是我的深度解析以及它与 Canzona 的对比：

### 1. 核心哲学的共识：打破“等长切分”
DeepSeek 和 Canzona 都意识到：**传统的 ZeRO-1（等长切分）是矩阵优化器的敌人**。
*   两者都放弃了将参数矩阵强行切断的做法。
*   **DeepSeek 的做法**：使用**装箱算法（Knapsack Algorithm）**将完整矩阵分配给不同 Rank。
*   **Canzona 的做法**：使用 **$\alpha$-平衡静态划分**。
*   **结论**：两者的出发点都是“参数感知（Parameter-aware）”的分配，以保护矩阵的原子性。

### 2. 关键技术差异：填充（Padding） vs. 变长通信
这是两者在解决“如何继续使用高效通信”时的不同取舍：
*   **DeepSeek (Padding 方案)**：
    *   **方法**：为了能继续使用标准的、要求对齐的 `Reduce-Scatter`，DeepSeek 对每个 Rank 的桶进行了**填充（Padding）**，使它们大小一致。
    *   **代价**：带来了约 10% 的额外显存开销。
    *   **优点**：实现简单，对底层通信库（如 NCCL）的兼容性更好。
*   **Canzona (变长方案)**：
    *   **方法**：Canzona 允许每个 Rank 的数据块**长度不等**（Variable-size）。
    *   **代价**：需要修改通信原语以支持非均匀数据量的 `Reduce-Scatter`。
    *   **优点**：**零显存浪费**，且论文认为这种微小的长度差异产生的通信不均可以被计算重叠（Overlap）完美隐藏。

### 3. DeepSeek 的工程特化：MoE 与 精度
DeepSeek-V4 的报告展示了针对超大规模生产环境的几个独特优化，这是 Canzona 论文中未深入探讨的：
*   **MoE 专项优化**：DeepSeek 特别提到了对 MoE 参数的展平与分发，确保在海量专家（Experts）的情况下依然不拆分独立矩阵。
*   **两阶段通信（All-to-All + 局部求和）**：这是一个非常硬核的改进。为了避免低精度（BF16）在传统规约树中多次相加导致的累积误差，它先用 `All-to-All` 把梯度原样搬过来，再用 FP32 在本地求和。
*   **计算换显存**：当并行度极高时，DeepSeek 选择在数据并行组之间**冗余计算** Muon 更新。这说明在极大规模下，内存压力比这点计算开销更致命。

### 4. 总结与评价
*   **Canzona** 像是一个**通用的系统框架**，它试图在不增加显存开销的前提下，建立一套普适于所有矩阵优化器的“解耦分发”标准。
*   **DeepSeek-V4 的实现** 则是**极致的工程化实践**。它不介意浪费 10% 的显存（Padding）来换取通信的稳定性，并且针对 MoE 架构和大规模训练下的数值稳定性（BF16/FP32 混合路径）做了极其深度的定制。

**一句话总结：** Canzona 证明了“**优雅地解决冲突是可能的**”，而 DeepSeek 证明了“**在万亿参数规模下，通过微小的显存牺牲和定制化通信路径，Muon 可以跑得极其稳健**”。两者都标志着矩阵型优化器正式进入了大规模分布式训练的主流视野。


# 对比最新的 Megatron-LM
Megatron-LM commit: 8a9923b694c5c72cbdb5bd9c67e6f94c2f117092

默认路径上，Canzona 对通信的那几条指控已经不成立。它们描述的是 [PR 2241](https://github.com/NVIDIA/Megatron-LM/pull/2241) 合入时的行为，也就是现在用 `--no-use-layer-wise-param-layout` 才会走的旧路径。要判断「论文里的指控还在不在」，看当前 Megatron 就够了。要判断「Canzona 现在还多做了什么」，再读 [Megatron-Canzona](https://github.com/liangyuwang/Megatron-Canzona) 才有必要；仓库 README 已经把差异写出来了。

`LayerWiseDistributedOptimizer` 类开头的说明还写着「DDP 做 All-Reduce，每张卡都有完整梯度，`step` 结束再 all-gather」。这段是 2241 留下来的。默认布局在 `_compute_per_buffer_param_layout` 和 `step_with_ready_grads` 里。`--no-use-layer-wise-param-layout` 的帮助文本写明：关掉之后才退回乒乓球分配和 `allgather_params()`。

## 论文里的三条，对照现在的默认实现

**梯度必须 All-Reduce、通信量变成 2 倍。默认不成立。** `use_layer_wise_param_layout` 默认打开。封装 DDP 时会把 `ddp_config.use_distributed_optimizer` 设回真，梯度走桶级 Reduce-Scatter。一张矩阵不会跨过 shard 边界，所以每张卡收到的仍是自己负责的那几张完整矩阵。`--overlap-grad-reduce` 重叠的是这次 Reduce-Scatter。只有显式关掉布局、回到乒乓球分配时，梯度才回到 All-Reduce。

**优化器步里被迫再做一次 Broadcast 或 All-Gather，而且露在计算外面。作为「几何对不齐所以必须重分发」这件事，默认不成立。** 所有权落在几何切片上，参数收集就是 ZeRO-1 原来的那一次 all-gather。打开 `--overlap-param-gather` 时，`step_with_ready_grads` 不做这次收集，改由前向预钩子发起。不打开这个开关时，布局路径仍会在优化器步之后同步收集参数，这是没开重叠，不是论文说的那种错位重分发。

**按全局负载把矩阵派给任意 rank，桶被拆开。默认不成立**。参数按反向顺序收成一段，再在这段里按 Newton-Schulz 计算量装箱，bucket 仍是反向计算里的连续区间。这和 Canzona 的「在 bucket 内平移边界」是同一类约束。

## 还留着的差别

负载均衡算法不一样。Megatron 用 Newton-Schulz 代价 \(m \cdot n \cdot \min(m,n)\)，并限制 shard 的元素个数大约不超过平均值的 1.3 倍，shard 补齐后走等长集合通信。Canzona 用 \(\alpha\)-平衡贪心 LPT，允许不等长 bucket，再用自定义的不等长集合通信，或者填充后走原生集合通信。谁的优化器步更短，要看同一套模型和同一组并行度，代码对不上这个结论。

Megatron 在张量并行上做 Newton-Schulz 的默认模式，和 Canzona 给每张矩阵指定 Host Rank 的做法不一样。`--muon-tp-mode` 默认是 `duplicated`：每个 TP rank 都对整张矩阵做 Newton-Schulz。`layer_sharded` 才指定一个 home rank，用 All-to-All 把分片送过去，避免重复正交化。论文说的「每个 TP rank 都算整张矩阵」仍然是默认行为；可选路径已经有了。

类说明如果单独拿来读，会把 2241 的路径当成现状。以 `_compute_per_buffer_param_layout`、`dist_utils.py` 里重新打开 `use_distributed_optimizer`，以及 `step_with_ready_grads` 为准。

## [Megatron-Canzona](https://github.com/liangyuwang/Megatron-Canzona) 做了什么

下面按提交 `a892689c51f5e6cfce29340e7fc3f5fcaed5672a`（说明是 `add canzona to main`，父提交 `dcf7d369`）里的实现来写。命令行用 `--optimizer muon` 或 `--optimizer soap` 启用。二维权重由矩阵优化器更新。参数名里含 `word_embeddings`、`output_layer`、`router`、`gate_weight` 的参数由 Adam 更新。这次提交不支持 FSDP，不支持把优化器状态放到 CPU，也不支持 expert tensor parallel。论文实验评估了 Shampoo。这次提交里的优化器类是 Muon 和 SOAP。

### 数据并行：在 bucket 内平移边界

打开 `--use-dp-balanced-opt` 时，需要已经打开 `--use-distributed-optimizer`。`greedy_lpt_with_ranges` 按 bucket 的总长度从大到小，依次处理每个 bucket。\(\alpha=1\) 时，算法看各 rank 距离全局平均长度还差多少，再按这个差额把当前 bucket 分出去。\(\alpha=0\) 时，算法把当前 bucket 尽量等分给各 rank。默认 \(\alpha=1.0\)，和附录 C.5 的取值一致。算出的切点再对齐到参数边界。切点落在参数与参数之间，buffer 里参数的先后顺序保持不变。

切分时累计的是这段 buffer 里的元素个数，也就是论文正文里的 \(\mathcal{W}(p)=\mathrm{numel}(p)\)。`--dp-balanced-opt-cost flops` 选出的 FLOPs 用来比较新旧两套切分的均衡程度，并写入可视化日志。切点仍按元素个数计算。比较用的比值是最大负载除以平均负载。新切分的这个比值大于或等于原来的 ZeRO 切分时，代码仍用原来的切片。代码里还有名为 `memory` 的代价函数，命令行选不了它。对 Muon，这个函数的返回值就是 `numel`。

参数归入这段区间之后，拥有它的 rank 在本地完成更新。梯度的 Reduce-Scatter 和参数的 All-Gather 仍由 `--overlap-grad-reduce` 和 `--overlap-param-gather` 决定是否与计算重叠。各 rank 分到的区间长度可以不同。一个 bucket 里各 shard 长度相同，就调用 `all_gather_into_tensor` 和 `reduce_scatter_tensor`。长度不同时，由 `UNEVEN_BUCKET_COLLECTIVE_STRATEGY` 选择做法。默认值 `uneven` 把这些不等长 shard 合并成一次变长集合通信。`padded` 先把较短的 shard 填到同一长度，再调用上面两个等长集合通信。环境变量 `MATRIX_BASED_OPTIM_DENSE_BUCKET_SIZE` 和 `MATRIX_BASED_OPTIM_EXPERT_BUCKET_SIZE` 用来选择 bucket 大小，使一个 bucket 里更容易出现长度相同的 shard。这两个环境变量是这次提交里的实现。论文正文写的是变长 Reduce-Scatter。

### 张量并行：微组、Host Rank、融合 All-to-All

使用矩阵优化器时，张量并行默认按异步方式执行。`--use-tp-sync-opt` 关掉这条路径，改用 `SyncGroupExecutor`。这时每个 TP rank 都参与同一次梯度重建。异步路径在 `AsyncGroupExecutor.execute` 里对每个微组按顺序做四步：把梯度收到 Host Rank；Host Rank 计算更新；把更新后的分片散回各 rank；各 rank 把分片加到本地参数上。一个微组做完，才开始下一个微组。同一微组里，每个 rank 只计算被指定到自己这个 Host Rank 上的矩阵。这些矩阵的优化器状态就建在这个 Host Rank 上。

融合默认打开。一个微组里要发给同一个 Host Rank 的梯度先拼成一块，再做一次 `all_to_all_single`。`--no-async-tp-fuse-comm` 关掉融合，改成按参数调用 `gather` 和 `scatter`。这个开关的帮助文本写成了 Enable。参数动作是 `store_false`，加上这个开关会关掉融合。

四种微组算法都写在 `get_micro_param_groups` 里。`no` 按参数顺序，每 TP 张参数分成一组。`single` 先按代价从大到小排序，再按同样的方式分组。`slot` 用堆把参数填进当前组，直到某个 slot 的代价达到上限。`global` 也按代价从大到小把矩阵加入候选集合。平均负载或某个 slot 的负载一旦超过上限，就把最后一张矩阵退回，并先结束这一组。这和论文里的微组调度加回滚是同一类做法。命令行能选中其中两种。`--use-tp-balanced-opt` 选中 `global`，否则选中 `no`。`single` 要设置 `DEBUG_TP_BALANCED_OPT=1` 才会被选中，并且会覆盖已经由 `--use-tp-balanced-opt` 选中的 `global`。没有命令行参数可以选中 `slot`。

`--tp-balanced-opt-fuse-space` 的默认值是 400。代码把这个数乘上 \(1024^2\)，再和所选代价比较。代价是 `numel` 时，比较的上限是元素个数。论文附录 C.6 里，\(C_{\max}\) 增大到 512MB 附近后曲线趋于平稳。那里记录的是消融现象。这里的默认值是 400。`--tp-balanced-opt-cost` 的默认值是 `numel`，也可以选 `flops`。Muon 的 FLOPs 按每个 Newton-Schulz 步两次矩阵乘法来估计，每次是 \(2\cdot\max(m,n)\cdot\min(m,n)^2\)，再乘以步数。默认步数是 5。

### 论文正文没有展开、这次提交单独实现的部分

QKV、FC1，以及线性注意力的 `in_proj`，都可以再切开。QKV 和线性注意力还可以按 head 切。`GradAndStateSplitter` 在优化器步之前把梯度拆成子矩阵，步后再拼回去。每个碎片有自己的优化器状态。仓库 README 的后续计划写明：数据并行的负载均衡仍按切开之前的整张参数分配，这些碎片不会被单独派给不同的 DP rank。

`USE_CUDA_GRAPH_OPTIM=1` 为 Muon 和 SOAP 的计算捕获 CUDA Graph。程序先运行 3 步作为热身，然后捕获，再在后面的步里回放。这减少的是内核启动开销。更新公式保持不变。

# 和 Megatron-LM LayerWiseDistributedOptimizer 的差别

下面对照两边的默认路径。Megatron-LM 一侧对应这份笔记里记录的提交 `8a9923b`，实现写在 [`layer_wise_optimizer.md`](./layer_wise_optimizer.md)。Canzona 一侧对应该节开头的 `a892689`。两边都保持每张矩阵在数据并行上完整。优化器步只在拥有这张矩阵的卡上执行。梯度都可以用桶级 Reduce-Scatter 同步。参数收集都可以和前向重叠。两边的差别在于切分规则、shard 是否补成同样长度，以及张量并行上由哪个 rank 做 Newton-Schulz。

**谁负责更新。** Megatron 的 `LayerWiseDistributedOptimizer` 负责把矩阵分到各卡，并完成本卡与其他卡之间的通信。Newton-Schulz 和 SOAP 的更新在 Emerging-Optimizers 里计算。嵌入、bias 和 LayerNorm 交给优化器链上的另一个 `DistributedOptimizer`。它和 Muon 矩阵共用同一套 buffer。Canzona 的 `DistMatrixBasedOptimizer` 在类内部实现了 Muon 和 SOAP。二维权重由矩阵优化器更新。参数名里含 `word_embeddings`、`output_layer`、`router`、`gate_weight` 的参数由 Adam 更新。论文里的 Shampoo 在这次提交里没有对应的类。

**数据并行怎样分矩阵。** Megatron 默认打开 `use_layer_wise_param_layout`。它按反向顺序把参数收成连续的一段，再按 Newton-Schulz 代价 \(m \cdot n \cdot \min(m,n)\) 分到各卡。已经分出去的计算量会累计到下一个 bucket。每个 shard 的元素个数大约不超过这段参数平均元素个数的 1.3 倍。各 shard 再被补到同样长度，然后调用等长的 `reduce_scatter_tensor` 和 `all_gather_into_tensor`。Canzona 需要另外打开 `--use-dp-balanced-opt`。它在每个已经存在的 bucket 里，用 \(\alpha\)-平衡贪心 LPT 平移边界，默认 \(\alpha=1.0\)。切分时累计的是元素个数。各 rank 分到的区间长度可以不同。一个 bucket 里各 shard 长度相同，就调用原生的等长集合通信。长度不同时，默认调用变长集合通信，也可以先把 shard 填到同样长度。FLOPs 用来决定是否接受这套新切分。

**张量并行上谁做正交化。** Megatron 的 `--muon-tp-mode` 默认是 `duplicated`。每个 TP rank 都对整张矩阵做 Newton-Schulz。`layer_sharded` 为每张矩阵指定一个 home rank，用 All-to-All 把分片送到这个 rank，并且要求同时加上 `--muon-no-split-qkv`。Canzona 在 `--optimizer muon` 或 `--optimizer soap` 下，默认按异步方式做张量并行。每张矩阵有一个 Host Rank，优化器状态放在这个 rank 上。微组内用一次融合的 All-to-All 收集梯度，再把更新散回。`--use-tp-sync-opt` 改成同步执行。按代价均衡微组时，需要再打开 `--use-tp-balanced-opt`，这时使用的算法是 `global`。不开这个开关时，微组算法是 `no`。每张矩阵仍然只有一个 Host Rank，分组时不按代价重排。

**这次提交里单独做成开关的功能。** QKV、FC1 和线性注意力的 `in_proj` 可以再切开，每个碎片有自己的优化器状态。数据并行的负载均衡仍按切开之前的整张参数分配。`USE_CUDA_GRAPH_OPTIM=1` 为优化器计算捕获 CUDA Graph。Megatron 的 `layer_sharded` 还可以把形状相同的矩阵放在一起做 Newton-Schulz，可以使用 Triton SYRK，也可以让一组的正交化与另一组的 All-to-All 重叠。这三项在 Canzona 的这个提交里没有对应实现。