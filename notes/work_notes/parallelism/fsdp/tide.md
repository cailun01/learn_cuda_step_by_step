[The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch](<../../../../markdowns/papers/The Endgame of FSDP Communication- Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch.pdf_by_PaddleOCR-VL-1.6.md>)

# 概述

## 全文概述
本文提出 **TIDE**，一种面向 FSDP2 的布局感知通信方案：它把数据摆放直接融入 all-gather 和 reduce-scatter 集体通信，减少布局转换、临时缓冲区和通信对计算的干扰，同时保留 FSDP2 的逐参数存储方式与 fp32 梯度归约。[Motivation](https://www.alphaxiv.org/abs/2610.38228?page=2)

**它解决什么问题？** FSDP2 的模型参数按逐参数张量存储(per-parameter storage)，但集体通信使用按 rank 排列的连续缓冲区(flat, rank-major buffers)。因此，all-gather 后要把结果复制到参数存储，reduce-scatter 前又要将梯度打包并转成 fp32。论文指出，这类布局转换在 Llama-3.1 70B、每 GPU 处理 8K token 的训练中占每步时间的 6.4%；而常驻的通信 kernel 还会与 GEMM 争用 SM，拖慢计算。[Motivation](https://www.alphaxiv.org/abs/2610.38228?page=1)

**TIDE 的核心设计**分为两部分：

- **TIDE-AG（all-gather）**：利用 copy engine、NVSwitch 多播和跨节点 RDMA，把参数分片直接送到最终的逐参数存储位置；传输不使用 SM 做搬运或放置。[TIDE-AG](https://www.alphaxiv.org/abs/2610.38228?page=2)
- **TIDE-RS（reduce-scatter）**：直接读取逐参数 bf16 梯度，在节点内用短暂运行的 CTA 累加为 fp32 部分和，再通过 RDMA 与 NVSwitch 完成跨节点归约。它避免完整梯度打包缓冲区，也避免让 SM 长时间驻留等待网络传输。[TIDE-RS](https://www.alphaxiv.org/abs/2610.38228?page=6)

论文还设计了两种梯度暂存策略：**In-Place** 直接读取梯度，便于提前发起下一次 all-gather；**Slot-Reuse** 则把梯度复制到已腾空的 all-gather 缓冲槽，以缩短梯度存活时间、节省显存。[Memory Modes](https://www.alphaxiv.org/abs/2610.38228?page=8)

**实验结果：**在 64 张 GPU 上，TIDE 在论文测试的 Llama-3.1 70B、Wan2.2 和 Qwen3-30B-A3B 配置中都取得了更快的训练步速；相较 Stock FSDP2，最高提速为 27.1%，相较 FSDP2+SymmMem 最高为 6.0%。在 reduce-scatter 上，TIDE 将 SM 时间降低了 12.5–14.5 倍；显存方面，峰值最高比 FSDP2+SymmMem 少 4.7 GiB，Wan2.2 使用 Slot-Reuse 时也低于 Stock FSDP2。[Evaluation](https://www.alphaxiv.org/abs/2610.38228?page=10)[SM Time](https://www.alphaxiv.org/abs/2610.38228?page=10)

**适用范围与限制：**本文实现基于公开 NCCL 2.31+ API，面向特定的多 GPU 拓扑和硬件条件；例如目标包括计算能力不低于 9.0、每个 NVSwitch 域最多 8 张 GPU。论文还指出，目前尚不支持 CUDA Graph 捕获和异步 unshard，超出支持条件的通信组会回退到常规集体通信。[Scope](https://www.alphaxiv.org/abs/2610.38228?page=5)

## 第一章讲了什么

第一章（引言）提出的核心观点是：FSDP2 的通信开销不只来自网络传输，也来自通信布局与模型参数存储布局不一致。FSDP2 按参数张量组织存储，却用扁平的 rank-major 缓冲区执行集合通信，因此 all-gather 后要把数据复制到参数存储，reduce-scatter 前又要把梯度打包；这些布局转换会占用时间和显存，还会让通信 kernel 与模型计算争用 GPU 资源。[Motivation](https://www.alphaxiv.org/abs/2610.38228?page=2)

作者据此提出 **TIDE**：不改变 FSDP2 的参数存储方式，而是让集合通信直接按最终地址读写数据。TIDE-AG 直接把 all-gather 结果放进参数存储；TIDE-RS 直接读取各参数的梯度，在保持 fp32 累加的同时完成 reduce-scatter。作者还设计了流水线和可复用的 all-gather 缓冲区，以减少显存占用。[TIDE Design](https://www.alphaxiv.org/abs/2610.38228?page=2)

引言最后概述了实验结果：在 64 张 GPU 上，TIDE 在论文测试的 Llama-3.1 70B、Wan2.2 和 Qwen3-30B-A3B 配置中都比对照系统快；相较 Stock FSDP2，单步训练时间最多降低 27.1%。[Evaluation](https://www.alphaxiv.org/abs/2610.38228?page=3)

### rank-major怎么理解？
**rank-major（按 rank 排列）**就是先按 GPU/rank 分块：缓冲区里先放 rank 0 的数据，再放 rank 1 的数据，依此类推。这里每个 rank 的数据又包含它负责的多个参数分片。

例如有 2 个 rank、2 个参数，rank-major 可以想成：

`rank 0: 参数 A 分片、参数 B 分片 | rank 1: 参数 A 分片、参数 B 分片`

而 **parameter-major（按参数排列）**则是把同一个参数的各 rank 分片放在一起：

`参数 A: rank 0 分片、rank 1 分片 | 参数 B: rank 0 分片、rank 1 分片`

所以 FSDP2 的集合通信缓冲区是 rank-major，但模型计算需要每个参数按完整张量组织好；通信完成后通常还得重新摆放数据。本文的 TIDE 想让通信直接把数据放到参数最终需要的位置，省掉这一步布局转换。[Layout Mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

### 本文的tide是parameter-major?
**大体上是，但不完全是。**TIDE-AG 把 all-gather 的结果直接写入模型的 **parameter-major** 参数存储；TIDE-RS 则直接读取这种按参数存放的梯度，不再先打包成 rank-major 输入。[TIDE Layout](https://www.alphaxiv.org/abs/2610.38228?page=6)

不过，TIDE-RS 的**输出**仍是 FSDP2 原本使用的、每个 rank 持有的打包分片布局。因此更准确地说：**TIDE 让通信适配 FSDP2 的参数存储布局，而不是把所有数据都统一改成 parameter-major。**[RS Output](https://www.alphaxiv.org/abs/2610.38228?page=6)

### 本文多次用stock fsdp作为baseline，stock fsdp是什么？

**Stock FSDP2** 指论文里的“原版”FSDP2基线：使用标准 FSDP2 通信流程，不启用 TIDE，也不启用 PyTorch 的 Symmetric Memory 优化。论文把它和 **FSDP2+SymmMem**、TIDE 分开比较。[Evaluation Setup](https://www.alphaxiv.org/abs/2610.38228?page=10)

在这个基线中，all-gather 先把数据放进按 rank 排列的缓冲区，再复制到各参数的存储位置；reduce-scatter 前则把参数梯度打包成 fp32 缓冲区，再执行规约。因此，“Stock”主要是指**未采用本文优化的常规 FSDP2 实现路径**，不是另一种硬件或特殊训练算法。[Stock FSDP2](https://www.alphaxiv.org/abs/2610.38228?page=3)

### fsdp2的rank major为什么要这么设计呢？

**不是因为通信在数学上必须采用 rank-major，而是因为它适合标准集合通信的实现方式。**FSDP2 把一个参数组里各参数的分片先拼成连续缓冲区，再一次性调用 all-gather 或 reduce-scatter；这样通信库可以处理一个扁平缓冲区，而不用分别处理许多形状各异的参数张量。论文也指出，NCCL 的 reduce-scatter 处理的是 rank-major 缓冲区。[Rank-Major Buffers](https://www.alphaxiv.org/abs/2610.38228?page=3)

代价是：模型本身按参数存放数据，通信缓冲区却按 rank 排列，通信前后就需要打包或复制来转换布局。TIDE 的改进点不是说 rank-major 本身“不对”，而是针对这种布局不匹配，让通信直接读写参数最终所在的位置，省掉这些转换。[Layout Mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

## 本文的第二章讲了什么？

第二章（“动机与设计原则”）解释了 FSDP2 的通信为什么还有优化空间，并据此列出 TIDE 要满足的设计目标。作者把问题归纳为三类开销：**布局转换、通信与计算争用 GPU 资源，以及内存访问方向带来的干扰**。[Motivation](https://www.alphaxiv.org/abs/2610.38228?page=2)

首先，FSDP2 的模型存储按参数组织，而集合通信使用按 rank 排列的扁平缓冲区，所以 all-gather 后要把数据复制到参数存储，reduce-scatter 前要把梯度打包；论文报告这些布局转换在 Llama-3.1 70B 的一个训练 step 中耗时 **0.33 秒**。[Layout Conversion](https://www.alphaxiv.org/abs/2610.38228?page=2)

其次，通信 kernel 如果长时间占用 SM，会挤占计算 kernel 的资源。作者举例说明，NCCL reduce-scatter 可使一个本来只需一轮的 GEMM 慢 **69%**；即使 Symmetric Memory 版本较少挤占 SM，也仍可能带来内存带宽干扰。[SM Interference](https://www.alphaxiv.org/abs/2610.38228?page=2)

第三，GPU 从远端“拉取”数据比把数据“推送”进来更容易干扰计算：按每字节计算，远程读取造成的干扰约为写入的 **2.2–4 倍**。作者还分析了 Symmetric Memory 方案的限制：bf16 中间结果会损失 fp32 精度，而改用 fp32 窗口又会增加内存占用，并可能重新引入转换开销。[HBM Direction](https://www.alphaxiv.org/abs/2610.38228?page=5)

基于这些观察，第二章提出 TIDE 的设计原则：保留 FSDP2 按参数存储的方式，让 collective 直接按目标地址读写；尽量把数据传输移出 SM；让 reduce-scatter 的 SM 工作量有上限；并控制额外缓冲区和内存开销。也就是说，这一章主要是在说明**问题从哪里来，以及后续 TIDE-AG 和 TIDE-RS 需要解决什么**；具体机制留到第三、四章展开。[Design Requirements](https://www.alphaxiv.org/abs/2610.38228?page=5)

## 讲解第三章

第三章介绍 **TIDE-AG**：它让 all-gather 的数据直接落到模型参数最终使用的存储位置，避免先生成 rank-major 缓冲区、再由 FSDP2 复制整理。多节点时数据可能经过一个有界的接收暂存区，但不会再产生完整的 rank-major 输出缓冲区或执行 copy-out。[TIDE-AG](https://www.alphaxiv.org/abs/2610.38228?page=5)

### 数据怎么走

可以把 TIDE-AG 想成“**先在节点内广播，再跨节点传输，最后直接放到目标地址**”：

1. **节点内分发：**在同一台机器上，copy engine 借助 NVSwitch multicast，把分片一次发给节点内需要它的 GPU。单节点场景下，数据直接 multicast 到最终的参数存储位置，不需要 SM 来搬运数据。[Local Multicast](https://www.alphaxiv.org/abs/2610.38228?page=6)

2. **节点间传输：**多节点时，每张 GPU 通过对应的 RDMA rail 与其他节点传数据。TIDE 使用 **递归倍增**：每轮把已收集的分片继续转发，经过约 $\lceil\log_2 M\rceil$ 轮覆盖 $M$ 个节点，而不是逐节点串行传递。接收到的分片随后由 copy engine 按参数的目标地址散布到最终存储。<alphaxiv-paper-citation paper="2610.38228" title="Recursive Doubling" page="6" first="Across 𝑀 > 1 nodes" last="to one strided copy" />

### 为什么要控制传输节奏

多个节点同时向某个节点发送，可能造成网络接收端拥塞。TIDE 会等上一轮的数据到达确认后再启动下一轮，并把传输拆成较早到达的“头部”和后续“尾部”，让确认等待尽量与数据传输重叠。论文报告，不做 pacing 时，训练中的 PFC 暂停次数增加约 9 倍，ECN 标记增加约 2.6 倍。[Round Pacing](https://www.alphaxiv.org/abs/2610.38228?page=6)

### 分片存储和完成信号

如果参数分片本来就是 all-gather 所需的数据类型（例如 bf16），TIDE 会让参数分片直接驻留在对称内存区域中，后续通信就从那里读取；如果需要 fp32 转 bf16 等混合精度转换，转换仍然要做，但结果可直接写入接收暂存区。[Shard Adoption](https://www.alphaxiv.org/abs/2610.38228?page=5)

此外，TIDE 把“接收区何时可复用”“参数何时可供计算使用”“远端暂存区何时可复用”分开管理，避免所有 GPU 都被最慢的同伴拖住；真正让计算读取参数前，仍会等待必要的完成信号。[Completion](https://www.alphaxiv.org/abs/2610.38228?page=6)

简而言之，第三章的核心是：**all-gather 不再先把数据放进一个通用扁平缓冲区再搬一次，而是用 copy engine、RDMA 和 NVSwitch 把分片送到最终参数位置；传输路径不占用 SM 做数据搬运。**

### 其他关于fsdp的文献里，也经常看到copy-in, copy-out，它们是什么意思？

在 FSDP 里，**copy-in / copy-out 是相对于某个缓冲区或算子而言的“拷入 / 拷出”**，不是固定指某两种特定操作。

以本文描述的 FSDP2 all-gather 流程为例：

- **Copy-in（拷入）**：把各参数的本地分片整理到集合通信使用的扁平缓冲区里，作为 all-gather 的输入。
- **Copy-out（拷出）**：all-gather 完成后，再把扁平缓冲区里的数据复制到模型实际使用的各参数存储位置。

因此，copy-in/out 说的是数据在存储布局或缓冲区之间的搬运方向。具体在哪一步、相对于哪个缓冲区说“in”或“out”，要看论文的上下文。本文的 TIDE-AG 让通信结果直接落到参数存储中，省去 all-gather 后的 copy-out；在分片已经是目标 dtype 时，也能省掉每次调用前的 copy-in。[All-Gather Layout](https://www.alphaxiv.org/abs/2610.38228?page=3)

### rank major和copy-in, copy-out有什么联系？

**rank-major 是缓冲区的排列方式；copy-in 和 copy-out 是数据在这种缓冲区与参数存储之间搬运的步骤。**

在本文的 all-gather 流程中：

- **Copy-in：**把本 rank 按参数分别存放的分片，打包进 rank-major 的通信输入缓冲区。
- **通信：**all-gather 生成同样按 rank-major 排列的输出缓冲区。
- **Copy-out：**再把输出中的各个分片重新摆放到模型需要的参数存储布局中。

可以简写成：**参数存储 →（copy-in）→ rank-major 缓冲区 →（all-gather）→ rank-major 缓冲区 →（copy-out）→ 参数存储。**本文的 TIDE-AG 让 all-gather 直接把结果放到参数最终位置，主要省掉 copy-out；当分片 dtype 匹配时，它也能避免每次通信前的 copy-in。[All-Gather Layout](https://www.alphaxiv.org/abs/2610.38228?page=3)

术语要看上下文：copy-in/out 的“进/出”是相对于某个缓冲区或操作而言；但在这里，它们对应的是 rank-major 通信缓冲区与参数存储之间的布局转换。

## 第四章讲了什么？

第四章介绍 **TIDE-RS**，即 TIDE 的 reduce-scatter 设计。它直接读取每个参数的梯度，不再先把梯度打包成一个巨大的 rank-major fp32 缓冲区；最终仍输出 FSDP2 需要的、每个 rank 持有的 fp32 分片。[TIDE-RS](https://www.alphaxiv.org/abs/2610.38228?page=6)

它把规约分成两个层次：

1. **节点内先规约。**同一台机器上，各 GPU 的 bf16 梯度分片由 copy engine 推送到对应的目标 GPU；少量短暂运行的 TMA 线程块把这些贡献累加成 fp32 的节点内部分和。这样传输梯度时不必让 SM 长时间负责搬运或等待网络。[Node-Local Reduction](https://www.alphaxiv.org/abs/2610.38228?page=7)

2. **节点间再规约。**每个节点把 fp32 部分和通过 RDMA 发给目标节点。TIDE 用一种 **Latin-square（拉丁方）式的放置方式**，把不同来源节点的部分和放到目标节点不同的 GPU 上的对应位置，再由 NVSwitch 在交换网络中完成 fp32 求和。来源节点多于一波能处理的数量时，就分波执行，因此暂存区不需要随节点数持续增长。[Latin-Square Placement](https://www.alphaxiv.org/abs/2610.38228?page=7)

这一章还说明了数值语义：虽然求和顺序与常规 FSDP2 不同，但中间部分和保持 fp32，不会先降回 bf16；固定通信计划下，重复运行结果具有确定性。[Numerical Semantics](https://www.alphaxiv.org/abs/2610.38228?page=8)

简单说，第四章的核心是：**先在节点内把 bf16 梯度累加成 fp32 部分和，再跨节点传输并用 NVSwitch 完成最终规约；同时避免梯度打包和长时间占用 SM。**

### latin square拉丁方阵在本文起到了什么作用？
在 TIDE-RS 中，**拉丁方阵用于安排不同节点的部分和落到目标节点的哪张 GPU 上**，让 NVSwitch 能把它们直接相加，同时避免多个来源写到同一位置。[Latin-Square Placement](https://www.alphaxiv.org/abs/2610.38228?page=7)

这里有两个约束：每个来源节点必须通过与自己 rail 对齐的 GPU 发送；而 NVSwitch 要对齐规约，要求同一组部分和写到各张 GPU 上相同的对称内存位置。TIDE 用拉丁方阵式的轮换，把“来源节点”和“目标 GPU”错开：对于某个分片，同一波中的来源节点会落到不同的目标 GPU，但位置偏移相同。于是 NVSwitch 可以一次把最多 $L$ 个节点的 fp32 部分和相加。[Collision-Free Placement](https://www.alphaxiv.org/abs/2610.38228?page=7)

比如节点内有 4 张 GPU，某个分片的 4 个贡献者会分别落到 4 张不同的 GPU 上；换到下一个分片时，映射再轮换。**拉丁方阵的关键作用，就是让每行、每列的映射不冲突**：满足 rail 传输限制，又把规约工作交给 NVSwitch，而不用让一个 SM kernel 长时间逐个累加所有跨节点贡献。

## 第五章讲了什么？
第五章讲 **TIDE 如何把 reduce-scatter 的梯度读取与网络传输分开流水执行，并控制显存占用**。核心是让“读完梯度”和“网络传完梯度”成为两个不同的阶段：reduce-scatter 一旦读完梯度，就可以释放或复用梯度存储，不必等整次网络通信结束。[Pipelining](https://www.alphaxiv.org/abs/2610.38228?page=8)

具体分两种模式：

- **In-Place：**TIDE 直接从 autograd 留下的梯度位置读取，不额外复制梯度；读取完成后，网络阶段可以继续与后续计算和 all-gather 重叠。代价是梯度要多保留一段时间，因此会短暂同时留着两组梯度。
- **Slot-Reuse：**把梯度复制到已经空出的 all-gather 缓冲区槽位中，读完后就能释放原来的梯度存储，节省显存；代价是该槽位在梯度读完前不能被下一次 all-gather 使用。[Gradient Modes](https://www.alphaxiv.org/abs/2610.38228?page=8)

两种模式共享一个两阶段流水线：**读取阶段**尽早消费梯度并生成待发送数据；**网络阶段**按通信顺序发送部分和、完成规约。系统用交替缓冲区，以及完成事件，确保梯度、发送缓冲区和接收缓冲区都只在安全时复用。[Two-Phase Pipeline](https://www.alphaxiv.org/abs/2610.38228?page=8)

显存分析显示，在论文讨论的配置下，单层反向传播期间，Stock FSDP2 的上界约为 $4NS$；TIDE 的 In-Place 模式约为 $3.72NS$，Slot-Reuse 模式约为 $2.29NS$。所以第五章的重点不只是“让通信和计算重叠”，还在于**选择用多一点梯度驻留时间换取更早的 all-gather，或用一次槽位复制换取更低的峰值显存**。[Memory Bounds](https://www.alphaxiv.org/abs/2610.38228?page=9)

## 第六章讲了什么？

第六章讲 **TIDE 如何实现并接入 FSDP2，以及如何让它在多节点规模下可运行**。重点不是提出新的规约算法，而是处理实际系统问题：通信器的规模、CPU 提交开销、运行时参数选择，以及不支持配置时如何保证安全回退。[Implementation](https://www.alphaxiv.org/abs/2610.38228?page=9)

首先，TIDE 通过 FSDP2 适配层替换原有的 all-gather、copy-out、reduce-scatter 等内部步骤，并使用 NCCL 2.31 的公开 API；模型代码和计算 kernel 不需要修改。它也会检查参数组是否符合支持条件，不符合时就回退到原有集合通信。[FSDP2 Adapter](https://www.alphaxiv.org/abs/2610.38228?page=9)

其次，作者把通信器按拓扑拆分：一个主通信器负责节点内 GPU 的对称内存和 NVSwitch 操作；另外按 RDMA rail 建立较小的通信器，负责跨节点传输。这样每张 GPU 只需连接同一 rail 上的节点，而不是让所有 GPU 之间都建立跨节点连接，降低连接状态和初始化开销。[Topology-Scoped Communicators](https://www.alphaxiv.org/abs/2610.38228?page=9)

运行时方面，TIDE 用有限的内部 stream 分批提交大量 copy 描述符，避免 CPU 提交工作被排队中的 GPU 工作拖住；默认由 host 驱动网络阶段，特定环境下也提供 device-initiated 路径。运行前，校准模型会依据网络、节点内规约和落地速度，选择线程块数量、分波宽度、分块大小等参数。所有 rank 会协商配置；若能力或参数不一致则中止，以避免不同 GPU 执行不匹配的通信计划。[Runtime Selection](https://www.alphaxiv.org/abs/2610.38228?page=9)

简而言之，第六章说明：**TIDE 不只需要高效的通信算法，也需要拓扑感知的通信器、受控的任务提交和自动调参，才能把算法可靠地接进 FSDP2。**


# 其他问题
## 本文有什么局限性？
**TIDE 目前不是通用的 FSDP2 替代方案：它依赖特定的软件栈和 GPU/网络拓扑，超出支持范围的参数组会回退到原有 collective。**论文限定的环境包括 PyTorch 2.13、按维度 0 分片、每个 NVSwitch 域最多 8 张 GPU、对齐的 RDMA rail，以及支持 NVSwitch 多播规约、每个线程块至少有 207 KB 共享内存的计算能力 9.0 及以上 GPU；目前也不支持 CUDA Graph 捕获和异步 unshard。[Scope](https://www.alphaxiv.org/abs/2610.38228?page=5)

**性能优势也取决于工作负载和规模，不能理解成每个 reduce-scatter 都更快。**论文的端到端训练测试覆盖 64 张 GPU、三个模型；而单独测 reduce-scatter 时，TIDE 在部分规模下慢于对照方案。例如 16 张 GPU、32 MiB 输出时，TIDE 的中位延迟为 2.12 ms，FSDP2+SymmMem 为 1.27 ms；32 张 GPU、128 MiB 输出时分别为 13.99 ms 和 11.70 ms。TIDE 的主要优势是减少布局转换和通信对计算的干扰、控制缓冲区随规模增长，而不是所有孤立通信调用都达到最低延迟。[Reduce-Scatter Latency](https://www.alphaxiv.org/abs/2610.38228?page=16)

最后，**复现和长期维护还依赖实现的可获得性与 FSDP2 内部接口**：论文说适配器会替换 FSDP2 的内部操作并检查其函数签名；作者表示计划在发表后发布代码和测试，但这篇论文目前只给出了发布意向。[Adapter and Release](https://www.alphaxiv.org/abs/2610.38228?page=9) [Artifact Availability](https://www.alphaxiv.org/abs/2610.38228?page=12)

## 本文所不支持的异步unshard是什么？

这里的 **unshard** 是指：把各 GPU 上分片保存的参数，通过 all-gather 重建成完整参数，供某一层计算使用。**异步 unshard** 通常指 FSDP2 提前在后台启动这次重建，让它与前一层的计算重叠；等到当前层真正要用参数时，再等待通信完成。[FSDP2 Unshard](https://www.alphaxiv.org/abs/2610.38228?page=1)

论文说 TIDE **目前不支持 FSDP2 的异步 unshard 路径**，也就是不能直接接入那种异步 unshard 的调用和生命周期管理；不代表 TIDE 完全不能做通信与计算重叠。论文介绍的 TIDE-AG 本身就用独立 stream 管理数据落地和完成信号，且 In-Place 模式还会提前发起下一次 backward all-gather。[Scope](https://www.alphaxiv.org/abs/2610.38228?page=5) [Stream Completion](https://www.alphaxiv.org/abs/2610.38228?page=6)

所以，简要区分是：**TIDE 支持自身安排 all-gather 的时序和重叠，但尚未兼容 FSDP2 专门的异步 unshard 接口/执行路径。**论文没有进一步说明这个限制具体是由哪个接口或实现细节造成的。

## TIDE preserves FSDP2’s per-parameter storage and compute kernels while folding layout placement into collective addressing. 这话怎么理解？

意思是：**TIDE 不要求模型把参数改存成一整块连续的大缓冲区，也不改矩阵乘等计算内核；它改的是通信操作读写数据的地址，让通信结果直接落在计算本来就要用的位置。** 论文把这称为把“布局放置”融合进 collective（集合通信）的寻址方式。[Layout-aware collectives](https://www.alphaxiv.org/abs/2610.38228?page=2)

举个简化例子：有两个参数 $A$、$B$，分别切成多个 GPU 分片。计算时，FSDP2 希望 $A$ 的各片在 $A$ 自己的存储区域里拼好，$B$ 也一样；但传统 all-gather 先把收到的数据按“来源 GPU”排进一个大缓冲区，再用额外的拷贝把 $A$、$B$ 各自归位。TIDE 让 all-gather 按每片的最终地址写入，因此省掉中间的大缓冲区和那次归位拷贝。[Layout mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

反向的 reduce-scatter 也类似：传统流程先把各参数的梯度打包成一个大缓冲区再通信；TIDE 直接从分散存放的参数梯度读取、做规约，再把结果写到 FSDP2 需要的分片位置。于是，**模型和计算仍按原来的方式看待每个参数，只有通信路径变得“懂”这些参数各自的存储位置**。[TIDE-RS](https://www.alphaxiv.org/abs/2610.38228?page=6)

这里的“zero-copy”是特指省掉 FSDP2 为布局转换做的拷贝和完整临时缓冲区，并非运行中绝无任何拷贝：必要的类型转换、有限的跨节点暂存，以及可选的梯度搬运仍可能发生。[Zero-copy scope](https://www.alphaxiv.org/abs/2610.38228?page=2)

## 原版fsdp2是为了适配nccl集合通信，才创建缓冲区吗？

**大体是，但更准确地说，是为了把 FSDP2 的参数布局和 NCCL 集合通信所需的扁平布局接起来。** NCCL 的 reduce-scatter 面向按 rank 排列的连续缓冲区；而 FSDP2 的梯度分散在各个参数张量中。原版因此先把梯度打包进临时缓冲区，再调用通信；all-gather 则先接收到 rank-major 缓冲区，再拷贝到各参数的存储位置。<alphaxiv-paper-citation paper="2610.38228" title="Layout mismatch" page="3" first="The backward reduce-scatter" last="can therefore wait behind a much larger transfer.">

所以缓冲区不是 NCCL 在所有情况下都强制要求“额外分配一块大内存”，而是**原版 FSDP2 为了用常规 NCCL 通信接口处理自身的逐参数布局和规约精度要求，采用了打包、接收再拷贝的实现方式**。TIDE 改为让 collective 直接按参数的实际地址读写，才省去这些布局转换缓冲区和拷贝。<alphaxiv-paper-citation paper="2610.38228" title="TIDE approach" page="2" first="Stock FSDP2 copies" last="full-group fp32 buffer.">

## 我不太了解nccl，所以这块看不懂。像rank-major这个术语，对我也很陌生。

把 **rank-major** 想成“先按 GPU 分堆”，把 **parameter-major** 想成“先按参数分堆”。这里的 rank 基本可以理解为参与训练的一张 GPU（更准确说是一个训练进程）。

假设两张 GPU 分别持有两个参数 $A$、$B$ 的一半：

- GPU 0 有 $A_0$、$B_0$
- GPU 1 有 $A_1$、$B_1$

**Rank-major（按 GPU 排）**的顺序是：

```text
[A₀, B₀ | A₁, B₁]
```

竖线表示 GPU 0 和 GPU 1 各自贡献的数据。普通的 all-gather 可以把这些块收集起来，但收完的顺序仍是“GPU 0 的东西在前，GPU 1 的东西在后”。

可是模型计算希望每个参数自己的数据放在一起，也就是 **parameter-major（按参数排）**：

```text
[A₀, A₁ | B₀, B₁]
```

因此，FSDP2 收到 all-gather 结果后，还要把 $A_0,A_1$ 放进参数 $A$ 的存储区，把 $B_0,B_1$ 放进参数 $B$ 的存储区。论文说的额外拷贝，主要就是把前一种顺序重新摆成后一种顺序。[Layout mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

NCCL 是负责让多张 GPU 一起做这类通信操作的库。就这篇论文讨论的 FSDP2 通信路径而言，它处理的是按 rank 排列的连续缓冲区；但模型的参数是分开存放的。所以原版 FSDP2 用缓冲区把数据先排成通信路径要的样子，通信后再整理回模型要的样子。TIDE 的改动是让通信直接读写参数的最终存储位置，少做中间整理。[Communication layout](https://www.alphaxiv.org/abs/2610.38228?page=2)

一句话概括：**rank-major 是“按数据来自哪张 GPU 排”；parameter-major 是“按数据属于哪个参数排”。** 原版 FSDP2 在两种排列之间搬数据，TIDE 尽量让通信时就直接放到最终位置。

## 嗯，我的疑惑是，fsdp2遇到了什么约束，使得它一定需要缓冲区？从本文来看，fsdp2遇到了通信库的约束，因为本文改了通信库。

**这篇论文没有改 NCCL 库；它改的是 FSDP2 调用通信的实现路径。** TIDE 用 NCCL 2.31 提供的公开底层接口，自己组织 all-gather 和 reduce-scatter；也就是说，替换的是“怎么做通信”，不是改造 NCCL 本身。<alphaxiv-paper-citation paper="2610.38228" title="Public NCCL APIs" page="2" first="TIDE builds such" last="Figure 2">

你说的“约束”确实来自原版所用的通信接口，不过要分清两件事：

- **数据排列约束：**常规 NCCL collective 把一整块连续缓冲区作为输入和输出，数据按 GPU（rank）排列。FSDP2 的参数却是分开的张量，计算需要每个参数自己的完整数据连续存放。于是原版 all-gather 先收进 rank-major 缓冲区，再拷贝到各参数的存储区。<alphaxiv-paper-citation paper="2610.38228" title="All-gather layout" page="3" first="The forward/recompute all-gather" last="parameter-major landing offset">

- **数据类型约束：**这篇论文的配置要把 bf16 梯度累加成 fp32，但常规 NCCL reduce-scatter 在一次操作中按同一种数据类型处理输入和输出。原版因此先把各参数的梯度转换、打包进 fp32 缓冲区，再做规约。<alphaxiv-paper-citation paper="2610.38228" title="Reduce-scatter layout" page="3" first="The backward reduce-scatter" last="can therefore wait behind a much larger transfer">

所以，关键不是 **FSDP2 无论如何都必须有这些缓冲区**，而是**原版 FSDP2 选择的标准 collective 路径，无法直接表达它需要的逐参数读写位置和 bf16 输入、fp32 累加**。理论上可以把参数拆成很多次普通通信，或改用别的通信实现；TIDE 走的是后者：自己安排数据如何移动和落位，让缓冲区和拷贝不再是必需的。**它绕开了接口路径的限制，不是修改了 NCCL。**

## A two-phase pipeline separates gradient reads from network progress; Slot-Reuse optionally stages gradients in vacated all-gather slots. 这句话怎么理解？

这句话的意思是：**TIDE 把 reduce-scatter 拆成“先在本机读梯度并做局部整理”和“再通过网络发送、完成跨节点规约”两个阶段；而 Slot-Reuse 是一种可选的省显存方式，把梯度临时放进已经空出来的 all-gather 缓冲区里。**

可以把一个参数组的反向过程想成这样：

1. **读梯度阶段（read phase）：**反向计算刚产出梯度时，TIDE 尽早读取这些梯度，在本机把需要的数据整理成待发送的部分。
2. **网络阶段（network phase）：**之后再按通信顺序把这些部分发往其他节点，并完成跨节点规约。

分开后，本地读梯度不必等前一个参数组的网络传输全部结束；两个阶段可以部分重叠。<alphaxiv-paper-citation paper="2610.38228" title="Two-phase pipeline" page="8" first="For call e, TIDE" last="Figure 7">

**Slot-Reuse 处理的是梯度暂时放在哪里。** 某层的参数 all-gather 完成、计算结束后，它占用的 all-gather 槽位会空出来。Slot-Reuse 把这层刚产生的梯度复制到这个空槽位，然后尽早释放梯度原先占用的内存；TIDE 再从槽位读取梯度。代价是：这个槽位在梯度读完前不能拿去做下一次 all-gather，所以可能推迟下一次参数预取。<alphaxiv-paper-citation paper="2610.38228" title="Slot-Reuse" page="9" first="At post_backward" last="early prefetch">

另一种 **In-Place** 模式不把梯度搬进空槽，而是直接从原来的梯度存储读取。这样 all-gather 槽位可以更早用于下一层的参数预取，但梯度要多保留一阵，可能短暂同时占着两组梯度的内存。简单说：**In-Place 更利于预取；Slot-Reuse 更省显存，但可能牺牲一点预取时机。**<alphaxiv-paper-citation paper="2610.38228" title="Two modes" page="8" first="In-Place. TIDE reads" last="two gradient groups are briefly live">

## slot是什么意思？

这里的 **slot** 就是预先留好的一块缓冲区位置，可以理解成一个“内存格子”。TIDE 用两个 all-gather slot 轮流接收正在准备计算的参数组：一个装当前组，另一个可供下一组预取使用。<alphaxiv-paper-citation paper="2610.38228" title="All-gather slots" page="9" first="Under FSDP2’s default" last="groups assigned to it">

某层计算结束、参数被释放后，它用过的 slot 就空出来了。**Slot-Reuse** 会把该层的梯度放进这个空出的 slot 暂存，等 TIDE 读完梯度后再把 slot 用于别的操作。也就是说，“复用 slot”是复用这块内存，不是复用参数或计算步骤。<alphaxiv-paper-citation paper="2610.38228" title="Slot-Reuse" page="9" first="At post_backward" last="early prefetch">

## It reduces reducescatter SM time by factors of 12.5–14.5 and cuts interference with concurrent compute by up to an order of magnitude. 这句话怎么理解？

这里的 **SM** 是 GPU 的流式多处理器（Streaming Multiprocessor），可以粗略理解为执行 GPU 计算线程块的核心单元。句子说的是：**TIDE 的 reduce-scatter 通信占用 SM 的时间大幅减少，因此与同时运行的模型计算争抢 GPU 计算资源的情况也少了。**

“SM time 降低 12.5–14.5 倍”不是说整个 reduce-scatter 快了十几倍，而是指通信过程占用的 **SM·时间**大幅下降。TIDE 把大部分数据搬运和网络等待交给 copy engine、RDMA 和 NVSwitch，SM 主要用于短暂的局部求和与结果落位。论文报告，训练形状下 TIDE-RS 的 SM 时间比两种基线少 12.5–14.5 倍。<alphaxiv-paper-citation paper="2610.38228" title="SM time" page="10" first="TIDE-RS uses 12.5–14.5×" last="from either baseline">

“对并发计算的干扰最多降低一个数量级”是指：当 reduce-scatter 和 GEMM 等模型计算同时运行时，计算任务变慢的幅度明显变小。比如论文的 Llama 测试中，reduce-scatter 让并发 GEMM 慢 **9.6%**（SymmMem），而 TIDE 下是 **3.5%**；Wan 测试中则从 **20.6%** 降到 **2.1%**，约少了十倍。这里说的是**计算被通信拖慢多少**，不是训练总步时快了十倍。<alphaxiv-paper-citation paper="2610.38228" title="Compute interference" page="15" first="RS FSDP2+SymmMem" last="2.05% 19.2">

简而言之：**TIDE 让通信少占用 GPU 的计算核心，所以通信和模型计算并行时，彼此干扰更小。**

## 所以tide到底用不用sm?

**用，但只在 reduce-scatter（TIDE-RS）里短暂使用；all-gather（TIDE-AG）不使用 SM 做数据传输或落位。**

TIDE-AG 把搬运和落位交给 copy engine、RDMA 和 NVSwitch。TIDE-RS 则需要少量短暂运行的 GPU 线程块（CTA）做本地 fp32 求和、把结果写入目标位置；跨节点传输和大部分等待不靠 SM 上的常驻通信 kernel。<alphaxiv-paper-citation paper="2610.38228" title="TIDE collectives" page="2" first="TIDE-AG uses no" last="bounded multi-node staging">

所以论文说“减少 SM 时间”，不是“完全不用 SM”：它指的是把原本长时间占用 SM 的通信工作，压缩成短暂、数量受控的计算。<alphaxiv-paper-citation paper="2610.38228" title="Short-lived CTAs" page="4" first="TIDE’s 16 sum and" last="about a third of a reduce-scatter">

## 图1说明什么问题？
**图 1 要说明：FSDP2 的参数存储顺序和集合通信的数据排列不一样，所以原版需要额外拷贝和临时缓冲区；TIDE 让通信直接把数据放到最终位置。**<alphaxiv-paper-citation paper="2610.38228" title="Figure 1" page="1" first="Figure 1: FSDP2’s contract" last="at its final address.">

图里有 4 个 rank（可以理解成 4 张 GPU）和 3 个参数：

- **前向 all-gather：**通信结果先按 rank 排列——每张 GPU 的数据放在一起；但模型需要每个参数的数据分别拼好。原版 FSDP2 因此要用 SM kernel 把数据从临时缓冲区拷到各参数的位置。TIDE 则让通信直接写到参数最终存储处。
- **反向 reduce-scatter：**梯度原本分散在各参数里，原版先把它们打包进临时缓冲区，再做规约和切分；TIDE 直接从参数梯度读取并做规约。

图中不同颜色表示数据归属哪个 rank，彩色线追踪 rank 1 的数据：重点是同一批数据在原版路径中要先经过“通信用的排列”，再转换成“参数存储用的排列”；TIDE 尽可能让它一次就到最终地址。**因此图 1 讲的是数据布局转换造成的额外搬运，不是通信本身算错或模型计算方式要改变。**

## 图1中的p0,p1,p2各是什么
图 1 里的 **$p_0,p_1,p_2$ 是一个 FSDP2 参数组中的三个不同参数**，比如三个权重张量；它们不是 rank，也不是数据分片。每个参数都沿第 0 维切分到各个 rank 上，所以图中同色的小块表示对应 rank 持有的参数分片。<alphaxiv-paper-citation paper="2610.38228" title="Figure 1" page="1" first="Figure 1: FSDP2’s contract" last="at its final address.">

all-gather 后，计算需要每个参数分别完整，因此数据要按参数组织成 $p_0,p_1,p_2$；reduce-scatter 时，则把这些参数各自的梯度切分并规约回各 rank。图中画三个参数，是为了直观展示：**参数是分开存的，但传统 collective 常按 rank 把数据拼在一起处理**。

## 图1中的p0,p1,p2，又分了不同的颜色，代表什么？
**颜色表示这块数据属于哪个 rank（哪张 GPU）**，不是参数的不同类型或数值。比如 $p_0$ 里不同颜色的小块，是 $p_0$ 分别由 $r_0,r_1,r_2,r_3$ 持有的分片；$p_1,p_2$ 也一样。图注还特别说，彩色线追踪的是 $r_1$ 的数据在通信和存储布局转换中的去向。<alphaxiv-paper-citation paper="2610.38228" title="Figure 1" page="1" first="Figure 1: FSDP2’s contract" last="rank 1’s pieces">

## 图1中的NS是什么意思？
图 1 里的 **$N$ 是 rank（GPU/训练进程）数量，$S$ 是每个 rank 持有的参数分片大小**，所以 **$NS$ 就是整组参数拼完整后的总大小**。例如 4 个 rank、每份分片大小为 1 GB，那么 $NS=4$ GB。

图中的 $2NS$ 表示布局转换涉及的两份完整大小的数据：一份是 all-gather 收到的 rank-major 缓冲区，另一份是按参数排列的最终存储。原版需要在它们之间搬运；TIDE 让通信直接写到最终位置，省掉这次转换。<alphaxiv-paper-citation paper="2610.38228" title="Notation and layout copy" page="3" first="We use a cluster" last="both N S-byte buffers live">

## Wire speed is not end-to-end efficiency. 这是什么意思？
意思是：**通信链路跑得快，不代表整个训练流程就高效。**“Wire speed”指 GPU 间网络或 NVSwitch 的传输速度；“end-to-end efficiency”指把数据准备、搬运、规约、等待等全部开销算进去后，训练一步实际有多快。<alphaxiv-paper-citation paper="2610.38228" title="End-to-end efficiency" page="2" first="Wire speed is" last="measurable forms of overhead">

这篇论文举的关键例子是：即使集合通信本身接近链路带宽上限，FSDP2 仍可能花时间把参数或梯度整理成通信所需的布局；通信 kernel 也可能占用 GPU 的 SM，拖慢同时运行的模型计算。因此，单看网络带宽或 collective 的传输速度，会漏掉训练端到端的其他瓶颈。<alphaxiv-paper-citation paper="2610.38228" title="FSDP overheads" page="2" first="(1) Layout conversion" last="(3) HBM direction contention">

打个比方：高速公路很快，但如果上路前要排队装货、下高速后还要重新分拣，整趟运输仍可能很慢。TIDE 的重点不只是把数据传得快，也减少传输前后的整理和对计算的干扰。

## 𝑃 independently shaped tensors, each with a persistent dimension-0 DTensor shard. 这话怎么理解？
意思是：一个 FSDP2 参数组里有 $P$ 个参数张量；它们各自有自己的形状，而且不必相同。每个张量都沿着**第 0 维**切分到不同 rank 上；每个 rank 会长期保留自己那一片分片（shard），而不是每次通信时才临时生成。<alphaxiv-paper-citation paper="2610.38228" title="FSDP2 storage" page="2" first="Its model view" last="dimension-0 DTensor shard">

例如，一个形状为 $[12, 4]$ 的矩阵沿第 0 维切分，就是把 12 行分给各个 rank。若有 3 个 rank，每个 rank 大致持有 4 行；all-gather 时再把这些分片重新聚成完整矩阵，供计算使用。组里的另一个参数可能是形状 $[8, 16]$ 的矩阵，也单独按自己的第 0 维切分。

这里的 **DTensor** 是 PyTorch 用来表示“分布在多个设备上的张量”的抽象；**persistent** 强调各 rank 持有的参数分片是常驻的模型状态。它们与临时通信缓冲区不同：前者是模型本身的分布式存储，后者是通信过程中为了搬运或整理数据额外创建的空间。

## Its collective path is rank-major and flat: NCCL sees contiguous buffers ordered by rank, and our target configurations reduce gradients in fp32. 这句话什么意思？

这句话是在对比 **模型里的参数存储方式**和**通信时的数据组织方式**：

- **rank-major**：数据按来源 rank（GPU/训练进程）排列；每个 rank 的数据放成一段。
- **flat**：把参数组里的多个张量依次接起来，视作一个连续的大缓冲区，而不是让通信分别处理各个参数张量。
- **reduce gradients in fp32**：论文评测的配置要求梯度规约用 fp32 累加。梯度本身通常是 bf16，所以原版 FSDP2 得先把各参数梯度整理、转换成 fp32 的通信输入，再做 reduce-scatter。<alphaxiv-paper-citation paper="2610.38228" title="Communication layout" page="2" first="Its collective path" last="reduce gradients in fp32">

可以想成：模型的梯度原本像一叠形状各异、分开放的纸；传统通信路径先把纸按 GPU 来源排好，再拼成一条连续长卷，并统一成 fp32 格式，交给 collective 做规约。TIDE 则让规约直接从各参数的梯度位置读取，省掉完整的打包缓冲区。这里的“flat”说的是**通信输入被看成一个连续整体**，并不表示模型参数本身也必须改成一个大张量。<alphaxiv-paper-citation paper="2610.38228" title="Gradient packing" page="3" first="The backward reduce-scatter" last="transient fp32 buffer">

## and our target configurations reduce gradients in fp32. 这句话我感觉语法不通顺
你觉得别扭是有道理的：这句语法上成立，但技术写作里省略得比较多。

它的结构是：

> **our target configurations**（我们的目标配置）  
> **reduce gradients in fp32**（以 fp32 精度规约梯度）

这里把 *configurations* 当作“训练配置／目标场景”的简称，说这些场景**要求梯度规约采用 fp32**。更自然、意思更明确的写法是：

> **In the configurations we target, gradients are reduced in fp32.**  
> 在本文针对的配置中，梯度以 fp32 精度进行规约。

这里的 *reduce* 是把多个 rank 上对应的梯度相加或平均，不是单纯把梯度转成 fp32。本文的典型情况是梯度本身为 bf16，但规约过程要用 fp32 精度累加；这也是原版路径需要准备 fp32 输入缓冲区的原因之一。<alphaxiv-paper-citation paper="2610.38228" title="Gradient reduction" page="3" first="Because ncclReduceScatter" last="before the reduce-scatter can begin">

## Its collective path is rank-major and flat: NCCL sees contiguous buffers ordered by rank, and our target configurations reduce gradients in fp32. 这句话用and连接了两个句子，两个句子的主语好像不一致。

你看得没错：**and 两边的主语确实不同**，但这在英语语法上完全可以。这里的 *and* 连接的是两个各自完整的句子（独立分句），不要求主语相同：

- *NCCL sees contiguous buffers ordered by rank.*  
  主语是 **NCCL**。
- *our target configurations reduce gradients in fp32.*  
  主语是 **our target configurations**。

不过第二句把 *configurations* 写成了“执行规约”的主体，读起来略显生硬。更自然、明确的写法是：

> **NCCL sees contiguous buffers ordered by rank; in the configurations we target, gradients are reduced in fp32.**

即：“NCCL 看到的是按 rank 排列的连续缓冲区；而在本文针对的配置中，梯度以 fp32 精度规约。”

### 我不理解这句话想强调什么？nccl和本文的不同？
**这句话想指出：FSDP2 的参数是“分开存、形状各异”的，但它原本调用的 NCCL collective 把输入当作“一整块连续数据”来处理；此外，本文的训练配置还要求梯度以 fp32 精度规约。** 两点合起来解释了原版 FSDP2 为什么要先打包梯度、再交给 collective。<alphaxiv-paper-citation paper="2610.38228" title="Layout mismatch" page="2" first="Its model view" last="reduce gradients in fp32">

所以重点不是说 **NCCL 和 TIDE 在做不同的数学任务**，而是它们处理数据的方式不同：

- FSDP2 的模型存储：多个独立参数，各自有形状，梯度也分散在各自的位置。
- 原版使用的 collective 路径：把输入视作按 rank 排好的连续缓冲区，再对其中对应元素做规约；本文所需的规约精度是 fp32。
- TIDE：让 collective 直接从各参数的位置取梯度、以 fp32 累加，并把结果放到目标分片位置，避免先把所有梯度打包成一整块。<alphaxiv-paper-citation paper="2610.38228" title="Gradient packing" page="3" first="Because ncclReduceScatter" last="before the reduce-scatter can begin">

换句话说，作者是在列出原版通信路径的两个“接口需求”：**连续、按 rank 排列的缓冲区**，以及**fp32 规约**。这两个需求与 FSDP2 原有的逐参数梯度存储方式不吻合，因而产生打包和转换开销；TIDE 的贡献是绕过这层整理，而不是改变“把各 rank 梯度规约成分片”这个目标。

### 如果让你重写这句话，你怎么写？
我会拆成两句，并把“谁要求什么”说清楚：

> **FSDP2 stores each parameter separately, but its standard NCCL collective path operates on a single contiguous buffer laid out rank by rank. In our target configurations, gradients must also be reduced with fp32 accumulation, so stock FSDP2 packs and converts them into an fp32 buffer before reduce-scatter.**<alphaxiv-paper-citation paper="2610.38228" title="Layout mismatch" page="3" first="The backward reduce-scatter" last="before the reduce-scatter can begin">

中文意思是：**FSDP2 把每个参数分开存，但它使用的标准 NCCL 通信路径把数据当成一整块、按 rank 排列的连续缓冲区来处理；而本文的目标配置还要求梯度用 fp32 累加。因此，原版 FSDP2 在 reduce-scatter 前要把梯度转换并打包进 fp32 缓冲区。**

这样写也避免让人误以为是“训练配置在执行规约”，或误以为作者修改了 NCCL 库。

### 我觉得这句话还是难以理解，把fsdp2/nccl现状和本文想做的事，杂糅在一句话里了

对，原句把**现有实现的两个特点**和**本文关注的精度要求**挤在一起了，读者不容易看出逻辑。我会拆成“现状”和“TIDE 要做什么”：

> **FSDP2 stores parameters as separate tensors, but its standard collective path packs them into contiguous buffers ordered by rank. For reduce-scatter, the configurations studied in this paper also require fp32 accumulation. TIDE replaces this path with collectives that read gradients directly from the per-parameter tensors, accumulate in fp32, and write results to their final locations.**<alphaxiv-paper-citation paper="2610.38228" title="Layout mismatch" page="3" first="The backward reduce-scatter" last="before the reduce-scatter can begin">

逻辑就是：**FSDP2 原先怎么存 → 原通信路径要求什么 → TIDE 改成什么。** 其中，“按 rank 排列的连续缓冲区”说的是原版 collective 路径的数据组织方式；“fp32 累加”则是本文目标配置的规约精度要求。这是两个不同的约束，不该用一句话糊在一起。

## HBM direction contention. Per byte served, remote service reads and switch-reduction reads slow co-running memorybound kernels 2.2–4× more than inbound copy-engine writes, depending on the clock regime (Section 2.4). 这句话什么意思

这句话的意思是：**当通信和一个依赖显存带宽的计算 kernel 同时运行时，通信若要从本地 HBM（GPU 显存）读数据，对计算的干扰通常比把数据写入本地 HBM 大。按每字节计算，前者造成的减速是后者的 2.2–4 倍；具体倍数随 GPU 时钟状态变化。**<alphaxiv-paper-citation paper="2610.38228" title="HBM direction tax" page="5" first="Even with an fp32" last="quote this range rather than a single factor.">

文中的两类流量是：

- **读（pull）**：GPU 为远端通信提供数据时，从本地显存读出数据；NVSwitch 做规约时，也要读取参与规约的值。
- **写（push）**：通过 copy engine 把收到的数据写入本地显存。

作者测量的是这些流量对**同时运行的显存密集型 kernel**造成的减速，不是说读操作传输速度慢 2.2–4 倍，也不是说所有通信都慢这么多。实验中，读流量每服务 100 GB/s，会让计算 kernel 慢约 5.2–5.9%；写流量则慢约 1.4–1.7%。<alphaxiv-paper-citation paper="2610.38228" title="HBM interference" page="5" first="Normalized by served" last="an HBM memory-bound victim">

这也解释了 TIDE-RS 为什么先用 copy engine 把较小的 bf16 梯度推到本地暂存区，再做局部求和：它希望减少对显存读取方向的压力；跨节点部分规约后的数据量也更小，从而减轻后续 NVSwitch 读取造成的干扰。

## 公式(1)想表达什么？

公式 (1) 想表达的是：**FSDP 通信和布局转换等“可挽回开销”，相对于有用计算所占的比例，大致随总参数量与每 token 激活参数量之比增大，随每张 GPU 每步处理的 token 数增大而减小。**<alphaxiv-paper-citation paper="2610.38228" title="Recoverable overhead" page="2" first="This overhead scales" last="sparse MoE routing">

公式写作：

$$
\text{可挽回的 FSDP 开销占比}
\propto
\frac{\Psi_{\text{total}}}{\Psi_{\text{active}}}
\cdot T_{\text{tok/gpu}}
$$

其中，$\Psi_{\text{total}}$ 是需要分片、通信的全部参数量；$\Psi_{\text{active}}$ 是每个 token 实际参与计算的参数量；$T_{\text{tok/gpu}}$ 是每张 GPU 每步处理的 token 数。

直觉是：**通信量大致跟“所有参数”有关，而有用计算量大致跟“实际激活的参数 × token 数”有关。** 所以，如果模型里很多参数每个 token 都不用（例如稀疏 MoE），却仍需对全部参数做 all-gather 和 reduce-scatter，那么通信开销相对计算就更突出。反过来，每张 GPU 一步处理更多 token 时，同样一份参数通信开销由更多计算分摊，占比就会下降。论文因此指出，强扩展、序列并行和稀疏 MoE 等情形会让 FSDP 开销更值得优化。

## 解释一下表1。
**表 1 比较的是几类 FSDP 通信方案：它们是否保留 FSDP2 的参数存储方式、是否省掉布局转换，以及为此占用多少 SM 和额外内存。** AG 是 all-gather（收集参数分片），RS 是 reduce-scatter（规约梯度并分片）；$NS$ 表示一整组未分片的 bf16 参数大小。<alphaxiv-paper-citation paper="2610.38228" title="Design comparison" page="2" first="Table 1: Design" last="in Sections 2.2 and 6.3.">

**逐行看：**

- **Preserves DTensor storage**：是否保留 FSDP2“每个参数独立存储、沿第 0 维分片”的方式。Stock FSDP2、SymmMem、PACE 和 TIDE 都保留；Flat-Buffer FSDP 则改用扁平或不等长的缓冲区组织参数。也就是说，Flat-Buffer 路线是通过改变存储布局来减少转换，TIDE 则试图不改 FSDP2 的存储约定。
- **AG direct landing**：all-gather 收到的分片，能否直接写到参数最终存储位置。Stock FSDP2 和 SymmMem 不行，仍需之后整理或拷贝；Flat-Buffer FSDP、PACE 和 TIDE 可以直接落位。TIDE 在混合精度情形下仍需保留 fp32 转 bf16 的转换。
- **RS input prep**：reduce-scatter 前，梯度要怎样准备。Stock FSDP2 和 SymmMem 要把梯度打包成完整的 fp32 输入缓冲区；Flat-Buffer FSDP 用融合的梯度计算或拷贝来避免这种打包；PACE 仍做 SM 上的暂存和转换；TIDE 直接读取各参数的梯度。TIDE 的 Slot-Reuse 模式会先把梯度复制到空出的 all-gather 槽位，但仍不需要打包成 rank-major 的完整梯度缓冲区。
- **AG/RS 的 SM budget**：通信过程会占用多少 SM 计算资源。这里的关键差别是，TIDE-AG 的搬运不使用 SM；TIDE-RS 只让少量、短时运行的 CTA 做局部求和和结果落位，而不是让通信 kernel 在整个网络传输期间常驻 SM。表里的 “/” 表示沿用所配置的 NCCL CTA 数；TIDE 的求和和落位 CTA 数可以调节。
- **Extra buffer footprint**：通信额外缓冲区的大致规模。表中 Stock FSDP2 和 SymmMem 是 $3NS$，PACE 是 $2NS$ 加环形缓冲区，TIDE 约为 $1.1NS$；Flat-Buffer FSDP 写作私有的 $\Theta(NS)$ 缓冲区。这里是大规模下的 bf16/fp32 缓冲区估算，不是模型的全部显存占用。<alphaxiv-paper-citation paper="2610.38228" title="Design comparison" page="2" first="Table 1: Design" last="in Sections 2.2 and 6.3.">

**表的核心结论不是“TIDE 每一项都完全不用缓冲区或 SM”，而是它在保留 FSDP2 参数存储的前提下，同时做到 AG 直接落位、RS 直接读参数梯度，并把通信占用的 SM 和额外缓冲区压低。** TIDE 仍有暂存空间，也会短暂使用 CTA；优势在于不再为布局转换准备整组打包缓冲区。

# 各章节详解

## 第2章
### 2.1

#### 2.1 的核心：模型存储方式和通信缓冲区的排列方式不一样

FSDP2 的模型侧按**参数分别存储**：每个参数都是独立的张量，并沿第 0 维切成多个 rank 的分片。可是它的集合通信通常把这些分片先拼成一个**按 rank 排列的扁平缓冲区**。因此，即使 all-gather 和 reduce-scatter 在数学上做的是标准集合通信，数据进出通信缓冲区时仍要重排、切片、补零或转换精度。TIDE 的思路是让集合通信直接按参数的最终存储位置读写，消掉这层布局转换。[Layout Mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

#### 先看符号：一个参数组如何切片

假设有 $N$ 个 rank。一个 FSDP2 参数组中有 $P$ 个参数；把第 $p$ 个参数看作形状为 $(D^p,K^p)$ 的矩阵，其中 $D^p$ 是第 0 维的长度，$K^p$ 是其余维度的乘积。参数沿第 0 维切分到各 rank；如果维度不能被 $N$ 整除，就需要按每 rank $R^p=\lceil D^p/N\rceil$ 行补齐。每个 rank 对参数 $p$ 的分片占 $s^p$ 字节；它在“把各参数分片拼在一起”的缓冲区中的起始偏移是 $o^p$；所有参数的分片合起来大小为 $S=\sum_p s^p$。[Layout Mismatch](https://www.alphaxiv.org/abs/2610.38228?page=3)

举个简化例子：有两个参数 $p_0,p_1$，四个 rank。每个 rank 都持有这两个参数各自的一份分片。关键在于：通信缓冲区可能按“rank 0 的 $p_0,p_1$，再 rank 1 的 $p_0,p_1$……”排列；而模型计算需要的是“参数 $p_0$ 的四份分片接起来”，以及“参数 $p_1$ 的四份分片接起来”。两种排列包含同样的数据，但内存位置不同。

#### 前向 all-gather：先按 rank 收齐，再按参数摆好

All-gather 的目标是让每个 rank 拿到参数组的完整参数。FSDP2 首先把本 rank 的 $P$ 份参数分片拼成一个大小为 $S$ 的发送缓冲区；通信完成后，结果仍是**rank-major**：rank $r$ 的参数 $p$ 分片位于偏移 $rS+o^p$。但模型计算要求参数 $p$ 是连续的完整张量，所以 rank $r$ 的那一片最终应放在：

$$
\operatorname{Landing}(p,r)=o^pN+r\,s^p.
$$

这里 $o^pN$ 是参数 $p$ 在完整参数组中的起始位置，$r\,s^p$ 是该参数中 rank $r$ 分片的位置。于是，FSDP2 需要在 all-gather 之后调用 `split_with_sizes_copy`，把 rank-major 缓冲区里的各片复制到参数各自的连续存储区。按论文的估算，这一步会产生 $2NS$ 字节的 HBM 流量：大致是把 $NS$ 字节的数据读出、再写到最终位置；转换期间，通信缓冲区和参数存储也都要占着内存。[All-Gather Layout](https://www.alphaxiv.org/abs/2610.38228?page=3)

所以，问题并不是 all-gather 没有把数据收齐，而是**通信完成后的排列还不是计算所需的排列**。

#### 反向 reduce-scatter：先把梯度打包，再做规约

反向时，每个 rank 上有参数的完整梯度 $G_p^{(u)}$。Reduce-scatter 要把各 rank 对梯度的贡献求和，并让每个 rank 最终获得自己负责行的结果。对参数 $p$，rank $r$ 要拿到的行区间是：

$$
I_{p,r}=[rR^p,(r+1)R^p).
$$

FSDP2 的参数梯度仍然是按参数独立存放的；但 reduce-scatter 接口希望输入是一整块按 rank-major 排列的连续缓冲区。论文讨论的目标配置还要求在 fp32 中规约。于是，FSDP2 在通信前用 `torch._chunk_cat` 对每个参数的梯度做切片、必要的补零、从 bf16 转为 fp32，并把结果打包进一个临时的全组缓冲区。[Reduce-Scatter Layout](https://www.alphaxiv.org/abs/2610.38228?page=3)

如果梯度是 bf16，设 $S_{\text{grad}}$ 是一个 rank 上所有参数分片的 bf16 总大小，那么这个临时 fp32 打包缓冲区的大小为：

$$
B_{\text{pack}}=\frac{4}{b_{\text{grad}}}N S_{\text{grad}}
=2N S_{\text{grad}}
\quad\text{当 }b_{\text{grad}}=2.
$$

直观上，$N$ 表示打包时要安排来自各 rank 的梯度片段，系数 $2$ 则来自 fp32 每元素 4 字节、bf16 每元素 2 字节。注意，这个临时缓冲区不是 reduce-scatter 的最终输出，而是为了让输入满足通信接口布局和 fp32 规约要求而额外创建的。

#### 为什么作者说这属于“集合通信问题”

两个转换方向正好对应通信的两端：

- **All-gather 后**：通信结果按 rank 排列，模型希望按参数排列。
- **Reduce-scatter 前**：模型梯度按参数分别存放，通信希望拿到 rank-major 的连续输入。

照常规做法，通信和布局转换是两步：先用常规布局完成通信，再用 SM 上的内核搬运或打包数据。TIDE 的观察是，集合通信本身知道每个数据片段来自哪个 rank、属于哪个参数、最终应写到哪里；因此可以把地址映射直接融入通信过程，避免先生成一种中间布局、再重新整理。[Design Principle](https://www.alphaxiv.org/abs/2610.38228?page=3)

一句话概括 2.1：**FSDP2 的模型存储是 parameter-major，传统 collective 缓冲区是 rank-major；复制和打包是在弥合这两个布局之间的差异。** 这部分指出的正是 TIDE 要消除的额外数据搬运和临时缓冲区。

#### Landing函数是什么意思？

这里的 **Landing（落点）函数**是作者给某个数据片段计算“最终应该写到哪”的地址公式，不是一个执行搬运的函数。

在 all-gather 中，参数 $p$ 的 rank $r$ 分片先出现在 rank-major 缓冲区；模型实际需要的是把它放进参数 $p$ 完整张量中、属于 rank $r$ 的那段位置。论文定义：

$$
\operatorname{Landing}(p,r)=o^pN+r\,s^p.
$$

其中 $o^p$ 是参数 $p$ 在每个 rank 分片拼接缓冲区中的偏移，乘以 $N$ 后得到它在完整参数存储中的起始位置；$r\,s^p$ 则是 rank $r$ 分片在该参数内部的偏移。

例如，参数 $p$ 的分片大小为 $s^p=100$ 字节，参数在完整存储中的起始位置为 $o^pN=400$ 字节，那么 rank 2 的分片落点就是 $400+2\times100=600$ 字节。TIDE-AG 会直接把分片写到这个落点，避免 all-gather 结束后再把数据从临时缓冲区复制过去。[All-Gather Layout](https://www.alphaxiv.org/abs/2610.38228?page=3)

### 2.2 的核心：通信 kernel 即使只占少量 GPU 资源，也可能让 GEMM 多跑一轮

本节讨论的是 **SM wave quantization（SM 波次量化）**：GPU 上的 GEMM 常按一批批线程块（CTA）执行；如果通信 kernel 占住了 GEMM 本来要用的少数执行位置，哪怕只挤掉几个 CTA，也可能迫使 GEMM 多执行一个完整波次，造成远大于“被占资源比例”的延迟。[SM Wave Quantization](https://www.alphaxiv.org/abs/2610.38228?page=3)

#### 先弄清几个概念

- **SM** 是 GPU 上执行线程块的处理单元。
- **CTA** 是一组协作执行的线程块。论文中的 GEMM 以 **4-CTA cluster** 为单位调度：四个 CTA 要作为一个集群一起驻留。
- 受每个 CTA 的共享内存和寄存器需求限制，SM 能同时驻留的 CTA 数量有限。因此，硬件可同时容纳的 4-CTA cluster 数量也有限。论文把一个 GEMM 可用的这种集群位置称为 **slot**。
- 一个 GEMM 的 CTA 全部跑完当前批次后，再跑下一批；每一批就是一个 **wave（波次）**。

通信 kernel 如果也需要 SM，并且占了某个 slot，GEMM 可用的位置就会减少。此时原本刚好能在一波里跑完的 GEMM，可能有一些 CTA 被挤到第二波。耗时因此不只是略微增加，而是多出了一整波 GEMM 的执行时间。作者用一个一阶模型概括这种关系：

$$
T_{\text{gemm}}
\approx
\left\lceil
\frac{n_{\text{gemm}}}{n_{\text{slot}}-n_{\text{blk}}}
\right\rceil
T_{\text{wave}},
$$

其中 $n_{\text{gemm}}$ 是 GEMM 需要的 cluster 数，$n_{\text{slot}}$ 是可用 slot 数，$n_{\text{blk}}$ 是被通信 CTA 挡住的 slot 数，$T_{\text{wave}}$ 是 GEMM 单波耗时。这个公式是解释机制的简化模型；关键在于分母减少时，向上取整可能突然多出一个波次。[SM Wave Quantization](https://www.alphaxiv.org/abs/2610.38228?page=3)

#### 论文的具体例子：少量通信 CTA 挤出第二波

作者拿一个形状为 $256\times8192\times8192$ 的小 $M$ GEMM 作例子。它有 128 个 CTA，按每个 4-CTA cluster 调度，共 32 个 cluster。由于每个 CTA 使用约 213 KB 共享内存、255 个寄存器/线程，GPU 能容纳 33 个这样的 cluster slot：32 个给 GEMM，只有 1 个空余。换句话说，GEMM 单独执行时刚好一波完成，而且几乎没有冗余空间。[SM Wave Quantization](https://www.alphaxiv.org/abs/2610.38228?page=3)

与它同时运行的默认 NCCL reduce-scatter 有 16 个 CTA，也按 4 个一组形成 4 个 cluster。它们除了占用唯一空闲的 slot，还占了 3 个 GEMM slot，于是 GEMM 有 12 个 CTA 被挤到第二波。论文报告，这种情况下 GEMM 慢了 **69%**。将 NCCL 限制到 8 个 CTA 并没有解决问题，慢 **67.8%**；把 cluster size 改为 1 后，这些 CTA 才能避开 GEMM 的 cluster slot，GEMM 慢幅降到 **6.3%**，但 reduce-scatter 耗时约 **13 ms**，差不多是 TIDE 的两倍。[SM Wave Quantization](https://www.alphaxiv.org/abs/2610.38228?page=3)

这说明只看通信 kernel 有多少个 CTA，或者它占了多少 SM，并不足以判断干扰大小。**CTA 是否占到了 GEMM 必须使用的 cluster slot**，以及它们在那儿停留多久，都会影响结果。

#### 为什么“驻留多久”也很重要

有些 NCCL reduce-scatter kernel 会在整个数据传输期间一直驻留在 GPU 上，等待或轮询通信进度。即使它们只挡住少数 slot，只要驻留时间长，和它重叠的 GEMM 就经常会撞上这些被占位置。作者用探针验证了这个机制：默认 NCCL 的 4 个通信 cluster 会让 12 个 GEMM CTA 被推迟；这个现象出现在 **64%** 的探针窗口中。[SM Probe](https://www.alphaxiv.org/abs/2610.38228?page=4)

TIDE 的 reduce-scatter 也会用 SM，但用途不同：主要是短暂的本地 fp32 累加和结果落地，而不是用 SM 持续搬运、等待网络。训练配置下，TIDE 有 16 个 sum CTA 和 4 个 landing CTA；这些 CTA 通常只运行约 **0.2–0.4 ms**，约占 reduce-scatter 时间的三分之一。它们对这个单波 GEMM 的减速低于 **5%**。[TIDE CTA Lifetime](https://www.alphaxiv.org/abs/2610.38228?page=4)

#### 对称内存方案为何仍会影响计算

论文还指出，FSDP2+SymmMem 的 reduce-scatter CTA 长时间驻留，但它们多数落在 GEMM cluster slot 之外，因此几乎不挤出 GEMM CTA。可是 GEMM 仍然会慢约 **11%**。作者将这部分归因于 HBM（显存）访问方向带来的干扰：即便通信没有把 GEMM 挤进第二波，通信读写也可能和 GEMM 争用显存带宽。[SM Probe](https://www.alphaxiv.org/abs/2610.38228?page=4)

因此，本节揭示的 SM 波次问题，与显存带宽干扰是两个不同来源：**波次量化看通信 CTA 是否占了 GEMM 的调度位置；显存干扰看通信和计算是否争用 HBM。** 论文在 2.4 节进一步分析了后者。[HBM Direction Tax](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### 这一节想支撑的设计结论

降低通信 CTA 数量确实可能避免 GEMM 多跑一波，但往往会拖慢通信本身。TIDE 的做法不是单纯“把 NCCL CTA 调小”，而是把数据搬运和网络等待尽量交给 copy engine、RDMA 和 NVSwitch；SM 只做短时间的累加与落地。这样既减少了长时间占用 GEMM slot 的通信工作，也尽量避免为了护住计算而把 reduce-scatter 限得很慢。作者报告，TIDE 的训练配置在示例中把单波 GEMM 减速控制在约 **3%**，同时 reduce-scatter 耗时为 **6.96 ms**；相比之下，把 NCCL 限制到最多 4 个 CTA 虽然减速约 **2.7%**，但 reduce-scatter 要 **26.35 ms**。[Communication Tradeoff](https://www.alphaxiv.org/abs/2610.38228?page=15)

#### 我没有看懂Tgemm公式

这条公式是在估算：**GEMM 的 CTA 集群需要分几波才能跑完**。

$$
T_{\text{gemm}}
\approx
\left\lceil
\frac{n_{\text{gemm}}}{n_{\text{slot}}-n_{\text{blk}}}
\right\rceil
T_{\text{wave}}
$$

把它拆开看：

- $n_{\text{gemm}}$：GEMM 总共需要多少个 cluster。
- $n_{\text{slot}}$：GPU 最多能同时容纳多少个这种 cluster。
- $n_{\text{blk}}$：通信 kernel 占掉了多少个 cluster 位置。
- $T_{\text{wave}}$：GEMM 跑完一波所需的时间。
- $\lceil x\rceil$：**向上取整**，表示即使最后只剩一点工作，也得另开一波。

所以，$n_{\text{slot}}-n_{\text{blk}}$ 就是通信 kernel 占位后，GEMM 每波还能用的 cluster 数；用总需求除以它，再向上取整，就得到大约要跑几波。[Wave Model](https://www.alphaxiv.org/abs/2610.38228?page=3)

用论文的例子算一遍：

- GEMM 要 $32$ 个 cluster：$n_{\text{gemm}}=32$。
- GPU 能容纳 $33$ 个 cluster：$n_{\text{slot}}=33$。
- 默认 NCCL reduce-scatter 的 $4$ 个 cluster 占了 $4$ 个位置：$n_{\text{blk}}=4$。

于是 GEMM 每波可用位置是 $33-4=29$ 个：

$$
\left\lceil\frac{32}{29}\right\rceil
=\lceil1.10\rceil
=2.
$$

也就是说，GEMM 原本可以一波跑完，现在要分两波。独自运行时没有通信占位：

$$
\left\lceil\frac{32}{33}\right\rceil=1.
$$

**关键就在向上取整：**可用位置从 $33$ 降到 $29$，看起来只少了一小部分，但需求从“一波装得下”变成了“装不下”，波次数就从 $1$ 跳到 $2$。论文测到这个例子里有 $12$ 个 GEMM CTA 被推迟到第二波，GEMM 慢了 $69\%$。[GEMM Displacement](https://www.alphaxiv.org/abs/2610.38228?page=3)

这里的公式是**一阶近似模型**，重点是说明“多占几个 slot，可能触发额外一波”这个突变；实际第二波不一定和第一波一样满，所以不能把它当作精确延迟预测。

### 2.3 节

2.3 节分析了一个看似简单的办法：把各 GPU 的梯度放进 **NVSwitch 对称内存窗口**，让 NVSwitch 先在节点内求和；作者指出，这个办法要么损失 fp32 精度，要么需要很大的 fp32 缓冲区。[Symmetric Input Windows](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### 这个想法为什么有吸引力？

一台节点里有 $L=8$ 张 GPU。对某个梯度元素来说，每张 GPU 都有一份本地梯度；reduce-scatter 最终需要把这些贡献加起来。NVSwitch 支持 `multimem.ld_reduce`，可以利用交换网络做节点内归约。因此，一个自然的设想是：把 8 份梯度放到一个所有 GPU 都能访问的对称窗口里，让一个很小的 kernel 发起归约，而不是让常驻的通信 kernel 用 SM 处理整个传输。

难点在于，节点内的 8 份求和只是**两级归约的第一步**。在多节点训练中，每个节点还要把自己的部分和发送到其他节点，做最终的跨节点求和。中间部分和必须保留足够精度，否则节点内一旦舍入，后续跨节点归约无法恢复丢掉的信息。

#### 方案一：窗口用 bf16，省内存但中间结果会变窄

如果对称窗口用 bf16，输入梯度可以直接放进去，空间较省。但论文指出，`acc::f32.bf16x2` 虽然会用 fp32 累加，**返回的结果仍是 bf16x2**。这意味着本节点完成 8 份梯度的求和后，节点部分和在发往其他节点之前就被舍入成 bf16。随着节点数 $M$ 增多，较小的贡献可能在这一步或后续累加中丢失，因而不能满足作者希望保留的 fp32 归约语义。<alphaxiv-paper-citation paper="2610.38228" title="bf16 Window" page="5" first="(1) A bf16 window" last="as 𝑀 grows.">

关键区别是：

> “用 fp32 累加”不等于“把 fp32 结果保留下来”。

如果操作把累加结果以 bf16 格式写回，那么后续节点拿到的已经是低精度部分和。

#### 方案二：窗口用 fp32，精度保住了，但代价太大

改用 fp32 窗口可以避免上述中间舍入问题，但每个梯度元素占用的空间是 bf16 的两倍。按论文的记法，一个完整未分片的 bf16 参数组大小是 $NS$；因此对称 fp32 窗口需要约 $2NS$ 的持久空间。这个分配会长期占着内存，而且要让梯度数据进入这个窗口，还得二选一：

1. 修改每个产生梯度的计算 kernel，让它直接把结果写进 fp32 窗口；或
2. 额外跑一个 SM kernel，把 bf16 梯度转换、打包到 fp32 窗口。

第一种会牵涉梯度生成路径，第二种又引入了额外的读写、SM 工作和缓冲区；这会重新带回 TIDE 正想消除的部分成本。[fp32 Window](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### TIDE 怎么避开这个两难？

TIDE 不为整个参数组长期保留完整 fp32 输入窗口。它直接读取 FSDP2 已有的 bf16 梯度，**分块**把梯度推入有限大小的临时 staging 区，再由短暂运行的 TMA CTA 在节点内把这些贡献累加成 fp32 部分和。之后跨节点传输的是 fp32 部分和，最终由目的节点的 NVSwitch 做 fp32 归约。这样，bf16 用于传输节点内的原始梯度，fp32 用于保留求和后的部分和；精度和缓冲区大小不必靠一个覆盖全组的 fp32 窗口来兼顾。[TIDE Alternative](https://www.alphaxiv.org/abs/2610.38228?page=5)

所以，2.3 节的结论不是“对称内存不能做归约”，而是：**直接把原始 bf16 梯度塞进对称窗口做归约，不符合这项工作要求的 fp32 中间结果语义；换成 fp32 窗口虽然能保精度，却会带来很大的持久内存或额外打包开销。**

### 讲解2.4节
2.4 节的核心发现是：**在相同数据量下，从别的 GPU“拉取”数据，比把数据“推送”到别的 GPU 更容易拖慢正在运行的计算。**作者把这种按流量方向不同而产生的显存干扰称为 **HBM direction tax**。这解释了 TIDE-RS 为什么选择先用 copy engine 推送 bf16 梯度、在本地累加，再跨节点传 fp32 部分和。[HBM Direction Tax](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### “拉取”和“推送”分别指什么？

可以把一张 GPU 想成显存的“服务端”：

- **Pull（拉取）**：GPU 上的某个执行单元读取另一张 GPU 上的数据。目标 GPU 的 HBM 要响应这些远端读取请求。
- **Push（推送）**：数据从一张 GPU 写入另一张 GPU 的内存。目标 GPU 收到的是写入数据。

论文比较了两种发起者——SM 和 copy engine——分别做 pull、push 时，对目标 GPU 上一个显存密集型计算 kernel 的影响。实验中，GPU 1–7 向 GPU 0 发起流量，GPU 0 同时运行一个 256 MiB 的显存密集型任务；表中的 slowdown 是该任务在通信期间比通信前后基准慢多少。[Traffic Experiment](https://www.alphaxiv.org/abs/2610.38228?page=5)

| 通信方式 | 服务带宽 | 受害 kernel 变慢 |
|---|---:|---:|
| SM 发起 pull | 788 GB/s | 46.7% |
| Copy engine 发起 pull | 838 GB/s | 43.9% |
| SM 发起 push | 721 GB/s | 12.1% |
| Copy engine 发起 push | 798 GB/s | 11.0% |

**注意不能只比较 slowdown 原始百分比**：四种方式提供的带宽并不相同。论文还按实际服务带宽归一化。按每 100 GB/s 计算，pull 让受害任务慢约 **5.2–5.9%**，push 则约 **1.4–1.7%**。因此，同等服务字节数的 pull，大约比 push 贵 **2.2–4 倍**，具体比例随 GPU 时钟条件变化。[Normalized Interference](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### 为什么 pull 的干扰更重？

论文将差异归因于 HBM 服务请求的方式：**pull 会让目标 GPU 的 HBM 处理远端服务读取；push 则是入站写入**。作者观察到，push 写入可以在写回 DRAM 之前合并，而 pull 读取会以交错的方式被服务，降低 DRAM 服务效率。因此两种方向即使涉及相近的数据量，也不一定造成相同的计算干扰。DRAM 计数器没有显示额外的数据字节，这与“效率变化而非总字节增多”的解释一致。[HBM Mechanism](https://www.alphaxiv.org/abs/2610.38228?page=5)

作者也用两个对照来检查这个解释：

- 把受害任务换成能驻留在 L2 的小任务后，减速最多 **3.4%**，远小于显存密集型任务；这说明主要问题是 HBM 竞争，而不是简单的 L2 缓存被挤掉。
- 一个实际的 2-CTA NVSwitch switch-reduction collective 让同一受害任务慢 **27%**，而 TIDE-RS 只慢 **2.6%**。[Interference Checks](https://www.alphaxiv.org/abs/2610.38228?page=5)

#### 这个结果如何影响 TIDE-RS 的设计？

TIDE-RS 把 reduce-scatter 拆成节点内和节点间两个阶段：

1. **节点内：用 copy engine 推送 bf16 梯度。** 每个梯度元素在本节点有 $L=8$ 份贡献。copy engine 把其他本地 GPU 的 bf16 梯度推到负责该输出分片的 GPU；负责 GPU 自己的梯度则直接读取。选择 push，一方面 bf16 比 fp32 占用的传输字节少，另一方面 push 的 HBM 干扰比 pull 轻。
2. **本地累加：用短暂的 TMA CTA 把 8 份贡献加成 fp32 部分和。** 每个元素的 8 份 bf16 输入共 16 字节，累加后只需一个 4 字节的 fp32 部分和。
3. **节点间：传输 fp32 部分和，再用目的节点的 NVSwitch 做 fp32 归约。** 因为跨节点传输的是已经把 8 份本地贡献合并后的结果，而不是 8 份原始 bf16 值，跨节点阶段的数据量按元素从 16 字节降到 4 字节，也就是 **减少为四分之一**。这样需要经过 switch-reduction 读取的流量也更少。[TIDE-RS Design](https://www.alphaxiv.org/abs/2610.38228?page=5)

所以，2.4 节不只是说“push 比 pull 快”，而是强调：**要减少通信对训练计算的影响，数据移动方向和归约层级都重要。**TIDE 让低干扰的 push 承担节点内原始梯度搬运，先在本地压缩成 fp32 部分和，再把更少的数据送入跨节点归约。