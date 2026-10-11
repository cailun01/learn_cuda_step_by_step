https://allenai.org/papers/olmocore3

# 1
第1章讲的是**为什么密集训练假设在 MoE 上失效**。这是全文的引言章节，建立了整篇报告的问题动机：稀疏路由打破了密集训练中“存储参数”和“有用计算”同步增长的关系，导致传统为密集模型设计的基础设施在 MoE 上效率低下。

以下是第1章的核心内容：

### 1. MoE：稀疏激活（1.1）

MoE 将**总参数**和**活跃参数**分离：
- 稠密 Transformer 块中，每个 token 由同一个 FFN 处理。增大 FFN 同时增加容量和每个 token 的计算。
- MoE 用**专家池**（多个独立参数化的 FFN）替换单个 FFN。一个小的学习路由器（gate）为每个 token 选择 top-K 个专家。
- 每个 token 只激活少数专家：router 给 N 个专家打分，选 top-K，runtime 把 token 向量 dispatch 到选中的专家，每个专家应用其 FFN，router 提供组合权重，combine 把专家输出加权求和并恢复到原始序列位置。

**参数核算**：
- \(P_{\text{total}} = P_{\text{always}} + NP_{\text{expert}}\)
- \(P_{\text{active}} = P_{\text{always}} + KP_{\text{expert}}\)
- 专家激活比 \(\alpha_E = K/N\)
- 参数激活比 \(\alpha_P = P_{\text{active}}/P_{\text{total}}\)

对于 N=128、K=4 的例子，一个 token 使用 **3.125% 的路由专家**——不是整个模型的 3.125%，因为 always-active 路径仍然参与。

**关键趋势**：模型变得更大、更稀疏。近期高容量 MoE 的设计趋势是总专家容量增长快于活跃参数。例如 DeepSeek-V3 到 DeepSeek-V4-Pro，Qwen3-235B-A22B 到 Qwen3.5-397B-A17B。

**缩放规律**：Clark et al. (2022) 表明总参数和每 token 计算形成不同的缩放轴。细粒度 MoE 的拟合缩放律预测，在相同训练 FLOP 预算下，计算最优 MoE 配置达到比稠密 Transformer 更低的验证损失，且预测优势随预算增大而扩大。但更多稀疏性不自动更好：最佳稀疏水平取决于总参数和训练计算等约束。

### 2. 更低 FLOPs 不保证更低墙钟时间（1.2）

**有用模型 FLOPs 只计算算术，遗漏了训练 MoE 所需的大量工作**。训练系统还必须移动权重和 token 激活、同步 rank、吸收负载不均衡。这些成本决定实际需要多少 GPU 小时。

比较 MoE 和稠密训练达到相同目标所需的 GPU 小时：
\[
\rho_H \equiv \frac{H_{\text{MoE}}}{H_{\text{dense}}} = \frac{F_{\text{MoE}}}{F_{\text{dense}}} \cdot \frac{R_{\text{dense}}}{R_{\text{MoE}}}
\]
- 第一个因子捕捉算法效率：更小的 \(F_{\text{MoE}}/F_{\text{dense}}\) 意味着达到目标需要更少有用 FLOPs。
- 第二个因子捕捉吞吐量惩罚：当 MoE 维持更低的有用 FLOP 吞吐量时，\(R_{\text{dense}}/R_{\text{MoE}} > 1\)。**这个惩罚可以抹掉算法收益**。

**等 FLOPs 可能需要更多 HBM 流量**：与等活跃计算的稠密 FFN 相比，MoE 从 HBM 读取更多权重，每个权重被更少 token 重用。物化的 top-K 路由还给 grouped GEMM 每个原始 token K 个输入行和 K 个最终输出行。Figure 2 显示，即使在小 batch 下，额外字节也会降低 MoE 的建模上限，甚至在添加路由或通信时间之前。

**两个早期开发基线观察到低实现吞吐量**：
- 一个使用 Megatron-LM 中的直接 MoE 配置。
- 另一个使用 Olmo-core 的 legacy MoE 路径，继承了为稠密 Olmo 3 训练的 FSDP。

**受控八层实验复现 Olmo 侧减速**：Figure 4 保持 top-K 和活跃大小几乎固定，增加总路由专家容量。legacy FSDP 路径在总容量增长时损失吞吐量，即使每 token 有用专家算术几乎不变。新的 DDP+EP 路径在相同容量范围内保持大部分稠密吞吐量。**仅活跃 FLOP 核算不能预测该差异**。

### 3. 稀疏路由打破密集训练假设（1.3）

训练成本包括有用模型工作和系统开销：
\[
T_{\text{step}} = T_{\text{model}} + T_{\text{tax}}
\]
- \(T_{\text{model}}\) 是规定前向和反向工作在硬件峰值下的理想参考时间。
- \(T_{\text{tax}}\) 是剩余时间，包括低于峰值的执行和暴露的开销。

**容量税（1.3.1）**：
- 稠密模型中 \(P_{\text{active}} = P_{\text{total}}\)：增加参数同时增加每个 token 的前向和反向算术，以及必须存储、归约、更新的参数、梯度和优化器缓冲区。税不消失，但与有用模型计算同步增长。
- MoE 中两者不再一起增长。稀疏路由让总专家容量增长，而每个 token 继续只执行选中的专家。
- **容量-活跃差距**：\(\Gamma_{\text{capacity}} \equiv P_{\text{total}}/P_{\text{active}} = 1/\alpha_P\)。稠密模型 \(\Gamma_{\text{capacity}} = 1\)。MoE 可以增长。
- **容量税**是继续跟随参数容量的具体成本：权重和梯度存储、优化器状态、一些同步。它们增长而没有匹配的有用每 token 计算增长。
- **全量重分片 FSDP 比稀疏 MoE 更适合稠密模型**：在比较中使用的全量重分片 regime 下，FSDP 在每个 wrapped unit 计算前 all-gather 完整权重，计算后释放。对于稠密模型，物化的参数支持每个 token 的有用计算。对于 MoE，每个 microbatch 物化 wrapped MoE unit 的参数分片，根据其存储的专家容量，而有用专家算术只跟随 token-专家分配数。随着 \(P_{\text{total}}/P_{\text{active}}\) 增长，权重移动可以增长而没有有用模型工作的比例增长。
- **Olmo 对 MoE 使用 DDP 加模型并行**：EP 分片路由专家，PP 分配不同层到不同 stage。EP 和 PP 首先使每个 rank 的模型分区足够小以容纳；DDP 然后同步该本地分区的副本。分布式优化器分片更大的 FP32 主权重和优化器状态，而计算权重在整个累积窗口内保持静态，每个优化器步刷新一次。

**运行时税（1.3.2）**：
- 对于固定 batch 形状，稠密 FFN 执行可预测的大规则操作序列。路由 MoE 层必须首先决定哪些专家处理每个 token，然后安排和移动 token 行到那些专家，执行选中的专家，恢复和组合其输出。**这些工作在每路由层和每 microbatch 重复**。
- 额外时间以几种形式出现：路由需要决策、计数和簿记；dispatch 和 combine 增加内存移动、排列，以及专家分布时的通信；专家计算在路由 batch 小或不均匀时可能变得低效；动态形状和负载不均衡还可能引入临时缓冲区、额外内核启动、CPU 开销、同步和通信-计算竞争。
- **运行时税**不是仅由模型大小解释的：两个名义模型 FLOP 相似的 batch 可以因为路由不同和执行 runtime 不同而花不同时间。

**端到端优化（1.3.3）**：
- EP 降低每个 rank 存储和同步的专家容量，但引入 token 流量。
- 重计算降低激活内存，代价是重复模型工作。
- 降低精度可以加速矩阵乘法和减少通信量，但增加转换工作并可能暴露启动开销。其数值配方也重要：使用 round-ceiling 缩放，MXFP8 在测量的检查点分支 continuation 中紧密跟随 BF16 的损失和梯度范数轨迹。
- **重叠通信与计算只在它对并发内核造成的拖慢小于它隐藏的通信时间时才缩短步骤**。
- 因此，报告通过**完整步骤时间和吞吐量**评估组件变化，而非孤立内核或 collective 加速。孤立内核或 collective 加速不足以建立该效果。

### 4. 容量和运行时成本

- **容量税跟随总参数容量；运行时税跟随稀疏路由和执行**。
- **MoE 的 FLOP 优势只有在训练系统同时控制两者时才变成墙钟优势**。

### 总结

第1章的核心是：**稀疏路由打破了密集训练假设**。MoE 将总参数和活跃参数分离，但训练成本不仅取决于活跃计算，还取决于字节移动、内存占用、内核启动等跟随**总参数容量**的成本（容量税），以及路由、dispatch/combine、动态形状、负载不均衡等跟随**稀疏执行**的成本（运行时税）。传统为稠密模型设计的 FSDP 路径在 MoE 上效率低下，因为它在每个 microbatch 重复物化权重，而有用专家计算只跟随激活专家。Olmo-core 用 DDP+EP+PP+分布式优化器替代，目标是在控制两种税的同时，让更少的有用 FLOPs 也意味着更少的墙钟时间。MoE 的 FLOP 优势只有在训练系统同时控制容量税和运行时税时才能转化为墙钟优势。

# 2
第2章讲的是 **Olmo-core DDP 训练栈**，是整个报告的总起章节。它介绍了 Olmo-core 中用于 MoE 训练的完整系统，说明了为什么需要一个新的训练栈，以及这个栈由哪些子系统组成。

以下是第2章的核心内容：

### 1. 背景：稀疏路由打破密集训练假设

稠密 Olmo 预训练使用 FSDP 路径（Team Olmo et al., 2025）。但稀疏路由在训练步骤中增加了大量工作：
- **数据移动**：token 行需要被 dispatch 到专家所在 rank，再 combine 回来。
- **不规则专家矩阵乘法**：每个专家分到的 token 行数不同，形成参差不齐的 GEMM。
- **动态形状**：路由计数是数据依赖的，每个 microbatch 都可能变化。
- **CPU 启动工作**：路由元数据、计数、排列、专家通信调度等产生大量短内核。

这些开销使得基于 FSDP 的旧路径在总专家容量增长时吞吐量下降（Figure 4）。因此 Olmo-core 设计了一个**以 DDP 为中心、专为 MoE 构建的独立训练路径**。

### 2. Olmo-core DDP 训练栈的组成

Figure 5 展示了栈的分层结构：

- **配置和训练模块编排**（绿色/紫色）：位于 MoE 模型、并行运行时和支持系统之上。
- **MoE 模型**（黄色）：包含路由、专家、共享专家等。
- **并行运行时**（蓝色）：DDP、EP、PP、分布式优化器等。
- **支持系统**（橙色）：MXFP8、检查点、重计算等。
- **底层库、内核、通信系统和硬件互连**（灰色）：
  - PyTorch 基础
  - 自定义 CUDA、C++、Triton 内核
  - NCCL 和 NVSHMEM 通信
  - CUTLASS grouped GEMM
  - NVLink（节点内）、InfiniBand（节点间）、PCIe（GPU-主机）
  - IBGDA 让 GPU 直接发起 InfiniBand 传输

**设计原则**：不能只看孤立内核的速度。如果快速内核需要额外排列、设备到主机同步，或在其他地方留下启动间隙，它就不够。**token 布局与通信和专家计算一起设计**，低精度格式与激活存储和传输集成，而非只应用于孤立 GEMM。

### 3. 核心机制

- **DDP 提供同步基础**：rank-local 模型分区在整个累积窗口内常驻，梯度同步和优化器更新在全局步边界一次完成。
- **EP 划分专家容量**：将路由专家池分片到现有 DP rank，只把选中的 token 行 dispatch 到持有其专家的 rank。
- **PP 划分层**：当单个 rank 无法容纳所有层时，把层范围分配给不同 stage。
- **分布式优化器**：分片 FP32 主权重和优化器状态。
- **Rowwise EP + NVSHMEM**：将每个 token 行直接写入目标专家的缓冲区，避免块打包和主机 split list。
- **设备驻留路由元数据**：路由计数、目标 rank、行索引全部保留在 GPU 上，消除每 microbatch 的设备到主机同步。
- **设备调度 grouped GEMM**：使用 GPU 侧累积偏移，避免把专家计数传回主机。
- **MXFP8**：加速大 GEMM、缩小保存激活和专家通信 payload。
- **拓扑无关检查点**：检查点独立于并行布局，允许在不同拓扑上恢复。
- **激活重计算**：以计算换内存，支持更大模型。

### 4. 规模与性能

- **训练配置范围**：从 **129 亿总参数**（Tiny，16 GPU）到 **1.2 万亿总参数**（Ultra，512 GPU）。
- **实验性容量测试**：可选 DeepEP v2 后端扩展到 **2.38 万亿总参数**（短九步运行，非持续吞吐或 time-to-quality 结果）。
- **Headline 吞吐量**：
  - Tiny: 903 TFLOP/s/GPU (40.1% MFU)
  - Small: 841 TFLOP/s/GPU (37.4% MFU)
  - Medium: 843–855 TFLOP/s/GPU (37.5–38.0% MFU)
  - Large: 768 TFLOP/s/GPU (34.1% MFU)
  - Ultra: 858 TFLOP/s/GPU (38.1% MFU)
- MFU 使用 B300 稠密 BF16 峰值 **2,250 TFLOP/s/GPU**，**MXFP8 也使用相同分母**，因此是 BF16 参考，不是 FP8 峰值利用率。
- 这些 headline 值使用**随机路由**作为系统参考，**不是受控缩放曲线或 time-to-quality 比较**。

### 5. 主要发现预告

报告在第2章末尾预告了几个关键发现：
- **Token Gerrymandering**：MoE 路由器学会黑掉负载均衡损失，标量下降的同时实际负载不均衡加剧。
- **Overlap 不是免费的**：重叠通信与计算可能拖慢并发内核，超过隐藏的时间。
- **容量税和运行时税**：稀疏路由打破密集训练假设，训练系统必须同时控制两者，MoE 的 FLOP 优势才能转化为墙钟时间优势。

### 6. 报告结构

- **Part II（第3–7章）**：模型放置、DDP 同步、EP、PP 及其物理网络映射。
- **Part III（第8–13章）**：无同步执行、grouped GEMM、路由、MXFP8、检查点转换、重计算。
- **Part IV（第14–24章）**：生产吞吐量、未采纳的优化尝试、训练配方发现（学习率、upcycling、共享专家、合并规则）、后训练映射、相关系统比较和结论。

### 总结

第2章的核心是：**Olmo-core DDP 训练栈是为 MoE 重新设计的完整训练系统**。它用 DDP 替代 FSDP 作为数据并行基础，叠加 EP、PP、分布式优化器、rowwise EP、设备驻留路由元数据、设备调度 grouped GEMM、MXFP8、拓扑无关检查点和激活重计算。该栈支持从 129 亿到 1.2 万亿总参数的训练配置（实验性扩展到 2.38 万亿），在 NVL8 B300 节点上达到 858 TFLOP/s/GPU（1.2 万亿参数，MXFP8 + per-layer recompute）。设计原则是**不能只看孤立内核速度，token 布局、通信、专家计算和低精度格式必须一起设计**。

# 3
第3章讲的是**并行化方法如何划分不同的工作和存储**。这是第二部分“并行化”的总起章节，为后续第4章（DDP）、第5章（EP）、第6章（PP）和第7章（硬件映射）建立概念框架。

以下是第3章的核心内容：

### 1. 核心问题：每种并行方法划分什么、一个 rank 在计算期间保留什么、rank 何时通信

Table 3 总结了各并行方法的职责：

| 方法 | 划分什么 | 一个 rank 计算期间保留什么 | rank 何时通信 |
|---|---|---|---|
| **DDP** | DP rank 间的输入样本 | rank-local 模型分区的完整副本 | 每个优化器更新前同步累积梯度 |
| **分布式优化器** | 副本组内的 FP32 主权重和优化器状态 | 计算权重和本地优化器分片 | 每优化器步一次梯度接收、本地分片更新、计算权重重建 |
| **FSDP / HSDP** | 持久训练状态（参数、梯度、优化器数据）跨分片组；HSDP 重复分片组 | 当前 wrapped unit 的完整权重；其他 unit 保持分片 | 每次前向和反向使用前 gather 权重；每次使用后释放；反向 reduce-scatter 梯度 |
| **EP** | 路由专家 | 分配的专家分片；稠密和共享权重遵循其他轴 | 每个路由层和 microbatch 的 dispatch 和 combine；每优化器步一次同步专家副本 |
| **PP** | Transformer 层跨物理和虚拟 stage | 分配给本地 stage 的层 | 每个 microbatch 的隐藏激活及其梯度跨越 stage 边界 |
| **TP** | 单个张量和矩阵操作 | 一个张量或算子分片 | 每个分片层内的激活或部分结果 collective |
| **CP** | 序列位置 | 本地序列切片；注意力还需要其他切片的 key 和 value | 注意力期间 ring attention 传递 key/value 块；Ulysses 在注意力前后用 all-to-all 交换序列和头切片 |

### 2. 关键术语定义

- **rank-local 模型分区**：经过模型并行放置后分配给一个 rank 的模型部分；没有模型并行时，它是完整模型。
- **模型并行方法**（EP、PP、TP）：决定分区包含哪些参数。
- **数据并行（DP）rank**：被分配相同分区、处理不同训练样本的 rank。
- **数据并行方法**（DDP、FSDP）：决定这些 rank 如何存储和同步共享分区。DDP 在每个 DP rank 上保留完整副本；FSDP 跨 DP rank 拆分并在需要时 gather 每个片段。
- **CP**：划分序列而非模型。
- **分布式优化器**：分片 FP32 主权重和优化器状态，不改变前向或反向模型放置。

### 3. DDP 和 FSDP 决定计算权重何时移动

报告从这一选择开始，因为它是 EP 和 PP 之下的数据并行基础。

- **FSDP**：每个 wrapped unit 在前向之前 gather，之后释放；反向之前再次 gather，然后 reduce-scatter 梯度。每个 microbatch 重复权重物化。
- **DDP**：在贡献于一个优化器步的所有 microbatch 期间，在稳定 GPU 位置保持 rank-local 模型分区的一个静态副本，然后同步累积梯度。
- **“静态”指放置，不指值**：优化器仍然在每个成功步骤后更新权重。
- 这个区别决定了内存成本和通信频率。

### 4. EP 和 PP 使 DDP 分区适配

- **分布式优化器**：分片 FP32 主权重和优化器状态。
- **EP**：划分路由专家。
- **PP**：划分层。
- **可选 CP**：当激活内存或注意力工作成为限制时划分长序列。注意力混合 token 位置，因此 CP 必须重构的层是注意力层。路由专家独立处理每个位置，可以把 CP rank 视为额外的 DP rank。
- **Olmo 不使用 TP**：配置中每个专家都适合一个 GPU，TP 的每层 collective 会与 EP 竞争每个节点的 NVLink 域。

### 5. Part II 的依赖顺序

第3章为后续章节建立依赖关系：
- **第4章**：先比较 DDP 与 FSDP。
- **第5章**：解释 EP 如何划分专家。
- **第6章**：解释 PP 如何划分层。
- **第7章**：把它们的组合映射到物理网络。

### 6. 上下文并行（CP）和 MoE 并行折叠

- Olmo 使用 Ulysses 形式的 CP，把注意力从“本地序列切片加所有头”变为“全序列加头子集”，然后在注意力后反转布局。
- MoE 层沿两个轴查看相同的 rank：**EP-MP 轴**上的 rank 持有不同的路由专家；**EP-DP 轴**上的 rank 持有相同专家的副本并同步梯度。
- 附录 F 详细说明 Olmo 如何通过 **MoE 并行折叠** 把稠密 DP×CP 视图和 MoE 视图映射到相同 rank 上。
- 附录 C 收集这些章节使用的符号和术语。

### 总结

第3章的核心是：**并行方法划分不同的工作和存储，并在不同时间通信**。它建立了一个概念框架，区分：
- **模型并行方法**（EP、PP、TP）决定分区包含哪些参数；
- **数据并行方法**（DDP、FSDP）决定如何存储和同步共享分区；
- **CP** 划分序列；
- **分布式优化器** 分片优化器状态。

关键区别是 **DDP 在累积窗口内保持 rank-local 模型分区常驻，而 FSDP 在每个 microbatch 中 gather 和释放权重**。EP 和 PP 使 DDP 分区适配内存。Olmo 不使用 TP，因为每个专家适合一个 GPU，TP 的每层 collective 会与 EP 竞争 NVLink。Part II 按 DDP → EP → PP → 硬件映射的顺序展开。

# 4
根据报告第4章（特别是4.4节 "Olmo-Owned DDP"），Olmo-core 并没有直接使用 PyTorch 标准的 `DistributedDataParallel` 包装器，而是**自己实现并控制了 DDP 路径**。核心区别在于：**PyTorch DDP 是为单一进程组和普通 `Parameter.grad` 处理设计的，而 Olmo 的 MoE 训练需要处理多个副本组、混合精度、分片优化器状态、派生表示刷新以及显式完成等复杂协调。**

具体差异可归纳为以下几点：

### 1. 多副本组（Multiple Replica Groups）
- **PyTorch DDP**：一个标准的 DDP 包装器通常为所有参数选择**一个进程组**进行梯度归约。
- **Olmo-Owned DDP**：MoE 模型中存在两类参数——**稠密参数**（在稠密数据并行组内复制）和**路由专家参数**（在 EP-MP 轴上分片，仅在 EP-DP 轴上复制）。因此，Olmo 必须**为每个参数选择其对应的副本组**，并且只将具有兼容组、存储和通信 dtype 的参数放入同一个桶中进行归约。非最终 microbatch 本地累积，最终显式启动剩余的桶归约，并保留窗口早期出现但最终 microbatch 未出现的专家的梯度。

### 2. 混合精度控制（Hybrid Precision Control）
- **PyTorch DDP**：通常围绕 `Parameter.grad` 的标准处理，梯度类型与参数类型一致。
- **Olmo-Owned DDP**：执行精度和更新精度分离。模型执行使用 BF16 或选定的 MXFP8 路径，但**参数梯度在专用的 FP32 桶视图中累积、以 FP32 归约，并馈送给 FP32 主权重和优化器状态**。具体机制是：autograd 的 `AccumulateGrad` 节点首先生成临时 BF16 `param.grad`，然后一个 post-accumulate hook 立即将该梯度加到一个 FP32 累积缓冲区并清空 `param.grad`；每个 FP32 累积缓冲区是训练前构建的扁平桶的一个视图，梯度归约直接作用于该桶。

### 3. 原生 MXFP8 集成（Native MXFP8 Integration）
- **PyTorch DDP**：不感知 MXFP8 计算权重缓存。
- **Olmo-Owned DDP**：MXFP8 计算权重缓存**不是独立更新的**。FP32 主权重是用于重建前向和 dgrad 所需的、方向特定的 MXFP8 缓存的源头。优化器更新后，会收集任何分片的 FP32 主权重，重建完整权重，并一致地刷新缓存。当前路径在量化前会先转换到 BF16 计算权重表示，因此缓存被描述为派生自 FP32 主权重，而非直接的 FP32→MXFP8 转换。

### 4. 集合通信与权重重建在编译更新之外（Collectives and Weight Reconstruction Stay Outside the Compiled Update）
- **PyTorch DDP**：通常将通信和更新逻辑封装在包装器内部。
- **Olmo-Owned DDP**：**将集合通信启动和计算权重重建保持在编译的优化器计算之外**。这样将本地分片更新与围绕它们的通信和刷新阶段分开，使它们的顺序显式化，并让每个阶段在步骤时间线中可见。同一更新路径还协调梯度裁剪与优化器步骤，并执行按组初始化检查。

### 5. 显式完成与梯度累积（Explicit Finalization after Gradient Accumulation）
- **PyTorch DDP**：依赖标准的 `no_sync()` 和自动的梯度归约触发。
- **Olmo-Owned DDP**：在梯度累积或流水线调度后需要**显式完成（explicit completion）**。它需要协调不同参数特定的副本组、分片优化器状态、派生表示以及显式完成，因此 Olmo 直接实现并控制 DDP 路径，而不是将其层叠在标准包装器周围。

### 总结
Olmo-Owned DDP 本质上是**为 MoE 训练量身定制的、感知多副本组和混合精度的 DDP 实现**。它保留了 DDP 的核心优势——计算权重在累积窗口内常驻、梯度同步在全局步边界一次完成——但增加了 PyTorch 标准 DDP 不具备的灵活性：按参数选择副本组、FP32 梯度累积与归约、MXFP8 缓存刷新协调，以及将通信和重建阶段显式暴露在编译更新之外。这些差异使得 DDP 能够与 EP、PP 和分布式优化器协同工作，从而在万亿参数 MoE 训练中保持可行。

# 5

根据报告第5章，**专家并行（EP）的核心优势是降低每个 rank 存储的路由专家参数和梯度缓冲区的内存占用**，同时保持与现有数据并行（DP）秩的复用，无需额外增加独立的进程组。具体优势可归纳为以下几点：

### 1. 降低每 rank 的专家存储与梯度内存
- **问题背景**：在没有模型并行的情况下，普通 DDP 会在每个 DP rank 上存储全部 \(N\) 个路由专家，即使每个 token 只使用其中 \(K\) 个。随着 \(N\) 增长（总参数容量增加），计算权重和梯度缓冲区会持续增长，直到单个副本无法放入显存。
- **EP 的解决方案**：EP 将路由专家池分片到现有的 DP rank 上。每个 rank 只存储其分配到的专家分片（约 \(N / M_E\) 个专家），而不是全部 \(N\) 个专家。这样，**每 rank 的专家权重和梯度元素数量从 \(P_E\) 降到约 \(P_E / M_E\)**。
- **梯度同步收益**：一个 rank 只需在 \(D_E\) 个副本上同步其本地专家分片，而不是在所有 \(D\) 个 rank 上归约整个专家池。因此，**专家梯度通信量随 \(P_E / M_E\) 下降**。

### 2. 复用现有 DP 秩，无需额外进程组
- EP **不要求独立于数据并行秩之外的新秩**。在基础拓扑中，形成稠密数据并行组的同一组 \(D\) 个 rank 被组织成 EP-MP 轴（大小 \(M_E\)）和 EP-DP 轴（大小 \(D_E\)），满足 \(D = M_E D_E\)。
- 稠密参数仍在所有 \(D\) 个 rank 上复制；路由专家参数在 EP-MP 上分片，在 EP-DP 上复制。这种组织方式使得 EP 能够无缝融入现有的 DDP 框架，而不需要重新设计整个并行布局。

### 3. 使模型能够放入内存，支持更大规模 MoE
- 随着 MoE 设计不断增加 \(N\) 而保持 \(K\) 较小，每 rank 的专家存储压力持续增长。EP 将每 rank 的增长从 \(N\) 变为 \(N / M_E\)，**使 DDP 在模型规模超出单卡容量时仍然可行**。
- 报告指出，EP 与分布式优化器、流水线并行（PP）结合，共同使 DDP 在普通复制 DDP 不可行的模型规模上变得实用。分布式优化器分片 FP32 主权重和优化器状态，EP 分片路由专家，PP 分片层。

### 4. 代价：引入 dispatch 和 combine 通信
- EP 的优势并非没有代价。分片专家后，**被选中的 token 行必须被分发（dispatch）到存储其专家的 rank，并在计算完成后合并（combine）回源 rank**。这种通信在每个路由层、每个 microbatch 的 forward 和 backward 中都会发生，而不仅仅是在全局步边界一次。
- 因此，EP 在降低专家内存和梯度流量的同时，增加了 microbatch 时钟上的 dispatch 和 combine 通信。报告在第5章后续小节中详细分析了这些通信的实现方式（如 rowwise EP 如何移除块打包开销）以及它们与计算的重叠问题。

### 5. 与 rowwise EP 结合，进一步消除传统 All-to-All 开销
- 传统的块状 All-to-All EP 需要将 token 打包成按目标 rank 连续的块，这涉及额外的布局转换和主机可见的 split list 依赖（导致设备到主机同步）。
- Olmo-core 提出的 **rowwise EP** 基于 NVSHMEM 对称内存，**将每个 token 行直接写入目标专家的缓冲区**，消除了块打包和相关的第二层排列。路由元数据保留在 GPU 上，使用设备调度的 grouped GEMM，实现了无同步的 EP 路径。这进一步放大了 EP 的内存优势，同时减少了传统 EP 的运行时开销。

### 总结
EP 的核心优势是**通过分片路由专家池来降低每 rank 的专家权重、梯度缓冲区和梯度通信量**，从而使 DDP 能够扩展到总专家容量远超单卡内存的 MoE 模型。它复用现有 DP 秩，不引入额外进程组，并与分布式优化器和 PP 协同工作。代价是引入每个路由层、每个 microbatch 的 dispatch/combine 通信；Olmo-core 通过 rowwise EP 和 GPU 驻留路由元数据来最小化这些通信的同步和布局开销。

# 6
根据报告第6章，流水并行（PP）主要解决 **EP 无法解决的深度方向内存问题**：EP 只分片了每个 MoE 层内部的路由专家，但没有分片层堆叠、稠密权重、共享专家和激活调度。PP 通过将连续的 Transformer 块分配给不同 stage，使每个 rank 只保留其分配层的参数、梯度和优化器状态，从而进一步降低持久训练状态内存。

以下是第6章的核心内容：

### 1. PP 的基本定位与代价
- **解决什么问题**：EP 分片专家池后，每个 rank 可能仍持有太多层、稠密权重、共享专家和激活。PP 将不同层范围及其权重、梯度缓冲区、优化器分片分配给不同 stage，降低每 rank 的持久训练状态内存。
- **引入什么代价**：PP 引入**激活传输、流水线气泡（bubbles）和多个在途 microbatch**。完整的隐藏激活（而非选中的 token 行）需要跨越 stage 边界。
- **参数估算**：对于 PP 度 \(P\) 和 EP-MP 度 \(M_E\)，平衡重复堆栈的粗略 rank-local 参数数量为：
  \[
  P_{\mathrm{local}} \approx \frac{1}{P}\left(P_{\mathrm{dense}} + \frac{P_E}{M_E}\right)
  \]
  这是持久训练状态的估计，不是峰值内存公式。第一个 stage 还存储 token embedding，最后一个存储 LM head 和 loss；不等块类型、通信缓冲区和同时活跃的激活数量会使峰值内存不能精确按 \(1/P\) 缩放。
- **PP 不改变什么**：PP 不改变哪些 rank 存储每个参数，也不改变每个 stage 内哪个组归约梯度。稠密参数仍在稠密数据并行组上归约，路由专家仍在 EP-MP 上分片，专家副本仍在 EP-DP 上归约。PP 只是添加了一个连接对应 stage rank 的组。

### 2. 调度选择：Interleaved-1F1B 家族
- **为什么选 1F1B**：Olmo 使用 **interleaved one-forward-one-backward (1F1B)** 家族。调度器决定每个 stage 何时运行，但每个 stage 仍然执行**一个普通的、未拆分的 backward**。这使得编译模型路径不需要向调度器暴露单独的输入梯度和权重梯度程序，保留了 `torch.compile` 和 TorchInductor 的契约，同时获得 1F1B 调度的激活内存收益。
- **其他调度的权衡**：
  - **DualPipe** 使用相反的流水线方向，但其已发表的比较要求相同 PP 度下**每设备参数存储是 1F1B 的两倍**。
  - **Zero-bubble schedules** 将输入梯度工作与可延迟的权重梯度工作分开。Olmo 的编译 stage backward 在一次未拆分 pass 中计算两者，调度器无法分别放置它们；拆分需要协调编译算子、保留操作数、重计算、梯度累积和调度器。

### 3. 虚拟 stage 放置控制激活保留
- **虚拟 stage 划分**：在 Olmo-core 的自定义 interleaved 调度中，\(P\) 个物理 PP rank 持有 \(2P\) 个连续虚拟 stage，每个 rank 两个。将每个 rank 的工作分成两个更短的块，创造了更多填充气泡的机会，代价是更多虚拟 stage 边界和激活交接。
- **两种放置方式**：
  - **Loop placement（Interleaved-1F1B 使用）**：物理 rank \(r\) 持有虚拟 stage \(r\) 和 \(r + P\)。早期流水线 stage 可能保留更多未完成的激活，将峰值内存集中在少数 rank 上。
  - **1F1B-V（Olmo-core 中实验性）**：将 stage \(r\) 和 \(2P - 1 - r\) 分配给 rank \(r\)。将早期长寿命块与晚期短寿命块配对可以平衡激活内存，但会改变气泡和通信模式。这是一个**内存平衡选项，不是假设的吞吐量改进**。
- **符号示例**：在 PP=4、8 个 microbatch、8 个虚拟 stage 的示例中，loop placement 将不匹配的前向集中在早期 rank（rank 0 最多 11 个），而 V placement 在每个 rank 上保持 6 个。
- **损失计算位置**：放置还决定哪个物理 rank 计算 loss。最终虚拟 stage 计算 LM loss 并开始 backward，其物理 rank 遵循放置而非 rank 编号约定。Loss 和指标处理必须遵循 stage 身份，而不是最高编号的 PP rank。

### 4. P2P 重叠
- **本地 vs 远程边界**：同一物理 rank 上的相邻虚拟 stage 使用本地张量交接。远程边界使用 NCCL 点对点（P2P）通信：forward 将隐藏激活发送到下一个 stage，backward 将激活梯度反向发送。
- **重叠条件**：P2P 重叠需要**独立的调度工作**。异步传输只有在 rank 能执行不消费在途张量的操作时才会产生重叠。在稳态 Interleaved-1F1B 中，peer 的下一个调度动作可以操作另一个虚拟 stage 或 microbatch。Olmo 可以启动传输，执行一个独立的前向或反向动作，只在真正到达消费者时才等待。
- **1F1B-V 的限制**：当接收 rank 的下一个调度动作消费 peer 刚产生的激活或梯度时，1F1B-V 交接无法隐藏。异步提交传输不能使依赖内核更早开始，接收 rank 必须在同一调度步等待张量。
- **重叠 P2P 仍竞争共享资源**：默认的双边 NCCL 路径需要匹配的发送和接收参与。当 stage 运行时间偏斜时，早期 peer 可能留下一个常驻 NCCL send/receive 内核等待匹配。该内核会与旨在隐藏传输的 Transformer 内核竞争，因此重叠计算可能运行得更慢，即使等待没有表现为空闲间隙。限制常驻内核的线程块数量可以缩小其占用，但不能消除会合，而更小的通信占用可能延长传输。
- **单边替代方案**：这种竞争促使了流水线边界的单边替代方案。原型 NCCL RMA 后端用生产者侧 put 和消费者侧 wait 替换匹配的 send/receive，将 wait 放在最新消费点，因此没有常驻内核等待 peer。原型目前只在节点内工作，而 PP 边界通常跨节点，因此双边路径仍是默认。

### 5. PP 延迟已保存 EP payload 的复用
- **危险场景**：EP 缓冲区只有在其流水线 backward 完成后才可复用。为 Wgrad 保存的 dispatched payload 必须在其 backward 消费者运行前不被覆盖。没有 PP 时，forward 的临时 EP 缓冲区通常可以被随后的 backward 回收。PP 交错多个 microbatch，因此后来的 forward 可能在早期 forward 仍需要其保存的 EP payload 用于权重梯度计算时到达。
- **缓冲区复用规则**：缓冲区复用必须遵循流水线调度和每个保存值的 backward 消费者完成点，而不仅仅是 forward 调用顺序。流水线调度决定必须同时存在多少 slot。
- **高水位预测**：设 \(F_s(t)\) 和 \(B_s(t)\) 为 stage \(s\) 在调度时间 \(t\) 完成的 forward 和 backward 计数。未完成 forward 高水位 \(H_s = \max_t (F_s(t) - B_s(t))\) 预测可以同时活跃的 stage-\(s\) payload 数量。它决定了缓冲区池的大小，但不决定任何特定 slot 何时可复用。slot 只有在其匹配的 backward 消费了保存值后才可复用。
- **实际正确性故障**：报告在 PP-EP 正确性故障中遇到了这个危险。Rowwise 专家执行保存了一个自管理的对称内存 dispatch payload，稍后用于专家权重梯度。后来的流水线 forward 可能在匹配的 backward 消费之前复用该存储。损坏的值在 BF16 中可能保持有限，因此仅 loss 有限性不能排除静默错误梯度；相同 bug 的 MXFP8 形式表现为来自陈旧 scale 的无限梯度范数。
- **修复规则**：修复使用两条互补规则：调度高水位决定保留多少 slot，保存的 autograd 值保留特定 slot 的 lease 直到其 backward 消费者完成。重计算改变值是否必须从原始 forward 存活，two-batch overlap（TBO）可以在一个调度 forward 内倍增同时获取。

### 6. 运行时决定流水线吞吐量
- **microbatch 数量**：设 \(m\) 为一个优化器步中的流水线 microbatch 数。增加 \(m\) 摊销 warmup 和 cooldown，因为更多工作占据流水线的稳态部分。它不会使气泡消失，也不等同于增加 microbatch 大小。在固定全局 batch 下，增加 \(m\) 使每个 microbatch 更小，可能降低 attention 和 GEMM 效率，并增加每 token 的启动和 P2P 开销。因此，有用的操作点平衡流水线占用与每个 stage 调用的效率。
- **straggler stage**：一个 straggler stage 会限制整个流水线。相等的层数只是起点，因为 embedding、LM head、dense vs routed blocks、共享专家、重计算和路由不均衡都会改变 stage 时间。在最后虚拟 stage 的 LM head 和 loss 会使其成为 straggler 的 PP 配方中，Olmo 让该 stage 少一个 Transformer 块。例如，一些标称 32 块设计使用 31 块，同时保留 32 块分区的拆分点，因此缺失的块来自最终 stage。这是一个 profile 引导的配方选择，不是自动调度策略。
- **符号时间线不包含执行成本**：生成的符号时间线揭示动作顺序、空 slot、激活高水位和可能的 P2P 重叠窗口。它们不包含内核持续时间、传输延迟、CPU 启动间隙、GPU 空闲时间或并发操作之间的竞争。更小的符号气泡仍可能输给更小的 microbatch 内核、不均衡的 stage 或通信干扰。因此，流水线吞吐量必须在运行时针对完整配置测量，而不是仅从调度图推断。

### 总结
第6章的核心是：**PP 通过将层范围分配给不同 stage 来解决深度方向的内存问题，使用 Interleaved-1F1B 调度保持 backward 完整以兼容编译，通过虚拟 stage 放置控制激活保留，通过 P2P 重叠隐藏部分传输（但受资源竞争限制），并需要显式的缓冲区复用规则（lease）来避免 PP 交错 microbatch 导致的 EP payload 覆盖危险。最终，流水线吞吐量由运行时 stage 时间和调度决定，必须测量而非仅从符号图推断。**

# 7
第7章讲的是**如何把前面定义的逻辑并行组（PP、DP、EP 等）映射到物理硬件上**。核心观点是：**并行度决定了“什么数据、以什么频率”需要通信；而 rank 的物理放置决定了“走哪条物理路径、成本多高”**。两者结合，才能判断延迟、可用带宽、干扰和端到端成本。

以下是第7章的核心内容：

### 1. Rank 顺序决定物理放置
Olmo-core 的 mesh builder **不查询交换机表或网卡清单**，而是直接按 rank 编号顺序排列：
- 稠密 mesh 顺序为：**PP → DP → CP**（CP 变化最快）。
- MoE 层对同一组 per-stage rank 采用第二视图，将 DP×CP 池重新折叠为 **EP-DP 和 EP-MP**，满足 \(DC = D_E M_E\)（CP 度为 \(C\)）。
- 采用 **row-major 顺序**，因此最内层维度占据连续的全局 rank：稠密视图中是 CP，MoE 视图中是 **EP-MP**。
- PP 组变化最外层维度，步长为单个流水线 stage 的宽度。

以 8-rank 示例（PP=2, DP=4, EP-MP=2, EP-DP=2）为例：
- EP-MP 组：[0,1], [2,3], [4,5], [6,7]（最内层，相邻 rank）
- EP-DP 组：[0,2], [1,3], [4,6], [5,7]
- PP 组：[0,4], [1,5], [2,6], [3,7]（最外层）

由于每个节点有 8 个连续本地 rank，**EP-MP 占据最内层相邻 rank**，因此在生产度 8 时，一个 EP-MP 组**恰好填满一个 NVL8 域**（单节点 8 GPU NVLink 域）。PP 组和副本组通常跨多个节点，跨这些本地块步进。这种布局把**频繁、不规则、延迟敏感的 EP 流量保留在 NVLink 上**。EP-MP 组宽于 8 就必须离开节点。

这个映射完全由 mesh 维度顺序和启动器 rank 顺序决定，**没有拓扑优化器**。改变 rank 顺序、本地 rank 数量或 stage 宽度（不能整除节点 GPU 数）都会改变物理映射，即使并行度不变。因此 **rank 顺序必须记录在性能配置中**。

### 2. GPUDirect RDMA 与 IBGDA 的分工
- **节点内**：GPU 通过 NVLink/NVSwitch 直接访问 peer GPU 内存。
- **跨节点**：路径为 GPU 内存 → PCIe → 本地 HCA → InfiniBand → 远端 HCA → PCIe → 远端 GPU 内存。HCA 是 InfiniBand 网卡，通过 PCIe 连接 GPU，因此每个跨节点传输两端都有 PCIe。
- **GPUDirect RDMA**：允许 HCA 直接读写 GPU 内存，**移除主机内存 bounce buffer**，但准备工作的线程或代理可能仍在主机上。
- **IBGDA（InfiniBand GPUDirect Async）**：如 NVSHMEM 所用，**把准备工作也移到 GPU 上**，用于单边操作。对称内存已经让远端专家行可寻址；GPU 驱动的 IBGDA 路径让 rowwise EP 内核**自己提交跨节点传输，无需 CPU 代理准备**。
- **两个机制相互独立**：直接 payload 路径移除 staging 拷贝；GPU 侧提交移除关键路径上的主机依赖。两者仍需完成排序和内存一致性。
- **重要区分**：报告中的 rail 和 IBGDA 描述是**配置路径**（来自审计清单和请求配置），而非每次传输的实际计数器。启用 IBGDA 环境选项是请求，不是证据表明有效 handler 模式完全在 GPU 侧。

### 3. 通信时钟决定放置优先级
Table 11 结合了“什么移动”和“何时移动”：
- **DDP / 优化器**：参数大小的梯度桶和更新参数桶，**每优化器步一次**。带宽和 rail 平衡重要；累积 microbatch 摊销这个边界成本。
- **全量重分片 FSDP**：参数分片物化为完整 wrapped 权重，**每个 wrapped microbatch 执行前后**。重复性使远程放置代价高昂，即使每次 collective 规则。
- **EP-MP**：路由 token 行和返回的专家输出，**每个路由层、每个 microbatch 的 forward 和 backward**。快速局部性、低延迟、路由平衡和小消息行为都重要。
- **PP**：隐藏激活及其梯度，**每个远程 stage 边界、每个 microbatch**。物理邻接和独立工作窗口决定暴露的 P2P 成本。

不同轴使用不同通信库：稠密 DDP 和 EP-DP 归约使用 **NCCL collective**；PP 使用 **NCCL 点对点**；块状 all-to-all EP 使用 **NCCL all-to-all collective**；rowwise EP-MP 路径使用 **NVSHMEM 对称内存**，因为它受益于 EP-MP 组 rank 之间的索引单边移动。

### 4. 测试系统：每 NVLink 域 8 GPU
审计集群的主要训练实验配置：
- **每个节点 8 个 NVIDIA B300 SXM6 GPU**，在**单个 NVLink 域**内，每对 GPU 报告为 **NV18**（每 GPU 18 条 NVLink 链路）。
- 每个节点通过 **8 条活跃的 800 Gb/s 级 XDR InfiniBand rail** 连接到 fabric，**每条 rail 对齐到一个 GPU**，通过共享 PCIe 桥（PXB）。
- 这是一个 **NVL8 系统**：任何宽于 8 的并行组都会离开 NVLink 域，跨越 fabric。
- **规格描述硬件能力，不是实际带宽**。“每 GPU 一条本地 rail”描述物理拓扑中有利的 GPU-HCA 配对；给定 NCCL 或 NVSHMEM 传输实际使用哪条 rail 是另一个问题。

**为什么这很重要**：NVL72 域保持更大的模型并行组在 NVLink 上，因此那里测量的结果与 NVL8 测量**不是苹果对苹果的拓扑比较**。比较也可能反向：这些节点上异常充裕的 XDR fabric 可能**美化**跨节点方法，而在 rail 更少或更慢的集群上表现更差。比较系统需要每个 rank 组**可用的端到端路径**，而不仅仅是 GPU 和 fabric 名称。

### 5. 拓扑改变操作点
- **EP-MP 度从 8 增加到 16**：每 rank 专家分片减半，但 EP 从**节点内 NVLink 交换**变为**跨节点操作**，并可能改变哪个后端值得使用：许多小行传输可能受 HCA 消息率限制，**倾向于块状 DeepEP v2 后端**。交叉点落在哪里是模型形状和 fabric 的经验属性，而非通用度阈值。
- **增加累积 microbatch**：摊薄 DDP 梯度和优化器边界流量，但 EP dispatch/combine 和 PP 激活流量**每个 microbatch 都会重复**。因此，一次 batch-size 改变可能缓解一个通信轴，同时让另一个通信更频繁。
- **独立 communicator 或 CUDA stream 仍使用相同硬件**：并发通信和 GEMM 仍会争抢 **SM 调度、cache、内存带宽、PCIe、HCA 和 fabric 链路**。第 5.9 节的双节点 EP-MP=16 诊断中，并发 rowwise 通信使 grouped expert 工作慢约 **23–27%**。幅度特定于该形状。隐藏通信的收益必须与并发内核的拖慢一起评估。

### 总结
第7章的核心是：**并行度定义哪些值通信、多久通信一次；mesh 维度顺序和启动器 rank 顺序把这些逻辑组变成物理路径**。Olmo-core 的放置策略把**频繁、延迟敏感的流量优先放在 NVLink 域内**，前提是启动器产生预期的映射。改变度、batching、后端或重叠策略都可能改变瓶颈资源，因此它们的组合效果特定于每个模型和硬件配置。

# 8
第8章讲的是**如何实现无同步（synchronization-free）训练**。核心观点是：**GPU 执行训练步骤，但 CPU 负责准备和提交几乎所有工作**。如果 CPU 提交太慢，或者因为等待设备产生的值而阻塞，GPU 就会空闲。MoE 训练尤其敏感，因为路由引入了大量短小的元数据操作，且每个 rank 和专家分配的 token 数量是数据依赖的。

以下是第8章的核心内容：

### 1. 两种导致 GPU 空闲的失败模式
图 29 画了两种失败模式：
- **提交吞吐失败（submission-throughput failure）**：当 CPU 提交一个 block 的时间超过 GPU 执行它的时间时，排队的 lead 被耗尽，之后每个 kernel 都要等自己的提交。GPU 在每个 block 前都会空闲一小段。
- **同步失败（synchronization failure）**：当 CPU 阻塞在设备值上时，提交完全停止：GPU 完成已排队的工作后空闲等待，直到值产生、主机恢复，然后主机必须重建 lead。

**无同步的狭义定义**：稳态训练路径中**没有可避免的、因路由、分配、通信或专家调度而阻塞主机的同步**。这**不意味着执行没有顺序**——CUDA stream 依赖、collective 完成、autograd 依赖和优化器步边界仍然是必需的。

### 2. 提交 headroom（submission headroom）
- 定义：**已提交但尚未完成的 GPU 工作量**。
- 行为：当 CPU 完成一个 kernel 的提交时，它**跳升**该 kernel 的设备持续时间；当 GPU 执行时，它以单位速率**消耗**；当它为零时，GPU 空闲。
- **建立 headroom 的操作**：大型稠密和 grouped GEMM、scaled dot-product attention、融合内核和编译区域、autograd 引擎 backward（用低 per-launch 开销提交约两倍于 forward 的设备工作）。
- **消耗 headroom 的操作**：Python 调用栈和 dispatcher 开销、编译缓存查找和元数据簿记、路由元数据和其他短 kernel。
- **停止提交**：设备到主机同步（主机阻塞直到设备产生值；队列耗尽，lead 必须重建）。

**Backward 通常重建 headroom**：一个层的 backward 启动约两倍于 forward 的 GPU 工作（Dgrad 和 Wgrad），而 autograd 引擎以比 Python 驱动的 forward 更低的 per-launch 开销提交。一个 microbatch 的 backward 期间获得的 lead 会带入下一个 microbatch。

### 3. 小工作单元暴露提交开销
对于固定算子序列，主机时间近似为：
\[
T_{\mathrm{submit}} \approx N_{\mathrm{launch}}t_{\mathrm{launch}} + T_{\mathrm{framework}} + T_{\mathrm{bookkeeping}}
\]
而 GPU 时间通常随 token 数增长。**减小 microbatch 可以缩短设备执行时间，但不会按比例减少主机工作**。这就是为什么 kernel 级加速在 eager 训练栈中可能消失。

路由块在共享的 Transformer 操作之外增加了主机提交工作：每个块构建路由元数据、计数专家分配、附加 router 损失、排列或映射行、启动专家通信、调度 grouped GEMM。专家并行还可能把本地 token 分给许多专家，使每个 GEMM 更短。**结果是一系列短 GPU 操作，留给 CPU 准备下一组启动的时间更少**，即使每个操作单独看很便宜。

### 4. 关键 microbatch 大小（critical microbatch size）
- 定义：与优化理论中的 critical batch size 无关。设 \(b\) 为一个 microbatch 的 rank-local 工作量，比较 CPU 提交时间 \(T_{\mathrm{submit}}(b)\) 和对应 GPU 执行时间 \(T_{\mathrm{device}}(b)\)。交叉点约为：
\[
T_{\mathrm{device}}(b_{\mathrm{crit}}) \approx T_{\mathrm{submit}}(b_{\mathrm{crit}})
\]
- **低于此点**：GPU 完成已提交工作的速度比 CPU 准备和启动下一工作更快，GPU 可能耗尽排队操作而空闲。
- **达到或高于此点**：每个提交区域包含足够设备工作，让 CPU 保持领先。
- **不是模型常数**：取决于算子混合、融合和编译边界、软件栈、CPU、GPU 和序列长度。
- **加速器改进的影响**：从 Hopper 到 Blackwell，同一算子序列的设备侧可能缩短，但 Python、dispatcher、路由簿记或启动工作不会按同比例减少。因此**交叉点可能移向更大的 microbatch**。一个在 H100 上持续供应的配置，在更快的 GPU 上可能变成主机提交受限，即使每个 GPU kernel 都改进了。
- **内存节省技术**：低精度激活存储和激活重计算降低每 token 内存成本，使更大 microbatch 可行。更便宜的提交（融合、编译区域、C++ 执行、CUDA Graph replay）把 \(b_{\mathrm{crit}}\) 移向左边。

### 5. 设备到主机同步耗尽队列
- 定义：当主机执行不能继续，直到 GPU 计算的值对 CPU 可用时，发生 D2H 同步。CPU 停止提交后续工作，GPU 完成产生该值所需的所有依赖。等待消耗提交 headroom，但只有当它超过已提交的有用独立工作时，GPU 才会空闲。
- **块状 all-to-all EP 的具体例子**：路由在 GPU 上产生发送到每个目的地的 token 数。在 Olmo-core 的同步路径中，rank 在 GPU 上交换 token 计数，然后复制 send、receive 和 local-expert 计数到 CPU 内存并等待。send 和 receive 计数成为用于启动数据交换的 Python split list。完全动态的 receive 缓冲区在分配形状由设备计数推导时也有同样问题。
- **独立工作可以覆盖主机等待但不能消除它**：在图 34 中，共享专家计算在 CPU 等待路由计数时运行。这种调度隐藏了 GPU 气泡，但**不消除同步**，也不允许 all-to-all 在 split size 到达主机之前启动。这是延迟覆盖，不是通信-计算重叠。
- **动态路由本身不需要主机同步**：同步是由要求 CPU 解释设备结果的接口引入的。Table 13 区分了明确的主机可见操作：`x.item()`、`x.cpu()` 后主机使用、CUDA 上的 `torch.nonzero(x)`、`torch.empty([int(x)])` 在分配前同步。设备索引、gather 或 scatter **本身不**同步，只要索引、形状和结果留在设备上。
- **CUDA stream event**：stream 可以等待 event 而 CPU 继续提交独立工作。调用主机同步例程在 CPU 上等待，因此改变提交路径。目标是保留必要的设备排序，而不让主机参与数据依赖的调度。

### 6. 如何变得无同步
**设备驻留路由元数据和设备侧 grouped-GEMM 偏移**移除 Olmo rowwise MoE 路径中的两个计数依赖的主机等待。**容量形状存储**防止路由计数成为主机分配决策。选中的路由保持动态；缓冲区容量在训练循环前固定。

Table 14 列出了每个机制移除的主机依赖及其相关成本：
- **设备驻留路由元数据**：移除 Python split list 每 microbatch 解释。代价：每个路由层的元数据 kernel。
- **容量形状缓冲区与有效行前缀**：移除数据依赖的分配形状。代价：预留容量内存；可能的路由丢弃。
- **设备侧累积偏移用于 grouped GEMM**：移除每个专家计数的 `item()` 和主机 GEMM 循环。代价：后端必须接受设备偏移。

**动态路由，固定缓冲区容量**：路由计数在 GPU 上保持动态；缓冲区容量在训练循环前固定。

- **设备驻留路由元数据**：router 产生 route maps、目标 rank 和行、每 rank 计数和专家组偏移作为 CUDA tensor。rowwise dispatch 和 combine kernel 消费这些。主机仍然启动 kernel 和建立通信资源；它不检索每个 microbatch 的可变 split list。每 rank 计数交换、stream 等待和 NVSHMEM 屏障仍然提供必要的设备排序；它们路由依赖的值保持 CUDA tensor，不被主机消费。
- **容量形状存储**：dispatch、combine、scale 和元数据缓冲区分配到配置容量。route map 标识当前 microbatch 中哪些行有效。这分离了分配器需要的静态上界和设备上保持的动态有效行数。未写入的容量行可能包含陈旧数据；专家计算和 combine 因此只消费当前 microbatch 标记为有效的行。
- **设备侧 grouped-GEMM 调度**：当前 Olmo 专家计算使用带 CUDA int32 累积偏移张量的 grouped-GEMM 接口。后端而不是 Python 循环识别分配给每个本地专家的行范围。这移除了对每个专家计数调用 `item()` 的需要，也减少了 GEMM 启动次数。CPU 循环实现会改为复制偏移到主机并序列化组启动，重新创建同步和启动间隙。

**容量用内存换移除的停顿**：固定信封可能预留比有效路由所需更多的内存，如果配置容量超出可能丢弃路由。当前 grouped GEMM 使用设备偏移并在有效专家行停止，但容量尾部仍占用缓冲区内存，可能被非 GEMM elementwise 工作触及；尾部感知的 SwiGLU kernel 只对有效前缀应用激活，避免在 forward-only 路径触及尾部。其他实现也可能通信填充行。有用 token FLOPs 必须排除这些行，而物理内存、传输字节和执行 kernel 工作必须包括它们。**容量开销是移除主机同步的成本**。

**减少剩余提交开销**：融合、编译区域和 C++ 执行在动态元数据保持设备上后，减少普通启动的数量和成本。这些技术解决与 D2H 同步不同的问题。更快的 Python 或 C++ 调用栈无法修复根本上需要 Python 中 GPU 值的 API。在当前实现中，自定义对称内存传输仍然是编译块的**有意 C++/CUDA 边界**；编译减少周围工作但不将完整 rowwise 路径捕获为一个图。

**CUDA Graph replay** 可以移除大部分剩余提交成本，但其稳定地址和固定形状要求与活跃流水线 microbatch 冲突，生产路径未进行图捕获。第 15.6 节分析该权衡，并仅将 replay 用作诊断上限，分离设备服务时间和 eager 提交成本。

**主机等待行为取决于运行配置**。附录 B.6 记录验证检查表和图 replay 微基准，隔离短专家操作上的提交税。在附录 B.5 捕获的 rowwise 时间线中，对于带共享专家的八层 BF16 EP8 开发模型，没有主机等待中断提交。这是机制的单个 rank 捕获实例，不是每个配置或执行阶段的保证；初始化、编译、warmup 和缓冲区分配仍在稳态范围之外。

**容量内存和填充仍然是该设计的成本**。一旦计数依赖的等待被移除，普通提交开销仍然决定 CPU 能否保持 GPU 供应。

### 总结
第8章的核心是：**无同步训练意味着稳态路径中没有可避免的主机阻塞同步**。MoE 的挑战在于路由产生数据依赖的计数，传统接口（all-to-all split list、grouped GEMM 专家计数）要求主机解释这些值，导致 D2H 同步和提交队列耗尽。Olmo-core 通过**设备驻留路由元数据、容量形状缓冲区和设备侧 grouped-GEMM 偏移**移除这些等待，代价是预留容量内存和可能的填充/丢弃。剩余提交开销通过融合、编译和 C++ 执行减少，但 CUDA Graph replay 因与流水线 microbatch 的稳定地址冲突而未用于生产路径。最终，**容量内存和填充是移除主机同步的代价**，而普通提交开销仍决定 CPU 能否保持 GPU 供应。

# 9
第9章讲的是**分组GEMM（Grouped GEMM）**：路由把原本一个稠密FFN变成了一组“参差不齐”的矩阵乘法，每个专家分到的token行数 \(M_e\) 都不同。分组GEMM就是用来高效执行这种不规则专家计算的核心机制。

以下是第9章的核心内容：

### 1. 路由产生不均匀的GEMM（9.1）
- 一个SwiGLU专家执行：\(U_e = X_e W_{\text{gate},e}^T\)，\(Y_e = \text{SwiGLU}(U_e) W_{\text{down},e}\)。
- 一个路由层内，所有专家权重形状相同，**路由只改变 \(M_e\)**。
- rank收到 \(M = \sum_e M_e\) 个有用行，但必须执行一组第一维随专家变化的GEMM。单个稠密GEMM无法为每个段选择不同权重矩阵；逐个专家启动又会产生大量小操作。

### 2. 三种执行方式（9.2，图35–37）
- **填充BMM（Padded BMM）**：把每个专家填充到公共容量 \(C\)，形成 \(N_{\text{local}} \times C \times d\) 张量，用BMM启动一个规则操作。但它会执行 \(N_{\text{local}}C\) 行，即使只有 \(M\) 行有路由。填充比例为 \(\rho_{\text{pad}} = 1 - \sum_e M_e / (N_{\text{local}}C)\)。空行消耗与路由行相同的矩阵乘工作。
- **主机调度可变GEMM**：把 \((M_1,\ldots,M_{N_{\text{local}}})\) 暴露给CPU，从主机循环启动对应GEMM。避免填充算术，但引入设备到主机依赖，并用一系列小启动替换一个分组启动。
- **设备调度分组GEMM**：后端把累积专家偏移保留在GPU上。GPU准备内核推导每个专家的指针、步长和矩阵维度；一个CUTLASS分组内核在该问题列表上调度tile。当前Olmo BF16路径通过PyTorch的CUDA快速路径 `grouped_mm` 到达此机制。MegaBlocks则用块稀疏矩阵乘法表达专家计算，避免填充到公共容量，但其已发表实现仍把每个专家批次填充到128行的倍数。

### 3. 设备侧偏移避免主机同步（9.3）
- 路由直方图在GPU上产生。如果GEMM接口需要Python列表或CPU张量的split sizes，CPU必须等待该直方图才能提交专家工作。这个D2H依赖会耗尽排队GPU工作，可能暴露提交气泡。
- Olmo改为**在设备上计算累积专家偏移**并传给grouped matrix multiplication。准备和调度内核因此可以在CPU不解释任何路由计数的情况下排队。所选后端必须支持设备偏移。回退到把偏移复制到CPU会重新创建同步，即使调用点仍写着 `grouped_mm`。附录A.6记录了当前设备偏移快速路径的架构特定可用性。

### 4. 填充形状，不填充计算（9.4）
- 静态物理形状是rowwise路径的核心优势。Rowwise EP预留容量形状通信缓冲区，地址和维度不随每次路由决策改变。设备偏移单独描述每个专家的可变工作量。dispatch把收到的路由直接写入专家连续段，累积偏移从真实 \(M_e\) 值计算。**grouped GEMM只消费那些段；未使用容量留在最终偏移之外**。因此改变路由计数不需要新分配或编译边界的新张量形状，但未使用尾部不被执行。
- 该布局还移除了通信和专家计算之间的本地排列。up/gate投影直接读dispatch缓冲区，down投影可直接写入combine消费的缓冲区（图20b的直接访问模式）。在backward中，缓冲区感知的grouped GEMM包装器可把输入梯度写回指定的dispatch梯度存储。因此rowwise路径**结合了固定形状分配与无填充计算**，避免了grouped-GEMM边界额外的pack-unpack对。

### 5. Forward、Dgrad、Wgrad是不同的（9.5）
- 对于分组线性投影 \(Y_e = X_e W_e\)，backward需要输入梯度（Dgrad）和权重梯度（Wgrad）：
\[
\nabla X_e = \nabla Y_e W_e^T,\qquad \nabla W_e = X_e^T \nabla Y_e
\]
- 代数与稠密线性层相同。区别是稠密层有一个公共token维度，而路由层每个专家有不同的 \(M_e\)。Forward和Dgrad因此每个专家包含不同数量的输出行，而Wgrad包含不同的收缩长度。这改变了操作数布局、tile几何和输出缓冲区机会。**仅forward-only的内核结果无法预测完整训练收益**。
- 精度使区别更明显。Olmo的routed MXFP8路径对forward和Dgrad使用scaled grouped GEMM，而当前Wgrad路径在重建所需操作数后使用BF16 grouped GEMM。第11.3节解释为什么自然MXFP8 Wgrad收缩不简单是forward操作的另一个副本。

### 6. 每专家行数决定吞吐量交叉点（9.6）
- 分组调度移除了每专家主机启动，避免了BMM的填充行，但它**不会把许多小专家矩阵变成一个大的稠密矩阵**。有用几何由向量 \((M_1,\ldots,M_{N_{\text{local}}})\) 决定，而不仅仅是总和 \(M\)。均值 \(\overline{M} = M / N_{\text{local}}\) 表示每个专家有多少工作可用，而 \(M_e\) 值的分布决定BMM填充和分组调度器分配tile的均匀程度。小的 \(M_e\) 也意味着更少的权重重用，可能在调度开销之前就使内存带宽成为限制。

**固定容量的成本**：legacy BMM路径根据理想均值负载 \(\overline{M}\) 和容量因子 \(c\) 设置每专家容量。\(C = 8\lceil c\overline{M}/8 \rceil\)。对于 \(c=1.25\)，理想容量已包含25%多余行，即20%填充比例；8行对齐可能进一步增加差距。这与观察路由后选择 \(C = \max_e M_e\) 不同。Grouped GEMM改为使用真实累积计数并排除每个未使用容量行。

**交叉点在每专家几百行**：在一个B300上，16个本地专家、\(d=h=4096\)，图38比较一个BF16精确行分组专家投影与BMM在1.25倍每专家容量下，同时扫描总路由行数 \(M\) 从64到128K。BMM在每个点执行25%更多行，但其规则内核在 \(M=4K\) 前更快。交叉点在 \(M=4K\) 和 \(M=8K\) 之间，对应每专家256–512路由行，grouped GEMM在每个测量点上方更快，尽管其优势仍形状依赖。避免填充在交叉点以下不够，而在 \(M=128K\) 时BMM耗时28.9%，超过其25%填充工作。常见中到大模型操作范围16K–96K每rank路由行（图中阴影）完全在交叉点上方。

**分解一个投影的成本**：从 \(W_{\text{dense}} \in \mathbb{R}^{8192 \times 81920}\) 开始，把输出列分成 \(N \in \{4,8\}\) 个专家矩阵。所有三种布局执行相同的有用FLOPs，包含相同的BF16权重元素，产生相同的输出元素。图39显示在非常小的 \(T\) 时，分解投影很昂贵：两个分组布局在 \(T=128\) 前只交付约60%的稠密吞吐量。两者在 \(T=256\) 时急剧改善，达到约96%，并在 \(T=4096\) 前保持94–96%。在更大 \(T\) 时，两个分组布局漂移到稠密的83–88%，在32K和64K进入功率受限区域。

**非常大的grouped GEMM进入功率受限时钟区域**：大规模形状下降促使单独的压力诊断延伸到每本地专家32K行。其最大形状是故意超大诊断而非代表性训练点。在该范围内，grouped GEMM吞吐量随SM时钟下降，而每MHz有用吞吐量几乎不变。Night时间线显示相同的CUTLASS grouped-GEMM内核模板在 \(M_e=2K\) 和32K，软件功耗上限限制器在板卡限制附近的几乎每个遥测样本中活跃。等FLOP稠密控制在更高时钟下保持几乎平坦的吞吐量。这些观察一起表明**较低功率受限操作点，而非内核选择变化或每时钟效率崩溃**。

**对负载直方图的敏感性**：即使总行数和算术固定，专家负载直方图的形状也会改变grouped GEMM时间。用归一化熵赤字 \(I_H\) 概括集中度。图40评估100个不同负载直方图，跨越熵范围。在这些固定工作案例中，熵定义的失衡与grouped GEMM吞吐量有Spearman相关 **-0.86**；直方图级bootstrap给出95%区间 **[-0.90, -0.80]**。中位归一化吞吐量从最不集中熵范围的约96%下降到最集中熵范围的89%。个别点不是单调的：熵相似的直方图仍可能向内核呈现不同的有序矩阵问题集合。该结果支持系统级趋势——**在固定算术下，更大的路由集中通常降低grouped GEMM吞吐量**——而非更强的主张，即熵单独决定执行时间。

### 章节要点
Grouped GEMM执行路由依赖的专家形状，而**不把预留容量变成矩阵乘工作**；rowwise布局从固定形状缓冲区直接喂给它，设备偏移把计算限制在真实路由上。在B300扫描中，一旦足够多行到达每个专家，grouped GEMM就比容量填充的BMM更快。BMM的规则内核在交叉点以下更快，而集中专家负载在交叉点以上仍降低吞吐量。即使在完全匹配FLOPs下，把一个稠密GEMM分解成专家大小的问题也会改变效率，在非常小的形状和最功率受限的大形状区域最为明显。

# 10
第10章讲的是**路由、容量与负载均衡**。核心观点是：**路由决策既是模型选择，也是分布式工作请求**。路由器为每个token选择K个专家，容量决定哪些请求被保留；负载均衡机制影响未来的请求，而容量限制当前请求中有多少被接纳。请求的路由和实际执行的路由在容量溢出时是不同的对象。

以下是第10章的核心内容：

### 1. 从Top-K选择到执行的工作负载（10.1）
- 一个路由层有N个全局专家、M_E个专家并行rank。源rank s持有T_s个token，S_{s,t}是token t选择的K个专家。
- 请求的路由数 \(C_{s,i}^{\text{req}} = \sum_t \mathbf{1}\{i \in S_{s,t}\}\)，全局请求数 \(C_i^{\text{req}} = \sum_s C_{s,i}^{\text{req}}\)，目的rank q的总需求 \(R_q^{\text{req}} = \sum_{i:\rho(i)=q} C_i^{\text{req}}\)。
- 容量在请求路由和执行之间起作用：\(C_{s,i}^{\text{keep}}\) 是容量策略接纳的路由，\(D_{s,i}\) 是丢弃的路由，\(M_i = C_i^{\text{keep}}\) 是实际呈现给专家i的行数，\(R_q^{\text{keep}}\) 是rank q的实际接收和计算负载。
- **无丢弃步骤中两者重合；否则区分至关重要**。看似良性的保留直方图可能只是因为超额需求被丢弃了。
- Olmo使用token-choice路由（每个token选择专家）。BASE Layers求解平衡分配，Expert Choice让每个专家选择token——这些替代方案改变了约束施加在哪一侧。

### 2. 不平衡的成本取决于它出现在哪里（10.2）
- 定义max/mean不平衡 \(I_{\text{max}}(x) = \max_j x_j / (\frac{1}{n}\sum_j x_j)\)。
- 应用到四种计数上回答四个不同问题：
  - **请求专家计数**：选择集中度——路由器请求的训练信号。
  - **保留专家计数**：呈现给grouped GEMM的执行专家形状。
  - **请求目的rank总数**：最热rank的需求——容量压力和丢弃风险。
  - **保留目的rank总数**：最可能成为straggler的rank上接纳的接收、计算和combine负载。
- Max/mean只标识最热坐标，不描述其余负载分布。熵、从未被选中的专家数、变异系数和归一化熵赤字捕捉集中度的互补方面。源-目的请求矩阵比其行或列和包含更多通信信息。
- 模型侧选择模式从请求专家计数开始，但路由专家激活和梯度跟随保留计数。专家可以被请求却因丢弃路由而收不到信号。系统侧效应从保留计数开始：即使rank总数固定，把行集中到更少专家也会改变呈现给grouped GEMM的形状（第9章测量：负载直方图越集中，归一化grouped GEMM吞吐量越低）。
- 目的rank不平衡增加被省略的成本：高 \(R_q^{\text{req}}\) 的rank更快消耗容量，更可能丢弃路由；高 \(R_q^{\text{keep}}\) 的rank接收更多行、做更多专家工作、返回更多输出，可能延迟peer或流水线stage。专家级和rank级不平衡可以独立移动，因此诊断需要两个级别。

### 3. Rank宽容量约束工作而不平衡它（10.3）
- 设 \(T_{\text{route}} = KT_s\) 为一个源专家并行rank产生的路由数。当源rank持有相等token数且每个目的拥有相同数量专家时，平衡专家路由在每个目的rank上放置平均 \(T_{\text{route}}\) 个请求行。
- Olmo的rowwise无同步路径预留目的rank预算 \(C_{\text{rank}} = \max\{1, \lceil cT_{\text{route}} \rceil\}\)，其中c是容量因子。这是目的rank拥有的所有专家的**一个共享限制**，不是每个本地专家的独立限制。
- 如果rank拥有 \(N_{\text{local}}\) 个专家，平衡每专家均值为 \(T_{\text{route}} / N_{\text{local}}\)。rank预算单独可以容纳一个专家约 \(C_{\text{rank}} / (T_{\text{route}}/N_{\text{local}}) \approx cN_{\text{local}}\) 倍该均值，如果其邻居足够冷。这是**什么能容纳的边界，不是训练路由器达到它的证据**。
- 共享预算让热本地专家使用冷本地专家未使用的容量，而总接纳需求保持在 \(C_{\text{rank}}\) 内。传统独立专家容量给每个本地专家一个接近 \(C_{\text{expert}} \approx \lceil cT_{\text{route}}/N_{\text{local}} \rceil\) 的限制。在约相同总预留行数下，该策略可能丢弃到一个热专家的路由，而邻近专家留下未使用的分配。rank宽规则用个体专家边界换取目的rank边界内的灵活共享。
- **预留容量和执行行也是不同的**。Olmo的rowwise NVSHMEM路径分配容量形状接收和combine缓冲区，但把有效行密集打包在前部。如果保留本地专家计数是 \((M_1,\ldots,M_{N_{\text{local}}})\)，grouped-GEMM偏移是 \(o_j = \sum_{i=1}^j M_i\)。只有 \([0,o_{N_{\text{local}}})\) 属于专家计算。未使用容量行位于每个专家区间之外，可能包含陈旧值。在该路径上，通信使用固定容量但grouped GEMM不处理填充行：第8和第9章描述的设备侧真实计数偏移分离了物理分配和逻辑工作。
- 在每个启用容量的无同步forward上，所有专家并行rank all-gather它们的请求split计数，并独立推导相同的确定性keep矩阵。当前策略按本地专家优先、源rank顺序展平计数，累积接纳路由直到达到 \(C_{\text{rank}}\)，并在每个源/专家split内保留前缀。恢复和combine掩盖尾部丢弃的路由。这使溢出有界且可复现，但排序可能影响哪些路由存活；容量评估应报告丢弃的分布，而不仅仅是总数。
- 总路由丢弃比例 \(\delta_{\text{route}} = \sum_{s,i} D_{s,i} / \sum_s KT_s\)。对于 \(K>1\)，这不是失去每个路由贡献的token比例。模型质量分析应分别报告失去至少一个路由的token、失去全部K个路由的token、以及丢弃移除的选中混合权重。

### 4. 共享rank预算丢弃的路由不超过匹配的专家预算（10.4）
- 两个容量策略可以在目的rank上预留相同的总行数，但接纳偏斜请求直方图的不同子集。
- 在完全匹配的总行数下，池化未使用容量的丢弃优势是代数性的。给定目的rank总预算B和独立专家预算 \(b_j\) 满足 \(\sum_j b_j = B\)，总丢弃 \(D^{\text{rank}} = [\sum_j C_j^{\text{req}} - B]_+\)，\(D^{\text{expert}} = \sum_j [C_j^{\text{req}} - b_j]_+\)，则 \(D^{\text{rank}} \leq D^{\text{expert}}\)。
- 共享rank预算因此**不能比相同总行数的独立专家预算丢弃更多路由**。当热专家超过其私有预算而邻居留下未使用行时，不等式严格。
- 这**不证明普遍更好的训练策略**：rank宽尾部丢弃可能保留不同token集合，并故意放弃更强的每专家工作负载边界。每专家容量是GShard和Switch Transformer的标准丢弃-填充公式。Megatron-Core同样记录了每专家容量因子和每专家-rank容量因子（用于其flex token dispatcher的HybridEP和NCCL-EP后端）。比较需要指定被比较后端和修订的容量策略。

### 5. 负载均衡范围是训练目标的一部分（10.5）
- **平衡批次**是用于构建请求硬频率向量的token集合。它不必与优化器批次重合，改变它会改变训练目标，即使语言建模批次、优化器和模型不变。
- 窄范围要求每个小token组均匀使用专家；宽范围允许一个序列、rank、域或microbatch内的不平衡，只要在平衡批次其他地方补偿。后者可以减少负载均衡和专业化之间的冲突（当microbatch小或域同质时）。
- 对于平衡批次T个token、N个路由专家、每token K个选择，\(f_i = C_i^{\text{req}}/(KT)\) 是专家i的请求路由比例，\(P_i = T^{-1}\sum_t p_{t,i}\) 是其平均路由分数。Switch风格LBL：\(\mathcal{L}_{\text{LBL}} = N\sum_i f_i P_i = N f^T P\)。硬频率 \(f_i\) 被视为常数；梯度流经 \(P_i\)。
- Table 19分离了五个相关范围：
  - **Instance**：每序列一个硬直方图，跨tensor和context并行分片归约，与每个分片的本地可微soft分数贡献配对。Olmo实现为instance。
  - **Rank-local microbatch**：当前rank的当前microbatch；不相关的本地序列可以补偿，而CP分片保持本地。实现为local_batch。
  - **Synchronized current microbatch**：当前硬计数在stage本地token平衡组上归约；每个rank贡献其本地soft项。每路由层forward一个N元素计数all-reduce。仅设计。
  - **GA-buffered online global**：同步计数在梯度累积中累积；microbatch m使用前缀到m。同样的all-reduce加上每router的N元素缓冲区。仅设计；类似于Megatron global_aux_loss。
  - **Exact optimizer-batch global**：所有rank和所有累积microbatch的最终硬计数和soft分数和。延迟backward、保留图或路由预传递；陈旧统计定义近似。未实现。
- 最后两行不可互换。在线全局变体使用累积硬计数和当前microbatch soft分数：\(\tilde{f}_{m,i} = \sum_{j=1}^m C_{j,i}^{\text{req}} / (K\sum_{j=1}^m T_j)\)，\(P_{m,i} = Q_{m,i}/T_m\)，\(\mathcal{L}_m^{\text{online}} = N\sum_i \tilde{f}_{m,i} P_{m,i}\)。一旦早期microbatch已backprop，其梯度不会在后续计数到达时重新计算。该方法在线扩展有效范围，但不是精确优化器批次目标，除非 \(M=1\)。
- 对比之下，精确优化器批次目标 \(\mathcal{L}_{\text{LBL}}^{\text{step}} = \frac{N}{K(T^{\text{step}})^2}\sum_i \text{sg}(C_i^{\text{step}})Q_i^{\text{step}}\)。每个microbatch的soft分数和现在由相同的最终计数向量加权。Olmo逐microbatch backprop，因此字面实现该目标需要保留每个图直到最终计数已知、执行额外路由预传递或替换陈旧统计。
- 同步组必须跟随router-token分片而非专家参数分片。预期的Olmo设计使用stage本地DP×CP组：它包括同一router层的不同数据和context并行token分片，排除其他流水线stage，并在专家本地切片前对全局专家标识符计数。在PP下使用WORLD会混合不同层，可能违反collective顺序；使用专家副本或放置组会回答不同问题。计数payload只有N个元素，但其collective每路由层和microbatch发生一次，成本由启动延迟和collective顺序而非字节决定。
- **范围选择改变专业化压力和系统行为**。更小的范围抑制即时局部偏斜，但可能阻碍专业化。更宽的范围允许局部偏斜批次，需要通信或延迟信息；全局平衡计数仍可能让一个专家并行rank瞬时过热。改变范围改变训练配方，包括其平衡压力和协调成本。

### 6. 辅助梯度和硬计数反馈是不同的控制器（10.6）
- Switch风格LBL添加一个可微项，其分离的请求计数成为router soft分数梯度上的系数。DeepSeek风格无辅助损失平衡改为把请求负载视为对**不可训练选择控制器**的反馈。
- 设 \(a_{t,i}\) 是用于选择的无偏量，\(\omega_{t,i}\) 是用于加权的无偏亲和度，\(b_i\) 是持久专家偏置。选择和混合加权使用 \(S_t = \text{TopK}_\delta(a_{t,i}+b_i, K)\)，\(w_{t,i} = \text{Normalize}_{j \in S_t}(\omega_{t,j})_i\)。
- 偏置改变哪些专家被选中，而它们的混合权重来自原始亲和度。在一个反馈窗口上，\(C_i^{\text{fb}} = \sum_t \mathbf{1}\{i \in S_t\}\)，\(\overline{C}^{\text{fb}} = \frac{1}{N}\sum_i C_i^{\text{fb}}\)。控制器在autograd外更新：\(b_i \leftarrow b_i + \gamma \text{sign}(\overline{C}^{\text{fb}} - C_i^{\text{fb}})\)。欠载专家收到正选择偏移，过载专家收到负偏移。更新作用于未来请求分配；它不观察下游容量策略保留了哪些路由。
- Olmo在偏置更新率正时启用该控制器。请求计数在一个训练批次的microbatch上累积。一个post-batch hook在最终backward后、优化器步前应用Equation 37，然后重置累加器。router的计数归约默认到WORLD进程组，除非显式配置平衡组。下一批次从无偏分数加持久偏置选择，而混合权重仍来自无偏亲和度。
- 在PP下，控制器需要stage本地平衡组：默认WORLD组混合不同router层的计数。本报告不对控制器的模型质量、稳定性、反馈范围行为或系统成本做任何声明。
- 当无LBL使用时，控制器移除平衡损失梯度及其与交叉熵的潜在干扰。其行为仍取决于更新率和反馈范围。大γ可能使负载在目标附近振荡；小值可能滞后于变化的路由器；宽反馈范围可能隐藏每序列或rank本地热点。DeepSeek-V3报告在其偏置控制器旁保留非常小的序列级辅助保护。其更新率和保护系数是配方选择而非通用常数。
- 当偏置反馈和LBL一起启用时，偏置影响LBL使用的请求计数：硬选择依赖 \(a+b\)，而LBL的soft均值仍使用无偏归一化分数 \(p\)。因此选中的专家可能与进入soft项的分数偏好的专家不同。系数 \(\lambda_{\text{LBL}}\) 和偏置更新率 \(\gamma\) 控制这些不同的反馈路径。

### 7. Token Gerrymandering：模型学会黑掉LBL目标（10.7）
- **LBL标量是有符号交叉项，不是平衡证书**。标准目标把请求硬路由频率耦合到平均soft router分数向量。在两个向量都以均匀负载为中心后，耦合是有符号交叉项，而非到均匀请求负载的距离。频繁选中的专家可以以小边际赢得许多token，而很少或从未选中的专家吸收soft mass却不赢——这就是Token Gerrymandering失败模式。
- 展开Equation 30，因为 \(f-u\) 和 \(P-u\) 都求和为零：\(\mathcal{L}_{\text{LBL}} = 1 + N(f-u)^T(P-u) = 1 + N^2\text{Cov}_{i \sim \text{Unif}([N])}(f_i, P_i)\)。协方差跨专家坐标在一个平衡范围内。如果硬和soft偏差指向同一方向，中心内积为正，损失超过1。如果任一向量均匀，或偏差正交，损失等于1。如果偏差反对齐，损失低于1。特别地，\(P=u \Rightarrow \mathcal{L}_{\text{LBL}}=1\) 对每个概率向量 \(f\)。因此**崩溃可以与完美平衡有相同的极限标量值**。更强地，兼容的反对齐构造得分优于完美平衡。
- **六token反例**：两个专家、top-1路由、六个token。分数矩阵：
  \[
  \begin{bmatrix} 1.0 & 0.0 \\ 1.0 & 0.0 \\ 0.4 & 0.6 \\ 0.4 & 0.6 \\ 0.4 & 0.6 \\ 0.4 & 0.6 \end{bmatrix}
  \]
  专家1赢前两个token，专家2赢后四个。请求硬和soft边际为 \(C^{\text{req}} = (2,4)\)，\(f = (1/3, 2/3)\)，\(P = (3/5, 2/5)\)。请求不平衡 \(I_{\text{max}}^{\text{req}} = 4/3\)，但 \(\mathcal{L}_{\text{LBL}} = 2(1/3 \cdot 3/5 + 2/3 \cdot 2/5) = 14/15 \approx 0.9333 < 1\)。**这个例子推翻任何将 \(\mathcal{L}_{\text{LBL}}\) 单调解释为请求路由不平衡的做法**：更低的值与更高的直接请求负载不平衡共存。
- **完美平衡不是全局分数级最优**：对于两个专家和top-1路由，固定请求负载x，\(\inf \mathcal{L}_{\text{LBL}}(x) = 2[x \cdot x + (1-x)\frac{1}{2}] = 1 - x + 2x^2\)。最小在 \(x=1/4\)：\(\inf_{x,\{p_t\}} \mathcal{L}_{\text{LBL}} = 7/8\)，\(f = (1/4, 3/4)\)。全局分数级下确界有1:3请求负载分割，而完美平衡值为1。
- **Token Gerrymandering扩展到许多专家**：选择A个活跃专家和D=N-A个死亡（从未选中）专家。在活跃专家中均匀路由token。对于 \(0<\epsilon<1\)，在路由到活跃专家j的token上，选择极限分数模式 \(p_{t,j} = (1+D\epsilon)/(D+1)\)，每个死亡专家 \(p_{t,d} = (1-\epsilon)/(D+1)\)，其他活跃专家 \(p_{t,r} \to 0\)，然后取 \(\epsilon \to 0^+\)。死亡专家集体吸收几乎所有soft mass，但无一被选中。活跃专家只赢1/A的token，因此 \(P_j \to 1/[A(D+1)] \Rightarrow \mathcal{L}_{\text{LBL}} \to N/[A(N-A+1)]\)。对于N=64、A=16，极限损失约0.0816，即使48个专家死亡且 \(I_{\text{max}}^{\text{req}} = N/4 = 4\)。选择 \(A \approx (N+1)/2\) 使构造值约4/N，而大约一半专家未使用。更尖锐的渐近比较取 \(A \approx \sqrt{N}\)：则 \(\mathcal{L}_{\text{LBL}} = O(N^{-1/2})\) 趋近零，而 \(I_{\text{max}}^{\text{req}} = \Theta(N^{1/2})\) 发散，几乎每个专家都死亡。
- **更大的范围不能修复代理**：改变平衡范围保持标量的局限性。对于任何 \(f\) 和 \(P\) 在同一token上归一化的范围，Equation 41仍成立。全局批次LBL给路由器更多token满足约束；它不会把 \(Nf^T P\) 变成全局请求负载的范数。Instance级平衡防止序列间取消，但不移除一个序列内的反对齐构造。

### 8. 梯度动态和联合目标（10.8）
- 请求计数是分离的，因此在top-K分配不变的区域，\(f\) 是常数。对于top-1 softmax logits \(z_{t,i}\)，\(\partial \mathcal{L}_{\text{LBL}}/\partial z_{t,i} = \frac{N}{T} p_{t,i}(f_i - f^T p_t)\)。对于每个token，辅助梯度把soft mass转向请求负载 \(f_i\) 低于分数加权平均的专家。这是预期的平衡压力。任务偏好、频繁选中的专家仍可以以任意小边际保持赢家，而冷或死亡专家吸收大部分可微mass。梯度因此可能改善代理快于改善请求选择直方图。
- 路由边界使动态不连续。当两个分数交叉时，硬向量 \(f\) 突然改变，梯度场重新计算。共享路由器可能交叉、循环或避开上述极限分数表。理论建立可行目标几何；它本身不证明SGD达到稳定的gerrymandered路由模式。
- 与训练的联系只有在恢复辅助系数后才出现。写优化目标 \(\mathcal{L}_{\text{train}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{LBL}}\mathcal{L}_{\text{LBL}} + \mathcal{L}_{\text{other}}\)。比较路由转换前后同一评估批次、固定损失归一化的模型。如果转换伤害语言建模但降低LBL，则 \(\Delta \mathcal{L}_{\text{CE}} > 0\)，\(\Delta \mathcal{L}_{\text{LBL}} < 0\)。转换后模型有更低标量目标当且仅当 \(\Delta \mathcal{L}_{\text{train}} < 0 \Leftrightarrow \lambda_{\text{LBL}}(-\Delta \mathcal{L}_{\text{LBL}}) > \Delta \mathcal{L}_{\text{CE}} + \Delta \mathcal{L}_{\text{other}}\)。
- **LBL系数是否高取决于可达路由转换的净CE和其他项成本、贡献辅助损失的路由层数、实现的层和microbatch归一化；没有通用数值阈值**。更大的系数不改变LBL单独的极小值；它改变哪些妥协降低联合目标。当这种妥协获胜时，可观察模式是代理黑客签名：优化目标下降，同时语言建模损失和请求不平衡都恶化。这个前后比较不是优化器动态定理：动量和随机梯度不必降低每个训练批次的瞬时损失，不同批次的损失不定义上述delta。

### 9. 可达崩溃的经验签名（10.8.1）
- **检查点分支测试**：48层、64专家、top-4 MoE。原始轨迹使用instance级LBL，\(\lambda_{\text{LBL}} = 0.05\)。在step 17,000（71.3B训练token），在观察到分歧之前，第二个轨迹重新加载相同的模型和优化器检查点，并把系数改为0.005。这种干预比独立从头系数扫描更紧密地控制起点。
- 在这些运行中dispatch是无丢弃的，因此请求计数也是执行的专家负载。Block 0是稠密的，所以记录的全局LBL是47个MoE块的和；记录的全局负载不平衡是这些块和分布式rank上最差的max/mean专家计数。
- **结果**：高系数轨迹最终发展出恶化的CE和急剧上升的最差块/rank max/mean专家计数不平衡，即使其未缩放LBL下降。低系数分支继续改善CE，而其LBL和不平衡保持稳定。
- **早期和晚期窗口之间**：高系数轨迹把未缩放LBL和降低约12%，而最差负载不平衡增加超过一倍，CE恶化；低系数分支改善CE，其LBL保持在平衡参考附近，不平衡不上升。效果不限于一层：高系数轨迹上所有47个MoE块的中位不平衡增加，在分支区间内其未缩放LBL和最差负载不平衡有Spearman相关 **-0.87**。
- **重建目标下降**：在相同窗口上，有效加权LBL贡献从2.343降到2.064，足以让重建优化目标从4.820降到4.591（-4.8%），尽管CE回归。Olmo通过自定义autograd项注入LBL，而非加到单个monolithic forward-loss标量。因此绘制的目标从单独记录的CE、系数加权LBL和LM-head z-loss重建。Router z-loss在这些运行中禁用。
- **这建立了该配置下预测的代理黑客签名的可达性**：训练可以降低有效目标，同时使语言建模和路由工作负载都恶化。它**不定位通用系数阈值或建立失败发生频率**。这些也是随机训练批次曲线，而非在一个固定批次上重新评估的损失，归档指标不包含同范围 \(f\) 和 \(P\) 向量。将轨迹归因于精确硬/soft反对齐构造需要Equation 41的中心项，或来自从未选中专家的soft mass和top-K-top-(K+1)边际的等价证据。**更低的LBL标量不证明更平衡的专家工作负载**。

### 10. 测量路由瞬态和结果（10.9）
路由是非平稳的，尤其在训练早期。路由器可能从近随机分配经过急剧瞬态，然后到达更稳定的分布，容量利用率和步时间可能随之移动。均匀或随机专家分配对于隔离乐观平衡系统路径有用，但不能替代训练路由。解释吞吐量因此需要知道路由是人为平衡、早期瞬态还是来自声明的稳定训练窗口。三个诊断问题连接这些路由条件到模型和系统结果：
- **路由器请求了什么，容量接纳了什么？** \(C^{\text{req}}\) 记录容量前选中的top-K路由，\(C^{\text{keep}}\) 记录接纳用于专家执行的行。当无路由丢弃时两个硬直方图重合。否则两个都需要。路由丢弃率、失去至少一个或全部选中路由的token比例、丢弃移除的选中权重、接收缓冲区利用率描述容量如何改变工作负载和移除模型贡献。
- **哪些专家或rank成为瓶颈？** 请求专家计数的max/mean和全分布统计、从未选中专家数、一个专家并行rank上的最大请求负载区分专家集中度和rank压力。对应的保留计数统计描述实际运行的工作。Grouped-GEMM和步时间连接保留计数到计算；源-目的请求矩阵和rank等待连接需求和接纳工作到通信和straggling。
- **平衡改善了，还是只有代理改善了？** Soft均值 \(P\) 概括可微router mass，而非选中或执行的路由。诊断Token Gerrymandering需要同一路由层和负载均衡范围的请求硬比例 \(f\) 和soft均值 \(P\)。它们的中心内积，连同 \(\|f-u\|_2\) 和 \(\|P-u\|_2\)，分离反对齐与每个偏差的幅度；top-K-top-(K+1)边际和从未选中专家上的soft mass提供互补证据。仅Pearson相关不够，因为当任一向量均匀时它未定义，并丢弃决定LBL的幅度。
- **对优化目标的影响取决于层和microbatch归一化后的有效LBL贡献，以及每个启用的辅助项**。未缩放LBL曲线旁边是CE可以推翻标量作为平衡证书的使用，但不能建立优化器为什么偏好转换。

### 总结
第10章的核心是：**路由决策既是模型选择也是分布式工作请求，请求的路由和实际执行的路由在容量溢出时是不同的对象**。负载均衡机制（LBL、偏置控制器）影响未来请求，容量限制当前请求。Switch风格LBL是一个**有符号交叉项，不是平衡证书**——它可以下降而请求路由变得更不平衡，这种失败模式称为Token Gerrymandering。报告通过理论构造和检查点分支训练实验证明，模型可以学会黑掉LBL目标：降低标量损失的同时使语言建模和实际负载不平衡都恶化。诊断路由需要直接检查请求和保留的硬计数，而非仅看辅助标量；范围选择（instance、local batch、synchronized、GA-buffered、exact optimizer-batch）是训练目标的一部分，改变它会改变平衡压力和协调成本。

# 11
第11章讲的是 **MXFP8 训练**。核心观点是：MXFP8（一种带共享块缩放因子的8位浮点格式）可以**加速足够大的 GEMM、减少选定保存激活的存储、并缩小专家通信负载**；但它也引入了量化、缩放布局、保存激活、专家传输和每次优化器更新后权重刷新等额外工作。**持久训练状态内存几乎不变**，因为 FP32 主权重和优化器状态仍然保留。

以下是第11章的核心内容：

### 1. MXFP8 训练的收益（11.1）
MXFP8 可以加速大 GEMM、缩小选定保存激活、并减轻专家通信负载。持久内存略微增加：该配方在 FP32 主权重和优化器状态之外，保留两个量化权重方向。

- **更快的 GEMM（11.1.1）**：BF16 GEMM 每个输入值用2字节，走 BF16 Tensor Core 路径。Olmo MXFP8 配方每个值用1个 E4M3 payload 字节加块缩放因子，在 Blackwell GPU 上走更高吞吐的 FP8 Tensor Core 路径。峰值 Tensor Core 规格在 Hopper 和 Blackwell 上都列出精确的 **2× FP8 对 BF16 比率**。但这是算术上限，不是端到端加速：量化（Q）、反量化（DQ）、缩放构建、布局转换、内核启动、小 GEMM、通信和所有非 GEMM 工作仍在步时间线上。可达加速取决于形状。大稠密 GEMM 可以摊销操作数量化和缩放布局工作；路由层可能呈现许多更小的专家 GEMM，同样的固定工作占内核时间更大比例。权重量化更容易摊销，因为其缓存在优化器更新后重建，并在后续 microbatch 中重用；激活量化每次调用都要支付。

- **更小的保存激活（11.1.2）**：对于32个值的块，名义 MXFP8 表示包含32字节 E4M3 qdata 和1字节 E8M0 缩放。忽略块布局填充，每值存储 \(B_{\text{MXFP8}} = 1 + 1/32 = 33/32\) 字节，相比每 BF16 值2字节。**名义减少约 48.4%**。如果另一个算子已经保持相同的 BF16 激活存活，添加 MXFP8 副本反而多花 33/32 字节每值。实现必须确定另一个算子是否已经保留每个 BF16 张量，再选择其保存精度。在注意力路径中，QKV 投影和输出投影使用不同的保存策略，因为它们的 BF16 输入由反向图的不同部分保留。

- **更小的 dispatch 和 combine payload（11.1.3）**：Rowwise EP 通常为每个路由的 token-专家分配移动一个隐藏行。宽度 d 的 BF16 行携带 2d payload 字节。当 d 是32的倍数时，其名义 MXFP8 表示携带 \(d + d/32 = 33d/32\) 字节，**行 payload 减少 48.4%**。这不会把整个通信操作减半：路由索引、路由权重、计数和同步不变。Qdata 和缩放因子也需要自己的目的地和传输。MXFP8 减少 dispatch 和 combine 的数值 payload，当节省的传输时间超过增加的量化、缩放和传输管理工作时有用。

- **持久训练状态内存（11.1.4）**：每个线性权重在两个方向被消费：forward 用 \(W^T\)，dgrad 用 \(W\)。每个方向需要自己的 qdata 和缩放布局。这些称为 **MXFP8 计算权重缓存**，或本节简称权重缓存。名义存储下，两个 MXFP8 视图需要 \(2 \times 33/32 = 2.0625\) 字节每原始权重值，**比一个2字节 BF16 计算权重多 3.125%**，还没算块缩放填充。优化器还保留 FP32 主权重和 FP32 优化器状态。MXFP8 缓存初始化后，完整 BF16 初始化锚点可以释放，但两个缓存取代它。**MXFP8 本身不能移除持久训练状态内存墙**。EP、PP 和分布式优化器分片仍负责划分参数、梯度和优化器张量。

### 2. 理解 MXFP8 格式（11.2）
MXFP8 张量不仅仅是1字节 E4M3 payload。其 E8M0 缩放因子、共享每个缩放的 payload 值数量、以及特定操作数角色消费的物理缩放布局同样重要。

- **量化、反量化和 Swizzle（11.2.1）**：对于 BF16 块 x，量化选择2的幂缩放 s 并存储 \(q = \text{E4M3}(x/s)\)，\(\hat{x} = sq\)。Qdata q 和缩放 s 一起编码一个 MXFP8 张量；单独任何部分都不可用。反量化在算子需要 BF16 或 FP32 值时应用第二个关系。相邻32值输入块关联的缩放顺序不一定是 GEMM 所需的块顺序。Scaled matrix-multiply 内核消费为 Tensor Core 访问选择的 swizzled 缩放布局。因此量化有两个不同任务：计算缩放和 qdata，然后为内核使用的操作数角色和矩阵布局排列缩放。Rowwise 通信可能使用与 scaled GEMM 不同的可寻址缩放布局。

- **缩放粒度（11.2.2）**：共享一个缩放的值的数量影响数值精度和存储成本。张量宽缩放存储便宜但必须覆盖张量中最大值。每行或每通道缩放更紧密跟踪变化，但元数据和转换成本更高。块缩放介于两者之间。OCP MX 规范允许 E4M3 和 E5M2 payload 格式。Olmo 使用 **E4M3 MXFP8 变体**：每相邻32个 E4M3 值共享一个2的幂 E8M0 缩放。更小的缩放组减少任何一个缩放必须覆盖的范围，但也增加必须产生、移动和排列的缩放数量。32值组因此既是数值配方的一部分，也是系统接口的一部分。形状可除性和缩放布局不是可选的内核细节。

- **原生 Blackwell MXFP8 GEMM（11.2.3）**：原生块缩放把 E8M0 缩放在矩阵操作内部应用，避免 GEMM 前单独物化反量化操作数。它加速 scaled matrix multiplication 本身；软件仍决定值多久转换进出 MXFP8。这些转换是 11.3 节检查的第一个挑战。

### 3. MXFP8 训练中的挑战（11.3）
在原生块缩放 GEMM 周围，训练系统必须为 forward、dgrad 和 Wgrad 产生正确方向的操作数；通过 autograd 传递 qdata 和缩放；在每次优化器更新后刷新派生权重缓存；并避免支付 Q、DQ 或缩放 swizzle 比必要更频繁。

- **量化和布局开销（11.3.1）**：对于一个候选 GEMM，MXFP8 更快仅当 \(T_Q + T_{\text{layout}} + T_{\text{MXFP8 GEMM}} + T_{\text{DQ}} < T_{\text{BF16 GEMM}}\)。不是每个项在每个路径上都存在。缓存权重避免每个 microbatch 的 Q，返回 BF16 的 scaled GEMM 可能不需要单独的 output DQ 内核。保存的激活或通信行在产生时需要 Q，如果消费者需要 BF16 则需 DQ。这些成本不在 Tensor Core 峰值比率中。交叉点取决于矩阵维度和专家负载。稠密 linear 通常产生几个大 GEMM；MoE grouped GEMM 把 token 分给专家，可能太小或不均匀，无法摊销转换和启动开销。**预量化 MXFP8 在更小尺寸上超过 BF16**；包含转换的执行交叉更晚。小方形投影在单个 B300 扫描中无法恢复转换成本。

- **Forward、Dgrad 和 Wgrad 需要不同操作数（11.3.2）**：对于线性层，\(Y = XW^T\)，\(\nabla_X = \nabla_Y W\)，\(\nabla_W = \nabla_Y^T X\)。Forward 和 dgrad 使用相同的权重参数但相反的矩阵方向。Olmo 因此存储一个预量化 RHS 缓存用于 \(W^T\)，另一个用于 \(W\)。它们派生自一个 FP32 主权重，必须一起刷新；它们不是独立参数。激活有类似的布局问题。在 forward 中，X 是左手操作数。在 Wgrad 中，保存的 X 是 \(\nabla_Y^T X\) 的右手操作数。LHS 和 RHS 缩放布局不可互换，因此为 forward 量化的激活不能自动重用于 Wgrad。当 Olmo 为 Wgrad 以 MXFP8 保存 X 时，它显式产生 RHS 导向的表示。稠密 MXFP8Linear 对 forward、dgrad 和 Wgrad 使用 scaled MXFP8 操作。当前 routed grouped-Wgrad 路径不同：它反量化所需操作数并使用 BF16 grouped matrix multiplication。测试的自然 grouped-Wgrad 收缩和缩放布局在测量的开发形状上更慢。

- **Autograd 必须把 qdata 和缩放作为一个值传递（11.3.3）**：PyTorch autograd 通常把一个张量视为一个可微值。MXFP8 改为把一个 BF16 张量编码为 qdata 和缩放。自定义 autograd 接口必须一起携带或保存两个组件，记住它们的布局，并产生原始 BF16 张量的梯度。它不能单独暴露任一组件，就像它是激活一样。这个接口还移除可避免的转换。在默认融合 routed 路径中，相邻 backward 阶段在一个自定义 autograd 区域内传递显式 qdata 和缩放。MXFP8 张量包装器可以在拆分算子之间携带相同的 qdata 和缩放对。当相邻布局一致时，消费者直接使用该对，避免 MXFP8 → BF16 反量化紧接着 BF16 → MXFP8 重量化。

- **DDP 必须感知 MXFP8（11.3.4）**：Olmo 的 DDP 实现遵循每个参数组的同步和精度策略。它还必须管理 MXFP8 权重缓存刷新：qdata 和缩放缓存不是普通 nn.Parameter 对象，绝不能直接更新。Olmo 用 FP8WeightStore 表示每个 MXFP8 权重参数。该存储记录参数名和形状、所需缓存方向、以及高精度梯度接收器。在精度策略下，BF16 Wgrad 输出累积到 FP32 梯度缓冲区，并在参数的副本组上归约。分布式优化器然后更新分片的 FP32 主权重。初始化和每次优化器 copy-back 后，Olmo 重建本地权重值并重建所有所需 MXFP8 缓存。训练恢复和仅模型训练加载也在首次使用前执行此刷新。BF16 初始化锚点可以在 FP32 主权重和缓存存在后释放。它不是第二个真相来源。如果主权重前进到步骤 t+1 而缓存留在步骤 t，下一次 forward 使用前一个缓存。

- **缩放选择是训练配方（11.3.5）**：缓存刷新决定权重何时量化；缩放选择决定它们能表示的范围和间距。OCP MX v1.0 规范和 NVIDIA 训练配方不同地选择 E8M0 缩放。OCP 基线转换首先把块最大值向下舍入到2的幂并除以 \(2^8\)（E4M3 可表示的最大2的幂）。Round-ceiling（rceil）配方改为除以实际 E4M3 最大值448，并把结果缩放向上舍入到2的幂。**rceil 规则选择最小的2的幂缩放，防止块最大值超过448**。floor 规则可能选择细一倍的缩放，但当归一化块最大值高于448时最大值饱和。例如 a=500，floor 选择 s=1 并在448裁剪，而 rceil 选择 s=2 并避免裁剪。OCP v1.0 说其 floor 风格机制应被支持，同时允许其他转换算法。NVIDIA 实验识别缩放舍入为训练配方选择，并报告向上舍入比率避免 floor 配方观察到的退化。Olmo 实现两种模式并**默认使用 rceil**，匹配 Transformer Engine 文档中的缩放规则；floor 保留用于受控比较。为了测试这种局部转换差异是否影响训练，报告 fork 一个31层、8.36B 活跃/166.72B 总 MoE，从 step-6000 检查点开始，三个分支分别使用 BF16、MXFP8 rceil 和 MXFP8 floor。**方向与 NVIDIA 配方研究一致：round-ceiling 缩放跟随更高精度基线，而 floor 缩放产生可见损失退化**。

### 4. Olmo 的 MoE MXFP8 配方（11.4）
优化器保持权威主权重在 FP32。Forward 和 dgrad 使用 MXFP8 权重缓存。自定义 autograd 区域在普通模型边界接受和返回 BF16，而选定内部激活和 backward 梯度保持 MXFP8。Wgrad 结果累积到 FP32 梯度缓冲区；梯度归约、裁剪和优化器更新也以高精度执行。下一次 forward 使用从更新后的 FP32 主权重重建的缓存。

- **路由专家（11.4.1）**：路由路径结合 MXFP8 计算与 rowwise EP。在 forward 中，router 产生 token-专家分配。Dispatch 把每个选中的 BF16 token 行量化为 qdata 和缩放，并把那些组件放置在目的专家缓冲区。up/gate grouped GEMM 消费 dispatched 激活和缓存 MXFP8 专家权重。一个融合 SwiGLU 加量化步骤产生 down 投影所需的隐藏表示，无需单独的 BF16 到 MXFP8 传递。down grouped GEMM 然后产生 BF16 专家输出。该行被量化为 combine 传输，combine 在原始 rank 上重建路由加权 BF16 token 结果。Backward 按数据依赖反向。Combine backward 应用路由权重，同时量化输出梯度以传输到持有选中专家的 rank。专家 grouped GEMM 使用方向特定的 MXFP8 权重缓存。在融合 autograd 区域内两个相邻 backward 阶段布局一致的地方，它们的 qdata 和缩放直接传递，避免 DQ-Q 循环。Routed Wgrad 当前反量化保存的操作数并使用 BF16 grouped matrix multiplication，然后把结果权重梯度累积到高精度接收器。Dispatch backward 把输入梯度返回到原始 token rank。**路由专家配方因此是混合精度**：MXFP8 在 scaled GEMM 或传输受益的地方，BF16 在普通模型接口和当前 grouped-Wgrad 收缩，FP32 用于累积梯度、FP32 主权重和优化器状态。

- **稠密和共享专家 linear（11.4.2）**：同样的缓存和更新方案适用于路由专家之外。Olmo 用 MXFP8Linear 替换选定的注意力投影和共享专家 linear。每个权重有从 FP32 主权重派生的 forward 和 dgrad 缓存，Wgrad 路由到与 DDP 优化器相同的高精度累积路径。保存输入策略是算子特定的。打包 QKV 投影以 MXFP8 RHS 布局保存其 Wgrad 输入。注意力输出投影保持其 Wgrad 输入在 BF16，因为周围注意力图已经保持相关 BF16 激活存活；添加 MXFP8 副本不会提供相同内存收益。注意力投影因此使用算子特定的计算和保存激活精度。共享专家使用相同的 forward/dgrad 缓存原则，但其形状和副本组遵循共享专家参数组而非路由专家组。这里评估的配方使用一个共享专家，MXFP8-only 计算权重存储，两个共享专家 linear 都以 MXFP8 保存其 Wgrad 输入。

- **无 MXFP8 计算的 MXFP8 激活保存（11.4.3）**：存储精度和计算精度是独立选择。Olmo 的保存张量 hook 可以把选定的 BF16 激活，包括为注意力 backward 保存的 query、key 和 value 张量，打包为 MXFP8，并仅在 backward 消费时反量化。周围 forward GEMM 不需要使用 MXFP8 就能让该机制减少保存激活内存。只有当打包张量取代否则会存活的 BF16 张量时，该选项才有收益。它还用 forward 期间的 Q 和 backward 期间的 DQ 换取更低峰值内存。存储-only MXFP8 因此是独立于 MXFP8 计算的配置选择。

- **内核问题和融合（11.4.4）**：MXFP8 创造有用的融合机会，因为中间值通常需要在其下一个消费者之前转换。集成路由路径融合 SwiGLU 与行量化，combine backward 融合路由加权与梯度量化。两者都避免写大 BF16 中间值只是为了再次读取它做 Q。权重缓存类似地把权重量化从 microbatch 路径移到 post-update 边界。当前配方分别传输 qdata 和缩放。配对或打包的 qdata 加缩放传输和直接 weighted-quantize 加传输内核是评估配方之外的**原型**。对于 routed Wgrad，全局 DQ 后接 BF16 grouped GEMM 在测量的开发形状上比自然 MXFP8 收缩更快，其收缩维度和缩放布局与原生块缩放操作对齐不好。

### 5. 吞吐量基准（11.5）
比较四种模式以分离注意力投影贡献与组合 MLP 和 EP 贡献：BF16 参考；注意力 QKV 和输出投影的 MXFP8；稠密、共享和路由 MLP 加上 MXFP8 rowwise EP 传输的 MXFP8；以及组合配方。图59报告一个受控的四 B300 实验。

- 量化注意力投影单独在这个形状给 modest 收益：量化和布局工作抵消部分 GEMM 节省。
- **MLP 和 EP 路径提供几乎全部收益**。它加速大稠密和专家 GEMM，并把固定 rowwise EP 缓冲区分配从 BF16 的 5.00 GiB 降到 MXFP8 qdata 和缩放的 2.836 GiB。
- 组合两条路径给出最高吞吐量，**约比 BF16 参考高 21%**，以及最低峰值活跃内存。
- rank-0 剖析支持该归因。MXFP8 目标的三个家族占 BF16 内核时间的65%，一旦 MLP 路径量化，下降四分之一到一半，而增加的转换工作花费 BF16 内核时间的十分之一。非目标家族贡献小得多的减少。
- 这些短性能运行验证系统比较，不是长期训练质量。它们的第一个记录损失在匹配初始化下相同，前几个梯度范数接近，而 11.3.5 节的更长 continuation 实验提供所选缩放配方的训练轨迹证据。

### 章节要点
MXFP8 的计算、激活内存和通信收益取决于 Q/DQ、缩放布局、缓存刷新和携带 qdata 与缩放一起的 autograd 接口的成本。Olmo 保持一个 FP32 主权重为权威，并把每个 MXFP8 表示视为派生缓存或 payload，因此持久训练状态内存不缩小。在测量的四模式消融中，**MLP 和专家传输路径提供几乎全部端到端吞吐量收益**，组合配方也降低峰值活跃内存。

# 12
第12章讲的是**拓扑无关的检查点保存与加载**。核心观点是：**检查点张量应该独立于 rank 放置**——检查点记录的是模型和优化器张量本身，而不要求下一次运行使用相同的 rank 布局。拓扑无关的检查点张量和加载时重分片也是 Universal Checkpointing 和 PyTorch Distributed Checkpoint 的明确目标。

以下是第12章的核心内容：

### 1. 检查点保存的内容
Olmo 保存：
- **FP32 主权重**
- **FP32 优化器状态**
- **少量优化器和训练器元数据**（用于继续运行）

在 MoE 中：
- 稠密张量在 DP 上分片
- 专家张量在 EP-MP 和 EP-DP 上分片
- 层在 PP 上分片

**改变这些度只改变每个 rank 持有哪个切片，不改变底层张量值。**

Table 27 列出了训练检查点的内容。总大小约 \(12P\) 字节（\(P\) 是总参数量），因为检查点包含一个 FP32 主权重数组和两个 FP32 Adam 动量数组。以 166.7B 参数的检查点为例，文件大小为 1,863.33 GiB，与三个 FP32 数组大小之和（约 12P 字节）相差不到 0.04 GiB。所有剩余检查点内容都装在这个差值里。拓扑变化改变每个 rank 写入的文件和 chunk，但不改变主导的 12P payload。

### 2. 检查点张量是拓扑无关的（12.1）
Olmo 通过以下信息标识每个全局检查点张量：
- **稳定的 key**
- **全局形状**
- **dtype**
- **张量角色**（例如主权重或优化器动量）
- **规范元素顺序**
- **全局张量内的偏移**

物理检查点文件可能仍然包含由保存拓扑塑形的 chunk；**拓扑无关性来自于描述这些 chunk 属于全局张量的哪个位置**。例如，从 EP8 变为 EP4 改变每个 EP-MP rank 持有的专家数量，但不改变专家身份或其顺序。FP32 主权重和优化器状态被持久化，而 BF16 计算权重、MXFP8 计算权重缓存、通信缓冲区和进程组是为活动运行派生的。

### 3. 低内存在线转换（12.2）
保存时：
- 稠密张量已经以其检查点 DTensor 布局暴露。
- 专家张量使用一个**仅检查点的扁平视图**，该视图排序本地 EP-MP 专家分片并记录 EP-DP 分片或复制。
- 在正常路径中，该视图**别名**活动优化器存储。
- 分布式检查点写入器序列化每个 rank 的本地 chunk 及其全局坐标，**无需先在 GPU 上收集完整专家张量**。
- PP 从每个 stage 贡献全局命名的层 key，而不是在这些 key 中编码 PP rank ID。

在一个受控 FP8 开发运行中，保存时峰值分配和保留内存保持在其保存前的值 93.1 和 121.4 GiB；这是仅保存侧测量。

加载时：
- 目标运行首先构造其请求拓扑所需的分片。
- 读取器在 CPU 上暂存保存的 chunk，复制这些目标所需的交集，并恢复分布式优化器维护的 FP32 主权重。
- 直接训练加载然后重建 BF16 计算权重和 MXFP8 计算权重缓存。

### 4. 拓扑变化和模型转换（12.3）
**拓扑无关加载改变放置，不改变模型 schema**。源和目标必须在参数名、形状、张量角色和规范顺序上一致。

- 改变 DP、EP、EP-DP 或 PP 是**拓扑变化**，重新分配相同的全局张量。
- 改变专家数量、隐藏宽度或层结构是**模型转换**。

因此，一个检查点可以在不同的 DP、EP 或 PP 布局下恢复或调整实验，并且可以在没有单独的全检查点 GPU 转换作业的情况下检查或转换。

### 总结
第12章的核心是：**检查点张量独立于 rank 放置**。Olmo 保存 FP32 主权重、FP32 优化器状态和少量元数据，用稳定 key、全局形状、dtype、角色、规范顺序和偏移来标识每个全局张量。物理文件可以按保存拓扑分块，但拓扑无关性来自描述这些块在全局张量中的位置。保存时使用别名活动优化器存储的扁平专家视图，**无需在 GPU 上收集完整专家张量**；加载时在 CPU 上暂存并只复制目标拓扑所需交集。改变 DP、EP 或 PP 是拓扑变化，重新分配相同全局张量；改变专家数量、隐藏宽度或层结构是模型转换。因此，一个检查点可以在不同并行布局下恢复或调整实验，无需单独的全检查点 GPU 转换作业。

# 13
第13章讲的是**激活重计算（Activation Recompute）**。核心观点是：**重计算把保留的激活内存换成重复的前向计算**。持久训练状态（参数、梯度缓冲区、优化器状态）由模型及其分片决定，但保存的激活不同——它们随 rank microbatch、序列长度以及尚未执行 backward 的块数增长，并主导峰值内存的瞬态部分。激活检查点通过只保留检查点区域的边界输入，而不是所有内部前向激活，来减少这个组件。在区域 backward 之前，前向操作被重计算以重新生成 backward 所需的值。

以下是第13章的核心内容：

### 1. 重计算的基本权衡
- **持久训练状态**：由模型和分片决定，固定不变。
- **保存的激活**：随 rank microbatch、序列长度、未执行 backward 的块数增长，主导峰值内存的瞬态部分。
- **重计算**：丢弃选定前向激活，在 backward 前重新计算，用额外计算换更低峰值内存。
- 重计算量取决于检查点实现：PyTorch 的 non-reentrant 变体在重新生成 pending backward 所需的所有张量后**停止重计算**，而不是必然执行整个检查点区域。

### 2. 选择重计算粒度（13.1）
检查点区域的选择决定保留哪些激活和重复哪些操作。DDP 训练栈通过模型配置在块级和子块级区域之间选择（Table 28）：

- **Per-block recompute**（生产配方称 per-layer recompute）：包裹每个 Transformer 块，backward 一次只持有一个块的重生成激活。
- **Chunk recompute**：把整个块堆栈作为单个区域：只保留 embedding 输出，backward 时从该边界重计算整个堆栈。
- **Selected-block recompute**：只包裹按 key 命名的块。
- **Attention region**：包裹块内的注意力子区域。
- **MoE expert region**：在块状 all-to-all EP 路径上，包裹 dispatch 之后的路由专家计算和 unpermute。

栈一次接受一个块级策略，TBO 拒绝启用 per-block recompute 的配置。

**重计算必须确定性才能正确**。包装器不 snapshot 随机数生成器状态：DDP 块按构造拒绝 dropout，本报告所有配方中 router jitter 被禁用，因此重计算的前向是保留边界输入的纯函数。DeepEP v2 路径额外用 reentrant checkpoint 变体在编译下验证，它总是重计算完整区域。

### 3. 重计算路由块会重复其通信（13.2）
- 对于**稠密块**，重计算重复本地计算。
- 对于**路由块**，检查点区域包含 router、dispatch、专家计算和 combine，因此重计算还会在 backward 期间**重新执行专家并行通信**。重计算的前向从相同边界输入重现相同的分数和相同的 top-K 路由，因此重新执行的 dispatch 把相同的行移动到相同的目的 rank。路由块的内存-时间权衡因此**计算重复传输，而不仅仅是重复 FLOPs**，下面的测量成本包括两者。

**检查点还改变 rowwise 路径的缓冲区策略**。第5.7节的 lease 系统存在是为了保持对称内存 payload 从 forward 到其 backward 消费者存活。在检查点前向下，第一遍丢弃其中间值，重计算遍在它们被消费前立即重新生成 payload。Rowwise 路径因此**检测它正在检查点区域内运行，并从 leased 对称缓冲区切换到 per-call scratch 缓冲区**用于 combine 输出，而不是持有保存内容不会被任何 backward 读取的池块。

**指标只累积一次**。Router 统计、负载均衡指标和辅助损失累加器是 forward 副作用，重计算的前向会把每个路由 microbatch 计数两次。检查点上下文因此区分原始 forward 和重计算，router 和 rowwise 路径**只在原始遍累积指标和辅助损失统计**。这保持第10章的平衡范围核算在任何重计算策略下不变。

**router 中有一个独立于块策略的重计算机制**。Router 从块的 BF16 激活的 FP32 cast 计算其 logits。保存该 cast 会为每个路由 token 保留一个4字节副本，仅用于 router linear 的 backward，因此 router 通过一个 output-discard checkpoint 物化 FP32 输入：存储在其 logits 产生后释放，并在 router linear 的 backward 消费它之前立即重新生成。BF16 激活仍然是唯一持久副本。

### 4. 与流水线调度的组合（13.3）
- 在流水线调度中，一个 stage 为每个在途 microbatch 保留激活，因此其激活占用是**在途数量与每 microbatch 占用量的乘积**。
- 重计算缩小第二个因子：检查点其块的 stage 为每个在途 microbatch 持有边界输入，而不是完整激活集，代价是在调度 backward 阶段重计算那些块。
- 这是生产 Ultra 操作点运行的 regime：在 58B 活跃参数、PP8 下，第14章配方结合 MXFP8 与 per-layer recompute 以保持在内存预算内。
- 重计算还可以重复通信：重新生成所需激活可能需要重新运行 dispatch 和 combine。

### 5. 测量的内存-吞吐量权衡（13.4）
在一个匹配的四 GPU 训练运行中测量全 per-block recompute（Table 29）：

- **吞吐量**：正常训练 54.68K tokens/s/GPU，块重计算 43.22K tokens/s/GPU，**低 20.95%**。
- **峰值活跃内存**：正常 103.03 GiB，块重计算 76.90 GiB，**少 26.13 GiB（25.36%）**。
- 持久状态（参数、梯度缓冲区、优化器状态、持久缓冲区）在两种模式下相同，62.21 GiB；因此减少完全落在瞬态激活部分，从 40.82 降到 14.69 GiB（**减少近三分之二**）。

**剖析显示哪些工作重复**：正常 train_batch 包含64个投影块前向范围（8个块跨8个 rank-local microbatch）。Per-block recompute 把这个计数提高到128，因为每个块前向在 backward 期间被重计算，对于7个路由块，每次重计算包括 dispatch 和 combine。求和的 GEMM 和注意力内核持续时间增加24.8%，而投影的 rank-0 GPU 跨度增加26.7%，与独立测量的每有用工作量时间增加26.5%密切匹配。

**全 per-block recompute 在以下情况有用**：26.13 GiB 的减少使更大的 microbatch、更深的流水线 stage 或否则无法容纳的模型成为可能，Ultra 生产配方就是这样使用它的。当内存已经容纳时，测量的 20.95% 吞吐量成本倾向于保留激活或从 Table 28 选择更窄的检查点区域。报告不对 chunk、selected-block 或 sub-block 策略做时间声明；它们的检查点机制相同，但区域边界和保留输入不同。

### 6. 选择重计算策略（13.5）
瞬态内存也可以通过 microbatch 大小和激活精度减少：
- **更小的 rank microbatch**：一次减少所有保存激活，但把 grouped GEMM 推向第9章的吞吐量交叉点，因为更少行到达每个专家。
- **MXFP8 激活保存（第11章）**：把选定保存激活存为 qdata 和缩放而不是 BF16，缩小它们而不重复任何前向工作。
- **重计算**：完全移除保存激活，代价是重计算区域的前向时间。

Ultra 配方结合 MXFP8 计算与 per-layer recompute 以保持模型在设备内存内。

选择区域从需要释放多少内存和哪些操作会重复开始。有用的起点是**满足内存预算的最小区域，最好排除专家并行传输**。Table 28 的子块区域重复注意力或路由专家计算和 unpermute，两者都不重复专家并行传输。Selected blocks 以与命名块比例成比例的成本覆盖中等短缺。Per-block recompute 可以容纳具有许多在途 microbatch 的深流水线 stage，在这个形状下每有用工作量时间多约四分之一。Chunk recompute 只保留 embedding 输出，留给即使 per-block 边界输入也无法容纳的模型。

### 章节要点
检查点区域选择决定内存节省和重复工作。对于一个完整路由块，该工作包括 dispatch 和 combine；但指标只在原始 forward 累积。在测量的操作点，per-block recompute 移除近三分之二的激活内存，或峰值的四分之一，代价是五分之一吞吐量。Ultra 配方接受这个成本，因为模型否则超出内存预算。

# 14
第14章讲的是**生产训练吞吐量**。前几章测量了单个机制和受控组合，本章报告**完整的训练配置**，从 Tiny 到 Ultra，包括模型规模、batch、拓扑、精度、重计算策略，以及有用模型 TFLOP/s/GPU。这些运行建立**可行的操作点**；它们不同的配置限制了彼此之间的比较。

以下是第14章的核心内容：

### 1. 生产运行矩阵（14.1）
- **headline 运行使用随机路由**。随机路由移除了学习路由器的变化专家负载分布，为训练系统提供一个快速稳定的参考。它**不测量模型质量或学习路由器最终达到的吞吐量**，因此 Table 30 的每一行都标记为**系统参考**，而非 time-to-quality 结果。
- 所有运行使用序列长度 8192、top-4 路由、一个共享专家、NVIDIA B300 GPU、每节点 8 GPU。Tiny 用 16 GPU，Small 和 Medium 用 128，Large 和 Ultra 用 512。
- 每个运行贡献一个从其吞吐量曲线读取的代表性速率，选择每个配置运行中观察到的最高速率。一些配置启动了多次；较低速率重复中怀疑环境问题，但原因未确定。这些读数**既不是重复平均，也不是硬件上限估计**，也不来自一个同步时间窗口。
- 报告 BF16 参考 MFU（Equation 95），使用 B300 的稠密 BF16 峰值 **2,250 TFLOP/s/GPU**。这些百分比从吞吐量读数推导，非单独测量。MXFP8 保持相同分母，其执行混合精度；因此其百分比是**BF16 参考，不是 FP8 峰值利用率**。表中还给出参数激活比 \(\alpha_P = P_{\text{active}}/P_{\text{total}}\)。
- 这些测量使用**八 GPU NVLink 域**。每个节点提供一个八 GPU NVLink 域；超过这八个 GPU 的通信跨越节点间 fabric。Megatron-Core MoE 报告在 NVL72 上评估 GB200，更大的 EP 组可以保持在单个 NVLink 域内。它也报告 GB300 NVL 结果，但未指定这些测量的 72-GPU 域。其一些报告的每 GPU 吞吐量值高于我们，但不同的 NVLink 域、模型、batch、拓扑和软件配方**阻止苹果对苹果的框架比较**。

Table 30 列出了 headline 随机路由吞吐量：
| 操作点 | 活跃 @ 总参数 | 参数激活 | GBS | EP/PP | 精度 | 重计算 | TFLOP/s/GPU | MFU (BF16 参考) |
|---|---|---|---|---|---|---|---|---|
| Tiny-64E | 1.59B @ 12.91B | 12.3% | 8 Mi | 1/1 | BF16 | No | 903 | 40.1% |
| Small-64E | 4.29B @ 40.86B | 10.5% | 24 Mi | 8/1 | BF16 | No | 841 | 37.4% |
| Medium-64E | 7.37B @ 70.22B | 10.5% | 16 Mi | 8/2 | BF16 | No | 853 | 37.9% |
| Medium-96E | 7.38B @ 103.75B | 7.11% | 24 Mi | 8/2 | BF16 | No | 855 | 38.0% |
| Medium-128E | 7.38B @ 137.27B | 5.38% | 24 Mi | 8/4 | BF16 | No | 843 | 37.5% |
| Large-128E | 15.14B @ 295.99B | 5.12% | 32 Mi | 8/4 | BF16 | No | 768 | 34.1% |
| Ultra-128E | 58.36B @ 1.200T | 4.86% | 64 Mi | 8/8 | MXFP8 | Yes | 858 | 38.1% |
| Ultra-256E | 58.41B @ 2.380T | 2.45% | 64 Mi | 32/8 | MXFP8 | Yes | 689 | 30.6% |

- GBS 是全局 batch 大小，单位为二进制百万 token（1 Mi = \(2^{20}\)）。EP 和 PP 是专家和流水线并行度。
- 每个参数单元给出活跃和总数，然后是其比率 \(\alpha_P\)；每个吞吐量单元给出有用活跃模型 TFLOP/s/GPU，然后是对稠密 BF16 峰值 2,250 TFLOP/s/GPU 归一化的 MFU。这个公共参考也适用于 MXFP8，不测量 FP8 峰值利用率。
- 这些**不匹配的操作点**在模型形状、batch、拓扑和精度上不同，因此**不形成受控缩放曲线**。
- 2.380T Ultra-256E 运行使用 EP32 和 DeepEP v2 路径；其值是在九步运行中观察到的最高值，曲线尚未稳定。完整配置和运行来源见 Appendix B.10。

### 2. 跨模型规模的吞吐量（14.2）
- **存储的专家容量比活跃计算增长更快**。三个 Medium 配置保持活跃参数几乎不变，同时把总容量从 70.22B 增加到 137.27B。它们选定的观察吞吐量保持在狭窄的 **843–855 TFLOP/s/GPU** 范围，但它们的全局 batch 和 PP 度并非全部匹配。结果显示了每个容量的可行操作点；**它没有隔离添加专家的成本**。
- **学习路由运行低于随机参考**。Appendix B.10 中的学习路由companions显示：Tiny 无 EP 时差距约 **1%**，Small 有 EP8 时差距约 **9%**，学习路由器的变化专家负载降低吞吐量。这些companions显示随机路由参考可能有多乐观；第10章检查相关负载不平衡。
- **内存容量限制最大操作点**。Large-128E 运行在矩阵中任何 BF16 操作点的最小 rank microbatch，这是在内存压力下做出的选择。在 Ultra 规模，**MXFP8 既是一种容量策略也是一种计算格式**，配方仍然需要 per-layer recompute。重计算那些激活增加前向工作，因此尽管有 MXFP8，Ultra-128E 的 858 TFLOP/s/GPU 仍接近较小的 BF16 点。其 64-Mi-token 全局 batch 和 PP8 拓扑也不同于 Large-128E 的 32-Mi-token batch 和 PP4 拓扑，**阻止仅精度比较**。Ultra-256E 进一步把 EP 从 8 改为 32 并使用 DeepEP v2 路径；其九步测量只建立该配置在短、仍在变化的窗口期间以报告速率运行。
- 跨这些配置，栈支持 **12.9 亿到 1.2 万亿总参数**，2.38 万亿参数扩展在上述短运行中演示。

### 总结
第14章的核心是：**报告从 Tiny 到 Ultra 的完整训练配置，建立可行操作点**。Headline 运行使用随机路由作为系统参考，不是 time-to-quality 结果。所有运行使用序列长度 8192、top-4 路由、一个共享专家、B300 GPU、每节点 8 GPU。栈支持 12.9B 到 1.2T 总参数，2.38T 扩展在短运行中演示。**存储专家容量增长快于活跃计算**；三个 Medium 配置保持活跃参数几乎不变而总容量翻倍，吞吐量保持在 843–855 TFLOP/s/GPU 的狭窄范围。**学习路由运行低于随机参考**（Tiny 约 1%，Small 有 EP8 约 9%），显示随机参考的乐观程度。**内存容量限制最大操作点**；Ultra 规模下 MXFP8 是容量策略，仍需 per-layer recompute。这些不匹配操作点不形成受控缩放曲线，比较需要其具体配置。

# 15
第15章讲的是**优化尝试与教训**——那些**没有**被采纳到训练配方中的方案。它们针对保存激活、暴露通信、转换内核、主机启动开销和 MoE 路径中独立内核数量。在多个案例中，**减少一种成本增加了另一种**：offload 超过主机链路带宽预算，overlap 拖慢并发内核，保留自然 MXFP8 布局使 Wgrad 更慢。其他尝试需要比原型 justify 更多的集成工作。CUDA Graph replay 需要流水线感知的激活存储，megakernel 需要完整的分布式训练运行时。

以下是第15章的核心内容：

### 1. CPU 激活 Offload 受 PCIe 限制（15.1）
- CPU 激活 offload 用主机链路流量交换 GPU 内存。前向层产生 autograd 稍后需要的张量后，运行时把选定张量从设备复制到主机（D2H），释放其 GPU 存储，并在对应 backward 操作前复制回设备（H2D）。每个 offload 字节因此在一个训练步骤中**两次**跨越主机链路。
- Overlap 只能隐藏这些复制，如果链路排空张量的速度至少与 forward 产生它们一样快，并在 backward 预取窗口内返回它们。
- 设 A 为一个层间隔内产生的选定激活字节，\(t_f\) 对应 forward 产生间隔，\(t_b\) 可用 backward 预取间隔。必要服务速率条件：\(B_{\text{D2H}} \geq A/t_f\)，\(B_{\text{H2D}} \geq A/t_b\)。
- 当 \(A/t_f\) 超过 \(B_{\text{D2H}}\)，每个层产生比 PCIe 能 retire 的更大复制积压。把复制移早不能移除该积压，即使在单独 CUDA stream 上；它只改变最终等待出现的位置。
- Table 32 为一个路由块计算该不等式：**3.96 GB 候选激活在 10.3 ms 内产生，即 384 GB/s 流，而链路为 63 GB/s，因此 \(\rho \approx 6\)**，链路完全独占时约 6，实际测量复制速率下高于 7。即使分散到整个 295 ms microbatch，流量仍是每个方向 104 GB/s，而测量复制在两个方向同时运行时进一步损失 15–25% 速率。一个节点的八个 GPU 一起 offload 会把约 3 TB/s 推入主机内存，超过双路 DDR5 主机能吸收的量，无论链路世代。PCIe Gen6 主机链路会把 \(\rho\) 减半，但留下每 GPU forward 速率不匹配和主机内存限制。
- 更快的计算进一步缩小 offload 窗口，除非主机带宽随之增加。选择性策略最多可以 offload 约 \(f \leq 1/\rho\) 的候选字节而不构建持续 D2H 积压。在 \(\rho \approx 6\) 时约为**六分之一**，每个块约 0.65 GB 或每个 microbatch 约 5 GB：**少于 per-block recompute 在同一操作点移除的五分之一**，而代价是一个新的子系统及其自己的失败模式。该减少太小，无法在当前配方中 justify 该子系统。

### 2. Wave Overlap 不是可靠胜利（15.2）
- Wave 调度把一个 MoE 调用分成几个路由组。当专家计算一个 wave 时，另一个 CUDA stream 可以 dispatch 后续 wave 或 combine 早期 wave。这创造了隐藏通信的机会，但它也**用一个更大的 grouped GEMM 替换几个更小的 grouped GEMM**，并在同一 GPU 上运行通信和计算。
- 第5.9节的受控测量显示为什么 stream 并发不够。在一个孤立双节点 EP-MP=16 实验中，rowwise NVSHMEM dispatch 或 combine 把并发专家 GEMM 拖慢约 **23–27%**，跨越测试的通信块扫描。通信区域也拉伸。即使一个块通信内核也没有保护 GEMM；它主要使通信更久。
- 一个 DeepEP v2 扫描发现 wave 路径在其自己的双节点 EP-MP=16 形状上，在测试的通信设置 4、6、16、32 和 64 SM 下**比 no-wave 路径慢**。
- 测量**不识别干扰机制**。Rowwise 路径执行发出单边传输和 stream 屏障的 GPU warp，因此候选原因包括 SM issue 压力、NVSHMEM progress 工作、L2 或内存 fabric 竞争、以及屏障开销。Wave 分区独立降低 GEMM 效率。其他测量形状包括赢和输，因此结果**不显示通信-计算 overlap 永远无用**。并发内核仍可能更久完成。对于测试设置，阶段顺序执行是适当参考；当前证据**不建立 overlap 改善完整 forward 和 backward 路径**。

### 3. Two-Batch Overlap（15.3）
- Two-batch overlap（TBO）在更大粒度应用 overlap 想法。它把本地 microbatch 分成两个半批次 lane，并在相邻 MoE 块之间交错它们的工作。当一个 lane 运行注意力或专家 GEMM 时，另一个 lane 的 rowwise dispatch 或 combine 可以保持在 EP 通信 stream 上 pending。
- 实现了这个 BF16 rowwise 调度并在开发期间尝试，但**决定不在当前训练配方中使用**。DeepEP 记录了一个对比的 legacy TBO 路径，围绕低干扰通信设计。
- Figure 64 报告一个匹配端到端比较，使用第13章的四 GPU 配置和计时协议：**TBO 提升吞吐量 1%**，修剪峰值活跃内存约 1.5 GiB。图也画了理想 overlap 会获得什么。EP 传输占正常运行的 GPU 跨度的**七分之一**，因此即使一个方案隐藏其中每一毫秒而不拖慢旁边计算，也会获得**17%**；TBO 实现 1% 增益。这是一个操作点的小正结果，**不是 TBO 普遍更快的证据**。
- **并发内核在 TBO 下更久**。Olmo 的 rowwise NVSHMEM 通信不是 SM-free 直接内存访问（DMA）传输。其路由级 PUT 和 GET 内核使用 SM 调度和内存系统资源，也是专家 GEMM 需要的。在剖析中，TBO overlap 503.6 ms 通信和计算，等于 EP 传输间隔的 **72.2%**。同时，求和 EP 传输持续时间增加 **98.9%**，GEMM 持续时间增加 **20.4%**，注意力持续时间增加 **16.5%**。这些和结合竞争与两个更小 lane 内核的更低效率，可以相互 overlap；它们不是可加墙钟分解。取间隔的并集，投影 GPU 跨度下降 **0.9%**，与独立 1.00% 吞吐量增益一致。因此竞争是真实的，但在这个配置中没有完全抹掉 overlap 收益。NCCL All-to-All 可能有不同的竞争 profile，但它也保留 rowwise EP 移除的 packing 和 unpacking 排列。
- **拆分 microbatch 大约加倍主机调度工作**。每个半批次 lane 有自己的注意力、dispatch、专家、combine 和同步阶段。剖析记录 **89.8% 更多内核启动**和 **126.4% 更多 CUDA API 调用**，比正常执行。内核空闲间隙至少 10 μs 也变成 **2.09×** 频繁，尽管投影范围内总空闲时间只增加 9.7 ms。CPU 在这个 rank-local microbatch 大小下保持足够领先，因此启动工作没有抹掉小胜利。在更小 microbatch 或更快内核路径上，同样的额外提交工作把系统推向 launch-limited regime。CUDA Graph replay 可以降低该成本，但当前栈没有稳定图路径端到端捕获该调度。
- **TBO 增加流水线调度协调**。实现携带两个活跃 lane、单独通信缓冲区和跨相邻块的 stream 排序依赖。流水线并行已经强加自己的 microbatch 顺序和点对点依赖，因此结合两个调度需要额外协调，而非局部 MoE 层改变。测量的 1% 增益来自无 PP 配置；**没有为那个增益采纳额外调度依赖协调**。不同的 microbatch 大小、传输、互连或流水线调度可以改变隐藏通信与竞争、更小内核和额外启动成本之间的平衡。

### 4. MegaMoE 内核变成运行时项目（15.4）
- 为了直接控制这种干扰，一个持久 MoE 内核可以给通信、调度和 tensor-core 工作分配明确角色。MegaMoE，我们的持久 MoE megakernel 原型，探索了这个方向，把路由 dispatch、持久专家调度、两个专家线性层、激活和加权 combine 放在一个 Olmo 控制的 CUDA 实现下。
- 原型需要一个完整的分布式执行路径。可用的训练后端仍需要生产 tensor-core 和数据移动调度器、跨 rank 信号、可重用 peer workspace、返回专家输出、激活和两个专家权重的 backward、以及节点间传输。这些部分耦合：快速本地 forward 体不能替代 rowwise 路径，如果 backward 或远程移动返回单独、不兼容的调度。原型在拥有生产训练 backward 之前跨 Python、C++、CUDA 和分布式运行时增长。
- **移除了该路径并保留 rowwise EP 作为端到端基线**。原型的 tensor-core 体作为序列化调试版本运行，因此其计时**不估计**预期持久实现的性能。

### 5. Wgrad 需要不同的缩放布局（15.5）
- Rowwise MXFP8 forward 路径自然用缩放 \(s_A[m,k_b]\) 和 \(s_{dY}[m,n_b]\) 表示激活和输出梯度，其中 m 是路由 token 行，\(k_b\) 和 \(n_b\) 是特征块。专家权重梯度计算是 \(dW_e = A_e^T dY_e\)，因此其收缩维度是 token 索引 m。自然缩放因子因此沿 Wgrad 收缩变化。Blackwell 的原生块缩放矩阵指令期望缩放因子按其支持的 GEMM 收缩布局排列；已可用的 rowwise 表示不是该布局。
- 精确自然原型通过把 tile 反量化到 BF16 共享内存并使用 BF16 tensor-core 算术来处理不匹配。Table 33 显示它**显著慢于两个全局反量化内核后接调优的 BF16 grouped Wgrad**。尽管做了单独的全局转换，该路径受益于更快的 GEMM 实现。
- 当前路径因此反量化保存的 MXFP8 激活和输出梯度，然后调用 BF16 grouped GEMM 用于 Wgrad。这**不意味着原生 MXFP8 Wgrad 不可能**。这样的路径会在调用原生块缩放 grouped GEMM 前，故意把操作数重量化或重打包成 Wgrad 导向的缩放布局。其成本包括该转换作为完整 backward 区域的一部分。原型测量倾向于转换布局和调优 BF16 GEMM，而非直接消费 forward 布局。

### 6. 静态 CUDA Graphs 需要流水线感知存储（15.6）
- CUDA Graph replay 针对不同成本：重复主机提交。当 GPU 执行小区域比 Python 和 CUDA 运行时提交它们更快时，replay 可以吸引人。这里考虑的静态 PyTorch capture/replay 路径记录固定启动序列和稳定张量地址，然后以少得多主机工作 replay 该序列。CUDA 也提供 graph-update API 可以改变节点参数，包括内存地址；这些机制在这个静态原型之外。
- **主机提交可以主导短操作**。在一个独立单 GPU grouped-linear 微基准中，短 MXFP8 专家操作的捕获设备序列运行**比 BF16 基线快两倍以上**，而在普通 eager 提交下同一操作比 BF16 慢（Appendix B.6 的 Table 48）。
- **稳定图地址与活跃流水线激活冲突**。一个流水线 stage 可以执行几个 microbatch forward 传递，然后才对应 backward。如果一层的一次 replay 使用相同激活 slot，后来的 forward 覆盖早期 backward 将读取的数据。流水线兼容设计可以为每个同时活跃的 (层, microbatch) 间隔分配一个 graph runner 和静态激活 slot，或捕获包含 forward-backward 重用顺序的更大固定调度。单独 slot 增加图池和保留激活内存。把活跃张量复制到图拥有的 staging 存储稳定其地址但增加设备到设备复制。Staging、图池内存、激活保留和捕获成本都计入 replay 节省。Figure 65 用三个在途 microbatch 说明单独 slot 设计。
- 原型可以在非流水线和 smoke-test 配置中捕获窄 rowwise forward 核心，但**没有建立有益的完整 PP 训练路径**。标记更多张量为静态没有解决调度问题，因为安全 slot 的数量和重用顺序取决于流水线调度。因此**退役了图特定后端**，而不是维护第二个 rowwise 实现和不完整的内存权衡。
- Megatron-Core 实现单独 slot 设计：在流水线并行下每层和 microbatch 一个图，按执行顺序捕获图使它们共享一个内存池，静态缓冲区按流水线顺序重用，报告在 DeepSeek-V3 配置上约 **10% 端到端加速**，约 7 GB 额外内存。这个结果包括我们孤立 forward 捕获缺少的调度依赖存储。

### 7. 局部节省必须在训练调度中存活（15.7）
这些决定 favor 完整训练路径而非孤立区域的节省：
- Offload 预算超过主机链路带宽；
- Wave overlap 必须为更小 GEMM 和干扰买单；
- TBO 的小增益不足以 justify 其额外调度协调；
- 对于 Wgrad，全局转换后接调优 GEMM 击败直接消费 forward 布局；
- Graph 和 megakernel 原型缺少把局部操作带过训练所需的存储或分布式执行。

### 总结
第15章的核心是：**记录未采纳的优化尝试及其原因**。CPU 激活 offload 受 PCIe 带宽限制（激活产生速率约 384 GB/s，链路 63 GB/s，\(\rho \approx 6\)），选择性 offload 最多约六分之一候选字节，少于 per-block recompute 移除的五分之一。Wave overlap 在测试形状上不可靠：并发 rowwise 通信拖慢 grouped GEMM 23–27%，DeepEP v2 wave 路径在测试设置下比 no-wave 慢。TBO 只提升 1% 吞吐量，并发内核和额外启动工作抵消大部分理想 17% 收益。MegaMoE 变成完整分布式运行时项目，未产出生产 backward。自然 MXFP8 Wgrad 布局比全局反量化后接调优 BF16 grouped GEMM 慢。静态 CUDA Graphs 需要流水线感知的单独 slot 存储，原型未建立有益完整 PP 路径。这些负面结果强调：**局部节省必须在完整训练调度中存活**，一个组件的 timing 改善可能被另一组件的成本抵消。

# 16
第16章讲的是**学习率随全局批次大小的缩放**。核心观点是：**批次大小预热**会增加每个优化器步处理的数据量，可以减少处理固定 token 预算所需的同步和优化器步数，但学习率必须随批次变化。在批次大小预热运行中，**平方根缩放**在后期批次增加时留下了可见的损失曲线变化，因此报告使用了一个小的经验修正指数 **0.53**。

以下是第16章的核心内容：

### 1. 临界批次大小定义有用的批次范围（16.1）
- 设 \(g_i\) 为一个训练样本的梯度，\(G = \mathbb{E}[g_i]\) 为全梯度，\(\Sigma = \text{Cov}(g_i)\) 为每样本梯度协方差。对于 B 个独立样本的批次，\(\widehat{G}_B = \frac{1}{B}\sum_{i=1}^B g_i\)，\(\mathbb{E}[\widehat{G}_B] = G\)，\(\text{Cov}(\widehat{G}_B) = \Sigma/B\)。**更大的批次给出更少噪声的梯度估计**。
- 在局部二次近似下，一次随机梯度更新后的期望损失为：
\[
\mathbb{E}[L(\theta - \eta \widehat{G}_B)] \approx L(\theta) - \eta \|G\|^2 + \frac{\eta^2}{2}\left(G^T H G + \frac{\text{tr}(H\Sigma)}{B}\right)
\]
- 最小化该式给出：
\[
\eta_{\text{opt}}(B) = \frac{\eta_{\text{max}}}{1 + \mathcal{B}_{\text{noise}}/B}, \quad \eta_{\text{max}} = \frac{\|G\|^2}{G^T H G}, \quad \mathcal{B}_{\text{noise}} = \frac{\text{tr}(H\Sigma)}{G^T H G}
\]
- 该模型预测两个 regime：当 \(B \ll \mathcal{B}_{\text{noise}}\)，最优 SGD 步近似与 B 成正比；当 \(B \gg \mathcal{B}_{\text{noise}}\)，它接近 \(\eta_{\text{max}}\)，扩大批次产生递减的优化收益。
- 常用的简化噪声尺度 \(B_{\text{simple}} = \text{tr}(\Sigma)/\|G\|^2\) 只在移除 Hessian 加权后成立，因此是**对转折点的有用直觉，不是精确的临界批次估计器**。大型实证研究同样发现有用的数据并行度取决于工作负载、优化器、调优协议和目标质量。
- 对于语言模型训练，Merrill et al. (2025) 不从梯度噪声推断临界批次大小，而是从检查点分支并直接找到最大批次，其损失在相同 token 数后仍匹配较小批次参考。对于批次乘数 k 的 Adam 分支，他们设置 \(B_k = kB\) 和 \(\eta_k = \sqrt{k}\eta\)，在固定 token 预算后测量其平滑损失 \(L_k\)，并用小损失容差 \(\epsilon\) 定义：
\[
k^* = \max\{k : L_k \leq L_j + \epsilon \text{ for every } j < k\}, \quad B^* = k^* B
\]
- 他们发现该经验临界批次大小开始小、快速增长、然后平台化。他们还发现简化噪声尺度可能低估直接测量值几个数量级，并可能跟随不同趋势。Equation 68 测试有用批次范围，同时把平方根学习率缩放作为输入。**临界批次大小因此回答何时更大批次仍 token 高效；它不决定该转变所需的确切 Adam 学习率乘数**。

### 2. Adam 不意味着一个通用指数（16.2）
**平方根缩放是局部近似**。两个独立效应使批次指数不通用：
1. **最优步在批次接近转折尺度时饱和**。
2. **Adam 缓慢适应的第二矩滞后于梯度噪声的突然变化**。

第一个使指数取决于批次相对于转折点的位置；第二个在批次转变时把它推高于二分之一。两者都不固定其值。

对于学习率搜索，McCandlish et al. (2018) 使用更一般的饱和曲线：
\[
\eta(B) = \frac{\eta_\infty}{(1 + B_{\text{turn}}/B)^\alpha}
\]
其中 \(B_{\text{turn}}\) 是拟合的转折尺度，\(\eta_\infty\) 是大批次极限。这些名称区分该拟合曲线和上面直接测量的 \(B^*\)。其局部 log-log 斜率为：
\[
\alpha_{\text{eff}}(B) = \frac{d\log\eta}{d\log B} = \alpha \frac{B_{\text{turn}}}{B + B_{\text{turn}}}
\]
该曲线在转折点以下表现如幂律，但其有效指数随批次增长而趋向零。**固定幂律因此最多是局部近似**，即使不考虑优化器状态。

**Adam 增加了指数变化的另一个原因**。对于坐标 i，其更新形式为：
\[
\Delta\theta_i = -\eta \frac{\mathbb{E}_{\beta_1}[G_i]}{\sqrt{\mathbb{E}_{\beta_2}[G_i^2]} + \epsilon_{\text{Adam}}}
\]
忽略指数移动平均和 \(\epsilon_{\text{Adam}}\) 以获直觉：
\[
\Delta\theta_i \approx -\eta \frac{\text{sign}(\mathbb{E}[G_i])}{\sqrt{1 + s_i/\mathbb{E}[G_i]^2}}
\]
其中 \(s_i\) 是该梯度坐标的步到步方差。如果批次采样主导该方差，则 \(s_i \propto 1/B\)。这激励 Adam 的平方根缩放。实践中，\(\beta_2\) 通常接近 1，因此第二矩累加器对梯度噪声突然变化的反应缓慢。McCandlish et al. (2018) 认为这种滞后把有用指数从 0.5 移向 SGD 极限 1.0；他们测量的 Adam 和 RMSProp 指数位于这些值之间，在学习率最终平台化之前。该理论支持我们怀疑 \(\alpha = 0.5\) 可能轻微欠校正批次转变，但它**不预测精确替换指数**。

### 3. 经验指数 0.53 平滑了批次转变（16.3）
- Figure 66 跟随一个 3.21B@23.10B（活跃@总参数）MoE，24 层、48 路由专家、top-4 路由、一个共享专家。其全局批次通过 1、2、3、6、9、15 和 24 Mi token 增加，同时学习率遵循 Equation 63。在后期、更大批次转变时，平滑损失显示可见的向下曲率变化。该效果与**有效学习率在转变时变得略小**一致：乘以 \(N^{1/2}\) 没有完全保留局部训练轨迹。
- 在重复内部调优运行中，发现 **\(\alpha = 0.53\)** 是一个有用的经验设置：它比 \(\alpha = 0.5\) 更一致地移除批次增加时的可见曲率变化。这是一个小修正；对于批次翻倍，它把学习率提高仅 \(2^{0.03} - 1 \approx 2.1\%\)，高于平方根缩放。其方向与上面讨论的缓慢适应 Adam 第二矩一致，但其值是从实验中选择而非从理论推导或从 Figure 66 的单一曲线拟合。因此报告把 0.53 呈现为 **Olmo 训练配方，不是通用缩放指数**。

### 章节要点
**临界批次大小标识更大批次何时仍有用；Adam 学习率乘数仍需要调优**。在批次大小转变中，\(\alpha = 0.53\) 比平方根缩放更紧密地保留了局部损失轨迹。

### 总结
第16章的核心是：**学习率必须随全局批次大小变化**。平方根缩放（\(\alpha = 0.5\)）是常见配方，在 Adam 推导下合理，但只是局部近似。两个效应使指数不通用：最优步在批次接近转折尺度时饱和，Adam 缓慢适应的第二矩滞后于梯度噪声变化。报告在 3.21B@23.10B MoE 的批次大小预热运行中发现，平方根缩放在后期批次增加时留下可见的损失曲线变化，而 **\(\alpha = 0.53\)** 更一致地平滑这些转变。这是一个小修正（批次翻倍时学习率仅高约 2.1%），方向与 Adam 第二矩滞后一致，但值从实验选择。报告把 0.53 作为 Olmo 配方，**不是通用缩放指数**。临界批次大小回答何时更大批次仍 token 高效，但不决定确切的 Adam 学习率乘数。

# 17
第17章讲的是**按稀疏度缩放专家学习率的尝试没有帮助**。核心观点是：**每个路由专家只看到全局 token 的一小部分，这激发了一个简单启发式——如果每个 token 从 N 个专家中选择 K 个，就把专家学习率按激活比例的平方根缩小**。但报告测试了这个启发式，发现**在受控模型家族中，缩小专家学习率并没有改善结果**。

以下是第17章的核心内容：

### 1. 启发式的动机与假设
- 每个路由专家只看到全局 token 的一小部分。这激发了一个简单启发式：如果每个 token 从 N 个专家中选择 K 个，就把专家学习率按激活比例的平方根缩小：
\[
\eta_{\text{expert}} = \eta_{\text{main}} \sqrt{K/N}
\]
- 报告**不知道有既定形式的专家学习率规则**；测试它作为第16章平方根批次大小规则的直接类比。
- 对于 64 个专家上的 top-4 路由，这把专家学习率设为主学习率的**四分之一**。
- 这个类比假设专家梯度噪声遵循与普通独立采样批次相同的缩放。**路由 token、router 专业化、Adam 预条件以及专家之间的相关性不一定满足该假设**。例如，OLMoE 的路由分析发现领域和词汇专业化，而非跨专家的相同随机子样本。

### 2. 实验设置
- 测试该启发式使用 **0.43B@2.51B MoE**，64 个路由专家、top-4 路由。每个点训练一个模型到 **150B token**。
- 一个扫描对所有参数使用相同学习率；另一个对路由专家参数应用 Equation 73，同时扫描主学习率。

### 3. 结果
- **未缩放扫描达到更低的最佳验证损失**，即使在主学习率被重新调优后：更小的专家学习率**没有改善**这个受控模型家族。
- Figure 67 显示：teal 扫描对所有参数使用一个学习率；orange 扫描设置 \(\eta_{\text{expert}} = \eta_{\text{main}}\sqrt{K/N} = \eta_{\text{main}}/4\)。两个扫描覆盖相同的九个主学习率；标记是观察到的运行，连接线是视觉引导。
- 在独立调优主学习率后，最佳未缩放运行达到 **C4 验证损失 2.873**，在 \(8 \times 10^{-4}\)；最佳稀疏度缩放运行达到 **2.878**，在 \(2 \times 10^{-3}\)。
- 每个点是一个无种子复制的单次运行，因此比较是**方向性的，而非精确估计差距**。

### 4. 结论
- 在这个扫描中，**激活比例单独不能 justify 平方根下缩放**。
- 因此默认是**对路由专家和模型其余部分使用相同学习率**，除非针对目标模型的匹配扫描支持不同选择。

### 总结
第17章的核心是：**按稀疏度缩放专家学习率的启发式没有帮助**。该启发式假设专家梯度噪声像独立采样批次一样缩放，但路由 token、专业化、Adam 预条件和专家间相关性不一定满足该假设。在 0.43B@2.51B、64 专家、top-4 的 MoE 上训练 150B token 的受控扫描中，**未缩放扫描达到更低的最佳验证损失**（2.873 vs 2.878），即使主学习率被重新调优。因此默认对路由专家和模型其余部分使用相同学习率，除非匹配扫描支持不同选择。

# 18
第18章讲的是**为什么 Olmo 不做 Upcycling**。核心观点是：**Olmo 从头开始训练目标 MoE 架构**，这是针对本报告考虑的长期训练视野的配方选择，**不是普遍结论说 upcycling 无效**。

以下是第18章的核心内容：

### 1. 什么是 Upcycling
- 在稀疏 upcycling 中，预训练的稠密检查点被转换为 MoE：通常把其前馈权重复制或映射到多个专家，初始化一个路由器，然后继续训练。
- 当合适的稠密检查点已经存在时，这可以提供一个有用的**领先优势**。

### 2. 为什么 Olmo 不做 Upcycling
- 当稠密预训练……（报告在此处内容不完整，但根据上下文和摘要，核心原因是：在已发表的 OLMoE 研究中，稠密模型的领先优势在更长的运行中**没有持续**）。
- 报告明确说明：这是一个**配方选择**，针对本报告考虑的长期训练视野，**不是普遍结论说 upcycling 无效**。

### 总结
第18章的核心是：**Olmo 从头开始训练目标 MoE 架构**，而不是从预训练稠密检查点 upcycle。这是针对长期训练视野的配方选择，不是 upcycling 普遍无效的结论。根据摘要，原因是在已发表的 OLMoE 研究中，稠密模型的领先优势在更长的运行中**没有持续**。报告对 upcycling 的立场是：当合适的稠密检查点已经存在时，它可能提供有用的领先优势，但在 Olmo 的长期训练视野中，这个优势不足以 justify 采用它。

# 19
第19章讲的是**GEMM 计时取决于操作数值**。核心观点是：**即使矩阵形状、布局和精度完全相同，改变操作数值也会改变 GEMM 的运行时间**。报告在 B300 上测量了这种效应，并由此提出一个基准测试规则：**在每次比较中使用相同的初始化**。

以下是第19章的核心内容：

### 1. 操作数依赖的硬件行为已有先例（19.1）
- 在 NVIDIA A100 上，Bhalachandra et al. (2022) 测量了相同的 \(16,384^3\) DGEMM，使用固定和随机矩阵值。固定值情况达到 **19.4 TFLOP/s**，而随机情况达到 **18.6 TFLOP/s**，低约 **4%**，同时平均功耗高 **67%**。他们的测量表明，即使矩阵维度匹配，操作数值也会影响物理工作负载。
- 其他研究也发现值依赖的功耗，但不总是观察到运行时差异。ALUPower 测量了 GPU 算术中显著的值依赖能量变化。最近，Gregersen et al. (2024) 在 A100、H100、V100 和 RTX 6000 GPU 上变化了 GEMM 值分布、位相似性、放置和稀疏性。他们发现功耗变化接近 **40%**。然而，在他们主要的 A100 实验中，固定数据类型的平均 CUTLASS GEMM 运行时间保持在微秒级一致。
- 这些研究共同建立：**操作数位可以改变物理 GPU 活动**。它们不建立每个 GPU、形状或功耗 regime 都会把该变化转化为运行时差异。

### 2. 可能机制及其证据（19.2）
- 基准测试**没有隔离硬件机制**。一个可能的解释是**数据依赖的切换活动**。相似的位模式和低 Hamming 权重可以减少通过算术和内存数据通路的位转换，从而改变动态功耗。如果功率受限的 GPU 通过改变其运行频率来响应，相同的指令流可能花费不同时间。这个解释与先前的功耗研究一致，但运行没有记录功耗或 SM 时钟，因此**不测试因果链**。
- 单独的 B300 压力测量显示，功率限制可以降低时钟和吞吐量。第9章的 grouped-GEMM 诊断（Appendix A.12）用非常大的专家形状把 B300 GPU 推到板卡功耗限制：软件功耗上限限制器在几乎每个遥测样本中活跃，中位 SM 时钟从 **1174 降到 960 MHz**，中位 grouped-GEMM 吞吐量从 **1366 降到 1163 TFLOP/s**，而每 MHz 每 trial 吞吐量（每个 trial 的吞吐量除以其平均 SM 时钟）在同一内核模板上每形状中位数在 **1.16–1.19 TFLOP/s/MHz** 内。该运行变化形状而非操作数值，因此它说明该硬件如何响应，而非 Table 34 中触发响应的原因。在压力诊断中，吞吐量随更低时钟下降。这些测量**不建立为什么操作数值改变原始运行中的计时**。Table 35 收集与功耗和时钟假设相关的观察。**匹配操作数**，如 19.3 节所述，控制观察到的计时效应，而不需要选择机制。
- **内联压缩**是另一个可能机制，但**没有证据表明它在该实验中活跃**。NVIDIA 文档说明 Hopper 可以使用更少物理字节传输可压缩全局内存，从而超过名义未压缩带宽。这是单个分配的可选属性，通过 CUDA Driver API 请求；它不是普通张量被压缩的一般承诺。基准测试在 Blackwell B300 上使用普通 PyTorch 分配，从未请求可压缩内存属性。后来在同一 GPU 类上用当前 PyTorch 分配器检查发现，普通张量在能查询时报告无压缩属性；该检查描述当前分配器而非原始运行环境。这些 GEMM 的高算术强度和 grouped 与稠密内核的不同常量填充行为也反对假设单一带宽-only 解释。
- **公共 GEMM 接口不声明零或常量操作数可以跳过数学工作**，因此不把结果解释为语义零跳过。也没有保留内核身份或指令 trace 来排除每个库或内核特定效应。报告所做的声明**限于观察**：操作数值改变了否则相同的 GEMM 的时间。测量**不识别**哪种切换功耗、时钟响应和内存系统行为的组合产生了它。

### 3. 在每次比较中使用相同初始化（19.3）
**操作数是基准配置的一部分**。
- 对于后端比较，尽可能使用相同的加载权重。否则，在每条路径上使用相同的初始化器、种子、缩放、dtype 和布局。**仅匹配 GEMM 维度不够**。
- 该控制应在分片、转换或专家放置之后应用，以便没有路径保留未初始化的本地存储。端到端比较应加载相同检查点。合成比较应使用相同初始化方法和随机种子。**零、常量填充和 `torch.empty()` 是有用的诊断案例，但不是模型样值的替代品**。
- 如果通信变化似乎改变否则不变的 GEMM，应在把差异归因于通信后端之前检查操作数统计、时钟和功耗。

### 总结
第19章的核心是：**GEMM 计时取决于操作数值**。即使矩阵形状、布局和精度相同，改变操作数值也会改变 GEMM 的运行时间。先前工作表明操作数位可以改变物理 GPU 活动（功耗变化接近 40%），但不总是转化为运行时差异。报告在 B300 上的基准测试没有隔离硬件机制；可能解释包括数据依赖的切换活动、功率限制导致的时钟变化，或内联压缩，但没有证据确定。报告提出的实用规则是：**在每次比较中使用相同的初始化**——加载相同权重，或使用相同初始化器、种子、缩放、dtype 和布局。仅匹配 GEMM 维度不够。零或常量填充是有用的诊断，但不是模型样值的替代品。如果通信变化似乎改变 GEMM，应在归因于通信后端之前检查操作数统计、时钟和功耗。

# 20
第20章讲的是**一个共享专家就够了**。核心观点是：**多个无门控的共享专家在数学上可以合并**。如果每个 token 都被送到多个共享专家，每个共享专家收到相同输入，且它们的输出以固定系数相加（无专家特定、输入或任务相关的门控），那么同一个函数可以由**一个中间宽度为它们宽度之和的共享 MLP** 来计算。因此，命名共享专家的数量只是一个划分选择；架构量是**总共享宽度**。

以下是第20章的核心内容：

### 1. 合并是精确的（20.1）
- 设共享专家 \(j\) 有中间宽度 \(m_j\)。用行向量表示，其 SwiGLU 计算为：
\[
E_j(x) = \left[\text{SiLU}(xW_g^{(j)}) \odot (xW_u^{(j)})\right] W_d^{(j)}
\]
- 每个 gate 和 up 投影有 \(m_j\) 列，down 投影有 \(m_j\) 行。通过拼接 gate 和 up 投影、堆叠 down 投影形成一个更宽的 MLP：
\[
W_g^\star = [W_g^{(1)} \ldots W_g^{(N_s)}], \quad W_u^\star = [W_u^{(1)} \ldots W_u^{(N_s)}], \quad W_d^\star = \begin{bmatrix} W_d^{(1)} \\ \vdots \\ W_d^{(N_s)} \end{bmatrix}
\]
- 因为 SiLU 和逐元素乘积沿中间维度独立作用，乘以堆叠的 down 投影把分区相加：
\[
E_\star(x) = \left[\text{SiLU}(xW_g^\star) \odot (xW_u^\star)\right] W_d^\star = \sum_{j=1}^{N_s} E_j(x)
\]
- 宽度 \(E_\star\) 是 \(\sum_{j=1}^{N_s} m_j\)。同样的构造适用于普通两层 MLP。固定专家特定系数不改变结果：对于 \(\sum_j c_j E_j(x)\)，把每个常数 \(c_j\) 吸收到 \(W_d^{(j)}\) 的对应行。一个由整个分支共享的输入或任务相关门控也不要求多个专家，因为 \(a(x)\sum_j E_j(x) = a(x)E_\star(x)\)。只有**不同的输入或任务相关系数** \(a_j(x,t)\) 通常阻止这种固定重参数化。
- 宽形式和分区形式有相同的参数和理想模型 FLOPs。它们的参数梯度也逐切片映射，当初始化、优化器设置和优化器变量以相同方式映射时。**单独的内核可能以不同顺序累积浮点项，两种布局可能有不同的系统性能，但两者都不创造新的表示函数**。

### 2. 动态门控保留专家身份（20.2）
- 当分支不再是单个 MLP 的固定分区时，多个共享专家成为真正的架构选择。设 \(h_j(x)\) 表示专家 \(j\) 的中间激活，宽度 \(m_j\)，\(g_j(x,t)\) 是其系数。拼接激活为 \(H(x) = [h_1(x) \ldots h_{N_s}(x)]\)。门控合并为：
\[
y(x,t) = \sum_{j=1}^{N_s} g_j(x,t)h_j(x)W_d^{(j)} = H(x)D(g(x,t))W_d^\star
\]
其中 \(D(g) = \text{blockdiag}(g_1 I_{m_1}, \ldots, g_{N_s} I_{m_{N_s}})\)。**当系数按专家不同时，\(D(g(x,t))\) 随输入或任务变化，通常不能吸收到固定 down 投影 \(W_d^\star\)**。这是合并的精确边界。应用于整个和的公共标量 \(a(x,t)\) 不改变这一点：则 \(D = aI\)，专家仍然合并为 \(E_\star\)，只有外部分支门控保留。条件选择、每专家归一化、不同输入和分支特定操作也保留专家身份。
- 早期 MoE 架构说明这个边界。多任务学习中，“共享专家”通常意味着参数可用于多个任务的专家，不一定意味着最近语言模型 MoE 中使用的总是活跃共享分支。Table 36 列出这些模型作为**单独门控共享容量**的先例，而非未门控等价的反例。OLMoE 的一门基线中，“一门”意味着一个网络发出专家系数向量，而非一个标量乘法和。MMoE 使任务依赖显式，CGC 和 PLE 添加单独门控的任务特定和共享库。密集向量门控和稀疏 top-K 路由都因相同代数原因阻止合并；稀疏性额外改变哪些专家计算执行。

### 3. 专家数量不是共享容量（20.3）
- 等价性改变共享专家设计和消融的报告方式。对于无门控共享分支，**主要容量变量是 \(m_s = \sum_{j=1}^{N_s} m_j\)**，而非单独的 \(N_s\)。
- 增加固定宽度共享专家的数量增加 \(m_s\)，因此它测试额外的无条件容量和计算，而非拥有更多专家身份的独立收益。**计数消融只有在总共享宽度保持不变时才隔离专家分区**；在上述假设下，这种消融应仅通过数值和系统效应不同。
- DeepSeekMoE 提供了一个突出的总是活跃共享专家构造。合并不与有用的共享容量矛盾，因为无条件分支仍可以捕获共同知识；它只表明**几个未加权共享分区可以表示为一个具有相同总容量的更宽分支**。

### 4. 共享和路由宽度是独立的（20.4）
- 该结果直接激励 Olmo 的表示。Olmo 使用**一个共享 MLP**，并**独立于一个路由专家的宽度选择其中间宽度**。没有数学理由让两个宽度匹配。
- 共享宽度控制应用于每个 token 的无条件容量；路由宽度控制每个选中路由贡献的容量。
- 例如，第21章分析的配置使用路由专家宽度 2,560 和共享宽度 1,280。称后者为“一个路由专家的一半”只是宽度比较。它已经是完整的共享分支。把它分成两个宽度 640 的模块并相加输出不会产生新模型函数；组合两个宽度 1,280 的模块只会创建一个分区形式的宽度 2,560 共享 MLP。
- 一个更宽的 MLP 也可以暴露更大的 GEMM 和更少的模块启动，但**数学恒等本身不预测吞吐量**。张量放置、量化缩放和可用内核可以使一个物理布局比另一个更快。Olmo 使用一个共享 MLP 源于函数等价，而非测量的性能优势。其总宽度仍是独立于路由专家宽度的模型配方选择。

### 总结
第20章的核心是：**一个共享专家就够了**。多个无门控共享专家在数学上可以合并为一个更宽的共享 MLP，总宽度是它们宽度之和。合并是精确的：相同参数、相同理想 FLOPs、梯度逐切片映射。只有**不同的输入或任务相关系数**通常阻止合并。因此，命名共享专家的数量只是划分选择；架构量是总共享宽度。增加固定宽度共享专家的数量测试的是额外容量，而非独立收益；计数消融只有在总共享宽度固定时才隔离分区。Olmo 使用一个共享 MLP，其宽度独立于路由专家宽度选择。这个恒等不预测吞吐量；物理布局仍可能因系统效应而不同。

# 21
第21章讲的是**合并路由和共享专家激活**。第20章确立了多个无门控共享专家可以合并为一个更宽的共享 MLP。选定共享分支后，模型配方必须指定如何将其与 token 相关的路由分支加权。核心观点是：**一个看似无害的归一化可能缩小 MoE 输出、改变其 Jacobian，并以不同幅度重新缩放路由和共享参数的梯度**。因此，**合并规则是模型和初始化配方的一部分**。

以下是第21章的核心内容：

### 1. 稠密 MLP 提供尺度参考（21.1）
- 对于 token \(x\)，设 \(S(x)\) 包含 K 个选中的路由专家，\(f_i(x)\) 是路由专家 i 的输出，\(g(x)\) 是共享专家输出。合并写为：
\[
y_{\text{MoE}}(x) = \sum_{i \in S(x)} r_i(x) f_i(x) + s(x) g(x), \quad |S(x)| = K
\]
系数 \(r_i(x)\) 决定路由贡献，\(s(x)\) 设置共享分支增益。报告把合并规则视为模型和初始化配方的一部分，因为公共 MoE 实现对这两个量做出显著不同的选择。

- 一个稠密 SwiGLU MLP 提供有用参考，因为其中间维度可以精确分区。把其 up、gate 和 down 投影权重分成 K 个宽度 \(d_r\) 的块和一个宽度 \(d_s\) 的块。矩阵乘法分布在该分区上：
\[
f_{\text{dense}}(x) = \sum_{i=1}^K f_i(x) + g(x), \quad d_{\text{act}} = Kd_r + d_s
\]
单位系数精确恢复由拼接活跃中间块形成的稠密 MLP。对于下面的初始化尺度实验，\(K=4\)，\(d_r=2560\)，\(d_s=1280\)，因此匹配的稠密宽度是：
\[
d_{\text{act}} = 4 \times 2560 + 1280 = 11,520
\]

- 路由用数据依赖的路由权重替换四个单位路由系数。设 \(p_i(x)\) 表示 L1 归一化后的选中路由概率，因此 \(\sum_i p_i(x) = 1\)。Olmo-core 使用：
\[
r_i(x) = Kp_i(x), \quad s(x) = 1
\]
如果选中概率均匀，\(p_i = 1/K\)，每个活跃分支再次有系数一。**路由混合因此随着选中概率接近均匀分布而连续接近精确稠密分解**。
- 该选择也考虑不同专家宽度而不需要额外的宽度乘数。定义宽度加权平均系数：
\[
\bar{a}_w = \frac{d_r \sum_i r_i + d_s s}{Kd_r + d_s}
\]
Equation 83 给出 \(\bar{a}_w = 1\) 对任何 \(d_r\) 和 \(d_s\)。因为宽度加权平均已经是一，进一步的公共因子会重新缩放整个 MoE 输出，而非补偿不等宽度。更窄的共享专家已经贡献更少的独立初始化中间单元，因此把其输出乘以第二个宽度分数会在该初始化下**把相同的宽度差异计算两次**。

### 2. 预测初始化时的方差（21.2）
- 稠密分解还给出简单的尺度预测。假设随机初始化的分支输出是中心化且近似独立的，并且输出方差在常见初始化下与中间宽度成正比。条件于路由系数，MoE 对稠密的输出方差比为：
\[
R_{\text{var}} \approx \frac{d_r \sum_i r_i^2 + d_s s^2}{Kd_r + d_s}
\]
对于 Olmo 规则：
\[
R_{\text{var}}^{\text{Olmo}} \approx \frac{d_r K^2 \sum_i p_i^2 + d_s}{Kd_r + d_s}
\]
均匀路由给出 \(\sum_i p_i^2 = 1/K\)，因此 \(R_{\text{var}}^{\text{Olmo}} = 1\)。路由器集中度根据集中度项 \(\sum_i p_i^2\) 增加该比率。

- Table 37 对比了该规则与控制实验中使用的三种替代方案。四者都定义有效的模型参数化，但它们**不开始于相同的前向或反向尺度**：
  - **Olmo**：\(r_i = Kp_i\)，\(s=1\)。单位平均路由系数和单位增益共享分支。
  - **Routed unit sum**：\(r_i = p_i\)，\(s=1\)。路由混合总共收到一个单位，而共享分支独立收到单位增益。
  - **Equal branch mass**：\(r_i = \frac{1}{2}p_i\)，\(s=\frac{1}{2}\)。路由和共享贡献分割一个单位系数质量。
  - **Width-proportional unit sum**：\(r_i = \frac{Kd_r}{d_{\text{act}}}p_i\)，\(s = \frac{d_s}{d_{\text{act}}}\)。一个单位系数质量按活跃中间宽度比例划分。

### 3. 测量的前向和反向尺度一致（21.3）
- 在一个受控随机初始化实验中测试预测：
  - 前向研究使用 \(d_{\text{model}} = 2560\)，\(d_r = 2560\)，\(d_s = 1280\)，\(N = 48\) 个路由专家，\(K=4\)。对八个种子中的每个评估 512 个随机 token。稠密参考把相同的选中和共享权重拼接到一个精确宽度 11,520 的 SwiGLU MLP 中，因此差异来自合并系数而非不同采样参数。
  - 反向研究保留所有 48 个路由专家，同时把所有维度缩小十倍以使重复梯度测量可行。对十二个种子中的每个使用 1024 个 token，并对每个归一化应用相同的随机上游梯度。报告输入梯度，路由系数固定和可微，分离专家路径 Jacobian 和通过路由器的额外梯度。
- 选中概率有 \(\mathbb{E}[\sum_i p_i^2] = 0.2589\)，仅略高于均匀 top-4 值 0.25。代入 Equation 86 预测方差比 **1.032**，与测量值匹配到 **0.03 个百分点以内**。共享对路由分支 RMS 比是 \(0.7082 \pm 0.0028\)，接近 \(\sqrt{1280/2560} = 0.7071\)。这确认在测试初始化下**中间宽度已经控制分支尺度**。
- 反向结果暴露 Olmo 参数化的第二个优势。路由系数固定时，其输入 Jacobian 尺度保持接近稠密参考。其路由和共享 down 投影梯度也保持单位系数尺度。相比之下，routed-unit-sum 归一化把路由 down 投影梯度 RMS 降到 Olmo 值的 **0.25×**（对于 K=4），同时保持共享 down 投影梯度不变。**改变合并规则因此也是参数族特定的学习率改变，除非初始化和优化器随之调整**。

### 4. 初始化结果的范围（21.4）
- Olmo 的 \(r_i = Kp_i\)，\(s=1\) 规则在所述架构、初始化和近似均匀选中路由下保持**稠密-like 前向和专家路径反向尺度**。它有直接的加法解释，处理不等专家宽度而不需要第二个宽度惩罚，并通过 \(\sum_i p_i^2\) 使偏离稠密尺度可预测。
- 结果**不建立通用 MoE 归一化**。公共模型使用低于一的路由质量、单位路由质量、学习共享门控和模型特定路由缩放；Appendix E 提供源固定比较。这些配方在初始化、upcycling、router 形式和专家宽度上也不同，因此其系数不能孤立排名。
- 固定系数变化通常可以吸收到专家 down 投影，但该重参数化**不使训练配方相同**。它改变初始参数尺度、优化器状态、权重衰减、梯度裁剪和有效学习率。这里测量刻画随机初始化和局部反向尺度；**它们不测量训练语言模型质量**。

### 总结
第21章的核心是：**合并规则是模型和初始化配方的一部分**。Olmo 使用 \(r_i = Kp_i\)，\(s=1\)，使单位平均路由系数和单位增益共享分支匹配稠密 MLP 的加法分区。在均匀选中路由下，该规则精确恢复稠密尺度；在近似均匀路由下，预测方差比 1.032 与测量匹配到 0.03 个百分点以内。该规则处理不等专家宽度而不需要第二个宽度惩罚，因为宽度加权平均系数已经是一。控制实验中的三种替代方案（routed unit sum、equal branch mass、width-proportional unit sum）都有不同的前向和反向尺度；routed-unit-sum 把路由 down 投影梯度降到 Olmo 值的 0.25×。改变合并规则因此也是参数族特定的学习率改变。结果不建立通用 MoE 归一化；公共模型使用不同规则，其系数不能孤立排名。

## 22
第22章讲的是**预训练之外的场景**。核心观点是：**当同一个分布式 MoE 学习器用于后训练时，参数放置和梯度同步仍然需要，但监督、额外模型副本和 rollout 生成改变了工作负载**。报告将这些需求映射到稀疏学习器上，并识别其周围所需的系统。**本章是设计映射，不报告集成的 MoE 后训练运行、吞吐量或质量结果**。

以下是第22章的核心内容：

### 1. 后训练工作负载的分解
报告考虑四种工作负载：
- **监督微调（SFT）**
- **直接偏好优化（DPO）**
- **组相对策略优化（GRPO）**
- **带 critic 的近端策略优化（PPO）**

Table 38 将每个工作负载分解为其组件，并标记本报告的机制可以为每个组件贡献什么。每个工作负载包含一个**学习器**。偏好和强化学习工作负载添加参考策略或其他模型副本，强化学习还需要一个**rollout 推理系统**。

### 2. 仅响应监督使用标签掩码（22.1）
- SFT 在监督输入-目标示例上训练，例如指令与演示配对。
- 这里考虑**仅响应目标**：prompt 条件预测，只有响应 token 贡献直接损失项。Olmo 的标签掩码路径可以通过把 prompt 标签标记为忽略来表达该选择。DDP 训练模块从损失分母中排除那些标签，并通过 `label_ignore_index`（默认 -100）标识它们；当数据加载器不提供时，它推导每批次标签。**监督批次因此与预训练批次在标签张量内容和结果分母上不同，而不在前向路径、路由专家计算或梯度归约上不同。**
- **掩码位置仍执行 MoE 层**。Packed、padded 和 interleaved 固定序列长度数据集在数据层可用，它们之间的选择决定每个 rank microbatch 携带多少真实 token。这在稀疏路由下比在稠密训练下更重要。microbatch 中存在的每个位置都被路由、dispatch 到其选中专家、计算和 combine，无论其标签是否贡献损失。**填充和掩码 prompt 位置消耗 dispatch 带宽、专家 GEMM 行和激活内存**，即使它们没有直接损失项。在 EP 下，掩码行仍在 dispatch 和 combine 期间跨越互连。序列打包通过减少填充来减少该开销。第14章使用的有用 token 核算应针对监督 token 计数而非原始位置重新计算，然后才能把任何后训练吞吐量与预训练比较。
- **实例级过滤把移除的 token 保留在分母中**。单独的实例掩码路径从目标中移除整个序列，但把它们的 token 计数加回损失分母。那些 token 因此贡献零损失但计数非零，相对于保留实例的精确分母**降低报告的损失**。这种核算避免精确计算该分母的分布式成本；偏差取决于过滤器移除多少实例。跨阶段监督损失曲线比较必须考虑该分母差异。

### 3. 偏好训练对两个序列评分参考（22.2）
- DPO 在策略和参考模型下对配对序列评分。DPO 从同一 prompt 的选中和拒绝 continuation 计算损失，在训练策略和冻结参考策略下评分。
- **一个逻辑示例变成两个序列**。它们的组合长度决定路由 token 计数，因此有效 rank microbatch 必须重新推导；预训练测量的内存余量**不会原样转移**。配对序列还共享一个 prompt 前缀，其路由计算被执行两次，除非实现故意共享它。
- **参考 log 概率需要第二个常驻模型**，与学习器一起使用内存，或一个预计算传递，其输出被缓存并读回。预计算移除常驻模型的内存成本，但为运行固定参考策略。
- open-instruct 中的 cached-reference DPO 实现在更新策略前用初始策略对数据集评分，然后在训练期间读取那些分数。这避免分配第二个常驻参考副本。其现有训练器使用 Accelerate；稀疏 DPO 适配可以改为把目标提供给这里描述的学习器。配对序列和参考核算仍适用，但**本报告不对该适配做任何吞吐量或质量声明**。

### 4. RLVR 添加学习器之外的系统（22.3）
- RLVR 用 rollout 和验证系统包围学习器。RLVR 从当前策略生成 rollout，对程序化检查器验证，并从结果奖励更新策略。
- GRPO 和这里考虑的 actor-critic PPO 配置在学习器内部不同：PPO 与策略一起训练价值模型，而 GRPO 从一组 rollout 估计优势。稀疏 GRPO 策略因此需要一个学习器；PPO 添加价值模型训练，成本由所选 critic 架构决定。DeepSeek-R1 是应用于 MoE 策略的公共例子，HybridFlow 使 rollout 系统与学习器之间的边界显式。本报告描述的学习器是这种安排的一个组件。额外组件——推理精度和批次形状下的 rollout 生成、奖励验证、actor 编排、以及从学习器到推理引擎的更新权重重复传输——是**一个单独的系统问题，其成本不被本报告的任何测量覆盖**。
- **在线权重传输需要单独的延迟预算**。Olmo-core 已经可以把训练好的 MoE 检查点导出为 Hugging Face 模型定义，并包含生成模块和采样路径。这些提供从训练检查点到推理引擎的离线路径用于评估。在线强化学习需要重复、低延迟地把更新专家权重从训练拓扑传播到 serving 拓扑，其专家放置为推理而非训练选择。第12章的拓扑无关检查点表示是该传输的自然基底，因为它已经把存储张量从产生它们的 EP 和 PP 布局解耦。它是否足够快以坐在 rollout 循环内**在此未经测试**。

### 5. 监督和路由 token 速率测量不同工作（22.4）
跨阶段比较应声明基础检查点、学习器配置、批次构建和 token 核算。相同数量的监督 token 可能需要不同数量的路由 token，因为 prompt、填充和偏好对仍执行模型。**把监督 token 每秒与路由 token 每秒一起报告使该差异可见**。

### 总结
第22章的核心是：**预训练之外的场景是设计映射，不报告集成结果**。SFT 使用标签掩码，但掩码位置仍执行 MoE 层，消耗 dispatch 带宽、专家 GEMM 行和激活内存；有用 token 核算应针对监督 token 计数重新计算。DPO 把一个逻辑示例变成两个序列，参考 log 概率需要第二个常驻模型或预计算传递。RLVR 添加 rollout 和验证系统；在线权重传输需要单独的延迟预算，拓扑无关检查点表示是自然基底，但速度未经测试。跨阶段比较应把监督 token 速率与路由 token 速率一起报告，以显示工作差异。

## 23
第23章讲的是**相关 MoE 系统的不同权衡**。核心观点是：**MoE 系统在移动哪些张量、哪些权重在使用之间保留在内存中、缓冲区保持有效多久、以及哪些数值表示决定优化器更新方面存在差异**。报告比较了这些选择，包括使用相同术语（专家并行、分布式优化、FP8 或 overlap）但实现不同的系统。比较覆盖本报告使用的机制家族，而非 MoE 实现的详尽调查。相对性能需要匹配实验；另一个系统的报告结果不是 Olmo-core 的性能测量。

以下是第23章的核心内容：

### 1. 条件计算把工作转移到系统（23.1）
- 稀疏激活把存储的专家容量与每 token 计算分开。早期工作建立了该构造：Sparsely gated MoE、Switch Transformers（top-1 路由）、GShard（自动分片条件计算）、GLaM（大规模语言模型稀疏激活）。
- **非活跃专家仍贡献参数、优化器和检查点存储**，选中的 token 必须到达持有其专家的 rank。条件计算减少活跃算术，同时增加专家放置、token 移动以及不同的梯度归约和优化器需求。

### 2. Token 和权重移动成本不同（23.2）
- **PyTorch FSDP** 是模型内存压力的一般答案：它分片参数、梯度和优化器状态，并为计算物化参数。大稠密矩阵乘法可以摊销这些 gather 和 reshard 操作。但对于路由专家，存储池可能远大于任何 token 使用的权重。Olmo-core 的 DDP 路径**在 microbatch 之间保持分配的权重在设备内存中**，以避免重复物化该专家容量。
- **ZeRO** 建立了更广泛的优化器状态和梯度分区设计空间。**DeepSpeed-MoE** 随后把这些想法与专家并行和 MoE 特定通信结合在大规模。Olmo 的分布式优化器属于该家族，而其步顺序和多组 reducer 特定于本文描述的实现。
- 保持本地计算权重物化增加持久训练状态占用，因此 **FSDP 对内存受限的 MoE 仍可能有用**。EP 可以通过分区专家减少该占用，但然后选中的 token 行必须旅行到持有它们的 rank。**完整权重保持物化多久和专家放置在哪里是独立决定**，原则上可以以几种方式组合。当前测量没有完全隔离保持分配权重物化与专家放置的成本，因此它们既不建立对全量重分片 FSDP 的通用墙钟优势，也不建立通用内存优势。
- **Megatron-Core 的并行折叠**允许层的稠密和稀疏部分使用不同的并行映射。其 MoE 技术报告描述了该设计及其与 dispatch、专家计算、负载均衡、内存、分布式优化、检查点、降低精度和 overlap 的交互。
- Olmo-core 用稠密 mesh 和带 EP-DP 与 EP-MP 轴的 MoE mesh 表示相同的稠密-稀疏区别。比较这些映射需要跟随它们对梯度归约、优化器状态、运行时缓存和检查点视图的影响。

### 3. 路由表示在紧凑性和规律性之间权衡（23.3）
- 一个路由层必须表示数据依赖的 token 分配数量。一个设计家族**打包 token 并启动由每 rank 计数描述的可变大小 collective**。这紧凑地表示接纳的 payload，但主机面对 collective 或 grouped-GEMM 接口可能使 GPU 路由计数成为 CPU 启动依赖的一部分。另一个家族**预留有界容量并保持 GPU 侧映射从每个接纳路由到其目的地**。这移除 split-list 依赖，但需要容量、路由元数据、协议和精确定义的溢出策略。
- **Tutel** 研究不同集群和模型配置下的自适应 MoE dispatch 和并行放置。**MegaBlocks** 改为使用块稀疏内核保留 token 分配而不把每个专家填充到相同容量。这些系统说明 token 布局、通信和专家内核形状必须一起考虑；collective 的名称本身不决定它们的任何成本。
- **Megatron-Core 把 token dispatch 呈现为一等后端选择**，包括 collective 和优化替代方案。Olmo-core 的 rowwise 后端使用固定容量路由索引移动和 GPU 侧协议，通信 payload 在 rowwise 运行时管理的预分配对称缓冲区中。**DeepEP** 提供另一个优化 dispatch 设计，在其 v2 路径中明确减少专用于通信的 SM 占用。
- 紧凑可变 payload 可能暴露主机依赖，而有界 payload 可能预留未使用行或丢弃溢出；优化 GPU 传输也可能与专家计算竞争设备资源。比较这些表示需要保持接纳工作和专家形状固定，然后核算主机间隙、字节、丢弃、容量和最大 rank 时间。
- 动态形状还提出 transport API 单独无法回答的**缓冲区复用问题**。为 Wgrad 保存的 dispatched 激活可能在移动它的调用之后存活，尤其在重计算或流水线调度下。Olmo 用 autograd 可见的 lease 在对称 payload 上使该依赖显式。为 backward 保留更多 dispatched 激活需要更多同时对称缓冲区。更早复用缓冲区节省内存，但只有在其他前内容的每个消费者算子完成后才安全。

### 4. 放置决定副本组（23.4）
- 一旦专家被分区，本地模型部分包含不同种类的复制。稠密参数可能在折叠稠密组上一致，而本地专家分片只与该分片的副本一致。系统可以在模块分解、并行映射、reducer 元数据、优化器状态或某种组合中编码该区别。选择改变每个 rank 的存储张量和梯度流量。
- **Megatron-Core 把分布式优化和检查点包含在其 MoE 系统边界内**。Olmo-core 在其 DDP reducer 中使用每参数进程组选择器，把相同的参数家族带入高精度优化器状态，并暴露拓扑无关检查点视图。在第12章的保存侧测量中，该路径使峰值内存保持在其保存前值，无需在一个 GPU 上组装任何完整专家张量。
- **GShard 和 DeepSpeed-MoE** 同样把专家放置耦合到同步或分片模型状态的进程组。像 Olmo-core 一样，这些系统从所选并行放置推导其同步和分片组；Olmo-core 的不同在于这里描述的特定 reducer、优化器状态和检查点接口。

### 5. 转换成本和通信-计算干扰（23.5）
- 降低精度只通过引入每个模型值的另一种编码来降低算术、通信或存储成本。**Megatron-Core 把降低精度和重计算视为其集成 MoE 性能问题的一部分**。在 Olmo-core 中，FP32 主权重、优化器状态和累积梯度决定训练更新。BF16 计算权重和方向特定 MXFP8 权重缓存从那些主权重派生；MXFP8 激活 payload 是派生的运行时表示。**转换、缓存刷新、传输、内存和损失行为因此都是 BF16 对 MXFP8 比较的一部分**；原始 GEMM 时间单独不能刻画训练权衡。
- **FP8 训练和后来的 OCP microscaling 格式**提供该设计的数值和硬件背景，**DeepSeek-V3** 是带细粒度块缩放的 FP8 训练的突出生产例子。Olmo-core 特定问题是量化发生在哪里、哪些表示跨越算子或通信边界、以及后续 GEMM 或传输是否比转换花更多时间。
- **DeepSeek-V3 和 Megatron-Core** 在独立专家计算旁边发出 token 移动，但两者都暴露 overlap 背后的资源预算：DeepSeek-V3 分配通信 SM 并讨论 cache/计算干扰，而 Megatron-Core 以足够独立工作为条件隐藏，并报告其 SM carve-out 的 GEMM 成本。**DeepEP v2** 降低通信的 SM 占用；更少的通信 SM 不保证并发内核保持独立速度。
- **COMET** 明确表达同样的关注：粗 wave 和单独 stream 调度可能降低专家计算效率，激励更细粒度的融合资源控制。一个更广泛的分布式训练研究观察到通信下的计算拉伸，同时仍发现 overlap 在其自己的套件中平均有益。这些结果取决于为测量形状、传输和平台分配资源的方式。
- **Lancet** 联合调度 MoE 通信和计算，而 **MegaScale-MoE** 为大型训练运行结合几种并行和通信优化。两者都把 overlap 视为调度和资源分配问题，通信和计算之间有显式协调。
- **Olmo 在两个单独研究中评估 overlap**。模型级 two-batch overlap（TBO）研究评估两个活跃 lane。单独的同批次 EP-wave 研究比较 overlap 与 wave-sequential 控制和未拆分 no-wave 基线。**未拆分基线是必需的**，因为重叠时间线仍可能输给更大、更高效的未拆分 GEMM。

### 6. 专家放置连接 token 移动和更新（23.6）
- Olmo-core 结合**常驻 rank-local 计算权重**与**路由索引 token 移动**和**副本特定更新**。EP 决定一个 rank 存储哪些专家以及它接收哪些 token 行；reducer 只把每个专家的梯度与该专家的副本同步。保持这些选择一致是让常驻权重设计从 forward 执行扩展到优化器更新和检查点导出的原因。

### 总结
第23章的核心是：**相关 MoE 系统在移动哪些张量、哪些权重保留在内存、缓冲区有效多久、以及哪些数值表示决定优化器更新方面做出不同权衡**。FSDP 适合内存受限 MoE，但 Olmo-core 的 DDP 路径在 microbatch 之间保持权重物化以避免重复物化专家容量。路由表示在紧凑可变 payload（可能暴露主机依赖）和有界容量（可能预留或丢弃）之间权衡。放置决定副本组，影响存储张量和梯度流量。降低精度和 overlap 是集成问题：转换、缓存刷新、传输和损失行为都是 BF16 对 MXFP8 比较的一部分；overlap 可能降低专家计算效率，未拆分基线是必需的。Olmo-core 结合常驻 rank-local 计算权重、路由索引 token 移动和副本特定更新，使常驻权重设计从 forward 扩展到优化器更新和检查点导出。相对性能需要匹配实验；其他系统的报告结果不是 Olmo-core 的性能测量。

# 24
第24章是**结论**。核心观点是：**Olmo-core 的 DDP 栈减少了使早期 MoE 基线变慢的参数移动和主机同步**。在容量扫描中，组合的 DDP 和 EP 栈在专家池增长时保持吞吐量在稠密参考的适度范围内。单独的生产规模运行覆盖从 16 GPU 上的 129 亿参数模型到 512 GPU 上的 1.2 万亿参数模型。这些 headline 速率使用随机路由和不同的操作配置；它们**展示栈的容量和吞吐量，不是受控缩放曲线或 time-to-quality 结果**。

以下是第24章的核心内容：

### 1. 减少跨步骤重复的成本（24.1）
- 稀疏路由限制了每 token 的算术，但它本身不限制权重移动、梯度流量或优化器内存。**保持 rank-local 模型分区常驻**移除重复权重物化；**EP 减少每个 rank 持有的专家参数**并把 token 行路由到它们。万亿参数配方还需要分片优化器状态、MXFP8 存储和 per-layer 重计算才能放入设备内存。这些变化既影响配置运行多快，也影响它是否能容纳。
- 一个操作的总成本随它运行频率缩放。路由对每个 MoE 层中的每个 token 运行，缓冲区分配和复用必须容纳每个 microbatch，内核启动在每个 rank 上重复。在原始 MoE 路径中，all-to-all split 大小和 grouped-GEMM 组大小都需要路由计数在 CPU 上。把这些计数复制回主机反复中断 GPU 工作的提交。**设备驻留元数据移除这两个重复等待**，而不改变路由计算。
- 带宽预算也可以在实现之前排除优化。对于 offload 研究中分析的路由块，估计激活产生速率约为主机链路带宽的**六倍**。调度可以改变复制发生的时间，但不能在该产生速率下维持完整 offload。这是针对所述工作负载和链路的带宽预算，**不是所有形式激活 offload 无效的声明**。

### 2. 测量建立和不建立什么（24.2）
- 几个优化在孤立时看起来有前途，但提供很少或没有端到端收益。通信和专家计算可以在时间线上 overlap，同时通过资源竞争相互拖慢。量化注意力投影使其 GEMM 更快，但转换和布局工作消耗了完整步骤中的大部分收益。在权重梯度原型比较中，全局反量化后接调优 BF16 grouped GEMM 比保留自然 MXFP8 缩放布局更快，尽管增加了转换内核。组件计时解释这些结果；它们不能替代完整执行路径的测量。
- **即使内核基准也需要比形状和 dtype 更多的东西才能可复现**。当操作数值改变时，测量到相同的形状、布局和精度下不同的 GEMM 时间。该效应只在**内核级**测量，但它改变报告如何构建和解释微基准。
- 一个相关的测量问题出现在负载均衡中。**Switch 风格标量是 soft router 分数和硬专家计数之间的交叉项**。它可以在 soft 分数质量移动时下降，即使请求路由仍然不平衡。因此**更低的标量不建立更好的负载均衡**。必须直接检查请求和保留路由计数；标量的值、其梯度和结果路由行为是分析的不同部分。

### 3. 精度、内存和调度交互（24.3）
- MXFP8 影响超过 GEMM 时间：它减少 EP payload 和保存激活，并改变 GEMM 所需操作数布局。重计算路由块重复 dispatch 和 combine 以及专家算术。并发 dispatch 和专家内核共享 SM、缓存和内存带宽。这些交互解释为什么**即使每个组件已经基准测试，组合配方也必须测量**。
- 流水线调度增加正确性约束。几个 microbatch 的激活可能为 backward 保持活跃，以及它们引用的通信 payload。那些缓冲区只有在其最后消费者完成后才可复用，即使其地址为图 replay 固定（第5.7和15章）。
- 这些依赖需要在组件接口显式。量化器必须产生 transport 和 GEMM 可以消费的布局，无需可避免转换。缓冲区池必须为流水线调度的最大并发调整大小，而不仅仅是一次 forward 传递。设备内存、SM 容量、网络带宽和主机提交时间都约束同一个训练步骤。报告报告不成功的优化以及采纳的优化，因为小计时收益可能不足以 justify 额外调度或内存复杂性。

### 4. 什么会延续（24.4）
- **测量的交叉点特定于本报告中的硬件和配置**。不同的 fabric、专家形状或 GEMM 实现可以改变 overlap 是否有帮助。更快的激活产生会使完整 offload 更难，如果主机链路带宽固定；不同的链路或更选择性 offload 策略改变该计算。复用结果需要检查这些条件，包括每个成本的频率和最大活跃 microbatch 数。
- 训练机制也为监督微调、偏好训练和强化学习中的学习器提供起点。那些工作负载添加不同组合的冻结模型、生成和数据移动；**预训练测量不建立它们的端到端性能**。路由、专家形状和操作数值对周围推理系统也重要；本报告不对推理性能做任何声明。
- 这项工作的结果是**一个训练栈，具有显著更少的重复参数移动、GPU 驻留路由元数据和支持万亿参数配置的内存策略**。其性能取决于这些机制如何组合。报告中的配置、剖析和负面结果记录这些依赖，以便后续更改可以针对完整训练步骤评估。

### 总结
第24章的核心是：**Olmo-core 的 DDP 栈减少了使早期 MoE 基线变慢的参数移动和主机同步**。在容量扫描中，组合的 DDP 和 EP 栈在专家池增长时保持吞吐量在稠密参考的适度范围内。生产规模运行覆盖从 16 GPU 上的 129 亿参数到 512 GPU 上的 1.2 万亿参数；2.38 万亿扩展在短运行中演示。这些 headline 速率使用随机路由和不同操作配置，**展示容量和吞吐量，不是受控缩放曲线或 time-to-quality 结果**。
- **减少跨步骤重复的成本**：保持 rank-local 模型分区常驻移除重复权重物化；EP 减少每 rank 专家参数；设备驻留元数据移除 all-to-all split 大小和 grouped-GEMM 组大小的重复主机等待。带宽预算可以排除优化：offload 研究中激活产生速率约为主机链路带宽的六倍。
- **测量建立和不建立什么**：overlap 可能通过资源竞争相互拖慢；量化注意力投影的收益被转换和布局工作消耗；全局反量化后接 BF16 grouped GEMM 比自然 MXFP8 布局更快。GEMM 计时取决于操作数值；Switch 风格标量是交叉项，更低的值不建立更好的负载均衡。
- **精度、内存和调度交互**：MXFP8 影响超过 GEMM 时间；重计算路由块重复 dispatch 和 combine；并发内核共享 SM、缓存和内存带宽。流水线调度增加正确性约束；缓冲区只有在其最后消费者完成后才可复用。
- **什么会延续**：测量的交叉点特定于硬件和配置；复用结果需要检查条件。训练机制为后训练工作负载提供起点，但预训练测量不建立其端到端性能。报告记录配置、剖析和负面结果，以便后续更改可以针对完整训练步骤评估。

# 附录
这份报告的附录非常庞大，涵盖了从内核接口、可复现实验配置、术语表到系统方法权衡矩阵等多个方面。以下按附录字母顺序概述每个部分的核心内容：

---

## 附录 A：内核接口与性能剖析参考

记录了专家并行、分组 GEMM 和 MXFP8 实现所用的接口和性能剖析方法。

- **A.1 Rowwise Dispatch 和 Combine 使用 PUT/GET**：说明 rowwise 操作栈的四个概念层级（模型级 MoE 阶段、Python autograd 函数、Python C++/CUDA 扩展包装器、使用 NVSHMEM PUT/GET 原语的 CUDA 内核）。列出了 BF16 和 FP8 的 autograd 节点名称及对应的前向/反向包装器。
- **A.2 Rowwise 包装器强制运行时要求**：列出主要 Python 包装器及其要求，如 `rowwise_dispatch_put`（根据目标 rank 和行推送行，可选 probs 应用路由加权）、`rowwise_dispatch_put_scaled`（量化到 MXFP8 qdata/scales 后 PUT）等。无效路由使用负 rank 或行值，PUT 内核跳过无效路由。
- **A.3 CUDA/NVSHMEM 内核按路由操作**：route id 为 `token_row * top_k + k`。列出了关键 CUDA 内核（`dispatchRowsPut`、`gatherRowsGet`、`combineRowsReduceKernel` 等）及其传输原语和角色。
- **A.4 FP8 传输需要兼容布局**：Rowwise FP8 通信携带两个 payload 家族：MXFP8 qdata 和 MXFP8 行缩放。精确缩放布局取决于消费分组 GEMM 路径，而不仅仅是数值格式。Transformer Engine 为通信和 GEMM 使用不同缩放布局并在其间 swizzle。
- **A.5 Blackwell MXFP8 使用块缩放 Tensor Core MMA**：区分三个层级——PyTorch 算子 `scaled_mm`、设备内核（块缩放 GEMM）、Tensor Core 指令 `tcgen05.mma`。给出 MXFP8 的数值操作公式，说明逻辑缩放网格是算子面对视图，Blackwell 主循环把 qdata 暂存到共享内存，缩放因子复制到 Tensor Memory，FP32 累加器保留在 Tensor Memory。
- **A.6 设备侧分组 GEMM 的可用性**：审计的 PyTorch 快照中，CUDA 设备偏移快速路径仅允许计算能力主版本 9（SM90）和 10（SM100 家族）。BF16 回退调用 `offs.cpu()` 然后每组启动一个矩阵乘法。这是当前 PyTorch 集成的边界，不是 SM120 缺少 Tensor Core 矩阵乘法的证据。
- **A.7 训练中常见的分组 GEMM 形状**：给出公式 \(M_{\text{rank}} \simeq B_\mu L K\)、\(\overline{M}_e = M_{\text{rank}}/N_{\text{local}}\)、\(N_{\text{local}} = N/M_E\)。Table 42 列出代表性训练配置的 shapes。
- **A.8 等计算可能要求更多 HBM 流量**：用 roofline 模型说明小专家批次每个权重加载的算术更少。给出算术强度公式和平衡点 \(I_\star = C_{\text{HBM}}/B_{\text{HBM}}\)。Table 43 比较等 FLOPs 的稠密和 MoE 前向 GEMM 的 HBM 流量类别。
- **A.9 最大负载不指定专家直方图**：用反例说明相同的 \(I_{\text{max}}\) 可以描述不同的分组 GEMM 工作负载。三热分配比匹配的单尖峰分配在所有四个行数上都有更低平均分组 GEMM 吞吐量。
- **A.10 分组 GEMM 容量基准细节**：Section 9 基准使用 16 个本地专家、\(d=h=4096\)、BF16 操作数。固定容量为均值的 1.25 倍而非观察到的最大值。
- **A.11 匹配分组-稠密投影基准**：比较三个数学等价的 BF16 投影。初始化一个规范 \(W_{\text{dense}}\) 并把输出列分成 4 或 8 个专家矩阵。Table 44 给出绝对有用吞吐量。
- **A.12 非常大的分组 GEMM 进入功率受限时钟区域**：压力测试 \(M_e=4K\) 到 32K，达到 512K 总行。Figure 73 显示分组 GEMM 吞吐量从 1366 降到 1163 TFLOP/s，中位 SM 时钟从 1174 降到 960 MHz。每 MHz 有用吞吐量几乎不变，等 FLOP 稠密控制保持平坦。
- **A.13 分组内核接受托管缓冲区**：BF16 分组 GEMM 包装器接受显式缓冲区。MXFP8 分组 GEMM 包装器有两种重要形式：`scaled_grouped_mm_q` 和 `scaled_grouped_mm_q_fp8_weight`。前向和 dgrad 可以使用缩放分组 GEMM 后端；Wgrad 当前策略是反量化操作数、执行 BF16 `F.grouped_mm`、累积到 FP8 权重梯度缓冲区。
- **A.14 融合 FP8 Autograd 保存反向所需的值**：融合 rowwise FP8 autograd 节点主要防止通信和专家缓冲区在反向完成前被复用。列出保存的值（路由映射和概率、up_gate_q/scales、dispatch_out_q/scales 等）。还描述了 DDP 栈之外的 base transformer 重计算替代方案。
- **A.15 一些内核原型未集成**：Table 列出当前路径与原型或剩余成本，如加权 FP8 combine 反向（集成）、qdata/scale 传输（集成路径中分离常规传输）、自然布局 MXFP8 分组 Wgrad（操作数反量化并使用 BF16 F.grouped_mm）。
- **A.16 内核剖析分离传输和计算成本**：列出剖析测量量及其重要性，如每个 MoE 块的内核启动数、dispatch PUT 时间、gather GET 时间、combine reduce 时间、分组 GEMM 时间和达成利用率等。

---

## 附录 B：可复现实验配置和度量

记录报告定量结果背后的硬件和工作负载，并定义其核算惯例。

- **B.1 审计硬件和软件**：Table 45 记录 2026-07-10 检查的分配，托管剖析和内核实验；Section 14 的生产吞吐运行使用相同节点类型的更大分配。硬件和链路属性，不是测量 collective 带宽。
- **B.2 审计工作负载角色**：Table 46 描述 30 块参考配方及其缩减剖析对应物。两者行使相同核心 BF16 rowwise 路径，但不是可互换的性能点。
- **B.3 主要 FSDP 比较使用全量重分片**：主要 FSDP 比较使用无 PP 的 FSDP2 路径全量重分片：每个包装块前向 all-gather 全权重、reshard、反向再次 all-gather、reduce-scatter 梯度。这是最小持久参数内存端点，与 Olmo DDP 路径比较。
- **B.4 缩减剖析改变工作负载**：30 块参考配方和缩减剖析兄弟行使相同一般 BF16 rowwise 路径，但它们是不同稀疏工作负载。基于配置推导计数，参考配方有 \(\alpha_P = 10.89\%\)、9.18 倍容量-活跃差距、\(N/K=16\)。
- **B.5 捕获的提交 regime 剖析**：Section 8.1 描述两种提交 regime：每个路由块内主机等待保持 CPU 和 GPU 同步，以及无同步路径 CPU 领先设备。Figure 74 显示每个 regime 的一个捕获 Nsight Systems 时间线，Figure 75 放大其 GPU 内核行。
- **B.6 验证无同步路径**：检查执行时间线。合格稳态 trace 不包含阻塞 D2H 调用和提交受限空闲间隔。Table 48 比较普通 eager 提交和 CUDA Graph replay 用于本地适配的 OLMoE 家族基准。
- **B.7 检查点分支 LBL 系数运行**：Figure 45 和 46 来自生产预训练项目两个轨迹的归档指标历史。模型为 48 个 transformer 块、\(d_{\text{model}}=2048\)、47 个 MoE 块、64 专家、top-4、sigmoid 门控、无丢弃 dispatch。分支协议重新加载 step 17,000 的模型和优化器检查点，只改变系数。
- **B.8 批次大小预热运行**：记录 Figure 66 背后的训练运行。模型 24 个 transformer 块、48 路由专家、top-4、一个共享专家、3.21B 活跃和 23.10B 总参数。批次调度通过 1、2、3、6、9、15、24 Mi token 增加。
- **B.9 实验工件内容**：列出描述配置和证据的相关字段，包括来源、模型和工作负载、拓扑、精度和布局、环境、测量协议、原始输出。
- **B.10 生产吞吐运行细节**：Table 30 的运行级伴随。所有行使用序列长度 8192、top-4 路由、一个共享专家。Table 49 给出解析配置矩阵，Table 50 给出运行观察和 headline 选择记录。
- **B.11 度量跟踪有用工作、时间和内存**：Table 51 定义用于比较有用工作、时间和内存的量。给出 MFU 公式：\(\text{MFU}_{\text{BF16-ref}} = F_{\text{step}}/(G T_{\text{step}} C_{\text{BF16}})\)，\(C_{\text{BF16}} = 2.25 \times 10^{15}\) FLOP/s per B300 GPU。

---

## 附录 C：并行、路由和训练存储术语表

固定各层使用的术语。

- **C.1 并行维度和 mesh 轴**：定义 P/PP、D/DP、C/CP、DE/EP-DP、ME/EP-MP、EP、TP、dense mesh、MoE mesh。MoE mesh 在同一 PP stage 内 \(DC = D_E M_E\)。
- **C.2 模型容量和路由量**：定义 d/d_model、he、N/num_experts、K/top_k、S、T、B/m、num_local_experts、活跃参数 \(P_{\text{active}}\)、总参数 \(P_{\text{total}}\)、\(P_{\text{local}}\)、\(P_E/P_{\text{dense}}\)、专家激活比 \(\alpha_E = K/N\)、参数激活比 \(\alpha_P = P_{\text{active}}/P_{\text{total}}\)、容量-活跃差距 \(\Gamma_{\text{capacity}} = P_{\text{total}}/P_{\text{active}} = 1/\alpha_P\)、路由专家、共享专家、路由器、专家偏移/计数。
- **C.3 运行时缓冲区和复用术语**：定义持久训练状态、执行工作内存、静态放置/形状、对称内存、Olmo 对称内存、dispatch/combine、lease、共享瞬态 slot、固定每块缓存、高水位、qdata-scale payload、BF16 anchor、MXFP8 计算权重缓存、MXFP8 运行时 payload。
- **C.4 优化器和检查点术语**：定义 MultiGroupDistributedDataParallel、dense bucket、expert bucket、OLMoDDPOptimizer、计算权重、FP32 主权重、main_grad、copy-back、FP8WeightStore、checkpoint-view DTensor、拓扑可移植性。

---

## 附录 D：系统方法权衡矩阵

Figure 76 收集报告中方法对 MoE 系统问题的直接一阶效应。矩阵区分一般并行机制与其实现或调度。例如，General Expert Parallelism（Gen. EP）描述专家分片及其不可避免的 token 移动；1D-A2A 和 Row-A2A 描述该移动的两种实现。类似地，General Pipeline Parallelism（Gen. PP）描述层分片，而 Interleaved-1F1B（I-1F1B）和 1F1B-V 描述两种调度。

剩余标题缩写 Distributed Data Parallel (DDP)、Fully Sharded Data Parallel (FSDP)、distributed optimizer (Dist Opt)、Context Parallelism (CP)、activation recomputation (Recomp)、grouped general matrix multiplication (Grp GEMM)、microscaling FP8 (MXFP8)、synchronization-free execution (Sync-Free)、CUDA Graph execution (CUDA Graph)、communication-compute overlap (Overlap)、hardware-aware topology mapping (HW Map)、topology-agnostic checkpointing (Topo-Agst Clpt)、CPU activation offload (CPU Offload)、fused MegaMoE prototype (MegaMoE)。

绿色加号表示方法直接减少命名瓶颈。红色减号表示它引入或增加该成本。琥珀色三角形标记依赖模型形状、拓扑、调度、硬件或实现的效应。空单元格表示方法没有直接一阶效应；不意味着两者在完整训练运行中独立。矩阵是定性设计指南，不是性能排名。

---

## 附录 E：公共 MoE 模型中的专家合并归一化

Section 21 从稠密 MLP 分解和初始化尺度激励 Olmo 的路由/共享合并。本附录把该选择与公共模型和框架实现比较（Table 52）。

对于 Equation 80 的一致性，设 \(p_i\) 表示选中路由分数重新归一化到和为一，\(\alpha\) 是任何额外路由缩放，因此路由系数为 \(r_i = \alpha p_i\)，\(s(x)\) 是共享专家系数。保留所有 N 个专家的 softmax top-K 概率 \(q_i(x)\) 的规则有 token 依赖路由质量 \(m_K(x) = \sum_{i \in S(x)} q_i(x) < 1\)。这些是独立设计选择。

Table 52 列出：
- **Olmo**：选中归一化后 \(\alpha = K\)，因此 \(\sum_i r_i = K\)；单位增益 \(s=1\)。
- **Megatron-Core 默认（启用共享专家时）**：post-top-K softmax，默认 \(\alpha=1\)，可配置；默认单位增益，可选学习 sigmoid 门控。
- **DeepSeek-V3 发布参考**：选中 sigmoid 亲和度重新归一化并乘以 \(\alpha=2.5\)；单位增益。
- **Qwen1.5-MoE 和 Qwen2-MoE 发布模型**：全 softmax over 所有专家后 top-K 无选中重新归一化；路由质量 \(m_K(x)<1\)；学习 sigmoid 门控。
- **Qwen3.5 MoE 公共实现**：选中 top-K 概率重新归一化到和为一；学习 sigmoid 门控。
- **Mixtral**：选中 logits 的 softmax；路由质量为一；无共享专家。
- **OLMoE-1B-7B**：全 softmax over 64 专家后 top-8 无选中重新归一化；路由质量低于一；无共享专家。
- **MegaBlocks 选项**：选中路由权重可以保持未归一化或接收 Lp 归一化；默认直接加法，选项使用路由系数 \(K/(K+1)\) 和共享系数 \(1/(K+1)\)。

公共实现不建立通用或唯一最优合并归一化。

---

## 附录 F：上下文并行和 MoE 并行折叠

长序列创造 EP 不解决的激活内存和注意力计算问题。CP 在相同训练示例的 rank 间划分序列维度。

Olmo-core 对 MoE 路径使用 Ulysses 形式 CP。在注意力前，每个 rank 持有上下文分片布局的 Q、K、V。一个 all-to-all 操作改变布局，使每个 rank 为注意力头子集评估全序列，要求 C 整除 H。第二个 all-to-all 把输出返回到上下文分片布局。Transformer 块中剩余操作继续在本地 token 行上。特别地，MoE 路由器直接接收本地 S/C 行；模型不在路由前 gather 全序列。

CP ranks 不是独立数据并行副本，因为它们贡献相同示例的不同序列切片。当 CP 与 EP 结合时，设 D 和 C 为一个流水线 stage 内的稠密 DP 和 CP 度，\(D_E\) 和 \(M_E\) 是专家副本和专家分片度。Olmo-core 形成同一 per-stage rank 集的两个视图：\(\mathcal{G}_{\text{stage}} = \mathcal{A}_{\text{DP}} \times \mathcal{A}_{\text{CP}} = \mathcal{A}_{\text{EP-DP}} \times \mathcal{A}_{\text{EP-MP}}\)，\(DC = D_E M_E\)。稠密视图保持 CP 对注意力和输入准备可见。稠密梯度在组合 DP×CP 组上归约。MoE 视图改为使用 EP-MP 分区路由专家，EP-DP 同步相同专家分片的副本。Dispatch 和 combine 在折叠专家组上操作，因此来自所有 DP 和 CP 坐标的路由 token 可以到达存储其选中专家的 rank。

这是 MoE 并行折叠的聚焦应用，允许稠密注意力和稀疏专家层在同一设备上使用不同并行映射。PP 在层上添加外部分区。在每个 PP stage 内，输入和标签在流水线调度开始前序列分片，而原始序列长度保留用于位置编码。Equation 97 然后在每个流水线 stage 内独立成立。

---

## 附录 G：作者贡献

- **Tianhua Tao** 领导项目并执行其核心研究和发展：概念化、系统设计和实现、实验评估、剖析、分析、可视化、手稿准备。
- **Akshita Bhagia** 广泛贡献 Olmo-core 软件，包括但不限于 MoE 代码重构和集成、软件维护和测试。
- **Dirk Groeneveld、Pete Walsh 和 Tyler Romero** 对 Olmo-core 和早期 MoE 原型做出基础贡献，建立本报告描述的 Olmo-core DDP 系统所基于的软件基础。
- **Yashas Samaga 和 Jacob Morrison** 参与 MoE 集成和下游使用的技术讨论。
- **Iz Beltagy** 提供团队领导、项目方向和战略协调。
- **Taira Anderson** 提供技术项目管理，包括计算资源分配、调度、项目管理和协调。
- **Noah A. Smith 和 Hannaneh Hajishirzi** 提供战略指导和研究建议。Hannaneh Hajishirzi 还担任项目的主要学术顾问。

### G.1 AI 工具的使用
使用 AI 工具协助开发代码库和 GPU 内核、起草和修订报告、管理实验和创建可视化。构建和记录训练栈需要在分布式系统代码、内核行为、实验编排和技术解释方面反复迭代。使用 AI 协助支持该迭代、探索实现替代方案、减少重复编码和编辑工作。这是人类主导研究过程的实际部分：研究方向、设计决策和结果解释仍是作者的责任。

AI 生成的建议通过代码检查、测试、剖析、实验比较和源检查评估。还保留引用审计，记录单个引用声明的源证据和审查笔记。这些检查本身可能遗漏错误；AI 协助不转移工作责任。作者对报告中的方法、结果和陈述保持责任。

---

**总结**：附录提供了报告的完整技术支撑——从内核接口和性能剖析方法（附录A）、可复现实验配置和度量定义（附录B）、术语表（附录C）、系统方法权衡矩阵（附录D）、公共 MoE 模型合并规则比较（附录E）、上下文并行和并行折叠（附录F），到作者贡献和 AI 工具使用声明（附录G）。这些附录使报告的核心主张可复现、可审计，并为后续研究提供参考。