# 概述

> 论文：[Tessera: A Holistic Pipeline Parallelism Framework for Trillion-Parameter Heterogeneous MoE Training](../../../../../markdowns/papers/Tessera-A%20Holistic%20Pipeline%20Parallelism%20Framework%20for%20Trillion-Parameter%20Heterogeneous%20MoE%20Training.pdf_by_PaddleOCR-VL-1.6.md)（OSDI 2026；[USENIX 页面](https://www.usenix.org/conference/osdi26/presentation/hu-weifang)）

Tessera 是阿里云 + 华中科技大学做的流水并行框架，挂在**内部 Megatron-LM** 上当插件，不改训练主循环。它针对 Qwen3 / Qwen3-Next 这类**异构 MoE**（Gated DeltaNet 与 softmax attention 交错，后面跟稀疏 MoE）。问题背景和 Megatron-Core 的 interleaved 1F1B A2A overlap 是同一条线（见 [overlap_moe_expert_parallel_comm.md](./overlap_moe_expert_parallel_comm.md)）：稳态里把**相邻 microbatch** 的 EP All-to-All 和另一侧的 attention / MLP 交错。两个能同时跑的 chunk 操作（含各自的前/反向）叫做 **overlap pair**；例如某 rank 上 chunk B 的 backward A2A 与 chunk D 的 forward 计算共用一段时间窗口，就是一对 B–D（D–B 方向不同，算另一对）。Tessera 给每个 pair 单独合成交错，再按**实测 post-overlap cost**（重叠之后这对的墙上时间）切流水阶段，运行时用 Dynamic Bubble Optimizer（DBO）把路由造成的空槽填上可挪任务（如 Wgrad）。生产集群 4,096–12,288 GPU 上比内部基线吞吐高 20%–33%，万亿参数 Qwen3-XL 到 39% MFU；256 卡对照 Megatron-Core MoE 公开 recipe 最高约 \(1.24\times\) MFU。2025 年 4 月起持续用于 Qwen 预训练。

**代码未开源。** 实现是独立库（约 1.1 万行 Python + 2,000 行 C++），接阿里内部 Megatron-LM；论文和 USENIX 页都没有 artifact / GitHub。文中对照用的 Megatron-Core MoE、Megatron-MoE-ModelZoo 是别人的开源，不是 Tessera 本身。

## 问题和动机

万亿参数训练要靠流水并行铺到上千、上万卡。现有 PP 系统（含 Megatron-Core 的 `--overlap-moe-expert-parallel-comm`，见 [overlap_moe_expert_parallel_comm.md](./overlap_moe_expert_parallel_comm.md)）默认模型是**一层一层同构的 Transformer**：层类型和算力/通信比差不多，按串行层代价均分阶段，再套**同一套**细粒度交错（例如总是「forward combine 对齐 backward attention」）。这正是 MCore 1F1B A2A overlap 的做法：机会来自 interleaved 1F1B 稳态里相邻 microbatch 的 F/B，模板却按均匀 MoE 层手写。Qwen3-Next 打破了这个假设：每 4 层 3:1 交错 Gated DeltaNet 与全量 softmax attention，每层后面再跟稀疏 MoE。长序列下相邻 attention 的计算时间可差到约 \(10\times\)，不同 chunk 组成的 overlap pair 能藏住的 A2A 比例差到约 \(3\times\)。

论文 Fig. 3 用字母 A/B/C/D 标记 **chunk 类型**（由里面混了哪种 attention + MoE 决定，不是层号）。C–C 是两个 C 类 chunk 互相重叠（通常来自不同 microbatch），D–D 同理。文中一例：C–C 重叠后延迟降 41.6%，D–D 两侧都偏计算、没什么 A2A 可藏，只降 14.0%。同一套 MCore 式模板套在所有 pair 上，有的藏得很好，有的几乎白做。

于是出现三层失败：

- **Overlap 组合爆炸**：同一物理 rank 上，不同虚拟阶段、不同前/反向方向构成多种 pair（B–D 与 D–B 不是同一件事）。一套「forward combine 对齐 backward attention」的模板吃不下。
- **PP 切哪一层分到哪一阶段，目标选错了**：这里调的是流水**切分**——哪些连续层放进哪个 PP / VPP chunk，不是调学习率。常规做法按各层**单独跑完**的时间均分，让每个阶段串行时间差不多。开了 inter-microbatch overlap 之后，真正拖 iteration 的是重叠后仍露在外面的那段时间；串行一样长的两个阶段，藏住的 A2A 可以差很多，原来的「均分」阶段反而变成新 bottleneck。反过来，切分一变，同一条 overlap 边上两端装的层变了，pair 的类型和交错收益也变。所以切分和 overlap 互相绑着，不能先切完再套模板。专家手调一个新架构要数周。这句话里的「边」见后文「边固定，两端装哪几层可调」。
- **运行时随机性（两类空槽，不要混）**：
  - **路由不均**：细粒度路由（如 TopK=10/512）让每卡 token 数跨 iteration 抖，热专家所在 rank 算得久，别的 rank 空等。这是 DBO 正文要填的洞。TAOT / ECHO / LPLB 一类 EP 负载均衡（见 [`taot_overview.md`](../../../moe/eplb/taot/taot_overview.md)）削的就是它；均衡做得好，这类洞变小，DBO 的路由预测收益跟着降。Tessera 自己也说和 LPLB 互补：那些工作减少不均，它接受残差、用可挪任务填洞。
  - **infrastructure jitter（基础设施噪声）**：万卡上交换机拥塞，**同样 payload** 的 PP P2P / EP A2A 延迟忽长忽短，跨 iteration、跨 rank 都抖。这和每卡 token 齐不齐无关。EP 均衡到完美，这条仍然在；TAOT 还可能多一轮 guest 权重搬运，和拥塞叠在一起。论文 §5 把 DBO 扩去吃这类洞只是探索，未做完。

这个问题重要，是因为异构 MoE + 万卡已经是生产现实：A2A 占 iteration 很大一块，切错或 overlap 模板不对，稳态气泡和暴露通信会直接吃掉 MFU。文中 5,120 卡 Qwen3-Next-M 上，算力盖不住 A2A 时，暴露 EP 可占到 iteration 的 38.9%。

## 假设

- **高阶流水模板可以先钉死**（文中主要是 interleaved 1F1B）。Tessera 只在模板内部协同切分与 overlap，不搜索 DualPipe / Zero-Bubble 等另一套调度。
- **异构层的 overlap 效率不是常数**，必须按 pair 实测 post-overlap cost，不能用串行 FLOPs 或分析公式代替。分析 makespan 会低估硬件上的重叠（SM 争用、粗粒度 task 里夹小 kernel），平均偏差约 5%。
- **inter-microbatch overlap 优于 intra-microbatch overlap**：后者（Comet 一类）在**同一个** microbatch 里切序列，让一段 token 的 A2A 去盖另一段的计算，会打碎 GEMM、绑死通信后端；前者用**相邻** microbatch 的计算盖通信，GEMM 保持完整，dispatcher 也可换。MCore 的 1F1B A2A overlap 属于 inter-microbatch。
- **不是所有 rank 本地工作都在 microbatch 关键路径上**。Attention / Dispatch / MLP / Combine 等是 backbone；Wgrad、梯度规约、甚至 offload / 重计算是 movable，可以推迟去填气泡。
- **路由元数据足够提前预测空槽**：EP 组内只交换 per-expert token 计数（标量，捎在 dispatch 路径上），不必全集群同步；空槽位置可在静态计划里预标在 MoE 计算之后。
- 作为 Megatron 插件：**不必重写模型成独立 task 函数**，在现有 fwd/bwd 里插 `advance(TaskName)` 探针即可切任务边界。

## 解决方案概述

**核心洞察**：异构 MoE 里，该优化的不是「串行层代价」，而是 **pair 的 post-overlap makespan**；切分必须跟着实测重叠走。静态计划吃结构异构，DBO 吃路由抖动。

| 维度 | 关键技术 | 核心洞察 |
|---|---|---|
| **Overlap 调度** | 把 pair 拆成两个 task DAG（Dispatch / Attn / MLP / Combine / Wgrad 等），事件驱动 list scheduler：backbone 优先 + 缺口拟合，movable 可推迟再回填 | pair 不同，交错就该不同；启发式相对 ILP 差约 1%，求解从小时级降到分钟内 |
| **切分** | 先在串行均分附近扰动出候选 chunk，对每条 overlap 边做真机 profile，再 MILP 最小化瓶颈边的 post-overlap cost | 故意串行「不均」也可以，只要 pair 的算力/通信互补；profile 后剪掉差于 baseline 的边 |
| **运行时** | DBO：用 token 分布估空槽大小，从 movable 池里贪心塞进去（deadline slack、时长拟合）；赶不上 deadline 就退回主路径 | 接受路由不均，用可挪工作填洞，而不是再做一遍 token/专家重平衡 |
| **执行引擎** | C++ 无锁 FSM 解释静态计划；YAML 可手写交错；`M % PP != 0` 时用 shadow microbatch padding | 计划和 host 训练循环解耦；padding 不进 loss / grad / optimizer |

生产上分两阶段上线（Qwen3-XL 8192 卡）：先上 Static Planner 约 +13%（切分均衡 ~9% + 藏 A2A），再开 DBO 把 MFU 推到 39% 并压波动。确定性模式下与关优化的 run **loss 逐 bit 相同**。

## 局限性与可能的改进

**现有局限性：**

- **代码未开源**，接的是内部 Megatron。公开对照只在 256 卡；万卡数字相对内部已调优基线，外人无法复现同一套栈。
- **高阶模板固定**。不搜 DualPipe / ZB / 双向流水；interleaved 1F1B 的 warmup / cooldown 仍暴露大量 EP（文中有利工况下 27% 的暴露 EP 里，四成以上来自这两段）。稳态 PP bubble 能压到约 3%，头尾结构气泡还在。
- **候选只在串行均分附近扰动**，MILP 也用 baseline 的 \(T_{base}\) 剪枝。全局更优的远切分可能被丢掉。
- **算力盖不住通信时 overlap 失效**：专家更小、GEMM 更短的 Qwen3-Next-M，稳态暴露 EP 仍可到 18.2%。这是 workload 的 compute/comm 比，不是再换一套交错就能解开。
- **分析调度偏乐观，真机更慢**：调度器按 task DAG 估 makespan（论文叫 theoretical overlap），默认计算和通信各占一条互不抢的资源。真机上 EP 通信 kernel 会预留约 20 个 SM，和 Attention / MoE-MLP 叠在一起时整段稳慢 10–20%；一个 task 里还夹着小计算 kernel，会残留干扰甚至串行。文中 Qwen3-Next 上分析值平均低估实测约 5%，所以切分必须用 profile，不能只信公式。
- **DBO 换显存**：推迟 Wgrad 拉长激活/梯度存活，生产上激进填充会 OOM；靠每卡 movable 池上限（实验里 cap=8，峰值显存 +2–4 个百分点）。
- **万卡网络延迟抖动未闭环**：用近 10 步滑动平均估因拥塞产生的空槽只是探索，文中写明系统验证仍是 future work。
- **仍要改模型代码**：探针 `advance()` / `register_task()` 比重写算子轻，但新层、MTP、自定义 attention 都要标任务边界；Megatron-Core 对 MTP 也有类似「手写分解」限制。

**可能的改进方向：**

- 把 **warmup / cooldown** 也纳入 overlap 搜索，或换/混用 DualPipe、zero-bubble，专吃头尾暴露的 A2A 和结构气泡。
- **联合搜模板 + 切分 + overlap**，而不是钉死 interleaved 1F1B；候选不要只围着串行均分。
- **Tessera 填洞 + LPLB / 专家复制 减洞**：路由极偏时先减不均，再让 DBO 吃残差，比单独接受抖动更稳。
- 调度模型显式加 **SM 配额 / 通信预留核**，缩小理论–实测差，少依赖整段 chunk-pair profile（万亿模型、128K 序列 profile 仍可到约 1 小时）。
- 把 DBO 对网络延迟抖动的预测做成可关的生产路径，并和 watchdog / 慢节点检测打通（万卡空槽不全来自路由）。
- 开源执行引擎和 YAML 计划格式，至少能挂到公开 Megatron-Core 的 fine-grained 1F1B A2A overlap 上，方便和 `--overlap-moe-expert-parallel-comm` 对照。

---

# 正文笔记
## 边固定，两端装哪几层可调

原文（§1）：

*This variation creates a cyclic dependency between partitioning and overlap scheduling. The partition determines which layer combinations co-execute and thus which overlaps are possible. Choosing a good partition, however, requires accurately estimating each combination's post-overlap cost, which requires scheduling it and measuring the resulting execution on hardware. A partition balanced for serial execution cost can become the pipeline bottleneck after overlap, because stages that look equal in serial time hide vastly different fractions of their communication. Existing pipeline systems sidestep this coupling by assuming uniform overlap efficiency—an assumption that holds for homogeneous models but fails under heterogeneity. In our experience, domain experts then spend weeks hand-tuning this interplay for each new model architecture.*

原文（§3.1.1，边先定、层后装）：

*The pipeline schedule template determines a set of virtual stages and which of them may execute microbatch operations concurrently on the same rank. These relationships define an overlap graph \(G=(\mathcal{S}, \mathcal{E})\). [...] With the graph topology fixed by the template, the layers each node carries remain to be selected.*

§1 说切分和 overlap scheduling 循环依赖。能调的**不是**「任意指定第 3 层 A2A 去盖第 17 层 attention」，而是：模板已经画好的那条 **overlap 边**，两端各装哪一段连续层。

### 边是什么

Interleaved 1F1B（VPP）先钉死一张图（论文 §3.1.1 的 overlap graph）：

- **点** = 虚拟阶段（一个 PP rank 上的一个 VPP chunk）。
- **边** = 这个模板规定的一次重叠机会：同一物理 rank 上，两个虚拟阶段（或同一阶段的两个 microbatch）会在稳态里同时跑。边上还标了方向，例如「s 的 backward 盖 t 的 forward」。s 和 t 也可以是同一个点（自环：同一 chunk、不同 microbatch 的 F 和 B）。

PP 度数、VPP 交错数、1F1B 规则一定，点和边就定了。Tessera **不改这张图**。

**点 / 边是 Tessera 的搜索图，不是 Megatron 源码里的名字。** Megatron 已有的是 VPP **chunk**（虚拟阶段）和 interleaved 1F1B 里「同一 rank 上哪两个 chunk / microbatch 的 F/B 会碰到」——后者在代码里是 `combined_1f1b` 的配对，没有建成一张 `G=(S,E)`。Tessera 把 chunk 收成**点**、把这次碰到收成**边**，好做 MILP 切分。不要和 Megatron 的 `ScheduleNode` 混：那是层内更细的调度单元（attn / dispatch / mlp / combine），对应 Tessera 排交错时 DAG 里的 task，不是 overlap graph 的点。对照：[overlap_moe_expert_parallel_comm.md](./overlap_moe_expert_parallel_comm.md)、[ep_a2a_overlap_code_walkthrough_outline.md](./ep_a2a_overlap_code_walkthrough_outline.md)。

### 切分装的是点上的层

每个点还是空的，要往里放一段**连续层**（一个 chunk）。常规按串行时间均分；Tessera 在均分附近挪切刀，给每个点若干候选。选好每个点装哪一段，才得到具体的 overlap pair，才能去排 Dispatch / Attn / MLP / Combine 的交错。

所以「边上两边各放哪些层」= 改切刀，让已经存在的那条边的两个端点换内容。边还在，pair 的类型变了。

### 用 8 层走一遍

这是为了看懂「边不动、只挪切刀」编的例子，不是论文 Fig. 3 里的 A/B/C/D。

先把 8 层排成一排。G = Gated DeltaNet（算得快），S = softmax attention（长序列下比 G 重很多）。每层后面都有 MoE，图里省略。

```text
层号   L0   L1   L2   L3   L4   L5   L6   L7
类型    G    G    G    S    G    G    G    S
```

PP=2、VPP=2：整网按**层序**切成 4 段连续层，叫 chunk0–3。下面按每段 2 层画（切法 A）；物理卡只有两张，交错挂载（Megatron interleaved VPP 的常规画法，不是 Tessera 发明的）：

```text
层序 ──→         第1轮虚拟阶段                    第2轮虚拟阶段
                 chunk0         chunk1           chunk2         chunk3
                 L0 G, L1 G     L2 G, L3 S       L4 G, L5 G     L6 G, L7 S

Rank 0           [ c0          ]                 [ c2          ]

Rank 1                          [ c1          ]                 [ c3          ]
```

同一 rank 的两块在层序上不相邻：microbatch 先走完 c0→c1（第一轮虚拟阶段），再走 c2→c3（第二轮）。所以 Rank 0 上同时能露面的是 **c0 和 c2**，不是 c0 和 c1。

1F1B 模板规定：Rank 0 稳态里，**chunk0 的 backward** 和 **chunk2 的 forward** 会同时跑（两个不同 microbatch）。这就是边 e。下面只盯 Rank 0 这一对，Rank 1 同理。

「切刀」= 在层序上画竖线，决定每段有几层。竖线位置变了，Rank 0 上那两个框里装的层就变了；两个框仍然是 chunk0 和 chunk2，边 e 没换。

**切法 A：每段 2 层（按层数均分）**

```text
         | chunk0 | chunk1 | chunk2 | chunk3 |
层       L0 L1    L2 L3    L4 L5    L6 L7
类型     G  G     G  S     G  G     G  S
谁上哪张 Rank0    Rank1    Rank0    Rank1
```

Rank 0 同时跑的不是「先整段 c0 再整段 c2」，而是同一段墙上时间里两件微批的细粒度 task 交错（论文 Fig. 2 / MCore combined 1F1B）。切法 A 时两边都是两层轻量 G：

```text
Rank 0，边 e（切法 A）
时间 ──────────────────────────────────────────────────────────→

        microbatch i 的 chunk0 backward（从后往前：先 L1 再 L0）
c0 BWD  L1 G: [Attn][Disp A2A][MLP][Comb A2A]  L0 G: [Attn][Disp][MLP][Comb]
                     ~~~~~~~~       ~~~~~~~~              ~~~~      ~~~~

        microbatch i+1 的 chunk2 forward（从前往后：先 L4 再 L5）
c2 FWD  L4 G: [Attn][Disp A2A][MLP][Comb A2A]  L5 G: [Attn][Disp][MLP][Comb]
                     ~~~~~~~~       ~~~~~~~~              ~~~~      ~~~~

两条 CUDA stream 上的一种典型交错（示意，不是源码逐步对照）：

comp   [c0 L1 Attn][c2 L4 Attn][c0 L1 MLP][c2 L4 MLP][c0 L0 Attn] ...
comm   [     c0 L1 Disp A2A    ][  c2 L4 Comb A2A   ][ c0 L0 Disp ] ...
              ↑ 通信藏在另一侧的 Attn/MLP 下面
```

`~~~~` 是 EP A2A。两边都是「两层 G + MoE」，计算短、A2A 相对显眼，同一套交错往往能藏住不少通信（论文 Fig. 4 里 C–C 那种，约 −40%）。

**切法 B：第一刀往右挪，把 L3 的 S 划进 chunk0**

只动竖线，不改「谁和谁叠」：

```text
         |    chunk0     |chunk1|  chunk2 |chunk3|
层       L0 L1 L2 L3     L4     L5 L6     L7
类型     G  G  G  S      G      G  G      S
谁上哪张 Rank0           Rank1   Rank0     Rank1
```

Rank 0 叠的**还是**「c0 BWD ↔ c2 FWD」这条边，只是两条时间线上装的层变了。对照切法 A：那边是 2 层对 2 层；这边变成 4 层对 2 层。

```text
Rank 0，边 e（切法 B）——和切法 A 同一条边，只是 c0 变长
时间 ──────────────────────────────────────────────────────────→

        microbatch i 的 chunk0 backward（从后往前：先最重的 L3 S，再 L2、L1、L0）
c0 BWD  L3 S: [=======Attn=======][Disp][MLP][Comb]
                 ↑ 比 G 的 Attn 长很多
                L2 G: [Attn][Disp][MLP][Comb]
                L1 G: [Attn][Disp][MLP][Comb]
                L0 G: [Attn][Disp][MLP][Comb]

        microbatch i+1 的 chunk2 forward（还是只有两层 G）
c2 FWD  L5 G: [Attn][Disp][MLP][Comb]  L6 G: [Attn][Disp][MLP][Comb]

和切法 A 比（只看「有几段」）：

        切法 A    c0 BWD  |---- L1 G ----|---- L0 G ----|
                  c2 FWD  |---- L4 G ----|---- L5 G ----|     两边一样长

        切法 B    c0 BWD  |======== L3 S ========|--L2--|--L1--|--L0--|
                  c2 FWD  |---- L5 G ----|---- L6 G ----|               上长下短
```

「左边框 / 右边框」就是上面这两条时间线，不是又切了两块卡。边没换，c0 那条线因为多进了 L3 的 S 而变长；c2 仍是两层 G。同一套交错套上去，短的那条很快跑完，长的那条（尤其是 S 的 Attn）盖不住或把 A2A 挤到外面，overlap gain 就会掉（论文 Fig. 4 里 D–D 那种，约 −14%）。这就是「边固定、两端装哪几层可调」：调的是竖线，不是另找一对 chunk 去 overlap。

**Megatron 对应切法 A，不是切法 B。** `--num-layers-per-virtual-pipeline-stage` 按层数均分 VPP chunk；`--overlap-moe-expert-parallel-comm` 再对所有 pair 套**同一套**细粒度交错（forward combine 对齐 backward attention 那种）。生产里有时按串行 FLOPs 微调边界（Tessera 内部基线也是这样），精神仍是「先按串行代价切齐，再套固定模板」，不是按 post-overlap cost 去试切法 B。切法 B 以及「为每对 pair 另合成交错」才是 Tessera 要搜的。手写 `--pipeline-model-parallel-layout` 可以做出 B 这种不均分，但那是人调，不是 MCore overlap 的默认行为。

### 和「谁和谁 overlap」的关系

| 问 | 答 |
|---|---|
| 能不能让任意两层去 overlap？ | 不能。只有模板画出来的边。 |
| 那「谁和谁」还能变吗？ | 能。通过挪切刀，改变边两端装的是哪些层。层变了，pair 类型就变了。 |
| 切好之后还能调什么？ | 这对已经定下来的层，Dispatch / Attn / MLP / Combine 怎么交错（overlap scheduling）。 |

循环依赖：要知道切法 B 好不好，必须先给「新的两端」排出交错并在真机上量 post-overlap cost；量完才知道这刀该不该这么切。现有系统假定所有 pair 的 overlap 效率一样，就把这个环跳过去了。

---

# 附录1：不懂的英文句子

## 「overlap gain differs by \(3\times\)」（§1）

原文：*A fixed overlap strategy applies one interleaving to all; it fits some combinations but leaves more communication exposed in others. In our measurements, the resulting overlap gain differs by \(3\times\).*

译文：固定 overlap 策略对所有组合套同一套交错；它适合其中一部分，却让另一些组合露出更多通信。我们的测量里，由此得到的 overlap gain 相差 \(3\times\)。

怎么读：**不是** Tessera 比基线快 3 倍，也**不是**某次通信藏掉了 3 倍时间。overlap gain 是这对 pair 相对「两侧串行跑完」省下的墙上时间比例。同一套固定交错套到不同 pair 上，省得多的和省得少的差约 3 倍。Fig. 4：C–C 降 41.6%，D–D 降 14.0%，\(41.6 / 14.0 \approx 3\)。
