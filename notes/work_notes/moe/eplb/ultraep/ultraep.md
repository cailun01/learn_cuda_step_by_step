> 论文：[UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing](../../../../../markdowns/papers/UltraEP-Unleash%20MoE%20Training%20and%20Inference%20on%20Rack-Scale%20Nodes%20with%20Near-Optimal%20Load%20Balancing.pdf_by_PaddleOCR-VL-1.6.md)

https://arxiv.org/abs/2606.04101
https://github.com/Dots-Infra/UltraEP
https://github.com/Dots-Infra/Megatron-LM-UltraEP

# 概述
这篇论文介绍了 **UltraEP**，这是首个针对机架级节点（Rack-Scale Nodes, RSNs）设计的**精确负载、实时**专家并行（Expert Parallelism, EP）均衡器，旨在解决大规模混合专家模型（MoE）在训练和推理首词生成（prefill）过程中的专家负载不均衡问题。

---

## 核心挑战：非平稳负载不均衡
传统的 MoE 均衡器（如 EPLB）通常依赖历史统计数据进行周期性重新分配，但这在实际部署中往往由于负载模式的快速波动（非平稳性）而失效。

*   **动态性强**：在不同微批次（microbatch）、模型层和数据领域之间，专家的受欢迎程度会发生剧烈变化。
*   **瓶颈放大**：专家负载不均会导致计算掉队者（stragglers）、全对全（all-to-all）通信瓶颈以及激活内存峰值。

---

## UltraEP 的核心创新
UltraEP 利用机架级节点（RSN）提供的扩展高带宽连接，在**每一层和每一个微批次**的执行关键路径上进行实时重均衡。

### 1. 控制平面：配额驱动计划器 (Quota-driven Planner)
UltraEP 抛弃了基于预测的策略，转而采用**精确负载（Exact-load）**。
*   **联合优化**：同时优化专家副本（replication）的创建和令牌重路由（token reroute）。
*   **高效算法**：通过阈值二分查找，直接优化路由后的负载配额，确保每个新创建的副本都能携带足够的有用负载。

### 2. 数据平面：RSN 原生通信
为了将专家状态传输的开销降至最低，UltraEP 针对机架内拓扑进行了优化：
*   **持久化分片流化 (Persistent Tile Streaming)**：将传输任务分解为 GPU 端的分片级任务，以饱和利用 RSN 带宽。
*   **中继扇出缓解 (Relay-based Fan-out Mitigation)**：针对拥有大量副本的热点专家，构建分块流式中继树，平衡发送端的流量负担。

---

## 主要性能表现
论文通过在 106B 到 671B 参数规模的 MoE 模型上进行验证，展示了显著的加速效果：

| 评估指标 | 表现结果 |
| :--- | :--- |
| **吞吐量利用率** | 达到了理想状态（强制均衡）吞吐量的 **94.3%** |
| **对比无均衡方案** | 吞吐量提升了 **1.49倍** |
| **不均衡度降低** | 将 Rank 间的不均衡度从 1.30–4.01 降至 **1.01–1.04** |
| **生产环境扩展性** | 在 **2560 颗 GPU** 的生产环境训练任务中表现稳定 |

> “UltraEP achieves 94.3 % of the force-balanced ideal throughput, delivering 1.49× improvement over non-balancing, while reducing the final inter-rank imbalance from 1.30–4.01 to 1.01–1.04.” [Abstract](https://alphaxiv.org/abs/2606.04101v1?page=1)

---

## 结论与意义
UltraEP 证明了通过软硬件协同设计（即利用 RSN 的高带宽网络结合实时的、配额驱动的细粒度规划），可以有效消除大规模 MoE 训练和推理中的计算与通信瓶颈。它目前已成功集成到 Megatron-LM 和 SGLang 等主流框架中，并证明了其在千卡规模生产环境下的鲁棒性。 [Conclusion](https://alphaxiv.org/abs/2606.04101v1?page=13)


# UltraEP强依赖于机架级节点（Rack-Scale Nodes, RSNs）吗？我理解像nvidia GB200 NVL可以算是RSN。如果不在RSN场景，会怎么样？

是的，NVIDIA GB200 NVL72 确实是 RSN 的典型例子——它通过 NVLink Switch 将 72 块 GPU 连接在同一个机架级 scale-up 域内，带宽达到数百 GB/s [RSN](https://www.alphaxiv.org/abs/2606.04101?page=2)。

---

## 如果不在 RSN 场景下呢？

UltraEP 对 RSN 的依赖是**硬性的**，不是锦上添花。论文说得很直接：RSNs are **necessary but not sufficient**（必要但不充分）[RSN](https://www.alphaxiv.org/abs/2606.04101?page=2)。

具体来说，非 RSN 的普通 RDMA 集群会遇到两个致命问题：

### 1. 通信开销会吃掉所有平衡收益

标准集群中，高带宽 scale-up 只局限在单台 4/8-GPU 服务器内，跨节点走的是慢得多的 scale-out 网络（RDMA，一般几十 GB/s per NIC）。**而 UltraEP 的热路径（hot path）要求在 gating 之后、token dispatch 之前，实时地将权重从主专家复制到冗余副本上**——这意味着每次前向传播都要跨节点搬运大量专家状态。论文指出："Under large-EP, moving substantial expert states across multiple nodes is **prohibitively expensive and impractical** on the hot path."[Hot Path Overhead](https://www.alphaxiv.org/abs/2606.04101?page=2)

以 Qwen3-235B 为例，一个专家的权重约 180MB。如果热专家需要复制到 8 个目的节点（fan-out = 8），跨慢速 scale-out 网络搬运 1.4GB 权重，延迟会远超过 UltraEP 当前实测的 ~0.28ms，导致热路径开销盖过平衡带来的收益。

### 2. 通信原语不匹配

UltraEP 的数据平面通信（§6）完全基于 **RSN 的 GPU 直连 peer-memory 语义**——通过 load/store 原语直接读写远端 GPU 显存，用 persistent kernel 流式传输 tiles[RSN Memory Semantics](https://www.alphaxiv.org/abs/2606.04101?page=9)。这在标准 RDMA 集群上根本不可用：跨节点需要走 send/recv 或 RDMA write，涉及 CPU 参与、内存注册、排队等开销，无法实现论文中描述的 tile 级流水线。论文在 §8.5 的通信对比中也印证了这一点：PyTorch distributed 和 DeepEP 的跨节点专家复制延迟比 UltraEP 慢 **3.1×–5.5×**[Communication](https://www.alphaxiv.org/abs/2606.04101?page=12)。

---

## 如果强行用在非 RSN 环境会怎样？

论文虽然没有直接做这个消融实验，但根据其设计可以推断：

- **热路径延迟剧增**：权重搬运从 scale-up（~数百 GB/s）切换到 scale-out（~数十 GB/s），且多了协议栈开销，balance planning + weight distribution 的总延迟会从当前的亚毫秒级膨胀到数毫秒甚至更高
- **平衡可能适得其反**：如果 hot-path 延迟太大，可能比不做平衡的 token all-to-all 瓶颈还慢，整体吞吐反而下降
- **只能退化为更保守的方案**：放弃每 micro-batch、每 layer 做平衡，回到类似 EPLB 的周期性历史预测方案——那就回到了 UltraEP 想要解决的问题本身

**所以 RSN 是 UltraEP 的前提条件**。GB200 NVL72、NVIDIA Vera Rubin POD、AMD Helios 等机架级系统正是它瞄准的硬件形态。


# 负载均衡

UltraEP 在 gating 之后、token 发送之前，做三件事，全部在 GPU 上实时完成：

**① 算方案**：拿到当前 micro-batch 每个专家实际收到了多少 token，在 GPU 上几十微秒算出一个"谁该复制到哪里、token 该怎么重新分"的方案。目标是把每个设备上的负载压到接近平均值的水平。

**② 搬权重**：按方案把热专家权重复制到空余的 GPU 上——利用机架内的高速直连带宽，用专为此场景设计的流式传输引擎把这次搬运压到亚毫秒级。

**③ 重新路由**：每个 token 在发出时，按第一步算好的分配方案，直接发到对应的目标设备。

结果就是**每层、每 micro-batch、每 token 都基于确切的当前负载做最优分配**，而非像过去那样依赖历史统计、隔几十步才调一次——所以能把设备间的不平衡从 1.3–4.0 倍压到 1.01–1.04 倍。


UltraEP 的核心思路是：**拿到 gating 后的确切负载（exact load），就在当前 micro-batch 内、当前 layer 上，实时重新分配负载**。它由三个紧密耦合的组件组成：

---

## 整体流程

在标准 MoE 前向中，UltraEP 插入了两个额外步骤，全部在 GPU 上完成，无需 CPU 介入：

```mermaid
flowchart LR
    A[Gate: 路由决策] --> B[Notify-Dispatch: 收集全局负载矩阵 Λ]
    B --> C[Quota Planner: 在 GPU 上求解复制 + reroute 方案]
    C --> D[Weight Distribution: 将主专家权重复制到冗余 slot]
    D --> E[Reroute + Token Dispatch: 按方案发送 token]
    E --> F[MoE Compute]
```

这三步（planning + 权重搬运 + reroute）都落在关键路径上，但论文称总开销仅约 **0.33ms**[Latency](https://www.alphaxiv.org/abs/2606.04101?page=11)。

---

## 1. 配额驱动规划（Quota-Driven Planning, §5）

这是 UltraEP 平衡质量的核心。它不先决定复制哪些专家、再独立做 reroute，而是**直接求解每个专家实例的最终负载配额 $U = \{u_{e,t}\}$**——即每个 rank $t$ 上的专家 $e$ 实例应该承担多少 token。

### 第一步：Replication——找出最小可行阈值

算法对负载阈值 $\tau$ 做**二分搜索**（从平均 rank 负载到最大 rank 负载之间）。对每个候选 $\tau$：

1. 计算每个 rank 的 **excess**（超出 $\tau$ 的部分）和 **slack**（低于 $\tau$ 的剩余容量）
2. 从过载 rank 的最热门专家开始，**贪婪地**将 excess 负载转移到有 slack 的 rank 上
3. 转移时同时满足：不超过冗余 slot 预算、同一个 expert 不重复出现在同一个 rank、每个新副本至少接受 $u_{\min}$（1024 个 token）

> "By using quota as the coupling variable, each probe reserves reroute capacity while choosing replicas. This avoids enumerating replica sets or token-level routes, and prevents ineffective replicas that would satisfy placement heuristics but receive little traffic."[Quota Construction](https://www.alphaxiv.org/abs/2606.04101?page=7)

如果所有 excess 都能被吸收，$\tau$ 可行，尝试更小的值；否则增大 $\tau$。最终输出一个**最小可行 $\tau$** 以及对应的配额表 $U$。

### 第二步：Reroute——按配额分解 token 路径

有了 $U$ 后，reroute 把每个 source rank $r$ 到逻辑专家 $e$ 的负载 $\lambda_{r,e}$，分解成到各物理实例的细粒度分配 $q_{r,e,t}$：

1. **优先本地消费**：source rank 先消耗它自己 host 的专家实例的配额（减少跨 rank 通信）
2. **剩余负载按比例分配**：将 residual 需求按各实例的剩余配额比例分发

这就把 token 分配变成了一个**轻量的 prefix-sum 查找**——每个 rank 只需在自己的累计配额表上做二分查找，就能决定每个 token 发到哪里。

> "This reduces token assignment to a small, rank-localized upper-bound lookup, independent of the optimization procedures."[Reroute](https://www.alphaxiv.org/abs/2606.04101?page=7)

### GPU 原生求解

整个求解是一个 warp-level 并行的 CUDA kernel，一个 cooperative thread block 在单个 SM 上完成。它把负载矩阵和 placement 状态放在 shared memory 中，多个 warp 并行评估不同的阈值 probe，最后一次性输出 slot 映射、配额表和 reroute metadata。**全程无需 CPU 同步，无需 host-device 元数据搬运**。

---

## 2. RSN 原生通信（§6）

解决"方案做对了但搬不动专家状态"的问题。

### Persistent Tile Streaming（§6.1）

不同于传统通信库为每个 replica 发一次 send/recv，UltraEP 把专家权重（或梯度）切成固定大小的 tile，用一个 persistent kernel 持续从全局任务流中拉取下一个 tile。每个 tile 被 staging 到 shared memory 一次，然后写入所有目的 replica。double-buffering 让 tile 的地址翻译、同步等非负载开销被数据搬运隐藏。[Tile Streaming](https://www.alphaxiv.org/abs/2606.04101?page=8)

### Chunk Streaming Relay（§6.2）

对于 replica 数量超过 4 的热门专家，构建两级中继树：source rank 先发给 $\sqrt{|\mathcal{H}(e)|-1}$ 个中继 rank，每个中继再立即转发给其叶子节点。中继在**chunk 级别**流水线化——一个 chunk 到达中继后，立即发送，不需要等整个专家传输完成。这比单跳 broadcast 减少了 source 侧的 fan-out 瓶颈 1.3×–1.8×[Relay Evaluation](https://www.alphaxiv.org/abs/2606.04101?page=12)。

---

## 向后兼容

在训练的反向传播中，UltraEP 做**梯度还原**：把各个 replica 算好的梯度聚合回主 expert 的梯度 buffer 中，确保与无 replica 的训练语义等价。冗余 slot 不保存 optimizer state——optimizer 更新只作用在主 expert 上[Backward](https://www.alphaxiv.org/abs/2606.04101?page=8)。

---

## 最终效果

在各模型上，UltraEP 将**最终 inter-rank 不平衡从 1.30–4.01 降低到 1.01–1.04**，达到理想吞吐的 94.3%（训练与推理平均）[Results](https://www.alphaxiv.org/abs/2606.04101?page=1)。而且由于它只在 EP group 内操作，与 tensor parallelism、pipeline parallelism、data parallelism 以及 attention-side DP 全部正交兼容。





# 之前的工作存在哪些不足

UltraEP 论文将先前工作的不足归结为几个核心问题，我按严重程度依次展开。

---

## 1. 基于历史预测，无法跟踪非平稳负载

这是最根本的问题。现有平衡器（如 EPLB）依赖**历史路由统计**来预测下一轮负载，然后周期性地调整专家放置。

> "Its effectiveness, however, depends on the stationarity of the load patterns. On frontier MoE models with hundreds of experts, we observe that expert popularity shifts sharply across microbatches, layers, and data domains in both training and serving."[Motivation](https://www.alphaxiv.org/abs/2606.04101?page=1)

论文在 §3 用实际数据展示了两种场景下这种非平稳性有多严重：

- **训练场景（Fig. 5）**：训练早期路由器尚未稳定，负载高度动荡；即使到了训练后期（global batch 3500+），auxiliary loss 的负反馈机制和 DeepSeek 式的 router bias 补偿也会持续调节专家利用率，产生明显的逐 micro-batch 抖动。
- **推理 Prefill 场景（Fig. 4）**：负载会随输入语义领域（科学、代码、混合）急剧变化，热门专家在相邻 batch 之间就会漂移。

**后果就是 Fig. 6 展示的**：当实际负载偏离历史统计数据时，EPLB 不但无法消除不平衡，甚至可能**制造新的 straggler**——结果比不做平衡还差：

> "EPLB relies on historical load statistics and cannot track fast, non-stationary load shifts in either prefill or training. When the realized load deviates from the statistics used to derive the expert layout, EPLB can even worsen imbalance, creating spikes and new stragglers."[EPLB Limitations](https://www.alphaxiv.org/abs/2606.04101?page=4)

---

## 2. 解耦 placement 和 reroute，优化目标失配

EPLB 等做法是两阶段解耦的：先根据历史负载决定专家放置（replication），再在运行时用独立的启发式策略（如 round-robin）做 token reroute。但这两个阶段的优化目标并不一致——

**EPLB 优化的是"前置分布"（pre-reroute imbalance），而不是"最终负载"（post-reroute load）**。UltraEP 指出，真正决定性能瓶颈的是 reroute 之后每个 rank 上的实际负载。盲目复制"看起来热"的专家，可能在实际 reroute 后没有带来多少缓解，只是浪费了冗余 slot 和带宽资源。

从 §8.5 Table 3 可以看到对比效果：在相同的 exact load 输入下，EPLB+（用 EPLB 做 placement + round-robin reroute）消耗的冗余 slot 数是 UltraEP 的 **2.4 倍**（107 vs 45），最终不平衡却是 UltraEP 的 **5 倍以上**（1.19 vs 1.03）。

---

## 3. 周期性重平衡，热路径延迟被"摊销"掩盖

传统做法使用周期性平衡（训练中每 3 个 global batch，推理中每 50 个 batch），把 planning 和 expert rearrangement 的开销"摊销"到多个步骤中。但这本质上是用**时效性换舒适度**——负载早变了，平衡方案还是旧的。

UltraEP 的立场是：与其摊销过时的方案，不如**在关键路径上做实时平衡，把单次延迟压到极低**。他们在 Fig. 13 的延迟分解中证明，UltraEP 在 Qwen3-235B 训练的 forward 中，额外引入的热路径开销仅为 **0.33ms**，占总延迟的 **1.8%**[Latency Breakdown](https://www.alphaxiv.org/abs/2606.04101?page=11)。

---

## 4. LPLB 的复制预算过于保守

LPLB 意识到了 EPLB 的问题，引入了线性规划做每 micro-batch 的 reroute 调整，但为了控制开销，**强制限制每个 expert 最多一个副本**[LPLB](https://www.alphaxiv.org/abs/2606.04101?page=10)。这个约束在严重不平衡的场景下（如 Fig. 11c 的 DeepSeek-V3 训练），导致它根本不够用——论文的评估中 LPLB 在 DeepSeek-V3 上的吞吐甚至**低于不做任何平衡的 Megatron-LM**。

---

## 5. 根本性的架构局限：没有 RSN 无法走热路径

前面所有问题背后还有一个更基础的障碍：在标准 RDMA 集群中，跨节点的权重搬运成本太高，导致实时平衡这条路根本不现实。所以前人只能在预测+周期性的框架内打转——这不是他们想不到 exact-load 方案，而是硬件条件不允许。

> "In standard RDMA clusters, high-bandwidth scale-up connectivity is confined to a single 4/8-GPU node, while inter-node traffic relies on slower scale-out networks. Under large-EP, moving substantial expert states across multiple nodes is prohibitively expensive and impractical on the hot path."[RSN Motivation](https://www.alphaxiv.org/abs/2606.04101?page=2)

RSN 的出现改变了这个前提，也才有了 UltraEP 的设计空间。
