# Mixture-of-Kittens (MoK) 概述

> 来源：[Mixture-of-Kittens: our open-source MoE megakernel for NVL72s](../../../../markdowns/blog/Mixture-of-Kittens_our_open-source_MoE_megakernel_for_NVL72s.md)  
> 原文：[cursor.com/cn/blog/mixture-of-kittens](https://cursor.com/cn/blog/mixture-of-kittens)  
> 代码：[github.com/cursor/mixture-of-kittens](https://github.com/cursor/mixture-of-kittens)  
> 作者：Stuart Sul, Nash Brown, Henry Wildermuth, William Lin, Federico Cassano（Cursor Research, Aug 2026）

## 概述

MoK 把 DSV3 风格 MoE 的 dispatch / expert FFN / combine（含前后向）全部融进一个确定性 megakernel，面向 GB300 NVL72 的全 NVLink 域，用 pull/push 方向选择、中等粒度 minibatch、inter-SM 重叠和 ring buffer（macrobatch）把通信藏进计算，并尽量消灭 CPU–GPU 同步。

## 它解决什么问题

Composer 训练里 MoE 层经常占端到端一半以上时间。Cursor 先前已优化 MXFP8/NVFP4 计算核与推理侧 warp decode，但通信仍是瓶颈；搬到 GB300 NVL72 后又多了两个约束：

1. NVL72：72 GPU 在同一 NVLink 域，适合细粒度跨卡 overlap，调度必须让链路尽量打满。
2. Grace CPU 偏慢：GPU stream 很容易追上 CPU，CPU 侧分配 buffer / 同步会让 GPU 空转。

因此不能再「算子算得快 + 外面另开通信库」，而要把通信写进同一 kernel，并减少 host 参与。

## 目标场景与基线

- 目标层：DeepSeek-V3 风格 MoE（shared expert + 大量 routed experts，SwiGLU FFN）。
- EP：例如 256 experts、EP=64 → 每卡 4 个 routed expert + shared expert；token 需 dispatch / combine A2A。
- 评测：单层 EP=64、2048 tokens/GPU；模型形状覆盖 Kimi / GLM / Qwen / DeepSeek 等。
- 公开基线：NCCL+PyTorch、DeepEP+PyTorch、DeepEP+TE、HybridEP+Megatron。

## 核心设计

### 1. 通信方向：pull dispatch + push combine

#### 1.1 场景：token 需两次跨 rank 传输

在 EP 下，每个 rank 仅持有部分 expert。对单个 token：

1. Dispatch：将激活从 token 所在 rank 传输到持有被选中 expert 的 rank，再在本地执行 FFN。
2. Combine：将 expert 输出传回 token 原 rank，再做加权求和。

Backward 为反向数据流：先沿 expert 输出路径回收梯度（文中称 reverse-combine），计算后再将激活侧梯度送回原 rank（reverse-dispatch）。本质仍是两次跨 rank 传输，方向对调。

#### 1.2 Push / Pull：事务由哪一侧发起

经 NVLink 传输一块数据时，总由一侧发起事务：

| | Push | Pull |
|--|------|------|
| 发起侧 | 数据持有 rank 向远端发起写入 | 数据需求 rank 从远端发起读取 |
| 语义 | remote write：`src → dst` | remote read：`dst ← src` |
| Dispatch | token 所在 rank 将 token 写入 expert rank 的 buffer | expert rank 按本地需求从 token 所在 rank 读取 |
| Combine | expert rank 将输出写回 token 原 rank | token 原 rank 从 expert rank 读取输出 |

DeepEP 等实现多采用 push。常见理由是：push 的协议开销更低，流量高度单向，因而更容易把发送侧（TX）的可用带宽用满。MoK 的结论是：综合考虑调度复杂度、链路带宽利用率与 completion signalling 开销等因素，dispatch 与 combine 应分别选择不同方向，。

#### 1.3 调度：为何 pull dispatch 更易满足约束

高效 dispatch / combine 需同时满足：

1. 链路空间并行：机架内尽可能多的 `(source rank → destination rank)` NVLink lane 并发承载流量，避免流量长时间集中在少数边、其余边空闲，从而提升全互联域的有效带宽利用率。
2. 按本地 expert 有序到达：落入某 rank 的 token 按该 rank 本地 expert 顺序排列，以便 expert-grouped GEMM 尽快凑齐 tile。
3. 零本地重排（zero local copy）：token 直接写入各 expert 的连续内存，到达后即可参与计算。
4. 调度开销可控：构造通信调度表（schedule）的代价应远小于实际传输与计算。

此处 schedule 指通信调度表（不是 CUDA 的 kernel 调度）：一张按发送/接收顺序排列的表，逐行规定「从哪个 rank、哪个下标读/写到哪个 rank、哪个下标」。表的行序即 NVLink 上的传输次序。

Push dispatch 的难点：发起侧为 token 所在 rank，必须为每个 token 指定 `{src_index, dst_rank, dst_index}`。此外：

- 发送序列需对 `dst_rank` 做 round-robin 交错，才能使出边在多目的 rank 上并行饱和；
- 多个 source rank 不得写入同一 `dst_index`，因而各 rank 本地构造的通信调度表在全局下标分配上必须无冲突——需跨 rank 协调，并伴随多次排序。

Pull dispatch 的优势：发起侧为 expert 所在 rank（destination）。Destination 自行决定本地 buffer 第 `i` 个位置的来源；通信调度表仅两列 `{src_rank, src_index}`，且行号即本地 destination buffer 下标。由此：

- 落点顺序由 destination 决定，可直接按本地 expert 连续排布；
- 无需跨 rank 协商 `dst_index` 分配；
- 实现上遍历全局 routing，将落入本 rank 的 token 写入通信调度表（device 侧执行，约占 MoE 总时间 < 3%）。

概括：

> Push dispatch：由 source 决定远端 buffer 写入下标，下标空间需全局无冲突。  
> Pull dispatch：由 destination 决定本地 buffer 填充顺序，并从 source 按需读取；下标空间本地即可确定。

#### 1.4 Combine 采用 Push：复用同一份通信调度表

Pull dispatch 得到的通信调度表以 destination 为视角：`{src_rank, src_index}`，行号对应本 rank expert buffer 中的 token 下标。

Combine 时数据方向相反：需将本 rank 的 expert 输出送回 token 原 rank。若采用 push combine，可将表中 `{src_rank, src_index}` 重新解释为 `{dst_rank, dst_index}`——即沿 dispatch 的逆路径写回。

因此同一份通信调度表可复用于四个通信算子：

| 阶段 | 方向 | 通信调度表用法 |
|------|------|----------------|
| Forward dispatch | Pull | destination 按表发起 remote read |
| Forward combine | Push | source 按同一张表发起 remote write（src→dst 解释） |
| Backward reverse-combine | Pull | 与 forward dispatch 同构 |
| Backward reverse-dispatch | Push | 与 forward combine 同构 |

该方向组合的另一收益是：可消除关键路径上的跨 rank、多 lane completion signalling（见下节）。

#### 1.5 带宽利用率：协议开销更低 ≠ 有效吞吐更高

文中 NCU 微基准（256×256 BF16 tile）：

- Push：总传输字节更少（约少 12.4 KB），流量高度单向。
- Pull：总传输字节更多，但协议元数据分布在双向。

GB300 第五代 NVLink 标称带宽（约 1.8 TB/s）以双向同时饱和为前提。MoE dispatch/combine 的实际流量多为小报文 + expert 负载不均衡：单向 push 更易在链路上产生空闲气泡（idle bubble）。实测在不均衡 dispatch 下，pull 的 NVLink 带宽利用率可比 push 高约 29%。因此「push 协议开销更低」并不等价于「在 MoE 工作负载上有效吞吐更高」。

#### 1.6 Completion signalling

FFN 开始前，destination 必须确认目标 token 已对其可见。

- Push dispatch / Pull combine：payload 到达后，仍依赖对端 completion signal。Dispatch 时一个 rank 最多需等待 71 个 peer 的 signal，并执行 memory fence；数据可能已在本地，仍阻塞于同步。
- Pull dispatch / Push combine：由需求侧发起 load；load 完成即表示数据就绪，无需额外跨 rank completion signal。Signalling 局限在本 rank 内，开销不随 EP degree 线性增长。

微基准：push dispatch signalling 约 103 µs，pull 约 18 µs（约 5.8×）。在 megakernel 中此类等待会反复累积，故 forward dispatch 采用 pull。

#### 1.7 小结：MoK 的方向选择

```text
Forward:   Pull dispatch  →  (本地 FFN)  →  Push combine
Backward:  Pull reverse-combine  →  (本地 bwd)  →  Push reverse-dispatch
```

三点收益：

1. 调度：pull dispatch 的通信调度表构造更简单，token 按本地 expert 直接落地；push combine 复用同一份通信调度表。
2. 带宽利用率：在小报文、expert 不均衡的 MoE 流量下，pull dispatch 实测 NVLink 有效利用率更高。
3. Signalling：关键路径避免「等待最多 71 个 peer」的跨 rank completion 同步。

> 配图见原文 `push_vs_pull_dispatch.png`：左侧为 source 侧 push 与 signal；右侧为 destination 侧 pull。

### 2. Overlap 粒度：可调 minibatch（中间档）

过粗或过细都不好：

- 过细（如按一次 MMA 256 token）：tensor core 流水喂不满。
- 过粗（DeepEP 式大批到达再算）：首尾等待长。

MoK 用可调节 minibatch \(T\)。启发式：每个 expert grouped-GEMM 至少 2 个 full wave（Blackwell 上单 SM tile \(128\times256\)）：

\[
T \ge \frac{2 C \cdot 128 \cdot 256}{\min(2I, H)}
\]

以 Kimi 2.5 为例：\(H=7168,\ I=2048,\ C=148\) → \(T \ge 2368\)；微基准在 \(T=2560\) 附近最快。

### 3. Overlap 调度：Inter-SM（comp SM / comms SM）

用 TMA 时，不到 1/3 SM 就能打满 NVLink，因此：

- comms SM：pull dispatch / push combine（以及反向对应操作）
- comp SM：expert FFN（MLP-SwiGLU）
- 两侧用本地 counter 互发「minibatch 就绪」信号

Forward 节奏大致是：先打完 dispatch，再 combine；等待首轮 dispatch 时塞 shared expert；backward 先做 dgrad + SwiGLU bwd，wgrad 推迟到全部 minibatch dgrad 之后（可与最后 reverse-dispatch overlap，且 token 维做 reduction 更稳）。

### 4. Macrobatch ring buffer：去掉 CPU–GPU 同步

各 destination rank 在 router 之后才能知道「本轮会收到多少 token」，该规模事先未知。常见两种处理：

1. Token dropping：为 destination buffer 设固定上限，超出部分直接丢弃、不进 expert FFN——实现简单，但损害训练质量。
2. CPU–GPU 同步后再按精确尺寸分配：在 device 上由 router 结果统计各 rank 的 token 数，再将这些 count 回传到 host；CPU 据此 `cudaMalloc` / 调整为恰好大小的 buffer，再启动后续 kernel。GPU stream 必须停下来等待 CPU 完成分配与下发，无法领先于 host 线程继续执行。

在 GB300 NVL72 上，Grace CPU 相对 GPU 偏慢，路径 2 的 host 同步尤其昂贵（文中甚至观察到 logging、上报 metrics 等 CPU 工作也会卡住 GPU）。因此 MoK 要尽量消除这类同步。

MoK 的做法是固定大小环形缓冲（macrobatch），无需按精确 token 数向 CPU 申请 buffer。环按 minibatch 切成若干固定大小的缓冲区片段（下文称 slot）：每个 slot 容纳一轮 minibatch 的 token；dispatch 写入某个 slot，combine 读出并释放后，该 slot 可被后续 macrobatch 复用。

- Forward：上一 macrobatch 某 minibatch 的 combine 与下一 macrobatch 对应 minibatch 的 dispatch 交错进行，二者复用环上同一 slot——combine 排空后立即用新 dispatch refill。
- Backward 需 activation replay（后续写入会覆盖环上先前保存的激活）：前向按逆序 macrobatch 遍历，使环末尽量满或含全部 token，从而减少 replay；replay 只做到 SwiGLU（backward 只需 down 的输入激活与输出梯度）。

## 实现侧要点

| 点 | 内容 |
|----|------|
| Megakernel | 任务级 overlap，避免多次 launch；软件划分 SM，比 green context 多 stream 更可控 |
| Determinism | 固定浮点运算顺序，同输入 bitwise identical（ablation / on-policy RL） |
| CLC | Blackwell Cluster Launch Control，可向高优先级 stream 让出 SM，便于与机架间 FSDP all-gather 等 RDMA overlap |
| MXFP8 | 训练用 MXFP8；shared expert 仍 BF16；量化融进 dispatch / grouped GEMM / SwiGLU |
| Router grad | SonicMoE 式：用 SwiGLU act 与 down dgrad 内积，融进 SwiGLU bwd |
| 可调参 | forward/backward 各自的 comms SM 数、minibatch size |

## 性能结论

相对最快公开基线（单 NVL72、EP=64）：

| 模式 | 加速 |
|------|------|
| MXFP8 forward | up to 2.37× |
| MXFP8 backward | up to 1.78× |
| BF16 forward | up to 1.92× |
| BF16 backward | up to 1.58× |

生产栈（512 GPU、多 NVL72，相对原 DeepEP + 自研 MXFP8 MoE compute）：

| | DeepEP-based | MoK |
|--|--------------|-----|
| tokens/s/GPU | 760.9 | 1070.2（1.41×，约 +41%） |

## 结构速览

```text
Router → 通信调度表 Φ (device)
       → megakernel {
            comms SM: pull dispatch (minibatch) ↔ ring slots
            comp  SM: shared expert | routed SwiGLU FFN
            comms SM: push combine (与下一 macrobatch dispatch 交错)
         }
       → (backward: reverse-combine → dgrad → reverse-dispatch; wgrad 延后; 必要时 replay)
```

## 阅读地图

1. 原文 §通信方向：为何不是「一律 push」。
2. §粒度 + inter-SM：minibatch 与 SM 分工如何对齐 Blackwell。
3. §macrobatch / reversed ring：Grace 上如何干掉 CPU 同步与控制 replay。
4. 本地镜像与图：`markdowns/blog/Mixture-of-Kittens_...md`、`imgs/mixture_of_kittens/`。
