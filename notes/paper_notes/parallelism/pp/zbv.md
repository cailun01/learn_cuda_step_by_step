# Pipeline Parallelism with Controllable Memory

> 论文：[Pipeline Parallelism with Controllable Memory](../../../../markdowns/papers/Pipeline%20Parallelism%20with%20Controllable%20Memory.pdf_by_PaddleOCR-VL-1.6.md)  
> arXiv: [2405.15362](https://arxiv.org/abs/2405.15362)（NeurIPS 2024，Sea AI Lab / NUS）  
> 开源：[zero-bubble-pipeline-parallelism](https://github.com/sail-sg/zero-bubble-pipeline-parallelism)（基于 Megatron-LM）

---

## 一、论文要点

### 1. 一句话总结

用 **building block 重复** 统一描述流水线调度，证明 **lifespan 决定峰值激活内存**；提出 **V-Shape** 调度族，用 offset 可控地在「省内存」与「近零气泡」之间滑动。

### 2. 问题

同步 PP 两大痛点：

1. **Pipeline bubbles**（设备空转）
2. **激活内存过大**（且各卡不均：首 stage lifespan 最长，首卡成瓶颈）

已有调度（GPipe、1F1B、Interleaved 1F1B、Chimera、BPipe、Zero Bubble 等）多为启发式，缺少系统方法，且多数 **内存不高效**。

### 3. 核心洞察

> **Lifespan decides the activation memory.**

激活在 `F` 开始时分配，直到 `B`/`W` 用完才释放。同一 stage 上，同时存活的 microbatch 数 ≈ \(\lceil l/T\rceil\)，故

\[
\mathrm{peak\ memory}\le\left\lceil\frac{l}{T}\right\rceil m
\]

多 stage 共卡时对各 stage 贡献求和。由此可通过设计 building block（尤其 offset）**直接控峰值内存**。

现有方法低效的两个原因：

1. **冗余依赖链**：不拆 B/W → lifespan 被拉长  
2. **内存不均衡**：各 stage lifespan 天生不等，首卡瓶颈、其他卡吃不饱  

### 4. 四步构造框架

| 步骤 | 做什么 |
| --- | --- |
| **Building Block** | 画单个 microbatch 的 F/B/W 时空排布 |
| **Repeating** | 按间隔 \(T\) 平移复制；要求无 collision |
| **Squeezing** | 保序左移，去掉冗余气泡（上图草图 → 下图真调度） |
| **Reordering（可选）** | 只动 warm-up / cool-down，不抬稳态峰值内存 |

Building block 的多样性来自三点：**model partitioning、device placement、offsets**。

高效时 \(T\) = 单个 microbatch 在单个 stage 上占用的 pass 个数（太大有稳态气泡，太小会撞车）。

### 5. 方法：V-Shape

**放置（V 形）——关键约束：恰好 \(2d\) 个 stage：**

- 切成 **恰好 \(2d\)** 个 stage（\(d\) = GPU 数），即每张卡 **正好 2 个** virtual stage（相当于固定 `vpp_size = 2`，再加反序放置）
- 前半段正向放在 device \(0..d-1\)
- 后半段 **反向** 放回 device \(d-1..0\)
- 效果：每张卡绑「长 lifespan + 短 lifespan」，摊平峰值

这与常见 **Interleaved PP** 容易冲突，见下节「与 Interleaved PP 的关系」。

**控内存：**

- 拆 backward 为 \(F/B/W\)（继承 Zero Bubble）
- 用均匀跨卡 offset \(\delta^0,\delta^1\) 调 lifespan
- 渐进峰值 \(\approx\dfrac{\delta^0+\delta^1}{6}M\)（\(M=2dm\) 为整模对单 microbatch 的总激活；公式也绑在「\(2d\) 个等大 stage」上）

**三个代表调度：**

| 调度 | \(\delta^0,\delta^1\) | 峰值内存 | Bubbles | 用途 |
| --- | --- | --- | --- | --- |
| **V-Min** | 1, 1 | \(\approx M/3\) | \(\approx 4d\) | 最省内存；microbatch 多且 F/B/W 耗时差大时易有 **repeating bubble** |
| **V-Half** | 2, 1 | \(\approx M/2\) | \(\approx 3d\) | 实用甜点，吞吐稳健 |
| **V-ZB** | 4, 2 | \(\approx M\)（同 1F1B） | \(\approx 0\) | 近零气泡，极致吞吐 |

代价：stage 间通信约翻倍（相对可忽略；VPP=2 时与 interleaved 通信量同量级）。  
附录还有：自适应搜索（给定内存上限最小化气泡）、1F1B-V（不拆 B/W，内存约 \(2M/3\)）等。

### 6. 与 Interleaved PP 的关系（重要）

工程上常用 **Interleaved / VPP** 减气泡：stage 总数 = \(v\cdot d\)（`vpp_size = v`），调度在多个 virtual stage 间交错。

| | Interleaved PP | 本文 V-Shape |
| --- | --- | --- |
| stage 数 | \(v\cdot d\)，\(v\) 常取 2、3、4… | **固定 \(v=2\)**，即恰好 \(2d\) |
| 每卡 virtual stage | \(v\) 个 | **恰好 2** 个 |
| device 放置 | 通常 **平行**：卡 \(i\) 拿第 \(i, i+d, i+2d,\ldots\) 段（长寿命容易叠在一起） | **V 形反序**：卡 \(i\) 拿前半第 \(i\) 段 + 后半对称短寿命段 |
| 主要动机 | 降 bubble（通信换吞吐） | 均衡 / 可控 **激活内存**（顺带可用 offset 冲零气泡） |

因此：

1. **`v ≠ 2` 时，现成 V-Min / V-Half / V-ZB 不能直接套。** 层数不能整除成 \(2d\) 个等大 stage、或为减 bubble 开了 `vpp_size=3/4`，都不满足本文放置与 \(M=2dm\) 推导。
2. **`v = 2` 时 stage 数碰巧相同，但不是同一个调度。** 同为 \(2d\) 个 stage，interleaved 仍是平行放置 + 自己的 1F1B 交错；V-Shape 是反序放置 + \(\delta^0/\delta^1\) building block。论文 Figure 2 正是在对比这两种放置的内存：平行有首卡瓶颈，V 形更均衡。
3. **动机不同，可互补但要重做。** Interleaved 冲 bubble；V-Shape 冲内存平衡。若既要 \(v>2\) 的 interleaved，又要 lifespan 配对省内存，需要把「长/短寿命 stage 共卡」推广到 \(v>2\)（每卡 \(v\) 个 stage 的搭配与 offset），**不在本文给出的三种调度里**。
4. **层数约束。** 均匀 V-Shape 要求层数能切成 \(2d\) 份（再加首尾 embedding/loss 的微调）。现在流行的不对称 / Flexible VPP 连「每 stage 层数相同」都不保证，与 \(2d\) 均匀假设叠加后，更不能直接套 Table 1 的 \(M/3\)、\(M/2\)。

### 7. 实验结论

设定：Megatron-LM，最多 40×A100；对照 1F1B / Interleaved / 1F1B-R / ZB-1P·2P。

- 纯 PP：相对 1F1B 吞吐约 **+7%～55%**（V-ZB 最强）
- V-Min / V-Half 激活约 **1/3、1/2**；Pareto 前沿优于基线
- 省内存可加大 microbatch → 算力强度上升；高压大模型上 **V-Half 常优于 V-ZB**
- 明显优于全量 rematerialization（1F1B-R）
- 混合并行网格搜索：相对 1F1B 约 **+16%**；长序列时 V-Half/V-Min 更能避免 OOM  
  - 内存宽裕 → V-ZB；内存紧 → V-Half；极紧 → V-Min/V-Half，V-ZB 也可能 OOM

### 8. 局限与注意

- **硬约束：恰好 \(2d\) 个 stage（等价 `vpp_size=2` + V 形反序）**；与任意 \(v\) 的 interleaved、以及层数不能整除 \(2d\) 的设置不兼容（见 §6）
- **V-Min**：\(T_F/T_B/T_W\) 差大时出现周期气泡，随 microbatch 数增长（\(O(n)\)）
- 理论分析假设 **各 stage 算力与 \(m\) 均匀**；不对称 layer 放置（如 Flexible Asymmetric VPP）下，\(M/3\)、\(M/2\) 等公式不再直接成立，但「按 \(l^s m^s\) 配对」的思路仍可用
- 未来方向：更细 / 连续 offset，进一步压内存并缓解 V-Min 的 repeating bubble；工程上若要坚持更大 \(v\) 的 interleaved，需单独推广 V 形配对
- repeating building block 不是唯一构图方式；也可无周期的贪心搜索

### 9. 阅读口诀

```text
lifespan → 峰值内存
offset   → lifespan
V 形放置 → 各卡 lifespan 之和更均衡
δ⁰,δ¹   → 在 M/3（省内存）与近零气泡（吞吐）之间滑动
```

选用建议：默认 **V-Half**；内存极紧试 **V-Min**；内存宽裕冲吞吐用 **V-ZB**。

---

## 二、符号表

### 1. Pass（计算单元）

每个 pass 占 **1 个时间格**（文中假设 F/B/W 耗时相等时的离散模型）。

| 符号 | 含义 |
| --- | --- |
| $F$ | Forward（前向） |
| $B$ | Backward for activations（激活梯度 / 反传到上一层） |
| $W$ | Backward for weights（权重梯度） |

说明：

- 来自 Zero Bubble PP：把传统一次 backward 拆成 $B$ 与 $W$。
- 经典 1F1B 不拆时，把 $B$+$W$ **绑成一个 pass** 分析即可。
- **Offset**：两个 pass 的起始时间差 $\delta(u,v)=t(v)-t(u)$，取非负整数。

### 2. 规模与内存

| 符号 | 含义 |
| --- | --- |
| $d$ | 设备（GPU）数量 |
| $n$ | microbatch 数量（附录气泡分析中常用） |
| $m$ | **单个** microbatch、**单个** stage 的激活内存 |
| $M$ | 整个模型对**一个** microbatch 的总激活内存 |
| $S_i$ | 分配到 device $i$ 上的 stage 集合 |

关系（V-Shape 均匀切分、$2d$ 个 stage）：

$$
M = 2dm
$$

### 3. Lifespan / Interval / 峰值内存

| 符号 | 含义 |
| --- | --- |
| $l$（或 $l^s$） | **Lifespan**：某 stage 上，从该 microbatch 的 $F$ 开始，到其 $B$ 或 $W$ 结束的时间长度 |
| $T$ | **Repeating interval**：building block 重复周期 |
| peak memory | 峰值激活内存 |

**Equation 1（单 stage）**

$$
\mathrm{peak\ memory} \le \left\lceil\frac{l}{T}\right\rceil m
$$

**多 stage 共卡**

$$
\text{peak memory of device } i \le \sum_{s\in S_i}\left\lceil\frac{l^s}{T}\right\rceil m^s
$$

关于 $T$：

- 高效调度：$T$ = 单个 microbatch 在单个 stage 上占用的 pass 个数
- $T$ 过大 → 稳态周期性气泡；过小 → collision
- 合法 building block 重复后，稳态常出现 $d\times T$ 矩形重复单元

### 4. V-Shape 放置与下标

```text
device:  0        1        2        3     （d=4 示例）
stages:  s0,s7    s1,s6    s2,s5    s3,s4
```

| 符号 | 含义 |
| --- | --- |
| $c\in\{0,1\}$ | device 上第几个 stage：`0`=前半，`1`=后半 |
| $i\in\{1,\ldots,d\}$ | device 下标 |
| $F_i^c$ | device $i$、半段 $c$ 的 Forward；对应 stage $cd+i$ |
| $B_i^c$, $W_i^c$ | 同理 |
| $t(v)$ | pass $v$ 的时间格下标 |

### 5. Offset 族

| 符号 | 定义 |
| --- | --- |
| $\delta(u,v)$ | $t(v)-t(u)$ |
| $\delta F_i^0$ | $\delta(F_i^0, F_{i+1}^0)$ |
| $\delta F_i^1$ | $\delta(F_i^1, F_{i-1}^1)$ |
| $\delta B_i^1$ | $\delta(B_i^1, B_{i+1}^1)$ |
| $\delta B_i^0$ | $\delta(B_i^0, B_{i-1}^0)$ |

均匀简化（平衡各卡）：

$$
\delta_F^0 = \delta_B^1 = \delta^0,\qquad
\delta_F^1 = \delta_B^0 = \delta^1
$$

$$
\text{peak}
\approx \frac{\delta^0+\delta^1}{6}M
$$

同 device 内小 offset 暴力搜索（$<T$）；$W$ 在 F/B 排定后贪心填空。

更精确峰值：

$$
\text{V-Min: }\left\lceil\frac{d+2}{3}\right\rceil\frac{M}{d},\qquad
\text{V-Half: }\left\lceil\frac{d+1}{2}\right\rceil\frac{M}{d}
$$

### 6. 自适应搜索（附录 A）

| 符号 | 含义 |
| --- | --- |
| $K$ | 切分点：前 $K$ 行与后 $d-K$ 行可用不同 uniform offset |
| $\delta_{<K}^0$ 等 | 两段各自的 offset |

在内存上限下搜气泡最小的 building block；均匀时峰值落在 $\{\frac{k}{6}M\}$。

### 7. 气泡分析（附录 E）

| 符号 | 含义 |
| --- | --- |
| $T_F,T_B,T_W$ | F/B/W 真实耗时 |
| $\tau$, $T_\tau$ | 依赖路径及其时间（运行时间下界） |

- V-Min 易有 **repeating bubble**（随 $n$ 成 $O(n)$）
- V-Half 多数实际耗时下可保持 $O(d)$ 气泡；条件之一：  
  $T_W+2T_B\ge 2T_F$ 且 $T_W+2T_F\ge 2T_B$
- 经验下界（单位时间、峰值 $km$）：$\mathrm{runtime}\ge 6n+6d-3k-1$

### 8. 实验缩写

| 符号 | 含义 |
| --- | --- |
| PP / TP / DP | Pipeline / Tensor / Data Parallelism |
| MicroBS / mbs | microbatch size |
| MFU | Model FLOPS Utilization |
| 1F1B-R | 1F1B + 全量 activation rematerialization |
| ZB-1P / ZB-2P | Zero Bubble 自适应，内存上限约 1× / 2× 1F1B |
| 1F1B-V | V 形放置但不拆 B/W，内存约 $2M/3$ |

### 9. 构造关系图

```text
设计 building block
  ├─ 切分：2d stages，V 形放置
  ├─ 调 δ⁰, δ¹
  │     → lifespan l → peak ≈ ⌈l/T⌉ m
  └─ T = 每 stage 的 pass 数（高效时）
        → Repeat → Squeeze →（可选）Reorder
              → V-Min / V-Half / V-ZB / Adaptive
```
