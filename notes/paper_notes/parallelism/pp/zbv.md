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

# 图片解释

## figure 2

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1d59c0a0-295f-46ce-9944-487b8c56a6b1/markdown_3/imgs/img_in_image_box_240_1121_583_1265.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A11Z%2F-1%2F%2F1245b369fe71a36fc654c4af640234f5b401abf5a71cba630c02c7bfb227225a" alt="Image" width="28%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1d59c0a0-295f-46ce-9944-487b8c56a6b1/markdown_3/imgs/img_in_image_box_637_1116_982_1264.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A11Z%2F-1%2F%2Fcd8b190ccf6d645e1d0e4297d6bee95ebdd2c5d9ab1f03f0ead3d00abeeb03e1" alt="Image" width="28%" /></div>

图里底部那两个连着的蓝块，不是「同一个 stage 跑了两次」，而是 **同一张卡上连续跑了两个不同的 stage：\(l_3\) 和 \(l_4\)**。

**红线：** 标的是各 stage 的 **lifespan**——从该 stage 的蓝块 `F` 开始，到对应绿块 `B` 结束，激活必须占着内存的那段时间。线越长，这份激活活得越久；一张卡上多段红线（多个 stage）叠在一起，就决定该卡峰值。左图 Parallel 顶行红线明显更长（\(l_1+l_4\) 偏长），右图 V-Shape 各行红线更均匀（如顶行 \(l_1+l_6\) 一长一短）。

### 文字在说什么

正文这段在讲两件事：

1. **内存不均**：靠前的 stage lifespan 更长 → 首卡峰值最高。  
2. **解法**：每张卡放多个 stage 时，应把 **长 lifespan 和短 lifespan 绑在一起**；总和固定时，越均衡整体越省。

Figure 2 用 \(d=3\)、共 **\(2d=6\)** 个 stage（\(l_1\ldots l_6\)）对比两种「每卡 2 个 stage」的放法。

### 两种放置

**左图 Parallel（interleaved 常用）：**

```text
device0: l1, l4
device1: l2, l5
device2: l3, l6
```

前半 \(l_1\to l_2\to l_3\) 从上往下；后半 \(l_4\to l_5\to l_6\) 又从上往下。  
首卡峰值 \(\propto l_1+l_4\)（两个都偏「长寿命」）→ 瓶颈。

**右图 V-Shape：**

```text
device0: l1, l6
device1: l2, l5
device2: l3, l4    ← 底部这一行
```

后半段 **反序** 放回：数据流先往下走到最底，再往上折回，像 **V**。  
首卡峰值 \(\propto l_1+l_6\)（最长 + 最短）→ 更均衡。

### 为什么底部有两个连续蓝块？

模型层顺序仍是：

```text
l1 → l2 → l3 → l4 → l5 → l6
```

在 V 形放置下，物理路径是：

```text
device0: F(l1)
   ↓
device1: F(l2)
   ↓
device2: F(l3) → F(l4)   ← 同卡、背靠背，所以两个蓝块连在一起
   ↑
device1: F(l5)
   ↑
device0: F(l6)
```

- 第一个蓝块 = \(l_3\) 的 Forward  
- 第二个蓝块 = \(l_4\) 的 Forward  

\(l_3\) 和 \(l_4\) 恰好都在 **最底那张卡** 上，中间 **不用跨卡通信**，可以紧挨着算，所以看起来「\(l_3\) 那一行有连续两个蓝块」。虚线箭头在这里是折返点：先下来到 \(l_3\)，同卡做完 \(l_4\)，再往上送给 \(l_5\)。

绿块同理：反传时 \(B(l_4)\)、\(B(l_3)\) 也会落在这张卡上（图里底部两段绿）。

### 和红线（lifespan）的关系

红线标的是各 stage 激活存活时长。V 形下：

| 卡 | 绑的 stage | 直觉 |
|---|---|---|
| 上 | \(l_1\)（很长）+ \(l_6\)（很短） | 一长一短 |
| 中 | \(l_2\) + \(l_5\) | 中等+中等 |
| 下 | \(l_3\) + \(l_4\) | 两个都偏中间、且相邻 |

所以正文说：Parallel 瓶颈 \(\propto l_1+l_4\)，V-Shape 是 \(l_1+l_6\)——不是改了层序，只是 **改了「哪两层共卡」**。

**一句话：** 底部连续两蓝 = 最底卡同时负责相邻的 \(l_3\) 和 \(l_4\)，前向在折返点背靠背执行；这正是 V 形「后半反序放置」的直接结果。


## figure 3


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_image_box_220_146_1003_299.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2F17a35c51e0af938bd6381fb50df9c4c2c395c05de64fa59e8e3ea9417dc39656" alt="Image" width="63%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_chart_box_217_149_526_293.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2Ff3e77663ac1578b8891b6a908be4a2deaf96e01f0fc002d8574ccce4cdd43ed0" alt="Image" width="25%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_chart_box_652_145_819_294.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2Fef57dd35deb870bfabff4a748bf1e6ceb235df5e86e1df0f0dc0a191b4220aa7" alt="Image" width="13%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_chart_box_839_146_1004_292.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2Ff2fdd8066fb1cf01a96d775ef935829103be6bb6d4ca1570504e30b382a21a3c" alt="Image" width="13%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) 1F1B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">(b) V-Half</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_chart_box_217_334_444_475.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2Fdda96b68d1d080bd096ec7577c3c5d389df7ffc191d6233c0790fedff6b07649" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) V-Min</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e6e848f-5b08-4f69-b3d8-4350f866c087/markdown_0/imgs/img_in_chart_box_482_332_1006_481.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-22T11%3A25%3A10Z%2F-1%2F%2F0561daef13d503fdf13e55abcf31a7a653e77f5760265bd73c542079aa6cfc87" alt="Image" width="42%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(d) V-ZB</div> </div>






*We assume the model is uniformly partitioned ...* 这段话其实只做了三件事：**定符号 → 规定如何设定 offset → 推出峰值如何控制**。对着 Figure 3（\(d=4\)）看会清楚很多。

### 0. \(\delta\) 是干什么的？

\(\delta\)（delta）在本文里就是 **offset**：两个 pass **起始时间格之差**。

\[
\delta(u,v)=t(v)-t(u)
\]

例如：卡 0 上白 `F` 在 \(t=0\) 开始，卡 1 上白 `F` 在 \(t=2\) 开始，则 \(\delta_F^0=2\)。

**offset vs lifespan（别混）：**

| | **Offset \(\delta\)** | **Lifespan \(l\)** |
| --- | --- | --- |
| 是什么 | 两个指定 pass 之间的**局部间隔** | **一个** stage 上，某 microbatch 从 `F` 开始到 `B`/`W` 结束的**整段存活时间** |
| 量的对象 | 边：\(u\to v\)（如相邻白 `F`） | 段：该 stage 这份激活占内存多久 |
| 谁决定谁 | 设计旋钮（你设 \(\delta^0,\delta^1\)） | 由整条依赖链上的许多 offset **累加**出来（再加同卡缝隙等） |
| 进哪个公式 | 间接：先拉长/压短 \(l\) | 直接：\(\mathrm{peak}\le\lceil l/T\rceil m\) |

直觉：offset 是「相邻两格隔多远」；lifespan 是「从开工到收工这一长条有多长」。\(\delta\) 变大通常会让 \(l\) 变长，但 **\(l\neq\delta\)**：一个 lifespan 往往跨过好几段 offset（下行、折返、上行、等到 `B`）。

它干什么用：

- **直接调节 building block 的疏密**：\(\delta\) 大 → 相邻 `F`/`B` 隔得远 → lifespan 长 → 峰值激活内存高；反过来则省内存。
- **和 pipeline bubble 有关（同一旋钮的另一头）**：
  + \(\delta\) 拉大 → building block 更疏，Repeat/Squeeze 后更容易用 `W` 等把空档填满 → 气泡变少（V-ZB：\(\delta^0{=}4,\delta^1{=}2\)，气泡 \(\approx 0\)）；
  + \(\delta\) 压到最小 → 内存最低，但稳态更紧、气泡更多（V-Min \(\approx 4d\)，V-Half \(\approx 3d\)，相对 1F1B 的 \(\approx 6d\)）。
  + 所以 \(\delta\) **不是**「气泡的定义」，而是通过改疏密在 **省内存 ↔ 少气泡** 之间做权衡。
- **Figure 3 / Table 1 的旋钮**：V-Min / V-Half / V-ZB 的差别，本质上就是选了不同的 \(\delta^0,\delta^1\)。
- **不是通信延迟、也不是学习率那种 \(\delta\)**；这里纯是调度时间表上的「隔几格」。

下文四个带上下标的 \(\delta\)，都是 **跨卡、相邻 pass 的起始间隔**（不含同卡折返那一格）。上标 \(0/1\) = 前半 / 后半 stage；下标 \(F/B\) = 前向 / 激活反传。

| 符号 | 作用在谁上 | 沿哪条路径 | 含义（\(d=4\) 直觉） |
| --- | --- | --- | --- |
| \(\delta_F^0\) | 前半（白字）相邻两个 `F` | 卡 \(0\to1\to2\to3\) 下行 | 白 `F` 往下走时，隔几格才到下一张卡 |
| \(\delta_F^1\) | 后半（黑字）相邻两个 `F` | 卡 \(3\to2\to1\to0\) 上行 | 黑 `F` 往上折回时，隔几格到上一张卡 |
| \(\delta_B^0\) | 前半相邻两个 `B` | 沿前半 stage 的 B 依赖方向 | 白字侧 `B` 跨卡间隔 |
| \(\delta_B^1\) | 后半相邻两个 `B` | 沿后半 stage 的 B 依赖方向 | 黑字侧 `B` 跨卡间隔 |

为让各卡峰值均衡，文中再强制对称，收成两个总参数：

| 总旋钮 | 等于 | 作用 |
| --- | --- | --- |
| \(\delta^0\) | \(\delta_F^0=\delta_B^1\) | 管「前半 F / 后半 B」这一侧的疏密 |
| \(\delta^1\) | \(\delta_F^1=\delta_B^0\) | 管「后半 F / 前半 B」这一侧的疏密 |

Figure 3 里主要用眼睛看 \(\delta_F^0\)（白 `F` 下行有多疏）；\(\delta^0,\delta^1\) 选定后，整张 building block 的疏密和峰值就定了。

---

### 1. 设定（对应整张 Figure 3）

- \(d=4\) 张卡 → 切成 **\(2d=8\)** 个等大 stage（白字前半 / 黑字后半）
- 每 stage、每 microbatch 激活 = \(m\)
- 整模对一个 microbatch 的总激活：

\[
M = 2dm = 8m
\]

图里每一行是一张卡；蓝 `F`、绿 `B`/`W`；**白字=前半 stage，黑字=后半 stage**。这画的是 **单个 microbatch 的 building block**（还没 Repeat）。

---

### 2. 「uniform offsets within each half」是什么

数据流仍是 V：

```text
白 F：卡0 → 1 → 2 → 3     （前半 d 个 stage）
黑 F：卡3 → 2 → 1 → 0     （后半 d 个 stage，反序）
```

**跨卡**相邻两个白 `F` 之间，作者强制用**同一个**间隔 \(\delta_F^0\)；黑 `F` 一侧用 \(\delta_F^1\)；`B` 两侧同理 \(\delta_B^0,\delta_B^1\)。

对着图看「白 `F` 往下走时有多疏」：

| 子图 | \(\delta_F^0\) | 你怎么从图上认 |
| --- | --- | --- |
| (c) V-Min | **1** | 白 `F` 紧挨着往下，几乎没空 |
| (b) V-Half | **2** | 白 `F` 之间隔约 1 格空 |
| (d) V-ZB | **4** | 白 `F` 拉得很开（括号 \(4d-3\) 那段很疏） |

这就是文中举例：3b→2，3c→1，3d→4。

---

### 3. 为什么还要 \(\delta_F^0=\delta_B^1=\delta^0\) 等

各卡峰值要**均衡**，不能只调节 F。作者再加对称：

\[
\delta_F^0 = \delta_B^1 = \delta^0,\qquad
\delta_F^1 = \delta_B^0 = \delta^1
\]

只剩两个旋钮 \(\delta^0,\delta^1\)：

| 调度 | \(\delta^0\) | \(\delta^1\) | 图上感觉 |
| --- | --- | --- | --- |
| V-Min | 1 | 1 | 整体最紧 |
| V-Half | 2 | 1 | 一半疏一半紧 |
| V-ZB | 4 | 2 | 最疏，留给填 `W`、冲零气泡 |

(d) 明文：\(\delta^0=4,\delta^1=2\)——左边白 `F` 很疏（\(4d-3\)），折返后黑 `F` 更密（\(2d-1\)）。

---

### 4. 「只控跨卡；同卡用暴力搜」

他们**不管**（用手搜/固定）这些：

- 最底卡上两个连着的 `F`（白 `F`→黑 `F`，折返点）
- 同一卡上的 `F` 与 `B`
- 两个 `B` 背靠背  

原则：同卡间隔要 **&lt; \(T\)**（重复周期），避免 Repeat 时撞车。  
`W`：F/B 排完后往空格里**贪心塞**，所以图里 `W` 常填在缝里，不必当独立旋钮搜。

---

### 5. 最后那行峰值公式

\[
\mathrm{peak}
\approx \frac{\delta^0+\delta^1}{6}M
\]

来自 Equation 1（lifespan ∝ offset，再 \(\lceil l/T\rceil m\) 求和）。忽略小常数后：

- 增大 \(\delta^0+\delta^1\) → lifespan 长 → **内存高**（V-ZB：\((4+2)/6=M\)）
- 减小 → **内存低**（V-Min：\((1+1)/6=M/3\)；V-Half：\((2+1)/6=M/2\)）

**分母为什么是 6？**

高效调度里，重复周期 \(T\) = 每张卡在一个 building block 里的计算格数。V-Shape 下：

\[
T = \underbrace{2}_{\text{每卡 2 个 stage}} \times \underbrace{(F+B+W)}_{=3} = 6
\]

对一张卡上两个 stage，峰值约为

\[
\mathrm{peak}
\approx \frac{l^{0}+l^{1}}{T}\,m
= \frac{l^{0}+l^{1}}{6}\,m
\]

在均匀 \(\delta^0,\delta^1\) 下，两段 lifespan 之和渐近为 \(l^{0}+l^{1}\approx 2d(\delta^0+\delta^1)\)（跨 \(d\) 张卡、两边 offset 各贡献一段），于是

\[
\mathrm{peak}
\approx \frac{2d(\delta^0+\delta^1)}{6}\,m
= \frac{\delta^0+\delta^1}{6}\cdot(2dm)
= \frac{\delta^0+\delta^1}{6}M
\]

所以 **6 不是魔法数，就是 \(T\)**；分子里的 \(2d(\delta^0+\delta^1)\) 才是 lifespan 随设备数和 offset 的增长。若只拆 B、不拆 W，或每卡 stage 数不是 2，分母会变成别的数。

这就是 Table 1 和 Figure 3(b)(c)(d) 一一对应的来源：  
**图越「疏」，\(\delta\) 越大，峰值越高，但更有空间排成近零气泡。**

---

### 串起来读这段话

```text
均匀切分 → M=2dm
    ↓
跨卡：每半段 F/B 用统一 δ
    ↓
再对称成只剩 δ⁰、δ¹（保各卡均衡）
    ↓
同卡缝隙暴力定；W 贪心填   ← Figure 3 里折返双 F、缝里的 W
    ↓
peak ≈ (δ⁰+δ¹)/6 M        ← 用 δ 直接控内存
```

**一句话：** Figure 3 是在画「单个 microbatch 在 V 形放置下，用 \(\delta^0/\delta^1\) 把白/黑 `F`（和对称的 `B`）拉疏或压紧」；这段文字就是给这套设定方法下定义，并说明设定后峰值如何变化。

## figure 4

三种新调度都是 **同一套 V 形放置**，只改 \(\delta^0,\delta^1\)；Figure 3 是单个 microbatch 的 building block，Figure 4 是 Repeat + Squeeze 后、**4 卡 × 8 microbatch** 的完整时间表。

### 共同前提

- 切成 \(2d\) 个 stage，后半反序（V 形）
- 拆成 `F / B / W`
- 蓝格 = Forward，绿格 = Backward（图里 B/W 常画成绿）；数字 = microbatch 编号
- 同一卡上同一编号出现两次蓝/绿：对应该卡上的 **两个 virtual stage**（前半 + 后半）

和 1F1B（Figure 4a）比：1F1B 每卡一段、`F`/`B` 大块交错；三种 V 调度中间稳态都是 **细粒度交错**，形状跟着各自 building block 走（图注：*stable phases adhere to the pattern of their building blocks*）。

---

### 对照表（Table 1 + §3.2）

| 调度 | \(\delta^0,\delta^1\) | 峰值内存 | Bubbles（相对 1F1B） | 定位 |
| --- | --- | --- | --- | --- |
| **V-Min** | 1, 1 | \(\approx M/3\)；精确 \(\lceil(d+2)/3\rceil M/d\) | \(\approx 4d\)（约 1F1B 的 2/3） | 最省内存 |
| **V-Half** | 2, 1 | \(\approx M/2\)；精确 \(\lceil(d+1)/2\rceil M/d\) | \(\approx 3d\)（约 1F1B 的 1/2） | 中间档 |
| **V-ZB** | 4, 2 | \(\approx M\)（同 1F1B） | \(\approx 0\) | 极致吞吐 |
| 1F1B | — | \(M\) | \(\approx 6d\) | 基线 |

逻辑：\(\delta\) 越小 → lifespan 越短 → 内存越低，但稳态更“紧”、更容易剩气泡；\(\delta\) 拉大 → 内存回到 1F1B 量级，却能把空档填满（近零气泡）。

---

### 怎么读 Figure 4

#### (b) V-Min —— 最早开始反传

- Building block 最紧（Figure 3c）
- **首卡 warm-up 很短**：顶行大约先丢几个 `F`（图上约 1,2,3），很快进入蓝绿交错
- 激活活得短 → **内存最低**
- 中间仍有可见白格；若真实 \(T_F/T_B/T_W\) 差大，还会出现 **repeating bubble**（§3.3），气泡随 microbatch 数涨

#### (c) V-Half —— 折中

- \(\delta^0=2,\delta^1=1\)（Figure 3b）
- **warm-up 比 V-Min 长**：顶行大约先堆到 1…5 再进稳态
- 内存约一半 1F1B，气泡约一半 1F1B
- 依赖更松，对 F/B/W 耗时不均更稳，工程上常当默认档

#### (d) V-ZB —— 几乎铺满

- \(\delta\) 最大（Figure 3d：4 和 2）
- **大量 `F` 提前铺开**：顶行 warm-up 很长（图上能看到一长串蓝格），用空间换时间
- 稳态几乎看不见白格 → **近零气泡、吞吐最高**
- 峰值内存回到约 \(M\)，和 1F1B 同量级；内存紧时可能反而不如 V-Half（可拿省下的内存加大 microbatch）

---

### 和正文一句话对齐

> 调 \(\delta^0,\delta^1\) → 得到三种 building block（Fig.3）→ 框架展开成完整 schedule（Fig.4）。

Figure 4 从 (b)→(c)→(d)：warm-up 的蓝格越堆越多、稳态越满、内存档位从 \(M/3\) 升到 \(M\)。  
选用：**极省内存 V-Min → 默认 V-Half → 内存宽裕冲吞吐 V-ZB**。

# 单词

**prominent**（突出的、显著的；文中 ≈ 典型的、有代表性的）

A prominent example is the 1F1B schedule (Figure 1a).  
→ 一个典型例子是 1F1B 调度。

**innate**（固有的、天生的）

The imbalanced memory comes from the innate heterogeneity of the lifespans across stages.  
→ 内存不均衡来自各 stage lifespan **固有的**长短差异（结构使然，非实现偶然）。

**brute force**（暴力枚举 / 穷举搜索）

For those adjacent passes within the same device (e.g., F and B of the last stage, two F and two B in the last device), we use brute force to find optimal solutions, ensuring their offsets are small (less than the repeating interval).  
→ 同卡相邻 pass 的 offset **穷举**可能取值，找可行/较优解，并保证小于重复周期 \(T\)。

**asymptotic**（渐近的；指 \(d\to\infty\) 时的主导行为）

According to Equation 1, we can analyze the asymptotic peak memory with respect to d,  
→ 分析峰值内存随 \(d\) 的**渐近**规律（忽略小常数后的主导项，如 \(\approx M/3\)）。

**tessellate**（镶嵌、像瓷砖一样无缝铺满）

Although V-Half may encounter the same issue (when the times of F, B and W differ significantly), it generates patterns that tessellate well in most empirical cases due to its loose dependencies.  
→ V-Half 的稳态图案在多数实际情况下能**严丝合缝地拼接**，不易留下周期性空洞（相对 V-Min 的 repeating bubble）。