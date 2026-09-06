# Tile-Level Activation Overlap for Efficient LLM Inference

> 来源：[Tile-Level Activation Overlap for Efficient LLM Inference](../../../../markdowns/papers/Tile-Level%20Activation%20Overlap%20for%20Efficient%20LLM%20Inference.pdf_by_PaddleOCR-VL-1.6.md)  
> 作者：Abhinav Jangda, Tyler Sorensen, Jianlan YE, Chaoyin Li, Sebastian Burckhardt, Atul Gupta（Microsoft / Microsoft Research）

## 概述

面向 **稠密 LLM 推理、只做前向**，在 H100（SM90）上用 CUTLASS 3.x 把 SwiGLU 融进 GeMM 的 **tile 级**，消掉 Gate / Up 中间量的 HBM 物化。

两个互补 kernel：

1. **Kernel-1（Sync / Pingpong）**：同一 CTA 顺序算 Gate → Up，利用 Pingpong consumer 空窗在寄存器里算 Swish，并和 Up tile 的 TMA load 重叠。Grid 是 $[M, N]$，适合大 batch。
2. **Kernel-2（Interleave / EVT）**：把 $W_1, W_2$ 预交错成 $W_{\mathrm{fused}} \in \mathbb{R}^{K \times 2N}$，一次 GeMM 出 $[M, 2N]$；自定义 EVT 节点 `PairMulStore` 在 store 阶段做 $\mathrm{SiLU}(\mathrm{gate}) \odot \mathrm{up}$。小 batch occupancy 更好。

Qwen-2.5（0.5B–72B）× 5 个 batch，相对 PyTorch eager 最高 **2.47×**，BF16 利用率到 **79.5%**。`torch.compile` 做不到这种跨两个不同 weight 的融合，还慢 3–7×。数值上也更好：相对 FP32 参考 0 mismatch，cuBLAS 有 4.5–11% 元素相对误差 $>1\%$。

## 它解决什么问题

现代 LLM 的 MLP 几乎都是 SwiGLU：

$$
\mathrm{Gate} = A W_1,\quad
\mathrm{Up} = A W_2,\quad
Y = \mathrm{SiLU}(\mathrm{Gate}) \odot \mathrm{Up}
$$

其中 $A \in \mathbb{R}^{M \times K}$，$W_1, W_2 \in \mathbb{R}^{K \times N}$。未融合时 Gate / Up 各写一次、再各读一次 HBM，中间量相关的 4 次传输是 $4 \times M \times N \times 2$ bytes（BF16）。H100 上这段激活 + 物化占 MLP 时间 **9–37%**，小模型更重（Qwen-2.5 0.5B 超过 30%）。

和 FlashAttention 同类思路（IO-aware，中间量不落 HBM），但难点不同：attention 是一条计算流，这里要协调 **两套独立 weight 的 GeMM**，再做 gated 激活。图级融合过不去：`torch.compile`（max-autotune + 各种 fusion hint）无法把两个不同 $W$ 的 GeMM 收进一个 kernel，性能只有 eager 的 34–94%。

算术强度：融合消掉 $4MN$ 个中间元素后，AI 提高 6–247%（小模型、大 $M$ 涨得最多），部分配置从 memory-bound 跨过 ridge 变成 compute-bound。

## 核心设计

融合的前提仍是：**同一 CTA 同时（或先后在寄存器里）拿到配对的 Gate 和 Up**，否则就要跨 CTA 或回 HBM。两个 kernel 用不同办法满足这一点。

### Kernel-1：Pingpong 空窗里算 Swish

CUTLASS SM90 的 Pingpong 把 warp 分成 producer / consumer：producer 用 TMA 填 smem，consumer 做 MMA，两套 buffer 交替。Consumer 算完当前 tile、等下一轮 TMA 时有一小段空窗。

每个 $[M, N]$ threadblock 顺序做：

1. MMA：$A_{\mathrm{tile}} \times W_{1,\mathrm{tile}}$，累加出 Gate tile（留在寄存器）
2. 在 Gate / Up 两阶段之间的同步空隙里，寄存器内算 $\mathrm{SiLU}(\mathrm{Gate}_{\mathrm{tile}})$
3. MMA：$A_{\mathrm{tile}} \times W_{2,\mathrm{tile}}$
4. Epilogue：$\mathrm{SiLU}(\mathrm{Gate}) \odot \mathrm{Up}$，一次 fused store 写出 $Y$

Swish 是寄存器上的逐元素运算，耗时藏在 Up weight 的 TMA load 后面，不拉长关键路径。大 batch（$M \ge 2048$）时 $[M, N]$ grid 已经能喂满 SM，这条路径更合适。

实现上是改 CollectiveMainloop 的 consumer loop，用 `cute::cp_async_fence` 保证 Gate 累加完成再 Swish，Swish 完成再让 Up MMA 覆盖 smem。

### Kernel-2：weight 交错 + PairMulStore EVT

把 $W_1, W_2$ **一次性预处理** 成交错的 $W_{\mathrm{fused}} \in \mathbb{R}^{K \times 2N}$（偶数列 Gate、奇数列 Up），然后做标准 $[M, 2N, K]$ GeMM。自定义 EVT 节点：

$$
\texttt{PairMulStore}(D[m,2n],\, D[m,2n+1]) = \mathrm{SiLU}(D[m,2n]) \odot D[m,2n+1]
$$

Gate / Up 天然在同一 CTA 的 accumulator 里，融合是纯局部的，不需要跨 block 通信。约束的是 layout，不是权重从哪来：init 或 load 时交错一次即可。

另外两个好处：

- Grid 变成 $[M, 2N]$，小 batch 的 threadblock 数翻倍，occupancy 更好。例如 0.5B、$M=256$、tile 128：Kernel-1 约 76 个 block，Kernel-2 约 152 个；H100 有 132 SM，前者不到 1 wave，后者能维持 $>1$ wave。
- 当前 tile 的 SwiGLU 算术可以和上一 tile 的 TMA store 重叠。有的配置 fusion efficiency $>100\%$，多出来的就是这段 compute–store overlap。

### 怎么选

| | Kernel-1 | Kernel-2（默认） |
|--|----------|------------------|
| Grid | $[M, N]$ | $[M, 2N]$ |
| 思路 | 同一 CTA 顺序 Gate → Swish → Up | 交错 weight，一次 GeMM + EVT |
| 更合适 | 大模型 + 大 batch（SM 已饱和） | $M \le 2048$ 或 $N \le 14000$ |
| 20 组里谁赢 | 7/20 | 13/20 |

交叉点随模型变大而左移：0.5B 没有交叉（K2 全赢）；1.5B 大约 $M \approx 2500$；72B 大约 $M \approx 425$。交叉附近差距 $<1\%$，选错也不致命。

## 实验结果

设定：单卡 H100 80GB，CUDA 13.0，CUTLASS 3.x / SM90，PyTorch 2.11，全程 BF16。形状取 Qwen-2.5 的 $(K, N)$，随机权重，不下载模型。$M \in \{256, 512, 1024, 2048, 4096\}$（对应 $S=256$、$B=1\ldots16$）。基线是 PyTorch eager（两次 `torch.mm` + 独立 SwiGLU）和 `torch.compile(max-autotune)`。测的是 **单 GPU、无 TP 的 MLP kernel**，不是端到端 serving。

相对 eager 的速度（摘要点）：

| 模型 | 峰值（谁） | 趋势 |
|------|------------|------|
| 0.5B | **2.47×**（K2, $M=256$） | 全程 K2 更好，约 2.1–2.5× |
| 1.5B | 1.77×（K2, $M=256$） | 随 $M$ 降到约 1.35× |
| 14B | 1.32×（K1, $M=256$） | 大约 1.1–1.3× |
| 72B | 1.25×（K2, $M=256$） | $M=4096$ 时 **0.99×**，几乎持平 |

19/20 组 $\ge 1.0\times$，唯一例外是 72B、$M=4096$。收益随模型变大单调下降：中间量 $M \times N$ 相对 weight $K \times N$ 越来越小，SwiGLU 占比从 ~37% 掉到 ~9%；超大 GEMM 上 fused MMA 也不如 cuBLAS 的多层 tiling / split-K，1–3% 的计算开销就能吃掉那点访存节省。

Roofline：基线 7/20 组 memory-bound，融合后只剩 4/20；0.5B、$M=4096$ 利用率从 36.9% 拉到 **79.5%**。小模型上融合效率接近或超过 100%（访存节省就能解释加速，K2 还有额外 overlap）；14B / 72B 降到 69–77%。

`torch.compile` 相对 eager 是 **0.34–0.94×**（越慢越在小 batch），加 fusion hint 也只在 $\pm 4\%$ 里晃。小 batch 上本文 kernel 比最好的 compile 变体快 **3–7×**。

## 数值与限制

- 累加顺序：cuBLAS 用激进 tile 分解 + tile 间 BF16 部分和；本文 tile 内严格 FP32，只在最后 store 转 BF16，SwiGLU 也在寄存器上用 FP32。相对 FP32 参考 0 mismatch（K2 甚至 bit-exact），cuBLAS 4.5–11% 元素相对误差 $>1\%$。这不表示 cuBLAS「算错」，只是归约顺序不同。
- **没有端到端** serving 数字（attention / LN / 通信可能改瓶颈）。
- 只做了 SM90（Pingpong、TMA）；没比 TensorRT-LLM 的专有 fused MLP。
- 72B、$M \ge 2048$ 收益 $\le 1.3\%$。
- 只评了 BF16；作者预期 FP8 / INT8 下激活相对更贵，融合收益会更大。

## 后续方向

接入 vLLM / SGLang 做端到端；扩到 FP8 / INT8；按 shape 自适应选 kernel；推广到 GeGLU / ReGLU；和 TP 通信重叠；移植 SM80 / 消费卡。

