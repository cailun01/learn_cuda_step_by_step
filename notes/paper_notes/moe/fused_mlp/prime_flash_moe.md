# Prime Flash MoE: Faster MoE Kernels optimized for Blackwell

> 来源：[Prime Flash MoE - Faster MoE Kernels optimized for Blackwell](../../../../markdowns/blog/Prime%20Flash%20MoE%20-%20Faster%20MoE%20Kernels%20optimized%20for%20Blackwell.md)  
> 原文：[primeintellect.ai/blog/prime-flash-moe](https://www.primeintellect.ai/blog/prime-flash-moe)  
> 作者：Mario Sieg（Prime Intellect, Aug 2026）

## 概述

面向 **MoE 推理前向**、Blackwell（B200）的一组 CUDA kernel。尽量不物化中间量；fused 配置下连 activation 也不落 HBM。相对 PyTorch grouped GEMM 最高约 **2.4×**，4k–128k token 大约 **2.3×**。已接到 prime-rl 的 MoE 前向。

两条精度路径（bf16 / MXFP8）共用结构，差在怎么喂 tensor core。每条路径再用 `split` 选管线：

- **fused**：up + SwiGLU + down **一次 launch**，`act` 不进 L2 / HBM
- **split**（默认）：gather + up/SwiGLU + down 三个 kernel，`act` 写一次

融合不是永远更好：少写约 2 KB 的 `act`，换 $C$ 次部分输出归约（默认 shape 约 32 KB / routed pair）。累加器还在 cache 里 → fused；token 变多、局部性变差 → split。

## 它在算什么

Router 已选出 top-k 和归一化权重。记 $E$ 为 expert 数，$D$ 为 hidden，$H$ 为中间维。

$$
W_1 \in \mathbb{R}^{E \times 2H \times D},\quad
W_2 \in \mathbb{R}^{E \times D \times H}
$$

$W_1$ 的输出维把 gate / up 拼在一起。每个 routed $(t, e)$：

$$
z_{t,e} = x_t W_{1,e}^{\mathsf{T}} \in \mathbb{R}^{2H},\quad
(g_{t,e},\, u_{t,e}) = \mathrm{split}(z_{t,e})
$$

$$
a_{t,e} = \mathrm{SiLU}(g_{t,e}) \odot u_{t,e},\quad
y_{t,e} = a_{t,e} W_{2,e}^{\mathsf{T}}
$$

$$
y_t = \sum_{e \in \mathrm{TopK}(t)} s_{t,e}\, y_{t,e}
$$

朴素实现是两次 GEMM + 一次 SwiGLU，`act` 写进 HBM 立刻被 down 读回。基线已是 `grouped_mm`，不是 per-expert for-loop。

## 为什么不能直接融

要把 `act` 留在片上，**算出它的 CTA 必须自己用掉它**。两道硬约束：

1. **SwiGLU 要配对的两列离得很远。** `act[t,j]` 需要 `gate[t,j]` 和 `up[t,j]`。自然 `[gate, up]` 布局下它们隔了 $H$ 列，沿 N 切 tile 的 CTA 只能拿到一半。
2. **Down 要整行 $H$。** $y[t,:] = \sum_j a[t,j] W_2[j,:]$。只拿着 $j$ 的一个切片，写不出任何一个完整输出元素。

前一篇 Tile-Level 论文和 NVIDIA 训练融合主要在解问题 1；这篇把问题 2 也硬融进去了。

## 核心设计

### Trick 1：用 TMA 描述符做 gate / up 交错

要让 CTA $j$ 一次拿到 `gate[128j:128j+128]` 紧跟着 `up[128j:128j+128]`。交错后的行号对 $(r,\, b \bmod 2,\, \lfloor b/2 \rfloor,\, e)$ 是仿射的，可以直接编进 **TMA tensor map**，硬件做坐标 → 地址。

折叠：expert stride 正好是 parity stride 的两倍，收成一维 $2E$。box 从 $2e$ 出发、extent=2，一次就把该 expert 的 gate / up 两半捞齐。输出 tile 钉死 256 列，accumulator 里 0–127 是 gate、128–255 是配对的 up，SwiGLU 两次 `tcgen05.ld` 就够。

和另两篇的差别：交错发生在 **TMA 描述符** 上，消费标准 $[E, N, K]$ 存储，**不需要预处理 repack**。

### Trick 2：把 down 做成沿中间维的 split-K

每个 CTA 只拥有 128 列中间结果。改写：

$$
y_{t,:} = \sum_{c=0}^{C-1} \Bigl( \sum_{j \in \mathcal{J}_c} a_{t,j} W_{2,j,:} \Bigr)
$$

每个 CTA 算自己那一片对输出的贡献，往 `out` 上原子加。Down 变成 **K-split = 中间维切片** 的 GEMM，`out` 当全局累加器，kernel 前要先清零。

这就是「能不能把 down 也融进来」的代价。默认 shape（文中 $K{=}2048$、$H{=}1024$，$K$ 即 hidden $D$）下 $C = H/128 = 8$，每个 routed pair 要往 `out` 加 8 条 $K$ 宽的 bf16 行 ≈ **32 KB**；省下的 `act` 只有 2 KB（bf16）或 1 KB（mxfp8）。

### fused vs split

| | fused（`split=False`） | split（默认，`split=True`） |
|--|------------------------|------------------------------|
| Launch | 1 | gather + up/SwiGLU + down |
| `act` | 不落 HBM | 写一次 |
| Down | split-K，$C=H/128$ | $C=1$，普通 GEMM |
| 还保留 | Trick 1 | Trick 1 |
| 何时赢 | 小 token、累加器还在 L2 | token 多、归约挤出 L2 |

`split=True` 是默认，因为归约随 token 涨，多写一次 `act` 不涨。

Split 路径还用 **PDL** 让 down 的序言和 up 收尾重叠；`out` 清零走旁路 stream，盖住 gather + 整个 up。Activation 的 store / reload 用两张 tensor map 做 layout 变换（写出时 de-interleave，读入时再 swizzle），两侧都不手写转置。

## 数据尽量不挪

Fused 路径上 `act` 的一生：

**fp32 tmem → 寄存器 → 已是 MMA layout 的 bf16 smem → tensor core**

不进 L2。SwiGLU epilogue 按 core-matrix 布局写成 smem，down GEMM 原样吃。

归约尽量交给存储子系统，一条指令同时做三件事：

1. top-k expert 累加
2. split-K 部分和
3. 从 sorted 序 scatter 回 token 序

`cp.reduce.async.bulk.add.bf16`（有 smem staging）或 `red.global.add.v4.bf16x2`（寄存器直减）。Benchmark 默认 bf16 `stages=2`，多数走寄存器路径。

管线要点：up / down 共用同一套 smem ring，producer 在消费者还在收尾 $W_1$ MMA 时就开始预取 $W_2$；token tile 用完后那块 smem 原地变成 activation tile。Token 用 Blackwell 的 `TMA gather4`（fused bf16）；MXFP8 token 仍手写 `cp.async`（scale 反正要 `cp.async`）。

## MXFP8

同一套结构，换 `tcgen05.mma` 的 block-scaled 描述符。Scale 经 smem → UTCCP 进 tmem，和 accumulator 挤在 512 列里，所以 `bpc=1`。Gate / up 交错只 permute MN，MX 量化沿 K，两者交换，scale 用下标算术对齐，不用搬数据。

SwiGLU epilogue **当场**算 amax、出 e8m0、写成 e4m3，GEMM-2 直接吃片上量化结果。这和 NVIDIA 训练文里「quantize 融进 epilogue」同类，但这边是为了立刻喂 down，不是为了反传存盘。

## 实验结果

B200；基线是 `grouped_mm` / `scaled_grouped_mm`（以及 per-expert loop）。Routing / sort / gather / scatter 在计时外；两边都用 CUDA Graph replay。形状：$E{=}32$，top-k${=}4$，$K{=}2048$，$N{=}2048$，$H{=}1024$。

- bf16 / MXFP8 都相对 grouped GEMM 有稳定加速；文中给的总括是最高 **2.4×**、4k–128k 约 **2.3×**。
- MXFP8 另画了一张「中间不 requantize、SwiGLU 输出直接进 bf16 grouped_mm」的基线，用来量 **HBM 上 requantize 这一趟的价钱**——fused kernel 把这趟收在片上。
- `split` 随 token 数切换；扫全区间时默认 split 更稳。

## 和相近工作的对照

| | 本文 | Tile-Level Activation Overlap | NVIDIA Fusion Kernels |
|--|------|-------------------------------|------------------------|
| 场景 | MoE **推理**，只前向 | 稠密 **推理**，只前向 | 稠密 / MoE **训练** |
| 实现 | 手写 Blackwell（B200） | CUTLASS 3.x / SM90（H100） | CuTe DSL → cuDNN / TE / Megatron |
| Gate+Up 共 tile | TMA map 运行时 gather，不改存储 | K2：预处理交错 $W_1,W_2$ | 一次性 weight 列重排 |
| 还融什么 | 尝试把 **down** 也融进同一 kernel | 不管 down | quantize / dActivation；sync-free GroupGEMM |
| 关键判断 | 少写 `act` vs split-K 归约谁更便宜 | 小模型 / 小 batch 消中间量最赚 | CPU sync 拿掉才能上 CUDA Graph |

文中点名的前作：Alpha-MoE、vLLM fused MoE modular kernel、Cursor 的 MXFP8 kernel——同一条「推理 MoE megakernel」谱系。
