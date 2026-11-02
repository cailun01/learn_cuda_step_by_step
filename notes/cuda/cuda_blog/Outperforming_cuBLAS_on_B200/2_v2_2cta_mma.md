# 2. v2：2-CTA MMA

> 原文：[2-CTA MMA](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#2-cta-mma)
>
> 已有笔记：[2-SM MMA](../tcgen05_for_dummies/7_2sm_mma.md) 讲了 cluster、Peer CTA、`mapa` 和 multicast commit 的指令形态。这一节补原文的算术强度计算，以及 v2 的百分比为什么几乎不动。

v2 把同一 cluster 里的两个 CTA 配成一对，用一条 `cta_group = 2` 的 MMA 产出 `256×256` 的输出。四档平均从 44.1% 到 45.2%。原文把这个结果说清楚了：cluster 级同步抵消了算术强度提高带来的收益；真正留下来的是每块 smem 变小，后面可以多放几个 stage。

## 2.1 一对 CTA 各拿什么

`__cluster_dims__(2, 1, 1)` 在编译期把 cluster 定成 2 个 CTA。维度启动之后不能改。`%cluster_ctaid.x` 给出这对 CTA 里的 rank，0 或 1。CTA0 是 leader，只有它发 MMA。

数据划分：

| 矩阵 | 划分方式 | 放在哪 |
|---|---|---|
| A | 沿 M。每个 CTA 一块 `BM` 行，两块拼成 `2·BM` | 各写各的 smem |
| B | 沿 N。每个 CTA 只搬 `BN / 2` 列 | 各写各的 smem，MMA 通过 distributed shared memory 看到另一半 |
| C | 沿 M，和 A 对齐。每个 CTA 的 TMEM 里是半块输出 | 各写各的 HBM |

文中用来算强度的形状是：1-CTA 时两条独立的 `128×256`，2-CTA 时一条 `256×256`，K 都取 16（一条 bf16 MMA 的 K）。对应到 kernel 里就是 `BM = 128`、`BN = 256`、`CTA_GROUP_SIZE = 2`。

1-CTA 若要得到同样的 `256×256`，上下两块 `128×256` 会各把整条 B 搬进自己的 smem。B 被搬了两遍。2-CTA 把这条 B 拆成两半，每半只进一个 CTA，MMA 跨 CTA 去读。A 的总字节数不变，B 的总字节数减半。

cluster 保证这两个 CTA 被调度到同一个 GPC 里相邻的 SM 上，distributed shared memory 才有定义。`__syncthreads()` 只覆盖一个 CTA。prologue 和 TMEM dealloc 要改用：

```ptx
barrier.cluster.arrive.release.aligned;
barrier.cluster.wait.acquire.aligned;
```

## 2.2 1.5 倍算术强度

算术强度是 FLOPs / 搬进来的字节。一次 FMA 算两 flop，所以一块 `M×N×K` 是 `2·M·N·K` flop。bf16 一个元素 2 字节。

两条独立的 `128×256`、`K=16`：

```text
FLOPs     = 2 × (2 × 128 × 256 × 16) = 2,097,152
A 字节    = 2 × (128 × 16 × 2)        = 8,192
B 字节    = 2 × (16 × 256 × 2)        = 16,384
合计字节  = 24,576
强度      = 2,097,152 / 24,576 ≈ 85.3
```

一条 2-CTA 的 `256×256`、`K=16`：

```text
FLOPs     = 2 × 256 × 256 × 16 = 2,097,152
A 字节    = 256 × 16 × 2       = 8,192
B 字节    = 16 × 256 × 2       = 8,192
合计字节  = 16,384
强度      = 2,097,152 / 16,384 = 128
```

`128 / 85.3 = 1.5`，也就是 `24,576 / 16,384 = 1.5`。flop 没变，少搬的那 8,192 字节全是重复的 B。B 原来占操作数字节的三分之二（16384/24576），B 的字节减半之后总字节正好变成原来的 2/3，强度变成 1.5 倍。

## 2.3 kernel 里对应的改动

两个 CTA 都把 TMA 完成报到 CTA0 的 `tma_mbar` 上。CTA1 用 `mapa` 把本地 smem 地址映射到 CTA0 的同一偏移。到达计数是 2。每个 CTA 的搬运量是：

```text
copy_size = (BM + BN / CTA_GROUP_SIZE) × BK × sizeof(bf16)
```

`BN / 2` 就是上面「B 只搬一半」。A 的行号是 `block_row * BM`，B 的行号（在 B 的 N 方向上的起点）是 `block_col * BN + cta_rank * (BN / 2)`。

只有 CTA0 等待 TMA，然后发 `tcgen05_mma_bf16<2>`。CTA1 不发 MMA。MMA 的 B 描述符只用 CTA0 本地那一半的地址，硬件按同样的偏移去 Peer CTA 取另一半。这一点 [2-SM MMA 笔记](../tcgen05_for_dummies/7_2sm_mma.md) 里写过，这里的清单一致。

`tcgen05_commit_multicast(..., 0b11)` 把完成信号送到两个 CTA 的 `mma_mbar`。`0b11` 表示 rank 0 和 rank 1 都参加。两边各自 `mbarrier_wait`，然后才能让下一轮 TMA 覆盖自己的 smem。epilogue 仍然是各写各的半块 C。

## 2.4 百分比几乎不动

| 边长 | v1 | v2 | cuBLAS |
|---:|---:|---:|---:|
| 2048 | 441.9 / 52.7% | 441.5 / 52.6% | 838.9 |
| 4096 | 603.9 / 39.7% | 620.3 / 40.8% | 1520.5 |
| 8192 | 651.6 / 42.0% | 659.9 / 42.5% | 1551.0 |
| 16384 | 596.6 / 41.9% | 639.8 / 44.9% | 1424.8 |

8192 上只多了 8 TFLOPS。强度提高 1.5 倍并没有变成 1.5 倍速度，因为 v2 的 K 循环仍然是「等 TMA → MMA → 等 MMA」。少搬的字节省的是带宽，这一版的时间主要耗在等待和 cluster barrier 上，带宽还不是关键路径。16384 是四档里涨得最多的一档（597 → 640），这个尺寸的重复读取本来就更贵。

留下来的结构收益可以用 smem 体积算。仍用 `BM=128`、`BN=256`、`BK=64`、bf16，这是 v1 代码里 64 宽 swizzle 和正文 `128×256` 对得上的一组数：

```text
1-CTA 一块 stage = (128 + 256) × 64 × 2 = 48 KB
2-CTA 一块 stage = (128 + 128) × 64 × 2 = 32 KB
```

227 KB 的 smem 里，1-CTA 大约放 4 个 stage（`227×1024 / 49152 ≈ 4.7`），2-CTA 大约放 7 个（`227×1024 / 32768 ≈ 7.1`）。v2 自己还没有用上这些多出来的 stage。[v3](3_v3_pipelining.md) 先用一个固定的 pipeline depth 把 TMA 和 MMA 重叠起来，[v4](4_v4_warp_specialization.md) 再把 stage 数加到 smem 装得下的上限。
