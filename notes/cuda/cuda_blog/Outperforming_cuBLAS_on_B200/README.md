# Outperforming cuBLAS on B200

> 原文：[Outperforming cuBLAS on B200](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md)（Paul Chan）
>
> 代码：[blackwell_gemm](https://github.com/Better-Call-Paul/blackwell_gemm)

这篇博客在 B200 上把一个 bf16 GEMM 从大约四成 cuBLAS 做到平均 99%，并在 `M=N=K=8192` 上超过 cuBLAS（1646.7 / 1551.0 TFLOPS，106.2%）。主线只有一件事：Tensor Core 的算力涨得比 HBM 带宽和通用执行单元快，所以 kernel 要少搬重复的字节，并且让 TMA 和 Tensor Core 尽量不要停。

初始 kernel 和 kernel 内 profiler 来自 [tcgen05 for dummies](../tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)。那一系列已经把 TMA、mbarrier、流水线、warp specialization、2-SM MMA、persistent kernel 拆开讲过。这份笔记沿 Paul Chan 的八个版本往下走，重点放在他多出来的三件事：多尺寸对照 cuBLAS 的读法、Hilbert 调度，以及 Cluster Launch Control。重叠的机制只保留和这条性能曲线有关的部分，并链回已有笔记。

基准环境：Modal 上的 B200，1000 W；CUDA 13.0.2，Ubuntu 24.04，Python 3.12，PyTorch 2.9.1+cu130；输出是 bf16。四个方阵边长 2048、4096、8192、16384。表里的「平均」是这四档百分比的算术平均，和原文结论里的 44% → 99% 一致。

## 版本总表

cuBLAS 在这四档上分别是 838.9、1520.5、1551.0、1424.8 TFLOPS。下面只列 kernel 自己的 TFLOPS，以及相对 cuBLAS 的百分比。

| 版本 | 做了什么 | 2048 | 4096 | 8192 | 16384 | 平均 |
|---|---|---:|---:|---:|---:|---:|
| v1 | TMA + `tcgen05.mma`，K 循环串行 | 441.9 / 52.7% | 603.9 / 39.7% | 651.6 / 42.0% | 596.6 / 41.9% | 44.1% |
| v2 | 2-CTA MMA | 441.5 / 52.6% | 620.3 / 40.8% | 659.9 / 42.5% | 639.8 / 44.9% | 45.2% |
| v3 | K 方向软件流水线 | 646.1 / 77.0% | 971.9 / 63.9% | 1070.6 / 69.0% | 911.5 / 64.0% | 68.5% |
| v4 | warp specialization，smem 尽量装满 | 762.6 / 90.9% | 1290.9 / 84.9% | 1242.7 / 80.1% | 1073.3 / 75.3% | 82.8% |
| v5 | persistent + Tensor Memory 双缓冲 | 762.6 / 90.9% | 1473.3 / 96.9% | 1353.9 / 87.3% | 1106.1 / 77.6% | 88.2% |
| v6 | epilogue 改走 TMA store | 762.6 / 90.9% | 1490.8 / 98.0% | 1362.7 / 87.9% | 1121.6 / 78.7% | 88.9% |
| v7 | Hilbert 顺序调度 | 762.6 / 90.9% | 1494.3 / 98.3% | 1408.9 / 90.8% | 1245.1 / 87.4% | 91.9% |
| v8 | Cluster Launch Control | 761.5 / 90.8% | 1527.4 / 100.4% | **1646.7 / 106.2%** | 1402.3 / 98.4% | 99.0% |

2048 从 v4 起就停在 762 TFLOPS 附近。后面的改动都作用在「一块 SM 要连续算很多块输出」的情形，这个尺寸的输出块数还不够填满 74 个 cluster。16384 一直在涨，真正拉开差距的是 v7 和 v8。8192 是原文用来说明已经超过 cuBLAS 的那个尺寸。

## 怎么读

八篇笔记和上面的八个版本一一对应。原文把 persistent 和 Tensor Memory 双缓冲分成两节写，测量表只有合并之后的 v5，所以第 5 篇同时覆盖这两节。

1. [v1 初始 kernel](1_v1_initial_kernel.md)：累加器为什么离开寄存器，以及串行的 K 循环停在哪里。
2. [v2 2-CTA MMA](2_v2_2cta_mma.md)：算术强度的 1.5 倍是怎么算出来的，以及为什么 TFLOPS 几乎没动。
3. [v3 流水线](3_v3_pipelining.md)：同一块 smem 上 TMA 和 MMA 不再互相等。
4. [v4 warp specialization](4_v4_warp_specialization.md)：两条指令分给两个 warp，stage 数加到 227 KB 装得下的上限。
5. [v5 persistent 与 TMEM 双缓冲](5_v5_persistent.md)：grid 固定 148，写回和下一块 MMA 重叠。
6. [v6 epilogue](6_v6_epilogue.md)：写回从 LSU store 改成 TMA store。
7. [v7 Hilbert 调度](7_v7_hilbert.md)：输出块的顺序改成沿曲线相邻，把 L2 命中率拉上去。
8. [v8 Cluster Launch Control](8_v8_clc.md)：动态取下一块。8192 在这里超过 cuBLAS。

## 和矩阵边长有关的一个量

后面几节会反复用到它。bf16 下一个 `N×N` 矩阵是 `2 N²` 字节。B200 的 L2 是 126 MB。

| N | 一个矩阵 | A+B | A+B+C | 和 126 MB L2 的关系 |
|---:|---:|---:|---:|---|
| 2048 | 8 MB | 16 MB | 24 MB | 整个问题放得进 L2 |
| 4096 | 32 MB | 64 MB | 96 MB | 仍然放得进 |
| 8192 | 128 MB | 256 MB | 384 MB | 单个矩阵就已经和 L2 同量级 |
| 16384 | 512 MB | 1 GB | 1.5 GB | 工作集远大于 L2 |

所以 v7、v8 那种让相邻输出块共用 A 的行和 B 的列的调度，在 2048 和 4096 上几乎不改变百分比，在 8192 和 16384 上才会出现在表里。

## 和 tcgen05 for dummies 的优化对照

[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)（gau-nernst）只报 `M=N=K=4096`，cuBLAS 基线是 1506.74 TFLOPS。这篇博客报四个边长，4096 上的 cuBLAS 是 1520.5 TFLOPS。两边都是 Modal 上的 B200、bf16、PyTorch 2.9.1 + CUDA 13，但基线差了大约 14 TFLOPS，百分比不能直接对照。4096 上的绝对吞吐可以对照：gau-nernst 的终点 v6 是 1475.93 TFLOPS，Paul Chan 做到 persistent 和 TMEM 双缓冲的 v5 是 1473.3 TFLOPS，几乎相同。gau-nernst 在结尾写明还没做 threadblock swizzle 和 Cluster Launch Control；后面三行就是 Paul Chan 在这之后增加的部分。

| 优化 | tcgen05 for dummies | Outperforming cuBLAS on B200 |
|---|---|---|
| 基本 `tcgen05` kernel：TMA、mbarrier、TMEM 分配、指令描述符、epilogue 从 TMEM 读出 | v1a / v1b。先用 16 字节宽的 2D TMA（254.62），再试 3D TMA（252.81），约 17% | 没有单独的 16 字节对照。v1 直接从可用的 TMA + `tcgen05.mma` 起步，四档平均 44% |
| 128 字节 swizzle，加宽 TMA 最内层 | v2b。695.43 TFLOPS，约 46%，相对 v1 约 2.7 倍，是全文涨幅最大的一步 | 从 v1 起就按 64 个 bf16（128 字节）分段，没有单独的前后对比 |
| K 方向软件流水线，多块 smem stage | v3。939.61，约 62%，比 v2b 快 35%。此时还是 1-SM | v3。放在 2-CTA 之后。四档平均 45% → 68% |
| Warp specialization：TMA warp 和 MMA warp 各跑自己的 K 循环 | v4。1208.83，约 80%，+29%。block 里 4 个 warp，epilogue 复用它们 | v4。平均 68% → 83%。同时把 stage 数加到 227 KB smem 装得下的上限。epilogue 仍复用这 4 个 warp |
| 2-CTA MMA（2-SM） | v5，放在流水线和 warp spec 之后。1302.29，约 86%，只 +8% | v2，放在流水线之前。平均 44% → 45%。这一步的收益是少搬一份 B，并把每块 smem 缩小，好让后面放下更多 stage |
| Persistent kernel，grid 固定 148，静态跨步调度 | v6 的调度部分。`this_bid += num_bids` | v5 的调度部分。`tile = wave * 74 + cluster_id`，74 是 cluster 数 |
| Tensor Memory 双缓冲 | 含在 v6 里，和 persistent 一起测。512 列放下两块累加器，epilogue 和下一块 MMA 重叠 | 含在 v5 里。正文单独成节，没有「只 persistent、TMEM 仍单缓冲」的数字 |
| Epilogue 专用 warp，不再占用 TMA / MMA warp | v6。一共 6 个 warp：1 个 TMA、1 个 MMA、4 个 epilogue。合在上面两项里测完是 1475.93，约 98% | persistent 之后 epilogue warpgroup 与 producer 分开。v4 及其之前仍是 4 个 warp 先算再写回 |
| Epilogue 改走 TMA store | 未做。路径是 TMEM → 寄存器 → HBM，普通 store | v6。TMEM → 寄存器 → smem → TMA store，按 chunk 双缓冲，smem 列下标做 `n ^ (row & 7)`。平均 88.2% → 88.9% |
| 输出块顺序，提高 L2 命中率 | 未做。结尾说明 threadblock swizzling 还没加 | v7 Hilbert。8192 的 L2 命中率 49% → 65%。16384 从 78.7% 到 87.4%。平均 88.9% → 91.9% |
| Cluster Launch Control | 未做。结尾把它留给读者 | v8。沿 Hilbert 顺序动态取下一块。8192 达到 1646.7 / 1551.0（106.2%），4096 达到 1527.4 / 1520.5（100.4%）。四档平均 99% |
