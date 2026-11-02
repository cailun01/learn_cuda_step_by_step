# 7. v7：Hilbert 曲线调度

> 原文：[Hilbert Curves](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#hilbert-curves)

[v6](6_v6_epilogue.md) 在 8192 上是 cuBLAS 的 87.9%，在 16384 上是 78.7%。K 循环、epilogue、TMEM 都已经重叠过了。剩下的差距里，有一部分来自 [v5](5_v5_persistent.md) 的静态调度：每个 cluster 的步长是 74，L2 里刚用过的 A 行和 B 列要隔 74 块之后才会再用到。v7 把输出块排成 Hilbert 顺序。平均比例 88.9% → 91.9%。每个 cluster 自己的序列仍是沿曲线以 74 为步长，这件事留到 [v8](8_v8_clc.md)。

## 7.1 步长 74 在破坏什么

v5 的公式是 `tile_idx = wave * 74 + cluster_id`。一个 cluster 前后两块输出在栅格上的距离是 74。8192 的栅格是 `32×32`（每块 `256×256`），74 = 2×32 + 10，所以下一块大约在两行之外再偏 10 列。上一块用过的那一行 A、那一列 B，下一块用不上。

`M=N=K=8192` 的 Nsight Compute（v6 这一类静态调度）：

| | 值 | | 值 |
|---|---:|---|---:|
| Memory Throughput | 2.67 TB/s | Mem Busy | 48.45% |
| L1/TEX Hit Rate | 78.21% | Max Bandwidth | 51.48% |
| L2 Hit Rate | 49.23% | Mem Pipes Busy | 89.39% |

L2 命中率 49%，大约一半访存穿过 L2 落到 HBM。HBM 峰值是 8 TB/s，这里只跑到 2.67 TB/s，所以时间不是耗在用满 8 TB/s 上。管道占用已经 89%：有一半请求没有命中 L2，这些请求的延迟和额外流量使访存管道保持忙碌。A、B 被重复从 HBM 读进来。

这个尺寸也解释了为什么小矩阵没这个问题。8192 的一个 bf16 矩阵是 128 MB，A+B 共 256 MB，L2 只有 126 MB。4096 的 A+B+C 大约 96 MB，整个问题放得进 L2，调度顺序几乎不影响命中率。这和下面的表一致：4096 只从 98.0% 到 98.3%，8192 和 16384 才明显动。数字见 [README](README.md) 里按边长算的工作集。

## 7.2 Hilbert 保证的是曲线上的相邻

Hilbert 曲线把一维下标映到二维坐标，相邻下标的曼哈顿距离是 1：下一块要么同行，要么同列，要么对角相邻。同行则复用 A 的那些行，同列则复用 B 的那些列。对角相邻则 A 的行和 B 的列都有一部分可以复用。

曲线的阶必须是 2 的幂。host 把 `grid_m` 和 `grid_n` 向上取到同一个 `hilbert_n`，沿曲线走 `hilbert_n²` 个点，落在栅格外的点不用。合法的点打包进一个 `int`：行在高 16 位，列在低 16 位。

打包之后并不是把整条曲线交给一个 cluster。host 按曲线顺序轮流发给 74 个 cluster：

```cpp
int packed = (hy << 16) | hx;
tile_order_host[cluster_idx * max_tiles_per_cluster + cluster_count[cluster_idx]] = packed;
cluster_idx = (cluster_idx + 1) % num_clusters;
```

device 上的调度退化成一次 global load：

```cpp
int packed = tile_order[cluster_id * max_tiles_per_cluster + wave_iter];
if (packed == -1) return false;
block_col = packed & 0xFFFF;
block_row = (packed >> 16) * CTA_GROUP_SIZE + cta_rank;
```

`-1` 是 host 预填的空位，某个 cluster 的块数比别人少时用来收尾。`M`、`N` 不变就复用这块 device buffer，避免每次 GEMM 都重新建表。

按 cluster 轮流分配有两层后果。第二层要到 v8 才从测量上看到，但调度公式里已经能看见：

1. 同一时刻在跑的 74 个 cluster，取的是曲线上连续的 74 个点。这些点在输出栅格上彼此相邻，它们的 A 行、B 列同时留在 L2 里。这是 v7 命中率上升的原因。
2. 同一个 cluster 自己的下一块，是曲线上再前进 74 步的那个点。对这个 cluster 来说，复用距离仍然是 74。和沿曲线连续取块相比，局部性更弱。

## 7.3 v7 的成绩

v7 之后的 NCU（仍是 8192）：

| | v6 静态 | v7 Hilbert |
|---|---:|---:|
| Memory Throughput | 2.67 TB/s | 1.68 TB/s |
| L2 Hit Rate | 49.23% | 64.89% |
| L1/TEX Hit Rate | 78.21% | 79.35% |
| Mem Pipes Busy | 89.39% | 87.41% |

L2 大约提高 15 个点，和原文的说法一致。HBM 吞吐从 2.67 TB/s 降到 1.68 TB/s，同时 GEMM 更快：少掉的是没命中时的重复读取。L1 几乎不变，这一步改的是输出块的空间顺序，不是 smem 里的 swizzle。

| 边长 | v6 | v7 |
|---:|---:|---:|
| 2048 | 762.6 / 90.9% | 762.6 / 90.9% |
| 4096 | 1490.8 / 98.0% | 1494.3 / 98.3% |
| 8192 | 1362.7 / 87.9% | 1408.9 / 90.8% |
| 16384 | 1121.6 / 78.7% | 1245.1 / 87.4% |

16384 多了 123 TFLOPS（78.7% → 87.4%），是 v7 的主要收益。平均 88.9% → 91.9%，+3.0 个点。2048 每个 cluster 至多一块输出，没有「下一块」可以相邻，表里就是同一个数。

16384 到了 87.4%，和 cuBLAS 的差距仍大于 8192 的 90.8%。静态分配还留着两件事：最后一波的输出块少于 SM 数，以及同一波里先做完的 SM 不能接手别的 SM 还没算的块。v8 用 Cluster Launch Control 处理这两件事，同时把每个 cluster 的步长 74 换成沿曲线逐块取下一块。
