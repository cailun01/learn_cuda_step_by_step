# 8. v8：Cluster Launch Control

> 原文：[Cluster Launch Control](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#cluster-launch-control)
>
> CLC 的指令说明，原文主要参考了 [Modular 的 Blackwell 系列](https://www.modular.com/blog/matrix-multiplication-on-blackwell-part-4---breaking-sota) 和 [CUTLASS 的 CLC 文档](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_cluster_launch_control.html)。

[v7](7_v7_hilbert.md) 把 L2 命中率从 49% 抬到 65%，16384 仍是 cuBLAS 的 87.4%。静态调度还留着尾波和 SM 之间的完成时间差，而且每个 cluster 沿 Hilbert 曲线仍跳 74 步。v8 用 CLC 动态领下一块。平均比例 91.9% → 99.0%，8192 超过 cuBLAS。

## 8.1 v7 留下的两类不均衡

**尾波。** 输出块按 cluster 数目分波。16384 是 `4096 = 55×74 + 26`。前 55 波是满的，最后一波只有 26 个 cluster 有活，其余 SM 的 TMA 和 Tensor Core 空着。8192 是 `1024 = 13×74 + 62`，尾波占的比例反而更高（62/74）。16384 的尾波只占 26/4096，单看这一波解释不了十个点的差距。它是固定浪费，会随着波数被摊薄。

**同一波内部的完成时间不一样。** L2 里残留的是谁的数据、块落在哪个 die，都会让同样多的 K 迭代花费不同的时间。B200 是两个 die。静态调度在启动时就把块分死了：先算完的 SM 不能把后算完的 SM 名下的块接过来。波数有 55 波时，每波的等待会累加。

CLC 的做法是：启动的 cluster 数等于输出块数，而不是 SM 数。还没开始执行的 cluster 排在硬件队列里。一个 SM 做完手头的块，就取消队列里的一个 cluster，拿它的 CTA id 当作下一块的编号。块流向先空出来的 SM。尾波上的块会被已经闲下来的 SM 接走。

## 8.2 两条 PTX

`try_cancel` 原子地尝试取消队列里的一个 cluster，把 16 字节的不透明结果写到 smem，并用 mbarrier 的 `complete_tx::bytes` 通知完成。mbarrier 必须先 `expect_tx(16)`。

```ptx
clusterlaunchcontrol.try_cancel.async{.space}.completion_mechanism{.multicast::cluster::all}
    .b128 [addr], [mbar];
```

`.multicast::cluster::all` 把这 16 字节复制到 cluster 里每个 CTA 的同一 smem 偏移。各 warp 读自己 CTA 的副本，不必再 `mapa` 到 CTA0。发出 `try_cancel` 的仍然只有 CTA0 的 scheduler。

`query_cancel` 解释这 16 字节。先看是否真的取消成功，成功再取被取消 cluster 的第一个 CTA id。grid 和 cluster 都是一维的，只取 x：

```ptx
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 pred, response;
clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 reg, response;
```

失败表示队列空了。每个 warp 都要看到这次失败才能退出，所以 scheduler warp 自己也得读这份响应。它既是响应的生产者，也是消费者之一。

两块新的 mbarrier：

| 牌子 | 含义 |
|---|---|
| `clc_full[stage]` | 16 字节响应已经写进 smem，大家可以 query |
| `clc_empty[stage]` | 所有消费者都读完了，scheduler 可以往这个槽再发一次 `try_cancel` |

消费者只对 CTA0 的 `clc_empty` 做 arrive，因为下一次 `try_cancel` 只由 CTA0 发出。

## 8.3 深度为 2 的查询流水

`try_cancel` 自己有延迟。`NUM_CLC_STAGES = 2`：启动时先发两发，让第二发的返回时间和第一发对应的计算重叠。scheduler 的循环是：

1. 等当前槽的 `clc_full`。
2. query。自己先 arrive `clc_empty`（它也是消费者）。
3. 响应无效则退出。
4. 等这个槽的 `clc_empty`（其他 warp 也读完了），再对这个槽发下一次 `try_cancel`。

CTA1 不发 `try_cancel`，但 CTA0 会给 CTA1 的 `clc_full` 也做一次 `expect_tx(16)`，因为 multicast 会往两个 CTA 各写 16 字节，两边的 mbarrier 都要有这笔期望字节。

producer、consumer、epilogue 的外层循环从 `while (get_next_tile())` 改成 `while (true)`。第一块的坐标仍来自 `blockIdx`：启动时这个 CTA 自己就对应队列里的一块，这块用 Hilbert 表 `tile_map[blockIdx.x / 2]` 解出来。做完手头的活，再等 `clc_full`、query、arrive `clc_empty`。无效就退出。epilogue 在确认下一块有效之后，用新的 CTA id 重新解 `block_row` / `block_col`：

```cpp
packed    = tile_map[new_ctaid / CTA_GROUP_SIZE];
block_col = packed & 0xFFFF;
block_row = (packed >> 16) * CTA_GROUP_SIZE + cta_rank;
```

下一块是队列里下一个还没开始的 cluster，也就是启动顺序里的下一块。启动顺序沿 Hilbert 曲线排，所以连续领到的块在曲线上相邻。v7 里每个 cluster 沿曲线跳 74 步的那一层折扣，在这里去掉了。平均步长远小于 74，A 行和 B 列的重叠就回来了。

## 8.4 超过 cuBLAS 的那个点

8192 上 v8 的 NCU：

| | v7 | v8 | cuBLAS（原文给出的 L2） |
|---|---:|---:|---:|
| L2 Hit Rate | 64.89% | 74.54% | 71.91% |
| Memory Throughput | 1.68 TB/s | 0.962 TB/s | — |
| L1/TEX Hit Rate | 79.35% | 61.00% | — |
| Mem Pipes Busy | 87.41% | 94.28% | — |
| Mem Busy | 40.42% | 33.20% | — |

L2 再升 9.65 个点，高于原文测到的 cuBLAS。HBM 降到 962 GB/s，管道占用升到 94%：管道在忙，但忙的是打中 L2 的请求，落到 HBM 的字节更少。L1 从 79% 掉到 61%，原文列了这个数，没有单独解释。这一步同时改了调度和 CLC 的 smem 流量，L1 的变化不能单写成局部性变好。性能结论以 L2 和 TFLOPS 为准。

| 边长 | v7 | v8 | 相对 cuBLAS |
|---:|---:|---:|---:|
| 2048 | 762.6 / 90.9% | 761.5 / 90.8% | 略降 |
| 4096 | 1494.3 / 98.3% | 1527.4 / 100.4% | 超过 |
| 8192 | 1408.9 / 90.8% | 1646.7 / 106.2% | 超过，全文的目标点 |
| 16384 | 1245.1 / 87.4% | 1402.3 / 98.4% | 还差 1.6 个点 |

平均 91.9% → 99.0%，+7.1 个点。8192 上 1409 → 1647 TFLOPS，一次加上 CLC 和沿曲线逐块喂的局部性，超过 cuBLAS 的 1551。

2048 略降（762.6 → 761.5）。这个尺寸只有 64 块输出，CLC 没有可偷的后续块，scheduler warp 和两级 `try_cancel` 是纯开销。16384 到了 98.4%（1402 vs 1425），绝对 TFLOPS 仍低于 8192 的 1647，cuBLAS 自己在这个尺寸上也从 1551 掉到 1425。工作集远大于 L2 之后，两边都还在为跨 die 和剩余的 HBM 流量付钱。

## 8.5 八个版本各自拿走的是什么

| 版本 | 拿走的等待或重复 | 平均比例 | 8192 | 笔记 |
|---|---|---:|---:|---|
| v1 | 基线：TMA 与 MMA 串行 | 44.1% | 652 | [v1](1_v1_initial_kernel.md) |
| v2 | 重复的 B；smem 块变小 | 45.2% | 660 | [v2](2_v2_2cta_mma.md) |
| v3 | K 循环里 TMA 与 MMA 的交替空闲 | 68.5% | 1071 | [v3](3_v3_pipelining.md) |
| v4 | 同一线程轮流发指令；stage 未装满 | 82.8% | 1243 | [v4](4_v4_warp_specialization.md) |
| v5 | 每块输出一次 prologue；epilogue 期间 TMEM 被占死 | 88.2% | 1354 | [v5](5_v5_persistent.md) |
| v6 | epilogue 的 LSU store | 88.9% | 1363 | [v6](6_v6_epilogue.md) |
| v7 | 栅格跨步造成的 L2 失效 | 91.9% | 1409 | [v7](7_v7_hilbert.md) |
| v8 | 尾波、SM 之间的完成时间差、cluster 内步长 74 | 99.0% | 1647 | [v8](8_v8_clc.md) |

代码在 [blackwell_gemm](https://github.com/Better-Call-Paul/blackwell_gemm)。初始 kernel 和 kernel 内 profiler 来自 [gau-nernst 的 tcgen05](https://gau-nernst.github.io/tcgen05/)。
