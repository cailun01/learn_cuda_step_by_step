# 4. v4：warp specialization

> 原文：[Warp Specialization](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#warp-specialization)
>
> 已有笔记：[Warp specialization](../tcgen05_for_dummies/6_warp_specialization.md)

[v3](3_v3_pipelining.md) 的平均比例是 68.5%。TMA 和 MMA 已经在不同的 tile 上重叠，但发这两条指令的还是同一批线程，`PIPELINE_DEPTH` 也是代码里写定的常数。v4 把它们拆成 producer warp 和 consumer warp，并把 stage 数加到 227 KB smem 装得下的上限。平均比例到 82.8%，+14.3 个点。

## 4.1 把发指令的线程拆开

一条 TMA、一条 MMA，各只需一个线程。v4 让一个 warp 只做 producer（TMA），另一个 warp 只做 consumer（MMA）。`if (warp_id == ...)` 放在 K 循环外面，循环内部不再分支。`elect_sync()` 仍在各自 warp 里选出唯一发指令的线程。

同步从「一个循环末尾等一次」变成每个 stage 两个 mbarrier：

| mbarrier | producer | consumer |
|---|---|---|
| `full_mbar[stage]` | TMA 完成时 arrive（expect 的字节到齐） | 计算前 wait |
| `empty_mbar[stage]` | 覆盖这块 buffer 前 wait | MMA 用完后 commit |

前 `QUEUE_SIZE` 轮不用等 `empty_mbar`：kernel 刚启动时每块 smem 都是空的，没有上一轮的 MMA 要等。环形缓冲走完一圈之后，producer 在覆盖 stage `s` 之前，等待 consumer 在这个 mbarrier 上的到达。原文写的是 `phase ^ 1`，也就是在等上一圈的那次到达，不是当前这一圈自己的 phase。`advance_stage` 的函数体没有印出来，phase 的初值要和 mbarrier 的初始化一起看。

consumer 在 wait 到 `full` 之后、发 MMA 之前有一条：

```ptx
tcgen05.fence::after_thread_sync;
```

它保证这个线程观察到的 smem 写入对后续 MMA 可见。然后按 64 宽的 swizzle 把这一 stage 拆成多条 `tcgen05_mma_bf16<CTA_GROUP_SIZE>`，最后 `tcgen05_commit_multicast` 到当前 stage 的 `empty_mbar`。commit 的是「这批 MMA 用完了这块 smem」，所以用 `empty_mbar`，不用 `full_mbar`。

另外还有一个 `consumers_finished` mbarrier，用来告诉 epilogue：主循环的最后一个 consumer 已经结束。v4 的 epilogue 仍然发生在 K 循环之后。

## 4.2 stage 数接到 227 KB

v3 的深度是代码里写定的 `PIPELINE_DEPTH`。v4 把 smem 尽量用满。默认每个 CTA 最多 48 KB 动态 smem，超过必须在 host 上声明：

```cpp
constexpr int tile_size = (BM + BN / CTA_GROUP_SIZE) * BK * sizeof(nv_bfloat16);
constexpr int QUEUE_SIZE = 227 * 1024 / tile_size;
constexpr int smem_size = tile_size * QUEUE_SIZE;

cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
```

227 KB 是这一代 SM 的 shared memory 容量。2-CTA cluster 的两个 CTA 落在相邻 SM 上，各自有自己的 227 KB，这个除法按一个 CTA 来做是对的。`QUEUE_SIZE` 跟着 `BK` 变：`BK` 越大，一块 stage 越大，能放的块数越少。[v2](2_v2_2cta_mma.md) 里那组 `32 KB` 的例子大约是 7。深度够了之后，TMA 可以领先 MMA 好几个 K 块，MMA 很少再等到空的 stage。

block 里只放 4 个 warp。主循环只用其中两个发指令，另外两个在主循环里不发指令。epilogue 需要一个 warpgroup（4 个 warp）才能读完 TMEM 的 128 条 lane，所以这 4 个 warp 在 K 循环结束后改去做写回。producer 和 consumer 在 epilogue 期间没有别的线程替它们发 TMA 和 MMA。[v5](5_v5_persistent.md) 要解决的就是 epilogue 期间 TMA 和 Tensor Core 空闲的这段时间。

## 4.3 v4 的成绩，以及它不再提高的尺寸

| 边长 | v3 | v4 | 比例 |
|---:|---:|---:|---:|
| 2048 | 646.1 / 77.0% | 762.6 / 90.9% | +13.9 pt |
| 4096 | 971.9 / 63.9% | 1290.9 / 84.9% | +21.0 pt |
| 8192 | 1070.6 / 69.0% | 1242.7 / 80.1% | +11.1 pt |
| 16384 | 911.5 / 64.0% | 1073.3 / 75.3% | +11.3 pt |

平均 68.5% → 82.8%，原文说 +14.3 个点，就是这两个平均数的差。2048 已经 90.9%，而且从这里一直到 v7 都是 762.6 TFLOPS。这个尺寸的输出块数是：

```text
grid_m = 2048 / 128 / 2 = 8
grid_n = 2048 / 256     = 8
tiles   = 64
```

74 个 cluster 里只有 64 个分到输出块，每个 cluster 至多一块输出。流水线和更深的 stage 能把这一块内部的 K 循环填满，但没有下一块可以在 epilogue 期间提前加载。v5 往后的改动都作用在一个 cluster 要连续计算多块输出的时候，所以 2048 这一档的数字不再变化。

8192 上 v4 是 1242.7 TFLOPS，cuBLAS 是 1551，还差大约 300 TFLOPS。其中一段是 epilogue：4 个 warp 去写回时，TMA 和 Tensor Core 停着。
