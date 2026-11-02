# 5. v5：persistent kernel 和 TMEM 双缓冲

> 原文：[Persistent Kernel](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#persistent-kernel)、[Double-Buffering Tensor Memory](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#double-buffering-tensor-memory)
>
> 已有笔记：[Persistent kernel](../tcgen05_for_dummies/8_persistent_kernel.md)。gau-nernst 的 v6 把 static persistent 做到单个尺寸上大约 98% cuBLAS。这一版按 Paul Chan 的测量看：persistent 和 TMEM 双缓冲合在一张表里，而且他给了四个边长。

[v4](4_v4_warp_specialization.md) 的主循环里 producer 和 consumer 一直在发指令，一进 epilogue 两边都停。一块输出写完，这个 CTA 就退出，下一块输出要等另一个 CTA 冷启动。v5 把 grid 固定成 148，并给 TMEM 留两块累加器，让写回和下一块的 MMA 同时进行。平均比例 82.8% → 88.2%。写回通路本身还是寄存器直接写入 HBM，那是 [v6](6_v6_epilogue.md)。

## 5.1 epilogue 期间 TMA 和 MMA 都停着

非 persistent 的启动个数是每块 `BM×BN` 输出一个 CTA。每个 CTA 都做一遍 prologue：分配 smem 和 TMEM、初始化 mbarrier。算完一块就做 epilogue 并退出。epilogue 期间没有下一轮 TMA 可发，也没有下一轮 MMA 可发。

persistent 的做法是只启动和 SM 数一样多的 CTA，每个 CTA 在退出前连续计算多块输出。B200 是 148 个 SM，2-CTA 时是 74 个 cluster。收益有两部分：

1. prologue 和 launch 在整个 grid 里只发生 148 次，而不是每块输出一次。
2. epilogue warpgroup 写第 `i` 块时，producer 可以开始加载第 `i+1` 块的 A、B。

只做到这里还不够。累加器还占着同一块 TMEM 的时候，consumer 不能对下一块输出发 MMA，否则会覆盖正在被 epilogue 读取的结果。所以原文把 persistent 和 TMEM 双缓冲分成两节写，测量表却只有合并之后的 v5。没有「只 persistent、TMEM 仍是单缓冲」的单独数字。

## 5.2 512 列正好放两块

`BM = 128` 用满 TMEM 的 128 条 lane。`BN = 256` 用掉 256 列。TMEM 共 512 列，于是两块 `128×256` 的累加器并排放下：列 0–255 和列 256–511。一块处于 epilogue，另一块处于 MMA 累加。[v1](1_v1_initial_kernel.md) 算过，一块 `128×256` 的 FP32 累加器是 128 KB，正好是 256 KB TMEM 的一半。

新增一对 mbarrier，每种两份（`NUM_EPILOGUE_STAGES = 2`）：

| mbarrier | 谁来 arrive | 谁来 wait |
|---|---|---|
| `tmem_full[stage]` | consumer，在这一块输出的最后一批 MMA commit 时 | epilogue，读这块 TMEM 之前 |
| `tmem_empty[stage]` | epilogue，确认这块 TMEM 的值已经到了寄存器 | consumer，在再次往这块里累加之前 |

前两块输出不用等 `tmem_empty`：两块 buffer 一开始都是空的。`wave_iter >= 2` 之后才等。phase 用 `wave_phase ^ 1`，和 smem 那一侧「等上一圈的到达」是同一种写法。

epilogue 把 TMEM 读进寄存器之后就可以归还这块 buffer，不必等 HBM 写完。[v6](6_v6_epilogue.md) 把这次 arrive 放在最后一块 chunk 的 `tcgen05_ld` 之后、smem→HBM 之前。写回的三步还没走完，consumer 已经可以往这块 TMEM 里累加下一块输出。

## 5.3 静态调度公式

grid 改成：

```cpp
dim3 grid(SM_COUNT);  // 148
```

每个 cluster 用一个本地计数器取下一块。没有 atomic，cluster 之间也不通信。每个 cluster 自己就能算出哪些 tile 属于它：

```cpp
auto get_next_tile = [&]() {
    int tile_idx = (++wave_iter) * num_clusters + cluster_id;
    if (tile_idx >= total_tiles) return false;
    block_col = tile_idx % grid_n;
    block_row = (tile_idx / grid_n) * CTA_GROUP_SIZE + cta_rank;
    return true;
};
```

`num_clusters = 148 / 2 = 74`。`wave_iter` 从 -1 起算的话，第一次 `++` 得到 0，tile 号就是 `cluster_id`，之后每次加 74。这是行主序栅格上的跨步：cluster 0 拿 0、74、148……

`block_row` 乘上 `CTA_GROUP_SIZE` 再加 `cta_rank`，是因为一个 cluster 覆盖两行 `BM`。rank 0 和 rank 1 拿到相邻的两块 A，配同一段 B，和 [v2](2_v2_2cta_mma.md) 的划分方式一致。

producer 和 consumer 各自有一个外层 `while (get_next_tile())`，内层仍是沿 K 的 stage 循环。两个 warp 的 `get_next_tile` 必须观察到相同的 tile 序列。实现上就是两边用同一个 `cluster_id` 和各自同步前进的 `wave_iter`，不能一个 warp 比另一个多取一块。

这个步长 74 是 [v7](7_v7_hilbert.md) 要改的地方：一个 cluster 的下一块输出在栅格上隔了 74 个 tile，上一块用过的 A 行和 B 列用不上。

## 5.4 v5 的四档差在输出块的个数

| 边长 | cluster 数 | 输出 tile 数 | 每个 cluster 大约几块 | v4 → v5 |
|---:|---:|---:|---:|---|
| 2048 | 74 | 8×8 = 64 | ≤ 1 | 90.9% → 90.9%（762.6 不变） |
| 4096 | 74 | 16×16 = 256 | 3 或 4 | 84.9% → 96.9% |
| 8192 | 74 | 32×32 = 1024 | 13 或 14 | 80.1% → 87.3% |
| 16384 | 74 | 64×64 = 4096 | 55 或 56 | 75.3% → 77.6% |

tile 数的算法：`grid_m = N / 128 / 2`，`grid_n = N / 256`，2-CTA 的一块输出是 `256×256`。

2048 没有第二块可重叠，persistent 和双缓冲都不起作用，数字原样保留。4096 每个 cluster 只有三四块，epilogue 在总时间里的比例大，重叠之后从 1291 升到 1473 TFLOPS。16384 每个 cluster 有五十多块，K 又长，epilogue 只是每块末尾的一小段，所以只从 75.3% 到 77.6%。这个尺寸剩下的差距主要不在 epilogue 占了多久，而在 [v7](7_v7_hilbert.md) 的 L2 和 [v8](8_v8_clc.md) 的负载均衡。

平均 82.8% → 88.2%，原文写的 +5.4 个点就是这个差。4096 上的 1473.3 TFLOPS 和 gau-nernst 终点的 1475.93 几乎相同：到这一版为止，两条 kernel 的吞吐停在相近的位置。
