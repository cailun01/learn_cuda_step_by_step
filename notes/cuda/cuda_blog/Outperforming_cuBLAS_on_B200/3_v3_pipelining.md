# 3. v3：流水线

> 原文：[Pipelining](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#pipelining)
>
> 已有笔记：[Pipelining](../tcgen05_for_dummies/5_pipelining.md)

v2 的四档平均是 45.2%。v3 把它提高到 68.5%，是整篇文章里涨幅最大的一步。这一版只做一件事：让 TMA 和 MMA 操作不同的 K tile，不再在同一块 smem 上互相等。发指令的仍然是同一批线程，stage 数也还是代码里写定的 `PIPELINE_DEPTH`。这两件事留给 [v4](4_v4_warp_specialization.md)。

## 3.1 v2 的时间线

v2 每一轮 K 只有一块 A/B buffer。MMA 必须等这块 buffer 写完，下一轮 TMA 必须等这块 buffer 被读完。两条等待都成立，合在一起就是：

```text
TMA:  [load 0]          [load 1]          [load 2]
MMA:          [mma 0]          [mma 1]
```

TMA 单元和 Tensor Core 都能同时工作。它们停下来，是因为程序让它们操作同一块 tile。只要 MMA 用的是已经写好的 tile `i`，TMA 去写 tile `i+d`，这两段等待就离开关键路径。

## 3.2 三段循环

原文的动画是「算 tile `i` 的同时加载 tile `i+3`」，对应 `PIPELINE_DEPTH = 4`。循环拆成三段：

```cpp
// 先放进 DEPTH-1 块，不计算
for (int i = 0; i < PIPELINE_DEPTH - 1; ++i)
    load(i);

// 每轮加载一块新的，计算一块已经在 smem 里的
for (int iter_k = 0; iter_k < num_iters - PIPELINE_DEPTH + 1; ++iter_k) {
    load(iter_k + PIPELINE_DEPTH - 1);
    compute(iter_k);
    mbarrier_wait(mma_mbar_addr, mma_phase);
    mma_phase ^= 1;
}

// 把还没算的那 DEPTH-1 块算完
for (int iter_k = num_iters - PIPELINE_DEPTH + 1; iter_k < num_iters; ++iter_k) {
    compute(iter_k);
    mbarrier_wait(mma_mbar_addr, mma_phase);
    mma_phase ^= 1;
}
```

主循环里 `load` 领先 `compute` 正好 `PIPELINE_DEPTH - 1` 步。深度为 4 时，算 0 的同时加载 3，算 1 的同时加载 4。预取负责把流水线填满，收尾负责把还留在 smem 里的 tile 算完。

这一版仍是同一批线程在一个循环里既发 TMA 又发 MMA。`load()` 在原文里是一个名字，TMA 那一侧的 wait 包在里面。循环末尾显式等的是 MMA：不等的话，下一轮 `load` 会覆盖还在被读的 stage。mbarrier 按 stage 分开、phase 怎么翻，见 [流水线笔记的 5.2 和 5.6](../tcgen05_for_dummies/5_pipelining.md)。

[v2](2_v2_2cta_mma.md) 把每块 stage 缩到大约 32 KB 之后，227 KB 的 smem 大约放得下 7 个 stage。v3 还没有把这个上限用满，深度停在动画里的 4。

## 3.3 v3 的成绩

| 边长 | v2 | v3 | 比例 |
|---:|---:|---:|---:|
| 2048 | 441.5 / 52.6% | 646.1 / 77.0% | +24.4 pt |
| 4096 | 620.3 / 40.8% | 971.9 / 63.9% | +23.1 pt |
| 8192 | 659.9 / 42.5% | 1070.6 / 69.0% | +26.5 pt |
| 16384 | 639.8 / 44.9% | 911.5 / 64.0% | +19.1 pt |

8192 上 660 → 1071 TFLOPS，大约 1.62 倍。四档都在涨，说明串行等待在每个尺寸上都占了时间，不只是大矩阵的带宽问题。16384 的涨幅小一些：K 更长，流水线填满之后，每一轮仍然存在的开销还在。一是 stage 数不够，二是同一个线程还在交替发出 TMA 和 MMA。[v4](4_v4_warp_specialization.md) 处理这两件事。
