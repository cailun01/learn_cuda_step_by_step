# 1. v1：Tensor Memory 和初始 kernel

> 原文：[Blackwell Architecture](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#blackwell-architecture)、[Initial Kernel](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#initial-kernel)
>
> 已有笔记：[TMA 与 mbarrier](../tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)、[tcgen05 指令](../tcgen05_for_dummies/3_decipher_tcgen05.md)

v1 用 TMA 把 A、B 搬进 shared memory，用 `tcgen05.mma` 把结果累加进 Tensor Memory，K 循环结束再把这块输出写回 HBM。四档平均大约是 cuBLAS 的 44%。原文在这一节说「大约 40%」，结论里改口成 44%，以表为准。

## 1.1 这篇博客要用的三件 Blackwell 硬件

数据中心级 Blackwell 上，和这条 GEMM 直接相关的新东西是三件：

| 硬件 | 在这条 kernel 里什么时候用上 |
|---|---|
| Tensor Memory（TMEM） | v1 就把累加器放在这里 |
| 2-CTA `tcgen05.mma` | v2 |
| Cluster Launch Control | v8。前面的 persistent kernel 仍是静态分配 |

TMA 本身从 Hopper 就有。v1 的骨架就是「TMA + Tensor Core」，后面八个版本都是在这个骨架上把等待和重复搬运拿掉。

## 1.2 Tensor Memory 的形状

每个 SM 有一块 TMEM，排成 128 行 × 512 列，每格 32 bit：

```text
128 lanes × 512 cols × 4 B = 256 KB / SM
```

一行（lane）是 `512 × 4 = 2 KB`。原文的第一张图就是这个方向：沿列地址增长，一行 2 KB。

访问单位是一个 warpgroup，也就是 4 个 warp。warpgroup 的起点必须对齐到 4 的倍数。4 个 warp 各管 32 条 lane，合起来盖住全部 128 条。因此 epilogue 要把一整块输出从 TMEM 读走时，需要凑满这 4 个 warp。只派一个 warp 去读，覆盖不了所有 lane。

TMEM 由程序显式分配、显式释放。shared memory 在 CTA 结束时由硬件收回，TMEM 不会。kernel 末尾漏掉 dealloc，这块 SM 上的后续 kernel 就少了一块容量。

Hopper 的 WGMMA 把操作数和累加器都放在寄存器里。地址计算、指针、mbarrier 的 phase 也要寄存器。累加器一大，别的值就被挤到 local memory。Blackwell 把 MMA 的累加结果改放到 TMEM，寄存器留给地址和调度。bf16 GEMM 的累加精度是 FP32，一块 `128×256` 的累加器是 `128 × 256 × 4 = 128 KB`，正好是 256 KB TMEM 的一半。这是 [v5](5_v5_persistent.md) 双缓冲能放下两块输出的原因。

## 1.3 B200 上和调度有关的数字

| 项 | 值 | 后面用在哪 |
|---|---|---|
| SM 数 | 148 | v5 起 grid 固定成 148；2-CTA 时是 74 个 cluster |
| 每 SM shared memory | 227 KB | v4 用它算能放几个 K 向 stage |
| L2 | 126 MB | v7、v8 解释为什么只有大矩阵吃得到调度 |
| HBM | 288 GB HBM3E，8 TB/s | 带宽上限。NCU 里实际吞吐远低于此 |
| 结构 | 2 个 die，TSMC 4NP | v8 把 SM 之间的耗时差异部分归到 die 间延迟 |
| 功耗 / 时钟 | 1000 W；boost 1.965 GHz，base 700 MHz | 基准就跑在这个功耗帽上 |

2 个 die 在 v8 才变成调度问题：同一波里的 SM，有的块落在热的 L2 上，有的要跨 die，结束时间不一样。静态调度不能把还没做的块交给已经空出来的 SM。

## 1.4 v1 在算什么

输出 C 按 `BM×BN` 分块。沿 K 每次取 A 的 `BM×BK` 和 B 的 `BK×BN`，TMA 进 smem，然后 MMA 累加到这块输出上。K 走完，epilogue 把 TMEM 里的结果写回 HBM。

TMA 和 MMA 都是异步的，而且各只由一个线程发出。kernel 在 warp 0 里 `elect_sync()` 出这一个线程，避免 32 个线程把同一条指令发 32 遍。

两道依赖都要用 mbarrier 守住：

1. MMA 读 smem 之前，这一轮的 A、B 必须已经到齐。期望字节数是 `(BM + BN) × BK × sizeof(bf16)`。bf16 是 2 字节，所以原文写成 `(BM + BN) * BK * 2`。
2. 下一轮 TMA 覆盖这块 smem 之前，上一轮 MMA 必须已经把这块 smem 用完。MMA 发出之后做一次 `tcgen05.commit`，把这批 MMA 挂到 mbarrier 上，再 `mbarrier_wait`。

K 方向在 smem 里再按 64 个元素切一刀（`BK / 64`）。64 个 bf16 是 128 字节，和 [128 字节 swizzle](../tcgen05_for_dummies/4_128_byte_swizzling.md) 里的宽度是同一个数。每一刀再按 `MMA_K` 拆成若干条 `tcgen05.mma`。`enable_accum` 只在整块输出的第一条 MMA 上为 0，其余为 1：第一条把 TMEM 清成这次的乘积，后面的都累加。

原文印出来的循环变量是 `tile`，循环体里却写了 `iter_k`。这是示意，不是可以直接编译的清单。依赖关系以正文为准。另外这段示意把 `mbarrier_arrive_expect` 放在 TMA 发出之后、又在等 TMA 之前就发了 MMA。v2 的清单把顺序改对了：先 `arrive_expect`，再发 TMA，等 TMA 完成，然后才发 MMA。

## 1.5 这 44% 该怎么读

| 边长 | v1 (TFLOPS) | cuBLAS (TFLOPS) | 比例 |
|---:|---:|---:|---:|
| 2048 | 441.9 | 838.9 | 52.7% |
| 4096 | 603.9 | 1520.5 | 39.7% |
| 8192 | 651.6 | 1551.0 | 42.0% |
| 16384 | 596.6 | 1424.8 | 41.9% |

2048 的比例最高，是因为 cuBLAS 自己在这个尺寸上也只有 839 TFLOPS，两边的固定开销占的比重都大。8192 上 cuBLAS 到了 1551，v1 还在 652，空出来的是 K 循环里的串行等待：这一轮 TMA 没完成就不能 MMA，这一轮 MMA 没完成就不能发下一轮 TMA。TMA 和 Tensor Core 都能在后台跑，v1 让它们轮流上班。

16384 上 v1 的绝对 TFLOPS 从 652 掉到 597，cuBLAS 也从 1551 掉到 1425。这个尺寸的矩阵远大于 L2（见 [README](README.md) 的表），两边都会为重复读取 A、B 付出代价。v1 还没有调度来照顾这件事。

[v2](2_v2_2cta_mma.md) 的 2-CTA MMA 先去砍重复的 B。百分比几乎不动，但它把每块 smem 缩小了，[v3](3_v3_pipelining.md) 的流水线才放得下足够多的 stage。
