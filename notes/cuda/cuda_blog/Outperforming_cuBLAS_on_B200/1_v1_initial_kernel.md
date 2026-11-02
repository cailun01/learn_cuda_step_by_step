# 1. v1：Tensor Memory 和初始 kernel

> 原文：[Blackwell Architecture](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#blackwell-architecture)、[Initial Kernel](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#initial-kernel)
>
> 已有笔记：[TMA 与 mbarrier](../tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)、[tcgen05 指令](../tcgen05_for_dummies/3_decipher_tcgen05.md)

v1 用 TMA 把 A、B 搬进 shared memory，用 `tcgen05.mma` 把结果累加进 Tensor Memory，K 循环结束再把这块输出写回 HBM。四档平均大约是 cuBLAS 的 44%。原文在这一节说「大约 40%」，结论里写成 44%，以表为准。

## 1.1 这篇博客要用的三件 Blackwell 硬件

数据中心级 Blackwell 上，和这条 GEMM 直接相关的新东西是三件：

| 硬件 | 在这条 kernel 里什么时候用上 |
|---|---|
| Tensor Memory（TMEM） | v1 就把累加器放在这里 |
| 2-CTA `tcgen05.mma` | v2 |
| Cluster Launch Control | v8。前面的 persistent kernel 仍是静态分配 |

TMA 本身从 Hopper 就有。v1 的结构就是「TMA + Tensor Core」，后面八个版本都是在这个结构上去掉等待和重复搬运。

## 1.2 Tensor Memory：累加器离开寄存器

v1 的 `tcgen05.mma` 已经把结果累加进 Tensor Memory，不进寄存器。epilogue 要几个 warp、一块输出占多少容量、后面能不能双缓冲，都由这块存储的形状决定，所以在看 v1 的循环之前先把它写清楚。

Hopper 的 WGMMA 把操作数和累加器都放在寄存器里。地址、指针、mbarrier 的 phase 也各要占几个寄存器，但它们只是若干个 32 位或 64 位的整数。bf16 GEMM 的累加是 FP32，一块 `128×256` 的累加器是 `128 × 256 × 4 = 128 KB`，比地址、指针等几项控制用的变量大几个数量级。寄存器装不下的累加器被挤进 local memory，下一条用到它的指令再从那里读回来。Blackwell 把 MMA 的累加结果改放到 TMEM，寄存器留给发指令和算地址。

每个 SM 有一块 TMEM，排成 128 行 × 512 列，每格 32 bit：

```text
128 lanes × 512 cols × 4 B = 256 KB / SM
```

一行（lane）是 `512 × 4 = 2 KB`。原文第一张图就是这个方向：列地址沿一行增长。上面那块 128 KB 的累加器占 256 列。512 列正好放下两块，这是 [v5](5_v5_persistent.md) 能把两块输出同时留在 TMEM 里的原因。

把 128 条 lane 都读出来，要用一个 warpgroup，也就是编号连续的 4 个 warp。这一组的第一个 warp 编号必须是 4 的倍数：warp 0–3 是一组，warp 4–7 是下一组。warp 1–4 不是一个 warpgroup。组里每个 warp 有 32 个线程，对应 32 条 lane；4 个 warp 的线程合起来对应全部 128 条 lane。`BM = 128` 的输出在 TMEM 里占满这 128 条 lane，所以 epilogue 要把这一组 4 个 warp 都派去读。一个 warp 只能读到自己那 32 条 lane。

TMEM 由程序显式分配、显式释放。shared memory 在 CTA 结束时由硬件收回，TMEM 不会。kernel 末尾漏掉 dealloc，这块 SM 上的后续 kernel 就少了一块容量。

## 1.3 B200 上和调度有关的数字

| 项 | 值 | 后面用在哪 |
|---|---|---|
| SM 数 | 148 | v5 起 grid 固定成 148；2-CTA 时是 74 个 cluster |
| 每 SM shared memory | 227 KB | v4 用它算能放几个 K 向 stage |
| L2 | 126 MB | v7、v8 解释为什么只有大矩阵吃得到调度 |
| HBM | 288 GB HBM3E，8 TB/s | 带宽上限。NCU 里实际吞吐远低于此 |
| 结构 | 2 个 die，TSMC 4NP | v8 把 SM 之间的耗时差异部分归到 die 间延迟 |
| 功耗 / 时钟 | 1000 W；boost 1.965 GHz，base 700 MHz | 基准就跑在这个功耗帽上 |

2 个 die 在 v8 才变成调度问题：同一波里的 SM，有的块用的数据还在 L2 里，有的要跨 die，结束时间不一样。静态调度不能把还没做的块交给已经空出来的 SM。

## 1.4 v1 在算什么

输出 C 按 `BM×BN` 分块。沿 K 每次取 A 的 `BM×BK` 和 B 的 `BK×BN`，TMA 进 smem，然后 MMA 累加到这块输出上。K 走完，epilogue 把 TMEM 里的结果写回 HBM。

TMA 和 MMA 都是异步的，而且各只由一个线程发出。kernel 在 warp 0 里 `elect_sync()` 出这一个线程，避免 32 个线程把同一条指令发 32 遍。

同一块 smem 上有两道先后顺序，都用 mbarrier 保证：MMA 要等这一轮 TMA 把 A、B 写完才能读，下一轮 TMA 要等上一轮 MMA 把这块 smem 读完才能覆盖。

1. MMA 等这一轮 TMA。读 smem 之前，这一轮的 A、B 必须已经到齐。期望字节数是 `(BM + BN) × BK × sizeof(bf16)`。bf16 是 2 字节，所以原文写成 `(BM + BN) * BK * 2`。
2. 下一轮 TMA 等上一轮 MMA。覆盖这块 smem 之前，上一轮 MMA 必须已经把这块 smem 用完。MMA 发出之后做一次 `tcgen05.commit`，把这批 MMA 挂到 mbarrier 上，再 `mbarrier_wait`。

K 方向在 smem 里再按 64 个元素分段（`BK / 64`）。64 个 bf16 是 128 字节，和 [128 字节 swizzle](../tcgen05_for_dummies/4_128_byte_swizzling.md) 的宽度相同。每一段再按 `MMA_K` 拆成若干条 `tcgen05.mma`。`enable_accum` 只在整块输出的第一条 MMA 上为 0，其余为 1：第一条把 TMEM 清成这次的乘积，后面的都累加。

博客印出的循环变量是 `tile`，循环体里却写了 `iter_k`，并且只在末尾等了一次 mbarrier，MMA 发在这次等待之前。`src/kernels/kernel_v1.cu` 用 `iter_k`。TMA 和 `arrive_expect` 之后先等 TMA，执行 `tcgen05.fence::after_thread_sync` 并翻转相位，然后才发 MMA。`tcgen05.commit` 之后再等一次，相位再翻转。`arrive_expect` 在 v1 里仍放在 TMA 发出之后。[v2](2_v2_2cta_mma.md) 把它挪到 TMA 之前，并用两个 mbarrier 分开这两次等待。下面按仓库的 2D 路径写。`matmul_v1_3d` 是博客测的那一档，它没有内层的 `k` 循环，A、B 各发一条 3D TMA，z 坐标是 `iter_k * BK / 64`；等待和 MMA 与 2D 相同。


```cpp
// prologue：warp 0 的 elected 线程 mbarrier_init(mbar_addr, 1)，warp 1 alloc_tmem，然后 __syncthreads()。
// 仓库实例是 BM = 128、BN = 256、BK = 128。phase 从 0 开始，每个线程各有一份。
int phase = 0;

// 沿 K 每次前进 BK。
for (int iter_k = 0; iter_k < K / BK; ++iter_k)
{
    // 只有 warp 0 里 elect_sync() 选出的线程发 TMA。TMA 异步返回，发完时 A、B 还没到 smem。
    if (warp_id == 0 && elect_sync())
    {
        // 2D 路径：BK 按 64 个 bf16 分段。64 × 2 字节 = 128 字节，和 swizzle 的宽度相同。
        for (int k = 0; k < BK / 64; ++k)
        {
            // 这一段在全局 K 上的起点。
            const int col = iter_k * BK + k * 64;
            // 这一段在 smem 中的字节偏移。A 这一段有 BM×64 个元素，B 这一段有 64×BN 个元素。
            const int offset_a = BM * k * 64 * sizeof(nv_bfloat16);
            const int offset_b = BN * k * 64 * sizeof(nv_bfloat16);

            // x 是 K 坐标，y 是本 CTA 的行起点：A 沿 M，B 沿 N。最后的参数是 TMA 完成时要到达的 mbarrier。
            tma_2d_gmem2smem(A_smem + offset_a, &A_tmap, col, blockIdx.y * BM, mbar_addr);
            tma_2d_gmem2smem(B_smem + offset_b, &B_tmap, col, blockIdx.x * BN, mbar_addr);
        }

        // 登记这一轮 A+B 的字节数：(BM + BN) × BK × 2。到齐之后这一相位的 mbarrier 才能完成。
        mbarrier_arrive_expect(mbar_addr, (BM + BN) * BK * sizeof(nv_bfloat16));
    }

    // wait 在 if 外面：CTA 里每个线程都等 TMA。等到后翻转相位，下一次 wait 等的是 MMA。
    mbarrier_wait(mbar_addr, phase);
    // 使刚才等到的 smem 写入对后续 MMA 可见。
    asm volatile("tcgen05.fence::after_thread_sync;");
    phase ^= 1;

    // 只有 warp 0 里 elect_sync() 选出的线程执行 MMA
    if (warp_id == 0 && elect_sync())
    {
        // k1 是 64 元素一段。一条 tcgen05.mma 沿 K 覆盖 MMA_K = 16 个 bf16，所以内层是 4 次。
        // 仓库把 k1 == 0 的 4 条分开写，第一条的 enable 直接传入 iter_k。下面的条件与之相同。
        for (int k1 = 0; k1 < BK / 64; ++k1)
        {
            for (int k2 = 0; k2 < 64 / MMA_K; ++k2)
            {
                // 0：TMEM 写成这一次的乘积。1：加到 TMEM 里已有的值上。整块输出只有第一条用 0。
                int enable_accum = (iter_k == 0 && k1 == 0 && k2 == 0) ? 0 : 1;
                // 两项都是字节，和上面 TMA 的分段对齐。
                // k1：下一段 64 列的起点。A 一段是 BM×64 个元素，B 一段是 BN×64 个元素，所以两项的系数不同。
                // k2：这一段内部的第几次 MMA。一条 MMA 沿 K 只覆盖 16 个 bf16 = 32 字节，描述符只填第 0 行的起点。
                const int offset =   k1 * BM * 64 * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16);
                const uint64_t a_smem_desc = make_smem_desc(A_smem + offset);
                const int b_offset = k1 * BN * 64 * sizeof(nv_bfloat16) + k2 * MMA_K * sizeof(nv_bfloat16);
                const uint64_t b_smem_desc = make_smem_desc(B_smem + b_offset);
                // <1> 是 1-CTA。tmem_addr 是累加器在 TMEM 中的位置。i_desc 编码数据类型和 MMA 形状。
                tcgen05_mma_bf16<1>(tmem_addr, a_smem_desc, b_smem_desc, i_desc, enable_accum);
            }
        }
        // 把这批 MMA 的完成接到同一个 mbarrier。init 时的到达计数是 1，所以仍由这一个线程到达。
        tcgen05_commit(mbar_addr);
    }

    // 每个线程再等一次：上一轮 MMA 用完这块 smem 之后，下一轮 TMA 才能覆盖它。
    mbarrier_wait(mbar_addr, phase);
    phase ^= 1;
}

// epilogue：4 个 warp 用 tcgen05.ld 把 TMEM 读进寄存器，再写成 bf16 存回 HBM。warp 0 释放 TMEM。
```

## 1.5 这 44% 该怎么读

| 边长 | v1 (TFLOPS) | cuBLAS (TFLOPS) | 比例 |
|---:|---:|---:|---:|
| 2048 | 441.9 | 838.9 | 52.7% |
| 4096 | 603.9 | 1520.5 | 39.7% |
| 8192 | 651.6 | 1551.0 | 42.0% |
| 16384 | 596.6 | 1424.8 | 41.9% |

2048 的比例最高，是因为 cuBLAS 自己在这个尺寸上也只有 839 TFLOPS，两边的固定开销占的比重都大。8192 上 cuBLAS 到了 1551，v1 还在 652，空出来的是 K 循环里的串行等待：这一轮 TMA 没完成就不能 MMA，这一轮 MMA 没完成就不能发下一轮 TMA。TMA 和 Tensor Core 都能在后台跑，v1 让它们交替执行：一个在跑的时候，另一个在等。

16384 上 v1 的绝对 TFLOPS 从 652 降到 597，cuBLAS 也从 1551 降到 1425。这个尺寸的矩阵远大于 L2（见 [README](README.md) 的表），两边都要重复读取 A、B。v1 还没有调度去减少这次重复读取。

[v2](2_v2_2cta_mma.md) 的 2-CTA MMA 先去掉被重复搬运的那一份 B。百分比几乎不变，但它把每块 smem 缩小了，[v3](3_v3_pipelining.md) 的流水线才放得下足够多的 stage。
