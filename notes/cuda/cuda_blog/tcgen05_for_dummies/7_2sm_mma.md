# 7. 2-SM MMA

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[2-SM MMA](../../../../markdowns/blog/tcgen05_for_dummies.md#2-sm-mma)
>
> 代码：[matmul_v5.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v5.cu)

v4 在一个 threadblock 里把 TMA 和 MMA 拆开，成绩是 1208.83 TFLOPS。这一节再把**两个 threadblock** 配成一对，让它们的 Tensor Core 一起算一块更大的 MMA。CTA 就是 threadblock。PTX 里，一对中的另一个叫 **Peer CTA**。

v5 的启动参数是 `BLOCK_N=256`、`BLOCK_K=64`、`CTA_GROUP=2`、`NUM_STAGES=7`。`BLOCK_M` 仍是 128。成绩 1302.29 TFLOPS，比 v4 高约 8%，约是 CuBLAS 的 86%。

## 7.1 一对 CTA 各拿一半数据

![2SM MMA](https://gau-nernst.github.io/tcgen05/2sm_mma.svg)

*Data organization in 2-SM MMA. A0, B0, C0 stay on CTA0, while A1, B1, C1 stay on CTA1.*

这张图是一次矩阵乘的形状：左边是 A，上边是 B，右边大块是它们的乘积 C。竖方向是 M（行），横方向是 N（列）。A 的宽度、B 的高度是 K。深色是 CTA0 保存的，浅色是 CTA1 保存的。

| 图上的块 | 怎么切 | 谁保存 |
|---|---|---|
| A0、A1 | 沿 M 分成上下两块。每块高 `BM`，两块合起来 `MMA_M = BM × 2` | CTA0 存 A0，CTA1 存 A1 |
| B0、B1 | 沿 N 分成左右两块。每块宽 `BN / 2`，两块合起来 `MMA_N = BN` | CTA0 存 B0，CTA1 存 B1 |
| C0、C1 | 沿 M 分成上下两块，和 A 对齐。每块的宽度是整段 `BN` | CTA0 写出 C0，CTA1 写出 C1 |

B 旁边的 `BK = 32B` 只画了 K 方向的一小步。bf16 下 32 字节是 16 个元素，正好一条 `tcgen05.mma` 的 K。kernel 里的 `BLOCK_K = 64` 个元素要走多步，图上没有把它们叠开。

乘的方式是：

- C0 的左半 = A0 × B0，右半 = A0 × B1。所以整块 C0 = A0 × \[B0 B1\]。
- C1 的左半 = A1 × B0，右半 = A1 × B1。所以整块 C1 = A1 × \[B0 B1\]。

CTA0 手里已有 A0 和 B0，算 C0 的右半需要 B1。CTA1 手里已有 A1 和 B1，算 C1 的左半需要 B0。

这两次跨 CTA 读取不是线程自己发 load。每个 CTA 用 TMA 把半块 B 写进**自己的** shared memory，A、B 在两个 CTA 上放在相同偏移。只有 CTA0 发 `.cta_group::2` 的 MMA，descriptor 里只填 CTA0 本地的 A 地址和 B 地址。硬件按这个偏移，到 CTA1 的 shared memory 取另一半。CTA1 不发 MMA，也不写对方的地址。K 循环里仍是每 32 字节一条 `tcgen05.mma`。具体指令在 7.6。

套上 v5 的数：`BM = 128` 行，`BN = 256` 列。A0、A1 各 128 行；B0、B1 各 128 列；C0、C1 各是 128 行 × 256 列。

1-SM 是 v4 的一个 CTA。2-SM 是 v5 的一对 CTA。`BLOCK_K` 两边都是 64。

| | 1-SM（v4） | 2-SM（v5） |
|---|---|---|
| CTA 数 | 1 | 2，配成一对 |
| `BLOCK_M` | 128 | 128 |
| `MMA_M` | 128（上限也是 128） | 256（上限 256）。每个 CTA 仍负责 128 行 |
| `BLOCK_N` / `MMA_N` | 128（`MMA_N` 上限是 256） | 256（上限仍是 256） |
| 每个 CTA 的 A | `(128, 64)`，整块 | `(128, 64)`，沿 M 各拿 128 行。两个 CTA 合起来 `(256, 64)` |
| 每个 CTA 的 B | `(128, 64)`，整块放进 shared memory | `(128, 64)`，只放 `BLOCK_N` 的一半。两个 CTA 合起来 `(256, 64)` |
| 每个 CTA 写出的 C | `(128, 128)` | `(128, 256)`。两个 CTA 合起来 `(256, 256)` |
| 一次 MMA 的输出 | `(128, 128)` | 一对 CTA 合起来 `(256, 256)` |

按 v5 的形状，一对 CTA 合在一起是一块 `(MMA_M, MMA_N) = (256, 256)` 的输出。A 沿 M 切开，B 沿 N 切开，C 沿 M 切开。每个 CTA 写出的列数仍是完整的 `BLOCK_N`。A 的行范围由各自的 `bid_m` 决定，B 的列起点再加 `cta_rank * 128`，算法见 7.2。

这张图不在 PTX 文档里。作者说同一套数据划分可以在 [Modular 的 Blackwell 系列](https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-3-the-optimizations-behind-85-of-sota-performance) 和 [Colfax 的 cluster 教程](https://research.colfax-intl.com/cutlass-tutorial-gemm-with-thread-block-clusters-on-nvidia-blackwell-gpus/) 里看到。作者自己的猜测是：算 C0 只需要 A0，算 C1 只需要 A1；B 则要从本 CTA 读一半，再从 Peer CTA 的 shared memory 读另一半。这和上面的乘法一致。descriptor 只填本地地址、硬件按同一偏移去对侧取数，见 7.5 和 7.6。

## 7.2 让硬件配成的那一对，正好是图上的 A0/A1、B0/B1

这一节只回答一个问题：图上的 CTA0、CTA1 在启动 kernel 时是哪两个 block，它们各自算矩阵的哪一块。

`bid` 是 `blockIdx.x`。`bid_m` 是这块输出在 M 方向的第几块，行起点是 `off_m = bid_m * 128`；`bid_n` 是在 N 方向的第几块。`cta_rank` 是这个 block 在一对里的编号，0 或 1。

硬件不会按 `bid_m` 去配对。`__cluster_dims__(2, 1, 1)` 只把**相邻的两个 block**（`blockIdx` 为 0 和 1、2 和 3、……）配成一对。所以块编号必须改成：这两个相邻 block 落在相邻两块 M、同一块 N 上。配对之后，每个 block 再用 `%cluster_ctarank` 知道自己是 0 还是 1，从而决定 B 从哪一列开始装。A 的行范围不用这个 0/1，因为两个 block 的 `bid_m` 已经差 1。

两个 SM 要一起算，kernel 得用 [threadblock cluster](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters) 启动。v5 的 cluster 形状是 `(2, 1, 1)`。

```cpp
__global__
__cluster_dims__(2, 1, 1)
__launch_bounds__(TB_SIZE)
void kernel(...) {
  int cta_rank;
  asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));
}
```

上面的 `mov` 把一个特殊寄存器抄进普通变量 `cta_rank`。`%cluster_ctarank` 和 `threadIdx`（`%tid`）、`blockIdx`（`%ctaid`）是同一类：硬件直接提供，不是从 global memory 或 shared memory 加载的矩阵数据。它只回答一件事：这个 block 在自己那一对里是 0 还是 1。

v4 没有 cluster，用不到这个寄存器。v4 的块编号来自 `blockIdx`，A、B 仍然由 TMA 从 global memory 拷进 shared memory。v5 的 A、B 也是这条路；多出来的只是这个 0/1 编号，用来决定 B 从哪一列开始装。

作者的经验是：2-CTA 时硬件把相邻两个 block 配成一对，所以 `blockIdx.x % 2` 往往等于 `%cluster_ctarank`。v5 没有用这个余数，而是读 `%cluster_ctarank`。cluster 可以更大，这里只用 2，因为 2-SM MMA 只要两个 CTA。

输出块的编号也要改。一对 CTA 必须落在**相邻两块 M、同一块 N** 上（每块 M 是 128 行，不是矩阵的第 0、1 行），`.cta_group::2` 才和上面的数据划分一致。

```cpp
constexpr int GROUP_M = 2;
const int bid_m = bid / (grid_n * GROUP_M) * GROUP_M + (bid % GROUP_M);
const int bid_n = (bid / GROUP_M) % grid_n;
```

设 `grid_n = 4`。`bid = 0` 和 `bid = 1` 被硬件配成一对：

| bid | `bid_m` | `bid_n` |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 2 | 0 | 1 |
| 3 | 1 | 1 |

`bid` 0 和 1 算的是 M 方向第 0、1 块、N 方向第 0 块。相邻两个 `bid` 正好是一个 cluster。作者注明这不是唯一的排法，只是和 `.cta_group::2` 沿 M 配对的这一种。

B 的全局列号在 cluster 内部再错开半块：

```cpp
off_n + cta_rank * (BLOCK_N / CTA_GROUP)   // 0 号 CTA 从 off_n 开始，1 号再往后 128 列
```

A 不用在 cluster 内再加偏移。两个 CTA 的 `bid_m` 已经差 1，各自的 `off_m` 就是各自那 128 行。

## 7.3 只有 CTA0 发 MMA

![2SM sync](https://gau-nernst.github.io/tcgen05/2sm_sync.svg)

*Synchronization pattern in 2-SM MMA design. Only CTA0 issues MMA. TMA waiting for MMA via MMA mbarrier is not shown for brevity.*

warp 的分工还是 v4 那套：warp 0 发 TMA，warp 1 发 MMA。区别是 MMA 循环多了一个条件，只有 `cta_rank == 0` 才进去。CTA1 的 warp 1 不发 `tcgen05.mma`。

图上画了两件事：

1. 两个 CTA 的 TMA 都把「拷贝完成」报到 **CTA0 的 TMA mbarrier**。CTA0 的 MMA 只等自己本地的 barrier，就能同时等到两边的数据。
2. CTA0 的 MMA 结束时，用 multicast 通知**两个 CTA** 的 mainloop mbarrier。图里没画出来的还有一件：每个 stage 的 MMA mbarrier 也同样 multicast。CTA1 的 TMA warp 等的就是自己本地的 MMA mbarrier，这样它才知道这块 buffer 可以覆盖。

## 7.4 两边的 TMA 报到 CTA0

每个 CTA 仍把数据写进**自己的** shared memory。改的是汇报对象。

```cpp
// 清掉 shared memory 地址里表示「哪个 CTA」的那一位，使地址落在 CTA0
// https://github.com/NVIDIA/cutlass/blob/v4.3.1/include/cute/arch/copy_sm100_tma.hpp#L113-L115
const int mbar_addr = (tma_mbar_addr + stage_id * 8) & 0xFEFFFFFF;

asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
             :: "r"(mbar_addr), "r"(A_size + B_size) : "memory");
```

`.shared::cta` 改成 `.shared::cluster`，这条 arrive 可以作用到 cluster 里另一个 CTA 的 shared memory。`0xFEFFFFFF` 是作者从 CUTLASS 抄来的掩码，用来得到 CTA0 上的那个 barrier。按文档，跨 CTA 映射地址应该用 [`mapa`](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-mapa)。作者没有改用 `mapa`。

TMA 指令本身也要带 `CTA_GROUP`。源码里是 `tma_3d_g2s<CTA_GROUP>(..., mbar_addr)`。`.cta_group::2` 允许 `mbar_addr` 和拷贝目的地不在同一个 CTA 的 shared memory，这样 CTA1 的 TMA 才能把 `complete_tx` 打到 CTA0 的 barrier。只改 arrive、不改 TMA 指令不够。

TMA mbarrier 的到达计数从 1 改成 `CTA_GROUP`（这里是 2）。两个 CTA 各 arrive 一次，字节数各是自己的 `A_size + B_size`。B 的大小已经是半块：`(BLOCK_N / 2) * BLOCK_K * sizeof(nv_bfloat16)`。Host 侧编码 B 的 Tensor Map 时，`boxDim` 的高度同样是 `BLOCK_N / 2`：`init_tmap_3d_128B(..., BLOCK_N / CTA_GROUP, BLOCK_K)`。

每个 stage 的 shared memory 因此仍是 32 KiB：A 是 `128 * 64 * 2` 字节，半块 B 也是这么多。7 个 stage 共 224 KiB，和 v4 的预算一样。v4 的 `BLOCK_N` 是 128 且 B 是整块；v5 的 `BLOCK_N` 是 256，每个 CTA 只存一半 B。

## 7.5 完成信号按同一个偏移送到两个 CTA

CTA0 发完一个 stage 的 MMA 后，要让两个 CTA 的 TMA 都知道这块 buffer 可以复用。一条 commit 带上 mask，一次送到多个 CTA。这就是 multicast。

```cpp
constexpr int16_t cta_mask = (1 << 2) - 1;  // 二进制 0b11，两个 CTA 都接收
asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
             :: "r"(mma_mbar_addr + stage_id * 8), "h"(cta_mask) : "memory");
```

K 循环结束后的那条 mainloop commit 同样带这个 mask。两个 CTA 的 epilogue 都等自己本地的 `mainloop_mbar`。

指令里只写了一个 shared memory 地址。[PTX 对 `.cta_group::2` 的说明](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen-async-sync-operations-commit) 是：信号送到每个目标 CTA 的 shared memory 里、**和 `mbar` 相同的偏移**。

因此两个 CTA 的 shared memory 布局必须一样。CTA1 的 TMA mbarrier 虽然没有人等，这块内存也不能挪去装别的东西。挪了之后，别的对象的偏移会变，multicast 会写到错误的位置。作者对硬件的理解是：它按 `cta_mask` 逐个 CTA 改地址里的那一位（或者只看地址的低位）。笔记只把「同一偏移」当作写代码时要遵守的规则。

## 7.6 发 MMA 时仍然只填本 CTA 的地址

2-SM 写在指令的 `.cta_group::2` 上。instruction descriptor 里的 M 改成 `MMA_M = BLOCK_M * 2 = 256`，N 用 `BLOCK_N`。

shared memory descriptor 仍然只有一个地址，`tcgen05.mma` 也仍然只收一个 A descriptor 和一个 B descriptor。没有地方把「CTA0 的半块」和「CTA1 的半块」各填一个地址。

作者试过两种猜想，都是错的：把 B 在两个 CTA 上各放一份完整的；或者在 descriptor 里填 Peer CTA 的地址。后者做不到，因为 descriptor 只保留 shared memory 地址的低 18 位，装不下「这是另一个 CTA」的信息。

GPU-MODE Discord 上的 `firadeoclus` 确认：descriptor 填**本 CTA** 的 A、B 地址即可，硬件会到另一个 CTA 里**相同偏移**处去取数。这和上一节 commit 的「同一偏移」是同一条约定，所以两个 CTA 的 A/B buffer 也必须排在同样的位置。

v5 的 `compute()` 因此和 v4 几乎一样，只改了三处：指令模板参数换成 `CTA_GROUP`，B 的块间步长从 `BLOCK_N * 128` 改成 `(BLOCK_N / CTA_GROUP) * 128`，commit 加上 multicast。代码注释写的是：填本地地址，硬件会到两个 CTA 上去取。

## 7.7 同一条 kernel 里，其它 `tcgen05` 也要改成 `::2`

作者写的规则是：一个 kernel 里的 `tcgen05` 要么全是 `.cta_group::1`，要么全是 `.cta_group::2`。v5 里 `tcgen05.alloc`、`tcgen05.mma`、`tcgen05.commit`、`tcgen05.dealloc` 都带 `CTA_GROUP`。`alloc` 两个 CTA 都要执行，列数是 `BLOCK_N`（256）。

epilogue 读 Tensor memory 用的是 PTX 的 [Layout A](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-a)。v1–v4 是 Layout D，行号只有 `warp_id * 32`。`.cta_group::2` 下这条 `ld` 看到的行空间是 256，不是单 CTA 的 128。所以行号要加上自己那一半：CTA0 是 0–127，CTA1 是 128–255。`<< 16` 是 tmem 地址里的行字段：

```cpp
const int addr = taddr + ((cta_rank * 128 + warp_id * 32) << 16) + (n * 8);
```

每个线程仍写出 16 字节，访存方式没有改。

cluster 范围内的 `__syncthreads()` 是一对指令：`barrier.cluster.arrive.release.aligned` 和 `barrier.cluster.wait.acquire.aligned`。v5 在 mbarrier 和 Tensor memory 初始化之后用了这一对，然后才读 `tmem` 地址。释放 Tensor memory 之前，作者没有再用 cluster barrier，只在本 CTA 内做了 `__syncthreads()`。正确性检查通过了，但另一个 CTA 可能还在读这块 Tensor memory。这是一个竞态。

## 7.8 成绩

`M = N = K = 4096`：

| Kernel | TFLOPS | 相对 CuBLAS |
|---|---|---|
| CuBLAS（PyTorch 2.9.1 + CUDA 13） | 1506.74 | 100% |
| v4（warp specialization） | 1208.83 | 80% |
| v5（2-SM MMA） | 1302.29 | 86% |

`(1302.29 - 1208.83) / 1208.83 ≈ 8%`。作者认为这个提升偏小。和前面几版一样，对比的两个 kernel 启动参数不一样：`BLOCK_N` 从 128 改成 256，并加上了 2-CTA cluster。文章没有单独测「tile 不变、只加 2-SM」。

## 7.9 容易出错的地方

1. **两个 CTA 的 shared memory 布局不一致。** multicast 和 2-SM MMA 都按同一偏移找对象。CTA1 上暂时用不到的 TMA mbarrier 也不能挪作他用。
2. **只有一边 arrive，或者到达计数仍是 1。** TMA barrier 的计数是 2，两个 CTA 都要向 CTA0 的那个地址 arrive。少一边，CTA0 的 MMA 会一直等。
3. **CTA1 也发 MMA。** v5 里发 MMA 的条件是 `cta_rank == 0`。两个 CTA 各发一遍，会各算各的。
4. **`bid_m` 仍按 v4 那样先沿 N 排。** 相邻的两个 block 就不会落在同一块 N、相邻两块 M 上。
5. **kernel 里混用 `.cta_group::1` 和 `.cta_group::2`。** `alloc`、`mma`、`commit`、`dealloc` 要一起改。
6. **释放 Tensor memory 之前没有和 Peer CTA 汇合。** 作者的 v5 就是这样，检查能过，竞态还在。

## 7.10 读完本节应能回答的问题

1. 2-SM MMA 多了什么？两个 CTA 合成一对，`MMA_M` 从 128 变成 256。每个 CTA 的 A 仍是 128 行，B 只存 `BLOCK_N` 的一半，C 各写出自己那 128 行。
2. cluster 怎么配对？`__cluster_dims__(2, 1, 1)`，再用 `GROUP_M = 2` 把相邻 block 排到相邻两块 M、同一块 N。
3. 谁发 MMA？只有 CTA0 发 `.cta_group::2` 的 MMA。两个 CTA 都发 TMA，并且都报到 CTA0 的 TMA mbarrier。
4. 为什么掩码是 `& 0xFEFFFFFF`？作者用它把 barrier 地址固定到 CTA0。文档上的指令是 `mapa`，这段代码没有用。
5. descriptor 为什么还是只填一个本地地址？一条 MMA 只有一个 A 地址和一个 B 地址。硬件到 Peer CTA 的同一偏移去取另一半。
6. 8% 是什么？v5 相对 v4 的实测差距。`BLOCK_N` 同时从 128 改成了 256。

**一句话：两个 CTA 沿 M 配成一对，各存自己的 128 行 A 和半块 B；只有 CTA0 发 `.cta_group::2` 的 MMA，descriptor 填本地地址，硬件按同一 shared memory 偏移读取另一个 CTA。两边的 TMA 报到 CTA0，CTA0 再用 multicast 把 MMA 完成送回两个 CTA。**
