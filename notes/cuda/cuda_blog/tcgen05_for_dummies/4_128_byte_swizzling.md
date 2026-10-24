# 4. 128-byte global load and swizzling

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[128-byte global load and swizzling](../../../../markdowns/blog/tcgen05_for_dummies.md#128-byte-global-load-and-swizzling)

上一节的 v1 已经能算对，但只有 CuBLAS 的约 17%。这一节把 TMA 的最快维从 16 字节加宽到 128 字节，并启用 128 字节 swizzle。作者不打算把 swizzle 讲完全，细节请看其他文章。本节在 2026-08-04 更新过，以更正对 TMA swizzle 的描述。

## 4.1 Swizzling 是做什么的

Swizzling 用来避免 shared memory 的 bank conflict：当访问按某种模式进行时，把数据分散到 32 个 bank 上。常见做法是用行号和列号做 XOR，使同一行内各列元素的存放位置不同。

作者做过一个 [Bank Conflict Visualizer](https://gau-nernst.github.io/bank-conflict/)。默认展示的是 BF16 下 `ldmatrix` 读取 `8×16B` 的模式。可视化默认通常是普通行主序（一行跨过整个 K），8 行 × 16B 并不连续，这种模式会有 bank conflict。v1 已经改成每个 `8×16B` 连续，那是另一回事，见 4.6。

## 4.2 TMA 里的 swizzle

TMA 的 swizzle 以 **16 字节** 为粒度。`CU_TENSOR_MAP_SWIZZLE_128B` 表示：每 128 字节里有 8 个 16 字节单元，这 8 个单元按行号重新排列。32B / 64B 模式规则相同，只是参与重排的单元更少。

![Swizzling patterns in TMA](https://gau-nernst.github.io/tcgen05/tma_swizzle.webp)

*Some swizzling patterns supported by TMA.*

### 4.2.1 四张 8×8 图在画什么

这四张图是**同一块 8×8 的 16 字节单元**，在四种 swizzle 下被放到哪里。格子上的数字是**数据原来的逻辑坐标**，不是物理坐标。

- 一行有 8 个格子，每个格子 **16 字节**（TMA swizzle 的粒度）。
- 一行宽度 = 8 × 16B = **128 字节**。
- 一共 8 行。`m` 是行号 0–7，`n` 是「第几个 16 字节单元」0–7，不是 BF16 元素下标。
- 颜色按原来的 `n` 上色：同一列逻辑数据颜色相近，重排后颜色会左右移动。
- 格子里写的 `1,3` 表示：现在坐在这个位置上的，是原来第 1 行、第 3 个 16 字节单元。

右边的公式是：逻辑位置 `(m, n)` 的数据，放到物理位置 `(m, n XOR 某数)`。行号不变，只在行内左右对调。下面的 XOR 和取余只为读懂图，代码里不会出现。

`^` 就是 C/C++/Python 里的按位异或，和 XOR 是同一个运算。它对两个整数的每一个二进制位单独比较：**相同得 0，不同得 1**。

```
  3 = 011
^ 1 = 001
─────────
      010  = 2
```

所以 `3 ^ 1 = 2`，`2 ^ 1 = 3`。XOR 同一个数两次会变回原值，因此它适合做「对调」：`n` 和 `n^1` 正好互换。图上 32B 第 1 行把 `1,0` 和 `1,1` 对调，用的就是 `n ^ 1`。

`%` 是取余：整数相除后剩下的数。`7 % 2 = 1`，因为 7 = 2×3 + 1；`5 % 4 = 1`，因为 5 = 4×1 + 1。

图上 8 行，行号 `m` 从 0 到 7：

| 行号 m | m%2（除以 2 的余数） | m%4（除以 4 的余数） | m%8（除以 8 的余数） |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 1 | 1 | 1 |
| 2 | 0 | 2 | 2 |
| 3 | 1 | 3 | 3 |
| 4 | 0 | 0 | 4 |
| 5 | 1 | 1 | 5 |
| 6 | 0 | 2 | 6 |
| 7 | 1 | 3 | 7 |

三种模式并不是拿整个行号去 XOR，而是拿这个余数去 XOR：

- 32B 用 `m%2`：余数只有 0 或 1。偶数行不换，奇数行按「相邻两格一对」对调。
- 64B 用 `m%4`：余数是 0、1、2、3，每 4 行一套对调方式，然后重复。
- 128B 用 `m%8`：余数就是行号本身 0–7，8 行各用各的对调方式。

除数越大，余数的取值越多，一行里参与对调的格子也越多。

| 模式 | 公式 | 拿什么去 XOR | 一行里谁和谁换 |
|---|---|---|---|
| NONE | `[m,n] → [m,n]` | 不用 | 不换 |
| 32B | `[m,n] → [m, n^(m%2)]` | `m%2`（0 或 1） | 每 2 个单元一对：`0↔1, 2↔3, …` |
| 64B | `[m,n] → [m, n^(m%4)]` | `m%4`（0–3） | 每 4 个单元一组内重排 |
| 128B | `[m,n] → [m, n^(m%8)]` | `m%8`（0–7） | 整行 8 个单元一起重排 |

以 32B、第 1 行为例。只看这一行的 8 个格子，从左到右是物理位置 0 到 7。格子里写的 `1,3` 表示「第 1 行、原来第 3 号的那 16 字节」。

没有 swizzle 时，数据和位置一一对应：

```
物理位置:   0     1     2     3     4     5     6     7
格子里是:  1,0   1,1   1,2   1,3   1,4   1,5   1,6   1,7
```

32B 规定相邻两格对调：0 和 1 换，2 和 3 换，4 和 5 换，6 和 7 换。换完之后：

```
物理位置:   0     1     2     3     4     5     6     7
格子里是:  1,1   1,0   1,3   1,2   1,5   1,4   1,7   1,6
```

原来在位置 0 的 `1,0`，现在到了位置 1；原来在位置 1 的 `1,1`，现在到了位置 0。其它三对同样。图上 32B 那一张的第 1 行，从左到右读出来就是上面换完之后那一行。

为什么是这两两对调：第 1 行 `m%2=1`，公式是新列号 = 旧列号 `^ 1`。

- `0^1=1`，`1^1=0`，所以原来的 0 号去位置 1，原来的 1 号去位置 0，0 和 1 互换。
- `2^1=3`，`3^1=2`，所以原来的 2 号去位置 3，原来的 3 号去位置 2，2 和 3 互换。
- 同样：`4^1=5`，`5^1=4`；`6^1=7`，`7^1=6`。

第 0 行 `m%2=0`，`n^0` 还是 `n`，所以第 0 行完全不动。

64B、128B 只是一组里的格子更多：64B 每 4 格一组重排，128B 整行 8 格一起重排。NONE 是对照，8 格都不动。

这四张图画的是 16 字节单元的重排，不是 MMA 怎样按 LBO / SBO 跳转。软件仍然只设置 `CU_TENSOR_MAP_SWIZZLE_128B`，不用自己写 XOR。

这四张图画对了重排，但和 Tensor Map 里编码的逻辑形状并不完全一致。[CUDA 文档](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#table-swizzle-pattern-properties-and-requirements)要求：使用 32B / 64B / 128B swizzle 时，shared memory box 的最快维分别至多是 32 / 64 / 128 字节。文档写的是上限；这份实现取满，才和 swizzle 宽度对齐。另一方面，用来做 swizzle 的「行号」不论哪种模式，都是每 128 字节才加 1（覆盖全部 32 个 bank）。按物理上的 2D tile 画出来，如下图：

![Swizzling patterns in shared memory](https://gau-nernst.github.io/tcgen05/tma_swizzle_smem.webp)

*Shared memory physical layout with various swizzling modes.*

要核对此处用的是哪种排列，可以：启用 swizzle 做 TMA load，再禁用 swizzle 做 TMA store，然后检查写回结果。作者没有把这段验证代码放进正文。

## 4.3 `tcgen05.mma` 怎样读 swizzle 过的 shared memory

shared memory descriptor 的 [bit 61–63](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-shared-memory-descriptor) 编码 swizzle 模式。具体布局仍要看 [Canonical layouts](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-canonical-layouts)：

| Swizzle | 无 swizzle 时的 canonical layout | 对上一列的 layout 再做 swizzle |
|---|---|---|
| None | `((8,m),(16B,2k)):((1×16B,SBO),(1,LBO))` | `Swizzle<0, 4, 3>` |
| 32B | `((8,m),(16B,2k)):((2×16B,SBO),(1,16B))` | `Swizzle<1, 4, 3>` |
| 64B | `((8,m),(16B,2k)):((4×16B,SBO),(1,16B))` | `Swizzle<2, 4, 3>` |
| 128B | `((8,m),(16B,2k)):((8×16B,SBO),(1,16B))` | `Swizzle<3, 4, 3>` |

作者对 CuTe layout 并不熟，只解释了能直接用到的部分：

- 冒号前是形状，冒号后是 stride。
- `((8,m),(16B,2k))` 可以看成大块 `[8*m, 16B*2k]`，里面是许多 `[8, 16B]`，也就是上一节的 Core Matrix。
- `SWIZZLE_NONE` 时，维 `8` 的 stride 是 `16B`：每个 `8×16B` 必须连续。这就是 v1。
- `SWIZZLE_32B` 时这个 stride 变成 `2×16B`，说明物理布局里出现了 32 字节宽的块；64B / 128B 同理。

作者的结论：无 swizzle 时，每个 `8×16B` 必须连续；32B swizzle 时，每个 `8×32B` 必须连续，其中的 16 字节单元在块内重排。64B / 128B 对应的连续块是 `8×64B` / `8×128B`。128B swizzle 对应的连续单位是 `8×128B`。

![tcgen05 swizzle](https://gau-nernst.github.io/tcgen05/tcgen05_swizzle.svg)

*My understanding of the required shared memory layout for tcgen05 when swizzling is used. Both before and after swizzling are shown for ease of visualization.*

图中没有画出 128B 模式，因为格子过多。规则相同，只是连续块更宽。这也符合 TMA 的限制：文档把最快维写成至多 128 字节，这份实现取满，才能用 `SWIZZLE_128B`。

## 4.4 代码改动

改动集中在三处：Tensor Map、发出 TMA 时的坐标，以及 MMA 的 descriptor 和 shared memory 地址。

### 4.4.1 Tensor Map：最快维从 8 个 BF16 改成 64 个

v1 的最快维是 8 个 BF16 = 16 字节。现在改成 64 个 BF16 = 128 字节，并启用 `CU_TENSOR_MAP_SWIZZLE_128B`。

```diff
  // 2D TMA
- uint64_t globalDim[rank] = {8, M};
- uint32_t boxDim[rank]    = {8, BLOCK_M};
+ uint64_t globalDim[rank] = {64, M};
+ uint32_t boxDim[rank]    = {64, BLOCK_M};

  // 3D TMA
- uint64_t globalDim[rank]       = {8, M, K/8};
- uint64_t globalStrides[rank-1] = {K * sizeof(nv_bfloat16), 16};
- uint32_t boxDim[rank]          = {8, BLOCK_M, BLOCK_K/8};
+ uint64_t globalDim[rank]       = {64, M, K/64};
+ uint64_t globalStrides[rank-1] = {K * sizeof(nv_bfloat16), 128};
+ uint32_t boxDim[rank]          = {64, BLOCK_M, BLOCK_K/64};

- CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE
+ CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B
```

`globalStrides[0]` 仍是一行的字节数，没有变。

### 4.4.2 发出 TMA：按 128 字节切片计数

布局已经编进 Tensor Map，kernel 里只改偏移和循环次数。2D 时每次拷贝一块 `[BLOCK_M, 128B]`。这里的 `64` 是 64 个 BF16 元素（= 128 字节），和 Tensor Map 的最快维一致；`BLOCK_M * 128` 和 stride `128` 才是字节。3D 时 K 坐标从 `off_k / 8` 改成 `off_k / 64`。

```diff
- tma_3d_gmem2smem(..., 0, off_m, off_k / 8, ...);
+ tma_3d_gmem2smem(..., 0, off_m, off_k / 64, ...);

- for (int k = 0; k < BLOCK_K / 8; k++)
-   tma_2d_gmem2smem(A_smem + k * BLOCK_M * 16, ..., off_k = ... + k * 8, ...);
+ for (int k = 0; k < BLOCK_K / 64; k++)
+   tma_2d_gmem2smem(A_smem + k * BLOCK_M * 128, ..., off_k = ... + k * 64, ...);
```

### 4.4.3 MMA descriptor：不再填 LBO，SBO 变成 `8×128`

`(2ULL << 61)` 表示 128 字节 swizzle。启用 swizzle 之后，PTX 假定 LBO 为 1，作者没有再解释这个 1 在 swizzle 下表示什么。

```cpp
auto make_desc = [](int addr) -> uint64_t {
  const int SBO = 8 * 128;  // 一个 8×128B 块的大小
  return desc_encode(addr) | (desc_encode(SBO) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
};
```

选择地址的方式也要跟着改。数据已经按 128 字节块重排，不能再按 v1 那样每次加上 `BLOCK_M * 32`。作者用 64B swizzle 画了示意图（128B 模式的格子过多，没有画出）：

![MMA swizzle](https://gau-nernst.github.io/tcgen05/mma_swizzle.svg)

*Visualization of MMA tiles in shared memory when 64-byte swizzling is used. 实际的 `BLOCK_M` 和 `MMA_M` 应为 128，图中缩成 32，以便画在一页里。*

一次 `tcgen05.mma` 要读很多行，descriptor 却只能填一个 shared memory 地址。128B swizzle 把第 1 行及以后的 16 字节单元换了位置，按每一行的物理地址去填会很难算。

作者只填**第 0 行**上这块 tile 的起点。第 0 行 `m%8=0`，XOR 0，格子还按列号顺序排着。下一小块在 K 上前进 32 字节，第 0 行的起点就加 32。图上的 “1st address” 是第一块的第 0 行起点，“2nd address” 是下一块的第 0 行起点。bit 61–63 已经写成 128B swizzle，其余行由硬件按同一套约定去读。作者对过结果，这样填是对的。

循环因此变成两层。源码注释里的 `(BLOCK_M, 64)` tile 就是这块 64 个 BF16 = 128 字节。外层按 64 个元素推进，`BLOCK_K / 64` 是块数；内层 `64 / MMA_K = 4` 次，每次加 32 字节，正好填满一块 128 字节。循环里的 `64` 都是元素，`128` 和 `32` 都是字节。加的是第 0 行上的普通偏移，代码里仍然没有手写 XOR。

```cpp
tcgen05_mma_f16(taddr, make_desc(A_smem), make_desc(B_smem), i_desc, iter_k);
for (int k2 = 1; k2 < 64 / MMA_K; k2++) {  // 64 = BF16 元素，MMA_K = 16 个元素
  tcgen05_mma_f16(taddr, make_desc(A_smem + k2 * 32), make_desc(B_smem + k2 * 32), i_desc, 1);  // 32 = 字节
}
for (int k1 = 1; k1 < BLOCK_K / 64; k1++)  // 64 = 元素
  for (int k2 = 0; k2 < 64 / MMA_K; k2++) {
    tcgen05_mma_f16(
      taddr,
      make_desc(A_smem + k1 * BLOCK_M * 128 + k2 * 32),  // 128、32 = 字节
      make_desc(B_smem + k1 * BLOCK_N * 128 + k2 * 32),
      i_desc, 1);
  }
```

完整代码：[matmul_v2.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v2.cu)。

## 4.5 这一版有多快

`M = N = K = 4096`：

| Kernel | TFLOPS |
|---|---|
| CuBLAS | 1506.74 |
| v1a（2D 16B TMA） | 254.62 |
| v1b（3D 16B TMA） | 252.81 |
| v2a（2D 128B TMA） | 681.20 |
| v2b（3D 128B TMA） | 695.43 |

相对 v1 大约 2.7 倍，达到 CuBLAS 的 46%，此时还没有做 pipeline。3D 略快于 2D，这与 v1 中 3D 更慢的情况相反。

## 4.6 两个备注

**不必在软件里自己计算 swizzle。** 代码里没有手写 XOR。只做了两件事：在 Tensor Map 里设置 `CU_TENSOR_MAP_SWIZZLE_128B`，把 descriptor 的 bit 61–63 设为 2。只要 TMA 和 `tcgen05.mma` 使用同一套约定，即使硬件上的具体排列有变化，这段代码仍然正确。作者认为 128B swizzle 更接近「必须使用 128 字节宽的 tile」：要把这么宽的块交给 `tcgen05.mma`，就必须启用 128B swizzle。

**加速不一定来自消除 bank conflict。** 4.1 可视化默认是普通行主序，8 行 × 16B 并不连续，会撞 bank；v1 已经改成每个 `8×16B` 连续，正好覆盖 32 个 bank。如果假定一次读取一个 `8×16B`，v1 也不应出现 bank conflict。这只是假设 `tcgen05.mma` 的访问和 `ldmatrix.x4` 一样；PTX 没有保证，也没有 ncu 数据（Modal 不提供 ncu）。作者倾向的另一种解释是：TMA 最快维更宽时，global memory 加载更快。v1 和 v2 的 3D TMA 整体形状都是 `[BLOCK_M, BLOCK_K]`，只有最快维不同，v2 却快很多。这个对比有说服力，但仍是猜测，没有 profiler 证据。

## 4.7 读完应能回答的问题

1. 这一节把连续单位从 `8×16B` 换成 `8×128B`，并启用 `SWIZZLE_128B`。
2. TMA swizzle 以 16 字节为单元，按行号重排。文档把最快维写成至多 32/64/128 字节，这份实现取满。
3. Descriptor 的 bit 61–63 告诉 MMA 使用哪种 swizzle；启用 128B 后只填 SBO=`8×128`，不再填 LBO。
4. 选择地址时，先按 128 字节大块推进，再在块内每 32 字节做一次 MMA。循环里的 `64` 是 BF16 元素，`128` / `32` 是字节。
5. 软件不用自己做 XOR，只要 TMA 和 MMA 的约定一致即可。
6. v2 约 690 TFLOPS，是 v1 的 2.7 倍、CuBLAS 的 46%。作者倾向加速来自更宽的 TMA，而不是消除 bank conflict；没有 profiler 证据。

一句话：**把 TMA 最快维加宽到 128 字节，并让 MMA 按同一套 128B swizzle 去读；连续单位变成 `8×128B`，相对 CuBLAS 的比例从约 17% 提高到约 46%。**
