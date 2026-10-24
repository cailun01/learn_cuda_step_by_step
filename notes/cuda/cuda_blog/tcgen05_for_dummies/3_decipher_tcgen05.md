# 3. Decipher tcgen05

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Decipher tcgen05](../../../../markdowns/blog/tcgen05_for_dummies.md#decipher-tcgen05)

本文面向还不了解 `tcgen05.mma` 的读者。到上一篇为止，数据已经能安全到达 shared memory。这一节补上：**怎样用 Blackwell 的 Tensor Core 做矩阵乘，以及结果怎样写回。**

完整顺序是：

```
分配 Tensor memory
    → 发出 TMA，按硬件要求的布局拷贝 A/B
    → mbarrier_wait，等到这次 TMA 完成
    → tcgen05.fence::after_thread_sync
    → tcgen05.mma，把结果累加到 Tensor memory
    → tcgen05.commit + mbarrier，等待 MMA 完成
    → tcgen05.ld 读到寄存器，tcgen05.wait::ld 等到这次 ld 完成，再写回
    → 释放 Tensor memory
```

发出 TMA 之后不能直接发 `mma`。`mbarrier_wait` 等到拷贝完成；源码里在 `wait` 和 `mma` 之间还有一条 `tcgen05.fence::after_thread_sync`。第 2 篇说过这条 fence，这里不展开。

作者第一次把这条流程写对时，速度只有 CuBLAS 的约 17%。这一节的目标是正确，不是最快。真正难懂的不是指令的完整字符串，而是 **A/B 在 shared memory 里必须按 `8×16B` 连续排列**，以及 LBO / SBO 如何描述这个排列。

## 3.1 `tcgen05.mma` 是什么

`tcgen05` 是 Blackwell（`sm100`）上给 Tensor Core 用的一组 PTX 指令。其中 `tcgen05.mma` 做一次矩阵乘加：

```
D = A @ B
```
`enable-input-d` 非 0 时，加上这一格里已有的累加器：
```
D = A @ B + D
```
和前两代的差别：

| 代 | 指令 | A/B 从哪里读 | 累加器写到哪里 | 单 CTA 最大 BF16 形状 |
|---|---|---|---|---|
| Ampere | `mma` | 寄存器 | 寄存器 | `m16n8k16` |
| Hopper | `wgmma.mma_async` | shared memory | 寄存器 | `m64n256k16` |
| Blackwell | `tcgen05.mma` | shared memory | **Tensor memory** | `m128n256k16` |

这一节的 A 和 B 都从 shared memory 读。硬件也允许把 A 放在 Tensor memory，这里的 kernel 不用。

对读者最重要的三件事：

1. A/B 不用再读进寄存器，也就不再需要 `ldmatrix`。
2. 累加器不再放在寄存器里，而放在 Blackwell 新增的 **Tensor memory**。
3. `MMA_K` 仍是 32 字节（BF16 时是 `k16`），`M` 和 `N` 明显变大。一次指令完成的计算更多，更不容易被访存限制。

作者把 `BLOCK_M` 固定为 128，`BLOCK_N` 最大取到 256，不再把输出 tile 切成更小的 MMA 块。

## 3.2 Tensor memory

Tensor memory 是 Blackwell 上专门给 MMA 累加器用的一块存储，容量是 `128` 行 × `512` 列，每个元素 32 bit，正好存放 FP32 或 INT32。

使用规则：

- **分配**（`tcgen05.alloc`）：按列分配。128 行总是整行一起分配。输出 tile 是 `[BLOCK_M, BLOCK_N]` 且 `BLOCK_M ≤ 128`，所以分配 `BLOCK_N` 列。
- **释放**（`tcgen05.dealloc`）：kernel 结束前必须自己释放，不会自动释放。
- 分配和释放都必须由 **恰好一个 warp** 发出，而且 32 个 lane 都要参加（`.sync.aligned`）。不能只让 `tid == 0` 发，也不是 warp 越多越好。
- `tcgen05.alloc` 把起始地址写进 `tmem_addr`。作者在整个 kernel 里只分配一次（开头分配 `BLOCK_N` 列，主循环一直用这一块，结束前再 `dealloc`），这时读到的值几乎总是 0。代码仍从 `tmem_addr[0]` 读取，不要把 0 写死。同一次 kernel 里如果连续分配多块，返回值就可能不是 0。
- 相关访存指令：`tcgen05.ld`（从 Tensor memory 读到寄存器，epilogue 使用）、`tcgen05.st`、`tcgen05.cp`。

和 `mbarrier` 初始化放在一起时：warp 0 的 lane 0 初始化 `mbarrier`，另一个 warp 分配 Tensor memory，然后 `__syncthreads()`，让整个 CTA 都看见已初始化的 `mbarrier` 和已分配的 Tensor memory。

## 3.3 指令格式

PTX 文档里的指令格式是：

```
tcgen05.mma.cta_group.kind   [d-tmem], a-desc, b-desc, idesc, enable-input-d
```

文章正文只调用了 `tcgen05_mma_f16`，没有给出定义。定义在配套代码里，和 CUTLASS 的写法一致：

```cpp
// https://github.com/NVIDIA/cutlass/blob/v4.3.1/include/cute/arch/mma_sm100_umma.hpp#L86
template <int CTA_GROUP = 1>
__device__ inline
void tcgen05_mma_f16(int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc, int enable_input_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "setp.ne.b32 p, %4, 0;\n\t"
    "tcgen05.mma.cta_group::%5.kind::f16 [%0], %1, %2, %3, p;\n\t"
    "}"
    :: "r"(taddr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(enable_input_d), "n"(CTA_GROUP)
  );
}
```

五个参数就是格式里的五个位置：

| 参数 | 对应 | 作用 |
|---|---|---|
| `taddr` | `[d-tmem]` | Tensor memory 累加器地址。只 `alloc` 一次时，从 `tmem_addr[0]` 读到的值几乎总是 0 |
| `a_desc` / `b_desc` | `a-desc` / `b-desc` | 64-bit shared memory descriptor，描述 A/B 的排列和字节偏移 |
| `i_desc` | `idesc` | 32-bit，编码数据类型和 MMA 形状 |
| `enable_input_d` | `enable-input-d` | 0 表示 `D=A@B`，非 0 表示 `D=A@B+D`，加上这一格里已有的累加器。`setp.ne` 把它变成谓词 `p` |
| `CTA_GROUP` | `cta_group` | 模板参数，默认 1，表示单 CTA；后面 2-SM 会改成 2 |

`kind::f16` 写死在这条 wrapper 里，表示走 FP16/BF16 路径。文档里的 `disable-output-lane` 和 `scale-input-d` 这里没有用。

`idesc` 按 PTX 表格填 bit。`BLOCK_M = BLOCK_N = 128`、BF16 × BF16 → FP32 时：

```cpp
constexpr uint32_t i_desc = (1U << 4U)   // 累加器 = FP32
                          | (1U << 7U)   // A = BF16
                          | (1U << 10U)  // B = BF16
                          | ((uint32_t)BLOCK_N >> 3U << 17U)  // MMA_N = 128
                          | ((uint32_t)BLOCK_M >> 4U << 24U)  // MMA_M = 128
                          ;
```

主循环里只由 1 个线程发出。同一 `BLOCK_K` 上，先等这次 TMA，再发 fence，然后做一次不累加（或接上前一个 K tile），再沿 K 每 32 字节累加一次。全部发完后 `tcgen05.commit`，用同一份 `mbarrier` 等待 MMA 完成：

```cpp
mbarrier_wait(mbar_addr, phase);     // 等这次 TMA
phase ^= 1;
asm volatile("tcgen05.fence::after_thread_sync;");  // v1 在 wait 和 mma 之间有这条

tcgen05_mma_f16(taddr, make_desc(A_smem, BLOCK_M), make_desc(B_smem, BLOCK_N), i_desc, iter_k);
for (int k = 1; k < BLOCK_K / MMA_K; k++) {
  uint64_t a_desc = make_desc(A_smem + k * BLOCK_M * 32, BLOCK_M);
  uint64_t b_desc = make_desc(B_smem + k * BLOCK_N * 32, BLOCK_N);
  tcgen05_mma_f16(taddr, a_desc, b_desc, i_desc, 1);
}
asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
            :: "r"(mbar_addr) : "memory");
mbarrier_wait(mbar_addr, phase);     // 等这次 MMA
phase ^= 1;
```

K 循环里同一份 `mbarrier` 用两次：一次等 TMA，一次等 MMA，靠 phase 翻转区分。`a_desc` / `b_desc` 里的 LBO、SBO 在下面 3.4 讲。

## 3.4 作者在 LBO / SBO 上走的弯路

### 3.4.1 PTX 的定义为什么难懂

文档里的两个概念：

- **LBO**（Leading dimension byte offset）：*从 8×2 tile 的第一列到第二列的 stride（在把元素宽度统一看成 128-bit 之后的矩阵里）。*
- **SBO**（Stride dimension byte offset）：*从前面 8 行到下一组 8 行的偏移。*

PTX 原文是 *128-bit element type normalized matrix*。这里的 *normalized* 不是数学上的归一化，而是：**不管实际类型是 BF16 还是 TF32，先把每个元素当成 16 字节（128-bit）来数行列。** 这样 8×2 的一列就是 `8×16B`，也就是后文的 Core Matrix；每列 16 字节。两列就是 32 字节，正好是 `MMA_K`。文档同时出现「8×2 tile」「128-bit」「normalized matrix」「8 rows」，却没有先说明这个隐含单位。Hopper 教程又常常直接使用 128 字节 swizzle，对「无 swizzle、K-major」的情况没有直接帮助。所以作者只能先推测。

### 3.4.2 第一次理解：按普通大矩阵的 stride 来算

他把 `[BLOCK_M, BLOCK_K]` 切成许多 `[8, 8]` 的 BF16 小块（每个小块是 8 行 × 16 字节），然后按**行主序的大 tile** 来计算步长：

```
LBO = 16                              // 同一 8 行里，下一列 16 字节
SBO = 8 * BLOCK_K * sizeof(bf16)      // 跳过 8 整行
```

这个直觉很自然：LBO 是沿行方向走到下一列，SBO 是沿列方向走到下一组 8 行。原文图 `smem_desc_v0` 画的就是这个理解。把这两个数写入 descriptor 后运行，**结果是错的**。

错在前提：他以为 shared memory 里仍是一块完整的 `[BLOCK_M, BLOCK_K]`，小块只是逻辑上的切分。硬件要求的不是这种排列。

### 3.4.3 转折：每个 `8×16B` 必须连续

`tcgen05.mma` 有一个隐含单位：**8 行 × 16 字节**。Modular 称之为 Core Matrix（这个名字没有出现在 PTX 文档里）。LBO / SBO 定义里的 “8x2 tile”“128-bit”“8 rows” 都指这个单位。

- 128-bit = 16 字节
- 8×2 tile 的宽度是 32 字节，正好等于 `MMA_K`（BF16 的 `k16`）
- 这个尺寸也和 Ampere 的 `ldmatrix` 相同

Modular 的关键句：

> 每一列 core matrix（8×1）在 shared memory 里必须连续。

每个 `8×16B` 必须占 **连续 128 字节**。于是物理布局要从

```
普通行主序：[BLOCK_M, BLOCK_K] 一整块
```

改成

```
许多个连续切片。一个切片是整列高度、只有 16 字节宽，形状是 [BLOCK_M, 16B]
```

LBO / SBO 所度量的对象变了，按新布局算出的数值才是对的。

### 3.4.4 改对之后

```
LBO = height * 16     // 跳到下一个 16B 切片
SBO = 8 * 16          // 同一切片里，跳到下一个 8×16B（固定 128 字节）
```

| | 错误的理解 | 正确的理解 |
|---|---|---|
| 度量对象 | 整块 `[BLOCK_M, BLOCK_K]` | 已经按 `8×16B` 连续排好的切片 |
| LBO | 同一行里下一个 16B（等于 16） | 下一个切片，要跨过整列高度（`height * 16`） |
| SBO | 跳过 8 整行（包含整个 K） | 同一切片里往下 8 行（固定 128 字节） |

`MMA_K` 永远是 32 字节，所以一次 MMA 要读 **两个** 16B 切片。LBO 告诉 MMA：第二个切片从哪里开始。`MMA_M` 可以小于 `BLOCK_M`，作者为简单起见始终取 `BLOCK_M = MMA_M = 128`。

### 3.4.5 用一个小例子把数字走一遍

先定一组和作者图一致的数：A 是 BF16，`BLOCK_M = 32`，`BLOCK_K = 32`（元素）。K 方向 32 个 BF16 = 64 字节 = 4 个 16B 切片。M 方向 32 行 = 4 组，每组 8 行。逻辑上看就是 4×4 个小格子，和原文图一样。

在图中，**1 个小格子就是 1 个 `8×16B`。**

4×4 是 16 个这样的单位拼起来：

- 沿 M：4 格 × 8 行 = 32 行 = `BLOCK_M`
- 沿 K：4 格 × 16 字节 = 64 字节 = 32 个 BF16 = `BLOCK_K`

同一列颜色相同，因为它们属于同一个 16B 切片；一列里上下相邻的两格，差的就是 SBO（8 行 = 128 字节）。最左边两列合起来宽 32 字节，是一次 `MMA_K`，也就是一次 MMA 要读的 **2 个格子**。

**改布局的图** [`8x16B_layout.svg`](https://gau-nernst.github.io/tcgen05/8x16B_layout.svg)：

![Updated shared memory layout for A and B](https://gau-nernst.github.io/tcgen05/8x16B_layout.svg)

左边 global memory 里仍是普通的 `[32, 32]`。中间「Before」是按行主序原样放进 shared memory：每个 `8×16B` 的 8 行并不连续，因为下一行要跳过整行 `BLOCK_K`。右边「After」是硬件要的排法：先放下第 0 个 16B 切片的全部 32 行，再放下第 1 个切片的全部 32 行。每个 `8×16B` 变成连续 128 字节。图上那根长条的宽度是 16 字节，高度是 `32 × (64/16) = 128` 个 16B 行。

这里的「连续」指 **线性地址挨在一起**，不是图上格子看起来相邻。一个 `8×16B` 有 8 行、每行 16 字节。行主序的 `[32, 32]` BF16 里，一行总长 64 字节，所以左上角那个格子的 8 行地址是：

```
行 0:  地址 0–15
行 1:  地址 64–79      ← 中间隔了同一行剩余的 48 字节
行 2:  地址 128–143
...
行 7:  地址 448–463
```

图上看是一块，内存里却是 8 段各 16 字节，段与段之间隔着同一行里其余的 K 数据，所以 Before 写「NOT contiguous」。After 把这 8 行首尾相接：

```
行 0:  地址 0–15
行 1:  地址 16–31
...
行 7:  地址 112–127
```

这 128 字节中间没有别的数据，才叫连续。硬件要的就是这样一段。

**LBO / SBO 的图** [`smem_desc_v1.svg`](https://gau-nernst.github.io/tcgen05/smem_desc_v1.svg)：

![My updated interpretation of LBO and SBO](https://gau-nernst.github.io/tcgen05/smem_desc_v1.svg)

左边是逻辑上的 `[32, 32]`，同一颜色是同一个 16B 切片；最左边两列合起来宽 32 字节，就是一次 `MMA_K`。右边是改完之后的物理排列，作者只画了前两个切片（蓝、绿）：

```
地址    内容（每个格子 = 8 行 × 16 字节 = 128 字节）
0       切片0，行 0–7     （浅蓝）
128     切片0，行 8–15    （蓝）
256     切片0，行 16–23
384     切片0，行 24–31
512     切片1，行 0–7     （浅绿）
640     切片1，行 8–15
...
```

两个偏移对应图上两支箭头：

```
SBO = 8 × 16 = 128
    同一切片里，从「行 0–7」走到「行 8–15」

LBO = BLOCK_M × 16 = 32 × 16 = 512
    从切片0 的起点走到切片1 的起点
```

一次 MMA 要 32 字节宽，也就是切片0 加切片1。descriptor 里记下切片0 的起始地址，再用 LBO=512 找到切片1。同一切片里若 `MMA_M` 还要往下取下一组 8 行，就走 SBO=128。

作者第一次算错，是因为还在「Before」那张图上量：

```
LBO = 16                    // 同一行里右边相邻 16 字节
SBO = 8 × 32 × 2 = 512      // 跳过 8 整行普通行主序
```

布局改成「After」之后，相邻 16 字节已经不在同一行右边，而在整根蓝条的尽头；往下 8 行也不再跨整个 K，只在这根 16B 宽的条带里走 128 字节。

这场弯路说明：`tcgen05.mma` 的参数表可以直接按文档填写；难的是 descriptor 描述的是 **`8×16B` 在 shared memory 里按什么字节偏移访问**，而不是 PyTorch 那种整块矩阵的 stride。TMA 必须先把数据排成这个样子，MMA 才能算对。

## 3.5 布局改了，TMA 也要改

shared memory 不再是一块 `[BLOCK_M, BLOCK_K]`，再用一次 2D TMA 拷贝整块就不合适了。有两种做法：

**做法 1：多次 2D TMA。** 每次拷贝一个 `[BLOCK_M, 16B]`（BF16 下宽度是 8 个元素），拷贝 `BLOCK_K / 8` 次。

**做法 2：一次 3D TMA。** 把最后一维拆开再交换：

矩阵的形状仍是 A 的 `(M, K)` 这一类。下表右边是 `globalStrides`，是步长，不是形状。

| tile 形状（`boxDim`） | `globalStrides` | 作用 |
|---|---|---|
| `[BLOCK_M, BLOCK_K]` | `[K, 1]` | 原来的整块 tile |
| `[BLOCK_M, BLOCK_K/8, 8]` | `[K, 8, 1]` | 把最后一维拆成若干个长度为 8 的段 |
| `[BLOCK_K/8, BLOCK_M, 8]` | `[8, K, 1]` | 交换前两维 |

TMA 的 shared memory 目的地按 `boxDim` 连续存放，Tensor Map 里不写 shared memory 的 stride。所以最后一种形状正好是「许多个连续的 `[BLOCK_M, 8]`」。由此也可以看出：`globalStrides` 不必单调递增。

发出 3D TMA 时，K 方向的坐标要写成 `off_k / 8`。发出方式和 2D 类似。

后文基准测试里，多次 2D（v1a，254.62 TFLOPS）略快于一次 3D（v1b，252.81 TFLOPS）。并不是发出次数越少就越快，也不是所有布局都能让 TMA 达到同样的速度。

## 3.6 Epilogue：从 Tensor memory 写回

算完之后，结果还在 Tensor memory 里，要用 `tcgen05.ld` 读到寄存器，再写到 global memory。

Tensor memory **每个 warp 只能访问一部分**。`MMA_M = 128` 且 `.cta_group::1` 对应 PTX 的 [Layout D](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-data-path-layout-d)。因此这个 kernel **至少要 4 个 warp**，即使发出 TMA 和 MMA 只需要 1 个线程。

作者选了最简单的 `tcgen05.ld.32x32b.x8`：

- 每个 warp 负责 32 行
- 每线程一次取出 8 个连续 FP32
- 转成 BF16，再按 16 字节写回 global memory（这次写回是未合并的，uncoalesced）
- Tensor memory 地址：高 16 位是行，低 16 位是列

`tcgen05.ld` 之前的 `tcgen05.fence::after_thread_sync` 用来和前面的 `mma` 排好序。MMA 本身在主循环末尾已经用 `commit` 和 `mbarrier_wait` 等过了。`tcgen05.wait::ld` 等的是**这次 `ld`**：它返回之后，寄存器里才是这次读出的值，才能 store。全部线程读完后调用 `__syncthreads()`，再执行 `dealloc`。

另外两点：

- 可以用 `elect.sync` 让硬件选出发出 TMA / MMA 的线程，不必固定写成 `tid == 0`。作者是跟着 DeepGEMM 加上的，没有仔细验证速度收益。
- 用寄存器直接 store C，比用 TMA 写回更快。

完整代码：[matmul_v1.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v1.cu)。

## 3.7 这一版代码有多快

`M = N = K = 4096`：

| Kernel | TFLOPS |
|---|---|
| CuBLAS（PyTorch 2.9.1 + CUDA 13） | 1506.74 |
| v1a（多次 2D 16B TMA） | 254.62 |
| v1b（一次 3D 16B TMA） | 252.81 |

不到 CuBLAS 的 20%。作者的态度是：速度先放下，第一次把这些指令按正确顺序连在一起使用了。后面的 128 字节 swizzle、pipeline、warp specialization 才是性能部分。

## 3.8 读完应该能回答的问题

1. `tcgen05.mma` 从 shared memory 读 A/B，把累加器写到 Tensor memory，由 1 个线程发出。
2. Tensor memory 要自己 alloc / dealloc，按列分配。这两条指令必须由恰好一个 warp 发出，32 个 lane 都要参加。
3. 同一份 `mbarrier` 既用于等待 TMA，也用于等待 MMA，靠 phase 翻转区分这两轮同步。
4. 硬件的隐含单位是连续的 `8×16B`。仍按普通的 `[BLOCK_M, BLOCK_K]` 行主序去填写 LBO / SBO 会算错。
5. 改对之后：`LBO = height * 16`，`SBO = 128`。一次 MMA 使用两个 16B 切片。
6. TMA 必须按这个布局来拷贝：多次 2D，或一次 3D。
7. 写回要用至少 4 个 warp 做 `tcgen05.ld`（Layout D）。
8. 这一版只保证正确，大约是 CuBLAS 的 17%。

一句话：**TMA 负责按 `8×16B` 连续布局把 A/B 拷贝进 shared memory；`tcgen05.mma` 按 LBO / SBO 给出的偏移读取这些切片，把结果累加到 Tensor memory；再用同一份 `mbarrier` 分别等到拷贝完成和计算完成，最后用 `tcgen05.ld` 写回。**
