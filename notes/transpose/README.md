# 矩阵转置算子优化学习笔记

[CUDA 学习笔记] 矩阵转置算子优化 - PeakCrosser的文章 - 知乎
https://zhuanlan.zhihu.com/p/692010210

矩阵转置是一种基础的矩阵操作, 即将二维矩阵的行列进行反转.
本文主要围绕行主序的二维单精度矩阵的转置考虑相关的优化.

以下 kernel 笔者均是在 NVIDIA V100 (7.0 算力) 上进行测试的, 且选择矩阵的行列维度大小为 M=2300 N=1500.

## Version 0. 朴素实现

```c++
__global__ void mat_transpose_kernel_v0(const float* idata, float* odata, int M, int N) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < M && x < N) {
        odata[x * M + y] = idata[y * N + x];
    }
}


void mat_transpose_v0(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 16;
    dim3 block(BLOCK_SZ, BLOCK_SZ);
    dim3 grid((N + BLOCK_SZ - 1) / BLOCK_SZ, (M + BLOCK_SZ - 1) / BLOCK_SZ));
    mat_transpose_kernel_v0<<<grid, block>>>(idata, odata, M, N);
}
```

矩阵转置的朴素实现非常直观, 思路即使用二维的线程/线程块排布, 让每个线程负责一个矩阵元素的转置。 实现上, 只需要将矩阵的行列索引 x y 进行反转即可.
需要注意的是 grid 和 block 的中维度设置与多维数组中的表示是相反的, 即 grid.x 应该对应 N 维度, grid.y 应该对应 M 维度，原因如下：


在CUDA中，线程块（Block）和网格（Grid）的维度与核函数（Kernel）中线程索引的计算方式紧密相关。让我们看一下您的核函数：

```c++
__global__ void mat_transpose_kernel_v0(const float* idata, float* odata, int M, int N) {
    // x 索引根据 blockIdx.x 计算，覆盖范围需要达到 N
    const int x = blockIdx.x * blockDim.x + threadIdx.x; 
    // y 索引根据 blockIdx.y 计算，覆盖范围需要达到 M
    const int y = blockIdx.y * blockDim.y + threadIdx.y; 

    // 边界检查：确保线程索引在输入矩阵的有效范围内
    if (y < M && x < N) { 
        // 读取 idata[行y, 列x]，写入 odata[行x, 列y]
        odata[x * M + y] = idata[y * N + x]; 
    }
}
```

1.  **线程索引计算**:
    *   全局线程索引 `x` 是通过 `blockIdx.x` 和 `threadIdx.x` 计算得到的。
    *   全局线程索引 `y` 是通过 `blockIdx.y` 和 `threadIdx.y` 计算得到的。
2.  **索引与矩阵维度**:
    *   从边界检查 `y < M && x < N` 和输入访问 `idata[y * N + x]` 可以看出，`y` 对应于输入矩阵 `idata` 的 **行** 索引（范围 0 到 M-1），而 `x` 对应于输入矩阵 `idata` 的 **列** 索引（范围 0 到 N-1）。
3.  **Grid 维度设置**:
    *   为了让 `x` 索引能够覆盖输入矩阵的所有 **列**（即 0 到 N-1），Grid 的 **x 维度** (`grid.x`) 需要足够大，以启动足够的线程块。因此，`grid.x` 设置为 `CEIL_DEV(N, BLOCK_SZ)` 或 `(N + BLOCK_SZ - 1) / BLOCK_SZ`。
    *   同理，为了让 `y` 索引能够覆盖输入矩阵的所有 **行**（即 0 到 M-1），Grid 的 **y 维度** (`grid.y`) 需要足够大。因此，`grid.y` 设置为 `CEIL_DEV(M, BLOCK_SZ)` 或 `(M + BLOCK_SZ - 1) / BLOCK_SZ`。

总结来说，`grid` 的维度设置 `dim3 grid((N + BLOCK_SZ - 1) / BLOCK_SZ, (M + BLOCK_SZ - 1) / BLOCK_SZ)` 是为了确保启动的线程网格在 x 方向上能覆盖 N 列，在 y 方向上能覆盖 M 行，这与核函数中 `x` 和 `y` 索引的计算和使用方式是匹配的。您添加的注释是正确的，`grid.x` 确实对应 N 维度，`grid.y` 对应 M 维度。


结合矩阵转置的逻辑以及 Nsight Compute 容易判断出, 矩阵转置本身是一个 memory-bound 的 kernel, 因为其核心是完成矩阵内存排布的转换, 这个过程基本不涉及计算, 因此对该 kernel 优化很重要的一点就是提高访存性能。
朴素实现直接操作矩阵所在的 GMEM (Global Memory), 直观看来, 矩阵转置不会涉及数据的重用, 直接操作 GMEM 本身没有问题, 但此时应该注意 GMEM 的访存特性, 其中很重要的即 GMEM 的访存合并, 即连续线程访问的 GMEM 中的数据地址是连续的, 可以将多个线程的内存访问合并为一个(或多个)内存访问, 从而减少访存次数, 提高带宽利用率。 在 Version 0 的 kernel 中, 容易看出读取时 idata[y * N + x] 是访存合并的, 因为连续线程对应的 x 是连续的, 即访问矩阵同一行连续的列；但是写入时 odata[x * M + y] 并不是访存合并的, 因为转置后连续线程写入的是同一列连续的行, 但由于内存布局是行主序的, 因此此时每个线程访问的地址实际上并不连续, 地址差 N, 因此对 GMEM 访存性能有很大影响.

## Version 1. 利用共享内存合并访存

```c++
template <int BLOCK_SZ>
__global__ void mat_transpose_kernel_v1(const float* idata, float* odata, int M, int N) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ];

    int x = bx * BLOCK_SZ + tx;
    int y = by * BLOCK_SZ + ty;

    if (y < M && x < N) {
        sdata[ty][tx] = idata[y * N + x];
    }
    __syncthreads();

    x = by * BLOCK_SZ + tx;
    y = bx * BLOCK_SZ + ty;
    if (y < N && x < M) {
        odata[y * M + x] = sdata[tx][ty];
    }
}

void mat_transpose_v1(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 16;
    dim3 block(BLOCK_SZ, BLOCK_SZ);
    dim3 grid(Ceil(N, BLOCK_SZ), Ceil(M, BLOCK_SZ));
    mat_transpose_kernel_v1<BLOCK_SZ><<<grid, block>>>(idata, odata, M, N);
}
```

Version 0 的 kernel 存在的问题是写入 GMEM 时访存不合并, 因此需要一种方式让写入 GMEM 时仍然保持线程的访存连续, 在 Version 1 中, 便使用了 SMEM 用来中转来实现访存合并。

![An illustration of Shared Memory.](./imgs/smem.jpg)

Version 1 的核心思想可以使用上图进行表示, 中间的 "tile" 即可理解为保存在 SMEM 的数据分片。

在读取矩阵阶段, 操作与 Version 0 一致, 区别在于将数据直接写入 SMEM 中, 对应上图橙色部分。接着通过设置 x = by * BLOCK_SZ + tx; y = bx * BLOCK_SZ + ty; 两条语句进行了索引的重计算, 进行了线程块索引 bx 和 by 交换, 对应上图右上角的数据分片转置后成为了左下角的数据分片. 由于此时 tx 和 ty 并没有交换, 因此按照 odata[y * M + x] 写入 GMEM 时, 访存是合并的, 但需要读取 SMEM 时 tx 与 ty 进行交换, 实现数据分片内的转置, 对应上图绿色部分.

| Version | 用时(us) | 内存带宽(GB/s) | 带宽利用率(%) | 加速比 |
|---------|----------|----------------|---------------|--------|
| v0      | 84.90    | 399.92         | 56.38         |        |
| v1      | 47.49    | 610.57         | 71.07         | 1.79   |

可以看到, Version 1 相比于 Version 0 性能有了很大提升. 如下图所示, 通过 Nsight Compute 也能看到 Version 1 (下) 比 Version 0 (上) 在读取写入 GMEM 的带宽上都有所提升。

在 Version 1 中, 引入了对 SMEM 的访存, 因此需要特别关注 bank conflict 的问题. 对于 SMEM 的写入, `sdata[ty][tx]`, 由于 BLOCK_SZ 为 16, 32 个线程负责 SMEM 矩阵分片的两行 32 个元素, 对应 32 个 bank, 因此没有 bank conflict. 而对于 SMEM 的读取, `sdata[tx][ty]`, 由于是按列读取 SMEM 的, threadIdx 差 1 的线程访问的数据差 BLOCK_SZ, 即导致threadIdx 差 2 的线程访问的数据落到同一 bank 的不同地址, 从而造成 16 路的 bank conflict。
因此, Version 1 中读取 SMEM 引起的 bank conflict 影响 SMEM 的访存效率, 进而影响 kernel 的性能。


### CUDA Kernel `mat_transpose_kernel_v1` 详解 (共享内存优化)

**目标:**

该 Kernel 的目的是高效地执行矩阵转置操作 (将 M x N 的输入矩阵 `idata` 转置为 N x M 的输出矩阵 `odata`)。它利用 CUDA 的共享内存 (Shared Memory) 来减少对全局内存 (Global Memory) 的访问次数，并改善内存访问的合并度 (Coalescing)，从而提升性能。

**核心思想:**

1.  **分块 (Tiling):** 将大的输入和输出矩阵逻辑上划分为若干个小的子矩阵块 (Tile)，每个块的大小为 `BLOCK_SZ x BLOCK_SZ`。CUDA 中的一个线程块 (Thread Block) 负责处理一个Tile的转置。
2.  **共享内存中转:** 每个线程块首先将对应的输入Tile从全局内存加载到块内高速的共享内存中。然后在共享内存内部完成转置，最后再将转置后的Tile写回到全局内存的正确位置。

**Kernel 参数与模板:**

```c++
template <int BLOCK_SZ>
__global__ void mat_transpose_kernel_v1(const float* idata, float* odata, int M, int N)
```

*   `template <int BLOCK_SZ>`: 允许在编译时指定线程块（和共享内存块）的维度大小。通常选择 16 或 32。
*   `const float* idata`: 指向输入矩阵 (M 行 N 列) 的全局内存指针。
*   `float* odata`: 指向输出矩阵 (N 行 M 列) 的全局内存指针。
*   `int M`: 输入矩阵的行数。
*   `int N`: 输入矩阵的列数。

**Kernel 执行流程:**

1.  **获取索引:**
    ```c++
    const int bx = blockIdx.x; // 线程块在 Grid 中的列索引
    const int by = blockIdx.y; // 线程块在 Grid 中的行索引
    const int tx = threadIdx.x; // 线程在 Block 中的列索引 (0 到 BLOCK_SZ-1)
    const int ty = threadIdx.y; // 线程在 Block 中的行索引 (0 到 BLOCK_SZ-1)
    ```
    每个线程首先确定自己所在的线程块 (`bx`, `by`) 以及在块内的相对位置 (`tx`, `ty`)。

2.  **声明共享内存:**
    ```c++
    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ];
    ```
    每个线程块声明一个 `BLOCK_SZ x BLOCK_SZ` 大小的二维数组 `sdata`，位于高速的片上共享内存中。所有块内的线程共享这个 `sdata`。

3.  **阶段一：从全局内存加载到共享内存:**
    ```c++
    // 计算线程对应的全局输入矩阵索引 (x, y)
    int x = bx * BLOCK_SZ + tx;  // 全局列索引
    int y = by * BLOCK_SZ + ty;  // 全局行索引

    // 边界检查：确保索引在输入矩阵 (M x N) 范围内
    if (y < M && x < N) {
        // 从 idata[行 y, 列 x] 读取数据
        // 写入共享内存 sdata[行 ty, 列 tx]
        sdata[ty][tx] = idata[y * N + x];
    }
    ```
    *   计算每个线程负责读取的输入矩阵 `idata` 的元素的全局行索引 `y` 和列索引 `x`。
    *   进行边界检查，防止越界访问 `idata`。
    *   将读取到的 `idata` 元素存入共享内存 `sdata` 中。**关键点:** 存入 `sdata` 时使用的是线程在块内的**局部索引** `[ty][tx]`。这种按 `tx` (列) 优先变化的访问模式有助于合并对 `idata` 的读取（假设 `idata` 是行主序存储）。

4.  **块内同步:**
    ```c++
    __syncthreads();
    ```
    这是一个**非常重要**的同步点。它确保**块内所有线程**都已经完成了上一步从 `idata` 读取数据并写入 `sdata` 的操作。只有当 `sdata` 被完全填充后，才能安全地进行下一步的读取。

5.  **阶段二：从共享内存写出到全局内存:**
    ```c++
    // 计算线程对应的全局输出矩阵索引 (x, y) - 注意转置！
    x = by * BLOCK_SZ + tx; // 全局输出列索引 (基地址由块行索引 by 决定)
    y = bx * BLOCK_SZ + ty; // 全局输出行索引 (基地址由块列索引 bx 决定)

    // 边界检查：确保索引在输出矩阵 (N x M) 范围内
    if (y < N && x < M) {
        // 从 sdata[行 tx, 列 ty] 读取数据 (注意索引 tx, ty 交换!)
        // 写入 odata[行 y, 列 x]
        odata[y * M + x] = sdata[tx][ty];
    }
    ```
    *   计算每个线程负责写入的**输出矩阵** `odata` 的元素的全局行索引 `y` 和列索引 `x`。**核心转置逻辑:** 注意计算 `x` 和 `y` 时，块索引 `bx` 和 `by` 的用途与阶段一**互换**了。`by` (原块行索引) 用于计算输出的**列**基地址 `x`，`bx` (原块列索引) 用于计算输出的**行**基地址 `y`。
    *   进行边界检查，防止越界访问 `odata` (注意维度是 N 行 M 列)。
    *   **关键点:** 从共享内存 `sdata` 读取数据时，使用的是**转置后的局部索引** `sdata[tx][ty]`。这意味着线程 (`tx`, `ty`) 读取的是当初由线程 (`ty`, `tx`) 写入 `sdata[ty][tx]` 的那个值。这一步在共享内存层面完成了数据的交换（转置）。
    *   将从 `sdata` 读取到的值写入 `odata` 的目标位置 `[y * M + x]`。这种按 `tx` (现在贡献给输出列索引 `x`) 优先变化的访问模式有助于合并对 `odata` 的写入（假设 `odata` 也是行主序存储）。

**总结:**

`mat_transpose_kernel_v1` 通过引入共享内存作为数据中转站，将原本需要 M\*N 次非合并的全局内存读和 M\*N 次非合并的全局内存写（对于朴素实现），转变成了 M\*N 次可能合并度更高的全局内存读、M\*N 次共享内存写、M\*N 次共享内存读、以及 M\*N 次可能合并度更高的全局内存写。共享内存的访问速度远快于全局内存，并且通过巧妙的索引设计，优化了全局内存的访问模式，从而达到加速矩阵转置的目的。


### 解释“阶段二：从共享内存写出到全局内存”

好的，我们来详细解释一下为什么第二阶段（从共享内存写入全局内存）要这样操作，并举例说明。

**目标回顾:**

*   输入矩阵 `idata` (M 行 N 列)
*   输出矩阵 `odata` (N 行 M 列)
*   目标：`odata[列][行] = idata[行][列]`
*   策略：使用 `BLOCK_SZ x BLOCK_SZ` 的共享内存 `sdata` 作为中转。

**阶段一（加载到共享内存，已完成）:**

线程块 `(bx, by)` 中的线程 `(tx, ty)` 已经执行了：

1.  计算输入全局索引: `in_x = bx * BLOCK_SZ + tx`, `in_y = by * BLOCK_SZ + ty`
2.  读取: `value = idata[in_y * N + in_x]` (即 `idata[in_y][in_x]`)
3.  写入共享内存: `sdata[ty][tx] = value` (注意存入的索引是 `[ty][tx]`)

现在 `sdata` 数组中存储了输入矩阵的一个 `BLOCK_SZ x BLOCK_SZ` 的子块。

**阶段二（从共享内存写出到全局内存，当前解释的部分）:**

```c++
// 1. 计算输出全局索引 (注意 bx, by 用途交换)
x = by * BLOCK_SZ + tx; // 全局输出列索引 out_x
y = bx * BLOCK_SZ + ty; // 全局输出行索引 out_y

// 2. 边界检查 (输出矩阵维度 N x M)
if (y < N && x < M) {
    // 3. 从共享内存读取 (注意索引 tx, ty 交换) 并写入全局内存
    odata[y * M + x] = sdata[tx][ty]; // odata[out_y][out_x] = sdata[tx][ty]
}
```

**解释:**

1.  **计算输出全局索引 `(y, x)` (即 `out_y`, `out_x`)**:
    *   **关键变化**: 计算输出位置时，线程块的行索引 `by` 被用来计算输出**列**索引 `x` 的基地址，而线程块的列索引 `bx` 被用来计算输出**行**索引 `y` 的基地址。
    *   `x = by * BLOCK_SZ + tx`: 目标输出位置的**列**索引。基地址由块的 *行* 索引 `by` 决定，块内偏移由线程的 *列* 索引 `tx` 决定。
    *   `y = bx * BLOCK_SZ + ty`: 目标输出位置的**行**索引。基地址由块的 *列* 索引 `bx` 决定，块内偏移由线程的 *行* 索引 `ty` 决定。
    *   **为什么这样?** 因为这是矩阵转置的核心。原来在输入矩阵 `(bx, by)` 块中的元素，转置后应该分布到输出矩阵的 `(by, bx)` 块区域去（行列互换）。

2.  **从共享内存读取 `sdata[tx][ty]`**:
    *   **关键变化**: 线程 `(tx, ty)` 读取的是共享内存中索引为 `[tx][ty]` 的元素。
    *   **回忆阶段一**: `sdata[tx][ty]` 这个位置当初是由哪个线程写入的？是由块内线程 `(original_tx = ty, original_ty = tx)` 写入的！它写入的值是 `idata[by*BLOCK_SZ + tx][bx*BLOCK_SZ + ty]`。
    *   **所以**: 当前线程 `(tx, ty)` 读取 `sdata[tx][ty]` 时，实际上拿到的是输入矩阵 `idata` 中位于 `(行=by*BLOCK_SZ + tx, 列=bx*BLOCK_SZ + ty)` 的那个元素的值。

3.  **写入全局内存 `odata[y * M + x]`**:
    *   线程 `(tx, ty)` 将刚刚从 `sdata[tx][ty]` 读取到的值 (也就是 `idata[by*BLOCK_SZ + tx][bx*BLOCK_SZ + ty]` 的值) 写入到 `odata` 的 `[行 y, 列 x]` 位置。
    *   代入 `y` 和 `x` 的计算公式，写入的位置是 `odata[bx*BLOCK_SZ + ty][by*BLOCK_SZ + tx]`。

**组合起来看：**

线程 `(tx, ty)` 在块 `(bx, by)` 中执行的操作最终实现了：

`odata[bx*BLOCK_SZ + ty][by*BLOCK_SZ + tx] = idata[by*BLOCK_SZ + tx][bx*BLOCK_SZ + ty]`

这正好满足了转置关系 `odata[新行][新列] = idata[旧列][旧行]`（或者说 `odata[col][row] = idata[row][col]`）。其中：
*   `新行 = bx*BLOCK_SZ + ty` (对应 `col`)
*   `新列 = by*BLOCK_SZ + tx` (对应 `row`)
*   `旧列 = bx*BLOCK_SZ + ty` (对应 `col`)
*   `旧行 = by*BLOCK_SZ + tx` (对应 `row`)

**举例说明:**

假设 `BLOCK_SZ = 2`，我们关注线程块 `(bx=1, by=0)` 中的线程 `(tx=1, ty=0)`。

*   **阶段一 (加载):**
    *   该线程计算输入索引: `in_x = 1*2 + 1 = 3`, `in_y = 0*2 + 0 = 0`。
    *   读取 `idata[0][3]` (假设是值 'A')。
    *   写入 `sdata[ty][tx] = sdata[0][1] = 'A'`。
    *   同时，块内另一个线程 `(tx=0, ty=1)` 会计算 `in_x = 1*2+0=2`, `in_y = 0*2+1=1`，读取 `idata[1][2]` (假设是值 'B')，并写入 `sdata[ty][tx] = sdata[1][0] = 'B'`。

*   **`__syncthreads()`**

*   **阶段二 (写出):**
    *   线程 `(tx=1, ty=0)` 计算输出索引:
        *   `x = by*BLOCK_SZ + tx = 0*2 + 1 = 1` (输出列索引)
        *   `y = bx*BLOCK_SZ + ty = 1*2 + 0 = 2` (输出行索引)
    *   目标写入位置是 `odata[y * M + x] = odata[2 * M + 1]` (即 `odata[2][1]`)。
    *   需要从共享内存读取 `sdata[tx][ty] = sdata[1][0]`。
    *   我们知道 `sdata[1][0]` 的值是 'B' (来自 `idata[1][2]`)。
    *   所以，执行 `odata[2][1] = 'B'`。

*   **验证:**
    *   输入元素是 `idata[1][2]` (值 'B')。
    *   输出位置是 `odata[2][1]`。
    *   确实满足 `odata[col][row] = idata[row][col]` (这里 `row=1`, `col=2`)。

**总结:**

这种写入方式通过两步精妙的索引变换实现了转置：

1.  **计算输出地址时交换 `bx` 和 `by` 的角色**：确定了元素应该去往的、转置后的目标 *块* 位置。
2.  **从共享内存读取时交换 `tx` 和 `ty` 的索引 (`sdata[tx][ty]`)**：确保读取到的是 *逻辑上* 需要被写入当前线程目标位置的那个元素（这个元素是 *另一个* 线程在阶段一加载进来的）。

这种设计不仅完成了转置，而且在阶段二从 `sdata` 读取并写入 `odata` 时，访问 `odata` 的模式 (`odata[y * M + x] = odata[(bx*BLOCK_SZ + ty) * M + (by*BLOCK_SZ + tx)]`) 通常也能实现较好的**写合并**，因为同一个 Warp 内的线程（通常 `tx` 连续变化）会写入到连续或接近连续的全局内存地址中（当 `by` 固定时，`x` 连续变化）。


### 21-24行

```c++
    // write
    x = by * BLOCK_SZ + tx;
    y = bx * BLOCK_SZ + ty;
    if (y < N && x < M) {
        odata[y * M + x] = sdata[tx][ty];
    }
```

理解这几行代码的关键在于分开思考两件事：

1.  **目标位置计算 (Lines 21-22):** 当前线程 `(tx, ty)` 负责将 *某个* 值写入输出矩阵 `odata` 的哪个位置？
2.  **获取正确的值 (Line 24):** 当前线程 `(tx, ty)` 应该从共享内存 `sdata` 中读取哪个值来写入那个目标位置？

让我们一步步来看：

**1. 计算目标写入位置 `odata[y][x]` (Lines 21-22)**

```c++
x = by * BLOCK_SZ + tx; // 计算输出的全局列索引
y = bx * BLOCK_SZ + ty; // 计算输出的全局行索引
```

*   **回顾转置:** 如果输入元素在 `idata` 的第 `R` 行、第 `C` 列，那么它转置后应该放在 `odata` 的第 `C` 行、第 `R` 列。
*   **块的转置:** 整个线程块 `(bx, by)` 处理的是输入矩阵中大约在 `(by * BLOCK_SZ, bx * BLOCK_SZ)` 起始位置附近的一个子块。转置后，这个子块的数据应该跑到输出矩阵中大约在 `(bx * BLOCK_SZ, by * BLOCK_SZ)` 起始位置附近的区域。
*   **行的计算 `y = bx * BLOCK_SZ + ty`**:
    *   `bx * BLOCK_SZ`：这部分确定了目标输出块的 **起始行**。注意，用的是输入块的 **列索引 `bx`**。
    *   `+ ty`：这部分是块内的 **行偏移**，由当前线程的行索引 `ty` 决定。
    *   所以，`y` 代表了当前线程 `(tx, ty)` 要写入的目标元素在 `odata` 中的**行**索引。
*   **列的计算 `x = by * BLOCK_SZ + tx`**:
    *   `by * BLOCK_SZ`：这部分确定了目标输出块的 **起始列**。注意，用的是输入块的 **行索引 `by`**。
    *   `+ tx`：这部分是块内的 **列偏移**，由当前线程的列索引 `tx` 决定。
    *   所以，`x` 代表了当前线程 `(tx, ty)` 要写入的目标元素在 `odata` 中的**列**索引。

**小结 Lines 21-22:** 这两行代码通过**交换块索引 `bx` 和 `by` 的作用**，计算出了当前线程 `(tx, ty)` 负责写入的**转置后**的目标全局位置 `(y, x)`。

**2. 获取要写入的值 `sdata[tx][ty]` (Line 24)**

```c++
odata[y * M + x] = sdata[tx][ty];
```

*   现在线程 `(tx, ty)` 知道了它要把数据写入 `odata` 的 `[行 y, 列 x]` 这个位置。
*   **关键问题:** 应该把 *哪个* 值写进去？根据转置定义，应该写入 `idata` 中原来在 `[行 x, 列 y]` 位置的那个值（注意行列反过来了）。
*   **共享内存的作用:** 我们在第一阶段已经把输入子块加载到了 `sdata`。怎么从中找到 `idata[x][y]` 对应的值呢？
*   **回忆阶段一:** 线程 `(some_tx, some_ty)` 读取了 `idata[by*BLOCK_SZ + some_ty][bx*BLOCK_SZ + some_tx]` 的值，并将其存入了 `sdata[some_ty][some_tx]`。
*   **寻找关联:** 我们需要的值在 `idata` 中的位置大约是 `(x, y)`，即 `(by*BLOCK_SZ+tx, bx*BLOCK_SZ+ty)`。
    *   对比阶段一的存储模式 `sdata[some_ty][some_tx] = idata[by*BLOCK_SZ + some_ty][bx*BLOCK_SZ + some_tx]`。
    *   我们发现，如果让 `some_ty = tx` 并且 `some_tx = ty`，那么 `sdata[tx][ty]` 存储的就是 `idata[by*BLOCK_SZ + tx][bx*BLOCK_SZ + ty]` 的值！
*   **读取 `sdata[tx][ty]`:** 因此，当前线程 `(tx, ty)` 需要读取 `sdata` 中 **索引交换后** 的位置 `[tx][ty]`。这个位置 `sdata[tx][ty]` 存储的值，恰好就是当初由线程 `(ty, tx)` 从全局内存 `idata` 中读取并存入的值，也就是我们最终要写入 `odata[y][x]` 的那个值。

**总结 Lines 21-24:**

1.  **Lines 21-22**: 线程 `(tx, ty)` 通过**交换块索引 `bx, by` 的角色**，计算出自己在**输出矩阵 `odata`** 中的目标写入位置 `(y, x)`。这个位置 `(y, x)` 正是输入位置 `(x, y)` 的转置。
2.  **Line 24**: 线程 `(tx, ty)` 为了获取应该写入 `odata[y][x]` 的正确值 (也就是 `idata[x][y]` 的值)，它需要从共享内存 `sdata` 中读取。通过**交换线程索引 `tx, ty` 来访问 `sdata[tx][ty]`**，它恰好能读取到当初由“伙伴”线程 `(ty, tx)` 存入的、源自 `idata[x][y]` 的那个值。
3.  最后，`odata[y * M + x] = sdata[tx][ty]` 将正确的值写入了正确的目标位置，完成了转置操作中的一小步。

这个过程利用了两次“索引交换”：一次是在计算全局目标地址时交换块索引 `bx, by`，另一次是在从共享内存读取时交换线程索引 `tx, ty`。这两次交换协同工作，最终实现了矩阵的转置。

### `tx`的作用

变量 `tx` 本身是 `threadIdx.x` 的别名，它代表的是线程在**线程块 (Block) 内部**沿着 **x 维度** 的索引，取值范围通常是 0 到 `BLOCK_SZ - 1`。类似地，`ty` 代表线程在块内沿着 **y 维度** 的索引。

但是，**它具体“扮演”行索引还是列索引的角色，取决于它如何被使用，特别是在访问二维数组（如共享内存 `sdata`）或计算一维数组（如全局内存 `idata`, `odata`）的等效二维索引时。**

让我们看它在 `mat_transpose_kernel_v1` 这个 kernel 中的具体用法：

1.  **计算全局索引 (第一阶段和第二阶段都类似):**
    *   `int x = ... + tx;`  计算的是**全局列索引**。`tx` 提供块内的列偏移。
    *   `int y = ... + ty;`  计算的是**全局行索引**。`ty` 提供块内的行偏移。
    *   在这一步，`tx` **贡献给列索引**，`ty` 贡献给行索引。这通常与我们的直观理解一致（x 对应横向/列，y 对应纵向/行）。

2.  **访问共享内存 `sdata`:**
    *   **第一阶段 (加载):** `sdata[ty][tx] = ...;`
        *   在这里，`sdata` 是一个 `BLOCK_SZ x BLOCK_SZ` 的二维数组。按照 C/C++ 的约定 `array[row][column]`，此时 `ty` 被用作 `sdata` 的**行索引**，而 `tx` 被用作 `sdata` 的**列索引**。
    *   **第二阶段 (存储):** `... = sdata[tx][ty];`
        *   在这里，当从 `sdata` 读取数据时，索引被**交换**了！`tx` 被用作 `sdata` 的**行索引**，而 `ty` 被用作 `sdata` 的**列索引**。这个交换是实现共享内存内转置的关键步骤。

**总结:**

*   `tx` 的**根本含义**是线程在块内的 **x 维度索引**。
*   在计算**全局**行列索引时，`tx` 总是贡献给**列**索引。
*   在访问**共享内存 `sdata`** 时：
    *   写入时 (`sdata[ty][tx]`)，`tx` 扮演**列**索引的角色。
    *   读取时 (`sdata[tx][ty]`)，`tx` 扮演**行**索引的角色。

所以，问题的答案取决于上下文：

*   问：`tx` 是线程的哪个维度的索引？ 答：**x 维度**。
*   问：在计算全局 `x` (列) 和 `y` (行) 时，`tx` 贡献给哪个？ 答：**全局列索引 `x`**。
*   问：在 `sdata[ty][tx]` 中，`tx` 是行还是列索引？ 答：**列索引**。
*   问：在 `sdata[tx][ty]` 中，`tx` 是行还是列索引？ 答：**行索引**。

这种角色的变化正是这个优化算法的核心技巧之一。理解 `tx` 的根本含义 (x 维度索引) 和它在不同访问模式下扮演的角色 (行或列) 是理解这个 Kernel 的关键。


## Version 2. 利用 padding 解决 bank conflict

```c++
template <int BLOCK_SZ>
__global__ void mat_transpose_kernel_v2(const float* idata, float* odata, int M, int N) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ+1];    // padding

    int x = bx * BLOCK_SZ + tx;
    int y = by * BLOCK_SZ + ty;

    if (y < M && x < N) {
        sdata[ty][tx] = idata[y * N + x];
    }
    __syncthreads();

    x = by * BLOCK_SZ + tx;
    y = bx * BLOCK_SZ + ty;
    if (y < N && x < M) {
        odata[y * M + x] = sdata[tx][ty];
    }
}

void mat_transpose_v2(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 16;
    dim3 block(BLOCK_SZ, BLOCK_SZ);
    dim3 grid(Ceil(N, BLOCK_SZ), Ceil(M, BLOCK_SZ));
    mat_transpose_kernel_v2<BLOCK_SZ><<<grid, block>>>(idata, odata, M, N);
}
```

Version 2 的代码相比于 Version 1 仅在 SMEM 内存分配时进行了变动, 将大小改为了 sdata[BLOCK_SZ][BLOCK_SZ+1], 即列维度上加入了 1 元素大小的 padding。

此时, 对于读取 SMEM 的 sdata[tx][ty], threadIdx 相差 1 的线程访问的数据相差 BLOCK_SZ+1, 即 17, 由于 17 与 32 互质, 因此不会有 bank conflict。 值得一提的是, 对于写入 SMEM 的 sdata[ty][tx], 由于有 1 个 padding, warp 中 lane 31 与 lane 0 访问的元素恰好差 31+1=32 个元素, 会有 1 个 bank conflict.
整体上, Version 2 通过 padding 的方法有效避免了读取 SMEM 时的 bank conflict.

| Version | 用时(us) | 内存带宽(GB/s) | 带宽利用率(%) | 加速比 |
|---------|----------|----------------|---------------|--------|
| v0      | 84.90    | 399.92         | 56.38         |        |
| v1      | 47.49    | 610.57         | 71.07         | 1.79   |
| v2      | 44.38    | 627.31         | 72.47         | 1.91   |


Version 2 相比 Version 1性能有了一定的提升。 如下图所示, 通过 Nsight Compute 也能看到 Version 2 (下) 比 Version 1 (上) 的 bank conflict 总数明显下降, 其中读取 SMEM 时的 bank conflict (第一行) 大幅降低, 而写入 SMEM 时的 bank conflict (第二行) 有一定上升, 也与上文分析的相匹配.

### 为什么padding可以解决bank conflict


这行代码 `__shared__ float sdata[BLOCK_SZ][BLOCK_SZ+1];` 通过在二维共享内存数组的**内层维度（通常对应列）增加一个额外的元素（Padding）** 来解决潜在的 Bank Conflict 问题，其原理如下：

1.  **共享内存 Bank 基础：**
    *   CUDA 设备的共享内存被划分为多个（通常是 32 个）独立的存储体（Bank）。
    *   理想情况下，一个 Warp（通常包含 32 个线程）内的 32 个线程同时访问共享内存时，如果每个线程访问的是**不同 Bank** 中的数据，那么这些访问可以并行进行，达到最大带宽。
    *   如果一个 Warp 内的多个线程同时访问**同一个 Bank**（访问同一个地址除外，那是广播），就会发生 Bank Conflict。硬件会将这些冲突的访问串行化处理，即一次只能服务一个线程对该 Bank 的访问，导致实际带宽大幅下降。

2.  **地址到 Bank 的映射（关键点）：**
    *   对于计算能力 5.x 及以上的设备，共享内存有 32 个 Bank，每个 Bank 每个周期处理 32 位（4 字节，正好是一个 `float` 的大小）。
    *   内存地址按顺序映射到 Bank。连续的 32 位字（word）会依次分配给 Bank 0, Bank 1, ..., Bank 31, Bank 0, Bank 1, ... 如此循环。
    *   具体来说，一个 32 位字（比如一个 `float`）所在的 Bank 索引可以通过其**字地址**（即字节地址除以 4）对 32 取模来计算：`bank_index = (word_address) % 32`，此处对32取模，是因为共享内存有32个Bank。

3.  **无 Padding 时的问题 (`sdata[BLOCK_SZ][BLOCK_SZ]`)：**
    *   假设 `BLOCK_SZ` 是 32 的倍数（例如 `BLOCK_SZ = 32`）。
    *   二维数组 `sdata[row][col]` 在内存中是线性存储的，元素 `sdata[r][c]` 的线性字地址大约是 `r * BLOCK_SZ + c`。
    *   考虑一个 Warp 内的线程（例如 `threadIdx.x` 从 0 到 31）同时访问**同一列 `c`** 的不同行 `r`（比如 `r = threadIdx.x`）。即线程 `t` 访问 `sdata[t][c]`。
    *   访问的线性字地址序列是：`0*BLOCK_SZ + c`, `1*BLOCK_SZ + c`, `2*BLOCK_SZ + c`, ..., `31*BLOCK_SZ + c`。
    *   计算这些地址对应的 Bank 索引：`bank = (r * BLOCK_SZ + c) % 32`。
    *   因为 `BLOCK_SZ` 是 32 的倍数，`r * BLOCK_SZ` 也是 32 的倍数，所以 `(r * BLOCK_SZ + c) % 32` 就等于 `c % 32`。
    *   **结论：** 所有 32 个线程访问同一列 `c` 时，它们计算出的 Bank 索引都是 `c % 32`，即**所有访问都落在了同一个 Bank 上！** 这导致了 32 路 Bank 冲突，访问被完全串行化。

4.  **有 Padding 时的解决方案 (`sdata[BLOCK_SZ][BLOCK_SZ+1]`)：**
    *   现在数组的声明是 `sdata[BLOCK_SZ][BLOCK_SZ+1]`。
    *   二维数组 `sdata[row][col]` 的线性字地址现在大约是 `r * (BLOCK_SZ + 1) + c`。注意，**行的跨度（stride）** 变成了 `BLOCK_SZ + 1`。
    *   同样考虑 Warp 内线程 `t`（`t` 从 0 到 31）访问同一列 `c` 的不同行 `r = t`。即访问 `sdata[t][c]`。
    *   访问的线性字地址序列是：`0*(BLOCK_SZ+1) + c`, `1*(BLOCK_SZ+1) + c`, `2*(BLOCK_SZ+1) + c`, ..., `31*(BLOCK_SZ+1) + c`。
    *   计算 Bank 索引：`bank = (r * (BLOCK_SZ + 1) + c) % 32`。
    *   展开得到：`bank = (r * BLOCK_SZ + r + c) % 32`。
    *   假设 `BLOCK_SZ = 32`，那么 `r * BLOCK_SZ` 仍然是 32 的倍数。Bank 索引简化为 `bank = (r + c) % 32`。
    *   **结论：** 当 `r`（即线程索引 `t`）从 0 变到 31 时，Bank 索引 `(r + c) % 32` 会依次遍历 `c % 32`, `(1+c) % 32`, ..., `(31+c) % 32`。这 32 个线程现在访问的是**不同的 Bank**！Bank 冲突被消除了，访问可以并行进行。

**总结：**

通过给共享内存数组的内层维度增加一个额外的填充元素（即使这个元素从不使用），改变了内存布局中**连续行之间的跨度（stride）**。当原来的跨度（`BLOCK_SZ`）是 Bank 数量（32）的倍数时，会导致同一列的元素映射到同一个 Bank。将跨度改为 `BLOCK_SZ + 1` 后，它不再是 32 的倍数，使得同一列的不同元素能够均匀地分布到不同的 Bank 上，从而避免了 Warp 内访问同一列时的 Bank Conflict。代价是消耗了少量额外的共享内存空间。


## Version 3. 增加每个线程处理的元素个数

```c++
template <int BLOCK_SZ, int NUM_PER_THREAD>
__global__ void mat_transpose_kernel_v3(const float* idata, float* odata, int M, int N) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ+1];

    int x = bx * BLOCK_SZ + tx;
    int y = by * BLOCK_SZ + ty;

    constexpr int ROW_STRIDE = BLOCK_SZ / NUM_PER_THREAD;

    if (x < N) {
        #pragma unroll
        for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
            if (y + y_off < M) {
                sdata[ty + y_off][tx] = idata[(y + y_off) * N + x]; 
            }
        }
    }
    __syncthreads();

    x = by * BLOCK_SZ + tx;
    y = bx * BLOCK_SZ + ty;
    if (x < M) {
        for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
            if (y + y_off < N) {
                odata[(y + y_off) * M + x] = sdata[tx][ty + y_off];
            }
        }
    }
}

void mat_transpose_v3(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 32;
    constexpr int NUM_PER_THREAD = 4;
    dim3 block(BLOCK_SZ, BLOCK_SZ/NUM_PER_THREAD);
    dim3 grid(Ceil(N, BLOCK_SZ), Ceil(M, BLOCK_SZ));
    mat_transpose_kernel_v3<BLOCK_SZ, NUM_PER_THREAD><<<grid, block>>>(idata, odata, M, N);
}
```

Version 3 相比于 Version 2, 增加了每个线程处理的元素个数, 即由先前的每个线程处理 1 个元素的转置, 变为处理 NUM_PER_THREAD 个元素的转置. 该实现主要是参考了[英伟达的技术博客](https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/).
在实现上, 同样保持原本 256 线程的线程块大小, 设置每个线程处理 4 个元素, 则每个线程块数据分片的大小调整为 32×32, 而线程块的线程采取 8×32 的二维排布, 因此需要在行维度上需要迭代 4 次完成转置.

考虑 Version 3 相比于 Version 2 的优势, 主要是在保持线程块中线程数量不变的情况下, 处理的线程块数据分片大小变大, 这样会减少线程网格中启动的线程块数量, 而增大了每个线程的计算强度; 此外, 由于 BLOCK_SZ 变为 32, Version 2 中写入 SMEM 的 1 个 bank conflict 也可以被避免.

这让笔者想到了 Reduce 算子中也会考虑增加每个线程处理的元素来提高性能, 笔者主观的感觉是对于这种计算强度比较低的 kernel, 增加线程处理的元素个数即计算强度, 一定程度上能增大 GPU 中计算与访存的掩盖, 并配合循环展开提高指令级并行; 此外, 由于线程块数量的减少, 能在相对少的 wave 中完成计算, 减少 GPU 的线程块调度上可能也会带来性能的收益.

通过测试可以看出, Version 3 相比 Version 2 又有了一定的性能提升, 内存带宽也有了进一步的提高.

## Version 3.5 向量化读取

```c++
#define FETCH_CFLOAT4(p) (reinterpret_cast<const float4*>(&(p))[0])
#define FETCH_FLOAT4(p) (reinterpret_cast<float4*>(&(p))[0])

template <int BLOCK_SZ>
__global__ void mat_transpose_kernel_v3_5(const float* idata, float* odata, int M, int N) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ];

    int x = bx * BLOCK_SZ + tx * 4;
    int y = by * BLOCK_SZ + ty;

    if (x < N && y < M) {
        FETCH_FLOAT4(sdata[ty][tx * 4]) = FETCH_CFLOAT4(idata[y * N + x]);
    }
    __syncthreads();

    x = by * BLOCK_SZ + tx * 4;
    y = bx * BLOCK_SZ + ty;
    float tmp[4];
    if (x < M && y < N) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            tmp[i] = sdata[tx * 4 + i][ty];
        }
        FETCH_FLOAT4(odata[y * M + x]) = FETCH_FLOAT4(tmp);
    }
}

void mat_transpose_v3_5(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 32;
    dim3 block(BLOCK_SZ / 4, BLOCK_SZ);
    dim3 grid(Ceil(N, BLOCK_SZ), Ceil(M, BLOCK_SZ));
    mat_transpose_kernel_v3_5<BLOCK_SZ><<<grid, block>>>(idata, odata, M, N);
}
```

Version 3 是通过在行维度上迭代多次实现了每个线程处理多个元素的目的. 这里笔者尝试使用向量化访存的形式在列维度上让每个线程负责连续的多个元素.

在实现上, BLOCK_SZ 仍然是 32, 即线程块数据分片的大小保持 32×32, 而线程块的线程采取 32×8 的二维排布, 这是因为列维度上使用向量化访存一次读取 4 个元素.
但是, 向量化访存也带了一些问题, 首先向量化访存需要地址对齐, 因此不能使用 Version 2 中的 padding 方式, 因为 padding 的 1 个元素会导致访问元素并不是 4 个元素地址对齐的; 另一方面, 在从 SMEM 转置写入 GMEM 输出时, 是按列读取 SMEM 的, 无法直接使用向量化访存, 因此需要逐元素读取到寄存器后再向量化访存写入 GMEM.

| Version | 用时(us) | 内存带宽(GB/s) | 带宽利用率(%) | 加速比 |
|---------|----------|----------------|---------------|--------|
| v0      | 84.90    | 399.92         | 56.38         |        |
| v1      | 47.49    | 610.57         | 71.07         | 1.79   |
| v2      | 44.38    | 627.31         | 72.47         | 1.91   |
| v3      | 39.68    | 699.05         | 81.43         | 2.14   |
| v3.5    | 42.46    | 679.80         | 82.64         | 2.00   |

通过测试可以看出, Version 3.5 的性能相比 Version 2 有一定提升, 但并不如 Version 3., 受益于向量化访存, 带宽相比于 Version 2 也有一定提升, 但由于无法 padding 避免 bank conflict, 也导致其性能并不如 Version 3.

## Version 4. 减少条件分支
```c++
template <int BLOCK_SZ, int NUM_PER_THREAD>
__global__ void mat_transpose_kernel_v4(const float* idata, float* odata, int M, int N) {
    const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    __shared__ float sdata[BLOCK_SZ][BLOCK_SZ+1];

    int x = bx * BLOCK_SZ + tx;
    int y = by * BLOCK_SZ + ty;

    constexpr int ROW_STRIDE = BLOCK_SZ / NUM_PER_THREAD;

    if (x < N) {
        if (y + BLOCK_SZ <= M) {
            #pragma unroll
            for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
                sdata[ty + y_off][tx] = idata[(y + y_off) * N + x]; 
            }
        } else {
            for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
                if (ty + y_off < M) {
                    sdata[ty + y_off][tx] = idata[(y + y_off) * N + x];
                }
            }
        }
    }
    __syncthreads();

    x = by * BLOCK_SZ + tx;
    y = bx * BLOCK_SZ + ty;
    if (x < M) {
        if (y + BLOCK_SZ <= N) {
            #pragma unroll
            for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
                odata[(y + y_off) * M + x] = sdata[tx][ty + y_off];
            }
        } else {
            for (int y_off = 0; y_off < BLOCK_SZ; y_off += ROW_STRIDE) {
                if (y + y_off < N) {
                    odata[(y + y_off) * M + x] = sdata[tx][ty + y_off];
                }
            }
        }
    }
}

void mat_transpose_v4(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 32;
    constexpr int NUM_PER_THREAD = 4;
    dim3 block(BLOCK_SZ, BLOCK_SZ/NUM_PER_THREAD);
    dim3 grid(Ceil(N, BLOCK_SZ), Ceil(M, BLOCK_SZ));
    mat_transpose_kernel_v4<BLOCK_SZ, NUM_PER_THREAD><<<grid, block>>>(idata, odata, M, N);
}
```
Version 4 参考了 CUTLASS 中 $NCHW$ 与 $NHWC$ 格式转换的 kernel, 该 kernel 本质上就是 $C$ 与 $HW$ 两个维度的矩阵转置.
在实现上, Version 4 的 kernel 与 Version 3 的核心思路是一致的, 仍然是每个线程需要行维度上迭代多次. 不同的是, 该实现对分支语句的判断进行了更加细致的处理. 具体而言, 在 Version 3 中, 每个线程的每次行迭代都要进行 y + y_off 的判断, 即矩阵元素的范围检查, 但考虑大部分线程块的数据分片都是在矩阵内部的, 即不会越界, 那么执行多次范围检查就会比较多余. 在 Version 4 中, 会先检查 y + BLOCK_SZ <= M, 即如果该线程块的数据分片并不在矩阵边缘, 那么每次迭代时便无需再进行越界检查; 反之, 若数据分片位于矩阵边缘, 则需要和 Version 3 一样每次迭代时越界检查.
整体看来, 该实现虽然增加了代码复杂程度, 但会简化大部分线程块中迭代时的逻辑, 减少冗余的条件分支的判断次数.

| Version | 用时(us) | 内存带宽(GB/s) | 带宽利用率(%) | 加速比 |
|---------|----------|----------------|---------------|--------|
| v0      | 84.90    | 399.92         | 56.38         |        |
| v1      | 47.49    | 610.57         | 71.07         | 1.79   |
| v2      | 44.38    | 627.31         | 72.47         | 1.91   |
| v3      | 39.68    | 699.05         | 81.43         | 2.14   |
| v3.5    | 42.46    | 679.80         | 82.64         | 2.00   |
| v4      | 40.42    | 686.50         | 80.25         | 2.10   |

有意思的是, 在实际测试时, Version 4 的性能与 Version 3 很接近, 但与 Version 3 仍有略微的性能差距, 且带宽上也并没有 Version 3 高.

## 参考文献
An Efficient Matrix Transpose in CUDA C/C++ | NVIDIA Technical Blog
CUDA 编程入门之矩阵转置 - 知乎
CUDA学习(二)矩阵转置及优化(合并访问、共享内存、bank conflict) - 知乎
NVIDIA/cutlass - device_nchw_to_nhwc.h