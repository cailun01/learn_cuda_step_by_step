# Kernel 2：Tensor Map 与 SMEM Matrix Descriptor

> 全套笔记入口：[kernel2_README.md](kernel2_README.md)  
> 若要按「硬件管道 → 数据流」连贯阅读，请先看教程：[kernel2_tma_tutorial.md](kernel2_tma_tutorial.md)。本文是对话式深挖笔记。

**阅读地图**

| 你卡在… | 去哪读 |
| --- | --- |
| 跟一遍 kernel 主路径 | [kernel2_tma_tutorial.md](kernel2_tma_tutorial.md) §2–§4 → [kernel2_compute_notes.md](kernel2_compute_notes.md) |
| tensor map / `cuTensorMapEncodeTiled` 参数 | 本文「怎么用」+「逐步读 create_tensor_map」 |
| `make_smem_desc` / LBO/SBO / 位运算 | 本文后半「`make_smem_desc`」整节（完整版；tutorial 附录仅为速查） |
| barrier / wgmma 异步 | [kernel2_compute_notes.md](kernel2_compute_notes.md) §2、§4 |

对应代码：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)（`create_tensor_map` / `allocate_and_create_tensor_map`；`make_smem_desc`）。

Blog：[Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)（Kernel 2 提到 TMA，但未展开 tensor map）。本文根据 CUDA Programming Guide（TMA / async copies）与 PTX / Driver API 补充。

**本地文档根路径**（下文相对此根）：  
`/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/`

## Tensor Map 是什么

**Tensor map**（`CUtensorMap`）是 Hopper 上 TMA（Tensor Memory Accelerator）用来描述「整块多维矩阵怎么摆、每次搬哪一块」的 **128 字节 opaque（不透明）描述符**。

- PTX：tensor-map 是 128-byte opaque object，可位于 `.const` / `.param` / `.global`，描述 tensor 属性与访问属性。
- 多维 TMA 拷贝（`cp.async.bulk.tensor`）**必须**依赖它；一维连续 bulk copy 则只需指针 + 长度，不需要 tensor map。
- 因为是 opaque，只能通过 CUDA API（如 `cuTensorMapEncodeTiled`）创建，再由 PTX/TMA 指令消费，不应手改内部位域。

设备端发起拷贝时，只传 **tensor map + 起始坐标**，不再手算多维地址与 swizzle。

### 什么是 opaque（不透明）

文档里说 tensor map 是 *opaque object*，意思不是“看不清”或“加密了”，而是编程接口上的约定：

**你拿得到这块 128 字节内存，但 CUDA 不向你公开其内部字段布局；你也不应去读/写里面的某个 bit 或某个 `uint64` 字段。**

对比两种对象：

| | 透明（transparent）结构体 | Opaque（不透明）对象 |
| --- | --- | --- |
| 例子 | `struct { int width; int height; }` | `CUtensorMap`、`FILE*`、`cudaStream_t` |
| 你能做什么 | 直接读 `obj.width`、改字段 | 只能整块传递，用官方 API 创建/修改 |
| 内部布局 | 头文件写明，稳定可依赖 | 未文档化；换 CUDA 版本可能变 |

对本代码的含义：

1. Host 上调用 `cuTensorMapEncodeTiled(...)`，把维度、stride、swizzle 等**参数**交给驱动，由驱动填进那 128 字节。
2. 你得到的是一个“黑盒句柄”：可以 `cudaMemcpy` 到 device、当作 kernel 参数传进去、交给 `cp.async.bulk.tensor` 使用。
3. 不要自己 `reinterpret_cast` 成结构体去抠“第几个字节是基址”——那不属于稳定 API；若要改基址等字段，应走官方接口（如 PTX `tensormap.replace`），而不是手改内存。

一句话：**opaque = 只认官方入口，不认内部布局。**

## Tensor Map 解决什么问题

一维连续拷贝只需指针和长度；二维及以上还要告诉硬件：

- 全局矩阵的维度、stride、元素类型
- 每次搬进 SMEM 的 box（tile）大小
- SMEM 里要不要 swizzle（给 wgmma 用）

这些都编码进 tensor map。之后 kernel 里只需：

```cpp
cde::cp_async_bulk_tensor_2d_global_to_shared(
    &sA[0], tensorMapA, k_coord, m_coord, barA);
```

硬件按 map + 坐标算出 GMEM 源、SMEM 目标，并按 swizzle 写入。

PTX 侧对应（概念形态；目的地空间可以是 `shared::cta` 或 `shared::cluster`）：

```text
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
    [dstMem], [tensorMap, {tensorCoords}], [mbar];
```

操作数是 `[tensorMap, tensorCoords]`。  
**与本仓库一致：** `cde::cp_async_bulk_tensor_2d_global_to_shared` 经 `cuda::ptx::cp_async_bulk_tensor(space_cluster, space_global, …)` 落到 **`shared::cluster`**（见 [kernel2_tma_tutorial.md](kernel2_tma_tutorial.md) §1.2 证据）。Programming Guide 示例里也常见 `shared::cta`——二者都是合法目的地空间，不要误以为源码与「cta 示例」矛盾。

## Tensor Map 怎么用：`cuTensorMapEncodeTiled` 实操

目标：在 Host 上填一张「地图」，告诉 TMA：

1. 全局里有一块多大的矩阵（`globalDim` + `globalStrides`）
2. 每次从里面抠多大的矩形 tile（`boxDim`）
3. 抠到 SMEM 时要不要 swizzle（`swizzle`）

Kernel 里再只给 **tile 左上角坐标**，硬件就会把那一块搬进 SMEM。

### 接口签名（Driver API）

```cpp
CUresult cuTensorMapEncodeTiled(
    CUtensorMap*           tensorMap,       // 输出：填好的 opaque 描述符
    CUtensorMapDataType    tensorDataType,  // 元素类型
    cuuint32_t             tensorRank,      // 维数，1~5；二维矩阵填 2
    void*                  globalAddress,   // GMEM 基址，需 16B 对齐
    const cuuint64_t*      globalDim,       // 长度 = rank；各维元素个数
    const cuuint64_t*      globalStrides,   // 长度 = rank-1；后几维的字节 stride
    const cuuint32_t*      boxDim,          // 长度 = rank；一次拷贝的 box 大小
    const cuuint32_t*      elementStrides,  // 长度 = rank；遍历步长（元素单位）
    CUtensorMapInterleave  interleave,
    CUtensorMapSwizzle     swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);
```

官方 Programming Guide 的关键例子（二维 row-major `HEIGHT × WIDTH`）如下。  
本地文档路径：`cuda_skill/references/cuda-guide/04-special-topics/async-copies.md`（小节 *Using TMA to transfer multi-dimensional arrays* → **Creation**）。

```cpp
uint64_t size[2]   = {GMEM_WIDTH, GMEM_HEIGHT};           // 最快维在前
uint64_t stride[1] = {GMEM_WIDTH * sizeof(int)};          // 只有 rank-1 个
uint32_t box_size[2] = {SMEM_WIDTH, SMEM_HEIGHT};         // 每次搬进 SMEM 的矩形
uint32_t elem_stride[2] = {1, 1};
```

**最容易踩坑的两点：**

1. **维度顺序：最快维排在下标 0。**（什么是最快维，见下一小节。）  
   对 row-major `A[m][k]`，内存地址 = `m * K + k`，所以 `globalDim = {K, M}`，不是 `{M, K}`。
2. **`globalStrides` 只有 `rank - 1` 个元素。**  
   它描述的是「维 1、维 2、…」相对基址的字节跨度，**不包含维 0**（维 0 的跨度固定是元素大小）。二维时只需 1 个值：一行（或一列）跨多少字节。

### 什么是「最快维」？它和 row/column-major 什么关系？

**术语来源（官方）：**  
「最快维」是对 CUDA Programming Guide 原文 ***fastest moving dimension*** 的中译，出现在 TMA / `cuTensorMapEncodeTiled` 一节：

> Note the order of the parameters: **the fastest moving dimension comes first.**  
> —— *CUDA C++ Programming Guide*, § Using TMA to transfer multi-dimensional arrays（本地副本：`cuda-guide/04-special-topics/async-copies.md`）

同文档里还有相近说法：

- 线程索引：*the first index `x` moves the fastest*
- C++ 多维数组：*the last index moves the fastest*

PTX 在 swizzle 等处则常用 ***innermost dimension***（最内维），含义通常同一类：地址变化最密的那一维。

Driver API（`cuTensorMapEncodeTiled` 参数表）本身只写 `globalDim` / `globalStrides`，**不单独定义** “fastest dimension” 这个专有名词；顺序约定以 Programming Guide 上面那句为准。

「最快维」不是数学上的某个特殊轴，而是 **按内存地址怎么走** 来说的：

> **下标 +1 时，内存地址增加最少（通常只加 1 个元素）的那一维，叫最快维（官方英文：fastest moving dimension；亦可称 innermost dimension）。**

反过来：下标 +1 时地址跳一大步（一整行或一整列）的，叫较慢维。

#### 用地址公式看

二维矩阵逻辑上是 `A[行][列]`，但物理上是一长串连续字节。两种常见布局：

**Row-major（行主序）**：一行挨着一行存。

```text
逻辑：  A[0][0] A[0][1] A[0][2] ... A[0][K-1] | A[1][0] A[1][1] ...
地址：  0       1       2       ... K-1         | K       K+1     ...

公式：  addr = m * K + k
```

- `k` 加 1 → 地址 +1 → **`k` 是最快维**
- `m` 加 1 → 地址 +K → `m` 是较慢维

**Column-major（列主序）**：一列挨着一列存。

```text
逻辑：  A[0][0] A[1][0] A[2][0] ... A[M-1][0] | A[0][1] A[1][1] ...
地址：  0       1       2       ... M-1         | M       M+1     ...

公式：  addr = k * M + m    （若把维度叫 m、k；更一般：addr = col * nrows + row）
```

- `m`（行）加 1 → 地址 +1 → **行是最快维**
- `k`（列）加 1 → 地址 +M → 列是较慢维

所以：

| 布局 | 最快维 | 较慢维 | 地址公式（二维） |
| --- | --- | --- | --- |
| row-major | **列**（第二个下标） | 行 | `row * ncols + col` |
| column-major | **行**（第一个下标） | 列 | `col * nrows + row` |

**row/column-major 回答的是「谁连续存放」；最快维就是那个连续存放的轴。**  
官方那句 *fastest moving dimension comes first* 的意思是：填 `globalDim` 时，把「地址跳得最密」的那一维放在 `[0]`。

#### 对照本仓库的 A / B

文章约定：**A 是 row-major `M×K`，B 和 C 是 column-major。**

对 A（row-major，`addr = m * K + k`）：

```text
最快维 = K 维  →  globalDim[0] = K
较慢维 = M 维  →  globalDim[1] = M
globalStrides[0] = K * sizeof(bf16)   // m+1 时地址跨过一整行
```

对 B（column-major，形状可看成 `K×N`，`addr = n * K + k`）：

```text
最快维 = K 维  →  globalDim[0] = K
较慢维 = N 维  →  globalDim[1] = N
globalStrides[0] = K * sizeof(bf16)   // n+1 时地址跨过一整列
```

两种布局下 **最快维碰巧都是 K**，所以 A、B 的 tensor map 都把 K 放在 dim0——这不是巧合公式，而是两边内存里 K 方向都是连续的。

#### 和 C / NumPy 用语的对应

如果你写过 C 的二维数组或 NumPy：

| 说法 | 同一件事 |
| --- | --- |
| 最快维 / fastest-moving | 下标变一点，地址变一点 |
| innermost dimension | 多维数组最里面那一层（C 里最后一维） |
| unit-stride dimension | stride = 1 个元素的那一维 |
| row-major 的最后一维 | 就是最快维 |
| column-major 的第一维 | 就是最快维 |

一句话：**先问「内存里谁挨着谁」→ 挨着的那一维就是最快维 → 填进 `globalDim[0]`。**

### 逐步读 `create_tensor_map`

```cpp
template <int BlockMajorSize, int BlockMinorSize>
void create_tensor_map(CUtensorMap *tma_map, bf16* gmem_ptr,
                       int blocks_height, int blocks_width) {
```

模板参数约定：

| 名字 | 含义 | 对 A | 对 B |
| --- | --- | --- | --- |
| `BlockMinorSize` | 最快维上的 tile 边长 | `BK` | `BK` |
| `BlockMajorSize` | 次快维上的 tile 边长 | `BM` | `BN` |
| `blocks_width` | 最快维被切成几块 | `K/BK` | `K/BK` |
| `blocks_height` | 次快维被切成几块 | `M/BM` | `N/BN` |

于是全局尺寸可以还原为：

```text
globalDim[0] = BlockMinorSize * blocks_width   // 最快维总长
globalDim[1] = BlockMajorSize * blocks_height  // 次快维总长
```

#### 1）`globalDim`（整幅矩阵有多大）

```cpp
uint64_t gmem_prob_shape[5] = {
    (uint64_t)BlockMinorSize * blocks_width,   // dim0
    (uint64_t)BlockMajorSize * blocks_height,  // dim1
    1, 1, 1};
```

对 A、`M=N=K=4096`、`BM=BK=64`：

```text
blocks_width  = K/BK = 64
blocks_height = M/BM = 64
globalDim     = {64*64, 64*64} = {4096, 4096} = {K, M}
```

数组写成 5 个元素只是习惯写法；`tensorRank=2` 时 API 只读前 2 个。

#### 2）`globalStrides`（怎么从一行走到下一行）

```cpp
uint64_t gmem_prob_stride[5] = {
    sizeof(bf16),                                      // [0] 占位，不会传给 API
    sizeof(bf16) * BlockMinorSize * blocks_width,      // [1] 真正的 stride
    0, 0, 0};

// 调用时传 gmem_prob_stride + 1  → 只交出 { K * sizeof(bf16), ... }
```

为什么 `+ 1`？因为 API 要的是长度为 `rank-1` 的数组。二维时：

```text
globalStrides[0] = globalDim[0] * sizeof(bf16) = K * 2
```

含义：坐标从 `(x, y)` 走到 `(x, y+1)`，指针要加 `K * 2` 字节。  
`gmem_prob_stride[0] = sizeof(bf16)` 是作者多写的占位，**没有传进 API**。

等价、更清晰的写法：

```cpp
uint64_t globalStrides[1] = { (uint64_t)BlockMinorSize * blocks_width * sizeof(bf16) };
// cuTensorMapEncodeTiled(..., globalStrides, ...);
```

#### 3）`boxDim`（一次 TMA 搬多大）

```cpp
uint32_t smem_box_shape[5] = {
    uint32_t(BlockMinorSize),   // 最快维：BK
    uint32_t(BlockMajorSize),   // 次快维：BM 或 BN
    1, 1, 1};
```

这就是 SMEM 目的地矩形。对 A：`boxDim = {BK, BM} = {64, 64}`。  
文档约束：`boxDim[0] * sizeof(element)` 须是 16 的倍数；且 `boxDim[i] ≤ 256`。

#### 4）`elementStrides`（遍历步长）

```cpp
uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};
```

全是 1 = 稠密、连续取每个元素。若某维填 2，会隔一个取一个（例如只取复数实部）。本 kernel 用不到。

#### 5）其余枚举

| 实参 | 本代码取值 | 何时关心 |
| --- | --- | --- |
| `tensorDataType` | `BFLOAT16` | 元素类型 |
| `tensorRank` | `2` | 二维矩阵 |
| `interleave` | `NONE` | 卷积 NHWC 交织布局才用 |
| `swizzle` | `128B` | 给 wgmma 的 SMEM 布局；普通拷贝可 `NONE` |
| `l2Promotion` | `NONE` | 可选放大 L2 请求粒度 |
| `oobFill` | `NONE` | 坐标越界时填 0 / 特殊 NaN |

对 wgmma：`SWIZZLE_128B` 几乎是标配；且要求 `boxDim[0] * sizeof(bf16) ≤ 128`。这里 `64 * 2 = 128`，刚好卡在上限。

### 代入数字：创建 A 的 map

```cpp
// runKernel2 里：
allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
// 即 create_tensor_map<64, 64>(..., blocks_height=M/BM, blocks_width=K/BK)
```

设 `M=K=4096`，则：

```text
globalAddress = A
tensorRank    = 2
globalDim     = {4096, 4096}          // {K, M}
globalStrides = {8192}                // K * 2 bytes
boxDim        = {64, 64}              // {BK, BM}
elementStrides= {1, 1}
swizzle       = 128B
```

直观图：

```text
全局 A（逻辑上看成 4096×4096，最快维 = K 向右）：

  m\k   0        64       128      ...    4095
   0  ┌────┬────┬────┬───┐
      │tile│    │    │   │   ← 每次 TMA 搬 64×64
  64  ├────┼────┼────┼───┤
      │    │    │    │   │
 ...  └────┴────┴────┴───┘
```

### Kernel 里坐标怎么填

TMA 2D 调用的最后两个整数坐标，顺序与 `globalDim` 一致：`(dim0, dim1)` = `(k, m)`。

```cpp
cp_async_bulk_tensor_2d_global_to_shared(
    &sA[0], tensorMapA,
    block_k_iter * BK,   // dim0 起点 = k
    num_block_m * BM,    // dim1 起点 = m
    barA);
```

例子：`num_block_m=1`、`block_k_iter=2` → 坐标 `(128, 64)` → 搬 A 中 `m∈[64,128), k∈[128,192)` 那一块进 `sA`。

**map 里已经写死了 box 大小和全局布局；坐标只决定「从哪一格开始抠」。**

### Host 侧如何创建 A/B 的 map

```cpp
d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N / BN, K / BK);
```

- A：`BlockMajorSize=BM`，`BlockMinorSize=BK` → 整幅 `{K, M}`，box `{BK, BM}`
- B：`BlockMajorSize=BN`，`BlockMinorSize=BK` → 整幅 `{K, N}`，box `{BK, BN}`  
  （本仓库 B 为 column-major，内存里同样是 K 最快，所以 dim0 仍是 K。）

### Device 侧完整同步模式

```cpp
if (threadIdx.x == 0) {
    cde::cp_async_bulk_tensor_2d_global_to_shared(
        &sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
    tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
} else {
    tokenA = barA.arrive();
}
barA.wait(std::move(tokenA));
```

单线程发起 TMA，其余线程对 barrier `arrive`，再一起 `wait` 等传输完成。

### 自己写一个 map 的检查清单

1. 画清楚矩阵在内存里谁是最快维 → 放进 `globalDim[0]`
2. `globalStrides[0] = globalDim[0] * sizeof(T)`（无 padding 时）
3. `boxDim` = 你 `__shared__` 缓冲区对应的矩形，且满足对齐 / ≤256
4. 需要给 wgmma 用 → `SWIZZLE_128B`，并保证 `boxDim[0]*sizeof(T) ≤ 128`
5. Host encode → 拷到 device → kernel 里只改坐标

## 生命周期（本文件的做法）

1. Host 用 `cuTensorMapEncodeTiled` 填好 `CUtensorMap`
2. `cudaMalloc` + `cudaMemcpy` 拷到 device 全局内存
3. Kernel 参数吃 `const CUtensorMap*`，发起 TMA，用 barrier 等完成

### 为什么需要两个 `CUtensorMap`：`tma_map_host` 与 `tma_map_d`

对应代码：`allocate_and_create_tensor_map`（约 53–62 行）。

```cpp
CUtensorMap *tma_map_d;
cudaMalloc(&tma_map_d, sizeof(CUtensorMap));
CUtensorMap tma_map_host;
create_tensor_map<...>(&tma_map_host, src, blocks_height, blocks_width);
cudaMemcpy(tma_map_d, &tma_map_host, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
return tma_map_d;
```

因为 **编码在 Host，使用在 Device**，所以要两个对象各管一段：

| 变量 | 在哪 | 作用 |
| --- | --- | --- |
| `tma_map_host` | Host 栈上 | 给 `cuTensorMapEncodeTiled` 填：驱动在 CPU 侧把维度/stride/swizzle 写进这 128 字节 |
| `tma_map_d` | Device 全局内存（`cudaMalloc`） | Kernel 里 TMA 指令要读的那份 map；`cudaMemcpy` 把 host 填好的内容拷过去 |

```text
Host:  encode → tma_map_host
         ↓ cudaMemcpy H2D
Device: tma_map_d  ← kernel 参数 / 指针用这份
```

不能只用一个的原因：

1. **`cuTensorMapEncodeTiled` 是 Host/Driver API**，本路径不能在 device 上直接对 device 指针 encode。
2. **Kernel 跑在 GPU 上**，发起 `cp.async.bulk.tensor` 时必须能访问到 device 可见的 map；栈上的 `tma_map_host` GPU 读不到。

一句话：`tma_map_host` = 填写用的临时副本；`tma_map_d` = 给 GPU 用的持久副本（函数返回的也是它）。

官方更推荐的传参方式：

1. `const __grid_constant__ CUtensorMap` 内核参数（首选）——可把 host 上 encode 好的 map 直接当参数传进 kernel，不必自己 `cudaMalloc` 一份
2. `__constant__` + `cudaMemcpyToSymbol`
3. 全局内存指针（本仓库用法）：首次使用前文档要求对 tensormap 做 fence；本代码在创建后不再修改 map，并配合 barrier / `__syncthreads__`

本仓库选 **global 指针 + 首次缓存**，是为简化教学 launch，不是性能最优做法；生产代码更常见 `__grid_constant__`。

`allocate_and_create_tensor_map` 还把返回的 `tma_map_d` 缓存在 `d_tma_map_A` / `d_tma_map_B`，并用 `_prev_m/n/k` 断言后续调用尺寸不变——因为 map 里绑死了基址与全局 shape。限制细节见 [kernel2_tma_tutorial.md](kernel2_tma_tutorial.md) §7。

## `make_smem_desc`：给 wgmma 用的 SMEM 矩阵描述符

对应代码：`examples/matmul/matmul_2.cuh` 约 7–18 行。

```cpp
__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) {
    return (((x) & 0x3FFFF) >> 0x4);
}

__device__ uint64_t make_smem_desc(bf16* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
    desc |= 1llu << 62; // 128B swizzle
    return desc;
}
```

源码里写成 `0x` 后面 **16 个 `0`**，是因为 `desc` 是 `uint64_t`（64 位）。十六进制里 1 个数字 = 4 bit，写满 64 位需要 \(64/4 = 16\) 个十六进制数字。这和 `uint64_t desc = 0;` 完全等价，只是把「64 位全 0」写清楚，方便后面用 `|=` 往各个位段里塞字段。

### 它解决什么

`wgmma.mma_async` 读 SMEM 里的 A/B 时，不能只传 `bf16*`。PTX 要求一个 64-bit **matrix descriptor**，里面编码：

- 矩阵在 SMEM 的起始地址
- leading / stride 字节跨度（**LBO / SBO**，见下一小节）
- swizzle 模式

`wgmma64` 里就是这样用的：

```cpp
uint64_t desc_a = make_smem_desc(&sA[0]);
uint64_t desc_b = make_smem_desc(&sB[0]);
// wgmma.mma_async ... desc_a, desc_b, ...
```

和 tensor map 分工：

| | `CUtensorMap` | `make_smem_desc` 的返回值 |
| --- | --- | --- |
| 给谁用 | TMA（GMEM ↔ SMEM） | wgmma（SMEM → Tensor Core） |
| 在哪创建 | Host（`cuTensorMapEncodeTiled`） | Device |
| 大小 | 128 字节 opaque | 64 bit 寄存器值 |

### 官方格式（PTX）

出处：PTX ISA *Asynchronous Warpgroup Level Matrix Multiply-Accumulate* → **Matrix Descriptor Format**  
（本地：`ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md`）

| 位域 | 含义 |
| --- | --- |
| 13–0 | `encode(SMEM 起始地址)` |
| 29–16 | `encode(LBO)` leading dimension byte offset |
| 45–32 | `encode(SBO)` stride dimension byte offset |
| **51–49** | **Matrix base offset**（3 bit；除 no-swizzle 外的 swizzle 模式可用；本仓库 `make_smem_desc` **未写**，保持 0） |
| 63–62 | swizzle：0=无, **1=128B**, 2=64B, 3=32B |

#### 为什么是 `encode(x) = (x & 0x3FFFF) >> 4`？

WGMMA 用的 SMEM 操作数要求 **至少 16 字节对齐**，因此有效地址的最低 4 bit **恒为 0**，不携带信息。描述符若按「字节地址」原样存储，会浪费位宽、可表示范围变小。

硬件约定：地址 / LBO / SBO 都按 **16B 为单位**压缩进字段——先截到低 18 bit（`& 0x3FFFF`），再右移 4（`>> 4`），等价于「丢掉恒为 0 的低 4 bit，只存 ÷16 后的值」。解码时硬件再左移 4 恢复字节量级。

#### bits 51–49：Matrix base offset

PTX 在 swizzle 模式下还可填 **matrix base offset**（与 swizzle 原子对齐有关）。本仓库写死 `desc` 其它字段后 **不设置 51–49**（保持 0），对当前 `BM=BK=64` + 128B swizzle 的教学布局足够。若换更绕的 SMEM 摆法或非 0 base，需查 PTX *Matrix Descriptor Format* / *base offset* 小节，不能照抄本文件的 `make_smem_desc`。

### leading / LBO / SBO 是什么？

先分清三个层次的说法：

#### 1）日常线性代数里的 *leading dimension*（导维 / 主跨度）

在 BLAS 里常写作 `lda`、`ldb`：二维数组在一维内存里，**沿着“连续存的那一维”走完一整行（或一整列）后，跳到下一行（列）要跨过多少个元素**。

例：row-major 的 `A[M][K]`，一行有 `K` 个元素，则 leading dimension 往往就是 `K`（以元素计）。  
这和前面说的「最快维长度」是同一类信息：**告诉硬件/库“第二维怎么跳”。**

#### 2）PTX 里的 LBO、SBO（官方术语）

出处：PTX *Major-ness supported by Strides*（同上 `9.7.15.5` 文档）。

wgmma 从 SMEM 读矩阵时，需要 **两种** 字节跨度，官方分别叫：

| 缩写 | 官方全称 | 直观含义 |
| --- | --- | --- |
| **LBO** | **L**eading dimension **B**yte **O**ffset | 沿 *leading dimension*（主方向 / major 方向）走一步，地址加多少**字节** |
| **SBO** | **S**tride dimension **B**yte **O**ffset | 沿另一个方向（stride dimension）走一步，地址加多少**字节** |

也就是说：不是只有一个 stride，而是「主方向一步」和「次方向一步」各一个偏移。具体哪一步算 LBO、哪一步算 SBO，取决于矩阵是 **K-major** 还是 **MN-major**，以及有没有 swizzle——PTX 用表格逐项定义（例如 K-major + swizzle 时 LBO 常 *not used, assumed to be 1*）。

本仓库代码里：

```cpp
desc |= matrix_descriptor_encode((uint64_t)16) << 16;    // LBO 相关字段
desc |= matrix_descriptor_encode((uint64_t)1024) << 32;  // SBO = 1024 字节
```

对应描述符的 bits 29–16 / 45–32。读代码时把它们当成：**告诉 wgmma「在这块 swizzle 过的 SMEM 里，两个方向各跳多远」**，不必先背完整张 PTX 表。

#### SBO = 1024 怎么算出来的？

本 kernel：`sA` / 相关 SMEM tile 在逻辑上是 **64×64 bf16**（`BM×BK` 或对称的 B tile）。K-major 下，PTX 对 SBO 的一种定义是：从「前 8 行」到「下一组 8 行」的字节跨度（或等价地，沿 K 方向跳过 8 列宽的一段——与 swizzle 原子一致）。

手算（与 Hamza Kernel 7 / 本仓库常数一致）：

```text
一列：64 个 bf16 × 2 字节 = 128 字节
沿 K 跳 8 列：8 × 128 = 1024 字节  →  代码里的 SBO
```

LBO 字段写 `16`（编码后常为 1）：在 **K-major + 128B swizzle** 下，PTX 对 LBO 常写 *not used, assumed to be 1*；与 TMA `CU_TENSOR_MAP_SWIZZLE_128B` 配套。

本仓库写死 **LBO 编码前为 16、SBO 为 1024**：仅对 **BK=64、128B swizzle、K-major** 成立。若改 `BM/BK` 或 swizzle 模式，必须按 PTX *Major-ness supported by Strides* 表重算，不能照抄这两个常数。

#### 3）和「最快维」的关系（避免混）

| 概念 | 回答的问题 |
| --- | --- |
| 最快维 | GMEM/逻辑矩阵里，谁的下标 +1 地址 +1（给 **TMA tensor map** 定 `globalDim[0]`） |
| leading dimension / LBO·SBO | SMEM 里 wgmma 原子布局的两个跨度（给 **matrix descriptor**） |

TMA 的 swizzle 和 wgmma 的 LBO/SBO 必须配套；本 kernel 两边都选 **128B swizzle**，再填固定的 LBO/SBO 编码。

编码公式与代码一致（官方原文）：

```text
matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
```

### 位运算小抄：`&`、`>>`、`<<`、`|=`

这段代码在拼一个 64-bit 整数的不同「格子」（位域）。把 `desc` 想成 64 个开关排成一排（bit 0 在最右，bit 63 在最左），四个符号分别是：

- **`&`（按位与）**：两个数逐位都为 1 才得 1；常用来**只保留某些位、清掉其它位**（mask）。
- **`>>`（右移）**：所有位向右挪；`x >> 4` 对无符号整数约等于 **÷16**（丢掉最低 4 位）。
- **`<<`（左移）**：所有位向左挪；`x << 16` 把 `x` **挪到从第 16 位开始的位置**。
- **`|`（按位或）**：`a | b` 逐位合并——某一位只要 `a` 或 `b` 有一边是 1，结果该位就是 1；两边都是 0 才是 0。用来把几组位拼进同一个整数（不是加法，不会进位）。
- **`|=`（按位或并赋值）**：`desc |= v` 等价于 `desc = desc | v`：先做上面的 `|`，再写回 `desc`；效果是把 `v` 里为 1 的位**写进** `desc`，其它位不动。

#### `&`：戴口罩，只留需要的位

```cpp
x & 0x3FFFF
```

`0x3FFFF` 二进制是低 18 个 1。结果 = `x` 的最低 18 位，更高位全清零。  
用途：地址/跨度可能很宽，描述符字段只有 14 位有效载荷，先截断再编码。

#### `>>` / `<<`：平移

```text
假设某个值的低几位是 ... 0001 0000  （十进制 16）

16 >> 4  →  ... 0000 0001  （变成 1，相当于 ÷16）
1  << 16 →  把 1 挪到 bit 16 的位置（其它位为 0）
1  << 62 →  把 1 挪到 bit 62（swizzle 字段的低位）
```

在本函数里：

- `encode` 里的 `>> 4`：写入描述符字段的是「字节偏移右移 4 位」（即 ÷16），不是原始字节数。  
  出处：PTX ISA *Matrix Descriptor Format* 中的公式  
  `matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4`，  
  以及同节示例表里的 *Encoding of LBO/SBO in descriptor | (LBO/SBO) >> 4 = …*  
  （本地：`ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md`，约 “Matrix Descriptor Format” 一小节）。
- `<< 16` / `<< 32` / `<< 62`：把已经算好的小整数，**搬到描述符规定的位段**上。

#### `|` 和 `|=`：按位“合并”，不是普通加法

先记住两件事：

1. **`|` 是运算符**（算出一个新值）：`a | b`
2. **`|=` 是“算完写回左边”**：`a |= b` **完全等价于** `a = a | b`

所以搞懂 `|` 就够了；`|=` 只是懒得再写一遍左边变量。

##### `|` 怎么算：每一位单独看，有一个是 1 结果就是 1

用 4 位二进制举例（和十进制加减无关）：

```text
  a = 0100   （只有第 2 位是 1）
  b = 0001   （只有第 0 位是 1）
a|b = 0101   （两处 1 都保留）
```

再对比：

```text
  a = 0101
  b = 0001
a|b = 0101   （第 0 位两边都是 1，结果仍是 1；不会变成 2）
```

和 `+` 的差别：

| 对比项 | 加法 `+` | 按位或（竖线运算符） |
| --- | --- | --- |
| 进位吗 | 会（1+1=2，可能进位） | 不会（两边同为 1 时结果仍是 1） |
| 典型用途 | 算数量 | **把几组“开关/标志位”合并进同一个整数** |

生活比喻：`desc` 是一排电灯开关。  
`desc | v` = 把 `v` 里拨到“开”的那些灯打开；本来就是开的保持开；`v` 里是关的灯不动。

##### 用在 `make_smem_desc` 里

```cpp
uint64_t desc = 0;                          // 64 个位全是 0（全关）
desc |= encode(addr);                       // 等价于 desc = desc | encode(addr)
desc |= encode(16) << 16;                   // 再合并 LBO
desc |= encode(1024) << 32;                 // 再合并 SBO
desc |= 1llu << 62;                         // 再打开 bit 62（128B swizzle）
```

第一步若写成不缩写的形式：

```cpp
desc = desc | encode(addr);
// 即：desc = 0 | encode(addr);  → 结果就是 encode(addr)
```

为什么可以反复 `|=` 叠字段？因为每次右操作数经 `<<` 后，**只在自己的位段有 1，其它位都是 0**：

```text
第 1 次：...0000 0000 0000 [地址...]     只动低位
第 2 次：...0000 [LBO....] 0000 0000     只动 16..29
第 3 次：...[SBO....] 0000 0000 0000     只动 32..45
第 4 次：01.... 0000 0000 0000 0000     只动 bit 62
用 | 合并后 → 各段拼在同一个 desc 里
```

若两个值在同一位都想写 1，`|` 仍是 1（不会进位搞乱）；本函数各字段位域不重叠，所以很安全。  
`1llu` 的 `ll` 表示 64 位字面量，避免 `1 << 62` 在 32 位 `int` 上溢出。

对照一张示意（只画关键位）：

```text
bit:  63 62 ... 45........32 ... 29........16 ... 13.........0
desc:  0  1 ... [  SBO 字段  ] ... [  LBO 字段  ] ... [ 地址字段 ]
              ↑ << 32 放这里      ↑ << 16 放这里      ↑ 不移位
```

### 逐行在干什么

1. `__cvta_generic_to_shared(ptr)`：泛型 `bf16*` → **32-bit SMEM 字节地址**  

   CUDA C++ 指针是「泛型」的，**不显式编码地址空间**（global / shared / …）。WGMMA 是硬件指令，要的是「共享内存里的具体字节地址」，不能直接拿泛型指针去 encode——必须先 `__cvta_generic_to_shared`。
2. `encode(addr)` → 填入 bits 13–0（`desc |= ...`，无需再移位；见上文「为何 >> 4」）
3. `encode(16) << 16` → LBO 字段（编码后为 1；部分 K-major + swizzle 布局下 PTX 写 *LBO encoding = 1 (assumed)*）
4. `encode(1024) << 32` → SBO = 1024 字节（字段存 `1024 >> 4 = 64`；手算见上）
5. `1llu << 62` → **128B swizzle**，与 TMA 的 `CU_TENSOR_MAP_SWIZZLE_128B` 对齐  
6. bits **51–49**（matrix base offset）本函数保持 0，未写入

### 一句话

**把 SMEM 指针 + 布局（跨度、128B swizzle）打包成 wgmma 能吃的 64-bit 描述符。**  
TMA 负责把 tile 搬进 SMEM；`make_smem_desc` 告诉 Tensor Core 怎么从这块 SMEM 里读去做乘加。


## 和 Kernel 2 整体的关系

Kernel 2 的性能跃迁来自三件事一起上：

1. **wgmma** Tensor Core 做 `m64n64k16` 乘加（输入靠 `make_smem_desc` 描述 SMEM 布局）
2. **TMA** 把 A/B tile 从 GMEM 搬到 SMEM（带 128B swizzle；布局靠 `CUtensorMap`）
3. **CUDA barrier** 同步 TMA 完成

Tensor map 是第 2 步的「静态配置」：没有它，多维、带 swizzle 的 TMA 无法发起。Kernel 循环里变化的只是 tile 坐标。SMEM 描述符则是第 1 步每次 wgmma 调用时，告诉硬件「从 SMEM 哪里、按什么跨度读」。

## 一句话

**Tensor map = 给 TMA 的 GMEM↔SMEM“地图”；`make_smem_desc` = 给 wgmma 的 SMEM“读法”。**  
Kernel 对 TMA 只改坐标，对 wgmma 用描述符指向当前 SMEM tile。
