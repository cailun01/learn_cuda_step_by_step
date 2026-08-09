# Kernel 2：按开发者思路逐步写出源码

> 全套笔记入口：[kernel2_README.md](kernel2_README.md)  
> 对应源码：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)（下文按焊装顺序抄写，与仓库一致）

读法：

```text
想实现的功能
    → 查厂商给了什么 API / C++ 有什么语法
    → 定形状与分工
    → 按依赖顺序把零件写成可跑的代码
```

参数表、PTX 字段见 [tutorial](kernel2_tma_tutorial.md) / [descriptors](kernel2_descriptors.md) / [compute_notes](kernel2_compute_notes.md)。本文只做 **从零逐步写出**。

---

## 0. 目标

在 Hopper 上算 `C = A @ B`（A row-major，B/C column-major；`bf16` 进、`f32` 累加、写回 `bf16`）：

1. 一个 thread block 负责一块 `BM×BN` 的 C；  
2. 沿 K 反复搬 A/B tile，Tensor Core 累加；  
3. GMEM→SMEM 用 **TMA**，乘加用 **wgmma**。

Kernel 2 刻意简化：**输出 tile = 一条 wgmma shape**（`64×64`，`m64n64k16`）。

---

## 1. 定形状 → 写出 Host 常量与 launch

| 决策 | 取值 | 原因 |
| --- | --- | --- |
| wgmma | `m64n64k16` | 一个 warp-group 一条指令的 C 块；K 一次吃 16 |
| `BM=BN=64` | 等于指令 M/N | 不必再切输出窗 |
| `BK=64` | `4×16` | 一次 TMA 搬满 `BK`；够 4 次 wgmma 使用 |
| `NUM_THREADS=128` | 1 个 warp-group | 匹配 wgmma |

先写命名空间、别名，以及 **定死常量并 launch** 的 `runKernel2`（map 稍后补）：

```cpp
namespace M2 {

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

// … 稍后补：make_smem_desc / wgmma 包装 / create_tensor_map / matmulKernel2 …

void runKernel2(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;

    // map 与 launch：见步骤 2、7
}

} // namespace M2

using M2::runKernel2;
```

约束：`M/N` 整除 64，`K` 整除 64；grid = `(M/BM)*(N/BN)`。

---

## 2. Host：建 tensor map（没有 map 就发不了 TMA）

**购物单：** `cuTensorMapEncodeTiled` → `CUtensorMap`；再 `cudaMalloc` + `cudaMemcpy` 上设备。

### 2.1 正确构建要遵循的原则

Tensor map 描述的是 **「整幅 GMEM 长什么样 + 每次抠多大 box + 写入 SMEM 怎么摆」**。填错任一维，TMA 会搬错地址或和 wgmma 对不齐。原则：

| # | 原则 | 含义 |
| --- | --- | --- |
| 1 | **最快维放 `globalDim[0]`** | 下标 +1 时地址只跳 1 个元素的那一维（row-major 的最后一维 / column-major 的第一维）。本仓库 A、B 在内存里 **K 都连续** → dim0 = K |
| 2 | **stride 与 `globalDim` 的下标指同一批轴；API 只收 `rank-1` 个** | `globalDim[0]`、`globalDim[1]`… 依次是「最快维、次快维…」。填 stride 时也按这个顺序理解：传给 API 的 `globalStrides[0]` 对应 **`globalDim[1]` 那一轴**加 1 时地址跳多少字节（`globalDim[0]` 步长固定为 1 个元素，不传）。无 padding 时 `globalStrides[0] = globalDim[0] * sizeof(T)`。源码 `gmem_prob_stride + 1`：本地数组多写了占位 `[0]=sizeof(bf16)`，**真正传进 API 的从 `[1]` 起** |
| 3 | **`boxDim` = 一次 TMA 落进 SMEM 的矩形** | 必须与 `__shared__` 缓冲一致；`boxDim[i] ≤ 256`；`boxDim[0]*sizeof(T)` 须为 **16 的倍数** |
| 4 | **给 wgmma 用 → `SWIZZLE_128B`，且卡 128B 上限** | `boxDim[0] * sizeof(T) ≤ 128`。本配置 `BK*sizeof(bf16)=64*2=128`，刚好顶格 |
| 5 | **map 写死布局与 box；kernel 只改坐标** | encode 时不定「第几块 tile」；device 上发起 TMA 时传角点坐标（如 `block_k_iter*BK`, `num_block_m*BM`） |
| 6 | **A/B 各一张 map** | 全局 shape 不同（`{K,M}` vs `{K,N}`），box 也不同（`{BK,BM}` vs `{BK,BN}`） |
| 7 | **Host encode → 上 device → 指针进 kernel** | `cuTensorMapEncodeTiled` 只在 Host；设备侧读的是拷过去的那份 |

字段逐步推导见 [descriptors](kernel2_descriptors.md)；最快维直觉见 [tutorial 附录 B](kernel2_tma_tutorial.md)。

### 2.2 标准流程（Host）

```text
① 弄清布局：元素类型、rank、谁是最快维 / 较慢维
② 填 globalDim：整幅矩阵各维长度（最快维在前）
③ 填 globalStrides：rank-1 个字节 stride（无 padding 用「上一维总长 × 元素字节」）
④ 填 boxDim / elementStrides：一次搬多大、SMEM 内是否跳着写（本仓库多为 {1,1,…}）
⑤ 选 interleave / swizzle / L2 / OOB（本仓库：NONE + SWIZZLE_128B + …）
⑥ cuTensorMapEncodeTiled → 得到 host 上的 CUtensorMap
⑦ cudaMalloc + cudaMemcpy → device；kernel 参数吃 const CUtensorMap*
⑧ （运行时）thread 0：cp_async_bulk_tensor_2d_…(smem, map, coord…) + barrier 等待
```

本仓库把 ①–⑥ 收进 `create_tensor_map`，⑦ 收进 `allocate_and_create_tensor_map`：

```cpp
template <int BlockMajorSize, int BlockMinorSize>
void create_tensor_map(CUtensorMap *tma_map, bf16* gmem_ptr, int blocks_height, int blocks_width) {
    void* gmem_address = (void*)gmem_ptr;
    uint64_t gmem_prob_shape[5] = {(uint64_t)BlockMinorSize*blocks_width, (uint64_t)BlockMajorSize*blocks_height, 1, 1, 1};
    uint64_t gmem_prob_stride[5] = {sizeof(bf16), sizeof(bf16) * BlockMinorSize*blocks_width, 0, 0, 0};
    uint32_t smem_box_shape[5] = {uint32_t(BlockMinorSize), uint32_t(BlockMajorSize), 1, 1, 1};
    uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        tma_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address, gmem_prob_shape,
        gmem_prob_stride + 1, smem_box_shape, smem_box_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    assert(result == CUDA_SUCCESS);
}

CUtensorMap *d_tma_map_A = 0;
CUtensorMap *d_tma_map_B = 0;
int _prev_m=0, _prev_n=0, _prev_k=0;

template <int BlockMajorSize, int BlockMinorSize>
__host__ static inline CUtensorMap* allocate_and_create_tensor_map(bf16* src, int blocks_height, int blocks_width) {
    CUtensorMap *tma_map_d;
    cudaMalloc(&tma_map_d, sizeof(CUtensorMap));
    CUtensorMap tma_map_host;
    create_tensor_map<BlockMajorSize, BlockMinorSize>(&tma_map_host, src, blocks_height, blocks_width);
    cudaMemcpy(tma_map_d, &tma_map_host, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    return tma_map_d;
}
```

和原则的对应（Kernel 2 数字）：

| 代码 | 对应 |
| --- | --- |
| `BlockMinorSize` / `blocks_width` | 最快维 tile 边长与块数 → `globalDim[0]=Minor*width`（A/B 都是 K） |
| `BlockMajorSize` / `blocks_height` | 较慢维 → `globalDim[1]`（A 为 M，B 为 N） |
| `smem_box_shape = {Minor, Major}` | box = `{BK, BM}` 或 `{BK, BN}`，对齐 `__shared__ sA/sB` |
| `SWIZZLE_128B` | 原则 4；对接后续 wgmma |
| `allocate_…` 里 host encode → H2D | 原则 7 / 流程 ⑥⑦ |

接上 `runKernel2`：A 用 `<BM,BK>`，B 用 `<BN,BK>`；首次创建后缓存，尺寸不变才复用。

```cpp
void runKernel2(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;

    if (!d_tma_map_A) {
        d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
        d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N / BN, K / BK);
        _prev_m = M;
        _prev_n = N;
        _prev_k = K;
    }
    // Assert cached values are of same size
    assert (M == _prev_m && N == _prev_n && K == _prev_k);
    matmulKernel2<
    /*BM*/ BM,
    /*BN*/ BN,
    /*BK*/ BK,
    /*WGMMA_M*/ 64,
    /*WGMMA_N*/ 64,
    /*WGMMA_K*/ 16,
    /*NUM_THREADS*/ NUM_THREADS>
    <<<(M/BM) * (N/BN), NUM_THREADS>>>(M, N, K, C, d_tma_map_A, d_tma_map_B);
}
```

### 2.3 Launch 各参数怎么算

CUDA 启动形态是：

```text
kernel<模板…><<<gridDim, blockDim[, dynamicSmem]>>>(实参…);
```

本仓库 Kernel 2 **没有**第三参（动态 SMEM）；静态 `__shared__` 已够。

#### （1）模板实参（编译期钉死 tile / 指令）

| 模板 | 取值 | 计算逻辑 |
| --- | --- | --- |
| `BM` / `BN` / `BK` | 64 / 64 / 64 | 一个 thread block 负责的 C 块 `BM×BN`；每轮 K 搬 `BK` |
| `WGMMA_M` / `WGMMA_N` | 64 / 64 | 等于 `BM`/`BN`：一条 `m64n64k16` 正好盖满输出 tile |
| `WGMMA_K` | 16 | 指令固定；与 `BK` 无关，由 PTX shape 决定 |
| `NUM_THREADS` | 128 | 1 个 warp-group = 4×32 |

#### （2）执行配置 `<<<gridDim, blockDim>>>`

| 配置 | 代码 | 计算逻辑 |
| --- | --- | --- |
| `gridDim.x` | `(M/BM) * (N/BN)` | C 在 M、N 上按 `BM×BN` 切成网格；**一维**展开：共需这么多 block。前提 `M%BM==0`、`N%BN==0` |
| `gridDim.y/z` | 默认 1 | 未用二维 grid |
| `blockDim.x` | `NUM_THREADS`（128） | 每 block 线程数 = 一个 warp-group |
| 动态 SMEM | 省略（=0） | `sA`/`sB` 是静态 `__shared__` |

例：`M=N=4096` → `gridDim.x = (4096/64)*(4096/64) = 64*64 = 4096` 个 block。

Device 侧把线性 `blockIdx.x` 还原成二维 tile 坐标（§3）：

```text
num_block_n = blockIdx.x % (N/BN)   // 沿 N 方向第几块
num_block_m = blockIdx.x / (N/BN)   // 沿 M 方向第几块
```

即：先沿 N 扫满一行 tile，再进下一行 M——与 `gridDim.x = (M/BM)*(N/BN)` 的行优先展开一致。

#### （3）kernel 函数实参

| 实参 | 来源 | 作用 |
| --- | --- | --- |
| `M, N, K` | 调用方 | 矩阵总尺寸；kernel 里算 `N/BN`、`K/BK` 等 |
| `C` | 调用方 | 输出基址（写回用）；**A/B 不进 kernel**，只编进 tensor map |
| `d_tma_map_A` / `d_tma_map_B` | 首次 `allocate_…` | 设备上的 map 指针 |

#### （4）建 map 时的块数（与 launch 配套，但不是 `<<<>>>` 的一部分）

| 调用 | 模板 / 块数 | 还原出的全局 shape |
| --- | --- | --- |
| A：`allocate…<BM, BK>(A, M/BM, K/BK)` | Major=`BM`，Minor=`BK`；height=`M/BM`，width=`K/BK` | `globalDim = {K, M}`，box=`{BK, BM}` |
| B：`allocate…<BN, BK>(B, N/BN, K/BK)` | Major=`BN`，Minor=`BK`；height=`N/BN`，width=`K/BK` | `globalDim = {K, N}`，box=`{BK, BN}` |

`K` 不出现在 `gridDim` 里：K 方向由 **每个 block 内部** `for (block_k_iter < K/BK)` 累加，不靠再开一维 grid。

---

## 3. Kernel 骨架：SMEM、累加器、本 block 坐标

### 开发思路

进 device 代码前，先回答三件事：

1. **中间结果放哪？** TMA 的目的地必须是 SMEM → 开 `sA`/`sB`。wgmma 的累加器在寄存器 → 每线程一个 `d`。  
2. **这个 block 算 C 的哪一块？** Host 只给了一维 `blockIdx.x`，要在入口还原成 `(num_block_m, num_block_n)`。  
3. **K 要跑几轮？** `num_blocks_k = K/BK`，后面主循环上界。

形状已在 Host 钉死，所以用**模板参数**带进 kernel（编译期常量，便于地址与展开）。`__launch_bounds__(NUM_THREADS)` 告诉编译器「最多这么多线程」，利于寄存器分配。

`alignas(128)`：TMA 128B swizzle / 对齐要求，缓冲起始地址按 128 字节对齐。  
`d` 的形状 `float[WGMMA_N/16][8]`：一条 `m64n64k16` 下，每线程持有的 accumulator fragment 槽位（共 32 个 float）；128 线程合起来盖满 `64×64`。`static_assert` 就是在编译期核对「人设没算错」。`memset(d,0)`：第一轮 K 前累加器清零。

参数里**没有 A/B 指针**：布局已在 tensor map 里；kernel 只拿 map + 坐标。

```cpp
template<int BM, int BN, int BK, int WGMMA_M, int WGMMA_N, int WGMMA_K, int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS) matmulKernel2(int M, int N, int K, bf16* C, const CUtensorMap* tensorMapA, const CUtensorMap* tensorMapB) {
    __shared__ alignas(128) bf16 sA[BM*BK];
    __shared__ alignas(128) bf16 sB[BK*BN];
    float d[WGMMA_N/16][8];
    static_assert(sizeof(d) * 128 == BM * BN * sizeof(float));
    memset(d, 0, sizeof(d));

    const int num_blocks_k = K / BK;
    int num_block_n = blockIdx.x % (N / BN);
    int num_block_m = blockIdx.x / (N / BN);

    // … barrier / K 循环 / store …
}
```

| 变量 | 开发者在算什么 |
| --- | --- |
| `sA[BM*BK]` / `sB[BK*BN]` | 一轮 K 要搬进的 A/B tile |
| `d[4][8]` | 本线程负责的 C fragment（整块 C 分散在 128 个线程的寄存器里） |
| `num_block_n/m` | 与 §2.3 的 `gridDim.x=(M/BM)*(N/BN)` 互逆：先沿 N 再沿 M |
| `num_blocks_k` | 主循环要累加多少个 K-tile |

---

## 4. 一次性：barrier 初始化

### 开发思路

TMA 是**异步**的：线程 0 发起拷贝后立刻返回，SMEM 未必已满。需要一种同步：

> 全 block 报到齐 **并且** 「约定字节数」的异步传输完成，才能读 SMEM 做 wgmma。

Hopper 上用 `cuda::barrier` 的 **transaction** 语义：`arrive_tx` 在报到的同时登记「还要等 N 字节」。A、B 两次独立拷贝 → **两个 barrier**（`barA`/`barB`），期望字节分别是 `sizeof(sA)` / `sizeof(sB)`。

`init(&bar, blockDim.x)`：本 phase 要凑齐 **128 次** arrive（每线程对每个 bar 一次，含 thread 0 的 `arrive_tx`）。  
`fence_proxy_async_shared_cta()`：在发起 TMA 之前，让本 CTA 对 SMEM 的更新对异步拷贝引擎可见（官方要求的 proxy fence）。只做一次，放在 K 循环外。  
`#pragma nv_diag_suppress …`：`__shared__ barrier` 带动态初始化，压制 nvcc 警告，不是功能开关。  
最后 `__syncthreads()`：保证全体看到 init 完成，再进主循环。

```cpp
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier barA;
    __shared__ barrier barB;

    if (threadIdx.x == 0) {
        init(&barA, blockDim.x);
        init(&barB, blockDim.x);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();
```

设计取舍：Kernel 2 同步模型尽量简单：每轮 K「搬完 → 算完 → 再搬」。

---

## 5. K 循环 — Load：TMA + 全员等待

### 开发思路

主循环每一轮要做：把当前 K-tile 的 A、B 搬进 `sA`/`sB`，再算。Load 段只解决「搬」。

**谁发起？** TMA 可由单线程启动拷贝引擎；让 `threadIdx.x == 0` 发两次 `cp_async_bulk_tensor_2d_global_to_shared`（A 一次、B 一次）。其余 127 个线程不参与算地址，只对 barrier `arrive` 凑齐计数。

**怎么等完？** 发起线程用 `barrier_arrive_tx(bar, 1, sizeof(s*))`：报到 + 登记事务字节；其他人 `bar.arrive()`。然后**每个线程**对自己的 token `wait`。门开条件 = 128 次 arrive **且** 字节数到齐。

**坐标怎么定？** map 已写死 box 大小；传入的是 tile **角点**（与 encode 时最快维在前一致）：

| 矩阵 | 坐标 `(dim0, dim1)` | 含义 |
| --- | --- | --- |
| A | `(block_k_iter*BK, num_block_m*BM)` | K 向第几条、M 向本 block 那一行 tile |
| B | `(block_k_iter*BK, num_block_n*BN)` | K 向同一条、N 向本 block 那一列 tile |

`wait` 后再 `__syncthreads()`：在进入 wgmma 前再挡一道，避免个别线程抢跑（本路径偏保守）。

```cpp
    barrier::arrival_token tokenA, tokenB;
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
        // Load
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
            tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
            tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(sB));
        } else {
            tokenA = barA.arrive();
            tokenB = barB.arrive();
        }
        barA.wait(std::move(tokenA));
        barB.wait(std::move(tokenB));
        __syncthreads();

        // Compute：见步骤 6
    }
```

读这段时抓住分工：**1 个生产者发起 TMA 并登记字节；127 个只报到；全员 wait。** 不是「每人都搬一块」。

---

## 6. K 循环 — Compute：descriptor + 4× wgmma

### 开发思路

SMEM 已满，要做 `d += A_tile[:,k] @ B_tile[k,:]`。Hopper 上选 **`wgmma.mma_async`**：一个 warp-group（128 线程）协作，从 **SMEM** 读 A/B，累加进寄存器 `d`。

硬件不吃裸 `bf16*`，要两样东西：

1. **64-bit matrix descriptor**（`make_smem_desc`）：SMEM 地址 + LBO/SBO + 「与 TMA 一致的 128B swizzle」位。`__cvta_generic_to_shared` 把通用指针转成共享空间地址再编码。  
2. **异步 MMA 的编排**：`wgmma.fence` → 若干 `mma_async` → `commit_group` → `wait_group`。fence 保证此前对描述符/寄存器的写入对后续 wgmma 可见；commit/wait 把一批异步 MMA 收束。

C++ 没有更高层封装覆盖这条路径 → 用 `asm volatile` 包成 `warpgroup_*` / `wgmma64`。`wgmma64` 的模板参数对应 PTX 的 scale/transpose 立即数；本仓库固定 `<1,1,1,0,0>`：累加进 D、A/B 不转置。

```cpp
__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) { return (((x) & 0x3FFFF) >> 0x4); }

__device__ uint64_t make_smem_desc(bf16* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
    desc |= 1llu << 62; // 128B swizzle
    return desc;
  }


__device__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ void warpgroup_wait() {
    static_assert(N >= 0 && N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

template<int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ void wgmma64(float d[4][8], bf16* sA, bf16* sB) {
    uint64_t desc_a = make_smem_desc(&sA[0]);
    uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
        " %32,"
        " %33,"
        " %34, %35, %36, %37, %38;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
          "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
          "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
          "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(ScaleD)), "n"(int32_t(ScaleA)),
          "n"(int32_t(ScaleB)), "n"(int32_t(TransA)), "n"(int32_t(TransB)));
}
```

位域（16 / 1024 / bit62）细节 → [descriptors](kernel2_descriptors.md)。开发阶段只需记住：**desc 的 swizzle 必须和 TMA encode 时的 `SWIZZLE_128B` 一致**，否则读到的 SMEM 布局和硬件写进去的对不上。

### 焊进主循环：为何是 4 次、指针怎么挪

一条 `m64n64k16` 只吃 **K=16**；本轮 TMA 已搬来 **BK=64** → 同一份 `sA`/`sB` 上沿 K 发 4 次，指针步进 `WGMMA_K`：

```text
&sA[0], &sA[16], &sA[32], &sA[48]   （sB 同步）
```

四次都写同一个 `d`（`ScaleD=1` 表示累加，不是覆盖）。包一层 fence → 4×mma → commit → `wait<0>`（等到 group 内未完成数为 0）。

```cpp
        // Compute
        warpgroup_arrive();
        wgmma64<1, 1, 1, 0, 0>(d, &sA[0], &sB[0]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[WGMMA_K], &sB[WGMMA_K]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[2*WGMMA_K], &sB[2*WGMMA_K]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[3*WGMMA_K], &sB[3*WGMMA_K]);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
```

外层 `block_k_iter` 换下一截 K 时，`d` **不清零**——整段 K 的部分和都加在同一组寄存器里，最后一次性 store。

---

## 7. Store：按 fragment 写回 column-major C

### 开发思路

K 循环结束后，`d` 里已是本 block 负责的那块 C（`f32`）。Kernel 2 **故意朴素**：不用 TMA store / `stmatrix`，每人按 **wgmma accumulator 布局**把持有的 8 个槽位写成 `bf16` 全局元素。

要算的只有：

1. **本线程的 `(row, col)`** —— 由 `tid → lane/warp` 按 PTX fragment 公式映射（查表/抄参考实现，不是随意编号）。  
2. **本 block 在 C 里的基址** —— C 是 column-major：`C + n*M + m`；tile 角点用 `num_block_n*BN`、`num_block_m*BM`。  
3. **`IDX(i,j)`** —— 相对 tile 的 `(i,j)` 换成线性下标：`(j)*M + (i)`（再加 `m_it/n_it` 窗偏置，留给更大 tile；本配置窗退化为 1）。

```cpp
    // Store
    {
        int tid = threadIdx.x;
        int lane = tid % 32;
        int warp = tid / 32;
        uint32_t row = warp*16 + lane / 4;
        bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

        for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
            for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
                for (int w = 0; w < WGMMA_N/16; ++w) {
                    int col = 16*w + 2*(tid % 4);
                    #define IDX(i, j) ((j + n_it*WGMMA_N)*M + ((i) + m_it*WGMMA_M))

                    block_C[IDX(row, col)] = d[w][0];
                    block_C[IDX(row, col+1)] = d[w][1];
                    block_C[IDX(row+8, col)] = d[w][2];
                    block_C[IDX(row+8, col+1)] = d[w][3];
    
                    block_C[IDX(row, col+8)] = d[w][4];
                    block_C[IDX(row, col+9)] = d[w][5];
                    block_C[IDX(row+8, col+8)] = d[w][6];
                    block_C[IDX(row+8, col+9)] = d[w][7];

                    #undef IDX
                }
            }
        }
    }
```

| 决策 | 原因 |
| --- | --- |
| `lane = tid%32`，`warp = tid/32` | 128 线程 = 4 个 warp；fragment 按 warp/lane 规定行列 |
| 每人写 `d[w][0..7]` 到 `row/row+8` × `col..col+9` | 硬件规定的 8 槽布局，不是任意打包 |
| 保留 `m_it/n_it` 循环 | 与 blog / 后续更大 tile 同构；当前 `BM=BN=64` 时各只跑 1 次，真正扫的是 `w`（N 上每 16 列一组） |

公式逐步对照 → [compute_notes §5](kernel2_compute_notes.md)。开发阶段把 Store 当成 **「协议落地」**：算对坐标即可，优化留给后面的 kernel。

---

## 8. 拼起来：与仓库一致的完整文件

下面按 **仓库文件顺序** 汇总（逻辑顺序仍是 §1→§7；文件里 helper 靠前、kernel 居中、`runKernel2` 在后）。

```cpp

namespace M2 {

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) { return (((x) & 0x3FFFF) >> 0x4); }

__device__ uint64_t make_smem_desc(bf16* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;
    desc |= matrix_descriptor_encode(addr);
    desc |= matrix_descriptor_encode((uint64_t)16) << 16;
    desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
    desc |= 1llu << 62; // 128B swizzle
    return desc;
  }


__device__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ void warpgroup_wait() {
    static_assert(N >= 0 && N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

template <int BlockMajorSize, int BlockMinorSize>
void create_tensor_map(CUtensorMap *tma_map, bf16* gmem_ptr, int blocks_height, int blocks_width) {
    void* gmem_address = (void*)gmem_ptr;
    uint64_t gmem_prob_shape[5] = {(uint64_t)BlockMinorSize*blocks_width, (uint64_t)BlockMajorSize*blocks_height, 1, 1, 1};
    uint64_t gmem_prob_stride[5] = {sizeof(bf16), sizeof(bf16) * BlockMinorSize*blocks_width, 0, 0, 0};
    uint32_t smem_box_shape[5] = {uint32_t(BlockMinorSize), uint32_t(BlockMajorSize), 1, 1, 1};
    uint32_t smem_box_stride[5] = {1, 1, 1, 1, 1};

    CUresult result = cuTensorMapEncodeTiled(
        tma_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address, gmem_prob_shape,
        gmem_prob_stride + 1, smem_box_shape, smem_box_stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    assert(result == CUDA_SUCCESS);
}

CUtensorMap *d_tma_map_A = 0;
CUtensorMap *d_tma_map_B = 0;
int _prev_m=0, _prev_n=0, _prev_k=0;

template <int BlockMajorSize, int BlockMinorSize>
__host__ static inline CUtensorMap* allocate_and_create_tensor_map(bf16* src, int blocks_height, int blocks_width) {
    CUtensorMap *tma_map_d;
    cudaMalloc(&tma_map_d, sizeof(CUtensorMap));
    CUtensorMap tma_map_host;
    create_tensor_map<BlockMajorSize, BlockMinorSize>(&tma_map_host, src, blocks_height, blocks_width);
    cudaMemcpy(tma_map_d, &tma_map_host, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    return tma_map_d;
}

template<int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ void wgmma64(float d[4][8], bf16* sA, bf16* sB) {
    uint64_t desc_a = make_smem_desc(&sA[0]);
    uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
        " %32,"
        " %33,"
        " %34, %35, %36, %37, %38;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
          "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
          "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
          "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(ScaleD)), "n"(int32_t(ScaleA)),
          "n"(int32_t(ScaleB)), "n"(int32_t(TransA)), "n"(int32_t(TransB)));
}

template<int BM, int BN, int BK, int WGMMA_M, int WGMMA_N, int WGMMA_K, int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS) matmulKernel2(int M, int N, int K, bf16* C, const CUtensorMap* tensorMapA, const CUtensorMap* tensorMapB) {
    __shared__ alignas(128) bf16 sA[BM*BK];
    __shared__ alignas(128) bf16 sB[BK*BN];
    float d[WGMMA_N/16][8];
    static_assert(sizeof(d) * 128 == BM * BN * sizeof(float));
    memset(d, 0, sizeof(d));

    const int num_blocks_k = K / BK;
    int num_block_n = blockIdx.x % (N / BN);
    int num_block_m = blockIdx.x / (N / BN);
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier barA;
    __shared__ barrier barB;

    if (threadIdx.x == 0) {
        init(&barA, blockDim.x);
        init(&barB, blockDim.x);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    barrier::arrival_token tokenA, tokenB;
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
        // Load
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
            tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
            tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(sB));
        } else {
            tokenA = barA.arrive();
            tokenB = barB.arrive();
        }
        barA.wait(std::move(tokenA));
        barB.wait(std::move(tokenB));
        __syncthreads();
    
        // Compute
        warpgroup_arrive();
        wgmma64<1, 1, 1, 0, 0>(d, &sA[0], &sB[0]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[WGMMA_K], &sB[WGMMA_K]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[2*WGMMA_K], &sB[2*WGMMA_K]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[3*WGMMA_K], &sB[3*WGMMA_K]);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
    }

    // Store
    {
        int tid = threadIdx.x;
        int lane = tid % 32;
        int warp = tid / 32;
        uint32_t row = warp*16 + lane / 4;
        bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

        for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
            for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
                for (int w = 0; w < WGMMA_N/16; ++w) {
                    int col = 16*w + 2*(tid % 4);
                    #define IDX(i, j) ((j + n_it*WGMMA_N)*M + ((i) + m_it*WGMMA_M))

                    block_C[IDX(row, col)] = d[w][0];
                    block_C[IDX(row, col+1)] = d[w][1];
                    block_C[IDX(row+8, col)] = d[w][2];
                    block_C[IDX(row+8, col+1)] = d[w][3];
    
                    block_C[IDX(row, col+8)] = d[w][4];
                    block_C[IDX(row, col+9)] = d[w][5];
                    block_C[IDX(row+8, col+8)] = d[w][6];
                    block_C[IDX(row+8, col+9)] = d[w][7];

                    #undef IDX
                }
            }
        }
    }
}


void runKernel2(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;

    if (!d_tma_map_A) {
        d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
        d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N / BN, K / BK);
        _prev_m = M;
        _prev_n = N;
        _prev_k = K;
    }
    // Assert cached values are of same size
    assert (M == _prev_m && N == _prev_n && K == _prev_k);
    matmulKernel2<
    /*BM*/ BM,
    /*BN*/ BN,
    /*BK*/ BK,
    /*WGMMA_M*/ 64,
    /*WGMMA_N*/ 64,
    /*WGMMA_K*/ 16,
    /*NUM_THREADS*/ NUM_THREADS>
    <<<(M/BM) * (N/BN), NUM_THREADS>>>(M, N, K, C, d_tma_map_A, d_tma_map_B);
}

} // namespace M2

using M2::runKernel2;
```

---

## 9. 两条管道（回顾）

```text
  Host                         Device (每个 thread block)
 ─────                        ─────────────────────────
  encode A/B tensor map ──►  线程0: TMA 2D GMEM→sA/sB
                              全 block: barrier wait
                                         │
                                         ▼
                              warp-group: wgmma 读 sA/sB → d[]
                                         │  (K 维多轮)
                                         ▼
                              各线程: d[] → C (GMEM store)
```

| 管道 | Kernel 2 |
| --- | --- |
| TMA | 与 compute **串行**（等满再算） |
| wgmma | 指令内异步；对下一轮 TMA 仍同步屏障 |

---

## 10. 和深挖笔记怎么配合

| 卡在哪 | 去哪 |
| --- | --- |
| map 参数 / 最快维 | [descriptors](kernel2_descriptors.md) |
| `arrive_tx` / barrier | [compute_notes](kernel2_compute_notes.md) §2–§3 |
| `make_smem_desc` 位域 | [descriptors](kernel2_descriptors.md) |
| fragment 写回公式 | [compute_notes](kernel2_compute_notes.md) §5 |
| TMA 背景 | [tutorial](kernel2_tma_tutorial.md) |

后续 Kernel 3+ 可按同一节奏：**增量目标 → 购物单 → 逐步贴出改写后的源码 → 全文汇总**。
