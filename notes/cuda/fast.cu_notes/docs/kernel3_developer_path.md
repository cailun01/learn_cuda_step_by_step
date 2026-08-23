# Kernel 3：按开发者思路从 Kernel 2 放大 tile

> 走读对照：[kernel3_larger_tiles.md](kernel3_larger_tiles.md)  
> 对应源码：[`examples/matmul/matmul_3.cuh`](../examples/matmul/matmul_3.cuh)  
> 实现基线：[kernel2_developer_path.md](kernel2_developer_path.md)（下文假定 Kernel 2 已能跑）

读法与 Kernel 2 相同：

```text
想多交付什么
    → 形状 / 分工改什么
    → 新动用哪些 API / 语法
    → 实现步骤哪一步被改写
```

TMA / barrier / `make_smem_desc` 的契约不在本文重写；只写 **相对 Kernel 2 的决策**。细节见 [kernel3_larger_tiles.md](kernel3_larger_tiles.md)。

---

## 0. 增量目标

Kernel 2 已经交付：一个 thread block 用 TMA 搬入 A/B，用 wgmma 累加，再把寄存器里的 **accumulator fragment** 用普通全局存储写回 C（不用 TMA Store / `stmatrix`）。下文称这种写回为 **按 fragment 布局的标量 Store**。刻意简化是 **输出 tile = 一条 wgmma 指令的 shape**（`64×64`，`m64n64k16`）。

Kernel 3 要多交付的只有一件事：

> **一个 thread block 负责更大的 C**（`128×128`），用多条、N 维更宽的 wgmma 拼满，从而提高算术强度、减少 grid 里的 block 数。

不换管道：仍是「TMA 完成后再计算」、仍无 producer/consumer、仍按 fragment 做标量 Store。Blog 数字：约 **423 TFLOPs**（Kernel 2 ~317）。

相对 Kernel 2 的实现步骤（①–⑥），改动如下：

```text
① 形状：BM/BN 64→128；WGMMA_N 64→128；线程数仍 128
② Host 上的 CUtensorMap：一次 TMA 拷贝的矩形（boxDim）随输出 tile 变大（填参原则不变）
③ 骨架：静态 SMEM → 动态 extern；累加器从 2 维变成 3 维
④ barrier 初始化：不变
⑤a Load：坐标公式不变；arrive_tx 字节按 BM/BN 重算
⑤b Compute：4 次手写 wgmma64 → m_it×k_it 循环 + wgmma<WGMMA_N>
⑥ Store：沿 N 的分组循环 w 从 4 次改为 8 次；行偏移改由变量 yo 计算
```

---

## 1. 定形状（没有形状就没法选指令）

开发者此时问的不是「怎么改循环」，而是：**输出 tile 放大后，单条 wgmma 无法覆盖整块 C，应沿哪些维分块？**

| 决策 | Kernel 2 | Kernel 3 | 为什么这样定 |
| --- | --- | --- | --- |
| 输出 tile | `BM=BN=64` | **`BM=BN=128`** | 一块 C 变成 4×；同规模 grid 约 1/4 |
| K tile | `BK=64` | **64（不变）** | 仍一次 TMA 搬满一块 K；`64/16=4` 次 wgmma |
| 一条 wgmma | `m64n64k16` | **`m64n128k16`** | Blog：优先选用较大的 N，并令 **`BN = WGMMA_N`**，不必再沿 N 用 `n_it` 分块 |
| 线程数 | 128 | **仍 128** | 仍 1 个 warp-group。Compute 里的 `B_WG_M` / `wg_idx` 按「可有多组」写了公式，但 **`runKernel3` 的启动配置仍是 128 线程，没有启动第二组** |
| 每线程累加器 | 32 float | **128 float** | 全体线程寄存器中的 float 个数 = `BM×BN`；寄存器用量约 4× |

约束立刻更新：`M/N` 被 **128** 整除，`K` 仍被 64 整除；`gridDim.x = (M/128)*(N/128)`。

M 方向上，单条指令的高度是 `WGMMA_M=64`，而 `BM=128`，因此每个 warp-group 要沿 M **分 2 个子块**（循环变量 `m_it`）：

```text
B_WG_M = BM / (NUM_THREADS / 128) = 128 / 1 = 128
m_it 次数 = B_WG_M / WGMMA_M = 2
k_it 次数 = BK / WGMMA_K     = 4
每轮 K 的 wgmma 条数 = 2 × 4 = 8（每条为 n128）
```

N 方向**不再用 `n_it` 分块**：选定 `WGMMA_N = BN = 128` 后，一条指令在 N 上覆盖整个输出 tile。

先写 Host 常量骨架（`CUtensorMap` / 动态 SMEM 稍后补）：

```cpp
namespace M3 {

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

void runKernel3(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;
    // map、SetAttribute、launch：见 §3
}

} // namespace M3
```

---

## 2. 新增接口与语法（相对 Kernel 2）

未改动的接口：`cuTensorMapEncodeTiled`、`cde::cp_async_bulk_tensor_2d_…`、`barrier` / `arrive_tx`、`make_smem_desc`、PTX `wgmma.fence` / `commit` / `wait`、按 fragment 布局的标量 Store。

新增加的只有这些：

| 需求 | 选用 |
| --- | --- |
| tile 变大后 SMEM 不再写死在编译期 | `struct SMem` + **`extern __shared__`** + launch 的 **动态共享内存字节数（第三参）** |
| 超过（或为后续预留）48 KB 静态上限 | **`cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, sMemSize)`** |
| 同一套 kernel 按 `WGMMA_N` 选择指令宽度 | 分别封装 `wgmma32/64/128/192/256`，再用 **`wgmma<WGMMA_N,…>` 在编译期分发**（当前配置走 128） |
| 量化 Load / Compute / Store | 模板参数 `DBG`（debug）+ `clock()` + 可选设备缓冲 `DB`（debug buffer） |

`make_smem_desc`（128B swizzle、LBO=16、SBO=1024）**一字未改**——TMA 仍按同样规则把 tile 摆进 SMEM，只是矩形更大。

---

## 3. Host：`CUtensorMap` 随 tile 更新，再声明动态 SMEM

### 3.1 tensor map：原则不变，数字变

Host 上的 **`CUtensorMap`** 描述整幅 GMEM 布局，以及 **一次 TMA 拷进 SMEM 的矩形**（API 参数名 `boxDim`，下文称 TMA box）。构建原则仍见 [kernel2_developer_path.md](kernel2_developer_path.md) §2.1（最快维在前、stride 与 shape 同轴、`boxDim` 等于 SMEM 矩形、`SWIZZLE_128B`）。  
`create_tensor_map` / `allocate_and_create_tensor_map` 与 Kernel 2 **同构**，只把模板从 `<64,64>` 换成 `<BM,BK>` / `<BN,BK>`：

```cpp
if (!d_tma_map_A) {
    d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
    d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N / BN, K / BK);
    _prev_m = M; _prev_n = N; _prev_k = K;
}
assert(M == _prev_m && N == _prev_n && K == _prev_k);
```

| | Kernel 2 | Kernel 3 |
| --- | --- |
| A 的 `globalDim` / TMA box（`boxDim`） | `{K,M}` / `{64,64}` | `{K,M}` / **`{BK,BM}={64,128}`** |
| B 的 `globalDim` / TMA box（`boxDim`） | `{K,N}` / `{64,64}` | `{K,N}` / **`{BK,BN}={64,128}`** |

`boxDim[0]*sizeof(bf16) = 64*2 = 128`，仍卡在 128B swizzle 上限——**放大的是较慢维（M/N），不是最快维 K**。这是有意的：K 仍 64，才能继续用同一套 swizzle。

### 3.2 动态 SMEM：三处字节必须对齐

开发者决策：以后 tile / `QSIZE` 还会再增大，静态 `__shared__ bf16 sA[BM*BK]` 不够灵活。Kernel 3 先改成动态入口（本配置 32 KB **未超过** 48 KB 静态可移植上限，主要为后续 kernel 预留写法）。

```cpp
template <int BM, int BN, int BK>
struct SMem {
    alignas(128) bf16 A[BM*BK];
    alignas(128) bf16 B[BK*BN];
};
```

```text
sizeof(SMem<128,128,64>) = 128×64×2 + 64×128×2 = 32768
```

`barA`/`barB` **不能**放进 `SMem`（源码注释），仍用静态 `__shared__ barrier`。

Host 侧：

```cpp
auto* kernel = DB ? matmulKernel3<BM, BN, BK, NUM_THREADS, true>
                  : matmulKernel3<BM, BN, BK, NUM_THREADS, false>;
size_t sMemSize = sizeof(SMem<BM, BN, BK>);
cudaCheck(cudaFuncSetAttribute(
    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sMemSize));
kernel<<<(M/BM) * (N/BN), NUM_THREADS, sMemSize>>>(
    M, N, K, C, d_tma_map_A, d_tma_map_B, DB);
```

| 配置 | 计算逻辑 |
| --- | --- |
| `gridDim.x` | `(M/128)*(N/128)`：C 按更大 tile 切开 |
| `blockDim.x` | 128：仍一个 warp-group |
| 动态 SMEM（第三参） | `sizeof(SMem)` = SetAttribute = kernel 里 `extern` 入口 |
| `DBG` / `DB` | `DBG` = 模板开关（debug）；`DB` = 设备上的计时缓冲（debug buffer）。`DB != nullptr` 时实例化 `DBG=true` 版本，两套 kernel 各调用一次 `SetAttribute` |

`K` 仍不进 grid：每个 block 内部 `for (block_k_iter < K/BK)`。

---

## 4. Kernel 骨架：动态入口、三维累加器、本 block 坐标

### 开发思路

进 device 前仍回答 Kernel 2 的三件事，外加两件新的：

1. SMEM 从哪来？→ `extern __shared__ SMem<…> s`，再取出 `s.A` / `s.B`。  
2. 寄存器累加器如何存下整块 `128×128` 的 C？→ 每线程一个三维数组 `d[m_it][w][8]`，三维分别是：沿 M 的子块下标、沿 N 每 16 列一组的下标、该组内 8 个 fragment 槽。128 个线程合在一起，float 个数等于 `BM×BN`。  
3. 若以后有多个 warp-group，M 怎么切？→ `B_WG_M`、`wg_idx`（当前 128 线程时退化为整块）。

```cpp
template<int BM, int BN, int BK, int NUM_THREADS, bool DBG>
__global__ void __launch_bounds__(NUM_THREADS)
matmulKernel3(int M, int N, int K, bf16* C,
              const CUtensorMap* tensorMapA, const CUtensorMap* tensorMapB, int *DB) {
    constexpr int WGMMA_M = 64, WGMMA_K = 16, WGMMA_N = BN;
    constexpr int B_WG_M = BM / (NUM_THREADS / 128);
    extern __shared__ SMem<BM, BN, BK> s;
    bf16 *sA = s.A;
    bf16 *sB = s.B;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier barA, barB;
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    static_assert(sizeof(d) * NUM_THREADS == BM * BN * sizeof(float));
    memset(d, 0, sizeof(d));

    const int num_blocks_k = K / BK;
    int num_block_n = blockIdx.x % (N / BN);
    int num_block_m = blockIdx.x / (N / BN);
    // … barrier / K 循环 / store …
}
```

| 变量 | 当前配置（128 线程） | 开发者在算什么 |
| --- | --- | --- |
| `WGMMA_N=BN` | 128 | 一条指令在 N 方向覆盖整个输出 tile |
| `B_WG_M` | 128 | 本 warp-group 负责的 M 高度 |
| `d[2][8][8]` | 128 float/线程 | `m_it` 2 个子块 × `w` 8 组 × 每组 8 个 fragment 槽 |
| `static_assert` | `128×128×4` 字节 | 全体线程的 `d` = 整块 C 的 float 容量 |
| `num_block_m/n` | 与 Kernel 2 同公式 | 一维 `blockIdx.x` 还原二维 tile |

`wg_idx` 放在 barrier init 之后取：`int wg_idx = threadIdx.x / 128;`（当前恒为 0）。

---

## 5. Barrier + Load：协议不变，字节按新 tile 填

### 开发思路

同步模型照抄 Kernel 2：线程 0 `init` 两个 barrier → `fence_proxy_async_shared_cta` → `__syncthreads`；每轮 K 线程 0 发两次 TMA，全体线程 `wait`，**等 TMA 完成后再计算**。

唯一要改的是 **`arrive_tx` 的期望字节**：不能再写 `sizeof(sA)`（`sA` 现在是指针，不是数组）。按矩形重算：

```cpp
if (threadIdx.x == 0) {
    init(&barA, blockDim.x);
    init(&barB, blockDim.x);
    cde::fence_proxy_async_shared_cta();
}
__syncthreads();
int wg_idx = threadIdx.x / 128;

barrier::arrival_token tokenA, tokenB;
for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
    if (threadIdx.x == 0) {
        cde::cp_async_bulk_tensor_2d_global_to_shared(
            &sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
        tokenA = cuda::device::barrier_arrive_tx(barA, 1, BK*BM*sizeof(bf16));
        cde::cp_async_bulk_tensor_2d_global_to_shared(
            &sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
        tokenB = cuda::device::barrier_arrive_tx(barB, 1, BK*BN*sizeof(bf16));
    } else {
        tokenA = barA.arrive();
        tokenB = barB.arrive();
    }
    barA.wait(std::move(tokenA));
    barB.wait(std::move(tokenB));
    __syncthreads();
    // Compute：见 §6
}
```

| | Kernel 2 | Kernel 3 |
| --- | --- | --- |
| A 的 `arrive_tx` | `sizeof(sA)` = 8 KB | **`BK*BM*2` = 16 KB** |
| B 的 `arrive_tx` | `sizeof(sB)` = 8 KB | **`BK*BN*2` = 16 KB** |
| TMA 坐标 | `(k*BK, m*BM)` / `(k*BK, n*BN)` | **公式相同**，只是 `BM/BN` 变成 128 |

`DBG=true` 时，在 `wait` 之后用 `clock()` 累加 Load 所用周期；`DBG=false` 时可忽略这段。

---

## 6. Compute：大 tile 拆成 wgmma 网格

### 6.1 先准备辅助函数：按 `WGMMA_N` 分发

Kernel 2 只封装了 `wgmma64`。输出 tile 的 N 变大后，再按 PTX 封装 `wgmma32/128/192/256`（`d` 的第一维 = `N/16`），用模板在编译期选择其中一条：

```cpp
template<int WGMMA_N, int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ inline void wgmma(float d[WGMMA_N/16][8], bf16* sA, bf16* sB) {
    static_assert(WGMMA_N == 32 || WGMMA_N == 64 || WGMMA_N == 128
               || WGMMA_N == 192 || WGMMA_N == 256);
    if constexpr (WGMMA_N == 256) wgmma256<1, 1, 1, 0, 0>(d, sA, sB);
    if constexpr (WGMMA_N == 192) wgmma192<1, 1, 1, 0, 0>(d, sA, sB);
    if constexpr (WGMMA_N == 128) wgmma128<1, 1, 1, 0, 0>(d, sA, sB);
    if constexpr (WGMMA_N == 64)  wgmma64<1, 1, 1, 0, 0>(d, sA, sB);
    if constexpr (WGMMA_N == 32)  wgmma32<1, 1, 1, 0, 0>(d, sA, sB);
}
```

当前 `WGMMA_N=128` → 只实例化 **`wgmma128` → `m64n128k16`**。源码另有 `wgmma16`，**未接入**分发器。  
`make_smem_desc` / `warpgroup_arrive` / `commit` / `wait` 与 Kernel 2 相同，此处不重复贴 PTX。

### 6.2 写入 K 循环：沿 M 分块、沿 K 步进、N 由一条指令覆盖

Blog 伪代码有 `m_it` / `n_it` / `k_it` 三重循环。本仓库选定 `BN=WGMMA_N` 后 **去掉 `n_it`**，变成：

```text
fence
for m_it in 0 .. B_WG_M/64 - 1:          // 2 次：覆盖本 warp-group 的 M
    sA 基址移到第 m_it 个高度为 64 的子块
    for k_it in 0 .. BK/16 - 1:          // 4 次：处理完本轮 SMEM 中的 K
        wgmma<N>(d[m_it], sA[k_it*16], sB[k_it*16])
commit; wait<0>
```

```cpp
        warpgroup_arrive();
        #pragma unroll
        for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
            bf16 *wgmma_sA = sA + BK*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
            #pragma unroll
            for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(
                    d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[k_it*WGMMA_K]);
            }
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
```

`wgmma_sA` 公式在 `wg_idx=0` 时退化为 `sA + m_it * BK * WGMMA_M`（与 blog 一致）。  
`sB` 不随 `m_it` 改变：同一份 `BK×BN` 供两个 M 子块共用。  
`ScaleD=1`：同一组 `d[m_it]` 上沿 K 累加；外层 `block_k_iter` 进入下一块 K 时 **`d` 不清零**。

| Blog | 本仓库 |
| --- | --- |
| `m_it` 遍历 `BM` | 遍历 `B_WG_M`（单组时 = `BM`） |
| `n_it` 遍历 `BN` | **无**（`WGMMA_N=BN`） |
| `k_it` 遍历 `BK` | `4` |
| `d[m][n][…]` | `d[m_it][w][8]`，`w < 8` |

---

## 7. Store：按 fragment 写满更宽的 N

### 开发思路

协议与 Kernel 2 相同：**每个线程**持有 8 个 fragment 槽，写到 `row/row+8` 与 `col..col+9`。变的是 **要覆盖多少个子块**：

- `m_it` 循环 2 次，加上行偏移 `yo`，覆盖 128 行；  
- `w` 循环 8 次（`128/16`），覆盖 128 列；  
- 没有 `n_it`（N 已由一条 `m64n128k16` 覆盖）。

`tid = threadIdx.x % 128`：为多 warp-group 预留「组内 lane」；当前 128 线程时等于 `threadIdx.x`。  
`lane = tid & 31` 即 `tid % 32`（warp 内 lane）。

```cpp
        uint32_t tid = threadIdx.x % 128;
        uint32_t lane = tid & 31;
        uint32_t warp = tid / 32;
        uint32_t row = warp*16 + lane / 4;
        bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

        #pragma unroll
        for (uint32_t m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
            int yo = m_it*WGMMA_M + wg_idx*B_WG_M;
            #pragma unroll
            for (uint32_t w = 0; w < WGMMA_N/16; ++w) {
                int col = 16*w + 2*(tid % 4);
                #define IDX(i, j) ((j)*M + ((i) + yo))

                block_C[IDX(row, col)]     = d[m_it][w][0];
                block_C[IDX(row, col+1)]   = d[m_it][w][1];
                block_C[IDX(row+8, col)]   = d[m_it][w][2];
                block_C[IDX(row+8, col+1)] = d[m_it][w][3];
                block_C[IDX(row, col+8)]   = d[m_it][w][4];
                block_C[IDX(row, col+9)]   = d[m_it][w][5];
                block_C[IDX(row+8, col+8)] = d[m_it][w][6];
                block_C[IDX(row+8, col+9)] = d[m_it][w][7];
                #undef IDX
            }
        }
```

`yo = m_it*64 + wg_idx*B_WG_M`：当前 M 子块在本 block 输出 tile 内的**行偏移**。只有一个 warp-group 时，`yo` 为 `0` 或 `64`。  
`IDX` 相对 Kernel 2 去掉了 `n_it*WGMMA_N`：列下标只使用 `j`（即 `col`）。

`DBG=true` 时，`threadIdx.x==63` 把 Load/Compute/Store 的 `sum` 与 `cnt` 写到 `DB[blockIdx.x*6 + …]`。即使 `DBG=false`，Store 段开头仍有一次无条件 `clock()`（结果不累加）。

---

## 8. 多 warp-group 的预留（尚未完成）

Compute 已经按组划分 M：`B_WG_M`、`wg_idx`、`wgmma_sA` 公式。  
Store 却用 `tid % 128` 套同一套 `row/col`：**若启动 256 线程，两个 warp-group 会写到同一组地址，互相覆盖。**

结论：公式预留了扩展；**当前 128 线程加上这套 Store，仍假定只有一个 warp-group**。不能只把 `NUM_THREADS` 改成 256。

---

## 9. 拼起来：`runKernel3` + kernel 主体

`make_smem_desc`、各宽度 `wgmmaNNN` 的 PTX、`create_tensor_map` 与 Kernel 2 同构，见源码前半；下面是 **Host + kernel 控制流**（与仓库一致）。

```cpp
void runKernel3(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C, int *DB) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int NUM_THREADS = 128;

    if (!d_tma_map_A) {
        d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M / BM, K / BK);
        d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N / BN, K / BK);
        _prev_m = M;
        _prev_n = N;
        _prev_k = K;
    }
    assert (M == _prev_m && N == _prev_n && K == _prev_k);
    auto* kernel = DB ? matmulKernel3<BM, BN, BK, NUM_THREADS, true>
            : matmulKernel3<BM, BN, BK, NUM_THREADS, false>;
    size_t sMemSize = sizeof(SMem<BM, BN, BK>);
    cudaCheck(cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, sMemSize));

    kernel<<<(M/BM) * (N/BN), NUM_THREADS, sMemSize>>>(M, N, K, C, d_tma_map_A, d_tma_map_B, DB);
}
```

```cpp
template<int BM, int BN, int BK, int NUM_THREADS, bool DBG>
__global__ void __launch_bounds__(NUM_THREADS) matmulKernel3(
        int M, int N, int K, bf16* C,
        const CUtensorMap* tensorMapA, const CUtensorMap* tensorMapB, int *DB) {
    constexpr int WGMMA_M = 64, WGMMA_K = 16, WGMMA_N=BN;
    constexpr int B_WG_M = BM / (NUM_THREADS / 128);
    extern __shared__ SMem<BM, BN, BK> s;
    bf16 *sA = s.A;
    bf16 *sB = s.B;
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier barA, barB;
    float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];
    static_assert(sizeof(d) * NUM_THREADS == BM * BN * sizeof(float));
    memset(d, 0, sizeof(d));

    const int num_blocks_k = K / BK;
    int num_block_n = blockIdx.x % (N / BN);
    int num_block_m = blockIdx.x / (N / BN);

    if (threadIdx.x == 0) {
        init(&barA, blockDim.x);
        init(&barB, blockDim.x);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();
    int wg_idx = threadIdx.x / 128;

    barrier::arrival_token tokenA, tokenB;
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
            tokenA = cuda::device::barrier_arrive_tx(barA, 1, BK*BM*sizeof(bf16));
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
            tokenB = cuda::device::barrier_arrive_tx(barB, 1, BK*BN*sizeof(bf16));
        } else {
            tokenA = barA.arrive();
            tokenB = barB.arrive();
        }
        barA.wait(std::move(tokenA));
        barB.wait(std::move(tokenB));
        __syncthreads();

        warpgroup_arrive();
        #pragma unroll
        for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
            bf16 *wgmma_sA = sA + BK*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
            #pragma unroll
            for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
                wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[k_it*WGMMA_K]);
            }
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
    }

    {
        uint32_t tid = threadIdx.x % 128;
        uint32_t lane = tid & 31;
        uint32_t warp = tid / 32;
        uint32_t row = warp*16 + lane / 4;
        bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

        #pragma unroll
        for (uint32_t m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {
            int yo = m_it*WGMMA_M + wg_idx*B_WG_M;
            #pragma unroll
            for (uint32_t w = 0; w < WGMMA_N/16; ++w) {
                int col = 16*w + 2*(tid % 4);
                #define IDX(i, j) ((j)*M + ((i) + yo))
                block_C[IDX(row, col)] = d[m_it][w][0];
                block_C[IDX(row, col+1)] = d[m_it][w][1];
                block_C[IDX(row+8, col)] = d[m_it][w][2];
                block_C[IDX(row+8, col+1)] = d[m_it][w][3];
                block_C[IDX(row, col+8)] = d[m_it][w][4];
                block_C[IDX(row, col+9)] = d[m_it][w][5];
                block_C[IDX(row+8, col+8)] = d[m_it][w][6];
                block_C[IDX(row+8, col+9)] = d[m_it][w][7];
                #undef IDX
            }
        }
    }
}
```

（源码里的 `DBG` / `clock` / `DB` 写入已省略；完整版见 `matmul_3.cuh`。）

---

## 10. 两条管道（回顾）

```text
  Host                              Device
 ─────                             ──────
  encode 更大 TMA box 的 A/B map ──►  线程0: TMA → sA(128×64), sB(64×128)
  SetAttribute + launch 第三参         全 block: barrier wait
                                         │
                                         ▼
                              2×4 条 m64n128k16 → d[2][8][8]
                                         │
                                         ▼
                              fragment store 写满 128×128
```

| 管道 | Kernel 3 |
| --- | --- |
| TMA | 与 compute **仍串行**（等拷贝完成后再计算）；只是每轮搬得更多 |
| wgmma | 每轮 8 条更宽指令；对下一轮 TMA 仍同步屏障 |

下一步要藏的是 **Load 仍慢于 TC、Store 单次很贵** → Kernel 4 的 producer/consumer。

---

## 11. 和走读笔记怎么配合

| 问题类型 | 用本文 | 用走读文 |
| --- | --- | --- |
| 为何先放大 tile、再选 `n128`、去掉 `n_it`？ | §0–§1、§6 | [kernel3_larger_tiles.md](kernel3_larger_tiles.md) §Blog / §Compute |
| 动态 SMEM 三处对齐、48 KB | §2、§3.2 | 同文 [附录 A](kernel3_larger_tiles.md#附录-a动态-smem详解) |
| TMA 原则 / 最快维 | 数字变了，原则见 Kernel 2 | [kernel2_developer_path.md](kernel2_developer_path.md) §2.1 |
| fragment / `tid & 31` | §7 | [kernel3_larger_tiles.md](kernel3_larger_tiles.md) §Store |
| Profiling 与 blog 的差 | 点到为止 | 同文 §Profiling |
