# Kernel 3：更大输出 Tile（相对 Kernel 2）

对应源码：[`examples/matmul/matmul_3.cuh`](../examples/matmul/matmul_3.cuh)  
对照基线：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 3: Handling larger output tiles**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 285–344 行）  
Kernel 2 笔记入口：[kernel2_README.md](kernel2_README.md)  
开发者拼装（从 Kernel 2 放大 tile）：[kernel3_developer_path.md](kernel3_developer_path.md)

术语：**warp-group** = 协作发起一条 `wgmma` 的 **128 个线程**（4 个 warp）。下文不用缩写「WG」。  
代码里的 `wg_idx` / `B_WG_M` 是源码标识符（warp-group 下标 / 每个 warp-group 负责的 M 高度），保留原名。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 按「作者怎么造」读 | [kernel3_developer_path.md](kernel3_developer_path.md) |
| 算法差在哪（大 tile / wgmma / 循环） | §一句话 → §相对 Kernel 2 → §Blog → §Compute / Store |
| TMA / grid / 寄存器代价 | §相对 Kernel 2 表；§TMA 也跟着变大；§数据量直觉 |
| Profiling 和 blog 是否一样 | §Profiling |
| 动态 SMEM / `extern` / SetAttribute | §新 API（短）；细节 → [附录 A](#附录-a动态-smem详解) |

---

## 一句话

Kernel 2 把 **输出 tile 钉死成一条 wgmma 的 shape**（`64×64`，`m64n64k16`）。  
Kernel 3 把 **BM/BN 放大到 128×128**，再 **沿 M/K 多轮调用 wgmma**，且 N 方向改用更宽的 **`m64n128k16`**（`BN = WGMMA_N`）拼完整块 C——算法仍是按 K 累加，只是「一个 thread block 负责的 C 更大、算得更满」。

Blog 数字（原文）：约 **423 TFLOPs**（相对 Kernel 2 的 ~317）。

---

## 相对 Kernel 2 改了什么

| 项 | Kernel 2 | Kernel 3 | 意图 |
| --- | --- | --- | --- |
| 输出 tile | `BM=BN=64` | `BM=BN=128` | 更大 C tile → 更高算术强度 |
| K tile | `BK=64` | `BK=64`（不变） | 仍一次 TMA 搬满一块 K |
| **A/B SMEM / TMA box** | `64×64` / `64×64` | **`128×64` / `64×128`** | 输出变大 → 每轮搬进的 A、B 也变大 |
| tensor map 模板 | `<BM,BK>=<64,64>` | **`<128,64>`**（B 为 `<BN,BK>`） | Host `boxDim` 跟着 tile 走 |
| `arrive_tx` 字节 | `sizeof(sA/B)` | **`BK*BM*sizeof(bf16)` 等** | 与更大 tile 一致（见下节） |
| grid（同 `M×N`） | `(M/64)(N/64)` | **`(M/128)(N/128)` ≈ 1/4** | 每个 thread block 干 4× 活，block 更少 |
| wgmma shape | 仅 `m64n64k16` | 分发多档 N；**实际 `m64n128k16`** | 最大可用 N，且 `BN=WGMMA_N` |
| 累加器 `d` | `4×8 = 32` float/线程 | **`2×8×8 = 128` float/线程** | 盖住 128×128；**寄存器压力约 4×** |
| Compute 循环 | 4× `wgmma64`（沿 K） | `m_it`×`k_it` → **8× `n128`/K 轮** | 大 matmul 拆成 wgmma 网格 |
| Store | `w` 循环 4；可有 `n_it` | **`w` 循环 8**；`IDX` 用 `yo` | 写满更宽的 N；见 §Store |
| SMEM 申请 | 静态 `__shared__` | 动态 `extern` + SetAttribute | 大 tile 模板；本配置 32 KB **未破** 48 KB |
| 线程 / warp-group | 128 = 1 个 warp-group | 仍 128；**compute 预留多 warp-group，store 仍按单个** | 见 §多 warp-group |
| 观测 | 无 | 可选 `DBG` + `DB` | 动机同 Blog Profiling；实现有差 |

**没变的主路径：** TMA 2D load → 双 barrier → `wgmma.fence` / `commit` / `wait` → 手写 fragment store。  
Kernel 3 **不是**换硬件管道，而是 **放大 tile（含 TMA）+ 更宽 N 的 wgmma + 更多轮调用**。

`make_smem_desc`（128B swizzle、LBO/SBO 常数）**未改**，仍吃 TMA 摆好的 SMEM。

---

## TMA 也跟着变大

输出 tile 变大时，**每轮 K 搬进 SMEM 的矩形也变大**——不只改 compute。

| | Kernel 2 | Kernel 3 |
| --- | --- | --- |
| `sA` | `BM×BK = 64×64` | **`128×64`** |
| `sB` | `BK×BN = 64×64` | **`64×128`** |
| A 的 TMA `boxDim`（最快维在前） | `{64, 64}` | **`{64, 128}`**（`BK, BM`） |
| B 的 TMA `boxDim` | `{64, 64}` | **`{64, 128}`**（`BK, BN`） |
| Host 创建 | `allocate…<64,64>` | **`allocate…<BM,BK>` / `<BN,BK>` → `<128,64>`** |
| `arrive_tx` | `sizeof(sA)` / `sizeof(sB)` | **`BK*BM*sizeof(bf16)` / `BK*BN*sizeof(bf16)`** |

字节数：Kernel 3 动态块 `sizeof(SMem) = 128×64×2 + 64×128×2 = 32768`（32 KB）。

---

## Blog 在讲什么

### 1. 为什么要更大 BM / BN

Kernel 2 把 tile 设成「和一条 Tensor Core 指令一样大」。  
Blog：也可以把 **BM、BN 设得更大**，再在 M / N / K 上循环，用多条 wgmma 拼出整块 `[BM, BN]`。

伪代码骨架（Blog）：

```cpp
float d[BM/WGMMA_M][BN/WGMMA_N][WGMMA_N/2];

// WGMMA calls for [BM, BK] x [BK, BN]
for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
        bf16 *wgmma_sA = sA + m_it * BK * WGMMA_M;
        bf16 *wgmma_sB = sB + n_it * BK * WGMMA_N;
        for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
            // Note that both sA and sB have k-dimension as columns.
            wgmma(d[m_it][n_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
        }
    }
}
```

读法：外层在输出 tile 上按 `WGMMA_M×WGMMA_N` 开窗；内层吃完 SMEM 里的 `BK`（步长 16）；一批里 `commit`/`wait` 一次。

Blog 注「k-dimension as columns」是 **SMEM 切片 / 指针步进** 语境（`+ k_it*WGMMA_K` 沿 K 挪基址）。  
本仓库 GMEM 仍是 A row-major、B/C column-major，TMA **最快维仍是 K**——不要按这句话去改 layout。

### 2. 选指令：`BN = WGMMA_N`，且 N 尽量大

Blog：`BM=BN=128, BK=64` + **`m64n128k16`** → ~423 TFLOPs；优先最大可用 N，并令 `BN = WGMMA_N`（不必再切 `n_it`）。

本仓库 `runKernel3`：`WGMMA_N = BN` → `wgmma128` → `m64n128k16`。

### 3. Profiling：量化 Load / TensorCore / Store

Blog 三段：**Loads、Tensor Core、Stores**；Load+TensorCore 在 K 循环里反复跑，Store 最后一次。原文数量级：

```text
Load:        1415
Tensor Core:  703   ← 约 2× 快于 Load
Store:       4572   ← 单次很慢，但只跑 1 次
```

Blog 写「循环跑 128 次」对应 **特定规模**（例如 `K/BK = 8192/64`），不是固定常数；换 `M/N/K` 次数会变。

本仓库动机相同，**实现与 blog 有差**：

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| 写回线程 | 示例 `threadIdx.x == 0` | **`threadIdx.x == 63`** |
| 每 block `DB` | 示例 2 int（一种相位） | **6 int**：Load/Compute/Store 各 `sum`+`cnt`，偏移 `blockIdx.x*6` |
| 「Compute」计时范围 | 概念上 Tensor Core | load 结束后 → **`warpgroup_wait` 结束**（含 fence、8×mma、commit、wait） |
| 开关 | 文中示意 | `DB!=nullptr` → 实例化 `DBG=true`；否则 `DBG=false` |

Host 侧对 block 做平均时，需按上述 **6 int/block** 布局读 `DB`。

实现细节：即使 `DBG=false`，Store 段开头仍有一次无条件 `clock()`（结果不累加），有极少量额外开销。

---

## 本仓库 Compute 怎么落地

`NUM_THREADS=128` 时只有 **1 个** warp-group：`B_WG_M = BM`，`wg_idx = 0`：

```cpp
constexpr int WGMMA_M = 64, WGMMA_K = 16, WGMMA_N = BN;  // BN=128 → n128
constexpr int B_WG_M = BM / (NUM_THREADS / 128);         // = 128

float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];  // d[2][8][8] = 128 float/线程
static_assert(sizeof(d) * NUM_THREADS == BM * BN * sizeof(float));

warpgroup_arrive();
for (int m_it = 0; m_it < B_WG_M/WGMMA_M; ++m_it) {           // 2 次：盖满 BM=128
    bf16 *wgmma_sA = sA + BK * (m_it + wg_idx * (B_WG_M/WGMMA_M)) * WGMMA_M;
    for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {           // 4 次：盖满 BK=64
        wgmma<WGMMA_N, 1, 1, 1, 0, 0>(d[m_it], &wgmma_sA[k_it*WGMMA_K], &sB[k_it*WGMMA_K]);
    }
}
warpgroup_commit_batch();
warpgroup_wait<0>();
```

仅一个 warp-group（`wg_idx=0`）时，`wgmma_sA` 退化为 blog 的 `sA + m_it * BK * WGMMA_M`。

| Blog | 本仓库 |
| --- | --- |
| `m_it` 扫 BM | `B_WG_M/WGMMA_M`（单 warp-group 时 = `BM/64`） |
| `n_it` 扫 BN | **无**：`WGMMA_N=BN` |
| `k_it` 扫 BK | `BK/16=4` |
| `d[m][n][…]` | `d[m_it][w][8]`，`w < BN/16` |

`wgmma<WGMMA_N,…>` 编译期分发到 **32/64/128/192/256**（`static_assert` 限定）。源码另有 `wgmma16`，**未接入**该分发器。当前配置固定 **`wgmma128` → `m64n128k16`**。

---

## Store：怎么把 `d[2][8][8]` 写回 `128×128`

相对 Kernel 2：

| | Kernel 2 | Kernel 3 |
| --- | --- | --- |
| `d` 形状 | `d[4][8]` | `d[m_it][w][8]`，`m_it<2`，`w<8` |
| `w` 循环 | 4（`64/16`） | **8**（`128/16`） |
| `IDX` | `(j + n_it*WGMMA_N)*M + (i + m_it*WGMMA_M)` | **`(j)*M + (i + yo)`**（无 `n_it`） |
| 行偏置 | `m_it*WGMMA_M` | `yo = m_it*WGMMA_M + wg_idx*B_WG_M` |
| `tid` | `threadIdx.x` | **`threadIdx.x % 128`**（为多 warp-group 预留；当前 128 线程时等价于 `threadIdx.x`） |

```cpp
uint32_t tid = threadIdx.x % 128;
uint32_t lane = tid & 31;   // == tid % 32
uint32_t warp = tid / 32;
uint32_t row = warp*16 + lane / 4;
int col = 16*w + 2*(tid % 4);
```

`lane = tid & 31`相当于`tid % 32`。

每人仍写 8 个 fragment 槽位（`d[..][0..7]` → `row/row+8` × `col..col+9`），与 Kernel 2 / PTX fragment 相同；靠 **`m_it`×2** 与 **`w`×8** 铺满**本 warp-group**负责的 `B_WG_M × BN`（只有一个 warp-group 时即整块 `128×128`）。

---

## 多 warp-group 钩子（勿误解）

- **Compute** 已用 `wg_idx`、`B_WG_M`、`NUM_THREADS/128`，按 **warp-group** 切开 M 方向条带。  
- **Store** 用 `tid = threadIdx.x % 128`：若真有多个 warp-group，会落到同一套 lane/warp 公式上，**写回会互相覆盖**。  
- 结论：**compute 预留了扩展；当前 launch（128 线程）与 store 仍假定只有一个 warp-group。** 不能只把 `NUM_THREADS` 改成 256 就当作多 warp-group 可用。

---

## 数据量直觉（为何更快）

| | Kernel 2 | Kernel 3 |
| --- | --- | --- |
| 每 thread block 输出 | `64×64` | `128×128`（**4×**） |
| 同规模 grid | `(M/64)(N/64)` | **`(M/128)(N/128)` ≈ 1/4** |
| 每轮 A/B SMEM | `64×64` + `64×64` | `128×64` + `64×128` |
| 每轮 wgmma（1 个 warp-group） | 4× `n64` | **8× `n128`** |
| 单条 MAC 量级 | `64×64×16` | `64×128×16`（N 翻倍） |
| 每线程累加器 | 32 float | **128 float（约 4× 寄存器）** |

更大 tile + 更宽 N + 更少 block，吞吐从 Blog ~317 → ~423。代价是 **寄存器与每轮搬移量上升**；Load 仍慢于 TC、Store 单次很贵 → Kernel 4 藏延迟。

---

## Host 隐含前提（与 Kernel 2 同类）

- `M`、`N` 需被 **128** 整除（不再是 64）；`K` 被 `BK=64` 整除。  
- tensor map 首次创建后缓存；`assert(M/N/K == _prev_*)`；**尺寸不变但 `A/B` 基址变了**时 map 仍指向旧 buffer。  
- 详见 Kernel 2 tutorial §7 同类说明。

---

## 新用到的 CUDA API（短）

TMA / barrier / `cde::` / tensor map API 与 Kernel 2 **相同**。Kernel 3 多的是：

| 符号 | 作用 |
| --- | --- |
| `extern __shared__ SMem<…> s` | 动态 SMEM 入口（大小不在编译期写死） |
| `<<<grid, block, sMemSize>>>` | launch **第三参**：每 block 动态字节数 |
| `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, sMemSize)` | 向驱动声明动态 SMEM 上限（大 SMEM opt-in） |
| `clock()` | `DBG` 路径采周期（Store 段在非 DBG 下仍可能调用一次） |

三处字节数必须一致：`sizeof(SMem)` = SetAttribute = launch 第三参。  
本配置 **32 KB < 48 KB 静态可移植上限**，动态写法主要是模板对齐与给后续 kernel 铺路——详见 [附录 A](#附录-a动态-smem详解)。

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `runKernel3`：`BM=BN=128, BK=64` | Host 大 tile；`M/N` 整除 128 |
| `allocate_and_create_tensor_map<BM,BK>` / `<BN,BK>` | TMA box 随 tile |
| `arrive_tx(..., BK*BM*sizeof(bf16))` | TMA 完成字节数 |
| `static_assert(sizeof(d)*NUM_THREADS …)` | 累加器总容量 = `BM*BN` |
| `wgmma128` / `wgmma<WGMMA_N,…>` | `m64n128k16`；16 未进分发 |
| `m_it` / `k_it` 与完整 `wgmma_sA` 公式 | 大 tile 拆分 |
| `tid = threadIdx.x % 128`、`yo`、`w<8` | Store；多 warp-group 未闭环 |
| `SMem` + `extern` + `cudaFuncSetAttribute` | 动态 SMEM |
| `DB ? …<true> : …<false>` | 探测双实例 |
| `make_smem_desc` | **未改**（仍 128B swizzle） |

---

## 阅读顺序建议

1. （可选）[developer_path](kernel3_developer_path.md)：增量目标 → 形状 → 焊装  
2. 本文主线（差分 → TMA → Compute/Store → 数据量）  
3. 动态 SMEM / `extern` 细节 → [附录 A](#附录-a动态-smem详解)  
4. TMA / barrier / wgmma 基础 → [kernel2_README.md](kernel2_README.md)  
5. 下一步（藏 Load）→ Blog Kernel 4 / `matmul_4.cuh`

---

## 附录 A：动态 SMEM 详解

### 直觉

| 写法 | 像什么 |
| --- | --- |
| `__shared__ bf16 sA[N]` | 编译期写死长度（Kernel 2 的 A/B） |
| `extern __shared__` + launch 第三参 | Host 说「给你这么多字节」；kernel 只声明入口（Kernel 3 的 A/B） |

`extern`：**只声明名字，不在编译期分配长度**；长度由 `<<<…, sMemSize>>>` 决定。这里不是「跨 `.cu` 共享全局变量」的重点，而是动态 SMEM 的入口语法。

### 三处必须对齐

```text
① cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, sMemSize)  // 最多允许多大
② kernel<<<grid, block, sMemSize>>>(...)                           // 这次给多大
③ extern __shared__ SMem<BM,BN,BK> s;  →  s.A / s.B               // 入口怎么切
```

`barA`/`barB` 仍是静态 `__shared__`（源码：barrier 不能放进 `SMem`）。

### 为何有 48 KB / opt-in

官方（`cuda-guide/03-advanced/advanced-kernel-programming.md`）：单 block **超过约 48 KB** 不能只靠静态数组，须动态 SMEM + `cudaFuncSetAttribute` opt-in。  
Hopper 动态上限可到两百多 KB 量级，静态仍卡在 ~48 KB（`hopper-tuning-guide/1.4.2.4-…`）。

本仓库 Kernel 3 的 32 KB **未破** 48 KB；走动态是模板对齐。`MaxDynamicSharedMemorySize` = 上限；launch 第三参 = 本次实际大小。

出处：`cuda-guide/02-basics/writing-cuda-kernels.md`、`cpp-language-extensions.md`（执行配置）；`cuda-runtime-docs/.../group__cudart__execution.md`（`cudaFuncSetAttribute`）。

本地文档根：

```text
/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/
```

### `clock()` 文档要点

出处：`cuda-guide/05-appendices/cpp-language-support.md` §`clock()` / `clock64()`。  
设备上读每 SM 周期计数器；差值估计经历 cycle，因时间片通常**偏大**；适合 Load/TensorCore/Store **相对**比较。PTX：`%clock` / `%clock64`。
