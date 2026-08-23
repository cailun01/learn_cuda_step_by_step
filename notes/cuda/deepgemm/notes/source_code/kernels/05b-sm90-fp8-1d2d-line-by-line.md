# 05b — `sm90_fp8_gemm_1d2d.cuh` 逐行导读

> **源码**：[`deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)（约 450 行）  
> **前置**：[04-sm90-fp8-2.1-api-to-jit-wrapper.md](./04-sm90-fp8-2.1-api-to-jit-wrapper.md)（模板参数从哪来）  
> **姊妹篇**：[05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md)（逐**段**读码）、[05a-sm90-fp8-gemm-principles.md](./05a-sm90-fp8-gemm-principles.md)（设计原则）、[05c-sm90-fp8-1d2d-cutlass-cute-usage.md](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md)（API 索引）

本篇按 **源码行号** 讲解：每行（或紧密相关的几行）说明「写什么、为何这样写」。与 05 篇的段落导读互补，不重复堆 API 表（查符号见 05c）。

---

## 阅读进度

| 行号范围 | 主题 | 状态 |
|----------|------|------|
| L1–35 | 头文件、`dispatch_num_former_iters` | ✅ 本篇 |
| L37–69 | 模板参数、kernel 签名、编译期检查、shape 覆盖 | ✅ 本篇 |
| L70–121 | smem 尺寸、TMA 预取、smem 布局、barrier 指针 | ✅ 本篇 |
| L122–160 | barrier 初始化、同步、寄存器预算声明、scheduler、pipeline 的 `phase`（0/1） | ✅ 本篇 |
| L161–209 | warpgroup 分叉 + TMA warpgroup 主循环 | ✅ 本篇 |
| L210–352 | Math warpgroup：SFB、WGMMA、scale promotion | ✅ 本篇 |
| L353–439 | Epilogue：STSM、TMA store | ✅ 本篇 |
| L440 | Math 分支 `}`（结束 `else {` warpgroup 分叉） | ✅ 本篇（结构性闭括号） |
| L441–449 | 非 sm_90 占位、`#endif`、文件尾 | ✅ 本篇 |

---

## L1–35：头文件与 `dispatch_num_former_iters`

### L1 `#pragma once`

标准头文件守卫：同一翻译单元内多次 `#include` 本文件时只展开一次。JIT 会把 `.cuh` 打进一个 `.cu`，仍保留此习惯。

### L3–4 Clang diagnostic

```cpp
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"
```

CuTe / CUTLASS 头里大量使用 `__grid_constant__`、`__launch_bounds__` 等属性；Clang 静态分析（含 IDE）可能报 *unknown attributes*。此处临时忽略，避免 IDE 一片黄线。**不改变 NVCC 编译行为**。

### L6–7 CUTLASS arch

| `#include` | 本文件用途 |
|------------|------------|
| `cutlass/arch/barrier.h` | `ClusterTransactionBarrier`（TMA↔Math 的 smem mbarrier）、`NamedBarrier` |
| `cutlass/arch/reg_reconfig.h` | `warpgroup_reg_alloc` / `warpgroup_reg_dealloc`（TMA vs Math 寄存器预算） |

### L9–11 CuTe arch（Hopper）

| `#include` | 本文件用途 |
|------------|------------|
| `cute/arch/cluster_sm90.hpp` | `cluster_sync`、`block_rank_in_cluster`（TMA multicast） |
| `cute/arch/copy_sm90_desc.hpp` | `TmaDescriptor`、`prefetch_tma_descriptor` |
| `cute/arch/copy_sm90_tma.hpp` | `SM90_TMA_STORE_2D/3D`、`tma_store_*` |

### L13–22 DeepGEMM 自有头

| `#include` | 本文件用途 |
|------------|------------|
| `common/math.cuh` | `ceil_div`、`constexpr_align`、`constexpr_gcd` 等 |
| `common/utils.cuh` | `PatternVisitor`（多 stage smem 下标） |
| `common/tma_copy.cuh` | `tma::copy`（TMA load 封装） |
| `common/types.cuh` | `GemmType`、`DG_STATIC_ASSERT` 等 |
| `mma/sm90.cuh` | `FP8MMASelector`、`make_smem_desc` |
| `epilogue/transform.cuh` | `epilogue_type_t::apply_index_n` |
| `ptx/{ld_st,utils,wgmma}.cuh` | smem ld/st、lane id、warpgroup 同步、STSM |
| `scheduler/gemm.cuh` | `sched::Scheduler` |

### L24 `namespace deep_gemm`

DeepGEMM device 代码统一命名空间；kernel 在 Host 侧通过 `#include` 实例化，符号仍在此 namespace 内。

### L26–35 `dispatch_num_former_iters`

```cpp
template <uint32_t kNumFormerIters, uint32_t kGap, uint32_t kEnd, typename func_t>
CUTLASS_DEVICE void dispatch_num_former_iters(uint32_t num_former_iters, const func_t& func) {
    if (num_former_iters == kNumFormerIters) {
        func(cute::Int<kNumFormerIters>{});
        return;
    }
    if constexpr (kNumFormerIters + kGap <= kEnd)
        dispatch_num_former_iters<kNumFormerIters + kGap, kGap, kEnd>(num_former_iters, func);
}
```

**问题**：Math 侧 **scale promotion**（见下）里，`num_former_iters`（与 N 方向 scale 边界有关）是 **运行时变量**，但 `#pragma unroll` 的内层 K 循环希望 `num_former_iters` 在常见情况下是 **编译期常量**，以便 predicate 被常量折叠（见 L326–342 注释）。

> **scale promotion 是什么？**  
> DeepGEMM FP8 GEMM 里，矩阵元在 gmem 中是 **FP8 + 块级 scale**（每 128 个 K 通道：`scale_a` 按 M（及 K 块）、`scale_b` 按 (K,N) 块）。**WGMMA 只做 FP8×FP8 → FP32 点积**，不会自动乘 scale。  
> **promotion** 指在 WGMMA 之后、写回 D 之前，用 **FP32** 做一步融合乘加：  
> `final_accum += (scale_a × scale_b) × accum`（源码 L326–342）。  
> 名字里的 *promotion* 来自：把「未缩放的 FP32 点积 `accum`」**提升/并入**带正确量级的累加结果 `final_accum`（相对 WGMMA 内部累加精度，也在 FP32 里做更稳妥）。  
> 详表见 [05 §10.3](./05-sm90-fp8-2.2-1d2d-cuh.md#103-scale-何时乘入promotion)。

**做法**：编译期递归枚举 `num_former_iters ∈ {0, kGap, 2*kGap, …, kEnd}`；命中则调用 `func(cute::Int<常量>{})`，lambda 内 `if constexpr` / 模板参数可展开；未命中则走 `kShouldOptimize ? num_former_iters : 0` 的 fallback（L276）。

**参数含义**（在 L271–273 赋值）：

- `kGap = gcd(BLOCK_K, BLOCK_N) / 8`
- `kEnd = BLOCK_K / 8`（仅当 `kShouldOptimize` 为真）
- 仅当 `BLOCK_K` 与 `BLOCK_N` 比例简单且非 `kMustUseUniformedScaleB` 时启用优化

#### C++ 语法速查

| 语法 | 位置 | 说明 |
|------|------|------|
| **函数模板** | L26 `template <...>` | 整段逻辑由编译器按模板实参生成多份实例 |
| **非类型模板参数（NTTP）** | `uint32_t kNumFormerIters, kGap, kEnd` | 编译期整数，参与 `if constexpr` 与递归终止判断 |
| **类型模板参数** | `typename func_t` | 通常是 **lambda 的类型**（见下行） |
| **`if constexpr`（C++17）** | L32–33 | 条件为假时 **不实例化** 递归分支，用于编译期终止模板递归 |
| **模板递归 + 显式模板实参** | L33 `dispatch_num_former_iters<kNumFormerIters + kGap, ...>` | 编译期遍历 `0, kGap, 2*kGap, …, kEnd` |
| **Tag dispatch** | L28–29 `func(cute::Int<kNumFormerIters>{})` | 把命中的整数值 **编码进类型**，传给回调 |
| **泛型 lambda（C++14）** | 调用处 L276 `[&](auto _) { ... }` | `auto` 形参使 lambda 的 `operator()` 成为模板；`func_t` 即其类型 |
| **`const func_t&`** | L27 | 按 const 引用接收 lambda，无 `std::function` 类型擦除开销 |
| **列表初始化** | L29 `{}` | `cute::Int<N>{}` 构造带编译期常量 `N` 的类型标签 |
| **`CUTLASS_DEVICE` 宏** | L27 | 见下方说明 |

**调用链（L276 附近）**：

```cpp
dispatch_num_former_iters<0, kGap, kEnd>(kShouldOptimize ? num_former_iters : 0, [&](auto _) {
    #pragma unroll 8
    for (uint32_t k_block_idx = 0; ... ) {
        // predicate 里用 num_former_iters 时，若走 tag dispatch 命中，
        // 编译器已知其为常量 → 分支可被折叠（L337 注释）
    }
});
```

**一句话**：NTTP + 模板递归 + `if constexpr` 做编译期枚举；泛型 lambda + `cute::Int<N>` 把运行时选中的 `num_former_iters` **传播成编译期常量**，服务后面 `#pragma unroll` 与 scale predicate 优化。

**`CUTLASS_DEVICE` 宏**（定义于 CUTLASS [`helper_macros.hpp`](../../../third-party/cutlass/include/cutlass/detail/helper_macros.hpp)）：

| 编译环境 | 展开结果 |
|----------|----------|
| NVCC / CUDA Clang（正常 device 编译） | `__forceinline__ __device__` |
| 仅 Host / IDE 解析 | `inline` |

- **`__device__`**：函数在 **GPU 上执行**，不能从 CPU 直接调用（与 `__host__`、`__global__` 相对）。
- **`__forceinline__`**：提示编译器 **尽量内联**；`dispatch_num_former_iters` 很短，内联后可消除函数调用开销，并把逻辑融进调用方（L276 的 lambda 循环）里优化。
- 同文件 kernel 入口用 **`CUTLASS_GLOBAL`**（→ `__global__`），表示 **kernel 启动入口**；helper 用 **`CUTLASS_DEVICE`**，表示 **device 侧普通函数**。

---

## L37–69：模板参数、kernel 入口、静态检查、shape

### L37–46 模板参数列表

Host `generate_impl`（见 04 篇）按 problem 选定一组 **编译期常量**，JIT 生成 **一个** 特化实例。各参数含义：

| 参数 | 含义 |
|------|------|
| `kMajorSFB` | SFB 2D scale 张量 K/MN major（`cute::UMMA::Major`），影响 gmem stride（L238–239） |
| `SHAPE_M/N/K` | 若非 0，覆盖运行时 `shape_*`（L67–69）；用于 shape 已知的静态特化 |
| `kNumGroups` | grouped / batched 组数（scheduler 用） |
| `BLOCK_M/N/K` | CTA tile 尺寸；**本 kernel 要求 `BLOCK_K == 128`**（L56） |
| `kSwizzleA/B/DMode` | TMA smem swizzle 模式（字节）；0 表示无 swizzle |
| `kNumStages` | K 维 pipeline stage 数（A/B/SFA 各 stage 一套 smem + 一对 full/empty barrier） |
| `kNumTMAThreads` | TMA warpgroup 线程数（通常 128） |
| `kNumMathThreads` | Math warpgroup 线程数（128 或 256） |
| `kNumTMAMulticast` | cluster 内 TMA multicast 宽度（1 或 2） |
| `kIsTMAMulticastOnA` | multicast 落在 A 还是 B |
| `kNumSMs` | persistent launch **grid.x** ≈ 物理 SM 数；也是 scheduler 里 tile 轮询的 stride（见 [Launch、CTA 与 tile 任务](#launch-cta-tile)） |
| `kGemmType` | Normal / Batched / MGrouped* / KGrouped* |
| `epilogue_type_t` | D 矩阵索引变换（如 grouped epilogue） |

### L47–48 kernel 声明

```cpp
CUTLASS_GLOBAL __launch_bounds__(kNumTMAThreads + kNumMathThreads, 1) void
sm90_fp8_gemm_1d2d_impl(...)
```

| 片段 | 含义 |
|------|------|
| `CUTLASS_GLOBAL` | 宏 → `__global__`，标记 CUDA kernel |
| `__launch_bounds__(总线程数, 1)` | 告知编译器：每 block 最多 `kNumTMAThreads + kNumMathThreads` 线程，且 **每 SM 至少 1 个 block 能驻留**。配合后面 reg alloc/dealloc，避免寄存器/smem 过大导致 occupancy 为 0 |
| `sm90_fp8_gemm_1d2d_impl` | 1D2D FP8 GEMM 的 device 实现体；Host wrapper 按模板参数名实例化并 launch |

### L48–53 运行时形参

| 形参 | 类型 | 作用 |
|------|------|------|
| `sfb` | `float*` | **B 侧 2D scale**（K/128 × N/128）；不走 TMA，Math 侧 `ld.global` + `st.shared`（L236–244） |
| `grouped_layout` | `int*` | grouped GEMM 布局；Normal 时可 nullptr |
| `shape_m/n/k` | `uint32_t` | 运行时问题规模；可被 `SHAPE_*` 覆盖 |
| `tensor_map_a/b/d/sfa` | `const __grid_constant__ cute::TmaDescriptor` | Host 建好的 TMA 说明书；A/B/D/SFA 走 TMA。见 [05c §27.1](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md) |

**为何没有 `tensor_map_sfb`？** SFB 每 `(m,n)` block 要加载的行数运行时变化，不适合静态 tensor map + TMA。

### Launch、CTA 与 tile 任务（persistent kernel）

<a id="launch-cta-tile"></a>

Host 侧（[`sm90_fp8_gemm_1d2d.hpp`](../../../csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp) L129–131）：

```cpp
LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads, smem_size, ...)
// grid.x = num_sms（≈ GPU SM 数）
// block.x = kNumTMAThreads + kNumMathThreads
```

**常见误解**：launch 的 CTA 数 = `ceil(M/BLOCK_M) × ceil(N/BLOCK_N)`，且每个 CTA 只负责一块 `BLOCK_M × BLOCK_K × BLOCK_N` 的三维区域。**实际不是这样。**

#### Launch 规模

| 维度 | 值 | 说明 |
|------|-----|------|
| **grid（CTA 数）** | `kNumSMs` | 通常等于物理 SM 数，**不是** output tile 总数 |
| **block（每 CTA 线程）** | `kNumTMAThreads + kNumMathThreads` | TMA warpgroup + Math warpgroup；`__launch_bounds__(..., 1)` 提示每 SM 至少能驻留 1 个 block |

#### 一个「任务 / tile」是什么

GEMM：`D[M,N] = A[M,K] × B[K,N]`。调度单位是 **输出 D 上的一块 `BLOCK_M × BLOCK_N`**，由 `(m_block_idx, n_block_idx)` 定位：

| 张量 | 该 tile 覆盖 |
|------|-------------|
| **D**（输出） | `M ∈ [m_block×BLOCK_M, …)`，`N ∈ [n_block×BLOCK_N, …)` |
| **A** | 同上 M 范围；**K 维在 CTA 内循环扫完** |
| **B** | 同上 N 范围；**K 维在 CTA 内循环扫完** |

`BLOCK_K`（=128）是 **K 方向的 reduction 步长**，不是把 K 切给不同 CTA。每个 tile 内部：

```text
for k_block_idx = 0 .. ceil(K/BLOCK_K)-1:
    TMA: A[BLOCK_M × BLOCK_K] @ (m_block, k_block)
    TMA: B[BLOCK_K × BLOCK_N] @ (k_block, n_block)
    WGMMA + scale promotion → 累加到 final_accum
```

```text
一次 tile 任务 (m_block, n_block):
  输出: D 的一块 BLOCK_M × BLOCK_N     ← 「任务单位」
  内部: 沿 K 以 BLOCK_K 为步长 pipeline 累加

Launch: 只起 kNumSMs 个 CTA
        每个 CTA 串行处理多个 (m,n) tile
```

#### Persistent 调度：CTA 如何领任务

[`scheduler/gemm.cuh`](../../../deep_gemm/include/deep_gemm/scheduler/gemm.cuh) L72–73、L171–172：

```cpp
num_m_blocks = ceil_div(shape_m, BLOCK_M);
num_n_blocks = ceil_div(shape_n, BLOCK_N);
num_blocks   = num_m_blocks * num_n_blocks;   // Normal GEMM

// get_next_block 内：
next_block_idx = (++current_iter) * kNumSMs + blockIdx.x;
```

- CTA `blockIdx.x = 0` 领 tile 0, `kNumSMs`, `2×kNumSMs`, …
- CTA `blockIdx.x = 1` 领 tile 1, `kNumSMs+1`, …
- tile 序号再经 `get_swizzled_block_idx` 映射为 `(m_block_idx, n_block_idx)`（**L2 cache 友好**的 tile 遍历顺序，见 scheduler L95–131）

TMA / Math 两侧 **`while (scheduler.get_next_block(...))` 共用同一 scheduler 实例**（L170、L224）：对同一串 tile 任务分工协作——TMA 搬 A/B/SFA，Math 做 WGMMA + epilogue。

#### 小结对照

| 说法 | 对错 |
|------|------|
| launch 若干 CTA | ✅ 但是 **`num_sms` 个**，不是 tile 总数 |
| 每 CTA 负责 `BLOCK_M×BLOCK_K×BLOCK_N` 三维块 | ❌ K **不切给不同 CTA**；CTA 负责 **D 上 `BLOCK_M×BLOCK_N`**，K 在内部循环 |
| 每 CTA 只算一块就退出 | ❌ **persistent**：一 CTA **连续算多块** tile，直到 `get_next_block` 返回 false |

### L54 设备架构 `#if`

```cpp
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)
```

- **NVCC device 编译**（`__CUDA_ARCH__ >= 900`）：编译 Hopper 真实路径（TMA、WGMMA、mbarrier）。
- **`__CLION_IDE__`**：让 IDE 解析 device 代码，避免整文件灰掉。
- **`#else` L441–443**：非 sm_90 目标仅 `assert(false)`，占位通过编译。

### L55–59 Scaling 静态断言

```cpp
DG_STATIC_ASSERT(BLOCK_K == 128, "Only support per-128-channel FP8 scaling");
DG_STATIC_ASSERT(
    math::constexpr_ceil_div(BLOCK_N, BLOCK_K) == 1 or
    (math::constexpr_gcd(BLOCK_N, BLOCK_K) == BLOCK_N - BLOCK_K),
    "Too much B scales in a single block");
```

| 断言 | 原因 |
|------|------|
| `BLOCK_K == 128` | DeepGEMM FP8 1D2D 约定每 128 个 K 通道一对 `(scale_a, scale_b)`；SFA 每 stage 长度 `BLOCK_M`，SFB 行数与 `shape_k_scales` 挂钩 |
| 第二行 | 限制单个 CTA 在 N 方向跨 scale 边界时，最多涉及 **两行** SFB（`num_sfb` 为 1 或 2，L232）；若 `BLOCK_N` 相对 `BLOCK_K` 过大，smem 装不下或逻辑爆炸 |

直觉：`ceil_div(BLOCK_N, BLOCK_K) == 1` 表示 N tile 宽度不超过 **一条 B-scale 带**（128 列）；否则要求 `gcd(BLOCK_N, BLOCK_K) == BLOCK_N - BLOCK_K`（特定可处理边界，如 128+64 类组合）。

### L61–64 类型别名与 WGMMA 约束

```cpp
using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
DG_STATIC_ASSERT(BLOCK_M % WGMMA::M == 0 or BLOCK_M < WGMMA::M, "Invalid block size");
```

- **`WGMMA`**：由 `BLOCK_N` 选具体 FP8 WGMMA 指令族（N 宽、`kNumAccum` 等常量见 `mma/sm90.cuh`）。
- **`Barrier`**：TMA pipeline 的 `full`/`empty` mbarrier 类型。
- **断言**：每个 warpgroup 一次 WGMMA 覆盖 `WGMMA::M`（通常 64）行 M；`BLOCK_M` 必须是其倍数，或整块 M 小于一条 WGMMA 高度（小 M 特化）。

### L66–69 用编译期 shape 覆盖运行时 shape

```cpp
shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;
```

**谁决定 `SHAPE_*`？** 不是手写，而是 **JIT 实例化模板时** 由 Host 填入（见 [`sm90_fp8_gemm_1d2d.hpp`](../../../csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp) L57–59、`get_compiled_dim` in [`runtime_utils.hpp`](../../../csrc/jit_kernels/impls/runtime_utils.hpp)）：

```cpp
// JIT 生成的实例化大致形如：
sm90_fp8_gemm_1d2d_impl<..., SHAPE_M, SHAPE_N, SHAPE_K, ...>
// SHAPE_M = get_compiled_dim(m, 'm', compiled_dims);
// 在 compiled_dims 里含 'm' → 返回本次 launch 的 m；否则 → 0
```

Python 侧参数 **`compiled_dims`** 是字符串，字母 `m` / `n` / `k` 表示 **哪一维要编译进 kernel**。例如 `fp8_gemm_nt(..., compiled_dims="nk")`（[`gemm.hpp`](../../../csrc/apis/gemm.hpp) 默认 `"nk"`）：

| 维 | 在 `"nk"` 里？ | `SHAPE_*` | L67–69 后 device 用的值 |
|----|----------------|-----------|-------------------------|
| M | 否 | `SHAPE_M = 0` | launch 传入的 **`shape_m`（运行时）** |
| N | 是 | `SHAPE_N = n` | **编译期常量** `n`（首次 JIT 那次调用的 n） |
| K | 是 | `SHAPE_K = k` | **编译期常量** `k` |

#### 什么时候算「已知固定形状」？

满足 **同时** 两点：

1. 该维字母出现在 `compiled_dims` 里（如 `"nk"`、`"mnk"`）；
2. 未开 `deep_gemm.set_ignore_compile_dims(True)`（否则 `get_compiled_dim` **一律返回 0**，全部走运行时）。

典型场景：

| 场景 | 常见 `compiled_dims` | 效果 |
|------|----------------------|------|
| 推理 decode，**M 变、N/K 固定**（如 hidden=4096, head_dim=128） | `"nk"`（默认） | N/K 常量化；M 每次 launch 仍可变 |
| 固定层宽 benchmark / 压测 | `"mnk"` | 三维全常量，device 优化最大 |
| 训练 / 变长序列，M/N/K 都常变 | `""` 或 `set_ignore_compile_dims(True)` | 三维全运行时 |
| TN/TT 布局默认 | `"mn"`（见 gemm.hpp） | M、N 编译，K 运行时 |

**注意**：「编译进 kernel」指 **某次 JIT 编译时** 把 **那一次** 的 m/n/k 写进模板。若 `compiled_dims="nk"` 但 **N 从 4096 改成 8192**，会 **重新 JIT** 一个新 cubin（JIT 缓存按 shape+config 区分），不是一份 kernel 通吃所有 N。

#### 什么时候算「未知 / 运行时形状」？

- 该维 **不在** `compiled_dims` 里 → `SHAPE_* == 0` → 用 kernel 形参 `shape_m/n/k`（每次 launch 由 Host 传入，见 wrapper L74）。
- 或全局 **`ignore_compile_dims`** → 所有 `SHAPE_*` 都为 0。

Grouped / Batched 路径同理：launch 仍传 **当前** `m,n,k`；是否常量化仍只看 `compiled_dims` 字符串。

#### 和 launch 形参的关系

即使 `SHAPE_N`、`SHAPE_K` 已常量，Host **每次仍传** `args.gemm_desc.m/n/k`（wrapper L74）——device 入口会用 L67–69 **覆盖**为常量。TMA tensor map 在 Host 侧也用 **当次** m/n/k 构造；因此 **编译期 shape 与当次 launch 的 shape 必须一致**，否则 map 与 kernel 内假设不匹配。

---

## L70–121：smem 尺寸、预取、布局、barrier 指针

### L71–80 各 smem 区字节数

```cpp
static constexpr bool kMustUseUniformedScaleB = (BLOCK_K % BLOCK_N == 0);
static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * sizeof(__nv_bfloat16), 1024u);
static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * sizeof(float);
static constexpr uint32_t ALIGNED_SMEM_SFA_SIZE_PER_STAGE = math::constexpr_align(SMEM_SFA_SIZE_PER_STAGE, 128u);
const uint32_t shape_k_scales = math::ceil_div(shape_k, BLOCK_K);
const uint32_t shape_n_sfb = math::ceil_div(shape_n, BLOCK_K);
const uint32_t smem_sfb_size = math::align<uint32_t>(shape_k_scales * (kMustUseUniformedScaleB ? 1 : 2) * sizeof(float), sizeof(Barrier));
```

| 符号 | 类型 | 含义 |
|------|------|------|
| `kMustUseUniformedScaleB` | `static constexpr bool` | `BLOCK_K % BLOCK_N == 0` 时，一个 N-tile 内 **只跨一条** B-scale 带 → SFB smem 只需 **1 行/float 列**；否则可能要 **2 行**（N 方向跨 scale 边界，见 L227–232；**B-scale 带**见下节） |
| `SMEM_D_SIZE` | `static constexpr uint32_t` | 输出 tile BF16，`BLOCK_M×BLOCK_N`，**向上对齐 1024B**（配合 D 的 128B swizzle + STSM） |
| `SMEM_A/B_SIZE_PER_STAGE` | `static constexpr uint32_t` | 每个 pipeline stage 的 FP8 A/B tile 字节数 |
| `SMEM_SFA_SIZE_PER_STAGE` | `static constexpr uint32_t` | 每 stage 的 SFA：`BLOCK_M` 个 float（每 M 行一个 scale_a） |
| `ALIGNED_SMEM_SFA_SIZE_PER_STAGE` | `static constexpr uint32_t` | SFA 区 **128B 对齐**（TMA / ld_shared 友好） |
| `shape_k_scales` | `const uint32_t` | K 方向有多少个 scale 块 = `ceil_div(K, 128)` |
| `shape_n_sfb` | `const uint32_t` | SFB 张量在 N 方向的 scale 块数（步长用于 gmem 索引 L240） |
| `smem_sfb_size` | `const uint32_t` | SFB smem：**行数** × `sizeof(float)`（1 或 2 行），再对齐到 `sizeof(Barrier)`，后面 barrier 区紧挨其后 |

**为何分 `static constexpr` 与 `const`？**

| 修饰 | 何时用 | 本段例子 |
|------|--------|----------|
| **`static constexpr`** | 初值 **只依赖模板参数**（`BLOCK_M/N/K`、`kNumStages` 等）和编译期常量（`sizeof(...)`）；JIT 实例化后 **每个 cubin 固定** | `SMEM_*`、`kMustUseUniformedScaleB` |
| **`const`** | 初值还依赖 **kernel 形参** `shape_m/n/k`（L67–69 可能被 `SHAPE_*` 覆盖，但仍属 **launch 级** 变量，不同 launch 可不同） | `shape_k_scales`、`shape_n_sfb`、`smem_sfb_size` |

补充说明：

- **`static`**（在 device 函数里）：变量属于 **整次模板实例化**，CTA 内各线程共享 **同一份** 编译期常量，不是「每个线程一份」的寄存器副本；也便于在 `static_assert`、指针偏移 `smem_buffer + SMEM_D_SIZE` 等场景使用。
- **`constexpr`**：要求 **编译器能在编译期算出来**；Host 侧 `smem_size` 也要按同一套 `SMEM_*` 公式分配动态 smem，两边必须一致。
- **`const`（非 constexpr）**：`shape_k` 等可能是运行时 launch 传入的值 → 只能在 kernel **入口算一次**（各线程算出的值相同，编译器常会 CSE/常量传播，但 C++ 类型上不是编译期常量，不能拿去当初值依赖它的 `static constexpr` 成员）。

因此：**块形状 / tile 字节数 → `static constexpr`**；**随本次 GEMM 的 M/N/K 变化 → `const`**。

#### 什么是 B-scale 带？

<a id="b-scale-band"></a>

**B-scale 带**指 SFB（B 的 2D scale 张量）在 **N 方向**上、按 **每 128 列** 切出来的一条 scale 分区。DeepGEMM FP8 1D2D 约定 `BLOCK_K == 128`：每 128 个 K 通道配一对 `(scale_a, scale_b)`；其中 **SFA** 按 M 行是 1D，**SFB** 在 `(K, N)` 上二维切块，逻辑上可看成 `(K/128) × (N/128)` 的 float 网格——每个格子对应 B 矩阵里一块 **128×128** 的 FP8 子块。

```text
              N 方向 →
           每 128 列一条「带」
         ┌──────┬──────┬──────┐
K 方向   │ SFB  │ SFB  │ SFB  │  ← 第 0 行 K-scale（K = 0..127）
每 128   ├──────┼──────┼──────┤
一行     │ SFB  │ SFB  │ SFB  │  ← 第 1 行 K-scale（K = 128..255）
         └──────┴──────┴──────┘
           带0    带1    带2
```

文档里说的「带」通常指 **N 向**那一维（`n_scale_idx = n / 128`），不是 K 向那一行。`shape_n_sfb = ceil_div(N, 128)` 就是 N 方向有多少条带；`shape_k_scales = ceil_div(K, 128)` 是 K 方向有多少行 scale。

一个 CTA 负责的 output tile 在 N 上宽 **BLOCK_N** 列（从 `n_block_idx * BLOCK_N` 起）：

| 情况 | 含义 |
|------|------|
| **`kMustUseUniformedScaleB` 为真**（`BLOCK_K % BLOCK_N == 0`，如 `BLOCK_N=64, BLOCK_K=128`） | 该 N-tile **完全落在同一条 B-scale 带内** → smem 里 SFB 在 N 向只需 **1 套** scale（K 向仍可能有 `shape_k_scales` 个） |
| **否则**（如 `BLOCK_N=192`） | tile 可能 **横跨两条相邻 B-scale 带**（N 方向跨过 128 边界）→ 要 `scale_b_0` / `scale_b_1` 两行 → `smem_sfb_size` 里 N 向乘 **2**（见 L227–232 的 `num_sfb`、L283–286 的 `ld_shared`、L337 的 predicate） |

**小例子**（`BLOCK_K=128`）：`BLOCK_N=64` 时，列 `[0,63]` 与 `[64,127]` 都在 **同一条带**（`n/128` 相同）；`BLOCK_N=192` 且 tile 从 `n=64` 起则列 `[64,255]` 跨过 `n=128` 边界 → 涉及 **两条带**。

**和 A-scale 对比**：SFA 每 M 行一个 float，TMA 进 smem；SFB 是 **2D 块 scale**，且每 block 要 load 的行数随 N 边界变化，故 **不走 TMA tensor map**，由 Math 侧 `ptx::st_shared` 从 gmem 写入 `smem_sfb`（L236–244）。

### L82–84 WGMMA smem 安全断言

```cpp
static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(__nv_fp8_e4m3);
DG_STATIC_ASSERT(WGMMA_A_SIZE_PER_STAGE <= SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE * kNumStages, ...);
```

WGMMA 从 smem 读 A 时，descriptor 可能按 **一条 WGMMA 高度（`WGMMA::M`）× BLOCK_K** 寻址；小 `BLOCK_M` 时 A 区后面会 **借用 B 的 smem 空间** 作 padding（见 L218 `make_smem_desc` 注释）。此断言保证 **A 所需最大 span** 不超出「A 本区 + 全部 B stage」之和。

### L86–89 循环界与线程身份

| 行 | 代码 | 作用 |
|----|------|------|
| L87 | `num_total_k_blocks = ceil_div(shape_k, BLOCK_K)` | 每个 `(m,n)` tile 在 K 维要跑几个 stage（= 几次 WGMMA 批次） |
| L88 | `warp_idx = __shfl_sync(..., threadIdx.x / 32, 0)` | 从 **lane 0** 广播统一 warp 编号（[lane / warp](#lane-warp)） |
| L89 | `lane_idx = ptx::get_lane_idx()` | 物理 **lane id**（0–31）；[Cluster](#cluster) 下 `empty.arrive`、Epilogue STSM 寻址等 |

L88–L89 在此只 **定义** 两个 id；线程层级与 Cluster 的完整说明见 **L122 节** [lane / warp 与 Cluster](#lane-warp)（与 L138 `cluster_sync`、L258 `empty.arrive` 直接相关）。

### L91–98 TMA 描述符预取

```cpp
if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_b);
    cute::prefetch_tma_descriptor(&tensor_map_sfa);
    cute::prefetch_tma_descriptor(&tensor_map_d);
}
__syncwarp();
```

#### `cute::prefetch_tma_descriptor` 做什么？

**一句话**：在正式发 TMA load/store **之前**，把 Host 传进来的 **TMA tensor map（描述符）** 预取到 **离 TMA 引擎更近的 cache**，减少后面每次 `tma::copy` 读描述符的延迟。

| 要点 | 说明 |
|------|------|
| **操作对象** | **`TmaDescriptor`**（128B 的 tensor map），**不是** A/B/D 矩阵数据本身 |
| **描述符从哪来** | Kernel 形参 `const __grid_constant__ cute::TmaDescriptor tensor_map_*`（L50–53）；Host 用 `cuTensorMapEncodeTiled` 等建好，launch 时传入 |
| **描述符里有什么** | gmem 基址、shape/stride、swizzle、数据类型等——TMA 硬件据此 **自动** 做 2D tiled 搬运（见 [05c §27.1](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md)） |
| **底层 PTX** | CuTe 展开为 **`prefetch.tensormap [addr]`**（[`copy_sm90_desc.hpp`](../../../third-party/cutlass/include/cute/arch/copy_sm90_desc.hpp) L305–314） |
| **预取到哪** | 把描述符从参数 / gmem 侧 **拉到 SM 侧 cache（通常理解为 L1 / 近 TMA 的路径）**；persistent 主循环里要对 **很多 tile × 很多 K stage** 反复 `tma::copy`，提前 prefetch 可摊薄每次 TMA 指令的 setup 成本 |
| **为何 ×4** | A、B、SFA、D 各一张 map；**SFB 无 tensor map**（Math 侧 scalar load，见 L48–53） |
| **为何 `elect_one_sync()`** | 每个描述符 128B，**整 CTA 共用同一份** `__grid_constant__` 参数；**1 个线程** prefetch 即可，避免 32 线程重复预取同一块 |
| **与后面 TMA 的关系** | 此处只 **warm cache**；真正搬数据在 L189–199 的 `tma::copy<...>(&tensor_map_a/b/...)`，仍要读同一张 map，但命中 cache 更快 |

```text
Host 建 tensor_map ──launch──▶ __grid_constant__ 参数区
                                    │
                    prefetch_tma_descriptor（kernel 开头，一次）
                                    ▼
                              SM cache（描述符更近）
                                    │
              主循环 tma::copy × (tile 数 × K stage 数) ──▶ gmem → smem
```

- **谁执行**：Math warpgroup **之后** 的第一个 warp。源码 L92：`warp_idx == kNumMathThreads / 32`。
  - 例：`kNumMathThreads = 128` → `128/32 = 4` → **warp 4** 预取。
  - 同一例子里 Math 占 **warp 0–3**（共 **4** 条 warp，每 warp 32 线程；编号从 0 起，故是 0/1/2/3 而非 0/1/2）。
  - 之后 L162：`warp_idx >= kNumMathThreads/32` 进 TMA warpgroup（warp 4 起）；TMA 侧实际发 `tma::copy` 的是 **更靠后的 warp**（L167 注释：warp 4/5 可能占 WGMMA，用 **第三个 TMA warp**）。
- **每 CTA 总线程数 ≠ 128**：一个 block = **Math + TMA** 两个 warpgroup（[`__launch_bounds__`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh) L47：`kNumTMAThreads + kNumMathThreads`）。Heuristic（[`sm90.hpp`](../../../csrc/jit_kernels/heuristics/sm90.hpp) L189–196）：TMA 固定 **128**；Math 在 `BLOCK_M ≤ 64` 时为 **128**，否则 **256** → 每 CTA **256 或 384** 线程（8 或 12 条 warp）。上文「128 线程」仅指 Math 那一半。
- **`elect_one_sync()`**：该 warp 内 **只选 1 个线程** 发 4 次 prefetch（TMA 说明书 128B，见 [05c §27.1](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md)）。
- **`__syncwarp()`**：预取 warp 内对齐，再进入 smem 划分。

### L100–102 动态 smem 基址

```cpp
extern __shared__ __align__(1024) uint8_t smem_buffer[];
DG_STATIC_ASSERT(SMEM_D_SIZE % 1024 == 0, ...);
```

- **`extern __shared__`**：**动态 smem** 声明。见下节「`extern` 做什么？」。
- **`__align__(1024)`**：整块 smem **1024B 对齐**，满足 128B swizzle 与 TMA store 要求。
- 断言：`SMEM_D_SIZE` 已是 1024 倍数，D 区起点对齐。

#### `extern __shared__` 做什么？

CUDA 里 smem 有两种常见写法：

| 写法 | 大小何时定 | 典型用途 |
|------|------------|----------|
| `__shared__ T buf[N];` | **编译期** 常量 `N` | 固定小 buffer |
| `extern __shared__ T buf[];` | **Launch 时** 由 Host 传入 | 大小随模板 / problem 变化 |

本 kernel 用第二种：

```cpp
extern __shared__ __align__(1024) uint8_t smem_buffer[];
// 无 [] 内长度 → 不在 .cuh 里写死字节数
```

- **`extern`**：表示 **不在此声明处分配存储**；只告诉编译器「有一块 `__shared__` 内存叫 `smem_buffer`，基址已知，后面用指针偏移切 D/A/B/SFA/SFB/barrier」。
- **实际大小**：Host launch 的第三个参数 `smem_size`（DeepGEMM 里 `LaunchArgs(..., config.pipeline_config.smem_size, ...)`）；由 heuristic 的 `SM90ArchSpec::get_pipeline_config` 累加（[`sm90.hpp`](../../../csrc/jit_kernels/heuristics/sm90.hpp) L148–184）。
- **为何要动态**：`BLOCK_M/N/K`、`kNumStages` 是 **JIT 模板参数**，不同实例 smem 需求不同；若写死 `__shared__ uint8_t buf[固定值]`，每个配置都要改字面量，且易与 Host launch 不一致。
- **与 `__shared__` 合用**：`extern` 单独不能标记 shared；必须是 **`extern __shared__`** 这一组才表示「动态大小的 shared memory 块」。
- **`uint8_t` + 偏移**：统一按字节划分五区，再 `reinterpret_cast` 成 `__nv_fp8_e4m3*` / `float*` 等（L105–121）。

```text
编译期（kernel .cuh）          Launch 时（Host）
extern __shared__ smem_buffer[]  +  smem_size = 847872（例）
        │                                    │
        └──────── 运行时 SM 上实际分配 ───────┘
```

### L104–121 smem 五区 + barrier 指针

**「五区」** 指 `smem_buffer` 里按地址顺序划分的 **5 块数据区**（不含后面的 mbarrier）：

| # | 区 | 变量 | 内容 |
|---|-----|------|------|
| 1 | D 区 | `smem_d` | BF16 输出 tile（epilogue STSM / TMA store） |
| 2 | A 区 | `smem_a[i]` | FP8 A，`i = 0..kNumStages-1`（K pipeline 多 stage） |
| 3 | B 区 | `smem_b[i]` | FP8 B，同上多 stage |
| 4 | SFA 区 | `smem_sfa[i]` | float A-scale，每 stage 一块 |
| 5 | SFB 区 | `smem_sfb` | float B-scale，**整块 tile 共用**（不分 stage） |

**「+ barrier 指针」**：五区之后紧接 `full_barriers[i]` / `empty_barriers[i]`（各 `kNumStages` 个 `ClusterTransactionBarrier`），用于 TMA↔Math pipeline，**不算**在上述五区之内。

源码（[`sm90_fp8_gemm_1d2d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh) L104–121）：

```cpp
// Data on shared memory
auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
});
auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
});
constexpr uint32_t SMEM_SF_OFFSET = SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
    return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + i * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);
});
auto smem_sfb = reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);

// Fill barriers
auto barrier_start_ptr = reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_sfb) + smem_sfb_size);
auto full_barriers     = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
auto empty_barriers    = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });
```

布局示意（与上段指针对应）：

```text
smem_buffer (uint8_t*, 总长度 = Host smem_size)
┌──────────────────────────────────────────────────────────┐
│ [0 .. SMEM_D_SIZE)              smem_d          BF16 输出 │
├──────────────────────────────────────────────────────────┤
│ + i * SMEM_A_SIZE_PER_STAGE     smem_a[i]       FP8 A    │  i = 0 .. kNumStages-1
├──────────────────────────────────────────────────────────┤
│ + i * SMEM_B_SIZE_PER_STAGE     smem_b[i]       FP8 B    │
├──────────────────────────────────────────────────────────┤
│ SMEM_SF_OFFSET + i * ALIGNED_*  smem_sfa[i]     float SFA│
├──────────────────────────────────────────────────────────┤
│ 紧接 SFA 后                     smem_sfb        float SFB│  长度 smem_sfb_size
├──────────────────────────────────────────────────────────┤
│ smem_sfb 末尾 + align           full_barriers[i]         │  i = 0 .. kNumStages-1
│                                 empty_barriers[i]        │  偏移 +kNumStages
└──────────────────────────────────────────────────────────┘
```

| 行 | 变量 | 要点 |
|----|------|------|
| L105 | `smem_d` | D 区起点，epilogue STSM / TMA store 写这里 |
| L106–108 | `smem_a` | `PatternVisitor`：`smem_a[stage_idx]` → 第 stage 的 A 指针 |
| L109–111 | `smem_b` | A 占 `kNumStages` 块后才是 B 的 stage 0 |
| L112 | `SMEM_SF_OFFSET` | scale 区起点 = D + 全部 A/B stage |
| L113–115 | `smem_sfa` | 每 stage 一块，stride = **对齐后** 的 SFA 大小 |
| L116 | `smem_sfb` | **不分 stage**（整块 tile 共用）；Math 侧每 block 任务初写入 |
| L119–121 | `full/empty_barriers` | `ClusterTransactionBarrier` 数组，各 `kNumStages` 个；TMA↔Math pipeline 用 |

`PatternVisitor`：把 `base + i * stride` 封装成 `operator[](i)`，避免手写重复指针算术（见 05c §38）。

---

## L122–160：barrier 初始化、同步、寄存器预算声明、scheduler、pipeline

### L123–136 初始化 mbarrier

```cpp
if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
    for (uint32_t i = 0; i < kNumStages; ++ i) {
        full_barriers[i]->init(1);
        empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
    }
    cutlass::arch::fence_barrier_init();
}
```

| 对象 | `init` 参数 | 语义 |
|------|-------------|------|
| `full_barriers[i]` | `1` | 「TMA 填完本 stage」：**1 个**到达者（发 TMA 的 elected 线程）登记 tx，Math 侧 `wait` |
| `empty_barriers[i]` | `kNumTMAMulticast × (kNumMathThreads / 32)` | 「Math 用完本 stage」：期望 **`multicast 宽度 × Math 侧 warp 数`** 次 `arrive`（multicast=1 时每个 Math warp 的 lane 0 各 arrive 一次） |

- **谁执行**：预取 warp 的 **下一个** warp（`+1`）里 elected 单线程。
- **`fence_barrier_init()`**：mbarrier 初始化后对 **async proxy** fence，TMA 硬件才能安全使用这些 barrier。

### L138–139 全 CTA（或 cluster）对齐

```cpp
(kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();
```

- **multicast = 1**：单 CTA，`__syncthreads` 保证 barrier init 对所有线程可见。
- **multicast > 1**：cluster 内多 CTA 都要看到 init → `cluster_sync()`。

#### 补充：lane / warp 与 Cluster

<a id="lane-warp"></a>

**lane / warp**（L88–L89 首次出现；Epilogue STSM L388–407 也会用 `lane_idx`）：

```text
CTA（block）
├── warp 0   : lane 0, lane 1, …, lane 31   （32 线程，SIMT 锁步）
├── warp 1   : lane 0 … lane 31
└── …
```

| 术语 | 含义 | 本文件写法 |
|------|------|------------|
| **thread** | CTA 内最小执行单元 | `threadIdx.x` |
| **warp** | 固定 **32** 线程一组 | `warp_idx = threadIdx.x / 32`（L88 shuffle 广播） |
| **lane** | warp 内线序号 **0–31** | `lane_idx = ptx::get_lane_idx()`（`%laneid`） |

L88 用 shuffle 而非每 lane 各算 `threadIdx.x/32`，是为了让 NVCC 把 `warp_idx` 放进 **warp 统一寄存器**（与 L215 `math_wg_idx` 同理）。

<a id="cluster"></a>

**Cluster**（L138 `cluster_sync`、L174 TMA multicast、L258 `empty.arrive`）：

Hopper 上可将 **2 个 CTA**（本 kernel `kNumTMAMulticast ≤ 2`）绑成 **Cluster**：

```text
Grid → Cluster（cluster_size=2）
         ├── CTA 0  ← block_rank_in_cluster() == 0
         └── CTA 1  ← block_rank_in_cluster() == 1
```

| 能力 | 本文件位置 |
|------|------------|
| 跨 CTA 同步 | L138–139 `cluster_sync()`（barrier init 后） |
| TMA multicast load | L174–175、L189–199（一次 load 广播到多 CTA smem） |
| 分布式 `empty.arrive` | L258–265：`arrive(target_cta)`，`target_cta` 为 cluster 内 CTA rank |

```cpp
// L258–265
auto target_cta = scheduler.is_peer_cta_alive ? lane_idx : cute::block_rank_in_cluster();
lane_idx < kNumTMAMulticast ? empty_barriers[stage_idx]->arrive(target_cta) : void();
```

- **`kNumTMAMulticast == 1`**：无 multicast，单 CTA，`lane 0` 本地 `arrive()` 即可。
- **`lane_idx` 作 `target_cta`**：表示 cluster 内 **第几个 CTA**（0/1），不是 lane 编号本身。
- **`is_peer_cta_alive`**：persistent 末尾 tile 数为奇数时，multicast 配对不完整，退化为只向 **本 CTA** `arrive`。

文档中 **「L258」** 等 **L 前缀 = 源码行号**（[`sm90_fp8_gemm_1d2d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)），不是变量名。

### L141–143 寄存器预算（声明，稍后 warpgroup 分支里用）

| 常量 | 值 | 用于 |
|------|-----|------|
| `kNumTMARegisters` | 40 | TMA warpgroup `warpgroup_reg_dealloc<40>`（L164） |
| `kNumMathRegisters` | 248（128 线程 Math）或 232（256 线程） | Math warpgroup `warpgroup_reg_alloc<...>`（L212） |

### L145–146 Grid 依赖同步

```cpp
cudaGridDependencySynchronize();
```

**Programmatic Dependent Launch**：若 launch 链上有 **前序 kernel**，在此阻塞直到其完成，再进入 persistent 主循环。避免与本 GEMM 争用资源或读未写完的数据。

### L148–150 Scheduler 构造

```cpp
uint32_t m_block_idx, n_block_idx;
auto scheduler = sched::Scheduler<...>(shape_m, shape_n, shape_k, grouped_layout);
```

- 持久化 tile 调度器：后面 TMA / Math 两侧 **`while (get_next_block)`** 共用 **同一实例**（同一 CTA 内顺序取 `(m_block, n_block)`）。
- `grouped_layout`：Normal GEMM 为 `nullptr`；grouped 模式指向 group 元数据。
- **任务分配公式**、Launch grid 规模、tile 与 K 维关系 → 见上文 [Launch、CTA 与 tile 任务](#launch-cta-tile)（Normal GEMM：`next_block_idx = (++iter)×kNumSMs + blockIdx.x`）。

### L152–160 Pipeline 下标与 `advance_pipeline`

```cpp
uint32_t stage_idx = 0, phase = 0;
auto advance_pipeline = [&](uint32_t& k_block_idx) {
    ++ k_block_idx;
    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
    phase ^= stage_idx == 0;
};
```

| 变量 | 含义 |
|------|------|
| `stage_idx` | 当前 K-pipeline 使用的 smem stage（0 .. kNumStages-1，环形） |
| `phase` | **0 或 1** 的计数变量（CUTLASS mbarrier API 沿用名 `phase`）。每绕完一整圈 stage 就在 0↔1 **翻转**；`full.wait(phase)` / `empty.wait(phase^1)` 里的参数就是「等 **哪一轮** handshake 的 signal」——类似双缓冲里 ping/pong 下标，防止 `wait` 误等到 **上一轮** 已完成的 signal |
| `advance_pipeline` | 每处理完一个 K-block 调用：`k_block_idx++`，stage 环形前进，必要时 flip phase |

**`^=` 是什么？** C++ 的 **按位异或赋值**：`phase ^= x` 等价于 `phase = phase ^ x`。

**位运算入门（本 kernel 里只需 0/1）**

`phase` 只会是 0 或 1。对此，`^`（异或）等价于「两数相同 → 0，不同 → 1」：

| `a` | `b` | `a ^ b` |
|-----|-----|---------|
| 0 | 0 | 0 |
| 0 | 1 | **1** |
| 1 | 0 | **1** |
| 1 | 1 | 0 |

记忆：**与 1 异或 = 翻转**（0→1，1→0）；**与 0 异或 = 不变**。

```text
phase = 0;  phase ^= 1;  → phase = 1   // 翻转
phase = 1;  phase ^= 1;  → phase = 0   // 再翻回来
phase = 0;  phase ^= 0;  → phase = 0   // 不变
```

`phase ^ 1` 就是「当前 phase 取反」：0→1，1→0。

本行 `phase ^= stage_idx == 0` 里，`stage_idx == 0` 是 **bool**，会提升为 0 或 1：

| 刚更新后的 `stage_idx` | `stage_idx == 0` | `phase ^= …` 效果 |
|------------------------|------------------|-------------------|
| 1, 2, …（未绕回） | false → 0 | `phase ^= 0` → **不变** |
| 0（从 `kNumStages-1` 绕回） | true → 1 | `phase ^= 1` → **0↔1 翻转** |

**走表例子**（设 `kNumStages = 3`，初值 `stage_idx=0, phase=0`；每处理完一个 K-block 调用一次 `advance_pipeline`）：

| 调用次序 | 更新后 `stage_idx` | 是否 `== 0`？ | `phase` 变化 | 备注 |
|----------|-------------------|---------------|--------------|------|
| 初始 | 0 | — | 0 | 第 1 个 K-block 用 stage 0 |
| 第 1 次 | 1 | 否 | 0 | 还在同一「轮」内 |
| 第 2 次 | 2 | 否 | 0 | 同上 |
| 第 3 次 | **0**（从 2 绕回） | **是** | **0→1** | 跑完 0→1→2 一整圈，phase 翻转 |
| 第 4 次 | 1 | 否 | 1 | 新一轮，仍 phase=1 |
| 第 5 次 | 2 | 否 | 1 | |
| 第 6 次 | **0** | **是** | **1→0** | 又绕回，phase 再翻 |

同一物理 `full_barriers[0]` 在第 1 个 K-block 和第 4 个 K-block 都会被用到，但 **phase 不同**（0 vs 1），`wait(phase)` 不会误认成「上一轮还没结束」。

**和 `wait` 配对的小例子**（某时刻 `phase = 0`）：

| 侧 | 调用 | `wait` 传入的值 |
|----|------|---------------|
| Math | `full_barriers[s]->wait(phase)` | **0**（等 TMA 填完；当 `phase==0` 时） |
| TMA | `empty_barriers[s]->wait(phase ^ 1)` | **1**（等 Math 用完；与上表相反） |

因此 **每跑完一整轮 pipeline stage**（`0→1→…→kNumStages-1→0`），`phase` 才 toggle 一次。mbarrier 的 `wait(x)` 要求 **`x` 与 barrier 内部当前记录的 0/1 一致** 才放行；同一 `full_barriers[i]` 会被很多 K-block 复用，靠 **0/1 翻转** 区分「这一轮」与「上一轮」，避免 `wait` 卡在或过期的 signal 上。

TMA 与 Math 两侧 **`stage_idx` / `phase` 逻辑同步**（各自 warpgroup 内各有一份 C++ 变量，但循环结构对称、每步 K 一致；数据同步靠 smem + mbarrier）。

---

## L161–209：TMA warpgroup 主循环

### L162 起：warpgroup 分叉

```cpp
if (warp_idx >= kNumMathThreads / 32) {
    // TMA warpgroup（本节）
} else {
    // Math warpgroup（L210 起）
}
```

- `warp_idx < kNumMathThreads/32` → **Math**（WGMMA、scale promotion、STSM、TMA store）。
- `warp_idx >= ...` → **TMA warpgroup**（L162–209）。

源码（L162–209）：

```cpp
if (warp_idx >= kNumMathThreads / 32) {
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

    if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
            const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
            const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;

            for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                constexpr bool kIsBatchedMM = (kGemmType == GemmType::Batched);
                const uint32_t batch_idx = (kIsBatchedMM ? scheduler.current_group_idx : 0);
                constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                auto& full_barrier = *full_barriers[stage_idx];
                const uint32_t k_idx = k_block_idx * BLOCK_K;

                tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, __nv_fp8_e4m3, kIsBatchedMM>(...);
                tma::copy<BLOCK_M, BLOCK_K, 0>(... SFA ...);
                tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, __nv_fp8_e4m3, kIsBatchedMM>(...);

                full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
            }
        }

        if constexpr (kNumTMAMulticast > 1) {
            for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                empty_barriers[stage_idx]->wait(phase ^ 1);
        }
    }
}
```

### L162–164 进入 TMA 分支 + 寄存器预算

| 行 | 代码 | 作用 |
|----|------|------|
| L162 | `warp_idx >= kNumMathThreads/32` | 线程 id ≥ Math 线程数 → 划入 **TMA warpgroup** |
| L164 | `warpgroup_reg_dealloc<kNumTMARegisters>()`（40） | TMA 侧 **释放** warpgroup 寄存器预算，把配额让给 TMA 指令；与 Math 侧 L212 `warpgroup_reg_alloc<248/232>` **成对** |

Hopper 上同一 warpgroup 内寄存器池有限；Load 与 MMA **分工** 时先 dealloc/alloc，避免 TMA warp 占满寄存器导致 occupancy 或 spill 问题。

### L166–168 谁真正发 TMA？

**不是** TMA warpgroup 里每条 warp 都发 `tma::copy`，而是：

```cpp
warp_idx == kNumMathThreads / 32 + 2  &&  elect_one_sync()
```

| 条件 | 含义 |
|------|------|
| **`+ 2`** | TMA warpgroup 的 **第 3 条 warp**（0-based：第 1 条是 `+0` 预取，第 2 条 `+1` 初始化 barrier，**第 3 条 `+2` 跑主循环**） |
| **`elect_one_sync()`** | 该 warp 内 **只选 1 个线程** 发 TMA（与 prefetch 同理） |

注释 L167：小 `BLOCK_M`（如 32）时 Math 的 warp 0/1 可能仍在做 WGMMA，TMA 侧 **避开前两条 warp**，把 load 放到更靠后的 warp，减少资源争用。

例（`kNumMathThreads=128` → Math warp 0–3）：

```text
warp 4 (+0): prefetch tensor map（L92）
warp 5 (+1): init mbarrier（L125）
warp 6 (+2): TMA 主循环（L168）  ← 本节核心
warp 7+    : TMA warpgroup 内其余 warp 通常 idle
```

### L170–176 Persistent tile + multicast 宽度

```cpp
while (scheduler.get_next_block(m_block_idx, n_block_idx)) { ... }
```

与 Math 侧 L224 **同一 scheduler 序列**：每领到一个 `(m_block, n_block)` output tile，内层再跑完 **整条 K 维**（`k_block_idx = 0 .. num_total_k_blocks-1`）。

| 行 | 变量 | 含义 |
|----|------|------|
| L173 | `is_tma_multicast_valid(m_block_idx)` | 当前 tile 能否安全做 cluster multicast（grouped GEMM 要 peer 同 group 等，见 scheduler L261–277） |
| L174 | `num_tma_multicast_a` | multicast 落在 **A** 且 valid → `kNumTMAMulticast`（1 或 2），否则 **1** |
| L175 | `num_tma_multicast_b` | multicast 落在 **B** 且 valid → 同上；**A/B 同一时刻只有一侧 multicast**（`kIsTMAMulticastOnA` 编译期定） |
| L176 | `kNumTMAMulticast <= 2` | SM90 scheduler 只支持 1 或 2 路 multicast |

### L178–201 K-pipeline 内层循环（TMA 侧）

每一轮 `k_block_idx` 对应 smem 的一个 **stage**（`stage_idx`），流程：

```text
empty.wait(phase^1)  →  Math 已用完本 stage，TMA 可覆写
tma::copy A          ┐
tma::copy SFA        ├─ 异步写入 smem_a/sfa/b[stage_idx]
tma::copy B          ┘
full.arrive_and_expect_tx(字节数)  →  登记「将到达的字节数」，Math 侧 full.wait(phase) 才能通过
advance_pipeline     →  k_block_idx++，stage_idx 环形 +1，必要时 phase 翻转
```

#### L180 `empty_barriers[stage_idx]->wait(phase ^ 1)`

TMA 是 **producer**：在覆写 `smem_a/b/sfa[stage_idx]` 前，必须等 Math **consumer** 对本 stage 的 `empty` mbarrier `arrive` 完成。`wait(phase ^ 1)` 传入 **与当前 `phase` 相反的那个 0/1**（见上节走表例子）。

#### L183–188 索引与 barrier 引用

| 符号 | 值 | 含义 |
|------|-----|------|
| `k_idx` | `k_block_idx * BLOCK_K` | 本次 TMA 在 **K 维** 上的起始通道（每步 128） |
| `kIsBatchedMM` / `batch_idx` | Batched GEMM 时用 `scheduler.current_group_idx` | 3D TMA 的 batch 维 |
| `kWithGroupOffsetA` | MGroupedMasked 时为 true | A/SFA 的 M 向 gmem 偏移走 grouped 逻辑 |
| `full_barrier` | `*full_barriers[stage_idx]` | 本 stage 的「TMA 填完」barrier；三次 `tma::copy` **共用** 同一 barrier |

#### L189–191 TMA load **A**（FP8）

```cpp
tma::copy<BLOCK_K, BLOCK_M, kSwizzleAMode, __nv_fp8_e4m3, kIsBatchedMM>(
    &tensor_map_a, &full_barrier,
    smem_a[stage_idx], k_idx,
    scheduler.get_global_idx<kWithGroupOffsetA>(shape_m, BLOCK_M, m_block_idx),
    num_tma_multicast_a, batch_idx);
```

`tma::copy` 模板参数（见 [`tma_copy.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_copy.cuh)）：

| 模板实参 | 此处取值 | 含义 |
|----------|----------|------|
| `BLOCK_INNER` | `BLOCK_K`（128） | TMA tile **K 内维** 长度 |
| `BLOCK_OUTER` | `BLOCK_M` | **M 外维** 长度 |
| `kSwizzleMode` | `kSwizzleAMode` | smem swizzle（通常 = `BLOCK_K`） |
| `dtype_t` | `__nv_fp8_e4m3` | 元素类型 |
| 第 5 个 | `kIsBatchedMM` | true → 3D TMA（带 `batch_idx`） |

**坐标**：`inner_idx = k_idx`（K），`outer_idx = m_block_idx * BLOCK_M`（经 scheduler 可能加 group offset）。目标：`smem_a[stage_idx]`，大小 `BLOCK_M × BLOCK_K` FP8。

#### L192–194 TMA load SFA（float，无 swizzle）

```cpp
tma::copy<BLOCK_M, BLOCK_K, 0>(... SFA ...);
```

- 模板 **`0`**：SFA **不做 swizzle**（每 stage 为 `BLOCK_M` 个 float，每 M 行一个 scale_a）。
- **`tma::copy` 实参顺序**（L192–193）：`inner_idx = m_block_idx * BLOCK_M`（M 起始行）；`outer_idx` = K-scale 行索引（`get_global_idx<..., SF_K>(..., k_block_idx)`，每 128 个 K 通道一行）。

#### L197–199 TMA load B（FP8）

```cpp
tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, __nv_fp8_e4m3, kIsBatchedMM>(
    ..., smem_b[stage_idx], k_idx,
    scheduler.get_global_idx<true>(shape_n, BLOCK_N, n_block_idx, m_block_idx),
    num_tma_multicast_b, batch_idx);
```

- `inner_idx = k_idx`（K），`outer_idx = n_block_idx * BLOCK_N`（N；grouped 时 `get_global_idx<true>` 带 group 偏移）。
- 目标：`smem_b[stage_idx]`，`BLOCK_N × BLOCK_K` FP8。

**为何 A/B/SFA 三次 copy 再一起 `arrive_and_expect_tx`？** 三次 TMA 都挂在 **同一个** `full_barrier` 上；硬件按 **累计 tx 字节** 计数，Math 侧一次 `full.wait(phase)` 表示 **A+B+SFA 全部到齐** 再 WGMMA。

#### L200 `arrive_and_expect_tx`

```cpp
full_barrier.arrive_and_expect_tx(
    SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
```

TMA 发起线程登记：**本 stage 预期异步搬运的总字节数**（= 三块 smem 大小之和）。与 L130 `full_barriers[i]->init(1)` 配对：1 个 thread 到达 + 期望 tx 完成 → Math 的 `full.wait` 放行。

### L204–208 Multicast 收尾 empty wait

```cpp
if constexpr (kNumTMAMulticast > 1) {
    for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
        empty_barriers[stage_idx]->wait(phase ^ 1);
}
```

**为何需要？** cluster 内 **distributed shared barrier** 在 persistent 循环结束、CTA 即将退出前，要再 **Drain 一轮 empty**，保证所有 peer CTA 的 Math 侧都已 release，避免 **mbarrier 析构/复用** 时还有 **未同步完的那一轮**。仅 `kNumTMAMulticast > 1` 需要（单 CTA 路径更简单）。

### 本节数据流小结

```text
每个 (m_block, n_block) tile:
  for k_block in 0..ceil(K/128)-1:
    TMA: empty[stage] ─wait─▶ copy A,SFA,B ─▶ full[stage].expect_tx
    Math: full[stage] ─wait─▶ WGMMA ─▶ empty[stage].arrive
    stage_idx 环形前进；绕回 stage 0 时 phase 翻转
```

---

## L210–352：Math warpgroup（SFB、WGMMA、scale promotion）

源码（L210–352，Epilogue 前）：

```cpp
} else {
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

    const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
    const auto r_0 = warp_idx * 16 + lane_idx / 4, r_1 = r_0 + 8;

    auto a_desc = mma::sm90::make_smem_desc(smem_a[0] + math_wg_idx * WGMMA::M * BLOCK_K, 1);
    auto b_desc = mma::sm90::make_smem_desc(smem_b[0], 1);
    const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
    const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

    while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
        // num_former_iters / num_sfb（L227–232）
        if (threadIdx.x >= 32) { /* SFB → smem_sfb（L236–244）*/ }
        cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

        float accum[...], final_accum[...] = {0};
        auto empty_barrier_arrive = [&]() { /* L259–266 */ };

        if (scheduler.is_computation_valid(...)) {
            dispatch_num_former_iters<...>(..., [&](auto _) {
                for (k_block_idx = 0; ...; advance_pipeline(k_block_idx)) {
                    /* ld_shared scale_b; full.wait(phase); WGMMA; promotion（L283–342）*/
                }
            });
        } else {
            for (k_block_idx = 0; ...; advance_pipeline(k_block_idx)) {
                full_barriers[stage_idx]->wait(phase);
                empty_barrier_arrive();
            }
        }
    }  // epilogue L353 起
}
```

Math 侧与 TMA 侧 **对称结构**：同一 `while (get_next_block)` + 内层 `for (k_block_idx)` + `advance_pipeline`；差别在于 Math 在 **`full.wait` 之后做 WGMMA**，结束时 **`empty.arrive`** 释放 stage 给 TMA。

### L210–221 寄存器、warpgroup 身份、WGMMA smem 描述符

| 行 | 代码 | 作用 |
|----|------|------|
| L212 | `warpgroup_reg_alloc<kNumMathRegisters>()` | Math 侧 **申请** 248（128 线程 Math）或 232（256 线程）寄存器预算，与 TMA L164 dealloc 成对 |
| L215 | `math_wg_idx = threadIdx.x / 128`（shuffle 广播） | 128 线程 = 1 个 **math warpgroup**；若 `kNumMathThreads=256` 则有 **2 个** math warpgroup（idx 0/1），各负责 `WGMMA::M`（64）行 M |
| L216 | `r_0`, `r_1 = r_0 + 8` | 读 SFA 时用的 **M 行索引**（与 warp/lane 布局相关：每 warp 16 行粒度 + lane/4） |
| L218–219 | `make_smem_desc` | 构造 WGMMA 所需的 **smem 描述符**（64-bit，`reg32_[0]` 为低 32 位）；A 按 `math_wg_idx` 偏移 `WGMMA::M * BLOCK_K` |
| L220–221 | shuffle `a_desc_lo` / `b_desc_lo` | 与 L88 同理：warpgroup 内统一 descriptor 基址，stage 切换时只 **加 stage 字节偏移**（L279–280） |

`WGMMA` 类型由 `BLOCK_N` 在编译期选定（L62）：一次指令 **M=64 × N=BLOCK_N × K=32**（内层 K 循环 `BLOCK_K/WGMMA::K` 次拼满 128）。

### L224–232 每个 tile 开头：SFB 行数

```cpp
uint32_t num_former_iters = BLOCK_N / 8, num_full_iters = num_former_iters;
if constexpr (not kMustUseUniformedScaleB) {
    num_former_iters = min(BLOCK_N, BLOCK_K - n_block_idx * BLOCK_N % BLOCK_K) / 8;
    num_full_iters = min(shape_n - n_block_idx * BLOCK_N, BLOCK_N) / 8;
}
uint32_t num_sfb = shape_k_scales * (num_former_iters >= num_full_iters ? 1 : 2);
```

| 变量 | 含义 |
|------|------|
| `num_former_iters` | N 方向上 **第一条 B-scale 带** 覆盖的 WGMMA 列组数（每组 8 列 N）；promotion 里 `i < num_former_iters` 时用 `scale_b_0` |
| `num_full_iters` | 本 tile 在 N 上 **有效** 的列组总数（边界 tile 可能不满） |
| `num_sfb` | 要从 gmem 载入 `smem_sfb` 的 **float 个数** = `shape_k_scales`（K 向每 128 一行）×（1 或 2 条 N 向 scale 带） |

详见上文 [B-scale 带](#b-scale-band)。

### L234–246 载入 SFB + NamedBarrier

```cpp
if (threadIdx.x >= 32) {  // 跳过 warp 0
    auto local_sfb = sfb + ... + ((n_block_idx * BLOCK_N) / BLOCK_K) * stride_n_sfb;
    for (i = threadIdx.x - 32; i < num_sfb; i += kNumMathThreads - 32)
        ptx::st_shared(smem_sfb + i, ... local_sfb[...]);
}
cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
```

- **为何 warp 0 不参与？** 注释 L235：warp 0 可能忙于 **上一 tile 的 epilogue TMA store**（与下一 tile 的 SFB preload **重叠**）。
- **`stride_n_sfb` / `stride_k_sfb`**：由 `kMajorSFB`（MN major 或 K major）决定 gmem 步长（L238–239）。
- **`NamedBarrier id=0`**：全 Math warpgroup 对齐，保证所有线程看到 **完整的 `smem_sfb`** 再进 K 循环。

### L248–256 累加器与 `do_wgmma_store`

| 符号 | 含义 |
|------|------|
| `WAVE_BLOCK_M` | 每次 WGMMA 波次覆盖的 M 高度：`min(BLOCK_M, 128)` 或 `WGMMA::M*2`（大 BLOCK_M 分波） |
| `accum[]` | **单次 WGMMA** 的 FP32 结果（未乘 scale） |
| `final_accum[]` | **整个 K 维** 累加后的 FP32（已 promotion），长度 × `BLOCK_M/WAVE_BLOCK_M` |
| `do_wgmma_store` | 该线程是否参与 **STSM 写回**（小 BLOCK_M 时只有部分 warp 存寄存器结果） |

### L258–266 `empty_barrier_arrive`（consumer 释放 stage）

Math 用完 `smem_a/b/sfa[stage_idx]` 后通知 TMA：

- **`kNumTMAMulticast == 1`**：lane 0 调 `empty_barriers[stage_idx]->arrive()`。
- **否则**：lane 0/1 向 cluster 内 **target CTA** 发 `arrive(target_cta)`（见 [Cluster](#cluster)）。

在 **每个 `local_idx` 波次的最后一轮**（L319–320）调用，确保 WGMMA 已完成再 release。

### L268–345 有效 tile：K 循环 + WGMMA + promotion

#### L269 `is_computation_valid`

Grouped GEMM 中 M 方向可能有 **padding / 无效行**；false 则跳过 WGMMA（走 L346–351 仅 sync pipeline）。

#### L271–276 `dispatch_num_former_iters`

把运行时 `num_former_iters` **映射为编译期常量**（见 L1–35 导读），使 L337 的 `predicate` 可被 **常量折叠**（性能关键）。

#### L278–289 每个 K-block

```text
读 smem_sfb → scale_b_0（+ scale_b_1?）
full_barriers[stage_idx]->wait(phase)   // 等 TMA 填完本 stage
```

`scale_b` 按 **`k_block_idx`** 索引 K 向 scale 行；非 uniform 时第二行在 `+ shape_k_scales`。

#### L293–316 WGMMA 内层

对每个 `local_idx`（M 方向一波 `WAVE_BLOCK_M`）：

1. **L298–299**：`ld_shared` 读 `scale_a_0/1`（SFA，`r_0/r_1 + m_offset`）；必须在 `warpgroup_arrive` **之前**（L297 注释），避免下一 tile 污染 smem。
2. **L305–316**：标准 WGMMA 序列：
   - `warpgroup_fence_operand` → `warpgroup_arrive` → 循环 `WGMMA::wgmma`（K 方向每 32 通道一条）→ `warpgroup_commit_batch` → `warpgroup_wait<0>`
3. **`scale_d` 参数 `k`**：内层 `k==0` 时清零 accum，后续 K 切片 **累加**（标准 GEMM K 累加）。

`a_desc.reg32_[0]` / `b_desc.reg32_[0]` 随 `k` 更新 smem 偏移（以 16B 为单位，WGMMA 描述符编码约定）。

#### L326–342 Scale promotion

WGMMA 只算 **FP8×FP8 → FP32 点积**，不含 scale。此处：

```cpp
final_accum[...] += (scale_a * scale_b) * accum[...]
```

- **`scale_0_0 = scale_a_0 * scale_b_0`** 等：A 的两行 M（`r_0/r_1`）× B 的 1–2 条 N 向 scale。
- **`predicate`**（L337）：`kMustUseUniformedScaleB` 或 `i < num_former_iters` 选 `scale_b_0` vs `scale_b_1`（跨 B-scale 带边界）。
- 四个 accum 元素一组 unroll（L338–341），对应 WGMMA 输出布局。

### L346–351 无效 tile：只同步 pipeline

```cpp
for (k_block_idx ...) {
    full_barriers[stage_idx]->wait(phase);
    empty_barrier_arrive();
}
```

不算 WGMMA，但仍 **消费 TMA 数据并 release stage**，否则 TMA 侧会 **死锁**（full 无人 wait、empty 无人 arrive）。

### 本节 Math↔TMA 握手小结

```text
每个 k_block（同一 stage_idx）:
  TMA:  empty.wait(phase^1) → copy → full.expect_tx
  Math: full.wait(phase) → WGMMA → promotion → empty.arrive
  advance_pipeline (两侧各一份 stage_idx/phase)
```

**`final_accum`** 在该 tile 的全部 K-block 跑完后，交给 **L353 起 Epilogue**（STSM 写 `smem_d`、TMA store D）。

---

## L353–439：Epilogue（STSM → TMA store D）

仍在 **`while (get_next_block)`** 内、K 循环 **之后**：把 `final_accum`（FP32）经 **BF16 STSM** 写入 `smem_d`，再 **TMA store** 到 gmem 的 D。STSM 的 smem 寻址（swizzle vs linear）是本章重点，详见 [L382–408 逐步导读](#epilogue-swizzle)。

源码（L354–439）：

```cpp
constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode == 0 ? BLOCK_N : (kSwizzleDMode / sizeof(nv_bfloat16));
constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;

if (not do_wgmma_store)
    continue;

if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
    cute::tma_store_wait<0>();
cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

for (local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
    for (i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
        /* 计算 smem_ptr（swizzle 或 linear）*/
        ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(..., smem_ptr);
    }
}
cute::tma_store_fence();
cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
    cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_ptr, n_idx, m_idx);
    cute::tma_store_arrive();
}
__syncwarp();
```

### L354–361 编译期检查与 TMA D 分块

| 符号 | 含义 |
|------|------|
| `TMA_D_BLOCK_N` | 每次 TMA store 在 N 向覆盖列数：无 swizzle 时 = 整块 `BLOCK_N`；有 swizzle 时 = `kSwizzleDMode / 2`（BF16 字节 swizzle 宽度换算成元素数） |
| `WGMMA_M_PER_WARP` | `WGMMA::M / 4`（64/4=16）：STSM 寻址里 **每条 warp 负责的 M 行数** |
| L359–361 断言 | `BLOCK_N` 能被 `TMA_D_BLOCK_N` 整除；TMA store 条数 `BLOCK_N/TMA_D_BLOCK_N ≤ 32`；对齐满足 128B swizzle / STSM |

Host 建 `tensor_map_d` 时 swizzle 模式须与 `kSwizzleDMode` 一致，否则 TMA 读 smem 布局错误。

### L363–365 跳过不参与 store 的线程

`do_wgmma_store == false` 的线程（小 `BLOCK_M` 时部分 warp）**不参与** STSM / TMA store，直接 `continue` 处理下一 tile。

### L367–370 等上一轮 TMA store + NamedBarrier

```cpp
if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
    cute::tma_store_wait<0>();
cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);
```

- **persistent 调度**：同一 CTA 连续处理多个 tile；当前 tile 写 `smem_d` 前，须等 **上一 tile** 的 TMA store **完成**（否则 smem_d 仍被 in-flight store 占用）。
- 只有 **`threadIdx.x < BLOCK_N / TMA_D_BLOCK_N`** 的线程发过 TMA store，由它们 `tma_store_wait`。
- **NamedBarrier id=1**：参与 store 的 `kNumWGMMAStoreThreads` 对齐后再 STSM，避免与上一波 store 交叠。

### L372–417 STSM：`final_accum` → `smem_d`

**STSM**（Store Matrix）：Hopper 指令，把寄存器里的矩阵片段 **按 TMA 期望的 smem layout** 写入 shared memory（此处 FP32→BF16 转换）。

#### 双重循环

| 循环 | 含义 |
|------|------|
| `local_idx` | 与 WGMMA 相同，沿 M 的 `WAVE_BLOCK_M` 波次 |
| `i` | 每个 WGMMA 输出块内，按 **8 列 N** 为一组（`kNumAccum/4` 组；每组 4 个 FP32 → 2×`bfloat162`） |

#### L382–408 smem 地址：swizzle vs linear

<a id="epilogue-swizzle"></a>

源码（L382–408）：

```cpp
if constexpr (kSwizzleDMode > 0) {
    constexpr uint32_t kNumBankGroupBytes = 16;
    auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);
    auto bank_group_index = in_atom_offset + lane_idx * (kSwizzleDMode / kNumBankGroupBytes);
    constexpr bool kHasShortcut = (kSwizzleDMode / kNumBankGroupBytes) == 8;
    auto row = kHasShortcut ? (in_atom_offset / 8 + lane_idx) : (bank_group_index / 8);
    auto col = kHasShortcut ? (in_atom_offset) : (bank_group_index % 8);
    col ^= row % (kSwizzleDMode / 16);
    smem_ptr = reinterpret_cast<uint8_t*>(smem_d)
        + warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode)
        + m_offset * kSwizzleDMode
        + atom_offset * BLOCK_M * kSwizzleDMode
        + row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
} else {
    smem_ptr = reinterpret_cast<uint8_t*>(smem_d
        + (m_offset + warp_idx * WGMMA_M_PER_WARP + lane_idx) * BLOCK_N + i * 8);
}
```

**为何需要 swizzle？** TMA store 从 smem 读 D 时，要求 layout 与 Host 建 `tensor_map_d` 时的 **128B swizzle** 一致；若 STSM 按线性 `(m,n)` 写，TMA 会读到错列。STSM 负责把 WGMMA 寄存器布局 **转** 成 TMA 可消费的 smem 布局。

**典型配置**（`kSwizzleDMode = 128`，BF16，`TMA_D_BLOCK_N = 64`）：

```text
smem_d 按 swizzle atom 划分（每个 atom 宽 kSwizzleDMode=128 字节 ≈ 64 列 BF16）
┌─ atom 0 (N 列 0..63) ─┬─ atom 1 (N 列 64..127) ─┐ …
│  128B swizzle 内部     │  128B swizzle 内部        │
│  row/col + XOR         │                           │
└────────────────────────┴───────────────────────────┘
         ▲                           ▲
    atom_offset=0              atom_offset=1
```

**逐步含义**（`kSwizzleDMode > 0` 分支）：

| 步骤 | 变量 | 含义 |
|------|------|------|
| 1 | 循环 `i` | WGMMA 输出按 **8 列 N** 分组；每组 4 个 FP32 → 一次 STSM 写 2×`bfloat162` |
| 2 | `atom_offset` | 当前 `i` 落在 N 向 **第几个 swizzle atom**（宽 `TMA_D_BLOCK_N` 列） |
| 3 | `in_atom_offset` | atom **内部** 第几个「8 列组」 |
| 4 | `bank_group_index` | 在 atom 内，由 **`lane_idx`** 决定写哪条 bank group（16B 粒度；故 STSM 有效地址多来自 **16 个 lane**） |
| 5 | `row`, `col` | 把 atom 重排成 `(行 × 8 列)` 视图；`kHasShortcut` 为真时走注释 L393 的快捷路径（`128/16=8` bank groups） |
| 6 | `col ^= row % (kSwizzleDMode/16)` | **XOR swizzle**：打乱列索引，避免 smem bank 冲突、满足 TMA 128B 线宽 |
| 7 | 最终 `smem_ptr` | 基址 `smem_d` + **warp / M 波次 / atom** 偏移 + atom 内 `(row,col)` 字节偏移 |

**指针各项**（L400–404）：

| 加项 | 作用 |
|------|------|
| `warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode)` | 不同 warp 负责不同 M 行带（每 warp 16 行，`WGMMA_M_PER_WARP=16`） |
| `m_offset * kSwizzleDMode` | 当前 WGMMA **波次** 在 M 上的偏移 |
| `atom_offset * BLOCK_M * kSwizzleDMode` | 跳到 N 向第 `atom_offset` 个 swizzle atom |
| `row * 128 + col * 16` | atom 内行列（`kNumBankGroupBytes*8=128` 行 stride） |

**`kSwizzleDMode == 0`**（L406–407）：无 XOR，线性地址 `(m_row * BLOCK_N + n_col)`，仅适合无 TMA swizzle 的 D layout。

**与 TMA store 的衔接**（L421–427）：发 store 的线程按 **`in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N`** 取 smem **`smem_d + in_block_n_offset * BLOCK_M`**——即每个线程负责 **一整列 swizzle atom 对应的 smem 条带**（列 major，`BLOCK_M` 行连续），与 STSM 写入的 atom 布局一致。

更完整的 swizzle 背景见 [05a §6](./05a-sm90-fp8-gemm-principles.md) / [05 §Epilogue](./05-sm90-fp8-2.2-1d2d-cuh.md)。

#### L411–415 `SM90_U32x2_STSM_N`

```cpp
ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
    __float22bfloat162_rn({accum0, accum1}),
    __float22bfloat162_rn({accum2, accum3}),
    smem_ptr);
```

一次写 **2×bfloat162**（4 个 FP32 经 RN 舍入）；注释 L410：实际只用 **16 个 lane** 的有效地址（与 warp 内 STSM 布局一致）。

### L418–419 fence + 第二次 NamedBarrier

```cpp
cute::tma_store_fence();
cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);
```

STSM 走 **async proxy**；`tma_store_fence` 保证 smem 写入对 **后续 TMA store 指令** 可见，再全组同步后发起 TMA。

### L421–437 TMA store D → gmem

```cpp
if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
    auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
    auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
    auto n_idx = epilogue_type_t::apply_index_n<TMA_D_BLOCK_N>(n_block_idx * BLOCK_N + in_block_n_offset);
    auto m_idx = scheduler.get_global_idx<...>(shape_m, BLOCK_M, m_block_idx);
    cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_ptr, n_idx, m_idx);
    cute::tma_store_arrive();
}
__syncwarp();
```

| 要点 | 说明 |
|------|------|
| **线程分工** | 每个 `threadIdx.x` 负责 N 向一条 **宽 `TMA_D_BLOCK_N`** 的 slice；共 `BLOCK_N / TMA_D_BLOCK_N` 个线程发 store |
| **`smem_ptr`** | `smem_d + in_block_n_offset * BLOCK_M`：smem 里 D 按 **列 major 条带**（与 TMA map 一致） |
| **`n_idx` / `m_idx`** | gmem 坐标；`epilogue_type_t::apply_index_n` 可变换 N（如 head split，见 [`epilogue/transform.cuh`](../../../deep_gemm/include/deep_gemm/epilogue/transform.cuh)） |
| **Batched** | `SM90_TMA_STORE_3D` + `current_group_idx` 作为 batch 维 |
| **`tma_store_arrive()`** | 登记 TMA store 批次；与下一 tile 开头 `tma_store_wait<0>`（L368）配对 |

Epilogue 结束后 **`while (get_next_block)`** 取下一 tile；TMA warpgroup 可能已在并行路径处理下一 tile 的 load（warp 0 store / warp 1+ load 重叠，见 SFB 注释）。

### Epilogue 数据流

```text
final_accum (FP32, 寄存器)
    │ STSM + RN→BF16
    ▼
smem_d (BF16, swizzle 布局)
    │ TMA_STORE_2D + tma_store_arrive
    ▼
D tensor (gmem)
```
>
---

### L440 Math 分支闭括号

```cpp
}  // L440：结束 L210 `else {`（Math warpgroup 整块）
```

无新逻辑，仅闭合 warpgroup 分叉；与 L161 `if (warp_idx >= 4)` 的 TMA 分支配对。

---

## L441–449：非 sm_90 占位与文件尾

源码结构（L439–449）：

```text
L439:  }        ← while (get_next_block) 结束
L440:  }        ← Math warpgroup else 分支结束（见上节）
L441: #else     ← 非 sm_90 device 编译路径
L442–443: assert(false) 占位
L444: #endif
L445: }        ← kernel 函数结束
L447: };       ← namespace deep_gemm
L449: #pragma clang diagnostic pop
```

```cpp
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_90a");
#endif
}  // sm90_fp8_gemm_1d2d_impl

};  // namespace deep_gemm

#pragma clang diagnostic pop
```

| 行 | 含义 |
|----|------|
| L441 `#else` | 与 L54 `#if (__CUDA_ARCH__ >= 900)` 配对：在 **非 Hopper device 编译路径** 下 |
| L442–443 | 仅 block0 thread0 `assert(false)`，**占位**使 host 侧 JIT 解析/链接通过，但 **不能在非 sm_90 上运行** |
| L445 `}` | kernel 函数结束 |
| L447 | 关闭 `namespace deep_gemm` |
| L449 | 恢复 L3–4 抑制的 Clang diagnostic |

---

## 全文小结

```text
Host JIT 实例化 sm90_fp8_gemm_1d2d_impl<模板参数…>
Launch: grid = num_sms, block = TMA线程 + Math线程, smem = smem_size

每个 CTA（persistent）:
  prefetch tensor maps
  init mbarrier
  分叉:
    TMA warpgroup:  while(tile) for(k) empty.wait → TMA A,SFA,B → full.expect_tx
    Math warpgroup: while(tile) load SFB → for(k) full.wait → WGMMA → promotion → empty.arrive
                    → STSM → TMA store D
```

逐行范围 **L1–449** 已全部覆盖。API 索引见 [05c](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md)；段落级导读见 [05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md)。

---

## 文档审校记录（对照源码）

| 类别 | 结论 |
|------|------|
| **行号覆盖** | L1–449 全覆盖；**L440** 已单列（Math `else` 分支闭括号） |
| **已修正错误** | ① B-scale 带措辞；② SFA `inner/outer`；③ `WAVE_BLOCK_M`；④ `get_pipeline_config`；⑤ L2 cache tile 遍历 |
| **结构** | warpgroup 分叉归 L161–209；lane/Cluster 移至 **L122 节**（紧接 `cluster_sync`） |
| **加强（本轮）** | ① Epilogue swizzle [逐步导读](#epilogue-swizzle) + 源码与数值例；② L440 独立小节；③ 关键节 HTML 锚点；④ TMA store 表格错字 slice |
| **交叉引用** | TMA/Math 握手、warp 4–6 分工、persistent 调度、`phase` 0/1 一致 |

---
