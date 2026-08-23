# 05c — `sm90_fp8_gemm_1d2d.cuh` 中的 CUTLASS / CuTe / WGMMA / ptx / tma / CUDA / DeepGEMM common 用法小结

> **源码**：[`deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)  
> **关联**：[05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md)、[05a-sm90-fp8-gemm-principles.md](./05a-sm90-fp8-gemm-principles.md)、[03-cute-umma.md](./03-cute-umma.md)  
> **头文件**：`cutlass/arch/{barrier,reg_reconfig}.h`；`cute/arch/{cluster_sm90,copy_sm90_desc,copy_sm90_tma}.hpp`；`deep_gemm/include/deep_gemm/mma/sm90.cuh`；`deep_gemm/include/deep_gemm/ptx/{utils,ld_st,wgmma}.cuh`；`deep_gemm/include/deep_gemm/common/{math,utils,tma_copy}.cuh`；`deep_gemm/include/deep_gemm/scheduler/gemm.cuh`

---

## 1. 一句话结论

本 kernel **没有** 使用 CUTLASS `GemmUniversal` 或 CuTe 高层 `Layout` / `local_tile` / `TiledMMA`。第三方库只提供 **Hopper 底层原语**：

| 库 / 类型 | 前缀 | 在本 kernel 中的角色 |
|-----------|------|----------------------|
| **CUTLASS** | `cutlass::arch` | mbarrier 流水、warpgroup 寄存器重配、NamedBarrier |
| **CuTe** | `cute::` | TMA 描述符与 load/store、cluster 同步、UMMA Major、`GmmaDescriptor` |
| **WGMMA** | `WGMMA::` | FP8 SS 矩阵乘 tile 形状常量 + `wgmma()` 指令发射（类型别名，非独立命名空间） |
| **ptx** | `ptx::` | DeepGEMM 自有 PTX 薄封装：lane id、smem ld/st、warpgroup 同步、STSM |
| **tma** | `tma::` | TMA **load** 薄封装：按 swizzle 切 atom、选 2D/3D/multicast 变体 |
| **CUDA** | `__*` / `cuda*` / `threadIdx` 等 | 内核声明、smem、CTA/warp 同步、shuffle、Grid Dependency |
| **math / utils / sched** | `math::` `utils::` `sched::` | 编译期/运行时算术、smem 多 stage 访问器、persistent block 调度 |

TMA load 经 `tma::copy`；store 直接 `cute::SM90_TMA_STORE_*`。block 遍历与全局坐标由 `sched::Scheduler` 负责；smem 布局对齐由 `math::` 计算；stage 化指针由 `utils::PatternVisitor` 索引。

---

# 上篇：CUTLASS（`cutlass::`）

## 2. CUTLASS 直接 `#include`

| 头文件 | 提供的符号 | 在本 `.cuh` 中 |
|--------|------------|----------------|
| [`cutlass/arch/barrier.h`](../../../third-party/cutlass/include/cutlass/arch/barrier.h) | `ClusterTransactionBarrier`、`NamedBarrier`、`fence_barrier_init` | **直接使用** |
| [`cutlass/arch/reg_reconfig.h`](../../../third-party/cutlass/include/cutlass/arch/reg_reconfig.h) | `warpgroup_reg_alloc`、`warpgroup_reg_dealloc` | **直接使用** |

## 3. `cutlass::` 符号总表

| 符号 | 命名空间 | 行号（约） | 作用 |
|------|----------|------------|------|
| `ClusterTransactionBarrier` | `cutlass::arch` | L63 | smem **mbarrier** + **tx-count**（TMA 异步字节跟踪） |
| `fence_barrier_init()` | `cutlass::arch` | L135 | barrier 初始化后对 async proxy fence |
| `warpgroup_reg_dealloc<40>()` | `cutlass::arch` | L164 | TMA warpgroup 压低寄存器上限 |
| `warpgroup_reg_alloc<232/248>()` | `cutlass::arch` | L212 | Math warpgroup 抬高寄存器上限 |
| `NamedBarrier::sync(threads, id)` | `cutlass::arch` | L246、L370、L419 | CTA 内 named barrier（SFB / epilogue） |

### 3.1 `ClusterTransactionBarrier` 调用

| 方法 | 调用方 | 行号 | 语义 |
|------|--------|------|------|
| `init(count)` | TMA elected warp | L130–131 | 初始化 `full`/`empty` 各 `kNumStages` 个 |
| `wait(phase)` / `wait(phase^1)` | TMA / Math | L180、L207、L289、L349 | 等 mbarrier phase 完成 |
| `arrive_and_expect_tx(bytes)` | TMA | L200 | 登记本 stage 期望 TMA 字节数 |
| `arrive()` / `arrive(cta_id)` | Math | L261、L264 | 释放 `empty` stage（含 multicast） |

### 3.2 `NamedBarrier::sync` 三处

| 行号 | 线程数 | id | 目的 |
|------|--------|-----|------|
| L246 | `kNumMathThreads` | 0 | SFB → `smem_sfb` 后对齐 |
| L370 | `kNumWGMMAStoreThreads` | 1 | `tma_store_wait` 后、STSM 前 |
| L419 | `kNumWGMMAStoreThreads` | 1 | STSM + `tma_store_fence` 后、TMA store 前 |

## 4. CUTLASS 宏（非 `cutlass::`）

| 宏 | 位置 | 含义 |
|----|------|------|
| `CUTLASS_DEVICE` | L27 | `dispatch_num_former_iters` |
| `CUTLASS_GLOBAL` | L47 | `sm90_fp8_gemm_1d2d_impl` kernel 入口 |

## 5. 本 kernel 不用的 CUTLASS 能力

`GemmUniversal`、`cutlass::epilogue::`、`cutlass::pipeline::`、`ReservedNamedBarriers` 预留名等均未使用。

---

# 下篇：CuTe（`cute::`）

## 6. CuTe 直接 `#include`

| 头文件 | 主要能力 | 在本 `.cuh` 中的用法 |
|--------|----------|----------------------|
| [`cute/arch/cluster_sm90.hpp`](../../../third-party/cutlass/include/cute/arch/cluster_sm90.hpp) | cluster CTA 同步与 rank | `cluster_sync`、`block_rank_in_cluster` |
| [`cute/arch/copy_sm90_desc.hpp`](../../../third-party/cutlass/include/cute/arch/copy_sm90_desc.hpp) | TMA 描述符类型与预取 | `TmaDescriptor`、`prefetch_tma_descriptor` |
| [`cute/arch/copy_sm90_tma.hpp`](../../../third-party/cutlass/include/cute/arch/copy_sm90_tma.hpp) | SM90 TMA load/store PTX 封装 | `SM90_TMA_STORE_*`、`tma_store_*`；load 经 `tma_copy.cuh` |

## 7. `.cuh` 内直接出现的 `cute::` 符号

### 7.1 模板与类型

| 符号 | 行号 | 作用 |
|------|------|------|
| `cute::UMMA::Major` | L37（`kMajorSFB`）、L238–239 | SFB 2D 的 K/MN major；决定 `stride_n_sfb` / `stride_k_sfb` |
| `cute::UMMA::Major::MN` | L238–239 | 与 `Major::K` 二选一比较 |
| `cute::TmaDescriptor` | L50–53 | kernel 形参：`tensor_map_a/b/d/sfa`（`__grid_constant__`） |
| `cute::Int<N>` | L29 | `dispatch_num_former_iters` 编译期分支：把运行时 `num_former_iters` 传给模板 lambda |

### 7.2 Cluster 与线程选举

| 符号 | 行号 | 作用 |
|------|------|------|
| `cute::elect_one_sync()` | L92、L125、L168 | warp 内选举 **唯一** 执行线程（预取 TMA 描述符、init barrier、发 TMA） |
| `cute::cluster_sync()` | L139 | `kNumTMAMulticast > 1` 时，cluster 内 CTA 在 barrier init 后同步 |
| `cute::block_rank_in_cluster()` | L263 | multicast 时确定 `empty_barrier.arrive` 的目标 CTA |

### 7.3 TMA 描述符与预取

| 符号 | 行号 | 作用 |
|------|------|------|
| `cute::prefetch_tma_descriptor(&map)` | L93–96 | 将 128B tensor map 预取到 cache；形参须为 `__grid_constant__`（见 CUDA §27.1） |

### 7.4 TMA store（epilogue）

| 符号 | 行号 | 作用 |
|------|------|------|
| `cute::tma_store_wait<0>()` | L369 | 等上一轮 TMA store 完成（bulk-group） |
| `cute::tma_store_fence()` | L418 | STSM 写 smem 后，对 store 路径 fence |
| `cute::SM90_TMA_STORE_2D::copy` | L434 | Normal/grouped：`smem_d → global D` |
| `cute::SM90_TMA_STORE_3D::copy` | L431 | Batched：多一维 batch 索引 |
| `cute::tma_store_arrive()` | L436 | 提交 bulk async store group |

## 8. 经 include 间接使用的 `cute::`（kernel 依赖但未直接写）

### 8.1 `deep_gemm/include/deep_gemm/common/tma_copy.cuh`（kernel L189–199 调用 `tma::copy`）

| 符号 | 作用 |
|------|------|
| `cute::SM90_TMA_LOAD_2D::copy` | 常规模 load A/B/SFA |
| `cute::SM90_TMA_LOAD_MULTICAST_2D::copy` | cluster multicast load |
| `cute::SM90_TMA_LOAD_3D::copy` | Batched 3D load |
| `cute::SM90_TMA_LOAD_MULTICAST_3D::copy` | Batched + multicast |
| `cute::TMA::CacheHintSm90/Sm100::EVICT_NORMAL` | TMA cache hint 常量 |
| `cute::block_rank_in_cluster()` | multicast 时仅 leader CTA 发指令 |

### 8.2 `deep_gemm/include/deep_gemm/mma/sm90.cuh`（kernel L218–219 `make_smem_desc`、L310 `WGMMA::wgmma`）

| 符号 | 作用 |
|------|------|
| `cute::GmmaDescriptor` | WGMMA 的 smem 矩阵描述符类型 |
| `cute::SM90::GMMA::*` | FP8 WGMMA PTX 指令族（`MMA_64xNx32_...` 等） |
| `cute::SM90::GMMA::Major` / `LayoutType` | smem swizzle 与 major 映射（`B32/B64/B128`） |
| `cute::UMMA::Major` | 与 GMMA Major 转换（`to_sm90_major`） |
| `cute::index_sequence` / `make_index_sequence` | 展开多段 WGMMA 调用 |

### 8.3 `deep_gemm/include/deep_gemm/scheduler/gemm.cuh`（kernel L150 `sched::Scheduler`）

| 符号 | 作用 |
|------|------|
| `cute::max` | grouped 索引 offset |
| `cute::numeric_limits<uint32_t>::max` | swizzle 分组启发式 |

## 9. 按阶段：CuTe 在数据通路中的位置

```text
Host JIT
  cuTensorMapEncodeTiled → 填入 cute::TmaDescriptor
       ↓
Device 启动
  prefetch_tma_descriptor ×4
  elect_one_sync → init mbarrier → cluster_sync?
       ↓
K 维 mainloop（TMA 侧）
  elect_one_sync → tma::copy → cute::SM90_TMA_LOAD_2D[/_MULTICAST]
       ↓（mbarrier 用 cutlass::arch::ClusterTransactionBarrier）
Math 侧
  make_smem_desc → cute::GmmaDescriptor
  WGMMA::wgmma → cute::SM90::GMMA PTX
       ↓
Epilogue
  tma_store_wait → STSM → tma_store_fence
  → SM90_TMA_STORE_2D/3D → tma_store_arrive
```

## 10. 本 kernel 不用的 CuTe 能力

- `cute::Layout`、`cute::Tensor`、`local_tile`、`TiledMMA`、`make_tma_atom`（Host 侧 DeepGEMM 自有 helper 建描述符）
- CuTe 高层 pipeline 类（手写 `phase` + mbarrier）
- SM100 / `tcgen05` 相关 API（本文件仅 `#if` 分支里为 SM100 保留的 load 变体在 `tma_copy.cuh`，1D2D SM90 主路径不走）

---

# WGMMA（`WGMMA::`）

## 11. `WGMMA` 是什么

`WGMMA` **不是** CUDA/CUTLASS 里的独立命名空间，而是 kernel 内的 **类型别名**（L62）：

```cpp
using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;
```

展开后为 `deep_gemm::mma::sm90::FP8MMA<BLOCK_N, cute::SM90::GMMA::MMA_64xNx32_F32E4M3E4M3_SS_TN()>`。  
JIT 时 `BLOCK_N` 为编译期常量（8 的倍数，最大 256），故 `WGMMA::` 上的 `M`/`K`/`kNumAccum` 与具体 `MMA_64xNx32_...` 变体均在编译期确定。

| 定义位置 | 头文件 |
|----------|--------|
| `FP8MMA` / `FP8MMASelector` | [`deep_gemm/include/deep_gemm/mma/sm90.cuh`](../../../deep_gemm/include/deep_gemm/mma/sm90.cuh) L14–75 |
| `make_smem_desc`（配套，非 `WGMMA::` 成员） | 同文件 L195–209；kernel L218–219 调用 |
| warpgroup 同步（配套，在 `ptx::`） | [`deep_gemm/include/deep_gemm/ptx/wgmma.cuh`](../../../deep_gemm/include/deep_gemm/ptx/wgmma.cuh) |

## 12. `FP8MMA` 提供的静态成员（经 `WGMMA::` 访问）

| 成员 | 值（FP8 SS） | 公式 / 说明 |
|------|--------------|-------------|
| `WGMMA::M` | **64** | 每条 WGMMA 指令覆盖的 M 行（一个 math warpgroup） |
| `WGMMA::N` | **`BLOCK_N`** | N tile 宽度；`.cuh` 正文未写 `WGMMA::N`，一律用模板参数 `BLOCK_N` |
| `WGMMA::K` | **32** | 单条 WGMMA 在 K 维的步长；`BLOCK_K=128` → 内层循环 4 次 |
| `WGMMA::kNumAccum` | **`BLOCK_N / 2`** | `M * N / 128`；warpgroup 累加器 float 个数 |
| `WGMMA::wgmma(desc_a, desc_b, d, scale_d)` | 静态方法 | 发射 `MMA_64xBLOCK_Nx32_F32E4M3E4M3_SS_TN`；`scale_d` 为 `bool`，`k==0` 时清零累加 |

底层 `wgmma` 通过 `cute::make_index_sequence<N_/2>` 展开 `cute::SM90::GMMA::MMA::fma`，`scale_d ? ScaleOut::One : ScaleOut::Zero` 控制是否累加。

## 13. `.cuh` 内 `WGMMA::` 符号总表

### 13.1 编译期约束与 smem 布局

| 符号 | 行号 | 作用 |
|------|------|------|
| `WGMMA::M` | L64 | `BLOCK_M % M == 0` 或 `BLOCK_M < M` |
| `WGMMA::M` | L83 | `WGMMA_A_SIZE_PER_STAGE = M * BLOCK_K * sizeof(fp8)`，校验 smem 够用 |
| `WGMMA::M` | L218 | `make_smem_desc` 基址：`math_wg_idx * M * BLOCK_K`（每个 math warpgroup 一块 A） |

### 13.2 分波（wave）与线程分工

| 符号 | 行号 | 作用 |
|------|------|------|
| `WGMMA::M` | L249 | `WAVE_BLOCK_M = BLOCK_M <= M ? BLOCK_M : M * 2`（每波最多 128 行） |
| `WGMMA::kNumAccum` | L251 | `accum[]` 与 `final_accum[]` 数组长度 |
| `WGMMA::M` | L255–256 | `kNumWGMMAStoreThreads = WAVE_BLOCK_M * (128/M)`；`do_wgmma_store` 判定 |
| `WGMMA::M` | L269 | `scheduler.is_computation_valid(..., math_wg_idx * M)` |
| `WGMMA::M` | L357 | `WGMMA_M_PER_WARP = M / 4 = 16`（STSM 写 smem_d 的 warp 行距） |

### 13.3 K 维 mainloop（核心乘加）

| 符号 | 行号 | 作用 |
|------|------|------|
| `WGMMA::kNumAccum` | L303–304、L314–315 | `warpgroup_fence_operand` 遍历所有累加寄存器 |
| `WGMMA::K` | L307–309 | 内层 `k` 循环上界 `BLOCK_K/K`；更新 `a_desc`/`b_desc` 的 `reg32_[0]` 偏移（÷16 为 GMMA 描述符粒度） |
| **`WGMMA::wgmma`** | **L310** | **唯一显式调用的方法**：`wgmma(a_desc, b_desc, accum, k)`，`k` 作 `scale_d` |

配套 **非** `WGMMA::` 但紧邻的 warpgroup 原语（`ptx::`，L305–316）：

| 符号 | 作用 |
|------|------|
| `ptx::warpgroup_arrive()` | 进入 WGMMA batch |
| `ptx::warpgroup_commit_batch()` | 提交已发射的 WGMMA 组 |
| `ptx::warpgroup_wait<0>()` | 等待 WGMMA 完成 |
| `ptx::warpgroup_fence_operand` | 防止编译器非法复用累加寄存器 |

### 13.4 Scale 融合与 epilogue（STSM）

| 符号 | 行号 | 作用 |
|------|------|------|
| `WGMMA::kNumAccum` | L333、L335 | `final_accum` 按 `local_idx` 切片；每 4 个 float 对应一条 scale 谓词 |
| `WGMMA::kNumAccum` | L373 | 静态断言 `% 4 == 0`（STSM `x2` 向量化） |
| `WGMMA::kNumAccum` | L377、L379 | epilogue 再遍历 `final_accum`，`ptx::SM90_U32x2_STSM` 写 `smem_d` |

## 14. 按阶段：`WGMMA::` 在 Math 侧的位置

```text
math_wg_idx 选定
  make_smem_desc(smem_a + wg_idx * WGMMA::M * BLOCK_K)  →  a_desc / b_desc
       ↓
K block 循环（每 stage）
  full_barrier.wait
  local_idx 波（BLOCK_M / WAVE_BLOCK_M）
    ld_shared scale_a（do_wgmma_store 线程）
    warpgroup_arrive
    for k in 0 .. BLOCK_K/WGMMA::K:
        更新 desc 偏移（步长 WGMMA::K）
        WGMMA::wgmma(a_desc, b_desc, accum, k)   ← 唯一 WGMMA:: 方法调用
    warpgroup_commit → warpgroup_wait
    scale 融合 → final_accum[WGMMA::kNumAccum * local_idx]
       ↓
Epilogue（do_wgmma_store）
  STSM：按 WGMMA::kNumAccum/4 写 smem_d（warp 行距 WGMMA::M/4）
  → TMA store
```

## 15. 本 kernel 不用的 WGMMA 相关能力

- `mma::sm90::BF16MMASelector` / `TF32MMASelector`（其他 kernel 专用）
- `mma::sm90::make_gmma_desc` / `advance_gmma_desc_lo`（BF16 GEMM 的 swizzle 描述符；本 kernel FP8 用固定 layout `1` 的 `make_smem_desc`）
- `WGMMA::N` 字面量（一律用模板 `BLOCK_N`）
- Register-source（RS）WGMMA（本路径为 **SS**：shared × shared）

---

# ptx（`ptx::`）

## 16. `ptx::` 是什么

`deep_gemm::ptx` 是 DeepGEMM 对 **Hopper PTX 指令** 的薄封装，命名空间为 `ptx::`（kernel 在 `namespace deep_gemm` 内，故可直接写 `ptx::`）。本 kernel 直接 `#include` 三个头文件，**不** 使用 `ptx/tma.cuh`、`ptx/tcgen05.cuh`（TMA 走 CuTe）。

| 头文件 | 本 kernel 用到的符号 |
|--------|----------------------|
| [`deep_gemm/include/deep_gemm/ptx/utils.cuh`](../../../deep_gemm/include/deep_gemm/ptx/utils.cuh) | `get_lane_idx` |
| [`deep_gemm/include/deep_gemm/ptx/ld_st.cuh`](../../../deep_gemm/include/deep_gemm/ptx/ld_st.cuh) | `ld_shared`、`st_shared`、`SM90_U32x2_STSM_N` |
| [`deep_gemm/include/deep_gemm/ptx/wgmma.cuh`](../../../deep_gemm/include/deep_gemm/ptx/wgmma.cuh) | `warpgroup_arrive`、`warpgroup_commit_batch`、`warpgroup_fence_operand`、`warpgroup_wait` |

## 17. `.cuh` 内 `ptx::` 符号总表

### 17.1 线程索引（`utils.cuh`）

| 符号 | 行号 | 底层 PTX | 作用 |
|------|------|----------|------|
| `ptx::get_lane_idx()` | L89 | `mov.u32 %0, %laneid` | 当前线程在 warp 内的 lane（0–31）；用于 `empty_barrier.arrive` 的 lane 0 判定、multicast 目标 CTA 选择 |

### 17.2 Shared memory 读写（`ld_st.cuh`）

| 符号 | 行号 | 底层 PTX | 作用 |
|------|------|----------|------|
| `ptx::st_shared(float* ptr, float val)` | L244 | `st.shared.f32` | Math 侧（`threadIdx.x >= 32`）把 **B scale（SFB）** 从 global 写入 `smem_sfb` |
| `ptx::ld_shared(float* ptr)` | L283 | `ld.shared.f32` | K 循环内读 `smem_sfb` 的 `scale_b_0` |
| `ptx::ld_shared(float* ptr)` | L286 | 同上 | 非 uniform B scale 时读第二行 `scale_b_1` |
| `ptx::ld_shared(float* ptr)` | L298–299 | 同上 | `do_wgmma_store` 线程读 `smem_sfa` 的 `scale_a_0` / `scale_a_1`（须在 `warpgroup_arrive` **之前**） |

选用显式 `ld.shared` / `st.shared` 而非普通 C++ 访存，是为了生成可预期的 PTX、避免编译器对 smem 访问重排（尤其 scale 须在 WGMMA batch 前读完）。

### 17.3 Warpgroup 同步（`wgmma.cuh`）

与 `WGMMA::wgmma` 成对出现，包裹单次 wave 内的 WGMMA batch（L303–316）：

| 符号 | 行号 | 底层 PTX | 作用 |
|------|------|----------|------|
| `ptx::warpgroup_fence_operand(accum[i])` | L304、L315 | 内联 asm `"+f"(reg)` | 标记累加寄存器正在被 WGMMA 使用，防止编译器非法复用 |
| `ptx::warpgroup_arrive()` | L305 | `wgmma.fence.sync.aligned` | 进入 WGMMA 指令序列（batch 开始） |
| `ptx::warpgroup_commit_batch()` | L312 | `wgmma.commit_group.sync.aligned` | 提交本 batch 内已发射的全部 WGMMA |
| `ptx::warpgroup_wait<0>()` | L316 | `wgmma.wait_group.sync.aligned 0` | 等待 **最近 1 个** commit group 完成（`N=0` 表示 wait 0-th pending group） |

典型顺序：`fence_operand` → `arrive` → `WGMMA::wgmma` × K → `commit_batch` → `fence_operand` → `wait<0>`。

### 17.4 STSM：寄存器 → smem（`ld_st.cuh`）

| 符号 | 行号 | 底层 PTX | 作用 |
|------|------|----------|------|
| `ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(...)` | L411–414 | `stmatrix.sync.aligned.x2.m8n8.shared.b16` | epilogue：将 4 个 float 经 `__float22bfloat162_rn` 转成 2×`nv_bfloat162`，写入 swizzle 后的 `smem_d` 地址，供后续 TMA store |

`x2` + `m8n8`：每次写 2 个 32-bit 元素到 8×8 b16 矩阵片段；与 `WGMMA::kNumAccum/4` 循环、`kSwizzleDMode` 地址计算配合。

## 18. 按阶段：`ptx::` 在数据通路中的位置

```text
全 CTA
  get_lane_idx()  →  barrier arrive / multicast 选 lane
       ↓
Math 侧（每 block 任务）
  st_shared  →  smem_sfb（SFB preload，warp 1+）
  NamedBarrier（cutlass，非 ptx）
       ↓
K mainloop（每 stage × wave）
  ld_shared  →  scale_b（+ scale_b_1?）
  ld_shared  →  scale_a_0/1（do_wgmma_store，在 warpgroup_arrive 前）
  warpgroup_fence_operand × kNumAccum
  warpgroup_arrive
  WGMMA::wgmma × (BLOCK_K/K)
  warpgroup_commit_batch
  warpgroup_fence_operand × kNumAccum
  warpgroup_wait<0>
  CPU 侧 scale 融合（非 ptx）
       ↓
Epilogue（do_wgmma_store）
  SM90_U32x2_STSM_N  →  smem_d（swizzle 地址）
  cute::tma_store_fence / SM90_TMA_STORE（CuTe，非 ptx）
```

## 19. 本 kernel 不用的 `ptx::` 能力

`ld_st.cuh` 中未用：`SM90_U32x2_LDSM_N`、`SM90_U32x4_STSM_T`、`SM100_*_STSM_*`、`ld_shared` 的 `uint32`/`float2`/`float4` 重载、`st_shared` 的 `u32`/`b128`/`bulk` 变体、global `ld_*` / `st_*`、atomics / `red_*`、`ld_gez_pred`、`prefetch_l1`。

`utils.cuh` 中未用：`get_sm_idx`、`sync_aligned` / `sync_unaligned`、`exchange`、`accumulate`。

`wgmma.cuh` 已全部使用（4 个符号均出现）。

`ptx/tma.cuh`、`ptx/tcgen05.cuh`：本 kernel 未 include（TMA load 由 `tma::copy` + CuTe 承担，store 由 CuTe 直接承担）。

---

# tma（`tma::`）

## 20. `tma::` 是什么

`deep_gemm::tma` 定义于 [`deep_gemm/include/deep_gemm/common/tma_copy.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_copy.cuh)，命名空间为 `tma::`。本 kernel **仅调用一个模板函数** `tma::copy`，封装：

- 按 `kSwizzleMode` 把 tile 切成多个 TMA atom 并循环发射；
- 在 **2D / 3D（Batched）/ multicast** 之间编译期或运行期分支；
- 底层统一落到 CuTe `cute::SM90_TMA_LOAD_*`（SM90 主路径）。

**与 CuTe 的分工**：Host 侧 `cuTensorMapEncodeTiled` 填入 `cute::TmaDescriptor`；device 侧 **load** 用 `tma::copy` 选指令变体；**store** 不经 `tma::`，epilogue 直接 `cute::SM90_TMA_STORE_2D/3D`（L431–434）。

## 21. `tma::copy` 模板签名

```cpp
template <uint32_t BLOCK_INNER, uint32_t BLOCK_OUTER,
          uint32_t kSwizzleMode,
          typename dtype_t, bool kIs3DTMA = false>
void copy(void const* desc_ptr,
          cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
          dtype_t* smem_ptr,
          const uint32_t& inner_idx,   // 张量「内维」全局偏移
          const uint32_t& outer_idx,   // 张量「外维」全局偏移
          const uint32_t& num_tma_multicast = 1,
          const uint32_t& batch_idx = 0);
```

| 模板参数 | 含义 |
|----------|------|
| `BLOCK_INNER` | tile 内维长度（TMA 描述符的 inner 维） |
| `BLOCK_OUTER` | tile 外维长度 |
| `kSwizzleMode` | swizzle 字节数；`0` 表示无 swizzle（`BLOCK_INNER_ATOM = BLOCK_INNER`） |
| `dtype_t` | smem 元素类型（`__nv_fp8_e4m3` 或 `float`） |
| `kIs3DTMA` | `true` → `SM90_TMA_LOAD_3D`[_MULTICAST]（Batched 第三维） |

内部 helper `get_inner_block_atom_size`：`kSwizzleMode == 0 ? BLOCK_INNER : kSwizzleMode / sizeof(dtype_t)`；循环次数 `BLOCK_INNER / BLOCK_INNER_ATOM`。

## 22. `.cuh` 内三次 `tma::copy` 调用（均在 TMA warpgroup，L189–199）

调用上下文：TMA 专用 warp（`warp_idx == kNumMathThreads/32 + 2` + `elect_one_sync`），每个 `(m,n)` block、每个 K stage 在 `empty_barrier.wait` 之后、`arrive_and_expect_tx` 之前。

| # | 行号 | 实例化 | 加载对象 | `inner_idx` | `outer_idx` | multicast | batch |
|---|------|--------|----------|-------------|-------------|-----------|-------|
| 1 | L189–191 | `copy<BLOCK_K, BLOCK_M, kSwizzleAMode, __nv_fp8_e4m3, kIsBatchedMM>` | **A**（fp8） | `k_block_idx * BLOCK_K` | `scheduler.get_global_idx<kWithGroupOffsetA>(shape_m, BLOCK_M, m_block_idx)` | `num_tma_multicast_a` | `batch_idx` |
| 2 | L192–194 | `copy<BLOCK_M, BLOCK_K, 0>`（`dtype_t=float`，`kIs3DTMA=false` 由实参推导） | **SFA**（float） | `m_block_idx * BLOCK_M` | `scheduler.get_global_idx<..., SF_K>(shape_k_scales, 1, k_block_idx)` | `num_tma_multicast_a` | 默认 0 |
| 3 | L197–199 | `copy<BLOCK_K, BLOCK_N, kSwizzleBMode, __nv_fp8_e4m3, kIsBatchedMM>` | **B**（fp8） | `k_block_idx * BLOCK_K` | `scheduler.get_global_idx<true>(shape_n, BLOCK_N, n_block_idx, m_block_idx)` | `num_tma_multicast_b` | `batch_idx` |

说明：

- **A / B**：内维为 K（`BLOCK_K=128`），外维为 M / N；swizzle 由 JIT 模板 `kSwizzleAMode` / `kSwizzleBMode` 传入。
- **SFA**：无 swizzle（`kSwizzleMode=0`），内维 M、外维 K-scale；与 A 共用 `num_tma_multicast_a`。
- **`kIsBatchedMM`**：`kGemmType == GemmType::Batched` 时为 `true`，走 3D TMA + `batch_idx = scheduler.current_group_idx`。
- **`num_tma_multicast_{a,b}`**：由 scheduler 与 `kIsTMAMulticastOnA` 决定；`>1` 时内部仅 `block_rank_in_cluster()==0` 的 CTA 发 `SM90_TMA_LOAD_MULTICAST_2D`。
- 三次 `copy` 共用同一 `full_barriers[stage_idx]`，随后 L200 `arrive_and_expect_tx` 登记本 stage 总字节数。

## 23. `tma::copy` 内部落到哪些 CuTe 符号（SM90 主路径）

| 条件 | CuTe 指令 |
|------|-----------|
| `kIs3DTMA=false`，`num_tma_multicast==1` | `cute::SM90_TMA_LOAD_2D::copy` |
| `kIs3DTMA=false`，`num_tma_multicast>1` | `cute::SM90_TMA_LOAD_MULTICAST_2D::copy`（leader CTA） |
| `kIs3DTMA=true`，`num_tma_multicast==1` | `cute::SM90_TMA_LOAD_3D::copy` |
| `kIs3DTMA=true`，`num_tma_multicast>1` | `cute::SM90_TMA_LOAD_MULTICAST_3D::copy` |

Cache hint：`cute::TMA::CacheHintSm90/Sm100::EVICT_NORMAL`。barrier 指针转为 `uint64_t*` 传入 TMA 指令（与 `ClusterTransactionBarrier` 的 tx-count 联动）。

## 24. 按阶段：`tma::` 在 load 通路中的位置

```text
TMA warpgroup（elected 单线程）
  empty_barrier.wait(phase^1)     ← 等 Math 释放 stage
       ↓
  tma::copy → smem_a[stage]       ←  global A → smem（+ multicast / 3D?）
  tma::copy → smem_sfa[stage]     ←  global SFA → smem
  tma::copy → smem_b[stage]       ←  global B → smem
       ↓
  full_barrier.arrive_and_expect_tx(bytes)
       ↓
Math warpgroup
  full_barrier.wait(phase)        ← 等 TMA 完成
  WGMMA / scale / STSM / TMA store（store 不经 tma::）
```

## 25. 本 kernel 不用的 `tma::` 能力

- `tma::copy` 的 **store** 变体：不存在；D 矩阵写出走 `cute::SM90_TMA_STORE_*`。
- **SFB**：不经 TMA，由 Math 侧 `ptx::st_shared` 从 global 写入 `smem_sfb`（L236–244）。
- `tma_copy.cuh` 内 SM100 分支（`SM100_TMA_2SM_LOAD_*`）：仅 `__CUDA_ARCH__ >= 1000`；本文件 SM90 主路径走 `#elif __CUDA_ARCH__ >= 900`。
- `deep_gemm/include/deep_gemm/ptx/tma.cuh`：未 include。

---

# CUDA 原生接口

## 26. 范围说明

本节收录 **`.cuh` 正文直接写出** 的 CUDA 语言/运行时接口（含编译器内置变量与 device intrinsic），不含 CUTLASS `CUTLASS_GLOBAL` 宏展开后的 `__global__`（见 §4）、也不含经 `ptx::` / `cute::` 间接封装的 PTX。

本 kernel **没有** 使用 `cooperative_groups`、`cuda::pipeline`、`__threadfence_*`、CUDA `atomic*`、动态并行 `cudaLaunchDevice` 等。

## 27. Kernel 声明与编译期条件

| 符号 | 行号 | 作用 |
|------|------|------|
| `CUTLASS_GLOBAL`（→ `__global__`） | L47 | kernel 入口 `sm90_fp8_gemm_1d2d_impl` |
| `__launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)` | L47 | 告知编译器每 block 最大线程数、每 SM 最少驻留 1 block（寄存器/smem 预算） |
| `__grid_constant__ cute::TmaDescriptor` | L50–53 | TMA tensor map 形参；详见 **§27.1** |
| `#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))` | L54 | 仅 sm_90+ device 编译主路径；`#else` L441–443 为 IDE/非 Hopper 占位 |
| `blockIdx.x` / `threadIdx.x` | L442–443 | 仅 `#else` 分支断言失败用 |

### 27.1 `__grid_constant__` 是什么？在本 kernel 里干什么？

> **参考**：[CUDA Programming Guide §4.11.2 TMA](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md)；Host 侧如何构造 tensor map 见 [04-sm90-fp8-2.1-api-to-jit-wrapper.md](./04-sm90-fp8-2.1-api-to-jit-wrapper.md)、[09a-cuTensorMapEncodeTiled.md](../scaffolding/09a-cuTensorMapEncodeTiled.md)。

#### 概述

`__grid_constant__` 写在 **kernel 形参** 前面，意思是：**这次 launch 里，所有 CTA 共用同一份只读参数，不要给每个线程各复制一份。**

它解决的是 **「大块配置怎么高效传给 GPU」**，和 persistent scheduler **无关**（scheduler 管算哪块 tile；这个修饰符管 **tensor map 怎么传进 kernel**）。

#### 先建立直觉：kernel 参数是怎么到 GPU 的？

调用 `kernel<<<grid, block>>>(arg1, arg2, …)` 时，CPU 把实参交给 GPU。常见两类形参：

| 形参类型 | 例子 | 通常怎么处理 |
|----------|------|--------------|
| **小参数** | `float* sfb`、`uint32_t shape_m` | 体积小，每个线程拿一份到寄存器里用，开销可接受 |
| **大块只读配置** | TMA **tensor map**（128 字节的 `cute::TmaDescriptor`） | 若按「每线程一份」复制，浪费带宽和寄存器；且 launch 内大家读的内容 **完全相同** |

`__grid_constant__` 就是告诉编译器：**这类参数放「grid 共享公告栏」**——整块 grid 只保留 **一份** 只读副本，所有 CTA 来读同一份；必须写 `const`，kernel 里不能改。

可以把它想成：

```text
普通形参     ≈  给每个线程发一张便条（小纸条无所谓）
__grid_constant__  ≈  在 kernel 门口贴一份公告，所有 block 来看同一张（适合 128B 的 tensor map）
```

#### 为什么 TMA 的 tensor map 要用它？

TMA 搬多维 tile 时，硬件需要一张 **说明书**（tensor map）：矩阵在 global memory 里怎么排、一次搬多大块、swizzle 模式等。这张说明书在 **Host** 用 `cuTensorMapEncodeTiled` 填好（DeepGEMM 里是 `make_tma_*_desc`），**launch 时** 随 kernel 一起交给 GPU；device 上 **只读、不重建**。

CUDA 官方推荐把这张说明书作为 **`const __grid_constant__` 形参** 传入（Guide §4.11.2）。其它做法（拷到 `__constant__`、放 global memory 再 fence）也能用，但 DeepGEMM / CUTLASS 走 **形参** 这条主路径，最简单也最快。

加了这个修饰符之后，常见好处有三点（不必记底层名字，记效果即可）：

1. **不重复复制**：128B × 线程数 的浪费可以避免；
2. **全 grid 共享**：本次 launch 的 `num_sms` 个 CTA 读 **同一份** A/B/D/SFA 描述符（内容对整次 GEMM 固定）；
3. **方便预取**：kernel 开头 `cute::prefetch_tma_descriptor`（L91–97）把说明书拉到 **离 TMA 引擎更近的 cache（L1）**，后面发 TMA 指令更快。

#### 在本 `.cuh` 中的用法

**形参（L50–53）**——四张 tensor map 走 `__grid_constant__`；SFB 形状随 block 变、不走 TMA，仍是普通指针 `float* sfb`：

```50:53:deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh
                        const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_d,
                        const __grid_constant__ cute::TmaDescriptor tensor_map_sfa) {
```

**从 Host 到 TMA 指令的数据流**：

```text
Host:  make_tma_a/b/d/sfa_desc(...)     →  填好 128B 说明书
Launch: kernel<<<num_sms, threads>>>(..., tensor_map_a, ...)   →  说明书随 launch 交给 GPU（grid 共享一份）
Device 入口:
  单线程 prefetch_tma_descriptor × 4    →  预取到 L1（L91–97）
  主循环: tma::copy / TMA store 带上 &tensor_map_*   →  TMA 硬件按说明书 + 坐标搬 tile
```

**为何不传 A/B/D 裸指针？** 说明书里已经编码了 stride、box、swizzle 等；kernel 只需配合 scheduler 算出的 `(m_block, n_block, k_block)` 告诉 TMA「搬哪一块」。裸指针只够描述「从哪开始」，不够描述「怎么按 tile 规则搬」。

#### 小结

| 问题 | 答案 |
|------|------|
| 它是什么？ | kernel 形参上的修饰符：**整次 launch 共享一份只读大参数** |
| 本 kernel 传什么？ | 4 个 `cute::TmaDescriptor`（A/B/D/SFA 的 TMA 说明书） |
| 和 TMA 的关系？ | 官方推荐的 tensor map 传法；device 预取后用于 `tma::copy` / TMA store |
| 和 persistent 的关系？ | **无关**；persistent 管 CTA 循环算多块，这个管 **说明书怎么带进来** |

> **附录：文档里偶尔出现的旧术语**（知道即可，不必先学）  
> `.param` ≈ kernel 启动参数区；`.local` ≈ 线程私有临时存储；「grid-constant 参数空间」≈ 上面说的「grid 共享公告栏」。读 PTX / 编译器文档时会见到，日常读 kernel 代码可以只记 **grid 共享、只读、适合 tensor map**。

## 28. 内置线程索引变量

| 符号 | 行号 | 作用 |
|------|------|------|
| `threadIdx.x` | L88（经 `__shfl_sync`）、L236–244、L368、L425–426 | 线程在 block 内线性 id：算 `warp_idx`、SFB 并行写、TMA store 分工 |
| `threadIdx.x / 32` | L88 | 经 shuffle 广播为统一 `warp_idx` |
| `threadIdx.x / 128` | L215 | math warpgroup 编号 `math_wg_idx` |
| `threadIdx.x >= 32` | L236 | 除 warp0 外线程负责 preload SFB |
| `threadIdx.x < BLOCK_N / TMA_D_BLOCK_N` | L368、L425 | epilogue 中负责 `tma_store_wait` / 发 TMA store 的前若干线程 |

未使用 `threadIdx.y/z`、`blockIdx.y/z`、`blockDim`、`gridDim`。

## 29. CTA / Grid 级同步

| 符号 | 行号 | 作用 |
|------|------|------|
| `__syncthreads()` | L139 | `kNumTMAMulticast == 1` 时，barrier `init` + `fence_barrier_init` 后 **全 block** 对齐，确保 smem mbarrier 对普通访存可见 |
| `cute::cluster_sync()` | L139（另一分支） | `kNumTMAMulticast > 1` 时 **cluster 内多 CTA** 同步，替代 `__syncthreads` |
| `cudaGridDependencySynchronize()` | L146 | **Programmatic Dependent Launch**：阻塞至 grid 依赖链上前序 kernel 完成，再进入 persistent scheduler 主循环 |

与 `__syncthreads` 的分工：NamedBarrier / mbarrier 流水用 CUTLASS；此处 `__syncthreads` 仅用于 **启动阶段一次性** CTA 对齐，不参与 K 维 pipeline。

## 30. Warp 级同步与广播

| 符号 | 行号 | 作用 |
|------|------|------|
| `__shfl_sync(0xffffffff, threadIdx.x / 32, 0)` | L88 | 从 lane 0 广播 `warp_idx`，全 warp 统一 warp 编号 |
| `__shfl_sync(0xffffffff, threadIdx.x / 128, 0)` | L215 | 广播 `math_wg_idx`（注释：鼓励 NVCC 统一寄存器） |
| `__shfl_sync(0xffffffff, a_desc.reg32_[0], 0)` | L220 | 广播 WGMMA A 的 smem 描述符低 32 位 |
| `__shfl_sync(0xffffffff, b_desc.reg32_[0], 0)` | L221 | 广播 WGMMA B 的 smem 描述符低 32 位 |
| `__syncwarp()` | L98 | TMA 描述符预取 warp 内对齐（`elect_one_sync` 之后） |
| `__syncwarp()` | L438 | epilogue 每个 block 任务末尾，TMA store 线程与 warp 内其余线程对齐 |

掩码均为 `0xffffffff`（全 warp 活跃）。lane 级 id 用 `ptx::get_lane_idx()`（`%laneid`），不算 CUDA 标准头里的 `threadIdx.x % 32`。

## 31. Shared memory 声明

| 符号 | 行号 | 作用 |
|------|------|------|
| `extern __shared__ __align__(1024) uint8_t smem_buffer[]` | L101 | 动态 smem 基址；**1024B 对齐**以满足 128B swizzle / WGMMA 要求 |

后续 `reinterpret_cast` 划出 `smem_d` / `smem_a` / `smem_b` / `smem_sfa` / `smem_sfb` / mbarrier 区（L105–121），属 C++ 指针运算，非额外 CUDA API。

## 32. CUDA 数据类型与 device intrinsic

| 符号 | 行号 | 作用 |
|------|------|------|
| `__nv_fp8_e4m3` | L74–75、83、107–110、189、197 | FP8 E4M3 元素类型；A/B smem 与 `tma::copy` 元素类型 |
| `__nv_bfloat16` | L73、L105 | D 矩阵 smem 元素类型 |
| `nv_bfloat16` | L355 | `sizeof` 算 TMA D tile 字节（`<cuda_bf16.h>` typedef） |
| `nv_bfloat162` | L411 | STSM 打包类型（2×bf16） |
| `__float22bfloat162_rn` | L412–413 | float2 → bf16x2 舍入转换（RN），喂 STSM |

## 33. 按阶段：CUDA 接口在启动与主循环中的位置

```text
Kernel 入口
  __launch_bounds__ / __grid_constant__ 形参
  __shfl_sync → warp_idx
  [TMA 预取 warp] elect_one_sync → prefetch → __syncwarp
  extern __shared__ __align__(1024) smem_buffer
  [init warp] barrier init → fence_barrier_init
  __syncthreads 或 cluster_sync        ← CTA/cluster 一次性对齐
  cudaGridDependencySynchronize()      ← 等前序 kernel
       ↓
主循环（每 block 任务）
  __shfl_sync → math_wg_idx, a/b_desc_lo
  threadIdx 分工 → SFB / TMA store
  [epilogue] threadIdx < N_tma → TMA store → __syncwarp
```

## 34. 本 kernel 不用的 CUDA 接口（常见）

- `__syncthreads_count` / `__syncwarp` 带掩码参数变体
- `__threadfence_block` / `_cta` / `_gpu` / `_system`
- `__ballot_sync` / `__reduce_*_sync` / `__all_sync` / `__any_sync`
- `atomicAdd` 等 CUDA device atomic
- `cuda::device::barrier`（C++20 libcu++ pipeline）
- `cooperative_groups::` 全族
- `cudaTriggerProgrammaticLaunchCompletion`（仅 synchronize 消费端，本 kernel 为 secondary）
- `__shared__` 静态定长数组（本 kernel 用 `extern` 动态 smem）

---

# DeepGEMM common（`math::` / `utils::` / `sched::`）

## 35. 三个命名空间概览

均定义于 `namespace deep_gemm` 下，kernel 内可直接写 `math::` / `utils::` / `sched::`。

| 命名空间 | 头文件 | 在本 kernel 中的角色 |
|----------|--------|----------------------|
| `math::` | [`common/math.cuh`](../../../deep_gemm/include/deep_gemm/common/math.cuh) | 向上取整、对齐、GCD；编译期 static_assert 与运行时 shape 计算 |
| `utils::` | [`common/utils.cuh`](../../../deep_gemm/include/deep_gemm/common/utils.cuh) | `PatternVisitor`：用 `operator[](i)` 访问多 stage smem / barrier |
| `sched::` | [`scheduler/gemm.cuh`](../../../deep_gemm/include/deep_gemm/scheduler/gemm.cuh) | `Scheduler`：persistent 调度、swizzle、TMA 全局坐标、multicast 合法性 |

---

## 36. `math::` 符号总表

### 36.1 编译期（`constexpr`）

| 符号 | 行号 | 作用 |
|------|------|------|
| `math::constexpr_ceil_div(BLOCK_N, BLOCK_K)` | L58 | static_assert：每 block 内 B scale 行数不过多 |
| `math::constexpr_gcd(BLOCK_N, BLOCK_K)` | L59 | 与上式配合约束 scale 布局 |
| `math::constexpr_align(..., 1024u)` | L73 | `SMEM_D_SIZE` 向上对齐 1024B（swizzle-128B） |
| `math::constexpr_align(..., 128u)` | L77 | 每 stage `smem_sfa` 对齐 128B |
| `math::constexpr_gcd(BLOCK_K, BLOCK_N)` | L271–272 | 决定 `dispatch_num_former_iters` 是否优化及步长 `kGap` |

### 36.2 运行时

| 符号 | 行号 | 作用 |
|------|------|------|
| `math::ceil_div(shape_k, BLOCK_K)` | L78、L87 | `shape_k_scales`、`num_total_k_blocks` |
| `math::ceil_div(shape_n, BLOCK_K)` | L79 | `shape_n_sfb`（SFB 张量 N 维 scale 个数） |
| `math::align<uint32_t>(..., sizeof(Barrier))` | L80 | `smem_sfb` 区长度对齐到 mbarrier 大小 |

### 36.3 本 kernel 不用的 `math::` 能力

`advance_ptr`、`constexpr_min`、`swap`、`fma2`、`fast_rcp`、`fast_pow2`、`get_e4m3_sf_and_sf_inv`、`warp_reduce_*`、`warp_inclusive_sum` 等（其他 kernel / Host 路径使用）。

---

## 37. `utils::` 符号总表

本 kernel **仅使用** `utils::PatternVisitor`：把「基址 + 第 `i` 个 stage 偏移」封装为可下标对象，避免手写重复指针算术。

| 实例 | 行号 | `operator[](i)` 返回 |
|------|------|------------------------|
| `smem_a` | L106–108 | `__nv_fp8_e4m3*`：第 `i` stage 的 A tile |
| `smem_b` | L109–111 | `__nv_fp8_e4m3*`：第 `i` stage 的 B tile |
| `smem_sfa` | L113–115 | `float*`：第 `i` stage 的 SFA |
| `full_barriers` | L120 | `Barrier*`：`full` mbarrier 第 `i` 个 |
| `empty_barriers` | L121 | `Barrier*`：`empty` mbarrier 第 `i` 个（偏移 `kNumStages`） |

典型用法：`smem_a[stage_idx]`、`full_barriers[stage_idx]->wait(phase)`。

未使用：`utils::Vectorized`、`get_num_aligned_tmem_cols`（SM100 TMEM 相关）。

---

## 38. `sched::` 符号总表

### 38.1 类型与构造

| 符号 | 行号 | 作用 |
|------|------|------|
| `sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs>` | L150 | persistent 调度器；构造时传入 `shape_m/n/k`、`grouped_layout` |
| `sched::IndexType::SF_K` | L193、L237 | `get_global_idx` 模板参数：按 **scale-K** 维做 group/batch 偏移（SFA、SFB 全局指针） |

### 38.2 成员方法（kernel 直接调用）

| 方法 | 行号 | 调用方 | 作用 |
|------|------|--------|------|
| `get_next_block(m_block_idx, n_block_idx)` | L170、L224 | TMA / Math 两侧 `while` | 为当前 CTA 取下一个 `(m,n)` block；无任务返回 `false` |
| `is_tma_multicast_valid(m_block_idx)` | L173 | TMA 侧 | 本 block 是否可安全 TMA multicast |
| `get_global_idx<kWithGroupOffset>(shape_dim, block_size, block_idx, m_block_idx?)` | L190、L198、L429 | TMA / epilogue | A/B/D 的 global 行/列（或 batch 维）起始索引 |
| `get_global_idx<..., sched::IndexType::SF_K>(...)` | L193、L237 | TMA / Math | SFA/SFB 在 scale 张量上的 group 偏移 |
| `is_computation_valid(m_block_idx, m_offset)` | L269 | Math 侧 | grouped GEMM 下该 M 偏移是否有效（跳过 padding 行） |
| `is_peer_cta_alive`（成员字段） | L263 | Math 侧 | multicast 时 `empty_barrier.arrive` 选 `lane_idx` 还是 `block_rank_in_cluster()` |

### 38.3 成员字段（kernel 直接读）

| 字段 | 行号 | 作用 |
|------|------|------|
| `scheduler.current_group_idx` | L184、L432 | Batched：`batch_idx`；Batched TMA store 第三维索引 |

### 38.4 Scheduler 内部逻辑（kernel 未直接调用但影响行为）

- `get_swizzled_block_idx`：L2 友好的 M/N block 重排（在 `get_next_block` 内）
- `get_num_1d_blocks_per_group`：编译期选 8 或 16 的 swizzle 组大小
- 按 `kGemmType` 分支：Normal / Batched / MGrouped* / KGrouped*（1D2D 主路径多为 Normal 或 Batched）

### 38.5 本 kernel 不用的 `sched::` 能力

`get_aligned_effective_m_in_block`（psum layout）、`IndexType::MN` / `IndexType::K` 字面量（未写模板实参，走默认 `MN`）、K-grouped 专用字段更新逻辑（仅 `kGemmType == KGroupedContiguous` 时激活）。

---

## 39. 按阶段：三者协作位置

```text
编译期 / 启动
  math::constexpr_*  →  smem 大小、static_assert、dispatch 优化参数
  utils::PatternVisitor  →  smem_a/b/sfa、full/empty_barriers 下标访问
  sched::Scheduler 构造
       ↓
TMA 侧主循环
  get_next_block
  is_tma_multicast_valid → num_tma_multicast_{a,b}
  get_global_idx → tma::copy 的 inner/outer 全局坐标
  current_group_idx → Batched batch_idx
       ↓
Math 侧主循环
  get_next_block（与 TMA 侧同一 scheduler 状态机）
  get_global_idx<SF_K> → SFB global 基址
  is_computation_valid → 是否跑 WGMMA
  is_peer_cta_alive → empty_barrier multicast
  math::ceil_div 结果 → shape_k_scales / num_total_k_blocks（K 循环界）
  get_global_idx → epilogue TMA store 的 m_idx
```

---

# 合篇：分工与自检

## 40. 全栈分工速查

```text
cutlass::arch::ClusterTransactionBarrier  ←  TMA↔Math mbarrier 流水
cute::TmaDescriptor + prefetch              ←  tensor map 传入与预取
tma::copy → cute::SM90_TMA_LOAD_*         ←  TMA load
cute::SM90_TMA_STORE_*                    ←  TMA store
WGMMA::wgmma + ptx::warpgroup_*           ←  矩阵乘 + batch 同步
ptx::ld_shared/st_shared + STSM           ←  scale + epilogue smem
sched::Scheduler + IndexType::SF_K      ←  persistent 调度 + 全局坐标
math::ceil_div/align/constexpr_*        ←  shape 与 smem 布局算术
utils::PatternVisitor                   ←  多 stage smem/barrier 下标
__syncthreads / cluster_sync              ←  启动阶段 CTA/cluster 对齐
cudaGridDependencySynchronize             ←  grid 依赖链等待
__shfl_sync / __syncwarp                  ←  warp 广播与对齐
extern __shared__ __align__(1024)         ←  动态 smem
__launch_bounds__ / __grid_constant__     ←   Occupancy 与 tensor map 传参
```

**口诀**：**流水 barrier 找 CUTLASS；TMA 找 `tma::`/CuTe；算子找 WGMMA+ptx；block 坐标与遍历找 `sched::`；smem 尺寸找 `math::`、stage 下标找 `utils::`；CTA/warp 同步找 CUDA 内置。**

## 41. 自检

**CUTLASS**

- [ ] 能列出 5 类 `cutlass::arch` API 及各自行号
- [ ] 能区分 `ClusterTransactionBarrier` 与 `NamedBarrier`

**CuTe**

- [ ] 能列出 `.cuh` 内直接写的 `cute::` 符号（约 15 处）
- [ ] 能说明 `TmaDescriptor` 从 Host 传入、device 只预取不构造
- [ ] 能区分 **TMA load**（`tma::copy` → `SM90_TMA_LOAD_2D`）与 **TMA store**（epilogue 直接调 `SM90_TMA_STORE_2D`）
- [ ] 知道 `cute::GmmaDescriptor` 由 `mma::sm90::make_smem_desc` 构造，不在 `.cuh` 正文直接写类型名

**WGMMA**

- [ ] 能写出 L62 别名：`FP8MMASelector<BLOCK_N>::type`
- [ ] 能背出 `M=64`、`K=32`、`kNumAccum=BLOCK_N/2` 及各自用途
- [ ] 能说明 `WGMMA::wgmma(..., k)` 中 `k` 是 `scale_d`（首条指令清零累加）
- [ ] 能区分 `WGMMA::`（tile + 指令）与 `ptx::warpgroup_*`（batch 同步）的分工

**ptx**

- [ ] 能列出 8 类 `ptx::` 符号（1×lane、2×smem、4×warpgroup、1×STSM）及各自行号
- [ ] 能说明 `ld_shared(scale_a)` 必须在 `warpgroup_arrive` 之前的原因
- [ ] 能背出 warpgroup 五步顺序及对应 PTX 助记符
- [ ] 能区分 `ptx::` STSM（写 smem_d）与 `cute::SM90_TMA_STORE_*`（写 global）的两段 epilogue

**tma**

- [ ] 能说出 `.cuh` 仅 3 处 `tma::copy`，分别 load A / SFA / B
- [ ] 能解释 `BLOCK_INNER` / `BLOCK_OUTER` 在 A 与 SFA 上的不同（A：K×M；SFA：M×K-scale）
- [ ] 能区分 **load**（`tma::copy`）与 **store**（直接 `cute::SM90_TMA_STORE_*`）及 SFB 不经 TMA 的原因
- [ ] 能说明 `arrive_and_expect_tx` 在三次 `copy` 之后、与 `full_barrier.wait` 的配对关系

**CUDA**

- [ ] 能区分 `__syncthreads`（L139 一次性）与 K 循环里的 mbarrier/NamedBarrier
- [ ] 能说明 `cudaGridDependencySynchronize` 在 scheduler 前的用途
- [ ] 能列出 4 处 `__shfl_sync` 各广播什么
- [ ] 能解释 `extern __shared__ __align__(1024)` 与 swizzle-128B 的关系
- [ ] 能说明 `__grid_constant__` 传 TMA tensor map 的原因，以及为何 SFB 不用它（§27.1）

**math / utils / sched**

- [ ] 能区分 `math::constexpr_*`（编译期）与 `math::ceil_div` / `align`（运行时）
- [ ] 能说出 5 个 `utils::PatternVisitor` 各自管理的 smem/barrier 区
- [ ] 能列出 `scheduler` 的 6 类直接调用（`get_next_block`、`is_tma_multicast_valid`、`get_global_idx`×2、`is_computation_valid`、`is_peer_cta_alive`）
- [ ] 能说明 `sched::IndexType::SF_K` 用于 SFA/SFB 而非 MN/K 矩阵坐标

## 42. 系列索引

| 篇 | 文档 |
|----|------|
| 03 | [03-cute-umma.md](./03-cute-umma.md)（CuTe / UMMA 背景） |
| 05 | [05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md) |
| 05a | [05a-sm90-fp8-gemm-principles.md](./05a-sm90-fp8-gemm-principles.md) |
| **05c**（本篇） | CUTLASS + CuTe + WGMMA + ptx + tma + CUDA + math/utils/sched |
