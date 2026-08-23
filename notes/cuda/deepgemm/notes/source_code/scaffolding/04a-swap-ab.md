# 附录：`swap_ab`（SwapAB）优化

> **关联导读**：[04-heuristics-config.md](./04-heuristics-config.md)（`Layout::swap_ab` 字段定义与 heuristics 数据流）  
> **源码入口**：[`csrc/jit_kernels/heuristics/config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp) → [`sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp) → [`sm100_fp8_fp4_gemm_1d1d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh)

---

## 1. 它解决什么问题？

用户要算的标准 GEMM：

```text
C[M, N] = A[M, K] × B[K, N]
```

正常 kernel 沿 **M 维** 切 tile（`block_m`）。推理 **decode** 阶段 M 往往很小（batch 8～32），但 `block_m` 最小通常是 32/64——一个 CTA 里大量线程在算「空行」，SM 利用率极低。

与此同时，Tensor Core 指令对维度的约束是 **不对称的**：

| 架构 | 指令 | 固定维 | 可变维 |
|------|------|--------|--------|
| Hopper (SM90) | WGMMA | M=64, K=32 | **N：8～256**（步长 8） |
| Blackwell (SM100) | UMMA | M=128（×multicast） | **N：8～256**（可动态调） |

**SwapAB 的思路**：不在 Host 侧改矩阵数据，而是在 kernel 内 **交换 A/B 在 MMA 指令中的操作数角色**，把「难切的小 M」映射到 MMA 的 **可变 N 维**，把「大 N」映射到 **block_m 枚举维**。

```text
正常：  沿 M 切 tile → 小 M 时 CTA 浪费
swap：  小 M → UMMA 可变 N；大 N → block_m 方向切 tile
```

典型受益场景（与 KernelWiki / vLLM PR 记录一致）：

- decode 线性层：M ≤ 64，N 很大（hidden × vocab 等）
- MoE m-grouped GEMM（DeepGEMM SM100 **强制** `swap_ab=true`）
- RS 模式（A 在寄存器、B 在 smem）需要权重/激活角色对调时

---

## 2. 数学与正确性：为什么需要专门 epilogue？

SwapAB **不是** Host 侧把 tensor 转置后再调 GEMM。而是在 kernel 里执行：

```text
正常：  MMA(A_smem, B_smem)  →  累加器布局对应 C[M,N]
swap：  MMA(B_smem, A_smem)  →  分块结果与 C[M,N] 差一个转置关系
```

因此：

1. **MMA 操作数对调**（`fma(b_desc, a_desc, …)` 而非 `fma(a_desc, b_desc, …)`）
2. **Epilogue 走独立路径**：`sm100_store_cd_swap_ab.cuh`，不能用普通 `sm100_store_cd.cuh`
3. **Scheduler 里 M/N 索引语义对调**（tile 调度仍覆盖同一问题空间，但块编号沿另一维展开）

[blog/13.md](../../blog/13.md) 在 W4A8 改造里也提到：swapAB 后分块结果存在转置关系，写回需 `stmatrix.trans`。

---

## 3. 在 `config.hpp` 里的位置

`swap_ab` 是 [`Layout`](../../../csrc/jit_kernels/heuristics/config.hpp) 的第一个字段，属于 **heuristics 输出**，会一路传到 JIT：

```text
get_best_config<SM100ArchSpec>(desc)
    → Layout { swap_ab, block_m, block_n, block_k, cluster_m, cluster_n }
    → generate_impl(..., layout.swap_ab, ...)   // 写成 template 常量 kSwapAB
    → sm100_fp8_fp4_gemm_1d1d_impl<..., kSwapAB, ...>
```

详见 [04-heuristics-config.md §4.1](./04-heuristics-config.md#41-layout)。

| 字段 | 类型 | 含义 |
|------|------|------|
| `swap_ab` | `int`（0/1） | 本次 launch 是否在 kernel 内交换 A/B 的 MMA 角色 |

---

## 4. SM100 heuristics：何时 `swap_ab=1`？

源码：[`csrc/jit_kernels/heuristics/sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp)

### 4.1 强制开启（m-grouped）

```cpp
if (desc.gemm_type == GemmType::MGroupedContiguous or
    desc.gemm_type == GemmType::MGroupedContiguousWithPsumLayout or
    desc.gemm_type == GemmType::MGroupedMasked) {
    const bool swap_ab = true;
    const auto block_n = 128;   // 必须 = LAYOUT_AD_M
    const auto block_m = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
    // 只返回一个候选，不再枚举 swap_ab=0
}
```

### 4.2 普通 GEMM：枚举 0/1，由 `num_cycles` 决胜负

```cpp
for (int swap_ab = 0; swap_ab < 2; ++swap_ab) {
    // swap_ab=1：枚举 block_m（步长 lcm(16, block_m_multiple_of)，最大 256），block_n 固定 128
    // swap_ab=0：block_m 取 32/64/128，枚举 block_n
    // ...
}
```

`get_best_config`（[`common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp)）对全部候选算 `LayoutInfo::num_cycles`，取最小者——**小 M 时 swap 候选往往胜出**。

### 4.3 `swap_ab=1` 时的硬约束摘要

| 约束 | 原因 |
|------|------|
| `block_n == 128`（`LAYOUT_AD_M`） | UMMA layout A/D 的 M 维固定 128 |
| `cluster_m` 只能为 1 | swap 后 layout A/D 只在 cluster N 方向 multicast |
| `swap_ab=0` 时 `cluster_n` 只能为 1 | 非 swap 只支持 layout A/D 在 cluster M |
| `2 * umma_n + tmem_sf_cols ≤ 512` | TMEM 容量；`umma_n = swap_ab ? block_m : block_n` |
| K-major 时 swizzle 必须 128B | 否则候选直接丢弃 |

---

## 5. Kernel 内发生了什么？

源码：[`sm100_fp8_fp4_gemm_1d1d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh)

### 5.1 编译期：维度假名翻转

```cpp
constexpr uint32_t UMMA_N = kSwapAB ? BLOCK_M : BLOCK_N;

constexpr uint32_t STORE_BLOCK_M = kSwapAB ? 16      : min(BLOCK_M, LAYOUT_AD_M);
constexpr uint32_t STORE_BLOCK_N = kSwapAB ? BLOCK_N : kSwizzleCDMode / sizeof(cd_dtype_t);
```

- swap 时：**可变维 = BLOCK_M**，store 按 `16 × BLOCK_N` 小块写回
- 非 swap：可变维 = BLOCK_N，store 按 `BLOCK_M × swizzle_atom` 写回

### 5.2 MMA：操作数 + scale 索引对调

```cpp
// 指令描述符：B 的类型作「左操作数」
auto instr_desc = kSwapAB ?
    UMMA::make_instr_desc_block_scaled<b_dtype_t, a_dtype_t, ...>() :
    UMMA::make_instr_desc_block_scaled<a_dtype_t, b_dtype_t, ...>();

// 发射时
mma_t::fma(b_desc, a_desc, ..., sfb_id, sfa_id);  // swap
mma_t::fma(a_desc, b_desc, ..., sfa_id, sfb_id);  // 正常
```

### 5.3 动态 `umma_n`（小 M 关键优化）

```cpp
if constexpr (kSwapAB) {
    uint32_t umma_n = scheduler.get_aligned_effective_m_in_block(m_block_idx);
    mma::sm100::update_instr_desc_with_umma_n(instr_desc, umma_n);
}
```

有效行数不足一个 `block_m` 时，只算实际行，避免对 padding 做无用 MMA。

### 5.4 Epilogue 分叉

```cpp
if constexpr (kSwapAB) {
    epilogue::sm100_store_cd_swap_ab<...>(...);
} else {
    epilogue::sm100_store_cd<...>(...);
}
```

[`sm100_store_cd_swap_ab.cuh`](../../../deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh) 要求 `STORE_BLOCK_N == 128`，与 TMEM 128 行对齐。

---

## 6. SM90 现状：字段存在，heuristics 未启用

[`sm90.hpp`](../../../csrc/jit_kernels/heuristics/sm90.hpp) 里：

```cpp
DG_HOST_ASSERT(layout.swap_ab == 0);  // get_storage_config
// TODO: support swap AB
```

DeepGEMM **SM90 路径目前恒为 `swap_ab=0`**。FlashInfer / vLLM / TRT-LLM 在 SM90 上的 swapAB 是 **独立 kernel 实现**（如 `fp8_gemm_kernel_swapAB`），不走本仓库 `Layout::swap_ab` heuristics。

---

## 7. 与 CUTLASS SwapAB 的对比

CUTLASS（[`sm90_gmma_builder.inl`](../../../third-party/cutlass/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl)）：

```cpp
constexpr bool SwapAB = !IsInputSizeTwoBytes && IsLayoutAkBmn;
// A 为 K-major 且 B 为 MN-major 时自动 swap
```

| | CUTLASS | DeepGEMM |
|---|---------|----------|
| 触发方式 | 编译期类型推导，自动 | heuristics 枚举 0/1，`num_cycles` 选型 |
| 架构 | SM90 RS/TMA 路径常见 | **SM100 完整支持**；SM90 未接 |
| 后续影响 | 换 SmemLayoutAtom / GmemCopy | 换 `kSwapAB` template + 独立 epilogue + scheduler 分支 |

两者动机相通（**让内存布局与 MMA 操作数角色匹配、把小维放到可变 N**），但 DeepGEMM 的 `swap_ab` 是显式 heuristics 开关，不是 CuTe 自动换维。

---

## 8. 数据流（与 04 导读衔接）

```mermaid
flowchart TB
  DESC["GemmDesc (m,n,k, major, gemm_type)"]
  SM100["SM100ArchSpec::get_layout_candidates"]
  SWAP{"swap_ab?"}
  NORM["block_m=32/64/128, 枚举 block_n"]
  SWAPPATH["block_n=128, 枚举 block_m"]
  BEST["get_best_config → num_cycles 最小"]
  JIT["kSwapAB template 常量"]
  MMA["UMMA: fma(B,A) vs fma(A,B)"]
  EPI["store_cd_swap_ab vs store_cd"]

  DESC --> SM100 --> SWAP
  SWAP -->|0| NORM --> BEST
  SWAP -->|1| SWAPPATH --> BEST
  BEST --> JIT --> MMA --> EPI
```

回到 [04-heuristics-config.md §6](./04-heuristics-config.md#6-数据流)：`swap_ab` 只影响 **选 tile 分支** 和 **JIT/kernel 后半段**，不改变 `GemmDesc` 构造方式。

---

## 9. 自检

- [ ] 能解释：为何小 M 时 swap 能把浪费的 `block_m` 行变成可调 `umma_n`
- [ ] 知道 `swap_ab` 在 `config.hpp` 的 `Layout` 里，经 JIT 变成 `kSwapAB`
- [ ] 知道 SM100 m-grouped **强制** swap，SM90 **恒为 0**
- [ ] 能说出 swap 后为何需要 `sm100_store_cd_swap_ab.cuh`
- [ ] 能区分 DeepGEMM `swap_ab` 与 CUTLASS 自动 `SwapAB`

---

## 10. 延伸阅读

| 材料 | 内容 |
|------|------|
| [04-heuristics-config.md](./04-heuristics-config.md) | `GemmDesc` / `GemmConfig` / `Layout` 全字段 |
| [03-heuristics-runtime.md](./03-heuristics-runtime.md) | `mk_alignment` 与 m-grouped 固定 `block_m` |
| [plan/04-phase3-fp8-sm100.md](../../plan/04-phase3-fp8-sm100.md) | 第 3 阶段 swap_ab 学习目标 |
| [blog/13.md](../../blog/13.md) | RS 模式 + swapAB + 转置写回实例 |
| [blog/7.md](../../blog/7.md) | 分块 GEMM 与 warp specialization 背景 |
