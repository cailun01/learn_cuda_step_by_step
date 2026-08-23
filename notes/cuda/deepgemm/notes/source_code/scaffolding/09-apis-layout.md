# 1.2 Layout / Scaling Factor（2/6）：`csrc/apis/layout.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 2 项  
> **源码**：[`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp)  
> **前置**：[08-utils-layout.md](./08-utils-layout.md)（`check_sf_layout`、`get_default_recipe`）  
> **实现层**：[10-smxx-layout-jit.md](./10-smxx-layout-jit.md)（JIT transpose / UE8M0 pack）  
> **下一篇**：[10-smxx-layout-jit.md](./10-smxx-layout-jit.md)

---

## 1. 它在 DeepGEMM 里扮演什么角色？

[`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp) 是 **Scale factor（SF）layout 变换的 dispatch 入口**：在 GEMM / attention / einsum 调用 kernel 前，把用户提供的 FP32（或已 pack 的 INT）SF **重排 / 打包** 成 TMA / UMMA 能消费的 layout。

| 层 | 文件 | 职责 |
|----|------|------|
| 校验 + recipe 默认 | [`utils/layout.hpp`](../../../csrc/utils/layout.hpp) | shape/stride 断言（见 [08 §6](./08-utils-layout.md#6-check_sf_layout--sf-形状与-stride)） |
| **策略分发（本篇）** | `apis/layout.hpp` | 按架构 × dtype × recipe 选 transform 路径 |
| 实际搬运 / pack | [`smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) | JIT kernel 或 PyTorch fallback |

```text
gemm.hpp / attention.hpp / einsum.hpp
  → layout::transform_sf_pair_into_required_layout(...)
       → transform_sf_into_required_layout (SFA / SFB 各一次)
            → check_sf_layout (transform 前)
            → get_mn_major_tma_aligned_* / check_sf_layout (已满足则跳过)
  → sm90_fp8_gemm_* / sm100_fp8_fp4_gemm_* (INT SF on SM100)
```

**不是 CuTe Layout 代数**：这里是 **PyTorch tensor 的重排与 dtype 转换**（见 [primer §3](../../plan/00-cutlass-cute-primer.md#3-两个layout-不要混淆)）。

---

## 2. 编译条件与命名空间

```7:11:csrc/apis/layout.hpp
#if DG_TENSORMAP_COMPATIBLE
#include "../jit_kernels/impls/smxx_layout.hpp"
#endif

namespace deep_gemm::layout {
```

| 宏 | 条件 | 影响 |
|----|------|------|
| `DG_TENSORMAP_COMPATIBLE` | CUDA ≥ 12.1（`cuTensorMapEncodeTiled`） | 为 `false` 时 **整段 transform API 不编译**；仅保留 `mk_alignment_*` Python 绑定。详见 [09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md) |

Transform 与 TMA GEMM 绑定：无 TMA 则无法使用 SF layout kernel 路径。

---

## 3. 三个 transform 入口

| 函数 | 用途 | 典型调用方 |
|------|------|------------|
| `transform_sf_into_required_layout` | 单个 SF tensor | Python `deep_gemm.transform_sf_into_required_layout`；pair 内部 |
| `transform_sf_pair_into_required_layout` | SFA + SFB + 返回 `gran_k_a/b` | [`gemm.hpp`](../../../csrc/apis/gemm.hpp)、[`attention.hpp`](../../../csrc/apis/attention.hpp)、[`einsum.hpp`](../../../csrc/apis/einsum.hpp) |
| `transform_k_grouped_sf_into_required_layout` | K-grouped 拼接 SF | [`gemm.hpp`](../../../csrc/apis/gemm.hpp) K-grouped 路径 |

---

## 4. `recipe` 参数怎么读？

### 4.1 两种 recipe 形态

`transform_sf_into_required_layout` 的 `recipe` 是 **`std::variant`**：

| 类型 | 含义 | 配合参数 |
|------|------|----------|
| `tuple<int,int,int>` | `(gran_mn_sfa, gran_mn_sfb, gran_k)` | 必须传 `is_sfa`：`true` 取第 0 元， `false` 取第 1 元；`gran_k` 取第 2 元 |
| `tuple<int,int>` | `(gran_mn, gran_k)` | `is_sfa` 必须为 `nullopt`（单 tensor 已有固定 gran） |

`transform_sf_pair_into_required_layout` 再规定 **二选一**：

```75:77:csrc/apis/layout.hpp
    DG_HOST_ASSERT(recipe_a.has_value() == recipe_b.has_value());
    DG_HOST_ASSERT(recipe_a.has_value() != recipe.has_value());
```

| 传参方式 | 说明 |
|----------|------|
| **`recipe` 三元组** | SFA/SFB 共用 `(gran_mn_sfa, gran_mn_sfb, gran_k)`；内部用 `is_sfa=true/false` 拆 gran_mn |
| **`recipe_a` + `recipe_b`** | 各为 `(gran_mn, gran_k)`，SFA/SFB 可不同（如 FP4-B `(128,32)`） |
| **都不传** | 调用 [`get_default_recipe`](./08-utils-layout.md#5-get_default_recipe--sf-粒度三元组) 写入 `recipe`（会 **修改** 传入的 `std::optional& recipe` 引用） |

返回值 **`gran_k_a` / `gran_k_b`**：供 SM100 1D1D kernel 模板参数（block scale 沿 K 的粒度）。

### 4.2 默认 recipe 速查

| 架构 | 输入 SF dtype | 默认 recipe | 变换后 dtype（典型） |
|------|---------------|-------------|----------------------|
| SM90 | FP32 + FP32 | `(1, 128, 128)` | SFA → INT layout 前仍 FP32→transpose；SFB 1D2D 块 |
| SM100 legacy | FP32 | `(1, 128, 128)` | pack → **INT UE8M0** |
| SM100 1D1D | INT | `(1, 1, 128)` | 校验 TMA stride，或 FP32 输入则 pack |

---

## 5. `transform_sf_into_required_layout` — 决策树

统一流程：

```text
解析 recipe → gran_mn, gran_k
check_sf_layout(...)                    # transform 前形状（见 08 篇）
按 (arch, dtype, gran_mn, gran_k) 分支
```

### 5.1 分支表

| 条件 | 操作 | 对应 kernel 形态 |
|------|------|------------------|
| FP32, `gran_mn==1`, `gran_k==128`, SM90 **或** `disable_ue8m0_cast` | `get_mn_major_tma_aligned_tensor` | SM90 **1D1D** SFA（MN-major + TMA stride） |
| FP32, `gran_mn==128`, `gran_k==128`, SM90 **或** `disable_ue8m0_cast` | `check_sf_layout(..., sm90_sfb_check=true)` | SM90 **1D2D** SFB（仅校验，不重排） |
| FP32, `gran_k∈{32,128}`, SM100, 非 `disable_ue8m0_cast` | 若 `gran_mn>1` 先 **broadcast** 到每行；再 `get_mn_major_tma_aligned_packed_ue8m0_tensor` | SM100：FP32 → **INT UE8M0** + MN-major |
| INT, `gran_mn==1`, `gran_k∈{32,128}`, SM100 | `check_sf_layout(..., tma_stride_check=true)` | 已是目标 layout，只校验 |

未命中任一分支 → `DG_HOST_UNREACHABLE("Unknown SF transformation")`。

### 5.2 SM100 FP32 的 broadcast

```50:52:csrc/apis/layout.hpp
        const auto broadcasted = gran_mn == 1 ? sf :
                                 sf.index_select(-2, torch::arange(mn, ...).floor_divide_(gran_mn));
        return get_mn_major_tma_aligned_packed_ue8m0_tensor(broadcasted);
```

Legacy recipe 里 SFB 的 `gran_mn=128` 时，SF 在 MN 方向可能是 **粗粒度块**；pack 前需展开成 **每逻辑行一个 scale**（`gran_mn==1` 的语义）。

### 5.3 `disable_ue8m0_cast`

| 值 | 效果 |
|----|------|
| `false`（默认） | SM100 上 FP32 SF **必须** pack 为 UE8M0 INT |
| `true` | SM100 也走 SM90 风格 FP32 transpose / 1D2D 校验（调试或兼容路径）；SM100 pack 分支里 `DG_HOST_ASSERT(not disable_ue8m0_cast)` |

[`gemm.hpp`](../../../csrc/apis/gemm.hpp) / attention API 均暴露该参数。

---

## 6. 底层 helper（`smxx_layout.hpp`）

底层 helper 详见 [10-smxx-layout-jit.md §4–§5](./10-smxx-layout-jit.md#4-四个-host-入口)。

---

## 7. `transform_sf_pair_into_required_layout`

```62:86:csrc/apis/layout.hpp
static std::tuple<torch::Tensor, torch::Tensor, int, int> transform_sf_pair_into_required_layout(
        const torch::Tensor& sfa, const torch::Tensor& sfb,
        const int& m, const int& n, const int& k,
        ...
```

| 步骤 | 说明 |
|------|------|
| 1 | 无 recipe → `get_default_recipe(sfa.dtype, sfb.dtype)` |
| 2 | `transform_sf_into_required_layout(sfa, m, k, ...)` |
| 3 | `transform_sf_into_required_layout(sfb, n, k, ...)` — 注意 **mn 维是 `n`** |
| 4 | 返回 `(sfa', sfb', gran_k_a, gran_k_b)` |

**下游 dispatch**（[`gemm.hpp`](../../../csrc/apis/gemm.hpp) `fp8_fp4_gemm`）：

```text
SM90 + sfa.dtype==Float:
  gran_n == 1  → sm90_fp8_gemm_1d1d
  else         → sm90_fp8_gemm_1d2d (major_sfb 来自 sfb stride)

SM100 + sfa.dtype==Int:
  sm100_fp8_fp4_gemm_1d1d(..., gran_k_a, gran_k_b, ...)
```

因此：**transform 决定 dtype + layout；dtype 决定走哪条 kernel 链**。

---

## 8. `transform_k_grouped_sf_into_required_layout`

用于 **K-grouped**（每组 K 不同，SF 沿 K 维拼接成 2D `(sum_sf_k, mn)`）。

| 架构 | FP32 输入 | 行为 |
|------|-----------|------|
| SM90 | ✓ | `get_mn_major_tma_aligned_tensor` |
| SM100 | ✓ | `get_k_grouped_..._packed_ue8m0_tensor`（按 `ks` 分段 pack） |
| SM100 | INT | **未实现**（`Unimplemented`） |

断言：`recipe` 为 `(1, 1, gran_k)`，`gran_k ∈ {32, 128}`。

---

## 9. Python 绑定（`register_apis`）

| Python (`deep_gemm._C`) | C++ | 说明 |
|-------------------------|-----|------|
| `transform_sf_into_required_layout` | 本篇 §5 | 单 SF transform |
| `get_tma_aligned_size` | [`math.hpp`](../../../csrc/utils/math.hpp) | 16B 对齐元素数 |
| `get_mn_major_tma_aligned_tensor` | `smxx_layout.hpp` | 可单独测 transpose |
| `get_mn_major_tma_aligned_packed_ue8m0_tensor` | 同上 | 可单独测 UE8M0 pack |
| `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor` | 同上 | K-grouped pack |
| `set/get_mk_alignment_for_contiguous_layout` | `heuristics/runtime.hpp` | **与 SF transform 无关**；m-grouped 对齐旋钮 |

Re-export：[`deep_gemm/utils/layout.py`](../../../deep_gemm/utils/layout.py)（导读 [12-utils-layout-py.md](./12-utils-layout-py.md)）、[`deep_gemm/__init__.py`](../../../deep_gemm/__init__.py)。

---

## 10. 与计划 §1.2 Transform 规则对照

| 条件 | 操作（计划摘要） | 本篇对应 |
|------|------------------|----------|
| SM90 + FP32 + `(1,128)` gran | TMA MN-major transpose | §5.1 第 1 行 |
| SM90 + FP32 + `(128,128)` gran | 原样 + SFB 校验 | §5.1 第 2 行 |
| SM100 + FP32 SF | pack 为 INT UE8M0 | §5.1 第 3 行 |
| SM100 + INT + `(1, gran_k)` | 校验 TMA/UTCCP 对齐 | §5.1 第 4 行 |

---

## 11. 数据流示例（稠密 FP8×FP4）

```mermaid
flowchart TB
  IN["用户: sfa,sfb FP32\nrecipe 默认或指定"]
  PAIR["transform_sf_pair_into_required_layout"]
  SFA["SFA: INT UE8M0\nMN-major TMA"]
  SFB["SFB: INT UE8M0\nMN-major TMA"]
  GEMM["sm100_fp8_fp4_gemm_1d1d"]

  IN --> PAIR
  PAIR --> SFA
  PAIR --> SFB
  SFA --> GEMM
  SFB --> GEMM
```

Mega MoE 等若 weight SF **离线已是 INT + 合法 stride**，可跳过 pair transform，直接 [`check_sf_layout(..., tma_stride_check=true)`](../../../csrc/apis/mega.hpp)（见 [08 §6.2](./08-utils-layout.md#6-check_sf_layout--sf-形状与-stride)）。

---

## 12. 自检

- [ ] 能区分 `recipe` 三元组 vs `recipe_a`/`recipe_b` 二元组
- [ ] 能解释 SM90 dispatch 前 SF 多为 FP32，SM100 1D1D 路径 SF 为 INT 的原因（§5 + §7）
- [ ] 能说出 `(1,128,128)` vs `(1,1,128)` 默认 recipe 各对应什么 kernel
- [ ] 知道 transform 在 `check_sf_layout` **之后** 做实际重排；已对齐的 INT 可能 **只校验不拷贝**
- [ ] 知道 layout kernel 也走 JIT（`smxx_layout.hpp`），不是纯 PyTorch

---

## 13. 建议动手

```bash
python -m pytest tests/test_layout.py -v
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q
```

对比 `tests/test_layout.py` 里 FP32 输入经 `get_mn_major_tma_aligned_*` 前后的 **shape / stride**。

---

## 14. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| 08 | [08-utils-layout.md](./08-utils-layout.md) | `csrc/utils/layout.hpp` |
| **09**（本篇） | `09-apis-layout.md` | `csrc/apis/layout.hpp` |
| 09a | [09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md) | TMA tensor map 专题 |
| 10 | [10-smxx-layout-jit.md](./10-smxx-layout-jit.md) | `jit_kernels/impls/smxx_layout.hpp` + `smxx_layout.cuh` |
