# Day 0.2 — Dispatch 分叉点

> 对应 [01-phase0-global.md §Day 0.2](../../plan/01-phase0-global.md#day-02--dispatch-分叉点2h)  
> **预计**：2h

---

## 1. 阅读任务

| 顺序 | 文件 | 行号/函数 | 关注点 |
|------|------|-----------|--------|
| 1 | [`csrc/apis/gemm.hpp`](../../../csrc/apis/gemm.hpp) | L50–100 `fp8_fp4_gemm_nt` | **核心 dispatch** |
| 2 | [`csrc/utils/layout.hpp`](../../../csrc/utils/layout.hpp) | `get_default_recipe`、`fp8_requires_k_major`、`get_major_type_ab` | recipe 默认值；Major 判定 |
| 3 | [`tests/generators.py`](../../../tests/generators.py) | L16–97 | `KernelType`、`QuantConfig`、arch 分支 |

---

## 2. `fp8_fp4_gemm_nt` 完整 Host 路径

以 NT 稠密 GEMM 为例（`D = C + A @ B^T`），dispatch 前的步骤 **固定顺序**：

```text
1. get_major_type_ab(A), get_major_type_ab(B)     ← stride 判定 K/MN major
2. fp8_requires_k_major() 断言（SM90 强制 K-major）
3. check_major_type_cd(D)                       ← 输出必须 row-major（stride(-1)==1）
4. check_ab_fp8_fp4、shape 校验
5. early_return（m/n/k 为 0 等）
6. layout::transform_sf_pair_into_required_layout ← Layout transform（在 dispatch 之前！）
7. arch_major + sfa.dtype + gran_n → 选 kernel wrapper
```

### 2.1 核心 dispatch 代码

```82:100:csrc/apis/gemm.hpp
    // Transform SFA and SFB into compute-required layout
    const auto [sfa, sfb, gran_k_a, gran_k_b] = layout::transform_sf_pair_into_required_layout(
        a.second, b.second, m, n, k, recipe, recipe_a, recipe_b, std::nullopt, std::nullopt, disable_ue8m0_cast);

    // Dispatch into different implements
    if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
        const int gran_n = recipe.has_value() ? std::get<1>(recipe.value()) : std::get<0>(recipe_b.value());
        if (gran_n == 1) {
            sm90_fp8_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, k, major_a, major_b, compiled_dims);
        } else {
            const auto major_sfb = get_major_type_ab(sfb);
            sm90_fp8_gemm_1d2d(a.first, sfa, b.first, sfb, c, d, m, n, k, major_a, major_b, major_sfb, compiled_dims);
        }
    } else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
        sm100_fp8_fp4_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, k, gran_k_a, gran_k_b,
                                major_a, major_b, compiled_dims);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types");
    }
```

### 2.2 三分支对照表

| 条件 | Kernel | 典型场景 |
|------|--------|----------|
| SM90 + `sfa` 为 **FP32** + `gran_n != 1` | `sm90_fp8_gemm_1d2d` | 推理 forward；legacy recipe `(1,128,128)` |
| SM90 + `sfa` 为 **FP32** + `gran_n == 1` | `sm90_fp8_gemm_1d1d` | wgrad / accumulate；SFB 1D |
| SM100 + `sfa` 为 **INT**（packed UE8M0） | `sm100_fp8_fp4_gemm_1d1d` | Blackwell 主路径；支持 FP4-B |

**为何用 SF dtype 区分 arch？**

Layout transform 会把 SF 变成各架构 kernel **可直接消费** 的布局：

| Arch | transform 后 `sfa` | 含义 |
|------|-------------------|------|
| SM90 | `torch.float32` | per-block FP32 scaling factor |
| SM100 | `torch.int` | UE8M0 packed INT tensor |

因此 dispatch 用 `sfa.scalar_type()` 作为 arch 代理信号，比单独传 arch 更可靠（layout 与 kernel 契约绑定）。

**`gran_n == 1` 为何走 1D1D？**

- `recipe = (gran_m, gran_n, gran_k)`；`gran_n` 控制 SFB 是否沿 N 维分组。
- `gran_n == 1` → SFB **1D** layout → 1D1D kernel（输出 FP32，适合梯度累积）。
- `gran_n == 128`（legacy）→ SFB **2D** `(K/128, N/128)` → 1D2D kernel（输出 BF16）。

SM100 **只有 1D1D** 变体（无 1D2D）；测试与 dispatch 均不分支 `gran_n`。

---

## 3. `layout.hpp` 三个关键函数

### 3.1 `get_major_type_ab`

```21:24:csrc/utils/layout.hpp
static cute::UMMA::Major get_major_type_ab(const torch::Tensor& t) {
    major_check(t);
    return t.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
}
```

DeepGEMM 的简化规则：**最后一维连续 → K-major**；否则 MN-major。  
这是 PyTorch stride 启发式，不是通用 CuTe Layout 代数（详见 [02-major-k-mn-vs-row-column-major.md](../kernels/02-major-k-mn-vs-row-column-major.md)）。

### 3.2 `fp8_requires_k_major`

```32:34:csrc/utils/layout.hpp
static bool fp8_requires_k_major() {
    return device_runtime->get_arch_major() == 9;
}
```

SM90 FP8 路径在 `fp8_fp4_gemm_nt` 入口断言 A/B 均为 K-major；SM100 允许 MN-major（配合 swap_ab 等优化）。

### 3.3 `get_default_recipe`

```65:77:csrc/utils/layout.hpp
get_default_recipe(const torch::ScalarType& sfa_dtype, const torch::ScalarType& sfb_dtype) {
    const auto arch_major = device_runtime->get_arch_major();
    if (arch_major == 9) {
        DG_HOST_ASSERT(sfa_dtype == torch::kFloat and sfb_dtype == torch::kFloat);
        return {1, 128, 128};
    } else if (arch_major == 10) {
        DG_HOST_ASSERT(sfb_dtype == torch::kFloat or sfb_dtype == torch::kInt);
        return sfb_dtype == torch::kFloat ?
            std::make_tuple(1, 128, 128):   // Legacy format
            std::make_tuple(1,   1, 128);   // 1D1D kernels
    }
    DG_HOST_UNREACHABLE("Unknown recipe");
}
```

| Arch | 默认 recipe | 说明 |
|------|-------------|------|
| SM90 | `(1, 128, 128)` | legacy 1D2D |
| SM100（UE8M0 INT SF） | `(1, 1, 128)` | 1D1D 主路径 |
| SM100（legacy FP32 SF） | `(1, 128, 128)` | 兼容旧格式 |

---

## 4. 测试侧：`generators.py`

### 4.1 `KernelType` 与 arch 默认 kernel

```93:97:tests/generators.py
def get_kernel_types(dtype: torch.dtype) -> tuple:
    if dtype == torch.bfloat16:
        return (KernelType.KernelNoSF, )

    return (KernelType.Kernel1D2D, ) if get_arch_major() == 9 else (KernelType.Kernel1D1D, )
```

| GPU | FP8 默认测 | 原因 |
|-----|-----------|------|
| SM90 | `Kernel1D2D` | 与 legacy `(1,128,128)`、推理主路径一致 |
| SM100 | `Kernel1D1D` | 库内无 SM100 1D2D |

### 4.2 `QuantConfig` 与 FP4-B

```72:78:tests/generators.py
    def get_list_from_dtype(dtype: torch.dtype) -> List:
        if dtype == torch.bfloat16:
            return [None]
        quant_config_list = [QuantConfig()]
        if get_arch_major() == 10:
            quant_config_list.append(QuantConfig((128, 32, False, True)))
        return quant_config_list
```

- 默认 `QuantConfig()` → legacy `(128,128)` FP8×FP8。
- SM100 额外测 `QuantConfig((128, 32, False, True))` → **FP4-B**（`gran_k_b=32`, `is_fp4_b=True`）。

### 4.3 `get_recipes` 与 wgrad

```55:62:tests/generators.py
    def get_recipes(self, is_wgrad: bool = False) -> Tuple[Tuple, Tuple, Tuple]:
        recipe, recipe_a, recipe_b = None, None, None
        if self.is_legacy():
            recipe = (1, 1, 128) if is_wgrad else None
        else:
            recipe_a = (1, self.gran_k_a)
            recipe_b = (1, self.gran_k_b) if self.is_fp4_b or is_wgrad else (self.gran_k_b, self.gran_k_b)
        return recipe, recipe_a, recipe_b
```

wgrad 测试传 `recipe=(1,1,128)` → `gran_n==1` → 触发 SM90 **1D1D** 路径，与 dispatch 逻辑一致。

### 4.4 UE8M0 与 kernel 类型

```87:90:tests/generators.py
def get_ue8m0_usage(kernel_type: KernelType) -> bool:
    if get_arch_major() == 9:
        return False
    return kernel_type.is_1d1d()
```

SM100 仅在 1D1D 场景启用 UE8M0 cast 行为；SM90 始终 FP32 SF。

---

## 5. dispatch 决策树（速查）

```text
fp8_fp4_gemm_nt
│
├─ layout transform → sfa, sfb
│
├─ arch_major == 9  AND  sfa == float32 ?
│   ├─ gran_n == 1  → sm90_fp8_gemm_1d1d  (FP32 out, SFB 1D)
│   └─ gran_n != 1  → sm90_fp8_gemm_1d2d  (BF16 out, SFB 2D)
│
├─ arch_major == 10  AND  sfa == int ?
│   └─ sm100_fp8_fp4_gemm_1d1d  (BF16/FP32 out, UE8M0)
│
└─ else → DG_HOST_UNREACHABLE
```

---

## 6. CuTe 注意（本阶段）

- `cute::UMMA::Major` 在 `layout.hpp` 仅表示 **哪一维连续**，与 DeepGEMM SF layout（recipe、UE8M0 pack）是两套概念（primer §3）。
- dispatch 本身 **不调用** CuTe API；Major 只影响后续 heuristics 与 JIT template 参数。

---

## 7. 自检

- [ ] 能解释：为何 SM90 看 `sfa.dtype==float`，SM100 看 `sfa.dtype==int`
- [ ] 能解释：`gran_n==1` 为何走 1D1D（wgrad / accumulate）
- [ ] 能解释 Layout transform 发生在 dispatch **之前**（L82–84）
- [ ] 能说明 `get_major_type_ab`：`stride(-1)==1` → `cute::UMMA::Major::K`
- [ ] 能对照 `generators.py` 说明 SM90 默认 1D2D、SM100 默认 1D1D + FP4-B 额外用例

---

## 8. 延伸阅读

| 主题 | 文档 |
|------|------|
| Layout transform 全流程 | [../scaffolding/08-utils-layout.md](../scaffolding/08-utils-layout.md) → `13-test-layout.md` |
| Heuristics 选 tile | [../scaffolding/README.md](../scaffolding/README.md) §1.1 |
| Major 深入 | [../kernels/02-major-k-mn-vs-row-column-major.md](../kernels/02-major-k-mn-vs-row-column-major.md) |

**可选下一步**：[03-blog-supplement.md](./03-blog-supplement.md)  
**进入 Phase 1**：[../scaffolding/README.md](../scaffolding/README.md)
