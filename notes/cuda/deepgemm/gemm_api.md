# 我想找python api对应的C++代码，你能否帮我找找。比如，fp8_gemm_nn是不是fp8_fp4_gemm_nn的别名？
是的，你说得对！让我帮你追踪整个调用链，从 Python API 到 C++ 实现。

[8 tools called]

完美！我已经为你追踪了完整的调用链。让我画一个清晰的架构图：

## 📊 Python API → C++ 实现的完整调用链

```
┌─────────────────────────────────────────────────────────────────────┐
│ Python API Layer (deep_gemm/__init__.py)                           │
├─────────────────────────────────────────────────────────────────────┤
│  fp8_gemm_nt                                                        │
│  fp8_gemm_nn    ← 这些是别名                                        │
│  fp8_gemm_tn                                                        │
│  fp8_gemm_tt                                                        │
└─────────────────────────────────────────────────────────────────────┘
                            ↓ (别名映射)
┌─────────────────────────────────────────────────────────────────────┐
│ C++ Binding Layer (csrc/apis/gemm.hpp:655-663)                    │
├─────────────────────────────────────────────────────────────────────┤
│  m.attr("fp8_gemm_nt") = m.attr("fp8_fp4_gemm_nt")                │
│  m.attr("fp8_gemm_nn") = m.attr("fp8_fp4_gemm_nn")  ← 是的，别名！ │
│  m.attr("fp8_gemm_tn") = m.attr("fp8_fp4_gemm_tn")                │
│  m.attr("fp8_gemm_tt") = m.attr("fp8_fp4_gemm_tt")                │
└─────────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────────┐
│ C++ API Layer (csrc/apis/gemm.hpp:50-141)                         │
├─────────────────────────────────────────────────────────────────────┤
│  fp8_fp4_gemm_nt(a, b, d, c, ...) → 主实现                        │
│       ↓                                                             │
│  fp8_fp4_gemm_nn(a, b, d, c, ...)                                 │
│       → 调用 fp8_fp4_gemm_nt(a, b.T, ...)  ← 只是转置 B！         │
│       ↓                                                             │
│  fp8_fp4_gemm_tn(a, b, d, c, ...)                                 │
│       → 调用 fp8_fp4_gemm_nt(a.T, b.T, ...)                       │
│       ↓                                                             │
│  fp8_fp4_gemm_tt(a, b, d, c, ...)                                 │
│       → 调用 fp8_fp4_gemm_nt(a.T, b, ...)                         │
└─────────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────────┐
│ Architecture Dispatch (csrc/apis/gemm.hpp:87-100)                 │
├─────────────────────────────────────────────────────────────────────┤
│  if (arch_major == 9 && gran_n == 1)                              │
│      → sm90_fp8_gemm_1d1d(...)        ← SM90 H100/H800           │
│  else if (arch_major == 9 && gran_n != 1)                         │
│      → sm90_fp8_gemm_1d2d(...)        ← SM90 with 1D2D scaling    │
│  else if (arch_major == 10)                                       │
│      → sm100_fp8_fp4_gemm_1d1d(...)   ← SM100 (Blackwell)        │
└─────────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────────┐
│ Kernel Implementation Layer                                         │
├─────────────────────────────────────────────────────────────────────┤
│  csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp                    │
│      → JIT 编译 CUDA kernel                                        │
│      → deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh   │
│                                                                     │
│  csrc/jit_kernels/impls/sm100_fp8_gemm_1d1d.hpp                   │
│      → JIT 编译 CUDA kernel                                        │
│      → deep_gemm/include/deep_gemm/impls/sm100_fp8_gemm_1d1d.cuh  │
└─────────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────────┐
│ CUDA Kernel (*.cuh files in deep_gemm/include/deep_gemm/impls/)   │
├─────────────────────────────────────────────────────────────────────┤
│  实际的 GPU kernel 实现 (使用 CUTLASS/CuTe)                       │
└─────────────────────────────────────────────────────────────────────┘
```

## 🔍 关键代码位置

### 1. **别名定义** (csrc/apis/gemm.hpp:655-663)

```cpp
// FP8 GEMM alias names
m.attr("fp8_gemm_nt") = m.attr("fp8_fp4_gemm_nt");
m.attr("fp8_gemm_nn") = m.attr("fp8_fp4_gemm_nn");  // ← 是的，这就是别名！
m.attr("fp8_gemm_tn") = m.attr("fp8_fp4_gemm_tn");
m.attr("fp8_gemm_tt") = m.attr("fp8_fp4_gemm_tt");
```

### 2. **fp8_fp4_gemm_nn 的实现** (csrc/apis/gemm.hpp:103-114)

```cpp
static void fp8_fp4_gemm_nn(...) {
    // 只是简单地转置 B，然后调用 fp8_fp4_gemm_nt
    fp8_fp4_gemm_nt(
        a,
        {b.first.transpose(0, 1), b.second.transpose(0, 1)},  // ← 转置 B
        d, c, recipe, recipe_a, recipe_b, compiled_dims, disable_ue8m0_cast
    );
}
```

### 3. **fp8_fp4_gemm_nt 的核心实现** (csrc/apis/gemm.hpp:50-101)

```cpp
static void fp8_fp4_gemm_nt(...) {
    // 1. 形状检查
    // 2. 转换 scaling factors
    const auto [sfa, sfb, gran_k_a, gran_k_b] = 
        layout::transform_sf_pair_into_required_layout(...);
    
    // 3. 根据架构分发到不同的 kernel
    if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
        if (gran_n == 1) {
            sm90_fp8_gemm_1d1d(...);  // ← SM90 1D1D kernel
        } else {
            sm90_fp8_gemm_1d2d(...);  // ← SM90 1D2D kernel
        }
    } else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
        sm100_fp8_fp4_gemm_1d1d(...);  // ← SM100 kernel (UE8M0)
    }
}
```

## 📝 总结

**是的，你的理解完全正确！**

1. ✅ **`fp8_gemm_nn` 是 `fp8_fp4_gemm_nn` 的别名**
2. ✅ **`fp8_fp4_gemm_nn` 内部只是转置 B，然后调用 `fp8_fp4_gemm_nt`**
3. ✅ **`fp8_fp4_gemm_nt` 是真正的实现**，它会：
   - 处理 scaling factors
   - 根据 GPU 架构（SM90/SM100）分发到不同的 kernel
   - 最终调用 JIT 编译的 CUDA kernel

## 🎯 实际影响

这意味着：
- 所有 4 个变体（nt, nn, tn, tt）最终都调用 `fp8_fp4_gemm_nt`
- 差异只在于**哪个矩阵被转置**
- **性能差异很小**，因为转置操作很轻量（只是改变 stride）
- 真正的计算 kernel 是共享的

所以在你的 `fp8_layers_v2.py` 中，可以根据数据布局灵活选择最合适的 API，而不用担心性能损失！

# deepgemm layout: row-major or col-major ?
好问题！让我帮你分析一下 DeepGEMM 对输入内存布局的要求。

[4 tools called]

完美！我现在完全理解了。让我为你详细解释 DeepGEMM 对输入内存布局的要求：

## 📊 内存布局要求分析

### 1. **关键函数解析**

从 `csrc/utils/layout.hpp` 可以看到：

```cpp
static cute::UMMA::Major get_major_type_ab(const torch::Tensor& t) {
    major_check(t);
    return t.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
}
```

**这个函数的逻辑是：**
- 如果**最后一个维度是连续的**（`stride(-1) == 1`）→ 返回 `K-major`
- 否则 → 返回 `MN-major`

### 2. **Major 类型的含义**

对于一个 `[M, K]` 形状的张量：

| 布局类型 | Stride | PyTorch 术语 | DeepGEMM 术语 | 连续维度 |
|---------|--------|-------------|--------------|---------|
| **Row-major** | `(K, 1)` | Contiguous | **K-major** | K 维度连续 |
| **Column-major** | `(1, M)` | Transposed | **MN-major** | M 维度连续 |

**重要发现：PyTorch 默认的 row-major 就是 DeepGEMM 的 K-major！**

### 3. **不同 GPU 架构的要求**

```cpp
static bool fp8_requires_k_major() {
    return device_runtime->get_arch_major() == 9;  // 只有 SM90 要求
}
```

**SM90 (H100/H800)：**
```cpp
if (fp8_requires_k_major()) {
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);  // 要求 K-major
    DG_HOST_ASSERT(major_b == cute::UMMA::Major::K);  // 要求 K-major
}
```

**SM100 (Blackwell)：**
- ✅ **不要求** K-major
- ✅ 支持任意 major（MN-major 或 K-major 都可以）

### 4. **输出张量要求**

```cpp
static void check_major_type_cd(const torch::Tensor& t) {
    // NOTES: the library only supports row-major output layouts
    major_check(t);
    DG_HOST_ASSERT(t.stride(-1) == 1);  // 必须是 row-major (K-major)
}
```

**所有架构都要求输出是 row-major**

## 🎯 实际使用总结

### `fp8_gemm_nt` 的输入要求

```python
# 计算：D = C + A @ B.T
# A: [M, K], B: [N, K], D: [M, N]

deep_gemm.fp8_gemm_nt(
    a=(a_fp8, a_sf),  # A: [M, K]
    b=(b_fp8, b_sf),  # B: [N, K]
    d=output          # D: [M, N]
)
```

**内存布局要求：**

| 张量 | 形状 | SM90 要求 | SM100 要求 | PyTorch 默认是否满足 |
|-----|------|-----------|------------|-------------------|
| **A** | `[M, K]` | **K-major** (row-major) | 任意 | ✅ 满足（默认 row-major） |
| **B** | `[N, K]` | **K-major** (row-major) | 任意 | ✅ 满足（默认 row-major） |
| **D** | `[M, N]` | **row-major** | **row-major** | ✅ 满足（默认 row-major） |

### `fp8_gemm_nn` 的输入要求

```python
# 计算：D = C + A @ B
# A: [M, K], B: [K, N], D: [M, N]

deep_gemm.fp8_gemm_nn(
    a=(a_fp8, a_sf),  # A: [M, K]
    b=(b_fp8, b_sf),  # B: [K, N]
    d=output          # D: [M, N]
)
```

**内部实现：**
```cpp
fp8_fp4_gemm_nn(...) {
    // 转置 B，然后调用 fp8_fp4_gemm_nt
    fp8_fp4_gemm_nt(a, {b.first.transpose(0, 1), b.second.transpose(0, 1)}, ...);
}
```

所以 B 的形状虽然是 `[K, N]`，但同样要求是 **row-major**（N 维度连续）。

## 💡 README 的说明解读

```
"The input shape layout is NT (non-transposed A, transposed B). 
While the SM90 implementation supports only the NT memory layout (row-major, col-major)"
```

**这里的 "row-major, col-major" 容易误解，正确理解应该是：**

- **A 和 B 都应该是 PyTorch 默认的 row-major（contiguous）**
- SM90 要求严格的 K-major（也就是 row-major）
- SM100 更灵活，支持其他布局

## ✅ 最佳实践

```python
import torch
import deep_gemm

# 创建标准的连续张量（PyTorch 默认 row-major）
a = torch.randn(128, 512, device='cuda', dtype=torch.float8_e4m3fn)  # [M, K]
b = torch.randn(256, 512, device='cuda', dtype=torch.float8_e4m3fn)  # [N, K]
d = torch.empty(128, 256, device='cuda', dtype=torch.bfloat16)       # [M, N]

# 直接使用，不需要任何转置！
deep_gemm.fp8_gemm_nt((a, a_sf), (b, b_sf), d)

# 验证是否满足要求
assert a.is_contiguous()  # ✅ Row-major (K-major)
assert b.is_contiguous()  # ✅ Row-major (K-major)
assert d.is_contiguous()  # ✅ Row-major
```

**总结：对于 `fp8_gemm_nt` 和 `fp8_gemm_nn`，直接使用 PyTorch 默认的连续张量（row-major）即可，不需要特殊的内存布局转换！**