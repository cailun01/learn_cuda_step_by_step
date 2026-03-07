# wgrad_gemm_fp8_fp8_fp32_nt 函数
我来帮你找到 `wgrad_gemm_fp8_fp8_fp32_nt` API 的历史记录。让我先搜索一下当前代码库，然后查看 git 历史。

```
git log -S"wgrad_gemm_fp8_fp8_fp32_nt" --oneline --all
```

找到了！我发现有两个相关的提交记录。让我查看这些提交的详细信息：

```
git log -p -S"wgrad_gemm_fp8_fp8_fp32_nt" --all
```

完美！我已经找到了 `wgrad_gemm_fp8_fp8_fp32_nt` API 的变更历史。让我再查看一下这两个 commit 的详细信息：

```
git log -p -S"wgrad_gemm_fp8_fp8_fp32_nt" --all
git show --stat 04278f6dee2a7b9da5d881fa40b24ad27dfac0f6
git show --stat 9da4a23561e114d192e25e893f16358d68b04da3
```

太好了！我已经找到了完整的信息。让我再查看一下当前的 HEAD 位置，以及这个 API 最后存在的 commit：

[2 tools called]

完美！现在我已经掌握了所有信息。让我为用户总结一下：

## 找到了！关于 `wgrad_gemm_fp8_fp8_fp32_nt` API 的变更历史

我已经找到了这个 API 的完整变更历史：

### 📌 关键信息：

1. **API 被添加的 commit**：
   - **Commit**: `04278f6dee2a7b9da5d881fa40b24ad27dfac0f6`
   - **日期**: 2025年5月14日
   - **标题**: "Weight gradient kernels for dense and MoE models (#95)"
   - **作者**: Zhean Xu
   - **说明**: 这个 commit 添加了 `wgrad_gemm_fp8_fp8_fp32_nt` 和 `k_grouped_wgrad_gemm_fp8_fp8_fp32_nt` 两个 API

2. **API 被删除的 commit**：
   - **Commit**: `9da4a23561e114d192e25e893f16358d68b04da3`
   - **日期**: 2025年7月18日
   - **标题**: "Add more GPU architectures support (#112)"
   - **作者**: Ray Wang
   - **说明**: 这是一次大规模重构，删除了整个 JIT 系统和相关的 API，包括：
     - 删除了 `deep_gemm/jit_kernels/wgrad_gemm.py` 文件
     - 删除了 `wgrad_gemm_fp8_fp8_fp32_nt` API
     - 用新的 C++ 实现替换了 Python JIT 系统

### 🔍 如何使用这个 API：

**如果你需要使用这个 API，有两个选择：**

1. **回退到删除前的最后一个版本**：
   ```bash
   git checkout 04278f6^  # 或者任何在 04278f6 和 9da4a23 之间的 commit
   ```
   或者更准确地说，checkout 到 `9da4a23` 的前一个 commit：
   ```bash
   git checkout 9da4a23^
   ```

2. **查看新版本的替代方案**：
   根据重构的说明，新版本使用了完全不同的 C++ 实现。你可能需要查看新的 API，比如：
   - `fp8_gemm_nt`, `fp8_gemm_nn`, `fp8_gemm_tn`, `fp8_gemm_tt`
   - `k_grouped_fp8_gemm_tn_contiguous`
   
   这些新 API 可能提供了类似的功能。

### 📝 快速命令：

```bash
# 查看 API 存在时的代码
git show 04278f6:deep_gemm/jit_kernels/wgrad_gemm.py

# 切换到 API 还存在的版本
git checkout 04278f6

# 或者创建一个基于该版本的分支
git checkout -b with-wgrad-api 04278f6
```

你需要我帮你查看新版本中有哪些替代 API 吗？

# 迁移API
好的！让我帮你查看新版本中有哪些替代 API。

[3 tools called]

好的！让我为你整理新版本中的替代 API。

## 新版本替代 API 分析

### 📋 旧版 API 功能回顾

根据 git 历史，旧版的 `wgrad_gemm_fp8_fp8_fp32_nt` 主要用于**权重梯度计算**：
- **输入**：FP8 LHS (m×k) + FP8 RHS (n×k)，带 1×128 scaling factors
- **输出**：FP32 (m×n)，**支持累加**（accumulate into output）
- **用途**：权重反向传播计算

### ✅ 新版本的替代 API

#### 1. **基础权重梯度计算** → `fp8_gemm_tn`

新版本中，`fp8_gemm_tn` 可以完美替代 `wgrad_gemm_fp8_fp8_fp32_nt`：

```python
# 旧版本用法
deep_gemm.wgrad_gemm_fp8_fp8_fp32_nt(
    lhs=(a_fp8, a_scales),  # [m, k]
    rhs=(b_fp8, b_scales),  # [n, k]
    out=output              # [m, n] FP32
)

# 新版本替代方案
deep_gemm.fp8_gemm_tn(
    a=(a_fp8, a_scales),    # [k, m] - 需要转置！
    b=(b_fp8, b_scales),    # [k, n] - 需要转置！
    d=output,               # [m, n] FP32
    c=residual_if_needed    # 可选：累加的基础值
)
```

**关键差异**：
- ✅ 新版本支持 **FP32 输出**（在 `gemm.hpp` 第 76 行确认）
- ✅ 支持累加操作（通过 `c` 参数）
- ⚠️ **输入布局要求不同**：
  - 旧版：A 是 [m,k]，B 是 [n,k]
  - 新版：A 是 [k,m]，B 是 [k,n]（需要转置输入）
- ⚠️ **Scaling factor 格式不同**：
  - SM90：FP32 格式
  - SM100：UE8M0 packed 格式（4个 UE8M0 打包成一个 `torch.int`）

#### 2. **K-grouped 权重梯度** → `k_grouped_fp8_gemm_tn_contiguous`

```python
# 旧版本用法
deep_gemm.k_grouped_wgrad_gemm_fp8_fp8_fp32_nt(
    lhs=(lhs_flat, lhs_scales),
    rhs=(rhs_flat, rhs_scales),
    out=output,              # [num_groups, m, n]
    batch_sizes=k_sizes      # List[int]
)

# 新版本替代方案
deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
    a=(a_fp8, a_scales),     # [sum_k, m]
    b=(b_fp8, b_scales),     # [sum_k, n]
    d=output,                # [num_groups, m, n]
    ks=k_sizes,              # List[int]
    ks_tensor=torch.tensor(k_sizes, dtype=torch.int, device='cuda'),
    c=residual,              # 必须提供！
    recipe=(1, 1, 128)       # 默认值
)
```

**注意事项**：
- ✅ 新版本在 `gemm.hpp` 第 271-311 行实现
- ⚠️ **`c` 参数是必需的**（第 293 行检查）
- ⚠️ 需要同时提供 `ks` 列表和 `ks_tensor`
- ⚠️ 目前只支持 SM100 架构（第 305-309 行）

### 🔧 迁移示例

让我看一下具体的迁移代码示例：

[2 tools called]

完美！现在我为你整理一份完整的**迁移指南和代码示例**：

## 📚 完整迁移指南

### 一、基础权重梯度计算

#### 旧版本代码（04278f6）

```python
import deep_gemm

# 输入数据：m=7168, k=4096, n=2112
x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
y = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
residual = torch.randn((m, n), device='cuda', dtype=torch.float)

# FP8 量化
x_fp8, x_scales = per_token_cast_to_fp8(x)  # x_fp8: [m, k], x_scales: [m, k//128]
y_fp8, y_scales = per_token_cast_to_fp8(y)  # y_fp8: [n, k], y_scales: [n, k//128]

# 权重梯度计算（累加到 residual 上）
out = residual.clone()
deep_gemm.wgrad_gemm_fp8_fp8_fp32_nt(
    lhs=(x_fp8, x_scales),  # [m, k]
    rhs=(y_fp8, y_scales),  # [n, k]
    out=out                  # [m, n] - 会原地累加
)
# 结果：out = residual + x @ y.T
```

#### 新版本代码（当前版本）

```python
import deep_gemm

# 输入数据保持一致
x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
y = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
residual = torch.randn((m, n), device='cuda', dtype=torch.float)

# FP8 量化（注意 scaling factor 格式）
x_fp8, x_scales = per_token_cast_to_fp8(x)
y_fp8, y_scales = per_token_cast_to_fp8(y)

# 🔴 关键：需要转换 scaling factors 格式
arch_major = torch.cuda.get_device_capability()[0]
if arch_major == 10:  # SM100
    # 需要转换为 UE8M0 packed 格式
    x_scales = deep_gemm.transform_sf_into_required_layout(
        x_scales.T, recipe=(1, 1, 128)
    )
    y_scales = deep_gemm.transform_sf_into_required_layout(
        y_scales.T, recipe=(1, 1, 128)
    )
elif arch_major == 9:  # SM90
    # SM90 使用 FP32，需要转置为 TMA-aligned 格式
    x_scales = deep_gemm.utils.get_mn_major_tma_aligned_tensor(x_scales.T)
    y_scales = deep_gemm.utils.get_mn_major_tma_aligned_tensor(y_scales.T)

# 新版本：使用 fp8_gemm_tn 替代
# 注意：TN 表示 A 转置，B 不转置
# 实际计算：D = C + A.T @ B = C + x @ y.T
out = torch.empty((m, n), device='cuda', dtype=torch.float)
deep_gemm.fp8_gemm_tn(
    a=(x_fp8.T, x_scales),   # [k, m] - 转置 x
    b=(y_fp8.T, y_scales),   # [k, n] - 转置 y
    d=out,                   # [m, n] - 输出
    c=residual               # [m, n] - 累加的基础值
)
# 结果：out = residual + x @ y.T（与旧版本等价）
```

### 二、K-grouped 权重梯度计算

#### 旧版本代码

```python
# 多个不同 k 维度的批次
k_sizes = [4096, 4224, 3968, 4096]  # 4 个批次
num_groups = len(k_sizes)
m, n = 7168, 4096

# 构造输入（拼接格式）
x_flat = torch.randn((m * sum(k_sizes),), device='cuda', dtype=torch.bfloat16)
y_flat = torch.randn((n * sum(k_sizes),), device='cuda', dtype=torch.bfloat16)

# 量化并准备 scaling factors
x_fp8_flat, x_scales = quantize_k_grouped(x_flat, m, k_sizes)
y_fp8_flat, y_scales = quantize_k_grouped(y_flat, n, k_sizes)

# 执行 K-grouped 权重梯度计算
out = torch.zeros((num_groups, m, n), device='cuda', dtype=torch.float)
deep_gemm.k_grouped_wgrad_gemm_fp8_fp8_fp32_nt(
    lhs=(x_fp8_flat, x_scales),  # 拼接后的数据
    rhs=(y_fp8_flat, y_scales),
    out=out,
    batch_sizes=k_sizes
)
```

#### 新版本代码

```python
# 新版本格式：需要 [sum_k, m] 和 [sum_k, n] 的布局
k_sizes = [4096, 4224, 3968, 4096]
sum_k = sum(k_sizes)
m, n = 7168, 4096

# 构造输入（按 [sum_k, m/n] 格式）
a_fp8 = torch.randn((sum_k, m), device='cuda', dtype=torch.float8_e4m3fn)
b_fp8 = torch.randn((sum_k, n), device='cuda', dtype=torch.float8_e4m3fn)

# 准备 scaling factors
a_scales = ...  # 需要按 K-grouped 格式准备
b_scales = ...

# 🔴 关键：必须提供累加基础值 c
c = torch.zeros((len(k_sizes), m, n), device='cuda', dtype=torch.float)
out = torch.empty((len(k_sizes), m, n), device='cuda', dtype=torch.float)

# K-grouped GEMM（仅支持 SM100）
ks_tensor = torch.tensor(k_sizes, dtype=torch.int, device='cuda')
deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
    a=(a_fp8, a_scales),     # [sum_k, m]
    b=(b_fp8, b_scales),     # [sum_k, n]
    d=out,                   # [num_groups, m, n]
    ks=k_sizes,              # List[int]
    ks_tensor=ks_tensor,     # torch.Tensor
    c=c,                     # 必需！
    recipe=(1, 1, 128)       # 固定配方
)
```

### 三、关键差异总结

| 特性 | 旧版本 | 新版本 |
|------|--------|--------|
| **API 名称** | `wgrad_gemm_fp8_fp8_fp32_nt` | `fp8_gemm_tn` |
| **输入布局** | A: [m,k], B: [n,k] | A: [k,m], B: [k,n] |
| **需要转置** | ❌ 不需要 | ✅ 需要转置输入 |
| **Scaling Factor (SM90)** | FP32，TMA-aligned | FP32，TMA-aligned |
| **Scaling Factor (SM100)** | ❌ 不支持 | UE8M0 packed (int) |
| **累加参数** | `out`（原地修改） | `c`（显式参数） |
| **K-grouped API** | `k_grouped_wgrad_gemm_fp8_fp8_fp32_nt` | `k_grouped_fp8_gemm_tn_contiguous` |
| **K-grouped 架构** | SM90/SM100 | 仅 SM100 |
| **K-grouped `c` 参数** | 可选 | ✅ 必需 |

### 四、推荐做法

**如果你需要继续使用旧 API**，最简单的方式是：

```bash
# 回退到 API 删除前的版本
cd /Users/jyxc-dz-0100697/cailun/codes/opensource/mlsys/deepseek-ai/DeepGEMM
git checkout 04278f6
pip install -e .
```

**如果你想迁移到新版本**，建议：
1. 查看 `tests/test_core.py` 中的新测试用例
2. 参考 `tests/generators.py` 了解数据准备方式
3. 使用 `deep_gemm.transform_sf_into_required_layout` 处理 scaling factors

需要我帮你编写完整的迁移代码示例吗？或者你想了解更多关于 UE8M0 格式转换的细节？