# 1.2 Layout / Scaling Factor（5/6）：`deep_gemm/utils/layout.py`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 5 项  
> **源码**：[`deep_gemm/utils/layout.py`](../../../deep_gemm/utils/layout.py)（22 行，**无业务逻辑**）  
> **C++ 绑定**：[`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp) `register_apis`  
> **前置**：[09-apis-layout.md §9](./09-apis-layout.md#9-python-绑定register_apis)、[10-smxx-layout-jit.md](./10-smxx-layout-jit.md)（`get_*` 的实现）

---

## 1. 这个文件做什么？

[`layout.py`](../../../deep_gemm/utils/layout.py) 是 **PyTorch 扩展 `_C` 的 re-export 层**：把 layout 相关的 C++ API 挂到 `deep_gemm.utils` 命名空间，供测试、generator 和上层脚本调用。

**它不包含**：

- SF transform 决策树（在 C++ [`apis/layout.hpp`](../../../csrc/apis/layout.hpp)）
- layout JIT kernel（在 [`smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp)）
- 纯 Python 的 `align` / `ceil_div`（在 [`deep_gemm/utils/math.py`](../../../deep_gemm/utils/math.py)）

完整源码：

```1:22:deep_gemm/utils/layout.py
try:
    from .._C import (
        get_tma_aligned_size,
        get_mn_major_tma_aligned_tensor,
        get_mn_major_tma_aligned_packed_ue8m0_tensor,
        get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor
    )
except ImportError:
    # Expected behavior for CUDA runtime version before 12.1
    pass

# Valid for all CUDA versions
from .._C import (
    set_mk_alignment_for_contiguous_layout,
    get_mk_alignment_for_contiguous_layout,
    get_theoretical_mk_alignment_for_contiguous_layout,
)

# Some alias
get_m_alignment_for_contiguous_layout = get_mk_alignment_for_contiguous_layout
get_k_alignment_for_contiguous_layout = get_mk_alignment_for_contiguous_layout
```

---

## 2. 符号如何到达 Python 用户？

```text
csrc/apis/layout.hpp::register_apis(m)
  → pybind 注册到扩展模块 deep_gemm._C
       ↓
deep_gemm/utils/layout.py  from .._C import ...
       ↓
deep_gemm/utils/__init__.py  from .layout import *
       ↓
deep_gemm/__init__.py        from .utils import *
       ↓
import deep_gemm             deep_gemm.get_tma_aligned_size(...)
                             deep_gemm.utils.get_tma_aligned_size(...)  # 等价
```

| 导入路径 | 能拿到什么 |
|----------|------------|
| `import deep_gemm` | `utils` 星号导出 + 顶层 GEMM 等（见 [`__init__.py`](../../../deep_gemm/__init__.py)） |
| `from deep_gemm.utils import get_tma_aligned_size` | 与上相同 |
| `from deep_gemm._C import get_tma_aligned_size` | 直接绑 C++，**跳过** `layout.py`（[`legacy/`](../../../deep_gemm/legacy/) 里常见） |

**不在 `layout.py` 里的 layout API**：

| 符号 | 暴露位置 |
|------|----------|
| `transform_sf_into_required_layout` | 仅 [`deep_gemm/__init__.py`](../../../deep_gemm/__init__.py) try 块（L72），**不经** `utils/layout.py` |
| `transform_sf_pair_into_required_layout` | **未** 注册 Python（仅 C++ GEMM dispatch 内部） |
| `transform_k_grouped_sf_into_required_layout` | **未** 注册 Python（K-grouped GEMM C++ 路径内部） |

GEMM 入口在 C++ 里自动 transform SF；Python 侧若只想 **单独测 layout kernel**，用本篇的 `get_mn_major_tma_aligned_*`。

---

## 3. 两段 import 与 CUDA 门控

C++ 编译宏（[`compatibility.hpp`](../../../csrc/utils/compatibility.hpp)）：

```cpp
#define DG_TENSORMAP_COMPATIBLE (CUDA_VERSION >= 12010)  // cuTensorMapEncodeTiled ≥ 12.1
```

| import 块 | 符号 | C++ 门控 | CUDA &lt; 12.1 时 |
|-----------|------|----------|-------------------|
| **第一段** try/except | `get_tma_aligned_size`、`get_mn_major_*`、`get_k_grouped_*` | `#if DG_TENSORMAP_COMPATIBLE` | **不注册** → `ImportError` → 静默跳过 |
| **第二段** | `set/get_mk_alignment_*`、`get_theoretical_mk_*` | **始终**注册 | 正常可用 |

因此：

- **旧 CUDA**：仍可调 **m-grouped 对齐旋钮**（heuristics），但 **不能** 在 Python 里单独跑 TMA layout transform。
- **CUDA ≥ 12.1 + TMA 构建**：两段符号齐全（与 [`tests/test_layout.py`](../../../tests/test_layout.py) 假设一致）。

Python 注释 *「Expected behavior for CUDA runtime version before 12.1」* 与 C++ `DG_TENSORMAP_COMPATIBLE` 一致；若整包 `_C` import 失败（无 GPU 扩展），第一段同样会缺符号。

---

## 4. 导出符号详解

### 4.1 SF / TMA layout（第一段，需 TMA）

| Python API | C++ 实现 | 作用 |
|------------|----------|------|
| `get_tma_aligned_size(x, element_size)` | [`math.hpp`](../../../csrc/utils/math.hpp) | `align(x, 16 // element_size)` — TMA 要求 **16B** 对齐的元素个数 |
| `get_mn_major_tma_aligned_tensor(sf)` | [`smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) | FP32 SF → MN-major + TMA stride；内部 JIT `transpose_fp32` |
| `get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)` | 同上 | FP32 → INT UE8M0 packed + MN-major；见 [11-smxx-layout-kernels.md](./11-smxx-layout-kernels.md) |
| `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(sf, ks_tensor, ks, gran_k)` | 同上 | K-grouped 2D SF `(Σ sf_k, mn)` → packed INT；`ks` 为 Python `list[int]` |

**`get_tma_aligned_size` 示例**（与 [08 §6.2](./08-utils-layout.md#62-tma_stride_check--true) 一致）：

```python
from deep_gemm.utils import get_tma_aligned_size

# align(mn, 16 // element_size)；FP32 / packed INT 的 element_size 均为 4
get_tma_aligned_size(4097, 4)  # → 4100
```

**单独测 transpose / pack**（绕过 `transform_sf_into_required_layout`）：

```python
import deep_gemm

fp32_sf = ...  # shape (mn, sf_k) or (G, mn, sf_k), float32, CUDA
t = deep_gemm.get_mn_major_tma_aligned_tensor(fp32_sf)
packed = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(fp32_sf)
```

行为与 [10 §4](./10-smxx-layout-jit.md#4-四个-host-入口) 完全一致；[`test_layout.py`](../../../tests/test_layout.py) 即这样测。

**K-grouped**（参数顺序与 pybind 一致）：

```python
packed = deep_gemm.get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(
    fp32_sf,      # 2D (sf_k_total, mn), contiguous
    ks_tensor,    # int32 CUDA tensor, shape (num_groups,)
    ks,           # list of original K per group
    gran_k,       # 32 or 128
)
```

C++ 侧由 [`transform_k_grouped_sf_into_required_layout`](../../../csrc/apis/layout.hpp) 在 K-grouped GEMM 里调用同一函数；Python 仅 re-export，**无**高层 `k_grouped_transform_sf` 包装。

---

### 4.2 M/K 对齐旋钮（第二段，与 SF layout **无关**）

| Python API | C++ 存储 | 作用 |
|------------|----------|------|
| `set_mk_alignment_for_contiguous_layout(v)` | `HeuristicsRuntime::mk_alignment_for_contiguous_layout` | 设置 **m-grouped contiguous** 每组 M（及 K-grouped 相关测试里 K）的对齐粒度 |
| `get_mk_alignment_for_contiguous_layout()` | 同上 | 读取当前值，**默认 128** |
| `get_theoretical_mk_alignment_for_contiguous_layout(expected_m=None)` | 静态方法 | SM100：按 UMMA 推导最小 `block_m`（240 递减至 32）；SM90：**固定 128** |

实现见 [`heuristics/runtime.hpp`](../../../csrc/jit_kernels/heuristics/runtime.hpp) 与 [03-heuristics-runtime.md §4–§5](./03-heuristics-runtime.md#4-mk_alignment_for_contiguous_layout)。

**消费点**（heuristics，不是 layout transform）：

- SM90 m-grouped：`block_m_candidates = { get_mk_alignment...() }`（[06 §block_m](./06-heuristics-sm90.md)）
- SM100 m-grouped：`block_m = get_mk_alignment...()`（[07 §4.2](./07-heuristics-sm100.md)）
- README：MoE contiguous 每 expert 段 M 须对齐到此值

**别名**（L19–21）：

```python
get_m_alignment_for_contiguous_layout  # == get_mk_alignment...
get_k_alignment_for_contiguous_layout  # == get_mk_alignment...
```

DeepGEMM 里 **M 与 K 共用同一旋钮**（historical naming）；勿与 SF 的 `gran_k`、TMA `tma_aligned_mn` 混淆。

---

## 5. 两类 API 对照（易混）

| | SF / TMA `get_*` | `mk_alignment_*` |
|--|------------------|------------------|
| **解决** | Scaling factor **内存 layout**（MN-major、UE8M0 pack） | **GEMM tile / grouped 分段** 对齐 |
| **典型调用者** | `test_layout.py`、手动 SF 预处理 | `test_fp8_fp4.py`、`generators.py`、MoE 脚本 |
| **C++ 模块** | `smxx_layout.hpp` + JIT | `heuristics/runtime.hpp` |
| **CUDA 门控** | 需 `DG_TENSORMAP_COMPATIBLE` | 无 |
| **与 GEMM 关系** | dispatch 内 `transform_sf_*` 也会调同一 C++ 函数 | heuristics 选 `block_m` / 约束 expert 边界 |

```text
用户 FP32 SF
  ├─ gemm 路径: C++ transform_sf_into_required_layout → get_mn_major_*  （不经 layout.py 决策）
  └─ 测试/调试: Python get_mn_major_*  （layout.py re-export）

MoE token 拼接
  └─ set_mk_alignment_for_contiguous_layout → heuristics block_m  （与 SF stride 无关）
```

---

## 6. 与 `transform_sf_into_required_layout` 的分工

[`transform_sf_into_required_layout`](../../../csrc/apis/layout.hpp) 在 **`deep_gemm/__init__.py`** 导出，**不在** `layout.py`：

| 能力 | `transform_sf_into_required_layout` | `layout.py` 的 `get_*` |
|------|-------------------------------------|-------------------------|
| 按 arch + recipe 分支 | ✓ | ✗（调用方自己保证输入合法） |
| `check_sf_layout` | ✓ transform 前 | ✗ |
| SM100 `gran_mn>1` broadcast | ✓ | ✗（需调用方先 broadcast） |
| 单独测 JIT kernel | 间接 | ✓ 直接 |

生产路径：**GEMM API 内部**已 transform；`layout.py` 符号主要用于 **单测、benchmark、调试 stride**。

---

## 7. 仓库中的用法

| 文件 | 使用的 `layout.py` 符号 |
|------|-------------------------|
| [`tests/test_layout.py`](../../../tests/test_layout.py) | 四个 `get_*`（经 `deep_gemm.utils`） |
| [`tests/generators.py`](../../../tests/generators.py) | `set/get_mk_alignment_*`（枚举 SF / grouped case 前设置对齐） |
| [`tests/test_fp8_fp4.py`](../../../tests/test_fp8_fp4.py) | `get_theoretical_mk_*` + `set_mk_*` |
| [`tests/test_bf16.py`](../../../tests/test_bf16.py) | 同上 |
| [`tests/test_mega_moe.py`](../../../tests/test_mega_moe.py) | `get_theoretical_mk_*` |
| [`deep_gemm/legacy/*`](../../../deep_gemm/legacy/) | 直接 `from .._C import get_mk_alignment_*` |

[`generators.enumerate_sf_layout`](../../../tests/generators.py) 在 SM100 上对 `gran_k` 调用 `set_mk_alignment_for_contiguous_layout(gran_k)`，使 m-grouped 对齐与 SF gran 一致，**便于** contiguous layout 测试与 heuristics 假设一致（见 L212、L221）。

---

## 8. 常见错误与排查

| 现象 | 原因 |
|------|------|
| `AttributeError: get_mn_major_tma_aligned_tensor` | CUDA &lt; 12.1 或构建未开 TMA；第一段 import 被 except 掉 |
| `get_mk_alignment` 可用但 `get_tma_aligned_size` 不可用 | 同上，符合设计 |
| 以为 `layout.py` 会 transform SF | 需调 `deep_gemm.transform_sf_into_required_layout` 或 GEMM 入口 |
| `get_m_alignment` 与 `get_k_alignment` 返回值不同 | 不应发生；二者是同一对象的别名 |
| packed SF stride 校验失败 | 用 `get_tma_aligned_size(mn, 4)` 算期望 `stride(-1)`，见 [08 §6.2](./08-utils-layout.md#62-tma_stride_check--true) |

---

## 9. 建议动手

```bash
python -m pytest tests/test_layout.py -v
```

```python
import deep_gemm
import torch

# 1) TMA 对齐（Host 算术，实现在 C++ math.hpp）
print(deep_gemm.get_tma_aligned_size(4097, 4))  # → 4100

# 2) mk 对齐旋钮（与 SF layout 无关；始终可用）
print(deep_gemm.get_mk_alignment_for_contiguous_layout())
v = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout(512)
deep_gemm.set_mk_alignment_for_contiguous_layout(v)

# 3) 单独 layout transform（需 CUDA ≥ 12.1 + GPU；否则无此符号）
sf = torch.randn(4096, 128, device='cuda', dtype=torch.float32)
out = deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)
print(out.shape, out.stride())
```

---

## 10. 自检

- [ ] 能说明 `layout.py` **只有 re-export**，逻辑全在 C++
- [ ] 能区分 **TMA `get_*`** 与 **`mk_alignment_*`** 的职责
- [ ] 知道 TMA 符号受 **`DG_TENSORMAP_COMPATIBLE`（CUDA ≥ 12.1）** 门控
- [ ] 知道 `transform_sf_into_required_layout` **不在** `layout.py`，而在顶层 `deep_gemm`
- [ ] 能说出 `get_tma_aligned_size` 与 `check_sf_layout(..., tma_stride_check=True)` 的关系
- [ ] 知道 `get_m_alignment_*` / `get_k_alignment_*` 是 **同一旋钮的别名**

---

## 11. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| 10 | [10-smxx-layout-jit.md](./10-smxx-layout-jit.md) | `smxx_layout.hpp` |
| 11 | [11-smxx-layout-kernels.md](./11-smxx-layout-kernels.md) | `smxx_layout.cuh` |
| **12**（本篇） | `12-utils-layout-py.md` | `deep_gemm/utils/layout.py` + `apis/layout.hpp` 绑定 |
| **13**（本篇） | `13-test-layout.md` | `tests/test_layout.py` |
