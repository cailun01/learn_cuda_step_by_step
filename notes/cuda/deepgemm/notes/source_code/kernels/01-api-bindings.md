# 01 — API 绑定总览（pybind `_C` + Python 包）

> **C++ 入口**：[`csrc/python_api.cpp`](../../../csrc/python_api.cpp) → 扩展模块 `deep_gemm._C`  
> **Python 入口**：[`deep_gemm/__init__.py`](../../../deep_gemm/__init__.py)  
> **版本**：`deep_gemm.__version__`（当前 `2.5.0`）

---

## 1. 两条链路

```text
csrc/apis/*.hpp  register_apis(m)
        │
        ▼
PYBIND11_MODULE(_C, m)     ← python_api.cpp
        │
        ▼
deep_gemm._C               ← pybind 模块（全集）
        │
        ├─ __init__.py 显式 from ._C import …  →  deep_gemm 顶层
        ├─ utils/layout.py  from .._C import …  →  deep_gemm.utils
        └─ mega/__init__.py 调用部分 _C API
```

| 层级 | 谁定义 | 谁消费 |
|------|--------|--------|
| **C++ 注册名** | 各 `apis/*.hpp` 的 `m.def` / `m.attr` | `import deep_gemm._C` |
| **Python 公开名** | `__init__.py` 的 import 列表 | `import deep_gemm` |

下文 **§2** 列出 `_C` 的完整注册表；**§3 起** 按功能说明语义，并标注是否在 `__init__.py` 顶层导出。

**import 副作用**（`__init__.py` 末尾）：

```python
_C.init(library_root, cuda_home)  # runtime::register_apis → JIT 静态路径
```

---

## 2. `python_api.cpp`：`_C` 模块如何注册

### 2.1 模块入口

```17:28:csrc/python_api.cpp
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepGEMM C++ library";

    // TODO: make SM80 incompatible issues raise errors
    deep_gemm::attention::register_apis(m);
    deep_gemm::einsum::register_apis(m);
    deep_gemm::hyperconnection::register_apis(m);
    deep_gemm::gemm::register_apis(m);
    deep_gemm::layout::register_apis(m);
    deep_gemm::mega::register_apis(m);
    deep_gemm::runtime::register_apis(m);
}
```

| 项 | 说明 |
|----|------|
| 宏 `TORCH_EXTENSION_NAME` | 构建时设为 `_C`，对应 `deep_gemm._C` |
| `m.doc()` | 模块文档字符串 |
| **无** 统一 `register_apis` | 每个子域在自己的 `.hpp` 里实现 `register_apis(pybind11::module_&)` |
| 注册顺序 | attention → einsum → hyperconnection → gemm → layout → mega → **runtime 最后** |

顺序只影响 pybind 内部符号表插入顺序，**无**运行时依赖；runtime 放最后仅是代码组织习惯（`init` 与全局单例配置）。

### 2.2 条件编译门控

多数 kernel 注册包在宏里（[`csrc/utils/compatibility.hpp`](../../../csrc/utils/compatibility.hpp)）：

| 宏 | 条件 | 影响 |
|----|------|------|
| `DG_FP8_COMPATIBLE` | PyTorch ≥ 2.1 | FP8/FP4 GEMM、Attention、Einsum、HC 等 |
| `DG_TENSORMAP_COMPATIBLE` | CUDA ≥ 12.1 | TMA / JIT kernel、BF16 GEMM、layout 张量工具、Mega MoE |

**始终注册**（无上述宏包裹）：`runtime.hpp` 全部 API；`layout.hpp` 中 mk_alignment 三个；`gemm.hpp` 中 **cuBLASLt** 四个。

因此 `CUDA < 12.1` 时 `__init__.py` 大块 `from ._C import` 会失败，与文档 §3 门控一致。

### 2.3 `m.def` 与 `m.attr`

| 方式 | 用途 | 示例 |
|------|------|------|
| `m.def(name, &fn, ...)` | 绑定 C++ 函数 | `fp8_fp4_gemm_nt` |
| `m.attr(alias) = m.attr(real)` | Python 侧别名，**不复制**实现 | `fp8_gemm_nt` → `fp8_fp4_gemm_nt` |

别名仅在 [`gemm.hpp`](../../../csrc/apis/gemm.hpp) `register_apis` 末尾（`DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE` 块内）。

### 2.4 分文件注册清单（`_C` 全集）

#### `deep_gemm::attention` — [`csrc/apis/attention.hpp`](../../../csrc/apis/attention.hpp)

**门控**：`#if DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE`

| Python 名 | 类型 | 功能摘要 |
|-----------|------|----------|
| `fp8_gemm_nt_skip_head_mid` | def | 按 head 分段跳过的 FP8 GEMM |
| `fp8_fp4_mqa_logits` | def | 非 paged MQA indexer logits |
| `get_paged_mqa_logits_metadata` | def | paged 调度元数据 |
| `fp8_fp4_paged_mqa_logits` | def | paged MQA logits |
| `fp8_mqa_logits` | def | legacy（内部转 FP32 SF） |
| `fp8_paged_mqa_logits` | def | legacy paged |

#### `deep_gemm::einsum` — [`csrc/apis/einsum.hpp`](../../../csrc/apis/einsum.hpp)

**门控**：`DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE`

| Python 名 | 功能摘要 |
|-----------|----------|
| `einsum` | 受限 Einstein 求和（可 `use_cublaslt`） |
| `fp8_einsum` | FP8 + SF 版 BMM |

#### `deep_gemm::hyperconnection` — [`csrc/apis/hyperconnection.hpp`](../../../csrc/apis/hyperconnection.hpp)

**门控**：同上

| Python 名 | 功能摘要 |
|-----------|----------|
| `tf32_hc_prenorm_gemm` | TF32 HyperConnection pre-norm GEMM |

#### `deep_gemm::gemm` — [`csrc/apis/gemm.hpp`](../../../csrc/apis/gemm.hpp)

**块 A** — `DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE`：

| Python 名 | 类型 | 功能摘要 |
|-----------|------|----------|
| `fp8_fp4_gemm_nt` / `nn` / `tn` / `tt` | def | 稠密 FP8×FP4 GEMM |
| `m_grouped_fp8_fp4_gemm_nt_contiguous` | def | M 分组 contiguous |
| `m_grouped_fp8_fp4_gemm_nn_contiguous` | def | NN contiguous |
| `m_grouped_fp8_fp4_gemm_nt_masked` | def | M 分组 masked |
| `k_grouped_fp8_gemm_tn_contiguous` | def | K 分组 TN |
| `k_grouped_fp8_gemm_nt_contiguous` | def | K 分组 NT |
| `fp8_gemm_nt` / `nn` / `tn` / `tt` | **attr** | → 对应 `fp8_fp4_gemm_*` |
| `m_grouped_fp8_gemm_nt_contiguous` 等 3 个 | **attr** | → 对应 `m_grouped_fp8_fp4_*` |

**块 B** — `#if DG_TENSORMAP_COMPATIBLE`（BF16）：

| Python 名 | 功能摘要 |
|-----------|----------|
| `bf16_gemm_nt` / `nn` / `tn` / `tt` | BF16 稠密 GEMM |
| `m_grouped_bf16_gemm_nt_contiguous` / `nn_contiguous` / `nt_masked` | BF16 M 分组 |
| `k_grouped_bf16_gemm_tn_contiguous` | BF16 K 分组 |

**块 C** — 无门控（始终）：

| Python 名 | 功能摘要 |
|-----------|----------|
| `cublaslt_gemm_nt` / `nn` / `tn` / `tt` | cuBLASLt 回退路径 |

#### `deep_gemm::layout` — [`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp)

**块 A** — `DG_TENSORMAP_COMPATIBLE`：

| Python 名 | 功能摘要 |
|-----------|----------|
| `transform_sf_into_required_layout` | SF → 架构所需布局 |
| `get_tma_aligned_size` | TMA 对齐尺寸 |
| `get_mn_major_tma_aligned_tensor` | 分配 MN-major 对齐张量 |
| `get_mn_major_tma_aligned_packed_ue8m0_tensor` | + UE8M0 打包 |
| `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor` | K-grouped SF 打包 |

**块 B** — 始终：

| Python 名 | 功能摘要 |
|-----------|----------|
| `set_mk_alignment_for_contiguous_layout` | heuristics 连续布局 M/K 对齐 |
| `get_mk_alignment_for_contiguous_layout` | 读取 |
| `get_theoretical_mk_alignment_for_contiguous_layout` | 理论最小对齐（可选 `expected_m`） |

#### `deep_gemm::mega` — [`csrc/apis/mega.hpp`](../../../csrc/apis/mega.hpp)

**门控**：`DG_TENSORMAP_COMPATIBLE`

| Python 名 | 功能摘要 |
|-----------|----------|
| `get_token_alignment_for_mega_moe` | Mega MoE token 对齐 |
| `get_symm_buffer_size_for_mega_moe` | 对称 buffer 字节数 + slice 工厂 |
| `fp8_fp4_mega_moe` | 融合 EP + 双线性 + SwiGLU 主 kernel |

#### `deep_gemm::runtime` — [`csrc/apis/runtime.hpp`](../../../csrc/apis/runtime.hpp)

**无门控**（始终注册）：

| Python 名 | 转发目标 | 功能摘要 |
|-----------|----------|----------|
| `set_num_sms` / `get_num_sms` | `device_runtime` | 逻辑 SM 数 |
| `set_tc_util` / `get_tc_util` | `device_runtime` | TC 利用率 % |
| `set_pdl` / `get_pdl` | `device_runtime` | PDL 开关 |
| `set_ignore_compile_dims` | `heuristics_runtime` | 禁止 JIT 静态化 M/N/K |
| `set_block_size_multiple_of` | `heuristics_runtime` | block 枚举步长（int 或 tuple） |
| `init` | `Compiler` / `KernelRuntime` / `IncludeParser` | JIT 路径初始化（`DG_TENSORMAP_COMPATIBLE` 时有效） |

### 2.5 `_C` 符号数统计（约）

| 子模块 | `m.def` | `m.attr` | 合计（约） |
|--------|---------|----------|------------|
| attention | 6 | 0 | 6 |
| einsum | 2 | 0 | 2 |
| hyperconnection | 1 | 0 | 1 |
| gemm | 22 | 7 | 29 |
| layout | 8 | 0 | 8 |
| mega | 3 | 0 | 3 |
| runtime | 9 | 0 | 9 |
| **总计** | **51** | **7** | **58** |

（FP8+TMA 全开时；低配构建下 gemm/attention 等块整块不存在，符号更少。）

### 2.6 与 `__init__.py` 的对应关系

| `_C` 注册域 | `__init__.py` 顶层 import |
|-------------|---------------------------|
| runtime（旋钮部分） | ✅ L17–26 |
| gemm cuBLASLt | ✅ L28–32 |
| gemm FP8/BF16/grouped + attention + einsum + HC + layout.transform | ✅ L34–73（try 块） |
| layout mk_alignment + TMA 工具 | ❌ → `utils/layout.py` |
| mega 三个 C API | ❌ → `mega/__init__.py` 包装 |
| runtime `init` | ❌ → `__init__.py` 直接 `_C.init(...)` |

---

## 3. Python 包暴露方式

```text
import deep_gemm
    ├─ 顶层 re-export（__init__.py）
    ├─ deep_gemm.utils（from .utils import *）
    ├─ deep_gemm.mega（Python 封装）
    └─ deep_gemm.testing / deep_gemm.legacy（子模块）
```

| 层级 | 典型符号 |
|------|----------|
| **顶层** | `fp8_gemm_nt`, `set_num_sms` |
| **utils** | `align`, `set_mk_alignment_for_contiguous_layout` |
| **仅 _C** | `init`, `get_tma_aligned_size` |

---

## 4. 命名约定（GEMM 族）

统一语义：**`D = C + A @ B`**（`c` 可选；`k==0` 时 copy/zero）。

后缀 **`nt` / `nn` / `tn` / `tt`**：A、B 相对 NT 主路径的转置组合（SM90 以 NT 为主，SM100 四布局均支持）。

FP8 算子 `a`、`b` 多为 **`(tensor, scaling_factor)`**；SM90 SF 常为 FP32，SM100 常为 packed UE8M0（`torch.int`）。

---

## 5. 运行时与 Heuristics

见 §2.4 `runtime` + `layout`（mk_alignment）。详解：[02-apis-runtime.md](../scaffolding/02-apis-runtime.md)、[03-heuristics-runtime.md](../scaffolding/03-heuristics-runtime.md)。

---

## 6. cuBLASLt GEMM

`cublaslt_gemm_{nt,nn,tn,tt}` — 始终注册，基线/回退。

---

## 7. 稠密 FP8×FP4 / FP8 GEMM

`fp8_fp4_gemm_*` + attr 别名 `fp8_gemm_*`。参数：`recipe*`、`compiled_dims`、`disable_ue8m0_cast` 等。

---

## 8. Grouped GEMM

- **M 分组**：`m_grouped_fp8_fp4_gemm_*` / `m_grouped_bf16_gemm_*`（contiguous / masked）
- **K 分组**：`k_grouped_fp8_gemm_*` / `k_grouped_bf16_gemm_tn_contiguous`

---

## 9. BF16 稠密 GEMM

`bf16_gemm_{nt,nn,tn,tt}` — `DG_TENSORMAP_COMPATIBLE`。

---

## 10. Einsum / Attention / HyperConnection

与 §2.4 三张表一致；语义见原 README § Interfaces 与 `tests/test_attention.py`。

---

## 11. Layout 工具

`transform_sf_*` 在顶层；TMA 对齐四个仅在 `utils` / `_C`。

---

## 12. Mega MoE

Python：`SymmBuffer`、`get_symm_buffer_for_mega_moe`、`transform_weights_for_mega_moe`、`fp8_fp4_mega_moe`。  
C++ 注册见 §2.4 mega（SM100）。

---

## 13. 遗留别名（Python 层）

`fp8_m_grouped_gemm_nt_masked`、`bf16_m_grouped_gemm_nt_masked` — `__init__.py` 赋值，**非** `_C` 的 `m.attr`。

---

## 14. `deep_gemm.utils`

纯 Python：`math`（量化 cast）、`layout`（§2.4 layout 块 B + 块 A 再导出）、`dist`（`init_dist`、`uneven_all_gather`）。

---

## 15. 子模块

- **testing**：bench / numeric，非生产依赖  
- **legacy**：A100 Triton，可能废弃  

---

## 16. 按用途速查

| 场景 | API |
|------|-----|
| 标准 FP8 GEMM | `fp8_gemm_nt` |
| MoE contiguous | `m_grouped_fp8_gemm_nt_contiguous` |
| MoE masked 解码 | `m_grouped_fp8_gemm_nt_masked` |
| Indexer | `fp8_fp4_mqa_logits` |
| 多卡融合 MoE | `fp8_fp4_mega_moe` |
| 查 `_C` 是否注册 | 本文 §2.4 |

---

## 17. 自检

- [ ] 能画出 `python_api.cpp` → 七个 `register_apis` 的调用链
- [ ] 能说明 `DG_FP8_COMPATIBLE` / `DG_TENSORMAP_COMPATIBLE` 各挡住哪些 API
- [ ] 能区分 `m.def` 与 `m.attr` 别名（gemm 块内 7 个）
- [ ] 能说明 `_C` 全集 vs `__init__.py` 顶层 import 的差异
- [ ] 知道 `init` 在 runtime 注册、由 `__init__.py` 自动调用

---

## 18. 相关阅读

- [`README.md`](../../../README.md) § Interfaces  
- [`tests/test_fp8_fp4.py`](../../../tests/test_fp8_fp4.py)  

- [../scaffolding/02-apis-runtime.md](../scaffolding/02-apis-runtime.md)
