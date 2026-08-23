# Day 0.1 — 架构鸟瞰

> 对应 [01-phase0-global.md §Day 0.1](../../plan/01-phase0-global.md#day-01--架构鸟瞰2h)  
> **预计**：2h

---

## 1. 阅读任务

| 顺序 | 文件 | 关注点 | 预计 |
|------|------|--------|------|
| 1 | [../arch/architecture.md](../arch/architecture.md) | 整体分层、7 个 C++ 模块、JIT 流程 | 30min |
| 2 | [`deep_gemm/__init__.py`](../../../deep_gemm/__init__.py) | Python 暴露了哪些 API；`_C.init()` 时机 | 20min |
| 3 | [`csrc/python_api.cpp`](../../../csrc/python_api.cpp) | 7 模块注册顺序 | 10min |
| 4 | [`README.md`](../../../README.md) L1–50 | 编译模型：安装只编 `_C`，kernel 运行时 JIT | 15min |

> 架构主文档路径为 **`notes/source_code/arch/architecture.md`**（已按源码修订，比 README 初版图更准确）。

---

## 2. 编译模型（README + architecture）

DeepGEMM 的核心设计：**安装期不编译 CUDA kernel**。

```text
pip install / ./develop.sh
    └─ setup.py 只编译 csrc/python_api.cpp → deep_gemm._C（Pybind 扩展）

首次调用 fp8_gemm_nt / bf16_gemm_nt / …
    └─ JIT：generate 源码 → NVCC 编译 → 磁盘缓存 CUBIN → launch
    └─ kernel 源码在 deep_gemm/include/deep_gemm/impls/*.cuh
```

| 阶段 | 编译什么 | 不编译什么 |
|------|----------|------------|
| 安装 | `deep_gemm._C`（仅 `csrc/python_api.cpp`） | 所有 `.cuh` kernel（**留待运行时 JIT**） |
| 运行时 | 按 heuristics 选出的模板参数实例化 → `kernel.cubin` | — |
| IDE 索引 | `csrc/indexing/main.cu`（CMake 专用） | 不参与真实 JIT |

### 2.1 `.cuh` 何时编译？

安装期不编译的 `.cuh`，**不是永远不用编译**——它们会在**首次调用对应 API**（或首次遇到某种模板配置）时，由 JIT 管线现场编译。

```text
用户调用 fp8_gemm_nt / bf16_gemm_nt / transform_sf_…
    ↓
1. generate_impl()   JIT wrapper 拼出一段 .cu 源码
                     （#include <deep_gemm/impls/xxx.cuh> + 模板实例化参数）
    ↓
2. compiler->build() NVCC 编译 → kernel.cubin
    ↓
3. LaunchRuntime::launch()  加载 cubin 并启动 kernel
```

`.cuh` 是放在 `deep_gemm/include/deep_gemm/impls/` 下的**头文件模板实现**；安装时只拷贝/symlink 源码，不生成 cubin。`setup.py` 的编译源文件只有：

```35:35:setup.py
sources = ['csrc/python_api.cpp']
```

以 SM90 FP8 1D2D 为例，JIT wrapper 在运行时生成的源码会 `#include` 对应 `.cuh` 并填入 `BLOCK_M` 等编译常量：

```34:36:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>
```

**缓存**：不是每次调用都编译。`compiler->build` 按 cache key（kernel 名 + 模板参数 + include hash 等）查磁盘缓存（默认 `~/.deep_gemm/cache/`，可用 `DG_JIT_CACHE_DIR` 覆盖）；命中则直接加载已有 `.cubin`。只有 `BLOCK_M/N/K`、major、grouped 模式等变化，或头文件更新导致 hash 变化时，才会重新编译。

**例外**：`csrc/indexing/main.cu` 仅供 CMake/CLion 做 CUDA 头文件索引，**不参与**上述运行时 JIT 路径。

`develop.sh` 额外做 symlink：把 `third-party/cutlass` 链到 `deep_gemm/include/`，供 JIT 时 NVCC 找到 CuTe 头文件。

---

## 3. 统一调用链

```text
Python API          deep_gemm/__init__.py
    ↓
Pybind _C           csrc/python_api.cpp
    ↓
C++ API             csrc/apis/*.hpp  （7 个头文件）
    ↓
Layout / 校验       csrc/utils/layout.hpp、csrc/apis/layout.hpp
    ↓
Arch dispatch       gemm.hpp 等按 arch_major 分支
    ↓
Heuristics          csrc/jit_kernels/heuristics/sm{90,100}.hpp
    ↓
JIT                 csrc/jit/compiler.hpp → cache → kernel_runtime.hpp
    ↓
CUDA Kernel         deep_gemm/include/deep_gemm/impls/*.cuh
    ↓
GPU                 SM90 / SM100
```

Heuristics 与 JIT **双向交互**：heuristics 选 `BLOCK_M/N/K` 等编译常量，JIT wrapper 的 `generate_impl()` 把它们写进模板实例化源码。

---

## 4. 七个 C++ API 模块

[`python_api.cpp`](../../../csrc/python_api.cpp) 注册顺序：

```17:27:csrc/python_api.cpp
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

| 模块 | 文件 | 职责 |
|------|------|------|
| `attention` | `attention.hpp` | MQA logits、paged MQA、clean logits |
| `einsum` | `einsum.hpp` | Einsum / batched GEMM |
| `hyperconnection` | `hyperconnection.hpp` | TF32 HC prenorm GEMM |
| `gemm` | `gemm.hpp` | FP8/FP4/BF16 GEMM、**grouped GEMM（MoE 路由）**、cuBLASLt |
| `layout` | `layout.hpp` | Scaling factor layout 变换 |
| `mega` | `mega.hpp` | Mega MoE（**仅 SM100**） |
| `runtime` | `runtime.hpp` | Device 配置、heuristics 参数、`init` |

### MoE 在代码里的真实形态

- **没有** 独立的 `moe` 模块。
- **Grouped GEMM（MoE 路由）**：`m_grouped_*_gemm_*`、`k_grouped_*_gemm_*` 全在 `gemm.hpp`。
- **Mega MoE（融合 EP + SwiGLU + 双线性层）**：`mega.hpp` + `deep_gemm/mega/` Python 子包。

---

## 5. Python 入口：`__init__.py`

### 5.1 三层 import 结构

```text
始终 import
    runtime 旋钮（set_num_sms, set_tc_util, …）
    cuBLASLt 四个 GEMM

try: DG_TENSORMAP_COMPATIBLE（CUDA ≥ 12.1）
    FP8/FP4/BF16 GEMM、Attention、Einsum、HC、transform_sf_*

from .mega import …     # Mega MoE Python 封装
from .utils import *    # layout/math/dist 工具
try: from . import legacy   # A100 Triton，失败仅 warning
```

`CUDA < 12.1` 时大块 kernel import 会 `ImportError` 并被 `pass` 掉——这是预期行为，不是安装失败。

### 5.2 `_C.init()` 时机

模块 **import 末尾** 自动调用，用户无需手动调：

```121:124:deep_gemm/__init__.py
_C.init(
    os.path.dirname(os.path.abspath(__file__)), # Library root directory path
    _find_cuda_home()                           # CUDA home
)
```

| 参数 | 作用 |
|------|------|
| `library_root` | `deep_gemm/` 包目录；JIT 找 `include/deep_gemm/` |
| `cuda_home` | NVCC 路径；`CUDA_HOME` / `which nvcc` 推断 |

`init` 在 `runtime::register_apis` 中注册，初始化 `Compiler`、`KernelRuntime`、`IncludeParser` 等（见 [lazy-init.md](../utils/lazy-init.md)）。

### 5.3 `_C` 全集 vs 顶层 re-export

`_C` 约有 58 个符号（FP8+TMA 全开时）；`__init__.py` 只 re-export 常用子集。  
TMA 对齐工具、`mk_alignment` 等在 `deep_gemm.utils.layout` 再导出。  
完整对照表：[01-api-bindings.md](../kernels/01-api-bindings.md)。

---

## 6. CUTLASS/CuTe 在本阶段的定位

| 事实 | 含义 |
|------|------|
| README 写明借鉴 CUTLASS/CuTe | 底层 TMA descriptor、UMMA Major 等来自 CuTe |
| Host 侧 `gemm.hpp`、`__init__.py` 几乎无 CuTe | Phase 0 可先忽略 |
| 唯一提前接触点 | `layout.hpp` 的 `cute::UMMA::Major::K/MN`（见 Day 0.2） |
| `third-party/cutlass/` 体积极大 | **不要** 通读；按需查 primer |

---

## 7. 自检

- [ ] 能画出：Python → `_C` → apis → JIT → `.cuh` → GPU
- [ ] 能列出 7 个 C++ API 模块名（**无独立 MoE**）
- [ ] 知道安装只编 `_C`；`.cuh` 不预编译，首次调用时 JIT 生成 cubin 并缓存
- [ ] 知道 `_C.init` 在 `import deep_gemm` 时自动执行
- [ ] 知道 CUTLASS/CuTe 是基础设施，不是主阅读路径

---

## 8. 下一步

[02-dispatch-fork.md](./02-dispatch-fork.md) — 精读 `fp8_fp4_gemm_nt` 的 arch dispatch 分叉。
