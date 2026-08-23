# DeepGEMM 架构说明

本文档基于源码梳理 DeepGEMM 的整体架构，并对 `README.md` 中初版架构图的错误与遗漏做了修正。

## 架构总览

DeepGEMM 是一个统一的、高性能 Tensor Core 内核库，覆盖 LLM 中的 GEMM（FP8/FP4/BF16）、融合 MoE（Mega MoE）、MQA scoring（Lightning Indexer）、HyperConnection（HC）等计算原语。所有 CUDA kernel **不在安装期编译**，而是通过轻量 JIT 模块在运行时编译。

**编译模型**：安装时只编译 Pybind 扩展 `deep_gemm._C`（`csrc/python_api.cpp`）；CUDA kernel 源码位于 `deep_gemm/include/deep_gemm/`，由 JIT 在运行时编译并缓存。

```mermaid
graph TD
    A["DeepGEMM Python API<br/>(__init__.py, mega/, legacy/, utils/)"]
    B["Pybind 扩展 _C<br/>(csrc/python_api.cpp)"]
    C["C++ API Layer<br/>(attention, gemm, einsum, hyperconnection,<br/>layout, mega, runtime)"]

    A --> B --> C

    C --> D["JIT Compilation & Kernel Runtime<br/>(Compiler, Cache, Include Parser,<br/>Loader, Launcher)"]
    C <--> E["Heuristics & Device Runtime<br/>(SM90/SM100 Arch Configs, Mega MoE Heuristics)"]
    D <--> E

    C --> F["cuBLASLt Fallback<br/>(smxx_cublaslt)"]

    A --> G["Legacy Triton Kernels<br/>(A100/SM80, BF16 Grouped/Fused GEMM)"]
    H["TileLang Ops (Benchmark Only)<br/>(third-party/tilelang_ops/)"] -.-> A

    D --> I["JIT CUDA Kernels<br/>(FP8/FP4/BF16 GEMM, Grouped GEMM,<br/>MQA, Einsum, Layout, HC, Mega MoE)"]

    I --> J["NVIDIA GPU<br/>(SM90, SM100)"]
    F --> J
    G --> J
    E --> J
```

---

## 顶层目录结构

```
DeepGEMM/
├── deep_gemm/              # Python 包 + CUDA 头文件 (JIT kernel 源码)
│   ├── __init__.py         # 主 Python API 入口
│   ├── mega/               # Mega MoE Python 封装
│   ├── legacy/             # A100 Triton 遗留内核
│   ├── testing/            # 基准/数值测试工具
│   ├── utils/              # layout/math/dist 工具
│   └── include/deep_gemm/  # JIT 编译的 CUDA/C++ 内核头文件
├── csrc/                   # C++/Pybind 扩展
│   ├── python_api.cpp      # Pybind 模块 _C 入口
│   ├── apis/               # C++ API 层 (7 个头文件)
│   ├── jit/                # JIT 编译/缓存/加载/启动
│   ├── jit_kernels/        # JIT wrapper + heuristics
│   ├── indexing/           # 仅供 CMake/IDE 解析 JIT CUDA 头文件，不参与真实运行时编译
│   └── utils/              # C++ 工具
├── third-party/
│   ├── cutlass/            # CUTLASS/CuTe (Git submodule)
│   ├── fmt/                # {fmt} 格式化库
│   └── tilelang_ops/       # TileLang SwiGLU+FP8 量化 (benchmark 用)
├── tests/                  # 集成测试
├── scripts/                # generate_pyi, benchmark 脚本
├── setup.py / develop.sh / install.sh
├── CMakeLists.txt          # IDE 索引，非实际编译路径
└── notes/                  # 文档/博客 (非运行时组件)
```

---

## Python API

**主入口**：`deep_gemm/__init__.py`

| 类别 | 来源 | 主要符号 |
|------|------|----------|
| Runtime 配置 | `_C` via `runtime.hpp` | `set_num_sms`, `get_num_sms`, `set_tc_util`, `get_tc_util`, `set_pdl`, `get_pdl`, `set_ignore_compile_dims`, `set_block_size_multiple_of` |
| cuBLASLt GEMM | `_C` via `gemm.hpp` | `cublaslt_gemm_{nt,nn,tn,tt}` |
| FP8/FP4 GEMM | `_C` | `fp8_fp4_gemm_*`, `m_grouped_fp8_fp4_gemm_*`, `k_grouped_fp8_gemm_*` (+ `fp8_gemm_*` 别名) |
| BF16 GEMM | `_C` | `bf16_gemm_*`, `m_grouped_bf16_gemm_*`, `k_grouped_bf16_gemm_*` |
| Einsum | `_C` | `einsum`, `fp8_einsum` |
| Attention (MQA) | `_C` | `fp8_fp4_mqa_logits`, `fp8_fp4_paged_mqa_logits`, `get_paged_mqa_logits_metadata`, legacy: `fp8_mqa_logits`, `fp8_paged_mqa_logits` |
| Attention 辅助 GEMM | `_C` | `fp8_gemm_nt_skip_head_mid` |
| HyperConnection | `_C` | `tf32_hc_prenorm_gemm` |
| Layout | `_C` | `transform_sf_into_required_layout` (+ 若干 TMA/UE8M0 工具) |
| Mega MoE | `deep_gemm.mega` | `SymmBuffer`, `get_symm_buffer_for_mega_moe`, `transform_weights_for_mega_moe`, `fp8_fp4_mega_moe` |
| Legacy Triton | `deep_gemm.legacy` | A100 BF16 grouped/fused GEMM (可选加载) |
| 工具/测试 | `deep_gemm.utils`, `deep_gemm.testing` | layout/math/dist; bench/numeric |

初始化时调用 `_C.init(library_root, cuda_home)`，传入库根目录和 CUDA home。

---

## C++ API 层

**路径**：`csrc/apis/`

实际有 **7 个模块**（`csrc/python_api.cpp` 注册顺序）：

| 模块 | 文件 | 职责 |
|------|------|------|
| `attention` | `attention.hpp` | MQA logits、paged MQA、clean logits |
| `gemm` | `gemm.hpp` | FP8/FP4/BF16 GEMM、grouped GEMM（MoE 路由）、cuBLASLt fallback |
| `einsum` | `einsum.hpp` | Einsum / batched GEMM |
| `hyperconnection` | `hyperconnection.hpp` | TF32 HC prenorm GEMM |
| `layout` | `layout.hpp` | Scaling factor layout 变换 |
| `mega` | `mega.hpp` | Mega MoE（融合 EP + SwiGLU + 双线性层，**仅 SM100**） |
| `runtime` | `runtime.hpp` | Device 配置、heuristics 参数 |

### MoE 在代码中的真实形态

- **无独立 MoE 模块**
- **Grouped GEMM（MoE 路由）**：`m_grouped_*_gemm_{nt,nn}_contiguous`、`m_grouped_*_gemm_nt_masked`、`k_grouped_*_gemm_*`，均在 `gemm.hpp`
- **Mega MoE（融合 EP+SwiGLU+双线性层）**：独立 `mega` 模块，`fp8_fp4_mega_moe` 仅 **SM100**（`mega.hpp` 中 `arch_major == 10` 分支）

---

## JIT 编译与 Kernel Runtime

| 组件 | 路径 | 职责 |
|------|------|------|
| **Compiler** | `csrc/jit/compiler.hpp` | 基类 `Compiler`；`NVCCCompiler`（默认）；`NVRTCCompiler`（`DG_JIT_USE_NVRTC=1`）；`compiler->build(name, code)` 生成 CUBIN |
| **Cache** | `csrc/jit/cache.hpp` + `compiler.hpp` | 磁盘缓存 `$HOME/.deep_gemm`（`DG_JIT_CACHE_DIR`）；内存 `KernelRuntimeCache` |
| **Include Parser** | `csrc/jit/include_parser.hpp` | 解析 `#include <deep_gemm/*>` 并哈希，用于 cache key |
| **Loader** | `csrc/jit/kernel_runtime.hpp` + `csrc/jit/handle.hpp` | `KernelRuntime` 从 `kernel.cubin` 加载符号 |
| **Launcher** | `csrc/jit/kernel_runtime.hpp` | `LaunchRuntime<Derived>::launch()` → `construct_launch_config()` → `Derived::launch_impl()` |

**典型 JIT 流程**（以 BF16 GEMM 为例）：

1. `csrc/jit_kernels/impls/sm90_bf16_gemm.hpp` 中 `SM90BF16GemmRuntime::generate_impl()` 生成 instantiation 代码
2. `heuristics/sm90.hpp` 或 `sm100.hpp` 选 tile config
3. `compiler->build("sm90_bf16_gemm", code)` 编译并缓存
4. `LaunchRuntime::launch(runtime, args)` 启动 kernel

CUDA 内核源码在 `deep_gemm/include/deep_gemm/impls/*.cuh`，由 JIT wrapper 引用。

---

## Heuristics 与 Device Runtime

| 组件 | 路径 | 内容 |
|------|------|------|
| **Device Runtime** | `csrc/jit/device_runtime.hpp` | `cudaDeviceProp` 缓存；`get_arch_major()`；`num_sms`/`tc_util`/`pdl`；**cuBLASLt handle + 32MB workspace** |
| **Heuristics Runtime** | `csrc/jit_kernels/heuristics/runtime.hpp` | `ignore_compile_dims`、block size 倍数、MK alignment |
| **Arch-Specific Config** | `heuristics/sm90.hpp`, `heuristics/sm100.hpp` | `SM90ArchSpec` / `SM100ArchSpec`：layout candidates, pipeline, launch config |
| **Mega MoE Heuristics** | `heuristics/mega_moe.hpp` | `MegaMoEConfig` 独立启发式 |
| **Common Heuristics** | `heuristics/common.hpp` | `get_best_config<ArchSpec>()` |
| **cuBLASLt 实现** | `csrc/jit_kernels/impls/smxx_cublaslt.hpp` | 被 `gemm.hpp` 和 `einsum.hpp` 调用 |

---

## JIT CUDA Kernel 类别

### JIT Wrapper 层（`csrc/jit_kernels/impls/`）

| 类别 | 文件 | SM90 | SM100 |
|------|------|------|-------|
| **GEMM BF16** | `sm90_bf16_gemm.hpp`, `sm100_bf16_gemm.hpp` | ✅ | ✅ |
| **GEMM FP8 1D1D/1D2D** | `sm90_fp8_gemm_1d1d.hpp`, `sm90_fp8_gemm_1d2d.hpp`, `sm100_fp8_gemm_1d1d.hpp`, `sm100_fp8_fp4_gemm_1d1d.hpp` | ✅ | ✅ |
| **Grouped GEMM (MoE 路由)** | 同上文件内 build 名含 `m_grouped`, `k_grouped` | ✅ | ✅ |
| **MQA** | `smxx_fp8_mqa_logits.hpp`, `smxx_fp8_fp4_mqa_logits.hpp`, `smxx_fp8_paged_mqa_logits.hpp`, `smxx_fp8_fp4_paged_mqa_logits.hpp` | ✅ | ✅ (+ FP4 variants) |
| **HC** | `sm90_tf32_hc_prenorm_gemm.hpp`, `sm100_tf32_hc_prenorm_gemm.hpp` | ✅ | ✅ |
| **Einsum/BMM** | `sm90_bmk_bnk_mn.hpp`, `sm100_bmk_bnk_mn.hpp` | ✅ | ✅ |
| **Layout** | `smxx_layout.hpp` | arch-agnostic | |
| **Clean Logits** | `smxx_clean_logits.hpp` | arch-agnostic | |
| **Mega MoE** | `sm100_fp8_fp4_mega_moe.hpp` | ❌ | ✅ only |
| **cuBLASLt fallback** | `smxx_cublaslt.hpp` | ✅ | ✅ |

### CUDA 实现层支撑模块（`deep_gemm/include/deep_gemm/`）

- `scheduler/` — gemm, paged_mqa_logits, mega_moe
- `epilogue/` — transform, sm100_store_cd
- `mma/sm90.cuh`, `mma/sm100.cuh`
- `layout/mega_moe.cuh`, `layout/sym_buffer.cuh`
- `comm/barrier.cuh`
- `ptx/` — tma, wgmma, tcgen05 等

---

## Legacy Triton Kernels

**路径**：`deep_gemm/legacy/`

| 文件 | 内容 |
|------|------|
| `m_grouped_gemm.py` | `m_grouped_bf16_gemm_{nt,nn}_contiguous_tl` |
| `a_fused_m_grouped_gemm.py` | A-side fused M-grouped BF16 |
| `a_fused_k_grouped_gemm.py` | A-side fused K-grouped BF16 |
| `b_fused_k_grouped_gemm.py` | B-side fused K-grouped BF16 |
| `tune_options.py` | autotune configs（**仅 A100/SM80**） |

**要点**：

- 目标平台是 **A100 (SM80)**，非 SM90/SM100 主路径
- `__init__.py` 标注 "Legacy Triton kernels for A100"，加载失败时仅 print warning
- 注释说未来可能 rewrite 为 TileLang（`legacy/__init__.py`）

---

## TileLang 集成

**路径**：`third-party/tilelang_ops/`

| 文件 | 内容 |
|------|------|
| `swiglu_apply_weight_to_fp8.py` | `@tilelang.jit` 的 `_swiglu_apply_weight_to_fp8_tl`；输出 FP8 + scaling factor |
| `utils.py` | `get_sf_and_inv`, `get_sf_shape` |
| `__init__.py` | 仅 export `swiglu_apply_weight_to_fp8` |

**要点**：

- TileLang **不在** `deep_gemm/__init__.py` 主路径中 import
- 仅在 `tests/test_mega_moe.py` 中作为 **baseline benchmark** 动态加载
- 生产路径中 SwiGLU 已 **融合进 CUDA Mega MoE kernel**：`deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`

TileLang 是 **第三方 benchmark 参考实现**，非核心运行时依赖。

---

## 支持的 GPU 架构

**官方支持**（`README.md`）：

- **SM90** (Hopper, H800 等)：CUDA ≥ 12.3
- **SM100** (Blackwell 等)：CUDA ≥ 12.9

**检测逻辑**（`csrc/jit/device_runtime.hpp`）：

- `get_arch_major()` → `cudaDeviceProp.major`（9 或 10）
- SM100 特殊处理：`major==10 && minor!=1` → `"100a"` / `"100f"`

**dispatch 模式**：几乎所有 kernel 按 `arch_major == 9` vs `10` 分支；不支持则 `DG_HOST_UNREACHABLE`。

**非官方/遗留**：

- Legacy Triton → **A100/SM80**
- `python_api.cpp` TODO: "make SM80 incompatible issues raise errors"

---

## 其他重要组件

| 组件 | 说明 |
|------|------|
| **Pybind 绑定 `_C`** | `setup.py` 编译 `csrc/python_api.cpp` → `deep_gemm._C` |
| **CUTLASS/CuTe 依赖** | `third-party/cutlass/`；`develop.sh` symlink 到 `deep_gemm/include/` |
| **`{fmt}` 库** | `third-party/fmt/`；compiler 格式化用 |
| **`mega` Python 子包** | `deep_gemm/mega/__init__.py`；对称内存 + PyTorch distributed |
| **Testing 框架** | `deep_gemm/testing/`；`tests/test_*.py` |
| **CI/CD** | `.github/workflows/build.yml`, `publish.yml` |
| **脚本工具** | `scripts/generate_pyi.py`, `run_ncu_mega_moe.sh` |
| **IDE 索引 stub** | `csrc/indexing/main.cu`, `CMakeLists.txt` |
| **NVRTC 可选编译器** | `DG_JIT_USE_NVRTC` |
| **Prebuilt wheels** | `setup.py` 从 GitHub releases 下载 |
| **FP8+FP4 混精度** | `fp8_fp4_*` API；`MmaKind::MXFP8FP4` |
| **Paged MQA metadata kernel** | `get_paged_mqa_logits_metadata` |
| **Distributed utils** | `deep_gemm/utils/dist.py` |

---

## 初版架构图问题对照

初版架构图见 `README.md`，以下为对照源码发现的问题。

### 错误

| 问题 | 初版图 | 实际情况 |
|------|--------|----------|
| C++ 模块划分 | Attention, GEMM, **MoE**, Einsum, HC, Layout | 7 模块，**无独立 MoE**；MoE 分散在 `gemm`（grouped GEMM）+ `mega`（Mega MoE）；缺 `mega`、`runtime` |
| 命名 | **MxA** | 应为 **MQA** (Multi-Query Attention) logits |
| TileLang 定位 | C++ API 生产路径 (`B → F`) | 仅 `third-party/tilelang_ops/` benchmark 基线，SwiGLU 生产实现在 Mega MoE CUDA kernel |
| Triton 平台 | 未标注 | 仅 **A100/SM80**，非 SM90/SM100 主路径 |

### 遗漏

| 遗漏项 | 说明 |
|--------|------|
| Pybind `_C` 层 | Python 与 C++ header 之间的绑定层 |
| Einsum / Layout / Clean Logits | JIT kernel 类别 |
| FP4 | SM100 上的 FP4 MQA / Paged MQA / Mega MoE |
| cuBLASLt fallback | 非 JIT CUDA 的 GEMM 后端 |
| Mega MoE 架构限制 | 仅 SM100 |
| CUTLASS/CuTe、{fmt} | 第三方依赖 |
| `deep_gemm/mega/` Python 子包 | 对称内存、权重变换 |

### 连线关系问题

| 初版连线 | 问题 |
|---------|------|
| `B → F` (TileLang) | TileLang 不经过 C++ API，也不是生产路径 |
| `D → H` (Runtime → GPU) | Runtime/Heuristics 本身不直接跑 kernel；cuBLASLt 才是 runtime 侧直接触 GPU 的路径 |
| cuBLASLt 只在 D 里 | cuBLASLt 同时出现在 Python API（`cublaslt_gemm_*`）和 `gemm.hpp` / `einsum.hpp` |
| `C → G` 单向 | JIT 和 Heuristics 双向交互是对的，但 G 还应包含 **cuBLASLt fallback** 作为并列后端 |

---

## 修正摘要

1. C++ 层写 **7 模块**，不是 6；**无独立 MoE**，改为 **gemm (grouped) + mega**
2. **MxA** → **MQA** (Multi-Query Attention)
3. TileLang 是 **benchmark 基线**，SwiGLU 生产实现在 **Mega MoE CUDA kernel**
4. Mega MoE **仅 SM100**
5. 补充 **Einsum、Layout、FP4、cuBLASLt fallback、Pybind `_C`、CUTLASS/fmt、testing**
6. Legacy Triton 标注 **A100/SM80**
