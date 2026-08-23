# 第 1 阶段：脚手架（JIT / Runtime / Layout）

**时长**：Week 1 后半 ~ 3 天  
**目标**：理解所有 kernel 共用的 Host 侧基础设施；能追踪一次完整的 `generate → build → launch` 流程。

> **CUTLASS/CuTe**：本阶段 Host 代码为主。只需掌握 `Major` 与「DeepGEMM SF layout」的区别，见 [00-cutlass-cute-primer.md §3–§5](./00-cutlass-cute-primer.md)。TMA descriptor 细节可延后到第 2 阶段。

---

## 1.1 Runtime & Heuristics（Day 1，3h）

### 阅读顺序

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `csrc/jit/device_runtime.hpp` | `get_arch_major()`、`num_sms`/`tc_util`/`pdl`、cuBLASLt handle + 32MB workspace |
| 2 | `csrc/apis/runtime.hpp` | Python 暴露：`set_num_sms`、`set_tc_util`、`set_pdl`、`_C.init()` |
| 3 | `csrc/jit_kernels/heuristics/runtime.hpp` | `ignore_compile_dims`、`block_*_multiple_of`、`mk_alignment_for_contiguous_layout` |
| 4 | `csrc/jit_kernels/heuristics/config.hpp` | `GemmDesc`, `GemmConfig`, `Layout`, `PipelineConfig`, `LaunchConfig` |
| 5 | `csrc/jit_kernels/heuristics/common.hpp` | `get_best_config<ArchSpec>(GemmDesc)` — **统一入口** |
| 6 | `csrc/jit_kernels/heuristics/sm90.hpp` | `SM90ArchSpec::get_layout_candidates()`、cluster≤2、1D2D block_n≤192 |
| 7 | `csrc/jit_kernels/heuristics/sm100.hpp` | `swap_ab` 枚举、UTCCP SF 对齐、m-grouped 固定 block |

### 关键概念

| 概念 | 说明 |
|------|------|
| **GemmDesc** | 问题描述：M,N,K, major, num_groups, kernel_type 等 |
| **GemmConfig** | Heuristics 输出：block_m/n/k, num_stages, cluster, swizzle 等 |
| **编译常量** | Config 值在 JIT `generate_impl` 中写入 template 参数，编译期固定 |
| **ArchSpec** | SM90/SM100 各自 layout 候选集与约束 |

### 动手

```bash
export DG_PRINT_CONFIGS=1
python -c "import torch; import deep_gemm; ..."  # 或跑 test_fp8_fp4 观察 config 打印
```

### 自检

- [ ] 能说明 heuristics 的输入（GemmDesc）和输出（GemmConfig）
- [ ] 能说明 `DeviceRuntime` 与 `HeuristicsRuntime` 的分工
- [ ] 知道 cuBLASLt handle 在 `device_runtime.hpp`，被 `smxx_cublaslt.hpp` 使用

### CuTe/CUTLASS 注意事项（Runtime / Heuristics）

- `heuristics/config.hpp` 里的 `Layout` 是 **DeepGEMM 的 tile 配置**（block_m/n/k），**不是** CuTe 的 `(shape, stride)` Layout 类型。
- `GemmDesc` 中的 `major_a/major_b` 使用 `cute::UMMA::Major`，与 heuristics 选 block 是正交概念。
- 读 `sm90.hpp` / `sm100.hpp` 时若看到 CuTe 头文件 include，只需关心 **ArchSpec 的约束数值**（如 block_n 上限、swap_ab），不必推导 CuTe 模板。

**源码导读**：[scaffolding/README.md](../source_code/scaffolding/README.md)（§1.1 对应 `01`–`07`）。

---

## 1.2 Layout / Scaling Factor（Day 2，3h）

### 阅读顺序

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | [`csrc/utils/layout.hpp`](../../csrc/utils/layout.hpp) — 导读 [08-utils-layout.md](../source_code/scaffolding/08-utils-layout.md) | `get_default_recipe`、`check_sf_layout`、`fp8_requires_k_major` |
| 2 | [`csrc/apis/layout.hpp`](../../csrc/apis/layout.hpp) — 导读 [09-apis-layout.md](../source_code/scaffolding/09-apis-layout.md) | `transform_sf_into_required_layout`、`transform_sf_pair_into_required_layout` |
| 3 | [`csrc/jit_kernels/impls/smxx_layout.hpp`](../../csrc/jit_kernels/impls/smxx_layout.hpp) — 导读 [10-smxx-layout-jit.md](../source_code/scaffolding/10-smxx-layout-jit.md) | layout 变换的 JIT wrapper |
| 4 | [`deep_gemm/include/deep_gemm/impls/smxx_layout.cuh`](../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh) — 导读 [11-smxx-layout-kernels.md](../source_code/scaffolding/11-smxx-layout-kernels.md) | `transpose_fp32`、`transpose_and_pack_fp32_into_ue8m0`、`pack_fp32_into_ue8m0` |
| 5 | [`deep_gemm/utils/layout.py`](../../deep_gemm/utils/layout.py) — 导读 [12-utils-layout-py.md](../source_code/scaffolding/12-utils-layout-py.md) | Python 侧 TMA/UE8M0 工具 re-export |
| 6 | [`tests/test_layout.py`](../../tests/test_layout.py) — 导读 [13-test-layout.md](../source_code/scaffolding/13-test-layout.md) | 验证 layout 正确性 |

### Transform 规则摘要（`layout.hpp`）

| 条件 | 操作 |
|------|------|
| SM90 + FP32 + `(1,128)` gran | TMA MN-major transpose |
| SM90 + FP32 + `(128,128)` gran | 原样（1D2D SFB 2D 块） |
| SM100 + FP32 SF | pack 为 INT **UE8M0** |
| SM100 + INT + `(1, gran_k)` | 校验 TMA/UTCCP 对齐 |

### 动手

```bash
python -m pytest tests/test_layout.py -v
```

### 自检

- [ ] 能解释：为何 SM90 dispatch 前 SF 是 float，SM100 是 int
- [ ] 能解释 legacy recipe `(1,128,128)` 与 1D2D 的关系
- [ ] 知道 layout kernel 本身也走 JIT（`smxx_layout.hpp`）

### CuTe/CUTLASS 注意事项（Layout）

- **DeepGEMM SF layout**（recipe、UE8M0、TMA 对齐）是库内核心概念，与 CuTe Layout 代数 **无关**；见 [primer §3](./00-cutlass-cute-primer.md#3-两个layout-不要混淆)。
- `transform_sf_into_required_layout` 做的是 **tensor 重排/pack**，不是 CuTe 的 `logical_divide` 等操作。
- SM100 的 UE8M0 pack 在 `smxx_layout.cuh` 实现；这里会出现少量 `CUTLASS_DEVICE`，按普通 CUDA kernel 读即可。

---

## 1.3 JIT 编译流程（Day 3，3–4h）

### 阅读顺序

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `csrc/jit/compiler.hpp` | `Compiler` 基类、`NVCCCompiler`（默认）、`NVRTCCompiler`（`DG_JIT_USE_NVRTC=1`）、`build(name, code)` |
| 2 | `csrc/jit/cache.hpp` | 内存 `KernelRuntimeCache` |
| 3 | `csrc/jit/include_parser.hpp` | 递归 hash `#include <deep_gemm/*>` → cache key 一部分 |
| 4 | `csrc/jit/kernel_runtime.hpp` | `KernelRuntime` 加载 CUBIN；`LaunchRuntime::launch()` |
| 5 | `csrc/jit/handle.hpp` | CUBIN symbol 加载 |
| 6 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp` | L285–287：**完整示例** generate/build/launch |

### JIT 三步流程

```
1. *Runtime::generate(args)
   └─ generate_impl() 生成 #include + template instantiation 源码
   └─ include_parser->get_hash_value(code) 嵌入依赖头文件哈希

2. compiler->build(name, code)
   └─ cache key: name + signature + flags + code + include hash
   └─ 磁盘: $HOME/.deep_gemm/cache/kernel.{name}.{hash}/
   └─ NVCC 编译 → kernel.cubin

3. LaunchRuntime::launch(runtime, args)
   └─ construct_launch_config → launch_impl()
```

### 动手

```bash
export DG_JIT_DEBUG=1
export DG_JIT_CACHE_DIR=/tmp/deep_gemm_cache
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q
ls /tmp/deep_gemm_cache/cache/   # 查看生成的 .cu / .cubin
```

### 博客

| 文件 | 章节 |
|------|------|
| `notes/blog/15.md` | §2.1 JIT 即时编译设计 |
| `notes/blog/19.md` | §2 device 准备、get_best_config |

### 自检

- [ ] 能说明 cache key 包含哪些部分
- [ ] 能在缓存目录找到生成的 `.cu` 并识别编译常量（BLOCK_M 等）
- [ ] 能说明 `LaunchRuntime` 与 `*Runtime::generate` 的关系

**源码导读**：[14-jit-compiler.md](../source_code/scaffolding/14-jit-compiler.md) → `17-jit-end-to-end-sm90-fp8-gemm.md`（共 4 篇）

### CuTe/CUTLASS 注意事项（JIT）

- JIT wrapper（如 `sm90_fp8_gemm_1d2d.hpp`）里会出现 `make_tma_a_desc`、`cute::UMMA::Major`——这是 **Host 侧** 为 kernel 准备 TMA 描述符；**第一遍只记「传了哪些 M/N/K/block 参数」**，不必进 CuTe 查 descriptor 构造（见 [primer §2.2](./00-cutlass-cute-primer.md#22-来自-cute中等但范围固定)、[§4 第 4 条](./00-cutlass-cute-primer.md#primer-4-4)）。
- 生成的 `.cu` 里 `#include <cute/...>` 是 NVCC 编译所需；读 **生成代码中的 BLOCK_M 等常量** 比读 CuTe 头更有学习价值。
- `include_parser` 会 hash `deep_gemm/*` 头文件；cutlass/cute  symlink 不参与 DeepGEMM 头 hash 逻辑的主路径。

---

## 阶段总结

完成本阶段后，你应能：

1. 独立追踪任意 kernel 从 `gemm.hpp` dispatch 到 `compiler->build` 的路径
2. 解释 Layout transform 如何决定 SM90/SM100 分叉
3. 使用 `DG_JIT_DEBUG` 和缓存目录辅助阅读

**下一阶段**：[03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md)
