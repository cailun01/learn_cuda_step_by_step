# Phase 1 源码导读：Runtime & Heuristics

对应学习计划：[notes/plan/02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1。

## 阅读顺序

| 篇 | 文档 | 源码 |
|----|------|------|
| 1 | [01-device-runtime.md](./01-device-runtime.md) | `csrc/jit/device_runtime.hpp` |
| 2 | [02-apis-runtime.md](./02-apis-runtime.md) | `csrc/apis/runtime.hpp` |
| 3 | [03-heuristics-runtime.md](./03-heuristics-runtime.md) | `csrc/jit_kernels/heuristics/runtime.hpp` |
| 4 | [04-heuristics-config.md](./04-heuristics-config.md) | `csrc/jit_kernels/heuristics/config.hpp` |
| 4a | [04a-swap-ab.md](./04a-swap-ab.md) | `Layout::swap_ab`（SwapAB 优化专题，与 04 互链） |
| 5 | [05-heuristics-common.md](./05-heuristics-common.md) | `csrc/jit_kernels/heuristics/common.hpp` |
| 6 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `csrc/jit_kernels/heuristics/sm90.hpp` |
| 7 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `csrc/jit_kernels/heuristics/sm100.hpp` |
| 7a | [07a-utccp.md](./07a-utccp.md) | UTCCP / SF 搬运（SM100 专题，与 07 互链） |
| 7b | [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md) | SM100 硬件约束 ↔ PTX/CUTLASS 原文摘录 |

## 关键概念（速查）

- **GemmDesc**：问题描述（M,N,K, major, groups, kernel_type…）
- **GemmConfig**：Heuristics 输出（block_m/n/k, stages, cluster, swizzle…）
- **编译常量**：Config 在 JIT `generate_impl` 里写成 template 参数
- **get_best_config**：heuristics 统一入口；见 [05-heuristics-common.md](./05-heuristics-common.md)
- **ArchSpec**：SM90 / SM100 各自的 layout 候选与硬约束
- **swap_ab**：SM100 小 M / m-grouped 优化；见 [04a-swap-ab.md](./04a-swap-ab.md)
- **UTCCP**：SM100 block-scaled SF 的 SMEM→TMEM 拷贝；见 [07a-utccp.md](./07a-utccp.md)
- **SM100 硬件出处**：PTX/CUTLASS 原文对照；见 [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md)

## CuTe 注意

`heuristics/config.hpp` 里的 `Layout` 是 DeepGEMM 的 **tile 配置**，不是 CuTe 的 `(shape, stride)` Layout。`GemmDesc` 里的 `major_a/b` 才是 `cute::UMMA::Major`。

---

## 阅读顺序（§1.2 Layout / Scaling Factor）

对应 [02-phase1-scaffolding.md §1.2](../../plan/02-phase1-scaffolding.md#12-layout--scaling-factorday-2-3h)。

| 篇 | 文档 | 源码 |
|----|------|------|
| 8 | [08-utils-layout.md](./08-utils-layout.md) | `csrc/utils/layout.hpp` |
| 9 | [09-apis-layout.md](./09-apis-layout.md) | `csrc/apis/layout.hpp` |
| 9a | [09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md) | TMA `CUtensorMap` / `cuTensorMapEncodeTiled` 专题 |
| 10 | [10-smxx-layout-jit.md](./10-smxx-layout-jit.md) | `jit_kernels/impls/smxx_layout.hpp`（Host JIT） |
| 11 | [11-smxx-layout-kernels.md](./11-smxx-layout-kernels.md) | `deep_gemm/impls/smxx_layout.cuh`（Device kernel 精读） |
| 12 | [12-utils-layout-py.md](./12-utils-layout-py.md) | `deep_gemm/utils/layout.py`（Python re-export） |
| 13 | [13-test-layout.md](./13-test-layout.md) | `tests/test_layout.py` |

---

## 阅读顺序（§1.3 JIT 编译流程）

对应 [02-phase1-scaffolding.md §1.3](../../plan/02-phase1-scaffolding.md#13-jit-编译流程day-3-34h)。

| 篇 | 文档 | 源码 |
|----|------|------|
| 14 | [14-jit-compiler.md](./14-jit-compiler.md) | `csrc/jit/compiler.hpp` |
| 15 | [15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md) | `cache.hpp`、`include_parser.hpp` |
| 16 | [16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md) | `kernel_runtime.hpp`、`handle.hpp` |
| 17 | [17-jit-end-to-end-sm90-fp8-gemm.md](./17-jit-end-to-end-sm90-fp8-gemm.md) | `sm90_fp8_gemm_1d2d.hpp`（generate/build/launch 完整示例） |

**关键概念（§1.3 速查）**

- **cache key**：`name` + `signature` + `flags` + `code`（含 include hash 与模板参数）
- **两级缓存**：磁盘目录 + 进程内 `KernelRuntimeCache`
- **LaunchRuntime**：`generate`（拼源码）→ `compiler->build` → `launch`（`launch_impl` 传参）
- **编译期 vs 运行期**：`BLOCK_*` 写入 cubin；`tensor_map_*`、`m/n/k` 在 launch 传入

Phase 1 完结后进入 [03-phase2-fp8-sm90.md](../../plan/03-phase2-fp8-sm90.md)。
