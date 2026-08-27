# Kernels 源码导读

## SM90 BF16 GEMM（建议先于 FP8 读）

与 fast.cu 骨架最接近的 DeepGEMM kernel。先把控制流走通，再进下面的 FP8 1D2D。

| 篇 | 文档 | 源码 |
|----|------|------|
| 08 | [08-sm90-bf16-gemm-flow.md](./08-sm90-bf16-gemm-flow.md) | 正式版 `sm90_bf16_gemm.cuh` 整体流程 |
| — | [learn_sm90_bf16_gemm/kernel-flow.md](../learn_sm90_bf16_gemm/kernel-flow.md) | 学习版 `kernel.cuh` 控制流（可跑：`make && ./sm90_bf16_gemm_learn`） |

对照：[deep_gemm_sm90_bf16_vs_fast_cu.md](../../../deep_gemm_sm90_bf16_vs_fast_cu.md)

---

## 横切背景（01–03）

| 篇 | 文档 | 说明 |
|----|------|------|
| 01 | [01-api-bindings.md](./01-api-bindings.md) | `python_api.cpp` 注册的 `_C` API + `deep_gemm` 包暴露方式 |
| 02 | [02-major-k-mn-vs-row-column-major.md](./02-major-k-mn-vs-row-column-major.md) | K/MN major 与 row/column-major、TMA |
| 03 | [03-cute-umma.md](./03-cute-umma.md) | `cute::UMMA`、SM100 `tcgen05.mma`（Blackwell 背景） |

---

## Phase 2：SM90 FP8 GEMM（04+）

对应 [03-phase2-fp8-sm90.md](../../plan/03-phase2-fp8-sm90.md)

| 篇 | 文档 | 计划章节 | 源码 |
|----|------|----------|------|
| 04 | [04-sm90-fp8-2.1-api-to-jit-wrapper.md](./04-sm90-fp8-2.1-api-to-jit-wrapper.md) | §2.1 API → JIT Wrapper | `sm90_fp8_gemm_1d{1,2}d.hpp` |
| 05 | [05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md) | §2.2 1D2D `.cuh` 逐段导读 | `sm90_fp8_gemm_1d2d.cuh` |
| 05a | [05a-sm90-fp8-gemm-principles.md](./05a-sm90-fp8-gemm-principles.md) | §2.2 原则小结 + Hopper Tuning Guide 对照 | `sm90_fp8_gemm_1d2d.cuh` |
| 05b | [05b-sm90-fp8-1d2d-line-by-line.md](./05b-sm90-fp8-1d2d-line-by-line.md) | §2.2 `.cuh` **逐行**导读 | `sm90_fp8_gemm_1d2d.cuh` |
| 05c | [05c-sm90-fp8-1d2d-cutlass-cute-usage.md](./05c-sm90-fp8-1d2d-cutlass-cute-usage.md) | §2.2 API 用法小结（含 math/utils/sched） | `sm90_fp8_gemm_1d2d.cuh` |
| 06 | —（导读未写；计划见 [plan/03 §2.3](../../plan/03-phase2-fp8-sm90.md)） | §2.3 Grouped GEMM | `scheduler/gemm.cuh` + grouped Host（m-grouped→1D2D；k-grouped→1D1D） |
| 07 | —（导读未写；计划见 [plan/03 §2.4](../../plan/03-phase2-fp8-sm90.md)） | §2.4 1D1D / wgrad | `sm90_fp8_gemm_1d1d.cuh` |

**前置**：Phase 0–1（[phase0/](../phase0/)、[scaffolding/](../scaffolding/)）

---

## 源码锚点

- C++ 注册：[`csrc/python_api.cpp`](../../../csrc/python_api.cpp)
- Python 包：[`deep_gemm/__init__.py`](../../../deep_gemm/__init__.py)
- SM90 JIT Host：[`csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp`](../../../csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp)
- SM90 JIT Device：[`deep_gemm/include/deep_gemm/impls/`](../../../deep_gemm/include/deep_gemm/impls/)
