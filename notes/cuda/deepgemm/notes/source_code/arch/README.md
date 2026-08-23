# 架构文档

## 主文档

**[architecture.md](./architecture.md)** — 基于源码梳理的 DeepGEMM 全局架构（修正了 README 初版架构图的遗漏与错误）。

涵盖：编译模型、7 个 C++ API 模块、JIT 流程、Heuristics、kernel 类别、Legacy Triton / TileLang 定位、SM90/SM100 dispatch。

## 与学习计划的关系

| 阶段 | 用法 |
|------|------|
| Phase 0 Day 0.1 | 架构鸟瞰主读材料 → [../phase0/01-arch-birdview.md](../phase0/01-arch-birdview.md) |
| Phase 1+ | 作全局参考，按需回看 |

> 学习计划入口现指向本路径（`notes/source_code/arch/architecture.md`）。

## 初版架构图（仅供参考）

以下为早期外部文档摘录，**有多处与源码不符**；以 `architecture.md` 修正版为准。

```mermaid
graph TD
    A["DeepGEMM Python API"] --> B["DeepGEMM C++ API Layer<br/>(Attention, GEMM, MoE, Einsum, HC, Layout)"]

    B --> C["JIT Compilation & Kernel Runtime<br/>(Compiler, Cache, Loader, Launcher)"]
    B <--> D["Runtime & Heuristics System<br/>(Device Mgmt, cuBLASLt, Arch-Specific Configs)"]
    C <--> D

    B --> E["Legacy Triton Kernels<br/>(BF16 Grouped/Fused GEMM)"]
    B --> F["TileLang Integration<br/>(SwiGLU, FP8 Quantization)"]

    C --> G["Optimized C++/CUDA Kernels<br/>(JIT-Compiled: GEMM, MoE, MxA, HC)"]

    G --> H["NVIDIA GPU Hardware<br/>(SM90, SM100)"]
    D --> H
    E --> H
    F --> H
```

已知问题：无独立 MoE 模块、缺 `mega`/`runtime`、MxA→MQA、TileLang 非生产路径等 — 详见 `architecture.md` §初版架构图问题对照。
