# DeepGEMM 源码笔记索引

按 [notes/plan/](../plan/) 学习计划组织的源码导读。

---

## 阶段导读

| 阶段 | 目录 | 计划 |
|------|------|------|
| **Phase 0** 全局视角 | [phase0/](./phase0/) | [01-phase0-global.md](../plan/01-phase0-global.md) |
| **Phase 1** 脚手架 | [scaffolding/](./scaffolding/) | [02-phase1-scaffolding.md](../plan/02-phase1-scaffolding.md)（§1.1–1.3 已完成） |
| Phase 2 SM90 FP8 | [kernels/](./kernels/)（1D2D 已有；grouped / 1D1D 待写） | [03-phase2-fp8-sm90.md](../plan/03-phase2-fp8-sm90.md) |
| Phase 3 SM100 | —（待写） | [04-phase3-fp8-sm100.md](../plan/04-phase3-fp8-sm100.md) |
| Phase 4 Mega MoE | —（待写） | [05-phase4-mega-moe.md](../plan/05-phase4-mega-moe.md) |

---

## 横切专题

| 目录 | 内容 |
|------|------|
| [arch/](./arch/) | 全局架构图（修正版） |
| [kernels/](./kernels/) | API 绑定、Major、CuTe UMMA 背景 |
| [utils/](./utils/) | `LazyInit`、JIT 用到的 `system.hpp` 工具 |
| [learn_sm90_bf16_gemm/](./learn_sm90_bf16_gemm/) | `sm90_bf16_gemm.cuh` 钉死配置的可编译学习版（`make && ./sm90_bf16_gemm_learn`） |

---

## 建议阅读路径

```text
plan/00-cutlass-cute-primer.md
    ↓
phase0/  （本阶段：鸟瞰 + dispatch）
    ↓
scaffolding/  （JIT / Runtime / Layout / Heuristics）
    ↓
Phase 2：见 kernels/（04–05c 1D2D 已写；06/07 grouped·1D1D 待补）
```
