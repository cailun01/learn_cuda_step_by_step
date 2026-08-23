# 第 0 阶段源码导读：全局视角

对应学习计划：[notes/plan/01-phase0-global.md](../../plan/01-phase0-global.md)

**时长**：半天 ~ 1 天  
**目标**：建立 DeepGEMM 分层模型，定位 arch dispatch 分叉点，知道测试如何区分 SM90/SM100。

> **前置**：无 CUTLASS/CuTe 基础请先读 [00-cutlass-cute-primer.md](../../plan/00-cutlass-cute-primer.md) §1–§4。本阶段 **不需要** 理解 TMA/WGMMA。

---

## 阅读顺序

| 天 | 文档 | 计划章节 | 核心源码 |
|----|------|----------|----------|
| 0.1 | [01-arch-birdview.md](./01-arch-birdview.md) | Day 0.1 架构鸟瞰 | `architecture.md`、`__init__.py`、`python_api.cpp`、`README.md` |
| 0.2 | [02-dispatch-fork.md](./02-dispatch-fork.md) | Day 0.2 Dispatch 分叉 | `gemm.hpp`、`layout.hpp`、`generators.py` |
| 0.3 | [03-blog-supplement.md](./03-blog-supplement.md) | Day 0.3 博客补充（可选） | `notes/blog/6.md`、`notes/blog/7.md` |

---

## 延伸阅读（本阶段不必通读）

| 文档 | 用途 |
|------|------|
| [../arch/architecture.md](../arch/architecture.md) | 修正版全局架构（Day 0.1 主读） |
| [../kernels/01-api-bindings.md](../kernels/01-api-bindings.md) | `_C` 注册表与 `__init__.py` 对照 |
| [../utils/lazy-init.md](../utils/lazy-init.md) | `_C.init` 与 `LazyInit` 单例 |
| [../scaffolding/](../scaffolding/) | 第 1 阶段脚手架（完成 Phase 0 后进入） |

---

## 阶段完成标准

- [ ] 能画出：Python → `_C` → apis → JIT → `.cuh` → GPU
- [ ] 能列出 7 个 C++ API 模块名（**无独立 MoE**）
- [ ] 知道 CUTLASS/CuTe 是基础设施，不是主阅读路径
- [ ] 能解释 SM90/SM100 dispatch 条件（`arch_major` + SF dtype + `gran_n`）
- [ ] 能说明 Layout transform 发生在 dispatch **之前**
- [ ] 能对照 `tests/generators.py` 说明测试如何区分 SM90/SM100

**下一阶段**：[notes/plan/02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) → [../scaffolding/README.md](../scaffolding/README.md)
