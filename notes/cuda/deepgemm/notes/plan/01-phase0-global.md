# 第 0 阶段：全局视角

**时长**：半天 ~ 1 天  
**目标**：建立 DeepGEMM 分层模型，定位 arch dispatch 分叉点，知道测试如何区分 SM90/SM100。

> **CUTLASS/CuTe 零基础**：请先读 [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md) §1–§4。本阶段 **不需要** 理解 TMA/WGMMA，只需知道二者是底层工具箱而非主阅读路径。

---

## Day 0.1 — 架构鸟瞰（2h）

### 阅读任务

| 顺序 | 文件 | 关注点 | 预计 |
|------|------|--------|------|
| 1 | `notes/source_code/arch/architecture.md`（导读：[phase0/01-arch-birdview.md](../source_code/phase0/01-arch-birdview.md)） | 整体分层、7 个 C++ 模块、JIT 流程 | 30min |
| 2 | `deep_gemm/__init__.py` | Python 暴露了哪些 API；`_C.init()` 时机 | 20min |
| 3 | `csrc/python_api.cpp` | 7 模块注册顺序 | 10min |
| 4 | `README.md` L1–50 | 编译模型：安装只编 `_C`，kernel 运行时 JIT | 15min |

### 输出（自检）

- [ ] 能画出：Python → `_C` → apis → JIT → `.cuh` → GPU
- [ ] 能列出 7 个 C++ API 模块名（**无独立 MoE**，MoE 在 gemm + mega）
- [ ] 知道 CUTLASS/CuTe 是基础设施，不是主阅读路径（详见 [primer §1](./00-cutlass-cute-primer.md#1-deepgemm-与-cutlass-的关系)）

### CuTe/CUTLASS 注意事项（本阶段）

- **Host 侧几乎无 CuTe**：`gemm.hpp`、`__init__.py` 是纯 C++/Python，可先完全忽略 CuTe。
- **唯一提前接触**：`csrc/utils/layout.hpp` 里会出现 `cute::UMMA::Major::K/MN`——仅表示矩阵哪一维连续，见 [primer §3](./00-cutlass-cute-primer.md#3-两个layout-不要混淆)。
- **不要** 因 IDE 能跳进 `third-party/cutlass/` 就开始通读 CUTLASS 文档；第 0 阶段目标与 CuTe 无关。

---

## Day 0.2 — Dispatch 分叉点（2h）

### 阅读任务

| 顺序 | 文件 | 行号/函数 | 关注点 |
|------|------|-----------|--------|
| 1 | `csrc/apis/gemm.hpp` | L50–100 `fp8_fp4_gemm_nt` | **核心 dispatch** |
| 2 | `csrc/utils/layout.hpp` | `get_default_recipe`, `fp8_requires_k_major` | recipe 默认值；**此处首次见 `cute::UMMA::Major`** |
| 3 | `tests/generators.py` | L16–97 | `KernelType`, `QuantConfig`, arch 分支 |

### 核心 dispatch 逻辑

```cpp
// csrc/apis/gemm.hpp L87-100
if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
    if (gran_n == 1)  sm90_fp8_gemm_1d1d(...);
    else               sm90_fp8_gemm_1d2d(...);
} else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
    sm100_fp8_fp4_gemm_1d1d(...);
}
```

### 测试侧 arch 差异（`generators.py`）

- SM90 → 默认测 `Kernel1D2D`（legacy `(1,128,128)`）
- SM100 → 只测 `Kernel1D1D`；额外 `QuantConfig((128,32,False,True))` 测 FP4-B

### 输出（自检）

- [ ] 能解释：为何 SM90 看 `sfa.dtype==float`，SM100 看 `sfa.dtype==int`
- [ ] 能解释：`gran_n==1` 为何走 1D1D（wgrad / accumulate 场景）
- [ ] 能解释 Layout transform 发生在 dispatch **之前**（L83–84）
- [ ] 能说明 `get_major_type_ab`：`stride(-1)==1` → `cute::UMMA::Major::K`（见 [primer §3](./00-cutlass-cute-primer.md#3-两个layout-不要混淆)）

---

## Day 0.3 — 博客补充（可选，1h）

> `notes/blog/` 为外部下载原文（不改正文），路径/API 可能过时；以仓库源码与 [03-blog-supplement.md](../source_code/phase0/03-blog-supplement.md) 对照为准。

| 文件 | 内容 |
|------|------|
| `notes/blog/6.md` | 初探 DeepGEMM、`DG_JIT_DEBUG` |
| `notes/blog/7.md` | 源码结构、persistent warp-specialization 概念 |

---

## 源码导读（按本计划整理）

| 天 | 文档 |
|----|------|
| 0.1 | [source_code/phase0/01-arch-birdview.md](../source_code/phase0/01-arch-birdview.md) |
| 0.2 | [source_code/phase0/02-dispatch-fork.md](../source_code/phase0/02-dispatch-fork.md) |
| 0.3 | [source_code/phase0/03-blog-supplement.md](../source_code/phase0/03-blog-supplement.md) |

索引：[source_code/phase0/README.md](../source_code/phase0/README.md)

---

## 进入下一阶段

完成第 0 阶段后，进入 [02-phase1-scaffolding.md](./02-phase1-scaffolding.md) → [source_code/scaffolding/README.md](../source_code/scaffolding/README.md)。
