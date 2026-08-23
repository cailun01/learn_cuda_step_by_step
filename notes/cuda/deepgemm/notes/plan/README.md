# DeepGEMM 学习计划

本目录是 DeepGEMM 源码学习的详细计划，面向以下目标：

1. FP8 GEMM — Hopper (SM90)
2. FP8 GEMM — Blackwell (SM100)
3. Mega MoE
4. 相关脚手架：Runtime、Layout、JIT 编译

**前置材料**：

- [`notes/source_code/arch/architecture.md`](../source_code/arch/architecture.md)（全局架构图）
- [**无 CUTLASS/CuTe 基础请先读** `./00-cutlass-cute-primer.md`](./00-cutlass-cute-primer.md)

**建议总时长**：4–6 周（按每天 2–3 小时估算）

---

## 目录

| 文件 | 内容 |
|------|------|
| [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md) | **CUTLASS/CuTe 零基础须知**（建议最先读） |
| [01-phase0-global.md](./01-phase0-global.md) | 第 0 阶段：全局视角 |
| [02-phase1-scaffolding.md](./02-phase1-scaffolding.md) | 第 1 阶段：脚手架（JIT / Runtime / Layout） |
| [03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md) | 第 2 阶段：FP8 GEMM Hopper |
| [04-phase3-fp8-sm100.md](./04-phase3-fp8-sm100.md) | 第 3 阶段：FP8 GEMM Blackwell |
| [05-phase4-mega-moe.md](./05-phase4-mega-moe.md) | 第 4 阶段：Mega MoE |
| [06-resources.md](./06-resources.md) | 测试、博客、环境变量、检查清单 |
| [07-bitwise-alignment.md](./07-bitwise-alignment.md) | **Bit-wise 对齐专题**（确定性 / TMA_REDUCE 研究） |
| [08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md) | **外部补充**：H100 BF16 GEMM Worklog ↔ DeepGEMM 对照 |

---

## 整体时间线

```
Week 1 ── 第 0 阶段 + 第 1 阶段（脚手架）
         └─ 目标：能画出 Python→JIT→CUDA 全链路，理解 layout/heuristics/JIT 分工

Week 2 ── 第 2 阶段（SM90 FP8 GEMM）
         └─ 目标：读懂 1D2D kernel，理解 grouped GEMM 与 scheduler

Week 3 ── 第 3 阶段（SM100 FP8/FP4 GEMM）
         └─ 目标：掌握 SM90→SM100 差异，读懂 1D1D + swap_ab + UE8M0

Week 4+ ─ 第 4 阶段（Mega MoE）
         └─ 目标：理解 dispatch→L1+SwiGLU→L2→combine 四阶段融合 kernel
```

---

## 统一调用链（所有 kernel 共用）

```
Python API (deep_gemm/__init__.py)
    ↓
Pybind _C (csrc/python_api.cpp)
    ↓
C++ API (csrc/apis/*.hpp)
    ↓
Layout 变换 (layout.hpp → smxx_layout)
    ↓
Arch dispatch + Heuristics 选 tile (gemm.hpp + heuristics/sm{90,100}.hpp)
    ↓
JIT: generate → compiler->build → cache (csrc/jit/*)
    ↓
Launch (kernel_runtime.hpp)
    ↓
CUDA Kernel (deep_gemm/include/deep_gemm/impls/*.cuh)
    ↓
GPU (SM90 / SM100)
```

---

## SM90 vs SM100 速查

| 维度 | SM90 (Hopper) | SM100 (Blackwell) |
|------|---------------|-------------------|
| Kernel 变体 | 1D1D + **1D2D** | 仅 **1D1D** |
| SF 类型 | FP32 | INT packed **UE8M0**（亦兼容 legacy FP32 SF） |
| 默认 recipe | `(1,128,128)` | FP32 SF→`(1,128,128)`；INT/UE8M0→`(1,1,128)` |
| 输出 dtype | 1D2D→BF16；1D1D→FP32 | BF16 或 FP32 |
| FP4 权重 | ❌ | ✅ B 侧可选 |
| Major 约束 | FP8 强制 K-major | K/MN major + **swap_ab** |
| Tensor Core | WGMMA | UMMA 2-CTA + TMEM |
| Mega MoE | ❌ | ✅ 仅 SM100 |

---

## 阶段完成标准

- [ ] **第 0 阶段**：能口述 dispatch 条件（`arch_major` + SF dtype + `gran_n`），知道 7 个 C++ API 模块
- [ ] **第 1 阶段**：能解释 JIT cache key 组成、layout transform 规则、heuristics 输入输出
- [ ] **第 2 阶段**：能解释 1D1D vs 1D2D 差异，读懂 1D2D kernel 的 warp 分工
- [ ] **第 3 阶段**：能解释 UE8M0 pack、swap_ab、FP4 recipe `(128,32)` 的含义
- [ ] **第 4 阶段**：能解释 Mega MoE 四阶段、sym_buffer 布局、SwiGLU 融合位置
- [ ] **CUTLASS/CuTe**：能区分 CuTe Major 与 DeepGEMM SF layout；知道不必通读 CUTLASS Gemm 模板（见 [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md)）

---

## 环境准备

```bash
cd /path/to/DeepGEMM
git submodule update --init --recursive
./develop.sh          # symlink CUTLASS/CuTe 到 deep_gemm/include + 编译 _C
export DG_JIT_DEBUG=1 # 学习 JIT 时建议开启
```

> **无 CUTLASS/CuTe 基础**：`develop.sh` 会 symlink 整个 cutlass/cute 头文件，**不要因此去读 third-party 全库**。见 [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md)。

详细测试命令与环境变量见 [06-resources.md](./06-resources.md)。
