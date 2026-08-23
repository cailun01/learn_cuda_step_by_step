# 资源与检查清单

本文档汇总测试命令、博客索引、调试环境变量，以及全阶段完成检查清单。

---

## 测试命令

### 环境准备

```bash
cd /path/to/DeepGEMM
git submodule update --init --recursive
./develop.sh
```

### 按主题运行测试

```bash
# Layout
python -m pytest tests/test_layout.py -v

# FP8/FP4 GEMM（normal + grouped + k-grouped）
python -m pytest tests/test_fp8_fp4.py -v

# 仅 normal GEMM
python -m pytest tests/test_fp8_fp4.py -k "normal" -v

# Grouped GEMM
python -m pytest tests/test_fp8_fp4.py -k "m_grouped or k_grouped" -v

# BF16（同 JIT/heuristics 路径，无 SF，辅助理解脚手架）
python -m pytest tests/test_bf16.py -v

# Mega MoE（可能需要多 rank / 特定硬件）
python -m pytest tests/test_mega_moe.py -v

# Legacy Triton（A100/SM80）
python -m pytest tests/test_legacy.py -v
```

### 测试辅助文件

| 文件 | 用途 |
|------|------|
| `tests/generators.py` | `KernelType`, `QuantConfig`, shape/recipe/major 枚举 — **反推语义的最佳入口** |
| `tests/test_fp8_fp4.py` | FP8/FP4 normal + grouped 全覆盖 |
| `tests/test_layout.py` | SF layout transform 正确性 |
| `tests/test_mega_moe.py` | Mega MoE + baseline 对比 |
| `tests/test_bf16.py` | BF16 GEMM，理解无 SF 的 JIT 路径 |

---

## 调试环境变量

| 变量 | 作用 |
|------|------|
| `DG_JIT_DEBUG=1` | 打印 JIT 编译/缓存信息 |
| `DG_JIT_CACHE_DIR` | 自定义缓存目录（便于查看生成物） |
| `DG_JIT_DUMP_ASM=1` | dump 汇编 |
| `DG_JIT_DUMP_PTX=1` | dump PTX |
| `DG_JIT_DUMP_SASS=1` | dump SASS |
| `DG_PRINT_CONFIGS=1` | 打印 heuristics 选的 GemmConfig |
| `DG_JIT_USE_NVRTC=1` | 使用 NVRTC 编译（更快 compile，部分 case 可能掉性能） |

### 学习 JIT 推荐组合

```bash
export DG_JIT_DEBUG=1
export DG_JIT_CACHE_DIR=/tmp/deep_gemm_cache
export DG_PRINT_CONFIGS=1
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q
ls /tmp/deep_gemm_cache/cache/
```

---

## CUTLASS / CuTe 零基础

**完整说明**：[00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md)

### 各阶段最小知识集（速查）

完整表见 [00-cutlass-cute-primer.md §5](./00-cutlass-cute-primer.md#5-分阶段最小知识集)，此处不重复维护。

### CuTe/CUTLASS 自检（追加）

- [ ] 能区分 CuTe Major 与 DeepGEMM SF layout
- [ ] 能说明 TMA 在 Host（descriptor）与 Device（copy）的分工
- [ ] 能说明 WGMMA/UMMA 在 DeepGEMM 自研模块，不在 CUTLASS Gemm 模板里
- [ ] 没有在未读 DeepGEMM 主路径前通读 CUTLASS 文档

### 可选外部资料（卡住时再查）

1. [CuTe README](https://github.com/NVIDIA/cutlass/tree/main/include/cute) — TMA 章节  
2. [CUTLASS 文档](https://docs.nvidia.com/cutlass/) — Hopper/Blackwell TMA 概述  
3. `notes/blog/20.md` — DeepGEMM 相对 CUTLASS 更简洁  
4. **[08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md)** — *Outperforming cuBLAS on H100* worklog 与 DeepGEMM 对照（**读 SM90 kernel 前强烈推荐**）

---

## 博客阅读索引

> `notes/blog/` 为**网上下载的外部原文归档，不改正文**。路径/API/空节可能相对当前仓库过时；以 `source_code/` 与本仓库源码为准。`blog/19` 的 `get_best_config` 节为空时，改读 [05-heuristics-common.md](../source_code/scaffolding/05-heuristics-common.md)。

| 阶段 | 文件 | 主题 | 建议时机 | 备注 |
|------|------|------|----------|------|
| 0 | `notes/blog/6.md` | 初探、`DG_JIT_DEBUG` | 第 0 阶段 | 外部原文；FFMA post-opt 已移除 |
| 0 | `notes/blog/7.md` | 源码结构、warp-specialization | 第 0 阶段 | 外部原文；旧 `jit_kernels/` 路径可能失效 |
| 1 | `notes/blog/15.md` | JIT 设计、grouped GEMM 策略 | 第 1–2 阶段 | 外部原文；改对照 `scaffolding/14–17` + `apis/gemm.hpp` |
| 1–2 | `notes/blog/19.md` | fp8_gemm_nt Host 端全链路 | 第 1–2 阶段 | 外部原文；§2.3 空，见 heuristics 导读 |
| 2 | `notes/blog/20.md` | sm90_fp8_gemm_1d2d 深度解读 | 第 2 阶段 | 外部原文 |
| 1–2 | [08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md) | H100 BF16 GEMM worklog ↔ DeepGEMM | **读 SM90 kernel 前/并行** | 本仓库笔记 |
| 2 | `notes/blog/18.md` | TMA、swizzle、stmatrix | 第 2 阶段 | 外部原文 |
| 2 | `notes/blog/17.md` | D smem layout、epilogue | 第 2 阶段 | 外部原文 |
| 2 | `notes/blog/14.md` | m-grouped masked、SM90 1D2D JIT | grouped GEMM | 外部原文 |
| 3 | `notes/blog/11.md` | WASP / Blackwell 2-CTA | 第 3 阶段 | 外部原文 |
| 4 | — | Mega MoE 无专门长文 | 以 kernel 源码 + test 为主 | 可选对照 `blog/21`（外部原文） |

**架构文档**：`notes/source_code/arch/architecture.md`

---

## 关键源码索引

### 脚手架

| 组件 | 路径 |
|------|------|
| Device Runtime | `csrc/jit/device_runtime.hpp` |
| Heuristics Runtime | `csrc/jit_kernels/heuristics/runtime.hpp` |
| Heuristics Common | `csrc/jit_kernels/heuristics/common.hpp` |
| SM90 Heuristics | `csrc/jit_kernels/heuristics/sm90.hpp` |
| SM100 Heuristics | `csrc/jit_kernels/heuristics/sm100.hpp` |
| Layout API | `csrc/apis/layout.hpp` |
| Layout CUDA | `deep_gemm/include/deep_gemm/impls/smxx_layout.cuh` |
| Compiler | `csrc/jit/compiler.hpp` |
| Cache | `csrc/jit/cache.hpp` |
| Include Parser | `csrc/jit/include_parser.hpp` |
| Kernel Runtime | `csrc/jit/kernel_runtime.hpp` |
| Python Runtime API | `csrc/apis/runtime.hpp` |

### FP8 GEMM

| 组件 | SM90 | SM100 |
|------|------|-------|
| Dispatch | `gemm.hpp` L87–94 | `gemm.hpp` L95–97 |
| JIT Wrapper | `sm90_fp8_gemm_1d{1,2}d.hpp` | `sm100_fp8_fp4_gemm_1d1d.hpp` |
| CUDA Kernel | `sm90_fp8_gemm_1d{1,2}d.cuh` | `sm100_fp8_fp4_gemm_1d1d.cuh` |
| MMA | `mma/sm90.cuh` | `mma/sm100.cuh` |
| Scheduler | `scheduler/gemm.cuh` | （Mega: `scheduler/mega_moe.cuh`） |
| Epilogue | `epilogue/transform.cuh` | `epilogue/sm100_store_cd*.cuh` |

### Mega MoE

| 组件 | 路径 |
|------|------|
| Python | `deep_gemm/mega/__init__.py` |
| C++ API | `csrc/apis/mega.hpp` |
| Heuristics | `csrc/jit_kernels/heuristics/mega_moe.hpp` |
| JIT Wrapper | `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp` |
| Layout | `layout/sym_buffer.cuh`, `layout/mega_moe.cuh` |
| Scheduler | `scheduler/mega_moe.cuh` |
| Kernel | `impls/sm100_fp8_fp4_mega_moe.cuh` |
| Test | `tests/test_mega_moe.py` |

### IDE 辅助

| 文件 | 用途 |
|------|------|
| `csrc/indexing/main.cu` | 列出所有 JIT CUDA 头文件，便于 IDE 跳转 |

---

## 全阶段检查清单

### 第 0 阶段 — 全局视角

- [ ] 能画出 Python → `_C` → apis → JIT → `.cuh` → GPU 全链路
- [ ] 能列出 7 个 C++ API 模块（无独立 MoE）
- [ ] 能解释 dispatch 三分支（SM90 1D1D / 1D2D / SM100 1D1D）
- [ ] 读过 `notes/source_code/arch/architecture.md`
- [ ] 读过 [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md) §1–§4

### 第 1 阶段 — 脚手架

- [ ] 能说明 GemmDesc → GemmConfig 的 heuristics 流程
- [ ] 能解释 Layout transform 规则（SM90 float vs SM100 int）
- [ ] 能追踪 generate → build → launch 三步
- [ ] 能在 JIT 缓存目录找到生成的 `.cu` 源码
- [ ] 跑通 `test_layout.py`
- [ ] 能区分 heuristics 的 `Layout` 与 CuTe Layout 代数（见 primer §3）

### 第 2 阶段 — SM90 FP8 GEMM

- [ ] 能对比 1D1D vs 1D2D（SF shape、输出 dtype、场景）
- [ ] 能分段说明 1D2D kernel 的 TMA/Math/Epilogue
- [ ] 能解释 grouped GEMM 三种格式（contiguous/masked/k-grouped）
- [ ] 能说明 scheduler 在 grouped GEMM 中的作用
- [ ] 跑通 `test_fp8_fp4.py` 主要 case（SM90）
- [ ] 读过 `notes/blog/19.md`、`20.md`
- [ ] 能区分 CuTe TMA copy 与 DeepGEMM WGMMA 职责

### 第 3 阶段 — SM100 FP8/FP4 GEMM

- [ ] 能解释 UE8M0 pack 全流程
- [ ] 能说明 swap_ab 策略及 epilogue 差异
- [ ] 能对比 2-CTA UMMA/TMEM 与 SM90 WGMMA
- [ ] 能解释 FP4-B recipe `(128,32)` 含义
- [ ] 跑通 `test_fp8_fp4.py`（SM100，含 FP4 case）

### 第 4 阶段 — Mega MoE

- [ ] 能说明 SymmBuffer（Py）/ SymBuffer（C++）用途与分配
- [ ] 能说明 `transform_weights_for_mega_moe` 预处理内容
- [ ] 能画出 sym_buffer 内 tensor 布局
- [ ] 能口述 dispatch → L1+SwiGLU → L2 → combine 四阶段
- [ ] 明确 SwiGLU 在 CUDA kernel 内融合，TileLang 仅 benchmark
- [ ] 明确 Mega MoE 仅 SM100
- [ ] 读过 `test_mega_moe.py` 结构

---

## 学习技巧备忘

1. **从测试反推语义**：`tests/generators.py` 定义所有 shape/recipe 组合
2. **JIT 缓存目录**：设 `DG_JIT_DEBUG=1` 后直接读生成的 `.cu`，看编译常量
3. **SM90 先读 1D2D**：Hopper 主路径 + grouped GEMM 基础
4. **Mega MoE 分段读**：~1380 行 kernel 按四阶段读，不要一次啃完
5. **对比学习 SM100**：在 SM90 基础上只看 delta（layout/heuristics/MMA/epilogue）
6. **博客作辅助**：源码为准，博客帮助建立直觉
7. **无 CuTe 基础**：先读 [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md)，不要从 CUTLASS Gemm 模板入门
8. **两个 Layout**：CuTe Major（stride）≠ DeepGEMM SF layout（recipe/UE8M0）
9. **Bit-wise 研究**：见 [07-bitwise-alignment.md](./07-bitwise-alignment.md)（TMA_REDUCE、split-K、测试语义）

---

## 计划文件索引

| 文件 | 内容 |
|------|------|
| [README.md](./README.md) | 总览、时间线、SM90/SM100 速查 |
| [00-cutlass-cute-primer.md](./00-cutlass-cute-primer.md) | CUTLASS/CuTe 零基础须知 |
| [01-phase0-global.md](./01-phase0-global.md) | 第 0 阶段 |
| [02-phase1-scaffolding.md](./02-phase1-scaffolding.md) | 第 1 阶段 |
| [03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md) | 第 2 阶段 |
| [04-phase3-fp8-sm100.md](./04-phase3-fp8-sm100.md) | 第 3 阶段 |
| [05-phase4-mega-moe.md](./05-phase4-mega-moe.md) | 第 4 阶段 |
| [06-resources.md](./06-resources.md) | 本文档 |
| [07-bitwise-alignment.md](./07-bitwise-alignment.md) | Bit-wise 对齐 / 确定性专题 |
| [08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md) | H100 Worklog 外部导读 ↔ DeepGEMM |
