# 第 4 阶段：Mega MoE

**时长**：Week 4+，约 7–10 天  
**目标**：理解 Mega MoE 从 Python 到融合 CUDA kernel 的全链路；掌握 dispatch → L1+SwiGLU → L2 → combine 四阶段。

**前提**（详见 [04-phase3-fp8-sm100.md](./04-phase3-fp8-sm100.md)）：

- 完成 SM100 FP8/FP4 GEMM（第 3 阶段）
- 理解 Layout（UE8M0）、Heuristics、JIT 流程（第 1 阶段）
- **Mega MoE 仅 SM100**（`mega.hpp` 中 `arch_major == 10`）

> **CUTLASS/CuTe**：Mega MoE kernel 复用 SM100 GEMM 的 UMMA/TMA 路径；额外 CuTe 用法主要是 `scheduler/mega_moe.cuh` 里的 **`cute::tuple` / `cute::get`**。SwiGLU、EP 通信是 DeepGEMM 逻辑，不在 CUTLASS 里。见 [primer §5 第 4 阶段](./00-cutlass-cute-primer.md#5-分阶段最小知识集)。

**怎么读本文**：先读下一节「前置知识」建立地图（含 [论文 §3.1 背景](#论文背景deepseek-v4-§31)），再按 **§4.1–4.5（Day 1–8）** 逐日推进。Day 2 结束后可 **可选** 扫读 `test_mega_moe.py` 的 `run_baseline` / `run_fused` 理解 EP 接口；Day 8 再完整读测试与跑 benchmark。

**延伸阅读**：[notes/blog/21.md](../blog/21.md)（megakernel 源码拆解；**外部下载原文，路径/API 可能过时，以本仓库源码为准**）。

---

## 前置知识：计算算子 vs 通信

Mega MoE（论文称 **MegaMoE²**）是 **EP 通信 + 两级 MoE GEMM + SwiGLU + TopK combine** 的 **单 mega-kernel 融合**，目标是在 Expert Parallelism 下做 **细粒度通信-计算 overlap**。计算占源码主体，通信集中在 dispatch + sym_buffer。

### 论文背景：DeepSeek-V4 §3.1

来源：*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*，§3.1 *Fine-Grained Communication-Computation Overlap in Expert Parallelism*。

本地 OCR 稿：`/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/papers/DeepSeek-V4_Towards Highly Efficient Million-Token Context Intelligence.pdf_by_PaddleOCR-VL-1.5.md`（约 L333–363）。

#### 要解决什么问题

MoE 用 EP 加速，但 EP 依赖跨 GPU 通信，带宽与延迟常成为瓶颈。§3.1 的核心思路：**把通信与计算 fuse 进同一个 pipeline mega-kernel**，在 steady state 下让通信 latency 被计算掩盖。

#### 论文四阶段 ↔ 本文 / 源码

| 论文（Figure 5） | 瓶颈 | 本文阶段 | 源码（scheduler） |
|----------------|------|----------|-------------------|
| **Dispatch** | 通信 | A | dispatch warps；`layout/mega_moe.cuh` pull |
| **Linear-1** | 计算 | B（L1 + SwiGLU） | `BlockPhase::Linear1` |
| **Linear-2** | 计算 | C（L2） | `BlockPhase::Linear2` |
| **Combine** | 通信 | D | combine / topk 写回 BF16 `y` |

论文 profiling 结论：**单层 MoE 内通信总时间 < 计算总时间**，融合 pipeline 后计算仍是 dominant bottleneck——系统可以在较低互联带宽下仍保持端到端性能。

#### 细粒度 EP：Expert Wave 调度

相对 **Comet** 等「Dispatch∥Linear-1、Linear-2∥Combine」的 **粗粒度** overlap，DeepSeek-V4 把 expert **切成 wave**（每 wave 仅含少量 expert）：

- 某 wave 内 expert **通信一完成** 即可开始该 wave 的 Linear-1/2，**不必等** 其他 expert。
- Steady state 下 **当前 wave 计算**、**下一 wave token 传输**、**已完成 expert 的结果回传** 可 **并发**（Figure 5）。

源码对应：`scheduler/mega_moe.cuh` 模板参数 **`kNumExpertsPerWave`**，`get_wave_expert_end_idx()` 与 L1→L2 wave 切换（约 L65–179）。

#### Pull 式通信

论文采用 **pull-based**：各 GPU **主动从远端读** token，避免 fine-grained push 的高 notification latency。源码 dispatch 段的 pull buffer / TMA load 与 `layout/mega_moe.cuh` 里 “dispatch pulling” 注释即此设计。

#### 性能与开源

论文报告（相对 strong non-fused baseline）：一般推理 **1.50–1.73×**；RL rollout、低延迟 agent 等场景最高 **1.96×**。CUDA mega-kernel 以 **MegaMoE²** 名义开源在 **DeepGEMM**（本仓库 `fp8_fp4_mega_moe`）。

#### 通信量直觉（选读）

每个 token–expert 对：SwiGLU 的 gate/up/down 共 **6hd FLOPs**；通信约 **3h bytes**（FP8 Dispatch + BF16 Combine）。DeepSeek-V4-Pro 下通信可被完全 hide 的条件可简化为 \(C/B \lesssim 2d\)（约 **6144 FLOPs/Byte**）。有助于理解「为何 overlap 可行」。

### 一句话分工

| 维度 | Mega MoE 在做什么 | 建议掌握深度 |
|------|-------------------|--------------|
| **计算** | 路由后的 token pool 上做 L1/L2 FP8×FP4 GEMM + 融合 SwiGLU + BF16 combine | **深**（kernel 大部分行数） |
| **通信** | 按 topk expert 把 token **发到 owner rank**，用 **对称内存 sym_buffer** 交换 | **中等**（dispatch + layout；不必先学 NCCL 源码） |

DeepGEMM **不在 Python 里单独调 DeepEP** 做 EP——通信编进 `sm100_fp8_fp4_mega_moe.cuh` 的 dispatch 段；`tests/test_mega_moe.py` 里的 **DeepEP 只是 unfused baseline**（benchmark + `torch.equal` 对比）。

### 计算算子：需要了解多少？

#### 必须掌握（否则 L1/L2/combine 读不动）

| 知识点 | 用到什么程度 | 源码位置 |
|--------|--------------|----------|
| **SM100 FP8×FP4 1D1D GEMM** | UMMA、TMEM、TMA、UE8M0 scale（同第 3 阶段） | `impls/sm100_fp8_fp4_mega_moe.cuh` L1/L2；`mma/sm100.cuh` |
| **MoE 两级线性层 shape** | L1: `[pool,H]×[E,2I,H]`（gate+up）；L2: `[pool,I]×[E,H,I]` | `csrc/apis/mega.hpp` 权重检查 |
| **SwiGLU** | `silu(gate)*up` 类；**融合在 kernel 内** | kernel ~L958+；baseline: `third-party/tilelang_ops/swiglu_apply_weight_to_fp8.py` |
| **Block FP8 + SF** | 固定 recipe **`(1,1,32)`**；权重 SF：**INT + UTCCP** | `mega/__init__.py` `transform_weights_for_mega_moe`；`layout/mega_moe.cuh` |
| **Expert 维 / pool 调度** | expert = grouped 维；pool 内按 expert 分 block | `scheduler/mega_moe.cuh` |

#### 建议了解

| 知识点 | 源码位置 |
|--------|----------|
| Mega MoE heuristics | `csrc/jit_kernels/heuristics/mega_moe.hpp` |
| TopK combine 写回 BF16 | kernel combine 段 |
| Psum layout（测试） | `tests/test_mega_moe.py` baseline 里 `use_psum_layout` |

#### 第一遍可跳过

- CUTLASS 模板 GEMM / CuTe Layout 代数
- TileLang 生产路径（仅 benchmark）
- SM90 / cuBLASLt（Mega MoE **仅 SM100**）

**计算线自检**（读完 §4.4–4.5 后应能勾选）：

- [ ] 能写出 L1/L2 的 M/N/K（pool、H、I、E）
- [ ] 能说明 SwiGLU 在 L1 之后、L2 之前
- [ ] 已读过 `sm100_fp8_fp4_gemm_1d1d.cuh` 主循环（第 3 阶段）

### 通信：需要了解多少？

#### 必须掌握（否则 dispatch 读不动）

| 知识点 | 用到什么程度 | 源码位置 |
|--------|--------------|----------|
| **EP 语义** | topk expert → **owner rank**；每 rank 持部分 expert | `topk_idx` / `topk_weights`；测试里 `num_experts_per_rank` |
| **SymmBuffer** | 跨 rank **同虚拟地址** 的对称内存，EP 交换载体（Python `SymmBuffer` ↔ CUDA `layout::SymBuffer`，同文件 `sym_buffer.cuh`） | `mega/__init__.py`；`layout/sym_buffer.cuh` |
| **sym_buffer slice** | Host 切成 `x`、`x_sf`、`topk_*`、L1/L2 激活区 | `mega.hpp` L14–131；`layout/mega_moe.cuh` |
| **Dispatch** | 统计每 expert token 数 → 分配 pool slot → **pull** 写到目标 rank buffer | kernel dispatch；`scheduler/mega_moe.cuh` `fetch_expert_recv_count` |
| **Device 同步** | block 内 `atomicAdd_block`；跨 rank **`ptx::atomic_add_sys`** | `sm100_fp8_fp4_mega_moe.cuh` dispatch；`ptx/ld_st.cuh` |

#### 建议了解

| 知识点 | 源码位置 |
|--------|----------|
| **Expert wave 调度**（论文 fine-grained EP） | `scheduler/mega_moe.cuh` `kNumExpertsPerWave` |
| DeepEP unfused 流程（dispatch→GEMM→combine） | `tests/test_mega_moe.py` `run_baseline` / `run_fused` |
| 多 rank 设置 | `tests/test_mega_moe.py`；`deep_gemm/utils/dist.py` |
| Barrier | `comm/barrier.cuh`；kernel 内 `NamedBarrier` |

#### 第一遍可跳过

- NCCL API / `dist.all_to_all` 实现细节（Mega MoE kernel 内自管 EP）
- DeepEP **内核**源码（懂接口语义即可）
- NVSHMEM / RDMA 底层（先读 DeepGEMM 的 `SymmBuffer` 抽象）

**通信线自检**（读完 §4.2、§4.4 阶段 A 后应能勾选）：

- [ ] 能解释 sym_buffer 为何存在
- [ ] 能解释 topk_idx → expert → rank
- [ ] 能区分 dispatch（通信） vs L1/L2（计算） vs combine（写回）
- [ ] 能说明 **wave 调度** 如何让通信与 Linear-1/2  overlap（对照论文 Figure 5）

### 四阶段数据流

```
输入: x [tokens, H], topk_idx, topk_weights, l1_w, l2_w, sym_buffer
                    │
    ┌───────────────▼────────────────┐
    │ A. Dispatch      【通信为主】  │  routing, slot, atomic → sym_buffer / pool
    └───────────────▼────────────────┘
    ┌───────────────▼────────────────┐
    │ B. L1 GEMM+SwiGLU 【计算为主】  │  FP8×FP4 UMMA + 融合激活
    └───────────────▼────────────────┘
    ┌───────────────▼────────────────┐
    │ C. L2 GEMM       【计算为主】  │  第二级 expert GEMM
    └───────────────▼────────────────┘
    ┌───────────────▼────────────────┐
    │ D. Combine       【计算为主】  │  topk 加权 → BF16 y（TMA_STORE）
    └────────────────────────────────┘
```

| 阶段 | 计算 | 通信 | 对应 Day | 主要源码 |
|------|:----:|:----:|:--------:|----------|
| A Dispatch | 低 | **高** | Day 4 | `sm100_fp8_fp4_mega_moe.cuh` dispatch；`sym_buffer.cuh` |
| B L1+SwiGLU | **高** | 低 | Day 5 | 同上 + `scheduler/mega_moe.cuh` |
| C L2 | **高** | 低 | Day 6 | 同上 |
| D Combine | **高** | 低 | Day 7 | topk 加权 → BF16 `y`（TMA_STORE） |

**时间分配**：通信约 **30%**（Day 1–2 布局 + Day 4 dispatch）+ 计算 **70%**（Day 3–7 kernel + 第 3 阶段铺垫）。

### 源码索引（与 §4.x 对应）

| 文件 | 计算 | 通信 | 对应节 |
|------|:----:|:----:|--------|
| `deep_gemm/mega/__init__.py` | 权重 transform | `SymmBuffer` | §4.1 |
| `deep_gemm/utils/dist.py` | — | 多 rank 辅助 | §4.1 |
| `csrc/apis/mega.hpp` | major 检查 | workspace slice | §4.2 |
| `layout/sym_buffer.cuh` | — | 对称内存 | §4.2 |
| `layout/mega_moe.cuh` | SF padding | pool 布局 | §4.2 |
| `heuristics/mega_moe.hpp` | tile/heuristic | pool 约束 | §4.3 |
| `sm100_fp8_fp4_mega_moe.hpp` | JIT wrapper | — | §4.3 |
| `scheduler/mega_moe.cuh` | L1/L2 调度 | recv count | §4.3–4.4 |
| `impls/sm100_fp8_fp4_mega_moe.cuh` | L1/L2/SwiGLU/combine | dispatch、atomic | §4.4 |
| `ptx/ld_st.cuh` | load/store | `atomic_add_sys` | §4.4 阶段 A |
| `comm/barrier.cuh` | — | 同步原语 | §4.4 |
| `tests/test_mega_moe.py` | GEMM/SwiGLU baseline | DeepEP baseline | §4.2 可选 / §4.5 |

### Fused vs Baseline（划定「要懂多少」）

| 步骤 | DeepEP baseline | Comet 类（粗粒度 overlap） | Mega MoE fused（wave pipeline） |
|------|-----------------|----------------------------|--------------------------------|
| Dispatch | DeepEP `dispatch` | Dispatch ∥ Linear-1 | kernel 阶段 A（pull + wave） |
| L1+SwiGLU | 分散 GEMM + TileLang | （与 Dispatch overlap） | kernel 阶段 B |
| L2 | grouped GEMM | Linear-2 ∥ Combine | kernel 阶段 C |
| Combine | DeepEP `combine` | （与 Linear-2 overlap） | kernel 阶段 D |

- 读 **fused kernel**：计算要深、通信懂 sym_buffer + dispatch + **wave** 即可。
- 读 **test**：用 DeepEP 理解 EP **接口级**行为，不必先读 DeepEP 源码。
- 正确性：fused vs baseline 要求 **`torch.equal`**，见 [07-bitwise-alignment.md](./07-bitwise-alignment.md)。

### 简要结论

| | 计算 | 通信 |
|--|------|------|
| **深度** | **深**（先完成 [第 3 阶段](./04-phase3-fp8-sm100.md)） | **中等**（EP + sym_buffer + dispatch atomic） |
| **占比** | ~70% 学习时间 | ~30% |
| **不必** | TileLang、CUTLASS 模板 | NCCL 源码、DeepEP 内核 |
| **关键文件** | `sm100_fp8_fp4_mega_moe.cuh` L1/L2/SwiGLU | 同文件 dispatch + `sym_buffer.cuh` + `mega.hpp` |

---

## Day 1–8 学习路线

| Day | 节 | 主题 | 侧重 |
|-----|-----|------|------|
| 1 | §4.1 | Python API + 权重预处理 | 计算 |
| 2 | §4.2 | sym_buffer + workspace slice | **通信** |
| 3 | §4.3 | Heuristics + JIT wrapper | 计算 |
| 4 | §4.4 A | Kernel § Dispatch | **通信** |
| 5 | §4.4 B | Kernel § L1 + SwiGLU | 计算 |
| 6 | §4.4 C | Kernel § L2 | 计算 |
| 7 | §4.4 D | Kernel § Combine | 计算 |
| 8 | §4.5 | 测试 + benchmark | 验证 |

---

## 4.1 Python 层与权重预处理（Day 1，3h）

### 调用链概览

```
deep_gemm.fp8_fp4_mega_moe(y, l1_w, l2_w, sym_buffer, ...)
  ← deep_gemm/mega/__init__.py
  ← _C.fp8_fp4_mega_moe
  ← mega::fp8_fp4_mega_moe (csrc/apis/mega.hpp)
  ← sm100_fp8_fp4_mega_moe (JIT wrapper)
  ← sm100_fp8_fp4_mega_moe.cuh (融合 kernel)
```

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `deep_gemm/mega/__init__.py` | `SymmBuffer`、`get_symm_buffer_for_mega_moe`、`transform_weights_for_mega_moe`、`fp8_fp4_mega_moe` |
| 2 | `deep_gemm/utils/dist.py` | 分布式相关工具（若涉及多 rank） |
| 3 | `README.md` | Mega MoE 相关 news / benchmark 链接 |

### Python 层关键概念

| 概念 | 说明 |
|------|------|
| **SymmBuffer**（Py）/ **SymBuffer**（C++） | 跨 rank 对称内存，用于 EP all-to-all |
| **transform_weights_for_mega_moe** | gate/up interleave + SF UTCCP 转置 |
| **固定 recipe** | `(1, 1, 32)` |
| **权重 SF** | 需 INT + UTCCP layout |

### 自检

- [ ] 能说明 `SymmBuffer` 的用途与分配方式
- [ ] 能说明 `transform_weights_for_mega_moe` 做了什么

### CuTe/CUTLASS 注意事项（Python / 权重）

- `transform_weights_for_mega_moe` 做 gate/up interleave + **SF UTCCP 转置**——这是 DeepGEMM layout 约定，不是 CuTe 张量视图。
- Python 层 **无 CuTe**；不要被 `third-party/tilelang_ops` 分散注意力（与 CuTe 也无关）。

---

## 4.2 C++ API 与 Workspace 布局（Day 2，3h）

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `csrc/apis/mega.hpp` | L14–131：workspace 布局、sym_buffer slice；L133–219：`fp8_fp4_mega_moe` dispatch |
| 2 | `deep_gemm/include/deep_gemm/layout/sym_buffer.cuh` | 对称内存 layout |
| 3 | `deep_gemm/include/deep_gemm/layout/mega_moe.cuh` | pool token 容量、SF padding |

### mega.hpp 核心逻辑

1. `get_symm_buffer_size_for_mega_moe` — 计算 buffer 大小
2. slice sym_buffer → `x`, `x_sf`, `topk_*`, `l1/l2` activations
3. `arch_major == 10` → `sm100_fp8_fp4_mega_moe`；否则 `DG_HOST_UNREACHABLE`

### 可选：EP 接口速览（15–20 min）

Day 2 结束后若对 EP 仍抽象，可 **只读** `tests/test_mega_moe.py` 中 `run_baseline()` / `run_fused()` 的调用顺序，对照上文「Fused vs Baseline」表。不必读 DeepEP 源码；完整测试分析留到 §4.5。

### 自检

- [ ] 能画出 sym_buffer 内各 tensor 的内存布局
- [ ] 能说明 arch dispatch 为何仅 SM100

### CuTe/CUTLASS 注意事项（Workspace）

- `layout/sym_buffer.cuh`、`layout/mega_moe.cuh` 是 **DeepGEMM 内存布局**，命名空间 `deep_gemm::layout`，与 CuTe Layout 类型无关。
- 读 `mega.hpp` 时 `cute::UMMA::Major` 仅用于权重 major 检查，逻辑同普通 GEMM。

---

## 4.3 Heuristics 与 JIT Wrapper（Day 3，2h）

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `csrc/jit_kernels/heuristics/mega_moe.hpp` | `MegaMoEConfig`、block/token 启发式、**`kNumExpertsPerWave`** |
| 2 | `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp` | TMA descriptor、generate/build/launch |
| 3 | `deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh` | L1/L2 phase 调度、**wave 边界与 L1→L2 切换**（先扫结构，Day 4–7 再深读） |

### 自检

- [ ] 能说明 Mega MoE heuristics 与通用 GEMM heuristics 的差异
- [ ] 能追踪 JIT wrapper 的 generate → build → launch
- [ ] 能指出 **`kNumExpertsPerWave`** 在 heuristics / scheduler 中的含义（论文 wave 粒度）

### CuTe/CUTLASS 注意事项（Scheduler / JIT）

- `scheduler/mega_moe.cuh` 中 `cute::tuple<BlockPhase, uint32_t, ...>`：用 `cute::get<0>(...)` 取 phase；可参考 `common/cute_tie.cuh`。
- Mega MoE JIT wrapper 的 TMA descriptor 创建方式 **同 SM100 GEMM**，无需新学 CuTe API。

---

## 4.4 融合 CUDA Kernel 四阶段（Day 4–7，8–12h）

**主文件**：`deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`（约 1380 行）

**不要一次读完**。按上文「四阶段数据流」分段；阶段 A–D 与 Day 4–7 一一对应。

### 阶段 A：Dispatch warps（Day 4，2–3h）

| 关注点 | 说明 |
|--------|------|
| Token routing | 根据 topk 将 token 路由到 expert |
| **Pull 式 EP** | 各 rank **主动 pull** 远端 token 到 sym_buffer（论文 §3.1；非 push） |
| **Expert wave** | 按 wave 推进 dispatch→L1→L2；不必等全部 expert 通信完成 |
| Pool 管理 | token pool 容量与 padding |

**对照**：`scheduler/mega_moe.cuh` 中 dispatch phase 与 **`kNumExpertsPerWave`** wave 边界

**CuTe 提示**：Dispatch 段以 EP、sym_buffer、token pool 为主；CuTe 仅可能出现在 TMA load 权重/激活处，读法同 SM100 GEMM。

### 阶段 B：L1 GEMM + SwiGLU（Day 5，2–3h）

| 关注点 | 说明 |
|--------|------|
| L1 shape | `[pool, H] × [E, 2I, H]`（gate+up 合在 2I） |
| SwiGLU | **融合在 kernel 内**（约 L958+），非 TileLang 路径 |
| FP8×FP4 | 与 SM100 1D1D GEMM 相同的 MMA 路径 |

**CuTe 提示**：L1/L2 的 GEMM mainloop 与 `sm100_fp8_fp4_gemm_1d1d.cuh` 同源思路；SwiGLU 为 DeepGEMM 手写 device 逻辑，**不是** CUTLASS epilogue 融合。

### 阶段 C：L2 GEMM（Day 6，2h）

| 关注点 | 说明 |
|--------|------|
| L2 shape | `[pool, I] × [E, H, I]` |
| 与 L1 衔接 | scheduler 如何切换 L1→L2 phase |

### 阶段 D：Combine（Day 7，2h）

| 关注点 | 说明 |
|--------|------|
| TopK 加权 | 多 expert 输出加权求和 |
| 写回 | BF16 `y` 输出 |

### TileLang 对照（了解即可，非生产路径）

| 文件 | 角色 |
|------|------|
| `third-party/tilelang_ops/swiglu_apply_weight_to_fp8.py` | SwiGLU benchmark 基线 |
| `tests/test_mega_moe.py` | 动态加载 tilelang_ops 做 baseline 对比 |

生产路径 SwiGLU 在 `sm100_fp8_fp4_mega_moe.cuh` 内融合实现。

### 自检

- [ ] 能口述四阶段数据流（对照上文 ASCII 图）
- [ ] 能说明 SwiGLU 在 kernel 中的位置（非 TileLang）
- [ ] 能说明 L1/L2 GEMM 的 shape 与权重 layout

---

## 4.5 测试与 Benchmark（Day 8，2h）

### 阅读任务

| 文件 | 重点 |
|------|------|
| `tests/test_mega_moe.py` | 多 rank 测试、`import_baseline()`、与 deep_ep/tilelang 对比 |
| `scripts/run_ncu_mega_moe.sh` | NCU profiling 脚本（若需性能分析） |

若 Day 2 已速览 baseline，本节重点补：**输入构造**、多 rank 配置、`torch.equal` 正确性要求（见 [07-bitwise-alignment.md](./07-bitwise-alignment.md)）。

### 动手

```bash
# 单 GPU 部分 case（视测试条件而定）
python -m pytest tests/test_mega_moe.py -v

# 多 rank 需配置 torch.distributed / DeepEP
```

### 自检

- [ ] 能说明 test_mega_moe 如何构造输入与 baseline
- [ ] 知道 TileLang baseline 仅用于 benchmark，非生产依赖
- [ ] 能解释 fused 与 DeepEP baseline 逐步对应关系

---

## 阶段总结

| 产出 | 标准 |
|------|------|
| Python | 能说明 SymmBuffer + 权重预处理 |
| C++ API | 能画出 sym_buffer slice 与 workspace 布局 |
| Kernel | 能分段说明 dispatch / L1+SwiGLU / L2 / combine |
| 计算 / 通信 | 能说明 L1/L2 shape、SwiGLU 位置、sym_buffer、dispatch **pull** 与 **wave overlap** 语义；计算/通信自检清单全部勾选 |
| 设计动机 | 能解释论文 §3.1：为何 comm 可被 compute hide、与 Comet/DeepEP baseline 的差异 |
| 架构限制 | 明确 Mega MoE 仅 SM100 |
| 测试 | 理解 test_mega_moe 结构与 baseline 对比 |

**全部阶段完成后**：见 [06-resources.md](./06-resources.md) 总检查清单；bit-wise 研究见 [07-bitwise-alignment.md](./07-bitwise-alignment.md)。
