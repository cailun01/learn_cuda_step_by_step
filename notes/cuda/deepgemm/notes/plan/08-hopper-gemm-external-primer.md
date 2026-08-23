# Hopper GEMM 外部导读：H100 Worklog 与 DeepGEMM 对照

> **定位**：DeepGEMM 源码学习的**补充材料**——用一篇「从零写 BF16 GEMM 并超越 cuBLAS」的外部 worklog（/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md），建立 Hopper kernel 的硬件直觉，再对照 DeepGEMM 源码阅读。  
> **适用阶段**：第 1–2 阶段（脚手架 + SM90 FP8 GEMM）；读 `sm90_bf16_gemm.cuh` / `sm90_fp8_gemm_1d2d.cuh` 前或并行阅读均可。  
> **结论先行**：**值得读，帮助很大**；但它是「Hopper GEMM 入门/对照教材」，**不能替代** DeepGEMM 自己的 notes 与源码。

---

## 1. 材料来源

| 项 | 内容 |
|----|------|
| **标题** | *Outperforming cuBLAS on H100: a Worklog* |
| **作者** | Pranjal Shankhdhar（2024-11） |
| **原文** | [cudaforfun.substack.com](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) |
| **代码** | [github.com/pranjalssh/fast.cu](https://github.com/pranjalssh/fast.cu) |
| **本地副本** | `/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md` |
| **前置** | Simon Boehm 的 [CUDA Matrix Multiplication from scratch](https://siboehm.com/articles/22/CUDA-MMM)（A6000 / 通用分块直觉） |

**Blog 在做什么**：在 H100 上迭代实现 **BF16 GEMM**（典型 M=N=K=4096），从 Simon 算法的 ~4% cuBLAS 性能，逐步堆到 ~107% cuBLAS。单文件、无依赖、教学向。

---

## 2. 为什么对学 DeepGEMM 有帮助

DeepGEMM 的 Hopper kernel（BF16 与 FP8）与这篇 blog 在**主干架构**上高度同构。Blog 逐步解释「为什么要加某个机制」；DeepGEMM notes 往往默认你已具备这些直觉——这篇 worklog 正好补缺口。

### 2.1 Blog 优化 ↔ DeepGEMM 对照表

| Blog 章节 / 优化 | DeepGEMM 对应 |
|------------------|---------------|
| **Kernel 2**：WGMMA（128 线程 warpgroup） | `ptx/wgmma.cuh`、`mma/sm90.cuh`、`WGMMA::wgmma` |
| **Kernel 2**：TMA load + smem swizzle | `common/tma_copy.cuh`、`cute::TmaDescriptor`、`kSwizzleAMode/BMode` |
| **Kernel 2**：CUDA barrier + `expect_tx` | `ClusterTransactionBarrier`、`full.arrive_and_expect_tx` |
| **Kernel 4**：Warp Specialization（Producer/Consumer） | TMA warpgroup vs Math warpgroup（`warp_idx >= kNumMathThreads/32`） |
| **Kernel 4**：多 stage 环形缓冲（`QSIZE`） | `kNumStages` 个 A/B(/SFA) buffer + `stage_idx` 轮转 |
| **Kernel 7**：PTX barrier + **`phase` 0/1** | `advance_pipeline` 中 `phase ^= (stage_idx == 0)`；`wait(phase)` / `wait(phase^1)` |
| **Kernel 5**：`setmaxnreg` 分寄存器预算 | **BF16**：`dealloc<48>` / `alloc<248>`（`sm90_bf16_gemm.cuh`）；**FP8 1D2D**：TMA=`40`，Math=`248`/`232`（随 `kNumMathThreads`） |
| **Kernel 6**：Persistent kernel（grid = num_sms） | `sched::Scheduler` + `while (get_next_block(...))` |
| **Kernel 6**：L2 友好的 tile 调度 | Scheduler 的 L2 cache tile 遍历（blog 用分组/Hilbert，**思路一致**） |
| **Kernel 8**：Thread Block Cluster + TMA multicast | `kNumTMAMulticast`、`cluster_sync`、`empty.arrive(target_cta)` |
| **Kernel 10**：STSM + TMA async store | Epilogue：`SM90_U32x2_STSM_N` → `SM90_TMA_STORE_2D` |
| **Kernel 9**：WGMMA accumulate 标志（跳过 memset） | `kWithAccumulation`、首次 tile 的 accum 初始化策略 |

### 2.2 与 DeepGEMM 源码文件的对应关系

| 先读 Blog 章节 | 再读 DeepGEMM 文件 | 重点行段 |
|----------------|-------------------|----------|
| Kernel 2–3（TMA + WGMMA 基础） | [`sm90_bf16_gemm.cuh`](../../deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh) | L144–269：TMA/Math 分叉、K 循环、WGMMA |
| Kernel 4（warp specialization + pipeline） | 同上 + [`sm90_fp8_gemm_1d2d.cuh`](../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh) | L122–209 TMA；L210–352 Math |
| Kernel 6–11（persistent + store） | `sm90_bf16_gemm.cuh` epilogue 段；FP8 见 1d2d L353–439 | STSM swizzle、TMA store D |
| Kernel 8（cluster/multicast） | 两 kernel 中 `kNumTMAMulticast > 1` 分支 | `empty_barrier_arrive`、`cluster_sync` |
| —（FP8 特有，blog 无） | `sm90_fp8_gemm_1d2d.cuh` | SFA/SFB、scale promotion、1D2D recipe |

**建议**：读 DeepGEMM 时，**先 `sm90_bf16_gemm.cuh`，再 `sm90_fp8_gemm_1d2d.cuh`**。BF16 路径与 blog 最接近；FP8 在此基础上多了 block scaling 层。

---

## 3. 局限：Blog 教不会 DeepGEMM 的全部

| 维度 | Blog | DeepGEMM |
|------|------|----------|
| **抽象层** | 单文件、手写 PTX | CUTLASS/CuTe 封装 + 自研 `ptx/`、`mma/` |
| **数据类型** | BF16 GEMM | FP8/FP4 + BF16/FP32 输出；block scaling |
| **场景** | 大方阵 M=N=K=4096 | Normal / Grouped / Masked / K-grouped / Batched / MoE |
| **编译** | 静态 CUDA 工程 | **JIT**：shape、tile、stage 编译期特化 |
| **调度** | 手写 tile 顺序（含 Hilbert） | `scheduler/gemm.cuh` + heuristics 选参 |
| **Epilogue** | 相对直接的 store 映射 | swizzle 寻址较复杂（`atom_offset`、`col ^= row % ...`） |

以下 DeepGEMM 独有内容，**必须读 repo**，blog 帮不上：

- JIT：`generate_impl` → cache → launch（见 [02-phase1-scaffolding.md](./02-phase1-scaffolding.md)）
- Grouped GEMM：`m_indices` / `masked_m`、scheduler 变体（见 [03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md)；[`notes/blog/2.md`](../blog/2.md) 为外部下载原文，API/路径可能过时）
- FP8 scaling：SFA/SFB layout、scale promotion（见 [05a-sm90-fp8-gemm-principles.md](../source_code/kernels/05a-sm90-fp8-gemm-principles.md)）
- CuTe API 映射（见 [05c-sm90-fp8-1d2d-cutlass-cute-usage.md](../source_code/kernels/05c-sm90-fp8-1d2d-cutlass-cute-usage.md)）

---

## 4. 推荐阅读顺序

```text
Simon blog（A6000：分块、smem、寄存器累加）
    ↓
H100 Worklog（Hopper 原语 + 逐步优化动机）     ← 本文档
    ↓
DeepGEMM sm90_bf16_gemm.cuh（结构最接近 blog）
    ↓
DeepGEMM sm90_fp8_gemm_1d2d.cuh + 05a/05b notes（加 FP8 / scaling / 逐行导读）
    ↓
Grouped GEMM、scheduler、JIT heuristics（plan 第 1–2 阶段）
```

### 4.1 Blog 分段 ↔ 源码对照（实操清单）

| 顺序 | 读 Blog | 然后打开 DeepGEMM | 对照什么问题 |
|------|---------|-------------------|--------------|
| 1 | Quick recap + Kernel 1–2 | `sm90_bf16_gemm.cuh` L70–120 | smem 布局、barrier 初始化、TMA prefetch |
| 2 | Kernel 2 TMA + Kernel 3 大 tile | L144–196 / L218–269 | TMA warpgroup 发 copy；Math 侧 WGMMA 内层 K 循环 |
| 3 | Kernel 4 Warp Specialization | FP8 `1d2d.cuh` L161–209 vs L210+ | 为何 TMA/Math **不同 warpgroup**；`full`/`empty` 握手 |
| 4 | Kernel 7 Faster barriers（phase） | 两 kernel 的 `advance_pipeline` | `phase` 为何 0/1 翻转；与 `stage_idx` 关系 |
| 5 | Kernel 5 setmaxnreg | L123–125、L144–146、L205–206 | TMA 少寄存器、Math 多寄存器 |
| 6 | Kernel 6 Persistent + L2 | `scheduler/gemm.cuh` | `grid = num_sms`；tile 遍历与 L2 局部性 |
| 7 | Kernel 8 Cluster + multicast | `kNumTMAMulticast` 分支 | 跨 CTA 的 `empty.arrive(target_cta)` |
| 8 | Kernel 10 Async stores | Epilogue（BF16 / FP8 L353–439） | STSM → TMA store；swizzle layout |
| 9 | — | FP8 独有：SFA/SFB、promotion | Blog **无对应**，读 05a/05b |

### 4.2 与 DeepGEMM 内部 notes 的分工

| 材料 | 回答的问题 |
|------|------------|
| **本篇（H100 Worklog）** | 「Hopper 上高性能 GEMM **为什么**要 TMA/WGMMA/分叉/persistent？」 |
| **[05a 原则篇](../source_code/kernels/05a-sm90-fp8-gemm-principles.md)** | DeepGEMM FP8 kernel **设计原则**与开发思路 |
| **[05b 逐行导读](../source_code/kernels/05b-sm90-fp8-1d2d-line-by-line.md)** | `sm90_fp8_gemm_1d2d.cuh` **每一行在干什么** |
| **[05c API 索引](../source_code/kernels/05c-sm90-fp8-1d2d-cutlass-cute-usage.md)** | CuTe/CUTLASS 符号查表 |
| **[03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md)** | 第 2 阶段系统学习路径 |

**一句话**：Worklog 建立硬件直觉；05b 建立代码地图；两者配合比单独啃源码效率高。

---

## 5. Blog 核心概念速查（读 DeepGEMM 时会反复遇到）

### 5.1 WGMMA

- **128 线程 = 1 warpgroup = 4 warp** 协作一条 Tensor Core 指令。
- 典型形状：`m64n{8..256}k16`，BF16×BF16 → FP32 accum。
- DeepGEMM 通过 `mma::sm90::BF16MMASelector` / `FP8MMASelector` 按 `BLOCK_N` 选指令形状。

### 5.2 TMA

- 单线程（elected）发起 **bulk copy**，硬件异步搬运；需 **mbarrier** 等待完成。
- smem layout 须与 WGMMA / TMA descriptor 的 **swizzle 模式**一致（通常 128B）。
- DeepGEMM Host 侧建 `TmaDescriptor`，Device 侧 `tma::copy`。

### 5.3 Producer–Consumer Pipeline

```text
TMA:  empty.wait(phase^1) → copy A/B → full.arrive_and_expect_tx
Math: full.wait(phase)     → WGMMA   → empty.arrive
      advance_pipeline (stage_idx++, 必要时 phase ^= 1)
```

与 blog Kernel 4 的 `full[]` / `empty[]` 环形队列**同一模式**；DeepGEMM 用 CuTe/CUTLASS 的 `ClusterTransactionBarrier` 封装。

### 5.4 Persistent Kernel

- `grid.x = num_sms`：每个 CTA 绑定一个 SM，**循环处理多个 output tile**。
- 目的：隐藏 epilogue store 延迟、提高 SM 利用率。
- DeepGEMM：`scheduler.get_next_block(m_block_idx, n_block_idx)` 在 `while` 内反复取任务。

### 5.5 Warp Specialization + 寄存器预算

- TMA 侧：`warpgroup_reg_dealloc`（少寄存器）。
- Math 侧：`warpgroup_reg_alloc`（多寄存器，避免 WGMMA pipeline 因 spill 串行化）。
- 对应 blog Kernel 5 的 `setmaxnreg.inc/dec`。
- DeepGEMM 数值因 kernel 而异：**BF16** TMA=`48`；**FP8 1D2D** TMA=`40`；Math 常为 `248`/`232`（随 `kNumMathThreads`）。

---

## 6. 自检清单（读完 Blog + 对照 BF16 kernel 后）

- [ ] 能解释 WGMMA 为何需要 128 线程，而非单 warp
- [ ] 能说明 TMA 为何由单线程发起、其余线程如何等待
- [ ] 能画出 `full` / `empty` 双 barrier 的一轮 K-block 握手
- [ ] 能解释 `phase` 0/1 与多 stage 环形缓冲的关系
- [ ] 能说明 persistent scheduler 与「一 tile 一 CTA」的区别
- [ ] 能指出 DeepGEMM 中 TMA warpgroup 与 Math warpgroup 的分叉条件（`warp_idx`）
- [ ] 能说明 blog **未覆盖**的三块：JIT、Grouped GEMM、FP8 scaling
- [ ] 已打开 `sm90_bf16_gemm.cuh` 对照至少 Kernel 2–4、7–8、10 对应段落

---

## 7. 相关链接

### 外部

- [Outperforming cuBLAS on H100（Substack）](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)
- [fast.cu（GitHub）](https://github.com/pranjalssh/fast.cu)
- [Simon：CUDA Matrix Multiplication from scratch](https://siboehm.com/articles/22/CUDA-MMM)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [PTX ISA（WGMMA / TMA / mbarrier）](https://docs.nvidia.com/cuda/parallel-thread-execution/)

### DeepGEMM 内部

| 类型 | 路径 |
|------|------|
| BF16 kernel | [`deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh`](../../deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh) |
| FP8 1D2D kernel | [`deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`](../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh) |
| Scheduler | [`deep_gemm/include/deep_gemm/scheduler/gemm.cuh`](../../deep_gemm/include/deep_gemm/scheduler/gemm.cuh) |
| 第 2 阶段计划 | [03-phase2-fp8-sm90.md](./03-phase2-fp8-sm90.md) |
| 资源索引 | [06-resources.md](./06-resources.md) |
| Grouped GEMM 策略 | [03-phase2 §2.3](./03-phase2-fp8-sm90.md)；可选对照 [notes/blog/2.md](../blog/2.md)（外部原文，可能过时） |

---

*文档版本：与 DeepGEMM notes/plan 系列配套；基于 2026-07 对 H100 Worklog 与 DeepGEMM SM90 kernel 的对照整理。*
