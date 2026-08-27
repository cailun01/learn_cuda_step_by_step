# 08 — `sm90_bf16_gemm.cuh` 整体流程

> **定位**：先把 SM90 BF16 kernel 的**控制流**走通，不逐行抠 STSM（`stmatrix` 写 smem 的地址公式）/ grouped / JIT。  
> **源码**：[`DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh`](/home/cailun/codes/deep_learning/mlsys/deepseek_ai/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh)（`sm90_bf16_gemm_impl`，约 389 行）  
> **Host 发射**：`DeepGEMM/csrc/jit_kernels/impls/sm90_bf16_gemm.hpp`（`sm90_bf16_gemm`）  
> **对照**：[`deep_gemm_sm90_bf16_vs_fast_cu.md`](../../../deep_gemm_sm90_bf16_vs_fast_cu.md)（与 fast.cu Kernel 2–12 的优化项对照）  
> **计划里的位置**：[08-hopper-gemm-external-primer.md](../../plan/08-hopper-gemm-external-primer.md) 建议 **先本篇、再 FP8 1D2D**（05 / 05b）

---

## 0. 这份 kernel 用了哪些提速手段

行号均指 `sm90_bf16_gemm.cuh`。下文 **「本文件 / 本 `.cuh` / 这份 kernel」均指这份源码**（`sm90_bf16_gemm_impl`）；这篇笔记称 **「本篇」**。  
fast.cu 逐项对照见 [对照笔记](../../../deep_gemm_sm90_bf16_vs_fast_cu.md)。  
收录 blog 里和本 `.cuh` 对得上的「为什么」，已并入下表（出处写 `blog/N` = [`notes/blog/N.md`](../../blog/)）。多数 blog 写的是旧版 FP8 `fp8_gemm.cuh` / `1d2d`，**骨架与 BF16 相同**；只属于 FP8 scale / grouped / SM100 的不并入，见 §0.6。  
Colfax CUTLASS 三篇（WGMMA / Pipeline / Persistent+Stream-K）对照见 **§0.7**。

核心不是「把 GEMM 写快一点」，而是 **整条通路都走 Hopper 专用指令，再把 Load / MMA / Store 叠起来**：

```text
GMEM A,B  --TMA Load-->  smem_a/b[stage]  --WGMMA-->  reg accum  --STSM-->  smem_d  --TMA Store-->  GMEM D
              ↑                ↑ full/empty 多 stage 重叠 ↑                    ↑ bulk-group 跨 tile 重叠
```

### 0.1 硬件原语（不用标量 load/store/mma 模拟）

| 手段 | 解决什么 | 源码 |
|------|----------|------|
| **TMA Load** | 一条线程发起，硬件按 tile 把 A/B 从 GMEM 搬进 smem；带 swizzle，带宽远好于 `ld.global`。TMA 直接落到 smem、WGMMA 用 SS（A/B 都在 smem），中间不用再搬进寄存器，kernel 才能写短（[blog/10](../../blog/10.md)） | L182–193 `tma::copy`；`__grid_constant__` `tensor_map_a/b`（L41–43） |
| **WGMMA（SS）** | 128 线程一个 warpgroup 异步喂 Tensor Core。指令名里的 **SS / RS** 表示 A、B 从哪读：第一位是 A，第二位是 B（B **只能**是 S）。**S = shared memory，R = register**。本路径是 **SS**（A、B 都在 smem，用描述符，不用先 `ld.shared`）。**RS** 是 A 在寄存器、B 在 smem（例如要在寄存器里对 A 做 dequant 才会用）。BF16 原子：`M=64`、`N` 为 8 的倍数、`K=16`（[Colfax P1](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md)） | L59 `BF16MMASelector` → `MMA_64xNx16_F32BF16BF16_SS`；L256–263 |
| **smem 描述符，不把 A/B 搬进寄存器** | WGMMA 的 A/B「fragment」是对着 smem 的 64-bit matrix descriptor，不是 `ld.shared` 后再 mma（[Colfax P1](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md)） | L213–216 `make_gmma_desc`；每步只改 lo（L258–261） |
| **WGMMA 异步三件套** | `wgmma` 在 async proxy 里跑，必须 `arrive → 发一批 mma → commit_group → wait_group`。缺了会竞态或被编译器串行化变慢（[Colfax P1](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md)）。同一次 `commit` 里多条 `wgmma` 共用同一 `accum`，中间不必再 fence | L251–269 `warpgroup_arrive` / `commit_batch` / `wait<0>`，两侧还有 `warpgroup_fence_operand` |
| **TMA 加载则不必 `fence.proxy.async`** | 普通 `ld.global`+`st.shared` 写完 smem 要 `fence_view_async_shared` 才能给 WGMMA 看；TMA 本身走 async proxy，mainloop 里可以省（[Colfax P1](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md)） | 主循环无 `fence_view_async_shared`；barrier 初始化后有 `fence_barrier_init`（L117） |
| **STSM（`stmatrix`）** | WGMMA 的 `accum` 排布已经是 8×8 fragment；`stmatrix` 按同一套布局写入 `smem_d`，不必先重排再 `st.shared`（[blog/20](../../blog/20.md)、[blog/14](../../blog/14.md)） | L334–338 `SM90_U32x2_STSM_N`（非 BF16 才退回 L351 `st.shared`） |
| **写回 swizzle + TMA 反解** | 若按行连续写 smem，相邻 lane 打同一 bank（可到 16-way conflict）。`col ^= row` 把相邻 lane 错开到不同 bank group；TMA Store 按同一 swizzle **自动反解**成逻辑布局再写 HBM（[blog/26](../../blog/26.md)） | L305–327 地址；L362–375 `SM90_TMA_STORE_2D`。有可选 `c` 时改 `TMA_REDUCE_ADD_2D`（L370–371） |

### 0.2 把延迟藏进重叠

| 手段 | 解决什么 | 源码 |
|------|----------|------|
| **Warp specialization** | 搬和算对寄存器/发射槽需求不同：拆开后才能 `setmaxnreg` 偏给 Math（[blog/6](../../blog/6.md)、[blog/7](../../blog/7.md)） | L144 走 TMA；L204 走 Math |
| **TMA 侧必须 128 线程** | `setmaxnreg.aligned` **要求 4 个 warp 一组**。真正发 TMA 只需 1 条线程，多出来的 127 人是为了合法地改寄存器配额（源码旧注释，[blog/4](../../blog/4.md)、[blog/7](../../blog/7.md)） | L148–151；`kNumTMAThreads >= 128` |
| **多 stage 环形缓冲 + `full`/`empty`** | 「喂饱 Tensor Core」：LOAD 与 MMA 重叠（[Colfax P2](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part2_Efficient_GEMM_kernel_designs_with_Pipelining.md) 的 acquire/release + phase）。实现是手写 mbarrier，**没用** CUTLASS `PipelineTmaAsync` 类，语义相同：`full`/`empty`、`stage` 模 N、绕回翻 `phase` | smem L94–106；`advance_pipeline` L136–142；TMA L165–194；Math L245–272 |
| **轻量 barrier** | `full`：`init(1)` + `expect_tx`，硬件 `complete_tx` 减字节，TMA 异步搬完才放行。`empty`：每个 math warp 只 `lane 0` arrive，所以 `init(kNumMathThreads/32)`（[blog/10](../../blog/10.md)） | L112–113、L194、L229–235 |
| **Persistent CTA** | grid = `num_sms`，`while (get_next_block)`。[blog/10](../../blog/10.md) 列了三条理由：① **CTA 数 = SM 数，可留给别的 kernel 并行**（传统 `grid=ceil(M/BM)×ceil(N/BN)` 一块一 CTA，4K×4K 就能 1024 个 CTA，占满 132 SM）；② 软件决定 tile 顺序，L2 更友好；③ grouped GEMM 各组 M 不同，固定 CTA 数更好调度。①② 本 BF16 Normal 路径都用；③ 是 grouped | L154 / L218；L288–290 `tma_store_wait<0>` 等上一块 Store |
| **L2 友好调度** | 同时在算的 C tile 尽量共享同一段 A 或 B | L132 `Scheduler` → `get_swizzled_block_idx`（8/16 分组） |
| **少开 SM / 对齐 wave** | Host 不总是用满全部 SM：按 tile 数反推 `num_min_sms`，减少最后一个 wave 的空转，注释写 **less L2 cache usage and less GPU frequency drop**（[blog/14](../../blog/14.md)） | 不在 `.cuh`；`heuristics/sm90.hpp`，结果进 `kNumSMs` / `LaunchArgs` |
| **Cluster + TMA multicast** | 2 个 CTA 共享一次 TMA。启发式里常见门槛是 **M 较大（旧码 `m>=512`）且合法** 才开，并选 multicast 在 A 还是 B（[blog/14](../../blog/14.md)）。边界/奇数行可退回 `num=1`（[blog/20](../../blog/20.md) 薄封装，便于 ragged tile） | L157–159；L182–193；L121 `cluster_sync` |
| **合并 stage** | stage 很多时合成更长的 `BLOCK_K`，少做 `warpgroup_wait<0>` | L47–56；L245–269 仍是一次 wait |

### 0.3 寄存器、占用、编译期消掉分支

| 手段 | 解决什么 | 源码 |
|------|----------|------|
| **寄存器重分配** | TMA 几乎不用寄存器，Math 要养 `accum[]` + STSM。`dealloc<48>` / `alloc<248\|224>`（底层 `setmaxnreg.dec/inc`） | L124–125、L146、L206 |
| **`__launch_bounds__(…, 1)`** | 每 SM **只驻 1 个 CTA**（默认驱动可能塞多个）。编译器因此敢把寄存器分满；再配合 persistent，是显式占资源，而不是丢 1024 个 block 给驱动排（[blog/7](../../blog/7.md)） | L38 |
| **JIT 特化 + `if constexpr`** | 静态编译更快但不灵活（BM 写死 256 对小 M 不合适）。JIT：**按当前 shape 寻参 → 编译一份特化 cubin → 文件缓存**，同 shape 不再编（[blog/14](../../blog/14.md)） | 模板 L27–37；`SHAPE_*` L63–66；major 二选一 L182–193 |
| **描述符只改低 32 位** | 64-bit WGMMA 描述符，换 stage / K 小步只改 `reg32_[0]` | L213–216、L241–261 |
| **`__shfl_sync` 统一编号** | 让 `warp_idx` / 描述符 lo 进全 warp 同一寄存器，少 diverged move | L78、L209、L215–216 |
| **`#pragma unroll`** | K 内层、fence、STSM 循环打开 | L248–269、L297–339 |
| **Prefetch tensormap** | 第一次 TMA 前把 128B 描述符拉进近层 cache | L81–86 |
| **smem 1024B 对齐** | PTX GMMA 描述符：128B swizzle 时，矩阵在 smem 的起点必须 1024B 对齐，base offset 才能为 0（[blog/20](../../blog/20.md)） | L89–92 |
| **`cudaGridDependencySynchronize`** | PDL：和前一个 grid 在 SM 级重叠；与 persistent「CTA 数可控」是同一套占用故事（[blog/10](../../blog/10.md) ①） | L128 |

### 0.4 Host 侧、不在 `.cuh` 里但决定快慢的

来自 [blog/14](../../blog/14.md) 的寻参规则（实现在 `heuristics/sm90.hpp`，数字随仓库可能变，看「原则」）：

| 手段 | 原则 |
|------|------|
| **tile / stage** | 枚举合法 `BLOCK_M/N`；stage 从大到小试，**smem 装得下就取最大**（常见上限约 12，且不超过 `ceil(K/BK)`） |
| **swizzle 宽度** | 输出按 `BLOCK_N` 优先 128B，其次 64B、32B；装不下再 padding。例：BN=64/128 → 128B |
| **multicast** | cluster ≤ 2；M 够大且对齐合法才开，并选 A 侧或 B 侧 |
| **`num_sms`** | 先按满 SM 算 wave，再反推 `num_min_sms`（并对齐 multicast），减少尾 wave、降 L2 压力和降频 |
| **三份 tensor map** | Host `make_tma_a/b/cd_desc` 编好再下发 |
| **JIT 缓存** | NVCC 或 NVRTC（`DG_JIT_USE_NVRTC`）把 cubin 写到文件；同 key 直接 load |

### 0.5 这份代码没有用的

| 常见手段 | 本 `.cuh`（`sm90_bf16_gemm.cuh`，不是这篇笔记） |
|----------|--------|
| Hilbert 跨 tile group（fast.cu K11） | 无；只有矩形 8/16 swizzle |
| 寄存器直写 GMEM / `__stwt`（fast.cu K9） | 无；写回必须经过 `smem_d` + TMA |
| 首条 `wgmma` 的 `ScaleD=0` 省清零（fast.cu K9） | 无；`accum[] = {0}`，循环里一律 `wgmma(..., 1)`（L221、L262） |
| **Stream-K / Split-K**（Colfax P3） | **无。** 不沿 K 把同一输出 tile 拆给多个 CTA，也就没有 GMEM workspace 上的 turnstile reduce。尾 wave 靠 persistent + `num_min_sms` 减轻，不靠把 K 切碎 |
| **Ping-pong 调度**（Colfax P1/P2 提到的 CUTLASS 高级形态） | **无。** 两个 math warpgroup 时是 **cooperative**：沿 M 分块一起算同一 tile（`math_wg_idx`、`WAVE_BLOCK_M`），不是一组 MMA、另一组交错写 epilogue |
| **Ampere 式 multistage（同一 warp 又搬又算）**（Colfax P2） | **不用。** Hopper 上走 warp specialization；TMA 几乎不占寄存器，再加 `setmaxnreg`，WS 更合适（P2 原文三点理由本 `.cuh` 全具备） |
| **`cute::gemm` / TiledMMA / CUTLASS `Pipeline*`** | **不用。** 自己调 `WGMMA::wgmma` + 手写 `full`/`empty`，不走 CuTe 统一接口 |

### 0.6 收录 blog 扫过：并入了什么、跳过什么

| 并入 §0 的篇 | 补上的「为什么」 |
|---------------|------------------|
| [10](../../blog/10.md) | persistent 三条理由；TMA+SS 使代码短；`expect_tx` vs `empty` 的 arrive 次数 |
| [14](../../blog/14.md) | JIT=寻参+编译+缓存；max stage；min SM / 降频；swizzle 档位；STSM |
| [20](../../blog/20.md) | 1024B ↔ 128B swizzle 的 GMMA 描述符规则；STSM 与 WGMMA fragment 对齐 |
| [26](../../blog/26.md) | STSM swizzle 消 bank conflict；TMA Store 反解 |
| [4](../../blog/4.md)、[7](../../blog/7.md) | `setmaxnreg.aligned` 必须 4 warp；`launch_bounds(...,1)` 帮编译器分寄存器 |
| [6](../../blog/6.md) | warp 分工是为了资源需求不同 |

| 扫过、本篇不并入 | 原因 |
|------------------|------|
| [1](../../blog/1.md)、[3](../../blog/3.md)、[9](../../blog/9.md) | 科普 / 问答，手段表已覆盖 |
| [2](../../blog/2.md)、[15](../../blog/15.md) | grouped GEMM 布局，本篇只跟 Normal |
| [5](../../blog/5.md)、[6](../../blog/6.md) 后半、[11](../../blog/11.md) | FP8 1×128 / 128×128 scale，本 kernel 无 SFA/SFB |
| [13](../../blog/13.md) | 改 DeepGEMM 做 W4A8，不是在读这份 `.cuh` |
| [19](../../blog/19.md) | Host API / JIT wrapper，见 scaffolding |
| [21](../../blog/21.md) | SM100 Mega MoE |
| [8](../../blog/8.md)、[12](../../blog/12.md)、[16–18](../../blog/16.md)、[22–25](../../blog/22.md)、[27](../../blog/27.md) | 重复走读、旧路径或别的架构；有用的句子已并进 10/14/20 |

### 0.7 Colfax CUTLASS 三篇：DeepGEMM 用了没有

原文：[P1 WGMMA](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md) · [P2 Pipeline](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part2_Efficient_GEMM_kernel_designs_with_Pipelining.md) · [P3 Persistent / Stream-K](../../../../colfax_research/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs/CUTLASS_Tutorial_part3_Persistent_Kernels_and_Stream-K.md)。  
三篇的层次就是「由内而外」：原子 → 单 CTA 流水 → 整 grid 调度。本 `.cuh` 走的是同一条 Hopper 主路，实现更瘦。

| Colfax 手段 | 本 `.cuh`（`sm90_bf16_gemm.cuh`，不是这篇笔记） | 对应 |
|-------------|--------|------|
| **P1** WGMMA 原子 `m64nNk16`、SS、B 必须 smem | **有** | `BF16MMASelector`；`K=16` |
| **P1** smem 布局受 swizzle 约束（32/64/128B atom） | **有** | `kSwizzleA/B/DMode` + 1024B 对齐；不用 CuTe `Layout_*_SW128_Atom`，Host 选 mode、device 手算地址 |
| **P1** A/B 用 matrix descriptor，不是寄存器副本 | **有** | `make_gmma_desc` + 改 lo |
| **P1** `warpgroup_arrive` / `commit_batch` / `wait<N>` | **有** | `wait<0>`（不留 in-flight group 去做别的事；P1 说 `N>0` 是 FA3 那种重叠） |
| **P1** TMA 加载则 mainloop 不用 `fence.proxy.async` | **有** | 见 §0.1 |
| **P2** 「喂饱 Tensor Core」：LOAD∥MMA | **有** | 多 stage + `full`/`empty` |
| **P2** 双缓冲 / N-stage，phase 翻转 | **有** | `advance_pipeline` 等价 `PipelineState++` |
| **P2** Warp specialization + 单线程 TMA + `elect_one_sync` | **有** | L144 / L150 |
| **P2** `setmaxnreg` 把寄存器偏给 consumer | **有** | `dealloc<48>` / `alloc<248\|224>`（P2 举例 24/240；数字不同、原则相同） |
| **P2** `__shfl_sync` 统一 warp/wg 编号 | **有** | L78、L209 |
| **P2** epilogue 在 consumer、可用 TMA Store | **有** | Math 侧 STSM + TMA Store |
| **P2** Hopper 上 WS 优于 Ampere multistage 的三点（TMA 省寄存器、WGMMA 读 smem、`setmaxnreg`） | **三点都具备** | 所以走 WS，不走「同一 warp 又搬又算」 |
| **P2** Ping-pong（两组 consumer 交错 MMA / epilogue） | **无** | 256 math 时是 cooperative 分 M |
| **P2** CUTLASS `PipelineTmaAsync` | **无** | 手写一对 mbarrier 数组 |
| **P3** Persistent + tile scheduler，grid = `#SM` | **有** | `while (get_next_block)` |
| **P3** wave quantization（tile 数除不尽 SM → 最后一波空转） | **部分有** | persistent 保证顺序；Host `num_min_sms` 减尾波。**没有**把 9 个 tile 均成 2.25 波的 Stream-K |
| **P3** Data-parallel 轮转发 tile | **有** | `next = iter * num_sms + blockIdx.x`，再 swizzle |
| **P3** Split-K / Stream-K / Hybrid Stream-K | **无** | 不拆 K、无 workspace reduce |
| **P3** threadblock raster / swizzle 提高 L2 | **有** | `get_swizzled_block_idx` 的 8/16（CUTLASS 常用 1/2/4/8，数字不同） |
| **P3** cluster + TMA multicast，同一行/列的 tile 尽量进同一 cluster | **有（简化）** | cluster ≤2；调度会把 multicast 对不齐的尾巴拆开（`is_tma_multicast_valid`） |
| **P3** persistent 重叠各 CTA 的 prologue/epilogue | **部分有** | 同一 CTA 上：上一块 TMA Store 与下一块 Load/MMA 重叠（`tma_store_wait`） |

一句话：Colfax 教的 Hopper 标准配方（WGMMA SS + TMA 流水 + WS + persistent + L2 swizzle + 小 cluster）这份 kernel **都用了**；CUTLASS 再往上的 **Stream-K、ping-pong、Pipeline 模板** 没要。

---

本篇其余部分只走控制流：一个 CTA 里谁在干活、每个 k-block 谁等谁、算完一块 tile 之后怎么写回。

**本篇用语（第一次出现）**

| 词 | 含义 |
|----|------|
| **STSM** | Store Matrix。PTX `stmatrix`：按 Tensor Core 的 fragment 布局，把寄存器里的小矩阵块写入 smem。本 kernel 封装是 `ptx::SM90_U32x2_STSM_N`。比逐元素 `st.shared` 更贴 WGMMA 的寄存器排布，写完才能给 TMA Store 读。本篇不展开它的 swizzle 地址。 |
| **握手** | 生产者/消费者用一对 barrier 互相放行：一方 `arrive`（「我做完了」），另一方 `wait`（「等你做完」）。这里 TMA 与 Math 用 `full`/`empty` 两套 mbarrier 交换同一格 smem 的使用权，不是 `__syncthreads()` 那种全员齐步。 |
| **persistent** | CTA 常驻。代码上只改两处：① Host `grid = num_sms`（不是 `ceil(M/BM)×ceil(N/BN)`）；② device 用 `while (get_next_block)` 反复领 `(m,n)`，而不是 `blockIdx.x` 直接映射成唯一一块。对照见 §9。 |
| **worker** | warp specialization 拆出来的专职角色。不是四个线程，而是几类 warp 各干一件事（prefetch / init barrier / 发 TMA / 做 MMA）。 |
| **`nv_bfloat162`** | CUDA 的打包类型：一个 32-bit 寄存器里放 **2 个 BF16**（类似 `float2`、`half2`）。STSM 一次写入两个这样的寄存器。 |
| **bulk-group** | TMA **Store** 的完成跟踪方式（PTX `cp.async.bulk` 的 `.bulk_group`）。`tma_store_arrive` 提交当前这一组异步写，`tma_store_wait<0>` 等到飞行中的组清零。和 Load 用的 `full`/`empty` mbarrier **不是同一套**。 |
| **prologue（序言）** | kernel 进主循环之前的准备：prefetch、切 smem、init barrier、改寄存器配额、构造 Scheduler。对应英文 **prologue** / preamble，不是 CUDA 关键字。 |
| **k-block** | K 维外层循环的一步：一次搬/算 `BLOCK_K` 长的 A、B 条带。本配置 `K=512`、`BLOCK_K=64` → **8 个 k-block**。下文不再用「档」。 |
| **`full` / `empty`** | 每个 stage 一对应 mbarrier，不是数据队列。`full[s]`：「第 s 格已经有数据」（TMA arrive，Math wait）。`empty[s]`：「第 s 格已经算完、可以再搬」（Math arrive，TMA wait）。 |
| **`kNumAccum`** | 每个 math 线程为一次 WGMMA 准备的 FP32 累加器个数。公式 `M×N/128`：输出 `64×128` 分给 128 个线程 → 每线程 **64** 个 `float`，即 `accum[64]`。 |
| **`elect_one_sync`** | 从当前 warp 的 32 个线程里选出 **1** 个真正执行后面的语句（通常 lane 0）。所以「warp 4 单线程」= warp 4 的 32 人里只有 1 人发指令，其余 31 人跟着 `__syncwarp`。 |
| **desc lo** | WGMMA smem 描述符是 64-bit；`a_desc.reg32_[0]` 是**低 32 位**（low），里面编码当前要读的 smem 地址。换 stage / 换 K 小步时只改这一半。 |
| **SS / RS** | WGMMA 指令后缀：两位分别是 A、B 的来源。**S = smem，R = 寄存器**。B 只能是 S。本 kernel 是 SS。 |

---

## 1. 一句话

一个 CTA = **TMA warp 搬 A/B** + **Math warp 做 WGMMA**，靠 `full` / `empty` 多级环形缓冲重叠；grid 按 SM 数发射，每个 CTA **persistent** 地用 `Scheduler` 反复领 `(m, n)` tile。  
没有 FP8 scale，没有 Hilbert，写回走 STSM（`stmatrix`）→ TMA Store。

```text
GMEM A,B  --TMA Load-->  smem_a/b[stage]  --WGMMA-->  reg accum  --STSM-->  smem_d  --TMA Store-->  GMEM D
                         ↑ full/empty 握手（arrive/wait 交换 smem 格） ↑
```

---

## 2. 本篇先不看什么

第一次跟流程时，把下面当黑盒，看到就跳过：

| 先跳过 | 原因 |
|--------|------|
| `kDoMergeStages`（L47–56） | **作用**：stage 很多时，把若干个 k-block 合成一级、加长每级 `BLOCK_K`，少做几次 `warpgroup_wait<0>`（同步开销）。条件是 `kNumStages_ >= 10`、普通 GEMM、A/B 均为 K-major、仅 1 个 math warpgroup。例：10 级 `BK=64` → 5 级 `BK=128`。本配置 4 级，走不通，先当「未合并」。 |
| `Scheduler` 的 grouped / batched 分支 | 先只跟 `GemmType::Normal` |
| `get_swizzled_block_idx` 的 8/16 | 先当成「线性下标 → `(m_block, n_block)`」 |
| epilogue 里 `col ^= row`（L305–327） | STSM 写入 `smem_d` 时的 **bank swizzle 地址**。只影响「写到 smem 哪一字节」，不影响 TMA↔Math 的 `full`/`empty` 握手。 |
| Host JIT / 启发式搜参 | 只影响模板常量从哪来 |
| FP8 1D2D 的 SFA/SFB | 本 kernel 没有 |

`utils::PatternVisitor` 就是 `smem_a[i]` / `full_barriers[i]` 的下标访问，不是新算法。  
`get_global_idx` 在 Normal 下就是 `block_idx * BLOCK_*`。

---

## 3. 钉死一组数（后面全程用它）

模板参数由 Host JIT 填进 `sm90_bf16_gemm_impl<...>`。为了能在脑子里跑，先固定：

| 量 | 取值 | 说明 |
|----|------|------|
| 类型 | `Normal`，A/B 都是 K-major | 普通 `D = A @ B`（NT：A 是 `[M,K]`，B 是 `[N,K]`） |
| tile | `BLOCK_M=64, BLOCK_N=128, BLOCK_K=64` | `BLOCK_M <= 64` → 启发式给 128 个 math 线程 |
| 线程 | math 128 + TMA 128 = 256 | `__launch_bounds__(256, 1)` |
| stage | `kNumStages=4` | `< 10`，**不**走 merge |
| cluster | `kNumTMAMulticast=1` | 没有 multicast，`__syncthreads()` 即可 |
| 累加 | `kWithAccumulation=false` | 覆盖写 D，不是 reduce-add |
| 问题 | `M=N=256, K=512` | K 维要切成 `512/64 = 8` 个 k-block。smem 只有 4 格（stage 0–3），用完 0,1,2,3 后回到 0，所以 8 个 k-block = **绕环形缓冲两圈**（见 §8） |
| WGMMA | `MMA_64x128x16` | 一条指令算 `64×128`，K 维一次走 **16**（硬件常量，BF16 不是 32）。`kNumAccum = 64×128/128 = 64`：每线程 64 个 `float` 累加器 |

每个 k-block：Math 发 `BLOCK_K / WGMMA::K = 64/16 = 4` 条 `wgmma`，再一次 `warpgroup_wait<0>`。

---

## 4. Host 只做三件事（然后才进入 `.cuh`）

`sm90_bf16_gemm.hpp` 的 `sm90_bf16_gemm`：

1. `get_best_config<SM90ArchSpec>` → `BLOCK_*` / `num_stages` / `num_sms` / cluster。
2. `make_tma_a_desc` / `make_tma_b_desc` / `make_tma_cd_desc` → 三份 `CUtensorMap`。
3. JIT 实例化 `sm90_bf16_gemm_impl<...>`，`LaunchArgs(num_sms, 256, smem, cluster)` 发射。

设备侧看到的参数（L39–43）：

```text
grouped_layout          // Normal 时为 nullptr
shape_m, shape_n, shape_k
tensor_map_a / b / cd   // __grid_constant__，整 grid 共享
```

grid = `num_sms`，不是 `ceil(M/BM) * ceil(N/BN)`。一个 CTA 会算多块 tile。

---

## 5. Kernel 全景

```text
sm90_bf16_gemm_impl<模板...>(grouped_layout, shape_m/n/k, tensor_map_a/b/cd)

每个 CTA（persistent：常驻循环领 tile；grid = num_sms）:
├─ prologue / 序言（进 while 之前，做一次）
│   ├─ warp 4 里 elect 出 1 个线程：prefetch 三份 tensormap
│   ├─ 切分 smem：D | A[4] | B[4] | full[4] | empty[4]
│   ├─ warp 5 里 elect 出 1 个线程：init barrier
│   ├─ __syncthreads()
│   ├─ TMA 侧 dealloc 寄存器 / Math 侧 alloc 寄存器
│   └─ 构造 Scheduler；stage_idx=0, phase=0
│
├─ warp 4–7  TMA 侧（主循环里只有 warp 6 的 1 个线程发 TMA）
│   └─ while scheduler.get_next_block(m, n):
│         for 每个 k-block（本配置 8 次）:
│            empty[s].wait(phase^1)          // 等这格空闲
│            tma::copy A,B → smem_a/b[s]
│            full[s].arrive_and_expect_tx(24KB)  // 宣布这格有数据
│            advance_pipeline                 // k++，stage 环移一格
│
└─ warp 0–3  Math 侧（1 个 128-thread warpgroup，4 个 warp 一起算）
    └─ while scheduler.get_next_block(m, n):     // 必须同样推进
          accum[64] = {0}                    // 每线程 64 个 float
          for 每个 k-block:
             full[s].wait(phase)             // 等这格有数据
             4× WGMMA::wgmma(..., scale_d=1)
             warpgroup_wait<0>
             empty[s].arrive                 // 宣布这格已用完
             advance_pipeline
          STSM accum → smem_d
          TMA Store smem_d → GMEM D
```

**怎么读下面两张图**：prologue 之后 TMA / Math **同时转**，不是一条从上到下的调用链。`full` / `empty` 是「对面那一列在同一格 `s` 上发的信号」。写回只在 Math 把这块 tile 的全部 k-block 算完之后做一次，不在每圈 MMA 后面。

**图 A — 谁和谁同时跑**

```text
每个 CTA 做一次
    prologue: prefetch → 切 smem → init barrier → Scheduler
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
   TMA 侧（warp 6）      Math 侧（warp 0–3）
   自己的 while            自己的 while
   领同一块 (m, n)         领同一块 (m, n)
          │                   │
          │   对同一格 smem[s]  │
          │   用 full/empty 握手 │
          │                   │
          │                   └─ 8 个 k-block 都算完
          │                      才 STSM + TMA Store
          └─ 这块的 8 格都填完，再领下一块 tile
```

两侧 **各自** `while (get_next_block)`。如果一侧漏推，会对不上同一块 `(m, n)`。

**图 B — 一格 `smem[s]` 上的一次握手（一个 k-block）**

左右两列同时往下走；中间是这一格的两扇门。TMA 先写、Math 后算；Math 用完，TMA 才能再写同一格。

```mermaid
sequenceDiagram
    autonumber
    participant T as TMA 侧
    participant Empty as empty[s]
    participant Slot as smem_a/b[s]
    participant Full as full[s]
    participant M as Math 侧

    Note over T,M: 两边同时进 for 每个 k-block，对着同一格 s

    T->>Empty: wait 这格空了吗
    Note over Empty: 第一圈 4 格初始已空，立刻通过
    T->>Slot: tma::copy A,B（GMEM → 这格）
    T->>Full: arrive_and_expect_tx（宣布有数据）

    M->>Full: wait 这格有数据了吗
    M->>Slot: 4× wgmma + wait_group
    M->>Empty: arrive（宣布用完，TMA 才能再写这格）

    Note over M: 这块 tile 的 8 个 k-block 都握完手之后
    M->>M: STSM → smem_d → TMA Store
```

`full` / `empty` 是 **按 stage 下标的两排 barrier**，不是 FIFO 队列：下标 `s` 指同一格 smem（`smem_a[s]` + `smem_b[s]`）。TMA 填满第 s 格就敲 `full[s]`；Math 用完第 s 格就敲 `empty[s]`。

---

## 6. 一个 CTA 里的 worker 分工

这里的 **worker** 是 warp specialization 拆出来的专职角色：同一 CTA 里几类 warp 各干一件事，不是「四个线程」或「四个人」。  
本配置 256 线程 = 8 个 warp。Math 侧 4 个 warp **同一类** worker（一起做 WGMMA）；TMA 侧 4 个 warp 再拆成 **四类** 不同 worker（prefetch / init / 发 TMA / 只减自己的寄存器配额）。

`warp_idx = threadIdx.x / 32`（L78，`__shfl_sync` 让全 warp 拿到同一编号）。  
`kNumMathThreads / 32 = 4`，分界在 warp 4：

| warp | worker | 条件 | 职责 |
|------|--------|------|------|
| 0–3 | Math | `warp_idx < 4` → `else`（L204） | WGMMA + epilogue；`reg_alloc<248>` |
| 4 | Prefetch | `== 4`（L82） | prologue：`elect_one_sync` 后 1 个线程调三次 `prefetch_tma_descriptor` |
| 5 | Barrier init | `== 5`（L109） | prologue：同样 elect 1 个线程做 `full/empty[i]->init` |
| 6 | TMA Load | `== 6`（L150） | **唯一发 TMA Load**：TMA 是「一线程点火、硬件 DMA」，32 人重复发同一笔是浪费；源码注释也写 only one thread |
| 7 | 让出寄存器 | 无独立工作 | 只 `reg_dealloc<48>`（`setmaxnreg` 下调自己的上限），好让 Math 侧 `alloc<248>`。不是把寄存器「送给」某个线程，是 CTA 内重新划分预算 |

TMA 侧占 128 线程，是为了占一个完整 warpgroup 做 `setmaxnreg`，不是 4 个 warp 都在拷数据。注释写明用第三个 TMA warp（相对 math 末尾 +2），避免 `BLOCK_M == 32` 时和 WGMMA 抢 warp 0/1。

为什么主循环只有 warp 6 的 1 个线程干活：`tma::copy` / `cp.async.bulk.tensor` 由**一条线程**发起即可，拷贝引擎自己搬完整块 tile；其余 TMA 侧线程（warp 4/5/7，以及 warp 6 的另外 31 人）在主循环里空转，它们的存在主要是为了寄存器重分配和 prologue 分工。

跟主循环时只盯 **warp 6** 和 **warp 0–3**。

---

## 7. 按源码顺序走

### 7.1 编译期改写（L45–66）

- `kDoMergeStages`：把「很多短 stage」收成「较少、每级 K 更长的 stage」，从而少做 `warpgroup_wait<0>`。本配置为 false → `kNumStagesPerMerge=1`，`BLOCK_K == BLOCK_K_`，`kNumStages == kNumStages_`。条件与例子见 §2 表。
- `WGMMA = BF16MMASelector<BLOCK_N>` → `MMA_64x128x16`：一条 `wgmma` 沿 K 走 **16** 个元素（`WGMMA::K = 16`，Hopper BF16 硬件粒度）。FP8 对应指令是 `K=32`。所以一个 `BLOCK_K=64` 的 k-block 里要发 `64/16=4` 条 `wgmma`。
- `SHAPE_M/N/K != 0` 时用编译期常量覆盖运行时 `shape_*`（JIT 特化）。

### 7.2 prologue（L68–142）

**SMEM 尺寸（本配置）**

| 缓冲 | 公式 | 字节 |
|------|------|------|
| `smem_d` | `align(64×128×2, 1024)` | 16 KB |
| `smem_a[i]` | `64×64×2` | 8 KB × 4 |
| `smem_b[i]` | `128×64×2` | 16 KB × 4 |
| barrier | `full[4] + empty[4]` | 紧跟在 A/B 后 |

地址从低到高：

```text
smem_buffer (__align__(1024))
├─ smem_d          16 KB
├─ smem_a[0..3]     32 KB
├─ smem_b[0..3]     64 KB
└─ full[0..3] | empty[0..3]
```

**barrier 初值（L109–121）**

- `full[i]->init(1)`：每个 stage 只等 **1** 次 arrive（TMA 那条 `arrive_and_expect_tx`）。
- `empty[i]->init(kNumTMAMulticast * kNumMathThreads / 32)`：本配置 `1 * 128 / 32 = 4`，即 4 个 math warp 各 arrive 一次。
- `fence_barrier_init()` 让异步代理看见；然后 `__syncthreads()`（无 multicast）让全体看见。

**pipeline 状态（L134–142）**

```text
stage_idx = 0, phase = 0

advance_pipeline(k_block_idx):   // 一个 k-block 做完后调用
    k_block_idx++                 // 下一个 K 条带
    stage_idx = (stage_idx == 3) ? 0 : stage_idx + 1  // 环形缓冲下标 +1，3 之后回到 0
    phase ^= (stage_idx == 0)     // 只有绕回 0 时翻转奇偶轮
```

`advance_pipeline` 就是 **for 循环的「++」**：同时推进「第几个 k-block」和「用哪一格 smem / 等哪一相 barrier」。没有它，`stage_idx` 会一直停在 0。

`phase` 是 mbarrier 的奇偶轮次：同一格 `stage` 被复用时，要等的不再是上一轮的那次 arrive。

### 7.3 TMA 侧（L144–203）

只有 `warp_idx == 6 && elect_one_sync()` 进入循环。

对每一块 `(m_block_idx, n_block_idx)`：

1. 算 `num_tma_multicast_a/b`。本配置恒为 1，可忽略 `is_tma_multicast_valid`。
2. `num_total_k_blocks = ceil(K / 64) = 8`。
3. 对每个 `k_block_idx`：
   - `empty[s]->wait(phase ^ 1)`：等 Math 释放这一格。第一圈 `phase==0`，等的是相位 1；barrier 初始化后视为空闲，**第一次 wait 立刻过**。
   - 用 `get_global_idx` 得到 `(m_idx, n_idx, k_a_idx, k_b_idx)`。Normal + K-major：就是 `m_block*64`、`n_block*128`、`k_block*64`。
   - `tma::copy` A、B 进 `smem_a[s]` / `smem_b[s]`。K-major 时 inner 维是 K（`copy<BLOCK_K, BLOCK_M/N>`）。
   - `full[s].arrive_and_expect_tx(8KB+16KB = 24576)`：声明还要等这么多 TMA 字节写完；硬件 `complete_tx` 减到 0 后，Math 的 `full.wait` 才过。

循环增量写在 `for` 的第三段：`advance_pipeline(k_block_idx)`，所以是「这个 k-block 做完再推进」，等价于普通 `++k`，另外还转 `stage_idx` / `phase`。

Multicast 收尾（L198–202）本配置不走。

### 7.4 Math 侧主循环（L204–273）

`reg_alloc<248>` 之后，先建 WGMMA 的 smem 描述符（对着 `smem_a[0]` / `smem_b[0]`），描述符低 32 位（`reg32_[0]`，简称 **lo**）用 `__shfl_sync` 广播。之后每个 k-block 只改这个 lo：加上 `stage_idx * (SMEM_*_SIZE / 16)`，让描述符指到当前环形格。

对每一块 tile：

- `accum[64] = {0}`。循环里 `wgmma(..., 1)`，即 `ScaleOut::One`，从第二个 k-block 起往已有结果上累加。没有 fast.cu Kernel 9 那种「第一条 ScaleD=0 省清零」——这里用 `{0}` 清零。
- `WAVE_BLOCK_M = 64`（`BLOCK_M <= WGMMA::M`），所以 `local_idx` 只跑 1 次。
- `do_wgmma_store`：本配置 `BLOCK_M >= 64`，全体 math 都写回。

K 维每一拍：

```text
full[s].wait(phase)
warpgroup_fence_operand(accum)
warpgroup_arrive()
for k in 0..3:                    # BLOCK_K=64，WGMMA::K=16 → 4 条 wgmma
    改 a_desc / b_desc 的 lo       # 低 32 位：指向这一小步的 smem 偏移
    WGMMA::wgmma(a_desc, b_desc, accum, 1)
warpgroup_commit_batch()
warpgroup_fence_operand(accum)
warpgroup_wait<0>()
empty[s].arrive()                 # 仅 lane 0（无 multicast）
advance_pipeline
```

`empty_barrier_arrive`（L229–236）：单播时只有 `lane_idx==0` 对本 CTA arrive。4 个 math warp × 各 1 次 = `init(4)`。

### 7.5 Epilogue（L275–377）——在 Math 侧，不在 TMA 侧

K 走完、`accum` 里是这块 `64×128` 的 FP32 结果：

1. `tma_store_wait<0>`：等**上一块 tile** 的 TMA Store 结束（CTA 是 persistent 的，下一轮还要用同一块 `smem_d`）。
2. `NamedBarrier` 同步参与写回的线程。
3. BF16 路径：寄存器里的 `float` 先收成 **`nv_bfloat162`**（一个 32-bit 寄存器装 2 个 BF16；`__float22bfloat162_rn` 一次转一对 float）。`SM90_U32x2_STSM_N` 再发 `stmatrix.sync.aligned.x2.m8n8.shared.b16`，一次写两个这样的寄存器（即 4 个 BF16）进 `smem_d`。地址按 `kSwizzleDMode` 排列，本篇不展开公式。
4. `tma_store_fence` + 再一次 `NamedBarrier`。
5. `threadIdx.x < BLOCK_N / TMA_D_BLOCK_N` 的线程发 TMA Store：坐标是全局 `(n, m)`。  
   Host 若**没有**传入可选张量 `c`：`kWithAccumulation=false`，`D = A@B`，走 `SM90_TMA_STORE_2D`（覆盖写）。  
   Host 若传入了 `c`（`.hpp` 里 `c.has_value()`）：`kWithAccumulation=true`，要做 **`D = C + A@B`**，走 `SM90_TMA_REDUCE_ADD_2D`（对 GMEM 上已有的 C/D 做硬件加）。「有 C」= 调用方要累加，不是「有输出 D」。然后 `tma_store_arrive()`。

Store 用的是 `tensor_map_cd`，和 Load 的 A/B map 不是同一份。  
完成跟踪走 **bulk-group**：TMA Store 发出后并不立刻结束，硬件把若干笔异步写编成一组；`tma_store_arrive()` 提交当前组，`tma_store_wait<0>()` 等到飞行组数为 0。Load 那条线用 mbarrier 的字节计数（`arrive_and_expect_tx`），Store **不**走 `full`/`empty`。

---

## 8. 一张时间线：一块 tile、8 个 k-block

`K=512` 沿 K 切成 `512/64=8` 段，每段是一个 k-block。smem 环形缓冲只有 4 格，所以：

```text
k-block  0  1  2  3    4  5  6  7
stage    0  1  2  3    0  1  2  3    ← 第二圈复用同一批格子
phase    0  0  0  0    1  1  1  1    ← 绕回 stage 0 时翻转
```

「8 个 k-block、绕 4 格两圈」就是上面这张表。前 4 个 k-block `phase=0`，绕回后 `phase=1`。

| k-block | stage | phase | TMA 在等 | Math 在等 |
|------|-------|-------|----------|-----------|
| 0 | 0 | 0 | `empty[0]` 相位 1（初值，立刻过） | `full[0]` 相位 0 |
| 1 | 1 | 0 | `empty[1]` 相位 1 | `full[1]` 相位 0 |
| 2 | 2 | 0 | `empty[2]` 相位 1 | `full[2]` 相位 0 |
| 3 | 3 | 0 | `empty[3]` 相位 1 | `full[3]` 相位 0 |
| 4 | 0 | 1 | `empty[0]` 相位 0（等 Math 用完第一圈） | `full[0]` 相位 1 |
| 5 | 1 | 1 | `empty[1]` 相位 0 | `full[1]` 相位 1 |
| 6 | 2 | 1 | `empty[2]` 相位 0 | `full[2]` 相位 1 |
| 7 | 3 | 1 | `empty[3]` 相位 0 | `full[3]` 相位 1 |

同一时刻：TMA 已经在填 `stage s+1`（或下一圈的 `s`），Math 还在算当前 `s`。这就是「藏 Load 延迟」。4 格缓冲让 TMA 最多超前 Math 约 4 个 k-block。

K 结束后 Math 才进 epilogue。下一块 tile 再进 `while`，`stage`/`phase` **接着转**，不重置——所以 epilogue 开头要 `tma_store_wait`，避免覆写还在飞的 `smem_d`。

---

## 9. Persistent 调度：和「非 persistent」差在哪两行

**persistent** 不是新指令，是 **tile 归属方式**。fast.cu Kernel 2–5 是非 persistent；Kernel 6 起改成 persistent。DeepGEMM 这条路径一开始就是后者。

### 代码对照

| | 非 persistent（fast.cu Kernel 3/5） | persistent（本 `.cuh` / fast.cu Kernel 6） |
|--|--|--|
| **Host grid** | `<<<(M/BM)*(N/BN), threads>>>` | `<<<num_sms, threads>>>`（`.hpp` L119：`LaunchArgs(num_sms, …)`） |
| **device 怎么拿到 `(m,n)`** | `blockIdx.x` 除/模一次，算完退出 | `while (scheduler.get_next_block(m, n))`，领完一块再领下一块 |
| **`blockIdx.x` 的含义** | 「我是第几块输出 tile」 | 「我是第几号常驻 CTA」（通常对应第几号 SM） |

非 persistent 在 device 里长这样（fast.cu Kernel 3）：

```cpp
int n_block = blockIdx.x % (N / BN);
int m_block = blockIdx.x / (N / BN);
for (k ...) { /* 只算这一块 */ }
// return
```

persistent 在本 `.cuh` 里是：

```cpp
// L132 构造 Scheduler（带 kNumSMs）
while (scheduler.get_next_block(m_block_idx, n_block_idx)) {  // TMA L154、Math L218 各一份
    for (k ...) { /* 算当前块 */ }
    /* epilogue 写回后不 return，再领下一块 */
}
```

`get_next_block` 普通 GEMM 的核心（`scheduler/gemm.cuh`）：

```text
next_block_idx = (++current_iter) * kNumSMs + blockIdx.x
若 next >= 总 tile 数 → return false
否则 get_swizzled_block_idx(next) → (m_block_idx, n_block_idx)
```

同一 CTA 第 0 轮拿 `blockIdx.x`，第 1 轮拿 `blockIdx.x + num_sms`，第 2 轮再加 `num_sms`，直到越界。  
没有名为 `persistent` 的关键字；看到 **`grid = num_sms` + `while (get_next_block)`** 就是。

### 为什么要改

Hopper 上这样写，是为了让「上一块的 TMA Store」和「下一块的 Load / WGMMA」重叠，并少付反复 launch / 冷 cache 的成本。swizzle（8/16 分组）是 persistent **之后**才有意义的 L2 优化；非 persistent 时每个 CTA 只碰一块，谈不上「同一 CTA 连续拿邻近 tile」。

例：`num_sms=132`，`M=N=256` → `num_m_blocks=4`，`num_n_blocks=2`，一共 8 块。  
`blockIdx.x == 0` 的 CTA：`iter=0` 领第 0 块，`iter=1` 领第 132 块（已越界）→ 只算 1 块就退出。  
SM 很多、tile 很少时，多数 CTA 第一轮就越界，这是正常的——persistent 骨架还在，只是循环体只跑一次。

第一次跟流程不必展开 8/16 分组；知道「不是行主序扫 `(m,n)`」即可。

---

## 10. 跟读检查清单

能用本配置口述这些，整体流程就算过了：

- [ ] Host 为什么 `grid = num_sms`，CTA 里为什么有两套 `while (get_next_block)`
- [ ] warp 4 / 5 / 6 / 7 各做一次什么；主循环里真正干活的是谁
- [ ] `smem` 从低到高：D、A×4、B×4、full×4、empty×4
- [ ] 一拍握手：`empty.wait → copy → full.arrive_tx` / `full.wait → wgmma → empty.arrive`
- [ ] 第一个 k-block 的 `empty.wait(phase^1)` 为什么立刻过
- [ ] `stage` 绕回 0 时 `phase` 才翻转；第 5 个 k-block（下标 4）起 TMA 必须等 Math 释放
- [ ] Store 在 Math 分支末尾，用 `tensor_map_cd`，不走 `full`/`empty`

---

## 11. 和 FP8 1D2D 差在哪（读 05 之前看一眼）

| | 本 `.cuh` BF16 | `sm90_fp8_gemm_1d2d.cuh` |
|--|--|--|
| 输入 | BF16 A/B | FP8 A/B + SFA/SFB |
| WGMMA `K` | 16 | 32 |
| 主循环额外工作 | 无 | scale promotion（`× scale_a × scale_b`） |
| TMA Load | A、B | A、B、SFA（SFB 往往不走 TMA） |
| 骨架 | 相同：warp 分工 + full/empty + persistent + STSM + TMA Store | 相同 |

骨架先在本 `.cuh` 上练熟，再进 05 / 05b，只多一层 scale。

---

## 12. 下一步

1. 对着 `.cuh` 把 L144–203 和 L204–273 **左右对照着读一遍**（同一套 `stage`/`phase`）。
2. 对照笔记里要展开的项：prefetch（§8）、merge stages（§9）、reduce-add（§10）、cluster（§6）。
3. 需要逐行时，体例可仿 [05b-sm90-fp8-1d2d-line-by-line.md](./05b-sm90-fp8-1d2d-line-by-line.md)，另开 BF16 逐行篇。
