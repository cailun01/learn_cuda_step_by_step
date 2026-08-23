# DeepGEMM SM90 BF16 与 fast.cu 笔记对照

对照对象：

| 侧 | 路径 |
| --- | --- |
| DeepGEMM Host JIT | `DeepGEMM/csrc/jit_kernels/impls/sm90_bf16_gemm.hpp` |
| DeepGEMM 设备 kernel | `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh` |
| 调度 | `DeepGEMM/deep_gemm/include/deep_gemm/scheduler/gemm.cuh` |
| 启发式 | `DeepGEMM/csrc/jit_kernels/heuristics/sm90.hpp` |
| fast.cu 笔记 | [`../fast.cu_notes/docs/`](../fast.cu_notes/docs/)（Kernel 2–12） |

`sm90_bf16_gemm.hpp` 只负责建 `CUtensorMap`、选 `GemmConfig`、JIT 实例化并 launch。笔记里那些优化落在 **`.cuh` 设备 kernel**，不在 `.hpp`。

fast.cu 未覆盖、本文展开的三项：§DeepGEMM 多用的 CUDA 方法（prefetch / 合并 stage / TMA reduce-add）。启发式、JIT、Grouped GEMM 只列名，不展开。

---

## 一句话

DeepGEMM 这条 SM90 BF16 路径，相当于 fast.cu **做到 Kernel 8 + 10 + 12 的骨架**，再用启发式选 tile / stage / cluster。  
**没有** Kernel 11 的 Hilbert 曲线，也 **没有** Kernel 9 那套「直写 GMEM + `__stwt`」。

---

## 逐项对照

| 笔记 | 优化 | DeepGEMM SM90 BF16 |
| --- | --- | --- |
| [K2](../fast.cu_notes/docs/kernel2_README.md) | TMA Load + wgmma + tensor map | **有。** A/B/`cd` 三份 map；设备侧 `tma::copy` + `WGMMA::wgmma` |
| [K3](../fast.cu_notes/docs/kernel3_larger_tiles.md) | 更大输出 tile、沿 M/K 多条 wgmma、动态 SMEM | **有。** `BLOCK_M/N/K` 由启发式选（M 常见 64/128，也可到 256）；`extern` 动态 SMEM |
| [K4](../fast.cu_notes/docs/kernel4_hiding_load_latency.md) | Producer/Consumer + 多级环形缓冲藏 Load | **有。** `kNumTMAThreads` 专职 TMA，`kNumMathThreads` 做 MMA；`kNumStages` 级 `full`/`empty` barrier |
| [K5](../fast.cu_notes/docs/kernel5_larger_tile_regs.md) | 更大 tile + 双 Consumer + 寄存器重分配 | **部分有。** math 线程可以是 128 或 256（一组或两组）；`warpgroup_reg_alloc` / `warpgroup_reg_dealloc`（等价 `setmaxnreg`）。tile 由启发式决定，不是固定 `128×256` |
| [K6](../fast.cu_notes/docs/kernel6_hiding_store_latency.md) | 持久化 CTA + 软件调度藏 Store；tile group 利于 L2 | **有，实现不同。** `while (scheduler.get_next_block)`，grid 按 `num_sms`；`get_swizzled_block_idx` 用 **8/16 的矩形分组** 提高 L2，不是 fast.cu 的 16×8 表 |
| [K7](../fast.cu_notes/docs/kernel7_faster_barriers.md) | 轻量 `mbarrier`、减少 arrive | **有（同思路）。** `cutlass::arch::ClusterTransactionBarrier`；`empty` 侧主要是 `lane_idx==0` arrive，不是全体 Consumer `wait(arrive())` |
| [K8](../fast.cu_notes/docs/kernel8_thread_block_clusters.md) | Cluster + TMA multicast | **有。** `kNumTMAMulticast`（启发式里 cluster 大小 ≤2）；A 或 B 可 multicast |
| [K9](../fast.cu_notes/docs/kernel9_micro_optimizations.md) | Store 重排 / `__stwt` / 首条 `ScaleD=0` | **基本没有。** 累加器用 `{0}` 清零，循环里 `wgmma(..., 1)`；写回走 TMA，不用 `__stwt` |
| [K10](../fast.cu_notes/docs/kernel10_async_stores.md) | 寄存器 → SMEM → TMA Store | **有。** `smem_d` + `SM90_TMA_STORE_2D`（累加时用 `TMA_REDUCE_ADD`） |
| [K11](../fast.cu_notes/docs/kernel11_hilbert_curves.md) | Hilbert 跨 tile group | **没有。** 调度是矩形 swizzle group，源码里无 Hilbert |
| [K12](../fast.cu_notes/docs/kernel12_stmatrix_async_store.md) | `stmatrix` 写 `sC` | **有。** BF16 路径用 `ptx::SM90_U32x2_STSM_N`（`stmatrix`），再 TMA Store |

---

## 源码锚点（DeepGEMM）

路径均相对 DeepGEMM 仓库根目录。行号随仓库演进可能偏移，以符号名为准。

读代码时建议按层走：

1. Host 发射：`csrc/jit_kernels/impls/sm90_bf16_gemm.hpp`（`sm90_bf16_gemm`）
2. 配置与启发式：`csrc/jit_kernels/heuristics/sm90.hpp`（`SM90ArchSpec`）
3. Device kernel：`deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh`（`sm90_bf16_gemm_impl`）
4. 被 kernel 调用的公共件：`common/tma_copy.cuh`、`scheduler/gemm.cuh`、`mma/sm90.cuh`、`ptx/ld_st.cuh`

下面按优化项拆开。每项先写「看什么」，再写「怎么跟」。索引：

| 项 | 主文件 |
| --- | --- |
| 1. TMA + 三份 map | `sm90_bf16_gemm.hpp`、`runtime_utils.hpp`、`tma_copy.cuh` |
| 2. 多级流水线 / full-empty | `sm90_bf16_gemm.cuh`（barrier + 两侧循环） |
| 3. Warp specialization | `sm90_bf16_gemm.cuh` 约 144 / 204 行；启发式 `get_launch_config` |
| 4. 持久化调度 | `scheduler/gemm.cuh` 的 `get_next_block` |
| 5. L2 分组 | `scheduler/gemm.cuh` 的 `get_swizzled_block_idx` |
| 6. Cluster / multicast | `heuristics/sm90.hpp`、`tma_copy.cuh`、`is_tma_multicast_valid` |
| 7. TMA Store + stmatrix | `.cuh` epilogue；`ptx/ld_st.cuh` |
| 8. TMA descriptor prefetch | `.cuh` 约 81–87 行 |
| 9. 多 stage 合并 | `.cuh` 约 47–56、244–269 行 |
| 10. TMA reduce-add | `GemmDesc.with_accumulation` → `SM90_TMA_REDUCE_ADD_2D` |

### 1. TMA + 三份 tensor map

对应笔记：Kernel 8 的 TMA 描述符 + 异步拷贝。DeepGEMM 把 A、B、C/D 拆成三份 map，而不是一份万能描述符。

**Host：谁创建 map**

- `csrc/jit_kernels/impls/sm90_bf16_gemm.hpp` 约 99–113 行：`sm90_bf16_gemm` 在拿到 `get_best_config` 之后，连续调用
  - `make_tma_a_desc`（A，尺寸 `m × k`，tile `load_block_m × block_k`）
  - `make_tma_b_desc`（B，尺寸 `n × k`，tile `load_block_n × block_k`）
  - `make_tma_cd_desc`（D，尺寸 `m × n`，tile `store_block_m × store_block_n`）
- 同一文件约 116–127 行：三份 `CUtensorMap` 塞进 `SM90BF16GemmRuntime::Args`，作为 kernel 参数下发。
- 真正填 `CUtensorMap` 的实现在 `csrc/jit_kernels/impls/runtime_utils.hpp`：
  - 约 189–206 行：`make_tma_a_desc`（按 `major_a` 决定 `gmem_inner_dim` / `gmem_outer_dim` 谁是 K）
  - 约 208–225 行：`make_tma_b_desc`
  - 约 227–244 行：`make_tma_cd_desc`（C 与 D 共用同一份 map；`inner_dim = n`，`outer_dim = m`）
  - 约 112 行起：`make_tma_2d_desc`（底层 `cuTensorMapEncodeTiled`，含 swizzle）

**Device：谁消费 map**

- `deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh` 约 41–43 行：kernel 参数 `tensor_map_a` / `tensor_map_b` / `tensor_map_cd`。
- 同文件约 183–194 行：TMA warp 里 `tma::copy` 用 A/B 两份 map 把下一档 K 搬进 `smem_a[stage_idx]` / `smem_b[stage_idx]`。
- 同文件约 359–376 行：math warp 写完 `smem_d` 后，用 `tensor_map_cd` 做 TMA Store（或 reduce-add）。

**封装层**

- `deep_gemm/include/deep_gemm/common/tma_copy.cuh` 约 19–90 行：`tma::copy`。`num_tma_multicast == 1` 走 `SM90_TMA_LOAD_2D`；大于 1 且 `__CUDA_ARCH__ >= 900` 时，仅 `block_rank_in_cluster() == 0` 的 CTA 发 `SM90_TMA_LOAD_MULTICAST_2D`，mask 为 `(1 << num_tma_multicast) - 1`。`barrier_ptr` 交给 TMA，写完后硬件 arrive。

跟读顺序：`hpp` 三份 `make_tma_*` → `runtime_utils.hpp` 编码 → `.cuh` 参数列表 → `tma::copy` → 结尾 `tensor_map_cd`。

### 2. 多级流水线 / full-empty barrier

对应笔记：Kernel 4 的 `arrive`/`wait`，以及 Kernel 8 的多 stage SMEM。DeepGEMM 用一对 mbarrier 数组，而不是单一 `pipeline.producer_acquire`。

**共享内存与 barrier 布局**

- `sm90_bf16_gemm.cuh` 约 47–56 行：由模板参数 `kNumStages_` 推出实际使用的 `kNumStages` 与放大后的 `BLOCK_K`（合并条件见第 9 项）。没有名为 `kNumTotalStages` 的量。
- 同文件约 94–118 行：
  - `smem_d` 在 buffer 头；其后 `smem_a[i]`、`smem_b[i]`，`i` 取 `0 .. kNumStages-1`。
  - `full_barriers[kNumStages]`：TMA 填完一档后 `arrive_and_expect_tx`，math `wait`。
  - `empty_barriers[kNumStages]`：math 用完一档后 `arrive`，TMA 下一轮 `wait` 后再发拷贝。
  - 初始化（约 109–114 行）：`full` 的期望到达次数 = 1；`empty` 的期望到达次数 = `kNumTMAMulticast * kNumMathThreads / 32`。只由 TMA 侧的第二个 warp、单线程执行 `init`。
- 约 134–142 行：`stage_idx` 与 `phase`。`advance_pipeline` 把 `stage_idx` 在 `0 .. kNumStages-1` 上环绕，绕回 0 时翻转 `phase`。

**Producer 侧（真正发 TMA 的那一个 warp）**

- 约 165 行：`empty_barriers[stage_idx]->wait(phase ^ 1)`。第一轮 `phase == 0`，等的是相位 1；barrier 初始化后这一档视为空闲，第一次 `wait` 立即通过，不需要 math 先 arrive。
- 约 182–193 行：按 `kMajorA` / `kMajorB` 选 inner/outer，对 A、B 各发 `tma::copy`，目标 `smem_a/b[stage_idx]`。
- 约 194 行：`full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE)`。字节数告诉 mbarrier 还要等多少 TMA 写入；硬件写完后 arrive，math 的 `wait` 才过。

**Consumer 侧（math warp）**

- 约 229–236 行：只是定义 lambda `empty_barrier_arrive`。单播时 `lane_idx == 0` 对本 CTA arrive；multicast 时 `lane_idx < kNumTMAMulticast` 向对端 CTA arrive。这里没有「循环前预释放全部 empty」。
- 约 245 行：`full_barriers[stage_idx]->wait(phase)`。
- 约 247–269 行：`warpgroup_arrive` → 内层按 `BLOCK_K / WGMMA::K` 发 `WGMMA::wgmma` → `warpgroup_commit_batch` → `warpgroup_wait<0>`。
- 约 272 行：`empty_barrier_arrive(stage_idx)`，把该档还给 TMA。

跟读时把 `stage_idx` 当成环形下标。Producer 与 consumer 用同一套下标和同一套 `phase`，靠 full/empty 成对握手。Cluster 时约 121 行用 `cute::cluster_sync()`，否则 `__syncthreads()`，只为让 `init` 后的 barrier 对全体可见。

### 3. Warp specialization

对应笔记：Kernel 10。一个 CTA 里一部分 warp 只做 TMA，其余只做 MMA；寄存器配额不均分。

**分支**

- `sm90_bf16_gemm.cuh` 约 78 行：`warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0)`，全 warp 统一成同一编号。
- 约 144 行：`if (warp_idx >= kNumMathThreads / 32)` —— 编号更大的 warp 走 **TMA 侧**（先 `reg_dealloc`）。
- 约 204 行：`else` —— 其余 warp 走 **math**。

TMA 侧占 128 线程（4 个 warp），但工作按 warp 再拆，不是 4 个 warp 都发 TMA：

| 相对 math 末尾的 warp | 条件 | 做什么 |
| --- | --- | --- |
| `+0` | 约 82 行 | `prefetch_tma_descriptor`（单线程） |
| `+1` | 约 109 行 | `full/empty_barriers[i]->init`（单线程） |
| `+2` | 约 150 行 | 真正的 `tma::copy` 循环（单线程；注释写不用 0/1，以免 `BLOCK_M == 32` 时与 WGMMA 抢 warp） |
| `+3` | 无独立工作 | 只做 `reg_dealloc`，把寄存器让给 math |

**寄存器重分配**

- 约 124–125、146、206 行：TMA 侧 `warpgroup_reg_dealloc<kNumTMARegisters>()`，`kNumTMARegisters = 48`；math 侧 `warpgroup_reg_alloc<kNumMathRegisters>()`，128 math 线程时为 248，否则 224。给 `accum[...]` 和后续 STSM 用。

**线程数从哪来**

- Host：`sm90_bf16_gemm.hpp` 约 119–121 行，`LaunchArgs(..., config.launch_config.num_threads, ...)`。
- 启发式：`csrc/jit_kernels/heuristics/sm90.hpp` 约 189–198 行，`get_launch_config`：`num_tma_threads = 128`，`num_math_threads = (block_m <= 64 ? 128 : 256)`，总线程数相加。

跟读顺序：先看 144/204 的二分，再看 82 / 109 / 150 三个 TMA 侧 warp 各管什么，再分别跟 154 与 218 的 `while (scheduler.get_next_block)`。两侧各自循环，领取同一套 `(m_block_idx, n_block_idx)`。

### 4. 持久化调度

对应笔记：Kernel 12。Grid 按 SM 数发射，每个 CTA 在循环里反复领取下一个 `(m, n)` tile，而不是「一个 CTA 只算一块」。

**Kernel 内**

- `sm90_bf16_gemm.cuh` 约 132 行：`sched::Scheduler<kGemmType, BLOCK_M, BLOCK_N, kNumGroups, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs>(shape_m, shape_n, shape_k, grouped_layout)`。
- 约 154 行（TMA）：`while (scheduler.get_next_block(m_block_idx, n_block_idx))`
- 约 218 行（math）：同样的 `while`。两侧都必须推进调度器，否则 TMA 与 math 会对不上同一块 tile。

**调度器实现**

- 头文件：`deep_gemm/include/deep_gemm/scheduler/gemm.cuh`（`Scheduler`）。
- 约 171–257 行：`get_next_block`。核心公式在约 172 行：

  `next_block_idx = (++current_iter) * kNumSMs + blockIdx.x`

  即第 `current_iter` 轮、第 `blockIdx.x` 号 CTA 领取全局第 `next_block_idx` 块。`kNumSMs` 来自 Host 的 `num_sms`（`sm90_bf16_gemm.hpp` 约 93、119 行）。
- 普通 GEMM 走约 246–256 行的 `else`：越界则 `return false`；否则调用 `get_swizzled_block_idx` 把线性下标拆成 `(m_block_idx, n_block_idx)`。
- 同文件前半还有 grouped / batched 分支；读 BF16 普通矩阵乘时先只跟 `else`。

**Host 侧 grid**

- `sm90_bf16_gemm.hpp` 约 119 行：`LaunchArgs(config.launch_config.num_sms, ...)` —— grid 大小是 SM 数，不是 `ceil(M/BM) * ceil(N/BN)`。

跟读顺序：Host `num_sms` → `.cuh` 构造 `Scheduler` → 两侧 `while get_next_block` → `gemm.cuh` 第 172 行的线性下标。

### 5. L2 分组（swizzle）

对应笔记：Kernel 8 的 L2 消费优化。DeepGEMM 不按行主序扫 `(m, n)` tile，而是按组重排，让相邻 CTA 复用同一段 B（或 A）。

**实现位置（不在 `.cuh` 本体，在 scheduler）**

- `scheduler/gemm.cuh` 约 15–26 行：`get_num_1d_blocks_per_group`。在候选 `{8, 16}` 里选一个，使估算的 L2 占用更小：
  - `kIsMulticastOnA == true`：沿 N 分组，占用 ≈ `candidate * BLOCK_N + ceil(kNumSMs / candidate) * BLOCK_M`
  - 否则沿 M 分组，占用 ≈ `candidate * BLOCK_M + ceil(kNumSMs / candidate) * BLOCK_N`
- 约 95–131 行：`get_swizzled_block_idx`。把线性 `block_idx` 切成组（组宽 = 上面选出的 8 或 16），组内再拆 `m_block_idx` / `n_block_idx`。`kIsMulticastOnA` 为真时组铺在 N 上，否则铺在 M 上。SM90 上若组宽不能被 2 整除，约 110–119 行会把末尾单块拆出来，避免 multicast 对不齐。
- `get_next_block` 在普通路径约 255 行调用它。

跟读时不要在 `sm90_bf16_gemm.cuh` 里找 8/16；那里只有 `get_next_block` 的调用点。数字在 `scheduler/gemm.cuh`。

### 6. Cluster / multicast

对应笔记：fast.cu Kernel 8 的 cluster 发射与 TMA multicast。DeepGEMM 用 cluster 内多个 CTA 共享同一次 TMA，A 或 B 只从 GMEM 读一份。

**Host：cluster 尺寸**

- `sm90_bf16_gemm.hpp` 约 121 行：`LaunchArgs(..., config.layout.get_cluster_size())`。
- `csrc/jit_kernels/heuristics/sm90.hpp` 约 62–75 行：枚举 `cluster_m/n ∈ {1,2}`，但 `cluster_m * cluster_n > 2` 直接跳过，因此 cluster 只能是 1 或 2。K-grouped 组数多、或 Batched 时 `disable_multicast`，只留 cluster 1。

**Device：谁参与 multicast**

- `sm90_bf16_gemm.cuh` 约 121 行：`kNumTMAMulticast > 1` 时 `cute::cluster_sync()`，否则 `__syncthreads()`。
- 约 157–160 行（符号是 `kIsTMAMulticastOnA`，不是 `kIsMulticastOnA`）：
  - `is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx)`
  - `num_tma_multicast_a = (kIsTMAMulticastOnA and valid) ? kNumTMAMulticast : 1`
  - `num_tma_multicast_b = (not kIsTMAMulticastOnA and valid) ? kNumTMAMulticast : 1`
  - 静态断言 `kNumTMAMulticast <= 2`
- 约 183–193 行：这两个数作为 `tma::copy` 的 `num_tma_multicast` 传入。

**TMA 指令选择**

- `common/tma_copy.cuh` 约 36–55 行：`num_tma_multicast > 1` 且 SM90 时，仅 cluster rank 0 发 `SM90_TMA_LOAD_MULTICAST_2D`，mask = `(1 << num_tma_multicast) - 1`。
- `scheduler/gemm.cuh` 约 261–277 行：`is_tma_multicast_valid`。`num_blocks_in_group == 1` 则 false。普通 GEMM 在组宽合法时为 true。约 252–254 行的 `is_peer_cta_alive` 给 empty-barrier 的跨 CTA arrive 用，判断对端 CTA 是否仍在 grid 内。

跟读顺序：Host `get_cluster_size` → `.cuh` `cluster_sync` → `num_tma_multicast_a/b` → `tma_copy.cuh` 的 multicast 指令 → `is_tma_multicast_valid` 的边界回退。

### 7. TMA Store + stmatrix

对应笔记：Kernel 8 的「寄存器 → SMEM → TMA Store」，以及用 `stmatrix` 替代逐元素 `sts`。

**SMEM 输出缓冲**

- `sm90_bf16_gemm.cuh` 约 95 行：`smem_d`，形状与 `store_block_m × store_block_n` 对齐，供 TMA Store 读取。

**寄存器 → SMEM（stmatrix）**

- 约 293–338 行：math warp 把 `accum` 转成 BF16 后，按 8×8 小块调用 `SM90_U32x2_STSM_N::copy` 写入 `smem_d`。
- 指令封装：`deep_gemm/include/deep_gemm/ptx/ld_st.cuh` 约 41–48 行（`stmatrix.sync.aligned.x2.m8n8.shared.b16`）。

**SMEM → GMEM（TMA Store）**

- 约 359–376 行：选中的线程对 `tensor_map_cd` 发 TMA Store；坐标是当前 `(m_block_idx, n_block_idx)` 对应的全局 `(m, n)`。
- 无累加：`cute::SM90_TMA_STORE_2D`。
- 有累加：见第 10 项。

跟读顺序：`accum` → STSM（`ld_st.cuh`）→ `smem_d` → `SM90_TMA_STORE_2D`。不要在 TMA warp 里找 Store：Store 在 math 分支末尾。

### 8. TMA descriptor prefetch

对应笔记：fast.cu 没有单独写成一节。DeepGEMM 在算第一块 tile 之前，先把三份 tensor map 预取到常量缓存。

**位置**

- `sm90_bf16_gemm.cuh` 约 81–87 行：仅当 `warp_idx == kNumMathThreads / 32`（TMA 侧第一个 warp）且 `cute::elect_one_sync()`（该 warp 单线程）执行。
- 三次调用：`cute::prefetch_tma_descriptor(&tensor_map_a / b / cd)`。参数是指针。
- 底层 PTX 是 `prefetch.tensormap`（CuTe 封装）。三份 map 声明为 `__grid_constant__`（约 41–43 行）。

跟读时注意：这发生在 `Scheduler` 构造和 `while` 循环之前，属于 kernel 序言，不是每档 K 都做。

### 9. 多 stage 合并（`kDoMergeStages`）

对应笔记：fast.cu 的多 stage 是「一档 K = 一次 TMA + 一次 `wait<0>`」。DeepGEMM 在 stage 很多时把若干档合成一级，加长每级 `BLOCK_K`，从而少做 `warpgroup_wait<0>`。合并条件**不是** `BLOCK_K / WGMMA::K`。机制说明见下文「DeepGEMM 用到、fast.cu 未涉及」第 2 节。

**编译期开关（约 45–56 行）**

```text
kDoMergeStages =
    kNumStages_ >= 10
    and kGemmType == Normal
    and kMajorA == K and kMajorB == K
    and kNumMathThreads == 128
kNumMinStages = 5
kNumStagesPerMerge = kDoMergeStages ? kNumStages_ / 5 : 1
BLOCK_K = BLOCK_K_ * kNumStagesPerMerge
kNumStages = kNumStages_ / kNumStagesPerMerge
```

例：启发式给出 10 级、`BLOCK_K_ = 64` → 合并后 5 级、每级 `BLOCK_K = 128`。SMEM 总量不变，只是每级在 K 上更长。

**跟读时还要看**

- 约 211–216 行：`BLOCK_ATOM_K = BLOCK_K / kNumStagesPerMerge`；`make_gmma_desc` 按原子 K 建描述符。
- 约 244–269 行：一次 `full.wait` 之后，内层 `for (k = 0; k < BLOCK_K / WGMMA::K)` 发 wgmma，再**一次** `warpgroup_wait<0>`。
- `WGMMA` 类型：`deep_gemm/include/deep_gemm/mma/sm90.cuh` 约 78–148 行，`BF16MMA` / `BF16MMASelector`（按 `BLOCK_N` 选 `MMA_64x*x16`）。

`kDoMergeStages == false` 时 `kNumStagesPerMerge == 1`，`BLOCK_K == BLOCK_K_`，循环仍可能有 `BLOCK_K / WGMMA::K > 1`（一档里多条 wgmma），但那是单档内部展开，不是「多 stage 合并」。

### 10. TMA reduce-add（`D += C`）

对应笔记：fast.cu 的 epilogue 是覆盖写 D。DeepGEMM 若调用方传入 C，则 Store 改成对 D 做原子加。

**Host 如何打开**

- `sm90_bf16_gemm.hpp` 约 92 行：`with_accumulation = c.has_value()`，写入 `GemmDesc`。
- 该标志进入 JIT 特化，变成 device 侧的 `kWithAccumulation`。

**Device 如何改 Store**

- `sm90_bf16_gemm.cuh` 约 370–373 行：`if constexpr (kWithAccumulation)` 走 `cute::SM90_TMA_REDUCE_ADD_2D`，否则 `SM90_TMA_STORE_2D`。
- 仍使用同一份 `tensor_map_cd`（Host 用 D 的地址编码；reduce-add 的目的地就是 D）。

跟读顺序：调用方是否传 `c` → `GemmDesc.with_accumulation` → kernel 末尾的 `if constexpr`。

### 相关、但未列入上表

- **WGMMA 指令本身**：`mma/sm90.cuh` 的 `BF16MMA::wgmma`；`.cuh` 约 247–269 行调用。这是 Hopper 上替代 `mma.sync` 的路径，fast.cu Kernel 8 用的是同一类指令。
- **swizzle mode**：Host `make_tma_*` 的最后一参 `swizzle_a/b/cd_mode`，来自 `config.storage_config`；与 SMEM 布局、bank conflict 有关，不是独立的「第 13 个 kernel」，但读 TMA 时会碰到。
- **TC 利用率**：`GemmDesc.tc_util`（`hpp` 约 94 行）会进启发式，影响是否降占用、改 tile，不在 `.cuh` 主循环里。

---

## DeepGEMM 用到、fast.cu 未涉及的 CUDA 方法

fast.cu Kernel 2–12 没有下面三条。源码均在 `sm90_bf16_gemm.cuh`。  
（JIT 编译维度、启发式搜配置、Grouped/Batched GEMM 另文；此处不写。）

### 1. TMA descriptor prefetch

**要解决什么：**  
`CUtensorMap` / `cute::TmaDescriptor` 约 128 字节。设备侧发起 TMA 时，拷贝引擎要读这份描述符。若描述符还在参数空间或远层 cache，第一次 `cp.async.bulk` / TMA Store 会多付一次取描述符的延迟。

**做法：** kernel 入口、TMA 尚未发出时，用一条线程执行 `cute::prefetch_tma_descriptor`，底层 PTX 为 `prefetch.tensormap`，把 tensormap 预取到 CTA 附近的 cache（常见说法是 L1），提高后续 TMA 命中。

```cpp
// sm90_bf16_gemm.cuh：TMA warp-group 的第一个 warp、elect 出的单线程
if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
    cute::prefetch_tma_descriptor(&tensor_map_a);
    cute::prefetch_tma_descriptor(&tensor_map_b);
    cute::prefetch_tma_descriptor(&tensor_map_cd);
}
__syncwarp();
```

`tensor_map_*` 声明为 `__grid_constant__`，便于整 grid 共享同一份描述符。CuTe 定义见 `cute/arch/copy_sm90_desc.hpp`。本目录 [README.md](README.md) 的 `prefetch_tma_descriptor` 一节有外部链接。

**与 fast.cu：** Kernel 2–12 直接拿 device 上的 map 指针发 TMA，没有 `prefetch.tensormap`。

---

### 2. 多 stage 合并，减少 `warpgroup_wait`

**要解决什么：**  
流水线每一级：等 `full` → 发一批 `wgmma` → `warpgroup_wait<0>` → `empty.arrive`。  
`wait<0>` 是整组同步点。stage 很多、每级 `BLOCK_K` 较小时，K 方向循环次数多，**`wait` 次数也多**，同步开销占比上升。源码注释写明：合并是为了 **降低 `warpgroup_wait<0>()` 开销**。

**做法：** 在满足条件时，把若干个原始 stage **在逻辑上合成一级**，放大每级的 `BLOCK_K`，同时减少环形缓冲级数：

```cpp
// 条件：原始 stage 数 ≥ 10、普通 GEMM、A/B 均为 K-major、仅 1 个 math warp-group
constexpr uint32_t kDoMergeStages =
    kNumStages_ >= 10 and
    kGemmType == GemmType::Normal and
    kMajorA == cute::UMMA::Major::K and kMajorB == cute::UMMA::Major::K and
    kNumMathThreads == 128;
constexpr uint32_t kNumMinStages = 5;
constexpr uint32_t kNumStagesPerMerge = kDoMergeStages ? kNumStages_ / kNumMinStages : 1;
constexpr uint32_t BLOCK_K = BLOCK_K_ * kNumStagesPerMerge;   // 每级 K 变长
constexpr uint32_t kNumStages = kNumStages_ / kNumStagesPerMerge;  // 级数变少（至少 5）
```

例：启发式给出 10 级、每级 `BLOCK_K_=64`。合并后变成 **5 级、每级 `BLOCK_K=128`**。SMEM 总量仍按「级数 × 每级 A/B」分配，只是每级矩形在 K 上更长。

Math 循环里，一次 `full.wait` 之后沿 K 发 `BLOCK_K / WGMMA::K` 条 wgmma，再 **一次** `warpgroup_wait<0>`：

```cpp
full_barriers[stage_idx]->wait(phase);
ptx::warpgroup_arrive();
for (k = 0; k < BLOCK_K / WGMMA::K; ++k)
    WGMMA::wgmma(...);
ptx::warpgroup_commit_batch();
ptx::warpgroup_wait<0>();
empty_barrier_arrive(stage_idx);
```

描述符仍按合并前的原子 K（`BLOCK_ATOM_K = BLOCK_K / kNumStagesPerMerge`）步进，避免 swizzle atom 对不齐。

**与 fast.cu：** `QSIZE` 固定（如 5），`BK` 固定 64，每级 4 次 wgmma 后 `wait<0>`，没有「多级合成一级、加长 BK」这一步。

---

### 3. C 的 TMA reduce-add

**要解决什么：**  
标准路径是 `D = A @ B`（覆盖写）。若调用方传入已有的 C，需要 **`D = C + A @ B`**。  
fast.cu 全程覆盖写 C，没有 β 累加。DeepGEMM 把累加交给 **TMA Store 的硬件 reduce**：SMEM 里的新结果与 GMEM 里旧 C **按元素相加写回**，不必先 TMA Load C 再在寄存器里加。

**做法：** Host 在 `c.has_value()` 时置 `with_accumulation`，编进模板 `kWithAccumulation`。Epilogue 在普通（非 Batched）路径上二选一：

```cpp
using cute_tma_t = cute::conditional_t<kWithAccumulation,
    cute::SM90_TMA_REDUCE_ADD_2D,   // D += smem_d（与 GMEM 上旧 C 相加）
    cute::SM90_TMA_STORE_2D>;       // 覆盖写
cute_tma_t::copy(&tensor_map_cd, smem_ptr,
                 n_block_idx * BLOCK_N + in_block_n_offset, m_idx);
cute::tma_store_arrive();
```

`tensor_map_cd` 同时描述 C/D 的 GMEM 布局（同一份输出缓冲）。`kWithAccumulation==false` 时与 fast.cu Kernel 10/12 的 TMA Store 同类。

**与 fast.cu：** Kernel 10–12 只有 `cp.async.bulk` 式 Store（覆盖），没有 `TMA_REDUCE_ADD`。

---

## 阅读建议

1. 先用 fast.cu 笔记建立「为什么要藏 Load / 持久化 / cluster / TMA Store」的顺序。  
2. 再读 `sm90_bf16_gemm.cuh`：同一套结构，配置由启发式给出，而不是写死 `BM=128, QSIZE=5`。  
3. Host 侧 API 索引见本目录 [README.md](README.md)。
