# 05a — Hopper 高性能 FP8 GEMM：原则与开发思路（`sm90_fp8_gemm_1d2d.cuh` 小结）

> **定位**：[`05-sm90-fp8-2.2-1d2d-cuh.md`](./05-sm90-fp8-2.2-1d2d-cuh.md) 是**逐段读码导读**；本篇从同一 kernel 提炼 **Hopper 上做好 FP8 GEMM 应遵循的原则** 与 **DeepGEMM 的开发思路**。  
> **源码**：[`deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)  
> **前置**：[04-sm90-fp8-2.1-api-to-jit-wrapper.md](./04-sm90-fp8-2.1-api-to-jit-wrapper.md)、[05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md)  
> **对照**：NVIDIA [Hopper Tuning Guide](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/hopper-tuning-guide/INDEX.md)（本地 `cuda_skill/references/hopper-tuning-guide/`）

---

## 1. 一句话结论

在 Hopper 上做高性能 FP8 GEMM，核心不是「把 FP32 GEMM 换成 FP8」，而是 **让整条数据通路都贴着硬件走**：TMA 搬 tile、WGMMA 算矩阵、mbarrier 流水重叠、寄存器 fragment 原样 STSM 落 smem、再 TMA store 写回；同时用 **warp 分工 + persistent scheduler + JIT 静态特化** 把 SM 占满、把边界 case 在编译期消掉。

---

## 2. 高性能原则（从 kernel 反推）

### 2.1 硬件原语优先，通用循环次之

| 环节 | 应用 | 不用会怎样 |
|------|------|------------|
| **TMA load** | A、B、SFA：`global → smem` | 线程逐元素 `ld.global` 带宽差、难 swizzle |
| **WGMMA** | FP8×FP8 → FP32 accum | 无法吃满 Tensor Core |
| **mbarrier 流水** | `full` / `empty` 多 stage | TMA 与 MMA 无法重叠 |
| **STSM (`stmatrix`)** | accum → `smem_d` | 寄存器布局与 smem 对不齐，TMA store 前需昂贵重排 |
| **TMA store** | `smem_d → global D` | epilogue 写回成为瓶颈 |

原则：**每一步都选 Hopper 为此场景设计的指令**，而不是用标量 load/store 模拟。

### 2.2 Warp-specialization：算与搬彻底分工

**术语**：下文 **「Math 侧 / Math warpgroup」** 指 CTA 里负责 **矩阵计算** 的线程组（源码注释 `Math warp-groups for WGMMA`，L211）；**「TMA 侧」** 指专职 **数据搬运** 的线程组。二者按 `threadIdx.x` 划分，是 Hopper Tuning Guide §1.4.1.2 所说的 **warp-specialized** 写法。

| 侧 | `threadIdx.x` | 职责 | 寄存器 |
|----|---------------|------|--------|
| **Math 侧** | `< kNumMathThreads`（通常 128 或 256） | WGMMA、读 scale、FP32 promotion、STSM、TMA store D | `warpgroup_reg_alloc<232/248>` |
| **TMA 侧** | `≥ kNumMathThreads`（通常 128） | TMA load A/B/SFA → smem | `warpgroup_reg_dealloc<40>` |

```text
CTA = TMA warpgroup（128 thread，实际仅 elected 1 线程发 TMA）
    + Math warpgroup（128 或 256 thread，WGMMA + epilogue）
```

- TMA 侧 `warpgroup_reg_dealloc<40>`，Math 侧 `warpgroup_reg_alloc<232/248>`（L141–164 / L211–212）。
- TMA 与 WGMMA **永不抢同一条 warp 的寄存器预算**——不是同一 warp 又 load 又 mma，而是在 smem 上经 `full`/`empty` barrier 交接。
- TMA 放在 **第三个 warp**（L166–168），避免 `BLOCK_M==32` 时与 WGMMA warp 冲突。

原则：**内存指令与 MMA 指令由不同 warpgroup 专职**，靠 barrier 握手，而不是全体线程混做 load + mma。

### 2.3 软件流水：用 smem stage 藏住 TMA 延迟

```text
K 维循环，每 stage:
  TMA:  empty.wait → copy A/B/SFA → full.arrive_and_expect_tx
  Math: full.wait → WGMMA → empty.arrive
```

- `kNumStages` 个 A/B/SFA buffer（模板参数，Host JIT 选），像 **环形队列** 轮流复用：stage 0 → 1 → … → 最后一格 → 再回到 0。
- **`phase`（0/1 交替）**：mbarrier 用「阶段号」区分「这一轮同步」和「下一轮同步」。`stage_idx` **重新变回 0**（转完一整圈 buffer）时，代码执行 `phase ^= 1` 把 0↔1 切换一次（L154–160）；TMA/Math 侧的 `wait(phase)` / `wait(phase ^ 1)` 据此等对的轮次。这是多缓冲 pipeline 里常见的 mbarrier 用法。

```text
例：kNumStages = 2
  K 块 0 → stage 0, phase = 0
  K 块 1 → stage 1, phase = 0
  K 块 2 → stage 0, phase = 1   ← 复用 stage 0，phase 切换，表示「第二轮」
  K 块 3 → stage 1, phase = 1
  …
```

原则：**K 维上永远让「下一 tile 的 TMA」与「当前 tile 的 WGMMA」重叠**；stage 数由 smem 容量与延迟权衡，由 JIT 配置而非写死在 kernel 里。

### 2.4 布局一次对齐，全程受益

地址对齐不是「拍脑袋 padding」，而是 **TMA tensor map、WGMMA smem 描述符、bulk copy** 的硬约束。官方文档（本地 `cuda_skill/references`）中的具体数值如下。

#### 硬件对齐要求（官方文档）

| 层级 | 对齐 / 粒度 | 官方出处 | 与 1D2D kernel 的对应 |
|------|-------------|----------|------------------------|
| **WGMMA smem + 128B swizzle** | 选用 128B swizzle 时，其 **bank 重排规则（重复图案）** 每隔 **1024B** 在 smem 地址上重复一次；图案起点须在 1024B 边界（见下文「何为重复图案」） | PTX §9.7.16.4 Table 41；WGMMA §9.7.15（128B→1024B，64B→512B，32B→256B） | `__align__(1024) smem_buffer`（L100–102）、`SMEM_D_SIZE % 1024 == 0` |
| **WGMMA smem 矩阵基址** | 起始地址、leading/stride byte offset 均 **16B 对齐** | PTX WGMMA §9.7.15.5 | `make_smem_desc`（L218–219）；descriptor 编码 `(addr >> 4)` |
| **TMA `cuTensorMapEncodeTiled`** | `tensorMap` 指针 **64B**；`globalAddress` **16B**（部分类型 32B）；`globalStrides` 为 **16B 倍数**；`boxDim[0]×elemSize` 为 **16B 倍数** | CUDA Driver `group__cuda__tensor__memory.md` | Host `make_tma_*`（04 篇） |
| **TMA swizzle 模式** | `SWIZZLE_32B/64B/128B`：在 32/64/128B 跨度内重排 **16B chunk**；内维 box 字节数 ≤ swizzle 跨度 | 同上 `CUtensorMapSwizzle` 枚举与注释 | `kSwizzleA/B/DMode`（常 = `block_k` 即 128B） |
| **`cp.async.bulk` / TMA load** | `dstMem`/`srcMem` **16B 对齐**；拷贝 **size 为 16B 倍数** | PTX §9.7.9.25 asynchronous copy | `tma::copy` 按 swizzle atom 切分（`tma_copy.cuh`） |
| **tensor map 对象** | 不透明对象 **1024 bit（128B）**；`prefetch.tensormap` 地址 **128B 对齐** | PTX `tensormap`；`ptx-simple/ptx-isa-cache-hints.md` | `prefetch_tma_descriptor`（L91–97） |
| **mbarrier** | 对象 **8B 对齐**，类型 `.b64` | PTX §9.7.13.15 mbarrier | `Barrier` 放在 smem 末尾（L118–121） |
| **DSMEM（cluster）** | 建议合并访问、**32B 段对齐**（性能建议） | Hopper Tuning Guide §1.4.1.3 | multicast barrier `arrive(target_cta)`（L259–265） |

**何为「重复图案」（repeating pattern）？**

smem 有 32 个 bank。矩阵若按「逻辑上连续」的行/列直排，相邻线程容易撞上同一 bank（bank conflict）。**Swizzle** 是一种固定的 **地址重排规则**：在一小块地址范围内（如 128B 跨度内的多个 **16B chunk**），逻辑第 i 个元素对应的物理 bank 按硬件规定的方式打乱，从而让 WGMMA / TMA 并发访问时少冲突。

这块重排规则本身会 **周期性重复**——像墙纸花纹每隔固定距离出现一次：

```text
128B swizzle：每 1024B 地址区间，bank 重排规则相同（PTX Table 41）
  [0 .. 1023B]  图案 A
  [1024 .. 2047B]  又是图案 A（重复）
  …

64B swizzle → 每 512B 重复；32B swizzle → 每 256B 重复
```

PTX 说的「**重复图案起点须在 1024B 边界**」意思是：你告诉 WGMMA 的 smem 矩阵从哪开始读时，硬件默认 **第 0 号图案** 从地址 0、1024、2048… 这类边界算起。若 `smem_a` 的实际起点不在边界上，就要在 matrix descriptor 里设非零 **base offset** 告诉硬件「图案从中间某处相位开始」。DeepGEMM 用 `__align__(1024)` 把整块 smem 拉到边界上，这样各子 buffer（D、A、B…）的 descriptor 可以都用 **base offset = 0**，实现最简单。

TMA 侧的 swizzle（`CU_TENSOR_MAP_SWIZZLE_128B` 等）与 WGMMA 用的是 **同一套 bank 重排语义**——所以 A/B 用 TMA 载入后的 smem 布局，必须和 WGMMA `make_smem_desc` 声明的 swizzle 模式一致，否则「图案」对不上。

#### kernel 中的落地（L72–77 展开）

- **smem 基址 1024B 对齐**：满足 **128B swizzle → 1024B boundary**（上表第一行）；注释写「swizzle-128B」即指此。
- **A/B swizzle**（`kSwizzleA/BMode`）：TMA 按 tensor map 写入 smem 的 bank swizzle 布局，须与 WGMMA descriptor 的 swizzle 模式一致（PTX：descriptor bits 63–62 = 0/1/2/3 对应 none/128B/64B/32B）。
- **D 的 epilogue swizzle**（L382–404）：TMA store 描述符与 STSM 手写地址须落在同一 swizzle 图案；`kNumBankGroupBytes = 16` 对应 TMA **16B chunk** 粒度。
- **SFA** 每 stage 区 `constexpr_align(..., 128u)`（L77）：stage 间 padding，保证各 stage 起始落在 swizzle 友好边界。
- **SFB** 走 gmem 指针 + Math 线程标量路径，不受 TMA swizzle 约束，但仍需正确 stride（`kMajorSFB`）。

原则：**在 smem 边界就把 TMA、WGMMA、STSM、TMA store 四者的布局约束同时满足**；能 TMA 的走 TMA，不能的（SFB）才退回标量路径。对齐数值以 PTX / CUDA Driver API 为准，DeepGEMM 的 `1024`/`128`/`16` 可与上表逐项核对。

### 2.5 FP8 块缩放：与 MMA 解耦，在 FP32 里 promotion

```text
WGMMA:  FP8 × FP8 → FP32 accum（纯点积，不乘 scale）
之后:   final_accum += (scale_a × scale_b) × accum
```

- 硬约束 `BLOCK_K == 128`（L56）：与 per-128-channel FP8 scaling 对齐。
- **1D2D**：SFA 1D（TMA），SFB 2D（指针）；`kMajorSFB` 模板化。
- 边界 tile 用 **predicate** 选 `scale_b_0` / `scale_b_1`（L337），`dispatch_num_former_iters` 在编译期展开分支（L26–35、L271–276）。

原则：**不要把 scale 塞进 WGMMA**（硬件不支持、也不灵活）；在 FP32 accum 上做一次向量化 promotion，既正确又便于处理 2D SFB 与边界。

### 2.6 Persistent + 调度：SM 占满，而不是一 tile 一 CTA

- Grid 第一维 = `kNumSMs`（`num_sms` 个 CTA），每 CTA `while (scheduler.get_next_block)` 循环多块（L170、L224）。
- Scheduler 负责 **swizzle 块顺序**（L2 友好）、**grouped 索引**、**multicast 合法性**（L173–175）。

原则：**启动的 CTA 数 ≈ 物理 SM 数**，由 scheduler 动态分配 `(m,n)` tile，减少 launch 开销、提高占用率。

### 2.7 Cluster / TMA multicast：同 cluster 内共享读

- `kNumTMAMulticast`、`kIsTMAMulticastOnA`：cluster 内多 CTA 共享一次 TMA 读 A 或 B（L173–175、L189–199）。
- 边界 tile `is_tma_multicast_valid` 降为 1，避免错误多播。

原则：**在数据重复的场景（相邻 CTA 读同一份 A 或 B）用 multicast 减带宽**；与 persistent + cluster launch 配合。

### 2.8 JIT 静态特化：运行时只留「真动态」

模板参数固化：`BLOCK_M/N/K`、`kNumStages`、swizzle、cluster、部分 `SHAPE_*`、`kGemmType`、`epilogue_type_t` 等（L37–46）。Host `generate_impl` 按 problem size 选配置后 JIT 编译（见 04 篇）。

原则：**能在编译期知道的（tile、stage、major、是否 grouped）全部变成模板常量**，让 NVCC 展开循环、消分支；运行时只传 `shape_m/n/k` 与 tensor map。

### 2.9 重叠与预取：榨干空闲周期

| 技巧 | 位置 | 作用 |
|------|------|------|
| `prefetch_tma_descriptor` | L91–97 | 提前拉 tensor map 进 cache |
| SFB load 用 `threadIdx >= 32` | L234–236 | 与上一 block 的 TMA store 重叠 |
| `cudaGridDependencySynchronize` | L146 | 依赖 launch 链上等待前序 kernel |
| `tma_store_wait` 在下一 block 前 | L367–369 | epilogue store 与下一 tile 计算错开 |

原则：**任何「等内存」的窗口都尝试塞入不依赖该数据的工作**。

---

## 3. 开发思路：DeepGEMM 如何从零搭这个 kernel

可以按下面顺序理解（也是读码的「设计视角」顺序）：

```mermaid
flowchart TB
  subgraph P1["① 约束与 tile"]
    C1["BLOCK_K=128 + FP8 scaling 模型"]
    C2["JIT 选 BLOCK_M/N、stages、cluster"]
  end
  subgraph P2["② smem 蓝图"]
    S1["D | A[stage] | B[stage] | SFA | SFB | barriers"]
    S2["1024B 对齐 + swizzle 与 TMA/WGMMA 一致"]
  end
  subgraph P3["③ 双 warpgroup 骨架"]
    W1["TMA WG: 专职 load + pipeline"]
    W2["Math WG: WGMMA + scale + epilogue"]
  end
  subgraph P4["④ K 维主流水"]
    K1["mbarrier full/empty"]
    K2["TMA ∥ WGMMA"]
  end
  subgraph P5["⑤ Epilogue 闭环"]
    E1["FP32 accum × scale"]
    E2["STSM → smem_d → TMA store"]
  end
  subgraph P6["⑥ 外围能力"]
    X1["Scheduler: persistent + swizzle + grouped"]
    X2["模板分支: GemmType / epilogue / multicast"]
  end
  P1 --> P2 --> P3 --> P4 --> P5 --> P6
```

### 步骤说明

1. **先定缩放与 tile 语义**  
   1D2D = SFA 1D + SFB 2D → 决定 `BLOCK_K`、SFB 加载方式、promotion 逻辑。这是 **算法约束**，不是性能调优事后补丁。

2. **画 smem 地图**  
   按 **D → A → B → scale → barrier** 排布，先保证 TMA 与 WGMMA 能共存，再塞多 stage。`DG_STATIC_ASSERT`（L82–84）在编译期验证 WGMMA 不越界。

3. **拆 warpgroup 角色**  
   TMA 极简（40 寄存器、单线程发射）；Math 极重（WGMMA + 大量 FP32 寄存器）。这是 Hopper GEMM 的**结构性选择**，不是可选优化。

4. **接 K 维 pipeline**  
   用 `ClusterTransactionBarrier` 接 TMA 与 Math；先跑通 2 stage，再加 stage 数。

5. **做 epilogue 第二套通路**  
   Load pipeline 的 mbarrier **不**用于 TMA store（store 走 bulk-group）。STSM 手动 swizzle 是为 **TMA store 描述符** 服务，这是 DeepGEMM 与「纯 CUTLASS 实例」的差异点之一。

6. **套上 scheduler 与模板分叉**  
   同一 `sm90_fp8_gemm_1d2d_impl` 通过 `kGemmType` + scheduler 覆盖 Normal / grouped / batched；Host 多条 API 共用一份 device 代码。

7. **Host JIT 闭环**  
   Wrapper 负责 tensor map、模板实例化、`launch_bounds` 与 grid 维度的匹配（04 篇）。Device kernel **不持有 A/B/D 裸指针**，只认 `__grid_constant__` 描述符——减轻 kernel 参数带宽、利于 TMA prefetch。

---

## 4. 数据通路总览（原则落地）

```text
         Host JIT                          Device kernel
  make_tma_* → tensor_map  ──────────→  prefetch + tma::copy
                                              ↓
                                         smem A/B/SFA
                                              ↓
                                         WGMMA (FP8→FP32)
                                              ↓
                                    × scale_a × scale_b
                                              ↓
                                         STSM → smem_d
                                              ↓
                                    TMA store → global D

  sfb 指针 ─────────────────────────→  ld.global → smem_sfb
```

**开发信条**：global 侧尽量 **TMA + 描述符**；smem 侧布局 **同时为 TMA 与 WGMMA 合法**；寄存器侧 **尊重 fragment 布局，用 STSM 原样落地**；scale **在 MMA 之外、FP32 之中**处理。

---

## 5. 与「通用 GEMM 框架」的差异

| 维度 | CUTLASS `GemmUniversal` 路线 | DeepGEMM `sm90_fp8_gemm_1d2d.cuh` |
|------|-------------------------------|----------------------------------|
| 抽象层级 | 高层 C++ 模板组合 | 单文件手写 device 逻辑 + 薄封装 |
| CuTe 用法 | 广（Layout、TiledMMA…） | 窄（TMA copy/descriptor、少量 arch） |
| FP8 scale | 常作为 epilogue 或单独 pass | 嵌在 mainloop 后、STSM 前的 promotion |
| 输出 | 框架可选 | 本路径固定 BF16 + TMA store |
| 调优 | 实例化表 | JIT 按 shape 生成不同模板实例 |

这不是「谁更好」，而是 DeepGEMM 选择 **为推理 FP8 1D2D 主路径极致定制**，用 JIT 代替海量预编译实例。

---

## 6. 自检：是否理解了「原则」而非「行号」

- [ ] 能说出 **为何** TMA 与 WGMMA 必须分 warpgroup，而非仅记住 warp 编号
- [ ] 能解释 **为何** scale 在 WGMMA 之后乘，SFB 为何不走 TMA
- [ ] 能画出 **smem 五区 + barrier** 及其服务的指令
- [ ] 能说明 **persistent scheduler** 解决的是 occupancy 还是单 tile 算力
- [ ] 能区分 **load pipeline mbarrier** 与 **TMA store bulk-group** 两套同步
- [ ] 能概括 **JIT 模板化** 在本 kernel 里消掉了哪些运行时分支
- [ ] 能对照 Hopper Tuning Guide §1.4.1.2/1.4.1.3，说出 kernel 里哪几处是「官方推荐模式」的落地

### 6.1 参考答案

#### Q1：为何 TMA 与 WGMMA 必须分 warpgroup？

不是「规定用第几个 warp」，而是 **两类指令对线程组的要求根本不同**，混在同一 warpgroup 会同时伤害 **寄存器占用** 与 **流水重叠**：

| 维度 | TMA 侧 | Math 侧 |
|------|--------|---------|
| 指令形态 | `cp.async.bulk.tensor`：单线程发起、硬件异步搬运 | `wgmma.mma_async`：整个 warpgroup 协作、大量 FP32 累加寄存器 |
| 寄存器预算 | `warpgroup_reg_dealloc<40>`——刻意压低 | `warpgroup_reg_alloc<232/248>`——刻意抬高 |
| 并发模型 | 发完 TMA 即可去处理下一 stage | 必须 `warpgroup_arrive → wgmma → commit → wait` 成套执行 |

若同一 warpgroup 既发 TMA 又跑 WGMMA：要么寄存器上限卡在 ~40 装不下 accum，要么为 WGMMA 抬高上限后 TMA 侧浪费 occupancy。**分工** 后，TMA warpgroup 专职把下一 tile 搬进 smem，Math warpgroup 专职算当前 tile，二者只通过 smem + `full`/`empty` mbarrier 交接——这才是 Hopper Tuning Guide §1.4.1.2 所说的 **warp-specialized** 动机。  
「第三个 warp 做 TMA」（L166–168）只是 **避免 `BLOCK_M==32` 时与 WGMMA warp 抢同一组线程** 的工程细节，不是根本原因。

---

#### Q2：为何 scale 在 WGMMA 之后乘？SFB 为何不走 TMA？

**Scale 在 WGMMA 之后**

- WGMMA 硬件语义是 **纯 FP8×FP8 点积 → FP32 accum**，没有「每 128 通道乘一个 scale」的入口；把 scale 塞进 MMA 既不被支持，也会把 2D SFB 边界逻辑绑死在指令里。
- 1D2D 的 scale 是 **块级**（每 128 个 K 通道一对 `scale_a × scale_b`），在 FP32 上做 `final_accum += scale * accum`（L326–342）更灵活：可用 **predicate** 在 `scale_b_0` / `scale_b_1` 间切换，配合 `dispatch_num_former_iters` 处理 N 方向未对齐 tile。
- 在 FP32 做 promotion 也贴合 Hopper 对 FP32 吞吐的优化（Tuning Guide §1.4.1.4）。

**SFB 不走 TMA**

- **SFA** 布局规则：每 stage 一块 `(BLOCK_M,)` float，与 M 行一一对应 → 可用固定 tensor map + `tma::copy`（L192–194）。
- **SFB** 是 **2D** `(K/128, N/128)`，且每个 `(m,n)` block 实际要加载的行数 **运行时变化**（`num_sfb` 可能是 1 行或 2 行，取决于 `n_block_idx` 是否跨 scale 边界，L227–232）；stride 还依赖模板 `kMajorSFB`（MN vs K major，L238–239）。
- 为每个 block 动态改 tensor map 或发多趟不规则 TMA，成本高于 **Math 侧 warp 1+ 用 `ld.global` + `ptx::st_shared` 写 `smem_sfb`**（L236–244）；且故意让 `threadIdx >= 32` 做此事，是为了 **与上一 block 的 TMA store epilogue 重叠**（L234–235 注释）。
- 原则：**能静态描述、大块规则的走 TMA；形状随 block 变、量小的走标量**（§2.4 末）。

---

#### Q3：smem 五区 + barrier 及其服务的指令

五区指 **D、A、B、SFA、SFB**（barrier 区紧挨 SFB 之后，常算作第六块但单独记）：

```text
smem_buffer (__align__(1024))
┌─────────────────────────────────────────────────────────────┐
│ smem_d          BF16 输出 tile；服务 STSM + TMA store D      │
├─────────────────────────────────────────────────────────────┤
│ smem_a[0..S-1]  FP8 A，每 stage 一块；服务 TMA load + WGMMA  │
├─────────────────────────────────────────────────────────────┤
│ smem_b[0..S-1]  FP8 B，每 stage 一块；服务 TMA load + WGMMA  │
├─────────────────────────────────────────────────────────────┤
│ smem_sfa[0..S-1] float SFA，每 stage (BLOCK_M,)；TMA load   │
│                  + Math 侧 ld_shared(scale_a)               │
├─────────────────────────────────────────────────────────────┤
│ smem_sfb        float SFB；Math 侧 st_shared（gmem→smem）    │
│                 + ld_shared(scale_b)                        │
├─────────────────────────────────────────────────────────────┤
│ full_barriers[S]   mbarrier：TMA 写完 → Math 可读           │
│ empty_barriers[S]  mbarrier：Math 用完 → TMA 可覆写         │
└─────────────────────────────────────────────────────────────┘
  S = kNumStages
```

| 区域 | 生产者 | 消费者 | 关键指令 |
|------|--------|--------|----------|
| A/B/SFA | TMA warpgroup `tma::copy` | Math `WGMMA::wgmma` | `full.wait` / `empty.wait` 配对 |
| SFB | Math `ptx::st_shared` | Math `ptx::ld_shared` | `NamedBarrier` id=0（L246） |
| D | Math `STSM` | Math `SM90_TMA_STORE` | `NamedBarrier` id=1；`tma_store_wait/fence` |

---

#### Q4：persistent scheduler 解决 occupancy 还是单 tile 算力？

**主要是 SM 利用率（occupancy / 并行度），不是让单个 tile 算得更快。**

- Launch 时 grid 第一维 ≈ `kNumSMs`（物理 SM 数），每个 CTA 在 `while (scheduler.get_next_block)` 里 **连续处理多块** `(m,n)` tile（L170、L224）。
- 好处：(1) **减少 kernel launch 次数**；(2) 问题规模大时，**固定数量的 CTA 始终把 SM 占满**，避免「tile 数 ≫ SM 数」时一 tile 一 CTA 的调度开销；(3) 配合 `get_swizzled_block_idx` 改善 **L2 访问局部性**——这也是利用率/带宽层面，不是单 tile 内 WGMMA 指令变快。
- 单个 tile 的算力上界仍由 **BLOCK_M/N/K、WGMMA 条数、stage 数** 决定；scheduler 不改变一个 tile 内的 MMA 条数。

---

#### Q5：load pipeline mbarrier 与 TMA store bulk-group 两套同步

| | **K 维 load pipeline** | **Epilogue TMA store** |
|--|--------------------------|-------------------------|
| 机制 | `ClusterTransactionBarrier`（`full` / `empty`）+ `phase` | `tma_store_fence` / `tma_store_arrive` / `tma_store_wait`（bulk async **group**） |
| 参与者 | TMA warpgroup ↔ Math warpgroup | 仅 Math warpgroup 内子集线程 |
| 语义 | `full`：「本 stage A/B/SFA 已进 smem」；`empty`：「本 stage 可被 TMA 覆写」 | 「本批 STSM 已写完 smem_d」「本批 bulk store 已提交/完成」 |
| 与 stage 关系 | **多 stage 环形**复用，`phase` 在绕回 stage 0 时翻转 | **不占用** load 的 `full`/`empty`；每 block 任务末独立一轮 |
| 代码锚点 | L178–200、L289–320 | L367–369、L418–436 |

**为何两套**：TMA **load** 用 mbarrier 的 **tx-count** 跟踪异步字节到达；TMA **store** 在 PTX 上走 **`.bulk_group`** 完成语义，与 load 的 mbarrier 对象不共用。Epilogue 另用 `NamedBarrier`（id=1）在参与 STSM / store 的线程间对齐（L370、L419），仍不属于 load pipeline。

---

#### Q6：JIT 模板化消掉了哪些运行时分支？

Host `generate_impl` 按 problem 选好模板实参后，下列在 device 侧变为 **编译期常量** 或 **可展开循环**，运行时主要只剩 `shape_m/n/k` 与指针：

| 模板化项 | 消掉的分支 / 效果 |
|----------|-------------------|
| `BLOCK_M/N/K`、`kNumStages` | smem 尺寸、K 内层 `WGMMA` 次数、pipeline stage 数全部常量 |
| `kSwizzleA/B/DMode` | TMA atom 切分、STSM 地址公式固定 |
| `kGemmType` | `kIsBatchedMM`、`kWithGroupOffsetA/D`、scheduler 分支在 `if constexpr` 中消失 |
| `kMajorSFB` | SFB stride 公式二选一在编译期确定（L238–239） |
| `kMustUseUniformedScaleB`（由 `BLOCK_K % BLOCK_N` 推导） | 是否读第二行 `scale_b`、predicate 路径 |
| `kNumTMAMulticast`、`kIsTMAMulticastOnA` | multicast / `cluster_sync` / `empty.arrive(target)` 分支 |
| `SHAPE_M/N/K`（部分静态） | 已知维度时去掉运行时 shape 读取 |
| `dispatch_num_former_iters<0, kGap, kEnd>` | `num_former_iters` 在常见小 gcd 情形下 **完全编译期展开**（L271–276） |
| `FP8MMASelector<BLOCK_N>` | WGMMA 指令变体（N 宽）固定 |
| `epilogue_type_t` | D 的索引变换（如 grouped） |

仍保留的运行时逻辑：`scheduler.get_next_block`、`shape_*`、`grouped_layout` 内容、multicast 边界降级（`is_tma_multicast_valid`）。

---

#### Q7：对照 Tuning Guide §1.4.1.2 / §1.4.1.3 的落地（速查）

与 §7 详表一致，自检时记住 **「指南概念 → kernel 一眼可见处」** 即可：

| 指南 § | 推荐模式 | kernel 落地 |
|--------|----------|-------------|
| **§1.4.1.2** | TMA 在 gmem↔smem 搬 tile，少用寄存器搬 | `tma::copy`（A/B/SFA）、`SM90_TMA_STORE_2D/3D`（D） |
| **§1.4.1.2** | 单线程发 TMA，其余继续算 | `elect_one_sync()` + TMA warpgroup（L168） |
| **§1.4.1.2** | Warp-specialized：搬运 vs 计算分工 | TMA warpgroup / Math warpgroup（L162–209 / L210–439） |
| **§1.4.1.2** | 异步搬运 + barrier/pipeline | `full`/`empty` mbarrier + `phase`（L152–160、L178–320） |
| **§1.4.1.3** | Cluster 协作 | `kNumTMAMulticast`、`kIsTMAMulticastOnA` |
| **§1.4.1.3** | TMA multicast 减冗余读 | `SM90_TMA_LOAD_MULTICAST_2D`（`tma_copy.cuh`，L189–199） |
| **§1.4.1.3** | Cluster 初始化后同步 | `cute::cluster_sync()`（L139，`multicast > 1`） |
| **§1.4.1.3** | 边界不强行 multicast | `is_tma_multicast_valid` → `num_tma_multicast_*` 降为 1（L173–175） |

指南用 `cuda::memcpy_async` + `cuda::pipeline` 举例；本 kernel 用 **CuTe TMA + CUTLASS mbarrier**，模式同构、API 更底层。§7 对 Occupancy（`launch_bounds`、`reg_alloc/dealloc`）与 L2 swizzle 有补充互证。

---

## 7. 与 NVIDIA Hopper Tuning Guide 对照

对照本地 [Hopper Tuning Guide](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/hopper-tuning-guide/INDEX.md)（`cuda_skill/references/hopper-tuning-guide/`），将 `sm90_fp8_gemm_1d2d.cuh` 中的操作分为：**直接印证**、**间接相关**、**指南未覆盖**。

### 7.1 直接印证

#### §1.4.1.2 Tensor Memory Accelerator

指南强调的三点在 kernel 中均有对应实现：

| 指南建议 | kernel 操作 | 代码锚点 |
|----------|-------------|----------|
| TMA 在 gmem ↔ smem 间搬 tensor，避免用寄存器搬数据 | `tma::copy` 载 A/B/SFA；`SM90_TMA_STORE_2D` 写 D | L189–200、L434 |
| **单线程**发起 TMA，整块继续做别的事，必要时再 wait | TMA warpgroup 仅 `elect_one_sync()` 一线程发 TMA | L168 |
| **Warp-specialized**：部分 warp 专做搬运，其余只做计算 | TMA warpgroup vs Math warpgroup | L162–209 / L210–439 |
| 异步搬运 + barrier/pipeline 同步 | `ClusterTransactionBarrier`：`full`/`empty` + `arrive_and_expect_tx` | L118–131、L178–200、L289–320 |
| TMA **双向**（load + store） | K 维 load pipeline + epilogue store | L189–200、L421–436 |

指南示例 API 为 `cuda::memcpy_async` + `cuda::barrier`/`cuda::pipeline`；DeepGEMM 使用 **CuTe `SM90_TMA_*` + CUTLASS `ClusterTransactionBarrier`**，语义同层、API 不同。

#### §1.4.1.3 Thread Block Clusters

| 指南建议 | kernel 操作 | 代码锚点 |
|----------|-------------|----------|
| Cluster 用于 SM 间协作 | `kNumTMAMulticast`、`kIsTMAMulticastOnA` | L44、L173–175 |
| TMA 可在 cluster 内 **multicast** 到多 CTA smem | `SM90_TMA_LOAD_MULTICAST_2D`（`tma_copy.cuh`） | L189–199 |
| Cluster 需额外同步 | `cute::cluster_sync()`（multicast > 1） | L139 |
| 大 cluster 可能降低 active block → 应用 occupancy API 权衡 | Host `sm90.hpp` 限制 `cluster_m × cluster_n ≤ 2` | `csrc/jit_kernels/heuristics/sm90.hpp` |

边界 tile **动态关闭 multicast**（`is_tma_multicast_valid`），与指南「cluster 越大 occupancy 越需权衡」一致。

> **路径差异**：指南还介绍 **Distributed Shared Memory（DSMEM）** 直访 peer smem；本 kernel 选用 **TMA multicast** 将同一份 gmem tile 写入多 CTA smem——同属 cluster 协作，实现路径不同。

#### §1.4.1.1 Occupancy

| 指南约束 | kernel 应对 | 代码锚点 |
|----------|-------------|----------|
| 每线程最多 **255** 个 32-bit 寄存器 | TMA `warpgroup_reg_dealloc<40>`；Math `warpgroup_reg_alloc<232/248>` | L141–143、L164、L212 |
| H100 每 block 最多 **~227 KB** smem（dynamic opt-in） | 多 stage 的 D/A/B/SFA/SFB + barrier，`extern __shared__` | L71–121、L100 |
| 限制每 SM block 数以换大 smem/寄存器 | `__launch_bounds__(..., 1)` | L47 |
| Cluster kernel 用 `cudaOccupancyMaxActiveClusters` | Host heuristic 在 cluster、waves、L2 字节数间权衡 | `sm90.hpp` |

#### §1.2 CUDA Best Practices + §1.4.2 Memory

| 指南建议 | kernel 操作 |
|----------|-------------|
| 最大化 device 利用率 | Persistent：`while (scheduler.get_next_block)`，grid ≈ `num_sms` |
| 减少冗余 global 访问 | TMA multicast 共享 A/B；tensor map 描述规则 tile |
| Global 访问合并 | 交给 TMA bulk copy，SFB 等例外走标量路径 |
| 更大 L2，配合访问模式 | `get_swizzled_block_idx`——注释 **「Swizzle for better L2 usages」**（`scheduler/gemm.cuh` L98） |
| smem 可达 227KB/block、1024B 对齐减 bank conflict | `kSwizzleA/B/DMode` + smem `__align__(1024)`（L100–102） |
| §1.4.1.4：Hopper **FP32 吞吐 2×** | WGMMA 后在 **FP32** 做 scale promotion（L326–342） |

### 7.2 间接相关

| 指南 | kernel 延伸 | 说明 |
|------|-------------|------|
| TMA 可在 cluster 间搬 smem | 用 **multicast load**，非 DSMEM `ld.shared` 读 peer | 更符合「多 CTA 读同一份 A/B」 |
| `cuda::pipeline` | 手写 `mbarrier` + `phase`（buffer 转完一圈时 0↔1 切换） | 模式一致，API 更底层 |
| L2 persistence API | 仅 block **调度 swizzle** | 启发式 L2 友好，非 persist 原语 |
| TMA store 支持 **reduce**（add/min/max） | 普通 overwrite store | 本路径写 D，不需 reduce store |
| §1.4.2.3 Inline Compression | 未使用 | 指南可选特性 |

### 7.3 指南未覆盖（需查 Programming Guide / PTX）

| kernel 操作 | 说明 |
|-------------|------|
| **WGMMA** | FP8 Tensor Core 主计算；指南未单独成章 |
| **STSM / `stmatrix`** | 寄存器 fragment → smem，为 TMA store 准备布局 |
| **`warpgroup_reg_alloc/dealloc`** | warpgroup 级寄存器预算，比「每线程 255 regs」更细 |
| **`prefetch_tma_descriptor`** | 描述符预取，指南未提 |
| **FP8 block scaling（1D2D）** | 算法层设计，非架构调优指南内容 |

### 7.4 互证关系一览

```text
Hopper Tuning Guide              sm90_fp8_gemm_1d2d.cuh
─────────────────────            ─────────────────────────
§1.4.1.2 TMA gmem↔smem  ←────→  tma::copy + TMA_STORE_2D
  单线程发 TMA          ←────→  elect_one_sync (L168)
  Warp specialization   ←────→  TMA WG / Math WG
  async + barrier       ←────→  full/empty mbarrier pipeline
§1.4.1.3 Cluster        ←────→  multicast + cluster_sync
§1.4.1.1 Occupancy      ←────→  reg dealloc/alloc, launch_bounds(.,1)
§1.2 利用率            ←────→  persistent scheduler
§1.4.2.2 L2             ←────→  get_swizzled_block_idx
§1.4.1.4 FP32 吞吐      ←────→  scale promotion in FP32

（指南未写）WGMMA/STSM    ←───   见 05 篇 / blog/20 / PTX
```

**小结**：互证最强的是 **§1.4.1.2 TMA** 与 **§1.4.1.3 Cluster**——本 kernel 基本是按这两节描述的 Hopper 用法落地。Occupancy、L2 swizzle、利用率等为中等互证（具体 tile/stage/cluster 在 Host `sm90.hpp` 调）。WGMMA、STSM、FP8 scaling 需另查 Tensor Core / PTX 文档。

---

## 8. 系列索引

| 篇 | 文档 | 关系 |
|----|------|------|
| 04 | [04-sm90-fp8-2.1-api-to-jit-wrapper.md](./04-sm90-fp8-2.1-api-to-jit-wrapper.md) | Host 如何实例化本篇 kernel |
| 05 | [05-sm90-fp8-2.2-1d2d-cuh.md](./05-sm90-fp8-2.2-1d2d-cuh.md) | 逐段读码（行号、变量） |
| **05a**（本篇） | 原则与开发思路小结 | 设计层归纳 |
| 06 | —（导读未写；见 [plan/03 §2.3](../../plan/03-phase2-fp8-sm90.md)） | grouped scheduler 细节 |
