# 附录：SM100 heuristics 硬件约束 — 官方文档与 CUTLASS 原文摘录

> **本机依赖**：下文 `file:///home/cailun/codes/cuda_codes/...` 指向本机资料树，非 DeepGEMM 仓库内路径。


> **关联导读**：[07-heuristics-sm100.md](./07-heuristics-sm100.md)（`sm100.hpp` 规则）、[07-heuristics-sm100.md §1.1](./07-heuristics-sm100.md#11-这些规则体现了哪些-sm100-高性能原则)（高性能原则）、[07a-utccp.md](./07a-utccp.md)（UTCCP 专题）  
> **DeepGEMM 源码**：[`csrc/jit_kernels/heuristics/sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp)

本文对照 [07-heuristics-sm100.md](./07-heuristics-sm100.md) 与 `sm100.hpp` 中的 **硬件相关约束**，在 **PTX 官方文档**（本仓库镜像）与 **CUTLASS 源码/文档** 中查找对应说明，并 **摘录原文**。  
未在官方材料中找到直接表述的项单独标为 **DeepGEMM 工程推导**。

**文献路径说明**

| 来源 | 本仓库路径 | 在线文档 |
|------|------------|----------|
| PTX ISA（CUDA 文档镜像） | [`cuda_skill/references/ptx-docs/`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs) | [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) |
| PTX 速查（同上内容精简） | [`cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) | 同上 |
| CUTLASS 文档 | [`third-party/cutlass/media/docs/blackwell_functionality.md`](../../../third-party/cutlass/media/docs/blackwell_functionality.md) | [Blackwell SM100 GEMMs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html) |
| CUTLASS / CuTe 源码 | [`third-party/cutlass/include/`](../../../third-party/cutlass/include/) | — |

注：用户技能目录中的 `cutlass_skill/references/` 当前为空；CUTLASS 摘录来自 DeepGEMM  vendored `third-party/cutlass`。

---

## 1. 总览：约束是否有官方出处

| DeepGEMM / 07 篇中的约束 | `sm100.hpp` 位置 | 官方出处 | 本节 |
|--------------------------|-------------------|----------|------|
| TMEM 每 CTA **512 列** | `2×umma_n + tmem_sf_cols ≤ 512` | ✅ PTX §9.7.16.1 | [§2](#2-tensor-memory-tmem-容量) |
| TMEM 分配粒度 **32 列**、2 的幂 | SF 列数按 `/32` 估算 | ✅ PTX §9.7.16.1.2 | [§2](#2-tensor-memory-tmem-容量) |
| Block-scaled SF 在 TMEM，经 **`tcgen05.cp`** 从 SMEM 拷入 | UTCCP / `get_sf_uttcp_*` | ✅ PTX §9.7.16.9.2 | [§3](#3-tcgen05cp--utccp-smem--tmem) |
| SF 基本块 **128** 行/列（M/N） | `align(block_m/n, 128)` | ✅ CUTLASS `blackwell_functionality.md` + `sm100_blockscaled_layout.hpp` | [§4](#4-scale-factor-128-元素对齐) |
| Block-scaled **`tcgen05.mma` M=128** | `swap_ab → block_n=128`、`layout_ad_m=128` | ✅ PTX Shape 表 | [§5](#5-umma--tcgen05mma-形状) |
| **`tcgen05.mma` N：8..256 step 8** | `umma_n`、N 向 tile | ✅ PTX Shape 表 | [§5](#5-umma--tcgen05mma-形状) |
| K 向 block scale **每 16/32 元素一个 SF** | MXFP8FP4 pipeline | ✅ CUTLASS + PTX block scaling | [§6](#6-block-scaling-语义) |
| SF 须复制到 TMEM **32 个 lane partition** | UTCCP multicast / layout | ✅ PTX §9.7.16.10 | [§6](#6-block-scaling-语义) |
| SMEM **swizzle**：128B / 64B / 32B 模式 | `swizzle_* % 64`、K major 要 128B | ✅ PTX §9.7.16.10.6 + SMEM descriptor | [§7](#7-shared-memory-swizzle) |
| FP4 / 窄精度 **128 元素对齐** | `swizzle_*_requirement = 128` | ✅ CUTLASS Table 2 | [§7](#7-shared-memory-swizzle) |
| **`cta_group::2`** 双 CTA / cluster | `cluster_m×cluster_n≤2` | ✅ PTX 2CTA 模式 + `tcgen05.cp` | [§8](#8-cluster--cta_group2) |
| **`cp → mma`** 同一 tcgen05 pipeline | mainloop 顺序 | ✅ PTX memory consistency | [§3](#3-tcgen05cp--utccp-smem--tmem) |
| 单 CTA SMEM 上限 **232448 B** | `smem_capacity`、stage 计算 | ✅ CUTLASS `arch.h` | [§9](#9-smem-容量) |
| `2×umma_n + tmem_sf_cols ≤ 512` 具体公式 | `get_layout_candidates` | ⚠️ DeepGEMM 在 PTX 512 列预算上的 **实现级推导** | [§10](#10-deepgemm-推导未写进-ptx-的项) |
| `compare` 规则链、小 K 缩 block_n 等 | `compare`、`end=128` | ⚠️ **DeepGEMM heuristics 经验**，非 PTX 硬约束 | [§10](#10-deepgemm-推导未写进-ptx-的项) |
| 32B swizzle「性能差」而过滤 | `% 64 != 0` continue | ⚠️ PTX **允许** 32B 模式；过滤为 DeepGEMM 工程选择 | [§10](#10-deepgemm-推导未写进-ptx-的项) |

---

## 2. Tensor Memory（TMEM）容量

**对应 DeepGEMM**：`get_layout_candidates` 中 `2 * umma_n + tmem_sf_cols > 512`；`get_num_aligned_tmem_cols()` 等。

### PTX ISA §9.7.16.1 — Tensor Memory

> On architecture `sm_100a`/`sm_100f`, the 5th generation TensorCore's Tensor Memory has a two-dimensional structure of **512 columns and 128 rows per CTA**, with each cell being 32-bits in size.

来源：[`ptx-docs/.../9.7.16.1-tensor-memory.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.16.1-tensor-memory.md)

### PTX ISA §9.7.16.1.2 — Tensor Memory Allocation

> The allocation and deallocation of Tensor Memory is performed in terms of columns. **The unit of allocation is 32 columns** and the number of columns being allocated must be a power of 2. When a column is allocated, all 128 lanes of the column are allocated.

来源：同上。

### PTX 速查（本地镜像）

> - 512 columns x 128 lanes (rows) per CTA, each cell 32 bits.  
> - Allocation unit: 32 columns, power of 2, range [32, 512].

来源：[`ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) §Tensor Memory

---

## 3. `tcgen05.cp` / UTCCP（SMEM → TMEM）

**对应 DeepGEMM**：CuTe `SM100_UTCCP_4x32dp128bit_*`；[07a-utccp.md](./07a-utccp.md)。

### PTX ISA §9.7.16.9.2 — `tcgen05.cp`

> Instruction **`tcgen05.cp`** initiates an asynchronous copy operation from **shared memory** to the location specified by the address operand `taddr` in the **Tensor Memory**.

> `.shape = { .128x256b, .4x256b, .128x128b, .64x128b**, .32x128b*** }`

> Some of the `.shape` qualifiers require certain `.multicast` qualifiers.  
> 1. `.64x128b` requires `.warpx2::02_13` or `.warpx2::01_23`  
> 2. **`.32x128b` requires `.warpx4`**

来源：[`ptx-docs/.../9.7.16-tensorcore-5th-generation-family-instructions.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.16-tensorcore-5th-generation-family-instructions.md)（§9.7.16.9.2）

### PTX — Pipelined instruction pairs

> | Producer -> Consumer | Same cta_group, additional constraints |  
> | **`cp -> mma`** | Same cta_group |

来源：[`ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) §Pipelined Instruction Pairs

### CuTe — `SM100_UTCCP` = smem_desc → tmem

```cpp
static_assert(is_rmem<TS>::value, "Expected smem_desc src for SM100_UTCCP");
static_assert(is_tmem<TD>::value, "Expected tmem dst for SM100_UTCCP");
SM100_UTCCP_4x32dp128bit_1cta::copy(src[0], raw_pointer_cast(dst.data()));
```

DeepGEMM 使用的 `SM100_UTCCP_4x32dp128bit_*` 的 `ValID` 含 **`_32,_128,_4`** 形状（与 128 元素 SF 块、4×32 datapath 一致）：

```cpp
using ValID = Layout<Shape <_32,_128,_4>,
                     Stride<_DP,_1,  _DPx32>>;
```

来源：[`third-party/cutlass/include/cute/atom/copy_traits_sm100.hpp`](../../../third-party/cutlass/include/cute/atom/copy_traits_sm100.hpp)（`Copy_Traits<SM100_UTCCP_4x32dp128bit_1cta>`）

---

## 4. Scale Factor 128 元素对齐

**对应 DeepGEMM**：`num_utccp_aligned_elems = 128`；`align(block_m, 128)`。

### CUTLASS — Scale Factor Layouts

> The scale factor layout consists of a 512B basic-block structure, as illustrated in the diagram below. **Each block contains 128 M/N dimension and 4 scale factors (SF) along the K dimension.**

来源：[`third-party/cutlass/media/docs/blackwell_functionality.md`](../../../third-party/cutlass/media/docs/blackwell_functionality.md) §Scale Factor Layouts

### CUTLASS — `Sm100BlockScaledConfig`

```cpp
// A single indivisible block will hold 4 scale factors of 128 rows/columns (A/B matrix).
// 4 is chosen to make consecutive 32bits of data to have scale factors for only a single row (col).
// 32bits corresponds to the TMEM word size
using Blk_MN    = typename Sm100BlkScaledChunk::Blk_MN;  // _128 in Sm100BlockScaledBasicChunk
```

```cpp
// If MMA_N is 192, we need to operate at MMA_N = 256 granularity for UTCCP to work for ScaleFactorB.
// Both TMA and UTCCP will transfer scale factor B as if we have 256 columns in B matrix.
```

来源：[`third-party/cutlass/include/cutlass/detail/sm100_blockscaled_layout.hpp`](../../../third-party/cutlass/include/cutlass/detail/sm100_blockscaled_layout.hpp)

---

## 5. UMMA / `tcgen05.mma` 形状

**对应 DeepGEMM**：`layout_ad_m = 128`；SwapAB 时 `block_n == 128`；`umma_n = swap_ab ? block_m : block_n`。

### PTX 速查 — Shape/Type Summary（`cta_group::1`，block-scaled）

| `.kind` | M | N | K |
|---------|---|---|---|
| **`mxf8f6f4`** | **128** | 8..256 step 8 | 32 |
| **`mxf4`** | **128** | 8..256 step 8 | 64 |

> **cta_group::2**: M doubles (128/256), N steps become 16.

来源：[`ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) §tcgen05.mma

### CUTLASS — Block scaled 指令

> | tcgen05.mma.cta_group::[1\|2].kind::mxf8f6f4.block_scale | Block scaled mixed precision MMA ... |
> | tcgen05.mma.cta_group::[1\|2].kind::mxf4.block_scale | Block scaled MMA with A={mxf4} x B={mxf4} with **TN layouts** |

来源：[`blackwell_functionality.md`](../../../third-party/cutlass/media/docs/blackwell_functionality.md) 开篇指令表

---

## 6. Block scaling 语义

**对应 DeepGEMM**：MXFP8FP4 路径的 SFA/SFB smem 与 TMEM 列布局。

### CUTLASS

> Scale factors are applied to GEMM-K dimension such that **every 16 or 32 elements** of $A$ and $B$ matrices in K dimension have an associated scale factor.

> $D_{ij} = C_{ij} + \sum_{k} (A_{i,k} \times SFA_{i,k/SV}) \times (B_{j,k}\times SFB_{j,k/SV})$

### PTX ISA §9.7.16.10 — Block scaling

> `(A * scale_A) * (B * scale_B) + D`  
> where `scale_A` and `scale_B` are matrices residing in **Tensor Memory**.

> **Scale factors for `A` and `B` matrices need to be duplicated to all 32 lane partitions of tensor memory.**

来源：[`ptx-docs/.../9.7.16-tensorcore-5th-generation-family-instructions.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.16-tensorcore-5th-generation-family-instructions.md)（§9.7.16.10.7 附近）

---

## 7. Shared memory swizzle

**对应 DeepGEMM**：`swizzle_a/b_requirement` 64 或 128；K major 时要求 `swizzle_a/b_mode == 128`。

### PTX ISA §9.7.16.10.6 — Shared Memory Layout and Swizzling

> Table 55 Layout for swizzle atoms ...

| Swizzling mode | Leading Dimension | Swizzle atom layout (128b element) |
|----------------|-------------------|-------------------------------------|
| **128B Swizzling** with 32B atomicity | M/N | 8x4 |
| **128B Swizzling** with 16B atomicity | M/N | 8x8 |
| | **K** | **8x8** |
| **64B Swizzling Mode** | M/N | 4x8 |
| | K | 8x4 |
| **32B Swizzling Mode** | M/N | 2x8 |
| | K | 8x2 |

> The above shapes are for elements of size **128 bits**. For smaller element sizes, the same shapes would get multiplied along the leading dimension by a factor of **`128 / sizeof_bits(Element)`**.

来源：[`ptx-docs/.../9.7.16.10-tensorcore-5th-generation-matrix-multiply-and-accumulate-operations.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.16.10-tensorcore-5th-generation-matrix-multiply-and-accumulate-operations.md)

### PTX — Shared Memory Descriptor（swizzle 编码）

> | 61-63 | Swizzle: **0=none, 1=128B+32B atom, 2=128B, 4=64B, 6=32B** |

来源：[`ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) §Shared Memory Descriptor

### CUTLASS — 窄精度 128 元素对齐

> **Table 2** ... | float4_t | float4_t | TN, NN, NT, TT | **A Alignment 128** | **B Alignment 128** | f8f6f4 |

来源：[`blackwell_functionality.md`](../../../third-party/cutlass/media/docs/blackwell_functionality.md) Table 2（节选）

---

## 8. Cluster / `cta_group::2`

**对应 DeepGEMM**：`cluster_m×cluster_n≤2`；multicast 整除；swap 时 `cluster_m=1`。

### PTX — 2CTA / CTA Pair Mode

> - **CTA pair**: two CTAs in a cluster whose `%cluster_ctarank` differs only in bit 0.  
> - **`.cta_group::2`**: tcgen05 ops access TMEM of **both CTAs in the pair**.  
> - **`.cta_group::1`**: operate on current CTA's TMEM only.

> When `.cta_group::2` is specified, the data is copied into the Tensor Memory of **both the current and the peer CTAs**.

来源：[`ptx-simple/ptx-isa-sm100-blackwell.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-simple/ptx-isa-sm100-blackwell.md) §2CTA；[`ptx-docs` §9.7.16.9.2](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.16-tensorcore-5th-generation-family-instructions.md)

### PTX — `.blocksareclusters`

> Specifies that **CUDA thread blocks are mapped to clusters**. Kernel-level directive.

来源：同上 §`.blocksareclusters`

---

## 9. SMEM 容量

**对应 DeepGEMM**：`static constexpr int smem_capacity = 232448`；`get_pipeline_config` stage 计算。

### CUTLASS `arch.h`

```cpp
constexpr int sm100_smem_capacity_bytes = 232448;
```

来源：[`third-party/cutlass/include/cutlass/arch/arch.h`](../../../third-party/cutlass/include/cutlass/arch/arch.h)

CUTLASS Blackwell 架构文档亦写 datacenter SM100 shared memory 约 **227 KB**（与 232448 B 一致）。

---

## 10. DeepGEMM 推导、未写进 PTX 的项

以下规则出现在 `sm100.hpp` / [07-heuristics-sm100.md](./07-heuristics-sm100.md) 中，**不能在 PTX/CUTLASS 中找到同一句硬约束**，属于 DeepGEMM 在官方约束之上的 **实现或 heuristics 选择**。

### 10.1 `2 * umma_n + tmem_sf_cols ≤ 512`

- **依据**：PTX 规定每 CTA TMEM **512 列**（§2）；block-scaled 路径在 TMEM 中同时占用 **accumulator 列**（与 `umma_n` 相关）和 **SF 列**（`tmem_sf_cols = sf_block_m/32 + sf_block_n/32`，列分配单位 32）。
- **性质**：DeepGEMM kernel 对 TMEM 列预算的 **保守检查**；PTX 未给出该线性不等式的 closed form。

### 10.2 `swizzle_*_mode % 64 != 0` 则淘汰

- PTX **定义** 32B swizzle 模式（descriptor 编码 `6=32B`），并未称 32B「禁止」。
- DeepGEMM 注释（SM90 同源）：「32B's performance is low」—— **性能启发式**，非 ISA 非法。

### 10.3 `compare` 规则链（wave / cluster / tile 和…）

- 纯 Host 侧 **经验排序**；PTX/CUTLASS 不提供等价 API。

### 10.4 小 K 时 `block_n` 上界 128

- `sm100.hpp` 注释：「For small K, fewer store blocks improve store/compute overlap」—— **DeepGEMM epilogue 经验**，非 PTX 要求。

### 10.5 `std::lcm(16|32, block_*_multiple_of)`

- 软件 **枚举步长** 设计；见 [07-heuristics-sm100.md §4.3.1](./07-heuristics-sm100.md#431-枚举步长stdlcm-做什么) 与 [03-heuristics-runtime.md §6](./03-heuristics-runtime.md#6-block_m_multiple_of--block_n_multiple_of)。

---

## 11. 阅读建议

1. 先读 [07-heuristics-sm100.md §1.1](./07-heuristics-sm100.md#11-这些规则体现了哪些-sm100-高性能原则) 理解 **原则**。  
2. 用本文 **§1 总览表** 区分「硬件硬约束」与「DeepGEMM 推导」。  
3. Block-scaled / UTCCP 细节继续读 [07a-utccp.md](./07a-utccp.md)。  
4. 在线查阅时以 NVIDIA PTX ISA **§9.7.16 Tensorcore 5th Generation** 与 CUTLASS **Blackwell SM100 GEMMs** 为准；本地镜像路径见文首表。

---

## 12. 系列索引

| 篇 | 文档 |
|----|------|
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) |
| 07a | [07a-utccp.md](./07a-utccp.md) |
| **07b**（本篇） | `07b-sm100-hardware-constraints-sources.md` |
