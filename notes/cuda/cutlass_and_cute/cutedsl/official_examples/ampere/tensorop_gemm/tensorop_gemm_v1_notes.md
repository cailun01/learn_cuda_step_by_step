# TensorOp GEMM V1 完全指南：从零理解 CuTe DSL 的 Tensor Core GEMM

> 本文基于 `tensorop_gemm_v1.py` —— 一个去掉所有性能优化、只保留核心逻辑的最简 Tensor Core GEMM 实现。

---

## 第零部分：前置知识 —— GEMM 到底在算什么？

### 0.1 矩阵乘法的数学定义

GEMM = **GE**neral **M**atrix **M**ultiply：\( C = A \times B \)

**标准定义**（行×列形式）：

```
C[m, n] = Σ_k  A[m, k] × B[k, n]
```

其中 A 是 M×K 矩阵，B 是 K×N 矩阵，C 是 M×N 矩阵。

**但本代码中 B 的存储方式不同！**

在 V1 中，B 存储为 shape `(N, K)`，即 B 的每一行是一个"N 向量"。
计算变成：

```
C[m, n] = Σ_k  A[m, k] × B[n, k]
```

这等价于 \( C = A \times B^T \)（先转置 B 再乘）。这是 CUTLASS 的惯例，因为这样 A 和 B 都可以沿 K 维度对齐访问。

### 0.2 为什么 GEMM 需要分块（Tiling）？

**问题**：GPU 的全局内存（GMEM）延迟极高（~400 cycles），如果每次计算都直接读 GMEM，性能会很差。

**解决方案**：分块计算 + 多级缓存

```
全局内存 (GMEM, ~80GB, 慢)
    ↓  搬一小块到
共享内存 (SMEM, ~164KB/SM, 快)
    ↓  搬更小块到
寄存器 (Register, ~256KB/SM, 最快)
    ↓  执行
Tensor Core MMA 指令
```

**分块策略**：

```
              N
         ┌─────────────┐
         │             │
    M    │      C      │   C 被分成很多 128×128 的小块
         │             │   每个 CTA (Thread Block) 负责一块
         └─────────────┘

对于每个 128×128 的 C 块:
  需要 A 的 128×K 和 B 的 128×K（注意 B 是 (N,K) 形状）
  K 也太大了，再沿 K 切成 32 的小段

所以每个 CTA 的工作 = 循环 K/32 次:
  每次加载 A[128×32] 和 B[128×32] → SMEM
  计算 C[128×128] += A[128×32] × B[128×32]^T
```

### 0.3 三级并行层次

| 层次 | 硬件单元 | 数据位置 | 大小 | V1 中的体现 |
|------|---------|---------|------|------------|
| Grid 级 | SM | GMEM | 整个矩阵 | `grid_dim`, `local_tile` |
| CTA 级 | Thread Block | SMEM | 128×128×32 | `cta_tiler`, `sA/sB` |
| Warp/Thread 级 | Warp (32 threads) | Register | 16×8×16 (MMA) | `tiled_mma`, `partition_A/B/C` |

---

### 0.4 Tensor Core 编程简介

#### Tensor Core 是什么？

Tensor Core 是 NVIDIA 从 Volta 架构开始引入的专用矩阵乘法硬件单元，专为深度学习中的 GEMM 计算加速而设计。与普通 CUDA Core（每个线程执行一次标量 FMA）不同，Tensor Core 以**矩阵块**为单位执行乘加运算。

在 Ampere 架构上，单条 Tensor Core 指令的形状为 **m16n8k16**，即：

```
一次 MMA 指令：
  输入 A: 16×16 (FP16)
  输入 B: 8×16  (FP16，实际为 16×8 的转置)
  输出 C: 16×8  (FP32)
```

一次指令完成 `16 × 8 × 16 × 2 = 4096` 次浮点运算（乘加各算一次），而普通 CUDA Core 一条 FMA 只完成 2 次运算。

#### 核心要点：计算粒度是 Warp，不是线程

这是 Tensor Core 编程与普通 CUDA 编程最根本的区别：

> **普通 SIMT 模型**：每个线程独立执行，线程之间逻辑上没有依赖。
>
> **Tensor Core MMA**：**一个 Warp（32 个线程）协同执行一条 MMA 指令**，任何一个线程缺席，整条指令都无法完成。

这意味着：

- 矩阵 A/B/C 的数据被**分散持有**在 warp 的 32 个线程的寄存器中，每个线程持有矩阵的一个"片段"（fragment）
- 每个线程"看到"的是它自己负责的那几个元素，但硬件层面 32 个线程联动才完成一次 m16n8k16 计算
- CuTe DSL 通过 `make_fragment_A/B/C` 和 `partition_A/B/C` 抽象了这种分片关系，让程序员能用"单线程视角"编写代码，底层仍是 warp 协作

#### 数据如何分布在 32 个线程中？

以 Ampere m16n8k16、FP16 输入、FP32 输出为例：

```
A 矩阵 (16×16, FP16)
  每个线程持有 8 个 FP16 元素（分布在 M 和 K 两个维度）
  32 个线程 × 8 = 256 个元素 = 16×16 ✓

B 矩阵 (16×8, FP16)
  每个线程持有 4 个 FP16 元素
  32 个线程 × 4 = 128 个元素 = 16×8 ✓

C 矩阵 (16×8, FP32)
  每个线程持有 4 个 FP32 元素（两个 M 行 × 两个 N 列）
  32 个线程 × 4 = 128 个元素 = 16×8 ✓
```

CuTe 把每个线程持有的这些元素称为 **fragment**，它存储在寄存器（Register File）中，对应代码中的 `tCrA`、`tCrB`、`tCrC`。

#### SMEM 与 ldmatrix 的作用

由于全局内存延迟高，A/B 数据先经 `cp.async`（或同步拷贝）搬入 **共享内存（SMEM）**，然后再用 `ldmatrix` 指令从 SMEM 加载到寄存器，完成最终的 fragment 分配。

```
GMEM (全局内存)
  │  cute.copy / cp.async
  ▼
SMEM (共享内存, 一个 CTA 内所有 Warp 共享)
  │  ldmatrix (Tensor Core 专用 SMEM→寄存器指令)
  ▼
Register (寄存器, 每个线程私有 fragment)
  │  mma.sync (Warp 协作执行 m16n8k16)
  ▼
Register (累加器 fragment, FP32)
  │  cute.copy
  ▼
GMEM (写回 C 矩阵)
```

V1 版本用 `autovec_copy` 替代 `ldmatrix`（V3 才引入），但数据流向相同。

#### 为什么需要 Tiled MMA？

单条 m16n8k16 只覆盖 16×8 的输出，而一个 CTA 要计算 128×128 的输出块，需要将 MMA atom 在 M/N 方向重复铺排：

```
atom_layout_mnk = (2, 2, 1)
  → M 方向铺 2 次 × N 方向铺 2 次 = 4 个 warp 并行执行 MMA
  → 每次 Tiled MMA 覆盖：(2×16) × (2×8) = 32×16 的输出

再通过 K 方向的循环（k_tile × k_block）累加完整个 K 维度。
```

`make_tiled_mma` 就是描述这种"如何把 atom 铺满 CTA Tile"的蓝图对象，而 `get_slice(tidx)` 则把这张蓝图投影到单个线程的视角。

---

### 0.5 CuTe DSL 的核心抽象

> 本节内容基于 CUDA 专家 reed 的知乎系列文章（[Layout](https://zhuanlan.zhihu.com/p/661182311)、[Layout 代数解释](https://zhuanlan.zhihu.com/p/662089556)、[Tensor](https://zhuanlan.zhihu.com/p/663093816)、[MMA 抽象](https://zhuanlan.zhihu.com/p/663092747)、[Copy 抽象](https://zhuanlan.zhihu.com/p/666232173)、[简单 GEMM 实现](https://zhuanlan.zhihu.com/p/667521889)），这些文章描述的是 C++ 版本的 CuTe，其设计思想与 CuTe DSL（Python）完全一致。

CuTe DSL 的核心抽象可分为四层：**Layout → Tensor → Copy → MMA**。它们自底向上构建，共同支撑起 GEMM 等高性能算子的表达。

---

#### 抽象一：Layout —— 坐标到地址的映射函数

**Layout 本质是一个函数**：将逻辑坐标映射到物理内存偏移量。

```
offset = Layout(coordinate) = Σ(coordinate_i · stride_i)
```

Layout 由两部分组成：

| 组成 | 含义 |
|------|------|
| **Shape** | 逻辑空间的结构，描述各维度的大小 |
| **Stride** | 每个维度上移动 1 步对应的物理地址偏移量 |

**层次化 Layout（Hierarchy Layout）** 是 CuTe 最重要的创新：传统 stride 描述要求每个轴只有一个 stride 值（即轴必须单调），无法表达"分块"后的复杂排布。CuTe 允许 Shape 和 Stride 本身是嵌套结构（Tensor 套 Tensor），例如：

```
# 一个 4×8 的矩阵，按 2×4 分块后的层次化表示：
shape:  (4, (2, 4))    # 行方向 4 个元素；列方向：内层 2 列，外层重复 4 次
stride: (2, (1, 8))    # 对应各层的地址步长
```

在 Layout 之上定义了一套**代数运算**，正是这些运算支撑了 CuTe 所有上层抽象：

| 运算 | 语义 | GEMM 中的用途 |
|------|------|--------------|
| **slice**（切片） | 固定部分维度，全选其余维度 | 选取某个 K-tile |
| **product**（乘法） | 将一个 Layout 重复若干次 | 构造 TiledMMA/TiledCopy 的线程-数据映射 |
| **divide**（除法） | 将 Layout 按 tile 大小分块 | `local_tile`、`partition` 的底层实现 |
| **composition**（复合） | 函数复合，串联两层映射 | SMEM Swizzle 布局 |
| **right_inverse**（右逆） | 找逆映射 | retile 操作的基础 |

---

#### 抽象二：Tensor —— Layout + 存储

**Tensor = Layout + Storage**（指针 或 寄存器）

```python
# 堆上 Tensor（GMEM/SMEM，持有指针）
mA = make_tensor(make_gmem_ptr(ptr), make_shape(M, K), make_stride(K, 1))

# 栈上 Tensor（寄存器 fragment，Layout 必须为静态）
tCrC = tiled_mma.make_fragment_C(tCgC)
```

CuTe 中的 Tensor **不同于深度学习框架中的 Tensor**：

| | 深度学习框架 Tensor | CuTe Tensor |
|-|--------------------|----|
| 核心作用 | 数据实体，Tensor 间运算产生新 Tensor | 数据的**逻辑描述**，变换只改 Layout，不移动数据 |
| `local_tile` | 产生新的数据副本 | 只改变 Layout，底层指针不变 |
| 设计目标 | 表达计算图 | 表达数据排布和分块策略 |

关键操作：

| API | 作用 |
|-----|------|
| `local_tile(tensor, tile, coord)` | 从大 Tensor 中按 tile 大小切出指定坐标的子块 |
| `local_partition(tensor, tile)` | 将大 Tensor 分块后，每块取出对应线程的元素 |
| `recast<NewType>(tensor)` | 重解释数据类型（类似 `reinterpret_cast`） |
| `make_fragment_like(tensor)` | 在寄存器（栈）上分配与给定 Tensor 形状相同的 fragment |

---

#### 抽象三：MMA —— 五层分层抽象

CuTe 对 Tensor Core MMA 的抽象分为五层，从底层硬件指令到单线程视角的任务分配：

```
MMAOperation          ← 封装 PTX 指令（mma.sync），定义寄存器类型和 fma 接口
      ↓
MMA_Traits            ← 提供 MMAOperation 使用者所需的元信息：
                         指令形状 Shape_MNK、线程-数据映射 ALayout/BLayout/CLayout
      ↓
MMA_Atom              ← 最小不可分割的 MMA 单元（一个 warp 执行一次 mma.sync）
      ↓
TiledMMA              ← 将 Atom 在 M/N/K 方向重复（AtomLayoutMNK），
                         形成覆盖 CTA Tile 的"MMA 蓝图"
      ↓
ThrMMA                ← 由 tiled_mma.get_slice(tidx) 获得，
                         "我这个线程"在 TiledMMA 中的角色和数据视图
```

对应 CuTe DSL 中的 API 调用链：

```python
op         = cute.nvgpu.warp.MmaF16BF16Op(...)        # MMAOperation + Traits
tC         = cute.make_layout(atom_layout_mnk)         # AtomLayoutMNK
tiled_mma  = cute.make_tiled_mma(op, tC, ...)          # TiledMMA
thr_mma    = tiled_mma.get_slice(tidx)                 # ThrMMA ← 分界线
tCsA       = thr_mma.partition_A(sA)                   # 线程视图下的 A 数据
tCrC       = tiled_mma.make_fragment_C(tCgC)           # 累加器 fragment
cute.gemm(tiled_mma, tCrC, tCrA, tCrB, tCrC)          # 触发计算
```

各层职责对照：

| 功能 | 对应抽象 |
|------|---------|
| 指令 + 寄存器类型 | `MMAOperation` |
| 指令形状 + 线程-数据映射 | `MMA_Traits` |
| 原子能力（单 warp，一次 mma.sync） | `MMA_Atom` |
| 块状能力（多 Atom 铺满 CTA Tile） | `TiledMMA` |
| 线程级数据划分 | `ThrMMA`（`get_slice` + `partition_A/B/C`） |
| 触发执行 | `cute.gemm(tiled_mma, ...)` |

---

#### 抽象四：Copy —— 与 MMA 对称的五层抽象

Copy 抽象解决"数据如何在各级存储之间搬运"的问题，其结构与 MMA 完全对称：

```
CopyOperation         ← 封装拷贝 PTX 指令（ldmatrix / cp.async / LDS 等）
      ↓
Copy_Traits           ← 补充操作所需的元信息：线程 ID 映射、源/目标数据 Layout
      ↓
Copy_Atom             ← 最小不可分割的拷贝单元（单次指令能搬的数据量）
      ↓
TiledCopy             ← 将 Atom 重复，形成覆盖整个 Tile 的"拷贝蓝图"
      ↓
ThrCopy               ← 由 tiled_copy.get_slice(tidx) 获得，
                         "我这个线程"负责搬哪些元素
```

对应 CuTe DSL 中的 API 调用链：

```python
atom_copy   = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), dtype, ...)  # Copy_Atom
tiled_copy  = cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout) # TiledCopy
thr_copy    = tiled_copy.get_slice(tidx)                                       # ThrCopy
tAgA        = thr_copy.partition_S(gA)   # 当前线程负责读哪些 GMEM 元素
tAsA        = thr_copy.partition_D(sA)   # 当前线程负责写哪些 SMEM 元素
cute.copy(tiled_copy, tAgA, tAsA)        # 触发拷贝
```

值得特别关注的是 **`ldmatrix` 指令**（V3 引入）：这是 Turing 及以后架构提供的专用 SMEM→寄存器加载指令，warp 内每个线程提供一个 SMEM 地址（16 Bytes），32 个线程协作一次完成整个 16×16 FP16 矩阵的加载，并自动分配到各线程的寄存器 fragment 中，比普通 LDS 指令效率高得多。

| 功能 | 对应抽象 |
|------|---------|
| 指令 + 存储层次 | `CopyOperation` |
| 线程-数据 Layout | `Copy_Traits` |
| 原子拷贝能力 | `Copy_Atom` |
| 块状拷贝能力 | `TiledCopy` |
| 线程级数据划分 | `ThrCopy`（`partition_S/D`，`retile_S/D`） |
| 触发执行 | `cute.copy(tiled_copy, src, dst)` |

---

#### 四层抽象的关系总览

```
Layout    ─── 逻辑坐标 → 物理偏移的映射函数，支持层次化描述和代数运算
   ↓
Tensor    ─── Layout + Storage，描述数据排布；变换只改 Layout，不移动数据
   ↓
Copy      ─── 数据搬运蓝图：CopyOperation → Atom → TiledCopy → ThrCopy → cute.copy
   ↓
MMA       ─── 矩阵乘蓝图： MMAOperation  → Atom → TiledMMA  → ThrMMA  → cute.gemm
```

**统一的设计模式**：Copy 和 MMA 都遵循"**指令封装 → Traits 适配 → Atom 原子 → Tiled 扩展 → get_slice 下沉到线程**"的五层模式。`get_slice(tidx)` 是整个编程模型从 Collective（集体）视角到 Thread（单线程）视角的**统一分界线**。

---

### 0.6 用 CuTe DSL 开发 GEMM 算子的基本步骤

CuTe DSL 的编程模型分为两层：**Tile 层（Collective 视角）** 和 **线程层（Thread 视角）**，分界线是 `get_slice(tidx)`。开发一个 GEMM 算子通常按以下步骤进行。

#### 步骤一：确定超参数（`__init__`）

在类的初始化阶段，确定所有静态配置：

| 超参数 | 含义 | V1 示例 |
|--------|------|---------|
| `ab_dtype` / `c_dtype` / `acc_dtype` | 输入、输出、累加器的数据类型 | `Float16` / `Float16` / `Float32` |
| `cta_tiler` | 每个 CTA 负责的 Tile 大小 `(bM, bN, bK)` | `(128, 128, 32)` |
| `mma_inst_shape` | MMA 指令形状 `(m, n, k)` | `(16, 8, 16)` ← Ampere m16n8k16 |
| `atom_layout_mnk` | MMA atom 在 M/N/K 方向的复制次数 | `(2, 2, 1)` → 4 warps, 128 线程 |

#### 步骤二：构建 Collective 蓝图（`@cute.jit` 的 `__call__`）

这一阶段在 Host 端、JIT 编译期执行，构建描述"整个 CTA 如何处理数据"的对象，此时**尚不涉及任何具体线程**。

**2.1 设计 SMEM 布局**

```python
sA_layout = cute.make_layout((bM, bK), stride=(1, bM))  # M-major，列主序
sB_layout = cute.make_layout((bN, bK), stride=(1, bN))  # N-major，列主序
smem_size = cute.size_in_bytes(ab_dtype, sA_layout) + cute.size_in_bytes(ab_dtype, sB_layout)
```

V1 使用最简单的列主序，无 Swizzle（可能有 bank conflict，但正确性不受影响）。

**2.2 构建 TiledCopy（GMEM → SMEM 拷贝蓝图）**

```python
atom_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), ab_dtype, num_bits_per_copy=128)
tiled_copy_A = cute.make_tiled_copy_tv(atom_copy, thread_layout_A, value_layout_A)
tiled_copy_B = cute.make_tiled_copy_tv(atom_copy, thread_layout_B, value_layout_B)
```

- `make_copy_atom`：定义单次拷贝的指令类型和宽度（V1 用同步的 `CopyUniversalOp`，128-bit = 8 个 FP16）
- `make_tiled_copy_tv`：将所有线程和每个线程的多次搬运组合成覆盖整个 Tile 的"平铺拷贝"

**2.3 构建 TiledMMA（Tensor Core 计算蓝图）**

```python
op = cute.nvgpu.warp.MmaF16BF16Op(ab_dtype, acc_dtype, mma_inst_shape)
tC = cute.make_layout(atom_layout_mnk)   # (2, 2, 1)：4 个 warp 的布局
tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
```

- `MmaF16BF16Op`：封装底层 m16n8k16 PTX 指令
- `make_tiled_mma`：将单个 warp 的 MMA atom 在 M/N 方向复制，形成覆盖整个 Tile 的 Tiled MMA

**2.4 计算 Grid 维度并 launch kernel**

```python
grid_dim = *cute.ceil_div(mC.shape, (bM, bN)), 1
self.kernel(...).launch(grid=grid_dim, block=[num_threads, 1, 1], smem=smem_size)
```

#### 步骤三：在 Kernel 内执行计算（`@cute.kernel`）

GPU Kernel 内部分为 Tile 层操作、Tile→Thread 的映射，以及主循环和 Epilogue 四个阶段。

**3.1 CTA 级 Tile 切分（Tile 层，Collective 视角）**

```python
gA = cute.local_tile(mA, tiler=cta_tiler, coord=(bidx, bidy, None), proj=(1, None, 1))
gB = cute.local_tile(mB, tiler=cta_tiler, coord=(bidx, bidy, None), proj=(None, 1, 1))
gC = cute.local_tile(mC, tiler=cta_tiler, coord=(bidx, bidy, None), proj=(1, 1, None))
sA = smem.allocate_tensor(ab_dtype, sA_layout, 16)
sB = smem.allocate_tensor(ab_dtype, sB_layout, 16)
```

`local_tile` 根据 CTA 的 `(bidx, bidy)` 坐标，从全局矩阵中切出当前 CTA 负责的子块；`K` 方向保留为额外维度（即 `k_tile` 索引）。

**3.2 从 Tile 层到线程层（分界线：`get_slice(tidx)`）**

这是 CuTe 编程模型最关键的一步——将 Collective 视角降维至单线程视角：

```python
# Copy 分区：每个线程知道自己负责搬哪些元素
thr_copy_A = tiled_copy_A.get_slice(tidx)
tAgA = thr_copy_A.partition_S(gA)   # GMEM 源（含 k_tile 维度）
tAsA = thr_copy_A.partition_D(sA)   # SMEM 目标

# MMA 分区：每个线程知道自己持有哪些寄存器片段
thr_mma = tiled_mma.get_slice(tidx)
tCsA = thr_mma.partition_A(sA)      # SMEM A 的 MMA 视图
tCsB = thr_mma.partition_B(sB)      # SMEM B 的 MMA 视图
tCgC = thr_mma.partition_C(gC)      # GMEM C 的 MMA 视图
tCrA = tiled_mma.make_fragment_A(tCsA)   # A 的寄存器片段
tCrB = tiled_mma.make_fragment_B(tCsB)   # B 的寄存器片段
tCrC = tiled_mma.make_fragment_C(tCgC)   # 累加器（FP32），清零
```

**3.3 主循环（Mainloop）——沿 K 方向累加**

```
for k_tile in range(k_tile_count):          # 外层：K 方向的大块（每块 bK=32）
    GMEM → SMEM：cute.copy(tiled_copy_A, tAgA[..., k_tile], tAsA)
    cute.arch.sync_threads()                # 等待 SMEM 写完
    for k_block in range(num_k_block):      # 内层：每个 MMA 处理 K=16（共 2 次）
        SMEM → Register：cute.autovec_copy(tCsA[..., k_block], tCrA[..., k_block])
        MMA 计算：cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)
    cute.arch.sync_threads()                # 等待 MMA 完成，再加载下一块
```

V1 的主循环是最朴素的"加载→等待→计算→等待"模式，无流水线、无预取。

**3.4 Epilogue——写回结果**

```python
tCrD = cute.make_fragment_like(tCrC, c_dtype)
tCrD[None] = tCrC.load().to(c_dtype)        # FP32 → FP16
cute.copy(atom_copy_out, tCrD, tCgC)        # 寄存器 → GMEM
```

#### 完整流程总览

```
Host 端（__init__）
  └── 确定超参数：数据类型、Tile 大小、MMA 指令、线程数

Host 端（@cute.jit 的 __call__）            ← Tile 层蓝图
  ├── make_layout：SMEM 布局
  ├── make_copy_atom + make_tiled_copy_tv：GMEM→SMEM 拷贝蓝图
  ├── make_tiled_mma：Tensor Core 计算蓝图
  └── kernel.launch：配置 Grid/Block/SMEM 并启动

GPU Kernel（@cute.kernel）
  ├── local_tile：CTA 级切分（Tile 层）
  ├── SmemAllocator：分配共享内存（Tile 层）
  ├── get_slice(tidx) + partition_S/D/A/B/C  ← 分界线：Tile 层 → 线程层
  ├── make_fragment_A/B/C：分配寄存器片段
  ├── Mainloop：for k_tile → copy(GMEM→SMEM) → sync → for k_block → copy(SMEM→Reg) → gemm → sync
  └── Epilogue：类型转换 → copy(Reg→GMEM)
```

---

### 0.7 atom的含义
在 CuTe/CuTe DSL 的语境中，**"atom"（原子）** 借鉴了物理学中"原子是不可再分的最小单元"的含义，指**硬件层面不可再分割的最小操作单元**。

---

#### 核心含义：硬件上不可分割的最小指令单元

一个 atom 直接对应**一条硬件指令**的能力边界：

| atom 类型 | 对应硬件指令 | 最小粒度 |
|-----------|------------|--------|
| `MMA_Atom` / `make_copy_atom(MmaF16BF16Op)` | `mma.sync.aligned.m16n8k16`（PTX） | 一个 warp（32 线程）协同执行一次 MMA，计算 16×8×16 的矩阵乘 |
| `Copy_Atom` / `make_copy_atom(CopyUniversalOp, num_bits=128)` | 128-bit 宽度的 load/store | 一个线程一次搬 128 bit（8 个 FP16）|
| `Copy_Atom` / `make_copy_atom(SM75_U32x1_LDSM_N)` | `ldmatrix`（PTX） | 一个 warp 协同从 SMEM 加载一块矩阵到寄存器 |

**"不可分割"的含义**：
- `MMA_Atom` 的 32 个线程**必须全部参与**，少一个线程整条指令就无法正确执行——这是 warp 级协作指令的本质约束
- `Copy_Atom` 定义了单次 load/store 指令的**最小数据宽度**，无法进一步拆小

---

#### atom 是"组合"的基础单元

atom 本身能力有限（m16n8k16 只覆盖 16×8 的输出），要覆盖整个 CTA Tile（128×128），就需要把 atom **重复铺排**，这就是 **Tiled** 的含义：

```
Tiled = atom × 重复次数
```

在代码中体现为：

```python
# atom_layout_mnk = (2, 2, 1)
# 含义：把 MMA_Atom 在 M 方向重复 2 次、N 方向重复 2 次、K 方向 1 次
# → 4 个 warp 并行，形成 TiledMMA
tC = cute.make_layout(self.atom_layout_mnk)   # (2, 2, 1)
tiled_mma = cute.make_tiled_mma(op, tC, permutation_mnk=permutation_mnk)
```

```python
# Copy_Atom：每个线程搬 8 个 FP16（128 bit）
# TiledCopy：128 个线程协同，覆盖整个 128×32 的 Tile
atom_copy  = cute.make_copy_atom(CopyUniversalOp(), dtype, num_bits_per_copy=128)
tiled_copy = cute.make_tiled_copy_tv(atom_copy, thread_layout, value_layout)
```

---

#### 总结：atom 的三层内涵

```
atom
 ├── 硬件语义：直接对应一条 PTX/硬件指令（mma.sync / ldmatrix / LDS.128 等）
 ├── 粒度边界：硬件执行的最小不可分单元，分割会破坏指令的正确性
 └── 组合基础：TiledMMA / TiledCopy = atom × 铺排方式，
               get_slice(tidx) 再把 Tiled 下沉到单线程视角
```

类比来说：atom 之于 CuTe，就像汇编指令之于高级语言——它是抽象的最底层，往下是 PTX/硬件，往上是 Tiled（集体操作蓝图）和 Thread（单线程视图）。

## 第一部分：`__init__` —— 超参数的含义

```python
class TensorOpGemmV1:
    def __init__(self):
        self.ab_dtype  = cutlass.Float16    # 输入数据类型
        self.c_dtype   = cutlass.Float16    # 输出数据类型
        self.acc_dtype = cutlass.Float32    # 累加器数据类型

        self.cta_tiler = (128, 128, 32)    # CTA Tile 大小
        self.bM, self.bN, self.bK = self.cta_tiler

        self.mma_inst_shape = (16, 8, 16)  # MMA 指令形状

        self.atom_layout_mnk = (2, 2, 1)   # Atom 复制布局
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32  # = 128
```

### 1.1 数据类型三元组

```
ab_dtype  = Float16   →  A 和 B 矩阵的元素类型 (16-bit)
acc_dtype = Float32   →  MMA 累加器的类型 (32-bit, 防溢出)
c_dtype   = Float16   →  输出矩阵 C 的类型 (16-bit)
```

**为什么用 FP32 累加？**

FP16 的范围只有 ±65504，两个 FP16 相乘后累加很容易溢出。
Tensor Core 硬件原生支持 FP16 输入 + FP32 累加。

### 1.2 `cta_tiler = (128, 128, 32)` 的含义

这定义了每个 CTA（Thread Block）处理的数据块大小：

```
bM = 128  →  输出 C 在 M 方向覆盖 128 行
bN = 128  →  输出 C 在 N 方向覆盖 128 列
bK = 32   →  每次沿 K 方向处理 32 个元素
```

**为什么是这些数字？**

- `bM=128, bN=128`：128×128 = 16384 个输出元素，是 Ampere SM 的"甜点"大小
  - 太小 → 没有足够的计算来隐藏内存延迟
  - 太大 → SMEM 装不下
- `bK=32`：
  - MMA 指令消耗 K=16，所以 bK 必须是 16 的倍数
  - bK=32 使得每次加载的 SMEM 大小合理：128×32×2bytes = 8KB

### 1.3 `mma_inst_shape = (16, 8, 16)` —— Tensor Core 的最小计算单元

这是 **Ampere 架构 Tensor Core 的硬件指令形状**，对应 PTX 指令：

```
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
```

含义：**一个 Warp（32 线程）** 协作执行一次矩阵乘累加：

```
C[16×8] += A[16×16] × B[8×16]^T
```

- 输出 C：16 行 ×  8 列 = 128 个 FP32 元素
- 输入 A：16 行 × 16 列 = 256 个 FP16 元素
- 输入 B： 8 行 × 16 列 = 128 个 FP16 元素

**这个形状是硬件决定的，不能修改。** 我们只能选择如何"铺放"多个这样的指令来覆盖更大的 Tile。

### 1.4 `atom_layout_mnk = (2, 2, 1)` —— 核心参数详解

atom是"硬件提供的能执行的矩阵乘法的最小的单位"。见[MMA抽象](../../../blog/reed_zhihu/4_mma_abstraction.md)

**这是最容易让人困惑的参数。** 让我从头解释：

**问题**：一次 MMA 指令只覆盖 16×8 的输出，但我们的 CTA Tile 是 128×128。怎么办？

**答案**：用多个 Warp，每个 Warp 执行不同的 MMA 指令，协作覆盖整个 Tile。

`atom_layout_mnk = (2, 2, 1)` 的含义：

```
2 (M方向) × 2 (N方向) × 1 (K方向) = 4 个 Warp

Warp 排列方式 (每个格子是一个 Warp):
         N 方向
        ┌───┬───┐
M 方向  │ W0│ W1│  ← Warp 0 和 Warp 1 在 N 方向排列
        ├───┼───┤
        │ W2│ W3│  ← Warp 2 和 Warp 3 在 N 方向排列
        └───┴───┘
```

**4 个 Warp × 32 线程/Warp = 128 线程**（这就是 `num_threads` 的来源）

**每次 "一轮" MMA，4 个 Warp 一起覆盖：**

```
M 方向: 2 个 Warp × 16 = 32
N 方向: 2 个 Warp × 8  = 16  (注意: 实际是 ×2 = 32, 见 permutation)
K 方向: 1 × 16 = 16

所以一轮 MMA 覆盖 32 × 32 的输出（消耗 K=16）
```

**要覆盖整个 128×128 的 Tile：**

```
M 方向: 128 / 32 = 4 轮
N 方向: 128 / 32 = 4 轮
K 方向: 32 / 16 = 2 轮 (这是 num_k_block)

总共: 4 × 4 × 2 = 32 次 MMA 指令（每个 Warp）
```

**为什么不用 `(4, 4, 1)` 或 `(1, 1, 1)`？**

- `(4, 4, 1)` = 16 个 Warp = 512 线程 → 太多线程，每个 SM 只能跑一个 CTA
- `(1, 1, 1)` = 1 个 Warp = 32 线程 → 太少线程，覆盖 128×128 需要太多轮
- `(2, 2, 1)` = 4 个 Warp = 128 线程 → **平衡点**，Ampere SM 通常可以同时跑 2-3 个这样的 CTA

---

## 第二部分：`__call__` —— 主机端配置（JIT 编译阶段）

`@cute.jit` 装饰器表示这个方法在 **CPU 上执行**（编译时），负责准备 GPU kernel 需要的所有配置。

### 2.1 共享内存布局

```python
sA_layout = cute.make_layout(
    (self.bM, self.bK), stride=(1, self.bM)
)
sB_layout = cute.make_layout(
    (self.bN, self.bK), stride=(1, self.bN)
)
```

#### API: `cute.make_layout(shape, stride)`

**功能**：创建一个描述数据在内存中如何排列的 Layout 对象。

**参数**：
- `shape`：多维形状，如 `(128, 32)` 表示 128 行 32 列
- `stride`：步长，描述每个维度上相邻元素在内存中的间距

**sA_layout 示例**：

```
shape  = (128, 32)   →  128 行, 32 列
stride = (1, 128)    →  同一列中相邻行间距=1 (列连续), 同一行中相邻列间距=128

内存布局 (column-major / M-major):
  地址 0~127:    A[0,0], A[1,0], ..., A[127,0]    ← 第 0 列
  地址 128~255:  A[0,1], A[1,1], ..., A[127,1]    ← 第 1 列
  ...
  地址 3968~4095: A[0,31], A[1,31], ..., A[127,31] ← 第 31 列

总元素数: 128 × 32 = 4096 个 FP16 = 8192 bytes
```

**为什么选 column-major？**

因为 A 矩阵在 GMEM 中就是 M-major（column-major），SMEM 保持相同布局可以让 GMEM→SMEM 的拷贝更高效。

#### API: `cute.size_in_bytes(dtype, layout)`

**功能**：计算一个 Layout 占用的字节数。

```python
smem_size = (
    cute.size_in_bytes(self.ab_dtype, sA_layout)   # 128*32*2 = 8192 bytes
    + cute.size_in_bytes(self.ab_dtype, sB_layout)  # 128*32*2 = 8192 bytes
)
# 总计 16384 bytes = 16 KB
```

### 2.2 Copy Atom

```python
copy_bits = 128
copy_elems = copy_bits // self.ab_dtype.width   # 128 / 16 = 8

atom_copy = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(),
    self.ab_dtype,
    num_bits_per_copy=copy_bits,
)
```

#### API: `cute.make_copy_atom(op, dtype, num_bits_per_copy)`

**功能**：创建一个 **Copy Atom** —— 描述单个线程一次拷贝操作的最小单元。

**参数**：
- `op`：拷贝操作的类型
  - `CopyUniversalOp()`：同步拷贝（通过寄存器中转）
  - 原版用 `CopyG2SOp()`：异步拷贝（`cp.async`，不经过寄存器）
- `dtype`：数据类型，`Float16` 表示 16-bit
- `num_bits_per_copy`：每次拷贝的位宽，128-bit 是 GPU 内存事务的最大宽度

**为什么是 128-bit？**

GPU 内存控制器一次读写的最小事务是 32 bytes，128-bit = 16 bytes 可以被合并成一个事务。每次拷贝 128-bit = 8 个 FP16 元素。

### 2.3 Tiled Copy —— 让 128 个线程协作拷贝

一个 Copy Atom 描述了**一个线程**的一次拷贝。但我们有 128 个线程，需要让它们协作拷贝整个 128×32 的 Tile。这就是 Tiled Copy 的作用。

```python
# A 的 Tiled Copy (M-major / column-major)
shape_dim_0 = self.bM // copy_elems  # 128 // 8 = 16
thread_layout_A = cute.make_layout(
    (shape_dim_0, self.num_threads // shape_dim_0),  # (16, 8)
    stride=(1, shape_dim_0),                          # (1, 16)
)
value_layout_A = cute.make_layout((copy_elems, 1))    # (8, 1)

tiled_copy_A = cute.make_tiled_copy_tv(
    atom_copy, thread_layout_A, value_layout_A
)
```

#### API: `cute.make_tiled_copy_tv(atom, thread_layout, value_layout)`

**功能**：将单个线程的拷贝行为扩展到整个线程块。

**参数**：
- `atom`：上面创建的 Copy Atom
- `thread_layout`：描述 128 个线程如何在 2D 空间中排列
- `value_layout`：描述每个线程拷贝的元素如何在 2D 空间中排列

**thread_layout_A 详解**：

```
shape  = (16, 8)    → 16 个线程在 M 方向, 8 个线程在 K 方向
stride = (1, 16)    → M 方向相邻线程间距 1, K 方向间距 16

线程排列 (128 个线程, 编号 0~127):
         K 方向 (8 个线程)
         ┌──┬──┬──┬──┬──┬──┬──┬──┐
M 方向   │T0│T16│T32│T48│T64│T80│T96│T112│
(16)     │T1│T17│T33│T49│T65│T81│T97│T113│
         │..│.. │.. │.. │.. │.. │.. │..  │
         │T15│T31│T47│T63│T79│T95│T111│T127│
         └──┴──┴──┴──┴──┴──┴──┴──┘
```

**value_layout_A 详解**：

```
shape = (8, 1)  →  每个线程每次拷贝 8 个元素 (沿 M 方向连续)
```

**组合效果**：

```
每个线程拷贝 (8, 1) 的数据块
16×8 个线程覆盖 (16×8, 8×1) = (128, 8) 的区域

sA 是 (128, 32), 所以需要 32/8 = 4 次迭代覆盖整个 K 维度

一次迭代:
  T0 拷贝 A[0:8, 0]    (M 方向 8 个连续元素)
  T1 拷贝 A[8:16, 0]
  ...
  T15 拷贝 A[120:128, 0]
  T16 拷贝 A[0:8, 1]
  ...
  T127 拷贝 A[120:128, 7]
  → 覆盖了 A[0:128, 0:8]

4 次迭代 → 覆盖 A[0:128, 0:32] 全部!
```

**为什么 M 方向线程密集（stride=1）？**

因为 A 在 GMEM 中是 M-major (column-major)，M 方向连续。让线程沿 M 方向密排，相邻线程访问连续地址，实现 **GMEM 合并访问（Coalesced Access）**。

### 2.4 Tiled MMA —— Tensor Core 的核心配置

```python
op = cute.nvgpu.warp.MmaF16BF16Op(
    self.ab_dtype, self.acc_dtype, self.mma_inst_shape
)

atom_M, atom_N, atom_K = self.atom_layout_mnk
permutation_mnk = (
    atom_M * self.mma_inst_shape[0],      # 2 * 16 = 32
    atom_N * self.mma_inst_shape[1] * 2,  # 2 * 8 * 2 = 32
    atom_K * self.mma_inst_shape[2],      # 1 * 16 = 16
)
tC = cute.make_layout(self.atom_layout_mnk)  # Layout (2, 2, 1)
tiled_mma = cute.make_tiled_mma(
    op, tC, permutation_mnk=permutation_mnk
)
```

#### API: `cute.nvgpu.warp.MmaF16BF16Op(input_dtype, acc_dtype, shape)`

**功能**：创建一个 **MMA Atom** —— 描述一个 Warp 执行一次 Tensor Core 指令。

**参数**：
- `input_dtype = Float16`：输入矩阵的数据类型
- `acc_dtype = Float32`：累加器的数据类型
- `shape = (16, 8, 16)`：MMA 指令的 M×N×K 形状

**返回**：一个描述了硬件 MMA 指令的 op 对象，包含了 32 个线程如何分担数据的映射关系。

#### API: `cute.make_tiled_mma(op, atom_layout, permutation_mnk)`

**功能**：将单个 MMA Atom 扩展成覆盖更大区域的 Tiled MMA。

**参数**：
- `op`：MMA Atom
- `atom_layout`：Atom 的复制布局
- `permutation_mnk`：Tiled MMA 一轮覆盖的 MNK 大小

**参数推导过程**：

```python
# tC = cute.make_layout((2, 2, 1))
# 这告诉 CuTe: 将 MMA atom 在 M 方向复制 2 次, N 方向复制 2 次

# permutation_mnk 描述 tiled_mma 一轮覆盖的区域:
#   M: atom_M(2) × mma_M(16) = 32
#   N: atom_N(2) × mma_N(8) × 2 = 32
#   K: atom_K(1) × mma_K(16) = 16
```

**N 维度的 ×2 是什么？**

这是一个实现细节。单个 MMA 指令输出 8 列，但 `ldmatrix` 指令（SMEM→Register 的高效搬运）一次能加载 16 列的数据。为了匹配这个硬件特性，permutation 的 N 维度乘以 2，让每个 Warp 在 N 方向覆盖 16 列而不是 8 列。**V1 中虽然不用 ldmatrix（用 autovec_copy 代替），但保留了这个设置以保持与原版一致的 partition 行为。**

**Tiled MMA 如何覆盖 128×128 的 Tile：**

```
一轮 MMA 覆盖:  32(M) × 32(N)  消耗 K=16
bM=128 / 32 = 4 次 (M 方向)
bN=128 / 32 = 4 次 (N 方向)
bK=32  / 16 = 2 次 (K 方向)

在 partition_A/B/C 的结果中体现为:
  tCsA: (MMA_val, MMA_M=4, MMA_K=2)
  tCsB: (MMA_val, MMA_N=4, MMA_K=2)
  tCrC: (MMA_val, MMA_M=4, MMA_N=4)
```

### 2.5 Grid 配置与 Kernel 启动

```python
grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1
```

#### API: `cute.ceil_div(shape, tile_shape)`

**功能**：向上取整除法，计算需要多少个 Tile 来覆盖整个矩阵。

**示例**（M=256, N=256）：

```python
grid_dim = ceil_div((256, 256), (128, 128)), 1
         = (2, 2, 1)   # 2×2=4 个 CTA
```

```python
self.kernel(
    mA, mB, mC,
    sA_layout, sB_layout,
    tiled_copy_A, tiled_copy_B,
    tiled_mma,
).launch(
    grid=grid_dim,            # (2, 2, 1)
    block=[self.num_threads, 1, 1],  # [128, 1, 1]
    smem=smem_size,           # 16384 bytes
)
```

#### `.launch(grid, block, smem)`

**功能**：启动 CUDA kernel。

**参数**：
- `grid`：Grid 维度，决定有多少个 CTA
- `block`：Block 维度，决定每个 CTA 有多少线程
- `smem`：每个 CTA 需要的动态共享内存大小（字节）

---

## 第三部分：`kernel` 方法 —— GPU 上的计算逻辑

### 3.0 方法签名

```python
@cute.kernel
def kernel(
    self,
    mA: cute.Tensor,            # 全局矩阵 A (M, K)
    mB: cute.Tensor,            # 全局矩阵 B (N, K)
    mC: cute.Tensor,            # 全局矩阵 C (M, N)
    sA_layout: cute.Layout,     # SMEM A 的布局
    sB_layout: cute.Layout,     # SMEM B 的布局
    tiled_copy_A: cute.TiledCopy,  # A 的拷贝配置
    tiled_copy_B: cute.TiledCopy,  # B 的拷贝配置
    tiled_mma: cute.TiledMma,     # MMA 配置
):
```

`@cute.kernel` 装饰器表示这个方法在 **GPU 上执行**，每个 CTA 独立运行一份。

### 3.1 获取线程/块索引

```python
tidx, _, _ = cute.arch.thread_idx()    # 线程 ID (0~127)
bidx, bidy, _ = cute.arch.block_idx()  # 块 ID
```

#### API: `cute.arch.thread_idx()` / `cute.arch.block_idx()`

**功能**：获取当前线程的 thread index 和 block index，等价于 CUDA 的 `threadIdx.x` 和 `blockIdx.x`。

### 3.2 CTA 级切分 —— `local_tile`

```python
tiler_coord = (bidx, bidy, None)

gA = cute.local_tile(
    mA, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1)
)
gB = cute.local_tile(
    mB, tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1)
)
gC = cute.local_tile(
    mC, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None)
)
```

#### API: `cute.local_tile(tensor, tiler, coord, proj)`

**功能**：从一个大张量中提取当前 CTA 负责的子张量。

**参数**：
- `tensor`：全局矩阵（如 mA, shape=(M,K)）
- `tiler`：Tile 大小，`(128, 128, 32)` 对应 M, N, K 三个维度
- `coord`：当前 CTA 的坐标，指定选哪个 Tile
  - `bidx` → M 方向第几个 Tile
  - `bidy` → N 方向第几个 Tile
  - `None` → 该维度不选择，保留为额外维度
- `proj`：投影，选择 tiler 的哪些维度应用到 tensor 上
  - `1` → 使用该 tiler 维度
  - `None` → 跳过该 tiler 维度

**gA 的推导**（以 M=256, N=256, K=256, bidx=0, bidy=0 为例）：

```python
mA.shape = (256, 256)  # (M, K)
tiler = (128, 128, 32)
proj = (1, None, 1)     # 使用 tiler 的第 0 维(M=128) 和第 2 维(K=32)
                         # 跳过第 1 维(N=128, 对 A 无意义)
coord = (0, 0, None)    # M 方向第 0 个, K 方向保留所有

# 结果:
gA.shape = (128, 32, 8)
# 维度 0: M 方向 128 个元素 (bidx=0 → A[0:128, :])
# 维度 1: K 方向 32 个元素 (一个 K-tile)
# 维度 2: K 方向 8 个 tile (256/32=8)
#         coord=None 产生了这个额外维度
```

推导的关键在于 `coord` 中的 `None` 的含义。

##### `local_tile` 的两种 coord 行为

`local_tile` 的 `coord` 参数对于每个维度有两种不同的行为：

```
coord = 某个整数 n  →  "选取第 n 个 tile"，该维度消失，不出现在结果形状中
coord = None        →  "保留所有 tile"，该维度被拆成 (tile_size, num_tiles) 两个维度
```

##### gA 的推导过程

```
mA.shape = (256, 256)          # (M=256, K=256)
tiler = (128, 128, 32)         # (bM, bN, bK)
proj = (1, None, 1)            # A 只用 bM=128 和 bK=32
coord = (bidx=0, bidy=0, None) # 经 proj 过滤后 A 实际看到的是 (0, None)
```

投影后，对 A 实际生效的是：

```
有效 tiler = (128, 32)     ← proj 去掉了 bN
有效 coord = (0, None)     ← proj 去掉了 bidy
```

逐维度分析：

```
M 维度: mA.shape[0]=256, tiler=128, coord=0
  → 选取第 0 个 tile → A[0:128, :]
  → 结果贡献: 128（单个tile的大小）

K 维度: mA.shape[1]=256, tiler=32, coord=None
  → 不选择任何一个，保留所有 tile
  → 256 / 32 = 8 个 tile
  → 结果贡献: 32, 8（tile大小 和 tile数量）
```

因此：

```
gA.shape = (128, 32, 8)
              ↑    ↑   ↑
              M   K内  K方向
            tile  部分 共8个
                  大小 tile
```

##### 为什么要这样设计？

`None` 产生的第三维 `8` 就是后续 mainloop 要迭代的 **K 方向 tile 索引**：

```python
# 在 kernel 的 mainloop 中：
k_tile_count = cute.size(gA, mode=[2])  # = 8

for k_tile in range(k_tile_count):      # k_tile = 0, 1, ..., 7
    # 取第 k_tile 个 K-tile 的数据
    tAgA[None, None, None, k_tile]      # shape: (CPY, CPY_M, CPY_K)
```

如果 `coord=None` 换成 `coord=某个整数`，就只会得到那一个 K-tile，形状就是 `(128, 32)`，没有第三维了。用 `None` 是 CuTe 一次性拿到"所有 K-tile 的连续视图"的惯用法，让 K 方向的循环变得自然。

**gB 的推导**：

```python
mB.shape = (256, 256)  # (N, K)
proj = (None, 1, 1)     # 使用 tiler 的第 1 维(N=128) 和第 2 维(K=32)

gB.shape = (128, 32, 8)
# 维度 0: N 方向 128 个元素
# 维度 1: K 方向 32 个元素
# 维度 2: K 方向 8 个 tile
```

**gC 的推导**：

```python
mC.shape = (256, 256)  # (M, N)
proj = (1, 1, None)     # 使用 tiler 的第 0 维(M=128) 和第 1 维(N=128)

gC.shape = (128, 128)
# 维度 0: M 方向 128 个元素
# 维度 1: N 方向 128 个元素
# 无额外维度 (coord 对应 None 的维度被 proj 跳过了)
```

### 3.3 共享内存分配

```python
smem = cutlass.utils.SmemAllocator()
sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)
```

#### API: `cutlass.utils.SmemAllocator()`

**功能**：创建一个共享内存分配器。在 CUDA kernel 中，共享内存是一块预分配的地址空间，这个分配器帮你管理偏移量。

#### API: `smem.allocate_tensor(dtype, layout, alignment)`

**功能**：在共享内存中分配一个张量。

**参数**：
- `dtype`：元素类型，`Float16`
- `layout`：布局，定义形状和步长
- `alignment`：对齐要求，16 = 16 字节对齐。这个 16 的含义是 16 字节（128 bit）对齐，它与代码中 Copy 操作的数据宽度直接绑定。

**返回**：一个指向共享内存的 CuTe Tensor 对象。

### 3.4 线程级分区 —— GMEM→SMEM 拷贝视图

```python
thr_copy_A = tiled_copy_A.get_slice(tidx)
thr_copy_B = tiled_copy_B.get_slice(tidx)
tAgA = thr_copy_A.partition_S(gA)    # GMEM source
tAsA = thr_copy_A.partition_D(sA)    # SMEM destination
tBgB = thr_copy_B.partition_S(gB)
tBsB = thr_copy_B.partition_D(sB)
```

#### API: `tiled_copy.get_slice(thread_idx)`

**功能**：从 Tiled Copy 中提取当前线程的"拷贝视图"。

返回一个 `ThrCopy` 对象，它知道当前线程应该拷贝哪些元素。

#### API: `thr_copy.partition_S(tensor)` / `thr_copy.partition_D(tensor)`

**功能**：将源张量（S=Source）或目标张量（D=Destination）按照当前线程的拷贝职责进行分区。

**tAgA = thr_copy_A.partition_S(gA) 详解**：

```
gA.shape = (128, 32, 8)  # (bM, bK, k_tiles)

分区后:
tAgA.shape = (CPY, CPY_M, CPY_K, k_tiles)
           = ((8,1), 1, 4, 8)

- CPY = (8,1): 一次 copy atom 搬的元素 (8 个 FP16, 128-bit)
  - 8: 每个线程的 value 数量 (value_layout_A = (8,1))
  - 1: 因为只有一个原子拷贝
- CPY_M = 1:  M 方向, 这个线程只负责 1 段 (16个线程覆盖128行, 每段8行, CPY包含了)
- CPY_K = 4:  K 方向, 需要 4 次迭代覆盖 32 列 (8线程×1列=8列, 32/8=4)
- k_tiles = 8: K-tile 的数量
```

**tAsA = thr_copy_A.partition_D(sA) 详解**：

```
sA.shape = (128, 32)  # 单个 SMEM buffer, 无 k_tiles 维度

tAsA.shape = (CPY, CPY_M, CPY_K)
           = ((8,1), 1, 4)

和 tAgA 一样, 但没有 k_tiles 维度 (SMEM 只有一个 buffer)
```

### 3.5 MMA 线程分区和累加器分配（核心！）

```python
thr_mma = tiled_mma.get_slice(tidx)

tCsA = thr_mma.partition_A(sA)      # SMEM A → MMA 视图
tCsB = thr_mma.partition_B(sB)      # SMEM B → MMA 视图
tCgC = thr_mma.partition_C(gC)      # GMEM C → MMA 视图

tCrA = tiled_mma.make_fragment_A(tCsA)   # A 的寄存器片段
tCrB = tiled_mma.make_fragment_B(tCsB)   # B 的寄存器片段
tCrC = tiled_mma.make_fragment_C(tCgC)   # 累加器 (FP32)
tCrC.fill(0.0)
```

#### API: `tiled_mma.get_slice(thread_idx)`

**功能**：获取当前线程在 Tiled MMA 中的角色。

每个线程在 MMA 指令中有固定的职责（负责输入/输出的特定元素），`get_slice` 返回描述这个职责的对象。

#### API: `thr_mma.partition_A(tensor)` / `partition_B` / `partition_C`

**功能**：按照 MMA 的数据映射关系，将张量分区为当前线程负责的部分。

**tCsA = thr_mma.partition_A(sA) 详解**：

```
sA.shape = (128, 32)  # SMEM 中的 A tile

分区后:
tCsA.shape = (MMA_val, MMA_M, MMA_K)

- MMA_val: 当前线程在一次 MMA 中需要提供的 A 元素数
- MMA_M:   覆盖 bM=128 需要的 M 方向重复次数
            = bM / permutation_M = 128 / 32 = 4
- MMA_K:   覆盖 bK=32 需要的 K 方向重复次数
            = bK / permutation_K = 32 / 16 = 2
```

**tCgC = thr_mma.partition_C(gC) 详解**：

```
gC.shape = (128, 128)  # 当前 CTA 的输出块

分区后:
tCgC.shape = (MMA_val, MMA_M, MMA_N)

- MMA_val: 当前线程在一次 MMA 中负责的 C 元素数
- MMA_M: 128 / 32 = 4
- MMA_N: 128 / 32 = 4
```

#### API: `tiled_mma.make_fragment_A(tensor)` / `make_fragment_B` / `make_fragment_C`

**功能**：在寄存器中分配与 partition 结果匹配的存储空间。

**为什么需要 fragment？**

Tensor Core MMA 指令从**寄存器**读取输入，将结果写入**寄存器**。`fragment` 就是这些寄存器的 CuTe 抽象。

```python
tCrA = tiled_mma.make_fragment_A(tCsA)
# tCrA 和 tCsA 有相同的形状 (MMA_val, MMA_M, MMA_K)
# 但 tCrA 存储在寄存器中, tCsA 指向共享内存

tCrC = tiled_mma.make_fragment_C(tCgC)
# tCrC 是 FP32 类型 (acc_dtype), 用于累加
```

### 3.6 Mainloop —— 加载与计算循环

```python
k_tile_count = cute.size(gA, mode=[2])    # K 维度的 tile 数
num_k_block = cute.size(tCrA, mode=[2])   # 每个 K-tile 内的 MMA 块数
```

#### API: `cute.size(tensor, mode=[dim])`

**功能**：获取张量在指定维度上的大小。

```python
cute.size(gA, mode=[2])   # gA.shape[2] = 8  (K=256, bK=32, 256/32=8)
cute.size(tCrA, mode=[2]) # tCrA.shape[2] = 2 (bK=32, permutation_K=16, 32/16=2)
```

#### 主循环结构

```python
for k_tile in range(k_tile_count):        # 遍历所有 K-tile (8次)
    # ---- 阶段 1: GMEM → SMEM ----
    cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile], tAsA)
    cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile], tBsB)
    cute.arch.sync_threads()

    # ---- 阶段 2: SMEM → Register → MMA ----
    for k_block in range(num_k_block):    # 2次 (bK=32, 每次MMA消耗K=16)
        cute.autovec_copy(tCsA[None, None, k_block], tCrA[None, None, k_block])
        cute.autovec_copy(tCsB[None, None, k_block], tCrB[None, None, k_block])
        cute.gemm(tiled_mma, tCrC, tCrA[None,None,k_block], tCrB[None,None,k_block], tCrC)

    cute.arch.sync_threads()
```

**执行时间线**：

```
k_tile=0:
  |-- GMEM→SMEM (128个线程协作拷贝) --|
  |-- sync --|
  |-- k_block=0: S2R + MMA (K=0:16) --|
  |-- k_block=1: S2R + MMA (K=16:32) --|
  |-- sync --|

k_tile=1:
  |-- GMEM→SMEM --|
  |-- sync --|
  |-- k_block=0: MMA --|
  |-- k_block=1: MMA --|
  |-- sync --|

... (重复 8 次)
```

#### API: `cute.copy(tiled_copy, src, dst)`

**功能**：使用 Tiled Copy 执行拷贝操作。128 个线程各自拷贝自己负责的部分。

**参数**：
- `tiled_copy`：拷贝配置
- `src`：源张量（如 tAgA 的一个 k_tile 切片）
- `dst`：目标张量（如 tAsA）

**`tAgA[None, None, None, k_tile]` 的含义**：

`None` 表示"保留该维度"，`k_tile` 是一个整数，表示"选择该维度的第 k_tile 个元素"。

```
tAgA.shape = (CPY, CPY_M, CPY_K, k_tiles)

tAgA[None, None, None, k_tile]
  = tAgA[:, :, :, k_tile]
  → shape = (CPY, CPY_M, CPY_K)
```

#### API: `cute.arch.sync_threads()`

**功能**：等价于 CUDA 的 `__syncthreads()`，确保 CTA 内所有线程到达同一个同步点。

**第一次 sync**：确保所有线程完成 GMEM→SMEM 写入后，才开始从 SMEM 读取。
**第二次 sync**：确保所有线程完成 MMA 计算后，才写入下一批数据到 SMEM。

#### API: `cute.autovec_copy(src, dst)`

**功能**：简单的逐元素拷贝，编译器会自动向量化。

这是 V1 的简化选择。原版使用 `ldmatrix` 指令（通过 `LdMatrix8x8x16bOp`），一次从 SMEM 加载 4 个 8×8 矩阵到寄存器，效率更高。

#### API: `cute.gemm(tiled_mma, D, A, B, C)`

**功能**：执行 Tiled MMA 计算 **D = A × B + C**。

**参数**：
- `tiled_mma`：MMA 配置
- `D`：输出（寄存器 fragment）
- `A`：输入 A（寄存器 fragment）
- `B`：输入 B（寄存器 fragment）
- `C`：累加器（寄存器 fragment）

**调用形式 `cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)`**：

```
tCrC += tCrA[:,:,k_block] × tCrB[:,:,k_block]

其中:
- tCrA[:,:,k_block] 是 A 在第 k_block 个 K 段的寄存器数据
- tCrB[:,:,k_block] 是 B 在第 k_block 个 K 段的寄存器数据
- tCrC 既是输入（累加器）也是输出
```

在底层，这会编译成 PTX 的 `mma.sync` 指令。

### 3.7 Epilogue —— 写回全局内存

```python
# FP32 → FP16 类型转换
tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
tCrD[None] = tCrC.load().to(self.c_dtype)

# 逐元素写回 GMEM
atom_copy_out = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(), self.c_dtype
)
cute.copy(atom_copy_out, tCrD, tCgC)
```

#### API: `cute.make_fragment_like(tensor, dtype)`

**功能**：创建一个与 `tensor` 形状相同但数据类型为 `dtype` 的寄存器 fragment。

```python
tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
# tCrD 和 tCrC 形状相同, 但 tCrD 是 FP16, tCrC 是 FP32
```

#### `tCrD[None] = tCrC.load().to(self.c_dtype)`

- `tCrC.load()`：从寄存器 fragment 中读取所有值
- `.to(self.c_dtype)`：FP32 → FP16 类型转换
- `tCrD[None] = ...`：写入到 tCrD 的所有元素中

#### `cute.copy(atom_copy_out, tCrD, tCgC)`

使用 Copy Atom 将寄存器数据写回 GMEM。
注意这里用的是 **atom** 而不是 tiled copy，因为 tCrD 和 tCgC 已经是线程级的分区了。

---

## 第四部分：`run` 函数 —— 张量创建与验证

### 4.1 张量创建

```python
# A: (M, K) column-major → stride = (1, M)
a_torch = (
    torch.empty(K, M, dtype=torch.int32)
    .random_(-2, 2)
    .to(dtype=torch.float16)
    .permute(1, 0)      # → (M, K), stride=(1, M)
    .cuda()
)
```

**为什么先创建 (K, M) 再 permute？**

PyTorch 默认 row-major。`torch.empty(K, M)` 创建的是 K 行 M 列，内存中 M 方向连续。
`permute(1, 0)` 转置逻辑形状为 (M, K)，但物理内存不变 → stride 变成 (1, M)，即 column-major。

### 4.2 CuTe 张量创建

```python
mA = from_dlpack(a_torch, assumed_align=16)
```

#### API: `from_dlpack(torch_tensor, assumed_align)`

**功能**：将 PyTorch 张量转换为 CuTe 张量，零拷贝（共享内存）。

**参数**：
- `torch_tensor`：PyTorch CUDA 张量
- `assumed_align`：声明对齐保证，16 = 16 字节对齐

### 4.3 编译与执行

```python
gemm_v1 = TensorOpGemmV1()
compiled_gemm = cute.compile(gemm_v1, mA, mB, mC)
compiled_gemm(mA, mB, mC)
```

#### API: `cute.compile(callable, *args)`

**功能**：JIT 编译，将 Python 代码编译成 CUDA kernel。

编译过程：
1. 调用 `gemm_v1.__call__(mA, mB, mC)` —— 但不真正执行，而是**追踪**所有操作
2. 根据追踪结果生成 CUDA C++ 代码
3. 调用 `nvcc` 编译成 GPU 二进制

**返回**：一个可调用对象，调用它就会启动 GPU kernel。

### 4.4 结果验证

```python
ref = torch.einsum(
    "mk,nk->mn",
    a_torch.to(dtype=torch.float32),
    b_torch.to(dtype=torch.float32),
).to(dtype=torch.float16)
```

`einsum("mk,nk->mn")` 等价于 \( C[m,n] = \sum_k A[m,k] \times B[n,k] \)，正是我们的 GEMM 定义。

---

## 第五部分：完整数据流图解

以 M=256, N=256, K=256, CTA(0,0) 为例：

```
┌─────────────────────────────────────────────────────────────┐
│                    GMEM (全局内存)                            │
│   mA: (256, 256)  mB: (256, 256)  mC: (256, 256)           │
│                                                              │
│   CTA(0,0) 负责: A[0:128, :], B[0:128, :], C[0:128, 0:128] │
└────────────────────────┬────────────────────────────────────┘
                         │ local_tile
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                gA: (128, 32, 8)   gB: (128, 32, 8)         │
│                                                              │
│ k_tile=0:   gA[:,:,0] = A[0:128, 0:32]                     │
│ k_tile=1:   gA[:,:,1] = A[0:128, 32:64]                    │
│ ...                                                          │
│ k_tile=7:   gA[:,:,7] = A[0:128, 224:256]                  │
└────────────────────────┬────────────────────────────────────┘
                         │ partition_S / partition_D
                         │ (128 线程各负责一小块)
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  tAgA → tAsA:  cute.copy (GMEM → SMEM, 同步)               │
│                                                              │
│  sA: (128, 32) 在共享内存中                                   │
│  sB: (128, 32) 在共享内存中                                   │
│                                                              │
│  sync_threads()   ← 确保所有线程写完 SMEM                     │
└────────────────────────┬────────────────────────────────────┘
                         │ partition_A / partition_B
                         │ (按 MMA 指令的数据映射分区)
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  tCsA → tCrA:  autovec_copy (SMEM → Register)              │
│  tCsB → tCrB:  autovec_copy (SMEM → Register)              │
│                                                              │
│  cute.gemm:  tCrC += tCrA × tCrB  (Tensor Core MMA!)       │
│                                                              │
│  这一步执行 k_block 次 (=2), 每次消耗 K=16                   │
│                                                              │
│  sync_threads()   ← 确保所有 MMA 完成                        │
└────────────────────────┬────────────────────────────────────┘
                         │ (循环 k_tile_count=8 次)
                         ▼
┌─────────────────────────────────────────────────────────────┐
│  Epilogue:                                                   │
│    tCrC (FP32) → tCrD (FP16):  类型转换                      │
│    tCrD → tCgC:  cute.copy (Register → GMEM)                │
└─────────────────────────────────────────────────────────────┘
```

---

## 第六部分：API 速查表

| API | 位置 | 功能 | 关键参数 |
|-----|------|------|---------|
| `cute.make_layout(shape, stride)` | 主机 | 创建数据布局描述 | shape 和 stride 定义维度和步长 |
| `cute.size_in_bytes(dtype, layout)` | 主机 | 计算布局字节数 | dtype 确定每元素大小 |
| `cute.make_copy_atom(op, dtype, bits)` | 主机 | 创建拷贝原子 | op 选择同步/异步, bits 选择宽度 |
| `cute.make_tiled_copy_tv(atom, T, V)` | 主机 | 创建线程块级拷贝 | T=线程布局, V=值布局 |
| `cute.nvgpu.warp.MmaF16BF16Op(...)` | 主机 | 创建 MMA 原子 | 输入类型, 累加类型, 指令形状 |
| `cute.make_tiled_mma(op, layout, perm)` | 主机 | 创建线程块级 MMA | layout=atom复制, perm=覆盖范围 |
| `cute.ceil_div(shape, tile)` | 主机 | 向上取整除法 | 计算 Grid 维度 |
| `cute.compile(fn, *args)` | 主机 | JIT 编译为 GPU kernel | fn=Python 可调用对象 |
| `cute.arch.thread_idx()` | 设备 | 获取线程 ID | 等价于 threadIdx |
| `cute.arch.block_idx()` | 设备 | 获取块 ID | 等价于 blockIdx |
| `cute.local_tile(tensor, tiler, coord, proj)` | 设备 | CTA 级切分 | proj 选择哪些维度 |
| `SmemAllocator().allocate_tensor(...)` | 设备 | 分配 SMEM 张量 | dtype, layout, alignment |
| `tiled_copy.get_slice(tidx)` | 设备 | 获取线程的拷贝视图 | 线程 ID |
| `thr_copy.partition_S/D(tensor)` | 设备 | 划分拷贝的源/目标 | 自动计算该线程负责的数据 |
| `tiled_mma.get_slice(tidx)` | 设备 | 获取线程的 MMA 视图 | 线程 ID |
| `thr_mma.partition_A/B/C(tensor)` | 设备 | 划分 MMA 的输入/输出 | 按 MMA 线程-数据映射 |
| `tiled_mma.make_fragment_A/B/C(tensor)` | 设备 | 分配寄存器 fragment | 与 partition 结果形状匹配 |
| `cute.copy(tiled_copy, src, dst)` | 设备 | 执行 Tiled Copy | 所有线程各拷各的 |
| `cute.autovec_copy(src, dst)` | 设备 | 简单逐元素拷贝 | 编译器自动向量化 |
| `cute.gemm(tiled_mma, D, A, B, C)` | 设备 | 执行 MMA: D=A×B+C | Tensor Core 指令 |
| `cute.arch.sync_threads()` | 设备 | 线程块同步 | 等价于 __syncthreads() |
| `cute.make_fragment_like(tensor, dtype)` | 设备 | 创建同形状不同类型 fragment | 用于类型转换 |
| `from_dlpack(torch_tensor, align)` | 主机 | PyTorch→CuTe 转换 | 零拷贝 |

本节涉及的数据类型：cutlass.Float16, cutlass.Float32

---

## 第七部分：常见疑问

### Q1: 为什么 partition 有两套？partition_S/D 和 partition_A/B/C？

**partition_S/D** 是 **Copy** 的概念：
- `partition_S` = partition **S**ource（拷贝的源）
- `partition_D` = partition **D**estination（拷贝的目标）
- 按照拷贝操作的线程-数据映射来划分

**partition_A/B/C** 是 **MMA** 的概念：
- `partition_A` = 按 MMA 对 A 矩阵的要求划分
- `partition_B` = 按 MMA 对 B 矩阵的要求划分
- `partition_C` = 按 MMA 对 C 矩阵（输出/累加器）的要求划分
- 按照 Tensor Core 指令的线程-数据映射来划分

两套 partition 的线程-数据映射方式不同，因为 Copy 和 MMA 是不同的操作。

### Q2: `None` 在索引中是什么意思？

`None` 在 CuTe 索引中表示"保留整个维度"（类似 NumPy 的 `:`）。

```python
tAgA[None, None, None, k_tile]
# 等价于 tAgA[:, :, :, k_tile]
# 保留前三个维度, 选择第四个维度的 k_tile
```

### Q3: V1 和原版（tensorop_gemm.py）的核心区别是什么？

| 特性 | V1 (简化版) | 原版 |
|------|------------|------|
| SMEM 布局 | 简单 column-major | Swizzle 布局 (消除 bank conflict) |
| GMEM→SMEM | 同步 CopyUniversalOp | 异步 cp.async (CopyG2SOp) |
| SMEM→REG | autovec_copy | ldmatrix (LdMatrix8x8x16bOp) |
| SMEM 流水线 | 单 stage (加载→等→算) | 3-stage (重叠加载和计算) |
| 寄存器流水线 | 无预取 | k_block 预取 |
| 边界处理 | 要求对齐 | 谓词系统 (predication) |
| Epilogue | 直接写 GMEM | 经 SMEM 中转 + 合并写入 |
| Rasterization | 无 | 有 (提高 L2 命中率) |

### Q4: 这份代码的执行顺序是什么？

```
1. run() 在 CPU 执行
2. run() 调用 cute.compile(gemm_v1, mA, mB, mC)
   2a. 这会调用 gemm_v1.__call__(mA, mB, mC)  ← @cute.jit, CPU 执行
   2b. __call__ 中配置 SMEM 布局、Copy、MMA
   2c. __call__ 调用 self.kernel(...).launch(...)
   2d. CuTe 追踪所有操作, 生成 CUDA 代码, 编译
3. compiled_gemm(mA, mB, mC) → 启动 GPU kernel
   3a. GPU 上每个 CTA 独立执行 kernel() 方法  ← @cute.kernel, GPU 执行
   3b. kernel() 中执行 local_tile → copy → MMA → epilogue
4. torch.cuda.synchronize() → 等待 GPU 完成
5. 验证结果
```
