
# step by step
这是一个非常好的学习思路！将 `tensorop_gemm.py` 拆解成渐进式的步骤，就像那篇 blog 从 naive kernel 逐步优化到接近 cuBLAS 一样，是学习 CuTe DSL 最有效的方式。下面是我的拆解方案。

---

## 整体思路

`tensorop_gemm.py` 同时使用了**至少 10 种**优化技术，这正是它难以理解的原因。我建议将其拆解为 **8 个版本**，每个版本只引入 1-2 个新概念。

---

## Phase 0：先学会走路 —— SIMT GEMM

**目标**：用 CuTe DSL 写一个最简单的 FP32 GEMM（不用 Tensor Core）

这一步的目的不是追求性能，而是**熟悉 CuTe DSL 的基本概念**：

- `cute.jit` / `cute.kernel` 装饰器
- `cute.Tensor`、`from_dlpack` 创建张量
- `cute.local_tile` 进行 CTA 级切分
- `cute.make_layout` 创建布局
- 共享内存分配 `SmemAllocator`
- `cute.arch.sync_threads()` 同步
- `mark_layout_dynamic` / `mark_compact_shape_dynamic` 动态形状

你的笔记里已经提到了 `sgemm.py`，它就是一个很好的起点。**建议先把 `sgemm.py` 彻底看懂**，然后再往下走。

---

## Phase 1：最简 Tensor Core GEMM（Version 1）

**唯一目标**：用 CuTe DSL 调通 Tensor Core MMA，**让 Tensor Core 跑起来**，验证结果正确

### 保留的（最小必要集）

- `MmaF16BF16Op` + `make_tiled_mma`：这是 Tensor Core 的入口
- `partition_A/B/C`、`make_fragment_A/B/C`：MMA 要求的数据分区
- CTA tiling (`local_tile`)：每个 block 处理一个 tile
- 共享内存缓存：MMA 必须从 SMEM 读取 A/B

### 去掉的（全部）

| 去掉 | 替代方案 |
|------|---------|
| Swizzle SMEM 布局 | **最简单的行主序/列主序 layout，不 padding、不 swizzle** |
| ldmatrix | 用 `autovec_copy` 或普通 copy 从 SMEM 加载到寄存器 |
| cp.async 异步拷贝 | 用同步拷贝 GMEM→SMEM |
| 多阶段流水线 | 单阶段：加载→同步→计算→同步→加载下一个 |
| 寄存器流水线 | 不做预取 |
| 谓词系统 | **假设 M、N、K 都能被 tile 尺寸整除** |
| residual_k 处理 | 同上 |
| Epilogue 经过 SMEM | **直接从寄存器写回 GMEM**（哪怕不合并也没关系） |
| Rasterization | 最简单的 grid 映射 |
| `align(16)` | 不做对齐声明 |

### V1 的 mainloop 伪代码

```
for k_tile in range(K // bK):
    # 1. 同步加载 GMEM → SMEM
    每个线程搬运若干元素到 sA, sB
    sync_threads()
    
    # 2. 从 SMEM 加载到寄存器，执行 MMA
    for k_block in range(bK // mmaK):
        autovec_copy(sA 的对应片段 → 寄存器 rA)
        autovec_copy(sB 的对应片段 → 寄存器 rB)
        cute.gemm(tiled_mma, rC, rA, rB, rC)
    
    sync_threads()

# 3. 直接写回 GMEM
将 rC 转成 FP16，直接写到 gC
```

这样 V1 的代码量大概只有 `tensorop_gemm.py` 的 **1/3**，而且**没有任何性能优化的噪音**，你可以专注理解：

1. **Tensor Core 的数据需求**：MMA 指令需要什么形状的输入？
2. **CuTe 的分区机制**：`thr_mma.partition_A(sA)` 到底做了什么？每个线程"拥有"哪些数据？
3. **Fragment 的概念**：`make_fragment_A` 创建的寄存器张量和 SMEM 的关系是什么？

性能会很差（可能只有最终版的 20-30%），但**能跑、结果正确**就是胜利。后续每一步优化都会让你看到明确的性能提升，这比一次看懂所有优化有意义得多。

---


### V1 实现笔记：tensorop_gemm_v1.py

#### V1 与原版的对比

| 特性 | tensorop_gemm.py (原版) | tensorop_gemm_v1.py (V1) |
|------|------------------------|--------------------------|
| SMEM 布局 | Swizzle + Layout Atom | 最简 column-major, 无 swizzle |
| GMEM→SMEM | cp.async (CopyG2SOp) | 同步 CopyUniversalOp |
| SMEM→Reg | ldmatrix (LdMatrix8x8x16bOp) | autovec_copy |
| 流水线 | 3-stage SMEM + Register pipeline | 单 stage, 无流水线 |
| 边界处理 | 谓词系统 + residual_k | 无 (要求矩阵对齐) |
| Epilogue | RMEM→SMEM→RMEM→GMEM | 直接 RMEM→GMEM |
| Grid 优化 | Threadblock rasterization | 简单 ceil_div |
| Batch 维度 | 支持 (L 维度) | 不支持 (2D 矩阵) |
| 矩阵布局 | 可配置 (row/col major) | 固定 (A=M-major, B=N-major, C=N-major) |
| 代码行数 | ~1000 行 | ~300 行 |

#### V1 的 Kernel 执行流程

```
for k_tile in range(K // bK):        # K 方向遍历
    ┌─────────────────────────────┐
    │  GMEM → SMEM (同步拷贝)     │   CopyUniversalOp, 128-bit
    │  sync_threads()             │   所有线程等待 SMEM 写完
    ├─────────────────────────────┤
    │  for k_block in range(2):   │   bK=32, mmaK=16, 所以 2 块
    │    SMEM → Register          │   autovec_copy
    │    MMA (cute.gemm)          │   Tensor Core m16n8k16
    ├─────────────────────────────┤
    │  sync_threads()             │   等待 MMA 完成
    └─────────────────────────────┘

Epilogue:
    FP32 → FP16 类型转换
    Register → GMEM (CopyUniversalOp, 逐元素)
```

#### V1 中保留的核心 API

```python
# 1. MMA 原子操作
op = cute.nvgpu.warp.MmaF16BF16Op(ab_dtype, acc_dtype, (16, 8, 16))

# 2. Tiled MMA: 将 MMA atom 铺排到整个 tile
tiled_mma = cute.make_tiled_mma(op, atom_layout, permutation_mnk=...)

# 3. MMA 分区: 每个线程负责哪些数据
thr_mma = tiled_mma.get_slice(tidx)
tCsA = thr_mma.partition_A(sA)    # SMEM → MMA 视图
tCsB = thr_mma.partition_B(sB)
tCgC = thr_mma.partition_C(gC)    # GMEM → MMA 视图

# 4. 寄存器片段: 与 SMEM 分区形状匹配的寄存器空间
tCrA = tiled_mma.make_fragment_A(tCsA)
tCrB = tiled_mma.make_fragment_B(tCsB)
tCrC = tiled_mma.make_fragment_C(tCgC)

# 5. 执行 MMA
cute.gemm(tiled_mma, tCrC, tCrA[..., k], tCrB[..., k], tCrC)
```

#### V1 学完后你应该能回答的问题

1. `partition_A(sA)` 返回的 `tCsA` 的 shape `(MMA, MMA_M, MMA_K)` 各维度的含义是什么？
2. 为什么 `num_k_block = 2`？它和 `bK=32`、`permutation_mnk K=16` 的关系是什么？
3. `make_fragment_A` 和 `make_fragment_C` 的区别是什么？（提示：数据类型）
4. 如果把 `atom_layout_mnk` 从 `(2,2,1)` 改成 `(4,1,1)`, 会发生什么？

#### 运行方式

```bash
python tensorop_gemm_v1.py --M 256 --N 256 --K 256
```

## Phase 2：加入 Swizzle SMEM 布局（Version 2）

**在 Version 1 基础上，替换 SMEM 布局**

- 引入 `make_swizzle`、`make_composed_layout`
- 引入 Layout Atom 概念（`8×64` 或 `64×8`）
- 引入 `tile_to_shape` 将原子布局铺展到整个 tile

**你将学到**：
- 为什么 Tensor Core 需要 swizzle（bank conflict 比 SIMT 更严重）
- `Swizzle(B, M, S)` 三个参数的含义
- 如何验证：用 NCU profiler 对比 Version 1 和 Version 2 的 bank conflict 数量

### V2 实现笔记：tensorop_gemm_v2.py

#### V1 → V2 变化清单

| 方面 | V1 | V2 | 说明 |
|------|----|----|------|
| SMEM 布局 | `make_layout((128,32), stride=(1,128))` | `compose(swizzle(3,3,3), layout_atom) + tile_to_shape` | **唯一变化** |
| kernel 签名 | `sA_layout: cute.Layout` | `sA_layout: cute.ComposedLayout` | 类型随布局变化 |
| `import math` | 无 | `import math` | 计算 `log2` |
| 新增方法 | 无 | `_make_smem_layout_A`, `_make_smem_layout_B` | 封装 Swizzle 构建逻辑 |
| Copy 代码 | 不变 | 不变 | Swizzle 对 copy 透明 |
| MMA 代码 | 不变 | 不变 | Swizzle 对 MMA 透明 |
| Mainloop | 不变 | 不变 | 完全一样 |
| Epilogue | 不变 | 不变 | 完全一样 |

#### Swizzle 核心概念

##### 1. 为什么需要 Swizzle？

共享内存有 32 个 bank，每个 bank 宽 4 字节。同一 warp 的 32 个线程同时访问 SMEM 时，如果多个线程落到同一个 bank，就会产生 bank conflict（串行化）。

V1 的简单 column-major 布局 `(128, 32), stride=(1, 128)`：
```
地址(bytes) = row * 2   (FP16 = 2 bytes)
bank = (row * 2 / 4) % 32 = (row / 2) % 32
```
MMA 在读取 A 矩阵时，同一 warp 的不同线程需要访问不同行但可能是同一列的数据。在简单布局下，不同列的相同行总是映射到同一个 bank → 严重冲突。

##### 2. Swizzle(B=3, M=3, S=3) 工作原理

`make_swizzle(B, M, S)` 创建一个 bit-level XOR 变换：
- **B = 3**：XOR 操作涉及 3 个 bit（2³ = 8 种模式）
- **M = 3**：被 XOR 的"目标位"从 bit 3 开始（即 bit[5:3]）
- **S = 3**：XOR 的"源位"从 bit 3 开始（即 bit[5:3]）

效果：`swizzled_offset[5:3] = offset[5:3] XOR offset[5:3]`

直观理解：
- **原来**：不同列的相同行 → 相同 bank（冲突！）
- **Swizzle 后**：不同列的相同行 → 不同 bank（不冲突！）

##### 3. Layout Atom 概念

Layout Atom 是 Swizzle 操作的最小可重复单元：
```
A (M-major): atom = (64, 8), stride=(1, 64)
  - 64 行 (M 方向): min(bM, 64) = 64
  - 8 列 (K 方向): 128 bits / 16 bits = 8 个 FP16
```

##### 4. tile_to_shape 铺展

```
atom:  (64, 8)
tile:  (128, 32)
铺展:  M 方向 128/64=2 份, K 方向 32/8=4 份
```

`tile_to_shape(layout_atom, (128, 32), (0, 1))` 将 atom 重复铺展到整个 tile，每个子块内部都有相同的 Swizzle 模式。

##### 5. 参数推导过程

```python
# 输入
bM = 128, bK = 32, dtype = FP16 (width=16), copy_bits = 128

# 计算
major_mode_size = min(bM, 64) = 64
swizzle_bits = int(log2(64 * 16 / 128)) = int(log2(8)) = 3
swizzle_bits = min(3, 3) = 3

# 构建
layout_atom_outer = make_layout((64, 8), stride=(1, 64))  # column-major atom
layout_atom = compose(swizzle(3, 3, 3), 0, layout_atom_outer)
layout = tile_to_shape(layout_atom, (128, 32), (0, 1))
```

#### 关键观察

**Swizzle 对使用者完全透明！** kernel 内部代码和 V1 一模一样：
- `partition_D(sA)` 自动理解 `ComposedLayout`
- `cute.copy(..., tAsA)` 自动向 Swizzled 地址写入
- `cute.autovec_copy(tCsA, tCrA)` 自动从 Swizzled 地址读取

你只需要在构造 SMEM 布局时加入 Swizzle，整个 kernel 的其余代码无需修改。

#### 与原版 tensorop_gemm.py 的对比

V2 的 `_make_smem_layout_A` 是原版 `_make_smem_layout_AB` 的简化版：
- 原版支持 row-major 和 column-major 两种模式 → V2 只处理 column-major
- 原版的 smem_tiler 是 3D `(M, K, stages)` → V2 是 2D `(M, K)` (单 stage)
- 原版的 `tile_to_shape` order 是 `(0, 1, 2)` → V2 是 `(0, 1)` (无 stage 维度)
- 核心 Swizzle 逻辑完全一致

#### 验证方法

用 NCU profiler 对比 bank conflict：
```bash
# V1 (预期有大量 bank conflict)
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    python tensorop_gemm_v1.py --M 256 --N 256 --K 256 --skip_ref_check

# V2 (预期 bank conflict 大幅减少)
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    python tensorop_gemm_v2.py --M 256 --N 256 --K 256 --skip_ref_check
```

#### 学完 V2 后的思考题

1. 如果 `bM = 64`（而不是 128），`major_mode_size` 和 `swizzle_bits` 分别是多少？atom 还需要铺展吗？
2. 为什么 `major_mode_size` 要 cap 在 64？如果不 cap 会怎样？
3. 如果输入是 row-major（K-major），atom 的 shape 和 stride 会怎么变？
4. `make_composed_layout` 的第二个参数 `offset=0` 是什么意思？

---

## Phase 3：加入 ldmatrix 指令（Version 3）

**替换 SMEM → Register 的拷贝方式**

- 引入 `LdMatrix8x8x16bOp` 作为 copy atom
- 引入 `make_tiled_copy_A/B`：将 copy atom 与 tiled_mma 对齐
- 引入 `retile`：将 MMA 的寄存器视图重新组织为 copy 的视图

**你将学到**：
- 为什么需要 `ldmatrix`：它一次加载整个 warp 需要的矩阵片段
- `make_tiled_copy_A` 和 `make_tiled_copy_B` 如何匹配 MMA 的线程布局
- `retile` 的作用：同一份寄存器数据，MMA 和 copy 看到的"形状"不同

这是 `tensorop_gemm.py` 中**最难理解的部分之一**，单独拆出来很有必要。

### V3 实现笔记：tensorop_gemm_v3.py

#### V2 → V3 变化清单

| 方面 | V2 | V3 | 说明 |
|------|----|----|------|
| SMEM→Reg 拷贝 | `cute.autovec_copy(tCsA[...], tCrA[...])` | `cute.copy(tiled_copy_s2r_A, tCsA_copy_view[...], tCrA_copy_view[...])` | **唯一变化** |
| 新增 copy atom | 无 | `LdMatrix8x8x16bOp(True, 4)` | ldmatrix PTX 指令 |
| 新增 tiled copy | 无 | `make_tiled_copy_A/B` | 匹配 MMA 线程布局 |
| 新增操作 | 无 | `retile(tCrA)` | 寄存器视图重组 |
| SMEM 布局 | Swizzle (不变) | Swizzle (不变) | |
| GMEM→SMEM | 同步 (不变) | 同步 (不变) | |
| MMA | 不变 | 不变 | |
| Epilogue | 不变 | 不变 | |

#### 核心概念：双视图 (Dual View)

V3 最重要的概念是**同一组物理寄存器有两种不同的 "看法"**：

```
┌─────────────────────────────────────────────────────┐
│  物理寄存器: r0, r1, r2, r3, r4, r5, r6, r7, ...   │
│                                                     │
│  MMA 视图 (tCrA):                                   │
│    形状 = (MMA, MMA_M, MMA_K)                       │
│    用途: cute.gemm(mma, C, tCrA[..], tCrB[..], C)  │
│                                                     │
│  Copy 视图 (tCrA_copy_view = retile(tCrA)):         │
│    形状 = (CPY, CPY_M, CPY_K)  ← 不同的形状!       │
│    用途: cute.copy(s2r, src, tCrA_copy_view[..])    │
│                                                     │
│  两个视图是同一组寄存器, 只是 "逻辑分区" 不同。      │
│  ldmatrix 写入 copy 视图 → MMA 从 MMA 视图读取      │
│  → 数据是同一份, 寄存器不需要 shuffle。              │
└─────────────────────────────────────────────────────┘
```

#### V3 新增 API 详解

##### 1. `LdMatrix8x8x16bOp(transposed, num_matrices)`

对应 PTX 指令: `ldmatrix.sync.aligned.m8n8.x4.shared.b16`

参数:
- `transposed = True`: A 是 M-major (column-major), 数据在 SMEM 中沿 M 连续, 但 MMA 需要特定的 "转置" 格式 → 使用 `ldmatrix.trans`
- `num_matrices = 4`: 一次加载 4 个 8×8 矩阵 = 4 × 128 bits = 512 bits/warp = 16 bytes/thread

为什么 `num_matrices = 4`？
- 每个 8×8 矩阵包含 64 个 FP16 = 128 bytes
- 4 个矩阵 = 512 bytes, 由 32 个线程协作加载
- 每线程 16 bytes = 128 bits, 最大化 SMEM 带宽利用

##### 2. `make_tiled_copy_A(atom, tiled_mma)` / `make_tiled_copy_B(atom, tiled_mma)`

根据 `tiled_mma` 的线程布局自动生成匹配的 TiledCopy:
- 线程映射: 确保 thread i 加载的数据恰好是 MMA 中 thread i 需要的
- 值映射: 确保每个线程加载的元素数量与 MMA 的需求一致

对比 V2 中手动创建的 `make_tiled_copy_tv`:
- `make_tiled_copy_tv`: 手动指定 thread_layout 和 value_layout (用于 GMEM→SMEM)
- `make_tiled_copy_A/B`: 自动从 MMA 推导布局 (用于 SMEM→Register)

##### 3. `thr_copy.retile(fragment)`

将 MMA 创建的寄存器片段 "重新分区" 为 copy 期望的形状:
- 输入: `tCrA`, 形状 = `(MMA, MMA_M, MMA_K)` — MMA 的视图
- 输出: `tCrA_copy_view`, 形状 = `(CPY, CPY_M, CPY_K)` — copy 的视图
- 底层: 同一组物理寄存器, 只是逻辑索引不同

##### 4. `thr_copy.partition_S(sA)` (用于 ldmatrix)

和 V2 中的 `thr_mma.partition_A(sA)` 类似, 但用 ldmatrix 的线程布局来划分:
- `thr_mma.partition_A(sA)` → `tCsA`: MMA 如何看 SMEM
- `thr_copy_ldmatrix_A.partition_S(sA)` → `tCsA_copy_view`: ldmatrix 如何看 SMEM

#### permutation_mnk 中 `*2` 的完整解释

V1/V2 中我们保留了 `atom_N * mmaN * 2` 但没有完全解释。现在有了 ldmatrix, 可以解释了:

```python
permutation_mnk = (
    atom_M * mma_M,          # 2 * 16 = 32  (M 方向)
    atom_N * mma_N * 2,      # 2 * 8 * 2 = 32  (N 方向, *2 匹配 ldmatrix)
    atom_K * mma_K,          # 1 * 16 = 16  (K 方向)
)
```

`* 2` 的原因:
- `ldmatrix.x4` 一次加载 4 个 8×8 矩阵, 每个 warp 在 N 方向覆盖 `8 * 2 = 16` 个元素
- 如果 permutation_N = `atom_N * mmaN = 2 * 8 = 16`, 每个 warp 只覆盖 8
- 乘以 2 使得 permutation_N = 32, 每个 warp 在 N 方向覆盖 16, 与 ldmatrix 的加载粒度对齐
- 这确保了 SMEM→Register 的拷贝是"最大合并"的

#### 与原版 tensorop_gemm.py 的对比

V3 的 ldmatrix 逻辑是原版第 531-559 行的简化:
- 原版根据 `a_major_mode` 动态选择 `transposed` → V3 固定为 `True` (M-major)
- 原版在多阶段 pipeline 中使用, 有 `tCsA_copy_view[None, None, None, smem_pipe_read]` → V3 无 pipeline, 直接 `tCsA_copy_view[None, None, k_block]`
- 核心 API 调用完全一致

#### 学完 V3 后的思考题

1. 如果 A 改为 K-major (row-major), `LdMatrix8x8x16bOp` 的 `transposed` 应该改为什么？
2. `retile` 只改变逻辑形状, 不改变物理寄存器。那为什么不能直接用 MMA 的分区做 ldmatrix copy？(提示: ldmatrix 和 MMA 的线程-数据映射不同)
3. `make_tiled_copy_A(atom, tiled_mma)` vs `make_tiled_copy_tv(atom, thread_layout, value_layout)` 的区别是什么？什么时候用哪个？
4. 如果去掉 V2 的 Swizzle, ldmatrix 还能正常工作吗？性能会怎样？

---

## Phase 4：加入异步拷贝 cp.async（Version 4）

**替换同步 GMEM→SMEM 拷贝为异步拷贝，但仍是单阶段**

- 引入 `CopyG2SOp`（`cp.async` 指令）
- 引入 `cp_async_commit_group` 和 `cp_async_wait_group`

**你将学到**：
- `cp.async` 的本质：数据从 GMEM 直接搬到 SMEM，不经过寄存器
- `commit_group` / `wait_group` 的同步模型
- 为什么 `num_bits_per_copy=128` 很重要（128-bit 对齐）

### V4 实现笔记：tensorop_gemm_v4.py

#### V3 → V4 变化清单

| 方面 | V3 | V4 | 说明 |
|------|----|----|------|
| GMEM→SMEM copy atom | `CopyUniversalOp()` | `CopyG2SOp(cache_mode=GLOBAL)` | **核心变化** |
| 同步原语 | `sync_threads()` | `commit_group() + wait_group(0) + sync_threads()` | **新增** |
| 线程/值布局 | 不变 | 不变 | copy atom 可替换 |
| SMEM 布局 | Swizzle (不变) | Swizzle (不变) | |
| SMEM→Register | ldmatrix (不变) | ldmatrix (不变) | |
| MMA | 不变 | 不变 | |
| Epilogue | 不变 | 不变 | |

#### 核心概念：cp.async 指令

##### 同步拷贝 vs 异步拷贝

```
V3 (同步 CopyUniversalOp):
  LDG.128 r0, [gmem_addr]    ← GMEM → 寄存器 (线程阻塞等待)
  STS.128 [smem_addr], r0    ← 寄存器 → SMEM
  占用 4 个 32-bit 寄存器, 线程必须等 GMEM 数据到达

V4 (异步 CopyG2SOp / cp.async):
  CP.ASYNC.CG.SHARED.GLOBAL [smem_addr], [gmem_addr], 16
  → 硬件 DMA 直接搬, 不经过任何寄存器
  → 线程不阻塞, 可以继续执行后续指令
  → 通过 commit_group + wait_group 控制同步
```

##### commit_group / wait_group 机制

```
cp.async A_tile0    ← 非阻塞, 硬件在后台搬
cp.async B_tile0    ← 非阻塞

commit_group()      ← 将上面的 cp.async 打包成 "组 0"
                       好比 "这一批快递打包发出了"

wait_group(0)       ← 等待直到未完成的组数 ≤ 0
                       即: 等待所有组完成
                       V4 用 wait_group(0) 因为是单阶段

sync_threads()      ← 确保所有线程都能看到 SMEM 数据
```

`wait_group(N)` 的参数 N 的含义：等待到只剩 N 个组还未完成。
- `wait_group(0)`: 全等 (V4 单阶段)
- `wait_group(1)`: 允许 1 组在路上 (V5 多阶段会用)

##### CopyG2SOp 的参数

```python
cute.nvgpu.cpasync.CopyG2SOp(
    cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
)
```

`cache_mode = GLOBAL` (对应 PTX 的 `.CG` 修饰符):
- 数据只缓存在 L2, 不缓存在 L1
- 适合流式访问模式: 数据加载到 SMEM 后只用一次就不需要了
- 避免污染 L1 cache

##### 为什么 V4 仍然是单阶段？

V4 的 mainloop:
```
for k_tile:
    cp.async (发起)  →  commit  →  wait(0)  →  sync  →  计算  →  sync
```

虽然 cp.async 是非阻塞的，但我们立即 `wait_group(0)` 等待完成，所以实际上和同步没什么区别。V4 的意义是:
1. **更少的寄存器占用**: 不需要寄存器做中转
2. **更少的指令**: 一条 cp.async 替代 LDG + STS 两条
3. **为 V5 铺路**: commit/wait 机制是多阶段流水线的基础

#### 与原版 tensorop_gemm.py 的对比

V4 的 `CopyG2SOp` 和原版第 198-204 行完全一致:
- `cache_mode=LoadCacheMode.GLOBAL` ✓
- `num_bits_per_copy=128` ✓
- 线程/值布局结构一致 (原版更通用, 支持 row-major)

#### 学完 V4 后的思考题

1. 如果去掉 `cp_async_commit_group()` 会怎样？(提示: 没有提交, wait 没有目标)
2. `wait_group(0)` 改为 `wait_group(1)` 会怎样？(提示: V5 的关键)
3. `cache_mode=GLOBAL` vs 不指定 cache_mode 有什么区别？
4. 为什么 cp.async 需要 128-bit 对齐？如果数据不对齐会怎样？

---

## Phase 5：多阶段流水线（Version 5）✅

**将单阶段扩展为 3 阶段流水线**

- SMEM 分配变为 `(bM, bK, num_stages)` 三维
- 引入 Prologue：进入主循环前预取 2 个 stage
- 引入 `smem_pipe_read` / `smem_pipe_write` 循环缓冲

**你将学到**：
- 为什么 3 阶段比 2 阶段（双缓冲）更好：允许**同时生产和消费**
- `cp_async_wait_group(num_smem_stages - 2)` 的精确含义
- Prologue 的结构：第一个 stage 特殊处理，后续 stage 通用处理

这一步对应 blog 中 "double buffering" 的概念，但更进一步。

### V5 实现笔记：tensorop_gemm_v5.py

#### V4 → V5 对比总览

| 方面 | V4 (单阶段 cp.async) | V5 (3 阶段流水线) |
|------|---------------------|-------------------|
| SMEM 布局维度 | 2D: `(bM, bK)` | 3D: `(bM, bK, num_stages)` |
| SMEM 用量 | 1 份 buffer | 3 份 buffer (3x) |
| tAsA 形状 | `(CPY, CPY_M, CPY_K)` | `(CPY, CPY_M, CPY_K, PIPE)` |
| tCsA_copy_view | `(CPY, CPY_M, CPY_K)` | `(CPY, CPY_M, CPY_K, PIPE)` |
| Prologue | 无 | 预取 2 个 stage |
| Mainloop wait | `wait_group(0)` 全等 | `wait_group(1)` 允许 1 组未完成 |
| GMEM/计算重叠 | 无 (等完再算) | 有 (一边算一边搬) |
| Drain | 无 | `wait_group(0)` 清空残余 |

#### 核心概念 1: 三段式结构

V5 的 kernel 分为三段：

```
┌─────────────────────────────────────────────────────┐
│ Prologue (序言):                                     │
│   填充 stage 0 和 stage 1                            │
│   → 2 个 commit_group                                │
├─────────────────────────────────────────────────────┤
│ Mainloop (主循环):                                   │
│   for k_tile in range(k_tile_count):                 │
│     wait_group(1) → sync                             │
│     cp.async next → commit (非阻塞)                  │
│     compute current stage (ldmatrix + gemm)           │
│     advance pipe_read / pipe_write                   │
├─────────────────────────────────────────────────────┤
│ Drain (排空):                                        │
│   wait_group(0) → sync                               │
│   → 确保所有 cp.async 完成                           │
└─────────────────────────────────────────────────────┘
```

#### 核心概念 2: 为什么是 3 阶段而不是 2 阶段

**2 阶段 (双缓冲)**:
```
时间 →
Stage 0: [load 0][compute 0]          [load 2][compute 2]
Stage 1:         [load 1][compute 1]          [load 3]
                         ↑ 必须等 load 1 完成才能开始 load 2
                         ↑ 因为只有 2 个 buffer, compute 0 占着 stage 0
```
问题: load 和 compute 不能真正重叠, 因为没有空闲 buffer 来接收新数据。

**3 阶段 (三缓冲)**:
```
时间 →
Stage 0: [load 0]  [compute 0]          [load 3]  [compute 3]
Stage 1:    [load 1]  [compute 1]          [load 4]
Stage 2:       [load 2]  [compute 2]
                    ↑ load 2 和 compute 0 同时进行!
                    ↑ stage 2 是空闲的, 可以接收新数据
```
关键: 同一时刻有 3 种状态的 buffer:
- 1 个在被**计算** (pipe_read)
- 1 个已**加载完**等待被计算
- 1 个正在被**加载** (pipe_write)

#### 核心概念 3: `wait_group(num_stages - 2)` = `wait_group(1)`

```python
cute.arch.cp_async_wait_group(self.num_stages - 2)  # = wait_group(1)
```

含义: 等待到未完成的 cp.async 组数 ≤ 1。

为什么是 `stages - 2 = 1`?
- 我们有 3 个 stage (buffer)
- 1 个要用来计算 → 必须已完成
- 1 个允许还在加载 → 未完成的那 1 组
- 1 个空闲 (刚用完的) → 给下一次 cp.async 写入
- 所以只需要等到 ≤ 1 组未完成

对比:
- `wait_group(0)`: 等全部完成, 无重叠 (V4 的做法)
- `wait_group(1)`: 允许 1 组在路上, 实现重叠 (V5)
- `wait_group(2)`: 允许 2 组在路上 (如果用 4 阶段)

#### 核心概念 4: 循环缓冲 (Circular Buffer)

```python
smem_pipe_read = 0                    # 初始: 读 stage 0
smem_pipe_write = num_stages - 1      # 初始: 写 stage 2

# 每次迭代结束时:
smem_pipe_write = smem_pipe_read      # 刚用完的 stage → 可写
smem_pipe_read = smem_pipe_read + 1   # 下一个要读的
if smem_pipe_read == num_stages:
    smem_pipe_read = 0                # 回绕
```

指针旋转过程 (以 8 个 k_tile 为例):
```
k_tile   pipe_read  pipe_write   动作
  -        -          -         prologue: load tile0→s0, tile1→s1
  0        0          2         wait, load tile2→s2, compute s0
  1        1          0         wait, load tile3→s0, compute s1
  2        2          1         wait, load tile4→s1, compute s2
  3        0          2         wait, load tile5→s2, compute s0
  4        1          0         wait, load tile6→s0, compute s1
  5        2          1         wait, load tile7→s1, compute s2
  6        0          2         wait, no more load, compute s0
  7        1          0         wait, no more load, compute s1
                                drain: wait_group(0), sync
```

#### 核心概念 5: SMEM 布局从 2D 到 3D

V4 的 SMEM 布局:
```python
tile_to_shape(layout_atom, (bM, bK), (0, 1))        # 2D
# 物理空间: 128 * 32 * 2B = 8 KB (per matrix)
```

V5 的 SMEM 布局:
```python
tile_to_shape(layout_atom, (bM, bK, num_stages), (0, 1, 2))  # 3D
# 物理空间: 128 * 32 * 3 * 2B = 24 KB (per matrix)
# 总 SMEM: 24 KB * 2 (A+B) = 48 KB
```

第三个维度 `num_stages` 就是流水线 stage 数。三份 buffer 在 SMEM 中连续排列。
`tile_to_shape` 的第三个参数 `(0, 1, 2)` 指定了 tiling 顺序。

#### 核心概念 6: make_fragment 只取 1 个 stage

```python
# V4: tCsA 是 3D, make_fragment 直接用
tCrA = tiled_mma.make_fragment_A(tCsA)

# V5: tCsA 是 4D (多了 PIPE), 需要取 1 个 stage
tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
```

寄存器空间宝贵, 不需要为每个 stage 分配。只需 1 份寄存器 fragment,
每次从当前 read stage 加载数据覆盖即可。

#### V5 对 `if` 条件的理解

```python
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(...)  # 发起 cp.async
```

这个条件是编译期可知的 (k_tile 来自 range, num_stages 和 k_tile_count 都是编译期常量)。
它确保不会访问越界的 GMEM 地址。当 k_tile 靠近末尾时, 没有更多 tile 可加载, 就跳过。
但 `commit_group` 始终执行 (空组立即完成, 不影响正确性)。

#### 约束变化

V5 新增约束: `K >= 64` (至少 2 个 k-tile)。因为 prologue 需要填充 2 个 stage,
如果 k_tile_count < 2, prologue 会访问越界地址。

#### 思考题

1. 如果把 `num_stages` 改为 4, 需要改哪些地方？(`wait_group(2)`, prologue 预取 3 个)
2. 如果 K = 32 (只有 1 个 k-tile), V5 会崩溃吗？为什么？
3. 为什么 `smem_pipe_write = smem_pipe_read` 而不是 `smem_pipe_write + 1`?
4. 如果去掉 drain 段的 `wait_group(0)`, 会有什么问题？
5. V5 的 SMEM 用量是 V4 的 3 倍, 这会限制什么？(提示: occupancy)

---

## Phase 6：寄存器流水线（Version 6）✅

**在 SMEM 流水线基础上，再加寄存器级流水线**

- 主循环变为：加载 `k_block+1` → 计算 `k_block` → 更新 SMEM 管道
- 指令交错：copy A → gemm → copy B

**你将学到**：
- 为什么需要两层流水线：SMEM 流水线隐藏 GMEM 延迟，寄存器流水线隐藏 SMEM 延迟
- 指令交错的原理：让不同执行单元（内存单元、Tensor Core）同时忙碌
- 到这一步，你的 mainloop 应该和 `tensorop_gemm.py` 的主循环基本一致了

### V6 实现笔记：tensorop_gemm_v6.py

#### V5 → V6 对比总览

| 方面 | V5 (无寄存器流水线) | V6 (寄存器流水线 + 指令交错) |
|------|-------------------|---------------------------|
| 寄存器预取 | 无 | 主循环前预取 k_block=0 |
| k_block 循环 | `range(num_k_block)` | `cutlass.range(num_k_block, unroll_full=True)` |
| ldmatrix 时机 | 加载当前 k_block | 预加载下一个 k_block (load next) |
| GEMM 时机 | 紧接 ldmatrix | 使用上次加载的数据 (compute current) |
| SMEM wait 位置 | k_tile 循环开头 | k_block 循环的最后一个 k_block |
| GMEM→SMEM | k_tile 循环开头一次性发 | 拆分: copy A → GEMM → copy B |
| 管道推进 | k_tile 循环末尾 | k_block==0 时 (在 GEMM 之后) |
| 与原版差距 | mainloop 结构不同 | mainloop 基本一致! |

#### 核心概念 1: "Load Next, Compute Current" 模式

V5 的 k_block 循环 (串行):
```python
for k_block in range(num_k_block):
    ldmatrix(k_block)   # 加载当前 → LSU 忙, MMA 空闲
    gemm(k_block)       # 计算当前 → MMA 忙, LSU 空闲
```

V6 的 k_block 循环 (流水线):
```python
# 预取: ldmatrix(0) 在 mainloop 之前完成
for k_block in cutlass.range(num_k_block, unroll_full=True):
    ldmatrix(k_block_next)  # 加载下一个 → LSU 忙
    gemm(k_block)           # 计算当前   → MMA 忙 (与 ldmatrix 并行!)
```

关键: `tCrA[k_block]` 和 `tCrA[k_block_next]` 是不同的寄存器槽位,
所以加载和计算之间没有数据依赖, GPU 可以让 LSU 和 MMA 同时工作。

#### 核心概念 2: 寄存器预取 (Register Prefetch)

```python
# 主循环之前:
tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]  # stage 0
if num_k_block > 1:
    cp_async_wait_group(stages - 2)  # 确保 stage 0 就绪
    sync_threads()
    # 预取 k_block=0 到寄存器
    cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
    cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
```

这个预取是必要的, 因为 mainloop 中 GEMM 使用的是 "上一次加载" 的数据:
- k_block=0 的 GEMM 需要 `tCrA[0]`, 这份数据来自 **此处的预取** (或上一个 k_tile 的 last k_block)
- 如果没有这个预取, 第一次 GEMM 就没有数据可用

#### 核心概念 3: wait/sync 推迟到最后一个 k_block

V5 在每个 k_tile 的开头 wait + sync:
```python
for k_tile:
    wait_group(1)   # 等待当前 stage
    sync_threads()
    # ... 计算所有 k_block ...
```

V6 将 wait/sync 推迟到 k_block 循环的最后一个 k_block:
```python
for k_tile:
    for k_block:
        if k_block == num_k_block - 1:     # 最后一个
            tCsA_p = tCsA_copy_view[..., smem_pipe_read]  # 指向下一个 stage
            wait_group(1)
            sync_threads()
        ldmatrix(k_block_next)  # 如果是 last, 从新 stage 加载 k_block=0
```

为什么推迟?
- 在处理当前 stage 的前面几个 k_block 时, 不需要下一个 stage 就绪
- 推迟等待给了 cp.async 更多时间完成, 减少了 stall

时间线:
```
k_block=0: ldmatrix[1] | cp.async A | GEMM[0] | cp.async B | commit
                ↑ 还在用当前 stage, 不需要等下一个
k_block=1: wait + sync | ldmatrix[0] from new stage | GEMM[1]
                ↑ 这里才需要下一个 stage 就绪
```

#### 核心概念 4: 指令交错 — copy A → GEMM → copy B

V5 把 GMEM→SMEM 的 copy A 和 copy B 放在一起:
```python
cp.async(A)   # LSU 忙
cp.async(B)   # LSU 忙
# ... 计算 ...   # MMA 忙, LSU 空闲
```

V6 将它们拆开, 把 GEMM 夹在中间:
```python
cp.async(A)   # LSU 忙
GEMM          # MMA 忙, cp.async(A) 可能还在执行 → 并行!
cp.async(B)   # LSU 忙, GEMM 刚结束
```

这样 memory 和 compute 指令交替出现, 让 GPU 的不同执行单元更均匀地忙碌。

#### 核心概念 5: `cutlass.range(n, unroll_full=True)`

```python
for k_block in cutlass.range(num_k_block, unroll_full=True):
    if k_block == 0: ...           # 编译期条件
    if k_block == num_k_block - 1: ...  # 编译期条件
```

与 `range()` 的区别:
- `range()`: 生成 Python 层面的循环, 条件在 JIT 编译时展开
- `cutlass.range(n, unroll_full=True)`: 显式指示 **完全展开** 循环体

对于 `num_k_block = 2`, 展开后等价于:
```python
# k_block = 0:
ldmatrix(1); cp.async(A); GEMM(0); cp.async(B); commit; advance
# k_block = 1:
update tCsA_p; wait; sync; ldmatrix(0); GEMM(1)
```

所有 `if k_block == ...` 条件在编译期解析, 生成的 PTX 没有任何运行时分支。

#### 核心概念 6: smem_pipe_read 推进时机变化

V5 在 k_tile 循环末尾推进:
```python
for k_tile:
    # ... 计算 ...
    smem_pipe_write = smem_pipe_read
    smem_pipe_read = (smem_pipe_read + 1) % num_stages
```

V6 在 k_block==0 时推进 (在 GEMM 之后):
```python
for k_block:
    ...
    if k_block == 0:
        commit_group()
        smem_pipe_write = smem_pipe_read
        smem_pipe_read = (smem_pipe_read + 1) % num_stages
```

这意味着: 在 `k_block == num_k_block - 1` 读取 `smem_pipe_read` 时,
它已经是 **下一个** stage 的索引 (在 k_block==0 时就推进了)。

流程验证 (k_tile=0):
```
初始: pipe_read=0, pipe_write=2

k_block=0:
  ldmatrix[1] from tCsA_p (stage 0)
  GEMM[0]
  commit, pipe_write=0, pipe_read=1  ← 此时就推进了!

k_block=1 (last):
  tCsA_p → stage [pipe_read=1]      ← 使用已推进的值
  wait, sync
  ldmatrix[0] from stage 1           ← 正确!
  GEMM[1]
```

#### 与原版 tensorop_gemm.py 的对比

V6 的 mainloop 已经和原版基本一致! 唯一的差异:
1. **谓词 (pred=)**: 原版有 `pred=tApA`, V6 没有 → V7 加入
2. **残差 K 处理**: 原版有 `residual_k` + `domain_offset`, V6 没有 → V7 加入
3. **Epilogue**: 原版经 SMEM 中转 + tiled_copy_C, V6 直接写回 → V8 加入
4. **Rasterization**: 原版有 `raster_tile`, V6 没有 → V8 加入

#### 思考题

1. 如果 `num_k_block = 1`, 寄存器流水线还有意义吗？(提示: 只有 1 个 k_block, 无法重叠)
2. 为什么 `copy A` 放在 GEMM 前, `copy B` 放在 GEMM 后, 而不是反过来？
3. V6 相比 V5, 寄存器用量增加了吗？(提示: 寄存器 fragment 大小不变, 只是使用方式变了)
4. 如果去掉 `unroll_full=True`, 会有什么影响？(提示: 运行时分支)
5. 画出 k_tile=0,1 的完整流水线时间线, 标注每条指令属于哪个执行单元

---

## Phase 7：边界处理与谓词系统（Version 7）✅

**支持任意矩阵尺寸**

- 引入 `make_identity_tensor` 创建坐标张量
- 引入谓词张量 `tApA`、`tBpB`
- 引入 `residual_k` 技巧：让第一个 tile 处理残差
- `pred=` 参数在 `cute.copy` 中的使用
- 引入 SMEM Epilogue: 累加器 → SMEM → 重排 → 带谓词写回 GMEM

**你将学到**：
- 为什么用"外积式谓词"：M/N 存谓词张量，K 用 if/else
- `residual_k` 的妙处：避免在 mainloop 中做分支判断
- Identity tensor 的作用：将线程的"工作坐标"映射回原始矩阵坐标
- SMEM Epilogue 的必要性：MMA 寄存器布局不适合直接合并写回 GMEM

---

## Phase 8：Rasterization（Version 8 = 完整版）✅

**最终添加 Threadblock Rasterization 性能优化**

- `raster_tile` 函数重映射 blockIdx
- `raster_factor` 的选择逻辑
- 提高 L2 cache 对 A 矩阵的命中率

**到这里，你就还原出了完整的 `tensorop_gemm.py`！**

---

## 总结：8 步学习路线图

| 版本 | 新增概念 | 对应 blog 阶段 |
|------|---------|---------------|
| Phase 0 | CuTe DSL 基础（SIMT） | Kernel 1-3 |
| **V1** | Tensor Core MMA | — |
| **V2** | Swizzle SMEM 布局 | — |
| **V3** | ldmatrix (SMEM→Reg) | Kernel 6 (向量化) |
| **V4** | cp.async (GMEM→SMEM) | — |
| **V5** | 3 阶段 SMEM 流水线 | Kernel 11 (double buffering) |
| **V6** | 寄存器流水线 + 指令交错 | Kernel 10 (warptiling) |
| **V7** | 谓词 + 边界处理 + SMEM Epilogue | — |
| **V8** | Rasterization | 完整版 |

---

## V8 实现笔记：tensorop_gemm_v8.py

### 概述

V8 是最后一步，也是最简单的一步。在 V7 的全部优化基础上，仅加入 **Threadblock Rasterization**，优化 L2 cache 对 A 矩阵的命中率。到这里，kernel 的结构已经和原版 `tensorop_gemm.py` 完全一致。

### 核心新概念：Threadblock Rasterization

#### 问题：默认 CTA 调度的 L2 低效

GPU 按 `blockIdx` 线性调度 CTA。默认情况下，相邻 CTA 处理相邻的列（N 方向 tile）：

```
默认调度 (grid = 4×8, 按行遍历):
  CTA 0 → (0,0)   CTA 1 → (0,1)   ...   CTA 7 → (0,7)
  CTA 8 → (1,0)   CTA 9 → (1,1)   ...  CTA 15 → (1,7)
  ...
```

CTA 0 和 CTA 8 处理同一列（N=0）但不同行（M=0, M=1），它们需要 A 矩阵的不同列块。如果 CTA 0 处理完后 CTA 8 才开始，A 的数据可能已经被 L2 cache 驱逐。

#### 解决方案：重映射 grid

Rasterization 改变 `blockIdx` 到 tile 坐标的映射：

```python
raster_tile(i, j, f):
    tile_x = i // f        # M 方向
    tile_y = (i % f) + j*f # N 方向
```

```
Rasterization (factor=4, grid 重映射为 16×2):
  CTA  0 → (0,0)   CTA  1 → (0,1)   CTA  2 → (0,2)   CTA  3 → (0,3)
  CTA  4 → (1,0)   CTA  5 → (1,1)   CTA  6 → (1,2)   CTA  7 → (1,3)
  ...
  CTA 16 → (0,4)   CTA 17 → (0,5)   CTA 18 → (0,6)   CTA 19 → (0,7)
  ...

连续 4 个 CTA (如 CTA 0-3) 处理同一 M 行, 共享 A 的同一列块!
→ L2 cache 对 A 的命中率大幅提高
```

#### `raster_factor` 的选择

```python
grid_dim_n = N_tiles
if grid_dim_n > 5:    factor = 8   # 很多 N tile → 分大组
elif grid_dim_n > 2:  factor = 4
elif grid_dim_n > 1:  factor = 2
else:                 factor = 1   # 只有 1 列 → 无需重映射
```

选择准则：
- factor 越大 → 每组共享 A 的 CTA 越多 → L2 命中率越高
- factor 越大 → `ceil(N_tiles / factor)` 的上取整浪费越大 → 更多 no-op CTA
- 通过阈值平衡两者

#### Grid 重映射

```python
原始 grid:    (M_tiles, N_tiles, 1)
重映射 grid:  (M_tiles * factor, ceil(N_tiles / factor), 1)
```

重映射后 grid 可能比实际大（因为 `ceil` 向上取整），kernel 开头需要 **Early Exit**：

```python
if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
    pass  # No-op CTA, 提前退出
else:
    # 实际计算
```

### V8 相比 V7 的代码变化

| 位置 | 变化 |
|------|------|
| `__init__` | 无变化 |
| `raster_tile()` | **新增方法** (3 行) |
| `__call__` | 加入 raster_factor 计算 + grid 重映射 |
| `kernel` 签名 | 新增 `rasterization_factor: cutlass.Int32` 参数 |
| `kernel` 入口 | 新增 `raster_tile` + Early Exit |
| `kernel` 主体 | 缩进到 `else` 分支内, 用 `offset_tile_x/y` 替换 `bidx/bidy` |
| `kernel` 计算逻辑 | **完全不变** |

总共新增约 20 行代码，其余仅是缩进调整。

### 和 tensorop_gemm.py 的最终对比

| 特性 | V8 | 原版 |
|------|----|----|
| Tensor Core MMA | ✓ | ✓ |
| Swizzle SMEM | ✓ | ✓ |
| ldmatrix | ✓ | ✓ |
| cp.async | ✓ | ✓ |
| 3-stage SMEM pipeline | ✓ | ✓ |
| Register pipeline | ✓ | ✓ |
| 谓词 + residual_k | ✓ | ✓ |
| SMEM Epilogue | ✓ | ✓ |
| Rasterization | ✓ | ✓ |
| Batch (L > 1) | ✗ | ✓ |
| 多种 major mode | ✗ (固定 M/N/N-major) | ✓ |
| epilogue_op | ✗ | ✓ |
| mark_layout_dynamic | ✗ | ✓ |

核心计算逻辑 100% 一致，差异仅在参数化和泛型支持上。

### 练习题

1. 取 M=512, N=1024, K=256, 计算 grid_dim、raster_factor、remap_grid, 并画出前 16 个 CTA 的 tile 映射
2. 如果 N_tiles=3, factor=4, remap 后会产生多少 no-op CTA? 为什么原版选择 factor=4 而不是更大的值?
3. 为什么 Rasterization 对 A 的 L2 命中率有帮助, 但对 B 没有? (提示: 思考哪些 CTA 共享 A / B 的数据)
4. 如果把 factor 设为 N_tiles (即每组包含所有 N tile), 会怎样? 这和不做 Rasterization 有什么区别?
5. 对比 V1 到 V8, 哪一步的代码改动最大? 哪一步的性能提升最显著? (可以用 NCU 实际测量)

---

## V7 实现笔记：tensorop_gemm_v7.py

### 概述

V7 是复杂度最高的一步。它在 V6 的全部优化基础上，加入了谓词系统，使 kernel 能处理 **任意矩阵尺寸**（M, N 为 8 的倍数，K >= 1）。同时引入了 **SMEM Epilogue**，让 C 矩阵的写回也支持边界谓词。

### 核心新概念

#### 1. residual_k 技巧

当 K 不是 bK 的倍数时，有些 tile 必须是"不完整"的：

```
常规做法: 最后一个 tile 不完整
  Tile 0: K=[0,31]   ← 完整
  Tile 1: K=[32,39]  ← 不完整, mainloop 需要分支判断

residual_k 做法: 第一个 tile 不完整
  residual_k = K - bK * ceil(K/bK) = 40 - 32*2 = -24
  偏移后:
  Tile 0: K=[-24,7]  ← 不完整, 但只在 prologue 处理
  Tile 1: K=[8,39]   ← 完整
```

**妙处**: 不完整的 tile 在 prologue（循环外）处理完毕后，mainloop 中所有 tile 都是完整的——无需任何 K 方向的分支判断！

#### 2. Identity Tensor (坐标张量)

```python
mcA = cute.make_identity_tensor(mA.layout.shape)
```

创建一个"虚拟"张量，元素值等于自身坐标：`mcA[m, k] = (m, k)`。

对 identity tensor 做与 gA 完全相同的操作（`local_tile` + `domain_offset`），得到 cA。cA 记录了每个 gA 元素在原始矩阵中的坐标，用于判断是否越界。

`domain_offset` 后，越界元素的 K 坐标被"毒化"（变为负数）。

#### 3. 谓词策略：外积式

```
                K 维度
              k0   k1   k2   k3
M    m0  [  p0 |  p0 |  p0 |  p0 ]    ← 同一 M 行, 共享 M 谓词
维   m1  [  p1 |  p1 |  p1 |  p1 ]
度   m2  [  p2 |  p2 |  p2 |  p2 ]
     m3  [ ✗p3 | ✗p3 | ✗p3 | ✗p3 ]    ← M 越界

              ↓               ↓
          K 有效         K 越界 (< 0)
          → copy          → if/else 跳过

M 谓词: 存入 tApA (布尔张量, stride_K=0)
K 谓词: if/else 分支 (仅 prologue 第一个 stage)
```

**为什么 M/N 用张量, K 用分支?**
- M/N 谓词对所有 K 位置相同 → 存一份, 重复使用
- K 谓词只在第一个 tile 需要 → 用 if/else 更简单

#### 4. 谓词张量的形状

```python
tApA = cute.make_rmem_tensor(
    cute.make_layout(
        (tAgA.shape[0][1], cute.size(tAgA, mode=[1]), cute.size(tAgA, mode=[2])),
        stride=(cute.size(tAgA, mode=[1]), 1, 0),
    ),
    cutlass.Boolean,
)
```

- `tAgA.shape[0][1]`: copy atom 内的子元素数（rest_v）
- `mode=[1]`: M 方向的分区数（CPY_M）
- `mode=[2]`: K 方向的分区数（CPY_K）
- `stride=(..., ..., 0)`: K 方向 stride=0，所有 K 共享同一谓词

谓词是对 copy atom 粒度的，不是单个元素。一个 128-bit cp.async 要么全做，要么全跳过。

#### 5. SMEM 填零

```python
tAsA.fill(0)
tBsB.fill(0)
cute.arch.sync_threads()
```

被谓词跳过的 cp.async 不会写入 SMEM。预填 0 确保越界位置是 0，不影响 GEMM 计算（0 × 任意 = 0）。

### Prologue 的谓词逻辑

**第一个 stage（处理 K 残差）:**
```python
for k in range(tApA.shape[2]):           # 遍历 CPY_K
    if cute.elem_less(-1, tAcA[..., k, 0][1]):  # K 坐标 > -1?
        cute.copy(..., pred=tApA[..., k])         # 有效: 带 M 谓词拷贝
                                                  # 无效: 跳过 (SMEM 保持 0)
```

**后续 stage:**
```python
for k_tile in range(1, num_stages - 1):
    if k_tile == k_tile_count:  # 已用完所有 tile?
        tApA.fill(0)             # 清空谓词 → 全部跳过
        tBpB.fill(0)
    cute.copy(..., pred=tApA)   # 整体谓词 (K 全有效)
```

### Mainloop 的变化

和 V6 结构 **完全一样**！唯一的变化是 cp.async 加上 `pred=`：

```python
cute.copy(tiled_copy_A, ..., pred=tApA)  # ← 新增 pred=
cute.copy(tiled_copy_B, ..., pred=tBpB)  # ← 新增 pred=
```

这是 residual_k 技巧的核心优势：mainloop 不需要任何 K 维度的边界判断，只需要始终传递 M/N 谓词。

### SMEM Epilogue

V6 的直接写回 `cute.copy(atom_copy_out, tCrD, tCgC)` 不支持谓词。V7 引入 SMEM Epilogue 解决：

```
tCrC (FP32 累加器)
  → tCrD (转 FP16)
  → tCsC (SMEM, MMA 布局)   ← autovec_copy
  sync_threads
  → tCrC_epilogue (寄存器, Copy 布局) ← autovec_copy
  → tCgC_epilogue (GMEM)    ← cute.copy + pred
```

**为什么要经 SMEM?**
1. MMA 的寄存器布局（tCrD）和 GMEM 的连续布局不匹配
2. 经 SMEM 中转后可以用 tiled_copy_C 的连续布局写回（高效）
3. tiled_copy_C 支持 `pred=` 参数（可以做边界检查）

**sC 的 SMEM 布局:**
- 2D（无 stages），Swizzle(3, 3, **4**)
- 第三个参数是 4（不是 A/B 的 3），因为 C 的访问模式不同
- sC 复用 sA 的内存（`recast_ptr`），不额外占用 SMEM

**C 的谓词:**
同样用外积式：M 存谓词张量 tCpC，N 用 if/else 分支

```python
for rest_v in range(tCpC.shape[0]):
    for n in range(tCpC.shape[2]):
        if cute.elem_less(tCcC[...][1], mC.shape[1]):  # N 坐标有效?
            cute.copy(..., pred=tCpC[..., n])            # 带 M 谓词写回
```

### 新增的 API

| API | 用途 |
|-----|------|
| `cute.make_identity_tensor(shape)` | 创建坐标张量 |
| `cute.domain_offset(offset, tensor)` | 偏移张量的访问域 |
| `cute.elem_less(a, b)` | 编译期/运行期比较 |
| `cute.make_rmem_tensor(layout, dtype)` | 创建寄存器级张量 (谓词) |
| `cute.recast_ptr(ptr, dtype)` | 重解释指针类型 (SMEM 复用) |
| `cute.autovec_copy(src, dst)` | 通用向量化拷贝 |
| `pred=` 参数 | `cute.copy` 的谓词掩码 |

### 约束变化

| 约束 | V6 | V7 |
|------|----|----|
| M | 128 的倍数 | **8 的倍数** |
| N | 128 的倍数 | **8 的倍数** |
| K | >= 64 且 32 的倍数 | **>= 1 (任意)** |

8 的倍数要求来自 16 字节对齐：A (M-major) 的列步长 = M × 2 字节，要求 M × 2 ≥ 16 → M ≥ 8。

### 和 tensorop_gemm.py 的对比

V7 的 kernel 结构已经非常接近原版。剩余差异：
- 无 Threadblock Rasterization（V8 加入）
- 无 batch 维度（L=1）
- 无 `epilogue_op`（简化为 identity）
- A/B/C 的 major mode 硬编码（原版支持行列两种）

### 练习题

1. 取 M=112, N=136, K=40, 手动计算 residual_k, 并画出 Tile 0 和 Tile 1 的有效 K 范围
2. 如果 K=32（恰好整除），residual_k 是多少？第一个 tile 有没有无效元素？
3. 为什么 SMEM Epilogue 的 `sC` 可以复用 `sA` 的空间？什么时候开始用 `sC`？
4. 谓词张量 tApA 的 K 维度 stride=0 意味着什么？为什么这样设计？
5. 如果不做 `tAsA.fill(0)`, 越界位置的 SMEM 值是什么？会导致什么问题？

---

## 实践建议

1. **每一步都要能运行和验证正确性**：用小矩阵（如 128x128）对比 PyTorch 的 `torch.matmul` 结果
2. **每一步都用 NCU profiler 对比**：观察 bank conflict、内存吞吐量、占用率的变化
3. **Phase 0 不要跳过**：即使你已经懂 CUDA，CuTe DSL 的编程模型（声明式布局 + 自动分区）与原生 CUDA 差异很大，需要建立直觉
4. **V1 → V3 是核心难点**：Tensor Core 的线程-数据映射和 ldmatrix 的 retile 是最反直觉的部分，建议在这几步花最多时间

---

