# TensorOp GEMM V2 完全指南：Swizzle SMEM 布局消除 Bank Conflict

> 本文基于 `tensorop_gemm_v2.py` —— 在 V1 基础上，**只改动 SMEM 布局**，引入 Swizzle 技术消除 Bank Conflict。
>
> **阅读前提**：已理解 V1 的全部内容（`tensorop_gemm_v1_notes.md`）。

---

## 第零部分：V2 的唯一变化是什么？

V2 相比 V1，**只改了一件事**：

```
V1 的 SMEM 布局:
  sA_layout = make_layout((128, 32), stride=(1, 128))   ← 简单 column-major

V2 的 SMEM 布局:
  layout_atom = compose(swizzle(3,3,3), 0, make_layout((64, 8), stride=(1, 64)))
  sA_layout   = tile_to_shape(layout_atom, (128, 32), (0, 1))  ← Swizzle + Tile
```

**其他代码（Copy、MMA、Mainloop、Epilogue）与 V1 完全相同。**

这是 CuTe Layout 抽象的精髓所在：Swizzle 对上层的 copy/gemm 操作完全透明，你改的只是"数据如何存放在 SMEM 里"，但访问 SMEM 的所有代码不需要改动任何一行。

---

## 第一部分：为什么需要 Swizzle？—— Bank Conflict 问题

### 1.1 共享内存 Bank 的基本结构

GPU 的共享内存被划分为 **32 个 Bank**，每个 Bank 宽 **4 字节**（32-bit）。

```
Bank 编号:  0    1    2   ...  31
地址(字节): 0-3  4-7  8-11 ... 124-127   ← 第 0 行（128字节 = 32 Bank）
           128-131 ...                    ← 第 1 行（循环）

规律: bank_id = (byte_address / 4) % 32
```

**Bank Conflict 规则**：同一个 Warp 的多个线程同时访问 **同一个 Bank 的不同地址** 时，访问被串行化（而不是并行），这就是 Bank Conflict，严重影响性能。

访问**同一地址**则是 Broadcast，没有 conflict。访问**不同 Bank** 完全没有 conflict。

### 1.2 V1 的 SMEM 布局会产生什么问题？

V1 的 sA 是简单 column-major：

```
shape  = (128, 32)   — 128 行（M 维度）, 32 列（K 维度）
stride = (1, 128)    — M 方向步长=1（连续）, K 方向步长=128
```

FP16 元素大小为 2 字节，地址计算：

```
byte_address(row, col) = (row + col * 128) * 2
bank_id(row, col)      = ((row + col * 128) * 2 / 4) % 32
                       = ((row + col * 128) / 2) % 32
                       = (row/2 + col*64) % 32
```

**分析 MMA 读取 A 时的 bank 分布**：

当 MMA 在同一个 k_block 中读取数据时，同一 Warp 的 32 个线程需要读取**不同的 row（M 维度）**但**相同的 col（K 维度）**。

```
比如 col=0 时：
  thread 0 读 row=0:  bank = (0/2 + 0) % 32 = 0
  thread 1 读 row=2:  bank = (2/2 + 0) % 32 = 1
  thread 2 读 row=4:  bank = (4/2 + 0) % 32 = 2
  ...
  thread 15 读 row=30: bank = (30/2 + 0) % 32 = 15

col=1 时（同一个 K-block 的另一列）：
  thread 0 读 row=0:  bank = (0/2 + 64) % 32 = 0
  thread 1 读 row=2:  bank = (2/2 + 64) % 32 = 1
  ...
```

问题在于：**MMA 的线程-数据映射并不是简单的"相邻线程访问相邻行"**。Ampere MMA (m16n8k16) 指令有特定的线程-数据映射规则（见 PTX 文档），导致同一 Warp 的多个线程会映射到相同的 Bank，产生大量 Bank Conflict。

### 1.3 Swizzle 的核心思想

**Swizzle 的核心思想**：通过 XOR 操作重新映射数据的物理地址，使得在 MMA 读取模式下，同一 Warp 中需要同时访问的元素分散到不同的 Bank。

```
原来:         col=0 的 row 0,2,4,...  →  bank 0,1,2,...
              col=1 的 row 0,2,4,...  →  bank 0,1,2,...  (全部冲突！)

Swizzle 后:   col=0 的 row 0,2,4,...  →  bank 0,1,2,...
              col=1 的 row 0,2,4,...  →  bank 4,5,6,...  (不冲突！)
              col=2 的 row 0,2,4,...  →  bank 8,9,10,... (不冲突！)
              ...
```

实现方式：对原始 1D 偏移量的某些比特位进行 XOR 操作。

---

## 第二部分：V2 的三个新 API 详解

### 2.1 新增 API 总览

V2 只引入了三个新 API：

| API | 功能 | 难度 |
|-----|------|------|
| `cute.make_swizzle(B, M, S)` | 创建 bit-XOR 变换函数 | ⭐⭐⭐ |
| `cute.make_composed_layout(swizzle, offset, layout)` | 将 Swizzle 函数与外层布局组合 | ⭐⭐⭐ |
| `cute.tile_to_shape(atom, shape, order)` | 将 Layout Atom 铺展到完整 Tile | ⭐⭐ |

其余代码与 V1 完全相同。

### 2.2 `cute.make_swizzle(B, M, S)` —— 创建位 XOR 变换

#### 功能

创建一个作用在 1D 地址偏移量上的 XOR 变换函数。

#### 参数含义

```
make_swizzle(B, M, S)

  B = bits:   XOR 操作涉及的比特位数量
              即 2^B 种不同的偏移模式

  M = mask_base:  被 XOR 的"目标位"的起始位置（bit index）
              被 XOR 的比特区间 = [M, M+B)，即 bit[M+B-1 : M]

  S = source_base: XOR 的"源位"的起始位置（bit index）
              源比特区间 = [S, S+B)，即 bit[S+B-1 : S]
```

**XOR 变换公式**：

```
swizzled_offset = offset XOR ((offset >> (S - M)) & mask)

其中 mask 选择 bit[M+B-1 : M] 区间
```

**V2 使用 `make_swizzle(3, 3, 3)` 的含义**：

```
B=3:  操作 3 个 bit（2^3 = 8 种模式）
M=3:  目标位从 bit 3 开始，即 bit[5:3]（共 3 位）
S=3:  源位从 bit 3 开始，即 bit[5:3]（共 3 位）

由于 M == S:
  swizzled_offset[5:3] = offset[5:3] XOR offset[5:3]
                       = 0  ???

这看起来没意义，但实际上 Swizzle 作用在 composed layout 的
1D 坐标上，坐标包含了 row 和 col 的信息，两者不同才会 XOR 出非零值。
```

**更直观的解释**：

在 column-major 的 layout atom `(64, 8), stride=(1, 64)` 中，1D 偏移量为：

```
offset = row + col * 64   (row ∈ [0,64), col ∈ [0,8))

用二进制表示:
  row 贡献 bit[5:0]（最多 6 bit，因为 row < 64）
  col 贡献 bit[8:6]（因为 col * 64 把 col 左移 6 位）

Swizzle(B=3, M=3, S=3) 对 bit[5:3] 做 XOR：
  swizzled_offset[5:3] = offset[5:3] XOR offset[8:6]
                       = row[5:3] XOR col[2:0]

效果：同一 row 不同 col 时，swizzled_offset[5:3] 不同
      → 映射到不同的 bank！
```

**参数 `(3, 3, 3)` 的选取依据**：

```python
swizzle_bits = int(math.log2(major_mode_size * dtype.width // copy_bits))
             = int(math.log2(64 * 16 // 128))
             = int(math.log2(8))
             = 3

# major_mode_size = min(bM, 64) = 64
# dtype.width = 16 (FP16)
# copy_bits = 128

# 含义: copy atom 的宽度(128-bit) 能覆盖 major_mode_size * dtype.width / 128
# 个 bank 段, 取 log2 得到需要 XOR 的 bit 数量
```

### 2.3 `cute.make_composed_layout(swizzle, offset, outer_layout)` —— 组合 Swizzle 与布局

#### 功能

创建一个 **ComposedLayout**（组合布局），将 Swizzle 函数嵌入到布局的地址映射流程中。

#### 参数含义

```python
cute.make_composed_layout(
    swizzle_fn,    # Swizzle 对象（由 make_swizzle 创建）
    offset,        # Swizzle 应用的偏移量基准，通常为 0
    outer_layout,  # 外层物理布局（描述逻辑坐标→1D偏移的规则）
)
```

#### 地址映射流程

原始 Layout：
```
(row, col) → outer_layout → 1D_offset → 内存地址
```

ComposedLayout（加入 Swizzle 后）：
```
(row, col) → outer_layout → 1D_offset → swizzle → swizzled_1D_offset → 内存地址
```

#### 类型变化

这是 V2 中 kernel 签名的唯一变化：

```python
# V1:
sA_layout: cute.Layout         # 简单 Layout

# V2:
sA_layout: cute.ComposedLayout # 组合了 Swizzle 的 Layout
```

**CuTe 的使用者不需要关心这个差异**，因为：
- `partition_D(sA)` 能自动处理 `ComposedLayout`
- `cute.copy(...)` 和 `cute.autovec_copy(...)` 自动处理 Swizzled 地址
- kernel 内部的其他代码无需任何修改

#### V2 的构建示例

```python
# 步骤 1: 创建外层布局 (Layout Atom 的物理结构)
layout_atom_outer = cute.make_layout(
    (64, 8),         # shape: 64 行 × 8 列
    stride=(1, 64),  # column-major: 行方向连续
)

# 步骤 2: 组合 Swizzle
layout_atom = cute.make_composed_layout(
    cute.make_swizzle(3, 3, 3),  # Swizzle 函数
    0,                            # offset = 0 (从地址 0 开始应用 Swizzle)
    layout_atom_outer,           # 外层物理布局
)

# 此时 layout_atom 描述:
#   逻辑坐标 (row, col) → col-major 1D偏移 → XOR变换 → 物理地址
```

### 2.4 `cute.tile_to_shape(layout_atom, target_shape, order)` —— 铺展 Atom

#### 功能

将一个小的 **Layout Atom** 重复铺展（tile）到指定的 **target_shape**，生成覆盖整个 Tile 的布局。

#### 参数含义

```python
cute.tile_to_shape(
    layout_atom,    # 最小重复单元 Layout
    target_shape,   # 目标形状（要覆盖的完整 Tile 大小）
    order,          # 铺展顺序，(0, 1) 表示先沿 mode-0 铺展，再沿 mode-1
)
```

#### 铺展过程

```
layout_atom shape: (64, 8)
target_shape:      (128, 32)

需要铺展的份数:
  mode-0 (M 方向): 128 / 64 = 2 份
  mode-1 (K 方向): 32  /  8 = 4 份

铺展方式 (order=(0,1), 先沿 M 铺):

  [0:64,  0:8 ] → atom 副本 (0,0)
  [64:128,0:8 ] → atom 副本 (1,0)
  [0:64,  8:16] → atom 副本 (0,1)
  [64:128,8:16] → atom 副本 (1,1)
  ... (共 2×4 = 8 个副本)

每个副本内部都有相同的 Swizzle 模式。
```

#### 结果布局的逻辑形状

```python
# 铺展后的布局对外表现为 (128, 32)，和 V1 完全相同
# 但内部的物理地址映射包含了 Swizzle

# 逻辑坐标 (row, col) 的访问:
#   row=10, col=5  → 属于 atom 副本 (0, 0)，内部坐标 (10, 5)
#   row=70, col=5  → 属于 atom 副本 (1, 0)，内部坐标 (6, 5)  (70-64=6)
```

---

## 第三部分：`_make_smem_layout_A` —— 完整参数推导

```python
def _make_smem_layout_A(self, copy_bits):

    # ---- 步骤 1: 计算 major_mode_size ----
    major_mode_size = min(self.bM, 64)   # min(128, 64) = 64
    # 为什么 cap 在 64?
    # 64 是一个经验值, 对应 Swizzle 覆盖 32 个 bank 所需的行数
    # 对于 FP16 (2B/元素), 64 行 × 2B = 128B = 32 bank × 4B/bank
    # 再大的 atom 不会带来额外好处，反而增加复杂度

    # ---- 步骤 2: 计算 swizzle_bits ----
    swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
    # = int(log2(64 * 16 // 128))
    # = int(log2(1024 // 128))
    # = int(log2(8))
    # = 3
    swizzle_bits = min(swizzle_bits, 3)  # cap 在 3, 因为超过 3 bit 的 XOR 效果有限
    # 最终 swizzle_bits = 3

    # ---- 步骤 3: 创建外层 Layout Atom ----
    layout_atom_outer = cute.make_layout(
        (major_mode_size, 8),      # (64, 8)
        stride=(1, major_mode_size),  # (1, 64) — column-major
    )
    # 含义: 64 行 × 8 列的小块，M 方向连续存储
    # 8 列 = 128 bits / 16 bits(FP16) = 8 个 FP16 元素 (一次 copy atom 的宽度)
    # 这个大小刚好对应一次 128-bit 拷贝

    # ---- 步骤 4: 组合 Swizzle ----
    layout_atom = cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, 3, 3),  # make_swizzle(3, 3, 3)
        0,
        layout_atom_outer,
    )
    # 第一个 3 (B=swizzle_bits): XOR 3 个 bit
    # 第二个 3 (M=3): 目标位从 bit 3 开始
    # 第三个 3 (S=3): 源位从 bit 3 开始

    # ---- 步骤 5: 铺展到完整 Tile ----
    layout = cute.tile_to_shape(
        layout_atom, (self.bM, self.bK), (0, 1)
    )
    # atom (64, 8) → tile (128, 32)
    # M 方向铺 2 份, K 方向铺 4 份

    return layout
```

### 参数总结表

| 参数 | 值 | 计算来源 | 含义 |
|------|-----|---------|------|
| `major_mode_size` | 64 | `min(bM=128, 64)` | Layout Atom 在 M 方向的大小 |
| `swizzle_bits` | 3 | `log2(64×16÷128)` | XOR 操作的比特宽度 |
| atom shape | `(64, 8)` | `(major_mode_size, copy_bits/dtype.width)` | Layout Atom 的形状 |
| atom stride | `(1, 64)` | column-major | M 方向连续 |
| `make_swizzle(B,M,S)` | `(3, 3, 3)` | B=swizzle_bits, M=S=3 | bit[5:3] 做 XOR |
| tile shape | `(128, 32)` | `(bM, bK)` | 完整 SMEM Tile 大小 |
| tile order | `(0, 1)` | 先 M 后 K | 铺展顺序 |

---

## 第四部分：Swizzle 效果可视化

### 4.1 V1 vs V2 的地址映射对比

**V1 的简单 column-major** (`(128,32), stride=(1,128)`):

```
物理地址(字节) = (row + col*128) * 2
bank_id = (row + col*128) / 2 % 32

col=0:  row=0→bank 0,  row=2→bank 1,  row=4→bank 2,  ...
col=1:  row=0→bank 0,  row=2→bank 1,  row=4→bank 2,  ...  ← 和 col=0 完全相同!
col=2:  row=0→bank 0,  row=2→bank 1,  row=4→bank 2,  ...  ← 和 col=0 完全相同!
```

→ 访问不同 col 的相同 row 时，落在**同一个 bank** → **Bank Conflict!**

**V2 的 Swizzle 布局**（XOR `row[5:3] ← row[5:3] XOR col[2:0]`）：

```
col=0 (col[2:0]=000b): row bits[5:3] 不变
  row=0→bank 0,  row=2→bank 1,  ...

col=1 (col[2:0]=001b): row bits[5:3] XOR 001b
  row=0→bank 4,  row=2→bank 5,  ...  ← bank 偏移了 4!

col=2 (col[2:0]=010b): row bits[5:3] XOR 010b
  row=0→bank 8,  row=2→bank 9,  ...  ← bank 偏移了 8!

col=3 (col[2:0]=011b): row bits[5:3] XOR 011b
  row=0→bank 12, row=2→bank 13, ...  ← bank 偏移了 12!
```

→ 不同 col 的相同 row 落在**不同 bank** → **零 Bank Conflict!**

### 4.2 为什么 Swizzle 不影响 MMA 的计算正确性？

Swizzle 只改变数据的**物理存放位置**，但不改变**逻辑视图**。

```
写入时（GMEM → SMEM）:
  cute.copy 将 GMEM[row, col] 写入 SMEM 的 swizzled 物理地址
  CuTe 自动计算 swizzled 偏移

读取时（SMEM → Register）:
  cute.autovec_copy 从 SMEM 读取时，也用 swizzled 地址
  CuTe 自动计算 swizzled 偏移

结果：
  写入位置 == 读取位置（都经过相同的 Swizzle 变换）
  数据一致，结果正确
  Bank Conflict 消除！
```

---

## 第五部分：代码对比 —— V1 vs V2

以下展示 V2 中新增/修改的内容（仅 `__call__` 方法中）：

### 5.1 `__call__` 中的变化

```python
# ==================== V1 ====================
copy_bits = 128

sA_layout = cute.make_layout(
    (self.bM, self.bK), stride=(1, self.bM)  # 简单 column-major
)
sB_layout = cute.make_layout(
    (self.bN, self.bK), stride=(1, self.bN)
)

# ==================== V2 ====================
copy_bits = 128
sA_layout = self._make_smem_layout_A(copy_bits)  # ★ Swizzle 布局
sB_layout = self._make_smem_layout_B(copy_bits)  # ★ Swizzle 布局
```

其余 `__call__` 代码**完全不变**。

### 5.2 `kernel` 中的变化

```python
# V1 的函数签名:
def kernel(
    self, mA, mB, mC,
    sA_layout: cute.Layout,         # ← Layout 类型
    sB_layout: cute.Layout,
    tiled_copy_A, tiled_copy_B, tiled_mma,
):

# V2 的函数签名:
def kernel(
    self, mA, mB, mC,
    sA_layout: cute.ComposedLayout,  # ← ComposedLayout 类型（唯一差异）
    sB_layout: cute.ComposedLayout,
    tiled_copy_A, tiled_copy_B, tiled_mma,
):
```

**kernel 函数体内部代码 100% 相同**。这正是 CuTe Layout 抽象的强大之处。

### 5.3 V2 相比 V1 新增的内容

| 新增内容 | 说明 |
|---------|------|
| `import math` | 计算 `log2` 需要 |
| `_make_smem_layout_A(copy_bits)` | 封装 A 矩阵的 Swizzle 布局构建 |
| `_make_smem_layout_B(copy_bits)` | 封装 B 矩阵的 Swizzle 布局构建 |
| `cute.make_swizzle(B, M, S)` | 新 API |
| `cute.make_composed_layout(...)` | 新 API |
| `cute.tile_to_shape(...)` | 新 API |

---

## 第六部分：与原版 `tensorop_gemm.py` 的关系

V2 的 `_make_smem_layout_A/B` 是原版 `_make_smem_layout_AB` 的**简化版**。

原版同时支持 row-major 和 column-major：

```python
# 原版 (tensorop_gemm.py 第 737-757 行)
def _make_smem_layout_AB(self, dtype, major_mode, copy_bits, smem_tiler):
    major_mode_size = (
        smem_tiler[1] if major_mode == utils.LayoutEnum.ROW_MAJOR else smem_tiler[0]
    )
    major_mode_size = 64 if major_mode_size >= 64 else major_mode_size
    # ...
    layout_atom_outer = (
        cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1))  # row-major
        if major_mode == utils.LayoutEnum.ROW_MAJOR
        else cute.make_layout((major_mode_size, 8), stride=(1, major_mode_size))  # col-major
    )
    layout_atom = cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
    )
    layout = cute.tile_to_shape(layout_atom, smem_tiler, (0, 1, 2))  # 3D (含 stage 维度)
    return layout
```

**V2 的简化处**：

| 方面 | 原版 | V2 |
|------|------|----|
| 支持的布局 | row-major 和 col-major | 只有 col-major（A 和 B 都是 M/N-major） |
| smem_tiler 维度 | 3D `(M, K, stages)` | 2D `(M, K)`（无 stage，单缓冲） |
| `tile_to_shape` 的 order | `(0, 1, 2)` | `(0, 1)` |
| 核心 Swizzle 逻辑 | 完全相同 | 完全相同 |

---

## 第七部分：验证与性能分析

### 7.1 运行 V2

```bash
python tensorop_gemm_v2.py --M 256 --N 256 --K 256
```

预期输出：

```
TensorOpGemm V2: Swizzle SMEM 布局
==============================
问题规模: M=256, N=256, K=256
SMEM 布局: Swizzle(3,3,3) + Layout Atom (64×8)
编译 kernel ...
执行 kernel ...
验证结果 ...
结果验证通过!
PASS
```

### 7.2 用 NCU 对比 Bank Conflict

```bash
# 对比 V1 和 V2 的 SMEM bank conflict 数量

# V1 (简单 column-major, 预期有大量冲突)
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    python tensorop_gemm_v1.py --M 256 --N 256 --K 256 --skip_ref_check

# V2 (Swizzle 布局, 预期冲突大幅减少)
ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    python tensorop_gemm_v2.py --M 256 --N 256 --K 256 --skip_ref_check
```

**预期结果**：V2 的 bank conflict 数量相比 V1 应有数量级的下降（通常接近 0）。

### 7.3 性能影响

V2 只消除了 Bank Conflict，但 V1 中其他的性能瓶颈依然存在（同步拷贝、无流水线等）。实际性能提升取决于 Bank Conflict 在总延迟中的占比：

```
V1 的性能瓶颈:
  ① GMEM→SMEM 同步拷贝          ← V3, V4, V5 修复
  ② SMEM Bank Conflict          ← V2 修复 ✓
  ③ SMEM→Register 用 autovec_copy ← V3 修复
  ④ 无 SMEM 流水线              ← V5 修复
  ⑤ 无寄存器流水线              ← V6 修复
```

---

## 第八部分：API 速查表（V2 新增）

| API | 功能 | 参数 |
|-----|------|------|
| `cute.make_swizzle(B, M, S)` | 创建 bit-XOR Swizzle 函数 | B=XOR位数, M=目标位起始, S=源位起始 |
| `cute.make_composed_layout(swizzle, offset, layout)` | 将 Swizzle 嵌入布局 | offset 通常为 0 |
| `cute.tile_to_shape(atom, shape, order)` | 将 atom 铺展至完整 tile | order 控制铺展顺序 |

---

## 第九部分：常见疑问

### Q1: `offset=0` 的含义是什么？

`cute.make_composed_layout(swizzle, offset, outer_layout)` 中的 `offset` 是一个偏移量，表示 Swizzle 从 1D 坐标的哪个位置开始应用。

`offset=0` 表示 Swizzle 从最低位 (bit 0) 开始应用，即作用于 1D 坐标的全部范围。对于标准的 SMEM 布局，始终使用 `offset=0`。

### Q2: `major_mode_size` 为什么要 cap 在 64？

```
SMEM 共有 32 个 bank，每个 bank 4 字节 = 32 × 4 = 128 字节 / 行

对于 FP16 (2 字节/元素):
  128 字节 / 2 字节 = 64 个 FP16 元素 / 行

64 正好是 SMEM "一行"能放下的 FP16 元素数量。
Swizzle 的作用是在"一个 atom"的范围内消除 bank conflict。
如果 atom 大于 64，则超出了 SMEM 一行的范围，Swizzle 参数也需要相应调整。
cap 在 64 是让 Swizzle(3,3,3) 能完美覆盖所有 32 个 bank 的最优选择。
```

### Q3: Swizzle 会增加 SMEM 的占用大小吗？

不会。Swizzle 只改变数据的**物理排列**，不增加任何元数据或填充。

```python
# V1 和 V2 的 SMEM 大小相同:
cute.size_in_bytes(ab_dtype, sA_layout_v1) == cute.size_in_bytes(ab_dtype, sA_layout_v2)
# 都是 128 × 32 × 2 bytes = 8192 bytes
```

### Q4: B 矩阵（N-major）的 Swizzle 布局和 A 矩阵（M-major）有何不同？

在 V2 中，由于 `bM == bN == 128`，B 的布局和 A 完全相同（都是 `(64,8), stride=(1,64)`）。

如果 `bM != bN`，则 `major_mode_size = min(bN, 64)` 可能和 A 不同，导致 Layout Atom 形状不同。

原版 `tensorop_gemm.py` 通过 `major_mode` 参数处理 row-major 和 col-major 的差异：row-major 时 atom 是 `(8, major_mode_size)` 而非 `(major_mode_size, 8)`。

### Q5: 如果不使用 Swizzle，能用 padding 来消除 Bank Conflict 吗？

可以，但代价更大：

```python
# Padding 方式 (浪费内存):
sA_layout_padded = make_layout((128, 32), stride=(1, 129))  # 每列多 1 个填充元素
# 额外内存: 128 × 1 × 2 bytes = 256 bytes
# 总内存增加约 1/32 = 3%

# Swizzle 方式 (零内存浪费):
sA_layout_swizzled = tile_to_shape(compose(swizzle(...), atom), ...)
# 额外内存: 0 bytes ← 更好!
```

Swizzle 方式在内存利用率上优于 padding，因此是工业实现的标准选择。

---

## 第十部分：学习检验

学完 V2 后，你应该能回答：

1. **为什么** V1 中 SMEM Bank Conflict 严重？用 bank_id 公式说明。

2. `make_swizzle(3, 3, 3)` 中三个参数各代表什么？如果改成 `make_swizzle(2, 3, 3)` 会发生什么？

3. 以下代码构建的 Layout Atom 大小是多少元素？其中 stride 的含义是什么？
   ```python
   cute.make_layout((64, 8), stride=(1, 64))
   ```

4. `tile_to_shape(atom, (128, 32), (0, 1))` 需要铺展几份 atom？如果 order 改为 `(1, 0)` 会有什么不同？

5. **kernel 内部代码完全不变**的原因是什么？CuTe 在哪里处理了 Swizzle 的地址变换？

6. 如果 `bK = 64`（而非 32），需要铺展多少份 atom？`swizzle_bits` 会变化吗？

---

## 附录：V2 的完整执行数据流

与 V1 完全相同的数据流，唯一差异是 SMEM 内部的物理地址映射：

```
GMEM (全局内存, 无变化)
  mA: (M, K), column-major
  mB: (N, K), column-major

   ↓ cute.copy (tiled_copy_A)
   ↓ CuTe 自动将 GMEM[row, col] 写到 sA 的 swizzled 物理地址

SMEM (共享内存, ★ 地址被 Swizzle 打乱 ★)
  sA: 逻辑上 (128, 32), 但物理 bank 分布消除了冲突
  sB: 同上

   ↓ cute.autovec_copy (tCsA → tCrA)
   ↓ CuTe 自动从 swizzled 物理地址读取，逻辑视图不变

Register (寄存器)
  tCrA, tCrB: 内容与 V1 完全相同
  tCrC: MMA 累加器

   ↓ cute.gemm (MMA 指令)

Register (输出)
  tCrD: FP32 → FP16 类型转换

   ↓ cute.copy (CopyUniversalOp)

GMEM (全局内存, 无变化)
  mC: (M, N), row-major
```
