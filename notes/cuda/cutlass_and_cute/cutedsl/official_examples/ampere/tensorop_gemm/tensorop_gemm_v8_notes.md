# TensorOp GEMM V8 完全指南：Threadblock Rasterization —— 完整版

> 本文基于 `tensorop_gemm_v8.py` —— 在 V7 的全部优化基础上，加入 **Threadblock Rasterization**，重映射 `blockIdx` 到 tile 坐标，从而提升 L2 Cache 对 A 矩阵的命中率。
>
> **到这里，你已经还原出了完整的 `tensorop_gemm.py`！**
>
> **阅读前提**：已理解 V1-V7，V8 的计算逻辑**完全不变**，仅新增 ~20 行 Rasterization 代码。

---

## 第零部分：V8 的变化是什么？

V8 只做一件事：**改变 CTA 的调度顺序**，让相邻 CTA 共享 A 矩阵的同一数据块，从而提高 L2 Cache 利用率。

```
V8 新增内容:
  raster_tile()        — 新增方法（3 行），blockIdx → tile 坐标的重映射函数
  __call__ 中:
    raster_factor 计算  — 根据 N_tiles 选择分组大小
    remap_grid_dim      — 将 launch grid 从 (M_tiles, N_tiles) 改为 (M_tiles*f, ceil(N_tiles/f))
    向 kernel 传入 rasterization_factor 参数
  kernel 中:
    raster_tile 调用    — 将 (bidx, bidy) 映射为 (offset_tile_x, offset_tile_y)
    Early Exit          — no-op CTA 直接返回
    tiler_coord 使用 offset_tile_x/y 替代 bidx/bidy

不变的内容（与 V7 完全相同）:
  __init__、_make_smem_layout_A/B/C
  cp.async、tiled_mma、tiled_copy_A/B/C 的配置
  kernel Step 1-13（全部计算逻辑）
```

**新引入的模式**：

| 新增 | 作用 |
|------|------|
| `raster_tile(i, j, f)` | 将 remap 后的 (blockIdx.x, blockIdx.y) 映射回原始 tile 坐标 |
| `raster_factor` 计算 | 根据 N_tiles 自适应选择分组系数 |
| `rasterization_remap_grid_dim` | 重新计算 launch grid 大小 |
| `rasterization_factor: cutlass.Int32` | kernel 参数，运行时传递分组系数 |
| Early Exit（`pass` 分支）| 跳过 remap 产生的多余 no-op CTA |

---

## 第一部分：为什么需要 Rasterization？—— L2 Cache 的低效问题

### 1.1 GPU 的默认 CTA 调度方式

GPU 按 `blockIdx` 的**行优先**顺序线性分配 CTA（CTA = Cooperative Thread Array = Thread Block）。以 grid=(4, 8)（4 个 M tile，8 个 N tile）为例：

```
默认调度（按行遍历，N 方向连续）:

      N=0   N=1   N=2   N=3   N=4   N=5   N=6   N=7
M=0 [ CTA0  CTA1  CTA2  CTA3  CTA4  CTA5  CTA6  CTA7 ]
M=1 [ CTA8  CTA9  CTA10 CTA11 CTA12 CTA13 CTA14 CTA15]
M=2 [ CTA16 CTA17 ...                                 ]
M=3 [ CTA24 ...                                       ]

连续的 CTA（如 CTA0, CTA1, CTA2...）处理同一 M 行的不同 N tile:
  CTA0 → tile(M=0, N=0)  需要 A 的第 0 个 M 块
  CTA1 → tile(M=0, N=1)  需要 A 的第 0 个 M 块（相同！）
  ...
  CTA7 → tile(M=0, N=7)  需要 A 的第 0 个 M 块（相同！）

看起来没问题？
```

**问题出在跨 M 行的 CTA 上**：

```
GPU SM 的实际并发执行（假设 8 个 SM 同时运行）:
  SM0: CTA0  → tile(M=0, N=0)  需要 A[0..127, :]
  SM1: CTA1  → tile(M=0, N=1)  需要 A[0..127, :]  ← 与 SM0 共享 A！
  SM2: CTA2  → tile(M=0, N=2)  需要 A[0..127, :]
  SM3: CTA3  → tile(M=0, N=3)  需要 A[0..127, :]
  SM4: CTA4  → tile(M=0, N=4)  需要 A[0..127, :]
  SM5: CTA5  → tile(M=0, N=5)  需要 A[0..127, :]
  SM6: CTA6  → tile(M=0, N=6)  需要 A[0..127, :]
  SM7: CTA7  → tile(M=0, N=7)  需要 A[0..127, :]

CTA0-7 全部处于同一 M 行，它们共享 A 的同一块数据 → 良好！

但当 SM 波次切换时：
  下一波次: SM0: CTA8 → tile(M=1, N=0)  需要 A[128..255, :]（全新数据！）
  此时 A[0..127, :] 可能仍在 L2 Cache 中，但没有后续 CTA 再用它了

更常见的问题（当 SM 数量 < N_tiles）：
  假设只有 4 个 SM:
  波次1: CTA0(M=0,N=0), CTA1(M=0,N=1), CTA2(M=0,N=2), CTA3(M=0,N=3)
  波次2: CTA4(M=0,N=4), CTA5(M=0,N=5), CTA6(M=0,N=6), CTA7(M=0,N=7)
  波次3: CTA8(M=1,N=0), CTA9(M=1,N=1), ...
  
  波次1-2 使用相同的 A[0..127, :]，但波次之间 L2 Cache 可能被其他数据（B 矩阵）替换
  波次3 使用 A[128..255, :]（新数据），波次1的 A 白白加载了
```

当矩阵很大（N_tiles 很多）时，连续的 CTA 虽然处于同一 M 行，但当波次足够多时，A 矩阵的数据在 L2 Cache 中的留存率很低。

### 1.2 理想的调度方式：列优先？

```
朴素列优先调度（按列遍历）:

  CTA0 → (M=0, N=0)   CTA1 → (M=1, N=0)   ...  CTA3 → (M=3, N=0)
  CTA4 → (M=0, N=1)   CTA5 → (M=1, N=1)   ...  CTA7 → (M=3, N=1)
  ...

连续 CTA 处理同一 N 列：共享 B 矩阵，但 A 矩阵完全不复用。
对 B 好，对 A 差。

GEMM 通常 A 矩阵更大或被更多 CTA 共用，所以优化 A 的 L2 命中率更重要。
```

### 1.3 Rasterization：两全其美

```
Rasterization（factor=4, grid=4×8）:

  将 grid 重映射为 (4×4, ceil(8/4)) = (16, 2)
  
  raster_tile(i, j, f=4):
    tile_x = i // 4       → M 方向
    tile_y = (i % 4) + j*4 → N 方向

  重映射后的 CTA 调度:
      j=0                        j=1
  i=0:  tile(0/4=0, 0%4+0*4=0)  tile(0/4=0, 0%4+1*4=4)  → (M=0,N=0) & (M=0,N=4)
  i=1:  tile(1/4=0, 1%4+0*4=1)  tile(1/4=0, 1%4+1*4=5)  → (M=0,N=1) & (M=0,N=5)
  i=2:  tile(2/4=0, 2%4+0*4=2)  tile(2/4=0, 2%4+1*4=6)  → (M=0,N=2) & (M=0,N=6)
  i=3:  tile(3/4=0, 3%4+0*4=3)  tile(3/4=0, 3%4+1*4=7)  → (M=0,N=3) & (M=0,N=7)
  i=4:  tile(4/4=1, 4%4+0*4=0)  ...                      → (M=1,N=0) & ...
  i=5:  tile(5/4=1, 5%4+0*4=1)  ...                      → (M=1,N=1) & ...
  ...

  效果（看前 4 个 CTA: i=0,1,2,3, j=0）:
    CTA0 → (M=0, N=0)   ← 需要 A[0..127, :]
    CTA1 → (M=0, N=1)   ← 需要 A[0..127, :]  （共享！）
    CTA2 → (M=0, N=2)   ← 需要 A[0..127, :]  （共享！）
    CTA3 → (M=0, N=3)   ← 需要 A[0..127, :]  （共享！）
    （连续 4 个 CTA 都使用 A 的同一块，L2 命中率极高！）
    
    CTA4 → (M=1, N=0)   ← 切换到 A[128..255, :]
    CTA5 → (M=1, N=1)   ← 同上（共享！）
    ...
```

**Rasterization 的本质**：将相邻的 N tile（分散在不同列）和相邻的 M tile 组成一个"矩形组"（factor × 1），让同一组内的所有 CTA 共享 A 矩阵的同一块数据。

---

## 第二部分：Rasterization 核心概念详解

### 2.1 `raster_tile(i, j, f)` —— 坐标重映射公式

```python
def raster_tile(self, i, j, f):
    """将 remap 后的 blockIdx 映射回原始 tile 坐标。"""
    new_i = i // f          # M 方向的 tile 编号
    new_j = (i % f) + j * f # N 方向的 tile 编号
    return (new_i, new_j)
```

**推导过程**：

```
原始 grid: M_tiles × N_tiles
  tile 编号: (m, n), m ∈ [0, M_tiles), n ∈ [0, N_tiles)

Rasterization 的目标:
  每 f 个 CTA 处理同一 M 行的 f 个连续 N tile（一个"矩形组"）
  矩形组数量: ceil(N_tiles / f)

Remap grid: (M_tiles * f) × ceil(N_tiles / f)
  blockIdx.x = i ∈ [0, M_tiles * f)
  blockIdx.y = j ∈ [0, ceil(N_tiles / f))

逆映射（remap → 原始）:
  组内偏移: k = i % f       → 当前 CTA 在组内的序号（0, 1, ..., f-1）
  组编号:   g = i // f      → 当前 CTA 所在的 M 行
  tile_x = g = i // f       → M 方向的 tile
  tile_y = k + j * f        → N 方向的 tile
           = (i % f) + j * f
```

**数值验证**（factor=4, M_tiles=4, N_tiles=8, remap_grid=(16, 2)）：

```
线性 CTA 编号 → (i, j) → tile(x, y):
  CTA 0:  (i=0,  j=0)  → (0//4=0, 0%4+0*4=0)  = (M=0, N=0) ✓
  CTA 1:  (i=1,  j=0)  → (1//4=0, 1%4+0*4=1)  = (M=0, N=1) ✓
  CTA 2:  (i=2,  j=0)  → (2//4=0, 2%4+0*4=2)  = (M=0, N=2) ✓
  CTA 3:  (i=3,  j=0)  → (3//4=0, 3%4+0*4=3)  = (M=0, N=3) ✓  ← 同一 M 行
  CTA 4:  (i=4,  j=0)  → (4//4=1, 4%4+0*4=0)  = (M=1, N=0)
  CTA 5:  (i=5,  j=0)  → (5//4=1, 5%4+0*4=1)  = (M=1, N=1)
  ...
  CTA 15: (i=15, j=0)  → (15//4=3, 15%4+0*4=3) = (M=3, N=3)
  CTA 16: (i=0,  j=1)  → (0//4=0, 0%4+1*4=4)  = (M=0, N=4) ✓
  CTA 17: (i=1,  j=1)  → (1//4=0, 1%4+1*4=5)  = (M=0, N=5) ✓
  CTA 18: (i=2,  j=1)  → (2//4=0, 2%4+1*4=6)  = (M=0, N=6) ✓
  CTA 19: (i=3,  j=1)  → (3//4=0, 3%4+1*4=7)  = (M=0, N=7) ✓  ← 同一 M 行

CTA 0-3 共享 A[0..127, :]（M=0 行）
CTA 4-7 共享 A[128..255, :]（M=1 行）
...
每组 4 个 CTA 都处理同一 M 行的 4 个连续 N tile ✓
```

### 2.2 Grid 重映射

```python
# V7（原始 grid）:
grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1
# grid_dim = (M_tiles, N_tiles, 1)
# 例: M=512, N=1024 → grid_dim = (4, 8, 1)

# V8（重映射后的 grid）:
raster_factor = ...   # 根据 N_tiles 计算
rasterization_remap_grid_dim = (
    cute.size(grid_dim[0]) * raster_factor,                         # M_tiles * f
    (cute.size(grid_dim[1]) + raster_factor - 1) // raster_factor, # ceil(N_tiles / f)
    1,
)
# 例: M_tiles=4, N_tiles=8, factor=4 → remap_grid = (4*4, ceil(8/4), 1) = (16, 2, 1)
```

**为什么 remap grid 可能大于原始 grid**：

```
N_tiles = 6, factor = 4:
  remap_grid[1] = ceil(6/4) = 2
  每个 j 值对应 4 个连续 N tile（j=0→N=0,1,2,3；j=1→N=4,5,6,7）
  但 N_tiles=6，所以 N=6 和 N=7 不存在（越界）
  
  对应的 i=2,3（j=1）:
    i=2, j=1: tile_y = 2%4 + 1*4 = 6  ← 越界！N=6 不存在
    i=3, j=1: tile_y = 3%4 + 1*4 = 7  ← 越界！N=7 不存在
  
  这些 CTA 是 "no-op CTA"（空操作 CTA），需要 Early Exit 处理。
```

### 2.3 `raster_factor` 的选择策略

```python
raster_factor = 1
grid_dim_n = cute.size(grid_dim[1])  # N_tiles 的数量
if grid_dim_n > 5:
    raster_factor = 8
elif grid_dim_n > 2:
    raster_factor = 4
elif grid_dim_n > 1:
    raster_factor = 2
# else: factor = 1（只有 1 个 N tile，无需重映射）
```

**选择准则**：

```
factor 越大的好处：
  每组 CTA 包含更多 N tile → 同一 M 行被更多 CTA 共享
  → A 矩阵的 L2 Cache 命中率越高

factor 越大的代价：
  remap_grid[1] = ceil(N_tiles / factor) 向上取整越多
  → 产生更多 no-op CTA（浪费 SM 资源）
  → no-op CTA 数量 = M_tiles * (remap_grid[1] * factor - N_tiles)

权衡原则：
  N_tiles 很大（>5）→ factor=8（每组 8 个 N tile，浪费少）
  N_tiles 适中（2-5）→ factor=4（每组 4 个 N tile）
  N_tiles=2 → factor=2
  N_tiles=1 → factor=1（无需分组）
```

**数值验证**（不同 factor 的 no-op 数量）：

```
N_tiles=6, factor=4:
  remap_grid[1] = ceil(6/4) = 2
  total remap = 2 * 4 = 8（"扩展"到 8 个 N tile）
  no-op 比例 = (8-6)/8 = 25%

N_tiles=6, factor=8:
  remap_grid[1] = ceil(6/8) = 1
  total remap = 1 * 8 = 8
  no-op 比例 = (8-6)/8 = 25%（相同）

N_tiles=10, factor=8:
  remap_grid[1] = ceil(10/8) = 2
  total remap = 2 * 8 = 16
  no-op 比例 = (16-10)/16 = 37.5%

所以 N_tiles 很大时，选更大的 factor 才有意义。
```

### 2.4 Early Exit —— 处理 no-op CTA

```python
# kernel 入口处的 Early Exit
grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN))
offset_tile_x, offset_tile_y = self.raster_tile(bidx, bidy, rasterization_factor)

if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
    pass  # no-op CTA：什么都不做，直接返回
else:
    # 正常 CTA：执行完整的 GEMM 计算（V7 的全部逻辑）
    tiler_coord = (offset_tile_x, offset_tile_y, None)
    ...
```

**Early Exit 的必要性**：

```
没有 Early Exit 的后果:
  一个 no-op CTA（如 tile_y=7 但 N_tiles=6）进入正常计算路径
  → gC = local_tile(..., coord=(tile_x, 7, None)) → 访问 mC[N_tile=7] → 越界！
  → 写入 GMEM 时可能踩踏相邻内存 → 结果错误或程序崩溃

Early Exit 的开销:
  no-op CTA 只执行 raster_tile 计算（几条整数运算）和一次条件判断
  然后立即 return，占用极少 SM 时间
  SM 可以很快调度下一个真正的 CTA
```

---

## 第三部分：代码变化详解 —— V7 vs V8

### 3.1 新增方法 `raster_tile()`

```python
# V8 新增（仅 3 行核心逻辑）
def raster_tile(self, i, j, f):
    new_i = i // f
    new_j = (i % f) + (j * f)
    return (new_i, new_j)
```

这是一个纯 Python 方法，在 `__call__`（host 端）和 `kernel`（GPU 端）中都会被调用。CuTe DSL 的 JIT 编译会将 kernel 内的调用内联为整数运算。

### 3.2 `__call__` 中的变化

```python
# V7 的 grid 配置（2 行）:
grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1
self.kernel(...).launch(grid=grid_dim, ...)

# V8 的 grid 配置（替换为 ~10 行）:
grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1

# ★ 新增: raster_factor 计算
raster_factor = 1
grid_dim_n = cute.size(grid_dim[1])
if grid_dim_n > 5:
    raster_factor = 8
elif grid_dim_n > 2:
    raster_factor = 4
elif grid_dim_n > 1:
    raster_factor = 2

# ★ 新增: 重映射 grid
rasterization_remap_grid_dim = (
    cute.size(grid_dim[0]) * raster_factor,
    (cute.size(grid_dim[1]) + raster_factor - 1) // raster_factor,
    1,
)

# ★ 改变: launch 时使用 remap grid，传入 raster_factor
self.kernel(..., raster_factor).launch(
    grid=rasterization_remap_grid_dim,   # ← 使用 remap grid
    ...
)
```

### 3.3 kernel 签名的变化

```python
# V7 kernel 签名:
def kernel(self, mA, mB, mC, sA_layout, sB_layout, sC_layout,
           tiled_copy_A, tiled_copy_B, tiled_copy_C, tiled_mma):

# V8 kernel 签名（新增最后一个参数）:
def kernel(self, mA, mB, mC, sA_layout, sB_layout, sC_layout,
           tiled_copy_A, tiled_copy_B, tiled_copy_C, tiled_mma,
           rasterization_factor: cutlass.Int32):   # ← 新增
```

`rasterization_factor` 是运行时传入的整数参数（`cutlass.Int32`），由 JIT 编译时作为 kernel 参数传递，在 kernel 内部作为整数常量使用。

### 3.4 kernel 入口的变化（★ 核心 ★）

```python
# V7 kernel 入口:
tidx, _, _ = cute.arch.thread_idx()
bidx, bidy, _ = cute.arch.block_idx()
tiler_coord = (bidx, bidy, None)   # 直接使用 blockIdx

# V8 kernel 入口（完整差异）:
tidx, _, _ = cute.arch.thread_idx()
bidx, bidy, _ = cute.arch.block_idx()

# ★ 新增: 重映射坐标
grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN))
offset_tile_x, offset_tile_y = self.raster_tile(bidx, bidy, rasterization_factor)

# ★ 新增: Early Exit
if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
    pass   # no-op CTA，直接返回
else:
    # ★ 新增: 缩进到 else 分支
    tiler_coord = (offset_tile_x, offset_tile_y, None)  # 使用映射后的坐标
    
    # 以下是 V7 的全部逻辑（完全不变，仅缩进层级增加一级）
    ...
```

**改动总结**：除了这 5 行新代码（raster_tile 调用 + Early Exit + tiler_coord 修改），kernel 的**所有计算逻辑**与 V7 完全相同，仅整体缩进到 `else` 分支内。

### 3.5 完整差异对照

```
文件对比 V7 vs V8:

位置               | V7               | V8
-------------------|------------------|----------------------------------
类名               | TensorOpGemmV7   | TensorOpGemmV8
新增方法           | 无               | raster_tile(i, j, f)
__call__ grid      | 原始 grid        | remap_grid
__call__ 传参      | 无 raster_factor | 传入 raster_factor
kernel 签名        | 无额外参数       | + rasterization_factor: Int32
kernel 入口        | bidx/bidy 直用   | raster_tile 重映射 + Early Exit
kernel tiler_coord | (bidx, bidy, None)| (offset_tile_x, offset_tile_y, None)
kernel 主体        | 顶层缩进         | else 分支缩进（+1 级）
kernel 计算逻辑    | Step 1-13        | Step 1-13（完全不变）

代码行数变化: +约 20 行
```

---

## 第四部分：完整的 V8 执行流程

### 4.1 Host 端（`__call__`）

```
1. 计算各种布局（sA/sB/sC layout, tiled_copy_A/B/C, tiled_mma）
   → 与 V7 完全相同

2. 计算原始 grid_dim = (M_tiles, N_tiles, 1)
   例: M=512, N=1024, bM=bN=128 → grid_dim = (4, 8, 1)

3. 计算 raster_factor（根据 N_tiles=8）
   8 > 5 → raster_factor = 8
   
   （注意：N_tiles=8 时 factor 选 8，每组正好覆盖全部 8 个 N tile）

4. 计算 remap_grid = (4*8, ceil(8/8), 1) = (32, 1, 1)
   
5. 启动: grid=(32, 1, 1), block=(128, 1, 1), raster_factor=8
   → 共 32 个 CTA
```

### 4.2 GPU 端（kernel）

```
每个 CTA（共 32 个）:

  读取 bidx ∈ [0, 32), bidy = 0

  raster_tile(bidx, 0, 8):
    tile_x = bidx // 8
    tile_y = bidx % 8

  映射结果:
    CTA 0:  (0, 0) → tile(M=0, N=0)
    CTA 1:  (0, 1) → tile(M=0, N=1)
    ...
    CTA 7:  (0, 7) → tile(M=0, N=7)
    CTA 8:  (1, 0) → tile(M=1, N=0)
    ...
    CTA 31: (3, 7) → tile(M=3, N=7)

  Early Exit 检查: grid_dim=(4, 8)
    tile_x < 4 且 tile_y < 8 → 所有 CTA 都有效，无 no-op
    （因为 remap_grid=(32, 1) 恰好等于原始 grid 的 CTA 总数 32）

  对于每个有效 CTA:
    tiler_coord = (tile_x, tile_y, None)
    执行 V7 的全部 Step 1-13 计算
```

**关键观察**：

```
GPU 的实际调度（假设 8 个 SM 同时并发）:

波次 1 (CTA 0-7):  所有 CTA 处理 M=0 行的 N=0,1,...,7
                   全部需要 A[0..127, :]！
                   → L2 Cache 命中率极高

波次 2 (CTA 8-15): 所有 CTA 处理 M=1 行的 N=0,1,...,7
                   全部需要 A[128..255, :]
                   → 波次1 中 A[0..127, :] 已经加载完毕，
                     新数据 A[128..255, :] 在 L2 中有机会
                     被多次命中

对比默认调度（grid=(4, 8)，按行遍历）:
  波次1 同样 CTA 0-7 → M=0 行的所有 N tile → 也是 A[0..127, :]
  
  效果相同？不完全对：
  V8 的优化对 SM 数量少于 N_tiles 的情况更明显：
    SM 数=4 时，默认按线性调度可能将 M 不同行的 CTA 分配到同一波次
    Rasterization 确保相邻 CTA 一定属于同一 M 行
    即使在 SM 数 < factor 的情况下，也能保证一定程度的 A 复用
```

---

## 第五部分：整体架构 —— V1 到 V8 的完整优化栈

至此，V8 完成了从 V1 到完整版的所有优化。让我们回顾整个优化栈：

```
V1: 基础 Tensor Core GEMM
  ├── MMA 指令: m16n8k16（Tensor Core）
  ├── Tiled MMA: 4 warps (2×2×1 atom layout)
  ├── SMEM: 简单 column-major 布局（无 swizzle）
  ├── 同步 copy: CopyUniversalOp（阻塞）
  └── 直接寄存器到 SMEM 的 autovec_copy

V2: Swizzle SMEM 布局（消除 bank conflict）
  └── _make_smem_layout_A/B: make_swizzle + make_composed_layout

V3: ldmatrix（高效 SMEM→Reg 传输）
  └── LdMatrix8x8x16bOp + make_tiled_copy_A/B + retile

V4: cp.async（异步 GMEM→SMEM）
  └── CopyG2SOp + cp_async_commit_group + cp_async_wait_group(0)

V5: 3 阶段 SMEM 流水线（重叠计算和内存加载）
  └── num_stages=3, 3D SMEM 布局, Prologue/Mainloop/Drain 结构

V6: 寄存器流水线 + 指令交错（隐藏 SMEM→Reg 延迟）
  └── 寄存器预取, "Load Next, Compute Current", cp.async A + GEMM + cp.async B

V7: 谓词系统 + SMEM Epilogue（支持任意矩阵尺寸）
  └── residual_k, identity tensor, tApA/tBpB/tCpC, SMEM 中转写回

V8: Threadblock Rasterization（提升 L2 Cache 命中率）
  └── raster_tile(), raster_factor, remap_grid, Early Exit
```

**与原版 `tensorop_gemm.py` 的最终对比**：

| 特性 | V8 | 原版 |
|------|----|------|
| Tensor Core MMA (m16n8k16) | ✓ | ✓ |
| Swizzle SMEM 布局 | ✓ | ✓ |
| ldmatrix (SMEM→Reg) | ✓ | ✓ |
| cp.async (GMEM→SMEM) | ✓ | ✓ |
| 3-stage SMEM 流水线 | ✓ | ✓ |
| 寄存器流水线 + 指令交错 | ✓ | ✓ |
| residual_k + 谓词系统 | ✓ | ✓ |
| SMEM Epilogue（带谓词写 C）| ✓ | ✓ |
| Threadblock Rasterization | ✓ | ✓ |
| Batch 维度 (L > 1) | ✗ | ✓ |
| 可配置 major mode（行/列）| ✗ | ✓ |
| epilogue_op（激活函数等）| ✗ | ✓ |
| mark_layout_dynamic | ✗ | ✓ |

核心计算逻辑 **100% 一致**，差异仅在参数化和泛型支持上。

---

## 第六部分：完整数据流（V8 = V7 + 调度优化）

```
Host 端（__call__）:
  原始 grid = (M_tiles, N_tiles, 1)
  raster_factor = f（自适应选择）
  remap_grid = (M_tiles*f, ceil(N_tiles/f), 1)
  launch kernel with remap_grid

  ┌─────────────────────────────────────────┐
  │  GPU 端（kernel，每个 CTA）              │
  │                                         │
  │  bidx, bidy                             │
  │    ↓ raster_tile(bidx, bidy, factor)    │
  │  (offset_tile_x, offset_tile_y)         │
  │    ↓ Early Exit 检查                    │
  │  if 越界: pass（return）                │
  │  else:                                  │
  │    tiler_coord = (tile_x, tile_y, None) │
  │    ↓                                    │
  │  [V7 的全部逻辑]                        │
  │  Step 1:  CTA 切分 (local_tile)         │
  │  Step 2:  residual_k + domain_offset    │
  │  Step 3:  Identity tensor               │
  │  Step 4:  SMEM 分配（sA, sB, sC 复用） │
  │  Step 5:  GMEM/坐标分区                 │
  │  Step 6:  谓词张量设置（tApA, tBpB）    │
  │  Step 7:  SMEM 填零                     │
  │  Step 8:  Prologue（带谓词 cp.async）   │
  │  Step 9:  MMA 分区 + ldmatrix 设置      │
  │  Step 10: 寄存器预取                    │
  │  Step 11: Mainloop（双层流水线）        │
  │  Step 12: Drain                         │
  │  Step 13: Epilogue（SMEM 中转写 C）     │
  └─────────────────────────────────────────┘

调度效果（factor=4, 4 SM 并发）:
  同一波次的 CTA 属于同一 M 行 → 共享 A 矩阵列块
  → A 数据在 L2 Cache 中被多次命中 → 减少 DRAM 带宽压力
```

---

## 第七部分：性能分析

### 7.1 Rasterization 的性能收益场景

```
最受益的场景:
  1. 矩阵较大（N_tiles >> SM 数）
     → 大量 CTA 需要调度，调度顺序对 L2 影响显著
  
  2. A 矩阵较大（大 M）
     → A 不能完整放入 L2，每次重加载代价高
  
  3. K 较大（计算密集）
     → 每个 CTA 对 A 的重复访问次数多，L2 命中的累积效应大

几乎无收益的场景:
  1. 矩阵很小（全部数据都在 L2 中）
  2. N_tiles = 1（只有一列，factor=1，等同于不 rasterize）
  3. SM 数量非常少（波次间无并发，调度顺序影响不大）
```

### 7.2 实际性能影响估计

```
理论分析（假设 factor=4, M_tiles=4, N_tiles=8, 8 SM）:

  默认调度:
    CTA 0-7（波次1）：处理 M=0 行全部 N tile
    CTA 8-15（波次2）：处理 M=1 行全部 N tile
    → 每波次的 A 数据相同，同一波次内 L2 命中率本来就高
    → 默认调度在 SM 数量 ≥ N_tiles 时已经"自然 rasterize"了

  Rasterization 的额外价值（SM 数量 < N_tiles 时）:
    假设 SM=2:
      默认（线性）: CTA 0(M=0,N=0), CTA 1(M=0,N=1) → 同 M 行，A 相同 ✓
      
    假设 SM=2，但 GPU 以波列为单位调度（某些情况）:
      如果 CTA 0(M=0,N=0) 和 CTA 1(M=0,N=1) 不并发 → A 数据不共享
      Rasterization 通过重映射保证了并发 CTA 的 A 复用性

  在 A100/H100 上的实测（大矩阵）:
    Rasterization 可带来 5-15% 的性能提升（取决于矩阵大小和 SM 数量）
```

### 7.3 代码开销

```
额外开销（每个 CTA 执行一次）:
  raster_tile 计算: 2 次整数除法 + 1 次取模 + 1 次乘法 = ~4 整数指令
  Early Exit 检查: 2 次比较 + 1 次条件跳转 = ~3 指令
  grid_dim 计算: cute.ceil_div = ~2 指令

  总计: ~9 整数指令，在 kernel 开头执行一次
  相对于整个 GEMM 计算（数千条 FP16/FP32 指令），开销可忽略不计。
```

---

## 第八部分：与 V1-V7 的全面对比

### 8.1 各版本变化摘要

| 版本 | 核心优化 | 改动范围 | 性能影响 |
|------|---------|---------|---------|
| V1 | 基础 Tensor Core GEMM | 全新实现 | 基准 |
| V2 | Swizzle SMEM（消除 bank conflict） | `_make_smem_layout_A/B` | ~~bank conflict，+10-20% |
| V3 | ldmatrix（专用 SMEM→Reg）| kernel Step 9 + retile | ~~SMEM load 延迟，+5-10% |
| V4 | cp.async（异步 GMEM→SMEM）| `__call__` atom，kernel mainloop | 使异步成为可能 |
| V5 | 3-stage SMEM 流水线 | `__init__`，SMEM 布局，kernel 结构 | ~~GMEM→SMEM 延迟，+20-30% |
| V6 | 寄存器流水线 + 指令交错 | kernel mainloop 重构 | ~~SMEM→Reg 延迟，+5-10% |
| V7 | 谓词 + SMEM Epilogue | kernel 大幅扩充（Step 2-3, 6-8, 13）| 支持任意尺寸（功能扩展）|
| V8 | Threadblock Rasterization | `raster_tile` + `__call__` 5 行 + kernel 5 行 | L2 命中率，+5-15% |

### 8.2 代码行数演进

```
V1: ~200 行（核心 kernel）
V2: ~220 行（+20: smem layout 方法）
V3: ~240 行（+20: ldmatrix setup + retile）
V4: ~260 行（+20: cp.async atom + 同步调用）
V5: ~300 行（+40: 3-stage prologue/mainloop/drain 结构）
V6: ~350 行（+50: 寄存器预取 + 重组 mainloop）
V7: ~450 行（+100: 谓词系统 + SMEM epilogue）
V8: ~470 行（+20: rasterization）
原版: ~700 行（+batch, +多 major mode, +epilogue_op 等扩展）
```

---

## 第九部分：常见疑问

### Q1: V8 的 Rasterization 和 V7 的谓词系统，哪个更重要？

两者解决不同的问题：

```
谓词系统（V7）:
  解决: 矩阵尺寸不对齐时的越界问题
  性质: 功能性（没有它就不能处理任意尺寸）
  影响: 必须的正确性保证

Rasterization（V8）:
  解决: 大矩阵的 L2 Cache 效率问题
  性质: 性能优化（没有它仍然正确，只是慢一些）
  影响: 可选的性能提升（5-15%）
```

### Q2: 为什么 `raster_tile` 同时在 host 和 device 端调用？

```python
# host 端调用（在 __call__ 的 grid 配置中不直接调用，但公式等价）
# device 端调用（在 kernel 入口）:
offset_tile_x, offset_tile_y = self.raster_tile(bidx, bidy, rasterization_factor)
```

`raster_tile` 是 Python 方法，但 `kernel` 被 `@cute.kernel` 装饰器编译为 GPU 代码。CuTe DSL 的 JIT 编译器会将 kernel 内对 `raster_tile` 的调用内联为 PTX 整数运算（`div.u32`, `rem.u32`, `mad.lo.u32`）。这就是为什么 `raster_tile` 使用普通 Python 算术（`//`, `%`, `+`, `*`）而不是 CUDA intrinsics。

### Q3: Early Exit 中的 `pass` 是什么意思？

在 CuTe DSL（Python 语法）中，`if condition: pass` 表示条件成立时什么都不做。对于 `@cute.kernel`，如果没有 `else` 分支，函数直接 `return`。这等价于：

```python
if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
    return  # GPU kernel 直接退出（所有线程返回）
# 实际代码用 pass + else 是因为 CuTe DSL 要求 if/else 结构
```

### Q4: no-op CTA 会影响 GPU 占用率（occupancy）吗？

```
no-op CTA 的执行时间极短（~10 条指令）:
  - GPU 调度它时，会立即完成并释放 SM 资源
  - 对整体执行时间的影响取决于 no-op 比例

当 no-op 比例高时（如 N_tiles=3, factor=4, no-op 比例=25%）:
  25% 的 SM 时间"浪费"在 no-op 上
  但 no-op 执行极快，实际浪费很少（< 0.1% 总时间）

比较：
  增加 raster_factor → 更多 no-op CTA（<< 0.1% 开销）
                     → 更好的 A 复用（+5-15% 吞吐）
  权衡显然倾向于使用更大的 factor（直到 no-op 数量不合理为止）
```

### Q5: 为什么在 kernel 里重新计算 `grid_dim`，而不是直接传入？

```python
# kernel 入口:
grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN))
```

`cute.ceil_div` 是编译期操作，`mC.shape` 在 JIT 编译时已知（因为 `mC: cute.Tensor` 的 shape 在调用时确定）。在 kernel 内重新计算可以避免传递额外的参数，且编译器会将其优化为常量。这是 CuTe DSL 的常见模式：**在 kernel 内重新推导编译期已知的量，而不是通过参数传递**。

### Q6: rasterization 对 B 矩阵的 L2 命中率有影响吗？

```
B 矩阵分析:
  每个 tile(m, n) 需要 B 的第 n 个 N 块（B_tile_n）
  
  默认调度（CTA 0-7: M=0 行的 N=0..7）:
    每个 CTA 需要不同的 B tile → B 矩阵无复用
  
  Rasterization（CTA 0-3: M=0, N=0..3）:
    每个 CTA 仍然需要不同的 B tile → B 矩阵无复用（与默认相同）
  
  结论: Rasterization 对 B 的 L2 命中率没有改善（B 矩阵在 tile 间本就无复用）
       优化效果完全针对 A 矩阵。

如果要优化 B 的复用，需要反向 rasterization（让连续 CTA 处理同一 N 列的不同 M 行）
→ 但这与优化 A 矛盾，通常选择优化 A（因为 GEMM 中 A 的数据量通常更大）。
```

---

## 第十部分：学习检验

学完 V8 后，你应该能回答：

1. **Rasterization 的动机**：默认 GPU 调度在什么情况下导致 A 矩阵的 L2 Cache 命中率低？Rasterization 如何解决这个问题？

2. **`raster_tile` 公式**：当 factor=4, blockIdx.x=5, blockIdx.y=1 时，映射后的 tile 坐标是什么？

3. **Grid 重映射**：M_tiles=6, N_tiles=7, factor=4 时，remap_grid 是多少？会产生多少 no-op CTA？

4. **Early Exit 的必要性**：如果去掉 Early Exit，no-op CTA 会执行哪个步骤的代码？可能导致什么后果？

5. **raster_factor 的选择**：当 N_tiles=3 时，选 factor=4 会产生多少 no-op？选 factor=2 呢？哪个更合理？

6. **代码变化最小化**：V8 相比 V7 改动了多少行代码？这种改动风格有什么启示？

7. **与 V7 的差异**：V8 的 kernel 里，`tiler_coord` 的来源与 V7 有什么不同？为什么必须用 `offset_tile_x/y` 而不是直接用 `bidx/bidy`？

8. **性能收益条件**：Rasterization 在什么情况下收益最大？在什么情况下几乎没有收益？

9. **对称性思考**：Rasterization 只优化了 A 矩阵的 L2 命中率，能否设计一种映射同时优化 B 矩阵？为什么通常不这么做？

10. **完整优化栈**：从 V1 到 V8，每一步优化分别解决了什么瓶颈？哪一步带来的性能提升最显著？哪一步代码改动最大？
