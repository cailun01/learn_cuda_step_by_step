# TensorOp GEMM V7 完全指南：谓词系统 + 边界处理 —— 支持任意矩阵尺寸

> 本文基于 `tensorop_gemm_v7.py` —— 在 V6 的全部优化基础上，加入**谓词系统**（predication）和 **SMEM Epilogue**，使 kernel 能处理任意矩阵尺寸（M、N 为 8 的倍数，K ≥ 1）。
>
> **阅读前提**：已理解 V1-V6，尤其是 V6 的双层流水线和指令交错结构（`__call__` 和 kernel 的大部分结构与 V6 相同）。

---

## 第零部分：V7 的变化是什么？

V7 相比 V6，解决了一个核心问题：**矩阵尺寸必须是 tile 大小整倍数的限制**。

```
V6 的约束:
  M 必须是 128 的倍数
  N 必须是 128 的倍数
  K 必须是 64 的倍数

V7 的约束（大幅放宽）:
  M 必须是 8 的倍数（16 字节对齐即可）
  N 必须是 8 的倍数
  K >= 1（任意正整数）
```

为了支持任意尺寸，V7 引入了以下新机制：

| 新增内容 | 解决什么问题 |
|---------|------------|
| `residual_k` + `domain_offset` | K 不是 bK 整倍数时，避免 mainloop 中的 K 边界分支 |
| `make_identity_tensor` + `domain_offset` | 追踪每个数据元素在原始矩阵中的坐标 |
| 谓词张量 `tApA`, `tBpB`, `tCpC` | 记录 M/N 维度的越界情况 |
| `cute.make_rmem_tensor` | 在寄存器中分配谓词布尔张量 |
| `tAsA.fill(0)` + `pred=` 参数 | 越界位置不拷贝，保持 0 不影响计算 |
| `sC_layout` + SMEM Epilogue | 经 SMEM 中转后带谓词写回 C，支持 M/N 边界 |
| `sC = recast_ptr(sA, c_dtype)` | sC 复用 sA 的 SMEM 空间，不增加内存用量 |
| `tiled_copy_C` | Epilogue 阶段 SMEM→GMEM 的 tiled copy |
| `cute.elem_less` | 编译期/运行期坐标比较 |
| `cute.autovec_copy` | 通用向量化拷贝（用于 Epilogue 的 SMEM 中转）|

**没有改动的部分**（与 V6 完全相同）：
- `__init__`
- `_make_smem_layout_A/B`
- `__call__` 中的 cp.async atom、tiled_copy_A/B、tiled_mma、grid 配置
- kernel 的 Step 1（CTA 切分）
- kernel 的 Step 4-5（SMEM 分配、GMEM 分区）的基本结构
- Step 9（MMA 分区 + ldmatrix retile）
- Step 10（寄存器预取）
- **Step 11（Mainloop）结构与 V6 完全相同**，仅 cp.async 调用处新增 `pred=`
- Step 12（Drain）

---

## 第一部分：为什么需要谓词系统？—— V6 的越界问题

### 1.1 V6 的越界假设

V6 要求矩阵尺寸必须是 tile 大小的整倍数，因为 `local_tile` 和 `partition` 操作都假设数据是完整的：

```
V6 的隐式假设（以 M=256, bM=128 为例）:
  gA 形状: (128, 32, k_count)
  所有 128 个 M 维元素都存在于 GMEM 中

如果 M=112（不是 128 的倍数）:
  gA 仍然被声明为 (128, 32, k_count)
  但实际上只有 112 行有效数据
  → cp.async 会读取 GMEM[112..127] → 越界读取 → 未定义行为！
  → cute.copy 写 GMEM C[112..127] → 越界写入 → 内存踩踏！
```

### 1.2 谓词系统的解决思路

谓词系统的核心思想：**不阻止生成越界地址，而是在执行时跳过越界操作**。

```
谓词系统的工作流程:

  Step 1: 创建坐标张量（identity tensor）
    追踪每个数据元素对应原始矩阵中的 (M, K) 坐标

  Step 2: 建立谓词张量
    pred[m, k] = (m < M_actual) and (k valid)
    布尔值存入寄存器级张量

  Step 3: 执行 cp.async 时附带谓词
    cute.copy(..., pred=tApA)
    → pred[m]=True: 正常拷贝
    → pred[m]=False: 跳过（SMEM 不被写入，保持 0）

  Step 4: SMEM 预填 0
    越界位置保持 0
    0 × 任意值 = 0 → 不影响 GEMM 结果
```

---

## 第二部分：核心概念详解

### 2.1 residual_k 技巧 —— 让第一个 tile 处理 K 残差

#### 问题背景

当 K 不是 bK（=32）的倍数时，需要处理"残余"的 K 元素。

**常规做法（最后一个 tile 处理残余）**：

```
常规做法 (K=40, bK=32):
  k_tile_count = ceil(40/32) = 2
  Tile 0: K=[0, 31]   ← 完整（32 元素）
  Tile 1: K=[32, 39]  ← 不完整（8 元素）
  
  mainloop 中需要判断: if k_tile == last_tile: 只取 8 个元素
  → mainloop 有运行时分支 → 影响流水线
```

**residual_k 做法（第一个 tile 处理残余）**：

```
residual_k 做法 (K=40, bK=32):
  k_tile_count = ceil(40/32) = 2
  residual_k = K - bK * k_tile_count = 40 - 32*2 = -24
  
  将 gA 的 K 维度向负方向偏移 24:
  Tile 0: K=[-24, 7]  ← 前 24 个位置"越界"（无效），后 8 个有效
  Tile 1: K=[8,  39]  ← 完整（32 元素）
  
  Tile 0 只在 prologue 中处理（循环外，用 K 谓词跳过无效位置）
  mainloop 处理 Tile 1+：全部完整，无需 K 方向分支！
```

**妙处总结**：
- 把不完整的 tile 放在最前面，在 prologue（循环外）用 per-K 谓词处理
- mainloop 中所有 tile 都是完整的（K 方向全有效），无需任何 K 边界判断
- mainloop 只需要 M/N 谓词，结构与 V6 保持最大相似性

#### 代码实现

```python
# 计算 residual_k（通常为负数或 0）
residual_k = cute.size(mA, mode=[1]) - cutlass.Int32(self.bK) * cute.size(gA, mode=[2])
# cute.size(mA, mode=[1]) = K（实际大小）
# cutlass.Int32(self.bK) * cute.size(gA, mode=[2]) = bK * k_tile_count（总覆盖量）
# residual_k = K - bK*ceil(K/bK) ≤ 0

# 偏移 gA 和 gB 的 K 维度访问域
gA = cute.domain_offset((0, residual_k, 0), gA)
gB = cute.domain_offset((0, residual_k, 0), gB)
# 偏移后，gA[m, k, tile] 的实际 K 坐标变为 k + residual_k
# 当 tile=0 时，前 |residual_k| 个 K 坐标为负数（越界）

# 保持 16 字节对齐声明
gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
```

#### 数值验证（K=40, bK=32）

```
k_tile_count = ceil(40/32) = 2
residual_k = 40 - 32*2 = -24

偏移后：
  Tile 0, k_block=0:
    K 坐标范围 = [0 + (-24), 15 + (-24)] = [-24, -9]  ← 全部无效（< 0）
  Tile 0, k_block=1:
    K 坐标范围 = [16 + (-24), 31 + (-24)] = [-8, 7]   ← -8~-1 无效，0~7 有效
  Tile 1: K 坐标范围 = [32+(-24), 63+(-24)] = [8, 39]  ← 全部有效

有效数据: 8 + 32 = 40 = K ✓

如果 K=64（整除）:
  residual_k = 64 - 32*2 = 0
  偏移量为 0，没有任何越界，等同于 V6
```

### 2.2 Identity Tensor（坐标张量）

#### 概念

`cute.make_identity_tensor(shape)` 创建一个"虚拟"张量，其元素值等于自身的坐标：

```
mcA = make_identity_tensor((M, K))  # mA 的形状

mcA[m, k] = (m, k)  ← 元素值就是坐标本身

例如:
  mcA[0, 0] = (0, 0)
  mcA[5, 3] = (5, 3)
  mcA[127, 31] = (127, 31)
```

#### 用途

对 identity tensor 执行与数据张量完全相同的操作（`local_tile` + `domain_offset`），得到坐标张量 `cA`。`cA` 中每个元素记录了对应 `gA` 元素在原始矩阵中的坐标：

```python
mcA = cute.make_identity_tensor(mA.layout.shape)
cA = cute.local_tile(mcA, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1))
cA = cute.domain_offset((0, residual_k, 0), cA)

# 结果:
# cA[m, k, tile][0] = 该元素的 M 坐标（相对原始矩阵）
# cA[m, k, tile][1] = 该元素的 K 坐标（偏移后，可能为负）
```

偏移后，越界的 K 坐标变为负数（被"毒化"）：
- `cA[m, k, 0][1] < 0`：该 K 位置越界 → 需要跳过
- `cA[m, k, 0][1] >= 0` 且 `cA[m, k, 0][0] < M`：完全有效

对坐标张量执行 `partition_S` 得到 `tAcA`（和 `tAgA` 形状相同），用于在建立谓词时查询每个数据元素的坐标。

### 2.3 谓词张量（Predicate Tensor）—— 外积式策略

#### 为什么用"外积式"？

谓词的二维结构（M 维 × K 维）可以分解：

```
谓词矩阵 pred[m, k]:

        k0   k1   k2   k3   ← K 维度
  m0  [ T  |  T  |  T  |  T  ]  ← M 有效行
  m1  [ T  |  T  |  T  |  T  ]
  m2  [ T  |  T  |  T  |  T  ]
  m3  [ F  |  F  |  F  |  F  ]  ← M 越界行（m3 >= M_actual）
  
  K 维特性: 同一行的 K 谓词相同（都是 T 或都是 F）
            → M 谓词对所有 K 位置一样
            → 存一份，K 维度 stride=0 共享

  K 残差（仅 Tile 0 的特殊列）:
        k0   k1   ← 仅 Tile 0
  m0  [ F  |  T  ]  ← k0 K 坐标 < 0（无效），k1 K 坐标 ≥ 0（有效）
  ...
  
  K 谓词在不同行相同（同一 K 列的谓词值一样）
  → K 谓词在 prologue 第一个 stage 用 if/else 处理（逐 CPY_K 判断）
```

**外积式策略**：

| 维度 | 谓词方式 | 原因 |
|------|---------|------|
| M/N | 存入谓词张量（布尔数组），stride_K=0 共享 | 对所有 K 位置相同，一次设置重复使用 |
| K | if/else 分支（仅 Prologue 第一个 stage）| 只在 Tile 0 需要检查，其余 tile K 全有效 |

#### 谓词张量的形状与构建

```python
tApA = cute.make_rmem_tensor(
    cute.make_layout(
        (
            tAgA.shape[0][1],               # rest_v: copy atom 的子元素数
            cute.size(tAgA, mode=[1]),       # CPY_M:  M 方向分区数
            cute.size(tAgA, mode=[2]),       # CPY_K:  K 方向分区数
        ),
        stride=(cute.size(tAgA, mode=[1]),  # rest_v 方向步长
                1,                          # CPY_M 方向步长
                0),                         # CPY_K 方向步长 = 0 ← 所有 K 共享同一谓词
    ),
    cutlass.Boolean,
)
```

**关键**：`stride=(CPY_M, 1, 0)` 中 K 方向的 stride=0 意味着 `tApA[rv, m, k0] == tApA[rv, m, k1]`，即所有 K 位置共享相同的 M 谓词值。这样只需要存储 `rest_v × CPY_M` 个布尔值，大大节省寄存器。

**谓词设置**（一次设置，在整个 kernel 生命周期内有效）：

```python
# 设置 A 的 M 谓词
for rest_v in range(tApA.shape[0]):
    for m in range(tApA.shape[1]):
        tApA[rest_v, m, 0] = cute.elem_less(
            tAcA[(0, rest_v), m, 0, 0][0],  # 该元素的 M 坐标
            mA.shape[0]                      # M_actual
        )
        # True:  M 坐标 < M_actual → 有效
        # False: M 坐标 >= M_actual → 越界，cp.async 跳过

# 设置 B 的 N 谓词（类似）
for rest_v in range(tBpB.shape[0]):
    for n in range(tBpB.shape[1]):
        tBpB[rest_v, n, 0] = cute.elem_less(
            tBcB[(0, rest_v), n, 0, 0][0],
            mB.shape[0]
        )
```

### 2.4 SMEM 预填零

```python
tAsA.fill(0)   # 将 sA 的全部 SMEM 区域填为 0
tBsB.fill(0)
cute.arch.sync_threads()
```

**必要性**：

```
带谓词的 cp.async 行为:
  pred=True  → 正常写入 SMEM，数据从 GMEM 拷贝
  pred=False → 跳过，SMEM 对应位置的值不被修改

如果 SMEM 没有预填零:
  越界位置的 SMEM 值是未定义的（随机垃圾）
  GEMM 计算: C += A_smem[越界位置] × B_smem[...] → 加入了随机值 → 结果错误！

预填零后:
  越界位置的 SMEM 值 = 0
  GEMM 计算: C += 0 × anything = 0 → 不影响结果 ✓
```

预填零只需执行一次，因为：
- Swizzle 布局保证同一物理地址在不同 stage 间不冲突
- 被谓词跳过的位置在整个 kernel 生命周期内不会被 cp.async 覆盖

### 2.5 Prologue 的谓词逻辑（两阶段处理）

Prologue 预取两个 stage，但谓词处理方式不同：

#### 第一个 stage（处理 K 残差）

```python
# 逐 CPY_K 检查 K 坐标
for k in range(tApA.shape[2]):    # 遍历所有 CPY_K
    # 检查该 CPY_K 对应的 K 坐标是否有效（> -1，即 ≥ 0）
    if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, 0][1]):
        # K 坐标 >= 0（有效 K 位置）→ 拷贝（但 M 方向仍需谓词）
        cute.copy(
            tiled_copy_A,
            tAgA[None, None, k, k_tile_index],
            tAsA[None, None, k, 0],
            pred=tApA[None, None, k],   # M 谓词
        )
    # else: K 坐标 < 0（residual_k 导致的越界）→ 整个 CPY_K 跳过
    # SMEM 对应位置保持 0（已预填）
```

**这是 residual_k 的核心**：
- 每个 CPY_K 对应 SMEM 的一列（沿 K 方向的一组元素）
- 通过逐列检查 K 坐标，精确跳过越界的 K 列
- 有效的 K 列仍然带 M 谓词执行（处理 M 不对齐）

#### 后续 stage（正常谓词）

```python
for k_tile in range(1, num_smem_stages - 1):   # stage 1（仅此一个，因为 num_stages-1=2）
    if k_tile == k_tile_count:
        # 如果 tile 数不足（K 非常小），清空谓词以跳过 cp.async
        tApA.fill(0)
        tBpB.fill(0)
    cute.copy(
        tiled_copy_A,
        tAgA[None, None, None, k_tile_index],
        tAsA[None, None, None, k_tile],
        pred=tApA,    # 整体 M 谓词（K 方向 stride=0，自动广播）
    )
    ...
```

后续 stage 的 K 坐标全部有效（因为 residual_k 只影响 Tile 0），只需 M/N 谓词。

### 2.6 SMEM Epilogue —— 带谓词的 C 矩阵写回

#### 为什么需要 SMEM 中转？

```
V6 的直接写回:
  tCrD (FP16 寄存器, MMA 布局) → cute.copy(atom_out, tCrD, tCgC)
  
  问题 1: MMA 的寄存器布局（按 warp 划分）与 GMEM 的连续布局（按行）不匹配
           → 非合并写入（memory access 效率低）
  
  问题 2: 没有谓词支持
           → 当 M/N 不是 tile 大小整倍数时，会写越界的 GMEM → 内存踩踏！

V7 的 SMEM Epilogue:
  tCrD → SMEM (sC, MMA 布局) → 寄存器 (tCrC_epilogue, Copy 布局) → GMEM (带谓词)
  
  经过 SMEM 重排后:
  - 数据按 tiled_copy_C 的连续格式组织
  - 写 GMEM 时可以使用 128-bit 对齐的合并写入（高效）
  - 支持 pred= 参数进行边界检查
```

#### SMEM 空间复用

```python
# sC 复用 sA 的内存空间（通过重解释指针）
sC = cute.make_tensor(
    cute.recast_ptr(sA.iterator, dtype=self.c_dtype),  # 用 sA 的起始地址
    sC_layout                                           # 但用 sC 的布局
)
```

**为什么可以复用？**

```
时序关系:
  Mainloop: 使用 sA/sB（ldmatrix 读取 SMEM）
  Drain: wait_group(0) + sync → sA/sB 的 cp.async 全部完成
  Epilogue: 开始写 sC

从 Drain 之后，sA/sB 永远不再被访问（Mainloop 已结束）
→ 可以安全地将 sA 的内存空间"重命名"为 sC 使用

收益: SMEM 大小 = max(sA+sB, sC)，而不是 sA+sB+sC
  sA+sB = 48 KB，sC = 128*128*2B = 32 KB
  max(48, 32) = 48 KB（和 V6 相同，无额外 SMEM 开销）
```

#### sC 的 Swizzle 布局

```python
def _make_smem_layout_C(self, copy_bits):
    major_mode_size = self.bN   # row-major → N 是连续维度（N=128）
    swizzle_bits = int(math.log2(major_mode_size * self.c_dtype.width // copy_bits))
    # = log2(128 * 16 / 128) = log2(16) = 4，cap 到 3
    swizzle_bits = min(swizzle_bits, 3)
    # Row-major: (8, N), stride=(N, 1) — 8 行, N 列
    layout_atom_outer = cute.make_layout(
        (8, major_mode_size), stride=(major_mode_size, 1)  # N-major
    )
    layout_atom = cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, 3, 4),  # ← 注意第三个参数是 4！
        0,
        layout_atom_outer,
    )
    return cute.tile_to_shape(layout_atom, (self.bM, self.bN), (0, 1))
```

**sC 与 sA/sB 布局的关键差异**：

| 特性 | sA/sB（A/B 矩阵）| sC（C 矩阵）|
|------|-----------------|------------|
| Major 方向 | column-major（M/N 连续）| row-major（N 连续）|
| Layout Atom 形状 | `(64, 8)`，stride `(1, 64)` | `(8, 128)`，stride `(128, 1)` |
| Swizzle 参数 | `make_swizzle(3, 3, 3)` | `make_swizzle(3, 3, 4)` |
| stages 维度 | 3D（含 stage 维度）| 2D（无 stage）|

Swizzle 第三个参数（S=4 而非 3）是因为 C 矩阵的 MMA 写入模式与 A/B 的读取模式不同，需要不同的 XOR 偏移量才能消除 bank conflict。

#### Epilogue 完整流程

```python
# 1. FP32 → FP16 类型转换
tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
tCrD[None] = tCrC.load().to(self.c_dtype)

# 2. 累加器（寄存器，MMA 布局）→ SMEM（sC，MMA 布局）
cute.autovec_copy(tCrD, tCsC)
# tCsC = thr_mma.partition_C(sC)：按 MMA 的线程-数据映射分区 sC

# 3. 等待所有线程写完 SMEM
cute.arch.sync_threads()

# 4. SMEM → 寄存器（重组为 tiled_copy_C 的布局）
tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
# tCsC_epilogue = thr_copy_C.partition_S(sC)：按 copy 的线程-数据映射分区 sC

# 5. 带谓词写回 GMEM（M 查谓词张量，N 查 if/else）
for rest_v in range(tCpC.shape[0]):
    for n in range(tCpC.shape[2]):
        if cute.elem_less(tCcC[(0, rest_v), 0, n][1], mC.shape[1]):  # N 坐标有效？
            cute.copy(
                tiled_copy_C,
                tCrC_epilogue[None, None, n],
                tCgC_epilogue[None, None, n],
                pred=tCpC[None, None, n],   # M 谓词
            )
```

**两次布局变换的意义**：

```
tCrD（寄存器，MMA 布局）
  ↓ autovec_copy 写 sC
sC（SMEM，MMA 布局）
  ↓ autovec_copy 读 sC
tCrC_epilogue（寄存器，tiled_copy_C 的 Copy 布局）
  ↓ cute.copy + pred 写 GMEM
GMEM（C 矩阵，row-major）

从 MMA 布局 → Copy 布局的转换通过 SMEM 中转实现:
  MMA 写 SMEM，Copy 读 SMEM
  SMEM 的 Swizzle 确保两种读写模式都无 bank conflict
```

---

## 第三部分：新增的七个 API 详解

### 3.1 `cute.make_identity_tensor(shape)` —— 坐标张量

```python
mcA = cute.make_identity_tensor(mA.layout.shape)
# 创建形状与 mA 相同的虚拟张量
# 不占用任何实际内存（纯编译期构造）
# mcA[m, k] = (m, k)（元素值等于坐标）
```

本质上是一个特殊的"坐标映射"，用于追踪经过 local_tile、domain_offset 等变换后，每个逻辑位置对应的原始矩阵坐标。

### 3.2 `cute.domain_offset(offset, tensor)` —— 偏移访问域

```python
gA = cute.domain_offset((0, residual_k, 0), gA)
# offset: 各维度的偏移量（元组）
# tensor: 要偏移的张量
# 效果: 访问 gA[m, k, tile] 时，实际访问 gA_original[m, k + residual_k, tile]
```

`domain_offset` 不移动数据，只改变访问域的基准点。偏移后，访问坐标小于 0 的位置会产生"越界"地址（实际不会读取，因为谓词会跳过）。

与 Python 切片的区别：切片复制数据或创建视图，而 `domain_offset` 只改变坐标系的原点。

### 3.3 `cute.elem_less(a, b)` —— 编译期/运行期比较

```python
tApA[rest_v, m, 0] = cute.elem_less(
    tAcA[(0, rest_v), m, 0, 0][0],  # 元素的 M 坐标（运行期值）
    mA.shape[0]                      # M 的实际大小（JIT 编译时已知）
)
# 返回: True 如果第一个参数 < 第二个参数，否则 False

if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, 0][1]):
# 检查 K 坐标是否 > -1（即 >= 0，有效）
```

`elem_less` 可以在编译期（两个编译期常量）或运行期（涉及运行期变量）工作，是谓词判断的基础操作符。

### 3.4 `cute.make_rmem_tensor(layout, dtype)` —— 寄存器级张量

```python
tApA = cute.make_rmem_tensor(
    cute.make_layout(...),
    cutlass.Boolean,      # 布尔类型（1 bit 每元素）
)
```

在**寄存器**（RMEM）中分配一个张量，用于存储谓词值。与 `make_fragment_like`（MMA 寄存器片段）不同，`make_rmem_tensor` 允许完全自定义布局（包括 stride=0 的维度），非常适合存储谓词。

### 3.5 `cute.recast_ptr(ptr, dtype)` —— 重解释指针类型

```python
sC = cute.make_tensor(
    cute.recast_ptr(sA.iterator, dtype=self.c_dtype),  # FP16 解释 sA 的内存
    sC_layout
)
```

类似 C++ 的 `reinterpret_cast`，将指针的类型从一种 dtype 重新解释为另一种，但不移动数据。用于实现 SMEM 空间的复用。

### 3.6 `cute.autovec_copy(src, dst)` —— 通用向量化拷贝

```python
cute.autovec_copy(tCrD, tCsC)         # 寄存器 → SMEM（MMA 布局）
cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)  # SMEM → 寄存器（Copy 布局）
```

不指定 copy atom，由编译器自动选择最优的向量化 load/store 指令（LDS/STS 系列）。用于 Epilogue 中不需要特定优化（如 ldmatrix）的通用数据传输。与 V3 中用于 SMEM→Reg 的 `autovec_copy` 是同一 API（V3 后被 ldmatrix 替代，但 Epilogue 中继续使用）。

### 3.7 `pred=` 参数 —— cute.copy 的谓词掩码

```python
cute.copy(
    tiled_copy_A,
    tAgA[None, None, k, k_tile_index],
    tAsA[None, None, k, 0],
    pred=tApA[None, None, k],   # ← 谓词张量
)
```

当 `pred[i]` 为 `True` 时，执行对应的 copy；为 `False` 时跳过（目标不被修改）。谓词的粒度是 copy atom（128 bit），不是单个元素。

---

## 第四部分：代码对比 —— V6 vs V7

### 4.1 `__init__` 中的变化

完全不变。

### 4.2 新增 `_make_smem_layout_C`

```python
# V7 新增的方法
def _make_smem_layout_C(self, copy_bits):
    major_mode_size = self.bN        # row-major，N 是连续方向
    swizzle_bits = min(int(math.log2(major_mode_size * self.c_dtype.width // copy_bits)), 3)
    layout_atom_outer = cute.make_layout((8, major_mode_size), stride=(major_mode_size, 1))
    layout_atom = cute.make_composed_layout(
        cute.make_swizzle(swizzle_bits, 3, 4), 0, layout_atom_outer  # ← S=4，C 特有
    )
    return cute.tile_to_shape(layout_atom, (self.bM, self.bN), (0, 1))  # ← 2D，无 stages
```

### 4.3 `__call__` 中的变化

```python
# V6:
smem_size = cute.size_in_bytes(ab_dtype, sA_layout) + cute.size_in_bytes(ab_dtype, sB_layout)

# V7:
sC_layout = self._make_smem_layout_C(copy_bits)     # ★ 新增
smem_size = max(
    cute.size_in_bytes(self.c_dtype, sC_layout),    # ★ 取 max（复用 sA 空间）
    cute.size_in_bytes(self.ab_dtype, sA_layout) + cute.size_in_bytes(self.ab_dtype, sB_layout),
)

# V7 新增 tiled_copy_C（用于 Epilogue 的 SMEM→GMEM）:
atom_sync_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype, ...)
tiled_copy_C = cute.make_tiled_copy_tv(atom_sync_copy, thread_layout_C, value_layout_C)

# kernel 调用时新增 sC_layout 和 tiled_copy_C 参数
```

### 4.4 kernel 中各 Step 的变化

```
Step 1（CTA 切分）:     不变
Step 2（residual_k）:   ★ 全新 V7
Step 3（identity tensor）: ★ 全新 V7
Step 4（SMEM 分配）:    + sC（recast_ptr 复用 sA）
Step 5（GMEM 分区）:    + Epilogue 分区（tCsC_epilogue, tCgC_epilogue）
                          + 坐标分区（tAcA, tBcB）
Step 6（谓词张量）:     ★ 全新 V7
Step 7（SMEM 填零）:    ★ 全新 V7
Step 8（Prologue）:     ★ 改变（带谓词，first stage 逐 K 处理）
Step 9（MMA 分区）:     + tCsC（用于 Epilogue）
Step 10（寄存器预取）:  不变
Step 11（Mainloop）:    仅 cp.async 处增加 pred=tApA/tBpB（★ 极小变化）
Step 12（Drain）:       不变
Step 13（Epilogue）:    ★ 全面重构（SMEM 中转 + 谓词写回）
```

### 4.5 Mainloop 的极小变化

这是 V7 设计优雅之处——Mainloop 与 V6 几乎完全相同：

```python
# V6 Mainloop cp.async（无谓词）:
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write])

# V7 Mainloop cp.async（仅新增 pred=）:
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write],
              pred=tApA)    # ← 唯一的变化
```

这正是 residual_k 技巧的价值：mainloop 中 K 方向全部有效，只需 M 谓词，结构与 V6 保持一致。

---

## 第五部分：完整数据流

```
GMEM（全局内存）
  mA: (M, K), column-major（M, K 可以不对齐）
  mB: (N, K), column-major
  mC: (M, N), row-major（输出，带边界保护）

   ↓ Prologue（带谓词）:
   ↓   第一个 stage: 逐 CPY_K 检查 K 坐标，带 M 谓词 cp.async
   ↓   后续 stage: 整体 M 谓词 cp.async
   ↓ Mainloop（带 M 谓词）:
   ↓   cp.async（pred=tApA/tBpB），cp.async 自动跳过越界的 M/N 行
   ↓ 底层: CP.ASYNC.CG.SHARED.GLOBAL（有效） / 跳过（无效）

SMEM（共享内存，3D Swizzle 布局，预填零）
  sA/sB: 逻辑 (128, 32, 3)，越界位置为 0

   ↓ Mainloop（与 V6 完全相同，双层流水线）
   ↓ ldmatrix from sA/sB[pipe_read] → tCrA[k_block]

Register（寄存器）
  tCrA[0]/[1]: 交替使用（寄存器流水线）
  tCrC: FP32 累加器

   ↓ cute.gemm（与 V6 相同）

   ↓ Epilogue（★ V7 新增 SMEM 中转）:
   ↓   tCrC → tCrD（FP32→FP16）→ autovec_copy → sC（SMEM，MMA 布局）
   ↓   sync_threads
   ↓   autovec_copy → tCrC_epilogue（寄存器，Copy 布局）
   ↓   cute.copy + pred=tCpC → GMEM（带 M 谓词，N 用 if/else）

GMEM（全局内存）
  mC: 正确填充，边界内的元素精确写入，边界外不被访问
```

---

## 第六部分：约束变化与对原版的关系

### 6.1 约束放宽

| 约束 | V6 | V7 |
|------|----|----|
| M | 128 的倍数 | **8 的倍数**（16 字节对齐）|
| N | 128 的倍数 | **8 的倍数** |
| K | ≥ 64 且 32 的倍数 | **≥ 1（任意）** |

8 的倍数要求来自 16 字节对齐：A（M-major）的行步长 = M × 2 字节，要求 M × 2 ≥ 16 → M ≥ 8。

### 6.2 与原版 `tensorop_gemm.py` 的对比

V7 是结构上最接近原版的版本。剩余差异（留给 V8）：

| 方面 | 原版 | V7 |
|------|------|----|
| Threadblock Rasterization | 有 | 无 → V8 加入 |
| Batch 维度（L > 1）| 有 | 无 |
| 可配置 major mode（行列）| 有 | 无（固定 M/N-major）|
| `epilogue_op` | 有 | 无（identity）|
| `mark_layout_dynamic` | 有 | 无 |

核心计算逻辑（谓词、residual_k、SMEM Epilogue、双层流水线）**完全一致**。

---

## 第七部分：验证与性能分析

### 7.1 运行 V7（任意尺寸）

```bash
# 标准测试（非对齐尺寸）
python tensorop_gemm_v7.py --M 112 --N 136 --K 40

# 对齐尺寸（退化为 V6 等效）
python tensorop_gemm_v7.py --M 256 --N 256 --K 256

# 极小矩阵
python tensorop_gemm_v7.py --M 8 --N 8 --K 1
```

### 7.2 用 NCU 验证边界正确性

```bash
# 使用 compute sanitizer 验证无越界访问
compute-sanitizer --tool memcheck python tensorop_gemm_v7.py --M 112 --N 136 --K 40
```

### 7.3 性能分析

```
V7 相比 V6 的性能影响:

主要开销（一次性，在 kernel 入口）:
  - 谓词张量的设置（内存循环）：~100 cycles
  - SMEM 预填零：~50 cycles
  这些开销在 K 较大时可忽略不计。

Mainloop 的额外开销:
  - pred=tApA 参数：谓词存在寄存器中，不增加内存访问
  - cp.async 的谓词判断由硬件完成（几乎零开销）

SMEM Epilogue vs 直接写回:
  额外的 SMEM 写入和读取（2 × autovec_copy）
  但带来了合并写入（比 V6 的分散写更高效）
  对于边界对齐的情况，整体性能与 V6 相当

适用性提升:
  V7 支持所有 M%8==0, N%8==0, K>=1 的情况
  大大扩展了 kernel 的实用性
```

---

## 第八部分：API 速查表（V7 新增）

| API | 功能 | 使用位置 |
|-----|------|---------|
| `cute.make_identity_tensor(shape)` | 创建坐标张量，元素值=坐标 | kernel Step 3 |
| `cute.domain_offset(offset, tensor)` | 偏移张量访问域（不移动数据）| Step 2（residual_k）、Step 3 |
| `cute.elem_less(a, b)` | 比较操作符（a < b），支持编译/运行期 | 谓词设置、Prologue K 检查 |
| `cute.make_rmem_tensor(layout, dtype)` | 在寄存器中分配自定义布局张量 | 谓词张量 tApA/tBpB/tCpC |
| `cute.recast_ptr(ptr, dtype)` | 重解释指针类型（SMEM 复用）| sC 分配 |
| `cute.autovec_copy(src, dst)` | 通用向量化拷贝（无需指定 atom）| Epilogue SMEM 中转 |
| `pred=` 参数 | cute.copy 的谓词掩码（atom 粒度）| Prologue/Mainloop cp.async、Epilogue 写 GMEM |

---

## 第九部分：常见疑问

### Q1: residual_k 为什么用负偏移？为什么是"第一个 tile"而不是"最后一个"？

**负偏移的原因**：`domain_offset` 只能移动坐标系的原点，负偏移使第一个 tile 的前几个 K 坐标变为负数（无效），从而用谓词跳过。

**为什么选第一个 tile**：
- 不完整的 tile 在 **prologue**（循环外）处理，只执行一次
- prologue 中可以用逐 CPY_K 的精细谓词（per-K 判断）
- mainloop 中所有后续 tile 都是完整的，无需 K 方向检查，结构更简洁
- 如果选最后一个 tile，mainloop 每次都需要检查"是否到了最后一个"→ 运行时分支

### Q2: 谓词张量为什么 K 维度 stride=0？

```
tApA 的 stride=(CPY_M, 1, 0):
  stride[K] = 0 意味着: tApA[rv, m, k0] == tApA[rv, m, k1]

这是"外积式谓词"的核心:
  M 谓词对所有 K 位置相同（同一行的数据，不管在哪个 K 列，M 越界状态一样）
  
好处:
  存储空间: 只需 rest_v × CPY_M 个布尔值（不需要 × CPY_K）
  设置只需要: for m in range(CPY_M)，而不是 for m × for k
  使用时: tApA[None, None, k] 中的 k 索引经 stride=0 变换后访问同一位置
```

### Q3: `sC.fill` 只填了 `sA/sB` 部分，sC 用的也是 sA 的空间，为什么不需要单独填 sC？

`tAsA.fill(0)` 填充的是 sA 的整个分配空间。由于 sC 通过 `recast_ptr` 复用了 sA 的起始地址，sC 覆盖的内存区域（32 KB）是 sA 的起始 32 KB，已经被 fill(0) 初始化。当 Epilogue 开始时，`autovec_copy(tCrD, tCsC)` 会完整覆盖 sC 的所有有效位置，所以预填零对 sC 不是必需的（不同于 sA/sB 的越界位置需要保持 0）。

### Q4: SMEM Epilogue 的两次 `autovec_copy` 的区别是什么？

```
第一次: cute.autovec_copy(tCrD, tCsC)
  方向: 寄存器 → SMEM
  布局: tCsC = thr_mma.partition_C(sC) → 按 MMA 线程映射写 SMEM
  作用: 将 MMA 的寄存器布局"投影"到 SMEM

第二次: cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)
  方向: SMEM → 寄存器
  布局: tCsC_epilogue = thr_copy_C.partition_S(sC) → 按 tiled_copy_C 线程映射读 SMEM
  作用: 将 SMEM 中的数据"重组"为 tiled_copy_C 的连续写入格式

SMEM 作为中间缓冲区，实现了从 MMA 布局到 Copy 布局的转换。
```

### Q5: 如果 M=128（恰好等于 bM），residual_k 技巧和谓词还会起作用吗？

```
M=128, bM=128:
  残差谓词设置: tApA[rv, m, 0] = (m_coord < 128) → 所有 m_coord < 128 → 全 True
  → 谓词张量全为 True，cp.async 不会跳过任何元素

K=32, bK=32:
  residual_k = 32 - 32*1 = 0
  → 无偏移，Tile 0 的 K 坐标全部 ≥ 0
  → Prologue 的 per-K 检查全部通过

结论: 当矩阵尺寸对齐时，V7 自动退化为 V6 的行为，零额外开销。
```

---

## 第十部分：学习检验

学完 V7 后，你应该能回答：

1. **residual_k 的计算**：当 K=40, bK=32 时，residual_k 是多少？Tile 0 的有效 K 范围是什么？Tile 1 呢？

2. **domain_offset 的效果**：`cute.domain_offset((0, residual_k, 0), gA)` 对 `gA[m, k, 0]` 的实际访问地址有什么影响？

3. **外积式谓词**：为什么 M/N 谓词用张量存储（stride_K=0），而 K 谓词用 if/else 分支？能否反过来？

4. **SMEM 预填零**：如果去掉 `tAsA.fill(0)`，越界位置的 SMEM 值是什么？对 GEMM 计算有何影响？

5. **sC 的空间复用**：sC 为什么可以复用 sA 的空间？从时序上说明 sA 何时"释放"。

6. **SMEM Epilogue 的两步**：第一次 `autovec_copy(tCrD, tCsC)` 和第二次 `autovec_copy(tCsC_epilogue, tCrC_epilogue)` 的布局分别是什么？它们解决了什么问题？

7. **谓词策略的差异**：在 Prologue 第一个 stage 中，为什么要逐 CPY_K 处理（per-K 谓词），而后续 stage 可以整体使用 M 谓词？

8. **Mainloop 的微小变化**：V7 的 Mainloop 相比 V6 只改了哪两处？这体现了 residual_k 技巧的什么优势？

9. **C 矩阵的谓词策略**：Epilogue 中，M 方向和 N 方向分别如何处理越界？为什么 N 用 if/else 而不是谓词张量？

10. **与原版的差距**：V7 相比完整版 `tensorop_gemm.py` 还缺少哪些特性？它们在哪里加入？
