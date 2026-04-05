# TensorOp GEMM V5 完全指南：3 阶段 SMEM 流水线 —— 真正隐藏内存延迟

> 本文基于 `tensorop_gemm_v5.py` —— 在 V4 基础上，将单阶段改为 **3 阶段 SMEM 流水线**，实现 GMEM→SMEM 拷贝与 MMA 计算的真正重叠。
>
> **阅读前提**：已理解 V1-V4，尤其是 V4 中 `cp.async` 的 `commit_group / wait_group` 机制。

---

## 第零部分：V5 的变化是什么？

V5 相比 V4，核心变化是：**从单阶段变为 3 阶段 SMEM 流水线**。

```
V4（单阶段，无重叠）:
  for k_tile:
    cp.async → commit → wait(0) → sync → compute → sync
    ↑ 先等数据到 SMEM，再算。加载和计算是串行的。

V5（3 阶段流水线，有重叠）:
  Prologue:  预取 stage 0, stage 1
  for k_tile:
    wait(1) → sync                           ← 等最老的那组完成
    cp.async 下一个 tile → commit            ← 非阻塞，后台搬运
    compute 当前 stage（ldmatrix + gemm）    ← 与上面的 cp.async 并行！
    advance pipe_read / pipe_write
  Drain:  wait(0) → sync
```

**重叠效果**：

```
时间线:
  Stage 0: [load tile0]  [compute tile0]          [load tile3]  [compute tile3]
  Stage 1:    [load tile1]  [compute tile1]          [load tile4]
  Stage 2:       [load tile2]  [compute tile2]
                          ↑ load tile2 与 compute tile0 同时进行！
```

**累计变化清单**（相比 V4）：

| 方面 | V4 | V5 | 说明 |
|------|----|----|------|
| `num_stages` | 无此字段 | `self.num_stages = 3` | 流水线深度 |
| SMEM 布局维度 | 2D `(bM, bK)` | 3D `(bM, bK, num_stages)` | ★ 核心变化 |
| SMEM 用量 | 1 份 buffer | 3 份 buffer（3×）| SMEM 增加 3 倍 |
| `tAsA` / `tBsB` 形状 | `(CPY, CPY_M, CPY_K)` | `(CPY, CPY_M, CPY_K, PIPE)` | 多一个流水线维度 |
| `tCsA_copy_view` 形状 | `(CPY, CPY_M, CPY_K)` | `(CPY, CPY_M, CPY_K, PIPE)` | 同上 |
| `make_fragment_A` | `tiled_mma.make_fragment_A(tCsA)` | `tiled_mma.make_fragment_A(tCsA[..., 0])` | 只取 1 个 stage |
| Prologue | 无 | 预取 2 个 stage | ★ 新增 |
| Mainloop `wait_group` | `wait_group(0)`（全等）| `wait_group(1)`（允许 1 组） | ★ 核心变化 |
| 计算/加载重叠 | 无 | 有 | 流水线效果 |
| Drain | 无 | `wait_group(0)` + `sync` | ★ 新增 |
| K 的约束 | `K % 32 == 0` | `K % 32 == 0` 且 `K >= 64` | prologue 需要至少 2 个 tile |

**没有引入任何新 API**——V5 全部复用 V4 的 API，只是使用方式（参数和结构）发生了变化。

---

## 第一部分：为什么需要多阶段流水线？—— V4 的性能上限

### 1.1 V4 的执行时序分析

V4 虽然使用了 `cp.async`，但由于立即调用 `wait_group(0)`，本质上还是串行：

```
V4 的时序（每个 k_tile）:

  时间: 0    100   200   300   400   500   600
          ↓
  [发出 cp.async]
  [commit_group]
  [wait_group(0)]──────────────────────────────── (等 ~400 cycles)
                                                  [sync]
                                                  [ldmatrix + gemm × 2]
                                                              [sync]
  ↑                                               ↑
  加载开始                                      计算开始
  
  加载时间: ~400 cycles（GMEM 延迟）
  计算时间: ~200 cycles（ldmatrix + 2次 gemm）
  总时间: ~600 cycles/tile
```

**性能上限**：加载延迟（~400 cycles）完全暴露，无法被隐藏。

### 1.2 流水线的目标

**目标**：让 GMEM 加载（~400 cycles）和 MMA 计算（~200 cycles）同时进行，使每个 tile 的有效时间接近 `max(加载, 计算)` 而非 `加载 + 计算`。

```
理想流水线时序:

  [加载 tile i+1]─────────────────────────────
  [计算 tile i  ]─────────
  
  每个 tile 的有效时间 ≈ 400 cycles（取决于加载，计算被完全隐藏）
  vs V4 的 ~600 cycles → 理论提升 ~1.5×
```

### 1.3 为什么需要 3 阶段而不是 2 阶段（双缓冲）？

**2 阶段（双缓冲）的问题**：

```
时间 →
Stage 0: [load 0]  [compute 0]       [load 2]  [compute 2]
Stage 1:    [load 1]  [compute 1]       [load 3]
                               ↑
                  compute 0 结束时，load 1 还在路上
                  必须等 load 1 完成（即 wait_group(0)）才能开始 load 2
                  因为只有 2 个 buffer，stage 0 被 compute 0 占着
                  
问题: 两个 stage 总有一个被"占用"，无法真正接收新数据
      load 和 compute 不能持续重叠
```

**3 阶段（三缓冲）的优势**：

```
时间 →
Stage 0: [load 0]  [compute 0]            [load 3]
Stage 1:    [load 1]  [compute 1]            [load 4]
Stage 2:       [load 2]  [compute 2]
                    ↑
         compute 0 进行时：
           - stage 0 被 compute 占用（读）
           - stage 1 已加载完，等待被计算
           - stage 2 空闲，正在接收 load 2

同一时刻，3 个 stage 各有分工:
  stage[pipe_read]:   正在被计算（消费）
  stage[pipe_read+1]: 已加载完，准备下轮计算
  stage[pipe_write]:  正在被加载（生产）

→ 生产和消费真正并行！
```

**关键不等式**：

```
要实现真正重叠，需要: num_stages >= 3

num_stages = 2: 没有空闲 buffer → 无法并行
num_stages = 3: 恰好有 1 个空闲 buffer → 最小开销实现并行
num_stages = 4: 有 2 个空闲 buffer → 延迟更大但有更多余量（通常 3 够用）
```

---

## 第二部分：核心概念详解

### 2.1 三段式结构（Prologue / Mainloop / Drain）

V5 的 kernel 分为三个明确的阶段：

```
┌─────────────────────────────────────────────────────────────┐
│ Prologue（序言）                                             │
│                                                             │
│   作用: 进入主循环前，预填充 num_stages-1 = 2 个 stage        │
│   这样主循环第 0 次迭代时，stage 0 的数据已经就绪              │
│                                                             │
│   for stage in range(num_stages - 1):  # stage = 0, 1       │
│     cp.async tile[k_tile_index] → sA/sB[stage]              │
│     k_tile_index += 1                                       │
│     commit_group()                                          │
│   # 结束后: group 0 (tile 0) 和 group 1 (tile 1) 已发出      │
│   # pipe_read = 0, pipe_write = 2                          │
├─────────────────────────────────────────────────────────────┤
│ Mainloop（主循环）                                          │
│                                                             │
│   for k_tile in range(k_tile_count):                        │
│     # 等到只剩 1 组未完成（stage[pipe_read] 已就绪）          │
│     wait_group(num_stages - 2)  # = wait_group(1)           │
│     sync_threads()                                          │
│                                                             │
│     # 发起下一个加载（与下面的计算重叠！）                     │
│     if k_tile + num_stages - 1 < k_tile_count:             │
│       cp.async tile[k_tile_index] → sA/sB[pipe_write]      │
│     k_tile_index += 1                                       │
│     commit_group()                                          │
│                                                             │
│     # 计算当前 stage（与上面的 cp.async 并行）                │
│     for k_block:                                            │
│       ldmatrix(sA/sB[pipe_read] → register)                 │
│       gemm(register → accumulator)                          │
│                                                             │
│     # 推进循环缓冲指针                                       │
│     pipe_write = pipe_read                                  │
│     pipe_read = (pipe_read + 1) % num_stages               │
├─────────────────────────────────────────────────────────────┤
│ Drain（排空）                                               │
│                                                             │
│   wait_group(0)    # 等待所有剩余 cp.async 完成              │
│   sync_threads()                                            │
│   注: drain 不做任何计算，最后几个 tile 在 mainloop 中算       │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 `wait_group(num_stages - 2)` = `wait_group(1)` 的精确含义

```
wait_group(1) 的语义:
  等待，直到"当前未完成的 cp.async 组数 ≤ 1"

为什么是 num_stages - 2 = 1？

  此时的状态（以 k_tile=2 为例）:
    已发出的组: group 0（stage 0，tile 0）← 已完成
               group 1（stage 1，tile 1）← 已完成
               group 2（stage 2，tile 2）← 可能未完成（还在路上）
    
    wait_group(1): 等到未完成组数 ≤ 1
                   即等到 group 0 和 group 1 都完成
                   group 2 允许还没完成
    
  此时 pipe_read = 0（想计算 stage 0，即 group 0 的数据）
  group 0 已完成 → stage 0 数据就绪 → 可以开始计算 ✓
  group 2 未完成没关系 → 它在后台传输，不影响我们读 stage 0

规律: wait_group(N) 保证最老的 (当前组数 - N) 个组已完成
  wait_group(1): 保证除最新 1 组外，所有组已完成
              → 保证 pipe_read 指向的 stage 已就绪
```

**与 V4 的对比**：

```
V4: wait_group(0) → 等所有组完成，没有任何重叠
V5: wait_group(1) → 允许 1 组还在路上，实现 "加载与计算" 重叠

这个 0→1 的微小变化，是 V5 性能提升的关键！
```

### 2.3 循环缓冲（Circular Buffer）指针管理

```python
# 初始化（Prologue 之后）:
smem_pipe_read  = 0                    # 指向 stage 0（已预取，等待计算）
smem_pipe_write = self.num_stages - 1  # 指向 stage 2（空闲，等待写入）

# 每次 Mainloop 迭代结束时:
smem_pipe_write = smem_pipe_read       # stage[read] 刚被用完 → 变成空闲，可写
smem_pipe_read  = smem_pipe_read + 1   # 下一个等待计算的 stage
if smem_pipe_read == self.num_stages:
    smem_pipe_read = 0                 # 回绕（0→1→2→0→1→...）
```

**指针旋转的直觉**：

```
stage 完成计算后就变成"空闲"，可以被下一轮 cp.async 覆盖。
pipe_write 始终追着 pipe_read，指向刚被用完的那个 stage。

为什么 pipe_write = pipe_read 而不是 (pipe_read - 1)?
  因为当我们完成 stage[pipe_read] 的计算时，
  pipe_read 还没推进，所以 smem_pipe_write = smem_pipe_read（旧值）
  然后 smem_pipe_read += 1
  
  效果等价于: pipe_write = (新 pipe_read - 1) % stages
```

**完整追踪（K = 8 个 tile，num_stages = 3）**：

```
阶段       k_tile_index  pipe_read  pipe_write  动作
Prologue     0→2            -           -        load tile0→s0 (commit g0)
                                                  load tile1→s1 (commit g1)
             初始化:         0           2
Mainloop:
  k_tile=0    2→3           0           2        wait(1), load tile2→s2 (commit g2), compute s0
  k_tile=1    3→4           1           0        wait(1), load tile3→s0 (commit g3), compute s1
  k_tile=2    4→5           2           1        wait(1), load tile4→s1 (commit g4), compute s2
  k_tile=3    5→6           0           2        wait(1), load tile5→s2 (commit g5), compute s0
  k_tile=4    6→7           1           0        wait(1), load tile6→s0 (commit g6), compute s1
  k_tile=5    7→8           2           1        wait(1), load tile7→s1 (commit g7), compute s2
  k_tile=6    8→9           0           2        wait(1), no load (越界), commit (空组), compute s0
  k_tile=7    9→10          1           0        wait(1), no load (越界), commit (空组), compute s1
Drain:                                            wait(0), sync
```

### 2.4 SMEM 布局：从 2D 到 3D

**V4 的 2D 布局**：

```python
# V4:
tile_to_shape(layout_atom, (bM, bK), (0, 1))
# 逻辑形状: (128, 32)
# 物理大小: 128 × 32 × 2B = 8 KB（per matrix）
# 总 SMEM: 8 KB × 2（A+B）= 16 KB
```

**V5 的 3D 布局**：

```python
# V5:
tile_to_shape(layout_atom, (bM, bK, num_stages), (0, 1, 2))
# 逻辑形状: (128, 32, 3)
# 物理大小: 128 × 32 × 3 × 2B = 24 KB（per matrix）
# 总 SMEM: 24 KB × 2（A+B）= 48 KB
```

第三维 `num_stages` 就是流水线级数，三份 buffer 在 SMEM 中连续排列。

**`tile_to_shape` 第三个参数 `(0, 1, 2)` 的含义**：铺展顺序，先沿 M（mode-0），再沿 K（mode-1），最后沿 stages（mode-2）。保证每个 stage 内部的数据布局与 V4 完全一致（Swizzle 模式相同）。

**SMEM 用量对比**：

| 版本 | sA 大小 | sB 大小 | 总 SMEM |
|------|---------|---------|--------|
| V1-V4 | 8 KB | 8 KB | 16 KB |
| V5 | 24 KB | 24 KB | 48 KB |

48 KB 约占 Ampere A100 每个 SM 共享内存（164 KB configurable）的 29%，完全在合理范围内。

### 2.5 `make_fragment` 只取 1 个 stage

```python
# V4:
tCsA = thr_mma.partition_A(sA)           # 形状: (MMA, MMA_M, MMA_K)      ← 3D
tCrA = tiled_mma.make_fragment_A(tCsA)   # 形状: (MMA, MMA_M, MMA_K)

# V5:
tCsA = thr_mma.partition_A(sA)           # 形状: (MMA, MMA_M, MMA_K, PIPE) ← 4D（多了 stage 维度）
tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])  # 只取 stage 0 的形状
#                                         形状: (MMA, MMA_M, MMA_K)         ← 仍然 3D
```

**为什么只取一个 stage？**

寄存器极其宝贵。流水线的 3 个 stage 都在 **SMEM** 中，**寄存器**只需要存放当前正在计算的那 1 个 stage 的数据。每次迭代，ldmatrix 从 `sA[..., pipe_read]` 加载数据到同一组寄存器 `tCrA`（覆盖上次的值），然后 MMA 消耗。

### 2.6 `if` 边界判断

```python
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write])
    cute.copy(tiled_copy_B, tBgB[..., k_tile_index], tBsB[..., smem_pipe_write])
k_tile_index = k_tile_index + 1
cute.arch.cp_async_commit_group()   # 无论是否有加载，都 commit（空组立即完成）
```

**条件的含义**：

```
k_tile + num_stages - 1 < k_tile_count
= k_tile + 2 < k_tile_count
= k_tile_index（即 k_tile + 2）< k_tile_count

当 k_tile_index >= k_tile_count 时，没有更多 tile 可以加载
→ 跳过 cp.async，避免越界读 GMEM

最后 2 次迭代（k_tile = k_tile_count-2, k_tile_count-1）不发起新加载
但 commit_group() 始终执行（提交一个空组，立即完成，不影响正确性）
```

---

## 第三部分：代码对比 —— V4 vs V5

### 3.1 `__init__` 中的变化

```python
# V4: 无此字段
# V5: 新增
self.num_stages = 3
```

### 3.2 `_make_smem_layout_A/B` 中的变化

```python
# V4:
return cute.tile_to_shape(
    layout_atom, (self.bM, self.bK), (0, 1)         # 2D，无 stage 维度
)

# V5:
return cute.tile_to_shape(
    layout_atom, (self.bM, self.bK, self.num_stages), (0, 1, 2)  # ★ 3D
)
```

### 3.3 `__call__函数`中的变化

`__call__` 代码**完全不变**（copy atom、tiled_copy、tiled_mma、grid 配置均相同）。SMEM 大小由布局决定，自动变为 V4 的 3 倍。

### 3.4 kernel 中的变化

**Step 3：分区结果多一个 PIPE 维度**

```python
# V4:
tAsA = thr_copy_A.partition_D(sA)      # (CPY, CPY_M, CPY_K)
# V5:
tAsA = thr_copy_A.partition_D(sA)      # (CPY, CPY_M, CPY_K, PIPE) ← sA 是 3D，自动多一维
# 使用时: tAsA[None, None, None, stage] 选择特定 stage
```

**Step 4：make_fragment 取单 stage**

```python
# V4:
tCrA = tiled_mma.make_fragment_A(tCsA)
# V5:
tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])  # ★ 只取 stage 0 的形状
```

**Step 5：copy_view 多一个 PIPE 维度**

```python
# V4:
tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)   # (CPY, CPY_M, CPY_K)
tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)      # (CPY, CPY_M, CPY_K)

# V5:
tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)   # (CPY, CPY_M, CPY_K, PIPE) ← 多 PIPE
tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)      # (CPY, CPY_M, CPY_K) ← 无 PIPE（寄存器只有 1 份）
# 使用时: tCsA_copy_view[None, None, None, smem_pipe_read] 选择当前 read stage
```

**Step 6-8：Prologue + Mainloop + Drain（完整新增）**

```python
# ==================== V5 新增 ====================

# --- Prologue: 预取 2 个 stage ---
k_tile_index = cutlass.Int32(0)
for stage in range(self.num_stages - 1):   # stage = 0, 1
    cute.copy(tiled_copy_A, tAgA[None,None,None,k_tile_index], tAsA[None,None,None,stage])
    cute.copy(tiled_copy_B, tBgB[None,None,None,k_tile_index], tBsB[None,None,None,stage])
    k_tile_index = k_tile_index + 1
    cute.arch.cp_async_commit_group()

smem_pipe_read  = 0
smem_pipe_write = self.num_stages - 1      # = 2

# --- Mainloop: 重叠加载与计算 ---
for k_tile in range(k_tile_count):
    # 等到只剩 1 组未完成（pipe_read 的 stage 已就绪）
    cute.arch.cp_async_wait_group(self.num_stages - 2)   # = wait_group(1)
    cute.arch.sync_threads()

    # 选择当前要读的 SMEM stage
    tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
    tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

    # 发起下一个加载（非阻塞，与下面计算重叠）
    if k_tile + self.num_stages - 1 < k_tile_count:
        cute.copy(tiled_copy_A, tAgA[None,None,None,k_tile_index], tAsA[None,None,None,smem_pipe_write])
        cute.copy(tiled_copy_B, tBgB[None,None,None,k_tile_index], tBsB[None,None,None,smem_pipe_write])
    k_tile_index = k_tile_index + 1
    cute.arch.cp_async_commit_group()

    # 计算当前 stage（与上面 cp.async 并行）
    for k_block in range(num_k_block):
        cute.copy(tiled_copy_s2r_A, tCsA_p[None,None,k_block], tCrA_copy_view[None,None,k_block])
        cute.copy(tiled_copy_s2r_B, tCsB_p[None,None,k_block], tCrB_copy_view[None,None,k_block])
        cute.gemm(tiled_mma, tCrC, tCrA[None,None,k_block], tCrB[None,None,k_block], tCrC)

    # 推进循环缓冲指针
    smem_pipe_write = smem_pipe_read
    smem_pipe_read  = smem_pipe_read + 1
    if smem_pipe_read == self.num_stages:
        smem_pipe_read = 0

# --- Drain: 等待所有剩余 cp.async ---
cute.arch.cp_async_wait_group(0)
cute.arch.sync_threads()
```

---

## 第四部分：流水线的"重叠"机制深析

### 4.1 重叠发生在哪里？

```
Mainloop 单次迭代的执行顺序：

  [A] wait_group(1)           ← 等最老的那组完成（非常短暂，通常已完成）
  [B] sync_threads()
  [C] cp.async（发出下一批）  ← 非阻塞，立即返回，硬件后台搬运
  [D] commit_group()
  [E] ldmatrix × 2            ← 从 SMEM 加载到寄存器
  [F] gemm × 2                ← Tensor Core 计算
  [G] 更新 pipe 指针

重叠区间: [C][D] 与 [E][F][G] 同时执行

时序:
  t=0: 发出 cp.async（[C]），立即开始加载下一个 tile
  t=1: commit_group（[D]），硬件继续搬运
  t=2~200: ldmatrix + gemm（[E][F]）
           此时 cp.async 也在后台搬运
  t=200: 计算完成
  t=400: cp.async 完成（下轮 wait_group 发现已完成）

效果: 每轮 ~200 cycles（计算主导），而非 ~600 cycles（加载 + 计算串行）
```

### 4.2 为什么 Prologue 是必要的？

```
如果没有 Prologue，直接进 Mainloop:

  k_tile=0: wait_group(1)
            此时一个 cp.async 也没有发出！
            "未完成组数 = 0 ≤ 1" → 立即返回
            但 stage[pipe_read=0] 里没有数据！
            → 读取未初始化的 SMEM → 计算结果错误

Prologue 保证:
  进入 Mainloop 前，stage 0 和 stage 1 的 cp.async 已经发出（分别是 group 0 和 group 1）
  k_tile=0 的 wait_group(1): "等到未完成组数 ≤ 1"
    → group 0（stage 0，tile 0）必须完成，group 1 允许未完成
    → 保证 stage 0 数据就绪
```

### 4.3 Drain 的必要性

```
Mainloop 最后两次迭代（k_tile = n-2, n-1）没有发起新 cp.async，
但之前发出的 group n-2 可能还未完成（虽然已被 wait_group(1) 处理过）。

实际上对于 V5，最后一次 wait_group(1) 保证了最后一组计算所需的 stage 就绪，
但还有"多发"的空 commit_group 可能悬空。

Drain: wait_group(0) 确保所有 group（包括空组）都完成，
       防止影响后续 kernel 的执行（GPU 是乱序执行的）。
```

---

## 第五部分：完整数据流

```
GMEM（全局内存）
  mA: (M, K), column-major
  mB: (N, K), column-major

   ↓ Prologue: cp.async tile 0→sA/sB[stage=0], tile 1→sA/sB[stage=1]
   ↓ Mainloop: cp.async tile i+2→sA/sB[pipe_write]（与计算并行）
   ↓ 底层: CP.ASYNC.CG.SHARED.GLOBAL（V4 引入）

SMEM（共享内存，3D Swizzle 布局）
  sA: 逻辑 (128, 32, 3)，三份 buffer 连续排列
  sB: 同上
  总大小: 48 KB

   ↓ Mainloop: ldmatrix from sA/sB[pipe_read] → register
   ↓ 使用: tCsA_copy_view[..., smem_pipe_read]（V5 新增 PIPE 维度）
   ↓ 写入: tCrA_copy_view（无 PIPE 维度，1 份寄存器）

Register（寄存器）
  tCrA: MMA 视图（1 份，重复使用）
  tCrA_copy_view: ldmatrix 视图（同一组寄存器）
  tCrC: FP32 累加器（贯穿所有 k_tile）

   ↓ cute.gemm（MMA 指令，每 k_block 执行一次）

Register（累加器）
  tCrC: 最终 FP32 结果

   ↓ FP32→FP16 + CopyUniversalOp（V1 以来不变）

GMEM（全局内存）
  mC: (M, N), row-major
```

---

## 第六部分：与原版 `tensorop_gemm.py` 的关系

V5 的流水线结构与原版的主循环高度对应：

| 方面 | 原版 | V5 |
|------|------|----|
| `num_stages` | 可配置（默认 3）| 固定 3 |
| Prologue 结构 | 相同（预取 stages-1 个）| 相同 |
| `wait_group(stages-2)` | 相同 | 相同 |
| 循环缓冲指针 | `smem_pipe_read/write`，相同逻辑 | 相同 |
| Drain | 相同（`wait_group(0)` + `sync`）| 相同 |
| 寄存器流水线 | 有（V6 新增）| 无（仅 SMEM 流水线）|
| 边界处理（谓词） | 有（V7 新增）| 无（要求 K 对齐）|
| SMEM→Reg | ldmatrix（V3 引入）| 相同 |

V5 是原版主循环骨架的**最接近的简化版本**，去掉了寄存器流水线和谓词系统后，流水线结构是完全一致的。

---

## 第七部分：验证与性能分析

### 7.1 运行 V5

```bash
python tensorop_gemm_v5.py --M 256 --N 256 --K 256
```

注意：K 必须 >= 64（至少 2 个 k-tile，用于 Prologue）。

### 7.2 用 NCU 对比性能

```bash
# 对比 V4 和 V5 的 SM 利用率
ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed \
    python tensorop_gemm_v4.py --M 1024 --N 1024 --K 1024 --skip_ref_check

ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed \
    python tensorop_gemm_v5.py --M 1024 --N 1024 --K 1024 --skip_ref_check
```

```bash
# 观察 GMEM 加载延迟是否被隐藏（stall 比例下降）
ncu --metrics smsp__average_warp_latency_per_inst_issued.ratio \
    python tensorop_gemm_v4.py --M 1024 --N 1024 --K 1024 --skip_ref_check

ncu --metrics smsp__average_warp_latency_per_inst_issued.ratio \
    python tensorop_gemm_v5.py --M 1024 --N 1024 --K 1024 --skip_ref_check
```

### 7.3 性能分析

```
V5 相比 V4 的预期提升:
  理论提升: 加载时延（~400 cycles）被计算（~200 cycles）完全隐藏
           有效时间/tile ≈ 400 → 理论 ~1.5× 提升

实际限制:
  - SMEM 增加到 48 KB → Occupancy 可能略降（每 SM 能跑的 CTA 数减少）
  - 大 M×N×K 时（K 较大，流水线充分暖热），提升更明显
  - 小 K 时，Prologue + Drain 开销占比大，收益有限

剩余性能瓶颈（V5 仍存在）:
  ① 无寄存器流水线（SMEM→Reg 阻塞 MMA）← V6 修复
  ② 直接 Register→GMEM 的非合并写入   ← V8 修复
  ③ 无边界处理（谓词系统）             ← V7 修复
```

---

## 第八部分：API 速查表（V5 无新 API，仅用法变化）

| API | V4 用法 | V5 用法 | 说明 |
|-----|---------|---------|------|
| `tile_to_shape(atom, shape, order)` | `shape=(bM,bK), order=(0,1)` | `shape=(bM,bK,stages), order=(0,1,2)` | SMEM 多一个 stage 维度 |
| `cp_async_wait_group(N)` | `N=0`（全等）| `N=num_stages-2=1`（允许 1 组）| 关键变化 |
| `tCsA[None, None, None, stage]` | 无（tCsA 是 3D）| 选择特定 stage | 用 PIPE 维度索引 |
| `make_fragment_A(tCsA[..., 0])` | `make_fragment_A(tCsA)` | 只取 1 个 stage 的形状 | 节省寄存器 |

---

## 第九部分：常见疑问

### Q1: 为什么 V5 能实现"重叠"而 V4 不能？

本质区别在 `wait_group` 的参数：

```
V4: cp.async → commit → wait_group(0) → sync → compute
    wait_group(0) 要求：当前组完成后才放行
    → 计算必须等加载，串行

V5: cp.async i+2 → commit → compute i → wait_group(1) → sync
    compute i 时，cp.async i+2 已经发出但没等它完成
    → 计算和加载并行！
    wait_group(1) 在下轮迭代开始时才等，只需等最老的那组
```

### Q2: 为什么 Prologue 预取 `num_stages - 1 = 2` 个而不是 3 个？

```
如果预取 3 个（所有 stage），那么:
  Mainloop 第 0 次迭代: wait_group(1) 需要等到 "未完成组数 ≤ 1"
  但已经发出了 3 个 group，最多允许 1 个未完成
  → 可能的问题: stage 2 的数据刚提交，可能还没到
  → 更复杂的同步逻辑

预取 num_stages - 1 = 2 个:
  Mainloop 第 0 次迭代发出第 3 个（stage 2 的加载）
  此时 wait_group(1) 等: "至少 group 0 完成，group 1 可以未完成"
  group 0 = tile 0 的加载，应当已完成（因为 compute 比 load 慢）
  → 正好保证 stage 0 就绪
```

### Q3: 为什么最后几次迭代不发起 cp.async，但仍然 `commit_group()`？

```python
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(...)   # 有条件的加载
k_tile_index = k_tile_index + 1
cute.arch.cp_async_commit_group()   # 无条件的 commit
```

当没有 cp.async 被发出时，`commit_group()` 提交一个**空组**，该组立即被标记为完成。这确保了 `wait_group(1)` 在后续迭代的正确行为（计数器一致性）。

### Q4: 如果把 `num_stages` 改成 4，需要修改哪些地方？

```python
# 修改清单:
self.num_stages = 4        # 1. __init__ 中更改

# 以下自动生效（无需手动改）:
# 2. _make_smem_layout_A/B: (bM, bK, 4)      ← tile_to_shape 自动用 num_stages
# 3. Prologue: range(3)                       ← num_stages - 1 = 3 次预取
# 4. wait_group: wait_group(2)                ← num_stages - 2 = 2
# 5. pipe_write 初始化: = 3                   ← num_stages - 1 = 3
# 6. SMEM: 4 × 8 KB × 2 = 64 KB（需确认不超限）
```

V5 的设计非常整洁，`num_stages` 是唯一的可调参数，所有相关计算都基于它推导。

### Q5: Drain 之后还需要 `sync_threads()` 吗？

需要。`cp_async_wait_group(0)` 只保证当前线程发出的所有 cp.async 已完成，不保证其他线程也完成了。`sync_threads()` 确保整个 CTA 的所有线程都看到 SMEM 的最新状态。

不过 V5 的 Drain 之后直接进入 Epilogue（写 GMEM），实际上 Drain 里的 SMEM 数据不会被再次使用（所有 tile 都已计算完毕），所以这个 `sync_threads()` 更多是防御性的正确性保证。

---

## 第十部分：学习检验

学完 V5 后，你应该能回答：

1. **三段式结构**：Prologue、Mainloop、Drain 各自的作用是什么？分别对应哪些代码？

2. **为什么是 3 阶段**：2 阶段（双缓冲）为什么无法实现真正的重叠？3 阶段如何解决这个问题？

3. **wait_group 参数**：V5 中 `wait_group(1)` 的精确语义是什么？为什么是 `num_stages - 2 = 1` 而不是 0 或 2？

4. **循环缓冲指针**：画出 K=6 个 tile、num_stages=3 时的完整指针追踪表格（参考 2.3 节的格式）。

5. **SMEM 维度**：V5 中 `tAsA` 为什么是 4D？第四维（PIPE 维度）如何被使用？

6. **make_fragment 取 slice**：V5 为什么用 `tCsA[None, None, None, 0]` 而不是直接用 `tCsA`？如果不这样做会有什么问题？

7. **`if` 边界判断**：Mainloop 最后 2 次迭代不发起 cp.async，但仍然 `commit_group()`，这样做安全吗？为什么？

8. **性能预测**：V5 的理论最大加速比（相对 V4）是多少？实际会低于这个值吗？为什么？
