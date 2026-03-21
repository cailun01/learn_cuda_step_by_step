# TensorOp GEMM V6 完全指南：寄存器流水线 + 指令交错 —— 让 LSU 和 MMA 同时忙碌

> 本文基于 `tensorop_gemm_v6.py` —— 在 V5 的 SMEM 流水线基础上，再叠加一层**寄存器流水线**，并通过**指令交错**（copy A → GEMM → copy B）让 GPU 的内存单元和计算单元同时工作。
>
> **阅读前提**：已理解 V1-V5，尤其是 V5 中的三段式结构（Prologue/Mainloop/Drain）和循环缓冲指针管理。

---

## 第零部分：V6 的变化是什么？

V6 相比 V5，**只改动了 Mainloop 内部的 k_block 循环结构**，以及主循环前新增了一次寄存器预取。

```
V5（无寄存器流水线）:
  Prologue: 预取 stage 0, 1
  for k_tile:
    wait_group(1) → sync
    cp.async 下一个 tile → commit
    for k_block:
      ldmatrix(k_block)      ← 加载当前 k_block（LSU 忙，MMA 空闲）
      gemm(k_block)          ← 计算当前 k_block（MMA 忙，LSU 空闲）
    advance pipe
  Drain

V6（寄存器流水线 + 指令交错）:
  Prologue: 预取 stage 0, 1（与 V5 完全相同）
  ★ 寄存器预取: ldmatrix k_block=0 → register（新增）
  for k_tile:
    for k_block (完全展开):
      if LAST k_block: advance tCsA_p → next stage; wait_group(1) → sync
      ldmatrix(k_block_next)            ← 预加载"下一个" k_block（LSU 忙）
      if FIRST k_block: cp.async A      ← 尽早发起 GMEM→SMEM（LSU 并行）
      gemm(k_block)                     ← 计算"当前" k_block（MMA 忙，与 ldmatrix 并行！）
      if FIRST k_block: cp.async B + commit + advance pipe
  Drain（与 V5 完全相同）
```

**关键变化总结**：

| 方面 | V5 | V6 | 说明 |
|------|----|----|------|
| 寄存器预取 | 无 | 主循环前 ldmatrix k_block=0 | ★ 新增 |
| k_block 循环 | `range(num_k_block)` | `cutlass.range(num_k_block, unroll_full=True)` | ★ 完全展开 |
| ldmatrix 时机 | 加载**当前** k_block | 预加载**下一个** k_block | ★ 核心变化 |
| GEMM 时机 | 紧跟 ldmatrix（使用刚加载的数据）| 使用**上次**加载的数据 | ★ 核心变化 |
| wait/sync 位置 | k_tile 循环开头 | k_block 循环的**最后一个** k_block | ★ 推迟 |
| GMEM→SMEM 发起 | k_tile 开头一次性 A+B | 拆分：cp.async A → GEMM → cp.async B | ★ 指令交错 |
| 管道推进位置 | k_tile 循环末尾 | k_block==0 时（GEMM 之后）| ★ 前移 |
| 与原版差距 | mainloop 结构差异较大 | mainloop 基本一致！| 里程碑 |

**没有引入任何新的数据结构**——SMEM 布局、copy atom、tiled_mma、`__call__`、Prologue、Drain、Epilogue 与 V5 完全相同。

---

## 第一部分：为什么需要寄存器流水线？—— V5 的指令串行问题

### 1.1 GPU 的执行单元模型

GPU 有多个相互独立的执行单元，可以同时工作：

```
GPU 执行单元（简化模型）:
  ┌─────────────────────────────────────────────┐
  │  LSU (Load/Store Unit)                      │
  │    执行: ldmatrix, cp.async, LDS, STS 等    │
  │    负责: 内存读写操作                         │
  ├─────────────────────────────────────────────┤
  │  MMA Unit (Tensor Core)                     │
  │    执行: HMMA.16816 等 MMA 指令              │
  │    负责: 矩阵乘累加计算                       │
  ├─────────────────────────────────────────────┤
  │  ALU (Arithmetic Logic Unit)                │
  │    执行: 普通整数/浮点运算、地址计算           │
  └─────────────────────────────────────────────┘

关键: LSU 和 MMA Unit 是独立的，可以同时运行！
```

### 1.2 V5 的串行问题

V5 的 k_block 循环：

```python
for k_block in range(num_k_block):     # num_k_block = 2
    cute.copy(tiled_copy_s2r_A, tCsA_p[..., k_block], tCrA_copy_view[..., k_block])
    cute.copy(tiled_copy_s2r_B, tCsB_p[..., k_block], tCrB_copy_view[..., k_block])
    cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)
```

执行时序：

```
时间 →   0      50    100   150   200   250
k_block=0: [ldmatrix A][ldmatrix B][ GEMM  ]
            ↑ LSU 忙        ↑ MMA 忙
            MMA 空闲!       LSU 空闲!

k_block=1: [ldmatrix A][ldmatrix B][ GEMM  ]
                              ↑ 等 k_block=0 的 gemm 完成才开始

问题:
  - ldmatrix 期间：MMA Unit 完全空闲（浪费）
  - GEMM 期间：LSU 完全空闲（浪费）
  - 两个最重要的执行单元轮流工作，从不同时
```

**根本原因**：`ldmatrix(k_block)` 和 `gemm(k_block)` 操作的是**同一个寄存器槽** `tCrA[k_block]`，存在数据依赖，必须串行。

### 1.3 寄存器流水线的解法

**思路**：让 `ldmatrix(k_block+1)` 和 `gemm(k_block)` 并行——它们操作**不同的寄存器槽**，无数据依赖！

```
V6 的执行时序:

时间 →   0      50    100   150   200
k_block=0: [ldmatrix A[1]][ldmatrix B[1]]
            ↑ LSU 在加载 tCrA[1]
                    [  cp.async A  ]
                           [ GEMM 0 ]    ← 用 tCrA[0]（上次预取的）
                                   [cp.async B]

k_block=1: [wait/sync][ldmatrix A[0]][ldmatrix B[0]]
                              [ GEMM 1 ]    ← 用 tCrA[1]（k_block=0 时加载的）

关键重叠:
  ldmatrix[1] 与 GEMM[0] 同时执行！
  cp.async(A/B) 与 GEMM 也可能重叠！
  LSU 和 MMA Unit 同时忙碌
```

---

## 第二部分：核心概念详解

### 2.1 "Load Next, Compute Current" 模式

这是 V6 最核心的设计模式，也是所有高性能 GEMM kernel 的标准做法：

```
V5 模式（Load Current, Compute Current）:
  for k_block = 0, 1, ..., n-1:
    load tCrA[k_block]         ← 加载当前
    compute tCrA[k_block]      ← 计算当前（必须等 load 完成）

V6 模式（Load Next, Compute Current）:
  预取: load tCrA[0]            ← 循环前先加载第 0 个

  for k_block = 0, 1, ..., n-1:
    load tCrA[(k_block+1) % n]  ← 加载"下一个"（与下面的 GEMM 并行）
    compute tCrA[k_block]       ← 计算"当前"（用上次加载的数据）
  
为什么没有数据依赖？
  load 操作的是 tCrA[(k_block+1) % n]
  GEMM 操作的是 tCrA[k_block]
  两者是不同的寄存器槽！GPU 可以让 LSU 和 MMA 同时工作。
```

**寄存器槽的使用模式**（`num_k_block=2` 时）：

```
初始预取:  tCrA[0] ← ldmatrix from stage 0

k_block=0:
  ldmatrix → tCrA[1]    （LSU）
  gemm ← tCrA[0]        （MMA，用预取的数据）

k_block=1:
  ldmatrix → tCrA[0]    （LSU，从下一个 stage）
  gemm ← tCrA[1]        （MMA，用 k_block=0 时加载的数据）

下一个 k_tile 的 k_block=0:
  ldmatrix → tCrA[1]    （LSU）
  gemm ← tCrA[0]        （MMA，用 k_block=1 时加载的数据）
```

寄存器槽 `tCrA[0]` 和 `tCrA[1]` 交替被写入和读取，构成一个"寄存器流水线"。

### 2.2 寄存器预取（Register Prefetch）

主循环前必须有一次初始预取，否则第一次 GEMM 没有数据：

```python
# 主循环之前（Prologue 之后）:
tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]   # 指向 stage 0
tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

if num_k_block > 1:
    # 等待 stage 0 的 cp.async 完成（已在 Prologue 中发出）
    cute.arch.cp_async_wait_group(self.num_stages - 2)
    cute.arch.sync_threads()

    # 预取 k_block=0 的数据到寄存器（填充流水线）
    cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
    cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
```

**为什么必须有这次预取？**

```
主循环 k_tile=0, k_block=0 时:
  执行: gemm(k_block=0) 需要 tCrA[0] 的数据
  
如果没有预取:
  tCrA[0] 未被 ldmatrix 写过 → 包含未定义数据 → GEMM 结果错误！

有了预取:
  tCrA[0] 已经包含 stage 0 的 k_block=0 数据
  主循环可以安全地"compute current(0)"
```

**`num_k_block > 1` 的条件**：

当 `num_k_block == 1` 时（`bK == mmaK`，只有 1 个 k_block），寄存器流水线无效——没有"下一个"可以预加载，直接退化为 V5 的行为。

### 2.3 wait/sync 推迟到最后一个 k_block

**V5 的位置**：`wait_group(1)` 在每个 k_tile 迭代的开头。

**V6 的位置**：推迟到 k_block 循环的**最后一个** k_block 执行前。

```python
for k_tile in range(k_tile_count):
    for k_block in cutlass.range(num_k_block, unroll_full=True):

        if k_block == num_k_block - 1:    # ← 最后一个 k_block
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]  # 更新到新 stage
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
            cute.arch.cp_async_wait_group(self.num_stages - 2)   # 等新 stage 就绪
            cute.arch.sync_threads()
        
        # ldmatrix: 如果是 last k_block，从新 stage 加载 k_block_next=0
        k_block_next = (k_block + 1) % num_k_block
        cute.copy(tiled_copy_s2r_A, tCsA_p[..., k_block_next], ...)
        ...
```

**为什么要推迟等待？**

```
最后一个 k_block 的 ldmatrix 需要从"下一个 SMEM stage"读取数据
  → 此时才需要确保下一个 stage 的 cp.async 已完成

前面的 k_block 只读取当前 stage 的数据
  → 当前 stage 早就就绪（在上一轮 k_tile 中等过了）
  → 不需要等，可以继续执行

好处：给 cp.async 更多时间完成
  V5: k_tile 开头立即 wait（cp.async 刚发出没多久）
  V6: 处理完 k_block=0 的 ldmatrix+GEMM 后才 wait（中间多了 ~200 cycles）
      cp.async 有更多时间完成 → 等待时间更短 → stall 更少
```

**时间线对比**：

```
V5 (wait 在开头):
  k_tile i:  [wait_group(1)][sync][cp.async A+B][commit][ldmatrix 0][gemm 0][ldmatrix 1][gemm 1][advance]
              ↑ 这里 wait，cp.async 刚发出不久，可能等很久

V6 (wait 推迟到 k_block=last):
  k_tile i, k_block=0: [ldmatrix 1][cp.async A][gemm 0][cp.async B][commit][advance]
  k_tile i, k_block=1: [→ next stage][wait_group(1)][sync][ldmatrix 0 from next stage][gemm 1]
                          ↑ 这里 wait，距上次 cp.async 已经过了 ~200 cycles，通常已完成
```

### 2.4 指令交错：copy A → GEMM → copy B

V6 将 GMEM→SMEM 的两次 cp.async 拆分，分别放在 GEMM 的前后：

```python
# k_block == 0 时:
if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write])
    # ↑ cp.async A：发出后立即返回，在后台传输

cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)
# ↑ GEMM：使用 MMA Unit，与后台 cp.async A 可能重叠

if k_tile + self.num_stages - 1 < k_tile_count:
    cute.copy(tiled_copy_B, tBgB[..., k_tile_index], tBsB[..., smem_pipe_write])
    # ↑ cp.async B：发出后立即返回，继续在后台传输

cute.arch.cp_async_commit_group()
```

**为什么 A 在前、B 在后？**

```
目标：让 memory 和 compute 指令均匀交错，减少执行单元的"空窗期"

timeline:
  [cp.async A 发出]→ A 在后台传输 →→→→→→→→→→→→→→
  [GEMM]─────────────────────────────
  [cp.async B 发出]→ B 在后台传输 →→→→→→→→

效果：
  - cp.async A 和 GEMM 可能重叠（A 在传输，GEMM 在计算）
  - cp.async B 在 GEMM 后立即发出，不浪费时间
  - A 和 B 都尽早发出，给传输更多时间

如果 A 和 B 都在 GEMM 前发:
  [cp.async A][cp.async B][GEMM]
  A 和 B 争 LSU，然后 LSU 空闲等 GEMM 结束

如果 A 和 B 都在 GEMM 后发:
  [GEMM][cp.async A][cp.async B]
  A 和 B 发出太晚，cp.async 完成时间推迟，下轮 wait 可能需要等更久
```

### 2.5 `cutlass.range(n, unroll_full=True)` —— 编译期完全展开

```python
for k_block in cutlass.range(num_k_block, unroll_full=True):
    if k_block == 0:          # 这是编译期条件，不产生运行时分支
        ...
    if k_block == num_k_block - 1:   # 同上
        ...
```

**与 `range()` 的区别**：

| | `range(n)` | `cutlass.range(n, unroll_full=True)` |
|--|------------|--------------------------------------|
| 展开时机 | JIT 编译时（Python 层面展开）| 显式完全展开，强制 JIT 展开循环体 |
| `if k_block == ...` | 在 JIT 编译时解析 | 在 JIT 编译时解析（编译期常量）|
| 运行时开销 | 可能有循环控制指令 | 零运行时循环控制开销 |
| 生成的 PTX | 可能包含分支 | 无任何运行时分支 |

**对于 `num_k_block = 2` 的展开结果**（伪代码）：

```
# k_block = 0（编译期展开）:
  # NOT last → skip wait/sync
  k_block_next = 1
  ldmatrix A[1] from tCsA_p
  ldmatrix B[1] from tCsB_p
  # IS first → cp.async A
  if k_tile + 2 < k_tile_count:
      cp.async(A next tile → stage[pipe_write])
  # GEMM[0]
  gemm(tCrA[0], tCrB[0], tCrC)
  # IS first → cp.async B + commit + advance
  if k_tile + 2 < k_tile_count:
      cp.async(B next tile → stage[pipe_write])
  k_tile_index += 1
  commit_group()
  pipe_write = pipe_read
  pipe_read = (pipe_read + 1) % 3

# k_block = 1（编译期展开）:
  # IS last → update tCsA_p + wait + sync
  tCsA_p = tCsA_copy_view[..., pipe_read]   # 已推进的 pipe_read
  tCsB_p = tCsB_copy_view[..., pipe_read]
  wait_group(1)
  sync_threads()
  k_block_next = 0
  ldmatrix A[0] from tCsA_p (new stage!)
  ldmatrix B[0] from tCsB_p
  # NOT first → skip cp.async, skip advance
  # GEMM[1]
  gemm(tCrA[1], tCrB[1], tCrC)
```

所有 `if k_block == ...` 条件在编译期解析，生成的 PTX 中没有任何 `branch` 指令。

### 2.6 管道推进时机前移

**关键不同**：V6 在 `k_block==0` 时（即第一个 k_block 的 GEMM 之后）就推进管道指针，而 V5 在整个 k_tile 结束后才推进。

```python
# V5（k_tile 末尾推进）:
for k_tile:
    # ... 所有 k_block 的计算 ...
    smem_pipe_write = smem_pipe_read
    smem_pipe_read = (smem_pipe_read + 1) % num_stages

# V6（k_block==0 时推进，在 GEMM 之后）:
for k_tile:
    for k_block (unrolled):
        ...
        if k_block == 0:
            ...
            smem_pipe_write = smem_pipe_read       # ← k_block=0 时就推进！
            smem_pipe_read = (smem_pipe_read + 1) % num_stages
```

**为什么可以提前推进？**

```
在 k_block=0 结束时:
  - 当前 stage (pipe_read 原始值) 的 k_block=0 数据已经被 ldmatrix 加载到 tCrA[1]
  - k_block=1 的 GEMM 只需要 tCrA[1]（已在寄存器中）
  - 当前 stage 已不再需要被访问（数据在寄存器中）
  → 可以安全地释放当前 stage，让它成为下一个 cp.async 的写入目标

k_block=1 时读取的 smem_pipe_read 已经是新值（下一个 stage）
  → ldmatrix 从新 stage 加载 k_block=0（为下下个 k_tile 准备）
```

**流程验证**（k_tile=0，初始 pipe_read=0, pipe_write=2）：

```
k_block=0:
  ldmatrix A[1], B[1] from tCsA_p (stage 0)   ← 仍然从 stage 0 读
  cp.async A next → stage 2 (pipe_write=2)
  GEMM[0]
  cp.async B next → stage 2
  commit
  pipe_write = 0, pipe_read = 1               ← 推进！

k_block=1:
  tCsA_p = stage[pipe_read=1]                 ← 使用已推进的值，指向 stage 1
  wait_group(1), sync
  ldmatrix A[0], B[0] from stage 1            ← 从 stage 1 加载，为下个 k_tile 准备
  GEMM[1]
```

---

## 第三部分：代码对比 —— V5 vs V6

### 3.1 `__init__` / `_make_smem_layout` / `__call__` 的变化

**完全不变**。V6 所有变化都在 kernel 内部。

### 3.2 kernel 中的变化概览

| Step | V5 | V6 |
|------|----|----|
| Step 1-5（CTA 切分、SMEM、Copy 分区、MMA 分区、ldmatrix retile）| 不变 | 不变 |
| Step 6（Prologue）| 不变 | 不变 |
| **新增：寄存器预取** | 无 | ★ 新增 |
| **Step 7（Mainloop）** | 旧结构 | ★ 完全重构 |
| Step 8（Drain）| 不变 | 不变 |
| Step 9（Epilogue）| 不变 | 不变 |

### 3.3 V6 新增：寄存器预取（Prologue 之后）

```python
# ==================== V6 新增（在 Prologue 之后）====================

# 初始化 SMEM stage 指针（指向 stage 0）
tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]   # stage 0
tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

if num_k_block > 1:
    # 等待 stage 0 加载完成（与 V5 mainloop 开头的 wait 等效）
    cute.arch.cp_async_wait_group(self.num_stages - 2)  # wait_group(1)
    cute.arch.sync_threads()

    # 预取 k_block=0 到寄存器（"填充寄存器流水线"）
    cute.copy(tiled_copy_s2r_A, tCsA_p[None, None, 0], tCrA_copy_view[None, None, 0])
    cute.copy(tiled_copy_s2r_B, tCsB_p[None, None, 0], tCrB_copy_view[None, None, 0])
```

### 3.4 Mainloop 完整对比

```python
# ==================== V5 Mainloop ====================
for k_tile in range(k_tile_count):
    cute.arch.cp_async_wait_group(self.num_stages - 2)
    cute.arch.sync_threads()

    tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
    tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

    if k_tile + self.num_stages - 1 < k_tile_count:
        cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write])
        cute.copy(tiled_copy_B, tBgB[..., k_tile_index], tBsB[..., smem_pipe_write])
    k_tile_index = k_tile_index + 1
    cute.arch.cp_async_commit_group()

    for k_block in range(num_k_block):
        cute.copy(tiled_copy_s2r_A, tCsA_p[..., k_block], tCrA_copy_view[..., k_block])
        cute.copy(tiled_copy_s2r_B, tCsB_p[..., k_block], tCrB_copy_view[..., k_block])
        cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)

    smem_pipe_write = smem_pipe_read
    smem_pipe_read = (smem_pipe_read + 1) % self.num_stages

# ==================== V6 Mainloop ====================
for k_tile in range(k_tile_count):
    for k_block in cutlass.range(num_k_block, unroll_full=True):

        # [最后一个 k_block] 更新 stage 指针，等待新 stage 就绪
        if k_block == num_k_block - 1:
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]  # ← 已推进的 read
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
            cute.arch.cp_async_wait_group(self.num_stages - 2)
            cute.arch.sync_threads()

        # 预加载下一个 k_block（无论是哪个 k_block）
        k_block_next = (k_block + 1) % num_k_block
        cute.copy(tiled_copy_s2r_A, tCsA_p[..., k_block_next], tCrA_copy_view[..., k_block_next])
        cute.copy(tiled_copy_s2r_B, tCsB_p[..., k_block_next], tCrB_copy_view[..., k_block_next])

        # [第一个 k_block] cp.async A（在 GEMM 前发出）
        if k_block == 0:
            if k_tile + self.num_stages - 1 < k_tile_count:
                cute.copy(tiled_copy_A, tAgA[..., k_tile_index], tAsA[..., smem_pipe_write])

        # GEMM（计算当前 k_block，与 ldmatrix next 并行）
        cute.gemm(tiled_mma, tCrC, tCrA[..., k_block], tCrB[..., k_block], tCrC)

        # [第一个 k_block] cp.async B（在 GEMM 后发出）+ 管道推进
        if k_block == 0:
            if k_tile + self.num_stages - 1 < k_tile_count:
                cute.copy(tiled_copy_B, tBgB[..., k_tile_index], tBsB[..., smem_pipe_write])
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()
            smem_pipe_write = smem_pipe_read          # ← 提前推进！
            smem_pipe_read = smem_pipe_read + 1
            if smem_pipe_read == self.num_stages:
                smem_pipe_read = 0
```

---

## 第四部分：两层流水线的完整时间线

以 `num_k_block=2`，`k_tile=0`（初始 `pipe_read=0, pipe_write=2`）为例：

```
执行单元:     LSU                    MMA                   内存子系统
─────────────────────────────────────────────────────────────────────────────

寄存器预取（Prologue 后）:
  wait(1), sync
  ldmatrix A[0] from stage 0                              （stage 0 cp.async 完成）
  ldmatrix B[0] from stage 0

k_tile=0, k_block=0:
  ldmatrix A[1] from stage 0  ←──────────────→  GEMM[0] 用 tCrA[0]
  ldmatrix B[1] from stage 0     并行！         （MMA Unit 忙碌）
  cp.async A → stage 2                                     （后台传输 A）
                                 GEMM[0]
  cp.async B → stage 2                                     （后台传输 B）
  commit; pipe_write=0, pipe_read=1

k_tile=0, k_block=1:
  [tCsA_p → stage 1]
  wait_group(1), sync                                       （等 stage 1 就绪）
  ldmatrix A[0] from stage 1  ←──────────────→  GEMM[1] 用 tCrA[1]
  ldmatrix B[0] from stage 1     并行！         （MMA Unit 忙碌）
                                 GEMM[1]

（下一个 k_tile=1 的寄存器 tCrA[0] 已在 k_block=1 的 ldmatrix 中加载好）
─────────────────────────────────────────────────────────────────────────────
关键重叠点:
  1. ldmatrix[next] 与 GEMM[current]    — 不同寄存器槽，无依赖，LSU+MMA 并行
  2. cp.async A 与 GEMM                 — 异步发出，内存子系统与 MMA 并行
  3. wait_group 时 cp.async 大概率已完成 — 减少了 stall
```

---

## 第五部分：完整数据流

```
GMEM（全局内存）
  mA: (M, K), column-major
  mB: (N, K), column-major

   ↓ Prologue: cp.async tile 0→sA/sB[s0], tile 1→sA/sB[s1]（与 V5 相同）
   ↓ Mainloop k_block=0: cp.async A→sA/sB[pipe_write]（GEMM 前）
   ↓ Mainloop k_block=0: cp.async B→sA/sB[pipe_write]（GEMM 后）
   ↓ 底层: CP.ASYNC.CG.SHARED.GLOBAL

SMEM（共享内存，3D Swizzle 布局，与 V5 相同）
  sA/sB: 逻辑 (128, 32, 3)，三份 buffer

   ↓ 寄存器预取: ldmatrix from sA/sB[stage 0, k_block=0] → tCrA[0]
   ↓ Mainloop: ldmatrix from tCsA_p[k_block_next] → tCrA[k_block_next]

Register（寄存器，两个槽交替使用）
  tCrA[0]: 当 k_block=1 时用于 GEMM；当 k_block=0 时被 ldmatrix 覆盖
  tCrA[1]: 当 k_block=0 时用于 GEMM；当 k_block=1 时被 ldmatrix 覆盖
  tCrC:    FP32 累加器（贯穿所有 k_tile）

   ↓ cute.gemm（每 k_block 一次，与 ldmatrix[next] 并行）

Register（累加器）
  tCrC: 最终 FP32 结果

   ↓ FP32→FP16 + CopyUniversalOp（与 V5 相同）

GMEM（全局内存）
  mC: (M, N), row-major
```

---

## 第六部分：与原版 `tensorop_gemm.py` 的关系

**V6 的 Mainloop 已经和原版基本一致！** 这是整个 V1-V8 系列的重要里程碑。

| 方面 | 原版 | V6 |
|------|------|----|
| "Load Next, Compute Current" 模式 | 相同 | 相同 |
| 指令交错 copy A → GEMM → copy B | 相同 | 相同 |
| wait/sync 推迟到 last k_block | 相同 | 相同 |
| 管道推进在 k_block==0 | 相同 | 相同 |
| `cutlass.range(unroll_full=True)` | 相同 | 相同 |
| 谓词系统（boundary handling）| 有（`pred=tApA`）| 无 → V7 加入 |
| 残差 K 处理 | 有（`residual_k`）| 无 → V7 加入 |
| Epilogue 经 SMEM 中转 | 有 | 无 → V8 加入 |
| Threadblock Rasterization | 有 | 无 → V8 加入 |

原版代码对应位置：第 531-600 行（kernel 内 mainloop 部分）与 V6 的逻辑高度一致。

---

## 第七部分：验证与性能分析

### 7.1 运行 V6

```bash
python tensorop_gemm_v6.py --M 256 --N 256 --K 256
```

### 7.2 用 NCU 对比性能

```bash
# 对比 V5 和 V6 的 Tensor Core 利用率（是否被充分利用）
ncu --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
    python tensorop_gemm_v5.py --M 1024 --N 1024 --K 1024 --skip_ref_check

ncu --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
    python tensorop_gemm_v6.py --M 1024 --N 1024 --K 1024 --skip_ref_check
```

```bash
# 对比 Warp 停顿率（stall 减少说明流水线更充分）
ncu --metrics smsp__average_warp_latency_per_inst_issued.ratio \
    python tensorop_gemm_v5.py --M 1024 --N 1024 --K 1024 --skip_ref_check

ncu --metrics smsp__average_warp_latency_per_inst_issued.ratio \
    python tensorop_gemm_v6.py --M 1024 --N 1024 --K 1024 --skip_ref_check
```

### 7.3 性能分析

```
两层流水线的性能模型（num_k_block=2）:

V5 单次 k_tile 时间（串行）:
  wait(可能stall) + sync + ldmatrix[0] + GEMM[0] + ldmatrix[1] + GEMM[1] + advance
  ≈ stall_time + 2×T_ldmatrix + 2×T_gemm

V6 单次 k_tile 时间（流水线）:
  k_block=0: ldmatrix[1] | cp.async A | GEMM[0] | cp.async B | commit | advance
  k_block=1: (wait≈0) | ldmatrix[0] | GEMM[1]
  ≈ max(T_ldmatrix, T_gemm) × 2 + 极小 stall_time
  
理论加速（相对 V5）:
  如果 T_gemm ≈ T_ldmatrix：加速 ~2×
  实际上 T_gemm >> T_ldmatrix（MMA 很慢，ldmatrix 很快）:
    V5: T_ldmatrix（小）+ T_gemm（大）
    V6: max(T_ldmatrix, T_gemm) ≈ T_gemm
  提升有限，但 wait/sync 的 stall 减少效果明显

V6 达到的状态（理想情况）:
  Tensor Core 几乎 100% 利用率
  SMEM 加载延迟被完全隐藏（ldmatrix 躲在 GEMM 背后）
  GMEM 加载延迟被完全隐藏（cp.async 躲在多个 GEMM 背后）

剩余瓶颈（V6 仍存在）:
  ① 直接 Register→GMEM 的非合并写入（Epilogue）← V8 修复
  ② 矩阵尺寸必须对齐（无谓词系统）             ← V7 修复
  ③ Threadblock 调度不优化（无 Rasterization）  ← V8 修复
```

---

## 第八部分：API 速查表（V6 新增 / 变化的用法）

| API | V5 用法 | V6 用法 | 说明 |
|-----|---------|---------|------|
| `range(n)` | `for k_block in range(num_k_block)` | `for k_block in cutlass.range(num_k_block, unroll_full=True)` | 完全展开，消除运行时分支 |
| `tCsA_p[..., k_block_next]` | `tCsA_p[..., k_block]`（加载当前）| `tCsA_p[..., k_block_next]`（预加载下一个）| Load-next 模式 |
| `cute.gemm(...)` | 紧跟 ldmatrix | ldmatrix 之后（用上次加载的数据）| Compute-current 模式 |
| `cp_async_wait_group` | k_tile 开头 | last k_block 时 | 推迟等待 |
| `cp_async_commit_group + advance` | k_tile 开头 | k_block==0 时（GEMM 之后）| 前移推进 |

---

## 第九部分：常见疑问

### Q1: V5 已经有了 SMEM 流水线，为什么还需要寄存器流水线？

两层流水线解决不同延迟：

```
SMEM 流水线（V5）隐藏: GMEM 延迟（~400 cycles）
  一边计算 tile i，一边从 GMEM 加载 tile i+2

寄存器流水线（V6）隐藏: SMEM 读取延迟（ldmatrix，~20-50 cycles）
  一边执行 GEMM[k_block]，一边 ldmatrix[k_block+1]

两者叠加才能最大化 Tensor Core 利用率。
```

### Q2: 寄存器用量增加了吗？

不增加。V5 和 V6 的寄存器 fragment 大小相同：`tCrA` 的形状为 `(MMA, MMA_M, MMA_K)` = `(8, 4, 2)` —— 这 2 个 k_block 的寄存器槽 **本来就存在**（MMA_K=2 对应 2 个 k_block）。V5 是顺序写入读取，V6 是交错写入读取，占用的物理寄存器数量完全相同。

### Q3: 为什么 `k_block_next = (k_block + 1) % num_k_block` 而不是 `k_block + 1`？

当 `k_block == num_k_block - 1`（最后一个 k_block）时，`k_block_next = 0`。此时 ldmatrix 从**新的 SMEM stage**（即更新后的 `tCsA_p`）加载 `k_block=0` 的数据，为**下一个 k_tile** 的寄存器流水线做准备。取模操作实现了寄存器槽的循环复用。

### Q4: 如果 `num_k_block == 1`（bK 很小），V6 的寄存器流水线还有效吗？

不再有效。当只有 1 个 k_block 时：
- `k_block_next = (0 + 1) % 1 = 0`，即"下一个"就是自身
- ldmatrix 和 GEMM 操作同一个寄存器槽 `tCrA[0]`，存在数据依赖，无法并行
- V6 退化为类似 V5 的行为

这也是代码中有 `if num_k_block > 1:` 条件保护寄存器预取的原因。

### Q5: 指令的发射顺序（ldmatrix → cp.async → GEMM → cp.async）和实际执行顺序一样吗？

发射顺序（代码顺序）≠ 执行顺序。GPU 是乱序发射的：
- 无数据依赖的指令，硬件调度器可以同时发射给不同执行单元
- 指令发射顺序影响调度器的"提示"，但不严格决定并行性
- `cutlass.range(unroll_full=True)` 保证编译器生成最优的指令序列，给硬件最大的调度自由度

### Q6: V6 的管道推进在 k_block==0 时执行，V5 在 k_tile 末尾执行，两者的等效条件是什么？

```
V5: k_tile i 末尾推进
  进入 k_tile i+1 开头时: pipe_read 已是新 stage

V6: k_tile i 的 k_block==0 时推进
  进入 k_tile i 的 k_block=1 时: pipe_read 已是新 stage
  → 在 k_block=1 (last) 的 wait+sync 后，ldmatrix 从新 stage 读取

两者最终效果等价，但 V6 的推进更早（在 GEMM[0] 之后），
给 cp.async 更多时间，减少 k_block=1 时的等待 stall。
```

---

## 第十部分：学习检验

学完 V6 后，你应该能回答：

1. **两层流水线的分工**：SMEM 流水线（V5）和寄存器流水线（V6）分别隐藏什么延迟？为什么单靠一层不够？

2. **Load-Next 模式**：为什么 `ldmatrix(k_block+1)` 和 `gemm(k_block)` 可以并行？如果换成 `ldmatrix(k_block)` 和 `gemm(k_block)` 会怎样？

3. **寄存器预取的必要性**：如果去掉 Prologue 后的寄存器预取（`if num_k_block > 1: ...`），主循环第一次 GEMM 会发生什么？

4. **wait/sync 推迟**：V6 将 `wait_group(1)` 推迟到 `k_block == last` 时执行，相比 V5 在 k_tile 开头执行，减少了多少等待时间（用 k_block 执行时间表示）？

5. **指令交错**：copy A → GEMM → copy B 的顺序安排背后的逻辑是什么？为什么不是 GEMM → copy A → copy B 或 copy A → copy B → GEMM？

6. **管道推进时机**：V6 在 `k_block==0` 的 GEMM 后推进 `smem_pipe_read`，此时 k_block=1 的 ldmatrix 读取的是旧 stage 还是新 stage？为什么可以这样做（旧 stage 的 k_block=1 数据在哪里）？

7. **`unroll_full=True` 的作用**：如果将 `cutlass.range(num_k_block, unroll_full=True)` 改为普通 `range(num_k_block)`，对于 `k_block == 0` 和 `k_block == num_k_block - 1` 的条件判断，生成的 PTX 会有什么不同？

8. **与原版的差距**：V6 之后还缺少哪些原版特性？（列出 3 个）它们将在哪个版本中加入？
