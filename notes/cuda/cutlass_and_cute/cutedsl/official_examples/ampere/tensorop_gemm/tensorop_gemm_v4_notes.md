# TensorOp GEMM V4 完全指南：cp.async —— 绕过寄存器的异步 GMEM→SMEM 传输

> 本文基于 `tensorop_gemm_v4.py` —— 在 V3 基础上，**只改动 GMEM→SMEM 的拷贝方式**，将同步的 `CopyUniversalOp` 替换为异步的 `CopyG2SOp`（即 `cp.async` 指令）。
>
> **阅读前提**：已理解 V1（基础 MMA）、V2（Swizzle 布局）、V3（ldmatrix 双视图）。

---

## 第零部分：V4 的唯一变化是什么？

V4 相比 V3，**只改了一件事**：GMEM → SMEM 的拷贝方式。

```
V3 的 GMEM → SMEM:
  atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), ...)
  → 底层 PTX: LDG.128 + STS.128（两条指令）
  → GMEM → 寄存器（阻塞等待）→ SMEM
  → 线程必须等待 GMEM 数据到达才能继续

V4 的 GMEM → SMEM:
  atom = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(...), ...)
  → 底层 PTX: CP.ASYNC.CG.SHARED.GLOBAL（一条指令）
  → GMEM → SMEM（硬件 DMA 直接搬，绕过寄存器）
  → 线程不阻塞，可以继续执行后续指令
  → 通过 commit_group + wait_group 控制同步
```

**其他代码（SMEM Swizzle 布局、ldmatrix、MMA、Epilogue）与 V3 完全相同。**

同时，V4 在 Mainloop 中新增了三行同步控制代码：

```python
# V3:
cute.copy(tiled_copy_A, src, dst)
cute.arch.sync_threads()         # 等所有线程的同步拷贝都完成

# V4:
cute.copy(tiled_copy_A, src, dst)    # 发出 cp.async（不阻塞）
cute.arch.cp_async_commit_group()    # ★ 新增：提交这批异步拷贝
cute.arch.cp_async_wait_group(0)     # ★ 新增：等待所有组完成
cute.arch.sync_threads()             # 确保所有线程可见
```

---

## 第一部分：为什么需要 cp.async？—— 同步拷贝的问题

### 1.1 同步拷贝（V3）的执行过程

V3 使用 `CopyUniversalOp`，底层是两条 PTX 指令：

```
同步拷贝的执行流程:

  Step 1: LDG.128 r0, [gmem_addr]
          ← GMEM 读操作，线程发出后必须阻塞等待数据
          ← GMEM 延迟 ~400 cycles
          ← 占用 4 个 32-bit 寄存器 (128 bits = 4 × 32 bits)

  Step 2: STS.128 [smem_addr], r0
          ← 将寄存器中的数据写入 SMEM

时序图 (单个线程):
  发出 LDG ──等待400 cycles──> 数据到达寄存器 ──STS──> 数据进 SMEM
  [阻塞期间线程什么都不能做]
```

**问题**：
1. **寄存器浪费**：每次拷贝需要占用 4 个寄存器作为中转（128线程 × 4寄存器 = 512 个寄存器仅用于数据中转）
2. **线程阻塞**：LDG 等待期间（~400 cycles），线程无法做其他计算
3. **指令冗余**：需要 LDG + STS 两条指令完成一次搬运

### 1.2 异步拷贝（cp.async）的工作方式

`cp.async` 是 Ampere 架构引入的专用异步内存拷贝指令：

```
CP.ASYNC.CG.SHARED.GLOBAL [smem_addr], [gmem_addr], 16

含义:
  CP.ASYNC:        异步拷贝（不阻塞线程）
  .CG:             cache at Global level（只缓存在 L2，不进 L1）
  .SHARED.GLOBAL:  从 GLOBAL（GMEM）到 SHARED（SMEM）
  16:              每次拷贝 16 字节 = 128 bits

工作机制:
  1. 线程发出 CP.ASYNC 指令
  2. 硬件（DMA 引擎）在后台执行 GMEM→SMEM 搬运
  3. 线程立即继续执行下一条指令（不等待数据到达）
  4. 搬运完成时，数据出现在 SMEM 指定位置
  5. 通过 commit_group + wait_group 查询/等待完成状态
```

**优势对比**：

| 特性 | 同步 LDG+STS（V3）| 异步 cp.async（V4）|
|------|------------------|-------------------|
| 寄存器占用 | 需要 4 个寄存器中转 | 零寄存器中转 |
| 线程阻塞 | 阻塞 ~400 cycles | 不阻塞 |
| 指令数量 | 2 条（LDG + STS）| 1 条 |
| L1 缓存占用 | 会缓存 | 不缓存（.CG）|
| 流水线友好 | 差 | 好（V5 基础）|

---

## 第二部分：核心概念 —— commit_group / wait_group 同步机制

这是 V4 最重要的新概念，也是理解 V5 多阶段流水线的基础。

### 2.1 为什么需要同步机制？

`cp.async` 是**非阻塞**的，线程发出后立即返回。但在使用 SMEM 数据之前，必须确认数据已经真正到达 SMEM。这就需要一套"查询完成状态"的机制。

类比快递系统：

```
cp.async A_tile  ← 相当于"下单发货" (非阻塞, 下完单继续做别的)
cp.async B_tile  ← 继续下单

commit_group()   ← 相当于"将这批订单打包为一个批次"
                   （告诉系统：以上这些拷贝属于同一组）

wait_group(0)    ← 相当于"等所有批次的快递都到货了"
                   才能开始用收到的货（读 SMEM 数据）

sync_threads()   ← 确保整个 CTA 的所有线程都看到数据
```

### 2.2 commit_group 详解

```python
cute.arch.cp_async_commit_group()
```

**作用**：将当前所有**未提交**的 `cp.async` 指令打包成一个**异步拷贝组（Group）**。

关键点：
- 每次调用 `commit_group()` 会创建一个新的 Group
- Group 有编号（内部维护一个计数器）
- 没有提交的 `cp.async` 不属于任何 Group，`wait_group` 无法等待它们

```
时间线示例 (V4 单阶段):

k_tile=0:
  cp.async(A_tile_0)  ─┐ 这两个 cp.async
  cp.async(B_tile_0)  ─┤ 属于同一批，还没提交
  commit_group()       ─┘ → 打包为 Group 0，已发出

  wait_group(0)        → 等待 Group 0 完成（未完成组数降为 0）
  sync_threads()       → 全 CTA 同步

k_tile=1:
  cp.async(A_tile_1)  ─┐
  cp.async(B_tile_1)  ─┤
  commit_group()       ─┘ → 打包为 Group 1，已发出

  wait_group(0)        → 等待 Group 1 完成
  sync_threads()
```

### 2.3 wait_group(N) 详解

```python
cute.arch.cp_async_wait_group(N)
```

**作用**：阻塞当前线程，直到"当前未完成的 Group 数量 ≤ N"。

`N` 的含义（关键！）：

```
wait_group(0):
  等待到: 未完成 Group 数 ≤ 0
  即: 所有 Group 都完成了
  使用场景: V4 单阶段（每次迭代必须等当前 tile 完全到达 SMEM）

wait_group(1):
  等待到: 未完成 Group 数 ≤ 1
  即: 只允许 1 个 Group 还在路上
  使用场景: V5 多阶段流水线
    → 可以一边等 Group(i) 到达，一边用 Group(i-1) 计算
    → 实现 GMEM 加载与 MMA 计算的重叠
```

**V4 使用 wait_group(0) 的原因**：

V4 仍然是**单阶段**——只有一块 SMEM buffer。必须等当前 tile 完全写入 SMEM 后，才能开始计算（否则 SMEM 中没有完整数据）。所以每轮循环都用 `wait_group(0)` 全等。

### 2.4 V4 的 Mainloop 时序

```
V3 时序 (同步拷贝):
  k_tile i:  [LDG+STS A][LDG+STS B][sync][ldmatrix+gemm][ldmatrix+gemm][sync]
             |←── 拷贝（阻塞）──→|     |←────── 计算 ──────────────→|

V4 时序 (异步拷贝, 单阶段):
  k_tile i:  [cp.async A][cp.async B][commit][wait(0)][sync][ldmatrix+gemm][ldmatrix+gemm][sync]
             |←─ 发出（不阻塞）─→|  |← 等完成 →|     |←────── 计算 ──────────────→|
```

两者实际执行时间几乎相同（V4 虽然发出不阻塞，但 wait(0) 还是会等），**V4 的直接收益**在于：
1. 节省了寄存器（不需要中转寄存器）
2. 为 V5 建立了 commit/wait 抽象框架

---

## 第三部分：三个新 API 详解

### 3.1 新增 API 总览

| API | 功能 | 位置 |
|-----|------|------|
| `cute.nvgpu.cpasync.CopyG2SOp(cache_mode=...)` | cp.async 的 copy op 类型 | `__call__` |
| `cute.arch.cp_async_commit_group()` | 提交当前批次的异步拷贝 | kernel 内 |
| `cute.arch.cp_async_wait_group(N)` | 等待异步拷贝完成 | kernel 内 |

与 V3 不同，V4 的两个同步 API 在 **kernel 内部** Mainloop 中调用，而 copy atom 的改变在 **`__call__`** 中。

### 3.2 `cute.nvgpu.cpasync.CopyG2SOp(cache_mode=...)` —— cp.async 指令封装

#### 功能

将 PTX 指令 `CP.ASYNC` 封装为 CuTe 的 Copy Operation，作为 `make_copy_atom` 的操作类型，专用于 GMEM → SMEM 的异步拷贝。

名称解析：`CopyG2SOp` = Copy **G**lobal to **S**hared Operation

#### 参数详解

```python
cute.nvgpu.cpasync.CopyG2SOp(
    cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
)
```

**`cache_mode` 参数**：

```
LoadCacheMode.GLOBAL  → PTX 修饰符: .CG (Cache at Global level)
  效果: 数据绕过 L1 cache, 只缓存在 L2
  适用场景: 流式访问（每个数据只用一次）
    → GEMM 的 A/B tile: 加载到 SMEM 后做 MMA，之后不再需要
    → 不用 L1 可以减少对其他数据的驱逐（如 C 矩阵的写回）

LoadCacheMode.ALWAYS  → PTX 修饰符: .CA (Cache at All levels)
  效果: 数据缓存在 L1 和 L2
  适用场景: 同一数据会被反复访问
    → GEMM 场景中通常不用这个
```

#### 与 CopyUniversalOp 的切换

V4 只需把 `__call__` 里的一处 copy atom 从 `CopyUniversalOp` 换成 `CopyG2SOp`：

```python
# V3:
atom_copy = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(),    # ← 同步
    self.ab_dtype,
    num_bits_per_copy=copy_bits,
)

# V4:
atom_async_copy = cute.make_copy_atom(
    cute.nvgpu.cpasync.CopyG2SOp(   # ← 异步
        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
    ),
    self.ab_dtype,
    num_bits_per_copy=copy_bits,    # ← 128 bits，含义相同
)
```

**`num_bits_per_copy=128` 的重要性**：

```
cp.async 支持: 32-bit (4B), 64-bit (8B), 128-bit (16B) 三种粒度

使用 128-bit 的原因:
  1. 最大化 GMEM 带宽利用率（单次拷贝越大，每次指令的带宽效率越高）
  2. 128-bit = 16 字节 = SMEM bank 行的宽度 → 最优 bank 利用
  3. 每个线程拷贝 16 字节，128 个线程 × 16 字节 = 2048 字节/次
     A tile = 128 × 32 × 2B = 8192 字节，需要 4 次迭代 (CPY_K=4)
     
如果使用 32-bit (4 字节/线程):
  需要 16 次迭代才能覆盖 A tile
  指令数量增加 4 倍，开销更大
```

#### 为什么切换 copy atom 不需要修改其他代码？

这正是 CuTe 抽象层的价值：

```
CuTe 的 copy 框架将"用什么指令传输"与"谁传输什么数据"分离:

make_copy_atom(op, dtype, bits):
  → 定义: 一个线程执行一次传输的单元（指令 + 数据宽度）

make_tiled_copy_tv(atom, thread_layout, value_layout):
  → 定义: 整个 CTA 如何协同完成一次完整 tile 的传输

partition_S / partition_D:
  → 定义: 每个线程负责哪些数据

cute.copy(tiled_copy, src, dst):
  → 执行: 调用底层指令完成传输

只要 thread_layout 和 value_layout 不变（确保每个线程传输相同数量的数据），
切换底层 op（CopyUniversalOp ↔ CopyG2SOp）不会影响上层代码。
```

### 3.3 `cute.arch.cp_async_commit_group()` —— 提交异步拷贝批次

#### 功能

将当前所有**未被提交**的 `cp.async` 指令打包为一个新的**异步拷贝组（Async Copy Group）**，并将该组标记为"已提交"。

#### 使用规则

1. 每次 `commit_group()` 只打包"此次调用之前"发出的未提交 `cp.async`
2. 调用后，这批拷贝构成一个独立的 Group，可被 `wait_group` 独立等待
3. 如果没有未提交的 `cp.async`，调用 `commit_group()` 也无害（创建一个空组）

#### 在 V4 中的位置

```python
for k_tile in range(k_tile_count):
    cute.copy(tiled_copy_A, tAgA[..., k_tile], tAsA)  # cp.async for A
    cute.copy(tiled_copy_B, tBgB[..., k_tile], tBsB)  # cp.async for B

    cute.arch.cp_async_commit_group()   # ← 打包上面两个 cp.async 为一个组
    cute.arch.cp_async_wait_group(0)    # ← 等待这个组（以及所有之前的组）完成
    cute.arch.sync_threads()
    # 现在 sA 和 sB 已有完整数据，可以安全使用
```

### 3.4 `cute.arch.cp_async_wait_group(N)` —— 等待异步拷贝完成

#### 功能

阻塞当前线程，直到**当前仍在进行中的 Group 数量 ≤ N**。

#### 参数 N 的含义（V4 vs V5）

```
V4 (单阶段, wait_group(0)):

  时刻: 发出 Group 0 → 调用 wait_group(0) → 等待直到 Group 0 完成
        然后才能计算 k_tile 0 的数据
        再发出 Group 1 → wait_group(0) → 等待直到 Group 1 完成
        然后才能计算 k_tile 1 的数据
        ...
  特点: 串行，没有重叠

V5 (多阶段, wait_group(1)):

  Prologue: 提前发出 Group 0 和 Group 1
  主循环:
    wait_group(1) → 等到只剩 1 个 Group 未完成
                    即: Group 0 已完成, Group 1 在路上
    计算 k_tile 0 (使用 Group 0 的数据)
    发出 Group 2 (k_tile 2 的数据)
    ...
  特点: 计算 k_tile i 的同时，k_tile i+1 的数据已在搬运途中
```

**N 的通用规则**：`wait_group(num_stages - 2)` 是多阶段流水线的标准写法。
- 3 阶段：`wait_group(1)`（允许 1 组在路上）
- 2 阶段：`wait_group(0)`（等当前组完成，等同于 V4）

---

## 第四部分：代码对比 —— V3 vs V4

### 4.1 `__call__` 中的变化（核心）

```python
# ==================== V3 ====================
atom_copy = cute.make_copy_atom(
    cute.nvgpu.CopyUniversalOp(),   # ← 同步通用拷贝
    self.ab_dtype,
    num_bits_per_copy=copy_bits,
)

# ==================== V4 ====================
atom_async_copy = cute.make_copy_atom(
    cute.nvgpu.cpasync.CopyG2SOp(  # ← 异步拷贝（cp.async）
        cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
    ),
    self.ab_dtype,
    num_bits_per_copy=copy_bits,   # 128 bits，和 V3 相同
)
```

`__call__` 中其余代码（线程/值布局构造、tiled_copy_A/B 创建、MMA 配置、grid 配置）**完全不变**。

### 4.2 kernel 中的变化（Mainloop）

```python
# ==================== V3 Mainloop ====================
for k_tile in range(k_tile_count):
    # GMEM → SMEM: 同步拷贝（阻塞，等待数据到达）
    cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile], tAsA)
    cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile], tBsB)
    cute.arch.sync_threads()   # 一次同步即可

    for k_block in range(num_k_block):
        # ldmatrix + gemm（和 V4 完全相同，略）
    cute.arch.sync_threads()

# ==================== V4 Mainloop ====================
for k_tile in range(k_tile_count):
    # GMEM → SMEM: 异步拷贝（非阻塞，立即返回）
    cute.copy(tiled_copy_A, tAgA[None, None, None, k_tile], tAsA)
    cute.copy(tiled_copy_B, tBgB[None, None, None, k_tile], tBsB)
    # ★ V4 新增三行 ★
    cute.arch.cp_async_commit_group()   # 提交这批拷贝为一个组
    cute.arch.cp_async_wait_group(0)    # 等待所有组完成（单阶段：全等）
    cute.arch.sync_threads()            # 全 CTA 同步

    for k_block in range(num_k_block):
        # ldmatrix + gemm（和 V3 完全相同）
    cute.arch.sync_threads()
```

**差异只有三行**：`commit_group`、`wait_group(0)`、以及原来的 `sync_threads` 位置不变。

### 4.3 V4 相比 V3 新增的内容汇总

| 新增/修改内容 | 位置 | 说明 |
|-------------|------|------|
| `CopyG2SOp(cache_mode=GLOBAL)` | `__call__` | 替换 `CopyUniversalOp`（唯一修改）|
| `cute.arch.cp_async_commit_group()` | kernel Mainloop | 提交异步拷贝批次 |
| `cute.arch.cp_async_wait_group(0)` | kernel Mainloop | 等待所有组完成 |

kernel 签名与 V3 **完全相同**（`sA_layout: cute.ComposedLayout` 等不变）。

---

## 第五部分：V4 仍是单阶段 —— 与 V5 的关系

### 5.1 V4 为什么"名义上异步，实际上同步"？

```
V4 的单次 k_tile 执行顺序:

  t=0: cp.async A (发出，不阻塞)
  t=1: cp.async B (发出，不阻塞)
  t=2: commit_group()
  t=3: wait_group(0) ← 在这里阻塞，等到数据真正到 SMEM
  t=4: sync_threads()
  t=5: ldmatrix + gemm (开始计算)
  ...

时间线:
  [发出A][发出B][commit][等待数据传输完成...][sync][计算]
                         ↑
                    这段时间线程被阻塞，和 V3 的 LDG 阻塞等价
```

V4 相比 V3 的时延实际上差不多，**V4 的真正收益**是：

1. **寄存器节省**：LDG+STS 需要 4 个寄存器中转（128 bits / 32 bits = 4）；cp.async 零寄存器占用。对于 128 个线程，节省 `128 × 4 × 2 = 1024` 个寄存器（A 和 B 各一份）。节省的寄存器可用于更多 MMA 累加器或其他用途。

2. **指令效率**：一条 CP.ASYNC 替代 LDG + STS 两条，减少指令发射压力。

3. **为 V5 铺路**：建立了 commit_group + wait_group 的同步框架，V5 只需将 `wait_group(0)` 改成 `wait_group(1)` 并增加 Prologue/Drain，就能实现真正的流水线重叠。

### 5.2 V4 → V5 的演进预览

```
V4 (单阶段, 无重叠):
  k_tile 0:  [load A0 B0][wait][sync][compute 0][sync]
  k_tile 1:  [load A1 B1][wait][sync][compute 1][sync]
  k_tile 2:  [load A2 B2][wait][sync][compute 2][sync]

V5 (3阶段流水线, 有重叠):
  Prologue:  [load A0 B0][commit]
             [load A1 B1][commit]
  k_tile 0:  [wait(1)][sync][compute 0 + load A2 B2 commit]
  k_tile 1:  [wait(1)][sync][compute 1 + load A3 B3 commit]
  ...
  Drain:     [wait(0)][sync][compute last tile]

V5 关键变化:
  1. SMEM 变为 3 份 buffer (stages=3)
  2. wait_group(0) → wait_group(1)  ← 允许 1 组在路上
  3. 增加 Prologue 预取 + Drain 排空
```

---

## 第六部分：完整数据流

```
GMEM（全局内存）
  mA: (M, K), column-major
  mB: (N, K), column-major

   ↓ cute.copy(tiled_copy_A/B, ...)
   ↓ 底层: CP.ASYNC.CG.SHARED.GLOBAL  ← ★ V4 变化点 ★
   ↓ 绕过寄存器，直接写入 SMEM
   ↓ 同步: cp_async_commit_group() + cp_async_wait_group(0) + sync_threads()

SMEM（共享内存，Swizzle 布局，与 V2/V3 相同）
  sA: 逻辑 (128, 32)，物理地址经 Swizzle 重排

   ↓ cute.copy(tiled_copy_s2r_A/B, ...)  ← ldmatrix（与 V3 相同）
   ↓ 使用: tCsA_copy_view / tCrA_copy_view（双视图，与 V3 相同）

Register（寄存器）
  tCrA: MMA 视图  /  tCrA_copy_view: Copy 视图（同一组寄存器）

   ↓ cute.gemm(tiled_mma, C, A, B, C)  ← 与 V3 相同

Register（累加器）
  tCrC: FP32

   ↓ FP32 → FP16 + cute.copy(CopyUniversalOp, tCrD, tCgC)  ← 与 V3 相同

GMEM（全局内存）
  mC: (M, N), row-major
```

---

## 第七部分：与原版 `tensorop_gemm.py` 的关系

V4 的 `CopyG2SOp` 与原版（`tensorop_gemm.py` 第 198-204 行）的写法完全一致：

| 方面 | 原版 | V4 |
|------|------|----|
| Copy Op | `CopyG2SOp(cache_mode=GLOBAL)` | 相同 |
| `num_bits_per_copy` | 128 | 相同 |
| commit_group / wait_group | 有（多阶段流水线中使用） | 有（单阶段，wait(0)）|
| wait_group 参数 | `num_smem_stages - 2`（3 阶段 → wait(1)）| 固定 0（单阶段）|
| 线程/值布局结构 | 更通用（支持 row/col-major）| 简化（只支持 col-major）|

---

## 第八部分：验证与性能分析

### 8.1 运行 V4

```bash
python tensorop_gemm_v4.py --M 256 --N 256 --K 256
```

### 8.2 用 NCU 对比寄存器使用量

```bash
# 对比 V3 和 V4 的寄存器使用量（验证 cp.async 的寄存器节省）
ncu --metrics launch__registers_per_thread \
    python tensorop_gemm_v3.py --M 256 --N 256 --K 256 --skip_ref_check

ncu --metrics launch__registers_per_thread \
    python tensorop_gemm_v4.py --M 256 --N 256 --K 256 --skip_ref_check
```

### 8.3 对比 GMEM 加载吞吐

```bash
# 对比 GMEM 带宽利用率
ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum \
    python tensorop_gemm_v3.py --M 256 --N 256 --K 256 --skip_ref_check

ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum \
    python tensorop_gemm_v4.py --M 256 --N 256 --K 256 --skip_ref_check
```

### 8.4 性能分析

```
V4 相比 V3 的直接性能提升（单阶段，无流水线时）:
  - 寄存器减少 → 可以更多线程活跃 → Occupancy 提升
  - 指令减少  → 指令发射压力降低
  - L1 不污染 → 其他数据（如 C）的 L1 命中率提升

但这些提升在没有流水线时效果有限，真正的性能飞跃在 V5:
  V5 将 GMEM 加载时延（~400 cycles）完全隐藏在计算中

剩余性能瓶颈（V4 仍存在）:
  ① GMEM→SMEM 与计算不重叠（等完再算）← V5 修复（多阶段流水线）
  ② 无寄存器流水线                    ← V6 修复
  ③ 直接 Register→GMEM 的非合并写     ← V8 修复
```

---

## 第九部分：API 速查表（V4 新增）

| API | 位置 | 参数 | 说明 |
|-----|------|------|------|
| `cute.nvgpu.cpasync.CopyG2SOp(cache_mode=...)` | `__call__` | `LoadCacheMode.GLOBAL` | cp.async 拷贝操作，传给 `make_copy_atom` |
| `cute.nvgpu.cpasync.LoadCacheMode.GLOBAL` | `__call__` | — | 只缓存 L2，对应 PTX `.CG` 修饰符 |
| `cute.arch.cp_async_commit_group()` | kernel | 无参数 | 提交当前批次的 cp.async 为一个 Group |
| `cute.arch.cp_async_wait_group(N)` | kernel | N=0（单阶段）| 等待直到未完成 Group 数 ≤ N |

---

## 第十部分：常见疑问

### Q1: V4 明明是"异步"拷贝，为什么说执行时间和 V3 差不多？

因为 V4 在 `cp_async_commit_group()` 后**立即调用** `cp_async_wait_group(0)` 等待完成。发出后立刻等，等同于同步。真正的"异步"（重叠）需要 V5 中的多阶段流水线：在等某个 group 完成的同时，做另一个 group 对应 tile 的计算。

### Q2: 如果省略 `cp_async_commit_group()`，直接调用 `cp_async_wait_group(0)` 会怎样？

`wait_group(0)` 等待的是**已提交的 Group**，如果没有 commit，未提交的 cp.async 不属于任何 Group，`wait_group(0)` 立即返回（认为已完成），但 SMEM 数据还没到！后续计算会读取到未初始化的数据 → 结果错误。

### Q3: 为什么 `cp.async` 不需要中转寄存器？

`cp.async` 是 GPU 硬件的 DMA（Direct Memory Access）机制：数据由**内存子系统**直接搬运，不经过线程的寄存器文件。与之对比，普通的 LDG 指令必须先将数据写入某个寄存器，再由 STS 将寄存器内容写入 SMEM。

### Q4: `cache_mode=GLOBAL`（即 `.CG`）和默认的 `.CA` 的区别是什么？

```
.CA (Cache at All levels): 缓存进 L1 + L2
  适用: 数据会被反复访问（时间局部性强）
  缺点: 污染 L1，可能驱逐其他有用数据

.CG (Cache at Global level): 只缓存在 L2，绕过 L1
  适用: 流式访问（每个数据只用一次）
  优点: L1 不被污染，利于其他数据的 L1 命中
  → GEMM 的 A/B 矩阵 tile 是典型的流式访问，使用 .CG 更优
```

### Q5: V4 之后，SMEM 数据的同步还需要 `sync_threads()` 吗？有了 `wait_group` 不够吗？

需要，两者作用不同：

```
cp_async_wait_group(0):
  确保"当前线程"看到自己发出的 cp.async 已完成
  但不保证其他线程的 cp.async 也完成了！

sync_threads():
  确保 CTA 内所有线程的 cp.async 都完成
  并且所有线程都看到 SMEM 的最新状态

必须两者都用:
  wait_group(0)  → 等我自己发出的拷贝完成
  sync_threads() → 等所有线程发出的拷贝完成，并广播给所有人
```

### Q6: V4 能单独使用（不搭配 V2 Swizzle 和 V3 ldmatrix）吗？

可以，这些优化是正交的（独立的）。但最佳性能需要三者配合：
- V2 Swizzle 保证 ldmatrix 没有 bank conflict
- V3 ldmatrix 保证 SMEM→Reg 最优
- V4 cp.async 保证 GMEM→SMEM 节省寄存器（V5 进一步重叠）

---

## 第十一部分：学习检验

学完 V4 后，你应该能回答：

1. **cp.async 的路径**：同步 LDG+STS 和异步 CP.ASYNC 各经过哪些内存层次？各自的寄存器开销是多少？

2. **commit_group 的必要性**：如果去掉 `commit_group()`，直接调用 `wait_group(0)`，会出现什么问题？

3. **wait_group 的参数**：`wait_group(0)` 和 `wait_group(1)` 分别等待到什么状态？哪个用于 V4，哪个用于 V5？

4. **为什么 V4 是"单阶段"**：虽然 cp.async 是非阻塞的，V4 为什么没有真正的重叠？需要改动什么才能实现重叠？

5. **`num_bits_per_copy=128` 的意义**：为什么不用 32-bit 或 64-bit？从指令数量和带宽两个角度分析。

6. **代码变化定位**：V4 相比 V3，`__call__` 改了哪一行？kernel 里新增了哪三行？哪些代码一行都没改？

7. **与 V5 的关系**：V4 的 `commit_group + wait_group(0)` 是如何演变成 V5 的多阶段流水线的？需要哪些额外改动？
