# `kernel.cuh` 控制流（学习版）

> **定位**：走通可编译学习版 `sm90_bf16_gemm_learn` 的控制流。不逐行抠 STSM 地址公式、不展开 PTX 编码。  
> **源码**：同目录 [`kernel.cuh`](./kernel.cuh)（`learn_sm90_bf16::sm90_bf16_gemm_learn`）  
> **Host 发射**：同目录 [`main.cu`](./main.cu)  
> **编译**：`make && ./sm90_bf16_gemm_learn`（默认 `256×256×512`，要 Hopper / sm_90a）  
> **正式版导读**（DeepGEMM 源码，行号对不上）：[`../kernels/08-sm90-bf16-gemm-flow.md`](../kernels/08-sm90-bf16-gemm-flow.md)

**指代（全文）**

| 说法 | 指谁 |
|------|------|
| **本 `.cuh` / 这份 kernel / 行号 Lxxx** | [`kernel.cuh`](./kernel.cuh) |
| **本篇** | 这篇笔记 |
| **正式版** | DeepGEMM `sm90_bf16_gemm.cuh`（本篇不跟它的行号） |

---

## 1. 一句话

一个 CTA = **TMA warp 搬 A/B** + **Math warp 做 WGMMA**，靠 `full` / `empty` 四级环形缓冲重叠；grid 按 SM 数发射，每个 CTA **persistent** 地用 `Scheduler` 反复领 `(m, n)` tile。写回走 STSM → TMA Store。

```text
GMEM A,B  --TMA Load-->  smem_a/b[stage]  --WGMMA-->  reg accum  --STSM-->  smem_d  --TMA Store-->  GMEM D
                         ↑ full/empty 握手（arrive/wait 交换 smem 格） ↑
```

布局是 NT、两边 K-major：`A[M,K]`、`B[N,K]`、`D[M,N]`，`D[m,n] = Σ_k A[m,k] * B[n,k]`。

---

## 2. 这份文件怎么分层

`kernel.cuh` 从上到下三块，**主循环从 L393 开始**。前半是抽出来的 PTX，跟流程时当工具箱。

| 段 | 行 | 内容 |
|----|----|------|
| PTX 工具 | L26–309 | `tma_load_2d` / `tma_store_2d`、`TransactionBarrier`、`WGMMA::wgmma`、`stsm_x2`、寄存器配额 |
| 钉死的数 + `Scheduler` | L311–371 | tile / stage / 线程；线性领 tile |
| **kernel** | L393–632 | `sm90_bf16_gemm_learn`：prologue → TMA / Math 分叉 |
| Host TMA 编码 | L634–691 | `make_tma_a` / `make_tma_b` / `make_tma_d`（`main.cu` 调用） |

没有 JIT、没有 grouped / cluster / merge stages。常量写死，旁支已经删掉，所以没有「本配置不走某某分支」。

---

## 3. 钉死的数（L316–334）

正式版这些是 JIT 模板参数。这里写成 `constexpr`，整份 kernel 只服务这一组。  
默认题 `M=N=256, K=512` 在 `main.cu`，不是下面这些常量。

先看总表，再按常量讲「它管什么」。

| 常量 | 值 | 一句话 |
|------|----|--------|
| `BLOCK_M` | 64 | 一块输出 tile 的行数；也是一条 WGMMA 的 M |
| `BLOCK_N` | 128 | 一块输出 tile 的列数；也是一条 WGMMA 的 N |
| `BLOCK_K` | 64 | 一个 k-block 沿 K 搬/算多长 |
| `kNumStages` | 4 | A/B 环形缓冲有几格（什么是环形，见 §3.4） |
| `kNumMathThreads` | 128 | Math 侧线程数 = 1 个 warpgroup |
| `kNumTMAThreads` | 128 | TMA 侧线程数（为 `setmaxnreg` 凑满 4 warp） |
| `kNumThreads` | 256 | CTA 总线程；`__launch_bounds__` 和 Host `block` |
| `kSwizzleAMode` | 128 | A 的 TMA/WGMMA smem swizzle 宽度（字节） |
| `kSwizzleBMode` | 128 | 同上，给 B |
| `kSwizzleDMode` | 128 | 同上，给 D；不是 `BLOCK_N×2` |

由它们推出来、不单独钉死的：`SMEM_D/A/B_SIZE`（L341–345）、`WGMMA::{M,N,K,kNumAccum}`（L225–229，`static_assert` 对过）。

### 3.1 `BLOCK_M = 64` — 输出 tile 有几行

一个 CTA 一次算 D 的 **64 行**。`Scheduler` 用它切 `num_m_blocks = ceil(M/64)`；TMA 用 `m_idx = m_block * 64` 当 A、D 的行坐标。

它还等于 `WGMMA::M`。一条 `m64n128k16` 正好盖住这 64 行，所以：

- 只需 **1 个** math warpgroup（128 线程），没有「沿 M 再切一刀、两个 wg 合作」；
- `smem_a` 每格是 `64×BLOCK_K×2 = 8 KB`，`smem_d` 高 64 行。

`main.cu` 要求 `M % 64 == 0`，没有收尾行。

### 3.2 `BLOCK_N = 128` — 输出 tile 有几列

一块输出的 **列数**。`num_n_blocks = ceil(N/128)`；TMA 用 `n_idx = n_block * 128`。

它等于 `WGMMA::N`：一条指令沿 N 走满 128，不必在 N 上再拆 MMA。`smem_b` 每格 `128×BLOCK_K×2 = 16 KB`，`smem_d` 宽 128 列。

D 是 N 连续：一行 `128×2 = 256 B`。128B swizzle 装不下整行，所以 Store 必须沿 N 切（见 §3.10）。`N % 128 == 0`。

### 3.3 `BLOCK_K = 64` — 一个 k-block 多长

K 维外层循环的步长：一次 TMA 搬进一格、Math 算完再敲 `empty`。默认题 `K=512` → `512/64 = 8` 个 k-block。

硬件一条 `wgmma` 只走 `K=16`，所以每个 k-block 里发 `64/16 = 4` 条，共用一次 `commit` / `wait<0>`。

A/B 都是 K-major，inner 维就是 K。`64` 个 BF16 = **128 B**，正好一个 128B swizzle atom，所以 A/B 的 TMA Load **各发 1 次**就装满一格，没有「一格拆成多次 copy」。`K % 64 == 0`。

### 3.4 `kNumStages = 4` — 环形缓冲有几格

**能不能优化性能：能，这就是它存在的理由。**  
TMA Load 从 HBM 搬 24 KB 有延迟；WGMMA 算当前格时，下几格可以已经在飞。多格 + `full`/`empty` 让 **Load 和 MMA 重叠**，把搬数的等待藏进计算里。

| 格数 | 行为 | 性能 |
|------|------|------|
| 1（单缓冲） | TMA 写完 Math 才能算，算完 TMA 才能再写 | 搬和算串行，延迟暴露 |
| 4（本配置） | TMA 填 `s` 时 Math 可在算 `s-1`，最多超前约 4 个 k-block | Load 延迟大部分被盖住 |
| 8（一段一格） | 不用覆写，重叠更从容 | smem 不够；即使用得上，占用掉、能驻的 CTA 更少 |

格数太少重叠不够，太多占满 smem、压占用。4 是这份学习版的折中。同一格被第二圈再用时，靠 `phase` 区分「上一圈的 arrive 还是这一圈的」；绕回 0 才翻 `phase`（§8）。`full[s]` / `empty[s]` 各跟一格绑定，不是一条 FIFO 管道。

每多一格 +24 KB（A 8 + B 16）。4 格时 A/B 合计 96 KB，加上 `smem_d` 16 KB，大约 112 KB。这里固定 4，不走正式版那种「stage≥10 再 merge」。

**环形缓冲**（ring / circular buffer）：smem 里只留 **固定的几格** 放 A/B，不是按 k-block 数开一整排。用完最后一格就回到第 0 格覆写。

**「下标走圈」**：下标就是变量 `stage_idx`（0、1、2、3），用来点名「当前用哪一格 `smem_a/b(stage_idx)`」。每个 k-block 做完加一；加到 3 的下一个不是 4，而是回到 0。像钟表时针转一圈，数字只有 0–3，转完再从 0 开始。代码在 `advance_pipeline`（L480）：

```text
stage_idx = (stage_idx == 3) ? 0 : stage_idx + 1
# 等价于 stage_idx = (stage_idx + 1) % 4
```

没有单独的队列对象，也没有 head/tail 指针。**`stage_idx` 模 4 循环** 就是「环形」。

**K 为什么切成 8 段，谁在控制**：8 不是 kernel 里写死的常量，是默认题算出来的。

| 量 | 在哪 | 值 | 管什么 |
|----|------|----|--------|
| 问题的 K | `main.cu` 默认 / kernel 参数 `shape_k` | 512 | 整道题沿 K 有多长 |
| `BLOCK_K` | 本 `.cuh` L320 | 64 | 一次搬/算多长（一个 k-block） |
| `num_k_blocks` | L495 / L539：`ceil_div(shape_k, BLOCK_K)` | `512/64=8` | **外层 for 转几圈** |

一条 TMA + 一格 smem 只能放下 `BLOCK_K=64` 长的 A/B 条带，整道题 `K=512` 必须切成 8 次才能累完。换成 `./sm90_bf16_gemm_learn 256 256 256` 就是 `256/64=4` 段，不必绕第二圈。`kNumStages=4` **不**决定切几段，只决定同时能在 smem 里摊开几段。

8 份 A+B 要 24 KB × 8 = 192 KB，再加上 `smem_d` 会顶满，所以只开 4 格物理空间；第 5 个 k-block 复用第 0 格的地址：

```text
物理格子（一直是这 4 块 smem）
   smem_a/b(0)  smem_a/b(1)  smem_a/b(2)  smem_a/b(3)
        ↑                                     │
        └──────────── stage_idx 回到 0 ───────┘

k-block    0    1    2    3     4    5    6    7     ← 由 K / BLOCK_K 决定有几段
写进格子   0    1    2    3     0    1    2    3     ← 由 kNumStages 决定格子只有 0–3
```

### 3.5 `kNumMathThreads = 128` — 谁在算

WGMMA 必须 **128 线程一个 warpgroup 齐步发**。这 128 人就是 warp 0–3：

- 分界：`warp_idx >= 128/32` → 从 warp 4 起算 TMA 侧；
- prologue 角色也用这个基数：prefetch = warp 4，init barrier = warp 5，发 TMA = warp 6；
- `empty` 的 `init(128/32) = init(4)`：4 个 math warp 各 lane 0 arrive 一次；
- 每线程累加器个数 `64×128/128 = 64`，即 `accum[64]`；
- Math 侧 `reg_alloc<248>`。

### 3.6 `kNumTMAThreads = 128` — 谁在搬（其实几乎没人搬）

真正 `tma_load_2d` 的是 **warp 6 里 1 条线程**。另外 127 人主循环空转。

占满 128 是因为 `setmaxnreg.aligned` **必须 4 个 warp 一组**。TMA 几乎不用寄存器，这 4 个 warp 一起 `dealloc<48>`，才能把预算让给 Math 的 `alloc<248>`。warp 4/5 还顺带干 prologue（prefetch / init barrier），warp 7 只减寄存器、不干活。

### 3.7 `kNumThreads = 256` — CTA 多大

`128+128`。两处用到：

- `__launch_bounds__(256, 1)`：每 SM **只驻 1 个 CTA**。编译器知道不会和第二个 CTA 抢寄存器，才敢按 248/48 分满。
- `main.cu` 的 `block = 256`。

第二个参数 `1` 和 persistent（grid = SM 数）是一套：显式占满一个 SM，而不是丢很多小 block 给驱动排。

### 3.8 `kSwizzleAMode = 128` — A 在 smem 怎么排

单位是 **字节**，不是元素。TMA Load 和 WGMMA 读同一套 128B swizzle：相邻 128B 打进不同 bank，带宽才上得去；描述符的 `layout_type` 也是 B128。

取值来自 A 的 inner 维：K-major，`BLOCK_K × sizeof(bf16) = 64×2 = 128`。`make_tma_a` 里 box inner 收成 `128/2 = 64`，与 `BLOCK_K` 相同，所以一格一次 Load。128B swizzle 还要求矩阵在 smem 的起点 **1024B 对齐**（`smem_buffer` 和各 buffer 尺寸都按这个对齐）。

### 3.9 `kSwizzleBMode = 128` — B 同样

B 也是 K-major，inner 同样是 `BLOCK_K`，所以也是 128B。`make_tma_b`、B 的 WGMMA 描述符用它。A/B 可以选不同档；这份配置两边 inner 一样，就写成一样。

### 3.10 `kSwizzleDMode = 128` — D 选最大合法档，不是整行宽

TMA swizzle 只有 32 / 64 / 128 三档。D 的逻辑一行是 `BLOCK_N × 2 = 256 B`，**没有 256B 档**，所以取最大合法值 128，而不是 `BLOCK_N×2`。

后果在 epilogue（§7.7）：

- 一次 TMA Store 的 N 宽 = `128/2 = 64` 个 BF16；
- `BLOCK_N / 64 = 2`：thread 0 写列 0–63，thread 1 写 64–127；
- STSM 写 `smem_d` 的地址按 128B atom 做 `col ^= row`，TMA Store 按同一 swizzle 反解成逻辑 `[M,N]`。

`make_tma_d` 的 box inner 同样被收成 64。

### 3.11 这组数怎么咬在一起

```text
WGMMA 原子          m64 n128 k16
        │
        ├─ BLOCK_M=64、BLOCK_N=128   → 一条指令盖住整块输出 tile
        ├─ BLOCK_K=64                → 每格 4 条 wgmma
        ├─ kNumMathThreads=128       → 正好一个 warpgroup
        └─ A/B inner = 64×2 = 128    → kSwizzleA/B=128，Load 各 1 次

kNumTMAThreads=128 + kNumMathThreads=128 → kNumThreads=256
kNumStages=4 × (8+16) KB + smem_d 16 KB  → ~112 KB
kSwizzleD=128 < D 一行 256B              → Store 切 2 次
```

改其中任意一个，smem 尺寸、warp 分界、TMA 次数、`accum` 个数都会变。学习版不提供别的组合；要对着别的 tile 看，去正式版的 JIT 寻参。

---

## 4. Host 只做这些（然后才进 kernel）

`main.cu`：

1. 分配 `A/B/D`，填数。
2. `make_tma_a/b/d`（本 `.cuh` L680–691）编三份 `CUtensorMap`。
3. `grid = SM 数`，`block = 256`，动态 smem = `smem_bytes()`（约 112 KB），发射 `sm90_bf16_gemm_learn`。
4. 拷回后用 CPU FP32 累加再转 BF16 对拍。

设备侧参数（L394–397）：`shape_m/n/k` + 三份 `__grid_constant__` tensormap。没有 `grouped_layout`。

`make_tma_2d`（L649）：K-major 时 inner=K、outer=M 或 N。`swizzle=128` 时 TMA box 的 inner 收成 `128/2=64` 个 BF16。所以 A/B 一次 Load 正好一格（`BLOCK_K=64`）；D 的逻辑宽是 128，要发 **2** 次 Store。

---

## 5. Kernel 全景

```text
sm90_bf16_gemm_learn(shape_m/n/k, tensor_map_a/b/cd)

每个 CTA（persistent：grid = num_sms）:
├─ prologue（进 while 之前，做一次）
│   ├─ warp 4 里 elect 1 个线程：prefetch 三份 tensormap
│   ├─ 切分 smem：D | A[4] | B[4] | full[4] | empty[4]
│   ├─ warp 5 里 elect 1 个线程：init barrier
│   ├─ __syncthreads()
│   ├─ TMA 侧 dealloc<48> / Math 侧 alloc<248>
│   └─ 构造 Scheduler；stage_idx=0, phase=0
│
├─ warp 4–7  TMA 侧（主循环里只有 warp 6 的 1 个线程发 TMA）
│   └─ while scheduler.get_next_block(m, n):
│         for 每个 k-block（默认题 8 次）:
│            empty[s].wait(phase^1)
│            tma_load_2d A,B → smem_a/b(s)
│            full[s].arrive_and_expect_tx(24KB)
│            advance_pipeline
│
└─ warp 0–3  Math 侧（1 个 128-thread warpgroup）
    └─ while scheduler.get_next_block(m, n):     // 必须同样推进
          accum[64] = {0}
          for 每个 k-block:
             full[s].wait(phase)
             4× WGMMA::wgmma(..., scale_d=1)
             warpgroup_wait<0>
             empty[s].arrive                 // 仅 lane 0
             advance_pipeline
          STSM accum → smem_d
          TMA Store smem_d → GMEM D
```

prologue 之后 TMA / Math **同时转**，不是一条调用链。`full` / `empty` 是「对面那一列在同一格 `s` 上发的信号」。写回只在一块 tile 的全部 k-block 算完之后做一次。

**图 A — 谁和谁同时跑**

```text
每个 CTA 做一次
    prologue
          ┌─────────┴─────────┐
          ▼                   ▼
   TMA 侧（warp 6）      Math 侧（warp 0–3）
   自己的 while            自己的 while
   领同一块 (m, n)         领同一块 (m, n)
          │                   │
          │   对同一格 smem(s)  │
          │   用 full/empty 握手 │
          │                   │
          │                   └─ 8 个 k-block 都算完
          │                      才 STSM + TMA Store
          └─ 这块的 8 格都填完，再领下一块
```

两侧 **各自** `while (get_next_block)`。一侧漏推，会对不上同一块 `(m, n)`。

**图 B — 一格上的一次握手**

```mermaid
sequenceDiagram
    autonumber
    participant T as TMA 侧
    participant Empty as empty[s]
    participant Slot as smem_a/b(s)
    participant Full as full[s]
    participant M as Math 侧

    Note over T,M: 两边同时进 for 每个 k-block，对着同一格 s

    T->>Empty: wait 这格空了吗
    Note over Empty: 第一圈 4 格初始已空，立刻通过
    T->>Slot: tma_load_2d A,B
    T->>Full: arrive_and_expect_tx（宣布有数据）

    M->>Full: wait 这格有数据了吗
    M->>Slot: 4× wgmma + wait_group
    M->>Empty: arrive（宣布用完）

    Note over M: 8 个 k-block 都握完手之后
    M->>M: STSM → smem_d → TMA Store
```

`full` / `empty` 是 **按 stage 下标的两排 barrier**，不是 FIFO：下标 `s` 指同一格（`smem_a(s)` + `smem_b(s)`）。访问写成函数调用 `smem_a(i)`，不是 `smem_a[i]`（L427–439）。

---

## 6. 一个 CTA 里的 worker

256 线程 = 8 个 warp。编号怎么算见 §7.3。分界在 warp 4：`kNumMathThreads / 32 == 4`。

| warp | worker | 条件 | 职责 |
|------|--------|------|------|
| 0–3 | Math | `warp_idx < 4` → `else`（L520） | WGMMA + epilogue；`reg_alloc<248>` |
| 4 | Prefetch | `== 4`（L408） | prologue：`elect_one_sync` 后 prefetch 三份 tensormap |
| 5 | Barrier init | `== 5`（L448） | prologue：init `full/empty` |
| 6 | TMA Load | `== 6`（L492） | **唯一发 TMA Load** |
| 7 | 让出寄存器 | 无独立工作 | 只 `reg_dealloc<48>`，好让 Math 侧 `alloc<248>` |

TMA 侧占 128 线程，是为了占一个完整 warpgroup 做 `setmaxnreg`（必须 4 warp 一组），不是 4 个 warp 都在拷数据。主循环只盯 **warp 6** 和 **warp 0–3**。

---

## 7. 按源码顺序走

### 7.1 PTX 前半（L26–309，当黑盒）

跟控制流时，知道「谁被谁调用」即可：

| 工具 | 谁用 | 干什么 |
|------|------|--------|
| `tma_load_2d` | TMA 侧 | `cp.async.bulk.tensor` GMEM → smem，完成走 mbarrier `complete_tx` |
| `tma_store_2d` / `tma_store_arrive` / `tma_store_wait` | Math epilogue | Store 走 **bulk-group**，不是 `full`/`empty` |
| `TransactionBarrier` | 两侧 | `init` / `wait(phase)` / `arrive` / `arrive_and_expect_tx` |
| `WGMMA::wgmma` | Math | `wgmma.mma_async ... m64n128k16` SS |
| `warpgroup_arrive` / `commit_batch` / `wait<0>` | Math | 异步三件套 |
| `stsm_x2` | epilogue | `stmatrix.x2` 一次写 4 个 BF16 |
| `warpgroup_reg_alloc/dealloc` | 分叉处 | `setmaxnreg` |
| `named_barrier_sync` | epilogue | `bar.sync`。正式版会把 id 加 6（预留 named barrier）；这里没有那些预留，用传入的 id 本身（L167–170） |

### 7.2 `Scheduler`（L352–371）

```text
next = (++current_iter) * gridDim.x + blockIdx.x
若 next >= 总 tile 数 → false
否则 m = next / num_n_blocks，n = next % num_n_blocks
```

`current_iter` 初值 `-1`，第一次 `++` 后是 0。Host `grid = SM 数`，所以 `gridDim.x` 就是 SM 数。线性拆 `(m,n)`，没有 8/16 L2 swizzle。

默认题 `256×256` → `num_m=4`，`num_n=2`，一共 **8** 块。`blockIdx.x == 0` 的 CTA：`iter=0` 领第 0 块，`iter=1` 领第 `gridDim.x` 块（通常 ≥132，已越界）→ 只算 1 块。SM 很多、tile 很少时多数 CTA 第一轮就越界，骨架仍是 persistent。

### 7.3 `warp_idx` / `lane_idx`（L400–401）

进 prologue 之前，每个线程先记下自己在 CTA 里的坐标：第几个 warp、warp 里第几号 lane。后面所有分工都靠这两个数。

```399:401:kernel.cuh
    // 全 warp 同一份编号，避免各 lane 自己算 threadIdx.x/32 时 diverged move。
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = get_lane_idx();
```

**`warp_idx`**：这个 CTA 里的第几个 warp，取值 0–7（256 线程 / 32）。

语义上 `threadIdx.x / 32` 就够了。外面再包 `__shfl_sync`，是为了让这个值在编译器眼里变成 **uniform**（全 warp 同一份），不是为了把算错的编号改对。

CUDA 文档里 `__shfl_sync(mask, value, srcLane)` 的定义：在一个 warp 内、**不经过 smem**，把 `srcLane` 那条线程的 `value` 直接拷给参与的所有 lane（[Programming Guide — Warp Shuffle](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/05-appendices/cpp-language-extensions.md)）。`mask = 0xffffffff` 表示 32 人必须都执行这条 **intrinsic**（少一个人是 undefined）；`srcLane = 0` 就是「全员拿 lane 0 的值」。

**intrinsic（内建函数）**：看起来像普通 C++ 函数，但**不是** `.cu` 里自己写的库函数，也几乎不会变成一次 `call`。NVCC 认名字，直接降成一条（或几条）硬件 / PTX 指令。`__shfl_sync` → `shfl.sync`，`__syncthreads` → `bar.sync`。Programming Guide 把设备侧这类接口就叫 *Device-Callable APIs and Intrinsics*。和 `sin()` 那种真函数调用不同：没有函数体可跳进去，语义由编译器和 ISA 定死。

文档自己的 TMA 例子也是同一招，变量就叫 `uniform_warp_id`：

```cpp
unsigned int warp_id = threadIdx.x / 32;
unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); // Broadcast from lane 0.
```
（出处：同仓库 `cuda-guide/04-special-topics/async-copies.md` 的 `is_elected()`。）

**不用 `__shfl_sync` 时**，正确写法就是：

```cpp
const uint32_t warp_idx = threadIdx.x / 32;
```

同一 warp 里 32 个 `threadIdx.x` 连续，除以 32 的商本来就相同，**数值结果一样**，后面 `if (warp_idx == 6)` 该进的人还是会进。

**用了的好处**（给 NVCC 看的，不是改算法）：

1. `threadIdx.x` 来自特殊寄存器（S2R），各 lane 自己除一次。编译器往往**证明不了**这 32 个商相等，后面 `if (warp_idx == 4)` 会被当成可能分歧的分支，多一次 **diverged move** / 不敢发 `bra.uni`。
2. shuffle 之后，32 个 lane 的 `warp_idx` 是从**同一条** lane 0 拷出来的。编译器可以把它当 uniform 谓词，分支按「整个 warp 一起走」处理。PTX 里 uniform 控制流比 divergent 快（[PTX ISA §9.5](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.5-divergence-of-threads-in-control-constructs.md)）。
3. 底层是 `shfl.sync.idx`：先等 `membermask` 里的人到齐，再拷寄存器（[PTX `shfl.sync`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.9.6-data-movement-and-conversion-instructionsshflsync.md)）。这里顺便把 32 人齐在这条指令上，但本 kernel 并不靠它做数据同步。

**diverged move**：编译器黑话，不是 CUDA 官方指令名。拆开是 **diverged**（分歧：各 lane 的值 / 控制流不被看成同一份）+ **move**（`mov`，寄存器之间拷一份数）。各 lane 自己算 `threadIdx.x/32` 时，NVCC 会把 `warp_idx` 当成「每线程一份」：可能给不同 lane 分配不同物理寄存器，汇合后再插一串 `mov` 把值挪到后续指令要用的那只寄存器上。shuffle 之后 32 人拿的是同一条源，编译器更愿意放进 **unified register**（全 warp 共用的那只），后面少这些多余 `mov`。源码注释「避免 diverged move」= 少这类分歧后的搬寄存器，不是少一次「错误的移动」。

一句话：不用也能算对；用了是 **逼编译器承认「这是全 warp 同一个编号」**，少 divergent 分支和 diverged move。

后面用它分活：warp 0–3 Math；4 prefetch；5 init barrier；`>=4` 先 `dealloc`；6 唯一发 TMA Load。对应表在 §6。

**`lane_idx`**：当前 warp 里的第几号线程，取值 0–31。`get_lane_idx()` 读 PTX 特殊寄存器 `%laneid`，和 `threadIdx.x % 32` 同值，但不必取模：

```44:48:kernel.cuh
__device__ inline uint32_t get_lane_idx() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}
```

**这条指令在干什么**：`mov.u32 dest, src` 就是「把 32 位数拷到目的寄存器」。源不是内存，是 **`%laneid`**：硬件为每条线程预置的只读特殊寄存器（`.sreg`），内容是「我在本 warp 里的编号」，范围 `0 .. WARP_SZ-1`（现在就是 0–31）。PTX 原文：*A predefined, read-only special register that returns the thread’s lane within the warp.*（[PTX ISA §10.3 `%laneid`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/10-special-registers/10.3-special-registerslaneid.md)）文档给的例子就是 `mov.u32 %r, %laneid;`。

它能读到 lane 号，是因为 **调度器本来就知道每条线程在 32 人里的位置**（SIMT 按 lane 对齐），这个编号一直躺在专用寄存器里，`mov` 只是读出来。不是算出来的，也不是从 smem/GMEM load。`threadIdx.x` 对应的是另一只特殊寄存器 `%tid.x`（CTA 内编号）；1D CTA 里 `%laneid == %tid.x % 32`，直接读 `%laneid` 省一次取模。

内联汇编把「PTX 模板」和「C++ 变量」拆开写，冒号后面列出变量：

```text
asm("mov.u32 %0, %%laneid;" : "=r"(lane));
     └──── 模板字符串 ────┘   └─ 输出列表 ─┘
```

- 冒号右边 `"=r"(lane)`：把 C++ 变量 `lane` 交给编译器，约束 `=r` = 写到一个通用寄存器里（`=` 只写，`r` 寄存器）。编译器会给 `lane` 分配某个寄存器，比如 `%r3`。
- 模板里的 **`%0`** 不是 PTX 语法，是「第 0 个操作数」的占位符：把上面那个寄存器的名字填进来。所以编译后变成 `mov.u32 %r3, %laneid;`，执行完 `%r3` 里就是 lane 号，也就是 C++ 的 `lane`。
- **`%%laneid`**：模板里单独一个 `%` 表示「后面是占位符」（`%0`、`%1`…）。要在 PTX 里写出真正的 `%laneid`，必须把 `%` 写两遍，编译器吃掉一层，发出 `%laneid`。

对应关系：`%0` ↔ 输出列表第 0 项 ↔ `lane`。没有 `%0` 这个硬件寄存器；它只是「请把结果写进我绑的那个 C++ 变量」。`return lane;` 拿的就是这次 `mov` 写进去的值。

这里用在两处：Math 敲 `empty` 时只有 `lane_idx == 0` arrive（L570）；STSM 写 `smem_d` 时用 `lane_idx` 算地址（L596）。

一句话：`warp_idx` 决定**哪一类 warp 干活**，`lane_idx` 决定**这个 warp 里谁真正发指令 / 写哪一段 smem**。

### 7.4 prologue（L403–482）

prologue 的作用是：在 TMA / Math 分叉进主循环之前，整 CTA **做一次**准备，把 tensormap、smem 布局、mbarrier 初值和环形缓冲起点摆好。后面每个 k-block 只握手、搬数、计算，不再切指针或 `init`。

按代码顺序，也是下面各小节的顺序：

1. warp 4 预取三份 tensormap（§7.4.1）
2. 按 `kNumStages` 切出 `smem_d` / A 格 / B 格（§7.4.2）和两排 mbarrier 指针（§7.4.3）
3. warp 5 `init` + `fence_barrier_init`（§7.4.4），再 `__syncthreads` 让全 CTA 对齐（§7.4.5）
4. 划寄存器配额、建 `Scheduler`，`stage_idx = 0`、`phase = 0`（后两步见 §7.4.6）

`warp_idx` / `lane_idx` 在进这段之前就算好了（§7.3）。prologue 之后两侧同时转，见 §5。

#### 7.4.1 prefetch tensormap（L405–413）

```405:413:kernel.cuh
    // tensormap 是 128B 的 CUtensorMap，TMA 指令每次都要读。
    // 先 prefetch 进近层 cache，第一次 cp.async.bulk.tensor 才不会冷 miss。
    // elect_one_sync：当前 warp 32 人里只选 1 人真正发指令。
    if (warp_idx == kNumMathThreads / 32 && elect_one_sync()) {
        prefetch_tma_descriptor(&tensor_map_a);
        prefetch_tma_descriptor(&tensor_map_b);
        prefetch_tma_descriptor(&tensor_map_cd);
    }
    __syncwarp();
```

作用：在第一次 TMA Load/Store **之前**，把三份 128B 的 `CUtensorMap`（`tensor_map_a/b/cd`）拉进近层 cache。TMA 指令（`cp.async.bulk.tensor`）每次**发出**都要读这份描述符。源码里说的「点火」= 一条线程执行这条指令、把拷贝交给硬件 DMA，线程自己不必搬完数据。

不预取的话，第一次搬 tile 会先 **冷 miss 描述符**：cache 里还没有这份 128B `CUtensorMap`（冷 = 第一次用、缓存是空的；miss = 要去更远的内存取）。硬件得先把描述符捞进来，再开始搬 A/B。prefetch 就是提前做这一下。

谁发：只有 **warp 4**（`kNumMathThreads/32 == 4`）里 **1 条线程**。`&&` 会短路：别的 warp 连 `elect_one_sync()` 都不跑。prefetch 发一次就够，32 条线程重复发同一地址是浪费。

`elect_one_sync()`（L51–64）底层是 `elect.sync`：在 `membermask=0xffffffff` 的 32 条线程里选出 **1 个 leader**，leader 的谓词为真、其余为假；同 mask 每次选出同一条线程（确定性）。`elect.sync` 还要求 mask 里的线程都执行到这条指令（[PTX `elect.sync`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.14-parallel-synchronization-and-communication-instructionselectsync.md)）。这里只有 warp 4 的 32 条线程走进去，正好对齐。函数返回值是「我是不是 leader」，当 `if` 的后半段。

`prefetch_tma_descriptor`（L73–76）就是 `prefetch.tensormap [ptr]`：按地址把 tensormap 所在 cache line 拉进来，给后面的 `cp.async.bulk.tensor` 用（[PTX `prefetch.tensormap`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.9.15-data-movement-and-conversion-instructionsprefetchprefetchu.md)）。三份 map 各 prefetch 一次。

`__syncwarp()` 在 `if` **外面**：每个 warp **内部**等齐 32 条线程，不是全 CTA 的 `__syncthreads`。warp 4 刚分歧（1 条线程做了 prefetch，另外 31 条没进 `if`），这里让它们重新汇合。其他 warp 没有走进 `if`，路径相同，这次同步几乎不等待。后面切 smem / init barrier 并不靠「prefetch 已经进 cache」——prefetch 只是提示硬件，不是 `full`/`empty` 那种生产者-消费者屏障。

#### 7.4.2 SMEM 布局与 1024B 对齐（L340–349、L415–437）

SMEM 布局和 `kNumStages` 有关（§3.4）：环形缓冲有几格，A/B 就各开几份，barrier 也是 `2 × kNumStages` 个。本配置 `kNumStages=4`，所以 A 4 格、B 4 格、`full`/`empty` 各 4 个。`smem_bytes()` 里是 `kNumStages * (每格 A + 每格 B)`；`smem_b` 的起点要先跳过 `kNumStages` 格 A。改格数会同时改总 smem、B 的基址和 barrier 个数，不是只改循环上界。

尺寸先在文件前部算死，prologue 里再按同一套数切指针：

```341:349:kernel.cuh
constexpr uint32_t SMEM_D_SIZE = constexpr_align(
    BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)), 1024u);
constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);  // 8 KB
constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(nv_bfloat16);  // 16 KB
constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * 2 * sizeof(Barrier);

inline constexpr uint32_t smem_bytes() {
    return SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) + SMEM_BARRIER_SIZE;
}
```

```415:437:kernel.cuh
    // 动态 smem，1024B 对齐：128B swizzle 的 WGMMA 描述符要求矩阵起点 1024B 对齐，
    // 这样 base_offset 才能为 0。布局从低到高：
    //   smem_d          16 KB   写回中转（一块 64×128 BF16）
    //   smem_a[0..3]    32 KB   A 的 4 格环形缓冲，每格 64×64×2 = 8 KB
    //   smem_b[0..3]    64 KB   B 的 4 格，每格 128×64×2 = 16 KB
    //   full[0..3] | empty[0..3]  每格一对 mbarrier，不是数据队列
    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_d = reinterpret_cast<nv_bfloat16*>(smem_buffer);
    auto smem_a = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    };
    auto smem_b = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    };

    auto* barrier_start = reinterpret_cast<Barrier*>(
        smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
```

**「字节对齐」是什么**：一个指针（或一块缓冲的起点）的地址能被 N 整除，就说它对齐到 N 字节。例如对齐 1024，地址的低 10 位必须是 0。硬件按 128B swizzle atom 读写 smem 时，对**矩阵起点**有这种要求；起点歪了，WGMMA 描述符里的地址编码对不上，结果会错或变慢。

**为什么是 1024，不是 128**：本配置 A/B/D 都是 128B swizzle。PTX 的 WGMMA **matrix descriptor** 里有 3 bit 的 `base_offset`。128B swizzle 时，只有矩阵起点落在 **1024 字节边界**上，`base_offset` 才能填 0（本 `.cuh` 的 `make_gmma_desc_k_swizzle128` 就是填 0）。否则要用公式 `base_offset = (pattern start addr >> 7) & 7` 另算。PTX 表（[ISA §9.7.15.5.1.2.2](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md)）：

| swizzle | `base_offset=0` 要求的起点 |
|---------|---------------------------|
| 128B | 1024B 边界 |
| 64B | 512B 边界 |
| 32B | 256B 边界 |

所以要保证：**整块 `smem_buffer` 从 1024B 边界开始，而且后面每块矩阵（D、每一格 A、每一格 B）的起点仍在 1024B 边界上。**

两层一起做：

1. **`extern __shared__ __align__(1024) uint8_t smem_buffer[]`**：动态 smem，大小由 Host `smem_bytes()` 在 launch 时传入。`__align__(1024)` 要求驱动给这块缓冲的**基址**对齐 1024。
2. **每一段的长度也是 1024 的倍数**，这样「基址对齐 + 偏移是 1024 的倍数 ⇒ 下一段起点仍对齐」。

`constexpr_align(a, 1024)`（L33–35）是 `ceil_div(a, 1024) * 1024`：不够 1024 的倍数就向上补到下一个。本配置各段其实已经整除，align 是防以后改 tile 尺寸。

三个乘积都是 **元素个数 × 每元素字节数**。`nv_bfloat16` 是 16 bit，`sizeof = 2`。元素个数来自 §3 钉死的 tile：一块输出是 `BLOCK_M × BLOCK_N`，一个 k-block 的 A 是 `BLOCK_M × BLOCK_K`，B 是 `BLOCK_N × BLOCK_K`。

| 符号 | 源码公式 | 代入本配置 | 字节 | 对齐 1024 |
|------|----------|------------|------|-----------|
| `SMEM_D_SIZE` | `align(BLOCK_M × BLOCK_N × sizeof(bf16), 1024)` | `64×128×2` = 16384，已经整除，align 后仍是 16 KB | 16384 | 是（16×1024） |
| `SMEM_A_SIZE_PER_STAGE` | `BLOCK_M × BLOCK_K × sizeof(bf16)` | `64×64×2` | 8192（8 KB） | 是（8×1024） |
| `SMEM_B_SIZE_PER_STAGE` | `BLOCK_N × BLOCK_K × sizeof(bf16)` | `128×64×2` | 16384（16 KB） | 是 |
| `SMEM_BARRIER_SIZE` | `kNumStages × 2 × sizeof(Barrier)` | `4×2×8` | 64 | 不必。barrier 不是 WGMMA 矩阵 |

- **D**：写回中转，放一整块输出 tile，`64` 行 × `128` 列个 BF16。
- **A 的一格**：一次 TMA 搬进的那条 A，`64` 行 × `64` 的 K。
- **B 的一格**：一次 TMA 搬进的那条 B，`128` 列 × `64` 的 K。B 比 A 宽（`BLOCK_N > BLOCK_M`），所以每格 16 KB，A 每格 8 KB。

`smem_bytes()` = 16 + 4×(8+16) + 0.0625 = **112.0625 KB**，Host 按这个申请动态 smem。

切指针（从 `smem_buffer+0` 往上加，单位字节）：

```text
偏移 0          smem_d           16 KB     写回中转
偏移 16 KB      smem_a(0)         8 KB
偏移 24 KB      smem_a(1)
偏移 32 KB      smem_a(2)
偏移 40 KB      smem_a(3)
偏移 48 KB      smem_b(0)        16 KB
偏移 64 KB      smem_b(1)
偏移 80 KB      smem_b(2)
偏移 96 KB      smem_b(3)
偏移 112 KB     full[0..3] | empty[0..3]   64 B
```

`smem_a` / `smem_b` 是 lambda，不是数组：调用 `smem_a(i)` / `smem_b(i)` 现算第 `i` 格的指针，公式只写一次，TMA 和 Math 不会各算各的偏移。

布局是 **D 整块，然后 A 的 4 格连在一起，再然后 B 的 4 格连在一起**。B 的第 0 格不紧跟 D，中间隔着整段 A。

```427:434:kernel.cuh
    auto smem_a = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    };
    auto smem_b = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    };
```

**`smem_a(i)`**：从 D 的末尾开始，再走 `i` 格 A。

```text
smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE
             └─ 跳过 D ─┘   └─ 第 i 格 A（每格 8 KB）─┘
```

`i=0` → 偏移 16 KB；`i=1` → 16+8=24 KB；一直到 `i=3` → 40 KB。A 的 4 格占满 16–48 KB。

**`smem_b(i)`**：先跳过 D，**再跳过全部 4 格 A**，然后才走 `i` 格 B。中间那一项 `kNumStages * SMEM_A_SIZE_PER_STAGE` 就是「整段 A」：`4 × 8 KB = 32 KB`。没有它的话，`smem_b(0)` 会落到 `smem_a(0)` 上，A/B 叠在一起。

```text
smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE
             └─ 跳过 D ─┘   └──────── 跳过 A 的 4 格 ────────┘   └─ 第 i 格 B（每格 16 KB）─┘
```

`i=0` → 16+32=48 KB（`smem_a(3)` 的下一字节）；`i=1` → 48+16=64 KB；`i=3` → 96 KB。B 的步长是 16 KB，不是 8 KB，因为一格 B 是 `128×64×2`。

和 A 的差别只有「起点多跳一段 A」。两边都是 `基址 + i × 本侧每格大小`，B 的基址 = A 的基址 + 整段 A。

barrier 紧跟在 B 后面（112 KB 起），切法见 §7.4.3。不参与 WGMMA，不对齐 1024 也没关系。

没有这套对齐：`base_offset` 不能再写 0，描述符里的起始地址会偏，WGMMA 读到错误的 smem 排布。TMA 写进同一块 smem，也按 128B swizzle 排；起点对齐后，Load / WGMMA / Store 看到的是同一套布局。

#### 7.4.3 barrier 指针（L438–441）

```438:441:kernel.cuh
    auto* barrier_start = reinterpret_cast<Barrier*>(
        smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto full_barriers = [&](uint32_t i) { return barrier_start + i; };
    auto empty_barriers = [&](uint32_t i) { return barrier_start + kNumStages + i; };
```

这段**不 init**，只是在 smem 里标出两排 mbarrier 的地址。每个 `Barrier` 占 8 字节（里面一个 `uint64_t`），一共 `2 × kNumStages` 个，紧挨着排。

**`barrier_start`**：D + 全部 A + 全部 B 之后的第一字节。`kNumStages * (A每格 + B每格)` 一次跳过环形缓冲里所有数据格（本配置 `4×(8+16)=96 KB`），再加上 `SMEM_D_SIZE` 的 16 KB，所以从 112 KB 起。和 `smem_bytes()` 里数据部分的算法相同。

**两排、不是一个数组随便用**：先 `kNumStages` 个 `full`，再 `kNumStages` 个 `empty`。指针按 `Barrier` 个数加，不是按字节加（`+ i` 会自动 ×8）。

```text
barrier_start
  full(0) full(1) full(2) full(3) empty(0) empty(1) empty(2) empty(3)
  └──────── kNumStages 个 full ────────┘  └──────── kNumStages 个 empty ────────┘
```

后文把每个 `Barrier`（一个 mbarrier）叫一扇**门**：线程可以在上面 `wait` / `arrive`，拷贝引擎也可以在上面记账。不是 smem 数据格本身，也不是 CTA 入口。

- `full_barriers(i)` = `barrier_start + i`：第 `i` 格的「有数据」那扇门。
- `empty_barriers(i)` = `barrier_start + kNumStages + i`：先跨过整排 full，再到第 `i` 个 empty。没有 `+ kNumStages`，`empty(0)` 会踩在 `full(0)` 上。

下标 `i` 和 `smem_a(i)` / `smem_b(i)` 是同一格：TMA 填完第 `i` 格敲 `full(i)`，Math 用完敲 `empty(i)`。同样随 `kNumStages` 变：格数变了，两排的长度和 empty 的起点都要变。

#### 7.4.4 barrier 初值（L443–457）

```450:458:kernel.cuh
    if (warp_idx == kNumMathThreads / 32 + 1 && elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers(i)->init(1);
            empty_barriers(i)->init(kNumMathThreads / 32);
        }
        fence_barrier_init();
    }
    __syncthreads();
```

作用：把上一节切出来的 8 个 `Barrier` **变成可用的 mbarrier**。没 `init` 就 `wait`/`arrive` 是 undefined（[PTX `mbarrier.init`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md)）。`init` 写完后，拷贝引擎靠本节的 `fence_barrier_init` 看见初值；CTA 里其他线程靠下一节 `__syncthreads` 看见初值。

谁跑：只有 **warp 5**（`128/32+1`）里 **1 条线程**（又是 `elect_one_sync`）。`init` 对每个对象做一次就够，32 条线程重复 init 同一地址是 undefined。

`init(N)` → `mbarrier.init.shared::cta.b64`：设置「要凑满 **N 次 arrive** 才翻转相位」。N 不是「这个 CTA 有多少线程」，而是 **后面真正会敲 arrive 的次数**。

**「相位」和代码里的 `phase`：同一件事情的两面，不是两个无关的词。**

- **硬件相位**：每个 mbarrier 里面的轮次计数，PTX 就叫 *phase*（[ISA §9.7.13.15.4](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md)）。表示「这扇门已经被成功用过几轮」，取值 0、1、2、3…。凑满 N 次 arrive（`full` 还要 tx 字节减到 0）后，**当前这一轮完成**，硬件把相位加一，到达计数重置回 N，同一扇门立刻用于下一轮。不用销毁再建。
- **软件变量 `phase`**（L477，§7.4.6、§8）：kernel 自己维护的 **0 或 1**，传给 `wait(phase)` / `wait(phase^1)`。底层是 `mbarrier.try_wait.parity`，只看硬件相位的**最低位**（奇偶）。所以它不是另一套同步，而是「我现在要等的是偶数轮还是奇数轮」。

环形缓冲里同一格 smem 会反复用（第 0 格先给 k-block 0，绕一圈又给 k-block 4）。如果 `wait` 不区分轮次，Math 可能把「上一圈 TMA 已经 arrive 过」当成「这一圈也到齐了」。`advance_pipeline` 在 `stage` 绕回 0 时 `phase ^= 1`，四个格子一起进入下一圈的奇偶，和硬件相位加一后的最低位对齐。

后文说「相位」时，指硬件那一轮次；写成代码字体 `` `phase` `` 时，指这个 0/1 变量。

`init` 之后当前相位是 0、到达计数是 N。和 §6 的分工对上：

```text
warp 0–3  Math   128 线程一起 WGMMA；用完一格后，每 warp 只有 lane 0 敲 empty
warp 5    只负责 init（本段）
warp 6    1 条线程发 TMA；搬完敲一次 full（arrive_and_expect_tx）
warp 4、7 主循环不敲这两种 barrier
```

**`full` 为什么是 `init(1)`**  
`full` 的意思是「这格数据到齐了，Math 可以算」。生产者只有 **1 条线程**：warp 6 里 `elect_one_sync` 选中的那条，每个 k-block 对这一格发完 A、B 两次 `tma_load_2d` 之后，敲 **一次** `arrive_and_expect_tx`（L516）。没有第二条线程再 arrive。所以要凑的 arrive 次数是 1。  
（字节减到 0 是 `expect_tx` 另一条线：硬件 `complete_tx` 负责，不计入这个 N。）

如果误写成 `init(4)` 或 `init(128)`，Math 会永远等另外 3 / 127 次不会到来的 arrive。

**`empty` 为什么是 `init(kNumMathThreads/32)` = `init(4)`**  
`empty` 的意思是「这格算完了，TMA 可以覆写」。消费者是 **整个 math warpgroup**：warp 0–3 共 128 线程必须齐步做完 WGMMA，格子才真正空闲。不能只等 1 次 arrive——warp 0 算完不代表 warp 1–3 也算完，TMA 提前覆写会踩还在读的 smem。

128 条线程都 `arrive` 也能工作，但浪费，而且 `init` 要写成 128。约定是 **每个 math warp 只让 lane 0 敲一次**（L570：`if (lane_idx == 0)`）。4 个 warp × 1 次 = **4**，所以 `init(4)`。`kNumMathThreads/32` 就是「Math 侧有几个 warp」，以后若改成 256 个 math 线程，这里会变成 8，和分工仍对齐。

如果误写成 `init(1)`，某一个 math warp 的 lane 0 先敲完，TMA 就会以为整格可用，可能盖掉另外 3 个 warp 还在读的数据。

| barrier | 谁 wait | 谁 arrive | arrive 几次 | `init(N)` |
|---------|---------|-----------|-------------|-----------|
| `full` | Math 128 线程（整 warpgroup 一起 `wait`） | 仅 warp 6 的 1 条线程 | 1 | **1** |
| `empty` | TMA 那 1 条线程 | warp 0–3 各 lane 0 | 4 | **4** |

下标 `i` 仍是同一格：`full(i)` / `empty(i)` 管 `smem_a(i)`+`smem_b(i)`。循环 `i < kNumStages`，格数变了这里一起变。

init 完的相位让 TMA 第一圈的 `empty.wait(phase^1)` **立刻通过**（格子视为空闲，还没有 Math 用过）。这不是再 arrive 一次，是初值就表示「已空」。

`fence_barrier_init()`（L162–164）的作用是：让本线程刚做完的 8 次 `mbarrier.init`，对 TMA 拷贝引擎可见。

GPU 上线程自己写 smem，和 TMA 硬件去改同一块 smem，走的是两条通路，默认不保证「我写完了你马上能读到」。`mbarrier.init` 是 warp 5 那条线程在**自己的通路**上把 8 个 barrier 写好。稍后 TMA 搬完 A/B，**拷贝引擎**会去同一个 `full` barrier 上记账：每写完若干字节就减去对应数量，减到 0 且 arrive 凑齐，Math 的 `wait` 才过。这条记账发生在拷贝引擎的通路上，不是那条线程再执行一条普通「往 smem 里存一个数」。

中间没有这道 fence，拷贝引擎可能还看见「没 `init` 过的 barrier」，对着垃圾状态记账，行为未定义。`fence.mbarrier_init.release.cluster` 的意思就是：本线程刚才那些 `init` 已经提交，另一条通路可以开始用这些 barrier 了（[PTX `fence.mbarrier_init`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.4-parallel-synchronization-and-communication-instructionsmembarfence.md)）。它**只**保证 `init` 的可见性，不管 A/B 数据搬没搬完。

文档别处若出现这些词，和本段是同一回事：拷贝引擎那条通路有时叫 **async proxy / 异步代理**；搬完字节后在 barrier 上减数叫 **`complete_tx`**；线程自己写 smem 叫普通 **`st`（store）**。这里读到这里不必先记这些名字。

#### 7.4.5 `__syncthreads()`（L458）

`__syncthreads()` 的作用是：让 CTA 里**所有线程**等到 warp 5 那条线程把 `init` + `fence_barrier_init` 做完，再往下走。

它和上一节的 mbarrier **目的连着、机制不同**：

| | `fence_barrier_init` | `__syncthreads` | 主循环里的 `full` / `empty` |
|--|---------------------|-----------------|------------------------------|
| 谁对谁可见 / 谁等谁 | 本线程的 `init` → **拷贝引擎** | warp 5 那条线程 → **CTA 其余线程** | TMA 与 Math **反复**握手同一格 |
| 做几次 | prologue 一次 | prologue 一次 | 每个 k-block 都做 |
| 是不是 mbarrier | 否（只发布 `init`） | 否（CTA 线程集合点，`bar.sync`） | 是 |

没有它，Math / TMA 线程可能已经跑到主循环去 `wait` / `arrive`，而那 8 个 mbarrier 还没 `init`。它**不能**代替后面的 `full` / `empty`：`__syncthreads` 不会告诉 Math「这一格数据到齐了」，也不会告诉 TMA「这一格算完了」。

写在 `if` **外面**：256 条线程都要进这个集合点。写进 `if` 里，只有 warp 5 那一条线程会到，其余线程永远等不到，整 CTA 卡死。这是 prologue 里唯一的全 CTA 同步（无 cluster）。§7.4.1 的 `__syncwarp` 只收齐一个 warp，范围更小。

#### 7.4.6 pipeline（L477–482）

```text
stage_idx = 0, phase = 0

advance_pipeline(k_block_idx):
    k_block_idx++
    stage_idx = (stage_idx == 3) ? 0 : stage_idx + 1
    phase ^= (stage_idx == 0)     // 只有绕回 0 才翻奇偶
```

`phase` 是 mbarrier 的奇偶轮次：同一格被复用时，要等的不再是上一圈那次 arrive。

### 7.5 TMA 侧（L484–519）

只有 `warp_idx == 6 && elect_one_sync()` 进入循环。

对每一块 `(m_block_idx, n_block_idx)`，`num_k_blocks = ceil(K/64)`（默认 8）：

1. `empty[s]->wait(phase ^ 1)`：等 Math 释放。第一圈 `phase==0`，等相位 1；刚 init 完视为空闲，**立刻过**。
2. 坐标：`m_idx = m*64`，`n_idx = n*128`，`k_idx = k*64`。TMA 是 K-major 2D：`crd0=K`，`crd1=M` 或 `N`。
3. `tma_load_2d` A、B 进 `smem_a(s)` / `smem_b(s)`。一条线程点火，拷贝引擎自己搬。
4. `full[s].arrive_and_expect_tx(8KB+16KB=24576)`：硬件 `complete_tx` 减到 0 后，Math 的 `full.wait` 才过。发出后本线程立刻去下一格，不在这里空等。

循环第三段写 `advance_pipeline`，所以是「这个 k-block 做完再转格 / 转相」。

### 7.6 Math 侧主循环（L520–572）

`reg_alloc<248>` 之后，对着 **stage 0** 建一次 WGMMA 描述符（L529–532），低 32 位（lo）用 `__shfl_sync` 广播。`math_wg_idx` 恒为 0（只有 1 个 math warpgroup）。之后每个 k-block 只改 lo：加上 `stage_idx * (每格字节 / 16)`，让描述符指到当前格。

对每一块 tile：`accum[64] = {0}`。循环里一律 `wgmma(..., 1)`，从第二个 k-block 起往已有结果上累加。

```text
full[s].wait(phase)
warpgroup_fence_operand(accum)
warpgroup_arrive()
for k in 0..3:                    # BLOCK_K=64，WGMMA::K=16
    改 a_desc / b_desc 的 lo       # 指向这一小步的 smem 偏移
    WGMMA::wgmma(a_desc, b_desc, accum, 1)
warpgroup_commit_batch()
warpgroup_fence_operand(accum)
warpgroup_wait<0>()
empty[s].arrive()                 # 仅 lane 0
advance_pipeline
```

4 个 math warp × 各 lane 0 敲 1 次 = `empty` 的 `init(4)`。

### 7.7 Epilogue（L574–625）——在 Math 侧

K 走完、`accum` 里是这块 `64×128` 的 FP32：

1. `tma_store_wait<0>`：等**上一块 tile** 的 TMA Store 结束（下一轮还要用同一块 `smem_d`）。只有发 Store 的 2 条线程 wait（`threadIdx.x < 2`）。
2. `named_barrier_sync(128, 0)`：全体 math 对齐后再 STSM。
3. FP32 → `nv_bfloat162`（一个寄存器装 2 个 BF16）→ `stsm_x2` 一次写 4 个 BF16 进 `smem_d`。地址里的 `col ^= row` 是 128B bank swizzle，本篇当黑盒；TMA Store 按同一 swizzle 反解成逻辑 `[M,N]`。
4. `tma_store_fence`（STSM 的 shared proxy → TMA 的 async proxy）+ 再一次 named barrier。
5. thread 0 / 1 各发一次 `tma_store_2d`：沿 N 切成 `0..63` 和 `64..127`。坐标是全局 `(n, m)`，map 是 `tensor_map_cd`。然后 `tma_store_arrive()`。

Store **不**走 `full`/`empty`。完成跟踪：`arrive` 提交当前 bulk-group，下一块开头的 `wait<0>` 等到飞行组数为 0。`(stage, phase)` 跨 tile **接着转，不重置**。

---

## 8. 一张时间线：一块 tile、8 个 k-block

默认题 `K=512`，smem 只有 4 格：

```text
k-block  0  1  2  3    4  5  6  7
stage    0  1  2  3    0  1  2  3
phase    0  0  0  0    1  1  1  1    ← 绕回 stage 0 时翻转
```

| k-block | stage | phase | TMA 在等 | Math 在等 |
|---------|-------|-------|----------|-----------|
| 0 | 0 | 0 | `empty[0]` 相位 1（初值，立刻过） | `full[0]` 相位 0 |
| 1 | 1 | 0 | `empty[1]` 相位 1 | `full[1]` 相位 0 |
| 2 | 2 | 0 | `empty[2]` 相位 1 | `full[2]` 相位 0 |
| 3 | 3 | 0 | `empty[3]` 相位 1 | `full[3]` 相位 0 |
| 4 | 0 | 1 | `empty[0]` 相位 0（等 Math 用完第一圈） | `full[0]` 相位 1 |
| 5 | 1 | 1 | `empty[1]` 相位 0 | `full[1]` 相位 1 |
| 6 | 2 | 1 | `empty[2]` 相位 0 | `full[2]` 相位 1 |
| 7 | 3 | 1 | `empty[3]` 相位 0 | `full[3]` 相位 1 |

同一时刻：TMA 已经在填 `s+1`（或下一圈的 `s`），Math 还在算当前 `s`。4 格让 TMA 最多超前约 4 个 k-block。

---

## 9. Persistent：差在哪两行

不是新指令，是 **tile 归属方式**。

| | 非 persistent | 这份 kernel |
|--|--|--|
| **Host grid** | `<<<(M/BM)*(N/BN), 256>>>` | `<<<num_sms, 256>>>`（`main.cu` L88） |
| **device 怎么拿到 `(m,n)`** | `blockIdx.x` 除/模一次，算完退出 | `while (scheduler.get_next_block(...))`（TMA L494、Math L534） |
| **`blockIdx.x` 的含义** | 「我是第几块输出 tile」 | 「我是第几号常驻 CTA」 |

没有名为 `persistent` 的关键字；看到 **`grid = num_sms` + `while (get_next_block)`** 就是。同一 CTA 上，上一块的 TMA Store 和下一块的 Load / WGMMA 可以重叠（靠 epilogue 开头的 `tma_store_wait`）。

---

## 10. 跟读检查清单

对着本 `.cuh` 能口述这些，流程就算过了：

- [ ] Host 为什么 `grid = num_sms`，CTA 里为什么有两套 `while (get_next_block)`
- [ ] warp 4 / 5 / 6 / 7 各做一次什么；主循环里真正干活的是谁
- [ ] `smem` 从低到高：D、A×4、B×4、full×4、empty×4；访问是 `smem_a(i)` 不是 `smem_a[i]`
- [ ] 一拍握手：`empty.wait → load → full.arrive_tx` / `full.wait → wgmma → empty.arrive`
- [ ] 第一个 k-block 的 `empty.wait(phase^1)` 为什么立刻过
- [ ] `stage` 绕回 0 时 `phase` 才翻转；第 5 个 k-block（下标 4）起 TMA 必须等 Math 释放
- [ ] Store 在 Math 分支末尾，用 `tensor_map_cd`，不走 `full`/`empty`；沿 N 发 2 次

建议对照着读 **L484–519（TMA）** 和 **L520–572（Math）**，同一套 `stage` / `phase`。

---

## 11. 相对正式版砍了什么（对照用，不跟正式版行号）

骨架相同。这里已经删掉、本篇也不讲：

| 正式版有 | 这份 kernel |
|----------|-------------|
| JIT 模板 + 启发式搜参 | 常量写死；`nvcc` 直接编 |
| grouped / batched / MN-major | 无 |
| cluster multicast | 无；prologue 用 `__syncthreads` |
| `kDoMergeStages` | 无 |
| `C` reduce-add | 只有覆盖写 D |
| Scheduler 8/16 L2 swizzle，编译期 `kNumSMs` | `gridDim.x` 线性拆 `(m,n)` |
| `BLOCK_M>64` 双 math warpgroup | 无 |
| CUTLASS / CuTe / DeepGEMM 头 | PTX 写在本 `.cuh` 前半 |

要看正式版手段表、JIT、multicast、merge，去 [08-sm90-bf16-gemm-flow.md](../kernels/08-sm90-bf16-gemm-flow.md)，那篇的行号对 `sm90_bf16_gemm.cuh`。
