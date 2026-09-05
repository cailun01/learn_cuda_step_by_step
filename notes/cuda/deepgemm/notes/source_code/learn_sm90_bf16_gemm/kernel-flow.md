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

K 维外层循环的步长：一次 TMA 搬进一格、Math 算完再调用 `empty.arrive()`。`K=512` 时 → `512/64 = 8` 个 k-block。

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
| 0–3 | Math | `warp_idx < 4` → `else`（L523） | WGMMA + epilogue；`reg_alloc<248>` |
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

#### 7.1.1 `TransactionBarrier`（L121–159）

`full` / `empty` 的类型就是它（L336：`using Barrier = TransactionBarrier`）。作用：在 smem 里占住一个 mbarrier，并包上本 kernel 用到的四条操作。来自 CUTLASS `ClusterBarrier` / `ClusterTransactionBarrier`，不是 CUDA 运行时的类。

```121:159:kernel.cuh
struct TransactionBarrier {
    uint64_t barrier_;

    // 来源：barrier.h  ClusterBarrier::init
    __device__ void init(uint32_t arrive_count) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;" ::"r"(arrive_count), "r"(addr));
    }

    // 来源：barrier.h  ClusterBarrier::wait（try_wait.parity 自旋）
    __device__ void wait(uint32_t phase) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        uint32_t ticks = 0x989680;
        asm volatile(
            "{\n\t"
            ".reg .pred P1;\n\t"
            "LAB_WAIT:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
            "@P1 bra DONE;\n\t"
            "bra LAB_WAIT;\n\t"
            "DONE:\n\t"
            "}\n"
            :
            : "r"(addr), "r"(phase), "r"(ticks));
    }

    // 来源：barrier.h  ClusterBarrier::arrive（本 CTA smem）
    __device__ void arrive() const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr));
    }

    // 来源：barrier.h  ClusterTransactionBarrier::arrive_and_expect_tx
    __device__ void arrive_and_expect_tx(uint32_t transaction_bytes) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;"
                     ::"r"(transaction_bytes), "r"(addr));
    }
};
```

**成员 `barrier_`**  
PTX 规定 mbarrier 是 smem 里 8 字节的不透明 `.b64`，官方没有这个字段名。这里用 `uint64_t` 占住那 8 字节，好把 `&barrier_` 交给指令。对象必须落在动态 smem 里（§7.4.3 那两排），不能是普通寄存器上的局部变量。

四个函数都是 `const`：C++ 看起来不改这个 struct，实际通过 PTX 改 smem 里那 8 字节。每个函数先 `cast_smem_ptr(&barrier_)` 得到 smem 地址，再发一条 `mbarrier.*`。

| 函数 | PTX | 作用 | 谁调用 |
|------|-----|------|--------|
| `init(N)` | `mbarrier.init` | 变成可用的 mbarrier，凑满 N 次 `arrive` 才结束当前轮（§7.4.4） | prologue：warp 5 对每个 `full` `init(1)`、每个 `empty` `init(4)` |
| `wait(p)` | `mbarrier.try_wait.parity` 自旋 | 等到标签 `p`（只能 0 或 1）的那一轮结束，§7.5 | TMA：`empty.wait(phase^1)`；Math：`full.wait(phase)` |
| `arrive()` | `mbarrier.arrive` | 记一次到达，不带字节数 | Math：用完一格后 lane 0 调 `empty.arrive()` |
| `arrive_and_expect_tx(bytes)` | `mbarrier.arrive.expect_tx` | 记一次到达，并声明还要等 `bytes` 字节的 `complete_tx` | TMA：两次 Load 之后对 `full` 调，`bytes = 8KB+16KB` |

`wait` 里的 `ticks = 0x989680`（一千万）是 `try_wait` 的 `timeHint`（纳秒）：一次没等到可以挂起一会儿再试，外面包着自旋，直到谓词为真。

### 7.2 `Scheduler`（L352–371）

`Scheduler` 的作用是：Host 按 **SM 数** 发 CTA（不是按 tile 数），每个 CTA 用它反复领取下一块要算的 `(m, n)` tile；没有下一块了就返回 `false`。这叫 **persistent**：CTA 住在一个 SM 上，算完一块再领下一块，而不是「一块 tile 对应一次 kernel 发射」。

下标怎么算：

```text
next = (++current_iter) * gridDim.x + blockIdx.x
若 next >= 总 tile 数 → false
否则 m = next / num_n_blocks，n = next % num_n_blocks
```

`current_iter` 初值 `-1`，第一次 `++` 后是 0。Host `grid = SM 数`，所以 `gridDim.x` 就是 SM 数。线性拆 `(m,n)`，没有 8/16 L2 swizzle。

默认题 `256×256` → `num_m=4`，`num_n=2`，一共 **8** 块。`blockIdx.x == 0` 的 CTA：`iter=0` 领第 0 块，`iter=1` 领第 `gridDim.x` 块（通常 ≥132，已越界）→ 只算 1 块。SM 很多、tile 很少时多数 CTA 第一轮就越界，骨架仍是 persistent。

成员逐项、`get_next_block` 逐步计算、prologue 里怎么构造，见 §7.4.7。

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

这里用在两处：Math 调用 `empty.arrive()` 时只有 `lane_idx == 0`（L570）；STSM 写 `smem_d` 时用 `lane_idx` 算地址（L596）。

一句话：`warp_idx` 决定**哪一类 warp 干活**，`lane_idx` 决定**这个 warp 里谁真正发指令 / 写哪一段 smem**。

### 7.4 prologue（L403–482）

prologue 的作用是：在 TMA / Math 分叉进主循环之前，整 CTA **做一次**准备，把 tensormap、smem 布局、mbarrier 初值和环形缓冲起点摆好。后面每个 k-block 只握手、搬数、计算，不再切指针或 `init`。

按代码顺序，也是下面各小节的顺序：

1. warp 4 预取三份 tensormap（§7.4.1）
2. 按 `kNumStages` 切出 `smem_d` / A 格 / B 格（§7.4.2）和两排 mbarrier 指针（§7.4.3）
3. warp 5 `init` + `fence_barrier_init`（§7.4.4），再 `__syncthreads` 让全 CTA 对齐（§7.4.5）
4. 划寄存器配额（§7.4.6）、建 `Scheduler`（§7.4.7），`stage_idx = 0`、`phase = 0`（§7.4.8）

`warp_idx` / `lane_idx` 在进这段之前就算好了（§7.3）。prologue 之后两侧同时转，见 §5。

#### 7.4.1 prefetch tensormap（L405–413）

```cpp
// 405:413:kernel.cuh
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

```cpp
// 415:437:kernel.cuh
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

下标 `i` 和 `smem_a(i)` / `smem_b(i)` 是同一格：TMA 填完第 `i` 格调用 `full(i)` 的 `arrive`，Math 用完调用 `empty(i)` 的 `arrive`。同样随 `kNumStages` 变：格数变了，两排的长度和 empty 的起点都要变。

#### 7.4.4 barrier 初值（L443–457）

```cpp
// 450:458:kernel.cuh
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

`init(N)` → `mbarrier.init.shared::cta.b64`：设置「要凑满 **N 次 arrive** 才翻转相位」。N 不是「这个 CTA 有多少线程」，而是 **后面真正会调用 `arrive` 的次数**。

**「相位」和代码里的 `phase`：同一件事情的两面，不是两个无关的词。**

- **硬件相位**：每个 mbarrier 里面的轮次计数，PTX 就叫 *phase*（[ISA §9.7.13.15.4](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md)）。表示「这扇门已经被成功用过几轮」，取值 0、1、2、3…。凑满 N 次 arrive（`full` 还要 tx 字节减到 0）后，**当前这一轮完成**，硬件把相位加一，到达计数重置回 N，同一扇门立刻用于下一轮。不用销毁再建。
- **软件变量 `phase`**（L477，§7.4.8、§8）：kernel 自己维护的 **0 或 1**，传给 `wait(phase)` / `wait(phase^1)`。底层是 `mbarrier.try_wait.parity`，只看硬件相位的**最低位**（奇偶）。所以它不是另一套同步，而是「我现在要等的是偶数轮还是奇数轮」。

环形缓冲里同一格 smem 会反复用（第 0 格先给 k-block 0，绕一圈又给 k-block 4）。如果 `wait` 不区分轮次，Math 可能把「上一圈 TMA 已经 arrive 过」当成「这一圈也到齐了」。`advance_pipeline` 在 `stage` 绕回 0 时 `phase ^= 1`，四个格子一起进入下一圈的奇偶，和硬件相位加一后的最低位对齐。

后文说「相位」时，指硬件那一轮次；写成代码字体 `` `phase` `` 时，指这个 0/1 变量。

`init` 之后当前相位是 0、到达计数是 N。和 §6 的分工对上：

```text
warp 0–3  Math   128 线程一起 WGMMA；用完一格后，每 warp 只有 lane 0 调用 empty.arrive
warp 5    只负责 init（本段）
warp 6    1 条线程发 TMA；搬完调用一次 full.arrive_and_expect_tx
warp 4、7 主循环不调用这两种 barrier 的 arrive
```

**`full` 为什么是 `init(1)`**  
`full` 的意思是「这格数据到齐了，Math 可以算」。生产者只有 **1 条线程**：warp 6 里 `elect_one_sync` 选中的那条，每个 k-block 对这一格发完 A、B 两次 `tma_load_2d` 之后，调用 **一次** `arrive_and_expect_tx`（L516）。没有第二条线程再 `arrive`。所以要凑的 arrive 次数是 1。  
（字节减到 0 是 `expect_tx` 另一条线：硬件 `complete_tx` 负责，不计入这个 N。）

如果误写成 `init(4)` 或 `init(128)`，Math 会永远等另外 3 / 127 次不会到来的 arrive。

**`empty` 为什么是 `init(kNumMathThreads/32)` = `init(4)`**  
`empty` 的意思是「这格算完了，TMA 可以覆写」。消费者是 **整个 math warpgroup**：warp 0–3 共 128 线程必须齐步做完 WGMMA，格子才真正空闲。不能只等 1 次 arrive——warp 0 算完不代表 warp 1–3 也算完，TMA 提前覆写会踩还在读的 smem。

128 条线程都 `arrive` 也能工作，但浪费，而且 `init` 要写成 128。约定是 **每个 math warp 只让 lane 0 调用一次 `arrive`**（L570：`if (lane_idx == 0)`）。4 个 warp × 1 次 = **4**，所以 `init(4)`。`kNumMathThreads/32` 就是「Math 侧有几个 warp」，以后若改成 256 个 math 线程，这里会变成 8，和分工仍对齐。

如果误写成 `init(1)`，某一个 math warp 的 lane 0 先调用完 `arrive`，TMA 就会以为整格可用，可能盖掉另外 3 个 warp 还在读的数据。

| barrier | 谁 wait | 谁 arrive | arrive 几次 | `init(N)` |
|---------|---------|-----------|-------------|-----------|
| `full` | Math 128 线程（整 warpgroup 一起 `wait`） | 仅 warp 6 的 1 条线程 | 1 | **1** |
| `empty` | TMA 那 1 条线程 | warp 0–3 各 lane 0 | 4 | **4** |

下标 `i` 仍是同一格：`full(i)` / `empty(i)` 管 `smem_a(i)`+`smem_b(i)`。循环 `i < kNumStages`，格数变了这里一起变。

init 完的相位让 TMA 第一圈的 `empty.wait(phase^1)` **立刻通过**（格子视为空闲，还没有 Math 用过）。这不是再 arrive 一次，是初值就表示「已空」。

`fence_barrier_init()`（L162–164）的作用是：让本线程刚做完的 8 次 `mbarrier.init`，对 TMA 拷贝引擎可见。

GPU 上线程自己写 smem，和 TMA 硬件去改同一块 smem，走的是两条通路，默认不保证「我写完了你马上能读到」。`mbarrier.init` 是 warp 5 那条线程在**自己的通路**上把 8 个 barrier 写好。稍后 TMA 搬完 A/B，**拷贝引擎**会去同一个 `full` barrier 上记账：每写完若干字节就减去对应数量，减到 0 且 arrive 凑齐，Math 的 `wait` 才过。这条记账发生在拷贝引擎的通路上，不是那条线程再执行一条普通「往 smem 里存一个数」。

中间没有这道 fence，拷贝引擎可能还看见「没 `init` 过的 barrier」，对着垃圾状态记账，行为未定义。`fence.mbarrier_init.release.cluster` 的意思就是：本线程刚才那些 `init` 已经提交，另一条通路可以开始用这些 barrier 了（[PTX `fence.mbarrier_init`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.4-parallel-synchronization-and-communication-instructionsmembarfence.md)）。它**只**保证 `init` 的可见性，不管 A/B 数据搬没搬完。

**async proxy 不是本篇自造的词。** 它是 NVIDIA 内存模型里对「那条异步通路」的官方叫法：

| 官方名 | 本段里对应什么 | 本 kernel 谁走这条路 |
|--------|----------------|----------------------|
| **generic proxy** | 线程自己的 `ld` / `st` 通路 | `mbarrier.init`、普通寄存器读写、`stsm` 写 `smem_d` |
| **async proxy** | 拷贝引擎 / 异步 MMA 那条通路 | TMA（`cp.async.bulk.tensor`）、WGMMA（`wgmma.mma_async`） |

出处：[PTX ISA — Async Proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy)、[CUDA Programming Guide — Async Thread and Async Proxy](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。两条通路对同一块 smem 默认没有「这边写完那边立刻可见」，所以才需要 `fence.mbarrier_init` / `fence.proxy.async`。后文 §7.6 说「WGMMA 在 async proxy 里跑」、§7.7 的 `tma_store_fence`，用的都是这个官方名。

同段还会碰到：搬完字节后在 barrier 上减数叫 **`complete_tx`**；线程自己写 smem 叫普通 **`st`（store）**。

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

#### 7.4.6 寄存器配额（L460–465）

```460:465:kernel.cuh
    // TMA 几乎不用寄存器（一条线程发出 tma_load_2d，拷贝由硬件完成）；
    // Math 要在寄存器里同时放着 accum[64]、描述符和 STSM 用的临时量。
    // setmaxnreg 必须 4 warp 一组，所以 TMA 侧占满 128 线程只为合法地改配额。
    // dealloc/alloc 是 CTA 内重新划分预算，不是把寄存器「送给」某个线程。
    constexpr uint32_t kNumTMARegisters = 48;
    constexpr uint32_t kNumMathRegisters = 248;
```

这两个常量的作用是：规定 `if (warp_idx >= 4)` 分叉之后，**TMA 侧**（warp 4–7）每线程上限 48、**Math 侧**（warp 0–3）每线程上限 248。这里只写出数字；真正改配额在分叉处：`warpgroup_reg_dealloc<48>()`（L492）、`warpgroup_reg_alloc<248>()`（L526）。

**为什么要重新分配**

一份 kernel 启动时，编译器给**所有线程同一个**「每线程寄存器数」R0。Math 每条线程要在寄存器里同时放着 `accum[64]`（64 个 `float`）、描述符和 STSM 用的临时量，需要接近 248 个；TMA 只是发出 `tma_load_2d`，拷贝由硬件完成，自己只要几十个。不重分的话，大家一直拿着同一份 R0：

- R0 偏小：Math 的累加器装不下，被挤到本地内存（和访问全局内存一样慢），算得正确但会极慢。
- R0 拉到 248：256 条线程都占着 248，TMA 侧用不满，也挤占预算，编译器往往不敢把 Math 分满。

所以要在 CTA 里把上限拆开：TMA 降到 48，Math 升到 248。累加器留在寄存器里。这不是某条线程把寄存器递给另一条，而是往一个 **CTA 公共寄存器池**里还和要。`alloc` 会等到池子够用才继续，所以 TMA 那 4 个 warp **必须真的执行** `dealloc`（包括主循环空转的 warp 7）。

**参数是怎么串起来的**

```text
Math 需要很多寄存器，TMA 几乎不用
        ↓
要在 CTA 内重划每线程上限
        ↓
硬件指令 setmaxnreg（.dec 降上限 / .inc 升上限）
        ↓
约束：同一个 warpgroup 的 4 个 warp（128 线程）必须一起发
      操作数（每线程上限，这里的 48 和 248）必须是 8 的倍数，范围 24–256
        ↓
TMA 侧凑满 128 —— 不是 4 个 warp 都在拷数据，是为了合法地发 setmaxnreg
Math 侧本来就是 128 —— WGMMA 自己也要求一个 warpgroup 齐步发，和 setmaxnreg 无关
        ↓
kNumMathThreads = 128，kNumTMAThreads = 128，kNumThreads = 256（§3.5–3.7）
```

`setmaxnreg` 就是用来重新分配寄存器的那条指令（[PTX `setmaxnreg`](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.19.5-miscellaneous-instructionssetmaxnreg.md)）。你的直觉对：重分依赖它，它又要求 128 线程一组，所以 TMA 侧也占满 128。Math 的 128 是 WGMMA 先定下来的，两边碰巧都是一个 warpgroup。

**48 和 248 本身**

这两个数**不是**从 `BLOCK_M` / `accum[64]` 推出来的公式，是 DeepGEMM 在硬件框里选的一对（学习版原样钉死）：必须是 8 的倍数，范围 24–256。换一对能跑的（例如 Colfax 举例的 24/240）原则一样，只是余量不同。

- **48**：TMA 真正干活的只有 warp 6 的 1 条线程，再小也可以（下限 24）。48 多留一点给循环下标、指针、barrier。
- **248**：尽量靠近 Hopper 单线程上限 256（再高一档就是 256）。正式版在 Math 为 128 线程时用 248，若改成 256 个 math 线程会改成 224，避免两个 math warpgroup 把池子要爆；本学习版只有 128，所以钉死 248。

`__launch_bounds__(256, 1)`（§3.7）让编译器按「每 SM 只有这一个 CTA」留足寄存器，池子才供得起 Math 升到 248。

#### 7.4.7 构造 `Scheduler`（L352–371、L469–470）

```352:371:kernel.cuh
struct Scheduler {
    int current_iter = -1;
    uint32_t num_m_blocks, num_n_blocks, num_blocks, current_shape_k;

    __device__ Scheduler(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k)
        : num_m_blocks(ceil_div(shape_m, BLOCK_M)),
          num_n_blocks(ceil_div(shape_n, BLOCK_N)),
          num_blocks(num_m_blocks * num_n_blocks),
          current_shape_k(shape_k) {}

    __device__ bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const uint32_t next = (++current_iter) * gridDim.x + blockIdx.x;
        if (next >= num_blocks)
            return false;
        m_block_idx = next / num_n_blocks;
        n_block_idx = next % num_n_blocks;
        return true;
    }
};
```

```469:470:kernel.cuh
    uint32_t m_block_idx = 0, n_block_idx = 0;
    auto scheduler = Scheduler(shape_m, shape_n, shape_k);
```

`Scheduler` 就是这份 **persistent kernel** 的领活器：grid 按 SM 数发射、CTA 常驻在 SM 上，用它**反复领取**下一块输出 tile 的编号 `(m_block_idx, n_block_idx)`。没有它，就要改回「一块 tile 对应一个 CTA」的普通发射。Host 发出的 CTA 个数等于 SM 数，通常少于（偶尔多于）tile 总数，所以不能指望「我的 `blockIdx` 就是我要算的那一块」。

L469–470 只是构造。每个线程各有一份（栈上的局部变量），TMA 和 Math 并不共享同一个对象，所以两侧必须各走一遍 `while (scheduler.get_next_block(...))`，而且次数相同。漏推一次，一边在搬第 0 块、一边在算第 1 块。`Scheduler` 不管 K 怎么切；一块 tile 内部的 k-block 由后面的 `for` 和 `advance_pipeline`（§7.4.8）负责。

**这些数字从哪来（和 §3 对一下）**

这里出现的 256 / 512 / 64 / 128 **不是同一类数**，两套叠在一起：

| 数 | 是什么 | 写在哪 | 不是什么 |
|----|--------|--------|----------|
| `256, 256, 512` | 这道题的 `M, N, K`（整张 D 的高、宽，点积长度） | `main.cu` 默认参数，传进 kernel 的 `shape_m/n/k` | 不是 CTA 线程数（`kNumThreads` 碰巧也是 256） |
| `64` | 一块输出 tile 的行数 = `BLOCK_M` = 一条 WGMMA 的 M | `kernel.cuh` 钉死的常量（§3.1） | 不是 `BLOCK_K` 时，看上下文：切 M 用 64，切 K 也用 64 |
| `128` | 一块输出 tile 的列数 = `BLOCK_N` = 一条 WGMMA 的 N | 同上（§3.2） | 不是 Math 线程数（`kNumMathThreads` 碰巧也是 128） |
| `512` | 这道题的 K | `main.cu` | 后面 `ceil(512/64)=8` 才是一块 tile 里有几个 k-block |

切出来的格子：`num_m_blocks = 256/64 = 4` 行，`num_n_blocks = 256/128 = 2` 列，一共 **8** 块 `64×128` 的 D tile。改 `main.cu` 的 M/N/K，这三列会变；改 `BLOCK_M/N/K`，每块多大、怎么切会变。细节仍见 §3。

**构造参数（问题规模）**

| 参数 | `main.cu` 不传参时 | 作用 |
|------|--------|------|
| `shape_m` | 256（`main.cu` 的 M） | D 的行数；沿 M 按 `BLOCK_M=64` 切成几块 tile |
| `shape_n` | 256（`main.cu` 的 N） | D 的列数；沿 N 按 `BLOCK_N=128` 切成几块 tile |
| `shape_k` | 512（`main.cu` 的 K） | 点积长度；**不参与**领 `(m,n)`，只存进 `current_shape_k`，给后面 `ceil(K/BLOCK_K)` 用 |

**成员**

| 成员 | 怎么来的 | 作用 |
|------|----------|------|
| `num_m_blocks` | `ceil(shape_m / BLOCK_M)` | 沿 M 有几块。默认 `256/64 = 4` |
| `num_n_blocks` | `ceil(shape_n / BLOCK_N)` | 沿 N 有几块。默认 `256/128 = 2` |
| `num_blocks` | `num_m_blocks * num_n_blocks` | tile 总数，也是线性编号 `next` 的上界。默认 **8** |
| `current_shape_k` | 直接等于 `shape_k` | 本学习版恒为 512。正式版 grouped 时可能按题改 K；这里只是把 K 带在对象上，避免再传一遍 |
| `current_iter` | 初值 **`-1`** | 这个 CTA 已经领过几轮。第一次 `++` 变成 0 |

`m_block_idx` / `n_block_idx` **不是**成员，是 `get_next_block` 的输出槽（L469 的那两个局部变量）。`gridDim.x` / `blockIdx.x` 也不是成员，是 CUDA 内建：前者 = 这次发射的 CTA 个数（= SM 数），后者 = 本 CTA 的编号。

**`get_next_block` 在算什么**

每次调用做四步：

1. `++current_iter`（前缀）：第一次从 `-1` 变成 `0`，第二次变成 `1`。
2. `next = current_iter * gridDim.x + blockIdx.x`：把「第几轮 × 有多少个 CTA + 我是几号」收成一个**全局 tile 线性编号**。`gridDim.x` 是 CUDA 内建，等于这次 kernel **沿 x 发射了多少个 CTA**。本学习版 Host 写的是 `<<<prop.multiProcessorCount, 256>>>`（`main.cu`），所以它就是 **SM 个数**，不是 tile 数。同一轮里，CTA 0、1、2… 各领编号 `0、1、2…`；下一轮整体跳过 `gridDim.x` 块。
3. `next >= num_blocks` → 返回 `false`，这个 CTA 没活了。
4. 否则把一维编号拆成 `(m, n)`：`m = next / num_n_blocks`，`n = next % num_n_blocks`，写入那两个输出槽，返回 `true`。

   领活用一维编号，是因为 `iter * gridDim.x + blockIdx.x` 这样跨 CTA、跨轮次最好写。后面 TMA / 写回要用的是二维坐标：`m_idx = m * 64`、`n_idx = n * 128`。所以这里必须折回去。

   折法就是把 `num_blocks` 块看成一张 **`num_m_blocks` 行 × `num_n_blocks` 列** 的表，按行排：同一行里 N 先变，一行排满才加 M。和 `tiles[m][n]` 的行优先下标互逆：

   ```text
   next = m * num_n_blocks + n
   m    = next / num_n_blocks
   n    = next % num_n_blocks
   ```

   默认 `num_n_blocks = 2`，所以 `next = 0,1,2,3,…` 对应 `(0,0),(0,1),(1,0),(1,1),…`。换成 M 先变（`n = next / num_m_blocks`）也能算对，只是哪块 tile 分给哪个 CTA 不同。学习版用 N 先变；正式版的 L2 swizzle 也是改这张对应表，不是改 persistent 公式。

默认题 8 块 tile、设 `gridDim.x = 132`：

```text
tile 线性编号 next   0    1    2    3    4    5    6    7
(m, n)              (0,0)(0,1)(1,0)(1,1)(2,0)(2,1)(3,0)(3,1)

CTA 0 第一次：iter=0, next=0+0=0 → (0,0)，true
CTA 0 第二次：iter=1, next=132+0=132 ≥ 8 → false   （只算 1 块）
CTA 7 第一次：next=7 → (3,1)
CTA 8 第一次：next=8 ≥ 8 → false                 （多出来的 SM 空转退出）
```

SM 很多、tile 很少时，多数 CTA 第一轮就越界；骨架仍是 persistent。tile 比 SM 多时，同一 CTA 会 `iter=0,1,2…` 连领多块。正式版还会按 8/16 做 L2 swizzle，只改 `next → (m,n)` 的折法，不影响「线性编号 + persistent」这套。概述也见 §7.2。

#### 7.4.8 pipeline（L472–485）

```472:485:kernel.cuh
    // pipeline 状态：k_block_idx（下一个 k-block）, stage_idx = 当前用哪一格（0..3 环形），phase = 这一圈的奇偶。
    // mbarrier.wait(phase) 等的是当前这一圈的 arrive；同一格复用时必须把奇偶翻过来，
    // 否则会把上一圈的 arrive 当成这一圈已经完成。
    //
    // K=512 时 8 个 k-block 绕两圈（kernel-flow.md §8）：
    //   k-block  0  1  2  3    4  5  6  7
    //   stage    0  1  2  3    0  1  2  3
    //   phase    0  0  0  0    1  1  1  1    ← 只有绕回 stage 0 才翻转
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        phase ^= (stage_idx == 0);
    };
```

这段的作用是：记住「当前用环形缓冲的哪一格、这一圈的奇偶是多少」，并在每个 k-block 做完后把 `k_block_idx`、`stage_idx`、`phase` 一起推进一步。TMA 和 Math 的 `for` 第三段都写 `advance_pipeline(k_block_idx)`，所以两侧必须同步走同一格、同一奇偶。

两个变量各管一件事：

| 变量 | 初值 | 取值 | 作用 |
|------|------|------|------|
| `stage_idx` | 0 | 0–3 | 用哪一格 `smem_a/b`、哪一对 `full/empty`。格子只有 `kNumStages=4` 个，不是 k-block 下标 |
| `phase` | 0 | 0 或 1 | 这一圈的奇偶，传给 `mbarrier.wait`。同一格会被第二圈覆写，不换奇偶就会把上一圈的 arrive 当成这一圈已经完成 |

`k_block_idx` 不是这里定义的，是后面 `for` 的循环变量。`advance_pipeline` 用引用接它，顺手 `++`，所以 `for` 写成

`for (k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))`

没有单独的 `k_block_idx++`。第三段在**循环体跑完之后**才执行：先用当前的 `(stage_idx, phase)` 搬/算，再推下一步。

**三步分别做什么**

1. `++k_block_idx`：下一个 k-block（K 上再走 64）。`K=512` 时 `num_k_blocks=8`，从 0 加到 8 后条件失败，循环结束。
2. `stage_idx` 加一；已经是 3 则回到 0。这就是 §3.4 的「下标走圈」，等价于 `(stage_idx + 1) % 4`。
3. `phase ^= (stage_idx == 0)`：只有刚绕回第 0 格时，四个格子一起进入下一圈，把奇偶翻过来。从 0→1、1→2、2→3 时括号为假，`phase` 不动。

   拆开看这句 C++：

   - `stage_idx == 0` 是比较，结果是 `true` 或 `false`。用在整数运算里会变成 **1** 或 **0**。
   - `^=` 是「按位异或再写回」：`phase = phase XOR 右边`。异或（`^`）的法则是：**相同得 0，不同得 1**。

     ```text
     a  b  a ^ b
     0  0    0      相同
     0  1    1      不同
     1  0    1      不同
     1  1    0      相同
     ```

     所以 `x ^ 0 = x`（和 0 异或，原样留下）。`x ^ 1` 把 0/1 对调，是因为表里第三列对「右边是 1」的两行：`0 ^ 1 = 1`，`1 ^ 1 = 0`。`phase` 只有 0 和 1，这里用的就是这两条。
   - 因此绕回 0 时变成 `phase ^= 1`，0 变 1、1 变 0；否则 `phase ^= 0`，`phase` 不变。

   和后面 `wait(phase ^ 1)` 不是同一条语句：`^` 只算出相反的那一个奇偶，**不改** `phase`；`^=` 才会改它。等价写法：

   ```text
   if (stage_idx == 0) phase = 1 - phase;
   ```

`K=512`（`main.cu` 不传参）时走两圈，和源码注释同一张表：

```text
k-block   0  1  2  3     4  5  6  7    （循环体里看到的值）
stage     0  1  2  3     0  1  2  3
phase     0  0  0  0     1  1  1  1
```

逐步：`(0,0) → (1,0) → (2,0) → (3,0)`，下一步 `stage` 回到 0，`phase` 变成 1；再走四个 k-block，绕回 0 时 `phase` 又翻回 0，此时 `k_block_idx` 已是 8，循环结束。

主循环里怎么用这对值（§7.5、§7.6、§8）：

- Math：`full[stage_idx]->wait(phase)` —— 等这一圈 TMA 把这格填完
- TMA：`empty[stage_idx]->wait(phase ^ 1)` —— 等**上一圈** Math 把这格用完。第一圈 `phase=0`，等的是奇数；barrier 刚 `init` 完视为已空，立刻通过

这两个变量也是每个线程各一份。TMA / Math 必须各调一次 `advance_pipeline`，次数相同，否则一边已经覆写第 0 格、一边还在算上一圈的第 0 格。跨下一块 tile 时**不重置**：上一块若停在 `phase=0`（8 个 k-block 绕两圈后正好翻回 0），下一块从当前奇偶接着走。时间线见 §8。

### 7.5 TMA 侧（L487–522）

```487:522:kernel.cuh
    if (warp_idx >= kNumMathThreads / 32) {
        warpgroup_reg_dealloc<kNumTMARegisters>();

        if (warp_idx == kNumMathThreads / 32 + 2 && elect_one_sync()) {
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                const uint32_t num_k_blocks = ceil_div(scheduler.current_shape_k, BLOCK_K);
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    empty_barriers(stage_idx)->wait(phase ^ 1);

                    const uint32_t m_idx = m_block_idx * BLOCK_M;
                    const uint32_t n_idx = n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    auto& full_barrier = *full_barriers(stage_idx);
                    tma_load_2d(&tensor_map_a, &full_barrier.barrier_, smem_a(stage_idx), k_idx, m_idx);
                    tma_load_2d(&tensor_map_b, &full_barrier.barrier_, smem_b(stage_idx), k_idx, n_idx);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
                }
            }
        }
    }
```

这段的作用是：TMA 侧把寄存器上限降到 48 之后，由 **warp 6 的 1 条线程**按 Scheduler 领 tile，再按 k-block 把 A/B 从全局内存搬进当前格，搬之前等格子空、发出之后通知 Math。

**谁走进来**

- 外层 `warp_idx >= 4`：warp 4–7 都算 TMA 侧，**四个 warp 都要**执行 `warpgroup_reg_dealloc<48>()`：把本侧每线程寄存器上限降到 48，多出来的还给 CTA 公共池，Math 才能 `alloc<248>`（§7.4.6）。主循环里不干活的 warp 7 也必须走到这里，否则池子不够，Math 会卡在 `alloc`。
- 内层 `warp_idx == 6 && elect_one_sync()`：`4+2=6`。只有这个 warp 里选中的 **1 条线程**进 `while` / `for`。另外 127 条线程 dealloc 完就空着，给 prologue 分工和 `setmaxnreg` 凑满 128。

**外层 `while`：领取 tile**

`get_next_block` 写入 `(m_block_idx, n_block_idx)`，没有下一块则退出（§7.4.7）。必须和 Math 侧同一个 `while` 执行相同的次数，否则一边搬第 0 块、一边算第 1 块。

**内层 `for`：一块 tile 沿 K 切段**

`num_k_blocks = ceil(current_shape_k / 64)`。`K=512` 时是 8。第三段是 `advance_pipeline`（§7.4.8）：循环体用完当前的 `(stage_idx, phase)` 再换格。

循环体三步：

1. **`empty[stage_idx]->wait(phase ^ 1)`**  
   功能：TMA 马上要往这格里写新的 A/B。若 Math 还在读旧数据，写进去会踩坏。所以这里先停住，直到 Math 说「这格我用完了」。

   Math 用完会调用 `empty.arrive()`（§7.6）。`wait`（L131）对着**同一个** `empty` barrier：等到对应的 `arrive` 已经发生；还没有就自旋，发生了才往下搬。

   格子会绕回来再用，所以「`arrive` 发生了没有」必须带一个 0/1 的标签，免得把**上一圈** Math 的 `arrive`，当成**这一圈**也完成了。`wait(p)` 的 `p` 就是这个标签：等到标签为 `p` 的那次 `arrive` 完成（或一开始就视为完成）才返回。

   这一圈的标签是 `phase`。TMA 要等的是 Math **上一圈**那次 `arrive`，标签相反，所以写成 `phase ^ 1`（算出 1−`phase`，不改 `phase`）：

   ```text
   第 0–3 个 k-block：phase=0 → wait(1)
       还没有「上一圈」。init 之后标签 1 视为已经到过，wait 立刻返回。
       格子空着，可以搬。

   第 4–7 个 k-block：phase=1 → wait(0)
       现在要覆写第 0–3 格。必须等到 Math 在第一圈调用过 `empty.arrive()`（标签 0）。
       还没调用完就停在这里。
   ```

   写成 `wait(phase)` 会错：第一圈变成 `wait(0)`，Math 还没对标签 0 调用过 `arrive`，TMA 第一格都搬不了。Math 等数据用的是 `full.wait(phase)`，等的是**这一圈** TMA 搬完，两边故意差一个标签。

   底层指令是 `mbarrier.try_wait.parity`（[PTX](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md)）。读到这里不必先抠硬件相位。

   落到具体参数上（本段的 `empty`，`init` 之后从标签 0 开始）：

   - **`wait(0)`**：等到标签 0 的 `arrive` 完成。第一圈 Math 还没调用 `empty.arrive()`，这个调用会卡住；Math 第一圈四个 lane 0 都调用完之后才返回。
   - **`wait(1)`**：等到标签 1 的 `arrive` 完成。第一圈还没有标签 1 这一轮，`init` 之后视为已经完成，**立刻返回**。第二圈绕回来时，才真正去等 Math 下一圈的 `arrive`。

   所以第一圈 TMA 写 `wait(1)` 是「格子空着，直接搬」；第二圈写 `wait(0)` 是「等 Math 把第一圈用完」。

   这份 `wait` 走的是 `.parity` 变体，官方规定 `phaseParity` **只能是 0 或 1**（偶数轮 / 奇数轮）。`wait(2)`、`wait(3)` 不是合法参数；硬件相位可以是 0、1、2、3…，但 `wait` 只看最低位。另有一种不带 `.parity` 的 `try_wait`，参数是 `arrive` 返回的 64 位 `state`，也不是 2、3 这种轮次编号。本 `.cuh` 没用那种。

2. **坐标 → 取出 `full` → 两次 Load**（按代码从上到下）

```508:516:kernel.cuh
                    const uint32_t m_idx = m_block_idx * BLOCK_M;
                    const uint32_t n_idx = n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    auto& full_barrier = *full_barriers(stage_idx);
                    tma_load_2d(&tensor_map_a, &full_barrier.barrier_, smem_a(stage_idx), k_idx, m_idx);
                    tma_load_2d(&tensor_map_b, &full_barrier.barrier_, smem_b(stage_idx), k_idx, n_idx);
```

   **先算三个元素下标**（BF16 个数，不是字节）。这是 A/B 在全局内存里从哪开始搬，不是 smem 地址，也不是 Scheduler 的 `(m_block_idx, n_block_idx)` 本身。

   | 变量 | 公式 | 含义 |
   |------|------|------|
   | `m_idx` | `m_block_idx * 64` | 这块 tile 在 D/A 上的起始行 |
   | `n_idx` | `n_block_idx * 128` | 这块 tile 在 D/B 上的起始列 |
   | `k_idx` | `k_block_idx * 64` | 当前 k-block 在 K 上的起点 |

   例如 `m_block_idx=2`、`k_block_idx=3` → 从 A 的第 `2*64=128` 行、第 `3*64=192` 列（K 方向）起，搬 `64×64` 一块进 `smem_a`。

   **再取出当前格的 `full`。** 作用是：让这次搬 A/B 的完成信号，打在「这格已经有数据」那一个 mbarrier 上，Math 的 `full.wait(phase)` 才等得到。`full_barriers` 是 §7.4.3 的 lambda，`full_barriers(i)` 返回 `Barrier*`（smem 里第 `i` 个 `full`）。`*` 解引用，`auto&` 是引用，不拷贝——mbarrier 必须是 smem 里那一份，拷到寄存器上再 `arrive` 是另一块内存。上面 `empty[stage_idx]->wait(...)` 用指针，这里用引用只是少写 `->`。后面两次 Load（`complete_tx`）和下一步的 `arrive_and_expect_tx` 都用这个对象。PTX 规定 mbarrier 对象是 smem 里 **8 字节**的 `.b64`（[Size and alignment](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md)）；官方没有 `barrier_` 这个名字。本 `.cuh` 用 `uint64_t barrier_` 占住这 8 字节（CUTLASS 同样写法），`&full_barrier.barrier_` 就是那块 smem 的地址。

   **最后发出两次 `tma_load_2d`。** 同一条线程发两条：A → `smem_a(stage_idx)`，B → `smem_b(stage_idx)`。线程**只发指令、不搬字节**：执行的是 `cp.async.bulk.tensor`（TMA Load）。真正把 GMEM 里那一块 A/B 写进 smem 的，是芯片上的TMA。线程发完立刻往下走，不必等到数据落地；TMA 写完若干字节就在 `&full_barrier.barrier_` 上 `complete_tx`。后两个参数是 TMA 描述符里的 `(crd0, crd1)`。布局是 K-major：inner 维是 K，所以 **先传 K，再传 M 或 N**：

```cpp
// 80:81:kernel.cuh
__device__ inline void tma_load_2d(void const* desc_ptr, uint64_t* mbar_ptr, void* smem_ptr,
                                   int32_t crd0, int32_t crd1) {
    uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
    uint32_t smem_int_mbar = cast_smem_ptr(mbar_ptr);
    uint32_t smem_int_ptr = cast_smem_ptr(smem_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4}], [%2], %5;"
        :
        : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar),
          "r"(crd0), "r"(crd1), "l"(kTmaCacheHintEvictNormal)
        : "memory");
}
```

   - A：`(crd0, crd1) = (k_idx, m_idx)`
   - B：`(crd0, crd1) = (k_idx, n_idx)`

   一次 Load 搬多大由 Host 编好的 tensormap 决定（本配置一格 A 是 `64×64`，一格 B 是 `128×64`）。这里的 `(crd0, crd1)` 只给出**这块矩形在全局矩阵里的起始元素下标**（A 从第 `m_idx` 行、第 `k_idx` 个 K 开始；宽高已写在 map 里），不是再列一遍每个元素的地址。

3. **`arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE)`**  
   SMEM_A_SIZE_PER_STAGE = 8KB、SMEM_B_SIZE_PER_STAGE = 16KB。声明「arrive 1 次（对上 `full` 的 `init(1)`），并且还要等 24576 字节(8KB + 16KB)写完」。字节减到 0 且 arrive 凑齐，Math 的 `full.wait(phase)` 才过。发出后本线程立刻进入 `advance_pipeline`，去下一格；搬数的延迟藏在 4 格环形缓冲里。Math 不靠这条 TMA 线程空等搬完，而是在用这格之前调用 `full[stage_idx]->wait(phase)`（§7.6）：TMA 还没把字节减到 0，WGMMA 不会开始读这格。TMA 已经去填 `s+1` 时，Math 可以仍在算 `s`。

和 Math 的对应：这里 `empty.wait` / `full.arrive`，对面是 `full.wait` / `empty.arrive`（§7.6）。时间线见 §8。

### 7.6 Math 侧主循环（L524–575）

```524:575:kernel.cuh
        // ================================================================
        // Math 侧：warp 0–3，一个 128 线程 warpgroup，4 个 warp 必须齐步发 WGMMA
        // ================================================================
        warpgroup_reg_alloc<kNumMathRegisters>();

        // 本配置只有 1 个 math warpgroup，math_wg_idx 恒为 0。
        // 描述符对着 stage 0 的 smem 建一次；换格 / 换 K 小步只改低 32 位（地址）。
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        auto a_desc = make_gmma_desc_k_swizzle128<BLOCK_M, BLOCK_K>(smem_a(0), math_wg_idx * WGMMA::M, 0);
        auto b_desc = make_gmma_desc_k_swizzle128<BLOCK_N, BLOCK_K>(smem_b(0), 0, 0);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            float accum[WGMMA::kNumAccum] = {0};

            const uint32_t num_k_blocks = ceil_div(scheduler.current_shape_k, BLOCK_K);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                full_barriers(stage_idx)->wait(phase);

                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    warpgroup_fence_operand(accum[i]);
                warpgroup_arrive();

                #pragma unroll
                for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
                    a_desc.reg32_[0] = advance_gmma_desc_lo<BLOCK_K>(a_desc_base_lo, 0, k * WGMMA::K);
                    b_desc.reg32_[0] = advance_gmma_desc_lo<BLOCK_K>(b_desc_base_lo, 0, k * WGMMA::K);
                    WGMMA::wgmma(a_desc, b_desc, accum, 1);
                }
                warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    warpgroup_fence_operand(accum[i]);
                warpgroup_wait<0>();

                if (lane_idx == 0)
                    empty_barriers(stage_idx)->arrive();
            }
            // ---- epilogue：见 §7.7 ----
```

这段的作用是：Math 侧（warp 0–3）把寄存器上限升到 248 之后，用 **同一个 warpgroup** 齐步发 WGMMA：按 Scheduler 领 tile，按 k-block 等 TMA 填完当前格 → 把这一格的 A/B 乘进 `accum` → 敲 `empty` 让 TMA 可以覆写。整块 tile 的 K 走完才进 epilogue（§7.7）。

和 §7.5 的对应：这里 `full.wait` / `empty.arrive`，对面是 `empty.wait` / `full.arrive`。

#### 7.6.1 谁走进来

- 外层是 `else`（L523）：`warp_idx < 4`，即 warp 0–3。这 128 线程就是一个 math warpgroup（§3.5、§6）。
- **四个 warp 都必须**执行 `warpgroup_reg_alloc<248>()`：从 CTA 公共池把本侧每线程的**寄存器上限**升到 248（§7.4.6）。TMA 侧已经 `dealloc<48>` 还过池子；这里若有线程没走到 `alloc`，整组会卡在池子不够。
- 之后的 `while` / `for` / WGMMA **128 条线程一起跑**：WGMMA 要求齐步发，没有「只有 lane 0 进主循环」——和 TMA 侧只有 1 条线程搬数形成对照。只有 `empty.arrive()` 限制成每 warp 的 `lane_idx == 0`。

#### 7.6.2 分叉后、进 `while` 之前：描述符只建一次（L529–535）

```529:535:kernel.cuh
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        auto a_desc = make_gmma_desc_k_swizzle128<BLOCK_M, BLOCK_K>(smem_a(0), math_wg_idx * WGMMA::M, 0);
        auto b_desc = make_gmma_desc_k_swizzle128<BLOCK_N, BLOCK_K>(smem_b(0), 0, 0);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);
```

**1. 本 kernel 里 WGMMA 的合法输入是什么**

本配置发的是 SS（shared–shared）形态，A 和 B 都在共享内存上：

```text
wgmma.mma_async…m64n128k16.f32.bf16.bf16  {D…}, desc_a, desc_b, scaleD, …
```

对应 `WGMMA::wgmma(uint64_t desc_a, uint64_t desc_b, float* d, bool scale_d)`（L231）：

| 操作数 | 来源 | 本 kernel 里是什么 |
|--------|------|-------------------|
| A | **smem**，经 **64 位 matrix descriptor** | `a_desc`（指向某格 `smem_a` 的一块） |
| B | **smem**，经 **64 位 matrix descriptor** | `b_desc`（指向某格 `smem_b` 的一块） |
| D | **寄存器**里的 FP32 累加器 | 每线程 `accum[64]`；`scale_d=1` 时做 `D = A*B + D` |

注意：指令**不接受**裸的 `nv_bfloat16*`。硬件要知道起点、K-major 步长、128B swizzle 等，这些都塞进描述符；`GmmaDescriptor` 可隐式转成 `uint64_t` 交给内联 PTX。

（SM90 还有 RS：A 在寄存器、B 在 smem。本学习 kernel 只用 SS，两边都是描述符。）

**2. `make_gmma_desc_k_swizzle128` 做了什么（L205–215）**

```205:215:kernel.cuh
template <uint32_t BLOCK_MN, uint32_t BLOCK_K>
__device__ inline GmmaDescriptor make_gmma_desc_k_swizzle128(nv_bfloat16* smem_ptr,
                                                             uint32_t mn_idx, uint32_t k_idx) {
    GmmaDescriptor desc;
    auto* p = smem_ptr + mn_idx * BLOCK_K + k_idx;
    desc.bitfield.start_address_ = cast_smem_ptr(p) >> 4;
    desc.bitfield.layout_type_ = kGmmaLayoutB128;
    desc.bitfield.leading_byte_offset_ = 0;
    desc.bitfield.stride_byte_offset_ = (8 * BLOCK_K * sizeof(nv_bfloat16)) >> 4;
    desc.bitfield.base_offset_ = 0;
    return desc;
}
```

把「smem 上某一块 K-major、B128 swizzle 的矩阵片」编成一个 `GmmaDescriptor`：

| 字段 | 填什么 | 含义 |
|------|--------|------|
| 元素指针 `p` | `smem_ptr + mn_idx * BLOCK_K + k_idx` | K-major：沿 MN 跨一行要跳 `BLOCK_K` 个 BF16 |
| `start_address_` | `cast_smem_ptr(p) >> 4` | smem 字节址 ÷ 16（描述符地址单位是 16B） |
| `layout_type_` | `B128`（常量 1） | 与 TMA 写入的 128B swizzle 一致 |
| `leading_byte_offset_` | `0` | **Leading Byte Offset（简称 LBO）**：描述符里「沿 leading 维迈一步」的字节偏移（再存成 ÷16 的单位）。K-major 时 leading 维就是 K，矩阵在 smem 里按行连续排，这一步为 0，所以填 0。MN-major 时才会填非 0。名字来自 PTX / CUTLASS 对 matrix descriptor 字段的叫法，不是本仓库自创缩写。 |
| `stride_byte_offset_` | `(8 * BLOCK_K * sizeof(bf16)) >> 4` | **Stride Byte Offset（SBO）**：隔 8 行（WGMMA 内部一跨）的字节步长，再 ÷16 |
| `base_offset_` | `0` | smem 已按 1024B 对齐（§7.4.3），可填 0 |

模板参数 `BLOCK_MN` / `BLOCK_K` 定 tile 几何；运行时三个参数定「从哪块 smem、从哪一行/哪一列 K 起」。

**3. 建 `a_desc` / `b_desc` 时参数差在哪**

```532:533:kernel.cuh
        auto a_desc = make_gmma_desc_k_swizzle128<BLOCK_M, BLOCK_K>(smem_a(0), math_wg_idx * WGMMA::M, 0);
        auto b_desc = make_gmma_desc_k_swizzle128<BLOCK_N, BLOCK_K>(smem_b(0), 0, 0);
```

| | `a_desc` | `b_desc` |
|--|----------|----------|
| 模板 `BLOCK_MN` | `BLOCK_M`（64） | `BLOCK_N`（128） |
| `smem_ptr` | `smem_a(0)`（A 的 **第 0 格**） | `smem_b(0)`（B 的 **第 0 格**） |
| `mn_idx` | `math_wg_idx * WGMMA::M`（本配置 = 0） | `0` |
| `k_idx` | `0` | `0` |

**「stage 0」是什么**：不是 GPU 硬件专有名词，就是环形缓冲的**第 0 格**。`kNumStages=4` 时 A/B 在 smem 里各开 4 格，下标 `0,1,2,3` 循环使用（§3.4）。`smem_a(0)` / `smem_b(0)` = 第 0 格的起始指针；运行时真正读哪一格由变量 `stage_idx` 决定。这里只在进主循环前，用第 0 格建一次描述符当基址；后面换格不重建整个 desc，而是给低 32 位加 `stage_idx * (每格字节/16)`（见下节与 L544–546）。

共同点：基址都对着 **第 0 格**、K 起点都是 0，layout/stride 规则相同。差别主要是 **读 A 还是 B 那块 smem**，以及 A 侧 `mn_idx` 预留「第几个 math warpgroup 从哪一行起切」——本配置只有 1 个 math wg，`math_wg_idx` 恒 0，所以 A 也从第 0 行起。正式版若有第二个 math wg，会把 `mn_idx` 设成 `64`，从 A 的下半 `64` 行起算。

**4. `a_desc_lo` / `b_desc_lo`：先看 `union`，再看这两行在干什么**

```188:201:kernel.cuh
union GmmaDescriptor {
    uint64_t desc_;
    uint32_t reg32_[2];
    struct {
        uint16_t start_address_ : 14, : 2;
        uint16_t leading_byte_offset_ : 14, : 2;
        uint16_t stride_byte_offset_ : 14, : 2;
        uint8_t : 1, base_offset_ : 3, : 4;
        uint8_t : 6, layout_type_ : 2;
    } bitfield;

    __device__ GmmaDescriptor() : desc_(0) {}
    __device__ operator uint64_t() const { return desc_; }
};
```

**GmmaDescriptor 利用了 C++ `union` 规则**：成员共享**同一块存储**。`desc_`、`reg32_[2]`、`bitfield` 不是三份拷贝，而是对**同一 8 字节(64位)**的三种看法：

| 看法 | 怎么用 | 看到什么 |
|------|--------|----------|
| `desc_` | 一个 `uint64_t` | 整颗 64 位描述符；`WGMMA::wgmma` 要的就是这个（靠 `operator uint64_t()`） |
| `reg32_[0]` / `reg32_[1]` | 两个 `uint32_t` | 把 64 位切成低 32 / 高 32，方便只改地址半边 |
| `bitfield.xxx` | 按位域读字段 | 按 PTX 布局读写 `start_address_`、LBO、SBO、layout… |

写 `desc.bitfield.start_address_ = …` 和后来读 `desc.reg32_[0]`，读写的是同一块内存里的重叠位。没有「先拷到数组再拆」的额外步骤。

位与 `reg32_[0]` / `reg32_[1]` 的对应关系（与上面 `bitfield` 逐字段对齐；`:` 匿名位域是硬件保留/填充，软件不读写）：

```text
同一 64 bit（从 bit 0 到 bit 63）：

reg32_[0]（低 32）
  [ 0:13]  start_address_          14 bit
  [14:15]  （pad）                  2 bit
  [16:29]  leading_byte_offset_     14 bit   ← LBO
  [30:31]  （pad）                  2 bit

reg32_[1]（高 32）
  [32:45]  stride_byte_offset_      14 bit   ← SBO
  [46:47]  （pad）                  2 bit
  [48:48]  （pad）                  1 bit
  [49:51]  base_offset_             3 bit
  [52:55]  （pad）                  4 bit
  [56:61]  （pad）                  6 bit
  [62:63]  layout_type_             2 bit   ← 本配置 B128 = 1
```

合计 14+2+14+2 + 14+2+1+3+4+6+2 = 64。

本配置 LBO=0，所以 `reg32_[0]` 里实质有效的就是 `start_address_`；高半边 `reg32_[1]` 装着整次 kernel 不变的 SBO / layout。

因此这两行：

```534:535:kernel.cuh
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);
```

逐步是：

1. `a_desc.reg32_[0]`：用 union 的「两个 `uint32_t`」看法，取出描述符的**低 32 位**（含 stage 0、K=0 时的起始地址）。**取低 32 位的是 `.reg32_[0]`，不是 shuffle。**
2. `__shfl_sync(..., …, 0)`：把这份已经是 `uint32_t` 的值从 lane 0 广播到本 warp（同 §7.4.1）。保证 32 条线程基址一致。
3. 存进 `a_desc_lo` / `b_desc_lo`：当作「第 0 格、K=0」的低 32 位**快照基址**。后面换格：`a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16)`；格内换 K：`advance_gmma_desc_lo` 写回 `a_desc.reg32_[0]`。高 32 位不动，所以不必每个 k-block 重建整个描述符。

本配置 LBO=0，对 `reg32_[0]` 做加法等价于只推进 `start_address_`（只要仍落在 14 bit、16B 单位能表示的 smem 范围内）。

#### 7.6.3 外层 `while`：领取 tile（L537）

和 TMA 一样：`get_next_block` 写入 `(m_block_idx, n_block_idx)`（§7.4.7）。次数必须和 §7.5 的 `while` 相同。

#### 7.6.4 进内层之前：清零 `accum`（L538–540）

```538:540:kernel.cuh
            float accum[WGMMA::kNumAccum] = {0};
```

`WGMMA::kNumAccum = 64`：输出 tile `64×128` 分给 128 线程，每线程持有 **64 个 FP32** 累加器（`M*N/128 = 64`）。

循环里一律 `WGMMA::wgmma(..., scale_d=1)`：硬件做的是 `D = A*B + D`（保留旧累加）。所以：

- **每块新 tile** 必须先把 `accum` 清成 0，否则会叠上上一块 tile 的残渣；
- **同一块 tile 的第 2 个及以后的 k-block** 靠 `scale_d=1` 往已有结果上加，不要在每个 k-block 开头再清零。

#### 7.6.5 内层 `for`：一块 tile 沿 K 切段

这里的 `512`、`64`、以及下面第 3 步的 `16`，是**同一条 K 维**切成的三层（§3.3 已经钉过，这里对照着读）：

```text
shape_k = 512           ← scheduler.current_shape_k（这次 GEMM 的 K）
        ÷ BLOCK_K=64    ← 一次 TMA 搬进一格 smem = 一个 k-block
        = 8 个 k-block  ← 本层 for 转 8 圈；每圈换一格、等一次 full、敲一次 empty

每个 k-block 的 64
        ÷ WGMMA::K=16   ← 一条 m64n128k16 沿 K 只走 16（硬件指令宽度）
        = 4 条 wgmma    ← 下面第 3 步那个内层 k 循环
```

所以：`num_k_blocks = ceil(current_shape_k / BLOCK_K)`。默认 `K=512` → `512/64=8`。一块 tile 一共发 `8×4=32` 条 wgmma，全部累进同一份 `accum`。`kNumStages=4` **不**出现在这两个除法里：它只决定 smem 同时摊开几格，8 个 k-block 会绕环形缓冲两圈。

第三段 `advance_pipeline`（§7.4.8）与 TMA 同步换格。

循环体按代码顺序：

**1. 把描述符基址拨到当前格（L544–546）**

```544:546:kernel.cuh
                const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);
```

若这行读着像黑盒，先把前面几块拼回来（交叉引用：§3.4 环形格、§7.4.2 smem 布局、§7.6.2 描述符）：

**1.1 数据在哪**

A 和 B 在 smem 里各有 4 格，物理上**首尾相接**排开（§7.4.2）：

```text
smem_a(0)          smem_a(1)          smem_a(2)          smem_a(3)
├── 8 KB ──────────┼── 8 KB ──────────┼── 8 KB ──────────┼── 8 KB ──┤
地址差：0            +8192              +16384             +24576   （字节）
```

TMA 填哪一格、Math 读哪一格，由同一个 `stage_idx`（0…3）点名。`stage_idx=0` 时指针就是 `smem_a(0)`；`=1` 时是 `smem_a(0) + 8192`，以此类推。

**1.2 `a_desc_lo` 已经是什么**

进主循环前（§7.6.2）只对 **`smem_a(0)`** 建过一次描述符，并把低 32 位存成 `a_desc_lo`。里面的 `start_address_` =「第 0 格起点的 smem 字节址 **÷ 16**」（描述符地址单位永远是 16B，见 `cast_smem_ptr(p) >> 4`）。

所以：`a_desc_lo` ≈「指向 stage 0 起点」的低 32 位快照；**还不能**直接当 stage 1/2/3 用。

**1.3 换格时为什么用加法，而不是再调一次 `make_gmma_desc…`**

layout / SBO / LBO 等在高 32 位，整次 kernel 不变。变的只有「矩阵起点往右挪了几格」。第 `stage_idx` 格相对第 0 格的**字节**偏移是：

```text
stage_idx * SMEM_A_SIZE_PER_STAGE     // A：stage_idx * 8192
```

描述符里地址按 **16B 一格**计，所以偏移也要 ÷16：

```text
stage_idx * (SMEM_A_SIZE_PER_STAGE / 16)   // A：stage_idx * 512
```

加到 `a_desc_lo` 上，就得到「当前格起点」的低 32 位 → `a_desc_base_lo`。B 同理，只是每格 16 KB → `/16` 后是 1024。

| | 每格字节 | ÷16 后 | `stage_idx=1` 时加多少 | 含义 |
|--|----------|--------|------------------------|------|
| A | 8192（8 KB） | 512 | `1 * 512` | 描述符起点从格 0 挪到格 1 |
| B | 16384（16 KB） | 1024 | `1 * 1024` | 同上 |

数值核对（`stage_idx=1`）：字节上 `+8192`；描述符单位 `8192/16=512`；`a_desc_lo + 512` 与「对 `smem_a(1)` 重建 desc 再取 `reg32_[0]`」在本配置下等价（LBO=0，加法只推 `start_address_`）。

**1.4 这还不是最终发给 WGMMA 的地址**

`a_desc_base_lo` 只是**这一格、K=0** 的起点。格内还要沿 K 切 4 段（`k = 0,16,32,48`），下一步用 `advance_gmma_desc_lo` 再往基址上加一小段（见下面第 3 步）。

串起来一句话：

```text
a_desc_lo                          ← 第 0 格起点（16B 单位）
+ stage_idx * (每格字节 / 16)      ← 换到第 stage_idx 格
= a_desc_base_lo                   ← 当前格、K=0 的 lo
再 + K 小步偏移                    ← 才是某一条 wgmma 用的 lo
```

**2. `full[stage_idx]->wait(phase)`（L548）**

功能：Math 马上要用这格的 A/B 做 WGMMA。若 TMA 还没搬完（或 `arrive_and_expect_tx` 声明的字节还没减到 0），读到的是旧数据或半截数据。所以先停住，直到「这一圈、这一格」的 `full` 完成。

和 §7.5 的 `empty.wait(phase^1)` 对比：

| | Math `full.wait(phase)` | TMA `empty.wait(phase^1)` |
|--|-------------------------|---------------------------|
| 等谁 | 这一圈 TMA 搬完并 `arrive_and_expect_tx` | 上一圈 Math 用完并 `empty.arrive` |
| 标签 | `phase`（本圈） | `phase^1`（上一圈） |
| 第一圈 `phase=0` | `wait(0)`：等 TMA 第一次填完；没填完就自旋 | `wait(1)`：init 后视为已空，立刻过 |

两边故意差一个奇偶：TMA 第一圈能直接写；Math 第一圈必须等 TMA 真的写完。

**3. `warpgroup_fence_operand` → `warpgroup_arrive` → 4 条 `WGMMA::wgmma` → `warpgroup_commit_batch` → `warpgroup_fence_operand` → `warpgroup_wait<0>`（L550–569）**

先把 `kernel.cuh` 里的函数和它**函数体里那条 PTX** 对上。后文只写左边的 C++ 名；括号里的 PTX 名是官方文档用语，本 `.cuh` 里没有同名函数。

| `kernel.cuh` 里调用的 | 定义 | 函数体发出的 PTX | 干什么 |
|----------------------|------|------------------|--------|
| `warpgroup_fence_operand(reg)` | L293–296 | **无**（空 `asm`） | 编译器屏障，钉住 `reg` |
| `warpgroup_arrive()` | L286–288 | `wgmma.fence.sync.aligned` | 硬件：先前对累加器的普通访问，排在后面的 `WGMMA::wgmma` 之前 |
| `WGMMA::wgmma(...)` | L231 | `wgmma.mma_async…m64n128k16` | 发出一条异步 MMA |
| `warpgroup_commit_batch()` | L289–291 | `wgmma.commit_group.sync.aligned` | 把上面未提交的 `WGMMA::wgmma` 收成一组 |
| `warpgroup_wait<0>()` | L297–301 | `wgmma.wait_group.sync.aligned 0` | 等到「已 `commit`、硬件还没算完」的组数为 0。`WGMMA::wgmma` 是异步的：调用返回后计算可能还在 async proxy 里跑，这批未完成的组有时口语叫「在飞」 |

WGMMA 跑在 **async proxy** 里（术语见 §7.4.4）。调用顺序：

```text
warpgroup_fence_operand(accum[0..63])   // L552–554
warpgroup_arrive()                      // L555
for k in 0..3:
    改 desc lo → 指向格内第 k 段 K
    WGMMA::wgmma(a_desc, b_desc, accum, /*scale_d=*/1)
warpgroup_commit_batch()                // L565
warpgroup_fence_operand(accum[0..63])   // L566–568
warpgroup_wait<0>()                     // L569
```

**`warpgroup_fence_operand`（L293–296）**

`accum` 是同一份 64 个 `float`，但有两套看法。C++ 源码里它是局部数组 `float[64]`，编译器按「普通变量」处理：可以做**指令重排**（把对 `accum` 的写/读挪到别的指令前后），也可以换一只物理寄存器来放它。硬件上它住在**每线程的 GPU 寄存器**里（`WGMMA::wgmma` 的 `d` 必须是寄存器；压力过大才可能 spill 到 local memory），异步 MMA 占用期间普通指令不能碰。编译器默认只看见前一套看法，所以要用 `warpgroup_fence_operand` 在关键行提醒它：这些元素已经是寄存器操作数。

例如：
- 源码是 `accum[0]=0` → `arrive` → `wgmma` → `wait` → epilogue 读 `accum[0]`。没有屏障时，编译器可能把`accum[0]=0`挪到 `arrive` 之后，或把 epilogue 的读提前到 `wait` 之前（指令重排）；
- 也可能觉得 `accum[0]` 还是 0，后面不用 WGMMA 写下的那只寄存器，另用立即数 0（换寄存器，不是重排）。

要把 `accum` 交给 `WGMMA::wgmma` 当累加器 `d`，PTX 对这份寄存器有两条硬要求（[§9.7.15.5](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md)、[§9.7.15.7](../../../../../../../auto_kernel/agent-gpu-skills/cuda_skill/references/ptx-docs/9-instruction-set/9.7.15.7-asynchronouswgmmaproxy-operations.md)）：

1. 普通指令写过这些寄存器之后（本文件是 `accum = {0}`），必须先执行 `warpgroup_arrive()`，才能再交给 `WGMMA::wgmma`。否则行为未定义。
2. `WGMMA::wgmma` 发出去之后，必须先执行 `warpgroup_wait<0>()`，才能再用普通指令读/写这些寄存器。否则行为未定义。  
   同 shape 的多条 `WGMMA::wgmma` 共用同一份 `accum` 时，中间不必再 `warpgroup_arrive()`。

硬件顺序由 `warpgroup_arrive()` / `warpgroup_wait<0>()` 保证。问题在编译器：它看见的是数组，不知道这些元素已经是 WGMMA 占用的寄存器。`WGMMA::wgmma` 内部虽用 `"+f"(d00)`… 绑了 64 个寄存器，那只约束**那一条** `wgmma.mma_async`；NVCC 仍可能把 `accum={0}` 或 epilogue 的 `accum[i]` 读，挪到 `warpgroup_arrive()` 和 `warpgroup_wait<0>()` **之间**，等于在「异步占用尚未 `wait`」时用普通指令碰 `d`，直接违反上面两条。

`warpgroup_fence_operand` 补的就是这一侧。手段：对 `accum[i]` 发空 `asm`，约束 `"+f"(accum[i])`。效果：写在 **554 上面**的对 `accum[i]` 的读写（如清零），编译后仍在 554 上面；写在 **568 下面**的（如 epilogue 的读），编译后仍在 568 下面。不能穿过 554、568 这两行。它不发射 PTX，也不等硬件算完（算完靠 `warpgroup_wait<0>()`）。来自 CUTLASS `cute::warpgroup_fence_operand`。

两次调用就在下面这段（行号是贴文时的 `kernel.cuh` 快照；以后 `.cuh` 若改行，以这段代码本身为准）：

```cpp
/* L552 */    #pragma unroll
/* L553 */    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
/* L554 */        warpgroup_fence_operand(accum[i]);   // 第一次：arrive 前
/* L555 */    warpgroup_arrive();
/*      */    // ...
/* L565 */    warpgroup_commit_batch();
/* L566 */    #pragma unroll
/* L567 */    for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
/* L568 */        warpgroup_fence_operand(accum[i]);   // 第二次：wait 前
/* L569 */    warpgroup_wait<0>();
```

因此要在批次两端各扫一遍 `accum[0..63]`：

| 调用点 | 满足哪条要求 |
|--------|--------------|
| 554：`warpgroup_arrive()`（555）之前 | 要求 1：清零、上一圈结果不能被挪到 `arrive` 之后 |
| 568：`warpgroup_wait<0>()`（569）之前 | 要求 2：下一圈、epilogue 的读不能被挪到 `wait` 之前 |

不要加在两次 `WGMMA::wgmma` 之间（只改描述符、不碰 `accum`），也不要加在 `warpgroup_wait<0>()` 之后才读 `accum` 的地方。

不加的后果：轻则 ptxas 发现批次中间有非 wgmma 指令改了累加器，把 4 条 `WGMMA::wgmma` 拆开串行，变慢；重则违反 PTX，结果未定义。

```293:296:kernel.cuh
__device__ inline void warpgroup_fence_operand(float& reg) {
    asm volatile("" : "+f"(reg) :: "memory");
}
```

语法（GCC / NVCC 扩展 asm，`asm volatile("code" : outputs : inputs : clobbers)`）：

| 片段 | 含义 |
|------|------|
| `volatile` | 不要删掉这条「看起来没做事」的 asm |
| `""` | 指令串为空：不发射任何 PTX |
| `:` 后第一组 | 输出操作数 |
| `"+f"(reg)` | `+` = 读且写（进出发射前后都要活着）；`f` = 约束为 `.f32` 寄存器；`(reg)` = 绑到这个 C++ 变量 |
| 再一个 `:` | 输入操作数（这里没有，所以空着） |
| `:: "memory"` | clobber：假装碰过内存，禁止把前后访存 / 其它 `asm` 挪过这一点 |

**为什么一个 k-block 要 4 条 `wgmma`**

| | 值 | 含义 | 和上面 `512` 的关系 |
|--|----|------|---------------------|
| `shape_k` | 512 | 这块 tile 要累完的 K | 最外层 |
| `BLOCK_K` | 64 | TMA 一次搬进 smem 的 K；上面 `num_k_blocks` 的除数 | `512/64=8` 个 k-block |
| `WGMMA::K` | 16 | 一条 `m64n128k16` 沿 K 只覆盖 16 | `64/16=4` 条/格；沿 K 一共 `512/16=32` 条 |

四条共用同一份 `accum`，中间**不必** `wait`：异步发出去即可；最后一次 `commit` + `wait<0>` 等这 4 条都写回寄存器。`scale_d=1`：四条之间、以及跨 k-block，都是累加。

**`advance_gmma_desc_lo` 在改什么（L561–562）**

```217:221:kernel.cuh
template <uint32_t BLOCK_K>
__device__ inline uint32_t advance_gmma_desc_lo(uint32_t base, uint32_t mn_idx, uint32_t k_idx) {
    return base + (((mn_idx * BLOCK_K + k_idx) * static_cast<uint32_t>(sizeof(nv_bfloat16))) >> 4u);
}
```

这里 `mn_idx=0`，`k_idx = 0,16,32,48`。在「当前格基址」上再加 `k_idx * sizeof(bf16) / 16`，让描述符指向这一小段 K 在 smem 里的起点。只写 `reg32_[0]`（lo），高 32 位 layout 不动。

**`warpgroup_wait<0>` 的 `0`**

模板参数 N 表示「最多还允许几组未完成」。`warpgroup_wait<0>()` = 等到未完成的组数 **清零** 再往下。这里下一句就要 `empty.arrive()`，声明「这格我用完了」；若 MMA 还在读 smem，TMA 可能已经开始覆写。所以必须等到寄存器里的结果落稳。

**4. `empty[stage_idx]->arrive()`（L571–574）**

```571:574:kernel.cuh
                if (lane_idx == 0)
                    empty_barriers(stage_idx)->arrive();
```

功能：告诉 TMA「这一格算完了，可以覆写」。

- 只有 **`lane_idx == 0`** 的线程敲：4 个 math warp × 各 1 次 = **4**，对上 `empty` 的 `init(4)`（§7.4.5）。128 条线程都 `arrive` 也能工作，但要改 `init(128)`，浪费。
- 敲完之后本 warpgroup 进入 `advance_pipeline`，去等下一格的 `full`；此时 TMA 多半已经在填 `s+1`，或卡在 `empty.wait` 上等这 4 次 arrive。

#### 7.6.6 小结：一个 k-block 在 Math 侧

```text
拨 desc 到 stage s
full[s].wait(phase)          ← 等 TMA 填完
fence → arrive
4× wgmma(scale_d=1)          ← 覆盖完 BK=64
commit → fence → wait<0>
empty[s].arrive()（每 warp lane0）← 放行 TMA
advance_pipeline
```

一块 tile 的 `num_k_blocks` 圈跑完，`accum` 里是完整的 `64×128` FP32，进入 §7.7 epilogue。`(stage, phase)` **不重置**，领下一块 tile 时接着转。

### 7.7 Epilogue（L577–628）——在 Math 侧

K 走完、`accum` 里是这块 `64×128` 的 FP32：

1. `tma_store_wait<0>`：等**上一块 tile** 的 TMA Store 结束（下一轮还要用同一块 `smem_d`）。只有发 Store 的 2 条线程 wait（`threadIdx.x < 2`）。
2. `named_barrier_sync(128, 0)`：全体 math 对齐后再 STSM。
3. FP32 → `nv_bfloat162`（一个寄存器装 2 个 BF16）→ `stsm_x2` 一次写 4 个 BF16 进 `smem_d`。地址里的 `col ^= row` 是 128B bank swizzle，本篇当黑盒；TMA Store 按同一 swizzle 反解成逻辑 `[M,N]`。
4. `tma_store_fence`（STSM 走 generic / shared 通路，TMA Store 走 async proxy，中间要跨通路 fence；术语见 §7.4.4）+ 再一次 named barrier。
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
| **device 怎么拿到 `(m,n)`** | `blockIdx.x` 除/模一次，算完退出 | `while (scheduler.get_next_block(...))`（TMA L494、Math L537） |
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

建议对照着读 **L487–522（TMA）** 和 **L524–575（Math）**，同一套 `stage` / `phase`。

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
