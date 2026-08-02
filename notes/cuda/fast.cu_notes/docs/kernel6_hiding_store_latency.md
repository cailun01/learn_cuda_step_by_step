# Kernel 6：藏 Store 延迟 + 软件调度（L2）

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_6.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_5.cuh`（大 tile + 双 Consumer + `setmaxnreg`）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_6.cuh`；相对链接 `../examples/...` 从本 `docs/` 点不开。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 6: Hiding store latencies**（以章节标题为准）  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 477–531 行）  
前序：[kernel5_larger_tile_regs.md](kernel5_larger_tile_regs.md)

术语沿用 Kernel 4/5：**warp-group**、**槽**、`full`/`empty`、`QSIZE`、双 Consumer。  
本文**主线是跨 tile 重叠 Store 与 Load**，以及为此引入的 **持久化 block + 软件调度**；L2 友好调度是从失败里长出来的关键一刀。  
Kernel 5 内部的 wgmma / 双 Consumer / `setmaxnreg` / barrier 257 细节以 [kernel5_larger_tile_regs.md](kernel5_larger_tile_regs.md) 为主，本文只写相对增量。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 为何要藏 Store、怎么藏 | §一句话；§跨 tile 重叠 Store/Load |
| **`Schedule` 是否做异步 Store？** | **§跨 tile 重叠 → `Schedule` 不负责异步 Store** |
| Kernel 5 → 6 改了啥 | §相对 Kernel 5；§本仓库配置 |
| **为何连续调度会掉到 400 TFLOPs** | **§失败：连续 tile 调度** |
| **16×8 tile group / L2** | **§L2 友好调度（主线）** |
| `Schedule<0/1>` 源码 | §软件调度实现 |
| 对着源码 | §源码要点 |

---

## 一句话

Kernel 4/5 用 Producer/Consumer **藏 Load**；Kernel 6 还要藏 **Store**：一个 SM 上的持久化 block 连续处理多个输出 tile——Consumer 把当前 tile 的 C **从寄存器写回 GMEM** 时，Producer 已开始为 **下一个 tile** 做 TMA Load（进 SMEM）。Store（RMEM→GMEM）与 Load（GMEM→SMEM）**不抢同一类片上资源**，可以重叠。

实现前提：grid 不再是「一 tile 一 block」，而是 **`<<<NUM_SM, …>>>`**，由软件决定每个 SM 算哪些 tile。  
调度若只按「连续 tile 分给同一 SM」，blog 掉到 **~400 TFLOPs**；改成 **16×8 tile group、同 group 内空间上邻近** 后，L2 hit ≈ **83%**，吞吐约 **660 TFLOPs**（blog；对照 Kernel 5 ≈ 631，cuBLAS L2 ≈ 70%）。

本仓库 `runKernel6` **直接交付 L2 友好版**：`NUM_SM=128`，`Schedule<1, …, TM=16, TN=8>`（连续调度的 `Schedule<0>` 留在源码里但未 launch）。

---

## 相对 Kernel 5 改了什么

| 项 | Kernel 5 | Kernel 6 | 意图 |
| --- | --- | --- | --- |
| Grid | `(M/BM)×(N/BN)` 个 block | **`NUM_SM` 个 block**（本仓库 **128**） | 每 SM 一个持久化 CTA，跨多个 tile 存活 |
| Tile 归属 | `blockIdx` → 唯一 tile | **`Schedule::next()`** 软件发牌 | 自管调度，才能跨 tile 重叠 |
| 外层循环 | 无（单 tile） | **`for (num_block = schedule.next(); …)`** | 一 CTA 吃完自己的 tile 序列 |
| Barrier / 队列 | 单 tile 内环形 | **跨 tile 复用，不重新 `init`** | Producer 算完当前 tile 立刻填下一 tile |
| `qidx` | 单 tile 的 K 环 | **跨 tile 连续递增取模** | 队列相位在 tile 边界不断开 |
| Tile / 线程 / SMEM / regs | `128×256`，1P+2C，QSIZE=3，setmaxnreg | **不变** | Kernel 6 增量在调度，不在 MMA |
| TMA map 传参 | device 指针 | **`__grid_constant__` 按值** | 与持久化 launch 配套的实现细节 |

**「tile」不是 Kernel 6 新概念。** 从 Kernel 2 起就有：这里说的主要是 **输出 tile**——一个 CTA 负责的一块 C，大小 **`BM×BN`**（本仓库现为 `128×256`）。Kernel 2–5 是 `grid = (M/BM)×(N/BN)`，**一 tile 一 block**；Kernel 6 只改归属方式——同一 CTA 经 `Schedule` 连续拿多个输出 tile。另有 K 方向的 A/B tile（`BM×BK` / `BK×BN`），见 [kernel3_larger_tiles.md](kernel3_larger_tiles.md)、[kernel4_hiding_load_latency.md](kernel4_hiding_load_latency.md)。

---

## Blog 叙事

1. Profiling：写回 C 约 **4572 cycles**；单 chunk Load 约 **1415 cycles** → Store 窗口里大约能塞 **4572/1415 ≈ 3.2** 个 chunk → 下一 tile 的 Consumer 有望「接得上」。  
2. Launch `NUM_SM` 个 block，自己调度 tile；先试「连续 tile 分给同一 SM」→ **~400 TFLOPs**（回退）。  
3. 根因不是重叠逻辑错了，而是 **各 SM 同一时刻处理的 tile 在矩阵上相距太远** → A/B 访问分散 → L2 帮不上忙。  
4. 改成 **16×8 tile group**（同色 tile 同时跑、空间邻近）→ **~660 TFLOPs**，L2 hit **83%**。  
5. 试满 H100 的 **132** SM 反而更慢（**~655**）；tile 数更贴合 **128 = 16×8** 时 L2 更好。本仓库选 **128**。

---

## 本仓库配置（`runKernel6`）

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128 * 3   // 与 Kernel 5 相同：1P + 2C
QSIZE = 3
NUM_SM = 128            // 不用 132；配合 Schedule 的 16×8
Schedule<1, NUM_SM, BM, BN, 16, 8>  // TM=16, TN=8
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(...);
```

| 派生量 | 值 |
| --- | --- |
| 每个 tile group 的 tile 数 | `TM×TN = 16×8 = 128`（= `NUM_SM`） |
| 每 CTA 职责 | 每个 `blockIdx.x` 在每个 tile group 里拿 **1** 个 tile，group 推进后继续拿 |
| Tile / SMEM / regs | 同 Kernel 5（48 KB/槽，QSIZE=3，setmaxnreg 24/240） |

`M` 须被 **128** 整除，`N` 须被 **256** 整除；且 `Schedule<1>` 要求 `(M/BM) % 16 == 0`、`(N/BN) % 8 == 0`（源码 `assert`）。

---

## 跨 tile 重叠 Store / Load

单 tile 时间线（与 Kernel 5 相同）：K 维上 Producer Load 与 Consumer wgmma 已通过环形队列重叠。  
Tile 结尾多了一段 **Store C**——若 CTA 随即退出，这段延迟裸露在外。

持久化之后：

```text
Tile T：
  Producer:  load 各 K chunk → …
  Consumer:  wgmma → store C（RMEM→GMEM，~4572 cycles）

Tile T+1（重叠窗口）：
  Producer:  在 Consumer store T 的同时，继续 empty→TMA→full
             （blog：约能提前填 ~3.2 个 chunk；QSIZE=3 正好接得住）
  Consumer:  store 结束后，从队列下一相位读 Tile T+1 的 full
```

要点：

- Load 落点是 **SMEM**；Store 来源是 **寄存器** → 路径不同，blog 据此认为可以重叠。  
- **不必**为下一 tile 重建 `full`/`empty`；队列与 barrier 跨 tile 复用。  
- Producer / Consumer **各自**持有一份 `Schedule` 对象，但用同一个 `blockIdx.x`、按相同顺序 `next()`，经 barrier 对齐后处理同一串 tile；Producer 靠队列深度跑在 Consumer 前面。

### `Schedule` 不负责异步 Store

易混点：`Schedule` **并不**把 Store 做成异步指令（没有 TMA store / `cp.async` 写回之类）。Consumer 写 C 仍是普通的 **寄存器 → GMEM** 赋值（`block_C[IDX(...)] = d[...]`）。

「藏 Store」指的是 **时间上的重叠**，不是 Store API 异步化：

| 组件 | 作用 |
| --- | --- |
| `Schedule` | **发牌**：下一个算哪个 tile（顺序还会影响 L2） |
| 持久化 `<<<NUM_SM>>>` + 外层 `for (schedule.next())` | 有「下一 tile」，Store 才有东西可重叠 |
| Producer / Consumer + `full`/`empty` + `QSIZE` | Producer 在 Consumer store tile T 时，已在为 tile T+1 做 TMA Load |

一句话：`Schedule` 决定 **算谁**；真正让 Store 被藏住的是 **持久化 CTA + 跨 tile 的 Producer/Consumer 流水线**。

---

## 失败：连续 tile 调度（`Schedule<0>`，~400 TFLOPs）

```cpp
// 伪意：把全局 tile 序号切成 NUM_SM 段，每 SM 拿一段连续区间
st..en = 按 blockIdx 均分 total_blocks
next() → 返回 st++ 直到耗尽
```

单个 SM 内部 tile 是连续的，看起来合理。但看 **所有 SM 的第一个 tile（同时开跑）**：它们落在矩阵上相距很远 → 同时要从 A/B 的很不同区域取数 → **L2 复用差**，GMEM 压力大。  
blog：重叠 Store 的想法没问题，坏在调度；性能从 ~640 掉到 **~400 TFLOPs**。

源码里 `Schedule<0, NUM_SM, BM, BN, TM, TN>` 仍保留，**`matmulKernel6` 未使用它**。

---

## L2 友好调度（`Schedule<1>`，主线，~660 TFLOPs）

把输出 tile 网格划成 **`TM×TN = 16×8`** 的矩形 **tile group**（每个 group **128** 个 tile）。  
同一 tile group 内的 tile 在 M/N 上聚在一起 → 各 SM 同时访问的 A 行带 / B 列带大量重叠 → **吃 L2**。

blog 图示：同色 = 同一时刻调度；示意用 128 SM（便于 16×8 整除）。本仓库即 `NUM_SM=128`、`TM=16`、`TN=8`。

```text
全局线性序号 num = it * NUM_SM + blockIdx.x
  it = 0,1,2,…  → 第 0、1、2… 个 tile group

cur_tile     = num / (TM*TN)     // 落在第几个 16×8 tile group
cur_tile_pos = num % (TM*TN)     // group 内的局部序号 0..127

tile group 左上角：
  m0 = TM * (cur_tile / (N_tiles/TN))
  n0 = TN * (cur_tile % (N_tiles/TN))

group 内偏移：
  m = m0 + cur_tile_pos / TN
  n = n0 + cur_tile_pos % TN

返回线性 tile id：m * N_tiles + n
```

| `it`（tile group 序号） | 各 `blockIdx` 拿到的 tile | 空间关系 |
| --- | --- | --- |
| 0 | 第一个 16×8 tile group 里的 128 个位置 | 彼此邻近 → L2 友好 |
| 1 | 下一个 16×8 tile group | 同上 |
| … | 直到 `num >= M_tiles * N_tiles` | `next()` 返回 -1 |

blog：此调度下 **~660 TFLOPs**，L2 hit **83%**（cuBLAS ~70%）。  
用满 132 SM 可做，但作者实测 **~655**，不如 128——tile 划分更整齐地落入 16×8。

---

## 软件调度实现（源码）

```cpp
template<int VERSION, int NUM_SM, int BM, int BN, int TM, int TN>
struct Schedule;

// VERSION=0：连续区间（blog 失败路径）
// VERSION=1：16×8 tile group（本仓库启用）
Schedule<1, NUM_SM, BM, BN, 16, 8> schedule(M, N, blockIdx.x);
```

`Schedule` 只返回下一个线性 tile id（或 `-1` 结束），**不参与 Store/Load 握手**。重叠机制见上文 §`Schedule` 不负责异步 Store。

`Schedule<1>::next()` 即上一节公式；要求 `total_blocks_m % TM == 0` 且 `total_blocks_n % TN == 0`。

Producer / Consumer 外层同构：

```cpp
for (int num_block = schedule.next(); num_block >= 0; num_block = schedule.next()) {
    int num_block_n = num_block % (N / BN);
    int num_block_m = num_block / (N / BN);
    // Producer: 对该 tile 扫完 K，qidx 连续走环
    // Consumer: memset(d) → 扫完 K → store 该 tile 的 C
}
```

---

## 源码要点（相对 Kernel 5 的增量）

流水线骨架（`full`/`empty`、双 Consumer、`wgmma256`、`setmaxnreg`）与 Kernel 5 **相同**。差异在 **grid + 外层 tile 循环 + 调度器**。

### Host

1. `NUM_SM = 128`；`kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>`。  
2. TMA map 缓存在 host 侧 `CUtensorMap` 值里，kernel 形参为 `__grid_constant__ CUtensorMap`（不再是 device 指针）。

### Device 公共

1. Barrier **只 `init` 一次**（CTA 生命周期）。  
2. 构造 `Schedule<1, …, 16, 8>(M, N, blockIdx.x)`。  
3. `qidx` 在 **所有 tile 的所有 K 迭代** 上连续 `++` 并 `% QSIZE`。

### Producer

`tid==0`：`for` 每个 `schedule.next()` tile → 内层 K 循环 TMA；**tile 之间不停、不重 init**。

### Consumer ×2

对每个 tile：`memset(d)` → K 循环 wgmma → **store 该 tile** → 下一 `schedule.next()`。  
Store 期间 Producer 已在填后续槽位。

### 并行边界

```text
bootstrap: init barriers + __syncthreads（仅一次）
  → 之后无 block 级 sync；跨 tile 只靠 full/empty
每 CTA：
  Producer:  for tile: for k: wait empty → TMA → arrive_tx(full)
  Consumer×2: for tile: memset → for k: wait full → wgmma → arrive empty
                       → store C（与下一 tile 的 Load 重叠）
```

### 未变（相对 Kernel 5）

`BM/BN/BK/QSIZE`、双 Consumer 切 M、`setmaxnreg` 24/240、`make_smem_desc` LBO/SBO、wgmma 形态。

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| 藏 Store：持久化 CTA + 复用队列 | ✅ | ✅ |
| 先讲连续调度 → 400 TFLOPs | 叙事步骤 | `Schedule<0>` 有实现、**未 launch** |
| 再讲 16×8 L2 调度 → 660 | ✅ | **`Schedule<1,16,8>` 一步到位** |
| Launch SM 数 | 先写 132，后发现 128 更好 | **`NUM_SM=128`** |
| L2 hit 83% / cuBLAS 70% | Profiling | 笔记照录 |
| Kernel 5 基线数字 | 文中写 ~640 | 前序笔记按 table **~631.9**；以章节叙事为准即可 |

---

## 数据量直觉

| | Kernel 5 | Kernel 6 |
| --- | --- | --- |
| 每 block 输出 tile 数 | **1** | **多个**（由 `Schedule` 决定） |
| Grid | `(M/128)×(N/256)` | **128**（= `NUM_SM`） |
| Store 是否与下一 tile Load 重叠 | 否（CTA 算完即结束） | **是** |
| 调度 | GPU 默认（一 tile 一 block） | **软件 16×8 tile group** |
| Blog TFLOPs | ~610 → ~631 | 连续调度 ~400 → L2 调度 **~660** |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `runKernel6`：`NUM_SM=128`，`<<<NUM_SM, …>>>` | 持久化 CTA |
| `Schedule<0, …>` | 连续区间（失败路径，未用） |
| `Schedule<1, NUM_SM, BM, BN, 16, 8>` | L2 友好 tile group |
| `schedule.next()` 外层循环 | 跨 tile；Producer/Consumer 共用顺序 |
| `qidx` 跨 tile 连续取模 | 队列相位不断开 |
| barrier 只 init 一次 | 复用 `full`/`empty` |
| `__grid_constant__ CUtensorMap` | TMA map 按值传入 |
| 其余同 `matmul_5.cuh` | 双 Consumer + setmaxnreg + wgmma256 |

---

## 阅读顺序建议

1. §一句话 → §跨 tile 重叠 → **§L2 友好调度**（主线）  
2. 对照 §失败：连续调度，理解为何必须改用 tile group  
3. §软件调度实现 / §源码要点 对着 `matmul_6.cuh`  
4. 寄存器与双 Consumer 回 [kernel5_larger_tile_regs.md](kernel5_larger_tile_regs.md)  
5. 下一步 → [kernel7_faster_barriers.md](kernel7_faster_barriers.md)（PTX `mbarrier`）
