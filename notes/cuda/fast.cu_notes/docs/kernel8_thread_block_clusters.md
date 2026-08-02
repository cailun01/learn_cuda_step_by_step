# Kernel 8：Thread Block Clusters + TMA Multicast

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_8.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_7.cuh`（PTX `mbarrier`）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_8.cuh`。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 8: Thread Block Clusters**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 598–631 行）  
前序：[kernel7_faster_barriers.md](kernel7_faster_barriers.md)

术语沿用 Kernel 6/7：**warp-group**、**槽**、`full`/`empty`、`QSIZE`、双 Consumer、tile group、`Schedule`、`mbarrier`。  
本文**主线是 Hopper cluster：跨 SM 协同 + TMA multicast 少搬一份共享输入**。  
Producer/Consumer 流水线与轻量 barrier 以前序为准；本文只写相对增量。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| Cluster / multicast 是什么 | §一句话；§Thread Block Clusters；§TMA Multicast |
| 为何垂直 2-tile 最快 | §垂直 cluster（本仓库默认） |
| Kernel 7 → 8 改了啥 | §相对 Kernel 7；§本仓库配置 |
| 跨 SM barrier / 谁发 multicast | §Cluster 同步；§源码要点 |
| 对着源码 | §源码锚点 |

---

## 一句话

Hopper 的 **thread block cluster** 把多个 CTA 绑在一起、跨多个 SM 同时跑，彼此可同步、协作取数。  
邻近输出 tile 往往共享 A 或 B 的同一 K-chunk：不必每个 SM 各自从 L2/GMEM 再搬一遍，可用 **TMA multicast** 一次加载、投递给 cluster 内多个 SM（比「各读一次 L2」更快）。

典型场景（blog 图）：**垂直相邻**两块输出 tile（同 N、不同 M）→ **B 相同、A 不同** → 对 B 做 multicast。  
本仓库默认 **`CLUSTER_M=2, CLUSTER_N=1`**（垂直 2 CTA），blog：**~734 TFLOPs**（约 cuBLAS **102%**）。更大 cluster（如 2×2 / size 4）更慢，多半卡在 **跨 SM 同步成本**。

---

## 相对 Kernel 7 改了什么

| 项 | Kernel 7 | Kernel 8 | 意图 |
| --- | --- | --- | --- |
| Cluster | 无（单 CTA） | **`__cluster_dims__(CLUSTER_M*CLUSTER_N, 1, 1)`** | 跨 SM 绑一组 CTA |
| TMA Load | 普通 `load_async` | **可 `load_async_multicast`** | 共享 A/B chunk 只搬一次 |
| Barrier 作用域 | CTA 内 `mbarrier` | **+ `arrive_cluster` / cluster barrier** | 跨 SM 还槽 / 初始化对齐 |
| `empty` expected | `num_consumers`（2） | **`num_consumers * CLUSTERS`（2×2=4）** | 每个 peer CTA 都要还槽 |
| Schedule 粒度 | 按单 tile `BM×BN` | **按 cluster 超 tile `BM*CM × BN*CN` 发牌，再拆 rank** | 同 cluster 拿到相邻 tile |
| Tile / 线程 / QSIZE / regs | `128×256`，1P+2C，QSIZE=3 | **同左**（`BM=64*2`） | 增量在 cluster，不在 MMA shape |

---

## Blog 叙事

1. Cluster = 多 CTA 跨多 SM 协同；kernel 上声明 `__cluster_dims__(2,1,1)` 等。  
2. 邻近 tile 共享输入 chunk → **TMA multicast**（PTX，无 CUDA wrapper）。  
3. 垂直两 tile：A 不同、B 相同 → multicast B。  
4. 跨 SM 同步：barrier `arrive` 带 `cluster`（源码 `arrive_cluster` + `mapa`）。  
5. **~734 TFLOPs**；垂直 2 最快，补偿不方正的 `128×256`；更大 cluster 因 inter-SM sync 变慢。

---

## Thread Block Clusters

```cpp
__global__ void __cluster_dims__(CLUSTER_M * CLUSTER_N, 1, 1)
matmulKernel8<..., CLUSTER_M, CLUSTER_N>(...);
```

| 概念 | 含义 |
| --- | --- |
| **Cluster** | 一组同时驻留、可互相同步的 CTA（跨多个 SM） |
| **`CLUSTERS`** | `CLUSTER_M * CLUSTER_N`（本仓库 = 2） |
| **`%cluster_ctarank`** | CTA 在 cluster 内的 rank（0 … CLUSTERS-1） |
| **`rank_m` / `rank_n`** | `rank / CLUSTER_N`、`rank % CLUSTER_N`：在 M/N 方向上的格子坐标 |

本仓库：`CLUSTER_M=2, CLUSTER_N=1` → 两 CTA 沿 **M（垂直）** 排列；`rank_m ∈ {0,1}`，`rank_n = 0`。

初始化后用 **cluster-wide** 同步（替代单 CTA 的 `__syncthreads` 语义升级）：

```cpp
asm volatile("barrier.cluster.arrive;\n" : :);
asm volatile("barrier.cluster.wait;\n" : :);
```

---

## TMA Multicast

PTX（blog / 源码封装为 `load_async_multicast`）：

```text
cp.async.bulk.tensor.… .mbarrier::complete_tx::bytes.multicast::cluster
```

比「两个 SM 各自从 L2 读同一 B」更省：硬件把同一笔 bulk 拷贝投到 cluster 内 mask 指定的 CTA。

### 垂直 cluster（本仓库默认）

```text
Cluster 内两个输出 tile（同 N 列、上下相邻 M）：
  Tile (m,   n)  → 需要 A 行带 m、B 列带 n
  Tile (m+1, n)  → 需要 A 行带 m+1、B 列带 n   ← B 相同

→ A：各 CTA 自己 load_async（CLUSTER_N==1 时走非 multicast 分支）
→ B：仅 rank_m==0 发 load_async_multicast，mask 盖住同列两个 CTA
```

源码逻辑（`CLUSTER_M=2, CLUSTER_N=1`）：

```cpp
// A：无水平邻居 → 普通 load
load_async(&sA[...], ...);

// B：垂直 multicast；仅 rank_m==0 发起
if (rank_m == 0) {
    load_async_multicast(&sB[...], ..., col_mask << rank_n);
}
```

`col_mask`：沿 M 方向、同一 `rank_n` 列上的 CTA 位图（垂直 2 时即两个 bit）。

### 水平 / 更大 cluster（源码支持，默认未开）

| 配置 | 共享谁 | 谁发起 multicast |
| --- | --- | --- |
| `CLUSTER_N > 1` | 同行水平邻居共享 **A** | `rank_n == 0` 对 A multicast |
| `CLUSTER_M > 1` | 同列垂直邻居共享 **B** | `rank_m == 0` 对 B multicast |
| 2×2 等 | A、B 都可能 multicast | 源码 `constexpr` 两分支都开 |

Blog：实现支持多种 shape，实测 **垂直 2** 最快；size 4 等更慢 ≈ inter-SM 同步贵。

---

## Cluster 同步（barrier）

相对 Kernel 7：

| | Kernel 7 | Kernel 8 |
| --- | --- | --- |
| `full` expected | 1（本 CTA 的 TMA tx） | **仍 1**（每 CTA 自己的 full；multicast 完成也会 complete_tx） |
| `empty` expected | `num_consumers`（2） | **`num_consumers * CLUSTERS`（4）** |
| 还 `empty` | 本 CTA `arrive` | **`arrive_cluster(&empty[qidx], peer_cta_id)`** 向 peer 的 barrier 报到 |
| Wait `full` | `wait`（CTA） | 仍主要是本 CTA `wait(&full[qidx], p)` |

Consumer bootstrap / 还槽：

```cpp
if (tid < CLUSTERS) arrive_cluster(&empty[qidx], tid);
// 用 mapa 把本 CTA 的 empty 地址映射到 cluster 内 cta_id 的 shared，再 mbarrier.arrive.shared::cluster
```

含义：每个 Consumer 代表线程向 **cluster 内每个 peer CTA** 的 `empty` 各报到一次，凑齐 `num_consumers * CLUSTERS` 后，该 peer 的 Producer 才能重用该槽。

另有 `wait_cluster`（`try_wait.parity.acquire.cluster`）封装在源码中；本 kernel 热路径上 Consumer 等 `full` 仍用 CTA 域 `wait`。

---

## Schedule：按 cluster 超 tile 发牌

```cpp
Schedule<1, NUM_SM/CLUSTERS, BM*CLUSTER_M, BN*CLUSTER_N, 16/CLUSTER_M, 8/CLUSTER_N>
    schedule(M, N, /*先用 cluster id，再换成 ctarank 拆坐标*/);
```

本仓库：`NUM_SM/2=64` 个「调度单元」，超 tile 为 **`(BM*2)×BN = 256×256`**，tile group 参数变为 `TM=8, TN=8`。

拿到超 tile 坐标后，用 rank 拆成该 CTA 的真实输出 tile：

```cpp
num_block_n = num_block_n * CLUSTER_N + rank_n;
num_block_m = num_block_m * CLUSTER_M + rank_m;
```

这样同一 cluster 内两个 CTA 始终分到 **垂直相邻** 的 `(m,n)` / `(m+1,n)`，满足 B 可 multicast 的几何条件。

---

## 本仓库配置（`runKernel8`）

```cpp
BM = 64*2;          // 128
BN = 256;
BK = 64;
NUM_THREADS = 128*3;
QSIZE = 3;
CLUSTER_M = 2;
CLUSTER_N = 1;      // 垂直 cluster
NUM_SM = 128;       // 必须被 CLUSTERS 整除
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(...);
// __cluster_dims__(2, 1, 1)
```

| 派生量 | 值 |
| --- | --- |
| `CLUSTERS` | 2 |
| 每 CTA 输出 tile | 仍 `128×256` |
| Cluster 覆盖的 C | 约 `256×256`（两块上下拼） |
| `empty` expected | `2 * 2 = 4` |
| Multicast | **B**（垂直） |

要求：`(M/BM) % CLUSTER_M == 0`，`(N/BN) % CLUSTER_N == 0`。

---

## 源码要点

### Producer（`tid==0`）

1. `wait(&empty[qidx], p)`  
2. `expect_bytes(&full[qidx], A+B 字节)`  
3. 按 `CLUSTER_N` / `CLUSTER_M` 决定 A/B 走 `load_async` 还是 `load_async_multicast`（仅指定 rank 发起）  

### Consumer

1. Bootstrap：`tid < CLUSTERS` 时 `arrive_cluster` 填空各 peer 的 `empty`  
2. `wait(&full[qidx], p)` → wgmma → `arrive_cluster` 还槽  
3. Store 本 CTA 的 `BM×BN`（带 M/N 边界判断）  

### 未变（相对 Kernel 7 骨架）

双 Consumer、`setmaxnreg`、QSIZE=3、跨 tile 持久化、`mbarrier` phase 绕环、`wgmma256`。

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| `__cluster_dims__` / cluster | ✅ | ✅（`CLUSTER_M*CLUSTER_N`） |
| TMA multicast PTX | ✅ | `load_async_multicast` |
| 垂直 2-tile 共享 B | ✅ | **`CLUSTER_M=2, CLUSTER_N=1` 默认** |
| 支持其它 cluster shape | ✅ | 模板参数 + `constexpr` 分支 |
| ~734 TFLOPs / 102% cuBLAS | ✅ | 笔记照录 |
| 更大 cluster 更慢 | ✅（inter-SM sync） | 未改默认；保留参数可试 |

---

## 数据量直觉

| | Kernel 7 | Kernel 8 |
| --- | --- | --- |
| CTA 协作范围 | 单 SM | **2 SM cluster（默认）** |
| 同 N 上下两 tile 的 B | 各搬一份 | **multicast 一份** |
| Blog TFLOPs | ~704 | **~734**（略超 cuBLAS） |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `__cluster_dims__(CLUSTER_M*CLUSTER_N, 1, 1)` | 声明 cluster 大小 |
| `load_async_multicast` / `multicast::cluster` | TMA 一次投多 CTA |
| `arrive_cluster` + `mapa.shared::cluster` | 跨 SM 给 peer barrier 报到 |
| `barrier.cluster.arrive/wait` | cluster 级初始化同步 |
| `empty` init：`num_consumers*CLUSTERS` | 跨 CTA 还槽配额 |
| `rank_m` / `rank_n` + Schedule 超 tile | 保证邻居几何可 multicast |
| `runKernel8`：`CLUSTER_M=2, CLUSTER_N=1` | 垂直 2（blog 最快配置） |

---

## 阅读顺序建议

1. §一句话 → §TMA Multicast（垂直 2）→ §Cluster 同步  
2. Barrier / 流水线回 [kernel7_faster_barriers.md](kernel7_faster_barriers.md)  
3. 调度 / 藏 Store 回 [kernel6_hiding_store_latency.md](kernel6_hiding_store_latency.md)  
4. 下一步 → [kernel9_micro_optimizations.md](kernel9_micro_optimizations.md)（Store 重排 / `__stwt` / `ScaleD`）
