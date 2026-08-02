# Kernel 11：Hilbert 曲线调度（跨 tile group 的 L2）

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_11.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_10.cuh`（异步 TMA Store）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_11.cuh`。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 11: Hilbert Curves**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 716–746 行）  
前序：[kernel10_async_stores.md](kernel10_async_stores.md)、[kernel6_hiding_store_latency.md](kernel6_hiding_store_latency.md)（tile group 调度）

术语：沿用 Kernel 10 的 cluster / async store；调度相关见 Kernel 6 的 **tile group**。  
本文**只改「输出超 tile 的访问顺序」**：用 Hilbert 曲线替换 `Schedule<1>` 的规则栅格遍历，让**跨 tile group** 的相继工作在空间上仍邻近 → L2 更热。  
算子内部（wgmma / multicast / `sC` TMA Store）与 Kernel 10 基本相同。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 为何 Kernel 6 的 16×8 还不够 | §问题：tile group 之间 |
| Hilbert 怎么用到调度上 | §一句话；§Hilbert 调度 |
| Host / Device 怎么接 | §本仓库实现 |
| 相对 Kernel 10 | §相对 Kernel 10 |
| 对着源码 | §源码锚点 |

---

## 一句话

Kernel 6/8–10 的 `Schedule<1>`：同一 **tile group**（同色、同时跑的一批）在空间上聚在一起 → **group 内** L2 很好。  
但 group **之间**若按 Blue → Green → Gray → Red 这种栅格顺序推进，相邻两波可能几乎不共享 A/B → L2 跨波变冷。

Kernel 11：在超 tile 网格（按 cluster 粒度的 `M/(BM·CM) × N/(BN·CN)`）上铺一条 **Hilbert 曲线**，按曲线顺序把活分给各 SM/cluster。曲线任意连续片段覆盖的格子空间邻近 → **跨波次** 仍容易命中 L2。

Blog：**~764 TFLOPs**（约 +1%；约 cuBLAS **107%**）。作者认为到这里可以收束主线了。

---

## 相对 Kernel 10 改了什么

| 项 | Kernel 10 | Kernel 11 | 意图 |
| --- | --- | --- | --- |
| 调度器 | `Schedule<1>`：`it*NUM_SM+block` 推 16×8 波 | **`Schedule<2>`：读预计算表** | Hilbert 序 |
| 调度表 | 无 | Host `createHilbert` → device `_dspace` → CTA `s.space[]` | 离线算曲线 |
| Compute / Store / cluster | async `sC` + 垂直 2-cluster | **同左** | 只换发牌顺序 |
| Kernel 额外参数 | 三个 tensor map | **+ `int* dspace`** | 每 cluster 的 tile 列表 |

---

## Blog 叙事

1. 回顾同色 = 同时调度的 tile group；假设各 SM 耗时相近，不必显式等齐再开下一波。  
2. **Group 内** L2 好；**Group 间** 按颜色顺序走时，Green(#2) 与 Gray(#3) 可能完全不共享 A/B。  
3. 手工交换 Red/Gray 可改善；大规模矩阵上手工排布太难 → **Hilbert 空间填充曲线**。  
4. 曲线保证「连续访问的格子空间上靠近」→ 用曲线序调度超 tile。  
5. **~764 TFLOPs**，约 107% cuBLAS。

---

## 问题：tile group 之间

```text
Schedule<1>（Kernel 6 起）：
  第 0 波：某个 16×8（或调参后的）矩形里的 tile → 彼此邻近 ✅
  第 1 波：下一个矩形
  …

若相邻两波在矩阵上「跳开」：
  上一波留在 L2 的 A/B 行/列带，下一波用不上 → 跨 group L2 命中差
```

Hilbert 要解决的不是「一波之内怎么聚」，而是 **波与波衔接时仍然空间局部**。

---

## Hilbert 调度

[Hilbert curve](https://en.wikipedia.org/wiki/Hilbert_curve)：填满矩形网格的曲线，任意连续段覆盖的单元彼此邻近。

算法（blog）：

```text
在超 tile 网格 [M_tiles × N_tiles] 上生成 Hilbert 序
→ 按该顺序把 tile 赋给各 SM（本仓库：各 cluster 调度单元）
→ 同一时刻仍是「一批 SM 各拿一个」；只是「下一批」在空间上更贴「上一批」
```

本仓库粒度是 **cluster 超 tile**（与 Kernel 8+ 一致）：

```text
M_tiles = CEIL_DIV(M, BM*CLUSTER_M)
N_tiles = CEIL_DIV(N, BN*CLUSTER_N)
CORES   = NUM_SM / (CLUSTER_M*CLUSTER_N)   // 128/2 = 64
```

每个 core（cluster）拿到一条最多 `SPACE_LEN=128` 的 `(block_m, block_n)` 列表；CTA 内再用 `rank_m/rank_n` 拆成真实输出 tile（与 Kernel 10 相同）。

---

## 本仓库实现

### Host：`createHilbert`

```cpp
createHilbert(M_tiles, N_tiles, CORES, space);
// space[core * SPACE_LEN + j] = (block_m << 16) | block_n
// 未用满的槽为 -1
```

要点：

1. `dim = 下一幂次`，覆盖 `max(M_tiles,N_tiles)`，在 `dim×dim` 上走 `d2xy` Hilbert。  
2. 只保留 `x < M_tiles && y < N_tiles` 的点。  
3. 沿曲线 **round-robin** 分给 `FCORES`（源码里 64）条队列。  
4. 再做一次负载微调，写入 `space`。  
5. `cudaMemcpy` 到 `_dspace`，按 `(M,N)` 缓存（与 TMA map 一同重建）。

### Device：搬表 + `Schedule<2>`

```cpp
// clusterid 选表：每 cluster 一行 SPACE_LEN
if (threadIdx.x < SPACE_LEN)
    space[threadIdx.x] = dspace[rank * SPACE_LEN + threadIdx.x];

Schedule<2, ...> schedule(..., &space[0]);

bool next(int &block_m, int &block_n) {
    int now = space[it++];
    if (now == -1) return false;
    block_m = now >> 16;
    block_n = now & 0xffff;
    return true;
}
```

**设备上不算 Hilbert**，只顺序读预计算坐标。  
读完后仍：

```cpp
num_block_m = num_block_m * CLUSTER_M + rank_m;
num_block_n = num_block_n * CLUSTER_N + rank_n;
```

### 未变（相对 Kernel 10）

垂直 cluster、`sC` + `store_async`、`ScaleD=0` 首条、双 Consumer、`QSIZE=3`、`setmaxnreg`。

---

## 本仓库配置（`runKernel11`）

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128*3, QSIZE = 3
CLUSTER_M = 2, CLUSTER_N = 1, NUM_SM = 128
SPACE_LEN = 128
kernel<<<NUM_SM, ...>>>(..., d_tma_map_C, A, B, _dspace);
```

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| 跨 tile group L2 不佳 → Hilbert | ✅ | ✅ |
| 曲线序调度输出 tile | ✅ | 在 **cluster 超 tile** 网格上建曲线 |
| ~764 TFLOPs / ~107% cuBLAS | ✅ | 笔记照录 |
| 设备侧怎么实现 | 未给代码 | Host `createHilbert` + `Schedule<2>` 查表 |
| 与 async store / cluster 关系 | 接在 Kernel 10 后 | 叠加，不替换 Store 路径 |

---

## 数据量直觉

| | Kernel 10 | Kernel 11 |
| --- | --- | --- |
| 发牌 | 规则 16×8 波（`Schedule<1>`） | **Hilbert 序表（`Schedule<2>`）** |
| L2 关注点 | group 内 | **group 内 + group 间衔接** |
| Blog TFLOPs | ~758 | **~764**（约 +1%） |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `createHilbert` / `d2xy` | Host 生成 Hilbert 序并分给各 core |
| `_dspace` | Device 上的调度表 |
| `SMem::space[SPACE_LEN]` | CTA 内缓存本 cluster 的列表 |
| `Schedule<2>::next` | 解码 `(m<<16)|n` |
| `dspace[rank*SPACE_LEN+…]` | `rank = clusterid` 选行 |
| 其后 `rank_m/rank_n` 展开 | 与 Kernel 8–10 相同的 cluster 几何 |

---

## 阅读顺序建议

1. §问题（跨 tile group）→ §Hilbert 调度 → §本仓库实现  
2. 异步 Store 回 [kernel10_async_stores.md](kernel10_async_stores.md)  
3. 早期 16×8 tile group 回 [kernel6_hiding_store_latency.md](kernel6_hiding_store_latency.md)  
4. Blog 下一节是 Conclusion；仓库后续 → [kernel12_stmatrix_async_store.md](kernel12_stmatrix_async_store.md)（`stmatrix` / 分条 TMA Store；blog 无章）
