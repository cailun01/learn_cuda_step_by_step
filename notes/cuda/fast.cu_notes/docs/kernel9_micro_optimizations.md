# Kernel 9：微优化（Store 重排 / `__stwt` / ScaleD）

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_9.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_8.cuh`（cluster + TMA multicast）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_9.cuh`。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 9: Micro-optimizations**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 632–683 行）  
前序：[kernel8_thread_block_clusters.md](kernel8_thread_block_clusters.md)

术语沿用 Kernel 8：cluster、multicast、双 Consumer、`mbarrier`、输出 tile。  
本文**没有新的大结构**，只是在 Kernel 8 骨架上叠三处小优化。  
流水线 / cluster 细节以前序为准。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 三处微优化分别是啥 | §一句话；§三条微优化 |
| Store 为何重排 / `__stwt` | §重排 Store；§跳过 L1/L2 |
| 为何少 `memset` | §首条 wgmma 用 `ScaleD=0` |
| 与源码是否完全一致 | §与 Blog / 源码对齐 |
| 对着源码 | §源码锚点 |

---

## 一句话

在 Kernel 8（~734 TFLOPs）上做三件小事：

1. **重排 Store 顺序**：按目标列聚拢写回（C 为 column-major），让相邻指令写邻近地址。  
2. **`__stwt` 写 GMEM**：绕过 L1/L2，给 A/B 多留一点 cache 压力空间。  
3. **首条 wgmma 设 `ScaleD=0`**：该条做 `D = A*B` 而非 `D = A*B+D`，用硬件标志代替「整块累加器先清零」的意图。

合计约 **734 → 747 TFLOPs**（blog）；收益变小，进入递减区。

---

## 相对 Kernel 8 改了什么

| 项 | Kernel 8 | Kernel 9 | 意图 |
| --- | --- | --- | --- |
| Store 顺序 | 按 fragment 下标 0…7 顺序写 | **按列成对重排**（先 `row+8` 再 `row` 等同列） | 邻近写 → 略好带宽/合并 |
| Store 指令 | 普通 `block_C[...] = v` | **`__stwt(&block_C[...], v)`** | 写直达 GMEM，少污染 L1/L2 |
| 新 tile 累加器 | 全程 `wgmma<…, ScaleD=1>` + `memset(d,0)` | **第一个 K 块首条 `ScaleD=0`，其后 `ScaleD=1`** | 用 MMA 标志控制是否累加 |
| Cluster / 调度 / barrier | 垂直 2-cluster 等 | **不变** | 纯微优化 |

---

## Blog 叙事

1. 重排多寄存器写回顺序，使连续 store 落在邻近地址。  
2. `__stwt` 跳过 L1/L2，把 cache 更多留给 A/B。  
3. Tensor Core 可用 flag 在 `C=A*B` 与 `C=A*B+C` 间切换；新输出 tile 的**第一条** MMA 用非累加，避免每次 `memset` 清寄存器。  
4. 合计 **~747 TFLOPs**；开始明显 diminishing returns。

---

## 三条微优化

### 1. 重排 Store（按列聚拢）

C 布局是 **column-major**：`IDX(i,j) = j*M + i`，同一列上下元素地址相邻。  
把同一 `col` 的两次写排在一起（blog / 源码）：

```cpp
#define ST(i, j, v) __stwt(&block_C[IDX(i, j)], v);

ST(row+8, col,   d[...][2]);
ST(row,   col,   d[...][0]);

ST(row+8, col+1, d[...][3]);
ST(row,   col+1, d[...][1]);

ST(row+8, col+8, d[...][6]);
ST(row,   col+8, d[...][4]);

ST(row+8, col+9, d[...][7]);
ST(row,   col+9, d[...][5]);
```

相对 Kernel 8 的「先写 `row` 再写 `row+8`、且按 0,1,2,3… 顺序」，这里按 **目的列** 成组，让指令流上的连续 store 更贴地址空间。

### 2. `__stwt`：写旁路 L1/L2

```cpp
#define ST(i, j, v) __stwt(&block_C[IDX(i, j)], v);
```

`__stwt` = store with cache streaming / write-through 类提示（CUDA 提供），意图是 **C 的写不必占用 L1/L2**，把缓存容量更多留给还要反复读的 A/B。  
代价/收益都小，和重排叠在一起贡献一部分 TFLOPs。

### 3. 首条 wgmma 用 `ScaleD=0`（少依赖清零）

`wgmma` 模板参数里的 **`ScaleD`**：

| `ScaleD` | 语义 |
| --- | --- |
| **0** | `D = A*B`（不读旧 D） |
| **1** | `D = A*B + D`（累加） |

新输出 tile 的**第一个 K 子块、第一条**指令：

```cpp
wgmma<WGMMA_N, 0, 1, 1, 0, 0>(d[m_it], ...);  // 覆盖写入
// 同一 BK 内后续 k_it、以及后续 block_k_iter：
wgmma<WGMMA_N, 1, 1, 1, 0, 0>(...);           // 正常累加
```

源码把 **`block_k_iter == 0`** 剥成单独一段：内部再对第一个 `64` 宽的 K 条带用 `ScaleD=0` 开头，其余全程 `ScaleD=1`。

Blog 意图：用这条硬件路径 **代替** 每个 tile 前的 `memset(d, 0, sizeof(d))`。

---

## 本仓库配置

与 Kernel 8 相同：

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128*3, QSIZE = 3
CLUSTER_M = 2, CLUSTER_N = 1, NUM_SM = 128
```

---

## 与 Blog / 源码对齐

| 项 | Blog | 本仓库 `matmul_9.cuh` |
| --- | --- | --- |
| Store 按列重排 | ✅ | ✅（与 blog 片段同序） |
| `__stwt` | ✅ | ✅ |
| 首条 `ScaleD=0` | ✅ | ✅（第一 K 块剥出来写） |
| 去掉 `memset` | 叙事目标 | **仍保留** `memset(d, 0, sizeof(d))`（在 `ScaleD=0` 之外）；功能上首条非累加后清零偏冗余，属源码未删干净或保险写法 |
| ~747 TFLOPs | ✅ | 笔记照录 |

---

## 源码要点（相对 Kernel 8 的增量）

1. Consumer store：`ST` → `__stwt` + 列优先重排。  
2. 每个输出 tile：K 循环拆成「`block_k_iter==0` 一段（含首条 `ScaleD=0`）」+「`block_k_iter>=1` 全 `ScaleD=1`」。  
3. 其余：cluster / multicast / `arrive_cluster` / Schedule / `setmaxnreg` **同 Kernel 8**。

---

## 数据量直觉

| | Kernel 8 | Kernel 9 |
| --- | --- | --- |
| 大结构 | cluster + multicast | **同左** |
| Store | 普通写、默认顺序 | **`__stwt` + 按列重排** |
| 新 tile 累加器 | `memset` + 全 `ScaleD=1` | **首条 `ScaleD=0`**（源码仍带 `memset`） |
| Blog TFLOPs | ~734 | **~747** |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `#define ST(...) __stwt(...)` | 写旁路 cache |
| `ST(row+8,col,…)` 再 `ST(row,col,…)` 成对 | 按列重排 |
| `wgmma<WGMMA_N, 0, …>`（首 K） | `D=A*B`，不累加旧值 |
| `wgmma<WGMMA_N, 1, …>`（其后） | 正常累加 |
| `block_k_iter==0` 剥段 | 只在 tile 开头用一次 `ScaleD=0` |
| 其余同 `matmul_8.cuh` | cluster / multicast 骨架 |

---

## 阅读顺序建议

1. §三条微优化（Store → `__stwt` → `ScaleD`）  
2. Cluster / multicast 回 [kernel8_thread_block_clusters.md](kernel8_thread_block_clusters.md)  
3. 下一步 → [kernel10_async_stores.md](kernel10_async_stores.md)（寄存器 → sC → TMA Store）
