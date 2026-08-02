# Kernel 10：异步 Store（寄存器 → SMEM → TMA → GMEM）

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_10.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_9.cuh`（微优化：`__stwt` / Store 重排 / `ScaleD`）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_10.cuh`。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 10: Async Stores**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 685–714 行）  
前序：[kernel9_micro_optimizations.md](kernel9_micro_optimizations.md)

术语沿用 Kernel 8/9：cluster、multicast、双 Consumer、`mbarrier`、输出 tile。  
本文**主线是把 C 的写回改成异步 TMA Store**：先落到 SMEM 的 `sC`，再 `store_async` 出去。  
代价是 SMEM 多一块 `BN×BM` 的 C buffer，队列可用空间更紧；blog 说不好先验判断，试了之后约 **+2% → 758 TFLOPs**。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 异步 Store 路径长什么样 | §一句话；§路径 |
| 相对 Kernel 9 改了啥 | §相对 Kernel 9 |
| `sC` / `bar.sync` / 谁发 TMA | §本仓库握手 |
| SMEM 预算 | §SMEM 代价 |
| 对着源码 | §源码锚点 |

---

## 一句话

Kernel 6–9 藏 Store，靠的是 **持久化 CTA 时间重叠** 或 **`__stwt` 旁路 cache**，写回仍是线程直接打 GMEM。  
Kernel 10 换路径：**寄存器 → `sC`（SMEM）→ TMA `store_async` → GMEM**，Store 与后续计算/Load 可以更像异步 bulk 一样交给硬件。

代价：SMEM 增加整块输出 tile 的 `sC[BN*BM]`，A/B 环形队列更挤。  
Blog：**~758 TFLOPs**（相对 Kernel 9 ~747 再约 +2%）。

---

## 相对 Kernel 9 改了什么

| 项 | Kernel 9 | Kernel 10 | 意图 |
| --- | --- | --- | --- |
| C 写回 | 线程 `__stwt` 直写 GMEM | **先写 `sC`，再 TMA Store** | 异步 bulk 写回 |
| SMEM | `A`/`B` 队列（+ 独立 barrier） | **+ `C[BN*BM]`**；barrier 并进 `SMem` | 输出暂存 |
| C 的 TMA map | 无 | **`tensorMapC`（`swizzle=false`）** | Store 目的地描述符 |
| Kernel 形参 | `bf16* C` + A/B maps | **仅三个 `__grid_constant__` map（C,A,B）** | 不再传 C 指针 |
| Store 前同步 | 无（直接写 GMEM） | **`wait_group 0` → 写 `sC` → `bar.sync` → `store_async`** | 等上笔 TMA / 等全 Consumer 写完 `sC` |
| Cluster / QSIZE / tile | 垂直 2，`QSIZE=3`，`128×256` | **同左** | 增量在 Store 路径 |

---

## Blog 叙事

1. Store 已经抠过一轮；另一条路：寄存器先落 SMEM，再用 TMA 异步写 GMEM。  
2. Caveat：`sC` 占 SMEM → 队列更紧，好坏难先验，先试。  
3. 伪代码：`wait_group` → 写 `sC` → `bar.sync`（256 Consumer）→ 某 Consumer 线程 `store_async` + `commit_group`。  
4. **~758 TFLOPs**（再 +2%）；点子快用完，下一章上 Hilbert。

---

## 路径：寄存器 → `sC` → TMA → GMEM

```text
每个输出 tile 算完后：

1) cp.async.bulk.wait_group 0
   → 等上一笔尚未完成的 TMA Store（跨 tile 重叠写回）

2) 两个 Consumer 把自己的累加结果写到 sC 的对应 M 条带
   （不再 __stwt 到 GMEM）

3) bar.sync（256 线程 = 两个 Consumer warp-group）
   → 保证整块 sC 写完

4) threadIdx.x == 128（第一个 Consumer 组的 tid==0）
   → store_async(tensorMapC, sC, …)
   → cp.async.bulk.commit_group
```

与 Kernel 6「藏 Store」的差别：那里是 **下一 tile 的 Load** 去盖当前 Store 延迟；这里是 **Store 本身变成异步 bulk**，并可与后续工作重叠（靠 `wait_group` 在下一 tile 写 `sC` 前回收）。

---

## 本仓库握手（对着源码）

### SMEM 布局

```cpp
struct SMem {
    bf16 A[BM*BK*QSIZE];
    bf16 B[BK*BN*QSIZE];
    bf16 C[BN*BM];              // 整块输出 tile
    uint64_t full[QSIZE], empty[QSIZE];
};
```

### 写 `sC`

```cpp
bf16* block_sC = sC + wg_idx*B_WG_M*BN;  // Consumer 0/1 各一条 M 带
// ST: block_sC[(j)*B_WG_M + (i) + yo] = v;
```

布局按 **每 Consumer 的 `B_WG_M×BN` 条带** 排列（不是直接 column-major 的全局 C 下标）；整块交给 TMA 时用 `tensorMapC` 的 box 几何对齐。

### 谁发 TMA Store

```cpp
asm volatile("bar.sync 10, 256;\n");   // blog 写 bar.sync 1；源码用 barrier id 10
if (threadIdx.x == 128) {
    store_async(&tensorMapC, &sC[0], num_block_m*BM, num_block_n*BN);
    asm volatile("cp.async.bulk.commit_group;");
}
```

`threadIdx.x == 128` = 第一个 Consumer warp-group 的线程 0（Producer 占 0–127）。

### `store_async` PTX

```text
cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group
  [tma_desc, {…}], [sC];
```

Host：

```cpp
d_tma_map_C = create_tensor_map<BN, BM, /*swizzle=*/false>(C, N, M);
```

C 侧 **关闭 128B swizzle**（`swizzle=false`）；map 按 `(N, M)` 与 column-major C 一致。

---

## SMEM 代价

本仓库仍 `QSIZE=3`，额外 `sC = BN*BM*sizeof(bf16) = 256×128×2 = 64 KB`。

粗算动态 SMEM：

```text
A: 128×64×3×2 = 48 KB
B: 64×256×3×2 = 96 KB
C: 256×128×2  = 64 KB
+ barriers
≈ 208 KB+  < 256 KB（源码 static_assert）
```

Blog 的 caveat：队列与 `sC` 抢预算；这里没有再降 `QSIZE`，靠 H100 大 SMEM 硬塞进去。

---

## 本仓库配置（`runKernel10`）

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128*3, QSIZE = 3
CLUSTER_M = 2, CLUSTER_N = 1, NUM_SM = 128
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(..., d_tma_map_C, d_tma_map_A, d_tma_map_B);
```

仍保留 Kernel 9 的 **`ScaleD=0` 首条 MMA**；Store 侧不再用 `__stwt`（改走 `sC`）。

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| `sC` + TMA async store | ✅ | ✅ |
| `wait_group` → 写 sC → `bar.sync` → `store_async` | ✅ | ✅ |
| `bar.sync` 参与者 256 | ✅ | ✅（`bar.sync 10, 256`） |
| 发起线程 `threadIdx.x == 128` | ✅ | ✅ |
| `QSIZE` 因 sC 变紧 | 提到风险 | **仍为 3**；总 SMEM &lt; 256 KB |
| ~758 TFLOPs | ✅ | 笔记照录 |
| C tensor map / 无 `bf16* C` 形参 | 伪代码略 | Host 建 `d_tma_map_C`，`swizzle=false` |

---

## 数据量直觉

| | Kernel 9 | Kernel 10 |
| --- | --- | --- |
| C 写回 | 线程 → GMEM（`__stwt`） | **线程 → sC → TMA → GMEM** |
| 额外 SMEM | 无整块 C | **+64 KB `sC`** |
| Blog TFLOPs | ~747 | **~758** |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `SMem::C[BN*BM]` | 输出 tile 暂存 |
| `store_async` | SMEM→GMEM TMA |
| `cp.async.bulk.wait_group 0` | 等上一笔 async store |
| `bar.sync 10, 256` | 两 Consumer 组写完 `sC` |
| `threadIdx.x == 128` | 单线程提交 TMA store |
| `create_tensor_map<BN, BM, false>` | C 的 map，无 swizzle |
| 形参顺序 `tensorMapC, A, B` | 不再传 `bf16* C` |

---

## 阅读顺序建议

1. §路径 → §本仓库握手 → §SMEM 代价  
2. 微优化背景回 [kernel9_micro_optimizations.md](kernel9_micro_optimizations.md)  
3. Cluster 回 [kernel8_thread_block_clusters.md](kernel8_thread_block_clusters.md)  
4. 下一步 → [kernel11_hilbert_curves.md](kernel11_hilbert_curves.md)（Hilbert 跨 tile group 调度）
