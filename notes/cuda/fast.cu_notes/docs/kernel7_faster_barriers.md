# Kernel 7：更快的 Barrier（PTX `mbarrier`）

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_7.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_6.cuh`（藏 Store + 16×8 tile group 调度）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_7.cuh`。）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 7: Faster barriers**  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 532–597 行）  
前序：[kernel6_hiding_store_latency.md](kernel6_hiding_store_latency.md)

术语沿用 Kernel 6：**warp-group**、**槽**、`full`/`empty`、`QSIZE`、双 Consumer、tile group、`Schedule`。  
本文**主线是把 `cuda::barrier` 换成 PTX `mbarrier`，并把参与 arrive 的线程从「全体 Consumer」压到「每组 1 线程」**。  
调度 / 藏 Store / 双 Consumer 细节以前序笔记为准；本文只写相对增量。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| Kernel 7 相对 6 改了啥 | §相对 Kernel 6；§一句话 |
| **为何更快 / 257→更少 arrive** | **§主线：PTX barrier；§参与者裁剪** |
| phase 是什么 | §Phase |
| 对着源码握手 | §本仓库握手；§源码要点 |
| 源码里还有哪些旁路改动 | §其它源码差异（非 blog 主线） |

---

## 一句话

Kernel 6 的 `cuda::barrier`（CUDA programming guide 推荐写法）能用，但偏重。  
Kernel 7 改用 **仅出现在 PTX 文档里的 `mbarrier.*`**（源码里薄封装：`init_barrier` / `arrive` / `wait` / `expect_bytes`），并利用「wait 不必人人先 arrive」把同步参与者从 **257**（`2×128+1`）收到 **每组 1 个 arrive**（blog 口径：约 **3** 次 token 级同步）。  

**为何更快：** 主要不是「PTX 指令本身魔法更快」，而是这套 API 让你能 **少做大量 arrive**。Kernel 6 常见写法 `wait(arrive())`，几乎每个 Consumer 线程都参与 → 每槽约 257 次同步；`mbarrier` 不绑 token，可全组 `wait`、仅代表线程 `arrive`（`full` 侧甚至靠 TMA `complete_tx`）→ 更少 barrier 更新/争用。同等参与者数量下两者差距会小很多；blog 强调的是 **less synchronizations**。

Blog：**~704 TFLOPs**（约 +10%），约合 cuBLAS 的 **98%**。  
本仓库在 barrier 之外还换了 TMA 编码路径（5D map + 手写 `cp.async.bulk`），见文末旁路节——**性能叙事仍以 barrier 为主**。

---

## 相对 Kernel 6 改了什么

| 项 | Kernel 6 | Kernel 7 | 意图 |
| --- | --- | --- | --- |
| Barrier 类型 | `cuda::barrier` | **`uint64_t` + PTX `mbarrier`** | 更轻、可裁剪参与者 |
| `init` expected | `2*128+1 = 257` | **`full`: 1（tx）；`empty`: `num_consumers=2`** | 少 arrive |
| Arrive 谁执行 | 几乎每个 Consumer 线程都 `arrive` | **每 Consumer 组仅 `tid==0` `arrive`** | 同步次数下降 |
| Wait 与 token | `wait(arrive())` 带 token | **`wait(bar, phase)`；手动 `phase`** | PTX parity wait |
| Full 侧完成信号 | Producer `arrive_tx(full, …)` | **`expect_bytes` + TMA `complete_tx`** | 交易字节完成即到齐 |
| Tile / 线程 / QSIZE / Schedule | `128×256`，1P+2C，QSIZE=3，`NUM_SM=128`，16×8 | **骨架不变** | Kernel 7 增量在同步 |

---

## Blog 叙事

1. 现有 `cuda::barrier` 是 guide 推荐路径；PTX 里还有一套更快、无 CUDA API 的 barrier。  
2. 对比两套 API：CUDA 用 token；PTX 要自己管 **phase**，且 arrive/wait **不绑 token**。  
3. 因「wait 者不必人人 arrive 过」，可把参与者从 **257** 收到 **2 Consumer + 1 Producer ≈ 3**。  
4. 封装成 CUDA 可调的薄 wrapper（见 github / 本仓库 `matmul_7.cuh`）。  
5. 性能：**~704 TFLOPs**（相对 Kernel 6 ~660 约 +10%），约 cuBLAS 98%。

---

## 主线：CUDA barrier → PTX `mbarrier`

### Blog 对照的两套 API

**CUDA（Kernel 4–6 风格）**

```cpp
__shared__ cuda::barrier bar;
init(&bar, 128*2 + 1);          // 257
auto token = bar.arrive();
bar.wait(token);                // 或 wait(arrive())
```

**PTX 包装（Kernel 7）**

```cpp
__shared__ uint64_t bar;
int phase = 0;
init_barrier(&bar, /*见下*/);
arrive(&bar);                   // 无 token
wait(&bar, phase);
phase ^= 1;
```

Blog 列的两点差异：

| 差异 | 含义 |
| --- | --- |
| **Phase** | 程序员自己记「第几次 wait」的奇偶；传给 `mbarrier.try_wait.parity`。wait 完成后 **不必 re-init**，barrier 可按原 expected 复用数百次（跨 K / 跨 tile）。 |
| **Tokens** | arrive/wait 不再交换 token → 不必「每个 wait 线程都先 arrive」→ 可裁剪参与者。 |

### 参与者裁剪（257 → 很少）

Blog 优化形态：

```cpp
// expected = 2 consumer + 1 producer
init_barrier(&bar, 2 + 1);
if (/* 该组代表线程 */) arrive(&bar);
wait(&bar, phase);
phase ^= 1;
```

本仓库拆成 **`full` / `empty` 两个 barrier**，expected 更贴角色（见下一节），精神与 blog「少 arrive」一致。

---

## Phase

`wait(&bar, p)` 里的 `p` 是 **parity phase bit**（0/1），不是队列下标。

本仓库约定（Producer / Consumer 各自一份 `p`，同规则翻转）：

```text
qidx 在 0 … QSIZE-1 上走环
每当 qidx 从 QSIZE-1 绕回 0：p ^= 1
```

即：**每扫完一整圈槽，phase 翻一次**。同一 `(qidx, p)` 上 Producer 的 `wait(empty)` 与 Consumer 的 `wait(full)` 对齐。  
Barrier 对象本身不 re-init；phase 翻转后复用同一 `full[qidx]` / `empty[qidx]`。

---

## 本仓库握手（对着 `matmul_7.cuh`）

### 初始化

```cpp
init_barrier(&full[i],  /*thread_count=*/0, /*transaction_count=*/1);
// → mbarrier.init 的 count = 0+1 = 1

init_barrier(&empty[i], /*thread_count=*/0, /*transaction_count=*/num_consumers);
// → count = 0+2 = 2   （两个 Consumer 组）
```

`init_barrier` 把 `thread_count + transaction_count` 写成 PTX `mbarrier.init` 的到达配额。

### Producer（仅 `tid==0`）

```text
wait(&empty[qidx], p)                      // 等槽空（expected=2 到齐）
expect_bytes(&full[qidx], A+B 字节)        // arrive.expect_tx
load_async(sA…, &full[qidx], …)           // TMA；完成时 complete_tx → 凑满 full 的 1
load_async(sB…, &full[qidx], …)
```

Producer **线程不再**对 `full` 做普通 `arrive`；满槽信号来自 **TMA 交易字节完成**。

### Consumer（每组；arrive 仅 `tid==0`）

```text
bootstrap:  if (tid==0) arrive(&empty[i], 1)   // 每槽预到齐，共 2 组 → empty 可放行
循环内:
  wait(&full[qidx], p)                       // 全组 wait；不必人人 arrive 过 full
  wgmma …
  if (tid==0) arrive(&empty[qidx], 1)        // 还槽；两组各 +1 → empty expected=2
```

与 Kernel 6 对比：

| | Kernel 6 | Kernel 7 |
| --- | --- | --- |
| empty bootstrap | **256** 个 Consumer 线程各 `arrive` 一次 | **2** 次（每组 `tid==0`） |
| full 等待 | 每线程 `wait(arrive())` | 全组 `wait(full, p)`；完成靠 TMA tx |
| empty 还槽 | 每线程 `arrive` | 每组 `tid==0` `arrive(..., 1)` |

### 封装 ↔ PTX

| 封装 | PTX（要点） |
| --- | --- |
| `init_barrier` | `mbarrier.init.shared::cta.b64` |
| `arrive` | `mbarrier.arrive.release.cta.shared::cta.b64`（可带 count） |
| `wait` | 自旋 `mbarrier.try_wait.parity.shared::cta.b64` |
| `expect_bytes` | `mbarrier.arrive.expect_tx.shared::cta.b64` |
| `load_async` | `cp.async.bulk.tensor.… mbarrier::complete_tx::bytes` |

---

## 本仓库配置（`runKernel7`）

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128 * 3
QSIZE = 3
NUM_SM = 128
Schedule<1, NUM_SM, BM, BN, 16, 8>
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(...);
```

与 Kernel 6 的 launch / tile / 双 Consumer / `setmaxnreg` 24/240 **相同**；变的是 barrier 与 TMA 路径。

---

## 源码要点

### Device

1. `__shared__ uint64_t full[QSIZE], empty[QSIZE]`（不再是 `cuda::barrier`）。  
2. `threadIdx.x==0`：`init_barrier` 后 `__syncthreads`。  
3. Producer：`wait(empty)` → `expect_bytes(full)` → 双 `load_async`。  
4. Consumer：预 `arrive(empty)`（每组代表）→ `wait(full)` → wgmma → `arrive(empty)`。  
5. `qidx` 绕回时 `p ^= 1`（Producer / Consumer 各自维护）。

### 未变（相对 Kernel 6 骨架）

持久化 CTA、`Schedule` 16×8 tile group、跨 tile 复用队列、双 Consumer 切 M、`setmaxnreg`、藏 Store 的时间重叠逻辑。

---

## 其它源码差异（非 blog 主线）

读 `matmul_7.cuh` 时会看到 barrier 以外的改动；**blog Kernel 7 章节未展开**，记一笔以免误当成「只有 barrier」：

| 项 | 说明 |
| --- | --- |
| TMA map | `create_tensor_map` 改为 **5D** 布局；`load_async` 走手写 `cp.async.bulk.tensor.5d` |
| wgmma 寻址 | K 上按 `bk += 64` 推进 `wgmma_sA/B`（配合新 SMEM/TMA 几何） |
| Store | 增加 `M`/`N` 边界判断 |
| `Schedule::next` | 改为 `bool next(block_m, block_n)`，内部用 `CEIL_DIV` |

主线仍是：**同步更轻 → ~704 TFLOPs**。

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| PTX `mbarrier` 替换 `cuda::barrier` | ✅ | ✅ |
| 手动 phase | ✅ | ✅（`p`，随 `qidx` 绕环翻转） |
| 参与者从 257 裁到很少 | 举例单 bar `2+1=3` | **`full` expected=1（tx），`empty` expected=2** |
| 仅代表线程 arrive | ✅ | Consumer：`tid==0`；Producer：线程 arrive 主要在 empty 侧 wait，full 靠 tx |
| ~704 TFLOPs / ~98% cuBLAS | ✅ | 笔记照录 |
| TMA 5D 等 | 未在本章讲 | 源码有，见旁路节 |

---

## 数据量直觉

| | Kernel 6 | Kernel 7 |
| --- | --- | --- |
| 算法 / tile / 调度 | 持久化 + 16×8 | **同左** |
| Barrier | `cuda::barrier`，257 | **`mbarrier`，每槽极少 arrive** |
| Blog TFLOPs | ~660 | **~704**（约 +10%） |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `init_barrier` / `arrive` / `wait` / `expect_bytes` | PTX `mbarrier` 封装 |
| `load_async` | TMA + `complete_tx` 挂到 `full` |
| `init_barrier(&full[i], 0, 1)` | full expected = 1（交易） |
| `init_barrier(&empty[i], 0, num_consumers)` | empty expected = 2 |
| `if (tid==0) arrive(&empty[…])` | 每 Consumer 组只到一次 |
| `p ^= 1`（`qidx` 绕回时） | phase 翻转 |
| 其余同 Kernel 6 骨架 | Schedule / 双 Consumer / setmaxnreg |

---

## 阅读顺序建议

1. §一句话 → §主线 PTX barrier → §参与者裁剪 → §本仓库握手  
2. 调度 / 藏 Store 回 [kernel6_hiding_store_latency.md](kernel6_hiding_store_latency.md)  
3. 对着 `matmul_7.cuh` 看 `full`/`empty` 与 `p`  
4. 下一步 → [kernel8_thread_block_clusters.md](kernel8_thread_block_clusters.md)（cluster + TMA multicast）
