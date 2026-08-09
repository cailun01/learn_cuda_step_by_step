# Kernel 4：藏 Load 延迟（Producer / Consumer）

对应源码：[`examples/matmul/matmul_4.cuh`](../examples/matmul/matmul_4.cuh)  
对照基线：[`examples/matmul/matmul_3.cuh`](../examples/matmul/matmul_3.cuh)（串行 Load→Compute）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → 正文章节 **「Kernel 4: Hiding load latencies」**  
（注意：blog **文首性能表**里同行有时标成 Kernel 5；本仓库 `matmul_4.cuh` 跟的是**章节标题编号**，不是表格行号。）  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 344–425 行）  
前序：[kernel3_larger_tiles.md](kernel3_larger_tiles.md)、[kernel2_README.md](kernel2_README.md)

术语：

- **warp-group** = 协作发起 `wgmma` 的 **128 线程**（4 warp）
- **Producer** = 负责 TMA 搬 A/B 进 SMEM 的那一组线程（本仓库：`wg_idx == 0`，且只有 `tid == 0` 发 TMA）
- **Consumer** = 负责 wgmma + store 的 warp-group（本仓库：`wg_idx >= 1`）
- **`QSIZE`** = 环形队列里有多少个**槽**（本仓库 = 5）
- **槽（slot）** = 队列里的**一个缓冲位**，下标 `qidx = 0 … QSIZE-1`。每个槽装 **一整轮 K 的 A tile + B tile**（`BM×BK` 与 `BK×BN`），并配一对 barrier：`full[qidx]` / `empty[qidx]`。Producer 往空槽填，Consumer 从满槽取；填满绕回 0，故称环形。文中「等槽空 / 等槽满 / 还槽」都指对某个 `qidx` 的握手，不是硬件专用名词。
- 源码标识符 `wg_idx` / `full[]` / `empty[]` 保留原名

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| Kernel 3 → 4 差在哪 | §一句话 → §相对 Kernel 3 |
| 队列 / barrier 怎么转 | §Blog 在讲什么 → §本仓库流水线 |
| **对着源码抠细节** | **§逐段讲解源码**（推荐跟读） |
| 和 blog 伪代码哪里不一样 | §与 Blog 的差异 |
| 配置与性能数字 | §Host 配置；逐段讲解 §8 |
| SMEM / 空转 / QSIZE 代价 | §本仓库流水线「资源代价」 |

---

## 一句话

Kernel 3 在每个 K 轮里 **先等 TMA 搬完，再 wgmma**——Load 和 Tensor Core **串行**，Profiling 已显示 Load 比 TC 慢。  
Kernel 4 用 **warp specialization**：一个 warp-group 当 **Producer（只搬）**，另一个当 **Consumer（只算）**，中间用 **`full[]` / `empty[]` + 深度为 `QSIZE` 的环形 SMEM 缓冲** 解耦，让搬与算重叠，从而 **藏 Load 延迟**。  
重叠要靠 **`QSIZE > 1`**：Producer 能超前填后续槽时，Load 才可能被 Compute 盖住；`QSIZE=1` 逻辑上退化成单缓冲握手，重叠空间很小。

Blog 数字：约 **498 / 498.2 TFLOPs**（正文写 498，文首表常写 498.2；`BM=BN=128`，`QSIZE=5`；Kernel 3 约 423）。

---

## 相对 Kernel 3 改了什么

| 项 | Kernel 3 | Kernel 4 | 意图 |
| --- | --- | --- | --- |
| 线程数 | 128（1 个 warp-group） | **256**（`128*2`：1 Producer + 1 Consumer） | 空间上拆角色 |
| K 轮内顺序 | Load → wait → Compute → wait | **Producer 与 Consumer 并行** | 重叠延迟 |
| SMEM 容量 | 单槽 `A[BM*BK]` / `B[BK*BN]` | **`QSIZE` 倍**：`A[BM*BK*QSIZE]` 等 | 环形队列 |
| SMEM 声明 | `extern __shared__ SMem<…> s` | **`uint8_t smem[]` + `reinterpret_cast`** | 仍是动态 SMEM，写法见下节 |
| Barrier | `barA` / `barB`（按矩阵） | **`full[QSIZE]` / `empty[QSIZE]`**（按槽位） | 槽满 / 槽空握手 |
| 谁发 TMA | 任意轮的 `threadIdx.x==0`（全 block 一起等） | **仅 Producer 的 `tid==0`** | 专职搬运 |
| 谁做 wgmma | 全 block | **仅 Consumer warp-group** | 专职计算 |
| TMA 目标 | `&sA[0]` / `&sB[0]` | **`&sA[qidx*BK*BM]` 等**（按槽）；GMEM 坐标仍按 `block_k_iter` | 环形缓冲 |
| Tile / wgmma | `128×128`，`m64n128k16` | **不变** | 优化点在调度，不在 shape |
| K 循环内 `__syncthreads` | Load 后有 | **无**（角色靠 `full`/`empty` 握手） | 并行前提 |
| `BK` | 64 | 64 | 不变 |

**没变：** tensor map 创建、`make_smem_desc`、wgmma 分发（多 N，含源码里的 208 等）、`BN=WGMMA_N`、手写 fragment store、动态 SMEM + `cudaFuncSetAttribute`。

---

## Blog 在讲什么

### 动机

Load 与 TC 可以并行。把原来的

```text
for k:
  Producer(load) ; Consumer(tc)   // 串行
```

拆成两条并行流水线，中间用 **队列** 缓冲多块 tile：Producer 往队列塞，Consumer 从队列取。一方偶发卡顿时，另一方仍可能吃缓冲里的数据。

### Warp specialization

引用 CUDA 指南的 *spatial partitioning / warp specialization*：同一 thread block 里 **不同 warp（组）干不同的活**。  
Blog：起 **2 个 warp-group**——一个 Producer、一个 Consumer；用 barrier + 环形缓冲实现共享队列。

### 数据结构

```cpp
__shared__ barrier full[QSIZE], empty[QSIZE];
__shared__ bf16 sA[QSIZE * BM*BK], sB[QSIZE * BN*BK];

// init：每个槽 expected = 128 + 1
//   1 个 producer 线程 + 128 个 consumer 线程
init(&full[i], 128 + 1);
init(&empty[i], 128 + 1);
```

| Barrier | 语义 |
| --- | --- |
| `empty[i]` | 槽 `i` **可写**（Consumer 已用完，或初始为空） |
| `full[i]` | 槽 `i` **可读**（TMA 已搬完，含 `arrive_tx` 字节） |

### barrier 的 `arrive` / `wait` API

`cuda::barrier` 按 **phase（轮次）** 工作。`init(&bar, N)` 规定：当前 phase 要凑齐 **N 次** `arrive`（或等价的 `arrive_tx`）才算完成，然后自动进入下一 phase。本仓库每个槽 `N = 129`（1 个发 TMA 的线程 + 128 个 Consumer）。

| API | 作用 |
| --- | --- |
| `token = bar.arrive()` | **报到一次**：当前 phase 的到达计数 −1，返回 `arrival_token`。调用本身**不阻塞**。 |
| `bar.wait(std::move(token))` | **等到该 token 对应的 phase 完成**才返回。完成条件：到达次数凑齐 N；若用了 `arrive_tx`，还要等登记的异步传输字节到齐。 |
| `barrier_arrive_tx(bar, 1, nbytes)` | 在 `arrive` 之上多登记「本 phase 还要等 `nbytes` 字节的 TMA」。就到达计数而言仍只算 **1 次**。 |

**`token` 描述什么：**  
它不是数据指针，也不是「槽空/满」标志，而是一张 **phase 回执**：记录「这次 `arrive` 计入的是 barrier 的**哪一轮**」。`wait(token)` 只等**这一轮**凑齐并结束；barrier 翻到下一 phase 后，旧 token 对应的那轮若已完成，`wait` 才会返回。没有 token、只说「wait barrier」会分不清要等的是刚参加的那轮还是之后的轮次——所以 API 设计成 `arrive` 发回执、`wait` 凭回执等。

常见两种用法：

```text
① 先报到再等待（参与者自己也要卡住，直到 phase 结束）
   bar.wait(bar.arrive());          // 等价于 token=arrive(); wait(token);

② 只报到、不等待（发出信号就离开，让别人 wait）
   bar.arrive();
```

**源码里的 `bar.wait(bar.arrive())` 是什么意思：**  
不是另一个 API，只是把用法①写成一行。拆开即：

```cpp
auto token = bar.arrive();   // 先报到（投 1 票），拿到本轮 phase 回执
bar.wait(std::move(token));  // 再阻塞，直到这一轮 phase 完成才继续
```

作用：**自己也算进这一轮计数，并且等到这一轮真正结束。**  
只有 `arrive()` 是投完票就往下跑；`wait(arrive())` 是投完票还要等到「票齐（若有 `arrive_tx` 还要字节齐）」——门开了再走。

本仓库 `matmul_4.cuh` 两处：

| 代码 | 谁 | 在等什么 |
| --- | --- | --- |
| `empty[qidx].wait(empty[qidx].arrive())` | Producer（`tid==0`） | 等待槽可写（预标空 / 还槽的票 + 自己这一票凑齐） |
| `full[qidx].wait(full[qidx].arrive())` | 每个 Consumer | 等待槽可读（Producer 的 `arrive_tx` + 全体 Consumer 的票 + TMA 字节） |

读成一句：**「我参加本轮握手，并在这里等到握手成功。」**

直觉：把 barrier 当成一扇门——`init` 写明「要听满 N 声」；每次 `arrive` 是一声「我到了」；`wait(token)` 是「等到**我报到的那一轮**门开了再走」。下一轮握手会进入新的 phase，再凑满 N 次。

#### 若 API 表仍「似懂非懂」：先认这三条

1. **`full` / `empty` 只是我们起的名字。** 硬件眼里两个都是普通 `cuda::barrier`：只会计数「到了几次」和（可选）「异步字节到了没有」，**并不知道**「空」或「满」。
2. **「槽空 / 槽满」= 某一次 phase 凑齐了。** 我们约定：谁在什么时候对哪个 barrier `arrive`，凑齐就表示那件事发生了。换一批线程、换一个名字，协议就变了。
3. **想 `wait`，通常得先 `arrive`。** `wait` 吃的是 `arrive` 返回的 token（「我等的是我参加的那一轮」）。所以 Producer「等待槽可写」也要先对 `empty` 报到——不是它在声明「我把槽写空了」，而是 **它也要在这一轮计数里占 1 票，然后卡住直到票数够**。

#### 用数字走完「第一个槽、第一轮 K」（建议对着数）

配置：`empty[0]` / `full[0]` 都是 `init(..., 129)`。只看槽 0。

**步骤 A — Consumer 预标空（启动时，每个 Consumer 线程一次）**

```text
128 个 Consumer 各执行：empty[0].arrive();   // 用法②，不等待
```

此时 `empty[0]` 到了 **128** 票，还差 **1** 票。Producer 还没动。  
（含义约定：这些票表示「我同意槽 0 一开始可写」。）

**步骤 B — Producer 等待可写**

```text
Producer tid==0：empty[0].wait(empty[0].arrive());
```

它的 `arrive` 投出第 **129** 票 → phase 完成 → 它的 `wait` **立刻通过**（若 Consumer 预 arrive 已做完）。  
若 Consumer 还没预 arrive，Producer 会堵在 `wait`，直到 128 票到齐。

通过之后 Producer 才去发 TMA——约定上这表示「确认可以往槽 0 写」。

**步骤 C — Producer 宣告可读（自己不等）**

```text
TMA → sA[0], sB[0]（完成通知挂在 full[0]）
barrier_arrive_tx(full[0], 1, A+B字节);   // 对 full 只投 1 票 + 挂字节
```

`full[0]` 现在有 **1** 票 + 一笔未完成的字节账；还差 **128** 票。Producer **不对** `full` 做 `wait`，去准备下一槽。

**步骤 D — Consumer 等待可读**

```text
128 个 Consumer 各：full[0].wait(full[0].arrive());
```

每人投 1 票 → 票数 1+128=129；再等 TMA 字节到齐 → `wait` 返回 → 开始 wgmma。  
（Producer 那 1 票来自 C；没有 C，Consumer 会永远等「满」。）

**步骤 E — Consumer 还槽（只投票）**

```text
算完后，128 个 Consumer 各：empty[0].arrive();   // 进入 empty 的下一 phase
```

这是 **新一轮** `empty` 的 128 票。Producer 下一轮再对 `empty[0]` 做 `wait(arrive())` 投出第 129 票，才能再次写入槽 0。

```text
时间线（槽 0，第一轮）:

  Consumer:  empty.arrive ×128     ──────────────────────────► full.wait(arrive)×128 ► wgmma ► empty.arrive×128
  Producer:           empty.wait(arrive) ► TMA ► arrive_tx(full) ►（去忙别的槽）
                      ▲                      │
                      └─ 凑齐 129 才放行      └─ Consumer 侧凑齐 129 + 字节才放行
```

#### 对照表（有了上面数字再看）

| 谁 | 典型写法 | 在协议里扮演什么 |
| --- | --- | --- |
| Producer **等待**槽可写 | `empty[i].wait(empty[i].arrive())` | 投 empty 的第 129 票，并阻塞到 129 齐（预标空或还槽） |
| Producer 宣告槽可读 | `barrier_arrive_tx(full[i], …)` | 投 full 的 1 票并挂 TMA；**自己不**在 full 上等待 |
| Consumer **等待**槽可读 | `full[i].wait(full[i].arrive())` | 投满 128 票并阻塞到「票齐 + 字节齐」 |
| Consumer 还槽 / 预标空 | `empty[i].arrive()` | 只投 empty 的票，让 Producer 去 `wait` |

#### 似懂非懂时常见的暗坑（可对号入座）

| 心里的疑问 | 澄清 |
| --- | --- |
| Producer 又没「弄空」槽，为什么要对 `empty` `arrive`？ | `arrive` ≠「我弄空了」。它只是「我参加这一轮计数」。弄空/可写是 **整轮 129 票凑齐** 这件事。 |
| Consumer 也没搬数据，为什么要对 `full` `arrive`？ | 同理：Consumer 的 128 票是「我们都到齐、可以一起读」；真正的数据就绪靠 Producer 的 `arrive_tx` 字节。两边票加在一起才开门。 |
| 为什么不是「Producer 等 Consumer 的信号」这种单向锁？ | `cuda::barrier` 的模型是 **多方报到齐**，不是 mutex。角色不对称靠「谁 wait、谁只 arrive、谁 arrive_tx」编码进协议。 |
| `full` 和 `empty` 会不会搞混？ | 记住口诀：**写之前等 `empty`，读之前等 `full`；写完 `arrive_tx(full)`，读完 `arrive(empty)`。** |
| 第一轮没有「还槽」，Producer 怎么等空？ | 靠启动时 Consumer 对所有 `empty[i]` 的预 `arrive`（步骤 A）。没有这一步，Producer 卡在第一个 `empty.wait`。 |

### Producer（Blog）

```text
for 每个 K tile，环形下标 idx:
  empty[idx].arrive(); empty[idx].wait();   // 用法①：参与 empty 计数并等到「槽空」
  TMA → sA[idx]、sB[idx]（挂到 full[idx]）
  barrier_arrive_tx(full[idx], 1, 字节数)  // 对 full：arrive + 登记字节（自己不等 full）
```

### Consumer（Blog）

```text
一开始对所有 empty[i].arrive();   // 用法②：预报到，凑齐后 Producer 才能第一次等空成功

for 每个 K tile，环形 idx:
  full[idx].arrive(); full[idx].wait();   // 用法①：等到「槽满」（含 TMA 字节）
  wgmma 吃 sA[idx] / sB[idx]
  empty[idx].arrive();                   // 用法②：还槽，只报到，让 Producer 侧 wait 放行
```

Blog 还用 `QSIZE=2` 的状态图说明：双方速度可以不同，队列吸收抖动。  
（本仓库 `expected = num_consumers*128+1` 时谁必须 `arrive`、为何不是 256 → 见后文「逐段讲解」/ Host 配置旁注。）

### 性能（Blog）

约 **498 / 498.2 TFLOPs**，`128×128` tile，`QSIZE=5`。

---

## 本仓库流水线怎么落地

### Host 配置（`runKernel4`）

```cpp
BM = BN = 128, BK = 64
NUM_THREADS = 128 * 2   // 256
QSIZE = 5
```

动态 SMEM：`sizeof(SMem<BM,BN,BK,QSIZE>)`  
≈ `5 × (128×64 + 64×128) × 2` = **160 KB**（已远超 48 KB，必须动态 + `MaxDynamicSharedMemorySize`）。

**`QSIZE=5` 为何是 5：** 在「Producer 超前深度」（更深才好藏 Load）与「SMEM 预算」（每加一槽约 +32 KB）之间折中；过小（如 1）填不满 pipeline，过大则 SMEM / 握手开销上升。blog 状态图用 `QSIZE=2` 讲逻辑，选型用 `QSIZE=5`——**握手规则相同，只是槽数不同**。

**资源代价（423→498 换来的）：**

| 代价 | 说明 |
| --- | --- |
| SMEM **~160 KB** | 每 SM 可驻留 block 数通常很少（常 1～2），occupancy 受 SMEM 限制 |
| **256 线程**里仅 **128 线程**做 wgmma | Producer 组 127 线程全程空转 |
| **5 槽** | 更深流水线，进一步吃 SMEM |

### 角色划分

```cpp
constexpr int num_consumers = (NUM_THREADS / 128) - 1;  // = 1
int wg_idx = threadIdx.x / 128;  // 0 = Producer；1 = Consumer
int tid    = threadIdx.x % 128;
```

Barrier 初始化（泛化 blog 的 `128+1`）：

```cpp
init(&full[i],  num_consumers * 128 + 1);  // 1*128 + 1 = 129
init(&empty[i], num_consumers * 128 + 1);
```

即：**1 个发 TMA 的线程 + 全部 Consumer 线程** 参与每个槽的计数。  
Producer warp-group 里 `tid != 0` 的 127 个线程 **空转**（不参与 barrier、不做 wgmma）——这是专职分工的代价。

### Producer 路径（`wg_idx == 0`，仅 `tid == 0`）

```cpp
int qidx = 0;
for (block_k_iter = 0 .. num_blocks_k-1; ++qidx) {
    if (qidx == QSIZE) qidx = 0;
    empty[qidx].wait(empty[qidx].arrive());           // 等槽空
    TMA → &sA[qidx*BK*BM], &sB[qidx*BK*BN]，barrier = full[qidx]
    barrier_arrive_tx(full[qidx], 1, (BK*BN+BK*BM)*sizeof(bf16));
}
```

要点：

- A、B **共用同一个** `full[qidx]`；`arrive_tx` 字节 = **两块 tile 之和**（两次 TMA 的完成字节累加到同一 transaction；只应 **`arrive_tx` 一次**）。
- **GMEM 坐标**仍是 `block_k_iter*BK`、`num_block_m*BM` / `num_block_n*BN`；变的是 SMEM 基址带 `qidx*`。
- Producer **只** `arrive_tx(full)`，**从不** `wait(full)`；等待「槽满」只在 Consumer。
- 环形：`qidx` 走到 `QSIZE` 归零（与 blog `(idx+1)%QSIZE` 等价）。

### Consumer 路径（`wg_idx >= 1`）

```cpp
// 启动：声明所有槽为空，Producer 才能开始填
for (i = 0..QSIZE-1) empty[i].arrive();

float d[BM/WGMMA_M][WGMMA_N/16][8];  // 盖住 128×128
memset(d, 0, ...);

for (block_k_iter ...; ++qidx) {
    full[qidx].wait(full[qidx].arrive());             // 等槽满
    warpgroup_arrive();
    // m_it × k_it：从 sA[qidx*...] / sB[qidx*...] 做 wgmma
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    empty[qidx].arrive();                              // 还槽
}
// 然后 fragment store → C（与 Kernel 3 同类）
```

### 一圈握手（单槽视角）

```text
初始：Consumer 对 empty[i] 预 arrive → 槽「可写」

Producer: wait empty → TMA+arrive_tx full → …
Consumer: wait full  → wgmma           → arrive empty → …
         （可与下一槽的 Producer 重叠）
```

有 `QSIZE` 个槽且 **`QSIZE>1`** 时，Producer 可超前填多个 tile，Consumer 追赶计算——这才是「藏 Load」。blog 用 `QSIZE=2` 状态图讲握手；本仓库 `QSIZE=5` 规则相同。

---

## 与 Blog 的差异

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| 章节编号 | 正文 Kernel 4；文首表有时标 Kernel 5 | 跟**正文章节** → `matmul_4` |
| 线程 / 角色 | 2 warp-group；init `128+1` | 同结构；`num_consumers*128+1` |
| SMEM 声明 | 示意静态 `__shared__` 数组 | `uint8_t smem[]` + cast + SetAttribute（160 KB） |
| Producer 空闲线程 | 隐含 | 组内仅 `tid==0` 干活，其余空转 |
| Consumer 累加器 | 未细写 | `d[BM/WGMMA_M][BN/16][8]`；**未按 `B_WG_M` 切开** |
| `B_WG_M` | — | 算了但 **Consumer 循环未用** |
| `num_regs` | — | 写了**未使用**（`setmaxnreg` 预留） |
| `runKernel4(..., DB)` | — | **Host API 残留**：`DB` **未传入** kernel（签名无此参） |
| 性能数字 | 正文 498 / 表 498.2 | 以本机实测为准 |
| Producer 文案笔误 | 约 375 行写 signal **the producer** that … ready to be consumed | 应为 signal **the consumer**；本笔记 `full`/`empty` 语义以源码为准 |

**多 Consumer 尚未闭环：**  
`num_consumers = (NUM_THREADS/128)-1` 允许以后加 Consumer，但当前 wgmma / store 仍按 **整块 `BM`** 写，且没有按 `wg_idx` 分 M 条带。`NUM_THREADS=256`、1 个 Consumer 时正确；勿只加线程数就当多 Consumer 可用。

---

## 和 Kernel 3 控制流对照

```text
Kernel 3（串行，128 线程）:
  for k:
    全员 barrier 等 TMA(A)+TMA(B)
    __syncthreads（Load 末）
    全员 wgmma ×8
    wait_group
  全员 store

Kernel 4（重叠，256 线程）:
  bootstrap: init + __syncthreads   ← 之后 K 循环内**再无** block sync
  Producer:  for k:  wait empty → TMA(A|B)→arrive_tx(full)  → … 然后结束
  Consumer:  预 arrive empty[]
             for k:  wait full  → wgmma×8 → empty → …
             仅 Consumer store   ← 此时 Producer 整组已 idle
```

同一时刻 Producer 可能在填 `qidx+1`，Consumer 仍在算 `qidx`——只要队列未满/未空。  
**重叠前提：** bootstrap 之后走 `if (wg_idx==0) / else` 分叉，K 循环内**没有** `__syncthreads`；同步只靠每槽的 `full`/`empty`。
---

## 动态 SMEM 声明写法（相对 Kernel 3）

Host 侧没变：仍是 `sMemSize = sizeof(SMem<…>)` → `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` → `<<<…, sMemSize>>>`。  
变的是 **设备端怎么声明这块动态区**：

```cpp
// Kernel 3：直接把类型化结构体当作 extern __shared__
extern __shared__ SMem<BM, BN, BK> s;
// 用 s.A / s.B

// Kernel 4：先拿对齐的字节缓冲，再解释成 SMem
extern __shared__ __align__(128) uint8_t smem[];
SMem<BM, BN, BK, QSIZE> &s = *reinterpret_cast<SMem<BM, BN, BK, QSIZE>*>(smem);
// 仍用 s.A / s.B
```

| | Kernel 3 | Kernel 4 |
| --- | --- | --- |
| 声明 | `extern __shared__ SMem<…> s` | `extern __shared__ __align__(128) uint8_t smem[]` |
| 使用 | 直接 `s.A` / `s.B` | cast 成 `SMem&` 后再 `s.A` / `s.B` |
| Host | `sizeof(SMem<…>)` | 同样（多了 `QSIZE`） |

Kernel 4 =「一块 **128 字节对齐** 的 blob + 自己解释布局」。这是 CUDA 更常见的动态 SMEM 姿势（指南里也多是 `extern __shared__ T arr[]`，再用指针切开）。

相对 Kernel 3 直接写 `extern __shared__ SMem<…>` 的常见理由：

1. **`__align__(128)`** 保证动态块**基址** 128B 对齐（TMA / swizzle 友好）；Kernel 3 主要靠成员上的 `alignas(128)`。  
2. **`uint8_t[]` 更稳妥**：同一翻译单元里多个模板实例的 `extern __shared__ Struct<…>` 有时别扭；字节数组是「一块 blob」的标准写法。  
3. **语义没变**：仍是动态 SMEM + `SMem` 布局；只是入口从「类型化对象」换成「字节数组再 cast」。

更完整的动态 SMEM / 48 KB opt-in 背景见 [kernel3_larger_tiles.md 附录 A](kernel3_larger_tiles.md#附录-a动态-smem详解)。

---

## `#pragma nv_diag_suppress static_var_with_dynamic_init`

源码（声明 `full` / `empty` 之前）：

```cpp
#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ barrier full[QSIZE], empty[QSIZE];
```

这是 **NVCC 诊断抑制**，关掉警告名 `static_var_with_dynamic_init`。

`cuda::barrier` 不是平凡 POD，带构造 / 需要运行时 `init(...)`。编译器看到「`__shared__` 里放了要动态初始化的对象」会报警。官方异步 barrier 示例同样先写该 pragma，再声明 `__shared__ barrier`，然后在 `threadIdx.x == 0` 里显式 `init`（本地：`cuda-guide/04-special-topics/async-barriers.md`）。

| 点 | 说明 |
| --- | --- |
| 作用 | 抑制警告，不是功能开关 |
| 正确性靠谁 | 后面的 `init(...)` + `__syncthreads()`，不靠 pragma |
| 去掉会怎样 | 一般仍能编过，多一条诊断 |

Kernel 2 / 3 在 `__shared__ barrier barA, barB` 前也有同一 pragma，含义相同。

---

## 逐段讲解源码

对应 `matmul_4.cuh` 里 `SMem` → `matmulKernel4` → `runKernel4`。  
当前配置心里要有数：`BM=BN=128, BK=64, NUM_THREADS=256, QSIZE=5` → **1 个 Producer warp-group + 1 个 Consumer warp-group**，环形 **5 槽**。

### 1. 模板常量与角色个数

```cpp
constexpr int WGMMA_M = 64, WGMMA_K = 16, WGMMA_N = BN;       // BN=128 → m64n128k16
constexpr int num_consumers = (NUM_THREADS / 128) - 1;       // (256/128)-1 = 1
constexpr int B_WG_M = BM / num_consumers;                   // 128/1 = 128
```

| 符号 | 含义 |
| --- | --- |
| `NUM_THREADS / 128` | block 里一共几个 warp-group |
| `- 1` | 扣掉 1 个 Producer，剩下都是 Consumer |
| `B_WG_M` | 设计上「每个 Consumer 负责的 M 高度」 |

**细节：** `B_WG_M` 算出来了，但后面 Consumer 的 wgmma / store 循环用的是 **`BM/WGMMA_M`**，没有按 `wg_idx` 切条带。单 Consumer 时 `B_WG_M==BM`，结果正确；多 Consumer 时这里**还没接上**。

### 2. 动态 SMEM：`uint8_t` blob → `SMem`

```cpp
extern __shared__ __align__(128) uint8_t smem[];
SMem<BM, BN, BK, QSIZE> &s = *reinterpret_cast<SMem<…>*>(smem);
bf16 *sA = s.A;
bf16 *sB = s.B;
```

- Host 按 `sizeof(SMem<…,QSIZE>)` 分配（约 160 KB）。
- `A[BM*BK*QSIZE]`、`B[BK*BN*QSIZE]`：第 `q` 槽的 A 起点是 `&sA[q*BK*BM]`（同理 B）。
- 相对 Kernel 3 的 `extern __shared__ SMem<…> s`：见上文「动态 SMEM 声明写法」。

**为什么要 `reinterpret_cast`？**  
两边类型不同，不能直接当 `SMem` 用：

| | `smem` | `SMem` |
| --- | --- | --- |
| 编译器眼里 | `uint8_t[]`（一串字节） | 带 `A[]`、`B[]` 的结构体 |
| 你想怎么用 | — | `s.A`、`s.B`、按成员偏移 |

`extern __shared__ uint8_t smem[]` 只表示「这儿有一块对齐好的原始内存」，**没有** `A`/`B` 成员。  
`reinterpret_cast`：把这块内存的起始地址 **重新解释** 成 `SMem*`，再解引用成引用 `s`，之后才能写 `s.A`、`s.B`。不拷贝数据；要求 `sizeof(SMem)` 与 Host 分配字节数一致。

Kernel 3 不需要 cast，是因为入口类型已经是 `SMem`：`extern __shared__ SMem<…> s`。

### 3. Barrier 数组与 pragma

```cpp
#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ barrier full[QSIZE], empty[QSIZE];
```

- **每个槽一对** `full` / `empty`，不是 Kernel 3 那种按 A/B 矩阵分的 `barA`/`barB`。
- Barrier **不能**放进 `SMem` 结构体（源码注释），故单独静态 `__shared__`。
- pragma：抑制「`__shared__` 非平凡类型动态初始化」警告；真正初始化靠下一节的 `init`。

### 4. Tile 坐标与 `wg_idx` / `tid`

```cpp
const int num_blocks_k = K / BK;
int num_block_n = blockIdx.x % (N / BN);
int num_block_m = blockIdx.x / (N / BN);
int wg_idx = threadIdx.x / 128;
int tid    = threadIdx.x % 128;
```

| 量 | 作用 |
| --- | --- |
| `num_block_m/n` | 本 block 负责的输出 tile（与 Kernel 2/3 相同） |
| `wg_idx` | **哪个 warp-group**：0=Producer，≥1=Consumer |
| `tid` | **组内** 0…127（不是全局 thread id） |

`% 128` 的道理：block 有多个 warp-group 时，组内仍要复用「0–127」约定——Producer 用 `tid==0` 发 TMA；Consumer store 用组内 `lane`/`warp` 公式。

```text
threadIdx.x | wg_idx | tid
0 … 127     | 0      | 0 … 127   ← Producer
128 … 255   | 1      | 0 … 127   ← Consumer
```

### 5. Bootstrap：`init` + fence + `__syncthreads`

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init(&full[i],  num_consumers * 128 + 1);
        init(&empty[i], num_consumers * 128 + 1);
    }
    cde::fence_proxy_async_shared_cta();
}
__syncthreads();
```

**为什么 expected = `num_consumers * 128 + 1`？（用当前配置数一遍）**

先记住两件事：

1. `init(bar, N)` 里的 **N = 这一轮要收到几次 `arrive`（或 `arrive_tx`）**，到齐了 barrier 才往下走。  
2. **只有真正调用了 `arrive` / `arrive_tx` 的线程才算数**；空转的线程不算。

当前：`NUM_THREADS=256`，`num_consumers=1` → 线程分成：

```text
Producer warp-group（128 线程）：只有 tid==0 会 arrive / 发 TMA；另外 127 线程**空转**（见 §6）
Consumer warp-group（128 线程）：每个线程都会 arrive
```

看 **某一个槽** 上，稳态时谁会报到（以 `full[qidx]` 为例，`empty` 同理）：

| 代码位置 | 谁调用 | 算几次 |
| --- | --- | --- |
| Producer：`barrier_arrive_tx(full[qidx], …)` | **1** 个线程（`wg_idx==0 && tid==0`） | **+1** |
| Consumer：`full[qidx].arrive()`（在 `wait` 前） | **128** 个 Consumer 线程各一次 | **+128** |
| 合计 | | **129** |

所以：

```text
expected = 1（producer） + num_consumers × 128（每个 consumer warp-group 128 线程）
         = num_consumers * 128 + 1
```

当前 `num_consumers=1` → **129**，与 blog 写的 `128 + 1` 是同一回事。  
若以后有 2 个 Consumer warp-group，就是 `2*128 + 1 = 257`。

**为什么不是 256？**  
block 虽有 256 线程，但 Producer 里有 **127 个线程从不 `arrive`**。若 `init(..., 256)`，永远少 127 次，全部线程卡死。

**和「空转」的关系（一句话）：**  
expected 按「**会握手的线程数**」设，不是按「block 总线程数」设；公式里的 `+1` 就是那个唯一发 TMA 的线程，`×128` 是每个 Consumer warp-group 里参与的全部线程。

`fence_proxy_async_shared_cta` + `__syncthreads`：与 Kernel 2/3 一样，保证 barrier 初始化对全 block 可见后再分叉 Producer/Consumer。

### 6. Producer 分支（`wg_idx == 0`）

```cpp
constexpr int num_regs = (num_consumers <= 2 ? 24 : 32);  // 未使用
if (tid == 0) {
    int qidx = 0;
    for (block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter, ++qidx) {
        if (qidx == QSIZE) qidx = 0;                      // 环形
        empty[qidx].wait(empty[qidx].arrive());           // 等槽空
        TMA → sA[qidx*…], sB[qidx*…]，挂到 full[qidx]
        barrier_arrive_tx(full[qidx], 1, (BK*BN+BK*BM)*sizeof(bf16));
    }
}
```

逐步：

1. **`num_regs`：** 写了没用（常见于后续 `setmaxnreg` / 寄存器特化预留）。可忽略。  
2. **只有 `tid==0` 干活；另外 127 个线程做什么？**  
   源码里 `if (tid == 0) { … }` 包住了整个 Producer 循环，**组内 tid=1…127 没有 else 分支**——不 `arrive`、不发 TMA、不做 wgmma、不 store，等于 **整段 kernel 空转到结束**。  
   为何还要占满 128 线程：角色按 **warp-group（128）** 划分（`wg_idx = threadIdx.x / 128`），TMA 又只需单线程发起，于是出现「一组里只用 1 个线程」的浪费。这是本 kernel 的设计取舍；更成熟的实现常配合 `setmaxnreg` 等，把寄存器预算偏向 Consumer（此处 `num_regs` 像是预留，但未接上）。  
3. **`qidx` 环形：** 与 blog `(idx+1)%QSIZE` 等价；槽用完绕回 0。  
4. **`empty.wait(empty.arrive())`：** 本线程先报到再等——等 Consumer 声明「槽可写」（含启动时的预 `arrive`）。  
5. **两次 TMA 共用 `full[qidx]`：** A、B 搬进同一逻辑槽；两次 bulk 的完成字节累加到同一 transaction count，因此只 **`arrive_tx` 一次**（不要对 A/B 各 arrive_tx 一次）。  
6. **`arrive_tx` 字节 = A+B 之和：** `(BK*BN + BK*BM)*sizeof(bf16)`。TMA 完成这些字节后，`full` 才真正满足「满」。  
7. **SMEM 按槽、GMEM 坐标不变：** 目标 `&sA[qidx*BK*BM]` / `&sB[qidx*BK*BN]`；坐标仍是 `block_k_iter*BK`、`num_block_m/n*…`。  
8. Producer **只** `arrive_tx(full)`，**从不** `wait(full)`；也不做 wgmma / store。K 循环结束后 Producer **整组直接退出**（含 127 空转线程）。

### 7. Consumer 分支（`wg_idx >= 1`）

#### 7.1 启动：所有槽标成「空」

```cpp
for (int i = 0; i < QSIZE; ++i)
    empty[i].arrive();
```

每个 Consumer 线程对每个槽都 `arrive` 一次。  
线程数：`num_consumers*128`；再加上之后 Producer 对 `empty` 的那 1 次，正好凑齐 expected，Producer 才能第一次 `wait` 成功。  

**没有这一步，Producer 会卡在第一个 `empty.wait`。**

与 Producer 第一次 `empty.wait(arrive)` **可以并行**：不需要在 Producer 之前再插一次 `__syncthreads`。barrier 计数保证「槽未标空」时 Producer 等着，不会覆盖未声明为空的槽。

#### 7.2 累加器

```cpp
float d[BM/WGMMA_M][WGMMA_N/16][8];  // [2][8][8] = 128 float/线程
memset(d, 0, sizeof(d));
```

盖住整块 `128×128`（单 Consumer）。**只有 Consumer 128 线程持有这份 `d`**（在 `else` 里）；Producer 组不占这份寄存器——**寄存器压力集中在 Consumer warp-group**，与未接上的 `num_regs` / `setmaxnreg` 叙事一致。

#### 7.3 K 循环：等满 → 算 → 还空

```cpp
full[qidx].wait(full[qidx].arrive());   // 等 TMA 完成（含 arrive_tx 字节）
warpgroup_arrive();
#pragma unroll
for m_it in 0 .. BM/WGMMA_M:            // 2
  wgmma_sA = sA + qidx*BK*BM + BK*m_it*WGMMA_M;
  #pragma unroll
  for k_it in 0 .. BK/WGMMA_K:          // 4
    wgmma<WGMMA_N,…>(d[m_it], &wgmma_sA[k_it*16], &sB[qidx*BK*BN + k_it*16]);
warpgroup_commit_batch();
warpgroup_wait<0>();
empty[qidx].arrive();                    // 还槽：每个 Consumer 线程各一次
```

本段 **没有** `__syncthreads`；与 Producer 的同步只靠 `full`/`empty`。

| 细节 | 说明 |
| --- | --- |
| `full.wait(full.arrive())` | **每个** Consumer 线程都要 `arrive`；128 + Producer 的 `arrive_tx` = 129 |
| 还槽 `empty.arrive()` | 同样是 **128 个 Consumer 各一次**（+128）；Producer 下一轮 `empty.wait(empty.arrive())` 再 +1 → 凑满 129（与 §5 的 `full` 对称） |
| 指针带 `qidx*` | 吃环形缓冲**当前槽**，不是 `&sA[0]` |
| 8 次 wgmma / K 轮 | `m_it×k_it`（2×4），`#pragma unroll`；shape 仍 `n128` |
| 先 `wait_group` 再 `empty.arrive` | 必须算完才能让 Producer 覆盖该槽 |
| 与 Producer 重叠 | Producer 可能已在填 `qidx+1` |

#### 7.4 Store（仅 Consumer）

```cpp
tid = threadIdx.x % 128;   // 再算一次，与前面 tid 相同
lane / warp / row = …      // 与 Kernel 2/3 相同的 fragment 行公式
yo = m_it * WGMMA_M;       // 无 wg_idx 偏置（单 Consumer）
w 循环 8 次；IDX(i,j) = j*M + (i+yo)
```

- Producer **不执行** store；此时 Producer 整组（含 tid 0）已结束 K 循环处于 **idle**，只有 Consumer 在写 GMEM——相对 Kernel 3「全员 store」是新行为。  
- 若将来多个 Consumer，需要按 `wg_idx` 给 `yo` 加条带偏移，并改 `d` 的第一维——**当前未做**。

### 8. Host：`runKernel4`

```cpp
BM=BN=128, BK=64, NUM_THREADS=128*2, QSIZE=5
// map 缓存 + assert(M/N/K) —— 与 Kernel 2/3 同类陷阱
auto* kernel = matmulKernel4<…>;
cudaFuncSetAttribute(kernel, MaxDynamicSharedMemorySize, sMemSize);
kernel<<<(M/BM)*(N/BN), NUM_THREADS, sMemSize>>>(…);  // 无 DB 实参
```

| 细节 | 说明 |
| --- | --- |
| `DB` 形参 | **Host API 残留**：`runKernel4(..., DB)` 有参，但 **未传入** `matmulKernel4`（kernel 签名无 `DB`） |
| `M/N` | 仍须被 128 整除；map 缓存陷阱同 Kernel 2/3 |
| 第三参 `sMemSize` | 必须与 `SMem` 一致；漏了则 `smem` 长度为 0 |
| 160 KB | 远超 48 KB，opt-in 是硬需求（不像 Kernel 3 的 32 KB） |

### 9. 细节速查（易漏点）

| # | 点 | 若不注意会怎样 |
| --- | --- | --- |
| 1 | expected = `num_consumers*128+1`，不是 256 | deadlock |
| 2 | Consumer 必须先给所有 `empty[i].arrive()` | Producer 卡死 |
| 3 | `arrive_tx` 字节 = A+B；双 TMA 只 arrive_tx 一次 | `full` 计数错 |
| 4 | 还槽 = 128 次 Consumer `empty.arrive` + 下轮 Producer +1 | 与 full 对称 |
| 5 | 还槽必须在 `warpgroup_wait` **之后** | 数据竞争 |
| 6 | K 循环内无 `__syncthreads` | 靠 full/empty；勿「补 sync」破坏重叠 |
| 7 | `tid` 是组内编号 | store 行列错乱 |
| 8 | Producer 127 线程空转 | **占用率**代价；属设计取舍 |
| 9 | `B_WG_M` / `num_regs` / Host `DB` | 预留或 API 残留，勿当已实现 |

---

## 源码锚点

完整控制流与易漏点见 **§逐段讲解源码**。下表便于跳转：

| 代码 | 作用 |
| --- | --- |
| `NUM_THREADS=128*2`，`QSIZE=5` | 双 warp-group + 五槽队列 |
| `SMem<…, QSIZE>` | 环形 A/B 布局（逻辑） |
| `extern __shared__ __align__(128) uint8_t smem[]` + `reinterpret_cast` | 动态 SMEM 入口（相对 K3 换写法） |
| `#pragma nv_diag_suppress static_var_with_dynamic_init` | 抑制 `__shared__ barrier` 的动态初始化警告 |
| `full[QSIZE]` / `empty[QSIZE]` | 槽满 / 槽空手势 |
| `wg_idx == 0` / `else` | Producer / Consumer 分支 |
| `barrier_arrive_tx(full[…], 1, (BK*BN+BK*BM)*sizeof(bf16))` | 一块槽的 A+B 字节 |
| Consumer 启动时 `empty[i].arrive()` | 初始全空 |
| `sA[qidx*BK*BM]` / `sB[qidx*BK*BN]` | 按槽取 tile |
| `make_smem_desc` / `wgmma128` | 与 Kernel 3 同系 |

---

## 阅读顺序建议

1. §一句话 → §相对 Kernel 3（建立图景）  
2. **§逐段讲解源码**（对着 `matmul_4.cuh` 跟）  
3. 卡在动态 SMEM / pragma 时回前文对应节  
4. Kernel 3 背景：[kernel3_larger_tiles.md](kernel3_larger_tiles.md)  
5. barrier / TMA / wgmma 基础：[kernel2_README.md](kernel2_README.md)  
6. 下一步 → Blog **Kernel 5: Pushing Tile size limit**（推大 BN / tile 上限）/ 本仓库 `matmul_5.cuh`
