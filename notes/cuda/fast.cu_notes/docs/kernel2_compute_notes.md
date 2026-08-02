# Kernel 2 计算走读笔记（`matmulKernel2`）

> 全套笔记入口：[kernel2_README.md](kernel2_README.md)

对应源码：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)  
教程总览：[`kernel2_tma_tutorial.md`](kernel2_tma_tutorial.md) · 深挖：[`kernel2_descriptors.md`](kernel2_descriptors.md)  
Blog：[Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)

**本地文档根路径：** `/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/`

Blog Kernel 2 的骨架是：**每个 block 算一块 `BM×BN` 的 C → 沿 K 切块 → TMA 进 SMEM → wgmma 累加到寄存器 → 写回 GMEM**。`matmulKernel2` 就是这段话的完整实现；和文中伪代码的主要差别是 **`BK=64`，每轮打 4 次 `k16` wgmma**，而不是伪代码里 `BK=WGMMA_K=16` 只打一次。

**阅读地图**

| 目标 | 本节 |
| --- | --- |
| 跟一遍控制流 | §1 → §3 → §4 → §5 |
| barrier / `arrive_tx` | §2、§3 |
| `cde` API / 与 `cuda::ptx` 关系 | §1b |
| wgmma fence / commit / wait / 指令 | §4 |
| store 映射难读 | §5 |
| 与 blog 差异一览 | §6 |

**目录**

1. 准备：SMEM、累加器、tile 下标  
1b. `cuda::device::experimental`（`cde`）API  
2. Barrier 初始化  
3. K 循环 — Load（TMA + barrier）  
4. K 循环 — Compute（wgmma）  
5. Store（寄存器 → C）  
6. 与 blog 对照  

（用编辑器搜索 `### 1.` / `### 1b` / `### 2.` … 跳转即可；锚点随渲染器而异，故不链死。）

---

### 1. 准备：SMEM、累加器、本 block 负责哪块 C

```c++
    // 91:99:examples/matmul/matmul_2.cuh
    __shared__ alignas(128) bf16 sA[BM*BK];
    __shared__ alignas(128) bf16 sB[BK*BN];
    float d[WGMMA_N/16][8];
    static_assert(sizeof(d) * 128 == BM * BN * sizeof(float));
    memset(d, 0, sizeof(d));

    const int num_blocks_k = K / BK;
    int num_block_n = blockIdx.x % (N / BN);
    int num_block_m = blockIdx.x / (N / BN);
```

| 代码 | Blog 对应 |
|---|---|
| `sA` / `sB` | 当前 K 块的 A/B tile（TMA 写入，带 128B 对齐/swizzle） |
| `d[WGMMA_N/16][8]`（此处即 `d[4][8]`） | 输出 tile 在寄存器里；blog 写 `float d[WGMMA_N/2]`，等价（每线程 32 个 float） |
| `static_assert` | 128 线程 × 每线程 `sizeof(d)` = 整块 `BM×BN` 的 fp32 累加空间 |
| `memset(d,0)` | blog：编译成给寄存器清零 |
| `num_blocks_k` / `num_block_m` / `num_block_n` | K 维要切几块；本 block 负责的输出 tile 的 (m,n) 下标 |

#### `alignas(128)` 是什么？

```cpp
__shared__ alignas(128) bf16 sA[BM*BK];
```

- **不是函数，也不是宏。** 它是 **C++11 标准关键字**（alignment specifier），CUDA/nvcc 作为 C++ 编译器直接支持；不是 CUDA 专有扩展。
- **作用：** 要求对象的起始地址按 **128 字节**对齐，即 `&sA[0]` 满足 `addr % 128 == 0`。
- **为何要 128：** 多维 TMA 的目的地 SMEM 地址官方要求 **128-byte aligned**（Programming Guide / async-copies：*Shared memory address | Must be 128 byte aligned*）。本 kernel 还用了 `CU_TENSOR_MAP_SWIZZLE_128B`，与 128B 对齐一致。`alignas(16)` 只满足一维 bulk 的常见下限，对这里的 2D TMA 不够。

**不用会怎样？**  
编译器仍可能碰巧把 `__shared__` 数组放到对齐地址上，但这不保证。地址未按 128B 对齐时，`cp.async.bulk.tensor` / TMA 行为是 **未定义的**（可能静默错数据、异常，或偶发“碰巧能跑”）。所以这里显式写 `alignas(128)`，而不是碰运气。

#### `d[WGMMA_N/16][8]` 的两个维度怎么来的？

按 **wgmma 累加器在 128 线程上的摊法** 定的。下面先按 **blog 原文怎么说**，再接到本仓库源码。

**Blog 怎么说（三处，要串起来读）**

**（1）开篇用 `m64n16k16` 推出「每线程 8 个寄存器」**

示例指令是 **`wgmma...m64n16k16`**（这里的 N=16，是教学例子，不是 Kernel 2 最终用的 N64）：

- C 为 `64×16` 的 fp32 → 共 \(64\times16=1024\) 个元素 = 1024 个寄存器槽位（整块 C）
- 单线程最多约 256 个寄存器，装不下整块 C
- 必须摊给一个 **warp-group（4 warps × 32 = 128 线程）**
- 于是原文：*each thread needs 1024/128 = 8 registers*

**Blog 里的「8」就是对着这条 `n16` 算出来的：1024÷128=8。**

**（2）Kernel 2 伪代码：一维 `float d[WGMMA_N/2]`**

Kernel 2 设定 `WGMMA_M = WGMMA_N = 64`，blog 骨架写成：

```cpp
// WGMMA_M * WGMMA_N tile = WGMMA_N/2 registers * 128 threads
float d[WGMMA_N/2];   // N=64 → 每线程 32 个 float
memset(d, 0, sizeof(d));
```

这里只强调总数：整块 \(64\times64\) 摊到 128 线程 → 每线程 `WGMMA_N/2 = 32` 个寄存器。  
**没有**在这一节解释为何要拆成二维、第二维为何是 8。

**（3）Store 小节：直接写成 `float d[WGMMA_N/16][8]`**

写回时 blog 换成与仓库相同的二维形状，并按 `w += 16` 分组使用 `d[w/16][0..7]`。  
原文还说：*(threadIdx, registerIdx) → tile 坐标* 只是算术映射，**不建议读者深究**。  
也就是：**blog 展示了 `d[WGMMA_N/16][8]` 的用法，但没有单独再推一遍「第二维 = 8」**；需要读者把（1）的「n16 → 每线程 8」和（3）的「按 16 列一组」自己接上。

**接到本仓库：总数与二维怎么对上**

本仓库 PTX 是 **`.m64n64k16`（整条指令 N=64）**。累加器仍按 N 方向以 **宽度 16** 分组（与 blog store 的 `w += 16` 一致）：

```cpp
for (int w = 0; w < WGMMA_N/16; ++w) {   // 沿 N：64/16 = 4 组
    // 每组写 d[w][0] … d[w][7] 共 8 个 float
}
```

| 算法 | 结果 |
| --- | --- |
| 整块 C：\(64\times64/128\) | 每线程 **32** 个 float（= blog 的 `WGMMA_N/2`） |
| 一组宽 16：\(64\times16/128\) | 每线程 **8** 个 float（= blog 开篇对 `n16` 的 1024/128） |
| 组数：\(64/16\) | **4**（= `WGMMA_N/16`） |

| 维 | 大小 | 含义（对齐 blog） |
| --- | --- | --- |
| 第一维 `WGMMA_N/16` | 4 | 沿 N 有几组「宽 16」的片段（store 里 `w` / `w/16`） |
| 第二维 `8` | 8 | blog 在 `m64n16k16` 上算出的每线程配额；更大 N 时每组仍是 8 |

合计 \(4\times8=32\)。一维 `float d[32]` 也能存数，但和 blog/源码的分组写回对不上；二维是为了 `d[w][0..7]` 直接对应第 `w` 组。

**和 `static_assert` 的关系**

`static_assert(sizeof(d) * 128 == BM * BN * sizeof(float))`：每线程的 `d` × 128 = 整块输出 tile 字节数（与 blog「`WGMMA_N/2` registers × 128 threads」同一约束）。


#### `num_blocks_k`、`num_block_n`、`num_block_m` 怎么算？

Host 启动（`runKernel2`）是：

```cpp
<<<(M/BM) * (N/BN), NUM_THREADS>>>
```

也就是：**一共 `(M/BM)×(N/BN)` 个 block**，每个负责 C 上一块 `BM×BN` 的输出 tile。  
Grid 是一维的，只用了 `blockIdx.x`，所以要在 kernel 里把这个一维编号拆回二维的 `(num_block_m, num_block_n)`。

把输出 C 想成按 tile 铺开的网格：

```text
        n tile:  0        1       ...   (N/BN - 1)
m tile 0      [tile]   [tile]         [tile]
m tile 1      [tile]   [tile]         [tile]
...
m tile M/BM-1 ...
```

行优先展开时：`blockIdx.x = num_block_m * (N/BN) + num_block_n`。  
反过来就是源码里的除法 / 取余（设 `tiles_n = N/BN`）：

| 变量 | 公式 | 含义 |
| --- | --- | --- |
| `num_block_n` | `blockIdx.x % (N/BN)` | 本 block 在 N 方向上是第几块 tile（列号） |
| `num_block_m` | `blockIdx.x / (N/BN)` | 本 block 在 M 方向上是第几块 tile（行号） |
| `num_blocks_k` | `K / BK` | K 维要累加多少个 `BK` 宽的块（主循环上界） |

例子：`M=N=K=4096`，`BM=BN=BK=64`：

- 输出 tile 网格：`64 × 64`，共 `4096` 个 block（与 launch 一致）
- `blockIdx.x = 65` → `num_block_n = 65 % 64 = 1`，`num_block_m = 65 / 64 = 1` → 负责 C 中 `m∈[64,128), n∈[64,128)` 那块
- `num_blocks_k = 4096/64 = 64` → 主循环跑 64 次，每次 TMA 一块 A/B 再 wgmma 累加

后面 TMA 坐标用的就是它们：

- A：`(block_k_iter*BK, num_block_m*BM)`
- B：`(block_k_iter*BK, num_block_n*BN)`
- 写回：`block_C = C + num_block_n*BN*M + num_block_m*BM`（C 为 column-major）

注意命名：`num_blocks_k` 是「K 方向有多少块」（循环次数）；`num_block_m/n` 是「当前 block 的 m/n 下标」（单数 block）。


Blog：128 线程组成一个 **warp-group**，一起跑一条 wgmma。

---

### 1b. `cuda::device::experimental`（`cde`）：本文件用了哪些 API

```5:5:examples/matmul/matmul_2.cuh
namespace cde = cuda::device::experimental;
```

`cuda::device::experimental` 是 libcu++ / CCCL 里对 Hopper TMA 相关 PTX 的 **实验性薄封装**（头文件注释称 *Experimental exposure of TMA PTX*）。定义主要在容器内：

`/usr/local/cuda-13.1/targets/x86_64-linux/include/cccl/cuda/barrier`

[`matmul_2.cuh`](../examples/matmul/matmul_2.cuh) **只使用其中 2 个符号**（其余如 `cp_async_bulk_commit_group` 本 kernel 未用）：

| API | 功能 | 源码位置 |
| --- | --- | --- |
| `cde::cp_async_bulk_tensor_2d_global_to_shared(&smem, tensorMap, c0, c1, bar)` | 发起 **二维 TMA load**：GMEM → SMEM；tile 形状在 Host 的 `CUtensorMap` 里；设备只传左上角坐标 `(c0,c1)`；传输完成与 `cuda::barrier` 的 tx 计数联动 | K 循环 load，thread 0（约 115、117 行） |
| `cde::fence_proxy_async_shared_cta()` | **async-proxy fence（shared）**：让本 CTA 对 SMEM 的更新对 TMA 等异步代理可见（封装 `cuda::ptx::fence_proxy_async(space_shared)`） | barrier `init` 后（约 107 行） |

**不是 `cde`、但常一起出现：**

| API | 命名空间 | 功能 |
| --- | --- | --- |
| `cuda::barrier<thread_scope_block>` / `init` / `arrive` / `wait` | `cuda::` | block 内异步屏障 |
| `cuda::device::barrier_arrive_tx` | `cuda::device::` | arrive 时登记「还要等多少字节的 TMA」 |

**与 `cuda::ptx::cp_async_bulk_tensor` 的关系（源码证据）：**  
`cde::cp_async_bulk_tensor_2d_global_to_shared` 内部直接调用 `_CUDA_VPTX::cp_async_bulk_tensor(...)`（即 `cuda::ptx::cp_async_bulk_tensor`），再由后者 `asm` 出 `cp.async.bulk.tensor.2d.shared::cluster.global...`。完整对照见 [`kernel2_tma_tutorial.md`](kernel2_tma_tutorial.md) §1.2「证据」小节。

---

### 2. Barrier 初始化（为 TMA 同步做准备）

```cpp
    // 101:109:examples/matmul/matmul_2.cuh
    // 文件开头：using barrier = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier barA;
    __shared__ barrier barB;

    if (threadIdx.x == 0) {
        init(&barA, blockDim.x);
        init(&barB, blockDim.x);
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();
```

#### `cuda::barrier<cuda::thread_scope_block>` 是什么？

源码别名：`using barrier = cuda::barrier<cuda::thread_scope_block>;`（libcu++ / `<cuda/barrier>`）。

**1）`thread_scope_block`：谁可以和谁同步**

出处：*CUDA C++ Memory Model*（本地 `cuda-guide/05-appendices/cuda-cpp-memory-model.md`）。

CUDA 同步代价随线程“距离”变大，因此给原子 / barrier 等原语加了 **thread scope**，标明同步作用域：

| scope | 谁能互相同步 |
| --- | --- |
| `thread_scope_thread` | 仅线程自己 |
| `thread_scope_block` | **同一 thread block 内**的 GPU 线程 |
| `thread_scope_device` | 同一 GPU（及同一 memory sync domain）内 |
| `thread_scope_system` | 系统内更广（含跨 GPU/CPU，代价最高） |

`cuda::barrier<cuda::thread_scope_block>` 表示：这是一块 **block 作用域** 的异步屏障，只协调本 block 的线程。Kernel 2 的 TMA 目的地是本 CTA 的 SMEM，参与等待的也是这 128 个线程，所以用 block scope 正好。

**2）和 `pipelines.md` 的关系**

出处：*Pipelines*（本地 `cuda-guide/04-special-topics/pipelines.md`）。

`cuda::pipeline` 也可带 `cuda::thread_scope_block`。文档写明：block 作用域的 **shared / partitioned pipeline** 内部会用 **一组 shared memory barrier** 做阶段同步。  
Kernel 2 **没有**用 `cuda::pipeline`，而是 **直接**使用底层的 `cuda::barrier`（blog / Programming Guide 的 TMA 示例也是这条路）。可以理解为：pipeline 是多缓冲 producer–consumer 的封装；本 kernel 只要「等 TMA 搬完再算」，单层 barrier 足够。

**3）异步 barrier 怎么用（对照本段代码）**

完整 API 说明在同章 *Asynchronous Barriers*（`cuda-guide/04-special-topics/async-barriers.md`；`pipelines.md` 也指向这类原语）。要点：

| 步骤 | API | 本代码 |
| --- | --- | --- |
| 初始化 | 单线程 `init(&bar, expected_count)` | `init(&barA, blockDim.x)` → 期望 **128** 次 arrive |
| 引导同步 | init 之后、参与之前要先对齐 | `__syncthreads()`（文档也允许 `block.sync()`） |
| Arrive | `token = bar.arrive()` 倒计时 −1，返回当前 phase 的 token | 非 0 线程：普通 `arrive()` |
| Arrive + 事务 | `barrier_arrive_tx(bar, 1, nbytes)`：arrive 同时登记「还要等 nbytes 异步传输」 | thread 0：TMA 后 `arrive_tx(..., sizeof(sA))` |
| Wait | `bar.wait(std::move(token))`：等到该 phase 完成（计数归零 **且** 事务字节到齐） | 全体 `wait` |

文档对 phase 的描述：arrive 把计数从 expected 减到 0 → 当前 phase 完成并自动复位 → `wait(token)` 在 phase 翻转时解除阻塞。  
Hopper 上还可把 barrier 配成 **asynchronous transaction barrier**：除 arrival count 外再跟踪 transaction count（字节）；`arrive_tx` 就是给 TMA 用的。要等的是「128 次 arrive **并且** `sizeof(sA)` 字节搬完」，不是只等线程到齐。

**4）对照本段代码在干什么**

- `barA` / `barB`：A、B 各一条，互不等对方 TMA。
- thread 0：`init` + `fence_proxy_async_shared_cta()`（异步代理看 SMEM 前的 fence）。
- `__syncthreads()`：解决「先 init 再参与」的引导问题；之后主循环里才 `arrive` / `wait`。
- 与 blog 一致：期望 128 次 arrive；单线程发 TMA，全 block 在 barrier 上汇合。

#### `init(&barA, blockDim.x)` 是做什么的？定义在哪？

```cpp
init(&barA, blockDim.x);
```

**作用（官方）：**  
这是 `cuda::barrier` 的 **`init` 友元函数**（*friend function*），在任何线程 `arrive` / `wait` **之前**，把 barrier 初始化好。第二个参数是 **expected arrival count**（期望到达次数）：之后要有这么多次 `arrive`（含 `arrive_tx` 里的那一次 arrive），当前 phase 的 `wait` 才会放行。

本行等价于：「`barA` 期望本 block 里 **`blockDim.x`（128）次** arrive」。A/B 两条 barrier 各 init 一次。

出处：*Asynchronous Barriers → Initialization*  
本地：`cuda-guide/04-special-topics/async-barriers.md`  
原文要点：*Before any thread can participate in a barrier, the barrier must be initialized using the `cuda::barrier::init()` friend function.*  
*The second parameter of `init()` is the expected arrival count…*

**定义在哪里？**

| 问 | 答 |
| --- | --- |
| 属于谁 | libcu++ / CCCL，头文件 **`<cuda/barrier>`**（本文件通过 CUDA 工具链间接包含；`using barrier = cuda::barrier<…>`） |
| 符号名 | `cuda::barrier::init`（对 `cuda::barrier<Scope>` 的 **friend**，不是你在本仓库写的函数） |
| 为何写成 `init(&barA, …)` | 友元可通过 **ADL**（实参依赖查找）找到：第一个参数类型是 `cuda::barrier*`，不必写 `cuda::barrier<…>::init` |
| 底层对应 | 文档并列给出 PTX/原语：`cuda::ptx::mbarrier_init` / `__mbarrier_init`；C++ `init` 是同一语义的封装 |

**注意：**

1. **必须单线程（或协调好只 init 一次）调用**，通常 `threadIdx.x == 0`；全体再 `__syncthreads()`，避免有人未 init 就 `arrive`。
2. `__shared__ barrier barA` 只分配存储；**不调用 `init` 就不能当屏障用**。
3. 不要和 C 库的 `init`、或别的同名函数混淆——这里靠 ADL 绑定到 `cuda::barrier` 的那一个。

#### 为什么第二个参数是 `blockDim.x`？为什么「每人 arrive 一次」？

**`blockDim.x` 从哪来？和 launch 的关系**

Host（`runKernel2`）：

```cpp
constexpr int NUM_THREADS = 128;
matmulKernel2<..., NUM_THREADS>
    <<<(M/BM)*(N/BN), NUM_THREADS>>>(...);
//                    ↑ block 维度
```

一维 block 时，`blockDim.x == NUM_THREADS == 128`。  
`init(&barA, blockDim.x)` = 期望 **128** 次 arrive，与「这个 block 起了多少线程」一致，而不是写死魔法数。

为何选 128：wgmma 需要一个 **warp-group = 4 warps × 32 = 128 线程**；Kernel 2 一个 block 正好一个 warp-group，故 `NUM_THREADS = 128`。

**为什么每个线程对每条 barrier 恰好 arrive 一次？**

这不是硬件自动保证的，而是主循环里 **`if / else` 故意写成这样**。把 barrier 想成：门要听到 N 声「我到了」才开；每一声 = 一次 `arrive`（或 `arrive_tx` 里那一下）。

对 `barA`（`barB` 同理）只有两条路，每个线程只走一条：

```cpp
if (threadIdx.x == 0) {
    // TMA ...
    tokenA = barrier_arrive_tx(barA, 1, sizeof(sA));  // 报到 1 次
} else {
    tokenA = barA.arrive();                            // 报到 1 次
}
barA.wait(std::move(tokenA));
```

| 线程 | 走哪支 | 对 `barA` 的 arrive 次数 |
| --- | --- | --- |
| `threadIdx.x == 0`（1 个） | `if` | 1（在 `arrive_tx` 里） |
| `threadIdx.x == 1..127`（127 个） | `else` | 各 1 |
| **合计** | | **128 = `blockDim.x`** |

- 没有人喊两次：进了 `if` 就不会进 `else`。
- 没有人不喊：非 0 号一定走 `else` 也会 `arrive`。
- `arrive_tx` 相对 `arrive` 只多登记「还要等 `sizeof(sA)` 字节」；就 arrival 计数而言同样只算 **1 次**。

因此：`init` 的 expected count 必须等于「会报到的线程数」= `blockDim.x`。太小/太大都会和实际 `arrive` 次数错位（提前翻转或永远等不齐）。

TMA 只需单线程发起，所以 1 人搬+报到、127 人只报到；**报到总人数仍是全 block**。

---




### 3. K 循环 — Load：TMA + barrier（几乎照抄 blog）

```cpp
    // 112:125:examples/matmul/matmul_2.cuh
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; ++block_k_iter) {
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, block_k_iter*BK, num_block_m*BM, barA);
            tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
            cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tensorMapB, block_k_iter*BK, num_block_n*BN, barB);
            tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(sB));
        } else {
            tokenA = barA.arrive();
            tokenB = barB.arrive();
        }
        barA.wait(std::move(tokenA));
        barB.wait(std::move(tokenB));
        __syncthreads();
```

Blog 要点在这里全部落地：

1. **只有 thread 0 发 TMA**（单线程 kick off）——用的就是 `cde::cp_async_bulk_tensor_2d_global_to_shared`（见上节 §1b）。
2. 坐标 = tile 左上角：A 为 `(k, m)`，B 为 `(k, n)`；大小已在 Host 的 tensor map（`boxDim`）里写死。
3. `barrier_arrive_tx(..., sizeof(sA))`：arrive **同时**登记「本 phase 还要等这么多字节的异步传输」（见下节）。
4. 其它线程立刻 `arrive()`。
5. 全体 `wait` → SMEM 可读；再 `__syncthreads` 后进入计算。

**K 轮间同步靠什么？**  
每轮 Load 末尾有 `__syncthreads()`；Compute 的 `warpgroup_wait<0>()` 之后**没有**再 `__syncthreads()` 就进入下一轮 TMA。轮与轮之间靠的是：**barrier 的 arrive/wait（含 tx）+ `wgmma.wait_group`**，不是「每轮末尾再来一次全 block sync」。不要误以为漏写了 `__syncthreads`。

Blog 强调：SMEM 布局有 swizzle，手写 load 太难，所以用 TMA。

#### `cuda::device::barrier_arrive_tx` 是做什么的？

出处：*Asynchronous Barriers → Tracking Asynchronous Memory Operations*  
本地：`cuda-guide/04-special-topics/async-barriers.md` §4.9.6  
TMA 侧补充：`async-copies.md`（*TMA read* / transaction count）

**背景：普通 barrier vs transaction barrier**

普通 `cuda::barrier` 只看 **arrival count**：大家 `arrive` 够 `init` 时期望的次数 → phase 翻转 → `wait` 放行。

从 **CC 9.0（Hopper）** 起，shared memory 上、block/cluster scope 的 barrier 还可以额外跟踪异步拷贝，文档称之为 **asynchronous transaction barrier**。除 arrival count 外，再维护一个 **transaction count**（通常以 **字节** 为单位），表示「还有多少异步事务未完成」。

文档原文要点（意译）：

- transaction count 跟踪尚未完成的异步事务量（单位由异步内存操作规定，**通常是 bytes**）；
- 当前 phase 要跟踪的 tx 量，可在 arrive 时用 **`cuda::device::barrier_arrive_tx()`** 设置，或单独用 **`cuda::device::barrier_expect_tx()`**；
- 使用 transaction count 时，`wait` 会阻塞，直到：**所有参与线程都已 arrive，并且各次登记的 transaction count 之和达到期望值**（硬件在拷贝完成时用 `mbarrier::complete_tx` 把已完成字节扣掉）。

**本调用在干什么**

```cpp
tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
```

三个参数（与文档示例一致：`barrier_arrive_tx(bar, arrive_count, tx_count)`）：

| 参数 | 本代码 | 含义 |
| --- | --- | --- |
| `bar` | `barA` / `barB` | 要更新的异步屏障 |
| 第 2 个（arrive） | `1` | 本次 **arrival count −1**（和普通 `arrive()` 一样算 1 次报到） |
| 第 3 个（tx） | `sizeof(sA)` / `sizeof(sB)` | 本次 **expected transaction count +N**（告诉 barrier：本 phase 还要等 N 字节的异步传输完成） |
| 返回值 | `tokenA` / `tokenB` | 当前 phase 的 arrival token，供后面 `wait(std::move(token))` 使用 |

文档对「`arrive_tx(..., 0)`」示例的说明：构造当前 phase 的 token → arrival −1 → expected transaction +0；tx 为 0 时等于**不**跟踪任何传输。本 kernel 把第 3 个参数设成 **`sizeof(sA)`**，才真正把整块 TMA 挂进 barrier。

**和 TMA 怎么接上**

1. `cde::cp_async_bulk_tensor_2d_global_to_shared(..., barA)` 发起拷贝；底层 PTX 带 `.mbarrier::complete_tx::bytes`，拷贝完成时由 **硬件** 从该 barrier 的 transaction 计数里扣掉已到字节。
2. thread 0 紧接着 `barrier_arrive_tx(barA, 1, sizeof(sA))`：**既报到 1 次，又声明「本 phase 期望再收到 `sizeof(sA)` 字节」**。
3. 其余线程只 `barA.arrive()`：只减 arrival，**不**加 tx（他们没发 TMA）。
4. 全体 `barA.wait(token)`：要等  
   - arrival：128 次到齐（`init` 的 `blockDim.x`），**并且**  
   - transaction：`sizeof(sA)` 字节都被 TMA `complete_tx` 扣完。

只 `arrive`、不 `arrive_tx`（或 tx=0）时：线程到齐就会放行，**不等数据搬完**——SMEM 可能还是旧的/半新的。  
`arrive_tx` 的作用就是补上「**数据也到齐**」这一半条件。

**为何只有 thread 0 调 `arrive_tx`？**

TMA 只需单线程发起；谁发起谁登记字节数即可。若多人各自 `arrive_tx(..., sizeof(sA))`，expected tx 会 **相加**（文档：*If multiple threads update the transaction count, the expected transaction will be the sum of the updates*），会和真实传输量对不上。本代码：1 人 `arrive_tx(1, sizeof(sA))` + 127 人普通 `arrive()` → arrival=128、tx=`sizeof(sA)`，与一次 A-tile TMA 一致。

**和普通 `arrive()` 的对比**

| | `bar.arrive()` | `barrier_arrive_tx(bar, 1, nbytes)` |
| --- | --- | --- |
| arrival count | −1 | −1 |
| expected transaction count | 不变 | **+nbytes** |
| 返回 token | 有 | 有 |
| 适用 | 只参与「人到齐」 | 发起异步拷贝的线程：人到齐 **且** 声明待收字节 |

也可拆成「先 `barrier_expect_tx(bar, nbytes)` 再 `arrive()`」；本仓库跟 Programming Guide TMA 示例一样，用 **一步到位的 `barrier_arrive_tx`**。

---

### 4. K 循环 — Compute：四次 wgmma 盖满 `BK=64`

```cpp
        // 127:134:examples/matmul/matmul_2.cuh
        warpgroup_arrive();
        wgmma64<1, 1, 1, 0, 0>(d, &sA[0], &sB[0]);
        wgmma64<1, 1, 1, 0, 0>(d, &sA[WGMMA_K], &sB[WGMMA_K]);
        wgmma64(... 2*WGMMA_K ...);
        wgmma64(... 3*WGMMA_K ...);
        warpgroup_commit_batch();
        warpgroup_wait<0>();
```

| 步骤 | 含义 |
|---|---|
| `warpgroup_arrive` | 内联 `wgmma.fence.sync.aligned`：排好 **寄存器** 与后续 `wgmma.mma_async` 的序（见下节） |
| 4× `wgmma64` | 每次 `m64n64k16`，指针沿 K 挪 `WGMMA_K=16`；`BK=64=4×16` |
| `commit_batch` | `wgmma.commit_group`：把先前未提交的 `mma_async` 打成一个 wgmma-group |
| `wait<0>` | `wgmma.wait_group 0`：等全部未完成 group 做完再读累加器 |

模板参数 `<1,1,1,0,0>`：`ScaleD/A/B=1`（累加/不缩放），`TransA/B=0`（不转置）。  
`wgmma64` 内部用 `make_smem_desc` 把 SMEM 指针打成 64-bit descriptor——blog 伪代码里的 `wgmma(d,&sA,&sB)`。

相对 blog 伪代码「每轮一次 wgmma」：仓库把 **K 外层步长加大到 64**，减少 TMA 次数，用四次 wgmma 吃完一块 SMEM。一条 wgmma.mma_async.m64n64k16（WGMMA_K）消费的 K 是 16，所以调用 4 次 wgmma64。

#### `warpgroup_arrive` / `wgmma.fence` 是什么意思？

源码：

```20:22:examples/matmul/matmul_2.cuh
__device__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
```

出处：PTX *Asynchronous Warpgroup-Level Matrix Multiply-Accumulate Instructions*  
本地：`ptx-docs/9-instruction-set/9.7.15-asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions.md`  
§9.7.15.7.1 *`wgmma.fence`*

**一句话：**  
`wgmma.fence` 在 **先前对 warpgroup 寄存器的访问** 与 **随后 `wgmma.mma_async` 读/写同一批寄存器** 之间建立顺序；**不是**用来保证 SMEM 对 wgmma 可见（那是 `fence.proxy.async` 的事）。

**官方定义（意译）**

- 作用：*Enforce an ordering of register accesses between `wgmma.mma_async` and other operations.*
- 具体：在「之前任意线程写过的 warpgroup 寄存器」与「之后 `wgmma.mma_async` 再碰同一寄存器」之间建立顺序。
- **需要这道顺序的寄存器：** 累加器 `D`，以及放在寄存器里的矩阵 A fragment。  
  本 kernel 的 A/B 都在 SMEM（descriptor），累加器是寄存器里的 `d`——fence 主要护住 **`d`（以及此前对它的清零/写入）**。
- 若不按规则发 `wgmma.fence`，行为 **undefined**。

**何时必须发（PTX 要求 warpgroup 内所有 warp 都执行）**

1. **第一次** `wgmma.mma_async` **之前**；
2. 某个线程改过累加器 / A-fragment 寄存器之后，再有 `mma_async` 要用同一批寄存器时——  
   **例外：** 同一 shape 的多次 `mma_async` **只把累加器串起来**（本段 4× `wgmma64` 都写同一个 `d`）时，指令之间 **默认已有序**，中间不必再 fence。

本代码：每轮 K 在 4 次 `wgmma64` **之前**调一次 `warpgroup_arrive()`，满足「首条 `mma_async` 前」；四次同 shape 累加同一个 `d`，中间不再 fence，符合例外。

**`.sync` / `.aligned`**

| 限定符 | 含义 |
| --- | --- |
| `.sync` | 本 warp 内线程要对齐到同一条 `wgmma.fence` 再继续 |
| `.aligned` | **整个 warpgroup（4 个 warp）** 必须执行同一条 `wgmma.fence`；条件分支里若有人走不到，行为 undefined |

Kernel 2 一个 block = 一个 warp-group（128 线程），且无条件调用 `warpgroup_arrive()`，满足 aligned。

**和 SMEM / TMA 别混**

PTX 在 wgmma 总流程里写了两道不同的 fence：

| 指令 | 管什么 |
| --- | --- |
| `wgmma.fence` | **寄存器** ↔ 后续 `wgmma.mma_async` |
| `fence.proxy.async`（本文件 `cde::fence_proxy_async_shared_cta`） | **SMEM 写入** ↔ async proxy（含 TMA / wgmma 读 SMEM） |

Load 段的 barrier `wait` 保证 TMA 字节到齐；`wgmma.fence` **不替代** barrier，也 **不替代** async-proxy fence。  
函数名叫 `warpgroup_arrive` 容易联想到 barrier arrive——实现上它只是 `wgmma.fence`，与 `bar.arrive` 无关。

#### `wgmma64` / `wgmma.mma_async.m64n64k16` 指令拆解

源码：

```cpp
// 63:87:examples/matmul/matmul_2.cuh
template<int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ void wgmma64(float d[4][8], bf16* sA, bf16* sB) {
    uint64_t desc_a = make_smem_desc(&sA[0]);
    uint64_t desc_b = make_smem_desc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,   %1,   ... %31},"
        " %32,"   // desc_a
        " %33,"   // desc_b
        " %34, %35, %36, %37, %38;\n"  // ScaleD, ScaleA, ScaleB, TransA, TransB
        "}\n"
        : "+f"(d[0][0]), ... "+f"(d[3][7])
        : "l"(desc_a), "l"(desc_b), "n"(ScaleD), "n"(ScaleA),
          "n"(ScaleB), "n"(TransA), "n"(TransB));
}
```

出处：PTX §9.7.15 *Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions*  
本地（同一章，两份副本任选）：

- `ptx-docs/9-instruction-set/9.7-instructions.md`（大合集，含 §9.7.15）
- `ptx-docs/9-instruction-set/9.7.15-asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions.md`

**1）这条指令在算什么**

文档：*issues a `MxNxK` matrix multiply and accumulate … `D = A*B+D`*（`scale-d` 为 false 时变成 `D = A*B`，不读旧累加器）。

本指令：

| 字段 | 本代码 | 含义 |
| --- | --- | --- |
| `.m64n64k16` | shape | A=`64×16`，B=`16×64`，D=`64×64` |
| `.f32` | `.dtype` | 累加器 / 结果元素类型 fp32 |
| `.bf16.bf16` | `.atype` / `.btype` | A、B 元素均为 bf16（从 SMEM 经 descriptor 读） |

即：一个 warp-group（128 线程）集体发起一次 **异步** MMA：`D += A·B`，A/B 在 SMEM，D 在寄存器。运算在 **async proxy** 里执行，发完就返回，结果要等后面的 `commit_group` + `wait_group` 才可读。

工作量直觉：一次该 shape 约 **`64×64×16 = 65,536` 次 MAC**（见 [tutorial](kernel2_tma_tutorial.md) §1.1b）。

**操作数必须放哪（PTX 约束，勿搞反）**

| 矩阵 | 允许位置 | 本仓库 |
| --- | --- | --- |
| **A** | 寄存器 **或** SMEM（descriptor） | SMEM + `desc_a` |
| **B** | **必须** SMEM（descriptor） | SMEM + `desc_b` |
| **D**（累加器） | **必须** 寄存器（各线程 fragment） | `float d[4][8]` |

不能把 B 只放在寄存器里喂这条 `…bf16.bf16` + 双 descriptor 形态；也不能把整块 D 放进 SMEM 当累加器。

**2）助记符从左到右**

```text
wgmma.mma_async .sync .aligned .m64n64k16 .f32 .bf16 .bf16
                ↑      ↑         ↑ shape    ↑D   ↑A    ↑B
```

| 限定符 | 文档含义（对照本 kernel） |
| --- | --- |
| `wgmma.mma_async` | warpgroup 级异步 MMA |
| `.sync` | 本 warp 内线程对齐到同一条指令 |
| `.aligned` | **整个 warpgroup** 必须执行同一条；条件执行时若有人走不到 → undefined |
| `.m64n64k16` | 支持的 shape 之一（`.bf16` 的 dense 列表含此项） |
| `.f32.bf16.bf16` | D/A/B 类型组合（`.bf16` 变体要求 `.dtype = .f32`） |

**3）操作数与 C++ 约束怎么对上**

PTX bf16 形态（A/B 都在 SMEM）：

```text
wgmma.mma_async.sync.aligned.shape.dtype.bf16.bf16
    d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;
```

| PTX 操作数 | 本代码 | 说明 |
| --- | --- | --- |
| `d` | `d[4][8]` 共 **32** 个 `"+f"` | 本线程的累加器 **fragment**，读写（`+` = inout） |
| `a-desc` | `desc_a`（`"l"` = 64-bit） | `make_smem_desc(sA)`：指向 SMEM 中 A 的 matrix descriptor |
| `b-desc` | `desc_b` | 同上，B |
| `scale-d` | 模板 `ScaleD`，调用处为 `1` | true → `D=A*B+D`；false → `D=A*B` |
| `imm-scale-a/b` | `ScaleA/B=1` | `1` = 不取负；`-1` = 对 A/B 元素取负 |
| `imm-trans-a/b` | `TransA/B=0` | `0` = 不转置；`1` = 转置（仅 f16/bf16 + SMEM descriptor） |

调用：`wgmma64<1,1,1,0,0>(d, ...)` → 累加、不取负、不转置。

**`ScaleD=1` 与 `memset(d,0)` 必须一起看：**  
`ScaleD=1` 表示 `D = A*B + D`。第一轮 K 能得到正确的「从零累加」，是因为 kernel 开头 `memset(d, 0, sizeof(d))` 已把累加器清零——此时 `D=A*B+D` 等价于 `D=A*B`。若不用 `memset` 而把第一轮改成 `ScaleD=0`，理论上也能开局，但本代码统一用 `ScaleD=1` + 事前清零，后续各轮（含块内 4 次 wgmma）都走同一条累加路径。`ScaleD=0` 用在「多段 K」上会丢掉旧累加，得不到正确 matmul。

**指针偏移：** `wgmma64(d, &sA[WGMMA_K], …)` 传入的已是 **偏移后的基址**；函数内部 `make_smem_desc(&sA[0])` 里的 `sA` 是参数名，指向调用者给的那一段（例如 tile 内 K=16 起），不是写死从整块 `sA` 头开始。

**什么是 fragment？**

PTX 用语（*Register Fragments*）：整块矩阵 D（这里是 `64×64`）**不会**装进某一个线程的寄存器；而是按固定布局 **摊到整个 warpgroup 的 128 个线程上**，每个线程只持有其中一小块——这一小块就叫该线程的 **fragment**（片段）。

- 逻辑上：一块完整的累加器矩阵 D。
- 物理上：128 份 fragment；本线程的那份就是 `d[4][8]` 这 32 个 float。
- 写回 C 时，要用文档规定的 `(threadIdx, 寄存器下标) → (row, col)` 映射，把各线程的 fragment 拼回完整 tile（见 §5 Store）。

本 kernel 的 A/B 不放寄存器 fragment，而放在 SMEM，用 descriptor 引用。

**4）为何每线程正好 32 个 float？**

文档 *Matrix Fragments for `wgmma.mma_async.m64nNk16`*：`.dtype=.f32` 时，每线程持有 **N/2** 个 `.f32` 寄存器。

此处 `N=64` → `N/2=32` → `d[4][8]`。与笔记前文「`d[WGMMA_N/16][8]`」一致（`64/16=4` 个 n16 切片 × 每切片 8 个 float）。

A/B **不**进寄存器 fragment：走 `a-desc` / `b-desc`。文档要求 descriptor 内容在 warpgroup 内各 warp **一致**——本代码每线程各自 `make_smem_desc` 同一指针，结果相同。

**5）SMEM 布局与 `TransA / TransB = 0`**

文档两处说法要一起看：

1. **指令描述**（`wgmma.mma_async` Description）：A 以 row-major、B 以 column-major 存放；`imm-trans-a/b=1` 可对 SMEM 上的 f16/bf16 做转置。
2. **SMEM 布局节**（§9.7.15.5.1.2 *Shared Memory Matrix Layout*）引入 **K-major / M-major / N-major**，避免和 row/col-major、转置混用。原文：

> If the argument `imm-trans-a` / `imm-trans-b` … is 0, then _K-major_ is used for matrix `A` / `B` respectively. If … `imm-trans-a` is 1 then _M-major_ … If … `imm-trans-b` is 1, then _N-major_ …

并给出 BLAS 对照表：非转置时 A、B 都是 **K-major**；转置后 A→M-major、B→N-major。本地路径：`9.7-instructions.md` / `9.7.15-….md` 同节。

本 kernel `TransA/B=0` → 按文档为 **K-major**，须与 `make_smem_desc` 的 LBO/SBO、以及 TMA 的 swizzle 一致；不要单独改 `Trans*` 而不改 descriptor / SMEM 摆法。

**6）异步：发指令 ≠ 算完**

文档强制流程：

1. `wgmma.fence`（本文件 `warpgroup_arrive`）
2. 一条或多条 `wgmma.mma_async`（本函数；每轮 K 发 4 次盖满 `BK=64`）
3. `wgmma.commit_group`（`warpgroup_commit_batch`）
4. `wgmma.wait_group N`（`warpgroup_wait<0>`：等全部 group）

在 `wait` 之前读 `d` → undefined。完成时有隐式 generic-async proxy fence，结果才对普通寄存器访问可见。

**7）和周围代码的位置**

```text
TMA → barrier wait → [SMEM 里已有本轮 A/B tile]
  → warpgroup_arrive          // 寄存器序
  → wgmma64(..., &sA[0],   &sB[0])      // K 切片 0
  → wgmma64(..., &sA[16],  &sB[16])     // …
  → wgmma64(..., &sA[32],  &sB[32])
  → wgmma64(..., &sA[48],  &sB[48])     // 4×k16 = BK64
  → commit_group → wait_group 0
  → 可安全读 d / 写回 C
```

指针每次沿 K 挪 `WGMMA_K=16`，descriptor 跟着换基址；累加器始终是同一个 `d`。

#### `warpgroup_commit_batch` / `wgmma.commit_group` 是做什么的？

源码：

```c++
// 24:26:examples/matmul/matmul_2.cuh
__device__ void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
```

出处：

| 文档 | 路径 | 说什么 |
| --- | --- | --- |
| Async Proxy | `ptx-docs/.../9.7.15.4-async-proxy.md` | `mma_async` 在 **async proxy** 里跑；要等完成必须用 **`wgmma.commit_group` + `wgmma.wait_group`**；完成时有隐式 generic-async proxy fence，结果才对 generic proxy（普通寄存器读）可见 |
| `mma_async` / `.sp` 描述 | `ptx-docs/.../9.7.15.6-...wgmmamma_asyncspinstruction.md`（dense 的 `mma_async` 同句） | 访问结果之前 **必须** 用 `commit_group` 与 `wait_group`，否则行为 undefined |
| 指令专节 | `9.7.15-….md` §9.7.15.7.2 *`wgmma.commit_group`* | 正式定义（见下） |

**一句话：**  
把本 warp 上 **尚未打包** 的 `wgmma.mma_async` 全部打进一个新的 **wgmma-group**；之后才能用 `wgmma.wait_group` 等这个 group 做完。  
`commit` **本身不算完**——只是「封批 / 建组」；真正阻塞等完成的是后面的 `wait_group`。

**官方定义（意译 §9.7.15.7.2）**

- *Commits all prior uncommitted `wgmma.mma_async` operations into a wgmma-group.*
- 为当前 warpgroup **新建**一个 wgmma-group，把执行 warp 已发起、但还没 commit 过的所有 `mma_async` 放进该组。
- 若没有未提交的 `mma_async`，则得到一个 **空** group。
- 线程用 `wgmma.wait_group` 等待某 group 内全部 `mma_async` 完成。

**和 Async Proxy（§9.7.15.4）的关系**

```text
generic proxy（普通 C++/寄存器访问）
        ↕  需要 fence / wait 才能看见异步结果
async proxy  ← wgmma.mma_async 在这里执行
```

- 发 `mma_async`：只是把活丢进 async proxy，线程立刻继续。
- `commit_group`：把「上一批未提交的 mma」封成可等待的单位（wgmma-group）。
- `wait_group N`：等到「未完成的最近 group 数 ≤ N」。本代码 `N=0` → 等 **全部** 已 commit 的 group 完成。
- 某条 `mma_async` 完成后有 **隐式** generic-async proxy fence；但若没有 `wait` 观察到完成就读累加器 → **undefined**（§9.7.15.6 / dense 描述同句）。

**本 kernel 里具体封了什么**

```text
warpgroup_arrive();           // fence
wgmma64(...);  ×4             // 4 条未提交的 mma_async
warpgroup_commit_batch();     // → 1 个 wgmma-group，内含这 4 条
warpgroup_wait<0>();          // 等该 group（及更早的）全部完成
// 此后才能读 d / 写 C
```

四次 `k16` 打成 **一批** 再等一次，而不是每条 mma 各 commit/wait 一次。

**`.sync` / `.aligned`**：与 `wgmma.fence` 相同——warp 内对齐，且整个 warpgroup 必须执行同一条；条件分支不一致 → undefined。

#### `warpgroup_wait` / `wgmma.wait_group` 是做什么的？

源码：

```28:32:examples/matmul/matmul_2.cuh
template <int N>
__device__ void warpgroup_wait() {
    static_assert(N >= 0 && N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
```

调用处：`warpgroup_wait<0>();`（每轮 K、在 `commit_batch` 之后）。

出处：

| 文档 | 说什么 |
| --- | --- |
| `9.7.15.4-async-proxy.md` | 必须用 `commit_group` **和** `wait_group` 才能等到 `mma_async` 完成；完成后结果经隐式 fence 对 generic proxy 可见 |
| `9.7.15.6-...mma_async.sp...md`（dense 同句） | 访问结果前必须 `commit` + `wait`，否则 undefined |
| `9.7.15-….md` §9.7.15.7.3 *`wgmma.wait_group`* | 正式定义（见下） |

**一句话：**  
阻塞当前线程，直到「还在飞的、最近的 wgmma-group」只剩 **不超过 N 个**；更早 commit 的 group 必须已经全部完成。本代码 `N=0` → **一个未完成的 group 都不能留**，即等本轮（及更早）全部算完再往下走。

**官方定义（意译 §9.7.15.7.3）**

- 语法：`wgmma.wait_group.sync.aligned N;`（`N` 为整型立即数）。
- 语义：等到 **最多还有 N 个**「最近的」wgmma-group 仍 pending，且执行线程此前 commit 过的、更早的 group **都已完成**。  
  例：`N=0` → 等所有 prior wgmma-group 完成。
- **关键约束：** 若某条 `mma_async` 属于某个 group，却在尚未对该 group 做过足够的 `wait_group` 之前，就去读它的累加器 `D`（或寄存器里的 A fragment）→ **undefined behavior**。

**参数 `N` 怎么理解**

| `N` | 含义 | 典型用法 |
| --- | --- | --- |
| `0` | 等全部已 commit 的 group 做完 | 本 Kernel 2：算完立刻要用 `d`（写 C 或进入下一轮前先保证本轮结束） |
| `1` | 允许还剩 1 个最近 group 在飞 | 流水线：一边等旧 group，一边已 commit 新 group（更后面的 kernel 才常见） |
| `2..7` | 允许更多 in-flight group | 更深的软件流水；本文件 `static_assert` 把模板限制在 `[0,7]` |

`commit` 封批，`wait(N)` 按「还允许多少批在飞」放行——二者配套，缺一不可。

**本 kernel 为何是 `<0>`**

```text
4× mma_async → commit_group（1 个 group）→ wait_group 0
→ 该 group 内 4 次 k16 全部完成 → 安全读 d
```

Kernel 2 每轮 K 同步等待再进入下一轮 TMA/计算（或最后写回），不保留 in-flight MMA，故用最严的 `N=0`。

**和 `cuda::barrier` / TMA 的 `wait` 别混**

| | `bar.wait(token)` | `wgmma.wait_group N` |
| --- | --- | --- |
| 等什么 | TMA 字节到齐 + 线程 arrive | wgmma-group 里的 MMA 算完 |
| 对象 | `cuda::barrier`（SMEM mbarrier） | Tensor Core 异步 MMA 队列 |
| 本文件位置 | Load 段 | Compute 段，`commit` 之后 |

**`.sync` / `.aligned`**：同上，warp / warpgroup 必须对齐执行。

---

### 5. Store：寄存器 → column-major C

#### 写回前先对齐的背景

Store 这段代码看起来绕，是因为它要同时满足好几件已经定死的事——**不是**在发明一种随意的下标算法。读 `row` / `col` / 三层循环之前，先把这些前提摆齐：

| # | 背景 | 对 Store 的约束 |
| --- | --- | --- |
| 1 | **C 是 column-major** | 线性下标必须是 `j*M + i`（见 `IDX`），不能按 row-major 的 `i*N + j` 写 |
| 2 | **数据从寄存器 → GMEM** | 源是每线程手里的累加器 `d`；目的地是全局 `C`（**不走 TMA**，手写 store） |
| 3 | **一个 warp-group = 128 线程** | 整块 `64×64` 输出由这 128 线程分摊写完；单线程装不下全部 C |
| 4 | **每线程 `d` 有 32 个 float** | `d[WGMMA_N/16][8]` = `d[4][8]`；每人写 32 个元素 → `128×32 = 64×64` 刚好铺满 |
| 5 | **`BM = BN = 64`**（且 `WGMMA_M = WGMMA_N = 64`） | 本 block 负责一块 `64×64` tile；外层 `m_it`/`n_it` 上界为 1，实际空转 |
| 6 | **wgmma shape 是 `m64n64k16`** | 累加器 D 的 **fragment 布局**（哪几个线程持哪几行/列）由 PTX 规定；store 必须跟这套摊法一致 |
| 7 | **`d` 的第一维按「每 16 列一组」切开** | 见下「第 7 点」 |
| 8 | **先定位本 block 的 tile，再写 tile 内坐标** | 见下「第 8 点」 |

**第 7 点在说什么（`d[4][8]` 和循环变量 `w`）**

输出 tile 宽 **N=64 列**。本仓库真正发的指令是 **`wgmma.mma_async.m64n64k16`**（一次 MMA 就覆盖整个 64×64 的 D）。  
为啥还提 `m64n16k16`？那是 blog 开篇的**教学例子**：先用 N=16 推出「每线程 8 个累加寄存器」；到了 N=64，寄存器布局仍可按 **4 条宽 16 的带子**来理解（对应 `d[4][8]`，32个寄存器），但**并不是**发了 4 条 `m64n16k16`。

**「8 个寄存器」和「宽 16」怎么挂上钩？**

只看一条宽 16 的带子（blog 的 `m64n16k16`）：

```text
累加器 D 大小 = 64 行 × 16 列 = 1024 个 fp32
摊到一个 warp-group = 128 线程
→ 每线程 1024 / 128 = 8 个寄存器
```

所以：**8 =（一条 n16 带子上的全部元素数）÷（128 线程）**。  
不是「16 列所以每人 8 个」的随意巧合，而是「整条带子 1024 个值均分给 128 人」。

N=64 时可以想成并排 4 条这样的带子：

```text
列:  [0……15] [16……31] [32……47] [48……63]
       w=0      w=1      w=2      w=3
每条带子：每线程 8 个寄存器
4 条合计：每线程 32 个 = d[4][8]
```

（这也和 PTX：`.f32` 累加器每线程 **N/2** 个寄存器一致：N=16 → 8；N=64 → 32。）

所以每线程的累加器写成 `d[4][8]`，而不是扁平的 `d[32]`（等价写法可以是 float d[32]，只是下标要自己换算成 w*8 + r，更绕。）：

- `d[w]`：第 `w` 条「16 列带子」上、本线程该写的那 8 个数。
- Store 里 `for (w = 0; w < 4; ++w)`：一条带子写完再写下一条  

没有第 7 点，就看不懂为什么有个 `w`，以及 `col = 16*w + …`。

**第 8 点在说什么（`block_C` 和全局下标）**

整张 `C` 很大（例如 4096×4096）。每个 block **只负责其中一块 64×64**，这块在全局里的位置由前面算好的 `num_block_m` / `num_block_n` 决定（第几个 tile 行 / 列）。

因此 Store 分两步，避免把「全局坐标」和「tile 内坐标」搅在一起：

```text
1) block_C = C 里本 tile 左上角的指针
     = C + num_block_n*BN*M + num_block_m*BM

2) 再用 tile 内的 (row, col) 写：
     block_C[IDX(row, col)] = ...
```

`row` / `col` **只在 0..63 的 tile 里数**；真正写到全局哪一格，由 `block_C` 的起点 + column-major 的 `IDX` 拼出来。  
没有第 8 点，就容易问：「为什么不直接用全局行列，还要多一个 `block_C`？」

串起来：

```text
wgmma 算完 → 结果摊在 128 线程 × 每线程 32 个寄存器里（fragment）
          → d 按 4 段×每段 16 列组织（第 7 点）
          → 先对准本 block 的 64×64 窗口（第 8 点），再按 fragment 布局写回
```

下面公式（`row`、`col`、`IDX`）都是在落实上表，而不是额外发明规则。与 blog「Storing output tile」同一套映射。

#### 对照 PTX Figure 149（强烈建议对着看）

出处：PTX [Matrix Fragments for `wgmma.mma_async.m64nNk16`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n16) → **Figure 149**（accumulator matrix D）。  
图题：*WGMMA .m64nNk16 register fragment layout for accumulator matrix D*；图注 `(tid % 128) : fragments`。

本地副本：

![Figure 149 WGMMA .m64nNk16 register fragment layout for accumulator matrix D](imgs/ptx_wgmma_m64nNk16_register_fragment_layout_for_accumulator_matrix_D.png)

这张图直接回答前面几处困惑：

| 从图上看到的 | 对应本仓库 |
| --- | --- |
| 纵轴 64 行，横轴 N 列；**始终是 T0–T127** | `m64n16` / `m64n64` 都是 **128 线程**；N 变大只增加每人寄存器，不加线程 |
| 四条水平色带：行 0–15 / 16–31 / 32–47 / 48–63 → T0–31 / T32–63 / … | `warp*16`：每个 warp 一条 16 行带 |
| 一带内：每行 4 个线程（如 row0 是 T0–T3），各持相邻 2 列 | `lane/4` 定行；`tid%4` 定列偏置（`col = 16*w + 2*(tid%4)`） |
| 一带 × 宽 16 列：每人用 **d0…d7** 共 8 个寄存器 | 一条「n16 带子」→ `d[w][0..7]` |
| 列再往右（更大的 N）：同一批线程继续用 d8…、dX… | N=64 → 再并排 3 段宽 16 → `d[4][8]` 共 32 个 |
| 同一线程在一带里既写上半行（0–7）也写下半行（8–15） | Store 里的 `row` 与 `row+8`；`{d0,d1}` vs `{d2,d3}` 等 |

读图顺序建议：先盯 **左上角蓝块（T0–T31，列 0–15）** 看清「8 个寄存器怎么铺 16×16」，再想象右边同样图案重复到 N=64，最后看下面三条色带只是换了线程号、行号 +16/+32/+48。

#### Store 代码

Store 代码 = **按这张图把寄存器写回 C**，不是另发明布局。

```cpp
//137:165:examples/matmul/matmul_2.cuh
// Store
{
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    uint32_t row = warp*16 + lane / 4;
    bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;
    // ... IDX + 写 d[w][0..7] ...
}
```

外层一对 `{ }` 只是 C++ **局部作用域**（圈住 `tid`/`row`/`block_C` 等临时变量），不是 CUDA 要求；`#define IDX` 的范围靠 `#undef`，不靠大括号。

#### `row`：本线程在 tile 内的行基址——为什么是 `warp*16 + lane/4`？

```cpp
int lane = tid % 32;           // 0..31
int warp = tid / 32;           // 0..3（一个 warp-group = 4 warps）
uint32_t row = warp*16 + lane / 4;
```

这不是随便凑的公式，而是 **倒着写出** PTX / blog 规定的累加器行摊法（`m64nNk16` 的 D fragment；blog「Storing output tile」同一行）。目标：128 线程合起来覆盖输出 tile 的 **64 行**，且和硬件把 `d` 摊到各线程的方式一致。

**1）先拆两项各自干什么**

| 项 | 值域 | 含义 |
| --- | --- | --- |
| `warp * 16` | 0, 16, 32, 48 | 第几个 warp 负责哪一「行带」的起点 |
| `lane / 4` | 0..7 | 本 warp 内，当前线程在行带里的行号 |

**2）为什么是 `lane / 4`？（同一行绑 4 个线程）**

一个 warp 32 个 lane。`lane/4` 把他们收成 8 组：

```text
lane:  0  1  2  3  4  5  6  7  ... 28 29 30 31
lane/4:0  0  0  0  1  1  1  1  ...  7  7  7  7
```

- **同一组 4 线程共用同一个 `row`**（行相同）。
- 这 4 线程用 `tid % 4`（即组内 0..3）去算不同的 `col = 16*w + 2*(tid%4)`，在 **列方向** 分工。
- 所以：`lane/4` 选行，`tid%4` 选列——一行上刚好 4 个线程写交错的列。

**3）为什么还有 `row+8`？为何每个 warp 对应 `*16`？**

写回时每个线程不止写 `row`，还写 `row+8`（见下面 8 个赋值里的 `d[w][2,3,6,7]`）。因此：

- `lane/4 ∈ [0,7]` → 基址行只覆盖 **8** 行；
- 加上 `row+8` → 同一个 warp 实际覆盖 **16** 行（例如 warp0：行 0–7 与 8–15）。

四个 warp 各管 16 行、首尾相接：

```text
warp 0: warp*16= 0 → 覆盖行  0..15
warp 1: warp*16=16 → 覆盖行 16..31
warp 2: warp*16=32 → 覆盖行 32..47
warp 3: warp*16=48 → 覆盖行 48..63
合计 64 行 = BM（亦即 WGMMA_M；二者在 Kernel 2 中都是 64）
```

所以系数是 **16**，不是 8（8 只是基址行数；`+8` 那一半也算在这个 warp 头上）。

**4）用 `tid=0` 和 `tid=5` 核对**

| tid | warp | lane | lane/4 | row | 还会写到 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 与 8 |
| 5 | 0 | 5 | 1 | 1 | 1 与 9 |
| 32 | 1 | 0 | 0 | 16 | 16 与 24 |

若误写成 `warp*8 + lane/4`，四个 warp 只能铺 32 行，下半 tile 没人写。若误写成 `lane` 当行，又和「4 线程同行、按列分工」的 fragment 布局冲突。

**5）一句话**

`row = warp*16 + lane/4` =「先按 warp 落到 16 行宽的条带，再在条带内按每 4 个 lane 一行取基址」；硬件规定的 D fragment 行映射就是这样，store 必须跟着写，否则寄存器里的值和 C 的行列对不上。

出处：PTX *Matrix Fragments for wgmma.mma_async.m64nNk16*（累加器 D 的 register fragment 布局；版式图编号随文档版本可能变化，以该节正文为准）；blog *Storing output tile* 直接使用同一公式。

#### `block_C`：本 block 输出 tile 在全局 `C` 中的起点

```cpp
bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;
```

**先记住 column-major 怎么编址**

`C` 是 `M` 行 × `N` 列、**按列优先**存的一维数组。全局坐标 `(r, c)`（行 `r`、列 `c`）的元素下标是：

```text
index(r, c) = c * M + r
```

含义：先整列往下走（一列有 `M` 个元素），再换下一列。  
**不是** row-major 的 `r * N + c`。

**本 block 要写的 tile 左上角在哪？**

前面算过：

```text
num_block_m = blockIdx.x / (N/BN)   // 第几个 tile「行」
num_block_n = blockIdx.x % (N/BN)   // 第几个 tile「列」
```

该 tile 覆盖全局：

```text
行：num_block_m*BM  …  num_block_m*BM + BM - 1
列：num_block_n*BN  …  num_block_n*BN + BN - 1
```

左上角全局坐标是 `(r0, c0) = (num_block_m*BM, num_block_n*BN)`。  
代入 column-major：

```text
index(r0, c0) = c0 * M + r0
              = (num_block_n*BN) * M + (num_block_m*BM)
```

所以：

```text
block_C = &C[index(r0, c0)]
        = C + num_block_n*BN*M + num_block_m*BM
```

| 项 | 对应 | 在干什么 |
| --- | --- | --- |
| `num_block_n*BN*M` | `c0 * M` | 跳过左边 `c0` 整列（每列 `M` 个元素） |
| `num_block_m*BM` | `r0` | 在起始列里再往下走 `r0` 行，对准 tile 顶 |

**小例子（BM=BN=64，M=N=256）**

设本 block 是 `(num_block_m, num_block_n) = (1, 2)`，则 tile 左上角全局 `(64, 128)`：

```text
block_C = C + 2*64*256 + 1*64
        = C + 32768 + 64
```

之后 `block_C[IDX(i,j)]` 里的 `(i,j)` 都是 **相对这个左上角** 的 tile 内坐标（0..63）；`IDX` 再用同一套 column-major 规则把它们变成相对 `block_C` 的偏移。

#### 三层循环怎么读（容易卡的地方）

源码：

```cpp     
// 145:164:examples/matmul/matmul_2.cuh
for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
        for (int w = 0; w < WGMMA_N/16; ++w) {
            int col = 16*w + 2*(tid % 4);
            #define IDX(i, j) ((j + n_it*WGMMA_N)*M + ((i) + m_it*WGMMA_M))

            block_C[IDX(row, col)] = d[w][0];
            block_C[IDX(row, col+1)] = d[w][1];
            block_C[IDX(row+8, col)] = d[w][2];
            block_C[IDX(row+8, col+1)] = d[w][3];

            block_C[IDX(row, col+8)] = d[w][4];
            block_C[IDX(row, col+9)] = d[w][5];
            block_C[IDX(row+8, col+8)] = d[w][6];
            block_C[IDX(row+8, col+9)] = d[w][7];

            #undef IDX
        }
    }
}
```

先记住 Kernel 2 的尺寸：`BM=BN=WGMMA_M=WGMMA_N=64`。于是：

| 循环 | 上界 | Kernel 2 实际转几圈 | 在干什么 |
| --- | --- | --- | --- |
| `m_it` | `BM/WGMMA_M = 1` | **1**（恒为 0） | 若输出 tile 比单次 wgmma 的 M 更大，沿 M 拼多块；本 kernel 用不上 |
| `n_it` | `BN/WGMMA_N = 1` | **1**（恒为 0） | 同理，沿 N 拼多块；本 kernel 用不上 |
| `w` | `WGMMA_N/16 = 4` | **4**（0..3） | 真正有活干的一层：把 `d[4][8]` 按「每 16 列一组」写回 |

所以读这段时可以先把外两层当成「预留给更大 tile 的壳」，**只盯住 `w` 循环 + 里面 8 次赋值**。

**为什么要有 `w`？**

累加器是 `float d[WGMMA_N/16][8]` = `d[4][8]`：

- 第一维 `w`：把 N=64 切成 **4 段 × 每段宽 16**（和 blog 用 `m64n16k16` 推「每段 8 个寄存器」一致）。
- 第二维 `0..7`：当前这段里，本线程要写的 **8 个元素**。

`w` 每转一圈：取出 `d[w][0..7]`，写到 tile 里 **列区间 `[16*w, 16*w+16)`** 中本线程该写的位置。

**`col` 怎么来的**

```cpp
int col = 16*w + 2*(tid % 4);
```

- `16*w`：第 `w` 段的列起点（0, 16, 32, 48）。
- `2*(tid % 4)`：同一 `lane/4` 组里的 4 个线程（`tid%4` = 0,1,2,3）在段内再错开，列基址相差 2 → 各写自己的一对列，互不覆盖。

**一次 `w` 迭代写哪 8 个格子**

固定本线程的 `row`（见上节）后，8 个寄存器对应一张小表（相对本段）：

| 寄存器 | tile 内坐标（相对本段） |
| --- | --- |
| `d[w][0]` | `(row,   col)` |
| `d[w][1]` | `(row,   col+1)` |
| `d[w][2]` | `(row+8, col)` |
| `d[w][3]` | `(row+8, col+1)` |
| `d[w][4]` | `(row,   col+8)` |
| `d[w][5]` | `(row,   col+9)` |
| `d[w][6]` | `(row+8, col+8)` |
| `d[w][7]` | `(row+8, col+9)` |

这是 wgmma `m64nNk16` 累加器 fragment 的固定摊法：先 2×2 的一小团，再在列上 +8 一团，行上 +8 对应下半。

**`IDX(i,j)` 做什么——拆开看**

```cpp
#define IDX(i, j) ((j + n_it*WGMMA_N)*M + ((i) + m_it*WGMMA_M))
```

调用是 `block_C[IDX(row, col)] = ...`，所以 `IDX` 返回的是 **相对 `block_C` 的偏移**（元素个数），不是全局下标。

**1）先忘掉 `m_it` / `n_it`（Kernel 2 里它们恒为 0）**

公式退化成和 `block_C` 同一套 column-major：

```text
IDX(i, j) = j * M + i
```

| 符号 | 含义 |
| --- | --- |
| `i` | tile 内的**行**（调用时传入 `row` 或 `row+8`） |
| `j` | tile 内的**列**（调用时传入 `col`、`col+1` 等） |
| `M` | 全局矩阵的行数 = column-major 下一整列的长度 |

为何偏移里还是乘 **`M`**，不是 `BM`？  
`block_C` 虽指向本 tile 左上角，但内存里仍是整张 `C` 的布局：同一列里相邻两行相差 1，**相邻两列**相差一整列 = `M` 个元素。tile 只是逻辑窗口，没有改成「按 64 列打包」的新数组。

例子：`IDX(3, 2)` → 偏移 `2*M + 3` → 相对 `block_C` 往右 2 列、再往下 3 行。

**2）再看完整式里的 `m_it` / `n_it`**

```text
IDX(i, j) = (j + n_it*WGMMA_N) * M + (i + m_it*WGMMA_M)
```

若将来 `BM > WGMMA_M` 或 `BN > WGMMA_N`，一个输出 tile 里要拼多块 wgmma 子块：

| 项 | 作用 |
| --- | --- |
| `i + m_it*WGMMA_M` | 子块在 tile 内再往下偏 `m_it` 个 `WGMMA_M` 行 |
| `j + n_it*WGMMA_N` | 子块在 tile 内再往右偏 `n_it` 个 `WGMMA_N` 列 |

Kernel 2：`BM=WGMMA_M=BN=WGMMA_N=64` → `m_it=n_it=0`，这两项为零，只剩 `j*M + i`。

**3）和全局坐标的关系（核对用）**

```text
block_C 对应全局 (r0, c0) = (num_block_m*BM, num_block_n*BN)
block_C[IDX(i,j)] 写入的全局位置：
  行 = r0 + i + m_it*WGMMA_M
  列 = c0 + j + n_it*WGMMA_N
```

**用一个具体线程走一遍（建立直觉）**

取 `tid=0`：`warp=0`，`lane=0` → `row=0`；`tid%4=0`。

| `w` | `col` | 写入的列（举例） |
| --- | --- | --- |
| 0 | 0 | 列 0,1 与 8,9（行 0 与 8） |
| 1 | 16 | 列 16,17 与 24,25 |
| 2 | 32 | 列 32,33 与 40,41 |
| 3 | 48 | 列 48,49 与 56,57 |

其它 `tid` 换不同的 `row` / `col` 偏置；128 线程合在一起铺满整个 `64×64` tile，每人写 4×8=32 个元素，合计 `128×32 = 64×64`。

**对照三层在「一般情况」vs「Kernel 2」**

```text
一般（BM、BN 可大于单次 wgmma）：
  m_it × n_it  —— 在输出 tile 里挑选哪一块 WGMMA_M×WGMMA_N 子块
  w            —— 子块内按 16 列一组吐寄存器

Kernel 2（BM=BN=WGMMA_*=64）：
  m_it、n_it 退化成空转
  只剩 w=0..3 把 d[4][8] 写完
```

Blog：不必死记每个 `(row,col)` 数字，抓住「**按 wgmma fragment 布局，把寄存器摊回 C tile**」即可；本仓库多两层循环只是为以后更大 tile 复用同一套写回代码。

**与 Hamza Kernel 7 store 的差异**

同结构的另一篇笔记（Hamza *Optimising GEMM on H100* Kernel 7）在写回时做了：

```text
C = alpha * d + beta * C_old   （并 __float2bfloat16）
```

本仓库 `matmul_2.cuh` 是：

```text
block_C[...] = d[w][...]   // 直接覆盖写，无 alpha/beta，无读改写旧 C
```

学映射时以本仓库为准；若要对齐 BLAS 风格 `C ← αAB+βC`，需在 store 里自行加缩放与读旧值（Hamza 写法），与 fragment 行列公式无关。

---

### 6. 和 blog 伪代码的对照总表

```text
Blog 伪代码（Pranjal Kernel 2）       本仓库 matmulKernel2
─────────────────────                ────────────────────────────
BM=BN=64, BK=16（示意）               BM=BN=BK=64
每轮 1 次 wgmma                      每轮 4 次 m64n64k16
TMA + barrier（单线程发）             同样，且 A/B 各一条 barrier
累加在寄存器 d                        d[WGMMA_N/16][8]
最后写 GMEM C                        同一套 row/col 映射（无 α/β）
```

本仓库相对 Pranjal blog 的主要工程化改动：

- **`BK=64` + 每轮 4×`k16` wgmma**：减少 TMA 次数，用多次 MMA 吃完一块更大的 SMEM tile  
- **A/B 各一条 `cuda::barrier`**：双缓冲式的完成跟踪（仍在同一 K 轮内串行 wait）  
- **`runKernel2` 缓存 tensor map**（`d_tma_map_*` + `_prev_m/n/k`）：教学向简化；有基址/尺寸限制，见 tutorial §7  

Hamza Kernel 7 ≈ 本仓库主路径；额外常见差异只有 **store 带 α/β**（见上）以及文中的性能数字 / 史前 WMMA 叙述（见 tutorial §1.1b）。

**一句话：**`matmulKernel2` = blog Kernel 2 的三件套（**TMA 加载 + barrier 同步 + wgmma 计算**）+ 寄存器写回；算法上仍是「按 K 累加输出 tile」，硬件接口替换了手写乘加与手写加载。