# 1. TMA and mbarrier for dummies

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[TMA and mbarrier for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md#tma-and-mbarrier-for-dummies)

这一节讲的是：**怎么用 TMA 把 A/B tile 从 global memory 拷进 shared memory，以及为什么必须用 `mbarrier` 做同步。** 核心不是 Tensor Core 计算，而是 Blackwell/Hopper 上异步拷贝的正确用法。

## 1.1 这一节讲了什么

### 1.1.1 TMA 是什么

TMA（Tensor Memory Accelerator）从 Hopper 开始存在。和 Ampere 的 `cp.async`（每线程最多 16 字节）不同，TMA 由 **1 个线程** 发出一整块 tile，不必每个线程各拷 16 字节，也几乎不占寄存器、不用自己算地址。tile 的大小受 `boxDim` 上限约束。

对应 PTX：

- `cp.async.bulk`：1D
- `cp.async.bulk.tensor`：1D–5D tile

作者的心智模型（mental model）是：TMA 像一台 **独立设备**，通过 [async proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/#async-proxy) 访问内存。CUDA core 读写 TMA 写过或将要读取的数据时，必须按[内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model)做同步。

### 1.1.2 Host 侧：先编码 Tensor Map

TMA 不在 kernel 里现场算地址，而是 host 用 `cuTensorMapEncodeTiled()` 提前编码一张 **Tensor Map**，再作为 `const __grid_constant__ CUtensorMap` 传进 kernel。

编码进去的是：

- `globalDim` / `globalStrides`：全局矩阵的形状和 stride
- `boxDim`：每次拷进 shared memory 的 tile 形状

运行时再提供 `tensorCoords`，用来选定这次要拷贝的那一块 tile。

文章里 A、B 都按 **K-major** 处理：A 是 `(M, K)`，B 是 `(N, K)`。这和 PyTorch `nn.Linear` 的 `Y = X @ W.T` 一致。维度顺序也和 PyTorch 相反：**第 0 维是最快变化维**（这里是 K）。

#### 1.1.2.1 “最快维” 与 K-major

**最快维**（fastest-changing / fastest-varying dimension）指：按内存地址 `0, 1, 2, ...` 依次前进时，**最先变化的那个轴**。它描述的是物理布局，不是数学上「第几个下标」。

以这篇里 K-major、行主序的 A `(M, K)` 为例，内存顺序是：

```
A[0,0], A[0,1], ..., A[0,K-1], A[1,0], A[1,1], ...
```

地址加 1，变化的是 K；要走到下一行，必须跳过一整行共 K 个元素。所以：

- **K 是最快维**：相邻地址上，K 下标加 1
- **M 是较慢维**：相邻行上，M 下标才加 1，stride = `K * sizeof(element)` 字节

同一个矩阵，两套 API 把「最快维」放在数组的不同位置：

| 约定 | 最快维放在哪 | A `(M,K)` 怎么写 |
|---|---|---|
| PyTorch / NumPy（C-contiguous） | **最后一个**下标 | shape `{M, K}`，K 在最后 |
| TMA / `cuTensorMapEncodeTiled` | **第 0 个**下标 | `globalDim = {K, M}`，K 在最前 |

作者说「维度顺序和 PyTorch 相反，第 0 维是最快变化维」，指的就是这件事。后文图上的横轴、`globalDim[0]`、`boxDim[0]`、`tensorCoords[0]` 都是这条最快维；纵轴和各数组的 `[1]` 是较慢维。对 A 来说，它们分别是 K 和 M。

`globalStrides` 只传 `rank-1` 个数，也是因为最快维的 stride 被规定成 **1 个元素**，不用再写。另外只传入较慢维：走到下一行要跳过多少字节。

写错最快维的典型后果：`globalDim` 写成 `{M, K}`，或运行时把 `tensorCoords` 的 `off_m` 和 `off_k` 对调。TMA 不会报错，只是按错误的轴去选取 tile，拷贝内容全错。

#### 1.1.2.2 cuTensorMapEncodeTiled

这张图在讲一件事：**Tensor Map 不是一张地址表，而是「整张矩阵 + 每次拷贝的 tile 大小」的说明书。** Host 先把矩阵尺寸和 tile 尺寸写进 map；kernel 运行时只告诉 TMA 这次 tile 的起点。

![Tensormap](https://gau-nernst.github.io/tcgen05/tensormap.svg)

##### 图在画什么

左边大方框是整块 **global memory**（整张 A 或 B）。里面那块蓝条矩形是这次要拷的 **tile**。箭头指向右边的 **shared memory**：TMA 把这块 tile 原样拷过去。

图上 6 个量分成两类：

| 量 | 图上位置 | 何时填 | 含义 |
|---|---|---|---|
| `globalDim[0]` | 大方框底边 | Host 编码 | 整张矩阵沿最快维的长度 |
| `globalDim[1]` | 大方框左边 | Host 编码 | 整张矩阵沿较慢维的长度 |
| `globalStrides[0]` | 左上角弯箭头 | Host 编码 | 走到下一行要跳多少 **字节** |
| `boxDim[0]` | 蓝块宽度 | Host 编码 | 每次拷贝沿最快维的长度 |
| `boxDim[1]` | 蓝块高度 | Host 编码 | 每次拷贝沿较慢维的长度 |
| `tensorCoords[0/1]` | 指向蓝块左上角的两条线 | **运行时** | 这次 tile 的起点 |

作者图注写得很清楚：`globalDim`、`globalStrides`、`boxDim` 编进 Tensor Map；`tensorCoords` 留给 `cp.async.bulk.tensor` 选 tile。

##### 和代码怎么对上

函数签名如下：

```cpp
void init_2D_tmap(
  CUtensorMap *tmap,
  const nv_bfloat16 *ptr,
  uint64_t global_height, uint64_t global_width,
  uint32_t shared_height, uint32_t shared_width
);
```

对 A 的调用是：

```cpp
init_2D_tmap(&A_tmap, A_ptr, M, K, BLOCK_M, BLOCK_K);
```

也就是 `global_height=M`，`global_width=K`，`shared_height=BLOCK_M`，`shared_width=BLOCK_K`。

```163:171:markdowns/blog/tcgen05_for_dummies.md
  uint64_t globalDim[rank] = {global_width, global_height};

  // global strides are in bytes.
  // additionally, the 1st dim is assumed to have stride of 1-element width.
  uint64_t globalStrides[rank-1] = {global_width * sizeof(nv_bfloat16)};

  // shape in shared memory
  uint32_t boxDim[rank]         = {shared_width, shared_height};
  uint32_t elementStrides[rank] = {1, 1};
```

代入后：

```
globalDim     = {K, M}                          // 图：底边 K，左边 M
globalStrides = {K * sizeof(bf16)}              // 图：弯箭头，下一行跳 K 个 bf16
boxDim        = {BLOCK_K, BLOCK_M}              // 图：蓝块的宽 × 高
```

维度顺序和 PyTorch 相反：**下标 0 是最快变化维**。A 是 K-major，所以：

- 图的横轴和各数组的 `[0]` = K，一行里的相邻元素
- 图的纵轴和各数组的 `[1]` = M，下一行

`globalStrides` 只传 `rank-1` 个，因为第 0 维 stride 固定是 1 个元素。图上那个弯箭头只标 `globalStrides[0]`，表示「到下一行跳多少字节」。

`elementStrides = {1,1}` 这张图没有画。它是遍历 box 时每个维度跳几个元素：`{1,1}` 表示沿两个轴都逐个元素拷贝，不隔着取。shared memory 的目的地按 `boxDim` 连续堆放，这是 TMA 的默认行为，不是这个字段在描述 shared memory 的布局。**Tensor Map 不写 shared memory 的 stride。**

##### 运行时只补坐标

Host 编码结束后，TMA 已经知道：整张矩阵多大、一行多长、每次拷多大。还缺的是这次从哪里开始拷。

kernel 里：

```cpp
// 定义
__device__ inline
void tma_2d_gmem2smem(int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
              :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
}
```

```cpp
// 调用
tma_2d_gmem2smem(A_smem, &A_tmap, off_k, off_m, mbar_addr);
```

对应图上的：

```
tensorCoords[0] = off_k   // 沿 K，蓝块左上角的横坐标
tensorCoords[1] = off_m   // 沿 M，蓝块左上角的纵坐标
```

主循环每次 `iter_k++`，只改 `off_k = iter_k * BLOCK_K`，tile 沿 K 方向平移一格。`off_m` 由 `blockIdx.y` 决定，整个 kernel 执行期间不变。图里那两条指向蓝块左上角的线，就是这两个运行时坐标。

##### 这张图真正要记住的

1. **TMA 不在 kernel 里算地址。** Host 把整张矩阵的尺寸和每次拷贝的 tile 大小编码好；device 只给出左上角 `(x, y)`。
2. **`[0]` 永远是最快维。** 对这篇的 A/B，`[0]=K`，`[1]=M`（或 N）。写成 `{M,K}` 会拷错。
3. **stride 用字节，且只描述 global memory。** `globalStrides[0] = K * sizeof(bf16)`。shared memory 一侧按 `boxDim` 连续写入。
4. **每次拷贝的形状是 `boxDim`，不是整张矩阵。** 大框是 `globalDim`，蓝块是 `boxDim`，蓝块位置是 `tensorCoords`。

用 A 的数字代入：整张矩阵是 `M×K`，每次拷贝的 tile 是 `BLOCK_M×BLOCK_K`，第 `iter_k` 次把 tile 的起点放在 `(off_k, off_m)`，整块拷进 shared memory。B 同理，只是较慢维从 `M` 换成 `N`。

### 1.1.3 Device 侧：1 个线程发 TMA

主循环沿 K 维迭代。每个 tile：

1. `tid == 0` 发两次 `cp.async.bulk.tensor.2d`：一次拷 A tile，一次拷 B tile
2. 同一线程再执行 **一次** `mbarrier.arrive.expect_tx`。字节数是 A tile 加 B tile，两条 TMA 共用这一个 barrier，不必各登记一次
3. 全部线程调用 `mbarrier_wait`，等拷贝完成后再做 `tcgen05.mma`

文章用 `tid == 0` 讲这套协议。仓库里的 [matmul_v1.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v1.cu) 已经改成 `warp_id == 0 && elect_sync()`：在 warp 0 里选出 1 个 lane 来发 TMA 和做 `init`。选出线程的方式不同，arrive 的次数仍然是 1。

TMA 的目标 shared memory 地址要用 `__cvta_generic_to_shared` 转换，并且 shared memory 必须对齐。

### 1.1.4 `mbarrier` 为什么必要

`mbarrier` 是 shared memory 里的 64-bit 不透明对象，用来同步 TMA。它同时跟踪两个计数：

- **pending arrival**：还差几次 arrive。`init` 写入的是期望次数 expected arrival。发出 TMA 并执行 arrive 的那个线程是 producer，文章里是 `tid == 0`。只有 1 个线程会 arrive，所以 `init(..., 1)` 之后 pending arrival 从 1 开始，每 arrive 一次减 1。
- **tx-count**：还差多少字节没有拷完。`expect_tx` 把字节数加上去。TMA 拷完时，指令里的 `complete_tx` 把字节数减下去。`arrive` 不改 tx-count。

当前 phase 完成的条件是 pending arrival == 0，并且 tx-count == 0。完成后硬件进入下一 phase：pending arrival **恢复成 `init` 时的期望值**（这里是 1），tx-count 回到 0。不用再次调用 `mbarrier.init`。

pending arrival 如果在 phase 结束时变成 0 并保持 0，下一 phase 会在任何人 arrive 之前就完成。所以这里恢复的是期望值 1，不是把 arrival 清成 0。

等待时不用数 0、1、2、3，只用 **phase parity（0/1）**。硬件在 phase 完成时翻转这一位。软件在每次等待返回之后执行 `phase ^= 1`，跟上硬件。

初始化顺序也重要：

```cpp
// tid==0: mbarrier.init + fence.mbarrier_init  // 让 async proxy 看见刚初始化的 mbarrier
__syncthreads();                                // 让 CTA 内所有线程看见刚初始化的 mbarrier
```

`mbarrier_wait()` 的本质是一段 PTX 自旋：反复执行 `mbarrier.try_wait.parity`，谓词为真时才跳出循环。

`__syncthreads()` 等的是 CTA 里每个线程都到达同步点。`mbarrier` 数的是 arrive 的次数，`init` 把这个次数设成期望值。消费者只调用 `wait`，不必再 `arrive`。

#### 1.1.4.1 phase 和 phase parity

**Phase** 是同一份 `mbarrier` 的第几轮同步。`mbarrier` 对象只有一个，K 循环里却要同步很多次；每一轮「producer arrive + TMA 拷完 → consumer 才能读」就是一个 phase。

一轮结束的条件仍是 pending arrival 和 tx-count 都到 0。硬件然后进入下一 phase，并把 pending arrival 恢复成 `init` 时的期望值，tx-count 回到 0。不必再次调用 `mbarrier.init`。

```
iter_k=0:  发 TMA → arrive/expect_tx → wait  →  phase 0 完成
iter_k=1:  发 TMA → arrive/expect_tx → wait  →  phase 1 完成
iter_k=2:  ...                                →  phase 2 完成
```

硬件不保存 `0, 1, 2, 3, ...` 这种完整编号，只留 1 bit：当前是偶数轮还是奇数轮。这个 bit 叫 **phase parity**（奇偶）。

```
phase:   0, 1, 2, 3, 4, 5, ...
parity:  0, 1, 0, 1, 0, 1, ...
```

parity 就是 phase 编号的 0/1。phase 0、2、4 的 parity 是 0，phase 1、3、5 的 parity 是 1。`mbarrier.try_wait.parity` 等待的是这个 0/1 对应的那一轮是否已经完成，不是完整的轮次编号。

```cpp
int phase = 0;                       // 第一次等待偶数轮
for (...) {
    // tid==0 发 TMA + arrive.expect_tx
    mbarrier_wait(mbar_addr, phase); // 等待当前这个 parity 完成
    phase ^= 1;                      // 下次等待相反的 parity
}
```

`phase ^= 1` 让软件保存的 0/1 和硬件已经翻转的 parity 保持一致。翻转错一次，有两种不同的结果：

- 忘记翻转，或者 `wait` 成功之后又多翻转一次（`0 → 1 → 0`）：下一轮仍去 `wait(0)`。parity 0 已经完成，`try_wait` 立刻成功，线程读到还没拷完的 shared memory。
- 在第一次 `wait` 之前就多翻转一次，例如一开始就 `wait(1)`：当前 phase 还是 0，这个线程在等 1。发出下一轮 TMA 的线程如果也停在同一次等待上，两边都不再前进，结果是死锁。

消费者线程不检查 pending arrival 还剩多少、tx-count 还剩多少，只检查自己等待的那个 parity 是否已经完成。

### 1.1.5 这一节真正想留下的结论

发出 TMA 指令本身很简单，难的是 **和 TMA 正确完成同步**：

1. Host 编码 Tensor Map
2. 1 个线程发出 `cp.async.bulk.tensor`
3. 用 `mbarrier` 的 arrive、expect_tx、wait 和 phase 翻转，等待拷贝完成

这一节停在「数据已经安全到达 shared memory」，`tcgen05.mma` 留给后面。

## 1.2 学习这一节要记什么

**不用背 PTX 指令的完整字符串。** 要记住的是同步协议、布局约定和 `mbarrier` 状态机。PTX 可以包成几个 wrapper 函数；具体拼写去 [PTX doc](https://docs.nvidia.com/cuda/parallel-thread-execution/) 里搜索即可。

作者后文也是这样做的：`tma_2d_gmem2smem()`、`mbarrier_wait()`、`tcgen05_mma_f16()` 各包一层，主循环里只留下同步逻辑。CUTLASS 和 DeepGEMM 同样如此。写高性能 kernel 时，真正容易出错的是 **同步顺序写错、layout 对不上、phase 没有正确翻转**，不是某条指令少写了 `.shared::cta`。

### 1.2.1 TMA 是另一台设备

TMA 通过 async proxy 工作，不是普通的 CUDA core load。所以：

- 1 个线程就能发出一整块 tile 的拷贝。tile 仍有 `boxDim` 的上限
- 发出指令 **不等于** shared memory 里已经有数据
- 读取 TMA 写入的 shared memory 之前，必须先等待 `mbarrier`
- 不能用 `__syncthreads()` 代替等待 TMA

这是后面 pipeline、warp specialization 的前提。

### 1.2.2 Tensor Map 的编码约定

记住谁在什么时候填写哪些字段，比背 `cuTensorMapEncodeTiled` 的参数表更有用：

| 谁填 | 填什么 |
|---|---|
| Host 编码进 map | `globalDim`、`globalStrides`、`boxDim` |
| Kernel 运行时给出 | `tensorCoords`：这次拷哪一块 |

再记住 3 条容易写错的约定：

1. **第 0 维是最快变化维**，和 PyTorch 习惯相反。K-major 的 A `(M,K)` 编码成 `{K, M}`。
2. `globalStrides` 用 **字节**；第 0 维 stride 隐含是 1 个元素，不用传。
3. shared memory 目的地按 `boxDim` 连续存放，map 里 **不写 shared memory 的 stride**。

这三条决定后文能不能从 2D TMA 走到 3D TMA 和 swizzle。坐标给反、stride 误写成元素个数而不是字节数，是最常见的、不会立刻报错的错误。

### 1.2.3 `mbarrier` 状态机（这一节的核心）

把它当成两个计数器，不要当成普通 barrier：

```
init(expected_arrival = 1)
        │  pending arrival 设成 1，tx-count 是 0
        ▼
arrive                  pending arrival 减 1
expect_tx(A 的字节 + B 的字节)
                        tx-count 加上这些字节
TMA 的 complete_tx      tx-count 减去已经拷完的字节
        │
        ▼
pending arrival == 0 且 tx-count == 0
        │
        ▼
当前 phase 完成，硬件把 parity 翻到下一轮
pending arrival 恢复成 1，tx-count 回到 0
        │
        ▼
wait(parity)            只查看这一轮是否已经完成
wait 返回后，软件执行 phase ^= 1
```

对 TMA 这条路径，相关数值可以固定下来：

- 只有 1 个线程发 TMA 并 arrive → `init` 的 expected arrival = **1**。运行中减的是 pending arrival
- 两次 TMA 只做 **一次** `expect_tx`，字节数 = **A tile + B tile**
- TMA 指令自带 `mbarrier::complete_tx::bytes`，拷完会减少 tx-count。`expect_tx` 只增加，不减少
- 硬件在两个计数都到 0 时翻转 parity。`wait` 只读这个 0/1；`phase ^= 1` 是软件在 `wait` 返回之后跟上硬件

漏写 `expect_tx`、字节数与实际拷贝量不一致、phase 没有翻转，都会导致线程一直等待，或读到旧数据。

### 1.2.4 最小同步顺序

不用背指令字符串，但这个顺序要能按步骤写出来：

```
tid==0:  mbarrier.init(1)
         fence.mbarrier_init          // async proxy 能看见刚初始化的 mbarrier
__syncthreads()                       // CTA 内其他线程能看见刚初始化的 mbarrier

phase = 0
loop K:
    tid==0:
        cp.async.bulk.tensor  A, B
        mbarrier.arrive.expect_tx(bytes)
    mbarrier_wait(phase)              // acquire：返回之后才能访问 shared memory
    phase ^= 1
    // 这里才能发出 tcgen05.mma，或执行 ld.shared
```

再加一条可见性规则：

- `fence.mbarrier_init`：让 **TMA / async proxy** 看见刚初始化的 `mbarrier`
- `__syncthreads()`：让 **CTA 里其他线程** 看见刚初始化的 `mbarrier`
- 两者职责不同，不能互相替代

下一节的 acquire-release 可以压成一句话：`arrive.expect_tx` 是 release，`try_wait` 是 acquire。`wait` 返回之后，这次 TMA 写入 shared memory 的数据，对后续 MMA 可见。

### 1.2.5 地址转换和发起约束

这几条是硬约束，写错会直接导致非法访问，或得到错误结果且不报错：

- 把 shared memory 地址交给 TMA 或 `mbarrier` 之前，先用 `__cvta_generic_to_shared` 转换
- TMA 目的地必须对齐（文章使用 `__align__(1024)`）
- Tensor Map 用 `const __grid_constant__ CUtensorMap` 传进 kernel
- 只有 1 个线程发出 TMA，不是 CTA 里每个线程各发一次

## 1.3 PTX 不用背，做成 wrapper 即可

| 指令 | 作用 | 怎么对待 |
|---|---|---|
| `cp.async.bulk.tensor.2d...complete_tx` | 发出 TMA | 包成 `tma_gmem2smem(dst, tmap, x, y, mbar)` |
| `mbarrier.init` | 写入 expected arrival。pending arrival 从该值开始减 | 包成 `mbarrier_init(addr, count)` |
| `fence.mbarrier_init` | 让 async proxy 看见刚初始化的 `mbarrier` | 跟在 init 后面，一起封装 |
| `mbarrier.arrive.expect_tx.release` | arrive，并登记期望字节数 | 包成 `mbarrier_arrive_expect_tx(addr, bytes)` |
| `mbarrier.try_wait.parity.acquire` | 自旋等待当前 phase 完成 | 直接抄 CUTLASS 的 wait loop |
| `cuTensorMapEncodeTiled` | host 编码 Tensor Map | 包成 `init_2D_tmap` / `init_3D_tmap` |

PTX 修饰符（`.cta`、`.shared::cta`、`.release`、`.acquire`）第一次从参考实现抄对即可。默认语义通常已经正确；作者写成显式修饰符，是为了提醒 acquire-release，不是要默写整条指令。

## 1.4 学这一节的正确方式

不要先通读 PTX 手册。按这个顺序练习：

1. 按 1.3 的表做成 helper：TMA、`mbarrier_init`（`fence.mbarrier_init` 跟在后面）、`expect_tx`、`wait`，以及 host 侧的 Tensor Map 编码。
2. 写一个 **只拷贝、不计算** 的 kernel：TMA 把 tile 拷进 shared memory，再从 shared memory 写回 global memory，和 CPU 参考结果比较。
3. 故意弄错 3 件事，观察现象：`expect_tx` 字节算错、`phase` 不翻转、去掉 `fence.mbarrier_init`。
4. 确认拷贝正确后，再接下文的 `tcgen05.mma`。

如果 TMA 拷贝是对的，后面 MMA 算错，至少可以确定问题不在拷贝。如果 TMA 拷贝就是错的，MMA 对错都无法判断。

## 1.5 和「高性能」的关系

这一节还不涉及高性能。它只保证 **异步拷贝是正确的**。原文后面达到 CuBLAS 的 98%，来自 128B swizzle、pipeline、warp specialization、2-SM MMA、persistent kernel。那些优化都建立在这套同步之上。第 5 篇的 pipeline 是 N 个 TMA barrier 加 1 个 MMA barrier，同时进行的是 N−1 次 load。如果这一节的同步顺序不熟，后面增加 stage 只会多出几种死锁。

一句话：**记状态机和编码约定，不记指令拼写；把 PTX 封装成函数，把 `mbarrier` 当成必须正确使用的同步原语。**
