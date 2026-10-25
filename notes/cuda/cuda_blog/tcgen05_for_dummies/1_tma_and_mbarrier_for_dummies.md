# 1. TMA and mbarrier for dummies

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[TMA and mbarrier for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md#tma-and-mbarrier-for-dummies)

这一节讲的是：**怎么用 TMA 把 A/B tile 从 global memory 拷进 shared memory，以及为什么必须用 `mbarrier` 做同步。** 核心不是 Tensor Core 计算，而是 Blackwell/Hopper 上异步拷贝的正确用法。

## 1.1 这一节讲了什么

### 1.1.1 TMA 是什么

TMA（Tensor Memory Accelerator）从 Hopper 开始存在。和 Ampere 的 `cp.async`（每线程最多 16 字节）不同，TMA 由 **1 个线程** 发出一整块 tile，不必每个线程各拷 16 字节，也几乎不占寄存器、不用自己算地址。一次发出的仍是有大小上限的一块，不是整张矩阵。这块有多宽、多高，在下一小节编码 Tensor Map 时规定。

对应 PTX：

- `cp.async.bulk`：1D
- `cp.async.bulk.tensor`：1D–5D tile

作者的心智模型（mental model）是：TMA 像一台 **独立设备**，通过 [async proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/#async-proxy) 访问内存。CUDA core 读写 TMA 写过的或将要读取的数据时，必须按[内存一致性模型](https://docs.nvidia.com/cuda/parallel-thread-execution/#memory-consistency-model)做同步。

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

```cpp
  // 163:171:markdowns/blog/tcgen05_for_dummies.md
  uint64_t globalDim[rank] = {global_width, global_height};

  // global strides are in bytes.
  // additionally, the 1st dim is assumed to have stride of 1-element width.
  uint64_t globalStrides[rank-1] = {global_width * sizeof(nv_bfloat16)};

  // shape in shared memory
  uint32_t boxDim[rank]         = {shared_width, shared_height};
  uint32_t elementStrides[rank] = {1, 1};
```

代入后：

```cpp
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

Host 编码结束后，TMA 已经知道三件事：整张矩阵有多大、一行有多长、每次拷贝的 tile 有多大。还缺这次拷贝的起点，也就是从矩阵的哪一列、哪一行开始。

kernel 里：

```cpp
// 定义
__device__ inline
void tma_2d_gmem2smem(int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
              :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(mbar_addr) : "memory");
}
```

这是一层包装。真正发出的指令是 `cp.async.bulk.tensor.2d`：把 global memory 里的一块 2D tile 拷进 shared memory。`asm volatile` 后面的字符串是 PTX，`::` 后面把 C++ 参数对上 `%0` 到 `%4`。

五个参数按出现顺序是：

| 占位 | C++ 参数 | 作用 |
|---|---|---|
| `%0` | `dst` | 目的地。shared memory 地址，用 32 位寄存器传递（`"r"`） |
| `%1` | `tmap_ptr` | 指向那张 Tensor Map 的指针，64 位（`"l"`） |
| `%2`、`%3` | `x`、`y` | 这次 tile 的起点。花括号 `{%2, %3}` 表示它们是一组坐标 |
| `%4` | `mbar_addr` | 这份拷贝完成后要去减字节数的那个 `mbarrier` |

指令名上的几段修饰符：

- `.shared::cta.global`：从 global memory 拷到本 CTA 的 shared memory。
- `.mbarrier::complete_tx::bytes`：拷完之后，按实际字节数减少 `%4` 那个 mbarrier 的 tx-count。这里只发拷贝，不在这条指令里做 `arrive`。

末尾的 `"memory"` 告诉编译器：这条指令会改内存，不要把它和前后的读写重排到一起。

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

### 1.1.4 发完 TMA，数据还没到

`tid == 0` 执行完 `cp.async.bulk.tensor` 时，函数已经返回，shared memory 里的 tile 多半还没写完。TMA 在另一条执行通道上搬数据。后面的 `tcgen05.mma` 如果立刻去读这块 shared memory，读到的是上一块 tile 留下的内容。

`__syncthreads()` 等的是线程，不是这次拷贝。CTA 里每个线程都要执行到这一行，全部执行到了，屏障才放开。放开之后，这些线程在这一行之前自己做的读写，彼此可以看见。

发出 TMA 的线程在走到这里之前，只是把拷贝请求交给了 TMA 硬件。`cp.async.bulk.tensor` 提交完就返回，这个线程接着往下执行，可以和别的线程一起到达 `__syncthreads()`。往 shared memory 里写字节的是 TMA 硬件，它不执行这个线程的下一条指令，也不会停在 `__syncthreads()` 这一行。所以全体线程都到齐时，tile 可能还在写。

`mbarrier` 就是专门等这件事的对象。它放在 shared memory 里，占 8 字节，8 字节对齐。内部位域以后可能改，程序只通过 `mbarrier.*` 指令访问它，不能自己拆这 64 位。
同一份对象要反复用。硬件把每一次同步叫一个 **phase**，从 0 开始编号。每个 phase 记两个数：还差几次 arrive（pending arrival），以及还差多少字节没拷完（tx-count）。两个数都变成 0，这个 phase 就结束，硬件自动进入下一个 phase，不用再调用 `mbarrier.init`。下面的表是 phase 0，也就是博客草图里的那一次 TMA 等待：A、B 两条拷贝算在同一个 phase 里。`matmul_v1.cu` 的一次 K 循环还要再等一次 MMA，那是下一个 phase，见 1.1.4.4。

#### 1.1.4.1 一个 phase 里的两个数

当前 phase 同时记两个数：

- **pending arrival**：这个 phase 还差几次 arrive。`init` 把这个数写成调用时传入的次数，这里是 1，因为只有发出 TMA 的那一个线程会 arrive。其余线程只等待，不 arrive，所以这个数不是 CTA 的线程数。
- **tx-count**：这个 phase 还差多少字节没有拷完。单位就是这次异步拷贝使用的单位；带 `complete_tx::bytes` 的 TMA 用的是字节。`init` 把它写成 0。

`init` 还会另外记下一个 **期望次数**，留给下一 phase 用。这里同样是 1。当前 phase 往下减的是 pending arrival；期望次数在这个 phase 里不动。

用 [matmul_v1b](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v1.cu) 的尺寸走一遍。`BLOCK_M = 128`，`BLOCK_N = 256`，`BLOCK_K = 256`，元素是 bf16（2 字节）：

- A tile：`128 × 256 × 2 = 65536` 字节
- B tile：`256 × 256 × 2 = 131072` 字节
- 这个 phase 合计 `196608` 字节，代码里的 `cp_size`

v1b 在这个 phase 里发两条 TMA，一条 A、一条 B，然后 **一次** `mbarrier.arrive.expect_tx`。两条拷贝写在指令里的是同一个 `mbar_addr`，所以各自完成时都会来减这个对象的 tx-count。`expect_tx` 只需要把合计字节加进去一次。

| 发生了什么 | pending arrival | tx-count |
|---|---|---|
| `init(1)` 之后，phase 0 开始 | 1 | 0 |
| 发出两条 TMA。拷贝还在进行 | 1 | 0 |
| `arrive.expect_tx(196608)`：arrive 减 1，同时加上合计字节 | 0 | 196608 |
| A 拷完，`complete_tx` 减掉 65536 | 0 | 131072 |
| B 拷完，`complete_tx` 减掉 131072 | 0 | 0 |

两个数都变成 0 的那一刻，phase 0 完成。少一个都不算完：只有 arrive、字节还没减完，线程继续等；字节已经减完、还没有人 arrive，也继续等。

发出拷贝和 `expect_tx` 谁先被硬件记账都可以。上面的表是 `expect_tx` 先到的情况。若某条拷贝先完成，`complete_tx` 会把 tx-count 减成负数；随后 `expect_tx` 加上同一批字节，两个操作在 0 处会合。PTX 允许 tx-count 为负，范围是 −(2^20 − 1) 到 2^20 − 1。所以代码可以先发 TMA，再登记字节数。

v1a 的 2D 路径把同一块 A、B 拆成很多条宽度为 8 的拷贝，`complete_tx` 会减很多次。减掉的总和仍是 `196608`，`expect_tx` 仍然只调用一次，参数仍是这个总和。barrier 不记录「发了几条指令」，只核对字节加起来是否回到 0，以及 arrive 是否到齐。

#### 1.1.4.2 这个 phase 结束以后

phase 完成时，硬件做两件事：进入下一个 phase，并把 pending arrival **重新写成期望次数**。这里期望次数一直是 1，所以下一 phase 开始时 pending arrival 又是 1，tx-count 则停在刚才已经变成 0 的那个值上，等下一次 `expect_tx` 再往上加。

期望次数必须是 1 这种「还需要有人 arrive」的数。phase 完成的条件包含 pending arrival == 0。若结束时把它留在 0，下一 phase 在任何人 arrive 之前就已经满足这一半条件。

整个 K 循环都不再调用 `init`。`mbarrier.init` 只能用在一块还不是 mbarrier 的 shared memory 上；对一块已经初始化好的对象再 `init`，PTX 定义为未定义行为。

#### 1.1.4.3 等待的线程只问 0 或 1

其他线程不读 pending arrival，也不读 tx-count。它们调用 `mbarrier.try_wait.parity`，参数是 **phase parity**：phase 编号的奇偶，偶数轮是 0，奇数轮是 1。

```
phase:   0, 1, 2, 3, 4, 5, ...
parity:  0, 1, 0, 1, 0, 1, ...
```

这条指令只能问两轮里的一轮：当前还没完成的 phase，或者刚刚完成的上一轮。问当前这一轮，返回值是假，线程继续等；问刚刚完成的那一轮，返回值是真。再往前的轮次不在这条指令的有效范围内。下一 phase 执行 arrive 之前，至少要有一次 `try_wait` 或 `test_wait` 已经对当前 phase 返回真。循环里先 `wait`、下一次迭代再 arrive，就是在满足这件事。

`try_wait` 和 `test_wait` 都是「看一眼」。`test_wait` 看完立刻返回。`try_wait` 在这一轮还没完成时可以先把线程挂起，完成后再回来；后面那个立即数是挂起时间的提示，可以不写。仓库里的 `mbarrier_wait` 用 `try_wait` 包成一个循环，返回值变成真才离开：

```cpp
// common.h，来自 CUTLASS 的 wait 循环
void mbarrier_wait(int mbar_addr, int phase) {
  uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra.uni DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}"
    :: "r"(mbar_addr), "r"(phase), "r"(ticks)
  );
}
```

`P1` 是一条 0/1 判断。为 1 就跳到 `DONE`，否则回到 `LAB_WAIT` 再问一次。`.acquire` 表示：这次返回真以后，本线程随后去读 shared memory，能看见这一轮 TMA 写下的数据。

软件自己保存这个 0/1，初值是 0，因为 `init` 把当前 phase 设成 0。每次 `wait` 返回之后执行 `phase ^= 1`，下一次就去问新的当前 phase。PTX 手册里的例子用 `循环次数 & 1`，和反复异或是同一件事。

```cpp
int phase = 0;
for (int iter_k = 0; iter_k < K / BLOCK_K; iter_k++) {
    // 发出 TMA 的线程：两条拷贝 + arrive.expect_tx(cp_size)
    mbarrier_wait(mbar_addr, phase);  // 全体线程，包括发出 TMA 的那个
    phase ^= 1;
    // 这里才能读这块 shared memory
}
```

`phase ^= 1` 是在跟上硬件。跟丢一次，问到的就不再是当前这轮：

- 这一轮已经等完，却忘了翻转，下一次仍去 `wait(0)`。此时 0 是刚刚完成的上一轮，`try_wait` 马上返回真。线程以为新的拷贝也结束了，实际读到的 shared memory 还是旧的，或者新的拷贝只写了一部分。
- 第一次等待之前就多翻转一次，一开始就 `wait(1)`，而发出 TMA 的线程也停在同一次等待里。phase 0 可以完成，但大家等的是 phase 1。phase 1 的 arrive 要等这次 `wait` 返回以后才会发出，于是谁也不再往前走。

#### 1.1.4.4 初始化和 v1 里的第二次等待

对象要先被两个使用者看见，顺序是：

```cpp
if (tid == 0) {                              // v1 里是 warp_id == 0 && elect_sync()
    mbarrier.init.shared::cta.b64 [mbar_addr], 1;
    fence.mbarrier_init.release.cluster;     // TMA 那条执行通道能看见这份对象
}
__syncthreads();                             // CTA 里其余线程能看见这份对象
```

`fence.mbarrier_init` 的对象是 TMA。后面的 `complete_tx` 要写这份 mbarrier；TMA 若还没看见 `init`，后续行为没有定义。`__syncthreads()` 的对象是同一个 CTA 里接下来要 `wait` 的线程。两条都要留。

[matmul_v1.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v1.cu) 比博客里的草图多等一次。同一次 K 循环里，等完 TMA 之后会发 `tcgen05.mma`，再用 `tcgen05.commit` 对 **同一个** mbarrier 做一次 arrive，然后第二次 `mbarrier_wait`。所以一次 K 迭代用掉两个 phase：第一次等待是 TMA（第一轮循环里 parity 是 0），第二次等待是 MMA（parity 是 1）。下一次 K 迭代的 TMA 才回到 parity 0。MMA 那次只有 arrive，没有新的 `expect_tx`；`commit` 何时把 pending arrival 减 1，留到后面 MMA 那一节。这里要先记住的是：翻转跟的是「每一次等待」，不是「每一次 K 迭代」。

### 1.1.5 这一节真正想留下的结论

发出 TMA 指令本身很简单，难的是 **和 TMA 正确完成同步**：

1. Host 编码 Tensor Map
2. 1 个线程发出 `cp.async.bulk.tensor`
3. 用 `mbarrier` 的 arrive、expect_tx、wait 和 phase 翻转，等待拷贝完成

这一节停在「数据已经安全到达 shared memory」，`tcgen05.mma` 留给后面。

## 1.2 学习这一节要记什么

**不用背 PTX 指令的完整字符串。** 要记住的是同步协议、布局约定和 `mbarrier` 状态机。PTX 可以封装为几个 wrapper 函数；具体拼写去 [PTX doc](https://docs.nvidia.com/cuda/parallel-thread-execution/) 里搜索即可。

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
                        拷贝也可以早于 expect_tx 记账，那时 tx-count 先变成负数，再被加回 0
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

下一节的 acquire-release 可以压缩成一句话：`arrive.expect_tx` 是 release，`try_wait` 是 acquire。`wait` 返回之后，这次 TMA 写入 shared memory 的数据，对后续 MMA 可见。

### 1.2.5 地址转换和发起约束

这几条是硬约束，写错会直接导致非法访问，或得到错误结果且不报错：

- 把 shared memory 地址交给 TMA 或 `mbarrier` 之前，先用 `__cvta_generic_to_shared` 转换
- TMA 目的地必须对齐（文章使用 `__align__(1024)`）
- Tensor Map 用 `const __grid_constant__ CUtensorMap` 传进 kernel
- 只有 1 个线程发出 TMA，不是 CTA 里每个线程各发一次

## 1.3 PTX 不用背，做成 wrapper 即可

| 指令 | 作用 | 怎么对待 |
|---|---|---|
| `cp.async.bulk.tensor.2d...complete_tx` | 发出 TMA | 封装为 `tma_gmem2smem(dst, tmap, x, y, mbar)` |
| `mbarrier.init` | 写入 expected arrival。pending arrival 从该值开始减 | 封装为 `mbarrier_init(addr, count)` |
| `fence.mbarrier_init` | 让 async proxy 看见刚初始化的 `mbarrier` | 跟在 init 后面，一起封装 |
| `mbarrier.arrive.expect_tx.release` | arrive，并登记期望字节数 | 封装为 `mbarrier_arrive_expect_tx(addr, bytes)` |
| `mbarrier.try_wait.parity.acquire` | 自旋等待当前 phase 完成 | 直接抄 CUTLASS 的 wait loop |
| `cuTensorMapEncodeTiled` | host 编码 Tensor Map | 封装为 `init_2D_tmap` / `init_3D_tmap` |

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
