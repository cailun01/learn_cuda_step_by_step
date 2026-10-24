# 8. Persistent kernel

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Persistent kernel (with static scheduling)](../../../../markdowns/blog/tcgen05_for_dummies.md#persistent-kernel-with-static-scheduling)
>
> 代码：[matmul_v6.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v6.cu)

v5 的成绩是 1302.29 TFLOPS，约是 CuBLAS 的 86%。`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 仍是 128、256、64，`CTA_GROUP = 2`，`NUM_STAGES = 7`。v5 里一个 block 算完一块输出就退出。这一节改成 persistent kernel：一个 block 在退出前连续计算多块输出，整个 grid 只启动 148 个 block。v6 的成绩是 1475.93 TFLOPS，约是 CuBLAS 的 98%。

## 8.1 v5 的时间用在哪里

前面几版没有用 profiler 定位时间用在哪里。作者用的机器是 Modal 上的 B200，不能使用 Nsight Compute（ncu）。作者改成在 kernel 内部计时：读时钟寄存器，记下每段工作的起止时间。主机把这些记录导出成浏览器可以打开的跟踪文件（Chrome trace），用 [Perfetto](https://ui.perfetto.dev/) 查看。用法在 [profiler.h](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/profiler.h)、[matmul_v5.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v5.cu) 和 [main.py 第 45 行](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/main.py#L45)。

![Profile v5](https://gau-nernst.github.io/tcgen05/profile_v5.png)

*Intra-kernel profile of kernel v5. Source: [trace_v5.json.gz](https://github.com/gau-nernst/learn-cuda/raw/3b90ac9b/02e_matmul_sm100/trace_v5.json.gz).*

图上有两段 Tensor Core 空闲的时间：每个新 block 开头的初始化，以及算完之后的 epilogue。epilogue 是把结果写出的那段代码：从 Tensor memory 读进寄存器，把 FP32 转成 BF16，再写入 global memory。这两段时间里没有发出 MMA，Tensor Core 空闲。

## 8.2 148 个 block，每个计算多块输出

v5 启动的 block 个数是 `(M / 128) * (N / 256)`。这个个数就是 grid 的大小。`M = N = 4096` 时，grid 是 `32 * 16 = 512`，每一块输出对应一个 block。每个 block 都要做一次 mbarrier 初始化和 `tcgen05.alloc`，算完一块就执行 epilogue 并退出。下一块输出由另一个 block 计算。当前 block 结束、下一个 block 开始执行之前，Tensor Core 是空闲的。

v6 把 grid 固定成 148，等于这台 B200 的 SM 个数。SM 是执行 block 的处理器，和第 7 篇里 2-SM 的 SM 是同一个东西。`CTA_GROUP = 2` 时，148 个 block 是 74 对，正好一块一 SM。一个 block 在退出前按固定步长计算下一块输出。每块输出属于哪个 block，在启动时就已经确定，运行过程中不再重新分配。作者把这种分配称为 static scheduling（静态分配）。

```cpp
const int num_tiles = grid_m * grid_n;  // 4096 时是 512
const int num_bids = gridDim.x;         // 148
for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids)
  ...
```

`bid` 是 `blockIdx.x`。block 0 计算输出块 0、148、296、444。`bid` 0 到 67 这 68 个 block 各算 4 块，`bid` 68 到 147 这 80 个 block 各算 3 块，`68 * 4 + 80 * 3 = 512`。代码再用第 7 篇里的公式，从 `this_bid` 算出 `bid_m` 和 `bid_n`。`bid_m` 是这块输出在 M 方向的第几块，`bid_n` 是在 N 方向的第几块。

148 必须是偶数。第 7 篇要求一对 CTA 落在相邻两块 M、同一块 N 上：`0` 和 `1` 是 `(m=0,n=0)` / `(m=1,n=0)`，`148` 和 `149` 是 `(m=8,n=10)` / `(m=9,n=10)`。步长是偶数，配对不会被拆开。若改成奇数，`.cta_group::2` 会读错 Peer CTA。

这样做有两件收益：

1. mbarrier 初始化、`tcgen05.alloc`，以及 cluster 内全体线程的汇合（`barrier.cluster`），在整个 kernel 里只做一次。
2. epilogue 还在把当前这块输出写入 global memory 时，TMA warp 和 MMA warp 已经可以加载、计算下一块输出。

## 8.3 两对生产者和消费者

v5 已经有一对生产者和消费者：TMA 把数据写入 shared memory，MMA 读走这些数据，然后允许 TMA 覆盖这块 buffer。一个 block 要连续计算多块输出，epilogue 也要和后面的计算重叠，所以再加一对。这一对传递的是 Tensor memory 里的累加器，每块输出一份。

作者把第二对的生产者称为 mainloop，用来和「MMA warp」这个角色区分。mainloop 这条同步每完成一块输出触发一次。TMA 和 MMA 那一对则是每前进一块 K 触发一次。K 方向的一块大小是 `BLOCK_K`。

| | 缓冲区 | 生产者 | 消费者 | 完成一次的频率 |
|---|---|---|---|---|
| TMA ↔ MMA | shared memory，`NUM_STAGES = 7` 格 | TMA warp | MMA warp | 每前进一块 K |
| mainloop ↔ epilogue | Tensor memory，2 格 | MMA warp，在这块输出的 K 循环都发完之后 | epilogue warp | 每块输出 |

Tensor memory 共有 512 列。本系列的 `BLOCK_N` 不超过 256，因此可以同时放下两块累加器。v6 分配 `BLOCK_N * 2 = 512` 列。第 0 格占用列 0 到 255，第 1 格占用列 256 到 511。

也可以只用一格。下一块输出的 MMA 要等到上一块的 epilogue 把这一格读完，才能开始写。作者使用两格：epilogue 读第 0 格时，MMA 把下一块输出写入第 1 格。两格轮流使用，就是这里说的双缓冲。

## 8.4 六个 warp：epilogue 单独一组

v5 的一个 block 有 4 个 warp。主循环里 warp 0 发 TMA，warp 1 发 MMA。epilogue 时，这 4 个 warp 一起读出 Tensor memory 里的 128 行，每个 warp 读 32 行。

v6 要让 epilogue 与 TMA、MMA 同时进行，执行 TMA 和 MMA 的 warp 就不能再执行 epilogue。epilogue 仍然需要 4 个 warp 才能读完 128 行。block 里因此有 6 个 warp、192 个线程：

| warp | 做什么 |
|---|---|
| 0 | 只发 TMA。两个 CTA 都发。`elect_sync()` 在这个 warp 里选出 1 个线程 |
| 1 | 只发 MMA，并且只有 `cta_rank == 0` 才进入这段代码。CTA1 的 warp 1 三个 `if` 都进不去，整段主循环空着 |
| 2–5 | 只做 epilogue。`warp_id % 4` 得到 0–3，用来计算 Tensor memory 的行号 |

两个 CTA 各有自己的 4 个 epilogue warp。CTA0 读 0–127 行，CTA1 读 128–255 行，和 v5 一样。CTA1 的 warp 0 仍发 TMA，warp 1 不发 MMA。

## 8.5 stage 不能在每块输出开始时归零

博客特别写到一个容易写错的地方：主循环里不能再使用 `stage_id = iter_k % NUM_STAGES` 选择 shared memory。

v5 的每个 block 只计算一块输出。K 循环从 `iter_k = 0` 开始，shared memory 的格子编号 stage 也从 0 开始。v6 里，上一块输出的 MMA 还没有全部算完，TMA 就会开始加载下一块输出。shared memory 有 7 格，用完最后一格就回到第 0 格。这个编号是 TMA / MMA 各自的计数器，必须接着上一块继续加，不能在新的一块输出开始时回到 0。

`K = 4096`、`BLOCK_K = 64` 时，一块输出包含 `4096 / 64 = 64` 个 K 方向的小块。TMA 发完这 64 次 load 之后，计数器走了 64 步，`64 % 7 = 1`，下一块第一次 TMA 写的是 stage 1，不是上一块最后写入的 stage 0（`iter_k = 63`，`63 % 7 = 0`）。这是计数器的值，不是「整块都算完」的那个时刻：TMA 发完 64 次 load 时，MMA 往往还落在后面几格。如果下一块输出又用 `iter_k % 7`，第一次 TMA 会写入 stage 0，覆盖 MMA 还在读取的数据。

v6 把计数放在输出块循环的外面。每发出一次 TMA 就把编号加 1，加到 `NUM_STAGES` 就回到 0：

```cpp
// TMA warp。两个变量在 for (this_bid) 之外
int tma_stage = 0;
int mma_phase = 1;   // shared memory 一开始是空的，第一次等待立刻返回

for (int this_bid = bid; this_bid < num_tiles; this_bid += num_bids) {
  for (int iter_k = 0; iter_k < num_iters; iter_k++) {
    load(tma_stage, mma_phase, iter_k, bid_m, bid_n);
    tma_stage = (tma_stage + 1) % NUM_STAGES;
    if (tma_stage == 0)
      mma_phase ^= 1;
  }
}
```

`mma_phase` 是 MMA 那一侧 mbarrier 的 0/1 轮次。shared memory 的 7 格都用过一遍之后，这个值翻转一次。

MMA warp 也在输出块循环的外面保存自己的 `tma_stage` 和 `tma_phase`。除此之外还有 Tensor memory 的两格计数：

```cpp
int mainloop_stage = 0;
int epilogue_phase = 1;   // 第一块输出没有上一轮 epilogue 需要等

// 每块输出开始前，等这一格 Tensor memory 被 epilogue 读完
mbarrier_wait(epilogue_mbar_addr + mainloop_stage * 8, epilogue_phase);

for (int iter_k = 0; iter_k < num_iters; iter_k++)
  compute(tma_stage, tma_phase, mainloop_stage, iter_k);

// K 循环里的 MMA 指令都已经发出。
// 这条 commit 在这些 MMA 全部算完之后，通知两个 CTA 的 epilogue。
tcgen05.commit ... mainloop_mbar_addr + mainloop_stage * 8 ...

mainloop_stage = (mainloop_stage + 1) % 2;
if (mainloop_stage == 0)
  epilogue_phase ^= 1;
```

`compute` 的最后一个参数是 `iter_k`，传给这块输出的第一条 `tcgen05.mma`。`iter_k == 0` 时，这条指令不把格子里的旧值加进来。这一格可能还留着更早一块输出的结果，第一次计算要把新的结果写进去。

epilogue warp 的 `mainloop_stage` 也放在循环外面，从 0 开始，phase 初值是 0。这些 warp 要等 mainloop 把这一格写完，所以 phase 从 0 开始。TMA 的 phase 从 1 开始，是因为 shared memory 在 kernel 开始时是空的，可以直接写入。

三组 warp 各自保存自己的 stage。TMA 和 MMA 的 shared memory 编号必须按同样的顺序增加，这样两边等待的是同一格。

## 8.6 每块输出用哪一格 Tensor memory

两格轮流使用。epilogue 读其中一格时，MMA 把下一块输出写入另一格。

| 输出块 | MMA 写入的列 | 开始写之前要等 | 写完之后通知 |
|---|---|---|---|
| 0 | 0–255（stage 0） | MMA 不用等。`epilogue_phase` 初值是 1，这次等待立刻返回 | `mainloop_mbar[0]` |
| 1 | 256–511（stage 1） | MMA 不用等。stage 1 还没有被使用过 | `mainloop_mbar[1]` |
| 2 | 0–255（stage 0） | 等到 epilogue 读完第 0 块输出 | `mainloop_mbar[0]` 的下一轮 |

和 v5 相比，mbarrier 多了 4 个：mainloop 2 个，epilogue 2 个。

| barrier | 个数 | 到达计数 | 谁来完成 | 谁等待 |
|---|---|---|---|---|
| TMA | 7 | 2（两个 CTA 都报到 CTA0） | 两个 CTA 的 TMA | CTA0 的 MMA |
| MMA | 7 | 1 | CTA0 的 MMA。multicast 把信号送到两个 CTA 的同一偏移 | 两个 CTA 的 TMA |
| mainloop | 2 | 1 | CTA0 的 MMA。multicast 同样送到两个 CTA | 两个 CTA 的 epilogue |
| epilogue | 2 | `4 * 2 = 8` | 每个 CTA 的 4 个 epilogue warp 各有 1 个线程，都报到 CTA0 | CTA0 的 MMA，在再次使用这一格之前 |

multicast 是一条指令把完成信号送到多个 CTA。epilogue 的到达地址也用 `& 0xFEFFFFFF` 固定到 CTA0，和 TMA 报到 CTA0 的方式相同。每个 epilogue warp 里，只有 `elect_sync()` 选出的那个线程执行一次 arrive。

全部输出块都处理完之后，v6 先做 cluster 内的线程汇合，再执行 `tcgen05.dealloc` 释放这 512 列。v5 在释放之前只有本 CTA 的 `__syncthreads()`，另一个 CTA 可能还在读 Tensor memory。v6 的代码注释写明：如果少了这次 cluster barrier，kernel 可能失败。

## 8.7 成绩

![Profile v6](https://gau-nernst.github.io/tcgen05/profile_v6.png)

*Intra-kernel profile of kernel v6. Source: [trace_v6.json.gz](https://github.com/gau-nernst/learn-cuda/raw/3b90ac9b/02e_matmul_sm100/trace_v6.json.gz).*

作者从跟踪图里看到，epilogue 与 TMA、MMA 的重叠还不完整。作者猜测原因是计时器本身的开销。图上 Tensor Core 和 TMA 的空闲时间比 v5 短。

`M = N = K = 4096`：

| Kernel | TFLOPS | 相对 CuBLAS |
|---|---|---|
| CuBLAS（PyTorch 2.9.1 + CUDA 13） | 1506.74 | 100% |
| v5（2-SM MMA） | 1302.29 | 86% |
| v6（persistent kernel，静态分配） | 1475.93 | 98% |

v6 比 v5 高约 13%：`(1475.93 - 1302.29) / 1302.29 ≈ 13%`。v6 约是 CuBLAS 的 98%：`1475.93 / 1506.74 ≈ 98%`。`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 和 v5 相同。和 v5 相比，变的是 grid 大小、warp 分工，以及 Tensor memory 从 1 格变成 2 格。

## 8.8 容易出错的地方

1. **每块输出开始时把 stage 设成 `iter_k % NUM_STAGES`。** 上一块输出还有若干次 MMA 没有算完，那些 shared memory 格子仍在使用。stage 和 phase 都要放在输出块循环的外面，接着上一块的值继续增加。
2. **TMA 和 MMA 用不同的顺序更新 stage。** 两边都要从 0 开始，每一步加 1，加到 `NUM_STAGES` 再回到 0。
3. **第一块输出也去等待 epilogue。** Tensor memory 在 kernel 开始时没有上一块结果要读。MMA 等待 epilogue 时，phase 初值是 1。epilogue 等待 mainloop 时，phase 初值是 0。两个初值对调之后，第一块输出上 MMA 和 epilogue 会互相等待。
4. **新的一块输出继续累加格子里的旧值。** 每块输出的第一条 MMA 在 `iter_k == 0` 时不累加。两格只保证相邻两块输出不写同一格，这一格里仍可能留着更早的结果。
5. **epilogue 的到达计数写成 1。** 每个 CTA 有 4 个 epilogue warp，每个 warp 有 1 个线程执行 arrive，两个 CTA 一共 8 次。
6. **让 TMA warp 或 MMA warp 同时做 epilogue。** 这些线程如果去把结果写回 global memory，就不能同时为下一块输出加载数据或发出 MMA。
7. **把 148 改成奇数。** `this_bid += gridDim.x` 之后，一对 CTA 不再落在相邻两块 M 上，`.cta_group::2` 会读错 Peer。

## 8.9 读完本节应能回答的问题

1. v5 的跟踪图说明什么？初始化和 epilogue 占了一段时间。这两段时间里没有发出 MMA，Tensor Core 空闲。
2. persistent kernel 改了什么？grid 固定为 148。每个 block 用 `this_bid += 148` 连续计算多块输出。148 必须是偶数，2-SM 的一对 CTA 才仍落在相邻两块 M 上。
3. 静态分配是什么？每个 block 要计算的输出块由 `blockIdx` 和步长决定，运行过程中不再分配。
4. 为什么要 6 个 warp？TMA 1 个，MMA 1 个，epilogue 4 个。4 个 warp 才能读完一个 CTA 的 128 行。只有 CTA0 的 warp 1 发 MMA，CTA1 的 warp 1 空着。
5. 为什么 stage 不能在每块输出开始时归零？上一块输出的 shared memory 格子还在被 MMA 使用。下一块第一次 TMA 用的是计数器接着往下走的那一格（这里是 stage 1），不是上一块最后写入的 stage 0。
6. Tensor memory 为什么用两格？一共 512 列，放得下两个 `BLOCK_N = 256`。epilogue 读一格时，MMA 把下一块输出写入另一格。
7. 98% 是和谁比？v6 是 1475.93 TFLOPS，约是 CuBLAS 1506.74 的 98%，约比 v5 高 13%。`BLOCK_M`、`BLOCK_N`、`BLOCK_K` 没有改。

**一句话：只启动 148 个 block，每个 block 按固定步长计算多块输出。shared memory 的 7 个格子编号在输出块之间连续增加。Tensor memory 使用两格，让 epilogue 与下一块输出的 TMA、MMA 同时进行。**
