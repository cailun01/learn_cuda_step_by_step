# 6. Warp specialization

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Warp specialization](../../../../markdowns/blog/tcgen05_for_dummies.md#warp-specialization)
>
> 代码：[matmul_v4.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v4.cu)

上一节的 v3 已经把 TMA 和 MMA 重叠起来，成绩是 939.61 TFLOPS（CuBLAS 的 62%）。限制写在 [5.6](5_pipelining.md) 和 [5.11](5_pipelining.md)：整个 block 共用一个 K 循环，每轮末尾都要等 MMA 完成，所以 MMA 和 MMA 不能重叠；循环内部还要判断 `warp_id`。

这一节把发 TMA 和发 MMA 分给两个 warp。每个 warp 跑自己的 K 循环。v4 的成绩是 1208.83 TFLOPS，比 v3 高约 29%，达到 CuBLAS 的 80%。

## 6.1 两个 warp，各跑各的循环

发一次 TMA、发一次 MMA，各只要 1 个线程。v4 把这两件事拆开：warp 0 只做 TMA，warp 1 只做 MMA。`elect_sync()` 在 warp 里再选出 1 个线程，避免 32 个线程重复发同一条指令。

```cpp
const int num_iters = K / BLOCK_K;
if (warp_id == 0 && elect_sync()) {
  // TMA warp
  for (int iter_k = 0; iter_k < num_iters; iter_k++)
    load(iter_k);
}
else if (warp_id == 1 && elect_sync()) {
  // MMA warp
  for (int iter_k = 0; iter_k < num_iters; iter_k++)
    compute(iter_k);
}
```

`if` 在循环外面。被选中的那个线程从头到尾只做一件事，循环内部不再判断 `warp_id`。

block 里一共 4 个 warp（128 个线程）。主循环里 warp 2 和 warp 3 不发指令，到 epilogue 才参加写回：`BLOCK_M = 128`，每个线程写出一行，正好用满 128 个线程。

## 6.2 MMA 可以连续发出

Blackwell 和 Hopper 上，Tensor Core 相对程序员的线程是异步的。MMA warp 发出一条 `tcgen05.mma` 之后，不必等它算完，就可以去等下一个 stage 的 TMA，再发下一条。

同时要守住一条规则：TMA 往某个 stage 写新数据之前，这个 stage 上的 MMA 必须已经用完这块 buffer。

![Warp specialization pipelining](https://gau-nernst.github.io/tcgen05/warp_spec_pipeline.svg)

*4-stage pipelining in Ampere (top) and Blackwell with warp specialization (bottom).*

图的上半是 Ampere 风格，也就是 v3：同一批线程发完 MMA 就等它结束，MMA 的方框首尾相接。下半是这一节：TMA warp 和 MMA warp 各走各的，最多 N 个 stage 的 MMA 可以重叠。

## 6.3 每个 stage 两套 mbarrier

v3 里 MMA 完成只用 1 个 mbarrier，因为每轮都要等它。v4 要单独等「某一个 stage 的 MMA」，所以 MMA 也按 stage 各放一个。

```cpp
__shared__ uint64_t mbars[NUM_STAGES * 2 + 1];
const int tma_mbar_addr = static_cast<int>(__cvta_generic_to_shared(mbars));
const int mma_mbar_addr = tma_mbar_addr + NUM_STAGES * 8;
const int mainloop_mbar_addr = mma_mbar_addr + NUM_STAGES * 8;
```

| barrier | 个数 | 谁等它 | 谁来完成它 | 到达计数 |
|---|---|---|---|---|
| `tma_mbar[stage]` | `NUM_STAGES` | MMA warp | TMA 拷完（`expect_tx` 的字节数到 0） | 1 |
| `mma_mbar[stage]` | `NUM_STAGES` | TMA warp | MMA warp 对该 stage 做 `tcgen05.commit` | 1 |
| `mainloop_mbar` | 1 | epilogue 里的全部线程 | MMA warp 在 K 循环结束后再 commit 一次 | 1 |

到达计数都是 1，因为每一侧真正发指令的只有 1 个线程。初始化之后同样要有 `fence.mbarrier_init.release.cluster`，async proxy 才看得见这些 barrier。

`compute()` 里对一个 `iter_k` 会发出多条 `tcgen05.mma`（K 方向每 32 字节一条）。这些指令发完后，只对**这个 stage** commit 一次。MMA warp 不等这条 commit 返回，就进入下一个 `iter_k`。

## 6.4 开头：TMA 不能等 MMA

每个线程有自己的局部变量 `phase`，初值 0。TMA warp 和 MMA warp 各翻各的，规则和 v3 一样：走完一轮全部 stage（`stage_id == NUM_STAGES - 1`）才 `phase ^= 1`。

两边等的 parity 差 1：

```cpp
// TMA warp：等这个 stage 的 MMA 用完 buffer
mbarrier_wait(mma_mbar_addr + stage_id * 8, phase ^ 1);

// MMA warp：等这个 stage 的 TMA 把数据写进来
mbarrier_wait(tma_mbar_addr + stage_id * 8, phase);
```

开头 buffer 是空的，可以直接写。TMA 第一次等的是 `0 ^ 1 = 1`。`mma_mbar` 当前 phase 是 0，`try_wait(1)` 等的不是正在进行的那一轮，所以直接成功，TMA 开始拷贝。这和「等一个还没开始的 parity 会自旋」不是同一条规则。

如果 TMA 也去等 parity 0，就会死锁：

1. TMA warp 等 MMA 完成第 0 轮，才肯往 buffer 里写。
2. MMA warp 等 TMA 把第 0 轮写完，才肯发 MMA。
3. 两边都在等对方先动。

作者这段是照着 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/blob/9b680f42/deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh#L184) 写的。他后来说，更清楚的写法是两边各记各的 parity：TMA warp 里 `mma_phase` 初值设为 1，MMA warp 里 `tma_phase` 初值设为 0。`phase ^ 1` 和「初值设为 1」是同一件事。v4 的代码用的是前者。

以 `NUM_STAGES = 2` 把前几次列出来。真正的 kernel 用的是 7，翻转规则相同。

TMA warp（`phase` 从 0 开始，等的是 `phase ^ 1`）：

| iter | stage | 等待 | 这次等待在做什么 |
|---|---|---|---|
| 0 | 0 | `mma[0]` parity 1 | 立刻返回，buffer 还是空的 |
| 1 | 1 | `mma[1]` parity 1 | 立刻返回；随后 `phase` 变成 1 |
| 2 | 0 | `mma[0]` parity 0 | 等到 iter 0 的 MMA commit 完成，才能覆盖 stage 0 |

MMA warp（`phase` 从 0 开始，等的就是 `phase`）：

| iter | stage | 等待 | 这次等待在做什么 |
|---|---|---|---|
| 0 | 0 | `tma[0]` parity 0 | 等到 iter 0 的 TMA 写完 |
| 1 | 1 | `tma[1]` parity 0 | 等到 iter 1 的 TMA 写完；不必等 iter 0 的 MMA 算完 |
| 2 | 0 | `tma[0]` parity 1 | 等到 TMA 对 stage 0 的下一次拷贝写完 |

iter 1 的 MMA 可以在 iter 0 的 MMA 还在算的时候发出。这就是 v3 做不到的那一段重叠。

## 6.5 epilogue 要等 MMA 真正算完

作者一开始在两个循环后面直接写 `__syncthreads()`，然后做 epilogue，结果一直不对。

`__syncthreads()` 只保证各个线程都执行到这一行。MMA warp 执行到这里时，最后一条 `tcgen05.mma` 已经**发出**；Tensor Core 可能还在算，累加器里还不是最终结果。

正确的等法是再加一个 mbarrier。可以去推算最后一轮 MMA 落在哪个 stage、当时的 parity 是多少。作者用了更直接的做法：K 循环结束后，再对一个专用 barrier commit 一次。

```cpp
// MMA warp，K 循环结束之后
asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
            :: "r"(mainloop_mbar_addr) : "memory");

__syncthreads();
mbarrier_wait(mainloop_mbar_addr, 0);  // 初值就是 parity 0，整次 kernel 只等这一轮
```

`tcgen05.commit` 跟踪还没写完累加器的 MMA（至少包括最后一轮仍未完成的那些），arrive 一次 `mainloop_mbar`。最后一次 `compute()` 已经对 `mma_mbar[stage]` commit 过；若 commit 只认「自从上次 commit 之后新发的」，这次会立刻返回，epilogue 会抢跑。`mbarrier_wait` 返回时，主循环里的 MMA 都已经写完累加器，后面的 `tcgen05.ld` 才能读。

`__syncthreads()` 可以去掉，正确性靠后面的 `mbarrier_wait`。作者留下它，是出于两个猜测，他自己没有再核实：

- warp 2、warp 3 以及没被 `elect_sync()` 选中的线程，不必在最后一条 MMA 还没发出时就去空转这个 barrier。
- 没被选中的线程在 C++ 里会跳过循环、继续往下执行。先汇合一次，可以避免同一个 warp 里有的线程还在发指令、有的线程已经去读结果。nvcc 或 ptxas 也可能已经处理了这件事。

同一 warp 通常在 `if` 结束处汇合，没选中的 lane 一般会等到被选中的线程跑完循环，不会自己先去做 `ld`。`__syncthreads()` 更主要是拦住 warp 2、3 和已经跑完的 TMA warp。这一点作者也没有再核实。

epilogue 本身没有改：每个线程仍然直接向 global memory 写 16 字节，访存没有合并。这一节的改动都在主循环。

`compute()` 在等完 TMA 之后还有一条 `tcgen05.fence::after_thread_sync`。代码注释写着作者也不确定为什么要这条，是从 DeepGEMM 抄来的。这里不给它补一个用途。

## 6.6 v3 和 v4 差在哪

| 项 | v3 | v4 |
|---|---|---|
| 主循环 | 所有线程走同一个循环 | warp 0 只 load，warp 1 只 compute |
| 循环结构 | 预取 + 主循环 + 收尾 | 两个 warp 各写一个 `0 … num_iters` 的循环，不再需要预取和收尾 |
| 循环里的 `if (warp_id)` | 每轮都判断 | 判断在循环外 |
| MMA 完成通知 | 1 个 mbarrier，每轮末尾等待 | 每个 stage 1 个，TMA warp 在复用该 stage 时才等 |
| MMA 与 MMA | 串行 | 最多 `NUM_STAGES` 个 stage 的 MMA 可以重叠 |
| 启动参数 | `BLOCK_N=256, BLOCK_K=128, NUM_STAGES=2` | `BLOCK_N=128, BLOCK_K=64, NUM_STAGES=7` |

v4 能丢掉三段循环，是因为 TMA 和 MMA 已经分开跑。`load()` 一进来先等 `mma_mbar[stage]`，buffer 空着时 `wait(phase ^ 1)` 立刻返回，自然把前 N 个 stage 填满；绕回同一 stage 时再等 MMA。TMA 先跑完，MMA 自己把剩下的算完，也不用单独收尾。默认配置下一次 `compute()` 里是 4 条 `tcgen05.mma`（`BLOCK_K=64`，每条 32 字节），表里的 7 指的是 7 个 K tile，不是 7 条 PTX。

7 个 stage 放得下，是因为 tile 缩小了。按 [5.9](5_pipelining.md) 的算法：`BLOCK_M=128`、`BLOCK_N=128`、`BLOCK_K=64` 时，每个 stage 32 KiB，7 个 stage 是 224 KiB，接近 sm_100 上约 227 KiB 的动态 shared memory 上限。

## 6.7 成绩

`M = N = K = 4096`：

| Kernel | TFLOPS | 相对 CuBLAS |
|---|---|---|
| CuBLAS（PyTorch 2.9.1 + CUDA 13） | 1506.74 | 100% |
| v3（pipelining） | 939.61 | 62% |
| v4（warp specialization） | 1208.83 | 80% |

`(1208.83 - 939.61) / 939.61 ≈ 29%`。和 v3 那 35% 一样，这个数字里同时换了 tile 形状和 stage 数。文章没有单独测「只拆 warp、tile 保持 v3」的对照，所以 29% 是两个 kernel 实测的差距，里面不只有「循环拆开」这一件事。

## 6.8 容易出错的地方

1. **TMA 和 MMA 等同一个 parity。** 开头两边互相等，死锁。TMA 侧要等 `phase ^ 1`，或者把 `mma_phase` 的初值设为 1。
2. **phase 每轮都翻转。** 和 v3 相同：要等这个 stage 用满一轮、`stage_id == NUM_STAGES - 1` 再翻转。提前翻转会去等一个还没开始的 parity。
3. **用 `__syncthreads()` 代替「等最后一次 MMA」。** 线程汇合只说明指令已经发出。epilogue 前面要有一次 `tcgen05.commit` 加 `mbarrier_wait`。
4. **MMA warp 在本轮 commit 之后立刻空等自己。** 那样又退回 v3：MMA 和 MMA 串行。本轮 commit 是给 TMA warp 以后复用这块 buffer 用的。
5. **没被选中的线程也去发 TMA 或 MMA。** `elect_sync()` 丢掉之后，一个 warp 里 32 个线程会各发一遍。

## 6.9 读完本节应能回答的问题

1. warp specialization 拆的是什么？warp 0 只发 TMA，warp 1 只发 MMA，各自一条 K 循环。
2. 为什么 MMA 可以连续发？Tensor Core 相对线程是异步的；限制是 TMA 复用某个 stage 之前，该 stage 的 MMA 必须已经用完。
3. 为什么 MMA 也要 `NUM_STAGES` 个 mbarrier？因为要单独等「某一个 stage」，而不是「上一条 MMA」。
4. 开头 TMA 为什么等 `phase ^ 1`？buffer 一开始是空的。若等 parity 0，TMA 和 MMA 会互相等待。
5. `__syncthreads()` 为什么等不到 MMA 结束？它只等线程执行到这里。MMA 算完要靠 `tcgen05.commit` 和 `mainloop_mbar`。
6. v4 的 1208.83 TFLOPS 怎么来的？相对 v3 约 +29%，约是 CuBLAS 的 80%。`BLOCK_N` / `BLOCK_K` 从 `(256, 128)` 改成了 `(128, 64)`，stage 从 2 改成了 7。

**一句话：TMA 和 MMA 分给两个 warp，各跑各的 K 循环；每个 stage 一套 TMA barrier、一套 MMA barrier。MMA 可以连续发出，TMA 只在该 stage 的 MMA 用完 buffer 之后才覆盖它。epilogue 前再用一次 commit，等主循环里的 MMA 全部写完。**
