# 5. Pipelining

> 原文：[tcgen05 for dummies](../../../../markdowns/blog/tcgen05_for_dummies.md)
>
> 本节：[Pipelining](../../../../markdowns/blog/tcgen05_for_dummies.md#pipelining)

上一节的 v2b 内核把 TMA 最快维加宽到 128 字节，性能达到 CuBLAS 的 46%。但 K 循环的每一轮仍然是「load 完再算、算完再 load」，TMA 和 Tensor Core 轮流工作。这一节实现软件流水线（software pipelining）。作者称这种写法为 **Ampere-style**：分配 `NUM_STAGES` 份 shared memory buffer（每一份称为一个 stage），让 `NUM_STAGES - 1` 个 TMA load 同时进行，使 load 与 MMA 互相重叠。Ampere-style 指的是同一批线程还在一个循环里交替发 load 和 MMA；后面的 warp specialization 才把这两件事分给不同的 warp。

文章很短（半页伪代码加一张结果表），真正的实现指向 [matmul_v3.cu](https://github.com/gau-nernst/learn-cuda/blob/3b90ac9b/02e_matmul_sm100/matmul_v3.cu)。这份笔记展开说明原文省略的部分，包括：v3 相对 v2 改了哪些地方、每个 stage 的 phase 如何计算、MMA 为什么只需要一个 mbarrier，以及拿到这 35% 之后还差什么。

v3 的成绩是 939.61 TFLOPS：比 v2b 快 35%，达到 CuBLAS 的 62%。

## 5.1 v2 / v2b 为什么慢

v2 和 v2b 都只有一份 A buffer 和一份 B buffer，每个迭代都复用它们，因此 K 循环的每一轮只能串行执行：

```
load(k) → 等 TMA → mma(k) → 等 MMA → load(k+1) → ...
```

两个等待都是**必要的**：

- `mma(k)` 必须等 `load(k)`，否则会读到还没拷完的数据；
- `load(k+1)` 必须等 `mma(k)`，否则会覆盖 MMA 正在读的 buffer。

于是 TMA 和 Tensor Core 在时间线上交替空闲：

```
v2（单 buffer）
TMA:  [== load 0 ==]            [== load 1 ==]            [== load 2 ==]
MMA:                [== mma 0 ==]            [== mma 1 ==]
                    ↑ 等 load 完才能开始       ↑ 等 mma 完才能开始
```

设一次 load 耗时 `X`、一次 mma 耗时 `Y`，单 buffer 时每个迭代耗时 `X + Y`。用 v2b 与 v3 的 benchmark 反推：`939.61 / 695.43 ≈ 1.35`。如果 v3 把 load 完全隐藏了，那么 v2b 与 v3 的耗时比就是 `(X + Y) / Y = 1.35`，即 `X ≈ 0.35Y`：一次 load 的耗时大约是一次 mma 的 35%。两者重叠之后，每个迭代的耗时从 `X + Y` 降到 `Y`，速度就是原来的 1.35 倍。

（这只是粗略估算：测量值里还包含 epilogue（结果写回）等固定开销，load 也未必被完全隐藏。详见 5.10。）

## 5.2 软件流水线需要两个方向的同步

软件流水线的做法很直接：把一份 buffer 换成 N 份，轮流使用。

```
stage_id = iter_k % NUM_STAGES
A_smem   = smem + stage_id * (A_size + B_size)
```

但只增加 buffer 并不够。只要 buffer 会被复用，就必须有**两个方向**的同步：

| 方向 | 谁等谁 | 它保证什么 |
|---|---|---|
| 生产者 → 消费者 | MMA 等 TMA | buffer 里是新数据，不是上一轮的旧数据 |
| 消费者 → 生产者 | 下一次 TMA 等上一次 MMA | buffer 已经没人读，可以覆盖 |

这两条构成了软件流水线正确性的全部依据。v3 的对应实现如下：

- 生产者 → 消费者：**每个 stage 一个 `mbarrier`**（`tma_mbars[NUM_STAGES]`），因为必须能单独等待某一个 stage 的 load。
- 消费者 → 生产者：**只用 1 个 `mbarrier`**（`mma_mbars[1]`），并在每个迭代末尾等待它。

第二条规则为什么只需要一个 mbarrier、代价是什么，见 5.6。

## 5.3 v2 到 v3 的改动

| 项 | v2 | v3 |
|---|---|---|
| shared memory | 1 份 `(A, B)` | `NUM_STAGES` 份，按 `stage_id` 索引 |
| TMA 完成通知 | 1 个 mbarrier | 每个 stage 1 个 |
| MMA 完成通知 | 和 TMA 共用同一个 mbarrier，靠 phase 每轮翻转两次来区分 | 单独 1 个，每轮等待一次 |
| 循环结构 | 一个 K 循环 | 预取 + 主循环 + 收尾 |
| 每轮顺序 | load; wait TMA; MMA; wait MMA | load(next); wait TMA; MMA; wait MMA |

v2 里「用同一个 mbarrier 等 TMA 又等 MMA」，这样做是对的：整个 kernel 严格串行，每轮 phase 翻转两次，正好回到原值。一旦有了 N 份 buffer，等待对象就变成「某个 stage 的某一次 load」，这时必须有 N 个 barrier。

Host 侧按 stage 数扩大动态 smem：

```cpp
int size_AB   = (BLOCK_M + BLOCK_N) * BLOCK_K * NUM_STAGES;
int smem_size = size_AB * sizeof(nv_bfloat16);
if (smem_size > 48'000)
  cudaFuncSetAttribute(this_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
```

Device 侧把整块 smem 当成 `NUM_STAGES` 个 `(A, B)` 组：

```cpp
// 默认配置（BLOCK_M=128, BLOCK_N=256, BLOCK_K=128）下是 32 KiB / 64 KiB
constexpr int A_size = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);
constexpr int B_size = BLOCK_N * BLOCK_K * sizeof(nv_bfloat16);
```

mbarrier 也从 1 个变成两类数组：

```cpp
#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ uint64_t tma_mbars[NUM_STAGES];   // 每个 stage 一个
__shared__ uint64_t mma_mbars[1];            // 全局一个
__shared__ int tmem_addr[1];
```

初始化写在 `if (warp_id == 0 && elect_sync())` 里，每个 stage 的 barrier 地址按 8 字节递增：`mbarrier_init(tma_mbar_addr + i * 8, 1)`。计数仍然是 1，因为每个 stage 仍然只有 1 个线程发起 TMA。

## 5.4 用两个 lambda 封装 TMA 与 MMA 的发射

作者用两个 lambda 分别封装「发 TMA」和「发 MMA」。与 v2 相比，`load` 只多了「按 stage 计算 smem 和 mbarrier 地址」这一步：

```cpp
auto load = [&](int iter_k) {
  if (warp_id == 0 && elect_sync()) {
    const int stage_id  = iter_k % NUM_STAGES;
    const int mbar_addr = tma_mbar_addr + stage_id * 8;
    const int A_smem    = smem + stage_id * (A_size + B_size);
    const int B_smem    = A_smem + A_size;

    const int off_k = iter_k * BLOCK_K;
    tma_3d_gmem2smem(A_smem, &A_tmap, 0, off_m, off_k / 64, mbar_addr);
    tma_3d_gmem2smem(B_smem, &B_tmap, 0, off_n, off_k / 64, mbar_addr);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                :: "r"(mbar_addr), "r"(A_size + B_size) : "memory");
  }
};
```

三个要点：

1. **mbarrier 地址随 stage 变化**：`tma_mbar_addr + stage_id * 8`（`uint64_t` 占 8 字节）。
2. **A 和 B 共用同一个 mbarrier**：一条 `expect_tx` 记录 `A_size + B_size` 字节，两条 TMA 都把数据量记在这个 barrier 上。所以等到它就表示 A 和 B 都已到齐。
3. **仍然只有 1 个线程发起 TMA**，因此 `mbarrier_init(..., 1)` 里的 1 不用改。

> 版本差异：文章链接的是 commit `3b90ac9b` 里的 `02e_matmul_sm100/` 目录。在更新的仓库中，这个目录改名为 `02_matmul_sm100/`，该 helper 改名为 `tma_3d_g2s`，Tensor Map 的初始化也抽成了 `init_tmap_3d_128B`。kernel 逻辑没有变化。

`compute` 先等本 stage 的 TMA，再发 MMA：

```cpp
auto compute = [&](int iter_k) {
  const int stage_id  = iter_k % NUM_STAGES;
  const int mbar_addr = tma_mbar_addr + stage_id * 8;

  mbarrier_wait(mbar_addr, tma_phase);                 // 所有线程都等
  asm volatile("tcgen05.fence::after_thread_sync;");

  if (stage_id == NUM_STAGES - 1)
    tma_phase ^= 1;                                    // 轮完所有 stage 才翻转

  if (warp_id == 0 && elect_sync()) {
    // ... 与 v2 完全相同的 make_desc 和 k1/k2 双重循环 ...
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                :: "r"(mma_mbar_addr) : "memory");
  }
};
```

三个容易看漏的地方：

1. **`mbarrier_wait` 由所有线程执行**，不只是发 MMA 的那一个线程。这样每个线程手里的 `tma_phase` 都会同步推进，也不会有线程在数据还没到时就继续往下走。
2. **`tma_phase` 只在 `stage_id == NUM_STAGES - 1` 时翻转**，不是每轮都翻转。理由见 5.5。
3. **`tcgen05.fence::after_thread_sync` 插在等待和 MMA 之间**。作者的原话是「从 DeepGEMM 抄来的，(why) do we need this?」，他自己也不确定。可以这样理解：`mbarrier_wait` 走的是普通线程这条执行通道（PTX 里叫 generic proxy），`tcgen05.mma` 走的是异步指令那条执行通道（PTX 里叫 async proxy）。这条 fence 把前面的等待和后面的 tcgen05 指令按程序顺序排好，避免 MMA 在数据还没就绪时就去读 shared memory。v2 在同一个位置也有这条 fence；它开销很小，漏掉却可能出错，所以先保留。

## 5.5 每个 stage 的 phase 如何计算

单个 mbarrier 的行为是：每被使用一次，phase 就翻转一次。但 v3 只有**一个** `tma_phase` 变量。它为什么能同时追踪 N 个 barrier？

因为 N 个 barrier 的推进步调一致。第 s 个 stage 会在第 `s`、`s + N`、`s + 2N`、… 个迭代被用到。处理第 i 个迭代时 `s = i % N`，这次是 stage s 的第 `floor(i/N)` 轮（从 0 计）。要等的 parity 就是 phase 的 0/1：

```
tma_phase(i) = (i / N) % 2
```

代码并没有显式按这个公式计算，而是「每处理到最后一个 stage（`stage_id == N-1`）就翻转一次」；两种写法得到的结果相同。以 `N = 3` 为例：

| 迭代 i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| `stage_id = i%3` | 0 | 1 | 2 | 0 | 1 | 2 | 0 | 1 | 2 |
| 第几轮（从 0 计） | 0 | 0 | 0 | 1 | 1 | 1 | 2 | 2 | 2 |
| `tma_phase` | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |

翻转发生在 `i = 2, 5, 8, …`，也就是每个 stage 都轮过一次之后；这与上表完全一致。

反过来，如果**每个迭代都翻转**，那么 `i = 1` 时 stage 1 的 barrier 才第一次被使用、parity 还是 0，线程却去等 parity 1。它会一直等到 parity 变成 1，而这要等这个 stage 第二次被使用；主循环正停在这里，第二次使用不会发生，于是死锁。这是软件流水线里最经典的一类 bug。

## 5.6 MMA 为什么只需要一个 mbarrier

```cpp
for (...) {
  load(iter_k + NUM_STAGES - 1);
  compute(iter_k);
  mbarrier_wait(mma_mbar_addr, mma_phase);
  mma_phase ^= 1;
}
```

`mma_mbars[1]` 每轮末尾都会被等待一次，phase 每轮翻转一次。它承担两件事：

1. **确认计算完成**：epilogue 执行 `tcgen05.ld` 之前，必须先确认累加器已经写完。
2. **释放 buffer**：下一轮的 `load(iter_k + NUM_STAGES - 1)` 要写的 stage 是 `(iter_k + 1 + N - 1) % N = iter_k % N`，正是 `compute(iter_k)` 刚读过的那个 buffer。因此必须在进入下一轮之前等到这条 MMA 完成。

也正因为只有 1 个 barrier，**MMA 与 MMA 之间是串行的**：所有 `tcgen05.commit` 都落到同一个 mbarrier 上，线程不可能在上一条 MMA 还没完成时再发下一条。所以 v3 能重叠的是 **TMA 与 MMA**，而不是 MMA 与 MMA。这正是 v4 要突破的限制：给 MMA 也配 N 个 mbarrier，让 TMA 和 MMA 各自在独立的 warp 中运行自己的循环。

## 5.7 循环的三段：预取、主循环与收尾

真实代码里的循环结构如下：

```cpp
const int num_iters = K / BLOCK_K;

// 预取前 N-1 个 stage
for (int i = 0; i < NUM_STAGES - 1; i++)
  load(i);

for (int iter_k = 0; iter_k < num_iters - NUM_STAGES + 1; iter_k++) {
  load(iter_k + NUM_STAGES - 1);   // 补满 N 个 stage 的预取
  compute(iter_k);
  mbarrier_wait(mma_mbar_addr, mma_phase);
  mma_phase ^= 1;
}

// 最后 N-1 个 stage 没有新数据可预取
for (int iter_k = num_iters - NUM_STAGES + 1; iter_k < num_iters; iter_k++) {
  compute(iter_k);
  mbarrier_wait(mma_mbar_addr, mma_phase);
  mma_phase ^= 1;
}
```

把真实代码与文章伪代码对照如下：

| | 文章伪代码 | matmul_v3.cu |
|---|---|---|
| 预取 | `for stage < NUM_STAGES: load(stage)`（N 个） | `i < NUM_STAGES - 1`（N−1 个） |
| 主循环 | 全部 `K / BLOCK_K` 次 | `num_iters - NUM_STAGES + 1` 次 |
| 收尾 | 没有 | 单独一个循环补最后 N−1 次 compute |

伪代码只是为了讲清结构，不能直接照抄。若按伪代码来写，最后一次 load 会越界：`iter_k` 取到 `num_iters - 1` 时，`load(iter_k + N - 1)` 要读第 `num_iters + N - 2` 个 K tile。真实代码把预取减到 N−1、主循环提前 N−1 次结束，把剩下的 compute 放进收尾循环，这样 `load` 的最大下标正好是 `num_iters - 1`。

这也回答了一个相关问题：同一时刻有几个 load 正在进行？`load(iter_k + N - 1)` 发出之后，迭代 `iter_k+1` … `iter_k+N-1` 对应的 load 都已发出但还没被消费，共 **N−1** 个；同时有 1 个 compute 在执行。这和文章的注释一致。

## 5.8 以 N=2 为例核对前几轮迭代

v3 默认用 `matmul_v3_launch<256, 128, 2>` 启动：`BLOCK_N = 256`、`BLOCK_K = 128`、`NUM_STAGES = 2`，也就是说 v3 默认只用了两份 buffer。下面列出前几轮的等待关系（`T[s]` 表示 stage s 的 TMA barrier，`M` 表示 MMA barrier）：

| 迭代 | load 写 stage | compute 等 | 发 MMA | 末尾等 | 说明 |
|---|---|---|---|---|---|
| 预取 | 0 | — | — | — | stage 0 的 load 还没完成 |
| 0 | 1 | `T[0] @0` | mma 0 | `M @0` | load(1) 与 mma(0) 重叠 |
| 1 | 0 | `T[1] @0` | mma 1 | `M @1` | 写 stage 0；mma 0 已在上一轮末尾结束 |
| 2 | 1 | `T[0] @1` | mma 2 | `M @0` | stage 0 第二次使用，parity 为 1 |
| 3 | 0 | `T[1] @1` | mma 3 | `M @1` | stage 1 第二次使用，parity 为 1 |

从上表里可以直接看出两条必须始终成立的条件：

- **TMA 写 stage s 之前，读 s 的 MMA 已结束**：迭代 1 写 stage 0 之前，迭代 0 末尾的 `M @0` 已经返回。
- **MMA 读 stage s 之前，写 s 的 TMA 已结束**：这一点靠等待 `T[s]` 来保证。

时间线如下（假设一次 load 比一次 MMA 短）：

```
        预取    迭代 0      迭代 1      迭代 2
TMA:  [ld 0] [ld 1]      [ld 2]      [ld 3]
MMA:         [=== mma 0 ===][=== mma 1 ===][=== mma 2 ===]
```

TMA 和 MMA 的方框并排出现，这就是软件流水线带来的重叠。注意 MMA 的方框之间**首尾相接**，这就是 5.6 说的串行限制。同时 TMA 在每段末尾都会空闲一段时间：只有两份 buffer 时，下一块要等 MMA 读完才能写入，没有第三块可以提前发起。按 5.1 的估算，load 本来就比 mma 短，这段空闲不影响吞吐。

## 5.9 shared memory 预算决定 NUM_STAGES

每个 stage 占用的字节数是：

```
(BLOCK_M + BLOCK_N) * BLOCK_K * sizeof(bf16)
```

下表按 `BLOCK_M = 128` 计算：

| BLOCK_N | BLOCK_K | 每 stage | N=2 | N=3 | N=4 |
|---|---|---|---|---|---|
| 256 | 256 | 192 KiB | 384 ✗ | ✗ | ✗ |
| 256 | 128 | 96 KiB | **192 ✓（v3 默认）** | 288 ✗ | ✗ |
| 128 | 128 | 64 KiB | 128 ✓ | 192 ✓ | 256 ✗ |
| 256 | 64 | 48 KiB | 96 ✓ | 144 ✓ | 192 ✓ |
| 128 | 64 | 32 KiB | 64 ✓ | 96 ✓ | 128 ✓ |

sm_100 上每个 block 能申请的动态 smem 上限约为 227 KiB（申请超过 48 KiB 时必须调用 `cudaFuncSetAttribute`）。默认的 192 KiB 已经接近上限，所以 `NUM_STAGES` 只能是 2。要增加 stage，只能减小 `BLOCK_N` 或 `BLOCK_K`，这是另一组取舍。

值得注意的巧合：v2b 使用 `BLOCK_K = 256` 的单 buffer，占用 `192 KiB`；v3 默认使用 `BLOCK_K = 128` 的双 buffer，也正好占用 `192 KiB`。**同样的 smem 预算，从一块大的 buffer 变成了两块一半大小的 buffer。**

这张表也能解释下一节的配置：v4 默认是 `<BLOCK_N=128, BLOCK_K=64, NUM_STAGES=7>`，`32 KiB × 7 = 224 KiB`，接近 227 KiB 的上限。v4 之所以能设 7 个 stage，是因为它同时缩小了 `BLOCK_N` 和 `BLOCK_K`。

## 5.10 结果，以及解读 benchmark 时的两个注意点

测试形状为 `M = N = K = 4096`：

| Kernel | TFLOPS | 相对 CuBLAS |
|---|---|---|
| CuBLAS（PyTorch 2.9.1 + CUDA 13） | 1506.74 | 100% |
| v2b（3D 128B TMA） | 695.43 | 46% |
| v3（pipelining） | 939.61 | 62% |

v3 比 v2b 快 35%。作者的评价是：*It's a good speedup (35%), but not as drastic as the previous one.*

两个注意点：

1. **35% 里混入了 tile 形状的变化。** 为了放下两个 stage，`BLOCK_K` 从 256 减到了 128。在同样不做软件流水线、只用单 buffer 的情况下，`BLOCK_K = 128` 的版本未必和 `BLOCK_K = 256` 一样快。文章没有给出这组对照实验，因此不能把 35% 全部归功于软件流水线。
2. **这 35% 来自把 TMA 隐藏起来，而不是来自 MMA 变快。** 按 5.1 的估算，v3 的 939 TFLOPS 已经接近「只剩 MMA」时的吞吐，说明 load 基本被隐藏了。要再往上，需要减少 MMA 本身的串行和发射开销，而不是继续增加 stage。

## 5.11 v3 还差什么

v3 的成绩是 CuBLAS 的 62%（939 / 1506）。差距不在有没有重叠，而在下面四个方面：

- **MMA 串行**：线程每轮都要等 MMA 完成，才能进入下一轮（5.6）。
- **所有线程都在忙等**：每轮 128 个线程都在对 `tma_mbar` 执行 `try_wait`（spin-wait），而真正发出指令的只有 1 个线程。
- **主循环里有分支**：`load` 和 `compute` 中各有一处 `if (warp_id == 0 && elect_sync())`，每轮都要判断一次。
- **epilogue 的写回没有合并访存**：仍然让每个线程直接写 16 字节到 global memory（第 3 节）。

v4 用 warp specialization 一次解决前三条：TMA warp 和 MMA warp 各自运行自己的循环，MMA 也配 N 个 mbarrier，于是 MMA 之间也能重叠。性能提升到 1208.83 TFLOPS。这是下一节的内容。

## 5.12 容易出错的地方

1. **TMA 和 MMA 共用同一个 mbarrier。** 在 v1/v2 里这样做没问题，因为执行严格串行；在软件流水线里则会导致 phase 错乱，最终死锁。
2. **phase 翻转的位置不对。** TMA 每个 stage 的 barrier 每 N 轮翻转一次，MMA 的那个 barrier 每轮翻转一次。翻转早了或晚了都会死锁。
3. **忘记「等 MMA 完成再复用 buffer」。** 少了末尾那次 `mbarrier_wait`，TMA 就可能覆盖 MMA 正在读的数据。这不一定立刻报错，但结果可能是错的。
4. **预取数量与循环边界对不上。** 要么让 `load` 越界，要么最后一个 tile 没有计算。另外这套写法要求 `num_iters >= N - 1`；`K / BLOCK_K` 小于 N−1 时，上界会变成 0 或负数，循环一次都不会执行。
5. **`stage_id` 忘了取模**，或者 smem 偏移漏掉了 `(A_size + B_size)`。
6. **以为 `__syncthreads()` 能等 MMA。** 它只保证所有线程都到达，不保证异步的 `tcgen05.mma` 已经执行完。v3 能省掉它，是因为所有线程都等待了 `mma_mbar`；到 v4 只有 MMA warp 等待，就必须再加一个 mainloop mbarrier，作者在这里出过错。
7. **以为 stage 越多越快。** stage 数量受 smem 上限约束；而且当 load 本来就比 mma 短时，多出来的 stage 主要是提高对抖动的容忍度。

## 5.13 读完本节应能回答的问题

1. v2 / v2b 为什么慢？因为只有一份 buffer，load 与 MMA 必须严格交替。1.35 这个数是用 v2b 和 v3 算的。
2. v3 相对 v2 改了哪几处？共有四处：smem 划分成 N 份、每个 stage 一个 TMA mbarrier、MMA 单独用一个 mbarrier、循环拆成预取 + 主循环 + 收尾。
3. A 和 B 为什么可以共用一个 mbarrier？因为一条 `expect_tx` 记录了 `A_size + B_size`。
4. `tma_phase` 为什么在 `stage_id == N-1` 时翻转？因为 `tma_phase(i) = (i/N) % 2`。
5. 为什么 MMA 只需要一个 mbarrier？因为每轮都要等它完成，MMA 与 MMA 自然串行；代价是两者无法重叠。
6. 为什么末尾必须等 MMA？因为下一轮的 load 要写入同一个 stage。
7. 默认 `NUM_STAGES` 为什么是 2？因为 192 KiB 的 smem 预算已经接近上限，再加一个 stage 就是 288 KiB。
8. v3 还差什么？前三条是 MMA 串行、所有线程忙等、循环内有分支，留到 v4。epilogue 写回没有合并访存，还在后面。

**一句话：软件流水线就是 N 份 buffer 加两个方向的同步。每个 stage 一个 TMA mbarrier，保证 MMA 读到新数据；一个 MMA mbarrier，保证 TMA 不会覆盖还在被读的 buffer。代价是 MMA 之间无法重叠；收益是 TMA 的耗时被 MMA 覆盖，速度是原来的 1.35 倍（快 35%）。**
