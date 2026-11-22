# 从零到能验收：四周路线图

这份文档只解决一件事：**从"一点 CUDA 都不会"走到"能判断一段 kernel 慢在哪里"**。四周之后交给 [在 AI 时代如何学习写 kernel](how_to_learn_writing_kernels.md)，那份文档从"已经有一个能跑、结果正确的 v1"开始。

阅读顺序见 [这本书重点看什么](reading_guide.md)。原理部分这里不重复。

## 为什么入门难

写错语法，编译器报错。**写得慢，没有任何报错。** 代码能跑、结果也对，就是比应有的速度慢十倍，而且没人告诉你慢在哪。

所以顺序不是"先学写 kernel"，而是**先学看，再学改，最后学造**：

| 阶段 | 能力 | 材料 |
|---|---|---|
| 看得见 | 会计时、会算上限、会读 profile 里的三个数（占满没有、算还是搬、算力真用满没有） | [怎么读一份 profile](how_to_read_a_profile.md)、[怎么画一张 roofline](how_to_draw_a_roofline.md) |
| 改得动 | tile、合并访存、shared memory、双缓冲 | 第 3 周的三级跳（朴素 → 分块 → 双缓冲） |
| 造得起 | TMA、tcgen05、swizzle、描述符 | [tcgen05 for dummies](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)，用到再查 |

多数教程从第三行开始讲，所以难。不是读者不聪明，而是顺序反了。

## 第 1 周：把仪表盘装上

**任务 1.1 跑通与对答案。** 写 vector add，再写朴素 matmul。不追求快。每个都和 torch 的对应实现逐元素对比，确认输出一致。

**任务 1.2 计时。** 用 CUDA events 给 kernel 计时：warm-up 若干次，重复 20 次，取中位数；每次采样前刷一遍 L2。记录 kernel-only 时间，不含 host 分配与传输。可直接套用的骨架与判据见 [怎么给一个 kernel 计时](how_to_time_a_kernel.md)。

**任务 1.3 算上限。** 对 vector add 算带宽上限（字节数 ÷ 带宽），对 matmul 算算力上限（FLOPs ÷ 峰值），并算出算术强度，和拐点比较。

**验收**：能说出下面两句，并知道自己离上限差多少。

- "vector add 达到带宽的 X%。"
- "2048 方阵 matmul 达到峰值的 Y%，算术强度在拐点右边。"

X 是 60% 可以接受；若是 20%，要能判断问题出在没合并访存，还是 grid 太小。上限怎么算见 [怎么画一张 roofline](how_to_draw_a_roofline.md)。

## 第 2 周：读第一份 profile

用 Nsight Compute 的 `basic` 采集，只对一个 kernel 采一次。按 [怎么读一份 profile](how_to_read_a_profile.md) 的三处读，看完就停；具体操作与字段速查看 [NCU 速查](ncu_cheatsheet.md)。

1. `Waves Per SM` 接近 1 或不到 1：工作太少，先改启动数量，先别分析 kernel 内部。
2. 看 `SpeedOfLight` 三栏：计算侧更忙，还是访存侧更忙。
3. 计算栏高不等于算力吃满：看发指令的位置是不是空的。

**任务**：拿 torch 的一个 op（layernorm、softmax、一次 matmul 都行）采一份报告，写出下面三句判断：

- 谁在等谁。
- 多搬了哪一轮字节。
- 哪个单元停着。

**验收**：三句判断写得出来，并且每个都能从报告里指出对应的数。写不出来，就回到能对上这三句的那一节，不要继续往下读。

这一周的阅读材料最短，也最容易被跳过。跳过它，后面所有优化都会变成猜。

## 第 3 周：GEMM 三级跳

朴素实现 → 共享内存分块 → 加一点双缓冲。**每改一版，先写下预言，再测。**

预言的格式固定：

> 这一版从 A% 涨到 B%，因为每个元素少读 C 次、多算了 D 次。

**验收**：预言与实测的比值在两倍以内（预测 20%、实测落在 10%–40% 之间都算过）。

- 预言 20%，实测 6%，说明模型错了，回头找哪一条假设不成立；
- 预言 20%，实测 18%，说明你已经能解释这个 kernel 的时间花在哪。

能把误差压在两倍以内，说明你对硬件的模型是对的，而不是碰巧编译出了一段快代码。这比写得多重要。

## 第 4 周：接上已有的材料

两条线，按兴趣选一条，不要都做：

1. **Blackwell 的一条完整记录**：[Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) 有 v1 到 v8 的可运行实现。挑两版对比，用第 2 周那三句判断解释差异，不要重写。
2. **机制入门**：[tcgen05 for dummies](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md) 从 TMA 与 mbarrier 讲到 2-SM MMA、persistent kernel。

**验收**：拿到两版实现，不看注释也能说出"第二版减少了哪一类等待"。

到这里，[在 AI 时代如何学习写 kernel](how_to_learn_writing_kernels.md) 的那套验收流程就能用上了：先对答案，再看事先写下的计数器，最后确认瓶颈是否转移。

## 到什么程度算够

不要用"读完了哪些章节"衡量，用下面三条：

1. **给一个 kernel 和它的耗时，能在 15 分钟内说出上限在哪、差在哪一类原因。**（roofline 与三处 profile）
2. **给一段 agent 写的 kernel，能设计一个实验来证伪它的某个说法。** 例如"你说到上限了，那这条界的周期预算差多少"。
3. **给一次性能提升，能判断是真提升还是噪声或口径问题。** 重复次数、噪声带、kernel-only 还是端到端。

这三条都过，入门就算完成。过不了，缺哪一条就补哪一条，不必从头再学。

这三条和 [KERNELSEEK 的问题库](../cuda_agent/kernelseek/README.md) 第 11 节是同一件事：问题能不能被测量回答。那 101 条按"先确认差距在不在 kernel 里"的顺序排列，可以当自测清单。

## 用 AI 写 kernel 的规矩

分工写在 [在 AI 时代如何学习写 kernel](how_to_learn_writing_kernels.md) 的那张表里。这里只补四条容易踩的：

**不要让 AI 决定测什么。** 让它写代码可以，让它定验收标准不行：它天然会挑自己容易达成的目标。目标要写成可判定的谓词（一个程序能算出真假的判断），例如"每个场景都不低于 1.0 倍且全部正确"，而不是"尽量优化"。

**每次让它写，同时向它要验收条件。** 让它给出：正确性怎么验、性能对谁比、预期达到多少、怎么排除噪声。给不出这四项，说明它没想清楚，先让它想。

**警惕相对百分比。** "提升了 30%"要问相对谁：相对上一次自己，还是相对上限？前者意义不大。

**一次只改一个原因。** 一次改多处，即使变快也不知道是哪一条起了作用，下次无法复用。

## 常见的坑

| 现象 | 原因 | 先做什么 |
|---|---|---|
| 时间忽快忽慢 | 没锁频、没刷 L2、没做 warm-up | 固定计时流程，重复取中位数 |
| 改了半天没变化 | 卡在 host、launch 或路由上 | 先确认时间在不在 kernel 里 |
| 只有小尺寸变快 | 改动只对尾波（最后一批 block 填不满 SM）或缓存有效 | 按尺寸分开看，不要看几何平均 |
| 报告里计算栏很高 | 线程在等数据，算力并没有用满 | 看发指令的位置是否为空 |
| 输出算错但没报错 | 布局、同步或掩码写错 | 逐元素对答案；对不上就合成一个 checksum 再比 |
| 整体就很慢 | grid 太小，GPU 没被占满 | 先看 `Waves Per SM`，再改 kernel 内部 |

## 材料索引

| 文档 | 什么时候用 |
|---|---|
| [怎么给一个 kernel 计时](how_to_time_a_kernel.md) | 第 1 周，任务 1.2 的骨架与判据 |
| [怎么画一张 roofline](how_to_draw_a_roofline.md) | 第 1 周，算上限与拐点 |
| [怎么读一份 profile](how_to_read_a_profile.md) | 第 2 周及以后，读三个数 |
| [NCU 速查](ncu_cheatsheet.md) | 第 2 周起，profile 时开着；含三次练习与 GUI 读法 |
| [这本书重点看什么](reading_guide.md) | 需要按章查原理时 |
| [在 AI 时代如何学习写 kernel](how_to_learn_writing_kernels.md) | 第 4 周起，改动怎么验收、怎么和 AI 分工 |
| [tcgen05 for dummies](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md) | 开始接触 Blackwell 机制时 |
| [Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) | 需要一份可对照的 v1–v8 实现时 |
| [Complete GPU Profiling Guide](../cuda_blog/Eng_nsight_compute_guide.md) | 字典，1032 行，遇到"计算受限但上不去"时查 |
| [KERNELSEEK 的问题库](../cuda_agent/kernelseek/README.md) | 想知道"该问什么"时，第 11 节 |
