# 在 AI 时代如何学习写 kernel

Modern_GPU_Programming_For_MLSys 这份计划先只覆盖 NVIDIA Blackwell 上的 dense GEMM，然后是 Flash Attention。可运行的代码用 CUDA。书里的示例语言是 TIRx，第二部分以 TIRx 为主，先不读。先在这条路径上学会做诊断，再迁到 Hopper 的 WGMMA、RMSNorm 和 decode 这类以访存为主的融合，以及 grouped GEMM。

从零开始的前四周按 [四周路线图](learning_path.md) 走；那份文档到「有一份能跑的 v1」为止。

学习时要能独立判断一段 kernel 慢在哪里，以及一次改动是否针对了这个原因。指令字段不必先记住。进入「AI 修改、人验收」之前，要先有一份能运行、结果正确的 v1。[tcgen05 for dummies](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md) 和 [Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) 已经在一条 bf16 GEMM 上用过这套诊断。

[Modern GPU Programming For MLSys](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/index.md)（[英文目录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/en/index.md)）的第一部分讲这些原理。第二部分介绍 TIRx。第三部分和第四部分分别用 GEMM 和 Flash Attention 各完整讲一次。

## 要掌握的原理

**先算上限。** 上限是这次计算最短能用的时间，换成吞吐就是最高能到多少。完成全部运算至少要花的时间，等于运算次数除以芯片算力。搬完最少字节至少要花的时间，等于最少字节除以芯片带宽。这两个时间里较长的一个就是最短时间，因为计算不可能比其中任何一个更快。

**发出和完成是两件事。** TMA 和 MMA 都是异步的。mbarrier 用来保证这两件事按顺序发生：（1）数据到达之后才能读；（2）上一轮用完这块缓冲区之后，下一轮才能覆盖它。

**先把现象归到一类原因，再选择改法。** 原因有三类：等待顺序、多余字节、空闲单元。空闲单元也包括最后一波里没有分到输出块的 SM。

| 现象 | 原因类型 | 改法 |
|---|---|---|
| TMA 和 MMA 轮流等待同一块缓冲区 | 等待顺序 | 流水线、双缓冲 |
| 同一个 warpgroup 在等待数据或执行 epilogue，另一条流水线无法同时前进；或者发出指令的线程没有时间发出下一条指令 | 空闲单元 | warp specialization |
| 流水线中尚未完成的 tile 太少，不足以掩盖搬运的等待 | 等待顺序 | 增加 stage 数，或缩小 tile |
| 实际搬运的字节多于算出的下限 | 多余字节 | 复用已经在片上的数据（更大的 tile，或 2-SM 共用一份 B）；改变布局（swizzle、TMA 的宽度）；改变调度，使 L2 能再次用到同一行 A 或同一列 B |
| 最后一波的输出块少于 SM 数，或同一波中各 SM 的完成时间不同 | 空闲单元 | persistent kernel、Cluster Launch Control |

**硬件资源按固定大小划分。** shared memory 的容量决定能放几个 stage。TMEM 有 512 列，决定两块累加器能否同时放在 TMEM 里。L2 的容量决定哪些矩阵边长会受到调度改动的影响。SM 数和 cluster 数决定最后一波是否还有空闲的 SM。

这条原理要用问题规模来检验。[Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) 里，2048 从 v4 起吞吐不再提高；8192 和 16384 才随着 Hilbert 调度和 Cluster Launch Control 继续变化。验收时要事先写明预期出现在哪个尺寸。

## 每一次改动怎么验收

动 kernel 之前，先写明这段时间花在哪里。它可能在 kernel 的周期里，也可能在 host、启动、路由，或每次调用都重新建立的描述符上。[怎么读一份 profile](how_to_read_a_profile.md) 里，`Waves Per SM` 接近 1 或不到 1 时，先看启动的 block 够不够，先不要改 kernel 内部。慢的几个尺寸先按原因分组：同一原因的放在一起改，原因不同的分开改。完成条件按每个尺寸分开写。几何平均可以掩盖一个仍然落后的尺寸。一次变快，要大于这一次运行测到的噪声，并且在事先写明的那些尺寸上仍然成立。

先和参考实现逐个元素对比输出。做不到逐个对比时，把本次输出的全部分量合成一个数，再和一次已知正确的输出合成的数比较。这个数叫 checksum，常见做法是把所有元素相加。两个数不同，说明输出算错了，但看不出错在哪一个元素。答案正确之后，再看 Nsight Compute。四条原理说明报告里该问什么；计数器怎么读，见 [怎么读一份 profile](how_to_read_a_profile.md)；打开 NCU 时对照的速查卡是 [NCU 速查](ncu_cheatsheet.md)。

kernel 停住和单元空闲要分开记录。`phase` 和应当等待的相位不一致，或者 mbarrier 的到达计数错误，线程会一直等待，计时会显得特别慢。这是同步关系写错了。单元空闲指同步关系正确，但重叠不够，本该工作的单元停了下来。TMEM 或 shared memory 的布局错误时，输出会在没有报错的情况下算错。Flash Attention 的 rescaling 或 mask 错误时，输出是错的，计算单元的占用率仍然可以很高。同步关系的查法见 [调试 Warp-Specialized Kernels](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/debugging_warp_specialized.md)。

每一次改动开始前写下三个问题：

1. 现在空闲的单元是哪一个，或多出来的字节来自哪一次搬运。
2. 改完后哪个计数器应该变化，在哪个问题规模上应该变化。调度和 L2 的改动，要写明 2048 可以不变、8192 或 16384 应该变化。
3. 改完之后，空闲应当出现在哪一个单元上。

三句都与测量一致，这一次改动才算完成。总时间变短，仍要核对这次改动是否针对了事先写下的那个原因。AI 生成的 kernel 最常在三处出错：等待顺序写反，多搬一次操作数，以及 epilogue 期间 TMA 和 Tensor Core 停止工作。

| 层 | 谁做 | 原因 |
|---|---|---|
| 上限、谁在等待、这次改哪一类原因 | 人 | 这里最容易改到别的原因上 |
| 指令字段、swizzle 的位、`phase` 的初值、描述符 | AI 起草，用到时再查 | 这些字段也经常填错，采用之前要核对 |
| 对答案、对计数器、确认瓶颈是否转移 | 人 | 总时间变短，仍可能没有针对事先写下的原因 |

提示词写这次要回答的问题：现在空闲的是哪个单元，或多出来的字节来自哪一次搬运，并用哪个数字回答；这次只改这一个原因。stage、tile 和 epilogue 留到后面各自的一次改动。一次改多处时，无法知道是哪一条原理起了作用。改法清单，以及事先把 profiler 收成的一句结论，先不放进提示词。问题按什么顺序问，见 [KERNELSEEK 的问题库](../cuda_agent/kernelseek/README.md) 第 11 节。那一节按「时间在不在 kernel 里、上限是哪一条、哪一个单元超出周期预算」排列。其中 72 条来自公开资料，作者的 agent 还没有用过；翻的时候当作问题清单，不当作已经验证的改法。

## 用到再查的细节

上面几条原理在每一代硬件上都有具体写法。`BK / 64`、shared memory 描述符只填写第 0 行的地址、`phase ^ 1`、只有 `elect_sync()` 选出的一个线程能发出指令，这些字段等到用到时再查，也是 AI 最常填错的地方。第一部分里 Tensor Core 数据布局的演进、TMEM 的列地址、CLC 返回的 16 字节，也属于用到再查的内容。读这些内容时，先确认该机制减少的是哪一种等待，或少搬运的是哪一类字节。写到对应指令时，再回到笔记或书里查字段。

Stream-K 和 Cluster Launch Control 处理的是同一类现象：最后一波的输出块少于 SM 数，或各 SM 的完成时间不同。读 Cluster Launch Control 时先不读 Stream-K。遇到还要把 K 方向拆开、才能让各 SM 的工作量彼此接近时，再查 Stream-K。

## 怎么读这本书

书的示例代码都是 TIRx。在本书之外，其他的可运行代码是 [blackwell_gemm](https://github.com/Better-Call-Paul/blackwell_gemm) 的 CUDA，所以第二部分关于 TIRx 的可以先不读。第一部分用来查原理和名词，第三部分用来做实验。不必先读完整本书再开始改代码。

第一部分的每一章只回答一个问题：这一章减少的是哪一种等待，或者少搬运的是哪一类字节；哪个性能计数器能够显示这个变化。计数器的读法见 [怎么读一份 profile](how_to_read_a_profile.md)。

| 章节 | 对应的原理 |
|---|---|
| [GPU 执行模型](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_background/index.md) | 哪个线程在发出指令，哪个线程在等待 |
| [Kernel 性能从何而来](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_performance/index.md) | 先算上限，再把现象归到等待顺序、多余字节或空闲单元 |
| [数据布局及其记号](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_data_layout/index.md)、[Tensor Core 数据布局的演进](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_layout_generations/index.md) | 硬件按固定形状读取数据，地址要落在这个形状上。布局同时决定搬运的字节数和 TMA 的宽度 |
| [异步数据搬运：TMA](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tma/index.md)、[异步协作：mbarrier](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_async_barriers/index.md) | 发出和完成是两件事。同步写错时 kernel 会停住，查法见[调试附录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/debugging_warp_specialized.md) |
| [Blackwell Tensor Core：`tcgen05.mma`](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tensor_cores/index.md)、[Tensor Memory（TMEM）](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tmem/index.md) | 累加器占用 TMEM 的哪些列，一条 MMA 沿 K 覆盖多少元素 |
| [进阶调度：Cluster Launch Control](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_clc/index.md) | 最后一波的空闲 SM，以及同一波中各 SM 的完成时间不同 |

第三部分使用仓库里已有的实现，不必逐个版本重写。[构建 Tiled GEMM](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_basics/index.md)、[使用 TMA 为 GEMM 建立 Pipeline](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_async/index.md)、[使用 Warp Specialization 和 Cluster 扩展 GEMM](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_advanced/index.md) 这三章中的改动，在 `src/kernels/kernel_v1.cu` 到 `kernel_v8.cu` 里已经有可运行的实现，笔记在 [Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md)。可以让 AI 按照笔记中的某一个版本修改这份 kernel，提示词里只写这一次要改的那一个原因。验收按上一节的顺序进行：先对答案，再看事先写下的计数器和问题规模。

[Flash Attention 4](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_flash_attention/index.md) 用来检查这套诊断在没有 GEMM 版本对照时是否仍然能用。GEMM 的测量结果与预期一致之后，先自己画出四段工作谁在等谁：QK MMA、softmax、PV MMA、correction。`S`、`P`、`O` 放在 TMEM 里，softmax 在 CUDA Core 上执行，QK MMA 和 PV MMA 都要等它完成。然后指定其中一段等待，让 AI 只改这一处，再用改动前写下的三句来验收。这一次没有 v1 到 v8 的对照答案。
