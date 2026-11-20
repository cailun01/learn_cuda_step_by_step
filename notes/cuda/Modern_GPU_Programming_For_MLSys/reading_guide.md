# 这本书重点看什么

这是阅读顺序，不是章节摘录。怎么验收一次改动，写在 [如何学习写 kernel](how_to_learn_writing_kernels.md)；从零开始按周走，见 [四周路线图](learning_path.md)；读 profile 的速查卡是 [NCU 速查](ncu_cheatsheet.md)。原书在 [中文目录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/index.md)（[英文目录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/en/index.md)）。

第三部分的 GEMM 阶梯，[tcgen05 for dummies](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md) 和 [Outperforming cuBLAS on B200](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) 已经有可运行的记录。那些章节用来对照，不必再做一份平行笔记。

## 重点看

隔几天再打开一份 kernel，先写这三句：**谁在等谁，多搬了哪一轮字节，哪个单元停着。** 三句还说得出来，再往下看；说不出来，就只回到能对上这三句的那一节。

写这三句之前，先确认两件事：这段时间在 kernel 的周期里，还是在 host、启动或路由上；慢的几个尺寸是不是同一个原因。变快要大于这一次运行的噪声，每个尺寸分开看。这两件事和后面的提问顺序，记在 [如何学习写 kernel](how_to_learn_writing_kernels.md)，问题全文在 [KERNELSEEK 的问题库](../cuda_agent/kernelseek/README.md) 第 11 节。

读完下面这些，要能不翻书说出来。说不出来的那一条，再回到对应章节，只补这一条。

**先判断卡在哪。** 算术强度是每搬运 1 字节完成多少运算。和 roofline 的拐点比较：访存受限就减少搬运的字节，计算受限就减少计算单元的等待。顺序是：先算强度，再对拐点，再量离上限还有多远。出处是 [Kernel 性能从何而来](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_performance/index.md)。斜线怎么从带宽和算术强度画出来，写在 [怎么画一张 roofline](how_to_draw_a_roofline.md)。这一章比后面的指令章更值得慢读，已有的 GEMM 笔记没有把这个判断顺序写出来。

**发出和完成是两件事。** warp 是调度单位。TMA 和 MMA 由一个线程发出，发出之后线程就返回。一块缓冲区有两道先后顺序：数据到达之后才能读，上一轮用完才能覆盖。mbarrier 管这两道。

**流水线用来掩盖等待。** 多级 shared memory、TMEM 和 warp specialization 会多占资源，SM 上能同时驻留的 CTA 变少。load `k+1`、计算 `k`、写回 `k-1` 同时进行时，TMA、Tensor Core 和写回路径不必轮流空着。内存访问不规则、组不出这种流水线时，才靠更多驻留 warp 掩盖延迟。看一个 kernel 时，看这几个单元是否持续在工作。

**每次只去掉一种空闲。** 普通线程把 tile 拷进 shared memory，换成 TMA；加上流水线，让加载和计算重叠；加上 warp specialization，让等待数据或执行 epilogue 的线程不再挡住另一条流水线；再加上 2-CTA、persistent kernel、Cluster Launch Control，处理重复搬运、每块输出一次 prologue，以及最后一波填不满。某一步暂时不加速是正常的，它可能只是给下一步的重叠准备结构。

**布局是和硬件的约定。** Tensor Core 按固定形状读。描述符填写这个形状在第 0 行上的起点。地址没有落在这个形状上，就会发生 bank conflict，或者多搬字节。128 字节怎么划分、描述符的哪一位，用到再查。

**容量按块分配。** shared memory 的容量决定 stage 数。TMEM 的列数决定能同时留下几块累加器。L2 的容量决定哪些边长会从调度改动中得到收益。SM 数和 cluster 数决定最后一波是否还有空闲的 SM。因此同一改动可以在 2048 上不动，只在 8192 和 16384 上出现。

**先对答案，再看 profile。** `phase` 或到达计数错误时，线程会一直等待，计时显得特别慢。布局错误时，输出会悄悄算错，kernel 仍然可以很忙。单元空闲表示同步关系是对的，只是重叠不够。

## 和已有笔记对照着看

对照时只看一件事：这一章把上面哪一条说清楚了，已有笔记里的哪一版去掉了这一种等待、多余字节或空闲。

| 书 | 已有材料 | 对照时看什么 |
|---|---|---|
| [Kernel 性能从何而来](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_performance/index.md) | [Outperforming 的四档表](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md) | 书给出判断顺序和 occupancy 的取舍。四档表是例子：2048 从 v4 起吞吐停住，8192 和 16384 才随调度继续变化 |
| [GPU 执行模型](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_background/index.md) | [v1 的 K 循环](../cuda_blog/Outperforming_cuBLAS_on_B200/1_v1_initial_kernel.md) | 书讲 warp 和异步返回。v1 里只有 warp 0 中 `elect_sync()` 选出的线程发出 TMA 和 MMA；`mbarrier_wait` 在这个 `if` 外面，CTA 中每个线程都等 |
| [数据布局及其记号](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_data_layout/index.md)、[Tensor Core 数据布局的演进](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_layout_generations/index.md) | [128 字节 swizzle](../cuda_blog/tcgen05_for_dummies/4_128_byte_swizzling.md)，以及 v1 里 `k1`、`k2` 两段偏移 | 记住地址要落在固定形状上。128 字节的具体切法和第 0 行每次加 32 字节，用 swizzle 笔记。演进一章留着查某一代的布局，这一遍不背 |
| [异步数据搬运：TMA](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tma/index.md) | [TMA 与 mbarrier](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)，[Colfax 的 TMA 教程](../colfax_research/Mastering_the_NVIDIA_TensorMemoryAccelerator/Mastering_the_NVIDIA_Tensor_Memory_Accelerator.md)，v1 | 书把换成 TMA 放在优化阶梯的第一次跃升。tcgen05 笔记和 Colfax 教程讲指令和 Tensor Map。v1 有 2D 分段和 3D 一次拷贝两种发出方式，博客测的是 3D |
| [Blackwell Tensor Core：`tcgen05.mma`](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tensor_cores/index.md) | [tcgen05 指令](../cuda_blog/tcgen05_for_dummies/3_decipher_tcgen05.md) | 书讲这条指令在流水线中的位置，以及一条 MMA 沿 K 覆盖多少元素。指令字段以 tcgen05 笔记为准，用到再查 |
| [Tensor Memory（TMEM）](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_tmem/index.md) | [v1 的 TMEM 一节](../cuda_blog/Outperforming_cuBLAS_on_B200/1_v1_initial_kernel.md)，[Colfax Blackwell GEMM 第 1 部分](../colfax_research/CUTLASS_Tutorial/Blackwell_GEMM/CUTLASS_Tutorial_part1_Writing_GEMM_Kernels_Using_Tensor_Memory_for_NVIDIA_Blackwell_GPUs.md) | 记住 128 行 × 512 列、一块 `128×256` 的 FP32 累加器占一半，所以能放两块。分配和释放要成对出现。列地址的细节用到再查 |
| [异步协作：mbarrier](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_async_barriers/index.md) | [TMA 与 mbarrier](../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)，[acquire / release](../cuda_blog/tcgen05_for_dummies/2_acquire_release.md)，v1 | 书讲它怎样串起 load `k+1`、计算 `k`、写回 `k-1`。v1 用同一个 mbarrier 的两个相位，先等 TMA，再等 MMA。相位写反时线程会一直等，查法见书的[调试附录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/debugging_warp_specialized.md) |
| [Cluster Launch Control](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_clc/index.md) | [v8](../cuda_blog/Outperforming_cuBLAS_on_B200/8_v8_clc.md) | 书讲 `try_cancel` 和 16 字节响应。v8 给出四个边长上的结果：8192 超过 cuBLAS，2048 略降。Stream-K 处理同一类最后一波问题，材料在 [Colfax Hopper 第 3 部分](../colfax_research/CUTLASS_Tutorial/Hopper_GEMM/CUTLASS_Tutorial_part3_Persistent_Kernels_and_Stream-K.md)，读 CLC 时先不打开 |
| [构建 Tiled GEMM](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_basics/index.md)、[使用 TMA 为 GEMM 建立 Pipeline](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_async/index.md)、[使用 Warp Specialization 和 Cluster 扩展 GEMM](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_gemm_advanced/index.md) | [v1](../cuda_blog/Outperforming_cuBLAS_on_B200/1_v1_initial_kernel.md) 到 [v8](../cuda_blog/Outperforming_cuBLAS_on_B200/8_v8_clc.md)，[流水线](../cuda_blog/tcgen05_for_dummies/5_pipelining.md)、[warp specialization](../cuda_blog/tcgen05_for_dummies/6_warp_specialization.md)、[2-SM](../cuda_blog/tcgen05_for_dummies/7_2sm_mma.md)、[persistent kernel](../cuda_blog/tcgen05_for_dummies/8_persistent_kernel.md) | 不要逐版重写。书和 gau-nernst 把 2-SM 放在流水线和 warp specialization 之后；Paul Chan 把 2-CTA 放在流水线之前。两种顺序各自去掉什么，用 [Outperforming README 末尾的对照表](../cuda_blog/Outperforming_cuBLAS_on_B200/README.md)。读每一版时只问：去掉的是等待顺序、多余字节，还是空闲单元 |
| [Flash Attention 4](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/chapter_flash_attention/index.md) | 目前没有对应的 kernel 笔记 | GEMM 的测量和预期一致之后再读。先画 QK MMA、softmax、PV MMA、correction 谁在等谁。`S`、`P`、`O` 在 TMEM 中交接，softmax 在 CUDA Core 上。Colfax 的 FlashAttention-2 / FlashAttention-3 是 Hopper 上的另一条实现，等要离开 Blackwell 时再看 |

第二部分 TIRx 先不读。书中示例用 TIRx 写出硬件选择；能改、能测的代码在 [blackwell_gemm](https://github.com/Better-Call-Paul/blackwell_gemm) 的 CUDA 里。

附录里，性能测量怎么读，写在 [怎么读一份 profile](how_to_read_a_profile.md)，原文是 [GPU Kernel 性能测量与分析](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/benchmarking_gpu_kernels.md)。[warp-specialized kernel 的调试](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/debugging_warp_specialized.md) 用来区分 kernel 停住和单元空闲。TIRx 语言参考和编译器内部机制，等真的改 TIRx 时再打开。

Hopper 的 WGMMA、流水线和 persistent kernel 在 [Colfax Hopper GEMM](../colfax_research/CUTLASS_Tutorial/Hopper_GEMM/CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md) 三篇。那是这条 Blackwell 路径走完之后的材料，这一遍不打开。
