
# [CUDA 中的高效 GEMM](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/efficient_gemm.md)

CUTLASS 实现了在 [CUTLASS: Fast Linear Algebra in CUDA C++](https://devblogs.nvidia.com/cutlass-linear-algebra-cuda/) 和 [CUTLASS GTC2018 演讲](http://on-demand.gputechconf.com/gtc/2018/presentation/s8854-cutlass-software-primitives-for-dense-linear-algebra-at-all-levels-and-scales-within-cuda.pdf) 中描述的分层阻塞结构(blocked structure)。

## 分层结构

计算矩阵乘法的基本三重嵌套循环可以通过分块和分片来匹配硬件中的并发性、内存局部性和并行编程模型。在 CUTLASS 中，GEMM 被映射到 NVIDIA GPU 上，其结构由以下嵌套循环表示：

```c++
for (int cta_n = 0; cta_n < GemmN; cta_n += CtaTileN) {                     // for each threadblock_y           } threadblock-level concurrency
  for (int cta_m = 0; cta_m < GemmM; cta_m += CtaTileM) {                   //    for each threadblock_x        }

    for (int cta_k = 0; cta_k < GemmK; cta_k += CtaTileK) {                 //       "GEMM mainloop" - no unrolling
                                                                            //                       - one iteration of this loop is one "stage"
                                                                            //
      for (int warp_n = 0; warp_n < CtaTileN; warp_n += WarpTileN) {        // for each warp_y                  } warp-level parallelism
        for (int warp_m = 0; warp_m < CtaTileM; warp_m += WarpTileM) {      //    for each warp_x               }
                                                                            //
          for (int warp_k = 0; warp_k < CtaTileK; warp_k += WarpTileK) {         //       fully unroll across CtaTileK
                                                                            //         - one iteration of this loop is one "k Group"
                                                                            //
            for (int mma_k = 0; mma_k < WarpTileK; mma_k += MmaK) {         // for each mma instruction         } instruction-level parallelism
              for (int mma_n = 0; mma_n < WarpTileN; mma_n += MmaN) {       //    for each mma instruction      }
                for (int mma_m = 0; mma_m < WarpTileM; mma_m += MmaM) {     //        for each mma instruction  }
                                                                            //
                  mma_instruction(d, a, b, c);                              //            TensorCore matrix computation

                }   // for mma_m
              }   // for mma_n
            }   // for mma_k

          }   // for warp_k
        }   // for warp_m
      }   // for warp_n

    }   // for cta_k
  }   // for cta_m
}   // for cta_n
```

此分块嵌套循环针对以下对象之间的并发性进行了优化：

- 线程块（threadblocks），
- 线程束（warps），以及
- CUDA 和 Tensor Cores。

它利用了以下存储器的局部性：
- 共享内存（shared memory）和
- 寄存器（registers）。

下图展示了在此结构中数据流动的方式。

这是 CUTLASS 所体现的分层 GEMM 计算。每个阶段描绘了一层嵌套分块，对应于 CUDA 执行模型中的一个并发层以及内存层次结构中的一层，从左到右逐渐细化。

![ALT](https://github.com/NVIDIA/cutlass/raw/v3.8.0/media/images/gemm-hierarchy-with-epilogue.png "CUDA 中的分层 GEMM")

### 线程块级 GEMM (threadblock-level GEMM)

每个线程块通过迭代加载输入矩阵的分片并计算累积矩阵乘积来计算其输出 GEMM 的部分。在线程块级别，数据从全局内存中加载。分块策略对于实现效率至关重要。然而，程序员必须平衡多个相互冲突的目标。较大的线程块意味着从全局内存中提取的次数减少，从而确保 DRAM 带宽不会成为瓶颈。

然而，大的线程块分片可能不匹配问题的维度。如果 GEMM 的 _M_ 或 _N_ 维度较小，则线程块中的某些线程可能不会执行有意义的工作，因为线程块可能会部分超出问题的边界。如果 _M_ 和 _N_ 都较小而 _K_ 较大，则此方案可能会启动相对较少的线程块，并且无法充分利用 GPU 中的所有多处理器。如[并行化归约](efficient_gemm.md#parallelized-reductions)部分所述，优化性能的策略会将 GEMM 的 K 维度划分为多个线程块或多个线程束。这些线程块或线程束并行计算矩阵乘积；然后将结果归约为最终结果。

在 CUTLASS 中，线程块分片的维度被指定为 `ThreadblockShape::{kM, kN, kK}`，可以对其进行调整以针对目标处理器和GEMM问题的维度专门化 GEMM 计算。


### 线程束级 GEMM (Warp-level GEMM)

线程束级 GEMM 映射到 CUDA 执行模型中的线程束级并行性。线程块中的多个线程束从共享内存中提取数据到寄存器并进行计算。线程束级 GEMM 可以通过 TensorCores 发出 [mma.sync](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) 或 [wmma](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-wmma-mma) 指令实现，或者通过向 CUDA 核心发出线程级矩阵计算实现。

为了达到最佳性能，访问共享内存时应避免bank冲突。为了最大限度地提高线程束内的数据重用率，应选择较大的线程束级 GEMM 分片。

### 线程级 GEMM (Thread-level GEMM)

在最低级别的分块中，每个线程负责处理一定数量的元素。线程无法访问彼此的寄存器，因此我们选择了一种组织方式，使得寄存器中保存的值可以被多次数学指令复用。这导致了线程内部的 2D 分片结构，其中每个线程向 CUDA 核心发出一系列独立的数学指令，并计算累积的外积。

SGEMM（单精度浮点矩阵乘法）、IGEMM（整数矩阵乘法）、HGEMM（半精度浮点矩阵乘法）和 DGEMM（双精度浮点矩阵乘法）通过线程级矩阵乘法过程发出的 SIMT（单指令多线程）数学指令来计算。

## 后处理阶段（Epilogue）

上述代码仅关注矩阵乘法计算 **C = AB**，其结果存储在线程块中每个线程的寄存器中。输出分片中逻辑元素到每个线程的映射是为了最大化矩阵乘法计算的性能，但不会导致对全局内存的高效、合并加载和存储。

后处理阶段是一个单独的步骤，在此阶段中，线程通过共享内存交换数据，然后以高效的条纹访问模式协同访问全局内存。这也是线性缩放和其他逐元素操作可以方便地计算的阶段，使用矩阵乘积的结果作为输入。

CUTLASS 定义了一些典型的后处理操作，例如线性缩放和裁剪，但也可以使用其他设备端函数调用运算符来执行自定义操作。

## 优化

上述分层结构为 NVIDIA GPU 的 CUDA 执行模型和 CUDA/Tensor Cores 提供了高效的映射。以下部分描述了在设计空间的所有角落获得峰值性能的策略，尽可能最大化并行性和利用数据局部性。


### 流水线（Pipelining）

阻塞结构要求每个 CUDA 线程的寄存器分配大量的存储空间。累加器元素通常至少占用线程总寄存器预算的一半。因此，与其它类型的 GPU 工作负载相比，并发线程、线程束和线程块的数量（即占用率）相对较低。这限制了 GPU 通过上下文切换到 SM 中的其他并发线程来隐藏内存延迟和其他停滞的能力。

为了缓解内存延迟的影响，CUTLASS 使用 *软件流水线* 来重叠线程中的内存访问与其他计算。CUTLASS 通过在以下范围内进行双重缓冲来实现这一点：


- **线程块范围的共享内存分片**：在共享内存中分配两个分片。一个用于为当前矩阵操作加载数据，另一个分片用于缓冲从全局内存加载的数据，以供下一次主循环迭代使用。
- **线程束范围的矩阵片段**：在寄存器中分配两个片段。一个片段在当前矩阵计算期间传递给 CUDA 和 Tensor Cores，另一个片段用于接收共享内存提取返回值，以供下一个线程束级矩阵操作使用。

下图说明了 CUTLASS GEMM 中使用的高效流水线主循环体。

![ALT](https://github.com/NVIDIA/cutlass/raw/v3.8.0/media/images/software-pipeline.png "CUTLASS 中的软件流水线")

### 线程块光栅化（Threadblock Rasterization）

为了最大限度地重用最后一级缓存中的数据，CUTLASS 定义了几个函数来影响线程块到 GEMM 问题逻辑分区的映射。这些函数将连续启动的线程块映射到分区 GEMM 问题的紧凑二维区域，以增加它们在同一时间访问相同全局内存分片的概率。

一些函数定义在 [cutlass/gemm/threadblock_swizzle.h](../../include/cutlass/gemm/threadblock/threadblock_swizzle.h) 中。

### 并行化归约（Parallelized Reductions）

**Split K - 跨线程块的归约**

矩阵乘积计算暴露了 _O(MN)_ 个独立内积计算之间的并行性。对于足够大的问题规模，CUTLASS 中的 GEMM 内核可以接近理论上的最大计算吞吐量。然而，对于小规模问题，线程块的数量不足以高效地占用整个 GPU。

作为解决方案，并行化在内积计算期间执行的归约操作，允许更多的线程块同时运行，同时仍然利用大线程块级 GEMM 分片带来的高吞吐量优势。

CUTLASS 通过将 GEMM 的 _K_ 维度分区并在每个分区中启动额外的一组线程块来实现跨线程块的并行归约。因此，在 CUTLASS 中称此策略为“parallel reduction splitK”。“parallel reduction splitK” 策略需要执行两个内核：partitionedK GEMM 和批量归约（batched reduction）。

PartitionedK GEMM 类似于一种批量分层 GEMM。它不要求用户指定每个批次的问题大小，而是要求用户提供整体问题大小以及应用于 A 和 B 操作数 K 维度的分区数量。例如，参数 m=128, n=128, k=4096 和 partition=16 将导致 16 个批量分层 GEMM，每个批次的参数为 m=128, n=128, k=256。PartitionedK 还支持 k 不能被分区数量整除的情况。

例如，参数 m=128, n=128, k=4096 和 partition=20 将导致 20 个批量分层 GEMM。前 19 个批次的参数为 m=128, n=128, k=4096/20=204，最后一个批次的参数为 m=128, n=128, k=220。

批量归约内核以 partitionedK GEMM 的输出 (C) 作为输入，并沿 K 维度执行归约。用户必须管理工作空间内存以存储中间结果。

**Sliced K - 跨线程束的归约**

与 split-k 的情况类似，sliced-k 旨在提高具有较小 M 和 N 尺寸但较大 K 尺寸的内核效率。在线程块级别，参数 CtaTileN 和 CtaTileM 通过将工作分配给线程束来暴露并行性。较大的 warpTiles 提供更好的指令级并行性（ILP）和数据重用，但也限制了每个线程块中运行的线程束数量，从而降低效率。

为了在这种情况下提高效率，沿 ctaTileK 对 warpTiles 进行分区有助于通过允许更多线程束在 CTA 中并发运行来更高效地利用硬件。Sliced-k 内核不仅沿 CtaTileN 和 CtaTileM 维度分解线程块的计算，还沿 CtaTileK 维度进行分解。因此，sliced-k 需要付出少量代价，即在参与的线程束之间最终必须进行一次归约。这是因为每个线程束仅使用 CtaTileK 的一个“切片”进行计算，因此在归约之前，每个线程束仅持有部分和。

---
### Hopper 线程束专业化（Warp Specialization）

**注意**：以下关于线程束专业化的部分包含特定于 Hopper 内核设计的细节。Blackwell SM100 内核具有显著不同的线程束专业化结构，但分离生产者和消费者代理的概念仍然适用。

从 Hopper 开始，CUTLASS 3.0 在内核设计中引入了 [线程束专业化](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#spatial-partitioning-also-known-as-warp-specialization) 的概念。一个线程块被划分为两组线程束：[*生产者线程束组*](../../include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp) 和 [*消费者线程束组*](../../include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized.hpp)。*生产者线程束组* 使用新的 [张量内存加速器(TMA)](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)将数据从全局内存加载到共享内存缓冲区中。

[*生产者线程束组（DMA）*](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp) 等待 *消费者线程束组* 使用新添加的 **异步流水线类** ([参考](pipeline.md))将共享内存缓冲区标记为[空](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp)。一旦数据写入共享内存，TMA 还会更新与此阶段关联的屏障，以通知受影响的线程缓冲区已被 [填满](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp)。另一方面，[*消费者线程束组（MMA）*](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp) 等待 *生产者线程束组* 发出缓冲区已 [填满](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp) 的信号，然后启动张量核心 MMA 操作。最后，*消费者线程束组* [释放](../../include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized.hpp) 缓冲区以允许下一组 TMA 加载发生。

**线程束专业化持久协作内核设计(Warp-Specialized Persistent Cooperative kernel design)**

Hopper 引入的另一种线程束专业化内核设计是 [*线程束专业化持久协作*](../../include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp) 内核。与线程束专业化内核类似，线程束组和线程束组之间的屏障同步概念在协作设计中保持不变。

线程束专业化持久协作内核的独特特征包括：

* 启动持久线程块以占用尽可能多的 SM（如 [KernelHardwareInfo](../../include/cutlass/kernel_hardware_info.hpp) 结构中所述）。这些持久线程块用于平铺输出，因此在其生命周期内可能计算多个输出分片。其主要好处是摊销所有内核典型的线程块启动和内核序言开销。
* 存在两个 *消费者线程束组*，它们通过沿 M 维度将分片一分为二来协作处理同一个输出分片。这允启用更大的分片尺寸——因为每个 *消费者线程束组* 的寄存器压力减小——从而提高性能。

由于每个线程块现在计算多个输出分片，网格启动的形状和分片到线程块的调度由新的 [*分片调度器*](../../include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp) 管理。*分片调度器* 考虑 *集群* 的形状以及可用的 SM 数量，以计算输出分片到启动线程块的有效调度。

**线程束专业化持久乒乓内核设计(Warp-Specialized Persistent Ping-Pong kernel design)**

第三种内核设计是 [*线程束专业化持久乒乓*](../../include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp) 内核。
与线程束专业化持久协作内核类似，线程束组、线程束组之间的屏障同步以及网格启动的形状在持久乒乓设计中保持不变。

线程束专业化持久乒乓内核的独特特征包括：

* 两个 *消费者线程束组* 使用分片调度器分配不同的输出分片。这允许一个 *消费者线程束组* 的 *后处理阶段* 与另一个 *消费者线程束组* 的数学运算重叠，从而最大化张量核心利用率。
* *生产者线程束组* 使用 [有序序列屏障](../../include/cutlass/pipeline/pipeline.hpp) 进行同步，以按顺序填充两个 *消费者线程束组* 的缓冲区。

---

# 资源

以下附加资源描述了针对 NVIDIA GPU 的 GEMM 设计和实现细节：

- [开发 CUDA 内核以在 NVIDIA A100 上将张量核心推向极限](https://www.nvidia.com/en-us/gtc) (SR 21745)
- [CUTLASS: CUDA C++ 中的快速线性代数](https://devblogs.nvidia.com/cutlass-linear-algebra-cuda/)
- [CUTLASS: CUDA 中所有层级和规模的密集线性代数软件原语](https://on-demand-gtc.gputechconf.com/gtcnew/sessionview.php?sessionName=s8854-cutlass%3a+software+primitives+for+dense+linear+algebra+at+all+levels+and+scales+within+cuda)
- [编程张量核心：使用 CUTLASS 的原生 Volta 张量核心](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9593-cutensor-high-performance-tensor-operations-in-cuda-v2.pdf)
- [CUDA 编程指南：线程束矩阵函数](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)
- [矩阵乘积累加指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)