https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/

# CUTLASS Tutorial: Fast Matrix-Multiplication with WGMMA on NVIDIA® Hopper™ GPUs

No series of CUDA® tutorials is complete without a section on GEMM (GEneral Matrix Multiplication). Arguably the most important routine on modern GPUs, GEMM constitutes the majority of compute done in neural networks, large language models, and many graphics applications. Despite its ubiquity, GEMM is notoriously hard to implement efficiently.

任何一系列 CUDA® 教程如果不包含关于 GEMM（通用矩阵乘法）的部分，都是不完整的。可以说，GEMM 是现代 GPU 上最重要的例程，它构成了神经网络、大型语言模型以及许多图形应用程序中绝大部分的计算工作。然而，尽管它无处不在，GEMM 的高效实现却以其难度著称。

This 3-part tutorial series aims to equip readers with a thorough understanding of how to write efficient GEMM kernels on NVIDIA Hopper GPUs using the CUTLASS library.

本教程分为三部分，旨在帮助读者全面了解如何使用 CUTLASS 库在 NVIDIA Hopper GPU 上编写高效的 GEMM 内核。

+ [Part 1, this one] discusses the warpgroup matrix-multiply-accumulate (WGMMA) instructions. These are the primitive instructions that target the Tensor Core of NVIDIA GPUs based on the Hopper architecture. （讨论了 warpgroup matrix-multiply-accumulate（WGMMA）指令。这些是针对基于 Hopper 架构的 NVIDIA GPU 的 Tensor Core 的基本指令。）
+ [Part 2] will discuss the overall design of an efficient GEMM kernel, including advanced techniques used in CUTLASS kernels such as warp-specialization and ping-pong scheduling. （将探讨高效 GEMM 内核的整体设计，包括 CUTLASS 内核中使用的高级技术，例如 warp-specialization和ping-pong scheduling。）
+ [Part 3] will discuss persistent kernels and Stream-K, a load-balancing strategy for GEMM that achieves state-of-the-art efficiency across a vast number of problem geometries. （将讨论持久化内核（persistent kernels）和 Stream-K，这是一种针对 GEMM 的负载均衡策略，能够在大量问题规模上实现最先进的效率。）

**The big picture**. The 3 parts in our series loosely follow the entire development process of a GEMM kernel, but “inward-out”. First, we have the tilewise GEMM primitive that calls the Tensor Cores to ultimately do the computation. Second, we have the GEMM kernel design as seen “per CTA” — consisting of a prologue, mainloop, and epilogue — where the main challenge is to not bottleneck the fast Tensor Cores on memory loads. Lastly, we have the scheduling of CTAs at the outermost grid level, where load-balancing considerations rise to the forefront.

整体概览。本系列的三个部分大致遵循了 GEMM 内核开发的整个过程，但采用的是“由内而外”的顺序。首先，我们有基于瓦片（tilewise）的 GEMM 原语，它调用 Tensor Core 来最终完成计算任务。其次，我们从“每个 CTA”的视角来看 GEMM 内核的设计——包括前导（prologue）、主循环（mainloop）和后处理（epilogue），其中主要的挑战在于避免内存加载成为快速 Tensor Core 的瓶颈。最后，我们在最外层网格级别上调度 CTA，在这一阶段，负载均衡的考虑变得尤为重要。

We hope that after going through this series, readers will become experts on the GEMM algorithm, and can utilize some of the beautiful ideas that go into this algorithm to design and implement other kernels in their own work.

我们希望读者在完成本系列的学习后，能够成为 GEMM 算法的专家，并能够利用该算法中的一些精妙思想来设计和实现自己工作中的其他内核。

## Asynchronous Warpgroup MMA (WGMMA)

Hopper introduces the asynchronous warpgroup-level matrix multiply and accumulate operation (WGMMA). A warpgroup consists of four contiguous warps, i.e., 128 contiguous threads, where the warp-rank of the first warp is a multiple of four. The wgmma.mma_async instruction is executed collectively by all 128 threads in a warpgroup. This operation typically follows one of these forms, where matrix C serves as the accumulator:
Hopper 架构引入了异步的 warp组级别的矩阵乘加操作（WGMMA）。一个 warp组由四个连续的 warp 组成，即 128 个连续的线程，其中第一个 warp 的 warp 编号是 4 的倍数。wgmma.mma_async 指令由 warp组中的全部 128 个线程共同执行。该操作通常具有以下形式之一，其中矩阵 C 用作累加器：
+ C = A * B + C
+ C = A * B, where the input from accumulator C is disabled.（C = A * B，其中累加器 C 的输入被禁用。）

A notable requirement of WGMMA is that operand B must always be stored in shared memory (SMEM). In contrast, operand A can be located in either SMEM or register memory (RMEM), and the accumulator C is always held in RMEM.

WGMMA 的一个显著要求是操作数 B 必须始终存储在共享内存（SMEM）中。相比之下，操作数 A 可以位于 SMEM 或寄存器内存（RMEM）中，而累加器 C 始终保存在 RMEM 中。

This blog post is organized as follows. First, we discuss the essentials for invoking the wgmma.mma_async instruction in CUTLASS. This involves constructing the relevant TiledMMA object, as well as creating and partitioning the SMEM tensors in order to be compatible with WGMMA. Second, we discuss the synchronization mechanisms necessary to ensure the correctness of WGMMA. Finally, we discuss in greater detail the layouts used in WGMMA, including the concept of core matrices and matrix descriptors for operands sourced from SMEM.

本博客文章的结构如下：首先，我们讨论在 CUTLASS 中调用 wgmma.mma_async 指令的基本要点。这包括构建相关的 TiledMMA 对象，以及创建和划分 SMEM 张量，以确保其与 WGMMA 兼容。其次，我们讨论为确保 WGMMA 正确性所需的同步机制。最后，我们将更详细地探讨 WGMMA 中使用的布局(layout)，包括核心矩阵的概念以及从 SMEM 获取操作数时的矩阵描述符(matrix descriptors)。

Throughout, for the sake of concision we will abbreviate wgmma.mma_async as wgmma. Our main code reference will be the CUTLASS [wgmma tutorial](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/examples/cute/tutorial/wgmma_sm90.cu) contributed by Pradeep Ramani, which was added in the 3.5.1 release.

为简洁起见，我们将把 wgmma.mma_async 简称为 wgmma。我们的主要代码参考将是 Pradeep Ramani 贡献的 CUTLASS wgmma 教程，该教程已在 3.5.1 版本中添加
## WGMMA inside a CUTLASS kernel
Our main goal in this tutorial is to explain the wgmma primitives for calling the Hopper Tensor Cores to do tile-based GEMM, and how to invoke it as part of a cute::gemm call. To set the stage, consider a standard GEMM kernel that takes input matrices A and B with dimensions MxNxK and computes C=A*B. To parallelize the computation, the kernel fixes static tile sizes bM, bN, and bK and launches a grid of ⌈M/bM⌉x⌈N/bN⌉ many CTAs, with each CTA computing a bMxbN tile rC of the output matrix. This will be held in the CTAs’ RMEM before being written back to the global C matrix.

本教程的主要目标是解释用于调用 Hopper Tensor Core 实现基于瓦片（tile-based）的 GEMM 的 `wgmma` 原语，以及如何将其作为 `cute::gemm` 调用的一部分来使用。为了说明背景，考虑一个标准的 GEMM 内核，它接收维度为 \(M \times N \times K\) 的输入矩阵 A 和 B，并计算 \(C = A \times B\)。为了并行化计算，内核固定了静态tile大小 \(bM\)、\(bN\) 和 \(bK\)，并启动一个大小为 \(\lceil M/bM \rceil \times \lceil N/bN \rceil\) 的网格，其中每个 CTA 计算输出矩阵的一个 \(bM \times bN\) 瓦片 \(rC\)。该瓦片会先保存在 CTA 的寄存器内存（RMEM）中，然后再写回到全局矩阵 C 中。

Per CTA, we then have the kernel’s mainloop. Over ⌈K/bK⌉ many iterations, we loop over the inner dimension and successively load in bMxbK and bNxbK tiles of A and B from global into shared memory as sA and sB; note that in CUTLASS, we fix the shape of sB to be the transpose of what it is mathematically. (In fact, mirroring common practice, we load tiles of A and B into circular SMEM buffers, where the number of stages is given by a compile-time integer such as 2 or 3. The last mode of the shape tuples for sA and sB is then given by this stage count.) The cute::gemm call then computes the product of (stagewise slices of) sA and sB and successively accumulates the value into rC. After the mainloop completes, the epilogue then writes out rC to global memory.

在每个 CTA 中，我们有内核的主循环（mainloop）。在 \(\lceil K/bK \rceil\) 次迭代中，我们遍历内维度，并依次从全局内存中加载 \(bM \times bK\) 和 \(bN \times bK\) 的瓦片 A 和 B 到共享内存中，分别记为 `sA` 和 `sB`。需要注意的是，在 CUTLASS 中，我们将 `sB` 的形状固定为其数学意义上的转置形式。（事实上，遵循常见的做法，我们将 A 和 B 的瓦片加载到环形共享内存缓冲区(circular SMEM buffer)中，阶段(stage)的数量由编译时整数指定，例如 2 或 3。因此，`sA` 和 `sB` 的形状元组的最后一个维度由这个阶段数决定。）接着，`cute::gemm` 调用会计算 `sA` 和 `sB`（分阶段切片）的乘积，并将结果逐步累加到 `rC` 中。主循环完成后，后处理阶段（epilogue）会将 `rC` 写回到全局内存中。


Now, we wish to explain the following cute::gemm call and the arguments that go into it, as they appear in the following code snippet that we selectively extract from the wgmma tutorial (hiding the parts of the program not relevant for us, like the pipelined TMA loads):
现在，我们希望解释以下 `cute::gemm` 调用及其参数的含义，这些内容出现在我们从 [`wgmma` 教程](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu)中选择性提取的代码片段中（隐藏了与我们无关的部分，例如流水线 TMA 加载）：
```cpp
template <class TiledMMA, ... >
__global__ device_gemm(TiledMMA tiled_mma, ...) {
  // PROLOGUE
  // ...
  // Define A/B partitioning and C accumulators
  ThrMMA thr_mma = tiled_mma.get_thread_slice(threadIdx.x);
  Tensor tCsA = thr_mma.partition_A(sA);  // (MMA,MMA_M,MMA_K,PIPE)
  Tensor tCsB = thr_mma.partition_B(sB);  // (MMA,MMA_N,MMA_K,PIPE)
  Tensor tCgC = thr_mma.partition_C(gC);  // (MMA,MMA_M,MMA_N)
 
  // Allocate accumulators and clear them
  Tensor tCrC = thr_mma.make_fragment_C(tCgC);  // (MMA,MMA_M,MMA_N)
  clear(tCrC);
 
  // Allocate "fragments"
  Tensor tCrA = thr_mma.make_fragment_A(tCsA);  // (MMA,MMA_M,MMA_K,PIPE)
  Tensor tCrB = thr_mma.make_fragment_B(tCsB);  // (MMA,MMA_N,MMA_K,PIPE)
   
  // PIPELINED MAIN LOOP
  while (k_tile_count > -K_PIPE_MAX) {
    // ...
    // MMAs to cover 1 K_TILE
    cute::warpgroup_arrive();
    // (V,M,K) x (V,N,K) => (V,M,N)
    cute::gemm(tiled_mma, tCrA(_,_,_,read_pipe), tCrB(_,_,_,read_pipe), tCrC);
    cute::warpgroup_commit_batch();
    // Wait for all MMAs in a K_TILE to complete
    cute::warpgroup_wait<0>();
    // ...
  }
 
  // EPILOGUE
  // ...
}
```
In the CUTLASS paradigm for MMA, the cute::gemm method is designed to expose architecture-specific MMA instructions via a uniform interface. (Indeed, if you examine the SM80 tutorial GEMM kernel, you’ll see that the cute::gemm call there is syntactically identical to that given above.) However, the definitions of the arguments involved in the cute::gemm call involve many WGMMA-specific aspects:
在 CUTLASS 的 MMA（矩阵乘加）范式中，`cute::gemm` 方法旨在通过统一的接口暴露特定架构的 MMA 指令。（实际上，如果你查看 SM80 教程中的 GEMM 内核，你会发现那里的 `cute::gemm` 调用在语法上与上面给出的完全相同。）然而，`cute::gemm` 调用中涉及的参数定义包含许多 WGMMA 特定的内容：
翻译：
+ The definition of the TiledMMA object tiled_mma encapsulates the information needed for cute::gemm to dispatch to a specific wgmma PTX instruction. （TiledMMA 对象`tiled_mma`的定义封装了 cute::gemm 所需的信息，以便分发到特定的 wgmma PTX 指令。）
+ The layouts of the SMEM tensors sA and sB must be defined to be compatible with wgmma. （SMEM 张量 sA 和 sB 的布局必须定义为与 wgmma 兼容。）
+ The fragments tCrA, tCrB, and tCrC are constructed as thread-level partitions of the data using the TiledMMA object, and as such have WGMMA-specific layouts that the programmer should be aware of. （片段(fragments)tCrA、tCrB 和 tCrC 是使用 TiledMMA 对象构建的线程级数据分区，因此它们具有 WGMMA 特定的布局，程序员需要注意这一点。）
+ The fragments tCrA (if sourcing operand A from SMEM) and tCrB aren’t register-backed tensors whose values are copied from SMEM, but rather matrix descriptors constructed on top of SMEM. （片段 tCrA（如果操作数 A 来自 SMEM）和 tCrB 并不是由寄存器支持的张量（其值从 SMEM 复制而来），而是基于 SMEM 构建的矩阵描述符。）

Finally, of course there are the warpgroup synchronization primitives surrounding the cute::gemm call. We will explain all of these concepts in turn.
最后，当然还有围绕 `cute::gemm` 调用的 warp组同步原语。我们将依次解释所有这些概念。

## TiledMMA object for WGMMA
In what follows, suppose the datatype is FP16, and A and B are MN-major, so in BLAS notation we are computing a NT gemm. We construct the TiledMMA object on host using the cute::make_tiled_mma method as follows:
接下来，假设数据类型为 FP16，并且 A 和 B 是以 MN 为主序的（MN-major），因此在 BLAS 表示法中，我们正在计算一个 NT 类型的 GEMM（即 A 为普通矩阵，B 为转置矩阵）。我们使用 `cute::make_tiled_mma` 方法在主机上构造 `TiledMMA` 对象，如下所示：
```cpp
TiledMMA tiled_mma = cute::make_tiled_mma(SM90_64x64x16_F16F16F16_SS<GMMA::Major::MN, GMMA::Major::MN>{});
```
Though cute::make_tiled_mma also has some optional arguments, let’s focus on the one at hand — the MMA Atom. This is a struct that wraps an underlying PTX call, which in this case is:
尽管 `cute::make_tiled_mma` 还有一些可选参数，让我们聚焦于当前的这个参数 —— **MMA原子(MMA Atom)**。它是一个封装了底层 PTX 调用的结构体，在本例中，该调用是：
```
wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16
```

The CUTLASS notation is such that one can immediately read off the relationship between the wrapped PTX instruction and the MMA atom. Firstly, SM90 is a different name for the Hopper architecture. SM90 MMA atoms are then labeled as SM90_MxNxK_XYZ_SS or SM90_MxNxK_XYZ_RS, with two template parameters that can be either GMMA::Major::MN or GMMA::Major::K. Their meanings are as follows:
CUTLASS 的命名规则使得人们可以直观地看出封装的 PTX 指令与 MMA 原子之间的关系。首先，SM90 是 Hopper 架构的另一个名称。SM90 的 MMA 原子被标记为 `SM90_MxNxK_XYZ_SS` 或 `SM90_MxNxK_XYZ_RS`，其中包含两个模板参数，这些参数可以是 `GMMA::Major::MN` 或 `GMMA::Major::K`。它们的含义如下：
+ X and Y are the datatypes of the operands. (`X`和`Y`是操作数的数据类型。)
+ Z is the datatype of the accumulator. (`Z`是累加器的数据类型。)
MxNxK are the tile sizes that the wgmma instruction computes with — the “wgmma atom”. Not all values of MxNxK are possible. Here is the [list of allowed shapes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shape): M is always 64, N is a multiple of 8 from 8 to 256, and for 16-bit operand datatype, K is 16 (more generally, K is fixed to be 32 bytes). (`MxNxK`是 `wgmma` 指令计算时使用的tile尺寸 —— 即 “wgmma 原子”。并非所有的 MxNxK 值都是可行的，以下是允许的形状列表：M 始终为 64，N 是从 8 到 256 的 8 的倍数，对于 16 位操作数数据类型，K 为 16（更一般地，K 固定为 32 字节）。)
+ The suffix RS or SS indicates whether operand A is sourced from registers (R) or shared memory (S). Operand B is always sourced from shared memory, hence the S. （ 后缀`RS`或`SS`表示操作数 A 是来源于寄存器（R）还是共享内存（S）。操作数 B 始终来源于共享内存，因此是 S。） 
+ The two template parameters indicate whether operands A and B are memory-contiguous in the MN mode or K mode. For example, in BLAS notations, the operands both being K-major would correspond to a TN gemm (cf. [this table](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cute/0x_gemm_tutorial.md#aside-m-major-n-major-k-major)). Note that for 16-bit operand datatypes, one has flexibility with the memory layouts being either MN-major or K-major. However, for non 16-bit operand datatypes, the layout must always be K-major. （两个模板参数表示操作数 A 和 B 在 MN 模式或 K 模式下是否是内存连续的。例如，在 BLAS 表示法中，如果两个操作数都是 K 连续的，则对应于一个 TN 类型的 GEMM（参见此表）。需要注意的是，对于 16 位操作数数据类型，可以选择 MN 连续或 K 连续的内存布局。然而，对于非 16 位操作数数据类型，布局必须始终为 K 连续。）

That’s it for the syntax you need to know for the MMA Atom! Now, we’ve emphasized that WGMMA is a warpgroup-wide instruction. In code, you can retrieve the number of threads participating in the MMA operation defined by the TiledMMA object using its size. For example, the following host code
这就是你需要了解的关于 MMA Atom 的语法内容了！现在，我们已经强调了 WGMMA 是一个 warp group范围的指令。在代码中，你可以通过 `TiledMMA` 对象的 `size` 方法获取参与该 MMA 操作的线程数量。例如，以下主机代码：
```cpp
dim3 dimBlock(cute::size(tiled_mma));
```
规定了内核中的每个 CTA 启动时包含一个由 128 个线程组成的 warp group。

Suppose instead that we wanted 2 warpgroups to execute the WGMMA, with separate warpgroups computing halves of the output tile independently (and each issuing their individual wgmma instructions). To do this, we can pass a non-trivial layout (the AtomLayoutMNK) to the make_tiled_mma method as its second argument. For example, the following code
假设我们希望让 2 个 warp组执行 WGMMA，每个 warp组独立计算输出瓦片的一半（并各自发出独立的 `wgmma` 指令）。为了实现这一点，我们可以将一个非平凡的布局（`AtomLayoutMNK`）作为第二个参数传递给 `make_tiled_mma` 方法。例如，以下代码：
```cpp
TiledMMA tiled_mma = make_tiled_mma(SM90_64x64x16_F16F16F16_SS{}, Layout<Shape<_2, _1, _1>>{});
```
defines a WGMMA operation where warpgroup 1 and 2 compute the upper and lower halves of the output tile as divided along the M mode (now assuming that bM is a multiple of 128). Moreover, size(tiled_mma) would then equal 256.
定义了一个 WGMMA 操作，其中 warpgroup 1 和 warpgroup 2 分别沿 M 的模划分的上半部分和下半部分计算输出瓦片（现假设 bM 是 128 的倍数）。此外，`size(tiled_mma)` 将等于 256。
In general, the two optional layout arguments to make_tiled_mma — AtomLayoutMNK and PermutationMNK — work the same for any MMA Atom. For understanding the uses of PermutationMNK, we recommend [Cris Cecka’s excellent explanation](https://github.com/NVIDIA/cutlass/discussions/1345).


## SMEM layout constraints for WGMMA
Next, we explain the constraints on the tile sizes and layouts for operand matrices in SMEM given the choice of MMA atom. First, as for any MMA instruction, the MxNxK of the MMA atom needs to divide into that of the operand and accumulator tiles. In our case, this means that bM should be a multiple of 64, bN a multiple of 64, and bK a multiple of 16.
接下来，我们解释在选择MMA原子后，SMEM中操作数矩阵的tile大小和布局上的限制。首先，对于任何MMA指令而言，MMA原子的MxNxK需要能够被操作数和累加器tile的MxNxK整除。在我们的情况下，这意味着bM应该是64的倍数，bN应该是64的倍数，而bK应该是16的倍数。
Second, there is an additional constraint specifically imposed by WGMMA on the SMEM layouts for sA and sB (both shape and stride), and this constraint varies as a function of the chosen swizzling mode. In particular, the layout for (the stagewise slice of) sA is not simply `(bM,bK):(1,bM)` or `(bM,bK):(bK,1)` in general, and likewise for sB.
其次，WGMMA对sA和sB的SMEM布局（包括形状和步幅）还施加了一个额外的约束，且这个约束会根据所选的swizzling模式变化。特别地，sA的布局（分阶段切片）通常不是简单的(bM,bK):(1,bM)或(bM,bK):(bK,1)，sB同样如此。
To understand these requirements in depth, one needs the concept of core matrices, which we will introduce below. However, as a practical matter, we can always construct layouts guaranteed to be compatible with wgmma using certain pre-defined layout atoms provided by CUTLASS, followed by the cute::tile_to_shape method. In our example, we prepare tile sizes and sA, sB on host as follows (with T=cutlass::half_t which is CUTLASS’s name for FP16):
要深入理解这些要求，需要引入核心矩阵的概念，我们将在下文介绍。然而，实际上我们可以利用CUTLASS提供的某些预定义布局原子，然后使用`cute::tile_to_shape`方法，总是能够构建出与wgmma兼容的布局。在我们的例子中，我们在主机上准备瓷砖大小和sA、sB如下（这里`T=cutlass::half_t`，是CUTLASS对FP16的命名）：
```cpp
auto bM = Int<128>{};
auto bN = Int<128>{};
auto bK = Int< 64>{};  
auto bP = Int<  3>{};  // Pipeline
 
auto sA = cute::tile_to_shape(
    GMMA::Layout_MN_SW128_Atom<T>{},
    cute::make_shape(bM, bK, bP)
);
auto sB = cute::tile_to_shape(
    GMMA::Layout_MN_SW128_Atom<T>{},
    cute::make_shape(bN, bK, bP)
);
```
Here, MN indicates that the layout atom is suitable for MN-major operand, and SW128 is the 128 byte swizzle mode. Printing out sA or sB displays
这里，MN表示该布局原子适合于以MN为主的操Operand（操作数），而SW128是128字节的swizzle模式。打印出sA或sB会显示：
```cpp
Sw&lt;3,4,3> o smem_ptr[16b](unset) o ((_64,_2),(_8,_8),_3):((_1,_512),(_64,_1024),_8192)
```
Where does this layout come from? cute::tile_to_shape takes a layout (the eponymous tile) and replicates it to tile over a larger shape (akin to numpy.tile). Putting aside the swizzle function Sw<3,4,3>, we have that the layout atom is given by (64,8):(1,64) and is tiled over the shape (128, 64, 3) in column-major fashion, so for the MxK shape, the smaller outer stride of 512 lies in the M mode, while the larger outer stride of 1024 lies in the K mode. (The largest stride of 8192 lies in the stagecount P mode, which makes sense, since different stagewise slices of sA or sB shouldn’t be commingled in memory.)
这个布局是怎么来的？`cute::tile_to_shape`接受一个布局（即同名的tile）并复制它以覆盖更大的形状（类似于numpy.tile的功能）。暂不考虑swizzle函数Sw<3,4,3>，布局原子由`(64,8):(1,64)`给出，并以列优先的方式在形状(128, 64, 3)上进行瓷砖排列。因此，对于MxK形状，较小的外步长512位于M模式中，而较大的外步长1024位于K模式中。（最大的步长8192位于阶段计数P模式中，这是合理的，因为sA或sB的不同阶段切片在内存中不应混淆在一起。）

Note that 64 times sizeof(half_t) equals 128 bytes, which is the swizzle mode’s name. This is by design: because of how core matrices work, we always arrange for the length of the layout atom in the contiguous direction to equal the number of swizzle bytes — either 16 for no-swizzle, or one of 32, 64, or 128.
注意，64乘以sizeof(half_t)等于128字节，这也是swizzle模式的名字。这是有意设计的：由于核心矩阵的工作原理，我们总是安排布局原子在连续方向上的长度等于swizzle字节数——无swizzle时为16字节，或者在有swizzle时分别为32、64或128字节之一。

In contrast, if we considered:
相比之下，如果我们考虑：

```cpp
uto sA = cute::tile_to_shape(
  GMMA::Layout_K_SW128_Atom<T>{},
  cute::make_shape(bM,bK,bP)
);
auto sB = cute::tile_to_shape(
  GMMA::Layout_K_SW128_Atom<T>{},
  cute::make_shape(bN,bK,bP)
);
```
then printing sA would give us
那么，打印sA将会给出我们
```
Sw&lt;3,4,3> o smem_ptr[16b](unset) o (_128,_64,_3):(_64,_1,_8192)
```
since we instead tile (8,64):(64,1) over (128,64,3). (Note that the layout `((_8,_16),(_64,_1),_3):((_64,_512),(_1,_0),_8192)`coalesces down to `(_128,_64,_3):(_64,_1,_8192)`).
因为我们改为将(8,64):(64,1)瓷砖排列在(128,64,3)上。（注意，布局`((_8,_16),(_64,_1),_3):((_64,_512),(_1,_0),_8192)`会合并为`(_128,_64,_3):(_64,_1,_8192)`）。

通常，我们可以从8种可能的布局原子中进行选择，这些布局原子分别对应于MN或K主模式以及四种swizzle模式之一：
In general, we can choose among 8 possibilities for layout atoms, which correspond to either MN or K-major and one of four swizzle modes:

- No swizzle: No swizzling. Implicit 16-byte boundary.（无swizzle（No swizzle）：不进行swizzling。隐式的16字节边界。）
- 32-byte swizzle: Swizzling 2 consecutive 16-byte segments.（32字节swizzle（32-byte swizzle）：对2个连续的16字节段进行swizzling。）
- 64-byte swizzle: Swizzling 4 consecutive 16-byte segments.（4字节swizzle（64-byte swizzle）：对4个连续的16字节段进行swizzling。）
- 128-byte swizzle: Swizzling 8 consecutive 16-byte segments.（128字节swizzle（128-byte swizzle）：对8个连续的16字节段进行swizzling。）

布局原子在CUTLASS代码库中定义如下：
```cpp
GMMA::Layout_MN_INTER_Atom<T>
GMMA::Layout_MN_SW32_Atom<T>
GMMA::Layout_MN_SW64_Atom<T>
GMMA::Layout_MN_SW128_Atom<T>
 
GMMA::Layout_K_INTER_Atom<T>
GMMA::Layout_K_SW32_Atom<T>
GMMA::Layout_K_SW64_Atom<T>
GMMA::Layout_K_SW128_Atom<T>
```
These layout atoms must then be passed into tile_to_shape with the SMEM shape for sA and sB given by make_shape(bM,bK,bP) or make_shape(bN,bK,bP), with the modes of the shape given in that order, such that the tile sizes of the layout atoms divide into those of the larger SMEM shape. This is ultimately a constraint on the SMEM shape caused by the choice of swizzling mode, and is separate from the other constraint imposed by the MMA atom shape.
这些布局原子随后必须与sA和sB的SMEM形状一起传递给tile_to_shape，其中sA和sB的形状由make_shape(bM,bK,bP)或make_shape(bN,bK,bP)给出，形状的模式按此顺序指定，以确保布局原子的瓷砖大小能够被更大的SMEM形状整除。这实际上是由于选择了swizzling模式而对SMEM形状产生的约束，并且与MMA原子形状带来的其他约束是分开的。

## WGMMA Fragments and Descriptors

We’ve created the TiledMMA object and prepared accordingly the SMEM layouts on host. Now, on device we can use the TiledMMA object tiled_mma to construct the appropriate partitioned tensors to be passed into the cute::gemm call. First, we create a ThrMMA object called thr_mma by invoking the get_thread_slice method on tiled_mma with the thread index, which runs inclusively from 0 to 127 in our case.
我们可以使用TiledMMA对象tiled_mma来构建需要传递给cute::gemm调用的适当分区张量。首先，通过在tiled_mma上调用get_thread_slice方法并传入线程索引（在我们的例子中，该索引从0到127，包含边界值），来创建一个名为thr_mma的ThrMMA对象。

Then, with reference to the kernel code snippet above, printing the tensors tCsA and tCsB for any thread index shows the following:
然后，参照上述内核代码片段，打印任何线程索引下的张量tCsA和tCsB会显示如下内容：
```
tCsA: Sw&lt;3,4,3>_smem_ptr[16b](0x7f8800000400) o
    ((_64,(_8,_2)),_2,_4,_3):((_1,(_64,_1024)),_512,_2048,_8192)
tCsB: Sw&lt;3,4,3>_smem_ptr[16b](0x7f880000c400) o
    ((_64,(_8,_2)),_2,_4,_3):((_1,(_64,_1024)),_512,_2048,_8192)
```

As per the comment, the shape of tCsA should be thought of as (MMA,MMA_M,MMA_K,PIPE):
根据注释，张量`tCsA`的形状应被视为(MMA, MMA_M, MMA_K, PIPE)：

+ MMA is the NxK shape of the MMA Atom. (**MMA** 是MMA原子的NxK形状。)
+ MMA_M and MMA_K are the extents of its tiling across the M and K modes of sA (so that MMA_M=bM/64=2 and MMA_K=bK/16=4). (**MMA_M** 和 **MMA_K** 分别是其在sA的M模式和K模式上的瓷砖范围（因此，MMA_M = bM/64 = 2，MMA_K = bK/16 = 4）)
+ PIPE is the number of stages. (**PIPE** 是阶段的数量。)

The strides and swizzle mode carry over from sA. The WGMMA-specific thing to notice here is that tCsA isn’t actually a thread-level slice of SMEM, but rather the entire SMEM tensor with a reorganized layout.
步幅和swizzle模式从sA继承。这里WGMMA特有的点在于，`tCsA`实际上并不是SMEM的一个线程级别切片，而是具有重组布局的整个SMEM张量。

Next, printing the “fragments” tCrA and tCrB for any thread index shows:

接下来，打印任何线程索引下的“碎片”张量`tCrA`和`tCrB`会显示：
```cpp
tCrA: GMMA::DescriptorIterator o (_1,_2,_4,_3):(_0,_64,_256,_1024)
tCrB: GMMA::DescriptorIterator o (_1,_2,_4,_3):(_0,_64,_256,_1024)
```
Internally, CUTLASS constructs a “matrix descriptor“, which is 64-bit value held in registers that describes the SMEM in a way suitable for use by the wgmma instruction. For the programmer, the most important thing to bear in mind is that values of SMEM are not copied into RMEM; rather, accessing the values of tCrA and tCrB instead accesses these 64-bit descriptors. Moreover, these tensors being “iterators” means that only the single 64-bit descriptor used for a given wgmma instruction is held in registers at a time (e.g., as opposed to all 24 of them).
在内部，CUTLASS构建了一个[“矩阵描述符”](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-shared-memory-layout-matrix-descriptor)，这是一个保存在寄存器中的64位值，以适合wgmma指令使用的方式描述SMEM。对于程序员来说，最重要的是要记住，SMEM中的值不会被复制到RMEM中；相反，访问tCrA和tCrB的值实际上是访问这些64位描述符。此外，由于这些张量作为“迭代器”存在，意味着仅针对给定wgmma指令使用的单个64位描述符会在寄存器中保留（例如，不是一次保留所有24个）。

In contrast to the operands, the accumulator tensors are defined in a more standard fashion. Printing out tCgC and tCrC for thread 0 shows:
与操作数不同，累加器张量是以更标准的方式定义的。打印线程0的tCgC和tCrC会显示：
```
tCgC: gmem_ptr[16b](0x7f877a780000) o ((_2,_2,_8),_2,_2):((512,_8,4096),_64,32768)
tCrC: ptr[16b](0x7feee1fffbe0) o ((_2,_2,_8),_2,_2):((_1,_2,_4),_32,_64)
```
tCgC is the slice of the output GMEM tensor that we want to copy the accumulator’s values to in the epilogue, and tCrC is the register-backed tensor created to hold these values as they are computed in the mainloop. The (MMA,MMA_M,MMA_N) shapes of these tensors can be interpreted as follows: in the MMA atom’s MxN=64x64 output tile, each of the 128 threads holds `32=2*2*8` values, and MMA_M=MMA_N=2 are the same as for tCsA and tCsB.
tCgC是我们希望在epilogue阶段将累加器的值复制到的目标GMEM张量的切片，而tCrC是为保存这些计算值而在主循环中创建的支持寄存器的张量。这些张量的(MMA, MMA_M, MMA_N)形状可以解释如下：在MMA原子的MxN=64x64输出瓷砖中，每个线程持有32=228个值，并且MMA_M=MMA_N=2与tCsA和tCsB相同。


Each thread holds its 32 values of the atom in a way that necessitates factoring 32 as (2,2,8) for the shape in order to be able to define the corresponding strides for the layout of tCgC. The specific partitioning pattern can be read off from this picture taken from the PTX documentation:
每个线程以一种需要将32分解为(2,2,8)的方式来持有MMA原子的32个值，以便能够定义tCgC布局的相应步幅。具体的分区模式可以从[PTX文档](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#wgmma-64n16-d)中的这张图片读取：
![fragments](https://i0.wp.com/research.colfax-intl.com/wp-content/uploads/2024/07/wgmma-64N16-D-1.png?resize=1536%2C970&ssl=1)

This illustrates the replicated Z-pattern in which a thread’s 32 values are held. For example, thread 0 holds the values at (0,0), (0,1), (8,0), (8,1) and repeated every 8 columns to the right.

这展示了线程持有的32个值所遵循的重复Z字形模式。例如，线程0持有位于(0,0)、(0,1)、(8,0)、(8,1)位置的值，并且这种模式每隔8列重复一次向右延伸。

## The gemm call, revisited

Let’s return to line 25 of the kernel code snippet above:
让我们回到上述内核代码片段的第25行：
```
// (V,M,K) x (V,N,K) => (V,M,N)
cute::gemm(tiled_mma, tCrA(_,_,_,read_pipe), tCrB(_,_,_,read_pipe), tCrC);
```

The various overloads of the cute::gemm method serve to first loop over the outer modes MMA_M/N and MMA_K. Once those coordinates are chosen, we’re just computing with the MMA atom tile shape. Put another way, we first reduce to the overload of cute::gemm for the [dispatch shape](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/include/cute/algorithm/gemm.hpp#L178) (V)x(V)=>(V).
`cute::gemm` 方法的各种重载版本的作用是首先对外部模式 `MMA_M/N` 和 `MMA_K` 进行循环。一旦这些坐标被选定，我们实际上只是在使用 MMA 原子瓦片形状进行计算。换句话说，我们首先将问题归约到与分发形状 `(V)x(V)=>(V)` 对应的 `cute::gemm` 重载版本上。

The code then invokes the [fma operation](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/include/cute/arch/mma_sm90_gmma.hpp#L401) of the MMA atom (precisely, within the [mma_unpack](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/include/cute/atom/mma_traits.hpp#L112) method). This contains the inline PTX assembly:
代码随后调用了 MMA 原子的 `fma` 操作（准确地说，是在 `mma_unpack` 方法中）。其中包含了内联的 PTX 汇编代码：

```cpp
UTE_HOST_DEVICE static void
  fma(uint64_t const& desc_a,
      uint64_t const& desc_b,
      uint32_t& d00, uint32_t& d01, uint32_t& d02, uint32_t& d03,
      uint32_t& d04, uint32_t& d05, uint32_t& d06, uint32_t& d07,
      uint32_t& d08, uint32_t& d09, uint32_t& d10, uint32_t& d11,
      uint32_t& d12, uint32_t& d13, uint32_t& d14, uint32_t& d15,
      GMMA::ScaleOut const scale_D = GMMA::ScaleOut::One)
  {
#if defined(CUTE_ARCH_MMA_SM90A_ENABLED)
    asm volatile(
    "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
      "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
      " %8,  %9,  %10, %11, %12, %13, %14, %15},"
      " %16,"
      " %17,"
      " p,   %19, %20, %21, %22;\n"
    "}\n"
      : "+r"(d00), "+r"(d01), "+r"(d02), "+r"(d03),
        "+r"(d04), "+r"(d05), "+r"(d06), "+r"(d07),
        "+r"(d08), "+r"(d09), "+r"(d10), "+r"(d11),
        "+r"(d12), "+r"(d13), "+r"(d14), "+r"(d15)
      : "l"(desc_a),
        "l"(desc_b),
        "r"(int32_t(scale_D)),
        "n"(int32_t(scaleA)),
        "n"(int32_t(scaleB)),
        "n"(int32_t(tnspA)),
        "n"(int32_t(tnspB)));
#else
    CUTE_INVALID_CONTROL_PATH(
        "Attempting to use SM90_64x64x16_F16F16F16_SS "
        "without CUTE_ARCH_MMA_SM90A_ENABLED");
#endif
  }
```
The corresponding PTX documentation for this syntax is [here](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma). Consistent with the descriptions of the tensors tCrA, tCrB, and tCrC above, observe that we have the uint64 variables desc_a and desc_b for the operands along with 16 uint32 variables for the accumulator. scale_D is either 0 or 1, and controls whether or not the accumulator is zero-initialized.

与此语法对应的PTX文档在这里。与上述关于张量tCrA、tCrB和tCrC的描述一致，我们可以看到操作数使用了uint64类型的变量desc_a和desc_b，以及16个uint32类型的变量用于累加器。scale_D是0或1，控制是否将累加器初始化为零。

In addition, the variables scaleA, scaleB, tnspA, tnspB are determined at compile-time outside the fma method via template parameters. scaleA and scaleB are either 1 or -1 for negating the operand, while tnspA and tnspB indicate whether to transpose the operand, and are 0 or 1 for GMMA::Major::K or GMMA::Major::MN, respectively.

此外，变量scaleA、scaleB、tnspA、tnspB是在fma方法外部通过模板参数在编译时确定的。scaleA和scaleB的值为1或-1，用于对操作数进行取反；而tnspA和tnspB指示是否转置操作数，对于GMMA::Major::K或GMMA::Major::MN，它们的值分别为0或1。

## Synchronization for WGMMA

It remains to explain the synchronization primitives surrounding the cute::gemm call:
接下来需要解释围绕cute::gemm调用的同步原语：

```cpp
cute::warpgroup_arrive();
cute::gemm(tiled_mma, tCrA(_,_,_,read_pipe), tCrB(_,_,_,read_pipe), tCrC);
cute::warpgroup_commit_batch();
cute::warpgroup_wait<0>();
```

Why are these additional commands necessary at all? They have to do with wgmma‘s nature as an asynchronous instruction. In the context of the Hopper architecture, asynchronous indicates that wgmma can run concurrently with other operations, hence necessitating a synchronization mechanism for dependent steps. This mechanism is elaborated upon in the PTX memory consistency model. Improper synchronization in code can result in (a) subtle race conditions, leading to challenging bugs, (b) the compiler serializing the wgmma instructions, which can cause significant performance degradation, or (c) undefined behavior.
为什么这些额外的命令是必要的？它们与wgmma作为异步指令的本质有关。在Hopper架构的上下文中，异步意味着wgmma可以与其他操作并发执行，因此需要一种同步机制来确保依赖步骤的正确顺序。这种机制在PTX内存一致性模型中有详细的阐述。代码中不正确的同步可能导致：（a）微妙的竞争条件，导致难以调试的错误；（b）编译器序列化wgmma指令，这可能会导致显著的性能下降；或（c）未定义行为。

The highlighted cute methods wrap the following [PTX instructions](https://docs.nvidia.com/cuda/archive/12.3.2/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions):
突出显示的cute方法封装了以下PTX指令：

+ cute::warpgroup_arrive() — wgmma.fence.sync.aligned;
+ cute::warpgroup_commit_batch() — wgmma.commit_group.sync.aligned;
+ cute::warpgroup_wait<N>() — wgmma.wait_group.sync.aligned N;

（注意，我们一直在使用wgmma作为`wgmma.mma_async`的简写，但在本小节中我们将明确区分这一点。）让我们把这些命令的使用与直接从PTX文档中摘录的基于WGMMA的GEMM描述联系起来：

1. 将矩阵A、B和D加载到寄存器或共享内存中。
2. 执行以下栅栏操作：
   - 使用`wgmma.fence`操作来指示warpgroup中的寄存器/共享内存已被写入。
   - 使用`fence.proxy.async`操作使通用代理操作对async代理可见。
3. 使用输入矩阵上的`wgmma.mma_async`操作发出异步矩阵乘法和累加操作。`wgmma.mma_async`操作是在async代理中执行的。
4. 创建一个`wgmma-group`并将所有先前未完成的`wgmma.mma_async`操作通过`wgmma.commit_group`操作提交到该组中。
5. 使用`wgmma.wait_group`等待所需`wgmma-group`的完成。
6. 一旦`wgmma-group`完成，所有的`wgmma.mma_async`操作都已执行并完成。

这段描述详细说明了在使用基于WGMMA的GEMM操作时，如何正确地使用同步原语以确保操作按预期顺序执行。这包括了从将矩阵加载到寄存器或共享内存开始，到通过一系列的栅栏操作确保数据的一致性，再到发出异步矩阵乘法和累加操作，并最终通过创建和等待特定的`wgmma-group`来确保所有操作都已完成。这种流程对于避免并发环境下的潜在问题（如竞争条件和性能下降）至关重要。

We explain these points in order. First, a wgmma.fence instruction ensures that wgmma.mma_async only accesses certain RMEM addresses after all prior accesses to such addresses have finished. Without the wgmma.fence, the behavior is undefined. An exception to this rule is that Hopper allows multiple wgmma.mma_async instructions to be in flight simultaneously. As long as these wgmma.mma_async instructions have the same accumulator shape, they can share the same accumulator tensor, i.e., write to the same register memory addresses. In that case, a fence is not required. For example, we don’t need to insert a wgmma.fence within the loop over MMA_K done as part of the cute::gemm call.

我们将依次解释这些要点。首先，`wgmma.fence`指令确保`wgmma.mma_async`仅在所有先前对该地址的访问完成后才访问某些RMEM地址。如果没有`wgmma.fence`，行为将是未定义的。一个例外是Hopper允许多个`wgmma.mma_async`指令同时进行。只要这些`wgmma.mma_async`指令具有相同的累加器形状，它们就可以共享同一个累加器张量，即写入相同的寄存器内存地址。在这种情况下，不需要栅栏。例如，在作为`cute::gemm`调用一部分的MMA_K循环内，我们不需要插入`wgmma.fence`。

Just like TMA operations, wgmma.mma_async is performed in the async proxy. Hence, if operations performed in the generic proxy affect the SMEM read by wgmma.mma_async, we need to issue fence.proxy.async. For example, this would be the case if we copied A and B into SMEM via ordinary ld.global / st.shared operations. Since we use TMA load, we don’t need fence.proxy.async in our example, and indeed it doesn’t appear in the WGMMA tutorial code or in the mainloop of CUTLASS Hopper GEMM kernels. (To verify this, note that fence.proxy.async is wrapped by cutlass::arch::fence_view_async_shared()).

就像TMA操作一样，`wgmma.mma_async`是在async代理中执行的。因此，如果在通用代理中执行的操作影响了由`wgmma.mma_async`读取的SMEM，我们需要发出`fence.proxy.async`。例如，如果我们通过普通的`ld.global`/`st.shared`操作将A和B复制到SMEM中，就会出现这种情况。由于我们使用的是TMA加载，所以在我们的例子中不需要`fence.proxy.async`，实际上它并没有出现在WGMMA教程代码或CUTLASS Hopper GEMM内核的主循环中。（要验证这一点，请注意`fence.proxy.async`被`cutlass::arch::fence_view_async_shared()`封装）。

The wgmma.commit_group instruction creates a new wgmma-group per warpgroup and batches all prior wgmma.mma_async instructions initiated by the executing warpgroup but not committed to any wgmma-group into the new wgmma-group. In our example, cute::warpgroup_commit_batch() batches MMA_M*MMA_N*MMA_K many wgmma.mma_async instructions into one wgmma-group.

`wgmma.commit_group`指令为每个warpgroup创建一个新的`wgmma-group`，并将所有由执行warpgroup启动但尚未提交到任何`wgmma-group`的`wgmma.mma_async`指令批处理到新的`wgmma-group`中。在我们的例子中，`cute::warpgroup_commit_batch()`将`MMA_M*MMA_N*MMA_K`个`wgmma.mma_async`指令批处理成一个`wgmma-group`。

Finally, the wgmma.wait_group instruction with argument N will make the executing thread wait until only N or fewer of the most recent wgmma-groups are pending and all the prior wgmma-groups committed by the executing threads are complete. In our example, we let N=0, so the warpgroup simply waits for the completion of the entire wgmma-group before continuing to execute any subsequent instructions.

最后，带有参数N的`wgmma.wait_group`指令会使执行线程等待，直到最近的N个或更少的`wgmma-groups`处于挂起状态，并且所有之前由执行线程提交的`wgmma-groups`都已完成。在我们的例子中，我们将N设为0，因此warpgroup只需等待整个`wgmma-group`完成后再继续执行任何后续指令。

In situations where the warpgroup has the opportunity to perform independent computation, flexibility with the parameter N comes in handy. For example, this comes into play with the GEMM-softmax overlapping strategy employed in the design of FlashAttention-3.

在warpgroup有机会执行独立计算的情况下，参数N的灵活性就显得尤为重要。例如，在FlashAttention-3设计中采用的GEMM-softmax重叠策略中，这发挥了作用。

## WGMMA core matrices

This last section discusses further the layout requirements for tiles of matrices A and B loaded into SMEM, supposing that wgmma sources both of its operands from SMEM. To simplify the discussion, first suppose that A is row-major and B is column-major (i.e., both are K-major). Recall also that the wgmma instruction’s tile shape MxNxK is constrained so that M is 64, K times the size of the datatype is 32 bytes, and N is a multiple of 8 running from 8 to 256. To avoid confusion with A/B or sA/sB, let’s notate the WGMMA atom tiles as wA and wB.

最后一部分进一步讨论了假设wgmma从SMEM获取其两个操作数时，加载到SMEM中的矩阵A和B的瓷砖布局要求。为了简化讨论，首先假设A是行主序（row-major），B是列主序（column-major）（即两者都是K主序）。还需记住，wgmma指令的瓷砖形状MxNxK受到约束，使得M为64，数据类型的K倍大小为32字节，N为从8到256的8的倍数。为了避免与A/B或sA/sB混淆，我们将WGMMA原子瓷砖表示为wA和wB。

The matrices wA and wB are divided into a number of smaller matrices called core matrices. Each core matrix has a strided direction and a contiguous direction, such that its length is 8 in the strided direction and 16 bytes in the contiguous direction. Matrix wA is made up of 8x2 core matrices and Matrix wB is made up of 2x(N/8) core matrices. We illustrate a tiling of wA and wB by core matrices as follows (with images taken from the PTX documentation):
矩阵wA和wB被划分为多个称为核心矩阵的小矩阵。每个核心矩阵有一个步进方向和一个连续方向，其中步进方向上的长度为8，连续方向上的长度为16字节。矩阵wA由8x2个核心矩阵组成，而矩阵wB由2x(N/8)个核心矩阵组成。我们通过以下方式展示由核心矩阵组成的wA和wB的划分（图像取自PTX文档）：

![wgmma2.png](https://i0.wp.com/research.colfax-intl.com/wp-content/uploads/2025/02/wgmma2.png?w=960&ssl=1)
![wgmma3.png](https://i0.wp.com/research.colfax-intl.com/wp-content/uploads/2025/02/wgmma3.png?w=960&ssl=1)

As mentioned above, wgmma in SS mode requires matrix descriptors for both wA (desc-a) and wB (desc-b) as inputs. This descriptor encodes five parameters:
如上所述，SS模式下的wgmma需要矩阵描述符作为wA（desc_a）和wB（desc_b）的输入。这个描述符编码了五个参数：

+ Start address: starting base address of the operand in SMEM.
+ LBO (leading dimension byte offset): the distance, in bytes, between two adjacent core matrices in the K dimension.
+ SBO (stride dimension byte offset): the distance, in bytes, between two adjacent core matrices in the M or N dimension.
+ Swizzling mode: none, 32, 64, or 128 bytes.
+ Matrix base offset: This is used to resolve SMEM alignment problems in case SMEM addresses are not aligned to the byte boundary of the repeating pattern for the swizzle mode.

起始地址：操作数在SMEM中的起始基地址。
LBO（前导维度字节偏移量）：在K维度中，两个相邻核心矩阵之间的距离，以字节为单位。
SBO（步幅维度字节偏移量）：在M或N维度中，两个相邻核心矩阵之间的距离，以字节为单位。
Swizzling模式：无、32字节、64字节或128字节。
矩阵基址偏移量：用于解决SMEM对齐问题，以防SMEM地址未与swizzle模式的重复模式的字节边界对齐。

LBO and SBO are indicated in the figures above.
LBO和SBO在上述图示中有所标注。

The [make_gmma_desc](https://github.com/NVIDIA/cutlass/blob/06b21349bcf6ddf6a1686a47a137ad1446579db9/include/cute/atom/mma_traits_sm90_gmma.hpp#L194C1-L194C54) method in CUTLASS constructs the descriptor (as an instance of [GmmaDescriptor](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/include/cute/arch/mma_sm90_desc.hpp#L86)) based on the SMEM tensor’s layout provided as input. Provided that the input tensor’s layout is created using one of the eight canonical GMMA layout atoms and tile_to_shape, as previously detailed in “SMEM layout constraints for WGMMA”, make_gmma_desc will accurately calculate the LBO and SBO, determine the swizzling mode, and construct the descriptor. For example, the GmmaDescriptor describes the following admissible WGMMA layouts in the K-major case (where T*sizeof(dtype)=16):

CUTLASS中的make_gmma_desc方法根据提供的SMEM张量布局作为输入来构建描述符（作为GmmaDescriptor的一个实例）。只要输入张量的布局是使用八个标准GMMA布局原子之一并通过tile_to_shape创建的，正如之前在“WGMMA的SMEM布局约束”中详细描述的那样，make_gmma_desc就能准确计算LBO和SBO，确定swizzling模式，并构建描述符。例如，GmmaDescriptor描述了K主序情况下（其中T*sizeof(dtype)=16）以下可接受的WGMMA布局：

```cpp
No swizzle       : Swizzle&lt;0,4,3> o smem_ptr o ((8,m),(T,2)):((1T,SBO),(1,LBO))
32-byte swizzle  : Swizzle&lt;1,4,3> o smem_ptr o ((8,m),(T,2)):((2T,SBO),(1, T ))
64-byte swizzle  : Swizzle&lt;2,4,3> o smem_ptr o ((8,m),(T,2)):((4T,SBO),(1, T ))
128-byte swizzle : Swizzle&lt;3,4,3> o smem_ptr o ((8,m),(T,2)):((8T,SBO),(1, T ))
```
Most notably, for 64 and 128-byte swizzle, the strides are such that the given admissible WGMMA layouts are not compact. Rather, one has sets of 2 or 4 WGMMA atom operand tiles stacked side-by-side in the K-direction, resulting in strides of 4T and 8T for the core matrix M-mode. Put another way, when swizzling one interleaves in memory the 2, 4, or 8 core matrices logically adjacent in the K-mode, and these core matrices will belong to different WGMMA atoms for 64 and 128-byte swizzle.
最值得注意的是，对于64字节和128字节的swizzle模式，步幅设置使得给定的可接受WGMMA布局不是紧凑的。相反，会有2个或4个WGMMA原子操作数瓷砖在K方向上并排堆叠，导致核心矩阵M模式下的步幅分别为4T和8T。换句话说，当进行swizzling时，在内存中交错排列的是逻辑上在K模式下相邻的2、4或8个核心矩阵，并且这些核心矩阵将分属于不同的WGMMA原子，特别是在64字节和128字节的swizzle模式下。
For the sake of completeness, we also give the admissible WGMMA layouts in the MN-major case:
为了完整性，我们还给出了MN主序情况下的可接受WGMMA布局：
```cpp
No swizzle       : Swizzle&lt;0,4,3> o smem_ptr o ((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))
32-byte swizzle  : Swizzle&lt;1,4,3> o smem_ptr o ((T,2,m),(8,k)):((1,T,LBO),(2T,SBO))
64-byte swizzle  : Swizzle&lt;2,4,3> o smem_ptr o ((T,4,m),(8,k)):((1,T,LBO),(4T,SBO))
128-byte swizzle : Swizzle&lt;3,4,3> o smem_ptr o ((T,8,m),(8,k)):((1,T,LBO),(8T,SBO))
```

## Conclusion

In this [Part 1] of the GEMM series, we have covered the core concepts involved in using WGMMA (warpgroup matrix-multiply and accumulate) as a primitive in Hopper-based GEMM.
在本 GEMM 系列的 [第一部分] 中，我们已经涵盖了在基于 Hopper 架构的 GEMM 中使用 WGMMA（warp组矩阵乘加）作为基本操作所涉及的核心概念。

WGMMA requires a warpgroup — 128 threads — to collectively execute the matrix multiplication, and can only operate on certain fragments of matrices. We went into the special shapes and layouts involved in this, with an emphasis on how to construct operand layouts guaranteed to be accepted by WGMMA using the canonical GMMA Layout => tile_to_shape pattern.

WGMMA 需要一个 warp组（128 个线程）共同执行矩阵乘法，并且只能对某些矩阵片段进行操作。我们深入探讨了与此相关的特殊形状和布局，重点是如何使用规范的 GMMA 布局 => `tile_to_shape` 模式构建确保被 WGMMA 接受的操作数布局。
For its usage to be well-defined, WGMMA also requires certain synchronization mechanisms. To this end, we explained the uses of wgmma.fence, fence.proxy.async, wgmma.commit_group and wgmma.wait_group in relation to wgmma.mma_async.
为了使其用法定义明确，WGMMA 还需要特定的同步机制。为此，我们解释了 `wgmma.fence`、`fence.proxy.async`、`wgmma.commit_group` 和 `wgmma.wait_group` 在与 `wgmma.mma_async` 相关时的作用。
Lastly, we explained in some detail the inner workings of WGMMA core matrices and how CUTLASS constructs matrix descriptors for those operands sourced from SMEM.


最后，我们详细说明了 WGMMA 核心矩阵的内部工作原理，以及 CUTLASS 如何为那些来源于共享内存（SMEM）的操作数构建矩阵描述符。

Taken as a whole, this blog post should enable the programmer to write CUTLASS kernels on Hopper that use WGMMA. In [Part 2], we will extend this discussion to incorporate TMA, and how to use TMA and WGMMA in tandem in a Hopper GEMM kernel so as to overlap copy and compute.


总体而言，这篇博客文章应能使程序员编写出在 Hopper 架构上使用 WGMMA 的 CUTLASS 内核。在 [第二部分] 中，我们将扩展讨论以涵盖 TMA（张量内存加速器），并介绍如何在 Hopper 的 GEMM 内核中结合使用 TMA 和 WGMMA，从而实现数据拷贝与计算的重叠。