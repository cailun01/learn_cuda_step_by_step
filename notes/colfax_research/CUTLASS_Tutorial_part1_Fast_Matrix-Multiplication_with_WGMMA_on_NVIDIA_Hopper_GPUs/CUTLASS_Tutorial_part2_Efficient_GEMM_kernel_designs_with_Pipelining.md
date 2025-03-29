# [CUTLASS Tutorial: Efficient GEMM kernel designs with Pipelining](https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/)
Welcome to Part 2 of our tutorial series on GEMM (GEneral Matrix Multiplication). In [Part 1](./CUTLASS_Tutorial_part1_Fast_Matrix-Multiplication_with_WGMMA_on_NVIDIA_Hopper_GPUs.md), we discussed the computational side of GEMM by going over WGMMA, which is the primitive instruction to multiply small matrix tiles on GPUs based on the NVIDIA® Hopper™ architecture. In this part, we turn our focus to the memory side of GEMM. Specifically, we will explain how to efficiently bring small tiles of operand tensors from a GPU’s global memory into its on-chip memory, from where they can be passed into WGMMA (or other primitive MMA instructions, for that matter).

欢迎来到我们关于GEMM（通用矩阵乘法）教程系列的第二部分。在第一部分中，我们通过讲解WGMMA探讨了GEMM的计算方面，WGMMA是基于NVIDIA® Hopper™架构的GPU上用于乘法小矩阵块的基本指令。在本部分中，我们将重点转向GEMM的内存方面。具体来说，我们将解释如何高效地将操作数张量的小块从GPU的全局内存加载到片上内存中，以便它们可以传递给WGMMA（或者其他的原始MMA指令）。

The main concept to explain is how to orchestrate a pipeline of data in order to efficiently feed the tensor cores. In the context of GEMM kernel design, pipelining refers to the idea of overlapping copy and MMA operations through maintaining multiple data buffers. In this article, we will cover two pipelining strategies that are effective on the Hopper architecture:

要解释的核心概念是如何组织数据管道以高效地为张量核心提供数据。在GEMM内核设计的背景下，流水线指的是通过维护多个数据缓冲区来重叠数据拷贝和MMA操作的思想。在本文中，我们将介绍两种在Hopper架构上行之有效的流水线策略：

+ Warp-specialization. Specializing warps into producers (data transfer) and consumers (compute), and having them run concurrently. （**Warp专用化**：将Warp专用于生产者（数据传输）和消费者（计算），并让它们并发运行。）
+ Multistage. Masking data transfer by using asynchronous copy (TMA on Hopper or cp.async on Ampere) to load the next set of data, while computing on the current set. Warps take on both producer and consumer roles. （**多阶段流水线**：通过使用异步拷贝（Hopper上的TMA或Ampere上的cp.async）来掩盖数据传输，同时加载下一批数据，并对当前批数据进行计算。在这种模式下，Warp同时承担生产者和消费者的角色。）

To then ensure correctness of the kernel, one needs to pay careful attention to the data dependencies at hand, which govern when buffers can be read by the MMA instructions or filled by the copy operations. We will go into detail on how to write the necessary synchronization logic for a pipelined GEMM kernel using tools from the CUTLASS library, most notably the CUTLASS Pipeline classes.

为了确保内核的正确性，必须仔细关注当前的数据依赖关系，这些依赖关系决定了缓冲区何时可以被MMA指令读取或由拷贝操作填充。我们将详细介绍如何使用CUTLASS库中的工具（特别是CUTLASS Pipeline类）编写流水线GEMM内核所需的同步逻辑。

We then present a performance evaluation of pipelining and show how exploiting this one optimization idea already achieves ~65% utilization for a Hopper GEMM kernel in half-precision. Finally, in the Appendix we explain how to write a pipelined GEMM kernel for GPUs based on the NVIDIA Ampere architecture.


接着，我们将对流水线性能进行评估，并展示如何利用这一优化思想，在半精度下实现约65%的Hopper GEMM内核利用率。最后，在附录中，我们将解释如何为基于NVIDIA Ampere架构的GPU编写流水线化的GEMM内核。

## The big picture: “Feeding the beast”
There are 2 main actions in a GEMM kernel: copying the numbers to the correct memory addresses, and multiply-accumulating them. The former action is handled by copy instructions: [TMA in Hopper](../Mastering_the_NVIDIA_TensorMemoryAccelerator/README.md), [cp.async in Ampere](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async), and vanilla copy in earlier architectures. The latter action, since the [Volta architecture](https://en.wikipedia.org/wiki/Volta_(microarchitecture)) in 2017, has become the exclusive business of the tensor cores.

在GEMM内核中主要有两个关键操作：将数据复制到正确的内存地址，以及进行乘积累加运算。前者由拷贝指令处理：Hopper架构使用TMA，Ampere架构使用`cp.async`，而更早的架构则使用普通的拷贝操作。后者自2017年Volta架构以来，已经成为张量核心（Tensor Cores）的专属任务。

Through many generations, the tensor cores have become a beast at consuming the numbers fed to them. For instance, the H200 SXM GPU’s tensor cores can deliver up to [3,958 TFLOPS (TeraFLOPs per second)](https://resources.nvidia.com/en-us-data-center-overview-mc/en-us-data-center-overview/hpc-datasheet-sc23-h200). On the other hand, the memory bandwidth of the same H200 SXM GPU is only 4.8 TB/s (TeraBytes per second). This data transferring speed is much slower than the tensor cores’ speed, and oftentimes is not trivial to fully utilize! As such, a common theme of CUDA programming — and GEMM kernel design in particular — is to figure out how to copy numbers fast enough to keep the tensor cores busy. We call this process “feeding the beast.”

经过多代发展，张量核心在处理输入数据方面变得异常强大。例如，H200 SXM GPU的张量核心可以提供高达3,958 TFLOPS（每秒万亿次浮点运算）的计算能力。然而，同一款H200 SXM GPU的内存带宽仅为4.8 TB/s（每秒万亿字节）。这种数据传输速度远远低于张量核心的处理速度，并且通常很难完全利用！因此，在CUDA编程中——尤其是GEMM内核设计中——一个常见的主题是如何快速复制数据以保持张量核心的忙碌状态。我们将这一过程称为“喂饱猛兽”。

In general, there are two overarching strategies to “feed the beast,” which are complementary and function at different scopes (grid vs. block). The first strategy is effective threadblock scheduling, which entails distributing the computation among the CTAs to obtain good load balancing and a higher rate of L2 cache hits. We will discuss this in a later blog post, but for now, we refer curious readers to the techniques of [threadblock rasterization](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/efficient_gemm.md#threadblock-rasterization) and persistent kernels, for instance as implemented in CUTLASS. The second strategy, which we focus on in this tutorial, is to overlap copying with math operations. In particular, while the tensor cores are busy multiplying a batch of numbers that they receive, we should tell the copying units to copy the next batch of numbers. That way, we effectively hide part of the copying latency. This is the goal of pipelining.

总体而言，有两种主要策略可以用来“喂饱猛兽”，它们相辅相成，作用于不同的范围（网格级别与线程块级别）。第一种策略是**有效的线程块调度**，即通过将计算任务分配给协作线程数组（CTA）来实现良好的负载均衡和更高的L2缓存命中率。我们将在后续博客文章中讨论这一策略，但目前感兴趣的读者可以参考线程块光栅化（threadblock rasterization）和持久化内核（persistent kernels）等技术，例如CUTLASS库中的实现。第二种策略则是本教程的重点，即**重叠数据拷贝与数学运算**。具体来说，当张量核心正忙于处理一批接收到的数据时，我们应该指示拷贝单元开始复制下一批数据。通过这种方式，我们可以有效隐藏部分数据拷贝的延迟。这就是流水线的目标。

### Latency, warps, and warp-specialization
Before discussing the mechanics of pipelining, we go over some history regarding the two overlapping strategies mentioned in the introduction: multistage and warp-specialization.

在讨论流水线的机制之前，我们先回顾一下引言中提到的两种重叠策略的历史：**多阶段流水线**和**Warp专用化**。

First, the idea of overlapping memory copy with math operations is neither new nor specific to GPUs. Readers familiar with CPUs may find it similar to the [cache prefetching](https://en.wikipedia.org/wiki/Cache_prefetching) technique, where an asynchronous fetch request is made before the data is needed. In fact, the pipelining technique we discuss in this post is conceptually the same as CPU cache prefetching! However, since prefetching on GPUs is [expensive in terms of silicon area on the chip](https://developer.nvidia.com/blog/boosting-application-performance-with-gpu-memory-prefetching/), the technique is implemented differently.

首先，将内存拷贝与数学运算重叠的想法既不是新的，也不特定于GPU。熟悉CPU的读者可能会发现它类似于缓存预取技术（cache prefetching），即在数据被需要之前发出异步获取请求。事实上，我们在本文中讨论的流水线技术在概念上与CPU缓存预取相同！然而，由于在GPU上实现预取会占用芯片上的大量硅片面积，因此这项技术在GPU上的实现方式有所不同。

The most basic method by which GPU programmers can create overlapping is via excess warps (warps are groupings of 32 contiguous threads). Nvidia GPUs allow a large number of warps per [SM (streaming multiprocessors)](https://en.wikipedia.org/wiki/Thread_block_(CUDA_programming)#Streaming_multiprocessors), and can switch between them with minimal overhead. In particular, the warp schedulers can simply switch to another warp if one warp encounters a slow memory fetch. In order to give the warp schedulers more opportunity to hide latency, a technique called warp-specialization was introduced circa 2011 [1, 2]. With warp-specialization, some warps are dedicated to memory fetches (producers), while others are dedicated to compute (consumers), and named barriers are used for synchronization between them. The idea is that the warp schedulers can then more easily hide the latency of copy operations within compute (and vice-versa).

GPU程序员能够创建重叠操作的最基本方法是通过**额外的Warp**（Warp是由32个连续线程组成的单元）。NVIDIA GPU允许每个SM（流式多处理器）支持大量的Warp，并且可以在它们之间以极低的开销进行切换。特别是，当某个Warp遇到缓慢的内存读取时，Warp调度器可以简单地切换到另一个Warp。为了给Warp调度器更多机会隐藏延迟，一种称为**Warp专用化**的技术在2011年左右被引入 [1, 2]。通过Warp专用化，一些Warp专门负责内存读取（生产者），而另一些Warp专门负责计算（消费者），并使用命名屏障（named barriers）来实现它们之间的同步。这样做的目的是让Warp调度器更容易隐藏拷贝操作中的延迟（反之亦然）。

Starting with the Ampere architecture, Nvidia introduced cp.async, which allows memory copy to happen asynchronously in the same warps that are also doing math. Concretely, asynchrony means that a warp can issue cp.async to load data into the next buffer and then execute math operations on the current buffer without being stalled on the completion of the async load. In particular, this removes the need to use warp-specialization in order to mask data transfer with compute. Multistage kernel designs leverage this idea. The fastest Ampere GEMM kernels, as well as the famous FlashAttention-2, use the multistage kernel design.

从Ampere架构开始，NVIDIA引入了`cp.async`指令，这使得内存拷贝可以在同时执行数学运算的Warp中异步进行。具体来说，异步意味着一个Warp可以发出`cp.async`指令，将数据加载到下一个缓冲区，然后立即在当前缓冲区上执行数学运算，而无需等待异步加载完成。这种方法特别消除了使用Warp专用化来掩盖数据传输的需求。**多阶段内核设计**正是基于这一思想。最快的Ampere GEMM内核，以及著名的FlashAttention-2，都采用了多阶段内核设计。

Finally, with the most recent GPU architecture — Hopper — new features such as TMA async copy and warpgroup-wide register reallocation were introduced, which when taken in conjuction makes warp-specialization very effective on Hopper (as we explain below). In particular, the fastest CUTLASS Hopper GEMM kernels use warp-specialization.

最后，在最新的GPU架构——Hopper中，新增了一些功能，例如TMA异步拷贝和Warp组范围内的寄存器重新分配（warpgroup-wide register reallocation）。这些功能结合在一起，使得Warp专用化在Hopper架构上非常高效（如下文所述）。特别是，最快的CUTLASS Hopper GEMM内核都采用了Warp专用化。

### Pipelining Illustrated
Figure 1 illustrates a theoretical pipeline of LOAD and MMA. Here, LOAD refers to the process of copying operand matrix tiles from GMEM to SMEM, and MMA refers to the tensor core operation that multiplies the operand tiles stored in SMEM. As shown in the figure, by overlapping two LOADs with two MMAs, we save 2 units of time.
图1展示了一个理论上的LOAD（加载）和MMA（矩阵乘积累加）流水线。在这里，LOAD指的是将操作数矩阵块从全局内存（GMEM）复制到共享内存（SMEM）的过程，而MMA指的是对存储在共享内存中的操作数块进行张量核心运算的操作。如图所示，通过将两个LOAD与两个MMA重叠，我们节省了2个时间单位。
![An illustration of pipelining 3 loads and 3 MMA steps.](../imgs/Pipeline-illustration.png)

Figure 1. An illustration of pipelining 3 loads and 3 MMA steps.

One problem that arises from contemplating Figure 1 is: where do LOAD_1 and LOAD_2 copy the data into? Clearly, we don’t want subsequent loads to overwrite the data copied in by prior loads before MMA can compute on that data. Nor do we want unnecessary stalls caused by waiting on SMEM to become free to write into. Otherwise, the supposed gain of 2 units of time will not actually be achieved.

从思考图1时会引出一个问题：LOAD_1 和 LOAD_2 将数据复制到哪里？显然，我们不希望后续的加载操作在MMA对数据进行计算之前覆盖先前加载的数据。同时，我们也不希望因等待共享内存（SMEM）空闲以供写入而导致不必要的停顿。否则，理论上节省的2个时间单位实际上将无法实现。

A simple solution to this problem is to reserve twice as much memory in SMEM than is needed by MMA and use them in an alternating fashion. This strategy is called double buffering and is illustrated in Figure 2. Of course, we can generalize to having more than two alternating buffers. Doing so creates more opportunity for overlap, allowing for more efficient use of the available hardware, at the cost of using more SMEM.

解决这一问题的一个简单方法是，在共享内存中预留比MMA所需多一倍的内存空间，并以交替的方式使用这些内存。这种策略被称为**双缓冲**，并在图2中进行了说明。当然，我们可以进一步推广为使用两个以上的交替缓冲区。这样做可以创造更多的重叠机会，从而更高效地利用可用硬件资源，但代价是会占用更多的共享内存。

![Pipelining with two alternating SMEM stages](../imgs/Pipeline-2-stages-1.png)
Figure 2. Pipelining with two alternating SMEM stages: S_0 and S_1. Matrix tiles are alternately loaded into S_0 and S_1, overlapping with the tensor core operations. Note that the global tiles are denoted by G_1, G_2, G_3, G_4, etc., which keep increasing instead of alternating like the SMEM stages, so we operate on new tiles at every step.
图2. 使用两个交替的共享内存（SMEM）阶段（S_0 和 S_1）实现流水线。矩阵块被交替加载到 S_0 和 S_1 中，与张量核心操作重叠。需要注意的是，全局内存中的矩阵块用 G_1、G_2、G_3、G_4 等表示，它们是递增的，而不是像共享内存阶段那样交替，因此我们在每一步都操作新的矩阵块。

It is not trivial to implement pipelines correctly and efficiently. Programmers must handle the multiple buffers as well as asynchronous load calls across multiple threads. In the next section, we show how to implement pipelining via a CUTLASS abstraction: the `Pipeline` class.

正确且高效地实现流水线并非易事。程序员需要处理多个缓冲区以及跨多个线程的异步加载调用。在下一节中，我们将展示如何通过CUTLASS库中的一个抽象——Pipeline类，来实现流水线。

### The CUTLASS Pipeline abstraction
CUTLASS’ asynchronous [Pipeline classes](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/pipeline.md) serve as an effective abstraction to manage copy and compute across multiple data buffers and participating threads. They include the classes PipelineAsync, PipelineTmaAsync, and PipelineTransactionAsync, for which “Pipeline” is a generic reference.

CUTLASS 的异步 Pipeline 类是一种有效的抽象，用于管理多个数据缓冲区和参与线程之间的拷贝与计算操作。这些类包括 `PipelineAsync`、`PipelineTmaAsync` 和 `PipelineTransactionAsync`，其中“Pipeline”是一个通用的引用名称。

We first explain how a CUTLASS Pipeline orchestrates the pipelining of data at a high-level. Let buffers be a shared memory buffer with N stages. We wish to synchronize between a producer writing data to the buffers (e.g., TMA) and a consumer operating with that data as it becomes available (e.g., WGMMA).

我们首先从高层次解释 CUTLASS Pipeline 如何协调数据的流水线处理。假设 `buffers` 是一个具有 N 个阶段的共享内存缓冲区。我们需要在生产者（例如 TMA）向缓冲区写入数据和消费者（例如 WGMMA）在数据可用时对其进行操作之间进行同步。

Barriers. To synchronize the buffer stages across the producer and the consumer, a Pipeline adheres to the standard acquire and release model that uses locks to manage accesses to the buffers. To this end, let full_barrier and empty_barrier be two arrays of barrier objects, both of size N. These barrier objects possess a phase bit value which is initialized to 0 and flips between 0 and 1.

**屏障（Barriers）** 为了在生产者和消费者之间同步缓冲区的各个阶段，Pipeline 遵循标准的获取-释放（acquire-release）模型，该模型使用锁来管理对缓冲区的访问。为此，我们定义了两个大小为 N 的屏障对象数组：`full_barrier` 和 `empty_barrier`。这些屏障对象具有一个相位位（phase bit），初始值为 0，并在 0 和 1 之间切换。

Concretely, these barrier objects will be mbarrier objects resident in SMEM. An mbarrier object is initialized both with the aforementioned phase bit as well as an arrival count. It then supports arrive-on and wait operations and flips its phase based on reaching the arrival count threshold. Importantly, the values of these barrier objects can and should be visible to all threads.

具体来说，这些屏障对象是驻留在共享内存（SMEM）中的 `mbarrier` 对象。一个 `mbarrier` 对象通过上述相位位以及一个到达计数（arrival count）进行初始化。它支持“到达（arrive-on）”和“等待（wait）”操作，并在到达计数达到阈值时翻转其相位。重要的是，这些屏障对象的值应该对所有线程可见。

Thread-local pipeline state. Next, we have the PipelineState class as a thread-local enumerator that serves to track the thread’s current index and phase, with the number N of stages passed in as a template parameter. The index takes on integer values modulo N, and the phase is either 0 or 1. Moreover, the ++ operator for the PipelineState class is overloaded so that the index is incremented modulo N, and the phase is flipped when the index increments to 0.

**线程本地流水线状态** 接下来，我们引入 `PipelineState` 类，这是一个线程本地的枚举器，用于跟踪线程当前的索引和相位，其中阶段数 N 作为模板参数传递。索引取值范围为模 N 的整数值，而相位为 0 或 1。此外，`PipelineState` 类的 `++` 操作符被重载，使得索引按模 N 增加，并在索引增加到 0 时翻转相位。

Synchronization. We now explain how the barrier objects and thread-local pipeline states are used to synchronize producers and consumers. To avoid confusion, let us distinguish the producer action from the producer thread(s) issuing that action, as these may potentially be decoupled (think of TMA). First, the producer action will flip the phase of full_barrier[i] to signal that it has filled the ith stage of the buffer, so that the consumer threads can now read from it. Similarly, the consumer threads will flip the phase of empty_barrier[i] to signal that they have finished consuming the ith stage of the buffer, so that the producer can now write to it.

**同步机制** 我们现在解释如何利用屏障对象和线程本地流水线状态来同步生产者和消费者。为了避免混淆，我们需要区分生产者操作和发出该操作的生产者线程（因为它们可能解耦，例如 TMA）。首先，生产者操作会翻转 `full_barrier[i]` 的相位，以表明它已经填充了缓冲区的第 i 个阶段，从而使消费者线程可以从中读取数据。类似地，消费者线程会翻转 `empty_barrier[i]` 的相位，以表明它们已经完成了对缓冲区第 i 个阶段的消费，从而使生产者可以再次写入该阶段。

Note that we are agnostic as to exactly how the producer action or the consumer threads flip the phase bit in SMEM, as long as it is done via the arrival count mechanism. For example, all the consumer threads could collectively act to increment the arrival count, or one consumer thread per warp could be elected to do the same.

需要注意的是，我们并不关心生产者操作或消费者线程具体如何翻转共享内存中的相位位，只要它是通过到达计数机制完成的即可。例如，所有消费者线程可以共同增加到达计数，或者每个 Warp 中选出一个消费者线程来完成这一操作。

Finally, each thread, whether consumer or producer, keeps track of a phase to match against the phases of the barrier objects, and in fact threads taking on both consumer and producer roles will need to track both phases. These “internal” phases of the threads need to be flipped as well as the kernel proceeds through iterations of its mainloop.

最后，无论是消费者线程还是生产者线程，都需要跟踪一个相位值，以便与屏障对象的相位匹配。实际上，同时承担消费者和生产者角色的线程需要跟踪两种相位。随着内核在其主循环的迭代中推进，这些线程的“内部”相位也需要随之翻转。

Four pipeline methods. Now let pipeline be an instance of a Pipeline class initialized with pointers to full_barrier and empty_barrier, and let pipe_state be an instance of a PipelineState class. Then pipeline can invoke the following four key methods:

+ pipeline.producer_acquire(pipe_state). Blocks the calling thread until the phase of empty_barrier[pipe_state.index()] flips against pipe_state.phase().
+ pipeline.producer_commit(pipe_state). Signals full_barrier[pipe_state.index()] to increment its arrival count.
+ pipeline.consumer_wait(pipe_state). Blocks the calling thread until the phase on full_barrier[pipe_state.index()] flips against pipe_state.phase().
+ pipeline.consumer_release(pipe_state). Signals empty_barrier[pipe_state.index()] to increment its arrival count.

In the description of the blocking instructions producer_acquire and consumer_wait, by flipping against the phase of pipe_state we mean that, for example, if the current phase of the barrier is 0, then the method blocks if the phase of pipe_state is 0 and doesn’t block if it is 1.

在描述阻塞指令 `producer_acquire` 和 `consumer_wait` 时，我们所说的“根据 `pipe_state` 的相位进行翻转”是指，例如，如果屏障的当前相位为 0，那么当 `pipe_state` 的相位为 0 时，该方法会阻塞；而当 `pipe_state` 的相位为 1 时，则不会阻塞。

Note that as written, the pair of methods (producer_acquire, consumer_release) and (producer_commit, consumer_wait) are completely symmetric in functionality. However, if the Pipeline class in question is PipelineTmaAsync, then full_barrier is wrapped as an instance of the cutlass::arch::ClusterTransactionBarrier class and the signaling mechanism for full_barrier is handled by the TMA load method itself via incrementing the transaction count. In this case, the producer_commit method is actually a no-op; we return to this point below. However, in pseudocode we will still insert producer_commit if the TMA copy is not written out, as we do now.

需要注意的是，如前所述，方法对 `(producer_acquire, consumer_release)` 和 `(producer_commit, consumer_wait)` 在功能上是完全对称的。然而，如果所讨论的 Pipeline 类是 `PipelineTmaAsync`，那么 `full_barrier` 会被包装为 `cutlass::arch::ClusterTransactionBarrier` 类的一个实例，并且 `full_barrier` 的信号机制由 TMA 加载方法本身通过增加事务计数来处理。在这种情况下，`producer_commit` 方法实际上是一个空操作（no-op）；我们将在后文回到这一点。然而，在伪代码中，如果未明确写出 TMA 拷贝操作，我们仍然会插入 `producer_commit`，就像我们现在所做的那样。

Putting it all together, the following pseudocode shows the four pipeline methods in action:
综合以上内容，以下伪代码展示了四个流水线方法的实际应用：
```cpp
using PipelineState = typename cutlass::PipelineState<N>;
// We initialize smem_pipe_write to start with an opposite phase
// (i.e., 1 instead of 0), since the buffers start out as empty.
PipelineState smem_pipe_write = cutlass::make_producer_start_state<Pipeline>();
PipelineState smem_pipe_read;
for (int i = 0; i < total_steps; ++i) {
  pipeline.producer_acquire(smem_pipe_write);
  // Acquire data (e.g. TMA, cp.async, etc.)  
  pipeline.producer_commit(smem_pipe_write);
  ++smem_pipe_write;
 
  pipeline.consumer_wait(smem_pipe_read);
  // Compute workload (e.g. WGMMA)
  pipeline.consumer_release(smem_pipe_read);
  ++smem_pipe_read;
}
```
We find the above code snippet helpful for illustrating the producer/consumer acquire and release pattern. We invite readers to go through a few steps of the loop while keeping track of all of the involved states, and to connect this pseudocode with the verbose description of synchronization given prior.

我们发现上述代码片段有助于说明生产者/消费者获取和释放的模式。我们建议读者逐步跟踪循环中的几个步骤，同时记录所有相关状态，并将此伪代码与之前对同步机制的详细描述联系起来。

However, this snippet features a serialized execution flow in which producer and consumer operations never run concurrently, and hence it is not useful in practice. In an effective pipelined workload, the producer and the consumer must overlap. We next discuss the multistage kernel design that gives one way to accomplish this.

然而，该代码片段展示的是一个串行化的执行流程，其中生产者和消费者操作从未并发运行，因此它在实际应用中并不实用。在一个高效的流水线工作负载中，生产者和消费者的操作必须重叠。接下来，我们将讨论多阶段内核设计，这是一种实现此目标的方法。

### Multistage kernel design
Let’s use the TMA-specialized version of the Pipeline class, PipelineTmaAsync, to create a 2-stage pipeline used in a Hopper GEMM kernel that overlaps TMA with WGMMA. This kernel is launched with 128 threads (i.e., 1 warpgroup). We assume the reader is familiar with the syntax of TMA and WGMMA in CUTLASS, which we discussed in detail in two previous blogposts. As such, we omit the preparation of the tensors that go into the cute::copy and cute::gemm calls.
让我们使用 Pipeline 类的 TMA 专用版本 `PipelineTmaAsync`，来创建一个用于 Hopper GEMM 内核的双阶段流水线，该流水线将 TMA（张量内存加速）与 WGMMA（Warp 级张量核心矩阵乘法）重叠。该内核以 128 个线程（即 1 个 WarpGroup）启动。我们假设读者已经熟悉 CUTLASS 中 TMA 和 WGMMA 的语法，这在之前的两篇博客文章中已经详细讨论过。因此，我们将省略为 `cute::copy` 和 `cute::gemm` 调用准备张量的部分。

```cpp
using MainloopPipeline = typename cutlass::PipelineTmaAsync<2>;
using PipelineState = typename cutlass::PipelineState<2>;
 
typename MainloopPipeline::Params params;
// number of bytes transferred by TMA load per stage (A and B)
params.transaction_bytes = TmaTransactionBytes;
params.role = MainloopPipeline::ThreadCategory::ProducerConsumer;
params.is_leader = threadIdx.x == 0;
params.num_consumers = 128;
 
// Disregard clusters for this example
auto cluster_shape = Shape<_1,_1,_1>{};
 
// pipeline_storage is instance of cutlass::PipelineTmaAsync<2>::SharedStorage
// Has full_barrier and empty_barrier as members
// Located in the SharedStorage struct that manages objects in smem
MainloopPipeline pipeline(shared_storage.pipeline_storage, params, cluster_shape);
 
__syncthreads();
 
PipelineState smem_pipe_write = 
    cutlass::make_producer_start_state<MainloopPipeline>();
PipelineState smem_pipe_read;
 
// Prepare tensors for GEMM
// ...
 
// Issue the first TMA load with leader thread
if(threadIdx.x == 0) {
  pipeline.producer_acquire(smem_pipe_write);
  BarrierType *tmaBar = pipeline.producer_get_barrier(smem_pipe_write);
  // smem_pipe_write.index() == 0  
  copy(tma_load_a.with(*tmaBar, 0), tAgA(_,0), tAsA(_,0));
  copy(tma_load_b.with(*tmaBar, 0), tBgB(_,0), tBsB(_,0));
  ++smem_pipe_write;
}
 
for (int i = 0; i < k_tile_count - 1; ++i) {
  // Only leader thread issues TMA load
  if(threadIdx.x == 0) {
    pipeline.producer_acquire(smem_pipe_write);
    BarrierType *tmaBar = pipeline.producer_get_barrier(smem_pipe_write);
    auto write_stage = smem_pipe_write.index();
    copy(tma_load_a.with(*tmaBar, 0), tAgA(_,i+1), tAsA(_,write_stage));
    copy(tma_load_b.with(*tmaBar, 0), tBgB(_,i+1), tBsB(_,write_stage));
    ++smem_pipe_write;
  }
 
  // Compute on the completed load from prior iteration
  pipeline.consumer_wait(smem_pipe_read);
  auto read_stage = smem_pipe_read.index();
  // WGMMA
  warpgroup_arrive();
  gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), tCrC);
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  pipeline.consumer_release(smem_pipe_read);
  ++smem_pipe_read;
}
 
// Handle the last compute iteration
pipeline.consumer_wait(smem_pipe_read);
auto read_stage = smem_pipe_read.index();
warpgroup_arrive();
gemm(tiled_mma, tCrA(_,_,_,read_stage), tCrB(_,_,_,read_stage), tCrC);
warpgroup_commit_batch();
warpgroup_wait<0>();
pipeline.consumer_release(smem_pipe_read);
 
// Epilogue for writing out accumulator
axpby(alpha, tCrC, beta, tCgC);
```

Here, in each iteration of the main loop, the (i+1)th TMA load is issued asynchronously and the ith WGMMA computation executes, noting that smem_pipe_write and smem_pipe_read are offset from each other by one.

在此代码中，主循环的每次迭代中，第 (i+1) 次 TMA 加载会以异步方式发出，同时第 i 次 WGMMA 计算执行。需要注意的是，`smem_pipe_write` 和 `smem_pipe_read` 彼此之间偏移了一个阶段。

In this pseudocode, note that the cute::set_barrier_transaction_bytes method we used in the TMA blogpost (or its equivalent, cutlass::arch::arrive_and_expect_tx) doesn’t make an appearance. Instead, its function is taken over by producer_acquire in the PipelineTmaAsync class. Indeed, that method [does the following](https://github.com/NVIDIA/cutlass/blob/be60a0b27204078dc0f3f1d6ed4a95cdb2114111/include/cutlass/pipeline/sm90_pipeline.hpp#L401) internally, where stage and phase are the index and phase of its PipelineState argument:

在这段伪代码中，请注意我们在 TMA 博客文章中使用的 `cute::set_barrier_transaction_bytes` 方法（或其等效方法 `cutlass::arch::arrive_and_expect_tx`）并未出现。相反，其功能由 `PipelineTmaAsync` 类中的 `producer_acquire` 方法接管。实际上，该方法在内部执行以下操作，其中 `stage` 和 `phase` 是其 `PipelineState` 参数的索引和相位：

```cpp
if (barrier_token != BarrierStatus::WaitDone) {
   empty_barrier_ptr_[stage].wait(phase);
}
 
if (params_.is_leader) {
   full_barrier_ptr_[stage].arrive_and_expect_tx(params_.transaction_bytes);
}
```
Moreover, we use the producer_get_barrier method with argument smem_pipe_write in order to retrieve a pointer to full_barrier[smem_pipe_write.index()], as needed by the TMA TiledCopy objects tma_load_a and tma_load_b in the cute::copy call.

此外，我们使用 `producer_get_barrier` 方法并传入参数 `smem_pipe_write`，以获取指向 `full_barrier[smem_pipe_write.index()]` 的指针，这是 `cute::copy` 调用中 TMA `TiledCopy` 对象（`tma_load_a` 和 `tma_load_b`）所需要的。

With the cute::copy call thus linked to the mbarrier object full_barrier of the pipeline, we can then use the transaction count-based completion mechanism of TMA to signal the consumer that the buffer is ready to be used, obviating the need to invoke producer_commit from the pipeline object itself. This is why CUTLASS makes producer_commit a no-op for PipelineTmaAsync.
通过将 `cute::copy` 调用与流水线的 `mbarrier` 对象 `full_barrier` 关联起来，我们可以利用 TMA 基于事务计数的完成机制来通知消费者缓冲区已准备好使用，从而无需从流水线对象本身调用 `producer_commit`。这就是为什么在 CUTLASS 中，`producer_commit` 对于 `PipelineTmaAsync` 是一个空操作（no-op）的原因。
This way of structuring the pipelining allows for overlapping data transfer and computation, delivering on the potential of asynchronous operations to hide latency. Though we used TMA in this example, a similar technique is available in the Ampere architecture with cp.async. We discuss this in further detail in the Appendix. However, in the Hopper architecture, it is sometimes preferable to use a warp-specialized design instead of multistage, which we now explain.

这种流水线结构方式允许数据传输和计算重叠，充分发挥异步操作隐藏延迟的潜力。尽管我们在本例中使用了 TMA，但在 Ampere 架构中，类似的技巧可以通过 `cp.async` 实现。我们将在附录中进一步详细讨论这一点。然而，在 Hopper 架构中，有时更倾向于使用 **Warp 专用化设计** 而非多阶段设计，我们接下来对此进行解释。

### Warp-specialization
In the multistage kernel, each warp takes on both producer and consumer roles. Switching between the two roles is handled using the PipelineState abstraction, and the asynchrony of TMA load allows the two types of operations to overlap. An alternative strategy, warp specialization, assigns different roles to different warps, so that we have producer warps entirely dedicated to memory copy and consumer warps entirely dedicated to computations. As mentioned above, the warp schedulers can then hide latency by switching between the two types of warps. Note that unlike the multistage kernel, warp specialization does not inherently rely on asynchronous execution, but still benefits greatly from it in practice.
在多阶段内核中，每个 Warp 同时承担生产者和消费者的角色。两种角色之间的切换通过 `PipelineState` 抽象来管理，而 TMA 加载的异步性使得这两种操作能够重叠。另一种策略是 **Warp 专用化**，它将不同的角色分配给不同的 Warp，从而让某些 Warp 完全专注于内存拷贝（生产者），而其他 Warp 完全专注于计算（消费者）。如前所述，Warp 调度器可以通过在两种 Warp 之间切换来隐藏延迟。需要注意的是，与多阶段内核不同，Warp 专用化并不天然依赖异步执行，但在实践中仍然从中受益匪浅。

Specifically for our GEMM, the producer warps load data from global memory to shared memory using TMA, while the consumer warps compute tilewise GEMM using WGMMA. It is worth noting that in our simplified setting the execution flow in both types of warps is internally serial, i.e., the TMA and WGMMA instructions themselves are not being overlapped intra-warpgroup. However, there are more sophisticated kernel schedules that exploit the asynchrony of TMA and WGMMA to also achieve intra-warpgroup overlapping with other instructions, such as in FlashAttention-3.

具体到我们的 GEMM 实现中，生产者 Warp 使用 TMA 将数据从全局内存加载到共享内存，而消费者 Warp 使用 WGMMA 进行分块的 GEMM 计算。值得注意的是，在我们简化的设置中，两种 Warp 的执行流程在内部是串行的，也就是说，TMA 和 WGMMA 指令本身在 Warp 组内并未发生重叠。然而，更复杂的内核调度可以利用 TMA 和 WGMMA 的异步性，进一步实现 Warp 组内的指令重叠，例如在 FlashAttention-3 中的做法。

Warp-specialization is an especially attractive proposition for the Hopper architecture for three reasons（Warp 专用化对 Hopper 架构来说尤其具有吸引力，原因有三点）:

+ TMA is less register-intensive than earlier copy operations. （TMA 操作比早期的拷贝操作占用更少的寄存器。）
+ WGMMA can source its operands from shared memory, meaning that consumer warps don’t have to perform their own memory load operations. （WGMMA 可以直接从共享内存中获取操作数，这意味着消费者 Warp 不需要执行自己的内存加载操作。）
+ Hopper allows manual warpgroup-wide register (de)allocation via the setmaxnreg instruction. Thus, a larger portion of registers can be assigned to the consumer warps, which typically need more of them. （Hopper 架构允许通过 `setmaxnreg` 指令手动进行 Warp 组范围的寄存器分配和释放。因此，可以将更大比例的寄存器分配给通常需要更多寄存器的消费者 Warp。）

To expand on the last bullet point, each SM has a limited set of registers, and in architectures before Hopper, each warp was assigned a fixed, equal number of registers at kernel launch. This is fine for the multistage pipeline where every warp does identical work, but generally wasteful for a warp-specialization pattern: producer warps (which only load data) typically need fewer registers than consumer warps (which do math), especially when using TMA. For workloads that are register intensive, being able to utilize the wasted registers could mean allowing more warps per SM or avoiding register spilling.

针对最后一点展开来说，每个流式多处理器（SM）都有有限的寄存器资源，在 Hopper 架构之前的架构中，每个 Warp 在内核启动时会被分配固定且相等数量的寄存器。这在多阶段流水线中是可行的，因为所有 Warp 执行相同的工作；但对于 Warp 专用化模式来说，这种分配通常是浪费的：生产者 Warp（仅负责加载数据）通常需要的寄存器比消费者 Warp（负责数学计算）少，尤其是在使用 TMA 的情况下。对于寄存器需求较高的工作负载，能够利用这些被浪费的寄存器可能意味着每个 SM 可以容纳更多的 Warp，或者避免寄存器溢出。

Let us now present a snippet of warp-specialization code. As before, the Pipeline class abstracts the complexity of setting up warp-specialized kernels.

现在，我们来看一段 Warp 专用化的代码片段。与之前一样，Pipeline 类抽象了设置 Warp 专用化内核的复杂性。




```cpp
// Create the pipeline and the iterator for the stage
using MainloopPipeline = typename cutlass::PipelineAsync<2>;
using PipelineState = typename cutlass::PipelineState<2>;
 
// Producer warps
if (isProducerWarp(threadIdx.x)) {
  // Only one thread should be calling TMA
  if(isTMAThread(threadIdx.x)) { 
    PipelineState smem_pipe_write = 
      cutlass::make_producer_start_state<MainloopPipeline>();
    for (...) {
      pipeline.producer_acquire(smem_pipe_write);
      copy(...); // TMA
      ++smem_pipe_write;
    }
  }
}
// Consumer warps
else {
  PipelineState smem_pipe_read;
  for (...) {
    pipeline.consumer_wait(smem_pipe_read);
    // WGMMA
    pipeline.consumer_release(smem_pipe_read);
    ++smem_pipe_read;
  }
  // Epilogue
}
```

The format is similar to the basic pipeline we discussed earlier, but this time there is an outer conditional that splits the workload into the producer warps and the consumer warps. The epilogue belongs in the consumer warps since it involves writing out the accumulator held in the consumer threads’ registers.

格式与我们之前讨论的基本流水线类似，但这次增加了一个外部条件判断，用于将工作负载划分为生产者 Warp 和消费者 Warp。尾声部分（epilogue）属于消费者 Warp，因为它涉及将消费者线程寄存器中存储的累加器写入内存。

To see which warp and warp-group a thread is in, we can do the following.

要查看某个线程属于哪个 Warp 或 Warp 组，可以执行以下操作：

```cpp
int warp_group_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
int warp_group_thread_idx = threadIdx.x % 128;
```

The above snippet also uses the __shfl_sync operation, which is a warp-wide broadcast of a value (more information here). This is there to ensure that all threads in the warp get the same value.
上述代码片段还使用了 `__shfl_sync` 操作，这是一种在 Warp 范围内广播值的操作（更多信息可以参考这里）。它的作用是确保 Warp 中的所有线程都能获得相同的值。

Now let’s focus on how this applies to GEMM. In Part 1 of this series, we discussed the WGMMA instructions that are organized at the warpgroup level. As such, we also organize the producers and consumers at the warpgroup level. We use the TMA pipeline so that we can use TMA on the producer side.

现在让我们聚焦于这如何应用于 GEMM。在本系列的第一部分中，我们讨论了以 Warp 组为单位组织的 WGMMA 指令。因此，我们也以 Warp 组为单位组织生产者和消费者。我们使用 TMA 流水线，以便可以在生产者端利用 TMA。

For 2 stages and 2 warpgroups, we first change the initialization of the pipeline for the WS kernel as follows:

对于 2 个阶段和 2 个 Warp 组的情况，我们首先对 WS（Warp 专用化）内核的流水线初始化进行如下修改：

```cpp {.line-numbers}
using MainloopPipeline = typename cutlass::PipelineTmaAsync<2>;
using PipelineState = typename cutlass::PipelineState<2>;
 
typename MainloopPipeline::Params params;
params.transaction_bytes = TmaTransactionBytes; 
const int producerWarpGroupId = 0; 
if (warp_group_idx == producerWarpGroupId)
  params.role = MainloopPipeline::ThreadCategory::Producer;
else
  params.role = MainloopPipeline::ThreadCategory::Consumer;
params.is_leader = warp_group_thread_idx == 0;  
params.num_consumers = 128; 
 
auto cluster_shape = make_shape(Int<1>{},Int<1>{},Int<1>{});
 
// Create the pipeline
MainloopPipeline pipeline(shared_storage.pipeline_storage, params, cluster_shape);
```

We highlight line 12 to emphasize that, although params.num_consumers still equals 128, this now counts only the 128 threads of the consumer warpgroup, and not all 256 threads.

我们特别标出第 12 行，以强调尽管 `params.num_consumers` 仍然等于 128，但现在它仅统计消费者 Warp 组中的 128 个线程，而不是全部的 256 个线程。
Now on to the mainloop. The general structure is the same as the initial code sample, but there are a few differences for the producer side:

接下来进入主循环部分。总体结构与最初的代码示例相同，但在生产者端有一些区别：

```cpp {.line-numbers}
// Example values for Hopper GEMM with 1 consumer warpgroup
using LowerRegisterCount = Int<40>;
using HigherRegisterCount = Int<256>;
 
if (warp_group_idx == producerWarpGroupId) {
  cutlass::arch::warpgroup_reg_dealloc<LowerRegisterCount{}>();
  int lane_predicate = cute::elect_one_sync();
  if (warp_idx_in_warpgroup == 0 && lane_predicate) {
    PipelineState smem_pipe_write = 
      cutlass::make_producer_start_state<MainloopPipeline>();
    for (...) {
      pipeline.producer_acquire(smem_pipe_write);
      copy(...); // TMA
      ++smem_pipe_write;
    }
  }
} else { // consumer warpgroup
  cutlass::arch::warpgroup_reg_alloc<HigherRegisterCount{}>();
  PipelineState smem_pipe_read;
  for (...) {
    pipeline.consumer_wait(smem_pipe_read);
    gemm(...); // WGMMA
    pipeline.consumer_release(smem_pipe_read);
    ++smem_pipe_read;
  }
  // Epilogue to write out accumulator
  axpby(...);
}
```

In lines 6 and 18, we manually (de)allocate excess registers using a CUTLASS call, which in turn calls the PTX primitive setmaxnreg that adjusts the registers allocated to the threads in the warpgroup. As explained in the documentation, warpgroup_reg_dealloc<M>() releases extra registers to reduce the per-thread maximum register count to M, whereas warpgroup_reg_alloc<N>() requests additional registers in order to raise the per-thread maximum register count to N.

在第 6 行和第 18 行，我们通过一个 CUTLASS 调用手动分配或释放多余的寄存器，这实际上调用了 PTX 原语 `setmaxnreg`，以调整分配给 Warp 组中线程的寄存器数量。根据文档中的说明，`warpgroup_reg_dealloc<M>()` 会释放多余的寄存器，将每个线程的最大寄存器数量减少到 M，而 `warpgroup_reg_alloc<N>()` 则请求额外的寄存器，以将每个线程的最大寄存器数量增加到 N。

The exact numbers to use for these register counts depend on the algorithm and the constraints imposed by the hardware. In the Hopper architecture, one thread can own up to 255 registers, and setmaxnreg can be set to a value between 24 and 256 (inclusive) at multiples of 8. In general, for a Hopper GEMM WS kernel it is advisable to arrange for one CTA to occupy an entire SM. Therefore, we should try to choose register counts so that (a) a minimal number of registers is assigned to the producer warpgroup issuing TMA, and (b) the entire register file size of 64K per SM is used. For example, a 24/240/240 split would be generally effective to use with 1 producer warpgroup and 2 consumer warpgroups (this adds up to 504 < 512, and 512*128 = 64*1024), and likewise a 32/160/160/160 split would be used with 1 producer and 3 consumer warpgroups. Note also that the program will crash if one tries to allocate a total register count that exceeds the register file size.

这些寄存器数量的具体值取决于算法以及硬件施加的限制。在 Hopper 架构中，一个线程最多可以拥有 255 个寄存器，而 `setmaxnreg` 可以设置为 24 到 256 之间的值（包含两端），且必须是 8 的倍数。通常情况下，对于 Hopper 架构的 GEMM WS 内核，建议让一个 CTA 占用整个 SM。因此，我们应该选择寄存器分配的数量，使得：(a) 分配给发出 TMA 操作的生产者 Warp 组的寄存器数量最小化；(b) 充分利用每个 SM 的 64K 寄存器文件大小。例如，使用 24/240/240 的分配方式通常适用于 1 个生产者 Warp 组和 2 个消费者 Warp 组（总计为 504 < 512，且 512*128 = 64*1024）；类似地，32/160/160/160 的分配方式适用于 1 个生产者和 3 个消费者 Warp 组。需要注意的是，如果尝试分配的寄存器总数超过寄存器文件的大小，程序将会崩溃。

Furthermore, we must make sure that only one thread in a warpgroup ever calls TMA. In our code sample, we make sure that only the first warp is involved in this, and that one thread, chosen using elect_one_sync, is responsible for the TMA call. This code is for 2 warpgroups, but the same can be used with minimal changes for larger numbers of warpgroups and stages as well.

此外，我们必须确保一个 Warp 组中只有一个线程调用 TMA。在我们的代码示例中，我们确保只有第一个 Warp 参与此操作，并且通过 `elect_one_sync` 选出的一个线程负责发出 TMA 调用。这段代码适用于 2 个 Warp 组，但也可以稍作修改后用于更多 Warp 组和阶段的情况。

Choosing the number of warpgroups and stages to use should be done using careful profiling of the kernel. As a general rule of thumb for both, more stages and more warpgroups means more opportunity for parallelism and overlapping, but also uses more resources. In particular, using more stages requires more SMEM for the buffers, and using more warpgroups increases register pressure.

选择使用的 Warp 组数量和阶段数量时，应该通过对内核进行仔细的性能分析来决定。一般来说，更多的阶段和更多的 Warp 组意味着更多的并行机会和重叠操作，但也会消耗更多的资源。特别是，使用更多的阶段需要更多的共享内存（SMEM）来存储缓冲区，而使用更多的 Warp 组会增加寄存器压力。

## Performance
We used the CUTLASS Hopper GEMM tutorial code as the basis for both our multistage and warp-specialized GEMM kernels with half-precision (FP16) datatype. We additionally modified the code to accommodate FP32 accumulation and write out the output using TMA store. We then tuned both versions for MxNxK = 8192x8192x8192, with different tile sizes chosen for FP16 accumulation and FP32 accumulation. The tile sizes and stage count we selected are as follows (with bMxbNxbK dividing into MxNxK):

我们以 CUTLASS Hopper GEMM 教程代码为基础，构建了支持半精度（FP16）数据类型的多阶段和 Warp 专用化 GEMM 内核。此外，我们还对代码进行了修改，以支持 FP32 累加，并使用 TMA 存储操作将输出写回内存。随后，我们针对 \( M \times N \times K = 8192 \times 8192 \times 8192 \) 的矩阵规模对两个版本进行了调优，分别选择了适用于 FP16 累加和 FP32 累加的不同分块大小（tile size）。我们选择的分块大小和阶段数量如下（其中 \( bM \times bN \times bK \) 能够整除 \( M \times N \times K \)）：

+ FP16 accumulation: bM = 256, bN = 256, bK = 96, 2 stages, 4 MMA warpgroups. Cluster size (1, 2, 1).
+ FP32 accumulation: bM = 256, bN = 192, bK = 128, 2 stages, 2 MMA warpgroups. Cluster size (1, 2, 1).

+ **FP16 累加**：\( bM = 256 \)，\( bN = 256 \)，\( bK = 96 \)，2 个阶段，4 个 MMA Warp 组。集群大小为 \( (1, 2, 1) \)。
+ **FP32 累加**：\( bM = 256 \)，\( bN = 192 \)，\( bK = 128 \)，2 个阶段，2 个 MMA Warp 组。集群大小为 \( (1, 2, 1) \)。

We initialized matrices with random floating point numbers casted to FP16 and recorded the following TFLOP/s (10 iterations, average of 5 measurements):
我们用随机生成并转换为 FP16 的浮点数初始化矩阵，并记录了以下性能（TFLOP/s，基于 10 次迭代，取 5 次测量的平均值）：

+ FP16 accumulation: Multistage 531, WS 536. (**FP16 累加**：多阶段内核 531 TFLOP/s，Warp 专用化内核 536 TFLOP/s。)
+ FP32 accumulation: Multistage 477, WS 485. (**FP32 累加**：多阶段内核 477 TFLOP/s，Warp 专用化内核 485 TFLOP/s。)

Note that the theoretical peak performance for dense half-precision MMA on the H100 PCIe GPU is 750 TFLOP/s, so we achieve ~65% of the theoretical peak in the standard setting of FP32 accumulation. Both the multistage and WS kernels are available on Colfax’s github.

需要注意的是，H100 PCIe GPU 上密集半精度 MMA 的理论峰值性能为 750 TFLOP/s，因此我们在 FP32 累加的标准设置下实现了约 65% 的理论峰值性能。多阶段内核和 Warp 专用化内核的代码均可在 Colfax 的 GitHub 仓库中找到。

As a warning, note also that the CUTLASS Hopper GEMM tutorial code uses matrices initialized with ±1 chosen randomly, so it will report unrealistically good performance; see this article. For example, with matrices initialized with ±1, the performance of our multistage kernel with FP16 accumulation inflates from ~530 to ~630 TFLOP/s.

**注意**：CUTLASS Hopper GEMM 教程代码使用随机生成的 ±1 初始化矩阵，因此会报告不切实际的高性能结果；参见[这篇文章](https://developer.nvidia.com/blog/)。例如，在使用 ±1 初始化矩阵时，我们的多阶段内核在 FP16 累加下的性能从约 530 TFLOP/s 提升到约 630 TFLOP/s。

Now for comparison’s sake, the fastest CUTLASS FP16 Hopper GEMM kernel we measured using the CUTLASS profiler with 10 profiling iterations yields 630 TFLOP/s (~84% utilization). (Note: an earlier version of this article reported a lower number of ~74% utilization since it used an overly high number of profiling iterations, leading to thermal throttling with the 350W TDP of the H100 PCIe GPU.) This number was obtained by the following kernel:

为了对比，我们使用 CUTLASS 性能分析工具（CUTLASS Profiler）对最快的 CUTLASS FP16 Hopper GEMM 内核进行了测试（10 次分析迭代），其性能达到了 630 TFLOP/s（约 84% 的利用率）。（**注**：本文早期版本报告了一个较低的利用率约 74%，因为当时使用了过多的分析迭代次数，导致 H100 PCIe GPU 在 350W TDP 下出现热节流现象。）该性能数据由以下内核实现：

```
cutlass3x_sm90_tensorop_s64x256x16gemm_f16_f16_f32_void_f16_128x256x64_2x1x1_0_tnn_align8_warpspecialized_cooperative_epi_tma
```

Note that this CUTLASS kernel features the “Warp-Specialized Persistent Cooperative” design as described here. We expect that the gap between our current pipelined GEMM kernel and the fastest GEMM kernels will be largely bridged by implementing threadblock rasterization and a persistent kernel that overlaps prologue and epilogue between CTAs. Load balancing with Stream-K would also be a factor with more atypical problem geometries. In this square example, the Stream-K CUTLASS kernel performs almost as good (625 TFLOP/s).

需要注意的是，这个 CUTLASS 内核采用了“Warp 专用化持久化协作”设计（如本文所述）。我们预计，通过实现线程块光栅化（threadblock rasterization）以及在 CTAs 之间重叠前言（prologue）和后言（epilogue）的持久化内核，可以大大缩小我们当前流水线 GEMM 内核与最快 GEMM 内核之间的差距。对于更非典型的计算几何形状，使用 Stream-K 的负载均衡也会是一个重要因素。在这个方形矩阵的例子中，Stream-K CUTLASS 内核的表现几乎同样优秀（625 TFLOP/s）。

We now comment on the relevance of warpgroup-wide register reallocation for the WS kernel. To see register usage, we can compile our kernels using the following flag -Xptxas=--verbose. (Note: this flag does not work with --generate-code. Use --gencode instead.) With register reallocation in use, you will see a register usage count fixed as a function of the number of warpgroups used. For example, with 3 warpgroups in total:

现在我们来讨论 Warp 组范围寄存器重新分配对 Warp 专用化（WS）内核的相关性。要查看寄存器的使用情况，我们可以使用以下编译标志来编译我们的内核：`-Xptxas=--verbose`。（注意：此标志与 `--generate-code` 不兼容，请改用 `--gencode`。）在使用寄存器重新分配时，您会看到寄存器使用数量被固定为所使用的 Warp 组数量的函数。例如，在总共使用 3 个 Warp 组的情况下：

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers
```
Or with 4 warpgroups in total:
或者总共4个Warp 组：
```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers
```
Note that 168*3 = 504 and 128*4 = 512, which are the numbers that the sum of producer and consumer register counts must be less than or equal to (relatedly: this is why a 32/240/240 split doesn’t work with 3 warpgroups).

需要注意的是，\(168 \times 3 = 504\) 和 \(128 \times 4 = 512\)，这些数字是生产者和消费者寄存器总数必须小于或等于的限制值（相关地：这就是为什么在使用 3 个 Warp 组时，32/240/240 的分配方式无法正常工作的原因）。

On the other hand, it’s possible that register usage was so low to begin with that register reallocation doesn’t have any practical impact. For example, with FP16 accumulation, when removing the register reallocation, we see:

另一方面，如果初始寄存器使用量非常低，那么寄存器重新分配可能不会产生任何实际影响。例如，在 FP16 累加的情况下，当移除寄存器重新分配时，我们看到以下结果：

```
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 90 registers
```
Also, remeasuring times shows no impact from the change. But with FP32 accumulation, we see:
此外，重新测量时间表明，这一更改没有带来任何影响。但在使用 FP32 累加时，我们观察到：
```
    2784 bytes stack frame, 4764 bytes spill stores, 4760 bytes spill loads
ptxas info    : Used 168 registers
```
And when remeasuring times, we now get about 21 TFLOP/s, a catastrophic loss of performance! However, we note that adjusting tuning parameters to (bM = 128, bN = 256, bK = 128, 2 stages, 2 MMA warpgroups, cluster (2,1,1)) yields almost as good performance (460 TFLOP/s) with no spilling and no register reallocation.

而当重新测量性能时，我们现在只能得到大约 21 TFLOP/s 的性能，这是一个灾难性的性能损失！然而，我们注意到，通过将调优参数调整为（\(bM = 128\)、\(bN = 256\)、\(bK = 128\)、2 个阶段、2 个 MMA Warp 组、集群配置 \((2,1,1)\)），可以在没有寄存器溢出且不使用寄存器重新分配的情况下，获得几乎同样优异的性能（460 TFLOP/s）。

Finally, in fused WS kernel designs such as FlashAttention-3 that feature multiple accumulators held in registers, the use of register reallocation becomes mandatory to avoid excessive spilling.

最后，在像 FlashAttention-3 这样的融合 Warp 专用化（WS）内核设计中，由于需要在寄存器中保存多个累加器，寄存器重新分配的使用变得至关重要，以避免过多的寄存器溢出问题。

## Conclusion
In this article, we have presented a comprehensive picture of the pipelining technique. We introduced its goal of hiding latency by overlapping memory copy and math operations, and why this is integral to good performance. Then we presented two pipelining designs:
在本文中，我们全面介绍了流水线技术。我们阐述了其通过重叠内存拷贝和数学运算来隐藏延迟的目标，并解释了为什么这对实现高性能至关重要。接着，我们介绍了两种流水线设计：

+ Multistage: Masking data transfer by using asynchronous copy (TMA on Hopper or cp.async on Ampere) to load the next set of data, while computing on the current set. Warps take on both producer and consumer roles. (**多阶段流水线**：通过使用异步拷贝（Hopper 上的 TMA 或 Ampere 上的 cp.async）加载下一批数据，同时对当前数据进行计算，从而掩盖数据传输延迟。Warp 同时承担生产者和消费者的角色。)
+ Warp-specialization: Specializing warps into producers and consumers, and having them run concurrently. Either producer or consumer operations can in addition be asynchronous (e.g., TMA and WGMMA on Hopper). (**Warp 专用化**：将 Warp 专用于生产者或消费者角色，并让它们并发运行。此外，生产者或消费者的操作可以是异步的（例如，Hopper 上的 TMA 和 WGMMA）。)

We went into detail on how to use the CUTLASS Pipeline classes to manage the synchronization logic necessary for implementing both pipelining strategies in a Hopper GEMM kernel. Finally, we did a comparison between the two types of pipelines for the GEMM example. Although the two performed about equally well in our simplified setting, in practice the best performing Hopper GEMM kernels use warp-specialization (for example, as demonstrated by the CUTLASS profiler).

我们详细讲解了如何使用 CUTLASS Pipeline 类来管理在 Hopper GEMM 内核中实现这两种流水线策略所需的同步逻辑。最后，我们在 GEMM 示例中对两种流水线进行了比较。尽管在我们简化的设置中两者的性能表现相当，但在实际应用中，性能最佳的 Hopper GEMM 内核通常采用 Warp 专用化（例如，CUTLASS 性能分析工具所展示的结果）。

In Part 3 of this tutorial, we will discuss strategies to schedule the overall kernels, including threadblock rasterization, persistent kernels, and finally a recent innovation called Stream-K GEMM.

在本教程的第三部分中，我们将讨论整体内核调度的策略，包括线程块光栅化（threadblock rasterization）、持久化内核（persistent kernels），以及最近的一项创新技术——Stream-K GEMM。

## Appendix: Pipelining for an Ampere GEMM
In the main part of this article we discussed pipelining using TMA for memory transfer and WGMMA for compute. Both of these features were introduced with the Hopper architecture (sm90), so they will not work for older architectures. Implementing a similar paradigm in an older architecture requires some extra steps. As such, for completeness, we also discuss how to implement pipelining for GEMM in the Ampere architecture (sm80). Specifically, we study the implementation in the CUTLASS example for sm80. Compared to the code for sm90 we presented in the article, writing for Ampere introduces two complications:

在本文的主要部分中，我们讨论了使用 TMA 进行内存传输和使用 WGMMA 进行计算的流水线技术。这两项功能都是随着 Hopper 架构（sm90）引入的，因此它们无法在更早的架构上运行。要在更早的架构中实现类似的范式需要一些额外的步骤。为了完整性，我们还讨论了如何在 Ampere 架构（sm80）中实现 GEMM 的流水线。具体来说，我们研究了 CUTLASS 示例中针对 sm80 的实现。与本文中展示的 sm90 代码相比，为 Ampere 编写代码时会引入两个复杂性：

+ Ampere has asynchronous instructions for loading from GMEM to SMEM (cp.async), but no warp-specific control over register allocation. This discourages us from using warp-specialization and encourages us to write a multistage pipeline where each warp takes on both producer and consumer roles. (Ampere 提供了从全局内存（GMEM）到共享内存（SMEM）的异步加载指令（`cp.async`），但没有对寄存器分配进行 Warp 级别的控制。这使得我们不太倾向于使用 Warp 专用化，而是更倾向于编写一个多阶段流水线，在其中每个 Warp 同时承担生产者和消费者的角色。)

+ Unlike in WGMMA, which can source both its operands directly from SMEM, here MMA operands have to be loaded from registers (RMEM). Thus, further instructions are needed to load from SMEM to RMEM before the MMA can run. Moreover, we can also pipeline the SMEM to RMEM loads to potentially improve performance, which introduces additional complexity into the overall design. (与 WGMMA 不同（WGMMA 可以直接从 SMEM 获取其操作数），这里的 MMA 操作数必须从寄存器（RMEM）中加载。因此，在 MMA 执行之前，需要额外的指令将数据从 SMEM 加载到 RMEM。此外，我们还可以对从 SMEM 到 RMEM 的加载进行流水线化，以潜在提升性能，但这为整体设计引入了额外的复杂性。)

![The Ampere GEMM hides latency with two nested pipelines.](../imgs/software-pipeline.png)
Figure 3. The Ampere GEMM hides latency with two nested pipelines. Image from the CUTLASS documentation.

Figure 3, from the CUTLASS documentation, shows the overall structure of the kernel. (This image predates Ampere and so misrepresents Ampere in one small aspect: using cp.async, “load global” and “store shared” aren’t separate stages, but a single machine instruction.) Each iteration of the main loop initiates asynchronous loads of later tiles from GMEM into SMEM using the Ampere cp_async instructions, which are overlapped with work on the current tile. This outer pipeline is similar to the multistage pipeline we constructed for Hopper. An inner, unrolled loop loads successive fragments of the tile from SMEM to RMEM and does math on them. Although these operations are synchronous, we can still reduce their latency by a technique from CPU computing called (confusingly, in this context) software pipelining.

图 3 来自 CUTLASS 文档，展示了内核的整体结构。（该图早于 Ampere 架构，因此在一小方面对 Ampere 的描述不够准确：使用 cp.async 时，“从全局内存加载”和“存储到共享内存”并不是分开的阶段，而是一条机器指令。）主循环的每次迭代都会使用 Ampere 的 cp_async 指令异步加载后续块（tiles）从全局内存（GMEM）到共享内存（SMEM），这些操作与当前块的处理重叠。这个外部流水线类似于我们为 Hopper 构建的多阶段流水线。内部的一个展开循环则从共享内存（SMEM）加载连续的片段到寄存器（RMEM），并对其进行数学运算。尽管这些操作是同步的，我们仍然可以通过一种来自 CPU 计算的技术（在这个上下文中令人困惑地称为软件流水线）来减少它们的延迟。

Let’s begin by examining the outer pipeline, which starts with a pre-fetch stage before the main loop:
让我们首先分析外部流水线，它在主循环之前包含一个预取阶段：

```cpp
TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<TA>, TA>{},
                                    Layout<Shape<_32,_8>,Stride<_8,_1>>{}, // Thr layout 32x8 k-major
                                    Layout<Shape< _1,_1>>{});              // Val layout  1x1
TiledCopy copyB = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<TB>, TB>{},
                                    Layout<Shape<_32,_8>,Stride<_8,_1>>{}, // Thr layout 32x8 k-major
                                    Layout<Shape< _1,_1>>{});              // Val layout  1x1
 
// Number of tiles left to copy
int k_tile_count = size<3>(tAgA);
// Current tile index in gmem to read from
int k_tile_next = 0;
 
// Initial load. Start async loads for all pipes but the last.
for (int k_pipe = 0; k_pipe < K_PIPE_MAX-1; ++k_pipe) {
  copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,k_pipe));
  copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,k_pipe));
  cp_async_fence();
  --k_tile_count;
  if (k_tile_count > 0) { ++k_tile_next; }
}
 
// wait for first tile to be available before proceeding
cp_async_wait<K_PIPE_MAX-2>();
__syncthreads();
```

The copies are issued asynchronously using CUTLASS’s cp_async API, which wraps cp.async PTX instructions. To explain the methods used here:
这些拷贝操作通过 CUTLASS 的 `cp_async` API 异步发出，该 API 封装了 `cp.async` PTX 指令。以下是对这里使用的方法的解释：

+ Copies using cp.async are separated into “commit groups” using cp_async_fence(). In this example, each commit group copies one tile from A and one from B. (使用 `cp.async` 的拷贝操作通过 `cp_async_fence()` 被划分为“提交组”（commit groups）。在本例中，每个提交组从矩阵 A 和矩阵 B 中分别拷贝一个块（tile）。)
+ cp_async_wait<N>() instructs the CTA to wait until at most the N most recently launched commit groups are still in flight. In this example, we launched K_PIPE_MAX-1 commit groups, so cp_async_wait<K_PIPE_MAX-2>() is equivalent to waiting until the oldest group completes, i.e., until the 0th tiles of A and B have been copied. Other commit groups could complete before the oldest one, but the call waits for the oldest one. (`cp_async_wait<N>()` 指示线程块（CTA）等待，直到最多有 N 个最近启动的提交组仍在进行中。在本例中，我们启动了 `K_PIPE_MAX-1` 个提交组，因此 `cp_async_wait<K_PIPE_MAX-2>()` 等价于等待最旧的提交组完成，即等待矩阵 A 和 B 的第 0 个块完成拷贝。其他较新的提交组可能在此之前完成，但该调用会等待最旧的那个。)

Here’s the main loop of the kernel, omitting the SMEM->RMEM load and the computation to focus on the GMEM->SMEM pipeline:

以下是内核的主循环代码，省略了从共享内存到寄存器（SMEM->RMEM）的加载和计算部分，专注于从全局内存到共享内存（GMEM->SMEM）的流水线：

```cpp
while (k_tile_count > -(K_PIPE_MAX-1)) {
  // handling a single block in a tiled gemm
  for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
    // Start the async copies for the next tile. 
    if (k_block == 0) {
      copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,smem_pipe_write));
      copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,smem_pipe_write));
      cp_async_fence();
 
      --k_tile_count;
      if (k_tile_count > 0) { ++k_tile_next; }
  }
 
  // Load block from SMEM to RMEM (omitted)
 
  if (k_block == K_BLOCK_MAX-1) {
    // wait for the previous copies to complete
    cp_async_wait<K_PIPE_MAX-2>();
    __syncthreads();
  }
 
  // Compute on block (omitted)
}
}
```

The outline is essentially the same as in the pre-fetch. At the beginning of each stage of the outer loop, another asynchronous copy is initiated. At the end of the loop stage, the CTA waits for the copy of the next necessary tile. Towards the very end of the computation, the pipeline runs out of GMEM tiles to copy. The code represents this by k_tile_count <= 0, and fires off unused dummy copies.

整体结构与预取阶段基本相同。在外层循环的每个阶段开始时，会启动另一个异步拷贝操作。在循环阶段结束时，线程块（CTA）会等待下一个必要块的拷贝完成。在计算接近尾声时，流水线中不再有需要从全局内存（GMEM）拷贝的块。代码通过 `k_tile_count <= 0` 表示这一状态，并发出一些未使用的虚拟拷贝操作。

Note that the example does not use the CUTLASS Pipeline class, since we don’t need to use an mbarrier object to manage synchronization. Instead, the example manually sets up synchronization to switch between data buffers. Then, the inner loop is over the size of the buffer, to keep track of which buffer to use. Despite the different details, the overall structure is identical to the simple pipeline example from the article.

需要注意的是，该示例并未使用 CUTLASS 的 Pipeline 类，因为我们不需要使用 `mbarrier` 对象来管理同步。相反，示例手动设置了同步逻辑以在数据缓冲区之间切换。然后，内层循环遍历缓冲区的大小，以跟踪要使用的缓冲区。尽管具体实现细节不同，但整体结构与本文中的简单流水线示例完全一致。

We finally turn to the inner loop containing the SMEM->RMEM load and MMA. Now, SMEM->RMEM transfer is significantly faster than GMEM->SMEM, but the access latency is still high enough that it is beneficial to overlap the load time with the math. The concept here is identical to the GMEM->SMEM case: we have additional buffers (registers) to which we issue load instructions, while the computation runs on other registers. However, instead of the explicit asynchronous calls, we will rely on software pipelining.

最后，我们来看包含共享内存到寄存器（SMEM->RMEM）加载和矩阵乘积累加（MMA）的内层循环。SMEM->RMEM 的传输速度显著快于 GMEM->SMEM，但访问延迟仍然足够高，因此将加载时间与计算重叠仍然是有益的。这里的核心概念与 GMEM->SMEM 的情况相同：我们使用额外的缓冲区（寄存器）来发出加载指令，同时计算在其他寄存器上运行。然而，与显式的异步调用不同，我们将依赖于**软件流水线**技术。

Software pipelining is an optimization technique for maximizing hardware utilization by removing dependencies from consecutive high-latency instructions. Specifically for us, if the SMEM->RMEM load and the computation are independent both in terms of hardware and data, then they can run concurrently. Loading from SMEM to RMEM is handled by LSU (Load/Store Unit), while computation is handled by a computational unit (e.g., tensor cores). While not publicly documented, it’s generally believed that these hardware components can run concurrently, so hardware dependency is not an issue. Data dependency, however, can be an issue. 

软件流水线是一种优化技术，通过消除连续高延迟指令之间的依赖关系来最大化硬件利用率。具体到我们的场景，如果 SMEM->RMEM 加载与计算在硬件和数据方面都是独立的，那么它们可以并发运行。从 SMEM 到 RMEM 的加载由 LSU（加载/存储单元）处理，而计算则由计算单元（例如张量核心）负责。尽管没有公开文档说明，但普遍认为这些硬件组件可以并发运行，因此硬件依赖性不是问题。然而，数据依赖性可能是一个问题。

Consider the following:
考虑以下情况：
```cpp
for (i=0; i<N-1; i++) {
  load2rmem(i);
  compute(i);
}
```

The problem here is that compute(i) can not start until load2rmem(i) is completed because it needs the data loaded by the load operation. This data dependence makes these two operations sequential. So just like we did with the GMEM->SMEM pipeline, we load the next buffer.
问题在于，`compute(i)` 必须等待 `load2rmem(i)` 完成后才能开始，因为它需要加载操作所获取的数据。这种数据依赖性使得这两个操作变成了顺序执行的关系。因此，就像我们在 GMEM->SMEM 流水线中所做的那样，我们需要加载下一个缓冲区。

```cpp
load2rmem(0);
for (i=0;i<N-1; i++) {
  load2rmem(i+1);
  compute(i);
}
compute(N-1);
```
Now there are no dependencies, data or hardware, between the load and compute, and so they can be executed concurrently. In the sm80 CUTLASS example, this is handled by the following lines.

现在，加载操作和计算操作之间没有任何数据或硬件依赖关系，因此它们可以并发执行。在 sm80 的 CUTLASS 示例中，这通过以下代码行实现：

```cpp
CUTE_UNROLL
for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
  // Load A, B shmem->regs for k_block+1
  auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
  copy(tCsA_p(_,_,k_block_next), tCrA(_,_,k_block_next));
  copy(tCsB_p(_,_,k_block_next), tCrB(_,_,k_block_next));
 
  // Thread-level register gemm for k_block
  gemm(mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
}
```

Here, both tCrA and tCrB are RMEM references created by CUTLASS’s make_fragment calls. The copy commands are able to run concurrently with the GEMM because they are accessing different k_block values.

在这里，`tCrA` 和 `tCrB` 都是由 CUTLASS 的 `make_fragment` 调用创建的寄存器内存（RMEM）引用。这些拷贝命令能够与 GEMM 并发运行，因为它们访问的是不同的 `k_block` 值。

## Bibliography

[1] Michael Bauer, Henry Cook, and Bruce Khailany. 2011. “CudaDMA: optimizing GPU memory bandwidth via warp specialization.” In Proceedings of 2011 International Conference for High Performance Computing, Networking, Storage and Analysis (SC ’11). Association for Computing Machinery, New York, NY, USA, Article 12, 1–11. https://doi.org/10.1145/2063384.2063400

[2] Michael Bauer, Sean Treichler, and Alex Aiken. 2014. “Singe: leveraging warp specialization for high performance on GPUs”. In Proceedings of the 19th ACM SIGPLAN symposium on Principles and practice of parallel programming (PPoPP ’14). Association for Computing Machinery, New York, NY, USA, 119–130. https://doi.org/10.1145/2555243.2555258