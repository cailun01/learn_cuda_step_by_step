# [CUTLASS Tutorial: Mastering the NVIDIA® Tensor Memory Accelerator (TMA)](https://research.colfax-intl.com/tutorial-hopper-tma/)
TMA (Tensor Memory Accelerator) is a new feature introduced in the NVIDIA Hopper™ architecture for doing asynchronous memory copy between a GPU’s global memory (GMEM) and the shared memory (SMEM) of its threadblocks (i.e., CTAs). Compared to prior approaches, TMA offers a number of advantages, such as (1) improving GPU utilization through facilitating [warp-specialized kernel](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/efficient_gemm.md#hopper-warp-specialization) schedules via asynchrony, and (2) handling the computation of auxiliary copy data such as addresses and strides in a single-threaded manner via the TMA copy descriptor, which is both more register-efficient and necessarily handles predication (e.g., out-of-bounds checks). These advantages are well articulated in NVIDIA’s [technical blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) and [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator), which we highly recommend to readers for understanding the rationales behind the design of TMA.
TMA（张量内存加速器）是NVIDIA Hopper™架构中引入的一个新特性，用于在GPU的全局内存（GMEM）与线程块（即CTA）的共享内存（SMEM）之间进行异步内存复制。与以往的方法相比，TMA提供了若干优势，例如：（1）通过异步性促进实现了warp专业化的核心（warp-specialized kernel）调度，从而提高了GPU利用率；（2）通过TMA复制描述符（TMA copy descriptor）以单线程方式处理如地址和跨距等辅助复制数据的计算，这种方式不仅更节省寄存器，又能自动处理条件执行（例如，越界检查）。这些优势在NVIDIA的技术博客和Hopper调优指南中有详细的阐述，我们强烈推荐给读者阅读，以便理解TMA设计背后的理由。

In contrast to those sources, this blog post is focused on achieving an operational understanding of how to write kernels that use TMA. Throughout, we rely on the CuTe library, in which TMA is exposed through APIs wrapping lower-level GPU instructions. These instructions include PTX instructions [cp.async.bulk.tensor](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) and [cp.reduce.async.bulk.tensor](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-reduce-async-bulk-tensor), as well as the `cuTensorMap` operand, which we will also discuss in this post.
与那些资料来源不同，这篇博客文章专注于帮助读者获得如何编写使用TMA（张量内存加速器）的内核的实操性理解。在此过程中，我们依赖于[CuTe](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cute/00_quickstart.md)库，该库通过封装较低层级GPU指令的API来暴露TMA。这些指令包括PTX指令cp.async.bulk.tensor和cp.reduce.async.bulk.tensor，以及我们也会在这篇文章中讨论的cuTensorMap操作数。

We organize this blog post into three main sections: the first about TMA load, the second about TMA store, and lastly the third covering more advanced operations such as TMA store reduce and TMA load multicast. In essence, TMA load copies (“loads”) data from the GPU’s GMEM into one of its CTA’s SMEM, while TMA store copies (“stores”) data from a CTA’s SMEM to the GPU’s GMEM. Since TMA load, TMA store, and the more advanced variants share many concepts, we will introduce the bulk of the necessary concepts in the TMA load section and only focus on the remaining differences in the subsequent sections.
我们把这个博客文章组织成三个主要部分：第一部分关于TMA加载（TMA load），第二部分关于TMA存储（TMA store），最后第三部分涵盖更高级的操作，如TMA存储规约（TMA store reduce）和TMA加载多播（TMA load multicast）。实际上，TMA加载将数据从GPU的全局内存（GMEM）复制（“加载”）到其中一个CTA的共享内存（SMEM）中，而TMA存储则将数据从一个CTA的共享内存复制（“存储”）到GPU的全局内存中。由于TMA加载、TMA存储及更高级的变体共享许多概念，我们将在TMA加载部分介绍大部分必要的概念，并且只在后续部分关注剩余的区别。

Also, given that TMA is an asynchronous operation (executed in the [async proxy](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#async-proxy)), we will need to use certain memory consistency enforcement tools, such as async memory barrier (i.e., [mbarrier](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier)) and async memory fence (i.e., [fence.proxy.async](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar-fence)), to ensure correct behavior of the kernel. Synchronization is a vast topic of discussion by itself, so we will only cover these concepts to the degree needed for their practical use.
此外，鉴于TMA是一个异步操作（在异步代理中执行），我们将需要使用某些内存一致性强制工具，如异步内存屏障（即，mbarrier）和异步内存栅栏（即，fence.proxy.async），以确保内核的正确行为。同步本身是一个广泛的话题，所以我们只会覆盖这些概念中实际使用所需的程度。

Finally, for readers looking for a resource that covers many of the same points with no reference to CUTLASS or CuTe concepts, we recommend the [treatment of TMA](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/#asynchronous-data-copies-using-the-tensor-memory-accelerator-tma) in the CUDA® programming guide.
最后，如果有读者不想涉及CUTLASS或CuTe的概念，但是又想知道TMA的要点，我们推荐CUDA®编程指南中对TMA的阐述。

# 1. TMA Load
TMA load copies data from GMEM into SMEM. In this section, we demonstrate how to write a kernel that uses TMA load for this goal. A kernel that uses TMA load is quite different from a kernel that uses other memory copy methods, so we will first show how to write such a kernel for a simple example task. Then, we will explain the involved concepts.
TMA加载将数据从全局内存（GMEM）复制到共享内存（SMEM）。在这一部分，我们将演示如何编写一个使用TMA加载来达成这一目标的内核。使用TMA加载的内核与使用其他内存复制方法的内核有很大不同，因此我们首先会展示如何为一个简单的示例任务编写这样的内核。然后，我们会解释涉及的概念。

## Example task
To demonstrate the usage of TMA load, we consider a simple task of tiling a 2D row-major matrix. We are given a matrix A of shape `[m,n]` and two positive integers `CTA_M` and `CTA_N`. Note that `CTA_M` and `CTA_N` are known at compilation time, while m and n are given to us at runtime via the matrix A. For simplicity, let’s also assume that m % CTA_M == n % CTA_N == 0, though we will see later that this requirement can be relaxed.
为了演示TMA加载的使用，我们考虑一个简单的任务，即对一个二维行主矩阵进行分块。给定一个形状为`[m, n]`的矩阵A以及两个正整数`CTA_M`和`CTA_N`。需要注意的是，`CTA_M`和`CTA_N`在编译时已知，而`m`和`n`则是在运行时通过矩阵A提供给我们。为简单起见，假设`m % CTA_M == n % CTA_N == 0`，尽管我们之后会看到这一要求可以放宽。


We launch a grid of CTAs with size {m/CTA_M, n/CTA_N, 1}, where the SMEM of the (i,j)-th CTA holds the (i,j)-th tile with shape [CTA_M, CTA_N] from A. We can depict this assignment in numpy pseudocode as:
我们启动一个大小为`{m/CTA_M, n/CTA_N, 1}`的CTA网格，其中第(i,j)个CTA的共享内存持有来自A的形状为[CTA_M, CTA_N]的第(i,j)个分块。我们可以用numpy伪代码表示这个分配如下：
```py
A = np.random.uniform(M, N)
for i in range(M):
  for j in range(N):
    cta_i_j = A.reshape(M // CTA_M, CTA_M, N // CTA_N, N)[i, :, j, :]
```
The two-step process. To perform this task, we use TMA load. In CuTe, a TMA load operation is implemented in two steps. The first step is the construction of the TMA copy descriptor in the host code, while the second step is the execution of the actual TMA load using this descriptor inside the kernel code. Note that this two-step process is different from what we normally do with CuTe’s TiledCopy — where all the copy steps are written in the kernel code — as shown in [this tutorial](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/examples/cute/tutorial/tiled_copy.cu#L120-L124).  
**The two-step process.** 为了执行此任务，我们使用TMA加载。在CuTe中，TMA加载操作通过两个步骤实现。第一步是在主机代码中构建TMA复制描述符（TMA copy descriptor），而第二步则是在内核代码中使用该描述符执行实际的TMA加载。需要注意的是，这个两步过程与我们通常使用CuTe的TiledCopy时不同 —— 在TiledCopy中，所有的复制步骤都在内核代码中编写 —— 如[这个教程](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/examples/cute/tutorial/tiled_copy.cu#L120-L124)所示。

## Host code
On the host, we create three objects: the GMEM tensor which we copy from, the layout of the SMEM tensor on each of the CTAs that we copy into, and a tma_load object that takes these two as arguments. Note that since we create the SMEM layout on the host, all CTAs will share the same SMEM layout for the purposes of the TMA load. Once we have these objects, they can be passed to the kernel on device, inside of which the TMA load operation is invoked.
在主机上，我们创建三个对象：一个是我们要从中复制的GMEM张量，一个是每个CTA要复制到的SMEM张量的布局，以及一个接受这两个对象作为参数的tma_load对象。需要注意的是，由于我们在主机上创建了SMEM布局，因此所有CTA将共享相同的SMEM布局以进行TMA加载。一旦有了这些对象，它们就可以被传递给设备上的内核，在内核中调用TMA加载操作。

The entire code block on the host is:
host上的代码如下：

```cpp {.line-numbers}
template <typename T, int CTA_M, int CTA_N>
void host_fn(T* data, int M, int N) {
  using namespace cute;
 
  // create the GMEM tensor
  auto gmem_layout = make_layout(make_shape(M, N), LayoutRight{});
  auto gmem_tensor = make_tensor(make_gmem_ptr(T), gmem_layout);
 
  // create the SMEM layout
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
 
  // create the TMA object
  auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, gmem_tensor, smem_layout);
 
  // invoke the kernel
  tma_load_kernel<CTA_M, CTA_N>
                 <<<1, dim3{M / CTA_M, N / CTA_N, 1}>>>
                 (tma_load, gmem_tensor, smem_layout);
}
```
The lines that create gmem_layout, gmem_tensor, and smem_tensor simply use basic CuTE concepts, so we refer readers to these CuTe tutorials for a memory refresh. Here, we focus on explaining the tma_load object. This object is an instance of cute::TiledCopy, which holds the information and implements the methods to perform a CTA-wide copy operation. In the code snippet, the tma_load object is created via this explicit default of the cute::make_tma_copy function. This function’s full implementation has some nuances, which we will dive into when we discuss MULTICAST later in this blog post, but the explicit default suffices for most use cases, such as our example task. We recommend using the explicit default to avoid unnecessary complications (and bugs).
创建gmem_layout、gmem_tensor和smem_tensor的这几行代码只是使用了基本的CuTe概念，因此我们建议读者参考相关的[CuTe教程](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/media/docs/cute/03_tensor.md)以回顾这些内容。这里，我们将重点解释tma_load对象。这个对象是`cute::TiledCopy`的一个实例，它持有信息并实现了执行CTA范围复制操作的方法。在代码片段中，tma_load对象通过cute::make_tma_copy函数的[显式默认值](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/include/cute/atom/copy_traits_sm90_tma.hpp#L1206-L1217)创建。这个函数的完整实现有一些细微之处，我们将在本博客文章后面讨论`MULTICAST`时深入探讨，但是对于大多数使用场景，比如我们的示例任务，显式默认值已经足够。我们建议使用显式默认值以避免不必要的复杂性（以及潜在的错误）。

Let’s look into the signature that we used for make_tma_copy:
让我们看一下我们调用make_tma_copy的签名：
```cpp
// create the TMA object
auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, gmem_tensor, smem_layout);
```
+ Its last two arguments are gmem_tensor and smem_layout. Under the hood, make_tma_copy uses this information to create a TmaDescriptor, which is just an alias for [CUtensorMap](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/include/cute/arch/copy_sm90_desc.hpp#L178). This descriptor object is used inside the TMA kernel. (它的最后两个参数是`gmem_tensor`和`smem_layout`。实际上，make_tma_copy使用这些信息来创建一个TmaDescriptor，这是CUtensorMap的别名。这个描述符对象在TMA内核中使用。)
+ Its first argument is an instance of [SM90_TMA_LOAD](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/include/cute/arch/copy_sm90_tma.hpp#L269). This object dispatches the copy operation to the desired cp.async.bulk.tensor PTX call, which we will go into deeper in the third section below. (它的第一个参数是一个SM90_TMA_LOAD的实例。此对象将复制操作分派到所需的`cp.async.bulk.tensor` PTX调用，我们将在下面的第三部分深入探讨这一点。)


## Kernel code
上面的代码块使用了tma_load_kernel核函数，它的定义如下：
```cpp {.line-numbers}
template <typename T, int CTA_M, int CTA_N, class TmaLoad, class GmemTensor>
void tma_load_kernel(__grid_constant__ const TmaLoad tma_load, GmemTensor gmem_tensor) {
  using namespace cute;
  constexpr int tma_transaction_bytes = CTA_M * CTA_N * sizeof(T);
 
  __shared__ T smem_data[CTA_M * CTA_N];
  __shared__ uint64_t tma_load_mbar;
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(smem_data), smem_layout);
 
  if (threadIdx.x == 0) {
    auto gmem_tensor_coord = tma_load.get_tma_tensor(shape(gmem_tensor));
 
    auto gmem_tensor_coord_cta = local_tile(
        gmem_tensor_coord,
        Tile<Int<CTA_M>, Int<CTA_N>>{},
        make_coord(blockIdx.x, blockIdx.y));
 
    initialize_barrier(tma_load_mbar, /* arrival count */ 1);
 
    set_barrier_transaction_bytes(tma_load_mbar, tma_transaction_bytes);
 
    auto tma_load_per_cta = tma_load.get_slice(0);
    copy(tma_load.with(tma_load_mbar),
         tma_load_per_cta.partition_S(gmem_tensor_coord_cta),
         tma_load_per_cta.partition_D(smem_tensor));
  }
  __syncthreads();
  wait_barrier(tma_load_mbar, /* phase */ 0);
 
  // after this line, the TMA load is finished
}
```

First, at line 2, the tma_load argument for the kernel must be annotated with `__grid_constant__ const`. If we have two tensors that we want to copy from GMEM into SMEM, each of them must have its own TiledCopy instance, and each instance must be `__grid_constant__ const`. This is a requirement for passing a cuTensorMap from host to device as [documented here](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/#asynchronous-data-copies-using-the-tensor-memory-accelerator-tma), for instance.

首先，在第2行的函数签名中，传递给内核的tma_load参数必须用`__grid_constant__ const`进行注解。如果我们有两个想要从GMEM复制到SMEM的张量，那么每个张量都必须有自己的TiledCopy实例，且每个实例都必须是`__grid_constant__ const`。这是将cuTensorMap从主机传递到设备的要求之一，例如在这里有文档说明。

The next important point is that for a TMA copy, only one thread will be responsible for issuing the TMA operation. In the code snippet, all the TMA-related variables and instructions are contained in the if block starting at line 12, which is only executed by thread 0. On the other hand, line 30 contains an instruction for all threads in the CTA to wait for the TMA operations to finish.

下一个要点是，对于一个TMA复制操作，仅有一个线程负责发出TMA操作指令。在代码片段中，所有与TMA相关的变量和指令都包含在从第12行开始的if代码块中，该代码块仅由线程0执行。另一方面，第30行包含了一个让CTA中的所有线程等待TMA操作完成的指令。

## Coordinates and Arithmetic tuples
For now, let’s look into the TMA load logic. This starts at line 13, where we create a gmem_tensor_coord object that holds the coordinates of the GMEM tensor to be copied. If we try the following:
目前，让我们深入了解一下TMA加载逻辑。这从第13行开始，我们创建了一个gmem_tensor_coord对象，该对象保存了要复制的GMEM张量的坐标。如果我们尝试如下操作：

```cpp
if (cute::thread(0)) { cute::print(gmem_tensor_coord); }
```
接着我们看到输出如下： (for M=N=1024):

```
ArithTuple(_0,_0) o (1024,1024):(_1@1,_1@0)
```

Lines 15-18 are self-explanatory for readers familiar with the way tiled copy works in CuTe, where a GMEM tensor is tiled into smaller partitions, and each CTA slices into the tiled tensor according to the block coordinate to obtain its view of GMEM. Note however that the partitioning applies to the aforementioned ArithTuple representing the coordinates of gmem_tensor, instead of to gmem_tensor itself. In particular, the ArithTuple is partitioned into tiles of shape [CTA_M,CTA_N], and then each CTA takes its tile.
第15到18行对于熟悉CuTe中分块复制工作原理的读者来说是不言自明的，其中GMEM张量被分割成较小的分区，每个CTA根据块坐标切割分块后的张量以获得其GMEM视图。需要注意的是，这种分区应用的是表示gmem_tensor坐标的前述ArithTuple，而不是gmem_tensor本身。具体来说，ArithTuple被划分为形状为[CTA_M, CTA_N]的分块，然后每个CTA获取其对应的分块。

If we print gmem_tensor_coord_cta using print_tensor as follows:
如果我们使用print_tensor打印gmem_tensor_coord_cta，如下所示：

```cpp 
if (cute::block(7)) { cute::print_tensor(gmem_tensor_coord_cta); }
```
then for CTA_M == CTA_N == 16, we see:
对于CTA_M == CTA_N == 16，我们可以看到：
```
ArithTuple(0,112) o (_16,_16):(_1@1,_1@0):
  (0,112)  (1,112)  (2,112)  (3,112)  (4,112)  (5,112)  (6,112)  (7,112)  (8,112)  (9,112)  (10,112)  (11,112)  (12,112)  (13,112)  (14,112)  (15,112)
  (0,113)  (1,113)  (2,113)  (3,113)  (4,113)  (5,113)  (6,113)  (7,113)  (8,113)  (9,113)  (10,113)  (11,113)  (12,113)  (13,113)  (14,113)  (15,113)
  // more lines
  (0,127)  (1,127)  (2,127)  (3,127)  (4,127)  (5,127)  (6,127)  (7,127)  (8,127)  (9,127)  (10,127)  (11,127)  (12,127)  (13,127)  (14,127)  (15,127)
```
These numbers are the coordinates in gmem_tensor whose values will be copied into the smem_tensor of CTA 7. We encourage readers to try running this code snippet while replacing cute::block(7) with other indices to understand which CTAs copy from which coordinates in gmem_tensor.

这些数字是gmem_tensor中的坐标，其值将会被复制到CTA 7的smem_tensor中。我们鼓励读者尝试运行这段代码片段，并将cute::block(7)替换为其他索引来理解不同的CTA是从gmem_tensor的哪些坐标进行复制的。

Next, the copy operation itself, issued in lines 25-27, has the usual signature of a TiledCopy operation, where the source tensor is replaced by the partitioned coordinates.

接下来，在第25到27行发起的复制操作具有TiledCopy操作的常规签名，其中源张量被替换为分区后的坐标。

## Memory barrier
We have left out lines 20, 22, and 30, all of which involve the uint64_t variable tma_load_mbar which lives in SMEM. This is the asynchronous transaction barrier that we use to synchronize the TMA load with the rest of the kernel that consumes the resulting data loaded into SMEM. A high-level description of this type of barrier is given in the NVIDIA [technical blog](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) on Hopper architecture. In terms of our kernel, the important points are as follows:
我们省略了第20、22和30行，这些行都涉及到一个位于SMEM中的uint64_t类型的变量tma_load_mbar。这是一个异步事务屏障，我们使用它来同步TMA加载与内核的其余部分，以处理加载到SMEM中的结果数据。NVIDIA关于Hopper架构的技术博客中给出了这种类型屏障的高级描述。就我们的内核而言，要点如下：

1. We initialize the mbarrier object in shared memory on line 20. The CuTe method initialize_barrier wraps the PTX instruction mbarrier.init.shared.b64, which takes in an additional arrival count parameter. In our context, since a single thread will initiate the TMA load, we should set the arrival count to 1. Moreover, the starting phase of the mbarrier will always be set to 0. （在第20行，我们在共享内存中初始化mbarrier对象。CuTe方法initialize_barrier封装了PTX指令mbarrier.init.shared.b64，该指令接受一个额外的到达计数参数。在我们的上下文中，由于单个线程将启动TMA加载，我们应该将到达计数设置为1。此外，mbarrier的起始阶段总是设置为0。）
 
2. We both perform an arrive-on operation and set the expected transaction count for the mbarrier object on line 22 with the CuTe method set_barrier_transaction_bytes, which wraps the PTX instruction mbarrier.arrive.expect_tx.shared::cta.b64. The transaction count is set to equal the number of bytes transferred by the TMA load, which we compute on line 4. （我们在第22行使用CuTe方法set_barrier_transaction_bytes执行到达操作并设置mbarrier对象的预期事务计数，此方法封装了PTX指令mbarrier.arrive.expect_tx.shared::cta.b64。事务计数设置为等于TMA加载传输的字节数，在第4行我们计算了这个值。）
3. On lines 25-27, the copy instruction, which dispatches to the desired flavor of cp.async.bulk.tensor, always has for its completion mechanism mbarrier::complete_tx::bytes with the provided mbarrier object. （在第25到27行，复制指令总是通过提供的mbarrier对象完成机制mbarrier::complete_tx::bytes来调度到所需的cp.async.bulk.tensor版本。）

4. On line 30, we execute the wait operation on the mbarrier object. Note that all threads wait on the mbarrier, in contrast to only thread 0 arriving at the mbarrier, and the invocation of __syncthreads() is necessary prior to the wait_barrier to resolve the thread divergence. Here, wait_barrier wraps the PTX instruction mbarrier.try_wait.parity.shared::cta.b64. The try_wait qualifier (as opposed to test_wait) indicates that the wait is a blocking instruction. The parity qualifier, whose use entails providing a phase bit, indicates that the thread sleeps until that phase bit of the mbarrier flips. Because this is the first use of the mbarrier post-initialization to track completion, we supply 0 as the phase. If we were doing another TMA load, we would then have to flip the phase to reuse the mbarrier. In general, the [CUTLASS Pipeline APIs](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/pipeline.md) offer a higher-level way to handle the lifecycle of the mbarrier objects when doing a series of TMA loads, as one might do in a [software pipelining](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/efficient_gemm.md#pipelining) scheme. （在第30行，我们在mbarrier对象上执行等待操作。注意，所有线程都在mbarrier上等待，与只有线程0到达mbarrier的情况相反，并且在wait_barrier之前调用__syncthreads()是必要的，以解决线程分歧(thread divergence)。这里，wait_barrier封装了PTX指令mbarrier.try_wait.parity.shared::cta.b64。try_wait限定符（相对于test_wait）表示这是一个阻塞指令。parity限定符的使用需要提供一个阶段位，指示线程休眠直到mbarrier的该阶段位翻转。因为这是初始化后首次使用mbarrier跟踪完成，我们提供0作为阶段。如果我们进行另一项TMA加载，则必须翻转阶段以重用mbarrier。通常，CUTLASS Pipeline APIs在进行一系列TMA加载时提供了处理mbarrier对象生命周期的更高级方法，正如在一个软件流水线方案中可能做的那样。）

5. After wait_barrier, the memory consistency model furnishes us the following guarantee: the write to SMEM done by the TMA load is made visible to all threads that invoked the mbarrier wait (so in our example kernel, all threads in the CTA). （在wait_barrier之后，内存一致性模型为我们提供了以下保证：由TMA加载对SMEM的写入对所有调用了mbarrier等待的线程（因此在我们的示例内核中，CTA中的所有线程）都是可见的。）

## REMAINDER TILES WITH TMA and STRIDE REQUIREMENTS
In our above example, we supposed that `m%CTA_M==0` and `n%CTA_N==0`. However, for the purposes of doing a TMA load, we can dispense with this assumption entirely. Instead of needing to handle the out-of-bounds logic ourselves when loading in remainder tiles from GMEM to SMEM, the TMA copy unit will necessarily predicate the memory copy to not read out-of-bounds. This is consistent with the use of special “implicit” CuTe tensors with ArithTuple as described above in the TMA load — if we used ordinary CuTe tensors instead, then they could be sliced to produce new CuTe tensors with possibly out-of-bounds pointers to GMEM, invariably leading to bugs.

在我们上面的例子中，假设了`m%CTA_M==0`和`n%CTA_N==0`。然而，在执行 TMA 加载操作时，我们可以完全摒弃这个假设（指之前假设的 `m%CTA_M==0`和`n%CTA_N==0`）。当从全局内存 (GMEM) 加载剩余部分的数据块到共享内存 (SMEM) 时，我们不需要自己处理越界逻辑，因为 TMA 复制单元会自动处理内存复制的边界条件，确保不会读取越界数据。。这与上述使用带有ArithTuple的特殊“隐式”CuTe张量在TMA加载中的用法一致——如果使用普通的CuTe张量，则它们可能会被切片生成新的CuTe张量，这些新张量可能包含指向GMEM的越界指针，最终导致错误。

However, there is one important requirement on the strides of the GMEM tensor itself to bear in mind for TMA, which is the 16-byte boundary requirement. As one might expect, TMA doesn’t support copying arbitrarily strided regions of GMEM. Rather, we need to assume that the tile being copied has (i) a contiguous direction (stride 1), and (ii) other strides as multiples of 16 bytes. This is asserted in the CUTLASS codebase.
然而，对于TMA而言，GMEM张量本身的步长有一个重要的要求需要牢记，即16字节边界要求。正如预期的那样，TMA不支持复制任意步长的GMEM区域。我们需要假设被复制的分块满足：(i) 连续方向（步长为1），以及(ii) 其他步长为16字节的倍数。这在CUTLASS代码库中有断言说明。

For example, for our row-major GMEM tensor of floats, with shape (m, n) and stride (n, 1), this imposes the requirement that n%4==0. If this isn’t satisfied, then one can pad the input tensors to be of the right extent before invoking the kernel.

例如，对于形状为(m, n)且步长为(n, 1)的行主序GMEM浮点数张量，这意味着要求n%4==0。如果不满足这一条件，则可以在调用内核之前对输入张量进行填充，使其达到正确的范围。

# 2. TMA Store
Equipped with the basics of TMA load, studying TMA store is a lot easier thanks to the many similarities between the two operations. Similar to TMA load, implementing TMA store is a two-step process: defining the TMA copy descriptor on the host, and then issuing the TMA store operation inside the kernel.

掌握了TMA加载的基础知识后，由于这两种操作之间的诸多相似之处，学习TMA存储就变得容易多了。类似于TMA加载，实现TMA存储也是一个两步过程：首先在主机上定义TMA复制描述符，然后在内核中发出TMA存储操作。

## Example task and code
For illustration purposes, let’s consider the reverse example of TMA load, where we copy from the SMEM in multiple CTAs to corresponding tiles in a partitioned GMEM tensor. A difference here is that we will fill the SMEM tiles in the CTAs with a simple pattern of numbers before copying them to GMEM (otherwise, we would be copying undefined values). A functional code snippet is as follows:

为了说明的目的，让我们考虑一个与TMA加载相反的例子，即从多个CTA的SMEM复制到分区后的GMEM张量中的对应tiles。这里的一个不同点是，在将数据复制到GMEM之前，我们会用简单的数字模式填充CTA中的SMEM tiles（否则，我们将会复制未定义的值）。一段功能性的代码片段如下所示：

```cpp {.line-numbers}
template <typename T, int CTA_M=32, int CTA_N=32>
void host_fn(T* data, int M, int N) {
  using namespace cute;
 
  // create the GMEM tensor
  auto gmem_layout = make_layout(make_shape(M, N), LayoutRight{});
  auto gmem_tensor = make_tensor(make_gmem_ptr(T), gmem_layout);
 
  // create the SMEM layout
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
 
  // create the TMA object
  auto tma_store = make_tma_copy(SM90_TMA_STORE{}, gmem_tensor, smem_layout);
 
  // invoke the kernel
  tma_store_kernel<CTA_M, CTA_N>
                  <<<CTA_M, dim3{M / CTA_M, N / CTA_N, 1}>>>
                  (tma_store, gmem_tensor, smem_layout);
}
 
template <typename T, int CTA_M, int CTA_N, class TmaStore, class GmemTensor>
void tma_store_kernel(__grid_constant__ const TmaStore tma_store, GmemTensor gmem_tensor) {
  using namespace cute;
  __shared__ T smem_data[CTA_M * CTA_N];
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(T), smem_layout);
 
  // fill the rows of smem_data
  for (int j = 0; j < CTA_N; ++j) {
    smem_data(threadIdx.x, j) = threadIdx.x;
  }
  
  __syncthreads();
  tma_store_fence();
 
  if (threadIdx.x == 0) {
    auto gmem_tensor_coord = tma_store.get_tma_tensor(shape(gmem_tensor));
 
    auto gmem_tensor_coord_cta = local_tile(
      gmem_tensor_coord,
      Tile<Int<CTA_M>, Int<CTA_N>>{},
      make_coord(blockIdx.x, blockIdx.y));
 
    auto tma_store_per_cta = tma_store.get_slice(0);
    copy(tma_store,
         tma_store_per_cta.partition_S(smem_tensor),
         tma_store_per_cta.partition_D(gmem_tensor_coord_per_cta));
    // tma_store_arrive();
  }
  // tma_store_wait<0>();
}
```
The host code looks almost identical to that of TMA load, except for the call to tma_store_kernel. Note that we have arranged for each CTA to have CTA_M threads. Our example then has each CTA hold a[CTA_M,CTA_N]tile in SMEM such that in lines 29-32, thread i fills row i with the value i.
主机代码看起来几乎与TMA加载的代码相同，除了调用了tma_store_kernel。请注意，我们安排每个CTA拥有CTA_M个线程。在我们的示例中，每个CTA在SMEM中持有一个`[CTA_M,CTA_N]`块，使得在第29-32行中，线程i将第i行填充为值i。

In the kernel code, the if block in lines 39-49 is similar to the if block in the tma_load_kernel. In particular, only thread 0 issues the TMA store operation. All of the tensor tiling logic is conceptually the same. However, the copying direction is reversed: for TMA store, the tma_store_per_cta.partition_S method is applied to smem_tensor, while the tma_store_per_cta.partition_D method is applied to the coordinates of the GMEM tensor. Note that the coordinates are also represented as an ArithTuple, similar to TMA load.
在内核代码中，第39-49行的if块类似于tma_load_kernel中的if块。特别地，只有线程0发出TMA存储操作。所有的张量分块逻辑概念上是相同的。然而，复制方向是相反的：对于TMA存储，方法tma_store_per_cta.partition_S应用于smem_tensor，而tma_store_per_cta.partition_D方法应用于GMEM张量的坐标。请注意，这些坐标也表示为ArithTuple，这与TMA加载类似。

## Memory fence
The most important difference between the code for TMA load and store is that we no longer see any mbarrier object being used with TMA store. This is because TMA store uses another mechanism to enforce memory consistency: a memory fence.
TMA加载和存储代码之间最重要的区别是我们不再看到有任何mbarrier对象被用于TMA存储。这是因为TMA存储使用了另一种机制来强制内存一致性：内存栅栏（memory fence）。

The intention of a memory fence is to establish a guaranteed ordering between memory accesses requested by the executing thread before and after the fence. In our example, we need to ensure that all the writes to SMEM done in lines 29-32 are visible to the TMA store executed by thread 0. To this end, on line 35 we have the CuTe method tma_store_fence() that wraps the PTX instruction fence.proxy.async.shared::cta.
内存栅栏的意图是确保执行线程在栅栏之前和之后请求的内存访问之间有一个保证的顺序。在我们的示例中，我们需要确保在第29-32行对SMEM的所有写操作对于由线程0执行的TMA存储都是可见的。为此，在第35行我们使用了CuTe方法tma_store_fence()，它封装了PTX指令fence.proxy.async.shared::cta。

This instruction contains two important qualifiers that describe the effect of the fence: the scope and the proxykind. The [scope](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#scope) indicates the set of threads that participate in the ordering enforced by the fence. In our case, the qualifier cta defines the scope as given by all threads in the CTA (which is the smallest possible scope for the purposes of the memory consistency model). The [proxykind](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#proxies) indicates the type of proxy that will participate in the ordering enforced by the fence, in addition to the generic proxy. In our case, we choose the proxykind to be async.shared since the TMA store is executed in the async proxy (with respect to each CTA). If we replaced the async fence by a different memory fence primitive such as __threadfence_block() that doesn’t involve the async proxy, we would destroy the guarantee needed for correct behavior of the kernel, leading to race conditions in practice.
这个指令包含了两个描述栅栏效果的重要限定符：范围（scope）和代理类型（proxykind）。范围指示了参与由栅栏强制排序的线程集合。在我们的情况下，限定符cta将范围定义为CTA中的所有线程（对于内存一致性模型的目的而言，这是可能的最小范围）。代理类型表示除了通用代理之外还将参与栅栏强制排序的代理类型。在我们的情况下，由于TMA存储是在异步代理中执行的（相对于每个CTA），我们选择代理类型为async.shared。如果我们用不涉及异步代理的不同内存栅栏原语（如__threadfence_block()）替换异步栅栏，我们将破坏内核正确行为所需的保证，实际上会导致竞争条件的发生。

## TMA STORE ARRIVE AND WAIT
In lines 49 and 51, we have tma_store_arrive(), which commits the TMA store operation (technically, as a cp.async.bulk-group), and tma_store_wait<Count>(), which waits until at most Count many of the committed TMA store operations are pending (e.g., if all should be completed, then set Count to be 0). These operations are useful when one has other in-kernel work waiting on the completion of the TMA store — for example, this would be needed to reuse the freed SMEM made available after writing out. However, because our kernel simply exits after the TMA store is done, we don’t need the TMA store arrive and wait pattern here, so we comment out those lines.
在第49行和第51行，我们有`tma_store_arrive()`，它提交TMA存储操作（技术上是作为cp.async.bulk-group），以及`tma_store_wait<Count>()`，它会等待直到最多有Count个已提交的TMA存储操作处于挂起状态（例如，如果所有操作都应该完成，则将Count设置为0）。当内核中有其他工作需要等待TMA存储完成时，这些操作非常有用——例如，这在需要重用写入后可用的释放SMEM时是必需的。然而，由于我们的内核在TMA存储完成后简单地退出，我们在这里不需要使用TMA存储到达和等待模式，因此我们将这些行注释掉了。

# 3. A Deeper Look at TMA Operations
|| **TMA LOAD** | **TMA STORE** |
|----|--------------|---------------|
| **Direction** | GMEM -> SMEM  | SMEM -> GMEM |
| **Sync method** | Memory barrier | Proxy fence |
| **When to sync** | After the operation | Before the operation |

Thus far, we have learned how to invoke the TMA load and TMA store operations. The above table compares and contrasts these operations. To invoke either operation, we need to create an object akin to TiledCopy via the cute::make_tma_copy method on the host code, and then pass this object into a kernel function, where we use them in cute::copy to actually invoke the operation. In this section, we take a deeper dive into what really happens when we call these TiledCopy objects in the kernel function. From this deep dive, we discuss two extensions: TMA store reduce and TMA load multicast.

到目前为止，我们已经学习了如何调用TMA加载和TMA存储操作。上表对这些操作进行了比较和对比。要调用任一操作，我们需要在主机代码中通过`cute::make_tma_copy`方法创建一个类似于TiledCopy的对象，然后将此对象传递给内核函数，在那里我们使用它们在`cute::copy`中实际调用该操作。在本节中，我们将深入探讨当我们在内核函数中调用这些TiledCopy对象时真正发生了什么。通过对这一过程的深入了解，我们将讨论两个扩展：TMA存储规约（TMA store reduce）和TMA加载多播（TMA load multicast）。

## PTX Instructions of TMA Load and Store
PTX (Parallel Thread Execution) is a low-level intermediate language for NVIDIA GPUs. For our discussion, the relevant part of PTX comprises a set of instructions that can be inserted into CUDA code via blocks wrapped by the asm volatile key words. In particular, when we call cute::copy(tma_load, ...) or cute::copy(tma_store, ...) as described in previous sections, certain PTX instructions are called to perform these operations. By studying the PTX, we can better understand TMA load and TMA store.
[PTX（Parallel Thread Execution）](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html)是NVIDIA GPU的低级中间语言。就我们的讨论而言，PTX的相关部分包含了一组可以通过由`asm volatile`关键字包裹的代码块插入到CUDA代码中的指令。特别是，当我们调用如前几节所述的`cute::copy(tma_load, ...)`或`cute::copy(tma_store, ...)`时，会调用某些PTX指令来执行这些操作。通过研究PTX，我们可以更好地理解TMA加载和TMA存储。

Let us start with TMA load. Recall that when we create the tma_load object in the host code, we must provide the GMEM tensor (which contains the source data to copy from) and the SMEM layout (which describes how the data will look like inside each CTA). Using this tensor and layout, CuTe determines the underlying PTX instruction to be executed when cute::copy(tma_load, ...) is invoked in the kernel. The PTX instruction is chosen depending on the rank of the GMEM tensor (note that rank here means the number of dimensions of the tensor, as opposed to matrix rank/nullity in linear algebra). In our example, the GMEM tensor has rank two, so the following PTX instruction will be executed:

让我们从TMA加载开始。回想一下，当我们在主机代码中创建`tma_load`对象时，必须提供GMEM张量（包含要复制的源数据）和SMEM布局（描述数据在每个CTA内部的样子）。利用这个张量和布局，CuTe确定在内核中调用`cute::copy(tma_load, ...)`时将执行的基础PTX指令。所选择的PTX指令取决于GMEM张量的秩（这里所说的秩是指张量的维度数量，而不是线性代数中的矩阵秩/零度）。在我们的例子中，GMEM张量的秩为二，因此将执行[以下PTX指令](https://github.com/NVIDIA/cutlass/blob/637b15906358191cb4238af419d408a65819d7ec/include/cute/arch/copy_sm90_tma.hpp#L100-L106)：

```cpp {.line-numbers}
asm volatile (
  "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
  " [%0], [%1, {%3, %4}], [%2];"
  :
  : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar),
    "r"(crd0), "r"(crd1)
  : "memory");
```

Looking at this PTX instruction, we see many familiar concepts. For instance, gmem_int_desc refers to the coordinates kept in the TMA descriptor, while mbarrier::complete_tx::bytes and smem_int_mbar refer to the memory barrier. Note also that tensor.2d refers to the fact that we are copying a rank-2 tensor, i.e., a 2D matrix.
查看这条PTX指令，我们可以看到许多熟悉的概念。例如，`gmem_int_desc`指的是保存在TMA描述符中的坐标，而`mbarrier::complete_tx::bytes`和`smem_int_mbar`指的是内存屏障。还需注意的是，`tensor.2d`表明我们正在复制一个秩为2的张量，即一个二维矩阵。

It turns out that not only TMA load but all TMA operations are wrappers around certain cp.async.bulk instructions. [The NVIDIA PTX documentation dedicates an entire section](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk) to discuss cp.async.bulk instructions, specifically their syntaxes and operands. We encourage readers to read that section and the references therein for a more thorough study of TMA operations, which cover a much larger scope than this blog post is intended to. Here, we will discuss two extensions of TMA that are exposed via these cp.async.bulk instructions.

事实证明，不仅仅是TMA加载，所有TMA操作都是某些`cp.async.bulk`指令的封装。NVIDIA PTX文档专门用一个章节来讨论`cp.async.bulk`指令，特别是它们的语法和操作数。我们鼓励读者阅读那一章节及其引用文献，以便对TMA操作进行更深入的研究，这些内容的范围比这篇博客文章要广泛得多。在这里，我们将讨论通过这些`cp.async.bulk`指令暴露的TMA的两个扩展。

## TMA Store Reduce
Recall that TMA store copies data from the SMEM of multiple CTAs into the corresponding tiles in a GMEM tensor. We can interpret TMA store as an assignment operation illustrated by the following Python pseudocode:

回想一下，TMA存储操作是将多个CTA的SMEM中的数据复制到GMEM张量中对应的tiles里。我们可以将TMA存储理解为类似于以下Python伪代码所示的赋值操作：

```python {.line-numbers}
for cta_idx in range(number_of_ctas):
  gmem_dst[cta_idx] = smem_src[cta_idx]
```

What if we want to do the following instead?
如果我们想执行以下操作，该怎么办？

```python {.line-numbers}
for cta_idx in range(number_of_ctas):
  gmem_dst[cta_idx] += smem_src[cta_idx]
  # or this:
  gmem_dst[cta_idx] = max(gmem_dst[cta_idx], smem_src[cta_idx])
  # or this:
  gmem_dst[cta_idx] = min(gmem_dst[cta_idx], smem_src[cta_idx])
```

All of these operations — namely reduce sum, reduce max, and reduce min — are fairly common in tensor programs. In particular, reduce sum is an inevitable subroutine in Split-K GEMM, while reduce max and reduce min are often used in attention. As simple as these operations look, implementing them in CUDA kernels is not very straightforward. We invite readers to briefly think through how many rounds of data movements between GMEM and SMEM must be carried out to achieve these goals before reading the next paragraph.

所有这些操作——即归约求和（reduce sum）、归约求最大值（reduce max）和归约求最小值（reduce min）——在张量程序中相当常见。特别地，归约求和是Split-K GEMM中不可避免的子程序，而归约求最大值和归约求最小值常用于注意力机制中。尽管这些操作看起来很简单，在CUDA内核中实现它们并不直接。我们邀请读者在阅读下一段之前，先简要考虑要达到这些目标，需要在GMEM和SMEM之间进行多少轮数据移动。

The vanilla implementation of a reduce operation that “accumulates” values from a CTA’s SMEM into a tile in a GMEM tensor consists of one GMEM read, one processing block, and one GMEM write. First, the original value from the GMEM is loaded into the CTA’s SMEM or register, then the reduce operation happens, and finally the result is written back out. This process is slow.

使用“累积”CTA的SMEM中的值到GMEM张量的一个tile中的归约操作的基本实现包括一次GMEM读取、一个处理块和一次GMEM写入。首先，GMEM中的原始值被加载到CTA的SMEM或寄存器中，然后执行归约操作，最后将结果写出。这个过程很慢。

Making a slight modification to the constructor of the TMA store TiledCopy object allows us to condense this three-step procedure to just one PTX instruction, namely cp.reduce.async.bulk instead of cp.async.bulk. Precisely, we can make the following one line change on the host code:

对TMA存储TiledCopy对象的构造函数进行稍微修改，可以让我们将这个三步过程简化为仅一条PTX指令，即cp.reduce.async.bulk而不是cp.async.bulk。具体来说，我们可以对主机代码进行如下一行更改：

```cpp 
// original: create a TMA store object
auto tma_store = make_tma_copy(SM90_TMA_STORE{}, gmem_tensor, smem_layout);
 
// to create a TMA reduce sum object
auto tma_reduce_sum = make_tma_copy(SM90_TMA_REDUCE_ADD{}, gmem_tensor, smem_layout);
```
and then use tma_reduce_sum instead, which now calls cp.reduce.async.bulk instead of cp.async.bulk under the hood.

然后改用 tma_reduce_sum，它在底层调用的是 cp.reduce.async.bulk 而不是 cp.async.bulk。

As an aside, the PTX instruction cp.reduce.async.bulk has been available since the release of CUDA 12.0, but was not exposed through CUTLASS and CuTe until the CUTLASS 3.5 release. We hope other reduction operations will be exposed in future releases, but if they are not, it’s fairly simple to adapt the CuTe code for TMA reduce add to perform the max and min reductions, as well as other bitwise reductions that cp.reduce.async.bulk offers: and, or, xor, inc, and dec.

顺便提一下，PTX指令cp.reduce.async.bulk自从CUDA 10.2版本发布以来就已经可用，但直到CUTLASS 3.5版本发布才通过CUTLASS和CuTe暴露出来。我们希望在未来的版本中会暴露其他归约操作，但如果它们没有被暴露，适应CuTe代码以支持TMA归约加法进行最大值、最小值归约以及其他cp.reduce.async.bulk提供的按位归约（如与、或、异或、递增和递减）是相当简单的。

## TMA Load Multicast
In the previous section, we have seen that studying PTX instructions allows us to discover TMA reduce operations, which can be used instead of TMA store for certain applications. In this section, we will study the multicast extension of TMA load.
在前一节中，我们已经看到通过研究PTX指令，我们可以发现TMA归约操作，这些操作在某些应用中可以用来替代TMA存储。在本节中，我们将探讨TMA加载的多播扩展。

To aid our understanding, we first take a look at the full syntax of cp.async.bulk.tensor:

为了帮助理解，我们首先来看一下[cp.async.bulk.tensor](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor)的完整语法：

```
// global -> shared::cluster:
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism
{.multicast}{.level::cache_hint}
  [dstMem],
  [tensorMap, tensorCoords],
  [mbar]
  {, im2colOffsets}
  {, ctaMask}
  {, cache-policy}
 
.dst =                  { .shared::cluster }
.src =                  { .global }
.dim =                  { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.load_mode =            { .tile, .im2col }
.level::cache_hint =    { .L2::cache_hint }
.multicast =            { .multicast::cluster  }
```
Again, without the need to completely understand the syntax of PTX instructions, we see many familiar concepts such as .dim, .global for src, and .mbarrier for completion_mechanism. This section focuses on the multicast operand.
再次强调，无需完全理解PTX指令的语法细节，我们就能看到许多熟悉的概念，如.dim、源地址的.global以及完成机制的.mbarrier。本节的重点是多播操作数。

Multicast refers to a situation where we have a tile in a GMEM tensor that we want to copy to multiple SMEM locations in multiple CTAs. This is typically the case in GEMM kernels (i.e., matrix multiplication), where an input matrix column tile is needed for multiple row tiles or vice versa. In such cases, while TMA load is still perfectly functional — we simply provide the same TMA descriptor to the multiple CTAs that need it — the .multicast operand allows us to guarantee L2-cache hits.
多播指的是我们有一个位于GMEM张量中的tile，想要将其复制到多个CTA的多个SMEM位置的情况。这种情况在GEMM内核（即矩阵乘法）中很常见，其中输入矩阵的列tile需要用于多个行tiles，反之亦然。在这种情况下，尽管TMA加载仍然完全可以胜任——我们只需向需要它的多个CTA提供相同的TMA描述符——但.multicast操作数允许我们保证L2缓存命中。

Let’s consider an extension of the above TMA load example to one with multicast. To begin with, we need to define the cluster dimensions of our kernel to be non-trivial, since a requirement for a subset of CTAs to collectively participate in a TMA load multicast operation is that they belong to the same [(threadblock) cluster](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#thread-block-clusters). In order to keep things simple, we will just change the grid dimensions as so:
让我们考虑将上述TMA加载示例扩展到包含多播的情况。首先，我们需要定义内核的集群维度为非平凡值，因为要求一部分CTA集体参与TMA加载多播操作的前提条件是它们属于同一个（线程块）集群。

non-trivial的含义：

> 在计算机科学和数学领域，**"non-trivial"（非平凡的）** 是一个常见术语，通常表示某个对象、值或操作具有**实际意义**或**非默认状态**，而不是简单的、显而易见的或无效的情况。  
• **"Non-trivial" 在这里指 "有意义的、非默认的集群维度"**，即：  
  • 不能是 `(1,1,1)`（默认值，表示不启用集群功能）。  
  • 必须是一个**实际可用的集群配置**（如 `(2,1,1)` 或 `(2,2,1)`），这样才能让多个线程块（CTAs）组成一个集群，并支持 TMA 多播操作。  


为了简化起见，我们将仅更改网格维度如下:

```cpp
// old grid dimensions and implicit trivial cluster dimensions
dim3 grid_dims = dim3{M / CTA_M, N / CTA_N, 1};
dim3 cluster_dums = dim3{1, 1, 1};
 
// new grid dimensions and cluster dimensions
dim3 grid_dims = dim3{M / CTA_M, N / CTA_N, 2};
dim3 cluster_dums = dim3{1, 1, 2};
```
Note that when using clusters, the cluster dimensions must evenly divide into the grid dimensions, or the kernel will not launch. In our new kernel, we will then arrange for the same tile of GMEM to be loaded into each CTA’s SMEM for every pair of CTAs in the same cluster, which occurs if and only if the two CTAs have the same blockIdx.x and blockIdx.y.

注意，当使用集群时，集群维度必须能够整除网格维度，否则内核将无法启动。在我们的新内核中，我们将安排同一集群中的每一对CTA将GMEM的同一tile加载到各自CTA的SMEM中，这发生在且仅发生在两个CTA具有相同的blockIdx.x和blockIdx.y时。

First, in the host code we make the following change to the definition of the TMA load TiledCopy object:

首先，在主机代码中，我们对TMA加载TiledCopy对象的定义进行如下更改：

```cpp
// original: create a TMA load object
auto tma_load = make_tma_copy(SM90_TMA_LOAD{}, gmem_tensor, smem_layout);
 
// new: create a TMA load multicast object for the given cluster size
auto tma_load = make_tma_copy(SM90_TMA_LOAD_MULTICAST{},
      gmem_tensor, smem_layout, cute::_2{});
```
We write `_2{}` for the last parameter (the cluster size) to pass it as a compile-time constant, using the CuTe integer types provided for this purpose. In practice and more idiomatically, we would have defined the ClusterShape type prior (in our case, to be Shape<_1,_1,_2>) and then write size<2>ClusterShape{} for that parameter.

我们将最后一个参数（集群大小）写作`_2{}`，并将其作为编译时常量传递，这里使用了CuTe为此目的提供的整数类型。实际上，更常见的方式是事先定义ClusterShape类型（在我们的情况下，设置为Shape<_1,_1,_2>），然后对该参数使用size<2>ClusterShape{}。

We then change the kernel code as follows:

接着，我们按照如下方式修改内核代码：

```cpp
template <typename T, int CTA_M, int CTA_N, class ClusterShape,
          class TmaLoad, class GmemTensor>
void tma_load_kernel(__grid_constant__ const TmaLoad tma_load,
                     GmemTensor gmem_tensor) {
  using namespace cute;
  uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
  constexpr uint32_t cluster_size = size<2>(ClusterShape{}));
  constexpr uint16_t tma_mcast_mask = (uint16_t(1) << cluster_size) - 1;
  constexpr int tma_transaction_bytes = CTA_M * CTA_N * sizeof(T);
 
  __shared__ T smem_data[CTA_M * CTA_N];
  __shared__ uint64_t tma_load_mbar;
 
  auto smem_layout = make_layout(make_shape(CTA_M, CTA_N), LayoutRight{});
  auto smem_tensor = make_tensor(make_smem_ptr(T), smem_layout);
  auto gmem_tensor_coord = tma_load.get_tma_tensor(shape(gmem_tensor));
  auto gmem_tensor_coord_cta = local_tile(
        gmem_tensor_coord,
        Tile<Int<CTA_M>, Int<CTA_N>>{},
        make_coord(blockIdx.x, blockIdx.y));
 
  if (threadIdx.x == 0) {
    initialize_barrier(tma_load_mbar, /* arrival count */ 1);
  }
  __syncthreads();
  cute::cluster_sync();
  cutlass::arch::fence_barrier_init();
 
  if (threadIdx.x == 0) {
    set_barrier_transaction_bytes(tma_load_mbar, tma_transaction_bytes);
    auto tma_load_per_cta = tma_load.get_slice(block_rank_in_cluster);
    copy(tma_load.with(tma_load_mbar, tma_mcast_mask),
         tma_load_per_cta.partition_S(gmem_tensor_coord_per_cta),
         tma_load_per_cta.partition_D(smem_tensor));
  }
  __syncthreads();
  wait_barrier(tma_load_mbar, /* phase */ 0);
 
  // after this line, the TMA load is finished
  cute::cluster_sync();
}
```
We have highlighted the relevant changes. First, we now need to track the internal index of the CTA within its cluster, which we fetch via the CuTe method block_rank_in_cluster(). This returns the value of the special register %cluster_ctarank, which will take on values 0 and 1 in our example. For brevity, let us refer to this as the ctaid. We then have the following three modifications to the code to unpack:

我们已经标出了相关的变化。首先，我们现在需要跟踪CTA在其集群内的内部索引，这通过CuTe方法`block_rank_in_cluster()`获取。该方法返回特殊寄存器%cluster_ctarank的值，在我们的例子中，这个值将是0和1。为了简洁起见，让我们称这个值为ctaid。然后，我们对代码进行了以下三个修改以便展开：

1. Additional cluster synchronization primitives. (增加了集群同步原语。)
2. Use of the uint16 bitmask in the multicast operation. (在多播操作中使用uint16位掩码。)
3. Use of the ctaid in determining the slice of the TiledCopy object used to partition the GMEM and SMEM tensors. (使用ctaid来确定用于划分GMEM和SMEM张量的TiledCopy对象的切片。)

For (1), we use the CuTe method cluster_sync(), which does both a cluster barrier arrive and wait operation in sequence. We insert this in two places: in lines 7-8 we use cluster_sync() together with a fence to ensure cluster-wide visibility of the mbarrier initialization, and on line 41 we use another cluster_sync() to ensure that one of the two CTAs in the cluster doesn’t exit prematurely while the other is still waiting for the multicast load to complete. In general, there would be compute done on the data loaded into SMEM, and the last cluster_sync() would appear at the very end of the kernel code.

对于（1），我们使用CuTe方法`cluster_sync()`，它依次执行集群屏障到达和等待操作。我们在两个地方插入这个方法：在第7到第8行，我们结合使用cluster_sync()和一个栅栏（fence）以确保mbarrier初始化在整个集群中的可见性；在第41行，我们使用另一个cluster_sync()以确保集群中的两个CTA之一不会在另一个CTA仍在等待多播加载完成时提前退出。通常，在加载到SMEM的数据上会进行一些计算，最后一个cluster_sync()将出现在内核代码的最末尾。

For (2), we pass a uint16 bitmask to the copy operation to specify which CTAs will participate in the TMA multicast load. The bits set to 1 in the mask indicate which CTAs are active, with a maximum of 16 CTAs in a cluster (maximum nonportable size) and the position of the bit corresponding to the ctaid. Thus, in our example, by setting tma_mcast_mask to 0b11 we specify that both CTAs in the cluster will participate.
对于（2），我们将一个uint16位掩码传递给复制操作，以指定哪些CTA将参与TMA多播加载。掩码中设置为1的位指示了哪些CTA是活动的，一个集群中最多有16个CTA（最大不可移植大小），位的位置对应于ctaid。因此，在我们的例子中，通过将tma_mcast_mask设置为0b11，我们指定了集群中的两个CTA都将参与。

Finally, for (3), the ctaid is used to specify the offset used when slicing into GMEM for the TMA multicast load operation launched from the given CTA. To explain this point clearly, consider the following example of loading in a 16 x 16 tile of integers, initialized to be 0-255 in ascending row-major order, from GMEM to the SMEM of two CTAs in a cluster. Suppose we mistakenly gave 0 as the parameter to tma_load.get_slice for both CTAs. Then we obtain the following in both CTAs’ SMEM after completion of the load:
最后，对于（3），ctaid用于指定在从GMEM切片到SMEM时使用的偏移量，这是由给定CTA启动的TMA多播加载操作所必需的。为了清楚解释这一点，考虑以下从GMEM加载一个16x16整数tile到集群中两个CTA的SMEM的例子，该tile初始化为按行优先顺序从0到255递增。假设我们错误地为两个CTA的tma_load.get_slice提供了0作为参数。那么，在加载完成后，两个CTA的SMEM中都会得到如下内容：

```
  0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15
 16   17   18   19   20   21   22   23   24   25   26   27   28   29   30   31
 32   33   34   35   36   37   38   39   40   41   42   43   44   45   46   47
 48   49   50   51   52   53   54   55   56   57   58   59   60   61   62   63
 64   65   66   67   68   69   70   71   72   73   74   75   76   77   78   79
 80   81   82   83   84   85   86   87   88   89   90   91   92   93   94   95
 96   97   98   99  100  101  102  103  104  105  106  107  108  109  110  111
112  113  114  115  116  117  118  119  120  121  122  123  124  125  126  127
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
```
In contrast, if we have 1 be the given parameter for both CTAs, then we get this in both CTAs’ SMEM:
相反，如果我们将1作为两个CTA的给定参数，那么在两个CTA的SMEM中我们都会得到如下内容：

```
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
  0    0    0    0    0    0    0    0    0    0    0    0    0    0    0    0
128  129  130  131  132  133  134  135  136  137  138  139  140  141  142  143
144  145  146  147  148  149  150  151  152  153  154  155  156  157  158  159
160  161  162  163  164  165  166  167  168  169  170  171  172  173  174  175
176  177  178  179  180  181  182  183  184  185  186  187  188  189  190  191
192  193  194  195  196  197  198  199  200  201  202  203  204  205  206  207
208  209  210  211  212  213  214  215  216  217  218  219  220  221  222  223
224  225  226  227  228  229  230  231  232  233  234  235  236  237  238  239
240  241  242  243  244  245  246  247  248  249  250  251  252  253  254  255
```
Finally, giving either 0 from ctaid 1 and 1 from ctaid 0, or 0 from ctaid 0 and 1 from ctaid 1, would correctly load in the entire tile to both CTAs’ SMEM. These printouts illustrate that issuing the multicast operation from one CTA in the cluster loads half of the GMEM into each of the two CTAs’ SMEM, with the slice of the TiledCopy determining the respective half. This is consistent with the description of multicast for cp.async.bulk.tensor in the PTX documentation:

最后，无论是从`ctaid 1`给出0且从`ctaid 0`给出1，还是从`ctaid 0`给出0且从`ctaid 1`给出1，都能正确地将整个tile加载到两个CTA的SMEM中。这些打印输出说明了从集群中的一个CTA发出多播操作会将GMEM的一半加载到两个CTA各自的SMEM中，TiledCopy的切片决定了各自的一半。这与PTX文档中关于`cp.async.bulk.tensor`多播的描述一致：
```
The source data is multicast to the same CTA-relative offset as dstMem in the shared memory of each destination CTA.
```
源数据被多播到每个目标CTA共享内存中与`dstMem`相同的CTA相对偏移量。

In terms of the TiledCopy object, which generically has a layout TiledLayout_TV mapping thread-value tuples to logical coordinates of the tile, CuTe treats the ctaid as the thread index for the purposes of slicing. For example, printing out the TiledCopy in our 16 x 16 example yields the following:

就TiledCopy对象而言，它通常具有一个布局`TiledLayout_TV`，该布局将线程-值元组映射到tile的逻辑坐标，CuTe在进行切片时将`ctaid`视为线程索引。例如，在我们16x16的例子中打印出TiledCopy会产生如下结果： 

```
TiledCopy
  Tiler_MN:       (_16,_16)
  TiledLayout_TV: (_2,((_16,_16))):(_8,((_16,_1)))
Copy_Atom
  ThrID:        _1:_0
  ValLayoutSrc: (_1,_256):(_0,_1)
  ValLayoutDst: (_1,_256):(_0,_1)
  ValLayoutRef: (_1,_256):(_0,_1)
  ValueType:    32b
```
which has two “threads” corresponding to the two CTAs in the cluster, with the offset position given by the logical coordinate (8,0) in the (16,16) tile for ctaid 1.

# Conclusion
In this blog post, we walked through a few simplified examples of using TMA load, store, store reduce, and load multicast to perform memory copy between GMEM and SMEM in a CUDA kernel, using the methods provided by the CUTLASS library.
在这篇博客文章中，我们通过使用CUTLASS库提供的方法，介绍了如何在CUDA内核中利用TMA加载、存储、存储减少和加载多播执行GMEM与SMEM之间的内存复制的几个简化示例。

We started by providing an overview of TMA and went into how a user can invoke these operations in a GPU kernel. Then, we dived deeper into the low-level PTX instructions in order to elicit a greater understanding of TMA. We hope this blog post is helpful for readers who want to understand TMA, to refresh their knowledge on the topic, or to debug their existing projects which use TMA.
首先，我们提供了TMA的概述，并深入讲解了用户如何在GPU内核中调用这些操作。接着，我们进一步探讨了底层的PTX指令，以增进对TMA的理解。我们希望这篇博客文章能够帮助那些想要理解TMA的读者，或是希望更新自己在这方面知识的人，以及需要调试使用了TMA的现有项目的开发者。

We left out a few important topics such as supported swizzling modes for TMA and the ability for TMA to copy GMEM to SMEM in an **interleaved** format, permuting strides outside the contiguous dimension. These are important when using TMA in conjunction with the Warpgroup Matrix-Multiply-Accumulate (WGMMA) instructions, also new to the Hopper architecture, in order to load tensor data in a memory format compatible with WGMMA. We will explain these points when we discuss Hopper-based GEMM in a future post.
我们省略了一些重要主题，比如TMA支持的swizzling模式，以及TMA能够以交错格式将GMEM复制到SMEM的能力，即在非连续维度之外置换步幅。当TMA与Warpgroup矩阵乘累加（WGMMA）指令一起使用时，这些特性非常重要，后者也是Hopper架构中的新成员，旨在以与WGMMA兼容的内存格式加载张量数据。在讨论基于Hopper的GEMM时，我们将在未来的文章中解释这些要点。

Lastly, fully-worked out examples of the kernels discussed in this blog post can be found on our Colfax Research [GitHub repository](https://github.com/ColfaxResearch/cfx-article-src/tree/master/tma).
最后，本文中讨论的内核的完整示例可以在我们的Colfax Research GitHub仓库中找到。