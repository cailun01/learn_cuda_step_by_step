This note is a translation of the article titled "Outperforming cuBLAS on H100: a Worklog" by Pranjal Shankhdhar, which can be found at: https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog.

The translation is done purely for educational purposes and no commercial activity is involved. All rights to the original content belong to the original author.

If you have any questions or need further information, please feel free to contact us.


# English Version

In this post, we’ll iteratively implement a CUDA kernel for matrix multiplication on latest generation1 NVIDIA hardware: H100.

We’ll gain a deep understanding of H100 architecture and showcase these optimizations step by step. The final kernel outperforms cuBLAS by 7% for N=4096. It fits in a single C++ file without any dependencies.

This post is intended as a sequel to Simon’s [legendary blog](https://siboehm.com/articles/22/CUDA-MMM) which showcases similar optimizations for A6000 GPU. However H100 GPUs are completely different beasts, requiring entirely different algorithms. As an example, algorithm from Simon’s blog is only able to achieve 4% of cuBLAS performance2. In this post, we will pick up from Simon’s blog and iteratively reach 107% of cuBLAS.

All my code is available on [Github](../../../third-party/fast.cu).

| Kernel                | TFLOPs | Performance relative to cuBLAS |
|-----------------------|--------|--------------------------------|
| 1. cuBLAS             | 716.7  | 100%                           |
| 2. Simon's algorithm  | 31.8   | 4%                             |
| 3. Tensor core        | 317.6  | 44%                            |
| 4. Larger tiles       | 423    | 59%                            |
| 5. Async loads        | 498.2  | 70%                            |
| 6. Pushing tile size limit | 631.9  | 88%                            |
| 7. Hiding store latency | 660.1  | 92%                            |
| 8. Faster Barriers    | 704.9  | 98%                            |
| 9. Thread Block Clusters | 734.2  | 102%                           |
| 10. Micro-optimizations | 747.3  | 104%                           |
| 11. Async Stores      | 758.5  | 106%                           |
| 12. Hilbert Curves    | 763.9  | 107%                           |

Our aim is not to be a cuBLAS replacement, but to design a slightly faster, yet simplistic, matmul kernel which works for generally large matrices. cuBLAS performs well for varying matrix sizes, like small matrices with very large k-dimension or matrix-vector multiplications(relevant for LLM inference).

## Quick recap from Simon’s blog
Let’s go over basic structure of matrix multiplication algorithm that Simon covered. We compute C[m, n] = A[m, k] x B[k, n] as shown in figure below:

![Basic structure of matrix multiplication](basic-structure-of-matrix-multiplication.png)


We break down large matrix multiplication into computing several output tiles. Each tile is BM x BN size - which represents a portion of output matrix C. We assign a thread block to compute this tile - which has upto 1024 threads working together.

To compute all outputs in this tile. we will need to read BM x K row-block from A(blue) and K x BN column-block from B(green). These values are accessed multiple times, so we need to store them in SMEM for performance.

However, these blocks are too big to store in SMEM. So we store them in chunks of BK size. For each chunk, we can multiply BM x BK and BK x BN matrices and get a BM x BN matrix for output tile. Remember the naive matrix multiplication:
```c++
C[i][j] = 0;
for (int k = 0; k < K; ++k) {
    C[i][j] += A[i][k] * B[k][j];
}
```

As the chunks are in k-dimension, we simply need to sum all these matrices to compute final values of BM x BN output tile. All the values in output tile are stored in registers, so accumulations are easy.

Our H100 matmul kernel will follow this structure of computing output tiles by multiplying smaller chunks of matrices. Simon’s blog goes on further to fully utilize register space by moving parts of chunks from SMEM to registers. We will not go over these details here, as we don’t use them in our kernels.

### Setup
For rest of the blog, we will consider large matrices of square sizes (M=N=K=4096) with bfloat16 types. bfloat16 is a specialized 16-bit data type used in recent deep learning applications. For our kernel performance, it isn’t any different from regular fp16. Matrices B and C are stored in column-major, while A is stored in row-major. This is a common setup for matmul benchmarks.

We initialize our matrices using a normal distribution with mean = 0 and std_dev = 1. It turns out this is the best distribution for performance measurement. Interested readers can refer to this blog from Horace He for more details.

For measuring flops, we average running time over 8 runs(ignoring the first warmup run). Then FLOPS are calculated by 2 * m * n * k / time.

All benchmarks are run on H100 SXM with CUDA toolkit 12.6, V12.6.68

## What lies in H100

Let’s go over some H100 specifications to understand new characterstics of this GPU.
H100 comes in two variants: PCIe and SXM. They are very similar, except that the SXM variant is slightly faster. My machine has H100 SXM, which has the following specs:

+ 132 Streaming Multiprocessors(SM)
+ 1024 threads per SM
+ 4 Tensor Cores per SM
+ 80GB High Bandwidth Memory (3.35TB/s)
+ 256KB combined Shared Memory + L1 cache per SM
+ 65,536 registers per SM
+ 50MB L2 Cache shared between all SMs3

![H100 GPU Architecture](h100.png)

Most of these terms are familiar from the previous blog. Compared to previous generations, H100 GPU has more SMs, faster global memory, faster clock speed, more shared memory and larger+faster L2 cache. Matmul kernels use all of these features - so we can expect an old-gen algorithm to naturally perform faster on H100. We indeed see a jump from 21 TFLOPs on A100 → 32 TFLOPs on H100.

We clearly have a long way to get close to cuBLAS (716 TFLOPs). The key lies in a new spec that we haven’t seen before:

### Tensor Core  
Tensor core is a special hardware unit in GPU which does small matrix-matrix multiplications in a single hardware instruction. This comes in multiple flavors - mma wmma and wgmma instructions.4 In this blog we’ll look at the wgmma instructions which are introduced by Hopper architecture.

Unfortunately, there’s no documentation of these instructions in CUDA C++ guide and we have to look at [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async) guide. (yes we’ll have to write these assembly-like instructions in PTX instead of C++). Let’s look at an example instruction:
```
wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16
```
This executes a matrix-multiply operation C = A*B + C with m=64, n=16 and k=16.
![TensorCore](tensorcore.png)

# 中文版

在这篇博客中，我们将逐步实现在最新一代 NVIDIA 硬件 H100 上进行矩阵乘法的 CUDA 内核。

我们将深入理解 H100 架构，并逐步展示这些优化。最终的内核在 N=4096 的情况下的性能比cuBLAS快7%。这一切都可以在一个没有其他依赖的单一 C++ 文件中实现。

这篇博客文章作为 Simon 经典博客的续集，[Simon 的博客](https://siboehm.com/articles/22/CUDA-MMM)展示了针对 A6000 GPU 的类似优化。然而，H100 GPU 完全不同，需要完全不同的算法。例如，Simon 博客中的算法仅能达到 cuBLAS 性能的 4%（该博客的方法未使用TensorCore）。在本文中，我们将从 Simon 的博客出发，逐步达到 cuBLAS 性能的 107%。

我的所有代码都可以在 [Github](../../../third-party/fast.cu) 上找到。

| Kernel                | TFLOPs | Performance relative to cuBLAS |
|-----------------------|--------|--------------------------------|
| 1. cuBLAS             | 716.7  | 100%                           |
| 2. Simon's algorithm  | 31.8   | 4%                             |
| 3. Tensor core        | 317.6  | 44%                            |
| 4. Larger tiles       | 423    | 59%                            |
| 5. Async loads        | 498.2  | 70%                            |
| 6. Pushing tile size limit | 631.9  | 88%                            |
| 7. Hiding store latency | 660.1  | 92%                            |
| 8. Faster Barriers    | 704.9  | 98%                            |
| 9. Thread Block Clusters | 734.2  | 102%                           |
| 10. Micro-optimizations | 747.3  | 104%                           |
| 11. Async Stores      | 758.5  | 106%                           |
| 12. Hilbert Curves    | 763.9  | 107%                           |

我们的目标不是要替代 cuBLAS，而是设计一个稍微更快且更为简洁的矩阵乘法（matmul）内核，适用于通常较大的矩阵。cuBLAS 在处理不同大小的矩阵时表现良好，比如具有非常大的 k 维的小矩阵或是矩阵-向量乘法（这对大型语言模型推理很重要）。

## Quick recap from Simon’s blog
让我们回顾一下 Simon 所涵盖的矩阵乘法算法的基本结构。我们计算 C[m, n] = A[m, k] x B[k, n]，如下图所示：  
![Basic structure of matrix multiplication](basic-structure-of-matrix-multiplication.png)

我们将大型矩阵乘法分解为计算几个输出块。每个块的大小为 BM x BN——这代表了输出矩阵 C 的一部分。我们分配一个线程块来计算这个块——该块最多有 1024 个线程协同工作。

为了计算这个块中的所有输出，我们需要从 A（蓝色）中读取 BM x K 的行块和从 B（绿色）中读取 K x BN 的列块。这些值会被多次访问，因此为了性能考虑，我们需要将它们存储在共享内存（SMEM）中。

然而，这些块太大，无法完全存储在 SMEM 中。所以我们以 BK 大小的块进行存储。对于每个块，我们可以计算 BM x BK 和 BK x BN 的矩阵乘法，并获得一个 BM x BN 的输出矩阵块。请记住朴素的矩阵乘法方法：  
```c++
C[i][j] = 0;
for (int k = 0; k < K; ++k) {
    C[i][j] += A[i][k] * B[k][j];
}
```
由于这些块位于 k 维中，我们只需将所有这些矩阵相加即可计算出 BM x BN 输出块的最终值。输出块中的所有值都存储在寄存器中，因此累加操作非常简单。

我们的 H100 矩阵乘法内核将遵循这种通过乘以较小的矩阵块来计算输出块的结构。Simon 的博客进一步介绍了如何通过将部分块从共享内存（SMEM）移动到寄存器中来充分利用寄存器空间。我们在这里不会详细讨论这些内容，因为我们的内核并没有使用它们。

### setup
在博客的其余部分，我们将考虑使用 bfloat16 类型的方形大矩阵（M=N=K=4096）。bfloat16 是一种专门用于深度学习应用中的16位数据类型。对于我们的内核性能来说，它与常规的 fp16 没有任何不同。矩阵 B 和 C 以列优先顺序存储，而 A 以行优先顺序存储。这是矩阵乘法基准测试的常见设置。

我们使用均值为 0，标准差为 1 的正态分布来初始化矩阵。这被证明是性能测量的最佳分布。感兴趣的读者可以参考 Horace He 的博客获取更多细节。

为了测量每秒浮点运算次数（FLOPS），我们对 8 次运行的执行时间取平均值（忽略第一次预热运行）。然后通过公式`2 * m * n * k / 时间`来计算 FLOPS。

所有基准测试都在配备 CUDA 工具包 12.6（V12.6.68）的 H100 SXM 上进行。

## What lies in H100
让我们来看看一些 H100 的规格，以了解这款 GPU 的新特性。
H100 有两种版本：PCIe 和 SXM。它们非常相似，除了 SXM 版本稍快一些。我的机器配备的是 H100 SXM，其规格如下：

- 132 个流式多处理器（SM）
- 每个 SM 有 1024 个线程
- 每个 SM 有 4 个 Tensor Core
- 80GB 高带宽内存（3.35TB/s）
- 每个 SM 有 256KB 组合的共享内存 + L1 缓存
- 每个 SM 有 65,536 个寄存器
- 50MB L2 缓存，由所有 SM 共享

![H100 GPU Architecture](h100.png)

这些术语大多数来自之前的博客。与前几代产品相比，H100 GPU 拥有更多的 SM、更快的全局内存、更高的时钟速度、更多的共享内存以及更大且更快的 L2 缓存。矩阵乘法内核使用了所有这些特性——因此我们可以预计，旧一代的算法在 H100 上自然会运行得更快。确实，我们看到从 A100 的 21 TFLOPs 提升到了 H100 的 32 TFLOPs。

显然，我们要达到接近 cuBLAS （716 TFLOPs）的性能还有很长的路要走。关键在于一个新的我们之前未曾见过的规格：  

### Tensor Core

Tensor Core 是 GPU 中的一种特殊硬件单元，可以在单个硬件指令中执行小型矩阵-矩阵乘法。这有多种模式——包括 mma、wmma 和 wgmma 指令。在本篇博客中，我们将关注由 Hopper 架构引入的 wgmma 指令。

遗憾的是，这些指令并没有在 CUDA C++ 编程指南中记录，我们必须参考 [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async) 指南。（是的，我们将不得不在 PTX 中编写这些类似汇编的指令，而不是使用 C++）。让我们来看一个示例指令：

```
wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16
```

这条指令执行一个矩阵乘法操作 C = A * B + C，其中 m=64, n=16 且 k=16。

![TensorCore](tensorcore.png)

+ A：存储在共享内存中的 bfloat16 类型的 mxk 矩阵。  
+ B：存储在共享内存中的 bfloat16 类型的 kxn 矩阵。  
+ C：存储在寄存器中的 32 位浮点类型的 mxn 矩阵。

存储矩阵 A 和 B 需要 (64 * 16 + 16 * 16) * 2 字节 = 2.5KB 的共享内存。

存储矩阵 C 将需要 64 * 16 = 1024 个寄存器。

需要注意的是，单个 GPU 线程最多只能使用 256 个寄存器 —— 因此张量核心指令需要在一个流式多处理器（SM）中通过 128 个线程来存储矩阵 C！注意，一个 warp 包含 32 个线程，因此 128 个线程将由 4 个 warp 组成。在 Hopper 架构中，这组 4 个 warp 被称为 warp-group（warp 组）。当我们把矩阵 C 分布到一个 warp-group 中时，每个线程需要 1024/128 = 8 个寄存器——这是一个非常合理的数量。需要注意的是，该指令被称为 **wgmma**，代表 **warp-group-matrix-multiply-add**（warp 组矩阵乘加）。

### Asynchrony
注意张量核心指令中的 mma_async 术语。这些指令在每个SM的4个张量核心上异步运行。连续的张量核心指令可以被批处理在一起，然后发送到张量核心，以并行方式运行它们。这对于充分利用所有张量核心至关重要。这些指令的完整PTX代码有点冗长。我们将在附录部分详细介绍。在整个博客中，我们将这样使用它们：
```c++
// Wgmma call to multiply SMEM matrices
// `sA` and `sB` and store them in 
// register array `d`
wgmma(d, &sA[0], &sB[0]);
```

### Instruction sizes
H100提供了多种不同大小的矩阵乘法指令。摘自[PTX指南](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-multiply-and-accumulate-instruction-wgmma-mma-async)：
```
.shape = {.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16,
                                ...
                                ...
          .m64n232k16, .m64n240k16, .m64n248k16, .m64n256k16};
```
在所有这些指令中，m=64和k=16保持不变，而n可以从8变化到256。根据我的经验，使用具有较大n值的单个指令比使用具有较小n值的多个指令要快。然而，请注意，较大的n值会占用更多的资源。例如，n=256每线程需要惊人的40KB的共享内存（SMEM）和128个寄存器！

## Kernel 1: Simon’s blog
Simon的算法最初是为FP32类型设计的。将其适应于bfloat16类型后，我们获得了32 TFLOPs的性能。

需要注意的是，这不是一个公平的比较，因为cuBLAS利用了针对bfloat16类型的张量核心操作，而这些操作在FP32上是不可用的。在博客文章中，Simon声称这可以将性能提高3.5倍，但他未能达到这一目标。我们将从他停止的地方继续前进，并开始使用这些技术。

## Kernel 2: Using Tensor Core instructions
我们现在准备好编写一个使用张量核心指令计算输出块的简单内核了。这一部分比我预期的要长一些，但它奠定了我们后续内核所需的核心概念。

我们将为每个线程块分配一个输出块，每个线程块将有128个线程协同执行张量核心指令。这与Simon博客中的第5个内核非常相似。我们将简单地用张量核心指令替换块tile的手写矩阵乘法。

让我们使用WGMMA_M=64, WGMMA_N=64, WGMMA_K=16符号来表示wgmma操作的大小。为了简化起见，我们将块大小与wgmma大小匹配，使我们的内核更简单。以下是整体内核结构：

```c++
// Compute BM * BN output tile
// WGMMA_M = BM = 64, WGMMA = BN = 64, WGMMA_K = BK = 16
// Registers to store output tile.
// WGMMA_M * WGMMA_N tile = WGMMA_N / 2 registers * 128 threads
float d[WGMMA_N/2];

// Initialize all the registers to 0.
// Memset for registers compiles to setting each variable to 0.
memset(d, 0, sizeof(d));

__shared__ bf16 sA[BM * BK], sB[BN * BK];

// Iterate over BK-sized chunks
for (int bk_it = 0; bk_it < K / BK; ++bk_it) {
    // ... load A's chunk [BM, BK] into SMEM ...
    // ... load B's chunk [BK, BN] into SMEM ...

    // WGMMA call for [BM, BK] x [BK, BN] SMEM matrices
    // all 128 threads sychronize here and perform this together
    wgmma(d, &sA[0], &sB[0]);
}
// .. Write registers d[..] to global memory ...
```
我们在K维度上以大小为BK的块进行循环。对于每个块：

+ 我们将来自A和B的对应块加载到共享内存（SMEM）中。

++ 我们使用张量核心指令乘以这些块并将结果存储在寄存器中。

++ 在处理完所有块之后，我们将寄存器中的值写入C的对应块中。

+ 请注意，我们跳过了加载和存储块的代码。让我们先来看看加载部分。

张量核心指令需要共享内存中块的非常具体的布局——这不仅仅是简单的行优先或列优先布局。以下是Nvidia提供的图示：

![TensorCore Layout](tc_layout.png)

这种布局（layout）经过了大量的交错处理（heavily swizzled），过于复杂，无法手动加载。Nvidia实现了交错处理以避免共享内存库冲突。此外，图中的内存布局文档记录不正确。幸运的是，Nvidia提供了一种开箱即用的方法来加载块，而无需担心这些布局问题：这就是张量内存加速器（Tensor Memory Accelerator, TMA）。

### Loads using Tensor Memory Accelerator (TMA)
TMA是Hopper架构中引入的一种新硬件组件。它是加载多维矩阵块在全局内存（GMEM）和共享内存（SMEM）之间传输的一种更快的方式。TMA实现在一个独立的硬件单元中，这使得它比自定义加载要快得多。TMA加载直接支持张量核心所需的交错模式。

![TMA](tma.png)

TMA接受矩阵的分块配置，并能将任何请求的块加载到共享内存（SMEM）中。

与传统的加载方式相比，使用TMA进行加载的一个不同点是它需要由单个线程调用。以前，多个CUDA线程协同工作来加载一块内存。而使用TMA时，单个线程就可以发出TMA调用，所有线程等待该调用完成。下面的例子取自CUDA编程指南，可用于将矩阵A的一个块加载到共享内存中。它使用CUDA屏障（barrier）来等待加载完成：
```cuda
// Barrier is used to synchronize threads.
// It has 2 functions: `arrive` and `wait`.
// Call to `wait` will be blocked until all threads
// issue an `arrive` first.
// After which, all threads start together in synchrony.
__shared__ barrier barA;
__shared__ bf16 sA[BM*BK];

// Initialize barrier with 128 tokens
if (threadIdx.x == 0) {
    init(&barA, 128);
}
__syncthreads();

// ...

barrier::arrival_token tokenA;

if (threadIdx.x == 0) {
    // Issue TMA load from one thread using barA
    cde::cp_async_bulk_tensor_2d_global_to_shared(
        &sA[0], tensorMapA, bk_it*BK, num_block_m*BM, barA);
    // This token arrives on barA when sizeof(sA) bytes
    // are loaded using TMA
    tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
} else {
    // Other threads arrive immediately
    tokenA = barA.arrive();
}

// Wait for all tokens to arrive, including the TMA load.
barA.wait(std::move(tokenA));
```

### Storing output tile

输出块的值分布在128个线程的线程块中。可以通过线程ID和寄存器索引计算出对应的全局内存地址映射：

(线程ID, 寄存器索引) → (BM x BN 块中的索引)

一旦我们有了这个映射，就可以将所有寄存器值存储到全局内存（GMEM）中了。这个映射函数并没有什么特别之处，我也不建议读者深入探究它。我们只需要认识到它是一个简单的算术映射，可以在需要时计算出来： 

这段话强调的是，从线程ID和寄存器索引到全局内存地址的映射是基于简单的算术运算实现的，尽管具体细节可能因实现而异，但其核心思想是通过这种映射来有效地管理和存储计算结果。
```
float d[WGMMA_N/16][8];

// Index to the output tile in C matrix
bf16 *block_C = C + num_block_n*BN*M + num_block_m*BM;

int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
int row = warp*16 + lane / 4;

int offset = m_it*WGMMA_M;
for (int w = 0; w < WGMMA_N; w+=16) {
    int col = w + 2*(threadIdx.x % 4);

    #define ST(i, j, v) block_C[(j)*M + i + offset] = v;

    ST(row, col, d[w/16][0]);
    ST(row, col+1, d[w/16][1]);
    ST(row+8, col, d[w/16][2]);
    ST(row+8, col+1, d[w/16][3]);

    ST(row, col+8, d[w/16][4]);
    ST(row, col+9, d[w/16][5]);
    ST(row+8, col+8, d[w/16][6]);
    ST(row+8, col+9, d[w/16][7]);

    #undef ST
}
```

### Performance
我们达到了317 TFLOPs的吞吐量，相比之前内核的32 TFLOPs有了显著的提升。在这一部分中，我们也介绍了一些新特性：张量核心、TMA（Tensor Memory Accelerator）和CUDA屏障。所有这些特性的结合为我们带来了性能上大约10倍的提升！

确实，张量核心蕴含了巨大的计算能力。需要注意的是，A6000 GPU也配备了张量核心，但不使用它们也能达到92%的吞吐量。然而，对于H100来说，若要实现高吞吐量，则必须使用张量核心。

在接下来的部分中，我们将继续利用这些特性以及更多H100的新特性来进一步优化我们的内核 :)

## Kernel 3: Handling larger output tiles
我们之前将块大小设置为与张量核心指令相同的大小。然而，也可以使用更大的BM和BN值。我们只需要像以前做过的那样，将这个矩阵乘法分解成更小的矩阵乘法。我们只需在M、N、K维度上循环，并执行一个大小为[BM/WGMMA_M, BK/WGMMA_K] * [BK/WGMMA_K, BN/WGMMA_N]的常规矩阵乘法：
float d[BM/WGMMA_M][BN/WGMMA_N][WGMMA_N/2];
```cuda
// ...

// WGMMAs calls for [BM, BK] x [BK, BN].
// They will be batched and sent to tensor cores.
for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
        bf16 *wgmma_sA = sA + m_it * BK*WGMMA_M;
        bf16 *wgmma_sB = sB + n_it * BK*WGMMA_N;
        for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
            // Note that both sA and sB have k-dimension as columns.
            wgmma(d[m_it][n_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K]);
        }
    }
}
```

### Performance
这达到了423 TFLOPs的性能，使用了BM=128, BN=128, BK=64以及m64n128k16 wgmma指令。需要注意的是，张量核心为不同n值提供了一系列指令。通常最好是使用可用的最大指令，并设置BN = WGMMA_N。


## Profiling
我们的内核在其生命周期内执行三项基本操作：加载、张量核心操作和存储。加载和张量核心操作在k维度上循环进行。一旦计算完成，我们将所有值存储到输出矩阵中：

![load compute and store](load_tc_store.png)

这一可视化对于揭示进一步的优化至关重要。首先，让我们也对可视化进行量化，测量每个加载、计算和存储阶段所花费的时间。这是通过GPU线程消耗的时钟周期数来衡量的：
```cuda
int sumLoad = 0, cntLoad = 0;
clock_t start = clock();
// load operation
sumLoad += clock() - start;
++cntLoad;
```
一旦我们获得了所有操作所消耗的时间，我们便可以在内核结束时将这些信息存储到一个全局数组中：
```
if (threadIdx.x == 0) {
    // We store 2 values in dbg array
    // for each thread block
    dbg[2 * blockIdx.x] = sumLoad;
    dbg[2 * blockIdx.x + 1] = cntLoad;
}
```
一旦内核运行结束，我们将对所有线程块的加载时间进行平均。需要注意的是，对于我们的使用场景而言，存储每个线程块中一个线程的信息已足够。以下是我们发现的结果：
```
加载时间：1415  
张量核心操作时间：703  
存储时间：4572  
```
我们可以看到，张量核心操作的速度是加载操作的2倍。存储操作的速度慢了6.4倍，但它只运行一次，而加载+张量核心的循环则运行了128次。这些数值会随着不同分块大小的变化而变化，但通过量化它们，我们可以更好地了解实际情况。


## Kernel 4: Hiding load latencies
有趣的是，如果我们能够并行运行加载操作和张量核心操作，就有可能隐藏加载延迟。

这可以被视为一个生产者-消费者问题。我们运行紧密循环的生产者（加载）和消费者（张量核心）。与其顺序执行它们，不如将它们解耦并并行运行。

![producer and comsumer](producer-consumer.png)

生产者将不断加载数据块并将其放入队列中。消费者则会在数据到达时不断从队列中取出并进行处理。如果生产者速度足够快，队列还可以存储多个数据项。这样一来，生产者和消费者都不会受到彼此延迟的影响。

为了实现这一点，我们将使用CUDA编程指南中的[Warp Specialization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#spatial-partitioning-also-known-as-warp-specialization)技术。这会在一个线程块中启动两个线程束组（warpgroup），一个线程束组充当生产者，另一个充当消费者。我们将使用屏障（barriers）和循环缓冲区来实现共享队列。

让我们初始化我们的数据结构：

```
// Barriers for synchronization
__shared__ barrier full[QSIZE], empty[QSIZE];
// buffers to store QSIZE chunks from A and B matrices
__shared__ bf16 sA[QSIZE * BM * BK], sB[QSIZE * BN * BK];

if (threadIdx.x == 0) {
    // Initialize barriers with 128 + 1 tokens
    // 1 producer thread and 128 consumer threads
    for (int i = 0; i < QSIZE; ++i) {
        init(&full[i], 128 + 1);
        init(&empty[i], 128 + 1);
    }
}
__syncthreads();
```

生产者将以循环的方式从索引0开始，不断将数据块加载到共享缓冲区中。在加载数据块之前，它会调用`empty[i].wait()`来检查共享缓冲区中的索引是否已准备好被填充。填充完成后，它会调用`full[i].arrive()`，向消费者发出信号，表明该索引已准备好被消费。

// Producer thread synchronization
if (tid == 0) {
    int idx = 0;
    for (int bk_it = 0; bk_it < num_blocks_k; ++bk_it, idx = (idx + 1) % QSIZE) {
        // Wait for tile `idx` to be empty
        auto token = empty[idx].arrive();
        empty[idx].wait(token);

        // ... Load tile `idx` asynchronously with TMA ...

        // Mark tile `idx` as full after TMA load will be completed
        cuda::device::barrier_arrive_tx(full[idx], 1, (BK*BN + BK*BM)*sizeof(bf16));
    }
}

类似地，消费者会调用 `full[i].wait()` 来等待数据块被加载到共享缓冲区的指定索引位置。在消费完数据后，它会通过调用 `empty[i].arrive()` 向生产者发出信号。需要注意的是，我们在初始化屏障时，会让生产者认为共享缓冲区在最初是空的。
```
// Consumer warpgroup synchronization
// Initially, mark all buffer positions as empty
for (int i = 0; i < QSIZE; ++i) {
    empty[i].arrive();
}

// ... consumer logic ...
int idx = 0;
for (int bk_it = 0; bk_it < num_blocks_k; ++bk_it, idx = (idx + 1) % QSIZE) {
    // Wait for tile `idx` to be full
    auto token = full[idx].arrive();
    full[idx].wait(token);

    // ... Process tile `idx` using WMMA ...

    // Mark tile `idx` as empty
    empty[idx].arrive();
}
```
这是一个具有共享缓冲区大小为2的流程图。我们展示了每次与生产者/消费者交互后队列的状态。请注意，生产者和消费者并行运行，它们的速度可能不相同，如本示例所示：
![producer and comsumer data flow](producer_consumer_flow_diagram.png)

### 性能
在使用128 x 128的块大小和QSIZE=5的情况下，这达到了498 TFLOPs的性能。

## Kernel 5: Pushing Tile size limit

## Kernel 6: Hiding store latencies

## Kernel 7: Faster barriers

## Kernel 8: Thread Block Clusters

## Kernel 9: Micro-optimizations

## Kernel 10: Async Stores

## Kernel 11: Hilbert Curves

## Conclusion
### TFLOPs vs matrix size

### Resources

## Appendix