# How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog

Subscribe Si_Boehm Comments (16)

December 2022

In this post, I’ll iteratively optimize an implementation of matrix multiplication written in CUDA. My goal is not to build a cuBLAS replacement, but to deeply understand the most important performance characteristics of the GPUs that are used for modern deep learning. This includes coalescing global memory accesses, shared memory caching and occupancy optimizations, among others. $ ^{1} $

Matrix multiplication on GPUs may currently be the most important algorithm that exists, considering it makes up almost all the FLOPs during the training and inference of large deep-learning models. So how much work is it to write a performant CUDA SGEMM $ ^{3} $ from scratch? I'll start with a naive kernel and step-by-step apply optimizations until we get within 95% (on a good day) of the performance of cuBLAS (NVIDIA's official matrix library): $ ^{4} $

1. You can download the code for all kernels from Github. Also checkout wangzyon's repo from which I copied the benchmarking setup.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Kernel</td><td style='text-align: center; word-wrap: break-word;'>GFLOPs/s</td><td style='text-align: center; word-wrap: break-word;'>Performance relative to cuBLAS</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1: Naive</td><td style='text-align: center; word-wrap: break-word;'>309.0</td><td style='text-align: center; word-wrap: break-word;'>1.3%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2: GMEM Coalescing</td><td style='text-align: center; word-wrap: break-word;'>1986.5</td><td style='text-align: center; word-wrap: break-word;'>8.5%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>3: SMEM Caching</td><td style='text-align: center; word-wrap: break-word;'>2980.3</td><td style='text-align: center; word-wrap: break-word;'>12.8%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4: 1D Blocktiling</td><td style='text-align: center; word-wrap: break-word;'>8474.7</td><td style='text-align: center; word-wrap: break-word;'>36.5%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>5: 2D Blocktiling</td><td style='text-align: center; word-wrap: break-word;'>15971.7</td><td style='text-align: center; word-wrap: break-word;'>68.7%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>6: Vectorized Mem Access</td><td style='text-align: center; word-wrap: break-word;'>18237.3</td><td style='text-align: center; word-wrap: break-word;'>78.4%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>9: Autotuning</td><td style='text-align: center; word-wrap: break-word;'>19721.0</td><td style='text-align: center; word-wrap: break-word;'>84.8%</td></tr></table>

2. This post is less polished than my normal uploads, and includes many more sidenotes. I used it as notepad for ideas and scribbles while writing the kernels. That's why I called it a worklog :)

3. SGEMM performs  $ C = \alpha AB + \beta C $ at single (=32b) precision.

4. cuBLAS at FP32 that is. In my setting, doing the matmul using TF32 or BF16 precision allows cuBLAS to use the tensor cores, which increases FLOPS by 2.5x or 3.5x. I may look into tensor cores / warp matrix functions in a future post.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Kernel</td><td style='text-align: center; word-wrap: break-word;'>GFLOPs/s</td><td style='text-align: center; word-wrap: break-word;'>Performance relative to cuBLAS</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>10: Warptiling</td><td style='text-align: center; word-wrap: break-word;'>21779.3</td><td style='text-align: center; word-wrap: break-word;'>93.7%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0: cuBLAS</td><td style='text-align: center; word-wrap: break-word;'>23249.6</td><td style='text-align: center; word-wrap: break-word;'>100.0%</td></tr></table>

#### Kernel 1: Naive Implementation

In the CUDA programming model, computation is ordered in a three-level hierarchy. Each invocation of a CUDA kernel creates a new grid, which consists of multiple blocks. Each block consists of up to 1024 individual threads. $ ^{5} $ Threads that are in the same block have access to the same shared memory region (SMEM).

The number of threads in a block can be configured using a variable normally called blockDim, which is a vector consisting of three ints. The entries of that vector specify the sizes of blockDim.x, blockDim.y and blockDim.z, as visualized below:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//09482b22-016d-4796-ba35-abdcd7b963fb/markdown_1/imgs/img_in_image_box_233_559_987_787.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A55Z%2F-1%2F%2Fba5e6c6976e07827229241b651582dd431593984a02f8392700781002df41dc5" alt="Image" width="44%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Similarly, the number of blocks in a grid is configurable using the gridDim variable. When we launch a new kernel from the host $ ^{6} $, it creates a single grid, containing the blocks and threads as specified. $ ^{7} $ It's important to keep in mind that the thread hierarchy we just talked about mostly concerns program correctness. For program performance, as we'll see later, it's not a good idea to treat all threads in the same block as equals.</div> </div>


5. These constants can be looked-up in the CUDA Programming guide.

6. In accelerator lingo, host refers to the CPU and device is the accelerator, here the GPU.

7. From here on I'll only be talking about 2D grids and blocks, partly because the 3D-structure is seldom used and because drawing in 3D is too hard.

For our first kernel, we'll use the grid, block and thread hierarchy to assign each thread a unique entry in the result matrix C. Then that thread will compute the dot product of the corresponding row of A and column of B, and write the result to C. Due to each location of C being written to by only one thread, we have to do no synchronization. We'll launch the kernel like so:

// create as many blocks as necessary to map all of C
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32), 1);
// 32 * 32 = 1024 thread per block
dim3 blockDim(32, 32, 1);
// launch the asynchronous execution of the kernel on the device
// The function call returns immediately on the host
sgemm_naive<<gridDim, blockDim>>(M, N, K, alpha, A, B, beta, C);

CUDA code is written from a single-thread perspective. In the code of the kernel, we access the blockIdx and threadIdx built-in variables. These will return different values based on the thread that's accessing them. $ ^{89} $

__global__ void sgemm_naive(int M, int N, int K, float alpha, const float *A,
                           const float *B, float beta, float *C) {
    // compute position in C that this thread is responsible for
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;

    // `if` condition is necessary for when M or N aren't multiples of 32.
    if (x < M && y < N) {
        float tmp = 0.0;
        for (int i = 0; i < K; ++i) {
            tmp += A[x * K + i] * B[i * N + y];
        }
        //  $ C = \alpha \times (A@B) + \beta \times C $
        C[x * N + y] = alpha * tmp + beta * C[x * N + y];
    }
}

To visualize this simple kernel: $ ^{10} $

8. In our example, threadIdx.x and threadIdx.y will vary from 0 to 31 based on the position of the thread in the grid. Same for blockIdx.x and blockIdx.y, which will vary from 0 to CEIL_DIV(N, 32) or CEIL_DIV(M, 32) based on the position of the thread's block in the grid.

9. We'll do a lot of indexing into strided in-memory representations of matrices. Edward Yang's post on PyTorch Internals contains a good explanation of strided tensors.

10. If the size of the matrix is not divisible by the size of the block, we'll have to launch extra blocks to process the remainder. For example, in the picture below, we'll create 9 blocks of equal threadsize, but only 4 of those fully utilize

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//09482b22-016d-4796-ba35-abdcd7b963fb/markdown_3/imgs/img_in_image_box_234_110_996_385.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A56Z%2F-1%2F%2Fdee781e2a4bfe886a51b9e72934129f25ce42b2c6d850465263dfb92b60f669f" alt="Image" width="45%" /></div>


their 1024 threads. This artifact is called tile quantization, and appears whenever we try to map a fixed-sized volume across a variable-sized input.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//09482b22-016d-4796-ba35-abdcd7b963fb/markdown_3/imgs/img_in_image_box_1073_172_1444_365.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A56Z%2F-1%2F%2F6bdefb6cfc2c84ca16a3ec3257f3dfcadee4414b23655953ed0585862b66cd0b" alt="Image" width="22%" /></div>


This kernel takes about 0.5s to process three  $ 4092^{2} $ fp32 matrices on my A6000 GPU. Let's do some non-implementation-specific calculations:

##### Lower Bounding the Fastest Possible Runtime

For a matrix multiplication of two  $ 4092^{2} $ matrices, followed by an addition of a  $ 4092^{2} $ matrix (to make the GEMM):

1. Total FLOPS: $ ^{11}2*4092^{3}+4092^{2}=137 $ GFLOPS

2. Total data to read (minimum!): $3 \times 4092^{2} \times 4B = 201MB$

3. Total data to store:  $ 4092^{2} \times 4B = 67MB $

So 268MB is the absolute minimum of memory that any implementation would have to transfer from/to global GPU memory,$^{12}$ assuming it has a big enough cache.$^{13}$ Let's calculate some upper bounds on kernel performance. The GPU is advertised with 30TFLOPs/s of fp32 compute throughput and 768GB/s of global memory bandwidth. If we achieved those numbers,$^{14-15}$ we'd need 4.5ms for the calculation and 0.34ms for the memory transfers. So in our napkin math, the calculation takes ~10x more time than the memory accesses. This means our final optimized kernel will be compute-bound, as long as we end up having to transfer <10x the absolute minimum memory volume of 278MB.$^{16}$

11. For each of the $4092^{2}$ entries of C, we have to perform a dot product of two vectors of size 4092, involving a multiply and an add at each step. “Multiply then add” is often mapped to a single assembly instruction called FMA (fused multiply-add), but still counts as two FLOPs.

12. Global memory is the GPU's main memory region. If Nvidia sells you a GPU advertised with 80GB of memory and 1TB/s of bandwidth, they're talking about the capacity and bandwidth of global memory. Later we'll talk about other memory regions on the GPU, like the shared memory, which is physically distinct and has very different performance characteristics.

13. The cuBLAS kernel loads a total of 500MB of GMEM during the whole calculation. We'll see later how increasing arithmetic intensity allows us to achieve an access volume that low.

Now that we’ve calculated some lower bounds for our fp32 GEMM calculation, let’s get back to the kernel on hand, to figure out why it’s so much slower than it could be.

##### Memory Access Pattern of the Naive Kernel

In our kernel, two threads in the same block with ThreadIds (0, 0) and (0, 1) will load the same column of B but different rows of A. If we assume the worst case of zero caching, then each thread has to load  $ 2 \times 4092 + 1 $ floats from global memory. As we have  $ 4092^{2} $ threads total, this would result in 548GB of memory traffic.

Below is a visualization of the memory access pattern of our naive kernel, taking two threads A (red) and B (green) as an example:

14. Reminder that peak FLOPs is a reductionist metric, since it depends on the instruction mix. There's no way you'd reach those 30TFLOPs/s if your FLOP of choice is DIV. However, since matmul uses mainly FMA instructions, which tends to be the fastest FLOPs, we have a good chance of actually getting close to that peak FLOP value.

15. Similar story for the bandwidth: Peak bandwidth can only be reached if the access pattern suits the hardware.

16. The A6000 is advertised with 309TFLOPs/s of tensor core performance. If we could use tensor cores for our fp32 matmul, the calculation would only take 0.44ms, and an optimized kernel doing  $ 4092^{2} $ matrix mul would almost surely still be memory bound. This puts into perspective just how fast the tensor cores are.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bbfb1e15-57f9-4153-a220-59019900d58b/markdown_1/imgs/img_in_image_box_234_116_994_768.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A37Z%2F-1%2F%2F584367d94cd86a8c60c781376e6d968ecbf866dbfc4e0910b73f5a28b4d61aef" alt="Image" width="45%" /></div>


<div style="text-align: center;"><div style="text-align: center;">So to recap, when I run this kernel on an A6000 GPU it achieves ~300GFLOPs when multiplying two 4092x4092 float32 matrices. Pretty bad, considering that the A6000 is advertised as being able to achieve almost 30 TFLOPs. $ ^{17} $ So how can we start to make this faster? One way is to optimize the memory access pattern of our kernel such that global memory accesses can be coalesced (=combined) into fewer accesses.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">17. Just for comparison, 300 GFLOPs is also roughly the performance achieved by the optimized BLAS library on the 2015 Haswell CPU that I used in my earlier post on CPU matmul.</div> </div>


#### Kernel 2: Global Memory Coalescing

Before we get into global memory coalescing, we need to learn about the concept of a warp. For execution, the threads of a block are grouped into so-called warps, consisting of 32 threads. A warp is then assigned to a warp scheduler, which is the physical core that executes the instructions. $ ^{18} $ There are four warp schedulers per multiprocessor. The grouping into warps happens based on a consecutive threadId. If we set the blockDim to be multi-dimension, then the threadId is calculated like so:

threadId = threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z)

Then, threads with neighbouring threadId become part of the same warp. Below I tried to illustrate this, using a smaller “warpsize” of 8 threads (real warps always contain 32 threads): $ ^{19} $



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>threadIdx.x:</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>blockDim.x=4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>threadIdx.y:</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>blockDim.y=16</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>threadIdx.z:</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>blockDim.z=64</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>threadId:</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>9</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>11</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>13</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">threadId = threadIdx.x + blockDim.x * threadIdx.y + blockDim.x * blockDim.y * threadIdx.z</div> </div>


The concept of a warp is relevant for this second kernel, as sequential memory accesses by threads that are part of the same warp can be grouped and executed as one. This is referred to as global memory coalescing. It's the most important thing to keep in mind when optimizing a kernel's GMEM memory accesses toward achieving the peak bandwidth.

Below is an example, where consecutive memory accesses by threads in the same warp are grouped, allowing each warp to execute 8 memory accesses using only 2 32B loads:

18. Before the Volta architecture, it used to be the case that all threads of a warp were fed from the same instruction stream. On a branch, the threads that didn't take the branch were inactived using the so-called active mask. However, since Volta, it's no longer a good idea to rely on this 'warp-synchronous' behaviour, as instructions from different branches may be interleaved even for the same threads within a warp.

19. I like to think of the three dimensions x, y, z of threadId as being “column-major”, due to the first dimension x being the one that’s continuous in “warpspace”. I don’t know if others use that term, but it makes the concept more clear to me.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bbfb1e15-57f9-4153-a220-59019900d58b/markdown_3/imgs/img_in_image_box_244_132_987_429.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A38Z%2F-1%2F%2F5ed86dd37b3d88f202b7698d13863d3b8be35dd89e61dcced551f57f5a3852f0" alt="Image" width="44%" /></div>


4 consecutive memory accesses are grouped and executed as one LOAD

In reality, the GPU supports 32B, 64B and 128B memory accesses. So, if each thread is loading a 32bit float from global memory, the warp scheduler (probably the MIO) can coalesce this  $ 32*48=128B $ load into a single transaction. This is only possible if the floats loaded are consecutive in memory, and if access is aligned. $ ^{20} $ If they aren’t, or if access cannot be coalesced for some other reason, then the GPU will execute as many 32B loads as necessary to fetch all floats, leading to a lot of wasted bandwidth. Profiling our naive kernel, we can observe the detrimental effect of non-coalesced access as we achieve only 15GB/s of GMEM throughput.

Looking back at the previous kernel, we assigned threads their entry of C like so:

const uint x = blockIdx.x * blockDim.x + threadIdx.x;

const uint y = blockIdx.y * blockDim.y + threadIdx.y;

Hence, threads of the same warp (those with consecutive threadIdx.x) were loading the rows of A non-consecutively from memory. The naive kernel's pattern of accessing the memory of A looked more like so:

20. In that way, optimizing for global memory coalescing on GPU has a lot of similarities to optimizing for cache line utilization on CPU. Interestingly, to allow coalescing the threads within a warp have to access consecutive addresses,

<div style="text-align: center;"><div style="text-align: center;">threadIdx.x++ threadIdx.y++</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_0/imgs/img_in_image_box_238_131_987_445.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A19Z%2F-1%2F%2F6cb05b52f0c38b8712c161086323633b1726ec49b9e0bf446f1d24fbfb2bd452" alt="Image" width="44%" /></div>


<div style="text-align: center;"><div style="text-align: center;">To enable coalescing, we can change how we assign positions of the result matrix C to threads. This change in the global memory access pattern is illustrated below:</div> </div>


but the accesses don't have to be consecutive within-warp. Illustrated below:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_0/imgs/img_in_image_box_1083_153_1421_518.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A19Z%2F-1%2F%2Fff29407337023827621d4a3aeada78552d10321f26535f55cdcece8a9cc38aea" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Both of these access patterns can be coalesced!</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Matrix memory layout:</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_354_233_532_406.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A21Z%2F-1%2F%2Fa7d60283616934bcf18a514273bcdd558cb3a9dcd2c03b94148da20cccf93749" alt="Image" width="10%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_574_232_760_420.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A22Z%2F-1%2F%2F68507f65a18e167ff4f9de804303663d99f6ab6849d529a722c723e66380f521" alt="Image" width="11%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_792_233_969_404.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A22Z%2F-1%2F%2Fce35ebac1f3aee6237bf9b62ce11517789ad120cc3f03570c7182f4d8e4c4b6b" alt="Image" width="10%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Naive kernel:</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_344_508_531_680.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A22Z%2F-1%2F%2F5507cdfeef87ef4cf9d73322080747adda55a8865e5c737238ed572fd51cd43f" alt="Image" width="11%" /></div>


threads access non-consecutive values  $ \Rightarrow $ cannot coalesce

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_570_508_765_681.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A22Z%2F-1%2F%2F32bcbb14178c81788694b76aa349402f969982fbaae3cdd415b2a7d15fe6fd3a" alt="Image" width="11%" /></div>


all threads access same values  $ \Rightarrow $ within-warp broadcast

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_792_509_972_693.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2F5ec70d59c74b9514091bc9a0bec4811bca46a465a4383b38930b5e38e58ac36a" alt="Image" width="10%" /></div>


No benefit to

putting these threads

in same warp

<div style="text-align: center;"><div style="text-align: center;">Coalescing kernel:</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_330_799_512_968.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2F00bb591e9370a894698be24f4c92baf72d212a2c7925c38975bd5557c00b094c" alt="Image" width="10%" /></div>


all threads access same values  $ \Rightarrow $ within-warp broadcast

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_551_799_740_968.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2Ffa08c0788ac79d9412bd682ce055615a8ac3389e57b85f5d29e578664a97057f" alt="Image" width="11%" /></div>


threads access consecutive values  $ \Rightarrow $ can coalesce

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_1/imgs/img_in_image_box_778_801_960_1006.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2F732f87d1838ce30d9b03d963d2a4d910eb91cb92d7cb1c572dc12856e2cc5d67" alt="Image" width="10%" /></div>


Make sure these threads end up in same warp to exploit coalescing

To implement this, we only need to change the first two lines:

const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
const int y = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) {
        tmp += A[x * K + i] * B[i * N + y];
    }
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
}

And we call it like so: $ ^{21} $

// gridDim stays the same
dim3 gridDim(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
// make blockDim l-dimensional, but don't change number of threads
dim3 blockDim(32 * 32);
sgemm_coalescing<<gridDim, blockDim>>(M, N, K, alpha, A, B, beta, C);

Global memory coalescing increases memory throughput from 15GB/s to 110GB/s. Performance reaches 2000 GFLOPS, a big improvement compared to the 300 GFLOPS of the first, naive kernel. For the next kernel, we'll use the GPU's fast on-chip memory, called shared memory, to cache data that will be re-used.

#### Kernel 3: Shared Memory Cache-Blocking

Next to the large global memory, a GPU has a much smaller region of memory that is physically located on the chip, called shared memory (SMEM). Physically, there's one shared memory per SM. $ ^{22} $ Logically, this shared memory is partitioned among the blocks. This means that a thread can communicate with the other threads in its block via the shared memory chunk. On my A6000 GPU, each block has access to a maximum of 48KB of shared memory. $ ^{23} $

21. This wasn't immediately obvious to me, but enabling GMEM coalescing changes nothing in the assembly, see the SASS output on Godbolt. Access coalescing is done at kernel runtime by the hardware. This makes sense since coalescing requires aligned access, which cannot be guaranteed at compile time as we pass the matrix pointers as function arguments. Also: the assembly features partial unrolling of our inner loop even though the loop count K is not known at compile time. Exciting!

As the shared memory is located on-chip, it has a much lower latency and higher bandwidth than global memory. I couldn't find good benchmark results for the Ampere architecture but for Volta (released in 2017) the benchmarks performed in this paper report 750GiB/s of global memory bandwidth, and 12,080GiB/s of shared memory bandwidth.²⁴

So for this next kernel, we’ll load a chunk of A and a chunk of B from global memory into shared memory. Then we’ll perform as much work as possible on the two chunks, with each thread still being assigned one entry of C. We’ll move the chunks along the columns of A and the rows of B performing partial sums on C until the result is computed.

This is illustrated below:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_3/imgs/img_in_image_box_238_479_982_966.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A25Z%2F-1%2F%2F00efb7fef0ffa111f30b1b28113de68f2c1d53c8840b5700896533d0c781dc68" alt="Image" width="44%" /></div>


The important parts of the code are below, with variable names corresponding to the plot above: $ ^{25} $

22. Here's a helpful illustration of the memory hierarchy on an A100 GPU (source):

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5dd667ef-ee7e-4403-a793-5095adafba3a/markdown_3/imgs/img_in_image_box_1075_170_1448_391.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A25Z%2F-1%2F%2F3c7c3d147349e6566e4ce3aa18e1cf6470ad88cf0007648f1aae0450faade56c" alt="Image" width="22%" /></div>


23. The amount of SMEM is configurable, by trading off a larger shared memory for a smaller L1 cache. For specifics, see the compute capability documentation. Also, it's possible to use more than 48KB of SMEM per thread by utilizing dynamic shared memory.

24. It doesn't look like these numbers have changed much since Volta. Nvidia reports ~750GB of max GMEM bandwidth for my A6000 (Ampere).

// advance pointers to the starting positions
A += cRow * BLOCKSIZE * K; // row=cRow, col=0
B += cCol * BLOCKSIZE; // row=0, col=cCol
C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE; // row=cRow, col=cCol

float tmp = 0.0;
// the outer loop advances A along the columns and B along
// the rows until we have fully calculated the result in C.
for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    // Have each thread load one of the elements in A & B from
    // global memory into shared memory.
    // Make the threadCol (=threadIdx.x) the consecutive index
    // to allow global memory access coalescing
    As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
    Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];

    // block threads in this block until cache is fully populated
    __syncthreads();

    // advance pointers onto next chunk
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    // execute the dotproduct on the currently cached block
    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx) {
        tmp += As[threadRow * BLOCKSIZE + dotIdx] *
            Bs[dotIdx * BLOCKSIZE + threadCol];
    }
    // need to sync again at the end, to avoid faster threads
    // fetching the next block into the cache before slower threads are done
    __syncthreads();
}
C[threadRow * N + threadCol] = alpha * tmp + beta * C[threadRow * N + threadCol];

This kernel achieves ~2200 GFLOPS, a 50% improvement over the previous version. $ ^{26} $ We're still far away from hitting the ~30 TFLOPs that the GPU can provide. This is obvious from the roofline plot below: $ ^{27} $

25. In general, I didn't write the code to work for arbitrary sizes of M, N and K, as the condition checking introduces a lot of clutter and isn't very interesting. To make sure the kernel works correctly, I test it with random data and a few different matrix sizes by comparing to cuBLAS.

26. There's only a 50% improvement partly because our previous kernel already had pretty good L1 cache hit rates.

27. Notice how we're achieving a higher memory bandwidth than cuBLAS. But because we're doing much less work per byte loaded from memory (=lower arithmetic intensity), overall performance is worse.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//06ea14d5-b657-4c88-add2-b6843ceb79ab/markdown_1/imgs/img_in_chart_box_243_118_984_424.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A24Z%2F-1%2F%2F6cca9d5a7f02dd36de6aed21ca389f80edc9f12d7b1e1abaf0a0a9d887e7ecaa" alt="Image" width="44%" /></div>


At a CHUNKSIZE of 32, this uses  $ 2 \times 32 \times 32 \times 4B = 8KB $ of shared memory space. $ ^{28} $ My A6000 GPU has a maximum of 48KB of shared memory space available for each block, so we're far away from hitting that limit. This is not necessarily a problem, as there are downsides to increasing per-block shared-memory usage. Each multiprocessor (SM) has a maximum of 100KB of SMEM available. This means that if we'd modify our kernel to use the full 48KB of SMEM available, each SM could only keep two blocks loaded at the same time. In CUDA parlance, increasing per-block SMEM utilization can decrease occupancy. Occupancy is defined as the ratio between the number of active warps per SM and the maximum possible number of active warps per SM.

High occupancy is useful because it allows us to hide the high latency of our operations, by having a bigger pool of issue-able instructions available. $ ^{29} $ There are three main limits to keeping more active blocks loaded on an SM: register count, warp count and SMEM capacity. Let's do an example calculation for our current kernel.

#### Occupancy Calculation for Kernel 3

Here are the relevant hardware stats for my GPU, obtained from the cudaGetDeviceProperties API (Multiprocessors are the SMs we talked about earlier): $ ^{30} $

28. This info can also be obtained by compiling with --ptxas-options=-v, which outputs: Used 37 registers, 8192 bytes, 400 bytes cmem[0].

29. On GPUs, math operations like FMA have a latency of 4 cycles which is equal to 2.6ns at a 1.5GHz clock. Compare this to a recent x86 CPU, where FMA has a 6 cycle latency or 1.8ns at a 3.5GHz clock.

30. The amount of shared memory is configurable by using a feature called SharedMemoryCarveout. The so-called unified data cache is partitioned into L1 cache and shared memory, so we can trade-off less shared-memory for more



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>Value</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Name</td><td style='text-align: center; word-wrap: break-word;'>NVIDIA RTX A6000</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Compute Capability</td><td style='text-align: center; word-wrap: break-word;'>8.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max threads per block</td><td style='text-align: center; word-wrap: break-word;'>1024</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max threads per multiprocessor</td><td style='text-align: center; word-wrap: break-word;'>1536</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>threads per warp</td><td style='text-align: center; word-wrap: break-word;'>32</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>warp allocation granularity</td><td style='text-align: center; word-wrap: break-word;'>4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max regs per block</td><td style='text-align: center; word-wrap: break-word;'>65536</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max regs per multiprocessor</td><td style='text-align: center; word-wrap: break-word;'>65536</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>reg allocation unit size</td><td style='text-align: center; word-wrap: break-word;'>256</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>reg allocation granularity</td><td style='text-align: center; word-wrap: break-word;'>warp</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>total global mem</td><td style='text-align: center; word-wrap: break-word;'>48685 MB</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max shared mem per block</td><td style='text-align: center; word-wrap: break-word;'>48 KB</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>CUDA runtime shared mem overhead per block</td><td style='text-align: center; word-wrap: break-word;'>1024 B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>shared mem per multiprocessor</td><td style='text-align: center; word-wrap: break-word;'>102400 B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>multiprocessor count</td><td style='text-align: center; word-wrap: break-word;'>84</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>max warps per multiprocessor</td><td style='text-align: center; word-wrap: break-word;'>48</td></tr></table>

And here are the resource demands for our kernel:

Registers per Thread 37

SMEM per Block 8192 B

Threads per Block 1024

L1 cache.

Work is scheduled onto the SMs on a block granularity. Each SM will load more blocks, as long as it has enough resources to accommodate them. Calculation: $ ^{31} $

31. I found lots of official and unofficial occupancy calculators, but no official formulae as how to calculate the occupancy. The results are correct (I checked using NVIDIA's official tools), but there may be small errors eg in

• Shared memory: 8192B/Block + 1024B/Block for CUDA runtime usage = 9216B/Block. (102400B per SM) / (9216B per Block) = 11.11  $ \Rightarrow $ 11 Blocks upper limit.

• Threads: 1024 Threads per Block, max 1536 threads per SM  $ \Rightarrow $ Upper limit 1 block.

• Registers: 37 regs per thread * 32 threads per warp = 1184 regs per warp. Register allocation granularity is 256 regs on a warp level, hence rounding up to 1280 regs per warp. We have (1024 threads / 32) = 32 warps per block, hence 1280 regs per warp * 32 warps per block = 40960 regs per block. Max 65536 regs per SM $\Rightarrow$ upper limit 1 block.$^{32}$

So this kernel is limited by the number of threads per block, and the number of registers per thread. We cannot load more than one block per SM, giving us a final occupancy of 32 active warps / 48 max active warps = 66%.

A 66% occupancy is not too bad, so this doesn't explain why our kernel runs so slow. $ ^{33} $

Looking at the profiler gives us some hints. First, if we look at the mix of executed instructions, most of them are memory loads: $ ^{34} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//06ea14d5-b657-4c88-add2-b6843ceb79ab/markdown_3/imgs/img_in_chart_box_231_645_991_807.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A28Z%2F-1%2F%2Fc27a4242fb4212b9642b48d0c79739a6d3f32172e99ffd5514a067bae8f73997" alt="Image" width="45%" /></div>


Our inner loop looks like this in PTX (Godbolt link):

ld.shared.f32 %f91, [%r8+3456];

ld.shared.f32 %f92, [%r7+108];

fma.rn.f32 %f93, %f92, %f91, %f90;

the application of rounding.

32. Surprisingly, there's more space in the register file than in shared memory! Each block can use max 48 KB of SMEM, but  $ 65536*4B = 262 $ KB of register space.

33. We know that it's possible to optimize our kernel towards high arithmetic intensity (AI) by observing that cuBLAS achieves ~245 FLOPs/Byte. Both at very high and very low AI, high occupancy is not needed to achieve peak throughput. For more details on this, see V. Volkov's PhD thesis and its coverage of "cusp behaviour":

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//06ea14d5-b657-4c88-add2-b6843ceb79ab/markdown_3/imgs/img_in_chart_box_1081_669_1436_972.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A28Z%2F-1%2F%2F3aadce592fffe52ce1143feca69d02eaa3e4c68959e155d3a386814094e6c10c" alt="Image" width="21%" /></div>


That’s not good, given that a memory load is bound to have a higher latency than a simple FMA, and given that we know our kernel should be compute bound. We see this effect when looking at the profiler’s sampling of warp states. This quantifies how many cycles were spent in each state per executed instruction: $ ^{35} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//18a28b73-c0e0-458a-af99-0cdc09d35671/markdown_0/imgs/img_in_chart_box_234_249_991_562.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A33Z%2F-1%2F%2F5f58c80e27f1b84eae2cdd9d6045b4845e9dcc634b5907c375f44f0b2a7f9c39" alt="Image" width="44%" /></div>


The meaning of the states is documented in the Kernel Profiling Guide. For Stall MIO Throttle it reads:

Warp was stalled waiting for the MIO (memory input/output) instruction queue to be not full. This stall reason is high in cases of extreme utilization of the MIO pipelines, which include special math instructions, dynamic branches, as well as shared memory instructions

We’re not using special math instructions, nor dynamic branches, so it’s clear that we’re stalling waiting for our SMEM accesses to return. So how do we make our kernel issue less SMEM instructions? One way is to have each thread compute more than one output element, which allows us to perform more of the work in registers and relying less on SMEM.

34. LDS are shared memory loads. FMA is our fused multiply add. IADD3 is a “3 input integer addition”, which we need for moving the pointers along the K dimension.

35. Stall Not Selected means that the warp was eligible to be scheduled, but the scheduler selected another eligible warp instead. This adds evidence to our earlier hypothesis that occupancy is currently not a problem.

## Kernel 4: 1D Blocktiling for Calculating Multiple Results per Thread

So this next kernel works like our last kernel, but adds a new inner loop, for calculating multiple C entries per thread. We now use a SMEM cache size of BM*BK + BN*BK = 64*8 + 64*8 = 1024 floats, for a total of 4KB per block. Below a visualization. I have highlighted two of the threads and the values they access in the inner loop in orange and red.

<div style="text-align: center;"><div style="text-align: center;">outer loop</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//18a28b73-c0e0-458a-af99-0cdc09d35671/markdown_2/imgs/img_in_image_box_239_112_994_1084.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A35Z%2F-1%2F%2F454fe1d87b98d64b11fa0dd9384a6e054c69a85d8f66cde97b5a627ebadb8587" alt="Image" width="44%" /></div>


dotIdx=0
Each warp (=32 threads)
calculates a 2D section of C

All of the important changes for this kernel happen in the inner loop. The loading for GMEM to SMEM stays largely the same as before. Let's have a look: $ ^{36} $

// allocate thread-local cache for results in registerfile
float threadResults[TM] = {0.0};

// outer loop over block tiles
for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches (same as before)
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();

    // advance blocktile for outer loop
    A += BK;
    B += BK * N;

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
        // we make the dotproduct loop the outside loop, which facilitates
        // reuse of the Bs entry, which we can cache in a tmp var.
        float Btmp = Bs[dotIdx * BN + threadCol];
        for (uint resIdx = 0; resIdx < TM; ++resIdx) {
            threadResults[resIdx] +=
                As[(threadRow * TM + resIdx) * BK + dotIdx] * Btmp;
        }
        __syncthreads();
    }
}

This kernel achieves ~8600 GFLOPs, 2.2x faster than our previous kernel. Let's calculate how many memory accesses each thread performed in our previous kernel, where each thread calculated one result:

- GMEM: K/32 iterations of outer loop  $ * $ 2 loads

• SMEM: K/32 iterations of outer loop * BLOCKSIZE (=32) * 2 loads

• Memory accesses per result: K/16 GMEM, K*2 SMEM

And for our new kernel, where each thread calculates eight results:

- GMEM: K/8 iterations of outer loop  $ * $ 2 loads

- SMEM: K/8 iterations of outer loop * BK (=8) * (1 + TM (=8))

• Memory accesses per result: K/32 GMEM, K*9/8 SMEM

As expected, we now spend much fewer cycles per instruction stalling due to memory pressure: $ ^{37} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_0/imgs/img_in_chart_box_233_371_991_687.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A19Z%2F-1%2F%2F48e81f88d09410ff81e71bb68ce48fc5b7f255f5e5cc099a5db8f79d2def23b2" alt="Image" width="45%" /></div>


##### Sidenote on Compiler Optimizations

Above we explicitly cached the entry of B into Btmp and reordered the two inner loops for efficiency. If we don't do that, then the code looks like this:

for (uint resIdx = 0; resIdx < TM; ++resIdx) {
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
        threadResults[resIdx] +=
            As[(threadRow * TM + resIdx) * BK + dotIdx] * Bs[dotIdx * BN + threadCol];
    }
}

37. Careful: The axis has changed compared to the previous plot.

Interestingly, this has no adverse effect on performance. This is surprising since our inner two loops now incur BK (=8) * TM (=8) * 2 = 128 SMEM accesses, instead of the previous 72. Looking at the assembly (Godbolt link) has the answer:

// first inner-most loop
ld.shared.f32     %f45, [%r9];
ld.shared.f32     %f46, [%r8];
fma.rn.f32     %f47, %f46, %f45, %f212;
ld.shared.f32     %f48, [%r9+256];
ld.shared.f32     %f49, [%r8+4];
fma.rn.f32     %f50, %f49, %f48, %f47;
ld.shared.f32     %f51, [%r9+512];
ld.shared.f32     %f52, [%r8+8];
fma.rn.f32     %f53, %f52, %f51, %f50;
ld.shared.f32     %f54, [%r9+768];
ld.shared.f32     %f55, [%r8+12];
fma.rn.f32     %f56, %f55, %f54, %f53;
ld.shared.f32     %f57, [%r9+1024];
ld.shared.f32     %f58, [%r8+16];
fma.rn.f32     %f59, %f58, %f57, %f56;
ld.shared.f32     %f60, [%r9+1280];
ld.shared.f32     %f61, [%r8+20];
fma.rn.f32     %f62, %f61, %f60, %f59;
ld.shared.f32     %f63, [%r9+1536];
ld.shared.f32     %f64, [%r8+24];
fma.rn.f32     %f65, %f64, %f63, %f62;
ld.shared.f32     %f66, [%r9+1792];
ld.shared.f32     %f67, [%r8+28];
fma.rn.f32     %f212, %f67, %f66, %f65;
// second inner-most loop
ld.shared.f32     %f68, [%r8+32];
fma.rn.f32     %f69, %f68, %f45, %f211;
ld.shared.f32     %f70, [%r8+36];
fma.rn.f32     %f71, %f70, %f48, %f69;
ld.shared.f32     %f72, [%r8+40];
fma.rn.f32     %f73, %f72, %f51, %f71;
ld.shared.f32     %f74, [%r8+44];
fma.rn.f32     %f75, %f74, %f54, %f73;
ld.shared.f32     %f76, [%r8+48];
fma.rn.f32     %f77, %f76, %f57, %f75;
ld.shared.f32     %f78, [%r8+52];
fma.rn.f32     %f79, %f78, %f60, %f77;
ld.shared.f32     %f80, [%r8+56];
fma.rn.f32     %f81, %f80, %f63, %f79;

ld.shared.f32 %f82, [%r8+60];
fma.rn.f32 %f211, %f82, %f66, %f81;
// ... continues like this for inner-loops 3-8 ...

The compiler unrolls both loops $ ^{38} $ and then eliminates the repeated SMEM loads of the Bs entries, so we end up with the same amount of SMEM accesses as our optimized CUDA code.

When the PTX is compiled to SASS, the SMEM loads from Bs are vectorized: $ ^{39} $

LDS R26, [R35.X4+0x800] // a 32b load from As
LDS.128 R8, [R2] // a 128b load from Bs
LDS.128 R12, [R2+0x20]
LDS R24, [R35.X4+0x900]
LDS.128 R20, [R2+0x60]
LDS R36, [R35.X4+0xb00]
LDS.128 R16, [R2+0x40]
LDS.128 R4, [R2+0x80]
LDS R38, [R35.X4+0xd00]

#### Areas of Improvement: Arithmetic Intensity

Our current kernel still suffers from the same stalling-for-memory problem as kernel 3, just to a lesser extent. So we’ll just apply the same optimization again: computing even more results per thread. The main reason this makes our kernel run faster is that it increases arithmetic intensity. $ ^{40} $ Below I tried to make it more immediately obvious why calculating more results per thread raises arithmetic intensity: $ ^{41} $

 $ ^{38} $. The compiler can unroll them since the loop count is known at compile time.

39. This already hints at an optimization we'll perform later: Transposing AS such that we can also vectorize those loads.

40. Defined as the number of FLOPs executed per byte transferred (load + store!) between GMEM and SMEM.

Calculating 1 result per thread requires:

- 7 loads from A

-7 loads from B

-1 load & 1 store to C

 $ \Rightarrow $ 15 loads & 1 store per result

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_809_115_971_271.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2F744722cc7079fadb4a798f982cdbde46e184288e3317fcdc98872e383f8501f1" alt="Image" width="9%" /></div>


<div style="text-align: center;"><div style="text-align: center;">B</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_590_328_751_489.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2Ff2d4c933c5416f0fb51558d7a27fd8accefd0b60e20c38b6a4047763ca81e9d5" alt="Image" width="9%" /></div>


<div style="text-align: center;"><div style="text-align: center;">A</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_806_326_970_483.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2F2ba90c0333fd909f82f1f8a31f4d86f6bf8a4695a9ee1e3b09e2957a108bfe1a" alt="Image" width="9%" /></div>


<div style="text-align: center;"><div style="text-align: center;">C</div> </div>


Calculating 4 results per thread requires:

- 14 loads from A

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_805_564_967_724.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A23Z%2F-1%2F%2Fa73c95e5861944b62da6880b5e0f4424547ba48e7e42b816142a7d61444bfe52" alt="Image" width="9%" /></div>


-14 loads from B

-4 loads & 4 stores to c

<div style="text-align: center;"><div style="text-align: center;">B</div> </div>


 $ \Rightarrow $ 8 loads & 1 store per result

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_586_780_747_938.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A24Z%2F-1%2F%2Fce4b01535cc316b81222f5fe37ab82d84462ce53069dbceb4620f9de43384977" alt="Image" width="9%" /></div>


<div style="text-align: center;"><div style="text-align: center;">A</div> </div>


41. It's more efficient to calculate a square of results per thread than a column of results because we can share more of the inputs:

Calculating 4 results per thread requires:

- 28 loads from A

- 7 loads from B

- 4 loads & 4 stores to C

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_804_777_965_933.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A24Z%2F-1%2F%2F66577c6b561b993bb7627eba2893690cfbb4311d2ec0b934ab3ef4d85f2a585f" alt="Image" width="9%" /></div>


⇒ 9.75 loads & 1 store per result

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_1360_173_1445_257.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A24Z%2F-1%2F%2Fb91618798389b6ebdf555fc8968371ea4db64644a2f50bfc0316eb22c079f09b" alt="Image" width="5%" /></div>


<div style="text-align: center;"><div style="text-align: center;">B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">c</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_1251_280_1337_368.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A24Z%2F-1%2F%2F8171531bc319a9875435183a33e40a2502fa20152fb1f7a3992be4492d3a9bd7" alt="Image" width="5%" /></div>


<div style="text-align: center;"><div style="text-align: center;">A</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//90720762-49ad-40d2-ad8f-9afad2a04f0e/markdown_3/imgs/img_in_image_box_1359_279_1445_363.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A24Z%2F-1%2F%2Fa67c754f20813d1de5933b8e5f1edbb6407a9601e54324a880c6d3c01a6b1090" alt="Image" width="5%" /></div>


<div style="text-align: center;"><div style="text-align: center;">C</div> </div>


In conclusion, all our kernels perform the same number of FLOPs, but we can reduce the number of GMEM accesses by calculating more results per thread. We'll continue optimizing arithmetic intensity for as long as we're still memory bound.

## Kernel 5: Increasing Arithmetic Intensity via 2D Blocktiling

The basic idea for kernel 5 will be to compute a grid of  $ 8*8 $ elements of C per thread. The first stage of the kernel is for all threads to work together to populate the SMEM cache. We'll have each thread load multiple elements. This code looks like so: $ ^{42} $

for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
    As[(innerRowA + loadOffset) * BK + innerColA] =
        A[(innerRowA + loadOffset) * K + innerColA];
}
for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
    Bs[(innerRowB + loadOffset) * BN + innerColB] =
        B[(innerRowB + loadOffset) * N + innerColB];
}
__syncthreads();

Now that the SMEM cache is populated, we have each thread multiply its relevant SMEM entries and accumulate the result into local registers. Below I illustrated the (unchanged) outer loop along the input matrices, and the three inner loops for the dot product and the TN and TM dimension:

42. Here's a graphical representation of the GMEM loading:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c8002abf-81e6-47b7-8792-779811095617/markdown_0/imgs/img_in_image_box_1078_389_1432_676.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A52Z%2F-1%2F%2F6763c23a346b7dab797528fdf40758a2540860f6ec4ea99ceaa052b1a2775316" alt="Image" width="21%" /></div>


Load-Tile spans full width of As for optimal GMEM coalescing

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c8002abf-81e6-47b7-8792-779811095617/markdown_1/imgs/img_in_image_box_236_109_989_1084.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A54Z%2F-1%2F%2Fc50e265461193bedfa09945ea2adfd227c9de3149b2a75171c54a63091b68047" alt="Image" width="44%" /></div>


/
(threadRow=2, threadCol=0)

The interesting parts of the code look like this: $ ^{43} $

// allocate thread-local cache for results in registerfile
float threadResults[TM * TN] = {0.0};
// register caches for As and Bs
float regM[TM] = {0.0};
float regN[TN] = {0.0};

// outer-most loop over block tiles
for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    // populate the SMEM caches
    for (uint loadOffset = 0; loadOffset < BM; loadOffset += strideA) {
        As[(innerRowA + loadOffset) * BK + innerColA] = A[(innerRowA + loadOffset) * K + innerColA];
    }
    for (uint loadOffset = 0; loadOffset < BK; loadOffset += strideB) {
        Bs[(innerRowB + loadOffset) * BN + innerColB] = B[(innerRowB + loadOffset) * N + innerColB];
    }
    __syncthreads();

    // advance blocktile
    A += BK; // move BK columns to right
    B += BK * N; // move BK rows down

    // calculate per-thread results
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
        // load relevant As & Bs entries into registers
        for (uint i = 0; i < TM; ++i) {
            regM[i] = As[(threadRow * TM + i) * BK + dotIdx];
        }
        for (uint i = 0; i < TN; ++i) {
            regN[i] = Bs[dotIdx * BN + threadCol * TN + i];
        }
        // perform outer product on register cache, accumulate
        // into threadResults
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
            for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
                threadResults[resIdxM * TN + resIdxN] += regM[resIdxM] * regN[resIdxN];
        }
    }
}

43. Godbolt link

}
}
}
_syncthreads();

In the inner loop, we can reduce the number of SMEM accesses by making dotIdx the outer loop, and explicitly loading the values we need for the two inner loops into registers. Below is a drawing of the dotIdx loop across time, to visualize which SMEM entries get loaded into thread-local registers at each step: $ ^{44} $

Unrolled dotIdx loop:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c8002abf-81e6-47b7-8792-779811095617/markdown_3/imgs/img_in_image_box_243_433_946_651.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A35%3A58Z%2F-1%2F%2F262113e376d5608f6ad94b10a4accaf04c13e8fa18c7c5531c0331c03ca4442b" alt="Image" width="41%" /></div>


at each timestep, load the 4 relevant As&Bs entries into regM and regN registers, and accumulate outer product into threadResults.

Benefit: We only issue 16 SMEM loads in total

Resulting performance: 16TFLOPs, another 2x improvement. Let's repeat the memory access calculation. We're now calculating  $ TM \times TN = 8 \times 8 = 64 $ results per thread.

- GMEM: K/8 (outer loop iters) * 2 (A+B) * 1024/256 (size SMEM/num Threads) loads

• SMEM: K/8 (outer loop iters) * 8 (dotIdx) * 2 (A+B) * 8 loads

• Memory accesses per result: K/64 GMEM, K/4 SMEM

44. I had to reduce some dimensions to make it easier to draw. In the kernel: BK=TM=TN=8.

Slowly performance is reaching acceptable levels, however, warp stalls due to memory pipeline congestion are still too frequent. For kernel 6 we’ll take two measures to try to improve that: Transposing As to enable auto-vectorization of SMEM loads, and promising the compiler alignment on the GMEM accesses.

##### Kernel 6: Vectorize SMEM and GMEM Accesses

The first optimization that I already hinted at earlier is to transpose As. This will allow us to load from As using vectorized SMEM loads (LDS.128 in SASS). Below the same visualization of the three inner loops as for kernel 5, but now with As transposed in memory:

inner loops: dotIdx, resIdxM, resIdxN

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3920291c-bab5-4b8e-800f-7cd4964e25a9/markdown_1/imgs/img_in_image_box_242_160_983_928.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A21Z%2F-1%2F%2F91a69c83040eefd3f01d4ad1dfd4e4b04049e7855cb327d1ed5af09752fc4583" alt="Image" width="44%" /></div>


Only change to previous kernel: Now populating regM from As can also be done using a vectorized SMEM load, just like it already had been for regN

Looking at the assembly $ ^{45} $ we see that loading As into the registers, which used to be a 32b LDS load, is now also a 128b LDS.128 load, just like it had already been for Bs. This gives us a 500GFLOPs speedup, or ~3%.

Next, we'll vectorize all loads and stores from/to GMEM using vector datatypes, namely float4.

The code looks like this: $ ^{46} $

float4 tmp =
    reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
// transpose A during the GMEM to SMEM transfer
As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

reinterpret_cast<float4 *(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *(&B[innerRowB * N + innerColB * 4])[0];
__syncthreads();

This leads to the 32b GMEM load instructions (LDG.E and STG.E) being replaced with 128b counterparts (LDG.E.128 and STG.E.128). Initially, I was confused as to why running this:

reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
    reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];

would be any faster than just manually unrolling the access (or using pragma unroll):

45. Godbolt link

Bs[innerRowB * BN + innerColB * 4 + 0] = B[innerRowB * N + innerColB * 4 + 0];
Bs[innerRowB * BN + innerColB * 4 + 1] = B[innerRowB * N + innerColB * 4 + 1];
Bs[innerRowB * BN + innerColB * 4 + 2] = B[innerRowB * N + innerColB * 4 + 2];
Bs[innerRowB * BN + innerColB * 4 + 3] = B[innerRowB * N + innerColB * 4 + 3];

46. Godbolt link for the full kernel

Shouldn't the compiler just be able to coalesce the 2nd version and also generate 128b loads? I think the reason is that the compiler has no way to verify that the float* B pointer that is passed to the kernel is 128b aligned, which would be a requirement for using LDG.E.128. So the reinterpret_cast's only purpose is to promise the compiler that the float* B pointer will be aligned. $ ^{47} $

Kernel 6 achieves 19TFLOPs. The profiler still shows a bunch of problem areas and optimization opportunities: We're running into shared-memory bank conflicts (which cuBLAS avoids), our occupancy is higher than necessary, and we haven't implemented any double buffering (which the CUTLASS docs seem to suggest is pretty useful).

But before we get to those, let's cover some more low-hanging fruit: Autotuning the kernel's parameters.

#### Kernel 9: Autotuning $ ^{48} $

We’ve accumulated a total of five template parameters:

• BM, BN and BK, which specify how much data we cache from GMEM into SMEM.

- TM and TN, which specify how much data we cache from SMEM into the registers.

For kernel 6, these were set to BM=BN=128 and BK=TM=TN=8. I wrote a bash script that searches through all sensible combinations and benchmarks their runtime. This required me to make sure that:

1. I knew which parameter combinations were sensible, and skip those that weren't. $ ^{49} $

2. The kernel implementation was correct for the ~400 different hyperparameter settings that remained.

The necessary modifications to the code ended up taking quite some time to implement.

47. Compare this to SMEM loads, where the compiler automatically generates vectorized loads because that memory is not user-managed.

48. I skipped kernels 7 and 8, which I wrote while figuring out how to best eliminate shared memory bank conflicts. They eliminate the conflicts but were overall still slower, so I won't cover them here.

49. Example of a non-sensible configuration: I wanted to vectorize all SMEM loads, hence BM * BK (the size of As) needed to be divisible by 4 * NUM_THREADS, as each thread in the block issues a 4-wide load during each iteration of the GMEM to SMEM loading loop.

It turns out that the optimal parameters vary quite a bit depending on the GPU model.⁵⁰ On my A6000, BM=BN=128 BK=16 TM=TN=8 increased performance by 5%, from 19 to 20 TFLOPs. On an A100 SMX4 40GB, that same configuration reached 12 TFLOPs, 6% worse than the optimal setting found by the autotuner (BM=BN=64 BK=16 TM=TN=4), which reached 12.6 TFLOPs.⁵¹

I can’t explain why these specific parameters end up producing the optimal performance. Autotuning works, every high-performance library uses it, but it also feels very unsatisfying.⁵²

### Kernel 10: Warptiling

Currently, our loop structure looks like this:

BLOCKTILING

Loop1: Each block loops along K

Memory: Move chunks from GMEM to SMEM

Loop2: Each thread loops along BK

THREADTILING

Memory: Move chunks from SMEM to Reg

COMPUTE

Loop3&Loop4: Calculate outer product of Reg content

Memory: Move scalars from Reg into CUDA cores

We’ll now add another hierarchy of tiling, in between our blocktiling and threadtiling loops: warptiling. Warptiling is somewhat confusing initially since unlike blocks and threads, warps don’t show up anywhere in the CUDA code explicitly. They are a hardware feature that has no direct analog in the scalar CUDA-software world. We can calculate a given thread’s warpId as warpId = threadId  $ \times $ x  $ \div $ warpSize, where warpSize is a built-in variable that is equal to 32 on any CUDA GPU I’ve ever worked with.

Warps are relevant for performance since (among other reasons):

50. I guess that's why compilers like Triton provide routines for autotuning. I wonder how this works for cuBLAS, they probably store a precomputed mapping from {GPU type, matrix size, dtype, ...} to the optimal GEMM implementation inside the cuBLAS binary.

51. The A100 has worse fp32 performance than the A6000, which is why the FLOPs numbers are lower (cuBLAS reaches 14.7 TFLOPs on the A100). Nvidia rates the A100 at 19.5 TFLOPs and the A6000 at 38.7 TFLOPs.

52. I'm sure that with enough time, enough access to low-level performance counters and some facetime with Nvidia engineers, I'd eventually figure it out. It's good have a strong belief that computers can be understood.

- Warps are the unit of scheduling that is mapped to the warp-schedulers that are part of the SM. $ ^{53} $

- Shared-memory bank conflicts (I'll cover those in a future post) happen only between threads that are in the same warp.

- There's a register cache on recent GPUs, and tighter threading gives us more register cache locality.

Warptiling is elegant since we now make explicit all levels of parallelism:

• Blocktiling: Different blocks can execute in parallel on different SMs.

- Warptiling: Different warps can execute in parallel on different warp schedulers, and concurrently on the same warp scheduler.

- Threadtiling: (a very limited amount of) instructions can execute in parallel on the same CUDA cores (= instruction-level parallelism aka ILP).

The warptiling looks like this in the CUDA code: $ ^{54} $

// dotIdx loops over contents of SMEM
for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
    // populate registers for this thread's part of the warptile
    for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
        for (uint i = 0; i < TM; ++i) {
            regM[wSubRowIdx * TM + i] =
                As[(dotIdx * BM) + warpRow * WM + wSubRowIdx * WSUBM + threadRowInWarp * TM + i];
        }
    }
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
        for (uint i = 0; i < TN; ++i) {
            regN[wSubColIdx * TN + i] =
                Bs[(dotIdx * BN) + warpCol * WN + wSubColIdx * WSUBN + threadColInWarp * TN + i];
        }
    }
}
// execute warptile matmul. Later this will map well to
// warp-wide matrix instructions, executed on tensor cores.

53. On my A6000, there are four warp schedulers in each SM. This is how I imagine this looks:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//02fe2564-f088-4f24-bf17-2c996edba40b/markdown_1/imgs/img_in_image_box_1077_186_1437_460.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A24Z%2F-1%2F%2F4930a42578a813f68907da21d1acec8279627655e3c5ac241ca6a2fa5fc550c0" alt="Image" width="21%" /></div>


54. Godbolt link.

for (uint wSubRowIdx = 0; wSubRowIdx < WMITER; ++wSubRowIdx) {
    for (uint wSubColIdx = 0; wSubColIdx < WNITER; ++wSubColIdx) {
        // calculate per-thread results with register-cache locality
        for (uint resIdxM = 0; resIdxM < TM; ++resIdxM) {
            for (uint resIdxN = 0; resIdxN < TN; ++resIdxN) {
                threadResults[(wSubRowIdx * TM + resIdxM) * (WNITER * TN) + (wSubColIdx * TN) + resIdxN] +=
                regM[wSubRowIdx * TM + resIdxM] *
                regN[wSubColIdx * TM + resIdxN];
            }
        }
    }
}

I tried my best to visualize all three levels of tiling below, although the structure is getting quite complex. $ ^{55} $ Each warp will compute a chunk of size (WSUBN * WNITER) × (WSUBM * WMITER). Each thread computes WNITER * WNITER many chunks of size TM*TN.

55. The CUTLASS docs about efficient GEMMs go even more in-depth into warptiling, and their visualizations are illuminating.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//02fe2564-f088-4f24-bf17-2c996edba40b/markdown_3/imgs/img_in_image_box_247_116_989_1084.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A36%3A28Z%2F-1%2F%2F24d48f6f9a97348e3c7237e6d0b64a45a80263eaa11af5dd9434a1c0e4e9a88c" alt="Image" width="44%" /></div>


Warptiling: Loop over WMITER, WNITER

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53151143-b904-4a6b-8713-58630c9a023e/markdown_0/imgs/img_in_image_box_258_106_973_943.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A39Z%2F-1%2F%2F016e36145ba1adf0afe486d95f7a7db22aeaa44f2630175f9ae178d4548d6e1b" alt="Image" width="42%" /></div>


After loading data into the thread-local registers each thread accumulates the outer product

Each Thread: Loop over WMITER, WNITER, TM, TN

Send from

Registerfile

to CUDA cores

for computation

Outerproducts expose lots of instruction-level parallelism (ILP)

Here we compute 4 of them, using the scalar CUDA cores

Each Thread

After autotuning the parameters, performance improves from 19.7 TFLOPs to 21.7 TFLOPs on an A100.

Here's a plot that compares our warptiling kernel against cuBLAS across increasing matrix sizes: $^{56}$56. I generated this plot on an A100, which is why the absolute FLOPs numbers are different.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53151143-b904-4a6b-8713-58630c9a023e/markdown_2/imgs/img_in_chart_box_239_113_984_524.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A40Z%2F-1%2F%2F893f5f489b04d7a7ff8fec47cf825dc7196c7dabf1f779c7a9cc631e6bb2f6d2" alt="Image" width="44%" /></div>


At dimensions 2048 and 4096, our measured FLOPs are only a few percentage points slower than cuBLAS. However, for smaller matrices, we’re doing poorly in comparison to Nvidia’s library! This happens because cuBLAS contains not one single implementation of SGEMM, but hundreds of them.  $ {}^{57} $ At runtime, based on the dimensions, cuBLAS will pick which kernel to run.  $ {}^{58} $ I traced the cuBLAS call and these are the kernels it’s calling at each size:  $ {}^{59} $



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Matrix size</td><td style='text-align: center; word-wrap: break-word;'>Name</td><td style='text-align: center; word-wrap: break-word;'>Duration</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_32x32_sliced1x4_nn</td><td style='text-align: center; word-wrap: break-word;'>15.295  $ \mu s $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_64x32_sliced1x4_nn followed by splitKreduce_kernel</td><td style='text-align: center; word-wrap: break-word;'>12.416  $ \mu s $ + 6.912  $ \mu s $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>512</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_32x32_sliced1x4_nn</td><td style='text-align: center; word-wrap: break-word;'>41.728  $ \mu s $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1024</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_128x64_nn</td><td style='text-align: center; word-wrap: break-word;'>165.953  $ \mu s $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_128x64_nn</td><td style='text-align: center; word-wrap: break-word;'>1.247 ms</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">57. There's a reason I guess for why the library is 500MB of compiled code. To print all the kernels: cuobjdump --list-text <cublas location>.</div> </div>


58. I launched matmuls for square matrices on all dimensions up to 4096 and found 16 different SGEMM kernels. Here's a script for finding the kernel that was launched by cuBLAS (h/t Horace He).

59. I used the Nsight Systems CLI for this.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Matrix size</td><td style='text-align: center; word-wrap: break-word;'>Name</td><td style='text-align: center; word-wrap: break-word;'>Duration</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>ampere_sgemm_128x64_nn</td><td style='text-align: center; word-wrap: break-word;'>9.290 ms</td></tr></table>

At dimension 256 it calls two kernels: a matmul kernel followed by a reduction kernel. $ ^{60} $ So if we were trying to write a high-performance library that works for all shapes and sizes we would have specializations for different shapes, and at runtime dispatch to the one that's the best fit.

I also want to report a negative results: For this kernel, I additionally implemented an optimization called thread swizzling. This technique assumes that threadblocks are launched in order of increasing blockIdx, and optimizes the mapping of blockIdx to C chunks in a way that should increase L2 locality. $ ^{61} $ This Nvidia post has more info and visualizations. It didn't increase performance, presumably because L2 hit rate is already fairly high at 80%, so I ended up removing the swizzling code. $ ^{62} $

It makes sense to move the loop over BK towards the outside, since it follows our maxim of “load some data, then do as much work on that data as possible”. It further means that all computation that happens inside the BK loop will be independent and can be parallelized (for example using ILP).

We can now also start prefetching the data necessary for the next loop iteration already, a technique called double buffering.

#### Work in Progress: Kernel 11

If I get back to working on this post, here's what I'll look at next:

1. Double buffering, for better interleaving of computation and memory loading. For now, see CUTLASS Pipelining. In CUTLASS, double buffering is done on two levels: GMEM $\Rightarrow$ SMEM, and SMEM $\Rightarrow$ Registerfile.

60. Split-K refers to partitioning the K-dimension across multiple threadblocks. This means that each block will only compute part of the chunk of C, and cuBLAS follows up with a reduce kernel to accumulate the final result. This requires some extra memory space to store the intermediate results before the reduction. I imagine this looks like so (but I'm uncertain here):

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53151143-b904-4a6b-8713-58630c9a023e/markdown_3/imgs/img_in_image_box_1091_399_1444_747.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A34%3A40Z%2F-1%2F%2Fdeb79adc8dc31242c505e03f2916139c2200e976270d2f3e5ac8bd841f912c45" alt="Image" width="20%" /></div>


The two blocks need to synchronize when writing into the C result matrix (presumably using atomics)

61. Remember that L2 is a cache for global memory that exists once for the whole GPU.

62. The commit is here if anyone is interested.

o In Hopper, new instructions were introduced for warp specialization, for example for having some warp use fewer registers than others. This, in combination with special instructions to load directly from GMEM into SMEM without first going through the registers, can be used to reduce register pressure.

2. Getting rid of SMEM bank conflicts. This can be done by optimizing the data layout in SMEM.

3. Better understanding the GEMM kernels that are implemented in Triton, by looking at the generated PTX.

## Conclusion

Writing this post was a similar experience to my previous post on optimizing SGEMM on CPU: Optimizing SGEMM iteratively is one of the best ways to deeply understand the performance characteristics of the hardware. For writing the CUDA programs I was surprised by how easy it was to implement the code once I had made a good visualization of how I wanted the kernel to work.

Also: Powerlaws are everywhere. It took me two weekends to write the first 6 kernels which reach 80% of peak FLOPs, and then 4 more weekends to do autotuning and warptiling to get to 94%. How much I'm learning while writing this code has also seen diminishing results, hence I'm putting off hunting the last 6% until some future time.

All my code is available on Github.

Lastly, a big thanks to the creators of Godbolt.org (for looking at PTX and SASS assembly) and Excalidraw (for drawing the kernels)! Both of these tools are a joy to use and have helped me learn much faster.

##### Further Resources and References

- I started writing this post because I stumbled over wangzyon's Github repository, first experimenting with his kernels and then rewriting everything from scratch. Also relevant is this Nvidia Blogpost about the CUTLASS library.

Mandatory references: the official CUDA Toolkit Programming Guide and the CUDA Best Practices Guide. The Kernel Profiling Guide contains even more info on low-level hardware details like caches and pipelines, and on the various metrics that can be collected.

- Onur Mutlu is a professor at ETH who uploads his lectures to Youtube. Particularly relevant for this post are Computer Architecture and Acceleration on Heterogeneous Systems.

• Understanding Latency Hiding on GPUs, a Ph.D. thesis that goes in-depth on how to design workloads such that they fully utilize memory bandwidth and computation. It’s from 2016 and hence only covers older GPU architectures. The chapter about warp-synchronous programming is outdated, see using CUDA warp-level primitives.

- Lei Mao (an engineer at Nvidia) has good CUDA content on his blog, including about proper CUDA error handling.

- It seems like there aren't any good official resources for understanding SASS. There is Nvidia's Docs on CUDA binary utilities. More useful might be looking at Open Source SASS assemblers, like Da Yan's turingas.

- I'm collecting examples of readable, yet optimized CUDA code to learn from:

ONNX Runtime's CUDA provider, e.g. their implementation of softmax.

NVIDIA's Open Source CUTLASS library, e.g. their GEMM implementation which uses double-buffering to prefetch the innermost dimension, which is still missing in my kernels.

