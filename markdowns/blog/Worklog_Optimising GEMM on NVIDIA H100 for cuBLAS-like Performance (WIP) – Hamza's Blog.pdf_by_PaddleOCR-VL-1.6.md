# Worklog: Optimising GEMM on NVIDIA H100 for cuBLAS-like Performance (WIP)

12 Jan, 2026

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ebf0f0e9-9c88-4c61-a9d5-17b6a91d3f5c/markdown_0/imgs/img_in_image_box_124_738_164_779.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A24Z%2F-1%2F%2Fa4918576104b8f614169e4a7db212eb93da3042a7e955b0e3cbe6c5a398e43f3" alt="Image" width="3%" /></div>


Work in progress. Please reach out on LinkedIn if you spot any mistakes.

## Introduction

Matrix multiplication sits at the core of modern deep learning. Whether it is transformers, CNNs, or even simple MLPs, everything eventually reduces to GEMM. GPUs are built to run this operation at scale, and libraries like cuBLAS set the performance bar with kernels tuned down to the last instruction.

In this blog I am rebuilding that path from the ground up on the NVIDIA H100. I start with the most basic kernels and gradually layer on optimisations: tiling into shared memory, register blocking, vectorisation, warp tiling, and then Hopper-specific features such as tensor cores, the Tensor Memory Accelerator, and more. This project is inspired by the great work of  $ \underline{\text{Pranjal Shankhdhar}} $ and  $ \underline{\text{Simon Boehm}} $, and I try to build on from there with my own contributions, exploring the full optimisation path while providing a consistent and reproducible repository for replicating results.  $ {}^{1} $

The goal is not just raw speed. It is to see what each change actually buys us, what the profiler tells us at every step, and how a kernel evolves from naive to highly tuned. By the end we will measure

how close hand-rolled CUDA can get to cuBLAS, and whether on fixed matrix sizes we can even edge past it.

The full code is on my GitHub. $ ^{2} $

#### H100 Architecture

Let's get started.

Before we get into the code, it helps to ground ourselves with a clear mental model of the GPU's internal hardware components. Understanding the memory hierarchy within the GPU, the distinction between on-chip and off-chip memory in terms of size and latency, and the new components introduced with the Hopper architecture family will make everything that follows much easier to reason about. I won't discuss the CUDA programming model in this section just yet; instead, I'll introduce concepts incrementally as we move through the kernels, since I like to think of this more as a worklog. This section, then, serves more as a primer. The figure below adapted from Aleksa's  $ \underline{\text{post}} $ with an extension, shows the full architecture in detail.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ebf0f0e9-9c88-4c61-a9d5-17b6a91d3f5c/markdown_2/imgs/img_in_image_box_90_70_1101_1359.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A45Z%2F-1%2F%2Fa1cb59a55e88aa602962a59472074ea1597b3044bf7af6837100dfa2085f315f" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">At the top-level, the H100 is organised into multiple Graphics Processing Clusters (GPCs), we have 8 GPCs in total, and each GPC contains 18 Streaming Multiprocessors (SMs). Each four GPCs connect directly to one L2 partition and the other to a second partition. These SMs hold the main compute units present on the chip along with some "on-chip" memory components. The</div> </div>


SXM of the H100 has 132 SMs (the one I use here), while the PCIe has 114. Should actually be more than 132 SMs since  $ 8 \times 18 = 144 $; however, that 144 corresponds to the full GH100 die. In practice, some SMs are fused off, leaving 132 functional SMs in the SXM variant $ ^{3} $. Here is a more detailed view inside an SM:

Inside the SM, there are four partitions as shown in the illustration above. Each SM contains the following key resources:

- CUDA cores: These handle the standard floating-point operations (FLOPS) and Integer operations (IOPS).

- 128 FP32 (full-precision) CUDA cores, divided logically across the four partitions (32 / partition).

- 64 INT32 cores dedicated to integer and control operations (16 / partition).

- 64 FP64 (double-precision) cores used for high-accuracy compute (16 / partition).

- Fourth-generation Tensor Cores: Each SM includes 4 of these specialised units. They are designed for high-throughput matrix-multiply-accumulate operations and are essential for achieving the peak performance of modern GPU workloads.

- Load/Store (LD/ST) Units: These are responsible for moving data between the SM and the memory hierarchy.

- SFU Units: Handles complex math operations such as  $ \sin $, cos,  $ \sqrt{} $, and exp, offloading this work from the CUDA cores. Each SM partition has its own SFU, enabling these operations to run in parallel with regular arithmetic. If we encounter SASS instructions that begin with MUFU (e.g., MUFU.SQRT, MUFU.EX2), these are executed by the SFUs.

• Dispatch Units: These act as the bridge between the warp schedulers and the execution pipelines. Once a warp scheduler selects a warp and its next instruction, the dispatch unit routes that instruction to the appropriate functional unit within the SM. Each SM partition has its own dispatch unit, allowing multiple instructions from different warps to be issued simultaneously to different execution units.

• Warp Schedulers: Each SM includes four warp schedulers (one per partition), each responsible for issuing instructions to warps — groups of 32 threads (more on that later!). A warp scheduler can issue only one instruction per clock cycle to a single warp. Across the

four partitions, an SM can therefore issue up to four warp instructions per cycle, meaning 128 threads can execute in parallel at any given moment. To keep all schedulers fully utilised, we want enough active warps per block so that none sit idle. This is why we generally avoid launching fewer than 128 threads per block, as it ensures that every scheduler has a warp to work with. $ ^{4} $

Now let's look at the memory hierarchy, where each memory type physically resides within the GPU and how they differ in terms of access latency. Once again I will adapt the pyramid figure from Aleksa's  $ \underline{\text{post}} $.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//03b40712-33cc-4e92-b740-d7cca08112c3/markdown_0/imgs/img_in_chart_box_144_472_1047_939.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A29Z%2F-1%2F%2F130d6ed8f47206a2fe72ef2222e0da4ecd01017e45b16dcd17b72d0ceec59477" alt="Image" width="75%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Totals assume 1.83 GHz boost clock and 132 SMs (H100 SXM5)</div> </div>


Let's start from the bottom of the hierarchy and work our way upward, moving from the largest and slowest memories to the smallest and fastest ones.

- Global Memory (GMEM) / Device Memory (VRAM): This is the large off-chip memory sitting on the GPU package, made up of stacked HBM3 DRAM. It is generally not located on the same die as the SMs, though in modern data centre GPUs like the H100, it resides on a shared  $ \underline{\text{interposer}} $ alongside the GPU die to reduce latency and increase bandwidth. It uses Dynamic RAM (DRAM) cells, which are slower but denser than the Static RAM (SRAM) used in caches and registers. This memory offers the highest capacity - for instance, the H100 provides 80 GiB ( $ \approx $ 687 billion bits), but also the highest latency,  $ \approx $ 500 clock cycles. Every SM accesses global memory through the L2 cache, and it serves as the backing store for all tensors/matrices. It is used to implement the GMEM of the CUDA programming model (Which we will talk about later) and to store register data that spills from the register file in the local memory.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//03b40712-33cc-4e92-b740-d7cca08112c3/markdown_1/imgs/img_in_image_box_97_85_1094_723.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A31Z%2F-1%2F%2F0505a3c25c96e330dca8ffc4fb02babf862ecef77a5ab175896ddfe5d2d5b74d" alt="Image" width="83%" /></div>


- L2 Cache: Above global memory sits the L2 cache, a large on-chip cache (made out of SRAM) shared across all SMs. It serves as the main bridge between the compute cores and the slower off-chip HBM, caching recently accessed data to reduce latency. It is physically partitioned into two parts; each SM connects directly to one partition and indirectly to the other through the crossbar.

- Distributed Shared Memory (DSMEM): This is new in the memory hierarchy. DSMEM allows multiple thread blocks to share data directly across SMs within the same GPC. It extends traditional shared memory beyond a single SM, enabling cooperation between up to 16 blocks in a thread block cluster. It offers lower latency than L2 but higher than per-SM shared memory and L1 obviously.

• Shared Memory (SMEM) & L1 Cache: I put these together since they co-exist on the same physical storage on-chip. They are again made out of SRAM cells, making them very fast with much lower latency and higher bandwidth than the other memory types below in the pyramid. They both have a maximum total size of 256 KiB with 31 TB/s of memory bandwidth. The L1 data cache is accessed by the LD/ST units of the SM. These 256 KiB can be configurable, by trading off a larger shared memory for a smaller L1 cache or vice versa. There is, however, a maximum of up to 228 KiB to assign for the shared memory, as we still need to have enough memory reserved for the L1 cache.

• Register Memory (RMEM): Finally, at the lowest level of the memory hierarchy and at the top of our pyramid are the registers, which store the values manipulated by a single thread $ ^{6} $. They are extremely fast, with effective bandwidths on the order of 124 TB/s and a latency of roughly one clock cycle. If a thread’s register usage exceeds the available register file, the compiler will spill values into local memory, which resides in global memory and is therefore much slower. As with CPU programming, registers are not directly manipulated at the CUDA C/C++ level. They are only visible in PTX and ultimately allocated by ptxas during compilation (see Compilation Story below). One of the compiler’s goals is to keep register usage per thread low enough to allow more thread blocks to reside simultaneously on an SM, since high register pressure reduces occupancy.

- Tensor Memory Accelerator (TMA): Introduced with the Hopper architecture, it enables asynchronous data transfers between global memory and shared memory, as well as between shared memories within a thread block cluster. It also automatically performs swizzling to prevent shared memory bank conflicts, abstracting away the complex data movement and layout patterns that developers previously had to manage manually.

#### Compilation Story

The journey of a CUDA program from source code to final execution is governed by a multi-stage compilation process orchestrated by the NVCC compiler driver. The NVCC compiler driver orchestrates the process, splitting the program into Host Code (CPU) and Device Code (GPU).

The Device Code is first compiled into PTX (Parallel Thread Execution) pronounced as "pee-tee-ecks" (or at least I do :)). PTX is NVIDIA's Virtual ISA (Instruction Set Architecture), which provides an architecture-independent, intermediate representation (IR) of the code. The ptxs assembler then takes the PTX code, performs necessary optimisations, and translates it into the Native ISA known as SASS (Streaming ASsembler). This is the lowest-level format in which human-readable code can be written. The SASS code, along with some other metadata are packaged into a CUBIN (CUDA Binary), which is the executable container for a specific GPU architecture. Finally, NVCC bundles one or more CUBINs together with the original PTX into a Fat Binary, which is then embedded inside the final executable alongside the CPU binary code.

The inclusion of PTX is crucial for forward compatibility: if the Fat Binary runs on a

future GPU lacking a matching CUBIN, the runtime performs Just-In-Time (JIT) compilation using the embedded PTX to generate the necessary SASS, ensuring execution. We will analyse the PTX and SASS in kernels 2 and 5 to see why they are useful.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//03b40712-33cc-4e92-b740-d7cca08112c3/markdown_3/imgs/img_in_image_box_114_219_1072_816.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A34Z%2F-1%2F%2Fc45fd5db6b51a92acc96e49198fd8d2b120cf7157734c90009a2d4678384c0ab" alt="Image" width="80%" /></div>


Now that we’ve built a solid mental model, let’s wrap up this section with a complete visualisation of the H100 architecture, bringing together everything we’ve discussed into perspective.

Compute Units (SMs)

Memory Controllers

Interconnects & Control

High-Speed Hub

NVLink Interfaces

H100 Full GPU with 144 SMs

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//aafc1cf3-39ff-4028-9106-1e685f5b873b/markdown_0/imgs/img_in_image_box_91_242_1099_681.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A54Z%2F-1%2F%2F76e340ba035590069492a7a278892b5912829ad434d50e7b52e5bb26bc5a00ac" alt="Image" width="84%" /></div>


#### Kernel 1: Naive

In the CUDA programming model, computation is organised in a two level hierarchy. Each invocation of a CUDA kernel creates a new grid, which consists of multiple blocks. Inside each block there can be up to 1024 threads in total, regardless of whether the threads are arranged in 1D, 2D, or 3D. That is, the product blockDim.x * blockDim.y * blockDim.z <= 1024. All threads in a grid execute the same kernel function, and they rely on thread indices to distinguish themselves and to identify the appropriate portion of the data to process $ ^{7} $. Kernels are written from the perspective of a single thread, following the SIMT (Single Instruction, Multiple Threads) execution model. Hence, CUDA programming is an instance of the SPMD (Single Program, Multiple Data) paradigm.

When a thread inside a kernel calls a  $ \underline{\text{device}} $ function, it executes the function itself. It only knows about the thread that called it. Basically, it is just a normal function like in C++, but happening inside one GPU thread — and you can imagine thousands of these function instances running in parallel.

__global__ functions are the kernels. They are compiled for GPU execution but launched from the CPU (host). A kernel launch creates a grid of blocks, and each thread inside those blocks starts executing the kernel code independently.

All thread blocks operate on different parts of the input, so they can be executed in any arbitrary order. Therefore, we should never make assumptions about the execution order of blocks, or about which thread within a block will execute first.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//aafc1cf3-39ff-4028-9106-1e685f5b873b/markdown_1/imgs/img_in_image_box_91_224_1091_595.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A55Z%2F-1%2F%2Fa4bfedebd09f6fa2e185f9de4d0f733788ea9a2df273e681807db841a199b614" alt="Image" width="84%" /></div>


Connecting our new understanding of the CUDA programming model with our mental model of the underlying hardware, the next diagram visualises the POV of a single thread, showing where it sits within the kernel and hardware, how it interacts with different memory spaces, and how it fits into the overall grid structure. I intentionally left out the L1 and L2 caches since they are hardware managed and not directly controlled by us.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//aafc1cf3-39ff-4028-9106-1e685f5b873b/markdown_1/imgs/img_in_image_box_97_894_1097_1450.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A55Z%2F-1%2F%2F6851a2ab1f5f8626c0a33c22f27295d8e5cfda2f6d45ff71bb089d36789dcb55" alt="Image" width="84%" /></div>


In this first kernel, we will assign each thread in a block (within the grid) to compute exactly one element of C. Each thread takes its own coordinates and loops through the corresponding row of

A across the shared dimension N (I know most official resources use K for this, but I’ve already committed to N across all kernels, so I’ll stick with that for consistency). At the same time, the thread loops down the matching column of B, accumulating the products as it goes. Once the loop is done, the result is written back into C at the same coordinates.

Spoiler alert: doing this 1-1 mapping of thread result to output is not actually the most efficient (if you guessed that, you're right). In later kernels, we will have a single thread compute multiple elements of the output, but let's leave this for now.

Below is a simple visualisation of how this works, including an example from the perspective of a single thread.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//aafc1cf3-39ff-4028-9106-1e685f5b873b/markdown_2/imgs/img_in_image_box_96_547_1102_1439.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A57Z%2F-1%2F%2Fb7cda969175d09e81d8bb07d89a4c5c1d0ddf3ad8b825d8ad748fd7a4571c944" alt="Image" width="84%" /></div>


Let's take an example and assume we are in the block at row 3 and column 3

Here, block $ _{1} $dx.y = 2 and block $ _{1} $dx.x = 2. The block would look something like this

Now, let's also assume that inside this block we are the thread at thread $ _{1} $dx.x = 0 logically operating on row 0 and column 0.

In matrix multiplication, the coordinates of a position indicate which rows and columns we need to take the dot product of

Notice that even though the CUDA programming model supports 2D coordinates  $ (x, y) $, we still launch the block as 1D. In Simon's work (Kernel 2), he mentions that switching from a 2D

launch to a 1D launch plus remapping helps achieve coalesced global memory accesses. The idea is to launch a 1D block and then reinterpret threadIdx.x as a 2D coordinate using % and /.

However, when I tested both approaches, the 1D launch with remapping and a regular 2D launch, I observed identical performance. This initially puzzled me because Simon reported a speedup in his version. The key difference is that Simon’s naive kernel accessed matrix A down a column, which is a non-coalesced pattern, whereas his coalesced kernel accessed A across a row by letting blockIdx.x and threadIdx.x correspond to the row, not the column. This is the opposite of what I do in my version. In my implementation, even the naive kernel already accesses A in a coalesced, row-major fashion, so both versions naturally achieve the same efficiency. Funnily enough, this was probably very basic but it did confuse me for a while because I initially thought the coalescing came from the remapping trick.

So really Simon’s speedup comes from fixing the memory access pattern, not from the 1D versus 2D block layout itself. Since my naive kernel already uses coalesced loads, the launch configuration does not make a difference. I will still use the 1D launch plus remapping approach here because it gives me a natural moment to talk about memory coalescing, and I will also show how his version leads to a non-coalesced pattern. Let’s just define what’s a warp.

Each SM groups threads in a thread block into warps, which are sets of 32 threads. A warp is the unit of scheduling that the warp scheduler can issue instruction for only one warp at a time, and all 32 threads in that warp execute the same instruction in lockstep. Blocks are linearised into a 1D array (row-major order), then split into consecutive groups of 32 threads: warp 0 runs threads 0–31, warp 1 runs 32–63, and so on.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//aafc1cf3-39ff-4028-9106-1e685f5b873b/markdown_3/imgs/img_in_image_box_292_1095_1099_1331.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A58Z%2F-1%2F%2Fb9258119e0607ec0977fa674f8d2d558509302ea59210cf738786a8d4f4d6d31" alt="Image" width="67%" /></div>


The code for this kernel looks like this:

template <const uint BLOCK_SIZE>
__global__ void sgemm_coalesced(const float* __restrict__ A, const float* __restrict__ B, float* __int M, int N, int K, float alpha, float beta) {
    // flattened IDs remapping
    uint row = blockIdx.y * BLOCK_SIZE + (threadIdx.x / BLOCK_SIZE);
    uint column = blockIdx.x * BLOCK_SIZE + (threadIdx.x % BLOCK_SIZE);
}

if (row < M && column < K) {
    float cumulative_sum = 0.0f;
    for (int n = 0; n < N; n++) {
        cumulative_sum += A[row * N + n] * B[n * K + column];
    }
    C[row * K + column] = (alpha * cumulative_sum) + (beta * (C[row * K + column]));
}

The remapping I mentioned happens here. If we had launched the block as two dimensional, we would simply use threadIdx.x and threadIdx.y directly, rather than computing them through threadIdx.x % BLOCK_SIZE and threadIdx.x / BLOCK_SIZE respectively. $ ^{8} $

uint row = blockIdx.y * BLOCK_SIZE + (threadIdx.x / BLOCK_SIZE);
uint column = blockIdx.x * BLOCK_SIZE + (threadIdx.x % BLOCK_SIZE);

Each warp of 32 threads executes the global memory load in parallel, like this:

cumulative_sum += A[row * N + n] * B[n * K + column];

Memory instructions (whether global or shared) may need to be re-issued depending on how addresses are distributed across the warp. Since we haven't introduced shared memory yet (programming wise), let's stay focused on global memory.

When a warp executes a load, the hardware checks if the 32 threads are accessing consecutive memory locations. The best case is when every thread reads consecutive addresses — the hardware can then coalesce all 32 requests into a single transaction.

Global memory sits in device DRAM, and DRAM is accessed in chunks of 32, 64, or 128 bytes. Fewer transactions mean higher efficiency. I'll describe this in terms of FP32 loads (4 bytes per thread). If each thread's 4-byte load required its own 32-byte transaction, throughput would drop by a factor of 8.

For example:

- If thread 0 reads location n, thread 1 reads  $ n + 1 $, thread 2 reads  $ n + 2 $, ... up to thread 31 reading  $ n + 31 $, all 32 loads can be coalesced into a single memory transaction ( $ 4 \times 32 = 128B $).

- If the access pattern is irregular, multiple transactions may be needed, wasting bandwidth and reducing throughput.

Let us analyse the global memory access pattern for this coalesced kernel vs what a non-coalesced kernel would look like:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//119c30af-76e0-40b8-a27b-abdd2b34001a/markdown_1/imgs/img_in_image_box_94_293_1101_1366.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A35%3A47Z%2F-1%2F%2F3d63e1d6d2dd7565dfddab0db14e96d38f82a641c65b42fa61217128408f527e" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Running this kernel we get a throughput of 4.2 TFLOP/s, which comes out to about 8.2% relative to the FP32 cuBLAS kernel performance. We are still very far from what the hardware can theoretically deliver, often referred to as the Speed of Light (SoL) $ ^{9} $. This is expected because we are still early on, and one of the most obvious bottlenecks is the fact that every iteration forces us</div> </div>


to reach out to global memory. As mentioned earlier, accessing GMEM costs roughly 500 cycles, while accessing shared memory (SMEM) costs around 20 to 30 cycles. In the next kernel, we will improve performance by letting threads cooperatively load values from GMEM into SMEM before performing any computation. Once the tile is in SMEM, threads can fetch their operands from there instead of repeatedly going to GMEM. This speeds things up considerably and helps us move closer to higher throughput.

### Kernel 2: Shared Memory Tiling

The logic behind this kernel will be as follows. We will allocate shared memory spaces for loading tiles from A and B, called  $ \text{sharedA} $ and  $ \text{sharedB} $ respectively. The number of elements in each tile will be  $ \text{TILE\_SIZE} $ *  $ \text{TILE\_SIZE} $, which matches the number of threads in each block when we launch the grid with  $ \text{dim3} $  $ \text{blockDim}(32 \times 32) $. This means that, just like before, each thread is responsible for computing a single element of the output. In addition to that, each thread will load two values per tile iteration, one from A and one from B, into shared memory.

I am pointing this out because later we will have kernels where each thread loads more than one element, which requires extra indexing logic to determine where that thread should write inside shared memory. In this kernel we do not need that yet, since each thread loads exactly one element from each matrix, so knowing  $ \text{ty} $ and  $ \text{tx} $ is enough.

This is easier to see visually than in words, so I start with a small example using 4 by 4 matrices A and B to illustrate the idea. After that I will show how the same logic looks inside the actual kernel.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>A00</td><td style='text-align: center; word-wrap: break-word;'>A01</td><td style='text-align: center; word-wrap: break-word;'>A02</td><td style='text-align: center; word-wrap: break-word;'>A03</td><td rowspan="4">@</td><td style='text-align: center; word-wrap: break-word;'>B00</td><td style='text-align: center; word-wrap: break-word;'>B01</td><td style='text-align: center; word-wrap: break-word;'>B02</td><td style='text-align: center; word-wrap: break-word;'>B03</td><td rowspan="4">block_row\n=</td><td style='text-align: center; word-wrap: break-word;'>📐</td><td style='text-align: center; word-wrap: break-word;'>block_column\n→</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>A10</td><td style='text-align: center; word-wrap: break-word;'>A11</td><td style='text-align: center; word-wrap: break-word;'>A12</td><td style='text-align: center; word-wrap: break-word;'>A13</td><td style='text-align: center; word-wrap: break-word;'>B10</td><td style='text-align: center; word-wrap: break-word;'>B11</td><td style='text-align: center; word-wrap: break-word;'>B12</td><td style='text-align: center; word-wrap: break-word;'>B13</td><td style='text-align: center; word-wrap: break-word;'>📐</td><td style='text-align: center; word-wrap: break-word;'>📐</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>A20</td><td style='text-align: center; word-wrap: break-word;'>A21</td><td style='text-align: center; word-wrap: break-word;'>A22</td><td style='text-align: center; word-wrap: break-word;'>A23</td><td style='text-align: center; word-wrap: break-word;'>B20</td><td style='text-align: center; word-wrap: break-word;'>B21</td><td style='text-align: center; word-wrap: break-word;'>B22</td><td style='text-align: center; word-wrap: break-word;'>B23</td><td style='text-align: center; word-wrap: break-word;'>📐</td><td style='text-align: center; word-wrap: break-word;'>📐</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>A30</td><td style='text-align: center; word-wrap: break-word;'>A31</td><td style='text-align: center; word-wrap: break-word;'>A32</td><td style='text-align: center; word-wrap: break-word;'>A33</td><td style='text-align: center; word-wrap: break-word;'>B30</td><td style='text-align: center; word-wrap: break-word;'>B31</td><td style='text-align: center; word-wrap: break-word;'>B32</td><td style='text-align: center; word-wrap: break-word;'>B33</td><td style='text-align: center; word-wrap: break-word;'>📐</td><td style='text-align: center; word-wrap: break-word;'>📐</td></tr></table>

grid dimension = ceil(4, 2), ceil(4, 2)

##### Step 1

// Identify the tile of C this thread block is responsible for (We assume tiles are same size as block)

const uint block_row = blockIdx.y;

const uint block_column = blockIdx.x;

// Calculate position of thread within tile (Remapping from 1-D to 2-D)
const uint ty = threadIdx.x / TILE_SIZE; // (0, TILE_SIZE-1)
const uint tx = threadIdx.x % TILE_SIZE; // (0, TILE_SIZE-1)

Lets say we are interested in C32 which lies in tile (1,1)

block_row = 1 block_column = 1 ty = 1 tx = 1

##### Step 2: Pointer offset logic

B pointer moves to index 2 -> Move to column 2 of B (B[0][2])

C += (block_row * TILE_SIZE * K) + (block_column * TILE_SIZE);

C pointer moves to index 10 -> Top left of the output tile

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//119c30af-76e0-40b8-a27b-abdd2b34001a/markdown_3/imgs/img_in_image_box_139_984_410_1198.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A10Z%2F-1%2F%2F34c7e268540f57b6df4f3a716dc73ce2861fed27b1fc64951cfa15f4e12b917e" alt="Image" width="22%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//119c30af-76e0-40b8-a27b-abdd2b34001a/markdown_3/imgs/img_in_image_box_497_975_1072_1202.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A13Z%2F-1%2F%2F4db332cc4458a7a278a8d3d68bdd3775642a45920ee9cf5880381f8b6c5becc0" alt="Image" width="48%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Each thread will load one element from GMEM, to its position in the SMEM.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>threadIdx.x</td><td style='text-align: center; word-wrap: break-word;'>ty</td><td style='text-align: center; word-wrap: break-word;'>tx</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr></table>

for (int t = 0; t < num_tiles; t++)

Iteration: t = 0

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//119c30af-76e0-40b8-a27b-abdd2b34001a/markdown_3/imgs/img_in_image_box_295_1549_470_1632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A14Z%2F-1%2F%2Fb248fb6c6e2ea596b4a620eb35e68c61a0434aba10671e8aa145e8b27e8ac8e2" alt="Image" width="14%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//119c30af-76e0-40b8-a27b-abdd2b34001a/markdown_3/imgs/img_in_image_box_535_1547_711_1633.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A14Z%2F-1%2F%2F43174eedfb276b30e73fefd375ff7db63126a640c10bbd6edea61a5cbf6c9e12" alt="Image" width="14%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53095d61-7d69-4191-999e-be0278904c8d/markdown_0/imgs/img_in_image_box_292_50_713_148.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A24%3A04Z%2F-1%2F%2F0740c52958321cf0bec6fbd0bf18b0a13c829f4761de88377058ec6cb42b9d88" alt="Image" width="35%" /></div>


<div style="text-align: center;"><div style="text-align: center;">We still need to synchronise to make sure the SMEM tiles are fully ready</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Step 3: Loop over the TILE_SIZE (Shared dim)</div> </div>


for (int i = 0; i < TILE_SIZE; i++) {
    cumulative_sum += sharedA[ty * TILE_SIZE + i] * sharedB[i * TILE_SIZE + tx];
}

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53095d61-7d69-4191-999e-be0278904c8d/markdown_0/imgs/img_in_image_box_161_373_814_529.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A24%3A08Z%2F-1%2F%2Fad348bd72454266b89941d6035db1f3bc82f2b271bda0dbcbf31713d294409e7" alt="Image" width="54%" /></div>


Synchronise all threads to ensure all computations for this tile is complete and avoid race conditions

<div style="text-align: center;"><div style="text-align: center;">Step 4: Advance A & B ptrs to next tile</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53095d61-7d69-4191-999e-be0278904c8d/markdown_0/imgs/img_in_image_box_130_681_1061_924.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A24%3A11Z%2F-1%2F%2Fc763d0e5c931b80d431a7530299f9900bd69b99dda4e54a97b16641048c7967b" alt="Image" width="78%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Repeat steps & repeat same steps</div> </div>


Putting the logic together and applying it to our actual launch configuration, the kernel now looks like this.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//53095d61-7d69-4191-999e-be0278904c8d/markdown_2/imgs/img_in_image_box_102_73_846_1260.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A24%3A36Z%2F-1%2F%2F328fb5f3488df28903088131a9981b6c26b94a299714d24933614ffd6d9282a7" alt="Image" width="62%" /></div>


The full code looks like this:

template <const uint TILE_SIZE>
__global__ void sgemm_tiled_shared(const float* __restrict__ A, const float* __restrict__ B, float* int M, int N, int K, float alpha, float beta) {
    // Allocate shared memory
    __shared__ float sharedA[TILE_SIZE * TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE * TILE_SIZE];

    // Identify the tile of C this thread block is responsible for (We assume tiles are same size)

const uint block_row = blockIdx.y;
const uint block_column = blockIdx.x;

// Calculate position of thread within tile (Remapping from 1-D to 2-D)
const uint ty = threadIdx.x / TILE_SIZE; // (0, TILE_SIZE-1)
const uint tx = threadIdx.x % TILE_SIZE; // (0, TILE_SIZE-1)

// Move pointers from A[0], B[0] and C[0] to the starting positions of the tile
A += block_row * TILE_SIZE * N; // Move pointer (block_row * TILE_SIZE) rows down
B += block_column * TILE_SIZE; // Move pointer (block_column * TILE_SIZE) columns to the right
C += (block_row * TILE_SIZE * K) + (block_column * TILE_SIZE); // Move pointer (block_row * TILE_SIZE)

// Calculate how many tiles we have
const uint num_tiles = CEIL_DIV(N, TILE_SIZE);
float cumulative_sum = 0.0f;

// Iterate over tiles (Phase 1: Loading data)
for (int t = 0; t < num_tiles; t++) {
    sharedA[ty * TILE_SIZE + tx] = A[ty * N + tx];
    sharedB[ty * TILE_SIZE + tx] = B[ty * K + tx];

    __syncthreads();

    // Phase 2: Compute partial results iteratively
    for (int i = 0; i < TILE_SIZE; i++) {
        cumulative_sum += sharedA[ty * TILE_SIZE + i] * sharedB[i * TILE_SIZE + tx];
    }

    __syncthreads();

    // Move all pointers to the starting positions of the next tile
    A += TILE_SIZE; // Move right
    B += TILE_SIZE * K; // Move down
}

// Write results back to C
C[ty * K + tx] = (alpha * cumulative_sum) + (beta * C[ty * K + tx]);

While this kernel achieves approximately a $1.7\times$ throughput improvement over the previous kernel and now reaches $13.9\%$ relative to cuBLAS (FP32), profiling it with Nvidia’s Nsight Compute reveals a few key problems.

First, if we look at the Speed of Light section in the profiler we notice something interesting. We get 76.63% Compute throughput and a Memory throughput of 91.13%. These are percentages relative to the SoL of the hardware on FP32. This sounds confusing, as at first 76.63% compute throughput may seem very decent, but this is a relatively basic GEMM kernel so it cannot make sense.

Looking at the throughput breakdown, which shows the bottlenecks in percentage terms, we instantly understand the misconception. SM: Inst Executed Pipe Lsu = 76.63% (the same number as shown in the overview because the overview simply displays the highest percentage

across the instruction breakdown). Pipe LSU is the load store unit. As the profiler describes, its role is

"The LSU pipeline issues load, store, atomic, and reduction instructions to the L1TEX unit for global, local, and shared memory. It also issues special register reads (S2R), shuffles, and CTA level arrive or wait barrier instructions to the L1TEX unit."

The next highest issued instructions are SM: Mio Inst Issued at 40.08% which is the memory input or output unit. This means instruction issue is split almost half between LSU operations and non memory operations, again pointing to the memory side being the dominant force.

What about the number of instructions doing FP32 computation? SM: Pipe FMA Cycles Active = 14.81%. This is the real number we care about because it shows we are nowhere near utilising our FP32 hardware capability at all, which is exactly what we should expect this early on. This metric answers the question of on what fraction of active SM cycles the FP32 FMA execution pipe was actually doing work. For a good GEMM, we would love to see this number very high (think 60 to 80%+) because GEMM is almost all FMAs. Spoiler alert: we will see in kernel six how we increase this number to 62%.

The overview compute throughput number (the one selected as the maximum) was therefore a bit misleading because the overall value considers all instructions executed on the SM (ALU, FMA, SFU, LSU and so on). There are other useful metrics as well, but we will ignore them for now. I have all the profiling reports in downloadable .ncu-rep format in the  $ \underline{\text{GitHub repository}} $ if you want to open them in Nsight Compute and inspect them in detail. For now let us turn our attention to the memory throughput breakdown.

Our top three metrics are L1: Data Pipe Lsu Wavefronts = 91.13%, L1: Lsu Writeback Active = 87.07% and L1: Lsuin Requests = 76.63%. At this point it is obvious we are simply overwhelming shared memory with the sheer amount of loads and stores we request to and from it.

There are still interesting metrics and angles to look at this from the profiler so the below figure will show three different views from the profiler annotated. For the SASS code, you can view the full SASS code of this kernel either from the profiler itself in the source section or from this  $ \underline{\text{GoodBolt link.}} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_1/imgs/img_in_image_box_201_60_893_210.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A22Z%2F-1%2F%2F64e787cc18c42035275c45e414ff9ecac640811118f90b8e0c90c9ebaa94cd69" alt="Image" width="58%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_1/imgs/img_in_image_box_92_229_1010_465.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A22Z%2F-1%2F%2F073d6a8380845fb2b4a499f7029bc8649216595e79a785be8d01ba7b04444b96" alt="Image" width="77%" /></div>


On average, each warp of this kernel spends 22.0 cycles being stalled waiting for the MIO (memory input/output) instruction queue to be not full. This stall reason is high in cases of extreme utilization of the MIO pipelines, which include special math instructions, dynamic branches, as well as shared memory instructions. When caused by shared memory accesses

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_1/imgs/img_in_chart_box_92_590_1099_780.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A23Z%2F-1%2F%2F12f466bdeb1c6fe4a094cca3561c85bbe3e07740c2fdc997e5503a28125013d1" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Roofline Plot</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_1/imgs/img_in_chart_box_95_851_1049_1118.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A23Z%2F-1%2F%2Ffd65747e0b08ccf32cdd2a281ed7094b4a877805a7b40bffb2f0e6f9a4c308eb" alt="Image" width="80%" /></div>


As I point out in the roofline plot $ ^{10} $, we want to increase arithmetic intensity, or visually move to the right on the plot. Due to the high ratio between arithmetic bandwidth and memory bandwidth in modern GPUs, the most efficient kernels have high arithmetic intensity. This means that when we address a memory bottleneck, we can often shift work from the memory subsystem to the compute subsystem, saving on memory bandwidth while increasing the load on the arithmetic units.

I therefore, in our next kernel, instead of letting each thread compute the result of just one element in the output matrix, we will let it compute multiple elements. Each thread will partially

accumulate several results in its own registers and only once the computation is complete will it store the final values back from registers into C.

### Kernel 3: 1D Register Tiling

Write up in progress. All code for kernels are available on GitHub.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_3/imgs/img_in_image_box_88_63_497_270.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A25Z%2F-1%2F%2F634f04356e600bc0bc43cad7122b1866cde30fd34f10340a96ded45b2415af35" alt="Image" width="34%" /></div>


##### Step 1

// Allocate shared memory

__shared__ float sharedA[TILE_SIZE_M * TILE_SIZE_N]; 512 (elements)

__shared__ float sharedB[TILE_SIZE_N * TILE_SIZE_K]; 512 (elements)

Assume ROWS_PER_THREAD = TR

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_3/imgs/img_in_image_box_94_407_472_552.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A25Z%2F-1%2F%2F62c21d4bf6a7911ab72c1ba78b7b20c26f8e03f60d40d37805ed438a9b2c3861" alt="Image" width="31%" /></div>


##### Step 2: Pointer offset logic

We still have the high-level structure as before as we iterate over tiles and offset global pointers.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_3/imgs/img_in_image_box_98_670_518_1074.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A26Z%2F-1%2F%2F7952ece0a1ae2d0959fa71af6e80b9092534dfc630edac6db668fd57d590cb4b" alt="Image" width="35%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Step 3: Populate SMEM</div> </div>


Still as many threads as elements we have to load in a SMEM tile -> Each thread loads one element from A & B to sharedA and sharedB.

Though our tiles now have different shapes compared to before, we simply need separate indexing to determine where each thread should place its loaded values inside the SMEM tiles. Nothing fancy — just making sure we use the correct tile dimensions when computing those positions.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_3/imgs/img_in_image_box_198_1185_403_1317.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A26Z%2F-1%2F%2F47aa8a6d8b5560ac1e4143aa83dd98c269e1ec46ff5b7ec785e14e4d7e91e5db" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ba191331-c6e0-4ad0-a2a2-f0d634ec2148/markdown_3/imgs/img_in_image_box_565_65_1046_1087.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A26Z%2F-1%2F%2Fa1fda32eacaf4a4feedb5d7fde9c7afd389c01417446c4b21c5470abaffceb3a" alt="Image" width="40%" /></div>


Across all iterations and accumulations each thread will have its own slice of the output which it will store back in C

### Kernel 4: 2D Register Tiling

To squeeze in a little more arithmetic intensity in our kernel we now let each thread compute more than a single output element. As illustrated below, the idea is that a thread block covers a

tile of the output matrix and inside that tile each thread is responsible for its own small 2D patch, computing ROWS_PER_THREAD * COLS_PER_THREAD results.

Since we now launch fewer threads than the number of elements in the shared memory tiles, each thread must load multiple elements from global memory into shared memory, using a stride so that all elements of the tiles are covered without overlap. Once the shared memory tiles for A and B are fully populated, each thread repeatedly loads the pieces of A and B it needs from shared memory into registers, performs partial outer product updates, and accumulates into its local registers until its final ROWS_PER_THREAD * COLS_PER_THREAD block of C is complete.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_88_68_521_277.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2F7560c8ba1d9779eaa3bd878be1c7446501e29e3c987bd95ed5c79f9189695291" alt="Image" width="36%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_104_362_526_468.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2Fc1f0167cdc134521ae242afebef3d1c5f2ef1a6861fd3d41b2593af1ff594290" alt="Image" width="35%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_126_507_520_698.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2Fb4ffe472940e24b90f9c070752a2e83265c33f5fcb4536d6ab61a2ed84ddc989" alt="Image" width="33%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_114_707_569_1427.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2F94d529648011625691b92b1f3c835f481d4fbeb40ca465b5a75aadd6a568839f" alt="Image" width="38%" /></div>


We have 256 in total per block and we need to load  $ 128 \times 8 = 1,024 $. Hence we need to know two things.

1. The position of the thread within the shared memory (shared4, sharedB).

2. Strides of A and B as we will let each thread load more than one element (We have more elements to load than threads)

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_652_207_1031_245.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2F05f9a62287195c2c5aa06a706e2b686ca0ac76c269d1477dbd2c3d3df8d244df" alt="Image" width="31%" /></div>


A: This means each thread loads one row, then jumps down by 32 rows on each iteration.

The code for this kernel looks like this:

B: Each thread again walks down the 8 rows of sharedB's tile in steps of 2

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_614_385_1065_620.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A03Z%2F-1%2F%2Fd7722a7aa4ce6ffc5182b18380c6378bbe8a972694cb22021f5e298cb38ed790" alt="Image" width="37%" /></div>


From a warp perspective across threads, smem_tx_B is the only thing that varies, so consecutive threads will access contiguous columns of the same row in B allowing coalesced memory access. Good

Now lets look at the calculation part (dummy example)

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e58a1f92-8cc5-4c3d-8e89-eabf125241b3/markdown_1/imgs/img_in_image_box_623_660_1089_1060.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A04Z%2F-1%2F%2Fe94af97d41500ca41b4d8e37a92c3abfd5efdfa1dc11a745c1c28ab851363279" alt="Image" width="39%" /></div>


int M, int N, int K, float alpha, float beta) {

// Allocate shared memory
shared_float sharedA[TILE_SIZE_M * TILE_SIZE_N];
shared_float sharedB[TILE_SIZE_N * TILE_SIZE_K];

// Identify the tile of C this thread block is responsible for
const uint block_row = blockIdx.y;
const uint block_column = blockIdx.x;

// Calculate position of thread within tile (Remapping from 1-D to 2-D)
const uint ty = threadIdx.x / TILE_SIZE_K;
const uint tx = threadIdx.x % TILE_SIZE_K;

// Move pointers from A[0], B[0] and C[0] to the starting positions of the tile
A += block_row * TILE_SIZE_M * N;
B += block_column * TILE_SIZE_K;
C += (block_row * TILE_SIZE_M * K) + (block_column * TILE_SIZE_K);

// Calculate position of thread within shared memory tile
const uint smem_ty_A = threadIdx.x / TILE_SIZE_N;
const uint smem_tx_A = threadIdx.x % TILE_SIZE_N;

const uint smem_ty_B = threadIdx.x / TILE_SIZE_K;
const uint smem_tx_B = threadIdx.x % TILE_SIZE_K;

// Calculate number of tiles
const uint num_tiles = CEIL_DIV(N, TILE_SIZE_N);

// Initialise thread-local results in registers
float thread_results[ROWS_PER_THREAD] = {0.0f};

// Iterate over tiles
for (int t = 0; t < num_tiles; t++) {
    sharedA[smem_ty_A * TILE_SIZE_N + smem_tx_A] = A[smem_ty_A * N + smem_tx_A];
    sharedB[smem_ty_B * TILE_SIZE_K + smem_tx_B] = B[smem_ty_B * K + smem_tx_B];
    __syncthreads();

    // Inner computation loop
    for (int i = 0; i < TILE_SIZE_N; i++) {
        float fixed_B = sharedB[i * TILE_SIZE_K + tx];
        for (int row = 0; row < ROWS_PER_THREAD; row++) {
            uint global_row_idx = ty * ROWS_PER_THREAD + row;
            thread_results[row] += sharedA[global_row_idx * TILE_SIZE_N + i] * fixed_B;
        }
    }

    __syncthreads();

    // Move to next tile
    A += TILE_SIZE_N;
    B += TILE_SIZE_N * K;
}

// Write results back to C
for (int row = 0; row < ROWS_PER_THREAD; row++) {
    uint global_row_idx = ty * ROWS_PER_THREAD + row;
    C[global_row_idx * K + tx] = (alpha * thread_results[row]) + (beta * C[global_row_idx * K + tx]);
}

}
}

Last kernel reduced memory IO stalls, but we were still doing too many shared memory reads per thread per output:

• 9108 SMEM reads per output

• 254 GMEM reads per output

In this kernel, each thread now computes a tile of rows and columns, not just a vertical strip. That brought it down to:

• 2024 SMEM reads per output

• 128 GMEM reads per output

That is a 4.5x reduction in SMEM load traffic per output and 2× in GMEM, while computing 8× more results per thread.

Profiling this kernel shows that it reaches 38% of the H100's FP32 peak, which immediately tells us we are not compute-bound. Global memory is also nowhere near saturated: the kernel uses only 2.90% of DRAM bandwidth and about 10.13% of L2, both extremely low for a GEMM workload. So neither global bandwidth nor L2 traffic is limiting anything.

The first meaningful signal appears in the Speed of Light section:

• Compute Throughput: 55.50%

• Memory Throughput: 85.88%

L1/TEX Throughput: 87.74%

The profiler even points us directly toward the bottleneck:

“The kernel is utilising greater than 80% of the available compute or memory performance. To further improve performance, work will likely need to be shifted from the most utilised unit to another. Start by analysing L1 in the Memory Workload Analysis section.”

Since DRAM and L2 are barely touched while L1/TEX is approaching 90% utilisation, the pressure is clearly concentrated in the on-chip memory hierarchy. In other words, this is not DRAM problem at all. The limiting factor is the bandwidth and latency of the L1 cache/SMEM path.

This picture is reinforced by the scheduler metrics. SM Issue Active is 55.50%, meaning the warp scheduler issues instructions for just over half of all cycles. The remaining ~45% of cycles are spent stalled, typically waiting on data movement through L1/SMEM rather than through DRAM or L2.

Looking at the scheduler statistics we find:

"Every scheduler is capable of issuing one instruction per cycle, but for this kernel each scheduler only issues an instruction every 1.8 cycles. This might leave hardware resources underutilized and may lead to less optimal performance."

The Stall MIO throttle is also on 0.59, so we want to reduce this. Taken together: extremely low DRAM usage, extremely low L2 usage, high L1/TEX utilisation (~88%), and only mid-50% SM issue all converge to the same conclusion. In this

This kernel is L1-bound or SMEM-bound. It is not compute-bound, and it is certainly not GMEM-bound. The bottleneck is the on-chip data movement between registers, shared memory, and the L1/TEX path. Our next optimisation will require reducing the instruction overhead within the L1/SMEM pipeline, directly addressing the 1.8 cycles per instruction rate and freeing the warp scheduler to increase SM Issue Active.

Despite the limitations, we still land a  $ 1.40\times $ gain over the previous kernel: 19.1 TFLOPs versus 12.2 TFLOPs, pushing us up to 36.8% of cuBLAS.

### Kernel 5: Vectorised 2D Register Tiling

Up until now, in all our previous kernels we issued one load instruction per scalar. It is slightly confusing because the coalescing we optimised for might suggest that we are not really doing one load per scalar. The missing detail is that there is an important distinction between:

## 1. memory transactions

## 2. the number of instructions issued

Coalescing only helps with the first point. It allows the hardware to merge the data requested by different threads into a single contiguous memory transaction. It does not change the second point at all. Every scalar load still appears as a separate instruction, and each one must be issued by the warp scheduler and pushed through the load and store pipeline.

To confirm this, inspecting the SASS of the previous kernel, specifically the parts where we load from GMEM to SMEM, we do in fact find that every loop iteration generates a separate instruction issue per thread. While we know the accesses to B for example are coalesced, which achieves its purpose at the memory controller level, the hardware still requires four separate instruction issues per thread $ ^{11} $. Now, extrapolate this across the whole warp: every time the kernel cycles through this section, the warp scheduler must issue a total of 32 threads * 4 loads/thread = 128 separate load instructions. Even though the memory controller may merge all those 128 scalar requests into a handful of large, efficient memory transactions, the pipeline bottleneck remains at the frontend. The warp scheduler is overworked, and the load/store pipeline is saturated with repetitive requests, starving the actual compute units of valuable clock cycles.

for (int t = 0; t < num_tiles; t++) {
    for (int load_offset = 0; load_offset < TILE_SIZE_M; load_offset += strideA) {
        sharedA[(smem_ty_A + load_offset) * TILE_SIZE_N + smem_tx_A] =
        A[(smem_ty_A + load_offset) * N + smem_tx_A];
    }
    for (int load_offset = 0; load_offset < TILE_SIZE_N; load_offset += strideB) {
        sharedB[(smem_ty_B + load_offset) * TILE_SIZE_K + smem_tx_B] =
        B[(smem_ty_B + load_offset) * K + smem_tx_B];
    }
}
SCALAR LOAD
(4 bytes)

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0f8dd6c2-cd2c-4f0b-8154-3a271bcf64f2/markdown_2/imgs/img_in_image_box_80_124_1055_1218.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A31%3A10Z%2F-1%2F%2F961824e9d5e613d16a13a1d04e7673d4b545a31861c9907dc0e72608d8746171" alt="Image" width="81%" /></div>


MOV R12, c[0x0][0x160]

XMAD.PSL.CBCC R17, R16.H1, R18.H1, R17

SHR.U32 R20, R10, 0x1e

ISCADD R46.CC, R10, R3, 0x2

SHR.U32 R19, R17.reuse, 0x1e

ISCADD R10, R0, R10, 0x5

IADD.X R47, R2, R20

ISCADD R18.CC, R17, R7, 0x2

LGE.CI R46, [R46]

ISCADD R21, R12, R17, 0x1

SHR.U32 R16, R10.reuse, 0x1e

IADD.X R19, R8, R19

ISCADD R44.CC, R10, R3, 0x2

LGE.CI R18, [R18]

ISSUE Load

①

ISSUE Load

②

ISSUE Load

③

ISSUE Load

④

ISSUE Load

①

ISSUE Load

②

ISSUE Load

③

ISSUE Load

④

ISSUE Load

⑤

ISSUE Load

⑥

ISSUE Load

⑦

ISSUE Load

⑧

ISSUE Load

⑨

ISSUE Load

⑩

ISSUE Load

⑪

ISSUE Load

⑫

ISSUE Load

⑬

ISSUE Load

⑭

ISSUE Load

⑮

ISSUE Load

⑯

ISSUE Load

⑰

ISSUE Load

⑱

ISSUE Load

⑲

ISSUE Load

⑳

ISSUE Load

㉑

ISSUE Load

㉒

ISSUE Load

㉓

ISSUE Load

㉔

ISSUE Load

㉕

ISSUE Load

㉖

ISSUE Load

㉗

ISSUE Load

㉘

ISSUE Load

㉙

ISSUE Load

㉚

ISSUE Load

㉛

ISSUE Load

㉜

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISSUE Load

㉝

ISS

<div style="text-align: center;"><div style="text-align: center;">The only way to resolve the instruction pressure is to fundamentally change how the compiler views the data transfer. We must tell the compiler that when it sees a single load request, it should fetch multiple scalars at once. CUDA offers vectorised variables that allow us to reduce this instruction pressure. These refer to wider data types such as float2 or float4. A regular float is 32 bits (4 bytes). A float4 is 128 bits (16 bytes). By casting a float* to a float4* and issuing a single load, we trigger one 128-bit global memory instruction. In SASS this appears as</div> </div>


LDG.E.128 and sometimes LDG.E.CI.128. This reduces the load instruction count dramatically and makes more efficient use of the hardware memory paths.

Let's look at the next kernel then. The whole structure remains the same, the only difference is that we will transpose  $ \text{sharedA} $. So loading a row from GMEM will be stored in  $ \text{sharedA} $ as a column. We do this to allow us to use vectorised loads, since issuing a vectorised load instruction requires the addresses to be physically contiguous.

The logic centres on the access pattern for Matrix A. Since each thread needs to load the ROWS_PER_THREAD elements required for its calculation (which correspond to traversing a column), the default memory accesses are strided. If we transpose the column data, it will be physically stored as a contiguous row in  $ \underline{\text{sharedA}} $. This allows us to issue float4 loads later when moving data from the SMEM to reg_m.

The same approach applies for  $ \underline{\text{sharedB}} $, but we won't be transposing it. As we recall from the last kernel, each thread loads COLS_PER_THREAD into reg_k, and these elements are already next to each other on the same row, so we don't need to transpose.

What doing this leads to is the complete abandonment of the scalar + offset approach, and so we won't need to loop with strides to load from GMEM to SMEM. This also means that when we load into registers, since we can issue float4 and both ROWS_PER_THREAD and COLS_PER_THREAD are 8, we will still load into registers in a loop but will now stride in steps of 4. This all might sound confusing, so as usual, I will draw it visually.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//91de7f80-6c06-4c3a-b219-47450f7ec189/markdown_0/imgs/img_in_image_box_119_92_518_187.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A25Z%2F-1%2F%2Fad334f6a6d146c50126f26869b94d540820aa0a431caac3a50cddcdf95ca55e6" alt="Image" width="33%" /></div>


 $$ block D i m.x=256\cdots N u m\_{t}h r e a d s $$ 

gridDim.x = CEIL(K, 128) = 64

 $$ g r i d D i m.y=C E I L(K,128)=64 $$ 

 $$ d r i d D i m(64,64,1) $$ 

SAME logical structure, we had in previous kernel

(16×16 thread tile layout, where each thread is a

2D grid in itself) -> (ROWS_PER_THREAD * COLS_PER_THREAD)

Please note that this diagram is only a rough sketch. I have drawn the grid as  $ 3 \times 3 $, but in reality it is  $ 15 \times 15 $.

### GMEM loading A  $ \rightarrow $ sharedA

// Map each thread to one 4-float chunk that it will load.

const uint smem_ty_A = threadIdx.x / (TILE_SIZE_N / 4); // --> 0, ..., 127

const uint smem_tx_A = threadIdx.x % (TILE_SIZE_N / 4); --> 0, 1

// Populate smem using vector loads

float4 tempA = reinterpret_cast<const float4 *>(&A[smem_ty_A * N + smem_tx_A * 4])[0];

// Transpose A (instead of $128\times8$ previously for $ex$, now it will be $8\times128$)

sharedA[($mem_tx_A * 4 + 0$)* TILE_SIZE_M + $mem_ty_A] = tempA.x;

sharedA[($mem_tx_A * 4 + 1$)* TILE_SIZE_M + $mem_ty_A] = tempA.y;

sharedA[($mem_tx_A * 4 + 2$)* TILE_SIZE_M + $mem_ty_A] = tempA.z;

sharedA[($mem_tx_A * 4 + 3$)* TILE_SIZE_M + $mem_ty_A] = tempA.w;

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//91de7f80-6c06-4c3a-b219-47450f7ec189/markdown_0/imgs/img_in_image_box_65_427_1088_1395.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A25Z%2F-1%2F%2F9779c204782f2769fdfdd6c63ee44804a0c0b6b06728898ec8d88b89b8b9569d" alt="Image" width="85%" /></div>


smem_ty_A runs from 0  $ \rightarrow $ 127

smem_tx_A runs from 0  $ \rightarrow $ 1

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//91de7f80-6c06-4c3a-b219-47450f7ec189/markdown_1/imgs/img_in_image_box_94_76_1120_887.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A28Z%2F-1%2F%2F9dde861eb4c64ffca93a2ed1d64e210dda9d14e4758380888adf5ceaf3ed9c6d" alt="Image" width="86%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Now let's inspect the SASS for this kernel, compare it with the previous version, and then look at what the profiler tells us.</div> </div>


for (int t = 0; t < num_tiles; t++) {
    float4 tempA = reinterpret_cast<const float4 *>&(A[smem_ty_A * N + smem_tx_A * 4])[0];
    float4 tempB = reinterpret_cast<const float4 *>&(B[smem_ty_B * K + smem_tx_B * 4])[0];
     reinterpret_cast<float4 *>&(sharedB[smem_ty_B * TILE_SIZE_K + smem_tx_B * 4])[0] = tempB;
}

##### SASS

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//91de7f80-6c06-4c3a-b219-47450f7ec189/markdown_2/imgs/img_in_image_box_85_284_1113_930.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A29Z%2F-1%2F%2F836eab4057abf0cd1b5b5dae1ab51f8e60ba592f3a40826544f83dc49a75cb2d" alt="Image" width="86%" /></div>


We can see that the number instructions issued per thread dropped from 8 to just 2 using our approach. The visual above shows only the GMEM loading phase with  $ \underline{\text{LDG.E.CI.128}} $, but similarly we cut down the number of instructions when reading from SMEM to RMEM (Register Memory). While I won't put it here because it's much longer, we can clearly still see the  $ \underline{\text{LDS.U.128}} $ instruction in the SASS, confirming the success of vectorising the shared memory reads as well. You can still see the full  $ \underline{\text{SASS/PTX}} $ for this kernel if you are interested to look into it more.

Running this kernel we get another  $ \approx 2x $ speedup and now at 72% of cuBLAS performance with 37.2 TFLOP/s. Great, we are getting there (FP32 path only ofc yet! still a long way to beat cuBLAS with tensor cores)

The profiler shows the kernel is now making reasonably good use of our GPU, compute throughput sits around 66% of peak, memory throughput around 85%, and we're hitting 56% of the device FP32 roofline. $ ^{12} $

Now let's compare the issues we found before with our new profiler results for this kernel:

- SM Issue Active: Increased from 55.50% to 66.05% (More time spent on compute. The scheduler is ~19% busier).

- SM Pipe Fma Cycles Active: Increased from 42.00% to 56.73% (More computations are being done).

- SM Inst Executed Pipe Lsu (Load Store Unit): Decreased from 28.78% to 17.09% (Evidence of the instruction count drop).

• SM Mio Inst Issued: Decreased from 14.99% to 9.21%.

• Stall MIO Throttle: Decreased from 0.59 to 0.02.

Furthermore, the warning regarding the scheduler issuing only 1.8 cycles per instruction is now gone. Massive improvements, but there are still improvements to be made.

Looking carefully, there are some key metrics subtleties that are hurting our current performance and holding us back from achieving higher compute throughput.

Most critically, shared memory accesses show heavy bank conflicts: about 5-way conflicts on loads and 2.6-way conflicts on stores, with over 40% of all shared memory wavefronts wasted in serialisation. $ ^{13} $

We haven't really considered bank conflicts yet in our kernels, so this is a suitable time to introduce the concept.

<div style="text-align: center;"><div style="text-align: center;">Shared Memory Organisation</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//91de7f80-6c06-4c3a-b219-47450f7ec189/markdown_3/imgs/img_in_image_box_185_1091_1008_1483.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A31Z%2F-1%2F%2F393d54c30d68afc4d96f6421a8e790f32931c46e2695985ce764722a6ec2283a" alt="Image" width="69%" /></div>


I tried to draw the shared memory organisation to visualise this better, but the key concept to grasp is that shared memory on NVIDIA GPUs (including H100) is divided into 32 banks, each

of which can serve one 4-byte word per cycle. I like to think of it like thirty-two checkout lanes at a supermarket, with each lane handling one customer per cycle. A “word” here just means the basic unit of storage: 4 bytes (so a single float for ex).

The bank index can then be simply calculated using the common modulo trick:

bank_index = word_index % 32

Bank 0: words 0, 32, 64, ...

Bank 1: words 1, 33, 65, ...

・・・

Bank 31: words 31, 63, 95, ...

Now, when a warp of 32 threads issues a shared memory access:

• If each thread touches a different bank, no conflict, everyone gets served in parallel. Good!

- If multiple threads try to read/write different addresses in the same bank, those requests are serialised, one after another. That's a bank conflict.

- If all threads read the exact same word, the hardware does a broadcast instead, which is efficient. Also good!  $ {}^{14} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4700715c-ebfe-4ade-b38c-e104a2132903/markdown_0/imgs/img_in_image_box_84_858_1106_1204.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A05Z%2F-1%2F%2Fc16bf78b3f521187f134cee7ee79de1cc5ef399aab247facee2f5c7ee186030d" alt="Image" width="85%" /></div>


<div style="text-align: center;"><div style="text-align: center;">No Bank Conflicts (Ideal)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">No Bank Conflicts</div> </div>


<div style="text-align: center;"><div style="text-align: center;">2-Way Bank Conflicts</div> </div>


Let us start with the store conflicts. In our code the  $ \approx 2.6 $ conflicts on stores show up when we populate sharedA with the transposed tile.

// Populate smem using vector loads
float4 tempA = reinterpret_cast<const float4*>(&A[smem_ty_A * N + smem_tx_A*4])[0]; // [0] dereferen

// Transpose A (instead of 128x8 previously for ex, now it will be 8x128)
sharedA[(smem_tx_A * 4 + 0) * TILE_SIZE_M + smem_ty_A] = tempA.x;
sharedA[(smem_tx_A * 4 + 1) * TILE_SIZE_M + smem_ty_A] = tempA.y;

sharedA[(smem_tx_A * 4 + 2) * TILE_SIZE_M + smem_ty_A] = tempA.z;
sharedA[(smem_tx_A * 4 + 3) * TILE_SIZE_M + smem_ty_A] = tempA.w;

smem_ty_A ranges across the columns in our transposed sharedA and smem_tx_A is either 0 or 1 (in this kernel configuration ofc). The word index for each scalar store is:

word_index = (smem_tx_A*4 + q) * TILE_SIZE_M + smem_ty_A → q in {0,1,2,3}
bank = word_index % 32

With TILE_SIZE_M = 128, the leading stride is divisible by 32 banks. Because 128 % 32 = 0, the bank depends only on the offset that survives the calculation, not on the stride factor.

The bank effectively depends only on the  $ \underline{\text{smem_ty_A}} $ value (the column offset) and not on the  $ \underline{\text{smem_tx_A}} $ value (the row index). Since each two threads share the same  $ \underline{\text{smem_ty_A}} $ value, they all target the same bank for each of the four scalar stores. This is exactly the pattern the profiler called out as two-way store conflicts.

One common trick to avoid this class of conflict when the leading stride is a multiple of 32 words is  $ \underline{\text{padding}} $.

// Allocate shared memory. Use padded Leading strides that keep float4 alignment
constexpr uint STRIDE_A = (TILE_SIZE_M % 32u == 0u) ? (TILE_SIZE_M + 4u) : TILE_SIZE_M;
constexpr uint STRIDE_B = (TILE_SIZE_K % 32u == 0u) ? (TILE_SIZE_K + 4u) : TILE_SIZE_K;
static_assert((STRIDE_A % 4u) == 0u, "STRIDE_A must keep float4 alignment");
static_assert((STRIDE_B % 4u) == 0u, "STRIDE_B must keep float4 alignment");

If we pad the leading stride to 132 words and use that padded stride everywhere we touch sharedA (both when writing the transpose and when reading it later), the index driving the row  $ \text{smem\_tx}_A $ now influences the bank. The two lanes that used to collide are split onto sixteen banks apart, and the four scalar stores for x, y, z, w rotate across banks rather than piling onto one. To prove this, I profiled the kernel after padding and the results showed store conflicts were eliminated.

Important Note*
ty and tx refer to smem_ty_A and smem_tx_A respectively. I am just using the shorter names to save space. ty & tx have different meanings in the code as described above.

##### Stores Access Pattern

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4700715c-ebfe-4ade-b38c-e104a2132903/markdown_2/imgs/img_in_image_box_88_225_1106_498.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A08Z%2F-1%2F%2F9df58de1098f529b811f823f5eb2629e938bf2f56a7ae9445a00f13368c43725" alt="Image" width="85%" /></div>


Now we still have the actually bigger conflict which is the five-way bank conflict for the loads. The conflict mainly happens when loading from  $ \underline{\text{sharedB}} $, particularly at:

for (int col = 0; col < COLS_PER_THREAD; col += 4) {
    uint global_smem_col_idx = tx * COLS_PER_THREAD + col;
    float4 temp_shared_B =
        reinterpret_cast<float4？（&sharedB[i * TILE_SIZE_K + global_smem_col_idx)][0];
    reg_k[col + 0] = temp_shared_B.x;
    reg_k[col + 1] = temp_shared_B.y;
    reg_k[col + 2] = temp_shared_B.z;
    reg_k[col + 3] = temp_shared_B.w;
}

For lanes 0..15, ty is still 0 but tx walks 0..15. If we freeze col = 0 to make it simple, the bank for the first word of each lane's float4 will be:

bank = (i*128 + 8*tx) % 32 = (8*tx) % 32
=0, 8, 16, 24, 0, 8, 16, 24, ... only four banks used by a half warp

Now remember we are doing vectorised float4 loads so it spans four consecutive banks for that lane. So lane with bank start 0 touches banks  $ \{0,1,2,3\} $, lane with 8 touches  $ \{8,9,10,11\} $, lane with 16 touches  $ \{16,17,18,19\} $, lane with 24 touches  $ \{24,25,26,27\} $, and so on.

Since the pattern repeats every four lanes, that means we have four lanes that all want banks {0..3} at the same time, four lanes that all want {8..11}, etc. This is where we get a four-way conflict for this instruction.

For sharedA loads it's different. What varies across lanes inside a half warp is tx, but tx does not appear in the address. Inside one half warp ty is constant. For fixed i and row, every lane

computes the same address. So all sixteen lanes in the half warp read the same four words of sharedA at that step. As I said earlier this can be broadcasted, so it's conflict-free in terms of load.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4700715c-ebfe-4ade-b38c-e104a2132903/markdown_3/imgs/img_in_image_box_209_175_977_506.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A10Z%2F-1%2F%2F8c3cb28ae09900557c32669e6f003de1d7ac9090ec99f82177070aa760e8cff8" alt="Image" width="64%" /></div>


The important bit here is that padding does not fix this load conflict. Padding helps when the varying part of the address is multiplied by a stride that is a multiple of thirty-two words. In the  $ \underline{\text{sharedB}} $ load above, the varying part is tx * COLS_PER_THREAD + col, and that bit is not multiplied by the padded stride. So even if we set STRIDE_B = 132, the lanes inside a half warp still bunch onto the same four bank groups. So, padding solved the store side, but the sharedB load conflicts need a different approach.

The final code for our padded vectorised 2D register tiling kernel looks like this:

template <const uint TILE_SIZE_M, const uint TILE_SIZE_N, const uint TILE_SIZE_K, const uint ROWS_PER_global__void sgemm_vectorised(const float *__restrict__A, const float *__restrict__B, float *__int M, int N, int K, float alpha, float beta)
{
    // Allocate shared memory. Use padded leading strides that keep float4 alignment
    constexpr uint STRIDE_A = (TILE_SIZE_M % 32u == 0u) ? (TILE_SIZE_M + 4u) : TILE_SIZE_M;
    constexpr uint STRIDE_B = (TILE_SIZE_K % 32u == 0u) ? (TILE_SIZE_K + 4u) : TILE_SIZE_K;
    static_assert((STRIDE_A % 4u) == 0u, "STRIDE_A must keep float4 alignment");
    static_assert((STRIDE_B % 4u) == 0u, "STRIDE_B must keep float4 alignment");

    // Allocate shared memory
    __shared__ float sharedA[STRIDE_A * TILE_SIZE_N];
    __shared__ float sharedB[TILE_SIZE_N * STRIDE_B];

    // Identify the tile of C this thread block is responsible for
    const uint block_row = blockIdx.y;
    const uint block_column = blockIdx.x;

    // Calculate position of thread within tile (Remapping from 1-D to 2-D)
    const uint ty = threadIdx.x / (TILE_SIZE_K / COLS_PER_THREAD);
    const uint tx = threadIdx.x % (TILE_SIZE_K / COLS_PER_THREAD);

    // Move pointers from A, B, C to tile starts
    A += block_row * TILE_SIZE_M * N;
    B += block_column * TILE_SIZE_K;
    C += (block_row * TILE_SIZE_M * K) + (block_column * TILE_SIZE_K);

    // Map each thread to one 4-float chunk
    const uint smem_ty_A = threadIdx.x / (TILE_SIZE_N / 4);

const uint smem_tx_A = threadIdx.x % (TILE_SIZE_N / 4);
const uint smem_ty_B = threadIdx.x / (TILE_SIZE_K / 4);
const uint smem_tx_B = threadIdx.x % (TILE_SIZE_K / 4);
// Tile count
const uint num_tiles = CEIL_DIV(N, TILE_SIZE_N);
float thread_results[ROWS_PER_THREAD * COLS_PER_THREAD] = {0.0f};
float reg_m[ROWS_PER_THREAD] = {0.0f};
float reg_k[COLS_PER_THREAD] = {0.0f};

// Outer Loop iterate over tiles
for (int t = 0; t < num_tiles; t++)
{
    // Populate smem using vector loads
    float4 tempA = reinterpret_cast<const float4 *>&A[smem_ty_A * N + smem_tx_A * 4]][0];
    sharedA[(smem_tx_A * 4 + 0) * STRIDE_A + smem_ty_A] = tempA.x;
    sharedA[(smem_tx_A * 4 + 1) * STRIDE_A + smem_ty_A] = tempA.y;
    sharedA[(smem_tx_A * 4 + 2) * STRIDE_A + smem_ty_A] = tempA.z;
    sharedA[(smem_tx_A * 4 + 3) * STRIDE_A + smem_ty_A] = tempA.w;

    float4 tempB = reinterpret_cast<const float4 *>&B[smem_ty_B * K + smem_tx_B * 4]][0];
     reinterpret_cast<float4 *>&sharedB[smem_ty_B * STRIDE_B + smem_tx_B * 4]][0] = tempB;

    __syncthreads();

    // Outer Loop over shared dimension N
    for (int i = 0; i < TILE_SIZE_N; i++)
    {
        // Load regs from sharedA
        for (int row = 0; row < ROWS_PER_THREAD; row += 4)
        {
            uint global_smem_row_idx = ty * ROWS_PER_THREAD + row;
            float4 temp_shared_A = reinterpret_cast<float4 *>&sharedA[i * STRIDE_A + global_smem_row_id + i];
            reg_m[row + 0] = temp_shared_A.x;
            reg_m[row + 1] = temp_shared_A.y;
            reg_m[row + 2] = temp_shared_A.z;
            reg_m[row + 3] = temp_shared_A.w;
        }

        // Load regs from sharedB
        for (int col = 0; col < COLS_PER_THREAD; col += 4)
        {
            uint global_smem_col_idx = tx * COLS_PER_THREAD + col;
            float4 temp_shared_B = reinterpret_cast<float4 *>&sharedB[i * STRIDE_B + global_smem_col_id + i];
            reg_k[col + 0] = temp_shared_B.x;
            reg_k[col + 1] = temp_shared_B.y;
            reg_k[col + 2] = temp_shared_B.z;
            reg_k[col + 3] = temp_shared_B.w;
        }

        // Outer product
        for (uint m = 0; m < ROWS_PER_THREAD; m++)
            for (uint k = 0; k < COLS_PER_THREAD; k++)
            thread_results[m * COLS_PER_THREAD + k] += reg_m[m] * reg_k[k];
    }

    __syncthreads();

    A += TILE_SIZE_N;
    B += TILE_SIZE_N * K;
}

// Write results back
for (uint row = 0; row < ROWS_PER_THREAD; row++)
    for (uint col = 0; col < COLS_PER_THREAD; col += 4)
    {

uint global_row_idx = ty * ROWS_PER_THREAD + row;
uint global_col_idx = tx * COLS_PER_THREAD + col;
float4 tempC = reinterpret_cast<float4 *(&C[global_row_idx * K + global_col_idx])[0];
tempC.x = (alpha * thread_results[row * COLS_PER_THREAD + col]) + (beta * tempC.x);
tempC.y = (alpha * thread_results[row * COLS_PER_THREAD + col + 1]) + (beta * tempC.y);
tempC.z = (alpha * thread_results[row * COLS_PER_THREAD + col + 2]) + (beta * tempC.z);
tempC.w = (alpha * thread_results[row * COLS_PER_THREAD + col + 3]) + (beta * tempC.w);

reinterpret_cast<float4 *(&C[global_row_idx * K + global_col_idx])[0] = tempC;

### Kernel 6: Warp Tiling

So far we exploited two levels of parallelism.

1. Block tiling: Each thread block computed a large tile of the output matrix C, reusing tiles of A and B from shared memory.

2. Register tiling: Each thread computed a small sub-tile of C (ROWS_PER_THREAD × COLS_PER_THREAD) entirely in registers, maximising data reuse before writing results back to global memory.

For this kernel, we will introduce a new level of tiling between block tiling and thread tiling and that is  $ \text{warp tiling} $.

Warp tiling sits between block tiling and thread tiling in the optimisation hierarchy. Instead of having all threads in a block cooperatively work on one large tile, we partition that tile into smaller sub-tiles, each assigned to a warp. This turns the warp into the middle-level unit of computation. The block still covers a  $ 128 \times 128 $ patch of C, but we split it into four  $ 64 \times 64 $ sub-tiles. Two warps along M by two warps along K which give us four warps per block.

TILE_SIZE_M = 128
TILE_SIZE_N = 16
TILE_SIZE_K = 128

WARP_TILE_M = 64
WARP_TILE_K = 64
WARP_STEPS_K = 4

ROWS_PER_THREAD = 8
COLS_PER_THREAD = 4
NUM_THREADS = 128 // four warps per block

The block still works cooperatively to load data from GMEM into SMEM (using the vectorised, padded, and transposed techniques from the previous kernel). Once the data is on-chip, the threads split into four warps, with each warp taking exclusive ownership of one quadrant of the output matrix, identified by warp_row and warp_col.

The 32 threads within a warp utilise their specific sub-indices (ty, tx derived from the 8×4 thread sub-grid) to attack their assigned 64×64 region. The warp covers the vertical dimension in one pass WARP_STEPS_M = 1 but must iterate horizontally WARP_STEPS_K=4 times (These are configurable ofc but need to be done carefully!). The partial results accumulation occurs within the loop that iterates over the TILE_SIZE_N shared dimension (i loop). In the compute loop, this design allows the thread to load the reg_m fragment from sharedA once and reuse it across the four horizontal steps, loading fresh reg_k data from sharedB for each step before summing the results of the outer product (between reg_m and reg_k) into the large thread_results array, accumulating the final result across all i iterations.

I will start by showing the high-level structure of the kernel, illustrating how  $ \text{warp} $ tiling integrates as our new level of hierarchy. Following that, we will take the POV of a single thread using some dummy parameters, to visualise this thread's entire lifetime: where its computation happens, and exactly where it performs its loads and stores.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//f2526241-c303-41b5-a6dc-4db901455b5a/markdown_3/imgs/img_in_image_box_88_132_587_831.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A48Z%2F-1%2F%2Fc785476690a17383f0190554383c5ec572fe6cf8b8e8beb2bf42c44785504c58" alt="Image" width="41%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//f2526241-c303-41b5-a6dc-4db901455b5a/markdown_3/imgs/img_in_image_box_228_972_478_1219.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A50Z%2F-1%2F%2F34ea137bdaee024a69d0acc4018305d534879c861027c75f0438453e5261f438" alt="Image" width="21%" /></div>


let's look exclusively at Warp 0. It has 32 threads (Lanes 0-31) and a  $ 64 \times 64 $ area to calculate.

constexpr uint WARP_STEPS_M = (WARP_TILE_M * WARP_TILE_K) / (WARPSIZE * ROWS_PER_THREAD * COLS_PER_THREAD * WARP_STEPS_K); (64 * 64) / (32 * 8 * 4 * 4) = 1

// Warp subtitle is WARP_SUB_M × WARP_SUB_K

constexpr uint WARP_SUB_M = WARP_TILE_M / WARP_STEPS_M; (64/1 = 64)

constexpr uint WARP_SUB_K = WARP_TILE_K / WARP_STEPS_K; (64/4 = 16)

So this warp will process its  $ 64 \times 64 $ region as, 4 sub tiles of size  $ 64 \times 16 $ each stacked across

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//f2526241-c303-41b5-a6dc-4db901455b5a/markdown_3/imgs/img_in_image_box_617_370_1062_721.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A52Z%2F-1%2F%2F1e51d59b9576dc8e66b8ab49d6308e78ce6fb110fa437a3a7adf8800a625400c" alt="Image" width="37%" /></div>


// Identify the thread position within the warp tile uint lane = threadIdx.x % WARPSIZE; (0,...,31)

const uint threads_per_subtle_row = WARP_SUB_K / COLS_PER_THREAD;

const uint thread_row_in_sub = lane / threads_per_subtile_row;

const uint thread_col_in_sub = lane % threads_per_subtile_row;

const uint ty = thread_row_in_sub; (0, ..., 7)

const uint tx = thread_col_in_sub; (0, ..., 3)



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>4</td><td colspan="4">WARP SUB TILE VIEW</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>4</td></tr><tr><td colspan="2">Lane 0</td><td style='text-align: center; word-wrap: break-word;'>lane 1</td><td style='text-align: center; word-wrap: break-word;'>lane 2</td><td style='text-align: center; word-wrap: break-word;'>lane 3</td></tr><tr><td colspan="2">ty = 0 tx = 0 rows = 0-7</td><td style='text-align: center; word-wrap: break-word;'>ty = 0 tx = 1 rows = 0-7</td><td style='text-align: center; word-wrap: break-word;'>ty = 0 tx = 2 rows = 0-7</td><td style='text-align: center; word-wrap: break-word;'>ty = 0 tx = 3 rows = 0-7</td></tr><tr><td colspan="2">cols = 0-3</td><td style='text-align: center; word-wrap: break-word;'>cols = 4-7</td><td style='text-align: center; word-wrap: break-word;'>cols = 8-11</td><td style='text-align: center; word-wrap: break-word;'>cols = 12-15</td></tr><tr><td colspan="2">Lane 4</td><td style='text-align: center; word-wrap: break-word;'>lane 5</td><td style='text-align: center; word-wrap: break-word;'>lane 6</td><td style='text-align: center; word-wrap: break-word;'>lane 7</td></tr><tr><td colspan="2">ty = 1 tx = 0 rows = 8-15</td><td style='text-align: center; word-wrap: break-word;'>ty = 1 tx = 1 rows = 8-15</td><td style='text-align: center; word-wrap: break-word;'>ty = 1 tx = 2 rows = 8-15</td><td style='text-align: center; word-wrap: break-word;'>ty = 1 tx = 3 rows = 8-15</td></tr><tr><td colspan="2">cols = 0-3</td><td style='text-align: center; word-wrap: break-word;'>cols = 4-7</td><td style='text-align: center; word-wrap: break-word;'>cols = 8-11</td><td style='text-align: center; word-wrap: break-word;'>cols = 12-15</td></tr><tr><td colspan="2">Lane 8</td><td style='text-align: center; word-wrap: break-word;'>lane 9</td><td style='text-align: center; word-wrap: break-word;'>lane 10</td><td style='text-align: center; word-wrap: break-word;'>lane 11</td></tr><tr><td colspan="2">ty = 2 tx = 0 rows = 16-23</td><td style='text-align: center; word-wrap: break-word;'>ty = 2 tx = 1 rows = 16-23</td><td style='text-align: center; word-wrap: break-word;'>ty = 2 tx = 2 rows = 16-23</td><td style='text-align: center; word-wrap: break-word;'>ty = 2 tx = 3 rows = 16-23</td></tr><tr><td colspan="2">cols = 0-3</td><td style='text-align: center; word-wrap: break-word;'>cols = 4-7</td><td style='text-align: center; word-wrap: break-word;'>cols = 8-11</td><td style='text-align: center; word-wrap: break-word;'>cols = 12-15</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td colspan="2">Lane 28</td><td style='text-align: center; word-wrap: break-word;'>lane 29</td><td style='text-align: center; word-wrap: break-word;'>lane 30</td><td style='text-align: center; word-wrap: break-word;'>lane 31</td></tr><tr><td colspan="2">ty = 7 tx = 0 rows = 56-63</td><td style='text-align: center; word-wrap: break-word;'>ty = 7 tx = 1 rows = 56-63</td><td style='text-align: center; word-wrap: break-word;'>ty = 7 tx = 2 rows = 56-63</td><td style='text-align: center; word-wrap: break-word;'>ty = 7 tx = 3 rows = 56-63</td></tr><tr><td colspan="2">cols = 0-3</td><td style='text-align: center; word-wrap: break-word;'>cols = 4-7</td><td style='text-align: center; word-wrap: break-word;'>cols = 8-11</td><td style='text-align: center; word-wrap: break-word;'>cols = 12-15</td></tr></table>

Now, we visualise the flow of computation from a single thread's perspective.

To visualise the flow of the computation in our structure, lets analyse the work from the POV of a Single thread

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_1/imgs/img_in_image_box_445_181_708_326.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A16Z%2F-1%2F%2F404fe967ae96c78b9a5b21c6111ddc19e996e30f69f352f5fcf47cbf2295203d" alt="Image" width="22%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_1/imgs/img_in_image_box_97_330_138_375.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A16Z%2F-1%2F%2F92e5a3d6fd29e4a8d41875431385bd6f4876394cd15be2b6a5bb9828cde12203" alt="Image" width="3%" /></div>


Our thread performs a matmul between 8 rows of shared4 and 4 tiles of sharedB, each 4 columns wide. The output of this thread four 8x4 output subtiles. Computing the matmul as sum of outer products like we saw before

Data is copied from shared4 to reg_m and from sharedB to reg_k before the outer product is accumulated into thread_results variable

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_1/imgs/img_in_image_box_142_332_1065_1425.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A17Z%2F-1%2F%2F963b8c5153fba01ca79fa9e0ef165868c2a2a2ddda04fbeca8f4572f1079ff2b" alt="Image" width="77%" /></div>


We keep accumulating

the result across all

i's and across all

sharedA and sharedB chunks

into thread_results

until the very end

when we finally

store into C

sharedA in reality is transposed as we saw before from previous kernel. For simplicity & to save up some space, I show it in its original form, although the logic is unchanged.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_1/imgs/img_in_image_box_225_1480_533_1630.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A17Z%2F-1%2F%2Fc96c07f97e6a84fdb6c4f02475594ee10d7f533e69fb9d91f1a7527351451f8b" alt="Image" width="25%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_1/imgs/img_in_image_box_742_1473_1056_1631.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A17Z%2F-1%2F%2Ff1439dda90e3170a51afe0a90aa8d15e906bbc9adc055aa20e4fd9412151b331" alt="Image" width="26%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6273e8ed-398b-4355-9cba-557c9951ead4/markdown_2/imgs/img_in_image_box_88_48_1093_295.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A19Z%2F-1%2F%2F77c08d70b984d8365a19a4ac72fa92a94edd58a9e0e7d99802042860510aedee" alt="Image" width="84%" /></div>


computation phase is complete, then store the result back into the warp's quadrant of C.

This extra level of tiling provides several benefits:

### Alignment with hardware scheduling:

The warp is the fundamental execution unit in NVIDIA GPUs. By giving each warp its own sub-tile of the output, we align our work partitioning with the way the hardware actually schedules instructions.

By doing so, each warp can execute independently. If one warp stalls on memory, others can continue executing, which keeps warp scheduler slots full and reduces idle cycles. $ ^{15} $

#### Control over shared memory access

Warp tiles keep each warp's footprint compact and the per-lane strides simple and repeatable. That makes it easier to design bank-friendly layouts. Spoiler alert! that's why SMEM load conflicts didn't show up for this kernel.

### Improved register cache locality

The register file (RF) inside each Streaming Multiprocessor stores per-thread variables. On Hopper, it’s split into multiple single-ported banks (similar to SMEM banks!). A bank can only serve one access per cycle. If two threads in the same warp try to read from the same bank in the same cycle, the accesses are serialized. This is called a bank conflict as well but for registers and it increases the time it takes to fetch operands for an instruction. Unfortunately NVIDIA’s profiling tools don’t provide metrics for these conflicts so it is hard to verify whether that was something we actually improved in this kernel.

Between the RF and the execution units are Operand Collector Units (OCUs) $ ^{16} $. Each OCU fetches source operands from the register banks and stores them in a small buffer, with space for

three 128-byte entries. If an operand is needed again soon, it can be served directly from this buffer instead of going back to the main RF. This avoids both bank conflicts and extra RF traffic.

Warp tiling helps here because each warp works on a small, fixed sub-tile of the output matrix, so it tends to reuse the same registers repeatedly in the inner loop. This makes bank conflicts less likely and increases the chances that operands can be reused directly from the OCU buffer. $ ^{17} $

Again this is a speculation, Idk really if it makes a difference, but it seems plausible.

The main parts of the code that changed looks like this:

// Iterate over the shared dimension of the SMEM tiles
for (int i = 0; i < TILE_SIZE_N; i++)
{
    // Load slice at current i iteration in sharedA's register
    for (int wSubRow = 0; wSubRow < WARP_STEPS_M; wSubRow++)
    {
        uint base_row =
        (warp_row * WARP_TILE_M) +
        (wSubRow * WARP_SUB_M) +
        (ty * ROWS_PER_THREAD);

    // Each thread loads ROWS_PER_THREAD into the register
    #pragma unroll
    for (int row = 0; row < ROWS_PER_THREAD; row += 4)
    {
        const float4 va =
        reinterpret_cast<const float4？（&sharedA[i * STRIDE_A + base_row + row])[0];

        reg_m[wSubRow * ROWS_PER_THREAD + row + 0] = va.x;
        reg_m[wSubRow * ROWS_PER_THREAD + row + 1] = va.y;
        reg_m[wSubRow * ROWS_PER_THREAD + row + 2] = va.z;
        reg_m[wSubRow * ROWS_PER_THREAD + row + 3] = va.w;
    }

    for (int wSubCol = 0; wSubCol < WARP_STEPS_K; wSubCol++)
    {
        uint col_base =
        (warp_col * WARP_TILE_K) +
        (wSubCol * WARP_SUB_K) +
        (tx * COLS_PER_THREAD);

        // Each thread loads COLS_PER_THREAD into the register x 4 times in our case since WARP_#program unroll
        for (int col = 0; col < COLS_PER_THREAD; col += 4)
        {
            const float4 vb =
            reinterpret_cast<const float4？（&sharedB[i * STRIDE_B + col_base + col])[0];

            reg_k[wSubCol * COLS_PER_THREAD + col + 0] = vb.x;
            reg_k[wSubCol * COLS_PER_THREAD + col + 1] = vb.y;
            reg_k[wSubCol * COLS_PER_THREAD + col + 2] = vb.z;
            reg_k[wSubCol * COLS_PER_THREAD + col + 3] = vb.w;
        }
    }

// Compute outer product
for (int wSubRow = 0; wSubRow < WARP_STEPS_M; wSubRow++)
{
    for (int wSubCol = 0; wSubCol < WARP_STEPS_K; wSubCol++)
    {
        #pragma unroll
        for (int im = 0; im < ROWS_PER_THREAD; im++)
        {
            float fixed_temp =
                reg_m[wSubRow * ROWS_PER_THREAD + im];

            #pragma unroll
            for (int ik = 0; ik < COLS_PER_THREAD; ik++)
            {
                float out =
                    fixed_temp * reg_k[wSubCol * COLS_PER_THREAD + ik];

                int out_idx =
                    (wSubRow * ROWS_PER_THREAD + im) *
                    (WARP_STEPS_K * COLS_PER_THREAD) +
                    (wSubCol * COLS_PER_THREAD + ik);

                thread_results[out_idx] += out;

            }
        }
    }
}
}
__syncthreads();

A += TILE_SIZE_N;     // Move right
B += TILE_SIZE_N * K; // Move down

I tested out this kernel before and after padding:

#### Unpadded warp tiling

• Compute: SM busy 74%, FMA the top pipe (64% of active cycles), executed IPC ~2.97.

Memory: ~372 GB/s, L1/TEX hit ~4.3%, Mem Busy ~55%.

- Conflicts: Shared stores reported ~4-way average bank conflicts; shared loads were not flagged.

- Pressure/occupancy: ~165 registers per thread → achieved occupancy 18%; scheduler shows a lot of “not selected” gaps (33% of inter-issue cycles).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//23007dfd-26ab-40c9-b1ea-0fcde3ee0d87/markdown_0/imgs/img_in_chart_box_85_1385_1105_1598.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A00Z%2F-1%2F%2Ff4d180cd65face3ed5b8fc156b0268784ee3e6de0a1ea268fff5af49f344ff36" alt="Image" width="85%" /></div>


#### Padded warp tiling

• Compute: SM busy ~75–76%, executed IPC ~3.03–3.04 (slight uptick).

• Memory: ~394–396 GB/s, L1/TEX hit rises to ~7–9%, Mem Busy ~52%.

• Conflicts: Shared stores drop to ~2.5-way on average. Shared loads still not flagged.

- Pressure/occupancy: ~167 registers/thread, achieved occupancy still 18%; “not selected” stalls remain a noticeable slice (31%).

So as a recap. In this warp-tiling kernel, padding mainly helped the store path (the transpose writes into  $ \text{sharedA} $), which matches the store-conflict counters dropping from about 4.0 to roughly 2.5-way. Load conflicts were not the issue here, unlike the earlier vectorised kernel. Two things quietly helped on the load side without us doing anything fancy: we use  $ \text{COLS\_PER\_THREAD} = 4 $, which spreads  $ \text{sharedB} $ lanes across more bank groups, and the warp-local sub-tile keeps lane patterns less aliasy. Together that's why the profiler did not flag shared-load conflicts in either the unpadded or padded runs.

What still holds us back is elsewhere. Register pressure keeps achieved occupancy around ~18%, which shows up as “not selected” scheduler stalls. And we’re still broadly compute-bound (FMA busy in the high-60s) with memory ~52%, so squeezing a few extra GB/s won’t move the needle as much as overlapping copies with compute or trimming registers to buy another resident warp.

#### Kernel 7: Tensor Cores (Async TMA + WGMMA)

Important Note: Starting from this kernel I am flipping dims making A = MxK and B = KxN. The reason for that is later tensor core instructions expect matrices to be in that format. The logic in all previous kernels remains the same as just a naming convention. In future iterations, I will change all code and diagrams above for consistency.

We briefly mentioned the Tensor Cores component in H100 in the intro. Let's now look closely at how they operate and how we can use them to significantly increase our performance. By the end of this kernel, we should see performance skyrocket, so let's wait and see!

One of the most significant advancements in NVIDIA's recent GPU architectures is the introduction and evolution of Tensor Cores. They are the main reason one would purchase high-

end GPUs for serious parallel compute. They weren't always present; they were first introduced with the Volta architecture (V100). This means that all of our previous kernels, optimised for standard CUDA cores, represent the state-of-the-art for pre-Volta architectures.

Tensor Cores fundamentally change the GPU's computational model. They are specialised engines purpose-built to accelerate matrix multiplication and accumulation (MMA).

- Unlike CUDA Cores that execute simple, scalar instructions (like a @ b + c), Tensor Cores execute a single instruction that performs an entire matrix operation, such as D = A @ B + C. This architecture is often compared to a Complex Instruction Set Computer (CISC) $ ^{18} $.

- Power Density: This CISC-like approach is key to their massive speed. Operating on large blocks of data per instruction dramatically reduces the per-operation overhead (like instruction decoding).

#### For example:

The Warp Group Matrix Multiply and Accumulate (WGMMA) instruction, which we will use later, is written as wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16. Those m64n64k16 denote our matrices dimensions. The outer dimensions are m and n, these come first and last, and the shared inner dimension for the accumulation, k, is in the middle. This complex instruction calculates D = A @ B + C for matrices A, B, and the accumulator C (where C is often the same physical matrix as D). Multiplying these out, we see that this instruction performs 64 * 16 * 64 = 65,536 multiply-accumulate (MAC) operations.

Compare that to our CUDA cores-only warp tiling kernel:

float out = fixed_temp * reg_k[...]; // multiplication

thread_results[out_idx] += out; // addition (accumulation)

We did only 1 MAC per instruction (FMA). To complete the same work, the CUDA Cores would need to execute 65,536 FMA instructions. In WGMMA, one warp group (128 threads), one WGMMA instruction performs all 65,536 MACs.

Let's step back for a moment as we introduced two new concepts the WGMMA and warpgroup. These concepts are unique to the Hopper architecture and did not exist on earlier GPUs. To understand why they matter, and why we will rely on WGMMA in this kernel, it helps to look

briefly at how tensor cores were programmed before Hopper and how the programming model evolved to this point.

Before Hopper, the usual way to program tensor cores was through the WMMA API (Warp Matrix Multiply Accumulate). This interface was introduced with Volta and carried through Turing and Ampere as nvcuda::wmma. It provided a high level abstraction to utilise tensor cores, and the API handled most of the internal details.

NVIDIA later exposed the underlying tensor core instructions directly. This introduced the MMA PTX instructions on Turing and Ampere. These also operate at the warp level, where 32 threads cooperate to perform smaller MMA operations on matrices. To feed these instructions correctly the architecture added a special warp wide load instruction called ldmatrix, which pulls the required packed fragments from shared memory into registers. At this stage a typical tensor core kernel followed a clear pattern inside each warp: use ldmatrix to load fragments of A and B from SMEM, issue one or more mma.sync instructions, and then write out the accumulated results.

With Hopper, tensor operations scale up from the warp level to the \textit{warp group} level, where 128 (32*4) threads cooperate on a single, much larger MMA. These instructions no longer work on small warp sized tiles, but instead operate on significantly larger blocks of \textbf{A} and \textbf{B} that must already be present in shared memory. Since WGMMA expects these tiles to appear in a specific \textit{swizzled} layout, a natural question arises.

How do we place the required matrix tiles into shared memory in the exact format that WGMMA expects, and do so quickly enough that the tensor cores never sit idle?

Thats where the Tensor Memory Accelerator (TMA) we talked about in the intro comes in.

On the H100, TMA solves the data bottleneck by acting as a dedicated, parallel copy engine:

• Bulk Loading: It moves entire 2D tiles (blocks of A and B) from GMEM to SMEM using just a single hardware command.

Asynchronous Transfer: Crucially, the transfer runs in the background. This allows the Tensor Cores to work through current data while the TMA is already fetching the next 2D tiles for the next iteration.

The "bulk loading" part hides a lot of complexity that used to be our problem as programmers. In our previous kernels, we had to write tedious code to tell each thread exactly which element(s) to grab. Now, manual indexing is offloaded to the hardware. We no longer have to micromanage threads to load specific elements from GMEM to SMEM.

Additionally, we won't need to manually handle padding to avoid SMEM Bank Conflicts like we did before. The hardware automatically applies what's known as Swizzling. This layout is complex to code by hand, so fortunately, NVIDIA implemented these patterns directly into the TMA. All we need to know is that bank conflicts are essentially handled for us "for free". For more details on the "how" behind the swizzling patterns,  $ \underline{\text{Aleksa's post}} $ goes into great depth. Here is the figure he used to showcase what a swizzled copy into SMEM looks like at a high level:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//8f1d8528-11b5-4144-8e33-d7fff73a82a8/markdown_0/imgs/img_in_image_box_115_608_1083_1292.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A13%3A56Z%2F-1%2F%2Fe7e6402b2d8136cd5b17054849bc3b66587e9df02976ec0fdd4035db23192c57" alt="Image" width="81%" /></div>


To use the TMA, we need to do three main steps:

1. Construct tensor maps for our matrices A & B (On the host).

2. Trigger TMA operations from the kernel (usually issued by just a single thread in the block).

3. Synchronise using specialised Shared Memory barriers.

#### Tensor Maps

A Tensor Map is a hardware-interpretable descriptor. It describes the shape, layout, and stride of a tensor in memory, allowing the TMA to move entire multi-dimensional tiles without any thread-level address computation.

Unlike earlier kernels, we don't pass raw pointers like  $ \text{const float}^{*} $ A as kernel arguments. Instead, we pass pointers to  $ \text{CUtensorMap} $ descriptors. This is a CUDA Driver defined structure that encodes the full metadata of the matrix (its shape, strides, and its swizzle pattern, allowing the hardware to fetch tiles directly.)

To create these maps, we use the  $ \underline{\text{cuTensorMapEncodeTiled}} $ function from the CUDA Driver API $ ^{19} $ . This function takes our description of the matrix and packs it into a 128B hardware descriptor that the TMA engine understands. Because the TMA hardware is so specialised, this 128B object must be aligned to a 128B boundary in memory, or the hardware won't even be able to read it!

The process looks like this:

1. Allocate memory for the tensor map on the device using cudaMalloc.

2. Encode the map on the Host (CPU) using the Driver API.

3. Copy the map from Host to Device using cudaMemcpy.

In the following code snippet, we perform these steps as follows:

template <const uint BlockMajorSize, const uint BlockMinorSize>
__host__ static inline CUtensorMap *
create_and_allocate_tensor_map(bf16 *tensor_ptr, uint blocks_height, uint blocks_width) {
    CUtensorMap *tensor_map;
    // Allocate device memory for the tensor map descriptor.
    CUDA_CHECK(cudaMalloc((void **))&tensor_map, sizeof(CUtensorMap)));
    // Register the tensorMap in our device memory pointers
    // resources.add_device_ptr(tensor_map);
    // Create on host
    CUtensorMap tensor_map_host;
    create_tensor_map<BlockMajorSize, BlockMinorSize>(&tensor_map_host, tensor_ptr, blocks_height, b
        // Copy descriptor to device
    CUDA_CHECK(cudaMemcpy(tensor_map, &tensor_map_host, sizeof(CUtensorMap)), cudaMemcpyHostToDevice)
    return tensor_map;
}

And the function which encodes the tensor's metadata and actually creates the tensor map looks like this:

template <const uint BlockMajorSize, const uint BlockMinorSize>
void create_tensor_map(CUtensorMap *tensor_map, bf16 *tensor_ptr, uint blocks_height, uint blocks_width,
// Starting address of memory region described by tensor (casting to void
// as the tensor map descriptor is type-agnostic.)
void *gmem_address = static_cast<void *>(tensor_ptr);
uint num_tiles_major = blocks_height;
uint num_tiles_minor = blocks_width;
// full size of the tensor in global memory (API expects the 5D supported
// tensor ranks to be defined)
uint64_t global_dim[5] = {
    static_cast<uint64_t>(BlockMinorSize * num_tiles_minor),
    static_cast<uint64_t>(BlockMajorSize * num_tiles_major),
    1, 1, 1};
// Define the tensor strides (in bytes) along each of the tensor ranks (5 - 1)
uint64_t global_strides[5] = {
    sizeof(bf16),
    sizeof(bf16) * BlockMinorSize * num_tiles_minor,
    0, 0, 0};
// Define the shape of the "box_size" -> the tile shapes a TMA ops will load
uint32_t box_dim[5] = {
    static_cast<uint32_t>(BlockMinorSize),
    static_cast<uint32_t>(BlockMajorSize),
    1, 1, 1};
uint32_t elem_strides[5] = {1, 1, 1, 1, 1};
// Create tensor map
CU_CHECK(cuTensorMapEncodeTiled(
    tensor_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_address,
    global_dim, global_strides + 1, box_dim, elem_strides,
    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

Next, let's talk about the WGMMA instructions. WGMMA instructions don't directly use raw byte addresses the way normal loads and stores do, as we did in all previous kernels. Instead, they take a packed 64-bit matrix descriptor that tells the hardware where the matrix lives in shared memory and how it is laid out.

The format of the matrix descriptor is described in the  $ \underline{\text{docs}} $ as follows:



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Bit-field</td><td style='text-align: center; word-wrap: break-word;'>Size in bits</td><td style='text-align: center; word-wrap: break-word;'>Description</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>13-0</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>matrix-descriptor-encode(Matrix start address)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>29-16</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>matrix-descriptor-encode (Leading dimension byte offset)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>45-32</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>matrix-descriptor-encode (Stride dimension byte offset)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>51-49</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>Matrix base offset. This is valid for all swizzling modes except the no-swizzle mode.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>63-62</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>Specifies the swizzling mode to be used:• 0: No swizzle• 1: 128-Byte swizzle• 2: 64-Byte swizzle• 3: 32-Byte swizzle</td></tr></table>

Originally, addresses are byte addresses. For example, an address at 16384 bytes corresponds to 0x4000 in hexadecimal. If the descriptor were to store raw byte addresses directly, it would very quickly run out of bits and severely limit the addressable range.

Instead, the hardware takes advantage of a key property: SMEM operands used by WGMMA are always at least 16B aligned. This means the lowest 4 bits of any valid address are always zero and carry no useful information.

So rather than storing byte addresses, the descriptor stores addresses in units of 16B. This same encoding is applied not only to the base address, but also to the leading dimension and stride offsets, as we can see in the table above. By doing this, the descriptor can represent much larger SMEM regions while still fitting all required metadata into a single 64-bit value that the hardware can efficiently broadcast and decode across the entire warp group.

A conceptual example of how this encoding happens looks like this:

I omit the leading zeros that would complete the full 64-bit value. Although the encoder operates on a uint64_t, the examples remain conceptually correct.

Address (hex) Binary
0x0000
0x0001
0x0002
0x0003

Eg. 1 matrix_descriptor_encode(0x0011)

1. Apply the mask ((x) & 0x3FFFF)
bitwise AND (&)
0x0001 (x) = 0000 0000 0001 0001
0x3FFFF (Mask) = 0000 0011 1111 1111 1111 1111

16th byte 0x000F
0x0010
0x0011

32nd byte 0x001F
0x0020
0x0021
0x0022

48th byte 0x002F
0x0001

2. Shift by 4 bits >> 0x4
0000 0000 0001 0001
Drop the lowest 4 bits
0000 0000 0000 0001

Eg. 2 matrix_descriptor_encode(0xABCDEF)
1. Apply the mask ((x) & 0x3FFFF)
bitwise AND (&)
0xABCDEF (x) = 1010 1011 1100 1101 1110 1111
0x3FFFF (Mask) = 0000 0011 1111 1111 1111 1111

0000 0011 1100 1101 1110 1111
Everything above bit 17 is forced to zero.

2. Shift by 4 bits >> 0x4
0000 0011 1100 1101 1110 1111
Drop the lowest 4 bits
0000 0000 0011 1100 1101 1110 1110

The encoding logic and descriptor construction must run on the device, since WGMMA matrix descriptors are built inside the kernel. We construct the matrix descriptor in the make_smem_descriptor function.

We also will first need to convert the generic pointer bf16* into a shared-memory address using  $ \_\_cva\_generic\_to\_shared $ before encoding it. This step is subtle but essential. WGMMA is

not a C++ abstraction, but a low-level hardware instruction that expects a SMEM byte address in a very specific format. A regular CUDA C++ pointer does not explicitly encode its address space (i.e. Global, Shared etc.), so we cannot directly use or encode it. Instead, we must first convert the pointer into a concrete SMEM address that the hardware understands, and only then compress and pack it into the matrix descriptor $ ^{20} $. The code for both functions look like this:

__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) {
    return ((x) & 0x3FFFF) >> 4;
}

__device__ uint64_t make_smem_desc(bf16* ptr) {
    uint32_t address = static_cast<uint32_t>(__cva_generic_to_shared(ptr));
    // Initialise an empty 64 bit descriptor
    uint64_t desc = 0x000000000000000;
    // bitwise OR
    // sets bits [13:0] encoded matrix start address
    desc != matrix_descriptor_encode(address);
    // sets bits [29:16] leading dimension byte offset
    desc != matrix_descriptor_encode(static_cast<uint64_t>(16)) << 16;
    // sets bits [45:32] stride dimension byte offset
    desc != matrix_descriptor_encode(static_cast<uint64_t>(1024)) << 32;
    // sets bits [62:63] swizzle mode
    desc != 11lu << 62;
    return desc;
}

In the make_smem_desc function, we first initialise an empty 64-bit descriptor that we will eventually return. We then fill this descriptor field by field according to the matrix descriptor layout above.

First, we encode the matrix start address and place it in bits [13:0] of the descriptor. This represents the base address of the matrix in shared memory, encoded in units of 16 bytes. Next, we encode the leading dimension byte offset and place it in bits [29:16]. This describes how far (in bytes) the hardware must move to advance along the leading dimension of the matrix.

The third field is the stride dimension byte offset, which is placed in bits [45:32]. As described in the documentation:

######### 9.7.15.5.1.2.1.2. Stride Dimension Byte Offset

The stride dimension byte offset is defined differently for transposed and non-transposed matrices. The stride dimension byte offset is defined as follows for matrices whose element types are normalized to 128-bits:



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Major-ness</td><td style='text-align: center; word-wrap: break-word;'>Definition</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K-Major</td><td style='text-align: center; word-wrap: break-word;'>The offset from the first 8 rows to the next 8 rows.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MN-Major</td><td style='text-align: center; word-wrap: break-word;'>• Interleave: offset from the first row to the next row.• Swizzled layout: offset from the first 8 columns to the next 8 columns</td></tr></table>

Conceptually, this field answers the question:

“How far (in bytes) do we move to go from columns 0–7 to columns 8–15 (along the K dimension)?”

We haven’t introduced our exact tile shapes yet, but spoiler alert:  $ \underline{\text{sharedA}} $ will be a  $ 64 \times 64 $ matrix. Each column contains 64 bf16 elements, and each bf16 is 2 bytes, so a single column is 128 bytes wide. To jump 8 columns along K, we therefore need:  $ 8 \times 128 $ bytes = 1024 bytes. So we encode the stride dimension byte offset as 1024.

Finally, the last field specifies the swizzling mode, stored in bits [63:62]. Since we are using 128-byte swizzling, we set this field to 1. This field does not go through the encoding function, as it is a fixed enumerated value rather than a byte offset.

#### Kernel Structure

Now, let's get to the main part and talk about the kernel itself and start putting everything together. With the only caveat that we will not go into the detail of how we define the WGMMA instruction now. We will leave it as a black box for now, just for the sake of the narrative, and we'll come back to it in detail after.

Before looking at any code for the kernel I would like to start first by laying out the high level kernel flow structure and showing visually how that would look like.

1. We start with the same block tiling strategy we've used throughout this series. This is our GMEM view and the highest level of abstraction.

2. During each iteration over the K dimension, we use the TMA to load full 2D tiles of A and B from GMEM into SMEM.

3. The warp group then issues the WGMMA operations on these tiles. In our kernel, that means issuing four m64n64k16 WGMMA instructions per K iteration.

4. This repeats until all k tiles have been processed, with results accumulated in registers.

5. At the end, each thread stores its register fragment back to global memory, producing the final output tile in C

Notice I flipped the indices for A from  $ (M \times N) $ to  $ (M \times K) $, and for B from  $ (N \times K) $ to  $ (K \times N) $, to align with the expectations of tensor core instructions.

 $$ M_{1},N_{1},K=8192 $$ 

TILE_SIZE_M = 64

TILE_SIZE_N = 64

TILE_SIZE_K = 64

WGMMA_M = 64

WGMMA_N = 64

WGMMA_K = 16

NUM_THREADS = 128

A and B are no longer raw pointers used by threads.

They are accessed through tensor maps, and tiles are moved into shared memory by TMA.

The view here is the "logical view". In the "physical memory view", A is row-major but B is column-major.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_126_843_251_990.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A57Z%2F-1%2F%2F6f08aa1615a7b99a84b14a998601ca85a6e8c579807946312085fa0f6edb8727" alt="Image" width="10%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_128_1032_257_1167.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A00Z%2F-1%2F%2Fb6e147f84ed901cd0b307f16a6fee47e6d80bef8bd0fbe6aeaf6e716bfbfa63d" alt="Image" width="10%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Physical View</div> </div>


As a result, when we access SB[0], SB[16], SB[32], and SB[48], we are moving the pointer by 16 elements in the physical memory layout, but this corresponds to moving 16 elements down along the K dimension in the logical view of matrix B.

We do 4 tensor core MMAs, one during each step, and accumulate into the same tile.

We issue them sequentially in the code, but they execute asynchronously on the

② Shared Memory View

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_345_168_908_674.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A00Z%2F-1%2F%2F450e4b3d48d7b413b5036c3305b50b5a92f63c81201d03d207b14e16103e66e7" alt="Image" width="47%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_596_707_805_920.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A01Z%2F-1%2F%2F6dd415634ec1c29e935b0c2a568c54902a76102e05d90009d124e5dfe3c89bad" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_360_915_578_1126.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A02Z%2F-1%2F%2Fb4fbad5f9ae0c74a6416fab0034ec44f7e630d5e3afb055a01670acf501b9984" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_610_934_809_1120.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A02Z%2F-1%2F%2F0cdf0318ba9352ed7d4dd0eea69a86fa8c4f672c6e52825948081380ed02e1fb" alt="Image" width="16%" /></div>


### 2.1

wgmma64<1, 1, 1, 0, 0>(d,

&shared4[0],

&sharedB[0]);

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_364_1437_582_1632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A03Z%2F-1%2F%2Ff326cc9a96a072ee004c971ed3d079e582c06e226db0eba610199148e17c6fcb" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//54c27880-a5d1-44b8-9224-9e926eff62b3/markdown_3/imgs/img_in_image_box_598_1230_810_1628.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A37%3A03Z%2F-1%2F%2F8434996adc8d2cdd33323e78aeaffbe402b6ab0b646808788d62c0b21cfafc4f" alt="Image" width="17%" /></div>


##### hardware.

Tell the hardware: "this war group is ready to start an MMA batch."

2] Queue 4 MMAs

Each wgmma64 instruction

pushes one MMA operation

into the warp group's queue.

3] Commit the batch

Tell the hardware: "I am done

queuing MMAs for this warp

group, start processing them."

4] Wait for completion

Do not move forward until all committed MMAs for this warp group have finished and the accumulator registers have been updated.

wgmma64<1, 1, 1, 0, 0>(d,

&sharedA[WGMMA_K],

&sharedB[WGMMA_K]);

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_368_52_577_80.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A50Z%2F-1%2F%2Fec71541df8515e22bcc2f9f9caa13188381b735d2e70efc26340f66d041f38a7" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_373_125_416_163.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A51Z%2F-1%2F%2F420838f71ee341216de81443b7e9841d3f262c0eeeedc61e35ee1b4ad8ddb8dc" alt="Image" width="3%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_607_147_809_358.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A53Z%2F-1%2F%2Ff378af67a84dff27fede32482a97c79c90a2ab64b6fb351f5d8d26e089fba190" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_371_352_583_561.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A55Z%2F-1%2F%2Fe51fc37fe404eb587c71d98e7eea477030c752e7b92a2bddbe373375bc85f249" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_619_372_810_557.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A56Z%2F-1%2F%2F178e69978504b80fb708b5a3b93069fa48a3ae56be297c1db32e2e2b7ce01260" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_374_607_414_643.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A58Z%2F-1%2F%2F78649caff4039a940fb6659b67387f87e81d29c52e317654b41a5eb3b01b00a7" alt="Image" width="3%" /></div>


wgmma64<1, 1, 1, 0, 0>(

&sharedA[2 * WGMMA_K],

&sharedB[2 * WGMMA_K]);

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_608_622_809_835.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A19%3A59Z%2F-1%2F%2F80d5f7565332ccec0683d485b78eb5945bc7e0a30c215f1e40b32c8d2ee12da5" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_372_832_584_1040.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A00Z%2F-1%2F%2F54f453890e3ed340f7072a653138fcbb58fa0372f368340e0225a8786f3bfdad" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_617_854_808_1041.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A02Z%2F-1%2F%2F8b31181058e7f0e8076aa407214865ce403bfe5791dab8379494e84c1027f25b" alt="Image" width="16%" /></div>


wgmma64<1, 1, 1, 0, 0>(

&sharedA[3 * WGMMA_K],

&sharedB[3 * WGMMA_K]);

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_609_1105_809_1317.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A03Z%2F-1%2F%2Ff36cc2ad673ae50c14ba5ad10c42f785afa8b9ff5ee2ae4f59708638c3fb808e" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_371_1315_583_1522.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A05Z%2F-1%2F%2Fb01fa898fe67751bff8fc482061be9565163581e5ba3ed1eb5919fc0b4abd85a" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_620_1331_813_1517.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A06Z%2F-1%2F%2F8e829651f05543dadcad082c90bb9f004f3dc4fce741fe2f2aaeaf5934e4465f" alt="Image" width="16%" /></div>


During each step, we accumulate an outer product, producing the final result by the last iteration.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//0818ef7b-955a-4a6f-bfb2-0a11147df7b8/markdown_0/imgs/img_in_image_box_850_423_1102_651.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A20%3A08Z%2F-1%2F%2F551de06be64618621ed14cfc0c5cce3eae3ba827ca037d23aa65fd672cd04a32" alt="Image" width="21%" /></div>


with a subtitle of sharedB to update an accumulator tile of size TILE_SIZE_M(64) × TILE_SIZE_N(64).

The operand placement rules tell us:

sharedA can live in registers or shared memory.

sharedB must live in shared memory.

- The accumulator D must live in registers (C's tile) in the drawing.

Clearly, no single thread can hold a full  $ 64 \times 64 $ accumulator. Instead, the accumulator is distributed across the entire warp group. In our case, the warp group consists of 128 threads, and all 128 threads cooperate to execute each m64n64k16 WGMMA instruction. Within a single k-iteration, the warp group issues multiple WGMMA instructions back-to-back, each operating on a different slice of the k dimension (2.1, 2.2, etc) and accumulating into the same per-thread registers. Together, these instructions build up the full  $ 64 \times 64 $ output tile.

This layout is not something we choose manually. It is fixed by the hardware and described in section  $ \underline{9.7.15.5.1.1} $ of the PTX documentation, which defines the register fragment layout for m64n64k16 and explains how the accumulator tile is distributed across the warp group.

In the code, this shows up when we initialise the per-thread accumulator registers:

// Initialise thread's accumulator
// d[4][8] = 32 floats per thread
float d[WGMMA_N / 16][8];
memset(d, 0, sizeof(d));

Each thread owns exactly 32 floating-point accumulator values, which together form that thread's fragment of the overall  $ 64 \times 64 $ output tile. During each WGMMA step, these registers are updated in place. Next, we create two SMEM barriers and initialise them to synchronise writes into  $ \text{sharedA} $ and  $ \text{sharedB} $. Both barriers are initialised with all 128 threads in the warp group.

// SMEM barriers for A and B
__shared__ barrier barA;
__shared__ barrier barB;

if (threadIdx.x == 0) {
    init(&barA, blockDim.x);
    init(&barB, blockDim.x);
    cde::fence_proxy_async_shared_cta();
}
__syncthreads();

Notice, even though we use the cuda::barrier<cuda::thread_scope_block> API (barrier was aliased), we are still issuing a single __synthreads(). The reason for this is due to a bootstrapping problem.

As stated in the  $ \underline{docs} $, before threads can start synchronising using these barriers, the barrier must first be initialised from within the kernel. But, how do threads synchronise in order to initialise the barrier in the first place?

This is why we still use  $ \_{syncthreads} $(. We briefly fall back to an older synchronisation primitive just once, to ensure all threads are synchronised after the barrier has been initialised (since we already seen in earlier kernels  $ \_{syncthreads} $) doesn't need to be initialised). After this one-time bootstrap, we can safely use  $ \_{cuda}::barrier $ normally for the rest of the kernel.

We then start the outer loopiterating over num_blocks_k (The shared dim), just like in all our previous kernels, and begin issuing bulk loads using the TMA:

barrier::arrival_token tokenA, tokenB;
for (int block_k_iter = 0; block_k_iter < num_blocks_k; block_k_iter++) {
    // Async loads (Only 1 thread launches the TMA op)
    if (threadIdx.x == 0) {
        // Thread 0 launches async bulk tensor copy operations for both matrices
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sharedA[0], tensorMapA, block_k_iter * TILE_S)
        // Signal barrier and wait for both loads to complete
        tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sharedA));
        cde::cp_async_bulk_tensor_2d_global_to_shared(&sharedB[0], tensorMapB, block_k_iter * TILE_S)
        tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(sharedB));
    }
    else {
        // Other threads arrive at barrier to synchronise data loads
        tokenA = barA.arrive();
        tokenB = barB.arrive();
    }
    // All threads wait for async loads to complete
    barA.wait(std::move(tokenA));
    barB.wait(std::move(tokenB));
    __syncthreads();
}

During each iteration over the K dimension, a single thread in the block (thread 0) is responsible for launching the TMA loads for both matrices A and B using cp_async_bulk_tensor_2d_global_to_shared. These instructions enqueue asynchronous bulk copies that move full 2D tiles from GMEM into SMEM based on the tensor maps we constructed earlier. Immediately after issuing each copy, thread 0 calls barrier_arrive_tx, which does two things: it signals its arrival at the barrier, and it informs the barrier of how many bytes are expected to be written by the asynchronous copy. All other threads in the block simply

call bar.arrive(), contributing their arrival without attaching any data transfer. Finally, all threads wait on the barrier using bar.wait(token) (See the  $ \underline{\text{docs}} $ for this one). This wait only completes once all threads in the block have arrived and the TMA engine has finished writing the full tile into SMEM.

At that point, we are guaranteed that the SMEM tiles are fully populated and visible to all threads, and it is safe to proceed to the WGMMA compute phase. This is where the warp group executes the WGMMA instructions that actually perform the MMAs. The compute phase follows these steps:

1. Fence the warp group state: We first issue wgmma.fence.sync.aligned. Conceptually, this indicates that all relevant register and SMEM writes across the warp group are complete and visible, and that the warp group is ready to begin issuing WGMMA instructions.

2. Issue the WGMMA operations: We then sequentially issue multiple asynchronous WGMMA operations using wgmma.mma_async. In the code, each call to wgmma64 is a thin wrapper around a single wgmma.mma_async.m64n64k16 instruction, which we intentionally treat as a black box for now and will look into in detail next. Each WGMMA instruction computes a  $ 64 \times 64 \times 16 $ matrix multiply and accumulates into the same per-thread accumulator registers. Across the four calls, we are effectively stepping through different slices of the k dimension while accumulating into the same  $ 64 \times 64 $ output tile. These wgmma.mma_async instructions are asynchronous: issuing them does not imply immediate completion. Instead, they are queued by the hardware for later execution.

3. Commit the WGMMA group: Create a wgmma-group and commit all the prior outstanding wgmma.mma_async operations into the group, by using wgmma.commit_group operation.

4. Wait for completion of the required wgmma-group wgmma.wait_group.

5. Proceed once complete: Once the WGMMA group completes, all issued wgmma.mma_async operations have been executed, and the accumulated results are safely available in registers. At this point, the kernel can either move on to the next K tile or proceed to the store phase.

warpgroup_commit_batch(); // asm volatile("wgmma.commit_group.sync.aligned;\\n" :: "memory");
warpgroup_wait<0>(); // asm volatile("wgmma.wait_group.sync.aligned %0;\\n" :: "n" (N) : "memory")

The last missing piece is actually the WGMMA instruction itself. Above, I intentionally focused on the overall kernel structure first: how tiles are loaded with TMA, how synchronisation works, and how the compute phase is organised. We already saw the wgmma64 function being called during the compute phase, but so far we have treated it as a black box. Now we can finally open it up.

The wgmma64 function is a thin wrapper around the inline PTX instruction: wgmma.mma_async.m64n64k16.f32.bf16.bf16. Its entire shape and signature are dictated by the hardware interface:

template <int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ void wgmma64(float d[4][8], bf16 *sharedA, bf16 *sharedB)
{
    uint64_t desc_a = make_smem_desc(&sharedA[0]);
    uint64_t desc_b = make_smem_desc(&sharedB[0]);

Each call begins by constructing two matrix descriptors, one for matrix A and one for matrix B. These descriptors encode where the matrices live in SMEM and how they are laid out. As discussed earlier, WGMMA does not accept raw pointers; it consumes these packed 64-bit descriptors instead.

The core of the function is the inline PTX block:

asm volatile(
    "\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    {"0, %1, %2, %3, %4, %5, %6, %7, "
    " %8, %9, %10, %11, %12, %13, %14, %15, "
    " %16, %17, %18, %19, %20, %21, %22, %23, "
    " %24, %25, %26, %27, %28, %29, %30, %31}, "
    " %32, "
    " %33, "
    " %34, %35, %36, %37, %38; n"
    "\n"
    :"+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
    "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
    "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
    "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
    "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
    "+f"(d[3][6]), "+f"(d[3][7])

: "1"(desc_a), "1"(desc_b), "n"(int32_t(ScaleD)), "n"(int32_t(ScaleA)),
"n"(int32_t(ScaleB)), "n"(int32_t(TransA)), "n"(int32_t(TransB)));

The long list {%0 ... %31} corresponds to the accumulator registers owned by the calling thread. These are both inputs and outputs, which is why they are marked with "++f" in the operand list. Each WGMMA instruction reads the current values from these registers, performs the MMA, and writes the updated results back into the same registers.

The next two operands, \%32 and \%33, are the matrix descriptors for A and B in SMEM. The final operands encode scaling and transpose flags, which are template parameters so they can be compile-time constants and directly embedded into the instruction.

Once all WGMMA instructions for a given  $ \kappa $-iteration have been issued and completed, the accumulator registers contain the final results for the output tile. The last step is to write these values back to global memory.

I'll first show the code snippet responsible for the stores. Then, I'll revisit the full register fragment layout for the accumulator D (which corresponds to C in our code), as defined in the documentation. However, instead of trying to interpret the entire warp-group layout at once, I'll explain it by focusing on a single thread (specifically thread 0). By understanding how one thread's register fragments map to output elements, the full layout naturally falls into place.

for (int m_it = 0; m_it < TILE_SIZE_M / WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < TILE_SIZE_N / WGMMA_N; ++n_it) {
        for (int w = 0; w < WGMMA_N / 16; ++w) { // w = {0, 1, 2, 3}
        // (16 * w) selects the base col of the 16 col block
        int col = 16 * w + 2 * (tid % 4);
        #define IDX(i, j) ((j + n_it * WGMMA_N) * M + ((i + m_it * WGMMA_M))
        // Apply alpha scaling to accumulator results and add beta*C
        block_C[IDX(row, col)] = __float2bfloat16(alpha * d[w][0] + beta * bfloat162float(block_C[IDX(row, col + 1)]) = __float2bfloat16(alpha * d[w][1] + beta * bfloat162float(block_C[IDX(row + 8, col)]) = __float2bfloat16(alpha * d[w][2] + beta * bfloat162float(block_C[IDX(row + 8, col + 1)]) = __float2bfloat16(alpha * d[w][3] + beta * bfloat162f1
        block_C[IDX(row, col + 8))] = __float2bfloat16(alpha * d[w][4] + beta * bfloat162float(block_C[IDX(row, col + 9))] = __float2bfloat16(alpha * d[w][5] + beta * bfloat162float(block_C[IDX(row + 8, col + 8))] = __float2bfloat16(alpha * d[w][6] + beta * bfloat162f1
        block_C[IDX(row + 8, col + 9))] = __float2bfloat16(alpha * d[w][7] + beta * bfloat162f1
        #undef IDX
    }
}

Here, each thread computes the  $ \text{row} $ index it is responsible for based on its  $ \text{warp} $ and  $ \text{lane} $. The nested loops that follow iterate over the logical tiles in the  $ \text{M} $ and  $ \text{N} $ dimensions, and over the internal fragment structure. For each iteration, the thread writes out the corresponding elements from its accumulator registers into the correct positions in GMEM.

This is how the register fragment layout looks like for all threads, focusing on thread 0 only as an example:

for (int w = 0; w < WGMMA_N / 16; ++w) { // w = {0, 1, 2, 3}

Each w corresponds to one 16 column wide slice of the 64 column output tile.

So the base column is:

w = 0 gives columns 0 to 15

w = 1 gives columns 16 to 31

w = 2 gives columns 32 to 47

w = 3 gives columns 48 to 63

int col = 16 * w + 2 * (tid % 4);

For a fixed w, one thread writes 8 values into

two rows: row and row + 8

four columns: col, col + 1, col + 8, col + 9

So per w it is a 2 by 4 stamp.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a8c3f69-6fda-4455-bb65-e1a0a8d67194/markdown_0/imgs/img_in_image_box_138_425_816_661.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A29%3A27Z%2F-1%2F%2F2a1251944e756dca16119e7f2fb2c1ed932a224a3b3d5dc3e3bd6829388e30a3" alt="Image" width="56%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a8c3f69-6fda-4455-bb65-e1a0a8d67194/markdown_0/imgs/img_in_chart_box_283_733_828_1029.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A29%3A27Z%2F-1%2F%2Fce0b04162dfa6867a271c5ddc58642b74cd87f787102fe92073a7a8f6b6bb92f" alt="Image" width="45%" /></div>


Two values are

grouped

together



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{1} $ T1: $ d_{1} $ T2: $ d_{1} $ T3: $ d_{1} $ T4: $ d_{1} $ T5: $ d_{1} $ T6: $ d_{1} $ T7: $ d_{1} $ d1</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{4} $ d5] T1: $ d_{4} $ d5] T2: $ d_{4} $ d5] T3: $ d_{4} $ d5] T4: $ d_{4} $ d5] T5: $ d_{4} $ d5] T6: $ d_{4} $ d5] T7: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{x} $ d1] T1: $ d_{x} $ d1] T2: $ d_{x} $ d1] T3: $ d_{x} $ d1]</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>T28: $ d_{1} $ T29: $ d_{1} $ T30: $ d_{1} $ T31: $ d_{1} $ d1</td><td style='text-align: center; word-wrap: break-word;'>T28: $ d_{4} $ d5] T29: $ d_{4} $ d5] T30: $ d_{4} $ d5] T31: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{2} $ d3] T1: $ d_{2} $ d3] T2: $ d_{2} $ d3] T3: $ d_{2} $ d3] T4: $ d_{2} $ d3] T5: $ d_{2} $ d3] T6: $ d_{2} $ d3] T7: $ d_{2} $ d3</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{6} $ d7] T1: $ d_{6} $ d7] T2: $ d_{6} $ d7] T3: $ d_{6} $ d7] T4: $ d_{6} $ d7] T5: $ d_{6} $ d7] T6: $ d_{6} $ d7] T7: $ d_{6} $ d7]</td><td style='text-align: center; word-wrap: break-word;'>TO: $ d_{z} $ d1] T1: $ d_{z} $ d1] T2: $ d_{z} $ d1] T3: $ d_{z} $ d1]</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>15</td><td style='text-align: center; word-wrap: break-word;'>T28: $ d_{2} $ d3] T29: $ d_{2} $ d3] T30: $ d_{2} $ d3] T31: $ d_{2} $ d3</td><td style='text-align: center; word-wrap: break-word;'>T28: $ d_{6} $ d7] T29: $ d_{6} $ d7] T30: $ d_{6} $ d7] T31: $ d_{6} $ d7]</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>T32: $ d_{1} $ T33: $ d_{1} $ d1] T34: $ d_{1} $ d1] T35: $ d_{1} $ d1</td><td style='text-align: center; word-wrap: break-word;'>T32: $ d_{4} $ d5] T33: $ d_{4} $ d5] T34: $ d_{4} $ d5] T35: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>T32: $ d_{z} $ d1] T33: $ d_{z} $ d1] T34: $ d_{z} $ d1] T35: $ d_{z} $ d1]</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>31</td><td style='text-align: center; word-wrap: break-word;'>T60: $ d_{2} $ d3] T61: $ d_{2} $ d3] T62: $ d_{2} $ d3] T63: $ d_{2} $ d3</td><td style='text-align: center; word-wrap: break-word;'>T60: $ d_{4} $ d5] T61: $ d_{4} $ d5] T62: $ d_{4} $ d5] T63: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>T64: $ d_{1} $ T65: $ d_{1} $ d1] T66: $ d_{1} $ d1] T67: $ d_{1} $ d1</td><td style='text-align: center; word-wrap: break-word;'>T64: $ d_{4} $ d5] T65: $ d_{4} $ d5] T66: $ d_{4} $ d5] T67: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>T64: $ d_{x} $ d1] T65: $ d_{x} $ d1] T66: $ d_{x} $ d1] T67: $ d_{x} $ d1]</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>47</td><td style='text-align: center; word-wrap: break-word;'>T92: $ d_{2} $ d3] T93: $ d_{2} $ d3] T94: $ d_{2} $ d3] T95: $ d_{2} $ d3</td><td style='text-align: center; word-wrap: break-word;'>T92: $ d_{4} $ d5] T93: $ d_{4} $ d5] T94: $ d_{4} $ d5] T95: $ d_{4} $ d5]</td><td style='text-align: center; word-wrap: break-word;'>...</td></tr></table>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a8c3f69-6fda-4455-bb65-e1a0a8d67194/markdown_1/imgs/img_in_image_box_114_56_1098_204.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A29%3A28Z%2F-1%2F%2F6cd73deda246503ea85a799b08d0bd65fe05866f0cab3df939326c6675ed836d" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">WGMMA .m64nNk16 register fragment layout for accumulator matrix D.</div> </div>


At this point, we have walked through the entire kernel end-to-end, both from a code perspective and from the underlying hardware execution model. With all the pieces in place, the next step is to benchmark the kernel and look at the performance results.

We achieve throughput of 280.4 TFLOP/s, a HUGE improvement from our last kernel, which only achieved 41.4 for the full FP32 path and 31.5 for the mixed precision. Simply a different ball game.

Performance compared to the full FP32 cuBLAS benchmark is now ~544%, but obviously from now on this comparison isn't "fair" as this cuBLAS version doesn't use tensor cores; I just wanted to put them together to see the big difference.

Our real benchmark from now on is the cuBLAS with bf16 and tensor cores activated. For that, we achieve 37.8%. (Which btw, even though in earlier kernels I reported the FP32 comparative relative performances, I also tested them out in mixed precision compared to the cuBLAS with tensor cores, and the warp tiling achieved only 4.3%, so technically we jumped from 4.3% to 37.8%, almost a 9x improvement.

### Kernel 8: Exploring WGMMA Shapes

So far, we have only experimented with a single WGMMA shape: m64n64k16. Unlike traditional CUDA kernels, where we are free to experiment with arbitrary tile sizes as long as the math works out, tensor core MMA operations are much more constrained. NVIDIA only supports a limited, fixed set of matrix shapes for the operands A, B, and the accumulator C, as documented in the  $ \underline{\text{PTX ISA specification}} $ (See table below).

Each of these supported MMA shapes corresponds to a specific hardware instruction and determines the size of the output tile produced by a single WGMMA operation. Some shapes naturally produce larger accumulator tiles, while others result in smaller ones. This directly affects how much work a warp group performs per instruction and, consequently, how the kernel needs to be structured around it.

Naturally, if we can choose an MMA shape that allows each warp group to produce more output elements per instruction, we can expect higher performance, since more arithmetic work is performed per issued WGMMA. Of course, this only holds as long as we are not limited by other factors such as register pressure which in turn could lead to reduced occupancy.

For this kernel, our goal is to explore different WGMMA configurations and evaluate which ones are the best fit for the H100 architecture. Rather than exhaustively testing every possible option, we will focus on a small subset of bf16-supported shapes and compare their impact on performance.

Below are the bf16 WGMMA shapes supported by the hardware. From this list, we will select a few representative candidates to experiment with and analyse further.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Multiplicand Data type</td><td style='text-align: center; word-wrap: break-word;'>Sparsity</td><td style='text-align: center; word-wrap: break-word;'>Shape</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Floating-point - .f16</td><td rowspan="2">Dense</td><td rowspan="3">.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16, .m64n48k16, .m64n48k16, .m64n56k16, .m64n64k16, .m64n72k16, .m64n80k16, .m64n88k16, .m64n96k16, .m64n104k16, .m64n112k16, .m64n128k16, .m64n128k16, .m64n136k16, .m64n144k16, .m64n152k16, .m64n168k16, .m64n168k16, .m64n176k16, .m64n184k16, .m64n192k16, .m64n208k16, .m64n288k16, .m64n216k16, .m64n224k16, .m64n232k16, .m64n248k16, .m64n256k16</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Alternate floating-point format - .bf16</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Alternate floating-point format - .tf32</td><td style='text-align: center; word-wrap: break-word;'>Sparse</td></tr></table>

Only the N dimension changes. M is fixed at 64, K is fixed at 16 for these bf16 dense shapes.

Visually, this kernel is almost identical to the previous one. The key difference is the introduction of an outer loop that allows us to cover a larger TILE_SIZE_M. To make this concrete, we can imagine increasing TILE_SIZE_M from 64 to 128 and see how the kernel now iterates over two M-tiles instead of one within a single block.

 $$ M_{1},N_{1},K=8192 $$ 

 $$ W G M M A\_{K}=16 $$ 

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a8c3f69-6fda-4455-bb65-e1a0a8d67194/markdown_3/imgs/img_in_image_box_203_68_1094_1453.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A29%3A31Z%2F-1%2F%2F17ed99cbc3e5e8a6a1eeb188cf023df0bc4c401b4674847cedbf8bfa200bf32b" alt="Image" width="74%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d5b29d48-06ff-4081-a8ba-38cbf3cfea56/markdown_0/imgs/img_in_image_box_272_42_1074_1561.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A39%3A26Z%2F-1%2F%2Fccd3047ea8a4f4a5cc16e9f066bcaf0a2d9a6aa75927e2bb3ad8674b84d4205e" alt="Image" width="67%" /></div>


<div style="text-align: center;"><div style="text-align: center;">We then continue with steps 2.1.3 and 2.1.4 to accumulate the final results for this  $ 64 \times 128 $ output tile, exactly the same way we did in the previous kernel. In this case, m_it remains fixed in the outer loop, while k_it iterates over  $ \{0, 1, 2, 3\} $,</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d5b29d48-06ff-4081-a8ba-38cbf3cfea56/markdown_1/imgs/img_in_image_box_425_62_932_351.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A39%3A32Z%2F-1%2F%2F64781820b7ca8780e9045262e36100af87ef9c72ad4ac7da1e05b9afea7c163d" alt="Image" width="42%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d5b29d48-06ff-4081-a8ba-38cbf3cfea56/markdown_1/imgs/img_in_image_box_278_452_1074_1177.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A39%3A32Z%2F-1%2F%2F25d7bfd567c86542892599044e8cfd714bcc17ba97a48e7388ce6f56ebf5f438" alt="Image" width="66%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d5b29d48-06ff-4081-a8ba-38cbf3cfea56/markdown_1/imgs/img_in_image_box_287_1234_1075_1635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A39%3A33Z%2F-1%2F%2Fe342feb5759855b5fdf2647390628f5349621fdc4be82c7b64b5b90f8fa937af" alt="Image" width="66%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d5b29d48-06ff-4081-a8ba-38cbf3cfea56/markdown_2/imgs/img_in_image_box_276_44_1085_752.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A39%3A37Z%2F-1%2F%2Fd76fd33e6bf775dbaaabfd9d2e290b864a57ce09b2416553f1ad3f0195a2df79" alt="Image" width="67%" /></div>


With TILE_SIZE_M = 128, TILE_SIZE_N = 128, and TILE_SIZE_K = 64, and knowing from the WGMMA shape table that WGMMA_K is fixed at 16, the K dimension is still partitioned into four vertical panels, exactly as in the previous kernel.

What changes is the TILE_SIZE_M dimension. The WGMMA shape table tells us that WGMMA_M is fixed at 64, so a single WGMMA operation can only produce 64 rows of output at a time. Because our block now covers 128 rows, we must explicitly loop over the TILE_SIZE_M dimension and invoke WGMMA twice, once for the first 64 rows and once for the second 64 rows, in order to cover the full output tile.

For this kernel, the structure is therefore:

1. Pick WGMMA_N = TILE_SIZE_N when supported, to cover the full block width in one instruction.

2. Loop over m_it to cover TILE_SIZE_M.

3. Loop over k_it to cover TILE_SIZE_K.

Otherwise, the kernel remains logically the same in terms of TMA loads, SMEM layout, and stores; the primary difference lies in how the compute phase is structured around the WGMMA

instruction shape. Below for example is how the new kernel's compute phase would look like if we used the m64n128k16 shape and increased TILE_SIZE_M = 128:

The core of this kernel is therefore the compute phase, which looks like this:

// 2. Compute phase using WGMMA tensor cores instructions
warpgroup_arrive();
// Outer loop over TILE_SIZE_M in WGMMA_M steps
// If we have two warp groups, we let each work on a different partition of TILE_SIZE_M
// @example:
#pragma unroll
for (int m_iter = 0; m_iter < rows_per_warp_group / WGMMA_M; m_iter++) {
    bf16* sharedA_wgmma_tile_base = sharedA + ((warp_group_idx * rows_per_warp_group) + (m_iter * WGMMA_K_steps) + (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_iter, 0, 0]) * (d[m_



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>WGMMA_N</td><td style='text-align: center; word-wrap: break-word;'>TFLOP/s</td><td style='text-align: center; word-wrap: break-word;'>Perf. relative to cuBLAS %</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>230.2</td><td style='text-align: center; word-wrap: break-word;'>31.7%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>407.7</td><td style='text-align: center; word-wrap: break-word;'>56.9%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>70.3</td><td style='text-align: center; word-wrap: break-word;'>9.7%</td></tr></table>

After experimenting with a few different WGMMA_N shapes, we see the expected behaviour that we alluded to earlier. A value of 128 gives the best balance between instruction efficiency and memory reuse, 64 comes close behind and matches our previous kernel, 32 underutilises the tensor cores, and 256 explodes register pressure, collapsing performance. Overall, this gives us another ~1.5× improvement over the last kernel, and we now reach 56.9% of cuBLAS performance, meaning we are roughly halfway there.

### Profiling

At the start of the previous kernel's section we asked the question:

“How do we place the required matrix tiles into shared memory in the exact format that WGMMA expects, and do so quickly enough that the tensor cores never sit idle?”

We answered the first part, but given the profiling results from this kernel, we clearly have not answered the second question yet.

First, looking at the compute throughput breakdown in the SoL section, we see that the tensor pipeline is significantly underutilised. The metric SM: Pipe Tensor Cycles Active reaches only 51.17% of its peak sustained rate, indicating that the tensor MMA units are idle for nearly half of the kernel's execution time. At the same time, none of the memory systems are close to their theoretical peak, which strongly suggests that the kernel is scheduling bound rather than memory bound. To understand why, we now turn to the scheduler and warp statistics.

Looking at the scheduler statistics, we find that:

• Active warps per scheduler = 2.94

• Eligible warps per scheduler = 0.19

• Issued warps per scheduler = 0.17

This tells us that although several warps are resident on each scheduler, almost none of them are ready to run at any given cycle. In other words, the scheduler frequently wants to issue work but has no eligible warps to choose from. This is, by definition, a scheduling and dependency problem.

Initially, I tried increasing NUM_THREADS to 256 so that each block would contain two warp groups. The intuition was that this would increase occupancy and the number of active warps, helping to hide latency. While both occupancy and active warps did increase, performance did not improve and in fact became slightly worse. The reason is that occupancy alone does not produce eligible warps. In this case, eligible warps per scheduler only increased marginally from 0.19 to 0.23, which is far too small to meaningfully change scheduling behaviour.

Here are the scheduler and warp statistics of the 128-thread kernel (baseline) and the 256-thread kernel (current) compared with one another showing that active warps did increase, but didn't lead to any improvements as warps still had similar stalling issues (Please zoom in to read metrics clearly):

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1f9197b3-eac9-41c5-9f36-cca7cb1567c8/markdown_1/imgs/img_in_chart_box_123_56_1075_276.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A36Z%2F-1%2F%2F576086b213f948cea38159f386bd924863dbdce056b22fd5afe582ba2b12aa7b" alt="Image" width="80%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1f9197b3-eac9-41c5-9f36-cca7cb1567c8/markdown_1/imgs/img_in_image_box_122_325_1074_677.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A38Z%2F-1%2F%2F74d2ccbaf315e357f8ead5796d82ffefab113c7a3645610950106d91244c640a" alt="Image" width="80%" /></div>


Increasing the number of threads can raise occupancy, but if all of those warps are still blocked on barriers, waits, or dependency chains, then the scheduler still has very little useful work to issue. This motivates a closer look at the warp state statistics for the original 128 thread kernel.

The dominant stall reason is Long Scoreboard at 10.73, meaning that warps are frequently blocked on outstanding dependencies flowing through the execution and memory pipelines. In this kernel, the primary source of these dependencies is the accumulation loop itself. Each WGMMA instruction reads from and writes to the same accumulator registers, so successive WGMMA operations are inherently dependent. This serial dependency within the accumulation loop is fundamental to the GEMM algorithm and remains unchanged.

Barrier and Wait stalls are also significant. Every iteration over the k dimension follows the same strictly serial pattern: TMA loads are issued, the kernel waits for those loads to complete, the CTA is synchronised, WGMMA compute is executed, and finally all outstanding WGMMA work is drained before the next iteration begins. With so few eligible warps per scheduler, none of these latencies can be hidden, leaving the tensor pipeline idle for a substantial fraction of execution time.

In effect, the kernel exhibits large pipeline bubbles at the iteration level. During the WGMMA compute phase, the memory system is idle. During the TMA load and synchronisation phases,

the tensor cores are idle. Because this pattern repeats identically for all 128 k iterations, these idle periods accumulate into a large loss of efficiency, which directly explains the low tensor pipe utilisation observed in profiling.

Below are the locations in the code where these stalls arise:

// TMA Launch on one thread
if (threadIdx.x == 0) {
    cde::cp_async_bulk_tensor_2d_global_to_shared(..., barA);
    tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(s.A));
    cde::cp_async_bulk_tensor_2d_global_to_shared(..., barB);
    tokenB = cuda::device::barrier_arrive_tx(barB, 1, sizeof(s.B));
}
else {
    tokenA = barA.arrive();
    tokenB = barB.arrive();
}
// Stall Barrier: arrival skew (other warps reach arrive/wait earlier than thread 0)
// Stall Wait: arrive_tx ties barrier completion to async copy bytes landing

barA.wait(std::move(tokenA));
barB.wait(std::move(tokenB));
// Stall Wait: waiting for TMA transaction completion (bytes written to SMEM)
// Stall Barrier: waiting for all warps to arrive at the barrier phase

__syncthreads();
// Stall Barrier: explicit CTA barrier each K-iteration (often redundant here)

for (int k_iter = 0; k_iter < TILE_SIZE_K / WGMMA_K; k_iter++) {
    wgmma(...) (d[m_iter], ...);
    // Stall Long Scoreboard: dependency chain on d[m_iter] registers
    // each WGMMA reads+writes d, next WGMMA needs updated d
}

warpgroup_wait<0();
// Stall Wait: explicit drain of all WGMMA work before next iteration

Visually, this is each thread's pipeline:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1f9197b3-eac9-41c5-9f36-cca7cb1567c8/markdown_2/imgs/img_in_image_box_98_1171_1094_1454.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A46Z%2F-1%2F%2Fb170e34977ff11b031aa46dfb8c45a441275550ef206f9696daed64920bd2af3" alt="Image" width="83%" /></div>


## Kernel 9: Asynchronous Producer–Consumer Pipeline with Epilogue Shared Memory Staging

Given the pipeline serialisation identified in the previous kernel, the next step is to restructure the kernel into a producer-consumer pattern. In this design, one warp group acts as a producer, whose primary responsibility is to issue TMA loads, while the remaining warp group(s) act as consumers, responsible for executing the tensor core compute using WGMMA.

Crucially, these roles operate in parallel. While the consumer warp group is executing WGMMA on the current k tile, the producer warp group can already be issuing asynchronous TMA loads for the next tile. This leverages the fact that TMA transfers run independently of the tensor core pipeline.

The goal of this kernel is not to eliminate the serial accumulation dependency inside WGMMA, which is fundamental to GEMM and cannot be removed. Instead, the objective is to hide load and synchronisation latency across K iterations by overlapping TMA loads with tensor core compute. By doing so, we aim to (1) reduce pipeline bubbles, (2) increase tensor core pipe utilisation, and (3) improve scheduler behaviour by increasing the number of eligible warps and (4) reducing long scoreboard stalls.

Before diving into the implementation, the figure below shows the execution model we are aiming for visually:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1f9197b3-eac9-41c5-9f36-cca7cb1567c8/markdown_3/imgs/img_in_image_box_93_1055_1095_1385.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A36%3A53Z%2F-1%2F%2F7ad14a5f4b1db93199ab0b2f13d142d2d2e527dda0407a387b39f73b248f978b" alt="Image" width="84%" /></div>


The kernel's core look like this:

#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ barrier full[NUM_STAGES]; // Signals data is ready
__shared__ barrier empty[NUM_STAGES]; // Signals slot is available

if (threadIdx.x == 0) {
    for (int i = 0; i < NUM_STAGES; i++) {
        init(&amp;full[i], num_consumer_groups * 128 + 1); // consumers + producer thread 0
        init(&amp;empty[i], num_consumer_groups * 128 + 1);
    }
    cde::fence_proxy_async_shared_cta();
}
_syncthreads();

if (is_producer) {
    // Producer warp group: Issues TMA Loads
    if (threadIdx.x == 0) {
        // Fill the pipeline
        for (int stage = 0; stage < NUM_STAGES && stage < num_blocks_k; stage++) {
            int block_k_iter = stage;
        }

        // Wait for empty slot (initially all are empty, so this passes immediately)
        empty[stage].wait(empty[stage].arrive());

        // Get pointers for this stage in the flat arrays
        bf16* A_stage = s.A + (stage * A_stage_size);
        bf16* B_stage = s.B + (stage * B_stage_size);

        // TMA Loads for A and B
        cde::cp_async_bulk_tensor_2d_global_to_shared(A_stage, tensorMapA, block_k_iter * TILE_S
            cde::cp_async_bulk_tensor_2d_global_to_shared(B_stage, tensorMapB, block_k_iter * TILE_S
            // Signal data is ready
        barrier::arrival_token = cuda::device::barrier_arrive_tx(full[stage], 1, A_stage_s)
    }

    // Main loop: Continue issuing Loads
    for (int block_k_iter = NUM_STAGES; block_k_iter < num_blocks_k; block_k_iter++) {
        int stage = block_k_iter % NUM_STAGES;

        // Wait for this stage to be empty before overwriting
        empty[stage].wait(empty[stage].arrive());

        // Get pointers for this stage in the flat arrays
        bf16* A_stage = s.A + (stage * A_stage_size);
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Issue next TMA Loads
        cde::cp_async_bulk_tensor_2d_global_to_shared(A_stage, tensorMapA, block_k_iter * TILE_S
            cde::cp_async_bulk_tensor_2d_global_to_shared(B_stage, tensorMapB, block_k_iter * TILE_S
            // Signal data is ready
        barrier::arrival_token = cuda::device::barrier_arrive_tx(full[stage], 1, A_stage_s)
    }
}

else {
    // Consumer warp groups: Execute WGMMA compute
    // Accumulator registers - declared inside consumer branch only so
    // ptxs doesn't allocate them for the producer warp group
    float d[TILE_SIZE_M / WGMMA_M / num_consumer_groups][WGMMA_N / 16][8];
    memset(d, 0, sizeof(d));

    // Initially signal all empty slots are available
    for (int i = 0; i < NUM_STAGES; i++) {
        barrier::arrival_token = empty[i].arrive();
    }

    // Main compute loop
    for (int block_k_iter = 0; block_k_iter < num_blocks_k; block_k_iter++) {
        int stage = block_k_iter % NUM_STAGES;

        int stage = block_k_iter % num_stages;

        // Main loop: Continue issuing Loads
        for (int block_k_iter = num_stages[0]; block_k_iter < num_blocks_k; block_k_iter + int stage) {
            int stage = block_k_iter % int stage;

        // Get pointers for this stage in the flat arrays
        bf16* A_stage = s.A + (stage * A_stage_size);

        // Get pointers for this stage in the flat arrays
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Get pointers for this stage in the flat arrays
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Get pointers for this stage in the flat arrays
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Get pointers for this stage in the flat arrays
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Get pointers for this stage in the flat arrays
        bf16* B_stage = s.B + (stage * B_stage_size);

        // Issue next TMA Loads
        cde::cp_async_bulk_tensor_2d_global_to_shared(A_stage, tensorMapA, block_k_iter * TILE_S
            cde::cp_async_bulk_tensor_2d_global_to_shared(B_stage, tensorMapB, block_k_iter * TILE_S
            // Signal data is ready
        barrier::arrival_token = cuda::device::barrier_arrive_tx(full[stage], 1, A_stage_s)
    }
}

// Get pointers for this stage in the flat arrays
bf16* A_stage = s.A + (stage * A_stage_size);
bf16* B_stage = s.B + (stage * B_stage_size);

// Wait for data to be ready
full[stage].arrive_and_wait();

// Compute phase using WGMMA
warpgroup_arrive();

#pragma unroll
for (int m_iter = 0; m_iter < rows_per_consumer_warp_group / WGMMA_M; m_iter++) {
    bf16* sharedA_wgmma_tile_base = A_stage + ((consumer_warp_group_idx * rows_per_consumer_tw_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size + (kb_size

To coordinate the pipeline properly, we allocate two arrays of shared memory barriers per pipeline stage: empty[stage] means “this stage buffer can be written into”, and full[stage] means “this stage buffer now contains valid A and B tiles”. Thread 0 initialises every barrier with the expected participant count and then all threads sync once so the barriers are ready. After that, the producer (again driven by thread 0) first “primes” the pipeline by looping over the first few K tiles, waiting for each stage to be empty, issuing the two TMA loads into that stage’s s.A and s.B slices, then signalling full[stage] using a transaction arrive so consumers can wake when the bytes have landed. Once the pipeline is full, the producer continues in a steady state: for each new K tile it reuses stage = block_k_iter % NUM_STAGES, waits until consumers mark that stage empty, then overwrites it with the next TMA loads and signals full again. Meanwhile, each consumer warpgroup allocates its accumulator fragment d in registers, marks all stages as initially empty (so the producer can start immediately), then runs a k loop where it picks the same cyclic stage, waits on full[stage] until the producer has finished loading that stage, runs the WGMMA microloops over the A subtiles it owns and the B tile for that stage, commits and waits for the WGMMA batch to finish, then marks empty[stage] to hand that stage buffer back to the producer for reuse on the next cycle.

This next visual should make it clearer how the producer and consumers cooperate together:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e20aedd5-4dcb-4110-ab3c-3c257c6ae5a2/markdown_2/imgs/img_in_image_box_125_63_225_127.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A43Z%2F-1%2F%2F2c89aa7c2728bff3b9c972bc06bf09e0287e2d274baeee79a0ad9a8829497a5f" alt="Image" width="8%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e20aedd5-4dcb-4110-ab3c-3c257c6ae5a2/markdown_2/imgs/img_in_image_box_417_229_658_310.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A45Z%2F-1%2F%2F0ff3c6e7403a6cab5e82fff2b244f54f1b2ebe0b5473864e49e2f262d7e3e2c6" alt="Image" width="20%" /></div>


Producer

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//e20aedd5-4dcb-4110-ab3c-3c257c6ae5a2/markdown_2/imgs/img_in_image_box_769_368_945_451.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A32%3A47Z%2F-1%2F%2F56add0fea01770855496f303b8deb3b05a4f9191d0dec360e9c2d08dcb5e55b7" alt="Image" width="14%" /></div>


Consumer

### Debugging

After implementing the kernel, I expected to see the same performance improvement reported by  $ \underline{\text{Pranjal's}} $ implementation. Our previous kernel had already matched his performance almost exactly, so the comparison was fair. If his kernel showed a large uplift from adding the pipeline, mine should demonstrate similar gains. But it did not. This immediately suggested that either my implementation differed structurally in a way that prevented proper overlap, or something more fundamental was limiting the pipeline's effectiveness. I had reorganised the producer side slightly, splitting the prefill phase and steady state into separate loops and restructuring stage addressing. These changes were semantically correct but diverged from his implementation's structure, making it unclear where the problem originated.

Profiling became key to identifying what went wrong through a series of targeted experiments. You can find all profiling reports in the repo at h100_gemm/profiling_reports/producer-consumer-pipeline

#### Isolating the Variable

The key insight was to isolate the effect of output scaling independently from any implementation differences. I profiled Pranjal's implementation directly in two configurations:

1. Baseline: The original kernel without alpha or beta scaling

2. Scaled: The identical kernel with the scaling we use in all our kernels, because in this work our aim is to support GEMM in its full form regardless of how we configure alpha and beta.

This experimental design was critical. If the scaled reference kernel showed the same performance regression I was observing, it would confirm that the issue was not in my pipeline structure but in the epilogue scaling itself.

#### Profiling Results

Baseline (No Scaling): The baseline kernel exhibited the expected characteristics of a well-tuned pipeline with

- High compute throughput with strong tensor pipe activity

- Register pressure: 189 registers per thread (I am reporting this because in scaled config we get less registers per thread, yet still see performance degradation so its not occupancy)

Nsight Compute did flag one inefficiency, "On average only 16 of 32 bytes transmitted per sector are utilised" for global stores, but this warning did not translate to a performance bottleneck.

Scaled (Epilogue with alpha and beta scaling): When scaling was added to the epilogue, the performance profile changed fundamentally. Throughput degradation (comparative to baseline performance):

Overall throughput: -35%

• L1TX throughput: -33%

L2 throughput: -20%

• Kernel duration: +53%

• SM busy: -35%

- Tensor pipe active cycles: similar reduction

• Register pressure: decreased to 156 registers per thread somehow

Memory behaviour:

- New warning: "L2 global load access pattern may not be optimal. On average only 16 of 32 bytes per sector are utilised" (expected given we are loading from C, scaling, and storing back)

DRAM traffic into L2: 5.41 GB -> 7.72 GB (+42%)

The 42% increase in memory traffic was particularly revealing. The scaled epilogue was not only introducing additional memory operations but doing so inefficiently.

The critical finding was that the scaled reference kernel now exhibited performance characteristics nearly identical to my own implementation. The reductions in throughput, increases in memory traffic, and decreases in compute activity (indicated through the Pipe Tensor Cycles Active [%] metric) were all present in both kernels. This eliminated my initial hypothesis that the performance issue was not caused by my kernel structuring or even registers per thread, since we weren't even experiencing spilling to local memory. The regression was reproducible in the reference implementation itself once scaling was enabled. The pipeline structure was sound; the bottleneck had shifted to the epilogue.

To further substantiate this observation with concrete measurements, I benchmarked my exact pipeline kernel in both configurations at the problem size we have consistently used throughout this work. (The code btw benchmarks at sizes 512, 1024, 2048, 4096 and 8192, as I got a note about this before, but so far we have been reporting at 8192).

At M=N=K= 8192, the pipeline kernel without alpha and beta scaling, and without shared memory epilogue staging, achieves 436.7 TFLOPs, corresponding to 58.4% of cuBLAS. In contrast, the version with full alpha and beta scaling and shared memory staged epilogue reaches 356 TFLOPs, or 49.5% of cuBLAS.

At M=N=K= 4096, the non-scaled variant reaches 73.8% of cuBLAS, slightly surpassing Pranjal's reported pipeline performance at that size. However, as cuBLAS scales more efficiently at larger problem sizes, this advantage diminishes at 8192, where the relative performance drops to 58.4%.

The effect is therefore unambiguous. Introducing scaling results in a loss of roughly 80 TFLOPs at 8192. The regression is not primarily caused by the producer–consumer pipeline itself; rather, once the mainloop becomes sufficiently efficient, the read–modify–write epilogue emerges as the dominant limiting factor.

The performance difference stems from how the two epilogue variants interact with memory. Without scaling, we have a write-only path where C = accumulator. Each thread performs a single global store. The access pattern is not perfectly coalesced (hence the sector utilisation warning), but the kernel remains compute-bound. The tensor cores are sufficiently saturated that this memory inefficiency does not dominate runtime.

With scaling, we have a read-modify-write path where $C = \alpha \times \text{accumulator} + \beta \times C$. The epilogue now requires:

1. Global load of C from memory

2. Type conversion to fp32

3. Scaling:  $ \beta \times C $

4. Accumulation:  $ \alpha \times \text{accumulator} + (\beta \times C) $

5. Type conversion back to bf16

6. Global store

The critical change is the introduction of a global load stream. If the per-thread access pattern is not fully coalesced, and the profiler confirms it is not, then we are now paying the inefficiency cost twice: once on the load path and once on the store path.

The question then becomes: why didn't we see this issue in the previous kernel despite having scaling? This was hard reason about, but my guess is that the pipeline successfully overlapped TMA loads with WGMMA compute. In doing so, it pushed the kernel closer to peak compute throughput, which in turn exposed the epilogue memory access pattern as the new limiting factor. The epilogue memory access pattern was inefficient in both cases, but in the sequential kernel, this inefficiency was hidden behind other stalls.

Another question I was wondering: if the epilogue is the issue and it runs after compute, shouldn't tensor core utilisation still appear high?

The key detail is that profiler metrics are averaged over the entire kernel duration. Once the mainloop becomes faster due to overlap, the epilogue occupies a larger fraction of total runtime. During that time, tensor cores are idle, so overall tensor pipe activity drops. In the sequential kernel, the compute phase was longer and already stalled, so the inefficient epilogue was simply less visible.

Having established that the epilogue was the bottleneck, the next question was: why is the memory access pattern inefficient?

Threads accumulate results in register fragments organised for efficient WGMMA execution as we saw in kernel 7. Global memory, however, as we discussed in the hardware intro section and earlier kernels requires coalesced 128-byte sector accesses for optimal throughput. These two layouts are not naturally compatible.

The epilogue, however, currently writes directly from registers to global memory. This skips the layout reconciliation step, resulting in poor sector utilisation.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d464e5a0-bbfc-4a50-8d3c-57fe0aec0f69/markdown_3/imgs/img_in_image_box_147_56_970_442.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A13Z%2F-1%2F%2F949975187273707f35fb10f781c5d34a3fa99019b04f9900f2c7e40bbbbd80f4" alt="Image" width="69%" /></div>


- In such layouts, moving to next column on the same row is contiguous

- In such layouts, moving to the next row on the column is contiguous

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d464e5a0-bbfc-4a50-8d3c-57fe0aec0f69/markdown_3/imgs/img_in_image_box_83_609_1032_1105.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A15Z%2F-1%2F%2F0dd6d598b5ec3df8fad40656036e9360da4041e5d9bedec4b27cc7b684e073d9" alt="Image" width="79%" /></div>


<div style="text-align: center;"><div style="text-align: center;">For us C is stored in this format</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d464e5a0-bbfc-4a50-8d3c-57fe0aec0f69/markdown_3/imgs/img_in_image_box_185_1173_1090_1409.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A15Z%2F-1%2F%2F918ac4a3048662436a72f13e32d983eb67bbfc0f09b08f4f442059fe5e4fd726" alt="Image" width="76%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Using our address formula (excluding the row_tile_base_c)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//d464e5a0-bbfc-4a50-8d3c-57fe0aec0f69/markdown_3/imgs/img_in_image_box_177_1496_893_1632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A40%3A16Z%2F-1%2F%2Feae446ae811ecd5317c65cc243f652ea8da263ea20227408ccbdaf4a60c43857" alt="Image" width="60%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fd94243b-72fa-40aa-b0fd-43938ab4b89c/markdown_0/imgs/img_in_image_box_543_52_941_169.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A21Z%2F-1%2F%2F2e03a582fb75af5d8ecd50641914e95eee991444169d81f5ccc8329415f720b0" alt="Image" width="33%" /></div>


As we know, hardware moves memory in 32-byte sectors & a 32-byte sector holds 16 bf16 values. Thats why the profiler said "only 16 of 32 bytes utilised"

#### Shared Memory Staged Epilogue

Production GEMM kernels in CUTLASS do not write directly from registers to global memory. Instead, the epilogue follows a staged approach:

The epilogue typically follows this structure:

1. Write register fragments into shared memory using a mapping that reconstructs the logical output tile, optionally applying padding to reduce shared memory bank conflicts.

2. Perform fully coalesced global loads and stores by remapping threads so that, in the column major case, each lane handles multiple contiguous rows of the same column.

CUTLASS seems to apply a SMEM swizzle for the epilogue, but I will use padding and inspect afterwards if bank conflicts still exist.

The epilogue therefore, will look like this:

int tid = threadIdx.x % 128;
int lane = tid % 32;
int warp = tid / 32;
uint32_t row = warp * 16 + lane / 4;

// @note C is column-major
bf16* block_C = C + (num_block_n * TILE_SIZE_N * M) + (num_block_m * TILE_SIZE_M);

constexpr int TILE_M_PAD = TILE_SIZE_M + 8;
#define IDX_GMEM(r, c) ((c) * M + (r))
#define IDX_SMEM(r, c) ((c) * TILE_M_PAD + (r))

// Phase 1: alpha-scaled accumulators -> shared staging tile
for (int m_iter = 0; m_iter < rows_per_consumer_warp_group / WGMMA_M; m_iter++) {
    int row_tile_base_C = (consumer_warp_group_idx * rows_per_consumer_warp_group) + (m_iter * WGMMA_M + (r));
    for (int w = 0; w < WGMMA_N / 16; w++) {
        int col = 16 * w + 2 * (tid % 4);
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col)] = __float2bfloat16(alpha * d[m_iter][w][0]);
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 1)] = __float2bfloat16(alpha * d[m_iter][w][1];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 2)] = __float2bfloat16(alpha * d[m_iter][w][2];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 3)] = __float2bfloat16(alpha * d[m_iter][w][4];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 4)] = __float2bfloat16(alpha * d[m_iter][w][5];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 5)] = __float2bfloat16(alpha * d[m_iter][w][6];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 6)] = __float2bfloat16(alpha * d[m_iter][w][7];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 7)] = __float2bfloat16(alpha * d[m_iter][w][8];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 8)] = __float2bfloat16(alpha * d[m_iter][w][9];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 9)] = __float2bfloat16(alpha * d[m_iter][w][10];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 10)] = __float2bfloat16(alpha * d[m_iter][w][11];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 11)] = __float2bfloat16(alpha * d[m_iter][w][12];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 12)] = __float2bfloat16(alpha * d[m_iter][w][13];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 13)] = __float2bfloat16(alpha * d[m_iter][w][14];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 14)] = __float2bfloat16(alpha * d[m_iter][w][15];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 15)] = __float2bfloat16(alpha * d[m_iter][w][16];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 16)] = __float2bfloat16(alpha * d[m_iter][w][17];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 17)] = __float2bfloat16(alpha * d[m_iter][w][18];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 18)] = __float2bfloat16(alpha * d[m_iter][w][19];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 19)] = __float2bfloat16(alpha * d[m_iter][w][20];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 20)] = __float2bfloat16(alpha * d[m_iter][w][21];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 21)] = __float2bfloat16(alpha * d[m_iter][w][22];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 22)] = __float2bfloat16(alpha * d[m_iter][w][23];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 23)] = __float2bfloat16(alpha * d[m_iter][w][24];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 24)] = __float2bfloat16(alpha * d[m_iter][w][25];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 25)] = __float2bfloat16(alpha * d[m_iter][w][26];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 26)] = __float2bfloat16(alpha * d[m_iter][w][27];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 27)] = __float2bfloat16(alpha * d[m_iter][w][28];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 28)] = __float2bfloat16(alpha * d[m_iter][w][29];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 29)] = __float2bfloat16(alpha * d[m_iter][w][30];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 30)] = __float2bfloat16(alpha * d[m_iter][w][31];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 31)] = __float2bfloat16(alpha * d[m_iter][w][32];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 32)] = __float2bfloat16(alpha * d[m_iter][w][33];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 33)] = __float2bfloat16(alpha * d[m_iter][w][34];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 34)] = __float2bfloat16(alpha * d[m_iter][w][35];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 35)] = __float2bfloat16(alpha * d[m_iter][w][36];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 36)] = __float2bfloat16(alpha * d[m_iter][w][37];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 37)] = __float2bfloat16(alpha * d[m_iter][w][38];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 38)] = __float2bfloat16(alpha * d[m_iter][w][39];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 39)] = __float2bfloat16(alpha * d[m_iter][w][40];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 40)] = __float2bfloat16(alpha * d[m_iter][w][41];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 41)] = __float2bfloat16(alpha * d[m_iter][w][42];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 42)] = __float2bfloat16(alpha * d[m_iter][w][43];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 43)] = __float2bfloat16(alpha * d[m_iter][w][44];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 44)] = __float2bfloat16(alpha * d[m_iter][w][45];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 45)] = __float2bfloat16(alpha * d[m_iter][w][46];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 46)] = __float2bfloat16(alpha * d[m_iter][w][47];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 47)] = __float2bfloat16(alpha * d[m_iter][w][48];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 48)] = __float2bfloat16(alpha * d[m_iter][w][49];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 49)] = __float2bfloat16(alpha * d[m_iter][w][50];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 50)] = __float2bfloat16(alpha * d[m_iter][w][51];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 51)] = __float2bfloat16(alpha * d[m_iter][w][52];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 52)] = __float2bfloat16(alpha * d[m_iter][w][53];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 53)] = __float2bfloat16(alpha * d[m_iter][w][54];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 54)] = __float2bfloat16(alpha * d[m_iter][w][55];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 55)] = __float2bfloat16(alpha * d[m_iter][w][56];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 56)] = __float2bfloat16(alpha * d[m_iter][w][57];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 57)] = __float2bfloat16(alpha * d[m_iter][w][58];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 58)] = __float2bfloat16(alpha * d[m_iter][w][59];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 59)] = __float2bfloat16(alpha * d[m_iter][w][60];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 60)] = __float2bfloat16(alpha * d[m_iter][w][61];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 61)] = __float2bfloat16(alpha * d[m_iter][w][62];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 62)] = __float2bfloat16(alpha * d[m_iter][w][63];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 63)] = __float2bfloat16(alpha * d[m_iter][w][64];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 64)] = __float2bfloat16(alpha * d[m_iter][w][65];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 65)] = __float2bfloat16(alpha * d[m_iter][w][66];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 66)] = __float2bfloat16(alpha * d[m_iter][w][67];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 67)] = __float2bfloat16(alpha * d[m_iter][w][68];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 68)] = __float2bfloat16(alpha * d[m_iter][w][69];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 69)] = __float2bfloat16(alpha * d[m_iter][w][70];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 70)] = __float2bfloat16(alpha * d[m_iter][w][71];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 71)] = __float2bfloat16(alpha * d[m_iter][w][72];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 72)] = __float2bfloat16(alpha * d[m_iter][w][73];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col + 73)] = __float2bfloat16(alpha * d[m_iter][w][74];
        s.C_epi[IDX_SMEM(row + row_tile_base_C, col +

// Phase 2: coalesced write to GMEM (alpha*D + beta*C)
int row4_in_group = lane * 4;
int group_base_row = consumer_warp_group_idx * rows_per_consumer_warp_group;
if (row4_in_group < rows_per_consumer_warp_group) {
    int r0 = group_base_row + row4_in_group;
    for (int c = warp; c < TILE_SIZE_N; c += 4) {
        block_C[IDX_GMEM(r0 + 0, c)] = __float2bfloat16(_bfloat162float(s.C_epi[IDX_SMEM(r0 + 0, c) + 1, c) + 1, c) + 1);
        block_C[IDX_GMEM(r0 + 1, c)] = __float2bfloat16(_bfloat162float(s.C_epi[IDX_SMEM(r0 + 1, c) + 1, c) + 1, c) + 1);
        block_C[IDX_GMEM(r0 + 2, c)] = __float2bfloat16(_bfloat162float(s.C_epi[IDX_SMEM(r0 + 2, c) + 1, c) + 1, c) + 1);
        block_C[IDX_GMEM(r0 + 3, c)] = __float2bfloat16(_bfloat162float(s.C_epi[IDX_SMEM(r0 + 3, c) + 1, c) + 1, c) + 1);
    }
    #十万def IDX_GMEM
    #十万def IDX_SMEM

Profiling this kernel shows a clear improvement. Tensor core activity increases by nearly 32%, L1/TEX, L2, and DRAM throughput all rise, kernel runtime decreases, and overall throughput improves. The global memory load and store uncoalesced access warnings are also eliminated. Comparison here is to the initial pipelining.

However, despite the producer–consumer pipeline functioning correctly and the staged epilogue resolving the memory access inefficiencies, the kernel still does not surpass Kernel 8. Tensor core utilisation remains slightly lower than expected.

To verify that the pipeline is operating as intended, I profiled the kernel using Nsight Systems. The trace confirms that TMA transfers and WGMMA execution overlap in time rather than executing serially. This indicates that the producer–consumer mechanism is correctly hiding load latency. That said, after numerous experiments and careful inspection of Nsight Compute metrics, I still do not have a fully satisfying explanation for why this kernel does not outperform the previous one. This leaves room for further investigation. If you have insights into this behaviour, please reach out to me.

Tensor cores remain active while DRAM bandwidth is also active, indicating that memory transfers and compute are overlapping rather than executing serially.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fd94243b-72fa-40aa-b0fd-43938ab4b89c/markdown_2/imgs/img_in_chart_box_96_132_1099_797.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-01T02%3A16%3A22Z%2F-1%2F%2F49249826dfac0ef60e08af023a7a970bac8703780cb48b53b625abdd04e09c45" alt="Image" width="84%" /></div>


The remaining performance gap therefore does not appear to stem from a broken pipeline, but rather from how much useful compute we extract per pipeline stage relative to its fixed overheads, such as barrier phases, warpgroup fencing, stage handoff, and the epilogue.

A natural next step is to increase the output tile width by using a larger WGMMA_N and introducing an additional consumer warpgroup. This increases the amount of compute performed per K tile and better amortises the pipeline overhead across more arithmetic, which is exactly the tradeoff we want once overlap has already been achieved.

Implementing this change, specifically increasing WGMMA_N to 256 and running with two consumer warpgroups, pushes performance further. At M=N=K= 8192, the kernel now reaches 463.9 TFLOPs, corresponding to 63.1% of cuBLAS. At 4096, it achieves 70.5% relative performance.

This confirms the intuition: once memory and compute are overlapping correctly, extracting more work per pipeline stage is an effective lever. By increasing the arithmetic intensity of each stage and distributing register resources more deliberately across producer and consumer warpgroups, we move closer to saturating the tensor core pipeline.

That said, a substantial amount of performance is still left on the table, particularly in mitigating the regression introduced by the epilogue.

Powered by Bear  $ \Omega\bullet\bullet\bullet $

