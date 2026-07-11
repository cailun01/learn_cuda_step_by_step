# Outperforming cuBLAS on H100: a Worklog

CUDA matmul kernel - from scratch

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2673b1e4-d032-4fbb-bb3c-2029e38aec2f/markdown_0/imgs/img_in_image_box_88_272_146_327.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Fdb8bba1785dcd8f26eaae61d485cef34e974745b896459a2a89d3c5e528a2098" alt="Image" width="4%" /></div>


PRANJAL SHANKHDHAR

NOV 29, 2024

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2673b1e4-d032-4fbb-bb3c-2029e38aec2f/markdown_0/imgs/img_in_image_box_88_359_420_409.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F32cbbc50734ade93d0e30faffda6120336d57f519c82fd004a7dded827c617f2" alt="Image" width="27%" /></div>


In this post, we’ll iteratively implement a CUDA kernel for matrix multiplication latest generation $ ^{1} $ NVIDIA hardware: H100.

We’ll gain a deep understanding of H100 architecture and showcase these optimizations step by step. The final kernel outperforms cuBLAS by 7% for N=40 fits in a single C++ file without any dependencies.

This post is intended as a sequel to Simon’s  $ \underline{\text{legendary blog}} $ which showcases sim

optimizations for A6000 GPU. However H100 GPUs are completely different bea

requiring entirely different algorithms. As an example, algorithm from Simon’s b

only able to achieve 4% of cuBLAS performance $ ^{2} $. In this post, we will pick up fr

Simon’s blog and iteratively reach 107% of cuBLAS.

All my code is available on  $ \underline{\text{Github}} $.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Kernel</td><td style='text-align: center; word-wrap: break-word;'>TFLOPs</td><td style='text-align: center; word-wrap: break-word;'>Performance relative to c</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>cuBLAS</td><td style='text-align: center; word-wrap: break-word;'>716.7</td><td style='text-align: center; word-wrap: break-word;'>100%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>Simon&#x27;s algorithm</td><td style='text-align: center; word-wrap: break-word;'>31.8</td><td style='text-align: center; word-wrap: break-word;'>4%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>Tensor core</td><td style='text-align: center; word-wrap: break-word;'>317.6</td><td style='text-align: center; word-wrap: break-word;'>44%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>Larger tiles</td><td style='text-align: center; word-wrap: break-word;'>423</td><td style='text-align: center; word-wrap: break-word;'>59%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>Async loads</td><td style='text-align: center; word-wrap: break-word;'>498.2</td><td style='text-align: center; word-wrap: break-word;'>70%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>Pushing tile size limit</td><td style='text-align: center; word-wrap: break-word;'>631.9</td><td style='text-align: center; word-wrap: break-word;'>88%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>Hiding store latency</td><td style='text-align: center; word-wrap: break-word;'>660.1</td><td style='text-align: center; word-wrap: break-word;'>92%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>Faster Barriers</td><td style='text-align: center; word-wrap: break-word;'>704.9</td><td style='text-align: center; word-wrap: break-word;'>98%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>9</td><td style='text-align: center; word-wrap: break-word;'>Thread Block Clusters</td><td style='text-align: center; word-wrap: break-word;'>734.2</td><td style='text-align: center; word-wrap: break-word;'>102%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>Micro-optimizations</td><td style='text-align: center; word-wrap: break-word;'>747.3</td><td style='text-align: center; word-wrap: break-word;'>104%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>11</td><td style='text-align: center; word-wrap: break-word;'>Async Stores</td><td style='text-align: center; word-wrap: break-word;'>758.5</td><td style='text-align: center; word-wrap: break-word;'>106%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>Hilbert Curves</td><td style='text-align: center; word-wrap: break-word;'>763.9</td><td style='text-align: center; word-wrap: break-word;'>107%</td></tr></table>

Get the data · Created with Datawrapper

Thanks for reading Pranjal's Substack!

Subscribe for free to receive new posts and support my work.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Type your email...</td><td style='text-align: center; word-wrap: break-word;'>Subscribe</td></tr></table>

Our aim is not to be a cuBLAS replacement, but to design a slightly faster, yet simplistic, matmul kernel which works for generally large matrices. cuBLAS perfc well for varying matrix sizes, like small matrices with very large k-dimension or n vector multiplications(relevant for LLM inference).

## Quick recap from Simon's blog

Let's go over basic structure of matrix multiplication algorithm that Simon cover We compute  $ C[m, n] = A[m, k] \times B[k, n] $ as shown in figure below:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2673b1e4-d032-4fbb-bb3c-2029e38aec2f/markdown_2/imgs/img_in_image_box_156_105_1094_848.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A55Z%2F-1%2F%2Fddea09b78cf9b37970576da2d6ee911033d4d83ff85caa211aa3cc6b95c6f455" alt="Image" width="78%" /></div>


<div style="text-align: center;"><div style="text-align: center;">This image is not mine, and taken from  $ \underline{\text{Simon's blog}} $</div> </div>


We break down large matrix multiplication into computing several output tiles. tile is BM x BN size - which represents a portion of output matrix C. We assign a thread block to compute this tile - which has up to 1024 threads working together

To compute all outputs in this tile. we will need to read BM x K row-block from k and K x BN column-block from B(green). These values are accessed multiple time we need to store them in SMEM for performance.

However, these blocks are too big to store in SMEM. So we store them in chunks size. For each chunk, we can multiply BM x BK and BK x BN matrices and get a BN matrix for output tile. Remember the naive matrix multiplication:

C[i][j] = 0;
for (int k = 0; k < K; ++k) {
    C[i][j] += A[i][k] * B[k][j];
}

As the chunks are in k-dimension, we simply need to sum all these matrices to compute final values of BM x BN output tile. All the values in output tile are stor registers, so accumulations are easy.

Our H100 matmul kernel will follow this structure of computing output tiles by multiplying smaller chunks of matrices. Simon's blog goes on further to fully util register space by moving parts of chunks from SMEM to registers. We will not get these details here, as we don't use them in our kernels.

### Setup

For rest of the blog, we will consider large matrices of square sizes (M=N=K=409 with bfloat16 types.  $ \underline{\text{bfloat16}} $ is a specialized 16-bit data type used in recent deep learning applications. For our kernel performance, it isn't any different from reg $ \underline{\text{fp16}} $. Matrices B and C are stored in column-major, while A is stored in row-maj This is a common setup for matmul benchmarks.

We initialize our matrices using a normal distribution with mean = 0 and std_ = 1. It turns out this is the best distribution for performance measurement. Inte readers can refer to this blog from Horace He for more details.

For measuring flops, we average running time over 8 runs(ignoring the first warr run). Then FLOPS are calculated by  $ 2 \times m \times n \times k $ / time.

All benchmarks are run on H100 SXM with CUDA toolkit 12.6, V12.6.68

## What lies in H100

Let's go over some H100  $ \underline{\text{specifications}} $ to understand new characteristics of this (H100 comes in two variants: PCIe and SXM. They are very similar, except that the

SXM variant is slightly faster. My machine has H100 SXM, which has the followi specs:

• 132 Streaming Multiprocessors(SM)

- 1024 threads per SM

• 4 Tensor Cores per SM

• 80GB High Bandwidth Memory (3.35TB/s)

256KB combined Shared Memory + L1 cache per SM

• 65,536 registers per SM

50MB L2 Cache shared between all SMs $ ^{3} $

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//89f1c815-f963-47c4-b417-61ec835acbff/markdown_0/imgs/img_in_image_box_275_773_970_1390.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A52Z%2F-1%2F%2F1b9c33efb0b604b88826e55451eacd6bb0bba54a50062f7f638f2e377bf7f6f0" alt="Image" width="58%" /></div>


Most of these terms are familiar from the previous blog. Compared to previous generations, H100 GPU has more SMs, faster global memory, faster clock speed, shared memory and larger+faster L2 cache. Matmul kernels use all of these features we can expect an old-gen algorithm to naturally perform faster on H100. We in see a jump from  $ \underline{\text{21 TFLOPs on A100}} $  $ \rightarrow $ 32 TFLOPs on H100.

We clearly have a long way to get close to cuBLAS (716 TFLOPs). The key lies in spec that we haven't seen before:

#### Tensor Core

Tensor core is a special hardware unit in GPU which does small matrix-matrix multiplications in a single hardware instruction. This comes in multiple flavors -  $ \omega $ and  $ \omega $ instructions. $ ^{4} $ In this blog we'll look at the  $ \omega $ instructions which are introduced by Hopper architecture.

Unfortunately, there's no documentation of these instructions in  $ \underline{\text{CUDA C++ guide}} $ we have to look at  $ \underline{\text{PTX guide}} $. (yes we'll have to write these assembly-like instructions in PTX instead of C++). Let's look at an example instruction:

wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16

This executes a matrix-multiply operation  $  \mathbf{C} = \mathbf{A}^* \mathbf{B} + \mathbf{C}  $ with m=64, n=16 and k=16

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//89f1c815-f963-47c4-b417-61ec835acbff/markdown_1/imgs/img_in_image_box_145_1144_1088_1497.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F148fc6cc6016103969cc24e38f316a67a655be115742712ec139b0334d10cb3b" alt="Image" width="79%" /></div>


A: mxk matrix of bfloat16 type stored in shared memory.

B: kxn matrix of bfloat16 type stored in shared memory.

C: mxn matrix of 32-bit float type stored in registers.

Storing A and B needs  $ (64 \times 16 + 16 \times 16) \times 2 $ bytes = 2.5KB shared memory.

Storing C will need  $ 64 \times 16 = 1024 $ registers.

Note that a single gpu thread can only store upto 256 registers - hence tensor cor instructions require storing C over 128 threads in a SM! Note that a warp = 32 th so 128 threads will comprise 4 warps. A group of 4 warps is called a warp-group Hopper architecture. When we distribute C over a warp-group, each thread need 1024/128 = 8 registers - which is a much reasonable number. Note that the instruct called wgmma which stands for warp-group-matrix-multiply-add.

### Asynchrony

Note the term mma_async in tensor core instructions. These instructions are run asynchronously on the 4 tensor cores per SM. Consecutive tensor core instructio be batched together and sent to tensor cores, running them in parallel. This is vi fully utilizing all tensor cores. Full PTX code for these instructions is a bit verbo go over the details in Appendix section. Throughout the blog, we will use them l this:

// Wgmma call to multiply SMEM matrices
// `sA` and `sB` and store them in
// register array`d`
wgmma(d, &sA[0], &sB[0]);

### Instruction sizes

H100 offers several such matrix multiplications instructions of varying sizes. From  $ \underline{\text{PTX guide}} $:

.shape = {.m64n8k16, .m64n16k16, .m64n24k16, .m64n32k16,
    ...
    ...
    .m64n232k16, .m64n240k16, .m64n248k16, .m64n256k16};

Among all these instructions m=64 and k=16 remain the same. n can vary from 8 to 256. Based on my experience, it is faster to use a single instruction with larger n, multiple instructions with smaller n. However, note that larger n uses more resources n=256 demands a whopping 40KB of SMEM and 128 registers per thread!

## Kernel 1: Simon's blog

 $ \underline{\text{Simon's algorithm}} $ was designed for FP32 types. Adapting it for bfloat16 types gi32 TFLOPs.

Note that this is not a fair comparison, as cuBLAS leverages tensor core operatic bfloat16 which are unavailable for FP32. In the blog post, Simon claims this can increase performance by 3.5x, but couldn't get to it. We will pick up where he left and start using them.

## Kernel 2: Using Tensor Core instructions

We are now ready to write a simple kernel which computes output tile using ten core instructions. This section is a bit lengthier than I wanted, but it sets up the concepts that we need through rest of the kernels.

We will assign one output tile to each thread block, which will have 128 threads cooperating to execute a tensor core instruction. This is very similar to Kernel 5 Simon's blog. We will simply replace hand-written matrix multiplication of block with a tensor core instruction.

Let's use WGMMA_M=64, WGMMA_N=64, WGMMA_K=16 notation to denote sizes:

wgmma operation. For simplicity, let's match our block size with wgmma size m

our kernel simpler. Here's the overall kernel structure:

// Compute BM x BN output tile

// WGMMA_M = BM = 64, WGMMA_N = BN = 64, WGMMA_K = BK = 16

// Registers to store output tile.
// WGMMA_M * WGMMA_N tile = WGMMA_N/2 registers * 128 threads
float d[WGMMA_N/2];

// Initialize all the registers to 0.
// Memset will compile to setting each register variable to 0.
memset(d, 0, sizeof(d));

__shared__ bf16 sA[BM * BK], sB[BN * BK];

// Iterate over BK-sized chunks
for (int bk_it = 0; bk_it < K / BK; ++bk_it) {
    // ... load A's chunk [BM, BK] into SMEM ...
    // ... load B's chunk [BK, BN] into SMEM ...

// WGMMA call for [BM, BK] x [BK, BN] SMEM matrices
// All 128 threads synchronize here and perform this together
wgmma(d, &sA[0], &sB[0]);
}
// .. Write registers d[..] to global memory ...

Note that we follow the same kernel structure previously discussed:

- We loop over K-dimension in chunks of size BK. For each chunk:

○ We load corresponding chunks from A and B into SMEM

We use a tensor core instruction to multiply these chunks and store then registers

- After all chunks are processed, we write values in registers to corresponding in C.

Note that we have skipped the code to load and store chunks. Let's go over the lo first.

Tensor core instructions need a very specific layout of chunks in SMEM - which simply row or column major. Here's the diagram from Nvidia:



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>5</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>65</td><td style='text-align: center; word-wrap: break-word;'>66</td><td style='text-align: center; word-wrap: break-word;'>67</td><td style='text-align: center; word-wrap: break-word;'>68</td><td style='text-align: center; word-wrap: break-word;'>69</td><td style='text-align: center; word-wrap: break-word;'>70</td><td style='text-align: center; word-wrap: break-word;'>71</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>129</td><td style='text-align: center; word-wrap: break-word;'>130</td><td style='text-align: center; word-wrap: break-word;'>131</td><td style='text-align: center; word-wrap: break-word;'>132</td><td style='text-align: center; word-wrap: break-word;'>133</td><td style='text-align: center; word-wrap: break-word;'>134</td><td style='text-align: center; word-wrap: break-word;'>135</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>192</td><td style='text-align: center; word-wrap: break-word;'>193</td><td style='text-align: center; word-wrap: break-word;'>194</td><td style='text-align: center; word-wrap: break-word;'>195</td><td style='text-align: center; word-wrap: break-word;'>196</td><td style='text-align: center; word-wrap: break-word;'>197</td><td style='text-align: center; word-wrap: break-word;'>198</td><td style='text-align: center; word-wrap: break-word;'>199</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>257</td><td style='text-align: center; word-wrap: break-word;'>258</td><td style='text-align: center; word-wrap: break-word;'>259</td><td style='text-align: center; word-wrap: break-word;'>260</td><td style='text-align: center; word-wrap: break-word;'>261</td><td style='text-align: center; word-wrap: break-word;'>262</td><td style='text-align: center; word-wrap: break-word;'>263</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>320</td><td style='text-align: center; word-wrap: break-word;'>321</td><td style='text-align: center; word-wrap: break-word;'>322</td><td style='text-align: center; word-wrap: break-word;'>323</td><td style='text-align: center; word-wrap: break-word;'>324</td><td style='text-align: center; word-wrap: break-word;'>325</td><td style='text-align: center; word-wrap: break-word;'>326</td><td style='text-align: center; word-wrap: break-word;'>327</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>384</td><td style='text-align: center; word-wrap: break-word;'>385</td><td style='text-align: center; word-wrap: break-word;'>386</td><td style='text-align: center; word-wrap: break-word;'>387</td><td style='text-align: center; word-wrap: break-word;'>388</td><td style='text-align: center; word-wrap: break-word;'>389</td><td style='text-align: center; word-wrap: break-word;'>390</td><td style='text-align: center; word-wrap: break-word;'>391</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>448</td><td style='text-align: center; word-wrap: break-word;'>449</td><td style='text-align: center; word-wrap: break-word;'>450</td><td style='text-align: center; word-wrap: break-word;'>451</td><td style='text-align: center; word-wrap: break-word;'>452</td><td style='text-align: center; word-wrap: break-word;'>453</td><td style='text-align: center; word-wrap: break-word;'>454</td><td style='text-align: center; word-wrap: break-word;'>455</td></tr></table>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3b506006-e226-446c-9760-ef8162a51b62/markdown_1/imgs/img_in_image_box_441_265_843_608.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2Fa0e10ec7beb26832db21e32907607dd7bc7fee2d11f7ca86fbdc9a44abe06348" alt="Image" width="33%" /></div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>72</td><td style='text-align: center; word-wrap: break-word;'>73</td><td style='text-align: center; word-wrap: break-word;'>74</td><td style='text-align: center; word-wrap: break-word;'>75</td><td style='text-align: center; word-wrap: break-word;'>76</td><td style='text-align: center; word-wrap: break-word;'>77</td><td style='text-align: center; word-wrap: break-word;'>7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>9</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>11</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>13</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>200</td><td style='text-align: center; word-wrap: break-word;'>201</td><td style='text-align: center; word-wrap: break-word;'>202</td><td style='text-align: center; word-wrap: break-word;'>203</td><td style='text-align: center; word-wrap: break-word;'>204</td><td style='text-align: center; word-wrap: break-word;'>205</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>136</td><td style='text-align: center; word-wrap: break-word;'>137</td><td style='text-align: center; word-wrap: break-word;'>138</td><td style='text-align: center; word-wrap: break-word;'>139</td><td style='text-align: center; word-wrap: break-word;'>140</td><td style='text-align: center; word-wrap: break-word;'>141</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>328</td><td style='text-align: center; word-wrap: break-word;'>329</td><td style='text-align: center; word-wrap: break-word;'>330</td><td style='text-align: center; word-wrap: break-word;'>331</td><td style='text-align: center; word-wrap: break-word;'>332</td><td style='text-align: center; word-wrap: break-word;'>333</td><td style='text-align: center; word-wrap: break-word;'>3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>264</td><td style='text-align: center; word-wrap: break-word;'>265</td><td style='text-align: center; word-wrap: break-word;'>266</td><td style='text-align: center; word-wrap: break-word;'>267</td><td style='text-align: center; word-wrap: break-word;'>268</td><td style='text-align: center; word-wrap: break-word;'>269</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>456</td><td style='text-align: center; word-wrap: break-word;'>457</td><td style='text-align: center; word-wrap: break-word;'>458</td><td style='text-align: center; word-wrap: break-word;'>459</td><td style='text-align: center; word-wrap: break-word;'>460</td><td style='text-align: center; word-wrap: break-word;'>461</td><td style='text-align: center; word-wrap: break-word;'>4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>392</td><td style='text-align: center; word-wrap: break-word;'>393</td><td style='text-align: center; word-wrap: break-word;'>394</td><td style='text-align: center; word-wrap: break-word;'>395</td><td style='text-align: center; word-wrap: break-word;'>396</td><td style='text-align: center; word-wrap: break-word;'>397</td><td style='text-align: center; word-wrap: break-word;'>3</td></tr></table>

This layout is heavily swizzled and too complex to be loaded by hand. Nvidia has implemented swizzling is order to avoid shared memory bank conflicts. Moreover memory layouts in diagram are  $ \underline{\text{incorrectly documented}} $. Thankfully, Nvidia prov an out-of-box way to load tiles without worrying about these layouts: Tensor Me Accelator(TMA).

### Loads using Tensor Memory Accelerator (TMA)

TMA is a new hardware piece introduced in Hopper architecture. It is a faster load tiles of multi-dimensional matrices between GMEM and SMEM. This is implemented in an independent hardware unit, making it much faster than custo loads. TMA loads directly support the swizzling patterns required by tensor core

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3b506006-e226-446c-9760-ef8162a51b62/markdown_2/imgs/img_in_image_box_213_95_1102_547.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F2080eb01e77511a25ec979bd95002a8538e52cbef55b58025dd6aa4876c01e13" alt="Image" width="74%" /></div>


TMA takes in a tiling configuration of matrix, and can load any requested tile in SMEM.

One difference with TMA loads is that it needs to be called from a single thread. Previously, multiple CUDA threads cooperated to load a chunk of memory. Usin TMA, a single thread can issue a TMA call, and all threads wait for it to finish. Following example, taken from  $ \underline{\text{CUDA programming guide}} $, can be used to load a of A into SMEM. It uses cuda barriers to wait for the loads to finish:

// Barrier is used to synchronize threads.
// It has 2 functions: `arrive` and `wait`.
// Call to `wait` will be blocked until all threads
// issue an `arrive` first.
// After which, all threads start together in synchrony.
__shared__ barrier barA;
__shared__ bf16 sA[BM*BK];

// Initialize barrier with 128 tokens
if (threadIdx.x = 0) {
    init(&barA, 128);
}
__syncthreads();

// ...
// ...

barrier::arrival_token tokenA;

if (threadIdx.x = 0) {
    // Issue TMA load from one thread using barA
    cde::cp_async_bulk_tensor_2d_global_to_shared(
        &sA[0], tensorMapA, bk_it*BK, num_block_m*BM, barA);
    // This token arrives on barA when sizeof(sA) bytes
    // are loaded using TMA
    tokenA = cuda::device::barrier_arrive_tx(barA, 1, sizeof(sA));
}
else {
    // Other threads arrive immediately
    tokenA = barA.arrive();
}
// Wait for all tokens to arrive, including the TMA load.
barA.wait(std::move(tokenA));

### Storing output tile

Values of output tile are stored across 128 threads in a thread block. It is possible compute the mapping from thread id, register index  $ \rightarrow $ corresponding global me address:

(threadIdx, registerIdx) → (idx in BM x BN tile)

Once we have the mapping, we can store all register values to GMEM. There's no special about the mapping function, and I don't recommend readers diving into i should just realize its a simple arithmetic mapping that can be computed when v want to:

float d[WGMMA_N/16][8];

// Index to the output tile in C matrix
bf16 *block_C = C + num_block_n * BN * M + num_block_m * BM;

int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
int row = warp * 16 + lane / 4;

int offset = m_it * WGMMA_M;
for (int w = 0; w < WGMMA_N; w += 16) {
    int col = w + 2 * (threadIdx.x % 4);

    #define ST(i, j, v) block_C[(j) * M + i + offset] = v;

    ST(row, col, d[w/16][0]);
    ST(row, col + 1, d[w/16][1]);
    ST(row + 8, col, d[w/16][2]);
    ST(row + 8, col + 1, d[w/16][3]);

    ST(row, col + 8, d[w/16][4]);
    ST(row, col + 9, d[w/16][5]);
    ST(row + 8, col + 8, d[w/16][6]);
    ST(row + 8, col + 9, d[w/16][7]);

    #undef ST
}

### Performance

We reach 317 TFLOPs throughput, a big jump over 32 TFLOPS of previous kern also introduced several new features in this section: Tensor cores, TMA and CU1 barriers. All of these work together to give us a nice 10x boost in performance!

Tensor cores indeed pack a lot of power. Note that A6000 gpu also has tensor cor but it's possible to achieve 92% throughput without using same. This is not true: H100, where tensor cores are mandatory for high throughput.

We will keep improving our kernel using these features and more new H100 feature in following sections :)

## Kernel 3: Handling larger output tiles

We have previously set tile size equal to tensor core instruction. However, it is also possible to use larger values of BM and BN. We just need to break down this mat into smaller matmuls as we've done before. We simply loop over M, N, K dimens and perform a regular matrix multiplication of size [BM/WGMMA_M, BK/WGMMA_* [BK/WGMMA_K, BN/WGMMA_N]:

float d[BM/WGMMA_M][BN/WGMMA_N][WGMMA_N/2];

// ...

// WGMMA calls for [BM, BK] x [BK, BN].
// They will be batched and sent to tensor cores.
for (int m_it = 0; m_it < BM/WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < BN/WGMMA_N; ++n_it) {
        bf16 *wgmma_sA = sA + m_it * BK*WGMMA_M;
        bf16 *wgmma_sB = sB + n_it * BK*WGMMA_N;
        for (int k_it = 0; k_it < BK/WGMMA_K; ++k_it) {
            // Note that both sA and sB have k-dimension as columns.
            wgmma(d[m_it][n_it], &wgmma_sA[k_it*WGMMA_K], &wgmma_sB[k_it*WGMMA_K])
        }
    }
}

### Performance

This reaches performance of 423 TFLOPs with BM=128, BN=128, BK=64 and m64n128k16 wgmma instruction. Note that tensor cores provide a range of instructions for different values of n. It is always better to use the largest available instruction and set BN = WGMMA_N.

## Profiling

Our kernel does 3 basic things during its lifetime: Loads, Tensor Core operation: Stores. Loads and TC operations are done in a loop over k-dimension. Once the computation is finished, we Store all values to output matrix:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4832a850-9657-4cd5-884a-62dd84360e24/markdown_2/imgs/img_in_image_box_90_274_1099_852.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A56Z%2F-1%2F%2Fbc31c180a3bb2814dca8dd8b18f969af22cd273ced0825684aa3a2661442da13" alt="Image" width="84%" /></div>


This visualization is important to uncover further optimizations. First, let's also quantify our visualization and measure how much time each load/compute/store phases take. This is measured in number of clock cycles spent by GPU thread:

int sumLoad = 0, cntLoad = 0; clock_t start = clock(); // ... load operation ... sumLoad += clock() - start; ++cntLoad;

Once we have times spent for all operations, we can store this information in a g array at the end of kernel:

if (threadIdx.x = 0) {
    // We store 2 values in dbg array
    // for each thread block
    dbg[2*blockIdx.x] = sumLoad;
    dbg[2*blockIdx.x + 1] = cntLoad;
}

Once kernel has finished running, we will average load time taken for all thread blocks. Note that storing information for one thread from each thread block is e for our usecase. Here's what we find:

Load: 1415

Tensor Core: 703

Store: 4572

We see that tensor core operations are 2x faster than loads. Store operation is 6.4 slower, but only runs once compared to Load+Tensor Core loop which runs 128 t. These numbers change with different tile sizes, but quantifying them gives us a picture what's happening.

## Kernel 4: Hiding load latencies

Interestingly, it is possible to hide the load latencies if we run loads and tensor operations in parallel.

Think of this as a producer-consumer problem. We run tight loops of Producer(lConsumer(tensor cores)). Instead of running them sequentially, let's decouple the run them in parallel.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//642e925a-c42a-4c59-8036-3b3ed5a6cf57/markdown_0/imgs/img_in_image_box_211_150_995_446.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F53affaf54a644084a3d8439224b5c60f8902d6a11c6c8a6919c60639068974d4" alt="Image" width="65%" /></div>


Producer will keep loading chunks and keep putting them in the queue. Consum keep dequeueing items as they arrive and process them. A queue can also store multiple items if producer is fast enough to produce them. This way, both producers and consumers are not affected by each other's latencies.

To implement this, we will use the "Warp Specialization" technique from  $ \underline{\text{CUDA programming.guide}} $. This starts 2 warpgroups in a thread block. One warpgroup as a producer and other as a consumer. We will use barriers and a circular buffer implement shared queue.

Let's initialize our data structures:

// Barriers for synchronization
__shared__ barrier full[QSIZE], empty[QSIZE];
// Buffers to store QSIZE chunks from A and B matrices
__shared__ bf16 sA[QSIZE * BM*BK], sB[QSIZE * BN*BK];

if (threadIdx.x = 0) {
    // Initialize barriers with 128 + 1 tokens
    // 1 producer thread and 128 consumer threads
    for (int i = 0; i < QSIZE; ++i) {
        init(&full[i], 128 + 1);
        init(&empty[i], 128 + 1);
    }
}
__syncthreads();

Producer will keep loading tiles into shared buffer starting from index 0 in a circ way. Before loading tile, it calls empty[i].wait() to check if the index in share buffer is ready to be filled. After filling the index, it calls full[i].arrive() to signal the producer that this is ready to be consumed.

// Producer thread synchronization
if (tid == 0) {
    int idx = 0;
    for (int bk_it = 0; bk_it < num_blocks_k; ++bk_it, idx = (idx + 1) % QSIZE) {
        // Wait for tile `idx` to be empty
        auto token = empty[idx].arrive();
        empty[idx].wait(token);

        // ... Load tile `idx` asynchronously with TMA ...

        // Mark tile `idx` as full after TMA load will be completed
        cuda::device::barrier_arrive_tx(full[idx], 1, (BK*BN + BK*BM)*sizeof(bf16)
        }
    }
}

Similarly, consumer calls full[i].wait() to wait till tile is loaded into the ind shared buffer. After consuming it, it signals producer by calling empty[i].arrive(). Note that we initialize our barriers in a way that produces a think the shared buffer is empty at the very beginning.

// Consumer warpgroup synchronization

// Initially, mark all buffer positions as empty
for (int i = 0; i < QSIZE; ++i) {
    empty[i].arrive();
}

// .. consumer logic ...
int idx = 0;
for (int bk_it = 0; bk_it < num_blocks_k; ++bk_it, idx = (idx + 1) % QSIZE)
// Wait for tile 'idx' to be full
auto token = full[idx].arrive();
full[idx].wait(token);

// ... Process tile 'idx' using WGMMA ...

// Mark tile 'idx' as empty
empty[idx].arrive();
}

Here's is a flow diagram with a shared buffer of size 2. We show the state of quiet after each interaction with producer/consumer. Note that both producer and con run in parallel, and their speeds may not be same as this example:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//642e925a-c42a-4c59-8036-3b3ed5a6cf57/markdown_3/imgs/img_in_image_box_99_90_1105_1598.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A56Z%2F-1%2F%2F33446d12c89cadcde9f5851bfc9b6e495bf994bce1d703849dd395cd0a8cc9b7" alt="Image" width="84%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//76f3214d-cd5a-4d24-aad1-cf9c5c9fd6fa/markdown_0/imgs/img_in_image_box_100_88_1100_526.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Fb1df2da443485ef7233eb11656f74d5827b1c5c3289a0e8dc4da100028584d57" alt="Image" width="84%" /></div>


### Performance

This reaches performance of 498 TFLOPs with 128 x 128 tile sizes and QSIZ

## Kernel 5: Pushing Tile size limit

So far, we have been using tile sizes of  $ 128 \times 128 $. Let's see if we can push this  $ 128 \times 256 $. This will allow us to use a larger wgmma instruction, and also reuse memory loads.

Limiting factors for larger tile sizes are: SMEM size and register size. Let's try increasing the tile size and see what happens:

ptxas info : (C7511) Potential Performance Loss: wgmma.mma_async instructions are serialized due to insufficient register resources for the wgmma pipeline in the function

'_ZN2M413matmulKernel4ILI128ELi256ELi64ELi256ELi3ELb0EEEEviiiP13__nv_bfloat16PK14CUtcrMap_stS5_Pi'

Performance: 123 TFLOPs

We see a compiler warning of “insufficient register resources”, and a 5x dip in performance. Output tile uses 128 x 256 = 32768 registers in the thread block, wh

only 50% of total register usage. This leaves more than enough room for other required by kernel to store variables. Clearly this isn't the problem. Let's look at regi usage per thread instead:

For 128 x 256 tile size, we will need 256 output registers in a warpgroup of 128 th 256 is already the maximum limit of registers a thread can have on H100. On top this, the kernel will use more registers to store the variables as well. When a three hits limit of register usage, it will store some registers to memory when they are needed and load them back later when needed. This is called register spilling and considerably slows our kernel. In our case, spilling is done between tensor core operations, due to which they are serialized, and cannot be batched.

### Using 2 consumer warpgroups

We know that we hit per-thread register limits, but not the overall register limits SM. The solution is simple, just use more threads! We will use 2 warpgroups to together and do the wgmma operations. After loading the tile, we split the tile in two 64 x 256 tiles, and 2 warpgroups can compute output of each tile. Per-thread register usage will be halved while keeping the overall register usage same.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//76f3214d-cd5a-4d24-aad1-cf9c5c9fd6fa/markdown_2/imgs/img_in_image_box_91_85_1099_872.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F211e3a6231b5fca4661df2484710500160011a92be59ba681c41e9959c0a51a0" alt="Image" width="84%" /></div>


This is surprisingly simple to implement. We simply need to start a kernel with 1 threads. We will have 3 warpgroups: One producer and Two consumers. Note the while the consumers process the output tiles in parallel, but they still wait for the whole chunks to be loaded by the producer. Both consumers will use the same co except processing different parts of loaded tiles. They arrive and wait on same ba at similar times. We just need to initialize barriers with higher token counts:

// Initialize barriers.
// 1 producer (1 thread) and
// and 2 consumers (2*128 threads) participate.

if (threadIdx.x = 0) {
    for (int i = 0; i < QSIZE; ++i) {
        init(&full[i], 2 * 128 + 1);
        init(&empty[i], 2 * 128 + 1);
    }
}

### Performance

This gives us a nice boost in performance to 610 TFLOPs. Larger tile size is also SMEM hungry - making us reduce QSIZE from 5 → 3. However, we still see an performance boost.

Profiling shows that each thread uses 168 registers. Total register usage in a thread block of 3 warpgroups sums to 64512, which is just under the GPU limit of 655 registers. Note that while consumer warpgroups need the high register usage, producer threads don't need to use these many registers, as they don't perform te core operations. Typically, nvidia compiler assigns same number of registers to e thread. However, Hopper architecture allows us a way to specify per-thread register usage of a warpgroup using PTX:

// Decrease per-thread register usage to 24
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\\n");
// Increase per-thread register usage to 240
asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\\n");

Using these values still keeps our register usage to 64512 (240*128*2 + 24*128), but shifts register usage from producers to consumers. This boost performance up to 631 TFLOPS.

This performance boost is nice to have, but hard to reason about. My theory is la register count in consumers leads to fewer  $ \underline{\text{register bank conflicts}} $. Please let me in comments if you have other explanations!

## Kernel 6: Hiding store latencies

We were able to hide load latencies by separating producers and consumers. Let' how we can hide store latencies.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//48d274ed-de7d-4f85-ae75-336bae842dc5/markdown_0/imgs/img_in_image_box_104_484_1094_776.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Ffefbd3bf5a5e97ea57825273e7b8383f9c08b97d58434b2203e7b0693fa145c3" alt="Image" width="83%" /></div>


A SM processes multiple output tiles throughout the kernel lifespan. For first til see that loads and tensor core operations are parallelized. At the end, we store all computed values to C matrix. During this time, we can also start loading chunks the next output tile. Note that store and load operations do not use any common resources. Loads are stored in SMEM, while stores are done from RMEM to GM.

According to our profiling, around 4572 cycles are spent in storing values to GM. If we start loading chunks for next thread block during this time, we can load 45 1415 = 3.2 chunks. This means, consumers for next thread block can start ru immediately after finishing current thread block!

To implement this, we start our kernel with as many thread blocks as SMs - 132 f H100.

int NUM_SM = 132;
int NUM_THREADS = 128 * 3;
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(...);

Now, we need to decide which tiles are assigned to which SM. Previously, we had for each thread block, and we let the GPU schedule these on different SMs. Now need to do this scheduling by ourselves. Let's follow a simple scheduling logic of assigning consecutive output tiles to a SM:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//48d274ed-de7d-4f85-ae75-336bae842dc5/markdown_1/imgs/img_in_image_box_252_578_924_1097.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F5c8c6642ba15b6f1e765ec4181553e93dbc736df810d2e73be82294d985134f0" alt="Image" width="56%" /></div>


We don’t need much additional logic to overlap stores and loads across tiles. Wh processing a new tile, we will be reusing the barriers and shared queue instead o initializing them. Once the producer finishes loading chunks for a tile, it will immediately start loading chunks for next tile. Consumers will also know when t have finished processing a tile, and can start reading from next position in share queue for next tile.

#### Performance

We see 400 TFLOPs with this strategy, which is a regression from previously 64(TFLOPS! That did not work as well as we planned. Our overlapping stores logic pretty sound, let's see if we have messed up with our scheduling logic.

#### Scheduling and L2 Cache

Instead of looking at what tiles are processed by a single SM, let's look at the firs processed by SMs. These tiles will be processed at the same time.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//48d274ed-de7d-4f85-ae75-336bae842dc5/markdown_2/imgs/img_in_image_box_263_478_936_997.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F168bd5cfa01001c2ddf895e3171a081e09bdb5df88258adf5805eb67cc9e697b" alt="Image" width="56%" /></div>


We see that SMs process very far-away tiles at the same time. This means loading different chunks of memories from A and B matrices at same time. If we are able schedule nearby tiles at same time, then their loaded values will have lots of comp parts of A and B matrices. These common parts will be cached in L2 cache of GF meaning we don't have to load tiles from GMEM all the time! Let's see how this scheduling looks like:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//48d274ed-de7d-4f85-ae75-336bae842dc5/markdown_3/imgs/img_in_image_box_263_136_938_651.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A55Z%2F-1%2F%2Fc49dc3404a0e799b5efe61f37d15ab4fb1242ed2e266c9372c3a89b3901743a7" alt="Image" width="56%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Diagram not to scale, 4 x 4 regions correspond to 128 tiles (16 x 8)</div> </div>


Note that same colored tiles are scheduled at same time. This means lots of com accesses to A/B matrices at same time - all served by L2 cache!

Note that we used only 128 SMs in the diagram because it is easily groupable in configuration. Making everything a power of two makes our scheduling logic mu simpler.

#### Performance

660 TFLOPs. We hit a L2 cache hit rate of 83%, meanwhile cuBLAS only hits 70% cache hit rate.

It is not hard to modify the logic to use all 132 SMs. We can still keep this configuration but assign some tiles in next group to leftover SMs. We keep doing till we go over all tile groups. Also, our tile configuration need not be 16x8, it can something small like 2x2 as well.

After trying several tile group configurations, I found that using 132 SMs instead 128 SMs is slower (655 TFLOPs). This is because our tile counts divide roundly 16 x 8 regions - leading to better L2 cache hits if we use 128 SMs.

## Kernel 7: Faster barriers

Note that our current barrier implementation is recommended by the  $ \underline{CUDA} $  $ \underline{programming.guide} $. It turns out there exists a faster barrier implementation which can significantly speed up our kernel. This implementation is only referenced in  $ \underline{PTX guide} $, without any CUDA API. And it is left as an exercise to the reader as which one is better :)

Let's list out both barrier APIs, and start using the new one!

### CUDA Barrier API

__shared__ cuda::barrier bar;

// Initialize CUDA barrier.
// 128*2 tokens for consumers, 1 token for producer thread.
init(&bar, 128*2 + 1);

// Arrival API
auto token = bar.arrive();

// Wait API
auto token = bar.arrive();
bar.wait(token);

PTX Barrier API

// Initialize PTX barrier
__shared__ uint64_t bar;
int phase = 0;
// 128*2 tokens for consumers, 1 token for producer thread.
init_barrier(&bar, 128*2 + 1);

// Arrival API.
arrive(&bar);

// Wait API
wait(&bar, phase);
phase ≈ 1;

There are 2 differences in the APIs:

- Phase variable: We manually keep track of phase variable, which is parity of many times we have called  $ \text{wait} $ on the barrier. There is no other significant phase variable. The underlying API demands we manually track this and this in the API. This is an abstraction leak, which is probably needed for performance reasons.

Note that we do not need to re-initialize a barrier once the wait call has completed. We can simply reuse it as it was freshly initialized with previ values. A barrier is typically reused hundreds of times as we load hundreds in shared queue.

- Tokens: Another difference is that this API does not use any tokens in arri and wait calls. This makes the implementation cleaner, and allows us to fur optimize our synchronizations. This means that all threads who execute need to have called arrive first. We can reduce number of token synchronization to from 257 to 3 (one per producer and consumer). Using less synchronization makes our code faster:

// Initialize PTX barrier
__shared__ uint64_t bar;
int phase = 0;
// 1 token for each consumer, 1 token for producer thread.
init_barrier(&bar, 2 + 1);

// Arrival API.
// Only call from 1 thread per producer/consumer
if (threadIdx.x = 0) {
    arrive(&bar);
}

// Wait API
wait(&bar, phase);
phase ≈ 1;

Note that the new API needs to be implemented in PTX. These are simple CUD wrappers over PTX code, highlighted in the  $ \underline{\text{github code}} $.

#### Performance

The new barrier API gives a nice 10% performance boost, getting us to 704 TFL. We have now achieved 98% performance of cuBLAS. The remaining optimization give us smaller returns, but will slowly take us up to and further than cuBLAS.

## Kernel 8: Thread Block Clusters

Clusters are a new Hopper feature which groups multiple thread blocks running concurrently across multiple SMs. Multiple SMs in a cluster can synchronize and collaboratively fetch and exchange data.

To use this feature, we need to declare this in the kernel function definition:

// This launches a kernel with 2 SMs in each cluster.
__global__ void __cluster_dims__(2, 1, 1) kernel(...) {

// ... kernel code

}

### TMA Multicast

Multiple SMs in a cluster can load the same tile using TMA multicast operation. is faster than loading the tile twice from L2 cache. Nearby tiles read same chunk input matrices, making this feature very useful.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//f939bb66-a53e-4f58-9da0-e56fa9d9c8dd/markdown_3/imgs/img_in_image_box_158_454_1017_1233.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A57Z%2F-1%2F%2F40508107799784d3e38089204100e2aaa15943eb965be7aa5e31aa2c6979f3e5" alt="Image" width="72%" /></div>


Above figure shows when 2 vertically consecutive tiles run on different SMs in s cluster. They need to load 2 different chunks from A, but same chunk from B. Th chunk from B can be multicasted to the SMs in the cluster. TMA supports this functionality.

TMA multicast operation is a PTX instruction. Like other cases, this is not  $ \underline{\text{comp}} $ but lacks a wrapper function in CUDA.

cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.muast::cluster

In order to use this, we will also need to synchronize barriers across different SN cluster. PTX barrier provides this functionality by appending cluster keyword arrive function. We provide wrappers to  $ \underline{\text{both methods}} $ in our github code.

#### Performance

This gets us to 734 TFLOPs. We are now doing slightly better than cuBLAS, at 1 of cuBLAS performance.

Note that it is possible to group cluster in different ways(horizontal tiles), and ev using cluster of size 4 with 2x2 tiles clustered together. Our implementation sup all cluster shapes, but we found vertical clustering of 2 tiles to be the fastest. Thi compensates our uneven tile size(128 x 256). Using larger cluster sizes is much sl likely due to expensive inter-SM synchronization.

## Kernel 9: Micro-optimizations

This kernel includes a series of small optimizations.

• Reordering stores:

We write values of several registers to GMEM. We can order them in a w that consecutive writes map to nearby memory locations. This results in slightly better performance. Relevant part of our store logic:

#define ST(i, j, v) block_C[(j)*M + i + offset] = v;

// Store register values in a different order.
// We group stores by destination column.
// Note that C is column-major, resulting in nearby
// stores for nearby instructions.

ST(row+8, col, d[w/16][2]);
ST(row, col, d[w/16][0]);

ST(row+8, col+1, d[w/16][3]);
ST(row, col+1, d[w/16][1]);

ST(row+8, col+8, d[w/16][6]);
ST(row, col+8, d[w/16][4]);

ST(row+8, col+9, d[w/16][7]);
ST(row, col+9, d[w/16][5]);

#undef ST

• Skipping L1/L2 cache for writes:

○ We can use  $ \underline{\text{cache hints}} $ to skip store the value directly to GMEM, skippi.

L1/L2 caches - freeing up slightly more space for A,B matrices. Using  $ \underline{\text{stwt()}} $ method provided by CUDA:

#define ST(i, j, v) __stwtt(&block_C[(j)*M + i + offset], v);

Skip resetting registers to 0:

Remember that Tensor core operations accumulate values, therefore we to reset their registers to 0 between processing different tiles.

memset(d, 0, sizeof(d));

○ If we look into  $ \underline{\text{tensor core spec}} $, it is possible to set a flag to control when the tensor core operation does the accumulation. This switches the tensor co

operations between C = A*B and C = A*B+C.

We can set this flag on the first time we use the tensor core instruction output tile. This helps us avoid resetting registers to 0 every time we pro an output tile.

#### Performance

These optimizations together help us get from 734 TFLOPs to 747 TFLOPs. We started seeing diminishing returns from our optimizations, but this doesn't stop

## Kernel 10: Async Stores

We have spent some time optimizing performance for store operations, but there another way to achieve similar results. We can store register values to SMEM, an TMA to store these values asynchronously to GMEM!

Only caveat is we are left with smaller SMEM space to use for our shared queue. hard to reason if this is better, let's try this and see what goes!

// SMEM variables
__shared__ bf16 sA[QSIZE * BM*BK];
__shared__ bf16 sB[QSIZE * BK*BN];
__shared__ bf16 sC[BN*BM];

// ... <Consumer logic: Load + Tensor Core> ...

// Wait for any pending TMA store operation.
asm volatile("cp.async.bulk.wait_group 0;");

// ... <Store logic, storing to sC instead of C> ...

// Wait for 256 threads to arrive here.
// This means all writes to sC have finished.
asm volatile("bar.sync 1, 256;\\n");
// Issue TMA store for output tile from one of the consumer threads:
if (threadIdx.x = 128) {
    store_async(&tensorMapC, &sC[0], num_block_m*BLOCK_M, num_block_n*BLOCK_M);
    asm volatile("cp.async.bulk.commit_group");
}

#### Performance

This gets us to 758 TFLOPs, another 2% improvement. At this point, we are run out of more ideas, so let's bring in some big guns.

## Kernel 11: Hilbert Curves

Let us revisit scheduling of output tiles on SMs in the diagram below. We schedu same-colored tiles to SMs at the same time. This time we number tiles by the orc which they run on SMs. Note that we don't explicitly wait for all SMs to process assigned tiles before scheduling next group. This naturally happens as we assum take similar amount of time to process tiles.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5b86f192-3125-4357-b584-0c665e0215da/markdown_3/imgs/img_in_image_box_185_657_1002_1288.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A19%3A03Z%2F-1%2F%2F33342234fbdd43a6329bfedbcd7972ea7c255246956fc92aa8743ff0b35ee757" alt="Image" width="68%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Diagram not to scale, 4x4 groups correspond to 128 tiles (16 x 8)</div> </div>


Note that while we see lots of L2 cache hits  $ \underline{\text{within}} $ the same tile group, our sched is not optimal across tile groups. We run tiles in order: Blue, Green, Gray, Red.

Green(#2) and Gray(#3) tiles will have not share any common chunks from A/B. W fix this by scheduling by swapping Red and Gray tiles below:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//62082008-0428-4a74-b4ca-63904ce95b5c/markdown_0/imgs/img_in_image_box_221_272_973_855.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F45d61fa020acbf0dfe99e909989dc19ce625fefc85a5cdcefb6af8505c664647" alt="Image" width="63%" /></div>


Swapped #3 and #4 tile order

Implementing this for large matrix can get very complex. Thankfully, filling a ma in a spatial order is a well-researched problem - and the answer is  $ \underline{\text{Hilbert Curve}} $

Hilbert Curve is a space-filling curve which covers all cells of a matrix while en<sup>st</sup> it visits “nearby” cells together. If we take any segment of it, we will find that all covered are spatially close. This gives us a new scheduling algorithm. Create a H Curve over [M/BM, N/BN] matrix and schedule tiles using this order. Consecutiv<sup>t</sup> will be scheduled at same time.

Following is a demonstration of Hilbert Curve on 8x8 matrix. It starts from top l and ends at top right.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//62082008-0428-4a74-b4ca-63904ce95b5c/markdown_1/imgs/img_in_image_box_489_94_786_386.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2Faec43d6918a158be0f8bfbfa2fc1f809160483ab141fb4500bbd895c5b25680a" alt="Image" width="24%" /></div>


#### Performance

This gets us a 1% boost to 764 TFLOPs. We have a come a far way to 107% of cul performance. This is a good time to stop and conclude our thoughts.

## Conclusion

Here's a plot that compares our fastest kernel against cuBLAS across increasing sizes:

<div style="text-align: center;"><div style="text-align: center;">TFLOPs vs matrix size</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//62082008-0428-4a74-b4ca-63904ce95b5c/markdown_1/imgs/img_in_chart_box_83_889_1104_1463.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A54Z%2F-1%2F%2F8b5d9004e10101cd305fb6c2c44fa499e28aa4b2e86e3fe7baef02dd002b930a" alt="Image" width="85%" /></div>


Get the data · Created with Datawrapper

### Our kernel performance varies for different N:

• 2% faster for N=512

• 17% faster for N=1024

7-8% faster for N=2048, 4096

1.5% faster for N=8192

For small N, matmul kernel is memory bound. This leads to only a small room of improvement.

For very large values of N, matmul kernel becomes  $ \underline{\text{power bound}} $! H100 GPU has maximum power cap of 700W - which is not enough to use all tensor cores at the time. This leads to diminishing returns for very large N values.

Note that we don't perform faster for all values of N - we see a mix of sometimes slower, and sometimes faster for different values of N. However, I believe it is po to be at par with extensive autotuning of kernel parameters.

It is further possible to  $ \underline{\text{tweak GPU settings}} $ to improve performance by diverting power from L2 cache to tensor cores. That should result in a performance boost both cuBLAS and our kernels.

All my code is available on  $ \underline{\text{Github}} $.

I’ve recently started writing GPU kernels as a hobby - and hope to do more of it :

### Resources

Here are some resources which helped me learn GPU programming:

• Programming massively parallel processors  $ \underline{\text{video lectures}} $

- Simon's matrix multiplication from scratch  $ \underline{\text{blog}} $.

- GPU Mode Discord group

•  $ \underline{\text{Hopper whitepaper}} $ from Nvidia, with details on new Hopper architecture.

•  $ \underline{\text{CUTLASS}} $ docs for efficient matrix multiplication

-  $ \underline{\text{Flash Attention 3 paper}} $: Highlighting several Hopper-specific techniques

## Appendix

We go over some details of that we avoided before for brevity.

Tensor core operations

Following is the PTX implementation of m64n16k16 tensor core operation:

It takes in  $ \underline{\text{shared memory descriptors}} $ where A and B are stored, and registers w/ output is stored. This operation uses 8 registers per thread. Larger instructions r more registers as parameters.

### Batching WGMMA operations

As WGMMA operations are executed asynchronously on 4 tensor cores per SM, can batch multiple tensor calls and execute them in parallel:

// Mark start of tensor core operations
asm volatile("wgmma.fence.sync.aligned;" :: "memory");

// Wgmma operations
wgmma(d, &sA[0], &sB[0]);
wgmma(d, &sA[BK*BM], &sB[BK*BN]);

// Commit all wgmma operations, and send them to tensor cores
asm volatile("wgmma.commit_group.sync.aligned;" :: "memory");
// Wait for all wgmma operations to finish
asm volatile("wgmma.wait_group.sync.aligned 0;\\n" :: "memory");

1 H100 is the latest "publicly available" GPU generation called Hopper.  $ \underline{\text{Blackwell}} $ is the successor to it - but its not available on any online provider.

2 Simon’s algorithm only achieves 4% because its not using tensor cores. Simon mentio in his blog - and notes that it can speed up performance by 3.5x. However, it still leaves long way to catch up to cuBLAS.

 $ \underline{3} $ L2 Cache is partitioned into 2 parts, with SMs reading from the "nearer" partition. D copied into multiple partitions if required by different SMs. This effectively makes the cache size 25MB. This is a  $ \underline{\text{good video}} $ explaining it.

4 mma, wmma and wgmma instructions are different ways to use tensor cores. mma sta matrix-multiply-add instruction executed by a thread. wmma is mma instruction exec cooperatively by 32 threads in a warp. wgmma does the same for 4 warps in a warp gr Note that mma and wmma instructions have CUDA API - but wgmma requires us to PTX.

### Subscribe to Pranjal's Substack

By Pranjal Shankhdhar · Launched 2 years ago

My personal Substack



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Type your email...</td><td style='text-align: center; word-wrap: break-word;'>Subscribe</td></tr></table>

By subscribing, you agree Substack's  $ \underline{\text{Terms of Use}} $, and acknowledge its  $ \underline{\text{Information Collection Notice}} $ and  $ \underline{\text{Privacy Policy}} $.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_0/imgs/img_in_image_box_88_1310_282_1362.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A52Z%2F-1%2F%2Fd8f36acc7c375c4f9206a25e50658b548efbde83a84ac9fb16fdff848047aa7c" alt="Image" width="16%" /></div>


135 Likes · 10 Restacks

### Discussion about this post

Comments Restacks

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_110_113_164_162.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Fdb2f761e2027f1bd01d1ffa18a243cf2cfb9bbc4d6eaeaaa606112dd7eb0fed8" alt="Image" width="4%" /></div>


Write a comment...

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_112_298_162_345.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Fb7af0086788c97e6a8ca6bd228fb3251d53da0bff8298b0c6e97432b3c12ba1d" alt="Image" width="4%" /></div>


##### Ara 2024年12月1日

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_185_339_207_360.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F15f8dff64ddc6c068a8057f3a515bd349ab53cb38857ccded0ad80de8e15aaa7" alt="Image" width="1%" /></div>


Liked by Pranjal Shankhdhar

##### Incredible

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_179_421_205_444.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F9e860f149e5dc6e073385ee9825ce1cab18399f663fdcdd7dba509bb8641de63" alt="Image" width="2%" /></div>


LIKE (2)

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_300_422_327_446.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F26500e271c01a379cb87cfbe28e957f17a045dac57fe75084c23335041cb408b" alt="Image" width="2%" /></div>


REPLY

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_112_483_162_534.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2Fd8d99913ce21e4e57947be9f869c120ce9788ae22ff7475e3edd4ade31f2cc1e" alt="Image" width="4%" /></div>


##### Pavan Jayasinha 2024年12月1日

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_188_528_207_547.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F7f97af77ea07b5f7843dd6dfe1490bc84993c9424ea08fdf8cd52bd262e65e3b" alt="Image" width="1%" /></div>


Liked by Pranjal Shankhdhar

100% amazing

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_178_609_206_632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F65c205e1ad2f7e35911a51d627f3338a43c0e2e3dac4a8afff3a8dd217ec17b8" alt="Image" width="2%" /></div>


LIKE (2) REPLY

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7c91bd01-4101-42b0-9833-052b8012f196/markdown_1/imgs/img_in_image_box_301_610_328_633.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-11T08%3A18%3A53Z%2F-1%2F%2F001a2b074ffe89936147e1874548bf69e2e71fa8e7f7e00237bb1807eb5e688e" alt="Image" width="2%" /></div>


4 more comments...

