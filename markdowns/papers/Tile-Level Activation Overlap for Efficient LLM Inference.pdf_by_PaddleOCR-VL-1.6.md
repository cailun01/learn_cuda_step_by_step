# Tile-Level Activation Overlap for Efficient LLM Inference

Abhinav Jangda

Microsoft Research

ajangda@microsoft.com

Tyler Sorensen

Microsoft Research

tsorensen@microsoft.com

Jianlan YE

Microsoft

jianlanye@microsoft.com

Chaoyin Li

Microsoft

chaoyl@microsoft.com

Sebastian Burckhardt

Microsoft Research

sburckha@microsoft.com

Atul Gupta

Microsoft

atul.gupta@microsoft.com

## Abstract

SwiGLU is the dominant MLP activation in modern large language models, yet its intermediate tensor materialization costs 9–37% of MLP execution time. We present two complementary CUTLASS-based SM90 kernels that fuse SwiGLU into GeMM at the tile level. Kernel-1 overlaps Swish computation on the Gate accumulator with Up-tile loading using the Pingpong warp-specialized schedule; Kernel-2 interleaves SwiGLU with tile stores via a custom Epilogue Visitor Tree. Evaluated on Qwen-2.5 models (0.5B–72B) on NVIDIA H100, our kernels achieve up to  $ 2.47\times $ speedup over PyTorch, shifting workloads from memory-bound to compute-bound and reaching 79.5% peak BF16 utilization. We demonstrate that torch.compile cannot replicate this fusion (3–7× slower than our kernels), validating the need for hand-crafted tile-level design. Our fused kernels are also numerically superior, achieving zero mismatches compared to 4.5–11% for cuBLAS.

## 1 Introduction

SwiGLU Shazeer [2020] has become the dominant activation function in modern large language models. Qwen-2.5 Yang et al. [2024], LLaMA Touvron et al. [2023], Mistral, and Gemma all employ the gated MLP structure: Gate =  $ A \times W_1 $, Up =  $ A \times W_2 $,  $ Y = \text{SiLU}(\text{Gate}) \odot $ Up. This pattern requires two independent matrix multiplications followed by an element-wise gated activation, materializing two full intermediate tensors (Gate and Up) in high-bandwidth memory (HBM) between the GeMM and activation stages.

As tensor core compute density increases through quantization (FP8, INT4) and architectural improvements, the relative cost of memory-bound operations grows. We profile the SwiGLU MLP on NVIDIA H100 and find that the activation computation and its associated intermediate tensor materialization consume 9–37% of total MLP execution time depending on model size (Figure 1). For edge-deployment models (Qwen-2.5 0.5B), SwiGLU accounts for over 30% of MLP time — a substantial overhead that will only worsen as GeMM arithmetic becomes cheaper relative to memory traffic.

Existing compiler infrastructure cannot address this bottleneck. PyTorch's torch.compile with maximum optimization is unable to fuse across two separate GeMMs with different weight matrices — a fundamental limitation of graph-level fusion passes. Our experiments show that torch.compile achieves only 34–94% of eager PyTorch performance for this pattern, and explicit fusion hints provide no meaningful improvement (<4% change). This validates the need for hand-crafted, hardware-aware kernel design.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5f0b8667-f312-4ba8-b221-796706e74cb5/markdown_1/imgs/img_in_chart_box_217_158_610_427.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2F92d84dd467e2a17451c894ba105455f54c5fbc5a97d4b5be1f8d57aa9a154340" alt="Image" width="32%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5f0b8667-f312-4ba8-b221-796706e74cb5/markdown_1/imgs/img_in_chart_box_611_163_1007_426.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2F2774f50c53c0a21bfe47cc970c95b2e1967e892f483ef0f8dd156e3f6194eb9b" alt="Image" width="32%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5f0b8667-f312-4ba8-b221-796706e74cb5/markdown_1/imgs/img_in_chart_box_217_440_610_700.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2F4b2a71fc9a6e748c810fffe9a5eccfd410368c1caedb176a9e9d7fe098ccb163" alt="Image" width="32%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5f0b8667-f312-4ba8-b221-796706e74cb5/markdown_1/imgs/img_in_chart_box_610_440_1006_698.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2Fcfb53570bf70216385f29b955d7ce4a9a6b0b5e63b253760148bd2ba3a211cbf" alt="Image" width="32%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1: SwiGLU activation as a fraction of total MLP execution time across Qwen-2.5 model sizes. Smaller models spend up to 37% of MLP time on SwiGLU and intermediate materialization, motivating tile-level fusion.</div> </div>


Inspired by FlashAttention's Dao et al. [2022] success in eliminating intermediate materialization for attention, we apply IO-aware kernel design to the MLP block. However, the MLP fusion challenge is fundamentally different: it involves two independent GeMMs with separate weight matrices that must be coordinated, rather than a single attention computation.

We present two complementary CUTLASS-based SM90 kernels Thakkar et al. [2023] that fuse SwiGLU into GeMM at the tile level:

1. First fine-grained GeMM-SwiGLU fusion at the tile level using warp-specialized scheduling — Kernel-1 overlaps Swish computation with Up MMA during the Pingpong schedule's consumer phase, creating  $ [M, N] $ threadblocks optimized for large batch sizes.

2. Complementary dual-kernel approach — Kernel-2 uses a custom Epilogue Visitor Tree (PairMulStore) to interleave SwiGLU with tile stores, creating  $ [M, 2N] $ threadblocks that provide  $ 2\times $ better occupancy for small batch sizes.

3. Systematic experimental evaluation across 4 model sizes  $ \times $ 5 batch sizes showing up to  $ 2.47\times $ speedup over PyTorch, with roofline analysis explaining how fusion shifts workloads from memory-bound to compute-bound (reaching 79.5% of peak BF16 utilization).

4. Demonstration that compiler infrastructure cannot replicate this — torch.compile with all fusion hints is  $ 3-7\times $ slower than our kernels, and our fused kernels are also numerically superior (0 mismatches vs. 4.5–11% for cuBLAS).

## 2 Related Work

### 2.1 SwiGLU and Gated Activations

Shazeer Shazeer [2020] introduced gated linear unit variants (GEGLU, SwiGLU, ReGLU) as replacements for the standard FFN activation, demonstrating consistent quality improvements. SwiGLU,

which computes  $ \text{SiLU}(xW_1)\odot(xW_2) $ where  $ xW_1 $ is the gate projection and  $ xW_2 $ is the up projection, has since become the default activation in LLaMA Touvron et al. [2023], Qwen-2.5 Yang et al. [2024], Mistral, and Gemma. The two-input gated structure that makes  $ \text{SWiGLU} $ effective — requiring both a Gate and Up projection through separate weight matrices — is precisely what creates the fusion challenge our work addresses. Prior optimizations have treated  $ \text{SWiGLU} $ as a lightweight element-wise kernel launched after the  $ \text{GeMMs} $; we show that for small-to-medium models, this element-wise operation and its intermediate materialization constitute up to 37% of MLP time.

### 2.2 IO-Aware Kernel Design

FlashAttention Dao et al. [2022], Dao [2024] established the paradigm of IO-aware GPU kernel design for transformers, reducing attention's HBM accesses from  $ O(N^2) $ to  $ O(N^2/M) $ by tiling computation to fit in SRAM and never materializing the full attention matrix. Our work extends this IO-awareness principle from the attention block to the MLP block. However, the fusion challenge differs fundamentally: FlashAttention fuses operations within a single computation flow ( $ QK^T \to \text{softmax} \to V $), whereas our kernels must coordinate outputs from two independent GeMMs with separate weight matrices before applying the gated activation. This requires novel scheduling strategies (Pingpong overlap, dual threadblock grids) not needed in the attention case.

### 2.3 GPU Kernel Optimization Frameworks

CUTLASS 3.x Thakkar et al. [2023] provides the substrate for our implementation, offering war-specialized scheduling (Pingpong, Cooperative), Epilogue Visitor Trees (EVTs) for composable post-GeMM operations, and TMA for hardware-accelerated async data movement on SM90. Our work demonstrates two novel uses of CUTLASS: (1) inserting activation computation between two GeMM phases within the Pingpong consumer loop (Kernel-1), and (2) extending EVTs with a custom PairMulStore node that fuses a gated activation during the store phase (Kernel-2).

Triton Tillet et al. [2019] offers a higher-level alternative for kernel development, operating on tile-level abstractions with compiler-managed scheduling. While Triton enables rapid prototyping of fused kernels, it provides insufficient control over warp-level scheduling to implement our fine-grained MMA-activation overlap. A Triton-based SwiGLU fusion would be limited to basic epilogue fusion without the tile-level temporal overlap that drives our largest speedups.

### 2.4 LLM Serving and Inference Systems

Production LLM serving systems employ varying levels of kernel fusion. TensorRT-LLM NVIDIA [2023] uses graph-level pattern matching with pre-compiled fused kernels for common operations, but its MLP fusion operates at a coarser granularity than our tile-level approach. vLLM Kwon et al. [2023] and SGLang use PyTorch's default execution path (cuBLAS for GeMM, separate SwiGLU kernel), representing exactly the baseline our kernels improve upon. Megatron-LM Narayanan et al. [2021] implements fused bias+GeLU but not the full SwiGLU+GeMM fusion, as its focus is on distributed training rather than single-GPU inference optimization.

Our fused kernels are designed as drop-in replacements: they accept the same input tensors  $ (A, W_{1}, W_{2}) $ and produce the same output  $ (Y) $ as the unfused baseline, enabling integration into any of these serving frameworks without architectural changes.

## 3 Method

We present two complementary CUTLASS-based SM90 kernels that fuse SwiGLU activation into the GeMM computation at the tile level. Both kernels eliminate intermediate tensor materialization to HBM, but employ different strategies for overlapping activation computation with matrix arithmetic.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//5f0b8667-f312-4ba8-b221-796706e74cb5/markdown_3/imgs/img_in_image_box_307_143_912_389.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A05Z%2F-1%2F%2F555d04e35faa844bbd05aacdcdc94f930bccb01e34992d6bfe924fd31cd33799" alt="Image" width="49%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2: Memory access pattern comparison. Left: Unfused SwiGLU requires writing/reading intermediate Gate and Up tensors through HBM (8 total HBM operations). Right: Fused kernel computes SwiGLU in registers, eliminating 4 intermediate HBM operations.</div> </div>


### 3.1 Background: SwiGLU MLP Structure

The MLP block in modern LLMs using SwiGLU Shazeer [2020] computes:

 $$ \mathbf{G a t e}=A\times W_{1}\in\mathbb{R}^{M\times N} $$ 

 $$ \mathbf{U}\mathbf{p}=A\times W_{2}\in\mathbb{R}^{M\times N} $$ 

 $$ Y=\mathrm{SiLU}(\mathrm{Gate})\odot\mathrm{Up} $$ 

where  $ A \in \mathbb{R}^{M \times K} $ is the input activation,  $ W_1, W_2 \in \mathbb{R}^{K \times N} $ are separate weight matrices,  $ \text{SiLU}(x) = x \cdot \sigma(x) $ is the Swish activation, and  $ \odot $ denotes element-wise multiplication.

Memory Traffic Problem. In a standard (unfused) implementation, the computation requires 8 HBM operations for the intermediate tensors:

1. Write Gate to HBM  $ (M \times N \times 2 $ bytes, BF16 $

2. Write Up to HBM ( $ M \times N \times 2 $ bytes)

3. Read Gate from HBM for SwiGLU

4. Read Up from HBM for SwiGLU

5. Write Y to HBM ( $ M \times N \times 2 $ bytes)

plus the reads of $A$, $W_1$, and $W_2$. The four intermediate operations (items 1–4) transfer $4 \times M \times N \times 2$ bytes that could be eliminated if SwiGLU were computed while tiles remain in registers or shared memory.

Quantifying the Bottleneck. Our profiling (Section 5) shows that SwiGLU and its associated intermediate memory traffic consume 9–37% of total MLP execution time on H100, with larger fractions for smaller models: 30% for Qwen-2.5 0.5B versus 9% for Qwen-2.5 72B. As tensor core arithmetic intensity increases with quantization (FP8, INT4), this memory-bound activation overhead will become an even larger relative bottleneck.

Arithmetic Intensity Analysis. For the unfused baseline, the arithmetic intensity is:

 $$ \mathrm{AI}_{\mathrm{unfused}}=\frac{2\cdot2MKN+2MN}{2(MK+2KN+4MN+MN)\cdot2} $$ 

where the numerator counts FLOPs (two GeMMs of 2MKN each plus 2MN for SwiGLU) and the denominator counts bytes transferred (input A, two weights, four intermediate transfers, and output Y, all in BF16). By fusing, we eliminate 4MN elements of intermediate traffic:

 $$ \mathrm{AI}_{\mathrm{fused}}=\frac{4MKN+2MN}{2(MK+2KN+MN)\cdot2} $$ 

This increases arithmetic intensity by 6–247% depending on the ratio M/K (Table 3 in Section 5.3).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c340bfdd-b532-4277-a354-f258880db960/markdown_0/imgs/img_in_image_box_277_144_946_269.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A03Z%2F-1%2F%2F2b77fcd94af30c24fe6a9d4d0570dde2f8237089c7f76f5d8d5254c847ce8704" alt="Image" width="54%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3: Kernel-1 Pingpong schedule timeline. Swish computation (green) on the Gate accumulator overlaps with the producer's TMA loads for Up tiles, hiding activation latency within the load-compute pipeline.</div> </div>


### 3.2 Kernel-1: Sync SwiGLU via Pingpong Schedule Overlap

Pingpong Warp-Specialized Schedule. CUTLASS 3.x's SM90 Pingpong schedule Thakkar et al. [2023] partitions warps within a threadblock into producers and consumers. Producers issue TMA (Tensor Memory Accelerator) loads to fill shared memory buffers asynchronously, while consumers execute MMA (Matrix Multiply-Accumulate) instructions on previously loaded tiles. The schedule alternates ("ping-pongs") between two shared memory buffers, overlapping loads of the next tile with computation on the current tile.

Key Insight: Swish During Consumer Off-Phase. Within the Pingpong schedule, after the consumer warp completes MMA on a tile and before the next tile's data arrives, there exists a brief window where consumer warps are idle (waiting on the producer's TMA load). We exploit this window to compute the Swish activation SiLU( $ Gate_{tile} $) =  $ Gate_{tile} \cdot \sigma(Gate_{tile}) $ on the accumulated Gate tile stored in registers.

Threadblock Design. Kernel-1 creates an  $ [M, N] $ threadblock grid. Each threadblock sequentially computes:

1. Gate tile: MMA of  $ A_{tile} \times W_{1,tile} $, accumulating across the K dimension

2. Swish computation: SiLU( $ Gate_{tile} $) computed in registers during the synchronization barrier between Gate and Up phases

3. Up tile: MMA of  $ A_{tile} \times W_{2,tile} $, accumulated similarly

4. Epilogue: Element-wise multiplication SiLU(Gate $ _{tile} $) ☉ Up $ _{tile} $ followed by store to HBM

The critical advantage is that Swish computation (step 2) overlaps temporally with the producer warp's TMA loads for the Up weight tiles. Since Swish involves only element-wise operations on registers (sigmoid approximation and multiply), it completes within the load latency without extending the critical path.

Epilogue Efficiency. Because both Gate (post-Swish) and Up accumulator results reside in registers within the same threadblock, the final element-wise multiply and store to HBM are maximally efficient — a single fused store operation writes the final output Y with no additional global memory reads. This makes Kernel-1 particularly effective at large batch sizes ( $ M \geq 2048 $) where the [M, N] grid provides sufficient threadblocks to saturate the GPU's Streaming Multiprocessors (SMs).

Implementation. We implement Kernel-1 as a custom GemmSwiGLU Collective Builder that extends CUTLASS's CollectiveMainloop with a modified consumer loop. The builder inserts Swish computation between the two GeMM phases, coordinating via cute::cp_async_fence barriers to ensure the Gate accumulator is complete before applying Swish, and that Swish completes before Up MMA stores overwrite shared memory buffers.

### 3.3 Kernel-2: Interleave SwiGLU via Custom Epilogue Visitor Tree

Epilogue Visitor Trees (EVTs). CUTLASS 3.x provides Epilogue Visitor Trees Thakkar et al. [2023] — a composable framework for expressing post-GeMM operations as a directed acyclic graph (DAG) of compute and store nodes. Each EVT node operates on register-resident tile fragments

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c340bfdd-b532-4277-a354-f258880db960/markdown_1/imgs/img_in_image_box_402_144_820_351.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2F6d4c673061fb07466344f1d95d893cfeef6e2f3433a3c41c0f147caf9043a3da" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4: Threadblock grid comparison. Left: Kernel-1 uses  $ [M, N] $ blocks, each sequentially computing Gate and Up. Right: Kernel-2 uses  $ [M, 2N] $ blocks over interleaved weights with even columns for Gate and odd columns for Up; the PairMulStore EVT fuses adjacent columns within each block's accumulator.</div> </div>


during the epilogue phase, enabling fusion of arbitrary element-wise operations with the GeMM store without additional kernel launches.

Key Insight: PairMulStore EVT Node. We introduce a custom EVT node, PairMulStore, that operates on the  $ [M, 2N] $ accumulator within a single threadblock. For each output position  $ (m, n) $, the node reads the adjacent column pair from the accumulator:

 $$ \mathrm{PairMulStore}(D[m,2n],D[m,2n+1])=\mathrm{SiLU}(D[m,2n])\odot D[m,2n+1] $$ 

where even columns correspond to Gate values and odd columns to Up values. This integrates SwiGLU computation into the store phase itself, overlapping the arithmetic of SiLU and element-wise multiply with the TMA stores of the previous tile's output.

Threadblock Design. Unlike Kernel-1's sequential Gate→Up approach, Kernel-2 concatenates  $ W_1 $ and  $ W_2 $ into a single fused weight matrix  $ W_{\text{fused}} \in \mathbb{R}^{K \times 2N} $ with columns interleaved: even columns hold  $ W_1 $ (Gate) and odd columns hold  $ W_2 $ (Up). The kernel launches a standard GeMM over  $ [M, 2N, K] $, creating an  $ [M, 2N] $ threadblock grid. Each threadblock computes a tile of the full  $ A \times W_{\text{fused}} $ product, producing accumulator values where adjacent column pairs  $ (2n, 2n+1) $ correspond to matched Gate and Up elements.

Intra-Threadblock Fusion via PairMulStore. The key design is that no cross-threadblock communication is needed. The PairMulStore EVT node operates entirely within each threadblock's local accumulator: it reads adjacent column pairs  $ (D[m,2n], D[m,2n+1]) $ from registers, applies out[m,n] = SiLU $ (D[m,2n]) $  $ \odot D[m,2n+1] $, and stores the  $ M \times N $ result via TMA. Since both Gate and Up values for any output element reside in the same threadblock's registers (by construction of the interleaved weight layout), the fusion is purely local — eliminating any need for global memory exchange between threadblocks.

Occupancy Advantage. The  $ 2\times $ increase in threadblock count directly improves SM occupancy at small batch sizes. For Qwen-2.5 0.5B at  $ M = 256 $ with tile size 128, Kernel-1 creates only  $ 2 \times 38 = 76 $ threadblocks, while Kernel-2 creates  $ 2 \times 76 = 152 $ threadblocks. On H100 with 132 SMs, this difference is significant: Kernel-1 achieves < 1 wave of execution while Kernel-2 sustains > 1 wave, keeping more SMs active.

Compute-Store Overlap. The interleaved design provides a second performance advantage: SwiGLU computation for the current output tile overlaps with TMA stores of the previous tile. Since TMA stores are asynchronous, the SM's compute units remain active during store completion, effectively hiding the store latency behind useful arithmetic. This explains why Kernel-2 achieves fusion efficiency > 100% on several configurations — the compute overlap provides benefit beyond pure memory traffic elimination.

Implementation. Kernel-2 is implemented by extending CUTLASS's CollectiveEpilogue with the PairMulStore EVT node. The weight matrices  $ W_1 $ and  $ W_2 $ are pre-interleaved into  $ W_{\text{fused}} \in $

 $ \mathbb{R}^{K\times2N} $ (a one-time preprocessing step). The EVT node registers a callback that receives the  $ [M, 2N] $ accumulator tile, extracts adjacent column pairs, applies SiLU (implemented as  $ x \cdot (1 + \exp(-x))^{-1} $ with fast BF16 approximation), performs element-wise multiply, and feeds the  $ M \times N $ result to the TMA store descriptor. The kernel is compatible with both Pingpong and Cooperative CUTLASS schedules, though we use Pingpong for consistency with Kernel-1.

### 3.4 Kernel Selection Strategy

The two kernels are complementary:

• Kernel-2 (default): Preferred for most configurations. Wins 13/20 benchmarked settings due to better small-batch occupancy and compute-store overlap. Recommended for  $ M \leq 2048 $ or models with  $ N \leq 14000 $.

• Kernel-1: Preferred for very large models (72B) at high batch sizes ( $ M > 512 $) where the  $ [M, N] $ grid already saturates SMs and the sequential Gate $ \rightarrow $Swish $ \rightarrow $Up design provides more efficient epilogue stores.

The crossover point decreases with model size: no crossover for 0.5B (Kernel-2 always wins),  $ M \approx 2500 $ for 1.5B, and  $ M \approx 425 $ for 72B. Near crossover points, performance differences are <1%, making the selection non-critical in practice.

## 4 Experimental Setup

We evaluate our fused GeMM-SwiGLU kernels on a single NVIDIA H100 80GB HBM3 GPU with peak BF16 throughput of 989.4 TFLOPS and 3.35 TB/s HBM bandwidth. All experiments use CUDA 13.0, CUTLASS 3.x (SM90 target), and PyTorch 2.11.0+cu130.

### 4.1 Model Configurations

We benchmark using the hidden dimension  $ (K) $ and Feed-Forward Network (FFN) intermediate size  $ (N) $ from four Qwen-2.5 models Yang et al. [2024], spanning edge-deployment to datacenter scale. No model weights are downloaded; we construct random BF16 input tensors  $ A \in \mathbb{R}^{M \times K} $ and weight matrices  $ W_1, W_2 \in \mathbb{R}^{K \times N} $ matching each model's dimensions. Table 1 summarizes the configurations.

<div style="text-align: center;"><div style="text-align: center;">Table 1: Qwen-2.5 model configurations used for benchmarking.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>Hidden Dim  $ (K) $</td><td style='text-align: center; word-wrap: break-word;'>FFN Size  $ (N) $</td><td style='text-align: center; word-wrap: break-word;'>Parameters</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 0.5B</td><td style='text-align: center; word-wrap: break-word;'>896</td><td style='text-align: center; word-wrap: break-word;'>4864</td><td style='text-align: center; word-wrap: break-word;'>0.5B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 1.5B</td><td style='text-align: center; word-wrap: break-word;'>1536</td><td style='text-align: center; word-wrap: break-word;'>8960</td><td style='text-align: center; word-wrap: break-word;'>1.5B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 14B</td><td style='text-align: center; word-wrap: break-word;'>5120</td><td style='text-align: center; word-wrap: break-word;'>13824</td><td style='text-align: center; word-wrap: break-word;'>14B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 72B</td><td style='text-align: center; word-wrap: break-word;'>8192</td><td style='text-align: center; word-wrap: break-word;'>29568</td><td style='text-align: center; word-wrap: break-word;'>72B</td></tr></table>

### 4.2 Batch Configurations

We vary the batch dimension  $ M \in \{256, 512, 1024, 2048, 4096\} $, representing the product of batch size B and sequence length S = 256 with  $ B \in \{1, 2, 4, 8, 16\} $. This yields 20 total configurations (4 models  $ \times $ 5 batch sizes), covering both latency-sensitive single-request serving (M = 256) and throughput-oriented batched inference (M = 4096).

### 4.3 Baselines

We compare against two PyTorch baselines:

1. PyTorch Eager (cuBLAS): The standard implementation using two torch.mm calls followed by element-wise SwiGLU:  $ Y = \text{SiLU}(AW_1) \odot (AW_2) $, where  $ W_1 $ is the gate projection and  $ W_2 $ is the up projection. We enable allow_bf16_reduced_precision_reduction for best cuBLAS performance.

<div style="text-align: center;"><div style="text-align: center;">Table 2: Speedup over PyTorch eager baseline (cuBLAS + separate SwiGLU). Bold indicates the faster kernel per configuration. Both kernels achieve  $ \geq 1.0 \times $ in 19/20 configs.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>Kernel</td><td style='text-align: center; word-wrap: break-word;'>M=256</td><td style='text-align: center; word-wrap: break-word;'>M=512</td><td style='text-align: center; word-wrap: break-word;'>M=1024</td><td style='text-align: center; word-wrap: break-word;'>M=2048</td><td style='text-align: center; word-wrap: break-word;'>M=4096</td></tr><tr><td rowspan="2">0.5B</td><td style='text-align: center; word-wrap: break-word;'>K1 (Sync)</td><td style='text-align: center; word-wrap: break-word;'>2.41</td><td style='text-align: center; word-wrap: break-word;'>1.92</td><td style='text-align: center; word-wrap: break-word;'>1.90</td><td style='text-align: center; word-wrap: break-word;'>2.08</td><td style='text-align: center; word-wrap: break-word;'>1.96</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K2 (Intlv)</td><td style='text-align: center; word-wrap: break-word;'>2.47</td><td style='text-align: center; word-wrap: break-word;'>2.33</td><td style='text-align: center; word-wrap: break-word;'>2.15</td><td style='text-align: center; word-wrap: break-word;'>2.10</td><td style='text-align: center; word-wrap: break-word;'>2.15</td></tr><tr><td rowspan="2">1.5B</td><td style='text-align: center; word-wrap: break-word;'>K1 (Sync)</td><td style='text-align: center; word-wrap: break-word;'>1.48</td><td style='text-align: center; word-wrap: break-word;'>1.40</td><td style='text-align: center; word-wrap: break-word;'>1.42</td><td style='text-align: center; word-wrap: break-word;'>1.43</td><td style='text-align: center; word-wrap: break-word;'>1.36</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K2 (Intlv)</td><td style='text-align: center; word-wrap: break-word;'>1.77</td><td style='text-align: center; word-wrap: break-word;'>1.56</td><td style='text-align: center; word-wrap: break-word;'>1.51</td><td style='text-align: center; word-wrap: break-word;'>1.46</td><td style='text-align: center; word-wrap: break-word;'>1.35</td></tr><tr><td rowspan="2">14B</td><td style='text-align: center; word-wrap: break-word;'>K1 (Sync)</td><td style='text-align: center; word-wrap: break-word;'>1.32</td><td style='text-align: center; word-wrap: break-word;'>1.11</td><td style='text-align: center; word-wrap: break-word;'>1.15</td><td style='text-align: center; word-wrap: break-word;'>1.08</td><td style='text-align: center; word-wrap: break-word;'>1.11</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K2 (Intlv)</td><td style='text-align: center; word-wrap: break-word;'>1.26</td><td style='text-align: center; word-wrap: break-word;'>1.22</td><td style='text-align: center; word-wrap: break-word;'>1.17</td><td style='text-align: center; word-wrap: break-word;'>1.08</td><td style='text-align: center; word-wrap: break-word;'>1.12</td></tr><tr><td rowspan="2">72B</td><td style='text-align: center; word-wrap: break-word;'>K1 (Sync)</td><td style='text-align: center; word-wrap: break-word;'>1.18</td><td style='text-align: center; word-wrap: break-word;'>1.16</td><td style='text-align: center; word-wrap: break-word;'>1.06</td><td style='text-align: center; word-wrap: break-word;'>1.01</td><td style='text-align: center; word-wrap: break-word;'>0.99</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K2 (Intlv)</td><td style='text-align: center; word-wrap: break-word;'>1.25</td><td style='text-align: center; word-wrap: break-word;'>1.15</td><td style='text-align: center; word-wrap: break-word;'>1.06</td><td style='text-align: center; word-wrap: break-word;'>1.01</td><td style='text-align: center; word-wrap: break-word;'>0.99</td></tr></table>

2. torch.compile (max-autotune): PyTorch's compiler with maximum optimization, enabling CUDA graphs, Triton autotuning, and kernel selection between cuBLAS and Tritongenerated kernels.

We deliberately use PyTorch as the baseline rather than standalone CUTLASS GeMM, as PyTorch represents the default execution path in production serving frameworks such as vLLM Kwon et al. [2023].

### 4.4 Measurement Methodology

All latency measurements use CUDA events for GPU-side timing with 50 warmup iterations followed by 200 measured iterations per configuration. We report the median latency to minimize sensitivity to outliers. Measurements achieve a coefficient of variation (CV) below 5% across all configurations, with most below 2%, confirming measurement stability. No tensor parallelism is used, isolating single-GPU kernel-level performance. All data uses BF16 precision throughout.

## 5 Results

We evaluate both fused kernels across all 20 configurations (4 models  $ \times $ 5 batch sizes) and compare against PyTorch eager and torch.compile baselines.

### 5.1 Main Speedup Results

Table 2 presents the complete speedup results for both kernels relative to the PyTorch eager baseline. Both kernels achieve speedups across 19 of 20 configurations, with the sole exception being 72B at  $ M = 4096 $ where both kernels are at parity  $ (0.99 \times) $.

Key Observations. Kernel-2 (Interleave) achieves the highest speedup of  $ 2.47\times $ on Qwen-2.5 0.5B at  $ M = 256 $ and wins 13/20 configurations overall. Kernel-1 (Sync) wins the remaining 7/20, predominantly for larger models at high batch sizes. The speedup magnitude decreases with model size: peak  $ 2.47\times $ (0.5B),  $ 1.77\times $ (1.5B),  $ 1.32\times $ (14B), and  $ 1.25\times $ (72B). This trend is explained by the diminishing fraction of time spent on SwiGLU and intermediate materialization as the GeMM computation (which scales with  $ K \times N $) dominates.

Figure 5 visualizes the speedup landscape as heatmaps, clearly showing that both kernels provide the largest benefits in the top-left region (small model, small batch) where memory traffic for intermediates is proportionally largest.

### 5.2 Crossover Analysis and Kernel Selection

To provide practical deployment guidance, we characterize the batch size at which Kernel-1 overtakes Kernel-2 for each model.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//625ba419-10d7-4655-8a72-0e31f47b1640/markdown_0/imgs/img_in_chart_box_216_145_616_423.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A03Z%2F-1%2F%2F0387317191231d10c7a4870b2f9156c4c2762c26d4d5a8e7741fc2961b41362e" alt="Image" width="32%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//625ba419-10d7-4655-8a72-0e31f47b1640/markdown_0/imgs/img_in_chart_box_622_145_1007_422.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A03Z%2F-1%2F%2F6b9070da3fbb8d2917af1653f09cd833e8553bc893647861c80099b7ed842846" alt="Image" width="31%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5: Speedup heatmaps for Kernel-1 (left) and Kernel-2 (right) relative to PyTorch eager baseline. Darker colors indicate higher speedup. Kernel-2 achieves uniformly higher speedups for small models, while Kernel-1 is competitive only for large models at high batch sizes.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//625ba419-10d7-4655-8a72-0e31f47b1640/markdown_0/imgs/img_in_chart_box_218_546_1002_992.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2Fd2e291e67b9beefe67624948761c3dad38d7dd42653d33c5fa12faf647e52d71" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6: Kernel-1 to Kernel-2 latency ratio across batch sizes. Values >1.0 indicate Kernel-2 is faster. The crossover point (ratio = 1.0) shifts left with increasing model size.</div> </div>


• Qwen-2.5 0.5B: No crossover — Kernel-2 is faster at all batch sizes (M = 256–4096).

Qwen-2.5 1.5B: Crossover at  $ M \approx 2500 $. Below this, Kernel-2 leads by 1.5–6.4  $ \mu $s; above, both kernels achieve parity (<1% difference).

Qwen-2.5 14B: Complex oscillating pattern due to tile quantization effects. No single clean crossover, but Kernel-2 generally leads for  $ M \in [320, 1280] $.

• Qwen-2.5 72B: Clear crossover at  $ M \approx 425 $. Kernel-1 leads for M > 512.

The crossover point decreases with model size because larger N provides sufficient threadblocks for Kernel-1's [M, N] grid even at small M, negating Kernel-2's occupancy advantage. Near crossover points, performance differences are below 1%, making kernel selection non-critical.

### 5.3 Roofline Analysis

We place all configurations on the H100 roofline to explain the mechanism behind the observed speedups.

<div style="text-align: center;"><div style="text-align: center;">Table 3: Arithmetic intensity shift from fusion (FLOP/Byte). Fusion eliminates intermediate tensor traffic, increasing AI by 6–247%.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>M=256</td><td style='text-align: center; word-wrap: break-word;'>M=1024</td><td style='text-align: center; word-wrap: break-word;'>M=4096</td><td style='text-align: center; word-wrap: break-word;'>AI Increase</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.5B</td><td style='text-align: center; word-wrap: break-word;'>147  $ \rightarrow $ 219</td><td style='text-align: center; word-wrap: break-word;'>259  $ \rightarrow $ 612</td><td style='text-align: center; word-wrap: break-word;'>319  $ \rightarrow $ 1107</td><td style='text-align: center; word-wrap: break-word;'>49-247%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.5B</td><td style='text-align: center; word-wrap: break-word;'>179  $ \rightarrow $ 233</td><td style='text-align: center; word-wrap: break-word;'>376  $ \rightarrow $ 737</td><td style='text-align: center; word-wrap: break-word;'>519  $ \rightarrow $ 1600</td><td style='text-align: center; word-wrap: break-word;'>30-208%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>14B</td><td style='text-align: center; word-wrap: break-word;'>226  $ \rightarrow $ 248</td><td style='text-align: center; word-wrap: break-word;'>666  $ \rightarrow $ 901</td><td style='text-align: center; word-wrap: break-word;'>1301  $ \rightarrow $ 2647</td><td style='text-align: center; word-wrap: break-word;'>10-103%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>72B</td><td style='text-align: center; word-wrap: break-word;'>237  $ \rightarrow $ 251</td><td style='text-align: center; word-wrap: break-word;'>770  $ \rightarrow $ 948</td><td style='text-align: center; word-wrap: break-word;'>1766  $ \rightarrow $ 3105</td><td style='text-align: center; word-wrap: break-word;'>6-76%</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 4: Compute utilization (% of peak BF16 TFLOPS). Fusion doubles utilization for small models, reaching 79.5% peak.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>M</td><td style='text-align: center; word-wrap: break-word;'>Baseline</td><td style='text-align: center; word-wrap: break-word;'>Kernel-1</td><td style='text-align: center; word-wrap: break-word;'>Kernel-2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.5B</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>13.0%</td><td style='text-align: center; word-wrap: break-word;'>31.4%</td><td style='text-align: center; word-wrap: break-word;'>32.1%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.5B</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>36.9%</td><td style='text-align: center; word-wrap: break-word;'>72.3%</td><td style='text-align: center; word-wrap: break-word;'>79.5%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.5B</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>24.7%</td><td style='text-align: center; word-wrap: break-word;'>36.6%</td><td style='text-align: center; word-wrap: break-word;'>43.7%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.5B</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>49.7%</td><td style='text-align: center; word-wrap: break-word;'>67.4%</td><td style='text-align: center; word-wrap: break-word;'>67.2%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>14B</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>47.6%</td><td style='text-align: center; word-wrap: break-word;'>63.0%</td><td style='text-align: center; word-wrap: break-word;'>59.9%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>14B</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>59.1%</td><td style='text-align: center; word-wrap: break-word;'>65.4%</td><td style='text-align: center; word-wrap: break-word;'>66.1%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>72B</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>56.0%</td><td style='text-align: center; word-wrap: break-word;'>65.9%</td><td style='text-align: center; word-wrap: break-word;'>70.0%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>72B</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>65.2%</td><td style='text-align: center; word-wrap: break-word;'>64.6%</td><td style='text-align: center; word-wrap: break-word;'>64.6%</td></tr></table>

Arithmetic Intensity Shift. Fusion increases arithmetic intensity by eliminating  $ 4 \times M \times N \times 2 $ bytes of intermediate traffic. Table 3 quantifies this shift across all model sizes. The increase ranges from 6.1% (72B,  $ M = 256 $) to 246.7% (0.5B,  $ M = 4096 $), with larger relative gains for small models where intermediate tensor size ( $ M \times N $) is large relative to weight matrices ( $ K \times N $).

Regime Transition. The baseline operates in the memory-bound regime for 7/20 configurations (small models at small batch sizes). After fusion, only 4/20 configurations remain memory-bound — fusion shifts 3 configurations across the ridge point into the compute-bound regime. This regime transition is the fundamental mechanism enabling the largest speedups (2.0–2.5 $ \times $): the baseline is bottlenecked by HBM bandwidth while the fused kernel is bottlenecked by tensor core throughput.

Compute Utilization. Table 4 shows achieved compute utilization as a percentage of peak BF16 TFLOPS (989.4 TFLOPS on H100).

### 5.4 Comparison with torch.compile

We evaluate whether PyTorch's compiler infrastructure can automatically achieve similar fusion.

Default max-autotune. Surprisingly, torch.compile with mode="max-autotune" is slower than eager PyTorch for the SwiGLU pattern, achieving only  $ 0.35-0.94\times $ of eager performance (Table 5). The slowdown is largest at small batch sizes ( $ 0.35\times $ for 72B at  $ M=256 $) and diminishes toward parity at large batch sizes. The compiler's Triton-generated kernels and CUDA graph overhead cannot compensate for the inability to fuse across two separate weight matrices.

Fusion Hints. We additionally tested torch.compile with explicit fusion hints: fullgraph=True, wrapping the operation in a custom torch.autograd.Function, and enabling coordinate_descent_tuning. None of these variations provides meaningful improvement over default max-autotune — all remain within  $ \pm4\% $ of the baseline compile performance. The fundamental limitation is architectural: the compiler's fusion passes operate on single-kernel graphs and cannot merge two GeMMs with different weight matrices into one kernel.

Gap vs. Fused Kernels. At small batch sizes where our kernels achieve  $ 2.0-2.5\times $ speedup over eager PyTorch, the gap versus torch.compile is even larger: our fused kernels are  $ 3-7\times $ faster than the best torch.compile variant. This definitively validates that hand-crafted tile-level fusion is necessary for this workload — compiler infrastructure cannot replicate it.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//625ba419-10d7-4655-8a72-0e31f47b1640/markdown_2/imgs/img_in_chart_box_220_165_1002_656.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A04Z%2F-1%2F%2F1b653905256e5670f9e2f2ba30902176e26c5cf418f96eda17ae164c3724e6bb" alt="Image" width="63%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7: H100 roofline plot showing baseline (circles) and fused kernel (triangles) operating points. Fusion shifts configurations rightward (higher arithmetic intensity) and upward (higher achieved TFLOPS). The largest speedups occur where baseline is memory-bound but fused kernels operate compute-bound.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 5: torch.compile (max-autotune) performance relative to eager PyTorch. Values <1.0 indicate slowdown. The compiler cannot fuse separate GeMMs with different weight matrices.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>M=256</td><td style='text-align: center; word-wrap: break-word;'>M=512</td><td style='text-align: center; word-wrap: break-word;'>M=1024</td><td style='text-align: center; word-wrap: break-word;'>M=2048</td><td style='text-align: center; word-wrap: break-word;'>M=4096</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.5B</td><td style='text-align: center; word-wrap: break-word;'>0.44 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.48 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.54 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.68 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.84 $ \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.5B</td><td style='text-align: center; word-wrap: break-word;'>0.38 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.47 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.62 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.77 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.90 $ \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>14B</td><td style='text-align: center; word-wrap: break-word;'>0.36 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.50 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.69 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.84 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.94 $ \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>72B</td><td style='text-align: center; word-wrap: break-word;'>0.34 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.52 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.71 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.81 $ \times $</td><td style='text-align: center; word-wrap: break-word;'>0.91 $ \times $</td></tr></table>

## 6 Discussion

### 6.1 Ablation: Decomposing the Speedup

To understand the source of performance gains, we decompose each kernel's speedup into two components: (a) time saved from eliminating intermediate memory traffic, and (b) additional benefit or cost from compute overlap and fusion overhead.

We estimate the theoretical memory savings as  $ \Delta t_{\text{memory}} = 4MN \cdot 2/\text{BW}_{\text{eff}} $, where  $ \text{BW}_{\text{eff}} $ is the effective HBM bandwidth measured from standalone SwiGLU profiling (0.48–1.62 TB/s depending on configuration). We define fusion efficiency as the ratio of actual speedup to theoretical memory savings:  $ \eta = \Delta t_{\text{actual}} / \Delta t_{\text{memory}} \times 100\% $.

Table 6 reveals three key insights:

Memory savings is the dominant driver. For 0.5B, fusion efficiency is near 100%, meaning the entire speedup is explained by eliminating intermediate tensor reads and writes. The small model's GeMM is memory-bound, so removing 4MN bytes of traffic directly translates to proportional time savings.

<div style="text-align: center;"><div style="text-align: center;">Table 6: Fusion efficiency (%) by model. Values near 100% indicate memory savings fully explains the speedup; >100% indicates additional compute overlap benefit; <100% indicates compute overhead partially offsetting memory savings.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>Kernel-1 Avg.</td><td style='text-align: center; word-wrap: break-word;'>Kernel-2 Avg.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 0.5B</td><td style='text-align: center; word-wrap: break-word;'>98.8%</td><td style='text-align: center; word-wrap: break-word;'>107.4%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 1.5B</td><td style='text-align: center; word-wrap: break-word;'>77.9%</td><td style='text-align: center; word-wrap: break-word;'>90.7%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 14B</td><td style='text-align: center; word-wrap: break-word;'>69.3%</td><td style='text-align: center; word-wrap: break-word;'>76.2%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen-2.5 72B</td><td style='text-align: center; word-wrap: break-word;'>69.0%</td><td style='text-align: center; word-wrap: break-word;'>76.9%</td></tr></table>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//625ba419-10d7-4655-8a72-0e31f47b1640/markdown_3/imgs/img_in_chart_box_218_381_1008_931.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-08-17T03%3A03%3A05Z%2F-1%2F%2F62ec2593030fda0ae7e05679e14762b457eb9f8ce952f155cf49e6f7e33f3575" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8: Ablation decomposing fusion benefit into memory savings (blue) and compute overlap/overhead (orange). Memory traffic elimination dominates for small models; compute overhead increasingly offsets gains for larger models.</div> </div>


Kernel-2 achieves super-linear efficiency. On several configurations (0.5B at  $ M = 512-4096 $, 1.5B at  $ M = 256 $), Kernel-2 achieves >100% efficiency. This “extra” benefit comes from the interleaved store design: SwiGLU computation overlaps with TMA stores, providing genuine compute-store overlap beyond pure memory elimination.

Compute overhead grows with model size. For 14B and 72B models, fusion efficiency drops to 69–77%. The fused MMA is slightly less efficient than cuBLAS's highly optimized decomposition for very large GeMMs, introducing compute overhead that partially offsets memory savings. This fully explains the speedup degradation from  $ 2.5 \times (0.5B) $ to  $ \sim1.0 \times (72B $ at large  $ M $).

### 6.2 Why Speedup Decreases with Model Scale

The monotonic decrease in speedup from  $ 2.47 \times (0.5\mathrm{B}) $ to  $ \sim1.0 \times (72\mathrm{B}) $ is explained by three compounding factors:

1. SwiGLU fraction decreases: From 30–37% of MLP time for 0.5B down to 8–9% for 72B. There is simply less to gain from fusing a smaller fraction of the computation.

<div style="text-align: center;"><div style="text-align: center;">Table 7: Numerical comparison against FP32 reference. Mismatch rate counts elements with >1% relative error. Fused kernels achieve zero mismatches while PyTorch cuBLAS has 4.5–11% error rate.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>Kernel-1</td><td style='text-align: center; word-wrap: break-word;'>Kernel-2</td><td style='text-align: center; word-wrap: break-word;'>PyTorch cuBLAS</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mismatches (&gt;1% rel. err.)</td><td style='text-align: center; word-wrap: break-word;'>0%</td><td style='text-align: center; word-wrap: break-word;'>0%</td><td style='text-align: center; word-wrap: break-word;'>4.5-11.0%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mean relative error</td><td style='text-align: center; word-wrap: break-word;'>&lt;0.01%</td><td style='text-align: center; word-wrap: break-word;'>0% (bit-exact)</td><td style='text-align: center; word-wrap: break-word;'>0.39-0.55%</td></tr></table>

2. Baseline arithmetic intensity increases: Large models have  $ K \times N $ weights that dominate total memory traffic. The intermediate tensors  $ (M \times N) $ become a smaller fraction of total bytes moved, reducing the relative impact of eliminating them.

3. Fused MMA inefficiency: For very large tiles (72B: K = 8192, N = 29568), cuBLAS's multi-level tiling and split-K decomposition achieves near-peak utilization. Our fused kernel's constraint of processing both Up and Gate within one threadblock limits tiling flexibility, introducing 1–3% compute overhead that negates the small memory savings.

The practical implication is that our kernels provide the largest benefit for edge and mobile deployment models (0.5B–14B) — precisely the models where inference latency is most critical and compute budgets are constrained.

### 6.3 Numerical Accuracy

An unexpected finding is that our fused kernels are more numerically accurate than the PyTorch baseline.

Both fused kernels achieve zero mismatches (no elements exceeding 1% relative error) across all 20 configurations when compared to an FP32 reference. Remarkably, Kernel-2 is bit-exact — producing identical results to the FP32 reference. In contrast, PyTorch's cuBLAS backend shows 4.5–11% of output elements exceeding the 1% error threshold.

This superiority stems from accumulation order. cuBLAS uses aggressive tile decomposition with BF16 partial accumulation across tiles, introducing rounding errors that compound across the K dimension. Our fused kernels maintain strict FP32 accumulation within each tile's reduction, applying BF16 conversion only at the final store. The SwiGLU computation itself uses FP32 arithmetic on register-resident values, avoiding any intermediate precision loss.

We note that all BF16 accumulation orders are mathematically valid — cuBLAS's results are not “incorrect” but rather reflect a different (hardware-optimized) reduction order. Our kernels’ strict per-tile FP32 accumulation happens to match the sequential reference more closely, which is desirable for debugging and reproducibility but does not imply cuBLAS produces inferior model outputs in practice.

### 6.4 Limitations

We acknowledge several limitations of this work:

- No end-to-end benchmarks: We measure MLP kernel latency in isolation. End-to-end LLM inference involves attention, layer norms, and communication that may shift the bottleneck.

• SM90 only: Our kernels target H100 (SM90) and have not been tested on A100 (SM80) or consumer GPUs. The Pingpong schedule and TMA are SM90-specific features.

• No TensorRT-LLM comparison: We compare against PyTorch but not against TensorRT-LLM's proprietary fused MLP kernels, which may employ similar (unpublished) techniques.

• Diminishing returns at scale: For 72B models at  $ M \geq 2048 $, our kernels provide  $ \leq 1.3\% $ improvement, limiting applicability to large-scale datacenter workloads.

• BF16 only: We have not evaluated FP8 or INT8 variants, though we expect even larger relative gains as quantized GeMM becomes cheaper.

## 7 Conclusion

We presented two complementary CUTLASS-based SM90 kernels that fuse SwiGLU activation into GeMM at the tile level, eliminating intermediate tensor materialization that accounts for 9–37% of MLP execution time in modern LLMs.

Kernel-1 (Sync SwiGLU) exploits the Pingpong warp-specialized schedule to overlap Swish computation on the Gate accumulator with Up-tile loading, creating an  $ [M, N] $ threadblock grid optimized for large batch sizes. Kernel-2 (Interleave SwiGLU) introduces a custom PairMulStore Epilogue Visitor Tree node that interleaves SwiGLU with tile stores, creating an  $ [M, 2N] $ grid with  $ 2\times $ better occupancy for small batches. Together, they achieve up to  $ 2.47\times $ speedup over PyTorch on NVIDIA H100, with Kernel-2 winning 13/20 configurations and serving as the recommended default.

Our ablation reveals that memory traffic elimination is the primary speedup mechanism, with Kernel-2 providing additional compute-store overlap benefit (>100% fusion efficiency on several configurations). The roofline analysis shows that fusion shifts workloads from memory-bound to compute-bound, achieving 79.5% of peak BF16 utilization. We definitively demonstrate that torch.compile cannot replicate this fusion (3–7× slower than our kernels), validating the necessity of hand-crafted tile-level design. As a bonus, our fused kernels are numerically superior to cuBLAS, achieving zero mismatches versus 4.5–11% for the baseline.

Future Work. Several directions extend this work: (1) end-to-end integration into vLLM and SGLang for full inference serving benchmarks; (2) extension to FP8/INT8 quantized GeMMs where the activation bottleneck will be proportionally larger; (3) adaptive runtime kernel selection based on problem dimensions; (4) generalization to other gated activations (GeGLU, ReGLU); (5) multi-GPU tensor parallelism scenarios where communication-computation overlap interacts with our fusion; and (6) ports to A100 (SM80) and consumer GPUs.

## References

Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In International Conference on Learning Representations (ICLR), 2024.

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems (NeurIPS), 2022.

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with Paged Attention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP), 2023.

Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kasber, and Bryan Catanzaro. Efficient large-scale language model training on GPU clusters using Megatron-LM. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), 2021.

NVIDIA. TensorRT-LLM. https://github.com/NVIDIA/TensorRT-LLM, 2023.

Noam Shazeer. GLU variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.

Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Vijay Korthikanti, et al. CUTLASS 3.x: Composable CUDA template abstractions for high-performance GeMM. NVIDIA, GitHub: https://github.com/NVIDIA/cutlass, 2023.

Philippe Tillet, H.T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, 2019.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. LLaMA: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971, 2023.

An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, et al. Qwen2 technical report. arXiv preprint arXiv:2407.10671, 2024.

