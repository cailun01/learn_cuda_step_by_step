> 🌏 [中文版](../zh/index.md)

# Modern GPU Programming For MLSys

Machine learning systems power many of today's AI workloads. As models grow and deployment
settings become more complex, end-to-end performance increasingly depends on a small number of
critical GPU kernels. Attention, LLM prefill and decode, low-precision block-scaled GEMM, fused MoE
layers, and other large fused kernels directly affect both training and serving speed.

Making these kernels fast requires more than a list of optimization tricks. Recent GPU
architectures introduce richer memory spaces, new data-movement mechanisms, and increasingly
specialized execution units. Using them effectively requires both a clear understanding of how the
hardware executes a program and practical knowledge of how a basic kernel evolves into a
high-performance implementation. This book develops both.

The book proceeds from hardware to programming model to complete kernels. It first introduces GPU
organization and execution, then presents the programming model used throughout the book, and
finally builds high-performance kernels step by step. The main target is NVIDIA Blackwell, and the
running examples are General Matrix-Matrix Multiplication (GEMM) and FlashAttention. Along the way,
the book develops the key ideas behind GPU optimization: data layout, asynchronous data movement,
and asynchronous coordination.

The material grows out of the [Machine Learning Systems](https://mlsyscourse.org/) course series at
Carnegie Mellon University. The examples use the **TIRx** Python DSL so that the ideas can be
studied, run, and verified in real kernels. TIRx keeps hardware-level choices explicit, making it
possible to reason about control flow, memory access, and synchronization while working with
runnable code.

This book is open source. Contributions, corrections, and examples are welcome through the
[GitHub repository](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys).

## How This Book Is Organized

- **Part I, Understanding the GPU.** This part introduces the overall organization of the GPU,
  general techniques for writing fast kernels, and key concepts such as data layout, asynchronous
  memory operations, and coordination. It builds the hardware intuition that the rest of the book
  relies on.
- **Part II, TIRx Overview.** This part introduces the key elements of TIRx, which serve as the
  foundation for the code examples throughout the book.
- **Part III, GEMM: Tiled to SOTA.** A complete guide to optimizing a tiled GEMM, built up through
  TMA pipelining, persistent scheduling, warp specialization, and 2-CTA clusters.
- **Part IV, Flash Attention 4.** A complete attention kernel built from the Part III techniques:
  two MMAs with softmax between them, online-softmax rescaling, causal masking, and GQA.
- **Appendices.** TIRx language reference, a reproducible GPU benchmarking and profiling workflow,
  compiler internals, and a guide to debugging asynchronous kernels.

**Part I, Understanding the GPU**

- [GPU Execution Model](chapter_background/index.md)
- [What Makes a Kernel Fast](chapter_performance/index.md)
- [Data Layout and Its Notation](chapter_data_layout/index.md)
- [The Evolution of Tensor Core Data Layouts](chapter_layout_generations/index.md)
- [Async Data Movement: TMA](chapter_tma/index.md)
- [Blackwell Tensor Core: `tcgen05.mma`](chapter_tensor_cores/index.md)
- [Tensor Memory (TMEM)](chapter_tmem/index.md)
- [Async Coordination: mbarrier](chapter_async_barriers/index.md)
- [Advanced Scheduling: Cluster Launch Control](chapter_clc/index.md)

**Part II, TIRx Overview**

- [Introduction to TIRx](chapter_intro_tirx/index.md)
- [TIRx Layout API](chapter_tirx_layout_api/index.md)

**Part III, GEMM: Tiled to SOTA**

- [Building a Tiled GEMM](chapter_gemm_basics/index.md)
- [Pipelining GEMM with TMA](chapter_gemm_async/index.md)
- [Scaling GEMM with Warp Specialization and Clusters](chapter_gemm_advanced/index.md)

**Part IV, Flash Attention 4**

- [Flash Attention 4](chapter_flash_attention/index.md)

**Appendices**

- [Overview](appendix/index.md)
- [TIRx Language Reference](tirx_guide/language_reference/index.md)
- [Measuring and Analyzing GPU Kernel Performance](appendix/benchmarking_gpu_kernels.md)
- [Compiler Internals](tirx_guide/arch/index.md)
- [Debugging Warp-Specialized Kernels](appendix/debugging_warp_specialized.md)
