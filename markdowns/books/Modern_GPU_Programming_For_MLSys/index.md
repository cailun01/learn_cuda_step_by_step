# Modern GPU Programming For MLSys

GPU 底层编程电子书（Blackwell / TIRx）的 Markdown 版本。正文从书籍源码转换，
与官方 Sphinx 站点一致；可交互的 demo 以链接形式保留在 `assets/` 下。

| 版本 | 页数 | 入口 |
| --- | --- | --- |
| 中文 | 29 | [zh/index.md](zh/index.md) |
| English | 27 | [en/index.md](en/index.md) |

## 章节速查

### Part I, Understanding the GPU

| 中文 | English |
| --- | --- |
| [GPU 执行模型](zh/chapter_background/index.md) | [GPU Execution Model](en/chapter_background/index.md) |
| [Kernel 性能从何而来](zh/chapter_performance/index.md) | [What Makes a Kernel Fast](en/chapter_performance/index.md) |
| [数据布局及其记号](zh/chapter_data_layout/index.md) | [Data Layout and Its Notation](en/chapter_data_layout/index.md) |
| [Tensor Core 数据布局的演进](zh/chapter_layout_generations/index.md) | [The Evolution of Tensor Core Data Layouts](en/chapter_layout_generations/index.md) |
| [异步数据搬运：TMA](zh/chapter_tma/index.md) | [Async Data Movement: TMA](en/chapter_tma/index.md) |
| [Blackwell Tensor Core：`tcgen05.mma`](zh/chapter_tensor_cores/index.md) | [Blackwell Tensor Core: `tcgen05.mma`](en/chapter_tensor_cores/index.md) |
| [Tensor Memory（TMEM）](zh/chapter_tmem/index.md) | [Tensor Memory (TMEM)](en/chapter_tmem/index.md) |
| [异步协作：mbarrier](zh/chapter_async_barriers/index.md) | [Async Coordination: mbarrier](en/chapter_async_barriers/index.md) |
| [进阶调度：Cluster Launch Control](zh/chapter_clc/index.md) | [Advanced Scheduling: Cluster Launch Control](en/chapter_clc/index.md) |

### Part II, TIRx Overview

| 中文 | English |
| --- | --- |
| [TIRx 入门](zh/chapter_intro_tirx/index.md) | [Introduction to TIRx](en/chapter_intro_tirx/index.md) |
| [TIRx Layout API](zh/chapter_tirx_layout_api/index.md) | [TIRx Layout API](en/chapter_tirx_layout_api/index.md) |

### Part III, GEMM: Tiled to SOTA

| 中文 | English |
| --- | --- |
| [构建 Tiled GEMM](zh/chapter_gemm_basics/index.md) | [Building a Tiled GEMM](en/chapter_gemm_basics/index.md) |
| [使用 TMA 为 GEMM 建立 Pipeline](zh/chapter_gemm_async/index.md) | [Pipelining GEMM with TMA](en/chapter_gemm_async/index.md) |
| [使用 Warp Specialization 和 Cluster 扩展 GEMM](zh/chapter_gemm_advanced/index.md) | [Scaling GEMM with Warp Specialization and Clusters](en/chapter_gemm_advanced/index.md) |

### Part IV, Flash Attention 4

| 中文 | English |
| --- | --- |
| [Flash Attention 4](zh/chapter_flash_attention/index.md) | [Flash Attention 4](en/chapter_flash_attention/index.md) |

### Appendices

| 中文 | English |
| --- | --- |
| [概览](zh/appendix/index.md) | [Overview](en/appendix/index.md) |
| [TIRx 语言参考](zh/tirx_guide/language_reference/index.md) | [TIRx Language Reference](en/tirx_guide/language_reference/index.md) |
| [GPU Kernel 性能测量与分析](zh/appendix/benchmarking_gpu_kernels.md) | [Measuring and Analyzing GPU Kernel Performance](en/appendix/benchmarking_gpu_kernels.md) |
| [编译器内部机制](zh/tirx_guide/arch/index.md) | [Compiler Internals](en/tirx_guide/arch/index.md) |
| [调试 Warp-Specialized Kernels](zh/appendix/debugging_warp_specialized.md) | [Debugging Warp-Specialized Kernels](en/appendix/debugging_warp_specialized.md) |

> 生成方式：`python _build/tools/md_export.py`（详见 README.md）。
