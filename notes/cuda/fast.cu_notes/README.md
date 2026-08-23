# fast.cu 源码笔记

本目录是对 [fast.cu](https://github.com/pranjalssh/fast.cu) 的阅读笔记，对应本地源码仓库：

| 项 | 值 |
| --- | --- |
| 本地路径 | `/home/cailun/codes/cuda_codes/fast.cu` |
| git remote (`origin`) | `https://github.com/pranjalssh/fast.cu` |
| 记录时 HEAD | `0db07bd`（`Merge pull request #1 from ademeure/kernel12`） |

主对照博客：[Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)  
OCR 原文：[`markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`](../../../markdowns/blog/Outperforming%20cuBLAS%20on%20H100_%20a%20Worklog.pdf_by_PaddleOCR-VL-1.6.md)

## 笔记入口

逐步走读笔记在 [`docs/`](docs/)：

| 文件 | 对应源码 |
| --- | --- |
| [kernel2_README.md](docs/kernel2_README.md) | `examples/matmul/matmul_2.cuh`（Kernel 2 总入口；含[开发者拼装示范](docs/kernel2_developer_path.md)） |
| [kernel3_larger_tiles.md](docs/kernel3_larger_tiles.md) | `examples/matmul/matmul_3.cuh`（走读；开发者拼装见 [kernel3_developer_path.md](docs/kernel3_developer_path.md)） |
| [kernel4_hiding_load_latency.md](docs/kernel4_hiding_load_latency.md) | `examples/matmul/matmul_4.cuh` |
| [kernel5_larger_tile_regs.md](docs/kernel5_larger_tile_regs.md) | `examples/matmul/matmul_5.cuh` |
| [kernel6_hiding_store_latency.md](docs/kernel6_hiding_store_latency.md) | `examples/matmul/matmul_6.cuh` |
| [kernel7_faster_barriers.md](docs/kernel7_faster_barriers.md) | `examples/matmul/matmul_7.cuh` |
| [kernel8_thread_block_clusters.md](docs/kernel8_thread_block_clusters.md) | `examples/matmul/matmul_8.cuh` |
| [kernel9_micro_optimizations.md](docs/kernel9_micro_optimizations.md) | `examples/matmul/matmul_9.cuh` |
| [kernel10_async_stores.md](docs/kernel10_async_stores.md) | `examples/matmul/matmul_10.cuh` |
| [kernel11_hilbert_curves.md](docs/kernel11_hilbert_curves.md) | `examples/matmul/matmul_11.cuh` |
| [kernel12_stmatrix_async_store.md](docs/kernel12_stmatrix_async_store.md) | `examples/matmul/matmul_12.cuh`（blog 无对应章；源码增量） |

建议与 `fast.cu` 组成多根工作区：源码用 `@fast.cu/...`，笔记写在本目录。
