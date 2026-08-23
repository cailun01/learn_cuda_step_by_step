# DeepGemm

与 fast.cu 优化对照：[deep_gemm_sm90_bf16_vs_fast_cu.md](deep_gemm_sm90_bf16_vs_fast_cu.md)

所用的 cute 或 cutlass 的 API，在其他代码库是否也用到了，是如何使用的，其他代码是否有讲解。


# API
## TmaDescriptor
https://research.colfax-intl.com/tutorial-hopper-tma/

## fence_barrier_init 
https://research.colfax-intl.com/tutorial-hopper-tma/

## fence_view_async_shared
https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/

## warpgroup_reg_dealloc
https://research.colfax-intl.com/cutlass-tutorial-design-of-a-gemm-kernel/

## prefetch_tma_descriptor
prefetch_tma_descriptor来源于include/cute/arch/copy_sm90_desc.hpp定义的prefetch_tma_descriptor函数。该函数调用了prefetch.tensormap指令，这篇文章（https://zhuanlan.zhihu.com/p/695589046）涉及了prefetch.tensormap指令。

## cluster_sync
cutlass/examples/cute/tutorial/wgmma_sm90.cu

## ClusterTransactionBarrier

cutlass/examples/cute/tutorial/wgmma_sm90.cu
cutlass/examples/63_hopper_gemm_with_weight_prefetch/pipeline/prefetch_pipeline_sm90.hpp

## ClusterBarrier
examples/63_hopper_gemm_with_weight_prefetch/pipeline/prefetch_pipeline_sm90.hpp


## __syncwarp

examples/63_hopper_gemm_with_weight_prefetch/kernel/sm90_gemm_tma_warpspecialized_with_prefetch.hpp
__syncwarp: media/docs/pipeline.md

## block_rank_in_cluster

cute::block_rank_in_cluster: https://research.colfax-intl.com/tutorial-hopper-tma/

## tma_store_arrive / tma_store_wait

tma_store_arrive / tma_store_wait : https://research.colfax-intl.com/tutorial-hopper-tma/
