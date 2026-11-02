# 6. v6：epilogue 改走 TMA store

> 原文：[Epilogue Optimizations](../../../../markdowns/blog/Outperforming_cuBLAS_on_B200.md#epilogue-optimizations)
>
> 写回的分块和 TMA store，原文说明参考了 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/blob/9b680f428484625f4f35dc3617f134187c6bcd4a/deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh)。

[v5](5_v5_persistent.md) 已经让 epilogue 和下一块输出的 MMA 重叠，写回本身仍是 TMEM → 寄存器 → HBM，store 走 Load/Store Unit。v6 把这条通路改成经 smem 的 TMA store。平均比例 88.2% → 88.9%，只多 0.7 个点。

## 6.1 为什么写回要经过 smem

LSU 的吞吐有限，而且这种写往往对不齐，发不出去下一条 store 时线程就停。TMA store 是另一条数据通路，不占 LSU。TMA 不能从寄存器读，所以路径变成：

```text
TMEM → 寄存器 → smem → HBM
```

整块 `BM×BN` 都在 smem 里放一份，会占掉主循环的 K stage。原文改成按 chunk 做，并且 smem 上的 staging 也是双缓冲：TMA 把 buffer `n` 写往 HBM 时，epilogue warp 把 chunk `n+1` 写入 buffer `n+1`。

## 6.2 三步

**1. TMEM → 寄存器。** 这一 chunk 的 `tcgen05.ld` 先全部发出，再一次 `tcgen05_wait_ld()`。逐条 load 逐条等会把本可以并行的读串起来。最后一块 chunk 进了寄存器，这块 TMEM 就没有读者了，随即 `mbarrier_arrive_cluster(tmem_empty)`。v5 说的「读进寄存器就可以归还 TMEM」就是这一行：写回的后两步还没做完，consumer 已经可以往这块 TMEM 里累加下一块输出。

这一步之前，warp 0 会 `tma_store_wait<NUM_TMA_STORE_STAGES - 1>()`。允许还有一块 store 在飞，但再往前的那块 staging buffer 必须已经送完，才能复用。

**2. 寄存器 → smem。** FP32 两两打包成 bf16：

```cpp
packed_bf[i] = __float22bfloat162_rn({tmp[n][i * 2], tmp[n][i * 2 + 1]});
```

写入位置的列下标做了 `n ^ (row & 7)`。同一行上连续的 8 个 bf16 用一次 `int4` 写出去（16 字节）。异或是为了让相邻行写到不同的 smem bank，避免 epilogue 自己在 smem 里 bank conflict。写完 `__syncwarp()`，再 `tma_store_fence()`，然后 `barrier_sync` 等整个 epilogue warpgroup：TMA 发出时，这组 warp 的 smem 写入都要已经可见。

**3. smem → HBM。** 每个 warpgroup 仍只由一个线程发 TMA。原文把这条指令叫成 “TMA load”，方向是 store：

```cpp
tma_2d_smem2gmem(src, &C_tmap, block_col * BN + chunk * STORE_N, block_row * BM);
tma_store_commit();
store_stage ^= 1;
```

## 6.3 v6 只多了 0.7 个点

| 边长 | v5 | v6 |
|---:|---:|---:|
| 2048 | 762.6 / 90.9% | 762.6 / 90.9% |
| 4096 | 1473.3 / 96.9% | 1490.8 / 98.0% |
| 8192 | 1353.9 / 87.3% | 1362.7 / 87.9% |
| 16384 | 1106.1 / 77.6% | 1121.6 / 78.7% |

2048 仍然不变。4096 从 96.9% 到 98.0%，8192 只多 9 TFLOPS。主循环已经和 epilogue 重叠之后，LSU 不再占主要时间，换一条写回通路只能再拿到剩下的一小部分。16384 的 78.7% 说明：写回优化完，这个尺寸还差 cuBLAS 大约两成。[v7](7_v7_hilbert.md) 的 Nsight Compute 把这剩下的差距对应到 L2。
