# 学习版 `sm90_bf16_gemm`

把 DeepGEMM 的 `sm90_bf16_gemm.cuh` **钉死**成笔记 §3 那一组数，去掉 JIT / grouped / cluster，Host 用 `nvcc` 直接编、直接跑。

对照：[08-sm90-bf16-gemm-flow.md](../kernels/08-sm90-bf16-gemm-flow.md)  
原 kernel：`DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh`

## 钉死的数

| 量 | 值 |
|----|----|
| 类型 | Normal，A/B 都是 K-major：`D[m,n] = Σ_k A[m,k] * B[n,k]` |
| tile | `BM=64, BN=128, BK=64` |
| 线程 | math 128 + TMA 128 = 256 |
| stage | 4（不 merge） |
| cluster / 累加 | 无 |
| 默认题 | `M=N=256, K=512` → 8 个 k-block，绕 4 格两圈 |
| WGMMA | `MMA_64x128x16` SS，每线程 `accum[64]` |

## 相对原版砍了什么

- Host JIT / 启发式搜参 → 常量写在 `kernel.cuh` 顶部
- grouped / batched / MN-major / `C` reduce-add
- cluster multicast、`kDoMergeStages`
- Scheduler 的 8/16 L2 swizzle → 线性 `tile = iter * gridDim.x + blockIdx.x`
- `BLOCK_M > 64` 的双 math warpgroup

TMA / WGMMA / STSM / `full`/`empty` 的 PTX 抽在 `kernel.cuh` 前半，不再 `#include` cutlass。

## 编译与运行

需要 **CUDA 12+** 和 **Hopper GPU（sm_90a）**。

```bash
cd notes/cuda/deepgemm/notes/source_code/learn_sm90_bf16_gemm
make
./sm90_bf16_gemm_learn              # 默认 256 256 512
./sm90_bf16_gemm_learn 256 256 512
```

## 文件

| 文件 | 内容 |
|------|------|
| `kernel.cuh` | PTX 原语 + 设备侧控制流 + Host `make_tma_a/b/d` |
| `main.cu` | 分配、发射、CPU FP32 对拍 |
