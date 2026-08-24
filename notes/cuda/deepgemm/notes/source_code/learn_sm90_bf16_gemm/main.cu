// 学习版 Host：分配 A/B/D、编 TMA、发射 persistent CTA、CPU 对拍。
// 默认题面与笔记 §3 相同：M=N=256, K=512（8 个 k-block，绕 4 格 stage 两圈）。
//
// 布局（NT / 两边都是 K-major）：
//   A[M, K]  K 连续    B[N, K]  K 连续    D[M, N]  N 连续
//   D[m, n] = sum_k A[m, k] * B[n, k]
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "kernel.cuh"

#define LEARN_CUDA_CHECK(expr)                                                          \
    do {                                                                                \
        cudaError_t err_ = (expr);                                                      \
        if (err_ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d (%s)\n",                       \
                         cudaGetErrorString(err_), __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

int main(int argc, char** argv) {
    int M = 256, N = 256, K = 512;
    if (argc == 4) {
        M = std::atoi(argv[1]);
        N = std::atoi(argv[2]);
        K = std::atoi(argv[3]);
    } else if (argc != 1) {
        std::fprintf(stderr, "用法: %s [M N K]\n  默认 256 256 512；要求 M%%64==0, N%%128==0, K%%64==0\n",
                     argv[0]);
        return 1;
    }
    if (M <= 0 || N <= 0 || K <= 0 ||
        M % static_cast<int>(learn_sm90_bf16::BLOCK_M) ||
        N % static_cast<int>(learn_sm90_bf16::BLOCK_N) ||
        K % static_cast<int>(learn_sm90_bf16::BLOCK_K)) {
        std::fprintf(stderr, "尺寸必须整除 tile：M%%%u, N%%%u, K%%%u\n",
                     learn_sm90_bf16::BLOCK_M, learn_sm90_bf16::BLOCK_N, learn_sm90_bf16::BLOCK_K);
        return 1;
    }

    LEARN_CU_CHECK(cuInit(0));

    int device = 0;
    LEARN_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    LEARN_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU: %s  sm_%d%d  SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 9) {
        std::fprintf(stderr, "需要 Hopper (sm_90a) 才能跑 WGMMA/TMA。\n");
        return 1;
    }

    const size_t nA = static_cast<size_t>(M) * K;
    const size_t nB = static_cast<size_t>(N) * K;
    const size_t nD = static_cast<size_t>(M) * N;

    std::vector<__nv_bfloat16> hA(nA), hB(nB), hD(nD, __float2bfloat16(0.f));
    for (size_t i = 0; i < nA; ++i)
        hA[i] = __float2bfloat16(static_cast<float>((static_cast<int>(i % 17) - 8) / 8.0f));
    for (size_t i = 0; i < nB; ++i)
        hB[i] = __float2bfloat16(static_cast<float>((static_cast<int>(i % 13) - 6) / 8.0f));

    __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dD = nullptr;
    LEARN_CUDA_CHECK(cudaMalloc(&dA, nA * sizeof(__nv_bfloat16)));
    LEARN_CUDA_CHECK(cudaMalloc(&dB, nB * sizeof(__nv_bfloat16)));
    LEARN_CUDA_CHECK(cudaMalloc(&dD, nD * sizeof(__nv_bfloat16)));
    LEARN_CUDA_CHECK(cudaMemcpy(dA, hA.data(), nA * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    LEARN_CUDA_CHECK(cudaMemcpy(dB, hB.data(), nB * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    LEARN_CUDA_CHECK(cudaMemset(dD, 0, nD * sizeof(__nv_bfloat16)));

    const CUtensorMap tensor_map_a = learn_sm90_bf16::make_tma_a(dA, M, K);
    const CUtensorMap tensor_map_b = learn_sm90_bf16::make_tma_b(dB, N, K);
    const CUtensorMap tensor_map_d = learn_sm90_bf16::make_tma_d(dD, M, N);

    const uint32_t smem = learn_sm90_bf16::smem_bytes();
    auto* kernel = learn_sm90_bf16::sm90_bf16_gemm_learn;
    LEARN_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));

    // 原版 grid = num_sms；scheduler 用 gridDim.x，所以这里同样按 SM 数发射
    const int grid = prop.multiProcessorCount;
    const int block = static_cast<int>(learn_sm90_bf16::kNumThreads);
    std::printf("launch grid=%d block=%d smem=%.1f KB  problem %d x %d x %d\n",
                grid, block, smem / 1024.0, M, N, K);

    kernel<<<grid, block, smem>>>(
        static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
        tensor_map_a, tensor_map_b, tensor_map_d);
    LEARN_CUDA_CHECK(cudaDeviceSynchronize());

    LEARN_CUDA_CHECK(cudaMemcpy(hD.data(), dD, nD * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // CPU：FP32 累加，再转回 BF16 比误差
    double max_abs = 0.0, max_rel = 0.0;
    int mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k)
                acc += __bfloat162float(hA[m * K + k]) * __bfloat162float(hB[n * K + k]);
            const float got = __bfloat162float(hD[m * N + n]);
            const float ref = __bfloat162float(__float2bfloat16(acc));
            const double abs_e = std::fabs(got - ref);
            const double rel_e = abs_e / (std::fabs(ref) + 1e-3);
            max_abs = std::max(max_abs, abs_e);
            max_rel = std::max(max_rel, rel_e);
            if (abs_e > 0.15 && rel_e > 0.05)
                ++mismatches;
        }
    }
    std::printf("check: max_abs=%.5f  max_rel=%.5f  mismatches=%d\n",
                max_abs, max_rel, mismatches);

    LEARN_CUDA_CHECK(cudaFree(dA));
    LEARN_CUDA_CHECK(cudaFree(dB));
    LEARN_CUDA_CHECK(cudaFree(dD));

    if (mismatches > 0) {
        std::fprintf(stderr, "FAILED\n");
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
