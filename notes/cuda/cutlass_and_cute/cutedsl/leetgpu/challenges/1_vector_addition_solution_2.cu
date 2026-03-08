#include "solve.h"
#include <cuda_runtime.h>

__global__ void vector_add(const float* __restrict__ a,
                           const float* __restrict__ b,
                           float*       __restrict__ c,
                           int N)
{
    // 每个线程处理一组 4 元素
    int idx4   = blockIdx.x * blockDim.x + threadIdx.x;
    // 下一次要处理的组偏移
    int stride4 = blockDim.x * gridDim.x;

    // 共有多少组：完整组 + 最后一部分（如果有）
    int full4  = N / 4;
    int rem    = N - full4 * 4;
    int total4 = full4 + (rem ? 1 : 0);

    // Grid-stride loop：保证即便 blocksPerGrid 很小也能干完所有 work
    for (; idx4 < total4; idx4 += stride4) {
        // 向量化读
        auto A4 = reinterpret_cast<const float4*>(a);
        auto B4 = reinterpret_cast<const float4*>(b);
        float4 va = A4[idx4];
        float4 vb = B4[idx4];

        // 累加
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;

        // 写回：完整组直接写，否则逐分量写避免越界
        if (idx4 < full4) {
            reinterpret_cast<float4*>(c)[idx4] = vc;
        } else {
            int base = full4 * 4;
            float* cf = c + base;
            if (rem > 0) cf[0] = vc.x;
            if (rem > 1) cf[1] = vc.y;
            if (rem > 2) cf[2] = vc.z;
        }
    }
}

void solve(const float* A, const float* B, float* C, int N) {
    // 固定线程数
    int threadsPerBlock = 256;
    // 根据元素组数来算 grid 大小，不做任何上限
    int total4 = (N + 3) / 4;
    int blocksPerGrid = (total4 + threadsPerBlock - 1) / threadsPerBlock;

    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
