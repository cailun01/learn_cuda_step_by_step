#include "sgemv_utils.cuh"

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

__global__ void naive_sgemv_kernel(float* __restrict__ matd, float* __restrict__ vecd, float* __restrict__ resd, int M, int N) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < M) {
        float sum = 0.0f;
        for (int col = 0; col < N; col++) {
            sum += matd[row * N + col] * vecd[col];
        }
        resd[row] = sum;
    }
}

torch::Tensor naive_sgemv(torch::Tensor mat, torch::Tensor vec) {
    int M = mat.size(0);
    int N = mat.size(1);
    assert(mat.dim() == 2);
    assert(vec.dim() == 1);
    assert(mat.size(1) == vec.size(0));

    // assert mat on GPU
    assert(mat.device().type() == torch::kCUDA);
    // assert vec on GPU
    assert(vec.device().type() == torch::kCUDA);
    // create res tensor on GPU
    torch::Tensor res = torch::zeros({M}, mat.options());
    float *matd = mat.data_ptr<float>();
    float *vecd = vec.data_ptr<float>();
    float *resd = res.data_ptr<float>();

    // launch kernel
    dim3 block(M);
    dim3 grid((M + block.x - 1) / block.x);
    naive_sgemv_kernel<<<grid, block>>>(matd, vecd, resd, M, N);
    CUDA_CHECK(cudaGetLastError());
    return res;
}
