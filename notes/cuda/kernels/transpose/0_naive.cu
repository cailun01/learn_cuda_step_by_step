#include <cuda_runtime.h>
#include <stdio.h>
#include "cpu_transpose.h"

#define CEIL_DEV(a, b) (((a) + (b) - 1) / (b))

__global__ void mat_transpose_kernel_v0(const float* idata, float* odata, int M, int N) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y < M && x < N) {
        odata[x * M + y] = idata[y * N + x];
    }
}


void mat_transpose_v0(const float* idata, float* odata, int M, int N) {
    constexpr int BLOCK_SZ = 16;
    dim3 block(BLOCK_SZ, BLOCK_SZ);
    //  grid 和 block 的中维度设置与多维数组中的表示是相反的, 即 grid.x 应该对应 N 维度, grid.y 应该对应 M 维度。
    dim3 grid((N + BLOCK_SZ - 1) / BLOCK_SZ, (M + BLOCK_SZ - 1) / BLOCK_SZ);
    mat_transpose_kernel_v0<<<grid, block>>>(idata, odata, M, N);
}

int main() {
    int M = 1024;
    int N = 1024;
    float* idata = new float[M * N];
    float* odata = new float[N * M];
    float* cpu_odata = new float[N * M];
    // how to initialize the data by random values
    for (int i = 0; i < M * N; i++) {
        idata[i] = rand() / (float)RAND_MAX;
    }
    // copy host data to device
    float* d_idata;
    float* d_odata;
    cudaMalloc(&d_idata, M * N * sizeof(float));
    cudaMalloc(&d_odata, N * M * sizeof(float));
    cudaMemcpy(d_idata, idata, M * N * sizeof(float), cudaMemcpyHostToDevice);
    mat_transpose_v0(d_idata, d_odata, M, N);
    cudaMemcpy(odata, d_odata, N * M * sizeof(float), cudaMemcpyDeviceToHost);
    // verify the result
    cpu_transpose(idata, cpu_odata, M, N);
    for (int i = 0; i < M * N; i++) {
        if (odata[i] != cpu_odata[i]) {  
            printf("Error at %d\n", i);
        }
    }
    // free the memory
    cudaFree(d_idata);
    cudaFree(d_odata);
    delete[] idata;
    delete[] odata;
    return 0;
}

// how to run the code?
// nvcc -o transpose_v0 0_naive.cu -std=c++11 -arch=sm_60
// ./transpose_v0