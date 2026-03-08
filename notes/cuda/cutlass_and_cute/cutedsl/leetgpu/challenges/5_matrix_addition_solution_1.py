import cutlass
import cutlass.cute as cute

@cute.kernel
def matrix_addition_kernel(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor, N: cute.Uint32):
    bidx, _, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    bdim, _, _ = cute.arch.block_dim()

    idx = tidx + bdim * bidx
    row = idx // N
    col = idx % N
    total = N * N
    if idx < total:
        C[row, col] = A[row, col] + B[row, col]



# A, B, C are tensors on the GPU
@cute.jit
def solve(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor, N: cute.Uint32):
    kernel = matrix_addition_kernel(A, B, C, N)
    kernel.launch(
        grid=((N * N + 255) // 256, 1, 1),
        block=(256, 1, 1)
    )

