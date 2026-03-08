import cutlass
import cutlass.cute as cute

# A, B, C are tensors on the GPU
@cute.jit
def solve(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor, N: cute.Uint32):
    number_threads = 128

    kernel = add(A, B, C, N)
    kernel.launch(grid=((N + number_threads - 1) // number_threads, 1, 1), block=(number_threads, 1, 1))


@cute.kernel 
def add(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, N: cute.Uint32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()

    thread_idx = tidx + bidx * bdim
    if thread_idx < N:
        gC[thread_idx] = gA[thread_idx] + gB[thread_idx]


# INSERT_YOUR_CODE
# 测试用例：测试solve函数，直接用torch.Tensor，不用numpy
if __name__ == "__main__":
    import torch

    N = 256
    A = torch.arange(N, dtype=torch.float32, device="cuda")
    B = torch.arange(N, 0, -1, dtype=torch.float32, device="cuda")
    C = torch.zeros(N, dtype=torch.float32, device="cuda")

    from cutlass.cute.runtime import from_dlpack

    A_cute = from_dlpack(A)
    B_cute = from_dlpack(B)
    C_cute = from_dlpack(C)

    solve(A_cute, B_cute, C_cute, N)

    # C_result = C_cute.torch()

    expected = A + B
    assert torch.allclose(C, expected), f"测试失败, 得到: {C}, 期望: {expected}"
    print("solve函数测试通过 !")

