import cutlass
import cutlass.cute as cute


@cute.kernel
def transpose_kernel(input: cute.Tensor, output: cute.Tensor, rows: cute.Int32, cols: cute.Int32) -> None:
    tx, ty, _ = cute.arch.thread_idx()
    dx, dy, _ = cute.arch.block_dim()
    bx, by, _ = cute.arch.block_idx()
    row = ty + dy * by
    col = tx + dx * bx

    if row < rows and col < cols:
        output[col, row] = input[row, col]


@cute.jit
def solve(input: cute.Tensor, output: cute.Tensor, rows: cute.Int32, cols: cute.Int32):
    block_size = 32

    grid_size = (cute.ceil_div(cols, block_size), cute.ceil_div(rows, block_size), 1)
    block_sizes = (block_size, block_size, 1)
    transpose_kernel(input, output, rows, cols).launch(
        grid=grid_size,
        block=block_sizes
    )


if __name__ == "__main__":
    import torch
    from cutlass.cute.runtime import from_dlpack

    rows = 1024
    cols = 1024

    # 初始化数据
    input_tensor = torch.randn((rows, cols), dtype=torch.float32, device="cuda")
    output_tensor = torch.zeros((cols, rows), dtype=torch.float32, device="cuda")

    # 转换为 cute tensor
    input_cute = from_dlpack(input_tensor)
    output_cute = from_dlpack(output_tensor)

    # 运行 solve
    solve(input_cute, output_cute, rows, cols)

    # 验证
    expected = input_tensor.T
    assert torch.allclose(output_tensor, expected), "测试失败: 结果不匹配"
    print("测试通过!")
