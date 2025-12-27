import cutlass
import cutlass.cute as cute

"""
# Vector Addition
Easy
Implement a program that performs element-wise addition of two vectors containing 32-bit floating point numbers on a GPU. The program should take two input vectors of equal length and produce a single output vector containing their sum.

## Implementation Requirements
External libraries are not permitted
The solve function signature must remain unchanged
The final result must be stored in vector C

## Example 1:
Input:  A = [1.0, 2.0, 3.0, 4.0]
        B = [5.0, 6.0, 7.0, 8.0]
Output: C = [6.0, 8.0, 10.0, 12.0]

## Example 2:
Input:  A = [1.5, 1.5, 1.5]
        B = [2.3, 2.3, 2.3]
Output: C = [3.8, 3.8, 3.8]

## Constraints
Input vectors A and B have identical lengths
1 ≤ N ≤ 100,000,000
"""

# A, B, C are tensors on the GPU
@cute.kernel
def vector_kernel(
    gA: cute.Tensor,
    gB: cute.Tensor,
    gC: cute.Tensor,
    cC: cute.Tensor,  # coordinate tensor
    shape: cute.shape,
    thr_layout: cute.Layout,
    val_layout: cute.Layout,
):
    tidx, _ , _ = cute.arch.thread_idx()
    bidx, _ , _ = cute.arch.block_idx()
    blk_coord = (None, bidx)
    blkA = gA[blk_coord]
    blkB = gB[blk_coord]
    blkC = gC[blk_coord]
    blkCrd = cC[blk_coord]
    copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gA.element_type)

    tiled_copy_A = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)
    tiled_copy_B = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)
    tiled_copy_C = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)
    thr_copy_A = tiled_copy_A.get_slice(tidx)
    thr_copy_B = tiled_copy_B.get_slice(tidx)
    thr_copy_C = tiled_copy_C.get_slice(tidx)

    thrA = thr_copy_A.partition_S(blkA)
    thrB = thr_copy_B.partition_S(blkB)
    thrC = thr_copy_C.partition_S(blkC)

    # allocate fragments for gmem->rmem
    frgA = cute.make_fragment_like(thrA)
    frgB = cute.make_fragment_like(thrB)
    frgC = cute.make_fragment_like(thrC)
    thrCrd = thr_copy_C.partition_S(blkCrd)
    frgPred = cute.make_fragment(thrCrd.shape, cutlass.Boolean)
    for i in range(0, cute.size(frgPred), 1):
        val = cute.elem_less(thrCrd[i], shape)
        frgPred[i] = val
    cute.copy(copy_atom, thrA, frgA, pred=frgPred)
    cute.copy(copy_atom, thrB, frgB, pred=frgPred)
    result = frgA.load() + frgB.load()

    # Save the results back to registers. Here we reuse b's registers.
    frgC.store(result)

    # Copy the results back to c
    cute.copy(copy_atom, frgC, thrC, pred=frgPred)


@cute.jit
def solve(A: cute.Tensor, B: cute.Tensor, C: cute.Tensor, N: cute.Uint32):
    thr_layout = cute.make_layout((128))
    val_layout = cute.make_layout((1))
    tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
    gA = cute.zipped_divide(A, tiler_mn)
    gB = cute.zipped_divide(B, tiler_mn)
    gC = cute.zipped_divide(C, tiler_mn)

    idC = cute.make_identity_tensor(C.shape)
    cC = cute.zipped_divide(idC, tiler_mn)

    vector_kernel(gA, gB, gC, cC, C.shape, thr_layout, val_layout).launch(
        grid = [cute.size(gC, mode=[1]),1,1],
        block = [cute.size(tv_layout, mode=[0]),1,1],
    )
