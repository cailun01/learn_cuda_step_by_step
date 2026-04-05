"""
tensorop_gemm_v8.py - V8: 完整版 = V7 + Threadblock Rasterization (CuTe DSL)
==============================================================================

学习目标：
  理解 Threadblock Rasterization 如何改善 L2 cache 利用率。

V8 相比 V7 的变化：
  ★ 加入 Threadblock Rasterization, 重映射 blockIdx ★

  默认 GPU CTA 调度:
    CTA 按 blockIdx 线性分配, 相邻 CTA 处理相邻的 N tile。
    问题: 相邻 CTA 可能需要完全不同的 A 列, L2 cache 命中率低。

    grid_dim = (M_tiles=4, N_tiles=8):
    默认调度 (按行遍历):
      CTA 0 → tile(0,0)   CTA 1 → tile(0,1)   ...  CTA 7 → tile(0,7)
      CTA 8 → tile(1,0)   CTA 9 → tile(1,1)   ... CTA 15 → tile(1,7)
      ...

  Rasterization (raster_factor=4):
    把 grid 重映射, 让连续 CTA 处理共享同一 A 列的 tile。

    remap_grid = (M_tiles * factor, ceil(N_tiles / factor)):
               = (4*4, ceil(8/4)) = (16, 2)

    raster_tile(i, j, f):
      tile_x = i // f        → M 方向的 tile
      tile_y = (i % f) + j*f → N 方向的 tile

    CTA  0 → (0,0)   CTA  1 → (0,1)   CTA  2 → (0,2)   CTA  3 → (0,3)
    CTA  4 → (1,0)   CTA  5 → (1,1)   CTA  6 → (1,2)   CTA  7 → (1,3)
    CTA  8 → (2,0)   CTA  9 → (2,1)   CTA 10 → (2,2)   CTA 11 → (2,3)
    CTA 12 → (3,0)   CTA 13 → (3,1)   CTA 14 → (3,2)   CTA 15 → (3,3)
    CTA 16 → (0,4)   CTA 17 → (0,5)   CTA 18 → (0,6)   CTA 19 → (0,7)
    ...

    连续 4 个 CTA (如 CTA 0-3) 处理同一 M 行的 4 个 N tile。
    它们共享相同的 A 列, 极大提高 L2 cache 对 A 的命中率!

  raster_factor 的选择:
    grid_dim_n > 5  → factor = 8 (大矩阵, 更多 N tile 分组)
    grid_dim_n > 2  → factor = 4
    grid_dim_n > 1  → factor = 2
    grid_dim_n == 1 → factor = 1 (只有一列, 无需重映射)
    选择准则: factor 不要太大, 否则会产生太多 no-op CTA。

  因为 remap 后 grid 可能比实际需要大, kernel 需要:
    if offset_tile_x >= M_tiles or offset_tile_y >= N_tiles:
      return  // 提前退出 (no-op CTA)

新引入的 API / 模式：
  1. raster_tile(i, j, f) — blockIdx 重映射函数
  2. kernel 中的 Early Exit — 处理 no-op CTA
  3. rasterization_factor — 作为运行时参数传入 kernel

保留的全部优化 (V1-V7):
  - Tensor Core MMA (V1) ✓
  - Swizzle SMEM 布局 (V2) ✓
  - ldmatrix 指令 (V3) ✓
  - cp.async 异步拷贝 (V4) ✓
  - 3 阶段 SMEM 流水线 (V5) ✓
  - 寄存器流水线 + 指令交错 (V6) ✓
  - 谓词 + SMEM Epilogue (V7) ✓

★ 到这里, 你已经还原出了完整的 tensorop_gemm.py! ★
（仅简化了: 无 batch, 固定 major mode, 无 epilogue_op）

约束条件 (和 V7 相同):
  - M 必须是 8 的倍数, N 必须是 8 的倍数, K >= 1
  - A = column-major (M-major), B = column-major (N-major)
  - C = row-major (N-major)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v8.py --M 112 --N 136 --K 40
"""

import argparse
import math

import torch

from cutlass_workarounds import install_cutlass_dsl_workarounds

install_cutlass_dsl_workarounds()

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
from cutlass.cute.runtime import from_dlpack


class TensorOpGemmV8:
    """V8 (完整版): V7 + Threadblock Rasterization。"""

    def __init__(self):
        # ---- 数据类型 ----
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ----
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ----
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ----
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

        # ---- 流水线深度 ----
        self.num_stages = 3

    # =====================================================================
    #  SMEM 布局 (和 V7 完全一样)
    # =====================================================================

    def _make_smem_layout_A(self, copy_bits):
        major_mode_size = min(self.bM, 64)
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8), stride=(1, major_mode_size)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
        )
        return cute.tile_to_shape(
            layout_atom, (self.bM, self.bK, self.num_stages), (0, 1, 2)
        )

    def _make_smem_layout_B(self, copy_bits):
        major_mode_size = min(self.bN, 64)
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8), stride=(1, major_mode_size)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
        )
        return cute.tile_to_shape(
            layout_atom, (self.bN, self.bK, self.num_stages), (0, 1, 2)
        )

    def _make_smem_layout_C(self, copy_bits):
        major_mode_size = self.bN
        swizzle_bits = int(math.log2(major_mode_size * self.c_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        layout_atom_outer = cute.make_layout(
            (8, major_mode_size), stride=(major_mode_size, 1)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 4), 0, layout_atom_outer
        )
        return cute.tile_to_shape(layout_atom, (self.bM, self.bN), (0, 1))

    # =====================================================================
    #  ★ V8 新增: Threadblock Rasterization ★
    #
    #  raster_tile(i, j, f) 将线性 blockIdx 映射到 tile 坐标。
    #
    #  i = blockIdx.x (在 remap 后的 grid 中)
    #  j = blockIdx.y
    #  f = raster_factor
    #
    #  tile_x = i // f        → 对应原始 grid 的 M 方向 tile
    #  tile_y = (i % f) + j*f → 对应原始 grid 的 N 方向 tile
    #
    #  效果: 连续 f 个 CTA 处理同一 M 行的不同 N tile,
    #        共享 A 矩阵的同一列块 → L2 cache 命中率提高。
    # =====================================================================

    def raster_tile(self, i, j, f):
        """将 remap 后的 blockIdx 映射回原始 tile 坐标。"""
        new_i = i // f
        new_j = (i % f) + (j * f)
        return (new_i, new_j)

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口。"""

        # 1. SMEM 布局 (和 V7 一样)
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)
        sC_layout = self._make_smem_layout_C(copy_bits)

        smem_size = max(
            cute.size_in_bytes(self.c_dtype, sC_layout),
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout),
        )

        # 2. GMEM → SMEM: cp.async (和 V7 一样)
        copy_elems = copy_bits // self.ab_dtype.width
        atom_async_copy = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
            ),
            self.ab_dtype,
            num_bits_per_copy=copy_bits,
        )

        shape_dim_0 = self.bM // copy_elems
        thread_layout_A = cute.make_layout(
            (shape_dim_0, self.num_threads // shape_dim_0),
            stride=(1, shape_dim_0),
        )
        value_layout_A = cute.make_layout((copy_elems, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(
            atom_async_copy, thread_layout_A, value_layout_A
        )

        shape_dim_0_B = self.bN // copy_elems
        thread_layout_B = cute.make_layout(
            (shape_dim_0_B, self.num_threads // shape_dim_0_B),
            stride=(1, shape_dim_0_B),
        )
        value_layout_B = cute.make_layout((copy_elems, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(
            atom_async_copy, thread_layout_B, value_layout_B
        )

        # 3. Epilogue tiled_copy_C (和 V7 一样)
        c_copy_bits = 128
        atom_sync_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.c_dtype,
            num_bits_per_copy=c_copy_bits,
        )
        c_copy_elems = c_copy_bits // self.c_dtype.width
        shape_dim_1_C = self.bN // c_copy_elems
        thread_layout_C = cute.make_layout(
            (self.num_threads // shape_dim_1_C, shape_dim_1_C),
            stride=(shape_dim_1_C, 1),
        )
        value_layout_C = cute.make_layout((1, c_copy_elems))
        tiled_copy_C = cute.make_tiled_copy_tv(
            atom_sync_copy, thread_layout_C, value_layout_C
        )

        # 4. Tiled MMA (和 V7 一样)
        op = cute.nvgpu.warp.MmaF16BF16Op(
            self.ab_dtype, self.acc_dtype, self.mma_inst_shape
        )
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        permutation_mnk = (
            atom_M * self.mma_inst_shape[0],
            atom_N * self.mma_inst_shape[1] * 2,
            atom_K * self.mma_inst_shape[2],
        )
        tC = cute.make_layout(self.atom_layout_mnk)
        tiled_mma = cute.make_tiled_mma(
            op, tC, permutation_mnk=permutation_mnk
        )

        # =================================================================
        # ★ V8 新增: Rasterization grid 重映射 ★
        #
        # 原始 grid: (M_tiles, N_tiles, 1)
        # 重映射 grid: (M_tiles * factor, ceil(N_tiles / factor), 1)
        #
        # raster_factor 的选择:
        #   factor 越大 → 同一 M 行分组的 N tile 越多 → L2 命中率越高
        #   但 factor 太大 → ceil(N_tiles/factor) 向上取整带来更多 no-op CTA
        # =================================================================
        grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1

        raster_factor = 1
        grid_dim_n = cute.size(grid_dim[1])
        if grid_dim_n > 5:
            raster_factor = 8
        elif grid_dim_n > 2:
            raster_factor = 4
        elif grid_dim_n > 1:
            raster_factor = 2

        rasterization_remap_grid_dim = (
            cute.size(grid_dim[0]) * raster_factor,
            (cute.size(grid_dim[1]) + raster_factor - 1) // raster_factor,
            1,
        )

        self.kernel(
            mA, mB, mC,
            sA_layout, sB_layout, sC_layout,
            tiled_copy_A, tiled_copy_B, tiled_copy_C,
            tiled_mma,
            raster_factor,
        ).launch(
            grid=rasterization_remap_grid_dim,
            block=[self.num_threads, 1, 1],
            smem=smem_size,
        )

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        sC_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_copy_C: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
        rasterization_factor: cutlass.Int32,
    ):
        """
        GPU kernel: 完整版 — V7 全部优化 + Threadblock Rasterization。

        ★ V8 结构变化 (仅在 kernel 入口):
          1. raster_tile 重映射 blockIdx → tile 坐标
          2. Early exit: 跳过越界的 no-op CTA
          3. 全部计算逻辑缩进到 else 分支内
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # =================================================================
        # ★ V8 新增: Rasterization 重映射 + Early Exit ★
        #
        # raster_tile 将 remap 后的 (bidx, bidy) 映射回原始 tile 坐标。
        # 由于 remap grid 可能比实际大, 需要检查是否越界。
        # =================================================================
        grid_dim = cute.ceil_div(mC.shape, (self.bM, self.bN))
        offset_tile_x, offset_tile_y = self.raster_tile(
            bidx, bidy, rasterization_factor
        )

        # Early exit: no-op CTA (remap grid 中多出的 CTA)
        if grid_dim[0] <= offset_tile_x or grid_dim[1] <= offset_tile_y:
            pass
        else:
            # 从这里开始, 和 V7 kernel 基本一样
            # 唯一区别: 使用 offset_tile_x/y 而非 bidx/bidy
            tiler_coord = (offset_tile_x, offset_tile_y, None)

            # Step 1: CTA 级切分
            gA = cute.local_tile(
                mA, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1)
            )
            gB = cute.local_tile(
                mB, tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1)
            )
            gC = cute.local_tile(
                mC, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None)
            )

            # Step 2: residual_k + domain_offset
            residual_k = cute.size(mA, mode=[1]) - cutlass.Int32(
                self.bK
            ) * cute.size(gA, mode=[2])
            gA = cute.domain_offset((0, residual_k, 0), gA)
            gB = cute.domain_offset((0, residual_k, 0), gB)
            gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
            gB = cute.make_tensor(gB.iterator.align(16), gB.layout)

            # Step 3: Identity tensor
            mcA = cute.make_identity_tensor(mA.layout.shape)
            mcB = cute.make_identity_tensor(mB.layout.shape)
            cA = cute.local_tile(
                mcA, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1)
            )
            cB = cute.local_tile(
                mcB, tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1)
            )
            cA = cute.domain_offset((0, residual_k, 0), cA)
            cB = cute.domain_offset((0, residual_k, 0), cB)

            # Step 4: SMEM 分配
            smem = cutlass.utils.SmemAllocator()
            sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
            sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)
            sC = cute.make_tensor(
                cute.recast_ptr(sA.iterator, dtype=self.c_dtype), sC_layout
            )

            # Step 5: 拷贝分区
            thr_copy_A = tiled_copy_A.get_slice(tidx)
            thr_copy_B = tiled_copy_B.get_slice(tidx)
            thr_copy_C = tiled_copy_C.get_slice(tidx)
            tAgA = thr_copy_A.partition_S(gA)
            tAsA = thr_copy_A.partition_D(sA)
            tBgB = thr_copy_B.partition_S(gB)
            tBsB = thr_copy_B.partition_D(sB)
            tCsC_epilogue = thr_copy_C.partition_S(sC)
            tCgC_epilogue = thr_copy_C.partition_D(gC)

            tAcA = thr_copy_A.partition_S(cA)
            tBcB = thr_copy_B.partition_S(cB)

            # Step 6: 谓词张量
            tApA = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tAgA.shape[0][1],
                        cute.size(tAgA, mode=[1]),
                        cute.size(tAgA, mode=[2]),
                    ),
                    stride=(cute.size(tAgA, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            tBpB = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tBsB.shape[0][1],
                        cute.size(tBsB, mode=[1]),
                        cute.size(tBsB, mode=[2]),
                    ),
                    stride=(cute.size(tBsB, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in range(tApA.shape[0]):
                for m in range(tApA.shape[1]):
                    tApA[rest_v, m, 0] = cute.elem_less(
                        tAcA[(0, rest_v), m, 0, 0][0], mA.shape[0]
                    )
            for rest_v in range(tBpB.shape[0]):
                for n in range(tBpB.shape[1]):
                    tBpB[rest_v, n, 0] = cute.elem_less(
                        tBcB[(0, rest_v), n, 0, 0][0], mB.shape[0]
                    )

            # Step 7: SMEM 填零
            tAsA.fill(0)
            tBsB.fill(0)
            cute.arch.sync_threads()

            # Step 8: Prologue — 带谓词
            num_smem_stages = cute.size(tAsA, mode=[3])
            k_tile_count = cute.size(tAgA, mode=[3])
            k_tile_index = cutlass.Int32(0)

            for k in range(tApA.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tAcA[0, 0, k, 0][1]):
                    cute.copy(
                        tiled_copy_A,
                        tAgA[None, None, k, k_tile_index],
                        tAsA[None, None, k, 0],
                        pred=tApA[None, None, k],
                    )
            for k in range(tBpB.shape[2]):
                if cute.elem_less(cutlass.Int32(-1), tBcB[0, 0, k, 0][1]):
                    cute.copy(
                        tiled_copy_B,
                        tBgB[None, None, k, k_tile_index],
                        tBsB[None, None, k, 0],
                        pred=tBpB[None, None, k],
                    )
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()

            for k_tile in range(1, num_smem_stages - 1):
                if k_tile == k_tile_count:
                    tApA.fill(0)
                    tBpB.fill(0)
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, k_tile_index],
                    tAsA[None, None, None, k_tile],
                    pred=tApA,
                )
                cute.copy(
                    tiled_copy_B,
                    tBgB[None, None, None, k_tile_index],
                    tBsB[None, None, None, k_tile],
                    pred=tBpB,
                )
                k_tile_index = k_tile_index + 1
                cute.arch.cp_async_commit_group()

            # Step 9: MMA 分区 + ldmatrix
            thr_mma = tiled_mma.get_slice(tidx)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            tCsC = thr_mma.partition_C(sC)
            tCgC = thr_mma.partition_C(gC)

            tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrC = tiled_mma.make_fragment_C(tCgC)
            tCrC.fill(0.0)

            atom_copy_s2r_A = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), self.ab_dtype
            )
            atom_copy_s2r_B = cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), self.ab_dtype
            )
            tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
            tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)

            thr_copy_ldmatrix_A = tiled_copy_s2r_A.get_slice(tidx)
            thr_copy_ldmatrix_B = tiled_copy_s2r_B.get_slice(tidx)
            tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
            tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
            tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
            tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

            # Step 10: 寄存器预取
            smem_pipe_read = 0
            smem_pipe_write = num_smem_stages - 1

            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

            num_k_block = cute.size(tCrA, mode=[2])
            if num_k_block > 1:
                cute.arch.cp_async_wait_group(num_smem_stages - 2)
                cute.arch.sync_threads()
                cute.copy(
                    tiled_copy_s2r_A,
                    tCsA_p[None, None, 0],
                    tCrA_copy_view[None, None, 0],
                )
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_p[None, None, 0],
                    tCrB_copy_view[None, None, 0],
                )

            # Step 11: Mainloop
            for k_tile in range(k_tile_count):
                for k_block in cutlass.range(num_k_block, unroll_full=True):
                    if k_block == num_k_block - 1:
                        tCsA_p = tCsA_copy_view[
                            None, None, None, smem_pipe_read
                        ]
                        tCsB_p = tCsB_copy_view[
                            None, None, None, smem_pipe_read
                        ]
                        cute.arch.cp_async_wait_group(self.num_stages - 2)
                        cute.arch.sync_threads()

                    k_block_next = (k_block + 1) % num_k_block
                    cute.copy(
                        tiled_copy_s2r_A,
                        tCsA_p[None, None, k_block_next],
                        tCrA_copy_view[None, None, k_block_next],
                    )
                    cute.copy(
                        tiled_copy_s2r_B,
                        tCsB_p[None, None, k_block_next],
                        tCrB_copy_view[None, None, k_block_next],
                    )

                    if k_block == 0:
                        if k_tile + self.num_stages - 1 < k_tile_count:
                            cute.copy(
                                tiled_copy_A,
                                tAgA[None, None, None, k_tile_index],
                                tAsA[None, None, None, smem_pipe_write],
                                pred=tApA,
                            )

                    cute.gemm(
                        tiled_mma,
                        tCrC,
                        tCrA[None, None, k_block],
                        tCrB[None, None, k_block],
                        tCrC,
                    )

                    if k_block == 0:
                        if k_tile + self.num_stages - 1 < k_tile_count:
                            cute.copy(
                                tiled_copy_B,
                                tBgB[None, None, None, k_tile_index],
                                tBsB[None, None, None, smem_pipe_write],
                                pred=tBpB,
                            )
                        k_tile_index = k_tile_index + 1
                        cute.arch.cp_async_commit_group()
                        smem_pipe_write = smem_pipe_read
                        smem_pipe_read = smem_pipe_read + 1
                        if smem_pipe_read == self.num_stages:
                            smem_pipe_read = 0

            # Step 12: Drain
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Step 13: Epilogue — SMEM 中转 + 谓词写回
            tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
            tCrD[None] = tCrC.load().to(self.c_dtype)

            cute.autovec_copy(tCrD, tCsC)

            ceilM, ceilN = cute.ceil_div(mC.shape, (self.bM, self.bN))
            mcC = cute.make_identity_tensor(
                (cute.size(ceilM) * self.bM, cute.size(ceilN) * self.bN)
            )
            cC = cute.local_tile(
                mcC,
                tiler=self.cta_tiler,
                coord=tiler_coord,
                proj=(1, 1, None),
            )
            tCcC = thr_copy_C.partition_S(cC)

            tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
            cute.arch.sync_threads()
            cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)

            tCpC = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        tCgC_epilogue.shape[0][1],
                        cute.size(tCgC_epilogue, mode=[1]),
                        cute.size(tCgC_epilogue, mode=[2]),
                    ),
                    stride=(cute.size(tCgC_epilogue, mode=[1]), 1, 0),
                ),
                cutlass.Boolean,
            )
            for rest_v in range(tCpC.shape[0]):
                for m in range(tCpC.shape[1]):
                    tCpC[rest_v, m, 0] = cute.elem_less(
                        tCcC[(0, rest_v), m, 0][0], mC.shape[0]
                    )

            for rest_v in range(tCpC.shape[0]):
                for n in range(tCpC.shape[2]):
                    if cute.elem_less(
                        tCcC[(0, rest_v), 0, n][1], mC.shape[1]
                    ):
                        cute.copy(
                            tiled_copy_C,
                            tCrC_epilogue[None, None, n],
                            tCgC_epilogue[None, None, n],
                            pred=tCpC[None, None, n],
                        )
        return


# =========================================================================
# 运行和验证
# =========================================================================

def run(M: int, N: int, K: int, skip_ref_check: bool = False):
    """运行 V8 (完整版) Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V8: 完整版 (V7 + Rasterization)")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM: Swizzle + 3-stage pipeline")
    print(f"寄存器流水线 + 指令交错")
    print(f"谓词 + SMEM Epilogue")
    print(f"Threadblock Rasterization (V8 新增)")
    print(f"布局: A=M-major, B=N-major, C=N-major(row-major)")

    assert M % 8 == 0, f"M={M} 必须是 8 的倍数 (16 字节对齐)"
    assert N % 8 == 0, f"N={N} 必须是 8 的倍数 (16 字节对齐)"
    assert K >= 1, f"K={K} 必须 >= 1"

    a_torch = (
        torch.empty(K, M, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)
        .cuda()
    )
    b_torch = (
        torch.empty(K, N, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)
        .cuda()
    )
    c_torch = torch.zeros(M, N, dtype=torch.float16).cuda()

    print(f"A shape={tuple(a_torch.shape)}, stride={a_torch.stride()}")
    print(f"B shape={tuple(b_torch.shape)}, stride={b_torch.stride()}")
    print(f"C shape={tuple(c_torch.shape)}, stride={c_torch.stride()}")

    mA = from_dlpack(a_torch, assumed_align=16)
    mB = from_dlpack(b_torch, assumed_align=16)
    mC = from_dlpack(c_torch, assumed_align=16)

    gemm_v8 = TensorOpGemmV8()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v8, mA, mB, mC)

    print("执行 kernel ...")
    compiled_gemm(mA, mB, mC)
    torch.cuda.synchronize()

    if not skip_ref_check:
        print("验证结果 ...")
        ref = torch.einsum(
            "mk,nk->mn",
            a_torch.to(dtype=torch.float32),
            b_torch.to(dtype=torch.float32),
        ).to(dtype=torch.float16)
        torch.testing.assert_close(
            c_torch.cpu(), ref.cpu(), atol=1e-03, rtol=1e-05
        )
        print("结果验证通过!")
    else:
        print("跳过验证。")

    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="V8 (Final): Full Tensor Core GEMM with Rasterization (CuTe DSL)"
    )
    parser.add_argument("--M", type=int, default=112,
                        help="M 维度大小 (必须是 8 的倍数)")
    parser.add_argument("--N", type=int, default=136,
                        help="N 维度大小 (必须是 8 的倍数)")
    parser.add_argument("--K", type=int, default=40,
                        help="K 维度大小 (>= 1)")
    parser.add_argument("--skip_ref_check", action="store_true",
                        help="跳过结果验证")

    args = parser.parse_args()
    run(args.M, args.N, args.K, args.skip_ref_check)
