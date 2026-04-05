"""
tensorop_gemm_v7.py - V7: 边界处理与谓词系统 (CuTe DSL)
========================================================

学习目标：
  理解如何用谓词 (predication) 支持任意矩阵尺寸, 以及 residual_k 技巧。

V7 相比 V6 的变化：
  ★ 支持 M, N 不是 128 倍数、K 不是 32 倍数的矩阵 ★
  ★ 加入 SMEM Epilogue, 使 C 的写回也带谓词 ★

  核心新增：
  1. residual_k: 将 K 残差放在第一个 tile, 而非最后一个
     → 主循环不需要任何 K 边界检查
  2. Identity tensor + domain_offset: 创建坐标张量并偏移
     → 检测哪些元素越界
  3. 谓词张量 tApA, tBpB, tCpC: 记录 M/N 边界
     → 越界元素的 cp.async 被跳过
  4. SMEM fill(0) + pred=: 越界位置保持 0, 不影响计算
  5. SMEM Epilogue: 累加器 → SMEM → 重排 → 带谓词写回 GMEM

  谓词策略 (外积式):
    M/N 维度: 谓词张量 (编译期循环设置, 运行期查表)
    K 维度: if/else 分支 (只在第一个 tile 的 prologue 需要)

新引入的 API：
  1. cute.make_identity_tensor(shape)   —— 坐标张量, 元素值 = 自身坐标
  2. cute.domain_offset(offset, tensor) —— 偏移张量的访问域
  3. cute.elem_less(a, b)               —— 编译期/运行期比较
  4. cute.make_rmem_tensor(layout, dtype)—— 寄存器级谓词张量
  5. cute.recast_ptr(ptr, dtype)        —— 重解释指针类型 (SMEM 复用)
  6. cute.autovec_copy(src, dst)        —— 通用向量化拷贝
  7. pred= 参数                         —— cute.copy 的谓词掩码

保留的优化（来自 V2-V6）：
  - Swizzle SMEM 布局 (V2) ✓
  - ldmatrix 指令 (V3) ✓
  - cp.async 异步拷贝 (V4) ✓
  - 3 阶段 SMEM 流水线 (V5) ✓
  - 寄存器流水线 + 指令交错 (V6) ✓

去掉的优化：
  - Threadblock Rasterization (V8)     —— 使用默认 grid 映射

约束条件 (★ 大幅放宽 ★):
  - M 必须是 8 的倍数 (16 字节对齐, A 和 C 的连续维度)
  - N 必须是 8 的倍数 (16 字节对齐, B 的连续维度)
  - K >= 1 (任意正整数)
  - A 是 column-major (M-major), B 是 column-major (N-major)
  - C 是 row-major (N-major)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v7.py --M 112 --N 136 --K 40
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


class TensorOpGemmV7:
    """V7: 在 V6 基础上加入谓词系统, 支持任意矩阵尺寸。"""

    def __init__(self):
        # ---- 数据类型 ---- (和 V6 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V6 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V6 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V6 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

        # ---- 流水线深度 ---- (和 V6 完全一样)
        self.num_stages = 3

    # =====================================================================
    #  SMEM 布局: A/B 和 V6 一样 (Swizzle + 3D)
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

    # =====================================================================
    #  ★ V7 新增: SMEM 布局 for C (2D, 无 stages) ★
    #
    #  用于 Epilogue: 累加器 → SMEM → 重排 → 带谓词写回 GMEM。
    #  sC 复用 sA 的内存空间 (通过 recast_ptr), 不额外占用 SMEM。
    #
    #  Row-major C: Swizzle(3, 3, 4), atom = (8, 128), stride = (128, 1)
    #  注意 Swizzle 第三个参数是 4 (不是 A/B 的 3), 这是因为 C 的
    #  访问模式不同 (MMA 的 C 寄存器布局和 A/B 不同)。
    # =====================================================================

    def _make_smem_layout_C(self, copy_bits):
        """Swizzle SMEM 布局 for C (row-major / N-major), 2D。"""
        major_mode_size = self.bN  # row-major → N 是连续维度
        swizzle_bits = int(math.log2(major_mode_size * self.c_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)
        # Row-major: (8, N), stride=(N, 1) — 8 行, N 列
        layout_atom_outer = cute.make_layout(
            (8, major_mode_size), stride=(major_mode_size, 1)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 4), 0, layout_atom_outer
        )
        return cute.tile_to_shape(layout_atom, (self.bM, self.bN), (0, 1))

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口。"""

        # 1. SMEM 布局
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)
        sC_layout = self._make_smem_layout_C(copy_bits)

        # ★ V7: SMEM 大小取 max(sA+sB, sC), 因为 sC 复用 sA 的空间 ★
        smem_size = max(
            cute.size_in_bytes(self.c_dtype, sC_layout),
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout),
        )

        # 2. GMEM → SMEM: cp.async (和 V6 一样)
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

        # ★ V7 新增: Epilogue 的 tiled_copy_C ★
        # 用于带谓词的 SMEM → GMEM 写回
        c_copy_bits = 128
        atom_sync_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.c_dtype,
            num_bits_per_copy=c_copy_bits,
        )
        c_copy_elems = c_copy_bits // self.c_dtype.width  # 8
        # Row-major C: thread layout 沿 N (连续) 排列
        shape_dim_1_C = self.bN // c_copy_elems
        thread_layout_C = cute.make_layout(
            (self.num_threads // shape_dim_1_C, shape_dim_1_C),
            stride=(shape_dim_1_C, 1),
        )
        value_layout_C = cute.make_layout((1, c_copy_elems))
        tiled_copy_C = cute.make_tiled_copy_tv(
            atom_sync_copy, thread_layout_C, value_layout_C
        )

        # 3. Tiled MMA (和 V6 一样)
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

        # 4. Grid 配置 (和 V6 一样)
        grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1

        self.kernel(
            mA, mB, mC,
            sA_layout, sB_layout, sC_layout,
            tiled_copy_A, tiled_copy_B, tiled_copy_C,
            tiled_mma,
        ).launch(
            grid=grid_dim,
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
    ):
        """
        GPU kernel: V6 的全部优化 + 谓词系统 + SMEM Epilogue。

        新增结构:
          - residual_k + domain_offset (在 CTA tiling 之后)
          - Identity tensor + predicate tensor (在 SMEM 分区之后)
          - SMEM fill(0) (在 prologue 之前)
          - Prologue 第一个 stage 带 per-K 谓词
          - Mainloop cp.async 带 pred=
          - Epilogue 经 SMEM 中转, 带 M/N 谓词
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # =================================================================
        # Step 1: CTA 级切分 (和 V6 一样)
        # =================================================================
        tiler_coord = (bidx, bidy, None)

        gA = cute.local_tile(
            mA, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, None, 1)
        )
        gB = cute.local_tile(
            mB, tiler=self.cta_tiler, coord=tiler_coord, proj=(None, 1, 1)
        )
        gC = cute.local_tile(
            mC, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None)
        )

        # =================================================================
        # ★ Step 2: residual_k + domain_offset ★
        #
        # 问题: K 可能不是 bK 的倍数。如 K=40, bK=32 → 2 个 tile,
        #        但 2*32=64 > 40, 有 24 个元素是"多出来"的。
        #
        # 通常的做法: 最后一个 tile 处理残余, mainloop 要加分支判断。
        # 更好的做法 (residual_k): 第一个 tile 处理残余!
        #   - 把指针向 K 的负方向偏移
        #   - 第一个 tile 的前几个 K 元素越界 (用谓词跳过)
        #   - 后续所有 tile 都是完整的 → mainloop 无需分支
        #
        # 例: K=40, bK=32
        #   k_tile_count = ceil(40/32) = 2
        #   residual_k = 40 - 32*2 = -24
        #   Tile 0: K = [-24, 7]  → 只有 [0, 7] 有效 (8 元素)
        #   Tile 1: K = [8, 39]   → 全部有效 (32 元素)
        #   总计: 8 + 32 = 40 ✓
        # =================================================================
        residual_k = cute.size(mA, mode=[1]) - cutlass.Int32(self.bK) * cute.size(
            gA, mode=[2]
        )
        # 偏移 gA/gB 的 K 维度
        gA = cute.domain_offset((0, residual_k, 0), gA)
        gB = cute.domain_offset((0, residual_k, 0), gB)
        # 重新声明 16 字节对齐 (偏移后仍对齐, 因为 M%8==0 / N%8==0)
        gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
        gB = cute.make_tensor(gB.iterator.align(16), gB.layout)

        # =================================================================
        # ★ Step 3: Identity tensor (坐标张量) ★
        #
        # make_identity_tensor 创建一个虚拟张量, 元素值 = 自身坐标。
        # 例: mcA[m, k] = (m, k)
        #
        # 对其做和 gA 完全相同的 local_tile + domain_offset, 得到 cA。
        # cA 的每个元素记录了对应 gA 元素在原始矩阵中的坐标。
        #
        # 用途: 检查坐标是否越界 → 设置谓词。
        # 偏移后, 越界元素的 K 坐标 < 0 (被 "毒化")。
        # =================================================================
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

        # =================================================================
        # Step 4: SMEM 分配 (★ V7: 加入 sC ★)
        # =================================================================
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)
        # sC 复用 sA 的内存空间 (epilogue 时 sA/sB 已不需要)
        sC = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=self.c_dtype), sC_layout
        )

        # =================================================================
        # Step 5: GMEM→SMEM 拷贝分区 + 坐标分区
        # =================================================================
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        thr_copy_C = tiled_copy_C.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)
        # Epilogue 分区
        tCsC_epilogue = thr_copy_C.partition_S(sC)
        tCgC_epilogue = thr_copy_C.partition_D(gC)

        # ★ V7: 对坐标张量做相同分区 ★
        tAcA = thr_copy_A.partition_S(cA)
        tBcB = thr_copy_B.partition_S(cB)

        # =================================================================
        # ★ Step 6: 谓词张量 ★
        #
        # "外积式" 谓词策略:
        #   M/N 维度: 存入谓词张量 (一次设置, 多次使用)
        #   K 维度: stride=0 (共享), 由 if/else 分支处理 (只在 prologue)
        #
        # tApA 形状: (rest_v, CPY_M, CPY_K)
        #   - rest_v: copy atom 内的子元素数
        #   - CPY_M: 每个线程的 M 方向分区数
        #   - CPY_K: K 方向 (stride=0, 所有 K 共享同一谓词)
        # =================================================================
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

        # 设置 M 谓词 (A)
        for rest_v in range(tApA.shape[0]):
            for m in range(tApA.shape[1]):
                tApA[rest_v, m, 0] = cute.elem_less(
                    tAcA[(0, rest_v), m, 0, 0][0], mA.shape[0]
                )
        # 设置 N 谓词 (B)
        for rest_v in range(tBpB.shape[0]):
            for n in range(tBpB.shape[1]):
                tBpB[rest_v, n, 0] = cute.elem_less(
                    tBcB[(0, rest_v), n, 0, 0][0], mB.shape[0]
                )

        # =================================================================
        # ★ Step 7: SMEM 填零 ★
        #
        # 被谓词跳过的 cp.async 不会写任何数据到 SMEM。
        # 预填 0 确保这些位置是 0, 不影响 GEMM 计算。
        # =================================================================
        tAsA.fill(0)
        tBsB.fill(0)
        cute.arch.sync_threads()

        # =================================================================
        # ★ Step 8: Prologue — 带谓词 ★
        #
        # 第一个 stage (tile 0) 特殊处理:
        #   - 逐 CPY_K 检查 K 坐标是否有效 (> -1)
        #   - 无效的 K 位置跳过 (SMEM 保持 0)
        #   - 这是 residual_k 技巧的关键: 只在第一个 tile 需要 K 检查
        #
        # 后续 stage (tile 1+):
        #   - K 全部有效, 整体 copy 即可
        #   - 但 M/N 谓词仍然需要 (pred=tApA)
        #   - 如果 k_tile 用完了, 清空谓词 (全 false)
        # =================================================================
        num_smem_stages = cute.size(tAsA, mode=[3])
        k_tile_count = cute.size(tAgA, mode=[3])
        k_tile_index = cutlass.Int32(0)

        # ---- 第一个 stage: per-K 谓词 ----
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

        # ---- 后续 stage: 整体谓词 ----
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

        # =================================================================
        # Step 9: MMA 分区 + ldmatrix 设置 (和 V6 一样, 但加了 tCsC)
        # =================================================================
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

        # =================================================================
        # Step 10: 寄存器预取 (和 V6 一样)
        # =================================================================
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

        # =================================================================
        # Step 11: Mainloop (★ V7: 加 pred= ★)
        #
        # 和 V6 结构完全一样! 唯一的变化是 cp.async 带 pred=tApA/tBpB。
        # =================================================================
        for k_tile in range(k_tile_count):
            for k_block in cutlass.range(num_k_block, unroll_full=True):
                if k_block == num_k_block - 1:
                    tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
                    tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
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
                        # ★ V7: 加 pred= ★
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
                        # ★ V7: 加 pred= ★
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

        # =================================================================
        # Step 12: Drain (和 V6 一样)
        # =================================================================
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # =================================================================
        # ★★★ Step 13: Epilogue — 经 SMEM 中转, 带谓词写回 ★★★
        #
        # V6 Epilogue: 累加器 → 直接写 GMEM (无谓词, 可能越界)
        # V7 Epilogue: 累加器 → SMEM → 重排布局 → 带谓词写 GMEM
        #
        # 为什么要经 SMEM 中转?
        # - MMA 的寄存器布局 (tCrD) 和 GMEM 的连续布局不匹配
        # - 直接写回会导致不合并的内存访问 (低效)
        # - 经 SMEM 中转后, 用 tiled_copy_C 按连续模式写回 (高效+可谓词)
        #
        # 流程:
        #   tCrC (FP32 累加器)
        #     → tCrD (转 FP16)
        #     → tCsC (SMEM, MMA 布局)  ← autovec_copy
        #     sync_threads
        #     → tCrC_epilogue (寄存器, Copy 布局) ← autovec_copy
        #     → tCgC_epilogue (GMEM, 带谓词) ← cute.copy + pred
        # =================================================================
        tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
        tCrD[None] = tCrC.load().to(self.c_dtype)

        # 累加器 → SMEM (MMA 布局)
        cute.autovec_copy(tCrD, tCsC)

        # 创建 C 的坐标张量 (用于 M/N 边界检查)
        ceilM, ceilN = cute.ceil_div(mC.shape, (self.bM, self.bN))
        mcC = cute.make_identity_tensor(
            (cute.size(ceilM) * self.bM, cute.size(ceilN) * self.bN)
        )
        cC = cute.local_tile(
            mcC, tiler=self.cta_tiler, coord=tiler_coord, proj=(1, 1, None)
        )
        tCcC = thr_copy_C.partition_S(cC)

        # SMEM → 寄存器 (Copy 布局)
        tCrC_epilogue = cute.make_fragment_like(tCsC_epilogue)
        cute.arch.sync_threads()
        cute.autovec_copy(tCsC_epilogue, tCrC_epilogue)

        # 创建 C 的 M 谓词 (同样的外积式策略)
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

        # 带谓词写回 GMEM (M 查谓词, N 查 if/else)
        for rest_v in range(tCpC.shape[0]):
            for n in range(tCpC.shape[2]):
                if cute.elem_less(tCcC[(0, rest_v), 0, n][1], mC.shape[1]):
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
    """运行 V7 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V7: 谓词系统 + 任意尺寸")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle, 3 stages (V5)")
    print(f"寄存器流水线 + 指令交错 (V6)")
    print(f"谓词 + SMEM Epilogue (V7 新增)")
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

    gemm_v7 = TensorOpGemmV7()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v7, mA, mB, mC)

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
        description="V7: Predicated Tensor Core GEMM (CuTe DSL)"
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
