"""
tensorop_gemm_v5.py - V5: 多阶段 SMEM 流水线 (CuTe DSL)
========================================================

学习目标：
  理解 3 阶段 (triple-buffer) SMEM 流水线如何重叠 GMEM→SMEM 拷贝和计算,
  以及 Prologue / Mainloop / Drain 的三段式结构。

V5 相比 V4 的变化：
  ★ 从单阶段变为 3 阶段 SMEM 流水线 ★

  V4 (单阶段):
    for k_tile:
      cp.async → commit → wait(0) → sync → compute → sync
    每次都等 cp.async 完成后才计算, 没有重叠。

  V5 (3 阶段流水线):
    Prologue: 预取 2 个 stage                          ← 新增
    for k_tile:
      wait(1) → sync → 发起下一个 cp.async → compute
    Drain: wait(0) → sync                              ← 新增
    在计算 stage[i] 的同时, stage[i+1] 的 cp.async 在后台搬运!

  ┌──────────────────────────────────────────────────────────────┐
  │  3 阶段流水线的时间线:                                        │
  │                                                              │
  │  时间 →                                                      │
  │  Stage 0: [load tile0]  [compute tile0]      [load tile3]   │
  │  Stage 1:    [load tile1]  [compute tile1]      [load tile4]│
  │  Stage 2:       [load tile2]  [compute tile2]               │
  │                                                              │
  │  关键: load 和 compute 重叠! load tile2 与 compute tile0 并行│
  │                                                              │
  │  为什么是 3 阶段而不是 2 阶段 (双缓冲)?                     │
  │  - 2 阶段: 必须等 load 完成才能开始下一个 load               │
  │  - 3 阶段: load 未完成时, 有另一个空 buffer 可以接收下一个   │
  │            → 真正的 "同时生产和消费"                         │
  └──────────────────────────────────────────────────────────────┘

新增概念（无新 API, 只是 V4 API 的新用法）：
  1. SMEM 布局从 2D 变为 3D: (bM, bK, num_stages)
  2. Prologue: 进入主循环前预取 num_stages - 1 = 2 个 stage
  3. wait_group(num_stages - 2) = wait_group(1): 允许 1 组还在路上
  4. smem_pipe_read / smem_pipe_write: 循环缓冲索引
  5. Drain: 主循环后等待所有剩余 cp.async 完成

保留的优化（来自 V2/V3/V4）：
  - Swizzle SMEM 布局 (V2) ✓
  - ldmatrix 指令 (V3) ✓
  - cp.async 异步拷贝 (V4) ✓

去掉的优化：
  - 寄存器流水线 (V6)              —— 不做预取
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

约束条件：
  - M, N 必须是 128 的倍数
  - K 必须是 64 的倍数 (★ 收紧: 需要至少 2 个 k-tile 填充 prologue ★)
  - A 是 column-major (M-major), B 是 column-major (N-major)
  - C 是 row-major (N-major)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v5.py --M 256 --N 256 --K 256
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


class TensorOpGemmV5:
    """V5: 在 V4 基础上加入 3 阶段 SMEM 流水线。"""

    def __init__(self):
        # ---- 数据类型 ---- (和 V4 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V4 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V4 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V4 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

        # ---- ★ V5 新增: 流水线深度 ★ ----
        # 3 阶段: 同时可以有 1 个在计算, 1 个已加载等待, 1 个正在加载
        self.num_stages = 3

    # =====================================================================
    #  ★ V5 改动: SMEM 布局从 2D 变为 3D ★
    #
    #  V4: tile_to_shape(atom, (bM, bK), (0, 1))           → 2D
    #  V5: tile_to_shape(atom, (bM, bK, num_stages), (0, 1, 2)) → 3D
    #
    #  第三个维度是流水线 stage, 三份 buffer 在 SMEM 中连续排列。
    #  SMEM 用量 = V4 的 3 倍。
    # =====================================================================

    def _make_smem_layout_A(self, copy_bits):
        """Swizzle SMEM 布局 for A (M-major), 3 阶段。"""
        major_mode_size = min(self.bM, 64)
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)

        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8), stride=(1, major_mode_size)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
        )
        # ★ V5: 3D — (bM, bK, num_stages) ★
        return cute.tile_to_shape(
            layout_atom, (self.bM, self.bK, self.num_stages), (0, 1, 2)
        )

    def _make_smem_layout_B(self, copy_bits):
        """Swizzle SMEM 布局 for B (N-major), 3 阶段。"""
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

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口。"""

        # 1. SMEM 布局: Swizzle + 3 stages
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)

        # SMEM 大小 = V4 的 3 倍 (3 个 stage)
        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # 2. GMEM → SMEM 拷贝: cp.async (和 V4 一样)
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

        # 3. Tiled MMA (和 V4 一样)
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

        # 4. Grid 配置 (和 V4 一样)
        grid_dim = *cute.ceil_div(mC.shape, (self.bM, self.bN)), 1

        self.kernel(
            mA, mB, mC,
            sA_layout, sB_layout,
            tiled_copy_A, tiled_copy_B,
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
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        """
        GPU kernel: 3 阶段 SMEM 流水线。

        整体结构 (三段式):
          ┌─────────────────────────────────────────────────┐
          │ Prologue:                                       │
          │   预取 stage 0 和 stage 1 (共 num_stages-1 个)  │
          │   每个 stage 发一组 cp.async + commit           │
          ├─────────────────────────────────────────────────┤
          │ Mainloop:                                       │
          │   for k_tile in range(k_tile_count):            │
          │     wait_group(1) → sync                        │
          │     发起下一个 cp.async (非阻塞, 后台运行)      │
          │     计算当前 stage (ldmatrix + gemm)            │
          │     推进 pipe_read / pipe_write                 │
          ├─────────────────────────────────────────────────┤
          │ Drain:                                          │
          │   wait_group(0) → sync (等待所有 cp.async 完成) │
          └─────────────────────────────────────────────────┘
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Step 1: CTA 级切分 (和 V4 一样)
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
        # Step 2: 分配共享内存
        #
        # ★ V5 变化: sA/sB 从 2D 变为 3D ★
        #   V4: sA = (128, 32)           — 1 个 buffer
        #   V5: sA = (128, 32, 3)        — 3 个 buffer (流水线 stage)
        # =================================================================
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # =================================================================
        # Step 3: GMEM→SMEM 拷贝分区
        #
        # ★ V5 变化: partition 结果多一个 PIPE 维度 ★
        #   V4: tAsA = (CPY, CPY_M, CPY_K)          — 3D
        #   V5: tAsA = (CPY, CPY_M, CPY_K, PIPE)    — 4D
        #   用 tAsA[None, None, None, stage] 选择特定 stage
        # =================================================================
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)    # (CPY, CPY_M, CPY_K, k)
        tAsA = thr_copy_A.partition_D(sA)    # (CPY, CPY_M, CPY_K, PIPE)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # Step 4: MMA 线程分区和累加器
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)       # (MMA, MMA_M, MMA_K, PIPE)
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)

        # ★ V5: make_fragment 只取 1 个 stage 的形状 ★
        # 寄存器只存 1 个 stage 的数据, 不需要 3 份
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrC.fill(0.0)

        # Step 5: ldmatrix Copy Atom 和 Retile (和 V4 一样)
        atom_copy_s2r_A = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
            self.ab_dtype,
        )
        atom_copy_s2r_B = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
            self.ab_dtype,
        )

        tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
        tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)

        thr_copy_ldmatrix_A = tiled_copy_s2r_A.get_slice(tidx)
        thr_copy_ldmatrix_B = tiled_copy_s2r_B.get_slice(tidx)
        # ★ V5: copy_view 也是 4D, 有 PIPE 维度 ★
        tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)  # (CPY, CPY_M, CPY_K, PIPE)
        tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)     # (CPY, CPY_M, CPY_K) — 无 PIPE
        tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
        tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

        num_k_block = cute.size(tCrA, mode=[2])
        k_tile_count = cute.size(tAgA, mode=[3])

        # =================================================================
        # ★★★ Step 6: Prologue — 预取前 num_stages-1 = 2 个 stage ★★★
        #
        # 进入主循环前, 先把 stage 0 和 stage 1 的数据搬到 SMEM。
        # 这样主循环第一次迭代时, stage 0 的数据已经就绪。
        #
        # 每个 stage 的 cp.async 用 commit_group 打包成独立的 "组",
        # 方便后续用 wait_group 精确控制等待哪些组。
        #
        #   k_tile_index:  0          1
        #   stage:         0          1
        #   cp.async:     [tile 0]   [tile 1]
        #   commit:       group 0    group 1
        # =================================================================
        k_tile_index = cutlass.Int32(0)

        for stage in range(self.num_stages - 1):
            # 将第 k_tile_index 个 k-tile 拷贝到 stage
            cute.copy(
                tiled_copy_A,
                tAgA[None, None, None, k_tile_index],
                tAsA[None, None, None, stage],
            )
            cute.copy(
                tiled_copy_B,
                tBgB[None, None, None, k_tile_index],
                tBsB[None, None, None, stage],
            )
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()

        # 循环缓冲指针初始化
        smem_pipe_read = 0                       # 下一个要计算的 stage
        smem_pipe_write = self.num_stages - 1    # 下一个要写入的 stage (= 2)

        # =================================================================
        # ★★★ Step 7: Mainloop — 流水线主循环 ★★★
        #
        # ┌────────────────────────────────────────────────────────────┐
        # │  每次迭代的结构:                                           │
        # │                                                            │
        # │  1. wait_group(stages-2) = wait_group(1)                   │
        # │     → 等待到只剩 1 组未完成                                │
        # │     → 保证 pipe_read 指向的 stage 已加载完毕              │
        # │                                                            │
        # │  2. sync_threads                                           │
        # │     → 确保所有线程看到 SMEM 数据                          │
        # │                                                            │
        # │  3. 发起下一个 cp.async (如果还有 tile)                    │
        # │     → 写入 pipe_write 指向的 stage                        │
        # │     → 非阻塞, 后台运行, 与步骤 4 重叠!                    │
        # │                                                            │
        # │  4. 计算当前 stage (ldmatrix + gemm)                       │
        # │     → 读取 pipe_read 指向的 stage                         │
        # │     → 计算期间, 步骤 3 的 cp.async 在后台传输             │
        # │                                                            │
        # │  5. 推进指针                                               │
        # │     → pipe_write = pipe_read (刚用完, 可以被覆盖了)       │
        # │     → pipe_read = (pipe_read + 1) % num_stages            │
        # └────────────────────────────────────────────────────────────┘
        #
        # 用 k_tile=0 的具体例子 (num_stages=3):
        #
        #   pipe_read=0, pipe_write=2
        #   wait_group(1): 确保 group 0 (stage 0) 完成, 允许 group 1 未完成
        #   sync
        #   cp.async tile 2 → stage 2, commit group 2
        #   compute stage 0 (tile 0)
        #   pipe_write=0, pipe_read=1
        #
        # k_tile=1:
        #   wait_group(1): ≤1 组未完成 → group 1 (stage 1) 完成
        #   sync
        #   cp.async tile 3 → stage 0, commit group 3
        #   compute stage 1 (tile 1)
        #   pipe_write=1, pipe_read=2
        # =================================================================
        for k_tile in range(k_tile_count):
            # ---- 等待当前 read stage 就绪 ----
            cute.arch.cp_async_wait_group(self.num_stages - 2)
            cute.arch.sync_threads()

            # 选择当前要读取的 stage
            tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
            tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

            # ---- 发起下一个 cp.async (非阻塞, 与下面的计算重叠) ----
            if k_tile + self.num_stages - 1 < k_tile_count:
                cute.copy(
                    tiled_copy_A,
                    tAgA[None, None, None, k_tile_index],
                    tAsA[None, None, None, smem_pipe_write],
                )
                cute.copy(
                    tiled_copy_B,
                    tBgB[None, None, None, k_tile_index],
                    tBsB[None, None, None, smem_pipe_write],
                )
            k_tile_index = k_tile_index + 1
            cute.arch.cp_async_commit_group()

            # ---- 计算当前 stage (ldmatrix + gemm) ----
            for k_block in range(num_k_block):
                cute.copy(
                    tiled_copy_s2r_A,
                    tCsA_p[None, None, k_block],
                    tCrA_copy_view[None, None, k_block],
                )
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_p[None, None, k_block],
                    tCrB_copy_view[None, None, k_block],
                )
                cute.gemm(
                    tiled_mma,
                    tCrC,
                    tCrA[None, None, k_block],
                    tCrB[None, None, k_block],
                    tCrC,
                )

            # ---- 推进循环缓冲指针 ----
            # 当前 read stage 用完了, 变成下一个可写入的 stage
            smem_pipe_write = smem_pipe_read
            smem_pipe_read = smem_pipe_read + 1
            if smem_pipe_read == self.num_stages:
                smem_pipe_read = 0

        # =================================================================
        # ★★★ Step 8: Drain — 等待所有剩余 cp.async ★★★
        #
        # 主循环结束后, 可能还有 cp.async 组未完成。
        # wait_group(0) 确保全部完成, 然后 sync_threads。
        # =================================================================
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Step 9: Epilogue — 直接写回 GMEM (和 V4 一样)
        tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
        tCrD[None] = tCrC.load().to(self.c_dtype)

        atom_copy_out = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.c_dtype
        )
        cute.copy(atom_copy_out, tCrD, tCgC)

        return


# =========================================================================
# 运行和验证
# =========================================================================

def run(M: int, N: int, K: int, skip_ref_check: bool = False):
    """运行 V5 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V5: 3 阶段 SMEM 流水线")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle(3,3,3), 3 stages (V5 新增)")
    print(f"SMEM→Reg: ldmatrix (V3)")
    print(f"GMEM→SMEM: cp.async + 3-stage pipeline (V5 新增)")
    print(f"布局: A=M-major, B=N-major, C=N-major(row-major)")

    assert M % 128 == 0, f"M={M} 必须是 128 的倍数"
    assert N % 128 == 0, f"N={N} 必须是 128 的倍数"
    assert K % 32 == 0, f"K={K} 必须是 32 的倍数"
    assert K >= 64, f"K={K} 必须 >= 64 (至少 2 个 k-tile 用于 prologue)"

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

    gemm_v5 = TensorOpGemmV5()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v5, mA, mB, mC)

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
        description="V5: 3-stage pipeline Tensor Core GEMM (CuTe DSL)"
    )
    parser.add_argument("--M", type=int, default=256,
                        help="M 维度大小 (必须是 128 的倍数)")
    parser.add_argument("--N", type=int, default=256,
                        help="N 维度大小 (必须是 128 的倍数)")
    parser.add_argument("--K", type=int, default=256,
                        help="K 维度大小 (必须是 32 的倍数, >= 64)")
    parser.add_argument("--skip_ref_check", action="store_true",
                        help="跳过结果验证")

    args = parser.parse_args()
    run(args.M, args.N, args.K, args.skip_ref_check)
