"""
tensorop_gemm_v6.py - V6: 寄存器流水线 + 指令交错 (CuTe DSL)
=============================================================

学习目标：
  理解如何在 SMEM 流水线之上再叠加一层寄存器流水线,
  以及如何交错 memory / compute 指令让不同执行单元同时忙碌。

V6 相比 V5 的变化：
  ★ 在 k_block 循环中, 加载 k_block+1 的同时计算 k_block ★
  ★ 将 SMEM 管道推进和 GMEM→SMEM 拷贝交错到 k_block 循环内部 ★

  V5 (无寄存器流水线):
    for k_tile:
      wait → sync → cp.async next
      for k_block:
        ldmatrix k_block → gemm k_block    ← 串行: 加载和计算不重叠
      advance pipe

  V6 (寄存器流水线 + 指令交错):
    prefetch k_block=0 into registers       ← 新增
    for k_tile:
      for k_block:                          ← 重构
        if last k_block: wait → sync        ← 推迟等待
        ldmatrix k_block+1                  ← 预加载下一个
        if first k_block: cp.async A        ← GMEM→SMEM 拆分
        gemm k_block                        ← 计算当前 (与上面的 ldmatrix 重叠!)
        if first k_block: cp.async B        ← 拆分 + 推进管道

  ┌──────────────────────────────────────────────────────────────────┐
  │  两层流水线的指令时间线 (num_k_block=2):                          │
  │                                                                  │
  │  k_block=0:                                                      │
  │    ldmatrix A[1]  ──┐                                            │
  │    ldmatrix B[1]    │  这些 ldmatrix 和 cp.async 在后台执行      │
  │    cp.async A next  │  它们使用 LSU (内存单元)                    │
  │    ─────────────────┤                                            │
  │    GEMM k_block=0   │  使用 tCrA[0], tCrB[0] (上次预加载的)     │
  │    ─────────────────┤  GEMM 使用 Tensor Core (MMA 单元)          │
  │    cp.async B next  │  利用 GEMM 完成后的间隙发 B                │
  │    commit + advance │                                            │
  │                     │                                            │
  │  k_block=1 (last):  │                                            │
  │    wait + sync      │  等待下一个 SMEM stage 就绪                │
  │    ldmatrix A[0]    │  从新 stage 加载 k_block=0 (为下一 tile)   │
  │    ldmatrix B[0]    │                                            │
  │    ─────────────────┤                                            │
  │    GEMM k_block=1   │  使用 tCrA[1], tCrB[1] (k_block=0 时加载) │
  │                                                                  │
  │  关键: ldmatrix[1] 和 GEMM[0] 并行! (不同寄存器槽, 无依赖)     │
  │        cp.async 和 GEMM 也可能并行! (不同执行单元)               │
  └──────────────────────────────────────────────────────────────────┘

新引入的 API / 模式：
  1. cutlass.range(n, unroll_full=True)  —— 完全展开的循环
     → if k_block == ... 条件在编译期求值, 无运行时分支
  2. "load next, compute current" 模式
  3. copy A → GEMM → copy B 指令交错

保留的优化（来自 V2-V5）：
  - Swizzle SMEM 布局 (V2) ✓
  - ldmatrix 指令 (V3) ✓
  - cp.async 异步拷贝 (V4) ✓
  - 3 阶段 SMEM 流水线 (V5) ✓

去掉的优化：
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

到这一步, 你的 mainloop 已经和 tensorop_gemm.py 的主循环基本一致!

约束条件（和 V5 相同）：
  - M, N 必须是 128 的倍数
  - K 必须是 64 的倍数
  - A 是 column-major (M-major), B 是 column-major (N-major)
  - C 是 row-major (N-major)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v6.py --M 256 --N 256 --K 256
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


class TensorOpGemmV6:
    """V6: 在 V5 基础上加入寄存器流水线和指令交错。"""

    def __init__(self):
        # ---- 数据类型 ---- (和 V5 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V5 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V5 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V5 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

        # ---- 流水线深度 ---- (和 V5 完全一样)
        self.num_stages = 3

    # =====================================================================
    #  SMEM 布局: 和 V5 完全一样 (Swizzle + 3D)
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
        """JIT 编译入口 (和 V5 完全一样)。"""

        # 1. SMEM 布局: Swizzle + 3 stages
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)

        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # 2. GMEM → SMEM 拷贝: cp.async (和 V5 一样)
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

        # 3. Tiled MMA (和 V5 一样)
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

        # 4. Grid 配置 (和 V5 一样)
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
        GPU kernel: SMEM 流水线 + 寄存器流水线 + 指令交错。

        和 V5 的区别 (仅在 mainloop 部分):
          V5: wait → sync → cp.async → for k_block: ldmatrix → gemm
          V6: for k_block: [wait/sync at last] → ldmatrix next → [cp.async at first] → gemm current

        到这一步, mainloop 已经和 tensorop_gemm.py 的主循环基本一致!
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Step 1: CTA 级切分 (和 V5 一样)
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

        # Step 2: 分配共享内存 (和 V5 一样, 3D)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # Step 3: GMEM→SMEM 拷贝分区 (和 V5 一样)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # Step 4: MMA 线程分区和累加器 (和 V5 一样)
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)

        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrC.fill(0.0)

        # Step 5: ldmatrix Copy Atom 和 Retile (和 V5 一样)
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
        tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
        tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
        tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)
        tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

        num_k_block = cute.size(tCrA, mode=[2])
        k_tile_count = cute.size(tAgA, mode=[3])

        # =================================================================
        # Step 6: Prologue — SMEM 预取 (和 V5 一样)
        # =================================================================
        k_tile_index = cutlass.Int32(0)

        for stage in range(self.num_stages - 1):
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
        smem_pipe_read = 0
        smem_pipe_write = self.num_stages - 1

        # =================================================================
        # ★★★ V6 新增: 初始化 SMEM stage 指针 + 寄存器预取 ★★★
        #
        # 在主循环开始前:
        # 1. 初始化 tCsA_p/tCsB_p 指向 stage 0
        # 2. 等待 stage 0 就绪
        # 3. 将 k_block=0 的数据从 SMEM 预加载到寄存器
        #
        # 这样主循环第一次 GEMM 就有数据可用。
        # =================================================================
        tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
        tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]

        if num_k_block > 1:
            # 等待 stage 0 加载完成
            cute.arch.cp_async_wait_group(self.num_stages - 2)
            cute.arch.sync_threads()

            # 预取第一个 k_block 到寄存器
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
        # ★★★ Step 7: Mainloop — 双层流水线 + 指令交错 ★★★
        #
        # 对比 V5 和 V6 的 mainloop:
        #
        # V5 结构 (每个 k_tile):
        #   wait_group(1) → sync
        #   cp.async ALL (A+B 一起发)
        #   for k_block:
        #     ldmatrix k_block → gemm k_block    ← 串行
        #   advance pipe
        #
        # V6 结构 (每个 k_tile):
        #   for k_block (fully unrolled):
        #     if LAST k_block:
        #       advance tCsA_p/tCsB_p → next stage
        #       wait_group(1) → sync
        #     ldmatrix k_block_next                ← 预加载下一个
        #     if FIRST k_block:
        #       cp.async A → smem_pipe_write
        #     gemm k_block                         ← 计算当前
        #     if FIRST k_block:
        #       cp.async B → smem_pipe_write
        #       commit + advance pipe
        #
        # ┌──────────────────────────────────────────────────────┐
        # │  为什么要这样交错?                                    │
        # │                                                      │
        # │  GPU 有多个执行单元:                                  │
        # │  - LSU (Load/Store Unit): 处理 ldmatrix, cp.async    │
        # │  - MMA Unit (Tensor Core): 处理 GEMM                 │
        # │  - 它们可以并行工作!                                  │
        # │                                                      │
        # │  V5: ldmatrix → GEMM (串行, LSU 空闲时 MMA 在算,     │
        # │       MMA 空闲时 LSU 在搬)                            │
        # │                                                      │
        # │  V6: ldmatrix[next] 和 GEMM[current] 同时执行:       │
        # │  - GEMM 用 tCrA[k_block], 在 MMA 单元执行            │
        # │  - ldmatrix 加载 tCrA[k_block+1], 在 LSU 执行        │
        # │  - 两者不冲突 (不同寄存器, 不同执行单元)             │
        # │                                                      │
        # │  copy A → GEMM → copy B 的原因:                      │
        # │  - 在 GEMM 前后各发一个 cp.async                     │
        # │  - 最大化 memory 和 compute 的交错                   │
        # └──────────────────────────────────────────────────────┘
        #
        # 具体展开 (num_k_block=2, 以 k_tile=0 为例):
        #
        #   k_block=0:
        #     NOT last → skip wait/sync
        #     ldmatrix A[1], B[1] from stage 0  ← 预加载下一个 k_block
        #     cp.async A (tile 2 → stage 2)     ← 发起 GMEM→SMEM
        #     GEMM k_block=0                    ← 用预取的 tCrA[0], tCrB[0]
        #     cp.async B (tile 2 → stage 2)     ← 拆分到 GEMM 后
        #     commit, advance: write=0, read=1
        #
        #   k_block=1 (= last):
        #     IS last →
        #       tCsA_p → stage 1 (= smem_pipe_read)
        #       wait_group(1), sync
        #     ldmatrix A[0], B[0] from stage 1  ← 为下一个 k_tile 预加载
        #     NOT first → skip cp.async
        #     GEMM k_block=1                    ← 用 k_block=0 时加载的 tCrA[1]
        #     NOT first → skip advance
        # =================================================================
        for k_tile in range(k_tile_count):
            for k_block in cutlass.range(num_k_block, unroll_full=True):
                # ---- 最后一个 k_block: 推进到下一个 SMEM stage ----
                #
                # 此时当前 stage 的所有 k_block 已读完 (除了正在算的这个),
                # 可以安全推进 smem_pipe_read 到下一个 stage。
                # wait_group 确保下一个 stage 的 cp.async 已完成。
                if k_block == num_k_block - 1:
                    tCsA_p = tCsA_copy_view[None, None, None, smem_pipe_read]
                    tCsB_p = tCsB_copy_view[None, None, None, smem_pipe_read]
                    cute.arch.cp_async_wait_group(self.num_stages - 2)
                    cute.arch.sync_threads()

                # ---- 预加载下一个 k_block 的寄存器数据 ----
                #
                # k_block_next = (k_block + 1) % num_k_block
                # 当 k_block=last 时, next=0, 从新 stage 加载
                # 当 k_block=0 时, next=1, 从当前 stage 加载
                #
                # 注意: 这是编译期计算 (k_block 来自 unrolled range)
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

                # ---- 第一个 k_block: 发起 GMEM→SMEM copy A ----
                #
                # 为什么在第一个 k_block 发?
                # - 尽早发起 cp.async, 给它更多时间在后台传输
                # - copy A 在 GEMM 之前, copy B 在 GEMM 之后
                #   → 交错 memory 和 compute 指令
                if k_block == 0:
                    if k_tile + self.num_stages - 1 < k_tile_count:
                        cute.copy(
                            tiled_copy_A,
                            tAgA[None, None, None, k_tile_index],
                            tAsA[None, None, None, smem_pipe_write],
                        )

                # ---- GEMM: 计算当前 k_block ----
                #
                # 使用 tCrA[k_block], tCrB[k_block]:
                # - k_block=0 的数据来自上一轮的预取或 prologue 预取
                # - k_block=1 的数据来自本轮 k_block=0 时的 ldmatrix
                cute.gemm(
                    tiled_mma,
                    tCrC,
                    tCrA[None, None, k_block],
                    tCrB[None, None, k_block],
                    tCrC,
                )

                # ---- 第一个 k_block: 发起 GMEM→SMEM copy B + 推进管道 ----
                #
                # copy B 故意放在 GEMM 之后:
                # - copy A (GEMM 前) + GEMM + copy B (GEMM 后)
                # - 将 memory 指令分布在 compute 两侧, 最大化交错
                if k_block == 0:
                    if k_tile + self.num_stages - 1 < k_tile_count:
                        cute.copy(
                            tiled_copy_B,
                            tBgB[None, None, None, k_tile_index],
                            tBsB[None, None, None, smem_pipe_write],
                        )
                    k_tile_index = k_tile_index + 1
                    cute.arch.cp_async_commit_group()

                    # 推进循环缓冲
                    smem_pipe_write = smem_pipe_read
                    smem_pipe_read = smem_pipe_read + 1
                    if smem_pipe_read == self.num_stages:
                        smem_pipe_read = 0

        # =================================================================
        # Step 8: Drain (和 V5 一样)
        # =================================================================
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Step 9: Epilogue — 直接写回 GMEM (和 V5 一样)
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
    """运行 V6 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V6: 寄存器流水线 + 指令交错")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle(3,3,3), 3 stages (V5)")
    print(f"SMEM→Reg: ldmatrix + register pipeline (V6 新增)")
    print(f"GMEM→SMEM: cp.async + 3-stage pipeline (V5)")
    print(f"指令交错: copy A → GEMM → copy B (V6 新增)")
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

    gemm_v6 = TensorOpGemmV6()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v6, mA, mB, mC)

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
        description="V6: Register pipeline Tensor Core GEMM (CuTe DSL)"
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
