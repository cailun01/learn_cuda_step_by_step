"""
tensorop_gemm_v2.py - V2: 加入 Swizzle SMEM 布局 (CuTe DSL)
============================================================

学习目标：
  理解为什么 Tensor Core 需要 Swizzle, 以及如何用 CuTe DSL 构建 Swizzle 布局。

V2 相比 V1 的唯一变化：
  ★ SMEM 布局从简单 column-major 变为 Swizzle Composed Layout ★

  V1 的 SMEM 布局:
    sA = make_layout((128, 32), stride=(1, 128))  —— 简单 column-major

  V2 的 SMEM 布局:
    layout_atom = compose(swizzle(3,3,3), 0, make_layout((64,8), stride=(1,64)))
    sA = tile_to_shape(layout_atom, (128, 32))     —— Swizzle + Tile

新引入的 API（仅 3 个）：
  1. cute.make_swizzle(B, M, S)      —— 创建 Swizzle 函数
  2. cute.make_composed_layout(...)   —— 将 Swizzle 与外层布局组合
  3. cute.tile_to_shape(...)          —— 将 Layout Atom 铺展到整个 Tile

去掉的所有优化（和 V1 一样）：
  - ldmatrix 指令 (V3)            —— 用 autovec_copy 替代
  - cp.async 异步拷贝 (V4)        —— 用同步 CopyUniversalOp 替代
  - 多阶段 SMEM 流水线 (V5)        —— 单阶段：加载→同步→计算→同步
  - 寄存器流水线 (V6)              —— 不做预取
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

约束条件（和 V1 相同）：
  - M, N 必须是 128 的倍数
  - K 必须是 32 的倍数
  - A 是 column-major (M-major): shape (M, K), stride (1, M)
  - B 是 column-major (N-major): shape (N, K), stride (1, N)
  - C 是 row-major   (N-major): shape (M, N), stride (N, 1)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v2.py --M 256 --N 256 --K 256

验证改进:
    用 NCU profiler 对比 V1 和 V2 的 bank conflict 数量:
    ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
        python tensorop_gemm_v1.py --M 256 --N 256 --K 256 --skip_ref_check
    ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
        python tensorop_gemm_v2.py --M 256 --N 256 --K 256 --skip_ref_check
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


class TensorOpGemmV2:
    """V2: 在 V1 基础上加入 Swizzle SMEM 布局, 消除 bank conflict。"""

    def __init__(self):
        assert False, (
            "TensorOpGemmV2 is disabled in this environment: "
            "the current nvidia-cutlass-dsl/CUDA combination crashes when "
            "compiling the swizzled SMEM + non-ldmatrix path. "
            "Use V3+ for profiling, or revisit V2 after the DSL/compiler issue "
            "is resolved."
        )
        # ---- 数据类型 ---- (和 V1 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V1 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V1 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V1 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

    # =====================================================================
    #  ★★★ V2 新增: Swizzle SMEM 布局构建 ★★★
    #
    #  这是 V2 唯一修改的地方! 理解了这个函数, V2 就理解了。
    # =====================================================================

    def _make_smem_layout_A(self, copy_bits):
        """
        为 A 矩阵构建 Swizzle SMEM 布局 (M-major / column-major)。

        ┌──────────────────────────────────────────────────────────────┐
        │  为什么需要 Swizzle?                                         │
        │                                                              │
        │  共享内存 (SMEM) 有 32 个 bank, 每个 bank 宽 4 字节。         │
        │  同一个 warp 中的 32 个线程同时访问 SMEM 时,                  │
        │  如果多个线程落到同一个 bank → bank conflict → 串行化。       │
        │                                                              │
        │  V1 的简单 column-major 布局:                                │
        │    sA: (128, 32), stride=(1, 128)                            │
        │    地址 = row * 2 bytes  (FP16 = 2 bytes)                    │
        │    bank = (地址 / 4) % 32 = (row * 2 / 4) % 32 = (row/2)%32 │
        │                                                              │
        │    当 MMA 读取 A 时, 同一 warp 的线程访问不同行但同一列,     │
        │    相邻行的 bank 编号连续, 但 MMA 的线程-数据映射不是连续的, │
        │    会导致大量 bank conflict。                                  │
        │                                                              │
        │  Swizzle 的思路: 用 XOR 打乱 "行→bank" 的映射,              │
        │    使得 MMA 需要同时读取的元素分散到不同 bank。               │
        └──────────────────────────────────────────────────────────────┘

        ┌──────────────────────────────────────────────────────────────┐
        │  Layout Atom: (64, 8) column-major                          │
        │                                                              │
        │  "Layout Atom" 是 Swizzle 操作的最小可重复单元。              │
        │                                                              │
        │  对于 M-major 的 A:                                          │
        │    - 主方向 (M) 大小: min(bM, 64) = min(128, 64) = 64       │
        │      (64 是硬件上的经验值, 足够覆盖 Swizzle 需要的行数)      │
        │    - 次方向 (K) 大小: 128 bits / 16 bits = 8 个 FP16 元素    │
        │      (一次 128-bit 拷贝的宽度)                               │
        │                                                              │
        │  layout_atom_outer:                                          │
        │    make_layout((64, 8), stride=(1, 64))                      │
        │    → 64 行 × 8 列, M 方向连续 (column-major)                │
        │    → 总共 64*8 = 512 个 FP16 元素 = 1024 字节               │
        └──────────────────────────────────────────────────────────────┘

        ┌──────────────────────────────────────────────────────────────┐
        │  Swizzle(B=3, M=3, S=3) 详解                                │
        │                                                              │
        │  make_swizzle(B, M, S) 创建一个 bit-XOR 变换:               │
        │    B = 3: XOR 3 个 bit (8 种 XOR 模式)                      │
        │    M = 3: "mask" 起始位是 bit 3 (即 bit[5:3])               │
        │    S = 3: "source" 起始位是 bit 3 (即 bit[5:3])             │
        │                                                              │
        │  在 composed layout 中, Swizzle 应用在 layout 的 1D 坐标上: │
        │    logical_coord → layout_outer → 1D_offset → swizzle → 最终 offset    │
        │                                                              │
        │  具体来说, 对于 (row, col) 坐标:                             │
        │    1D_offset = row + col * 64   (column-major)               │
        │    FP16 地址 (字节) = 1D_offset * 2                          │
        │    bank = (1D_offset * 2 / 4) % 32 = (1D_offset / 2) % 32   │
        │                                                              │
        │  Swizzle 的效果:                                             │
        │    swizzled_offset[bit5:bit3] = offset[bit5:bit3] XOR offset[bit5:bit3]  │
        │    即: 用高位的列信息 XOR 低位的行信息,                      │
        │    使得不同列的相同行映射到不同的 bank。                      │
        │                                                              │
        │  直观理解:                                                    │
        │    原来: col=0 时 row 0,1,2,...→ bank 0,0,1,1,2,...          │
        │           col=1 时 row 0,1,2,...→ bank 0,0,1,1,2,...  (冲突!)│
        │    Swizzle 后: 不同 col 的 row 映射到不同的 bank 模式,       │
        │           col=0 → bank 0,0,1,1,2,...                         │
        │           col=1 → bank 4,4,5,5,6,...  (不冲突!)              │
        └──────────────────────────────────────────────────────────────┘

        ┌──────────────────────────────────────────────────────────────┐
        │  tile_to_shape: 将 Atom 铺展到整个 Tile                     │
        │                                                              │
        │  atom 大小: (64, 8)                                          │
        │  tile 大小: (128, 32)                                        │
        │  需要铺展: M 方向 128/64=2 份, K 方向 32/8=4 份             │
        │                                                              │
        │  tile_to_shape(layout_atom, (128, 32), (0, 1))               │
        │    (0, 1) 表示先沿 mode-0 (M) 铺展, 再沿 mode-1 (K) 铺展   │
        │                                                              │
        │  结果: 整个 (128, 32) 的 SMEM 都被 Swizzle 覆盖,            │
        │        每个 (64, 8) 的子块内部都有相同的 Swizzle 模式。      │
        └──────────────────────────────────────────────────────────────┘

        参数推导:
          major_mode_size = min(bM, 64) = min(128, 64) = 64
          dtype.width = 16 (FP16)
          copy_bits = 128
          swizzle_bits = int(log2(64 * 16 / 128))
                       = int(log2(1024 / 128))
                       = int(log2(8))
                       = 3
          swizzle_bits = min(3, 3) = 3
        """
        # --- 参数计算 ---
        major_mode_size = min(self.bM, 64)   # 64
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)  # 最多 3 bit (8 种模式)

        # --- 外层布局: column-major (M-major) 的 Atom ---
        # (64, 8), stride=(1, 64): 64 行 × 8 列, M 方向连续
        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8),
            stride=(1, major_mode_size),
        )

        # --- 组合 Swizzle + 外层布局 ---
        # make_composed_layout(swizzle_fn, offset, outer_layout)
        #   - swizzle_fn: bit-XOR 变换
        #   - offset = 0: Swizzle 应用在 1D 坐标的 bit 0 开始
        #   - outer_layout: 物理布局
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3),
            0,
            layout_atom_outer,
        )

        # --- 铺展到完整 Tile ---
        # (64, 8) → (128, 32), 沿 M 铺 2 份, 沿 K 铺 4 份
        layout = cute.tile_to_shape(
            layout_atom, (self.bM, self.bK), (0, 1)
        )
        return layout

    def _make_smem_layout_B(self, copy_bits):
        """
        为 B 矩阵构建 Swizzle SMEM 布局 (N-major / column-major)。

        B 和 A 的布局结构完全相同 (都是 column-major):
          - A: (bM=128, bK=32), M-major → atom (64, 8)
          - B: (bN=128, bK=32), N-major → atom (64, 8)

        唯一不同的是语义: A 的 mode-0 是 M, B 的 mode-0 是 N。
        但由于 bM == bN == 128, 所以布局完全一样。
        """
        major_mode_size = min(self.bN, 64)   # 64
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)

        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8),
            stride=(1, major_mode_size),
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3),
            0,
            layout_atom_outer,
        )
        layout = cute.tile_to_shape(
            layout_atom, (self.bN, self.bK), (0, 1)
        )
        return layout

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口: 配置 SMEM 布局、Copy、MMA, 然后 launch kernel。"""

        # =================================================================
        # 1. SMEM 布局: ★ V2 改动 ★ Swizzle Composed Layout
        #
        #    V1: make_layout((128, 32), stride=(1, 128))  —— 简单 column-major
        #    V2: compose(swizzle(3,3,3), layout_atom) + tile_to_shape
        #
        #    逻辑形状不变: sA 仍然是 (128, 32), sB 仍然是 (128, 32)
        #    但物理地址映射被 Swizzle 打乱, 消除 bank conflict。
        # =================================================================
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)

        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # =================================================================
        # 2. GMEM → SMEM 拷贝: 和 V1 完全一样
        #
        #    Swizzle 对拷贝代码透明! CuTe 的 copy 会自动处理
        #    composed layout, 写入 SMEM 时自动应用 Swizzle 变换。
        #    你不需要手动做任何 XOR 计算。
        # =================================================================
        copy_elems = copy_bits // self.ab_dtype.width   # 8

        atom_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.ab_dtype,
            num_bits_per_copy=copy_bits,
        )

        # A: M-major → 线程沿 M 方向排列
        shape_dim_0 = self.bM // copy_elems  # 16
        thread_layout_A = cute.make_layout(
            (shape_dim_0, self.num_threads // shape_dim_0),
            stride=(1, shape_dim_0),
        )
        value_layout_A = cute.make_layout((copy_elems, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(
            atom_copy, thread_layout_A, value_layout_A
        )

        # B: N-major → 和 A 结构一样
        shape_dim_0_B = self.bN // copy_elems  # 16
        thread_layout_B = cute.make_layout(
            (shape_dim_0_B, self.num_threads // shape_dim_0_B),
            stride=(1, shape_dim_0_B),
        )
        value_layout_B = cute.make_layout((copy_elems, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(
            atom_copy, thread_layout_B, value_layout_B
        )

        # =================================================================
        # 3. Tiled MMA: 和 V1 完全一样
        # =================================================================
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
        # 4. Grid 配置: 和 V1 完全一样
        # =================================================================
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
        # ★ V2 变化: 类型从 cute.Layout 变为 cute.ComposedLayout ★
        # Swizzle 布局在 CuTe 中是 ComposedLayout 类型
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        """
        GPU kernel: 和 V1 完全相同的逻辑。

        ★ 关键观察: kernel 内部代码和 V1 一模一样! ★

        Swizzle 的美妙之处在于它对使用者完全透明:
          - partition_D(sA) 自动理解 ComposedLayout
          - autovec_copy(tCsA, tCrA) 自动从 Swizzled 地址读取
          - cute.copy(..., tAsA) 自动向 Swizzled 地址写入
        你只需要在构造布局时加入 Swizzle, 其余代码不用改!
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Step 1: CTA 级切分 (和 V1 一样)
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

        # Step 2: 分配共享内存 (和 V1 一样, 但布局是 Swizzled 的)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # Step 3: 线程级分区 —— GMEM→SMEM 拷贝 (和 V1 一样)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)    # sA 是 Swizzled, partition_D 自动处理
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # Step 4: MMA 线程分区和累加器分配
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)       # partition_A 自动理解 Swizzle
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)

        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrC.fill(0.0)

        # =================================================================
        # Step 5: 为 SMEM→Register 构造通用 copy 视图
        #
        # 注意：理论上 V2 想展示的是 "autovec_copy + swizzle"。
        # 但当前 cutlass-dsl 版本里，autovec_copy 不能直接处理
        # ComposedLayout（swizzled SMEM），会在内部访问 .stride 时失败。
        #
        # 因此这里改用 "通用 Copy + retile" 的方式：
        #   1. 仍然不使用 ldmatrix（那是 V3 的主题）
        #   2. 只是在软件层面显式构造一个和 MMA 对齐的 copy 视图
        #   3. 这样既保留 V2 的核心目标（只考察 swizzle 布局带来的变化），
        #      又能兼容当前 DSL 版本
        # =================================================================
        atom_copy_s2r_A = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.ab_dtype
        )
        atom_copy_s2r_B = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.ab_dtype
        )
        tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
        tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)

        thr_copy_s2r_A = tiled_copy_s2r_A.get_slice(tidx)
        thr_copy_s2r_B = tiled_copy_s2r_B.get_slice(tidx)

        tCsA_copy_view = thr_copy_s2r_A.partition_S(sA)
        tCsB_copy_view = thr_copy_s2r_B.partition_S(sB)
        tCrA_copy_view = thr_copy_s2r_A.retile(tCrA)
        tCrB_copy_view = thr_copy_s2r_B.retile(tCrB)

        k_tile_count = cute.size(gA, mode=[2])
        num_k_block = cute.size(tCrA, mode=[2])

        # Step 6: Mainloop
        for k_tile in range(k_tile_count):
            # GMEM → SMEM (同步拷贝, 写入时自动应用 Swizzle)
            cute.copy(
                tiled_copy_A,
                tAgA[None, None, None, k_tile],
                tAsA,
            )
            cute.copy(
                tiled_copy_B,
                tBgB[None, None, None, k_tile],
                tBsB,
            )
            cute.arch.sync_threads()

            # SMEM → Register → MMA (读取时自动从 Swizzled 地址加载)
            for k_block in range(num_k_block):
                cute.copy(
                    tiled_copy_s2r_A,
                    tCsA_copy_view[None, None, k_block],
                    tCrA_copy_view[None, None, k_block],
                )
                cute.copy(
                    tiled_copy_s2r_B,
                    tCsB_copy_view[None, None, k_block],
                    tCrB_copy_view[None, None, k_block],
                )
                cute.gemm(
                    tiled_mma,
                    tCrC,
                    tCrA[None, None, k_block],
                    tCrB[None, None, k_block],
                    tCrC,
                )

            cute.arch.sync_threads()

        # Step 6: Epilogue —— 直接写回 GMEM (和 V1 一样)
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
    """运行 V2 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V2: Swizzle SMEM 布局")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle(3,3,3) + Layout Atom (64×8)")
    print(f"布局: A=M-major, B=N-major, C=N-major(row-major)")

    assert M % 128 == 0, f"M={M} 必须是 128 的倍数"
    assert N % 128 == 0, f"N={N} 必须是 128 的倍数"
    assert K % 32 == 0, f"K={K} 必须是 32 的倍数"

    # ----- 创建张量 (和 V1 一样) -----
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

    gemm_v2 = TensorOpGemmV2()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v2, mA, mB, mC)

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
        description="V2: Swizzle SMEM 布局 Tensor Core GEMM (CuTe DSL)"
    )
    parser.add_argument("--M", type=int, default=256,
                        help="M 维度大小 (必须是 128 的倍数)")
    parser.add_argument("--N", type=int, default=256,
                        help="N 维度大小 (必须是 128 的倍数)")
    parser.add_argument("--K", type=int, default=256,
                        help="K 维度大小 (必须是 32 的倍数)")
    parser.add_argument("--skip_ref_check", action="store_true",
                        help="跳过结果验证")

    args = parser.parse_args()
    run(args.M, args.N, args.K, args.skip_ref_check)
