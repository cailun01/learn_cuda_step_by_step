"""
tensorop_gemm_v3.py - V3: 加入 ldmatrix 指令 (CuTe DSL)
========================================================

学习目标：
  理解 ldmatrix 指令如何高效地将 SMEM 数据加载到 MMA 所需的寄存器布局中,
  以及 "retile" 的概念 —— 同一份寄存器, MMA 和 copy 看到的 "形状" 不同。

V3 相比 V2 的唯一变化：
  ★ SMEM → Register 的拷贝从 autovec_copy 变为 ldmatrix ★

  V2 的 SMEM → Register:
    cute.autovec_copy(tCsA[None, None, k_block], tCrA[None, None, k_block])
    → 编译器自动选择 load 指令, 可能不是最优的

  V3 的 SMEM → Register:
    cute.copy(tiled_copy_s2r_A, tCsA_copy_view[None,None,k_block], tCrA_copy_view[None,None,k_block])
    → 使用 ldmatrix PTX 指令, 一个 warp 协作加载整个矩阵片段

新引入的 API（仅 4 个）：
  1. cute.nvgpu.warp.LdMatrix8x8x16bOp  —— ldmatrix 指令的封装
  2. cute.make_tiled_copy_A(atom, mma)   —— 创建匹配 MMA-A 布局的 copy
  3. cute.make_tiled_copy_B(atom, mma)   —— 创建匹配 MMA-B 布局的 copy
  4. thr_copy.retile(fragment)           —— 将 MMA 的寄存器视图重组为 copy 的视图

核心概念 —— 双视图 (Dual View):
  ┌────────────────────────────────────────────────────────┐
  │  同一组物理寄存器, 有两种 "看法":                        │
  │                                                        │
  │  MMA 视图 (tCrA):                                      │
  │    形状 = (MMA, MMA_M, MMA_K)                          │
  │    用途: cute.gemm(mma, C, A, B, C) 用这个视图         │
  │                                                        │
  │  Copy 视图 (tCrA_copy_view):                           │
  │    形状 = (CPY, CPY_M, CPY_K)   ← 不同的形状!          │
  │    用途: cute.copy(s2r, src, dst) 用这个视图            │
  │                                                        │
  │  retile(tCrA) 就是做这个转换:                           │
  │    MMA 视图 → Copy 视图 (物理寄存器不变)                │
  └────────────────────────────────────────────────────────┘

保留的优化（来自 V1/V2）：
  - Swizzle SMEM 布局 (V2) ✓

去掉的优化（和 V2 一样）：
  - cp.async 异步拷贝 (V4)        —— 用同步 CopyUniversalOp 替代
  - 多阶段 SMEM 流水线 (V5)        —— 单阶段：加载→同步→计算→同步
  - 寄存器流水线 (V6)              —— 不做预取
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

约束条件（和 V1/V2 相同）：
  - M, N 必须是 128 的倍数
  - K 必须是 32 的倍数
  - A 是 column-major (M-major): shape (M, K), stride (1, M)
  - B 是 column-major (N-major): shape (N, K), stride (1, N)
  - C 是 row-major   (N-major): shape (M, N), stride (N, 1)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v3.py --M 256 --N 256 --K 256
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


class TensorOpGemmV3:
    """V3: 在 V2 基础上加入 ldmatrix 指令, 高效 SMEM→Register 传输。"""

    def __init__(self):
        # ---- 数据类型 ---- (和 V2 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V2 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V2 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V2 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

    # =====================================================================
    #  SMEM 布局: 和 V2 完全一样 (Swizzle)
    # =====================================================================

    def _make_smem_layout_A(self, copy_bits):
        """Swizzle SMEM 布局 for A (M-major)。详见 V2 注释。"""
        major_mode_size = min(self.bM, 64)
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)

        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8), stride=(1, major_mode_size)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
        )
        return cute.tile_to_shape(layout_atom, (self.bM, self.bK), (0, 1))

    def _make_smem_layout_B(self, copy_bits):
        """Swizzle SMEM 布局 for B (N-major)。详见 V2 注释。"""
        major_mode_size = min(self.bN, 64)
        swizzle_bits = int(math.log2(major_mode_size * self.ab_dtype.width // copy_bits))
        swizzle_bits = min(swizzle_bits, 3)

        layout_atom_outer = cute.make_layout(
            (major_mode_size, 8), stride=(1, major_mode_size)
        )
        layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3), 0, layout_atom_outer
        )
        return cute.tile_to_shape(layout_atom, (self.bN, self.bK), (0, 1))

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口。和 V2 完全一样 —— ldmatrix 的设置在 kernel 内部。"""

        # 1. SMEM 布局: Swizzle (和 V2 一样)
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)

        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # 2. GMEM → SMEM 拷贝: 同步 (和 V2 一样)
        copy_elems = copy_bits // self.ab_dtype.width

        atom_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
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
            atom_copy, thread_layout_A, value_layout_A
        )

        shape_dim_0_B = self.bN // copy_elems
        thread_layout_B = cute.make_layout(
            (shape_dim_0_B, self.num_threads // shape_dim_0_B),
            stride=(1, shape_dim_0_B),
        )
        value_layout_B = cute.make_layout((copy_elems, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(
            atom_copy, thread_layout_B, value_layout_B
        )

        # 3. Tiled MMA (和 V2 一样)
        op = cute.nvgpu.warp.MmaF16BF16Op(
            self.ab_dtype, self.acc_dtype, self.mma_inst_shape
        )

        atom_M, atom_N, atom_K = self.atom_layout_mnk
        permutation_mnk = (
            atom_M * self.mma_inst_shape[0],
            # ★ 这里的 *2 终于有了完整解释: 匹配 ldmatrix 的加载宽度 ★
            # ldmatrix.x4 一次加载 4 个 8×8 矩阵, 覆盖 N 方向 16 个元素
            # 如果 permutation_N = atom_N * mmaN = 2*8 = 16, 刚好匹配
            # 乘以 2 是为了让 tiled_mma 的 N 维度 = 32,
            # 使得每个 warp 在 N 方向覆盖 16 (= 8*2),
            # 与 ldmatrix.x4 的加载粒度对齐
            atom_N * self.mma_inst_shape[1] * 2,
            atom_K * self.mma_inst_shape[2],
        )
        tC = cute.make_layout(self.atom_layout_mnk)
        tiled_mma = cute.make_tiled_mma(
            op, tC, permutation_mnk=permutation_mnk
        )

        # 4. Grid 配置 (和 V2 一样)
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
        GPU kernel: 和 V2 逻辑相同, 但 SMEM→Register 用 ldmatrix 替换 autovec_copy。

        执行流程:
          for each k_tile:
            1. GMEM → SMEM (同步拷贝, 和 V2 一样)
            2. sync_threads
            3. for each k_block:
                 SMEM → Register (★ ldmatrix 替换 autovec_copy ★)
                 MMA (cute.gemm, 和 V2 一样)
            4. sync_threads
          Epilogue: Register → GMEM (和 V2 一样)
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Step 1: CTA 级切分 (和 V2 一样)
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

        # Step 2: 分配共享内存 (和 V2 一样)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # Step 3: GMEM→SMEM 拷贝分区 (和 V2 一样)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # Step 4: MMA 线程分区和累加器 (和 V2 一样)
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)       # MMA 的 A 视图 (后面 gemm 不直接用它了)
        tCsB = thr_mma.partition_B(sB)       # MMA 的 B 视图
        tCgC = thr_mma.partition_C(gC)

        tCrA = tiled_mma.make_fragment_A(tCsA)   # A 寄存器片段 (MMA 视图)
        tCrB = tiled_mma.make_fragment_B(tCsB)   # B 寄存器片段 (MMA 视图)
        tCrC = tiled_mma.make_fragment_C(tCgC)   # 累加器
        tCrC.fill(0.0)

        # =================================================================
        # ★★★ Step 5: V3 新增 —— ldmatrix Copy Atom 和 Retile ★★★
        #
        # 这是 V3 的核心! 理解这部分就理解了 ldmatrix 编程。
        #
        # ---- 为什么需要 ldmatrix? ----
        #
        # V2 的 autovec_copy 是 "通用" 拷贝:
        #   编译器选择普通的 load 指令 (LDS.32 / LDS.64 / LDS.128)
        #   每个线程独立加载自己的数据
        #   问题: 加载后的数据可能不在 MMA 期望的寄存器位置
        #
        # ldmatrix 是 "专用" 的 warp 级指令:
        #   PTX: ldmatrix.sync.aligned.m8n8.x4.shared.b16
        #   32 个线程协作, 一次加载 4 个 8×8 的 16-bit 矩阵
        #   加载后数据直接在 MMA 需要的寄存器布局中
        #   → 零额外 shuffle, 最高效的 SMEM→Register 传输
        #
        # ---- LdMatrix8x8x16bOp 参数 ----
        #
        # LdMatrix8x8x16bOp(transposed, num_matrices)
        #   transposed = True:
        #     A 是 M-major (column-major), 数据在 SMEM 中沿 M 连续
        #     但 MMA 期望 A 的数据按特定的 "转置" 格式排列
        #     → 使用 ldmatrix.trans 变体
        #   num_matrices = 4:
        #     一次加载 4 个 8×8 矩阵
        #     = 4 × 8 × 8 × 2 bytes (FP16) = 1024 bytes / warp
        #     = 32 bytes / thread = 256 bits / thread
        #     最大化利用 SMEM 带宽
        #
        # ---- make_tiled_copy_A/B ----
        #
        # make_tiled_copy_A(atom, tiled_mma):
        #   创建一个 TiledCopy, 其线程布局自动匹配 tiled_mma 的 A 操作数
        #   → 确保 ldmatrix 加载的数据恰好是 MMA 需要的
        #
        # ---- retile ----
        #
        # tCrA 是 MMA 创建的寄存器片段: 形状 = (MMA, MMA_M, MMA_K)
        # tCrA_copy_view = retile(tCrA): 形状 = (CPY, CPY_M, CPY_K)
        #
        # 它们指向同一组物理寄存器! 只是 "看法" 不同:
        #   - MMA 用 tCrA 的形状来执行矩阵乘
        #   - ldmatrix 用 tCrA_copy_view 的形状来写入数据
        #
        # 类比: 同一块内存, C 语言里用 int[4] 看是 4 个 int,
        #        用 char[16] 看是 16 个 char, 但底层是同一块内存。
        # =================================================================

        # ---- 创建 ldmatrix copy atom ----
        # A 是 M-major (不是 ROW_MAJOR) → transposed = True
        atom_copy_s2r_A = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
            self.ab_dtype,
        )
        # B 是 N-major (不是 ROW_MAJOR) → transposed = True
        atom_copy_s2r_B = cute.make_copy_atom(
            cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4),
            self.ab_dtype,
        )

        # ---- 创建 tiled copy, 匹配 MMA 的线程布局 ----
        tiled_copy_s2r_A = cute.make_tiled_copy_A(atom_copy_s2r_A, tiled_mma)
        tiled_copy_s2r_B = cute.make_tiled_copy_B(atom_copy_s2r_B, tiled_mma)

        # ---- 获取当前线程的 copy slice ----
        thr_copy_ldmatrix_A = tiled_copy_s2r_A.get_slice(tidx)
        thr_copy_ldmatrix_B = tiled_copy_s2r_B.get_slice(tidx)

        # ---- 创建 "Copy 视图" ----
        # partition_S(sA): 用 ldmatrix 的线程布局来划分 SMEM
        #   形状: (CPY, CPY_M, CPY_K)
        #   和 tCsA (MMA 的划分) 的形状不同!
        tCsA_copy_view = thr_copy_ldmatrix_A.partition_S(sA)
        tCsB_copy_view = thr_copy_ldmatrix_B.partition_S(sB)

        # retile(tCrA): 将 MMA 的寄存器布局重组为 ldmatrix 的布局
        #   输入: tCrA, 形状 = (MMA, MMA_M, MMA_K)
        #   输出: tCrA_copy_view, 形状 = (CPY, CPY_M, CPY_K)
        #   底层寄存器相同, 只是逻辑形状不同
        tCrA_copy_view = thr_copy_ldmatrix_A.retile(tCrA)
        tCrB_copy_view = thr_copy_ldmatrix_B.retile(tCrB)

        k_tile_count = cute.size(gA, mode=[2])
        num_k_block = cute.size(tCrA, mode=[2])

        # =================================================================
        # Step 6: Mainloop
        #
        # 结构和 V2 一样, 唯一变化是 SMEM→Register 的拷贝方式:
        #   V2: cute.autovec_copy(tCsA[...], tCrA[...])
        #       → 用 MMA 的分区视图, 通用 load 指令
        #   V3: cute.copy(tiled_copy_s2r_A, tCsA_copy_view[...], tCrA_copy_view[...])
        #       → 用 ldmatrix 的分区视图, ldmatrix PTX 指令
        #
        # 注意: cute.gemm 仍然用 MMA 视图 (tCrA, tCrB)!
        #   SMEM → Register: 用 copy 视图 (tCsA_copy_view → tCrA_copy_view)
        #   MMA 计算:       用 MMA 视图  (tCrA, tCrB → tCrC)
        # =================================================================
        for k_tile in range(k_tile_count):
            # ---- GMEM → SMEM (同步拷贝, 和 V2 一样) ----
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

            # ---- SMEM → Register → MMA ----
            for k_block in range(num_k_block):
                # ★ V3 变化: ldmatrix 替换 autovec_copy ★
                #
                # V2 写法 (autovec_copy, 用 MMA 视图):
                #   cute.autovec_copy(tCsA[None, None, k_block], tCrA[None, None, k_block])
                #
                # V3 写法 (ldmatrix, 用 copy 视图):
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

                # MMA 计算仍然用 MMA 视图 (tCrA, tCrB)
                # 因为 tCrA 和 tCrA_copy_view 是同一组寄存器的不同视图,
                # ldmatrix 写入 tCrA_copy_view 后, MMA 从 tCrA 读取是同样的数据
                cute.gemm(
                    tiled_mma,
                    tCrC,
                    tCrA[None, None, k_block],
                    tCrB[None, None, k_block],
                    tCrC,
                )

            cute.arch.sync_threads()

        # Step 7: Epilogue —— 直接写回 GMEM (和 V2 一样)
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
    """运行 V3 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V3: ldmatrix SMEM→Register")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle(3,3,3) (V2)")
    print(f"SMEM→Reg: ldmatrix.sync.aligned.m8n8.x4.trans (V3 新增)")
    print(f"布局: A=M-major, B=N-major, C=N-major(row-major)")

    assert M % 128 == 0, f"M={M} 必须是 128 的倍数"
    assert N % 128 == 0, f"N={N} 必须是 128 的倍数"
    assert K % 32 == 0, f"K={K} 必须是 32 的倍数"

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

    gemm_v3 = TensorOpGemmV3()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v3, mA, mB, mC)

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
        description="V3: ldmatrix Tensor Core GEMM (CuTe DSL)"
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
