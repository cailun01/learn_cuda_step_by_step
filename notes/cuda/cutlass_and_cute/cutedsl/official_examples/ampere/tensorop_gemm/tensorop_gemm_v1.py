"""
tensorop_gemm_v1.py - V1: 最简 Tensor Core GEMM (CuTe DSL)
============================================================

学习目标：
  理解 Tensor Core MMA 如何通过 CuTe DSL 工作，不被任何性能优化干扰。

包含的核心概念（Tensor Core 最小必要集）：
  1. MmaF16BF16Op + make_tiled_mma  —— Tensor Core 的入口
  2. partition_A/B/C               —— MMA 如何分配数据给每个线程
  3. make_fragment_A/B/C           —— 寄存器片段的概念
  4. cute.gemm                     —— 执行 MMA 计算
  5. local_tile                    —— CTA 级切分
  6. 共享内存缓存                    —— MMA 从 SMEM 读取 A/B

去掉的所有优化：
  - Swizzle SMEM 布局 (V2)        —— 用最简单的 column-major layout
  - ldmatrix 指令 (V3)            —— 用 autovec_copy 替代
  - cp.async 异步拷贝 (V4)        —— 用同步 CopyUniversalOp 替代
  - 多阶段 SMEM 流水线 (V5)        —— 单阶段：加载→同步→计算→同步
  - 寄存器流水线 (V6)              —— 不做预取
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

约束条件：
  - M, N 必须是 128 的倍数
  - K 必须是 32 的倍数
  - A 是 column-major (M-major): shape (M, K), stride (1, M)
  - B 是 column-major (N-major): shape (N, K), stride (1, N)
  - C 是 row-major   (N-major): shape (M, N), stride (N, 1)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v1.py --M 256 --N 256 --K 256
"""

import argparse

import torch

from cutlass_workarounds import install_cutlass_dsl_workarounds

install_cutlass_dsl_workarounds()

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack


class TensorOpGemmV1:
    """最简 Tensor Core GEMM —— 只保留让 MMA 跑起来的最小代码。"""

    def __init__(self):
        # ---- 数据类型 ----
        self.ab_dtype = cutlass.Float16       # 输入: FP16
        self.c_dtype = cutlass.Float16        # 输出: FP16
        self.acc_dtype = cutlass.Float32      # 累加器: FP32

        # ---- Tile 大小 ----
        # 每个 CTA 计算 128×128 的输出块, 每次沿 K 处理 32 个元素
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ----
        # Ampere Tensor Core: m16n8k16
        # 一次 MMA 指令: 16×8 的输出, 消耗 K 方向 16 个元素
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout: 2×2×1 = 4 个 Warp ----
        # MMA atom 在 M 方向复制 2 次, N 方向复制 2 次
        # 总线程数 = 2 * 2 * 1 * 32 = 128
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

    @cute.jit
    def __call__(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor):
        """JIT 编译入口: 配置 SMEM 布局、Copy、MMA, 然后 launch kernel。"""

        # =================================================================
        # 1. SMEM 布局: 最简单的 column-major, 无 swizzle, 无 padding
        #
        #    sA: (bM=128, bK=32), stride=(1, 128) —— M 方向连续
        #    sB: (bN=128, bK=32), stride=(1, 128) —— N 方向连续
        #
        #    这会导致 bank conflict, 但 V1 不关心性能。
        # =================================================================
        sA_layout = cute.make_layout(
            (self.bM, self.bK), stride=(1, self.bM)
        )
        sB_layout = cute.make_layout(
            (self.bN, self.bK), stride=(1, self.bN)
        )

        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # =================================================================
        # 2. GMEM → SMEM 拷贝: 同步的 CopyUniversalOp, 128-bit 宽度
        #
        #    没有 cp.async, 没有流水线 —— 最直白的"搬数据"。
        #    每个 copy atom 搬 128 bit(16 bytes) = 8 个 FP16 元素。
        # =================================================================
        copy_bits = 128
        copy_elems = copy_bits // self.ab_dtype.width   # 128 / 16 = 8

        atom_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.ab_dtype,
            num_bits_per_copy=copy_bits,
        )

        # 一个 Copy Atom 描述了一个线程的一次拷贝
        # 我们有 128 个线程，需要让它们协作拷贝整个 128×32 的 Tile。
        
        # A 是 M-major: 线程沿 M 方向排列 (保证 GMEM 合并访问)
        #   thread_layout = (16, 8), stride=(1, 16)
        #     16 个线程沿 M, 8 个线程沿 K
        #   value_layout  = (8, 1)
        #     每个线程每次搬 8 个 FP16 (沿 M 方向连续)
        #   每次迭代覆盖: M=16*8=128, K=8*1=8
        #   sA tile (128, 32) 需要 32/8 = 4 次迭代 (CPY_K=4)
        shape_dim_0 = self.bM // copy_elems  # 128 // 8 = 16
        thread_layout_A = cute.make_layout(
            (shape_dim_0, self.num_threads // shape_dim_0),   # (16, 8)
            stride=(1, shape_dim_0),                          # M-major
        )
        value_layout_A = cute.make_layout((copy_elems, 1))    # (8, 1)
        tiled_copy_A = cute.make_tiled_copy_tv(
            atom_copy, thread_layout_A, value_layout_A
        )

        # B 是 N-major: 结构和 A 完全一样
        shape_dim_0_B = self.bN // copy_elems  # 16
        thread_layout_B = cute.make_layout(
            (shape_dim_0_B, self.num_threads // shape_dim_0_B),  # (16, 8)
            stride=(1, shape_dim_0_B),
        )
        value_layout_B = cute.make_layout((copy_elems, 1))       # (8, 1)
        tiled_copy_B = cute.make_tiled_copy_tv(
            atom_copy, thread_layout_B, value_layout_B
        )

        # =================================================================
        # 3. Tiled MMA: Tensor Core m16n8k16
        #
        #    这是 V1 的核心! 理解这部分就理解了 Tensor Core 编程。
        #
        #    op: MmaF16BF16Op —— 一个 warp (32 线程) 执行一次 m16n8k16 MMA
        #    tC: (2, 2, 1) —— 将 MMA atom 在 M 和 N 方向各复制 2 次
        #        得到 4 个 warp, 每次 MMA 覆盖 32×16×16 (M×N×K) 的计算
        #    permutation_mnk: 控制 tiled MMA 在 SMEM tile 上的铺排方式
        #        M: 2*16 = 32
        #        N: 2*8*2 = 32  (*2 是为了匹配 ldmatrix 加载宽度,
        #                         V3 会详细解释, V1 先保留)
        #        K: 1*16 = 16
        # =================================================================
        op = cute.nvgpu.warp.MmaF16BF16Op(
            self.ab_dtype, self.acc_dtype, self.mma_inst_shape
        )

        atom_M, atom_N, atom_K = self.atom_layout_mnk
        permutation_mnk = (
            atom_M * self.mma_inst_shape[0],          # 2 * 16 = 32
            atom_N * self.mma_inst_shape[1] * 2,      # 2 * 8 * 2 = 32
            atom_K * self.mma_inst_shape[2],           # 1 * 16 = 16
        )
        tC = cute.make_layout(self.atom_layout_mnk)
        tiled_mma = cute.make_tiled_mma(
            op, tC, permutation_mnk=permutation_mnk
        )

        # =================================================================
        # 4. Grid 配置: 最简单的 ceil_div, 无 rasterization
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
        sA_layout: cute.Layout,
        sB_layout: cute.Layout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        """
        GPU kernel: 每个 CTA 执行一个 128×128 的矩阵乘法块。

        执行流程 (最简单的 "加载-计算" 循环):
          for each k_tile:
            1. GMEM → SMEM (同步拷贝)
            2. sync_threads
            3. for each k_block:
                 SMEM → Register (autovec_copy)
                 MMA (cute.gemm)
            4. sync_threads
          Epilogue: Register → GMEM
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # =================================================================
        # Step 1: CTA 级切分
        #
        # local_tile 将全局矩阵切分成当前 CTA 负责的小块:
        #   gA: (128, 32, k)  —— 这个 CTA 的 A 数据, k 个 K-tile
        #   gB: (128, 32, k)  —— 这个 CTA 的 B 数据
        #   gC: (128, 128)    —— 这个 CTA 的输出块
        #
        # cta_tiler = (128, 128, 32), 三个维度分别对应 M, N, K
        # proj 参数: 1 表示"使用这个维度", None 表示"跳过"
        #   A 需要 M 和 K: proj=(1, None, 1) → 使用 tiler 的第 0 和第 2 维
        #   B 需要 N 和 K: proj=(None, 1, 1) → 使用 tiler 的第 1 和第 2 维
        #   C 需要 M 和 N: proj=(1, 1, None) → 使用 tiler 的第 0 和第 1 维
        #
        # coord = (bidx, bidy, None):
        #   bidx → 选择 M 方向的第 bidx 个 tile
        #   bidy → 选择 N 方向的第 bidy 个 tile
        #   None → K 方向获取所有 tile (生成额外维度 k)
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
        # Step 2: 分配共享内存
        #
        # 只有一个 stage (无流水线), 所以 sA/sB 只是 2D 的:
        #   sA: (128, 32)  M-major
        #   sB: (128, 32)  N-major
        # =================================================================
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # =================================================================
        # Step 3: 线程级分区 —— GMEM→SMEM 拷贝
        #
        # tiled_copy.get_slice(tidx) 获取当前线程的"拷贝视图"
        # partition_S(src) 划分源 (GMEM), partition_D(dst) 划分目标 (SMEM)
        #
        # 分区后的形状:
        #   tAgA: (CPY, CPY_M, CPY_K, k)  —— CPY 是每个 atom 的元素数
        #   tAsA: (CPY, CPY_M, CPY_K)     —— 无 k 维度 (单 stage)
        # partition_S / partition_S return a cutlass.cute.typing.Tensor
        # =================================================================
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)    # GMEM source
        tAsA = thr_copy_A.partition_D(sA)    # SMEM destination
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # =================================================================
        # Step 4: MMA 线程分区和累加器分配 (★ V1 核心 ★)
        #
        # 这是 Tensor Core 编程的精髓!
        #
        # thr_mma = tiled_mma.get_slice(tidx)
        #   获取当前线程在 MMA 中的角色
        #
        # partition_A(sA) → tCsA: (MMA, MMA_M, MMA_K)
        #   将 SMEM 中的 A 数据按 MMA 的线程-数据映射关系分配
        #   MMA:   每个线程在一次 MMA atom 中负责的元素数
        #   MMA_M: 沿 M 方向需要多少次 MMA 来覆盖 bM=128
        #   MMA_K: 沿 K 方向需要多少次 MMA 来覆盖 bK=32
        #          = bK / permutation_K = 32 / 16 = 2
        #
        # make_fragment_A(tCsA) → tCrA
        #   在寄存器中分配与 tCsA 匹配的存储空间
        #   形状和 tCsA 相同: (MMA, MMA_M, MMA_K)
        #
        # make_fragment_C(tCgC) → tCrC
        #   FP32 累加器, 存储 MMA 的中间结果
        # =================================================================
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)      # SMEM A → MMA 视图
        tCsB = thr_mma.partition_B(sB)      # SMEM B → MMA 视图
        tCgC = thr_mma.partition_C(gC)      # GMEM C → MMA 视图

        tCrA = tiled_mma.make_fragment_A(tCsA)   # A 的寄存器片段
        tCrB = tiled_mma.make_fragment_B(tCsB)   # B 的寄存器片段
        tCrC = tiled_mma.make_fragment_C(tCgC)   # 累加器 (FP32)
        tCrC.fill(0.0)                            # 清零

        k_tile_count = cute.size(gA, mode=[2])    # K 维度的 tile 数
        num_k_block = cute.size(tCrA, mode=[2])   # 每个 K-tile 内的 MMA 块数

        # =================================================================
        # Step 5: Mainloop —— 最简单的 "加载-计算" 循环
        #
        # 没有流水线, 没有预取, 没有双缓冲。
        # 就是最朴素的: 搬数据 → 等数据 → 算 → 等算完 → 搬下一批。
        #
        # 性能很差 (预计只有最终版的 20-30%), 但:
        #   1. 能跑
        #   2. 结果正确
        #   3. 你能清楚地看到每一步在做什么
        # =================================================================
        for k_tile in range(k_tile_count):
            # ---- 阶段 1: GMEM → SMEM (同步拷贝) ----
            # tAgA[None, None, None, k_tile] 选择第 k_tile 个 K-tile
            # 拷贝到 tAsA (当前唯一的 SMEM buffer)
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
            # 确保所有线程都完成了 SMEM 写入
            cute.arch.sync_threads()

            # ---- 阶段 2: SMEM → Register → MMA ----
            # bK=32, 每次 MMA 处理 K=16, 所以 num_k_block=2
            for k_block in range(num_k_block):
                # 从 SMEM 加载到寄存器 (用 autovec_copy, 非 ldmatrix)
                cute.autovec_copy(
                    tCsA[None, None, k_block],
                    tCrA[None, None, k_block],
                )
                cute.autovec_copy(
                    tCsB[None, None, k_block],
                    tCrB[None, None, k_block],
                )
                # 执行 Tensor Core MMA!
                # tCrC += tCrA * tCrB (矩阵乘累加)
                cute.gemm(
                    tiled_mma,
                    tCrC,
                    tCrA[None, None, k_block],
                    tCrB[None, None, k_block],
                    tCrC,
                )

            # 确保所有 MMA 完成后再加载下一个 K-tile
            cute.arch.sync_threads()

        # =================================================================
        # Step 6: Epilogue —— 直接从寄存器写回 GMEM
        #
        # 原版通过 SMEM 中转以获得更好的合并写入,
        # V1 直接写回, 简单但可能有非合并写入。
        # =================================================================
        # FP32 → FP16 类型转换
        tCrD = cute.make_fragment_like(tCrC, self.c_dtype)
        tCrD[None] = tCrC.load().to(self.c_dtype)

        # 逐元素写回 GMEM
        atom_copy_out = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.c_dtype
        )
        cute.copy(atom_copy_out, tCrD, tCgC)

        return


# =========================================================================
# 运行和验证
# =========================================================================

def run(M: int, N: int, K: int, skip_ref_check: bool = False):
    """运行 V1 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V1: 最简 Tensor Core GEMM")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"布局: A=M-major, B=N-major, C=N-major(row-major)")

    assert M % 128 == 0, f"M={M} 必须是 128 的倍数"
    assert N % 128 == 0, f"N={N} 必须是 128 的倍数"
    assert K % 32 == 0, f"K={K} 必须是 32 的倍数"

    # ----- 创建张量 -----
    # A: (M, K) column-major (M-major) → stride = (1, M)
    # 先创建 (K, M) 然后 permute, 使得 M 方向连续
    a_torch = (
        torch.empty(K, M, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)      # → (M, K), stride=(1, M), M-major
        .cuda()
    )

    # B: (N, K) column-major (N-major) → stride = (1, N)
    b_torch = (
        torch.empty(K, N, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)      # → (N, K), stride=(1, N), N-major
        .cuda()
    )

    # C: (M, N) row-major (N-major) → stride = (N, 1)
    c_torch = torch.zeros(M, N, dtype=torch.float16).cuda()

    print(f"A shape={tuple(a_torch.shape)}, stride={a_torch.stride()}")
    print(f"B shape={tuple(b_torch.shape)}, stride={b_torch.stride()}")
    print(f"C shape={tuple(c_torch.shape)}, stride={c_torch.stride()}")

    # ----- 创建 CuTe 张量 -----
    mA = from_dlpack(a_torch, assumed_align=16)
    mB = from_dlpack(b_torch, assumed_align=16)
    mC = from_dlpack(c_torch, assumed_align=16)

    # ----- 编译 -----
    gemm_v1 = TensorOpGemmV1()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v1, mA, mB, mC)

    # ----- 执行 -----
    print("执行 kernel ...")
    compiled_gemm(mA, mB, mC)
    torch.cuda.synchronize()

    # ----- 验证 -----
    if not skip_ref_check:
        print("验证结果 ...")
        # C[m, n] = sum_k A[m, k] * B[n, k]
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
        description="V1: 最简 Tensor Core GEMM (CuTe DSL)"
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
