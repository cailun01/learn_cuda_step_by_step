"""
tensorop_gemm_v4.py - V4: 加入 cp.async 异步拷贝 (CuTe DSL)
============================================================

学习目标：
  理解 cp.async 指令如何绕过寄存器, 直接将数据从 GMEM 搬到 SMEM,
  以及 commit_group / wait_group 的同步机制。

V4 相比 V3 的唯一变化：
  ★ GMEM → SMEM 拷贝从同步 CopyUniversalOp 变为异步 CopyG2SOp (cp.async) ★

  V3 的 GMEM → SMEM:
    atom = make_copy_atom(CopyUniversalOp(), ...)
    → GMEM → Register → SMEM (两步, 经过寄存器)

  V4 的 GMEM → SMEM:
    atom = make_copy_atom(CopyG2SOp(...), ...)
    → GMEM → SMEM (一步, 绕过寄存器, 硬件 DMA)

  ┌──────────────────────────────────────────────────────────┐
  │  cp.async 的本质:                                        │
  │                                                          │
  │  V3 (同步 CopyUniversalOp):                              │
  │    LDG.128 r0, [gmem_addr]   ← GMEM → 寄存器 (阻塞)    │
  │    STS.128 [smem_addr], r0   ← 寄存器 → SMEM            │
  │    占用 4 个寄存器 (128 bit), 每个线程必须等 GMEM 数据到 │
  │                                                          │
  │  V4 (异步 CopyG2SOp / cp.async):                         │
  │    CP.ASYNC.CG.SHARED.GLOBAL [smem_addr], [gmem_addr], 16│
  │    → 硬件直接搬, 不经过任何寄存器, 不阻塞线程            │
  │    → 线程可以继续执行后续指令 (如 MMA)                   │
  │    → 通过 commit_group + wait_group 控制同步              │
  └──────────────────────────────────────────────────────────┘

新引入的 API（仅 3 个）：
  1. cute.nvgpu.cpasync.CopyG2SOp(cache_mode=...)  —— cp.async 指令
  2. cute.arch.cp_async_commit_group()              —— 提交一组异步拷贝
  3. cute.arch.cp_async_wait_group(N)               —— 等待到只剩 N 组未完成

保留的优化（来自 V2/V3）：
  - Swizzle SMEM 布局 (V2) ✓
  - ldmatrix 指令 (V3) ✓

去掉的优化（和 V3 一样）：
  - 多阶段 SMEM 流水线 (V5)        —— 单阶段：发起→等待→计算→等待
  - 寄存器流水线 (V6)              —— 不做预取
  - 谓词 / 边界处理 (V7)          —— 要求矩阵尺寸对齐
  - Epilogue 经 SMEM / Raster (V8) —— 直接写回 GMEM

约束条件（和 V1-V3 相同）：
  - M, N 必须是 128 的倍数
  - K 必须是 32 的倍数
  - A 是 column-major (M-major): shape (M, K), stride (1, M)
  - B 是 column-major (N-major): shape (N, K), stride (1, N)
  - C 是 row-major   (N-major): shape (M, N), stride (N, 1)
  - FP16 输入, FP32 累加器, FP16 输出

运行:
    python tensorop_gemm_v4.py --M 256 --N 256 --K 256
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


class TensorOpGemmV4:
    """V4: 在 V3 基础上加入 cp.async 异步 GMEM→SMEM 拷贝。"""

    def __init__(self):
        # ---- 数据类型 ---- (和 V3 完全一样)
        self.ab_dtype = cutlass.Float16
        self.c_dtype = cutlass.Float16
        self.acc_dtype = cutlass.Float32

        # ---- Tile 大小 ---- (和 V3 完全一样)
        self.cta_tiler = (128, 128, 32)
        self.bM, self.bN, self.bK = self.cta_tiler

        # ---- MMA 指令 ---- (和 V3 完全一样)
        self.mma_inst_shape = (16, 8, 16)

        # ---- Atom Layout ---- (和 V3 完全一样)
        self.atom_layout_mnk = (2, 2, 1)
        atom_M, atom_N, atom_K = self.atom_layout_mnk
        self.num_threads = atom_M * atom_N * atom_K * 32

    # =====================================================================
    #  SMEM 布局: 和 V2/V3 完全一样 (Swizzle)
    # =====================================================================

    def _make_smem_layout_A(self, copy_bits):
        """Swizzle SMEM 布局 for A (M-major)。"""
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
        """Swizzle SMEM 布局 for B (N-major)。"""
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
        """JIT 编译入口。"""

        # 1. SMEM 布局: Swizzle (和 V3 一样)
        copy_bits = 128
        sA_layout = self._make_smem_layout_A(copy_bits)
        sB_layout = self._make_smem_layout_B(copy_bits)

        smem_size = (
            cute.size_in_bytes(self.ab_dtype, sA_layout)
            + cute.size_in_bytes(self.ab_dtype, sB_layout)
        )

        # =================================================================
        # 2. GMEM → SMEM 拷贝: ★ V4 改动 ★ cp.async 替换 CopyUniversalOp
        #
        #    V3: CopyUniversalOp → LDG + STS (经过寄存器, 同步)
        #    V4: CopyG2SOp       → CP.ASYNC  (绕过寄存器, 异步)
        #
        #    线程/值布局和 V3 完全一样! 只是底层指令不同。
        #    CuTe 的抽象层使得切换 copy atom 不需要改其他代码。
        # =================================================================
        copy_elems = copy_bits // self.ab_dtype.width  # 8

        # ★ V4 核心变化: CopyG2SOp 替换 CopyUniversalOp ★
        #
        # CopyG2SOp 参数:
        #   cache_mode = LoadCacheMode.GLOBAL
        #     → 对应 PTX: CP.ASYNC.CG (cache at global level)
        #     → 数据不缓存在 L1, 适合流式访问 (只用一次就不需要了)
        #
        # num_bits_per_copy = 128
        #   → 每次 cp.async 传输 128 bit = 16 bytes
        #   → 对齐 SMEM bank 宽度, 最大化吞吐
        atom_async_copy = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
            ),
            self.ab_dtype,
            num_bits_per_copy=copy_bits,
        )

        # 线程/值布局和 V3 完全一样 (M-major)
        shape_dim_0 = self.bM // copy_elems
        thread_layout_A = cute.make_layout(
            (shape_dim_0, self.num_threads // shape_dim_0),
            stride=(1, shape_dim_0),
        )
        value_layout_A = cute.make_layout((copy_elems, 1))
        tiled_copy_A = cute.make_tiled_copy_tv(
            atom_async_copy, thread_layout_A, value_layout_A
        )

        # B: N-major
        shape_dim_0_B = self.bN // copy_elems
        thread_layout_B = cute.make_layout(
            (shape_dim_0_B, self.num_threads // shape_dim_0_B),
            stride=(1, shape_dim_0_B),
        )
        value_layout_B = cute.make_layout((copy_elems, 1))
        tiled_copy_B = cute.make_tiled_copy_tv(
            atom_async_copy, thread_layout_B, value_layout_B
        )

        # 3. Tiled MMA (和 V3 一样)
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

        # 4. Grid 配置 (和 V3 一样)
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
        GPU kernel: 和 V3 逻辑相同, 但 GMEM→SMEM 用 cp.async 替换同步拷贝。

        执行流程 (V4 单阶段异步):
          for each k_tile:
            1. GMEM → SMEM (★ cp.async 异步发起 ★)
            2. cp_async_commit_group()  (提交这批拷贝)
            3. cp_async_wait_group(0)   (等待全部完成)
            4. sync_threads             (确保所有线程可见)
            5. for each k_block:
                 SMEM → Register (ldmatrix, 和 V3 一样)
                 MMA (和 V3 一样)
            6. sync_threads
          Epilogue: Register → GMEM (和 V3 一样)

        注意: V4 仍然是单阶段! 发起 cp.async 后立即 wait,
        没有重叠。但这为 V5 的多阶段流水线打下基础。
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()

        # Step 1: CTA 级切分 (和 V3 一样)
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

        # Step 2: 分配共享内存 (和 V3 一样, 单阶段)
        smem = cutlass.utils.SmemAllocator()
        sA = smem.allocate_tensor(self.ab_dtype, sA_layout, 16)
        sB = smem.allocate_tensor(self.ab_dtype, sB_layout, 16)

        # Step 3: GMEM→SMEM 拷贝分区 (和 V3 一样)
        thr_copy_A = tiled_copy_A.get_slice(tidx)
        thr_copy_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_copy_A.partition_S(gA)
        tAsA = thr_copy_A.partition_D(sA)
        tBgB = thr_copy_B.partition_S(gB)
        tBsB = thr_copy_B.partition_D(sB)

        # Step 4: MMA 线程分区和累加器 (和 V3 一样)
        thr_mma = tiled_mma.get_slice(tidx)

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCgC = thr_mma.partition_C(gC)

        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)
        tCrC = tiled_mma.make_fragment_C(tCgC)
        tCrC.fill(0.0)

        # Step 5: ldmatrix Copy Atom 和 Retile (和 V3 一样)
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

        k_tile_count = cute.size(gA, mode=[2])
        num_k_block = cute.size(tCrA, mode=[2])

        # =================================================================
        # Step 6: Mainloop
        #
        # 和 V3 的唯一区别在 GMEM → SMEM 的拷贝方式:
        #
        # V3 (同步 CopyUniversalOp):
        #   cute.copy(tiled_copy_A, src, dst)   ← LDG + STS, 阻塞
        #   sync_threads()                       ← 然后就能用了
        #
        # V4 (异步 CopyG2SOp / cp.async):
        #   cute.copy(tiled_copy_A, src, dst)   ← CP.ASYNC, 非阻塞
        #   cp_async_commit_group()              ← 提交这批异步拷贝
        #   cp_async_wait_group(0)               ← 等待所有批次完成
        #   sync_threads()                       ← 确保所有线程可见
        #
        # ┌──────────────────────────────────────────────────────┐
        # │  commit_group / wait_group 机制:                     │
        # │                                                      │
        # │  cp.async 指令是非阻塞的 —— 发出后线程继续执行。     │
        # │  硬件在后台搬数据。我们需要一种方式来"等"数据。     │
        # │                                                      │
        # │  commit_group():                                     │
        # │    将此前所有未提交的 cp.async 打包成一个 "组"。     │
        # │    好比"这一批快递打包发出了"。                     │
        # │                                                      │
        # │  wait_group(N):                                      │
        # │    等待直到未完成的组数 ≤ N。                        │
        # │    wait_group(0) = 等待所有组完成。                  │
        # │    wait_group(1) = 允许 1 组还在路上 (V5 流水线用)。 │
        # │                                                      │
        # │  V4 是单阶段, 所以每次都 wait_group(0) (全等)。     │
        # │  但这个机制是 V5 多阶段流水线的基础:                 │
        # │    - V5 会同时维护多个组 (多个 SMEM stage)           │
        # │    - 一边计算 stage[i], 一边加载 stage[i+1]          │
        # │    - 用 wait_group(N) 来控制"允许几组还没到"        │
        # └──────────────────────────────────────────────────────┘
        # =================================================================
        for k_tile in range(k_tile_count):
            # ---- GMEM → SMEM (★ V4: cp.async 异步拷贝 ★) ----
            #
            # cute.copy 发出 cp.async 指令, 但不等待完成
            # 数据绕过寄存器, 直接从 GMEM 搬到 SMEM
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

            # ★ V4 新增: commit + wait ★
            # 将上面的 cp.async 打包成一个组, 然后等待完成
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)   # 等待所有组完成
            cute.arch.sync_threads()           # 确保所有线程看到 SMEM 数据

            # ---- SMEM → Register → MMA (和 V3 完全一样) ----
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

        # Step 7: Epilogue —— 直接写回 GMEM (和 V3 一样)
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
    """运行 V4 Tensor Core GEMM 并验证结果。"""
    print("=" * 60)
    print("TensorOpGemm V4: cp.async GMEM→SMEM")
    print("=" * 60)
    print(f"问题规模: M={M}, N={N}, K={K}")
    print(f"数据类型: FP16 输入, FP32 累加器, FP16 输出")
    print(f"Tile 大小: bM=128, bN=128, bK=32")
    print(f"MMA 指令: m16n8k16")
    print(f"Atom 布局: 2×2×1 (4 warps, 128 threads)")
    print(f"SMEM 布局: Swizzle(3,3,3) (V2)")
    print(f"SMEM→Reg: ldmatrix (V3)")
    print(f"GMEM→SMEM: cp.async (V4 新增)")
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

    gemm_v4 = TensorOpGemmV4()
    print("\n编译 kernel ...")
    compiled_gemm = cute.compile(gemm_v4, mA, mB, mC)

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
        description="V4: cp.async Tensor Core GEMM (CuTe DSL)"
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
