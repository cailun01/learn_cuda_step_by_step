// 学习版：把 DeepGEMM `sm90_bf16_gemm.cuh` 钉死成笔记 §3 那一组数。
// 原文件：DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh
// 对照笔记：../kernels/08-sm90-bf16-gemm-flow.md
//
// 砍掉：grouped / batched / cluster multicast / merge stages / C 累加 / MN-major / JIT 模板。
// 留下：TMA Load + full/empty 多 stage + WGMMA SS + STSM + TMA Store + persistent CTA。
// CUTLASS/CuTe/DeepGEMM PTX 抽在本文件前半，不再 #include cutlass。
//
// 路径根：
//   CUTLASS = DeepGEMM/third-party/cutlass/include
//   DG      = DeepGEMM/deep_gemm/include/deep_gemm
#pragma once

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#if !defined(__CUDA_ARCH__)
#include <cstdio>
#include <cstdlib>
#endif

namespace learn_sm90_bf16 {

// ---------------------------------------------------------------------------
// PTX 小工具 / TMA / mbarrier / WGMMA / STSM（出处见各函数上方「来源」）
// ---------------------------------------------------------------------------

// 来源：DG/common/math.cuh  deep_gemm::math::ceil_div
template <typename T>
__host__ __device__ constexpr T ceil_div(T a, T b) {
    return (a + b - 1) / b;
}

// 来源：DG/common/math.cuh  deep_gemm::math::constexpr_align
template <typename T>
__host__ __device__ constexpr T constexpr_align(T a, T b) {
    return ceil_div(a, b) * b;
}

// 来源：CUTLASS/cute/arch/util.hpp  cute::cast_smem_ptr_to_uint
__device__ inline uint32_t cast_smem_ptr(void const* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// 来源：DG/ptx/utils.cuh  deep_gemm::ptx::get_lane_idx
__device__ inline uint32_t get_lane_idx() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    return lane;
}

// 来源：CUTLASS/cute/arch/cluster_sm90.hpp  cute::elect_one_sync
__device__ inline uint32_t elect_one_sync() {
    uint32_t pred = 0, laneid = 0;
    asm volatile(
        "{\n"
        ".reg .b32 %%rx;\n"
        ".reg .pred %%px;\n"
        "     elect.sync %%rx|%%px, %2;\n"
        "@%%px mov.s32 %1, 1;\n"
        "     mov.s32 %0, %%rx;\n"
        "}\n"
        : "+r"(laneid), "+r"(pred)
        : "r"(0xFFFFFFFFu));
    return pred;
}

// 来源：CUTLASS/cute/arch/copy_sm90_desc.hpp  using TmaDescriptor = CUtensorMap
using TmaDescriptor = CUtensorMap;

// 来源：CUTLASS/cute/arch/copy_sm90_desc.hpp  TMA::CacheHintSm90::EVICT_NORMAL
constexpr uint64_t kTmaCacheHintEvictNormal = 0x1000000000000000ull;

// 来源：CUTLASS/cute/arch/copy_sm90_desc.hpp  cute::prefetch_tma_descriptor
__device__ inline void prefetch_tma_descriptor(TmaDescriptor const* desc_ptr) {
    uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
    asm volatile("prefetch.tensormap [%0];" ::"l"(gmem_int_desc) : "memory");
}

// 来源：CUTLASS/cute/arch/copy_sm90_tma.hpp  cute::SM90_TMA_LOAD_2D::copy
// 本配置 swizzle atom = BLOCK_K，DeepGEMM tma::copy 的循环只跑 1 次（DG/common/tma_copy.cuh）
__device__ inline void tma_load_2d(void const* desc_ptr, uint64_t* mbar_ptr, void* smem_ptr,
                                   int32_t crd0, int32_t crd1) {
    uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
    uint32_t smem_int_mbar = cast_smem_ptr(mbar_ptr);
    uint32_t smem_int_ptr = cast_smem_ptr(smem_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%3, %4}], [%2], %5;"
        :
        : "r"(smem_int_ptr), "l"(gmem_int_desc), "r"(smem_int_mbar),
          "r"(crd0), "r"(crd1), "l"(kTmaCacheHintEvictNormal)
        : "memory");
}

// 来源：CUTLASS/cute/arch/copy_sm90_tma.hpp  cute::SM90_TMA_STORE_2D::copy
__device__ inline void tma_store_2d(void const* desc_ptr, void const* smem_ptr,
                                    int32_t crd0, int32_t crd1) {
    uint64_t gmem_int_desc = reinterpret_cast<uint64_t>(desc_ptr);
    uint32_t smem_int_ptr = cast_smem_ptr(smem_ptr);
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
        :
        : "l"(gmem_int_desc), "r"(smem_int_ptr), "r"(crd0), "r"(crd1)
        : "memory");
}

// 来源：CUTLASS/cute/arch/copy_sm90_tma.hpp  cute::tma_store_fence
__device__ inline void tma_store_fence() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// 来源：CUTLASS/cute/arch/copy_sm90_tma.hpp  cute::tma_store_arrive
__device__ inline void tma_store_arrive() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
// 来源：CUTLASS/cute/arch/copy_sm90_tma.hpp  cute::tma_store_wait
template <int Count>
__device__ inline void tma_store_wait() {
    asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(Count) : "memory");
}

// 来源：CUTLASS/cutlass/arch/barrier.h  ClusterBarrier / ClusterTransactionBarrier
struct TransactionBarrier {
    uint64_t barrier_;

    // 来源：barrier.h  ClusterBarrier::init
    __device__ void init(uint32_t arrive_count) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.init.shared::cta.b64 [%1], %0;" ::"r"(arrive_count), "r"(addr));
    }

    // 来源：barrier.h  ClusterBarrier::wait（try_wait.parity 自旋）
    __device__ void wait(uint32_t phase) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        uint32_t ticks = 0x989680;
        asm volatile(
            "{\n\t"
            ".reg .pred P1;\n\t"
            "LAB_WAIT:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
            "@P1 bra DONE;\n\t"
            "bra LAB_WAIT;\n\t"
            "DONE:\n\t"
            "}\n"
            :
            : "r"(addr), "r"(phase), "r"(ticks));
    }

    // 来源：barrier.h  ClusterBarrier::arrive（本 CTA smem）
    __device__ void arrive() const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(addr));
    }

    // 来源：barrier.h  ClusterTransactionBarrier::arrive_and_expect_tx
    __device__ void arrive_and_expect_tx(uint32_t transaction_bytes) const {
        uint32_t addr = cast_smem_ptr(&barrier_);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %0;"
                     ::"r"(transaction_bytes), "r"(addr));
    }
};

// 来源：CUTLASS/cutlass/arch/barrier.h  cutlass::arch::fence_barrier_init
__device__ inline void fence_barrier_init() {
    asm volatile("fence.mbarrier_init.release.cluster;");
}

// 来源：CUTLASS/cutlass/arch/barrier.h  NamedBarrier::sync
// 原版 sync(n, id) 实际 bar.sync 的 id 是 id+6（ReservedNamedBarrierCount）。
// 独立 kernel 没有那些预留，用传入的 id 本身。
__device__ inline void named_barrier_sync(uint32_t num_threads, uint32_t barrier_id) {
    asm volatile("bar.sync %0, %1;" ::"r"(barrier_id), "r"(num_threads));
}

// 来源：CUTLASS/cutlass/arch/reg_reconfig.h  cutlass::arch::warpgroup_reg_alloc
template <uint32_t RegCount>
__device__ inline void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RegCount));
}
// 来源：CUTLASS/cutlass/arch/reg_reconfig.h  cutlass::arch::warpgroup_reg_dealloc
template <uint32_t RegCount>
__device__ inline void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RegCount));
}

// 来源：CUTLASS/cute/arch/mma_sm90_desc.hpp  SM90::GMMA::LayoutType::B128 = 1
constexpr uint32_t kGmmaLayoutB128 = 1;

// 来源：CUTLASS/cute/arch/mma_sm90_desc.hpp  cute::GmmaDescriptor
union GmmaDescriptor {
    uint64_t desc_;
    uint32_t reg32_[2];
    struct {
        uint16_t start_address_ : 14, : 2;
        uint16_t leading_byte_offset_ : 14, : 2;
        uint16_t stride_byte_offset_ : 14, : 2;
        uint8_t : 1, base_offset_ : 3, : 4;
        uint8_t : 6, layout_type_ : 2;
    } bitfield;

    __device__ GmmaDescriptor() : desc_(0) {}
    __device__ operator uint64_t() const { return desc_; }
};

// 来源：DG/mma/sm90.cuh  make_smem_desc / make_gmma_desc（K-major，LBO=0，SBO=8*BK*2）
template <uint32_t BLOCK_MN, uint32_t BLOCK_K>
__device__ inline GmmaDescriptor make_gmma_desc_k_swizzle128(nv_bfloat16* smem_ptr,
                                                             uint32_t mn_idx, uint32_t k_idx) {
    GmmaDescriptor desc;
    auto* p = smem_ptr + mn_idx * BLOCK_K + k_idx;
    desc.bitfield.start_address_ = cast_smem_ptr(p) >> 4;
    desc.bitfield.layout_type_ = kGmmaLayoutB128;
    desc.bitfield.leading_byte_offset_ = 0;
    desc.bitfield.stride_byte_offset_ = (8 * BLOCK_K * sizeof(nv_bfloat16)) >> 4;
    desc.bitfield.base_offset_ = 0;
    return desc;
}

// 来源：DG/mma/sm90.cuh  advance_gmma_desc_lo（K-major 时 stride_k=1）
template <uint32_t BLOCK_K>
__device__ inline uint32_t advance_gmma_desc_lo(uint32_t base, uint32_t mn_idx, uint32_t k_idx) {
    return base + (((mn_idx * BLOCK_K + k_idx) * static_cast<uint32_t>(sizeof(nv_bfloat16))) >> 4u);
}

// 来源：CUTLASS/cute/arch/mma_sm90_gmma.hpp  MMA_64x128x16_F32BF16BF16_SS::fma
// Major::K = 0；ScaleIn::One = 1；ScaleOut 由 scale_d 变 pred
struct WGMMA {
    static constexpr int M = 64;
    static constexpr int N = 128;
    static constexpr int K = 16;
    static constexpr int kNumAccum = 64;  // M*N/128，同 DG/mma/sm90.cuh BF16MMA

    __device__ static void wgmma(uint64_t desc_a, uint64_t desc_b, float* d, bool scale_d) {
        float& d00 = d[0];  float& d01 = d[1];  float& d02 = d[2];  float& d03 = d[3];
        float& d04 = d[4];  float& d05 = d[5];  float& d06 = d[6];  float& d07 = d[7];
        float& d08 = d[8];  float& d09 = d[9];  float& d10 = d[10]; float& d11 = d[11];
        float& d12 = d[12]; float& d13 = d[13]; float& d14 = d[14]; float& d15 = d[15];
        float& d16 = d[16]; float& d17 = d[17]; float& d18 = d[18]; float& d19 = d[19];
        float& d20 = d[20]; float& d21 = d[21]; float& d22 = d[22]; float& d23 = d[23];
        float& d24 = d[24]; float& d25 = d[25]; float& d26 = d[26]; float& d27 = d[27];
        float& d28 = d[28]; float& d29 = d[29]; float& d30 = d[30]; float& d31 = d[31];
        float& d32 = d[32]; float& d33 = d[33]; float& d34 = d[34]; float& d35 = d[35];
        float& d36 = d[36]; float& d37 = d[37]; float& d38 = d[38]; float& d39 = d[39];
        float& d40 = d[40]; float& d41 = d[41]; float& d42 = d[42]; float& d43 = d[43];
        float& d44 = d[44]; float& d45 = d[45]; float& d46 = d[46]; float& d47 = d[47];
        float& d48 = d[48]; float& d49 = d[49]; float& d50 = d[50]; float& d51 = d[51];
        float& d52 = d[52]; float& d53 = d[53]; float& d54 = d[54]; float& d55 = d[55];
        float& d56 = d[56]; float& d57 = d[57]; float& d58 = d[58]; float& d59 = d[59];
        float& d60 = d[60]; float& d61 = d[61]; float& d62 = d[62]; float& d63 = d[63];
        int32_t scale_D = scale_d ? 1 : 0;
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "setp.ne.b32 p, %66, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
            " %8,  %9,  %10, %11, %12, %13, %14, %15, "
            " %16, %17, %18, %19, %20, %21, %22, %23, "
            " %24, %25, %26, %27, %28, %29, %30, %31, "
            " %32, %33, %34, %35, %36, %37, %38, %39, "
            " %40, %41, %42, %43, %44, %45, %46, %47, "
            " %48, %49, %50, %51, %52, %53, %54, %55, "
            " %56, %57, %58, %59, %60, %61, %62, %63},"
            " %64, %65, p, %67, %68, %69, %70;\n"
            "}\n"
            : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03),
              "+f"(d04), "+f"(d05), "+f"(d06), "+f"(d07),
              "+f"(d08), "+f"(d09), "+f"(d10), "+f"(d11),
              "+f"(d12), "+f"(d13), "+f"(d14), "+f"(d15),
              "+f"(d16), "+f"(d17), "+f"(d18), "+f"(d19),
              "+f"(d20), "+f"(d21), "+f"(d22), "+f"(d23),
              "+f"(d24), "+f"(d25), "+f"(d26), "+f"(d27),
              "+f"(d28), "+f"(d29), "+f"(d30), "+f"(d31),
              "+f"(d32), "+f"(d33), "+f"(d34), "+f"(d35),
              "+f"(d36), "+f"(d37), "+f"(d38), "+f"(d39),
              "+f"(d40), "+f"(d41), "+f"(d42), "+f"(d43),
              "+f"(d44), "+f"(d45), "+f"(d46), "+f"(d47),
              "+f"(d48), "+f"(d49), "+f"(d50), "+f"(d51),
              "+f"(d52), "+f"(d53), "+f"(d54), "+f"(d55),
              "+f"(d56), "+f"(d57), "+f"(d58), "+f"(d59),
              "+f"(d60), "+f"(d61), "+f"(d62), "+f"(d63)
            : "l"(desc_a), "l"(desc_b),
              "r"(scale_D), "n"(1), "n"(1), "n"(0), "n"(0));
    }
};

// 来源：DG/ptx/wgmma.cuh  deep_gemm::ptx::warpgroup_arrive
__device__ inline void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
// 来源：DG/ptx/wgmma.cuh  warpgroup_commit_batch
__device__ inline void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
// 来源：DG/ptx/wgmma.cuh  warpgroup_fence_operand
__device__ inline void warpgroup_fence_operand(float& reg) {
    asm volatile("" : "+f"(reg) :: "memory");
}
// 来源：DG/ptx/wgmma.cuh  warpgroup_wait
template <int N>
__device__ inline void warpgroup_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

// 来源：DG/ptx/ld_st.cuh  deep_gemm::ptx::SM90_U32x2_STSM_N::copy
__device__ inline void stsm_x2(nv_bfloat162 src0, nv_bfloat162 src1, void* smem_dst) {
    uint32_t s0 = *reinterpret_cast<uint32_t*>(&src0);
    uint32_t s1 = *reinterpret_cast<uint32_t*>(&src1);
    asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n"
                 ::"l"(__cvta_generic_to_shared(smem_dst)), "r"(s0), "r"(s1));
}

// ---------------------------------------------------------------------------
// 钉死配置
// 对应 ../kernels/08-sm90-bf16-gemm-flow.md 「§3. 钉死一组数」
// ---------------------------------------------------------------------------
// 一个 CTA 一次算的输出 tile：D 的 BM×BN 块。也是 WGMMA 的 M（64）。
constexpr uint32_t BLOCK_M = 64;
// 输出 tile 的 N。一条 MMA_64x128x16 正好覆盖整宽。
constexpr uint32_t BLOCK_N = 128;
// K 维一次搬/算多长。一个 k-block = 一条 TMA + 4 条 wgmma（64/16）。
constexpr uint32_t BLOCK_K = 64;
// smem 环形缓冲格数。A/B 各 4 格；K=512 时 8 个 k-block 绕两圈。
constexpr uint32_t kNumStages = 4;
// Math 侧线程数 = 1 个 warpgroup（4 warp），一起发 WGMMA。
constexpr uint32_t kNumMathThreads = 128;
// TMA 侧也占 128 线程，只为 setmaxnreg 对齐 4 warp；真正发 TMA 的是 warp 6 的 1 条线程。
constexpr uint32_t kNumTMAThreads = 128;
// CTA 总线程。__launch_bounds__(256, 1)：每 SM 只驻 1 个 CTA。
constexpr uint32_t kNumThreads = kNumMathThreads + kNumTMAThreads;  // 256
// TMA/WGMMA 的 smem swizzle 宽度（字节）。128B = 本配置 inner 维一整行 BF16。
// A/B：K-major，inner = BLOCK_K，64×2 = 128。D：N 连续，inner = BLOCK_N，128×2 = 256，
// 装不下 128B atom，所以 Store 沿 N 切成 2 次（每次 box inner = 64 个 BF16）。
constexpr uint32_t kSwizzleAMode = 128;  // BLOCK_K * sizeof(bf16)
constexpr uint32_t kSwizzleBMode = 128;
constexpr uint32_t kSwizzleDMode = 128;  // 不是 BLOCK_N*2，是 TMA 选的最大合法档

using Barrier = TransactionBarrier;
// MMA_64x128x16：一条 wgmma 沿 K 走 16；每线程 accum[64]
static_assert(WGMMA::M == 64 && WGMMA::N == 128 && WGMMA::K == 16);
static_assert(WGMMA::kNumAccum == 64);

constexpr uint32_t SMEM_D_SIZE = constexpr_align(
    BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)), 1024u);
constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(nv_bfloat16);  // 8 KB
constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(nv_bfloat16);  // 16 KB
constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * 2 * sizeof(Barrier);

inline constexpr uint32_t smem_bytes() {
    return SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) + SMEM_BARRIER_SIZE;
}

// Persistent：tile 编号 = iter * gridDim.x + blockIdx.x（原 Scheduler 用编译期 kNumSMs）
struct Scheduler {
    int current_iter = -1;
    uint32_t num_m_blocks, num_n_blocks, num_blocks, current_shape_k;

    __device__ Scheduler(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k)
        : num_m_blocks(ceil_div(shape_m, BLOCK_M)),
          num_n_blocks(ceil_div(shape_n, BLOCK_N)),
          num_blocks(num_m_blocks * num_n_blocks),
          current_shape_k(shape_k) {}

    // 线性下标。原版还有 8/16 L2 swizzle，不影响正确性，学习版先不绕。
    __device__ bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const uint32_t next = (++current_iter) * gridDim.x + blockIdx.x;
        if (next >= num_blocks)
            return false;
        m_block_idx = next / num_n_blocks;
        n_block_idx = next % num_n_blocks;
        return true;
    }
};

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
// 一条 CTA 里两拨人同时转（不是一条调用链）：
//   TMA 侧：GMEM A/B --TMA Load--> smem_a/b[stage]
//   Math 侧：smem --WGMMA--> accum --STSM--> smem_d --TMA Store--> GMEM D
// 同一格 smem 上用 full/empty 握手：TMA 填完敲 full，Math 用完敲 empty。
//
// persistent：Host grid = SM 数，不是 tile 数。每 CTA 用 Scheduler 反复领 (m,n)。
// 例题 M=N=256 → 8 块 tile；K=512 → 每块 8 个 k-block，绕 4 格 stage 两圈。
//
// 256 线程 = 8 warp。主循环只盯 warp 6（发 TMA）和 warp 0–3（WGMMA）。
//   warp 0–3  Math     4 warp 一个 warpgroup，一起发 WGMMA + 写回
//   warp 4    Prefetch prologue：1 条线程把 tensormap 拉进 cache
//   warp 5    Barrier  prologue：1 条线程 init 两排 mbarrier
//   warp 6    TMA Load 主循环唯一发拷贝的 1 条线程（硬件 DMA，32 人重复发是浪费）
//   warp 7    占位     只减自己的寄存器上限，好让 Math 侧 alloc 到 248
//
// __launch_bounds__(256, 1)：每 SM 只驻 1 个 CTA，编译器才敢把寄存器分满。
// __grid_constant__：三份 tensormap 整 grid 共享，不占 per-thread 参数空间。
__global__ void __launch_bounds__(kNumThreads, 1)
sm90_bf16_gemm_learn(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                     const __grid_constant__ TmaDescriptor tensor_map_a,
                     const __grid_constant__ TmaDescriptor tensor_map_b,
                     const __grid_constant__ TmaDescriptor tensor_map_cd) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // 全 warp 同一份编号，避免各 lane 自己算 threadIdx.x/32 时 diverged move。
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = get_lane_idx();

    // ---- prologue：进 while 之前整 CTA 做一次（笔记 §7.2）----

    // tensormap 是 128B 的 CUtensorMap，TMA 指令每次都要读。
    // 先 prefetch 进近层 cache，第一次 cp.async.bulk.tensor 才不会冷 miss。
    // elect_one_sync：当前 warp 32 人里只选 1 人真正发指令。
    if (warp_idx == kNumMathThreads / 32 && elect_one_sync()) {
        prefetch_tma_descriptor(&tensor_map_a);
        prefetch_tma_descriptor(&tensor_map_b);
        prefetch_tma_descriptor(&tensor_map_cd);
    }
    __syncwarp();

    // 动态 smem，1024B 对齐：128B swizzle 的 WGMMA 描述符要求矩阵起点 1024B 对齐，
    // 这样 base_offset 才能为 0。布局从低到高：
    //   smem_d          16 KB   写回中转（一块 64×128 BF16）
    //   smem_a[0..3]    32 KB   A 的 4 格环形缓冲，每格 64×64×2 = 8 KB
    //   smem_b[0..3]    64 KB   B 的 4 格，每格 128×64×2 = 16 KB
    //   full[0..3] | empty[0..3]  每格一对 mbarrier，不是数据队列
    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    auto smem_d = reinterpret_cast<nv_bfloat16*>(smem_buffer);
    // A/B 各 4 格，地址 = 固定基址 + i * 每格大小。DeepGEMM 原版用 PatternVisitor 让 smem_a[i]
    // 看起来像数组；这里用 lambda 同一件事：按 stage 现算指针，不先存 4 个指针。
    // 调用写 smem_a(stage_idx)，公式只写一次，避免 TMA/Math 两侧手算偏移对不上。
    auto smem_a = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    };
    auto smem_b = [&](uint32_t i) {
        return reinterpret_cast<nv_bfloat16*>(
            smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    };

    auto* barrier_start = reinterpret_cast<Barrier*>(
        smem_buffer + SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto full_barriers = [&](uint32_t i) { return barrier_start + i; };
    auto empty_barriers = [&](uint32_t i) { return barrier_start + kNumStages + i; };

    // 两排 mbarrier 的语义（下标 i 对同一格 smem_a/b[i]）：
    //   full[i]  「这格已经有数据」—— TMA arrive，Math wait
    //   empty[i] 「这格已经算完、可以再搬」—— Math arrive，TMA wait
    // init(N) = 要凑满 N 次 arrive 才翻转相位。
    //   full 只等 TMA 那 1 次 arrive_and_expect_tx（外加硬件把 expect_tx 字节减到 0）
    //   empty 等 4 个 math warp 各 arrive 一次（每个 warp 只 lane 0 敲）
    // fence_barrier_init：让异步代理看见刚 init 的 barrier，再 __syncthreads 全 CTA 对齐。
    if (warp_idx == kNumMathThreads / 32 + 1 && elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++i) {
            full_barriers(i)->init(1);
            empty_barriers(i)->init(kNumMathThreads / 32);
        }
        fence_barrier_init();
    }
    __syncthreads();

    // TMA 几乎不用寄存器（一条线程点火，硬件搬）；Math 要养 accum[64] + STSM。
    // setmaxnreg 必须 4 warp 一组，所以 TMA 侧占满 128 线程只为合法地改配额。
    // dealloc/alloc 是 CTA 内重新划分预算，不是把寄存器「送给」某个线程。
    constexpr uint32_t kNumTMARegisters = 48;
    constexpr uint32_t kNumMathRegisters = 248;

    cudaGridDependencySynchronize();  // 和前一个 grid 在 SM 级重叠（PDL）；没用 PDL 时是空操作

    uint32_t m_block_idx = 0, n_block_idx = 0;
    auto scheduler = Scheduler(shape_m, shape_n, shape_k);

    // pipeline 状态：stage_idx = 当前用哪一格（0..3 环形），phase = 这一圈的奇偶。
    // mbarrier.wait(phase) 等的是「这一相」的 arrive；同一格复用时必须换相，
    // 否则会把上一圈的 arrive 当成这一圈已经完成。
    //
    // K=512 时 8 个 k-block 绕两圈（笔记 §8）：
    //   k-block  0  1  2  3    4  5  6  7
    //   stage    0  1  2  3    0  1  2  3
    //   phase    0  0  0  0    1  1  1  1    ← 只有绕回 stage 0 才翻
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = (stage_idx == kNumStages - 1) ? 0 : stage_idx + 1;
        phase ^= (stage_idx == 0);
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // ================================================================
        // TMA 侧：warp 4–7
        // 先全体 dealloc 到 48。主循环里只有 warp 6 的 1 条线程进 while；
        // 其余 127 人空转，存在是为了 setmaxnreg 对齐 + prologue 分工。
        // ================================================================
        warpgroup_reg_dealloc<kNumTMARegisters>();

        if (warp_idx == kNumMathThreads / 32 + 2 && elect_one_sync()) {
            // 必须和 Math 侧同样推进 Scheduler。漏推一次，两边会对不上同一块 (m,n)。
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                const uint32_t num_k_blocks = ceil_div(scheduler.current_shape_k, BLOCK_K);
                // 第三段写 advance_pipeline：这个 k-block 做完再转下一格 / 下一相。
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // 等 Math 释放这格。wait 的相位是 phase^1：
                    //   第一圈 phase=0，等相位 1；barrier 刚 init 完视为「已空」，立刻过
                    //   第二圈 phase=1，等相位 0 = Math 第一圈用完后敲的那次 arrive
                    empty_barriers(stage_idx)->wait(phase ^ 1);

                    // 逻辑坐标：这块 tile 左上角 (m,n)，加上当前 K 条带。
                    // TMA 描述符是 K-major 2D：crd0=inner=K，crd1=outer=M 或 N。
                    const uint32_t m_idx = m_block_idx * BLOCK_M;
                    const uint32_t n_idx = n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    auto& full_barrier = *full_barriers(stage_idx);
                    // 一条线程点火，拷贝引擎自己把整块 tile 搬进这一格 smem。
                    // mbar 传进去：硬件每写完若干字节就 complete_tx，减 expect_tx 计数。
                    tma_load_2d(&tensor_map_a, &full_barrier.barrier_, smem_a(stage_idx), k_idx, m_idx);
                    tma_load_2d(&tensor_map_b, &full_barrier.barrier_, smem_b(stage_idx), k_idx, n_idx);
                    // 声明「还要等 8KB+16KB 写完」。arrive 本身 + 字节减到 0，full.wait 才过。
                    // 发出后本线程立刻去下一格，不在这里空等搬完——延迟藏在 4 格缓冲里。
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
                }
            }
        }
    } else {
        // ================================================================
        // Math 侧：warp 0–3，一个 128 线程 warpgroup，4 个 warp 必须齐步发 WGMMA
        // ================================================================
        warpgroup_reg_alloc<kNumMathRegisters>();

        // 本配置只有 1 个 math warpgroup，math_wg_idx 恒为 0。
        // 描述符对着 stage 0 的 smem 建一次；换格 / 换 K 小步只改低 32 位（地址）。
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        auto a_desc = make_gmma_desc_k_swizzle128<BLOCK_M, BLOCK_K>(smem_a(0), math_wg_idx * WGMMA::M, 0);
        auto b_desc = make_gmma_desc_k_swizzle128<BLOCK_N, BLOCK_K>(smem_b(0), 0, 0);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            // 每线程 64 个 FP32：输出 64×128 分给 128 线程。循环里一律 scale_d=1，
            // 从第 2 个 k-block 起往已有结果上累加，所以这里必须先清零。
            float accum[WGMMA::kNumAccum] = {0};

            const uint32_t num_k_blocks = ceil_div(scheduler.current_shape_k, BLOCK_K);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // 描述符地址单位是 16B。换到第 i 格 = 基址 + i * (每格字节 / 16)。
                const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                full_barriers(stage_idx)->wait(phase);  // 等 TMA 把这一格搬完（含 expect_tx 减到 0）

                // WGMMA 在 async proxy 里跑，必须按 arrive → 发一批 mma → commit → wait。
                // fence_operand：阻止编译器把 accum 的读写挪过异步边界。
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    warpgroup_fence_operand(accum[i]);
                warpgroup_arrive();

                // 一条 MMA_64x128x16 沿 K 只走 16；一个 k-block 是 BK=64 → 4 条 SS wgmma。
                // 4 条共用同一 accum，中间不必再 wait；一次 commit 打成一组。
                #pragma unroll
                for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++k) {
                    a_desc.reg32_[0] = advance_gmma_desc_lo<BLOCK_K>(a_desc_base_lo, 0, k * WGMMA::K);
                    b_desc.reg32_[0] = advance_gmma_desc_lo<BLOCK_K>(b_desc_base_lo, 0, k * WGMMA::K);
                    WGMMA::wgmma(a_desc, b_desc, accum, 1);
                }
                warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                    warpgroup_fence_operand(accum[i]);
                warpgroup_wait<0>();  // 0 = 等到飞行中的 wgmma group 清零再往下

                // 4 个 math warp × 各 lane 0 敲 1 次 = empty 的 init(4)。
                // 敲完 TMA 才能覆写这格；此时 TMA 多半已经在填 s+1。
                if (lane_idx == 0)
                    empty_barriers(stage_idx)->arrive();
            }

            // ---- epilogue：整块 tile 的 K 都累进 accum 之后才写回，不在每圈 MMA 后面 ----
            // 通路：accum(FP32) → 收成 BF16 → STSM 写 smem_d → TMA Store 写 GMEM D
            // Store 走 bulk-group，不走 full/empty。完成跟踪：arrive 提交组，wait<0> 等清零。
            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode / kNumElemBytes;  // 64：一次 Store 的 N 宽
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;               // 16：每个 math warp 负责的行
            constexpr uint32_t kNumWGMMAStoreThreads = 128;

            // persistent：下一块还要用同一块 smem_d。先等上一块的 TMA Store 飞完，再覆盖。
            // 发 Store 的只有 2 条线程（见下面沿 N 切 2 次），所以只它们 wait。
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
                tma_store_wait<0>();
            named_barrier_sync(kNumWGMMAStoreThreads, 0);  // 全体 math 对齐后再 STSM

            // STSM：按 WGMMA fragment 布局把寄存器小矩阵写入 smem，比逐元素 st.shared 对齐。
            // 地址里的 col ^= row 是 128B swizzle，把相邻 lane 错开到不同 bank，消 bank conflict。
            // TMA Store 按同一 swizzle 自动反解成逻辑 [M,N]。公式细节见笔记 §2，这里先当黑盒。
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++i) {
                constexpr uint32_t kNumBankGroupBytes = 16;
                const uint32_t atom_offset = i / (TMA_D_BLOCK_N / 8);
                const uint32_t in_atom_offset = i % (TMA_D_BLOCK_N / 8);
                const uint32_t row = in_atom_offset / 8 + lane_idx;
                uint32_t col = in_atom_offset;
                col ^= row % (kSwizzleDMode / 16);

                uint8_t* smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +
                    warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode) +
                    atom_offset * BLOCK_M * kSwizzleDMode +
                    row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;

                // 4 个 FP32 → 2 个 nv_bfloat162（各装 2 个 BF16）→ stmatrix.x2 一次写 4 个 BF16
                stsm_x2(
                    __float22bfloat162_rn({accum[i * 4 + 0], accum[i * 4 + 1]}),
                    __float22bfloat162_rn({accum[i * 4 + 2], accum[i * 4 + 3]}),
                    smem_ptr);
            }
            tma_store_fence();  // STSM 走的 shared proxy，TMA Store 走 async proxy，中间要 fence
            named_barrier_sync(kNumWGMMAStoreThreads, 0);

            // D 的 N 连续：128 个 BF16 = 256B，超过 128B swizzle atom，所以沿 N 切成 2 次。
            // thread 0 写 n 偏移 0..63，thread 1 写 64..127。坐标是全局 (n, m)，map 是 tensor_map_cd。
            const uint32_t m_idx = m_block_idx * BLOCK_M;
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                const uint32_t in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto* smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                tma_store_2d(&tensor_map_cd, smem_ptr,
                             n_block_idx * BLOCK_N + in_block_n_offset, m_idx);
                tma_store_arrive();  // 提交当前 bulk-group；真正写完由下一块开头的 wait<0> 等
            }
            __syncwarp();
            // 不 return：再进 while 领下一块。(stage, phase) 接着转，不重置。
        }
    }
#else
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("sm90_bf16_gemm_learn 只支持 sm_90a\n");
#endif
}

// ---------------------------------------------------------------------------
// Host：用 cuTensorMapEncodeTiled 编三份 TMA 描述符
// 对应 DeepGEMM `runtime_utils.hpp` 的 make_tma_2d_desc / make_tma_a/b/cd_desc
// ---------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__)
inline void check_cu(CUresult err, const char* what, const char* file, int line) {
    if (err != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(err, &name);
        std::fprintf(stderr, "CUDA driver error %s at %s:%d (%s)\n",
                     name ? name : "?", file, line, what);
        std::exit(1);
    }
}
#define LEARN_CU_CHECK(expr) learn_sm90_bf16::check_cu((expr), #expr, __FILE__, __LINE__)

// K-major 2D：inner = K（连续），outer = M 或 N。
// swizzle != 0 时，TMA box 的 inner 被收成 swizzle/elem_size（A/B 都是 64）。
inline CUtensorMap make_tma_2d(void* ptr,
                               int gmem_inner, int gmem_outer,
                               int smem_inner, int smem_outer,
                               int outer_stride_elem,
                               int swizzle_mode_bytes) {
    constexpr int kElem = 2;  // BF16
    if (swizzle_mode_bytes != 0)
        smem_inner = swizzle_mode_bytes / kElem;

    CUtensorMap map{};
    const cuuint64_t gmem_dims[2] = {static_cast<cuuint64_t>(gmem_inner),
                                     static_cast<cuuint64_t>(gmem_outer)};
    const cuuint32_t smem_dims[2] = {static_cast<cuuint32_t>(smem_inner),
                                     static_cast<cuuint32_t>(smem_outer)};
    const cuuint64_t gmem_strides[1] = {static_cast<cuuint64_t>(outer_stride_elem * kElem)};
    const cuuint32_t elem_strides[2] = {1, 1};

    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
    if (swizzle_mode_bytes == 32) swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
    else if (swizzle_mode_bytes == 64) swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
    else if (swizzle_mode_bytes == 128) swizzle = CU_TENSOR_MAP_SWIZZLE_128B;

    LEARN_CU_CHECK(cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2, ptr, gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

inline CUtensorMap make_tma_a(void* a, int M, int K) {
    return make_tma_2d(a, K, M, BLOCK_K, BLOCK_M, K, kSwizzleAMode);
}

inline CUtensorMap make_tma_b(void* b, int N, int K) {
    return make_tma_2d(b, K, N, BLOCK_K, BLOCK_N, K, kSwizzleBMode);
}

// D 是 [M, N]、N 连续。swizzle 把 box inner 收成 64，所以 kernel 沿 N 发 2 次 Store。
inline CUtensorMap make_tma_d(void* d, int M, int N) {
    return make_tma_2d(d, N, M, BLOCK_N, BLOCK_M, N, kSwizzleDMode);
}
#endif  // !__CUDA_ARCH__

}  // namespace learn_sm90_bf16
