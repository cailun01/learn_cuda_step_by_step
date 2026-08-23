# 附录：UTCCP 与 Scale Factor 搬运（SM100）

> **关联导读**：[07-heuristics-sm100.md](./07-heuristics-sm100.md)（`get_sf_uttcp_aligned_block_sizes`、TMEM 容量检查）  
> **源码入口**：[`sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp) → [`sm100_fp8_fp4_gemm_1d1d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh) → CuTe [`copy_traits_sm100.hpp`](../../../third-party/cutlass/include/cute/atom/copy_traits_sm100.hpp)

**命名说明**：正确拼写是 **UTCCP**（CuTe/CUTLASS 对 Blackwell `tcgen05.cp` 的命名）。`sm100.hpp` 里函数名 `get_sf_uttcp_aligned_block_sizes` 少了一个 `c`，常量 `num_utccp_aligned_elems` 才是规范写法。下文把 UTCCP 理解为 **SMEM → TMEM 的异步硬件拷贝**。

---

## 1. 它是什么？

**UTCCP** 是 Blackwell（SM100）上 CuTe 对 PTX **`tcgen05.cp`** 的封装：**异步地把数据从 shared memory（SMEM）拷到 tensor memory（TMEM）**。

CuTe 约束（见 `Copy_Traits<SM100_UTCCP_*>`）：

| 端 | 内存 | 描述方式 |
|----|------|----------|
| **源** | SMEM | `smem_desc`（`UMMA::SmemDescriptor`） |
| **目的** | TMEM | TMEM 列地址（如 `kTmemStartColOfSFA`） |

DeepGEMM 里 UTCCP **几乎只用于 block-scaled GEMM 的 scale factor（SF）**：SFA/SFB 经 TMA 进 SMEM 后，再用 UTCCP 搬进 TMEM，供 **block-scaled UMMA**（`tcgen05.mma`）按硬件 layout 读取。

Hopper（SM90）**没有**这条 SMEM→TMEM 路径，因此 SM90 heuristics 也无 UTCCP 对齐逻辑。

---

## 2. 在 GEMM 数据流中的位置

Blackwell block-scaled GEMM 典型 pipeline：

```text
A/B 矩阵：  GMEM ──TMA──► SMEM ──（UMMA load）──► 参与 MMA
Scale factor：GMEM ──TMA──► SMEM ──UTCCP (tcgen05.cp)──► TMEM ──► block-scaled MMA 消费
累加器：     UMMA 结果在 TMEM ──tcgen05.ld──► 寄存器 ──► epilogue 写 GMEM
```

与 TMA 的分工：

| 原语 | 典型路径 | DeepGEMM 主要用途 |
|------|----------|-------------------|
| **TMA** | GMEM → SMEM | A、B 矩阵块；SF 的第一段加载 |
| **UTCCP** | SMEM → TMEM | **SFA / SFB**（scale factor） |
| **tcgen05.ld** | TMEM → 寄存器 | 累加器/epilogue |

数学上 block-scaled GEMM 形如（K 维每 16/32 元素共享一个 scale）：

```text
D[i,j] = C[i,j] + Σ_k (A[i,k] × SFA[i,k/SV]) × (B[j,k] × SFB[j,k/SV])
```

SF 必须在 TMEM 里按 **硬件规定的 layout** 摆放；UTCCP 负责把 SMEM 里 TMA 载入的数据 **转成 TMEM 可消费的 layout**。

---

## 3. CuTe 里的 UTCCP 类型

DeepGEMM 1D1D kernel 常用：

```cpp
using cute_utccp_t = cute::conditional_t<kNumMulticast == 1,
    cute::SM100_UTCCP_4x32dp128bit_1cta,
    cute::SM100_UTCCP_4x32dp128bit_2cta>;
cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
```

| 类型后缀 | 含义 |
|----------|------|
| `4x32dp128bit` | 一次 copy 的原子：4×32 datapath、128bit 宽 |
| `1cta` / `2cta` | 单 CTA 或 2-CTA cluster multicast 版本 |

`sf_desc` 由 `mma::sm100::make_sf_desc(smem_ptr)` 构造；注释写明 UTCCP 默认 **K-major**，且 128b 宽时 K 向 stride 可为 0。

---

## 4. 为什么要求 128 元素对齐？

UTCCP 按 **128 元素为一组** 处理 SF 块（kernel 里 `kNumUTCCPAlignedElems = 128`）。因此：

```cpp
// sm100.hpp
constexpr int num_utccp_aligned_elems = 128;
// MXFP8FP4:
sf_block_m = align(block_m, 128);
sf_block_n = align(block_n, 128);
```

| 场景 | 行为 |
|------|------|
| `block_m = 128` | `sf_block_m = 128`（无需垫） |
| `block_m = 64` | `sf_block_m = 128`（向上对齐，SMEM/TMEM 按 128 粒度预留） |
| BF16 GEMM | 无 block scaling → helper 返回 `{0, 0}` |

**Heuristics 两处用途**（`sm100.hpp`）：

1. **TMEM 容量**（候选 layout 过滤）  
   `tmem_sf_cols = sf_block_m/32 + sf_block_n/32`（MXFP8FP4）  
   要求 `2 * umma_n + tmem_sf_cols ≤ 512`（TMEM 列上限）

2. **SMEM 估算**（`get_pipeline_config`）  
   `smem_sfa_per_stage = sf_block_m * 4`  
   `smem_sfb_per_stage = sf_block_n * 4`（1D1D）

JIT kernel 里编译期常量与之对应：

```61:63:deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    constexpr uint32_t SF_BLOCK_M = math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems);
    constexpr uint32_t SF_BLOCK_N = math::constexpr_align(BLOCK_N, kNumUTCCPAlignedElems);
```

---

## 5. Kernel 内：TMA 之后还要 transpose

TMA 把 SF 载入 SMEM 的布局 **不等于** UTCCP 要求的布局。因此在 `tcgen05.cp` 之前，Dedicated warp 会对每 128 元素组做 **warp 级 transpose**：

```407:417:deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh
        auto utccp_required_smem_warp_transpose = [&](const uint32_t* smem_ptr) {
            // ... ld_shared / st_shared 重排 128 元素 ...
        };
```

流程：`TMA 完成 → full_barrier → transpose（按 stage）→ fence → UTCCP copy → UMMA`。

`tcgen05.cp` 与 `tcgen05.mma` 在同一 **tcgen05 pipeline** 上按发射顺序隐式排序，因此 SF 的 TMEM 写入与 MMA 之间通常不需要额外 barrier（见 Colfax/CUTLASS block-scaling 教程）。

---

## 6. Host 侧：权重 SF 的 UTCCP layout

部分路径在 **Python Host** 预先把 SF 排成 UTCCP 友好 layout，避免 runtime 重排：

```87:93:deep_gemm/mega/__init__.py
def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
```

`transform_weights_for_mega_moe` 对 L1/L2 权重 SF 调用此函数（Mega MoE 路径要求 **INT SF + UTCCP layout**）。这与 kernel 内 smem warp transpose 解决的是 **同一类 layout 约束**，一个在 offline transform、一个在 online pipeline。

---

## 7. 与 SM90 的对照

| 项 | SM90 | SM100 |
|----|------|-------|
| 累加器 | 主要在寄存器（WGMMA） | **TMEM** |
| SF 搬运 | FP8 1D2D 等路径 SF 在 SMEM，无 UTCCP | **SMEM → TMEM（UTCCP）** |
| Heuristics | 无 `get_sf_*_aligned_*` | **128 对齐 + TMEM 列预算** |
| Block scaling | 软件 scale 或不同路径 | **硬件 block-scaled UMMA** |

---

## 8. 自检

- [ ] 能说出 UTCCP 的方向（SMEM → TMEM）及对应 PTX（`tcgen05.cp`）
- [ ] 能区分 TMA 与 UTCCP 在 DeepGEMM 里各搬什么
- [ ] 知道 `align(block_m/n, 128)` 的原因及 BF16 为何返回 `{0,0}`
- [ ] 能解释 `2×umma_n + tmem_sf_cols ≤ 512` 与 SF 的关系
- [ ] 知道 TMA 之后为何还要 smem warp transpose（或 Host 侧 `_transpose_sf_for_utccp`）

---

## 9. 延伸阅读

| 资源 | 内容 |
|------|------|
| [07-heuristics-sm100.md §3](./07-heuristics-sm100.md#3-get_sf_uttcp_aligned_block_sizes) | heuristics 侧对齐 helper |
| [05-phase4-mega-moe.md](../../plan/05-phase4-mega-moe.md) | Mega MoE 权重 SF + UTCCP 转置 |
| NVIDIA CUTLASS Blackwell 文档 | block-scaled GEMM、`tcgen05.mma` / scale factor layout |
| Colfax block-scaling 教程 | `tcgen05.cp`、TMEM SF tile、multicast 到 4 个 warpgroup quadrant |
