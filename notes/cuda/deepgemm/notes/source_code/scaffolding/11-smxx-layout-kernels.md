# 1.2 Layout / Scaling Factor（4/6）：`smxx_layout.cuh` 逐 kernel 精读

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 4 项  
> **源码（Device）**：[`deep_gemm/include/deep_gemm/impls/smxx_layout.cuh`](../../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh)  
> **Host JIT 与 launch**：[`csrc/jit_kernels/impls/smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) — 导读 [10-smxx-layout-jit.md](./10-smxx-layout-jit.md)  
> **前置**：[08-utils-layout.md §6.2](./08-utils-layout.md#62-tma_stride_check--true)（目标 MN-major stride）、[09-apis-layout.md](./09-apis-layout.md)（何时选哪个 kernel）、[K/MN-major 背景](../kernels/02-major-k-mn-vs-row-column-major.md)（与 row/column-major 对照）

---

## 0. 问题背景：为什么需要 layout kernel？

DeepGEMM 做 **FP8/FP4 block-scaled GEMM** 时，除了矩阵 `A/B`，还有 **scaling factor（SF，scale）**。量化（如 `per_token_cast_to_fp8`）后 SF 通常是 **FP32**，形状为「每 `gran_k` 个 K 元素一个 scale」，在 M/N 维上按 recipe 的 `gran_mn` 分块（见 [08 §5](./08-utils-layout.md#5-get_default_recipe)）。

GEMM kernel 内部用 **TMA** 从 global memory 读 SF。TMA 对 **stride / 对齐** 有硬要求；DeepGEMM 还约定 SF 为 **MN-major**（MN 维连续，K 维 stride = TMA 对齐后的 `mn`）。详见 [08 §6.2](./08-utils-layout.md#62-tma_stride_check--true)。

上游算子产出的 SF 往往是 **PyTorch contiguous**：最后一维 K 连续，等价于 **row-major `(mn, sf_k)` per group**，**不符合** TMA 的读法。因此在 GEMM dispatch 前必须做 **layout 变换**——`smxx_layout.cuh` 里的三个 kernel 就是干这件事的；**它们不是 GEMM**，不做 MMA。

```text
[量化产出]  FP32 SF，contiguous，shape (G, mn, sf_k)
       ↓  layout transform（本篇三个 kernel，经 smxx_layout.hpp JIT launch）
[TMA 期望]  MN-major + TMA 对齐 stride（SM100 还要 UE8M0 pack 成 int32）
       ↓
SM90 / SM100 GEMM kernel 用 TMA load SF
```

正常调用 `fp8_gemm_*` 时，C++ 的 [`transform_sf_into_required_layout`](../../../csrc/apis/layout.hpp) 会按架构 + recipe **自动**选路径；单独测 layout 才在 Python 里直接调 `get_mn_major_*`（见 [12-utils-layout-py.md](./12-utils-layout-py.md)）。

### 0.1 SM90 vs SM100：两条不同的 SF 形态

| 架构 | SF 进 GEMM 时的 dtype / 形态 | layout 变换要做什么 |
|------|-------------------------------|---------------------|
| **SM90** | 仍是 **FP32** | **转置 + TMA 对齐** → MN-major FP32 |
| **SM100** | **`torch.int`**，每个 int32 含 **4 个 UE8M0**（8-bit 指数） | **转置（若需要）+ 沿 K 维 4:1 pack** → MN-major INT |

**UE8M0**：scale 已是 2 的幂（尾数为零）时，只保留 float 的 **8-bit 指数**；4 个 scale 压进 1 个 `int32`，省带宽并匹配 SM100 block-scaled 硬件。Python 侧 `ceil_to_ue8m0` 见 [`deep_gemm/utils/math.py`](../../../deep_gemm/utils/math.py)；device pack 位布局见本篇 §3。

### 0.2 三个 kernel 怎么选？（看「你手里的 SF 长什么样」）

| 你手里的 SF | 要变成 | 用的 kernel | 典型场景 |
|-------------|--------|-------------|----------|
| contiguous **FP32** | MN-major **FP32** | `transpose_fp32` | SM90，recipe `(1,128)` 等 |
| contiguous **FP32** | MN-major **INT** UE8M0 | `transpose_and_pack_fp32_into_ue8m0` | SM100，刚从量化拿到、尚未 MN-major |
| 已 **MN-major** FP32，或 K-grouped `(Σ sf_k, mn)` | MN-major **INT** | `pack_fp32_into_ue8m0` | SM100，layout 已对只差 pack；或多 group 不同 K |

**一句话**：

- **SM90**：SF 保持 FP32 → 主要是 **转置成 TMA 要的 MN-major** → `transpose_fp32`
- **SM100**：SF 要变成 **packed UE8M0 INT** → contiguous 输入走 **转置+pack 合一**；已 MN-major 或 K-grouped 走 **只 pack**

Host 分支决策见 [10 §4](./10-smxx-layout-jit.md#4-四个-host-入口) 与 [10 §6 流程图](./10-smxx-layout-jit.md#6-决策流get_mn_major_tma_aligned_packed_ue8m0_tensor)。

---

## 1. 三个 kernel 各解决什么？（速查表）

读完 [§0](#0-问题背景为什么需要-layout-kernel) 后，用下表与 Host 入口对照源码：

| Kernel | 输入 gmem layout | 输出 | Host 入口 |
|--------|------------------|------|-----------|
| `transpose_fp32` | contiguous FP32 `(G, mn, sf_k)` | MN-major FP32 | `get_mn_major_tma_aligned_tensor` |
| `transpose_and_pack_fp32_into_ue8m0` | contiguous FP32 | MN-major **INT**（4×UE8M0 / word） | `get_mn_major_tma_aligned_packed_ue8m0_tensor`（contiguous 分支） |
| `pack_fp32_into_ue8m0` | **已 MN-major** FP32；或 K-grouped `(Σ sf_k, mn)` | MN-major INT | 同上（非 contiguous 且 `mn%4==0`）；`get_k_grouped_*` |

**共性**：

- 开头 `cudaGridDependencySynchronize()` — layout kernel 常作为 **dependent grid** 接在前序 kernel 之后（PDL / grid dependency；见 [10 §5](./10-smxx-layout-jit.md#5-device-kernel-摘要cuh)）。
- **`SF_K` / `BLOCK_*` 为编译期常量** — 由 Host JIT 填入，不同 `sf_k` 产生不同 cubin。
- UE8M0 路径 **始终沿 K 维 4:1 pack**（文件 L52 注释）。

依赖头文件：

| 头文件 | 用途 |
|--------|------|
| `common/math.cuh` | `align`、`ceil_div`、`constexpr_ceil_div` |
| `common/utils.cuh` | `Vectorized<kNumBytes>::vec_t` — 按行宽选 `uint4`/`uint2`/`uint32` 向量类型 |
| `ptx/ld_st.cuh` | `ptx::ld_shared` / `st_shared` — 绕过部分 smem 访问限制、统一向量化 |
| `ptx/utils.cuh` | `get_lane_idx()` |

---

## 2. 目标 layout 与索引公式

### 2.1 MN-major（TMA 读 SF 的约定）

对 shape `(G, mn, sf_k)` 或 `(G, mn, packed_sf_k)`：

| 维 | stride 目标 |
|----|-------------|
| MN（`-2`） | `1` |
| K / packed-K（`-1`） | `tma_aligned_mn = get_tma_aligned_size(mn, elem_size)` |

**线性下标**（单 group、忽略 batch stride）：

```text
out[mn_idx, k_idx]  →  gmem[k_idx * tma_aligned_mn + mn_idx]
```

INT packed 时 `k_idx ∈ [0, packed_sf_k)`，`elem_size = 4`（一个 int32 含 4 个 UE8M0）。

### 2.2 输入 contiguous FP32（前两个 kernel）

Host 保证 `batched_sf.is_contiguous()`，逻辑 shape `(G, mn, sf_k)`，PyTorch 存储等价于：

```text
sf[group, mn_idx, sf_k_idx]  →  base + group * (mn * sf_k) + mn_idx * sf_k + sf_k_idx
```

即 **行 = MN，列 = K**（row-major `(mn, sf_k)` per group）。

### 2.3 输入 MN-major FP32（`pack_fp32_into_ue8m0`）

Host 断言 `stride(1)==1, stride(2)==mn`（3D batch 视图）：

```text
sf[sf_k_idx, mn_idx]  →  base + sf_k_idx * mn + mn_idx
```

K 为 **外维**，MN **内维连续** — 与 2.1 输出 layout 一致，只是 dtype 仍为 FP32、尚未 pack。

---

## 3. UE8M0 pack 位布局（三 kernel 共用）

Python 侧语义（[`deep_gemm/utils/math.py`](../../../deep_gemm/utils/math.py)）：

1. `ceil_to_ue8m0`：把 scale 提到 **2 的幂**，尾数清零 → float 的 bit `[22:0]` 为 0。
2. pack：取 **8-bit 指数域** `(float_bits >> 23) & 0xFF`（正数时即 exponent）。

Device 上 4 个 FP32（已 UE8M0）压进 1 个 `uint32`：

```102:105:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
        packed |= (values[0] >> 23u);
        packed |= (values[1] >> 15u);
        packed |= (values[2] >>  7u);
        packed |= (values[3] <<  1u);
```

| 源 float | 指数在 `uint32` 中的位置 |
|----------|---------------------------|
| `values[0]` | bits `[7:0]` |
| `values[1]` | bits `[15:8]` |
| `values[2]` | bits `[23:16]` |
| `values[3]` | bits `[31:24]`（`<<1` 把 `>>23` 的结果移到高字节） |

与 Host fallback `get_mn_major_tma_aligned_packed_ue8m0_tensor_torch`（先 `>>23` 到 `uint8` 再 view 成 `int32`）**bit 级一致**；[`tests/test_layout.py`](../../../tests/test_layout.py) 用 `torch.equal` 验证。

---

## 4. `transpose_fp32` — SM90 FP32 转置

### 4.1 模板参数与 launch

```10:11:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
template <uint32_t kNumThreads, uint32_t BLOCK_MN, uint32_t SF_K,
          uint32_t PADDED_SF_K = SF_K + (1 - (SF_K % 2))>
```

| 参数 | Host 取值 | 含义 |
|------|-----------|------|
| `kNumThreads` | 512 | block 线程数 |
| `BLOCK_MN` | 64 | 每个 block 处理的 MN 行数 |
| `SF_K` | 运行时 `sf_k` | K 块数（编译期常量） |
| `PADDED_SF_K` | `sf_k` 为奇数时 +1 | smem **行 stride** 凑偶，减轻 bank conflict |

Host launch（[`smxx_layout.hpp` L130–139](../../../csrc/jit_kernels/impls/smxx_layout.hpp)）：

```text
grid  = (ceil_div(mn, 64), num_groups)
block = 512
smem  = 64 * PADDED_SF_K * 4  bytes
```

### 4.2 Grid 与指针偏移

```20:26:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    const auto in_block_mn = min(BLOCK_MN, mn - blockIdx.x * BLOCK_MN);
    const auto tma_aligned_mn = math::align<uint32_t>(mn, kNumTMAAlignedElems);
    ...
    sf = sf + static_cast<uint64_t>(blockIdx.y) * mn * SF_K;
    out = out + static_cast<uint64_t>(blockIdx.y) * tma_aligned_mn * SF_K;
    const auto& local_sf = reinterpret_cast<const in_vec_t*>(sf + static_cast<uint64_t>(blockIdx.x) * (BLOCK_MN * SF_K));
```

- **`blockIdx.y`**：batch / group 维。
- **`blockIdx.x`**：MN 方向 tile；尾块 `in_block_mn < BLOCK_MN`。
- **`tma_aligned_mn`**：`align(mn, 4)`（16B / sizeof(float)），输出 K 维 stride。
- **`local_sf`**：当前 MN tile 起点；每行 `SF_K` 个 float 在 gmem 中连续。

### 4.3 向量加载宽度

```13:15:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    typedef typename utils::Vectorized<sizeof(float) * SF_K>::vec_t in_vec_t;
    constexpr static uint32_t kNumElemsPerVec = sizeof(in_vec_t) / sizeof(float);
    constexpr static uint32_t SF_VEC_K = SF_K / kNumElemsPerVec;
```

`Vectorized<4 * SF_K>` 在 `SF_K` 较大时仍选 **16B `uint4`**（一次 4 个 float），故每行需 `SF_K/4` 次向量 load。线程循环覆盖 `in_block_mn * SF_VEC_K` 个向量。

### 4.4 Phase 1：gmem → smem（按输入 row-major 写入 smem）

```32:40:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    for (uint32_t i = threadIdx.x; i < in_block_mn * SF_VEC_K; i += kNumThreads) {
        ...
        const auto& row = i / SF_VEC_K, col = (i % SF_VEC_K) * kNumElemsPerVec;
        ...
            smem_buffer[row * PADDED_SF_K + col + j] = in_values[j];
    }
```

smem 布局：**行 = block 内 `mn_idx`，列 = `sf_k_idx`**，即 **未转置的 `(mn, sf_k)` 块**。

### 4.5 Phase 2：smem → gmem（转置写出）

```45:48:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    for (uint32_t i = threadIdx.x; i < in_block_mn * SF_K; i += kNumThreads) {
        const auto& sf_k_idx = i / in_block_mn, mn_idx = i % in_block_mn;
        const auto& global_mn_idx = blockIdx.x * BLOCK_MN + mn_idx;
        out[sf_k_idx * tma_aligned_mn + global_mn_idx] = ptx::ld_shared(smem_buffer + mn_idx * PADDED_SF_K + sf_k_idx);
    }
```

外层循环按 **K 维优先** 遍历，写出 MN-major。`ptx::ld_shared` 读 smem 标量 float。

### 4.6 数据流示意

```text
gmem contiguous          smem (mn × PADDED_SF_K)       gmem MN-major
[mn_idx, sf_k]    →      同序缓存              →      [sf_k, mn_idx]
 row-major                                          K  stride = tma_aligned_mn
```

---

## 5. `transpose_and_pack_fp32_into_ue8m0` — contiguous 输入一条龙

### 5.1 模板与 launch

```54:55:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
template <uint32_t kNumThreads, uint32_t BLOCK_MN, uint32_t SF_K>
CUTLASS_GLOBAL void transpose_and_pack_fp32_into_ue8m0(float* sf, uint32_t* out, const uint32_t mn) {
```

| Host 常量 | 值 |
|-----------|-----|
| `block_mn` | 48 |
| `num_threads` | 512 |
| `smem` | `48 * sf_k * 4`（按 **FP32 个数** 分配 `uint32` smem） |

```text
grid  = (ceil_div(mn, 48), num_groups)
```

`DG_STATIC_ASSERT(BLOCK_MN % 4 == 0)` — 与后续 `uint4` 加载对齐。

### 5.2 常量与输出 stride

```59:66:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    constexpr auto kNumPackedSFK = math::constexpr_ceil_div(SF_K, 4u);
    ...
    const auto tma_aligned_mn = math::align<uint64_t>(mn, kNumTMAAlignedElems);
    ...
    out = out + static_cast<uint64_t>(blockIdx.y) * tma_aligned_mn * kNumPackedSFK;
```

- `kNumPackedSFK = ceil_div(SF_K, 4)` — 编译期 packed K 长度。
- TMA 对齐按 **输出 int32 元素**（`16 / sizeof(int) = 4`）。

### 5.3 Phase 1：gmem → smem（整行 FP32 bit 搬进 smem）

把 `float*` 视作 `uint32*`（UE8M0 只关心 bit 模式，不做 FP 运算）：

```73:84:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    const auto local_sf = reinterpret_cast<uint32_t*>(sf + ...);
    const auto num_values = in_block_mn * SF_K;
    const auto num_uint4 = num_values / 4;
    for (uint32_t i = threadIdx.x; i < num_uint4; i += kNumThreads) {
        const auto& [x, y, z, w] = reinterpret_cast<const uint4*>(local_sf)[i];
        ptx::st_shared(reinterpret_cast<uint4*>(smem_buffer) + i, x, y, z, w);
    }
    if (const auto unaligned_idx = num_uint4 * 4 + threadIdx.x; unaligned_idx < num_values)
        ptx::st_shared(smem_buffer + unaligned_idx, local_sf[unaligned_idx]);
```

- 主路径：`uint4` 批量拷贝。
- 尾块：`SF_K` 或 `in_block_mn` 导致 `num_values` 非 4 倍数时，标量补尾（**`SF_K` 为奇数时必需**）。

smem 索引 **`mn_idx * SF_K + sf_k_idx`**，与转置 kernel 相同，元素类型为 **raw FP32 bits**。

### 5.4 Phase 2：pack + MN-major 写出

```89:107:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    for (uint32_t i = threadIdx.x; i < (kNumPackedSFK * BLOCK_MN); i += kNumThreads) {
        const auto sf_k_pack_idx = i / BLOCK_MN, mn_idx = i % BLOCK_MN;
        ...
            const auto sf_k_idx = sf_k_pack_idx * 4 + j;
            values[j] = sf_k_idx < SF_K ? ptx::ld_shared(smem_buffer + mn_idx * SF_K + sf_k_idx) : 0;
        ...
        if (const auto global_mn_idx = blockIdx.x * BLOCK_MN + mn_idx; global_mn_idx < mn)
            out[sf_k_pack_idx * tma_aligned_mn + global_mn_idx] = packed;
    }
```

注意：

- 循环上界用 **`BLOCK_MN`** 而非 `in_block_mn` — 尾 block 多余线程写 smem 未使用区域，但 **`global_mn_idx < mn`** 守卫 gmem 写。
- `sf_k_idx >= SF_K` 时填 0 — 末 pack 组不足 4 个 K 时 **高位 UE8M0 为 0**（与 Host padding 行为一致）。
- 写地址：`out[sf_k_pack_idx * tma_aligned_mn + global_mn_idx]` — **MN-major INT**。

### 5.5 Host 不走此 kernel 的情况

[`smxx_layout.hpp` L182–183](../../../csrc/jit_kernels/impls/smxx_layout.hpp)：` (mn * sf_k) % 4 != 0` 且 `num_groups > 1` 时 fallback PyTorch — 多 group 下尾 pack 与 batch stride 交错，device 路径未覆盖。

---

## 6. `pack_fp32_into_ue8m0` — 已转置输入 / K-grouped

### 6.1 模板参数与静态断言

```111:120:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
template <uint32_t kNumGroups, uint32_t kNumThreads,
          uint32_t BLOCK_MN, uint32_t BLOCK_PACKED_SF_K, bool kTransposed = true>
...
    DG_STATIC_ASSERT(kTransposed, "Currently only support transposed SFs (MN-major)");
    DG_STATIC_ASSERT(BLOCK_MN % 4 == 0, "Invalid block sizes");
    DG_STATIC_ASSERT(BLOCK_PACKED_SF_K == kNumThreads / 32, "Invalid block sizes");
```

| 参数 | Host 典型值 | 含义 |
|------|-------------|------|
| `kNumGroups` | 1 或 K-grouped 组数 | 是否启用 `ks[]` 偏移逻辑 |
| `kNumThreads` | 512 | 16 warp |
| `BLOCK_MN` | 128 | MN tile |
| `BLOCK_PACKED_SF_K` | 16 | = 512/32；**每个 warp 负责一个 `packed_sf_k` 行** |

Launch：

```text
grid  = (ceil_div(mn, 128), ceil_div(packed_sf_k, 16))
block = 512
smem  = 0
```

### 6.2 并行模型：一 warp 一行 packed-K

```131:136:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    const auto warp_idx = threadIdx.x / 32;
    const auto lane_idx = ptx::get_lane_idx();
    const auto packed_sf_k_idx = static_cast<uint64_t>(blockIdx.y) * BLOCK_PACKED_SF_K + warp_idx;
    if (warp_idx >= in_block_packed_sf_k)
        return;
```

- **`blockIdx.y`**：packed K 维 tile。
- **`warp_idx`**：tile 内第几条 packed-K 行。
- 与 `transpose_and_pack` 的「全体线程二维循环」不同，此处 **warp-specialized** + **lane 扫 MN**。

### 6.3 MN 方向：`uint4` 一次处理 4 个 MN

```169:186:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
    for (uint32_t mn_idx = ptx::get_lane_idx(); mn_idx < in_block_mn_uint4; mn_idx += 32) {
        uint4 values[4];
        ...
            if (const auto sf_k_idx = packed_sf_k_idx * 4 + j - input_offset; sf_k_idx < sf_k)
                values[j] = reinterpret_cast<const uint4*>(sf + sf_k_idx * mn)[mn_idx];
        ...
        packed.x = (values[0].x >> 23u) | ...
        reinterpret_cast<uint4*>(out + packed_sf_k_idx * mn)[mn_idx] = packed;
    }
```

- 固定 `packed_sf_k_idx`，对 j=0..3 取 **连续 4 个 sf_k 行**（每行 MN-major 上的一段 `uint4`，含 4 个 float / 4 个 MN）。
- 对每个 MN 分量 `x/y/z/w` 分别做 UE8M0 pack → 输出一个 `uint4`（4 个 packed int32，每个对应一个 MN 列组）。
- **`mn % 4 == 0`**（Host 断言）保证 `in_block_mn_uint4 = in_block_mn / 4` 完整覆盖。

读地址：`sf + sf_k_idx * mn`，写地址：`out + packed_sf_k_idx * mn` — 输入输出 **同一 MN-major 几何**，仅 K 维压缩 4:1。

### 6.4 K-grouped：`kNumGroups > 1` 与 `input_offset`

输入 `(sf_k_total, mn)` contiguous，K 维按 group 拼接；`ks[]` 为 **各 group 原始 K**（非 sf_k）。Device 侧：

```158:166:deep_gemm/include/deep_gemm/impls/smxx_layout.cuh
        for (uint32_t i = 0; i < kNumGroups; ++ i) {
            const auto sf_k_in_group = __shfl_sync(0xffffffff, group_ks[i % 4] / gran_k, i / 4);
            sf_k += sf_k_in_group;
            sum_packed_sf_k += math::ceil_div(sf_k_in_group, 4u);
            if (packed_sf_k_idx < sum_packed_sf_k)
                break;
            if (const auto remainder = sf_k_in_group % 4; remainder > 0)
                input_offset += 4 - remainder;
        }
```

逻辑：

1. 按 group 累加 `sf_k_in_group = ceil_div(k_group, gran_k)` 与 `sum_packed_sf_k`。
2. 找到 **`packed_sf_k_idx` 所属 group** 后停止。
3. 对 **之前** 的 group：若 `sf_k_in_group % 4 != 0`，FP32 输入在 group 边界插 **padding** `4 - remainder` 行（仅占位，不参与 scale），故读 gmem 时要 **`input_offset`** 跳过。

Host 校验（[`smxx_layout.hpp` L235–240](../../../csrc/jit_kernels/impls/smxx_layout.hpp)）：

```text
sf_k == Σ ceil_div(k_i, gran_k)
packed_sf_k == Σ ceil_div(k_i, gran_k * 4)
num_groups <= 128, mn % 4 == 0
```

[`tests/test_layout.py`](../../../tests/test_layout.py) 对每组 split 后与单 group 参考实现对比。

### 6.5 单 group、已 MN-major（`kNumGroups == 1`）

Host 路径：输入 **非 contiguous** 但 `stride(1)==1, stride(2)==mn`（[`smxx_layout.hpp` L200–222](../../../csrc/jit_kernels/impls/smxx_layout.hpp)）。`ks = nullptr`，`input_offset` 分支不编译进实例（`if constexpr (kNumGroups > 1)`）。

测试里 `with_transpose=False` 用 `transpose(-1,-2).contiguous().transpose(-1,-2)` 构造 **逻辑转置、物理 MN-major** 的 FP32，走此 kernel。

---

## 7. 三 kernel 对比

| | `transpose_fp32` | `transpose_and_pack` | `pack_fp32_into_ue8m0` |
|--|------------------|----------------------|-------------------------|
| smem | 有（转置缓冲） | 有（FP32 bits） | 无 |
| 输入 layout | contiguous | contiguous | MN-major / K-grouped |
| 输出 dtype | FP32 | INT packed | INT packed |
| MN tile | 64 | 48 | 128 |
| K 并行 | 线程循环 | 线程循环 | **1 warp / packed-K 行** |
| 尾 MN | `in_block_mn` | `global_mn_idx < mn` | `in_block_mn_uint4` |
| 尾 K | `PADDED_SF_K` | `sf_k_idx < SF_K` + 0 填充 | group padding + `input_offset` |

---

## 8. 与测试用例的对应

[`generators.enumerate_sf_layout`](../../../tests/generators.py) 扫描：

- `mn ∈ {4096, 4097, 8192}` — 含 **非 4 对齐**、**奇数 sf_k 尾块**
- `use_ue8m0` False → `transpose_fp32`；True → pack 路径
- `with_transpose` False → 触发 **`pack_fp32_into_ue8m0`**（已 MN-major）

[`enumerate_k_grouped_sf_layout`](../../../tests/generators.py) 仅 SM100 风格多 group K → **`pack_fp32_into_ue8m0` + `ks[]`**。

---

## 9. 阅读建议

1. 先对照 [10-smxx-layout-jit.md §4](./10-smxx-layout-jit.md#4-四个-host-入口) 看 Host 分支，再读 `.cuh` 对应 kernel。
2. 手画 **单 group、mn=4、sf_k=5** 的小例子：走 `transpose_and_pack` 的 smem 下标与末 pack 的 0 填充。
3. K-grouped 单独手算 **两个 group、`sf_k_in_group % 4 != 0`** 时 `input_offset` 累加。
4. 对照 [08 §6.2](./08-utils-layout.md#62-tma_stride_check--true) 理解为何输出必须 `stride(-1) == tma_aligned_mn`。

---

## 10. 自检

- [ ] 能说明 **为何** 需要 layout kernel（TMA + MN-major；SM100 还要 UE8M0 pack）
- [ ] 能按 **输入 layout** 区分三个 kernel 的分工（§0.2）
- [ ] 能写出 contiguous 与 MN-major 的线性下标公式
- [ ] 能解释 UE8M0 四路 `>>23 / >>15 / >>7 / <<1` 对应的字节位置
- [ ] 能说明 `transpose_fp32` 为何需要 `PADDED_SF_K`
- [ ] 能说明 `pack` kernel 为何 **一 warp 一行 packed-K**
- [ ] 能解释 K-grouped 的 `input_offset` 与 group 边界 padding
- [ ] 知道 `cudaGridDependencySynchronize` 在三个 kernel 入口均存在

---

## 11. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| 10 | [10-smxx-layout-jit.md](./10-smxx-layout-jit.md) | `smxx_layout.hpp`（Host JIT） |
| **11**（本篇） | `11-smxx-layout-kernels.md` | `smxx_layout.cuh`（Device） |
| **12**（本篇） | `12-utils-layout-py.md` | `deep_gemm/utils/layout.py` + `apis/layout.hpp` 绑定 |
| **13**（本篇） | `13-test-layout.md` | `tests/test_layout.py` |

§1.2 Layout 阅读链完结；下一步 [计划 §1.3 JIT](../../plan/02-phase1-scaffolding.md#13-jit-编译流程day-3-34h) → [14-jit-compiler.md](../scaffolding/14-jit-compiler.md)。
