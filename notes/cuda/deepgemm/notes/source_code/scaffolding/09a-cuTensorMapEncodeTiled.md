# 专题：`cuTensorMapEncodeTiled` 与 TMA Tensor Map

> **本机依赖**：下文 `file:///home/cailun/codes/cuda_codes/...` 指向本机资料树，非 DeepGEMM 仓库内路径。


> **CUDA 文档镜像**：[`cuda-guide/04-special-topics/async-copies.md`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md) §4.11.2（TMA / tensor map）  
> **CuTe 源码**：[`third-party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp`](../../../third-party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp)（`make_tma_copy_desc`）  
> **DeepGEMM Host**：[`csrc/jit_kernels/impls/runtime_utils.hpp`](../../../csrc/jit_kernels/impls/runtime_utils.hpp)（`make_tma_*_desc`）  
> **DeepGEMM Device**：[`deep_gemm/common/tma_copy.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_copy.cuh)  
> **关联**：[09-apis-layout.md](./09-apis-layout.md)（`DG_TENSORMAP_COMPATIBLE`）、[04-heuristics-config.md §4.2](./04-heuristics-config.md#42-storageconfig)（`swizzle_*_mode`）

---

## 1. 一句话

**`cuTensorMapEncodeTiled`** 是 CUDA **Driver API**（≥ 12.1）在 **Host 上** 构造 **`CUtensorMap`**（tensor map / TMA descriptor）的函数。该对象描述 **多维 gmem 数组** 的布局，以及每次 TMA 搬运的 **smem tile（box）** 与 **swizzle** 等；kernel 里用 `cp.async.bulk.tensor`（CuTe 封装为 `SM90_TMA_LOAD_2D` 等）按坐标异步搬一块 tile。

---

## 2. 背景：TMA 与为何需要 tensor map

### 2.1 TMA 做什么

自 **Hopper（SM90）** 起，GPU 有 **Tensor Memory Accelerator（TMA）**，用于 **多维数组** 在 **global memory ↔ shared memory** 之间的高效异步搬运（也可 store 回 gmem、cluster multicast 等）。

CUDA Programming Guide（本地镜像 [`async-copies.md` §4.11.2](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md)）摘录：

> Many applications need to move large amounts of data to and from global memory. Often, the data is laid out in global memory as a **multi-dimensional array** with non-sequential data access patterns. … compute capability **9.0 (Hopper) and later** … have a _tensor memory accelerator_ (TMA).

### 2.2 一维 vs 多维

| 拷贝类型 | 是否需要 tensor map | 典型 API |
|----------|-------------------|----------|
| **一维** contiguous bulk | **否** | `cuda::memcpy_async`、`cp.async.bulk` |
| **多维** bulk-tensor | **是** | `cp.async.bulk.tensor` + **`CUtensorMap`** |

Guide 原文：

> To perform a bulk-tensor asynchronous copy of a multi-dimensional array, the hardware requires a **tensor map**. This object describes the layout of the multi-dimensional array in global and shared memory. A tensor map is typically created on the **host** using the **cuTensorMapEncode API** … and then transferred from host to device as a **`const` kernel parameter annotated with `__grid_constant__`**.

DeepGEMM 的 GEMM mainloop 对 A/B/CD/SF 做 **2D/3D tile TMA**，因此 dispatch 前必须在 Host 调用 **`cuTensorMapEncodeTiled`**（或 CuTe 内部等价调用）。

---

## 3. `CUtensorMap` 是什么

- **类型**：`CUtensorMap`（Driver API 结构体，CuTe 别名 `cute::TmaDescriptor`）
- **内容**：编码 gmem **基址**、**各维 global 尺寸/stride**、每次搬运的 **smem box 尺寸**、**element stride**、**swizzle**、**L2 promotion**、**OOB fill** 等
- **生命周期**：通常在 **Host 构造一次** → 作为 **`__grid_constant__` kernel 参数** 传入（推荐）→ device 上 **`prefetch.tensormap`** 后用于 TMA 指令

CuTe 定义（[`copy_sm90_desc.hpp`](../../../third-party/cutlass/include/cute/arch/copy_sm90_desc.hpp)）：

```cpp
using TmaDescriptor = CUtensorMap;
```

DeepGEMM kernel 签名示例（[`sm100_fp8_fp4_gemm_1d1d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh)）：

```cpp
const __grid_constant__ cute::TmaDescriptor tensor_map_a,
const __grid_constant__ cute::TmaDescriptor tensor_map_b,
// ...
```

---

## 4. `cuTensorMapEncodeTiled` API

### 4.1 函数角色

**Tiled-type** tensor map：描述 **规则多维数组** 上的 **固定大小 tile** 搬运（与 im2col 等其它 encode API 不同；Guide §4.11.2.2.4 称 on-device 修改 **仅支持 tiled-type**）。

官方签名见 [CUDA Driver API — Tensor Memory](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)（Guide 链到 `cuTensorMapEncodeTiled`）。

### 4.2 参数含义（Guide 2D 示例）

Guide [`async-copies.md` §4.11.2.2](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md) 创建 **2D row-major** tensor map 的摘录：

```cpp
CUresult res = cuTensorMapEncodeTiled(
  &tensor_map,                // 输出：CUtensorMap
  CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32,
  rank,                       // 维数（2）
  tensor_ptr,                 // gmem 基址（须 16B 对齐）
  size,                       // globalDim[]：最快维在前 {GMEM_WIDTH, GMEM_HEIGHT}
  stride,                     // globalStrides[]：不含第 0 维 stride（隐含为 1 element）
  box_size,                   // boxDim[]：每次 TMA 搬进 smem 的 tile 大小
  elem_stride,                // elementStrides[]：通常为 {1,1,...}
  CU_TENSOR_MAP_INTERLEAVE_NONE,
  CU_TENSOR_MAP_SWIZZLE_NONE, // 或 SWIZZLE_32B/64B/128B
  CU_TENSOR_MAP_L2_PROMOTION_NONE,
  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

| 参数组 | 含义 |
|--------|------|
| `globalDim` / `globalStrides` | **整个** gmem 逻辑数组；stride **字节**、16B 倍数 |
| `boxDim` | 单次 TMA 的 **smem destination box**（元素个数） |
| `elementStrides` | box 内元素步长（常为 1） |
| `swizzle` | TMA 写入 smem 时的 **bank swizzle 模式**（见 §7） |
| `l2Promotion` | L2 cache 行提升策略 |
| `oobFill` | 越界元素填充（float 路径） |

**维序**：**最快变化维在前**（Guide：*the fastest moving dimension comes first*）。

### 4.3 Host → Device 传递

Guide 推荐：

```cpp
__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map) { ... }
```

DeepGEMM 与 CuTe 均用 **`__grid_constant__ cute::TmaDescriptor`**。其它方式（`__constant__`、gmem + fence）见 Guide §4.11.2.2，性能/同步更繁琐。

---

## 5. CuTe：`make_tma_copy_desc` 如何调用

CuTe 在 [`copy_traits_sm90_tma.hpp`](../../../third-party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp) 的 **`make_tma_copy_desc`** 中，从 **CuTe Layout / Swizzle / multicast** 推导 `gmem_prob_shape/stride` 与 `smem_box_shape`，再调用 Driver API：

```999:1020:third-party/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp
    CUtensorMapDataType     tma_format      = TMA::to_CUtensorMapDataType<TmaInternalType>();
    CUtensorMapInterleave   tma_interleave  = CU_TENSOR_MAP_INTERLEAVE_NONE;
    CUtensorMapL2promotion  tma_l2Promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    CUtensorMapFloatOOBfill tma_oobFill     = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;

    CUtensorMapSwizzle smem_swizzle = TMA::to_CUtensorMapSwizzle(swizzle_bits, swizzle_base);
    CUresult result = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
        &tma_desc,
        tma_format,
        tma_dim,
        gmem_address,
        gmem_prob_shape.data(),
        gmem_prob_stride.data() + 1,  // gmem_prob_stride[0] implicitly 1
        smem_box_shape.data(),
        smem_box_stride.data(),
        tma_interleave,
        smem_swizzle,
        tma_l2Promotion,
        tma_oobFill);
```

**CuTe 额外约束（同文件 assert）**：

- gmem 地址 **16B 对齐**
- `gmem_prob_stride[0] == 1`（最内维 contiguous，以 TmaInternalType 元素计）
- stride 转 **字节** 后须 **16B 对齐**、`< 2^40`
- `smem_box_shape[i] ≤ 256`（8 bit 字段）

DeepGEMM **不**在 Host 走完整 CuTe `make_tma_copy_desc`，而是手写 **`make_tma_2d_desc` / `make_tma_3d_desc`**（下一节）；device 侧仍用 CuTe **`SM90_TMA_LOAD_2D`** 等指令封装。

---

## 6. DeepGEMM：`runtime_utils.hpp` 中的直接调用

### 6.1 加载 Driver API

[`csrc/jit/handle.hpp`](../../../csrc/jit/handle.hpp) 通过 **`dlsym`** 懒加载 `cuTensorMapEncodeTiled`（避免硬链接依赖）：

```cpp
DECL_LAZY_CUDA_DRIVER_FUNCTION(cuTensorMapEncodeTiled);
// 调用：lazy_cuTensorMapEncodeTiled(...)
```

[`compatibility.hpp`](../../../csrc/utils/compatibility.hpp)：`DG_TENSORMAP_COMPATIBLE` ⇔ `CUDA_VERSION >= 12010`。

### 6.2 `make_tma_2d_desc` 示例

```143:147:csrc/jit_kernels/impls/runtime_utils.hpp
    DG_CUDA_DRIVER_CHECK(lazy_cuTensorMapEncodeTiled(
        &tensor_map, aten_dtype_to_tensor_map_dtype(t.scalar_type(), allow_tf32, fp4_unpacked_smem),
        2, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode_into_tensor_map_swizzle(swizzle_mode, swizzle_base),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
```

| DeepGEMM 字段 | 来源 |
|---------------|------|
| `gmem_dims[2]` | `{inner_dim, outer_dim}` — 由 `major` 与 `(M,N,K)` 映射 |
| `gmem_strides[1]` | `outer_stride * element_size`（字节） |
| `smem_dims[2]` | pipeline tile；若 `swizzle_mode!=0` 则 `inner = swizzle_mode/elem_size` |
| `swizzle` | heuristics 的 `swizzle_a/b/cd_mode` → [`mode_into_tensor_map_swizzle`](../../../csrc/jit_kernels/impls/runtime_utils.hpp) |
| L2 promotion | **`L2_256B`**（CuTe 默认 excerpt 为 `L2_128B`，DeepGEMM 略不同） |

上层封装：`make_tma_a_desc` / `make_tma_b_desc` / `make_tma_cd_desc` / `make_tma_sf_desc` — 各 JIT `impls/*.hpp` 在 **`get_best_config` 之后** 调用，把 **`CUtensorMap`** 填入 kernel `Args`。

### 6.3 Device 上使用

1. **Warp 0** `cute::prefetch_tma_descriptor(&tensor_map_a)`（见 FP8 GEMM kernel）
2. **`tma::copy`**（[`tma_copy.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_copy.cuh)）内部 `SM90_TMA_LOAD_2D::copy(desc_ptr, barrier, smem, inner_idx, outer_idx)`
3. **K-grouped** 等场景可在 smem 改 descriptor 域（[`tma_utils.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_utils.cuh) `tensor_map_replace_*`）

---

## 7. Swizzle：tensor map 里的关键字段

Guide [`§4.11.2.2.5`](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md) 摘录：

> The TMA engine can be instructed to **‘swizzle’** the data before storing it in shared memory … The **tensor map encodes the ‘swizzle mode’**.

| `CUtensorMapSwizzle` | 典型用途 |
|----------------------|----------|
| `NONE` | smem 布局与 gmem 行序一致（易 bank conflict） |
| `SWIZZLE_32B/64B/128B` | 按 32/64/128B 模式重排 smem，配合 MMA/TMA 访问 |

DeepGEMM heuristics 选的 `swizzle_*_mode`（64/128 等）→ Host **`mode_into_tensor_map_swizzle`** → 写入 **`cuTensorMapEncodeTiled`**。这与 PTX UMMA smem swizzle 约束一致（见 [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md)）。

**128B swizzle 时 smem 缓冲常需更大对齐**（Guide 示例 `alignas(1024)`）。

---

## 8. 端到端数据流（DeepGEMM）

```mermaid
flowchart TB
  HEU["heuristics\nswizzle_*_mode, block_*"]
  HOST["runtime_utils.hpp\nlazy_cuTensorMapEncodeTiled\n→ CUtensorMap × N"]
  ARGS["JIT Args\ntensor_map_a/b/sfa/sfb/cd"]
  KERN["GEMM .cuh\n__grid_constant__ TmaDescriptor"]
  TMA["tma::copy → SM90/SM100 TMA PTX"]
  SMEM["smem pipeline stages"]

  HEU --> HOST --> ARGS --> KERN --> TMA --> SMEM
```

| 阶段 | 谁构造 tensor map | 谁消费 |
|------|-------------------|--------|
| 稠密 GEMM | `sm100_fp8_fp4_gemm_1d1d.hpp` dispatch | 对应 `.cuh` mainloop TMA warp |
| SF layout | [09-apis-layout.md](./09-apis-layout.md) 保证 MN-major + stride；`make_tma_sf_desc` encode | 同 kernel SF TMA |
| K-grouped | 额外 smem 存 4×`CUtensorMap` + device 改写 | [`tma_utils.cuh`](../../../deep_gemm/include/deep_gemm/common/tma_utils.cuh) |

---

## 9. CuTe vs DeepGEMM 对照

| 项目 | CuTe `make_tma_copy_desc` | DeepGEMM `make_tma_*_desc` |
|------|---------------------------|----------------------------|
| 输入 | CuTe `Tensor` + `Layout` + `Swizzle<B,M,S>` | PyTorch tensor + 显式 M/N/K/block + major |
| shape/stride 推导 | `fill_tma_gmem_shape_stride` 通用算法 | 手写 inner/outer 维映射 |
| multicast | `num_multicast` 缩 box | `make_tma_*` + cluster launch |
| Driver 调用 | `CUTLASS_CUDA_DRIVER_WRAPPER_CALL` | `lazy_cuTensorMapEncodeTiled` |
| Device copy | CuTe `copy` atoms | `deep_gemm::tma::copy` 薄封装 |

读 CUTLASS 示例 / 第三方 kernel 时看到 **`cuTensorMapEncodeTiled`**，多半在 **`copy_traits_sm90_tma.hpp`** 这一路径；读 DeepGEMM 则优先 **`runtime_utils.hpp`**。

---

## 10. 官方文档摘录索引

| 主题 | 本地路径 |
|------|----------|
| TMA 总览、tensor map 必要性 | [`async-copies.md` §4.11.2](file:///home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/cuda-guide/04-special-topics/async-copies.md) L503–509 |
| **`cuTensorMapEncodeTiled` 示例** | 同文件 §4.11.2.2 L795–869 |
| **`__grid_constant__` 传参** | 同文件 L872–884 |
| Device 侧 encode / modify | 同文件 §4.11.2.2.1–2.3 |
| **Swizzle** | 同文件 §4.11.2.2.5 L1265–1289 |
| Driver entry point 动态加载 | 同文件 L813–826 |

在线：[CUDA C Programming Guide — Async Copies / TMA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html#using-the-tensor-memory-accelerator-tma)

---

## 11. 自检

- [ ] 能解释 **为何多维 TMA 需要 tensor map**，而 1D bulk 不需要
- [ ] 能说出 `globalDim/boxDim/swizzle` 各描述什么
- [ ] 知道 DeepGEMM 在 **Host** 构造、`__grid_constant__` **传入 kernel**
- [ ] 能指出 **`runtime_utils.hpp`** 与 **`copy_traits_sm90_tma.hpp`** 两处 `cuTensorMapEncodeTiled` 调用
- [ ] 知道 `swizzle_*_mode` 从 heuristics 写入 tensor map，影响 **smem 布局** 而非 gmem 布局

---

## 12. 系列索引

| 篇 | 文档 |
|----|------|
| 09 | [09-apis-layout.md](./09-apis-layout.md)（SF layout；依赖 TMA） |
| **09a**（本篇） | `09a-cuTensorMapEncodeTiled.md` |
| 07b | [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md)（swizzle / TMA 硬件出处） |
