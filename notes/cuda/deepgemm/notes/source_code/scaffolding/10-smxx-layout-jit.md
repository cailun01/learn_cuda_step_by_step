# 1.2 Layout / Scaling Factor（3/6）：`csrc/jit_kernels/impls/smxx_layout.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 3 项  
> **源码（Host JIT）**：[`csrc/jit_kernels/impls/smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp)  
> **源码（Device）**：[`deep_gemm/include/deep_gemm/impls/smxx_layout.cuh`](../../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh)  
> **前置**：[09-apis-layout.md](./09-apis-layout.md)（谁调用本文件的四个 `get_*` 函数）  
> **关联**：[09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md)（变换后的 stride 为 TMA 服务）

---

## 1. 它在 DeepGEMM 里扮演什么角色？

[`smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) 做两件事：

1. **Host 编排**：分配目标 tensor、判断 stride 是否已满足、选 JIT / PyTorch fallback  
2. **JIT wrapper**：三个 `*Runtime` 类，走与 GEMM 相同的 **`generate → compiler->build → launch`** 路径，实例化 [`.cuh`](../../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh) 里的 layout kernel

```text
apis/layout.hpp::transform_sf_into_required_layout
  → get_mn_major_tma_aligned_tensor              # SM90 FP32 transpose
  → get_mn_major_tma_aligned_packed_ue8m0_tensor # SM100 FP32→INT UE8M0
  → get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor
       ↓
smxx_layout.hpp
  → *Runtime::generate(args)   # 生成含 template 参数的 .cu 片段
  → compiler->build(name, code)
  → *Runtime::launch(runtime, args)
```

**不是 GEMM kernel**：不做 MMA；只做 SF 的 **transpose / UE8M0 pack**，使 [`check_sf_layout`](./08-utils-layout.md#6-check_sf_layout--sf-形状与-stride) 与 [`make_tma_sf_desc`](../../../csrc/jit_kernels/impls/runtime_utils.hpp) 的假设成立。

---

## 2. 文件结构一览

| 部分 | 内容 |
|------|------|
| 三个 `*Runtime` | `TransposeFP32Runtime`、`TransposeAndPackFP32IntoUE8M0Runtime`、`PackFP32IntoUE8M0Runtime` |
| `preprocess_sf` | 2D/3D FP32 SF → 统一 3D batch 视图 + `tma_aligned_mn` |
| 四个 Host API | 见 §4 |
| PyTorch fallback | `*_torch` 或 `out.copy_`（慢路径） |

被 [`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp) `#include`（在 `DG_TENSORMAP_COMPATIBLE` 下）。

---

## 3. JIT 三步：与 GEMM 相同的 `LaunchRuntime` 模式

以 `TransposeFP32Runtime` 为例：

```24:40:csrc/jit_kernels/impls/smxx_layout.hpp
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/smxx_layout.cuh>
...
    auto ptr = reinterpret_cast<void*>(&transpose_fp32<
        {}, {}, {}
    >);
)", args.launch_args.num_threads, args.block_mn, args.sf_k);
    }
```

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `TransposeFP32Runtime::generate(args)` | 拼出 instantiation 源码；**`sf_k`、`block_mn`、`num_threads` 编译期常量** |
| 2 | `compiler->build("transpose_fp32", code)` | NVCC → cubin；cache key 含 name + code hash |
| 3 | `TransposeFP32Runtime::launch(runtime, args)` | `launch_kernel(..., sf, out, mn)` |

**与 GEMM 的差异**：

- **无 heuristics**：block 大小、`sf_k` 在 Host **写死**（如 transpose `block_mn=64`，pack `48/128`）
- **cache 名固定**：`"transpose_fp32"` / `"transpose_and_pack_fp32_into_ue8m0"` / `"pack_fp32_into_ue8m0"`（同一 `sf_k` 复用 cubin）
- **launch 参数少**：仅 raw pointer + 少量 `uint32_t`

详见 [14-jit-compiler.md](./14-jit-compiler.md) 与 [16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md)。

---

## 4. 四个 Host 入口

### 4.1 目标 layout 长什么样？

TMA 读 SF 时期望 **MN-major**（最后一维 K 的 stride = TMA 对齐的 MN）：

| 维（3D batch 视图） | 目标 stride 模式 |
|---------------------|------------------|
| `stride(-2) == 1` | MN 连续 |
| `stride(-1) == tma_aligned_mn` | K 维步长 = `get_tma_aligned_size(mn, elem_size)` |

SM100 **packed UE8M0** 输出 dtype **`torch::kInt`**，`stride(-1) == tma_aligned_mn`（元素为 4 个 UE8M0 / int32），K 逻辑长度 `packed_sf_k = ceil_div(sf_k, 4)`。

### 4.2 `get_mn_major_tma_aligned_tensor` — SM90 路径

```114:146:csrc/jit_kernels/impls/smxx_layout.hpp
static torch::Tensor get_mn_major_tma_aligned_tensor(const torch::Tensor& sf) {
    ...
    if ((batched_sf.stride(0) == tma_aligned_mn * sf_k or dim == 2) and batched_sf.stride(1) == 1 and batched_sf.stride(2) == tma_aligned_mn)
        return ...  // 已满足，零拷贝返回

    if (not batched_sf.is_contiguous())
        out.copy_(batched_sf);   // PyTorch fallback
    else
        TransposeFP32Runtime → transpose_fp32<512, 64, sf_k>
```

| 分支 | 条件 | 行为 |
|------|------|------|
| 短路 | stride 已 MN-major + TMA 对齐 | 直接返回输入 |
| Fallback | 非 contiguous | `out.copy_`（注释：slow） |
| JIT | contiguous FP32 | `transpose_fp32`：row-major `(mn,sf_k)` → 目标 stride |

**Grid**：`({ceil_div(mn, 64), num_groups}, 512)`，`smem = block_mn * padded_sf_k * 4`。

### 4.3 `get_mn_major_tma_aligned_packed_ue8m0_tensor` — SM100 主路径

输出：`empty_strided({num_groups, mn, packed_sf_k}, {packed_sf_k * tma_aligned_mn, 1, tma_aligned_mn}, int32)`

| 输入 layout | 条件 | Kernel |
|-------------|------|--------|
| contiguous | `(mn*sf_k)%4==0` 或 `num_groups==1` | `transpose_and_pack_fp32_into_ue8m0<512, 48, sf_k>` |
| contiguous | 否则 | `get_mn_major_tma_aligned_packed_ue8m0_tensor_torch` |
| 已 MN-major（`stride(1)==1, stride(2)==mn`） | `mn%4==0`, `num_groups==1` | `pack_fp32_into_ue8m0<1, 512, 128, 16>` |
| 已 MN-major | 否则 | PyTorch `_torch` fallback |

**UE8M0 pack**：从 FP32 取 **指数 8 bit**（`>> 23`），4 个 scale 打进 1 个 `uint32`（见 §5.2）。

### 4.4 `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor`

K-grouped：输入 SF 为 2D `(sf_k, mn)` contiguous，各 group 的 K 不同，**K 维拼接**。

- 校验 `sf_k == Σ ceil_div(k_i, gran_k)`，`packed_sf_k == Σ ceil_div(k_i, gran_k*4)`
- 始终 **`pack_fp32_into_ue8m0<num_groups, ...>`**，传入 device 侧 `ks` 数组

### 4.5 `preprocess_sf`

```102:111:csrc/jit_kernels/impls/smxx_layout.hpp
static std::tuple<int, int, int, int, int, torch::Tensor> preprocess_sf(const torch::Tensor& sf) {
    ...
    const auto batched_sf = dim == 2 ? sf.unsqueeze(0) : sf;
    const auto [num_groups, mn, sf_k] = get_shape<3>(batched_sf);
    const auto tma_aligned_mn = get_tma_aligned_size(mn, static_cast<int>(sf.element_size()));
```

2D 输入临时 `unsqueeze(0)`，便于统一 3D batch kernel；返回前 `squeeze(0)`。

---

## 5. Device kernel 摘要（`.cuh`）

逐 kernel 精读见 **[11-smxx-layout-kernels.md](./11-smxx-layout-kernels.md)**（索引公式、smem 布局、warp 分工、K-grouped `input_offset`）。

| Kernel | 模板参数（JIT 填入） | 作用 |
|--------|----------------------|------|
| `transpose_fp32` | `kNumThreads, BLOCK_MN, SF_K` | gmem row-major → MN-major FP32 |
| `transpose_and_pack_fp32_into_ue8m0` | 同上 | contiguous 输入：load → smem → pack K 维 4:1 → MN-major INT |
| `pack_fp32_into_ue8m0` | `kNumGroups, kNumThreads, BLOCK_MN, BLOCK_PACKED_SF_K` | 输入已是 MN-major FP32；每 warp 一行 packed K |

共性：入口 **`cudaGridDependencySynchronize()`**；UE8M0 pack 见 11 篇 §3。

---

## 6. 决策流（`get_mn_major_tma_aligned_packed_ue8m0_tensor`）

```mermaid
flowchart TD
  IN["FP32 SF 输入"]
  PRE["preprocess_sf"]
  OUT["分配 INT 输出 stride"]
  C{"contiguous?"}
  T1["transpose_and_pack JIT\nblock_mn=48"]
  TORCH1["PyTorch _torch fallback"]
  M{"stride MN-major?"}
  T2["pack_fp32 JIT\nblock 128×16"]
  TORCH2["PyTorch _torch fallback"]
  COPY["out.copy_ 慢路径"]

  IN --> PRE --> OUT --> C
  C -->|否| M
  C -->|是; 对齐条件 OK| T1
  C -->|是; 否则| TORCH1
  M -->|是; mn%4==0, g=1| T2
  M -->|是; 否则| TORCH2
  M -->|否| COPY
```

---

## 7. 与上下游的衔接

```text
[用户 FP32 SF]
  → 09-apis-layout transform 决策
  → smxx_layout.hpp get_*  （本篇）
  → [INT MN-major SF]
  → check_sf_layout(..., tma_stride_check=true)  （08 篇）
  → make_tma_sf_desc → cuTensorMapEncodeTiled     （09a 篇）
  → GEMM kernel TMA load SF
```

| 上游 | 下游 |
|------|------|
| [09-apis-layout.md](./09-apis-layout.md) `transform_sf_*` | [08 §6.2](./08-utils-layout.md#6-check_sf_layout--sf-形状与-stride) TMA stride 校验 |
| `per_token_cast_to_fp8` 产生 FP32 SF | `sm100_fp8_fp4_gemm_1d1d` 的 `tensor_map_sfa/sfb` |

---

## 8. 测试与调试

```bash
python -m pytest tests/test_layout.py -v
export DG_JIT_DEBUG=1          # 打印 cubin 路径、TMA desc（若连带跑 GEMM）
export DG_PRINT_CONFIGS=1        # 与 GEMM 联调时看 config
```

[`tests/test_layout.py`](../../../tests/test_layout.py) 对 `get_mn_major_tma_aligned_*` 做 **与 PyTorch 参考实现** 的 bit 级对比；导读 [13-test-layout.md](../scaffolding/13-test-layout.md)。

Python 直接调用（不经 transform 策略）见 [12-utils-layout-py.md §4.1](./12-utils-layout-py.md#41-sf--tma-layout第一段需-tma)：

```python
import deep_gemm
# deep_gemm.get_mn_major_tma_aligned_tensor(fp32_sf)
# deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor(fp32_sf)
```

---

## 9. 自检

- [ ] 能说出 layout 变换 **也走 JIT**，与 GEMM 共用 `compiler->build`
- [ ] 能解释目标 stride：`stride(MN)=1`，`stride(K)=tma_aligned_mn`（或 packed 变体）
- [ ] 能区分 **`transpose_fp32`**（contiguous 输入）与 **`pack_fp32_into_ue8m0`**（已 MN-major 输入）
- [ ] 知道 **`sf_k` 是 template 常量** → 不同 K 块数会触发不同 cubin
- [ ] 知道 PyTorch fallback 存在，用于边界 shape / 非 contiguous

---

## 10. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| 09 | [09-apis-layout.md](./09-apis-layout.md) | `csrc/apis/layout.hpp` |
| 09a | [09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md) | TMA tensor map |
| **10**（本篇） | `10-smxx-layout-jit.md` | `csrc/jit_kernels/impls/smxx_layout.hpp` |
| 11 | [11-smxx-layout-kernels.md](./11-smxx-layout-kernels.md) | `deep_gemm/impls/smxx_layout.cuh` |
