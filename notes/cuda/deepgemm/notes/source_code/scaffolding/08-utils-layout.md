# 1.2 Layout / Scaling Factor（1/6）：`csrc/utils/layout.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 1 项  
> **源码**：[`csrc/utils/layout.hpp`](../../../csrc/utils/layout.hpp)  
> **前置**：[01-device-runtime.md](./01-device-runtime.md)（`get_arch_major()`）、[00-cutlass-cute-primer.md §3](../../plan/00-cutlass-cute-primer.md#3-两个layout-不要混淆)（CuTe Major vs DeepGEMM SF layout）  
> **下一篇**：[09-apis-layout.md](./09-apis-layout.md)（SF transform dispatch）

---

## 1. 它在 DeepGEMM 里扮演什么角色？

[`csrc/utils/layout.hpp`](../../../csrc/utils/layout.hpp) 是 **Host 侧 layout 校验与 recipe 定义** 的底层工具头。所有 GEMM / attention / Mega MoE dispatch 在进 JIT 前，都会经过这里的函数做：

1. **A/B/C(D) 的 Major 判定**（CuTe `UMMA::Major`）
2. **FP8 / packed FP4 的逻辑 M/N/K**（存储 shape 与 GEMM 数学维不一致时的 ×2 还原）
3. **Scale factor（SF）的 recipe 默认值**
4. **SF tensor 形状 / stride 断言**（TMA 对齐、SM90 SFB 特殊规则）

它 **不做** SF 的实际重排或 UE8M0 pack——那是 [`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp) + [`smxx_layout.hpp`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) 的职责（见 §8）。

```mermaid
flowchart LR
  PY["Python tensor"]
  GEMM["apis/gemm.hpp 等 dispatch"]
  UTIL["utils/layout.hpp\n校验 + recipe"]
  API["apis/layout.hpp\ntransform_sf_*"]
  JIT["impls/*.hpp → kernel"]

  PY --> GEMM --> UTIL
  GEMM --> API
  API --> JIT
  UTIL --> GEMM
```

**与 heuristics 的 `Layout` 无关**：[`config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp) 里的 `Layout` 是 **GEMM tile**（`block_m/n/k`）；本文件的 layout 指 **张量内存布局与 SF 粒度**。

---

## 2. 函数一览

| 函数 | 行号 | 职责 |
|------|------|------|
| `major_check` | 13–18 | 2D/3D 张量 stride 合法性（batch 维连续） |
| `get_major_type_ab` | 21–24 | 由 `stride(-1)` 判 K-major / MN-major |
| `check_major_type_cd` | 26–29 | C/D **必须 row-major**（`stride(-1)==1`） |
| `fp8_requires_k_major` | 32–34 | SM90 上 FP8 GEMM 强制 A/B 为 K-major |
| `get_shape<N>` | 37–43 | 取前 N 维 shape（编译期 N） |
| `check_ab_fp8_fp4` | 45–52 | 2D A/B：dtype + 逻辑 `(mn, k)` |
| `check_grouped_ab_fp8_fp4` | 54–61 | 3D grouped A/B：`(num_groups, mn, k)` |
| `get_default_recipe` | 64–77 | 按架构与 SF dtype 返回默认 `(gran_mn_sfa, gran_mn_sfb, gran_k)` |
| `check_sf_layout` | 80–116 | SF 形状 / stride 断言（可选 TMA、SM90 SFB 规则） |

依赖：[`math.hpp`](../../../csrc/utils/math.hpp)（`ceil_div`、`kPackedFP4`、`get_tma_aligned_size`）、[`device_runtime.hpp`](../../../csrc/jit/device_runtime.hpp)（`get_arch_major()`）。  
CuTe **K/MN-major** 与 row/column-major：[02-major-k-mn-vs-row-column-major.md](../kernels/02-major-k-mn-vs-row-column-major.md)。

---

## 3. Major-ness（CuTe `UMMA::Major`）

### 3.1 `get_major_type_ab`

```21:24:csrc/utils/layout.hpp
static cute::UMMA::Major get_major_type_ab(const torch::Tensor& t) {
    major_check(t);
    return t.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
}
```

| `stride(-1)` | 判定 | 含义 |
|--------------|------|------|
| `== 1` | `Major::K` | 最后一维（K）连续 |
| 否则 | `Major::MN` | MN 维连续（K 非 contiguous） |

`major_check` 额外要求：2D 或 3D；3D 时 batch 维 `stride(0) == size(-2)*size(-1)`；且 `stride(-2)==1` 或 `stride(-1)==1`（至少一侧 contiguous）。

**消费者**：[`gemm.hpp`](../../../csrc/apis/gemm.hpp)、[`attention.hpp`](../../../csrc/apis/attention.hpp)、[`mega.hpp`](../../../csrc/apis/mega.hpp) 等，结果写入 `GemmDesc.major_a/b` 或用于 SF 侧 major 检查。

### 3.2 `check_major_type_cd`

输出 **C/D 仅支持 row-major**（最后一维 stride 为 1）。accumulation GEMM 在 dispatch 前 assert。

### 3.3 `fp8_requires_k_major`

```32:34:csrc/utils/layout.hpp
static bool fp8_requires_k_major() {
    return device_runtime->get_arch_major() == 9;
}
```

| 架构 | 返回值 | dispatch 行为 |
|------|--------|---------------|
| SM90（`arch_major == 9`） | `true` | [`gemm.hpp`](../../../csrc/apis/gemm.hpp) 断言 `major_a`、`major_b` 均为 `K` |
| SM100 | `false` | 允许 MN-major（与 UMMA / TMA 路径一致） |

---

## 4. FP8 / packed FP4：逻辑 M/N/K vs tensor.shape

### 4.1 背景：GEMM 在算谁的尺寸？

一次 FP8×FP4 GEMM 在数学上是：

```text
C[M, N] = A[M, K] × B[K, N]
```

Host 侧 heuristics、TMA descriptor、`GemmDesc.m/n/k`、输出 `d` 的 shape，都按这套 **逻辑 M/N/K** 说话——「矩阵有多少行、多少列、内积维多长」。

但 **A/B 在显存里不一定是「一个数占一个 dtype 元素」**：FP4 会把两个 4-bit 数 **塞进同一个 `int8` 字节**。于是 PyTorch 里 `tensor.shape` 数出来的长度，和数学上的 M/N/K **可能对不上**，需要在本节函数里 **还原**。

### 4.2 两种 A/B dtype

| dtype | PyTorch 类型 | 存储 | `tensor.shape` 与逻辑维 |
|-------|--------------|------|-------------------------|
| FP8 | `torch.float8_e4m3fn` | 1 个数 = 1 字节 | **一致**，无需换算 |
| packed FP4 | `kPackedFP4`（[`math.hpp`](../../../csrc/utils/math.hpp) 里 alias 为 `torch.int8`） | **2 个 FP4（E2M1）= 1 个 int8** | 沿 **被 pack 的那一维**，shape **约为逻辑维的一半** |

packed FP4 的生成见 [`deep_gemm/utils/math.py`](../../../deep_gemm/utils/math.py) `per_token_cast_to_fp4`：先得到 `(m, n)` 个 4-bit code，再两两合并：

```python
packed = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)  # shape (m, n//2)
```

因此若逻辑矩阵是 **`A[m, k]`** 且 **K-major**（K 在最后一维、且沿 K pack），则 PyTorch 里常见 **`a.shape == (m, k//2)`**。

**术语（下文统一用语）**

| 说法 | 含义 |
|------|------|
| **逻辑维** | GEMM 数学维 M/N/K；与 `d` 的 BF16 shape、heuristics 的 `block_m/n/k` 一致 |
| **tensor.shape（存储维）** | `torch.Tensor` 上 `.shape` 读出来的整数；packed FP4 在被 pack 的轴上通常是逻辑维的 **1/2** |

（原文写的「物理维」指的就是 **tensor.shape / 存储维**；为避免和 GPU「物理显存」混淆，下文改用 **存储维**。）

### 4.3 `check_ab_fp8_fp4` 在做什么？

dispatch 手里是 **packed 的 `int8` tensor**，后面却要 **逻辑 m,n,k**（还要和输出 `d` 的 shape 对齐）。该函数读 `tensor.shape`，若是 FP4 则把被 pack 的轴 **×2** 还原：

```45:51:csrc/utils/layout.hpp
static std::tuple<int, int> check_ab_fp8_fp4(const torch::Tensor& ab, const cute::UMMA::Major& major, const int& arch_major) {
    auto [mn, k] = get_shape<2>(ab);
    if (ab.scalar_type() != torch::kFloat8_e4m3fn) {
        DG_HOST_ASSERT(ab.scalar_type() == kPackedFP4 and arch_major == 10);
        major == cute::UMMA::Major::K ? (k *= 2) : (mn *= 2);
    }
    return std::make_tuple(mn, k);
}
```

| dtype | 架构 | 还原规则 |
|-------|------|----------|
| `float8_e4m3fn` | 任意 | 不换算，`shape` 即逻辑维 |
| `kPackedFP4` | 仅 SM100 | **K-major**（`stride(-1)==1`）→ 最后一维是 K，沿 K pack → **`k *= 2`** |
| `kPackedFP4` | 仅 SM100 | **MN-major** → 沿 M/N pack → **`mn *= 2`** |

**数值例子**（K-major，逻辑 `A[128, 256]`，FP4）：

```text
存储：a.shape == (128, 128)     # 256 个 K 元素 → 128 个 int8
check_ab_fp8_fp4 → (mn, k) = (128, 256)
gemm.hpp 再 assert：d.shape == (128, n) 且 A/B 的 k 一致
```

**为何依赖 `major`**：pack 发生在 **连续的那一维**（K-major 时连续维是 K；MN-major 时连续维是 M 或 N）。必须知道 major，才知道该把 `shape` 的哪一维 ×2。

`check_grouped_ab_fp8_fp4` 同理，只是多一维 **`num_groups`**（3D 权重 `(G, mn, k)`）。

### 4.4 还原之后用在哪里？

[`gemm.hpp`](../../../csrc/apis/gemm.hpp) 典型流程：

```text
(m, k)  = check_ab_fp8_fp4(a, major_a, ...)
(n, k_) = check_ab_fp8_fp4(b, major_b, ...)
assert k == k_ 且 (m, n) 与 d.shape 一致   # 这里比的是逻辑维
→ get_best_config(GemmDesc{ .m=m, .n=n, .k=k, ... })
→ make_tma_*_desc(...)                       # TMA 仍用 packed tensor 指针 + 逻辑块大小
```

要点：**kernel 仍读 packed 的 int8 显存**；`×2` 只在 Host 侧统一 **问题规模** 的描述，避免把 `k//2` 误当成 GEMM 的 K。

---

## 5. `get_default_recipe` — SF 粒度三元组

```64:77:csrc/utils/layout.hpp
get_default_recipe(const torch::ScalarType& sfa_dtype, const torch::ScalarType& sfb_dtype) {
    const auto arch_major = device_runtime->get_arch_major();
    if (arch_major == 9) {
        DG_HOST_ASSERT(sfa_dtype == torch::kFloat and sfb_dtype == torch::kFloat);
        return {1, 128, 128};
    } else if (arch_major == 10) {
        DG_HOST_ASSERT(sfb_dtype == torch::kFloat or sfb_dtype == torch::kInt);
        return sfb_dtype == torch::kFloat ?
            std::make_tuple(1, 128, 128):   // Legacy format
            std::make_tuple(1,   1, 128);   // 1D1D kernels
    }
    DG_HOST_UNREACHABLE("Unknown recipe");
}
```

返回值 **`(gran_mn_sfa, gran_mn_sfb, gran_k)`**：

| 架构 | SFB dtype | recipe | 典型用途 |
|------|-----------|--------|----------|
| SM90 | FP32 | `(1, 128, 128)` | SFA 1D；SFB 128×128 块（1D2D kernel） |
| SM100 | FP32 | `(1, 128, 128)` | Legacy（与 SM90 同形，后续 pack 成 UE8M0） |
| SM100 | INT | `(1, 1, 128)` | 1D1D block-scaled；SFA/SFB 均为 `(gran_mn=1, gran_k=128)` |

**调用点**：[`layout::transform_sf_pair_into_required_layout`](../../../csrc/apis/layout.hpp) 在未显式传 recipe 时调用；[`gemm.hpp`](../../../csrc/apis/gemm.hpp) masked / grouped 路径在 dispatch 前 transform SF。

**记忆**：recipe 描述的是 **每块 SF 覆盖多少 M/N 行、多少 K 元素**，不是 heuristics 的 `block_m/n/k`。

---

## 6. `check_sf_layout` — SF 形状与 stride

```80:116:csrc/utils/layout.hpp
static torch::Tensor check_sf_layout(const torch::Tensor& sf,
                                     const int& mn, const int& k,
                                     const int& gran_mn, const int& gran_k,
                                     const std::optional<int>& num_groups,
                                     const bool& tma_stride_check = false,
                                     const bool& sm90_sfb_check = false,
                                     const std::optional<torch::ScalarType>& type_check = std::nullopt) {
```

### 6.1 始终执行的 shape 检查

| 条件 | 规则 |
|------|------|
| dtype | `float` 或 `int` |
| 维数 | `num_groups` 有值 → 3D；否则 2D |
| `-2` 维 | `size(-2) == ceil_div(mn, gran_mn)` |
| `-1` 维 | `size(-1) == ceil_div(k, gran_k * (float ? 1 : 4))` |

**INT SF 的 K 维**：UE8M0 以 **4 个 scale / int32** 打包，故 K 方向块数分母乘 **4**（与 [`07a-utccp.md`](./07a-utccp.md) 128 元素块是不同层级的约束）。

### 6.2 `tma_stride_check == true`（SM100 INT 路径）

- grouped：batch stride = `stride(-1) * size(-1)`
- MN 方向 contiguous：`stride(-2) == 1` 或 `mn == 1`
- K stride TMA 对齐：`stride(-1) == get_tma_aligned_size(mn, element_size())`（16B 对齐，见 [`math.hpp`](../../../csrc/utils/math.hpp)）

[`mega.hpp`](../../../csrc/apis/mega.hpp) 对已是 INT、已 pack 的 weight SF 直接 `check_sf_layout(..., tma_stride_check=true)`，不再走 FP32 transform。

### 6.3 `sm90_sfb_check == true`（SM90 1D2D SFB）

- grouped batch 连续
- 最后两维 **row-major 或 column-major** 之一（转置 contiguous 也可）

[`apis/layout.hpp`](../../../csrc/apis/layout.hpp) 在 recipe `(128,128)`、FP32、SM90 时：`check_sf_layout(..., sm90_sfb_check=true)`，**不做** TMA transpose。

### 6.4 返回值

通过检查后 **原样返回** `sf`（便于链式：`return check_sf_layout(...)`）。

---

## 7. 与 dispatch 的数据流

```text
gemm.hpp (fp8_gemm 等)
  ├─ get_major_type_ab(a/b)
  ├─ fp8_requires_k_major() → assert K-major（SM90）
  ├─ check_ab_fp8_fp4 / check_grouped_ab_fp8_fp4 → 逻辑 m,n,k
  ├─ check_major_type_cd(d)
  └─ layout::transform_sf_pair_into_required_layout
         ├─ get_default_recipe（若未指定 recipe）
         ├─ check_sf_layout（transform 前）
         └─ … → smxx_layout JIT / PyTorch fallback
```

| 模块 | 使用的 `layout.hpp` API |
|------|-------------------------|
| [`gemm.hpp`](../../../csrc/apis/gemm.hpp) | major、fp8 形状、transform 间接用 recipe / check |
| [`attention.hpp`](../../../csrc/apis/attention.hpp) | major、`fp8_requires_k_major` |
| [`mega.hpp`](../../../csrc/apis/mega.hpp) | grouped AB 形状、`check_sf_layout`（TMA） |
| [`apis/layout.hpp`](../../../csrc/apis/layout.hpp) | `get_default_recipe`、`check_sf_layout` 直接调用 |

---

## 8. 本文件 **不做** 的事

| 能力 | 所在位置 |
|------|----------|
| SF transpose / UE8M0 pack | [`apis/layout.hpp`](../../../csrc/apis/layout.hpp) + [`smxx_layout.cuh`](../../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh) |
| TMA descriptor 创建 | [`runtime_utils.hpp`](../../../csrc/jit_kernels/impls/runtime_utils.hpp) `make_tma_*_desc` |
| GEMM tile 选择 | heuristics `sm90/sm100.hpp` |

读 §1.2 时：**本文件 = 契约与断言**；transform 规则摘要见 [计划 §1.2 Transform 规则](../../plan/02-phase1-scaffolding.md#transform-规则摘要layouthpp)（实现细节在 `apis/layout.hpp` 篇）。

---

## 9. 自检

- [ ] 能区分 **CuTe Major**、**DeepGEMM SF layout**、**heuristics Layout（tile）** 三者
- [ ] 能解释 SM90 为何 `fp8_requires_k_major()==true`
- [ ] 能写出 recipe `(1,128,128)` vs `(1,1,128)` 分别对应什么 kernel 形态
- [ ] 能说明 `check_sf_layout` 中 INT SF 的 K 维为何除以 `gran_k * 4`
- [ ] 知道 `check_sf_layout` 只校验、不重排；transform 在下一层 API

---

## 10. 建议动手

```bash
python -m pytest tests/test_layout.py -v
```

对照 [`generators.py`](../../../tests/generators.py) 里 `enumerate_sf_layout` 的 `(gran_mn, gran_k)` 与 `check_sf_layout` 的 shape 公式。

```python
import deep_gemm
# SM90 上 major 必须 K；可用 stride 构造验证 dispatch 前 assert
```

---

## 11. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| **08**（本篇） | `08-utils-layout.md` | `csrc/utils/layout.hpp` |
| 10 | [10-smxx-layout-jit.md](./10-smxx-layout-jit.md) | `jit_kernels/impls/smxx_layout.hpp` + `smxx_layout.cuh` |

§1.1 Runtime & Heuristics 见 [README.md](./README.md) 上一节表格。
