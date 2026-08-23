# 03 — 背景：`cute::UMMA`

> **读者**：读 DeepGEMM SM100 kernel、heuristics 或 `cute::UMMA::Major` 时，不确定 `UMMA` 指什么的开发者。  
> **范围**：只讲 DeepGEMM 实际碰到的 `cute::UMMA`：SM100 `tcgen05.mma`、descriptor、major、swizzle、block-scaled scale factor。  
> **前置**：矩阵 major 细节见 [02-major-k-mn-vs-row-column-major.md](./02-major-k-mn-vs-row-column-major.md)。

---

## 1. 概述

`cute::UMMA` 是 CuTe/CUTLASS 在 **Blackwell SM100** 上封装 **第五代 Tensor Core 指令族 `tcgen05`** 时使用的命名空间，里面放的是 UMMA 相关的：


| 类别                     | 典型名字                                                  | 用途                                                  |
| ---------------------- | ----------------------------------------------------- | --------------------------------------------------- |
| major / layout 枚举      | `UMMA::Major`, `UMMA::LayoutType`                     | 描述 A/B 哪一维连续、SMEM swizzle 类型                        |
| SMEM descriptor        | `UMMA::SmemDescriptor`                                | 传给 `tcgen05.mma` / `tcgen05.cp` 的 shared memory 描述符 |
| instruction descriptor | `UMMA::InstrDescriptor`, `InstrDescriptorBlockScaled` | 编码 dtype、M/N shape、major、scale factor id 等          |
| helper                 | `make_instr_desc`, `make_instr_desc_block_scaled`     | 生成 `tcgen05.mma` 需要的指令描述符                           |


可以把它理解为：**CuTe 给 SM100 UMMA / `tcgen05` 指令准备的低层类型和编码工具箱**。

源码入口：

- `[third-party/cutlass/include/cute/arch/mma_sm100_desc.hpp](../../../third-party/cutlass/include/cute/arch/mma_sm100_desc.hpp)`：`cute::UMMA` namespace 的主要定义。
- `[third-party/cutlass/include/cute/arch/mma_sm100_umma.hpp](../../../third-party/cutlass/include/cute/arch/mma_sm100_umma.hpp)`：`SM100_MMA_*` wrappers，最终发 `tcgen05.mma` inline asm。
- `[deep_gemm/include/deep_gemm/mma/sm100.cuh](../../../deep_gemm/include/deep_gemm/mma/sm100.cuh)`：DeepGEMM 自己封装的 UMMA descriptor helper。

---

## 2. UMMA 和 `tcgen05.mma` 的关系

CUTLASS Blackwell 文档写道：SM100 有一组新的 `**tcgen05.mma`** 指令，相比 Hopper WGMMA 有更高吞吐；包括 TF32、F16/BF16、I8、F8/F6/F4、block-scaled MXFP8/FP4 等。

在 CuTe 代码里：

```cpp
namespace cute::UMMA {
    enum class Major : uint8_t { K = 0, MN = 1 };
    union SmemDescriptor { ... };
    union InstrDescriptor { ... };
    union InstrDescriptorBlockScaled { ... };
    template <...> make_instr_desc(...);
    template <...> make_instr_desc_block_scaled(...);
}

template <...>
struct SM100_MMA_F16BF16_SS {
    static void fma(...) {
        asm volatile("tcgen05.mma...");
    }
};
```

所以命名层次可以这样记：

```text
PTX 指令：     tcgen05.mma / tcgen05.cp / tcgen05.ld
CuTe 封装：   cute::SM100_MMA_* / cute::SM100_UTCCP_* / TMEM load atom
描述符工具：  cute::UMMA::{Major, SmemDescriptor, InstrDescriptor, ...}
DeepGEMM：    mma::sm100::{make_umma_desc, update_instr_desc_with_umma_n, ...}
```

`UMMA` 不是一个 kernel，也不是某个单独函数；它是 SM100 Tensor Core 指令周边的一组类型与 helper。

---

## 3. 和 Hopper WGMMA 的对照


| 项               | Hopper SM90               | Blackwell SM100                            |
| --------------- | ------------------------- | ------------------------------------------ |
| Tensor Core 指令  | WGMMA (`wgmma.mma_async`) | UMMA / `tcgen05.mma`                       |
| CuTe namespace  | `cute::SM90::GMMA`        | `cute::UMMA` + `cute::SM100_MMA_*`         |
| 累加器主要位置         | register accumulator      | Tensor Memory (TMEM) accumulator           |
| A/B 描述符         | GMMA descriptor           | UMMA `SmemDescriptor`                      |
| block-scaled SF | 无 SM100 这种 UTCCP→TMEM 路径  | SF 进入 TMEM，供 block-scaled `tcgen05.mma` 消费 |


DeepGEMM 为了少写两套 major 类型，在 SM90 代码里也常用 `cute::UMMA::Major` 表示 `K/MN`，再转换成 SM90 的 `cute::SM90::GMMA::Major`：

```cpp
template <cute::UMMA::Major kMajor>
constexpr cute::SM90::GMMA::Major to_sm90_major() {
    return kMajor == cute::UMMA::Major::K
        ? cute::SM90::GMMA::Major::K
        : cute::SM90::GMMA::Major::MN;
}
```

因此在 DeepGEMM 里看到 `cute::UMMA::Major`，不一定说明当前 kernel 是 SM100；它也可能只是被当作统一的 **K-major / MN-major 枚举类型** 使用。

---

## 4. DeepGEMM 里怎么用 `cute::UMMA`

### 4.1 Host/heuristics：只把 `Major` 当 layout 标记

`GemmDesc` 里有：

```cpp
cute::UMMA::Major major_a, major_b;
```

它来自 PyTorch tensor stride：

```cpp
return t.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
```

这层不发 UMMA 指令，只是在 Host 侧记录 A/B 是 K-major 还是 MN-major，后续用于：

- TMA descriptor 的 inner / outer 维选择。
- Heuristics 的 swizzle / block 合法性判断。
- JIT template 参数生成。

### 4.2 Kernel 内：构造 UMMA SMEM descriptor

SM100 kernel 中，DeepGEMM 用自己的 helper 把 SMEM 指针、swizzle、major、stride 编成 `cute::UMMA::SmemDescriptor`：

```cpp
auto a_desc = mma::sm100::make_umma_desc<kMajorA, LOAD_BLOCK_M, BLOCK_K, kSwizzleAMode>(smem_a[0], 0, 0);
auto b_desc = mma::sm100::make_umma_desc<kMajorB, LOAD_BLOCK_N, BLOCK_K, kSwizzleBMode>(smem_b[0], 0, 0);
```

`make_umma_desc` 做的事包括：

- 选择 `UMMA::LayoutType`：none / 32B / 64B / 128B / 128B base32B swizzle。
- 根据 K-major 或 MN-major 计算 `stride_byte_offset`、`leading_byte_offset`。
- 把 SMEM 地址压缩进 descriptor 的 bitfield。

### 4.3 Kernel 内：构造 instruction descriptor

对普通 BF16 / TF32 路径，使用：

```cpp
auto instr_desc = cute::UMMA::make_instr_desc<...>();
```

对 DeepGEMM SM100 FP8/FP4 block-scaled 路径，使用：

```cpp
auto instr_desc =
    cute::UMMA::make_instr_desc_block_scaled<
        a_dtype_t, b_dtype_t, float, cutlass::float_ue8m0_t,
        UMMA_M, UMMA_N, kMajorA, kMajorB>();
```

这个 descriptor 会编码：

- A/B dtype 与 accumulator dtype。
- `UMMA_M` / `UMMA_N` 指令 shape。
- A/B major。
- block-scaled 路径的 SFA/SFB id。
- sparse / negate / saturation 等指令字段。

### 4.4 发射 `tcgen05.mma`

DeepGEMM 最终用 CuTe/PTX wrapper 发指令：

```cpp
using mma_t = cute::conditional_t<
    kNumMulticast == 1,
    ptx::SM100_MMA_MXF8F6F4_SS,
    ptx::SM100_MMA_MXF8F6F4_2x1SM_SS>;

mma_t::fma(a_desc, b_desc, accum_stage_idx * UMMA_N,
           /*accumulate=*/..., runtime_instr_desc,
           kTmemStartColOfSFA, kTmemStartColOfSFB);
```

这里 A/B 来自 SMEM descriptor，C/D accumulator 在 TMEM，scale factor 的起始列也在 TMEM。  
这就是 SM100 路径和 SM90 WGMMA 路径最核心的差异之一。

---

## 5. 为什么 `UMMA_N` 经常是重点？

SM100 `tcgen05.mma` 的 M/N 形状不对称。DeepGEMM SM100 FP8/FP4 kernel 里：

```cpp
constexpr uint32_t LAYOUT_AD_M = 128;
constexpr uint32_t UMMA_M = LAYOUT_AD_M * kNumMulticast;
constexpr uint32_t UMMA_N = kSwapAB ? BLOCK_M : BLOCK_N;
constexpr uint32_t UMMA_K = 32;
```

普通路径下，`UMMA_N = BLOCK_N`。  
SwapAB 路径下，`UMMA_N = BLOCK_M`，也就是把小 M 映射到 UMMA 的可变 N 维。

当 `kSwapAB` 开启时，DeepGEMM 甚至会在运行中根据当前 block 的有效 M 更新 instruction descriptor：

```cpp
uint32_t umma_n = scheduler.get_aligned_effective_m_in_block(m_block_idx);
mma::sm100::update_instr_desc_with_umma_n(instr_desc, umma_n);
```

这就是 [04a-swap-ab.md](../scaffolding/04a-swap-ab.md) 里“小 M decode 场景减少 padding MMA”的底层原因。

---

## 6. `UMMA::Major` 不等于 CuTe `Layout`

`cute::UMMA::Major` 只有两个值：

```cpp
enum class Major : uint8_t { K = 0, MN = 1 };
```

它只说明 **A/B 的最后两维里哪一维连续**：

- `K`：K 维连续。
- `MN`：外层 M/N 维连续。

它不是 CuTe 的 `(shape, stride)` `Layout`，也不是 DeepGEMM heuristics 的 `Layout{block_m, block_n, ...}`。

容易混淆的三个词：


| 名字                  | 例子                                | 含义                          |
| ------------------- | --------------------------------- | --------------------------- |
| `cute::UMMA::Major` | `Major::K`, `Major::MN`           | A/B operand 的 major mode    |
| `cute::Layout`      | `make_layout(shape, stride)`      | CuTe 通用 shape/stride 映射     |
| DeepGEMM `Layout`   | `block_m`, `block_n`, `cluster_m` | Host heuristics 输出的 tile 配置 |


---

## 7. 读源码时的路径

如果只想知道 `cute::UMMA` 在 DeepGEMM 里怎么串起来，按这个顺序读：

1. `[csrc/utils/layout.hpp](../../../csrc/utils/layout.hpp)`
  看 `get_major_type_ab()` 如何把 PyTorch stride 转成 `UMMA::Major`。
2. `[csrc/jit_kernels/heuristics/config.hpp](../../../csrc/jit_kernels/heuristics/config.hpp)`
  看 `GemmDesc::major_a / major_b` 如何作为 Host 侧描述字段流入 heuristics。
3. `[deep_gemm/include/deep_gemm/mma/sm100.cuh](../../../deep_gemm/include/deep_gemm/mma/sm100.cuh)`
  看 DeepGEMM 如何把 SMEM 指针、swizzle、major 编成 `UMMA::SmemDescriptor`。
4. `[deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh)`
  看 block-scaled instruction descriptor、UTCCP、`tcgen05.mma` 发射和 SwapAB。
5. `[third-party/cutlass/include/cute/arch/mma_sm100_desc.hpp](../../../third-party/cutlass/include/cute/arch/mma_sm100_desc.hpp)`
  查 `cute::UMMA` 的 bitfield 定义。
6. `[third-party/cutlass/include/cute/arch/mma_sm100_umma.hpp](../../../third-party/cutlass/include/cute/arch/mma_sm100_umma.hpp)`
  查 CuTe 的 `SM100_MMA_`* wrapper 如何发 `tcgen05.mma`。

---

## 8. 自检

- [ ] 能说出 `cute::UMMA` 是 SM100 UMMA / `tcgen05` 的描述符与 helper namespace。
- [ ] 能区分 `UMMA::Major`、`UMMA::SmemDescriptor`、`UMMA::InstrDescriptor` 各自用途。
- [ ] 知道 DeepGEMM 在 SM90 里也复用 `UMMA::Major` 作为统一 major 枚举。
- [ ] 知道 SM100 kernel 中 A/B 从 SMEM descriptor 来，accumulator / scale factor 在 TMEM。
- [ ] 能解释 SwapAB 为什么会关注 `UMMA_N`。

---

## 9. 延伸阅读


| 文档                                                                                                                   | 内容                                                                                                                                |
| -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| [02-major-k-mn-vs-row-column-major.md](./02-major-k-mn-vs-row-column-major.md)                                             | `UMMA::Major::K/MN` 与 PyTorch stride / row-major 的关系                                                                              |
| [../scaffolding/07-heuristics-sm100.md](../scaffolding/07-heuristics-sm100.md)                                       | SM100 heuristics、`UMMA_N`、TMEM 容量                                                                                                 |
| [../scaffolding/07a-utccp.md](../scaffolding/07a-utccp.md)                                                           | UTCCP / `tcgen05.cp` 与 scale factor 搬运                                                                                            |
| [../scaffolding/07b-sm100-hardware-constraints-sources.md](../scaffolding/07b-sm100-hardware-constraints-sources.md) | SM100 硬件约束与 PTX/CUTLASS 原文                                                                                                        |
| CUTLASS Blackwell 文档                                                                                                 | `[third-party/cutlass/media/docs/blackwell_functionality.md](../../../third-party/cutlass/media/docs/blackwell_functionality.md)` |


---

**返回**：[kernels 目录](./README.md) · [scaffolding 索引](../scaffolding/README.md)