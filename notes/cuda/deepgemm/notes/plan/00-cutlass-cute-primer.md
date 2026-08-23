# CUTLASS / CuTe 零基础须知

> 本文档面向 **没有 CUTLASS、CuTe 背景** 的读者。DeepGEMM 借用了二者部分基础设施，但 **不是** CUTLASS 风格的模板 GEMM 库。按本文档的「最小知识集」阅读即可，无需先系统学完 CUTLASS。

---

## 1. DeepGEMM 与 CUTLASS 的关系

README 原话：*leverages some concepts from CUTLASS and CuTe, but avoids heavy reliance on their templates or algebras*。

| 方面 | CUTLASS 典型用法 | DeepGEMM 实际做法 |
|------|------------------|-------------------|
| GEMM 实现 | `GemmUniversal`、CollectiveBuilder 等大量模板 | **自写** `.cuh` kernel（warp-specialized） |
| CuTe Layout | 张量 Layout/M stride 代数贯穿全程 | 仅少量类型（`Major`、TMA descriptor） |
| 编译 | 预编译或重度模板实例化 | **JIT** 生成 instantiation，模板参数来自 heuristics |
| 阅读路径 | 需啃 `cutlass/gemm/...` | **主读** `deep_gemm/include/deep_gemm/` |

**结论**：不要把 DeepGEMM 当成「CUTLASS 教程」；把 CUTLASS/CuTe 当作 **头文件工具箱** 即可。

---

## 2. 代码里实际用到了什么

### 2.1 来自 CUTLASS（少量）

| 符号 / 头文件 | 用途 | 出现位置 |
|---------------|------|----------|
| `CUTLASS_DEVICE` / `CUTLASS_HOST_DEVICE` / `CUTLASS_GLOBAL` | 等价于 `__device__` 等，统一 host/device 编译 | 所有 `.cuh` |
| `cutlass::arch::ClusterTransactionBarrier` | TMA 异步 copy 与 compute 同步 | `sm90_fp8_gemm_1d2d.cuh` 等 |
| `cutlass::arch::reg_reconfig` | warp 寄存器重配置（TMA/Math 分工） | SM90 kernel |
| `<cutlass/arch/barrier.h>` | Cluster barrier | `tma_copy.cuh`、kernel |

**无需掌握**：CUTLASS 3.x 的 Gemm 设备层、Epilogue 融合模板、主循环 Collective 构建器。

### 2.2 来自 CuTe（中等，但范围固定）

| 符号 / 头文件 | 用途 | 出现位置 |
|---------------|------|----------|
| `cute::UMMA::Major::K` / `MN` | 矩阵 K-major 还是 MN-major（由 stride 判断） | `csrc/utils/layout.hpp` L21–24 |
| `cute::TmaDescriptor` | TMA 张量描述符（opaque） | kernel 参数、`__grid_constant__` |
| `cute::SM90_TMA_LOAD_2D` 等 | TMA load 指令封装 | `common/tma_copy.cuh` |
| `cute::SM100_TMA_2SM_LOAD_2D` 等 | Blackwell 2-CTA TMA | `tma_copy.cuh` |
| `cute::Int<N>` | 编译期整数，用于 template dispatch | kernel 内 `dispatch_num_former_iters` |
| `cute::tuple` / `cute::get` | 元组解构 | `scheduler/mega_moe.cuh` |
| `cute::min` / `cute::max` | 设备端 min/max | scheduler |
| `<cute/arch/copy_sm90_tma.hpp>` 等 | TMA / cluster 架构封装 | kernel `#include` |

**Host 侧 TMA 描述符创建**：在 JIT wrapper（如 `sm90_fp8_gemm_1d2d.hpp`）里调用 `make_tma_a_desc` / `make_tma_b_desc` 等 **DeepGEMM 自己的 helper**，内部再调 CuTe API。读 wrapper 时 **知道传入的是 M/N/K/block 尺寸即可**，暂不必深挖 CuTe 描述符构造细节。

### 2.3 DeepGEMM 自研（与 CuTe 无关的部分）

| 模块 | 路径 |
|------|------|
| WGMMA 封装 | `ptx/wgmma.cuh`、`mma/sm90.cuh` |
| UMMA / tcgen05 | `ptx/tcgen05.cuh`、`mma/sm100.cuh` |
| Scheduler | `scheduler/gemm.cuh`、`scheduler/mega_moe.cuh` |
| Epilogue | `epilogue/transform.cuh`、`epilogue/sm100_store_cd*.cuh` |
| SF layout 语义 | `csrc/apis/layout.hpp`（**DeepGEMM 的 layout**，不是 CuTe Layout） |

---

## 3. 两个「Layout」不要混淆

| 名称 | 含义 | 在哪里学 |
|------|------|----------|
| **CuTe Major** | 矩阵 A/B 按 K 维还是 MN 维连续（`stride(-1)==1` → K-major） | `csrc/utils/layout.hpp` |
| **DeepGEMM SF layout** | Scaling factor 的 recipe、TMA/UE8M0 打包方式 | `csrc/apis/layout.hpp`、`smxx_layout.cuh` |
| **CuTe Layout 代数** | `(shape, stride)` 组合与张量视图 | DeepGEMM **几乎不用**，可跳过 |
| **K/MN-major 与 row/column** | stride 与 CuTe `Major` 对照 | [02-major-k-mn-vs-row-column-major.md](../source_code/kernels/02-major-k-mn-vs-row-column-major.md) |

---

## 4. 常见误区（注意事项）

1. **不要先去读 `third-party/cutlass/` 整库**  
   体量大、抽象多，与 DeepGEMM 阅读路径不一致。仅当 wrapper 里某行 `#include <cute/...>` 跳进去 **查单个符号** 即可。

2. **不要把 `CUTLASS_DEVICE` 当成复杂概念**  
   就是 device 函数标记；看到它，按普通 CUDA device 代码读。

3. **`cute::UMMA::Major` 先记两个值**  
   - `K`：`tensor.stride(-1) == 1`（对 `(mn,k)` 即 row-major / K 连续）  
   - `MN`：`stride(-2) == 1`（对 `(mn,k)` 即 column-major / MN 连续）  
   详见 [02-major-k-mn-vs-row-column-major.md](../source_code/kernels/02-major-k-mn-vs-row-column-major.md)。  
   SM90 FP8 强制 A/B 为 K-major（`fp8_requires_k_major()`）。

4. <a id="primer-4-4"></a>**TMA 分两层理解**  
   - **Host**：wrapper 里 `make_tma_*_desc` 生成 `cute::TmaDescriptor`  
   - **Device**：`tma_copy.cuh` 里 `cute::SM90_TMA_LOAD_2D::copy(...)` 把 global → shared  
   先懂数据流，再查 PTX 细节。

5. <a id="primer-4-5"></a>**CuTe 编译期整数 `cute::Int<N>`**  
   用于「用不同 N 实例化不同代码路径」（如 epilogue 分支）。不懂 metaprogramming 时，把它当作 **编译期常量 if** 即可。

6. **`cute_tie.cuh`**  
   DeepGEMM 对 `cute::get<I>(tuple)` 的薄封装，见 `common/cute_tie.cuh`。遇到 `CUTE_TIE` 宏时，理解为结构化绑定。

7. **JIT 与 CuTe 的关系**  
   Heuristics 选的 `BLOCK_M/N/K` 等写入 **生成的 .cu** 作为 template 参数；CuTe 不负责选 tile，只负责 TMA/MMA 底层指令封装。

8. **IDE 索引**  
   `./develop.sh` 会把 `third-party/cutlass/include/cute` symlink 到 `deep_gemm/include/cute`，便于跳转；**学习时仍以 DeepGEMM 文件为主**。

---

## 5. 分阶段「最小知识集」

与各阶段文档中的「CuTe/CUTLASS 注意事项」对应：

| 阶段 | 需要知道的 | 可以跳过的 |
|------|------------|------------|
| **第 0 阶段** | CUTLASS/CuTe 是工具箱；7 层调用链不依赖 CuTe 代数 | 整个 cutlass 仓库 |
| **第 1 阶段** | `Major`；Host 侧无 CuTe 模板 | TMA descriptor 构造细节 |
| **第 2 阶段 SM90** | `TmaDescriptor`、`tma_copy.cuh`、WGMMA（DeepGEMM ptx） | CuTe layout 组合 |
| **第 3 阶段 SM100** | `mma_sm100_umma.hpp`、`tcgen05`、2-CTA TMA | CUTLASS Blackwell 示例 kernel |
| **第 4 阶段 Mega MoE** | `cute::tuple` 解构 scheduler 返回值 | CuTe 全局张量视图 |

---

## 6. 可选外部资料（非必须）

按优先级，**仅在卡住时**查阅：

1. [CuTe 官方 README / 教程](https://github.com/NVIDIA/cutlass/tree/main/include/cute) — 只看 TMA、Layout 基础章节  
2. [CUTLASS 3.x 文档](https://docs.nvidia.com/cutlass/) — 只看 Hopper/Blackwell TMA、WGMMA 概述  
3. `notes/blog/20.md`（外部下载原文）— 说明 DeepGEMM 相对 CUTLASS 更简洁，适合 kernel 入门  
4. NVIDIA Hopper/Blackwell TMA、WGMMA/UMMA 编程指南（PTX 层）

**不建议**：从头学习 CUTLASS `GemmUniversal` 实例化流程再回来读 DeepGEMM——路径太长。

---

## 7. 自检（零基础读者）

- [ ] 能说明 DeepGEMM 与 CUTLASS 模板 GEMM 库的区别  
- [ ] 能解释 `cute::UMMA::Major::K` 与 `tensor.stride(-1)==1` 的关系  
- [ ] 能区分「CuTe Major」与「DeepGEMM SF layout」  
- [ ] 知道 TMA 在 Host（descriptor）与 Device（copy）各做什么  
- [ ] 知道遇到不懂的 CuTe 符号时，只查单个头文件而非通读 cutlass  

---

**返回**：[计划总览](./README.md)
