# 第 2 阶段：FP8 GEMM — Hopper (SM90)

**时长**：Week 2，约 5 天  
**目标**：读懂 SM90 主路径 1D2D kernel；理解 1D1D 变体；掌握 grouped GEMM 与 scheduler。

> **CUTLASS/CuTe**：本阶段是 **第一次深入 Device 侧 CuTe** 的阶段。重点：`cute::TmaDescriptor`、`tma_copy.cuh`、WGMMA（DeepGEMM 自研 `ptx/wgmma.cuh`）。见 [00-cutlass-cute-primer.md §2、§5](./00-cutlass-cute-primer.md)。

---

## 2.1 API 到 JIT Wrapper（Day 1，2h）

### 调用链

```
deep_gemm.fp8_gemm_nt / fp8_fp4_gemm_nt     # __init__.py
  → gemm::fp8_fp4_gemm_nt                     # gemm.hpp L50-100
  → layout::transform_sf_pair_*               # layout.hpp
  → gran_n==1 ? sm90_fp8_gemm_1d1d
              : sm90_fp8_gemm_1d2d            # 主路径
  → SM90FP8Gemm*Runtime                       # jit_kernels/impls/sm90_fp8_gemm_1d{1,2}d.hpp
  → sm90_fp8_gemm_1d{1,2}d_impl               # include/deep_gemm/impls/*.cuh
```

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `notes/blog/19.md` | §1 Host 端全流程 |
| 2 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp` | 全文结构：`generate_impl`、TMA descriptor、launch args |
| 3 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp` | 与 1D2D 对比：输出 FP32、SFB 1D |

### 1D1D vs 1D2D 对照

| | **1D2D**（主路径） | **1D1D** |
|--|--|--|
| 触发条件 | `gran_n != 1`，legacy `(1,128,128)` | `gran_n == 1` |
| SFA | `(M, K/128)` FP32 | `(M, K/gran_k)` FP32 |
| SFB | **2D** `(K/128, N/128)` | **1D** |
| 输出 | BF16 | FP32（accumulate / wgrad） |
| 典型场景 | 推理 forward | wgrad、k-grouped |
| 测试默认 | SM90 默认（`generators.py` L97） | wgrad 测试 |

### 自检

- [ ] 能解释 SFA/SFB 的 shape 与 recipe 的关系
- [ ] 能指出 1D2D wrapper 中 TMA descriptor 的创建位置（稠密路径 **L107–123**；masked grouped 约 L251–267）

### CuTe/CUTLASS 注意事项（JIT Wrapper）

- `make_tma_a_desc` / `make_tma_b_desc` / `make_tma_sf_desc`：Host 构造 **`cute::TmaDescriptor`**，传入 kernel 的 `__grid_constant__` 参数；第一遍 **对照 M/N/K/BLOCK_* 理解即可**。
- `major_a/b` 必须为 `cute::UMMA::Major::K`（SM90 FP8）；与 PyTorch tensor stride 的对应关系见 `csrc/utils/layout.hpp`。
- **不要** 在 CUTLASS 里找 `sm90_fp8_gemm` 示例——DeepGEMM kernel 是 **`deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`**，CUTLASS 仅提供 TMA/barrier 原语。

**源码导读**：[04-sm90-fp8-2.1-api-to-jit-wrapper.md](../source_code/kernels/04-sm90-fp8-2.1-api-to-jit-wrapper.md)

---

## 2.2 CUDA Kernel 本体 — 1D2D（Day 2–3，6h）

### 阅读顺序

| 顺序 | 文件 | 重点 | 预计 |
|------|------|------|------|
| 0 | [08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md) + H100 Worklog | Hopper TMA/WGMMA/warp-specialization **直觉**（可选但强烈推荐） | 3–4h |
| 0b | `deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh` | 与 Worklog **结构最接近**的 DeepGEMM kernel，作 FP8 前垫脚 | 1–2h |
| 1 | `notes/blog/20.md` | WGMMA accumulator layout、stmatrix、整体结构 | 2h |
| 2 | `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` | **核心**：warp-specialized、TMA warpgroup + Math warpgroup | 3h |
| 3 | `deep_gemm/include/deep_gemm/mma/sm90.cuh` | WGMMA 封装 | 30min |
| 4 | `deep_gemm/include/deep_gemm/scheduler/gemm.cuh` | persistent CTA、block swizzle、grouped 调度 | 1h |
| 5 | `deep_gemm/include/deep_gemm/epilogue/transform.cuh` | scale 应用、BF16 写回 | 30min |

### CuTe/CUTLASS 注意事项（1D2D Kernel）

**建议阅读顺序（CuTe 相关）**：

1. **文件头 `#include`**：`<cute/arch/copy_sm90_tma.hpp>`、`cutlass/arch/barrier.h` — 知道 TMA + barrier 从哪来即可  
2. **Kernel 参数**：`const __grid_constant__ cute::TmaDescriptor tensor_map_*` — TMA 描述符由 Host 传入  
3. **`common/tma_copy.cuh`**：`cute::SM90_TMA_LOAD_2D::copy` — Device 端 global→shared，配合 `ClusterTransactionBarrier`  
4. **`mma/sm90.cuh` + `ptx/wgmma.cuh`**：**DeepGEMM 自研**，不是 CUTLASS Gemm 模板；WGMMA 是 Hopper FP8 核心  
5. **`cute::Int<N>` + `dispatch_num_former_iters`**：编译期分支，不懂 metaprogramming 时可当作 static 常量 dispatch（见 [primer §4 第 5 条](./00-cutlass-cute-primer.md#primer-4-5)）  
6. **`scheduler/gemm.cuh`**：主要是 DeepGEMM 调度逻辑；`CUTLASS_DEVICE` 仅为宏，与 CUTLASS Gemm 无关  

**可跳过**：CuTe 的 `Layout`、`Tensor`、`local_tile` 等张量代数；CUTLASS `sm90_mma_tma_gmma_ss_warpspecialized_*` 整套模板（`notes/blog/20.md` 也建议读 DeepGEMM 而非 CUTLASS 抽象层）。

### Kernel 阅读分段建议（`sm90_fp8_gemm_1d2d.cuh`）

1. **文件头 + template 参数**：编译常量（BLOCK_M/N/K, NUM_STAGES…）
2. **Shared memory 布局**：A/B/D/SFA/SFB smem 分配
3. **TMA warpgroup**：异步 load A/B/SFA
4. **Math warpgroup**：WGMMA mainloop、scale 乘法
5. **Epilogue**：stmatrix、BF16 store
6. **Scheduler 交互**：`scheduler/gemm.cuh` 如何决定 block 顺序

### 支撑 PTX 模块（按需）

| 文件 | 内容 |
|------|------|
| `deep_gemm/include/deep_gemm/ptx/tma.cuh` | TMA 指令 |
| `deep_gemm/include/deep_gemm/ptx/wgmma.cuh` | WGMMA 指令 |
| `deep_gemm/include/deep_gemm/ptx/ld_st.cuh` | load/store 工具 |

### 博客补充

| 文件 | 内容 |
|------|------|
| [08-hopper-gemm-external-primer.md](./08-hopper-gemm-external-primer.md) | *Outperforming cuBLAS on H100* ↔ DeepGEMM 对照导读 |
| `notes/blog/18.md` | TMA、swizzle、stmatrix |
| `notes/blog/17.md` | D 矩阵 smem layout、epilogue |

### 自检

- [ ] 能说明 TMA warpgroup 与 Math warpgroup 的分工
- [ ] 能解释 8×8 分组与 `stmatrix` 的关系（blog/20）
- [ ] 能说明 scale factor 在 mainloop 中何时乘入
- [ ] 能区分 **CuTe TMA copy**（`tma_copy.cuh`）与 **DeepGEMM WGMMA**（`ptx/wgmma.cuh`）的职责

**源码导读**：
- [05-sm90-fp8-2.2-1d2d-cuh.md](../source_code/kernels/05-sm90-fp8-2.2-1d2d-cuh.md)
- [05a-sm90-fp8-gemm-principles.md](../source_code/kernels/05a-sm90-fp8-gemm-principles.md)
- [05b-sm90-fp8-1d2d-line-by-line.md](../source_code/kernels/05b-sm90-fp8-1d2d-line-by-line.md)
- [05c-sm90-fp8-1d2d-cutlass-cute-usage.md](../source_code/kernels/05c-sm90-fp8-1d2d-cutlass-cute-usage.md)

---

## 2.3 Grouped GEMM（Day 4，3h）

MoE 路由在 SM90 上通过 **grouped GEMM** 实现：**m-grouped**（contiguous / masked）复用 **1D2D** kernel；**k-grouped** 走 **1D1D**（`sm90_k_grouped_fp8_gemm_1d1d`）。

> **源码导读尚未成文**（`kernels/06` 待写）；暂读下表源码 + [kernels/README](../source_code/kernels/README.md)。`notes/blog/15.md` 为**外部下载原文**，API/路径可能过时，以本仓库为准。

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `notes/blog/15.md`（外部原文，可能过时） | grouped 三种模式、scheduler 重要性 |
| 2 | `csrc/apis/gemm.hpp` | `m_grouped_*_contiguous`、`m_grouped_*_masked`、`k_grouped_*` |
| 3 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp` | `sm90_m_grouped_*`（1D2D） |
| 4 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp` | `sm90_k_grouped_fp8_gemm_1d1d`（k-grouped → 1D1D） |
| 5 | `deep_gemm/include/deep_gemm/scheduler/gemm.cuh` | 不同 group 仅 M 不同、N/K 固定的调度 |

### Grouped 三种格式

| API | `GemmType`（概念） | Kernel | 数据布局 | 索引/掩码 |
|-----|-------------------|--------|----------|-----------|
| `m_grouped_*_contiguous` | `MGroupedContiguous` | **1D2D** | `[m_sum, k]` 连续 | `m_indices[i]` 指示行所属组 |
| `m_grouped_*_masked` | `MGroupedMasked` | **1D2D** | `[num_groups, m_max, k]` | `masked_m[i]` 指示组实际长度 |
| `k_grouped_*` | `KGroupedContiguous` | **1D1D** | K 维分组 | `ks` / `ks_tensor` |

### 动手

```bash
python -m pytest tests/test_fp8_fp4.py -k "m_grouped or k_grouped" -v
```

### 自检

- [ ] 能解释：为何 grouped GEMM 固定 N/K 后 scheduler 能高效处理变长 M
- [ ] 能指出 masked vs contiguous 在 kernel 参数上的差异

### CuTe/CUTLASS 注意事项（Grouped GEMM）

- Grouped 逻辑在 **`scheduler/gemm.cuh`**（DeepGEMM），不是 CUTLASS grouped kernel 模板。
- `grouped_layout` / `masked_m` 是普通指针参数；CuTe 不参与 MoE 索引语义。
- TMA multicast（`is_tma_multicast_valid`）用到了 cluster 概念，底层 barrier 来自 `cutlass::arch`；读 scheduler 时 **先理解 block 调度**，再查 multicast 细节。

---

## 2.4 1D1D 与 wgrad（Day 5，2h）

> **源码导读尚未成文**（`kernels/07` 待写）；暂读下表 + [kernels/README](../source_code/kernels/README.md)。k-grouped 亦属 1D1D（见 §2.3）。

### 阅读任务

| 文件 | 重点 |
|------|------|
| `csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp` | 输出 FP32、SFB 1D；含 `sm90_k_grouped_fp8_gemm_1d1d` |
| `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh` | 与 1D2D 结构对比 |
| `tests/test_fp8_fp4.py` | wgrad / accumulate 相关 case |

### 自检

- [ ] 能说明 1D1D 用于 wgrad 的原因（FP32 accumulate）
- [ ] 能对比 1D1D 与 1D2D 在 epilogue 上的差异

---

## 阶段总结

| 产出 | 标准 |
|------|------|
| 调用链 | 能从 Python 追到 `sm90_fp8_gemm_1d2d.cuh` |
| 1D2D kernel | 能分段说明 TMA/Math/Epilogue |
| Grouped | 能解释 contiguous/masked/k-grouped 三种格式 |
| 测试 | `test_fp8_fp4.py` 在 SM90 上主要 case 能跑通 |

**下一阶段**：[04-phase3-fp8-sm100.md](./04-phase3-fp8-sm100.md)
