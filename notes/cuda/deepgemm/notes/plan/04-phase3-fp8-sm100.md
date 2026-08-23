# 第 3 阶段：FP8 GEMM — Blackwell (SM100)

**时长**：Week 3，约 4 天  
**目标**：掌握 SM90→SM100 差异；读懂 1D1D + UE8M0 + FP4；理解 swap_ab 与 2-CTA MMA。

**前提**：完成第 2 阶段（SM90 1D2D 为主），本阶段重点在 **delta** 而非从零读 kernel。

> **CUTLASS/CuTe**：在 SM90 基础上增量学习 **`cute/arch/mma_sm100_umma.hpp`**、2-CTA TMA（`SM100_TMA_2SM_*`）、`ptx/tcgen05.cuh`。Host 侧 `csrc/utils/layout.hpp` 已 include `mma_sm100_umma.hpp` 仅为 `Major` 类型。见 [primer §2.2、§5](./00-cutlass-cute-primer.md)。

---

## 3.1 Layout 与 Dispatch 差异（Day 1，2h）

### SM100 分叉条件

```cpp
// gemm.hpp L95-97
else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
    sm100_fp8_fp4_gemm_1d1d(...);
}
```

SM100 在 dispatch 前 SF 已被 layout transform 为 **INT UE8M0**。

### 阅读任务

| 顺序 | 文件 | 重点 |
|------|------|------|
| 1 | `csrc/apis/layout.hpp` | L47–57：UE8M0 pack 规则 |
| 2 | `csrc/utils/layout.hpp` | L63–77：`get_default_recipe`（SM100：FP32 SF→`(1,128,128)`；INT SF→`(1,1,128)`） |
| 3 | `deep_gemm/include/deep_gemm/impls/smxx_layout.cuh` | `pack_fp32_into_ue8m0`、`transpose_and_pack_*` |
| 4 | `tests/generators.py` | L76–77：SM100 额外 `QuantConfig((128,32,False,True))` 测 FP4-B |

### SM90 vs SM100 Layout 对照

| | SM90 | SM100 |
|--|------|-------|
| SF dtype | FP32 | 主路径 INT (UE8M0 packed)；亦有 legacy FP32 SF |
| 默认 recipe | `(1,128,128)` | FP32 SF→`(1,128,128)`；INT/UE8M0→`(1,1,128)` |
| FP4 权重 | 不支持 | B 侧 `kPackedFP4`，recipe `(128,32)` |
| Major | FP8 强制 K-major | K/MN major 均可 |

### 自检

- [ ] 能解释 UE8M0 是什么、为何 SM100 需要 pack
- [ ] 能说明 FP4-B 的 `QuantConfig((128,32,False,True))` 含义

### CuTe/CUTLASS 注意事项（Layout / UE8M0）

- UE8M0 pack 是 **DeepGEMM layout 语义**；pack 完成后 SF 变为 `torch::kInt`，从而触发 SM100 dispatch。
- `check_ab_fp8_fp4` 里 FP4 的 `k *= 2` 与 **packed dtype** 有关，与 CuTe Layout 无关。
- SM100 允许 MN-major + **swap_ab**：heuristics 在 Host 选是否 swap；kernel 侧 epilogue 用 `sm100_store_cd_swap_ab.cuh`，不是 CuTe 自动换维。

---

## 3.2 Heuristics 差异（Day 2，2h）

### 阅读任务

| 文件 | 重点 |
|------|------|
| `csrc/jit_kernels/heuristics/sm100.hpp` | `swap_ab` 枚举、UTCCP SF block 128 对齐 |
| `csrc/jit_kernels/heuristics/sm90.hpp` | 对比：cluster≤2、1D2D block_n≤192 |
| `csrc/jit_kernels/heuristics/common.hpp` | `get_best_config` 如何调用 ArchSpec |

### SM100 特有策略

| 策略 | 说明 |
|------|------|
| **swap_ab** | m-grouped / 小 shape 时交换 A/B 以优化 |
| **UTCCP SF 对齐** | SF block 需 128 对齐 |
| **m-grouped 固定 block** | 部分场景 block 尺寸固定 |
| **仅 1D1D** | 无 1D2D 变体 |

### 自检

- [ ] 能说明 swap_ab 何时触发、解决什么问题
- [ ] 能对比 SM90/SM100 的 layout 候选集差异

### CuTe/CUTLASS 注意事项（Heuristics）

- `swap_ab` 是 DeepGEMM heuristics 策略，不是 CuTe API；选中后影响 kernel template 参数与 epilogue 路径。
- SM100 的 UTCCP SF 对齐约束写在 `sm100.hpp`，与 Blackwell 硬件 load 路径相关；**先记对齐规则**，再按需查 `cute/arch` 文档。

---

## 3.3 JIT Wrapper + CUDA Kernel（Day 3–4，5h）

### 调用链

```
gemm::fp8_fp4_gemm_nt
  → sm100_fp8_fp4_gemm_1d1d          # csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp
  → sm100_fp8_fp4_gemm_1d1d_impl      # deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh
```

> 注：存在遗留 `sm100_fp8_gemm_1d1d.hpp`，当前 `gemm.hpp` 主路径已统一到 `sm100_fp8_fp4_gemm_1d1d.hpp`。

### 阅读顺序

| 顺序 | 文件 | 重点 | 预计 |
|------|------|------|------|
| 1 | `notes/blog/11.md` | WASP / Blackwell 2-CTA 背景（选读相关章节） | 1h |
| 2 | `csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp` | generate/build/launch、FP4 dtype 处理 | 1h |
| 3 | `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh` | 2-CTA MMA、TMEM、cluster | 2h |
| 4 | `deep_gemm/include/deep_gemm/mma/sm100.cuh` | Blackwell UMMA 抽象 | 30min |
| 5 | `deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh` | 标准 epilogue | 30min |
| 6 | `deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh` | swap_ab epilogue | 30min |
| 7 | `deep_gemm/include/deep_gemm/ptx/tcgen05.cuh` | Blackwell tensor core PTX | 按需 |

### Kernel 阅读分段（`sm100_fp8_fp4_gemm_1d1d.cuh`）

1. **Template 参数**：BLOCK_*, NUM_STAGES, swap_ab 标志
2. **2-CTA cluster 设置**：与 SM90 单 CTA WGMMA 对比
3. **TMEM 分配**：accumulator 在 TMEM 中的布局
4. **Mainloop**：UMMA + UE8M0 scale
5. **Epilogue**：`sm100_store_cd` vs `sm100_store_cd_swap_ab`

### 与 SM90 1D2D 对照表

| 维度 | SM90 1D2D | SM100 1D1D |
|------|-----------|------------|
| MMA 指令 | WGMMA | UMMA (tcgen05) |
| CTA 组织 | warp-specialized | 2-CTA + TMEM |
| SF 格式 | FP32 (1D/2D) | INT UE8M0 |
| FP4 | ❌ | ✅ 可选 B 侧 |
| Epilogue | `transform.cuh` | `sm100_store_cd*.cuh` |
| swap_ab | 无 | 有 |

### CuTe/CUTLASS 注意事项（SM100 Kernel）

| SM90 已学 | SM100 增量 |
|-----------|------------|
| `cute::SM90_TMA_LOAD_2D` | `cute::SM100_TMA_2SM_LOAD_2D`（2-CTA，`tma_copy.cuh`） |
| WGMMA（`ptx/wgmma.cuh`） | UMMA / tcgen05（`ptx/tcgen05.cuh`、`mma/sm100.cuh`） |
| 单 CTA cluster | 2-CTA + TMEM accumulator |
| `ClusterTransactionBarrier` | 仍来自 `cutlass::arch`，用法类似 |

- **不要** 混读 CUTLASS Blackwell 示例 kernel 与 DeepGEMM `sm100_fp8_fp4_gemm_1d1d.cuh`——结构参考 SM90 1D2D 的 warp 分工，指令层换 UMMA。
- `cute::block_rank_in_cluster()` 在 2-CTA TMA 路径中出现（见 `tma_copy.cuh`），表示 cluster 内 CTA 角色。

### 动手

```bash
python -m pytest tests/test_fp8_fp4.py -v
# SM100 上会跑 FP4-B case: QuantConfig((128,32,False,True))
```

### 自检

- [ ] 能说明 2-CTA MMA 与 SM90 WGMMA 的架构差异
- [ ] 能解释 FP4 packed dtype 对 K 维的影响（K 维 ×2）
- [ ] 能说明 swap_ab 在 kernel 与 epilogue 中的体现

---

## 3.4 Grouped GEMM on SM100（Day 4 余，2h）

SM100 grouped GEMM 走 1D1D + swap_ab + MK alignment。

### 阅读任务

| 文件 | 重点 |
|------|------|
| `csrc/apis/gemm.hpp` | `m_grouped_fp8_fp4_*`、`k_grouped_fp8_*` 的 SM100 分支 |
| `csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp` | grouped build 名 |
| `csrc/jit_kernels/heuristics/sm100.hpp` | m-grouped 固定 block |

### 自检

- [ ] 能对比 SM90 grouped（1D2D）与 SM100 grouped（1D1D+swap_ab）的差异

---

## 阶段总结

| 产出 | 标准 |
|------|------|
| Layout | 能解释 UE8M0 pack 全流程 |
| Heuristics | 能说明 swap_ab 策略 |
| Kernel | 能分段说明 SM100 1D1D 的 2-CTA/TMEM mainloop |
| FP4 | 能解释 `(128,32)` recipe 与 packed FP4 的关系 |

**下一阶段**：[05-phase4-mega-moe.md](./05-phase4-mega-moe.md)
