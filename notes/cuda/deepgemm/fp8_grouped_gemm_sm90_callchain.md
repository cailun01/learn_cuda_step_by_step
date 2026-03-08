# DeepGEMM FP8 GroupedGEMM（仅 SM90）调用链路

本文只分析 DeepGEMM 在 **SM90**（Hopper）上的 FP8 GroupedGEMM 链路，不展开 SM100 分支。

## 1. 总览：Python API 到 CUDA Kernel

```mermaid
flowchart TD
    pyInit[deep_gemm_init_py] --> pyExt[deep_gemm__C_extension]
    pyExt --> pybindRegister[python_api_cpp_register_apis]
    pybindRegister --> gemmRegister[gemm_register_apis]

    gemmRegister --> mGroupedAlias[m_grouped_fp8_alias_to_fp8_fp4]
    gemmRegister --> kGroupedEntry[k_grouped_fp8_gemm_entries]

    mGroupedAlias --> mGroupedCpp[m_grouped_fp8_fp4_gemm_*]
    kGroupedEntry --> kGroupedCpp[k_grouped_fp8_gemm_*]

    mGroupedCpp --> sm90Dispatch1[sm90_m_grouped_fp8_gemm_contiguous_1d2d]
    mGroupedCpp --> sm90Dispatch2[sm90_m_grouped_fp8_gemm_masked_1d2d]
    kGroupedCpp --> sm90Dispatch3[sm90_k_grouped_fp8_gemm_1d1d]

    sm90Dispatch1 --> jit2d[generate_build_launch_1d2d]
    sm90Dispatch2 --> jit2d
    sm90Dispatch3 --> jit1d[generate_build_launch_1d1d]

    jit2d --> kernel2d[sm90_fp8_gemm_1d2d_impl]
    jit1d --> kernel1d[sm90_fp8_gemm_1d1d_impl]

    kernel2d --> scheduler2d[Scheduler_with_grouped_layout]
    kernel1d --> scheduler1d[Scheduler_with_grouped_layout_ks]
```

---

## 2. Python 层入口（`deep_gemm/__init__.py`）

Python 暴露的 Grouped FP8 API 有两组：

- `m_grouped_fp8_gemm_nt_contiguous`
- `m_grouped_fp8_gemm_nn_contiguous`
- `m_grouped_fp8_gemm_nt_masked`
- `k_grouped_fp8_gemm_nt_contiguous`
- `k_grouped_fp8_gemm_tn_contiguous`

其中：

- `m_grouped_fp8_gemm_*` 是 C++ 层 `m_grouped_fp8_fp4_gemm_*` 的别名；
- `k_grouped_fp8_gemm_*` 直接是独立绑定入口（不是 `fp8_fp4` 别名）。

---

## 3. pybind 注册层（`csrc/python_api.cpp` + `csrc/apis/gemm.hpp`）

`python_api.cpp` 里 `PYBIND11_MODULE` 调用 `deep_gemm::gemm::register_apis(m)`，把 GEMM API 注册到 `_C` 模块。

在 `gemm.hpp` 的 `register_apis(...)` 中：

1. 先 `m.def(...)` 注册真实函数：
   - `m_grouped_fp8_fp4_gemm_nt_contiguous`
   - `m_grouped_fp8_fp4_gemm_nn_contiguous`
   - `m_grouped_fp8_fp4_gemm_nt_masked`
   - `k_grouped_fp8_gemm_nt_contiguous`
   - `k_grouped_fp8_gemm_tn_contiguous`
2. 再做 alias：
   - `m_grouped_fp8_gemm_nt_contiguous -> m_grouped_fp8_fp4_gemm_nt_contiguous`
   - `m_grouped_fp8_gemm_nn_contiguous -> m_grouped_fp8_fp4_gemm_nn_contiguous`
   - `m_grouped_fp8_gemm_nt_masked -> m_grouped_fp8_fp4_gemm_nt_masked`

---

## 4. C++ API 层：`m_grouped` 主线（MoE 常用）

### 4.1 `m_grouped_fp8_gemm_nt_contiguous`

对应真实实现是 `m_grouped_fp8_fp4_gemm_nt_contiguous(...)`，核心流程：

1. 校验 layout/shape/dtype（`A:[M,K], B:[G,N,K], D:[M,N]`）。
2. 通过 `transform_sf_pair_into_required_layout(...)` 把 `sfa/sfb` 转成计算需要的布局。
3. **SM90 分支**：
   - 条件：`arch_major == 9 && sfa.scalar_type() == torch::kFloat`
   - 调用：`sm90_m_grouped_fp8_gemm_contiguous_1d2d(...)`

> 说明：`nn` 版本只是对 `b` 做 `transpose(1,2)` 后复用 `nt` 路径。

### 4.2 `m_grouped_fp8_gemm_nt_masked`

对应真实实现是 `m_grouped_fp8_fp4_gemm_nt_masked(...)`，在校验分组 shape 与 `masked_m` 后：

- **SM90 分支**调用 `sm90_m_grouped_fp8_gemm_masked_1d2d(...)`。

---

## 5. C++ API 层：`k_grouped` 主线

### 5.1 `k_grouped_fp8_gemm_nt_contiguous`（SM90 真正可用）

核心流程：

1. 限制 recipe 必须是 `(1,1,128)`（固定 1D1D kernel）。
2. 校验 `ks` 与 `a/b/d` 的拼接尺寸一致。
3. `transform_k_grouped_sf_into_required_layout(...)` 处理 `sfa/sfb`。
4. 分配 `tensor_map_buffer`（每个 SM 4 份 `CUtensorMap`，用于 A/B 双缓冲 tensormap）。
5. **SM90 分支**调用 `sm90_k_grouped_fp8_gemm_1d1d(...)`。

### 5.2 `k_grouped_fp8_gemm_tn_contiguous`（不走 SM90）

这个入口在当前实现里只分发到 `arch_major == 10`（SM100），不走 SM90。

因此，若只看 SM90，`k_grouped` 需要使用 `k_grouped_fp8_gemm_nt_contiguous` 这条链路。

---

## 6. SM90 JIT Runtime 层

### 6.1 `m_grouped` -> `sm90_fp8_gemm_1d2d.hpp`

`sm90_m_grouped_fp8_gemm_contiguous_1d2d(...)` / `sm90_m_grouped_fp8_gemm_masked_1d2d(...)` 会：

1. 调 `get_best_config<SM90ArchSpec>(GemmType::MGroupedContiguous/MGroupedMasked, KernelType::Kernel1D2D, ...)` 选块大小、stage、multicast 等参数。
2. 构造 `tensor_map_a/b/d/sfa` 描述符。
3. 组装 `SM90FP8Gemm1D2DRuntime::Args`（其中 `grouped_layout` 指向 `m_indices` 或 `masked_m`）。
4. 通过 `generate(args)` 生成包含 `sm90_fp8_gemm_1d2d_impl<...>` 实例化代码。
5. `compiler->build(...)` JIT 编译并 `launch(...)`。

### 6.2 `k_grouped` -> `sm90_fp8_gemm_1d1d.hpp`

`sm90_k_grouped_fp8_gemm_1d1d(...)` 会：

1. 以 `max_k` 调 `get_best_config<SM90ArchSpec>(GemmType::KGroupedContiguous, KernelType::Kernel1D1D, ...)`。
2. 计算 `sum_k/sum_sf_k`，并用 `ks_tensor` 作为 grouped layout 元信息。
3. 设置 `gmem_a_ptr/gmem_b_ptr/grouped_layout/tensor_map_buffer` 到 runtime args。
4. `generate -> build -> launch`，实例化并发射 `sm90_fp8_gemm_1d1d_impl<...>`。

---

## 7. CUDA Kernel 层（`.cuh`）

### 7.1 1D2D kernel（`sm90_fp8_gemm_1d2d.cuh`）

kernel 入口：

- `sm90_fp8_gemm_1d2d_impl(float* sfb, int* grouped_layout, ...)`

关键点：

- `Scheduler<kGemmType,...>(shape_m, shape_n, shape_k, grouped_layout)` 驱动 block 调度；
- `grouped_layout` 在 `MGroupedContiguous/MGroupedMasked` 下提供分组映射；
- TMA warp-group 负责搬运 A/B/SF，math warp-group 做 WGMMA 与 scale promotion；
- 最终 TMA store 写回 D。

### 7.2 1D1D kernel（`sm90_fp8_gemm_1d1d.cuh`）

kernel 入口：

- `sm90_fp8_gemm_1d1d_impl(__nv_fp8_e4m3* gmem_a_ptr, __nv_fp8_e4m3* gmem_b_ptr, int* grouped_layout, cute::TmaDescriptor* tensor_map_buffer, ...)`

关键点：

- 支持 `GemmType::Normal` 与 `GemmType::KGroupedContiguous`；
- `KGroupedContiguous` 下通过 `grouped_layout`（即 `ks_tensor`）和 scheduler 动态切换每组 `shape_k`；
- kernel 内更新 A/B tensor map 的 global addr 和 inner stride，实现变长 K 分组的连续拼接访问。

---

## 8. 只看 SM90 的最终结论

1. `m_grouped_fp8_gemm_{nt,nn}_contiguous`、`m_grouped_fp8_gemm_nt_masked` 是 `m_grouped_fp8_fp4_*` 的 Python 别名。
2. 这三条 `m_grouped` 链路在 SM90 都落到 `sm90_m_grouped_fp8_gemm_*_1d2d`，最终运行 `sm90_fp8_gemm_1d2d_impl<...>`。
3. `k_grouped_fp8_gemm_nt_contiguous` 在 SM90 落到 `sm90_k_grouped_fp8_gemm_1d1d`，最终运行 `sm90_fp8_gemm_1d1d_impl<...>`。
4. `k_grouped_fp8_gemm_tn_contiguous` 当前代码只走 SM100 分支；若严格限定 SM90，可忽略此入口。
5. Grouped 的本质调度都在 CUDA kernel 内的 `Scheduler<kGemmType,...>`，输入的 `grouped_layout/ks_tensor` 只是把分组元信息传给 scheduler。

# 与 GEMM 的不同
不完全一样，**“内核框架相同，但实例化和调度模式不同”**。

- **普通 FP8 GEMM**（`fp8_gemm_*` / `fp8_fp4_gemm_*`）在 SM90 下走  
  - `sm90_fp8_gemm_1d1d_impl<..., GemmType::Normal, ...>` 或  
  - `sm90_fp8_gemm_1d2d_impl<..., GemmType::Normal, ...>`
- **FP8 GroupedGEMM** 在 SM90 下走  
  - `m_grouped`: `sm90_fp8_gemm_1d2d_impl<..., GemmType::MGroupedContiguous/MGroupedMasked, ...>`  
  - `k_grouped(nt)`: `sm90_fp8_gemm_1d1d_impl<..., GemmType::KGroupedContiguous, ...>`

所以结论是：

1. 不是“完全同一个 kernel 直接复用”；
2. 但确实复用了同一套 `.cuh` kernel 模板（`1d1d` / `1d2d`）；
3. 真正差异在模板参数（尤其 `GemmType`）、`Scheduler` 行为和输入的 `grouped_layout/ks_tensor`。  
   也就是：**同一内核家族，不同特化实例**。