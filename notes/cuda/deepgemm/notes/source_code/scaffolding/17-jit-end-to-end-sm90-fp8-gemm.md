# 1.3 JIT 编译流程（4/4）：端到端示例 `sm90_fp8_gemm_1d2d`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.3 阅读顺序第 6 项  
> **源码**：[`csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp`](../../../csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp)  
> **前置**：`14`–`16` 篇、[06-heuristics-sm90.md](./06-heuristics-sm90.md)、[phase0/02-dispatch-fork.md](../phase0/02-dispatch-fork.md)  
> **Device 精读**：Phase 2 [03-phase2-fp8-sm90.md](../../plan/03-phase2-fp8-sm90.md)

---

## 1. 调用链总览

```text
Python: deep_gemm.fp8_gemm_nt(a, sfa, b, sfb, d, ...)
    ↓
csrc/apis/gemm.hpp::fp8_fp4_gemm_nt
    ├─ layout::transform_sf_pair_into_required_layout
    └─ gran_n != 1 → sm90_fp8_gemm_1d2d(...)     # 本篇 Host 函数
           ↓
    ① GemmDesc + get_best_config<SM90ArchSpec>
    ② make_tma_*_desc（Host 构造 CUtensorMap）
    ③ SM90FP8Gemm1D2DRuntime::generate(args)
    ④ compiler->build("sm90_fp8_gemm_1d2d", code)
    ⑤ SM90FP8Gemm1D2DRuntime::launch(runtime, args)
           ↓
Device: sm90_fp8_gemm_1d2d_impl<BLOCK_*, ...>   # .cuh 模板实例
```

Layout 变换 JIT 见 [10-smxx-layout-jit.md](./10-smxx-layout-jit.md)；本篇聚焦 **GEMM 主路径**。

---

## 2. Host 函数：`sm90_fp8_gemm_1d2d`

### 2.1 组装 `GemmDesc` 并选 config

```91:102:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::Kernel1D2D,
        .m = m, .n = n, .k = k, .num_groups = 1,
        ...
        .num_sms = device_runtime->get_num_sms(),
        .tc_util = device_runtime->get_tc_util(), .compiled_dims = compiled_dims
    };
    const auto config = get_best_config<SM90ArchSpec>(desc);
```

`get_best_config` 输出 `GemmConfig`：`layout.block_m/n/k`、`pipeline_config.num_stages`、`launch_config.num_sms/num_threads` 等（详见 [05](./05-heuristics-common.md)、[06](./06-heuristics-sm90.md)）。

### 2.2 构造 TMA 描述符（Host，非 JIT）

```107:123:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    const auto tensor_map_a = make_tma_a_desc(major_a, a, m, k, ...);
    const auto tensor_map_b = make_tma_b_desc(major_b, b, n, k, ...);
    const auto tensor_map_d = make_tma_cd_desc(d, m, ...);
    const auto tensor_map_sfa = make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k, ...);
```

第一遍 **只记传了哪些 M/N/K/block 与 stride**；CuTe/TMA 细节见 [09a-cuTensorMapEncodeTiled.md](./09a-cuTensorMapEncodeTiled.md)。

### 2.3 打包 `Args` 并执行 JIT 三步

```126:143:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    const SM90FP8Gemm1D2DRuntime::Args& args = {
        .gemm_desc = desc,
        .gemm_config = config,
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
        ...
        .tensor_map_a = tensor_map_a,
        ...
    };
    const auto code = SM90FP8Gemm1D2DRuntime::generate(args);
    const auto runtime = compiler->build("sm90_fp8_gemm_1d2d", code);
    SM90FP8Gemm1D2DRuntime::launch(runtime, args);
```

---

## 3. `generate_impl`：写入 cubin 的模板参数

```34:67:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>
...
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<
        {}, {}, {}, {},
        ...
    >);
}};)",
        to_string(args.major_sfb),
        get_compiled_dim(args.gemm_desc.m, 'm', args.gemm_desc.compiled_dims),
        ...
        args.gemm_config.layout.block_m, args.gemm_config.layout.block_n, args.gemm_config.layout.block_k,
        ...
        args.gemm_config.launch_config.num_sms, to_string(args.gemm_desc.gemm_type),
        get_default_epilogue_type(args.epilogue_type));
```

在缓存 `kernel.cu` 里可对照的常量（示例）：

| 模板参数 | 来源 | 典型值 |
|----------|------|--------|
| `BLOCK_M` / `BLOCK_N` / `BLOCK_K` | `gemm_config.layout` | 128 / 128 / 128 等 |
| `NUM_STAGES` | `pipeline_config.num_stages` | 3–5 |
| `NUM_TMA_THREADS` / `NUM_MATH_THREADS` | `launch_config` | 128 / 256 等 |
| `NUM_SMS` | `launch_config.num_sms` | 与 GPU SM 数相关 |
| `m`/`n`/`k` 编译维 | `compiled_dims` + `get_compiled_dim` | 静态化部分维度 |

`__instantiate_kernel()` 强制实例化模板，确保 NVCC 生成可链接的 device 符号。

---

## 4. 同文件其他变体（同一 `*Runtime` 类）

| Host 函数 | `build` 的 `name` | 差异 |
|-----------|-------------------|------|
| `sm90_fp8_gemm_1d2d` | `sm90_fp8_gemm_1d2d` | `GemmType::Normal` |
| `sm90_m_grouped_fp8_gemm_contiguous_1d2d` | `sm90_m_grouped_fp8_gemm_contiguous_1d2d` | `grouped_layout = m_indices` |
| `sm90_m_grouped_fp8_gemm_masked_1d2d` | `sm90_fp8_m_grouped_gemm_masked_1d2d` | `GemmType::MGroupedMasked` |

**`name` 不同 → cache 目录前缀不同**；即使 `generate_impl` 模板参数相同，也不会共用 cubin。

---

## 5. 动手：用缓存目录读 JIT 产物

```bash
export DG_JIT_DEBUG=1
export DG_JIT_CACHE_DIR=/tmp/deep_gemm_cache
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q

# 找最新生成的 1D2D cubin
ls -lt /tmp/deep_gemm_cache/cache/ | head
cat /tmp/deep_gemm_cache/cache/kernel.sm90_fp8_gemm_1d2d.*/kernel.cu
```

阅读 `kernel.cu` 时建议：

1. 第一行 `Includes' hash value` — 头文件依赖指纹
2. `sm90_fp8_gemm_1d2d_impl<...>` 尖括号内的 **BLOCK_*** 与 stages 数字
3. 对比两次不同 M/N 形状是否生成 **不同 hash 子目录**

可选博客：[notes/blog/15.md](../../blog/15.md) §2.1、[notes/blog/19.md](../../blog/19.md) §2。

---

## 6. CuTe/CUTLASS 注意事项（本阶段）

- `make_tma_*_desc`、`cute::UMMA::Major` 出现在 **Host wrapper**，不进入 `generate_impl` 字符串。
- 生成 `.cu` 里 `#include <deep_gemm/impls/...>` 会间接拉取 CuTe 头；**读 BLOCK 常量比读 CuTe 更有学习收益**。
- `include_parser` 不 hash `<cute/*>`；升级 CUTLASS submodule 后若行为异常，可 `rm -rf` 缓存重编。

---

## 7. Phase 1 脚手架串联图

```mermaid
flowchart TB
  API["gemm.hpp dispatch"]
  LAY["layout transform"]
  H["get_best_config"]
  TMA["make_tma_*_desc"]
  GEN["*Runtime::generate"]
  BUILD["compiler->build"]
  LAUNCH["*Runtime::launch"]
  CUH["sm90_fp8_gemm_1d2d.cuh"]

  API --> LAY --> H
  H --> TMA
  H --> GEN
  TMA --> GEN
  GEN --> BUILD --> LAUNCH --> CUH
```

| Phase 1 篇章 | 在本示例中的位置 |
|--------------|------------------|
| 01–03 Runtime | `num_sms`、`pdl`、`compiled_dims` |
| 05–06 Heuristics | `get_best_config` → `GemmConfig` |
| 08–11 Layout | dispatch 前的 `transform_sf`（另走 layout JIT） |
| **14–17 JIT** | `generate` / `build` / `launch` |

---

## 8. 自检

- [ ] 能说明 cache key 包含哪些部分（见 [14](./14-jit-compiler.md)）
- [ ] 能在缓存目录打开 `kernel.cu` 并识别 `BLOCK_M` 等编译常量
- [ ] 能说明 `generate` 与 `launch` 共用 `Args` 但消费字段不同
- [ ] 能独立追踪 `fp8_fp4_gemm_nt` → `sm90_fp8_gemm_1d2d` → cubin 全路径

---

## 9. Phase 1 完结 → Phase 2

§1.1 Runtime & Heuristics、`§1.2` Layout、`§1.3` JIT 阅读链至此完结。

**下一阶段**：[03-phase2-fp8-sm90.md](../../plan/03-phase2-fp8-sm90.md) — 精读 `sm90_fp8_gemm_1d2d.cuh` device 侧。

---

## 10. §1.3 系列索引

| 篇 | 文档 | 源码 |
|----|------|------|
| 14 | [14-jit-compiler.md](./14-jit-compiler.md) | `csrc/jit/compiler.hpp` |
| 15 | [15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md) | `cache.hpp`、`include_parser.hpp` |
| 16 | [16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md) | `kernel_runtime.hpp`、`handle.hpp` |
| **17**（本篇） | `17-jit-end-to-end-sm90-fp8-gemm.md` | `sm90_fp8_gemm_1d2d.hpp` |
