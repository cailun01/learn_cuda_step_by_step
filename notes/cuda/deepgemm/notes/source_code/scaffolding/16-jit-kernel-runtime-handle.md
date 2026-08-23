# 1.3 JIT 编译流程（3/4）：`kernel_runtime.hpp` + `handle.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.3 阅读顺序第 4–5 项  
> **源码**：[`csrc/jit/kernel_runtime.hpp`](../../../csrc/jit/kernel_runtime.hpp)、[`csrc/jit/handle.hpp`](../../../csrc/jit/handle.hpp)  
> **前置**：[14-jit-compiler.md](./14-jit-compiler.md)、[15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md)  
> **关联**：[17-jit-end-to-end-sm90-fp8-gemm.md](./17-jit-end-to-end-sm90-fp8-gemm.md)

---

## 1. 两个类的关系

```text
LaunchRuntime<Derived>          # 模板基类：generate + launch 框架
    ├─ generate(args)           # 调 Derived::generate_impl + include hash
    └─ launch(runtime, args)    # 组 launch config → Derived::launch_impl

KernelRuntime                   # 持有已加载的 cubin
    ├─ LibraryHandle library
    └─ KernelHandle kernel
```

每个具体 kernel 有一个 `*Runtime` 类（如 `SM90FP8Gemm1D2DRuntime`），继承 `LaunchRuntime<Self>`，实现 `generate_impl` 与 `launch_impl`。

---

## 2. `KernelRuntime`：加载 CUBIN

### 2.1 构造流程

```35:83:csrc/jit/kernel_runtime.hpp
    explicit KernelRuntime(const std::filesystem::path& dir_path) {
        const auto cubin_path = dir_path / "kernel.cubin";
        ...
#ifndef DG_JIT_USE_LIBRARY_ENUM_KERNELS
        // cuobjdump -symbols 解析唯一 STT_FUNC 符号名
        ...
        kernel = load_kernel(cubin_path, symbol_names[0], &library);
#else
        kernel = load_kernel(cubin_path, {}, &library);
#endif
```

| 步骤 | 说明 |
|------|------|
| 校验 | `check_validity`：`kernel.cu` 与 `kernel.cubin` 必须同时存在 |
| 找符号 | 默认用 `cuobjdump -symbols` 过滤出 **唯一** kernel 函数名（排除 `vprintf`、`__instantiate_kernel` 等） |
| 加载 | `load_kernel` → `cudaLibraryLoadFromFile` 或 driver API 等价物 |

CUDA Driver ≥ 12.4 可走 `DG_JIT_USE_LIBRARY_ENUM_KERNELS`：枚举 library 内 kernel 数量，要求恰好 1 个，无需解析符号名。

### 2.2 缓存损坏处理

```96:109:csrc/jit/kernel_runtime.hpp
    static bool check_validity(const std::filesystem::path& dir_path) {
        ...
        if (not std::filesystem::exists(dir_path / "kernel.cu") or
            not std::filesystem::exists(dir_path / "kernel.cubin")) {
            printf("Corrupted JIT cache directory ... please run `rm -rf %s`\n", ...);
```

半写入或手动删了 cubin 会导致 assert；按提示删掉对应 cache 子目录即可。

---

## 3. `handle.hpp`：加载与 launch 抽象

根据 CUDA 版本在 **Runtime API** 与 **Driver API（lazy dlopen）** 之间切换。

### 3.1 `load_kernel`

```58:67:csrc/jit/handle.hpp
static KernelHandle load_kernel(const std::filesystem::path& cubin_path, const std::string& func_name,
                                LibraryHandle *library_opt = nullptr) {
    ...
    DG_CUDA_RUNTIME_CHECK(cudaLibraryLoadFromFile(&library, cubin_path.c_str(), ...));
    DG_CUDA_RUNTIME_CHECK(cudaLibraryGetKernel(&kernel, library, func_name.c_str()));
```

Driver API 路径用 `lazy_cuLibraryLoadFromFile` / `lazy_cuModuleLoad`，通过 `dlsym` 延迟绑定 `libcuda.so.1`。

### 3.2 `construct_launch_config`

```75:107:csrc/jit/handle.hpp
static LaunchConfigHandle construct_launch_config(const KernelHandle& kernel,
                                                  const cudaStream_t& stream, const int& smem_size,
                                                  const dim3& grid_dim, const dim3& block_dim,
                                                  const int& cluster_dim, const bool& enable_pdl) {
```

组装：

| 字段 | 来源 |
|------|------|
| `grid_dim` / `block_dim` | `LaunchArgs`（heuristics 的 `num_sms`×线程布局等） |
| `dynamicSmemBytes` | `pipeline_config.smem_size` |
| Cluster | `cluster_dim > 1` 时设 `cudaLaunchAttributeClusterDimension` |
| PDL | `enable_pdl` 时设 `ProgrammaticStreamSerialization` |

### 3.3 `launch_kernel`

```110:114:csrc/jit/handle.hpp
static auto launch_kernel(const KernelHandle& kernel, const LaunchConfigHandle& config, ActTypes&&... args) {
    void *ptr_args[] = { &args... };
    return cudaLaunchKernelExC(&config, kernel, ptr_args);
}
```

Kernel 参数以 **指针数组** 传入，与 CUDA kernel 形参一一对应。

---

## 4. `LaunchRuntime::generate`

见 [15-jit-cache-include-parser.md §4.3](./15-jit-cache-include-parser.md#43-嵌入生成源码)。

**`generate` 只做字符串拼接，不编译、不分配 GPU 资源。**

---

## 5. `LaunchRuntime::launch`

```138:162:csrc/jit/kernel_runtime.hpp
    static void launch(const std::shared_ptr<KernelRuntime>& kernel_runtime, const Args& args) {
        const auto kernel = kernel_runtime->kernel;
        const auto stream = at::cuda::getCurrentCUDAStream();
        LaunchArgs launch_args = args.launch_args;

        launch_args.enable_pdl = device_runtime->get_pdl();  // Python 可覆盖

        const dim3 grid_dim = {launch_args.grid_dim.first, launch_args.grid_dim.second, 1};
        const dim3 block_dim = {launch_args.num_threads, 1, 1};
        auto config = construct_launch_config(kernel, stream, launch_args.smem_size,
                                              grid_dim, block_dim, launch_args.cluster_dim, launch_args.enable_pdl);
        Derived::launch_impl(kernel, config, args);
    }
```

要点：

- 使用 **当前 PyTorch CUDA stream**（`at::cuda::getCurrentCUDAStream()`）
- `enable_pdl` 在 launch 时从 `device_runtime` 读取，覆盖 `LaunchArgs` 构造时的默认值
- 具体传参由 `Derived::launch_impl` 完成

### 5.1 示例：`SM90FP8Gemm1D2DRuntime::launch_impl`

```70:77:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, Args args) {
        DG_CUDA_UNIFIED_CHECK(launch_kernel(kernel, config,
            args.sfb, args.grouped_layout,
            args.gemm_desc.m, args.gemm_desc.n, args.gemm_desc.k,
            args.tensor_map_a, args.tensor_map_b,
            args.tensor_map_d, args.tensor_map_sfa));
    }
```

Host 侧已构造好的 `CUtensorMap` 等 **按值/指针传入 kernel**；与 `generate_impl` 里的模板参数（`BLOCK_*`）分工明确：

| 编译期（JIT 写入 cubin） | 运行期（launch 传入） |
|--------------------------|----------------------|
| `block_m`, `block_n`, `block_k` | `m`, `n`, `k` |
| `num_stages`, `num_tma_threads` | `tensor_map_*` |
| `gemm_type`, `major_sfb` | `sfb` 指针、`grouped_layout` |

---

## 6. `LaunchArgs` 结构

```14:26:csrc/jit/kernel_runtime.hpp
struct LaunchArgs {
    std::pair<int, int> grid_dim;
    int num_threads;
    int smem_size;
    int cluster_dim;
    bool enable_pdl;
```

GEMM 典型赋值（来自 heuristics）：

```129:131:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
        .launch_args = LaunchArgs(config.launch_config.num_sms, config.launch_config.num_threads,
                                  config.pipeline_config.smem_size,
                                  config.layout.get_cluster_size()),
```

- `grid_dim.first = num_sms`：persistent kernel 常启动与逻辑 SM 数相同的 block 数
- `num_threads`：block 内线程数（含 TMA + math warp groups）

---

## 7. `LaunchRuntime` 与 `*Runtime::generate` 的关系

容易混淆的两层命名：

| 调用 | 所属 | 作用 |
|------|------|------|
| `SM90FP8Gemm1D2DRuntime::generate(args)` | 基类 `LaunchRuntime::generate` | 调 `generate_impl` + 加 include hash |
| `compiler->build(name, code)` | `Compiler` | 编译 `code` → 返回 `shared_ptr<KernelRuntime>` |
| `SM90FP8Gemm1D2DRuntime::launch(runtime, args)` | 基类 `LaunchRuntime::launch` | 加载符号 + `launch_impl` |

**典型 Host 函数（如 `sm90_fp8_gemm_1d2d`）三步连写：**

```141:143:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
    const auto code = SM90FP8Gemm1D2DRuntime::generate(args);
    const auto runtime = compiler->build("sm90_fp8_gemm_1d2d", code);
    SM90FP8Gemm1D2DRuntime::launch(runtime, args);
```

`generate` 与 `launch` 共用同一份 `Args`：前者取 `gemm_config` 填模板，后者取 `tensor_map_*` 和指针 launch。

---

## 8. 自检

- [ ] 能说明 `KernelRuntime` vs `LaunchRuntime` 的职责分界
- [ ] 知道 cubin 符号如何解析（cuobjdump 或 enumerate）
- [ ] 能区分 **JIT 编译期常量** 与 **launch 运行时参数**
- [ ] 能说出 `LaunchRuntime::launch` 会覆盖 `enable_pdl` 为 `device_runtime->get_pdl()`

---

## 9. 下一步

[17-jit-end-to-end-sm90-fp8-gemm.md](./17-jit-end-to-end-sm90-fp8-gemm.md) — 从 `gemm.hpp` dispatch 到三步 JIT 的完整示例。
