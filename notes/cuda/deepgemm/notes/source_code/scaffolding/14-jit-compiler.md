# 1.3 JIT 编译流程（1/4）：`compiler.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.3 阅读顺序第 1 项  
> **源码**：[`csrc/jit/compiler.hpp`](../../../csrc/jit/compiler.hpp)  
> **前置**：[01-device-runtime.md](./01-device-runtime.md)、[phase0/01-arch-birdview.md §2.1](../phase0/01-arch-birdview.md#21-cuh-何时编译)  
> **关联**：[15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md)、[16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md)

---

## 1. 它在 DeepGEMM 里扮演什么角色？

`Compiler` 是 JIT 管线的 **编译与磁盘缓存中枢**：接收 JIT wrapper 拼出的 `.cu` 源码字符串，调用 NVCC（默认）或 NVRTC，产出 `kernel.cubin`，并管理缓存目录。

```text
*Runtime::generate(args)  →  code 字符串
    ↓
compiler->build(name, code)
    ├─ 内存 cache 命中？→ 直接返回 KernelRuntime
    ├─ 磁盘 cache 命中？→ 加载 cubin → 放入内存 cache
    └─ 未命中 → tmp 目录编译 → 原子 rename → 加载
    ↓
LaunchRuntime::launch(runtime, args)
```

全局单例（`LazyInit`）：

```354:360:csrc/jit/compiler.hpp
static auto compiler = LazyInit<Compiler>([]() -> std::shared_ptr<Compiler> {
    if (get_env<int>("DG_JIT_USE_NVRTC", 0)) {
        return std::make_shared<NVRTCCompiler>();
    } else {
        return std::make_shared<NVCCCompiler>();
    }
});
```

---

## 2. 初始化：`_C.init` 与 `prepare_init`

`import deep_gemm` 时，`__init__.py` 调用 `_C.init(library_root, cuda_home)`，在 `runtime.hpp` 里设置 JIT 静态路径：

```42:47:csrc/apis/runtime.hpp
    m.def("init", [&](const std::string& library_root_path, const std::string& cuda_home_path_by_python) {
#if DG_TENSORMAP_COMPATIBLE
        Compiler::prepare_init(library_root_path, cuda_home_path_by_python);
        KernelRuntime::prepare_init(cuda_home_path_by_python);
        IncludeParser::prepare_init(library_root_path);
#endif
    });
```

| 静态字段 | 来源 | 用途 |
|----------|------|------|
| `Compiler::library_root_path` | `deep_gemm/` 包目录 | 定位 `include/` |
| `Compiler::library_include_path` | `library_root/include` | NVCC `-I`；JIT 头文件根 |
| `Compiler::cuda_home` | Python 传入 | `bin/nvcc`、`bin/cuobjdump` |
| `Compiler::cache_dir_path` | `$HOME/.deep_gemm` 或 `DG_JIT_CACHE_DIR` | 磁盘缓存根 |

`Compiler` 构造时断言上述路径非空；**未调用 `init` 就 JIT 会 assert 失败**。

---

## 3. `build(name, code)`：cache key 与目录布局

### 3.1 签名哈希

```100:102:csrc/jit/compiler.hpp
    std::shared_ptr<KernelRuntime> build(const std::string& name, const std::string& code) const {
        const auto kernel_signature = fmt::format("{}$${}$${}$${}", name, signature, flags, code);
        const auto dir_path = cache_dir_path / "cache" / fmt::format("kernel.{}.{}", name, get_hex_digest(kernel_signature));
```

**cache key 四段**（`$$` 分隔后整体做 hex digest）：

| 段 | 含义 | 示例 |
|----|------|------|
| `name` | JIT wrapper 传入的 kernel 逻辑名 | `"sm90_fp8_gemm_1d2d"` |
| `signature` | 编译器身份 | `"NVCC12.9"` / `"NVRTC12.9"` |
| `flags` | 编译选项（含 `-std=c++20`、`-I`、`-arch=sm_90` 等） | 随 GPU arch、NVCC 版本变化 |
| `code` | **完整生成源码**（含 include hash 注释 + 模板参数） | 不同 `BLOCK_M` → 不同 hash |

磁盘目录：

```text
$DG_JIT_CACHE_DIR/cache/kernel.{name}.{hex_digest}/
    kernel.cu      # 生成源码（NVCC 输入）
    kernel.cubin   # 编译产物
    kernel.ptx     # 仅 DG_JIT_DUMP_ASM/PTX 时
    kernel.sass    # 仅 DG_JIT_DUMP_ASM/SASS 时
```

### 3.2 两级缓存

```text
1. KernelRuntimeCache（进程内 unordered_map）
   key = dir_path 字符串
   命中 → 直接返回已加载的 KernelRuntime（含 cubin 符号句柄）

2. 磁盘目录
   dir_path 存在且 kernel.cu + kernel.cubin 齐全 → 加载进内存 cache
   否则 → 编译
```

### 3.3 先写临时目录，再原子提交到缓存

典型场景：`DG_JIT_CACHE_DIR` 放在 **NFS / Lustre / GPFS** 等共享盘上，**多个训练进程（rank）** 同时第一次编译同一 kernel，都会调用 `compiler->build`。

若直接把 `kernel.cu`、`kernel.cubin` 写到最终目录，其他进程可能在 **cubin 尚未写完** 时就看到目录并尝试加载，得到损坏缓存。网络盘上 `close()` 也不保证其他节点/子进程（如 NVCC）立刻能读到完整数据。

源码采用 **临时目录 → fsync → 目录级 rename**：

```108:143:csrc/jit/compiler.hpp
        const auto tmp_dir_path = make_tmp_dir() / get_uuid();
        ...
        compile(code, tmp_dir_path, tmp_cubin_path);
        fsync_dir(tmp_dir_path);
        std::filesystem::rename(tmp_dir_path, dir_path, error_code);
        if (error_code) {
            safe_remove_all(tmp_dir_path);  // 另一 rank 先写完，用已有目录
        }
```

| 步骤 | 作用 |
|------|------|
| 写到 `cache/tmp/{get_uuid}/` | 编译期对外不可见；`kernel.cu` 与 `kernel.cubin` 都就绪后才提交（`get_uuid` 见 [system-jit-utils.md](../utils/system-jit-utils.md) §6） |
| `put()` / `fsync_dir()` | 刷盘，让同一共享路径上的其他进程、NVCC 子进程能读到完整文件（源码注释：网络盘上仅 `close()` 不够） |
| **rename 整个目录** | 一次性把完整缓存「露面」；比逐个 rename 单文件更少 inode 可见性抖动（源码注释：local 与 network FS 均适用） |
| `rename` 失败 | 说明另一 rank 已创建 `dir_path` → 删掉自己的 tmp，复用已有 cubin |

`KernelRuntime::check_validity` 要求 `kernel.cu` 与 `kernel.cubin` **同时存在**，与上述「整目录提交」策略一致。

清理 tmp 时用 `safe_remove_all` 而非 `std::filesystem::remove_all`：多进程并发操作同一父目录时，粗暴递归删除在网络盘上可能踩到过期目录项（源码注释曾提到 segfault 风险）。

---

## 4. `NVCCCompiler`（默认）

### 4.0 和日常 `nvcc main.cu` 的关系

含 device 代码的 CUDA 工程，最终几乎都要走 **NVIDIA 工具链**。常见两种方式：

| 方式 | 典型用法 | 产物 |
|------|----------|------|
| **NVCC（命令行）** | `nvcc main.cu -o main` | 可执行文件 / `.cubin` / `.ptx` |
| **NVRTC（运行时 API）** | `nvrtcCompileProgram`（进程内，不 fork 子进程） | 内存中的 cubin/ptx |

CMake `enable_language(CUDA)` 底层通常也是调 `nvcc`。

DeepGEMM 里 **两层编译分工不同**：

| 阶段 | 编译器 | 编译什么 |
|------|--------|----------|
| **安装** | 普通 C++ 编译器（g++/clang++） | 仅 `csrc/python_api.cpp` → `deep_gemm._C`（`setup.py` 的 `sources`） |
| **运行时 JIT** | 默认 **NVCC 子进程**；或 `DG_JIT_USE_NVRTC=1` 走 NVRTC | 运行时生成的 `kernel.cu` → `kernel.cubin` |

JIT 的输入 **不是** 仓库里某个固定的 `main.cu`，而是 `*Runtime::generate_impl()` 拼出的字符串（`#include <deep_gemm/impls/...>` + 模板实例化），由 `put()` 写入缓存目录后再交给 NVCC。

### 4.1 构造时确定的 `signature` 与 `flags`

**基类 `Compiler` 构造函数**（所有派生编译器共用）先设公共前缀：

```54:57:csrc/jit/compiler.hpp
        signature = "unknown-compiler";
        flags = fmt::format("-std=c++{} --diag-suppress=39,161,174,177,186,940 "
                            "--ptxas-options=--register-usage-level=10",
                            get_env<int>("DG_JIT_CPP_STANDARD", 20));
```

**`NVCCCompiler` 构造函数**再覆盖 `signature` 并追加 GPU 相关 flags：

```194:208:csrc/jit/compiler.hpp
        nvcc_path = cuda_home / "bin" / "nvcc";
        ...
        signature = fmt::format("NVCC{}.{}", nvcc_major, nvcc_minor);
        const auto arch = device_runtime->get_arch(false, nvcc_major > 12 or nvcc_minor >= 9);
        flags = fmt::format("{} -I{} --gpu-architecture=sm_{} "
                            "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi "
                            "-O3 --expt-relaxed-constexpr --expt-extended-lambda",
                            flags, library_include_path.c_str(), arch);
```

| 字段 | 含义 |
|------|------|
| `signature` | `"NVCC12.9"` 等，来自 `nvcc --version` |
| `-I{library_include_path}` | 指向 `deep_gemm/include/`（含 symlink 的 CuTe 头） |
| `--gpu-architecture=sm_{arch}` | 当前 GPU；SM100 非 minor=1 时可能为 `sm_100a` / `sm_100f`（`device_runtime->get_arch`） |
| `--compiler-options=...` | host 侧 g++ 选项（经 nvcc 转发） |
| `-O3 --expt-relaxed-constexpr ...` | device 侧优化与 constexpr/lambda 扩展 |

`DG_JIT_NVCC_COMPILER` 可覆盖 `nvcc` 可执行文件路径（默认 `{cuda_home}/bin/nvcc`）。

### 4.2 `compile()`：实际执行的 shell 命令

实现位置：**[`csrc/jit/compiler.hpp`](../../../csrc/jit/compiler.hpp) `NVCCCompiler::compile()`**（约 L211–251）。

```211:225:csrc/jit/compiler.hpp
        const auto code_path = dir_path / "kernel.cu";
        put(code_path, code);

        const auto compile_dir = make_tmp_dir();
        const auto command = fmt::format("cd {} && {} {} -cubin -o {} {}",
            compile_dir.c_str(), nvcc_path.c_str(), code_path.c_str(), cubin_path.c_str(), flags);
        ...
        const auto [return_code, output] = call_external_command(command);
```

展开后形如：

```bash
cd {cache/tmp/某子目录} && \
  {cuda_home}/bin/nvcc \
  {缓存目录}/kernel.cu \
  -cubin -o {缓存目录}/kernel.cubin \
  -std=c++20 ... -I{deep_gemm/include} --gpu-architecture=sm_90 ... -O3 ...
```

与 `nvcc main.cu -o main` 的关键差异：

| | 日常 `nvcc main.cu` | DeepGEMM JIT |
|--|---------------------|--------------|
| 输入 `.cu` | 手写源文件 | JIT 生成并 `put()` 到缓存目录 |
| 输出 | 常为可执行文件 | **`-cubin`** → 供 `cudaLibraryLoadFromFile` 加载 |
| 工作目录 | 常为项目根 | 先 **`cd` 到独立 tmp**，避免 cwd 文件名遮蔽标准库头 |
| `-arch` | 手动指定 | 构造 `NVCCCompiler` 时按当前 GPU 写入 `flags` |

要点：

- `kernel.cu` 写在**即将提交的缓存目录**（或编译期的 tmp 目录）——**`DG_JIT_DEBUG` 时要打开看的文件**
- `call_external_command` 在 **[`csrc/utils/system.hpp`](../../../csrc/utils/system.hpp)** 中实现，fork 子进程跑上述 shell（设计说明见 [system-jit-utils.md](../utils/system-jit-utils.md)）
- 设 `DG_JIT_DUMP_ASM` / `DG_JIT_DUMP_PTX` 时会再跑一条 `-ptx` 命令（同文件 L232–241）

亲眼看到完整命令：

```bash
export DG_JIT_DEBUG=1
# 或仅打印编译命令：
export DG_JIT_PRINT_COMPILER_COMMAND=1
python -m pytest tests/test_fp8_fp4.py -k "normal" -q
# 终端输出：Running NVCC command: cd ... && .../nvcc .../kernel.cu -cubin -o .../kernel.cubin ...
```

### 4.3 从 API 到 `nvcc` 的调用链

```text
Python: fp8_gemm_nt / transform_sf_…
    ↓
csrc/jit_kernels/impls/*.hpp   # 如 sm90_fp8_gemm_1d2d.hpp
    const auto code = *Runtime::generate(args);
    const auto runtime = compiler->build(name, code);   // compiler.hpp L100
        └─ 缓存未命中 → NVCCCompiler::compile()         // L211
            └─ call_external_command(nvcc ...)           // system.hpp
    *Runtime::launch(runtime, args);
```

编译器实例在 **`compiler.hpp` L354–360** 的 `LazyInit` 里选择：`NVCCCompiler`（默认）或 `NVRTCCompiler`（`DG_JIT_USE_NVRTC=1`，见 §5，无 shell 命令）。

---

## 5. `NVRTCCompiler`（可选）

`DG_JIT_USE_NVRTC=1` 时启用；`signature = "NVRTC{major}.{minor}"`。

| 对比 | NVCC | NVRTC |
|------|------|-------|
| 调用方式 | 子进程 `nvcc` | 进程内 `nvrtcCompileProgram` |
| 编译速度 | 较慢 | 通常更快（尤其 12.8+ `--pch`） |
| 调试 | 直接看 `kernel.cu` + 命令行 | 看 NVRTC log |
| 生产默认 | **是** | 否（README 提示部分 case 可能有性能损失） |

---

## 6. 调试相关环境变量

| 变量 | 作用 |
|------|------|
| `DG_JIT_DEBUG` | 打印生成源码、NVCC 命令、cubin 路径、launch 配置 |
| `DG_JIT_CACHE_DIR` | 覆盖默认 `~/.deep_gemm` |
| `DG_JIT_USE_NVRTC` | 切换 NVRTC |
| `DG_JIT_NVCC_COMPILER` | 自定义 nvcc 路径 |
| `DG_JIT_CPP_STANDARD` | 默认 C++20 |
| `DG_JIT_DUMP_ASM` / `DG_JIT_DUMP_PTX` / `DG_JIT_DUMP_SASS` | 额外产出 PTX/SASS |
| `DG_JIT_PTXAS_VERBOSE` / `DG_JIT_PTXAS_CHECK` | ptxas 日志 / 禁止 local memory |
| `DG_JIT_PRINT_COMPILER_COMMAND` | 只打印编译命令 |
| `DG_JIT_WITH_LINEINFO` | `-lineinfo` 供 profiler |

---

## 7. 与 `code` 字符串的关系

`build` 的第四段 `code` **已包含**：

1. `LaunchRuntime::generate` 前置的 include hash 注释（见 [15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md)）
2. `generate_impl` 填入的全部模板参数（`BLOCK_M`、`num_stages` 等）

因此：**改 `deep_gemm/include/deep_gemm/*.cuh` 头文件** → include hash 变 → `code` 变 → 新 cache 目录；**改 heuristics 选中 block** → 模板参数变 → 同样新目录。

---

## 8. 自检

- [ ] 能说出 cache key 四段：`name`、`signature`、`flags`、`code`
- [ ] 知道默认缓存路径与 `DG_JIT_CACHE_DIR`
- [ ] 知道 NVCC 默认、NVRTC 用 `DG_JIT_USE_NVRTC=1`
- [ ] 知道 `kernel.cu` 写在缓存目录，是阅读 `BLOCK_*` 常量的首选入口
- [ ] 能说出 JIT 实际命令：`nvcc {缓存}/kernel.cu -cubin -o {缓存}/kernel.cubin {flags}`，实现在 `NVCCCompiler::compile`
- [ ] 能区分安装期 C++ 编译 `_C` 与运行时 JIT 编译 cubin

---

## 9. 下一步

[15-jit-cache-include-parser.md](./15-jit-cache-include-parser.md) — 内存 `KernelRuntimeCache` 与 `IncludeParser` 头文件哈希。
