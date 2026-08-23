# `system.hpp`：JIT 用到的 Host 工具函数

> **源码**：[`csrc/utils/system.hpp`](../../../csrc/utils/system.hpp)  
> **JIT 主消费方**：[`csrc/jit/compiler.hpp`](../../../csrc/jit/compiler.hpp)、[`csrc/jit/kernel_runtime.hpp`](../../../csrc/jit/kernel_runtime.hpp)  
> **关联导读**：[14-jit-compiler.md](../scaffolding/14-jit-compiler.md)、[lazy-init.md](./lazy-init.md)

---

## 1. 为什么单独读这个文件？

DeepGEMM 的 JIT 管线不只有「拼字符串 + 调 NVCC」——**子进程编译、cubin 符号解析、共享盘上的缓存目录**都依赖 `system.hpp` 里一小套 Host 工具。

这些函数体量不大，但有几处值得借鉴的工程细节：

- 环境变量统一入口（`get_env`）
- 子进程输出与退出码处理（`call_external_command`）
- 多进程安全的临时目录命名（`get_uuid`）
- 比 `std::filesystem::remove_all` 更保守的递归删除（`safe_remove_all`）

```text
compiler.hpp / kernel_runtime.hpp
    #include "../utils/system.hpp"
        get_env          → DG_JIT_* 开关、缓存路径
        make_dirs        → cache/tmp、编译临时目录
        get_uuid         → tmp 子目录名
        call_external_command → nvcc、cuobjdump
        safe_remove_all  → 竞态时清理本进程 tmp
```

`include_parser.hpp` 也 `#include` 了本文件，但 **未直接调用** 下表中的 JIT 工具函数（主要为同头文件内的 `get_env` 等预留或历史 include）。

---

## 2. 函数一览

| 函数 | JIT 是否使用 | 主要调用方 |
|------|-------------|------------|
| `get_env` | ✅ | `compiler.hpp`、`kernel_runtime.hpp`、heuristics、`runtime_utils.hpp` 等 |
| `call_external_command` | ✅ | `NVCCCompiler::compile`、`KernelRuntime` 构造（cuobjdump） |
| `make_dirs` | ✅ | `Compiler::make_tmp_dir`、`build()` |
| `get_uuid` | ✅ | `Compiler::build()` 临时目录名 |
| `safe_remove_all` | ✅ | `build()` 中 rename 失败后的 tmp 清理 |
| `collect_files` | ❌ | **全仓库无引用**（递归收集 `.cuh`，或预留工具） |

---

## 3. `get_env` — 环境变量开关

```17:33:csrc/utils/system.hpp
template <typename dtype_t>
static dtype_t get_env(const std::string& name, const dtype_t& default_value = dtype_t()) {
    const auto c_str = std::getenv(name.c_str());
    if (c_str == nullptr)
        return default_value;
    ...
}
```

| 特点 | 说明 |
|------|------|
| 模板特化 | 仅支持 `std::string` 与 `int`；其它类型 compile-time assert |
| 默认值 | 未设置环境变量时返回第二个参数，避免到处判空 |
| JIT 用法 | 几乎一切 `DG_JIT_*` 都经此读取，集中在 `Compiler` 构造与 `compile()` |

**JIT 相关环境变量（经 `get_env` 读取）**：

| 变量 | 类型 | 作用 |
|------|------|------|
| `HOME` | string | 默认缓存根 `~/.deep_gemm` |
| `DG_JIT_CACHE_DIR` | string | 覆盖缓存目录 |
| `DG_JIT_DEBUG` | int | 打印源码、命令、cubin 路径、launch 信息 |
| `DG_JIT_USE_NVRTC` | int | 切换 NVRTC |
| `DG_JIT_NVCC_COMPILER` | string | 自定义 nvcc 路径 |
| `DG_JIT_CPP_STANDARD` | int | 默认 20 |
| `DG_JIT_PRINT_COMPILER_COMMAND` | int | 只打印 nvcc 命令 |
| `DG_JIT_DUMP_ASM` / `PTX` / `SASS` | int | 额外产物 |
| `DG_JIT_PTXAS_VERBOSE` / `PTXAS_CHECK` | int | ptxas 日志 / 禁止 local memory |
| `DG_JIT_WITH_LINEINFO` | int | `-lineinfo` |
| `DG_JIT_PRINT_LOAD_TIME` | int | cubin 加载耗时 |

完整列表见 [14-jit-compiler.md §6](../scaffolding/14-jit-compiler.md#6-调试相关环境变量)。

**可取之处**：Host 侧行为开关 **不** 散落 `getenv` 字符串，便于 grep `DG_JIT_` 与统一默认值。

---

## 4. `call_external_command` — 跑 `nvcc` / `cuobjdump`

```35:49:csrc/utils/system.hpp
static std::tuple<int, std::string> call_external_command(std::string command) {
    command = command + " 2>&1";
    ...
    const auto exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    return {exit_code, output};
}
```

| 细节 | 意图 |
|------|------|
| 追加 `2>&1` | stderr（NVCC 报错、ptxas 警告）并入 `output`，便于 assert 前打印 |
| `popen` + 循环 `fgets` | 同步等待子进程结束，收集全部输出 |
| `WIFEXITED` / `WTERMSIG` | 子进程被 SIGINT 杀死时，**不**把退出码当 0（注释写明 Ctrl+C 场景） |

**JIT 中的两条命令**：

```text
1. NVCCCompiler::compile
   cd {tmp} && {nvcc} {path}/kernel.cu -cubin -o {path}/kernel.cubin {flags}

2. KernelRuntime 构造（未开 DG_JIT_USE_LIBRARY_ENUM_KERNELS 时）
   {cuobjdump} -symbols {path}/kernel.cubin
   → 解析唯一 STT_FUNC 符号名，供 load_kernel 使用
```

NVRTC 路径 **不走** `call_external_command`（进程内 API）。

**可取之处**：薄封装保证「命令 + 退出码 + 合并输出」三件套一致，上层只判 `return_code != 0`。

---

## 5. `make_dirs` — 幂等建目录

```71:81:csrc/utils/system.hpp
static std::filesystem::path make_dirs(const std::filesystem::path& path) {
    const bool created = std::filesystem::create_directories(path, capture);
    if (not (created or capture.value() == 0)) { ... }
    if (created and get_env<int>("DG_JIT_DEBUG"))
        printf("Create directory: %s\n", path.c_str());
    return path;
}
```

| JIT 调用点 | 目录 |
|------------|------|
| `make_tmp_dir()` | `{cache}/tmp` |
| `build()` | `cache/tmp/{get_uuid()}/`、缓存父目录 `cache/` |

已存在时 `capture.value() == 0`，**不报错**；仅新建且 `DG_JIT_DEBUG` 时打印路径。

**可取之处**：返回值仍是 `path`，可链式 `make_dirs(a) / b`，减少临时变量。

---

## 6. `get_uuid` — 临时目录名（非 RFC UUID）

```84:97:csrc/utils/system.hpp
static std::string get_uuid() {
    ss << getpid() << "-"
       << std::hex << ... << dist(gen) << "-" ...;
    return ss.str();
}
```

生成形如：`12345-a3f2b891-00c4e7d2-9b1a004f`（**PID + 三段随机 32 位十六进制**）。

用于 `cache/tmp/{该字符串}/`，避免多 rank、多 kernel 并行 JIT 时 tmp 目录撞名。函数名借用了「uuid」习惯，**不是**标准 UUID v4。

随机种子：`random_device` XOR `steady_clock`，降低多进程同时启动时序列相同的风险。

**可取之处**：比纯随机多绑一层 `getpid()`，调试时能从目录名看出哪个进程写的 tmp。

---

## 7. `safe_remove_all` — 谨慎递归删除

```100:126:csrc/utils/system.hpp
static void safe_remove_all(const std::filesystem::path& path) {
    ...
    for (...) {
        it.increment(ec);   // 先递增迭代器，再删子项
        ...
        safe_remove_all(entry_path);
    }
    std::filesystem::remove(path, ec);
}
```

**仅在一处被 JIT 使用**：`Compiler::build()` 中，当 `rename(tmp, final)` 失败（另一 rank 已提交缓存）时，删掉**本进程**的 tmp 目录。

不用 `std::filesystem::remove_all` 的原因（`compiler.hpp` 注释）：

- 多进程并发操作同一父目录时，`remove_all` 在网络共享盘上可能踩到 **过期目录项**，曾观察到 segfault 风险
- 本实现：先 `increment` 迭代器再删子路径；`error_code` 版 API，失败不抛异常

**可取之处**：共享盘上「删自己的临时垃圾」用最小权限、可容错的路径，而不是一次性 `remove_all` 整树。

---

## 8. `collect_files`（当前未接入 JIT）

递归遍历 `root` 下所有 `.cuh`，排序后返回。**仓库内无任何调用**。

可能用途：批量扫描 kernel 头、未来脚本或测试；读 JIT 管线时可 **跳过**。

---

## 9. 在 JIT 管线中的时序

```mermaid
sequenceDiagram
  participant WR as jit_kernels/*.hpp
  participant B as Compiler::build
  participant S as system.hpp
  participant NV as nvcc 子进程
  participant KR as KernelRuntime

  WR->>B: compiler->build(name, code)
  B->>S: make_dirs / get_uuid
  B->>S: call_external_command(nvcc ...)
  S->>NV: popen shell
  NV-->>S: exit_code + stdout/stderr
  alt rename 失败
    B->>S: safe_remove_all(tmp)
  end
  B->>KR: 加载 kernel.cubin
  KR->>S: call_external_command(cuobjdump ...)
```

---

## 10. 设计要点小结

| 主题 | 做法 |
|------|------|
| 配置 | `get_env` 集中读 `DG_JIT_*`，默认值在调用点写清 |
| 外部工具 | `call_external_command` 统一 popen；编译与符号解析同一套 |
| 缓存并发 | tmp 目录用 `get_uuid`；提交用目录 rename；失败用 `safe_remove_all` |
| 可观测性 | `DG_JIT_DEBUG` 贯穿 `make_dirs` 打印、命令回显、生成源码 dump |

---

## 11. 自检

- [ ] 能说出 JIT 直接用到的 5 个函数，并知道 `collect_files` 未被使用
- [ ] 能解释 `call_external_command` 为何追加 `2>&1`、如何处理信号退出
- [ ] 能解释 `get_uuid` 的组成及在 `cache/tmp/` 下的作用
- [ ] 能说明为何 rename 失败时用 `safe_remove_all` 而不是 `remove_all`

---

## 12. 延伸阅读

- [14-jit-compiler.md](../scaffolding/14-jit-compiler.md) — `build`、`NVCCCompiler::compile`
- [16-jit-kernel-runtime-handle.md](../scaffolding/16-jit-kernel-runtime-handle.md) — cubin 加载与 `cuobjdump`
- [lazy-init.md](./lazy-init.md) — `compiler` 单例的延迟初始化
