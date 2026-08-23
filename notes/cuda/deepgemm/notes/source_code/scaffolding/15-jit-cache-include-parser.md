# 1.3 JIT 编译流程（2/4）：`cache.hpp` + `include_parser.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.3 阅读顺序第 2–3 项  
> **源码**：[`csrc/jit/cache.hpp`](../../../csrc/jit/cache.hpp)、[`csrc/jit/include_parser.hpp`](../../../csrc/jit/include_parser.hpp)  
> **前置**：[14-jit-compiler.md](./14-jit-compiler.md)  
> **关联**：[16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md)

---

## 1. 两个组件的分工

| 组件 | 层级 | 职责 |
|------|------|------|
| `KernelRuntimeCache` | **进程内内存** | 已加载的 `KernelRuntime`（cubin 符号句柄）复用 |
| `IncludeParser` | **生成源码** | 递归 hash `#include <deep_gemm/*>`，嵌入 `code` 前缀 |

磁盘缓存由 `Compiler::build` 管理（目录存在即命中）；`KernelRuntimeCache` 避免 **同一进程内重复 `cuModuleLoad`**。

---

## 2. `KernelRuntimeCache`

```18:26:csrc/jit/cache.hpp
    std::shared_ptr<KernelRuntime> get(const std::filesystem::path& dir_path) {
        if (const auto iterator = cache.find(dir_path); iterator != cache.end())
            return iterator->second;

        if (KernelRuntime::check_validity(dir_path))
            return cache[dir_path] = std::make_shared<KernelRuntime>(dir_path);
        return nullptr;
    }
```

```text
compiler->build(name, code)
    ↓
get(dir_path)
    ├─ 内存 map 有 dir_path → 返回已有 KernelRuntime
    ├─ 磁盘 dir_path 合法（kernel.cu + kernel.cubin）→ 构造 KernelRuntime → 放入 map
    └─ 目录不存在 → 返回 nullptr → Compiler 走编译分支 → 再 get
```

**key** 是缓存目录的完整路径字符串（含 `kernel.{name}.{hash}`），不是单独的 `name`。

注意：

- **无容量淘汰**（源码 TODO: consider cache capacity）——进程生命周期内一直增长。
- `KernelRuntime` 析构时 `unload_library`，但 map 持有 `shared_ptr`，只要 map 里还有条目就不会卸载。

---

## 3. `IncludeParser`：为何需要头文件 hash？

JIT 生成的 `code` 通常只有一行 `#include <deep_gemm/impls/xxx.cuh>` + 模板实例化。**真正的大段 kernel 实现都在被 include 的头文件里**。

若 cache key 只 hash `code` 字符串本身，**修改 `.cuh` 却不会触发重编译**。

`IncludeParser` 递归读取 `#include <deep_gemm/...>` 链，把依赖头文件内容纳入 hash。

---

## 4. `get_hash_value` 算法

### 4.1 解析 include

```16:37:csrc/jit/include_parser.hpp
    static std::vector<std::string> get_includes(const std::string& code, ...) {
        const std::regex pattern(R"(#\s*include\s*[<"][^>"]+[>"])");
        ...
                if (filename.substr(0, 9) == "deep_gemm")  // We only parse `<deep_gemm/*>`
                    includes.push_back(filename);
```

**只处理** `#include <deep_gemm/...>` 形式；相对路径、`#include "..."` 会 `DG_HOST_UNREACHABLE`。

**不 hash**：

- `#include <cute/...>`、`#include <cuda.h>` 等第三方头
- 理由：DeepGEMM 头文件变更才是主要迭代对象；CuTe 通过 symlink 固定版本，且 hash 全树代价过高

### 4.2 递归 hash

```47:53:csrc/jit/include_parser.hpp
    std::string get_hash_value(const std::string& code, const bool& exclude_code = true) {
        std::stringstream ss;
        for (const auto& i: get_includes(code))
            ss << get_hash_value_by_path(library_include_path / i) << "$";
        if (not exclude_code)
            ss << "#" << get_hex_digest(code);
        return get_hex_digest(ss.str());
    }
```

`get_hash_value_by_path`：

1. 读文件全文
2. 对其中的 `deep_gemm` includes **递归**调用
3. 用 `cache` map 检测环（`nullopt` 占位表示正在访问）

顶层 `get_hash_value(code)` 默认 `exclude_code=true`：只 hash **依赖树**，不含外层 wrapper 字符串。

### 4.3 嵌入生成源码

在 `LaunchRuntime::generate` 中：

```122:135:csrc/jit/kernel_runtime.hpp
    static std::string generate(const Args& args) {
        auto code = Derived::generate_impl(args);

        static std::string include_hash;
        if (include_hash.empty())
            include_hash = include_parser->get_hash_value(code);

        code = fmt::format("// Includes' hash value: {}\n{}", include_hash, code);
```

设计要点：

- `include_hash` 是 **static**，假设同一 `*Runtime` 类的 `generate_impl` 的 include 集合不变（通常只有一条 `#include <deep_gemm/impls/...>`）
- 注释行进入 `code` → 进入 `compiler->build` 的第四段 → **头文件变更会改变 include_hash → 改变最终 digest**

打开缓存目录里的 `kernel.cu`，第一行通常是：

```cpp
// Includes' hash value: a1b2c3d4...
#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>
...
```

---

## 5. 完整 cache 失效条件

| 变更 | 是否新 cubin |
|------|-------------|
| 修改 `deep_gemm/include/deep_gemm/**` 被 include 的头 | 是（include hash 变） |
| heuristics 选出不同 `block_m/n/k`、`num_stages` 等 | 是（`generate_impl` 填入的模板参数变 → `code` 变） |
| 换 GPU arch（`sm_90` → `sm_100`） | 是（`flags` 变） |
| 换 NVCC 版本 | 是（`signature` 变） |
| 仅改 `csrc/apis/gemm.hpp` dispatch（不改模板参数） | 否（若最终 `code` 相同） |
| 改 `third-party/cutlass` CuTe 头 | **不一定**（不在 include_parser 主路径） |

---

## 6. 与 layout JIT 的对比

[10-smxx-layout-jit.md](./10-smxx-layout-jit.md) 中 layout kernel 同样走 `compiler->build`，但：

| | GEMM（如 1D2D） | Layout（如 transpose） |
|--|-----------------|------------------------|
| `name` | `sm90_fp8_gemm_1d2d` 等 | `transpose_fp32` 等 |
| 模板参数来源 | `get_best_config` heuristics | Host 写死 `sf_k`、`block_mn` |
| include hash | 同一 `.cuh` 族共享机制 | 同一机制 |

---

## 7. 自检

- [ ] 能区分 **磁盘 cache**（`Compiler::build`）与 **内存 cache**（`KernelRuntimeCache`）
- [ ] 能说明 include hash 只覆盖 `#include <deep_gemm/*>` 的原因
- [ ] 知道 `kernel.cu` 第一行的 `Includes' hash value` 从哪来
- [ ] 能解释改 `.cuh` 后为何旧 cubin 不会悄悄复用

---

## 8. 下一步

[16-jit-kernel-runtime-handle.md](./16-jit-kernel-runtime-handle.md) — `KernelRuntime` 加载 cubin 与 `LaunchRuntime::launch`。
