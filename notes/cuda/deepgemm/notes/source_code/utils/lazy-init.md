# `LazyInit`：延迟初始化的进程级单例包装

> **源码**：[`csrc/utils/lazy_init.hpp`](../../../csrc/utils/lazy_init.hpp)

---

## 1. 它解决什么问题？

DeepGEMM 里有若干 **重量级 Host 对象**，构造时会做 CUDA/cuBLASLt 初始化、读环境变量、探测路径等：

| 对象 | 文件 | 构造时大致做什么 |
|------|------|------------------|
| `DeviceRuntime` | `csrc/jit/device_runtime.hpp` | `cublasLtCreate`、分配 32MB workspace |
| `Compiler` | `csrc/jit/compiler.hpp` | 解析 `CUDA_HOME`、库路径 |
| `HeuristicsRuntime` | `csrc/jit_kernels/heuristics/runtime.hpp` | heuristics 全局配置 |

若用 **全局变量直接构造**（translation unit 静态初始化），会在 `main()` / `import deep_gemm` 之前或期间 **无条件执行**，即使用户从未跑 GEMM。  
`LazyInit` 把构造推迟到 **第一次真正访问** 时再执行。

---

## 2. 完整源码

```cpp
#pragma once

#include <functional>
#include <memory>

#define DG_DECLARE_STATIC_VAR_IN_CLASS(cls, name) decltype(cls::name) cls::name

namespace deep_gemm {

template <typename T>
class LazyInit {
public:
    explicit LazyInit(std::function<std::shared_ptr<T>()> factory)
        : factory(std::move(factory)) {}

    T* operator -> () {
        if (ptr == nullptr)
            ptr = factory();
        return ptr.get();
    }

private:
    std::shared_ptr<T> ptr;
    std::function<std::shared_ptr<T>()> factory;
};

} // namespace deep_gemm
```

核心就三件事：

1. **`factory`**：返回 `std::shared_ptr<T>` 的 lambda，负责「怎么造对象」
2. **`ptr`**：造好后缓存，后续不再调 factory
3. **`operator->`**：第一次 `->` 时触发 factory，之后直接返回裸指针

---

## 3. 懒加载如何实现？（机制详解）

本节面向 **不太熟悉 C++** 的读者，把「怎么懒」拆成可跟踪的步骤。

### 3.1 盒子里有什么？

`LazyInit` 可以想成一个小盒子，只有两个成员：

| 成员 | 刚创建 `LazyInit` 时 | 作用 |
|------|----------------------|------|
| `ptr` | 空（`nullptr`） | 真正的 `T` 对象建好后放这里 |
| `factory` | 存着 lambda，**还不执行** | 「怎么创建 `T`」的说明书 |

**重点**：构造 `LazyInit` 本身很轻——只保存 lambda，**不会**调用 `make_shared<DeviceRuntime>()`。

### 3.2 核心：`operator->` 里的「空则创建」

每次写 `device_runtime->get_num_sms()`，编译器会先调用 `LazyInit::operator->()`：

```cpp
T* operator -> () {
    if (ptr == nullptr)       // ① 还没创建过？
        ptr = factory();        // ② 这时才执行 factory，创建 T
    return ptr.get();           // ③ 返回真对象的指针
}
```

然后编译器在 ③ 返回的指针上调用 `get_num_sms()`。

**懒加载就懒在 ②**：`factory()` 只在 `ptr` 为空时执行，且 **只执行一次**（之后 `ptr` 一直有值）。

### 3.3 时间线：三个阶段

以 `device_runtime` 为例：

```cpp
static auto device_runtime = LazyInit<DeviceRuntime>([](){
    return std::make_shared<DeviceRuntime>();
});
```

**阶段 A — `import deep_gemm` / 加载 .so**

```text
创建了 LazyInit「壳」
  ├─ factory = lambda（仅保存，未运行）
  └─ ptr = 空

DeviceRuntime 尚未构造
（不会 cublasLtCreate，不会分配 32MB workspace）
```

**阶段 B — 第一次 `device_runtime->get_num_sms()`**

```text
operator-> 被调用
  → ptr 为空
  → 执行 factory()
       → make_shared<DeviceRuntime>()   ← 此时才构造
  → ptr 指向该对象
  → 返回指针 → 调用 get_num_sms()
```

**阶段 C — 第二次及以后 `device_runtime->get_arch_major()`**

```text
operator-> 被调用
  → ptr 已有值，跳过 factory()
  → 直接返回 ptr.get() → 调用 get_arch_major()
```

### 3.4 三个相关的 C++ 概念

#### （1）`static auto device_runtime = ...`

文件级 `static` 表示 **整个进程只有一份** `device_runtime`。所有 `device_runtime->...` 共用同一个 `LazyInit`、同一个 `ptr`，因此 **T 只会被 factory 创建一次**。

#### （2）Lambda：`[](){ return std::make_shared<T>(); }`

传给 `LazyInit` 时 **不会立刻** `make_shared`，只是存进 `factory`；等第一次 `operator->` 才执行。

类比 Python：

```python
def factory():
    return DeviceRuntime()

# 传给 LazyInit 时 factory 还没被调用
lazy = LazyInit(factory)
```

#### （3）`std::shared_ptr<T>`

智能指针，指向堆上的 `T` 并负责释放。`LazyInit` 用 `ptr` 持有对象；`ptr.get()` 取出裸指针，供 `->method()` 使用。

### 3.5 什么算「懒」，什么不算？

| 动作 | 是否懒加载 |
|------|------------|
| 构造 `LazyInit`（保存 lambda） | 否，成本很低 |
| 第一次 `->` 调用 `factory()` | **是，核心** |
| 之后每次 `->` | 否，只读缓存 |

懒加载 **不是** OS 按需分页，而是应用层自己写的 **`if (ptr == nullptr) ptr = factory()`**。

### 3.6 与「不用 LazyInit」对比

```cpp
// 不用懒加载：加载 .so 时立刻构造 DeviceRuntime
static DeviceRuntime device_runtime;

// 用 LazyInit：加载 .so 时只构造壳；DeviceRuntime 等第一次 ->
static auto device_runtime = LazyInit<DeviceRuntime>([]{ ... });
```

### 3.7 涉及的设计模式（直觉版）

`LazyInit` 不是某一种 GoF 模式的完整实现，但可这样理解：

| 模式 | 在 LazyInit 中的体现 |
|------|----------------------|
| **懒加载（Lazy Initialization）** | `ptr` 为空才调 `factory()` |
| **单例（Singleton）** | 外层 `static` 保证进程内一份；**单例靠用法，不靠类本身强制** |
| **工厂方法（Factory Method）** | lambda 负责创建具体类型（如 `NVRTCCompiler` vs `NVCCCompiler`） |
| **薄代理** | `LazyInit` 不是 `T`，但提供 `->` 转发到真对象 |

```text
device_runtime->get_num_sms()
        │
        ▼
┌───────────────┐
│   LazyInit    │  ← 壳：空则 factory()
└───────┬───────┘
        ▼
┌───────────────┐
│ DeviceRuntime │  ← 真对象（static 保证一份）
└───────────────┘
```

---

## 4. 使用方式

### 4.1 典型声明

```cpp
static auto device_runtime = LazyInit<DeviceRuntime>([](){
    return std::make_shared<DeviceRuntime>();
});
```

### 4.2 调用侧写法

```cpp
device_runtime->get_arch_major();
device_runtime->get_num_sms();
compiler->build("sm90_fp8_gemm_1d1d", code);
heuristics_runtime->get_block_m_multiple_of();
```

语法上像指针，实际是 **`LazyInit` 对象 + 重载的 `operator->`**。

### 4.3 仓库中的三处单例

| 变量 | 文件 | factory 逻辑 |
|------|------|--------------|
| `device_runtime` | `device_runtime.hpp` | 固定 `make_shared<DeviceRuntime>()` |
| `heuristics_runtime` | `heuristics/runtime.hpp` | 固定 `make_shared<HeuristicsRuntime>()` |
| `compiler` | `compiler.hpp` | 按 `DG_JIT_USE_NVRTC` 选 `NVRTCCompiler` 或 `NVCCCompiler` |

`compiler` 的 factory 稍复杂——延迟初始化还附带 **运行时分支**：

```354:360:csrc/jit/compiler.hpp
static auto compiler = LazyInit<Compiler>([]() -> std::shared_ptr<Compiler> {
    if (get_env<int>("DG_JIT_USE_NVRTC", 0)) {
        return std::make_shared<NVRTCCompiler>();
    } else {
        return std::make_shared<NVCCCompiler>();
    }
});
```

环境变量在 **首次编译** 时才读，而不是 import 模块时。

---

## 5. 数据流（简化）

```mermaid
flowchart LR
  CALL["device_runtime->get_num_sms()"]
  LI["LazyInit::operator->"]
  CHECK{"ptr == nullptr?"}
  FACT["factory() → make_shared"]
  RET["return ptr.get()"]
  USE["DeviceRuntime::get_num_sms()"]

  CALL --> LI --> CHECK
  CHECK -->|是| FACT --> RET
  CHECK -->|否| RET
  RET --> USE
```

- **第一次** `->`：`factory()` 执行，`shared_ptr` 存入 `ptr`
- **之后** `->`：直接 `ptr.get()`，零 factory 开销

---

## 6. 设计选择

### 6.1 为什么 factory 返回 `shared_ptr<T>`？

- 对象可能体积大、构造贵，用 `shared_ptr` 统一管理生命周期
- 与 DeepGEMM 其它 Host 路径（如 `get_prop()` 返回 `shared_ptr`）风格一致
- factory 里可直接 `make_shared<Derived>()` 赋给 `shared_ptr<Base>`（如 `Compiler` 多态）

`LazyInit` 自身持有一份 `shared_ptr`；外部若拿不到这份指针，仅通过 `->` 访问，**不会增加 refcount**。

### 6.2 为什么只实现 `operator->`，没有 `operator*` / `get()`？

当前用法全是 `xxx->method()`，最小 API 即可。若需要引用，可写 `(*device_runtime)`——但 **未定义 `operator*`**，所以仓库里 **只使用 `->`**。

### 6.3 与 Meyers Singleton 对比

| | `LazyInit` | Meyers Singleton（函数内 static） |
|--|------------|-----------------------------------|
| 写法 | 文件级 `static auto x = LazyInit(...)` | `T& instance() { static T t; return t; }` |
| 初始化时机 | 首次 `->` | 首次调 `instance()` |
| 多态 factory | lambda 里 `make_shared<Derived>` | 需额外设计 |
| 线程安全（C++11+） | **未加锁，见 §7** | Magic static 初始化线程安全 |

DeepGEMM 选择 `LazyInit` 主要是为了 **统一的 lambda factory + 头文件内联声明**，尤其 `compiler` 需要在 factory 里分支。

### 6.4 与「直接 static T obj」对比

```cpp
// 不推荐：TU 静态初始化顺序不确定，且 import 即构造
static DeviceRuntime device_runtime;
```

`LazyInit` 避免：

- import `deep_gemm` 但未使用 CUDA 时也创建 cuBLASLt handle
- 多个 TU 静态对象之间的 **初始化顺序风险**（SIOF）

---

## 7. 局限与注意点

### 7.1 非线程安全

```cpp
T* operator -> () {
    if (ptr == nullptr)
        ptr = factory();  // 无 mutex
    return ptr.get();
}
```

多线程 **同时第一次** 调用 `device_runtime->...`，可能 **重复执行 factory**（极端情况下两份 `DeviceRuntime`、泄漏一份）。  
DeepGEMM 典型场景是 Python 主线程 + GIL 下首次 dispatch，或单线程测试；库未在此处做 double-checked locking。

### 7.2 不可重置

没有 `reset()` / 析构后再建。进程生命周期内 **只初始化一次**；换 GPU device 后也不会自动刷新 `DeviceRuntime` 里缓存的 `cudaDeviceProp`（那是 `DeviceRuntime` 自己的策略，不是 `LazyInit` 的问题）。

### 7.3 `LazyInit` 对象本身的构造

`static auto device_runtime = LazyInit<DeviceRuntime>(...)` 会在 TU 加载时构造 **轻量的** `LazyInit`（只存 factory），**不会** 构造 `DeviceRuntime`。

---

## 8. 同文件宏：`DG_DECLARE_STATIC_VAR_IN_CLASS`

```cpp
#define DG_DECLARE_STATIC_VAR_IN_CLASS(cls, name) decltype(cls::name) cls::name
```

**与 `LazyInit` 无关**，解决另一类问题：类内 **`static` 成员变量** 在头文件里只有声明、必须在 **某一个 .cpp** 里再写定义，否则链接报 undefined reference。

展开示例：

```cpp
// 头文件
class Compiler {
    static std::string cuda_home;
};
DG_DECLARE_STATIC_VAR_IN_CLASS(Compiler, cuda_home);

// 等价于在某个 .cpp：
// std::string Compiler::cuda_home;
```

使用处：`compiler.hpp`、`kernel_runtime.hpp`、`include_parser.hpp` 等。

---

## 9. 自检

- [ ] 能说出 `LazyInit` 延迟的是 **T 的构造**，不是 `LazyInit` 自身的构造
- [ ] 能用自己的话复述 `operator->` 里「空则 factory」的三步
- [ ] 能列举仓库里三个单例：`device_runtime`、`compiler`、`heuristics_runtime`
- [ ] 能解释为何 `compiler` 的 factory 适合放在 lambda 里（NVRTC / NVCC 分支）
- [ ] 知道当前实现 **无锁**，多线程首次并发访问理论上不安全
- [ ] 能区分 `LazyInit` 与 `DG_DECLARE_STATIC_VAR_IN_CLASS` 的用途

---

## 10. 相关阅读

- [01-device-runtime.md](../scaffolding/01-device-runtime.md) — `device_runtime` 单例与 `DeviceRuntime` 职责
- [architecture.md](../arch/architecture.md) — Host 侧整体架构（若已写 JIT / Runtime 章节）
