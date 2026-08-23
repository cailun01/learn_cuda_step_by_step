
# 1.1 Runtime & Heuristics（2/7）：`apis/runtime.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 2 项  
> **源码**：[`csrc/apis/runtime.hpp`](../../../csrc/apis/runtime.hpp)

---

## 1. 它是什么？

`runtime.hpp` **不包含业务逻辑**，只做一件事：用 **pybind11** 把 C++ 侧的 `DeviceRuntime` / `HeuristicsRuntime` 单例配置，以及 JIT 初始化入口，**注册到 Python 模块** `deep_gemm._C`。

```text
Python: deep_gemm.set_num_sms(128)
           │
           ▼
  _C.set_num_sms  ← runtime.hpp 里 m.def(...)
           │
           ▼
  device_runtime->set_num_sms(...)  ← LazyInit 单例
```

它是 **Host Runtime 的 Python 绑定层**；与 `layout.hpp`（layout / 对齐）、`gemm.hpp`（算子）并列。

---

## 2. 文件结构

| 部分 | 说明 |
|------|------|
| `DG_TENSORMAP_COMPATIBLE` | 为真时才 include `compiler.hpp`，`init()` 才做 JIT 路径准备 |
| `#include device_runtime.hpp` | 拉入 `device_runtime` 单例 |
| `#include heuristics/runtime.hpp` | 拉入 `heuristics_runtime` 单例 |
| `register_apis(m)` | 扩展模块入口调用，向 `m` 注册函数 |

命名空间 **`deep_gemm::runtime`** 表示 API 分类，与 `DeviceRuntime` 类无关。

---

## 3. pybind11 注册原理（`register_apis` 是什么？）

> 本篇的 `register_apis` 是 **DeepGEMM 自己约定的普通 C++ 函数**，不是 pybind11 库里的关键字。  
> 全库 `_C` 注册表见 [01-api-bindings.md](../kernels/01-api-bindings.md) §2。

### 3.0 必要背景（读 `python_api.cpp` 之前）

#### 3.0.1 Python 单独跑不了 DeepGEMM 的 C++ 内核

`fp8_gemm_nt`、`set_num_sms` 等实现在 **C++/CUDA** 里。Python 解释器只会执行 `.py` 字节码，因此需要一座桥：

```text
Python 世界                          C++ 世界
──────────                          ────────
import deep_gemm._C          →      共享库 _C.so（编译产物）
deep_gemm._C.set_num_sms(8)  →      胶水函数 → device_runtime->...
```

这座桥在 CPython 里叫 **扩展模块（extension module）**：一个 `.so`（Linux）/ `.pyd`（Windows），导出 Python 规定的初始化入口，并在初始化时往模块里填入可调用的对象。

#### 3.0.2 不用 pybind11 时长什么样（建立直觉）

CPython 原生方式要手写 **方法表** + **模块初始化函数**，概念上类似：

```text
// 概念示意，不是 DeepGEMM 源码
static PyMethodDef methods[] = {
    {"set_num_sms", (PyCFunction)wrap_set_num_sms, METH_VARARGS, "doc"},
    {NULL, NULL, 0, NULL}
};

PyMODINIT_FUNC PyInit__C(void) {
    PyObject* m = PyModule_Create(&module_def);
    // 还要自己：解析 PyObject* args → C++ int，处理异常，转换返回值 …
    return m;
}
```

每多绑一个函数，就要多写一套 **参数解析 / 类型检查 / 错误处理**。`torch::Tensor` 这类类型更麻烦。

#### 3.0.3 pybind11 做了什么

**pybind11** 是头文件库，用 C++ 模板在**编译期**生成上面的胶水代码。你只写：

```cpp
m.def("set_num_sms", [&](int n) { ... });
```

编译器 + pybind 会生成一个 Python 可调用的 `PyCFunction`，内部自动完成 `PyObject*` ↔ `int` / `torch::Tensor` 等转换。

可以把它记成：

| 角色 | 类比 |
|------|------|
| 你写的 `m.def` | 「登记簿」上写：Python 叫啥名、对应哪段 C++ |
| pybind11 生成的代码 | 自动写的翻译员（每个 API 一份） |
| `PYBIND11_MODULE` | 模块第一次 import 时跑的「开业登记」流程 |

#### 3.0.4 `python_api.cpp` 第 16–28 行在干什么（逐行）

DeepGEMM 真正的模块入口只有这一处（[`csrc/python_api.cpp`](../../../csrc/python_api.cpp)）：

```cpp
// ReSharper disable once CppParameterMayBeConstPtrOrRef
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "DeepGEMM C++ library";

    // TODO: make SM80 incompatible issues raise errors
    deep_gemm::attention::register_apis(m);
    deep_gemm::einsum::register_apis(m);
    deep_gemm::hyperconnection::register_apis(m);
    deep_gemm::gemm::register_apis(m);
    deep_gemm::layout::register_apis(m);
    deep_gemm::mega::register_apis(m);
    deep_gemm::runtime::register_apis(m);
}
```

| 行 / 片段 | 背景含义 |
|-----------|----------|
| `PYBIND11_MODULE(..., m)` | **宏**，展开后相当于 CPython 要求的 `PyInit__C`（模块名由构建宏 `TORCH_EXTENSION_NAME` 决定，此处为 `_C`）。**第一次** `import deep_gemm._C` 时由解释器调用，且通常只调用一次。 |
| 参数 `m` | 类型 `pybind11::module_`，代表**正在创建的** Python 模块对象（类似空的 `module` 实例）。后面所有 `m.def` 都是往这个对象上挂属性。 |
| `m.doc() = "..."` | 设置模块文档字符串，即 `deep_gemm._C.__doc__`。 |
| 七个 `register_apis(m)` | **项目内部分工**：每个 `apis/*.hpp` 里有一个 `static void register_apis(pybind11::module_& m)`，内部多次 `m.def(...)` / `m.attr(...)`。传的是**同一个** `m`，所以最后全进**同一个** `_C` 模块。 |
| 顺序 | attention → … → runtime **无**「必须先注册 runtime」的硬性依赖，只是代码组织；等价于把七个文件的 `m.def` 抄进一个长函数。 |
| 没有 `register_apis` 的「魔法」 | 它就是普通 C++ 函数调用；名字是 DeepGEMM 约定，换名成 `fill_module(m)` 行为一样。 |

#### 3.0.4.1 为什么 `register_apis` 写成 `static`？

七个 `apis/*.hpp` 里都是同一形态，例如本篇：

```cpp
namespace deep_gemm::runtime {

static void register_apis(pybind11::module_& m) {
    m.def("set_num_sms", ...);
    // ...
}

} // namespace
```

这里的 **`static` 是 C++ 命名空间作用域函数的「内部链接（internal linkage）」**，不是类成员函数意义上的 static，也和 `DeviceRuntime` 里「类静态成员」不是一回事。

**背景：实现写在头文件里**

DeepGEMM 把 `register_apis` 的**函数体**直接放在 `.hpp` 中，由 [`python_api.cpp`](../../../csrc/python_api.cpp) `#include` 各 `apis/*.hpp` 后调用。头文件可能被**多个** `.cpp` **编译单元（TU，Translation Unit）** 包含（直接包含或经其它头间接包含）。

> **术语速查**  
> - **TU**（Translation Unit，翻译单元 / 编译单元）：一个 `.cpp` 经 `#include` 展开后，交给编译器生成一个 `.o` 的那份输入；每个 TU 独立编译。  
> - **ODR**（One Definition Rule，单一定义规则）：C++ 要求非 inline 的函数/变量等在**整个程序**里只能有**一份**定义；违反时链接报错或未定义行为。

| 若头文件里写 `void register_apis(...)`（无 static / inline） | 后果 |
|---------------------------------------------------------------|------|
| 每个包含该头的 `.cpp` 都生成一份函数定义 | 链接阶段出现多个同名符号 |
| 典型报错 | `multiple definition of deep_gemm::runtime::register_apis` |

加上 **`static`** 后：每个 TU 里各有一份**私有副本**，符号不导出到链接器全局表，**不会**与其它 `.cpp` 里的副本冲突。对 DeepGEMM 而言，只有 `python_api.cpp` 会调用本 TU 里的 `runtime::register_apis`，行为正确。

**和「七个文件都叫 register_apis」不矛盾**

每个文件处在**不同命名空间**里，全名其实不同：

| 文件 | 全名 |
|------|------|
| `runtime.hpp` | `deep_gemm::runtime::register_apis` |
| `gemm.hpp` | `deep_gemm::gemm::register_apis` |
| … | … |

即使都叫 `register_apis`，也不会因重名链接失败。加 `static` 要解决的是：**同一个头被多个 `.cpp` include 时，同命名空间内函数重复定义**。

**其它常见写法（DeepGEMM 未采用）**

| 写法 | 说明 |
|------|------|
| `inline void register_apis(...)`（C++17 起） | 允许多个 TU 含**相同**函数体；链接时合并为一份，满足 ODR（单一定义规则） |
| 声明在 `.hpp`，定义在单独 `.cpp` | 全库只有一份符号，头文件只放声明 |
| 匿名命名空间 `namespace { void register_apis... }` | 效果类似 static，内部链接 |

DeepGEMM 选 **`static` + 头文件实现**：改动 API 绑定只需改对应 `apis/*.hpp`，不必再维护 seven 个 `.cpp`，同时避免链接重复定义。

**需要记住的一点**

`register_apis` 的 `static` **不是为了**「只初始化一次」或「单例」——**一次注册**来自 `import _C` 时 `PYBIND11_MODULE` 只跑一遍，与 `static` 关键字无关。

**宏展开后（概念级，不必背）：**

```text
import deep_gemm._C
    → 加载 deep_gemm/_C*.so
    → 调用 PyInit__C()
         → 创建 module 对象 m
         → 执行你写在 PYBIND11_MODULE 花括号里的 C++ 语句
         → 把 m 注册进 sys.modules["deep_gemm._C"]
    → import 完成，Python 侧可见 deep_gemm._C.set_num_sms 等
```

之后每次 `deep_gemm._C.set_num_sms(8)` **不会再**跑 `PYBIND11_MODULE` 花括号；只会跑 pybind 为 `set_num_sms` 生成的那层包装 + 你注册的 lambda。

#### 3.0.5 和 PyTorch 扩展构建的关系

DeepGEMM 的 `_C` 一般通过 **PyTorch 的 cpp_extension / setup** 编译（与 `torch.utils.cpp_extension` 同类流程）：

| 构建时 | 运行时 |
|--------|--------|
| 定义宏 `TORCH_EXTENSION_NAME=_C` | `import deep_gemm._C` 加载对应 `.so` |
| 链接 libtorch、pybind11 头文件 | `torch::Tensor` 等类型已有 pybind 类型转换器 |
| 编译 `python_api.cpp` + 各头文件里的模板实例化 | JIT 内核在**后续** `m.def` 绑定的函数被调用时才可能触发 |

因此：**注册（import 时）** 与 **算子执行（第一次调 GEMM 时 JIT）** 是两条时间线；`runtime.hpp` 里的 `init()` 又在 import 末尾由 Python 主动调一次，配置 JIT 搜索路径（见 §4.4）。

#### 3.0.6 和本篇 `runtime.hpp` 的关系（收束）

```text
python_api.cpp     PYBIND11_MODULE  { … runtime::register_apis(m); }
                              │
                              ▼
runtime.hpp        register_apis(m) { m.def("set_num_sms", …); … }
                              │
                              ▼
device_runtime.hpp  真正的 C++ 单例与业务逻辑
```

读 `python_api.cpp` 时只需记住：**它不负责具体 API 逻辑，只负责在模块诞生时依次调用各子系统的「登记函数」**；具体登记内容在 `runtime.hpp` 等文件里。

---

### 3.1 从 `import deep_gemm._C` 到能调函数

```text
Python:  import deep_gemm._C
              │
              ▼
加载 .so（C++ 扩展）
              │
              ▼
执行 PYBIND11_MODULE 里的代码（只跑一次）
              │
              ├─ deep_gemm::gemm::register_apis(m)
              ├─ deep_gemm::runtime::register_apis(m)   ← 本篇
              └─ …
              │
              每次 m.def("set_num_sms", ...) 在模块上挂一个 Python 可调用对象
              │
              ▼
Python:  deep_gemm._C.set_num_sms
```

等价理解：**在创建 Python 模块时往模块字典里填函数**；`register_apis(m)` 只是「分文件填表」。

入口即 §3.0.4 全文；此处只保留速查：

| 项 | 含义 |
|----|------|
| `_C` | 构建宏 `TORCH_EXTENSION_NAME`，对应 `deep_gemm._C` |
| `m` | `pybind11::module_`，正在创建的 Python 模块 |
| 花括号内代码 | **首次** import `deep_gemm._C` **时执行一次**，不是每次调 API 都执行 |
| 七个 `register_apis` | 向**同一个** `m` 分批 `m.def`，详见 §3.0.4 表格 |

### 3.2 核心 API：`m.def`

以本篇源码为例：

```cpp
static void register_apis(pybind11::module_& m) {
    // 捕获列表写作 [&]；与 ( 之间留空格，避免 Markdown 把 [&](...) 当成链接
    m.def("set_num_sms", [&] (const int& new_num_sms) {
        device_runtime->set_num_sms(new_num_sms);
    });
    m.def("get_num_sms", [&] () {
       return device_runtime->get_num_sms();
    });
```

| 步骤 | 说明 |
|------|------|
| 1 | 在模块 `m` 上注册 Python 名 `"set_num_sms"` |
| 2 | 第二个参数是 C++ **可调用对象**（lambda、函数指针等） |
| 3 | pybind11 生成胶水：Python 调用的 → 转参数类型 → 跑 C++ → 返回值转回 Python |

一次 Python 调用链：

```text
deep_gemm._C.set_num_sms(128)
  → pybind 生成的包装函数
  → C++ int(128)
  → lambda → device_runtime->set_num_sms(128)
```

lambda 使用 **按引用捕获** 列表（C++ 写法为 <code>[&]</code>）；这里实际用到的是 `device_runtime` 等全局/静态指针，模块初始化后一直有效。

### 3.3 DeepGEMM 里两种绑法（对照）

| 写法 | 典型文件 | 示例 |
|------|----------|------|
| **lambda 薄封装** | `runtime.hpp`（本篇） | `m.def("set_num_sms", [&] (int n){ ... })`（捕获列表为 <code>[&]</code>） |
| **直接绑 C++ 函数** | `gemm.hpp` | `m.def("fp8_fp4_gemm_nt", &fp8_fp4_gemm_nt, py::arg("a"), ...)` |
| **Python 别名** | `gemm.hpp` | `m.attr("fp8_gemm_nt") = m.attr("fp8_fp4_gemm_nt")` |

本篇用 lambda：**不把整个 `DeviceRuntime` 类暴露给 Python**，只暴露几个旋钮函数。

`gemm.hpp` 用 `&函数名`：pybind 根据 `torch::Tensor`、`std::optional` 等签名自动写参数转换；`py::arg` 控制 Python 参数名和默认值。

### 3.4 和纯 Python 模块的类比

| Python | pybind + `register_apis` |
|--------|---------------------------|
| 在 `.py` 里 `def set_num_sms(n): ...` | `m.def("set_num_sms", lambda...)` |
| `import pkg` 时执行模块体 | `import _C` 时执行 `PYBIND11_MODULE` 块 |
| 函数是 Python 对象 | 函数底层是 C++ + 类型转换层 |

`deep_gemm/__init__.py` 的 `from ._C import set_num_sms` 只是把**已在** `_C` **注册好的**函数再导出到包顶层；注册动作发生在 C++ 侧。

### 3.5 本篇 `init` 也是普通 `m.def`

```cpp
    m.def("init", [&] (const std::string& library_root_path,
                       const std::string& cuda_home_path_by_python) {
#if DG_TENSORMAP_COMPATIBLE
        Compiler::prepare_init(library_root_path, cuda_home_path_by_python);
        KernelRuntime::prepare_init(cuda_home_path_by_python);
        IncludeParser::prepare_init(library_root_path);
#endif
    });
```

名字叫 `init`，但不是 Python 的 `__init__`；`__init__.py` 在 import 末尾主动调用 `_C.init(包路径, cuda_home)`，配置 JIT 静态路径。

### 3.6 三句话小结

1. **`PYBIND11_MODULE`**（§3.0.4）：等价于 `PyInit__C`，**import 时执行一次**，得到模块对象 `m`。  
2. **`m.def` / `m.attr`**：在 `m` 上挂名字；pybind 负责 Python↔C++ 类型转换。  
3. **`register_apis(m)`**：DeepGEMM 分文件填同一个 `m`；`python_api.cpp` 只调用它们，不写具体 API。

---

## 4. 注册的 Python API

### 4.1 `DeviceRuntime`（6 个）

| Python (`_C`) | C++ 转发 | 作用 |
|---------------|----------|------|
| `set_num_sms` / `get_num_sms` | `device_runtime->...` | 逻辑 SM 上限 |
| `set_tc_util` / `get_tc_util` | `device_runtime->...` | TC 占用 % 旋钮（**heuristics 未用**；见 [01 §4.2](./01-device-runtime.md#42-tc_util--tensor-core-利用率旋钮百分比)） |
| `set_pdl` / `get_pdl` | `device_runtime->...` | PDL 开关 |

见 [01-device-runtime.md](./01-device-runtime.md)。

### 4.2 `HeuristicsRuntime`（2 个）

| Python (`_C`) | C++ 转发 | 作用 |
|---------------|----------|------|
| `set_ignore_compile_dims` | `heuristics_runtime->...` | 是否禁止 JIT 静态化 M/N/K |
| `set_block_size_multiple_of` | `heuristics_runtime->set_block_size_multiple_of` | block 枚举步长倍数 |

**`mk_alignment_for_contiguous_layout` 不在本文件**，在 [`csrc/apis/layout.hpp`](../../../csrc/apis/layout.hpp)。见 [03-heuristics-runtime.md](./03-heuristics-runtime.md)。

### 4.3 `set_block_size_multiple_of` 两种传参

| Python 传入 | 效果 |
|-------------|------|
| 单个 `int` `x` | M、N 倍数均为 `x` |
| `(x, y)` | M 用 `x`，N 用 `y` |

C++ 用 `std::variant<int, std::tuple<int, int>>` 实现一个函数名两种形态。

### 4.4 `init`

在 `DG_TENSORMAP_COMPATIBLE` 下依次调用：

- `Compiler::prepare_init(library_root, cuda_home)`
- `KernelRuntime::prepare_init(cuda_home)`
- `IncludeParser::prepare_init(library_root)`

配置 JIT **静态路径**；与 `LazyInit` 懒构造对象是两回事。未开启宏时 `init` 为空操作。

---

## 5. 与其它 `apis/*.hpp` 分工

| 文件 | 内容 |
|------|------|
| **`runtime.hpp`** | SM/TC/PDL、heuristics 旋钮、`init` |
| **`layout.hpp`** | TMA 对齐、`mk_alignment` |
| **`gemm.hpp`** | GEMM / Mega MoE 算子 |

---

## 6. 自检

- [ ] 本文件是 **pybind 薄封装**，不是 heuristics 算法
- [ ] 能分清哪些 API 走 `device_runtime`、哪些走 `heuristics_runtime`
- [ ] `mk_alignment` 在 **layout.hpp**
- [ ] `init()` 与 `LazyInit` 职责不同
- [ ] 能说明扩展模块、pybind11、`PYBIND11_MODULE` 三者的关系（§3.0）
- [ ] 能解释 `python_api.cpp` 为何只有七个 `register_apis(m)` 调用
- [ ] 能说明头文件里的 `static void register_apis` 是为避免多编译单元（TU）重复定义、违反 ODR（§3.0.4.1）
- [ ] 能区分 **import 时注册** 与 **调用 API 时执行** 的两条时间线
- [ ] 知道 `__init__.py` 的 `from ._C import` 不等于「注册」，注册在 C++ 侧完成

---

## 7. 系列索引

| 篇 | 文档 |
|----|------|
| 01 | [01-device-runtime.md](./01-device-runtime.md) |
| **02**（本篇） | `02-apis-runtime.md` |
| 03 | [03-heuristics-runtime.md](./03-heuristics-runtime.md) |
