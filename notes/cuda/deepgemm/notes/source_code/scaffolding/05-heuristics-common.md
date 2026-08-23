# 1.1 Runtime & Heuristics（5/7）：`heuristics/common.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 5 项  
> **源码**：[`csrc/jit_kernels/heuristics/common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp)  
> **前置**：[04-heuristics-config.md](./04-heuristics-config.md)（`GemmDesc` / `GemmConfig` 契约）  
> **后续**：[06-heuristics-sm90.md](./06-heuristics-sm90.md)、[07-heuristics-sm100.md](./07-heuristics-sm100.md)（`ArchSpec` 具体实现）

---

## 1. 它是什么？

`common.hpp` 只有 **一个函数**：`get_best_config<ArchSpec>(GemmDesc)`。  
它是 DeepGEMM heuristics 的 **统一入口**——所有 `impls/*.hpp` 在构造完 `GemmDesc` 后都调用它，得到 `GemmConfig`，再交给 `generate_impl` 与 launch。

```text
impls/*.hpp 构造 GemmDesc
    → get_best_config<SM90ArchSpec | SM100ArchSpec>(desc)
    → GemmConfig
    → generate_impl / LaunchRuntime
```

本文件 **不含** tile 枚举规则、周期模型、swizzle 公式——那些都在 `ArchSpec`（`sm90.hpp` / `sm100.hpp`）里。`common.hpp` 只定义 **调用顺序** 与 **ArchSpec 必须实现的接口**。

---

## 2. 全文结构

```13:52:csrc/jit_kernels/heuristics/common.hpp
template <typename ArchSpec>
static GemmConfig get_best_config(const GemmDesc& desc) {
    desc.check_validity();
    // 1. 枚举 layout 候选，按 ArchSpec::compare 选最优
    // 2. 由赢家 layout 派生 storage / pipeline / launch
    // 3. 可选：DG_PRINT_CONFIGS 打印
    return gemm_config;
}
```

| 步骤 | 做什么 | 谁实现 |
|------|--------|--------|
| 校验 | `desc.check_validity()` | `GemmDesc`（[`config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp)） |
| 选 layout | 枚举 → 评分 → `compare` | `ArchSpec::get_layout_candidates` / `get_layout_info` / `compare` |
| 派生其余 config | 由赢家 `Layout` 一次算出 | `ArchSpec::get_storage_config` 等三个函数 |
| 调试输出 | 环境变量控制、去重打印 | 本文件 |

### 2.1 为什么声明为 `static`？

这里的 `static` **不是**「类静态成员函数」，而是 C++ 里命名空间作用域自由函数的 **`static` = 内部链接（internal linkage）**——符号只在本翻译单元（TU）内可见，不导出给链接器。

DeepGEMM 的 Host 实现采用 **header-only impl** 模式：`impls/*.hpp` 里写完整逻辑，经 `apis/*.hpp` 汇总，最终由 [`python_api.cpp`](../../../csrc/python_api.cpp) **一个 TU** 编进扩展 `.so`：

```text
python_api.cpp
  → apis/gemm.hpp, attention.hpp, …
  → impls/sm90_fp8_gemm_1d1d.hpp, sm100_fp8_fp4_gemm_1d1d.hpp, …
  → heuristics/sm90.hpp / sm100.hpp
  → common.hpp  （get_best_config 定义在此）
```

在此模式下，`static` 有三层含义：

| 原因 | 说明 |
|------|------|
| **实现细节，非对外 API** | `get_best_config` 不暴露给 Python，也不放进独立 `.cpp` 的公开头；仅供同 TU 内 `sm90_fp8_gemm_1d1d` 等 `static` 入口调用。与 `ceil_div`、`get_env`、各 `sm*_gemm_*` 入口同属一类 **TU 内私有 helper**。 |
| **头文件定义 + 避免 ODR 冲突** | 函数体写在 `.hpp` 里。若去掉 `static`/`inline`，多个 `.cpp` include 同一头会产生 **重复定义** 链接错误。`static` 让每个 TU 持有自己的副本，符号不外泄。 |
| **与工程惯例一致** | 本仓库 Host 侧工具函数普遍用 `static`（见 `utils/math.hpp`、`utils/system.hpp`、各 `impls/*.hpp`），而非再拆 `.cpp` + 非 static 声明。 |

**易混淆点：**

- **`ArchSpec::get_layout_candidates` 等也是 `static`**——那是 struct 上的静态成员，表示「无需实例即可调用」；与 `get_best_config` 的链接属性是两回事。
- **函数体内的 `static std::unordered_set printed`**——函数内静态局部变量，用于 `DG_PRINT_CONFIGS` 去重；与函数本身的 `static` 无关。
- **现代替代写法**：C++17 起可用 `inline` 自由函数达到类似效果；DeepGEMM 选用 `static` 是既有风格，语义上仍是「头文件里的 TU 局部实现」。

**结论**：`static` 不是因为模板或 heuristics 算法需要，而是因为 **头文件内定义的、仅在本扩展模块内部使用的 helper**——限制链接范围、避免符号污染与重复定义。若将来把 heuristics 拆成独立 `.cpp` 编译单元，可改为单个 TU 内的非 `static` 函数（或匿名命名空间），并在头里只留声明。

---

## 3. `ArchSpec` 接口（模板参数）

`ArchSpec` 不是基类，而是 **带静态方法的 struct**（`SM90ArchSpec`、`SM100ArchSpec`）。`get_best_config` 依赖下面 **6 个静态成员**：

| 方法 | 返回 | 作用 |
|------|------|------|
| `get_layout_candidates(desc)` | `std::vector<Layout>` | 合法 tile / cluster / swap_ab 候选（已在内部做硬约束过滤） |
| `get_layout_info(desc, layout)` | `LayoutInfo` | 对单个候选打分（wave、周期等） |
| `compare(a, b)` | `bool` | **`a` 是否优于 `b`**（非 `std::less` 语义，见 §4） |
| `get_storage_config(desc, layout)` | `StorageConfig` | load/store 块与 swizzle |
| `get_pipeline_config(desc, layout, storage_config)` | `PipelineConfig` | stage 数与 smem 总量 |
| `get_launch_config(desc, layout)` | `LaunchConfig` | grid、线程分工 |

架构常量（如 `smem_capacity`）也在 `ArchSpec` 里，但 **不由** `common.hpp` 直接读取。

### 3.1 为什么用函数模板，而不是抽象基类 + 继承？

`get_best_config<ArchSpec>` 用的是 **编译期多态（static polymorphism）**：`ArchSpec` 不是要被实例化的对象，而是 **policy / traits 类型**——只提供一组 `static` 方法，编译器在实例化时把 `ArchSpec::get_layout_candidates` 等 **直接绑定** 到 `SM90ArchSpec` 或 `SM100ArchSpec` 的实现。

#### 模板方案的好处

| 点 | 说明 |
|----|------|
| **零运行时开销** | 无虚表、无 `virtual` 分发、无 `ArchSpec*` 间接调用；`get_best_config<SM90ArchSpec>` 与 `get_best_config<SM100ArchSpec>` 各生成一份专用代码 |
| **架构在调用点已确定** | `sm90_*.hpp` 写死 `get_best_config<SM90ArchSpec>`，`sm100_*.hpp` 写死 `SM100ArchSpec`；不存在「同一条 Host 路径里运行时再选架构 heuristics」 |
| **policy struct，无需对象** | `SM90ArchSpec` 只有 `static` 成员与 `static constexpr`（如 `smem_capacity`），从不 `SM90ArchSpec{}` 构造实例 |
| **接口不必强行统一** | SM100 有 SM90 没有的 helper（如 `get_sf_uttcp_aligned_block_sizes`，[UTCCP](./07a-utccp.md) 对齐），`compare` 逻辑也完全不同；模板只要求 `get_best_config` 用到的 6 个 static 方法存在 |
| **头文件解耦** | `common.hpp` 不 include `sm90.hpp` / `sm100.hpp`；各架构头 include `common.hpp`，由 `impls` 选择实例化哪一个 |

#### 若改成抽象基类会怎样？

可以写成 `class ArchSpecBase { virtual LayoutInfo get_layout_info(...); ... }`，但对 DeepGEMM **收益小、代价明确**：

| 继承方案的问题 | 说明 |
|----------------|------|
| 虚分发 | 每次 `get_layout_info` / `compare` 多一层间接跳转（Host 虽非 kernel 热路径，但与项目「能静态就不动态」风格不符） |
| 需要对象或指针 | 要么 `SM90ArchSpec` 实例 + `unique_ptr<ArchSpecBase>`，要么仍保留 static 却多一层无实例的继承空壳 |
| `constexpr` 常量难保留 | `static constexpr smem_capacity` 经虚接口很难保持编译期常量 |
| 基类接口臃肿 | SM90/SM100 差异大，基类要么塞满 optional 行为，要么子类大量 override 仅部分使用的虚函数 |
| 运行时工厂 | 需 `get_arch_major()` 分支 + 工厂创建具体 ArchSpec；现状是 **文件级已按架构拆分**，不必在 `common.hpp` 里 dispatch |

#### 何时该用哪种？

```text
函数模板 + policy struct（现状）
  → 架构在编译/文件级固定；策略全是 static；要零开销、common.hpp 与具体 Arch 解耦

抽象基类 + 继承
  → 运行时才知道具体类型；调用方持统一指针；类型集合开放扩展、同一路径动态切换
```

**结论**：DeepGEMM heuristics 是 **「同一套流程脚本 + 两套静态策略表」**，不是 **「一个对象、多种运行时行为」**——故用 `template <typename ArchSpec>`，而非虚基类。

---

## 4. 选 layout：枚举 + 比较

```17:26:csrc/jit_kernels/heuristics/common.hpp
    const auto layout_candidates = ArchSpec::get_layout_candidates(desc);
    DG_HOST_ASSERT(not layout_candidates.empty());
    auto layout = layout_candidates[0];
    auto layout_info = ArchSpec::get_layout_info(desc, layout);
    for (int i = 1; i < static_cast<int>(layout_candidates.size()); ++ i) {
        const auto candidate_info = ArchSpec::get_layout_info(desc, layout_candidates[i]);
        if (ArchSpec::compare(candidate_info, layout_info))
            layout = layout_candidates[i], layout_info = candidate_info;
    }
```

**要点：**

1. **只选 `Layout`**。`StorageConfig` / `PipelineConfig` / `LaunchConfig` 在赢家确定后 **再算一遍**（§5）。
2. **`compare(a, b)` 为真表示 `a` 更好**。循环里 `compare(candidate, current)` 为真则替换当前最优。
3. **`get_layout_candidates` 可能已在内部** 调用 `get_storage_config` / `get_pipeline_config` 做 **预过滤**（如 SM90 要求 `num_stages ≥ 3`），但那些结果 **不会缓存**；最终 config 以 §5 的二次计算为准。
4. 候选为空则 `DG_HOST_ASSERT` 失败——说明 `ArchSpec` 规则过严或与 `GemmDesc` 不兼容。

### 4.1 两套 `compare` 策略

| ArchSpec | `compare` 依据 | `num_cycles` |
|----------|----------------|--------------|
| **SM90** | 仅 `a.num_cycles < b.num_cycles` | L1/L2 带宽粗算 + wave efficiency |
| **SM100** | 多级：单 wave 优先 → cluster 大优先 → wave 少 → 尾波占用高 → block 和更小… | 当前恒为 `0`（TODO），靠规则比较 |

因此 **同一套 `get_best_config` 骨架**，SM90 偏 **周期模型**，SM100 偏 **启发式规则链**。细节见 06 / 07 篇。

---

## 5. 派生 `GemmConfig` 四子结构

```28:37:csrc/jit_kernels/heuristics/common.hpp
    const auto storage_config = ArchSpec::get_storage_config(desc, layout);
    const auto pipeline_config = ArchSpec::get_pipeline_config(desc, layout, storage_config);
    const auto launch_config = ArchSpec::get_launch_config(desc, layout);
    const auto gemm_config = GemmConfig {
        .layout = layout,
        .storage_config = storage_config,
        .pipeline_config = pipeline_config,
        .launch_config = launch_config
    };
```

### 5.1 语法：`GemmConfig { .layout = layout, ... }`

这是 **C++20 指定初始化（designated initializer）**，用于 **聚合类型（aggregate）** 的花括号初始化。

| 部分 | 含义 |
|------|------|
| `GemmConfig { ... }` | 构造一个 `GemmConfig` 对象 |
| `.layout` | **设计符（designator）**：指明要初始化的是名为 `layout` 的成员 |
| `= layout` | 把右侧局部变量赋给该成员 |

**句点 `.` 的作用**：在 `{ ... }` 初始化列表里，`.layout` **不是**访问已有对象的成员，而是标记 **「下面这一行在填 `layout` 字段」**。等价于按名字填字段，比纯 positional 写法更清晰：

```cpp
// 指定初始化（common.hpp 写法）
GemmConfig { .layout = layout, .storage_config = storage_config, ... }

// 按声明顺序 positional（等价，但可读性差）
GemmConfig { layout, storage_config, pipeline_config, launch_config }
```

`GemmConfig` 在 [`config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp) 里是 **无自定义构造函数** 的普通 struct，因此可用此语法。`impls/*.hpp` 里构造 `GemmDesc` 时同样写法（如 `.gemm_type = ...`, `.m = m`）。

**注意：**

- 设计符 **顺序必须与 struct 成员声明顺序一致**（此处 `layout → storage_config → pipeline_config → launch_config` 正确）。
- 未列出的成员会 **值初始化**（内置类型为 0，类类型默认构造）。
- 与 `obj.layout`（访问已有对象成员）是不同语法；仅在 **初始化列表** 内 `.member = value` 是指定初始化。

**依赖顺序：**

```text
Layout（已选定）
    → StorageConfig（swizzle 依赖 load/store 块）
    → PipelineConfig（stage 数依赖 smem_a/b 每 stage 大小）
    → LaunchConfig（仅依赖 layout + desc，与 pipeline 独立）
```

`LayoutInfo` **不进入** `GemmConfig`——它只在选 layout 时用，选完即丢弃（调试打印除外）。

---

## 6. 调试：`DG_PRINT_CONFIGS` / `DG_JIT_DEBUG`

```39:50:csrc/jit_kernels/heuristics/common.hpp
    if (get_env<int>("DG_JIT_DEBUG") or get_env<int>("DG_PRINT_CONFIGS")) {
        std::stringstream ss;
        ss << desc;
        const auto key = ss.str();

        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << desc << ": " << gemm_config << ", " << layout_info << std::endl;
            printed.insert(key);
        }
    }
```

| 行为 | 说明 |
|------|------|
| 触发条件 | 环境变量 `DG_JIT_DEBUG` 或 `DG_PRINT_CONFIGS` 非 0 |
| 输出内容 | `GemmDesc`、`GemmConfig`、胜出的 `LayoutInfo` |
| 去重 | 以 `desc` 的 `operator<<` 字符串为 key，**每种 desc 只打印一次**（进程内 static set） |

配合 [04-heuristics-config.md §9](./04-heuristics-config.md#9-建议动手) 的 pytest 命令，可对照 Host 侧选型与 kernel 行为。

---

## 7. include 与编译关系

| include | 用途 |
|---------|------|
| `config.hpp` | `GemmDesc`、`GemmConfig` |
| `runtime.hpp` | 间接依赖（`ArchSpec` 内读 `heuristics_runtime`） |
| `../../utils/layout.hpp` | layout 工具（经 `ArchSpec` 使用） |
| `../../utils/system.hpp` | `get_env` |

**注意循环 include：**

- `sm90.hpp` / `sm100.hpp` **include** `common.hpp`
- `common.hpp` **不 include** `sm90.hpp` / `sm100.hpp`
- 调用方（如 `sm100_fp8_fp4_gemm_1d1d.hpp`）include 对应 `ArchSpec`，再实例化 `get_best_config<SM100ArchSpec>`

---

## 8. 一次完整 dispatch（与前后篇衔接）

```mermaid
flowchart TB
  API["apis/gemm.hpp / impls/*.hpp"]
  DR["DeviceRuntime → GemmDesc.num_sms（+ tc_util 仅记录）"]
  HR["HeuristicsRuntime → ArchSpec 枚举约束"]
  DESC["GemmDesc"]
  BEST["get_best_config&lt;ArchSpec&gt;"]
  CFG["GemmConfig"]
  JIT["generate_impl"]
  LAUNCH["LaunchRuntime"]

  API --> DR --> DESC
  API --> HR
  HR --> BEST
  DESC --> BEST
  BEST --> CFG
  CFG --> JIT
  CFG --> LAUNCH
```

| 组件 | 与 `common.hpp` 的关系 |
|------|------------------------|
| [`01-device-runtime.md`](./01-device-runtime.md) | 填入 `GemmDesc::num_sms`、`tc_util`（heuristics 只用前者） |
| [`03-heuristics-runtime.md`](./03-heuristics-runtime.md) | 约束 `get_layout_candidates` 的搜索空间 |
| [`04-heuristics-config.md`](./04-heuristics-config.md) | 输入/输出 struct 定义 |
| **本篇** | 串联 ArchSpec 六接口的固定流程 |
| 06 / 07 篇 | `SM90ArchSpec` / `SM100ArchSpec` 的具体规则 |

**记忆口诀**：`common.hpp` = **「先比 layout，再填四块 config」** 的脚本；换架构 = 换 `ArchSpec` 模板实参，脚本不变。

---

## 9. 调用点（何处实例化）

`get_best_config` 在 `csrc/jit_kernels/impls/` 各算子 Runtime 中调用，例如：

```113:113:csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp
    const auto config = get_best_config<SM100ArchSpec>(desc);
```

架构分支由 **`impl` 文件本身** 决定（SM90 的 impl include `sm90.hpp`，SM100 的 include `sm100.hpp`），而非 `device_runtime->get_arch_major()` 在 `common.hpp` 里 dispatch。

---

## 10. 自检

- [ ] 能说出 `get_best_config` 的三步：校验 → 选 layout → 派生四子结构
- [ ] 能列出 `ArchSpec` 的 6 个静态接口及各自职责
- [ ] 知道 `compare(a,b)==true` 表示 `a` 更优，不是 `a < b` 的数值比较
- [ ] 知道 `LayoutInfo` 不参与最终 `GemmConfig`，仅用于选 layout
- [ ] 知道 `get_layout_candidates` 内的预过滤与最终 `get_pipeline_config` 是两次调用
- [ ] 能解释为何用 `get_best_config<ArchSpec>` 模板而非抽象基类（§3.1）

---

## 11. 建议动手

```bash
export DG_PRINT_CONFIGS=1
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q 2>&1 | head -30
```

观察同一 `GemmDesc` 是否只打印一次；改 `set_num_sms` 或 shape 后 `LayoutInfo::num_cycles` / `num_waves` 如何变化（SM90 上更明显）。

---

## 12. 系列索引

| 篇 | 文档 | 源码 |
|----|------|------|
| 04 | [04-heuristics-config.md](./04-heuristics-config.md) | `heuristics/config.hpp` |
| **05**（本篇） | `05-heuristics-common.md` | `heuristics/common.hpp` |
| 06 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `heuristics/sm90.hpp` |
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `heuristics/sm100.hpp` |
