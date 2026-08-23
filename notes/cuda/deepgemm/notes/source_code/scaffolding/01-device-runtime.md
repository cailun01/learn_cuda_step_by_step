# 1.1 Runtime & Heuristics（1/7）：`DeviceRuntime`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 1 项  
> **源码**：[`csrc/jit/device_runtime.hpp`](../../../csrc/jit/device_runtime.hpp)

---

## 1. 它在 DeepGEMM 里扮演什么角色？

DeepGEMM 的算子实现大致分两条路径：

| 路径 | 说明 | 是否依赖 `DeviceRuntime` |
|------|------|--------------------------|
| **自研 JIT kernel** | `generate → NVCC → cubin → LaunchRuntime::launch` | 是：架构分叉、`pdl`；heuristics 读 `num_sms`（`tc_util` 见 §4.2） |
| **cuBLASLt** | `smxx_cublaslt.hpp` 等 | 是：`get_cublaslt_handle()` + `get_cublaslt_workspace()` |

`DeviceRuntime` 是 **进程级单例**（`LazyInit`），在 Host 侧集中管理：

1. **GPU 硬件事实**（架构 major/minor、SM 数量；L2 大小见 §3.4）
2. **用户可调的全局旋钮**（`num_sms`、`tc_util`、`pdl`）
3. **cuBLASLt 资源**（handle + 32MB workspace）

它 **不做** GEMM tile 选择——那是 `HeuristicsRuntime` + `get_best_config<ArchSpec>(GemmDesc)` 的职责（见后续 `03`–`07` 篇）。

```mermaid
flowchart TB
  PY["Python: set_num_sms / set_tc_util / set_pdl"]
  API["csrc/apis/runtime.hpp"]
  DR["DeviceRuntime 单例"]
  HEU["get_best_config (heuristics)"]
  JIT["LaunchRuntime::launch"]
  CBL["smxx_cublaslt.hpp"]

  PY --> API --> DR
  DR --> HEU
  DR --> JIT
  DR --> CBL
```

---

## 2. 单例：`LazyInit<DeviceRuntime>`

```136:136:csrc/jit/device_runtime.hpp
static auto device_runtime = LazyInit<DeviceRuntime>([](){ return std::make_shared<DeviceRuntime>(); });
```

- 第一次通过 `device_runtime->...` 访问时才执行构造函数。
- 全进程共享一份 `cached_prop`、一份自管 `cublaslt_handle`（除非环境变量切到 PyTorch 托管）。
- 其它模块（heuristics、launch、cuBLASLt wrapper）直接读单例，**不必**每次从 Python 传入 device 属性。

---

## 3. 架构探测

### 3.1 `get_prop()` — 缓存 `cudaDeviceProp`

```72:81:csrc/jit/device_runtime.hpp
std::shared_ptr<cudaDeviceProp> get_prop() {
    if (cached_prop == nullptr) {
        int device_idx;
        cudaDeviceProp prop;
        DG_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_idx));
        DG_CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device_idx));
        cached_prop = std::make_shared<cudaDeviceProp>(prop);
    }
    return cached_prop;
}
```

- 查询的是 **当前 CUDA device**（与 PyTorch current stream/device 一致，前提是用户没有在外部乱 `cudaSetDevice`）。
- 结果缓存，避免每次 dispatch / heuristics 都调用 `cudaGetDeviceProperties`。

### 3.2 `get_arch_pair()` / `get_arch_major()`

```83:101:csrc/jit/device_runtime.hpp
std::pair<int, int> get_arch_pair() {
    const auto prop = get_prop();
    return {prop->major, prop->minor};
}
// ...
int get_arch_major() {
    return get_arch_pair().first;
}
```

- 典型用法：`get_arch_major() >= 10` 走 SM100 家族实现，否则走 SM90 等。
- **整数 major** 用于 C++ 分支，简单、无字符串分配。

### 3.3 `get_arch()` — JIT / 缓存用的字符串

```88:97:csrc/jit/device_runtime.hpp
std::string get_arch(const bool& number_only = false,
                        const bool& support_arch_family = false) {
    const auto [major, minor] = get_arch_pair();
    if (major == 10 and minor != 1) {
        if (number_only)
            return "100";
        return support_arch_family ? "100f" : "100a";
    }
    return std::to_string(major * 10 + minor) + (number_only ? "" : "a");
}
```

| GPU 情况 | `number_only=true` | 默认 | `support_arch_family=true` |
|----------|-------------------|------|----------------------------|
| Blackwell：`major==10` 且 `minor!=1` | `"100"` | `"100a"` | `"100f"` |
| 其它（如 SM90：`9,0`） | `"90"` | `"90a"` | （走通用分支） |

**怎么记：**

- **`a` 后缀**：面向具体架构修订的编译 / 注册名（与 NVCC `-gencode`、JIT 缓存目录命名一致）。
- **`100` / `100a` / `100f`**：在 SM100 家族内区分不同 GPU 型号 / 芯片修订；`get_arch()` 返回值主要用于 JIT 编译与 cubin 缓存路径（日常 heuristics 分叉仍用 `get_arch_major()`）。
- 日常读代码：**分叉用 `get_arch_major()`，缓存名用 `get_arch()`**。

### 3.4 `get_l2_cache_size()`

```114:116:csrc/jit/device_runtime.hpp
    int get_l2_cache_size() {
        return get_prop()->l2CacheSize;
    }
```

**预留/工具接口**：返回 `cudaDeviceProp::l2CacheSize`。全仓目前 **无 heuristics 或其它 runtime 消费者**（SM90 的 L1/L2 周期模型用的是硬编码带宽估计，不读此 API）。

---

## 4. 调度旋钮

三个成员均为 **进程级全局状态**，经 `csrc/apis/runtime.hpp` 暴露给 Python（下一篇详述）。

### 4.1 `num_sms` — 逻辑 SM 上限

```103:112:csrc/jit/device_runtime.hpp
    void set_num_sms(const int& new_num_sms) {
        DG_HOST_ASSERT(0 <= new_num_sms and new_num_sms <= get_prop()->multiProcessorCount);
        num_sms = new_num_sms;
    }

    int get_num_sms() {
        if (num_sms == 0)
            num_sms = get_prop()->multiProcessorCount;
        return num_sms;
    }
```

| 状态 | 行为 |
|------|------|
| 从未 `set_num_sms` | 内部 `num_sms == 0` → 首次 `get_num_sms()` 时设为 **`multiProcessorCount`（用满 GPU）** |
| `set_num_sms(k)` | 之后 heuristics / 占用估算按 **k 个 SM** 计算 |

**用途**：压测、与其它 kernel 共享 GPU、模拟部分 SM 占用。  
**注意**：这是 Host 侧 **逻辑约束**，不是 `cudaDevice` 硬件限制；具体 kernel 是否遵守取决于 heuristics 与 `launch_impl` 是否读取 `get_num_sms()`。

### 4.2 `tc_util` — Tensor Core 利用率旋钮（百分比）

```118:125:csrc/jit/device_runtime.hpp
    void set_tc_util(const int& new_tc_util) {
        DG_HOST_ASSERT(0 <= new_tc_util and new_tc_util <= 100);
        tc_util = new_tc_util;
    }

    int get_tc_util() const {
        return tc_util == 0 ? 100 : tc_util;
    }
```

| 状态 | `get_tc_util()` 返回值 |
|------|------------------------|
| 默认（未 set） | **100** |
| `set_tc_util(80)` | **80** |

与 `num_sms` 相同：**`0` 表示「使用默认满配」**。

#### 当前实现状态

`tc_util` 是 **运行时旋钮**，会填入 `GemmDesc` 并在 `DG_PRINT_CONFIGS=1` 时打印；**`sm90.hpp` / `sm100.hpp` 的通用 heuristics 不读它**（不反推 tile、不参与 `compare` / 周期模型）。

| 去向 | 说明 |
|------|------|
| `GemmDesc::tc_util` | 各 `impls/*.hpp` dispatch 写入；仅日志 / 描述 |
| JIT 编译期参数 | **目前仅** [`sm100_bf16_gemm.hpp`](../../../csrc/jit_kernels/impls/sm100_bf16_gemm.hpp) 把 `tc_util` 作为 `kTensorCoreUtilControl` 传入 `sm100_bf16_gemm.cuh`（`< 100` 时在 UMMA 路径插入 dummy cycle 降 TC 占用） |
| FP8/FP4 / SM90 BF16 等 | 填入 `GemmDesc`，**不**传入 kernel template |

仓库根 [`README.md`](../../../README.md) 写「approximated tensor core utilization ratio」——描述的是 **设计意图**；与 heuristics 选型联动 **尚未实现**（勿与 `num_sms` 对 wave 估算的作用混淆）。

### 4.3 `pdl` — Programmatic Dependent Launch

```127:133:csrc/jit/device_runtime.hpp
    void set_pdl(const bool& new_enable_pdl) {
        enable_pdl = new_enable_pdl;
    }

    bool get_pdl() const {
        return enable_pdl;
    }
```

- `DeviceRuntime` 构造时 `enable_pdl = false` → **`get_pdl()` 默认 false**。
- [`LaunchArgs`](../../../csrc/jit/kernel_runtime.hpp) 构造函数默认参数 **`enable_pdl = true`**，但经 `LaunchRuntime::launch` 发出前会被 **无条件覆盖**：

```144:146:csrc/jit/kernel_runtime.hpp
        // Allow runtime override from Python.
        // NOTES: the default is enabled.
        launch_args.enable_pdl = device_runtime->get_pdl();
```

**要点**：

1. **实际生效值** = `device_runtime->get_pdl()`，不是 `LaunchArgs` 构造时的默认 `true`。
2. 未调用 `set_pdl(True)` 时，JIT kernel **默认不启用** PDL（尽管 `LaunchArgs(...)` 字面默认是 `true`）。
3. `set_pdl(True)` 后，所有经 `LaunchRuntime::launch` 的路径都会带上 PDL launch 属性（Hopper+）。
4. 源码注释 “default is enabled” 指的是 **`LaunchArgs` 形参默认**，与 `DeviceRuntime` 初值矛盾；**以 launch 覆盖后的 `get_pdl()` 为准**。

---

## 5. cuBLASLt：handle + 32MB workspace

### 5.1 常量与成员

```19:27:csrc/jit/device_runtime.hpp
    // cuBLASLt utils
    static constexpr size_t kCublasLtWorkspaceSize = 32 * 1024 * 1024;
    // ...
    cublasLtHandle_t cublaslt_handle;
    torch::Tensor cublaslt_workspace;
    bool use_pytorch_managed_cublaslt_handle;
    bool use_temp_cublaslt_workspace;
```

cuBLASLt 不少算法需要 **device workspace**；DeepGEMM 默认预分配 **32 MiB** 的 `torch::kByte` CUDA 张量并复用。

### 5.2 环境变量

| 环境变量 | 作用 | 默认 |
|----------|------|------|
| `DG_USE_PYTORCH_CUBLASLT_HANDLE=1` | handle 走 `at::cuda::getCurrentCUDABlasLtHandle()` | **关** |
| `DG_USE_TEMP_CUBLASLT_WORKSPACE=1` | 每次 `get_cublaslt_workspace()` 临时 `empty` | **关** |

**默认自管 handle 的原因**（源码注释）：

```31:33:csrc/jit/device_runtime.hpp
        // By default, we don't use it,
        // as `at::cuda::getCurrentCUDABlasLtHandle` has large CPU overhead with some PyTorch versions
```

这与「Host 编排开销」同类：部分 PyTorch 版本上，每次经 ATen 取 handle 的 CPU 成本过高，因此库选择 **`cublasLtCreate` 自管**。

**临时 workspace**：供 compute-sanitizer 等测试使用——持久 `Tensor` 在 CUDA driver 卸载之后析构可能触发 `cudaErrorCudartUnloading`。

### 5.3 构造与析构

```44:54:csrc/jit/device_runtime.hpp
        if (not use_pytorch_managed_cublaslt_handle)
            DG_CUBLASLT_CHECK(cublasLtCreate(&cublaslt_handle));

        if (not use_temp_cublaslt_workspace)
            cublaslt_workspace = torch::empty({kCublasLtWorkspaceSize}, dtype(torch::kByte).device(at::kCUDA));
    // ...
    ~DeviceRuntime() noexcept(false) {
        if (not use_pytorch_managed_cublaslt_handle)
            DG_CUBLASLT_CHECK(cublasLtDestroy(cublaslt_handle));
    }
```

### 5.4 访问接口

```56:70:csrc/jit/device_runtime.hpp
    cublasLtHandle_t get_cublaslt_handle() const { /* PyTorch 或自管 */ }
    torch::Tensor get_cublaslt_workspace() const { /* 持久或每次临时 */ }
```

**消费者**：[`csrc/jit_kernels/impls/smxx_cublaslt.hpp`](../../../csrc/jit_kernels/impls/smxx_cublaslt.hpp)（本文件只提供资源，不实现 GEMM 本体）。

### 5.5 PyTorch 版本门控

```10:10:csrc/jit/device_runtime.hpp
#define PYTORCH_SUPPORTS_GET_CUBLASLT_HANDLE (TORCH_VERSION_MAJOR > 2 or (TORCH_VERSION_MAJOR == 2 and TORCH_VERSION_MINOR >= 3))
```

PyTorch < 2.3 无法使用托管 handle；此时设 `DG_USE_PYTORCH_CUBLASLT_HANDLE=1` 会在构造时 assert 失败。

---

## 6. 与 `HeuristicsRuntime` 的分工

| | **`DeviceRuntime`** | **`HeuristicsRuntime`**（`jit_kernels/heuristics/runtime.hpp`） |
|--|---------------------|------------------------------------------------------------------|
| 管什么 | 硬件事实、全局旋钮、cuBLASLt | tile / pipeline 规则、`GemmDesc` → `GemmConfig` |
| 典型 API | `get_arch_major()`, `get_tc_util()`, `get_num_sms()` | `get_best_config<ArchSpec>()` |
| Python 入口 | `set_num_sms` / `set_tc_util` / `set_pdl` | 多在 C++ `gemm.hpp` dispatch 内部 |

**一次 GEMM dispatch 的 Host 侧顺序（简化）：**

```
gemm.hpp dispatch
  → device_runtime->get_arch_major()     # 选 SM90 / SM100 表
  → 构造 GemmDesc
  → get_best_config()                    # 读 num_sms 等（tc_util 不参与 heuristics）
  → *Runtime::generate_impl()            # Config → 编译期常量 BLOCK_*
  → compiler->build()
  → LaunchRuntime::launch()              # 读 get_pdl()
```

---

## 7. 自检清单（对应学习计划 §1.1）

- [ ] 能说出 `DeviceRuntime` 三类职责：**架构缓存**、**调度旋钮**、**cuBLASLt 资源**
- [ ] 能解释 `num_sms == 0` 与 `tc_util == 0` 均表示「默认用满」
- [ ] 知道 **`tc_util` 不参与** `sm90/sm100` heuristics；仅 `sm100_bf16` kernel 作编译期 TC 占用控制
- [ ] 知道 `get_pdl()` 在 `LaunchRuntime::launch` 里 **无条件覆盖** `LaunchArgs.enable_pdl`（最终默认 false）
- [ ] 知道 32MB workspace 与 `DG_USE_PYTORCH_CUBLASLT_HANDLE` 的取舍原因
- [ ] 知道 cuBLASLt GEMM 在 `smxx_cublaslt.hpp`，不在本文件

---

## 8. 建议动手

```bash
# 观察 heuristics 打印（GemmDesc 含 tc_util / num_sms；heuristics 实际用 num_sms）
export DG_PRINT_CONFIGS=1
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q

# 实验：改用 PyTorch 托管 cuBLASLt handle（对比 host 开销时使用）
export DG_USE_PYTORCH_CUBLASLT_HANDLE=1
```

```python
import deep_gemm

deep_gemm.set_num_sms(128)   # 按本机 SM 数调整
deep_gemm.set_tc_util(80)
deep_gemm.set_pdl(True)
```

---

## 9. 系列索引

| 篇 | 文件 | 源码 |
|----|------|------|
| **01**（本篇） | `01-device-runtime.md` | `csrc/jit/device_runtime.hpp` |
| 02 | [02-apis-runtime.md](./02-apis-runtime.md) | `csrc/apis/runtime.hpp` |
| 03 | `03-heuristics-runtime.md` | `csrc/jit_kernels/heuristics/runtime.hpp` |
| 04 | `04-heuristics-config.md` | `csrc/jit_kernels/heuristics/config.hpp` |
| 05 | `05-heuristics-common.md` | `csrc/jit_kernels/heuristics/common.hpp` |
| 06 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `csrc/jit_kernels/heuristics/sm90.hpp` |
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `csrc/jit_kernels/heuristics/sm100.hpp` |

## QA

### 为什么用 `shared_ptr` 而非 `unique_ptr`？

`cached_prop` 的类型是 `std::shared_ptr<cudaDeviceProp>`，核心原因在于 **`get_prop()` 会把缓存对象按值返回**，而 `unique_ptr` 不适合「缓存 + 多次返回同一份数据」这一写法。

#### 直接原因：返回语义

```cpp
std::shared_ptr<cudaDeviceProp> get_prop() {
    if (cached_prop == nullptr) {
        // ... cudaGetDeviceProperties ...
        cached_prop = std::make_shared<cudaDeviceProp>(prop);
    }
    return cached_prop;  // 拷贝句柄，不转移所有权
}
```

若改成 `unique_ptr`，每次 `return cached_prop` 都会 **move 走所有权**，成员 `cached_prop` 变空，下次调用又要重新 `cudaGetDeviceProperties`——缓存失效。

类内已有这种用法：

```cpp
std::pair<int, int> get_arch_pair() {
    const auto prop = get_prop();  // 按值接收
    return {prop->major, prop->minor};
}
```

| 智能指针 | `const auto prop = get_prop()` 的行为 |
|----------|--------------------------------------|
| `shared_ptr` | 拷贝句柄，refcount ±1，**缓存仍在** |
| `unique_ptr` | move 走所有权，**缓存被掏空** |

若坚持用 `unique_ptr`，应改 API 为返回 `const cudaDeviceProp&`（或 `const cudaDeviceProp*`），而不是返回 `unique_ptr`。

#### 对外 API 的扩展性

`get_prop()` 是 **public**，返回 `shared_ptr` 意味着调用方可以 **长期持有** 一份 device 属性，而不必借 raw reference 的生命周期。当前仓库尚无外部直接调用 `get_prop()`（都走 `get_arch_major()` 等），属于 **预留接口** + 安全默认值。

#### 与仓库风格一致

`DeviceRuntime` 单例经 `LazyInit` 管理，内部也是 `std::shared_ptr<DeviceRuntime>`。对 `cached_prop` 使用 `shared_ptr`，与「进程内共享、可多处持有句柄」的整体风格一致。

#### 代价与替代方案

| 方案 | 优点 | 缺点 |
|------|------|------|
| **`shared_ptr`（现状）** | 可多次返回、可交给调用方长期持有 | 原子 refcount（此处开销可忽略） |
| **`unique_ptr` + 返回 `const&`** | 所有权清晰、零 refcount | 需改 API；调用方不能独立长期持有 |
| **直接存 `cudaDeviceProp` 值** | 最简单 | 不能通过指针共享同一块内存（通常也不需要） |

`cudaDeviceProp` 体积不大，成员直接存 `std::optional<cudaDeviceProp>` 也够用；选用 `shared_ptr` 主要是为了 **`get_prop()` 可拷贝返回且不掏空缓存** 这一 API 形状。

**一句话**：不是因为 `cudaDeviceProp` 本身必须共享所有权，而是因为 **按值返回智能指针的缓存模式** 与 `shared_ptr` 天然匹配。

### 为什么 `kCublasLtWorkspaceSize` 用 `static`？

```cpp
static constexpr size_t kCublasLtWorkspaceSize = 32 * 1024 * 1024;
```

这里的 `static` 是 **类静态成员**（class static data member），不是函数内的局部静态变量。含义是：**这个常量属于 `DeviceRuntime` 类型本身，不属于某一个实例**。

#### 语义：类级常量，而非实例状态

32 MiB 是 cuBLASLt workspace 的 **固定设计值**，对所有 `DeviceRuntime` 实例都相同，也不随 GPU、handle 模式变化。它描述的是「DeepGEMM 为 cuBLASLt 预留多少显存」，不是某个对象在运行中维护的可变状态。

| 若声明为… | 含义 |
|-----------|------|
| **非 static 成员** | 每个实例各有一份，语义上像「对象状态」 |
| **`static constexpr` 成员** | 全类共享一份，语义上是 **类常量 / 配置** |

与 `num_sms`、`cublaslt_workspace` 等 **实例成员** 对比，`kCublasLtWorkspaceSize` 不应随对象生命周期重复存储。

#### 用法：不依赖 `this`，可在多处一致引用

构造与临时 workspace 路径都直接用它：

```cpp
cublaslt_workspace = torch::empty({kCublasLtWorkspaceSize}, ...);
return torch::empty({kCublasLtWorkspaceSize}, ...);
```

`static` 成员可在 **没有 `DeviceRuntime` 实例** 时通过 `DeviceRuntime::kCublasLtWorkspaceSize` 访问；成员函数内也可直接写 `kCublasLtWorkspaceSize`，表明与 `this` 无关。

#### `constexpr`：编译期常量

`static constexpr` 表示值在 **编译期** 确定，可用于需要常量表达式的场景（如模板参数、数组大小等）。C++17 起可在类内 **inline 定义**，一般不必再在 `.cpp` 里单独写一份定义。

#### 若没有 `static` 会怎样？

- **语义不对**：workspace 大小不是「每个 runtime 对象各不同」的配置。
- **可能多占 per-object 空间**：非 static 成员会计入每个对象大小（即便值相同）。
- **类外引用不便**：外部代码难以用 `DeviceRuntime::kCublasLtWorkspaceSize` 表达「库级常量」。

#### 常见替代写法（本文件未采用）

```cpp
// 命名空间级常量
constexpr size_t kCublasLtWorkspaceSize = 32 * 1024 * 1024;

// 或 enum class（C++ 习惯用法之一）
static constexpr size_t kCublasLtWorkspaceSize = 32 * 1024 * 1024;  // 现状
```

放在类内 private + `static constexpr` 的好处是：**常量与使用它的 `DeviceRuntime` 封装在一起**，命名空间更干净，也避免全局符号污染。

**一句话**：`static` 表示「全类共享的固定配置」，不是实例字段；配合 `constexpr` 得到编译期可求的 32 MiB workspace 大小。

