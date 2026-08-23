# 1.1 Runtime & Heuristics（3/7）：`HeuristicsRuntime`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 3 项  
> **源码**：[`csrc/jit_kernels/heuristics/runtime.hpp`](../../../csrc/jit_kernels/heuristics/runtime.hpp)

---

## 1. 它在 DeepGEMM 里扮演什么角色？

DeepGEMM 的 Host 侧 Runtime 分成两层：

| 层 | 类 | 管什么 |
|----|-----|--------|
| **硬件 / 全局调度** | `DeviceRuntime` | 架构、SM 数、TC 利用率、PDL、cuBLASLt |
| **Heuristics 全局配置** | `HeuristicsRuntime` | tile 搜索空间的 **约束与对齐规则** |
| **单次 GEMM 选 tile** | `get_best_config<ArchSpec>(GemmDesc)` | 在约束下枚举候选，输出 `GemmConfig` |

`HeuristicsRuntime` **不直接选 block_m/n/k**，也 **不读 M/N/K 具体数值做评分**。它提供的是 **进程级旋钮**：告诉 `sm90.hpp` / `sm100.hpp` 的 `get_layout_candidates()` 和 JIT 代码生成 **「允许哪些 tile、对齐边界是多少」**。

```mermaid
flowchart TB
  PY["Python: set_ignore_compile_dims / set_mk_alignment..."]
  API["csrc/apis/runtime.hpp / layout.hpp"]
  HR["HeuristicsRuntime 单例"]
  ARCH["SM90ArchSpec / SM100ArchSpec"]
  BEST["get_best_config (common.hpp)"]
  GEN["generate_impl → JIT 源码"]

  PY --> API --> HR
  HR --> ARCH
  ARCH --> BEST
  BEST --> GEN
  DR["DeviceRuntime"] --> BEST
  DR --> ARCH
```

与 [`01-device-runtime.md`](./01-device-runtime.md) 的分工：

- `DeviceRuntime`：回答「在什么 GPU 上、用多少 SM、目标 TC 占用多少」
- `HeuristicsRuntime`：回答「contiguous grouped GEMM 的 M/K 对齐多少、block 枚举步长多少、JIT 是否把 M/N/K 编译进 kernel」

---

## 2. 单例：`LazyInit<HeuristicsRuntime>`

```60:60:csrc/jit_kernels/heuristics/runtime.hpp
static auto heuristics_runtime = LazyInit<HeuristicsRuntime>([](){ return std::make_shared<HeuristicsRuntime>(); });
```

与 `device_runtime`、`compiler` 相同模式：首次 `heuristics_runtime->...` 时构造。详见 [lazy-init.md](../utils/lazy-init.md)。

---

## 3. 四个配置项（成员变量）

```9:15:csrc/jit_kernels/heuristics/runtime.hpp
class HeuristicsRuntime {
    static constexpr int kLegacyMKAlignmentForContiguousLayout = 128;

    bool ignore_compile_dims = false;
    int block_m_multiple_of = 1;
    int block_n_multiple_of = 1;
    int mk_alignment_for_contiguous_layout = kLegacyMKAlignmentForContiguousLayout;
```

| 成员 | 默认值 | 含义 |
|------|--------|------|
| `ignore_compile_dims` | `false` | 为 `true` 时，JIT **不把** M/N/K 编译为 template 常量 |
| `block_m_multiple_of` | `1` | 枚举 block M 时步长为 `lcm(硬件粒度, 此值)` 的倍数 |
| `block_n_multiple_of` | `1` | 枚举 block N 时步长同理 |
| `mk_alignment_for_contiguous_layout` | `128` | **M-grouped contiguous** 布局下，每组 M/K 应对齐的粒度 |

下面逐项说明 **谁设置、谁消费**。

---

## 4. `mk_alignment_for_contiguous_layout`（最常用）

### 4.1 解决什么问题？

DeepGEMM 的 **m-grouped contiguous** GEMM：多个 expert / group 的 token 在 M 维拼成一条长 tensor，**N、K 固定**，每组 segment 的 M 可变。  
每组在 M 维上的边界必须按 **`block_m` 对齐**，否则 TMA / kernel 边界处理会出问题。

README 中的说明：每个 expert 段必须对齐到 `get_mk_alignment_for_contiguous_layout()`。

### 4.2 如何影响 heuristics？

**SM90** — m-grouped contiguous 时 **block_m 候选只有这一个值**：

```31:33:csrc/jit_kernels/heuristics/sm90.hpp
        } else if (desc.gemm_type == GemmType::MGroupedContiguous or
                   desc.gemm_type == GemmType::MGroupedContiguousWithPsumLayout) {
            block_m_candidates = std::vector{heuristics_runtime->get_mk_alignment_for_contiguous_layout()};
```

**SM100** — m-grouped 路径 **固定** `block_m = get_mk_alignment...()`：

```32:37:csrc/jit_kernels/heuristics/sm100.hpp
        if (desc.gemm_type == GemmType::MGroupedContiguous or
            desc.gemm_type == GemmType::MGroupedContiguousWithPsumLayout or
            desc.gemm_type == GemmType::MGroupedMasked) {
            const bool swap_ab = true;
            const auto block_n = 128;
            const auto block_m = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
```

因此：**改这个值 = 改 contiguous grouped GEMM 的 tile 高度**，也改测试里 tensor 如何 `align(...)`。

### 4.3 Python API

在 `csrc/apis/layout.hpp` 暴露：

| Python | C++ |
|--------|-----|
| `set_mk_alignment_for_contiguous_layout(v)` | `heuristics_runtime->set_...` |
| `get_mk_alignment_for_contiguous_layout()` | `get_...` |
| `get_theoretical_mk_alignment_for_contiguous_layout(expected_m=None)` | 静态方法，见 §5 |

测试里常见模式（`tests/test_fp8_fp4.py`）：

```python
alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)
```

先算「理论最小对齐」，再设为 heuristics 实际使用的值。

---

## 5. `get_theoretical_mk_alignment_for_contiguous_layout`（静态方法）

```47:57:csrc/jit_kernels/heuristics/runtime.hpp
    static int get_theoretical_mk_alignment_for_contiguous_layout(const std::optional<int>& expected_m) {
        if (device_runtime->get_arch_major() != 10)
            return kLegacyMKAlignmentForContiguousLayout;

        int block_m = 240, mma_step = 16;
        if (expected_m.has_value()) {
            // Reduce `block_m` while ensuring it covers `m`
            for (; block_m > 32 and block_m - mma_step >= expected_m.value(); block_m -= mma_step);
        }
        return block_m;
    }
```

| 架构 | 返回值 |
|------|--------|
| **非 SM100**（`arch_major != 10`） | 固定 **128**（legacy） |
| **SM100** | 从 **240** 起，按 **16** 递减，直到仍 ≥ `expected_m`（若提供），下限 **32** |

**直觉**：SM100 上 contiguous grouped 的 `block_m` 可以比 128 更细（32–240 之间），在已知每组最大 M 时选 **尽量小但仍覆盖** 的对齐，减少 padding 浪费。  
未传 `expected_m` 时 SM100 返回 **240**（最保守上界）。

该方法依赖 `device_runtime->get_arch_major()`，因此 **HeuristicsRuntime 与 DeviceRuntime 在架构探测上有关联**，但职责仍分离。

---

## 6. `block_m_multiple_of` / `block_n_multiple_of`

### 6.1 作用

在 **非 m-grouped 固定 block_m** 的路径上，SM90/SM100 枚举 block N（或 swap_ab 时的 block M）时，步长会乘上这些倍数：

```40:40:csrc/jit_kernels/heuristics/sm90.hpp
        int step = std::lcm(16, heuristics_runtime->get_block_n_multiple_of());
```

```52:52:csrc/jit_kernels/heuristics/sm100.hpp
                int step = std::lcm(16, heuristics_runtime->get_block_m_multiple_of());
```

默认 **1** → 步长就是硬件最小粒度（16 或 32）。设为 **8、16** 等可 **缩小 JIT 搜索空间** 或配合调优脚本只试特定 block 倍数。

### 6.2 Python API

`csrc/apis/runtime.hpp`：

```python
deep_gemm.set_block_size_multiple_of(8)        # m、n 都用 8
deep_gemm.set_block_size_multiple_of((8, 16))  # m 用 8，n 用 16
```

---

## 7. `ignore_compile_dims`

### 7.1 背景：什么是 compile dims？

JIT 生成 kernel 时，可把 M/N/K 的 **部分维度** 写成 **编译期 template 常量**（字符串如 `"nk"`、`"mnk"` 表示哪些维 compile-in），减少运行时分支、利于优化。

`get_compiled_dim` 在 `runtime_utils.hpp`：

```22:31:csrc/jit_kernels/impls/runtime_utils.hpp
static int get_compiled_dim(const int& dim, const char& name, const std::string& compiled_dims) {
    if (heuristics_runtime->get_ignore_compile_dims())
        return 0;

    for (const char& c: compiled_dims) {
        if (name == c)
            return dim;
    }
    return 0;
}
```

- `ignore_compile_dims == false`（默认）：按 `compiled_dims` 字符串决定哪些维写入 JIT 常量  
- `ignore_compile_dims == true`：**一律返回 0**，等价于 **不把 M/N/K 编译进 kernel**

### 7.2 何时有用？

调试、对比「全动态 shape」与「部分静态 shape」性能；或避免 compile dim 导致 JIT 缓存爆炸。Python：`deep_gemm.set_ignore_compile_dims(True)`（见 `deep_gemm/__init__.py` re-export）。

---

## 8. 与 `DeviceRuntime` / `get_best_config` 的一次 dispatch

```text
用户调用 fp8_gemm(...)
  │
  ├─ device_runtime->get_arch_major()     → 选 SM90 / SM100 ArchSpec
  ├─ device_runtime->get_num_sms() / get_tc_util() → 填入 GemmDesc（heuristics 读 num_sms；tc_util 见 01 §4.2）
  │
  ├─ heuristics_runtime->get_mk_alignment...() 等
  │       ↓
  │   ArchSpec::get_layout_candidates(desc)   ← 读 HeuristicsRuntime 旋钮
  │       ↓
  ├─ get_best_config<ArchSpec>(desc)          ← 评分选最优 GemmConfig
  │
  ├─ generate_impl(config)                    ← get_compiled_dim 读 ignore_compile_dims
  └─ LaunchRuntime::launch()                ← device_runtime->get_pdl()
```

**记忆口诀**：`DeviceRuntime` = 机器与调度；`HeuristicsRuntime` = 搜索空间规则；`get_best_config` = 在规则内选最优 tile。

---

## 9. 自检清单（对应 §1.1）

- [ ] 能说明 `HeuristicsRuntime` **不**直接输出 `GemmConfig`，只提供全局约束
- [ ] 能解释 `mk_alignment_for_contiguous_layout` 对 m-grouped contiguous 的含义
- [ ] 知道 SM100 上 `get_theoretical_mk_alignment...` 与 legacy 128 的区别
- [ ] 知道 `block_*_multiple_of` 影响候选枚举步长，默认 1
- [ ] 知道 `ignore_compile_dims` 通过 `get_compiled_dim` 影响 JIT 是否静态化 M/N/K
- [ ] 能区分 Python 入口：`runtime.hpp` vs `layout.hpp`

---

## 10. 建议动手

```python
import deep_gemm

# 查看当前对齐（默认 128）
print(deep_gemm.get_mk_alignment_for_contiguous_layout())

# SM100：按理论值设置（无 GPU 时 import 可能失败，需在 CUDA 环境跑）
alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

# 观察 heuristics 候选（与 DeviceRuntime 联动）
import os
os.environ["DG_PRINT_CONFIGS"] = "1"
# 再跑 tests/test_fp8_fp4.py 中 m-grouped case
```

---

## 11. 系列索引

| 篇 | 文件 | 源码 |
|----|------|------|
| 01 | [01-device-runtime.md](./01-device-runtime.md) | `device_runtime.hpp` |
| 02 | [02-apis-runtime.md](./02-apis-runtime.md) | `apis/runtime.hpp` |
| **03**（本篇） | `03-heuristics-runtime.md` | `heuristics/runtime.hpp` |
| 04 | [04-heuristics-config.md](./04-heuristics-config.md) | `heuristics/config.hpp` |
| 05 | [05-heuristics-common.md](./05-heuristics-common.md) | `heuristics/common.hpp` |
| 06 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `heuristics/sm90.hpp` |
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `heuristics/sm100.hpp` |
