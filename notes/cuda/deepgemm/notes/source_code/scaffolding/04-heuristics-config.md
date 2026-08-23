# 1.1 Runtime & Heuristics（4/7）：`heuristics/config.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 4 项  
> **源码**：[`csrc/jit_kernels/heuristics/config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp)  
> **专题附录**：[04a-swap-ab.md](./04a-swap-ab.md)（`Layout::swap_ab` 深入）

---

## 1. 它是什么？

`config.hpp` **只定义数据结构**，不含 heuristics 算法。本文件共 **7 个 struct**：

| 类型 | 角色 |
|------|------|
| `GemmDesc` | Heuristics **输入**：这次 GEMM 的问题描述 |
| `GemmConfig` | Heuristics **输出**：tile / 访存 / pipeline / launch 参数 |
| `Layout` | `GemmConfig` 子结构：tile 与 cluster |
| `StorageConfig` | `GemmConfig` 子结构：load/store 块与 swizzle 编号 |
| `PipelineConfig` | `GemmConfig` 子结构：smem 与 stage 数 |
| `LaunchConfig` | `GemmConfig` 子结构：grid 与线程分工 |
| `LayoutInfo` | 枚举 tile 时的**评分中间态**（非最终 launch 参数） |

```text
apis/gemm.hpp → GemmDesc → get_best_config → GemmConfig → JIT / launch
                              ↑ LayoutInfo（打分，不传出）
```

算法在 [`common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp) + [`sm90.hpp`](../../../csrc/jit_kernels/heuristics/sm90.hpp) / [`sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp)；`config.hpp` 是它们与 JIT 之间的 **契约**。

---

## 2. 读代码前两点注意

**include 用途**

| include | 为哪些字段服务 |
|---------|----------------|
| `types.cuh` | `GemmType`、`KernelType`、`MmaKind` |
| `c10/ScalarType.h` | `a_dtype` / `b_dtype` / `cd_dtype` |
| `cute/.../mma_sm100_desc.hpp` | `major_a` / `major_b`（`cute::UMMA::Major`） |

**命名**：本文件的 `Layout` 是 **tile 配置**（`block_m/n/k`），**不是** CuTe 的 `(shape, stride)` Layout。见 [README.md](./README.md) §CuTe 注意。

---

## 3. `GemmDesc` — 输入

```c++
struct GemmDesc {
    GemmType gemm_type;
    KernelType kernel_type;
    int m, n, k, num_groups;
    at::ScalarType a_dtype, b_dtype, cd_dtype;
    cute::UMMA::Major major_a, major_b;
    bool with_accumulation;
    int num_sms, tc_util;
    std::string compiled_dims;
    int expected_m = 0, expected_n = 0, expected_k = 0, expected_num_groups = 0;
    // get_expected_* / get_mma_kind / check_validity / operator<<
};
```

| 字段 | 含义 |
|------|------|
| `gemm_type`, `kernel_type` | 算子形态（稠密 / grouped / 1D1D vs 1D2D 等） |
| `m`, `n`, `k`, `num_groups` | 问题形状 |
| `a_dtype`, `b_dtype`, `cd_dtype` | A/B/C(D) 数据类型 |
| `major_a`, `major_b` | 矩阵内存主序（K / MN） |
| `with_accumulation` | 是否 C 累加到 D |
| `num_sms`, `tc_util` | 来自 `DeviceRuntime`：`num_sms` 参与 heuristics wave 估算；`tc_util` **仅记录/打印**，heuristics 不读（见 [01-device-runtime.md §4.2](./01-device-runtime.md#42-tc_util--tensor-core-利用率旋钮百分比)） |
| `compiled_dims` | JIT 静态化哪些维（如 `"nk"`） |
| `expected_*` | heuristics 选 config 用的**预期形状**；为 0 时回落到 `m/n/k/num_groups` |

| 方法 | 作用 |
|------|------|
| `get_expected_m/n/k/num_groups()` | `expected_* > 0` 时用预期值，否则用实际维 |
| `get_mma_kind()` | BF16 → `MmaKind::BF16`，否则 `MXFP8FP4` |
| `check_validity()` | dtype 合法、`num_sms` 为偶数 |
| `operator<<` | `DG_PRINT_CONFIGS=1` 时打印 |

由 `csrc/apis/gemm.hpp` 各算子入口构造，交给 `get_best_config`。

### 3.1 `expected_*` — 预期形状

`m/n/k/num_groups` 是 tensor 的**实际维**（常含 padding 上限）；`expected_*` 是调用方提供的**预期工作量**，仅供 heuristics 算 `num_blocks`、`num_waves`、`num_cycles` 时选用，**不影响 kernel 正确性**（运行时仍按真实 shape 与 `masked_m` 等执行）。

| 场景 | 典型设值 | 原因 |
|------|----------|------|
| M-grouped masked | `expected_m` = 每组典型有效行数 | tensor 的 `m` 是 `m_max`，有效行由 `masked_m` 指定；按 `m_max` 选 tile 会高估 block 数 |
| K-grouped | `expected_k = max_k` | 各 group 的 K 不同，按最大 K 估 pipeline / smem |
| M-grouped + psum layout | `expected_m_for_psum_layout` | M 在 CUDA Graph 重放间变化，用预期 M 估 config |

回落规则：`expected_* == 0` → `get_expected_*()` 返回对应的实际维。

#### 源码中的设值示例

| 场景 | 设值位置 | 典型写法 |
|------|----------|----------|
| M-grouped + **psum layout** | `sm100_bf16_gemm.hpp` / `sm100_fp8_fp4_gemm_1d1d.hpp` 等 `*_m_grouped_*_contiguous` | `expected_m = expected_m_for_psum_layout.value_or(m)`；若传入 `expected_m_for_psum_layout`，则 **`expected_num_groups = num_groups`**，否则 **`expected_num_groups = 1`**（把 contiguous 当作整体估 config） |
| M-grouped **masked** | 同上各 arch 的 `*_m_grouped_masked` | `expected_m = expected_m`（Python 传入每组典型有效 M）；`expected_num_groups = num_groups` |
| **K-grouped** | `sm90_fp8_gemm_1d1d.hpp` / `sm100_fp8_fp4_gemm_1d1d.hpp` 等 | `expected_k = max_k`（`k` 字段可能是 `sum_k`）；`expected_m/n/num_groups` 用实际维 |

heuristics 侧消费：`get_layout_info` 用 `desc.get_expected_m()`、`get_expected_n()`、`get_expected_num_groups()` 算 `num_blocks` / wave（见 06/07 篇）。

---

## 4. `GemmConfig` — 输出

```139:153:csrc/jit_kernels/heuristics/config.hpp
struct GemmConfig {
    Layout layout;
    StorageConfig storage_config;
    PipelineConfig pipeline_config;
    LaunchConfig launch_config;
};
```

### 4.1 `Layout`

```72:87:csrc/jit_kernels/heuristics/config.hpp
struct Layout {
    int swap_ab;
    int block_m, block_n, block_k;
    int cluster_m, cluster_n;
    int get_cluster_size() const { return cluster_m * cluster_n; }
};
```

| 字段 | 含义 |
|------|------|
| `swap_ab` | 是否在 kernel 内交换 A/B；详见 [04a-swap-ab.md](./04a-swap-ab.md) |
| `block_m`, `block_n`, `block_k` | 每个 CTA 负责的 **GEMM tile** 大小（M/N/K 维切块），写入 JIT 模板常量 |
| `cluster_m`, `cluster_n` | **Thread Block Cluster** 在 M/N 方向的 CTA 个数；`get_cluster_size()` = 每 cluster 含几个 CTA |

#### 4.1.1 和 CUDA 的 block / grid 是什么关系？

标准 CUDA launch 是 **Grid → Thread Block（CTA）→ Thread**。DeepGEMM 的 `Layout` 字段命名来自 GEMM 文献，容易和 CUDA 的 `blockDim` 混淆——下面是对照。

**对应关系（从外到内）：**

```text
整个 GEMM：C[M,N] = A[M,K] × B[K,N]
  └── Grid：所有 CTA，覆盖 M/N 上的 tile 网格
        └── 1 个 CTA（CUDA Thread Block）← 负责一块 block_m × block_n 的输出
              └── 可选：cluster_m × cluster_n 个 CTA 绑成 1 个 Thread Block Cluster
```

| 你学的 CUDA | `Layout` / launch 里 | 关系 |
|-------------|----------------------|------|
| Grid | 一次 launch 上的全部 CTA | CTA 数 ≈ `ceil(M/block_m) × ceil(N/block_n) × groups`（再受 wave / `num_sms` 调度） |
| Thread Block（CTA） | 一块 `block_m × block_n` 的输出 tile | **一一对应**：1 tile = 1 CTA |
| `blockDim` | 不在 `Layout` 里 | 见 `LaunchConfig.num_threads` 等（如 128 TMA + 256 math） |
| Thread Block Cluster（Hopper+） | `cluster_m`, `cluster_n` | 多个 CTA 协作；`LaunchConfig.num_sms_per_cluster` 通常 = `get_cluster_size()` |

**`block_m / block_n / block_k`（GEMM tile，不是 `blockDim`）**

| 字段 | 沿哪条轴 | 含义 |
|------|----------|------|
| `block_m` | M | 这个 CTA 一次算 C 的多少**行** |
| `block_n` | N | 一次算多少**列** |
| `block_k` | K | K 维内层循环每步读多厚（pipeline 一步）；常由 MMA dtype 定，如 FP8→128 |

俯视图（output C 上的 tile 网格）：

```text
        N ──────────────────────►
      M  ┌─────────┬─────────┐
      ▼  │ CTA 0   │ CTA 1   │   每格 = block_m × block_n
         │         │         │
         ├─────────┼─────────┤
         │ CTA 2   │ CTA 3   │
         └─────────┴─────────┘
```

**`cluster_m / cluster_n`（CUDA Cluster，不是 grid 维数）**

Hopper（SM90+）可把多个 CTA 绑成 **Thread Block Cluster**，用于 cluster 级同步和 **TMA multicast**（一次加载供多个 CTA 共享，省 L2 带宽）。

| 字段 | 含义 |
|------|------|
| `cluster_m` | M 方向上，几个 CTA 绑在同一 cluster |
| `cluster_n` | N 方向上，几个 CTA 绑在同一 cluster |
| `get_cluster_size()` | `cluster_m × cluster_n`，一个 cluster 里有几个 CTA（DeepGEMM 里 ≤ 2） |

例：`cluster_m=2, cluster_n=1` → M 方向 2 个 CTA 结对，可能 multicast 共享 B 的加载。约束：`num_sms % get_cluster_size() == 0`，且 M/N 切分数须与 cluster 对齐（见 06/07 篇 heuristics）。

**一句话**：`block_*` = 每个 CTA 算的矩阵 tile 多大；`cluster_*` = 几个 CTA 绑成一组协作。线程数在 `LaunchConfig`，不在 `Layout`。

### 4.2 `StorageConfig`

| 字段 | 含义 |
|------|------|
| `load_block_m`, `load_block_n` | load 路径块形状 |
| `store_block_m`, `store_block_n` | store 路径块形状 |
| `swizzle_a_mode`, `swizzle_b_mode`, `swizzle_cd_mode` | A/B/CD 的 swizzle 模式编号 |

### 4.3 `PipelineConfig`

| 字段 | 含义 |
|------|------|
| `num_stages` | pipeline stage 数 |
| `smem_size` | 单 CTA 目标 shared memory 字节数 |

### 4.4 `LaunchConfig`

| 字段 | 含义 |
|------|------|
| `num_sms` | 本次 launch 使用的 SM 数 |
| `num_sms_per_cluster` | 每个 cluster 占用的 SM 数 |
| `num_threads` | 每 CTA 总线程数 |
| `num_tma_threads`, `num_math_threads` | SM90 等 kernel 的 TMA / math 线程数 |
| `num_non_epilogue_threads`, `num_epilogue_threads` | SM100 等 kernel 的 mainloop / epilogue 切分（**FP8 kernel 模板用这两项**；`num_math_threads` 在 SM100 heuristics 里与前者同填 128，但 **不被** `sm100_fp8_fp4_gemm_1d1d.cuh` 读取） |

---

## 5. `LayoutInfo` — 评分中间态

```156:169:csrc/jit_kernels/heuristics/config.hpp
struct LayoutInfo {
    int num_waves;
    int last_wave_util;
    int64_t num_cycles;
    Layout layout;
};
```

| 字段 | 含义 |
|------|------|
| `layout` | 被评分的 tile 候选 |
| `num_waves` | 覆盖全部 CTA 需要的 wave 数 |
| `last_wave_util` | 最后一 wave 占用的 SM 数 |
| `num_cycles` | heuristics 估算周期；`compare()` 据此选型 |

`LayoutInfo` **不会**作为最终输出传给 JIT；赢家 `layout` 填入 `GemmConfig`，再派生其余子结构。

---

## 6. 数据流

```mermaid
flowchart LR
  API["apis/gemm.hpp"] --> DESC["GemmDesc"]
  DESC --> BEST["get_best_config"]
  BEST --> CFG["GemmConfig"]
  CFG --> JIT["generate_impl"]
  CFG --> LAUNCH["LaunchRuntime"]
```

| `config.hpp` 类型 | 谁写 | 谁读 |
|-------------------|------|------|
| `GemmDesc` | `apis/gemm.hpp` | `get_best_config` |
| `LayoutInfo` | `sm90/sm100.hpp` | `get_best_config`（内部） |
| `GemmConfig` | `get_best_config` | `impls/*.hpp`、`LaunchRuntime` |

`DeviceRuntime` 填入 `GemmDesc::num_sms` / `tc_util`（后者 heuristics 不消费）；`HeuristicsRuntime` 不出现在 struct 里，但约束 `sm90/sm100.hpp` 的候选枚举。详见 [01-device-runtime.md](./01-device-runtime.md)、[03-heuristics-runtime.md](./03-heuristics-runtime.md)。

---

## 7. 从 `config.hpp` 反推：高性能 GEMM kernel 要考虑什么？

`config.hpp` 把优化决策拆成 **问题描述 → tile → 访存 → pipeline → launch → 评分**。反推下来，写一个高性能 GEMM kernel 至少要回答下面 **六类问题**（与 struct 一一对应）。

```text
GemmDesc          算什么、什么规模、什么约束？
    ↓
Layout            怎么切 tile、要不要 swap_ab / cluster？
StorageConfig     怎么搬、怎么排 smem、怎么写回？
PipelineConfig    用多少 smem、几级流水？
LaunchConfig      占多少 SM、多少线程、怎么分工？
LayoutInfo        这套组合快不快？（设计时的反馈指标）
```

### 7.1 问题与约束（`GemmDesc`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| 算子形态 | `gemm_type`, `kernel_type` | 稠密 / grouped / 1D1D vs 1D2D 走不同 kernel 路径与 tile 搜索空间 |
| 问题规模 | `m`, `n`, `k`, `num_groups` | 决定 CTA 总数、是否尾波空闲、小 M 是否需 `swap_ab` |
| 数据类型 | `a/b/cd_dtype`, `get_mma_kind()` | 决定 MMA 指令、每元素字节数、进而 `block_k` 与 smem 用量 |
| 内存布局 | `major_a`, `major_b` | 决定 TMA 加载方向、swizzle 选哪一维、cluster 合法性 |
| 累加语义 | `with_accumulation` | epilogue 是否读旧 C，影响 store 路径与 smem 预留 |
| 占用 SM 数 | `num_sms` | wave / `num_blocks` 估算（`tc_util` 不参与 heuristics，见 01 §4.2） |
| JIT 静态化 | `compiled_dims` | 哪些维编译期固定 → 减少分支，但增加 JIT 缓存条目 |
| 选型预期形状 | `expected_*` | 对 padding / 动态维用预期工作量选 tile，避免按 tensor 上限或瞬时最小值选错 config |

**启示**：先明确 **输入契约**（dtype、layout、group 方式、SM 预算），再选 kernel 实现路径。

### 7.2 Tile 与并行粒度（`Layout`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| Tile 大小 | `block_m`, `block_n`, `block_k` | 每 CTA 计算量、寄存器/smem 压力、Tensor Core 利用率 |
| 操作数角色 | `swap_ab` | 小 M 时把可变 MMA 维换到 N 侧；见 [04a-swap-ab.md](./04a-swap-ab.md) |
| Cluster 形状 | `cluster_m`, `cluster_n`, `get_cluster_size()` | 多 CTA 协作；须与 `num_sms` 整除且与 M/N 切分对齐 |

**启示**：tile 是 **算力与占空的第一旋钮**——太大 smem/寄存器爆，太小 launch 开销和尾波浪费 dominant。

### 7.3 访存与 smem 布局（`StorageConfig`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| Load 块形状 | `load_block_m/n` | 可与 MMA tile 不同（cluster 下常除以 `cluster_m/n`） |
| Store 块形状 | `store_block_m/n` | epilogue 粒度；`swap_ab` 时与正常路径不同 |
| Swizzle 模式 | `swizzle_a/b/cd_mode` | smem/TMA 地址排布，影响 bank conflict 与向量化 |

**启示**：**算子 tile ≠ 访存 tile ≠ store tile**；三者往往分开调。

### 7.4 流水线与片上内存（`PipelineConfig`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| Stage 数 | `num_stages` | 多缓冲深度；越多越掩盖 TMA 延迟，smem 线性增长 |
| smem 预算 | `smem_size` | 须在架构上限内（heuristics 用 `smem_capacity` 约束） |

**启示**：在 **延迟隐藏** 与 **smem 容量** 之间折中。

### 7.5 Launch 与线程分工（`LaunchConfig`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| Grid 规模 | `num_sms`, `num_sms_per_cluster` | 与 `Layout` cluster 一致；决定 wave 数 |
| CTA 线程数 | `num_threads` | 寄存器与 occupancy 上限 |
| 职责切分 | `num_tma_threads`, `num_math_threads` | SM90 等：TMA + math warp group（见 06 篇） |
| Epilogue / mainloop 切分 | `num_non_epilogue_threads`, `num_epilogue_threads` | SM100：kernel 模板用这两项（TMA/UMMA/UTCCP + epilogue；见 [07 §7](./07-heuristics-sm100.md#7-get_launch_config-与-kernel-线程分工)） |

**启示**：线程分工是 pipeline 能转起来的前提；SM90 常见 128 TMA + 128/256 math；SM100 FP8 为 warp 0/1/2 + epilogue warp group（非 128-wide math）。

### 7.6 怎么判断「够快」（`LayoutInfo`）

| 要考虑什么 | 对应字段 | 为何影响性能 |
|------------|----------|--------------|
| Wave 数 | `num_waves` | `ceil(总块数 / num_sms)`；多则尾波与调度开销大 |
| 尾波占用 | `last_wave_util` | 最后一轮多少 SM 有活干 |
| 综合周期 | `num_cycles` | 访存与占空的粗算；候选 config 排序依据 |

**启示**：tile 选错会在 Host 侧就被 `LayoutInfo` 淘汰，未必等到 kernel 微优化。

### 7.7 设计 checklist（按 `GemmConfig` 四块过一遍）

1. **Layout**：`block_*` 是否匹配 MMA 粒度？M/N 能否整除 cluster？小 M 是否考虑 `swap_ab`？
2. **StorageConfig**：load/store 块与 swizzle 是否匹配 `major_*` 与 dtype 宽度？
3. **PipelineConfig**：`num_stages × 每 stage smem + 固定 smem` 是否 ≤ 架构上限？
4. **LaunchConfig**：TMA/math/epilogue 线程是否够覆盖 pipeline？`num_sms` 与 cluster 是否一致？

Host 侧用 `LayoutInfo` 做粗筛；细调与正确性在 `sm90/sm100.hpp` + `.cuh` kernel 内完成（见 05–07 篇）。

---

## 8. 自检

- [ ] 能列出 `config.hpp` 的 7 个 struct 及各自角色
- [ ] 能区分 `GemmDesc`（输入）与 `GemmConfig`（输出）
- [ ] 知道 `Layout` ≠ CuTe Layout；`major_a/b` 在 `GemmDesc` 里
- [ ] 知道 `LayoutInfo` 是打分中间态，不含在 `GemmConfig` 里
- [ ] 知道 `expected_*` 的回落规则
- [ ] 能按 §7 六类问题说明 `GemmConfig` 四子结构各解决什么

---

## 9. 建议动手

```bash
export DG_PRINT_CONFIGS=1
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q
```

观察 stdout 中 `GemmDesc(...)` 与 `GemmConfig(...)` 的对应关系。

---

## 10. 系列索引

| 篇 | 文档 | 源码 |
|----|------|------|
| 03 | [03-heuristics-runtime.md](./03-heuristics-runtime.md) | `heuristics/runtime.hpp` |
| **04**（本篇） | `04-heuristics-config.md` | `heuristics/config.hpp` |
| 04a | [04a-swap-ab.md](./04a-swap-ab.md) | `Layout::swap_ab` |
| 05 | [05-heuristics-common.md](./05-heuristics-common.md) | `heuristics/common.hpp` |
| 06 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `heuristics/sm90.hpp` |
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `heuristics/sm100.hpp` |
