# 1.1 Runtime & Heuristics（6/7）：`heuristics/sm90.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 6 项  
> **源码**：[`csrc/jit_kernels/heuristics/sm90.hpp`](../../../csrc/jit_kernels/heuristics/sm90.hpp)  
> **前置**：[05-heuristics-common.md](./05-heuristics-common.md)（`get_best_config<ArchSpec>` 流程）  
> **对照**：[07-heuristics-sm100.md](./07-heuristics-sm100.md)（Blackwell 策略）

---

## 1. 它是什么？

`sm90.hpp` 定义 **`SM90ArchSpec`**——Hopper（SM90）架构的 heuristics **策略实现**，供 `get_best_config<SM90ArchSpec>(desc)` 实例化。

```text
get_best_config<SM90ArchSpec>(desc)
    → SM90ArchSpec::get_layout_candidates   // 枚举 + 硬约束过滤
    → SM90ArchSpec::get_layout_info + compare  // L1/L2 周期模型选优
    → get_storage_config / get_pipeline_config / get_launch_config
    → GemmConfig
```

| 与相邻文件 | 关系 |
|------------|------|
| [`common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp) | 调用本 struct 的 6 个 static 方法；本文件 include `common.hpp` |
| [`config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp) | 输入/输出 struct |
| [`runtime.hpp`](../../../csrc/jit_kernels/heuristics/runtime.hpp) | `heuristics_runtime` 约束 block 枚举步长、m-grouped 的 `block_m` |
| [`utils.hpp`](../../../csrc/jit_kernels/heuristics/utils.hpp) | `get_swizzle_mode`、`get_element_size` 等 helper |

**SM90 特点（相对 SM100）**：不启用 `swap_ab`（`Layout{0, ...}`）；cluster 最多 2；选型主要靠 **`num_cycles` 最小**。

---

## 2. 六个 static 方法一览

| 方法 | 行号区间 | 职责 |
|------|----------|------|
| `get_layout_candidates` | 16–118 | 三重循环枚举 block_m/n、cluster，预过滤合法 layout |
| `get_storage_config` | 120–146 | load/store 块、swizzle 模式 |
| `get_pipeline_config` | 148–187 | smem 分项 → stage 数 |
| `get_launch_config` | 189–199 | 128 TMA + 128/256 math |
| `get_layout_info` | 201–238 | wave 统计 + L1/L2 周期估算 |
| `compare` | 241–243 | `a.num_cycles < b.num_cycles` |

常量：`static constexpr int smem_capacity = 232448`（单 CTA smem 上限，用于算 stage 数）。

---

## 3. `get_layout_candidates` — 枚举与过滤

### 3.1 搜索空间维度

五层嵌套（由内到外）：

```text
block_m 候选 × block_n 候选 × cluster_m × cluster_n × 硬约束过滤
```

固定项：

| 项 | 规则 |
|----|------|
| `swap_ab` | 恒为 `0`（SM90 不支持 SwapAB） |
| `block_k` | `128 / get_element_size(mma_kind)`（BF16→64，FP8→128） |

### 3.2 `block_m` 候选（按 `gemm_type`）

| `gemm_type` | 候选 |
|-------------|------|
| Normal / Batched / KGroupedContiguous | `{64, 128}`；`m≤16` 加 16；`m≤32` 加 32；非 FP32 输出加 256 |
| MGroupedContiguous / MGroupedContiguousWithPsumLayout | **仅** `heuristics_runtime->get_mk_alignment_for_contiguous_layout()` |
| MGroupedMasked | `{64, 128}` |

见 [03-heuristics-runtime.md §4](./03-heuristics-runtime.md#4-mk_alignment_for_contiguous_layout最常用) 中对 m-grouped 对齐的说明。

### 3.3 `block_n` 候选

- 步长：`lcm(16, heuristics_runtime->get_block_n_multiple_of())`
- 上界：默认 256；1D2D → 192；1D1D → 160（寄存器 spill 考虑）
- **1D1D + FP32 输出**：额外插入 16，且 `start = 24`（避免 bank conflict，要求 `major_a/b == K`）

### 3.4 cluster 与 multicast

```63:67:csrc/jit_kernels/heuristics/sm90.hpp
        const bool disable_multicast =
            (desc.gemm_type == GemmType::KGroupedContiguous and desc.num_groups > 4) or
            (desc.gemm_type == GemmType::Batched);
```

| 条件 | cluster 范围 |
|------|--------------|
| `disable_multicast == true` | 仅 `(1,1)` |
| 否则 | `cluster_m, cluster_n ∈ {1,2}`，且 `cluster_m × cluster_n ≤ 2` |

额外约束：

- `desc.num_sms % (cluster_m × cluster_n) == 0`
- m-grouped masked / psum layout：`ceil_div(n, block_n) % cluster_size == 0`

### 3.5 硬约束过滤（不合格则 `continue`）

| 过滤 | 原因 |
|------|------|
| 1D2D unroll | `block_n > block_k` 时须满足整除关系 |
| `block_m > 128 && block_n > 128` | 寄存器压力 |
| `swizzle_a/b_mode % 64 != 0` | 32B swizzle 性能差 |
| `num_stages < 3`，或 `block_m×block_n < 128×192` 时 `num_stages < 4` | TMA latency hiding 不足 |

通过后 `candidates.push_back(layout)`；最终 `DG_HOST_ASSERT(not candidates.empty())`。

---

## 4. `get_storage_config`

```120:130:csrc/jit_kernels/heuristics/sm90.hpp
    static StorageConfig get_storage_config(const GemmDesc& desc, const Layout& layout) {
        constexpr int wgmma_m = 64;
        DG_HOST_ASSERT(layout.swap_ab == 0);
        const auto load_block_m = layout.block_m;
        const auto load_block_n = layout.block_n;
        const auto store_block_m = desc.kernel_type == KernelType::Kernel1D1D ? wgmma_m : layout.block_m;
        const auto store_block_n = layout.block_n;
```

| 字段 | SM90 规则 |
|------|-----------|
| `load_block_m/n` | 等于 `block_m/n` |
| `store_block_m` | 1D1D → 固定 **64**（WGMMA M）；否则 = `block_m` |
| `store_block_n` | = `block_n` |
| `swizzle_*_mode` | `get_swizzle_mode(inner_dim, elem_size)`；FP32 输出 `swizzle_cd_mode = 0` |

---

## 5. `get_pipeline_config`

smem 分项：

| 项 | 公式/条件 |
|----|-----------|
| `smem_cd` | `align(block_m × block_n × elem_cd, 1024)` — TMA store 对齐 |
| `smem_barriers` | `16 × 8 × 2`（最大 stage 数的 barrier 预留） |
| `smem_a/b_per_stage` | `load_block × block_k × elem_size` |
| `smem_sfa_per_stage` | 非 KernelNoSF：`align(block_m × 4, 128)` |
| `smem_sfb_per_stage` | 仅 1D1D：`align(block_n × 4, 128)` |
| `smem_extra_sfb` | 仅 1D2D：按 K 与 `block_k/block_n` 关系算 uniform SFB |
| `smem_tensormap` | KGroupedContiguous：`4 × sizeof(CUtensorMap)` |

```180:182:csrc/jit_kernels/heuristics/sm90.hpp
        const int num_stages = std::min(
            (smem_capacity - smem_extra) / smem_per_stage,
            kNumMaxStages);
```

`num_stages` 上限 16，受 `smem_capacity = 232448` 约束。

---

## 6. `get_launch_config`

| 字段 | 值 |
|------|-----|
| `num_sms` | `desc.num_sms` |
| `num_sms_per_cluster` | `layout.get_cluster_size()` |
| `num_threads` | 128 + (block_m≤64 ? 128 : 256) |
| `num_tma_threads` | 128 |
| `num_math_threads` | block_m≤64 ? 128 : 256 |
| `num_non_epilogue_threads` / `num_epilogue_threads` | 0（SM90 无 epilogue 线程切分） |

---

## 7. `get_layout_info` + `compare` — 选型模型

### 7.1 占空指标

```202:208:csrc/jit_kernels/heuristics/sm90.hpp
        const auto num_blocks =
            ceil_div(desc.get_expected_m(), layout.block_m) *
            ceil_div(desc.get_expected_n(), layout.block_n) *
            desc.get_expected_num_groups();
        const auto num_waves = ceil_div(num_blocks, desc.num_sms);
```

使用 `desc.get_expected_*()`（见 [04-heuristics-config.md](./04-heuristics-config.md)）而非瞬时 shape。

### 7.2 L1/L2 周期粗算

- 按 block 估算 A/B 与 C/D 的 L2、L1 搬运字节数（cluster 会缩小每 CTA 的 L2 读量）
- `num_l2_cycles`、`num_l1_cycles` 除以各自带宽模型
- `wave_efficiency = num_blocks / (num_waves × num_sms)`
- `num_cycles = max(l1, l2) / wave_efficiency`

**Multicast 惩罚**：若 `cluster_size > 1` 且 `num_waves ≤ 1`，置 `num_cycles = INT64_MAX`（单 wave 用 multicast 不划算）。

### 7.3 `compare`

```241:243:csrc/jit_kernels/heuristics/sm90.hpp
    static bool compare(const LayoutInfo& a, const LayoutInfo& b) {
        return a.num_cycles < b.num_cycles;
    }
```

纯 **周期最小**；与 SM100 的多级规则链形成对比（见 07 篇）。

---

## 8. 数据流（在 heuristics 链中的位置）

```mermaid
flowchart TB
  DESC["GemmDesc"]
  CAND["get_layout_candidates\n(SM90 枚举+过滤)"]
  INFO["get_layout_info\n(L1/L2 模型)"]
  CMP["compare\n(num_cycles)"]
  WIN["赢家 Layout"]
  REST["storage / pipeline / launch"]
  CFG["GemmConfig"]

  DESC --> CAND --> INFO --> CMP
  CMP --> WIN --> REST --> CFG
```

| 谁调用 | 场景 |
|--------|------|
| `impls/sm90_*.hpp` | 所有 Hopper GEMM：`get_best_config<SM90ArchSpec>(desc)` |
| 预过滤内 | `get_layout_candidates` 内部也会调 `get_storage_config` / `get_pipeline_config` 做 stage/swizzle 检查 |

---

## 9. 与 SM100 的关键差异（速查）

| 项 | SM90 | SM100 |
|----|------|-------|
| `swap_ab` | 不支持（恒 0） | 枚举 0/1；m-grouped 强制 1 |
| 选型 | `num_cycles` 最小 | 规则链（wave、cluster、block 和…） |
| `block_m` 小 M | 16/32 候选 | swap 路径枚举 |
| epilogue 线程 | LaunchConfig 为 0 | 128/128 切分 |
| [UTCCP SF 对齐](./07a-utccp.md) | 无 | 有专门 helper（见 [07a-utccp.md](./07a-utccp.md)） |

---

## 10. 自检

- [ ] 能说出 SM90 枚举的五层维度和固定项（`swap_ab=0`、`block_k` 公式）
- [ ] 能按 `gemm_type` 列出 `block_m` 候选差异
- [ ] 知道何时 `disable_multicast`、cluster 上限为 2
- [ ] 能解释预过滤里 `num_stages ≥ 3/4`、swizzle `% 64` 的含义
- [ ] 知道 1D1D 的 `store_block_m = 64`（WGMMA M）
- [ ] 能简述 `num_cycles` 模型与 multicast 单 wave 惩罚
- [ ] 知道 SM90 `compare` 只看 `num_cycles`

### 10.1 参考答案

先遮住本节，对照 §3–§7 自测；仍卡住时再查。

**1. 五层维度和固定项**

枚举是四层循环 + 一层硬约束过滤（见 §3.1）：

```text
cluster_m × cluster_n × block_m 候选 × block_n 候选 → swizzle / stage 等过滤
```

两个**不进入循环、直接写死**的字段：

| 固定项 | 值 | 原因 |
|--------|-----|------|
| `swap_ab` | 恒 `0` | SM90 不支持 SwapAB（`Layout{0, ...}`，见 §3.1） |
| `block_k` | `128 / get_element_size(mma_kind)` | WGMMA K 维与 dtype 绑定：BF16 元素 2B → `block_k=64`；FP8 元素 1B → `block_k=128` |

**2. 按 `gemm_type` 的 `block_m` 候选**

| `gemm_type` | `block_m` 候选 |
|-------------|----------------|
| Normal / Batched / KGroupedContiguous | 基础 `{64, 128}`；`m≤16` 再加 16；`m≤32` 再加 32；输出不是 FP32 时再加 256 |
| MGroupedContiguous / MGroupedContiguousWithPsumLayout | **只有一个值**：`heuristics_runtime->get_mk_alignment_for_contiguous_layout()`（默认 128，可被 Python API 改） |
| MGroupedMasked | `{64, 128}` |

小 M 加 16/32 是为了避免 TMA 在 L2 边界 OOB；256 仅非 FP32 输出路径尝试更大 tile。

**3. `disable_multicast` 与 cluster 上限**

`disable_multicast = true` 当且仅当：

- `KGroupedContiguous` 且 `num_groups > 4`（K 组太多，multicast 收益差），**或**
- `Batched`（batched GEMM 不支持 multicast）

此时 `cluster_m`、`cluster_n` 循环上界都是 1，只能 `(1,1)`。

否则 `cluster_m, cluster_n ∈ {1, 2}`，但还要满足 **`cluster_m × cluster_n ≤ 2`**（即最多 2 个 SM 组一个 cluster，不能 2×2）。额外还要 `num_sms % cluster_size == 0`。

**4. 预过滤：`num_stages ≥ 3/4` 与 `swizzle % 64`**

源码（§3.5）：

```cpp
if (num_stages < 3 or (block_m * block_n < 128 * 192 and num_stages < 4))
    continue;
if (storage_config.swizzle_a_mode % 64 != 0 or storage_config.swizzle_b_mode % 64 != 0)
    continue;
```

- **`num_stages ≥ 3`**：pipeline 至少 3 stage 才能盖住 TMA 延迟（double/triple buffering 思路）。
- **`num_stages ≥ 4`（小 tile）**：当 `block_m × block_n < 128 × 192`（即 24576）时要求 4 stage——小 tile 每 stage smem 占用少，应多 stage 换 latency hiding。
- **`swizzle % 64 == 0`**：`swizzle_*_mode` 是 swizzle 粒度（字节）。32B swizzle 实测性能差，过滤掉 `% 64 != 0` 的配置，只留 64B 及以上 swizzle。

**5. 1D1D 的 `store_block_m = 64`**

1D1D kernel 用**单个 warp group** 做 TMA store；Hopper WGMMA 的 M 维固定为 64。因此 store 块 M 不能跟 tile 的 `block_m` 走，而固定为 `wgmma_m = 64`：

```cpp
store_block_m = (kernel_type == Kernel1D1D) ? 64 : layout.block_m;
```

load 仍用完整 `block_m`；只是写回 C/D 的 epilogue 粒度是 64。

**6. `num_cycles` 模型与 multicast 单 wave 惩罚**

对每个候选 layout，`get_layout_info` 粗算「完成全部 block 要多少 cycle」：

1. 用 `get_expected_m/n/k/groups` 算 `num_blocks`、`num_waves`。
2. 按 block 估算 A/B、C/D 的 L2 / L1 搬运字节（cluster 会缩小 L2 读量：`block_m/cluster_n + block_n/cluster_m`）。
3. 除以常数带宽模型得 `num_l2_cycles`、`num_l1_cycles`。
4. `wave_efficiency = num_blocks / (num_waves × num_sms)`（尾波空闲会拉低效率）。
5. **`num_cycles = max(l1, l2) / wave_efficiency`**（取 L1/L2 瓶颈，再除以 wave 利用率）。

**Multicast 单 wave 惩罚**：若 `cluster_size > 1` 且 `num_waves ≤ 1`（全 job 一轮 wave 就结束），multicast 省带宽但增加同步/调度复杂度，在单 wave 下不划算，于是 **`num_cycles = INT64_MAX`**，相当于在 compare 里直接淘汰。

**7. SM90 的 `compare`**

只有一条规则：

```cpp
return a.num_cycles < b.num_cycles;  // true 表示 a 更优
```

`get_best_config` 里 `compare(info, best)` 为 true 时更新 best——**`num_cycles` 更小者赢**。不看 wave 数、cluster 大小等（那些已间接反映在 `num_cycles` 和 multicast 惩罚里）。SM100 才用多级规则链（见 [07-heuristics-sm100.md §8.2](./07-heuristics-sm100.md#82-compare-规则链优先级从高到低)）。

---

## 11. 建议动手

```bash
export DG_PRINT_CONFIGS=1
# 在 SM90 GPU 上跑 Hopper 路径测试
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q 2>&1 | head -20
```

对比不同 `m/n/k` 下 stdout 的 `Layout(...)`、`LayoutInfo(num_cycles=...)`；可配合 `deep_gemm.set_block_size_multiple_of(8)` 观察候选缩小（见 [03-heuristics-runtime.md](./03-heuristics-runtime.md)）。

---

## 12. 系列索引

| 篇 | 文档 | 源码 |
|----|------|------|
| 05 | [05-heuristics-common.md](./05-heuristics-common.md) | `heuristics/common.hpp` |
| **06**（本篇） | `06-heuristics-sm90.md` | `heuristics/sm90.hpp` |
| 07 | [07-heuristics-sm100.md](./07-heuristics-sm100.md) | `heuristics/sm100.hpp` |
