# 1.1 Runtime & Heuristics（7/7）：`heuristics/sm100.hpp`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.1 阅读顺序第 7 项  
> **源码**：[`csrc/jit_kernels/heuristics/sm100.hpp`](../../../csrc/jit_kernels/heuristics/sm100.hpp)  
> **前置**：[05-heuristics-common.md](./05-heuristics-common.md)（`get_best_config<ArchSpec>` 流程）  
> **对照**：[06-heuristics-sm90.md](./06-heuristics-sm90.md)（Hopper 策略）  
> **专题**：[04a-swap-ab.md](./04a-swap-ab.md)（`swap_ab` 优化背景）、[07a-utccp.md](./07a-utccp.md)（UTCCP / SF 搬运）

---

## 1. 它是什么？

`sm100.hpp` 定义 **`SM100ArchSpec`**——Blackwell（SM100）架构的 heuristics **策略实现**，供 `get_best_config<SM100ArchSpec>(desc)` 实例化。

```text
get_best_config<SM100ArchSpec>(desc)
    → SM100ArchSpec::get_layout_candidates   // swap_ab 枚举 + 硬约束过滤
    → SM100ArchSpec::get_layout_info + compare  // wave 统计 + 规则链选优
    → get_storage_config / get_pipeline_config / get_launch_config
    → GemmConfig
```

| 与相邻文件 | 关系 |
|------------|------|
| [`common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp) | 只调用 **`ArchSpec` 六接口**（见 §2）；`get_sf_uttcp_aligned_block_sizes` 是内部 helper |
| [`config.hpp`](../../../csrc/jit_kernels/heuristics/config.hpp) | 输入/输出 struct |
| [`runtime.hpp`](../../../csrc/jit_kernels/heuristics/runtime.hpp) | `heuristics_runtime` 约束 block 枚举步长、m-grouped 对齐 |
| [`utils.hpp`](../../../csrc/jit_kernels/heuristics/utils.hpp) | `get_swizzle_mode`、`get_element_size` 等 helper |

**SM100 特点（相对 SM90）**：支持 **`swap_ab` 枚举**；m-grouped **强制 swap**；cluster 规则与 swap 耦合；选型靠 **`compare` 规则链**（`num_cycles` 目前恒为 0）；epilogue 线程 128/128 切分；有 **[UTCCP](./07a-utccp.md) SF 对齐** helper。

### 1.1 这些规则体现了哪些 SM100 高性能原则？

下文各节的过滤与 `compare` 规则，本质是 **把 Blackwell 硬件约束和工程经验写进 Host 侧 config 选择**。读 `sm100.hpp` 时可对照下面七条原则。

#### 原则 1：先服从硬件，再谈调优

§4.5 的硬过滤说明：SM100 上高性能不是在任意 block 上微调，而是在 **合法 config 空间** 里搜索。

| 规则（文档节） | 原则 |
|----------------|------|
| UMMA / swizzle 对齐 64/128/8（§4.5） | tile 须匹配 MMA 与 TMA swizzle 粒度 |
| `swap_ab → block_n == 128`（§4.5） | SwapAB 须贴 Layout A/D 的 UMMA M=128 |
| `2×umma_n + tmem_sf_cols ≤ 512`（§4.5） | **TMEM** 是 block-scaled 路径的新瓶颈，须预算 SF 列 |
| K major 要求 128B swizzle（§4.5） | 访存 layout 须与指令假设一致 |
| cluster 与 M/N 切分整除（§4.4） | multicast 仅在合法时启用 |

#### 原则 2：TMEM + warp 分工决定 pipeline 形态

相对 SM90，Blackwell 特有思路体现在 §5–§7：

| 规则 | 原则 |
|------|------|
| `load_block = tile / cluster`（§5） | multicast 下按 **每 CTA 实际 load 量** 算 storage |
| TMA 32 + math 128 + epilogue 128（§7） | TMEM 累加器 + **独立 epilogue warp group**，写回与 mainloop 解耦 |
| smem 含 tmem / SF barrier（§6） | SMEM→TMEM（[UTCCP](./07a-utccp.md)）与 MMA 是另一条 pipeline |
| SF 128 对齐（§3） | block-scaled 多一条 SMEM→TMEM 路径，tile 须为之留位 |
| max stages 32（§6） | 在 smem 预算内 **尽量加深 pipeline**，掩盖搬运延迟 |

#### 原则 3：占空优先于微观带宽模型

`compare` 规则链（§8.2）当前比 SM90 的 `num_cycles` 更强调 **先把 SM 填满**：

```text
单 wave 优先 → cluster 更大 → wave 更少 → 尾波更满 → tile 更小（间接更多 stage）
```

- 避免多 wave / 空尾波（launch 与 SM 空闲）。
- 合法时优先更大 cluster（multicast 省 L2）。
- 更小 tile 换更多 stage，hide TMA / UTCCP / MMA 延迟（§8.2 注释）。

#### 原则 4：算子形态驱动策略（一套 tile 打天下）

| 路径（§4.1–§4.3） | 原则 |
|---------------------|------|
| m-grouped 快路径：固定 swap、block_n=128 | 已知小 M + 大 N，用最稳 layout，Host 零枚举 |
| 一般路径枚举 swap_ab | 小 M decode 走 SwapAB，大 M 走正常路径 |
| 小 M 离散 block_m（32/64/128） | 避免 TMA L2 OOB |
| 小 K 时 block_n 上界 128 | K 短时 epilogue 易成瓶颈，缩小 store 块 |

#### 原则 5：SwapAB 是一等公民

见 [04a-swap-ab.md](./04a-swap-ab.md)：UMMA M 固定 128，小 M 沿 M 切 tile 浪费大 → 把 M 映射到可变 N。Heuristics 中 swap 时 `cluster_m=1`、store_block_m=16（§5），均与 **MMA 不对称性** 绑定，不是 Hopper「沿 M 切 + WGMMA M=64」的简单延伸。

#### 原则 6：三类 memory 分工

```text
GMEM ──TMA──► SMEM ──UMMA load──► 计算
              SMEM ──UTCCP──► TMEM ──► block-scaled MMA / 累加器
              TMEM ──ld──► epilogue ──► GMEM
```

Heuristics 分别约束 SMEM（§6）、TMEM（§3、§4.5）、线程/epilogue 角色（§5、§7）——config 须 **三处同时闭合**。

#### 原则 7：搜索空间可控（工程可落地）

| 机制（§4.3.1 等） | 原则 |
|-------------------|------|
| `lcm(硬件粒度, block_*_multiple_of)` | 只枚举合法且可调的点，利于 JIT 缓存 |
| m-grouped 单一 layout | 生产路径 latency 可预期 |
| cluster ≤ 2 | 实现复杂度与 multicast 收益的平衡 |

**一句话**：在 UMMA/TMEM/UTCCP/multicast 硬约束内，按算子形态选 SwapAB 与 tile，优先占满 SM，用 deep pipeline 与 warp 分工掩盖延迟，并为 block-scaled SF 单独预算 SMEM 与 TMEM。

硬件约束与 PTX/CUTLASS 原文对照见 [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md)。

---

## 2. `ArchSpec` 六接口 + 内部 helper

[`common.hpp`](../../../csrc/jit_kernels/heuristics/common.hpp) 通过 `get_best_config<SM100ArchSpec>` 只依赖下面 **6 个** `static` 方法；`get_sf_uttcp_aligned_block_sizes` **不在** 该接口内，由本 struct 在 `get_layout_candidates` / `get_pipeline_config` 内部调用。

| 方法 | 行号区间 | 职责 |
|------|----------|------|
| `get_layout_candidates` | 27–148 | swap_ab × block × cluster 枚举 + 硬约束过滤 |
| `get_storage_config` | 150–174 | load/store 块（含 cluster 缩放）、swizzle |
| `get_pipeline_config` | 176–217 | smem 分项（含 tmem/barrier）→ stage 数 |
| `get_launch_config` | 219–226 | 256 线程 = 32 TMA + 128 non-epilogue + 128 epilogue（见 §7） |
| `get_layout_info` | 228–238 | wave 统计（`num_cycles` 暂未实现） |
| `compare` | 241–266 | 多级规则链选优 |

**内部 helper**（`mega_moe.hpp` 等也会直接调用）：

| 方法 | 行号 | 职责 |
|------|------|------|
| `get_sf_uttcp_aligned_block_sizes` | 17–25 | MXFP8FP4 的 SF block 对齐到 128 元素（[UTCCP](./07a-utccp.md)） |

常量：`static constexpr int smem_capacity = 232448`（与 SM90 相同）。

---

## 3. `get_sf_uttcp_aligned_block_sizes`

MXFP8FP4 kernel 的 scale factor 须满足 **UTCCP 128 元素对齐**（详见 [07a-utccp.md](./07a-utccp.md)）。

**笔误**：函数名中的 `uttcp` 是开发者笔误，少写了一个 `c`；所指硬件路径是 **UTCCP**，与同函数内常量 `num_utccp_aligned_elems` 及 CuTe 的 `SM100_UTCCP_*` 一致。仓库里尚未改名，下文仍按源码拼写。

```17:24:csrc/jit_kernels/heuristics/sm100.hpp
    static std::pair<int, int> get_sf_uttcp_aligned_block_sizes(
        const int& block_m, const int& block_n, const MmaKind& mma_kind) {
        constexpr int num_utccp_aligned_elems = 128;
        switch (mma_kind) {
            case MmaKind::BF16: return {0, 0};
            case MmaKind::MXFP8FP4: return {align(block_m, num_utccp_aligned_elems), align(block_n, num_utccp_aligned_elems)};
```

| `mma_kind` | 返回值 |
|------------|--------|
| BF16 | `{0, 0}`（无 SF smem） |
| MXFP8FP4 | `{align(block_m, 128), align(block_n, 128)}` |

用于 `get_layout_candidates` 的 **tensor memory 容量检查**，以及 `get_pipeline_config` 的 SF smem 估算。

---

## 4. `get_layout_candidates` — 枚举与过滤

### 4.1 两条路径

```text
m-grouped（Contiguous / PsumLayout / Masked）
    → 快路径：swap_ab=1，固定 block_n=128，单一 layout

其余 gemm_type
    → swap_ab ∈ {0,1} × block_m/n × cluster 全枚举
```

### 4.2 m-grouped 快路径

```31:42:csrc/jit_kernels/heuristics/sm100.hpp
        if (desc.gemm_type == GemmType::MGroupedContiguous or
            desc.gemm_type == GemmType::MGroupedContiguousWithPsumLayout or
            desc.gemm_type == GemmType::MGroupedMasked) {
            const bool swap_ab = true;
            const auto block_n = 128;
            const auto block_m = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
            const auto cluster_m = 1;
            const auto cluster_n = ceil_div(desc.n, block_n) % 2 == 0 and desc.num_sms % 2 == 0 ? 2 : 1;
```

| 字段 | 值 |
|------|-----|
| `swap_ab` | 恒 `true`（见 [04a-swap-ab.md](./04a-swap-ab.md)） |
| `block_n` | 128（Layout A/D 的 UMMA M） |
| `block_m` | `get_mk_alignment_for_contiguous_layout()` |
| `cluster_m` | 1 |
| `cluster_n` | N 方向 block 数为偶且 `num_sms % 2 == 0` → 2，否则 1 |

直接 **`return { layout }`**，**不经过** §4.5 的 TMEM / swizzle 硬过滤循环。因此该路径依赖：`block_m = get_mk_alignment_for_contiguous_layout()`、`block_n = 128`、swap 与 cluster 规则本身已满足硬件约束（若上游 `mk_alignment` / `num_sms` 不合法，问题在 dispatch 前就应暴露，而非靠过滤循环兜底）。

### 4.3 一般路径：搜索空间维度

六层嵌套：

```text
swap_ab (0/1) × block_m 候选 × block_n 候选 × cluster_m × cluster_n × 硬约束过滤
```

固定项：`block_k = 128 / get_element_size(mma_kind)`。

#### swap_ab = 1（SwapAB 路径）

| 维度 | 规则 |
|------|------|
| `block_m` | 步长 `lcm(16, get_block_m_multiple_of())`，上界 256 |
| `block_n` | **固定 128**（`layout_ad_m`） |
| `cluster_m` | 必须 1（swap 后 layout A/D 只能在 cluster N 上 multicast） |
| `cluster_n` | 1 或 2 |

#### swap_ab = 0（正常路径）

| 维度 | 规则 |
|------|------|
| `block_m` | `m≤32→32`，`m≤64→64`，否则 128 |
| `block_n` | 若 `16 % block_n_multiple_of == 0` 加 16；步长 `lcm(32, block_n_multiple_of)`；上界 `k≤256 ? 128 : 256` |
| `cluster_m` | 1 或 2 |
| `cluster_n` | **必须 1**（仅 layout A/D 支持 cluster N） |

#### 4.3.1 枚举步长：`std::lcm` 做什么？

`swap_ab=1` 时枚举 `block_m`、`swap_ab=0` 时枚举 `block_n`，都用 **`for (i = step; i <= end; i += step)`** 生成候选。`step` 来自 C++17 的 **`std::lcm(a, b)`**——**最小公倍数**（least common multiple）。

```52:55:csrc/jit_kernels/heuristics/sm100.hpp
                int step = std::lcm(16, heuristics_runtime->get_block_m_multiple_of());
                int end = 256;
                for (int i = step; i <= end; i += step)
                    block_m_candidates.push_back(i);
```

```69:73:csrc/jit_kernels/heuristics/sm100.hpp
                int step = std::lcm(32, heuristics_runtime->get_block_n_multiple_of());
                int end = desc.k <= 256 ? 128 : 256;
                for (int i = step; i <= end; i += step)
                    block_n_candidates.push_back(i);
```

**为什么要 lcm，而不是直接用 `block_*_multiple_of`？**

候选 block 大小须 **同时** 满足两类约束：

| 约束来源 | SM100 典型值 | 含义 |
|----------|--------------|------|
| 硬件 / MMA 粒度 | swap 路径 **16**；正常路径 block_n **32** | UMMA、swizzle 等要求 tile 至少这么对齐 |
| 用户倍数 | `heuristics_runtime->get_block_m/n_multiple_of()`（默认 **1**） | Python `deep_gemm.set_block_size_multiple_of(...)` 注入，缩小搜索或强制试特定倍数 |

`step = lcm(硬件粒度, 用户倍数)` 保证 **`i = step, 2×step, 3×step, …` 每一个候选都是两者的公倍数**——既不低于硬件下限，又符合用户设置的倍数。

**例子**（`get_block_m_multiple_of() == 8`，swap 路径）：

```text
step = lcm(16, 8) = 16
候选 block_m：16, 32, 48, …, 256
```

若用户设为 **24**：`step = lcm(16, 24) = 48` → 候选 **48, 96, 144, 192, 240**（跳过 16/32 等不满足 24 倍数的值）。

正常路径 block_n 把硬件基数换成 **32**（`lcm(32, block_n_multiple_of)`）；`16` 能否进候选列表单独用 `16 % block_n_multiple_of == 0` 判断（见上表 swap_ab=0 一行）。

`block_*_multiple_of` 的 Python API 与默认值见 [03-heuristics-runtime.md §6](./03-heuristics-runtime.md#6-block_m_multiple_of--block_n_multiple_of)。

### 4.4 cluster 通用约束

- `cluster_m × cluster_n ≤ 2`
- `desc.num_sms % cluster_size == 0`
- multicast 整除：`ceil_div(m, block_m) % cluster_m == 0`，`ceil_div(n, block_n) % cluster_n == 0`

### 4.5 硬约束过滤

| 过滤 | 原因 |
|------|------|
| `(block_m/cluster_n) % load_block_m_requirement != 0` | swizzle / MMA 对齐；FP4→128，MN major→64，K major→8 |
| `(block_n/cluster_m) % load_block_n_requirement != 0` | 同上（B 侧） |
| `swap_ab && block_n != 128` | SwapAB 要求 block N = Layout A/D UMMA M |
| `2 * umma_n + tmem_sf_cols > 512` | tensor memory 容量（MXFP8FP4 含 SF 列） |
| K major 且 swizzle ≠ 128 | A/B 至少一侧 K major 时要求 128B swizzle |

通过后 `candidates.push_back(layout)`；最终 `DG_HOST_ASSERT(not candidates.empty())`。

---

## 5. `get_storage_config`

```154:158:csrc/jit_kernels/heuristics/sm100.hpp
        const auto load_block_m = layout.block_m / layout.cluster_n;
        const auto load_block_n = layout.block_n / layout.cluster_m;
        const auto store_block_m = layout.swap_ab ? umma_step_n : std::min(layout_ad_m, layout.block_m);
        const auto store_block_n = layout.block_n;
```

| 字段 | SM100 规则 |
|------|------------|
| `load_block_m/n` | tile 尺寸 **除以 cluster**（每 CTA 实际 load 量） |
| `store_block_m` | swap → **16**（`umma_step_n`）；否则 `min(128, block_m)` |
| `store_block_n` | = `block_n` |
| `swizzle_*_mode` | 按 inner dim 算；CD 始终启用 swizzle（SM90 FP32 除外） |

---

## 6. `get_pipeline_config`

与 SM90 的主要差异：

| 项 | SM100 |
|----|-------|
| `kNumMaxStages` | **32**（SM90 为 16） |
| `smem_cd` | swap：`store_m × store_n × elem × 2`；否则：`store_m × swizzle_cd × 2` |
| `smem_barriers` | `32×8×3 + 2×8×2 + 8`（TMA / SF / tmem barrier + TC util） |
| `smem_tmem_ptr` | 4 字节 |
| SF per stage | 仅 1D1D：用 `get_sf_uttcp_aligned_block_sizes` 算 smem（[UTCCP](./07a-utccp.md)） |

```210:212:csrc/jit_kernels/heuristics/sm100.hpp
        int num_stages = std::min(
            (smem_capacity - smem_extra) / smem_per_stage,
            kNumMaxStages);
```

---

## 7. `get_launch_config` 与 kernel 线程分工

```219:225:csrc/jit_kernels/heuristics/sm100.hpp
        return {
            desc.num_sms,
            layout.get_cluster_size(),
            256,
            32, 128, 128, 128
        };
```

| 字段 | 值 | 说明 |
|------|-----|------|
| `num_threads` | 256 | = `num_non_epilogue_threads` + `num_epilogue_threads` |
| `num_tma_threads` | 32 | 与 SM90 字段对齐；**SM100 FP8 kernel 模板不读此字段** |
| `num_math_threads` | 128 | 同上；**命名遗留**，实际 mainloop 预算见 `num_non_epilogue_threads` |
| `num_non_epilogue_threads` | 128 | 传入 `sm100_fp8_fp4_gemm_1d1d.cuh` 的 `kNumNonEpilogueThreads` |
| `num_epilogue_threads` | 128 | 传入 `kNumEpilogueThreads` |

[`sm100_fp8_fp4_gemm_1d1d.cuh`](../../../deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh) 按 **warp 角色** 切分（非「128 个线程都做 math」）：

| Warp | 角色 |
|------|------|
| 0 | TMA load（A/B/SF/CD descriptor prefetch + 主循环 issue） |
| 1 | UMMA issue（`tcgen05.mma`；仅 leader CTA） |
| 2 | UTCCP 前 SMEM warp transpose |
| 3 | （在 128 non-epilogue 预算内，无额外主循环角色） |
| 4–7 | Epilogue warp group（TMEM → gmem store，128 线程） |

**勿混淆**：`LaunchConfig` 同时填 `num_math_threads=128` 与 `num_non_epilogue_threads=128`，但 **FP8/FP4 JIT 只实例化后两者**；mainloop 是 TMA + UMMA issue + UTCCP 三条 warp 流水线，不是 128-wide math warp group（SM90 的 `num_tma_threads + num_math_threads` 模型）。

SM90 对应字段为 `num_non_epilogue_threads` / `num_epilogue_threads` = 0（无 epilogue 线程切分）。

---

## 8. `get_layout_info` + `compare` — 选型模型

### 8.1 `get_layout_info`

只算 wave 占空，**不算周期**：

```228:237:csrc/jit_kernels/heuristics/sm100.hpp
        const auto num_blocks =
            ceil_div(desc.get_expected_m(), layout.block_m) *
            ceil_div(desc.get_expected_n(), layout.block_n) *
            desc.get_expected_num_groups();
        const auto num_waves = ceil_div(num_blocks, desc.num_sms);
        // ...
        // TODO: calculate expected cycles
        return {num_waves, last_wave_util, 0, layout};
```

`num_cycles` 恒为 **0**——选型完全依赖 `compare` 规则链，而非 SM90 的 L1/L2 带宽模型。

### 8.2 `compare` 规则链（优先级从高到低）

```241:265:csrc/jit_kernels/heuristics/sm100.hpp
    static bool compare(const LayoutInfo& a, const LayoutInfo& b) {
        // Single wave is always better
        if ((a.num_waves == 1 or b.num_waves == 1) and a.num_waves != b.num_waves)
            return a.num_waves < b.num_waves;
        // Doing multicast is better
        if (a.layout.get_cluster_size() != b.layout.get_cluster_size())
            return a.layout.get_cluster_size() > b.layout.get_cluster_size();
        // ...
```

| 优先级 | 规则 | `compare(a,b)==true` 表示 |
|--------|------|---------------------------|
| 1 | 单 wave 优先 | 若一方 `num_waves==1`，选 wave 更少者 |
| 2 | cluster 更大 | `cluster_size` 更大者优 |
| 3 | wave 更少 | `num_waves` 更小者优 |
| 4 | 尾波占用更高 | `last_wave_util` 更大者优 |
| 5 | block 和更小 | `block_m + block_n` 更小者优 |
| 6 | tile 面积更小 | `block_m × block_n` 更小者优（间接倾向更多 stage） |

注释里「More stages is better」通过 **更小的 tile 面积** 间接体现（更小 tile → 同样 smem 下 stage 更多）。

---

## 9. 数据流（在 heuristics 链中的位置）

```mermaid
flowchart TB
  DESC["GemmDesc"]
  MG{"m-grouped?"}
  FAST["快路径\nswap=1, block_n=128"]
  ENUM["swap_ab × block × cluster\n枚举+过滤"]
  INFO["get_layout_info\n(wave only)"]
  CMP["compare\n(规则链)"]
  WIN["赢家 Layout"]
  REST["storage / pipeline / launch"]
  CFG["GemmConfig"]

  DESC --> MG
  MG -->|是| FAST --> INFO
  MG -->|否| ENUM --> INFO
  INFO --> CMP --> WIN --> REST --> CFG
```

| 谁调用 | 场景 |
|--------|------|
| `impls/sm100_*.hpp` | 所有 Blackwell GEMM：`get_best_config<SM100ArchSpec>(desc)` |

---

## 10. 与 SM90 的关键差异（速查）

| 项 | SM90 | SM100 |
|----|------|-------|
| `swap_ab` | 恒 0 | 枚举 0/1；m-grouped 强制 1 |
| m-grouped | 枚举 `{64,128}` 或对齐值 | **单一固定 layout** |
| 选型 | `num_cycles` 最小 | 规则链（wave → cluster → …） |
| `num_cycles` | L1/L2 模型 | 恒 0（TODO） |
| max stages | 16 | 32 |
| epilogue 线程 | 0 | 128 + 128 |
| load block | = tile | tile / cluster |
| [UTCCP SF](./07a-utccp.md) | 无 | `get_sf_uttcp_aligned_block_sizes` |
| tmem 容量检查 | 无 | `2×umma_n + sf_cols ≤ 512` |

详见 [06-heuristics-sm90.md §9](./06-heuristics-sm90.md#9-与-sm100-的关键差异速查)。

---

## 11. 自检

- [ ] 能区分 m-grouped 快路径与一般枚举路径
- [ ] 能说明 swap_ab=0/1 下 block_m/n、cluster 约束的差异
- [ ] 知道 SwapAB 要求 `block_n == 128`
- [ ] 能解释 tmem 容量检查与 [UTCCP](./07a-utccp.md) SF 对齐 helper 的用途
- [ ] 知道 SM100 `load_block = tile / cluster`
- [ ] 能按优先级列出 `compare` 的 6 条规则
- [ ] 知道 `num_cycles` 尚未实现，选型不靠周期模型

---

## 12. 建议动手

```bash
export DG_PRINT_CONFIGS=1
# 在 SM100 GPU 上跑 Blackwell 路径测试
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q 2>&1 | head -20
```

对比小 M / 大 N 下 `Layout(swap_ab=...)` 是否走 SwapAB；m-grouped 场景应看到 `swap_ab=1, block_n=128`。可配合 [04a-swap-ab.md](./04a-swap-ab.md) 对照 kernel 侧 epilogue 行为。

---

## 13. 系列索引

| 篇 | 文档 | 源码 |
|----|------|------|
| 06 | [06-heuristics-sm90.md](./06-heuristics-sm90.md) | `heuristics/sm90.hpp` |
| **07**（本篇） | `07-heuristics-sm100.md` | `heuristics/sm100.hpp` |
| 07b | [07b-sm100-hardware-constraints-sources.md](./07b-sm100-hardware-constraints-sources.md) | PTX/CUTLASS 原文摘录 |
