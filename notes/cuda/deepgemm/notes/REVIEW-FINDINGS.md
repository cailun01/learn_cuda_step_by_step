# DeepGEMM Notes 质量 Review — Findings

> 状态：**Pass 0–5 完成**；**第二阶段改稿已落地**（仅 `plan/` + `source_code/`；**未改 `blog/`**）  
> 范围：`notes/` 下全部 Markdown，共 **74** 篇  
> 扫描备注：相对链接 OK ≈ 733；真断链/错路径见 `L-*`；C++ lambda 伪链接 ≈ 42 处归入 `F-001`（不逐条开票）  
>
> **`notes/blog/` 约定（重要）**：该目录文章为从网上下载的外部原文归档，**一律不修改其中任何内容**（含错字、断链、空节、过时 API）。涉及 blog 的 finding（如 `Q-003`–`Q-010`、`L-012`、`F-001` 中 blog 侧）仅作「阅读风险 / 引用方如何处理」记录；第二阶段改稿只改 `plan/`、`source_code/` 等对 blog 的引用与警示，不触碰 `blog/` 正文。

---

## Pass 5 — 摘要

### 计数（去重后）

| Severity | 条数 | 说明 |
|----------|------|------|
| **P0** | **10** | 导航断链、索引假「待写」、k-grouped 归属错误 |
| **P1** | **14** | 过时 blog、事实冲突、空节、短路径、外部环境链 |
| **P2** | **10** | 错字、去重、交叉链接、双名说明 |
| **格式记录** | 1 | `F-001`（不计入上表） |
| **合计正式 finding** | **34** | |

重叠说明：`Q-001`≈`I-006`，`Q-014`≈`I-001`/`L-003`，`Q-015`≈`I-004`/`L-002`，`Q-016`≈`I-007`，`Q-017`≈`T-001`——摘要按主 id 计一次，正文保留交叉引用。

### 建议改稿顺序（第二阶段）— **已执行**

1. ~~导航急救~~ → 已修 `plan/README`、`07`、`05`、`source_code/README`、`plan/02`
2. ~~索引保鲜~~ → 已修 `scaffolding/03`、`source_code/README`、`kernels/README`/`05`/`05a`
3. ~~事实纠错~~ → 已修 `plan/03`（k-grouped）、`plan/08`（寄存器）、`plan/04`+`plan/README`（recipe）
4. ~~blog 引用侧警示~~ → 已改 `plan/06`、`08`、`03`、`05`、`phase0/03`、`00`（**未动 `blog/`**）
5. ~~路径补全~~ → 已修 `01-api-bindings`、`05c`、`06-resources` arch 路径
6. ~~术语 / 去重 / 锚点~~ → SymmBuffer 对照、`06` 最小知识集改链 `00`、primer `#primer-4-4/5`
7. ~~环境相关~~ → `07b`/`09a` 改为本机 `file:///home/cailun/codes/cuda_codes/...` + 文首说明

### Glossary 建议（统一写法）

| 概念 | 推荐写法 |
|------|----------|
| 对称缓冲 | Python `SymmBuffer` ↔ CUDA `layout::SymBuffer`（`sym_buffer.cuh`） |
| SF 粒度变体 | **1D2D**（主路径 forward）/ **1D1D**（wgrad、**k-grouped**） |
| Grouped | `MGroupedContiguous` / `MGroupedMasked` → 1D2D；`KGroupedContiguous` → 1D1D |
| 寄存器（SM90） | BF16 TMA=`48`；FP8 1D2D TMA=`40`；Math 随 `kNumMathThreads`（常 248/232） |
| SM100 默认 recipe | FP32 SF → `(1,128,128)`；INT/UE8M0 SF → `(1,1,128)`（勿笼统写「SM100 默认 (1,1,128)」） |
| Layout 三义 | CuTe **Major** ≠ DeepGEMM **SF layout** ≠ heuristics **`Layout` enum** |
| 头文件短路径 | 笔记中写 `deep_gemm/ptx/...` 时，仓库实为 `deep_gemm/include/deep_gemm/ptx/...` |

---

## Pass 0 — 清单与约定

### 0.1 目录角色

| 区域 | 篇数 | 角色 |
|------|------|------|
| `plan/` | 10 | 学习计划、时间线、资源、完成标准；阅读总入口 |
| `blog/` | 23 | 网上下载的外部原文归档（编号 1–23）；**禁止改稿**；可含过时路径，不当默认权威 |
| `source_code/` | 41 | 按阶段源码导读；事实叙述优先以此为准 |
| **合计** | **74** | 无顶层 `notes/README.md` |

`source_code/` 细分：根 README 1 + `arch/` 2 + `phase0/` 4 + `scaffolding/` 22 + `kernels/` 9 + `utils/` 3。

### 0.2 完整文件清单

#### `plan/`（10）

- `plan/README.md`
- `plan/00-cutlass-cute-primer.md`
- `plan/01-phase0-global.md` … `plan/08-hopper-gemm-external-primer.md`

#### `blog/`（23）

- `blog/1.md` … `blog/23.md`（连续编号；无子目录 README）

#### `source_code/`（41）

- 根 / `arch/` / `phase0/` / `utils/`：见既有索引
- `scaffolding/`：`01`–`17`（含 `04a`/`07a`/`07b`/`09a`）+ README
- `kernels/`：`01`–`05c` + README（**无** `06`/`07` 文件）

### 0.3 权威源约定

| 优先级 | 来源 |
|--------|------|
| 1 | 仓库源码 `deep_gemm/`、`csrc/`、`tests/` |
| 2 | `source_code/` 金样：`phase0/01`、`phase0/02`、`scaffolding/01`、`kernels/05*`；`plan/08`（须区分 BF16/FP8） |
| 3 | `plan/` 速查与阶段计划 |
| 4 | `blog/`（冲突 → `stale` / 阅读风险；**不修改 blog 正文**，只在 plan/source_code 引用侧加警示） |

**不算笔记缺陷**：源码自身 TODO；lambda/模板伪 Markdown 链接（`F-001`）；本机 `file://`（标 env-local）。  
**硬约束**：`notes/blog/` 为下载原文，改稿阶段不得编辑该目录下任何文件。

### 0.4 Findings 字段模板

```text
- id / severity / category / file / evidence / issue / suggestion / pass
```

前缀：`L-` 链接 · `I-` 索引 · `C-` 矛盾 · `T-` 术语 · `Q-` 清晰度 · `F-` 格式。

### 0.5 Pass 状态

| Pass | 状态 |
|------|------|
| 0–5 | **全部完成** |

---

## Findings 正文

### Pass 1 — 链接与路径

- id: L-001
- severity: P0
- category: link
- file: notes/plan/02-phase1-scaffolding.md
- evidence: `[...](../../../csrc/utils/layout.hpp)` 等 §1.2 阅读表（约 L60–65）
- issue: 相对路径多一层 `../`，解析到仓库外的 `deepseek_ai/csrc/...`；`layout.hpp` 等文件在仓库内实际存在。
- suggestion: 全部改为 `../../csrc/...`、`../../deep_gemm/...`、`../../tests/...`。
- pass: 1

- id: L-002
- severity: P0
- category: link
- file: notes/plan/05-phase4-mega-moe.md
- evidence: `[notes/blog/21.md](../notes/blog/21.md)`
- issue: 解析为不存在的 `notes/notes/blog/21.md`。
- suggestion: 改为 `[../blog/21.md](../blog/21.md)`。
- pass: 1
- see_also: I-004, Q-015

- id: L-003
- severity: P0
- category: link
- file: notes/plan/README.md
- evidence: `[notes/arch/architecture.md](../notes/arch/architecture.md)`
- issue: 多一层且旧路径；真实文件为 `notes/source_code/arch/architecture.md`。
- suggestion: 改为 `../source_code/arch/architecture.md`。
- pass: 1
- see_also: I-001, L-004, Q-014

- id: L-004
- severity: P0
- category: link
- file: notes/plan/07-bitwise-alignment.md
- evidence: `[架构说明](../notes/arch/architecture.md)`
- issue: 同 L-003。
- suggestion: 改为 `../source_code/arch/architecture.md`。
- pass: 1

- id: L-005
- severity: P0
- category: link
- file: notes/source_code/README.md
- evidence: `[notes/plan/](../../plan/)` 及表内全部 `../../plan/*.md`
- issue: 从 `source_code/` 用 `../../plan/` 落到仓库外 `DeepGEMM/plan/`；子目录 `phase0/` 的 `../../plan/` 反而正确。
- suggestion: 根 README 全部改为 `../plan/...`。
- pass: 1
- see_also: I-005

- id: L-006
- severity: P1
- category: link
- file: notes/source_code/kernels/01-api-bindings.md
- evidence: `[tests/test_core.py](../../../tests/test_core.py)`；`phase0/03-blog-supplement.md` 亦提及
- issue: 仓库无 `tests/test_core.py`（现有 `test_fp8_fp4.py`、`test_bf16.py` 等）。
- suggestion: 改为实际测试文件（如 `test_fp8_fp4.py`），或删除该链。
- pass: 1

- id: L-007
- severity: P1
- category: link
- file: notes/source_code/kernels/05c-sm90-fp8-1d2d-cutlass-cute-usage.md
- evidence: `[...](../../../deep_gemm/mma/sm90.cuh)`、`ptx/wgmma.cuh`、`common/*`、`scheduler/gemm.cuh` 等多处
- issue: 缺少 `include/deep_gemm/` 段；真实路径为 `deep_gemm/include/deep_gemm/{mma,ptx,common,scheduler}/...`。
- suggestion: href 改为 `../../../deep_gemm/include/deep_gemm/...`；裸路径同步。
- pass: 1

- id: L-008
- severity: P1
- category: stale
- file: notes/plan/06-resources.md
- evidence: 裸路径 `` `notes/arch/architecture.md` ``（约 L124、检查清单）
- issue: 非 Markdown 链但读者按字面找不到；同病见 `plan/README` 链接文本。
- suggestion: 改为 `notes/source_code/arch/architecture.md`。
- pass: 1
- see_also: I-003

- id: L-009
- severity: P1
- category: link
- file: notes/source_code/scaffolding/07b-sm100-hardware-constraints-sources.md
- evidence: `../../../../cuda_codes/auto_kernel/...`（多处）；`09a-cuTensorMapEncodeTiled.md` 同模式
- issue: 解析到不存在的 `deepseek_ai/cuda_codes/...`；材料实际在 `/home/cailun/codes/cuda_codes/...`（env-local）。
- suggestion: 改为经校验的相对深度，或统一 `file:///home/cailun/codes/cuda_codes/...` 并在文首注明「本机依赖」。
- pass: 1

- id: L-010
- severity: P2
- category: link
- file: notes/source_code/kernels/05a-sm90-fp8-gemm-principles.md
- evidence: `file:///home/cailun/codes/cuda_codes/.../hopper-tuning-guide`（exists=True）；`05c` 亦有 `file://`
- issue: 可打开但不可移植；与 L-009 相对链策略不一致。
- suggestion: 与 L-009 统一为「绝对 file:// + 文首说明」或「相对路径 + 存在性检查」。
- pass: 1

- id: L-011
- severity: P2
- category: link
- file: notes/plan/06-resources.md
- evidence: `https://github.com/NVIDIA/cutlass/tree/main/include/cute`；`https://docs.nvidia.com/cutlass/`
- issue: 抽检 HTTP 200，**当前有效**（记录以免重复劳动）。
- suggestion: 无需修改；后续若 404 再开票。
- pass: 1

- id: L-012
- severity: P1
- category: stale
- file: notes/blog/10.md
- evidence: 裸路径 `` `deep_gemm/include/deep_gemm/fp8_gemm.cuh` ``
- issue: 文件已不存在（拆为 `impls/sm90_fp8_gemm_*.cuh`）；同类旧路径亦见于 blog/2、7、15。
- suggestion: **不改 blog**；仅在 plan/source_code 引用处加警示（见 Q-006–Q-008）。
- pass: 1

- id: F-001
- severity: P2
- category: format
- file: notes/blog/{3,7,11,12,14,17,20,21,23}.md 等；亦见于 `kernels/05b`、`scaffolding/02`、`07a`
- evidence: `[&](uint32_t k_iter, ...)` / `[=](const int& block_m, ...)` 等被解析为 Markdown 链接
- issue: C++ lambda 捕获在未围栏代码中产生约 42 处伪断链，干扰链接扫描。
- suggestion: blog 侧不改；若修 `kernels/05b`、`scaffolding/02`、`07a` 等自有笔记，可用 fenced code 避免伪链。
- pass: 1

### Pass 2 — 索引与进度同步

- id: I-001
- severity: P0
- category: stale
- file: notes/plan/README.md
- evidence: 前置材料链到 `notes/arch/architecture.md`
- issue: 总入口断链（同 L-003）。
- suggestion: 见 L-003。
- pass: 2

- id: I-002
- severity: P0
- category: stale
- file: notes/plan/07-bitwise-alignment.md
- evidence: 相关文档链到旧 arch 路径
- issue: 同 L-004。
- suggestion: 见 L-004。
- pass: 2

- id: I-003
- severity: P0
- category: stale
- file: notes/plan/06-resources.md
- evidence: `` `notes/arch/architecture.md` ``
- issue: 同 L-008。
- suggestion: 见 L-008。
- pass: 2

- id: I-004
- severity: P0
- category: stale
- file: notes/plan/05-phase4-mega-moe.md
- evidence: blog/21 错链
- issue: 同 L-002。
- suggestion: 见 L-002。
- pass: 2

- id: I-005
- severity: P0
- category: stale
- file: notes/source_code/README.md
- evidence: `../../plan/` 整表
- issue: 同 L-005；阶段索引全部不可点。
- suggestion: 见 L-005。
- pass: 2

- id: I-006
- severity: P0
- category: stale
- file: notes/source_code/scaffolding/03-heuristics-runtime.md
- evidence: 系列表将 `02`/`04`/`05` 标为「待写」
- issue: 文件均已存在且 `scaffolding/README` 已收录 → 假「待写」。
- suggestion: 改为可点击相对链接，去掉「待写」。
- pass: 2
- see_also: Q-001

- id: I-007
- severity: P1
- category: stale
- file: notes/source_code/README.md
- evidence: `Phase 2+ kernel 精读（待补）`
- issue: `kernels/04`–`05c` 已有实质正文；「待补」易读成 Phase 2 仍无笔记。
- suggestion: 改为「04–05c 已写；06/07（grouped / 1D1D）待写」。
- pass: 2
- see_also: Q-016

- id: I-008
- severity: P1
- category: incomplete
- file: notes/plan/02-phase1-scaffolding.md
- evidence: §1.1 仅列 `csrc/...`；§1.2/§1.3 有导读链
- issue: §1.1 缺少指向 `source_code/scaffolding/01–07` 的反向链接，双向索引不对称。
- suggestion: §1.1 末链 `../source_code/scaffolding/README.md`。
- pass: 2

- id: I-009
- severity: P2
- category: incomplete
- file: notes/plan/03-phase2-fp8-sm90.md
- evidence: §2.2 源码导读仅链 `05-*.md`，无 05a/05b/05c
- issue: plan/08 与 kernels README 已强调 05a/b/c，§2.2 未回链。
- suggestion: 补上 05a/05b/05c 链接。
- pass: 2

**Pass 2 已核实无问题**

- `plan/README` 目录表 ↔ 10 个 plan 文件：一致
- `kernels` 06/07「待写」：文件确实不存在（真实缺口，非假「待写」）
- Phase 3/4 source_code「待写」：尚无导读目录，正确

### Pass 3 — 矛盾与术语

- id: C-001
- severity: P0
- category: contradiction
- file: notes/plan/03-phase2-fp8-sm90.md
- evidence: 「复用 1D2D kernel」；阅读表将 `sm90_k_grouped_*` 挂在 `sm90_fp8_gemm_1d2d.hpp`
- issue: 源码中 `sm90_k_grouped_fp8_gemm_1d1d` 在 `sm90_fp8_gemm_1d1d.hpp`；仅 m-grouped contiguous/masked 走 1D2D（`kernels/04` 已写明）。
- suggestion: 拆开：m-grouped→1D2D；k-grouped→1D1D；阅读文件改为 `1d1d.hpp`。
- pass: 3

- id: C-002
- severity: P1
- category: contradiction
- file: notes/plan/08-hopper-gemm-external-primer.md
- evidence: `warpgroup_reg_dealloc<48>` / `alloc<248>` 写作 DeepGEMM 对应
- issue: BF16（`sm90_bf16_gemm.cuh`）TMA=`48`；FP8 1D2D TMA=`40`（`sm90_fp8_gemm_1d2d.cuh` / `kernels/05b`）。未区分易误套到 FP8。
- suggestion: 标注「BF16 TMA=48；FP8 1D2D TMA=40；Math 随线程数」。
- pass: 3

- id: C-003
- severity: P1
- category: contradiction
- file: notes/plan/04-phase3-fp8-sm100.md
- evidence: 「SM100 default recipe (1,1,128)」；`plan/README` SM90 vs SM100 表同
- issue: `get_default_recipe`（`csrc/utils/layout.hpp`）：SM100+FP32 SF → `(1,128,128)`，仅 INT SF → `(1,1,128)`。`scaffolding/08` 已正确。
- suggestion: 按 SF dtype 分两行；同步改 `plan/README` 速查表。
- pass: 3

- id: T-001
- severity: P1
- category: terminology
- file: notes/plan/05-phase4-mega-moe.md
- evidence: `SymmBuffer` … `layout/sym_buffer.cuh`；`06-resources` 检查清单同
- issue: Python `SymmBuffer` vs CUDA `layout::SymBuffer` 未对照。
- suggestion: 首次出现写双名对照。
- pass: 3
- see_also: Q-017

- id: T-002
- severity: P1
- category: terminology
- file: notes/plan/03-phase2-fp8-sm90.md
- evidence: 三种格式 `contiguous` / `masked` / `k-grouped`
- issue: 未对照 `GemmType` 与「k-grouped≠1D2D」，命名像同一 Host/kernel 族。
- suggestion: 表增 GemmType 列；注明 k-grouped→`KGroupedContiguous`+1D1D。
- pass: 3
- see_also: C-001

**Pass 3 已核实无问题**

- Dispatch：`arch_major` + SF dtype + `gran_n` — plan / phase0/02 / kernels/04 / `gemm.hpp` 一致
- 1D1D vs 1D2D（SF 粒度、SM90 输出 BF16/FP32）— 除 C-001 的 k-grouped 归属外一致
- Major vs SF layout — primer + `kernels/02` 无冲突

### Pass 4 — 清晰度 / 空节 / 错别字

> 与 Pass 1–3 重叠的断链类条目保留简表，细节见 `L-*`/`I-*`。  
> **`blog/` 条目一律不改正文**；suggestion 仅约束 `plan/` / `source_code/` 引用侧（见文首约定）。

- id: Q-001
- severity: P0
- category: incomplete
- file: notes/source_code/scaffolding/03-heuristics-runtime.md
- evidence: 系列表「待写」
- issue: 假「待写」（同 I-006）。
- suggestion: 见 I-006。
- pass: 4

- id: Q-002
- severity: P1
- category: incomplete
- file: notes/source_code/kernels/README.md
- evidence: `| 06 | —（待写） |` / `| 07 | —（待写） |`
- issue: 真实内容缺口（文件不存在）；`plan/03` §2.3/§2.4 亦无源码导读链。
- suggestion: 标明「导读未写」并链 plan/03；或补 stub；同步 05* 系列表。
- pass: 4

- id: Q-003
- severity: P1
- category: incomplete
- file: notes/blog/19.md
- evidence: `### 2.3 get_best_config` 后文件结束
- issue: TOC 核心节为空，却被 plan 当作 Host/heuristics 入口。
- suggestion: **不改 blog**；在 plan/06、plan/02 引用处注明「外部原文该节为空，改读 `scaffolding/05-heuristics-common.md`」。
- pass: 4

- id: Q-004
- severity: P1
- category: stale
- file: notes/blog/1.md
- evidence: 「大约 300 行」；「GPU 还是 CPU」；FFMA 为现行卖点
- issue: 相对当前库严重误导（规模、无 CPU、FFMA post-opt 已移除）。
- suggestion: **不改 blog**；在 plan/source_code 引用处标注「外部原文、非当前权威」。
- pass: 4

- id: Q-005
- severity: P2
- category: clarity
- file: notes/blog/1.md
- evidence: 「氛围两个内容」；「编译成常亮」
- issue: 错别字（分为 / 常量）。
- suggestion: **不改 blog**（下载原文）；本条仅作阅读备注，改稿跳过。
- pass: 4

- id: Q-006
- severity: P1
- category: stale
- file: notes/blog/2.md
- evidence: 旧 API `m_grouped_gemm_fp8_*`；链 `jit_kernels/m_grouped_gemm.py`、`fp8_gemm.cuh`
- issue: 路径/API 过时；`plan/08`/`03` 仍当 grouped 参考。
- suggestion: **不改 blog**；仅在 plan 引用处加警示，指向现行 `csrc/apis` + `impls/sm90_*`。
- pass: 4

- id: Q-007
- severity: P1
- category: stale
- file: notes/blog/15.md
- evidence: 与 blog/2 同类旧路径
- issue: `plan/02`/`03`/`06` 引用作 JIT/grouped 入口，易带到已删路径。
- suggestion: **不改 blog**；同 Q-006，plan 侧指向 `scaffolding/14–17`。
- pass: 4

- id: Q-008
- severity: P1
- category: stale
- file: notes/blog/7.md
- evidence: `jit_kernels/gemm.py`；`fp8_gemm.cuh`
- issue: Phase 0 计划引用，布局已变。
- suggestion: **不改 blog**；在 `phase0/03-blog-supplement` 表内加「路径可能失效 / 外部原文」列。
- pass: 4

- id: Q-009
- severity: P2
- category: clarity
- file: notes/blog/6.md
- evidence: 「寄存器的目录」
- issue: 「目录」→「目的」；FFMA 对当前库亦过时。
- suggestion: **不改 blog**；若 plan 引用 blog/6，在引用侧注明 FFMA post-opt 已移除。
- pass: 4

- id: Q-010
- severity: P2
- category: clarity
- file: notes/blog/2.md
- evidence: `warp-specializad`；`overlaping`；「模版」
- issue: 拼写错误（blog/15 同步）。
- suggestion: **不改 blog**（下载原文）；本条仅作阅读备注，改稿跳过。
- pass: 4

- id: Q-011
- severity: P2
- category: clarity
- file: notes/plan/00-cutlass-cute-primer.md
- evidence: §5 最小知识集表 ↔ `06-resources` 几乎全文复制
- issue: 双源维护易漂移。
- suggestion: `06` 只保留链到 `00` §5（或反过来二选一）。
- pass: 4

- id: Q-012
- severity: P2
- category: clarity
- file: notes/plan/03-phase2-fp8-sm90.md
- evidence: `primer §4.5`；`02-phase1` 有 `§4.4`
- issue: primer §4 为编号列表无 `§4.4`/`§4.5` 标题锚点。
- suggestion: 加 HTML 锚点或改表述为「§4 第 N 条」。
- pass: 4

- id: Q-013
- severity: P1
- category: incomplete
- file: notes/plan/03-phase2-fp8-sm90.md
- evidence: §2.1/§2.2 有源码导读；§2.3/§2.4 无
- issue: 跳到 grouped/1D1D 时缺交叉链接。
- suggestion: 注明导读未成文，链 `kernels/README` + 裸源码任务。
- pass: 4

- id: Q-014
- severity: P0
- category: incomplete
- file: notes/plan/README.md
- evidence: 旧 arch 链
- issue: 同 L-003 / I-001。
- suggestion: 见 L-003。
- pass: 4

- id: Q-015
- severity: P0
- category: incomplete
- file: notes/plan/05-phase4-mega-moe.md
- evidence: blog/21 错链
- issue: 同 L-002。
- suggestion: 见 L-002。
- pass: 4

- id: Q-016
- severity: P2
- category: incomplete
- file: notes/source_code/README.md
- evidence: 「Phase 2+（待补）」与已有 05* 矛盾
- issue: 同 I-007。
- suggestion: 见 I-007。
- pass: 4

- id: Q-017
- severity: P2
- category: clarity
- file: notes/plan/05-phase4-mega-moe.md
- evidence: SymmBuffer / sym_buffer.cuh
- issue: 同 T-001。
- suggestion: 见 T-001。
- pass: 4

- id: Q-018
- severity: P2
- category: clarity
- file: notes/plan/08-hopper-gemm-external-primer.md
- evidence: Grouped 见 `notes/blog/2.md` 无过时警示
- issue: 外部导读把过时 blog 当现行材料（见 Q-006）。
- suggestion: **不改 blog**；在 `plan/08` 链后标「外部原文、可能过时」或改链 `plan/03` §2.3。
- pass: 4

---

## 附录：扫描方法

- Pass 1：Python 解析 `[text](href)`、裸路径 `` `(notes|deep_gemm|csrc|tests)/...` ``、Cursor fence `` ```L:L:path ``；对照仓库 `exists()`
- 原始扫描缓存（可选）：曾生成 `notes/_review_pass1_raw.json`，正式结论以本文件为准
- 外链：`plan/06-resources` 中 CUTLASS 两链抽检 200
- 权威裁定：源码 `layout.hpp` / `sm90_*_gemm*.cuh` / `sm90_fp8_gemm_1d1d.hpp`（k-grouped）
