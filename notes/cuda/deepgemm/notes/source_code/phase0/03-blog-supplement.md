# Day 0.3 — 博客补充（可选）

> 对应 [01-phase0-global.md §Day 0.3](../../plan/01-phase0-global.md#day-03--博客补充可选1h)  
> **预计**：1h（可选）

`notes/blog/` 为**网上下载的外部原文归档（不改正文）**，与当前源码常有版本差；读的时候以仓库代码为准，博客用来建立直觉。

---

## 1. 阅读清单

| 文件 | 主题 | 本阶段收获 | 备注 |
|------|------|------------|------|
| [notes/blog/6.md](../../blog/6.md) | 初探 DeepGEMM、`DG_JIT_DEBUG` | 跑通一次 GEMM，观察 JIT 缓存与性能数字 | 外部原文；FFMA post-opt 已移除 |
| [notes/blog/7.md](../../blog/7.md) | 源码结构、persistent warp-specialization | 理解 kernel 侧「分工」概念（Phase 2 再精读） | 外部原文；旧 `jit_kernels/` / `fp8_gemm.cuh` 路径可能失效 |

---

## 2. `notes/blog/6.md` — 初探与 JIT 调试

### 2.1 建议动手

```bash
export DG_JIT_DEBUG=1
export DG_JIT_CACHE_DIR=/tmp/deep_gemm_cache   # 可选：固定缓存目录
python -m pytest tests/test_fp8_fp4.py -k "normal" -v --tb=no -q
ls /tmp/deep_gemm_cache/cache/   # 或 ~/.deep_gemm/cache/
```

`DG_JIT_DEBUG=1` 时 JIT 会打印：

- 生成的 `.cu` / `.cubin` 路径
- 编译命令与耗时
- 部分 TMA descriptor 信息（视 kernel 而定）

这与 Phase 1 §1.3（[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md#13-jit-编译流程day-3-34h)）直接衔接。

### 2.2 读博客时关注什么

| 博客内容 | 源码对照 |
|----------|----------|
| H20 vs H100 性能表 | `tests/test_fp8_fp4.py` / heuristics 按 SM 数选 tile（旧文或写 `test_core.py`，仓库已无此文件） |
| 「共享内存按 H100 规格写」 | 部分仍成立，但 SM100 路径已大幅扩展；勿当成唯一架构 |
| 环境变量 `DG_JIT_DEBUG` | `csrc/jit/compiler.hpp` |

### 2.3 不必深究

- 具体 TFLOPS 数字（随版本与 CUDA 变化）
- 早期仅 SM90 时代的目录结构描述

---

## 3. `notes/blog/7.md` — 源码结构与 warp 分工

### 3.1 核心概念（先记名词，Phase 2 验证）

博客描述的 SM90 FP8 1D2D kernel 典型分工：

```text
一个 thread block（persistent）
├─ Math warp groups（约 0–255）   → WGMMA Tensor Core 计算
└─ TMA warp group（约 256–383）  → 全局内存 → 共享内存搬运

重叠目标：
  - TMA 加载 与 WGMMA 计算
  - scale 读取 与 accum 写回
```

这在 DeepGEMM 里叫 **persistent warp-specialization**；具体 warp 编号与角色以 `sm90_fp8_gemm_1d2d.cuh` 为准（Phase 2 精读）。

### 3.2 与 Phase 0 的关联

| 博客章节 | Phase 0 已学 | 后续阶段 |
|----------|-------------|----------|
| Host 端 block 选型 | heuristics 输出 `GemmConfig` | Phase 1 [05-heuristics-common.md](../scaffolding/05-heuristics-common.md) |
| `transform_sf` | Day 0.2 dispatch 前一步 | Phase 1 §1.2 scaffolding `08`–`13` |
| `wgmma` 算子 | 仅知存在 | Phase 2 `03-phase2-fp8-sm90.md` |
| swizzled block 排布 | 仅知存在 | Phase 2 scheduler 章节 |

### 3.3 版本差异提醒

- 博客写于 SM90 为主时期；当前仓库已含 **SM100 UMMA + TMEM + Mega MoE**。
- 博客中的文件路径/函数名可能与现版略有出入；以 `csrc/` 与 `deep_gemm/include/` 为准。

---

## 4. 自检（可选）

- [ ] 用 `DG_JIT_DEBUG=1` 跑通至少一次 FP8 测试，能在缓存目录找到 `.cu`
- [ ] 能用自己的话说明 persistent kernel 与 warp-specialization 的含义
- [ ] 知道博客中的 WGMMA 分工对应 Phase 2 阅读目标，而非 Phase 0 必须掌握

---

## 5. Phase 0 完结

完成 Day 0.1–0.3 后：

1. 回顾 [README.md](./README.md) 阶段完成标准 checklist
2. 进入 [Phase 1 脚手架](../scaffolding/README.md)
