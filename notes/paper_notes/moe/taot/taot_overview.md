# TAOT 概述

> 论文：[TAOT: Topology-Aware Optimal Transport for Dynamic Expert Replica Placement in MoE Training](../../../../markdowns/papers/TAOT_Topology-Aware_Optimal_Transport_for_Dynamic_Expert_Replica_Placement_in_MoE_Training_arxiv_2608.03676.md)  
> arXiv：[2608.03676](https://arxiv.org/abs/2608.03676)  
> 作者：Lingyun Zhang, Henghua Zhang†, Shilei Gu, Kai Mo, Shuai Han, Shiyong Li, Yanpeng Wang, Dou Shen†（Baidu, Aug 2026）
> 源码：https://github.com/baidu-baige/Loong-Megatron/pull/7

## 一句话

TAOT 解决 MoE 专家并行训练里的「热 expert 复制放哪」：在削峰（负载均衡）之外，把机内 NVLink / 跨机 IB 的通信代价写进目标，用熵正则最优传输 + 整数匹配 + token 拍卖生成可执行的 guest-expert 放置方案，并把 guest 权重传输与 home expert 计算重叠。

## 它解决什么问题

EP 下 expert 分散在不同 rank，router 决定后做 A2A dispatch。micro-batch 级 token 分布往往严重倾斜，最慢 rank（持有热 expert）拖垮同步迭代。

两条常见缓解路径：

1. 算法层：辅助 balance loss、capacity、expert-choice 等——改善长期统计，难保证每个 micro-batch 的瞬时均衡。
2. 系统层：不改路由语义，用热 expert 复制 / 权重迁移 / 策略切换等重排计算位置——会引入副本权重搬运、优化器状态迁移等新开销。

本文聚焦系统层 guest-expert（冷 rank 上的临时副本）：已有方法多只优化「负载最均衡」，把 spare capacity 当成同质资源，忽略机内与跨机带宽差。结果是：平衡指标差不多时，跨机搬权重的通信可能吃掉削峰收益。

核心主张：replica 规划应同时优化削峰能力与拓扑相关的搬权通信代价。

## 已有工作的不足

按论文 Related Work 的脉络，缺口大致分三层：

1. 算法层路由均衡（aux loss、capacity、expert-choice、动态 bias 等）  
   主要压长期热点与训练稳定性，不直接对准「某个 micro-batch 上各 EP rank 瞬时负载是否齐」。辅助损失过强会伤语义路由；capacity / expert-choice 可能丢 token；即便 aux-loss-free，也难保证每步设备级执行时间均衡。

2. 系统层动态均衡里，和 guest 副本最相关的几条线  
   - Megatron ECHO：按溢出量快速匹配副本，目标几乎只有削峰，不建模机内/跨机搬权代价。  
   - LLEP：贪心把过载 token（及权重）迁到当前最闲 rank，同样不以拓扑通信为目标；同等平衡质量下跨机通信往往偏高。  
   - FasterMoE / SmartMoE / EfficientMoE 等：侧重动态 shadowing、并行策略切换、冷热 capacity，问题设定不同，都没有把「多机 EP 下 guest 副本的拓扑感知放置」当作核心目标。  
   - SYMI 等：更多缓解优化器状态迁移，而非副本放哪。

3. 依赖特定通信范式或硬拓扑约束的方案  
   - FEPLB：靠 Hopper NVLink Copy Engine 做几乎不占 SM 的机内搬运，均衡范围锁在单机内。  
     - 论文：Qi, Liu, and Zhao (2026)，[arXiv:2604.19654](https://arxiv.org/abs/2604.19654)（[HTML](https://arxiv.org/html/2604.19654)）  
     - 代码：论文未给出公开仓库（检索未见官方 repo；勿与 DeepSeek [EPLB](https://github.com/deepseek-ai/EPLB) 混淆）  
   - LAER-MoE：在固定的参数/梯度通信范式（FSEP：expert 全分片 + All-to-All 按需恢复）下规划 re-layout，不面向标准多机 EP guest-replica。  
     - 论文：Liu et al.，ASPLOS ’26；[arXiv:2602.11686](https://arxiv.org/abs/2602.11686)，ACM [10.1145/3779212.3790180](https://doi.org/10.1145/3779212.3790180)  
     - 代码：[PKU-DAIR/Hetu-Galvatron `laer-moe` 分支](https://github.com/PKU-DAIR/Hetu-Galvatron/tree/laer-moe)  
   - DeepSeek LPLB（最接近）：把 token→spare 建成 LP，并用 Cube / Torus 等预定义图限制通信邻接。EP 变大或热点与邻接错位时，近邻 spare 先耗尽，远处空闲 rank 又被图卡住，可行域收缩；通信量几乎被拓扑规模钉死。硬邻接不如「连续代价 + 软偏好」灵活。  
     - 出处：DeepSeek-AI (2025)，TAOT 参考文献只给了 GitHub（无独立 arXiv 条目）  
     - 代码：[deepseek-ai/LPLB](https://github.com/deepseek-ai/LPLB)（early-stage LP balancer；与启发式 [EPLB](https://github.com/deepseek-ai/EPLB) 是不同仓库）

同节其它常对照工作（便于一起读代码）：

| 工作 | 论文 / 出处 | 代码 |
|------|-------------|------|
| Megatron ECHO | NVIDIA Megatron-LM Team (2025)，[PR #2368](https://github.com/NVIDIA/Megatron-LM/pull/2368) | 同上 PR / Megatron-LM（elastic cloning） |
| LLEP | Nguyen et al.，ICML 2026，[arXiv:2601.17111](https://arxiv.org/abs/2601.17111) | [SalesforceAIResearch/LeastLoadedEP](https://github.com/SalesforceAIResearch/LeastLoadedEP) |
| FasterMoE | He et al.，PPoPP 2022 | 论文页 / 社区实现分散，TAOT bib 未给官方 repo |
| SmartMoE | Zhai et al.，USENIX ATC 2023 | 同上 |

总括：已有工作覆盖了策略切换、capacity 预测、expert 复制与重布局等，但几乎没有在目标函数里同时显式建模削峰收益与 expert 搬权（拓扑相关）代价——这正是 TAOT 要补的缺口。

## 方法概要

### 问题形式化

- \(R\) 个 EP rank，\(E\) 个 expert；expert \(e\) 的 home rank 为 \(r_e\)。
- rank \(r\) 的计算负载 \(\ell_r\)，全局均值 \(\bar{\ell}\)；不平衡度
  \[
  \rho=\frac{\max_r \ell_r-\bar{\ell}}{\bar{\ell}}.
  \]
- 每个 rank 预留 \(K\) 个 spare slot，用于托管从热 rank 拷来的 guest expert。
- 目标（示意）：最小化残差不平衡 \(\rho(\mathbf{z})\) + \(\mu \times\) 加权副本通信代价；通信代价矩阵 \(W\)：机内为 1，跨机为 \(\lambda\)（实验取 \(\lambda=3\)）。

### 三阶段规划

直接联合求解困难，拆成三阶段：

| 阶段 | 粒度 | 做法 |
|------|------|------|
| Phase 1 | rank 级 | 以 excess 为供给、spare 为需求，在拓扑代价 \(W\) 下做熵正则 OT；Sinkhorn–Knopp（GEMV）求 soft flow hint \(T_{\mathrm{er}}\)，形成「优先机内、必要时跨机」的软偏好 |
| Phase 2 | expert 级 | 按 spill / spare / 拓扑偏好 \(B\) / OT hint 打分；冷 rank 视角 column-first 迭代匹配，得到整数副本放置（每冷 rank ≤ \(K\) 个副本） |
| Phase 3 | token 级 | Lagrange 拍卖：用价格 \(p_r\) 把各源 rank 的 token 分到 spare slot，满足计划量与容量约束，并嵌入拓扑偏好 |

打分优先级（Phase 2）：主项为平衡增益 \(\min(\mathrm{spill}_e,\mathrm{spare}_r)\)，次项拓扑偏好，OT hint 作第三级（平局时全局参考）。

### 系统执行

- Router 之后收集各 rank 负载 → TAOT planner → 副本计划。
- Forward：guest 权重传输与同 rank 上 home expert GEMM 重叠。
- Backward：guest 上产生的权重梯度经 reverse A2A 回 home 再累积（路由目标 expert 语义不变）。

## 开源对应（LoongForge / Loong-Megatron）

论文实现已随百度 LoongForge 开源：训练框架是 [LoongForge](https://github.com/baidu-baige/LoongForge)，TAOT 算法与 EP 执行路径在子模块 [Loong-Megatron](https://github.com/baidu-baige/Loong-Megatron)（`.gitmodules` 跟踪 `loong-main/core_v0.15.0`）。合入 PR：[Loong-Megatron#7](https://github.com/baidu-baige/Loong-Megatron/pull/7)。代码里把 guest expert 称作 **echo expert** / Elastic Cloning（命名沿自 Megatron ECHO 路线）。

论文概念 → 代码入口：

| 论文 | 开源 |
|------|------|
| guest / spare slot | `moe_num_echo_experts`；每 EP rank 的 spare 数 = 该值 / EP size |
| TAOT 三阶段规划（Sinkhorn OT + 整数匹配） | `--moe-echo-algorithm sinkhorn`（默认）；核心在 `megatron/core/transformer/moe/offloading_planner.py`（`gen_assignment_sinkhorn` / `gen_offloading_plan`） |
| 贪心对照（非 TAOT） | `--moe-echo-algorithm greedy` |
| guest 权重传输 ∥ home GEMM | `--moe-echo-expert-dispatch-overlap` |
| MoE 层前向 / dispatcher | `moe_layer.py`、`token_dispatcher.py`；配置项在 `transformer_config.py`（`moe_enable_echo` 等） |

启用示例：

```bash
--moe-enable-echo
--moe-num-echo-experts <N>          # 全局 echo slot 总数，需能被 EP size 整除
--moe-echo-algorithm sinkhorn       # 对应论文 TAOT；greedy 为对照
--moe-echo-expert-dispatch-overlap  # 对应论文通信–计算重叠
```

说明：LoongForge 本体主要是上层训练编排；本地若 `third_party/Loong-Megatron` 为空，需 `git submodule update --init` 后才能看到上述文件。README 里 “MoE Expert Load Balancing / cite TAOT” 指的就是这条路径。

## 与相近工作的差别

| 路线 | 代表 | 相对 TAOT |
|------|------|-----------|
| 只按溢出量匹配副本 | Megatron ECHO | 缺连续拓扑代价 |
| 贪心迁到最闲 rank | LLEP | 同平衡目标下跨机通信往往更高 |
| 固定图约束（Cube/Torus）上的 LP | DeepSeek LPLB | 硬邻接在 EP 变大或热点错位时可行域收缩；通信量几乎由拓扑规模钉死 |
| 仅机内 / 特殊通信范式 | FEPLB、LAER-MoE | TAOT 面向标准多机 EP |

TAOT 用连续代价矩阵 + soft 偏好，而不是硬邻接图。

## 实验结论（文中数字）

设定：4×8 A800；端到端 Qwen3-30B-A3B、Pile-test；对比 Megatron-LM / ECHO / LPLB / LLEP；加权通信代价机内:跨机 = 1:3。

| 维度 | 结果 |
|------|------|
| 端到端 | F+B 155.4 ms → 108.8 ms，相对 Megatron-LM 约 +42.82%（约 1.43×）；lm loss 相对误差约 0.3‰ 量级 |
| 平衡 vs 通信 | EP=16：平衡接近最优，通信最低（相对 LPLB 固定代价可低约 53%）；EP=32：平衡与通信均领先或并列，加权代价相对 LPLB 最高可低约 74% |
| 可扩展性 | EP 增大、初始不平衡增大时加速比上升（文中最高约 1.79× / 1.75×） |
| Guest slot | 增益在 4 附近见顶；综合显存与性能，实验倾向每 rank 2 个 slot |
| 规划开销 | 在线规划 < 1% forward 时间 |
| 消融（EP=32，初始不平衡 70%） | 仅开 Phase 2：跨机传输与加权代价明显下降；再开 Phase 1：不平衡进一步降到约 1.48%，通信亦略降——两阶段互补 |

文中强调：端到端里通信:计算约 1:7，故「多 1 pp 平衡」若换来约 7% 通信下降，端到端可能更划算——因此分开报平衡质量与通信代价，而不是合成单一分数。

## 结构速览

```text
Router → 统计 ℓ_r / excess / spare
      → Phase1 Sinkhorn OT (soft topology flow)
      → Phase2 column-first integer replica match
      → Phase3 Lagrange auction token → spare slots
      → Forward: guest weight xfer ∥ home GEMM
      → Backward: guest wgrad → home (reverse A2A)
```

## 阅读地图

1. 本地全文与图：`markdowns/papers/TAOT_..._2608.03676.md`、`imgs/taot_2608.03676/`
2. 形式化与三阶段：正文 §Method；细节见 Appendix A
3. 与 LPLB / ECHO / LLEP 的对比叙事：§Balance Quality and Communication Cost
4. 环境与超参：Appendix B
5. 开源实现：Loong-Megatron `offloading_planner.py`（`sinkhorn`）+ `--moe-enable-echo` 相关 flag；见上文「开源对应」
