# 训练框架学习大纲

面向训练框架（Megatron / FSDP / 自研并行栈）的专题地图。每一章是一个可单独成篇的学习单元，不是并行策略清单。

建议顺序见文末。平台调度（K8s 换节点等）不在本大纲内。

调研笔记放在 [`../work_notes/`](../work_notes/)：一篇工作一个目录，有论文、只有源码、或两者都有都可以。本文件只做地图和入口。

本地对照的训练框架（URL 取自各仓库 `origin`）：

| 项目 | 本地路径 | URL |
|------|----------|-----|
| Megatron-LM | `/home/cailun/codes/deep_learning/mlsys/megatron_codes/Megatron-LM` | https://github.com/NVIDIA/Megatron-LM |
| torchtitan | `/home/cailun/codes/deep_learning/mlsys/torchtitan` | https://github.com/pytorch/torchtitan |
| LoongForge | `/home/cailun/codes/deep_learning/mlsys/LoongForge` | https://github.com/baidu-baige/LoongForge |
| Primus | `/home/cailun/codes/deep_learning/mlsys/Primus` | https://github.com/AMD-AGI/Primus |
| Pith-Train | `/home/cailun/codes/deep_learning/mlsys/Pith-Train` | https://github.com/mlc-ai/Pith-Train |
| DeepSpeed | `/home/cailun/codes/deep_learning/mlsys/DeepSpeed` | https://github.com/microsoft/DeepSpeed |

---

## 1. 分布式训练

分布式训练往往要处理两个问题：
- 计算和通信的 overlap
- 负载均衡

### 1.1 数据并行

- 梯度 allreduce 的 DDP：分桶、重叠、和优化器的交接
- Distributed Optimizer：切优化器状态（及常见的梯度/参数分片），和「只切数据」的差别
- FSDP：参数分片、预取、和 ZeRO 各档的对应关系

### 1.2 Tensor 并行与序列并行

- 列切 / 行切、激活是否要 allgather 或 reducescatter
- 序列并行：和 TP 绑在一起时省什么激活、集体通信怎么改
- 和 LayerNorm、Dropout、loss 的衔接

### 1.3 流水并行

- 切层、micro-batch、气泡
- 调度：GPipe、1F1B、interleaved、zero-bubble、DualPipe 等（学到一种能画时间线即可）
- P2P 与和 DP/TP 的 mesh 关系

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：非对称 VPP（Dense / MoE / MTP 层数可以不同）；FWD-BWD 1F1B 和 all-to-all overlap。同一篇，主入口在 1.5。

### 1.4 上下文并行

- 沿序列切、每卡算局部 attention
- Ulysses、Ring、all-gather
- 针对 full-attention 和针对 Sparse Attention、Linear Attention 可能用到不同的方法。
- 和长序列、多模态视觉 token 的关系（细节放到第 2 章）
- 上下文计算如何影响 loss

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：长上下文下 CP vs TP、Hierarchical CP、变长 packing、Dynamic-CP。同一篇，主入口在 1.5。

### 1.5 专家并行

- 专家放置、token dispatch / combine
- capacity、负载均衡、和 DP/TP 的叠加
- 与其他并行策略（如流水并行）实现计算和通信 overlap
- 通信实现指向第 8 章专用库，本章先把策略讲清

已有笔记（每条一句话：解决什么 + 对着哪几节；细节在笔记里）：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：Megatron-Core 大规模 MoE 训练栈（Parallel Folding + 三堵墙）。标题写 MoE，正文也写 Attention 的 CP / Dynamic-CP，以及 dropless 下如何用 CUDA Graph。主对 1.5，也对着 1.3–1.4、3–8、11。

---

## 2. 多模态模型训练优化

独立成章：不是一种并行，而是数据与模型形态同时改写上面各章。

- 视觉 / 语音 token 变长，对 CP、packing、dataloader 的压力
- 多塔或编码器冻结时的计算图、显存、ckpt
- 图文对齐、样本过滤、和纯文本训练在吞吐上的差异

---

## 3. 低精度训练

- bf16：动态范围、和 fp32 master weight / 累加精度
- fp8：缩放、溢出、和 GEMM / 通信 dtype
- fp4：训练里能用到哪一层
- 和数值稳定性（第 13 章）交叉：scale、溢出、大值

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：选择性 FP8/FP4（保护 router 与 embedding，量化 Expert GEMM）；blockwise / MXFP8 / NVFP4。同一篇，主入口在 1.5。

---

## 4. 激活重计算

- 哪些激活丢掉、反向重算一遍
- 和流水、序列并行、checkpoint 粒度（层 / 块 / 选择性）
- 算力换显存的账：重算时间 vs 省下的激活

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：细粒度 / 选择性重计算（长上下文不重算整段 SDPA）。同一篇，主入口在 1.5。

---

## 5. Offload

- Offload 优化器：把哪些状态放到 CPU / NVMe，步进时怎么搬
- Offload 激活：和重计算的取舍（丢了重算 vs 卸到 CPU 再搬回）
- 参数 / 梯度 offload 若出现，并进 FSDP / Distributed Optimizer 一起看

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：分模块激活 offload 与优化器状态 CPU offload。同一篇，主入口在 1.5。

---

## 6. 高性能算子

- 融合算子：把相邻点算收进一条 kernel（LN+残差、CE 等）
- LLM自动生成算子
- 计算通信融合：同一 kernel 或同一流水里叠 collective
- 和编译优化、通信库的边界：手写融合 vs compile vs NCCL/NVSHMEM

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：Grouped GEMM、kernel 融合（含量化 / SwiGLU）。同一篇，主入口在 1.5。

---

## 7. 编译优化

- CUDA Graph：静态步、capture 条件、如何处理动态 shape
- `torch.compile`：图编译、和 Graph / 融合算子的叠用
- 和 dataloader、控制流、MoE 动态路由的冲突点

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：dropless 动态形状与 CUDA Graph（Partial / Full，设备端 kernel + ECHO + Paged Stashing）。同一篇，主入口在 1.5。

---

## 8. 通信库

### 8.1 通用

- NCCL：allreduce / reducescatter / allgather / alltoall / P2P，拓扑与超时
- NVSHMEM：对称内存、和 NCCL 适用场景的差别

### 8.2 专用

- DeepEP：MoE dispatch/combine 的高速路径
- MoonEP：同类专用 EP 通信（对照 DeepEP 看接口与拓扑假设）

策略在第 1.5 节，库实现在本章。

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：DeepEP / HybridEP dispatcher，以及和 NCCL all-to-all 的切换。同一篇，主入口在 1.5。

---

## 9. Profiling

- 先分清：算子慢、通信等、CPU 侧喂不饱、显存不够
- 工具：框架 timeline、nsys、ncu（由粗到细）
- 和后面各章闭环：没有归因，并行和算子优化无法验收

---

## 10. Dataloader 性能

- worker、prefetch、pin memory、host–device 拷贝
- 变长 / packing、多模态解码是否占 CPU
- 和步时间重叠：数据是否拖住 compute / comm

---

## 11. 容错

ckpt 的保存和加载算容错的一部分：死掉之后要能从合法状态再起来。超时在框架里一般按 hang 处理，不单列。换节点属平台，不写本章。

- ckpt 保存和加载：权重、优化器、RNG、dataloader 位点；异步写、分片格式。如何加速。
- watchdog：谁在计时、超时如何判死
- hang：集体通信卡住、死锁、和 watchdog 的关系
- 慢节点：还在跑但拖慢训练，和 hang 不是一类

已有笔记：
- [Megatron-Core MoE](../work_notes/moe/ep/mcore_moe.md)：分布式 ckpt，改 TP/PP/EP/DP 后自动 reshard。同一篇，主入口在 1.5。

---

## 12. 正确性：SDC 与内存踩踏

- 确定性计算
- SDC：算错了还继续跑（硬件、通信、静默坏值）
- 算子内存踩踏：越界、别名、异步未同步，表现为结果不一致或偶发错
- 和数值稳定性分开：本章是「不该错的比特错了」，第 13 章是「大值 / 溢出 / spike」

---

## 13. 训练数值稳定性
- 监控“内生”指标。
- 缓解「大值」：loss spike、grad-norm spike 的检测与压制
- 可能来自低精度（scale、溢出），也可能来自并行切分、路由、数据
- 和 ckpt 复现、确定性开关的关系（需要时再挂钩第 12 章）

---

## 14. 建议学习顺序

1. 第 1.1 节数据并行（含 FSDP / Distributed Optimizer）+ 第 8.1 节 NCCL
2. 第 9 章 Profiling，后面每学一块都用来验收
3. 第 1.2–1.3 节 TP/SP、PP
4. 第 4–5 章重计算与 offload（显存账）
5. 第 3 章低精度 + 第 13 章数值稳定性
6. 第 1.4–1.5 节 CP、EP + 第 8.2 节专用通信
7. 第 6 章高性能算子 + 第 10 章 dataloader
8. 第 7 章编译优化
9. 第 11–12 章容错与正确性
10. 第 2 章多模态（前面各章都有着落后再叠）
