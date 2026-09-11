> 论文：[BPIPE: Memory-Balanced Pipeline Parallelism for Training Large Language Models](../../../../../markdowns/papers/BPIPE-Memory-Balanced%20Pipeline%20Parallelism%20for%20Training%20Large%20Language%20Models.pdf_by_PaddleOCR-VL-1.6.md)

# 概述

BPIPE 解决 1F1B 流水并行里**靠前 stage 激活缓存远多于靠后 stage**的显存不均：前置卡 OOM、后置卡闲着，总显存够也跑不了更大 mb / 更少重算。做法是把 stage \(s\) 与 \(p-s-1\) 配成 evictor–acceptor，按 1F1B 时序把多余激活 evict 到对端、反向前再 load（Belady：扔最晚才用到的 microbatch），并用 pair-adjacent 把配对放进同一节点走 NVLink。基于 **Megatron-LM v3**；**论文未开源**。

加速不是「同一配置传激活更快」。异步传输相对计算大约 **+1.1%** 迭代时间（同步约 +11%）。快是因为 Megatron 因首段 OOM 跑不了的配置能跑：相对 Megatron **最快**配置约 **1.25×**，相对其 **最慢**配置约 **2.17×**。最好的点是 GPT-3 134B、52.06% MFU（Figure 7 / Appendix C Table 7，Megatron 标 OOM）。

后文复现见 [re_evaluating_bpipe.md](./re_evaluating_bpipe.md)：GPT-3 上能复现，Flash Attention 后收益几乎没了，LLaMA 65B 上 MFU 下降。K3 对照与 Megatron 可行性见 [pp_activation_remote_balance.md](./pp_activation_remote_balance.md)。Activation manager 方案见 [activation_manager_plan.md](./activation_manager_plan.md)。

---

## 问题和动机

1F1B 为了填满流水，靠前 stage 在 warmup 要多做几个 forward，激活一直留到对应 backward。\(p\) 路时 stage \(s\) 最多存 \(\mu(s)=\min(p-s,m)\) 个 microbatch；实用上 \(m\gg p\)，所以 \(\mu(s)=p-s\)。第一段存 \(p\) 份，最后一段存 1 份。

论文 Fig. 3：GPT-3 **13B**、8-way PP、mb=1、**无重算**，首尾相差 **37 GiB**（不是「凡 8 路都差 37」）。后段空着的显存加不进 mb，因为第一段先爆。

现有退路：后段多层（算力不齐，气泡变大）；Chimera 每卡两段（参数翻倍）。BPIPE 声称自己是第一条「只搬激活、不改计算切分」的路。

---

## 假设

- 层重复、各段层数相同，则参数+优化器 \(W_0\)、每 microbatch 激活 \(A_0\) 都是常数，显存差只来自 \(\mu(s)\)。embedding / lm-head 不齐没有单独建模。
- \(m\gg p\)，用满 1F1B 稳态。
- evict/load 走独立 CUDA stream，能和 F/B 重叠；单次传输短于一次 forward（附录 B 按此反推带宽）。
- 机内 NVLink；跨机至少 HDR IB。TP = 单机 GPU 数时激活会走跨机。
- 只在 \(p\geq 4\) 时需要传；最内一对已经满足 \(\mu_{\mathrm{opt}}\)，不传。

---

## 解决方案概述

**核心洞察**：一对 evictor–acceptor 的 \(\mu\) 之和是 \(p+1\)，再加稳态「先 forward 再 load」多出来的 1，共 \(p+2\)。目标是所有 stage \(\mu(s)\leq\mu_{\mathrm{opt}}=\lceil(p+2)/2\rceil\)。高的往低的扔，后段空闲显存变成前段的外置缓存。

4-way 示意（只有外对要传）：

```text
stage     0        1        2        3
μ(s)      4        3        2        1
角色    evictor   （已满足 μ_opt，不传）   acceptor
配对    <-------------- 0 ↔ 3 -------------->
μ_opt = ⌈(4+2)/2⌉ = 3
```

三块：

1. **激活均衡**  
   配对 \(s\) 与 \(p-s-1\)。evictor 最多扔 \((p-s)-\mu_{\mathrm{opt}}+1\) 份。只处理 \(s\leq\lfloor(p-4)/2\rfloor\) 的 evictor。

2. **传输调度（Algorithm 1，不是 Optimal Transport）**  
   离线扫一遍 1F1B 时间线 \(C\)，写出和计算交错的 evict/load。Fig. 4 走一遍：
   - **warmup**：\(\mu\) 要顶到 \(\mu_{\mathrm{opt}}\)，evict **刚存下来的**那个 mb（\(C_{i-1}\)）。
   - **steady**：下一步 backward 要用的 mb 若已被扔，先在 \(i-1\) load；若 \(i-1\) 本身是 forward，\(\mu\) 会超，再在 \(i-2\) evict **更晚才用到的** \(C_{i-3}\)（Belady）。
   - **cooldown**：没有并列的 forward，只 load，不再 evict。  
   交错 1F1B（附录 A）：\(\mu_{\mathrm{opt}}=pv+1\)（\(v\) 为每 rank 的 VPP chunk 数）。主实验仍是普通 1F1B。

3. **Pair-adjacent 放置**  
   配对放同一节点走 NVLink。层序上相邻的 stage 可能被拆到跨机，但配对之间搬的字节比相邻 stage 的 P2P 大，论文认为划得来。和其他并行的优先级：**先保证 TP 在机内，再摆 PP 配对，DP 最后**。TP=8、单机 8 卡时激活走 IB；Table 6 里有的点 BPIPE 还不赚（96B mb=1：36.18 → 35.80）。

实现：独立 stream 做 evict/load；激活缓冲自己管，避免碎片。评测 6 节点 × 8×A100 80GB + HDR IB。Fig. 8（134B、(4)-mb2）：不均衡时差 **>25 GiB**（首段其实 OOM，图里只给 stage 0/11 开均衡来估），BPIPE 压到约 **10 GiB**。

---

## 局限性与可能的改进

**原文里的限制 / 评测缺口：**

- **带宽**：无重算时理论带宽可到约 100 GB/s，基本只能 NVLink。TP 铺满单机时走 IB，要靠重算或「steady 里 evict+load 摊到 B+F 两段时间」才能扛。
- **调度面**：Algorithm 1 按 1F1B（及附录里的交错 1F1B）写。Token-level、Chimera 没做。
- **pair-adjacent 的代价**：连续层可能跨节点，多一层 P2P。
- **只评了 GPT-3**。论文写「只要用 PP 就能用」，没有 encoder / 多模态实验。
- **没开源**；64-way（万亿 GPT 常用）没有实测。Algorithm 1 是 \(O(|C|)\) 离线扫描，原文没有说「64 路调度算不过来」。
- acceptor 持有对端激活是设计（一对合计 \(p+2\)），不是额外税；小卡上只是把空闲显存用满，收益变薄。

**后来工作指出的（不是 BPIPE 自己承认的）：**

- [Re-evaluating BPipe](./re_evaluating_bpipe.md)：GPT-3 96B 能复现；**Flash Attention 后收益几乎消失**；**LLaMA 65B 上 MFU 46.0% → 42.7%**。激活体积、融合算子变了之后，「后段有空、前段能搬」这笔账会翻。

**原文已提到、可顺着做的：**

- 自动搜 TP/PP/DP、mb、重算范围时，把 BPIPE 改过的显存模型加进搜索空间（§5）。
- CPU offload 他们因 PCIe 否定，不当成和机内 evict 同类。

**笔记后补、原文没写的：**

- 激活量化再传，降带宽。
- 放置在「配对同节点」和「连续层同节点」之间做权衡，而不是写死 pair-adjacent。
- 把同一套 evict/load 接到 Chimera / zero-bubble。
- 和 ZeRO/FSDP 的显存账一起算（联合调度原文没有）。
