# 概述

论文原文：[Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs](../../../markdowns/papers/Delta-Matching-Closing%20the%20Final%20Gap%20of%20Native%208-bit%20Training%20for%20LLMs.pdf_by_PaddleOCR-VL-1.6.md)

Delta-Matching 让注意力核心的 7 个矩阵乘法（前向 2 个、反向 5 个）使用 FP8 操作数。这里的 FP8 指这些 GEMM 操作数；softmax、归一化、嵌入和优化器状态并不因此全部变成 FP8。它针对的是 FlashAttention 式前向保存输出捷径在低精度下破坏 softmax 梯度零行和的 stale delta。反向传播用归一化的 FP32 概率 $P$ 和 FP8 反向乘积得到的 $\widehat{dP}$ 计算匹配修正项 $\delta_i=\sum_j P_{ij}\widehat{dP}_{ij}$，再计算 $dS_{ij}=P_{ij}(\widehat{dP}_{ij}-\delta_i)$。在论文给出的数值假设下，这使 $dS$ 在再次量化成 FP8 之前满足零行和；量化之后仍有残差。在所测设置上，训练损失和总体下游表现与 BF16/FP32 参考相当，但差距随规模和架构变化，不能概括成所有模型都会发散。head dimension 128 的计时口径下，Delta-Matching 比 FA3 BF16 快，但比 cuDNN BF16 慢。[Performance Limits](https://www.alphaxiv.org/abs/2609.37852?page=26) 论文作者表示将开源实现、训练好的模型和数据配方（“We will release our implementation, trained models, data recipes”），当前预印本尚未给出公开代码仓库链接。

### 问题和动机
* **所解决的问题**：在原生 FP8 大语言模型预训练与上下文扩展中，注意力核心（Attention Core）的反向传播梯度计算存在数值不一致性。现有低精度训练系统（如 [DeepSeek-V3](https://www.alphaxiv.org/abs/2412.19437) 等）通常将线性层（FFN、Q/K/V 投影）量化为 FP8，但保留更高精度的注意力核心。在 FP8 注意力核心中直接套用保存输出捷径时，影响随规模和架构而异：569M 的 stale-delta 损失差距较小；1.67B 和 5.29B 出现更明显的损失及下游退化。纯 GQA 和 Mamba-2/GQA 还可以在损失差距较小时就出现注意力层增益失真，所以不能把一种结果说成所有模型都会发散。[Scale Results](https://www.alphaxiv.org/abs/2609.37852?page=9)[Gain Corruption](https://www.alphaxiv.org/abs/2609.37852?page=42)
* **为什么重要**：
  1. Hopper H100 的 FP8 峰值 Tensor Core 吞吐大约是 BF16 的 2 倍（1,979 对 989 TFLOPS）。这些数字是峰值算力，不是测得的显存压缩。注意力核心是 $O(N^2)$ 计算，现有系统仍常把它留在更高精度，因此它成为把相关 GEMM 做成原生 8 位的剩余障碍。
  2. 从 569M 到 1.67B、5.29B，以及更长上下文时，stale delta 的损失差距会更早、更明显地出现。小模型或短程评估可能看不出这种累积。

### 假设
1. **数值不一致性假设**：在精确算术下，Softmax 反向传播梯度满足行和为零的位移不变性（Zero-Row-Sum Invariant，即 $\sum_j dS_{ij} = 0$）。精确算术里的保存输出修正是 $\delta_i=\langle dO_i,O_i\rangle$。朴素 FP8 改用 $\delta_i^{\text{stale}}=\langle dO_i,\widehat{O}_i\rangle$，其中 $\widehat{O}=\widehat{P}\widehat{V}$。前向概率量化和反向输出梯度 $dO$ 与 $\widehat{dO}$ 的量化不匹配，都会使这个修正项偏离 $\sum_j P_{ij}\widehat{dP}_{ij}$，从而破坏零行和。
2. **误差累积假设**：即使各行残差在总体上接近抵消，它们在通道内也不必抵消。孤立地看，残差项 $\varepsilon_i P_{ij}$ 在 $\varepsilon_i<0$ 时把注意力行推向变尖，在 $\varepsilon_i>0$ 时推向变平。这种压力会随优化步累积。原文说的是少数通道最终占据 $\sum_c(g_{q,c}g_{k,c})^2$ 的 99% 以上，其中 $g_{q,c}$、$g_{k,c}$ 是 query 和 key 的 RMSNorm 增益，不是 99% 的权重。这可能放大被选中的 logit、促使 softmax 饱和，把注意力集中到少数 key，但不是训练发散。

### 解决方案概述
* **核心方法（Delta-Matching）**： Delta-Matching 不再使用 $\delta_i^{\text{stale}} = \langle dO_i, \widehat{O}_i \rangle$。它用归一化的 FP32 概率 $P$ 和 FP8 反向乘积 $\widehat{dP}_{ij}=(\widehat{dO}\widehat{V}^\top)_{ij}$ 计算
  $$\delta_i^{\text{matched}} = \sum_j P_{ij} \widehat{dP}_{ij},$$
  再得到 $dS_{ij}=P_{ij}(\widehat{dP}_{ij}-\delta_i^{\text{matched}})$。在论文的数值假设下，这使 $dS$ 在再次量化成 FP8 **之前**满足零行和；量化之后仍有残差。实测残差中位数在转换前约为 $1.4\times10^{-7}$ 至 $7.1\times10^{-7}$，转换后约为 $2.7\times10^{-3}$ 至 $3.4\times10^{-3}$，但仍比 stale-delta 路径小约 $5.3$ 至 $6.3$ 倍。[Invariant Residuals](https://www.alphaxiv.org/abs/2609.37852?page=5)
* **关键洞察**：
  1. **前反向双重不匹配的根源剖析**：残差由“概率量化误差”和“梯度量化误差”两部分叠加而成。只让 $dO$ 精度一致，会去掉梯度量化项，概率量化不匹配仍在。验证交叉熵从 stale delta 的 1.8970 降到 1.4667，接近 BF16/FP32 的 1.4178，但仍有差距；Delta-Matching 为 1.4162。这支持概率量化不匹配仍有影响，但不是只统一 $dO$ 之后仍显著崩溃。[Comparison](https://www.alphaxiv.org/abs/2609.37852?page=6)
  2. **注意力计算闭环内的内在自洽**：修正项不必等于量化后的前向输出内积。对固定的归一化 $P$ 和 $\widehat{dP}$，只要 $\delta_i=\sum_j P_{ij}\widehat{dP}_{ij}$，行和在 $dS$ 再量化之前就为零。这抑制的是 stale delta 那种通道增益放大，不是消除全部 FP8 操作数误差。

### 局限性与可能的改进
* **局限性**：
  1. **重算引入访存与延迟开销**：修正项使用单独的 pass，需要未量化概率和反向乘积，而不是只读保存的前向输出。head dimension 128 的内核计时里，Delta-Matching 比 FA3 BF16 快，但比 cuDNN BF16 慢。该口径排除了他们自己的输入量化和 autograd 包装开销，基线则包含包装开销。[Performance Limits](https://www.alphaxiv.org/abs/2609.37852?page=26)
  2. **工程实现缺乏深层融合与端到端协同**：目前的实现使用独立 pass 恢复梯度修正项，未与输入量化/反量化、Autograd 包装层及上下文并行（Context Parallel）的 FP8 激活通信做深度算子融合（Fused Kernel）。
  3. **模型规模与优化器验证边界有限**：基座预训练最大到 5.29B 参数、30B token，还不能说明更大尺度或更长训练上 stale delta 会怎样。实验主要用 AdamW。另有一组 28,610 步、单一配置和初始化的 [Muon](https://www.alphaxiv.org/abs/2502.16982) 实验：二维隐藏权重用 Muon，QK 增益和其他参数仍用 AdamW。更广的 Muon 覆盖和其他优化器配方还没测。
  4. **不消除普通 FP8 操作数误差**：保证的是所述假设下、$dS$ 再量化之前的零行和，外加 FP32 舍入。它不消除普通 FP8 操作数误差，也不保证任意模型和训练配方都收敛到 BF16。把同一机制迁到 FP4/NVFP4 是笔记里的延伸，不是论文给出的定理。
* **可能的改进方向**：
  1. **底层算子深度融合与流水线编排**：设计专门的 FlashAttention 风格反向流水线，将 $\delta_i^{\text{matched}}$ 的累加规约与反向矩阵乘（$\widehat{dO}\widehat{V}^\top$ 和 $dSK$）在 SRAM 内流水重合，减少 DRAM 读写与中间寄存器占用。
  2. **向 NVFP4/MXFP4 扩展与自适应缩放**：结合分块微缩放格式（Microscaling Formats，如 MXFP8/NVFP4），将 Delta-Matching 的零和不变性修正机制迁移到更低比特的 4 位权重与注意力训练中。
  3. **超长上下文分布式原生优化**：论文提到的方向是用 FP8 交换注意力激活，以降低上下文并行的通信成本，并把重算与其他反向计算重叠。把行和累加做成跨 GPU 的低位异步 All-Reduce 是笔记里的进一步设想。

# softmax对前向与反向计算之间的数值不一致比较敏感

关键点是：softmax 反向传播要做一次**精确的加权抵消**，而低精度下前向和反向各自的量化误差可能让用于抵消的两部分对不上。

对一行注意力分数 $S_i$，令 $P_i=\operatorname{softmax}(S_i)$，令 $dP_i$ 表示损失对概率的梯度。反向传播得到的分数梯度是

$$
dS_{ij}=P_{ij}\left(dP_{ij}-\delta_i\right),
\qquad
\delta_i=\sum_j P_{ij}dP_{ij}.
$$

这里的 $\delta_i$ 是这一行 $dP$ 的概率加权平均。减去它后，梯度满足 $\sum_j dS_{ij}=0$。这不是一个可有可无的修饰：它对应 softmax 的平移不变性——一行分数整体加上同一个常数，概率不会改变，所以梯度不应推动这种“整体平移”。[Row-Sum Invariant](https://www.alphaxiv.org/abs/2609.37852?page=4)

问题出在低精度实现可能用**不同数值路径**算这项修正。论文分析的朴素 FP8 路径中，前向输出是 $\widehat{O}=\widehat{P}\widehat{V}$，反向乘积是 $\widehat{dP}=\widehat{dO}\widehat{V}^\top$，$V$ 同样经过量化后再反量化。省算捷径仍用 $\langle dO,\widehat{O}\rangle$ 近似 $\delta_i$，它未必等于 $\sum_j P_{ij}\widehat{dP}_{ij}$。概率量化和梯度量化都会造成不匹配，行和变成残差 $\varepsilon_i=\sum_j dS_{ij}$。[Quantization Mismatch](https://www.alphaxiv.org/abs/2609.37852?page=4)

这解释了所谓“敏感”：偏差会给该行梯度额外加上 $\varepsilon_i P_{ij}$。$\varepsilon_i<0$ 时这一项把注意力行推向变尖，$\varepsilon_i>0$ 时推向变平。即使许多行的残差总体上互相抵消，它们在特定通道上的影响也未必抵消。朴素 FP8 在 $dS$ 量化前的归一化行和残差约为 $1.1\times10^{-2}$ 至 $4.7\times10^{-2}$。Delta-Matching 的残差中位数在 FP8 转换前约为 $1.4\times10^{-7}$ 至 $7.1\times10^{-7}$，转换后约为 $2.7\times10^{-3}$ 至 $3.4\times10^{-3}$，仍明显小于 stale-delta 路径。[Residual Measurements](https://www.alphaxiv.org/abs/2609.37852?page=4)[Invariant Residuals](https://www.alphaxiv.org/abs/2609.37852?page=5)

所以，更准确的说法不是“softmax 反向传播本身脆弱”，而是**它依赖一个行内加权抵消关系；当前向与反向精度不一致时，常用的快捷修正可能不再与反向计算匹配，微小的局部误差便会变成系统性的梯度偏差**。这不意味着任意低精度训练都会失败；论文的保证也只是在其数值假设下恢复该不变量，并不消除所有 FP8 误差。