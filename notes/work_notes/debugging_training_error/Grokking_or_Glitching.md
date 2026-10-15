# 概述

论文原文：[Grokking or Glitching: How Low-Precision Drives Slingshot Loss Spikes](../../../markdowns/papers/Grokking%20or%20Glitching_%20How%20Low-Precision%20Drives%20Slingshot%20Loss%20Spikes.pdf_by_PaddleOCR.md)

## 问题和动机

论文研究的是无正则化长期训练中的“Slingshot”现象：模型训练损失突然飙升，通常伴随末层参数范数快速增长。在其分析假设和实验设置下，作者认为这种现象主要由交叉熵计算中的有限精度效应触发，而不是优化过程本身的内在动力学。他们还把它与 Edge of Stability 区分：在满足插值以及导数有界等条件时，交叉熵训练后期的 Hessian 最大特征值趋于零；实验中，把损失计算改为 float64 后，晚期 Slingshot 尖峰消失，早期振荡仍然存在。这些适用条件需要保留，不能把该结论说成对所有模型和训练过程都成立。[Problem](https://www.alphaxiv.org/abs/2605.06152?page=1)[EOS Distinction](https://www.alphaxiv.org/abs/2605.06152?page=16) 这个问题重要，因为即使训练准确率已很高，数值误差仍可能推动参数和 logits 异常增长，影响训练稳定性；随着训练转向更低精度，这类风险也值得关注。

## 假设

作者假设训练进入高置信度阶段后，最大 logit 与次大 logit 的间隔可能超过吸收误差阈值。对论文分析的 float32 计算路径，该阈值是间隔严格大于 $23\ln 2\approx 16$。这时交叉熵反向传播中正确类别的梯度会被舍入为零，但错误类别的梯度仍非零，因而破坏类别梯度的零和性质。论文进一步在近似神经坍塌（Neural Collapse）等条件下分析这种误差对分类器权重均值和特征均值的影响。[Softmax Collapse](https://www.alphaxiv.org/abs/2605.06152?page=4)

## 解决方案概述

论文将这一过程命名为**数值特征膨胀**（Numerical Feature Inflation，NFI）。在其理论条件下，零和约束被破坏后，全局分类器均值 $\bm{W}_G$ 沿 $-\bm{\mu}_G$ 漂移，全局特征均值 $\bm{\mu}_G$ 沿 $-\bm{W}_G$ 漂移。两者形成正反馈，范数按论文给出的指数形式增长，夹角余弦趋于 $-1$。[NFI Mechanism](https://www.alphaxiv.org/abs/2605.06152?page=5)

作者据此解释损失尖峰：在发生 Softmax Collapse 的样本上，正确类别梯度被舍入为零，错误类别梯度极小但非零，Adam 的有效学习率因此可能增大。论文把 $\eta/\varepsilon_{\mathrm{Adam}}$ 描述为有效步长的理论上限，并报告尖峰处的实际参数更新约为 $4\times 10^{-4}$，约是前一步的 40 多倍。有效学习率上限和实际更新量不是同一个数。[Adam Update](https://www.alphaxiv.org/abs/2605.06152?page=7)

论文实际测试并报告有效的干预包括：仅把 logits／损失计算改为 float64、把 logit 梯度投影为 $g\leftarrow g-\frac{1}{K}\sum_k g_k$、移除分类器末层均值，以及在分类器紧前方使用 BatchNorm。投影把梯度总和的残差平均分到所有类别，从而恢复类别梯度和为零，并消除了其实验中的 Slingshot 尖峰。分类器紧前方的 BatchNorm 通过去掉 $\bm{\mu}_G$ 消除尖峰；加在 VGG11 卷积层内部则不能达到同样效果。[Mitigations](https://www.alphaxiv.org/abs/2605.06152?page=7)[BatchNorm](https://www.alphaxiv.org/abs/2605.06152?page=8)

## 局限性与可能的改进

论文的理论分析主要聚焦于特征与末层分类器的关系，并依赖近似神经坍塌、特征可自由调整等假设；作者也指出，这种视角可能无法充分描述较浅网络。[Limitations](https://www.alphaxiv.org/abs/2605.06152?page=9)

小批量分类和语言模型里的 logit 增长不是同一种机制。VGG11 以 batch size 256 训练约 $10^6$ 步后，约一半样本进入 Softmax Collapse；这时没有观察到明显的 Slingshot 尖峰，但 NFI 仍会推动全局特征均值和 logits 在后期增长。[Mini-batch](https://www.alphaxiv.org/abs/2605.06152?page=9) 语言模型的精度对比是另一件事：模型用 BF16 训练，标准损失以 float32 计算，再与仅把损失计算改为 float64 的设置比较。[LLM Setup](https://www.alphaxiv.org/abs/2605.06152?page=29) $10^5$ 步时，float32 损失的平均 logit 为 183，仅把损失改为 float64 后升至 498。作者并没有说高精度使 NFI 更严重，而是认为词频不平衡可以让输出嵌入均值与特征朝同一方向互相加强；这和 NFI 中 $\bm{W}_G$ 与 $\bm{\mu}_G$ 反平行不同。低精度在这里可能部分抑制由词频不平衡导致的更快 logit 发散。[LLM Logits](https://www.alphaxiv.org/abs/2605.06152?page=9)

后续可在更多硬件、数值格式和训练实现上检验机制，并将理论扩展到非平衡数据、随机小批量和 Adam 的完整动态。实践上，可以监测零梯度样本比例与末层均值漂移，在出现异常前触发干预；同时系统比较 float64 损失计算、梯度投影、末层中心化等办法对稳定性、计算成本和最终效果的影响。

**代码开源情况：**论文正文未给出代码仓库链接；我也未找到可确认由作者发布的公开代码仓库，因此目前无法确认代码已开源。

# 详细说说交叉熵（CrossEntropy）的问题，或者说它在计算的时候在数值上的脆弱性？

核心问题不是交叉熵在数学上不稳定，而是**有限精度可能把“极小但非零”的概率差异舍掉**。论文称这种现象为 *Softmax Collapse*（Softmax 塌缩）：模型看起来已经达到零损失，但正确类别的梯度实际上被数值计算抹掉，错误类别的梯度却还留着。[Softmax Collapse](https://www.alphaxiv.org/abs/2605.06152?page=4)

### 从交叉熵公式看问题

对于正确类别 $y$，交叉熵可写成：

$$
L = -\log \mathrm{softmax}(z)_y
  = \log\sum_k e^{z_k} - z_y.
$$

为避免指数溢出，常用的稳定写法是先减去最大 logit $z_m$：

$$
\log\sum_k e^{z_k}
= z_m + \log\sum_k e^{z_k-z_m}.
$$

这确实解决了“$e^{z_k}$ 太大而溢出”的问题。但如果正确类别是最大项，并且它比其他类别大很多，右侧的求和会变成：

$$
1 + \sum_{k\ne y} e^{z_k-z_y}.
$$

第二项是很小的正数。浮点数在 $1$ 附近只有有限精度；当这个小数不足以改变存下来的 $1$ 时，计算结果就会变成**恰好等于 $1$**。于是系统算出 $\log(1)=0$，交叉熵被报告为零。真实数学值其实仍然是正数，只是小到被舍入掉了。减去最大 logit 能避免指数溢出，却不能避免“$1+$ 一个极小数”时的小数被吸收。[Absorption Error](https://www.alphaxiv.org/abs/2605.06152?page=4)

论文按其分析的浮点吸收条件指出，float32 下当最大 logit 与次大 logit 的间隔严格大于 $23\ln 2\approx 16$ 时，相关计算路径可能发生 Softmax Collapse。约 16 只是便于概述的近似。实际边界还会受计算精度、舍入方式和具体内核实现影响。[Float32 Threshold](https://www.alphaxiv.org/abs/2605.06152?page=4)

### 为什么梯度也会出问题？

交叉熵对 logit 的梯度是：

$$
\frac{\partial L}{\partial z_k}=p_k-\mathbf{1}[k=y],
$$

其中 $p_k$ 是 softmax 概率。精确计算时，正确类别的梯度是 $p_y-1$，错误类别的梯度是 $p_k$，所有类别梯度之和为零。

但若前向计算把 $p_y$ 舍入为恰好 $1$，正确类别梯度就变成 $1-1=0$；其他类别的概率 $p_k$ 虽然很小，仍可能是非零数。结果是：**正确类梯度为零，错误类梯度仍非零，类别梯度不再和为零**。所以模型不仅可能得到误导性的“零损失”，反向传播也不再遵守交叉熵原本的梯度平衡性质。论文把这视为后续分类器均值漂移和特征膨胀的起点。[Gradient Imbalance](https://www.alphaxiv.org/abs/2605.06152?page=5)

### 这不是指数下溢

要区分两种数值问题：

- **吸收误差**：小数仍可表示，但加到 $1$ 上时不足以改变结果。对论文分析的 float32 路径，这发生在最大 logit 与次大 logit 的间隔严格大于 $23\ln 2\approx 16$ 时。
- **下溢**：$e^{z_k-z_y}$ 本身小到超出浮点数可表示范围，直接变成零。论文给出的 float32 阈值约为 $149\ln 2\approx 103$。

因此，论文中的主要机制不是“错误类概率小到完全无法表示”，而是它们还可表示，却在与 $1$ 相加时被吸收。附录报告，把 logits 间隔限制在 100 以内后尖峰仍然存在，这与吸收误差而不是下溢的解释一致。[Not Underflow](https://www.alphaxiv.org/abs/2605.06152?page=15)

### 有哪些应对办法？

简单而直接的做法，是提高损失计算的精度。论文发现，即使参数仍以 float32 存储，仅在计算 logits／损失时改用 float64，也能消除其相关实验中的 Slingshot 尖峰；但这会增加计算成本，而且只是把触发吸收误差的边界推远，并非从根本上消除有限精度问题。[Higher Precision](https://www.alphaxiv.org/abs/2605.06152?page=4)

下面是额外的数值实现思路，不是论文报告过的实验。更针对性的写法可以避免直接计算容易被舍掉的差值。比如，当正确类别是最大 logit 时，损失可写成：

$$
L=\log\left(1+\sum_{k\ne y}e^{z_k-z_y}\right).
$$

若用保留小量精度的 `log1p` 计算外层对数，就有机会避免先把 $1+s$ 舍入成 $1$。反向传播时，也可将正确类梯度计算为其他类别概率之和的负值：

$$
\frac{\partial L}{\partial z_y}
=-\sum_{k\ne y}p_k,
$$

而不是先把 $p_y$ 算成 $1$、再做 $p_y-1$。这样能减少关键梯度因相减而消失的风险。不过，错误类概率若小到本身下溢，仍需更高精度或对数域计算来处理。

论文实际测试的梯度干预不同：它把 logit 梯度投影为

$$
g\leftarrow g-\frac{1}{K}\sum_k g_k.
$$

这会把梯度总和的残差平均分配到所有类别，以恢复类别梯度和为零，而不是只把全部残差加回正确类。作者报告该投影消除了其实验中的 Slingshot 尖峰。[Zero-Sum Projection](https://www.alphaxiv.org/abs/2605.06152?page=7)