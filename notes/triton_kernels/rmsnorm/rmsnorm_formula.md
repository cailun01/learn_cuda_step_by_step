# 数学公式

## 前向计算
RMSNorm（Root Mean Square Normalization，均方根归一化）是一种用于深度神经网络的归一化技术，旨在通过控制激活值的尺度来稳定训练过程。它的计算比 Layer Normalization 更简单，因为它省略了均值中心化这一步，只关注于重新缩放输入的方差。

其前向计算过程主要分为以下三个步骤：

### 1. 计算输入的均方根 (Root Mean Square)

首先，对于一个给定的输入向量 $x = (x_1, x_2, ..., x_n)$，我们需要计算其均方根值。这个过程包括：
*   计算向量中每个元素的平方。
*   将所有平方值相加，然后求平均值。
*   最后取平方根。

为了防止分母为零或过小导致数值不稳定，通常会加上一个非常小的正数 $\epsilon$（例如 $1e-6$）。

**数学公式**：
$$
RMS(x) = \sqrt{\frac{1}{n} \sum_{i=1}^{n} x_i^2 + \epsilon}
$$
其中：
*   $x$ 是输入向量。
*   $n$ 是向量 $x$ 的维度（即元素的数量）。
*   $x_i$ 是向量 $x$ 的第 $i$ 个元素。
*   $\epsilon$ 是一个为了数值稳定性而添加的小常数。

### 2. 归一化输入向量

得到均方根值 $RMS(x)$ 后，用它来对原始输入向量 $x$ 的每一个元素进行缩放（即相除），从而得到归一化后的向量 $\hat{x}$。

**数学公式**：
$$
\hat{x} = \frac{x}{RMS(x)}
$$
这个操作是逐元素的，即向量 $\hat{x}$ 的每个元素 $\hat{x}_i$ 的计算方式为：
$$
\hat{x}_i = \frac{x_i}{\sqrt{\frac{1}{n} \sum_{j=1}^{n} x_j^2 + \epsilon}}
$$

### 3. 缩放归一化后的向量

最后，为了保持网络的表达能力，引入一个可学习的缩放参数（gamma）$\gamma$（与输入向量 $x$ 维度相同）。将归一化后的向量 $\hat{x}$ 与该参数 $\gamma$ 进行逐元素相乘，得到最终的输出 $y$。

**数学公式**：
$$
y = \gamma \odot \hat{x}
$$
其中：
*   $\gamma$ 是一个可学习的参数向量。
*   $\odot$ 符号表示逐元素乘法 (element-wise multiplication)。
*   $y$ 是 RMSNorm 层的最终输出。

综合起来，RMSNorm 的完整前向计算公式可以写作：
$$
y_i = \gamma_i \cdot \frac{x_i}{\sqrt{\frac{1}{n} \sum_{j=1}^{n} x_j^2 + \epsilon}}
$$
这个过程通过对输入的幅度进行归一化，然后通过一个可学习的参数进行重新缩放，有效地稳定了训练过程中的激活值，同时计算上比传统的 Layer Normalization 更高效。

## 梯度

### 梯度公式
RMSNorm的目的是将输入向量 $\mathbf{x} \in \mathbb{R}^n$ 归一化，并乘以可学习的参数 $\gamma \in \mathbb{R}^n$。输出 $\mathbf{y} \in \mathbb{R}^n$ 的定义如公式 (1) 所示：

$$\mathbf{y} = \hat{\mathbf{x}} \odot \mathbf{\gamma}, \quad \hat{\mathbf{x}} = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})}$$

其中，$\hat{\mathbf{x}} \in \mathbb{R}^n$ 是归一化后的输入，而 $\text{RMS}(\mathbf{x})$ 定义为 $\sqrt{\frac{1}{n}\sum_{i} x_i^2 + \epsilon}$。这里的 $\epsilon$ 是一个很小的常数，用于提高数值稳定性，防止分母为零。

现在我们来看反向传播，也就是如何计算损失函数 $\mathcal{L}$ 对 $\mathbf{x}$ 和 $\mathbf{\gamma}$ 的梯度。公式 (2) 给出了这些梯度：

$$\nabla_{\mathbf{x}}\mathcal{L} = \frac{1}{\text{RMS}(\mathbf{x})} \left( \nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma} - \underbrace{\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})/n}_{\text{a numerical value}} \hat{\mathbf{x}} \right)$$

$$\nabla_{\mathbf{\gamma}}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L} \odot \hat{\mathbf{x}}$$

其中 $\nabla_{\mathbf{y}}\mathcal{L}$ 是损失函数 $\mathcal{L}$ 对输出 $\mathbf{y}$ 的反向传播梯度。

让我们详细分解一下 $\nabla_{\mathbf{x}}\mathcal{L}$ 的推导：

* **第一部分：$\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma}$**

这一项表示将 $\mathbf{y}$ 的梯度 $\nabla_{\mathbf{y}}\mathcal{L}$ 与可学习参数 $\mathbf{\gamma}$ 进行元素级乘法。这反映了 $\mathbf{\gamma}$ 对 $\mathbf{y}$ 的直接影响。



* **第二部分：$\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})/n \hat{\mathbf{x}}$**

这一项稍微复杂一些。

* 首先，$\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma}$ 与第一部分相同。

* 然后，$\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$ 表示 $\hat{\mathbf{x}}$ 和 $(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$ 的点积（内积）。这个点积的结果是一个标量。

* 接着，这个标量被除以 $n$ (向量的维度)，再乘以 $\hat{\mathbf{x}}$。这一整个项的作用是移除与 $\text{RMS}(\mathbf{x})$ 相关联的梯度，因为它影响到 $\mathbf{x}$ 的每个元素，从而确保梯度的正确性。



RMSNorm的反向传播需要考虑 $\text{RMS}(\mathbf{x})$ 对梯度的影响，因为它是一个涉及到 $\mathbf{x}$ 所有元素的非线性函数。因此，除了直接的链式法则应用，还需要一个修正项来准确计算 $\nabla_{\mathbf{x}}\mathcal{L}$。



而 $\nabla_{\mathbf{\gamma}}\mathcal{L}$ 的推导则相对直接，就是将 $\nabla_{\mathbf{y}}\mathcal{L}$ 与归一化后的输入 $\hat{\mathbf{x}}$ 进行元素级乘法，因为 $\mathbf{\gamma}$ 是直接与 $\hat{\mathbf{x}}$ 元素相乘得到 $\mathbf{y}$ 的。



论文中还提到，“Since the same $\mathbf{\gamma}$ is applied to all input vectors $\mathbf{x}$ in the same batch, the gradients need to be summed up.” 这意味着在实际实现中，如果对一个批次中的多个输入向量应用相同的 $\mathbf{\gamma}$，那么在计算 $\mathbf{\gamma}$ 的总梯度时，需要将所有这些梯度累加起来。



### 逐步推导梯度公式

好的，我们来逐步推导RMSNorm的梯度 $\nabla_{\mathbf{x}}\mathcal{L}$。



首先，我们回顾一下RMSNorm的公式：

1. 输入：$\mathbf{x} \in \mathbb{R}^n$

2. 输出：$\mathbf{y} \in \mathbb{R}^n$

3. 归一化输入：$\hat{\mathbf{x}} = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})}$

4. RMS值：$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon}$

5. 最终输出：$\mathbf{y} = \hat{\mathbf{x}} \odot \mathbf{\gamma}$，其中 $\mathbf{\gamma} \in \mathbb{R}^n$ 是可学习参数。



我们的目标是计算损失函数 $\mathcal{L}$ 对 $\mathbf{x}$ 的梯度 $\nabla_{\mathbf{x}}\mathcal{L}$。我们将使用链式法则。



根据链式法则，我们可以将 $\nabla_{\mathbf{x}}\mathcal{L}$ 分解为：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_i} $$

对于向量形式，我们可以写成：

$$ \nabla_{\mathbf{x}}\mathcal{L} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x}) $$

其中 $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 是 $\mathbf{y}$ 对 $\mathbf{x}$ 的雅可比矩阵。



现在，我们来看 $\mathbf{y}$ 的定义：$\mathbf{y}_k = \hat{x}_k \cdot \gamma_k$。

而 $\hat{x}_k = \frac{x_k}{\text{RMS}(\mathbf{x})}$。



所以，我们可以进一步分解 $\frac{\partial y_k}{\partial x_i}$：

$$ \frac{\partial y_k}{\partial x_i} = \frac{\partial (\hat{x}_k \cdot \gamma_k)}{\partial x_i} = \gamma_k \frac{\partial \hat{x}_k}{\partial x_i} $$



现在关键在于计算 $\frac{\partial \hat{x}_k}{\partial x_i}$。

$$ \hat{x}_k = \frac{x_k}{\text{RMS}(\mathbf{x})} $$

这是一个商的导数，我们需要分两种情况讨论：$i=k$ 和 $i \neq k$。



**情况 1：$i=k$ (当 $x_i$ 影响到 $\hat{x}_i$ 的分子和分母时)**

$$ \frac{\partial \hat{x}_i}{\partial x_i} = \frac{\partial}{\partial x_i} \left( \frac{x_i}{\text{RMS}(\mathbf{x})} \right) $$

使用商法则 $\left(\frac{u}{v}\right)' = \frac{u'v - uv'}{v^2}$，其中 $u = x_i$, $v = \text{RMS}(\mathbf{x})$。

$$ u' = \frac{\partial x_i}{\partial x_i} = 1 $$

$$ v' = \frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i} $$

我们先计算 $\frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i}$：

$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon}$

令 $S = \frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon$。那么 $\text{RMS}(\mathbf{x}) = \sqrt{S} = S^{1/2}$。

$$ \frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i} = \frac{1}{2} S^{-1/2} \cdot \frac{\partial S}{\partial x_i} = \frac{1}{2\text{RMS}(\mathbf{x})} \cdot \frac{\partial}{\partial x_i} \left( \frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon \right) $$

$$ \frac{\partial}{\partial x_i} \left( \frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon \right) = \frac{1}{n} \cdot \frac{\partial (x_i^2)}{\partial x_i} = \frac{1}{n} (2x_i) = \frac{2x_i}{n} $$

所以，

$$ \frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i} = \frac{1}{2\text{RMS}(\mathbf{x})} \cdot \frac{2x_i}{n} = \frac{x_i}{n \cdot \text{RMS}(\mathbf{x})} $$



现在代回 $\frac{\partial \hat{x}_i}{\partial x_i}$ 的商法则：

$$ \frac{\partial \hat{x}_i}{\partial x_i} = \frac{1 \cdot \text{RMS}(\mathbf{x}) - x_i \cdot \frac{x_i}{n \cdot \text{RMS}(\mathbf{x})}}{(\text{RMS}(\mathbf{x}))^2} = \frac{\text{RMS}(\mathbf{x}) - \frac{x_i^2}{n \cdot \text{RMS}(\mathbf{x})}}{(\text{RMS}(\mathbf{x}))^2} $$

将分子通分：

$$ = \frac{\frac{n \cdot (\text{RMS}(\mathbf{x}))^2 - x_i^2}{n \cdot \text{RMS}(\mathbf{x})}}{(\text{RMS}(\mathbf{x}))^2} = \frac{n \cdot (\text{RMS}(\mathbf{x}))^2 - x_i^2}{n \cdot (\text{RMS}(\mathbf{x}))^3} $$

回想 $\hat{x}_i = \frac{x_i}{\text{RMS}(\mathbf{x})}$，所以 $x_i = \hat{x}_i \cdot \text{RMS}(\mathbf{x})$。

且 $(\text{RMS}(\mathbf{x}))^2 = \frac{1}{n}\sum_{j=1}^n x_j^2 + \epsilon$。

$$ \frac{\partial \hat{x}_i}{\partial x_i} = \frac{1}{\text{RMS}(\mathbf{x})} - \frac{x_i^2}{n \cdot (\text{RMS}(\mathbf{x}))^3} $$

或者，更简洁地表示：

$$ \frac{\partial \hat{x}_i}{\partial x_i} = \frac{1}{\text{RMS}(\mathbf{x})} \left( 1 - \frac{x_i^2}{n \cdot (\text{RMS}(\mathbf{x}))^2} \right) = \frac{1}{\text{RMS}(\mathbf{x})} \left( 1 - \frac{\hat{x}_i^2}{n} \right) $$



**情况 2：$i \neq k$ (当 $x_i$ 只影响到 $\hat{x}_k$ 的分母时)**

$$ \frac{\partial \hat{x}_k}{\partial x_i} = \frac{\partial}{\partial x_i} \left( \frac{x_k}{\text{RMS}(\mathbf{x})} \right) $$

在这里，$x_k$ 被视为常数，我们只对分母求导：

$$ = x_k \cdot \frac{\partial}{\partial x_i} (\text{RMS}(\mathbf{x}))^{-1} = x_k \cdot (-1) (\text{RMS}(\mathbf{x}))^{-2} \cdot \frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i} $$

我们已经计算出 $\frac{\partial \text{RMS}(\mathbf{x})}{\partial x_i} = \frac{x_i}{n \cdot \text{RMS}(\mathbf{x})}$。

$$ = -x_k \cdot \frac{1}{(\text{RMS}(\mathbf{x}))^2} \cdot \frac{x_i}{n \cdot \text{RMS}(\mathbf{x})} = -\frac{x_k x_i}{n \cdot (\text{RMS}(\mathbf{x}))^3} $$

同样，用 $\hat{x}$ 表示：

$$ = -\frac{\hat{x}_k \text{RMS}(\mathbf{x}) \cdot \hat{x}_i \text{RMS}(\mathbf{x})}{n \cdot (\text{RMS}(\mathbf{x}))^3} = -\frac{\hat{x}_k \hat{x}_i}{n \cdot \text{RMS}(\mathbf{x})} $$



现在，我们回到 $\frac{\partial \mathcal{L}}{\partial x_i} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \frac{\partial \hat{x}_k}{\partial x_i}$。

我们将求和项分成 $k=i$ 和 $k \neq i$ 两部分：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \frac{\partial \hat{x}_i}{\partial x_i} + \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \frac{\partial \hat{x}_k}{\partial x_i} $$

代入我们之前导出的 $\frac{\partial \hat{x}_k}{\partial x_i}$：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \frac{1}{\text{RMS}(\mathbf{x})} \left( 1 - \frac{\hat{x}_i^2}{n} \right) + \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \left( -\frac{\hat{x}_k \hat{x}_i}{n \cdot \text{RMS}(\mathbf{x})} \right) $$

整理一下：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \frac{1}{\text{RMS}(\mathbf{x})} \left[ \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \left( 1 - \frac{\hat{x}_i^2}{n} \right) - \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \frac{\hat{x}_k \hat{x}_i}{n} \right] $$

$$ = \frac{1}{\text{RMS}(\mathbf{x})} \left[ \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i - \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \frac{\hat{x}_i^2}{n} - \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \frac{\hat{x}_k \hat{x}_i}{n} \right] $$

$$ = \frac{1}{\text{RMS}(\mathbf{x})} \left[ \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i - \frac{\hat{x}_i}{n} \left( \frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \hat{x}_i + \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \hat{x}_k \right) \right] $$

注意括号内的部分：$\frac{\partial \mathcal{L}}{\partial y_i} \gamma_i \hat{x}_i + \sum_{k \neq i} \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \hat{x}_k = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \hat{x}_k$。

我们知道 $\frac{\partial \mathcal{L}}{\partial y_k} \gamma_k = (\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})_k$。

所以 $\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \hat{x}_k = (\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})^\top \hat{\mathbf{x}}$。这是一个标量，就是论文中提到的 $\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$。



因此，对于每个 $x_i$ 的梯度可以写为：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \frac{1}{\text{RMS}(\mathbf{x})} \left[ (\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})_i - \frac{\hat{x}_i}{n} \left( \hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma}) \right) \right] $$

将其写成向量形式，就得到了论文中的公式 (2)：

$$ \nabla_{\mathbf{x}}\mathcal{L} = \frac{1}{\text{RMS}(\mathbf{x})} \left( \nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma} - \left( \hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})/n \right) \hat{\mathbf{x}} \right) $$

这里的 $\left( \hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})/n \right)$ 是一个标量，它与向量 $\hat{\mathbf{x}}$ 相乘。



希望这次逐步的推导能帮助您理解这个公式！关键在于正确地应用链式法则和商法则，并区分 $x_i$ 既影响分子又影响分母的情况，以及只影响分母的情况。



##  雅可比矩阵（Jacobian Matrix）是什么？
下面详细解释雅可比矩阵以及 $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 的具体形式。

### 雅可比矩阵（Jacobian Matrix）是什么？

雅可比矩阵是一个多元向量值函数的一阶偏导数矩阵。它描述了当自变量发生微小变化时，因变量如何变化。

具体来说，如果有一个函数 $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$，它将 $n$ 维输入向量 $\mathbf{x} = (x_1, \dots, x_n)^\top$ 映射到 $m$ 维输出向量 $\mathbf{y} = (y_1, \dots, y_m)^\top$，其中每个 $y_i$ 都是 $\mathbf{x}$ 的一个函数，即 $y_i = f_i(x_1, \dots, x_n)$。

那么，函数 $\mathbf{f}$ 的雅可比矩阵 $\mathbf{J}$（或写作 $\mathbf{J}_{\mathbf{f}}$ 或 $\frac{\partial \mathbf{y}}{\partial \mathbf{x}}$）是一个 $m \times n$ 的矩阵，其元素是输出向量中每个分量对输入向量中每个分量的偏导数：



$$
\mathbf{J} = \frac{\partial \mathbf{y}}{\partial \mathbf{x}} =
\begin{pmatrix}
\frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} & \cdots & \frac{\partial y_1}{\partial x_n} \\
\frac{\partial y_2}{\partial x_1} & \frac{\partial y_2}{\partial x_2} & \cdots & \frac{\partial y_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial y_m}{\partial x_1} & \frac{\partial y_m}{\partial x_2} & \cdots & \frac{\partial y_m}{\partial x_n}
\end{pmatrix}
$$



每一行对应输出向量的一个分量，每一列对应输入向量的一个分量。

在链式法则中，雅可比矩阵非常有用。如果 $\mathcal{L}$ 是一个标量函数，并且 $\mathcal{L}$ 依赖于 $\mathbf{y}$，而 $\mathbf{y}$ 又依赖于 $\mathbf{x}$，那么 $\mathcal{L}$ 对 $\mathbf{x}$ 的梯度可以表示为：

$$ \nabla_{\mathbf{x}}\mathcal{L} = \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x}) $$

其中 $\nabla_{\mathbf{y}}\mathcal{L}$ 是一个列向量，而 $(\nabla_{\mathbf{y}}\mathcal{L})^\top$ 是一个行向量。



### $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 的具体公式


回到我们的RMSNorm问题，函数是将 $\mathbf{x} \in \mathbb{R}^n$ 映射到 $\mathbf{y} \in \mathbb{R}^n$。

所以在这里 $m=n$，雅可比矩阵 $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 是一个 $n \times n$ 的方阵。



我们有：

$y_k = \hat{x}_k \cdot \gamma_k = \frac{x_k}{\text{RMS}(\mathbf{x})} \cdot \gamma_k$



我们已经推导出了 $\frac{\partial \hat{x}_k}{\partial x_i}$ 的两种情况：



1. **当 $i=k$ 时：**

  $$ \frac{\partial y_i}{\partial x_i} = \gamma_i \frac{\partial \hat{x}_i}{\partial x_i} = \gamma_i \frac{1}{\text{RMS}(\mathbf{x})} \left( 1 - \frac{\hat{x}_i^2}{n} \right) $$



2. **当 $i \neq k$ 时：**

  $$ \frac{\partial y_k}{\partial x_i} = \gamma_k \frac{\partial \hat{x}_k}{\partial x_i} = \gamma_k \left( -\frac{\hat{x}_k \hat{x}_i}{n \cdot \text{RMS}(\mathbf{x})} \right) $$



因此，雅可比矩阵 $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 的具体公式如下：



$$
\mathbf{J}_{\mathbf{y}}(\mathbf{x}) = \frac{1}{\text{RMS}(\mathbf{x})}
\begin{pmatrix}
\gamma_1 (1 - \frac{\hat{x}_1^2}{n}) & -\gamma_1 \frac{\hat{x}_1 \hat{x}_2}{n} & \cdots & -\gamma_1 \frac{\hat{x}_1 \hat{x}_n}{n} \\
-\gamma_2 \frac{\hat{x}_2 \hat{x}_1}{n} & \gamma_2 (1 - \frac{\hat{x}_2^2}{n}) & \cdots & -\gamma_2 \frac{\hat{x}_2 \hat{x}_n}{n} \\
\vdots & \vdots & \ddots & \vdots \\
-\gamma_n \frac{\hat{x}_n \hat{x}_1}{n} & -\gamma_n \frac{\hat{x}_n \hat{x}_2}{n} & \cdots & \gamma_n (1 - \frac{\hat{x}_n^2}{n})
\end{pmatrix}
$$

可以看到，雅可比矩阵的对角线元素和非对角线元素具有不同的形式，这反映了 $x_i$ 对 $y_i$ 的影响（直接影响分子和分母）和 $x_i$ 对 $y_k$ （$k \neq i$）的影响（只通过分母 $\text{RMS}(\mathbf{x})$ 影响）。

在实际的自动微分库中，通常不会显式构造整个雅可比矩阵，而是通过反向传播算法（如反向模式自动微分）高效地计算梯度。但理解雅可比矩阵有助于理解链式法则的数学基础。

## 标量与向量形式的转换

这是一个很好的问题，它涉及到标量对向量求导的链式法则的表示方式。让我们一步步来理解这个转换。


### 1. 链式法则的标量形式



首先，我们有一个标量损失函数 $\mathcal{L}$，它依赖于向量 $\mathbf{y}$，而向量 $\mathbf{y}$ 又依赖于向量 $\mathbf{x}$。

具体来说：

*  $\mathcal{L}$ 是一个标量值。

*  $\mathbf{y} = (y_1, y_2, \ldots, y_n)^\top$ 是一个 $n$ 维向量。

*  $\mathbf{x} = (x_1, x_2, \ldots, x_n)^\top$ 是一个 $n$ 维向量。



我们想计算 $\mathcal{L}$ 对 $\mathbf{x}$ 的梯度，也就是一个包含 $\frac{\partial \mathcal{L}}{\partial x_i}$ 元素的向量 $\nabla_{\mathbf{x}}\mathcal{L}$。



对于 $\nabla_{\mathbf{x}}\mathcal{L}$ 中的每一个分量 $\frac{\partial \mathcal{L}}{\partial x_i}$，根据链式法则，它会受到 $\mathbf{y}$ 中所有分量 $y_k$ 的影响，因为每个 $y_k$ 都可能依赖于 $x_i$：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial y_1} \frac{\partial y_1}{\partial x_i} + \frac{\partial \mathcal{L}}{\partial y_2} \frac{\partial y_2}{\partial x_i} + \cdots + \frac{\partial \mathcal{L}}{\partial y_n} \frac{\partial y_n}{\partial x_i} $$

这可以简洁地写成求和形式：

$$ \frac{\partial \mathcal{L}}{\partial x_i} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_i} $$

这是计算梯度向量中某个特定分量的通用方法。



### 2. 梯度向量的定义



梯度向量 $\nabla_{\mathbf{x}}\mathcal{L}$ 被定义为一个列向量，其分量是 $\mathcal{L}$ 对 $\mathbf{x}$ 各个分量的偏导数：

$$ \nabla_{\mathbf{x}}\mathcal{L} = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial x_1} \\ \frac{\partial \mathcal{L}}{\partial x_2} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial x_n} \end{pmatrix} $$



### 3. 将求和形式转换为矩阵乘法



现在，我们考虑如何用矩阵乘法来表示这个求和。

让我们写出 $\nabla_{\mathbf{x}}\mathcal{L}$ 的完整形式：

$$ 
\nabla_{\mathbf{x}}\mathcal{L} = \begin{pmatrix}
\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_1} \\
\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_2} \\
\vdots \\
\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_n}
\end{pmatrix} 
$$



回想一下雅可比矩阵 $\mathbf{J}_{\mathbf{y}}(\mathbf{x})$：

$$
\mathbf{J}_{\mathbf{y}}(\mathbf{x}) =
\begin{pmatrix}
\frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} & \cdots & \frac{\partial y_1}{\partial x_n} \\
\frac{\partial y_2}{\partial x_1} & \frac{\partial y_2}{\partial x_2} & \cdots & \frac{\partial y_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial y_n}{\partial x_1} & \frac{\partial y_n}{\partial x_2} & \cdots & \frac{\partial y_n}{\partial x_n}
\end{pmatrix}
$$

请注意，雅可比矩阵的**行**对应输出 $y_k$，**列**对应输入 $x_i$。



再定义 $\mathcal{L}$ 对 $\mathbf{y}$ 的梯度向量 $\nabla_{\mathbf{y}}\mathcal{L}$：

$$ \nabla_{\mathbf{y}}\mathcal{L} = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial y_1} \\ \frac{\partial \mathcal{L}}{\partial y_2} \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial y_n} \end{pmatrix} $$

它的转置是一个行向量：

$$ \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial y_1} & \frac{\partial \mathcal{L}}{\partial y_2} & \cdots & \frac{\partial \mathcal{L}}{\partial y_n} \end{pmatrix} $$



现在，让我们尝试计算 $\left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x})$：

$$
\begin{pmatrix} \frac{\partial \mathcal{L}}{\partial y_1} & \frac{\partial \mathcal{L}}{\partial y_2} & \cdots & \frac{\partial \mathcal{L}}{\partial y_n} \end{pmatrix}
\begin{pmatrix}
\frac{\partial y_1}{\partial x_1} & \frac{\partial y_1}{\partial x_2} & \cdots & \frac{\partial y_1}{\partial x_n} \\
\frac{\partial y_2}{\partial x_1} & \frac{\partial y_2}{\partial x_2} & \cdots & \frac{\partial y_2}{\partial x_n} \\
\vdots & \vdots & \ddots & \vdots \\
\frac{\partial y_n}{\partial x_1} & \frac{\partial y_n}{\partial x_2} & \cdots & \frac{\partial y_n}{\partial x_n}
\end{pmatrix}
$$

进行矩阵乘法，结果将是一个 $1 \times n$ 的行向量：

*  结果的第一个元素是：$\frac{\partial \mathcal{L}}{\partial y_1} \frac{\partial y_1}{\partial x_1} + \frac{\partial \mathcal{L}}{\partial y_2} \frac{\partial y_2}{\partial x_1} + \cdots + \frac{\partial \mathcal{L}}{\partial y_n} \frac{\partial y_n}{\partial x_1} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_1}$

*  结果的第二个元素是：$\frac{\partial \mathcal{L}}{\partial y_1} \frac{\partial y_1}{\partial x_2} + \frac{\partial \mathcal{L}}{\partial y_2} \frac{\partial y_2}{\partial x_2} + \cdots + \frac{\partial \mathcal{L}}{\partial y_n} \frac{\partial y_n}{\partial x_2} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_2}$

*  ...

*  结果的第 $i$ 个元素是：$\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_i}$



所以，矩阵乘法的结果是：

$$ \begin{pmatrix} \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_1} & \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_2} & \cdots & \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_n} \end{pmatrix} $$

这是一个**行向量**，它实际上就是 $\left( \nabla_{\mathbf{x}}\mathcal{L} \right)^\top$。


因此，为了得到我们定义的**列向量** $\nabla_{\mathbf{x}}\mathcal{L}$，我们需要对这个结果再进行一次转置。

然而，在机器学习和深度学习的实践中，尤其是在涉及梯度下降等优化算法时，通常会将梯度表示为列向量。所以，这个表达式 $ \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x}) $ 实际上产生的是梯度的行向量形式。

**总结：**

*  $\frac{\partial \mathcal{L}}{\partial x_i} = \sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \frac{\partial y_k}{\partial x_i}$ 描述的是梯度向量中**单个分量**的计算方式。

*  $\nabla_{\mathbf{x}}\mathcal{L} = \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 实际上是计算**梯度向量的转置**。如果想得到标准的列向量形式的梯度，正确的写法应该是：

  $$ \nabla_{\mathbf{x}}\mathcal{L} = \mathbf{J}_{\mathbf{y}}(\mathbf{x})^\top \nabla_{\mathbf{y}}\mathcal{L} $$

  或者，如果采用Numerator Layout (或称Hessian Layout) 约定，即梯度向量是行向量，则可以写成：

  $$ \frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \frac{\partial \mathbf{y}}{\partial \mathbf{x}} $$

  这里的 $\frac{\partial \mathcal{L}}{\partial \mathbf{x}}$ 和 $\frac{\partial \mathcal{L}}{\partial \mathbf{y}}$ 是行向量，$\frac{\partial \mathbf{y}}{\partial \mathbf{x}}$ 是雅可比矩阵。


在您提供的论文中，虽然写的是 $\nabla_{\mathbf{x}}\mathcal{L} = \left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x})$，但结果的最终形式是列向量。这通常是约定俗成的一种写法，意味着最终我们要得到的 $\nabla_{\mathbf{x}}\mathcal{L}$ 是一个列向量。如果严格按照矩阵乘法的维度，$\left( \nabla_{\mathbf{y}}\mathcal{L} \right)^\top \mathbf{J}_{\mathbf{y}}(\mathbf{x})$ 得到的是行向量，然后需要再转置一下，或者可以理解为在求和符号展开后直接构造列向量。

在许多深度学习框架（如PyTorch、TensorFlow）中，梯度通常以与原张量形状匹配的方式返回，对于向量输入，梯度就是同形状的向量。其内部的链式法则实现是基于反向模式自动微分，它有效地计算了这些乘积，而无需显式构建整个雅可比矩阵。


### 请问为什么存在转置符号 $\top$ ？

抱歉，我明白了，您指的是在最终的 $\nabla_{\mathbf{x}}\mathcal{L}$ 公式中：



$$ \nabla_{\mathbf{x}}\mathcal{L} = \frac{1}{\text{RMS}(\mathbf{x})} \left( \nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma} - \left( \hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})/n \right) \hat{\mathbf{x}} \right) $$


这里，转置符号 $\top$ 出现在 $\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$ 中。


让我来解释这个转置符号的作用：


1. **目的：计算点积（Dot Product）**

我们有一个向量 $\hat{\mathbf{x}}$ 和另一个向量 $(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$。这两个向量都是列向量。

*  $\hat{\mathbf{x}} = \begin{pmatrix} \hat{x}_1 \\ \hat{x}_2 \\ \vdots \\ \hat{x}_n \end{pmatrix}$

*  $(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma}) = \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial y_1}\gamma_1 \\ \frac{\partial \mathcal{L}}{\partial y_2}\gamma_2 \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial y_n}\gamma_n \end{pmatrix}$



在标准矩阵乘法规则中，要计算两个向量的点积（其结果是一个标量），我们需要将第一个向量转换为行向量。点积定义为对应元素相乘再求和。



2. **具体操作**

将列向量 $\hat{\mathbf{x}}$ 转置为行向量 $\hat{\mathbf{x}}^\top$：

$$ \hat{\mathbf{x}}^\top = \begin{pmatrix} \hat{x}_1 & \hat{x}_2 & \cdots & \hat{x}_n \end{pmatrix} $$



现在，我们可以执行矩阵乘法 $\hat{\mathbf{x}}^\top(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$：

  $$
  \begin{pmatrix} \hat{x}_1 & \hat{x}_2 & \cdots & \hat{x}_n \end{pmatrix}
  \begin{pmatrix} \frac{\partial \mathcal{L}}{\partial y_1}\gamma_1 \\ \frac{\partial \mathcal{L}}{\partial y_2}\gamma_2 \\ \vdots \\ \frac{\partial \mathcal{L}}{\partial y_n}\gamma_n \end{pmatrix}
  = \hat{x}_1 \frac{\partial \mathcal{L}}{\partial y_1}\gamma_1 + \hat{x}_2 \frac{\partial \mathcal{L}}{\partial y_2}\gamma_2 + \cdots + \hat{x}_n \frac{\partial \mathcal{L}}{\partial y_n}\gamma_n
  $$

这个结果就是一个标量，正是我们之前求和形式中的 $\sum_{k=1}^n \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k \hat{x}_k$。

**因此，转置符号 $\top$ 的作用是将列向量 $\hat{\mathbf{x}}$ 转换为行向量 $\hat{\mathbf{x}}^\top$，以便与另一个列向量 $(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{\gamma})$ 进行矩阵乘法，从而得到它们的点积（一个标量）。**

这个点积在公式中被称为“a numerical value”（一个数值），因为它是一个单一的数字，而不是一个向量或矩阵。然后这个标量除以 $n$ 后，再乘以向量 $\hat{\mathbf{x}}$，这使得整个项成为一个与 $\hat{\mathbf{x}}$ 同方向的向量，用于修正梯度。

