# Muon：隐层矩阵优化器（Keller Jordan 博客讲解）

> 原文：[Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)（Keller Jordan，2024-12-08）
> 本地摘录：[`markdowns/blog/Muon_An_optimizer_for_hidden_layers_in_neural_networks.md`](../../../../markdowns/blog/Muon_An_optimizer_for_hidden_layers_in_neural_networks.md)
> 博客指向的实现：[KellerJordan/Muon](https://github.com/KellerJordan/Muon)
>
> 博客开头那张算法图在正文里没有公式，只有图片。下面的逐步定义按博客正文，加上这篇博客所链接的参考实现。参考实现里多出来的几处（Nesterov、按形状缩放）会单独标出。

Muon 这个名字是 **MomentUm Orthogonalized by Newton-Schulz** 的缩写。三个片段各取一块拼成 Muon：Moment**U**m 里的 Mu、**O**rthogonalized 的 o、**N**ewton-Schulz 的 n。Momentum 中间的 U 被故意大写，就是为了让这几个字母能对上。直译是「用 Newton-Schulz 迭代正交化之后的动量」。

它只负责神经网络里**隐藏层的矩阵参数**。相对普通的 SGD-momentum，多出来的只有一步后处理。按执行顺序，一次参数更新是三步：

1. 用带动量的 SGD，把梯度攒进动量矩阵。
2. 用 Newton-Schulz 迭代，把这个动量矩阵近似正交化。
3. 用正交化之后的矩阵去更新参数：\(W \leftarrow W - \eta O\)。

第 3 步是任何优化器都有的「把更新写回参数」。Muon 真正多做的是第 2 步。

嵌入、输出头、偏置、LayerNorm 的 gain 这些参数继续用 AdamW。

---

## 1. 先看更新矩阵长什么样

一个线性层的权重是矩阵 \(W\)，形状 \(n \times m\)。反向传回来的梯度 \(G = \nabla_W \mathcal{L}\) 也是同样形状的矩阵。

任何矩阵都有奇异值分解

\[
G = U S V^\top
\]

- \(U\)、\(V\) 是正交矩阵，决定「往哪些方向更新」
- 对角矩阵 \(S = \mathrm{diag}(\sigma_1, \sigma_2, \ldots)\) 里的奇异值决定「每个方向走多远」
- 条件数 \(\sigma_{\max} / \sigma_{\min}\) 很大时，矩阵几乎是低秩的：能量集中在前几个奇异方向上

博客里的经验观察是：Transformer 隐藏层上，SGD-momentum 和 Adam 产生的二维更新，条件数通常很高。所有神经元的更新被少数几个方向主导，其余方向的步长很小。

正交化做的事，是**留下 \(U\) 和 \(V\)，把奇异值全部拉到差不多 1**：

\[
USV^\top \;\longrightarrow\; UV^\top
\]

方向不变，各方向的相对步长被拉平。原本很小、但仍然有用的方向，会分到和主方向差不多的步长。博客把这些方向叫做 rare directions。

一个具体数字。设两个奇异值是 \(3\) 和 \(0.1\)，相差 30 倍。Frobenius 范数归一化之后它们变成大约 \(0.999\) 和 \(0.033\)。用博客最终的那组系数做 5 步 Newton-Schulz，结果大约是 \(0.70\) 和 \(1.13\)。两个方向都回到了 1 附近，30 倍的差距没有了。

正交化把奇异值拉平，还有一个直接后果：**梯度的整体大小被丢掉了**。因为 \(\mathrm{Ortho}(cG) = \mathrm{Ortho}(G)\)（\(c>0\)）。正的常数倍不改变 \(U,V\)，只改变 \(S\)，而正交化本来就要把 \(S\) 抹平。所以 Muon 的学习率直接规定「这一步的谱范数大约是多少」，梯度只负责指出方向。参考实现的 docstring 写的就是：learning rate 的单位是 **spectral norm per update**。方形矩阵上，\(\eta = 0.02\) 意味着每步更新矩阵的最大拉伸大约是 \(0.02\)。

这是 Muon 和 Adam 最不一样的地方。Adam 用二阶矩把每个元素的步长归一化，元素和元素之间互不相关。Muon 用一次矩阵正交化，把「左奇异方向 × 右奇异方向」这组基上的步长一起拉平。

---

## 2. 算法

博客正文的定义可以写成：

\[
\begin{aligned}
M_t &= \mu M_{t-1} + G_t \\
O_t &= \mathrm{NewtonSchulz5}(M_t) \\
W_t &= W_{t-1} - \eta\, O_t
\end{aligned}
\]

下标 \(t\) 是训练步。每一行对应上面的三步。

| 符号 | 含义 |
| --- | --- |
| \(W_t\) | 第 \(t\) 步之后的权重矩阵，也就是这一步要更新的隐藏层参数。\(W_{t-1}\) 是更新前的权重。 |
| \(G_t\) | 第 \(t\) 步的梯度矩阵，\(G_t = \nabla_W \mathcal{L}_t(W_{t-1})\)。形状和 \(W\) 相同。 |
| \(M_t\) | 第 \(t\) 步的动量矩阵。它是过去梯度的滑动累积，形状也和 \(W\) 相同。\(M_0 = 0\)。显存里只存这一份，和 SGD-momentum 一样。 |
| \(\mu\) | 动量系数，标量，范围 \([0, 1)\)。越接近 1，历史梯度留得越久。 |
| \(\mathrm{NewtonSchulz5}(M_t)\) | 对动量矩阵做 5 步 Newton-Schulz 迭代，输出一个近似半正交的矩阵。 |
| \(O_t\) | 正交化之后的更新矩阵。真正拿去改权重的是它，不是 \(G_t\)，也不是 \(M_t\)。 |
| \(\eta\) | 学习率，标量。方形矩阵上，它大约就是 \(O_t\) 被乘上之前、这一步更新的谱范数。 |

第一行是 SGD 的动量累积：新动量 = 旧动量打折 + 当前梯度。第二行是 Muon 多出来的后处理。第三行是把更新写回权重。Newton-Schulz 不增加优化器状态。

博客后半说，他们试下来 **Nesterov 形式的动量**每次都略好于普通 heavy-ball，所以公开实现把 Nesterov 当成默认。参考实现里的具体写法是 EMA，再做一次 Nesterov lookahead（\(\beta = 0.95\)）：

\[
\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta)\, G_t \\
U_t &= \beta M_t + (1-\beta)\, G_t
       = \beta^2 M_{t-1} + (1-\beta^2)\, G_t \\
O_t &= \mathrm{NewtonSchulz5}(U_t) \\
O_t &\leftarrow O_t \cdot \sqrt{\max\!\left(1,\ \frac{n}{m}\right)} \\
W_t &= W_{t-1} - \eta\, O_t
\end{aligned}
\]

对应代码是：

```python
momentum.lerp_(grad, 1 - beta)          # M = β M + (1-β) G
update = grad.lerp(momentum, beta)      # U = (1-β) G + β M     Nesterov
update = zeropower_via_newtonschulz5(update, steps=5)
update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
param.add_(update, alpha=-lr)
```

`lerp_(other, w)` 的含义是 `out = (1-w) * self + w * other`。

第三行那个平方根**不在博客正文的定义里**，在博客链接的参考实现里。它的作用是把更新的元素典型大小对齐到 \(1/\sqrt{\mathrm{fan\_in}}\)：

- 正交化之后，半正交矩阵的奇异值大约都是 1。形状为 \(n \times m\)、\(n \ge m\) 时，Frobenius 范数大约是 \(\sqrt{m}\)，元素 RMS 大约是 \(1/\sqrt{n}\)。
- 乘上 \(\sqrt{n/m}\) 之后，RMS 变成 \(1/\sqrt{m}\)。
- PyTorch 的 `nn.Linear.weight` 是 `(out, in)`，最后一维就是 fan-in。卷积核先把后三维展平，同样变成 `(out_channels, fan_in)`。
- 宽矩阵（行数少于列数）乘完已经是 \(1/\sqrt{\mathrm{fan\_in}}\)，所以因子取 \(\max(1, n/m)\)，此时就是 1。

方形层上这个因子是 1，学习率就还是谱范数。又高又瘦的层（比如 MLP 的 up projection）会被放大，避免「正交矩阵的元素 RMS 跟着行数变小」。

动量放在正交化**之前**。先让原始梯度按大小加权、把噪声平均掉，再对平均后的方向做正交化。反过来（先把每个 mini-batch 梯度正交化，再做动量）是 Orthogonal-SGDM 的顺序，博客说实验上更差：每一步的梯度大小在正交化时就被丢掉了，动量只能去平均一串已经失去尺度的矩阵。

---

## 3. 「正交化」精确指什么

博客写的目标是

\[
\mathrm{Ortho}(G)
  = \arg\min_O \Big\{\ \|O-G\|_F
     :\ O^\top O = I \ \text{或}\ OO^\top = I \Big\}
\]

也就是 Frobenius 范数下，离 \(G\) 最近的半正交矩阵。

- \(G\) 是高矩阵（行 ≥ 列）时，约束取 \(O^\top O = I\)：列向量标准正交
- \(G\) 是宽矩阵时，约束取 \(OO^\top = I\)：行向量标准正交

它的解就是极因子 \(UV^\top\)。奇异值为 0 的方向留在 0，所以结果是半正交，不是硬凑出一个满秩旋转。

同一件事还可以从「谱范数下的最速下降」来看，这是 Jeremy Bernstein 在 Muon 出现之前几个月一直在讲的观点，博客的致谢里点了这件事。

损失在当前点的线性近似是 \(\langle G, \Delta \rangle = \mathrm{tr}(G^\top \Delta)\)。在谱范数约束 \(\|\Delta\|_2 \le 1\)（最大奇异值不超过 1）下，让损失下降最多的那一步是

\[
\Delta^\star = -UV^\top
\]

von Neumann 迹不等式给出上界：\(\mathrm{tr}(G^\top \Delta) \le \sum_i \sigma_i(G)\,\sigma_i(\Delta)\)。谱范数把每个 \(\sigma_i(\Delta)\) 限制在 1 以内，上界在 \(\Delta\) 取 \(G\) 的极因子时取到。直觉是：谱范数只限制「最大的那一个方向能走多远」。最速下降把这个预算用满，并且**每一个有梯度的方向都用满**，而不是把预算全部堆到最大奇异方向上。

所以 Muon 的一步，大约就是「谱范数不超过 \(\eta\) 的最速下降」，前面再套了动量。

---

## 4. Newton-Schulz 在做什么

直接对 \(G\) 做 SVD 再丢掉 \(S\)，数学上就是 \(\mathrm{Ortho}(G)\)，但是太慢。Newton-Schulz 只用矩阵乘法，近似同一个东西，并且可以稳定地跑在 bfloat16 里。

博客给出的迭代（系数已经是调过的那组）：

```python
def newtonschulz5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps)          # Frobenius 范数
    if G.size(0) > G.size(1):
        X = X.T                    # 让后面的 Gram 矩阵落在较短的那一侧
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X
```

### 4.1 一步迭代只改奇异值

设当前矩阵的 SVD 是 \(X = USV^\top\)。一步更新是

\[
\begin{aligned}
X'
  &= aX + b(XX^\top)X + c(XX^\top)^2 X \\
  &= \big(aI + b\, XX^\top + c\, (XX^\top)^2\big)\, X \\
  &= U\,(aS + bS^3 + cS^5)\, V^\top
\end{aligned}
\]

推导里用了 \(XX^\top = US^2U^\top\)，所以 \(U\) 和 \(V\) 原样留下来，对角线上的每个奇异值 \(\sigma\) 被同一个多项式替换：

\[
\varphi(x) = ax + bx^3 + cx^5
\]

做 \(N\) 步就是把 \(\varphi\) 复合 \(N\) 次，作用在每个奇异值上：

\[
X^{(N)} = U\, \varphi^{\circ N}(S)\, V^\top
\]

想让结果趋向 \(UV^\top\)，需要两件事：

1. 一开始每个奇异值都在 \([0,1]\) 里
2. 对这个区间里的 \(x\)，\(\varphi\) 反复迭代之后趋向 1

第一件用 Frobenius 归一化解决。\(\|G\|_F^2 = \sum_i \sigma_i^2\)，所以每个 \(\sigma_i \le \|G\|_F\)，归一化之后最大奇异值 ≤ 1。这个缩放不改变正交化的目标，因为正的常数倍会被 \(\mathrm{Ortho}\) 吃掉。归一化只是为了把奇异值送进多项式的收敛区间。

第二件是选系数。\(\varphi\) 是奇函数，负奇异值（符号实际上收在 \(U,V\) 里）不会被这套迭代弄乱。\(\varphi(0)=0\)，精确为 0 的奇异值保持为 0，迭代不会无中生有造出新方向。

### 4.2 转置是为了省 FLOPs

若 \(G\) 是 \(n \times m\) 且 \(n > m\)，先转置，让行数 ≤ 列数。循环里：

- \(A = XX^\top\) 是较短一侧的 Gram 矩阵，边长是 \(m\) 而不是 \(n\)
- \(B = bA + c A^2\) 也是 \(m \times m\)
- \(X \leftarrow aX + BX\)

每步的 matmul FLOPs 是 \(2(2nm^2 + m^3) = 4nm^2 + 2m^3\)。方形时 \(m=n\)，这就是 \(6n^3\)。博客致谢里写了：Bernstein、You、Cesista 把最初实现的 \(6nm^2\) 降到了这个数。不转置的话，三次方项会落在较长的那一维上。

### 4.3 为什么能用 bfloat16

循环里只有 matmul、加法和开头一次范数。没有矩阵求逆，也没有四次方根。Shampoo 实现里常用的 coupled Newton（求逆四次方根）至少要 float32 才数值稳定，在新 GPU 上比 bfloat16 matmul 慢一截。这是博客放弃那条路线、留下 Newton-Schulz 的原因。

---

## 5. 系数为什么是 (3.4445, -4.7750, 2.0315)

先看一组能工作的基线：\((a,b,c) = (2,\ -1.5,\ 0.5)\)，也就是

\[
\varphi(x) = 2x - 1.5 x^3 + 0.5 x^5
\]

它把 \((0,1]\) 收向 1，但是慢。慢在原点附近：\(\varphi'(0) = a\)。\(x\) 很小的时候 \(\varphi(x) \approx ax\)，每一步只是把小奇异值乘上 \(a\)。\(a=2\) 时，5 步大约放大 \(2^5 = 32\) 倍。

调系数的目标是：**把 \(a = \varphi'(0)\) 尽量做大**，这样小奇异值爬得更快、5 步就够用。约束是迭代的极限要落在 \([1-\varepsilon,\ 1+\varepsilon]\) 里。博客的实验结论是 \(\varepsilon\) 放到大约 0.3，损失曲线基本不受影响。于是约束收成

\[
\lim_{N\to\infty} \varphi^{\circ N}(x) \in [0.7,\ 1.3]
  \qquad \text{对所有 } x \in (0,1]
\]

他们用一个临时的梯度法解这个约束优化，得到 \((3.4445,\ -4.7750,\ 2.0315)\)。\(a \approx 3.44\)，5 步在原点附近的放大倍数大约是 \(3.44^5 \approx 485\)，比基线的 32 大一个数量级。

这组系数**不会**把每个奇异值都钉死在 1。极限是一个来回振荡的小区间，大致在 0.7 和 1.1 附近，仍在 \([0.7, 1.3]\) 里面。参考实现的注释写得更直白：5 步之后得到的是 \(US'V^\top\)，\(S'\) 的对角大约散布在 \([0.5, 1.5]\)，相对真正的 \(UV^\top\) 不伤害训练。

下面这张表是 \(\varphi\) 迭代 5 步的结果，用来对照博客里的 Figure 3 / Figure 4。调过的多项式在小 \(x\) 上明显更陡。

| 初始奇异值 | 基线 \((2,-1.5,0.5)\) 五步后 | 调参 \((3.4445,-4.775,2.0315)\) 五步后 |
| --- | --- | --- |
| 0.001 | 0.032 | 0.47 |
| 0.01 | 0.31 | 0.70 |
| 0.05 | 0.96 | 0.76 |
| 0.1 | 1.00 | 0.71 |
| 0.5 | 1.00 | 0.77 |
| 1.0 | 1.00 | 0.70 |

读表时注意：调参列在 5 步时还在振荡，所以 0.5 和 1.0 不会正好停在 1，它们落在大约 0.7–1.2。基线已经收敛，所以停在 1，但 0.01 这种小方向只被抬到 0.31。Muon 在意的是后一种方向。

三阶、七阶多项式他们也试过，墙钟开销没有再降下来，所以保持五次多项式、固定 5 步。

真正接近 0 的奇异值（比如归一化之后是 \(10^{-6}\)）五步仍然抬不起来：\(485 \times 10^{-6}\) 还是 \(10^{-3}\) 量级。正交化放大的是「小、但还没小到数值噪声」的方向。

---

## 6. 计算开销

Newton-Schulz 之前，Muon 就是 SGD-momentum，优化器状态只有一份动量，和 SGDM 一样。没有 Adam 的二阶矩，更没有 Shampoo 的左右预条件矩阵。

额外 FLOPs 只来自 NS。每个 \(n \times m\) 的参数（设 \(m \le n\)），\(T\) 步的上界是 \(6T\, nm^2\)（方形时取等）。一层线性层做一次前向加反向，本身是 \(6nmB\) 次 FLOPs：前向、对激活的梯度、对权重的梯度，各 \(2nmB\)，\(B\) 是这一步穿过该层的 token 数。

两者相除：

\[
\frac{T \cdot 6nm^2}{6nmB} = \frac{Tm}{B}
\]

博客因此说：**Muon 的 FLOP 开销最多是 \(Tm/B\)**。\(m\) 是模型宽度，\(B\) 是 batch 里的 token 数，\(T\) 一般是 5。

| 场景 | \(m\) | \(B\) | \(Tm/B\) |
| --- | --- | --- | --- |
| 当时的 NanoGPT speedrun | 768 | 524288 | \(5 \times 768 / 524288 \approx 0.7\%\) |
| Llama 405B 的公开 batch | 16384 | \(1.6\times 10^7\) | \(5 \times 16384 / 1.6\times 10^7 \approx 0.5\%\) |

语言模型训练里 batch token 数远大于宽度，所以正交化相对前向反向可以忽略。Muon 每步的墙钟时间仍然略慢于 AdamW（内核、显存带宽、没有被上面这个 FLOP 比完全刻画的部分）。这个「略慢」在后面讨论证据时会用到。

---

## 7. 哪些参数用 Muon

Muon 的输入必须是矩阵。博客的用法：

| 参数 | 优化器 |
| --- | --- |
| 隐藏层线性层的权重（Attention 的投影、MLP） | Muon |
| 卷积核 | 先把后三维展平变成矩阵，再 Muon |
| Embedding、最终 logits 头 | AdamW |
| 偏置、Norm 的标量 / 向量 | AdamW |

嵌入和头即使形状是二维，也不要交给 Muon。

嵌入层可以从 modular norm（Large et al. 2024，博客参考文献 11）理解：token 嵌入的更新是稀疏的，一个 step 里只有 batch 中出现的那些行有梯度。把整张嵌入矩阵拿去正交化，会把所有 token 行耦合进同一次谱范数更新，和这种稀疏结构不一致。modular norm 本来就把嵌入和隐藏层放在不同的范数里度量。

输出头没有同样的理论理由。博客明确说，头也走 AdamW 是实验结论，不是从那套理论推出来的。

还有一条实验结论：Q、K、V 要**分开**做正交化。如果实现里把 QKV 拼成一个线性层，Muon 会把三者看成一个算子，奇异向量在 Q/K/V 之间混合。拆开之后，每个投影各自得到一次谱范数大约为 \(\eta\) 的更新。这是 Vlado Boza 的实验结果。

---

## 8. 和以前几种优化器的关系

### 8.1 去掉累积的 Shampoo

Shampoo（Gupta et al. 2018）对每个权重维护两个预条件矩阵，沿左右两侧累积：

\[
L_t = L_{t-1} + G_t G_t^\top, \qquad
R_t = R_{t-1} + G_t^\top G_t
\]

\[
W \leftarrow W - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4}
\]

Bernstein & Newhouse (2024) 指出：如果**不做累积**，每步直接用当前梯度自己，\(L = GG^\top\)、\(R = G^\top G\)，那么

\[
\begin{aligned}
(GG^\top)^{-1/4} G (G^\top G)^{-1/4}
  &= (US^2U^\top)^{-1/4}\,(USV^\top)\,(VS^2V^\top)^{-1/4} \\
  &= (US^{-1/2}U^\top)\,(USV^\top)\,(VS^{-1/2}V^\top) \\
  &= UV^\top
\end{aligned}
\]

正好是正交化梯度。再把动量放在正交化前面，就回到 Muon。差别在计算：Shampoo 那条路要做逆四次方根，Muon 用 Newton-Schulz，墙钟和 FLOPs 都更低，并且可以 bfloat16。

因此动量关掉的 Muon，可以看成「瞬时的、不累积统计量的 Shampoo」。Adam 是在累积二阶矩，Shampoo 是在累积左右 Gram 矩阵；Muon 两边都不累积，每步只看动量缓冲里那一个矩阵的形状。

### 8.2 Orthogonal-SGDM

Tuddenham et al. (2022) 用 SVD 正交化梯度，**然后**对正交化结果做动量，再拿动量当更新。和 Muon 的两点差别：

1. 动量和正交化的顺序相反。Muon 把动量放在前面，实验更好。
2. 正交化用 SVD。Muon 用 Newton-Schulz。

他们自己最好的实验设置里，这个方法不如调好的普通 SGD-momentum。博客用这一点解释为什么那篇论文之前很少被引用。

### 8.3 Stochastic spectral descent / RMSspectral

Carlson et al. (2015, 2016) 更早用 SVD 做正交化更新，叫做 stochastic spectral descent，并且会再乘上核范数来缩放。RMSspectral 把这个想法和 RMSprop 混合，并用随机 SVD 近似正交化。相对 Muon：正交化走的是 SVD 变体，而且没有动量。博客的结论是，要拿到最好的实验效果，动量是需要的。

这一小节是博客在 2025-07-12 补上的。

---

## 9. 博客里的实验数字

这些数字都是 2024 年 12 月写作时的记录，任务是「把训练推进到某个固定指标要用多少 GPU 时间」。

- CIFAR-10 训到 94% 准确率：3.3 A100 秒降到 2.6 A100 秒
- NanoGPT speedrun，FineWeb 上验证损失到 3.28：切换到 Muon 把记录加快 1.35 倍（2024-10-15 那次破纪录）
- 往大里走，774M 和 1.5B 上加速还在
- 1.5B Transformer 在 HellaSwag 上达到 GPT-2 XL 的水平：Muon 用 10 个 8×H100 小时，调过的 AdamW 用 13.3 小时

Figure 1 比的是 sample efficiency（同样的数据看谁损失降得快），Figure 2 比的是墙钟。Figure 3 是调过参的 Muon 和 AdamW 在一次较短的 1.5B 训练上的对比。日志在 [modded-nanogpt 的 records](https://github.com/KellerJordan/modded-nanogpt) 里。

---

## 10. 作者为什么强调「竞技任务」

博客后半不是在讲算法，是在讲优化器论文的证据标准。作者的判断是：大量声称大幅超过 AdamW 的优化器没有被用起来，主要原因是 **AdamW 基线没有调够**。新方法看起来的巨大优势，经常是基线吃亏。

他提出的标准是：有条件的时候，新的训练方法应该在一个**有人在抢纪录的任务**上取胜。这同时堵住两条退路：

1. 竞技任务的基线是上一条纪录。任务热门的话，这条纪录通常已经被调过很多轮。
2. 就算上一条纪录其实没调好，社区还可以用标准方法把纪录抢回来。标准方法有现成的高性能实现；新方法通常每步更慢。只要存在一组超参能让 AdamW 的样本效率追上 Muon，把 Muon 换成 AdamW 就会直接成为新的墙钟纪录。

Muon 的主要证据是 NanoGPT speedrun。2024-10-15 换成 Muon 之后速度提高 35%，并且在随后 12 次破纪录里一直被留用，这 12 次来自 7 个不同的人。Muon 每步比 AdamW 慢，所以它能留下，说明在这个小模型设定里，没有人找到一组让 AdamW 同样样本效率、从而靠墙钟反超的超参。

这套论证的范围，作者自己限在「至少对小语言模型的这种训练」。博客结尾的三个开放问题，写作时他没有答案：

- 能不能扩到 20B 以上、1T token 以上
- 大规模 GPU 集群上，Newton-Schulz 本身怎么切分。参考实现的多卡版本是把**不同的矩阵**分给不同 rank 做正交化，再 AllGather 参数，不是把一个大矩阵的 NS 切开
- 预训练以外，微调和强化学习上还是否成立

---

## 11. 读博客时容易混在一起的几件事

**正交化改的是奇异值，不是把权重矩阵变成正交矩阵。** 被正交化的是这一步的更新 \(G\)（或动量缓冲），参数 \(W\) 本身可以是任意矩阵。下一步 \(W \leftarrow W - \eta O\)，\(O\) 才近似半正交。

**归一化不是学习率。** 除以 \(\|G\|_F\) 只为了把奇异值送进 \([0,1]\)。真正的步长是外面的 \(\eta\)，方形层上它大约等于更新的谱范数。

**5 步之后奇异值不是精确的 1。** 系数是为了让小奇异值爬得快，故意允许极限落在 \([0.7, 1.3]\)。看损失的话这点误差可以接受。

**Muon 不替换整个优化器。** 标量、向量、嵌入、输出头仍用 AdamW。只把隐藏层矩阵换掉，是这个方法的一部分，不是实现上的省略。

**高条件数是动机，谱范数最速下降是另一条动机。** 前者来自作者对 Transformer 更新的观察：更新几乎低秩，正交化把 rare directions 抬起来。后者来自 Bernstein & Newhouse 对 Shampoo 的分析和谱范数最速下降：在「最大奇异值 ≤ 1」的约束下，\(UV^\top\) 是下降最快的方向。两条都指向同一步更新。
