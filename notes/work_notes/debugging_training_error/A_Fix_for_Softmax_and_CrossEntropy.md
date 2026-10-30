# 概述

论文原文（OCR 版）：[A Fix for Softmax and Cross-Entropy](../../../markdowns/papers/A%20Fix%20for%20Softmax%20and%20Cross-Entropy.pdf_by_PaddleOCR-VL-1.6.md)

这篇论文没有提出新的学习算法，它做的是**数值实现层面的修补**：标准 softmax / log-softmax / cross-entropy 在有限精度下有两个 bug，作者把它们定位出来、给出代数等价的改写，并解释这两个 bug 会怎样通过 Adam 放大成 loss 尖峰、蒸馏漂移、以及 logit margin 的平衡点。

本文档的目标是把论文里"跳步"的推导补齐。核心结论其实只有一个，后面所有内容都是它的推论：

> **标准实现把"一个极小量与 1 相加"和"两个几乎相等的量相减"这两类会丢失有效位（cancellation / absorption）的运算，放在了整条计算链的关键位置上。**

其中最容易看不懂的两处，我单独做了完整推导：

- **§2.2**：精度悬崖 $c_d \approx 5.5/16.6/36.7$ 这些数字是怎么算出来的（答案是 $c_d = p\ln 2$，$p$ 是有效位数）。
- **§3.2–3.5**：式 (9) 那一串 $\delta \to d \to s \to u$ 的变换为什么成立，以及在防什么。

> **如果正文的公式跟不下来**：直接跳到文末的「**附录 A：从零开始——把它读成一道算术题**」。那一节不要求会微积分，从 softmax 的定义讲起，全部用具体数字走一遍，再回来看正文会顺很多。

> **如果想补浮点数本身的底子**：看文末的「**附录 B：浮点数基础**」。它从 IEEE 754 的位布局讲起，把附录 A 里反复使用但没有解释的「台阶」「半台阶」「有效位数 $p$」「$1+x$ 被吞掉」逐条追到根上，最后给出一张「本文档每个魔法数字的出处」对照表。

---

# 零、记号与两个前置事实

| 符号 | 含义 |
| --- | --- |
| $\mathbf z \in \mathbb R^K$ | 一行 logits（一个样本） |
| $t$ | 硬标签的目标类 |
| $\mathbf p$ | 目标分布（硬标签时为 one-hot $e_t$；蒸馏时 $\mathrm{softmax}(\mathbf z_T)$） |
| $\mathbf q=\mathrm{softmax}(\mathbf z)$ | 模型输出概率 |
| $\mathcal L$（Loss） | 要最小化的目标值；本文一律写「Loss」，论文记作 $\mathcal L$ |
| $m$ | logit margin，定义见 §1.4 |
| $c_d$ | 精度悬崖（precision cliff），$d$ 表示精度类型 |
| $p$ | 尾数（有效位）位数：fp32 24、fp64 53、bf16 8 |
| $u=2^{-p}$ | 1.0 附近的半个 ulp，即 unit roundoff |
| $\epsilon$ | Adam/AdamW 的分母稳定项 |

## 事实 1：浮点数的两个"精度"不是一回事

- **动态范围**由指数位决定。fp32 与 bf16 的指数位都是 8 位，所以两者的可表示范围几乎一样（约 $10^{-38}$ 到 $3\times10^{38}$）。
- **有效位数**由尾数位决定。bf16 只有 8 位有效数字（相对精度 $2^{-8}\approx 0.4\%$），fp32 有 24 位。

这解释了后面一个常见困惑：**bf16 里 $e^{-m}$ 在 $m=27$ 时约 $10^{-12}$，完全表示得出来**（没下溢），它只是"加到 1.0 上完全无法改变 1.0"。所以 Softmax Collapse 不是溢出/下溢问题，而是**尾数不够**的问题。

## 事实 2：$1+x$ 何时会被舍入成 $1$

在 1.0 附近，相邻浮点数的间距是 $\mathrm{ulp}(1)=2^{1-p}$，其中 $p$ 是有效位数（尾数位）。采用就近舍入（round-to-nearest）时，只要

$$
0 \le x < 2^{-p}=u,
$$

$1+x$ 就会被舍入回 $1.0$。这条规则是 §2.2 的全部内容。

---

# 一、地基：为什么交叉熵的梯度是 $\mathbf q-\mathbf p$

## 1.1 定义

$$
\mathcal L(\mathbf z,\mathbf p)=-\sum_k p_k\log \mathrm{softmax}(\mathbf z)_k,
\qquad \log\mathrm{softmax}(\mathbf z)_k = z_k-\mathrm{LSE}(\mathbf z),\quad \mathrm{LSE}(\mathbf z)=\log\sum_i e^{z_i}.
$$

## 1.2 求导

$$
\frac{\partial \log\mathrm{softmax}(\mathbf z)_k}{\partial z_j}=\delta_{kj}-q_j,
$$

### 先把 $\delta_{kj}$ 认下来

**$\delta_{kj}$ 是克罗内克 δ（Kronecker delta），一个「开关」**：

$$
\delta_{kj}=\begin{cases}1,&k=j\\[2pt] 0,&k\ne j\end{cases}
$$

它就是单位矩阵 $\mathbf I$ 的第 $(k,j)$ 项，也就是编程里的 `k == j`。$K=3$ 时排成矩阵：

| $\delta_{kj}$ | $j=0$ | $j=1$ | $j=2$ |
| --- | --- | --- | --- |
| $k=0$ | 1 | 0 | 0 |
| $k=1$ | 0 | 1 | 0 |
| $k=2$ | 0 | 0 | 1 |

（这正是 A.3 里用的 $\mathbf 1[k=j]$。**两者完全等价**：$\delta_{kj}$ 是数学记号，$\mathbf 1[\cdot]$ 是编程记号，本文档两种都用了。）

**两个下标各指什么**：$k$ 是「第几个类的 log-prob」（在 §1.1 的求和里被 $p_k$ 加权），$j$ 是「对哪个 logit 求导」（即最终梯度 $\mathbf g$ 的下标）。

### 它为什么出现在这里：两项各自的来源

$\log\mathrm{softmax}(\mathbf z)_k=z_k-\mathrm{LSE}(\mathbf z)$ 只有两项，对 $z_j$ 分别求导：

| 项 | 求导结果 | 有没有 $\delta$ |
| --- | --- | --- |
| $z_k$ | $j=k$ 时是 $1$，$j\ne k$ 时是 $0$ | **有**：$\delta_{kj}$ |
| $-\mathrm{LSE}(\mathbf z)=-\log\sum_i e^{z_i}$ | $\dfrac{\partial}{\partial z_j}\log\sum_ie^{z_i}=\dfrac{e^{z_j}}{\sum_ie^{z_i}}=q_j$，对每个 $j$ 都一样 | 没有：$-q_j$ |

一句话：**$\delta_{kj}$ 记录「被求导的那一项是不是求导变量本身」；$-q_j$ 是 LSE 对所有 logit 都会给出的那份「公共」导数。** 相减正好是「本类自己的 1」减去「所有类共享的 $q_j$」。

于是后面那一步只用得到 $\delta$ 的**唯一一条性质**：

$$
\sum_k p_k\,\delta_{kj}=p_j
\qquad(\text{只有 }k=j\text{ 的那一项留下来})
$$

代入：

$$
g_j=\frac{\partial \mathcal L}{\partial z_j}
=-\sum_k p_k(\delta_{kj}-q_j)
=-p_j+q_j\underbrace{\sum_k p_k}_{=1}
=q_j-p_j .
$$

硬标签 $\mathbf p=e_t$（one-hot）时退化为

$$
g_j=q_j-\mathbf 1[j=t],
\qquad\text{即}\qquad
g_t=q_t-1 ,\quad g_j=q_j\ (j\ne t).
$$

## 1.3 零和性质 = 平移不变性

$$
\sum_j g_j=\sum_j q_j-\sum_j p_j=1-1=0 .
$$

这个恒等式不是巧合：$\mathbf z\mapsto\mathbf z+c\mathbf 1$ 不改变 $\mathrm{softmax}$，所以 Loss 对整体平移不变，梯度必须与 $\mathbf 1$ 正交。**后面所有"梯度不再零和"的问题，本质都是这条不变性在浮点下被破坏。**（[Delta-matching 笔记](./Delta-matching.md) 里 softmax 反向的 zero-row-sum 是同一件事在注意力场景下的版本。）

## 1.4 目标 logit 最大时的闭式（后面反复用）

**标题里的「闭式」是什么意思**

**闭式（closed form）＝ 能用有限个基本运算直接写出来的公式**：把数字代进去就能算出结果，不需要迭代、不需要解方程、不需要数值近似。

对照三种「不是闭式」的情形：

| 不是闭式的类型 | 例子 | 为什么 |
| --- | --- | --- |
| 隐式，要解方程 | §5.1 的 $\dfrac{\lvert g_i\rvert}{\lvert g_i\rvert+\epsilon}=\lambda\lvert\theta_i\rvert$ | 得先解出 $\lvert g_i\rvert$ 才算完；解出来（§5.3 的 $\lvert g_i\rvert=\frac{\epsilon\lambda\lvert\theta_i\rvert}{1-\lambda\lvert\theta_i\rvert}$）才变成闭式 |
| 只看得到迭代过程 | Newton–Schulz 求正交化（[muon_blog.md](../optim/muon/muon_blog.md)）、解 $x=e^{-x}$ | 只能逼近，没有有限步的直接表达式 |
| 没有初等原函数 | $\int_0^x e^{-t^2}\,dt$ | 写不出初等闭式，只能用 `erf` 这类「新函数」命名它 |

**这一节为什么叫「闭式」**：一般情况下 $\mathbf q=\mathrm{softmax}(\mathbf z)$ 要对 $K$ 个类逐个求指数再归一化；但一旦 $t=\arg\max$，所有要用的量都能用**一个标量 $s$** 直接写出来，$K$ 从公式里消失了：

$$
\mathbf z\ \longmapsto\ s\ \longmapsto\ \big(q_t,\ q_j,\ \mathcal L_t,\ g_t\big)
$$

一个输入、一个中间量、四条公式——这就是本节给出的闭式。

**⚠️ 闭式 ≠ 精确。** 闭式只保证「公式已经写完」，代入浮点照样要舍入。论文的核心恰恰是：**两个都是闭式的表达式在实数上完全相等，在 fp32 里行为天差地别**（本节末尾那张对照表就是这个意思）。

> 相关术语：与闭式相对的是**数值解**（numerical solution，靠迭代逼近）和**隐式表达**（implicit，把关系写成方程而不解出来）。「解析解」（analytic solution）大体等同于闭式，但用法更宽。

**margin**

设 $t=\arg\max$，记非目标类的"总质量"为

$$
s:=\sum_{j\ne t}e^{z_j-z_t}=\sum_{j\ne t}\frac{q_j}{q_t}.
$$

**这就是 margin 的指数**：由 $m=z_t-\log\sum_{j\ne t}e^{z_j}$（论文式 2）立刻有

$$
m=-\log\sum_{j\ne t}e^{z_j-z_t}=-\log s
\qquad\Longleftrightarrow\qquad
s=e^{-m}.
$$

于是分母（减最大值之后）为

$$
D=\sum_i e^{\tilde z_i}=1+s=1+e^{-m},
$$

概率与 Loss 变成

$$
q_t=\frac{1}{1+s},\qquad q_j=\frac{e^{z_j-z_t}}{1+s},\qquad
\mathcal L_t=\log(1+s)=\log(1+e^{-m}).
$$

$m$ 可以为负（模型不自信时 $s>1$），此时 $s=e^{-m}>1$、$\mathcal L_t> \log 2$，公式依然正确。

**三种等价写法**（论文式 3 的来源）：

$$
g_t=q_t-1=\frac{1}{1+s}-1=\frac{1-(1+s)}{1+s}=-\frac{s}{1+s}=-\frac{e^{-m}}{1+e^{-m}} .
$$

注意这里有两个代数上完全相等、浮点上行为天差地别的表达式：

| 写法 | 计算过程 | 浮点行为 |
| --- | --- | --- |
| $q_t-1$（框架标准做法） | 先算 $q_t=\frac{1}{1+s}$，再减 1 | 当 $s<u$ 时 $q_t$ 舍入为 1，$1-1=0$ |
| $-\dfrac{s}{1+s}$（论文修法） | 分子直接是 $s$ | 分母舍成 1.0 只带来 $\approx0.5$ ulp 的**乘性**误差，结果 $\approx -s$，不会归零 |

这就是全文的核心洞察：**不是让 $q_t$ 更准，而是换一个不出现"大数减小数"的表达式。**

---

# 二、Softmax Collapse：精度悬崖是怎么算出来的

## 2.1 现象

模型已经记住训练集后，margin $m$ 持续增长。当 $m$ 超过某个阈值，标准实现里 $q_t$ 变成**恰好 1.0**，于是

- 前向：$\mathcal L_t=\log(1+s)$ 因 $1+s$ 舍入成 1 而变成 $\log 1=0$；
- 反向：$g_t=q_t-1=1-1=0$；
- 但非目标梯度 $g_j=\frac{e^{z_j-z_t}}{1+s}$ 的**分子没有加 1**，所以依然是正的小数。

结果：只有目标类那一项被抹掉，其余 $K-1$ 项保留，

$$
\sum_k g_k=\sum_{j\ne t}q_j=\frac{s}{1+s}=\frac{e^{-m}}{1+e^{-m}}>0 .
$$

论文式 (4) 就是这个式子。**梯度总和不等于零了**，而且偏离量正好是被抹掉的那一份。

### ⚠️ $\dfrac{s}{1+s}$ 与 $e^{-m}$ 不是同一个数

上面那条式子的右端，在两种读法下结果不同：

| 读法 | 分母取什么 | 结果 | 与 $e^{-m}$ 的关系 |
| --- | --- | --- | --- |
| **代数真值** | $1+s=1+e^{-m}$ | $\dfrac{e^{-m}}{1+e^{-m}}=e^{-m}\big(1-e^{-m}+\cdots\big)$ | **近似**，相对误差 $e^{-m}$ |
| **实现实际算出的** | 已被舍成 $1.0$ 的分母 | $\dfrac{e^{-m}}{1.0}=e^{-m}$ | **精确**（相对这个被舍过的分母而言） |

所以两件事要分开说：

- 「**实现算出来的残差 $=e^{-m}$**」——这是精确的，因为分母确实已经是 $1.0$；
- 「**$\dfrac{s}{1+s}=e^{-m}$**」——这是**近似**，不是恒等式。

这个近似在本文关心的区域里够用：塌缩意味着 $e^{-m}<u$，于是两者之差 $\dfrac{e^{-2m}}{1+e^{-m}}<u^2$（fp32 是 $3.6\times10^{-15}$），比残差本身（$\sim u=6\times10^{-8}$）小 7 个数量级。**所以下文一律写 $e^{-m}$，但读的时候要知道它是「塌缩后实现给出的值」，不是一个代数恒等式。**

## 2.2 悬崖阈值 $c_d$ 的推导

标准实现的链路上，$1+s$ 是以 fp32（或 bf16/fp64）计算的。由事实 2：

$$
1+s \text{ 舍入为 } 1.0 \iff s=e^{-m}<2^{-p}
\iff -m<-p\ln 2
\iff m>p\ln 2 .
$$

于是

$$
\boxed{c_d = p\ln 2}
$$

| dtype | 有效位数 $p$ | $u=2^{-p}$ | $c_d=p\ln2$ | 论文值 |
| --- | --- | --- | --- | --- |
| bf16 | 8 | $3.91\times10^{-3}$ | 5.545 | **5.5** |
| fp16（论文未涉及） | 11 | $4.88\times10^{-4}$ | 7.624 | — |
| fp32 | 24 | $5.96\times10^{-8}$ | 16.636 | **16.6** |
| fp64 | 53 | $1.11\times10^{-16}$ | 36.736 | **36.7** |

三个数字完全对上，所以"精度悬崖"没有神秘之处：**它就是 1.0 的半个 ulp 取对数**。bf16 是 5.5 而不是别的原因也很清楚——bf16 只有 7 位显式尾数（$p=8$），比 fp32 少 16 位，悬崖就低了 $16\ln 2\approx11.1$。

> 与 [Grokking_or_Glitching 笔记](./Grokking_or_Glitching.md) 里 "float32 阈值 $23\ln 2\approx16$" 的差异：那篇用的是 max 与次大 logit 的**间隔**在另一套舍入模型下的严格界，本篇用的是 margin（对其余类做 log-sum-exp）。两者度量对象不同，数值都落在 16–17，指同一现象。差别只在常数上，量级一致。

## 2.3 为什么"绝对值误差相同"却不可接受

两种写法的**绝对**误差都是 $\sim u$（$6\times10^{-8}$）。问题在于被计算的量本身就小到 $10^{-8}$ 量级：

$$
\text{真值 } |g_t|=e^{-m},\quad \text{标准实现的绝对误差}\sim u
\quad\Longrightarrow\quad
\text{相对误差}\approx \frac{u}{e^{-m}} .
$$

$m$ 一旦超过 $c_d$，相对误差就爆到 100% 以上。这就是论文说"精度悬崖"而不是"精度略降"的原因：它是**相对误差的定性变化**，不是渐进变差。

## 2.4 单独 softmax 的反向也会中招

$\dfrac{\partial \mathrm{softmax}(\mathbf z)_i}{\partial z_j}=q_i(\delta_{ij}-q_j)$。取 $i=i_{\max}$：

$$
\frac{\partial q_{i_{\max}}}{\partial z_{i_{\max}}}=q_{i_{\max}}(1-q_{i_{\max}})\to 1\cdot 0=0,
\qquad
\frac{\partial q_{i_{\max}}}{\partial z_{j}}=-q_{i_{\max}}q_j\approx -q_j\ne 0 .
$$

即"最大那一项导数为零、其余非零"，破坏零和。论文 §2 末尾这句话的机理与 CE 完全相同，只是入口是 $q(1-q)$ 而不是 $q-1$。

## 2.5 修复：三条改动分别解决什么

### (a) log-softmax（论文式 5）

$$
\tilde z_k=\mathbf 1[k\ne i_{\max}](z_k-z_{i_{\max}}),\quad
m=-\mathop{\mathrm{LSE}}_{j\ne i_{\max}}\tilde z_j,\quad
\log\mathrm{softmax}(\mathbf z)_k=\tilde z_k-\mathrm{softplus}(-m).
$$

三个设计点，逐一说明：

1. **argmax 位置直接写成常数 $0$**（而不是 $z_k-z_{\max}$）。这样前向里 $\tilde z_{i_{\max}}$ 是**精确的 0**，$\exp$ 它得到精确的 1，且不引入任何依赖。
2. **求 LSE 时把 argmax 屏蔽掉**（填 $-\infty$），所以 $m=-\log\sum_{j\ne i_{\max}}e^{\tilde z_j}$。当 $i_{\max}=t$ 时这与式 (2) 的定义**完全一致**（此时 $\sum_{j\ne t}e^{z_j-z_t}=e^{-m}$）。换句话说：$m$ 是"除最大项之外所有项的对数和"的负数。
3. **用 $\mathrm{softplus}(-m)=\log(1+e^{-m})$ 而不是手写 $\log(1+\cdot)$**。库里的 softplus 在 $x\ll0$ 时直接返回 $e^x$（渐近分支），根本不构造 $1+e^{-m}$。

代数上与标准写法完全等价：$\sum_i e^{\tilde z_i}=1+e^{-m}$，所以 $\tilde z_k-\log(1+e^{-m})$ 就是标准结果。差别只在浮点路径。

> **并列最大值的鲁棒性**：$\mathbf z=[0,0,0]$ 时只有第一个被当作 argmax，其余两个 $\tilde z=0$，故 $m=-\log 2$，$\mathrm{softplus}(-m)=\log 3=\log K$，正确。

### (b) 硬标签 CE 为什么可以不求 argmax（论文式 6）

硬标签下 Loss 只依赖目标类 $t$，直接把式 (5) 里的 $i_{\max}$ 换成 $t$：

$$
m=-\mathop{\mathrm{LSE}}_{j\ne t}(z_j-z_t)=\log\frac{1}{\sum_{j\ne t}e^{z_j-z_t}},
\qquad
\mathcal L=\mathrm{softplus}(-m).
$$

**不需要 $t$ 是最大类**：若 $t$ 不是最大类，$m$ 会是负数，$\mathrm{softplus}(-m)=\log(1+e^{-m})$ 依然等于 $-\log\mathrm{softmax}(\mathbf z)_t$（因为 $e^{-m}=\sum_{j\ne t}e^{z_j-z_t}$ 与谁最大无关）。

### (c) 为什么 autodiff 会自动给出正确的目标类梯度（论文式 7 的关键）

这是最容易困惑的一步：**Loss 里根本没有"$z_t$ 自己"的项，$g_t$ 从哪来？**

因为 $t$ 槽被换成了常数 $0$ 而不是 $z_t-z_t$，所以

$$
\mathcal L=\log\Big(1+\sum_{j\ne t}e^{z_j-z_t}\Big)
$$

中 $z_t$ 只通过 $K-1$ 个差值 $z_j-z_t$ 出现。于是链式法则自动给出

$$
\frac{\partial \mathcal L}{\partial z_t}=-\sum_{j\ne t}\frac{\partial \mathcal L}{\partial z_j},
$$

即**目标类梯度被结构性地定义为"其余梯度之和的相反数"，零和是构造出来的，不依赖浮点运气**。展开就是

$$
g_j=\frac{e^{z_j-z_t}}{1+e^{-m}}=q_j,\qquad
g_t=-\sum_{j\ne t}g_j=-\frac{e^{-m}}{1+e^{-m}} .
$$

（若写成 $z_t-z_t$，前向仍得 0，但代码又要构造 $1+s$ 这个会被吸收的量，bug 原样回归。）

**一个更漂亮的视角**：在 $t=\arg\max$ 时，整个 $K$ 类交叉熵退化成一个标量函数

$$
m\ \longmapsto\ \mathcal L=\mathrm{softplus}(-m),\qquad
\frac{d\mathcal L}{dm}= -\sigma(-m)=-\frac{1}{1+e^{m}},
$$

其中 $\sigma$ 是 sigmoid。修复后的 $g_t=-e^{-m}/(1+e^{-m})=-\sigma(-m)$ 是**同一个标量函数的导数**。它随 $m$ 单调衰减到 0，但衰减方式是乘性的（$\propto e^{-m}$），永远不会因为"两个大数相减"而变成精确的 0。这才是修法的本质：**把减法换成饱和但不截断的非线性函数求值。**

## 2.6 手算论文的例子：$\mathbf z=[9,-9,-9]$、$t=0$

$$
m=z_0-\log(e^{z_1}+e^{z_2})=9-\log(2e^{-9})=18-\log2=17.3069,
$$
$$
s=e^{-m}=2e^{-18}=3.0462\times10^{-8},\qquad
\mathcal L=\log(1+s)=3.0462\times10^{-8}.
$$

- $17.31>c_{32}=16.64$，所以标准实现必然塌缩：$s=3.05\times10^{-8}<u=5.96\times10^{-8}$，$1+s$ 舍入为 1。
- 各分量：$q_j=e^{z_j-z_0}/1=e^{-18}=1.5230\times10^{-8}$（$j=1,2$），$g_t=-s=-3.0462\times10^{-8}$，$\sum_k g_k=0$ ✓。

对照论文报告的数字（全部自洽）：

| 代码 | 输出 | 解释 |
| --- | --- | --- |
| `jax.nn.log_softmax(z)` | `[0.0, -18.0, -18.0]` | 目标项被吸收成 0 |
| `jax.grad(jax.nn.softmax(z)[0])` | `[0.0, -1.523e-8, -1.523e-8]` | 和为 $-3.05\times10^{-8}\ne0$ |
| `jax.value_and_grad(std_ce)` | `0.0, [0.0, 1.523e-8, 1.523e-8]` | 和为 $+3.05\times10^{-8}$ |
| `log_softmax(z)`（修复） | `[-3.046e-8, -18.0, -18.0]` | $-\mathrm{softplus}(-m)=-s$ ✓ |
| `jax.grad(softmax(z)[0])`（修复） | `[3.046e-8, -1.523e-8, -1.523e-8]` | $1-q_0=s$ ✓，零和 ✓ |
| `jax.value_and_grad(cross_entropy)`（修复） | `3.046e-8, [-3.046e-8, 1.523e-8, 1.523e-8]` | ✓ |

注意到**修复版的 $g_t$ 恰好等于标准版梯度和的相反数**（$\mp3.046\times10^{-8}$）：标准实现把这一份"漏掉"了，而不是算出了别的值。

---

# 三、Softmax Cancellation：式 (8)(9) 的完整推导

## 3.1 问题根源不是"舍入误差"这么笼统

论文说得很具体，是两个缺陷叠加：

1. **相消**：$\mathbf q$、$\mathbf p$ 各自被舍入到"概率"这个尺度（$\sim0.3$，ulp $\sim10^{-8}$）之后再相减，$\mathbf z_S-\mathbf z_T\sim10^{-7}$ 的信息已经在舍入中丢掉了。
2. **路径不一致**：前向用 $\mathbf p=\mathrm{softmax}(\mathbf z_T)$，反向用 $\mathbf q=\exp(\log\mathrm{softmax}(\mathbf z_S))$。两条算式的运算序列不同，**即使 $\mathbf z_S=\mathbf z_T$ 逐位相等，$\mathbf q$ 与 $\mathbf p$ 也不逐位相等**，残差 $\sim u$。

于是 $\mathbf z_S=\mathbf z_T$ 时梯度本该是 0，实际是 $\sim10^{-8}$（fp32）/ $\sim10^{-3}$（bf16）。配合 Adam：只要这个残差大于 $\epsilon$，Adam 就把它归一化成整步长 $\eta$ 的更新——**噪声被自动增益成真实步长**，学生就飘了。

## 3.2 第一步：把 $\mathbf q/\mathbf p$ 写成只含 $\delta=\mathbf z_S-\mathbf z_T$ 的形式

关键技巧：**归一化常数之比也只依赖 $\delta$**。

$$
Z_S=\sum_i e^{z_{S,i}}=\sum_i e^{z_{T,i}+\delta_i}=Z_T\sum_i p_i e^{\delta_i},
\qquad\Longrightarrow\qquad
\frac{Z_S}{Z_T}=\sum_i p_i e^{\delta_i}.
$$

于是

$$
\frac{q_k}{p_k}=\frac{e^{z_{S,k}}/Z_S}{e^{z_{T,k}}/Z_T}=e^{\delta_k}\cdot\frac{Z_T}{Z_S}
=\exp\Big(\delta_k-\log\sum_i p_i e^{\delta_i}\Big).
$$

取对数：

$$
\boxed{\,s_k:=\log\frac{q_k}{p_k}=\delta_k-\log\sum_i p_i e^{\delta_i}\,}\qquad(\star)
$$

右端**只剩 $\delta$ 和 $\mathbf p$**，与 $\mathbf z_S$、$\mathbf z_T$ 的绝对大小无关。这是整节的核心恒等式。

## 3.3 第二步：为什么要 center（$d_k=\delta_k-\sum_i p_i\delta_i$）

$\delta$ 的整体常数偏移在 $(\star)$ 里会因为 $Z_S/Z_T$ 同比例抵消，属于**冗余自由度**。留着它有两个数值坏处：一是 $\sum_i p_ie^{\delta_i}$ 可能远离 1，二是相减时又出现两个大数。所以定义

$$
c:=\sum_i p_i\delta_i\quad\text{（即 }\mathbf p\text{ 下的加权平均）},\qquad
d_k:=\delta_k-c .
$$

因为 $\sum_ip_i=1$，$\sum_ip_id_i=0$，且

$$
\sum_i p_ie^{\delta_i}=e^{c}\sum_ip_ie^{d_i}
\ \Longrightarrow\
\log\sum_ip_ie^{\delta_i}=c+\log\sum_ip_ie^{d_i}.
$$

代回 $(\star)$：

$$
s_k=(\delta_k-c)-\log\sum_ip_ie^{d_i}=d_k-\log\sum_ip_ie^{d_i}.
$$

再用 $\log\sum p_ie^{d_i}=\log\Big(1+\sum_ip_i(e^{d_i}-1)\Big)$ 得论文式 (9) 前半：

$$
\boxed{\,s_k=d_k-\mathrm{log1p}\Big(\sum_ip_i\,\mathrm{expm1}(d_i)\Big)\,}
$$

**为什么这样写就好**：

- $\delta$ 很小时 $d$ 也是 $\sim\delta$ 量级，$\mathrm{expm1}(d)=e^d-1$ 保留线性项，不会像 $e^d$ 那样被舍入到 $1$（fp32 里 $|d|<6\times10^{-8}$ 时 $e^d$ 就**恰好**等于 1.0，$e^d-1$ 得 0）；
- $\mathrm{log1p}(x)$ 在 $x\ll1$ 时直接返回 $x$，不构造 $1+x$；
- $\mathbf z_S=\mathbf z_T\Rightarrow\delta=\mathbf 0\Rightarrow d=\mathbf 0\Rightarrow\sum p_i\,\mathrm{expm1}(0)=0\Rightarrow s=\mathbf 0$，**精确地**是 0，没有任何残差。

## 3.4 为什么 $\mathrm{log1p}$ 的输入恒非负（不是一个"但愿如此"的假设）

论文专门点了一句"the input to log1p is always non-negative"，证明只需两步：

1. $f(x)=e^x-1-x\ \ge0$（凸函数在 $x=0$ 处的切线下界），即 $\mathrm{expm1}(x)\ge x$；
2. $\sum_i p_i d_i=0$ 且 $p_i\ge0$，所以
$$
\sum_ip_i\,\mathrm{expm1}(d_i)\ \ge\ \sum_ip_i d_i=0 .
$$

**这条引理到底挡住了什么？说得比论文细一点，因为这里很容易被说错。**

$\mathrm{log1p}(x)$ 的实数定义域是 $x>-1$，而且**只有 $x\le-1$ 才出问题**：

| 输入 | `log1p` 给出什么 |
| --- | --- |
| $+10^{-20}$ | $10^{-20}$ |
| $\mathbf{-10^{-20}}$ | $\mathbf{-10^{-20}}$（**不是 NaN**，不报错，也不算「毁掉」） |
| $-0.5$ | $\log 0.5=-0.693$（合法） |
| $-1$ | $-\infty$ |
| $-1.5$ | NaN / `math domain error` |

所以「微小负数会毁掉整批训练」这个说法是**错的**：$-10^{-20}$ 只是安静地返回 $-10^{-20}$。这条引理的真正作用有两层：

1. **数学层（论文真正想说的）**：要触发 NaN 需要 $\sum_ip_i\mathrm{expm1}(d_i)\le-1$，而这条引理给出的下界是 $0$。**也就是说 NaN 这条通路在数学上就被排除了**，不需要运行时守卫。这比「浮点里大概不会太负」强得多。
2. **符号层（更实际的用处）**：它保证 $\log1p(\cdot)\ge0$，于是 $s_k=d_k-(\ge0)$ 的大小关系是对的——特别地，$d_k>0$ 能推出 $q_k>p_k$。

**浮点里真正会发生的事**（这才是需要知道的）：$\mathrm{expm1}$ 与求和的舍入确实可能让这个和在真值很小时变成**负的**。真值其实是 $\sum_ip_i\mathrm{expm1}(d_i)\approx\frac12\sum_ip_id_i^2$（线性项由 $\sum p_id_i=0$ 抵消），它与舍入误差 $\sim u\sum_ip_i\lvert d_i\rvert$ 在 $\lvert d\rvert\lesssim2u$ 时同量级——本例 $d\sim10^{-7}\approx1.7u$，正好落在这个区。于是可能出现 $-10^{-15}$ 这种小负数。后果？**没有后果**：$\mathrm{log1p}(-10^{-15})=-10^{-15}$，对 $s_k\sim10^{-7}$ 的改动远小于一个 ulp。

**一句话**：这条引理不是「浮点安全的守卫」，而是「说明这里不存在数值陷阱」。

## 3.5 第三步：从 $s_k$ 到 $u_k=q_k-p_k$

$$
u_k=q_k-p_k=p_k\Big(\frac{q_k}{p_k}-1\Big)=p_k\big(e^{s_k}-1\big)=p_k\,\mathrm{expm1}(s_k).
$$

**为什么必须用 $\mathrm{expm1}$ 而不能写 $p_k(e^{s_k}-1)$**：$q_k\approx p_k$ 时 $s_k\approx0$，两种写法数学等价，但后者要先把 $e^{s_k}$ 舍入（$\approx1$）再减 1，$s_k\sim10^{-7}$ 的有效位直接损失掉；前者在 $s_k\ll1$ 时返回 $s_k$。这就是式 (9) 后半。

## 3.6 零和修正 $g_k=u_k-q_k\sum_iu_i$

精确算术下 $\sum_ku_k=\sum_k(q_k-p_k)=0$。浮点下留有残差 $r:=\sum_iu_i$。论文取

$$
g_k=u_k-q_k\,r .
$$

**⚠️ 这里必须说准确：投影减小的是残差里「有结构的那一部分」，不是把实测残差压到 $u^2$。** 五件事分开看。

**（1）代数恒等式层面。** 若 $\sum_kq_k$ 精确等于 1，则

$$
\sum_kg_k=\sum_ku_k-\Big(\sum_kq_k\Big)r=r-1\cdot r=0 ,
$$

**精确**为 0。下面四件事说明为什么实测残差不会这么干净。
**（2）只剩「$\sum_kq_k\ne1$」这一项时。** $q$ 由修复版 log-softmax 给出，$\sum_kq_k$ 只到 $\approx1$ ulp 以内，于是残留

$$
\Big|1-\sum_kq_k\Big|\cdot|r|\ \lesssim\ u\,|r| ,
$$

**不是 $u^2$**。要让这一项真的降到 $u^2$，还得额外假设 $|r|\sim u$——本例恰好成立，但那是假设，不是推导结果。

**（3）实测残差里还有三层舍入，它们完全不出现在上面的代数式里**：

| 环节 | 引入的误差 |
| --- | --- |
| 乘 $q_k\,r$ | $\sim u\,\lvert q_kr\rvert\le u\lvert r\rvert$ |
| 减 $u_k-q_kr$ | $\sim u\,\lvert g_k\rvert\approx u\lvert u_k\rvert$ |
| 最后把 $K$ 项加起来（§B.8） | $\sim Ku\sum_k\lvert g_k\rvert$ |

把三层和（2）放在一起，**实测残差的一般量级是 $\sim u\sum_k\lvert u_k\rvert$，与投影前的 $\lvert r\rvert$ 同阶**。也就是说：**投影并不能把残差的绝对值做小。**

**（4）那投影的作用是什么？是「换位置」，不是「减大小」。** 它把残差从「均匀摊在所有坐标上」改成「几乎全部落到 $q_t\approx1$ 的那一个坐标上」，也就是把这份量重新分配到真实梯度缺失的地方。下面那段对比均匀投影时说的正是这件事（均匀投影只还给目标类 $1/K$）。**「沿 $\mathbf q$ 投影」的价值在于方向对了，而不在于残差变小了。**

**（5）本例的数字正好落在一个会误导人的巧合上。** 论文报告的三项是 $-4.595504\times10^{-8}$、$4.144190\times10^{-8}$、$4.513142\times10^{-9}$：

| 量 | 数值 |
| --- | --- |
| 打印出来的三项之和 | $\approx2\times10^{-15}$（已到 7 位有效数字的打印精度，看不出更多） |
| $u\sum_k\lvert u_k\rvert$ | $5.5\times10^{-15}$ |
| $u^2$ | $3.6\times10^{-15}$ |

两者只差不到 2 倍，**不是因为残差真的是 $u^2$，而是因为本例的 $\lvert u_k\rvert$ 恰好也在 $u$ 的量级**（$u\approx6\times10^{-8}$，$\lvert u_k\rvert\sim5\times10^{-8}$）。换一个 $\lvert u_k\rvert$ 大得多的场景（例如师生 logit 差 $10^{-2}$），$\sim u\sum\lvert u_k\rvert$ 会比 $u^2$ 大好几个数量级，那时就不会再「看起来像 $u^2$」了。

> 对比论文 Table 1 里的 "Zero-sum Proj."（Liu et al., 2026）：那是 $g\leftarrow g-\frac1K\sum_kg_k$，沿 $\mathbf 1/K$ 方向投影。当 $m>c_{32}$ 使 $g_t=0$ 时，均匀投影只把总残差的 $1/K$ 还给目标类，所以 margin 只能以 $1/K$ 的速度上升，最终卡在 18 附近（Table 1：48.9%/49.3%）。沿 $\mathbf q$ 方向投影时，残差几乎全部回到 $q_t\approx1$ 的位置，更接近真实梯度。

## 3.7 自定义梯度：`stop_gradient` 那一行在干什么

```python
loss = -jnp.sum(p * sg(log_q), axis=-1)                          # Forward loss.
return loss + jnp.sum(sg(g) * (z_S - sg(z_S)), axis=-1)          # Custom gradient g.
```

这是一个**前向/反向分离**的标准写法，意义如下：

- **前向**：$z_S-\mathrm{sg}(z_S)=0$，第二项恒为 0；第一项就是普通软标签交叉熵 $-\sum_kp_k\log q_k$。所以**打印出来的 loss 与标准实现完全相同**。
- **反向**：第一项被 `sg` 封死（对 $z_S$ 无梯度）；第二项是 $\sum_k\mathrm{sg}(g_k)\,(z_{S,k}-\text{const})$，对 $z_{S,k}$ 的导数就是 $g_k$。所以**梯度被精确替换成手推的 $g$**。
- 这是"custom gradient / straight-through"模式：你上报的是真 loss，但反向用的是自己证明过零和、且在 $\mathbf z_S=\mathbf z_T$ 处精确为 0 的表达式。
- 附注：$\mathbf p$ 没有被 `sg`，所以对 $\mathbf z_T$ 仍有梯度通路。做蒸馏时若不需要教师梯度，应在外部对 $\mathbf z_T$ 加 `stop_gradient`。

## 3.8 手算论文的例子：$\mathbf z_T=[2,1,0]$，$\delta=[-10^{-7},10^{-7},0]$（fp32）

先算 $\mathbf p$：$e^{2}:e^{1}:e^{0}=7.3891:2.7183:1$，归一化得

$$
\mathbf p=[0.665241,\ 0.244728,\ 0.090031].
$$

**这里有个坑，也是论文数字看起来"怪"的原因**：$\delta$ 是先用 fp32 存下来的。

$$
2.0-10^{-7}\ \to\ 2.0-1.192093\times10^{-7},\qquad
1.0+10^{-7}\ \to\ 1.0+1.192093\times10^{-7},
$$

原因是：$2.0$ 下方最近的可表示数是 $2.0-2^{-23}$（间距 $1.192\times10^{-7}$），$10^{-7}$ 到它只有 $0.19\times10^{-7}$，到 $2.0$ 却有 $1.0\times10^{-7}$，所以就近舍入到 $2.0-2^{-23}$；$1.0$ 上方同理只能落到 $1.0+2^{-23}$。所以**实际进入计算的 $\delta$ 是 $\pm1.192\times10^{-7}$，而不是 $\pm10^{-7}$**——这正是论文梯度值比"$10^{-7}$ 线性估计"大 $1.192$ 倍的原因。

继续：

$$
c=\sum_ip_i\delta_i=1.192\times10^{-7}(0.244728-0.665241)=-5.0129\times10^{-8},
$$
$$
d=\delta-c=[-6.908\times10^{-8},\ 1.6934\times10^{-7},\ 5.013\times10^{-8}],
$$
$$
u_k\approx p_kd_k=[-4.595\times10^{-8},\ 4.144\times10^{-8},\ 4.513\times10^{-9}]
\quad(\text{一阶近似}).
$$

与论文报告的 `[-4.595504e-8, 4.144190e-8, 4.513142e-9]` 一致（差异来自 $O(\delta^2)$ 与零和修正）。同时 $\sum_kp_kd_k=0$ 自动成立，这正是 $s$ 的主项为 0、梯度只能是 $O(\delta)$ 的体现。

**对比标准实现**：`[-5.960464e-8, 1.451589e-8, -1.123343e-9]`。

- 第一项 $-5.96\times10^{-8}$ 恰好是 $-2^{-24}=-u$，即"一个 ulp"的舍入台阶；
- 第二项相对真值偏 3 倍，第三项**符号反了**；
- 三项和 $-5.62\times10^{-8}\ne0$，零和被破坏的量与真梯度同量级。

也就是说，$\mathbf z_S\to\mathbf z_T$ 时标准实现的梯度不再趋于 0，而是**卡在一个 $\sim u$ 的噪声地板**上（论文 Figure 1b）。训练时这个地板会被 Adam 放大成真实步长。

---

# 四、Slingshot：从数值 bug 到 loss 尖峰的因果链

## 4.1 AdamW 的更新式与"归一化步长"

论文写的是（$\hat{\mathbf m},\hat{\mathbf v}$ 为偏差修正后的一阶/二阶矩）：

$$
\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\Big(\frac{\hat{\mathbf m}}{\sqrt{\hat{\mathbf v}}+\epsilon}+\lambda\boldsymbol\theta\Big).
$$

逐元素看，梯度 $\to$ 更新量的传递系数是

$$
\frac{|g|}{\sqrt{g^2}+\epsilon}=\frac{|g|}{|g|+\epsilon}
\;\xrightarrow[\,|g|\gg\epsilon\,]{}\;1,
\qquad
\frac{|g|}{|g|+\epsilon}\;\xrightarrow[\,|g|\ll\epsilon\,]{}\;\frac{|g|}{\epsilon}.
$$

**含义**：只要梯度比 $\epsilon$ 大，Adam 的步长就与梯度大小无关（这就是它"对梯度尺度不敏感"的来源）。所以梯度整体按 $e^{-m}$ 衰减时，参数并不会同步变慢——直到 $|g|\lesssim\epsilon$ 才开始线性跟随。这一步是理解 Slingshot 的全部前提，也是 §5 平衡点的来源。

## 4.2 四阶段循环

1. **越过悬崖**：所有样本 margin $>c_d$，标准实现下 $g_t\equiv0$，只剩 $+e^{-m}$ 量级的非目标梯度。参数梯度几乎为零。
2. **$\hat v$ 衰减 + 权重衰减生效**：二阶矩按 $\beta_2$ 向 $\sim e^{-2m}$ 衰减，$\sqrt{\hat v}$ 急剧变小；同时 $\lambda\boldsymbol\theta$ 慢慢把参数往回拉。
3. **掉回悬崖以下**：某个样本的 margin 被拉回 $m<c_d$，它的 $g_t\approx-e^{-m}$ **突然重新出现**。
4. **放大成大步**：此刻 $\sqrt{\hat v}$ 还停留在阶段 2 的低位，$|g_t|\gg\sqrt{\hat v}$，比值 $\approx1$ 甚至被放大，参数更新量骤增 $\to$ loss 尖峰 $\to\hat v$ 被重置 $\to$ 回到阶段 1。

**关键点**：尖峰不是因为梯度变大，而是因为**分母（二阶矩）在梯度缺席的窗口里衰减了，梯度回来后按满步长结算**。这解释了为什么它是周期性的、为什么"看起来像学习率突然变大"。

## 4.3 尖峰的判据：$\epsilon<2^{-p}$

把 §5 的结论（margin 会停在 $\log(1/\epsilon)$）和 §2.2 的悬崖 $c_d=p\ln2$ 对照：

$$
\log\frac1\epsilon>p\ln2 \iff \epsilon<2^{-p}=u .
$$

也就是说：**平衡点是否落在悬崖之外，等价于 $\epsilon$ 是否小于该精度的 unit roundoff。**

- fp32，$\epsilon=10^{-8}<5.96\times10^{-8}$：平衡点 $\log(1/\epsilon)=18.4>c_{32}=16.6$，标准实现必然先撞崖、再被平衡点拉扯，于是反复尖峰（Figure 2 上、Figure 5 上）。
- fp32，$\epsilon\ge10^{-7}$：$\log(1/\epsilon)\le16.1<c_{32}$，**标准实现也能平稳收敛、不尖峰**（论文 §5 明确写了这一条）。这是对这个机制最有说服力的旁证：不动 Loss 函数，只调 $\epsilon$ 就能开关尖峰。
- bf16，$\epsilon=10^{-8}\ll3.9\times10^{-3}$：平衡点 18.4 远在 $c_{16}=5.5$ 之外，所以 bf16 直接**卡死在 5.5**（Table 1 里 bf16 Standard CE 的 final margin 是 5.1/5.6/5.8）。
- fp64，$\epsilon=10^{-16}$ 与 $u_{64}=1.11\times10^{-16}$ 几乎重合：$\log(1/10^{-16})=36.84$ 只比 $c_{64}=36.74$ 高出 0.1，属于"勉强越过"，于是连 fp64 的标准实现也会失败（Figure 5 下）。这一点反过来证明判据的临界性：把 $\epsilon$ 换成 $10^{-15}$，$\log(1/\epsilon)=34.5<36.74$，fp64 的标准实现就不会失败。

这条判据把论文 §2 和 §5 缝在一起，是全文最漂亮的论证。

## 4.4 修复后为什么不再尖峰

修复后 $g_t=-\sigma(-m)$ 始终非零、连续、单调，于是：

- 不存在"梯度窗口期"，$\hat m$ 与 $\sqrt{\hat v}$ **同步**按同一 $e^{-m}$ 速率衰减，比值稳定在 1；
- 参数更新量始终是 $\approx\eta$ 的常步长，没有"补偿性大涨"；
- margin 平滑穿过 $c_{16}$、$c_{32}$、$c_{64}$，直到撞上 §5 的平衡点。

## 4.5 有没有权重衰减，决定尖峰是好是坏

论文 Figure 2 的三种设置值得记住，因为它解释了文献里"Slingshot 有时有益"的说法：

| 设置 | 机制 | 结果 |
| --- | --- | --- |
| 输出层前有 LayerNorm，$\lambda=0$ | 放大 LayerNorm 前的权重不改变 logits，但缩小有效步长 $\eta/\|\boldsymbol\theta\|$；尖峰抬高 $\|\boldsymbol\theta\|$ | 尖峰相当于隐式学习率衰减，**有益** |
| 有权重衰减（Varma et al.） | 范数已被 $\lambda$ 控制，尖峰只是扰动 | $94\pm5\%$ vs 修复版 $100\pm0\%$，**有害** |
| 既无 LayerNorm 也无权重衰减（Doshi et al.） | 范数无界，单次尖峰即破坏 | 准确率 61%→23%（$a^3+b$ 上 60%→21%），修复版升到 85% |

所以"Slingshot 帮助泛化"并不是这条机制的性质，而是**它恰好充当了一个失控的学习率调度器**的副作用。

## 4.6 这套分析依赖 Adam 吗？换成 Muon 会怎样

**先分清哪一层依赖优化器。**

| 论文里的结论 | 依赖优化器吗 | 为什么 |
| --- | --- | --- |
| §2 的悬崖 $c_d=p\ln2$ | **不依赖** | 它只说「$1+s$ 在 fp32 里被舍成 $1.0$」，与谁更新参数无关 |
| §3 的残差地板 $\sim u$ | **不依赖** | softmax / CE 自己算错就是算错 |
| 零和被破坏（$\sum_kg_k=e^{-m}>0$） | **不依赖** | 是前向反向的计算结果 |
| §4 的尖峰 | **依赖** | 需要「分母（二阶矩）衰减 + 梯度回来」这个时序，前提是更新量写成 $g/\sqrt v$ |
| §5 的平衡点 $\log(1/\epsilon)$ | **强依赖** | $\epsilon$ 是 Adam/AdamW 专属的常数 |

一句话：**bug 在损失函数里，放大机制在优化器里。**

### 三种优化器面对同一个坏梯度

| | 一步更新量 | 梯度整体按 $e^{-m}$ 变小时 | 悬崖（$g_t$ 被抹成 0）的后果 | 有没有 $\epsilon$ 型死区 |
| --- | --- | --- | --- | --- |
| SGD-momentum | $\eta M$ | 更新**跟着变小**，训练自然变慢 | 目标类那个方向不动；零和破坏表现为一个整体平移分量 | 无 |
| Adam(W) | $\eta\dfrac{\hat m}{\sqrt{\hat v}+\epsilon}$ | 只要 $\lvert g\rvert>\epsilon$ 就**几乎不变** | 该坐标仍有 $\eta$ 的步长但方向错；$\sqrt v$ 在梯度缺席期衰减 → **尖峰** | **有**，于是有平衡点 $\log(1/\epsilon)$ |
| Muon | $\eta\,\mathrm{Ortho}(M)$，谱范数 $\approx\eta$ | **完全不变**（$\mathrm{Ortho}(cG)=\mathrm{Ortho}(G)$） | 更新方向由一个缺项的方向决定，正交化把错误方向也抬成满步长 | 几乎没有（见下） |

Muon 的机制见 [muon_blog.md](../optim/muon/muon_blog.md)：动量 $M_t=\beta M_{t-1}+(1-\beta)G_t$ → Newton-Schulz 求极因子 $O_t=U V^\top$ → $W\leftarrow W-\eta O_t$，且只用于隐藏层的二维参数（embedding / 输出头 / bias / LN gain 仍走 AdamW）。

### Muon 上的四个具体差异

**(1) 它感觉不到「梯度变小」。** $\mathrm{Ortho}(cG)=\mathrm{Ortho}(G)$，整体因子 $e^{-m}$ 被彻底丢掉。于是 §4.2 那个四阶段循环（分母衰减 → 梯度复活 → 补涨）**在 Muon 上没有对应物**——它没有会让步长缩小的量。代价是 **§5 的平衡点不存在**：margin 不会停在 $\log(1/\epsilon)$，能拦住它的只有 weight decay。

**(2) 但它对「方向错」更敏感。** 正交化把奇异值全拉平：本来只占 $\sigma$ 的小方向会被抬到 $\approx1$。而 collapse 造成的错误恰好是**结构性的**——少的是一项 $\sum_b(-s_b)\,e_{t_b}\mathbf h_b^\top$，相对大小不是小量（本例里缺的 $3.05\times10^{-8}$ 与留下的两份 $1.52\times10^{-8}$ 同量级）。所以：

- 在 Adam 下，它表现为「目标类那个坐标不动」，其余坐标照走；
- 在 Muon 下，它进入 $M$ 的 SVD，**改变 $U$ 和 $V$**，于是整个更新方向偏掉，而幅度仍是满的 $\eta$。

也就是说：**修复对 Muon 只会更重要**，因为在 Muon 里「方向」就是全部。

**(3) 它通常不管输出头。** 交叉熵的梯度产生在输出头上，而标准 Muon 配方里 head 仍是 AdamW。所以 §4–§5 的整套 Adam 动力学**依然作用在 head 上**；只是这部分错误再经反向传播进入 Muon 管的隐藏层参数时，方向已经被污染，又被正交化放大一次。

**(4) Muon 自己还有一个精度坑（与本文无关但值得记）**：Newton-Schulz 默认在 bf16 里跑（`X = G.bfloat16()`），所以正交化出来的方向本身只有 ~8 位有效数字。另外它在归一化时留了 $\epsilon=10^{-7}$：只有 $\lVert G\rVert_F\lesssim10^{-7}$ 时才会让更新变小——对 $1024\times1024$、元素 $\sim10^{-8}$ 的梯度，$\lVert G\rVert_F\approx10^{-5}$，还差两个数量级，所以实际上不构成死区。

**结论**：换优化器不能修这两个 bug，只能换一种坏法——SGD 把它翻译成「训练变慢 + 整体漂移」，Adam 翻译成「尖峰 + $\log(1/\epsilon)$ 平衡点」，Muon 翻译成「方向错误被抬成满步长、且永不因为梯度变小而停下」。

---

# 五、Margin Equilibrium：$m^\star\approx\log(1/\epsilon)$ 的推导

## 5.1 驻点条件

参数不再变化意味着更新量为零：

$$
\frac{\hat m_i}{\sqrt{\hat v_i}+\epsilon}+\lambda\theta_i=0\qquad\forall i .\tag{10}
$$

**为什么可以代入 $\hat m_i=g_i,\ \sqrt{\hat v_i}=|g_i|$**：若参数停在固定点，梯度恒定，偏差修正后的一阶/二阶指数滑动平均收敛到 $g_i$ 与 $g_i^2$。于是

$$
\frac{g_i}{|g_i|+\epsilon}=-\lambda\theta_i .
$$

## 5.2 为什么 $\eta,\beta_1,\beta_2$ 全消失

因为上式只含**比值** $\hat m/\sqrt{\hat v}$，与步长 $\eta$ 无关（$\eta$ 两边都是乘性因子），与 $\beta_{1,2}$ 无关（两者在固定点都等于真值）。这就顺带解释了论文 §5 的一句话：RMSProp 与 LaProp 有同一个驻点。

## 5.3 解出梯度尺度 $\Rightarrow$ 等价 $L_2$ 正则

取绝对值，记 $a:=\lambda|\theta_i|$：

$$
\frac{|g_i|}{|g_i|+\epsilon}=a
\ \Longrightarrow\
|g_i|=a(|g_i|+\epsilon)
\ \Longrightarrow\
\boxed{|g_i|=\frac{\epsilon\lambda|\theta_i|}{1-\lambda|\theta_i|}}
$$

- 存在解要求 $a=\lambda|\theta_i|<1$；否则平衡点不存在，margin 一直涨。
- $\lambda|\theta_i|\ll1$ 时化为论文写的 $|g_i|\approx\epsilon\lambda|\theta_i|$。注意这一步的物理含义：**$\epsilon$ 把一个"死区"变成了一个正则项**。因为 $\epsilon$ 是分母的截断，$|g_i|\sim\epsilon$ 时 Adam 不再归一化，梯度与 $-\lambda\theta_i$ 直接平衡，等价于 Loss 里加了 $\frac{\epsilon\lambda}{2}\|\boldsymbol\theta\|^2$，其梯度正是 $\epsilon\lambda\boldsymbol\theta$（Rosset 等、Soudry 等关于 margin maximizing / implicit bias 的结论）。

## 5.4 从梯度尺度到 margin

记住 $\hat m$ 已经是参数梯度；它由各 token/sample 的 logit 梯度累加而成，而修复后的 logit 梯度整体按 $e^{-m}$ 缩放（式 7：$g_t=-e^{-m}/(1+e^{-m})$、$g_j=e^{z_j-z_t}/(1+e^{-m})$）。因此可写成

$$
|g_i|\approx C_i\,e^{-\bar m},
$$

其中 $C_i$ 吸收了类数、特征范数、batch 大小等**慢变量**，$\bar m$ 是平均 margin。与 §5.3 联立：

$$
C_ie^{-\bar m}=\epsilon\lambda|\theta_i|
\ \Longrightarrow\
\bar m=\log\frac{C_i}{\epsilon\lambda|\theta_i|}
=\log\frac1\epsilon+\underbrace{\log\frac{C_i}{\lambda|\theta_i|}}_{\text{被论文吸收的 }O(1)\text{ 常数}} .
$$

这就是式 (11)：**$m^\star(\epsilon)\approx\log(1/\epsilon)$**。它是一个leading-order结论，常数项被隐去了——这也解释了为什么实测 margin 总比 $\log(1/\epsilon)$ 略低一点。

## 5.5 与实验数字对照

| $\epsilon$ | $\log(1/\epsilon)$ | 实测 final margin（Table 1, Fixed CE） |
| --- | --- | --- |
| $10^{-8}$ | 18.42 | 17.9 |
| $10^{-12}$ | 27.63 | 27.4 |
| $10^{-16}$ | 36.84 | 36.8 |

三点值得注意：

1. 偏差都约 $-0.1\sim-0.5$，正是上面的 $O(1)$ 常数项，不是模型误差。
2. **fp32 / bf16 / fp64 三个精度的 fixed CE 给出完全相同的 17.9/27.4/36.8**。也就是说修复后**精度不再是瓶颈，$\epsilon$ 才是**——这是对"平衡点由优化器而非浮点决定"的直接验证。
3. 这也说明 Table 1 里修复版"99–100% 准确率"不是因为算得更准了一点，而是因为它能走到优化器真正的平衡点。

## 5.6 $\epsilon=0$ 为什么无界

$\epsilon=0$ 时 $\frac{g_i}{|g_i|}=\mathrm{sign}(g_i)$，模长恒为 1，与 $|g_i|$ 多小无关。于是 §5.1 的方程变成 $\mathrm{sign}(g_i)+\lambda\theta_i=0$，只要 $\lambda\theta_i\ne0$ 就永远无法满足，margin 只能一路涨到梯度本身下溢（Figure 4a 灰线：$m\approx81.2$）。

论文顺带记了一个实现细节：验证 $\epsilon\to0$ 时改用 LaProp 并**直接更新 $\sqrt{\hat v}$**，否则 $g_i^2$ 会先下溢（fp32 中 $|g_i|<2^{-63}$ 即 $g_i^2<2^{-126}$ 进入次正规），在 $m\approx38$ 处就人为制造了下溢，干扰对式 (11) 的检验。

---

# 六、数值技巧归纳表

| 被替换的运算 | 病态原因 | 替代 | 用在 |
| --- | --- | --- | --- |
| $q_t-1=\frac{1}{1+s}-1$ | 两个 $\approx1$ 的数相减，$s<u$ 时得 0 | $-\frac{s}{1+s}$ | 式 (3)(7) |
| $\log(1+s)$ | $s<u$ 时 $1+s\to1$，$\log\to0$ | $\mathrm{softplus}(-m)=\log(1+e^{-m})$，内部分支在 $x\ll0$ 时返回 $e^x$ | 式 (5)(6) |
| $e^{x}-1$ | $|x|<u$ 时 $e^x\to1$，差值全丢 | $\mathrm{expm1}(x)$ | 式 (9) |
| $\log(1+x)$ | 同上，$x$ 的有效位被 $1$ 吞掉 | $\mathrm{log1p}(x)$ | 式 (9) |
| $\mathbf q-\mathbf p$ | 两个概率向量先舍入再相减 | 在 log 空间由 $\delta$ 直接算，$\mathbf z_S=\mathbf z_T$ 时结构性地为 0 | 式 (9) |
| $g$ 的零和 | 浮点漂移 | 沿 $\mathbf q$ 方向投影 $g_k=u_k-q_k\sum_iu_i$；CE 中用"$t$ 槽置常数 0"让 autodiff 结构性保证 | 式 (7) |

一句话选择规则：**凡是出现 $1+\text{极小量}$、$e^x-1$、$\log(1+x)$、$a-b$（$a\approx b$），都要问一句"这里会不会丢有效位"，并优先选专用函数或换代数形式。**

---

# 七、可运行的验证脚本

```python
import jax, jax.numpy as jnp, optax

def log_softmax(z):
    i_max = jnp.argmax(z, axis=-1)
    z_max = jnp.take_along_axis(z, i_max[..., None], axis=-1)
    is_max = jax.nn.one_hot(i_max, z.shape[-1], dtype=bool)
    shifted = jnp.where(is_max, 0.0, z - z_max)      # 精确 0
    others = jnp.where(is_max, -jnp.inf, shifted)    # 从 LSE 中排除
    m = -jax.nn.logsumexp(others, axis=-1, keepdims=True)
    return shifted - jax.nn.softplus(-m)

softmax = lambda z: jnp.exp(log_softmax(z))

def cross_entropy(z, t):
    z_t = jnp.take_along_axis(z, t[..., None], axis=-1)
    is_t = jax.nn.one_hot(t, z.shape[-1], dtype=bool)
    others = jnp.where(is_t, -jnp.inf, z - z_t)      # t 槽位为常数 0
    m = -jax.nn.logsumexp(others, axis=-1)
    return jax.nn.softplus(-m)

# --- 检查 1：Softmax Collapse ---
z, t = jnp.array([9.0, -9.0, -9.0], dtype=jnp.float32), jnp.array(0)
print(jax.nn.log_softmax(z), log_softmax(z))                 # 0.0        vs -3.046e-8
print(jax.grad(cross_entropy)(z, t).sum())                   # 0.0（标准版为 +3.046e-8）
print(jax.value_and_grad(cross_entropy)(z, t))               # (3.046e-8, [...])

# --- 检查 2：Softmax Cancellation ---
z_T = jnp.array([2.0, 1.0, 0.0], dtype=jnp.float32)
z_S = z_T + jnp.array([-1e-7, 1e-7, 0.0], dtype=jnp.float32)
# 注意：z_S 与 z_T 的差在 fp32 里是 ±1.1921e-7，不是 ±1e-7

def soft_target_cross_entropy(z_S, z_T):
    log_q = log_softmax(z_S)
    q, p = jnp.exp(log_q), softmax(z_T)
    delta = z_S - z_T
    d = delta - jnp.sum(p * delta, axis=-1, keepdims=True)                   # center
    s = d - jnp.log1p(jnp.sum(p * jnp.expm1(d), axis=-1, keepdims=True))     # log(q/p)
    u = p * jnp.expm1(s)                                                     # q - p
    g = u - q * jnp.sum(u, axis=-1, keepdims=True)                           # 零和
    sg = jax.lax.stop_gradient
    loss = -jnp.sum(p * sg(log_q), axis=-1)
    return loss + jnp.sum(sg(g) * (z_S - sg(z_S)), axis=-1)

print(jax.grad(soft_target_cross_entropy)(z_S, z_T))   # [-4.5955e-8, 4.1442e-8, 4.5131e-9]
print(jax.grad(soft_target_cross_entropy)(z_T, z_T))   # 全 0（标准版不为 0）
```

自测清单：

1. 把 `softplus(-m)` 换回 `jnp.log(1 + jnp.exp(-m))`，检查 1 是否退化。
2. 把 `expm1` 换回 `jnp.exp(x) - 1`、`log1p` 换回 `jnp.log(1+x)`，检查 2 的梯度是否失去最后一位。
3. 用 `bf16` 重跑检查 2：标准实现的残差会跳到 $\sim10^{-3}$，修复版仍为 0。
4. 把式 (6) 里的 `others` 改成 `z - z_t`（即把 $t$ 槽写回 $z_t-z_t$），观察梯度是否重新出现千分之一量级的零和破坏。

---

# 八、常见疑问

**Q1：为什么不干脆内部 upcast 到 fp64？**
可以，但（i）有 cast 与吞吐成本；（ii）bf16 训练时 Loss 算完还要写回低精度，问题的另一面（bf16 的 $c_{16}=5.5$）并不会消失；（iii）fp64 同样有自己的悬崖（Figure 5 下，$c_{64}=36.74$ 被 $\epsilon=10^{-16}$ 的平衡点 36.84 越过）。所以**提高精度只是把悬崖推远，重写公式才是去掉悬崖**——这与 Grokking_or_Glitching 笔记里对"float64 Loss 计算"的评价一致。

**Q2：$m$ 的定义里为什么要用"除最大项以外"的 LSE，而不是直接 $\max$？**
因为交叉熵含**所有**非目标类，$e^{-m}=\sum_{j\ne t}e^{z_j-z_t}$ 才是真正的"非目标总质量"。用 $\max-\text{second}$ 只是它的近似（[Grokking_or_Glitching 笔记](./Grokking_or_Glitching.md) 里那样做是为了给出吸收误差的严格界）。两者在"一个类主导"时数值接近，但只有 LSE 版本与 Loss 严格等价。

**Q3：修复版在 $m$ 很大时不会也变得不准吗？**
会，但退化方式不同：它按 $e^{-m}$ **相对**衰减，直到 $e^{-m}$ 本身下溢（fp32 约 $m\approx88$，次正规可到 $\approx103$）。也就是"从 1 位数慢慢变到 0 位"，而不是在 $c_d$ 处**突然从正确跳成精确 0**。训练里我们关心的是 $10^{-8}$ 量级的梯度是否还有正确符号和数量级——修复版有，标准版没有。

**Q4：零和（$\sum g=0$）真的重要吗？还是只是审美？**
重要。零和等价于"梯度与 $\mathbf 1$ 正交"，即不推动 logits 整体平移。破坏零和意味着每步都在给所有 logits 加一个非物理的公共分量；这个分量对概率无影响，却会改变 logit 尺度、与权重衰减相互作用，且在 Adam 的逐元素归一化下不会被自动吸收掉。§5.5 已经看到：修复后 margin 停在由 $\epsilon$ 决定的平衡点，恰恰说明"公共分量"被清除了。

**Q5：为什么 Table 1 里 Zero-sum Proj. 在 $\epsilon\le10^{-12}$ 掉到 50%？**
见 §3.6 的对比：均匀投影只把残差的 $1/K$ 还给目标类，$g_t$ 得不到真值 $-\sigma(-m)$，margin 停在 18 附近（实测 18.9），达不到 27.6/36.8 的平衡点。

**Q6：这套修复的代价大吗？**
很小：全部是逐元素换函数（`softplus`/`expm1`/`log1p`）加一次 center 与一次投影，主力仍是同一个 log-sum-exp 规约。论文称"can be implemented without meaningful slowdown"。真正的代价是**代码可读性**与"必须保证 $t$ 槽是常数"这类结构约束。

**Q7：作者自己怎么限定适用范围？**
结论里明确写：论文探测的极端 margin 与近乎为零的师生差距在大规模训练中并不常见；修复的价值在于"高置信度预测"和"从很接近的教师蒸馏"这两种场景，以及其他任何需要精确小梯度的场合。不要把它读成"标准 softmax 会导致大模型训练崩溃"。

---

# 九、与同目录其他笔记的关系

| 笔记 | 关注点 | 与本篇的连接 |
| --- | --- | --- |
| [Grokking_or_Glitching](./Grokking_or_Glitching.md)（Liu et al., 2026） | Softmax Collapse 的**参数动力学后果**：NFI（$W_G$ 与 $\mu_G$ 反平行增长）、吸收误差阈值 $23\ln2$、拦截手段（fp64 Loss、梯度投影、末层 BatchNorm） | 本篇 §2.2 给出同一现象的另一套阈值刻画（$c_d=p\ln2$，用 margin 度量）；本篇 §3.6 说明为什么"投影"能救、但均匀投影只能救 $1/K$；本篇 §5 补上"为什么修复后 margin 会停住" |
| [Delta-matching](./Delta-matching.md) | 注意力 softmax **反向的 zero-row-sum** 在 FP8 下被破坏 | 同一个不变量的不同层面：那边是 $dS$ 的行和（softmax 的平移不变性），本篇是 logit 梯度的列和（交叉熵的平移不变性），都通过"沿正确分布方向投影残差"来修复 |

**两篇论文与本文合起来的一条主线**：softmax 家族的所有梯度都带一个"必须精确为零的投影分量"（零和 / 零行和）。低精度下这个分量最先被破坏，且破坏量恰好是 $\sim u$；而 Adam 会把这个 $\sim u$ 的偏差归一化成真实步长，于是数值误差升级为训练动力学。修复的共同思路不是"算得更准"，而是**用不产生相消的等价形式把这个不变量做成结构性保证**。

---

# 附录 A：从零开始——把它读成一道算术题

> 前面九节是按论文的论证顺序写的。这一节换个顺序：**先不讲论文，只讲 softmax、交叉熵、浮点数**，全部用具体数字，最后会发现两个 bug 各是几行算术，论文的公式只是把这些算术写严谨。
>
> 只需要会加减乘除和「$e^x$ 是什么」，不需要会链式法则。

## A.1 先约定一个例子（后面一直用它）

一个 3 分类问题，模型对一张图输出三个原始分数（logits）：

| 类别 | logit $z$ |
| --- | --- |
| 猫 | 2 |
| 狗 | 1 |
| 鸟 | 0 |

正确答案是「猫」。

**只记一件事**：logit 是「未归一化的证据」，可正可负，三个数加起来没有任何意义。它唯一的含义是**相对大小**。

### logit 到底是什么

**先说清楚：这个词在两种语境下是两个不同的东西，混着看就会乱。**

| 用法 | 是什么 | 例子 |
| --- | --- | --- |
| 神经网络里的 “the logits” | **一组数**（可数名词，通常用复数） | 「猫的 logit 是 2」 |
| 统计学里的 “the logit 函数” | **一个函数** | $\operatorname{logit}(p)=\log\dfrac{p}{1-p}$ |

两者是同一件事的两面：**函数在某个概率处的取值，就是这个数**——$z=\operatorname{logit}(p)$。类比：「平方」是函数，「9 是平方数」是说数，而 $9=3^2$ 把两者连起来。下面分开讲，再合起来。

**(1) 神经网络说的 logits 是数。** 分类模型最后一步是一个线性层 $z=Wh+b$，输出一组实数 $z_1,\dots,z_K$——**没有范围限制**，可以是 $2$、$-9$、$37.5$。它们还不是概率（可能为负、也不加起来等于 1），只是「分数」。**论文里所有的 $\mathbf z$、$\mathbf z_S$、$\mathbf z_T$ 都是这个意思。**

**(2) logit 函数是这个名字的来源。** 二分类里，若 $p$ 是正类概率，定义

$$
\operatorname{logit}(p)=\log\frac{p}{1-p},\qquad p\in(0,1)
$$

它把概率区间 $(0,1)$ 拉成整条实数轴：$p=0.5\mapsto0$，$p\to1\mapsto+\infty$，$p\to0\mapsto-\infty$。它的**反函数就是 sigmoid**：

$$
p=\frac{1}{1+e^{-z}}=\sigma(z)
$$

**两者怎么接上**：模型如果用 sigmoid + 二元交叉熵训练，收敛后它的输出 $z$ 恰好等于 $\operatorname{logit}(p)$（可以手算验证：$p=0.665$ 时 $\operatorname{logit}(p)=\log\frac{0.665}{0.335}=0.687$）。所以“这个数是个 logit”的意思是——**它是「概率的 logit 函数」算出来的值**。

这也是为什么 `logit` 与 `sigmoid` 常被说成互为反函数，以及“logit = log-odds（对数几率）”这句话的来历：它把「概率比」取了对数。

**(3) 多分类时 softmax 是它的推广，而且差值直接可读。** 由 A.2 的定义立刻可得

$$
z_i-z_j=\log\frac{q_i}{q_j},
$$

即**两个 logit 的差 = 两个概率的比值的对数**。这正是 A.2 里说的「相减变相除」。所以 logit 的刻度可以这么读（这里的「差」读 **chā**，是**差值** $z_i-z_j$ 的意思）：

| 两个 logit 之差 | 概率之比 $q_i/q_j$ |
| --- | --- |
| 1 | $2.72\times$ |
| 2 | $7.39\times$ |
| 5 | $148\times$ |
| 10 | $2.2\times10^{4}\times$ |
| 16.6 | $1.6\times10^{7}\times$ |

这张表顺便说明了后面那些数字为什么是这些大小：**相差 2 已经很明显，相差 16.6 就是「极端自信」**（恰好是 fp32 悬崖）。

**(4) 绝对值没有意义，只有相对值有意义。** 给三个 logit 全体加 100，softmax 结果一模一样（A.2 第 (2) 点）。所以"logit 等于 3"这句话本身不含信息，**只有「比其他类高多少」才有信息**。这就是为什么论文里讨论的全是差值：margin、$z_{\max}$、$\delta=\mathbf z_S-\mathbf z_T$。

**(5) 多分类下，logits 就是「对数概率」（可差一个常数）。** 这句话容易被误读，拆成两半就清楚了。

**第一半：这是一个恒等式，任何时候都成立。** 把 softmax 的定义取对数：

$$
\log q_k=z_k-\underbrace{\log\sum_i e^{z_i}}_{\text{同一行里对所有类都相同}}=z_k-c
\qquad\Longrightarrow\qquad
z_k=\log q_k+c .
$$

用 A.1 的例子验算（$c=\log 11.107=2.4076$）：

```
z         = [ 2.000,  1.000,  0.000]
log q     = [-0.408, -1.408, -2.408]      ← log(0.665), log(0.245), log(0.090)
z − log q = [ 2.408,  2.408,  2.408]      ← 三项完全相等，就是 c  ✓
```

所以准确的说法是：**logits 与「对数概率」只差一个对所有类都相同的常数 $c$**。而 softmax 对整体平移不敏感（第 (4) 点），这个 $c$ 可以被任意忽略——取 $c=0$ 就是 $z_k=\log q_k$。

**第二半：训练会把上面那个 $q$ 推向真概率。**

先把两个符号钉死——**它们贯穿全篇，是最容易混的一对**：

| 符号 | 是什么 | 训练中是固定的还是可变的 |
| --- | --- | --- |
| $\mathbf p$ | **真概率**（标准答案 / 标签 / 教师的输出） | **固定**，训练不改变它 |
| $\mathbf q=\mathrm{softmax}(\mathbf z)$ | **模型输出概率** | **可变**，训练就在改它 |

所以问题应该这样问：**把 $\mathbf p$ 固定住，模型输出 $\mathbf q$ 取什么值时 Loss 最小？**

下面借用 A.1 里算出的那组数字，把它**当作"标准答案"**（只是借数字方便对照，角色反过来了）：$\mathbf p=(0.665,\ 0.245,\ 0.090)$。然后试四种不同的模型输出 $\mathbf q$：

| 试的 $\mathbf q$ | Loss $-\sum_kp_k\log q_k$ | 说明 |
| --- | --- | --- |
| $\mathbf q=\mathbf p$，即 $(0.665,\ 0.245,\ 0.090)$ | **0.8323** | 输出恰等于标准答案 → 最小 |
| $(0.5,\ 0.3,\ 0.2)$ | 0.9006 | 差一点，Loss 就大一点 |
| $(0.8,\ 0.1,\ 0.1)$ | 0.9192 | 过度自信，反而更差 |
| $(1,\ 0,\ 0)$ | $\infty$ | 把别的类判死，Loss 无穷 |

**表头是"试的 $\mathbf q$"**，第一行的意思就是"假如模型输出 $\mathbf q$ 恰好等于真概率 $\mathbf p$"。最小的那一行正是这种情况：$\mathbf q=\mathbf p$。这不是巧合，可以证出来：

$$
\mathcal L(\mathbf q)-\mathcal L(\mathbf p)
=\sum_k p_k\log\frac{p_k}{q_k}
\ \ge\ -\log\sum_k p_k\frac{q_k}{p_k}
=-\log\sum_k q_k=-\log 1=0 .
$$

### 这个 "$\ge$" 是怎么冒出来的

上面那一行把**三个动作压成了一行**，所以看起来像变戏法。逐步拆开：

**第 0 步：把两个 Loss 相减。** 先代入定义 $\mathcal L(\mathbf q)=-\sum_kp_k\log q_k$、$\mathcal L(\mathbf p)=-\sum_kp_k\log p_k$：

$$
\mathcal L(\mathbf q)-\mathcal L(\mathbf p)
=\Big(-\sum_kp_k\log q_k\Big)-\Big(-\sum_kp_k\log p_k\Big)
=\sum_kp_k\big(\log p_k-\log q_k\big)
=\sum_kp_k\log\frac{p_k}{q_k}.
$$

（第二个括号前的负号乘进去，$-\sum p_k\log p_k$ 变成 $+\sum p_k\log p_k$，所以 $\log p_k$ 和 $\log q_k$ 换了位置。）

**第 1 步：把对数里的分数倒过来——负号在这里出现。**

$$
\log\frac{p_k}{q_k}=-\log\frac{q_k}{p_k}
\qquad\Longrightarrow\qquad
\sum_kp_k\log\frac{p_k}{q_k}=-\sum_kp_k\log\frac{q_k}{p_k}.
$$

**第 2 步：用 Jensen 不等式（这里只有 "$\le$"）。** 这是全文唯一一处"高等数学"，所以从零讲起。

**(2-1) 先说清「加权平均」是什么**

给几个正数 $y_1,\dots,y_K$ 和一组**权重** $p_1,\dots,p_K$（每个都 $\ge0$、且加起来恰好等于 1），它们的**加权平均**就是

$$
\sum_kp_ky_k=p_1y_1+p_2y_2+\cdots+p_Ky_K .
$$

- 权重全是 $1/K$（$K=2$ 时就是 $0.5,0.5$）→ 就是普通的算术平均；
- 权重不等 → 分量大的权重说话更有分量。例：$y_1=2,\ y_2=8$，权重 $(0.75,0.25)$，加权平均 $=0.75\cdot2+0.25\cdot8=3.5$，比普通平均 $5$ 更靠近 $2$。

我们要用的式子里，$p_k$ 就是这组权重——**它是概率，天然非负、和为 1**，正好满足要求。

**(2-2) 「先平均再取函数」和「先取函数再平均」到底在算什么**

一句话：**这两件事顺序不同，结果也不同。** 用 $y_1=2$、$y_2=8$、权重各一半，各算一遍最清楚：

| 顺序 | 具体动作 | 算式 | 结果 |
| --- | --- | --- | --- |
| **先取 $\log$，再加权平均** | 先在 $x=2$ 和 $x=8$ 处各读出高度 $\log2,\ \log8$，再把这两个高度按权重平均 | $0.5\cdot0.6931+0.5\cdot2.0794$ | $1.3863$ |
| **先加权平均，再取 $\log$** | 先把横坐标平均成一个数 $(2+8)/2=5$，再在 $x=5$ 处读一次高度 | $\log5$ | $1.6094$ |

$1.3863\ne1.6094$，而且**后者更大**。换成不等权 $(0.75,0.25)$ 结论一样（$1.0397$ 对 $\log3.5=1.2528$，还是后者大）。

所以

$$
\underbrace{0.5\log2+0.5\log8}_{1.3863}\ <\ \underbrace{\log(0.5\cdot2+0.5\cdot8)}_{1.6094}
\qquad\Longleftrightarrow\qquad
\underbrace{\sum_kp_k\log y_k}_{\text{先取函数，再平均}}\ \le\ \underbrace{\log\sum_kp_ky_k}_{\text{先平均，再取函数}} .
$$

**(2-3) 为什么 $\log$ 有这个性质：它「涨得越来越慢」**

看三个数：$\log2=0.693$、$\log5=1.609$、$\log8=2.079$。**每走同样的 3 格，涨得却越来越少**：

$$
2\to5 \text{ 涨了 } 1.609-0.693=0.916,\qquad
5\to8 \text{ 只涨了 } 2.079-1.609=0.470 .
$$

于是把 $x=2$ 和 $x=8$ 两处的高度平均起来，**一定被低处那份拖下去**，平均高度会低于「先走到中间再读一次」的高度。这就是全部原因，跟 $e$、跟概率都没关系，纯粹是 $\log$ 自身的形状。

**几何上这么说**：$\log$ 的图像是一条**向上鼓**的曲线（像一个缓坡）。在 $x=2$ 与 $x=8$ 之间连一条直线，这条线叫**弦**：

- 弦在中点的高度 $=1.3863$ ← 这就是「先取函数再平均」（两个高度的平均）
- 曲线在 $x=5$ 的高度 $=1.6094$ ← 这就是「先平均再取函数」

**曲线在弦的上方**，所以左边小、右边大：

```
 高度
2.08 |              ● (8, 2.079)   ← 曲线上的点
     |            ／:
1.61 |          ／  ●  ← (5, 1.609) 曲线在中间的高度
     |        ／  ·:
1.39 |      ／  ●  ·  ← (5, 1.386) 弦在中间的高度（更低）
     |    ／ ·
0.69 |  ●(2, 0.693)
     └──┬────┬────┬──── x
        2    5    8
```

**「凹函数」就是这个意思**：图像向上鼓、把任意两点连起来时**弦落在曲线下方**的函数，叫**凹函数**（concave）。$\log$ 是凹函数。

**反例（说明这句话有信息量，不是废话）**：$f(x)=x^2$ 的图像向下鼓。同样取 $x=2,8$：先取函数再平均 $=\frac{4+64}{2}=34$，先平均再取函数 $=5^2=25$。**这次不等号反过来了**（$34>25$）。$x^2$ 叫**凸函数**（convex）。所以「$\log$ 是凹的」决定了不等号朝哪边——换成 $x^2$ 结论就正好相反。

**(2-4) 于是定理成立**

> **Jensen 不等式**：若 $f$ 是凹函数，权重 $p_k\ge0$、$\sum_kp_k=1$，则
> $$\sum_kp_kf(y_k)\ \le\ f\Big(\sum_kp_ky_k\Big).$$
> 左边 = 先取函数再平均，右边 = 先平均再取函数；**凹 ⇒ 左 ≤ 右**。

取 $f=\log$：

$$
\sum_kp_k\log y_k\ \le\ \log\sum_kp_ky_k
\qquad(\text{要求：} p_k\ge0,\ \textstyle\sum_kp_k=1,\ y_k>0).
$$

最后一个要求 $y_k>0$ 是因为 $\log$ 只吃正数——在我们这里 $y_k=\dfrac{q_k}{p_k}$ 是两个正概率相除，自动满足。

**(2-5) 把 $y_k=\dfrac{q_k}{p_k}$ 代进去**

$$
\sum_kp_k\log\frac{q_k}{p_k}\ \le\ \log\Big(\sum_kp_k\cdot\frac{q_k}{p_k}\Big)=\log\sum_kq_k .
$$

右边那个乘积里 $p_k$ 自己抵消了：$p_k\cdot\dfrac{q_k}{p_k}=q_k$。

**用前面的三分类数字验算**（$\mathbf p=(0.665,0.245,0.090)$、$\mathbf q=(0.5,0.3,0.2)$）：

先算 $y=\mathbf q/\mathbf p=(0.7519,\ 1.2245,\ 2.2222)$，然后

| 量 | 算式 | 结果 |
| --- | --- | --- |
| 左：$\sum_kp_k\log y_k$ | $0.665\log0.7519+0.245\log1.2245+0.090\log2.2222$ | $-0.0681$ |
| 右：$\log\sum_kp_ky_k$ | $\log(0.5000+0.3000+0.2000)=\log1$ | $0$ |
| 比较 | $-0.0681\le0$ | ✓ |

右边之所以必然是 $\log1$：因为 $\sum_kp_k\dfrac{q_k}{p_k}=\sum_kq_k=1$（$\mathbf q$ 是概率分布）。这个 $\log1=0$ 第 4 步还要用。

左边是**负数**（$-0.0681$），所以第 3 步乘 $-1$ 之后才变成正的 $+0.0681$——那正是我们要证的 $\ge0$。

**第 3 步：两边乘 $-1$，不等号翻向——"$\le$" 变成 "$\ge$"。这就是那个符号的全部来历。**

$$
-\sum_kp_k\log\frac{q_k}{p_k}\ \ge\ -\log\sum_kq_k .
$$

左边正是第 1 步的右边，所以

$$
\boxed{\ \mathcal L(\mathbf q)-\mathcal L(\mathbf p)\ \ge\ -\log\sum_kq_k\ }
$$

**第 4 步：$\mathbf q$ 是 softmax 的输出，本身也是概率分布，所以 $\sum_kq_k=1$，右边就是 $-\log1=0$。**

$$
\mathcal L(\mathbf q)-\mathcal L(\mathbf p)\ \ge\ 0 .
$$

一句话记忆：**「$\log$ 凹」给出 $\le$，「乘 $-1$」把 $\le$ 翻成 $\ge$，最后 $\sum q_k=1$ 把右边变成 0。**

### 拿上表前两行验算

| 量 | 计算 | 数值 |
| --- | --- | --- |
| $\mathcal L(\mathbf q)$，$\mathbf q=(0.5,0.3,0.2)$ | $-(0.665\log0.5+0.245\log0.3+0.090\log0.2)$ | $0.9006$ |
| $\mathcal L(\mathbf p)$，$\mathbf q=\mathbf p$ | $-(0.665\log0.665+0.245\log0.245+0.090\log0.090)$ | $0.8323$ |
| 差值 | $0.9006-0.8323$ | $+0.0683$ ✓ 非负 |
| 第 0 步的 $\sum_kp_k\log\frac{p_k}{q_k}$ | $0.665\log\frac{0.665}{0.5}+0.245\log\frac{0.245}{0.3}+0.090\log\frac{0.090}{0.2}$ | $+0.0683$ ✓ 与差值一致 |
| 第 2 步的 $\log\sum_kq_k$ | $\log(1.0)$ | $0$ |

中间那一列之所以能对上，是因为**这个差在代数上就等于 $\sum_kp_k\log\frac{p_k}{q_k}$**（第 0 步的结论），不是巧合。

### 什么时候取等号

Jensen 取等 $\iff$ 所有 $y_k=\dfrac{q_k}{p_k}$ 相等（$\log$ 严格凹，平均高度等于平均位置的高度只有一种可能：所有点重合）。

于是 $\dfrac{q_k}{p_k}\equiv c$，即 $q_k=c\,p_k$。两边求和：$\sum q_k=c\sum p_k\Rightarrow1=c\cdot1\Rightarrow c=1$。所以

$$
\mathcal L(\mathbf q)=\mathcal L(\mathbf p)\iff\mathbf q=\mathbf p .
$$

**最小值唯一地落在 $\mathbf q=\mathbf p$ 这一处**——这才是「训练就是把 $\mathbf q$ 推向 $\mathbf p$」的严格依据，而不只是"看起来像"。

### 另一条更短的证法（不需要 Jensen）

只用 $\log u\le u-1$ 对所有 $u>0$ 成立（这是 $\log$ 在 $u=1$ 处的切线，同样来自凹性）。取 $u=\dfrac{q_k}{p_k}$：

$$
\log\frac{p_k}{q_k}=-\log\frac{q_k}{p_k}\ \ge\ -\Big(\frac{q_k}{p_k}-1\Big)=\frac{p_k-q_k}{p_k}.
$$

两边乘 $p_k>0$ 再对 $k$ 求和：

$$
\sum_kp_k\log\frac{p_k}{q_k}\ \ge\ \sum_kp_k\cdot\frac{p_k-q_k}{p_k}=\sum_k(p_k-q_k)=1-1=0 .
$$

（全程没用 $\log\sum q_k$，只用了 $\sum p_k=\sum q_k=1$。）取等同样要求 $q_k=p_k$ 对每个 $p_k>0$ 的 $k$ 成立。$\log u\le u-1$ 与 §3.4 里用到的 $e^x-1\ge x$ 是同一个不等式换了变量。

**含义**：只要 $\mathbf q\ne\mathbf p$，Loss 就一定比 $\mathcal L(\mathbf p)$ 大。训练想降 Loss，唯一的方向就是把 $\mathbf q$ 推向 $\mathbf p$。（第 0 步那个 $\sum_kp_k\log\frac{p_k}{q_k}$ 就是熟悉的 KL 散度 $\mathrm{KL}(\mathbf p\,\|\,\mathbf q)$，上面的不等式正是在证「KL 散度非负」，也叫 Gibbs 不等式。）

把 $\mathbf q=\mathbf p$ 代回第一半，就得到

$$
z_k=\log p_k+c .
$$

**这就是「训练好的 logits 就是对数概率」的完整含义**：训练把输出概率压到真概率上，而 logits 与对数概率本来就只差一个常数。

> **一个必须补的限制：硬标签时这句话要打折扣。** one-hot 的 $\mathbf p=(1,0,0)$ 代进 $\log p_k$ 会出现 $-\infty$，也就是说「完美 logits」根本不存在——目标类要 $+\infty$、其余要 $-\infty$。这正是论文 §5 讨论的情况：**硬标签下 margin 会一直涨**，最后靠权重衰减与 Adam 的 $\epsilon$ 把它拦住，停在 $\log(1/\epsilon)$ 附近。所以「logits = 对数概率」最贴近现实的场合是**软标签**（蒸馏、label smoothing、校准过的概率）。

**三个别误读的点：**

- **「训练好」指 Loss 的最优点**，不是「跑过几步就行」。容量不足、数据有噪声、加了正则时只能是近似。
- **$c$ 是逐样本的**：每个样本有自己的 LSE（同一行内相同，不同行不同），所以严格说是「每个样本各自差一个常数」。
- **讨论差值时 $c$ 完全消失**：$z_i-z_j=\log p_i-\log p_j=\log\frac{p_i}{p_j}$，这正是第 (3) 点。论文关心的 margin 就是这种差值，所以常数从不出现。

顺带也解释了论文为什么用 $e^{-m}$ 来度量「押错概率」：**logit 之差本身就是对数的概率比**，取一次指数就回到线性尺度。

**(6) 在代码里，"传 logits 还是传概率"是两套 API。** 框架里的 `cross_entropy(logits, target)`、`softmax_cross_entropy_with_logits` 都**直接吃 logits**（内部自己算 log-softmax），所以参数名就叫 `logits`。这也是论文的函数签名写作 `cross_entropy(z, t)` 而不是 `cross_entropy(q, t)` 的原因：**把 logits 交给库，让库负责数值稳定性**——而这正是论文在修的那部分。

一个类比：logit 像评委打分（可以打 $2$ 分、可以打 $-9$ 分、加总没有意义），softmax 像把打分换算成百分比。**换算法则决定了"差 1 分"值多少百分比**，而这个法则（指数）在后文会带来全部麻烦。

## A.2 softmax 在做什么

公式就一行：

$$
q_k=\mathrm{softmax}(\mathbf z)_k=\frac{e^{z_k}}{\displaystyle\sum_{j=1}^{K}e^{z_j}}
\qquad (k=1,\dots,K)
$$

读法：**分子只看本类自己的 logit $z_k$，分母是所有类的指数之和**（$j$ 只是求和的哑标，$k$ 是当前这一类）。所以每个 $q_k$ 都落在 $(0,1)$ 里，而且加起来必然等于 1。

用 A.1 的例子（$\mathbf z=[2,1,0]$，$K=3$）走一遍，就是两步：

1. 取指数：$e^2=7.389$、$e^1=2.718$、$e^0=1$ —— 全变成正数，而且大小顺序不变。
2. 归一化：各自除以总和 $11.107$（即 $7.389+2.718+1$）。

把两步合起来写，就是把三个数分别代进公式：

$$
\mathbf q=\Big(\frac{7.389}{11.107},\ \frac{2.718}{11.107},\ \frac{1}{11.107}\Big)
=(0.665,\ 0.245,\ 0.090)
$$

三者相加 $0.665+0.245+0.090=1.000$，所以可以直接当概率用。

三个要点：

**(1) 为什么偏偏用 $e$？** 因为 $e^{a-b}=e^a/e^b$：**「相减」变成了「相除」**。logit 相差 1（即 $z_i-z_j=1$），概率就相差 $e\approx2.72$ 倍。这正是我们想要的语义。

**(2) softmax 只看差值，不看绝对值。** 把三个 logit 全加 100，结果一模一样。这条「平移不变性」后面会反复出现：

- 它是「减掉最大值」这个数值技巧合法的原因（减完数学结果不变）；
- 它也是「梯度必须加起来等于 0」的根源（见 A.3 第 (2) 点）。

**(3) 注意概率的「厚度」。** logit 只差 2 分，猫就占了 0.665。继续拉大差距，概率会**飞快地**挤向 1——这就是后面所有麻烦的起点。

## A.3 交叉熵在做什么

定义就一行：$\mathcal L=-\log q_t$，其中 $t$ 是正确类。本例 $t=$ 猫，$\mathcal L=-\log 0.665=0.408$。

**(1) 为什么是 $-\log$？** 因为它满足「越自信越接近 0，越错越无穷」：

| 正确类的概率 $q_t$ | Loss $-\log q_t$ |
| --- | --- |
| 1 | 0 |
| 0.5 | 0.693 |
| 0.01 | 4.6 |
| $10^{-8}$ | 18.4 |

这张表很有用：论文里所有数字都是这个量级。**0.4 是普通训练，18 是「极其自信」，而 fp32 就在 16.6 附近开始出问题。**

**(2) 梯度为什么是「预测减标签」（$\mathbf q-\mathbf p$，硬标签时 $\mathbf p$ 是 one-hot）**

**先把这一节的字母对齐**（读到这里容易忘，列一下）：

| 符号 | 是什么 | 本例的取值 |
| --- | --- | --- |
| $z_k$ | 第 $k$ 个类的 **logit**，即模型直接输出的那个原始分数（可正可负，不必和为 1） | $z_0=2$（猫）、$z_1=1$（狗）、$z_2=0$（鸟） |
| $q_k$ | 同一个 logit 经 softmax 后得到的**概率** | $q_0=0.665$、$q_1=0.245$、$q_2=0.090$ |
| $t$ | 正确答案那个类的**编号** | $t=0$（猫） |
| $p_k$ | 「标准答案」给的**真概率**（硬标签下是一个 0/1 开关） | $p_0=1$，$p_1=p_2=0$ |

一句话：**$z$ 是分数，$q$ 是分数换成的概率，$t$ 是「哪个类是正确答案」，$p$ 是标准答案。**（完整定义见 A.1 / A.2。）

**再定义本节的主角 $g_k$。** 这一节反复用一个带下标的 $g$：

$$
g_k:=\frac{\partial\mathcal L}{\partial z_k}
$$

读作「**第 $k$ 个 logit 的梯度**」。字母取自 gradient（斜率），下标 $k$ 指明是哪个类。$K$ 个类就有 $K$ 个分量 $g_1,\dots,g_K$，拼起来写成向量 $\mathbf g$。（正文 §1.2 里写的是 $g_j$，$j$ 和 $k$ 都只是「哪个类」的占位符，指的是同一个东西。）

**它回答的是一句大白话**：

> 如果把第 $k$ 个 logit 增大一点点（其他 logit 都不动），Loss 会变多少？

三点注意：

- **$g_k$ 是个比值（速率），不是 Loss 本身。** 单位是「Loss 的变化 ÷ logit 的变化」。所以 $g_k=0.245$ 的意思是「$z_k$ 每加 1，Loss 涨 0.245」。
- **它带符号**，符号决定了该往哪边动（见下表）。
- **每个类一个**，一排放 $K$ 个，组成向量 $\mathbf g$。

| $g_k$ 的符号 | 含义 | 想降 Loss 该怎么做 |
| --- | --- | --- |
| $g_k>0$ | 增大 $z_k$ 会让 Loss **上升** | 应该**减小** $z_k$ |
| $g_k<0$ | 增大 $z_k$ 会让 Loss **下降** | 应该**增大** $z_k$ |
| $g_k=0$ | 增大或减小都不变（已在这个方向的极值） | 不用动 |

**为什么整节都在乎它**：训练做的事情就是

$$
\mathbf z\leftarrow\mathbf z-\eta\,\mathbf g
$$

——往梯度的**反方向**挪一小步（$\eta$ 是步长）。所以 $\mathbf g$ 算得对不对，直接决定每一步往哪走。论文全篇的两个 bug 都发生在「$\mathbf g$ 怎么算」这个环节上。

会一点求导的话，下面这条式子必须先看懂，因为它是整节的起点。**目标：把概率 $q_t$ 换成 logits。** 做法只有四步。

从定义出发：

$$
\mathcal L=-\log q_t
$$

**① 代入 softmax 的定义** $q_t=\dfrac{e^{z_t}}{\sum_i e^{z_i}}$：

$$
\mathcal L=-\log\frac{e^{z_t}}{\sum_i e^{z_i}}
$$

**② 用对数的除法法则** $\log\dfrac{a}{b}=\log a-\log b$（把「除以一个数」变成「减去它的对数」）：

$$
\mathcal L=-\Big[\log e^{z_t}-\log\sum_i e^{z_i}\Big]
$$

**③ 用 $\log e^{x}=x$**（取指数和取对数互相抵消，剩下指数上那个数）：

$$
\mathcal L=-\Big[z_t-\log\sum_i e^{z_i}\Big]
$$

**④ 把负号乘进去**，两项交换位置：

$$
\boxed{\ \mathcal L=\log\Big(\sum_i e^{z_i}\Big)-z_t\ }
$$

就这四行，没有别的技巧。三个容易被符号绕晕的点：

- $\sum_i e^{z_i}$ 只是**一个数**（把 $K$ 个 $e^{z_i}$ 加起来），所以可以对它取 log；
- $\log e^{z_t}=z_t$ ，「先取指数、再取对数」正好抵消；
- 这里的 $\log$ 是自然对数 $\ln$（框架都用它）。换成别的底数只会整体差一个常数因子，不改变「往哪个方向走」。

**数值校验**（A.1 的例子，$\mathbf z=[2,1,0]$、$t=0$ 即「猫」）

"校验"的意思是：**同一个 Loss，用两种算法各算一遍，看是否得到同一个数。**

- **路 A**：用刚改写好的 $\mathcal L=\log\big(\sum_i e^{z_i}\big)-z_t$
- **路 B**：用原始定义 $\mathcal L=-\log q_t$

先把三条原料准备好（都是 A.1 / A.2 已经算过的）：

| 原料 | 怎么来的 | 数值 |
| --- | --- | --- |
| $e^{z_0},e^{z_1},e^{z_2}$ | $e^2,\ e^1,\ e^0$ | $7.389,\ 2.718,\ 1$ |
| $\sum_i e^{z_i}$ | 三个数相加 | $11.107$ |
| $z_t$ | 正确类是「猫」，它在第 0 位，故 $z_t=z_0=2$ | $2$ |

**路 A：走改写后的式子**

```
第 1 步   log(11.107) = 2.4076                    ← 这一项就是 LSE
第 2 步   减去 z_t    2.4076 - 2
第 3 步   L = 0.4076
```

**路 B：走原始定义**

```
第 1 步   q_t = e^{z_t} / Σ = 7.389 / 11.107 = 0.6652    ← 就是 softmax 里"猫"那一项
第 2 步   L = -log(0.6652) = 0.4076
```

两条路都得到 **0.4076** ✓

**为什么它们必然相等？** 因为路 B 正好是路 A 那四步"倒着走"：路 A 把 $\log\frac{a}{b}$ 拆成两个 $\log$ 相减，路 B 就是把它们合回去再加上负号。所以这个校验真正要抓的不是数学错误，而是**改写时有没有抄错符号、有没有把 $z_t$ 的正负搞反、有没有漏掉负号**——这类笔误一手算就露馅。

**没有计算器怎么确认这几个数？**

- $e\approx2.7183$，所以 $e^2=7.389$；
- 三个加起来 $7.389+2.718+1=11.107$；
- $\ln 11.107$ 略大于 $2.4$，因为 $e^{2.4}=11.02$ → 得 $2.4076$；
- $7.389/11.107=0.6652$；反过来 $11.107/7.389=1.5033$，而 $e^{0.4}=1.4918$、$e^{0.41}=1.5068$，所以 $\ln 1.5033\approx0.4076$ ✓。

**0.4076 是什么概念？** 模型给「猫」66.5% 的概率。不算错，也远不算自信。作为对照：$q_t=99\%$ 时 Loss $0.01$，$q_t=10^{-8}$ 时 Loss $18.4$（见 A.3 第 (1) 点那张表）。

**为什么要换成这种写法？** 因为它把「所有类」和「正确类」分开了：

| 项 | 依赖谁 | 作用 |
| --- | --- | --- |
| $\log\sum_i e^{z_i}$ | **全部** logits | 就是 LSE，唯一需要规约的地方 |
| $-z_t$ | 只有正确类 | 直接读出正确类的分数 |

回顾 Loss 的定义：
$$
\mathcal L=\log\Big(\sum_i e^{z_i}\Big)-z_t
$$

于是求导变得很直接：第一项用复合函数求导 $\frac{d}{dx}\log x=\frac{1}{x}$ 与 $\frac{\partial}{\partial z_k}\sum_i e^{z_i}=e^{z_k}$，得到 $\frac{e^{z_k}}{\sum_i e^{z_i}}=q_k$；第二项只在 $k=t$ 时给 $-1$。合起来：

$$
g_k=\frac{\partial \mathcal L}{\partial z_k}=q_k-\mathbf 1[k=t]
$$

这就是 $\mathbf q-\mathbf p$。

**为什么它就是 $\mathbf q-\mathbf p$？分两步看。**

**第一步：$\mathbf 1[k=t]$ 是个「开关」。** 方括号 $[\cdot]$ 叫**指示函数**（indicator）：括号里的条件成立就给 $1$，不成立就给 $0$。本例 $t=$ 猫（第 0 位），$K=3$：

| $k$ | 是哪一类 | 条件「$k=t$」成立吗 | $\mathbf 1[k=t]$ |
| --- | --- | --- | --- |
| 0 | 猫（正确类） | 成立 | **1** |
| 1 | 狗 | 不成立 | 0 |
| 2 | 鸟 | 不成立 | 0 |

**竖着读最右那一列**，得到一组数 $(1,0,0)$——只有正确类那一格是 1，其余全是 0。这叫 **one-hot（独热）向量**。

**第二步：硬标签下的 $\mathbf p$ 正好就是这组数。** 「标准答案」在这里的意思是「猫 100%、狗 0%、鸟 0%」，写成概率向量就是

$$
\mathbf p=(1,\ 0,\ 0).
$$

和上面那一列**一模一样**。所以

$$
p_k=\mathbf 1[k=t]
\qquad\Longleftrightarrow\qquad
\mathbf p=e_t=(0,\dots,0,1,0,\dots,0).
$$

这不是近似、不是类比：**逐元素完全相等**。$\mathbf 1[k=t]$ 只是「硬标签下的 $p_k$ 长什么样」的另一种写法。代进去就有

$$
g_k=q_k-\underbrace{\mathbf 1[k=t]}_{=\,p_k}
\qquad\Longrightarrow\qquad
\mathbf g=\mathbf q-\mathbf p .
$$

**为什么求导会自然给出 $\mathbf 1[k=t]$ 而不是 $p_k$？** 因为硬标签的 Loss 定义 $\mathcal L=-\log q_t$ 里**根本没有 $\mathbf p$**，只有下标 $t$。求导时「$-z_t$ 这一项」对 $z_k$ 求导，只有 $k=t$ 时给出 $-1$，其他位置给出 $0$——一个 $-1$ 加一圈 $0$，正是 $-\mathbf 1[k=t]$。认出这个开关就是 $\mathbf p$，$\mathbf q-\mathbf p$ 这个统一形式才浮现出来。

**代数字走一遍**（$\mathbf q=(0.665,0.245,0.090)$，$t=$ 猫）：

| $k$ | $q_k$ | $p_k=\mathbf 1[k=t]$ | $g_k=q_k-p_k$ |
| --- | --- | --- | --- |
| 0 猫 | 0.665 | 1 | $0.665-1=\mathbf{-0.335}$ |
| 1 狗 | 0.245 | 0 | $0.245-0=+0.245$ |
| 2 鸟 | 0.090 | 0 | $0.090-0=+0.090$ |

三项加起来 $-0.335+0.245+0.090=0$ ✓，就是前面说的零和。

**如果标签是软的**（蒸馏、label smoothing），$p_k$ 不再只能取 0 或 1，而是一组和为 1 的小数（例如 $\mathbf p=(0.7,0.2,0.1)$），那么 $g_k=q_k-p_k$ **一字不改**照样成立——正文 §1.2 就是从一般的 $p_k$ 推出来的。硬标签只是「$p_k$ 恰好只取 0 和 1」的那个特例。

**一句话**：$\mathbf q-\mathbf p$ 里的 $\mathbf p$，在硬标签下就是一个 one-hot 向量；而 $\mathbf 1[k=t]$ 正是把这个向量逐元素写出来的方式。两者说的是同一件事，前者强调「它是概率向量」，后者强调「它是一个开关」。

不想看求导的话，也可以这样理解——每条都能翻译成人话：

| 增大哪个 logit | loss 怎么变 | 变化速率 |
| --- | --- | --- |
| 错误类 $k\ne t$ | 上升 | $q_k$ —— 模型越相信这个错误类，增大它时 Loss 上升得越快 |
| 正确类 $t$ | 下降 | $1-q_t$ —— 正好是「还差的那部分概率」 |

**符号最容易看反，这里把两个方向都写死。**

**第一步：先定 $g_k$ 的读法。** $g_k=\dfrac{\partial\mathcal L}{\partial z_k}$ 的定义就是：**把 $z_k$ 增大一点点**（其他 logit 不动）时，Loss 的变化量。

注意「增大 $z_k$」是**被固定的那个动作**，所以两个式子问的都是同一件事——增大 $z_k$ 之后 Loss 怎么变；反过来「减小 $z_k$」的效果自然符号相反。三种情况一起列出来最不容易搞混：

| $g_k$ 的符号 | 把 $z_k$ **增大**时 Loss | 把 $z_k$ **减小**时 Loss | 想降 Loss，$z_k$ 该怎么处理 |
| --- | --- | --- | --- |
| $g_k>0$ | **上升** ↑ | **下降** ↓ | **减小** $z_k$ |
| $g_k<0$ | **下降** ↓ | **上升** ↑ | **增大** $z_k$ |
| $g_k=0$ | 不变 | 不变 | 不动 |

**「$g_k$ 的符号说明什么」，说直白一遍。** $g_k$ 只是一个带符号的数，它的符号只回答一个问题：

> **沿着「把 $z_k$ 增大」这个方向走一步，Loss 是上坡还是下坡？**

- $g_k>0$ → **上坡**：继续增大 $z_k$ 会让 Loss 变大 → 所以应该走反方向，也就是**减小** $z_k$；
- $g_k<0$ → **下坡**：继续增大 $z_k$ 会让 Loss 变小 → 所以应该继续往这个方向走，也就是**增大** $z_k$。

**这里的「方向」是严格一维的**：只改 $z_k$，其他 logit 全部固定不动。所以「方向」只有两个选项——**$z_k$ 增大**、**$z_k$ 减小**，没有第三个。这就是通常说的「梯度指向 Loss 上升最快的方向」在一维情形下的样子：它退化成一个带符号的斜率，符号告诉你哪边是上坡。（具体数字见下一步的表。）

**第二步：优化器是反着走的。** 它做 $\mathbf z\leftarrow\mathbf z-\eta\mathbf g$，也就是沿梯度的**相反**方向挪。把这条和第一步的结论合起来，按 A.1 的具体数字填一遍：

| 情况 | $g_k$ 的符号 | 「把 $z_k$ 增大」时 Loss 会 | 优化器实际对 $z_k$ 做的 | 代入 $\mathbf z=[2,1,0]$、$\eta=0.1$ |
| --- | --- | --- | --- | --- |
| 正确类「猫」($k=0$) | $g_t=-0.335$ **< 0** | **下降** | **增大**（$-\eta g_t=+0.0335$） | $2\to2.0335$ |
| 错误类「狗」($k=1$) | $g_1=+0.245$ **> 0** | **上升** | **减小**（$-\eta g_1=-0.0245$） | $1\to0.9755$ |
| 错误类「鸟」($k=2$) | $g_2=+0.090$ **> 0** | **上升** | **减小** | $0\to-0.009$ |
| （假想）某个类 | $g_k=0$ | 增大或减小都不变 | 不动 | 不动 |

**「与之相反」到底反的是什么？** 这句话容易含糊，把它落到一个具体的数上就清楚了。参数沿 $z_k$ 轴实际走的一步是

$$
\Delta z_k=-\eta\,g_k
$$

也就是「$g_k$ 乘上一个负常数」。所以：

- **「相反」反的是符号**：$\Delta z_k$ 与 $g_k$ 必然一正一负；
- **它本身并不指定「增大还是减小」**——那要看 $g_k$ 的符号：$g_k>0$ 时 $\Delta z_k<0$（减小），$g_k<0$ 时 $\Delta z_k>0$（增大）。

所以「参数的更新方向与梯度相反」的准确含义是：**$g_k$ 指向上坡（Loss 上升的方向），参数往下坡走**，两者方向相反；落到 $z_k$ 这一个数上，就是 $\Delta z_k$ 与 $g_k$ **异号**。

那个负号来自「减梯度」这个动作（$\mathbf z-\eta\mathbf g$ 里的减号），不是来自「因为希望 Loss 变小，所以人为给梯度加一个负号」这种理解。

**方向自检**：走完这一步，正确类的 logit 增大了、两个错误类的 logit 减小了，margin（正确类比其余好多少）变大 → Loss 变小 ✓。训练要的就是这个。

拿 A.1 的例子验算（$\mathbf z=[2,1,0]$、$t=$ 猫，此时 loss $=0.407606$）：

```
z_0: 2 → 2.0001    loss 0.407606 → 0.407573   变化 -3.35e-5  →  速率 -0.335 = q_t - 1 = 0.665 - 1  ✓
z_1: 1 → 1.0001    loss 0.407606 → 0.407631   变化 +2.45e-5  →  速率 +0.245 = q_1                    ✓
```

这两个「速率」就是对应的梯度分量（和精确值差一点点，是因为步长 $10^{-4}$ 还不够小）。

**为什么三项加起来必须是 0。** 先把「三项」点名：一行 logits 有 $K$ 个类，梯度就有 $K$ 个分量，**一个类一项**。本例 $K=3$，所以正好三项：

| 第几项 | 属于哪个类 | 公式（$k=t$ 时 $g_k=q_k-1$；$k\ne t$ 时 $g_k=q_k$） | 这一项的值，即 $g_k$ |
| --- | --- | --- | --- |
| 第 1 项 | 猫（正确类，$k=t=0$） | $g_t=q_t-1=0.665-1$ | $\mathbf{-0.335}$ |
| 第 2 项 | 狗（$k=1$） | $g_1=q_1$ | $+0.245$ |
| 第 3 项 | 鸟（$k=2$） | $g_2=q_2$ | $+0.090$ |
| **三项之和** | | $g_t+g_1+g_2$ | $\mathbf{0}$ |

最后一列算的是**梯度分量 $g_k$ 本身**，不是概率、也不是 Loss。它的单位是「Loss 的变化 ÷ $z_k$ 的变化」（一个斜率），所以 $+0.245$ 读作「$z_1$ 每增大 1，Loss 大约增大 0.245」。

直接加一遍：

$$
\underbrace{(q_t-1)}_{\text{第 1 项：正确类}}+\underbrace{\sum_{j\ne t}q_j}_{\text{其余 }K-1\text{ 项（本例 2 项）}}
=\Big(\sum_k q_k\Big)-1=1-1=0 .
$$

（中间那个等号只是重新分组：$q_t+\sum_{j\ne t}q_j$ 正好是全部概率之和 $\sum_kq_k=1$，再减去那个 $-1$。）

更本质的理由是：把三个 logit **同时**加同一个数，softmax 的概率不变、loss 也不变。既然「一起加」什么都不改变，梯度就不能含「公共分量」——它只能描述「谁该升、谁该降」的相对调整。这就是「梯度和为零」的全部含义，不是什么高深性质。

**顺带两个衍生结论**

1. 这个改写就是 `log_softmax` 的实现形式：$\log q_t=z_t-\mathrm{LSE}(\mathbf z)$，所以 $\mathcal L=\mathrm{LSE}(\mathbf z)-z_t$。论文式 (1) 里的「减最大值」只是给分子分母同除 $e^{z_{\max}}$，与这里完全等价。
2. 标签换成任意分布 $\mathbf p$（软标签 / 蒸馏）时，同样四步给出

$$
\mathcal L=-\sum_kp_k\log q_k=\log\Big(\sum_ie^{z_i}\Big)-\sum_kp_kz_k ,
$$

one-hot（$p_t=1$）时后一项就退化成 $z_t$。这也是梯度里出现的总是 $\mathbf q-\mathbf p$、而不是 $\mathbf q-e_t$ 的原因。

**(3) 一个必须认识的量：margin。** 论文全篇都在说它，定义很朴素：

$$
m=\text{正确类的 logit}-\log\big(\text{其他所有类的 } e^{z}\text{ 之和}\big).
$$

本例：$m=2-\log(e^1+e^0)=2-\log 3.718=0.687$。含义是「正确的那个比『其他所有加起来』好在哪」，用 logit 单位度量。

再看极端例子 $\mathbf z=[9,-9,-9]$、$t=0$（正确类 logit 是 $9$，两个错误类各是 $-9$）。按定义

$$
m=z_t-\log\Big(\sum_{j\ne t}e^{z_j}\Big)=9-\log\big(e^{-9}+e^{-9}\big)
$$

中间这个 $\log$ 怎么算，拆成三步：

**① 两个一样的指数先加起来**：$e^{-9}+e^{-9}=2e^{-9}$。所以 $\log(e^{-9}+e^{-9})=\log(2e^{-9})$。

**② 用对数的乘法法则** $\log(ab)=\log a+\log b$（$2$ 和 $e^{-9}$ 都是正数，可以用）：

$$
\log(2e^{-9})=\log 2+\log e^{-9}
$$

**③ 用 $\log e^{x}=x$**，即 $\log e^{-9}=-9$：

$$
\log(2e^{-9})=\log 2+(-9)=-9+\log 2
$$

代回去：

$$
m=9-\big(-9+\log 2\big)=9+9-\log 2=18-\log 2=18-0.6931=17.31
$$

最容易看丢的是最后这一步：**$9-(-9)=9+9=18$**——减去一个负数等于加上它。

（顺带回代可自查：$e^{-m}=e^{-(18-\log2)}=e^{\log 2}\cdot e^{-18}=2e^{-18}=3.05\times10^{-8}$，正是 §2.6 里那个 $s$。）

**17.31 就是「极其自信」的数字表达**，而它刚好越过 fp32 的 16.6。

## A.4 全文唯一需要记住的换算：其他类概率之和 $=e^{-m}$

这是把论文里所有「魔法数字」串起来的钥匙。

当 $q_t$ 接近 1 时，**其他所有类的概率加起来恰好等于 $e^{-m}$**。

验证：$\mathbf z=[9,-9,-9]$ 时，其他两类概率和 $=2\times1.523\times10^{-8}=3.05\times10^{-8}$；而 $e^{-m}=e^{-17.31}=3.05\times10^{-8}$ ✓。

**所以 $e^{-m}$ 有一个非常具体的物理意义：模型「押错」的总概率。** 论文里那个神秘的 $s$ 就是它。

| $m$ | $e^{-m}$（押错概率） | 含义 |
| --- | --- | --- |
| 0.69 | $5.0\times10^{-1}$ | 有一半概率押错 |
| 10 | $4.5\times10^{-5}$ | 押错概率 0.0045% |
| 16.64 | $5.96\times10^{-8}$ | ← **fp32 悬崖** |
| 17.31 | $3.05\times10^{-8}$ | 论文的例子 |
| 18.42 | $1.0\times10^{-8}$ | ← Adam 平衡点（$\epsilon=10^{-8}$） |
| 27.63 | $1.0\times10^{-12}$ | ← $\epsilon=10^{-12}$ 的平衡点 |
| 36.74 | $1.11\times10^{-16}$ | ← **fp64 悬崖** |

一句话：**论文里那些「5.5 / 16.6 / 18.4 / 36.7」，本质都是「押错概率有多小」的不同刻度。**

## A.5 浮点数：1.0 附近有一个「看不见的台阶」

fp32 在 1.0 附近能表示的数不是连续的，间距（台阶高）是 $2^{-23}=1.19\times10^{-7}$：

```
1.0000000        ← 台阶上的一个点
1.00000012       ← 下一个点（间距 1.19e-7）
1.00000024       ← 再下一个
```

**先把两个词分清楚：「台阶」和「半台阶」不是同一个东西。**

| 说法 | 指什么 | fp32 在 1.0 附近的数值 | 它是一个能存下来的数吗 |
| --- | --- | --- | --- |
| **台阶**（gap，也写成 ulp） | 两个**相邻可表示数**之间的距离 | $2^{-23}=1.19\times10^{-7}$ | **是**。台阶两端都是真实的浮点数（$1.0$ 和 $1.00000012$） |
| **半台阶**（half ulp，本文档记作 $u$） | 相邻两点**正中间**那条位置 | $2^{-24}=5.96\times10^{-8}$ | **不是**。它只是两个数之间的一条**分界线**，自己并不代表某个可存储的值 |

也就是说：**台阶是「刻度之间的距离」，半台阶是「距离的一半」——一个体积、一个位置。** 半台阶之所以是「吞不吞」的界线，唯一原因是舍入规则取「**就近**」：一个数落在 1.0 与 1.00000012 之间，离谁近就归谁，而分界点正好在正中间。

用 fp32 的三个具体值走一遍（$u=5.96\times10^{-8}$）：

| 要加到 1.0 上的 $x$ | 与半台阶比 | 它离哪个可表示数更近 | 舍入结果 |
| --- | --- | --- | --- |
| $x=3.0\times10^{-8}$ | 小于 $u$ | 离 $1.0$ 差 $3.0\times10^{-8}$，离 $1.00000012$ 差 $8.9\times10^{-8}$ → **离 $1.0$ 近** | $1.0$，$x$ **整个消失** |
| $x=5.96\times10^{-8}$ | 正好等于 $u$ | 两边**一样近**（各差 $5.96\times10^{-8}$）→ 平局时按「舍入到偶数尾数」，$1.0$ 的尾数是偶数 | $1.0$，$x$ **仍然消失** |
| $x=9.0\times10^{-8}$ | 大于 $u$ | 离 $1.00000012$ 差 $2.9\times10^{-8}$ → **离上面那个点近** | $1.00000012$，$x$ 变成**一整格** |

第三行值得单独看一眼：$x$ 只从 $5.96\times10^{-8}$ 涨到 $9.0\times10^{-8}$（不到一倍），结果却从「毫无反应」跳到「整整一格」。**这就是「台阶」这个词的由来——它不是渐变，是跳变。**

所以「任何比半台阶还小的量，加到 1.0 上都会被舍掉」这句话的准确读法是：

> $x<u$ ⟹ 一定被吞（离 $1.0$ 更近）；$x=u$ ⟹ 在 $1.0$ 这个位置上也被吞（平局归偶数尾数，而 $1.0$ 的尾数正好是偶数）；$x>u$ ⟹ 不被吞，但**只保留到一个台阶的精度**（$x$ 的细节仍然丢了）。

因为 1.0 和下一个点之间没有别的地方可去，这叫 absorption（吸收）。

**三个容易混的点**：

- **半台阶不是「小台阶」。** 它不是一个更精细的刻度，而是**两个刻度中间的空隙中点**，浮点数里没有任何一个数落在那里。类比：楼梯的**踏步**是台阶（能踩），**两级踏步的正中间高度**是半台阶（踩不到，只是分界）。
- **$u=2^{-p}$ 与「事实 2」是同一条规则的两种说法。** 两处出现的是**同一个数** $2^{-p}$，只是看问题的角度不同：
  - **「事实 2」（§零）讲的是「现象」**：$1+x$ 在什么条件下被舍回 $1.0$，条件写成 $x<2^{-p}$；
  - **「半台阶」（本节 A.5）讲的是「位置」**：$1.0$ 与下一个可表示数的正中间在哪，位置标作 $u=2^{-p}$。

  一句话：**事实 2 回答「越过哪条线会被吞」，半台阶回答「那条线画在哪」——问的是同一条线。**

  ⚠️ 顺带修正我前面写松了一处：**事实 2 用的是严格小于 $x<u$**，而上面的表格写成了「小于等于」。严格说，$x<u$ 才是任何情况下都必然被吞；$x=u$ 是**平局**，由「舍入到偶数尾数」裁决——在 $1.0$ 处尾数是偶数，所以也被吞；在 $1.00000012$（尾数是奇数）处则会进位到 $1.00000024$。文档只关心 $1.0$ 附近，两种写法结果相同，但记忆时用**严格小于**更保险。
- **它随精度变，而且是成倍变。** $p$ 加 1（有效位多一位），台阶和半台阶都减半：bf16 的半台阶是 $3.9\times10^{-3}$，fp32 是 $5.96\times10^{-8}$，相差 $2^{16}\approx6.6\times10^{4}$ 倍。所以 bf16 里「加到 1 上就消失」的量级是千分之几，肉眼都能感觉到。

一个类比：拿只能读到 0.1 mm 的尺子量 1 米长的桌子，再给它加 30 纳米厚的灰——读数不会变。但 30 纳米本身是个明确的长度，单独记录完全没问题。

**记住这一句：同一个数，单独存能保住，加到 1 上就消失。** 两个 bug 都从这里来。

各精度的台阶：

| 精度 | 有效位数 $p$ | 台阶 $2^{1-p}$（能存下，两端的点都真实存在） | 半台阶 $u=2^{-p}$（存不下，只是分界线；小于它的量加到 1.0 上必被吞） |
| --- | --- | --- | --- |
| bf16 | 8 | $7.8\times10^{-3}$ | $3.9\times10^{-3}$ |
| fp16 | 11 | $9.8\times10^{-4}$ | $4.9\times10^{-4}$ |
| fp32 | 24 | $1.19\times10^{-7}$ | $5.96\times10^{-8}$ |
| fp64 | 53 | $2.22\times10^{-16}$ | $1.11\times10^{-16}$ |

（记忆法：**台阶 = 两倍半台阶**。fp32 的 $1.19\times10^{-7}$ 与 $5.96\times10^{-8}$ 相差正好 2 倍，不是巧合。）

这张表里每个数字的来历（为什么 $p=24$、为什么台阶在 $[1,2)$ 上是 $2^{-23}$、为什么平局归偶数）见 **附录 B.1–B.4**。

## A.6 bug 1（Softmax Collapse）就是这几行算术

**先把这一节的 $s$ 认下来——它就是那个「小到会被吞掉」的量。**

| 名字 | 定义 | 本例（$\mathbf z=[9,-9,-9]$、$t=0$） |
| --- | --- | --- |
| $s$ | **其他所有类的指数之和**（减掉最大值之后）：$s=\sum_{j\ne t}e^{z_j-z_t}$ | $e^{-18}+e^{-18}=3.046\times10^{-8}$ |
| 别名 1 | $e^{-m}$ —— A.4 说的「**押错的总概率**」 | 同上 |
| 别名 2 | §1.4 里的 $s$，且 $m=-\log s$（本例 $m=17.31$） | 同上 |

$\mathbf z=[9,-9,-9]$，$t=0$，用 fp32。标准实现的实际计算过程：

```
① 减掉最大值        [0, -18, -18]
② 取指数            [1, 1.523e-8, 1.523e-8]
③ 求和             1 + 3.046e-8
④ 存回 fp32         1.0000000        ← 3.046e-8 < 半台阶 5.96e-8，被吞掉
⑤ 输出概率 q = 每项 / 总数  [1.0, 1.523e-8, 1.523e-8]
⑥ Loss = -log(q_t)  0.0              ← 真值应该是 3.046e-8
⑦ 梯度 = q − p（标签 [1,0,0]）  [1-1, 1.523e-8, 1.523e-8]
                              = [0, 1.5e-8, 1.5e-8]
```

**先分清这里的两个字母，它们不是一回事**：

| 字母 | 在哪几行出现 | 它是什么 | 本次的取值 |
| --- | --- | --- | --- |
| $\mathbf q$ | ⑤⑥⑦ | **算出来的**输出概率（每项 ÷ 总数），是 softmax 的结果 | $[1.0,\ 1.523\times10^{-8},\ 1.523\times10^{-8}]$ |
| $\mathbf p$ | 只在 ⑦ 出现一次 | **标签**（标准答案），硬标签下是 one-hot，**不经过任何除法** | $[1,\ 0,\ 0]$ |

所以 ⑤ 那个「概率」是 $\mathbf q$，不是 $\mathbf p$。而 $\mathbf p$ 天生是 $0/1$，既不会被舍入，也不参与求和——这正是下面那个不对称的根源。

### ⑥ 为什么算出 $0.0$，而真值是 $3.046\times10^{-8}$

关键在于：**⑥ 的输入不是「真实的 $q_t$」，而是 ⑤ 已经存成 $1.0$ 的那个数。** 分两步看：

1. ④ 把 $1+s=1.00000003046$ 舍成了 $1.0$，⑤ 按这个分母做除法，得到 $q_t=1.0/1.0=1.0$；
2. ⑥ 只是对 ⑤ 的结果取负对数：$-\log(1.0)=0$。

**先把 $q_t=\dfrac{1}{1+s}$ 这一步补上**（这一步是精确的，与浮点无关）：分子分母同乘 $e^{-z_t}$，

$$
q_t=\frac{e^{z_t}}{\sum_i e^{z_i}}\cdot\frac{e^{-z_t}}{e^{-z_t}}
=\frac{1}{e^{z_t-z_t}+\sum_{j\ne t}e^{z_j-z_t}}
=\frac{1}{1+s}
$$

看分母的形状就明白为什么偏偏是「$1+s$」：目标类那一项变成 $e^{0}=1$，其余 $K-1$ 项变成 $e^{z_j-z_t}$，加起来正好是 $s$。

**再取负对数**，只用一条对数法则 $\log\dfrac{a}{b}=\log a-\log b$：

$$
-\log q_t=-\log\frac{1}{1+s}
=-\Big[\underbrace{\log 1}_{=\,0}-\log(1+s)\Big]
=\log(1+s)
$$

即 $\log 1=0$，外面那个负号把 $-\log(1+s)$ 变成 $+\log(1+s)$。**所以这个等号是恒等式，不是近似。**

数值核对（精确算术）：$1+s=1.00000003046$ → $q_t=\dfrac{1}{1.00000003046}=0.99999996954$ → $-\log q_t=3.046\times10^{-8}$，与 $\log(1+s)=3.046\times10^{-8}$ 完全一致 ✓。

**这一步的计算本身完全正确，不是 bug**——$\log 1$ 就是 $0$。所谓「真值」，指的是**假如 $1+s$ 没有被舍掉**会得到什么：

$$
-\log q_t=-\log\frac{1}{1+s}=\log(1+s)=s-\frac{s^2}{2}+\cdots\approx s=3.046\times10^{-8}
$$

（二阶项 $\frac{s^2}{2}\approx4.6\times10^{-16}$，比 $s$ 小 8 个数量级，可以忽略，所以「真值」就取 $s$。）

两种算法对照：

| 算法 | 送进 $\log$ 的那个数 | $-\log$ 的结果 | Loss |
| --- | --- | --- | --- |
| 精确算术 | $1+s=1.00000003046$ | $\log 1.00000003046\approx3.046\times10^{-8}$ | $3.046\times10^{-8}$ |
| fp32（经过 ④） | $1.0$ | $\log 1.0=0$ | $0$ |

**责任不在 $\log$ 身上，在它的输入。** fp32 能表示的数在 $1.0$ 附近间隔 $1.19\times10^{-7}$，$1.00000003046$ 这个数**根本存不下来**，写进内存的那一刻就变成了 $1.0$。$\log$ 拿到的是一个已经被抹平的数字，它无论多精确都只能返回 $0$。

这也顺带说明了 Loss 与 $s$ 的关系：**Loss $\approx s$**（因为 $\log(1+s)\approx s$）。所以「Loss 显示 $0.0$」和「押错概率 $s$ 被吞掉」不是两件事，而是同一件事的两种说法。

**第 ⑦ 行是关键。** 第 0 个位置做的是「1 减 1」，得到**精确的 0**；第 1、2 个位置做的是「小数除以 1」，一点没损失。

于是：

| | 第 0 项 | 第 1 项 | 第 2 项 | 三项和 |
| --- | --- | --- | --- | --- |
| 真值 | $-3.05\times10^{-8}$ | $1.52\times10^{-8}$ | $1.52\times10^{-8}$ | **0** |
| 实际 | $0$ | $1.52\times10^{-8}$ | $1.52\times10^{-8}$ | $\mathbf{+3.05\times10^{-8}}$ |

**bug 的本质：不对称。** 同一个分母，目标类走的是「先除再减 1」（撞上台阶），其他类走的是「除以 1」（不撞台阶）。所以只有一份被判成 0，另一份还在，零和就破了。

顺带说清两件常被混淆的事：

- 不是溢出，也不是下溢。$3.05\times10^{-8}$ 在 fp32 里表示得清清楚楚，它只是**加到 1 上没反应**。
- 崩掉之后 Loss 显示为 0，但模型其实还有 $3\times10^{-8}$ 的「不确定度」，这个信息在 fp32 里被彻底抹掉了。

### 修复：换三处写法，逐处算数字

**修复不改公式，只换写法。** 标准实现里出错的是三处产物，它们各自有一个「代数上完全相等、浮点上好得多」的替身：

| 要算的量 | 标准实现的写法 | 修复版的写法 | 为什么两者代数上相等 |
| --- | --- | --- | --- |
| 其他类指数之和 $s$ | 不存在这个中间量，直接并进了分母 | $s=\sum_{j\ne t}e^{z_j-z_t}$，**单独算、单独存** | 本来就是它 |
| 目标类梯度 $g_t$ | $q_t-1=\dfrac{1}{1+s}-1$ | $-\dfrac{s}{1+s}$ | $\dfrac{1-(1+s)}{1+s}=-\dfrac{s}{1+s}$ |
| Loss | $-\log q_t=\log(1+s)$ | $\mathrm{log1p}(s)$ | $\mathrm{log1p}(s)$ 的定义就是 $\log(1+s)$ |

（这正是论文式 (3) 的 $g_t=-\dfrac{e^{-m}}{1+e^{-m}}$ 和式 (6) 的 $\mathcal L=\mathrm{softplus}(-m)$；$\mathrm{softplus}(x)=\mathrm{log1p}(e^{x})$，内部同样不构造 $1+\text{小量}$。）

**① 先把 $s$ 单独算出来**

```
s = exp(z1 - z0) + exp(z2 - z0)     ← 全过程没有 1 参与
  = exp(-18)     + exp(-18)
  = 1.5230e-8    + 1.5230e-8
  = 3.0460e-8                       ← 存进 fp32 完好无损
```

要点：**$s$ 从生成到存下来的每一步里，都没有和 1 相加过。** 两个 $1.523\times10^{-8}$ 相加是「小量加小量」，对 $s$ 来说这只是**满精度**（相对误差 $\sim u$，不超过一个 ulp），不会塌成 0。

对比标准实现：它从来没有单独存过 $s$——$s$ 一出生就被塞进 $1+s$ 里，紧接着就没了。

**② 目标类梯度写 $-\dfrac{s}{1+s}$，而不是 $q_t-1$**

```
标准：q_t = 1/(1+s) = 1/1.0 = 1.0        ← s 在分母，被 1 吞掉
      g_t = q_t - 1 = 1.0 - 1.0 = 0      ← 两个 1 相减，精确的 0
修复：g_t = -s/(1+s) = -3.046e-8/1.0
                     = -3.046e-8         ✓
```

同一个 $1+s$、同样被舍成 $1.0$ 的分母，两种写法结果完全不同。差别只有一条：**$s$ 站在分子上，还是被吞在分母里。**

- 标准：$s$ 被「加进 1」，再想从 1 里把它捞出来 → 捞不到；
- 修复：$s$ 就在分子上；分母被舍成 $1.0$ 只让它带上 **半个 ulp 的乘性误差**（$1+s$ 舍入的相对误差 $\approx s\approx3\times10^{-8}$），而 $x/1.0=x$ 这一步是精确的，不再叠加。

有人会问：分母被舍成 $1.0$，不是引入了 $3\times10^{-8}$ 的绝对误差吗？是，但要看**相对**误差：$1+s$ 的真实值只比 $1.0$ 大 $3\times10^{-8}$（相对量），所以 $g_t$ 的相对误差也就 $\sim3\times10^{-8}$，即**误差不到一个 ulp**。这正是 §2.3 那句话的定量版：绝对值误差相同，但一个落在「相对误差 100%」的写法上，一个落在「相对误差 0.5 ulp」的写法上。

**③ Loss 用 $\mathrm{log1p}(s)$，而不是 $\log(1+s)$**

```
标准：log(1 + 3.046e-8)   → 先算 1+3.046e-8 = 1.0（吞掉），再 log(1.0) = 0
修复：log1p(3.046e-8)     → 不构造 1+s，直接给 ≈ s = 3.046e-8   ✓
```

$\mathrm{log1p}(x)$ 的含义就是「算 $\log(1+x)$，但按 $x$ 自己的精度算」。它在 $|x|$ 很小时直接用级数

$$
\log(1+x)=x-\frac{x^2}{2}+\frac{x^3}{3}-\cdots
$$

根本不需要先造出 $1+x$。取 $x=3.046\times10^{-8}$ 时，第一项就是 $3.046\times10^{-8}$，第二项 $\frac{x^2}{2}=4.6\times10^{-16}$ 比 fp32 的表示分辨率还小，看不见——所以返回的正是 $3.046\times10^{-8}$。

**④ 其他类的梯度 $g_j$ 不用改**

$$
g_j=\frac{e^{z_j-z_t}}{1+s}=\frac{1.523\times10^{-8}}{1.0}=1.523\times10^{-8}
$$

它本来就没走「先加 1、再减回来」这条路（分子里没有 1），标准写法下也是对的。**所以修复只需要动目标类那一项。**

**⑤ 修完之后，三项加起来**

$$
g_t+g_1+g_2=-3.046\times10^{-8}+1.523\times10^{-8}+1.523\times10^{-8}=0
$$

而且是**精确**的 $0$，不是「大约 $0$」：$s$ 恰好等于两份 $1.523\times10^{-8}$ 之和（同一个数乘 2 在二进制里是精确的），因此 $g_t=-s$ 也是精确的，三项一抵消就是 $0$。

**两种实现的全部差别**

| 量 | 标准实现 | 修复实现 | 真值 |
| --- | --- | --- | --- |
| Loss | $0.0$ ✗ | $3.046\times10^{-8}$ ✓ | $3.046\times10^{-8}$ |
| $g_t$ | $0.0$ ✗ | $-3.046\times10^{-8}$ ✓ | $-3.046\times10^{-8}$ |
| $g_1,\ g_2$ | $1.523\times10^{-8}$ ✓ | $1.523\times10^{-8}$ ✓ | $1.523\times10^{-8}$ |
| 三项和 | $+3.05\times10^{-8}$ ✗ | $0$ ✓ | $0$ |

**机制一句话**：修复并没有让 $1+s$ 变准（它照样被舍成 $1.0$），它只是**把 $s$ 从「会被 1 吞掉的位置」挪到「不会被 1 吞掉的位置」**。

| | $s$ 出现在哪里 | 会不会被吞 |
| --- | --- | --- |
| 标准实现 | $1+s$ 的加数里，之后又经 $1/(1+s)$ 与 $\log(1+s)$ | **会** |
| 修复实现 | $-\dfrac{s}{1+s}$ 的**分子**；$\mathrm{log1p}(s)$ 的**自变量** | **不会** |

类比：问「杯里加了多少盐」，不要称「（杯+盐）总重 − 空杯重」（两次大数相减，差值全丢），要直接称盐。$-\dfrac{s}{1+s}$ 与 $\mathrm{log1p}(s)$ 就是「直接称盐」。

### 把两种实现各自从定义重推一遍

前面是「一行行看标准实现错在哪」，这一段换成「两条路各走一遍」，用同一组输入 $\mathbf z=[9,-9,-9]$、$t=0$、$K=3$、fp32。

**起点（两条路完全一样）**：交叉熵的定义

$$
\mathcal L=-\log q_t,\qquad q_t=\frac{e^{z_t}}{\sum_i e^{z_i}},\qquad
g_k=\frac{\partial\mathcal L}{\partial z_k}.
$$

**第 1 步：把 softmax 化成只含 $s$ 的形状（两条路都要用）**

分子分母同乘 $e^{-z_t}$，并把「除目标类以外」那部分单独命名：

$$
s:=\sum_{j\ne t}e^{z_j-z_t}
\qquad\Longrightarrow\qquad
q_t=\frac{1}{1+s},\qquad q_j=\frac{e^{z_j-z_t}}{1+s}\ (j\ne t).
$$

这一步是**精确的**，没有任何近似。（本例 $s=e^{-18}+e^{-18}=3.0460\times10^{-8}$。）

**第 2 步：标准实现的三条公式**

$$
\text{(a) } \mathcal L=-\log q_t=-\log\frac{1}{1+s}=\log(1+s),
$$
$$
\text{(b) } g_t=q_t-1=\frac{1}{1+s}-1,
$$
$$
\text{(c) } g_j=q_j=\frac{e^{z_j-z_t}}{1+s}.
$$

三条公式有一个共同点：**它们都要先把 $1+s$ 这个数算出来并存下**，也就是说 $s$ 必须先跨过一次「$+1$」。

代入 fp32（$\beta:=1+s=1.00000003046\to1.0$）：

| 公式 | 代入 | 得 |
| --- | --- | --- |
| (a) $\log(1+s)$ | $\log 1.0$ | $0$ ✗（真值 $3.046\times10^{-8}$） |
| (b) $\dfrac{1}{1+s}-1$ | $1.0-1.0$ | $0$ ✗（真值 $-3.046\times10^{-8}$） |
| (c) $\dfrac{e^{z_j-z_t}}{1+s}$ | $1.5230\times10^{-8}/1.0$ | $1.523\times10^{-8}$ ✓ |

**第 3 步：修复实现的三条公式，逐条推**

同样从第 1 步的结果出发，只换写法。

**(a′) 目标类梯度：把减法搬进分数里。**

$$
g_t=q_t-1=\frac{1}{1+s}-1=\frac{1-(1+s)}{1+s}=\frac{-s}{1+s}=-\frac{s}{1+s}.
$$

推导只用了「通分」一步。关键变化：**$s$ 现在是分子**。代入 fp32：

$$
g_t=-\frac{3.0460\times10^{-8}}{1.0}=-3.046\times10^{-8}\ \checkmark
$$

（**说准确一点**：分母确实被舍成了 $1.0$，所以误差不是零——

| 环节 | 精确吗 | 带来的误差 |
| --- | --- | --- |
| $1+s$ 的舍入 | 不精确 | $g_t$ 的**相对**误差 $\approx s\approx3.0\times10^{-8}\approx0.5u$，即半个 ulp（末位二进制可能差 1） |
| 再除以 $1.0$ | 精确（IEEE 754） | 不再叠加 |

合起来：$g_t$ 的相对误差是**半个 ulp**，也就是「最后一个二进制位可能不准」，这已经是 fp32 能给出的最好结果。而标准实现的误差是**一个 ulp 的绝对误差**，相对于 $g_t\approx3\times10^{-8}$ 就是 100%。**所以两者的区别不是「有没有误差」，而是「误差是乘性的还是加性的」**：乘性误差让末位抖动，加性误差把整个数吞掉。）

**(b′) Loss：换成不构造 $1+s$ 的函数。**

$$
\mathcal L=\log(1+s)=\mathrm{log1p}(s).
$$

这不是新的数学，只是同一件事的另一个写法：$\mathrm{log1p}(x)$ 的定义就是 $\log(1+x)$，但它在 $|x|$ 很小时**不构造** $1+x$（见 A.8）。代入 fp32：

$$
\mathcal L=\mathrm{log1p}(3.0460\times10^{-8})=3.046\times10^{-8}\ \checkmark
$$

**(c′) 其他类梯度：不用动。**

$$
g_j=\frac{e^{z_j-z_t}}{1+s}
$$

它本来就没有「$+1$ 再把 $s$ 捞回来」的动作（$s$ 不在分子里，也不在 $\log$ 的参数里），fp32 下是准的。**这一条两种实现完全相同。**

**(d′) 零和：自动成立。**

$$
g_t+\sum_{j\ne t}g_j=-\frac{s}{1+s}+\sum_{j\ne t}\frac{e^{z_j-z_t}}{1+s}
=\frac{-s+s}{1+s}=0 .
$$

代数上恒为 $0$；浮点上也是**精确**的 $0$，因为 $\sum_{j\ne t}e^{z_j-z_t}$ 恰好等于 $s$（同一个量），$s$ 与 $-s$ 逐位相消。

**第 4 步：两条数据流并排放**

```
标准：s ──► 1+s ──► q_t = 1/(1+s) ──┬──► q_t − 1        ⇒  0.0        ✗
                                     └──► −log q_t      ⇒  0.0        ✗

修复：s ──┬──────────────────► −s/(1+s)                ⇒ −3.046e-8    ✓
          └──────────────────► log1p(s)                ⇒  3.046e-8    ✓
```

差别只在图的左半段：标准实现让 $s$ **先进入 $1+s$、再从里面出来**；修复实现让 $s$ 直接走到终点，那个 $1+s$ 只在分母上出现——它带来的也只是不到一个 ulp 的乘性误差，不会把 $s$ 吞成 0。

**第 5 步：九步计算并排表（本例实际数值）**

| # | 这一步算什么 | 标准实现 | 修复实现 |
| --- | --- | --- | --- |
| 1 | 减掉最大值 | $[0,\,-18,\,-18]$ | $[0,\,-18,\,-18]$ |
| 2 | 取指数 | $[1,\ 1.5230\times10^{-8},\ 1.5230\times10^{-8}]$ | 同左 |
| 3 | 小量 $s$ | **不单独算**，直接并进分母 | $s=3.0460\times10^{-8}$ |
| 4 | 分母 $1+s$ | $1.00000003046\to\mathbf{1.0}$ | $1.00000003046\to1.0$（只在分母用） |
| 5 | 目标类概率 $q_t$ | $1/1.0=\mathbf{1.0}$ | 不需要 |
| 6 | Loss | $-\log 1.0=\mathbf{0.0}$ ✗ | $\mathrm{log1p}(s)=\mathbf{3.046}\times10^{-8}$ ✓ |
| 7 | $g_t$ | $1.0-1=\mathbf{0.0}$ ✗ | $-s/1.0=\mathbf{-3.046}\times10^{-8}$ ✓ |
| 8 | $g_1,\ g_2$ | $1.523\times10^{-8}$ ✓ | $1.523\times10^{-8}$ ✓ |
| 9 | 三项和 | $\mathbf{+3.05}\times10^{-8}$ ✗ | $\mathbf{0}$ ✓ |

**第 6 步：两个等价性等式（都成立，无近似）**

$$
\underbrace{-\log q_t}_{\text{标准 (a)}}=\log(1+s)=\underbrace{\mathrm{log1p}(s)}_{\text{修复 (b′)}},
\qquad
\underbrace{q_t-1}_{\text{标准 (b)}}=\frac{1-(1+s)}{1+s}=\underbrace{-\frac{s}{1+s}}_{\text{修复 (a′)}}.
$$

所以两种实现在**实数**上给出完全相同的 Loss 与梯度；差别 100% 来自「同一个表达式在 fp32 里先算哪一步」。第 5 步表里第 3–7 行的差距，就是这样产生的。

**第 7 步：一句话收束**

> 标准实现把答案写成「$1$ 加一个小量，再把它提取出来」；修复实现把答案写成「小量本身，外面套一个除法或一个专用函数」。**前者要做一次必然失败的提取，后者不做提取。**

## A.7 bug 2（Softmax Cancellation）也是几行算术

老师 $\mathbf z_T=[2,1,0]$，学生 $\mathbf z_S$ 和它只差 $10^{-7}$ 量级。标准做法是分别算两个 softmax 再相减：

```
p（老师）= [0.665240955, 0.244728471, 0.090030574]
q（学生）= [0.665240955, 0.244728471, 0.090030574]   ← 差 1e-7，这几位小数看不出
q - p    ≈ [1e-8, ...]                              ← 只剩舍入噪声
```

两个 $0.66$ 的数相减，结果只有 7 位有效数字；而我们要的信息在第 8 位。类比：用精确到克的卡车秤称两辆车再相减，去求「载重差 3 克」。

**还有第二层原因（更隐蔽）**：前向用 `softmax`，反向用 `exp(log_softmax)`，两条算式不完全一样。所以即使 $\mathbf z_S=\mathbf z_T$（差为 0），算出的 $\mathbf q$ 和 $\mathbf p$ 也**未必逐位相等**，相减会留下一个 $10^{-8}$ 的残差。这就是论文说的「完全相同也得到非零梯度」。

正确做法：**不算 $\mathbf q$ 和 $\mathbf p$，直接算「它们差多少」。** 一阶展开就能看懂（不需要论文式 9 的完整形式）：

$$
\frac{q_k}{p_k}=\frac{e^{z_{S,k}}/Z_S}{e^{z_{T,k}}/Z_T}=e^{\delta_k}\cdot\frac{Z_T}{Z_S}
\approx\frac{1+\delta_k}{1+\sum_i p_i\delta_i}\approx 1+\delta_k-\sum_ip_i\delta_i,
$$
$$
q_k-p_k=p_k\Big(\frac{q_k}{p_k}-1\Big)\approx p_k\underbrace{\Big(\delta_k-\sum_ip_i\delta_i\Big)}_{=:\,d_k}.
$$

**翻成大白话**：梯度 ≈ 该类概率 ×（「本类 logit 的变化」减去「所有类 logit 变化的加权平均」）。减掉平均是必须的——所有 logit 一起变不改变概率，那部分没有意义（又是平移不变性）。

代数字（$\delta=\pm1.192\times10^{-7}$，见 A.9；$\sum_ip_i\delta_i=-5.01\times10^{-8}$）：

```
d = δ - 平均值 = [-6.91e-8, +1.69e-7, +5.01e-8]
u = p * d      = [-4.60e-8, +4.14e-8, +4.51e-9]      ← 与论文精确值一致
```

而且当 $\delta=\mathbf 0$ 时，$d=\mathbf 0$、$u=\mathbf 0$、梯度**精确**为 0。这不是「近似很小」，是结构性为零。

论文的式 (9) 只是把这个近似写成**浮点上也成立的严格形式**（用 `expm1` / `log1p` 代替 $e^x-1$ 与 $\log(1+x)$）。理解为什么对，一阶展开就够了。

## A.8 `expm1` / `log1p` / `softplus` 为什么存在

| 你想算 | 直接写 | 毛病 | 该用 |
| --- | --- | --- | --- |
| $e^x-1$，$x$ 很小 | `exp(x) - 1` | $e^x$ 先变成 1，$x$ 没了 | `expm1(x)`：直接返回「比 1 多出来的那部分」 |
| $\log(1+x)$，$x$ 很小 | `log(1 + x)` | $1+x$ 先变成 1，$x$ 没了 | `log1p(x)`：库函数知道「这里有个 1，但要算准 $x$ 的贡献」 |
| $\log(1+e^x)$ | `log(1 + exp(x))` | $x$ 很负时 $e^x$ 被 1 吞掉 | `softplus(x)`：$x$ 很负时直接返回 $e^x$ |

三个做的是同一件事：**避免「加 1」这个动作把小数吞掉。** 没有新数学，只有更好的取值路径。

### `log1p` 这个名字怎么读

**`log1p(x)` 就是 $\log(1+x)$，读作 "log one plus x"。** 名字里的 `1p` 是「**1 +**」的缩写；从 C99 起成为标准库函数名，Python / NumPy / JAX / PyTorch 全都沿用。

对照记忆：`expm1(x)` $=e^{x}-1$，`m1` 是「**minus 1**」。两个名字的共同点是把「会和 $1$ 相加/相减的那个小量」**留在函数的参数里**，而不是先算 $1\pm x$ 再想办法。

### 为什么它比 `log(1+x)` 好：$x$ 从头到尾不被埋进 1 里

| $x$ | 写法 | 计算过程 | 结果 |
| --- | --- | --- | --- |
| $10^{-3}$ | `log(1+x)` | $1+x=1.001$（还存得下），再取 $\log$ | $9.9950\times10^{-4}$，相对误差 $\sim6\times10^{-5}$（掉 4 位） |
| $10^{-3}$ | `log1p(x)` | 直接用级数/带约减的算法 | $9.9950033\times10^{-4}$（满精度） |
| $3.046\times10^{-8}$ | `log(1+x)` | $1+x$ 先被舍成 $1.0$，$\log 1.0$ | $\mathbf{0}$（**全部丢失**） |
| $3.046\times10^{-8}$ | `log1p(x)` | 不构造 $1+x$ | $3.046\times10^{-8}$ ✓ |
| $10^{-16}$ | `log(1+x)` | $1+x$ 舍成 $1.0$ | $0$ |
| $10^{-16}$ | `log1p(x)` | 同上 | $10^{-16}$ ✓ |

一句话：**`log(1+x)` 是「先把 $x$ 埋进 1 里、再挖出来」；`log1p(x)` 是「压根不埋」。** 前者能不能挖出来取决于 $x$ 有没有超过半台阶，后者根本不存在这个问题。

### 什么时候该用、什么时候不必用

- **$|x|$ 小到会和 $1$ 混在一起**（大致 $|x|\lesssim10^{-3}$，与精度有关）→ 必须用 `log1p`；
- **$|x|$ 不小**（例如 $x=100$）→ `log(1+x)` 已经足够，`log1p` 没有额外好处；
- **定义域** $x>-1$（否则 $1+x\le0$，$\log$ 无意义）。

### 它在各个库里叫什么

| 环境 | 函数 |
| --- | --- |
| Python | `math.log1p(x)` |
| NumPy | `np.log1p(x)` |
| JAX | `jnp.log1p(x)` |
| PyTorch | `torch.log1p(x)` |
| C / C++（C99 起） | `log1p(x)` / `std::log1p(x)` |

### `softplus` 是什么：$\log(1+e^{x})$，ReLU 的「软」版本

定义一行：

$$
\mathrm{softplus}(x)=\log\big(1+e^{x}\big)
$$

名字也直白：**soft + plus**——它是 $\max(0,x)$（ReLU）的**光滑版本**。ReLU 在 $0$ 处有个折点（不可导），softplus 把那个折点磨圆了，其余地方几乎重合。顺带说明：$x$ 很大时 $\mathrm{softplus}(x)\approx x$，$x$ 很小（很负）时 $\mathrm{softplus}(x)\approx e^{x}\approx0$。

| $x$ | $\mathrm{softplus}(x)=\log(1+e^{x})$ | 说明 |
| --- | --- | --- |
| $-17.31$ | $3.046\times10^{-8}$ | $\approx e^{x}$ —— 几乎「关闭」，但**没有变成 0** |
| $-2$ | $0.1269$ | 折点附近 |
| $0$ | $0.6931=\log 2$ | 正好是 $\log 2$ |
| $2$ | $2.1269$ | |
| $10$ | $10.0000454$ | $\approx x$ |
| $100$ | $100$ | 在 fp32 里与 $x$ 逐位相同 |

**三个必须记住的性质**：

1. **两个分支**，这正是它防溢出的原因：
   - $x$ 大 → 返回 $\approx x$（如果硬算 $\log(1+e^{x})$，fp32 里 $x>88$ 时 $e^{x}$ 就溢出成 `inf`）；
   - $x$ 很负 → 返回 $\approx e^{x}$（如果硬算，$1+e^{x}$ 会被舍成 $1$，再取 $\log$ 得 $0$）。
   库里的实现大致是：$x>0$ 时用 $x+\mathrm{log1p}(e^{-x})$，$x\le0$ 时用 $\mathrm{log1p}(e^{x})$——**两条分支都不构造「$1+$ 小量」**。
2. **导数是 sigmoid**：
   $$
   \frac{d}{dx}\mathrm{softplus}(x)=\frac{e^{x}}{1+e^{x}}=\sigma(x)=\frac{1}{1+e^{-x}}
   $$
   这就是 §2.5(c) 里 $g_t=-\sigma(-m)$ 的来源：$\mathcal L=\mathrm{softplus}(-m)$ 对 $m$ 求导得 $-\sigma(-m)$，而 $-\sigma(-m)=-e^{-m}/(1+e^{-m})$ 正是 $-\dfrac{s}{1+s}$。
3. **$\mathrm{softplus}(0)=\log 2$**。这解释了 §2.5(a) 那个 $\mathbf z=[0,0,0]$ 的例子：$m=-\log 2$，于是 $\mathrm{softplus}(-m)=\mathrm{softplus}(\log 2)=\log(1+2)=\log 3=\log K$（$K=3$），结果正确。

**在本文档里它出现在哪**：论文式 (5)(6) 把 Loss 写成 $\mathcal L=\mathrm{softplus}(-m)$，也就是 $\log(1+e^{-m})=\log(1+s)$——**与 A.6 ③ 的 $\mathrm{log1p}(s)$ 完全等价**，因为 $\mathrm{softplus}(x)=\mathrm{log1p}(e^{x})$。

**和其它两个函数的关系**：三者是同一族，只是入口不同——

| 函数 | 定义 | 防的是 |
| --- | --- | --- |
| `expm1(x)` | $e^{x}-1$ | $e^{x}$ 被舍成 $1$，差值丢失 |
| `log1p(x)` | $\log(1+x)$ | $1+x$ 被舍成 $1$，$x$ 丢失 |
| `softplus(x)` | $\log(1+e^{x})$ | 上面两件事**同时**防止：$e^x$ 被吞以及 $1+e^x$ 被吞 |

**各库里的名字**：`np.logaddexp(0, x)`（NumPy，等价写法）、`jax.nn.softplus`、`torch.nn.functional.softplus`。

## A.9 论文例子里那个奇怪的 1.192

代码写的是 `z_S = z_T + [-1e-7, 1e-7, 0]`，但 $2.0$ 附近能表示的数间距是 $1.19\times10^{-7}$：

```
2.0 - 1e-7   最近的候选：2.0（差 1.0e-7） vs 2.0 - 1.19e-7（差 0.19e-7）
             → 舍入到 2.0 - 1.19e-7
1.0 + 1e-7   同理只能落到 1.0 + 1.19e-7
```

所以实际扰动是 $1.1921\times10^{-7}$，比 $10^{-7}$ 大 19.2%。论文的梯度值（$4.595\times10^{-8}$）比按 $10^{-7}$ 手算的（$3.855\times10^{-8}$）大 $1.192$ 倍，就是这个原因——**不是公式有问题，是 $10^{-7}$ 这个数本身在 fp32 里存不成原样。**

## A.10 Adam 为什么把噪声变成真步长

Adam 的更新量约等于 $\eta\cdot\dfrac{|g|}{|g|+\epsilon}$（下图第一列是梯度的绝对值，第二列就是前面那个分式的值）。取 $\epsilon=10^{-8}$：

| 梯度的绝对值 | 步长倍数 | 说明 |
| --- | --- | --- |
| $10^{-3}$ | 0.99999 | 满步长 |
| $10^{-7}$ | 0.91 | 还是满步长 |
| $10^{-8}$ | 0.50 | 还在推 |
| $10^{-9}$ | 0.09 | 开始松手 |
| $10^{-16}$ | $10^{-8}$ | 基本不动 |

**只要梯度比 $\epsilon$ 大，步长就几乎不变。** 于是：

- 真梯度 $10^{-3}$ 与舍入噪声 $10^{-8}$，在 Adam 眼里差别不大，都被当成「可以推」，**噪声被放大成真实步长**；
- 同时权重衰减一直在把参数往 0 拉，这会推高 margin、压低梯度；
- 直到梯度掉到 $\epsilon$ 以下，Adam 才「松手」，两者达平衡。

这也解释了 A.4 那张表里 $m=\log(1/\epsilon)$ 的来历：**「梯度 $\approx e^{-m}$ 掉到 $\epsilon$」的那一刻就是平衡点**。$\epsilon=10^{-8}$ → $m\approx18.4$。

一句话：**Adam 对梯度大小不敏感，这才是「极小但非零」的误差能升级成训练动力学的原因，也是 margin 最终由 $\epsilon$ 而不是由精度决定的原因。**

## A.11 为什么「没有 weight decay 就不停」、为什么「精度不同但平衡点相同」

- 平衡点 = 「Adam 想推」与「权重衰减想拉回 0」打平。没有 $\lambda$ 就没有对手，margin 会一路涨到梯度下溢（fp32 约 $m\approx81$）。
- 平衡点由 $\epsilon$ 决定（$\lambda|\theta|$ 这类量是 $O(1)$），与浮点精度无关。所以 Table 1 里 fp32 / bf16 / fp64 的修复版给出**同一组** 17.9 / 27.4 / 36.8。**修复之后，瓶颈从精度换成了超参数。**

## A.12 Slingshot 的因果链（一句话版）

> margin 涨过悬崖 → 目标类梯度被舍成 0 → Adam 的二阶矩以为「梯度从此没有了」，向 0 衰减 → 权重衰减把某个样本的 margin 拉回悬崖以下 → 目标类梯度「复活」，但分母还很小 → 更新量突然变大 → loss 尖峰 → 二阶矩重置 → 循环。

**核心：尖峰不是梯度变大了，而是分母在「梯度缺席期」变小了，回来时按满步长结算。**

## A.13 符号词典（看不懂时回来查）

| 符号 | 大白话 |
| --- | --- |
| $\mathbf z$ | logits，模型原始输出 |
| $z_k$ | 第 $k$ 个类的 logit，即 $\mathbf z$ 的第 $k$ 个分量。⚠️ 与「正确类编号 $t$」、与「概率 $q_k$」都不同 |
| $\mathbf z_S,\ \mathbf z_T$ | 学生 / 老师的 logits |
| $\mathbf q,\ \mathbf p$ | 学生 / 老师（或 one-hot 标签）的概率 |
| $t$ | 正确答案的编号 |
| $m$ | margin：正确类比「其他所有类加起来」好多少 |
| $e^{-m}$（本文档 §1.4 记作 $s$） | 押错的总概率，通常是个极小数 |
| $c_d$ | 悬崖：$m$ 超过它，目标类梯度被舍成 0；$c_d=p\ln2$ |
| $p$（在 $c_d$ 里） | 有效位数：8 / 24 / 53。⚠️ 与「概率 $\mathbf p$」重名，看上下文 |
| $u=2^{-p}$ | 1.0 附近的半台阶 |
| $\delta_{kj}$ | 克罗内克 δ（开关）：$k=j$ 给 1，否则给 0，就是单位矩阵的元素。⚠️ **与不带下标的 $\delta$ 不是同一个东西**（见 §1.2） |
| $\delta$ | $\mathbf z_S-\mathbf z_T$，师生 logits 之差（逐类的差） |
| $d$ | $\delta$ 减掉加权平均后的版本 |
| $s_k$ | 式 (9) 里的 $\log(q_k/p_k)$。⚠️ 与 §1.4 的 $s$ 重名 |
| $u_k$ | 式 (9) 里的 $q_k-p_k$。⚠️ 与台阶 $u$ 重名 |
| $\epsilon$ | Adam 的除数稳定项（默认 $10^{-8}$） |
| $\lambda$ | 权重衰减系数 |
| $\eta$ | 学习率 |
| $\sigma$ | sigmoid 函数 $1/(1+e^{-x})$ |
| $g_k$ | 第 $k$ 个 logit 的梯度，$=\dfrac{\partial\mathcal L}{\partial z_k}$；符号表示「增大 $z_k$ 时 Loss 上升还是下降」 |
| $\mathbf g$ | 把 $g_1,\dots,g_K$ 拼成的向量，即整个 logit 向量的梯度 |
| $\mathbf 1[k=t]$ | 指示函数（开关）：$k=t$ 给 1，否则给 0。竖着读就是 one-hot 向量，即硬标签下的 $p_k$ |
| LSE / softplus / expm1 / log1p | 四个防丢精度的函数（见 A.8） |
| 凹函数 / 凸函数 | 图像向上鼓（弦在曲线下方）的叫凹，$\log$ 是凹的；向下鼓（弦在曲线上方）的叫凸，$x^2$ 是凸的 |
| Jensen 不等式 | $\sum p_k\log y_k\le\log\sum p_ky_k$（$\log$ 凹），A.1(5) 里那个 $\ge$ 就是它乘 $-1$ 翻过来的 |
| KL 散度 $\mathrm{KL}(\mathbf p\|\mathbf q)$ | $\sum_kp_k\log\frac{p_k}{q_k}$，恒非负，只有 $\mathbf q=\mathbf p$ 时为 0 |
| `stop_gradient` | 前向照常算，反向当作常数 |

## A.14 建议的阅读顺序

1. **第一遍只看两件事**：A.4（$e^{-m}$ 是押错概率）+ A.5（1.0 附近的台阶）。其余全跳。
2. **第二遍看两个 bug 的算术**：A.6 / A.7。每行数字都能拿计算器验算。
3. **第三遍看 Adam**：A.10 / A.12，理解噪声为什么会被放大、尖峰怎么来的。
4. **最后回头看正文**：§2.2（$c_d=p\ln2$）、§3.2–3.5（式 9 的严格版）、§5.3–5.4（平衡点）。这时公式只是「把已经看懂的东西写严谨」。
5. **想补浮点底子**：附录 B。B.0 给五句话结论；B.6 把 §2.6 那几行算术落到 fp32 的位模式上；B.10 是一张「每个魔法数字的出处」对照表。

可以暂时跳过的：式 (5) 里 LSE 的下标细节、式 (10) 关于偏差修正的论证——它们影响严谨性，不影响理解。

## A.15 三个自测题

1. $\mathbf z=[5,-5,-5]$、$t=0$，fp32。会塌缩吗？
   （答：$m=10-\log2=9.31<c_{32}=16.64$，$e^{-m}=9.06\times10^{-5}$ 远大于半台阶 $5.96\times10^{-8}$，所以**正常**：Loss $9.06\times10^{-5}$，梯度 $[-9.06\times10^{-5},\ 4.54\times10^{-5},\ 4.54\times10^{-5}]$。要点：不是「logit 大就出事」，而是 margin 要够大。）
2. 同样 $\mathbf z=[20,-20,-20]$、$t=0$，换成 bf16。会塌缩吗？
   （答：$m=40-\log2=39.3\gg c_{16}=5.5$，会。而且 bf16 半台阶是 $3.9\times10^{-3}$，$m$ 只要到 5.5 就已经吞掉了。）
3. 为什么把 $\epsilon$ 调到 $10^{-2}$ 时，bf16 反而不塌缩？
   （答：平衡点 $\log(1/10^{-2})=4.61<c_{16}=5.5$，margin 还没到悬崖就被权重衰减拦住了。这说明「塌缩」不只取决于精度，也取决于优化器超参。）

---

# 附录 B：浮点数基础

附录 A 反复用到「台阶」「半台阶」「有效位数」「$1+x$ 被吞掉」这几个词，但都是**直接用**，没有从底层解释。这一节把它们的出处补齐：从 IEEE 754 的位布局开始，一步步推到本文档要用的每一条结论。

如果只想要结论，读 **B.0**；如果想知道为什么，从 **B.1** 顺序读。

## B.0 先给结论：五句话

1. 浮点数 = **变长的尺子**。指数位决定尺子能量到多大，尾数位决定尺子上有多少刻度。**两者独立**。
2. 有效位数是 $p=$ 尾数位 $+1$（有一个隐含的 1）。fp32 的 $p=24$，不是 23，更不是 32。
3. 刻度间距（ulp）**随数值大小翻倍**：fp32 在 $1$ 附近是 $1.19\times10^{-7}$，在 $10^6$ 附近是 $0.125$。
4. 舍入是**就近取整**，所以「半个 ulp」$u=2^{-p}$ 是「吞不吞」的分界线。$u$ 与 $\mathrm{ulp}(1)$ 差 2 倍。
5. 两种致命的失效：**吸收**（小量加到 1 上，整个数消失）与**抵消**（两个接近的数相减，结果只剩噪声）。本文档的两个 bug 各占一个。

## B.1 位布局：一个数由三段拼成

IEEE 754 的一个浮点数由三个字段组成：

$$
x=(-1)^{s}\times\underbrace{1.f}_{\text{尾数}}\times 2^{\,e-\mathrm{bias}}
$$

| 字段 | 位数（fp32） | 作用 | 决定 |
| --- | --- | --- | --- |
| $s$ 符号位 | 1 | 正负 | — |
| $e$ 指数位 | 8 | 存的是**偏移后**的指数 | **动态范围**（能表示多大 / 多小） |
| $f$ 尾数位 | 23 | 小数点后面的位 | **精度**（能分辨多细） |

**注意那个 $1.f$ 里的 $1$。** 因为任何非零二进制数都能写成 $1.\text{xxx}\times2^{k}$，开头这个 $1$ 从不变化，所以不用存——省下一位。于是

$$
p=\text{尾数位}+1 :
\qquad
\text{fp32}: 23+1=\mathbf{24},
\qquad
\text{fp64}: 52+1=\mathbf{53},
\qquad
\text{bf16}: 7+1=\mathbf{8}.
$$

**这就是 §零 表里那个 $p$ 的来历**，也是 $c_d=p\ln 2$ 里那个 $p$。

### 把三个数拆成位模式

`1.0`：

```
符号 0 │ 指数 01111111 (=127) │ 尾数 00000000000000000000000
       e - bias = 127 - 127 = 0，尾数 1.0 → 1.0 × 2^0 = 1.0
十六进制：0x3F800000
```

`6.5` 作为练习（$6.5=110.1_2=1.101_2\times2^{2}$）：

```
符号 0 │ 指数 10000001 (=129 = 2+127) │ 尾数 1010000...  ← 存的是小数点后那三位 101
       e - bias = 129 - 127 = 2，尾数 1.101_2 = 1.625 → 1.625 × 4 = 6.5  ✓
十六进制：0x40D00000
```

**一个非常好用的调试事实**：在同一个指数区间内，位模式当成无符号整数读，是**单调递增且相邻**的。所以

$$
\text{nextfloat}(x) = \text{float}(\ \text{bits}(x)+1\ ),
$$

`0x3F800000` 加 1 就是 $1+2^{-23}$。这两个数之间的所有实数，都没有任何浮点数能表示。

**术语中英对照**（读英文文档时对得上）：

| 中文 | 英文 | 备注 |
| --- | --- | --- |
| 尾数 / 有效数字 | mantissa / significand | 含隐含的 1 之后共 $p$ 位 |
| 指数 | exponent | 存储值要减去一个 bias |
| 偏置 | bias | fp32 是 127，fp64 是 1023，fp16 是 15 |
| 正规数 | normal number | 隐含 1 生效的数 |
| 次正规数 | subnormal / denormal | 指数已取到最小值，隐含 1 关闭，精度骤降 |
| 机器精度 | machine epsilon | 通常指 $u=2^{-p}$（定义不完全统一，用前先确认） |
| 半个 ulp | unit roundoff | 本文档记作 $u$ |

## B.2 指数位管范围，尾数位管精度

| 格式 | 总位数 | 指数位 | 尾数位 | $p$ | 十进制有效位 $\approx0.301p$ | 最小正规数 | 最大有限数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | 16 | 8 | 7 | 8 | 2.4 | $1.18\times10^{-38}$ | $3.39\times10^{38}$ |
| fp16 | 16 | 5 | 10 | 11 | 3.3 | $6.10\times10^{-5}$ | $65504$ |
| tf32 | 19 | 8 | 10 | 11 | 3.3 | $1.18\times10^{-38}$ | $3.40\times10^{38}$ |
| fp32 | 32 | 8 | 23 | 24 | 7.2 | $1.18\times10^{-38}$ | $3.40\times10^{38}$ |
| fp64 | 64 | 11 | 52 | 53 | 16.0 | $2.23\times10^{-308}$ | $1.80\times10^{308}$ |

**先从这张表读出三件事。**

**（1）「fp32 精度是 32 位」是错的，是 24 位。** 7.2 位十进制，所以 `1.000000` 之后只剩一位左右可信——这解释了为什么 $3.046\times10^{-8}$ 加到 1 上就没了（见 B.6）。

**（2）bf16 与 fp32 范围完全一样，因为它们的指数位都是 8 位。** 事实上 bf16 就是 fp32 的**高 16 位**：符号 1 + 指数 8 + 尾数 7 = 16，把 fp32 的低 16 位砍掉正好是它。所以

> bf16 不是「小号的 fp32」，是「范围一样、精度砍到 8 位的 fp32」。

这正是 §零「事实 1」的内容：**范围与精度是两件独立的事**。

**（3）fp16 与 bf16 都是 16 位，但风险完全不同。** fp16 用 5 位指数换 10 位尾数，代价是：

| | bf16 | fp16 |
| --- | --- | --- |
| 最大有限数 | $3.39\times10^{38}$ | $65504$ |
| 最小正规数 | $1.18\times10^{-38}$ | $6.10\times10^{-5}$ |
| 需要 loss scaling 吗 | 不需要 | **需要**（否则梯度下溢成 0） |
| 精度 | 2.4 位十进制 | 3.3 位十进制 |

所以训练默认用 bf16：**宁可少一位精度，也不要一个 65504 的天花板**。当 $e^{z}$ 或激活值超过 65504 时，fp16 直接变 `inf`；bf16 要涨到 $3.4\times10^{38}$ 才会。

**次正规数在哪里。** 指数取到最小值后，隐含的 1 关闭，间隙固定在最小区间上，相对精度迅速崩掉。fp32 的最小正次正规数是 $2^{-149}\approx1.4\times10^{-45}$，之后就是 0。本文档的两个 bug **都与次正规数无关**——涉及的数（$10^{-8}\sim10^{-16}$）全都落在正规数区间，表示得毫无问题。

## B.3 台阶（ulp）随指数翻倍

这是「浮点」这个词的全部含义。

$$
\mathrm{ulp}(x)=2^{\lfloor\log_2|x|\rfloor-(p-1)}
\qquad\text{即}\qquad
2^{e}\le|x|<2^{e+1}\ \Longrightarrow\ \mathrm{ulp}=2^{\,e-p+1}.
$$

fp32（$p=24$）：

| $x$ 所在区间 | 台阶 ulp | 数值 | 直观 |
| --- | --- | --- | --- |
| $[0.5,1)$ | $2^{-24}$ | $5.96\times10^{-8}$ | |
| $[1,2)$ | $2^{-23}$ | $\mathbf{1.19\times10^{-7}}$ | ← 本文档说的「台阶」 |
| $[2,4)$ | $2^{-22}$ | $2.38\times10^{-7}$ | 翻倍 |
| $[1024,2048)$ | $2^{-13}$ | $1.22\times10^{-4}$ | |
| $[2^{20},2^{21})$ | $2^{-3}$ | $\mathbf{0.125}$ | $10^6$ 附近只能精确到 $1/8$ |

**每跨过一个 2 的幂，台阶翻一倍。** 所以「$1.19\times10^{-7}$」只在 $[1,2)$ 成立，不能当成 fp32 的通用精度。

### ⚠️ 一个容易被含糊掉的细节：$2.0$ 处的台阶不对称

$2.0$ 本身就是台阶上的点，向上和向下的邻居**不一样远**：

$$
2.0 \xrightarrow{\ \text{向下}\ } 2.0-2^{-23}=1.99999988079071
\qquad
2.0 \xrightarrow{\ \text{向上}\ } 2.0+2^{-22}=2.00000023841858
$$

因为 $[1,2)$ 用 $2^{-23}$、$[2,4)$ 用 $2^{-22}$。这就是为什么 **A.9 里算 $2.0-10^{-7}$ 用的是 $1.19\times10^{-7}$**：那个数落在 $2.0$ **下方**，归 $[1,2)$ 管。这条算术是对的，只是「$2.0$ 附近的间距」这个说法要指清楚方向。

### 而相对精度不变

$$
\frac{\mathrm{ulp}(x)}{x}\in[u,\ 2u).
$$

这是浮点最重要的一条性质：**不管 $x$ 是 $10^{-3}$ 还是 $10^{6}$，相对精度都在 $u$ 这个量级。** 所以乘法、除法、取对数这些「误差与结果成正比」的运算，到处都是同样的相对精度；而加减法没有这个性质——见 B.7。

## B.4 就近舍入与 unit roundoff $u$

真实数落到网格上要选一个点。默认规则（IEEE 754 规定、GPU 上也是这个）：

> **round-to-nearest, ties-to-even**：舍到最近的网格点；刚好在正中间时，舍到**尾数为偶数**的那个点。

平局的裁决规则为什么重要：**A.5 表格里 $x=u$ 那一行能不能被吞，全靠它。**

现在定义

$$
u=2^{-p}=\tfrac12\mathrm{ulp}(1) .
$$

- $\mathrm{ulp}(1)=2^{1-p}$：**两个相邻可表示数之间的距离**（一个体积，两端都真实存在）。
- $u=2^{-p}$：**正中间那条线**（一个位置，那里没有任何浮点数）。

所以「**台阶 = 两倍半台阶**」不是巧合，是定义。而 $x<u$ 会被吞掉的唯一原因，就是「就近」这两个字。

对任意正规数 $x$，正确舍入保证

$$
|fl(x)-x|\le u\,|x| .
$$

各格式的这两个数：

| 格式 | $p$ | $\mathrm{ulp}(1)=2^{1-p}$ | $u=2^{-p}$ |
| --- | --- | --- | --- |
| bf16 | 8 | $7.81\times10^{-3}$ | $3.91\times10^{-3}$ |
| fp16 | 11 | $9.77\times10^{-4}$ | $4.88\times10^{-4}$ |
| tf32 | 11 | $9.77\times10^{-4}$ | $4.88\times10^{-4}$ |
| fp32 | 24 | $1.19\times10^{-7}$ | $5.96\times10^{-8}$ |
| fp64 | 53 | $2.22\times10^{-16}$ | $1.11\times10^{-16}$ |

## B.5 四种失效模式

| 名字 | 英文 | 触发条件 | 后果 | 本文档哪里出现 |
| --- | --- | --- | --- | --- |
| **吸收** | absorption | $\lvert x\rvert<u$ 加到 $1$ 上 | $x$ 整个消失，$\mathrm{fl}(1+x)=1$ | **bug 1**（Softmax Collapse） |
| **抵消** | catastrophic cancellation | 两个几乎相等的数相减 | 有效位被清空，结果全是舍入噪声 | **bug 2**（Softmax Cancellation） |
| **溢出** | overflow | 超过最大有限数 | `inf`，之后全是 `nan` | §1.1 的「减最大值」、A.8 的 softplus 两分支就是为了防它 |
| **下溢** | underflow | 小于最小正规数 | 变次正规数，再小变 0 | fp16 训练里的梯度（所以要 loss scaling）；**不是** bug 1 的原因 |

**「吸收」这个名字的含义**：小的那个数被大的那个「吸收」掉了。它有个反直觉的特点——**同一个数，单独存完好无损，加到 1 上就彻底消失**：

$$
\mathrm{fl}_{32}(3.046\times10^{-8})=3.046\times10^{-8}\ \checkmark
\qquad\text{但}\qquad
\mathrm{fl}_{32}(1+3.046\times10^{-8})=1.0 .
$$

**「下溢」和「吸收」必须分清**，否则会得出错误的结论。$e^{-27}=1.9\times10^{-12}$ 在 bf16 里（最小正规数 $1.18\times10^{-38}$）表示得清清楚楚，远没到下溢，它只是**加不到 1 上**。所以把 bf16 换成 fp64 会缓解问题（$u$ 变小），换成一个「指数位更多」的格式则**完全没用**。

## B.6 把 §2.6 那几行算术落到位模式上

$\mathbf z=[9,-9,-9]$、$t=0$、fp32。第 ③ 行的结果是精确值 $1+s=1.00000003046$，写进 fp32 时发生的事：

```
网格点（十六进制 → 十进制）：
  0x3F800000 = 1.0
  0x3F800001 = 1.0 + 2^-23 = 1.00000011920929

要存的值：                    1.00000003046
平局线（half ulp = u）：       1.00000005960
                              ↑ 3.046e-8 < 5.96e-8，落在 1.0 这一侧
                              ↓
存下来：                      0x3F800000 = 1.0
```

**存下来的东西不是「大约 1」，是逐位精确的 1.0。** 之后 $\log$ 拿到的是 1.0，返回 0，一切都正确——错在输入已经被抹平。这就是 A.6 里「责任不在 $\log$，在它的输入」那句话的字面意思。

## B.7 抵消为什么比吸收更糟

本节给出一条能直接用的误差界公式。

设 $a,b$ 是真实值，$\hat a=\mathrm{fl}(a)$、$\hat b=\mathrm{fl}(b)$，则

$$
\mathrm{fl}(\hat a\pm\hat b)=(\hat a\pm\hat b)(1+\delta),\quad |\delta|\le u,
$$

而 $\hat a\pm\hat b=(a\pm b)+ (e_a\pm e_b)$，其中 $|e_a|\le u|a|$、$|e_b|\le u|b|$。于是

$$
\big|\mathrm{fl}(a\pm b)-(a\pm b)\big|\le u\,(|a|+|b|),
\qquad\text{相对误差}\ \le\ u\cdot\frac{|a|+|b|}{|a\pm b|}.
$$

**关键在于界的分母上是 $|a\pm b|$，不是 $|a|$ 或 $|b|$。**

- 当 $|a+b|\approx|a|$（同号、量级相近）时，因子 $\approx2$，和乘法一样安全；
- 当 $|a-b|\ll|a|$（异号、几乎相等）时，因子**爆掉**，这就是灾难性抵消。

代入 bug 2 的数字：$q_k,p_k$ 都在 1 附近，两者之差 $\sim10^{-7}$，于是

$$
u\cdot\frac{|q_k|+|p_k|}{|q_k-p_k|}
=5.96\times10^{-8}\times\frac{2}{10^{-7}}\approx\mathbf{1.19}.
$$

**相对误差界超过 100%**——意味着减出来的结果**一位正确数字都没有**，它就是舍入噪声。这解释了 A.7 里三行残差 $-4.595\times10^{-8}$、$4.144\times10^{-8}$、$4.513\times10^{-9}$ 为什么大小毫无规律：它们不是「错的答案」，是「没有答案」。

用一句话记住两者的区别：

| | 吸收 | 抵消 |
| --- | --- | --- |
| 丢的是什么 | **整个数**（连大小一起归零） | **有效位**（结果的相对精度） |
| 误差的参照物 | 加法中被吞的那一项 | 减法的**结果** |
| 结果形态 | 变成 $1.0$ / $0.0$ 这种「干净」的数 | 变成大小随机的噪声 |
| 危险性 | 高，但容易看出来（Loss 恰好是 0） | **更高，因为看不出来**（Loss 正常，梯度是垃圾） |

**加性丢失容易发现，乘性/相对误差才最难查。** 这就是论文 §2 的 bug 反而比 §3 的 bug 更容易被发现的原因。

## B.8 加法、乘法与求和的误差

| 运算 | 误差 + 界 | 性质 |
| --- | --- | --- |
| 乘、除 | $\le u\cdot\lvert\text{结果}\rvert$ | 相对误差恒为 $u$，**与量级无关** |
| 加、减 | $\le u\cdot(\lvert a\rvert+\lvert b\rvert)$ | 参照物是**较大的操作数**，结果小时相对误差爆炸 |
| $\log,\exp,\sqrt$ | 正确舍入时 $\le u\cdot\lvert\text{结果}\rvert$ | 好的 libm 满足 |
| $x/1.0$ | $\mathbf{0}$ | IEEE 754 要求除以 1 是恒等运算，**一步不丢** |

最后一行正是 A.6 ② 里「$s$ 除以 $1.0$ 不再叠加误差」的依据：$1+s$ 被舍成 $1.0$ 带来的**唯一**误差就是那一次舍入（$\approx s\approx0.5u$ 的乘性误差），除法本身不追加。

**累加**：$n$ 项朴素从左到右相加，最坏误差是 $\sim n\,u\sum_i|a_i|$，也就是**误差随项数线性增长**。所以

- 词表 $K=5\times10^4$ 的 softmax 求和，累加器必须用 fp32（甚至 fp64）而不是 bf16；
- 更稳的做法是成对求和 / Kahan 补偿，误差降到 $\sim\log n\cdot u$。

本文档的例子只有 $K=3$、求和只有 2 项，所以这条用不上——但知道它存在，能避免把「$K$ 很大时的漂移」误诊成论文里的那两个 bug。

## B.9 十进制小数不是二进制小数

这条与本文档无直接关系，但它会制造大量假 bug，值得单独记。

$0.1$ 的二进制是**无限循环**的：$0.1=1.6\times2^{-4}$，尾数 $1.1001100110011\ldots_2$ 一直重复。fp32 只有 24 位，必须截断，所以

$$
\mathrm{fl}_{32}(0.1)=0.100000001490116119384765625,
$$

误差 $1.49\times10^{-9}$，相对误差 $1.49\times10^{-8}$（在 $u$ 以内，符合预期）。同理 $0.2$、$0.3$、$10^{-7}$ 都不是精确的——**A.9 里那个 $1.192$ 就是这一条的实例**：$10^{-7}$ 在 fp32 里存的是 $1.0000000116861\times10^{-7}$，而更关键的是 $2.0-10^{-7}$ 这个运算只能落到最近的网格点上。

能精确表示的十进制小数，只有那些分母是 2 的幂的：$0.5$、$0.25$、$0.75$、$0.125$……以及所有整数（在位数够用的前提下）。

## B.10 本文档每个「魔法数字」的出处

| 文档里的说法 | 位置 | 追到哪里 |
| --- | --- | --- |
| bf16 与 fp32 的可表示范围一样 | §零 事实 1 | B.2：指数位都是 8 |
| bf16 只有 8 位有效数字 | §零 事实 1 | B.1：$p=$ 尾数位 $+1$ |
| $1+x$ 在 $x<2^{-p}$ 时舍成 1 | §零 事实 2 | B.4：就近舍入 + $u=2^{-p}$ |
| 台阶 $1.19\times10^{-7}$、半台阶 $5.96\times10^{-8}$ | A.5 | B.3 / B.4：$[1,2)$ 上 $\mathrm{ulp}=2^{1-p}$，$u=2^{-p}$ |
| 台阶 = 2 × 半台阶 | A.5 | B.4：定义如此 |
| $c_d=p\ln2$（5.5 / 16.6 / 36.7） | §2.2 | $e^{-m}=2^{-p}$ 两边取对数 |
| fp32 在 $1.0$ 附近放不下 $1+s$ | A.6 ④ | B.6：位模式直接对比 |
| $x/1.0$ 精确 | A.6 ② | B.8 最后一行 |
| A.9 的 $1.1921\times10^{-7}$ | A.9 | B.3（$2.0$ 下方的间距）+ B.9 |
| 换成 fp64 后悬崖推到 36.7 | §5.5、A.4 | $c_d=p\ln2$ 随 $p$ 增长，**不是消除** |

## B.11 五个常见误解

1. **「fp32 有 32 位，所以有 32 位精度。」** 有效位是 24 位（$p=24$），约 7.2 位十进制。剩下 8 位给了指数（范围）。
2. **「数太小就存不住。」** 单独存得住。$1.52\times10^{-8}$ 在 fp32 里分毫不差；它只在**和 1 相加**时消失。这是吸收，不是下溢。
3. **「改成 fp64 就没事了。」** 只是把悬崖从 $16.6$ 推到 $36.7$（$c_d=p\ln 2$）。训练中 margin 涨过 36.7 依然会塌缩，只是需要更长的训练。**修的是写法，不是精度。**
4. **「bf16 转成 fp32 就能找回信息。」** 不能。低位从一开始就不存在，转换只是补零。
5. **「只有加减会丢精度，乘除不会。」** 单次乘除同样舍入、同样带 $u$ 的误差。真正的区别是**误差的参照物**：乘除的误差与结果成正比，加减的误差与较大的操作数成正比。见 B.7 的公式。

## B.12 四个自测题

1. fp32 里，$x\approx1.05\times10^{6}$ 时相邻两个可表示数相隔多少？
   （答：$1.05\times10^6$ 落在 $[2^{20},2^{21})$，$\mathrm{ulp}=2^{20-23}=2^{-3}=\mathbf{0.125}$。所以在这个量级上，$10^{-3}$ 量级的变化**完全看不见**。）
2. 在 bf16 里，$x$ 要多大，$1+x$ 才不会舍回 $1$？
   （答：$x\ge u_{bf16}=2^{-8}=3.91\times10^{-3}$，也就是千分之四。换成 margin 就是 $e^{-m}\ge3.9\times10^{-3}\iff m\le5.5$——正是 $c_{16}$。）
3. tf32 的 $u$ 是 fp32 的多少倍？
   （答：$u_{tf32}=2^{-11}$、$u_{fp32}=2^{-24}$，比值 $2^{13}=\mathbf{8192}$。所以把 fp32 换成 tf32 做矩阵乘，精度掉三个多数量级，但范围一点没变。）
4. 为什么 $-4.595\times10^{-8}$ 这种数**看起来**很精确（给了 4 位有效数字），却被论文称为「纯噪声」？
   （答：那 4 位是结果**被舍入之后**的样子，与真值无关。按 B.7 的界，这个减法的相对误差界 $>100\%$，也就是真值可能在 $[-1.4\times10^{-7},\,6\times10^{-8}]$ 的任意位置。打印出来的位数只反映它是浮点数，不反映它有多准。）

