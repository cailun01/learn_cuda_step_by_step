# 概述

论文原文（OCR 版）：[A Fix for Softmax and Cross-Entropy](../../../markdowns/papers/A%20Fix%20for%20Softmax%20and%20Cross-Entropy.pdf_by_PaddleOCR-VL-1.6.md)

这篇论文没有提出新的学习算法，它做的是**数值实现层面的修补**：标准 softmax / log-softmax / cross-entropy 在有限精度下有两个 bug，作者把它们定位出来、给出代数等价的改写，并解释这两个 bug 会怎样通过 Adam 放大成 loss 尖峰、蒸馏漂移、以及 logit margin 的平衡点。

本文档的目标是把论文里"跳步"的推导补齐。核心结论其实只有一个，后面所有内容都是它的推论：

> **标准实现把"一个极小量与 1 相加"和"两个几乎相等的量相减"这两类会丢失有效位（cancellation / absorption）的运算，放在了整条计算链的关键位置上。**

其中最容易看不懂的两处，我单独做了完整推导：

- **§2.2**：精度悬崖 $c_d \approx 5.5/16.6/36.7$ 这些数字是怎么算出来的（答案是 $c_d = p\ln 2$，$p$ 是有效位数）。
- **§3.2–3.5**：式 (9) 那一串 $\delta \to d \to s \to u$ 的变换为什么成立，以及在防什么。

---

# 零、记号与两个前置事实

| 符号 | 含义 |
| --- | --- |
| $\mathbf z \in \mathbb R^K$ | 一行 logits（一个样本） |
| $t$ | 硬标签的目标类 |
| $\mathbf p$ | 目标分布（硬标签时为 one-hot $e_t$；蒸馏时 $\mathrm{softmax}(\mathbf z_T)$） |
| $\mathbf q=\mathrm{softmax}(\mathbf z)$ | 模型输出概率 |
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

在 1.0 附近，相邻浮点数的间距是 $\mathrm{ulp}(1)=2^{1-p}$，其中 $p$ 是有效位数。采用就近舍入（round-to-nearest）时，只要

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
g_t=q_t-1,\quad g_j=q_j\ (j\ne t).
$$

## 1.3 零和性质 = 平移不变性

$$
\sum_j g_j=\sum_j q_j-\sum_j p_j=1-1=0 .
$$

这个恒等式不是巧合：$\mathbf z\mapsto\mathbf z+c\mathbf 1$ 不改变 $\mathrm{softmax}$，所以损失对整体平移不变，梯度必须与 $\mathbf 1$ 正交。**后面所有"梯度不再零和"的问题，本质都是这条不变性在浮点下被破坏。**（[Delta-matching 笔记](./Delta-matching.md) 里 softmax 反向的 zero-row-sum 是同一件事在注意力场景下的版本。）

## 1.4 目标 logit 最大时的闭式（后面反复用）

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

概率与损失变成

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
| $-\dfrac{s}{1+s}$（论文修法） | 分子直接是 $s$ | 分母舍入为 1.0 也无所谓，结果 $\approx -s$ |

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
\sum_k g_k=\sum_{j\ne t}q_j=\frac{s}{1+s}=e^{-m}>0 .
$$

论文式 (4) 就是这个式子。**梯度总和不等于零了**，而且偏离量正好是被抹掉的那一份。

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

硬标签下损失只依赖目标类 $t$，直接把式 (5) 里的 $i_{\max}$ 换成 $t$：

$$
m=-\mathop{\mathrm{LSE}}_{j\ne t}(z_j-z_t)=\log\frac{1}{\sum_{j\ne t}e^{z_j-z_t}},
\qquad
\mathcal L=\mathrm{softplus}(-m).
$$

**不需要 $t$ 是最大类**：若 $t$ 不是最大类，$m$ 会是负数，$\mathrm{softplus}(-m)=\log(1+e^{-m})$ 依然等于 $-\log\mathrm{softmax}(\mathbf z)_t$（因为 $e^{-m}=\sum_{j\ne t}e^{z_j-z_t}$ 与谁最大无关）。

### (c) 为什么 autodiff 会自动给出正确的目标类梯度（论文式 7 的关键）

这是最容易困惑的一步：**损失里根本没有"$z_t$ 自己"的项，$g_t$ 从哪来？**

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

这保证不会出现 $\log(1+\text{负数})$ 的 NaN/虚数。工程上这很重要：一个"数学上应该非负"的量在浮点里变成 $-10^{-20}$ 就会毁掉整批训练。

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

代数上：

$$
\sum_kg_k=\sum_ku_k-\Big(\sum_kq_k\Big)r\approx r-1\cdot r=0 .
$$

**严格说这依赖 $\sum_kq_k=1$**（$q$ 由修复版 log-softmax 给出时仅到 1 个 ulp 以内），所以真实残差被压缩到 $|1-\sum q_k|\cdot|r|\sim u^2$ 量级，而不是字面上的精确 0。方向上的含义才是关键：**沿 $\mathbf q$ 方向投影掉残差**，而不是沿均匀方向。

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

因为 $2.0$ 附近的 ulp 是 $2^{-22}=2.384\times10^{-7}$，$1.0$ 附近是 $2^{-23}=1.192\times10^{-7}$。所以**实际进入计算的 $\delta$ 是 $\pm1.192\times10^{-7}$，而不是 $\pm10^{-7}$**——这正是论文梯度值比"$10^{-7}$ 线性估计"大 $1.192$ 倍的原因。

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
- fp32，$\epsilon\ge10^{-7}$：$\log(1/\epsilon)\le16.1<c_{32}$，**标准实现也能平稳收敛、不尖峰**（论文 §5 明确写了这一条）。这是对这个机制最有说服力的旁证：不动损失函数，只调 $\epsilon$ 就能开关尖峰。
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
- $\lambda|\theta_i|\ll1$ 时化为论文写的 $|g_i|\approx\epsilon\lambda|\theta_i|$。注意这一步的物理含义：**$\epsilon$ 把一个"死区"变成了一个正则项**。因为 $\epsilon$ 是分母的截断，$|g_i|\sim\epsilon$ 时 Adam 不再归一化，梯度与 $-\lambda\theta_i$ 直接平衡，等价于损失里加了 $\frac{\epsilon\lambda}{2}\|\boldsymbol\theta\|^2$，其梯度正是 $\epsilon\lambda\boldsymbol\theta$（Rosset 等、Soudry 等关于 margin maximizing / implicit bias 的结论）。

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
可以，但（i）有 cast 与吞吐成本；（ii）bf16 训练时损失算完还要写回低精度，问题的另一面（bf16 的 $c_{16}=5.5$）并不会消失；（iii）fp64 同样有自己的悬崖（Figure 5 下，$c_{64}=36.74$ 被 $\epsilon=10^{-16}$ 的平衡点 36.84 越过）。所以**提高精度只是把悬崖推远，重写公式才是去掉悬崖**——这与 Grokking_or_Glitching 笔记里对"float64 损失计算"的评价一致。

**Q2：$m$ 的定义里为什么要用"除最大项以外"的 LSE，而不是直接 $\max$？**
因为交叉熵含**所有**非目标类，$e^{-m}=\sum_{j\ne t}e^{z_j-z_t}$ 才是真正的"非目标总质量"。用 $\max-\text{second}$ 只是它的近似（[Grokking_or_Glitching 笔记](./Grokking_or_Glitching.md) 里那样做是为了给出吸收误差的严格界）。两者在"一个类主导"时数值接近，但只有 LSE 版本与损失严格等价。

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
| [Grokking_or_Glitching](./Grokking_or_Glitching.md)（Liu et al., 2026） | Softmax Collapse 的**参数动力学后果**：NFI（$W_G$ 与 $\mu_G$ 反平行增长）、吸收误差阈值 $23\ln2$、拦截手段（fp64 损失、梯度投影、末层 BatchNorm） | 本篇 §2.2 给出同一现象的另一套阈值刻画（$c_d=p\ln2$，用 margin 度量）；本篇 §3.6 说明为什么"投影"能救、但均匀投影只能救 $1/K$；本篇 §5 补上"为什么修复后 margin 会停住" |
| [Delta-matching](./Delta-matching.md) | 注意力 softmax **反向的 zero-row-sum** 在 FP8 下被破坏 | 同一个不变量的不同层面：那边是 $dS$ 的行和（softmax 的平移不变性），本篇是 logit 梯度的列和（交叉熵的平移不变性），都通过"沿正确分布方向投影残差"来修复 |

**两篇论文与本文合起来的一条主线**：softmax 家族的所有梯度都带一个"必须精确为零的投影分量"（零和 / 零行和）。低精度下这个分量最先被破坏，且破坏量恰好是 $\sim u$；而 Adam 会把这个 $\sim u$ 的偏差归一化成真实步长，于是数值误差升级为训练动力学。修复的共同思路不是"算得更准"，而是**用不产生相消的等价形式把这个不变量做成结构性保证**。
