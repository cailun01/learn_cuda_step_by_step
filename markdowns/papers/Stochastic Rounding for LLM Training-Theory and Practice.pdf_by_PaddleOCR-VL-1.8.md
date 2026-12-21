# Stochastic Rounding for LLM Training: Theory and Practice

> Source: <https://arxiv.org/html/2502.20566>

**Kaan Ozkara <sup>†</sup>**          **Tao Yu**          **Youngsuk Park**

UCLA kaan@ucla.edu          AWS AI taou@amazon.com          AWS AI pyoungsu@amazon.com

> † Work done during internship at AWS AI. Correspondence to: Youngsuk Park. *Our code is available here.*
>
> Proceedings of the 28th International Conference on Artificial Intelligence and Statistics (AISTATS) 2025, Mai Khao, Thailand. PMLR: Volume 258. Copyright 2025 by the author(s).

**Abstract.** As the parameters of Large Language Models (LLMs) have scaled to hundreds of billions, the demand for efficient training methods—balancing faster computation and reduced memory usage without sacrificing accuracy—has become more critical than ever. In recent years, various mixed precision strategies, which involve different precision levels for optimization components, have been proposed to increase training speed with minimal accuracy degradation. However, these strategies often require manual adjustments and lack theoretical justification. In this work, we leverage stochastic rounding (SR) to address numerical errors of training with low-precision representation. We provide theoretical analyses of implicit regularization and convergence under the Adam optimizer when SR is utilized. With the insights from these analyses, we extend previous BF16 + SR strategy to be used in distributed settings, enhancing the stability and performance for large scale training. Empirical results from pre-training models with up to 6.7B parameters, for the first time, demonstrate that our BF16 with SR strategy outperforms (BF16, FP32) mixed precision strategies, achieving better validation perplexity, up to 1.54× higher throughput, and 30% less memory usage.

## 1 Introduction

With the increased scale of LLMs, mixed precision (MP) training strategies ([Micikevicius et al., 2018](#bib.bib20)) has become the *de facto* training strategy. Compared to FP32 training, MP vastly increases the throughput without degrading the accuracy of the model by delegating some or most operations to 16-bit depending on the strategy used. On the other hand, vanilla BF16 training, which is even more efficient and faster than MP as every tensor and operations are in BF16 (with nearest rounding behavior for FP operations), has been shown to cause significant degradation in accuracy (see Figure 1 and ([Zamirai et al., 2021](#bib.bib35); [Rae et al., 2022](#bib.bib25))).

Previous efforts ([Zamirai et al., 2021](#bib.bib35); [Rae et al., 2022](#bib.bib25)) have proposed changing the default nearest rounding (NR) behavior of some operators to stochastic rounding (SR) ([Croci et al., 2022](#bib.bib7)), an unbiased estimator for quantization. Utilizing SR in the model update step of BF16 training improves the trained model performance compared to vanilla BF16 approach. Recent accelerators such as AWS Trainium instances enable SR for all downcasting operations (e.g. in GEMMs) in hardware level ([Fan et al., 2024](#bib.bib9); [Barth, 2022](#bib.bib2); [Muhamed et al., 2023](#bib.bib22)). However, there is still a clear performance gap between BF16+SR and MP for LLM training (for instance a 7% degradation in validation perplexity for BERT-base ([Zamirai et al., 2021](#bib.bib35)), and 2% degradation in validation loss for a 420M parameter decoder model ([Rae et al., 2022](#bib.bib25))). These works have used the same hyper-parameters for MP and SR training for a direct comparison.

<a id="fig-1"></a>![(Left) Performance summary of competing methods. Our BF16+SR strategy shows better perplexity, faster throughput, less memory usage and more robustnes](2502.20566v1/valloss.svg)

**Figure 1**: (Left) Performance summary of competing methods. Our BF16+SR strategy shows better perplexity, faster throughput, less memory usage and more robustness towards high learning rates compared to the state of the art mixed precision methods. (Right) Validation losses of competing methods while pre-training GPT-2 (350M). When employed with a relatively high learning rate, training with SR outperforms mixed precision strategy. If the same high learning rate is used for the mixed precision training we observe divergent training, which indicates robustness of SR to higher learning rates.

In this work, our primary goal is to understand the practical and theoretical properties of stochastic rounding (SR) in training of LLMs. We hypothesize that as stochastic rounding provides an unbiased estimator, it leads to improved performance in training with less error accumulated. However, stochastic and nearest rounding’s interactions with the widely adopted Adam optimizer ([Kingma and Ba, 2015](#bib.bib15)) have not been thoroughly examined in the literature. This lack of understanding presents an opportunity to explore how different rounding methods affect convergence and overall training dynamics. By investigating these questions, we aim to provide valuable insights, both practically–by improving training efficiency and accuracy–and theoretically–by advancing the knowledge of optimizer behavior under varying rounding conditions.

We reveal that, SR shows a lower quantization error compared to NR in the convergence bound. Empirically, we show that BF16+SR strategy can outperform state of the art (BF16, FP32) MP training in terms of accuracy for training billion scale LLMs (up to 7B in our experiments), while retaining all the advantages of BF16 training. Our detailed contributions are as follows:

- Theoretically, we analyze convergence properties of SR & NR in Adam in a non-convex setting (applied to the update step), and conclude that the additional convergence error due to SR is strictly smaller than error when NR is used. With appropriate choice of hyper-parameters (e.g. high learning rate) quantization error due to SR can be subsumed by Adam’s original convergence bound. - We demonstrate that training with SR implicitly regularizes the loss function by a quantization error penalty term. By examining training with small learning rates, we find that the penalty term may dominate and result in stagnation, which highlights the necessity of using higher learning rates for effective SR training. - We propose a BF16 AdamW optimizer ([Loshchilov and Hutter, 2019](#bib.bib19)), with SR applied to the model update step. This optimizer for the first time empirically outperforms mixed precision training, with higher throughput and less memory usage in training billion parameter language models.

**Outline.** In Section 2, first, we introduce the problem and necessary backgrounds on rounding options. Then, we motivate the use of stochastic rounding and examine the effect of learning rate. Next, in Section 3, we introduce the BF16-AdamW-SR algorithm utilizing stochastic rounding. In Section 4, we analyze the implicit regularization effect of SR, and compare the convergence behavior of AdamW under stochastic, and nearest rounding. Lastly, in Section 5, we present our experimental results showcasing superior efficiency and efficacy of training with BF16+SR compared to mixed precision (BF16, FP32) and (nearest rounding) BF16 training schemes. Proofs of results, additional experiments, and details can be found in appendices.

### 1.1 Related works

**Stochastic rounding.** SR is an alternative rounding approach to the canonical nearest rounding (NR) where high precision number is quantized to the nearest low precision value. While NR has the best worst error guarantees, it is biased. SR on the other hand, is an unbiased quantizer, as the probability of quantization is inversely proportional to the distance to low precision values, which makes it more suitable for training ML models to reduce accumulating errors across iterations [Gupta et al. (2015)](#bib.bib10). In particular, [Connolly et al. (2021)](#bib.bib6) shows that SR has better probabilistic error bounds when summing small numbers, as in deep learning applications, compared to nearest rounding. [Li et al. (2017b)](#bib.bib17); [Xia et al. (2023)](#bib.bib32) analyze error terms due to SR in gradient descent and show that for simple machine learning tasks (e.g. regression) SR gives competitive performance. [Zaheer et al. (2018)](#bib.bib34); [Rae et al. (2022)](#bib.bib25) apply SR for training $\leq$1B scale LLMs and argue that there is a performance discrepancy compared to mixed precision training or FP32 training.

**Efficient LLM training.** Traditional machine learning training algorithms generally rely on 32-bit representations (FP32) to avoid perturbing the training performance. Recently, many works have been proposed to lower the training costs without accuracy drop using various data types, such as FP16 ([Micikevicius et al., 2018](#bib.bib20)), BF16 ([Kalamkar et al., 2019](#bib.bib13)), FP8 ([Wang et al., 2018](#bib.bib31); [Sun et al., 2019](#bib.bib30)) and so on. [Micikevicius et al. (2018)](#bib.bib20) realized that FP16 operations can be utilized by keeping a FP32 master copy for accumulating the updates without accuracy degradation. [Zamirai et al. (2021)](#bib.bib35) showed that Kahan summation ([Kahan, 2006](#bib.bib12)) could be utilized to account for numerical errors of BF16 computations. [Yu et al. (2024)](#bib.bib33) used multiple-component floating-point to reduce errors during BF16 computations. Contrary to previous work, our method is able to match the performance of mixed precision training without introducing any auxiliary variables.

## 2 Motivation and Background

In this work, we are interested in minimizing a non-convex loss function $F:\mathbb{R}^{d}\rightarrow\mathbb{R}$, and in optimization problems of the form 

$$
\min_{x\in\mathbb{R}^{d}}F(x).
$$

We denote by $f:\mathbb{R}^{d}\rightarrow\mathbb{R}$ a random function computed on a mini-batch sampled from the underlying data distribution. Therefore, for any model parameters $x\in\mathbb{R}^{d}$, we have $\mathbb{E}\left[f(x)\right]=F(x)$. We assume $F$ is differentiable and that $\mathbb{E}\left[\nabla f(x)\right]=\nabla F(x)$ for all $x\in\mathbb{R}^{d}$. We use $f_{t}$ or $f(x_{t})$ to denote the random function evaluated with input batch sampled at time $t$.

### 2.1 Stochastic and nearest rounding

Here we define stochastic rounding and examine why it is more preferred to nearest rounding for training. Nearest (deterministic) rounding can be formalized as, 

$$
Q(x):=\mathrm{sign}(x)\cdot\Delta_{x}\cdot\Big\lfloor\frac{x}{\Delta_{x}}+\frac{1}{2}\Big\rfloor,
$$

 <span>(1)</span>

where $x$ is input with a higher precision compared to output (e.g. 32-bit and 16-bit representations), $\Delta_{x}=\lceil x\rceil-\lfloor x\rfloor$ is resolution, i.e. the distance between quantization levels, around $x$. Note, for non-uniform data types such as floating point representations the resolution depends on the magnitude of the input, which is denoted by the subscript $\Delta_{x}$. Nearest rounding is the default rounding mode for (IEEE) FP operations (such as summation/subtraction and so on); typically, a higher precision buffer is used and then the result is nearest rounded. If the operands are in different precision, the lower precision is upcast and standard FP operations are followed afterwards. Next, we define the stochastic rounding operation, 

$$
Q_{SR}(x):=\begin{cases}\lceil x\rceil,&\text{w.p.}\ \frac{x-\lfloor x\rfloor}{\Delta_{x}}\\ \lfloor x\rfloor,&\text{w.p.}\ \frac{\lceil x\rceil-x}{\Delta_{x}}\end{cases}.
$$

 <span>(2)</span>

The crucial property of SR is, contrary to nearest rounding, unbiasedness, $\mathbb{E}[Q_{SR}(x)]=x$. Unbiasedness property prevents stagnation (or imprecision), in expectation, particularly when two numbers of different magnitude is summed in the update step. As an example, consider the gradient step for the quantized model in the form $x_{t+1}=x_{t}+u$ where $u$ is the update that depends on learning rate and gradient information. When $u\ll x_{t}$, we have $Q(x_{t}+u)=x_{t}$; hence, stagnation occurs. However, with SR we have $\mathbb{E}[Q_{SR}(x_{t}+u)]=x_{t}+u$.

### 2.2 Effect of learning rate under SR

[Zamirai et al. (2021)](#bib.bib35); [Rae et al. (2022)](#bib.bib25) have attempted at BF16 training with SR but found out there is a performance gap with mixed precision training. Here, we present toy examples where this gap becomes more pronounced with a small learning rate, suggesting the necessity of using a higher learning rate for SR training. We model SR as a random walk and see that with small updates SR can take a long time to converge compared to higher precision training.

<a id="fig-2"></a>![Depiction of updates when full precision and quantized stochastic rounding updates are used in the toy example.](2502.20566v1/figs/toy_example.png)

**Figure 2**: Depiction of updates when full precision and quantized stochastic rounding updates are used in the toy example.

**Example.**Let $x_{0}=0$, we are interested in expected number of iterations $\mathbb{E}[T]$ where $T:x_{T}=1$ assuming 0 and 1 are consecutive quantization levels. Let the updates be $u_{t}=1/2$ for $t=0,1$ and $u_{t}=\epsilon$ for $t>2$. Note, with accurate full precision updates $x_{2}=1$, the next level is achieved in 2 steps. Whereas, for stochastic updates $T\leq 2$ w.p. $\frac{3}{4}$, and $T=n,n\geq 3$ w.p. $\frac{1}{4}(1-\epsilon)^{n-3}\epsilon$ (as seen in Figure 2). Consequently, we have $\mathbb{E}[T]>2$ for $\epsilon<\frac{1}{2}$; and $\mathbb{E}[T]\to\infty$ for decaying updates $\epsilon\to 0$.

**Example.** We also present a toy simulation example with a linear function. Consider a linear loss function, 

$$
f(x)=\begin{cases}-(x-2)+1&\text{for }x<3,\\ 0&\text{otherwise},\end{cases}
$$

iterated over with Adam optimizer using a decaying learning rate with minimum learning rate $1\times 10^{-5}$. When we initialize from $x_{0}=2$, FP32 updates converge in 4600 steps; whereas the BF16 stochastic rounding updates converge in average in 7700 steps (plots provided in Appendix C). And when the minimum learning rate is $5\times 10^{-5}$ SR converges in $\sim$4600 steps.

The toy examples indicate that SR can still result in stagnation. This stagnation can be prevented when the updates are larger. To this end, in the next sections we will conclude, both theoretically and empirically, choosing a higher learning rate for SR training is critical for a competitive performance. A caveat is, in practice, Adam is known to diverge with higher learning rates; we find that SR alleviates this in Section 2.3 and Section 5.

### 2.3 Robustness of Adam with SR

The examples so far implied that a higher learning rate is necessary for SR to be successfully employed. In practice, a higher learning rate results in unstable training of LLMs, even divergence. Such unstable training is associated with time-domain correlation of gradients in training with Adam optimizer. In particular, ([Molybog et al., 2023](#bib.bib21)) shows that as time-domain correlation increases, a lower learning rate is required for training. In Section 5, we observe that training with SR is more robust towards higher learning rates compared to BF16 nearest rounding training and (BF16-FP32) mixed precision training. We conjecture that additive noise while training with SR enables a learning rate-robust training by decorrelating the gradients. To formalize, we have the following proposition that demonstrates the decorrelation effect of SR in the simple toy setting in [Molybog et al. (2023)](#bib.bib21),

**Proposition 1.**

*Assume that gradient estimated at dimension $i\in\{1,\ldots,d\}$ and $t\in[1,\ldots,T]$ is composed of two Bernoulli parts $g[i,t]=g^{(1)}[i]+g^{(2)}[i,t]$, where $g^{(1)}[i]\sim\rho\times\text{Bernoulli}(\frac{1}{2})$ and $g^{(2)}[i,t]\sim\text{Bernoulli}(\frac{1}{2})$ are independent. For simplicity, we model SR perturbation as an additional independent term $\xi[i,t]\sim\Delta\times\text{Bernoulli}(\frac{1}{2})$, where $\Delta$ denotes aggressiveness of quantization (e.g. resolution); and $g_{SR}[i,t]=g^{(1)}[i]+g^{(2)}[i,t]+\xi[i,t]$. Then correlation among gradients across time-domain while training with SR is $\mathrm{cor}_{SR}=\frac{\rho^{2}}{1+\rho^{2}+\Delta^{2}}$, and without SR is $\mathrm{cor}=\frac{\rho^{2}}{1+\rho^{2}}$.*

Clearly, $\mathrm{cor}>\mathrm{cor}_{SR}$ and $\Delta$ reduces the correlation, hence, increases stability. Note, in practice, $\xi[i,t]$ is dependent on the gradients but there is no clear correlation. Our result holds as long as $\xi$ is not negatively correlated with gradients.

## 3 Adam Optimizer with SR

**AdamW with Stochastic Rounding and Shared Randomness**

```text
0:  Learning rate $\alpha_{t}$, beta parameters $(\beta_{1},\beta_{2})$, weight decay $\lambda$, reduced gradient $\nabla f(x_{t})$ at iteration $t$, number of devices $M$, $r^{m}_{t}$ random states for each device, $r^{(opt)}_{t}$ random state for the optimizer.
1:  $c_{1,0}\leftarrow 1$, $c_{2,0}\leftarrow 1$
2:  for $t=1$ to $T$ do
3:   for $m=1$ to M do
4:    $g_{t}\leftarrow\nabla f(x_{t})$ ## reduced gradient
5:    $m_{t+1}\leftarrow\beta_{1}\cdot m_{t}+(1-\beta_{1})\cdot g_{t}$
6:    $v_{t+1}\leftarrow\beta_{2}\cdot v_{t}+(1-\beta_{2})\cdot g_{t}^{2}$
7:    $\hat{m}_{t+1}\leftarrow\frac{m_{t+1}}{1-(\beta_{1})^{t}}$
8:    $\hat{v}_{t+1}\leftarrow\sqrt{\frac{v_{t+1}}{1-(\beta_{2})^{t}}}$
9:    $r\leftarrow r^{(opt)}_{t}$ ## set the same random state across ranks for optimizer
10:    $x_{t+1}\leftarrow Q_{SR}\Big(x_{t}-\Big(\alpha_{t}\cdot\frac{\hat{m}_{t+1}}{\sqrt{\hat{v}_{t+1}+\epsilon}}+\alpha_{t}\cdot\lambda\cdot x_{t}\Big)\Big)$ ## $r^{(opt)}_{t}$ is updated during SR
11:    $r\leftarrow r^{m}_{t}$ ## get the original random state
12:   end for
13:  end for
14:  return $x_{T}$
```

In this section, we present the AdamW algorithm with SR applied to the update step and shared randomness. Algorithm 1 assumes a distributed setup that consists of $M$ model replicas. In our experiments, every tensor in Algorithm 1 is in BF16 data type. At the start of every iteration, the devices receive reduced (aggregated) mini-batch gradients (line 4); Using the gradients, the optimizer states of Adam is updated (line 5,6). Before the update step, (line 9) we fork the random state such that every rank has the same randomness; otherwise, model replicas drift from each other, since same input in line 10 could be quantized to different model weights due to SR. As models diverge from each other, the computed/aggregated gradients deviates from its expectations, which will disrupt the training.

The model update (line 10) with SR is done by *dithering* ([Schuchman, 1964](#bib.bib27)), which temporarily upcasts to FP32 and adds with a uniform FP32 noise to the mantissa bits, and finally shifting out the fractional part; this implementation is standard and practically has nearly no overhead on throughput (also simulates the hardware implementation e.g. ([Barth, 2022](#bib.bib2))). Since the update does not coincide with the forward pass, where the memory usage is the highest, temporary FP32 tensors do not affect the peak memory occupied during training. Consequently, BF16 training and BF16+SR training report similar throughput and memory usage. Note that mixed precision training typically uses FP32 optimizer states (lines 5,6) storage & FP32 gradient communication (line 5), and keeps the master weights in FP32 (line 10). In contrast, our method adopts BF16 for all these variables.

For our theoretical result in Section 4, we consider operations in lines 4,5,6 to be computed in full precision for a simple analysis. We ablate the precision of these operations in Appendix C, where the performance difference with them in high precision vs. low precision is virtually non-existent. We further provide a proof sketch for the case where, for instance line 6 is also in low precision in Appendix B.

## 4 Theoretical Analysis

In this section, we start with implicit regularization effect of SR when combined with gradient descent. We utilize gradient descent for simplicity, general insights would translate to other first order optimization methods as well. Then, we move onto convergence properties of Adam when SR is used for parameter updates.

### 4.1 Implicit regularization under SR

Gradient descent is assumed to discretize a continuous function $x(t)$ which is defined by the ODE $\dot{x}(t)=l(x(t)):=-\nabla F(x(t))$ (also called gradient flow). The reason for discretization is because gradient updates xt+1=xt−α∇F(x(t))x_{t+1}=x_{t}-\alpha\nabla F(x(t)) are not computed continuously but only at discrete points. This results in modified gradient flow: $\dot{x}(t)=\tilde{l}(x(t))$, where $\tilde{l}(x(t)):=l(x(t))+\alpha l_{1}(x(t))+\alpha^{2}l_{2}(x(t))+\ldots$, here $l_{i}$ are error terms due to discrete approximation of gradient descent of the continuous function [Barrett and Dherin (2020)](#bib.bib1); [Smith et al. (2021)](#bib.bib29). Note that as $\alpha\rightarrow 0$ we have continuous updates, i.e. $\tilde{l}(x(t))\rightarrow l(x(t))$. Stochastic rounding (SR) introduces an additional error term such that the first order update is $\hat{l}(w):=l(w)+{\xi}_{\alpha}(w)$. Hence, the modified flow becomes $\tilde{l}(x(t)):=\hat{l}(w)+\alpha\hat{l}_{1}(x(t))+\alpha^{2}\hat{l}_{2}(x(t))+\mathcal{O}(\alpha^{3})$ where $\hat{l}_{i}$ absorbs the perturbed higher order terms due to SR and $\xi_{\alpha}(x)$ defined as a Bernoulli random variable:

**Lemma 1 (Effective gradient perturbation).**

$$
\xi_{\alpha}(x)=\begin{cases}&\frac{1}{\alpha}\Big(\lceil x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x))\Big)\\ &\qquad\text{w.p.}\ \frac{x-\alpha\nabla F(x)-\lfloor x-\alpha\nabla F(x)\rfloor}{\Delta_{x}},\\ &\frac{1}{\alpha}\Big(\lfloor x-\alpha\nabla F(x)\rfloor-(x-\alpha\nabla F(x))\Big)\\ &\qquad\text{w.p.}\ \frac{\lceil x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x))}{\Delta_{x}},\end{cases}
$$

*where Δx=⌈x−α∇F(x)⌉−⌊x−α∇F(x)⌋\Delta_{x}=\lceil x-\alpha\nabla F(x)\rceil-\lfloor x-\alpha\nabla F(x)\rfloor is the difference between quantization levels. Note that $\mathbb{E}[\xi_{\alpha}(x)]=0$ and variance is 𝔼[∥ξα(x)∥2]=1α2(⌈(x−α∇F(x)⌉−(x−α∇F(x)))⊤(⌊(x−α∇F(x)⌋−(x−α∇F(x))\mathbb{E}[\|\xi_{\alpha}(x)\|^{2}]=\frac{1}{\alpha^{2}}\Big(\lceil(x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x))\Big)^{\top}\Big(\lfloor(x-\alpha\nabla F(x)\rfloor-(x-\alpha\nabla F(x)\Big).*

Now we present the implicit loss function that is minimized when gradient descent with perturbed updates due to SR is employed.

**Theorem 1.**

*Let $F(x)$ be the loss function to be minimized, $\alpha$ be a constant learning rate, $\xi_{\alpha}(w_{t})$ be random vector quantization error while doing updates with SR. Then during gradient descent with SR on the loss function, implicitly, the following expected modified loss, $F_{SR}(x)$, is being optimized:* *Furthermore, for $\alpha\rightarrow 0,\alpha>0$ assuming that terms with first order dependence on $\alpha$ vanishes, we have that the second term vanished and from the third term we are left with 14∑i=1dΔxi|∇F(x)i|\frac{1}{4}\sum_{i=1}^{d}\Delta_{x_{i}}|\nabla F(x)_{i}|.*

Theorem 1 suggests that doing SR updates implicitly regularizes the loss function to minimize the error due to quantization via SR. This implies the model is optimized in a quantization aware manner. Under no quantization error case, e.g. when $\Delta_{x}\rightarrow 0$, the third term vanishes and we obtain the original implicit loss function in [Barrett and Dherin (2020)](#bib.bib1). Additionally, when $\alpha\rightarrow 0$ the quantization still has regularization effect that forces the gradients to be small. The strength of the effect depends on $\Delta_{x}$. Note that for a large $\Delta_{x}$ the quantization regularization may dominate and cause stagnation. Here, for simplicity we analyzed the case with gradient descent; the analysis could be extended to Adam optimizer following for instance [Cattaneo et al. (2024)](#bib.bib4). As shown in Appendix A, with this modified flow, there is a $\mathcal{O}(\alpha^{3})$ error between the true solution of gradient flow and discrete update (similar to [Barrett and Dherin (2020)](#bib.bib1)); For any biased rounding scheme, such as nearest rounding, there will be a $\mathcal{O}(\alpha)$ error difference between the true updates and modified updates at every iteration; consequently, at every iteration SR benefits from lower error in expectation (see Appendix A for details).

### 4.2 Convergence analysis of Adam with SR

Our analysis is based on extending the Adam analysis in [Défossez et al. (2022)](#bib.bib8) with SR. We consider the case with no momentum, i.e. $\beta_{1}=0$, the extension to the case with momentum can be done easily as in [Défossez et al. (2022)](#bib.bib8), effect of momentum is simply a multiplicative slow down term on all terms. For the analysis we make the following standard assumptions.

**Assumptions.** (i) $F$ is bounded below by $F^{*}$, (ii) bound on stochastic gradients, that is $\forall x\in\mathbb{R}^{d},\ \|\nabla f(x)\|_{\infty}\leq R\text{ a.s. }$, (iii) $F$ is smooth, i.e., $\forall x,y\in\mathbb{R}^{d},\quad\|\nabla F(x)-\nabla F(y)\|_{2}\leq L\|x-y\|_{2}$.

**Theorem 2 (No momentum, $\beta_{1}=0$).**

*Assuming access to full precision gradients, and learning rate $\alpha_{t}=\alpha\sqrt{\frac{1-\beta_{2}^{t}}{1-\beta_{2}}}$ with $\alpha>0$, when SR is used for the update step to obtain quantized weights, we have* *Here $\Delta=\max_{i}\Delta_{x_{i}}$, $G_{T}=\frac{1}{T}\sum_{t=1}^{T}\mathbb{E}\|\nabla F(x_{t})\|^{2}$ and $A$ is a constant that depends on $d,R,\beta_{2},\alpha$.*

Note that the first two terms are in common with analysis in [Défossez et al. (2022)](#bib.bib8) where the second term, Adam’s (non-vanishing) gap, is $2Rd\left(\frac{2R}{\sqrt{1-\beta_{2}}}+\frac{\alpha L}{1-\beta_{2}}\right)\ln\left(\frac{1}{\beta_{2}}\right).$ And the third term, (non-vanishing) quantization error, is due to error introduced by SR as $\frac{Rd\Delta L}{\sqrt{1-\beta_{2}}}\sqrt{\ln\left(\frac{1}{\beta_{2}}\right)}.$ Now we examine when the quantization error (third term) becomes negligible or dominant over Adam’s gap (second term).

**Corollary 1 (Comparison to full precision Adam).**

*Under $\Delta\ll\frac{\alpha}{\sqrt{1-\beta_{2}}}\sqrt{ln\left(\frac{1}{\beta_{2}}\right)}$ or $\Delta\ll\frac{R}{L}\sqrt{ln\left(\frac{1}{\beta_{2}}\right)}$, ‘$quantization\ error$’ in Theorem 2 becomes much smaller than non-vanishing gap in Adam.*

The effect of quantization error can be mitigated through hyper-parameters only and not solely dependent on the uncontrolled problem parameters (e.g. $L,R,d$). Note that with increased $\alpha$ the quantization error tends to be negligible, this is in parallel with our empirical observation that with high learning rate SR outperforms mixed precision training. Another observation we make is that error due to SR can dominate when $\beta_{2}\rightarrow 1$ and $\alpha=\mathcal{O}(1/\sqrt{T})$. Although, in practice $\beta_{2}<1$ is used ($\beta_{2}=0.95$ commonly for GPT models), in theory $\beta_{2}\rightarrow 1,\alpha=\mathcal{O}(1/\sqrt{T})$ diminishes the non-vanishing term in Adam error bound while resulting slow down for vanishing terms ([Défossez et al., 2022](#bib.bib8)), such cases will include a non-vanishing quantization error when SR is employed. Note that our theoretical observations is also in parallel with practical observations on performance drop with quantized training when $\beta_{2}\approx 1$ in ([Yu et al., 2024](#bib.bib33)).

### 4.3 Convergence analysis of Adam with NR

Here, we present the convergence analysis when NR is applied in the update step instead of SR. Note this corresponds to the mixed precision (MP) training where the update is in lower precision with NR but other parts (e.g. optimizer states) are in high precision.

**Theorem 3.**

*Under the same setting in Theorem 2, Adam with NR gives the following convergence bound*

Note that nearest rounding results in a larger error bound due to (i) multiplicative term of $\times 2$ in the second line in Theorem 3 and (ii) additional error term in third line (both colored in red), indicating favorable convergence behaviour for SR training. The distinction is caused by the biasedness of nearest rounding, while $L\Delta^{2}$ is due to the variance (squared error), other error terms are the results of bias of the error term. This result emphasizes the detrimental effect of the accumulating bias resulting from nearest rounding. Focusing on the new non-vanishing term of nearest rounding, we observe that a large $\alpha$ can make the term negligible; however, in that case Adam’s convergence errors start to hurt (second term in the bound). Therefore, getting rid of the new error term without perturbing Adam’s original terms is not plausible. For nearest rounding, with a decaying learning rate, e.g. $\alpha=1/\sqrt{T}$, the error explodes unless $\beta_{2}\rightarrow 1$.

**Remark.** The most related results are Theorem 1 from [Hou et al. (2019)](#bib.bib11) and Theorem 1,2 from [Li et al. (2017a)](#bib.bib16). Theorem 1 ([Hou et al., 2019](#bib.bib11)) uses nearest rounding for weight quantization in Adam optimizer without momentum term (similar to our Theorem 2) in a convex setting. To prevent error accumulations due to quantization bias, [Hou et al. (2019)](#bib.bib11) assumes that the diameter of weight space is bounded. As a result, even as $\Delta\rightarrow 0$, their bound includes a non-vanishing term that depends on diameter of the weight space which is not the case in our work. [Li et al. (2017a)](#bib.bib16) uses SR with gradient descent in convex setting and derives non-vanishing term in convergence bound similar to ours. However, since the vanilla stochastic gradient descent does not include any non-vanishing terms, there are no cases in their result where the quantization error can be subsumed by the original full precision bound such as ours. Another related result is [Chen et al. (2021)](#bib.bib5) Theorem 3.2, where the authors analyze the convergence of weight quantized Adam algorithm. Different than us, they assume $\ell_{2}$ bounds for gradient boundedness, which results non-vanishing term to implicitly depend on $d\sqrt{d}$ instead of $d$.

<a id="table-1"></a>**Table 1**: Validation perplexity of competing methods for GPT models.

| Method | GPT-2(350M) | GPT-2(770M) | GPT-Neo(1.3B) | GPT-Neo(2.7B) | GPT-Neo(6.7B) |
| --- | --- | --- | --- | --- | --- |
| BF16+SR (ours) | **14.07** | **12.63** | **10.46** | **10.22** | **10.05** |
| (BF16,FP32) MP | 14.45 | 12.83 | 10.48 | 10.31 | 10.11 |
| BF16 | 16.38 | 15.28 | 11.81 | 11.67 | 11.64 |

## 5 Experiments

We showcase the empirical success of our SR training paradigm by comparing to state-of-the-art mixed precision strategies. As far as we are aware, our results are the first to outperform mixed precision training while using full BF16<sup>1</sup><sup>1</sup> 1 except cross-entropy calculation for GPT-Neo, which is done in FP32 by default in code package. training with SR *without additional overhead and auxiliary tensors*. We first describe our experiment setting and then move on with the results.

### 5.1 Settings

**Baselines.** We compare with two widely-adopted mixed precision strategies: - O1-level: the native PyTorch’s automatic mixed precision (`torch.amp`), which patches functions to internally carry out Tensor Core-friendly operations in BF16, and operations that benefit from additional precision in FP32. Because casts occur in functions, model weights remain FP32; - O2-level: “almost BF16” mixed precision proposed in ([Micikevicius et al., 2018](#bib.bib20)), which maintains a high precision FP32 copy of the model as master weights and casts model weights (except batchnorm) and data to BF16 for forward & backward passes. It uses FP32 for optimizer states, optimization and collective operations (e.g. all-reduce & gradient accumulation) in distributed settings. O1-level mixed precision has more operations in FP32, hence, is slower in terms of throughput but can result in lower perplexity compared to O2-level mixed precision. We further augment our experiments with a full BF16 lightweight training strategy with *rounding-to-the-nearest* (as it is the default rounding mode for FP operations), where every tensor and operations, including optimizer states, are in BF16. Note, unless otherwise stated BF16 denotes BF16+default nearest rounding mode. Our SR strategy described in Section 3 still keeps every tensor in BF16 but modifies the final update step (line 10 in Algorithm 1) in optimization to be done with SR. For the sake of simplicity none of the strategies utilize ZeRO (optimizer sharding) ([Rajbhandari et al., 2020](#bib.bib26)) or fused AdamW implementations.

**Models.** We conduct experiments using GPT-2 medium and large models, with 350M and 770M parameters respectively ([Radford et al., 2019](#bib.bib24)); and GPT-Neo ([Black et al., 2021](#bib.bib3)) with 1.2B, 2.7B, 6.7B parameters. For GPT-2 experiments we follow nanoGPT ([Karpathy, 2022](#bib.bib14)) and for GPT-Neo we use NeMo repository <sup>2</sup><sup>2</sup> 2 [https://github.com/NVIDIA/NeMo](https://github.com/NVIDIA/NeMo).

**Hyper-parameters.** For each training strategy we use the same hyper-parameters except for the learning rate, which is individually tuned for each method. In particular, every competing method is trained with AdamW optimizer ([Loshchilov and Hutter, 2019](#bib.bib19)) with default GPT training parameters $\beta_{1}=0.9,\beta_{2}=0.95,\epsilon=1e{-}8$, and weight decay $0.1$ (except GPT-2 350M model where we used $0.2$ for stability); our method, Algorithm 1, also uses the same AdamW parameters. We defer more details (e.g. warmup schedule) to Appendix C.

**Training setup.** For GPT-2 (350M, 770M) we train, on 49B and 46B tokens for 100k iterations. For GPT-Neo (1.3B), we train on 40B tokens; for GPT-Neo (2.7B, 6.7B) we train on 20B tokens each for 20k iterations. More information on distributed training setup (e.g. global-micro batch sizes) can be found in Appendix C.

**Learning rate.** We individually tune the learning rate of each training strategy. We observe that our SR method works better with a learning rate that is 2−4×2-4\times of the default learning rate recommended in O1 and O2 mixed precision strategy. Such a learning rate may cause unstable or divergent training mixed precision strategy (Table 2), and full BF16 training with rounding-to-the-nearest. The default learning rates for GPT-2 and GPT-Neo models are from ([Liu et al., 2023](#bib.bib18); [Black et al., 2021](#bib.bib3)) respectively. We tune the maximum learning rate and leave the minimum learning rate as suggested by default settings similar to ([Ozkara et al., 2024](#bib.bib23)), see Appendix C for more details.

<a id="table-2"></a>**Table 2**: Default, tuned for mixed precision, tuned for SR learning rates ($\times 1e{-}4$); and whether mixed precision training **converges with SR’s learning rate**. Note SR converges in all cases.

| Model size | Default | MP | SR | MP converges |
| --- | --- | --- | --- | --- |
| 350M | 3 | 3 | 7 | $\times$ |
| 770M | 2 | 2 | 7 | $\times$ |
| 1.3B | 2 | 4 | 4 | ✓ |
| 2.7B | 1.6 | 4 | 5 | ✓ |
| 6.7B | 1.2 | 3.6 | 5.5 | $\times$ |

<a id="table-3"></a>**Table 3**: Throughput (sequences/second) of SR compared to O1 level mixed precision training (`torch.amp`).

| Method | GPT-2(350M) | GPT-2(770M) | GPT-Neo(1.3B) | GPT-Neo(2.7B) | GPT-Neo(6.7B) |
| --- | --- | --- | --- | --- | --- |
| BF16+SR (ours) | 501 | 254 | 125 | 84 | 43 |
| (BF16,FP32) MP | 469 | 224 | 105 | 57 | 28 |
| Gain | 1.07$\times$ | 1.14$\times$ | 1.19$\times$ | 1.47$\times$ | 1.54$\times$ |

<a id="table-4"></a>**Table 4**: Memory consumption (GB) per node; SR compared to O1 level mixed precision training (`torch.amp`).

| Method | GPT-2(350M) | GPT-2(770M) | GPT-Neo(1.3B) | GPT-Neo(2.7B) | GPT-Neo(6.7B) |
| --- | --- | --- | --- | --- | --- |
| BF16+SR (ours) | 186 | 208 | 184 | 171 | 184 |
| (BF16,FP32) MP | 234 | 298 | 206 | 197 | 232 |
| Tensor parallelism | 1 | 1 | 8 | 8 | 8 |
| Memory savings | $21\%$ | 30% | 11% | 13% | 21% |

<a id="table-5"></a>**Table 5**: Throughput of SR compared to O2 level mixed precision training evaluated in Megatron-LM.

| Method \GPT-Neo size | 1.3B | 2.7B | 6.7B |
| --- | --- | --- | --- |
| BF16+SR (ours) | 135 | 75 | 32 |
| (BF16,FP32) MP | 129 | 71 | 31 |
| Gain | 1.05$\times$ | 1.06$\times$ | 1.03$\times$ |

### 5.2 Results

Our main comparison is to (BF16, FP32) O1-level mixed precision training (`torch.amp`) as it achieves better (lower) perplexity compared to O2-level, and is natively supported by PyTorch. For throughput we also compare to O2-level, since it is considerably faster than O1-level as most of the operations are in BF16.

**Validation perplexity.** In terms of validation perplexity, we compare our BF16+SR strategy to BF16 and mixed precision training in Table 1. We observe our proposed method slightly outperforms mixed precision strategy, and significantly outperforms vanilla BF16 training. Although, our strategy does not use FP32 tensors it can converge to a better minimum thanks to being able to using a higher learning rate. In particular, we observe up to **2.6%** improvement in perplexity (GPT-2 (350M) compared to MP); for GPT-Neo the validation perplexity decreases are more conservative (for instance, **0.6%** on 6.7B) as the mixed precision models are already capable of achieving low perplexity. The difference in the perplexity gap would be higher if we trained for the same wall-clock time or with higher batch size to equate the memory usage.

**Throughput.** In Table 3, we compare to O1-level mixed precision strategy and observe that our method is considerably faster. The relative speed gain gets larger as the model size increases due to increasing number of model parameters in FP32 operations, data conversions and communication for the mixed precision strategy. For instance, we see a multiplicative gain of 1.54×\mathbf{1.54\times} for 6.7B model. Additionally, we compare the throughput to O2-level (almost BF16 training) in Table 5 using Megatron-LM repository ([Shoeybi et al., 2020](#bib.bib28)) since it has more efficient training implementations than NeMo. We observe that our BF16+SR strategy is only marginally faster, as almost all operations for O2-level is done in BF16 and only accumulations are in FP32.

**Memory.** As our BF16+SR training strategy uses only BF16 tensors without any auxiliary tensors, it is the most efficient strategy in terms of memory as can be seen in Table 4. Note that GPT-Neo experiments use tensor parallelism which shards the model across GPUs resulting in a smaller memory difference compared to TP=1. Table 4 indicates a $\mathbf{30\%}$ reduction for GPT-2 (770M) and $\mathbf{21\%}$ reduction for GPT-Neo (6.7B); the memory save is so significant that the training could support considerably larger models, batch sizes, or lower gradient accumulation steps.

**On shared randomness.** Throughout our experiments we share the randomness by keeping a designated random state for update steps as in Algorithm 1. The absence of shared randomness results in suboptimal performance due to model drift across different devices. When a large learning rate is employed without shared randomness, the SR strategy is prone to divergence. Conversely, with smaller learning rates, while divergence is mitigated, the final validation loss experiences a reduction in accuracy. The influence of shared randomness is also contingent upon the distributed computing setting. In particular, when sharding is utilized (e.g., via TP), its effect is more nuanced, as the majority of the model remains shared across devices, with the exception of components such as normalization layers and, in some cases, embedding layers.

Overall, we observe that BF16+SR strategy is faster, more accurate, and memory efficient compared to the state-of-the-art O1 and O2 mixed precision methods. Another advantage is, it is easy to implement and does not require substantial changes to the model or training process. To summarize our findings we report the results for GPT-Neo (2.7B) in Table 6. We defer the training loss curves, ablation studies and more details on experiments to Appendix C.

<a id="table-6"></a>**Table 6**: Overall comparison of all metrics for GPT-Neo (2.7B).

| Metric | MP | SR |
| --- | --- | --- |
| Validation ppl | 10.31 | **10.22** |
| Throughput (o1) | 57 seq/sec | **84 seq/sec** |
| Throughput (o2) | 71 seq/sec | **75 seq/sec** |
| Memory | 1572GB | **1371GB** |

**Downstream tasks.** In this work, our main focus is optimization and pre-training of LLMs. We pre-train models up-to 50B tokens, as a result we do not expect the models to do very well in downstream tasks. However, for the sake of a downstream training comparison, here, we report zero shot evaluation experiments on common reasoning tasks using the 2.7B model. The results in Table 7 indicates that BF16+SR is able to match the mixed precision downstream performance.

<a id="table-7"></a>**Table 7**: Comparison of mean zero-shot accuracies for various datasets under BF16+SR and (BF16, FP32) MP settings.

| Dataset / Accuracy | MP | SR |
| --- | --- | --- |
| hellaswag (acc) | $30.21\%$ | $30.40\%$ |
| hellaswag (acc norm) | $33.71\%$ | $34.42\%$ |
| arc-easy (acc) | $48.19\%$ | $47.43\%$ |
| arc-easy (acc norm) | $41.84\%$ | $42.21\%$ |
| arc-challenge (acc) | $21.84\%$ | $22.27\%$ |
| arc-challenge (acc norm) | $25.26\%$ | $26.71\%$ |
| openbookqa (acc) | $17.67\%$ | $19.20\%$ |
| openbookqa (acc norm) | $29.60\%$ | $29.66\%$ |
| piqa (acc) | $37.10\%$ | $36.50\%$ |

Note that both methods do not perform great in these tasks, as typically to excel in these tasks very long duration of pre-training (usually with number of tokens larger than 250B) or fine-tuning from an existent heavily pre-trained model is used. In the paper our main focus was pre-training/optimization with SR, where models were pre-trained for up to 50B tokens from scratch; hence, we are more interested in the perplexity/loss values similar to ([Yu et al., 2024](#bib.bib33); [Zamirai et al., 2021](#bib.bib35); [Rae et al., 2022](#bib.bib25)) does for quantized LLM training. Nonetheless, we conclude SR matches MP in downstream tasks in our experiments.

## 6 Conclusion

We demonstrate for the first time that low precision BF16 combined with SR training is a highly competitive approach for large-scale LLM training. Our theoretical analysis on Adam shows that, SR does not hinder convergence—its error can be absorbed within Adam’s natural tolerance, particularly when an appropriately large learning rate is applied. Updates with SR effectively lead to implicit quantization-aware training. These theoretical insights are in parallel to our empirical results, where BF16+SR is able to outperform mixed-precision strategies (BF16, FP32). Overall, SR training is lightweight, straightforward to implement, and offers significant advantages, including higher throughput, reduced memory usage, lower communication/network overhead, and improved validation perplexity. We note that our method generalizes in a straightforward manner to even lower precision such as FP8/4, which we leave as future works due to limited hardware support.

## Acknowledgment

We thank Haozheng Fan and Can Karakus for helpful discussions. We also thank Yida Wang and George Karypis for their support in AWS AI Research.

## References

<a id="bib.bib1"></a>Barrett and Dherin [2020] David GT Barrett and Benoit Dherin. Implicit gradient regularization. *arXiv preprint arXiv:2009.11162*, 2020.

<a id="bib.bib2"></a>Barth [2022] Antje Barth. Amazon ec2 trn1 instances for high-performance model training are now available, 2022. URL [https://aws.amazon.com/blogs/aws/amazon-ec2-trn1/](https://aws.amazon.com/blogs/aws/amazon-ec2-trn1/).

<a id="bib.bib3"></a>Black et al. [2021] Sid Black, Leo Gao, Phil Wang, Connor Leahy, and Stella Biderman. GPT-Neo: Large Scale Autoregressive Language Modeling with Mesh-Tensorflow, March 2021. URL [https://doi.org/10.5281/zenodo.5297715](https://doi.org/10.5281/zenodo.5297715).

<a id="bib.bib4"></a>Cattaneo et al. [2024] Matias D. Cattaneo, Jason Matthew Klusowski, and Boris Shigida. On the implicit bias of Adam. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp, editors, *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 5862–5906. PMLR, 21–27 Jul 2024. URL [https://proceedings.mlr.press/v235/cattaneo24a.html](https://proceedings.mlr.press/v235/cattaneo24a.html).

<a id="bib.bib5"></a>Chen et al. [2021] Congliang Chen, Li Shen, Haozhi Huang, and Wei Liu. Quantized adam with error feedback, 2021. URL [https://arxiv.org/abs/2004.14180](https://arxiv.org/abs/2004.14180).

<a id="bib.bib6"></a>Connolly et al. [2021] Michael P. Connolly, Nicholas J. Higham, and Theo Mary. Stochastic rounding and its probabilistic backward error analysis. *SIAM Journal on Scientific Computing*, 43(1):A566–A585, 2021. doi: 10.1137/20M1334796. URL [https://doi.org/10.1137/20M1334796](https://doi.org/10.1137/20M1334796).

<a id="bib.bib7"></a>Croci et al. [2022] Matteo Croci, Massimiliano Fasi, Nicholas J Higham, Theo Mary, and Mantas Mikaitis. Stochastic rounding: implementation, error analysis and applications. *Royal Society Open Science*, 9(3):211631, 2022.

<a id="bib.bib8"></a>Défossez et al. [2022] Alexandre Défossez, Leon Bottou, Francis Bach, and Nicolas Usunier. A simple convergence proof of adam and adagrad. *Transactions on Machine Learning Research*, 2022. ISSN 2835-8856. URL [https://openreview.net/forum?id=ZPQhzTSWA7](https://openreview.net/forum?id=ZPQhzTSWA7).

<a id="bib.bib9"></a>Fan et al. [2024] Haozheng Fan, Hao Zhou, Guangtai Huang, Parameswaran Raman, Xinwei Fu, Gaurav Gupta, Dhananjay Ram, Yida Wang, and Jun Huan. Hlat: High-quality large language model pre-trained on aws trainium. *arXiv preprint arXiv:2404.10630*, 2024.

<a id="bib.bib10"></a>Gupta et al. [2015] Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, and Pritish Narayanan. Deep learning with limited numerical precision. In *International conference on machine learning*, pages 1737–1746. PMLR, 2015.

<a id="bib.bib11"></a>Hou et al. [2019] Lu Hou, Ruiliang Zhang, and James T. Kwok. Analysis of quantized models. In *International Conference on Learning Representations*, 2019. URL [https://openreview.net/forum?id=ryM_IoAqYX](https://openreview.net/forum?id=ryM_IoAqYX).

<a id="bib.bib12"></a>Kahan [2006] William Kahan. How futile are mindless assessments of roundoff in floating-point computation?, 2006. URL [https://people.eecs.berkeley.edu/~wkahan/Mindless.pdf](https://people.eecs.berkeley.edu/~wkahan/Mindless.pdf). Accessed: 2024-10-08.

<a id="bib.bib13"></a>Kalamkar et al. [2019] Dhiraj Kalamkar, Dheevatsa Mudigere, Naveen Mellempudi, Dipankar Das, Kunal Banerjee, Sasikanth Avancha, Dharma Teja Vooturi, Nataraj Jammalamadaka, Jianyu Huang, Hector Yuen, Jiyan Yang, Jongsoo Park, Alexander Heinecke, Evangelos Georganas, Sudarshan Srinivasan, Abhisek Kundu, Misha Smelyanskiy, Bharat Kaul, and Pradeep Dubey. A study of bfloat16 for deep learning training, 2019. URL [https://arxiv.org/abs/1905.12322](https://arxiv.org/abs/1905.12322).

<a id="bib.bib14"></a>Karpathy [2022] Andrej Karpathy. NanoGPT. [https://github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), 2022.

<a id="bib.bib15"></a>Kingma and Ba [2015] Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In Yoshua Bengio and Yann LeCun, editors, *3rd International Conference on Learning Representations, ICLR 2015, San Diego, CA, USA, May 7-9, 2015, Conference Track Proceedings*, 2015. URL [http://arxiv.org/abs/1412.6980](http://arxiv.org/abs/1412.6980).

<a id="bib.bib16"></a>Li et al. [2017a] Hao Li, Soham De, Zheng Xu, Christoph Studer, Hanan Samet, and Tom Goldstein. Training quantized nets: A deeper understanding. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017a. URL [https://proceedings.neurips.cc/paper_files/paper/2017/file/1c303b0eed3133200cf715285011b4e4-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2017/file/1c303b0eed3133200cf715285011b4e4-Paper.pdf).

<a id="bib.bib17"></a>Li et al. [2017b] Hao Li, Soham De, Zheng Xu, Christoph Studer, Hanan Samet, and Tom Goldstein. Training quantized nets: A deeper understanding. *Advances in Neural Information Processing Systems*, 30, 2017b.

<a id="bib.bib18"></a>Liu et al. [2023] Hong Liu, Zhiyuan Li, David Hall, Percy Liang, and Tengyu Ma. Sophia: A scalable stochastic second-order optimizer for language model pre-training, 2023.

<a id="bib.bib19"></a>Loshchilov and Hutter [2019] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations*, 2019. URL [https://openreview.net/forum?id=Bkg6RiCqY7](https://openreview.net/forum?id=Bkg6RiCqY7).

<a id="bib.bib20"></a>Micikevicius et al. [2018] Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, and Hao Wu. Mixed precision training, 2018. URL [https://arxiv.org/abs/1710.03740](https://arxiv.org/abs/1710.03740).

<a id="bib.bib21"></a>Molybog et al. [2023] Igor Molybog, Peter Albert, Moya Chen, Zachary DeVito, David Esiobu, Naman Goyal, Punit Singh Koura, Sharan Narang, Andrew Poulton, Ruan Silva, Binh Tang, Diana Liskovich, Puxin Xu, Yuchen Zhang, Melanie Kambadur, Stephen Roller, and Susan Zhang. A theory on adam instability in large-scale machine learning, 2023. URL [https://arxiv.org/abs/2304.09871](https://arxiv.org/abs/2304.09871).

<a id="bib.bib22"></a>Muhamed et al. [2023] Aashiq Muhamed, Christian Bock, Rahul Solanki, Youngsuk Park, Yida Wang, and Jun Huan. Training large-scale foundation models on emerging ai chips. In *Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pages 5821–5822, 2023.

<a id="bib.bib23"></a>Ozkara et al. [2024] Kaan Ozkara, Can Karakus, Parameswaran Raman, Mingyi Hong, Shoham Sabach, Branislav Kveton, and Volkan Cevher. MADA: Meta-adaptive optimizers through hyper-gradient descent. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 38983–39008. PMLR, 21–27 Jul 2024. URL [https://proceedings.mlr.press/v235/ozkara24a.html](https://proceedings.mlr.press/v235/ozkara24a.html).

<a id="bib.bib24"></a>Radford et al. [2019] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. *OpenAI blog*, 1(8):9, 2019.

<a id="bib.bib25"></a>Rae et al. [2022] Jack W. Rae et al. Scaling language models: Methods, analysis & insights from training gopher, 2022. URL [https://arxiv.org/abs/2112.11446](https://arxiv.org/abs/2112.11446).

<a id="bib.bib26"></a>Rajbhandari et al. [2020] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: Memory optimizations toward training trillion parameter models. In *SC20: International Conference for High Performance Computing, Networking, Storage and Analysis*, pages 1–16. IEEE, 2020.

<a id="bib.bib27"></a>Schuchman [1964] L. Schuchman. Dither signals and their effect on quantization noise. *IEEE Transactions on Communication Technology*, 12(4):162–165, 1964. doi: 10.1109/TCOM.1964.1088973.

<a id="bib.bib28"></a>Shoeybi et al. [2020] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism, 2020. URL [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053).

<a id="bib.bib29"></a>Smith et al. [2021] Samuel L Smith, Benoit Dherin, David Barrett, and Soham De. On the origin of implicit regularization in stochastic gradient descent. In *International Conference on Learning Representations*, 2021. URL [https://openreview.net/forum?id=rq_Qr0c1Hyo](https://openreview.net/forum?id=rq_Qr0c1Hyo).

<a id="bib.bib30"></a>Sun et al. [2019] Xiao Sun, Jungwook Choi, Chia-Yu Chen, Naigang Wang, Swagath Venkataramani, Vijayalakshmi Viji Srinivasan, Xiaodong Cui, Wei Zhang, and Kailash Gopalakrishnan. Hybrid 8-bit floating point (hfp8) training and inference for deep neural networks. *Advances in neural information processing systems*, 32, 2019.

<a id="bib.bib31"></a>Wang et al. [2018] Naigang Wang, Jungwook Choi, Daniel Brand, Chia-Yu Chen, and Kailash Gopalakrishnan. Training deep neural networks with 8-bit floating point numbers. *Advances in neural information processing systems*, 31, 2018.

<a id="bib.bib32"></a>Xia et al. [2023] Lu Xia, Stefano Massei, Michiel E. Hochstenbach, and Barry Koren. On the influence of stochastic roundoff errors and their bias on the convergence of the gradient descent method with low-precision floating-point computation, 2023. URL [https://arxiv.org/abs/2202.12276](https://arxiv.org/abs/2202.12276).

<a id="bib.bib33"></a>Yu et al. [2024] Tao Yu, Gaurav Gupta, Karthick Gopalswamy, Amith R Mamidala, Hao Zhou, Jeffrey Huynh, Youngsuk Park, Ron Diamant, Anoop Deoras, and Luke Huan. Collage: Light-weight low-precision strategy for LLM training. In *Forty-first International Conference on Machine Learning*, 2024. URL [https://openreview.net/forum?id=LkJ6qOMv77](https://openreview.net/forum?id=LkJ6qOMv77).

<a id="bib.bib34"></a>Zaheer et al. [2018] Manzil Zaheer, Sashank Reddi, Devendra Sachan, Satyen Kale, and Sanjiv Kumar. Adaptive methods for nonconvex optimization. In S. Bengio, H. Wallach, H. Larochelle, K. Grauman, N. Cesa-Bianchi, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 31. Curran Associates, Inc., 2018. URL [https://proceedings.neurips.cc/paper_files/paper/2018/file/90365351ccc7437a1309dc64e4db32a3-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2018/file/90365351ccc7437a1309dc64e4db32a3-Paper.pdf).

<a id="bib.bib35"></a>Zamirai et al. [2021] Pedram Zamirai, Jian Zhang, Christopher R. Aberger, and Christopher De Sa. Revisiting bfloat16 training, 2021. URL [https://arxiv.org/abs/2010.06192](https://arxiv.org/abs/2010.06192).

**Appendix**

## Appendix A Implicit Regularization and Proof of Theorem 1

**Proof of Lemma 1.**

Gradient perturbation can be defined as the effective perturbation on the gradient that is induced by the update with SR. In other words, for gradient descent as an example, we have the following equality: 

$$
x-\alpha(\nabla F(x)+\xi_{\alpha})=Q_{SR}(x-\alpha\nabla F(x))
$$

As a result $\xi_{\alpha}$ is defined as: 

$$
\xi_{\alpha}(x):=\begin{cases}\frac{1}{\alpha}\Big(\lceil(x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x))\Big),&\text{w.p.}\ \frac{(x-\alpha\nabla F(x)-\lfloor(x-\alpha\nabla F(x)\rfloor}{\Delta}\\ \frac{1}{\alpha}\Big(\lfloor(x-\alpha\nabla F(x)\rfloor-(x-\alpha\nabla F(x)\Big),&\text{w.p.}\ \frac{\lceil(x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x)}{\Delta}\end{cases}.
$$

where Δ=⌈x−α∇F(x)⌉−⌊x−α∇F(x)⌋\Delta=\lceil x-\alpha\nabla F(x)\rceil-\lfloor x-\alpha\nabla F(x)\rfloor is the difference between quantization levels in terms of gradients. 𝔼[∥ξα∥2]=1α2(⌈(x−α∇F(x)⌉−(x−α∇F(x)))⊤(⌊(x−α∇F(x)⌋−(x−α∇F(x))\mathbb{E}[\|\xi_{\alpha}\|^{2}]=\frac{1}{\alpha^{2}}\Big(\lceil(x-\alpha\nabla F(x)\rceil-(x-\alpha\nabla F(x))\Big)^{\top}\Big(\lfloor(x-\alpha\nabla F(x)\rfloor-(x-\alpha\nabla F(x)\Big). Consequently, when $\alpha\rightarrow 0$, after some algebra, we have limα→0α𝔼[∥ξα∥2]=∑i=1dΔxi|∇F(x)i|\lim_{\alpha\to 0}\alpha\mathbb{E}[\|\xi_{\alpha}\|^{2}]=\sum_{i=1}^{d}\Delta_{x_{i}}|\nabla F(x)_{i}|.

∎

**Theorem (Restatement of Theorem 1.).**

*Let $F(x)$ be the loss function to be minimized, $\alpha$ be a small learning rate, $\xi_{\alpha}(x_{t})$ be random vector quantization error while doing updates with SR. Then, implicitly, the following expected modified loss, $F_{SR}(x)$, is being optimized:*

**Proof.**

Our proof follows similar logic to [Barrett and Dherin [2020]](#bib.bib1), but we consider the perturbation due to SR. We start by defining $\hat{l}(x):=l(x)+{\xi}_{\alpha}(x)$ which is the update due to gradient descent when SR is applied. To measure the introduced error due to taking steps using modified-perturbed flow we need to compare the continuous updates and discrete updates. Note, the discrete updates with perturbed gradient flow results in the following modified flow: Note that gradient descent (Euler method) is defined by $x_{t+1}=x_{t}+\alpha l(x_{t})$; in this work we are interested in the average path the discrete updates follow, i.e., $\mathbb{E}_{\xi}x_{t+1}=x_{t}+\alpha\mathbb{E}_{\xi}[\tilde{l}(x_{t})]$. The goal of backward error analysis is to compute $\hat{l}_{i}$s; here, we equate one step of gradient descent on original gradient flow with Taylor expansion via the modified-perturbed flow (in expectation). This yields,

Assuming ${l}(x)\neq 0$ (this corresponds to case where the local minimum is achieved and derivative of $\xi$ is not continuous) we have that expectation and differentiation operators commute due to Leibniz rule. Using zero mean property of $\xi$, therefore we have, Now we can compute $\hat{l}_{1}(x)$ as, Then we found the average perturbed-modified flow as: and we obtain the theorem statement. Note that with this modified flow, $\hat{l}_{1}$ is constructed such that there is a $\mathcal{O}(\alpha^{3})$ error between the true solution of gradient flow and discrete update, i.e. $\|\mathbb{E}_{\xi}x_{t}-x(t)\|<\mathcal{O}(\alpha^{3})$. This is similar to [Barrett and Dherin [2020]](#bib.bib1); hence, on average SR does not introduce additional error as expected due the non-biasedness. For any biased rounding scheme, such as nearest, $\mathbb{E}\xi_{\alpha}(x)$ in the update step cannot be cancelled, as a result there will be a $\mathcal{O}(\alpha)$ error difference between the true updates and modified updates at every iteration.

∎

## Appendix B Adam with quantized model updates convergence

### B.1 Proof of Theorem 2

**Theorem (Restated Theorem 2).**

*When SR is used for the update step to obtain quantized weights we have:*

**Adaptive updates.** Similar to [Défossez et al. [2022]](#bib.bib8) we define the following vectors iteratively. Note that $\hat{m}_{t,i}=(1-\beta_{1})m_{t,i}$ and $\hat{v}_{t,i}=(1-\beta_{2})v_{t,i}$ give the updates in Adam. we use the learning rate to absorb $(1-\beta_{1}),(1-\beta_{2})$ terms for simplicity. In particular, if one has an update $x_{t,i}=x_{t-1,i}-\alpha_{t}\frac{m_{t,i}}{\sqrt{\epsilon+v_{t,i}}}$; Adam is recovered with $\alpha_{t}=\alpha\frac{1-\beta_{1}}{\sqrt{1-\beta_{2}}}$. If we include the bias correction terms, Adam is obtained with $\alpha_{t}=\alpha\frac{\sqrt{1-\beta_{2}^{t}}}{\sqrt{1-\beta_{2}}}\frac{{1-\beta_{1}^{t}}}{{1-\beta_{1}}}$. For the update step we further define:

**Lemma 2.**

*Let us define $u_{t,i}:=\frac{m_{t,i}}{\sqrt{\epsilon+v_{t,i}}}$, the perturbation due to SR updates, defined as $r_{t,i}:=Q_{SR}(x_{t-1,i}-\alpha_{t}u_{t,i})-(x_{t-1,i}-\alpha_{t}u_{t,i})$ at timestep $t$ per dimension $i\in[d]$ has the following upper bound on $l_{2}$ norm,* 

$$
\mathbb{E}_{p}\|r_{t}\|^{2}_{2}\leq\Delta\alpha_{t}\|u_{t}\|_{1}\leq\Delta\sqrt{d}\alpha_{t}\|u_{t}\|_{2}
$$

 <span>(3)</span> *where $\mathbb{E}_{p}$ is the expectation with respect to randomness of SR and $\Delta=\Delta_{x_{t-1,i}-\alpha_{t}u_{t,i}}$.*

**Proof.**

Here we consider the update terms in Adam instead of gradient terms, other than that the proof is similar to Lemma 1 in [Li et al. [2017b]](#bib.bib17). We redefine the perturbation due to SR updates for ease of analysis, $r_{t,i}=Q_{SR}(x_{t-1,i}-\alpha_{t}\frac{m_{t,i}}{\sqrt{\epsilon+v_{t,i}}})-(x_{t-1,i}-\alpha_{t}\frac{m_{t,i}}{\sqrt{\epsilon+v_{t,i}}})$. Choose a random number $p\in[0,1]$, $r_{t,i}$ can be expressed as,

$$
r_{t,i}=\Delta\cdot\begin{cases}\frac{-x_{t-1}+\alpha_{t}u_{t,i}}{\Delta}+\frac{\lfloor x_{t-1}-\alpha_{t}u_{t,i}\rfloor}{\Delta}+1,&\text{when }p\leq\frac{x_{t-1}-\alpha_{t}u_{t,i}}{\Delta}-\frac{\lfloor x_{t-1}-\alpha_{t}u_{t,i}\rfloor}{\Delta}\\ \frac{-x_{t-1}+\alpha_{t}u_{t,i}}{\Delta}+\frac{\lfloor x_{t-1}-\alpha_{t}u_{t,i}\rfloor}{\Delta}&\text{otherwise.}\end{cases}
$$

Defining $q=\frac{x_{t-1}-\alpha_{t}u_{t,i}}{\Delta}-\frac{\lfloor x_{t-1}-\alpha_{t}u_{t,i}\rfloor}{\Delta}$, note $q\in[0,1]$, we can rewrite, 

$$
r_{t,i}=\Delta\cdot\begin{cases}-q+1,&\text{when }p\leq q\\ -q&\text{otherwise. }\end{cases}
$$

 <span>(4)</span>

Consequently, $\mathbb{E}[r_{t,i}]=0$, and it can be shown that where the last inequality is due to the fact that the update term will be at least as large as the error term. Then $\mathbb{E}\|r_{t}\|^{2}_{2}\leq\Delta\alpha_{t}\|u_{t}\|_{1}\leq\Delta\sqrt{d}\alpha_{t}\|u_{t}\|_{2}$. ∎

Let us start by defining $\tilde{v}_{t,i}$ which is a virtual sequence where the contribution of the last gradient is replaced by its expected value conditioned on past iterations. We also define the perturbed updates as follows: 

$$
\tilde{u}_{t,i}=\frac{\nabla_{i}f_{t}(x_{t-1})}{\sqrt{\epsilon+v_{t,i}}}+\frac{r_{t,i}}{\alpha_{t}}.
$$

From the smoothness of the objective function $F$, we can use the Descent Lemma to obtain that where $r_{t}$ is defined in Lemma 2. Taking the expectation of both sides with respect to sampling randomness (conditioned on $l_{1},\ldots,f_{t-1}$) and SR randomness, we have: where the first equality holds due to $\mathbb{E}[r_{t}]=0$. To upper bound the second term on the right hand side, we use the following lemma which is a restatement of Lemma 5.1 in [[Défossez et al., 2022](#bib.bib8)], we provide the proof for completeness.

**Lemma 3 (Lemma 5.1 in [[Défossez et al., 2022](#bib.bib8)], updates approximately follow a descent direction).**

**Proof.**

For the sake of simplicity, we define $G=\nabla_{i}F(x_{t-1}),\ g=\nabla_{i}f_{t}(x_{t-1}),v=\bar{v}_{t,i},\tilde{v}=\tilde{v}_{t,i}$. First obviously, we have For the first term, we use the fact that $\mathbb{E}_{t-1}[g]=G$ to obtain that In order to bound $A$, we begin with where the last equality follows from the fact that $\tilde{v}-v=\mathbb{E}_{t-1}[g^{2}]-g^{2}$ (see the definition of $v_{t,i}$). Hence, from the triangle inequality we have that where in the inequality follows from the fact that $\sqrt{\epsilon+v}+\sqrt{\epsilon+\tilde{v}}\geq\max(\sqrt{\epsilon+v},\sqrt{\epsilon+\tilde{v}})$. A useful fact that will be used later is the following To bound $A_{1}$, we use (9) with $\lambda=\frac{\sqrt{\epsilon+\tilde{v}}}{2},x=\frac{|G|}{\sqrt{\epsilon+\tilde{v}}},y=|g|\frac{\mathbb{E}_{t-1}g^{2}}{2\sqrt{\epsilon+\tilde{v}}\sqrt{\epsilon+v}}$, which yields that Taking the expectation and noting $\epsilon+\tilde{v}\geq\mathbb{E}_{t-1}[g^{2}]$ ensures that where the last inequality uses our boundedness assumption $\sqrt{\mathbb{E}_{t-1}[g^{2}]}\leq R$ and the fact that $\sqrt{\epsilon+\tilde{v}}\geq\sqrt{\mathbb{E}_{t-1}[g^{2}]}$. Similarly, for $A_{2}$, we use (9) with $\lambda=\frac{\sqrt{\epsilon+\tilde{v}}}{2\mathbb{E}_{t-1}g^{2}},x=\frac{|Gg|}{\sqrt{\epsilon+\tilde{v}}},y=\frac{g^{2}}{\epsilon+v}$, which gives us (we used similar bounding arguments) Combining both upper bounds we have, which can be equivalently written as follows Finally, combining further with (8) and substituting into (7) gives us, which proves the desired result. ∎

Note that for any $i\in[d]$, $\sqrt{\epsilon+\tilde{v}_{t,i}}\leq R\sqrt{1+\sum_{j=0}^{t-1}\beta_{2}^{t}}\leq\frac{R}{\sqrt{1-\beta_{2}}}$. Hence, Using (12) in conjunction with Lemma 3 in (5) further yields that Summing both sides for $t=1,\ldots,T$, using $\alpha_{t}\leq\frac{\alpha}{\sqrt{1-\beta_{2}}}$, and from the definition of $l_{2}$ norm and taking the overall expectation yields that Equivalently, we can write, Now, we would like to bound the last two terms on the right hand side. For this, we extend Lemma 5.2 in [[Défossez et al., 2022](#bib.bib8)].

**Lemma 4.**

*Define $b_{t}=\sum_{j=1}^{t}\beta_{2}^{t-j}a_{j}$ for $t>0$ and $b_{0}=0$, we have*

**Proof.**

Note $b_{t}>a_{t}\geq 0$ and we have that $1-z\leq\exp^{-z}$ with $z=\frac{a_{t}}{\epsilon+b_{t}}<1$. Hence, where the first equality is due to definition of $b_{t}$. Summing the inequality above for $t=1,2,\ldots,T$, yields that (recall that $b_{0}=0$)

Furthermore, we have Also note that $b_{T}\leq\frac{R^{2}}{1-\beta_{2}}$. ∎

Using Lemma 4 in (13), i.e., $a_{t}=\nabla_{i}f_{t}(x_{t})^{2}$ and $b_{t}=v_{t,i}=\sum_{j=1}^{t}\beta_{2}^{t-j}a_{j}$, and dividing both sides by $T$, and after some algebra we have, which concludes the proof.

### B.2 Proof sketch with quantized second order moment.

For Theorem 2 analysis we considered that the only quantized part is the model weights $x_{t}$, which was shown to be the most important to affect the empirical performance from the ablation studies in Appendix C. Now we present a proof sketch in the case where second order moment $v_{t}$ is also quantized. Let $\delta_{t}$ denote the quantization error in computation of $v_{t}$. That is, $v_{t,i}=\beta_{2}v_{t-1,i}+\nabla_{i}f_{t}(x_{t-1})^{2}+\delta_{t}$. We would like to examine what happens to main lemmas under this error. For Lemma 3, there is no changes in the proof until (10). For (10) we have $\epsilon+\tilde{v}\geq\mathbb{E}_{t-1}[g^{2}]+\delta^{t}$, which modifies the $R$ in (10) to $R+\delta$ where we assume $\delta$ is an upper bound on $\|\delta_{t}\|_{2}$ which depends on quantization resolution. We have the identical effect on multiplicative term $R$ in (11). For (12), we have again loosening effect, hence, $\sqrt{\epsilon+\tilde{v}_{t,i}}\leq\frac{R+\delta}{\sqrt{1-\beta_{2}}}$. We see that the aggregated effect of $\delta_{t}$s are modifying $R$ constants with $R+\delta$ until Lemma 4. Looking at Lemma 4, the perturbation will require us to have a term $\hat{b}_{t}=b_{t}+\sum_{j=1}^{t}\delta_{t}$; for the lemma to hold we need $\hat{b}_{t}-\sum_{j=1}^{t}\delta_{t}\geq 0$ which will impose an upper bound on the $\delta_{t}$ (hence, on resolution of quantization for this step) in terms of $v_{t}$, i.e. $R$ such that it’s magnitude cannot dominate $b_{t}$. Assuming such upper bound exists and continuing with lemma we will again end up modifying the $R^{2}$ term to $(R+\delta)^{2}$.

### B.3 Proof of Theorem 3

**Theorem (Restatement of Theorem 3).**

**Proof.**

The analysis is similar to stochastic rounding except $r$ is not random and $\|r_{t}\|_{2}\leq\sqrt{d}\Delta$.

From the smoothness of the objective function $F$, we can use the Descent Lemma to obtain that

Taking the expectation of both sides with respect to sampling randomness (conditioned on $l_{1},\ldots,f_{t-1}$), we have:

Using the fact that $\|r_{t}\|\leq\sqrt{d}\Delta$ and $l_{\infty}$ bound assumption, we have:

Remark that the last term in (14) is due to variance of the nearest rounding and other error terms are due to bias. We observe that although variance is low ($\mathcal{O}(\Delta^{2})$ dependence) the bias terms result in higher error compared to the proof with SR. Continuing as in proof of Theorem 2 we obtain the end result:

∎

## Appendix C Additional Details and Results for Experiments

### C.1 Training hyper-parameters and details.

For all our experiments we use AWS *p4d.24xlarge* instances each with 8 A100-40GB GPUs. For GPT-2 (350M, 770M) we train, on a single node, for 49B and 46B tokens with 12 and 7 micro batch sizes and 480 and 448 global batch sizes respectively. For GPT-Neo (1.3B), we train for 40B tokens with 1024 global batch size and 16 micro batch sizes on 4 nodes; for GPT-Neo (2.7B, 6.7B) we train for 20B tokens with 512 global batch size and 8 micro batch sizes on 8 nodes. For GPT-2 we do not use tensor parallelism (TP), and for GPT-Neo models we use TP=8.

**Tuning the learning rate.** For GPT-2 models we use 2000 warm-up iterations and for GPT-Neo 200 iterations as recommended. We utilize cosine scheduling. We tune the maximum learning rate individually for each method starting from the recommended/default learning rates, we leave the minimum learning rate as default. For GPT-2 models we search the learning rate in $\{2,3,4,5,6,7,8\}\times 10^{-4}$. For GPT-Neo (1.2B,2.7B) we search in $\{1.6,3.2,4,5\}\times 10^{-4}$, and GPT-Neo (6.7B) $\{1.2,3.6,5.5\}\times 10^{-4}$.

### C.2 Ablation studies.

**Toy example in Section 2.2**

<a id="fig-3"></a>![Position of $x$ vs. number of iterations for FP32 updates (Left) and BF16+SR updates (Right), each position curve represents the position vs iteration](2502.20566v1/fp_runs.svg)

**Figure 3**: Position of $x$ vs. number of iterations for FP32 updates (Left) and BF16+SR updates (Right), each position curve represents the position vs iterations for an individual run. With the decaying updates SR can take a longer time to converge, here FP32 converges in 4600 steps and SR converges in on average 7700 (over 100 runs). We observe that an individual run with SR can converge in as much as 40,000 iterations.

**Effect of full precision optimizer states and gradients.**

<a id="fig-4"></a>![Training and validation loss curves comparing FP32 training and BF16+SR strategy while training GPT-2 (350M).](2502.20566v1/350m_fp32_sr.svg)

**Figure 4**: Training and validation loss curves comparing FP32 training and BF16+SR strategy while training GPT-2 (350M).

In Figure 4 we ablate the precisions of optimizer states, gradients and the update. In particular, every variable is in BF16 in our experiments for Algorithm 1; here, the ablation indicates that the effect of keeping optimizer states and gradients in higher precision does not affect the performance significantly.

### C.3 Loss curves.

<a id="fig-5"></a>![Validation (left) and training losses (middle–zoomed out, right–zoomed in) for training GPT-Neo (6.7B).](2502.20566v1/6-7b-val.svg)

**Figure 5**: Validation (left) and training losses (middle–zoomed out, right–zoomed in) for training GPT-Neo (6.7B).

<a id="fig-6"></a>![Validation (left) and training losses (right) for training GPT-Neo (2.7B).](2502.20566v1/2-7-val.svg)

**Figure 6**: Validation (left) and training losses (right) for training GPT-Neo (2.7B).

<a id="fig-7"></a>![Validation (left) and training losses (right) for training GPT-Neo (1.3B).](2502.20566v1/1-3-val.svg)

**Figure 7**: Validation (left) and training losses (right) for training GPT-Neo (1.3B).

<a id="fig-8"></a>![Validation (left) and training losses (right) for training GPT-2 (770M).](2502.20566v1/770m-val.svg)

**Figure 8**: Validation (left) and training losses (right) for training GPT-2 (770M).

The convergence plots show BF16+SR training can converge to a better local minimum in terms of validation perplexity. Note that BF16+SR further gain can be provided when we equate the wall clock running times.
