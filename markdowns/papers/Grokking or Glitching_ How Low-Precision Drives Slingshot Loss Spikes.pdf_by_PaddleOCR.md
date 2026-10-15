# Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes

Liu Hanqing$^{1,2}$ (Correspondence: liu.hanqing.phy@gmail.com or lhq23@mails.tsinghua.edu.cn), Jianjun Cao$^{1}$, Yuanze Li$^{1}$, Zijian Zhou$^{1}$

$^{1}$Tsinghua University $^{2}$The University of Tokyo

## Abstract

Deep neural networks exhibit periodic loss spikes during unregularized long-term training, a phenomenon known as the "Slingshot Mechanism" [1]. Existing work usually attributes this to intrinsic optimization dynamics, but its triggering mechanism remains unclear. This paper proves that this phenomenon is a result of floating-point arithmetic precision limits. As training enters a high-confidence stage, the difference between the correct-class logit and the other logits may exceed the absorption-error threshold. Then during backpropagation, the gradient of the correct class is rounded exactly to zero, while the gradients of the incorrect classes remain nonzero. This breaks the zero-sum constraint of gradients across classes and introduces a systematic drift in the parameter update of the classifier layer. We prove that this drift forms a positive feedback loop with the feature, causing the global classifier mean and the global feature mean to grow exponentially. We call this mechanism Numerical Feature Inflation ($\mathcal{NFI}$). This mechanism explains the rapid norm growth before a Slingshot spike, the subsequent reappearance of gradients, and the resulting loss spike. We further show that $\mathcal{NFI}$ is not equivalent to an observed loss spike: in more practical tasks, partial absorption may not produce visible spikes, but it can still break the zero-sum constraint and drive rapid growth of parameter norms. Our results reinterpret Slingshot as a numerical dynamic of finite-precision training, and provide a testable explanation for abnormal parameter growth and logit divergence in late-stage training.

## 1 Introduction

Loss spikes are a persistent puzzle in neural network training, creating difficulties for both theoretical understanding and practical stability. One representative example is the Slingshot Mechanism, first observed in the study of grokking under no explicit regularization. Grokking refers to the phenomenon where neural networks achieve sudden generalization long after reaching perfect training accuracy [2]. In such settings, training is often accompanied by periodic instabilities: the norm of the last-layer parameters grows rapidly, often close to exponentially, and is followed by an abrupt training loss spike.

Existing work has mainly interpreted Slingshot as an intrinsic optimization phenomenon. For example, Thilak et al. [1] related it to the Edge of Stability (EOS) [3], where the optimizer periodically crosses stability boundaries. Nanda et al. [4] suggested that the effect may arise from the interaction between gradients of different scales and adaptive optimizer dynamics. In contrast, we show that Slingshot is not primarily caused by the intrinsic optimization dynamics of the model. Instead, it is triggered by finite-precision arithmetic in the computation of the cross-entropy (CE) loss.

After long training, the model enters a high-confidence regime: it reaches perfect training accuracy, and for each training sample, the correct-class logit becomes much larger than the other logits. CE loss converts logits into probabilities through the softmax function. Prieto et al. [5] showed that when the gap between the largest logit $z_{m}$ and the other logits exceeds a threshold determined by floating-point precision, absorption error causes the computed result to differ from the exact real-number value. As a result, during backpropagation, the gradient of the loss with respect to the correct-class logit, $\partial L/\partial z_{m}$, is rounded exactly to zero. They call this phenomenon Softmax Collapse (SC).

We show that SC has a second effect that directly drives Slingshot. In exact arithmetic, the gradients on the rows $\bm{W}_{k}$ of the final classifier satisfy a zero-sum constraint across classes. Therefore, the global classifier mean $\bm{W}_{G}=\frac{1}{K}\sum_{k=1}^{K}\bm{W}_{k}$ remains unchanged under gradient updates. However, SC breaks this zero-sum constraint. We prove that this introduces a drift of $\bm{W}_{G}$ in the direction of $-\bm{\mu}_{G}$, where $\bm{\mu}_{G}=\frac{1}{B}\sum_{k,i}\bm{h}_{k,i}$ is the mean of the penultimate-layer features in a batch. We further prove that, once $\bm{W}_{G}$ becomes nonzero, the feature mean $\bm{\mu}_{G}$ also receives a drift in the direction of $-\bm{W}_{G}$. These two effects form a positive feedback loop: $\bm{W}_{G}$ and $\bm{\mu}_{G}$ become anti-parallel, and their norms grow exponentially. We call this process Numerical Feature Inflation ($\mathcal{NFI}$).

$\mathcal{NFI}$ explains how Slingshot loss spikes are triggered. As $\bm{W}_{G}$ and $\bm{\mu}_{G}$ grow, the sample-level margin $z_{m}-\max_{k\neq m}z_{k}$ can become fragile for some samples and eventually fall below the SC threshold. The correct-class gradient then reappears abruptly. Before this moment, the correct-class gradient has been zero and the incorrect-class gradients have been extremely small, so Adam can amplify the effective learning rate to a large value. When the correct-class gradient suddenly changes from zero to a finite value, this large effective learning rate produces a large parameter update, causing the loss spike.

![Figure 1](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//08b086b9-6116-458e-824c-5d9d8f085288/markdown_0/imgs/img_in_chart_box_217_145_1002_357.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A36%3A32Z%2F-1%2F%2Fdc1d3fe9be64d74d5dd2e6aab7d4455f0690b9597be194a905fd71140976e193)

**Figure 1:** Precision-induced $\mathcal{NFI}$ dynamics. (a) Slingshot loss spikes disappear when training is performed in float64. Casting only the logits/loss computation to float64 is also sufficient to remove the spikes, showing that the instability originates from the loss computation. (b) Before most samples enter Softmax Collapse, the global feature mean grows slowly. Once most samples collapse, $\|\bm{\mu}_{G}\|$ enters a rapid-growth phase. (c) The cosine similarity between $\bm{W}_{G}$ and $\bm{\mu}_{G}$ approaches $-1$. Under this anti-parallel alignment, even the correct-class logits become deeply negative.

Beyond Slingshot, we show that $\mathcal{NFI}$ also explains abnormal parameter growth in more realistic settings. Classical gradient-flow analyses [6, 7] suggest that, without explicit regularization, separable models maximize margin and their parameter norms grow only logarithmically. This prediction is often inconsistent with practical, where unregularized models can show rapid growth in parameter norms and logits. We argue that this discrepancy arises because gradient-flow analyses do not account for finite-precision effects in loss computation. After removing the $\mathcal{NFI}$ dynamics, the growth of model parameters is substantially reduced.

Our work is also relevant to the current shift toward low-precision training. Recent studies have identified several sources of instability in low-precision pre-training, including quantization errors in matrix multiplication [8], attention-sink-induced loss spikes [9], and rounding-error accumulation in Flash Attention [10]. Our work identifies a different failure mode: numerical error in the computation of log-probabilities. As training systems move toward increasingly low precision, understanding this mechanism is important for improving the stability of large-scale model training.

Our contributions are summarized as follows:

- We provide a theoretical explanation of the Slingshot Mechanism based on finite-precision cross-entropy computation.
- We identify Numerical Feature Inflation, a feedback loop between the global classifier mean and the global feature mean, as a mechanism for abnormal parameter and logit growth after long-term unregularized training.
- We propose and validate practical interventions, such as restoring the zero-sum constraint or removing the last-layer mean, that suppress $\mathcal{NFI}$-induced instability and parameter growth.

## 2 Related Work

### Grokking and Numerical Dynamics

Weight decay has traditionally been credited as the primary driver of grokking [11, 12, 13, 14]. However, growing empirical evidence shows that grokking can also occur without explicit regularization, although many of these demonstrations are conducted under mean-squared error (MSE) loss [15, 16, 17, 18]. In contrast, achieving grokking with CE loss and no weight decay appears theoretically impractical: Lyu et al. [12] estimate that it would require approximately $10^{100}$ steps under Gradient Descent. Nevertheless, Thilak et al. [1] observed grokking under CE loss with Adam, where generalization is accompanied by recurrent Slingshot loss spikes. Given the theoretical difficulty of unregularized CE grokking, recent work has pivoted to examining the role of numerical precision. Nanda et al. [4] first linked the Slingshot Mechanism to numerical instability, noting that lower precision exacerbates these events. Xu et al. [19] subsequently found that employing float64 precision could mitigate the Slingshot effect. More recently, Prieto et al. [5] conducted a detailed analysis of these instabilities, identifying "Softmax Collapse" (SC) as a critical phenomenon. They showed that in PyTorch's CE loss implementation, absorption errors occur when the correct logit $z_{m}$ exceeds incorrect logits by a threshold determined by the mantissa precision (for float32, $z_{m}-\max_{k\neq m}z_{k}>23\ln 2\approx 16$). Under SC, the gradient on the correct class strictly rounds to zero, halting test accuracy improvement. However, Prieto et al. stopped short of establishing a causal link between SC and the Slingshot mechanism itself, hypothesizing instead that Slingshots might serve as an intrinsic optimization response to avoid SC.

### Neural Collapse

Recent studies indicate that neural networks tend to converge to a state known as Neural Collapse (NC) after prolonged training [20]. Theoretical works have established that under CE loss without weight decay, the NC state represents a global optimum [21, 22]. Furthermore, Dang et al. [23] demonstrated that with ReLU activation, the class means of feature vectors tend to become mutually orthogonal. Sakamoto & Sato [24] established a connection between grokking and NC. While generalization does not strictly require NC, Han et al. [25] suggest that models exhibit a strong propensity toward NC in the absence of explicit regularization.

### The Instability of Adam and Loss Spikes

The convergence properties of Adam [26] have been extensively studied. Reddi et al. [27] highlighted the non-convergence issues of Adam. Shazeer & Stern [28] showed that a slow decay rate of the second moment accumulator $v_{t}$ can cause larger-than-desired updates and training instability. Zhang et al. [29] showed that appropriate hyperparameter selection can ensure convergence. Cohen et al. [30, 31] investigated the EOS phenomenon and loss spikes in adaptive optimization. Molybog et al. [32] attributed loss spikes to time-domain gradient correlations that cause the Adam update ratio to shift into a bimodal distribution. In this regime, anomalous data batches trigger a chain reaction that forces the update vector to depart from its suppressed state, causing the training loss to explode. Subsequently, Bai et al. [33] provided a stability-based explanation, observing that when gradients remain small for extended periods (flat landscapes), the adaptive term $v_{t}$ decays, causing the effective learning rate $\eta/(\sqrt{v_{t}}+\varepsilon)$ to explode. In standard settings ($\eta=10^{-3},\varepsilon=10^{-8}$), this effective step size can be amplified by orders of magnitude (e.g., $10^{5}$), making the model highly susceptible to drastic updates upon the re-emergence of gradient signals. However, these analyses typically focus on MSE loss where the Hessian is non-vanishing. In contrast, Ma et al. [34] theoretically argued that under CE loss, the Hessian eigenvalues vanish in the late training phase, implying that the optimization should stabilize and be immune to such spikes.

## 3 The Mechanics of Numerical Feature Inflation

In this section, we derive the theoretical mechanism behind the training instabilities observed in low-precision training. As shown in Figure 1(a), our results indicate that the Slingshot mechanism is fundamentally a numerical precision artifact. Even when model parameters are stored in float32, casting the output logits to float64 solely during the loss computation is sufficient to eliminate the Slingshot effect. As analyzed by Prieto et al. [5], this instability arises from absorption errors in floating-point arithmetic.

### 3.1 Preliminaries

According to the IEEE 754 standard [35], a floating-point number consists of 1 sign bit $s$, $E$ exponent bits, and $p$ mantissa bits.

**Definition 3.1 (Absorption Error).** Consider the addition of two non-zero floating-point numbers $a$ and $b$ (where $|a|\geq|b|$). The operation requires exponent alignment. If the ratio satisfies $\frac{|b|}{|a|}<2^{-(p-1)}$, the smaller value $b$ cannot be represented within the mantissa precision after alignment. This results in the absorption error, defined as $a+b=a$.

For float32, the mantissa precision is $p=24$ bits. Consequently, the critical threshold is $2^{-(24-1)}=2^{-23}\approx 1.19\times 10^{-7}$.

Absorption errors occur in Softmax Cross-Entropy loss calculation. PyTorch [36] implements the Softmax CE loss using the Log-Sum-Exp trick for numerical stability. The denominator is stored as:

$$Z=\log\left(\sum_{k}\exp(z_{k})\right)=z_{m}+\log\left(\sum_{k}\exp(z_{k}-z_{m})\right) \tag{1}$$

where $z_{k}$ represents the output logit for class $k$, and $z_{m}=\max z_{k}$. If the margin between the maximum logit and others satisfies $z_{m}-\max_{k\neq m}z_{k}>(p-1)\ln 2$, the second term vanishes due to absorption error, resulting in $Z=z_{m}$. In the late stages of training, the maximum logit $z_{m}$ typically corresponds to the correct class logit $z_{r}$.

**Definition 3.2 (Softmax Collapse [5]).** Under absorption error (where $Z=z_{r}$), the gradient for the logit of correct class $r$ becomes strictly zero:

$$g_{r}=\hat{y}_{r}-y_{r}=e^{z_{r}-Z}-1=e^{z_{r}-z_{r}}-1=0 \tag{2}$$

At this point, the loss also becomes $-\log(\hat{y}_{r})=0$. However, for incorrect classes $k\neq r$, the gradients remain small but non-zero ($g_{k}=e^{z_{k}-z_{r}}\neq 0$).

Since Softmax Collapse (SC) arises in the terminal phase of training, its impact is inextricably linked to the geometric structure of the feature space in this regime. We assume the model has converged to the Neural Collapse (NC) state, which characterizes the geometry of the classifier weight matrix $\bm{W}$ and its input activations (features) $\bm{h}$.

**Definition 3.3 (Neural Collapse [20]).** Consider a classification task with $K$ classes. The Neural Collapse state is defined by the following conditions: NC1: Variability Collapse. Intra-class feature variability vanishes. For any sample $i$ of class $k$, the feature vector $\bm{h}_{k,i}$ converges to the class mean $\bm{\mu}_{k}$; NC2: Simplex ETF. The centered class means $\bm{\mu}_{k}^{*}=\bm{\mu}_{k}-\bm{\mu}_{G}$ (where $\bm{\mu}_{G}$ is the global mean) form a Simplex Equiangular Tight Frame (ETF); NC3: Self-Duality. The classifier weight row vectors $\bm{W}_{k}$ align with the centered class means $\bm{\mu}_{k}^{*}$.

Prieto et al. [5] identified SC, and hypothesized that it merely halts generalization, causing test accuracy to plateau. However, our investigation reveals a critical secondary effect: the interaction between SC and NC induces Numerical Feature Inflation, a process that directly triggers the Slingshot Mechanism.

### 3.2 Numerical Feature Inflation

In this section, we formalize the mechanism of Numerical Feature Inflation ($\mathcal{NFI}$). We demonstrate that the interaction between SC and NC creates a deterministic feedback loop that drives feature inflation.

As established before, floating-point arithmetic introduces absorption errors. We first quantify the breaking of the zero-sum constraint.

**Theorem 3.4.** Consider a network with CE loss. Assume the model is in an approximate NC state and satisfies the SC condition. During Gradient Descent with learning rate $\eta$, the expected update to global mean of the classifier weights $\bm{W}_{G}=\frac{1}{K}\sum_{k=1}^{K}\bm{W}_{k}$ on a class-balanced batch $\mathcal{B}$ is:

$$\mathbb{E}_{\mathcal{B}}[\Delta\bm{W}_{G}]=-\frac{\eta\epsilon}{K}\bm{\mu}_{G} \tag{3}$$

where $\epsilon=\mathbb{E}[\sum_{k\neq r}\hat{y}_{k}]$ represents the expected residual probability mass on incorrect classes.

**Proof Sketch.** Consider an input $\bm{x}$ with feature $\bm{h}$ and label $y_{r}$. Ideally, the gradient of the loss $\mathcal{L}$ with respect to $\bm{W}_{k}$ satisfies a strict zero-sum constraint:

$$\sum_{k=1}^{K}\nabla_{\bm{W}_{k}}\mathcal{L}=\sum_{k=1}^{K}(\hat{y}_{k}-y_{k})\bm{h}=\left(\underbrace{\sum_{k}\hat{y}_{k}}_{1}-\underbrace{\sum_{k}y_{k}}_{1}\right)\bm{h}=0. \tag{4}$$

However, under SC, the gradient on correct class vanishes mathematically. The sum becomes: $\sum_{k=1}^{K}\nabla_{\bm{W}_{k}}\mathcal{L}\xrightarrow{SC}\sum_{k\neq r}\hat{y}_{k}\bm{h}=\epsilon\bm{h}$. The update rule $\bm{W}\leftarrow\bm{W}-\eta\nabla\bm{W}$ thus imparts a net drift to $\bm{W}_{G}$ in the direction of $-\bm{\mu}_{G}$.

This drift necessitates a redefinition of the geometric alignment.

**Definition 3.5 (NC3$'$).** When $\bm{W}_{G}\neq\bm{0}$, the original weights $\bm{W}_{k}$ no longer form an ETF. Instead, the centered weights $\bm{W}_{k}^{*}=\bm{W}_{k}-\bm{W}_{G}$ satisfy the self-duality property, aligning with $\bm{\mu}_{k}^{*}$ and forming an ETF.

This weight drift alters the gradient of feature layer.

**Proposition 3.6.** Assume the model satisfies NC1, NC2, and NC3$'$, and that $\bm{W}_{G}$ is orthogonal to the classification subspace ($\bm{W}_{G}\perp\mathrm{span}\{\bm{W}_{k}^{*}\}$). Under the SC regime, the gradient of the loss with respect to the feature vector $\bm{h}$ contains a non-zero component parallel to $\bm{W}_{G}$:

$$\mathrm{Proj}_{\bm{W}_{G}}(\nabla_{\bm{h}}\mathcal{L})=\epsilon\bm{W}_{G} \tag{5}$$

**Proof Sketch.** The gradient is $\nabla_{\bm{h}}\mathcal{L}=\sum_{k}(\hat{y}_{k}-y_{k})\bm{W}_{k}=\sum_{k}(\hat{y}_{k}-y_{k})(\bm{W}_{G}+\bm{W}_{k}^{*})$. Since $\bm{W}_{G}\perp\mathrm{span}\{\bm{W}_{k}^{*}\}$, the projection onto $\bm{W}_{G}$ is proportional to $\bm{W}_{G}$.

Combining Theorem 3.4 and Proposition 3.6 reveals the feedback mechanism. The mutual reinforcement between the weight drift $\bm{W}_{G}$ and the feature drift $\bm{\mu}_{G}$ creates a coupled dynamic system:

**Theorem 3.7 (Numerical Feature Inflation).** In a ReLU network with CE loss, the occurrence of Softmax Collapse induces a positive feedback loop. If the change of $\epsilon$ is negligible compared to the parameter dynamics (i.e., $|\dot{\epsilon}|\ll\frac{d}{dt}\|\bm{W}_{G}\|$), the norms of the global weight mean $\bm{W}_{G}$ and feature mean $\bm{\mu}_{G}$ exhibit exponential growth after long-term training:

$$\lim_{t\to\infty}\|\bm{W}_{G}^{(t)}\|\propto\left(1+\frac{\eta\epsilon}{\sqrt{K}}\right)^{t} \tag{6}$$

$$\lim_{t\to\infty}\|\bm{\mu}_{G}^{(t)}\|\propto\left(1+\frac{\eta\epsilon}{\sqrt{K}}\right)^{t} \tag{7}$$

where $\bm{W}_{G}$ progressively aligns anti-parallel to $\bm{\mu}_{G}$:

$$\lim_{t\to\infty}\cos(\bm{W}_{G}^{(t)},\bm{\mu}_{G}^{(t)})\to-1 \tag{8}$$

See Appendix C for the detailed proof.

### 3.3 The Mechanism of the Slingshot Mechanism

The exponential growth of the global classifier mean and the global feature mean does not by itself immediately produce a loss spike. Instead, it drives the system into a regime where the sample-level absorption condition becomes fragile.

In an ideal NC state, all features $\bm{h}_{k,i}$ of class $k$ are close to their class mean $\bm{\mu}_{k}$. In this case, within the subspace $\mathrm{span}\{\bm{\mu}_{k}^{*}\}$ orthogonal to $\bm{\mu}_{G}$, the remaining gradients from incorrect classes still push the features of different classes away from each other. Therefore, a Slingshot spike does not occur immediately. However, this approximation no longer holds once the exponential growth of the global feature mean becomes dominant. As shown in Proposition 3.6, the growth along the $\bm{\mu}_{G}/\bm{W}_{G}$ direction is proportional to the residual probability mass on incorrect classes, denoted by $\epsilon$. Thus, samples closer to the decision boundary, which have larger residual probability mass, move faster along the $\bm{\mu}_{G}$ direction. After this exponential growth continues for some time, the intra-class variance can become comparable to the inter-class variance. At this stage, the gradient updates may still increase the distance between two class means $\bm{\mu}_{p}$ and $\bm{\mu}_{q}$, but they can also reduce the margin between some outlier samples $\bm{h}_{p,o}$ and the decision boundary. Once this margin falls below the absorption threshold $z_{m}-\max_{k\neq m}z_{k}>(p-1)\ln 2$, the correct-class gradient signal reappears.

Before this re-emergence, the correct-class gradient is zero and the incorrect-class gradients are extremely small. As a result, the effective learning rate of Adam is amplified toward its theoretical maximum $\eta/\varepsilon_{\mathrm{Adam}}$. When the correct-class gradient of some samples suddenly changes from zero to a finite value, Adam cannot immediately reduce the effective learning rate because of its moment estimates. This produces an excessively large update step. In our experiments, the update magnitude at the spike epoch is typically about 50 times larger than that in the previous epoch. Such a large update substantially changes the model parameters and drives the loss back to the random-guessing level. This produces the loss spikes known as the Slingshot Mechanism.

![Figure 2(a)](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//00d72147-4db5-495e-a0c7-7f77006a06f4/markdown_0/imgs/img_in_chart_box_255_177_455_316.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A44Z%2F-1%2F%2Fb0c1d615d03eb74ea75c8700389878351eee0756933b13c756ade5dfcc5afd46)

![Figure 2(b)](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//00d72147-4db5-495e-a0c7-7f77006a06f4/markdown_0/imgs/img_in_chart_box_483_149_717_336.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A44Z%2F-1%2F%2Ff744035558e031033a409fc10a915374bf4c74c29f1ac933fd02b94f69b2eebb)

![Figure 2(c)](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//00d72147-4db5-495e-a0c7-7f77006a06f4/markdown_0/imgs/img_in_chart_box_748_148_997_335.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A45Z%2F-1%2F%2Fc33c2779c42996247c44a92f772c2adf0fad95e6fac06d2a2ce43dd7708440bf)

**Figure 2:** Mechanistic evidence for Slingshot spikes. (a) Distribution of classifier-layer parameter updates around a loss spike. Before the spike, updates concentrate near zero. At the spike step, the distribution forms two sharp modes near $-4\times 10^{-4}$ and $4\times 10^{-4}$. After the spike, update magnitudes become dispersed across parameters. (b) Evolution of the residual probability mass $\epsilon$ across architectures. Before a spike, $\epsilon$ decreases slowly or stagnates in MLP, VGG11, and ViT, allowing the $\mathcal{NFI}$ feedback loop to grow. In contrast, $\epsilon$ in ResNet18 keeps decreasing rapidly, preventing Slingshot. (c) In modular division, each Slingshot loss spike is accompanied by a stepwise increase in test accuracy.

## 4 Empirical Results and Analysis

**Experiment Setup.** We adopt the experimental framework of Thilak et al. [1], covering all their configurations except for linear models, while extending our evaluation to additional architectures. Our experiments focus on 3 datasets: (1) Modular Arithmetic: For the modular division task with prime $p=97$, we employ a 2-layer decoder-only Transformer and a 6-layer fully connected MLP. (2) Image Classification: We utilize the CIFAR-10 dataset. To ensure a comprehensive evaluation, We train a 6-layer MLP, CNNs (VGG11, ResNet18), and a small 12-layer Vision Transformer (ViT). (3) Language Modeling: We train a nanoGPT model with 110M parameters on the FineWeb dataset, following the setup of Wortsman et al. [37]. Across all experiments, we use the CE loss with zero weight decay, and the Adam optimizer. Detailed hyperparameters are provided in Appendix D.

### 4.1 Mechanistic Validation of $\mathcal{NFI}$

**Gradient Re-emergence and Loss Spikes.** Following the mechanism described in Section 3.3, we estimate how a Slingshot loss spike is triggered. Consider a scalar toy model with global learning rate $\eta=10^{-3}$, $\beta_{1},\beta_{2}=0.9,0.95$. Before the spike, the average gradient signal measured over all samples is approximately $3\times 10^{-9}$. When the spike is triggered, the re-emerged gradient signal is larger than $\exp(-(p-1)\ln 2)=1.19\times 10^{-7}$. For the first moment, we obtain $m_{t}=0.9\times 3\times 10^{-9}+0.1\times 1.19\times 10^{-7}=1.46\times 10^{-8}$. For the second moment, we obtain $\sqrt{v}=\sqrt{9\times 10^{-18}\times 0.95+1.19^{2}\times 10^{-14}\times 0.05}=2.7\times 10^{-8}$. Therefore, the Adam update magnitude at the spike step is approximately $\eta\frac{m_{t}}{\sqrt{v_{t}}+\varepsilon}=4\times 10^{-4}$.

This estimate closely matches our empirical observation. See Figure 2(a), before the spike, the average update magnitude in the classifier layer is around $1\times 10^{-5}$. At the spike epoch, however, the update distribution develops two sharp modes around $4\times 10^{-4}$ and $-4\times 10^{-4}$. This more than $40$-fold increase in update magnitude is equivalent to applying a large signed displacement to many parameters. As a result, the predictions become almost random, and the loss increases to the $10^{0}$ scale. This produces the observed Slingshot loss spike. We also test the commonly used Adam hyperparameters in computer vision, $\beta_{1},\beta_{2}=0.9,0.999$, and the suggested setting by Orvieto and Gower [38], $\beta_{1},\beta_{2}=0.9,0.9$. In both cases, the observed update spikes occur at magnitudes consistent with the same calculation.

**Zero-Sum Projection.** To verify Theorem 3.4, we constrain the update of $W$ to remain in the subspace satisfying the zero-sum constraint in Eq. 4. Specifically, we apply a projection to the logit gradient $g=\nabla_{z}L$. We replace it by $g\leftarrow g-\frac{1}{K}\sum_{k}^{K}g_{k}$. This projection makes the gradient update of every sample satisfies the zero-sum constraint in Eq. 4. After enforcing this constraint throughout training, the Slingshot spike is eliminated. This result supports the prediction that the zero-sum-breaking component is necessary for the $\mathcal{NFI}$ feedback loop.

**Architectural Dependence.** We further test whether Slingshot occurs across different datasets and architectures, as summarized in Table 1. We find that all tested models exhibit Slingshot spikes except ResNet18. A closer analysis shows that this exception is consistent with Theorem 3.7. The $\mathcal{NFI}$ mechanism requires the change of $\epsilon$ to be negligible compared with the dynamics of $W$ and $\mu$. This condition holds for the other architectures. As shown in Figure 2(b), before the loss spike occurs, $\epsilon$ decreases slowly or stays nearly constant. Therefore, the factor $(1+\frac{\eta\epsilon}{\sqrt{K}})^{t}$ can support exponential growth. In contrast, if $\epsilon$ decays too fast, for example $\epsilon(t)\propto\frac{1}{t}$ or $\epsilon(t)\propto\frac{\log t}{t}$, then the accumulated growth of $(1+\frac{\eta\epsilon(t)}{\sqrt{K}})^{t}$ is polynomial or logarithmic. Therefore, $\mathcal{NFI}$ cannot develop into the exponential-growth regime, and Slingshot does not occur. ResNet18 appears to learn fast enough to escape this unstable region before the $\mathcal{NFI}$ feedback loop becomes dominant.

**Connection to grokking.** An interesting consequence of the Slingshot Mechanism is its connection to grokking. As shown in Figure 2(c), in the modular division task, each loss spike is accompanied by a stepwise increase in test accuracy, which eventually reaches $100\%$. We interpret these periodic spikes as a form of implicit perturbation: they repeatedly move the model away from its current low-loss state and allow training to resume in a different region of the loss landscape. This may help the model reach flatter and more generalizable solutions.

![Figure 3](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//50397385-edf0-4e6f-b3f9-b744e9a8e18d/markdown_0/imgs/img_in_chart_box_219_146_979_357.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A36%3A48Z%2F-1%2F%2Fda59b974967122a54133bf35c8277daa1ebd086527d421ec464309788573e183)

**Figure 3:** Mitigation Study. (a) Adam's $\varepsilon$. Increasing the optimizer's $\varepsilon$ parameter mitigates instability: while $\varepsilon=10^{-6}$ reduces the frequency of spikes, setting $\varepsilon=10^{-5}$ completely eliminates them. (b) Layer Norm. Applying LN changes the evolution of the last layer norm from a continuous trajectory to a distinct stepwise pattern. Notably, LN significantly increases the magnitude of the last layer norm. (c) Batch Norm. Standard VGG11 with BN within convolutional layers still exhibits Slingshot spikes. However, applying BN before the final classifier eliminates the instability, stabilizing the training at the zero-loss SC state.

### 4.2 Mitigation Study

Following our identification of the $\mathcal{NFI}$ mechanism, we conducted a series of ablation studies to evaluate whether specific architectural or algorithmic modifications could mitigate the slingshot effect. We omit discussion of explicit regularization terms like weight decay or z-loss (constraining the log softmax normalizer $Z$), given that their ability to mitigate Slingshot has been demonstrated in existing works [1, 39, 37].

**Mixed Precision.** See Figure 1(a), upgrading the Softmax computation to float64 precision is sufficient to eliminate the slingshot. The absorption error threshold for double precision is $\frac{|b|}{|a|}<2^{-52}\approx 2.22\times 10^{-16}$. Achieving a training loss magnitude low enough to trigger this threshold is generally infeasible within standard training durations.

**Optimizer.** While the Slingshot mechanism is typically associated with adaptive optimizers, we demonstrate that the onset of the instability is independent of adaptivity and is driven solely by the magnitude of the step size. To verify this, we switched the optimizer from Adam to vanilla GD immediately after the training loss reached strict zero. We manually set the learning rate to $\eta=10^{5}$ to emulate the massive effective step size ($\approx\eta_{\mathrm{Adam}}/\varepsilon_{\mathrm{Adam}}$). Crucially, we observed that GD triggers a Slingshot spike at approximately the same epoch as the baseline Adam run. We note, however, a key distinction in the aftermath: while Adam is able to adapt its moments to recover from the spike (forming the periodic pattern), the high-learning-rate GD fails to reconverge, leading to permanent divergence.

**Increasing $\varepsilon_{\mathrm{Adam}}$.** Thilak et al. [1] reported that increasing the Adam optimizer's $\varepsilon$ parameter to $10^{-5}$ prevents slingshots. Our analysis confirms that this intervention works by lowering the upper bound of the effective learning rate ($\eta/\varepsilon_{\mathrm{Adam}}$), thereby delaying the amplification of the re-emerging gradient signals.

**Layer Normalization (LN).** Applying LN to features immediately before the classifier fails to mitigate the effect. Since LN normalizes samples individually, it does not prevent the collective alignment of features towards a common direction (i.e., $\mathcal{NFI}$ persists). In fact, see Figure 3(b), our experiments indicate that LN accelerates the onset of slingshots. LN constrains the feature norm, and smaller feature norms mean that even minor reductions in angular separation can violate the absorption threshold. Furthermore, LN decouples the dynamics of direction and magnitude. In our unnormalized MLP experiments, the last layer norm grows continuously, consistent with Soudry et al. [7]. However, with LN, we observe the stepwise growth noted by Thilak et al.: the model alternates between optimizing angular alignment to reduce loss and, when angles stabilize, increasing the scalar scale of the last layer.

**Batch Normalization (BN).** As shown in Figure 3(c), BN applied directly before the classifier successfully eliminates slingshots. By centering the batch features (subtracting the global mean $\bm{\mu}_{G}$), BN removes the principal drift component. We note that Thilak et al. observed that BN failed to prevent slingshots. This discrepancy arises from their architecture: they applied BN within the convolutional layers of VGG11, followed by another ReLU layers which re-introduced rank compression [40]. We verify that BN is effective when applied immediately before the final linear layer.

**Label Smoothing (LS).** Label Smoothing sets the target probability to $y<1$, preventing the infinite growth of correct-class logits. While this successfully eliminates the precision-induced $\mathcal{NFI}$ spikes, our experiments reveal that LS introduces a new class of instabilities independent of numerical precision. When the target probability is not 1 (and incorrect targets are not 0), the theoretical guarantee by Ma et al. [34]—that Hessian eigenvalues vanish late in training—no longer holds. Instead, the maximum Hessian eigenvalue remains finite. This pushes the optimization into the EOS regime, where loss spikes arise from the intrinsic sharpness of the loss landscape (see Figure 4(b)). A detailed discussion distinguishing Slingshot from EOS is provided in Appendix A.2, and why LS leads to finite Hessian eigenvalues is elaborated in Appendix C.4.3.

### 4.3 $\mathcal{NFI}$ in Real-World Tasks

So far, we have mainly studied the full-batch setting. In real-world training, however, mini-batches are used for both efficiency and generalization. Mini-batch stochasticity makes it unlikely that all samples fall below the Softmax Collapse threshold at the same time, except in highly structured and nearly noiseless tasks such as modular arithmetic. Therefore, a visible Slingshot loss spike may not appear. Nevertheless, we find that $\mathcal{NFI}$ can still occur.

**Mini batch.** For VGG11 trained with batch size $256$, approximately half of samples still enter Softmax Collapse after $10^{6}$ steps training, with exactly zero loss. Samples that do not collapse keep nonzero correct-class gradients. These gradients continue to separate features in the classification subspace, keep Adam's moment estimates active, and prevent the effective learning rate from suddenly becoming too large. Hence, no Slingshot spike is observed. However, collapsed samples still induce the $\mathcal{NFI}$ drift, leading to rapid late-stage growth of $\bm{\mu}_{G}$ and the logits. Consistent with this interpretation, subtracting $\bm{W}_{G}$ or applying BatchNorm before the classifier, which removes $\bm{\mu}_{G}$ during training, substantially slows down the late-stage parameter growth.

**Large Language Models.** We also examine the language-modeling setting. Softmax Collapse also appears during GPT training: in each step with about $1.3\times 10^{5}$ tokens, roughly $4000$ tokens have exactly zero loss. These tokens correspond to highly predictable contexts. On FineWeb, the top-10 tokens with the highest Softmax Collapse frequency are ".", "org", "example", ",", "to", "t", "last", " " (a space), " you", and "of". Several of them, such as "example", "org", and "last", are not simply the most frequent tokens. Instead, they are highly predictable because of dataset-specific templates, such as "example.org" or form fields containing "first name" and "last name".

Long language-model training also shows abnormal logit growth. To test the effect of numerical precision, we replace the loss computation with float64 and compare it with standard bf16 training (calculate the loss in float32), the result is shown in Figure 13. Interestingly, unlike the MLP, CNN, and ViT experiments, higher precision does not reduce logit growth in this setting. After $10^{5}$ steps, the mean logit is $183$ under float32 training, but increases to $498$ when the loss is computed in float64.

We believe this difference comes from the special structure of natural language data. In the previous classification tasks, classes are balanced. In language modeling, token frequencies follow Zipf's law, so the output embedding vectors $\bm{W}_{k}$ are inherently imbalanced toward frequent tokens. This imbalance can create a large global mean $\bm{W}_{G}$ even without numerical collapse [41]. As a result, the features and output embeddings can reinforce each other in the same direction: frequent-token embeddings guide their corresponding features to grow along aligned directions. In contrast, $\mathcal{NFI}$ creates an anti-parallel interaction between $\bm{W}_{G}$ and $\bm{\mu}_{G}$. Therefore, in this setting, low precision can partially suppress the faster logit divergence caused by the frequency-induced $\bm{W}_{G}$.

In both cases, the key factor is the global mean component of the output embedding. Removing the last-layer mean $\bm{W}_{G}$ eliminates this mutual reinforcement and stabilizes the logits. We provide further discussion of logit divergence in language models in Appendix A.4.

## 5 Conclusion

In this work, we have demystified the Slingshot Mechanism, revealing it to be artifacts of floating-point arithmetic—specifically Numerical Feature Inflation ($\mathcal{NFI}$)—rather than intrinsic optimization dynamics. Our results reveal a gap between gradient-flow analysis and real optimization. Existing refinements, such as central flows [31] and neural thermodynamics [42], still mainly describe the intrinsic dynamics of the model, while numerical dynamics are often ignored. We further show that SC and $\mathcal{NFI}$ are not limited to toy models: they also appear in practical large-model training and can substantially affect the optimization trajectory. Thus, finite-precision loss computation should be treated as a first-order factor in the analysis of long-term training stability.

**Limitations.** Our analysis of $\mathcal{NFI}$ primarily investigates the interaction between the penultimate layer features and the last-layer classifier. This perspective implicitly adopts the Unconstrained Feature Model assumption [43], positing that the backbone network is sufficiently expressive to generate arbitrary features and that gradients on features translate directly to feature displacement. While this assumption generally holds for deep neural networks, it may oversimplify the dynamics in shallow networks, where the class means $\bm{\mu}_{k}$ might be insufficient to characterize feature evolution. Indeed, Nanda et al. [4] reported difficulties in observing Slingshots in shallow networks.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

[1] Vimal Thilak, Etai Littwin, Shuangfei Zhai, Omid Saremi, Roni Paiss, and Joshua Susskind. The slingshot mechanism: An empirical study of adaptive optimizers and the grokking phenomenon. arXiv preprint arXiv:2206.04817, 2022.

[2] Alethea Power, Yuri Burda, Harri Edwards, Igor Babuschkin, and Vedant Misra. Grokking: Generalization beyond overfitting on small algorithmic datasets. arXiv preprint arXiv:2201.02177, 2022.

[3] Jeremy Cohen, Simran Kaur, Yuanzhi Li, J. Zico Kolter, and Ameet Talwalkar. Gradient descent on neural networks typically occurs at the edge of stability. In International Conference on Learning Representations, 2021.

[4] Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, and Jacob Steinhardt. Progress measures for grokking via mechanistic interpretability. In The Eleventh International Conference on Learning Representations, 2023.

[5] Lucas Prieto, Melih Barsbey, Pedro A. M. Mediano, and Tolga Birdal. Grokking at the edge of numerical stability. In The Thirteenth International Conference on Learning Representations, 2025.

[6] Kaifeng Lyu and Jian Li. Gradient descent maximizes the margin of homogeneous neural networks. In International Conference on Learning Representations, 2020.

[7] Daniel Soudry, Elad Hoffer, Mor Shpigel Nacson, Suriya Gunasekar, and Nathan Srebro. The implicit bias of gradient descent on separable data. Journal of Machine Learning Research, 19(70):1–57, 2018.

[8] Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari S. Morcos, Ali Farhadi, and Ludwig Schmidt. Stable and low-precision training for large-scale vision-language models. In Thirty-seventh Conference on Neural Information Processing Systems, 2023.

[9] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. In The Twelfth International Conference on Learning Representations, 2024.

[10] Haiquan Qiu and Quanming Yao. Why low-precision transformer training fails: An analysis on flash attention. In The Fourteenth International Conference on Learning Representations, 2026.

[11] Ziming Liu, Eric J. Michaud, and Max Tegmark. Omnigrok: Grokking beyond algorithmic data. In The Eleventh International Conference on Learning Representations, 2023.

[12] Kaifeng Lyu, Jikai Jin, Zhiyuan Li, Simon Shaolei Du, Jason D. Lee, and Wei Hu. Dichotomy of early and late phase implicit biases can provably induce grokking. In The Twelfth International Conference on Learning Representations, 2024.

[13] Etienne Boursier, Scott Pesme, and Radu-Alexandru Dragomir. A theoretical framework for grokking: Interpolation followed by riemannian norm minimisation. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

[14] Yuandong Tian. Provable scaling laws of feature emergence from learning dynamics of grokking. In The Fourteenth International Conference on Learning Representations, 2026.

[15] Andrey Gromov. Grokking modular arithmetic. arXiv preprint arXiv:2301.02679, 2023.

[16] Tanishq Kumar, Blake Bordelon, Samuel J. Gershman, and Cengiz Pehlevan. Grokking as the transition from lazy to rich training dynamics. In The Twelfth International Conference on Learning Representations, 2024.

[17] Satvik Golechha. Progress measures for grokking on real-world tasks. arXiv preprint arXiv:2405.12755, 2024.

[18] Hari K. Prakash and Charles H. Martin. Grokking and generalization collapse: Insights from HTSR theory. arXiv preprint arXiv:2506.04434, 2025.

[19] Zhiwei Xu, Zhiyu Ni, Yixin Wang, and Wei Hu. Let me grok for you: Accelerating grokking via embedding transfer from a weaker model. In The Thirteenth International Conference on Learning Representations, 2025.

[20] Vardan Papyan, X. Y. Han, and David L. Donoho. Prevalence of neural collapse during the terminal phase of deep learning training. Proceedings of the National Academy of Sciences, 117(40):24652–24663, 2020.

[21] Jianfeng Lu and Stefan Steinerberger. Neural collapse under cross-entropy loss. Applied and Computational Harmonic Analysis, 59:224–241, 2022. ISSN 1063-5203. Special Issue on Harmonic Analysis and Machine Learning.

[22] Connall Garrod and Jonathan P. Keating. The persistence of neural collapse despite low-rank bias. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

[23] Hien Dang, Tho Tran Huu, Tan Minh Nguyen, and Nhat Ho. Neural collapse for cross-entropy class-imbalanced learning with unconstrained reLU features model. In Forty-first International Conference on Machine Learning, 2024.

[24] Keitaro Sakamoto and Issei Sato. Explaining grokking and information bottleneck through neural collapse emergence. arXiv preprint arXiv:2509.20829, 2025.

[25] Ting Han, Linara Adilova, Henning Petzka, Jens Kleesiek, and Michael Kamp. Flatness is necessary, neural collapse is not: Rethinking generalization via grokking. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

[26] Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In The Third International Conference on Learning Representations, 2015.

[27] Sashank J. Reddi, Satyen Kale, and Sanjiv Kumar. On the convergence of adam and beyond. In International Conference on Learning Representations, 2018.

[28] Noam Shazeer and Mitchell Stern. Adafactor: Adaptive learning rates with sublinear memory cost. In International Conference on Machine Learning, pages 4596–4604. PMLR, 2018.

[29] Yushun Zhang, Congliang Chen, Naichen Shi, Ruoyu Sun, and Zhi-Quan Luo. Adam can converge without any modification on update rules. In Advances in Neural Information Processing Systems, 2022.

[30] Jeremy Cohen, Behrooz Ghorbani, Shankar Krishnan, Naman Agarwal, Sourabh Medapati, Michal Badura, Daniel Suo, Zachary Nado, George E. Dahl, and Justin Gilmer. Adaptive gradient methods at the edge of stability. In NeurIPS 2023 Workshop Heavy Tails in Machine Learning, 2023.

[31] Jeremy Cohen, Alex Damian, Ameet Talwalkar, J. Zico Kolter, and Jason D. Lee. Understanding optimization in deep learning with central flows. In The Thirteenth International Conference on Learning Representations, 2025.

[32] Igor Molybog, Peter Albert, Moya Chen, Zachary DeVito, David Esiobu, Naman Goyal, Punit Singh Koura, Sharan Narang, Andrew Poulton, Ruan Silva, et al. A theory on Adam instability in large-scale machine learning. arXiv preprint arXiv:2304.09871, 2023.

[33] Zhiwei Bai, Zhangchen Zhou, Jiajie Zhao, Xiaolong Li, Zhiyu Li, Feiyu Xiong, Hongkang Yang, Yaoyu Zhang, and Zhi-Qin John Xu. Adaptive preconditioners trigger loss spikes in Adam. arXiv preprint arXiv:2506.04805, 2025.

[34] Chao Ma, Lei Wu, and Weinan E. A qualitative study of the dynamic behavior for adaptive gradient algorithms. In Proceedings of the 2nd Mathematical and Scientific Machine Learning Conference, volume 145 of Proceedings of Machine Learning Research, pages 671–692. PMLR, 2022.

[35] IEEE standard for floating-point arithmetic. IEEE Std 754-2019 (Revision of IEEE 754-2008), pages 1–84, 2019.

[36] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. PyTorch: An imperative style, high-performance deep learning library. Advances in neural information processing systems, 32, 2019.

[37] Mitchell Wortsman, Peter J. Liu, Lechao Xiao, Katie E. Everett, Alexander A. Alemi, Ben Adlam, John D. Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha Sohl-Dickstein, Kelvin Xu, Jaehoon Lee, Justin Gilmer, and Simon Kornblith. Small-scale proxies for large-scale transformer training instabilities. In The Twelfth International Conference on Learning Representations, 2024.

[38] Antonio Orvieto and Robert M. Gower. In search of Adam's secret sauce. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2026.

[39] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. PaLM: Scaling language modeling with pathways. Journal of Machine Learning Research, 24(240):1–113, 2023.

[40] Hadi Daneshmand, Jonas Kohler, Francis Bach, Thomas Hofmann, and Aurelien Lucchi. Batch normalization provably avoids ranks collapse for randomly initialised deep networks. Advances in Neural Information Processing Systems, 33:18387–18398, 2020.

[41] Jun Gao, Di He, Xu Tan, Tao Qin, Liwei Wang, and Tieyan Liu. Representation degeneration problem in training natural language generation models. In International Conference on Learning Representations, 2019.

[42] Liu Ziyin, Yizhou Xu, and Isaac L. Chuang. Neural thermodynamics: Entropic forces in deep and universal representation learning. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025.

[43] Dustin G. Mixon, Hans Parshall, and Jianzong Pi. Neural collapse with unconstrained features. Sampling Theory, Signal Processing, and Data Analysis, 20(2):11, 2022.

[44] Shuo Xie and Zhiyuan Li. Implicit bias of adamw: $\ell_{\infty}$-norm constrained optimization. In Forty-first International Conference on Machine Learning, 2024.

[45] Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, Mikhail Smelyanskiy, and Ping Tak Peter Tang. On large-batch training for deep learning: Generalization gap and sharp minima. In International Conference on Learning Representations, 2017.

[46] Samuel L. Smith and Quoc V. Le. A bayesian perspective on generalization and stochastic gradient descent. In International Conference on Learning Representations, 2018.

[47] Vimal Thilak, Etai Littwin, Shuangfei Zhai, Omid Saremi, Roni Paiss, and Joshua M. Susskind. The slingshot effect: A late-stage optimization anomaly in adaptive gradient methods. Transactions on Machine Learning Research, 2024. ISSN 2835-8856.

[48] Felix Stollenwerk, Anna Lokrantz, and Niclas Hertzberg. Output embedding centering for stable llm pretraining. arXiv preprint arXiv:2601.02031, 2026.

[49] Vardan Papyan. Traces of class/cross-class structure pervade deep learning spectra. Journal of Machine Learning Research, 21(252):1–64, 2020.

[50] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

[51] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770–778, 2016.

[52] Karen Simonyan and Andrew Zisserman. Very deep convolutional networks for large-scale image recognition. In Yoshua Bengio and Yann LeCun, editors, 3rd International Conference on Learning Representations, 2015.

[53] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In 9th International Conference on Learning Representations, 2021.

## Appendix Contents

- A Additional Discussion
  - A.1 More Mitigation Experiments
  - A.2 Is Slingshot an Edge of Stability Phenomenon?
  - A.3 Why are Slingshots Rare in Practical Settings?
  - A.4 Discussion on output logit divergence in LLMs
- B Additional Results
- C Proofs
  - C.1 Proof of Theorem 3.4
  - C.2 Proof of Proposition 3.6
  - C.3 Proof of Theorem 3.7: Numerical Feature Inflation
  - C.4 Proof of Theorem A.1
- D Experimental Details
  - D.1 Modular Arithmetic
  - D.2 Image Classification (CIFAR-10)
  - D.3 Large Language Models

## A Additional Discussion

### A.1 More Mitigation Experiments

#### A.1.1 Dataset Size

To rigorously evaluate whether the Slingshot mechanism is an artifact confined to the small-data regime, we conducted experiments on CIFAR-10 subsets of varying magnitudes: $N\in\{200,2000,20000,50000\}$, where $N=50000$ represents the full training set. To disentangle the effect of dataset size from the noise induced by stochastic sampling (as discussed in Appendix A.3.2), we employed Full Batch Adam for all configurations.

We observed distinct Slingshot loss spikes across all dataset sizes, including the full CIFAR-10 set. This empirical evidence demonstrates that the occurrence of Slingshots is independent of the dataset size. It confirms that as long as the model possesses sufficient capacity to drive the residual probability mass $\epsilon$ below the floating-point absorption threshold, the $\mathcal{NFI}$ feedback loop will be triggered, provided that the optimization trajectory is not continuously disrupted by mini-batch noise.

#### A.1.2 Learning Rate

We conducted a sensitivity analysis by sweeping the global learning rate $\eta$ across the range $\{10^{-2},10^{-3},10^{-4},10^{-5}\}$. Counter-intuitively, we observe that smaller learning rates are significantly more prone to triggering Slingshot instabilities.

This phenomenon implies that a larger learning rate provides a crucial form of implicit regularization. Large step sizes introduce stochastic noise that prevents the optimizer from settling into sharp, rugged basins of attraction, effectively smoothing the optimization trajectory. In contrast, a small learning rate allows the model to converge faithfully to the nearest local minimum. In the complex loss landscape of deep networks, these "nearest" solutions are frequently "bad" local minima characterized by extreme sharpness.

#### A.1.3 Bias

We find that including a bias term in the classification layer accelerates the occurrence of Slingshots. This instability stems from a significant scale discrepancy between the updates of weights and biases. The gradient with respect to the weight $\bm{W}_{k}$ is scaled by the feature vector $\bm{h}$:

$$\nabla_{\bm{W}_{k}}\mathcal{L}=(\hat{y}_{k}-y_{k})\bm{h} \tag{9}$$

In contrast, the gradient with respect to the bias $b_{k}$ is:

$$\nabla_{b_{k}}\mathcal{L}=(\hat{y}_{k}-y_{k}) \tag{10}$$

In our experiments, the feature norm $\|\bm{h}\|$ grows to approximately $10^{2}$. This implies that the weight matrix $\bm{W}$ updates two orders of magnitude faster than the bias $b$. As a result, the bias term effectively "lags behind" the rapidly evolving weights. This dynamic mismatch destabilizes the logit computation $z_{k}=\bm{W}_{k}^{T}\bm{h}+b_{k}$, making the system more prone to violating the absorption threshold and triggering spikes.

![Figure 4](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//04318e84-7107-4b7f-b6fa-159cb9d73690/markdown_0/imgs/img_in_chart_box_217_153_971_458.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A57Z%2F-1%2F%2Fb6d49f9565d536cfb54cfe54af5060997aa98bc7afc60ae4d0490ab909f9298b)

**Figure 4:** (a) Training Loss with different learning rates. (b) Train Loss with label smoothing.

#### A.1.4 Numerical Underflow

We demonstrate that the Slingshot mechanism is unrelated to numerical underflow (often referred to as precision overflow or range truncation).

Floating-point arithmetic is subject to two distinct types of precision loss: absorption error (due to limited mantissa bits) and underflow (due to limited exponent bits). Underflow occurs when a value is smaller than the minimum representable positive number, causing it to be truncated to zero. Specifically, for the Softmax function, the gradient with respect to the minimum logit $z_{min}$ vanishes if:

$$\exp(z_{min}-z_{max})<2^{-(p-1+2^{E-1}-2)} \tag{11}$$

where $p$ denotes the number of mantissa bits and $E$ the number of exponent bits. For standard float32 precision, this cutoff occurs when the logit difference satisfies $z_{max}-z_{min}>149\ln 2\approx 103.28$.

To rule out underflow as a cause, we conducted an experiment where we explicitly clamped the logits such that the margin satisfies $z_{min}\geq z_{max}-100$ at all times. This constraint guarantees that gradients remain strictly within the representable range of float32. We observed that Slingshot spikes persist despite this intervention, confirming that the phenomenon is driven purely by absorption errors in the mantissa, independent of exponent-based underflow.

### A.2 Is Slingshot an Edge of Stability Phenomenon?

While both the Slingshot mechanism and the Edge of Stability (EOS) phenomenon manifest as frequent oscillations and spikes in the training loss trajectory, our theoretical analysis and empirical evidence demonstrate that they are governed by fundamentally different mechanisms.

In the context of convex optimization, the condition for Gradient Descent (GD) to converge stably on a function $f$ is that the learning rate must satisfy $\eta<2/\lambda$, where $\lambda$ represents the Lipschitz constant of the gradient $\nabla f$. For twice-differentiable functions, $\lambda$ corresponds to the upper bound of the maximum eigenvalue (spectral norm) of the Hessian matrix $\nabla^{2}f(x)$.

Cohen et al. [3] identified the phenomenon of "Progressive Sharpening" in neural network training, where the maximum eigenvalue of the Hessian, $\lambda_{max}$, steadily increases until it reaches the stability threshold $2/\eta$. Upon breaching this limit, the optimization enters an unstable regime characterized by oscillations, which effectively regulate $\lambda_{max}$ to hover around the critical value $2/\eta$. This self-stabilizing behavior near the limit of divergence is termed the "Edge of Stability". The visual signature of EOS in the training loss curve is typically a series of high-frequency oscillations.

For adaptive optimizers, the stability condition extends to the maximum eigenvalue of the Preconditioned Hessian $\mathbf{P}\mathbf{H}(w)$, where $\mathbf{P}=\mathrm{diag}(1/(\sqrt{v}+\epsilon))$ acts as the preconditioner [30, 31]. In the presence of momentum (e.g., in Adam), this stability threshold is further modified by a coefficient $\kappa(\beta_{1},\beta_{2})$ dependent on the hyperparameters [30, 33].

Although Slingshot events also manifest as loss spikes, their underlying principle is distinct from EOS for several reasons:

![Figure 5(a)](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f86d2e46-1f3e-423b-b286-3f7d7a24303f/markdown_0/imgs/img_in_chart_box_219_153_568_432.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A26%3A00Z%2F-1%2F%2F5439b47f71d1dbef82789e07a2e63073010824c3bdb1b928c48de1bd4c6b56e3)

![Figure 5(b)](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f86d2e46-1f3e-423b-b286-3f7d7a24303f/markdown_0/imgs/img_in_chart_box_622_153_971_432.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A26%3A00Z%2F-1%2F%2Ff716ed4fe4ceff94714fe219a3a4b6d044322666685f2192de31b3e6df7d6648)

**Figure 5:** Coexistence of EOS and Slingshot Phenomena. (a) Training Loss showing early EOS oscillations versus late-stage numerical spikes. (b) Evolution of Maximum Hessian Eigenvalue $\lambda_{max}$.

#### A.2.1 Vanishing Hessian under Cross-Entropy

First, in the specific setting of CE loss, the progressive sharpening required for EOS does not occur in the late stages of training. Instead, $\lambda_{max}$ tends toward zero.

**Theorem A.1.** Consider a neural network with parameters $\theta\in\mathbb{R}^{d}$ and output logits $z(\theta,x)\in\mathbb{R}^{K}$. For a classification task with Cross-Entropy loss $\mathcal{L}$, if the model converges to an interpolation solution (i.e., the predicted probability vector $\hat{y}$ converges to the one-hot label $y$), then the maximum eigenvalue of the Hessian matrix $\lambda_{\max}(H_{\theta})$ converges to 0, provided that the derivatives of the network are locally bounded.

The proof is provided in Section C.4. Consequently, the optimization operates far below the stability threshold $2/\eta$ during the late training phase, implying that the instability does not arise from the curvature of the loss landscape.

#### A.2.2 Numerical Artifact vs. Intrinsic Property

Second, EOS is an intrinsic property of the optimization landscape that persists regardless of numerical precision. In stark contrast, the Slingshot effect is a numerical artifact. As demonstrated in our main results, simply increasing the precision to float64 eliminates Slingshot spikes entirely, whereas true EOS oscillations would persist in double precision.

#### A.2.3 Coexistence of Phenomena

Finally, we note that these two phenomena can coexist within the same training run. We verified this by training a narrow network (hidden dimension $d=20$). As illustrated in Figure 5, the model trained in float32 exhibits loss spikes in both the early and late stages of training. However, when trained in float64, the late-stage spikes (Slingshots) disappear, while the early-stage oscillations—occurring while $\lambda_{max}$ is still finite and large—persist. This confirms that the early instability is genuine EOS, while the late-stage instability is strictly a result of numerical breakdown.

### A.3 Why are Slingshots Rare in Practical Settings?

The Slingshot mechanism has remained largely underexplored primarily because it rarely manifests under standard deep learning training configurations. We identify two dominant factors that naturally suppress this phenomenon in conventional settings:

#### A.3.1 Weight Decay

Explicit regularization effectively constrains the magnitude of weights and, by extension, the growth of output logits. Xie & Li [44] theoretically demonstrated that for the AdamW optimizer with a weight decay factor $\lambda$, the parameter magnitude is bounded by $\|w\|_{\infty}\lesssim 1/\lambda$. Since the logits are kept within a finite, bounded range, the logit margin $z_{m}-\max_{k\neq m}z_{k}$ rarely exceeds the critical threshold required to trigger floating-point absorption errors (approx. 16 for float32). Without this numerical breakdown, the feedback loop cannot initiate.

#### A.3.2 Mini-Batch

While we have confirmed that Slingshot events can occur on the full CIFAR-10 dataset, they are often more difficult to observe in standard training regimes due to the dynamics of mini-batch. We identify two primary mechanisms through which mini-batching suppresses or delays the onset of $\mathcal{NFI}$:

**Stochastic Delay of Convergence.** The onset of the $\mathcal{NFI}$ feedback loop requires the model to enter a "silent" regime where the residual probability mass $\epsilon$ drops below the floating-point absorption threshold (approx. $10^{-7}$ for float32). In full-batch gradient descent, the loss decreases monotonically and rapidly, allowing the model to hit this numerical floor quickly. However, the stochastic noise introduced by mini-batch sampling creates fluctuations in the optimization trajectory. These fluctuations significantly impede the precise, asymptotic convergence required to trigger absorption errors.

**Implicit Regularization towards Flat Minima.** More fundamentally, mini-batch SGD creates an implicit regularization effect that biases the optimization towards flatter minima [45, 46]. Therefore, Slingshots are most prominent when the batch size is large enough (approximating full-batch dynamics).

#### A.3.3 Implications for Low-Precision Training

While Slingshot events are effectively mitigated in standard float32 training, our findings suggest they may pose a significant latent risk for modern low-precision paradigms. As the field moves toward BF16, FP8, and even FP4 training for Large Language Models, the margin required to trigger absorption errors shrinks dramatically. We posit that loss spikes induced by $\mathcal{NFI}$ could become a critical source of instability in these aggressive quantization regimes.

### A.4 Discussion on output logit divergence in LLMs

Abnormally rapid logit growth after long-term LLM training was first observed in PaLM [39] and was later termed "output logit divergence" by Wortsman et al. [37]. In their experiments, the average logit rapidly drifts toward negative infinity, which appears qualitatively similar to the drift dynamics observed in our setting (see Figure 1(c)). In our setting, the origin of this drift is explicit: as $\bm{W}_{G}$ and $\bm{\mu}_{G}$ become anti-parallel and grow exponentially, every logit contains a large common component

$$z_{k}=\bm{W}_{k}^{\top}\bm{h}=(\bm{W}_{G}+\bm{W}_{k}^{*})^{\top}(\bm{\mu}_{G}+\bm{h}^{*})=\bm{W}_{G}^{\top}\bm{\mu}_{G}+\bm{W}_{G}^{\top}\bm{h}^{*}+(\bm{W}_{k}^{*})^{\top}\bm{\mu}_{G}+(\bm{W}_{k}^{*})^{\top}\bm{h}^{*}. \tag{12}$$

The dominant term $\bm{W}_{G}^{\top}\bm{\mu}_{G}$ tends to $-\infty$, thereby driving all logits downward. Both Wortsman et al. and Thilak et al. [47] noted possible similarities between these phenomena, and we initially considered that they might share a related origin. However, when we attempted to reproduce this phenomenon, we did not observe the same behavior. Following the model architectures and hyperparameters described in their paper, we trained GPT-2 models with 19M and 150M parameters. We first implemented the experiments in PyTorch, but we could not reproduce the divergence of logits toward negative infinity reported in Figure 4 of the arXiv version of their paper (Figure G.2 in the proceedings version). We then used NanoDo ([https://github.com/google-deepmind/nanodo](https://github.com/google-deepmind/nanodo)), the JAX/Flax-based small GPT-2 implementation that their paper states it is based on. After modifying the configuration to match the paper description as closely as possible, we still did not observe the reported phenomenon.

After further checking related materials, we found that, despite the paper being an ICLR Oral, we are not aware of any independent work that has successfully reproduced the same phenomenon in the three years since its publication. Stollenwerk et al. [48] report a successful reproduction, but when we ran their released source code, the observed behavior was not exactly the same. In addition, we noticed that only Google-related open-source models, such as PaLM and Gemma, discuss how to mitigate output logit divergence in their technical reports, while other open-source models do not mention this issue. This is surprising, because Wortsman et al. claim that the phenomenon can simply be reproduced in a model with only 2.4M parameters by increasing the learning rate to $0.1$.

Therefore, we suspect that this phenomenon may be specific to running JAX/Flax on TPUs, or that there may be additional implementation details that were not described in the paper. Unlike PyTorch, which provides relatively mature precision protection through autocast, mixed-precision training in Flax often requires manual casting when implementing neural network modules. This may introduce additional precision-related issues.

The phenomenon we observe in LLMs is instead consistent with Stollenwerk et al.: the output logits diverge toward positive infinity.

## B Additional Results

**Table 1:** Summary of Loss Spike observations across different model architectures and datasets.

| Model | Dataset | Loss Spike? | Figure |
| --- | --- | --- | --- |
| Transformer | Modular Division | Yes | Figure 6 |
| MLP | Modular Division | Yes | Figure 7 |
| MLP | CIFAR-10 | Yes | Figure 8 |
| VGG11 | CIFAR-10 | Yes | Figure 9 |
| VGG11 with BN | CIFAR-10 | Yes | Figure 10 |
| ViT | CIFAR-10 | Yes | Figure 11 |
| ResNet18 | CIFAR-10 | No | Figure 12 |

![Figure 6](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f153a3a1-a521-456d-8e3c-d60287208bed/markdown_0/imgs/img_in_chart_box_215_754_973_1005.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A43Z%2F-1%2F%2F249e4bad8972eb7b52cea12afdfd1be255cbe25260da0ceae17ad1438a5ffedc)

**Figure 6:** Slingshot in Transformer on modular division.

![Figure 7](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f153a3a1-a521-456d-8e3c-d60287208bed/markdown_0/imgs/img_in_chart_box_215_1118_972_1372.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A43Z%2F-1%2F%2Fe3dd93258d609401fe75049aea7f528a835cc78eebd86fe98231e09522d43a80)

**Figure 7:** Slingshot in MLP on modular division.

![Figure 8](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f60f3da4-d7d1-4e43-98f8-9d4d6660ad5d/markdown_0/imgs/img_in_chart_box_216_151_974_405.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A42Z%2F-1%2F%2F3501367d7a7861d39c05ec3df36facf36c613693c8ad39f7470758de442fbdf5)

**Figure 8:** Slingshot in MLP on CIFAR-10.

![Figure 9](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f60f3da4-d7d1-4e43-98f8-9d4d6660ad5d/markdown_0/imgs/img_in_chart_box_216_478_973_730.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A42Z%2F-1%2F%2F7876b817cebc04df58d7b77dc84418be62dc473b7762f2b6480405e9eaa35cd6)

**Figure 9:** Slingshot in VGG11 on CIFAR-10.

![Figure 10](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f60f3da4-d7d1-4e43-98f8-9d4d6660ad5d/markdown_0/imgs/img_in_chart_box_215_803_972_1056.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A43Z%2F-1%2F%2F6eb3fe869aaf303a5d27d5d846c2a30f00ec9304be6402c6f743835ceb24ddda)

**Figure 10:** Slingshot in VGG11 with BN on CIFAR-10.

![Figure 11](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//f60f3da4-d7d1-4e43-98f8-9d4d6660ad5d/markdown_0/imgs/img_in_chart_box_215_1144_972_1397.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T11%3A19%3A43Z%2F-1%2F%2Fea3078618558b5a6b1d32daffc7ab83ac13714a74a514d0d665bf134435b3e21)

**Figure 11:** Slingshot in ViT on CIFAR-10.

![Figure 12](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//45d58230-e441-400e-87b6-1199cdb9ae10/markdown_0/imgs/img_in_chart_box_216_152_973_403.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T12%3A02%3A01Z%2F-1%2F%2Ff1c8426dc09703425de611bd22e22949e821bb85cca21ac14c0c0300940ff602)

**Figure 12:** No Slingshot in ResNet18 on CIFAR-10.

![Figure 13](https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/structure-v3-online//45d58230-e441-400e-87b6-1199cdb9ae10/markdown_0/imgs/img_in_chart_box_344_523_834_912.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T12%3A02%3A01Z%2F-1%2F%2F4bb75ebf763f183b12fce007efe8ee8e3d73d966c23fb5c76a5ed82385e5cba2)

**Figure 13:** The average logit of different precisions in LLM training.

## C Proofs

### C.1 Proof of Theorem 3.4

In this section, we provide the detailed derivation for Theorem 3.4, demonstrating how floating-point absorption errors (Softmax Collapse) coupled with the geometry of Neural Collapse induce a deterministic drift in the global weight mean.

#### C.1.1 Preliminaries and Assumptions

We consider a classification task with $K$ classes, a batch size of $B$, and a learning rate $\eta$. Let $(\bm{x}, y)$ denote an input-label pair, and $\bm{h}\in\mathbb{R}^{d}$ be the feature vector of $\bm{x}$. The logits are given by $\bm{z}=\bm{W}\bm{h}$, where $\bm{W}\in\mathbb{R}^{K\times d}$.

We assume the model is in a state of approximate Neural Collapse (NC), satisfying:

- NC1: Features collapse to class means: $\bm{h}_{k,i}\approx\bm{\mu}_{k}=\bm{\mu}_{G}+\bm{\mu}_{k}^{*}$.
- NC2: Centered class means $\bm{\mu}_{k}^{*}$ form a Simplex ETF satisfying $\langle\bm{\mu}_{p}^{*},\bm{\mu}_{q}^{*}\rangle=-\frac{1}{K-1}\|\bm{\mu}^{*}\|^{2}$ for $p\neq q$.
- NC3: Classifiers align with features: $\bm{W}_{k}\propto\bm{\mu}_{k}^{*}$, implying $\|\bm{W}_{k}\|=\|\bm{W}\|$ and $\langle\bm{W}_{p},\bm{W}_{q}\rangle=-\frac{1}{K-1}\|\bm{W}\|^{2}$ for centered weights.

#### C.1.2 Breakdown of the Zero-Sum Constraint

The gradient of the Cross-Entropy loss $\mathcal{L}$ with respect to the $k$-th classifier weight $\bm{W}_{k}$ for a single sample $(\bm{x}, y)$ is:

$$\nabla_{\bm{W}_{k}}\mathcal{L}=(\hat{y}_{k}-y_{k})\bm{h} \tag{13}$$

where $y_{k}$ is the one-hot label (1 if $k=r$, 0 otherwise) and $\hat{y}_{k}$ is the softmax probability.

Consider the gradient of the global weight mean $\bm{W}_{G}=\frac{1}{K}\sum_{k=1}^{K}\bm{W}_{k}$. By summing the gradients over all classes:

$$\nabla_{\bm{W}_{G}}\mathcal{L}=\frac{1}{K}\sum_{k=1}^{K}(\hat{y}_{k}-y_{k})\bm{h}=\frac{1}{K}\left(\underbrace{\sum_{k=1}^{K}\hat{y}_{k}}_{1}-\underbrace{\sum_{k=1}^{K}y_{k}}_{1}\right)\bm{h}=0 \tag{14}$$

In ideal arithmetic, $\bm{W}_{G}$ receives zero gradient and remains static.

#### C.1.3 The Softmax Collapse (SC) Scenario

Under SC, as defined in Section 3, the floating-point absorption error occurs when calculating the loss contribution of the correct class $r$. Specifically, the term $\hat{y}_{r}-1$ is numerically rounded to $0$ because the precision limit prevents subtracting the small residual $(1-\hat{y}_{r})$ from the large mantissa of 1. Thus, the summation becomes:

$$\sum_{k=1}^{K}\nabla_{\bm{W}_{k}}\mathcal{L}=(\hat{y}_{r}-y_{r})\bm{h}+\sum_{k\neq r}(\hat{y}_{k}-0)\bm{h} \tag{15}$$

$$\approx 0\cdot\bm{h}+\sum_{k\neq r}\hat{y}_{k}\bm{h} \tag{16}$$

$$=\epsilon\bm{h} \tag{17}$$

where $\epsilon=\sum_{k\neq r}\hat{y}_{k}>0$ represents the total probability mass assigned to incorrect classes.

#### C.1.4 Quantifying the Residual $\epsilon$

Assuming the model is in the NC state, we can approximate $\hat{y}_{k}$ for incorrect classes ($k\neq r$) using the ETF geometry. The probability is given by $\hat{y}_{k}\approx\exp(z_{k}-z_{r})$. Using NC3 alignment, for a sample of class $r$:

- Correct logit: $z_{r}=\langle\bm{W}_{r},\bm{h}\rangle\approx\|\bm{W}\|\|\bm{\mu}^{*}\|$
- Incorrect logit ($k\neq r$): $z_{k}=\langle\bm{W}_{k},\bm{h}\rangle\approx\|\bm{W}\|\|\bm{\mu}^{*}\|\cos\theta_{\mathrm{ETF}}=-\frac{1}{K-1}\|\bm{W}\|\|\bm{\mu}^{*}\|$

Substituting these into the exponent:

$$\hat{y}_{k}\approx\exp\left(-\frac{1}{K-1}\|\bm{W}\|\|\bm{\mu}^{*}\|-\|\bm{W}\|\|\bm{\mu}^{*}\|\right) \tag{18}$$

$$=\exp\left(-\frac{K}{K-1}\|\bm{W}\|\|\bm{\mu}^{*}\|\right) \tag{19}$$

Summing over the $K-1$ incorrect classes:

$$\epsilon=\sum_{k\neq r}\hat{y}_{k}\approx(K-1)\exp\left(-\frac{K}{K-1}\|\bm{W}\|\|\bm{\mu}^{*}\|\right) \tag{20}$$

#### C.1.5 Batch Aggregation and Drift

Finally, we consider the update rule for $\bm{W}_{G}$ over a batch of size $B$ with learning rate $\eta$. We assume mean reduction for the loss.

$$\Delta\bm{W}_{G}=-\eta\left(\frac{1}{B}\sum_{i=1}^{B}\nabla_{\bm{W}_{G}}^{(i)}\mathcal{L}\right) \tag{21}$$

Substituting the residual gradient $\sum_{k}\nabla_{\bm{W}_{k}}^{(i)}\mathcal{L}=\epsilon_{i}\bm{h}_{i}$, and noting that $\nabla_{\bm{W}_{G}}=\frac{1}{K}\sum_{k}\nabla_{\bm{W}_{k}}$:

$$\Delta\bm{W}_{G}=-\frac{\eta}{KB}\sum_{i=1}^{B}\epsilon_{i}\bm{h}_{i} \tag{22}$$

Assuming $\epsilon_{i}\approx\epsilon$ is roughly constant across the batch (due to NC), we focus on the sum of features $\sum\bm{h}_{i}$. Under NC1 (feature collapse) and a class balanced dataset:

$$\mathbb{E}\left[\sum_{i=1}^{B}\bm{h}_{i}\right]=\sum_{k=1}^{K}\frac{B}{K}\bm{\mu}_{k}=\sum_{k=1}^{K}\frac{B}{K}(\bm{\mu}_{G}+\bm{\mu}_{k}^{*}) \tag{23}$$

Since the centered means $\bm{\mu}_{k}^{*}$ form an ETF, $\sum_{k}\bm{\mu}_{k}^{*}=\mathbf{0}$. Thus:

$$\mathbb{E}\left[\sum_{i=1}^{B}\bm{h}_{i}\right]=B\bm{\mu}_{G}. \tag{24}$$

Substituting this back into the update equation:

$$\mathbb{E}[\Delta\bm{W}_{G}]=-\frac{\eta\epsilon}{KB}(B\bm{\mu}_{G})=-\frac{\eta\epsilon}{K}\bm{\mu}_{G} \tag{25}$$

**Conclusion:** Under Softmax Collapse, the global weight vector $\bm{W}_{G}$ drifts continuously in the direction opposite to the global feature mean $\bm{\mu}_{G}$, proving Theorem 3.4.

### C.2 Proof of Proposition 3.6

In this section, we provide the derivation for Proposition 3.6. We analyze the gradient flow back to the feature layer under the regime of Softmax Collapse (SC) and drifted weights.

#### C.2.1 Gradient Decomposition

The gradient of the loss $\mathcal{L}$ with respect to the feature vector $\bm{h}$ is given by:

$$\nabla_{\bm{h}}\mathcal{L}=\bm{W}^{T}(\hat{\bm{y}}-\bm{y})=\sum_{k=1}^{K}(\hat{y}_{k}-y_{k})\bm{W}_{k} \tag{26}$$

We decompose the weight vectors into the global mean and the centered components: $\bm{W}_{k}=\bm{W}_{G}+\bm{W}_{k}^{*}$. Substituting this into the gradient:

$$\nabla_{\bm{h}}\mathcal{L}=\sum_{k=1}^{K}(\hat{y}_{k}-y_{k})(\bm{W}_{G}+\bm{W}_{k}^{*}) \tag{27}$$

#### C.2.2 Applying Softmax Collapse

Under the SC condition, the gradient contribution from the correct class $r$ vanishes (i.e., the term corresponding to $(\hat{y}_{r}-1)$ becomes strictly 0 due to absorption). For incorrect classes $k\neq r$, the label $y_{k}=0$. Thus, the summation simplifies to:

$$\nabla_{\bm{h}}\mathcal{L}\approx\sum_{k\neq r}\hat{y}_{k}(\bm{W}_{G}+\bm{W}_{k}^{*}) \tag{28}$$

We can separate this sum into two components:

$$\nabla_{\bm{h}}\mathcal{L}=\left(\sum_{k\neq r}\hat{y}_{k}\right)\bm{W}_{G}+\sum_{k\neq r}\hat{y}_{k}\bm{W}_{k}^{*} \tag{29}$$

Using the definition $\epsilon=\sum_{k\neq r}\hat{y}_{k}$, the first term simplifies to $\epsilon\bm{W}_{G}$.

#### C.2.3 Projection onto the Drift Direction

We now calculate the projection of this gradient onto the direction of the global weight drift $\bm{W}_{G}$. The projection operator is defined as:

$$\mathrm{Proj}_{\bm{W}_{G}}(\nabla_{\bm{h}}\mathcal{L})=\frac{\langle\nabla_{\bm{h}}\mathcal{L},\bm{W}_{G}\rangle}{\|\bm{W}_{G}\|^{2}}\bm{W}_{G} \tag{30}$$

First, we compute the inner product $\langle\nabla_{\bm{h}}\mathcal{L},\bm{W}_{G}\rangle$:

$$\langle\nabla_{\bm{h}}\mathcal{L},\bm{W}_{G}\rangle=\left\langle\epsilon\bm{W}_{G}+\sum_{k\neq r}\hat{y}_{k}\bm{W}_{k}^{*},\bm{W}_{G}\right\rangle \tag{31}$$

$$=\epsilon\langle\bm{W}_{G},\bm{W}_{G}\rangle+\sum_{k\neq r}\hat{y}_{k}\langle\bm{W}_{k}^{*},\bm{W}_{G}\rangle \tag{32}$$

We invoke the orthogonality assumption stated in Theorem 4: the global drift is orthogonal to the centered classification subspace, i.e., $\bm{W}_{G}\perp\mathrm{span}\{\bm{W}_{k}^{*}\}$. Therefore, $\langle\bm{W}_{k}^{*},\bm{W}_{G}\rangle=0$ for all $k$. The inner product simplifies to:

$$\langle\nabla_{\bm{h}}\mathcal{L},\bm{W}_{G}\rangle=\epsilon\|\bm{W}_{G}\|^{2} \tag{33}$$

Substituting this back into the projection equation:

$$\mathrm{Proj}_{\bm{W}_{G}}(\nabla_{\bm{h}}\mathcal{L})=\frac{\epsilon\|\bm{W}_{G}\|^{2}}{\|\bm{W}_{G}\|^{2}}\bm{W}_{G}=\epsilon\bm{W}_{G} \tag{34}$$

**Conclusion:** The feature vector $\bm{h}$ receives a consistent, non-zero gradient component $\epsilon\bm{W}_{G}$. Since $\bm{W}_{G}$ drifts towards $-\bm{\mu}_{G}$ (from Theorem 2), the update step $\bm{h}\leftarrow\bm{h}-\eta\nabla_{\bm{h}}\mathcal{L}$ effectively adds a component aligned with $+\bm{\mu}_{G}$, driving Numerical Feature Inflation.

### C.3 Proof of Theorem 3.7: Numerical Feature Inflation

In this section, we provide the rigorous proof for Theorem 3.7. We define the alignment of features towards the global mean as the inevitable consequence of the feedback loop established in Theorems 3.4 and 3.6.

#### C.3.1 Geometric Orthogonality

We first establish the geometric relationship between the global mean and the classification subspace.

**Lemma C.1 (Orthogonality of Global Mean).** For a ReLU network in the NC state with $K$ balanced classes, the global mean $\bm{\mu}_{G}=\frac{1}{K}\sum_{k=1}^{K}\bm{\mu}_{k}$ is orthogonal to the centered class mean subspace $\mathcal{S}_{NC}=\mathrm{span}\{\bm{\mu}_{k}^{*}\}_{k=1}^{K}$.

**Proof.** Dang et al. [23] have proved that for a ReLU network in the NC state, the uncentered class means $\bm{\mu}_{k}$ are mutually orthogonal ($\bm{\mu}_{p}^{T}\bm{\mu}_{q}=0$ for $p\neq q$) and reside in the first orthant.

The dataset is class balanced so that $\|\bm{\mu}_{k}\|=R$ for all $k$. Since the uncentered class means $\{\bm{\mu}_{k}\}$ form an orthogonal basis in the feature space (scaled by $R$), we can compute the squared norm of the global mean:

$$\left\|\bm{\mu}_{G}\right\|^{2}=\left\|\frac{1}{K}\sum_{k=1}^{K}\bm{\mu}_{k}\right\|^{2}=\frac{1}{K^{2}}\sum_{k=1}^{K}\left\|\bm{\mu}_{k}\right\|^{2}=\frac{1}{K^{2}}\cdot KR^{2}=\frac{R^{2}}{K} \tag{35}$$

Next, we compute the projection of any class mean $\bm{\mu}_{k}$ onto the global mean:

$$\langle\bm{\mu}_{G},\bm{\mu}_{k}\rangle=\frac{1}{K}\sum_{j=1}^{K}\langle\bm{\mu}_{j},\bm{\mu}_{k}\rangle=\frac{1}{K}\|\bm{\mu}_{k}\|^{2}=\frac{R^{2}}{K} \tag{36}$$

noting that cross-terms $\langle\bm{\mu}_{j},\bm{\mu}_{k}\rangle$ vanish for $j\neq k$. The centered class means are defined as $\bm{\mu}_{k}^{*}=\bm{\mu}_{k}-\bm{\mu}_{G}$. Calculating the inner product with $\bm{\mu}_{G}$:

$$\langle\bm{\mu}_{G},\bm{\mu}_{k}^{*}\rangle=\langle\bm{\mu}_{G},\bm{\mu}_{k}-\bm{\mu}_{G}\rangle=\langle\bm{\mu}_{G},\bm{\mu}_{k}\rangle-\left\|\bm{\mu}_{G}\right\|^{2}=\frac{R^{2}}{K}-\frac{R^{2}}{K}=0 \tag{37}$$

Since $\bm{\mu}_{G}$ is orthogonal to every basis vector $\bm{\mu}_{k}^{*}$ of the subspace $\mathcal{S}_{NC}$, it follows that $\bm{\mu}_{G}\perp\mathrm{span}\{\bm{\mu}_{k}^{*}\}$.

#### C.3.2 Asymptotic Alignment via Coupled Dynamics

We treat the evolution of the global weight mean $\bm{W}_{G}$ and global feature mean $\bm{\mu}_{G}$ as a coupled linear dynamical system in $\mathbb{R}^{d}$.

We derive the update rules for the vectors.

- From Theorem 3.4, the weight mean update is:

$$\bm{W}_{G}^{(t+1)}=\bm{W}_{G}^{(t)}-\alpha\bm{\mu}_{G}^{(t)} \tag{38}$$

where $\alpha=\frac{\eta\epsilon}{K}>0$.

- From Proposition 3.6, the feature gradients contain a component parallel to the current weight mean. Assuming the ETF structure leads to the cancellation of orthogonal components when averaged over a batch (i.e., $\sum_{k}\bm{W}_{k}^{*}\approx 0$), the update to the feature mean is dominated by:

$$\bm{\mu}_{G}^{(t+1)}=\bm{\mu}_{G}^{(t)}-\beta\bm{W}_{G}^{(t)} \tag{39}$$

where $\beta=\eta\epsilon>0$.

Let $\bm{u}^{(t)}=\begin{bmatrix}\bm{W}_{G}^{(t)}\\ \bm{\mu}_{G}^{(t)}\end{bmatrix}$ be the state vector in the product space $\mathbb{R}^{2d}$. The dynamics are governed by the block matrix $\mathbf{M}$:

$$\begin{bmatrix}\bm{W}_{G}^{(t+1)}\\ \bm{\mu}_{G}^{(t+1)}\end{bmatrix}=\begin{bmatrix}I&-\alpha I\\ -\beta I&I\end{bmatrix}\begin{bmatrix}\bm{W}_{G}^{(t)}\\ \bm{\mu}_{G}^{(t)}\end{bmatrix} \tag{40}$$

where $I$ is the $d\times d$ identity matrix.

$\mathbf{M}$ has two eigenvalues:

$$\lambda_{1}=1+\sqrt{\alpha\beta}=1+\eta\epsilon/\sqrt{K}>1 \tag{41}$$

$$\lambda_{2}=1-\sqrt{\alpha\beta}=1-\eta\epsilon/\sqrt{K}<1 \tag{42}$$

Solving $\mathbf{M}\bm{v}=\lambda\bm{v}$:

1. For $\lambda_{1}$:

$$
\begin{aligned}
&v_{W}-\alpha v_{\mu}=(1+\sqrt{\alpha\beta})v_{W}\\
\implies\;&-\alpha v_{\mu}=\sqrt{\alpha\beta}v_{W}\\
\implies\;&\bm{W}_{G}=-\frac{1}{\sqrt{K}}\bm{\mu}_{G}
\end{aligned}
\tag{43}
$$

2. For $\lambda_{2}$, $\bm{W}_{G}=\frac{1}{\sqrt{K}}\bm{\mu}_{G}$.

The state vector can be expressed as a linear combination of the eigenvectors:

$$\bm{u}^{(t)}=c_{1}\lambda_{1}^{t}\begin{bmatrix}-\frac{1}{\sqrt{K}}\bm{\mu}_{G}\\ \bm{\mu}_{G}\end{bmatrix}+c_{2}\lambda_{2}^{t}\begin{bmatrix}\frac{1}{\sqrt{K}}\bm{\mu}_{G}\\ \bm{\mu}_{G}\end{bmatrix} \tag{44}$$

As $t\to\infty$, the term with $\lambda_{1}$ dominates since $\lambda_{1}>1$ and $\lambda_{2}<1$:

$$\lim_{t\to\infty}\bm{u}^{(t)}\propto\begin{bmatrix}-\frac{1}{\sqrt{K}}\bm{\mu}_{G}\\ \bm{\mu}_{G}\end{bmatrix} \tag{45}$$

This leads to the asymptotic relationship:

$$\lim_{t\to\infty}\bm{W}_{G}^{(t)}\approx-\frac{1}{\sqrt{K}}\bm{\mu}_{G}^{(t)} \tag{46}$$

Therefore, the vectors asymptotically align with the relationship defined by the dominant eigenvector:

$$\lim_{t\to\infty}\cos(\bm{W}_{G}^{(t)},\bm{\mu}_{G}^{(t)})=-1 \tag{47}$$

And the norms grow exponentially:

$$\|\bm{W}_{G}^{(t)}\|\propto\left(1+\frac{\eta\epsilon}{\sqrt{K}}\right)^{t} \tag{48}$$

$$\|\bm{\mu}_{G}^{(t)}\|\propto\left(1+\frac{\eta\epsilon}{\sqrt{K}}\right)^{t} \tag{49}$$

#### C.3.3 Numerical Feature Inflation ($\mathcal{NFI}$)

Finally, we prove the second claim: the features condense toward $\bm{\mu}_{G}$. We decompose the feature update $\Delta\bm{h}$ into a parallel component along $\bm{\mu}_{G}$ and a perpendicular component in the subspace $\mathcal{S}_{NC}$. From Proposition 3.6, the gradient component along the drift direction is:

$$\bm{g}_{\parallel}=\mathrm{Proj}_{\bm{\mu}_{G}}(\nabla_{\bm{h}}\mathcal{L})=\epsilon\bm{W}_{G} \tag{50}$$

Given the result of Section C.3.2, for large $t$, we can approximate $\bm{W}_{G}\approx-\|\bm{W}_{G}\|\frac{\bm{\mu}_{G}}{\|\bm{\mu}_{G}\|}$. The gradient update step $h\leftarrow h-\eta\nabla_{h}\mathcal{L}$ adds a component:

$$\Delta h_{\parallel}=-\eta(\epsilon\bm{W}_{G})\approx\eta\epsilon\|\bm{W}_{G}\|\frac{\bm{\mu}_{G}}{\|\bm{\mu}_{G}\|} \tag{51}$$

For the perpendicular component, consider NC3$'$, the gradient is the weighted sum of centered ETF weights:

$$\bm{g}_{\perp}=\sum_{k\neq r}\hat{y}_{k}\bm{W}_{k}^{*} \tag{52}$$

In the ETF configuration, the vectors $\bm{W}_{k}^{*}$ sum to zero. The weighted sum $\bm{g}_{\perp}$ represents the residual interference. The magnitude of the parallel update is driven by the scalar sum of probabilities $\epsilon=\sum\hat{y}_{k}$, whereas the perpendicular update is a vector sum of randomly oriented Simplex vectors weighted by $\hat{y}_{k}\approx\epsilon/(K-1)$. Comparing the growth rates:

$$\frac{\|\Delta\bm{h}_{\parallel}\|}{\|\Delta\bm{h}_{\perp}\|}=\frac{\|\epsilon\bm{W}_{G}\|}{\left\|\sum_{k\neq r}\hat{y}_{k}\bm{W}_{k}^{*}\right\|}\approx\frac{\epsilon\|\bm{W}_{G}\|}{\sqrt{K-1}\frac{\epsilon}{K-1}\|\bm{W}^{*}\|}\propto\frac{\|\bm{W}_{G}\|}{\|\bm{W}^{*}\|} \tag{53}$$

As $\|\bm{W}_{G}\|$ grows exponentially due to the feedback loop while $\|\bm{W}^{*}\|$ (representing the fixed classification structure) grows linearly or remains bounded relative to the drift, the parallel component dominates. Therefore,

$$\lim_{t\to\infty}\frac{\|\bm{h}_{\perp}\|}{\|\bm{h}_{\parallel}\|}\to 0\implies\lim_{t\to\infty}\cos(\bm{h}_{t},\bm{\mu}_{G})\to 1 \tag{54}$$

This confirms that the feature space effectively collapses into a rank-1 subspace aligned with the global mean.

### C.4 Proof of Theorem A.1

In this section, we provide the detailed proof for Theorem A.1, demonstrating that the maximum eigenvalue of the Hessian matrix with respect to model parameters converges to zero as the model approaches the interpolation solution.

The Hessian matrix of the loss with respect to parameters, $H_{\theta}=\nabla_{\theta}^{2}\mathcal{L}$, can be decomposed into the generalized Gauss-Newton (GGN) term and the residual term [49]:

$$H_{\theta}=\underbrace{J^{T}H_{z}J}_{G(\theta)}+\underbrace{\sum_{k=1}^{K}(\nabla_{z}\mathcal{L})_{k}\nabla_{\theta}^{2}z_{k}}_{E(\theta)} \tag{55}$$

where $J=\nabla_{\theta}z\in\mathbb{R}^{K\times d}$ is the Jacobian matrix of the logits, and $H_{z}=\nabla_{z}^{2}\mathcal{L}\in\mathbb{R}^{K\times K}$ is the Hessian of the loss with respect to the logits. We analyze the convergence of these two terms separately.

#### C.4.1 Analysis of the Gauss-Newton Term $G(\theta)$

For Cross-Entropy loss with Softmax activation, the Hessian with respect to logits is given explicitly by:

$$H_{z}=\mathrm{diag}(\hat{y})-\hat{y}\hat{y}^{T} \tag{56}$$

where $\hat{y}=\mathrm{softmax}(z)$ is the predicted probability vector. Since $H_{z}$ is positive semi-definite, its spectral norm (maximum eigenvalue) is bounded by its trace:

$$\|H_{z}\|_{2}=\lambda_{\max}(H_{z})\leq\mathrm{tr}(H_{z})=\sum_{k=1}^{K}(\hat{y}_{k}-\hat{y}_{k}^{2})=1-\|\hat{y}\|_{2}^{2} \tag{57}$$

In the late stage of training, assuming the model enters the interpolation regime, the prediction $\hat{y}$ converges to the distinct one-hot label vector $y$. Since $\|y\|_{2}^{2}=1$, we have:

$$\lim_{\hat{y}\to y}\|H_{z}\|_{2}\leq\lim_{\hat{y}\to y}(1-\|\hat{y}\|_{2}^{2})=0 \tag{58}$$

Using the sub-multiplicativity of the matrix norm, the norm of the GGN term is bounded by:

$$\|G(\theta)\|_{2}=\|J^{T}H_{z}J\|_{2}\leq\|J\|_{2}^{2}\|H_{z}\|_{2} \tag{59}$$

Assuming the Jacobian $J$ is bounded in the local convergence region (i.e., $\exists M_{1}>0$ such that $\|J\|_{2}\leq M_{1}$), it follows that:

$$\lim_{\hat{y}\to y}\|G(\theta)\|_{2}=0 \tag{60}$$

#### C.4.2 Analysis of the Residual Term $E(\theta)$

The gradient of the loss with respect to logits is the prediction error: $\nabla_{z}\mathcal{L}=\hat{y}-y$. The residual term can be expanded as:

$$E(\theta)=\sum_{k=1}^{K}(\hat{y}_{k}-y_{k})\nabla_{\theta}^{2}z_{k} \tag{61}$$

Applying the triangle inequality:

$$\|E(\theta)\|_{2}\leq\sum_{k=1}^{K}|\hat{y}_{k}-y_{k}|\cdot\|\nabla_{\theta}^{2}z_{k}\|_{2}. \tag{62}$$

Assume the network function $z(\theta)$ is $C^{2}$ continuous and its second-order derivatives are locally bounded (i.e., $\exists M_{2}>0$ such that $\|\nabla_{\theta}^{2}z_{k}\|_{2}\leq M_{2}$). As $\hat{y}\to y$, the error term $|\hat{y}_{k}-y_{k}|\to 0$ for all classes $k$. Consequently:

$$\lim_{\hat{y}\to y}\|E(\theta)\|_{2}=0 \tag{63}$$

**Conclusion.** Combining the bounds for both terms:

$$\|H_{\theta}\|_{2}\leq\|G(\theta)\|_{2}+\|E(\theta)\|_{2} \tag{64}$$

Since both $\|G(\theta)\|_{2}\to 0$ and $\|E(\theta)\|_{2}\to 0$ as the model converges to the interpolation solution, we conclude that:

$$\lim_{\hat{y}\to y}\lambda_{\max}(H_{\theta})=0 \tag{65}$$

#### C.4.3 Label Smoothing leads to Non-Vanishing Hessian

In Theorem A.1, we proved that under standard Cross-Entropy loss with hard targets, the maximum eigenvalue of the Hessian $\lambda_{\max}\to 0$ because the predicted probability vector $\hat{y}$ converges to a one-hot vector. Here, we demonstrate that Label Smoothing fundamentally alters this asymptotic behavior.

**Definition C.2 (Label Smoothing).** Let $y$ be the one-hot label for the correct class $r$. Label Smoothing replaces $y$ with a soft target $y^{LS}$:

$$y_{k}^{LS}=\begin{cases}1-\alpha & \text{if }k=r\\ \frac{\alpha}{K-1} & \text{if }k\neq r\end{cases} \tag{66}$$

where $\alpha\in(0,1)$ is the smoothing parameter.

**Proof.** Consider the Gauss-Newton decomposition of the Hessian as defined in Equation (55). The core component governing the scale of the Hessian eigenvalues is the Hessian of the loss with respect to logits, $H_{z}=\mathrm{diag}(\hat{y})-\hat{y}\hat{y}^{T}$.

Unlike standard training where logits diverge to infinity to minimize loss (driving $\hat{y}\to y$), under Label Smoothing, the global minimum is achieved at finite logit values where the predicted distribution matches the soft target exactly:

$$\lim_{t\to\infty}\hat{y}=y^{LS} \tag{67}$$

Consequently, for the correct class $r$, the prediction $\hat{y}_{r}$ converges to $1-\alpha$ rather than $1$.

The trace of $H_{z}$ represents the sum of eigenvalues (variances of the categorical distribution):

$$\mathrm{tr}(H_{z})=\sum_{k=1}^{K}(\hat{y}_{k}-\hat{y}_{k}^{2})=1-\|\hat{y}\|_{2}^{2} \tag{68}$$

Substituting the limit $\hat{y}\to y^{LS}$:

$$\lim_{\hat{y}\to y^{LS}}\mathrm{tr}(H_{z})=1-\left((1-\alpha)^{2}+(K-1)\left(\frac{\alpha}{K-1}\right)^{2}\right) \tag{69}$$

$$=1-\left((1-\alpha)^{2}+\frac{\alpha^{2}}{K-1}\right) \tag{70}$$

$$=2\alpha-\alpha^{2}-\frac{\alpha^{2}}{K-1} \tag{71}$$

$$=\alpha\left(2-\alpha\left(1+\frac{1}{K-1}\right)\right) \tag{72}$$

Since $\alpha\in(0,1)$, the term $2-\alpha\left(1+\frac{1}{K-1}\right)>0$. Therefore, the trace of $H_{z}$ converges to a positive constant:

$$\lim_{\hat{y}\to y^{LS}}\mathrm{tr}(H_{z})=C_{LS}>0 \tag{73}$$

Since $H_{z}$ is positive semi-definite, its maximum eigenvalue is bounded below by the average eigenvalue:

$$\lambda_{\max}(H_{z})\geq\frac{\mathrm{tr}(H_{z})}{K}=\frac{C_{LS}}{K}>0 \tag{74}$$

Thus, the Gauss-Newton term satisfies:

$$\|G(\theta)\|_{2}=\|J^{T}H_{z}J\|_{2}\geq\|J\|_{2}^{2}\cdot\frac{C_{LS}}{K}>0 \tag{75}$$

Assuming the Jacobian $J$ remains bounded away from zero, we conclude that:

$$\lim_{t\to\infty}\lambda_{\max}(H_{\theta})\geq\lim_{t\to\infty}\|G(\theta)\|_{2}>0 \tag{76}$$

Therefore, under Label Smoothing, the maximum eigenvalue of the Hessian does not vanish, confirming that $\lambda_{\max}(H_{\theta})$ converges to a positive constant rather than zero.

## D Experimental Details

All of the experiments were conducted on NVIDIA RTX 5090 GPUs. For modular and CIFAR-10 experiments, each run takes approximately 1 hour. For LLM experiments, each run takes approximately 12 hours.

### D.1 Modular Arithmetic

For the modular arithmetic experiments, we focus on the task of modular division. Given a prime $p=97$, the model is trained to predict $c=(a\cdot b^{-1})\pmod{p}$ for all pairs $a\in\{0,\ldots,p-1\}$ and $b\in\{1,\ldots,p-1\}$.

**Dataset and Task.** The dataset consists of $p(p-1)$ samples. Each input is formatted as a sequence of four tokens: $[a,\mathrm{OP},b,=]$, where OP represents the division operator. The vocabulary size is $p+2$ to account for the operator and the equal sign. We employ a 50/50 training and validation split.

**Model Architectures.** We evaluate two primary architectures: a decoder-only Transformer and a deep MLP.

- Transformer [50]: A 2-layer decoder-only Transformer. Each layer consists of a multi-head self-attention mechanism with $n_{head}=4$ and a feed-forward network (FFN) with a hidden dimension of $4\times d_{model}$. The model uses $d_{model}=128$. In our primary unregularized experiments, Layer Normalization is disabled to isolate the Slingshot dynamics.
- MLP: A 6-layer fully connected MLP. The architecture comprises 5 hidden layers with a width of 512 and ReLU activations, followed by a final linear classification layer. The input is provided as flattened one-hot encodings of the token sequence. Bias terms are included in all linear layers.

**Training and Optimization.** All models are trained using the Adam optimizer with a cross-entropy loss function. No explicit regularization is applied during the baseline runs.

**Table 2:** Hyperparameters for Modular Arithmetic Experiments

| Hyperparameter | Value |
| --- | --- |
| Prime $p$ | 97 |
| Optimizer | Adam |
| Learning Rate | $10^{-3}$ |
| Warmup Steps | 10 |
| $\beta_{1},\beta_{2}$ | 0.9, 0.999 |
| $\varepsilon$ (Adam) | $10^{-8}$ |
| Weight Decay | 0.0 |
| Batch Size | 512 |
| Total Steps | 100,000 |
| Numerical Precision | Float32 |
| Random Seed | 42 |

### D.2 Image Classification (CIFAR-10)

For image classification tasks, we evaluate the Slingshot mechanism using the CIFAR-10 dataset.

**Dataset and Preprocessing.** Consistent with prior work on the Slingshot mechanism, we utilize the CIFAR-10 dataset. For evaluation, we use a fixed test set of 1,000 samples. Images are converted to tensors using a standard `transforms.ToTensor()` operation without additional data augmentation to ensure the optimization dynamics remain deterministic and focused on the numerical properties of the loss landscape.

**Model Architectures.** We conduct experiments across four distinct architectures to verify the universality of $\mathcal{NFI}$:

- MLP: A 6-layer fully connected MLP. The architecture comprises 5 hidden layers with a width of 512 and ReLU activations, followed by a final linear classification layer.
- ResNet18 [51]: A modified ResNet18 architecture optimized for the $32\times 32$ resolution of CIFAR-10. The first convolutional layer is replaced with a $3\times 3$ kernel (stride 1, padding 1) and the initial max-pooling layer is removed to prevent excessive spatial downsampling in early layers.
- VGG11 [52]: A standard VGG11 architecture, evaluated both with and without Batch Normalization. The classification head is simplified to a single linear layer to match the feature-classifier interface of our theoretical model.
- ViT [53]: A small-scale Vision Transformer with approximately 10M parameters. It utilizes a patch size of 4, an embedding dimension of 256, 12 transformer blocks, and 8 attention heads.

**Training and Optimization.** All models are trained for 10,000 epochs using the Adam optimizer. To isolate the effects of $\mathcal{NFI}$, we set weight decay to zero and use a standard cross-entropy loss without label smoothing.

**Table 3:** Hyperparameters for CIFAR-10 Image Classification

| Hyperparameter | Value |
| --- | --- |
| Optimizer | Adam |
| Learning Rate | $10^{-3}$ |
| $\beta_{1},\beta_{2}$ | 0.9, 0.95 |
| $\varepsilon$ (Adam) | $10^{-8}$ |
| Weight Decay | 0.0 |
| Label Smoothing | 0.0 |
| Batch Size | 2048 for ViT, Full Batch for others |
| Total Epochs | 10,000 |
| Numerical Precision | Float32 |
| Random Seed | 42 |

### D.3 Large Language Models

For the language modeling experiments, we use a nanoGPT-style decoder-only Transformer. We follow the experimental setup of Stollenwerk et al. [48] as closely as possible, including the optimizer, architecture, precision, training schedule, and data-processing settings. We do not change the training recipe, and only add additional measurements needed for our analysis, including the fraction of tokens in Softmax Collapse, the mean and norm of output logits, the global mean of the output embedding $\bm{W}_{G}$, and the effect of removing $\bm{W}_{G}$ during evaluation or training. The main hyperparameters are summarized in Table 4.

**Table 4:** Hyperparameters for the language modeling experiments.

| Hyperparameter | Value |
| --- | --- |
| optimizer | AdamW |
| $\beta_{1}$ | 0.9 |
| $\beta_{2}$ | 0.95 |
| $\varepsilon_{\mathrm{Adam}}$ | $10^{-8}$ |
| weight decay | 0.0 |
| gradient clipping | 1.0 |
| dropout | 0.0 |
| weight tying | false |
| QK-layernorm | yes |
| bias | no |
| learning rate schedule | cosine decay |
| minimum learning rate | $10^{-5}$ |
| normalization | LayerNorm |
| precision | BF16 |
| positional embedding | RoPE |
| vocabulary size | 50304 |
| hidden activation | SwiGLU |
| sequence length | 2048 |
| batch size (samples) | 64 |
| batch size (tokens) | 131072 |
| training length | 100000 steps $\approx$ 13.1B tokens |
| warmup | 5000 steps $\approx$ 0.7B tokens |
| embedding initialization | Normal with standard deviation $1/\sqrt{d}$ |
| weight initialization | Xavier with average of fan_in and fan_out |
