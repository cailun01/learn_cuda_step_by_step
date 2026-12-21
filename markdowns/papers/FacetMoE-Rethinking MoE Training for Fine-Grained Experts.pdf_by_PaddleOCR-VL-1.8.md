# FacetMoE: Rethinking MoE Training for Fine-Grained Experts

> Source: <https://arxiv.org/html/2612.12992>

Ximeng Liu1 Chenjie Wang1 Yufeng Li2 Yubin Wang2 Junwei Feng Zhuoheng Zhang Xiaoling Zhou Yiqiao Liao3 Chengru Song3

Independent Researcher

**Abstract.** Fine-grained Mixture-of-Experts (MoE) architectures improve model quality by activating more, narrower experts without increasing expert computation FLOPs. However, unchanged expert FLOPs mask a fundamental shift in the execution characteristics of MoE layers: activating more experts per token makes sparse communication nearly dense, a larger expert pool increases the cost of high-precision routing, and distributing the same computation across more, narrower experts increases activation traffic and temporary storage, reducing arithmetic intensity. These shifts call for rethinking the design of MoE training systems. We present FacetMoE, a training system designed for fine-grained MoE architectures. First, FacetMoE exploits diminishing communication sparsity to decouple token dispatch from routing using hardware-assisted AllGather and ReduceScatter, enabling communication to overlap with both router and expert computation. Second, it accelerates high-precision router computation on Tensor Cores through windowed accumulation and FP32 merging. Third, it redesigns MXFP8 expert computation to minimize memory traffic and storage through kernel fusion, shared FP8 representations, and on-chip activation replay. At the MoE layer level, FacetMoE achieves up to 2.50× speedup over the fastest evaluated baseline while maintaining comparable numerical accuracy. At the end-to-end level, we evaluate FacetMoE through from-scratch training of FG-OLMoE on 8 GPUs and continued pretraining of the 120B-parameter Nemotron 3 Super on 64 GPUs. FacetMoE achieves up to 2.00× the training throughput of Megatron-Core with BF16 All-to-All. Compared with MXFP8 HybridEP, FacetMoE completes both 1.05B-token training runs 1.38× faster, with 22–54% lower peak device memory and comparable validation loss.

## 1. Introduction

Mixture-of-Experts (MoE) has emerged as a promising architecture for scaling large language models, allowing model capacity to grow without proportionally increasing the computation required for each token. Recent studies have further demonstrated the benefits of fine-grained MoE architectures, which partition the feed-forward capacity into more, narrower experts and activate more experts per token. Under comparable total and activated parameter budgets, increasing expert granularity enables finer expert specialization and improves model quality ([Dai et al., 2024](#bib.bib4); [Ludziejewski et al., 2024](#bib.bib18)).

However, increasing expert granularity fundamentally changes the execution characteristics of MoE training. Although the total and activated expert parameter counts and the expert computation FLOPs remain unchanged, each token is routed to more experts, the router evaluates a larger number of experts, and individual expert matrix multiplications become narrower. These changes expose three limitations of existing MoE training systems.

**Challenge 1: Diminishing benefits of sparse communication.** Existing expert-parallel MoE systems commonly use All-to-Allv to dispatch tokens according to their routing decisions, thereby avoiding unnecessary communication with GPUs that do not host any selected experts. However, as the number of activated experts per token increases, each token becomes increasingly likely to be dispatched to most GPUs in the expert-parallel group. For example, under uniform routing with 512 experts, 32 activated experts per token, and eight expert-parallel GPUs, All-to-Allv already transfers 98.8% of the activation volume of AllGather, even when duplicate transfers to the same GPU are eliminated. Despite this diminishing communication-volume advantage, All-to-Allv still requires routing decisions before token dispatch can begin. Routing-dependent destinations also complicate the use of fixed multicast groups and the alignment of partial outputs for in-network reduction.

**Challenge 2: Increasing cost of high-precision router computation.** As the number of experts increases, the computational cost of the router grows proportionally. However, router computation is particularly sensitive to numerical errors, since small perturbations in the routing logits can change the discrete Top-$K$ expert selection ([Fedus et al., 2022](#bib.bib9)). Existing implementations face a trade-off between numerical accuracy and computational efficiency. Computing router projections in FP32 on CUDA cores incurs substantial overhead, whereas using reduced-precision operands on Tensor Cores introduces numerical errors even with FP32 accumulation. Prior techniques that decompose FP32 operands into multiple BF16 components mitigate operand rounding errors but do not eliminate Tensor Core accumulation errors, particularly for GEMMs with long reduction dimensions.

**Challenge 3: Increasing memory overhead of expert computation.** As individual experts become narrower, the arithmetic intensity of expert computation decreases, making data movement increasingly expensive relative to computation. While low-precision formats such as MXFP8 reduce operand sizes and accelerate GEMMs, existing MXFP8 implementations only partially address the memory overhead of the entire expert computation pipeline. TorchAO ([PyTorch, 2026](#bib.bib28)) performs quantization separately from grouped GEMMs and maintains multiple FP8 representations of operands used along different reduction axes. Transformer Engine ([NVIDIA, 2026f](#bib.bib26)) addresses some of these overheads through kernel fusion and two-dimensional weight scaling. However, its evaluated activation-checkpointing path still materializes replayed activations in BF16 and maintains separate FP8 representations of activation gradients. These overheads limit the benefits of MXFP8.

Together, these challenges suggest that efficiently training fine-grained MoE models requires more than accelerating individual expert GEMMs. Instead, it requires reconsidering the communication pattern, the execution of precision-sensitive router operations, and the dataflow of expert computation.

In this paper, we present **FacetMoE**, an efficient training system designed for fine-grained MoE architectures. We find that the changes in execution characteristics induced by increasing expert granularity also create opportunities to better exploit modern GPU hardware. FacetMoE realizes these opportunities through three complementary designs.

**Routing-decoupled expert-parallel communication.** We exploit the diminishing sparsity of token communication at large Top-$K$ by replacing routing-dependent All-to-Allv with AllGather for dispatch and ReduceScatter for combine. This removes the dependency of token dispatch on routing decisions. The regular communication pattern can use hardware multicast and in-network reduction on compatible GPU interconnect fabrics. We further integrate MXFP8 quantization into token dispatch to reduce communication volume and introduce a double-buffered chunk pipeline to overlap communication with expert computation while bounding temporary buffer sizes.

**High-precision Tensor Core router computation.** We accelerate router GEMMs using BF16 operand decomposition and introduce windowed accumulation to mitigate the numerical errors of Tensor Core accumulation. Rather than accumulating over the entire reduction dimension on Tensor Cores, we divide the reduction into smaller windows and merge their partial sums using FP32 arithmetic. We double-buffer the partial sums in an on-chip tensor buffer to overlap Tensor Core computation with FP32 merging.

**IO-efficient MXFP8 expert computation.** We redesign the MXFP8 expert computation pipeline to minimize redundant data movement and storage. We fuse activation and quantization with grouped GEMMs and gather routed FP8 operands on demand, avoiding intermediate tensor materialization. We further introduce shared FP8 representations that allow weights and activation gradients to be reused across GEMMs with different reduction axes. Finally, through careful management of on-chip accumulator capacity, we fuse activation replay with backward computation, eliminating the intermediate materialization of replayed activations under activation checkpointing.

We evaluate FacetMoE at three levels: individual components, the complete distributed MoE layer, and end-to-end model training. At the component level, FacetMoE outperforms NCCL All-to-Allv, DeepEP v2, and HybridEP at Top-32, reducing pure activation dispatch latency by 16–39%, complete GEMM-ready dispatch latency by 10–38%, and combine latency by 25–67%. Its high-precision router achieves up to 3.38× speedup over CUDA Core FP32, while reducing the numerical errors of router logits and weight gradients by factors of $5.7$ and $2.6$, respectively, in our main configuration. Its MXFP8 expert computation achieves $1.34$–2.07× and $1.22$–1.36× training-step speedups over Transformer Engine and QuACK++, respectively, and reduces backward peak memory by 26–52% compared with QuACK++ across five public-model configurations. At the MoE layer level, integrating the three designs yields a 2.22× speedup over the fastest evaluated baseline in our main configuration. Notably, the speedup over this baseline increases from 1.19× at Top-8 to 2.50× at Top-64, demonstrating the growing benefits of FacetMoE as more experts are activated per token. FacetMoE also achieves the lowest peak allocator memory across all evaluated configurations while maintaining numerical accuracy comparable to existing MXFP8 implementations. For end-to-end evaluation, we train FG-OLMoE from scratch on 8 GPUs and continue pretraining Nemotron 3 Super, a 120B-parameter model, on 64 GPUs, processing 1.05B training tokens per model. Compared with Megatron-Core using BF16 All-to-All, FacetMoE completes training 1.94× and 1.34× faster on FG-OLMoE and Nemotron 3 Super while reducing peak device memory by 66% and 17%, respectively. Compared with MXFP8 HybridEP, FacetMoE completes both training runs 1.38× faster while reducing peak device memory by 54% and 22%, respectively, and achieving comparable validation loss.

## 2. Background and Motivation

A Mixture-of-Experts (MoE) layer replaces the feed-forward network (FFN) in a Transformer block with $E$ experts, activating only $K$ experts per token ([Fedus et al., 2022](#bib.bib9); [Dai et al., 2024](#bib.bib4); [Jiang et al., 2026](#bib.bib14)).

Recent studies have explored fine-grained MoE architectures, which partition the feed-forward capacity into more, narrower experts ([Shi et al., 2026](#bib.bib33)). This gives the router finer control over which parameters are activated for each token. Prior work has shown that, under comparable total and activated parameter budgets, activating more, narrower experts per token can improve language model quality ([Dai et al., 2024](#bib.bib4); [Ludziejewski et al., 2024](#bib.bib18); [Muennighoff et al., 2025](#bib.bib20)).

Formally, let $n$ denote the intermediate dimension of each expert. Increasing the expert granularity by a factor of $m$ transforms the configuration as 

$$
(E,K,n)\longrightarrow(mE,mK,n/m).
$$

 <span>(1)</span> This scaling preserves both the total expert parameter count, proportional to $En$, and the activated expert parameter count per token, proportional to $Kn$.

However, despite its modeling benefits, fine-grained MoE scaling changes the computational characteristics of MoE layers, introducing new challenges in communication, router computation, and expert computation. We examine these three challenges in the following subsections.

### 2.1. Communication

In expert-parallel MoE training, token activations are dispatched to the GPUs hosting their selected experts, and the computed outputs are subsequently returned to their original GPUs ([Zhang et al., 2025](#bib.bib41); [Skiadopoulos et al., 2026](#bib.bib34)). This process is commonly implemented using All-to-Allv, which determines token destinations based on routing decisions. Studies of distributed MoE training identify these token exchanges as a major communication bottleneck ([Liu et al., 2025](#bib.bib17); [Liao et al., 2025](#bib.bib16)). However, as fine-grained MoE activates more experts per token, AllGather becomes a potential alternative.

To compare their communication volumes, consider $T$ tokens of hidden dimension $d$ distributed across $P$ GPUs, with $E/P$ experts per GPU. We focus on the forward token dispatch. All-to-Allv sends each token only once to each remote GPU hosting at least one of its selected experts, whereas AllGather distributes all tokens to every GPU. Assuming uniform routing without replacement, their expected communication volumes are

$$
\begin{aligned}
\mathbb{E}[V_{\mathrm{A2Av}}] &= Td(P-1)\left(1-\frac{\binom{E-E/P}{K}}{\binom{E}{K}}\right), \\
V_{\mathrm{AG}} &= Td(P-1).
\end{aligned}
$$

 <span>(2)</span> Their ratio is therefore 

$$
\frac{\mathbb{E}[V_{\mathrm{A2Av}}]}{V_{\mathrm{AG}}}=1-\frac{\binom{E-E/P}{K}}{\binom{E}{K}}.
$$

 <span>(3)</span>

As fine-grained MoE scaling increases $E$ and $K$ while keeping $P$ fixed, this ratio approaches one, diminishing the communication-volume advantage of All-to-Allv. For example, with $E=512$, $K=32$, and $P=8$, All-to-Allv already transfers 98.8% of the data volume of AllGather. Moreover, All-to-Allv requires routing decisions to determine token destinations, whereas AllGather can initiate communication as soon as token activations are available, potentially overlapping communication with router computation. These observations motivate reconsidering the communication strategy for fine-grained MoE layers.

### 2.2. Router Computation

The router determines which $K$ experts process each token. Given $T$ tokens of hidden dimension $d$, it first computes a logit for each token–expert pair through a linear projection: 

$$
G=XW_{r}:\mathbb{R}^{T\times d}\rightarrow\mathbb{R}^{T\times E},
$$

 <span>(4)</span> where $W_{r}\in\mathbb{R}^{d\times E}$ denotes the router weights. The router then selects the Top-$K$ experts for each token based on these logits. The projection requires approximately $2TdE$ floating-point operations. Under fine-grained MoE scaling, $E$ increases by a factor of $m$, increasing the projection’s computational cost by the same factor.

Compounding this cost, router computation is sensitive to numerical precision. Top-$K$ selection is a discrete decision: when the $K$-th and $(K+1)$-th highest scores are close, as observed in fine-grained MoE models ([Chen et al., 2026](#bib.bib3)), even a small numerical error can change which expert is selected. Using BF16 or TF32 operands instead of full-precision FP32 operands can perturb the router logits, even with FP32 accumulation. Hardware measurements also show that internal reduction precision varies across Tensor Core architectures ([Yu and Liu, 2026](#bib.bib37)). Switch Transformer showed that selectively computing routing operations in FP32 stabilized training in a configuration where BF16 training diverged ([Fedus et al., 2022](#bib.bib9)).

Tensor Cores provide high GEMM throughput with reduced-precision operands such as BF16 and TF32. Conventional router GEMM with full-precision FP32 operands runs on CUDA cores ([TorchTitan contributors, 2026a](#bib.bib35)). Our router benchmarks in Section 4.3 quantify the resulting performance cost.

Existing implementations make different precision–performance trade-offs. DeepSpeed casts both router inputs and weights to FP32 before the projection ([DeepSpeed contributors, 2026](#bib.bib7)). Megatron Core supports BF16 operands with configurable FP32 router outputs ([NVIDIA, 2026b](#bib.bib22)), while TorchTitan’s `HiMidLoLinear` uses BF16 GEMM with FP32 accumulation and FP32 outputs, falling back to FP32 GEMM when required ([TorchTitan contributors, 2026b](#bib.bib36)). However, FP32 accumulation and outputs do not eliminate errors introduced by rounding the operands to lower precision. These limitations motivate accelerating router computation with Tensor Cores while preserving the numerical accuracy needed for routing.

### 2.3. Expert Computation

After token dispatch, each expert processes its assigned tokens through a feed-forward network. Training systems can use grouped GEMMs to batch expert projections with different token counts ([Yuan et al., 2025](#bib.bib39)). To understand the computational characteristics of MoE training, we first summarize the forward and backward operations of an expert.

For an expert $e$ receiving $T_{e}$ tokens, let $X_{\pi,e}\in\mathbb{R}^{T_{e}\times d}$ denote its gathered input activations. The forward computation for a SwiGLU expert ([Shazeer, 2020](#bib.bib32)) consists of

$$
\begin{aligned}
H_{e} &= \text{up-projection}(X_{\pi,e}) = X_{\pi,e}W_{1,e}:\mathbb{R}^{T_{e}\times d}\rightarrow\mathbb{R}^{T_{e}\times 2n}, \\
A_{e} &= \text{SwiGLU}(H_{e}):\mathbb{R}^{T_{e}\times 2n}\rightarrow\mathbb{R}^{T_{e}\times n}, \\
Y_{e} &= \text{down-projection}(A_{e}) = A_{e}W_{2,e}:\mathbb{R}^{T_{e}\times n}\rightarrow\mathbb{R}^{T_{e}\times d}.
\end{aligned}
$$

 <span>(5)</span>

In backward, let $S_{e}$ denote the routing scores and let $dO_{\pi,e}$ denote the gathered upstream gradients. We define $A^{\prime}_{e}=S_{e}\odot A_{e}$, where $\odot$ denotes row-wise scaling. The backward computation consists of

$$
\begin{aligned}
dA^{\prime}_{e} &= \text{down-proj. act. grad.}(dO_{\pi,e}) = dO_{\pi,e}W_{2,e}^{\top}, \\
dA_{e} &= \text{score scaling}(dA^{\prime}_{e}) = S_{e}\odot dA^{\prime}_{e}, \\
dH_{e} &= \text{SwiGLU backward}(H_{e},dA_{e}), \\
dW_{2,e} &= \text{down-proj. weight grad.}(A^{\prime}_{e},dO_{\pi,e}) = (A^{\prime}_{e})^{\top}dO_{\pi,e}, \\
dX_{\pi,e} &= \text{up-proj. input grad.}(dH_{e}) = dH_{e}W_{1,e}^{\top}, \\
dW_{1,e} &= \text{up-proj. weight grad.}(X_{\pi,e},dH_{e}) = X_{\pi,e}^{\top}dH_{e}.
\end{aligned}
$$

 <span>(6)</span>

We use the forward pass to illustrate how expert granularity and numerical precision affect arithmetic intensity. The up and down projections require $4T_{e}nd$ and $2T_{e}nd$ FLOPs, respectively. Let $b$ denote the storage bytes per element for expert weights and intermediate activations, with $b=2$ for BF16 and approximately $b=1$ for FP8. Assuming BF16 expert inputs and outputs, and ignoring the HBM traffic of $H_{e}$ and quantization overhead, the total memory traffic is 

$$
B(b)=4T_{e}d+b(3nd+2T_{e}n).
$$

 <span>(7)</span> Under uniform routing, each expert receives $T_{e}=TK/E$ tokens on average. The arithmetic intensity is therefore 

$$
\mathcal{I}(b)=\frac{6T_{e}nd}{B(b)}=\frac{6}{\frac{4}{n}+b\left(\frac{2}{d}+\frac{3E}{TK}\right)}.
$$

 <span>(8)</span>

Under fine-grained MoE scaling, $E$ and $K$ increase proportionally while $n$ decreases, leaving $T_{e}=TK/E$ unchanged. Consequently, the arithmetic intensity decreases as experts become narrower. Although the total expert FLOPs remain unchanged, the aggregate activation traffic increases, making expert computation increasingly susceptible to HBM bandwidth limitations. The equation also shows that reducing $b$ can improve arithmetic intensity by decreasing memory traffic. This motivates two complementary optimizations: reducing HBM traffic through kernel fusion and tensor reuse, as explored by SonicMoE ([Guo et al., 2026](#bib.bib11)), and using low-precision formats such as FP8 ([Zhao et al., 2025](#bib.bib42); [Cano et al., 2025](#bib.bib2); [Fishman et al., 2025](#bib.bib10)) to reduce operand traffic and accelerate expert GEMMs.

**Limitations of existing MXFP8 expert layers.** However, realizing the benefits of FP8 is not as simple as changing the operand data type. MXFP8 ([Rouhani et al., 2023](#bib.bib31)) requires GEMM operands to be quantized along their reduction axes, introducing two additional sources of overhead.

First, separate kernels incur extra HBM traffic. In the unfused forward pass, SwiGLU writes $A_{e}$ in BF16, which a separate quantization kernel reads and converts to FP8 for the down-projection GEMM. Fusing SwiGLU with quantization eliminates this BF16 write and subsequent read. Similarly, under activation checkpointing ([Yuan et al., 2024](#bib.bib38)), the unfused backward pass writes the replayed $H_{e}$ and the gradient $dA^{\prime}_{e}$ to HBM in BF16. SwiGLU backward reads both back, introducing additional memory traffic.

Second, one-dimensional MXFP8 scaling requires separate FP8 representations when the same operand is used along different reduction axes. The forward and input-gradient GEMMs require weights quantized along different axes. Similarly, $dH_{e}$ must be quantized along features for the input gradient and along expert tokens for the weight gradient. Even with kernel fusion, these incompatible scaling requirements prevent a single FP8 representation from being reused across GEMMs, resulting in redundant quantization and additional memory traffic.

Existing implementations address these overheads only partially. TorchAO ([PyTorch, 2026](#bib.bib28)) performs quantization separately from grouped GEMMs, requiring quantized operands to pass through HBM between kernels. Its one-dimensional MXFP8 implementation also prepares two FP8 copies of each weight for the forward and input-gradient GEMMs, and two copies of $dH_{e}$ for the input- and weight-gradient GEMMs.

Transformer Engine ([NVIDIA, 2026f](#bib.bib26)) fuses the up-projection GEMM with SwiGLU and quantization in forward, and the down-projection activation-gradient GEMM with SwiGLU backward and quantization in backward. However, in the evaluated activation-checkpointing path, the replayed up projection remains separate from SwiGLU backward. It recomputes $H_{e}=X_{\pi,e}W_{1,e}$ and writes it to HBM in BF16, which the subsequent SwiGLU backward kernel reads back. Moreover, although Transformer Engine supports two-dimensional scaling for weights to avoid duplicate FP8 copies, the evaluated fused backward path still uses one-dimensional scaling for $dH_{e}$, producing separate FP8 copies along the feature and expert-token axes.

Our method addresses these remaining overheads by fusing the replayed up projection with SwiGLU backward, in addition to forward and backward kernel fusion. We further apply two-dimensional scaling to both weights and $dH_{e}$, allowing each tensor to use a single FP8 data copy shared across GEMMs with different reduction axes.

## 3. Design

### 3.1. Expert-Parallel Communication

As discussed in §2.1, fine-grained MoE scaling reduces the traffic savings of All-to-Allv because each token is increasingly likely to be routed to experts on every GPU. This observation allows us to replace routing-dependent sparse communication with regular collective operations. We exploit this opportunity to decouple token dispatch from router computation, offload cross-GPU aggregation to the network, and pipeline communication with expert computation.

**AllGather–ReduceScatter communication.** At large $K$, All-to-Allv and AllGather have comparable communication volumes. However, All-to-Allv introduces a sequential dependency between router computation and token dispatch. We therefore adopt AllGather for dispatch and ReduceScatter for combine. Since AllGather does not depend on routing decisions, token dispatch can proceed concurrently with router computation. Once routing completes, we perform a separate AllGather for the Top-$K$ indices and routing scores, after which each GPU processes only the tokens assigned to its local experts. For combine, each GPU computes the weighted sum of its local expert outputs in the global token order established by AllGather, with zeros for tokens not assigned to any local expert. We then use ReduceScatter to sum these partial results across GPUs and return each token’s output to its original GPU.

The backward pass reverses the communication pattern: AllGather distributes the upstream gradients $dO$, while ReduceScatter aggregates the expert input gradients and routing-score gradients.

We further reduce communication volume by exploiting the MXFP8 operand preparation described in §3.3. Since feature-wise MXFP8 quantization operates independently on each token row, it can be performed before AllGather without changing the quantized values. We therefore transmit the FP8 payload together with its scales, rather than transmitting BF16 activations and quantizing them at the receivers. With one byte of scale per 32 FP8 elements, this reduces the activation communication volume to 51.6% of its BF16 counterpart. For the up-projection weight gradient, which requires quantization along the expert-token dimension, we dequantize the received activations and requantize them along that dimension.

**Hardware-assisted collective communication.** On a compatible GPU interconnect fabric, FacetMoE uses hardware multicast for AllGather dispatch and in-network reduction for ReduceScatter combine.

For dispatch, hardware multicast lets a GPU send a single copy of its data for the fabric to replicate across a predefined group of GPUs. The membership of a multicast group is fixed once established. With $P$ GPUs, the routing-dependent destinations in All-to-Allv can form up to $2^{P-1}-1$ distinct nonempty remote destination sets per source GPU. Supporting those sets through hardware multicast would require managing multiple groups and selecting one for each token at runtime. AllGather uses a single group for all tokens, so the fabric handles replication and reduces source-side interconnect traffic and GPU-side overhead.

For combine, every GPU stores its locally aggregated expert outputs in the same global token order. The fabric can therefore reduce corresponding partial results directly during ReduceScatter. The irregular token layouts of All-to-Allv require index-based aggregation on the GPU or data rearrangement before the fabric can reduce them.

**Chunk-pipelined execution.** We further optimize our AllGather–ReduceScatter scheme to reduce memory overhead and improve communication–computation overlap. Gathering the entire sequence requires communication buffers whose sizes grow linearly with the number of tokens. Moreover, performing ReduceScatter only after all expert computations complete limits opportunities for overlapping communication with computation.

To address both issues, we partition tokens into fixed-size chunks and pipeline their communication and computation using two sets of symmetric-memory buffers. While the computation stream processes chunk $c$ using one buffer set, the communication stream performs ReduceScatter for chunk $c-1$ and AllGather for chunk $c+1$ using the other set. Adjacent chunks alternate between the two buffer sets, as illustrated in Figure 1.

<a id="fig-1"></a>![Double-buffered chunk pipeline. While one buffer set serves the expert GEMMs for chunk $c$, the other serves ReduceScatter for chunk $c-1$ and AllGath](https://arxiv.org/html/2612.12992v1/communication-pipeline.svg)

**Figure 1**: Double-buffered chunk pipeline. While one buffer set serves the expert GEMMs for chunk $c$, the other serves ReduceScatter for chunk $c-1$ and AllGather for chunk $c+1$. Bold labels and arrows trace chunk $c$.Two lanes show compute and communication across three consecutive time slots. The compute stream alternates between buffer sets B, A, and B. In each slot, the communication stream uses the other set to combine the previous chunk and dispatch the next chunk. Arrows trace the center chunk from AllGather to expert GEMMs and then ReduceScatter.

Let $L$ denote the maximum number of input tokens per GPU and $C$ the chunk size. Double buffering reduces the memory requirement of the activation communication buffers from $\mathcal{O}(PLd)$ to $\mathcal{O}(PCd)$. With a fixed chunk size, increasing the sequence length only increases the number of pipeline iterations, rather than the size of the activation communication buffers.

### 3.2. Router Computation

We accelerate router computation using Tensor Cores while preserving the numerical accuracy required for routing. Router training involves three GEMMs: one in forward and two in backward.

Recall that $X\in\mathbb{R}^{T\times d}$ denotes the input tokens and $W_{r}\in\mathbb{R}^{E\times d}$ denotes the router weights. The forward projection computes the logits $Z\in\mathbb{R}^{T\times E}$, from which the router selects the Top-$K$ experts and computes their routing scores. During backward, the gradient $dS$ of the routing scores is propagated through the score function to obtain the logit gradient $dZ\in\mathbb{R}^{T\times E}$, treating the discrete expert selections as fixed. The three GEMMs are

$$
\begin{aligned}
Z &= \text{router-projection}(X) = XW_{r}^{\top}, \\
dW_{r} &= \text{weight-gradient}(dZ,X) = dZ^{\top}X, \\
dX_{\mathrm{router}} &= \text{input-gradient}(dZ,W_{r}) = dZW_{r}.
\end{aligned}
$$

 <span>(9)</span> Here, $dW_{r}\in\mathbb{R}^{E\times d}$ is the router weight gradient, and $dX_{\mathrm{router}}\in\mathbb{R}^{T\times d}$ is the router’s contribution to the input gradient.

The input $X$ is stored in BF16, whereas $W_{r}$ and $dZ$ are stored in FP32. Consequently, the forward and weight-gradient GEMMs each have one FP32 operand, while the input-gradient GEMM has two. Directly computing these products in FP32 incurs substantial overhead on CUDA cores. We instead decompose FP32 operands into BF16 components to enable Tensor Core computation, and use windowed accumulation to control numerical errors along the reduction dimension.

<a id="alg-1"></a>**Algorithm 1**: Router forward GEMM with windowed accumulation.

> **Input:** $X$ (BF16), $W_{\mathrm{r}}$ (FP32), window size $w$  
> **Output:** $Z$ (FP32)  
> **foreach** *output tile* $\tau$ **in parallel do**
> > $R \leftarrow 0$; &emsp; <span style="color: gray">// FP32 running sum</span>  
> > $J \leftarrow \lceil d/w \rceil$;  
> > **for** $j \leftarrow 0$ **to** $J - 1$ **do**
> > > $\beta \leftarrow j \bmod 2$;  
> > > <span style="color: gray">// Decompose FP32 weights into three BF16 components</span>  
> > > $(W_{j}^{\mathrm{hi}}, W_{j}^{\mathrm{mid}}, W_{j}^{\mathrm{lo}}) \leftarrow \operatorname{BF16Split}(W_{\mathrm{r},\tau,j})$;  
> > > <span style="color: gray">// Three accumulators in the tensor buffer</span>  
> > > $C_{\beta} \leftarrow \operatorname{AsyncMMA3}(X_{\tau,j}, W_{j}^{\mathrm{hi}}, W_{j}^{\mathrm{mid}}, W_{j}^{\mathrm{lo}})$;  
> > > **if** $j > 0$ **then**
> > > > <span style="color: gray">// Overlap current MMA with previous readback</span>  
> > > > $R \leftarrow R + \operatorname{ReadMerge}(C_{1-\beta})$;
> >
> > <span style="color: gray">// Read and merge the final window</span>  
> > $R \leftarrow R + \operatorname{ReadMerge}(C_{(J-1)\bmod 2})$;  
> > $Z_{\tau} \leftarrow \operatorname{store}(R)$;

<a id="fig-2"></a>![Overview of our MXFP8 expert layer. The figure illustrates the forward and backward dataflows, highlighting fused computation, shared FP8 representati](https://arxiv.org/html/2612.12992v1/workflow.svg)

**Figure 2**: Overview of our MXFP8 expert layer. The figure illustrates the forward and backward dataflows, highlighting fused computation, shared FP8 representations, and fused activation replay.Flow diagram of the forward and the backward pass of the expert layer under a one-line legend: kernels as frames, the tensors between them marked by type.

**Three BF16 values represent one FP32 value exactly.** Intuitively, an FP32 value has 24 significant bits and a BF16 value has 8, so three BF16 values can carry one FP32 value. Following Henry et al. ([Henry et al., 2019](#bib.bib12)), we take the BF16 rounding of an FP32 value $v$ and then the BF16 roundings of two successive residuals,

$$
\begin{aligned}
v^{\mathrm{hi}} &= \operatorname{bf16}(v), \\
v^{\mathrm{mid}} &= \operatorname{bf16}\bigl(v-v^{\mathrm{hi}}\bigr), \\
v^{\mathrm{lo}} &= \operatorname{bf16}\bigl(v-v^{\mathrm{hi}}-v^{\mathrm{mid}}\bigr),
\end{aligned}
$$

 <span>(10)</span> so that, barring underflow, $v=v^{\mathrm{hi}}+v^{\mathrm{mid}}+v^{\mathrm{lo}}$. The decomposition is therefore a mathematically equivalent rewriting of $v$, not an approximation: it loses no bit of precision. We decompose every element of the two FP32 operands, $W_{\mathrm{r}}$ and $dZ$, in this way: $W_{\mathrm{r}}$ before each forward GEMM and $dZ$ before each weight-gradient GEMM in backward. A GEMM with one FP32 operand then becomes the sum of three BF16 GEMMs (BF16$\times$3), 

$$
XW_{\mathrm{r}}^{\top}=X\bigl(W_{\mathrm{r}}^{\mathrm{hi}}\bigr)^{\top}+X\bigl(W_{\mathrm{r}}^{\mathrm{mid}}\bigr)^{\top}+X\bigl(W_{\mathrm{r}}^{\mathrm{lo}}\bigr)^{\top},
$$

 <span>(11)</span> and a GEMM with two FP32 operands becomes the sum of nine (BF16$\times$9).

**The rewriting is exact, but Tensor Core accumulation is not.** Tensor Core accumulation can discard low-order bits through truncation toward zero ([Fasi et al., 2021](#bib.bib8)). To illustrate the resulting error, consider a dot product $s=\sum_{i=1}^{L}p_{i}$, where $p_{i}=a_{i}b_{i}$. Let $\mathcal{T}$ model truncation of the running sum. Starting from $\hat{s}_{0}=0$, the accumulation follows

$$
\begin{aligned}
\hat{s}_{i} &= \mathcal{T}(\hat{s}_{i-1}+p_{i}), \\
\epsilon_{i} &= \hat{s}_{i-1}+p_{i}-\hat{s}_{i}, \\
\epsilon_{\mathrm{full}} &= s-\hat{s}_{L}=\sum_{i=1}^{L}\epsilon_{i}.
\end{aligned}
$$

 <span>(12)</span> For nonnegative products, each $\epsilon_{i}$ is nonnegative, so truncation errors accumulate rather than cancel, biasing the result toward zero. With mixed-sign products, cancellation is possible but not guaranteed.

Whether this error matters depends on how the result is used. The router logits $Z$ feed the discrete Top-$K$ selection, where small errors can change the selected experts. The weight gradient $dW_{\mathrm{r}}$ updates FP32 weights, so accumulation errors can propagate across training steps. Both therefore require additional control of Tensor Core accumulation. In contrast, $dX_{\mathrm{router}}$ is written in BF16, matching the format of $X$. Since BF16 output rounding dominates the measured error for this gradient, we use cuBLAS’s BF16$\times$9 GEMM ([NVIDIA, 2026a](#bib.bib21)).

**Windowed accumulation for the router logits and weight gradient.** To mitigate accumulated truncation errors, we divide the reduction into $J=\lceil L/w\rceil$ windows of at most $w$ elements and merge their partial sums in FP32. Let $s_{j}$ be the exact sum of window $j$, and $\hat{s}_{j}$ its Tensor Core accumulation result, computed using the same truncation model with a fresh accumulator. The windowed result is $\hat{s}_{\mathrm{win}}=\operatorname{fl}_{32}(\sum_{j=1}^{J}\hat{s}_{j})$. Its error can be decomposed as

$$
\begin{aligned}
\epsilon_{\mathrm{win}} &= s-\hat{s}_{\mathrm{win}} \\
&= \sum_{j=1}^{J}(s_{j}-\hat{s}_{j})+\left(\sum_{j=1}^{J}\hat{s}_{j}-\hat{s}_{\mathrm{win}}\right).
\end{aligned}
$$

 <span>(13)</span> The first term captures Tensor Core truncation within each window, while the second captures FP32 rounding during the merging of partial sums.

To quantify these errors, we adopt a simplified relative-error model and apply the standard floating-point accumulation bounds ([Higham, 2002](#bib.bib13)). Let $u_{\mathrm{TC}}$ and $u_{32}$ denote the per-operation relative-error bounds for Tensor Core accumulation and FP32 addition, respectively. The errors of unwindowed and windowed accumulation are bounded by

$$
\begin{aligned}
|\epsilon_{\mathrm{full}}| &\leq \gamma_{L}(u_{\mathrm{TC}})M, \\
|\epsilon_{\mathrm{win}}| &\leq \left[\gamma_{w}(u_{\mathrm{TC}})+(1+\gamma_{w}(u_{\mathrm{TC}}))\gamma_{J-1}(u_{32})\right]M,
\end{aligned}
$$

 <span>(14)</span> where $M=\sum_{i=1}^{L}|p_{i}|$ and $\gamma_{k}(u)=ku/(1-ku)$. Since $u_{32}\ll u_{\mathrm{TC}}$, windowed accumulation replaces a long low-precision reduction of length $L$ with shorter reductions of length at most $w$, at the cost of a much smaller FP32 merging error.

We implement this windowed reduction on Tensor Cores using a dedicated on-chip tensor buffer for partial sums. For $Z$ and $dW_{\mathrm{r}}$, we partition the reduction along the feature and token dimensions, respectively, with $w=128$. Within each window, the three BF16 GEMMs use separate accumulators in the tensor buffer. This prevents the leading component from overwhelming lower-order contributions. Their partial sums are then read into registers and merged into an FP32 running total using round-to-nearest-even addition. After the final window, the completed output tile is written to HBM in FP32.

**Double buffering for windowed accumulation.** Reading partial sums at each window boundary can stall the MMA pipeline. To hide this cost, we alternate between two tensor buffer regions with three accumulators each. While the MMA warp computes the next window, the epilogue warps read the previous window’s partial sums and merge them into the FP32 running total. Readback releases each region for reuse.

Algorithm 1 shows the forward GEMM. The weight-gradient GEMM uses the same schedule. Within each window, AsyncMMA3 accumulates the three BF16 products asynchronously in one buffer region. ReadMerge reads the partial sums and merges them in FP32 with round-to-nearest-even addition.

### 3.3. MXFP8 Expert Computation

As discussed in §2.3, fine-grained MoE reduces the arithmetic intensity of expert computation, making extra memory traffic increasingly costly. Existing MXFP8 implementations incur two additional overheads: intermediate BF16 tensors crossing kernel boundaries and multiple FP8 representations of operands used along different reduction axes. We address them with fused FP8 computation and shared FP8 representations. We further fuse activation replay with the backward computation to avoid materializing the preactivation under activation checkpointing. Figure 2 summarizes the resulting dataflow. Appendix A.1 gives the corresponding unfused workflow and the operands of the six grouped GEMMs. We denote the routing mask by $\pi_{t,e}\in\{0,1\}$, the corresponding routing weights by $S_{t,e}$, and the number of routed token–expert pairs by $N=TK$.

**Fused FP8 computation.** We reduce HBM traffic in MXFP8 expert computation through two complementary techniques. First, we fuse activation and quantization with grouped GEMMs to eliminate intermediate BF16 materialization. Second, we use routing-aware operand preparation to avoid materializing expert-ordered FP8 inputs.

*Kernel fusion.* In forward, the up-projection kernel computes $H_{e}=X_{\pi,e}W_{1,e}$, applies SwiGLU, and quantizes $A_{e}$ in its epilogue. As shown in Algorithm 2, neither $H_{e}$ nor the unquantized $A_{e}$ is materialized in HBM. Similarly, in backward, we fuse the down-projection activation-gradient GEMM with SwiGLU backward and quantization, avoiding the intermediate BF16 materialization of $dA^{\prime}_{e}$.

<a id="alg-2"></a>**Algorithm 2**: Fused MXFP8 expert forward pass.

> **Input:** ${\color{#2369b5}X}$, routing mask $\pi$, scores $S$, and prequantized weights ${\color{#2369b5}\widehat{W}_{1}}$, ${\color{#2369b5}\widehat{W}_{2}}$ with scales  
> **Output:** MoE output ${\color{#2369b5}O}$  
> <span style="color: #2369b5">Blue: HBM-resident</span> &emsp; <span style="color: #148855">Green: tensor buffer and registers</span>  
> $({\color{#2369b5}\widehat{X}},{\color{#2369b5}s_{X}})\leftarrow Q_{\mathrm{feat}}({\color{#2369b5}X})$; &emsp; <span style="color: gray">// token order</span>  
> ${\color{#2369b5}s_{X,\pi}}\leftarrow\operatorname{Gather}({\color{#2369b5}s_{X}},\pi)$; &emsp; <span style="color: gray">// scales only</span>  
> **foreach** *expert* $e$ **in parallel do**
> > ${\color{#148855}\widehat{X}_{e}}\leftarrow\operatorname{GatherOnLoad}({\color{#2369b5}\widehat{X}},\pi_{e})$;  
> > ${\color{#148855}H_{e}}\leftarrow\operatorname{GEMM}({\color{#148855}\widehat{X}_{e}},{\color{#2369b5}\widehat{W}_{1,e}})$;  
> > $({\color{#2369b5}\widehat{A}_{e}},{\color{#2369b5}s_{A,e}})\leftarrow Q_{\mathrm{feat}}(\operatorname{SwiGLU}({\color{#148855}H_{e}}))$;  
> > <span style="color: gray">// Shared kernel keeps</span> ${\color{#148855}H_{e}}$ <span style="color: gray">and BF16</span> ${\color{#148855}A_{e}}$ <span style="color: gray">on-chip</span>  
> > ${\color{#2369b5}Y_{e}}\leftarrow\operatorname{GEMM}({\color{#2369b5}\widehat{A}_{e}},{\color{#2369b5}\widehat{W}_{2,e}})$;
>
> ${\color{#2369b5}O_{t}}\leftarrow\displaystyle\sum_{e:\pi_{t,e}=1}S_{t,e}\,{\color{#2369b5}Y_{e,t}}$;

To illustrate the traffic reduction, materializing a BF16 tensor $V$ between two kernels requires one HBM write and one read, or $2b_{16}|V|$ bytes, where $b_{16}=2$ bytes per element. Since $A$ has $Nn=TKn$ elements, eliminating its intermediate BF16 materialization avoids approximately 

$$
\Delta B_{A}\simeq 2b_{16}TKn
$$

 <span>(15)</span> bytes of HBM traffic relative to an unfused activation–quantization path. This reduces memory movement without changing the expert GEMM FLOPs.

*Routing-aware operand preparation.* Figure 3 illustrates the second technique by comparing two ways to prepare FP8 operands. Explicit gather materializes an expert-ordered FP8 payload in HBM (Figure 3(a)). For feature-reduction GEMMs, we instead quantize $X$ and $dO$ once in their original token order. The grouped GEMMs gather the required FP8 rows according to $\pi$ as they load their operands (Figure 3(b)). Only the much smaller scale tables are rearranged per expert beforehand. This avoids materializing an additional $N\times d$ expert-ordered FP8 payload. In contrast, weight-gradient GEMMs reduce along the routed-token dimension, so their $X_{\pi}$ and $dO_{\pi}$ operands are separately gathered and quantized along that axis.

<a id="fig-3"></a>![Figure 3: FP8 operand preparation for feature-reduction GEMMs](../../imgs/facetmoe/fig3.png)

**Figure 3**: FP8 operand preparation for feature-reduction GEMMs. Both paths read $TK$ routed rows. Gathering on load avoids the additional $TKd$-element FP8 write to HBM.Two stacked subfigures compare explicit FP8 gather and gather on load for three tokens routed to two experts each. The first writes six expert-ordered FP8 rows to HBM. The second keeps three token-order FP8 rows, gathers the scales ahead of time, and fetches the same six routed rows inside the grouped GEMM.

<a id="fig-4"></a>![One $32\times 32$ block of a weight.One block of a weight drawn three times: twice cut into stripes, along either axis, each with its row of 32 scales](https://arxiv.org/html/2612.12992v1/payload.svg)

**Figure 4**: One $32\times 32$ block of a weight.One block of a weight drawn three times: twice cut into stripes, along either axis, each with its row of 32 scales and its own product; once whole, read by both products, with its one scale drawn beside each.

**Shared FP8 representations.** Standard one-dimensional MXFP8 quantizes each GEMM operand along its reduction axis. For the up and down projections, the forward GEMMs use $W_{1,e}$ and $W_{2,e}$, and the corresponding activation-gradient GEMMs use $W_{1,e}^{\top}$ and $W_{2,e}^{\top}$. These GEMMs reduce along different axes of each weight. Similarly, $dH_{e}$ is reduced along the feature dimension in $dH_{e}W_{1,e}^{\top}$ and along the expert-token dimension in $X_{\pi,e}^{\top}dH_{e}$. Each of these operands then needs two FP8 payloads.

We quantize each $32\times 32$ block of $W_{1,e}$, $W_{2,e}$, and $dH_{e}$ with a single power-of-two scale. As Figure 4 shows for a weight block, we store the same scale value in two axis-specific layouts for Tensor Cores. The forward, replay, and activation-gradient GEMMs share one FP8 payload per weight, and the input- and weight-gradient GEMMs share one FP8 payload for $dH_{e}$. For $X_{\pi}$ and $dO_{\pi}$, we retain separate one-dimensional quantization because routing changes which token rows share a scale in the weight-gradient GEMMs.

The memory savings can be quantified from the sizes of the duplicated operands. Across all $E$ experts, $W_{1}$ and $W_{2}$ contain $3Edn$ elements in total, while $dH$ contains $2TKn$ elements. Eliminating the second FP8 copy of each tensor therefore reduces redundant FP8 storage by approximately 

$$
\Delta M_{\mathrm{FP8}}\simeq b_{8}(3Edn+2TKn),
$$

 <span>(16)</span> where $b_{8}=1$ byte per FP8 element and scale metadata is excluded. For example, with $E=512$, $d=2048$, and $n=1280$, eliminating the second FP8 copy of $W_{1}$ alone saves $2.5$ GiB. Besides reducing storage, sharing FP8 payloads avoids redundant quantization and associated HBM traffic. The trade-off is a coarser scaling granularity, whose numerical impact we evaluate in §4.4.3.

<a id="fig-5"></a>![Figure 5: Tensor buffer scheduling in fused activation replay](../../imgs/facetmoe/fig5.png)

**Figure 5**: Tensor buffer scheduling in fused activation replay. The tensor buffer has separate regions for replay and activation-gradient GEMMs. Moving replayed preactivations into registers frees the replay region for reuse. The activation-gradient region stays occupied until the epilogue consumes $dA^{\prime}$, delaying the next activation-gradient GEMM.Five timeline lanes show HBM prefetch, the replay and activation-gradient regions of the tensor buffer, the register epilogue, and HBM stores. Three guides mark the transfer of the first replay tile to registers, the start of the epilogue when the activation gradient is ready, and the release of the activation-gradient region after the epilogue. Downward arrows show both replay tiles moving to registers. The first tile stays in registers until the first epilogue tile uses it. Two thin arrows show the corresponding activation-gradient slices feeding the two epilogue tiles. The second replay overlaps the first epilogue tile, and the next work unit's replay overlaps the second. Its activation-gradient GEMM waits for the epilogue to consume the current gradient. Each epilogue tile writes its quantized outputs to HBM, and the accumulated partial score gradient is stored after the second tile.

**Fused activation replay.** Beyond the preceding two optimizations, we introduce an additional optimization for training with activation checkpointing. Under activation checkpointing, the preactivation $H_{e}$ is not retained from the forward pass but must be recomputed for SwiGLU backward. Existing implementations perform this replay using a separate up-projection GEMM, write the resulting $H_{e}$ to HBM in BF16, and read it back during SwiGLU backward. This introduces additional HBM traffic even when the activation-gradient GEMM and SwiGLU backward are already fused.

We eliminate this intermediate materialization by integrating the replay GEMM into the fused backward kernel. As shown in Algorithm 3, the kernel computes the replayed $H_{e}=X_{\pi,e}W_{1,e}$ alongside $dA^{\prime}_{e}=dO_{\pi,e}W_{2,e}^{\top}$. Both intermediate results remain on-chip and are immediately consumed by SwiGLU backward to produce $dH_{e}$. The kernel also reconstructs $A^{\prime}_{e}=S_{e}\odot A_{e}$ for the down-projection weight gradient and computes the routing-score gradient $dS_{e}$. Before writing to HBM, $dH_{e}$ is quantized using two-dimensional scaling, while $A^{\prime}_{e}$ is quantized along the expert-token dimension. Consequently, neither the replayed $H_{e}$ nor $dA^{\prime}_{e}$ is materialized in HBM. Appendix A.2 describes the work units and fallback.

<a id="alg-3"></a>**Algorithm 3**: MXFP8 backward with fused replay.

> **Input:** Token-ordered FP8 ${\color{#2369b5}\widehat{X}},{\color{#2369b5}\widehat{dO}}$ with scales; ${\color{#2369b5}\widehat{W}_{1}},{\color{#2369b5}\widehat{W}_{2}}$ with 2D scales; routing mask $\pi$ and scores $S$.  
> **Output:** ${\color{#2369b5}\widehat{dH}}$ (one payload, two scale layouts), ${\color{#2369b5}\widehat{A^{\prime}}}$, and ${\color{#2369b5}dS}$.  
> <span style="color: #2369b5">Blue: HBM</span> &emsp; <span style="color: #c15e18">Orange: tensor buffer</span> &emsp; <span style="color: #148855">Green: epilogue registers</span>  
> **foreach** *expert* $e$ *and work unit* $u$ **in parallel do**
> > $\widehat{X}_{e,u}^{(1)}\leftarrow\operatorname{GatherOnLoad}({\color{#2369b5}\widehat{X}},\pi_{e,u})$  
> > ${\color{#c15e18}H_{e,u}^{(1)}}\leftarrow\operatorname{GEMM}(\widehat{X}_{e,u}^{(1)},{\color{#2369b5}\widehat{W}_{1,e}^{(1)}})$ &emsp; <span style="color: gray">// replay tile 1</span>  
> > ${\color{#148855}H_{e,u}^{(1)}}\leftarrow\operatorname{MoveToRegs}({\color{#c15e18}H_{e,u}^{(1)}})$ &emsp; <span style="color: gray">// free replay region</span>  
> > $\widehat{dO}_{e,u}\leftarrow\operatorname{GatherOnLoad}({\color{#2369b5}\widehat{dO}},\pi_{e,u})$  
> > ${\color{#c15e18}dA^{\prime}_{e,u}}\leftarrow\operatorname{GEMM}(\widehat{dO}_{e,u},{\color{#2369b5}\widehat{W}_{2,e}^{\top}})$  
> > <span style="color: gray">// Keep gradient tile until read</span>  
> > $\widehat{X}_{e,u}^{(2)}\leftarrow\operatorname{GatherOnLoad}({\color{#2369b5}\widehat{X}},\pi_{e,u})$  
> > ${\color{#c15e18}H_{e,u}^{(2)}}\leftarrow\operatorname{GEMM}(\widehat{X}_{e,u}^{(2)},{\color{#2369b5}\widehat{W}_{1,e}^{(2)}})$ &emsp; <span style="color: gray">// reuse replay region</span>  
> > ${\color{#148855}\widetilde{dS}_{e,u}}\leftarrow 0$  
> > **for** $h\leftarrow 1$ **to** $2$ **do**
> > > **if** $h=2$ **then**
> > > > ${\color{#148855}H_{e,u}^{(2)}}\leftarrow\operatorname{MoveToRegs}({\color{#c15e18}H_{e,u}^{(2)}})$
> > >
> > > ${\color{#148855}(dA^{\prime}_{e,u})^{(h)}}\leftarrow\operatorname{MoveToRegs}({\color{#c15e18}(dA^{\prime}_{e,u})^{(h)}})$  
> > > ${\color{#148855}dA_{e,u}^{(h)}}\leftarrow S_{e,u}\odot{\color{#148855}(dA^{\prime}_{e,u})^{(h)}}$  
> > > $({\color{#148855}A_{e,u}^{(h)}},{\color{#148855}dH_{e,u}^{(h)}})\leftarrow\operatorname{dSwiGLU}({\color{#148855}H_{e,u}^{(h)}},{\color{#148855}dA_{e,u}^{(h)}})$  
> > > ${\color{#148855}(A^{\prime}_{e,u})^{(h)}}\leftarrow S_{e,u}\odot{\color{#148855}A_{e,u}^{(h)}}$  
> > > ${\color{#148855}\widetilde{dS}_{e,u}}\mathrel{+}=\langle{\color{#148855}(dA^{\prime}_{e,u})^{(h)}},{\color{#148855}A_{e,u}^{(h)}}\rangle$  
> > > $({\color{#2369b5}\widehat{dH}_{e,u}^{(h)}},{\color{#2369b5}s_{dH,e,u}^{(h)}})\leftarrow Q_{32\times 32}({\color{#148855}dH_{e,u}^{(h)}})$ &emsp; <span style="color: gray">// one FP8 payload</span>  
> > > $({\color{#2369b5}(\widehat{A^{\prime}}_{e,u})^{(h)}},{\color{#2369b5}s_{A^{\prime},e,u}^{(h)}})\leftarrow Q_{32\times 1}({\color{#148855}(A^{\prime}_{e,u})^{(h)}})$
> >
> > ${\color{#2369b5}\widetilde{dS}_{e,u}}\leftarrow{\color{#148855}\widetilde{dS}_{e,u}}$
>
> ${\color{#2369b5}dS}\leftarrow\operatorname{ReduceWorkUnits}({\color{#2369b5}\widetilde{dS}})$

Fusing the replay and activation-gradient GEMMs introduces an on-chip storage challenge. A full work unit processes 256 token rows and 256 activation channels. The replayed preactivation $H_{e}$ spans 512 channels across the two SwiGLU branches, while $dA^{\prime}_{e}$ spans 256 channels. Keeping both halves of $H_{e}$ in the tensor buffer at once would leave no room for $dA^{\prime}_{e}$.

To accommodate both GEMMs, we split the replayed preactivation into two 256-column tiles. We compute the first tile and move it to registers, freeing its region in the tensor buffer. We then compute $dA^{\prime}_{e}$ and the second tile of $H_{e}$ in separate buffer regions. The epilogue consumes both replay tiles together with $dA^{\prime}_{e}$ to perform SwiGLU backward without materializing $H_{e}$ in HBM. As illustrated in Figure 5, this arrangement lets the two GEMMs share the tensor buffer. Once $H^{(2)}$ moves to registers, the next work unit can start replay while the current epilogue processes its second tile. The next activation-gradient GEMM must wait until the epilogue consumes the current $dA^{\prime}_{e}$ and releases its buffer region.

The memory benefit follows directly from the size of the preactivation. Across all experts, $H$ contains $2TKn$ elements. Avoiding its BF16 materialization eliminates a temporary tensor of size 

$$
M_{H}=2b_{16}TKn,
$$

 <span>(17)</span> and removes one HBM write and one read, saving approximately 

$$
\Delta B_{\mathrm{replay}}\simeq 2M_{H}=4b_{16}TKn.
$$

 <span>(18)</span> For $T=32768$, $K=32$, and $n=1280$, this corresponds to a $5$ GiB preactivation tensor and approximately $10$ GiB of avoided HBM traffic per replay. The fused kernel performs the same replay GEMM computation, but eliminates the intermediate HBM transfer.

## 4. Evaluation

### 4.1. Experimental Setup

We evaluate FacetMoE at three levels: individual components, the complete distributed MoE layer, and end-to-end model training. Unless otherwise specified, distributed experiments run on a single eight-GPU node with a switch-based interconnect. The isolated MXFP8 expert computation experiments use one GPU of the same type.

**Component-level evaluation.** We evaluate the three designs of FacetMoE independently:

- **Expert-parallel communication.** We compare FacetMoE with NCCL All-to-Allv, DeepEP v2, and HybridEP across different Top-$K$ values in terms of communication volume, GEMM-ready dispatch latency, and combine latency. - **Router computation.** We compare our router implementation with CUDA Core FP32, Tensor Core TF32 and BF16, and chained BF16$\times$3 computation in terms of latency and numerical accuracy. We vary the number of tokens and experts for the latency comparison, and evaluate numerical accuracy at fixed router dimensions. We also evaluate the effectiveness of windowed accumulation and double buffering. - **MXFP8 expert computation.** We compare our MXFP8 expert layer with four baselines: Megatron-Core (Transformer Engine), PyTorch (TorchAO), DeepGEMM++, and QuACK++. The first two are existing MXFP8 expert implementations, while the latter two combine their respective GEMM kernels with separate operators for the remaining expert computations. We evaluate computational performance and peak memory consumption across different token counts, Top-$K$ values, and model configurations. We evaluate numerical accuracy at a fixed workload configuration.

**MoE layer-level evaluation.** We integrate the three designs into a complete distributed MoE layer and compare FacetMoE against six baseline configurations: Megatron-Core with All-to-All, AllGather, DeepEP v2, and HybridEP, TorchTitan with TorchAO, and Dist-MoE with the TorchTitan router. All systems use MXFP8 for routed expert GEMMs. We evaluate forward and backward latency and peak memory consumption across token counts, Top-$K$ values, and model configurations. We evaluate numerical accuracy at a fixed workload configuration. The experiments use eight GPUs with $\mathrm{EP}=8$ and $\mathrm{TP}=1$.

**End-to-end training evaluation.** We integrate FacetMoE into Megatron-Core and evaluate 1.05B-token training on FineWeb-Edu at two scales: from-scratch pretraining of FG-OLMoE on an eight-GPU node and continued pretraining of Nemotron 3 Super (120B-A12B) across 64 GPUs on eight eight-GPU nodes. We compare cumulative training-step time, peak device memory, and validation loss against BF16 All-to-All and MXFP8 HybridEP, with additional dispatcher and microbatch sweeps reported in Appendix C.5.

**Workloads.** Our main router, expert computation, and distributed MoE layer configuration uses 512 experts, Top-32 routing, a hidden dimension of 2,048, and 32,768 input tokens per GPU. The expert intermediate dimension is 1,280 where applicable. We additionally evaluate expert dimensions derived from public MoE models to examine the generality of FacetMoE across different architectures.

Detailed baseline implementations, workload configurations, measurement methodologies, and training hyperparameters are provided in Appendix B.

### 4.2. Expert-Parallel Communication

Figure 6 compares FacetMoE with NCCL All-to-Allv, DeepEP v2, and HybridEP across different Top-$K$ values.

<a id="fig-6"></a>![**Figure 6**: Expert-parallel communication across Top-$K$. All three sparse baselines deduplicate activations per destination GPU and share the lower payload curve in (6(a)). Dispatch measures the complete critical path from local activations ready to the first expert GEMM, and combine ends at the reduced output. DeepEP v2 supports $K\leq 32$.Three line plots across Top-K from 2 to 64 comparing NCCL All-to-Allv, DeepEP v2, HybridEP, and FacetMoE in logical communication payload, complete GEMM-ready dispatch latency, and combine latency.](../../imgs/facetmoe/fig6.png)

**Communication volume.** As shown in Figure 6(6(a)), the remote activation payload of destination-deduplicated sparse dispatch increases from 26.2 MiB/GPU at $K=2$ to 110.6 MiB/GPU at $K=32$, approaching the 112 MiB/GPU of FacetMoE. These results confirm our analysis in §2.1: the communication-volume advantage of sparse dispatch diminishes as more experts are activated per token.

**Dispatch performance.** Figure 6(6(b)) compares complete GEMM-ready dispatch latency, measured from local activations ready through router execution, metadata exchange, and expert-grouping preparation to the start of the first expert GEMM. At small Top-$K$ ($K\leq 8$), GPU-resident sparse schemes outperform FacetMoE—taking 324–446 $\mu$s for HybridEP and 477–501 $\mu$s for DeepEP v2 versus 509–520 $\mu$s for FacetMoE—while avoiding the host split-synchronization overhead of NCCL All-to-Allv (796–821 $\mu$s). As Top-$K$ grows, however, sparse dispatchers must wait for routing to complete before transferring nearly dense activation payloads and constructing routed expert layouts, whereas FacetMoE overlaps activation AllGather with router computation (§3.1) and reads rows directly from the dense buffer in grouped expert GEMMs (§3.3). FacetMoE overtakes DeepEP v2 at $K=16$ (524 vs. 541 $\mu$s) and outperforms all baselines at $K=32$, taking 532 $\mu$s compared with 588 $\mu$s for DeepEP v2, 590 $\mu$s for sync-free HybridEP (626 $\mu$s with dynamic token-count readback), and 858 $\mu$s for NCCL All-to-Allv. At $K=64$, where all paths switch from the fused router post-processing kernel ($K\leq 32$) to the default CUDA Top-$K$ path and DeepEP v2 is unsupported, FacetMoE reaches 799 $\mu$s, outperforming HybridEP (945 $\mu$s) and NCCL All-to-Allv (1,131 $\mu$s) by 15% and 29%, respectively. For isolated activation transport without router execution at $K=32$, FacetMoE takes 208 $\mu$s, reducing dispatch transport latency by 16%, 30%, and 39% compared with NCCL All-to-Allv (247 $\mu$s), DeepEP v2 (296 $\mu$s), and HybridEP (341 $\mu$s), respectively.

**Combine performance.** Figure 6(6(c)) compares combine latency across Top-$K$. All three sparse baselines are faster at $K=2$ (96, 106, and 173 $\mu$s vs. 198 $\mu$s for FacetMoE), but their latencies grow with Top-$K$ and cross above FacetMoE between $K=2$ and $K=4$ for HybridEP, between $K=4$ and $K=8$ for NCCL All-to-Allv, and above $K=8$ for DeepEP v2. By performing in-network reduction over globally aligned buffers (§3.1), FacetMoE keeps combine latency nearly constant at 196–200 $\mu$s across all Top-$K$. At $K=32$, FacetMoE (198 $\mu$s) reduces combine latency by 25%, 28%, and 67% compared with DeepEP v2 (263 $\mu$s), NCCL All-to-Allv (275 $\mu$s), and HybridEP (599 $\mu$s), respectively.

### 4.3. Router Computation

#### 4.3.1. Performance Comparison

**Overall performance.** Table 1 compares the performance of the five router implementations at our main configuration. FacetMoE reduces the overall router latency from 3.365 ms to 1.045 ms, achieving a 3.22× speedup over CUDA Core FP32. Although directly using TF32 or BF16 Tensor Core computation achieves lower latency, both introduce substantially larger numerical errors, as discussed in §4.3.2. FacetMoE instead exploits Tensor Cores while preserving the numerical accuracy required by router computation.

<a id="table-1"></a>**Table 1**: Router latency at the main configuration (in $\mu$s). The first three columns time each projection independently. The last column directly times one router forward and backward pass.

| Method | $Z$ | $dW_{\mathrm{r}}$ | $dX_{\mathrm{router}}$ | Router |
| --- | --- | --- | --- | --- |
| CUDA Core FP32 | 1,064 | 1,022 | 1,113 | 3,365 |
| TF32 Tensor Core | 264 | 279 | 158 | 689 |
| BF16 Tensor Core | 56 | 64 | 65 | 322 |
| Chained BF16$\times$3 | 229 | 400 | 449 | 1,206 |
| Ours ($w=128$) | 156 | 308 | 449 | 1,045 |

**Performance breakdown.** Table 1 further breaks down the latency of the three router GEMMs. Compared with CUDA Core FP32, FacetMoE achieves 6.83×, 3.32×, and 2.48× speedups for $Z$, $dW_{r}$, and $dX_{\mathrm{router}}$, respectively. For $Z$ and $dW_{r}$, our BF16$\times$3 kernels also outperform the chained cuBLAS implementation, reducing their latencies from 229 to 156 $\mu$s and from 400 to 308 $\mu$s, respectively. This is because our kernels integrate operand decomposition, Tensor Core computation, and partial-sum merging rather than executing three separate GEMMs. For $dX_{\mathrm{router}}$, both implementations use the same cuBLAS BF16$\times$9 GEMM. In eager execution, which also includes host-side kernel launch overhead, FacetMoE achieves a 2.05× overall speedup over CUDA Core FP32.

<a id="fig-7"></a>![**Figure 7**: Router forward and backward latency as expert count or tokens per GPU varies. At $E=64$ (asterisk) we pad the FP32 baseline to 128 experts and include padding and slicing in its time. Both methods use the production fallback for score processing at this shape.Two line plots compare CUDA Core FP32 and our router. Our router has lower latency at every expert count and token count tested.](../../imgs/facetmoe/fig7.png)

**Varying expert counts.** Figure 7 (left) compares router latency as the number of experts increases from 64 to 1,024 (see §2.2). FacetMoE consistently outperforms CUDA Core FP32 across all evaluated expert counts, achieving a speedup of 3.38× at $E=1{,}024$. These results demonstrate the effectiveness of our router design for fine-grained MoE architectures with large numbers of experts.

**Varying token counts.** Figure 7 (right) evaluates different token counts from 4,096 to 65,536 while fixing the number of experts at 512. FacetMoE consistently reduces router latency across all evaluated token counts. Overall, across the nine configurations in Figure 7, FacetMoE achieves $1.90$–3.38× speedups over CUDA Core FP32.

#### 4.3.2. Numerical Accuracy

We compare the numerical accuracy of different router implementations against FP64 reference computations.

<a id="table-2"></a>**Table 2**: Projection error in parts per million (ppm) and expert selection disagreements at $T=32{,}768$, $d=2{,}048$, $E=512$. Counts pool 66,060,288 selected slots across eight seeds, $K\in\{2,4,8,16,32,64\}$, and zero or Gaussian selection bias.

| Method | $Z$ (ppm) | $dW_{\mathrm{r}}$ (ppm) | Slot mismatches |
| --- | --- | --- | --- |
| CUDA Core FP32 | 0.809 | 0.812 | 79 |
| TF32 Tensor Core | 207 | 221 | 14,271 |
| BF16 Tensor Core | 1,660 | 1,660 | 112,456 |
| Chained BF16$\times$3 | 2.10 | 9.11 | 73 |
| Ours ($w=128$) | 0.142 | 0.312 | 14 |

**Router logits and expert selection.** As shown in Table 2, directly using TF32 and BF16 Tensor Core computation introduces relative errors of 207 and 1,660 ppm in the router logits, respectively. Although BF16 decomposition substantially reduces operand rounding errors, the chained BF16$\times$3 implementation still exhibits a relative error of 2.10 ppm due to Tensor Core accumulation. FacetMoE further reduces this error to 0.142 ppm, which is 5.7× lower than that of CUDA Core FP32.

The improved numerical accuracy also translates into more accurate expert selection. Across approximately 66 million selected expert slots, TF32 and BF16 Tensor Core computation result in 14,271 and 112,456 mismatches against the FP64 reference, respectively. CUDA Core FP32 and chained BF16$\times$3 reduce these numbers to 79 and 73, while FacetMoE further reduces the number of mismatches to only 14. For comparison, rounding the FP64 reference logits to FP32 before applying the production scoring path results in 17 mismatches.

**Router weight gradient.** As shown in Table 2, the chained BF16$\times$3 implementation has a relative error of 9.11 ppm for $dW_{r}$, substantially higher than the 0.812 ppm error of CUDA Core FP32. This demonstrates that decomposing FP32 operands into BF16 components alone is insufficient to address the accumulation errors of Tensor Cores, particularly for long reduction dimensions. By introducing windowed accumulation, FacetMoE reduces the relative error to 0.312 ppm, which is 2.6× lower than that of CUDA Core FP32.

**Router input gradient.** Unlike the router logits and weight gradient, $dX_{\mathrm{router}}$ is ultimately stored in BF16. After BF16 writeback, FacetMoE and CUDA Core FP32 both achieve a relative error of approximately $1.659\times 10^{-3}$. Their outputs match the BF16-rounded FP64 reference in 99.990% and 99.970% of entries, respectively. These results support our design choice of directly using cuBLAS BF16$\times$9 for the router input gradient without additional windowed accumulation.

#### 4.3.3. Ablation Study

We evaluate windowed accumulation and double buffering from §3.2.

<a id="fig-8"></a>![**Figure 8**: Window length trades accumulation error against kernel time. Both GEMMs alternate between two tensor buffer regions. Kernel time is relative to a full window for the same projection.Two plots show normalized kernel time and relative error. The shortest window incurs the largest latency overhead, while a full window produces the largest weight-gradient error.](../../imgs/facetmoe/fig8.png)

**Effect of windowed accumulation.** With full-window accumulation, the signed error projections of $Z$ and $dW_{r}$ are $-1.82$ and $-32.68$ ppm, respectively, indicating more pronounced accumulation errors for longer reduction dimensions. With $w=128$, both are reduced in magnitude to 0.095 ppm.

Figure 8 further illustrates the trade-off between numerical accuracy and kernel latency under different accumulation window sizes. Compared with full-window accumulation, setting $w=128$ reduces the relative error from 2.10 to 0.142 ppm for $Z$, and from 37.72 to 0.312 ppm for $dW_{r}$. The improvement is particularly pronounced for $dW_{r}$, whose reduction dimension is much longer.

However, smaller windows require more frequent partial-sum readbacks and FP32 merging, increasing kernel latency. Although $Z$ achieves its lowest measured error at $w=64$ and $dW_{r}$ at $w=256$, we use $w=128$ for both GEMMs as it provides a favorable trade-off between numerical accuracy and computational efficiency.

**Effect of double buffering.** Compared with full-window accumulation, windowed accumulation with a single buffer increases kernel latency by 19.7% for $Z$ and 20.7% for $dW_{r}$. Double buffering reduces these overheads to only 2.2% and 1.6%, respectively, while producing bitwise-identical outputs. Kernel traces confirm that double buffering allows Tensor Core computation of the next window to overlap with partial-sum readback from the previous window.

Together, these results demonstrate that windowed accumulation substantially improves numerical accuracy, while double buffering enables these improvements with negligible performance overhead.

### 4.4. MXFP8 Expert Computation

<a id="fig-9"></a>![Speed and peak memory of the forward and of the backward call. Speed is in TFLOPS, $6\,TKdn$ and $12\,TKdn$ over the call’s time; the memory axes are ](../../imgs/facetmoe/fig9.png)

**Figure 9**: Speed and peak memory of the forward and of the backward call. Speed is in TFLOPS, $6\,TKdn$ and $12\,TKdn$ over the call’s time; the memory axes are broken. (a, b) The main shape at six token counts. (c, d) The main shape and the expert shapes of five public models at 32,768 tokens (their sizes: Table 12). PyTorch (TorchAO) supports only online weight quantization, so its calls include it and its memory bars include its BF16 weights.Four pairs of bar charts, each with a panel for the forward call beside one for the backward call: TFLOPS per system at six token counts; peak memory per system at six token counts; TFLOPS per system at six expert shapes; peak memory per system at the six shapes.

#### 4.4.1. Performance Comparison

**Overall performance.** Table 3 summarizes the overall speedups of FacetMoE across different workloads. For a complete expert-layer training step, including forward, backward, and weight quantization, FacetMoE achieves $1.34$–2.07× speedups over Transformer Engine, $1.68$–2.38× over TorchAO, $1.33$–1.61× over DeepGEMM++, and $1.22$–1.36× over QuACK++.

<a id="table-3"></a>**Table 3**: Our lead over each system, the system’s time divided by ours: its range across the cells the system runs; for the whole step also at the main shape with 32,768 tokens. PyTorch (TorchAO) supports only online weight quantization, so its calls include it.

| | Calls | | Whole step | |
| --- | --- | --- | --- | --- |
| System | forward | backward | range | main |
| Megatron-Core (TE) | 1.17 to 3.05 | 1.33 to 2.06 | 1.34 to 2.07 | 1.51 |
| PyTorch (TorchAO) | 1.98 to 4.08 | 1.98 to 3.45 | 1.68 to 2.38 | 2.19 |
| DeepGEMM++ | 1.16 to 1.45 | 1.26 to 1.49 | 1.33 to 1.61 | 1.49 |
| QuACK++ | 1.13 to 1.32 | 1.14 to 1.33 | 1.22 to 1.36 | 1.34 |

**Varying token counts.** Figure 9(9(a)) compares forward and backward throughput across different token counts. FacetMoE consistently outperforms all baselines, achieving up to 2,157 TFLOPS in forward and 1,625 TFLOPS in backward, with $1.22$–1.32× speedups over QuACK++.

**Varying Top-$K$.** Table 4 (left) compares expert computation performance across different Top-$K$ values. As $K$ increases from 8 to 32, the forward throughput of FacetMoE increases from 1,786 to 2,157 TFLOPS, and its backward throughput increases from 1,279 to 1,625 TFLOPS. Compared with QuACK++, its speedups increase from 1.27× to 1.31× in forward and from 1.28× to 1.32× in backward. These results are consistent with our design in §3.3: as the number of routed token–expert pairs ($TK$) increases, avoiding redundant operand materialization and intermediate HBM accesses becomes increasingly beneficial.

<a id="table-4"></a>**Table 4**: The main shape with fewer experts per token at 32,768 tokens, forward / backward. Left: speed in TFLOPS, measured as the bars of Figure 9(9(a)). Right: peaks in GiB, at the main $K$ the bars of Figure 9(9(b)). PyTorch (TorchAO) supports only online weight quantization, so its speed includes it and its peaks include its BF16 weights.

| Speed (TFLOPS) | $K=8$ | $K=16$ | $K=32$ |
| --- | --- | --- | --- |
| Ours | 1,786 / 1,279 | 1,984 / 1,499 | 2,157 / 1,625 |
| Megatron-Core (TE) | 818 / 749 | 1,164 / 956 | 1,450 / 1,074 |
| PyTorch (TorchAO) | 585 / 431 | 767 / 573 | 926 / 657 |
| DeepGEMM++ | 1,321 / 875 | 1,481 / 1,007 | 1,583 / 1,103 |
| QuACK++ | 1,406 / 996 | 1,529 / 1,149 | 1,642 / 1,232 |

**Varying model configurations.** Figure 9(9(c)) evaluates expert configurations derived from five public MoE models, including conventional MoE and LatentMoE architectures. Despite variations in expert count, Top-$K$, hidden dimension, and expert intermediate dimension, FacetMoE consistently outperforms the fastest competing MXFP8 implementation by $1.13$–1.33×.

**Performance breakdown.** Figure 10 breaks down execution time into GEMM kernels and other operations. Although our GEMM kernels incorporate additional operations, including row gathering, activation, quantization, and activation replay, FacetMoE substantially reduces the time spent outside GEMM kernels. These results demonstrate the benefit of optimizing the entire expert computation pipeline rather than GEMM throughput alone.

<a id="fig-10"></a>![Where the time of a call goes at 32,768 tokens. Our GEMM kernels hold the steps fused into them.Stacked bars of the time of the forward and of the bac](https://arxiv.org/html/2612.12992v1/where_column.svg)

**Figure 10**: Where the time of a call goes at 32,768 tokens. Our GEMM kernels hold the steps fused into them.Stacked bars of the time of the forward and of the backward call for six expert shapes, split into GEMM kernels and everything else, for ours and two compositions.

#### 4.4.2. Memory Efficiency

We compare peak allocated GPU memory during the forward and backward passes. The measurements exclude weight gradients and, for implementations with prequantized weights, BF16 master weights. All evaluated implementations reach their overall peak memory consumption during backward, where FacetMoE consistently achieves the lowest peak.

**Varying token counts.** Figure 9(9(b)) compares peak memory consumption across different token counts. Within a single chunk ($T\leq 32{,}768$), FacetMoE reduces peak memory by 5–18% in forward and 39–42% in backward compared with QuACK++. These savings primarily come from eliminating intermediate BF16 tensors and redundant FP8 payloads.

Beyond a single chunk, chunked execution further limits the size of temporary tensors. As the token count triples from 32,768 to 98,304, the backward peak memory of FacetMoE increases by only 9.3%, from 11.18 to 12.22 GiB. Disabling chunking increases the backward peak to 25.56 GiB at 98,304 tokens (Appendix C.3).

**Varying Top-$K$.** Table 4 (right) compares peak memory consumption across different Top-$K$ values. As $K$ increases from 8 to 32, the backward peak memory of QuACK++ increases from 9.95 to 19.35 GiB, whereas that of FacetMoE increases from 6.17 to 11.18 GiB. Consequently, the absolute memory savings of FacetMoE increase from 3.78 to 8.17 GiB. This is because the sizes of routed operands and intermediate activations grow linearly with $TK$. By avoiding explicit FP8 gathering for feature-reduction GEMMs, sharing FP8 representations, and eliminating the materialization of replayed activations, FacetMoE limits memory growth as more experts are activated per token.

**Varying model configurations.** Figure 9(9(d)) demonstrates that our memory savings generalize across different model configurations. Compared with QuACK++, FacetMoE reduces backward peak memory by 26–52%. At two of the five public-model configurations, its forward peak memory is $1.00$–1.01× that of QuACK++ (Table 14). The memory savings are particularly pronounced in backward, where fused activation replay eliminates the materialization of preactivations and shared FP8 representations avoid duplicate storage of activation gradients.

#### 4.4.3. Numerical Accuracy

Our shared FP8 representations use $32\times 32$ scaling blocks instead of the one-dimensional scaling used by standard MXFP8. We evaluate the numerical impact of this coarser scaling granularity against FP32 reference computation.

<a id="table-5"></a>**Table 5**: Relative $L_{1}$ error against FP32 at the main shape with 32,768 tokens, the first of five draws: ours beside four implementations of standard MXFP8 (smallest and largest).

| | Gaussian inputs | | Stress inputs | |
| --- | --- | --- | --- | --- |
| Output | ours | standard | ours | standard |
| $O$ | 0.066 | 0.066 | 0.053 | 0.055–0.059 |
| $dX$ | 0.068 | 0.068 | 0.050 | 0.049 |
| $dW_{\mathrm{gate}}$ | 0.069 | 0.069 | 0.075 | 0.062 |
| $dW_{\mathrm{up}}$ | 0.066 | 0.066 | 0.048 | 0.047 |
| $dW_{2}$ | 0.066 | 0.066 | 0.062 | 0.059–0.060 |

**Gaussian inputs.** As shown in Table 5, FacetMoE achieves essentially the same numerical accuracy as standard MXFP8, with relative $L_{1}$ errors ranging from 0.066 to 0.069 across the five evaluated output and gradient tensors. Across five random draws, its errors remain within 0.2% of those of QuACK++.

**Stress inputs.** Under inputs with large magnitude variations and outliers, four of the five evaluated tensors exhibit $0.88$–1.05× the errors of standard MXFP8 (QuACK++), while $dW_{\mathrm{gate}}$ exhibits $1.21$–1.35× the error. The degradation is more pronounced in individual rows of small magnitude.

**Impact of coarser scaling.** Restoring standard one-dimensional weight scaling while retaining two-dimensional scaling for $dH_{e}$ reduces the error of $dW_{\mathrm{gate}}$ to the level of standard MXFP8. This indicates that coarser weight scaling is the primary source of its additional error.

These results demonstrate that shared FP8 representations preserve numerical accuracy on Gaussian inputs, although coarser scaling can increase gradient errors under extreme magnitude variations. Additional numerical accuracy results are provided in Appendix C.4.

### 4.5. MoE Layer Evaluation

We next evaluate the benefits of integrating routing-decoupled communication, high-precision router computation, and MXFP8 expert computation into a complete distributed MoE layer.

#### 4.5.1. Performance Comparison

**Overall performance.** Table 6 compares the forward and backward latency of different distributed MoE implementations at our main configuration. FacetMoE achieves 2.49× and 2.09× speedups in forward and backward, respectively, over Dist-MoE, the fastest baseline. Overall, FacetMoE reduces the combined forward and backward latency from 88.80 to 40.04 ms, achieving a 2.22× speedup.

<a id="table-6"></a>**Table 6**: Full routed MoE layer measurements at 32,768 tokens per GPU with activation checkpointing. Memory peaks use the PyTorch allocator.

| | Latency (ms) | | Peak memory (GiB) | |
| --- | --- | --- | --- | --- |
| System | Fwd | Bwd | Fwd | Bwd |
| Megatron-Core (A2A) | 54.55 | 162.86 | 34.17 | 45.45 |
| Megatron-Core (AG) | 42.72 | 137.54 | 27.58 | 38.82 |
| Megatron-Core (DeepEP v2) | 41.53 | 135.87 | 27.35 | 38.65 |
| Megatron-Core (HybridEP) | 35.45 | 93.79 | 19.52 | 35.58 |
| TorchTitan (TorchAO) | 71.94 | 193.32 | 33.06 | 47.84 |
| Dist-MoE + TorchTitan router | 30.82 | 57.99 | 40.93 | 41.71 |
| FacetMoE (ours) | **12.35** | **27.69** | **4.51** | **7.24** |

<a id="fig-11"></a>![Full routed-layer latency across token counts, Top-$K$ values, and model configurations. Forward is shown above backward. The model sweep uses 32,768 ](https://arxiv.org/html/2612.12992v1/moe_layer_performance.svg)

**Figure 11**: Full routed-layer latency across token counts, Top-$K$ values, and model configurations. Forward is shown above backward. The model sweep uses 32,768 tokens per GPU, and DeepSeek-V4 denotes the Flash shape. The token axis uses $1\mathrm{k}=1024$. A cross marks the unsupported DeepEP v2 point at $K=64$.Grouped bars for seven MXFP8 MoE implementations in a two-by-three grid. Columns vary tokens, selected experts per token, and model shape. Rows show forward and backward latency.

**Varying token counts.** Figure 11 (left) compares different token counts from 4,096 to 65,536 per GPU. FacetMoE consistently achieves the lowest forward and backward latency across all evaluated token counts. Its combined speedup over Dist-MoE increases from 1.36× at 4,096 tokens to 2.33× at 65,536 tokens per GPU.

**Varying Top-$K$.** Figure 11 (middle) compares different Top-$K$ values. The combined speedup of FacetMoE over Dist-MoE increases from 1.19× at $K=8$ to 2.50× at $K=64$. These results demonstrate the increasing benefits of FacetMoE as more experts are activated per token, where the advantages of sparse communication diminish and the overhead of routed operand materialization increases. The evaluated DeepEP v2 implementation does not support $K=64$.

**Varying model configurations.** Figure 11 (right) evaluates expert configurations derived from GLM-5.2, Qwen3.5-397B-A17B, DeepSeek-V4-Flash, and Kimi K3. FacetMoE achieves the lowest combined latency on three of the four evaluated model configurations. On the DeepSeek-V4-Flash configuration, FacetMoE and Dist-MoE achieve comparable performance, with combined latencies of 35.13 and 34.34 ms, respectively.

#### 4.5.2. Memory Efficiency

**Overall memory consumption.** Table 6 also compares peak memory allocated through the PyTorch allocator. At our main configuration, FacetMoE reaches only 4.51 GiB in forward and 7.24 GiB in backward. Its runtime separately reports 2.61 GiB of symmetric communication buffers on rank zero. These allocator peaks should therefore be distinguished from device-level peak memory.

<a id="fig-12"></a>![Forward and backward allocator peaks in the sweeps of Figure 11. A cross marks the unsupported DeepEP v2 point at $K=64$.Grouped bars for seven MXFP8 ](https://arxiv.org/html/2612.12992v1/moe_layer_memory.svg)

**Figure 12**: Forward and backward allocator peaks in the sweeps of Figure 11. A cross marks the unsupported DeepEP v2 point at $K=64$.Grouped bars for seven MXFP8 MoE implementations. Columns vary tokens, Top-K, and model shape. The top row shows forward peak allocation and the bottom row shows backward peak allocation.

**Varying token counts.** Figure 12 (left) shows that FacetMoE achieves the lowest forward and backward allocator peaks across all evaluated token counts. As the number of tokens per GPU increases from 4,096 to 65,536, its backward peak increases from 2.99 to 12.10 GiB. Across the token sweep, the smallest baseline backward peaks are $2.20$–5.67× those of FacetMoE.

**Varying Top-$K$.** Figure 12 (middle) compares peak memory consumption across different Top-$K$ values. As $K$ increases from 8 to 64, the forward peak of FacetMoE increases from 2.48 to 7.21 GiB, while its backward peak increases from 4.68 to 10.63 GiB. At $K=64$, the smallest available baseline forward and backward peaks are 5.03× and 6.36× those of FacetMoE, respectively.

**Varying model configurations.** Figure 12 (right) shows that FacetMoE achieves the lowest forward and backward allocator peaks across all four public-model configurations. The smallest baseline peaks across these configurations are $2.39$–2.50× those of FacetMoE in forward and $1.80$–2.22× in backward.

These memory savings are consistent with our designs that reduce communication buffer sizes, avoid redundant FP8 representations, and eliminate intermediate tensor materialization.

#### 4.5.3. Numerical Accuracy

**Routing accuracy.** All seven evaluated systems select the same Top-$K$ expert sets as their respective FP32 references on both Gaussian and stress inputs, with zero mismatches among 65,536 selections per system and input distribution.

<a id="table-7"></a>**Table 7**: Relative $L_{2}$ errors (%) against FP32 for the routed MoE layer output and gradients. Bold indicates the lowest error in each column.

| | Gaussian inputs | | | | | Stress inputs | | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| System | $O$ | $dX$ | $dW_{\mathrm{r}}$ | $dW_{1}$ | $dW_{2}$ | $O$ | $dX$ | $dW_{\mathrm{r}}$ | $dW_{1}$ | $dW_{2}$ |
| Megatron-Core (A2A) | 6.6320 | 6.7842 | 6.6061 | 6.7554 | 6.6035 | 6.7171 | 6.9797 | 6.7029 | 7.0154 | 6.6838 |
| Megatron-Core (AG) | 6.6041 | 6.7647 | 6.6061 | 6.7554 | 6.6035 | 6.6899 | 6.9609 | 6.7029 | 7.0154 | 6.6838 |
| Megatron-Core (DeepEP v2) | 6.6041 | 6.7570 | 6.6061 | 6.7554 | 6.6035 | 6.6897 | 6.9531 | 6.7029 | 7.0154 | 6.6838 |
| Megatron-Core (HybridEP) | 6.6001 | 6.7532 | 6.6061 | 6.7554 | 6.6035 | 6.6858 | 6.9493 | 6.7029 | 7.0154 | 6.6838 |
| TorchTitan (TorchAO) | 6.6352 | 6.7840 | 6.6044 | 6.7554 | 6.6046 | 6.7180 | 6.9868 | 6.6857 | 7.0191 | 6.6819 |
| Dist-MoE + TorchTitan router | **6.5908** | **6.7412** | **6.5959** | **6.7457** | 6.5943 | 6.6743 | **6.9455** | **6.6727** | **7.0114** | 6.6728 |
| FacetMoE (ours) | 6.5926 | 6.7608 | 6.5971 | 6.7623 | **6.5937** | **6.6617** | 6.9677 | 6.6730 | 7.0356 | **6.6624** |

**Output and gradient accuracy.** Table 7 compares the relative $L_{2}$ errors of the MoE layer output $O$, input gradient $dX$, router weight gradient $dW_{r}$, and expert weight gradients $dW_{1}$ and $dW_{2}$. Across systems and tensors, the errors range from 6.59% to 6.78% on Gaussian inputs and from 6.66% to 7.04% on stress inputs. FacetMoE achieves the lowest error in three of the ten tensor–input pairs and remains within 0.025 percentage points of the lowest error for each pair.

These results show that integrating the three designs preserves numerical accuracy comparable to existing MXFP8 distributed MoE implementations under the evaluated input distributions.

### 4.6. End-to-End Training

We evaluate whether the improvements of FacetMoE translate into end-to-end training efficiency without compromising model convergence. We integrate FacetMoE into Megatron-Core and evaluate two training workloads on FineWeb-Edu: from-scratch pretraining of FG-OLMoE on 8 GPUs and continued pretraining of Nemotron 3 Super (120B-A12B) ([NVIDIA, 2026e](#bib.bib25)) on 64 GPUs. For each model, we train on 1.05B tokens and compare FacetMoE with Megatron-Core using BF16 All-to-All and MXFP8 HybridEP. Detailed training configurations and additional throughput sweeps are provided in Appendices B.5 and C.5.

<a id="fig-13"></a>![**Figure 13**: End-to-end loss trajectories as a function of cumulative training-step time over 1.05B tokens on (13(a)) FG-OLMoE (8 GPUs, 4,000 steps; validation loss) and (13(b)) Nemotron 3 Super (64 GPUs, 1,000 steps; cumulative mean training loss). Token-indexed curves are provided in Appendix C.5.Two side-by-side plots with a shared legend comparing BF16 All-to-All, MXFP8 HybridEP, and FacetMoE by cumulative training-step time. On FG-OLMoE (8 GPUs), FacetMoE completes training in 0.75 hours versus 1.03 and 1.46 hours. On Nemotron 3 Super (64 GPUs), FacetMoE completes training in 1.57 hours versus 2.17 and 2.11 hours.](../../imgs/facetmoe/fig13.png)

<a id="table-8"></a>**Table 8**: End-to-end training over 1.05B tokens on FG-OLMoE (4,000 steps, 8 GPUs) and Nemotron 3 Super (1,000 steps, 64 GPUs). Training time denotes cumulative training-step time, excluding validation, checkpointing, and process startup.

| | | Training | Peak mem. | Val. |
| --- | --- | --- | --- | --- |
| Model | System | time (h) | (GiB/GPU) | loss |
| FG-OLMoE | BF16 A2A | 1.46 | 192.8 | 3.0185 |
| (8 GPUs) | MXFP8 HybridEP | 1.03 | 141.2 | 3.0128 |
| | **FacetMoE** | **0.75** | **65.6** | 3.0132 |
| Nemotron 3 | BF16 A2A | 2.11 | 157.9 | 1.6844 |
| Super | MXFP8 HybridEP | 2.17 | 167.1 | 1.6845 |
| (64 GPUs) | **FacetMoE** | **1.57** | **131.1** | 1.6845 |

**Training efficiency.** As shown in Table 8, FacetMoE substantially reduces training time and peak device memory at both scales. Compared with BF16 All-to-All, FacetMoE completes training 1.94× and 1.34× faster on FG-OLMoE and Nemotron 3 Super, respectively, while reducing peak device memory by 66% and 17%. Compared with MXFP8 HybridEP, FacetMoE achieves a 1.38× training speedup on both models and reduces peak device memory by 54% and 22%, respectively.

**Training convergence.** Across both models, FacetMoE achieves comparable validation loss to the baselines at the same 1.05B-token training budget (Table 8). As Figure 13 shows, its improved execution efficiency translates into faster time-to-quality. In particular, FacetMoE reaches the final validation loss of BF16 All-to-All on FG-OLMoE 2.00× faster (0.73 vs. 1.46 h). These results demonstrate that the benefits of FacetMoE extend beyond individual MoE layers to large-scale end-to-end model training.

## 5. Conclusion

We present FacetMoE, an efficient training system for fine-grained Mixture-of-Experts architectures. FacetMoE introduces routing-decoupled expert-parallel communication, high-precision Tensor Core router computation, and IO-efficient MXFP8 expert computation to address the execution challenges arising from increasing expert granularity. Our evaluation demonstrates that FacetMoE substantially improves computational efficiency and reduces memory consumption across diverse MoE configurations, while achieving high numerical accuracy.

<a id="bib.bib2"></a>Cano et al. (2025) Alejandro Hernández Cano, Dhia Garbaya, Imanol Schlag, and Martin Jaggi. 2025. Towards Fully FP8 GEMM LLM Training at Scale. In *Advances in Neural Information Processing Systems*, Vol. 38. Neural Information Processing Systems Foundation, San Diego, CA, USA and Mexico City, Mexico, 63089–63114. [doi:10.52202/085713-1896](https://doi.org/10.52202/085713-1896)

<a id="bib.bib3"></a>Chen et al. (2026) Yuanteng Chen, Peisong Wang, Nanxin Zeng, Yuantian Shao, Shuang Qiu, Gang Li, Jing Liu, and Jian Cheng. 2026. Certain Head, Uncertain Tail: Expert-Sample for Test-Time Scaling in Fine-Grained MoE. In *Proceedings of the 43rd International Conference on Machine Learning* *(Proceedings of Machine Learning Research, Vol. 306)*. PMLR, Seoul, South Korea, 17264–17290. [https://proceedings.mlr.press/v306/chen26er.html](https://proceedings.mlr.press/v306/chen26er.html)

<a id="bib.bib4"></a>Dai et al. (2024) Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, Zhenda Xie, Y. K. Li, Panpan Huang, Fuli Luo, Chong Ruan, Zhifang Sui, and Wenfeng Liang. 2024. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. Association for Computational Linguistics, Bangkok, Thailand, 1280–1297. [doi:10.18653/v1/2024.acl-long.70](https://doi.org/10.18653/v1/2024.acl-long.70)

<a id="bib.bib5"></a>DeepSeek (2026) DeepSeek. 2026. DeepGEMM. [https://github.com/deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) Version 2.8.2, the head of its repository.

<a id="bib.bib6"></a>DeepSeek-AI (2026) DeepSeek-AI. 2026. DeepSeek-V4-Flash. Retrieved November 16, 2026 from [https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) Model configuration file `config.json`.

<a id="bib.bib7"></a>DeepSpeed contributors (2026) DeepSpeed contributors. 2026. DeepSpeed Mixture-of-Experts Router Implementation. Retrieved November 16, 2026 from [https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/moe/sharded_moe.py](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/moe/sharded_moe.py) TopKGate source code, November 2026 snapshot.

<a id="bib.bib8"></a>Fasi et al. (2021) Massimiliano Fasi, Nicholas J. Higham, Mantas Mikaitis, and Srikara Pranesh. 2021. Numerical behavior of NVIDIA tensor cores. *PeerJ Computer Science* 7 (2021), e330. [https://doi.org/10.7717/peerj-cs.330](https://doi.org/10.7717/peerj-cs.330)

<a id="bib.bib9"></a>Fedus et al. (2022) William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research* 23, 120 (2022), 1–39. [https://jmlr.org/papers/v23/21-0998.html](https://jmlr.org/papers/v23/21-0998.html)

<a id="bib.bib10"></a>Fishman et al. (2025) Maxim Fishman, Brian Chmiel, Ron Banner, and Daniel Soudry. 2025. Scaling FP8 Training to Trillion-Token LLMs. In *International Conference on Learning Representations*. ICLR, Singapore, 98631–98644. [https://proceedings.iclr.cc/paper_files/paper/2025/hash/f48b5133e89854a9e97cc22a6db83f25-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f48b5133e89854a9e97cc22a6db83f25-Abstract-Conference.html)

<a id="bib.bib11"></a>Guo et al. (2026) Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, and Tri Dao. 2026. SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations. In *International Conference on Learning Representations*. ICLR, Rio de Janeiro, Brazil, 67814–67839. [https://proceedings.iclr.cc/paper_files/paper/2026/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html)

<a id="bib.bib12"></a>Henry et al. (2019) Greg Henry, Ping Tak Peter Tang, and Alexander Heinecke. 2019. Leveraging the bfloat16 Artificial Intelligence Datatype For Higher-Precision Computations. arXiv:1904.06376 [https://arxiv.org/abs/1904.06376](https://arxiv.org/abs/1904.06376)

<a id="bib.bib13"></a>Higham (2002) Nicholas J. Higham. 2002. *Accuracy and Stability of Numerical Algorithms* (2 ed.). SIAM. [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

<a id="bib.bib14"></a>Jiang et al. (2026) Tianze Jiang, Blake Bordelon, Cengiz Pehlevan, and Boris Hanin. 2026. Hyperparameter Transfer with Mixture-of-Experts Layers. In *Proceedings of the 43rd International Conference on Machine Learning* *(Proceedings of Machine Learning Research, Vol. 306)*. PMLR, Seoul, South Korea, 52015–52042. [https://proceedings.mlr.press/v306/jiang26a.html](https://proceedings.mlr.press/v306/jiang26a.html)

<a id="bib.bib15"></a>Kimi Team (2026) Kimi Team. 2026. Kimi K3: Open Frontier Intelligence. arXiv:2607.24653 [https://arxiv.org/abs/2607.24653](https://arxiv.org/abs/2607.24653)

<a id="bib.bib16"></a>Liao et al. (2025) Xudong Liao, Yijun Sun, Han Tian, Xinchen Wan, Yilun Jin, Zilong Wang, Zhenghang Ren, Xinyang Huang, Wenxue Li, Kin Fai Tse, Zhizhen Zhong, Guyue Liu, Ying Zhang, Xiaofeng Ye, Yiming Zhang, and Kai Chen. 2025. MixNet: A Runtime Reconfigurable Optical-Electrical Fabric for Distributed Mixture-of-Experts Training. In *Proceedings of the ACM SIGCOMM 2025 Conference*. ACM, New York, NY, USA, 554–574. [doi:10.1145/3718958.3750465](https://doi.org/10.1145/3718958.3750465)

<a id="bib.bib17"></a>Liu et al. (2025) Xinyi Liu, Yujie Wang, Fangcheng Fu, Xupeng Miao, Shenhan Zhu, Xiaonan Nie, and Bin Cui. 2025. NetMoE: Accelerating MoE Training through Dynamic Sample Placement. In *International Conference on Learning Representations*. ICLR, Singapore, 90113–90131. [https://proceedings.iclr.cc/paper_files/paper/2025/hash/e0c256700465c158de71081b4cf5e8c3-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e0c256700465c158de71081b4cf5e8c3-Abstract-Conference.html)

<a id="bib.bib18"></a>Ludziejewski et al. (2024) Jan Ludziejewski, Jakub Krajewski, Kamil Adamczewski, Maciej Pióro, Michał Krutul, Szymon Antoniak, Kamil Ciebiera, Krystian Król, Tomasz Odrzygóźdź, Piotr Sankowski, Marek Cygan, and Sebastian Jaszczur. 2024. Scaling Laws for Fine-Grained Mixture of Experts. In *Proceedings of the 41st International Conference on Machine Learning* *(Proceedings of Machine Learning Research, Vol. 235)*. PMLR, 33270–33288. [https://proceedings.mlr.press/v235/ludziejewski24a.html](https://proceedings.mlr.press/v235/ludziejewski24a.html)

<a id="bib.bib19"></a>Meta PyTorch (2026) Meta PyTorch. 2026. Dist-MoE: Distributed Mixture-of-Experts Kernels. [https://github.com/meta-pytorch/dist_moe](https://github.com/meta-pytorch/dist_moe)

<a id="bib.bib20"></a>Muennighoff et al. (2025) Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Jacob Morrison, Sewon Min, Weijia Shi, Pete Walsh, Oyvind Tafjord, Nathan Lambert, Yuling Gu, Shane Arora, Akshita Bhagia, Dustin Schwenk, David Wadden, Alexander Wettig, Binyuan Hui, Tim Dettmers, Douwe Kiela, Ali Farhadi, Noah Smith, Pang Wei Koh, Amanpreet Singh, and Hanna Hajishirzi. 2025. OLMoE: Open Mixture-of-Experts Language Models. In *International Conference on Learning Representations*. ICLR, Singapore, 62061–62121. [https://proceedings.iclr.cc/paper_files/paper/2025/hash/9b224ace8963c9385ad5e2b5c9039b97-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9b224ace8963c9385ad5e2b5c9039b97-Abstract-Conference.html)

<a id="bib.bib21"></a>NVIDIA (2026a) NVIDIA. 2026a. cuBLAS documentation. Retrieved November 16, 2026 from [https://docs.nvidia.com/cuda/cublas/](https://docs.nvidia.com/cuda/cublas/) Version 13.5, Section 1.5.1 (BF16x9).

<a id="bib.bib22"></a>NVIDIA (2026b) NVIDIA. 2026b. Megatron Core Router Gating Linear. Retrieved November 20, 2026 from [https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.moe_utils.html#core.transformer.moe.moe_utils.router_gating_linear](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.transformer.moe.moe_utils.html#core.transformer.moe.moe_utils.router_gating_linear) Megatron Core API documentation.

<a id="bib.bib23"></a>NVIDIA (2026c) NVIDIA. 2026c. Megatron-LM and Megatron Core. [https://github.com/NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) GPU-optimized library for training transformer models at scale.

<a id="bib.bib24"></a>NVIDIA (2026d) NVIDIA. 2026d. Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning. arXiv:2606.15007 [https://arxiv.org/abs/2606.15007](https://arxiv.org/abs/2606.15007)

<a id="bib.bib25"></a>NVIDIA (2026e) NVIDIA. 2026e. NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16. [https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16) Pretrained model release.

<a id="bib.bib26"></a>NVIDIA (2026f) NVIDIA. 2026f. Transformer Engine. [https://github.com/NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine) Version 2.19.0.

<a id="bib.bib27"></a>Penedo et al. (2024) Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. 2024. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. In *Advances in Neural Information Processing Systems*, Vol. 37. [https://papers.nips.cc/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html](https://papers.nips.cc/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html)

<a id="bib.bib28"></a>PyTorch (2026) PyTorch. 2026. TorchAO: PyTorch Architecture Optimization. [https://github.com/pytorch/ao](https://github.com/pytorch/ao) Version 0.18.0.

<a id="bib.bib29"></a>QuACK team (2026) QuACK team. 2026. QuACK: A Quirky Assortment of CuTe Kernels. [https://github.com/Dao-AILab/quack](https://github.com/Dao-AILab/quack) Version 0.6.5.

<a id="bib.bib30"></a>Qwen (2026) Qwen. 2026. Qwen3.5-397B-A17B. Retrieved November 16, 2026 from [https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) Model configuration file `config.json`.

<a id="bib.bib31"></a>Rouhani et al. (2023) Bita Darvish Rouhani et al. 2023. Microscaling Data Formats for Deep Learning. arXiv:2310.10537 [https://arxiv.org/abs/2310.10537](https://arxiv.org/abs/2310.10537)

<a id="bib.bib32"></a>Shazeer (2020) Noam Shazeer. 2020. GLU Variants Improve Transformer. arXiv:2002.05202 [https://arxiv.org/abs/2002.05202](https://arxiv.org/abs/2002.05202)

<a id="bib.bib33"></a>Shi et al. (2026) Jingze Shi, Zhangyang Peng, Yizhang Zhu, Yifan Wu, Guang Liu, and Yuyu Luo. 2026. OmniMoE: An Efficient MoE by Orchestrating Atomic Experts at Scale. In *Proceedings of the 43rd International Conference on Machine Learning* *(Proceedings of Machine Learning Research, Vol. 306)*. PMLR, Seoul, South Korea, 112078–112093. [https://proceedings.mlr.press/v306/shi26q.html](https://proceedings.mlr.press/v306/shi26q.html)

<a id="bib.bib34"></a>Skiadopoulos et al. (2026) Athinagoras Skiadopoulos, Mark Zhao, Swapnil Gandhi, Thomas Norrie, Shrijeet Mukherjee, and Christos Kozyrakis. 2026. SYMI: Efficient Mixture-of-Experts Training via Model and Optimizer State Decoupling. In *23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26)*. USENIX Association, Renton, WA, 75–92. [https://www.usenix.org/conference/nsdi26/presentation/skiadopoulos](https://www.usenix.org/conference/nsdi26/presentation/skiadopoulos)

<a id="bib.bib35"></a>TorchTitan contributors (2026a) TorchTitan contributors. 2026a. MoE Router Gate’s FP32 Autocast Forces a SIMT GEMM. Retrieved November 16, 2026 from [https://github.com/pytorch/torchtitan/issues/4273](https://github.com/pytorch/torchtitan/issues/4273) TorchTitan issue 4273.

<a id="bib.bib36"></a>TorchTitan contributors (2026b) TorchTitan contributors. 2026b. TorchTitan HiMidLoLinear: a Linear Layer with FP32 Output and BF16 GEMMs. Retrieved November 17, 2026 from [https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/linear/hi_mid_lo_linear.py](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/linear/hi_mid_lo_linear.py) hi_mid_lo_linear.py source code, November 2026 snapshot.

<a id="bib.bib37"></a>Yu and Liu (2026) Xuelei Yu and Peng Liu. 2026. MMAscope: Microarchitectural Characterization of Multi-Precision Arithmetic Pipelines in Modern Tensor Cores. In *Proceedings of the 59th IEEE/ACM International Symposium on Microarchitecture*. IEEE, Athens, Greece, 1898–1914. [https://www.microarch.org/micro59/program/](https://www.microarch.org/micro59/program/)

<a id="bib.bib38"></a>Yuan et al. (2024) Tailing Yuan, Yuliang Liu, Xucheng Ye, Shenglong Zhang, Jianchao Tan, Bin Chen, Chengru Song, and Di Zhang. 2024. Accelerating the Training of Large Language Models using Efficient Activation Rematerialization and Optimal Hybrid Parallelism. In *2024 USENIX Annual Technical Conference (USENIX ATC 24)*. USENIX Association, Santa Clara, CA, 545–561. [https://www.usenix.org/conference/atc24/presentation/yuan](https://www.usenix.org/conference/atc24/presentation/yuan)

<a id="bib.bib39"></a>Yuan et al. (2025) Yueming Yuan, Ahan Gupta, Jianping Li, Sajal Dash, Feiyi Wang, and Minjia Zhang. 2025. X-MoE: Enabling Scalable Training for Emerging Mixture-of-Experts Architectures on HPC Platforms. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage, and Analysis*. ACM, New York, NY, USA, 1315–1331. [doi:10.1145/3712285.3759886](https://doi.org/10.1145/3712285.3759886)

<a id="bib.bib40"></a>Z.ai (2026) Z.ai. 2026. GLM-5.2. Retrieved November 16, 2026 from [https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json) Model configuration file `config.json`.

<a id="bib.bib41"></a>Zhang et al. (2025) Junyi Zhang, Chuanhu Ma, Xiong Wang, Yuntao Nie, Yuqing Li, Yuedong Xu, Xiaofei Liao, Bo Li, and Hai Jin. 2025. PopFetcher: Towards Accelerated Mixture-of-Experts Training Via Popularity Based Expert-Wise Prefetch. In *2025 USENIX Annual Technical Conference (USENIX ATC 25)*. USENIX Association, Boston, MA, 1053–1069. [https://www.usenix.org/conference/atc25/presentation/zhang-junyi](https://www.usenix.org/conference/atc25/presentation/zhang-junyi)

<a id="bib.bib42"></a>Zhao et al. (2025) Chenggang Zhao, Chengqi Deng, Chong Ruan, Damai Dai, Huazuo Gao, Jiashi Li, Liyue Zhang, Panpan Huang, Shangyan Zhou, Shirong Ma, Wenfeng Liang, Ying He, Yuqing Wang, Yuxuan Liu, and Y. X. Wei. 2025. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. In *Proceedings of the 52nd Annual International Symposium on Computer Architecture*. ACM, New York, NY, USA, 1731–1745. [doi:10.1145/3695053.3731412](https://doi.org/10.1145/3695053.3731412)

## Appendix A Additional Implementation Details

### A.1. MXFP8 Computation Workflow

Figure 14 shows the full forward and checkpointed backward passes of the unfused pipeline from Section 2.3. Figure 2 shows our fused pipeline, whose six grouped GEMMs are listed in Table 9. The row-quantizer box in the fused workflow covers the row quantizer and scale gather in Algorithm 2.

<a id="fig-14"></a>**Figure 14**: Forward and checkpointed backward passes of the routed experts in the unfused MXFP8 pipeline. Repeated tensor labels carry values between paths. Each gather and aggregation uses $\pi$.Expert workflow showing both forward GEMMs, activation and weighted aggregation, and the backward replay, activation gradients, token-axis weight gradients, input-gradient aggregation and routing score gradient. Each GEMM consumes two MXFP8 operands.

<a id="table-9"></a>**Table 9**: Operands and outputs of the six grouped GEMMs in our MXFP8 pipeline. $Q_{b}(\cdot)$ is an FP8 payload with one scale per block $b$. Shapes are shown in brackets, with $P=TK$ denoting the number of routed rows.

| Product | Row operand | Second operand | Result |
| --- | --- | --- | --- |
| *Forward pass* | | | |
| Up-proj: $A=\mathrm{SwiGLU}(X_{\pi}W_{1})$ | $Q_{1{\times}32}(X)$ [$T{\times}d$], payload rows gathered in the kernel | $Q_{32{\times}32}(W_{1})$ [$d{\times}2n$] | $Q_{1{\times}32}(A)$ [$P{\times}n$], written by the epilogue |
| Down-proj: $Y=A\,W_{2}$ | $Q_{1{\times}32}(A)$ [$P{\times}n$] | $Q_{32{\times}32}(W_{2})$ [$n{\times}d$] | $Y$ in BF16 [$P{\times}d$], summed with $S$ into $O$ |
| *Backward pass* | | | |
| Down-proj act grad ($dH$ kernel): $dA^{\prime}=dO_{\pi}W_{2}^{\top}$, then SwiGLU backward on $H$ with gradient $S\odot dA^{\prime}$, with the replay $H=X_{\pi}W_{1}$ | $Q_{1{\times}32}(dO)$ and, for the replay, $Q_{1{\times}32}(X)$ [both $T{\times}d$], payload rows gathered in the kernel | $Q_{32{\times}32}(W_{2})$; replay: $Q_{32{\times}32}(W_{1})$ | $Q_{32{\times}32}(dH)$ [$P{\times}2n$], $Q_{32{\times}1}(A^{\prime})$ [$P{\times}n$], partial sums of $dS$ |
| Up-proj act grad: $d\tilde{X}=dH\,W_{1}^{\top}$ | $Q_{32{\times}32}(dH)$ [$P{\times}2n$] | $Q_{32{\times}32}(W_{1})$ | $d\tilde{X}$ in BF16 [$P{\times}d$], summed into $dX$ |
| Down-proj weight grad: $dW_{2}={A^{\prime}}^{\top}dO_{\pi}$ | $Q_{32{\times}1}(dO_{\pi})$ [$P{\times}d$], gathered by the quantizer | $Q_{32{\times}1}(A^{\prime})$ [$P{\times}n$] | BF16 [$n{\times}d$], in the gradient buffer |
| Up-proj weight grad: $dW_{1}=X_{\pi}^{\top}dH$ | $Q_{32{\times}1}(X_{\pi})$ [$P{\times}d$], gathered by the quantizer | $Q_{32{\times}32}(dH)$ [$P{\times}2n$] | BF16 [$d{\times}2n$], in the gradient buffer |

**Scale gathering.** A packing kernel gathers the scales of $X$ and $dO$ per expert. The tensor cores consume scales in 128-row tiles where each row’s scale bytes are noncontiguous. At the main shape with 32,768 tokens, this scale table is about $1/30$ the size of a gathered FP8 payload. The grouped GEMMs gather FP8 payload rows on load. For the weight gradients, the along-token quantizers gather and write two FP8 operands with $P$ rows, each live for one product. SonicMoE gathers those operand rows on the fly ([Guo et al., 2026](#bib.bib11)). Fusing along-token quantization into the weight-gradient GEMMs would repeat that work for every output tile. At the pinned configuration, each tile spans 256 output columns, so the main shape would repeat quantization 10 times for the up projection and 5 times for the down projection.

**Operations outside GEMMs.** Our layer launches the routing’s grouping (again in the replay), the row quantizer with the packing of its scales per expert, the along-token quantizer of each weight-gradient product, the expert aggregation’s sum over a token’s experts, and a few small operations, among them the two that finish $dS$ (the sum of its partial sums and their reordering into the scores’ order); the weight quantizer runs when a pass begins, and a small layout kernel lays each weight’s scales out for the two directions.

### A.2. Kernel Implementation

**Fused replay.** In the $dH$ kernel, a pair of thread blocks works on 256 rows of one expert and two 128-channel tiles. When the number of channel tiles is odd, the last work unit holds a single tile. The fused kernel uses single-buffered accumulators. The library kernel alternates between two accumulator regions to begin the next tile’s products while the epilogue drains the previous region. Our tests check that fused and two-kernel replay agree bit for bit. The 128-channel case uses the two-kernel replay and writes $H$ in BF16. All evaluated shapes use the fused path.

**Chunking.** The expert-parallel layer splits the tokens into two chunks by default and also supports a fixed chunk size. With the two-kernel replay, the layer holds each chunk’s $H$ until that chunk’s backward computation. The fused $dH$ kernel keeps $H$ on chip, allowing temporary tensors with one row per routed pair to be scoped to a single chunk.

**Launch configurations.** The GEMM kernels support different tile shapes, cluster sizes, tile scheduling policies, and row-gather options. The $dH$ kernel uses a single configuration. All configurations produce bit-identical outputs in our tests. In the pinned configuration, the down projection and the up-projection activation gradient can use a narrower tensor-core instruction for a short final row tile. The launch selects that path using the expert row counts from an earlier call.

**SwiGLU backward.** The two-FMA expression for the derivative can incur relative error up to $h^{\mathrm{g}}\cdot 2^{-24}$ at gate preactivation $h^{\mathrm{g}}$. Both of our $dH$ kernels cap SiLU at 32 within the derivative. Above the cap, the SiLU slope rounds to one in FP32. At or below the cap, the computation is bit-identical to the uncapped expression.

## Appendix B Additional Experimental Setup

### B.1. Baseline Implementations

**Expert-parallel communication.** We compare FacetMoE with NCCL All-to-Allv, DeepEP v2, and HybridEP. All three sparse baselines deduplicate tokens by destination GPU so that each token is transferred at most once per remote GPU.

For the GEMM-ready dispatch critical path, all four systems start from GPU-resident local BF16 activations, execute the same trained-mode router forward pass, and produce expert-ready activations and routing plans verified against a common reference across all eight GPUs. The NCCL All-to-Allv path exchanges routing metadata via AllGather, deduplicates and packs tokens by destination GPU, synchronizes send and receive split counts to pinned host memory, and overlaps expert-grouping plan construction with variable-split activation transfer. DeepEP v2 uses its node-local `ElasticBuffer` in non-expand mode ($K\leq 32$) followed by local expert-grouping plan construction. HybridEP uses `HybridEPBuffer` with dense `int16` Top-$K$ routing; we report its sync-free non-blocking configuration (with known permuted token capacity) in Figure 6 and also note its dynamic count-readback latency. FacetMoE launches activation AllGather concurrently with router computation on a separate CUDA stream (16 CTAs), exchanges routing metadata via AllGather, and constructs expert-grouped row indices directly into the dense activation buffer without compact extraction or host synchronization.

For isolated activation dispatch, routing decisions are precomputed before timing. For combine, each system aggregates local expert outputs back to the source GPUs’ reduced output tensors, verified against an FP32-accumulated reference.

**Router computation.** We compare FacetMoE with four baselines:

- **CUDA Core FP32.** This baseline performs router GEMMs in FP32 using CUDA cores. - **TF32 Tensor Core.** This baseline uses TF32 operands for Tensor Core computation. - **BF16 Tensor Core.** This baseline uses BF16 operands for Tensor Core computation. - **Chained BF16$\times$3.** This baseline computes the router logits $Z$ and the weight gradient $dW_{r}$ using three separate cuBLAS BF16 GEMMs followed by FP32 summation. It uses the same cuBLAS BF16$\times$9 implementation as FacetMoE for the router input gradient $dX_{\mathrm{router}}$.

**MXFP8 expert computation.** Table 10 lists the library releases, entry points, weight quantization strategies, and tuning options of the evaluated implementations.

<a id="table-10"></a>**Table 10**: MXFP8 baselines, library releases, entry points, and tuning options. The weight-quantization column indicates whether forward and backward call timings include weight quantization.

| System | Release | Entry points | Weights quantized | Tuning |
| --- | --- | --- | --- | --- |
| Megatron-Core (Transformer Engine) | 2.19.0 | `GroupedLinear`, `ScaledSwiGLU` and `GroupedLinear` of Transformer Engine’s PyTorch operations, fused by the library, as Megatron-Core’s MoE ([NVIDIA, 2026c](#bib.bib23)) runs them with its op-fuser option; called directly, all experts at once; on this release under the library’s switches `NVTE_CUTEDSL_FUSED_GROUPED_MLP` and `NVTE_GROUPED_LINEAR_SINGLE_PARAM` | ahead of the timed calls | its two parameter forms, the faster per token count and pass; at 4,096 tokens in the backward call also one argument of its kernel that our adapter forwards; its whole step at Kimi K3 runs with the allocator option `expandable_segments` on both sides |
| PyTorch (TorchAO) | 0.18.0 | `_to_mxfp8_then_scaled_grouped_mm` of TorchAO’s MoE training prototype, two grouped products per expert MLP (gate and up as one product); called directly | inside every call | `torch.compile`: none, around the entry or around the whole call, and its modes; the fastest per token count and pass |
| DeepGEMM++ | 2.8.2 | `m_grouped_fp8_gemm_nt_contiguous`, its `nn` form and `k_grouped_fp8_gemm_tn_contiguous` | ahead of the timed calls | the library’s options (group alignment, layout, launch), the fastest per token count and pass |
| QuACK++ | 0.6.5 | its public function `quack.gemm_interface.gemm` with block-scaled operands and ragged groups; the activation is a kernel between two products | ahead of the timed calls | its own tuner and its default configuration, the faster per token count and pass |

Our implementation uses QuACK ([QuACK team, 2026](#bib.bib29)) 0.6.5 and CuTe DSL 4.8.1. We use Transformer Engine ([NVIDIA, 2026f](#bib.bib26)) 2.19.0 so that all experts can execute in a single invocation of its fused path. The fused path in Transformer Engine 2.21.0 supports at most 64 experts per invocation.

TorchAO’s ([PyTorch, 2026](#bib.bib28)) weight-gradient kernel requires a power-of-two expert count, which excludes the Kimi K3 configuration.

DeepGEMM++ and QuACK++ combine the public GEMM kernels of DeepGEMM ([DeepSeek, 2026](#bib.bib5)) and QuACK, respectively, with separate kernels for the remaining operations in standard MXFP8 expert computation, using PyTorch for one gather operation. QuACK 0.6.5 does not provide SonicMoE’s fusions for block-scaled ragged operands.

TorchAO quantizes weights within each timed forward and backward call. FacetMoE, Transformer Engine, DeepGEMM++, and QuACK++ quantize weights before each call. Whole-step timings include weight quantization for all implementations.

We additionally compare FacetMoE with the released BF16 expert layer of SonicMoE ([Guo et al., 2026](#bib.bib11)) (version 0.1.2.post1), using the same driver and BF16 weights.

**Distributed MoE layer.** Table 11 summarizes the evaluated distributed MoE implementations and their communication schemes.

<a id="table-11"></a>**Table 11**: Systems for the distributed MoE layer comparison. Each uses MXFP8 for routed expert GEMMs.

| System | Communication |
| --- | --- |
| Megatron-Core (A2A) | All-to-All |
| Megatron-Core (AG) | AllGather–ReduceScatter |
| Megatron-Core (DeepEP v2) | DeepEP v2 |
| Megatron-Core (HybridEP) | HybridEP |
| TorchTitan (TorchAO) | Native EP dispatcher |
| Dist-MoE + TorchTitan router | Fused communication and expert computation |
| FacetMoE (ours) | Routing-decoupled AllGather–ReduceScatter |

The four Megatron-Core ([NVIDIA, 2026c](#bib.bib23)) variants share the same router and Transformer Engine expert implementation and differ in their token dispatchers. The TorchAO and Dist-MoE configurations include the TorchTitan router and its backward computation. Dist-MoE receives the Top-$K$ indices and routing scores from the router ([Meta PyTorch, 2026](#bib.bib19)).

Megatron-Core AllGather gathers BF16 inputs and reduce-scatters FP32 partial outputs with its FP32 router. All-to-All, DeepEP v2, HybridEP, TorchAO, and Dist-MoE use BF16 for dispatched activations and combined outputs. Their corresponding backward activation collectives use the same payload data types.

FacetMoE gathers E4M3 activations with E8M0 scales, combines BF16 outputs, and communicates BF16 activation gradients and FP32 routing-score gradients.

FacetMoE uses fixed kernel schedules. Dist-MoE uses its MXFP8 Mega pipeline on the node’s PyTorch 2.13.0 build. The evaluated DeepEP v2 build supports dispatch with $K\leq 32$. At $K=64$, the PyTorch routers use ATen CUDA Top-$K$ on the evaluated software stack. For the Kimi K3 configuration, the TorchAO implementation uses a masked prefix sum in the MXFP8 quantizer to support 112 local experts.

### B.2. Model and Workload Configurations

**Expert-parallel communication.** The communication comparison is conducted on a single eight-GPU node with a switch-based interconnect. We use 512 experts, a hidden dimension of 2,048, and 4,096 tokens per GPU. We evaluate $K\in\{2,4,8,16,32,64\}$. All four communication schemes use BF16 activations and compute routing from synthetic Gaussian activations using a shared router instance across paths (falling back from the fused router post-processing kernel to ATen CUDA Top-$K$ at $K=64$, beyond its $K\leq 32$ range), while logical payload volumes follow uniform Top-$K$ routing.

**Router computation.** Our main router configuration uses $T=32{,}768$ tokens per GPU, $d=2{,}048$, $E=512$, and $K=32$.

We evaluate two workload dimensions:

- **Expert count.** We vary $E\in\{64,128,256,512,1024\}$ while fixing $T=32{,}768$. - **Token count.** We vary $T$ over 4,096, 8,192, 16,384, 32,768, and 65,536 while fixing $E=512$.

At $E=64$, the CUDA Core FP32 baseline pads the expert dimension to 128 and includes padding and slicing in its measured time. Both implementations use the production fallback for score processing at this shape.

For the windowed accumulation ablation, we vary the window size $w$ while keeping the input, tile shape, and other kernel configurations unchanged. A full window spans 2,048 features for $Z$ and 32,768 tokens for $dW_{r}$. The double-buffering ablation compares single-buffered and double-buffered implementations at $w=128$.

**MXFP8 expert computation.** We evaluate the expert dimensions of five public MoE models in the same SwiGLU expert-layer benchmark. Each configuration specifies the expert count $E$, the number of selected experts $K$, the expert input width $d$, and the expert intermediate width $n$.

Our main configuration uses $E=512$, $K=32$, $d=2{,}048$, and $n=1{,}280$.

We evaluate token counts $T$ of 4,096, 8,192, 16,384, 32,768, 65,536, and 98,304, and Top-$K$ values $K\in\{8,16,32\}$. The Top-$K$ sweep and public-model configurations use 32,768 tokens.

Table 12 lists the corresponding model dimensions. For LatentMoE configurations, including Kimi K3 and Nemotron 3 Ultra, $d$ denotes the latent width received by each expert. These experiments cover the routed expert computation rather than the complete model architecture.

<a id="table-12"></a>**Table 12**: Expert dimensions used by the MXFP8 benchmark.

| Configuration | $E$ | $K$ | $d$ | $n$ |
| --- | --- | --- | --- | --- |
| Main configuration | 512 | 32 | 2048 | 1280 |
| GLM-5.2 ([Z.ai, 2026](#bib.bib40)) | 256 | 8 | 6144 | 2048 |
| Qwen3.5-397B-A17B ([Qwen, 2026](#bib.bib30)) | 512 | 10 | 4096 | 1024 |
| DeepSeek-V4-Flash ([DeepSeek-AI, 2026](#bib.bib6)) | 256 | 6 | 4096 | 2048 |
| Kimi K3 ([Kimi Team, 2026](#bib.bib15)) | 896 | 16 | 3584 | 3072 |
| Nemotron 3 Ultra ([NVIDIA, 2026d](#bib.bib24)) | 512 | 22 | 2048 | 5120 |

We uniformly sample $K$ distinct experts per token using a fixed random seed. All expert computation experiments use one GPU with native block-scaled FP8 Tensor Cores.

**Distributed MoE layer.** We evaluate a complete routed MoE layer on an eight-GPU node using $\mathrm{EP}=8$ and $\mathrm{TP}=1$. The main configuration uses $T=32{,}768$ input tokens per GPU, $E=512$, $K=32$, $d=2{,}048$, and $n=1{,}280$.

We vary the number of tokens per GPU from 4,096 to 65,536 and evaluate $K\in\{8,16,32,64\}$.

We additionally evaluate routed-expert dimensions derived from GLM-5.2, Qwen3.5-397B-A17B, DeepSeek-V4-Flash, and Kimi K3 ([Z.ai, 2026](#bib.bib40); [Qwen, 2026](#bib.bib30); [DeepSeek-AI, 2026](#bib.bib6); [Kimi Team, 2026](#bib.bib15)), using the routed latent width for Kimi K3. The Top-$K$ and model configuration sweeps use 32,768 tokens per GPU.

All distributed MoE layer experiments use activation checkpointing.

### B.3. Measurement Methodology

**Expert-parallel communication.** We count logical activation bytes sent to remote GPUs, with one BF16 activation payload per token and destination GPU. For the communication comparison, we report the median of 48 rounds, taking the slowest GPU in each round; the dispatch critical-path benchmark uses 12 warm-up rounds followed by 48 interleaved rounds across modes, keeping required device-to-host split synchronization within the measured interval.

**Router computation.** We measure the latency of complete router forward and backward passes using GPU-resident inputs, including expert selection and score normalization. The timings include operand decomposition, layout conversions, and partial-sum merging wherever required.

We use CUDA events with a prefilled GPU queue and report the median of 15 rounds, taking the slowest of the eight GPUs in each round. We additionally report eager execution latency, which includes host-side kernel launch overhead.

For the performance breakdown, each of the three router GEMMs is timed independently. The complete router forward and backward pass is measured directly.

**MXFP8 expert computation.** We time calls using GPU events in 0.5-second bursts following 0.5 seconds of idle time, with free-running GPU clocks. Throughput is the mean of two processes, each taking the median of three bursts.

For forward and backward expert computation, we calculate throughput using nominal FLOP counts of $6TKdn$ and $12TKdn$, respectively. Activation replay time is included in backward latency. Whole-step latency includes forward, backward, and weight quantization. The execution-time breakdown in Figure 10 uses a separate run with the same timing procedure.

Each baseline runs alongside our implementation. For Transformer Engine, we additionally run a standalone job and use the faster measured result. For each configuration and pass, we use the fastest measured baseline option.

For our implementation, QuACK’s tuner proposes a kernel configuration. Repeated timing bursts must confirm a speedup over the pinned configuration. We alternate between the two configurations and report the faster result.

**Activation checkpointing.** All expert computation comparisons use activation checkpointing. Transformer Engine, TorchAO, and SonicMoE BF16 recompute both forward GEMMs during replay, while DeepGEMM++, QuACK++, and FacetMoE recompute only the up projection.

In the additional comparison against SonicMoE BF16, FacetMoE uses 32,768-token chunks, whereas SonicMoE processes the entire batch in one call.

**Peak memory for expert computation.** We report peak allocated GPU memory separately for forward and backward. Memory measurements use each system’s default configuration, except that DeepGEMM++ uses its timed configuration. Weight gradients are excluded from the measurement.

For implementations that read BF16 weights, such as TorchAO and SonicMoE BF16, the measurement includes BF16 weights. For implementations that prequantize weights, the measurement includes the FP8 weight representations and excludes the BF16 master weights. This models sharded training in which each rank quantizes its local weight shard before gathering FP8 payloads and scales.

**Distributed MoE layer latency.** Each forward and backward pass starts from GPU-resident inputs. Forward includes router computation, token dispatch, expert computation, and output combination. Backward includes activation recomputation and the computation of input and parameter gradients.

We include expert weight quantization required during either pass, while excluding optimizer updates and FSDP parameter collectives from the layer measurement.

We report the median of 15 latency samples following five warm-up iterations, using the slowest rank in each sample. Combined forward and backward latency is calculated by adding their respective median latencies.

**Peak memory for the distributed MoE layer.** We measure peak GPU memory allocated through the PyTorch allocator during each pass and report the median of per-sample maxima across ranks. Symmetric communication buffers reported separately by the runtime are identified separately from allocator peaks.

These measurements characterize layer-level allocator memory rather than total device memory. Device-level peak memory is measured separately in the end-to-end training experiments.

### B.4. Numerical Accuracy Settings

**Router computation.** We use the main router dimensions ($T=32{,}768$, $d=2{,}048$, $E=512$). We generate synthetic Gaussian activations and logit gradients with unit standard deviation, and router weights with a standard deviation of 0.02. Activations are stored in BF16, while router weights and logit gradients are stored in FP32.

To obtain the reference results, we promote the same stored inputs to FP64 and compute the corresponding GEMMs using native FP64 cuBLAS implementations. We measure the relative $L_{2}$ error: 

$$
\epsilon_{L_{2}}=\frac{\|\widehat{y}-y\|_{2}}{\|y\|_{2}},
$$

 <span>(19)</span> where $y$ is the reference result and $\widehat{y}$ is the computed result. We report the median over eight random seeds.

To evaluate expert selection accuracy, we compare the experts selected by the production scoring path against those selected using FP64 logits, sigmoid computation, and selection bias. For each token, we count selected experts that are absent from the reference set.

We aggregate the results across eight random seeds, $K\in\{2,4,8,16,32,64\}$, and both zero and Gaussian selection biases, covering a total of 66,060,288 selected expert slots.

For the windowed accumulation ablation, we additionally measure the signed error projection: 

$$
\epsilon_{\mathrm{proj}}=\frac{\langle\widehat{y}-y,y\rangle}{\|y\|_{2}^{2}}.
$$

 <span>(20)</span>

This metric characterizes the systematic contraction or expansion of the computed result relative to the reference.

**MXFP8 expert computation.** Each numerical comparison uses identical input bytes across systems and compares the resulting outputs and gradients against FP32 reference computation.

We measure relative $L_{1}$ errors: 

$$
\epsilon_{L_{1}}=\frac{\|\widehat{y}-y\|_{1}}{\|y\|_{1}},
$$

 <span>(21)</span> for the expert layer output $O$, input gradient $dX$, and weight gradients $dW_{\mathrm{gate}}$, $dW_{\mathrm{up}}$, and $dW_{2}$.

We evaluate two input distributions:

- **Gaussian inputs.** Inputs and weights are sampled from Gaussian distributions. - **Stress inputs.** We multiply every row of the inputs and weights by a log-normal factor $\exp(2z)$, where $z\sim\mathcal{N}(0,1)$, and multiply four entries per row by 1,024.

Under the stress distribution, the 32 rows sharing a scaling block differ by 12 binades in the median.

The main numerical accuracy comparison uses 32,768 tokens and the main expert configuration. The corresponding table in the main text reports the first of five random draws, with the minimum and maximum errors of the four standard MXFP8 baselines. We additionally compare FacetMoE and QuACK++ across all five draws.

**Distributed MoE layer.** We use 256 tokens per GPU and the main distributed MoE layer dimensions. We evaluate both Gaussian and stress inputs.

For stress inputs, we multiply every 64th Gaussian channel by 16 and its adjacent channel by 0.01.

For each implementation, the corresponding FP32 reference disables TF32 and uses that implementation’s weights. We compare Top-$K$ expert selection against this reference, and measure the relative $L_{2}$ errors of the output $O$, input gradient $dX$, router weight gradient $dW_{r}$, and expert weight gradients $dW_{1}$ and $dW_{2}$.

### B.5. End-to-End Training Configurations

**Model architecture.** We train FG-OLMoE, a fine-grained variant of OLMoE-1B-7B ([Muennighoff et al., 2025](#bib.bib20)), from scratch on a subset of FineWeb-Edu ([Penedo et al., 2024](#bib.bib27)) using Megatron-Core ([NVIDIA, 2026c](#bib.bib23)).

FG-OLMoE consists of 16 layers, each with 256 routed experts of intermediate dimension 256 and Top-32 routing. Relative to the original OLMoE model, this configuration preserves both the total and activated expert MLP parameter counts.

**Training configurations.** All systems use the same initial weights and data order. Training is conducted on an eight-GPU node with a switch-based interconnect using $\mathrm{EP}=8$, a sequence length of 4,096, a global batch size of 64, and a main microbatch size of 8 (32,768 tokens per GPU, matching the main distributed MoE layer configuration). To characterize sensitivity to per-call batch size, we additionally sweep $\mathrm{MBS}\in\{1,2,4,8\}$ (4,096 to 32,768 tokens per GPU) on the same node at fixed $\mathrm{GBS}=64$.

All systems use distributed AdamW, activation checkpointing for self-attention, Megatron-Core’s manual Python garbage-collection control (`--manual-gc`) to prevent asynchronous host GC stalls during timed steps, and a shared routing configuration with FP32 logits, softmax before Top-$K$, and the same load-balancing and router $z$-loss objectives.

The baselines use Megatron-Core with BF16 All-to-All or MXFP8 expert computation with All-to-All, AllGather–ReduceScatter, or HybridEP under selective expert-activation checkpointing (`moe_act`). For MXFP8 HybridEP, the fastest baseline, we also evaluate full MoE-layer recomputation (`moe`) to match the full-layer checkpointing granularity of Section 4.5 and FacetMoE. FacetMoE integrates its router, expert-parallel communication, and MXFP8 expert implementations with fused backward activation replay into the same training stack.

**Training throughput.** For each system, we conduct three independent training runs. We discard the first 20 optimizer steps as warm-up and measure steps 21–120.

All runs use the same expandable-segment CUDA allocator setting. For each optimizer step, we take the largest synchronized step time across all ranks, including forward and backward passes, communication, weight quantization, optimizer updates, and any stalls.

We compute training throughput as 

$$
\mathrm{Throughput}=\frac{N_{\mathrm{tokens}}}{P\sum_{i=21}^{120}t_{i}},
$$

 <span>(22)</span> where $N_{\mathrm{tokens}}$ is the total number of training tokens processed across all GPUs during the measured steps, $P$ is the number of GPUs, and $t_{i}$ is the largest synchronized step time across ranks at step $i$.

We report the mean and population standard deviation across the three runs.

**Peak device memory.** Unlike the isolated expert and distributed MoE layer experiments, we measure peak GPU memory at the device level.

For each run, we obtain the larger of the NVML peak sampled every 20 ms and the PyTorch reserved peak plus persistent allocations outside its allocator. We report the maximum across ranks and repetitions.

**Training convergence.** We compare BF16 All-to-All, MXFP8 HybridEP, and FacetMoE over 4,000 optimizer steps (1.05B tokens), with one run per system. All three systems passed 100-step stability and checkpoint-resume checks.

Each run uses 200 learning-rate warm-up steps followed by cosine decay from $3\times 10^{-4}$ to $3\times 10^{-5}$. Every 100 optimizer steps, all systems evaluate the same 1,024 validation sequences for that step using BF16 experts.

We report validation loss as a function of the number of consumed training tokens and cumulative training-step time. The former measures convergence behavior independently of execution speed, while the latter measures the time required to reach a given validation loss.

Cumulative training-step time excludes validation, checkpointing, and process startup. All three 4,000-step runs execute continuously from step 0 to step 4,000 at $\mathrm{MBS}=8$ on the same eight-GPU node used for the throughput evaluation, with SHA-256 optimizer-state digest verification at every checkpoint.

**Multi-node 120B LatentMoE training.** For the 64-GPU evaluation in Section 4.6, all systems start from the official pretrained Nemotron 3 Super (120B-A12B) BF16 checkpoint ([NVIDIA, 2026e](#bib.bib25)) (124.1B serialized elements across 88 hybrid Mamba-2, grouped-query attention, and LatentMoE layers plus depth-2 repeated multi-token prediction) and continue pretraining on FineWeb-Edu for 1,000 optimizer steps (1.05B tokens) across 64 GPUs on eight eight-GPU nodes. We partition the model using pipeline parallelism $\mathrm{PP}=2$ (a balanced $46\mid 42$ layer split, placing the repeated multi-token prediction module and output head on stage 1), intra-node expert parallelism $\mathrm{EP}=8$ (64 local experts per GPU), and data parallelism $\mathrm{DP}=32$ at $\mathrm{MBS}=1$ and $\mathrm{GBS}=256$ (eight 4,096-token microbatches per 1F1B pipeline step, satisfying $N_{\mathrm{mb}}=4\times\mathrm{PP}$).

Each LatentMoE layer uses FP32 sigmoid Top-22 routing with dynamic expert-load bias correction and sequence-level load-balancing auxiliary loss, projects 4,096-dimensional activations to a 1,024-dimensional latent space, applies 512 non-gated squared-ReLU routed experts ($1{,}024\to 2{,}688\to 1{,}024$), projects back to 4,096 dimensions, and adds a full-width BF16 squared-ReLU shared expert ($4{,}096\to 5{,}376\to 4{,}096$). In all MXFP8 configurations, MXFP8 (E4M3 with $1\times 32$ E8M0 block scales) is applied solely to the routed-expert projections, while Mamba-2, attention, latent projections, shared experts, embeddings, norms, and output heads execute in BF16; all validation passes execute routed experts in BF16. Training uses distributed AdamW with overlapped gradient reduction and parameter gathering, 50 learning-rate warm-up steps followed by cosine decay from $10^{-5}$ to $10^{-6}$, and manual garbage-collection control (`--manual-gc`). Every checkpoint boundary verifies bit-exact 64-rank SHA-256 digests across model weights, routing biases, and sharded optimizer states. Steady-state throughput and matched-hardware cumulative step time are computed over clean post-warmup steps on the primary 64-GPU cluster (excluding one-off cold kernel-compilation steps).

## Appendix C Additional Experimental Results

### C.1. Detailed Performance and Memory Results

Table 13 provides the whole-step speedup for each MXFP8 comparison. Table 14 gives the forward and backward call speedups and peak-memory ratios for each configuration at 32,768 tokens.

<a id="table-13"></a>**Table 13**: Whole-step speedup of our layer over each MXFP8 baseline (baseline time divided by ours). A dash marks an unsupported configuration (Appendix B.1). Public-model shapes and smaller $K$ use 32,768 tokens.

| Cell | Megatron-Core (TE) | PyTorch (TorchAO) | DeepGEMM++ | QuACK++ |
| --- | --- | --- | --- | --- |
| 4,096 tokens | 2.07 | 2.35 | 1.61 | 1.36 |
| 8,192 tokens | 1.79 | 2.23 | 1.52 | 1.36 |
| 16,384 tokens | 1.61 | 2.18 | 1.50 | 1.34 |
| 32,768 tokens | 1.51 | 2.19 | 1.49 | 1.34 |
| 65,536 tokens | 1.43 | 2.25 | 1.42 | 1.28 |
| 98,304 tokens | 1.41 | 2.38 | 1.40 | 1.27 |
| GLM-5.2 | 1.35 | 1.68 | 1.33 | 1.22 |
| Qwen3.5-397B-A17B | 1.60 | 2.12 | 1.44 | 1.29 |
| DeepSeek-V4-Flash | 1.41 | 1.72 | 1.35 | 1.24 |
| Kimi K3 | 1.37 | – | 1.34 | 1.23 |
| Nemotron 3 Ultra | 1.34 | 1.91 | 1.49 | 1.35 |
| $K=8$ | 1.76 | 2.26 | 1.52 | 1.36 |
| $K=16$ | 1.61 | 2.18 | 1.51 | 1.33 |

<a id="table-14"></a>**Table 14**: Forward / backward results at 32,768 tokens for the configurations in Table 12 and the smaller $K$ variants. Call speedup is baseline time divided by ours. Peak memory is our peak divided by the baseline’s peak. A dash marks an unmeasured peak. Table 13 gives whole-step timings.

| | Call speedup | | | Peak memory ratio | |
| --- | --- | --- | --- | --- | --- |
| | Megatron- | | | Megatron- | |
| Configuration | Core (TE) | DeepGEMM++ | QuACK++ | Core (TE) | QuACK++ |
| Main shape | 1.48 / 1.51 | 1.36 / 1.47 | 1.31 / 1.31 | 0.42 / 0.32 | 0.82 / 0.58 |
| GLM-5.2 | 1.25 / 1.33 | 1.16 / 1.26 | 1.13 / 1.14 | 0.62 / 0.41 | 1.00 / 0.71 |
| Qwen3.5-397B-A17B | 1.70 / 1.57 | 1.21 / 1.35 | 1.20 / 1.22 | 0.57 / 0.39 | 1.01 / 0.74 |
| DeepSeek-V4-Flash | 1.41 / 1.40 | 1.16 / 1.28 | 1.15 / 1.17 | 0.62 / 0.41 | 0.96 / 0.66 |
| Kimi K3 | 1.38 / 1.39 | 1.18 / 1.27 | 1.19 / 1.18 | 0.64 / 0.40 | 0.90 / 0.59 |
| Nemotron 3 Ultra | 1.17 / 1.34 | 1.25 / 1.49 | 1.21 / 1.33 | 0.36 / 0.38 | 0.61 / 0.48 |
| Main shape, $K=8$ | 2.18 / 1.70 | 1.35 / 1.46 | 1.27 / 1.28 | – | 0.91 / 0.62 |
| Main shape, $K=16$ | 1.70 / 1.56 | 1.33 / 1.48 | 1.29 / 1.30 | – | 0.87 / 0.60 |

### C.2. Comparison with BF16

Our whole-step speedup over SonicMoE BF16 is 1.24 to 1.80$\times$ (Table 15). Our layer uses 0.42 to 0.61 of the BF16 peak memory within one chunk and 0.24 to 0.35 when multiple chunks are used. Against the FP32 reference in Table 5, SonicMoE BF16 has relative $L_{1}$ errors of 0.0028 to 0.0035 on Gaussian inputs and 0.0024 to 0.0134 on stress inputs. The largest stress-input errors occur in $dX$ and $dW_{\mathrm{gate}}$.

<a id="table-15"></a>**Table 15**: Comparison with SonicMoE BF16. Memory is forward / backward in GiB. The BF16 peak sums weights and other memory. Speedup is BF16 step time divided by MXFP8 step time. Public-model shapes and smaller $K$ use 32,768 tokens. Smaller $K$ has timing only.

| | BF16 layer | | Ours | | Peak ratio | Whole-step |
| --- | --- | --- | --- | --- | --- | --- |
| Configuration | weights | other | weight payloads | peak | ours / BF16 | speedup |
| 4,096 tokens | 7.50 | 1.49 / 1.63 | 3.87 / 3.98 | 4.57 / 4.89 | 0.51 / 0.54 | 1.24 |
| 8,192 tokens | 7.50 | 2.98 / 3.27 | 3.87 / 3.98 | 5.27 / 5.79 | 0.51 / 0.54 | 1.48 |
| 16,384 tokens | 7.50 | 5.95 / 6.53 | 3.87 / 3.98 | 6.66 / 7.59 | 0.50 / 0.55 | 1.65 |
| 32,768 tokens | 7.50 | 11.91 / 13.06 | 3.87 / 3.98 | 9.44 / 11.18 | 0.49 / 0.55 | 1.77 |
| 65,536 tokens | 7.50 | 23.81 / 26.13 | 3.87 / 3.98 | 9.83 / 11.70 | 0.32 / 0.35 | 1.80 |
| 98,304 tokens | 7.50 | 35.72 / 39.19 | 3.87 / 3.98 | 10.22 / 12.22 | 0.24 / 0.27 | 1.78 |
| GLM-5.2 | 18.00 | 7.13 / 7.51 | 9.29 / 9.56 | 13.57 / 15.14 | 0.54 / 0.60 | 1.61 |
| Qwen3.5-397B-A17B | 12.00 | 5.13 / 5.38 | 6.19 / 6.38 | 9.53 / 10.56 | 0.56 / 0.61 | 1.49 |
| DeepSeek-V4-Flash | 12.00 | 4.51 / 4.76 | 6.19 / 6.38 | 8.59 / 9.69 | 0.53 / 0.58 | 1.55 |
| Kimi K3 | 55.13 | 13.17 / 15.92 | 28.45 / 29.29 | 33.96 / 36.90 | 0.50 / 0.52 | 1.49 |
| Nemotron 3 Ultra | 30.00 | 23.77 / 34.96 | 15.48 / 15.94 | 22.06 / 28.66 | 0.42 / 0.45 | 1.74 |
| Main shape, $K=8$ | – | – | – | – | – | 1.46 |
| Main shape, $K=16$ | – | – | – | – | – | 1.64 |

### C.3. Additional Ablation Studies

**Chunking.** Disabling chunking gives forward / backward peaks of 15.01 / 18.37 GiB at 65,536 tokens and 20.58 / 25.56 GiB at 98,304 tokens. These peaks are 5 to 13 GiB higher than with chunking.

**Fused activation replay.** Relative to the two kernels in the prior deployed stack, the fused kernel takes 0.69 to 0.84 of their time across the main shape’s six token counts and 0.84 to 0.96 across the public-model shapes (Table 16). For the peak-memory comparison within our layer, fusion removes the stored $P\times 2n$ preactivation $H$, which uses 5.0 GiB per chunk at the main shape. At 98,304 tokens, the backward peak falls from 24.31 to 12.22 GiB and shifts from the replay to expert aggregation. At GLM-5.2 and Qwen3.5-397B-A17B, expert aggregation sets the peak in both variants, so fusion leaves the peak unchanged.

**Kernel tuning.** The tuned-to-pinned time ratio spans 0.92 to 1.04 across configurations and passes. The throughput figures use the faster choice for each case and pass.

<a id="table-16"></a>**Table 16**: Fused replay ablation. **Peak** is whole-backward memory with our fused $dH$ kernel or our two-kernel replay. **Time ratio** compares the fused kernel with the replay GEMM and first backward kernel from the prior deployed stack, in the same loop and job. Public-model shapes use 32,768 tokens.

| | Peak (GiB) | | |
| --- | --- | --- | --- |
| Cell | $dH$ kernel | two-kernel replay | Time ratio |
| 4,096 tokens | 4.89 | 5.19 | 0.69 |
| 8,192 tokens | 5.79 | 6.38 | 0.77 |
| 16,384 tokens | 7.59 | 8.75 | 0.82 |
| 32,768 tokens | 11.18 | 13.50 | 0.84 |
| 65,536 tokens | 11.70 | 18.91 | 0.84 |
| 98,304 tokens | 12.22 | 24.31 | 0.84 |

### C.4. Additional Numerical Accuracy Results

Table 5 compares our layer with the four MXFP8 baselines listed in Table 10.

**Variation across draws.** Across five Gaussian draws, our errors are within 0.2 % of QuACK++’s. On stress inputs, $dW_{\mathrm{gate}}$ has a larger whole-tensor error in every draw, averaging 0.080 versus 0.063. The gap is more pronounced in small-magnitude rows of $dW_{1}$. At the 99th percentile, row errors are 3.45 versus 1.06 for $dW_{\mathrm{gate}}$ and 1.06 versus 0.43 for $dW_{\mathrm{up}}$. The corresponding ratios across draws are 2.89 to 3.60 and 2.29 to 2.74. For $dX$, the 99th-percentile per-token error ratio is 1.14 to 1.20.

**One-dimensional weight scaling.** Weights affect $dW_{1}=X_{\pi}^{\top}dH$ through $dH$. The backward pass uses $W_{1}$ to replay $H$ and $W_{2}$ to compute $dA^{\prime}$. Standard MXFP8 weight scaling brings $dW_{\mathrm{gate}}$ to QuACK++’s error in each draw, with whole-tensor error 0.062 and 99th-percentile row error 1.06. At the same percentile, row errors for $dW_{\mathrm{up}}$ are 1.3 to 1.4 times QuACK++’s and per-token errors for $dX$ are 1.10 to 1.17 times. We attribute the remaining difference to the $32\times 32$ blocks of $dH$.

**SwiGLU derivative cap.** In a separate stress-input draw, the maximum gate preactivation across configurations ranged from $2.4\times 10^{10}$ to $9.3\times 10^{10}$. With the cap, the relative $L_{1}$ error of $dW_{\mathrm{gate}}$ was 0.070 to 0.124 across eleven configurations. The error of $dX$ was 0.057 to 0.074 except at 8,192 tokens, where the cap lowered it from 3.68 to 0.109.

### C.5. Additional End-to-End Training Results

<a id="fig-15"></a>**Figure 15**: End-to-end loss trajectories as a function of consumed training tokens over 1.05B tokens on (15(a)) FG-OLMoE (8 GPUs, 4,000 steps; validation loss) and (15(b)) Nemotron 3 Super (64 GPUs, 1,000 steps; cumulative mean training loss).Two side-by-side plots with a shared legend comparing BF16 All-to-All, MXFP8 HybridEP, and FacetMoE by consumed training tokens up to 1.05B tokens. All three curves overlap closely on both FG-OLMoE and Nemotron 3 Super.

**Token-indexed convergence and numerical stability.** Figure 15 plots the token-indexed loss trajectories corresponding to the time-to-quality curves in Figure 13. Across all 4,000-step FG-OLMoE runs and 1,000-step Nemotron 3 Super runs, every system completed training with zero NaN/Inf values or skipped iterations and passed full-rank SHA-256 checkpoint-resume digest checks. On FG-OLMoE (Figure 1515(a)), the three systems follow virtually identical trajectories across all 40 validation checkpoints, reaching final losses of 3.0185, 3.0128, and 3.0132; over the second half of training (steps 2,000–4,000), the paired validation-loss difference between FacetMoE and MXFP8 HybridEP averages $+0.0010$ ($+0.0001$ to $+0.0021$), well within single-seed variation, while FacetMoE averages $0.0047$ lower than BF16 All-to-All. After the initial warm-up phase (steps 401–4,000), FacetMoE sustains 48,977 tokens/s/GPU compared with 36,048 tokens/s/GPU for selective MXFP8 HybridEP (1.36×) and 25,217 tokens/s/GPU for BF16 All-to-All (1.94×).

On Nemotron 3 Super, prior to the 64-GPU runs we verified FacetMoE’s LatentMoE layer (windowed Tensor Core router, MXFP8 latent AllGather–ReduceScatter, and producer-fused squared-ReLU MXFP8 kernels with fused backward replay) against a distributed FP32 reference on Layer 1 of the pretrained checkpoint across eight GPUs, achieving 100.0% Top-22 expert-selection agreement and relative $L_{2}$ errors of 1.15% on layer outputs and 2.91% on input gradients (0.29% on the BF16 evaluation path). During the 1,000-step 64-GPU training runs (Figure 1515(b)), all three systems track identical cumulative training-loss dynamics from 1.705 down to 1.679. Across all ten 100-step paired BF16 validation checkpoints (10,240 distinct 4,096-token sequences), FacetMoE’s validation loss remains within $[-0.00008,+0.00013]$ of BF16 All-to-All (mean $+0.00006$) and averages $0.00005$ lower than MXFP8 HybridEP over steps 500–1,000 (1.6711 vs. 1.6709 and 1.6712 on the step-1,000 validation shard, and 1.6845 vs. 1.6844 and 1.6845 on the full-reset validation set).

<a id="table-17"></a>**Table 17**: FG-OLMoE short-run end-to-end training throughput and peak device memory on an eight-GPU node at 32,768 tokens per GPU ($\mathrm{MBS}=8$, $\mathrm{GBS}=64$, steps 21–120). Throughput is the mean $\pm$ population standard deviation over three runs.

| | Throughput | Peak memory |
| --- | --- | --- |
| System | (tokens/s/GPU) | (GiB) |
| BF16 A2A (selective) | $23{,}537\pm 77$ | 197.5 |
| MXFP8 A2A (selective) | $22{,}252\pm 64$ | 180.7 |
| MXFP8 AG–RS (selective) | $29{,}563\pm 123$ | 164.2 |
| MXFP8 HybridEP (full) | $27{,}980\pm 17$ | 91.6 |
| MXFP8 HybridEP (selective) | $33{,}070\pm 67$ | 141.2 |
| **FacetMoE (ours)** | $\mathbf{46{,}980\pm 168}$ | **63.6** |

<a id="table-18"></a>**Table 18**: FG-OLMoE end-to-end throughput (tokens/s/GPU) and peak device memory (GiB) across microbatch sizes on the same eight-GPU node at fixed $\mathrm{GBS}=64$ (*sel.* denotes selective checkpointing).

| | Microbatch size ($\mathrm{MBS}$) | | | |
| --- | --- | --- | --- | --- |
| System | 1 | 2 | 4 | 8 |
| *Throughput (tokens/s/GPU)* | | | | |
| BF16 A2A (sel.) | 5,480 | 9,883 | 16,881 | 23,537 |
| MXFP8 HybridEP (full) | 7,677 | 13,855 | 22,908 | 27,980 |
| MXFP8 HybridEP (sel.) | 9,220 | 16,149 | 26,293 | 33,070 |
| **FacetMoE (ours)** | **10,124** | **19,621** | **33,986** | **46,980** |
| *Peak device memory (GiB)* | | | | |
| BF16 A2A (sel.) | 48.2 | 70.3 | 109.1 | 197.5 |
| MXFP8 HybridEP (full) | 33.6 | 40.9 | 56.4 | 91.6 |
| MXFP8 HybridEP (sel.) | 40.5 | 54.7 | 83.7 | 141.2 |
| **FacetMoE (ours)** | **30.0** | **35.0** | **44.4** | **63.6** |

**FG-OLMoE dispatcher, recomputation, and microbatch sweeps.** Table 17 compares all six FG-OLMoE configurations at $\mathrm{MBS}=8$ (32,768 tokens per GPU), including both full MoE-layer recomputation (*full*, matching the checkpointing granularity of Section 4.5 and FacetMoE) and Megatron-Core’s selective expert-activation recomputation (*selective*). FacetMoE achieves $46{,}980\pm 168$ tokens/s/GPU at 63.6 GiB peak device memory—delivering 2.00×, 1.68×, and 1.42× speedups and 67.8%, 30.6%, and 55.0% memory reductions over BF16 All-to-All, full-recompute MXFP8 HybridEP, and selective MXFP8 HybridEP, respectively. Among Megatron-Core’s MXFP8 dispatchers, AllGather–ReduceScatter outperforms All-to-All by 1.33× ($29{,}563$ vs. $22{,}252$ tokens/s/GPU), confirming that dense collectives outperform sparse All-to-All under Top-32 routing. Table 18 sweeps $\mathrm{MBS}\in\{1,2,4,8\}$ at fixed $\mathrm{GBS}=64$: even at $\mathrm{MBS}=1$ where eight gradient-accumulation microbatches expose host dispatch overhead, FacetMoE outperforms full and selective MXFP8 HybridEP by 1.32× and 1.10× (1.85× over BF16 All-to-All) at 30.0 GiB. Under an 80 GiB per-GPU device-memory budget—where selective and full-recompute MXFP8 HybridEP are limited to $\mathrm{MBS}=2$ (16,149 tokens/s/GPU) and $\mathrm{MBS}=4$ (22,908 tokens/s/GPU), respectively—FacetMoE sustains $\mathrm{MBS}=8$ at 63.6 GiB, yielding 2.91× and 2.05× higher reachable training throughput.

**Nemotron 3 Super throughput and dispatcher breakdown.** Under matched manual garbage-collection control in the 1,000-step 64-GPU runs, FacetMoE achieves 2,891 tokens/s/GPU (5.65 s median step time), outperforming BF16 All-to-All (2,149 tokens/s/GPU, 7.60 s) by 1.35× and selective MXFP8 HybridEP (2,097 tokens/s/GPU, 7.79 s) by 1.38×. Table 19 further compares all five dispatchers over 120 steps on the same 64-GPU cluster under default Python garbage collection. MXFP8 AllGather–ReduceScatter continues to outperform MXFP8 All-to-All under both whole-window and 10th-percentile pure-GPU step throughput, whereas switching BF16 All-to-All to unfused MXFP8 All-to-All reduces window throughput by 11.8% and adds 11.1 GiB of device memory. At $\mathrm{MBS}=1$, each local expert receives only $\sim$1,408 tokens across narrow $1{,}024\times 2{,}688$ projections while latent compression already shrinks intra-node dispatch volume by 4×; discrete block-scaled quantization, 32-row alignment padding, host metadata synchronization, and dual-layout FP8 weight caching in the baseline stack therefore outweigh raw MXFP8 GEMM savings and offset HybridEP’s communication gains (leaving MXFP8 HybridEP 2.4% slower and 9.2 GiB heavier than BF16 All-to-All under `--manual-gc`). By combining pre-routing MXFP8 latent multicast, epilogue-fused squared-ReLU quantization, and on-chip activation replay, FacetMoE eliminates these overheads and lowers 64-GPU peak device memory to 131.1 GiB—making it the only evaluated system that fits $\mathrm{PP}=2$ training within a 141 GiB per-GPU memory budget.

<a id="table-19"></a>**Table 19**: Five-system 120-step comparison on Nemotron 3 Super (120B-A12B) across 64 GPUs ($\mathrm{PP}=2$, $\mathrm{EP}=8$, $\mathrm{DP}=32$, $\mathrm{MBS}=1$, $\mathrm{GBS}=256$) under default Python GC. Window and $p_{10}$ report steps 21–120 throughput and 10th-percentile pure-GPU step throughput (tokens/s/GPU); Alloc. and Device report PyTorch allocated and NVML device peak memory (GiB).

| System | Window | $p_{10}$ | Alloc. | Device | Val. loss |
| --- | --- | --- | --- | --- | --- |
| BF16 A2A (sel.) | 1,728 | 2,097 | 145.0 | 158.3 | 1.6867 |
| MXFP8 A2A (sel.) | 1,523 | 1,907 | 155.9 | 169.4 | 1.6866 |
| MXFP8 AG–RS (sel.) | 1,576 | 2,014 | 156.4 | 166.7 | 1.6867 |
| MXFP8 HybridEP (sel.) | 1,756 | 2,110 | 155.8 | 167.0 | 1.6867 |
| **FacetMoE (ours)** | **2,214** | **2,896** | **120.1** | **130.5** | **1.6866** |
