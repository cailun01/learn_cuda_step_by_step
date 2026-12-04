# MiniMax-M4: Scaling Model Intelligence Under Compute Constraints

MiniMax $^{1}$

We present MiniMax-M4, an open-weight, natively multimodal Mixture-of-Experts (MoE) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window. To continue scaling model intelligence, we maximize compute efficiency through deep model–system co-design while expanding our usable compute capacity across a broader range of accelerators. Through hardware-aware model design, we push training and inference workloads to the hardware power wall, achieving high compute utilization. To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. Building on these foundations, we adopt a scale-out-then-scale-in strategy to scale the compute devoted to reinforcement learning (RL): we scale out across multiple clusters, collaborating with domain experts to train specialized models in parallel, and then scale in by consolidating their capabilities into a single unified model via multi-teacher on-policy distillation (MOPD). Evaluations show that M4 advances the intelligence frontier of open-weight models, demonstrating competitive performance on long-horizon coding and agentic tasks. At the same time, it delivers high inference efficiency—on the Ascend 950DT accelerator, M4 achieves higher throughput and lower latency than many smaller open-weight models running on GB300.

<div style="text-align: center;"><div style="text-align: center;">a Performance Across Core Agentic Benchmarks M4 (Ours, Open-Weight) Open-Weight Peers Proprietary Peers</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_125_872_332_1055.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2F66dc9c40100fd3e6d6ae712e608a82de69e9f62712825145bc68d10ba92eac92" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_341_860_547_1055.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2Faf491482ef07e633ddbdf89ad35226cf6c328bf94b4dbcae3c3b1f987f645f69" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_561_873_765_1058.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2F1bf74307fcfb435c0b329da555cfed8e2994089e3c04d429a9d08df127e1b58f" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_125_1075_330_1259.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2F4964207a2b467cebcc1bd08513f7485f1c6e2ee9e1bca9e2ba45aa7eb363eb99" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_343_1075_548_1259.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2Ffa01cfa3f1526626a712d2e0ec9456bf4120b1e001c3dd940321aa962693a4f9" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_561_1072_766_1259.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2Fb60a9c27652fc863838e62dae17f89c54e03d8d41963b0804794228cd8628dd9" alt="Image" width="17%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_0/imgs/img_in_chart_box_774_810_1068_1259.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A24Z%2F-1%2F%2F9cd44b76f61e70d8fa4184e5e4a88a758104bd87626ed793d2719e070481c3a0" alt="Image" width="24%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 1 | Overview of MiniMax-M4 agentic performance and serving efficiency. (a) M4 sets a new open-weight state of the art across six core agentic benchmarks, closely approaching frontier proprietary models and surpassing them in certain domains. (b) Our architecture enables the 2.7T M4 on Huawei Ascend 950DT to match smaller peer models on NVIDIA's flagship GPUs. With 0.50× GB300's HBM capacity/bandwidth and 0.13× its FP4 peak computation (inset), M4 reaches 1,589 tps/chip at 100 tps/user, matching GB300 peers and beating all GB200 baselines $^{2}$.</div> </div>

## Contents

1 Introduction 3    
2 Architecture 4    
2.1 MiniMax Sparse Attention 2 (MSA2) ..... 4    
2.2 Multimodal Architecture ..... 7    
2.3 Muon Optimizer ..... 9    
2.4 Additional Architectural Details ..... 9    
3 General Infrastructures 11    
3.1 System Design for MSA2 ..... 11    
3.2 Training Infrastructure ..... 14    
3.3 Inference Framework ..... 20    
4 Pre-Training 26    
4.1 Data Construction ..... 26    
4.2 Training Setups ..... 27    
5 Mid-Training 27    
5.1 Data Construction ..... 27    
5.2 Training Recipe ..... 28    
6 Post-Training 29    
6.1 MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis ..... 30    
6.2 Domain-Specialized Reinforcement Learning ..... 34    
6.3 Multi-Teacher On-Policy Distillation ..... 39    
6.4 Forge: Robust and High-Efficiency Post-Training Infrastructure ..... 43    
6.5 Standard Benchmark Evaluation ..... 54    
6.6 Performance on Real-World Tasks ..... 57    
7 Conclusion, Limitations, and Future Directions 64    
Appendix 75

## 1. Introduction

Recent advances in large language models (LLMs) have ushered in an era of long-horizon agents (Anthropic, 2026b; OpenAI, 2026b). Driving this progress, scaling both model size and compute across pre-training, mid-training, and post-training continues to accelerate (OpenAI, 2026c), raising the ceiling of intelligence ever higher. Scaling both model size and reinforcement learning (RL) remains critical for pushing generalization and peak performance in specialized domains to their limits. However, this poses a new challenge for compute scale. Moreover, inference accounts for a growing share of compute throughout model development, making inference efficiency a central priority. Together, these realities motivate a dual objective: pushing the boundaries of open intelligence while maximizing the intelligence gained per unit of compute across both training and inference.

To this end, we seek to alleviate compute bottlenecks across heterogeneous compute pools, harnessing diverse accelerators to speed up model development and support production-scale deployment. Accordingly, when designing large-parameter models, we need to simultaneously preserve high training and inference efficiency across a broad range of hardware configurations. However, many accelerators have limited HBM capacity. Meanwhile, in long-horizon agent workloads, each active request accumulates a progressively larger KV cache as its trajectory grows, reducing the number of requests that fit in HBM and limiting request concurrency. Larger models exacerbate this problem: their weights consume more HBM, leaving even less memory for active requests and further constraining serving throughput. This bottleneck impedes not only online serving, but also rollouts during model development.

To overcome this challenge, we introduce MiniMax-M4, developed through a co-design effort that jointly optimizes model quality, inference latency, deployment cost, and hardware utilization during training. Specifically, to mitigate the HBM bottleneck across diverse hardware configurations, we design MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. To further alleviate compute bottlenecks, we adopt a highly sparse, long-context-efficient architecture that accounts for module-level operator efficiency across diverse workloads and precision settings. Alongside this architecture, we build a complete training and inference stack that drives most execution scenarios to the accelerator power wall, enabling us to fully utilize available compute.

We pre-train M4 on a large-scale multimodal corpus, applying sparse attention from scratch at a 24K sequence length. Mid-training then proceeds in three stages: the first two stages extend the context window to 192K and then to 1M tokens while introducing curated agentic trajectories at scale to smoothly bridge pre-training and post-training distributions, and the third stage performs supervised fine-tuning (SFT) on a trajectory-dominated mixture to cold-start the policy. For post-training, we adopt a scale-out-then-scale-in strategy: we first train 28 domain-specialized RL experts in parallel across multiple clusters, followed by multi-teacher on-policy distillation (MOPD) (Ma et al., 2026) to consolidate them into a single model. In terms of compute allocation, mid-training and RL amount to 20% and 21% of the pre-training compute budget, respectively. Training remained stable throughout, with no loss spikes, and the model continued to gain capabilities across all stages—most notably during RL—without clear signs of saturation.

So far, M4 has delivered broad advances in coding and agentic capabilities:

- Agentic Coding. M4 delivers functionally correct and maintainable solutions, from everyday issue resolution to end-to-end application development, with strong performance on FrontierCode-AA 2.0, ProgramBench, and Vibe Code Bench. Its capabilities also extend to design, as demonstrated on Code Arena (WebDev Overall) and Design Arena (HTML). Beyond web interfaces and SVG, M4 uses code as a unified interface to produce complex artifacts across 3D modeling, game development, and video generation.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_3/imgs/img_in_image_box_125_167_1059_516.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A25Z%2F-1%2F%2Fe7d21a2f97b0cdc34f61f5c56733dc52224dabddd07b5ccde49ee3e76319dfc4" alt="Image" width="78%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//beb03d8b-abc3-4bf2-be57-cc0f91707277/markdown_3/imgs/img_in_chart_box_702_173_1058_510.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A25Z%2F-1%2F%2F92372d1036a75f8739e65459c83b61b38c6e3a5fc49e58c50adde11e33910705" alt="Image" width="29%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 2 | Overview of MiniMax-M4 post-training and RL scaling. Left: Built upon model–system–hardware co-design, post-training scales out 28 domain-specialized RL experts across multiple domains and scales in via multi-teacher on-policy distillation (MOPD) into a single model with frontier coding and agency at low latency and high throughput. Right: Scaling up RL compute from small-to large-scale regimes yields non-saturating gains on the Composite Benchmark Index, with ongoing training (dashed arrow and shaded band) projecting continued scaling into the unexplored compute regime.</div> </div>

- Research & Systems Engineering. M4 combines deep reasoning, strategic planning, and long-horizon execution to tackle complex research and systems engineering tasks. Its performance on Posttrain Bench v1.2, Terminal Bench Science, and RSI-Infra Bench complements broader improvements across data processing, model training, kernel optimization, and challenging terminal-based workflows.

- General Agent Capabilities. M4 demonstrates strong performance on Agent Arena and OS-World v2.1, with improved adaptability and tool-use accuracy in complex agent environments. It delivers higher-quality outputs across knowledge-work tasks and reliably executes long-horizon desktop workflows across multiple applications, combining GUI interaction with tool use.

- Finance & Business. M4 applies its agentic capabilities to specialized financial and business workflows, with strong performance on Finance Agent v2, Frontier Finance, and Banker Tool Bench, as well as Tax Agent Bench and YC-Bench.

As shown in Figure 2, through the co-design of systems, model architectures, data, and algorithms, we can efficiently leverage a diverse set of accelerators for model development, while continuing to push the RL scaling frontier and hence the model intelligence.

## 2. Architecture

### 2.1. MiniMax Sparse Attention 2 (MSA2)

M4 employs MSA2 (Lai et al., 2026b) across all attention layers (Figure 3). MSA2 retains the two-branch paradigm of MSA (Lai et al., 2026a), where a lightweight Index Branch scores the causal context at block granularity to select a sparse subset of key-value blocks, and a Main Branch computes exact softmax attention over the selected tokens. To overcome the KV-cache capacity, kernel arithmetic intensity, and long-context indexing bottlenecks of MSA, MSA2 introduces four architectural advances: (1) shared-KV Multi-Query Attention (MQA) (Shazeer, 2019) with rotary-free values, (2) fine-grained block-sparse attention, (3) a compressed multi-head indexer, and (4) indexer lookahead. We formulate MSA2 below and defer the roofline analyses and system co-design to Section 3.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//d027d7b6-bdb5-4803-a1d5-475c15fbaef0/markdown_0/imgs/img_in_image_box_160_196_1030_758.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A27Z%2F-1%2F%2F49b4ac5f57b704bc6025143104f2bbaf64e794ee3205ec970f5f34cfd87d9fd4" alt="Image" width="73%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 3 | Overview of M4 architecture. Text embeddings and MiniMax ViT features are processed by stacked MSA2 and MoE layers. For $n \geq 2$, the Main Branch performs sparse attention on $x_n$, while the lookahead Index Branch uses $x'_{n-2}$, compresses index keys by $4\times$, and selects top- $k$ attention blocks. The MoE router combines shared and routed experts, routing each text token to its selected experts and applying block-wise expert-choice routing to visual tokens.</div> </div>

Shared-KV MQA and Rotary-Free Values. The Main Branch of MSA2 adopts MQA with $H_q = 128$ query heads sharing a single key-value head ( $H_{kv} = 1$), where each token caches one shared vector $c_j \in \mathbb{R}^{d_h}$ of dimension $d_h = 256$ per layer for both key and value. Concentrating 128 query heads onto a single shared vector reduces the per-token KV footprint by $4\times$ relative to MSA while raising kernel arithmetic intensity by over an order of magnitude, amortizing softmax overhead, and reducing global gradient-accumulation traffic in the backward pass (Section 3.1). Rotary Position Embedding (RoPE) (Su et al., 2023) is applied to $d_R = 64$ dimensions of each head, partitioning $c_j$ into rotary and non-rotary subspaces $c_j^R \in \mathbb{R}^{d_R}$ and $c_j^N \in \mathbb{R}^{d_h-d_R}$:

$$
\boldsymbol{c}_{j}=[\boldsymbol{c}_{j}^{R};\boldsymbol{c}_{j}^{N}],~\boldsymbol{k}_{j}=[R_{j}\boldsymbol{c}_{j}^{R};\boldsymbol{c}_{j}^{N}],~\boldsymbol{v}_{j}=\boldsymbol{c}_{j}^{N}\in\mathbb{R}^{d_{h}-d_{R}},
$$

where $R_{j}$ denotes the rotary transformation at position j. If the value instead reused the full rotated vector $k_{j}$, the attention output would inherit absolute positional information; DeepSeek-V4 (DeepSeek-AI, 2026a) cancels this term via VO-RoPE (Su, 2025) by inversely rotating the output rotary subspace. Such cancellation holds only in exact arithmetic: when intermediate representations are stored in BF16 or FP8 between the two rotations, outlier channels within a rotary pair cause irreversible rounding errors, particularly on self-attended positions (j = i) where trailing-token value gradients suffer severe relative error. Restricting $v_j$ to the 192 non-rotary dimensions avoids any inverse rotation while retaining the full 256-dimensional key without increasing the shared-KV footprint.

Fine-Grained Block-Sparse Attention. The causal context is partitioned into contiguous blocks $\mathcal{B}_b$ of $B_k$ tokens. For each query token $i$, the Index Branch selects a set $\mathcal{A}_i$ of $k$ blocks shared across all $H_q$ query heads, and the Main Branch computes exact softmax attention over the selected tokens:

$$
\mathbf{o}_{h,i}=\sum_{j\in S_{i}}\operatorname{softmax}_{j\in S_{i}}\left(\frac{\langle\mathbf{q}_{h,i},\mathbf{k}_{j}\rangle}{\sqrt{d_{h}}}\right)\mathbf{v}_{j},~\mathcal{S}_{i}=\left\{j:j\leq i,~j\in\bigcup_{b\in\mathcal{A}_{i}}\mathcal{B}_{b}\right\},
$$

where $q_{h,i} \in \mathbb{R}^{d_h}$ is the $h$-th query head after per-head normalization and partial RoPE, and the $H_q$ head outputs are concatenated and projected back to the hidden size. Whereas MSA relied on large blocks ( $B_k = 128$, $k = 16$) to sustain kernel arithmetic intensity (Lai et al., 2026a), shared-KV MQA achieves high compute density across the query-head dimension independently of the block size. This decoupling allows MSA2 to set $B_k = 16$ and $k = 128$, retaining the 2,048-token attention budget at an $8\times$ finer selection granularity to capture dispersed relevant tokens more precisely. Conversely, compared with token-level selection ( $B_k = 1$), retaining a 16-token block avoids severe indexing and I/O fragmentation: it substantially shrinks the candidate pool and index bit-width for long-context top- $k$ selection, while ensuring contiguous memory segments that align with hardware transfer granularities across both HBM and offloaded SSD storage (Sections 3.1 and 3.3).

Compressed Multi-Head Indexer. Because all 128 query heads share one block selection $\mathcal{A}_i$, the Index Branch uses $H_I = 16$ index query heads alongside a single index key head of dimension $d_I = 128$ to capture diverse retrieval patterns across heads. Given the indexer input $\mathbf{x}^I$ (specified in Equation 6), index queries and keys are projected as

$$
[\boldsymbol{q}_{1,i}^{I};\dots;\boldsymbol{q}_{H_{I},i}^{I}]=\operatorname{RoPE}(\operatorname{Norm}(\boldsymbol{W}^{IQ}\boldsymbol{x}_{i}^{I})),\quad\boldsymbol{k}_{j}^{I}=\operatorname{RoPE}(\operatorname{Norm}(\boldsymbol{W}^{IK}\boldsymbol{x}_{j}^{I})),
$$

with RoPE applied to $d_R = 64$ of the $d_I$ dimensions. Since full-context indexing still grows quadratically in computation, MSA2 applies key-sequence compression (DeepSeek-AI, 2026a; Qiu et al., 2026), pooling each window $\mathcal{W}$ of four consecutive index keys within a document into one representative key via a learned per-layer query $\hat{q} \in \mathbb{R}^{d_I}$:

$$
\bar{\pmb{k}}_{\mathcal{W}}^{I}=\sum_{j\in\mathcal{W}}w_{j}\pmb{k}_{j}^{I},\qquad w_{j}=\frac{\exp\left(\hat{\pmb{q}}^{\top}\pmb{k}_{j}^{I}/\sqrt{d_{I}}\right)}{\sum_{t\in\mathcal{W}}\exp\left(\hat{\pmb{q}}^{\top}\pmb{k}_{t}^{I}/\sqrt{d_{I}}\right)},
$$

which reduces both indexer computation and key-cache storage by 4× (leaving four compressed keys per 16-token block) while the Main Branch attends to uncompressed keys and values. Each candidate block b is then scored by the maximum scaled dot product over index heads and compressed windows, and the top-k blocks are selected:

$$
\mathrm{score}(i,b)=\max_{h\leq H_{I}}\max_{\mathcal{W}\subseteq\mathcal{B}_{b}}\frac{\langle\mathbf{q}_{h,i}^{I},\bar{\mathbf{k}}_{\mathcal{W}}^{I}\rangle}{\sqrt{d_{I}}},\qquad\mathcal{A}_{i}=\mathrm{TopK}_{b}(\mathrm{score}(i,b),k),
$$

where the first block of the sequence and the local blocks of the query are always included in A_i. Inference scoring thus relies solely on matrix multiplications and max reductions without exponential evaluations. During training, the Index Branch is detached from the backbone and optimized with a KL loss that aligns each index head with the averaged attention distribution of its group of $H_{q}/H_{I} = 8$ query heads over the selected tokens.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//d027d7b6-bdb5-4803-a1d5-475c15fbaef0/markdown_2/imgs/img_in_image_box_130_183_1061_600.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A28Z%2F-1%2F%2Fc81bc9ff0a1c3b127be3b047da3a9a9ccb03cfecf7fadbd96ae0d6eb3373fe28" alt="Image" width="78%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 4 | Vision pathway of M4. Images and video frames are resized to multiples of 28 pixels, grouped into $2\times14\times14$ spatio-temporal patches, encoded by a 32-layer ViT with 3D RoPE, projected and merged $2\times2$ into language-model tokens, and interleaved with text.</div> </div>

Indexer Lookahead. To move index scoring and offloaded KV-block transfers off the decoding critical path, MSA2 computes the block selection for layer n at layer n - m, with a lookahead distance of m = 2. For layer n ≥ m, the Index Branch takes the residual stream $x'_{n-m}$ of layer n - m after its attention block and before its MoE block:

$$
\boldsymbol{x}_{n}^{I}=\left\{\begin{array}{ll}\mathrm{RMSNorm}_{n}(\boldsymbol{x}_{n-m}^{\prime}),&n\geq m,\\\mathrm{RMSNorm}_{n}(\boldsymbol{x}_{n}),&n<m,\end{array}\right.
$$

where RMSNorm $_n$ is the attention-input normalization of layer $n$. Layer $n$ retains its own indexer parameters ( $\mathbf{W}^{IQ}$, $\mathbf{W}^{IK}$, normalizations, and $\hat{q}$) and still feeds $\mathbf{x}_n$ to the Main Branch, while the first $m$ layers ( $n < m$) use their own attention inputs without lookahead. Tapping the pre-MoE state $\mathbf{x}'_{n-2}$ provides a scheduling window of two MoE blocks and one attention block to overlap indexer computation with expert-parallel communication and asynchronously prefetch selected KV blocks from host memory or SSDs (Figure 11).

### 2.2. Multimodal Architecture

M4 is a native multimodal model jointly trained on text, images, and videos from the outset of pre-training. Its visual pathway processes images and videos within a unified spatiotemporal framework. It supports dynamic input resolutions, uses a Vision Transformer (ViT) with cross-frame attention and 3D rotary position embeddings, and compresses visual tokens along both spatial and temporal dimensions. The resulting continuous visual embeddings are interleaved with text embeddings in a single input sequence and processed by a shared backbone (Figure 4).

Dynamic-Resolution Input. We support dynamic-resolution inputs for images and videos. During training, each image or sampled video frame is resized to approximately preserve its aspect ratio, subject to a data-source-specific maximum pixel budget. The resized height and width are aligned to multiples of 28 pixels, corresponding to the $14 \times 14$ patch size and the $2 \times 2$ spatial merge window.

Vision Encoder. Our MiniMax ViT follows the backbone dimensions of ViT-H (Dosovitskiy et al., 2021) and contains approximately 631M parameters. Its Transformer blocks use GELU feed-forward layers, with pre-LayerNorm and residual connections around both the attention and feed-forward sublayers. The linear projections in both sublayers include biases. The encoder uses neither absolute positional embeddings nor a class token. Self-attention is bidirectional within each visual segment. Each image forms one segment, while videos are partitioned into segments containing at most $F_{\max} = 4$ compressed frames, corresponding to at most 8 sampled input frames. A video segment also does not cross boundaries with text or images. All patches within a segment attend jointly across spatial locations and temporal groups, enabling cross-frame interactions while preventing attention across segment boundaries. For frames sharing a resized resolution of $H \times W$, each segment contains at most $F_{\max}(H/14)(W/14)$ encoder patches. Segments are packed with explicit boundaries and processed using variable-length attention, allowing different resolutions and frame counts within the same batch.

3D Rotary Position Embedding. Each encoder patch is assigned a coordinate (t, h, w), where h and w denote its spatial indices on the 14-pixel patch grid, and t denotes the index of its compressed frame within the visual segment. Static images use t = 0, while video segments use consecutive temporal indices starting from zero. We apply RoPE to queries and keys along the temporal, height, and width axes. Within each 80-dimensional attention head, 26 rotary dimensions are allocated to each axis, while the remaining 2 dimensions are left unchanged. Each axis uses the frequencies

$$
\theta_{j}=10000^{-2j/26},\qquad j=0,\ldots,12,
$$

with rotation angles $t\theta_j$, $h\theta_j$, and $w\theta_j$ for the corresponding coordinate axes. This formulation makes the positional contribution to query-key interactions depend on relative temporal and spatial offsets. Computing rotations directly from grid coordinates supports variable resolutions and aspect ratios without interpolating learned positional embeddings. Temporal indices restart at each segment boundary, while cross-segment ordering is preserved through the placement of visual embeddings in the language-model input sequence.

Spatio-Temporal Token Compression. Temporal compression takes place at the encoder input. Within each video segment, we group consecutive sampled frames into pairs, repeating the final frame if the frame count is odd. For a static image, we form a pair from two copies of the image. At each spatial patch location, we flatten the RGB values in the $2 \times 14 \times 14$ spatiotemporal volume and apply a bias-free linear projection. This projection is equivalent to a 3D convolution with kernel size and stride $2 \times 14 \times 14$. The encoder represents each frame pair as a single grid of patch embeddings, which we call a compressed frame. Spatial compression takes place at the encoder output. Patches are serialized in $(t, h_{\mathrm{blk}}, w_{\mathrm{blk}}, h_m, w_m)$ order, where $(h_m, w_m)$ indexes a position within a $2 \times 2$ merge window. The four outputs for each window are therefore consecutive. A GELU MLP projects each encoder output $\mathbf{h}_i$ to the language-model width. We concatenate the four projected vectors and fuse them with a second GELU MLP, giving

$$
\mathbf{z}_{i}=\mathrm{MLP}_{\mathrm{proj}}(\mathbf{h}_{i}),\qquad\mathbf{e}_{m}=\mathrm{MLP}_{\mathrm{merge}}([\mathbf{z}_{4m},\dots,\mathbf{z}_{4m+3}]).
$$

Each fused embedding corresponds to a 28 × 28 input region in an image or the same region across two video frames. Relative to one token per 14 × 14 patch per input frame, this gives a 4× reduction for images and an 8× reduction for full video frame pairs. In the decoder sequence, the fused embeddings fill the visual placeholder positions in order. Image boundary special tokens delimit the visual token sequence of each image or compressed video frame. We omit textual video timestamps during pretraining. The decoder applies its standard 1D RoPE across the full sequence, including visual segments and intervening text.

### 2.3. Muon Optimizer

We use Muon (Jordan et al., 2024) throughout training, adapting its update scaling, parameter selection, and matrix orthogonalization to our training setup. These adaptations ensure stable updates across the model's heterogeneous parameter groups and yield stronger downstream performance.

Update Scaling and Attention Stability. We scale the orthogonalized update for each $m \times n$ matrix by $0.2\sqrt{\max(m,n)}$ (Liu et al., 2025). This targets the update root-mean-square (RMS) magnitude of approximately 0.2 observed for our AdamW (Loshchilov and Hutter, 2019) parameters, facilitating hyperparameter tuning. We combine Muon with per-head QK-Norm (Henry et al., 2020) to normalize query and key magnitudes.

Parameter Selection. Muon updates all two-dimensional matrix parameters except embeddings, the language-model heads, and ViT parameters. These exceptions and non-matrix parameters use AdamW. We initialize M4's vision encoder with a ViT pretrained using AdamW. During pretraining, we retain AdamW for the ViT, as switching to Muon degrades downstream performance.

Semantic Matrix Boundaries. We separate the QKV projections by head, MLP fc1 into gate and up projections, MTP embedding-hidden fusion projection into embedding projection and hidden projection, and the MSA2 index-query projection by head. Each block is orthogonalized and rescaled using its own dimensions before being reassembled.

Small singular values. Even with 10 Polar Express iterations (Amsel et al., 2026) under TF32, the update RMS in a few early and late layers remains substantially below 0.2. Their momentum matrices contain very small normalized singular values that the iteration does not bring sufficiently close to 1. We develop a 10-step Newton-Schulz schedule (Table 3 in Appendix C) that amplifies these smaller singular values while retaining comparable accuracy near 1. Figure 5 compares this schedule with Polar Express and the hybrid schedule used in DeepSeek-V4 (DeepSeek-AI, 2026a). The new schedule maps normalized singular values as small as $10^{-5}$ close to 1 and brings the observed update RMS of all Muon parameters close to 0.2.

### 2.4. Additional Architectural Details

#### 2.4.1. Modality-Separated MoE Load Balancing

Text Routing and Stateful Load Balancing. For text tokens, M4 uses per-expert routing biases to balance expert loads (Wang et al., 2024). Let $s_{i,e} = \sigma(\ell_{i,e})$ denote the bias-free affinity of token i for expert e. The router selects k experts according to the bias-adjusted scores $s_{i,e} + b_{e}$, while the routing weights are computed by renormalizing the bias-free scores over the selected experts:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//488f561f-c8a8-4580-973b-d4eefd2eae69/markdown_1/imgs/img_in_chart_box_155_186_1049_472.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2Fbc702ab8a5ce370b3ad24d22a194ab7abbeb3b438a45c9c70379cad155503cf4" alt="Image" width="75%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 5 | Left: the M4 schedule maps singular values as small as 10$^{-5}$ close to 1. Right: precision around one is similar for all three schedules under TF32.</div> </div>

$$
\mathcal{E}_{i}=\mathrm{TopK}_{e}(s_{i,e}+b_{e},k),\qquad g_{i,e}=\gamma\frac{s_{i,e}}{\sum_{e^{\prime}\in\mathcal{E}_{i}}s_{i,e^{\prime}}},\quad e\in\mathcal{E}_{i}.
$$

We further regulate the update magnitude of b_e using a bounded signed imbalance counter. If the imbalance persists in the same direction across consecutive steps, the counter increases and the update step grows up to a preset cap. When the direction reverses, we apply a corrective update and reset the counter.

Block-Wise Expert Choice for Vision. The similarity among visual tokens can cause them to share routing destinations and concentrate on a small subset of experts, creating expert hotspots, especially during long-context training. We address this issue through block-wise expert-choice routing, which bounds each expert's visual load while avoiding causal leakage. A visual block B is defined as a maximal contiguous span of visual tokens. Within each block, every expert independently selects the CB tokens with the highest bias-free affinity scores. The selected scores are normalized over experts for each token:

$$
c_{\mathcal{B}}=\operatorname*{min}\left(\left\lceil\frac{k|\mathcal{B}|}{E}\right\rceil,|\mathcal{B}|\right),\quad\mathcal{S}_{e}=\operatorname{TopK}_{i\in\mathcal{B}}\big(s_{i,e},c_{\mathcal{B}}\big),\quad g_{i,e}^{\mathrm{EC}}=\gamma\frac{s_{i,e}}{\sum_{e^{\prime}:i\in\mathcal{S}_{e^{\prime}}}s_{i,e^{\prime}}},\quad i\in\mathcal{S}_{e}.
$$

Gates for unselected token–expert pairs are zero. To prevent visual token distributions from perturbing the text routing state, only text tokens contribute to the expert load statistics that drive the bias update b_e and the auxiliary load-balancing loss.

#### 2.4.2. Quantization Aware Training

We apply quantization-aware training (QAT) starting from the 1M-token mid-training stage and continuing through SFT and RL. Training forward passes, RL rollouts, and inference deployment share the same quantization scheme, allowing the model to adapt to low-precision computation throughout these stages. Linear transformations in routed MoE experts use block-scaled FP4 quantization. We use one-dimensional (1D) block-wise quantization without randomized Hadamard transforms. Supported non-routed-expert linears in the FP8 scope include attention projections and shared-expert linears. For FP4 linears, per-token scaling and FP4 packing are fused to avoid intermediate memory traffic. Linear layers execute BF16 backward GEMMs using dequantized forward operands. This keeps backward computation consistent with the quantized forward pass. Sparse attention uses FP8 E4M3 qkv without block scaling. Both indexer queries and keys undergo block-scaled FP4 quantization. Their dequantized representations are used for BF16 score computation, exposing sparse selection to index quantization error during training. For the value gradient, backward reconstructs the probability operand P from recomputed scores, log-sum-exp, and replayed scaling statistics, reproducing forward scaling and FP8 rounding. We use a forward-backward precision-matching idea similar to that in Attn-QAT (Zhang et al., 2026a).

#### 2.4.3. Draft Model

We equip M4 with a single multi-token prediction (MTP) module that is trained from scratch jointly with the main model, following the MTP design of our MiniMax-M2 series (Chen et al., 2026), to speed up the convergence of the main model. We then replace the MTP module with a five-layer dense DSpark draft model (Cheng et al., 2026), which is trained jointly with the main model from the 1M-token long-context training stage through all post-training stages. Following DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b), the gradients of the DSpark loss are not backpropagated into the main model, so that the draft model is optimized independently and cannot perturb the representations learned by the main model.

#### 2.4.4. Positional Encoding

All text and visual tokens use unified 1D positions in the language-model backbone, with RoPE (Su et al., 2023) applied to a subset of channels in each head while leaving the remaining channels position-free. For long-context extension, we rescale rotary frequencies using YaRN (Peng et al., 2024). We omit YaRN's attention temperature scaling because the number of tokens selected by MSA2 does not grow with sequence length. In addition, the Main Branch and the Index Branch share the same rescaled frequencies.

## 3. General Infrastructures

### 3.1. System Design for MSA2

Selecting fewer tokens does not necessarily make sparse attention faster. Sparsity reduces useful attention computation, but execution time still depends on memory traffic and matrix computation efficiency. Limited KV reuse lowers arithmetic intensity, while underutilized MMA tiles and additional computation from padding or masking can diminish the benefits of sparsity. MSA2 is designed to align with GPU hardware characteristics, accounting for data reuse, MMA shapes, and the relative costs of MMA and special-function unit (SFU) operations. We examine four design choices in order: the Q/KV head ratio, head dimension, shared-KV representation, and KV block size.

Q/KV head ratio. In MSA2, query heads sharing a KV head at the same position also share the selected KV blocks. Packing these query heads along the row dimension of the score matrix allows them to reuse the same KV data. With too few query heads per KV head, this dimension may require padding to meet MMA shape requirements. Increasing the Q/KV head ratio therefore boosts both KV reuse and MMA tile utilization.

Let N denote the sequence length, $H_{q}$ and $H_{kv}$ the numbers of query and KV heads, and $G = H_{q}/H_{kv}$ the Q/KV head ratio. Each query position selects k KV blocks per KV head, with $B_{k}$ tokens per block.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//488f561f-c8a8-4580-973b-d4eefd2eae69/markdown_3/imgs/img_in_chart_box_138_173_1055_553.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2Fcb98b571676aec67caf7648eb915da7b49b7c2301db5ac73f438a6ea5f3eb6d7" alt="Image" width="76%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 6 | Relative sparse attention kernel TFLOP/s for QSA, GLM DSA, DeepSeek-V4-Pro Compressed Sparse Attention (CSA), MSA, and MSA2 (MSA = 1×). Left: BF16 training. Right: FP8 prefill and decode.</div> </div>

Let $d_k$ and $d_v$ denote the query/key and value dimensions. Counting each multiply-accumulate as two FLOPs, the two forward matrix multiplications require

$$
\begin{aligned}F_{\mathrm{MMA}}&=2H_{q}NkB_{k}d_{k}+2H_{q}NkB_{k}d_{\nu}\\&=2H_{q}NkB_{k}(d_{k}+d_{\nu}).\end{aligned}
$$

Assuming one read per query vector, one write per output vector, and reuse of selected KV data across query heads sharing the same KV head, the memory traffic is

$$
\mathrm{IO}=H_{q}N(s_{Q}+s_{O})+H_{kv}NkB_{k}s_{\mathrm{KV}},
$$

where $s_{Q}$, $s_{O}$, and $s_{KV}$ are the bytes per query vector, output vector, and selected KV token, respectively; $s_{KV}$ accounts for the shared KV representation. When selected KV reads dominate,

$$
\frac{F_{\mathrm{MMA}}}{\mathrm{IO}}\approx\frac{2G(d_{k}+d_{\nu})}{s_{\mathrm{KV}}}.
$$

At fixed dimensions and precision, increasing G raises the amount of matrix computation supported by each KV read. To increase KV reuse and meet the MMA shape requirements for efficient matrix unit execution, MSA2 uses G = 128.

Head dimension. Matrix unit throughput has grown faster than the throughput of non-matrix operations such as exponential evaluation, shifting attention bottlenecks toward softmax (Zadouri et al., 2026). Lower-precision MMA further cuts matrix-compute latency without a matching increase in SFU exponential throughput, which can limit the end-to-end speedup of low-precision inference. Across all query positions and heads, the number of score exponentials and the matrix FLOPs per exponential are

$$
N_{\mathrm{exp}}=H_{q}NkB_{k},\qquad\frac{F_{\mathrm{MMA}}}{N_{\mathrm{exp}}}=2(d_{k}+d_{\nu}).
$$

A larger head dimension increases matrix work per score without increasing Nexp. At the same time, the head dimension must fit within the on-chip resource budgets of training and inference. In particular, the backward pass holds operands, intermediate results, and gradient accumulators concurrently on chip; enlarging the head dimension expands these buffers and can force smaller compute tiles, reducing data reuse, MMA throughput, and overall training efficiency. MSA2 adopts a head dimension of 256 to balance MMA work against exponential evaluation, preserve large backward tiles, and support efficient shared-KV reuse during inference.

Shared KV. The backward traversal order determines which data can be reused on chip and which gradients require cross-workgroup reduction. With Q-outer/KV-inner traversal, each workgroup processes the query heads sharing a KV head at one query position, reuses Q and dO across the selected KV blocks, and accumulates dQ on chip, whereas contributions from different queries to the same KV positions require global accumulation. With KV-outer/Q-inner traversal, tasks are assigned by logical KV block: K, V, and their gradients are reused and reduced locally within each block, while contributions from different blocks to the same dQ require global accumulation.

Let T = kBk denote the number of selected KV tokens. Under Q-outer/KV-inner traversal, Q and dO are reused, dQ is accumulated on chip and written once, and dK and dV are accumulated through global atomics:

$$
\begin{aligned}\mathrm{IO}_{Q\text{-}\mathrm{outer}}&=\underbrace{2H_{q}N(2d_{k}+d_{v})}_{\mathrm{read~}Q,dO\text{-}\mathrm{write~}dQ}\\&+\underbrace{2H_{k\nu}NT(d_{k}+d_{v})}_{\mathrm{read~}K,V}\\&+\underbrace{8H_{k\nu}NT(d_{k}+d_{v})}_{\mathrm{atomic~}dK,dV}.\end{aligned}
$$

Under KV-outer/Q-inner traversal with one logical KV block per task, K, V, and their gradients are reused and reduced locally, while queries and output gradients are reloaded for each selected block and dQ is accumulated globally across blocks:

$$
\begin{aligned}\mathrm{IO}_{KV\text{-}\text{outer}}&=\underbrace{4H_{kv}N(d_{k}+d_{v})}_{\substack{\text{read}K,V\text{+write}dK,dV}}\\&+\underbrace{2H_{q}N\frac{T}{B_{k}}(d_{k}+d_{v})}_{\substack{\text{read}Q,dO}}\\&+\underbrace{8H_{q}N\frac{T}{B_{k}}d_{k}}_{\substack{\text{atomic}dQ}}.\end{aligned}
$$

At fixed G and selected-token budget T, the Q-outer traffic above is independent of the logical block size $B_{k}$, whereas the repeated Q, dO reads and atomic dQ updates in KV-outer traversal scale as $1/B_{k}$. The ratio of inner-loop operand reads is

$$
\frac{\mathrm{IO}_{\mathrm{read}~Q,dO}^{KV\text{-}\mathrm{outer}}}{\mathrm{IO}_{\mathrm{read}~K,V}^{Q\text{-}\mathrm{outer}}}=\frac{G}{B_{k}}.
$$

Q-outer traversal therefore lowers repeated memory traffic under our large Q/KV head ratio and small logical block size. It also enables a sparse gather to pack multiple logical blocks into a larger compute tile, whereas tying each compute tile to a single small KV block constrains the MMA shape and limits matrix-unit throughput.

These advantages come at the cost of global KV-gradient accumulation. Because different query tiles can contribute gradients to the same KV positions, updates must be performed atomically, consuming atomic throughput and introducing contention under concurrent writes to the same locations. In Equation 14, the logical read–modify–write traffic for FP32 dK, dV atomics is four times the inner-loop K, V read traffic.

To reduce this accumulation overhead, MSA2 shares a single underlying tensor for keys and values. The kernel combines the two gradient contributions on chip before issuing a single atomic accumulation into the shared KV-gradient buffer. Under the same Q-outer traversal, the logical atomic traffic decreases from

$$
\begin{aligned}\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{separate}}&=8H_{k\nu}NT(d_{k}+d_{\nu}),\\\mathrm{IO}_{\mathrm{atomic}}^{\mathrm{shared}}&=8H_{k\nu}NTd_{k},\end{aligned}
$$

cutting atomic traffic to a fraction $d_k/(d_k + d_v)$ of the separate-KV baseline. Shared KV thus lowers global atomic-accumulation overhead while preserving the data reuse and flexible compute tiling of Q-outer traversal.

KV block size. Decoupling logical selection blocks from compute tiles lets both forward and backward use fine-grained selection while retaining larger matrix tiles. At a fixed context length and selected-token budget, smaller KV blocks increase both the candidate count and the number of blocks TopK must select. MSA2 adopts 16-token blocks to balance selection granularity against TopK overhead. Although index-key compression shrinks the index cache and indexer GEMM work, TopK still operates over blocks of the original sequence and thus sees an unchanged candidate count. In addition, with a block size of 16 and a head dimension of 256, each block of the 8-bit KV cache aligns exactly with a single 4 KiB SSD page, eliminating read amplification.

To accelerate TopK computation, MSA2 uses FP16 selection scores. At a 1M-token context length, 16-token blocks yield 65,536 candidates, whose block IDs fit in 16 bits. We further pack each score's order-preserving 16-bit encoding together with its block ID into a single 32-bit key, enabling native 32-bit comparisons and subgroup-level reductions to process scores and IDs jointly.

Finally, we compare the achieved throughput (TFLOP/s) of the sparse attention kernels for QSA (Qiu et al., 2026), GLM DSA (GLM-5 Team et al., 2026), DeepSeek-V4-Pro CSA (DeepSeek-AI, 2026a), MSA (Lai et al., 2026a), and MSA2 (Figure 6). Timings cover only the attention kernels (excluding indexer computation and TopK selection), with each method retaining its native head configuration. Throughput is computed from useful attention FLOPs, including attention-probability recomputation in the backward pass. Relative to MSA, MSA2 delivers 3.98x the throughput in BF16 forward, 1.54x in BF16 backward, 4.48x in FP8 prefill, and 8.00x in FP8 decode. Across all four workloads, MSA2 achieves the highest throughput among the tested implementations and configurations.

### 3.2. Training Infrastructure

We optimize our training infrastructure for scalability, enabling reliable scaling across model size, cluster size, and context length. In large-scale training, any imbalance in execution time is amplified by synchronization overhead. Below, we present our load-balancing strategies for the MoE, vision-encoder, and attention components to sustain high Model FLOPs Utilization (MFU), together with an agent-driven fault-tolerance architecture that ensures training stability and maintains a high Effective Training Time Ratio (ETTR) (Kokolis et al., 2025).

Figure 7 provides an overview of our training scheduler. We decouple ViT execution from the LLM backbone (Kimi Team et al., 2026; Meituan LongCat Team, 2025). The ViT is replicated across all ranks, and its forward pass processes all visual inputs in the global batch before the LLM forward-backward schedule begins. Once the LLM schedule completes, we recompute the ViT activations and execute the ViT backward pass. ViT computation overlaps with the LLM's parameter all-gather and gradient-reduction operations. The LLM backbone uses an interleaved combined-1F1B pipeline schedule together with expert parallelism (EP) and context parallelism (CP). To reduce activation memory, we employ selective recomputation (Chen et al., 2016; Korthikanti et al., 2023) rather than activation offloading, as host-device transfers would compete with RDMA-based MoE token dispatch and combine for shared interconnect and memory bandwidth. We further lower peak memory by releasing MoE activations, FC1 outputs, EP communication buffers, and permutation gradients immediately after their last use. We bound host submission lookahead relative to pipeline receive dependencies during the cooldown phase to prevent pending allocations from accumulating.

<div style="text-align: center;"><div style="text-align: center;">(a) Interleaved combined-1F1B schedule of one step (PP = 4, VPP = 2, 8 micro-batches)</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0b4fdc84-f504-4360-99f1-9363209a536e/markdown_2/imgs/img_in_image_box_134_509_1058_1155.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2Fa5333f702319e33b8b8b744d03dd2a80b4b4ed908a7d709d71768c4f1403314a" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 7 | Overview of our training scheduler. (a) Interleaved combined-1F1B pipeline schedule for one training step with PP = 4, VPP = 2, and 8 micro-batches, where numbers denote micro-batch IDs. (b) Detailed view of the boxed forward-and-backward (F&B) segment, illustrating the UltraEP replica operations and computation–communication overlap.</div> </div>

#### 3.2.1. Real-Time Redundant Experts

We adopt UltraEP (Wei et al., 2026), which replicates hot experts and reroutes tokens for every micro-batch and layer based on the exact post-gating load. Its original design keeps replication on the critical path: dispatch waits for replica weights, and compute kernels must reduce replica gradients before the next MoE layer begins. Both constraints conflict with interleaved combined-1F1B overlap, so we redesign the replica data path to support asynchronous weight synchronization and compute-light gradient reduction. The redesign remains compatible with DeepEP (Zhao et al., 2025) by obtaining its communicator from the framework, while eliminating the memory imbalance on ranks hosting hot experts.

Asynchronous weight synchronization. Replica weights are needed only by the expert GEMM, not by dispatch. We therefore send them during the paired attention forward and wait for them only before the expert GEMM. Because dispatch no longer serves as an implicit barrier, a per-peer release/acquire protocol confirms that all incoming transfers have completed.

Compute-light gradient reduction. Replica gradients must be reduced into the master's buffer while compute-intensive attention backward is running. We batch these chunked transfers through the GPU's DMA copy engines and pipeline them with a local reduction driven by an asynchronous bulk-copy unit, which leaves most of the compute capacity to the overlapped attention backward. This reduction starts only after the expert's weight gradients are complete, including under delayed weight-gradient computation (Qi et al., 2024). We also remove the cross-rank wait before replicas clear their buffers, which was the main source of long-tail delays.

#### 3.2.2. Adaptive Load Balancing for Vision Encoder

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0b4fdc84-f504-4360-99f1-9363209a536e/markdown_3/imgs/img_in_chart_box_138_747_429_1126.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2Fa11fb7099435fb63d082daa680cff1a1d88dfc5a396869c54e5c49dfda5055ba" alt="Image" width="24%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0b4fdc84-f504-4360-99f1-9363209a536e/markdown_3/imgs/img_in_chart_box_448_749_741_1124.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2F6c3c06d52eeedab14832aefa3413d3a0e98a5de6c940b7c85bd438c10b8a33b6" alt="Image" width="24%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0b4fdc84-f504-4360-99f1-9363209a536e/markdown_3/imgs/img_in_chart_box_762_747_1055_1124.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2Fbd3303c390866c0b2f319ed5919ea68585b809e862475f23453eed4fd12aad84" alt="Image" width="24%" /></div>

Sample B (one huge image) Sample A (three images) Small single-image samples Mean load per rank

Figure 8 | Three-tier load balancing for the vision encoder, following one example through all tiers: DP-level sample reassignment, image-level LPT placement, and token-level ViT-CP for tail inputs. Each tier starts from the result of the previous one. Dashed lines mark the average load per rank. One bar per rank; each block is one input, labeled by its sample.

Even with ViT decoupled from the LLM backbone, ViT load imbalance can still hurt end-to-end efficiency. We therefore cascade three independently toggleable tiers from coarse to fine, each resolving residual imbalance from the tier above (Figure 8).

DP-level balancing. Instead of binding samples to DP ranks by global batch position, we pre-assign samples to DP replicas and ranks by estimated ViT cost before loading, exchanging only per-sample metadata. Optional step-rotating, cross-node tie-breaking prevents large inputs from repeatedly landing on rank 0 or node 0.

Image-level balancing. When resolutions and video lengths vary widely, whole samples remain too coarse. We migrate individual images from overloaded to underloaded ranks using min-heap longest-processing-time-first (LPT) scheduling (Graham, 1969), with a cost model quadratic in patch count to reflect attention compute.

Token-level balancing. Because a single high-resolution image or long video can still dominate, we avoid the always-on overhead of static context-parallel splitting by using virtual CP groups that evaluate token load and tail severity each iteration and activate ViT-CP only when needed. Active groups shard only the transformer blocks along tokens and scale replicated weight gradients by the active CP degree.

#### 3.2.3. Load-Balanced Long-Context Training with MSA2

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//bdcbb38c-9e40-4977-9408-d91959a0762a/markdown_0/imgs/img_in_image_box_134_679_1056_1096.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2Fe0b6b81df8125fbd28a4f129a4c73bdc532d970028762beb286bd6266920364f" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 9 | Communication–computation overlap within MSA2 in the forward and backward passes.</div> </div>

Context-Parallel framework for sparse attention. We use CP in both pre-training and post-training. Building on MagiAttention (Tao and Huang, 2025), we design MagiSparse, a CP framework tailored to the indexer–sparse–KL attention pattern (Lai et al., 2026b). It achieves balanced CP computation without padding tokens and fully overlaps communication with computation through volume reduction and topology-aware collectives with low compute-unit overhead.

Figure 9 illustrates the basic computation–communication schedule. Each of the two MSA2 branches—the Index Branch and the Main Branch—contains computation stages that do not depend on remote history, which we use to overlap communication. In the forward pass, the index-K exchange runs in parallel with main-branch projections, and the main-KV exchange runs in parallel with indexer scoring and block selection. Once both complete, the Main Branch immediately executes sparse attention. The backward pass likewise exploits this cross-branch dependency structure, overlapping history exchanges and gradient reductions of one branch with the backward computation of the other.

KL backward prefetch. With core-attention recomputation enabled, we extend communication overlap to interleaved combined-1F1B pipeline scheduling under inter-node MoE load imbalance and EP communication bottlenecks (Figure 10). Because the indexer KL backward pass depends only on forward tensors and saved statistics, it can execute before downstream attention gradients become available. Without prefetching, attention recomputation and KL-gradient computation wait on the MoE dispatch-backward dependency, leaving limited overlap for KV communication. Prefetching moves these operations ahead of the MoE dependency: it overlaps K/KV exchanges with the MLP forward pass, and overlaps attention recomputation and KL backward with MoE dispatch-backward communication. The main attention backward pass then reuses the prefetched results, while dK and dKV reductions overlap with the remaining backward computation to reduce communication-induced stalls.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//bdcbb38c-9e40-4977-9408-d91959a0762a/markdown_1/imgs/img_in_image_box_132_645_1055_1033.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2Fef00394d469dbdf5aa07916eb3c926cbf604b24d46eadfcbd7a7db55fb66b162" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 10 | KL backward prefetch enables computation–communication overlap in 1F1B scheduling; timings are schematic, and dashed boxes mark exposed waits.</div> </div>

#### 3.2.4. Training Stability

Failures are routine rather than exceptional (Grattafiori et al., 2024; Kokolis et al., 2025; Salpekar et al., 2026; Wan et al., 2025b): expert-parallel and collective-communication timeouts, hardware ECC errors, and numerical NaNs, some caused by silent data corruption (Lei et al., 2026; Ma et al., 2025), all interrupt the job and force a restart. Each interruption wastes cluster time, and the total waste depends on how often failures occur and how long each one takes to resolve. We break down the time lost per failure as

$$
T_{\mathrm{lost}}=T_{\mathrm{detect}}+T_{\mathrm{diagnose}}+T_{\mathrm{restart}}+T_{\mathrm{reload}},
$$

where $T_{detect}$ is the time to notice the failure, $T_{diagnose}$ the time to find its root cause, $T_{restart}$ the time to bring the job back up, and $T_{reload}$ the time to reload the last checkpoint and recover the progress lost since it was saved. Agent-driven root-cause analysis reduces Tdetect and Tdiagnose, and removes recurring faults at their source. Fast recovery reduces Trestart and Treload.

Agent-Driven Root-Cause Analysis. Preventing recurring failures requires detecting faults and eliminating their root causes. Following prior production systems (Grattafiori et al., 2024; Jiang et al., 2024; Wan et al., 2025b), we build full-stack visibility through a three-layer telemetry infrastructure:

- Hardware layer. Performs hardware fault inspection, network diagnostics, and high-precision node monitoring to catch degraded GPUs, links, and nodes, including fail-slow anomalies (Wu et al., 2025; Xiong et al., 2024).

- Middleware layer. Deploys collective-communication and expert-parallel inspectors, py-spy (Frederickson, 2026), a GPU kernel debugger, and the PyTorch Flight Recorder (PyTorch, 2026) to capture transient execution and hang states that persist after job exit (Deng et al., 2025; Gu et al., 2026).

- Application layer. Integrates structured logging and periodic, fine-grained GPU event profiling into the training framework, timing every pipeline operation on every rank under a globally aligned clock (Jiang et al., 2024; Zhou et al., 2026).

Because manually correlating this heterogeneous telemetry does not scale, we pair an LLM agent—encoding expert diagnostic workflows as reusable skills—with specialized analysis tools to autonomously query metrics, inspect logs, and cross-check evidence across layers.

A central tool is MGraph (Ao et al., 2026), our all-rank dependency-graph execution analyzer. In synchronous training, one degraded GPU stalls dependent peers, making waiting ranks victims rather than root causes (Wu et al., 2025; Yao et al., 2025). MGraph maps runtime latencies onto an all-rank execution dependency graph, sharing graph templates across structurally identical ranks for fast full-cluster analysis. Using critical-path analysis and what-if replay (Lin et al., 2025)—resetting suspect operation latencies to healthy baselines to estimate recoverable step time—MGraph isolates root-cause operations and ranks while also supporting step-level profiling and optimization. Pairing the LLM agent's cross-layer reasoning with MGraph's precise execution modeling makes root-cause analysis fast and largely automated.

Minimizing Failure-Recovery Overhead. After resolving the root cause, recovery incurs job startup overhead (Trestart) plus checkpoint reload and lost progress (Treload). To shrink these costs, we prebuild C++ extensions into the container image, load compiled Triton (Tillet et al., 2019) kernels and autotuning results from a shared cache, fetch dataset indices once per node, and prefetch checkpoints into the page cache during initialization. Finally, a startup warm-up pass initializes collective communication and JIT kernels so one-time setup latency does not slow down the first iterations.

Because lost progress per failure is bounded by the checkpoint interval, we move checkpointing off the training critical path via asynchronous saving (Mohan et al., 2021; Wan et al., 2025a). Training stalls only while parameters and optimizer states are copied into pinned /dev/shm buffers; the trainer then passes buffer references to a background worker, avoiding costly inter-process GPU memory sharing under expandable allocator segments. These buffers also serve as a node-local, in-memory checkpoint tier (Wang et al., 2023) flushed synchronously to persistent storage. Combined with cached metadata, skipped redundant validation, and iterative state-dict traversal, this supports much more frequent checkpointing and reduces progress lost per failure.

### 3.3. Inference Framework

Through the hardware-aware design of its MSA2 and MoE modules, M4 supports efficient deployment across diverse hardware platforms and can leverage DRAM or SSDs for runtime KV storage. In this section, we first present kernel- and execution-level optimizations, illustrated by our implementations on the Zhenwu M890 and Ascend 950DT supernodes. We then introduce MFlashKV, which alleviates HBM capacity constraints in long-context serving via SSD-backed KV storage while overlapping data fetching with model computation. Next, we describe attention–FFN disaggregation (AFD), which boosts concurrent decoding throughput on non-supernode devices by coordinating attention and expert batching, and power-aware tuning, which mitigates frequency throttling on downstream kernels under sustained high utilization. Finally, we present Fast MegaEngine for ultra-low-latency decoding.

#### 3.3.1. Kernel and Deployment Optimization on Domestic Supernodes

At the kernel and execution level, inference efficiency depends on both operator cost and the work exposed on the critical path. Using our deployments on the Zhenwu M890 and Ascend 950DT supernodes—where inter-device communication is extremely fast and compute and memory bandwidth are tightly balanced—we illustrate three complementary optimizations targeting sparse-attention computation, indexer scheduling, and tensor-parallel memory traffic. Together, these optimizations reduce redundant computation, overlap index selection with main-branch execution, and eliminate intermediate memory transfers, improving both kernel efficiency and end-to-end inference latency.

Speculative online softmax for MSA2 sparse attention. This optimization exploits an empirical property of the indexer: tokens receiving high indexer scores largely coincide with those receiving high scores in main attention. Moreover, because TopK emits selected KV blocks in descending order of indexer score, the blocks visited first during sparse traversal almost always contain the true max-imum, so the running maximum of the softmax rarely changes after the first block. Online softmax is in fact invariant to the choice of this reference value—as long as the numerator and denominator share the same reference m, the result is independent of whether m is the true maximum. Exploiting this property, our kernel speculatively accumulates unnormalized weights P = exp(S − m) (where S denotes the main-attention logits) under the assumption that m requires no further updates, thereby eliminating per-block max reductions and output rescaling, the latter being particularly costly in long-sequence, many-block sparse regimes. The kernel falls back to the full online softmax update only when this assumption is violated. This fallback preserves numerical accuracy while accelerating the MSA2 kernel by roughly 10%.

Standalone placement of the 2-layer lookahead indexer. M4 employs a 2-layer lookahead indexer originally designed to overlap indexer computation with communication. On domestic supern-odes, however, inter-device communication is already so fast that such overlap yields limited benefit, leaving the indexer as a serialized step on the main model's critical path. We therefore decouple the indexer from the main model and place it on a separate group of devices, using a device allocation ratio that allows indexer computation to proceed independently and in parallel with the main model's forward path. This layout reduces end-to-end inference latency by about 10%, with less than a 2% reduction in throughput.

Fusing computation and communication in TP GEMMs. In small-batch decoding, both the QK and O GEMMs are memory-bound because weight shards dominate memory traffic while the token count is small. We shard the QK GEMM along its output dimension and the O GEMM along its input dimension. Unlike a standard tensor-parallel (TP) setup, each device initially belongs to a different data-parallel (DP) group and therefore holds a different set of input tokens, requiring an additional token layout transformation and input quantization. We overlap this preprocessing with inter-device communication and launch the GEMM only once all input data is in place and the TP group has synchronized. To avoid repeated HBM traffic for intermediate results and the overhead of separate kernel launches, we fuse post-GEMM RMSNorm, RoPE, FP8 quantization, and KV-cache writes directly into the QK GEMM. Because the columns of a single 256-dimensional head are distributed across ranks and tiles, the kernel must wait until all tiles have been written before reading the peer-written columns to apply per-head RMSNorm. Similarly, we fuse the O GEMM with the subsequent reduce-scatter, eliminating the round trip in which each device's partial sums are first written to HBM and then read back by a standalone reduction kernel. Overall, this optimization reduces end-to-end latency by approximately 8%.

#### 3.3.2. Scaling Long-Context Serving with MFlashKV

Beyond kernel efficiency, long-context concurrency depends on the capacity available for retained KV state. Even with M4's compact KV representation, multi-turn sessions must preserve complete histories for changing sparse selections. MFlashKV extends this capacity through model–storage co-design. In its SSD-backed configuration, complete histories reside on local or remote SSDs, while HBM holds active sessions' compressed indices, pinned sink and local blocks, and cached historical KV. This organization retains frequently accessed state close to computation while allowing cold histories to grow beyond HBM capacity.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//20a2d8d5-0146-4a7b-8c35-e847eaf8eaf9/markdown_0/imgs/img_in_image_box_155_889_1022_1114.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2F2b1d840e3c4c3f0da19dde27e9d90e9b76e24d2fb7836235850535a24391facb" alt="Image" width="72%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 11 | MFlashKV execution timeline. The lookahead indexer selects blocks for layer n during layer n - 2. Separate I/O submission and completion kernels overlap asynchronous SSD reads with intervening computation, making selected KV available before attention consumes it. No I/O polling kernel remains resident while reads are in flight.</div> </div>

Cache planning and early fetching. Figure 11 illustrates the overlap between model execution, index selection, and SSD reads. MFlashKV uses the actual block selections produced by MSA2's lookahead (Equation 6) to plan reads before target-layer attention. Within each request and layer, the planner deduplicates selections across query positions, resolves cache hits, and reserves HBM slots for distinct missing historical blocks. Prefill selections warm the decode cache to reduce initial miss traffic. The compressed index remains in HBM, while the page-aligned KV layout (Section 3.1) provides a common 4 KiB unit for reads and cache allocation. Reserved slots remain protected through attention's last use. Attention starts only after all selected blocks are ready, so late reads cause waiting without changing the model's selection.

GPU-driven asynchronous I/O. Our GPU-driven I/O engine batches accesses to local and remote SSDs without per-I/O CPU processing at either endpoint. A submission kernel issues the planned reads and returns, allowing model computation to proceed without a continuously resident I/O polling kernel. Before the consuming attention executes, a separate completion kernel validates completions and establishes data visibility in the reserved HBM slots. This separation uses the lookahead window to overlap storage access with preceding computation while limiting interference with model execution. MFlashKV thereby expands long-context storage capacity and confines transfers to the selected working set. Our companion paper, MFlashKV, further details the cache management policies, local and remote I/O protocols, and evaluation of the integrated serving system.

#### 3.3.3. Attention-FFN Disaggregation for Decoding

For concurrent decoding, we improve aggregate throughput on non-supernode devices by batching tokens across requests. Colocation of attention and MoE couples their batch sizes and parallel configurations, despite their different efficient operating points. Attention–FFN disaggregation (AFD) separates them into GPU pools connected by micro-batch pipelining, allowing small attention microbatches to feed larger expert batches. Earlier designs assume memory-bound full attention with KV traffic growing linearly with context length, using heterogeneous GPUs (Zhu et al., 2025) or relaxed MoE sparsity without speculative decoding (StepFun Team, 2025).

Architectural Asymmetry in Saturation Each routed expert has hidden dimension $h=7168$ and intermediate dimension $f=5120$ (Section 4.2). Block-scaled FP4 quantization uses $\beta_4$ per element, including scaling metadata. A SwiGLU routed expert processing $n_e$ tokens performs $6hf n_e$ FLOPs against $3\beta_4hf$ weight bytes. With gate/up projection, SwiGLU, and FP4 output quantization fused in FC1, followed by FC2 with BF16 output, the modeled activation traffic is $c = \beta_4h + 2\beta_4f + 2h$ bytes per token: one FP4 FC1 input read, one FP4 intermediate write/read, and one BF16 FC2 output write. The resulting arithmetic intensity is

$$
I_{\mathrm{FFN}}(n_{e})=\frac{6hfn_{e}}{3\beta_{4}hf+cn_{e}}=\frac{I_{\mathrm{max}}n_{e}}{n_{e}+n_{1/2}},
$$

where $I_{\max} = 6hf/c$ is the asymptotic arithmetic intensity and $n_{1/2} = 3\beta_{4}hf/c$ tokens is the half-saturation scale. For $n_{e} \ll n_{1/2}$, expert weight traffic dominates, so the FFN can process substantially more tokens with only a modest increase in latency.

Under colocated decoding with expert-parallel width D, each data-parallel attention rank serves $B_{co}$ concurrent requests. Top-K routing activates $K=4$ experts per token out of $E=384$ routed experts, giving mean expert load $n_{e}^{co} = sKDB_{co}/E$ under balanced routing. Increasing expert load toward the compute-bound regime therefore admits three approaches. Increasing $B_{co}$ enlarges each attention rank's batch, but is constrained by latency SLOs. Increasing D aggregates tokens from more ranks, but also increases inter-node communication fan-out; particularly at large batches, dispatch and combine can become bottlenecks and reduce throughput. AFD instead aggregates tokens from multiple attention ranks into a fixed-width FFN group, allowing the FFN to process larger batches without increasing the attention-side batch or widening the expert group.

Specifically, let b be the micro-batch request count per attention rank, $R_A$ the number of attention ranks, and $g$ the number of EP16 FFN groups, containing $R_F = 16g$ FFN ranks in total. Balanced aggregation gives

$$
n _ {e} ^ {\mathrm{AFD}} = \frac {s K b (R _ {A} / g)}{E} \approx \frac {b R _ {A}}{1 2 g},
$$

where $n_{e}^{AFD}$ is the mean token count per expert in an aggregated micro-batch. Attention microbatches can thus remain near their efficient saturation range while aggregation improves FFN utilization with only a modest latency increase. Useful aggregation is ultimately bounded by combine throughput before the FFN reaches compute saturation.

Co-Design with Model and Runtime With sufficient micro-batches in flight and full stage overlap, steady-state throughput is determined by the slowest of attention, FFN computation, and communication, with respective stage times $T_{A}$, $T_{F}$, and $T_{C}$ and a pipeline interval governed by $\max(T_{A}, T_{F}, T_{C})$. GPU-direct dispatch and combine, however, contend with local kernels for compute units and HBM bandwidth. Four co-designed optimizations translate improved expert utilization into net throughput gains:

- Cross-micro-batch shared-expert fusion. Unlike pure-routed MoEs, M4 runs a local shared expert on each attention rank. Its output is not consumed until the routed dispatch–FFN–combine path completes, before the next layer's attention. This permits shared-expert inputs from multiple micro-batches to be fused into a single GEMM, amortizing weight reads and reducing per-micro-batch execution cost.

- Small-batch MSA2 kernels and INT8 combine. The attention pool executes MSA2 kernels tuned for small batches near compute saturation, while INT8 quantization halves combine traffic relative to 16-bit transfers, reducing attention and communication latency.

- Two-level balancing. Coarse provisioning matches attention and FFN processing capacities. Runtime tuning adjusts micro-batch count and size within the FFN's flat memory-bound latency regime to maximize throughput without exposing communication overhead.

EP16 FFN groups. We choose the FFN group width to balance layer latency against attention-side batching efficiency. EP8 doubles the FFN weight-read time relative to EP16, increasing per-layer latency and limiting decoding TPS. Across the relevant EP configurations, combine becomes the bottleneck before the FFN reaches its compute roofline, limiting the useful token count per expert. Figure 12 illustrates this constraint: EP32 provides no larger useful per-expert token batch than EP16, while approximately halving the FFN-combine crossover time. To benefit from the shorter FFN stage time $T_{F}$, attention time $T_{A}$ must also decrease; otherwise attention becomes the pipeline bottleneck. Reducing $T_{A}$ requires smaller per-rank attention micro-batches in this operating regime, which pushes attention below its efficient saturation range and reduces GPU utilization and end-to-end throughput. EP16 therefore keeps FFN layer latency low while retaining sufficiently large attention micro-batches for efficient execution.

#### 3.3.4. Power-Aware Kernel and Pipeline Optimization

By eliminating memory stalls and pipeline bubbles, the designs in Sections 3.1 and 3.3.3 keep accelerators continuously busy, so sustained prefill runs reach the device power limit before they reach the compute roofline. Under this power wall, isolated operator latencies cease to predict end-to-end latency additively, which motivates a shift from isolated latency tuning to power-aware programming across the inference workflow.

From Throttling Observations to Cross-Operator Coupling During sustained prefill, compute-intensive QKV and output projections run at a constrained frequency from the first layer, whereas

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//20a2d8d5-0146-4a7b-8c35-e847eaf8eaf9/markdown_3/imgs/img_in_chart_box_165_183_615_490.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2Fb07bcd39b339d614850ee2f83c7a55aa88a0356f96a34fa397ec4df49f152247" alt="Image" width="37%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//20a2d8d5-0146-4a7b-8c35-e847eaf8eaf9/markdown_3/imgs/img_in_chart_box_688_183_1055_477.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A36Z%2F-1%2F%2F43b31afb8339f0023bf4c1949085dcd80edf5f4634c9dfdae34c57ee1fed2a26" alt="Image" width="30%" /></div>

Normalized analytical model; absolute token counts and time scales omitted.

<div style="text-align: center;"><div style="text-align: center;">Figure 12 | Relative FFN and INT8 combine costs across EP widths. (a) Increasing EP width reduces the FFN-combine crossover load and stage time. (b) Expressing load per expert and dividing stage time by the local expert count reveal a common communication-limited crossover, before the FFN reaches its compute roofline. Wider EP thus shortens the stage time without increasing the useful per-expert token limit. Axes are normalized within each panel; absolute token counts and latency scales are omitted. Curves are analytical estimates using the fused activation-traffic accounting in Equation 19, rather than measurements.</div> </div>

medium-intensity kernels, MSA2 attention and MoE grouped GEMMs, begin near the nominal boost frequency and slow down progressively over subsequent layers. Microbenchmarks attribute this behavior to two interacting timescales of hardware power management: a fast protection mechanism that limits frequency under high instantaneous power demand and a slower adaptive control mechanism that adjusts operating frequency based on accumulated power consumption over multiple observation windows. Because the resulting frequency state is shared across processing resources, power-hungry projections leave a reduced frequency state that penalizes subsequent attention and MoE kernels. Multi-layer prefill ablations isolate this coupling. Replacing the projections with duration-matched placeholders-sustained tensor computation and memory activity maintained below the effective power constraint accelerates the unchanged downstream operators by approximately 10% through higher operating frequencies, exceeding what bypassing the projections altogether achieves. Shaping a kernel's power can thus benefit its successors more than removing its work. Its pipeline cost includes a power externality through the frequency state inherited by subsequent kernels.

Power-Aware Programming across the Inference Workflow Treating frequency as a shared pipeline state reshapes how we write, schedule, and benchmark inference kernels:

- Accepting hardware throttling rather than dodging it. Dynamic power scales approximately as $P_{\text{dyn}} \propto f_{\text{clk}}^{\kappa}$, where $f_{\text{clk}}$ is operating frequency and $\kappa > 2$ is the effective exponent over the voltage–frequency range considered. For frequency-scaling workloads, energy per operation therefore scales as $E_{\text{op}} \propto P_{\text{dyn}} / f_{\text{clk}} \propto f_{\text{clk}}^{\kappa-1}$: allowing hardware-managed frequency reduction provides an efficient means of reducing power demand. Empirically, it also preserves throughput more effectively than explicit resource restrictions. Limiting active compute resources or serializing the pipeline can eliminate operation at the power limit, but increases the constrained kernels' own latency by approximately 60–150%; idle bubbles sacrifice more computational throughput than subsequent stages can recover. In our measurements, these alternatives yield strict performance regressions.

- Energy-centric kernel tuning for spillover gains. Rather than chasing isolated speed on frequency-insensitive, power-constrained projections, we minimize their Eop at fixed arithmetic workload via tile ordering, data-layout transformations, and cooperative data reuse to reduce off-chip memory traffic and cache accesses. Lowering memory traffic and energy consumption in the attention output projection frees power budget that the hardware power-management mechanism can translate into higher operating frequencies for subsequent MSA2 and MoE kernels, reducing multi-layer prefill latency by nearly 6%, with over half of the improvement coming from faster downstream operators.

- Pipeline-level power budgeting and evaluation. In multi-stream compute–communication overlap (Section 3.3.3), whenever communication lies on the critical path, deliberately reducing the concurrent compute stream's resource utilization lowers its power demand and preserves operating-frequency headroom for critical-path execution. Correspondingly, candidate kernels are evaluated at full-stage or end-to-end scope rather than in isolation, interleaved in ABBA order to mitigate thermal and frequency-history drift, and profiled against measured operating frequencies: a locally neutral or slightly slower kernel is adopted whenever the downstream frequency recovery it enables outweighs its local cost.

#### 3.3.5. Fast MegaEngine for Small-Batch Decoding

The preceding discussion focuses on maximizing aggregate throughput through request batching. Interactive and agentic serving also requires high per-request token generation rates at small batch sizes, where weight traffic and fixed execution overheads have limited amortization across requests. We address this regime through persistent megakernels and GPU specialization.

Our implementation uses eight-way tensor parallelism to partition the weight traffic, executes the decoding step as one chain of persistent kernels to reduce launch and synchronization overheads, and dedicates one of the eight GPUs to the indexer so that block selection runs one layer ahead of the attention it serves.

Persistent Megakernels. In the implementation described here, each layer executes as two persistent kernels per GPU, an attention-side and an MoE-side kernel, each a grid of one workgroup per compute unit (Figure 13). Workgroups take fixed roles per phase and split into consumer thread groups that drive the matrix unit MMAs and producer thread groups that stream weight pages and KV rows through the asynchronous bulk-copy engine into a barrier ring and carry the cross-rank records. Tensor parallelism is folded into the kernels: the all-reduce of the output projection and of the MoE output is a reduce-scatter and an all-gather over the slice that each rank owns, carried out by pushing 16-byte epoch-tagged records straight into the destination rank's arena, a buffer mapped into the address space of every GPU; the receiving workgroup polls only the tags it needs and reads data and tag in one single-copy-atomic load. No kernel uses a grid barrier or a collective library, and no step synchronizes with the host. The 136 kernels of a 68-layer step (137 on the indexer rank) form one chain of early dependent kernel launches: a kernel's consumer threads wait for the predecessor grid just before they trigger the successor rather than at kernel entry, so the workgroups that finish early hand their compute units to the next kernel while the predecessor drains, and the next layer's normalization workgroups rebuild their input from the owners' all-gather records without waiting for the predecessor grid. The step replays as two captured execution graphs with no host work between them.

Dedicated Indexer Rank. The 2-layer indexer lookahead provides the dependency slack needed to overlap index selection and KV loading. In the ultra-low-latency configuration, we exploit this

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//660a25ae-78e1-48c6-b4e0-1da46724ff19/markdown_1/imgs/img_in_image_box_132_173_1053_471.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2F98a05f21b7ef4868be4304a1913559561f7967ebe8067a3caa5c6e31261545a3" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 13 | Decoding timeline of the persistent kernel chain, illustrated for single-request decoding (B = 1). From layer 2 on, each layer is two persistent kernels per GPU (outlined), chained by early kernel launch; hand-offs across GPUs are epoch-tagged records pushed into peer-mapped GPU memory (within a GPU also release/acquire counters and per-token stamps), and the tensor-parallel all-reduces (hatched boxes marked AR) run inside the kernels. Rank0 serves the Index Branch: in the kernels of layer n it scores and selects the blocks of layer n+1 from $x'_{n-1}$ and pushes the block IDs to other ranks, whose attention kernel of layer n+1 prefetches exactly the selected KV blocks while its consumers normalize and project.</div> </div>

lookahead by running the Index Branch on a dedicated GPU ahead of the Main Branch. Rank0 holds the index projections and the compressed index cache of all 68 layers and serves the index heads alone; other ranks share the 128 query heads of the Main Branch. The Index Branch of layer $n+1$ takes $\mathbf{x}'_{n-1}$, which is final once the MoE kernel of layer $n-1$ has formed it, so rank0 computes the index of layer $n+1$ inside the kernels of layer $n$ (Figure 13): its attention-side kernel normalizes $\mathbf{x}'_{n-1}$ from a three-slot residual ring, projects, quantizes and appends the index keys.

The exact top-128 selection runs on MoE workgroups that have no routed-expert work, and the block IDs are pushed as records into the attention ranks' arenas of layer n+1. When their attention kernel of layer n+1 starts, its producer thread groups find the block IDs already published and, once the predecessor MoE has drained, prefetch exactly the 2,048 recalled tokens while the consumers normalize and project. The first two layers select blocks from their own inputs on the critical path. From layer 2 on, context-dependent index selection largely overlaps with Main Branch attention.

## 4. Pre-Training

### 4.1. Data Construction

Our pre-training corpus spans web documents, books, scholarly literature, PDFs, code, video, and domain-specific visual data. We enhance all text-data pipelines with image-aware processing, including heuristic image filtering, image deduplication, image-text relevance assessment, and model-based image-text quality scoring. To further strengthen the model's visual understanding, we construct large-scale, task- and domain-specific visual datasets covering alt-text generation, image captioning, visual grounding, OCR, video understanding, GUI interaction, and visual coding. By jointly training on these unified text, code, and interleaved visual-text sequences from the outset of pre-training, the corpus establishes a strong native multimodal foundation for subsequent long-context mid-training and agentic post-training.

### 4.2. Training Setups

Model Architecture. M4 has a hidden size of 7,168 and comprises 68 layers, of which the first four are dense layers. All attention layers adopt MSA2, with the first two layers omitting indexer lookahead. Each attention layer uses 128 query heads and a single KV head with a head dimension of 256; in the Main Branch, the block size is 16 and 2,048 tokens are retrieved per query. The Index Branch uses 16 query heads and a single key head with a head dimension of 128. Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.

Training Strategy. We use zero-centered RMSNorm and apply weight decay to the QK-Norm parameters. Optimization follows a Warmup–Stable–Decay (WSD) (Hu et al., 2024) learning-rate schedule with a peak learning rate of $2 \times 10^{-5}$ and a weight decay of 0.1. For the visual branch, the ViT is first pre-trained on in-house image–text data following the CoCa framework (Yu et al., 2022), jointly optimizing image–text contrastive and autoregressive captioning objectives while progressively increasing input resolution. The encoder is subsequently integrated into a VLM for further multimodal training, during which its absolute positional embeddings are replaced with 3D RoPE. For M4, we transfer only the vision encoder weights from this VLM checkpoint and initialize the multimodal projector from scratch; both the vision encoder and projector are then trained jointly with the LLM, with the ViT learning rate set to one-tenth of the LLM learning rate. The pre-training context length is 24K tokens.

## 5. Mid-Training

### 5.1. Data Construction

In addition to natural corpora from pre-training, agentic trajectory data is introduced during mid-training and spans the domains targeted by downstream agentic tasks. Before entering the mixture, all trajectories pass through a processing pipeline consisting of filtering, deduplication and decontamination, refinement, and diversity control. Specifically, we filter out sensitive or toxic content, and low-quality samples; apply exact and fuzzy deduplication to remove identical and near-duplicate trajectories; and decontaminate the data against evaluation benchmarks to prevent test-set leakage. Rather than discarding every imperfect sample, we refine trajectories at both the trajectory and turn levels—rewriting low-quality segments or masking flawed turns out of the training loss. Finally, we monitor and rebalance data composition across domains, agent harnesses, and query distributions. We construct high-quality trajectory data around four complementary objectives: long-context understanding, broad coverage of capabilities and environments, sufficient depth on frontier-level tasks, and robust generalization across deployment settings.

Long-Context Understanding. To strengthen long-context understanding, we construct data around atomic capabilities, including information retrieval, information aggregation, and reasoning over long inputs. Building on these, we use an iterative agentic loop pipeline to construct complex tasks for scenarios such as multi-document understanding and multi-step reasoning. Through these tasks, the model learns to combine these capabilities to solve complex long-context problems.

Broad Capability and Environment Coverage. The trajectory data covers both foundational capabilities and downstream agentic tasks. For foundational capabilities, we curate diverse data spanning instruction following, multimodal perception, general reasoning, and safety alignment. For downstream agentic tasks, we construct executable environments parameterized along three axes (task, file system, and operating system) and collect trajectories within them. Together, these sources cover six core verticals: Coding, Cowork, Computer-Use Agents (CUA), Design, Recursive Self-Improvement (RSI), and Cyber.

Frontier-Level Depth and Long-Horizon Planning. Beyond broad coverage, we specifically target complex tasks that require sustained planning over hundreds of interaction turns. In close collaboration with leading domain experts, we co-design high-fidelity working environments and curate expert-grade trajectories, so that both the environment dynamics and the task complexity reflect real-world frontier challenges. Training on these trajectories equips the model with meaningful ex-ploration priors for tackling difficult problems during post-training.

Generalization Across Harnesses and Reasoning Effort Levels. To remain robust across deployment settings, the model is trained on dozens of external agent harnesses, including Claude Code (Anthropic, 2026a), Codex (OpenAI, 2026a), OpenCode (OpenCode, 2026), Pi (Zechner, 2026), and WorkBuddy (Tencent, 2026), which expose it to a wide range of interfaces and tool-use protocols. In parallel, we perform targeted optimization for our native harness, MiniMax Code, to deliver a strong end-to-end experience. We further train the model to operate at five explicit reasoning effort levels: low, medium, high, xhigh, and max.

### 5.2. Training Recipe

Mid-training proceeds in three consecutive stages, each initialized from the final checkpoint of the previous one. The context window is extended with YaRN (see Section 2.4.4). In every stage, the YaRN scale factor is set relative to the original 24K pre-training length rather than compounded from the previous stage, and the optimizer state is re-initialized at the start of the stage. The target context length grows from 24K in pre-training to 192K in Stage 1 and 1M in Stage 2, and the length distribution of the data mixture is adjusted accordingly. In each stage, we tune the sampling ratio of each length bucket so that samples in the newly unlocked length range contribute sufficient training tokens, while shorter samples remain in the mixture.

Stage 1: Long-Context and Agentic Foundation. Starting from the final pre-training checkpoint, Stage 1 extends the context window to 192K tokens and introduces trajectory data at scale, with the learning rate warmed up and then decayed linearly. The mixture keeps natural data heavily represented for two reasons: long natural documents provide the long-range dependencies that context extension relies on, and replaying pre-training data limits forgetting of general capabilities as the mixture shifts toward agentic data.

Stage 2: Million-Token Extension. Stage 2 further extends the context window to 1M tokens, holding the learning rate constant at the final value of Stage 1. It keeps the same balance between natural and trajectory data as Stage 1, while the length distribution is re-tuned for the 1M target. By the end of this stage, the model is expected to handle million-token contexts and to have learned the structure of agentic interactions, so that Stage 3 can concentrate on trajectory quality and coverage rather than on teaching the format from scratch.

Stage 3: Supervised Fine-Tuning. Stage 3 performs SFT (Ouyang et al., 2022) on the trajectory-dominated SFT data in our ChatML format, keeping the same YaRN configuration as Stage 2 and using a short learning rate warmup followed by cosine decay. This stage yields a robust and versatile starting point for large-scale post-training (DeepSeek-AI, 2025b; Kimi Team et al., 2025b; Yang et al., 2025).

## 6. Post-Training

Post-training for M4 is engineered around RL scaling: reliably and predictably turning post-training compute into frontier agentic intelligence on a 2.74T-parameter model. Sustaining RL gains at this scale depends on co-designing three tightly coupled pillars across data, algorithms, and infrastructure: comprehensive automated RL task synthesis (MSynth), a two-stage training paradigm combining domain-specialized RL with multi-teacher on-policy distillation (MOPD), and robust, high-efficiency infrastructure (Forge). We organize these pillars across four subsections:

- MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis (Section 6.1). Sustained RL scaling hinges on a large, comprehensive, and high-quality supply of training tasks. To this end, we build MSynth, a fully automated task synthesis system spanning all target domains. MSynth centers on a standard pipeline that mines diverse real-world scenarios into large-scale, standardized Harbor-format (Harbor Framework Team, 2026) RL tasks, followed by an automated downstream refinement loop (Mill) that iteratively reduces task and verifier false positives and false negatives while closing reward-hacking loopholes. Complementing this broad backbone, MSynth integrates three targeted pipelines: synthesizing tasks for underperforming categories, extracting failure patterns from de-identified online trajectories to construct new task seeds, and reconstructing real failure scenarios directly from opt-in internal workspace snapshots, each passed through Mill for the same automated verification and refinement. Because every pipeline executes end to end without manual bottlenecks, MSynth scales verifiable RL data continuously alongside training compute.

- Domain-Specialized Reinforcement Learning (Section 6.2). To push capability ceilings across diverse agentic scenarios without cross-domain interference, we first train 28 domain-specialized RL experts in parallel (DeepSeek-AI, 2025b; GLM-5 Team et al., 2026; Kimi Team et al., 2025a; MiniMax, 2025). Running long-horizon RL across 28 specialized tracks on a 3T-class model poses major challenges in training stability, token efficiency, and training efficiency. We introduce targeted algorithmic optimizations to overcome these bottlenecks, achieving smooth, non-saturating capability gains with markedly stronger token efficiency across individual specialist domains.

- Multi-Teacher On-Policy Distillation (Section 6.3). To unify these specialists into a single general-purpose model, we next consolidate their capabilities via multi-teacher on-policy distillation (MOPD) (DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026). Merging 28 domain experts on a 3T-class model introduces severe challenges in cross-domain generalization, optimization stability, and distillation efficiency. Our algorithmic optimizations consolidate all 28 experts into one generalizable model that matches or slightly exceeds individual specialist ceilings at a fraction of standard distillation compute.

- Forge: Robust and High-Efficiency Post-Training Infrastructure (Section 6.4). Executing million-token, multi-turn rollouts alongside 28 specialized experts on a 2.74T model far exceeds conventional synchronous RL loops. Built for stability, efficiency, and flexibility, Forge unifies predictive rollout scheduling, in-place prefill/decode hot-switching, and Fast MegaEngine long-tail decoding with bidirectional rollout-training co-optimization (Tree-MSA, rollout-driven EPLB, DSpark with RAR, and a shared Vision Encoder). A unified memory-plane

Checkpoint Service further powers delta-based expert hot-switching and fine-grained online fault tolerance, while its integrated agent execution layer (AFlow) onboards arbitrary external harnesses and sandboxes without modification, sustaining high cluster utilization across diverse accelerators.

Built for Continuous RL Scaling. Together, MSynth, our two-stage domain-specialized RL and MOPD paradigm, and Forge are built for continuous RL scaling, and M4 represents only the beginning of this trajectory. Across all 28 expert tracks and MOPD consolidation, M4's post-training RL consumed only 21% of the pre-training compute budget, yet performance across core agentic benchmarks continues to climb steadily without clear signs of saturation. Crucially, these three pillars jointly remove the structural bottlenecks that typically stall RL scaling: MSynth continuously expands high-quality verifiable tasks while converting real-world failures into targeted training fuel; domain-specialized RL pushes specialist frontiers across diverse domains while MOPD consolidates them with near-zero capability loss, supporting expansion from 28 to hundreds of expert tracks as well as multi-cycle RL-and-distillation iterations; and Forge sustains robust, high-efficiency RL execution across heterogeneous accelerator pools. As illustrated in Figure 2, with all three pillars working in concert, investing additional RL compute can continue to drive healthy, non-saturating intelligence gains well into the unexplored compute regime.

### 6.1. MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis

#### 6.1.1. System Overview

Sustained RL scaling requires a continuous, high-throughput supply of verifiable tasks that cover broad real-world competence while actively targeting frontier capability gaps. To achieve this without manual bottlenecks, we build MSynth, a fully automated, end-to-end RL task synthesis system spanning all target agentic domains. Across every domain, MSynth represents tasks in a standardized Harbor format (Harbor Framework Team, 2026) formalized as a self-contained (Query, World, Verifier) triplet: the Query states the user objective in natural, solution-agnostic terms; the World provides an isolated, reproducible execution environment (such as a container image, workspace snapshot, virtual desktop, or multi-service network) containing all accessible files, tools, and states; and the Verifier grades the final state or deliverable via executable assertions, test suites, or fine-grained rubrics while remaining strictly hidden from the policy during rollout.

As depicted in Figure 14, MSynth is organized into three tightly coupled architectural components:

1. Standard Pipeline (Broad Backbone): Continuously mines diverse real-world scenarios and provisions executable sandboxes to generate large-scale, standardized Harbor-format candidate tasks.

2. Three Targeted Pipelines (Gap-Driven Complement): Close the data–model feedback loop by generating targeted Harbor candidates from three complementary sources: (i) synthesizing tasks for underperforming capability categories, (ii) extracting recurring failure patterns from de-identified online trajectories to construct new task seeds, and (iii) reconstructing real failure scenarios directly from opt-in internal workspace snapshots.

3. Mill (Unified Automated Refinement Loop): Every candidate task, whether produced by the standard pipeline or any of the three targeted pipelines, passes through Mill for uniform verification and iterative refinement. Driven by an automated, context-isolated Author → Solver → Reviewer loop, Mill iteratively narrows the task-verifier gap while systematically reducing both false negatives (legitimate solutions rejected due to ambiguous specifications, flaky environments, or overly brittle assertions) and false positives (incorrect or shortcut solutions accepted due to weak tests, reward leakage, or reward-hacking loopholes) before promoting tasks into the RL training pool.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0bbbbedf-a0c1-4d34-9ead-f684330f0d81/markdown_2/imgs/img_in_image_box_127_171_1060_576.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A29Z%2F-1%2F%2F86f2094de383ae9bbfb37b428fd3c0ce13510ed64ffe75c7e88517741354cb04" alt="Image" width="78%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 14 | Overview of the MSynth RL task synthesis system. Left (Coverage): Four agentic domains (Coding, Cowork, Computer Use, and Cybersecurity) are standardized in Harbor format as (Query, World, Verifier) triplets. Center (Synthesize): A broad Standard Pipeline mines real-world scenarios, while three Targeted Pipelines synthesize tasks from weak categories, de-identified on-line failure patterns, and opt-in internal workspace snapshots. Right (Refine): All candidates pass through Mill, a context-isolated Author → Solver → Reviewer loop that reduces false negatives (FN) and false positives (FP) before promotion to the RL training pool. A continuous feedback loop routes newly observed failure signals back into the targeted pipelines.</div> </div>



Because upstream sourcing, targeted seed generation, Harbor packaging, and Mill refinement all run end to end without manual bottlenecks, MSynth scales verifiable RL training data continuously alongside training compute.

#### 6.1.2. Multi-Domain Coverage

All target domains in our post-training suite follow this same MSynth pipeline, sharing the standardized Harbor interface and Mill refinement loop while adapting their execution worlds and verification signals to domain-specific needs. In Coding, tasks are built from real-world repositories, pull requests, and coding-agent failure trajectories and graded by deterministic test suites (detailed in Section 6.1.3). In Cowork, agents complete professional workflows across file systems, runtimes, and office applications, verified via executable state assertions for objective checks and fine-grained rubrics for open-ended deliverables. In Computer Use, environments span interactive full-stack websites across diverse verticals alongside Linux, macOS, and Windows virtual desktops hosting a wide range of professional applications, supporting both GUI and hybrid actions with user-simulator clarification. In Cybersecurity, MSynth provisions multi-language containers covering CLI tools, web services, microservices, databases, and Active Directory networks to train end-to-end workflows (including code auditing, reverse engineering, cryptanalysis, and threat hunting) with expert-grounded executable verifiers (Bhatt et al., 2023; Zhang et al., 2025).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0bbbbedf-a0c1-4d34-9ead-f684330f0d81/markdown_3/imgs/img_in_image_box_128_165_1061_519.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A29Z%2F-1%2F%2Ffaccb98cf7fa3ccb7eb1043777da2b912354225f932a7f3f352f42291bf48fbd" alt="Image" width="78%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Next attempt (usable / disputed, at most N attempts): fresh Author sandbox with the review, misgraded trials and every earlier attempt</div> </div>

<div style="text-align: center;"><div style="text-align: center;">Figure 15 | Detailed workflow of the Mill refinement loop. Mill holds the problem statement (instruction.md) and base image (environment/) fixed while refining the verifier (tests/) and proof artifacts (traps/, alternatives/) across four automated stages. (1) Requirement-Driven Authoring builds a blind alternative before aligning tests and crafting single-requirement traps. (2) Mechanical Validation runs an agent-free gate checking reference reproducibility, no-op failure, trap rejection (false positives, FP ↓), and alternative acceptance (false negatives, FN ↓), triggering in-attempt repair on mismatch. (3) Blind Rollout Review audits verifier-blind Solver rollouts with an isolated Reviewer to grade each trial as correct, FN, or FP. (4) State-Controlled Iteration routes bounded attempts into clean, usable, disputed, or unsolvable outcomes to promote verified tasks or discard unrecoverable ones.</div> </div>

#### 6.1.3. Case Study: Automated Coding Task Synthesis via MSynth

To illustrate how each module in Figure 14 operates in practice, we walk through the Coding in-stantiation of MSynth across the standard pipeline, the three targeted pipelines, and the shared Mill refinement loop.

Standard Pipeline: Large-Scale Repository Mining and Harbor Packaging. Backed by a curated multi-language GitHub repository and pull-request lake, the standard pipeline turns real-world PRs into executable Harbor candidates through four stages: curation, environment and signal verification, specification synthesis, and anti-hack packaging (Pan et al., 2024; Yang et al., 2024). It first filters active repositories and merged PRs with balanced sampling, builds per-repository base images using randomized workspace paths (preventing overfitting to fixed directory layouts), and splits each PR cleanly at the file level into a reference code patch and a candidate test patch. On each pre-fix commit, an environment agent provisions dependencies and test-parsing scripts; repeated multi-sandbox runs then filter out flaky tests and unstable setups while classifying deterministic fail-to-pass (F2P), newly added missing-to-pass (M2P), and pass-to-pass (P2P) transitions with PR-relevance checks. Next, a specification agent aligns issue descriptions with verified test coverage to write solution-agnostic, leak-free problem statements, followed by semantic-preserving multilingual and stylistic augmentation. Each instance is finally packaged into Harbor format with pre-rollout Git history sanitization and isolated dual-container grading to guard test paths against tampering. While this upstream pipeline scales runnable environments and passing oracles reliably, residual specification–verifier gaps and subtle reward-hacking surfaces remain for Mill to resolve.

Targeted Pipelines: Three Feedback-Driven Synthesis Channels. Complementing uniform repository mining, MSynth runs three parallel targeted pipelines (Figure 14, lower left), each outputting standardized Harbor candidates for Mill.

Weak-Category Synthesis closes systematic gaps across specific coding task types and technical domains (such as multi-file refactoring, performance optimization, codebase migration, or underrepresented language ecosystems) that are sparsely covered under natural PR frequencies. The pipeline first profiles policy performance by task taxonomy and ecosystem to pinpoint underperforming categories, then queries the curated repository and PR data lake specifically for codebases and historical changes matching those profiles. Reusing the same automated environment provisioning, deterministic F2P/M2P/P2P signal extraction, solution-agnostic query synthesis, and anti-hack Harbor packaging as the standard pipeline, it concentrates synthesis throughput on challenging, under-covered workflows before forwarding candidates to Mill.

Online Failure-Pattern Mining converts recurring errors from de-identified external deployments into verifiable tasks despite the absence of container snapshots (as external usage runs inside diverse third-party harnesses). The pipeline first abstracts recurring failures into textual pattern seeds summarizing the trigger context and expected behavior, then samples pre-built lake repositories passing an active repo-fit check that verifies concrete code triggers and publicly grounded constraints. An authoring agent constructs a complete Harbor task on each fitting repository (with script or rubric verifiers, alternative solutions, and a trap reproducing the mistake), followed by mechanical validation and target-model trigger calibration: tasks where repeated policy rollouts do not reproduce the mistake are discarded directly rather than made artificially harder, and surviving candidates pass a pattern-alignment review before entering Mill.

Workspace Snapshot Replay, in contrast to trajectory-only online data, leverages opt-in internal coding feedback where the initial workspace snapshot is available under compliance safeguards. Rather than abstracting a failure pattern and transferring it onto a different public repository, this pipeline filters and annotates raw trajectories to isolate genuine coding failures, directly restores the captured workspace snapshot as the initial Harbor container image (sanitizing sensitive or solution-leaking artifacts), and synthesizes a solution-agnostic specification together with executable behavioral and regression verifiers anchored in the restored environment. This preserves complex local dependency trees, build configurations, and workspace states that cannot be faithfully recreated from trajectory logs alone.

Empirically, training exclusively on narrow targeted batches risks distribution shift and regression on broad coding competence; we therefore co-train Mill-verified targeted tasks with the broad standard-pipeline pool so targeted fixes reinforce overall generalization.

Mill: Unified Automated Verification and Refinement. All Harbor candidates from the standard and targeted pipelines converge into Mill (Figure 14, right; detailed in Figure 15), whose core objective is to narrow the task-verifier gap, reduce both false negatives and false positives, and eliminate reward-hacking loopholes before RL training. To preserve task authenticity while achieving this goal, Mill holds upstream problem statements and base container images fixed, permitting edits to the verifier and proof deliveries (alternatives and traps) alongside guarded adjustments to execution hooks or reference patches only when they contradict the specification.

Refinement proceeds through four automated stages with strict context isolation across the Author, Solver, and Reviewer agents: requirement-driven authoring, mechanical validation, blind rollout review, and state-controlled iteration. In each attempt, the Author first inspects only the problem statement and base repository to decompose explicit and implied requirements and implement an independent alternative solution, before opening the original tests and reference patch to refine behav-ioral checks, restore untouched baseline regression tests, and build single-requirement traps. Every revision must pass an agent-free Mechanical Gate verifying repeated reference passes, no-op failure, complete trap rejection (suppressing false positives), and alternative acceptance (suppressing false negatives), with any mismatch triggering an in-attempt repair turn back to the Author. Validated candidates then undergo multiple independent, verifier-blind Solver rollouts, audited by a Reviewer that sees only the task as executed (with no access to traps, alternatives, or author reports) and replays candidate patches against a structured defect and shortcut taxonomy (spanning unsolvable specs, leakage, broken or flaky verifiers, over- or under-constrained checks, and history or test tam-pering) to grade each trial as correct, false negative, or false positive. Finally, a rule-based Controller classifies each attempt over a bounded number of rounds as clean (delivered immediately), usable (checkpointed as a fallback while retrying for clean), disputed (sent to a fresh Author sandbox with review findings, misgraded trials, and earlier attempts), or unsolvable (rejected); candidates that remain unsolvable or disputed after the final attempt are discarded unless a usable fallback exists, and persistently unsolved tasks are filtered out before entering the RL training pool.

### 6.2. Domain-Specialized Reinforcement Learning

#### 6.2.1. Expert Portfolio Overview

Rather than optimizing a single policy over a highly heterogeneous mixture of tasks, we distribute RL training across a broad portfolio of domain-specialized experts (DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026). Training distinct task distributions in parallel prevents cross-domain interference across trajectories with vastly different horizons, interaction protocols, and reward structures, while enabling independent tracks to run concurrently across diverse accelerator clusters. Within each broad domain, experts are further partitioned by task family, environment, agent harness, and reward design, preserving focused optimization signals tailored to each workload.

As summarized in Table 1, M4's RL stage comprises 28 expert training tracks spanning 7+ domains. The majority of the portfolio targets complex agentic and technical verticals, led by Coding and Terminal Use and Agent, alongside dedicated tracks for Computer Use, Design and Artifacts, and Cybersecurity. These are complemented by scientific and professional domains covering Science, Finance, and other specialized areas such as legal, consulting, and circuit engineering. Because each track trains independently from the shared SFT cold-start checkpoint, the portfolio scales straightforwardly as new domains or specialized sub-tasks are introduced, with all resulting specialist policies subsequently consolidated into a single unified model in the Scale-In MOPD stage.

#### 6.2.2. Base Training Recipe

RL Objective and Low-Precision Training. We use Clipped Importance Sampling Policy Optimization (CISPO) (MiniMax, 2025) as the base algorithm for domain-specialized reinforcement learning. Given a group of trajectories $\{y_i\}_{i=1}^{G}$ sampled from the rollout policy $\pi_{\mathrm{roll}}$, CISPO optimizes

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)=\mathbb{E}_{x,\{y_{i}\}_{i=1}^{G}\sim\pi_{\mathrm{roll}}(\cdot\mid x)}\left[\frac{1}{\sum_{i=1}^{G}|y_{i}|}\sum_{i=1}^{G}\sum_{t=1}^{|y_{i}|}\operatorname{sg}\left[\operatorname*{min}\left(r_{i,t}(\theta),c\right)\right]A_{i,t}\log\pi_{\theta}(y_{i,t}\mid x,y_{i,<t})\right],
$$

where

$$
r_{i,t}(\theta)=\frac{\pi_{\theta}(y_{i,t}\mid x,y_{i,<t})}{\pi_{\mathrm{roll}}(y_{i,t}\mid x,y_{i,<t})}.
$$

Here, $A_{i,t}$ denotes the advantage estimate, $c$ bounds the importance-sampling weight, and $\mathrm{sg}[\cdot]$ denotes stop-gradient. The normalization by the total number of tokens weights all tokens equally across trajectories of different lengths. The clipped importance weights rescale token-level policy gradients without being differentiated through, preventing tokens with large policy mismatch from dominating the update. For brevity, we omit the trajectory index i when discussing a single trajectory. In practice, to align with online inference deployment and accelerate training, we perform RL training in FP4 precision.

<div style="text-align: center;"><div style="text-align: center;">Table 1 | Overview of our domain-specialized expert portfolio, comprising 28 specialized experts across 7+ domains.</div> </div>

| Domain | Representative Expert Families | # Experts |
| --- | --- | --- |
| Coding | Issue resolution, repository generation, code migration, code quality optimization, machine learning, GPU/CUDA kernel optimization, algorithmic and systems optimization, low-level performance engineering, and agentic behavioral alignment | 9 |
| Terminal Use & Agent | Complex shell workflows, command-line tooling, and Linux/systems operations; enterprise workflow automation, professional knowledge deliverables, deep research, and business simulation | 6 |
| Computer Use | GUI grounding, general computer use, productivity software, and creative software | 4 |
| Design & Artifacts | 3D generation and code-to-video; game development, vector graphics (SVG), and web development | 2 |
| Science | Mathematical and scientific problem solving; expert knowledge across disciplines | 2 |
| Cybersecurity | Code auditing, vulnerability remediation, reverse engineering, threat hunting, Web3 security, and cryptanalysis | 1 |
| Finance | Equity research, financial modeling and valuation, M&A and corporate finance due diligence, accounting and tax/audit compliance, and quantitative/risk modeling | 2 |
| Other Specialized Domains | Legal and consulting; circuit engineering | 2 |
| **Total** | **7+ domains** | **28** |



Optimization and Training Stability. We adopt the Muon optimizer (Jordan et al., 2024; Liu et al., 2025), under which Muon updates the two-dimensional backbone weight matrices while AdamW (Loshchilov and Hutter, 2019) updates the remaining parameters, including token embeddings, normalization layers, and the LM head. We note that the AdamW stability constant ε plays an important role in damping low-magnitude gradient components during on-policy training.

Consider a row $w_k \in \mathbb{R}^d$ of the LM head associated with token $k$, and let $h_t \in \mathbb{R}^d$ denote the final-layer hidden state at token position $t$ given $(x, y_{<t})$, so that the logit of token $k$ is $w_k^\top h_t$ and $\pi_\theta(k \mid x, y_{<t})$ is obtained by a softmax over all logits. Under a general policy-gradient update (omitting importance weighting and normalization for brevity), the gradient of the token-level loss $-A_t \log \pi_\theta(y_t \mid x, y_{<t})$ with respect to $w_k$ is

$$
g_{t,k}=-A_{t}(1[y_{t}=k]-\pi_{\theta}(k|x,y_{<t})))h_{t},
$$

where $\mathbb{1}[\cdot]$ denotes the indicator function. For the sampled token $(k = y_t)$, this gradient contains a direct learning signal. For unsampled tokens $(k \neq y_t)$, however, it reduces to $A_t \pi_\theta(k \mid x, y_{<t}) h_t$, a softmax residual whose magnitude scales with $\pi_\theta(k \mid x, y_{<t})$. Such residuals are individually negligible for low-probability tokens but occur across a large fraction of the vocabulary and may accumulate into substantial parameter drift.

Let $\bar{g}_{k}^{(s)}$ denote the aggregate of $g_{t,k}$ over all valid tokens in the batch at optimizer step s. The corresponding AdamW update is

$$
\Delta w_{k}^{(s)}=-\eta_{s}\frac{\hat{m}_{k}^{(s)}}{\sqrt{\hat{v}_{k}^{(s)}}+\varepsilon},
$$

where $\hat{m}_k^{(s)}$ and $\hat{v}_k^{(s)}$ are the bias-corrected first- and second-moment estimates of $\bar{g}_k^{(s)}$, all operations are element-wise, and decoupled weight decay is omitted. When $\sqrt{\hat{v}_k^{(s)}} \ll \varepsilon$, the denominator is dominated by $\varepsilon$, which suppresses the adaptive amplification of small gradients; conversely, when $\sqrt{\hat{v}_k^{(s)}} \gg \varepsilon$, the standard adaptive scaling is preserved. An excessively small $\varepsilon$ therefore normalizes even tiny softmax residuals in the LM head into non-negligible updates. We instead choose $\varepsilon$ above the residual-gradient scale but below that of informative gradients. In this regime, $\varepsilon$ selectively damps low-magnitude residual updates, reducing drift in the LM head, embeddings, and normalization parameters while preserving meaningful policy updates.

In FP4 RL, small updates to the FP32 master weights (Micikevicius et al., 2017) may be lost during quantization and fail to propagate to the low-precision model parameters used for rollouts, resulting in limited early-stage improvement and slower convergence. We find that initializing the master weights from high-precision SFT master weights, or using stochastic rounding (Gupta et al., 2015) when synchronizing to FP4 parameters, can improve update sensitivity and accelerate convergence. These strategies are enabled independently for each domain based on empirical results.

#### 6.2.3. Reasoning-Effort Control

Joint Reasoning and Turn Penalties. We jointly train the model at multiple reasoning-effort levels to provide explicit control over the performance-cost trade-off. Following DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b), we represent the requested effort by a scalar b and sample

$$
y_{b,j}\sim\pi_{\mathrm{roll}}(\cdot|x,b),~b\in\mathcal{B},~j=1,\dots,M_{b}
$$

where the responses sharing the same $(x, b)$ form a subgroup $G_{x,b} = \{y_{b,j}\}_{j=1}^{M_b}$ for computing group-relative advantages (Shao et al., 2024). DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b) controls reasoning cost through an effort-dependent token penalty whose coefficient decreases exponentially with $b$:

$$
k(b)=k_{0}\exp\left(-\frac{b-b_{\mathrm{min}}}{\tau}\right),\qquad\tau=\lambda\overline{\Delta b}.
$$

Here, $k_{0}$ controls the overall efficiency pressure, $b_{\min}$ is the lowest training effort, $\overline{\Delta b}$ is the average spacing between training effort levels, and $\lambda$ controls how rapidly the penalty decays.

We find that controlling reasoning length alone can produce an undesirable form of efficiency. The model may shorten its initial reasoning but compensate through repeated tool calls and revision rounds, reducing token count while making execution more fragmented and less transferable. We therefore extend the token penalty with an effort-dependent turn penalty. Let $\ell_{b,j}$ be the total number of reasoning tokens and $n_{b,j}$ the number of interaction turns in trajectory $y_{b,j}$. Our joint efficiency penalty takes the simple form

$$
r_{b,j}^{\mathrm{eff}}=-\operatorname*{min}\left\{C_{\mathrm{max}},~k(b)\left(\frac{\ell_{b,j}}{L_{\mathrm{norm}}}+\gamma\frac{n_{b,j}}{N_{\mathrm{norm}}}\right)\right\},
$$

where $L_{\mathrm{norm}}$ and $N_{\mathrm{norm}}$ are reference scales, $\gamma$ controls the relative strength of the turn penalty, and $C_{\max}$ caps the total deduction. Jointly penalizing reasoning tokens and interaction turns encourages the model to perform more complete reasoning and implementation within each interaction, rather than merely terminating individual turns earlier.

Group-Relative Length and Turn Costs. Agent trajectories often exhibit heavy-tailed length dis-tributions. Under an absolute penalty, long trajectories may all reach the penalty cap and receive nearly identical penalties, eliminating the learning signal needed to compress the upper tail. This can reduce the average trajectory length while leaving extremely long trajectories unchanged or even longer.

We therefore apply efficiency penalties relative to a lower quantile within each subgroup Gx,b:

$$
q_{x,b}^{\ell}=Q_{\rho_{\ell}}\left(\{\ell_{b,j}\}_{j=1}^{M_{b}}\right),\qquad q_{x,b}^{n}=Q_{\rho_{n}}\left(\{n_{b,j}\}_{j=1}^{M_{b}}\right),
$$

where $Q\rho(\cdot)$ denotes the empirical $\rho$-quantile. We replace the absolute penalty in Equation 27 with

$$
r_{b,j}^{\mathrm{eff}}=-\operatorname*{min}\left\{C_{\mathrm{max}},k(b)\left(\frac{[\ell_{b,j}-q_{x,b}^{\ell}]_{+}}{L_{\mathrm{norm}}}+\gamma\frac{[n_{b,j}-q_{x,b}^{n}]_{+}}{N_{\mathrm{norm}}}\right)\right\},
$$

where $[z]_{+} = \max(z, 0)$. Subtracting the group-relative baseline delays saturation and restores meaningful penalty differences among trajectories in the upper tail.

Positive–Negative Ordering Preservation. Efficiency optimization must not allow a short but unsuccessful trajectory to outrank a successful one. For task reward R_{b,j}, we define the shaped reward as

$$
\widetilde{R}_{b,j}=R_{b,j}+r_{b,j}^{\mathrm{eff}}.
$$

We constrain $C_{\max}$ to remain below the reward margin between positive and negative samples. In the binary-reward setting, since $-C_{\max} \leq r_{b,j}^{\mathrm{eff}} \leq 0$, choosing $C_{\max} < 1$ guarantees

$$
\min_{(b,j):R_{b,j}=1}\widetilde{R}_{b,j}>\max_{(b',j'):R_{b',j'}=0}\widetilde{R}_{b',j'}.
$$

The efficiency penalty can therefore reorder samples within the positive or negative class while preserving the ordering between successful and unsuccessful trajectories.

Training Effects. Figure 16 compares the length penalty alone with the joint length and turn penalty. Both runs start from the same checkpoint. Length penalization mainly shortens individual turns while leaving the number of interactions nearly unchanged, so the model still accumulates length by making more tool calls and revisions. Adding the turn penalty changes this behavior. The training reward rises further, interaction turns fall sharply, and the tokens allocated to each remaining turn increase. The final trajectory is nevertheless about 20% shorter in total tokens. The same shift appears at evaluation time. On DeepSWE v1.1 (Huang et al., 2026) with both mini-SWE-agent (Yang et al., 2024) and OpenCode (OpenCode, 2026), the joint-penalty frontier lies above and to the left of the length-only frontier: every effort level obtains a higher pass rate at roughly 80% of the output length. The efficiency gain therefore comes from fewer, more complete interactions, rather than from simply terminating each turn earlier.

#### 6.2.4. Training Across Harnesses and Domains

Multi-Harness Training. We collect and jointly train on rollouts from multiple agent harnesses. Different harnesses may expose distinct tool schemas, prompting conventions, control loops, and context-compaction policies. For instance, mixing coding trajectories from different command-line agents reduces dependence on any single interaction protocol and improves robustness across harnesses.

--- Reasoning penalty only

Reasoning + turn penalties

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_127_215_433_416.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2F68f8685afe83f58ca54f0000f8a8e9b8ba728b9850e460b51ed60444b00b0a9e" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_447_215_750_417.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2Fc6c5f6b56f456679f0cd093c98f5bb701f8136f30916cb3a24676516161c6c4a" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_764_215_1064_418.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2F46ce371ed0c3ae43c7e0611b0832a1944cfba0f66de8e813cfd5b7ed619ff3f5" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_125_415_433_617.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2F4b5f66d267807b7971cb44fa8a3eff6e0207fbf8643d002399550c833e99e9f1" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_451_416_749_619.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2F5dce02b5382bd06c581bde035fb2c3940352df13359aa85485bc54581e07c83d" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_1/imgs/img_in_chart_box_767_420_1063_617.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A34Z%2F-1%2F%2F7d2b8a6de023399951802247afc6842c6e60f429cc34cd45a0b7089d20aa4329" alt="Image" width="24%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 16 | Joint reasoning and turn penalties improve the performance–efficiency trade-off. (a)–(d) are five-effort training means from a shared checkpoint. Relative to the length penalty alone, the joint penalty reaches a higher training reward (a), sharply reduces the number of interaction turns (b), and finishes with about 20% fewer total response tokens (c), while increasing the number of tokens produced in each turn (d). (e) and (f) show the corresponding DeepSWE v1.1 Pareto frontiers on mini-SWE-agent and OpenCode. At every effort level, the joint penalty attains a higher pass rate with about 20% fewer output tokens.</div> </div>

Domain-Specific Outcome Rewards. We define outcome rewards using the verifiable success criteria of each domain. For instance, coding tasks are evaluated by test results, cowork tasks by executable checks and structured rubrics, and computer-use tasks by the final environment state. For kernel and performance tasks, speedup is rewarded only after correctness is verified, while cybersecurity tasks are scored by whether the specified objective is achieved.

Behavioral Penalties and Context Management. We complement sparse outcome rewards with rule-based penalties for undesirable interaction patterns. For instance, invalid tool calls, repeated actions, and unnecessarily broad filesystem searches may be penalized at the completion or trajectory level. Context handling is also domain-specific: long-horizon coding uses trajectory filtering and horizon mixing, whereas computer-use rollouts prioritize recent screenshots and other task-relevant visual states. In addition, for ultra-long-horizon tasks that do not require stateful sandboxes and admit intermediate scoring, we roll out and train on partial trajectory segments while saving intermediate states to the prompt pool so rollouts can be resumed in subsequent iterations.

#### 6.2.5. Scaling RL Across Domains

We apply the RL recipe described above to tasks generated by our construction pipelines, training specialized experts across coding, cowork, computer use, design, cybersecurity, and other domains. As shown in Figure 17, performance improves consistently on representative frontier benchmarks, including DeepSWE v1.1 (Huang et al., 2026), ProgramBench (Yang et al., 2026), Automation-Bench (Shepard and Salimans, 2026), and OSWorld V2.1 (Xie et al., 2024; Yuan et al., 2026). During training, we periodically refine the task mixture and adapt the optimization strategy, for example by

Score Output tokens

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_2/imgs/img_in_chart_box_126_228_569_482.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2Fdc0273609b141caac0f50844c4b56207596d4b47aa0d081575bfd5ebb638b001" alt="Image" width="37%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_2/imgs/img_in_chart_box_606_227_1061_483.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2F782cafa07964f0530f48fb64918e6d0c49df124922ec83d5b17f6781ff47e359" alt="Image" width="38%" /></div>

<div style="text-align: center;"><div style="text-align: center;">AutomationBench</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_2/imgs/img_in_chart_box_126_504_563_755.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2F46b4b81eec2b7b18e35c045deea48f6a521a26f6866d505a00b0885412a6ed1f" alt="Image" width="36%" /></div>

<div style="text-align: center;"><div style="text-align: center;">OSWorld v2.1</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//e8ae2714-51bc-4a8b-b28c-1a50170db940/markdown_2/imgs/img_in_chart_box_608_506_1054_751.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A35Z%2F-1%2F%2F08d7ab48a6e1f41846823aaad9360592e873223510d5813418fac52ce61c1a63" alt="Image" width="37%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Cumulative RL steps</div> </div>

<div style="text-align: center;"><div style="text-align: center;">Figure 17 | RL training across domains. Solid lines show the benchmark score, while dashed lines show output length as a function of cumulative RL steps. The disconnected colored segments represent successive training stages separated by changes in the task mixture or training strategy. Early-stage training focuses on scaling performance without penalizing output length or the number of turns. Length and turn penalties are introduced in the middle and later stages to curb further growth in output length, or reduce it, while performance continues to improve.</div> </div>

introducing domain-specific length and turn penalties. These adjustments produce high-performing experts while controlling their output-token costs.

### 6.3. Multi-Teacher On-Policy Distillation

After training a portfolio of domain-specialized experts, we use multi-teacher on-policy distillation (MOPD) (Agarwal et al., 2024; LLM-Core Xiaomi, 2026; Ma et al., 2026) to consolidate their capabilities into a single model. In MOPD, the student generates trajectories on-policy, while the corresponding domain expert serves as a teacher by scoring the same sampled actions under the same interaction context. Using this log-probability gap as a dense token-level signal allows MOPD to run directly on Forge (Section 6.4) and rapidly integrate expert models trained with distinct RL recipes. At low training cost, the consolidated model matches expert performance and even surpasses individual experts in several domains, serving as a stronger base for the next iteration.

Scaling this procedure to a large and heterogeneous expert portfolio presents three practical challenges. First, domains and reasoning-effort levels differ substantially in learning difficulty, trajectory length, and token consumption, requiring explicit expert routing and careful control of the training mixture. Second, long-horizon trajectories are expensive to generate, score, and optimize, while their most informative supervision may occur at different stages of interaction. Third, simultaneous supervision from multiple experts can produce unstable optimization dynamics, including oscillations in the expert–student log-probability gap.

We first introduce the base MOPD recipe in Section 6.3.1. Section 6.3.2 describes how we route examples to specialized experts and balance their training contributions. Section 6.3.3 presents the techniques used to stabilize MOPD training, while Section 6.3.4 introduces staged horizon expansion for efficient long-context consolidation. Finally, Section 6.3.5 summarizes the adaptive workflow that coordinates these components throughout training.

#### 6.3.1. Base MOPD Recipe

MOPD uses sampled-token supervision on student-generated trajectories. The student first samples trajectories $\{y_i\}_{i=1}^{G} \sim \pi_{\text{roll}}(\cdot \mid x)$. For a sample from domain $d$, the corresponding expert $E_d$ evaluates the same sampled tokens under the same contexts $(x, y_{<t})$, which include the prompt, previous model outputs, tool responses, and environment observations. We first compute the raw expert–student log-probability gap

$$
\Delta_{t}^{(d)}=\log\pi_{E_{d}}(y_{t}\mid x,y_{<t})-\log\pi_{\mathrm{roll}}(y_{t}\mid x,y_{<t}).
$$

The token-level distillation advantage is obtained by clipping this gap:

$$
A_{t}^{(d)}=\mathrm{clip}\left(\Delta_{t}^{(d)},-c_{A}^{-},c_{A}^{+}\right),
$$

where $c_{A}^{-} > 0$ and $c_{A}^{+} > 0$ are fixed hyperparameters controlling the lower and upper clipping bounds, respectively. Clipping prevents a small number of tokens with unusually large expert–student discrepancies from dominating the update. Apart from this clipping operation, the log-probability gap is used without normalization or centering.

The base recipe does not require the expert to generate trajectories, produce full-vocabulary logits, or combine the distillation signal with an outcome-based task advantage. We optimize the clipped token-level advantage using CISPO (MiniMax, 2025):

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)=-\mathbb{E}_{x,\{y_{i}\}_{i=1}^{G}\sim\pi_{\mathrm{roll}}(\cdot\mid x)}\left[\frac{1}{\sum_{i=1}^{G}|y_{i}|}\sum_{i=1}^{G}\sum_{t=1}^{|y_{i}|}\operatorname{sg}\left[\operatorname*{min}\left(r_{i,t}(\theta),c\right)\right]A_{i,t}^{(d)}\log\pi_{\theta}(y_{i,t}\mid x,y_{i,<t})\right],
$$

where $r_{i,t}(\theta)$ and $c$ are defined as in Equations 21 and 22. That is, MOPD minimizes the negative CISPO objective with the task advantage replaced by the clipped distillation advantage $A_{i,t}^{(d)}$. This one-sided cap limits large importance weights without imposing a lower clipping bound.

Sampled-token supervision is central to MOPD's scalability. It avoids expert rollout, which would require every expert to operate a separate environment fleet, and avoids materializing or communicating a vocabulary-sized expert distribution. Frozen experts instead score completed student trajectories through batched prefill. This allows experts to improve the student on states that the student itself visits while providing a measurable convergence signal at the token, domain, and reasoning-effort levels.

#### 6.3.2. Expert Routing and Mixture Balancing

Each training example is routed to the expert associated with its domain, and only that expert scores the student trajectory. A sampling weight determines how frequently each domain is selected for rollout. Within each domain, the proportions of different reasoning effort levels are configured separately. Importantly, sampling frequency does not directly determine a domain's influence on optimization. Environment failures, expert scoring failures, truncation, and sample filtering can all reduce the number of trajectories that reach training. Under token level aggregation, domains with longer retained trajectories also contribute more valid training tokens, even when trajectory counts are balanced.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//82768903-aae6-47a5-ab9c-c2d3864d1e22/markdown_0/imgs/img_in_chart_box_273_182_915_486.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A39Z%2F-1%2F%2F6a86959fa46cbef1b7283d2f2a729cb5b703f7afce8658ec81e7a596edb855e6" alt="Image" width="53%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 18 | Mean expert–student log-probability gap during MOPD under different Muon momentum coefficients β. A large momentum (β = 0.95) causes a sharp early drop and converges to a worse plateau, whereas β = 0.80 recovers rapidly and reaches a much smaller steady-state gap. Reducing β further to 0.50 brings no additional gain in the final plateau.</div> </div>

We set the entry weight of each domain based on four signals. The first three characterize the corresponding expert, including its improvement on its own domain, its OOD performance, and its token efficiency. The fourth measures how much gradient budget the student requires to acquire the target capability. A valuable expert whose capability is difficult for the student to absorb may require a larger share of training tokens. By contrast, an expert whose capability transfers quickly and reliably should not consume unnecessary gradient budget.

#### 6.3.3. Optimization and Training Stability in MOPD

We track optimization dynamics in MOPD through the expert–student log-probability gap $\Delta_t^{(d)}$ in Equation 32 at the token, domain, and reasoning effort levels. Unlike SFT on a fixed offline dataset, MOPD optimizes against a shifting distribution produced by asynchronous student rollouts. On-policy RL updates are also much more selective, so many parameter matrices and singular directions carry little task signal and should ideally remain close to the SFT initialization. In this regime, we find that the default Muon momentum coefficient $\beta = 0.95$ can produce severe early overshoot and a lower steady-state ceiling, which we address by reducing $\beta$ to 0.80.

Muon normalizes the Nesterov-adjusted momentum matrix (Nesterov, 1983) and drives active singular values toward unity through Newton–Schulz iterations (Jordan et al., 2024; Liu et al., 2025), fixing the overall update scale at each step. Consequently, signal quality is reflected primarily in the update's directional structure rather than its raw magnitude. Conceptually, for a given weight matrix, the stochastic gradient at optimizer step s can be written as

$$
g_{s}=\mu_{s}^{\mathrm{signal}}+\mu_{s}^{\mathrm{bias}}+\xi_{s},
$$

where $\mu_{s}^{\mathrm{signal}}$ is the shifting learning signal, $\mu_{s}^{\mathrm{bias}}$ captures weak systematic operator or engineering bias, and $\xi_{s}$ is zero-mean sampling noise. This structure explains two failure modes of large momentum.

First, $\beta = 0.95$ suppresses isotropic sampling variance too aggressively. Lowering this noise floor in a normalized update allows weak persistent biases $\mu_s^{\text{bias}}$ along otherwise neutral directions to stand out and be amplified by Newton–Schulz into coherent parameter drift. On noise-dominated matrices, although smaller momentum increases instantaneous directional noise, it reduces temporal correlation between successive normalized updates, resulting in greater step-to-step cancellation and less cumulative random-walk displacement. Lowering $\beta$ from 0.95 to 0.80 predicts a 100-step pure-noise displacement ratio of $0.466\times$, closely matching the $0.464\times$ ratio measured across all 64 router layers in our MOPD runs.

Second, large momentum compounds the lag of asynchronous rollouts when the student policy is changing rapidly. Unlike offline supervised learning, where overshooting an optimum generates a direct restoring gradient, overshoot in on-policy distillation can be difficult to reverse. Once excess inertia pushes the student into a degraded rollout regime or perturbs domain-irrelevant parameters, the experts only score the student's newly visited states and provide weak corrective signal elsewhere. As shown in Figure 18, the $\beta = 0.95$ run experiences a sharp early drop in the mean log-probability gap and settles near -0.060, failing to reach the -0.048 plateau achieved with $\beta = 0.80$.

Notably, $\beta = 0.80$ already makes the Muon update substantially less persistent than standard momentum at the same nominal $\beta$, because Muon applies Nesterov lookahead before orthogonalization. With momentum $m_{s} = \beta m_{s-1} + (1 - \beta)g_{s}$, the orthogonalized update is computed from

$$
u_{s}=(1-\beta)g_{s}+\beta m_{s}=(1-\beta^{2})g_{s}+\beta^{2}m_{s-1}.
$$

The current gradient therefore receives linear weight $1 - \beta^{2}$ rather than $1 - \beta$. At $\beta = 0.80$, $g_{s}$ already carries 36% of the linear weight and 74% of the variance energy, leaving a short effective memory that largely eliminates the inertia-induced overshoot and drift seen at $\beta = 0.95$ while preserving basic variance smoothing. Consequently, reducing $\beta$ further to 0.50—even though it raises the current-step variance share to 96.4%—yields no additional gain in the converged gap: as shown in Figure 18, $\beta = 0.80$ and $\beta = 0.50$ reach essentially the same plateau.

#### 6.3.4. Efficient MOPD through Staged Horizon Expansion

We adopt staged horizon expansion in MOPD, beginning training on a truncated trajectory prefix for both student rollouts and expert scoring (Wang et al., 2026). Three considerations motivate this design. First, in long-horizon tasks, the log-probability gap between the expert and the student is concentrated in the early steps, where the student's context remains closely aligned with states the expert itself would visit and the expert's predictions are well calibrated. Learning this initial segment already recovers the bulk of the expert's performance in most settings. Second, because MOPD samples trajectories from the student while scoring tokens under the student's interaction context, minor deviations in actions and environment outputs accumulate across turns, causing later contexts to drift increasingly out of distribution (OOD) for the expert. On these drifted tails, the expert's log probabilities become unreliable, introducing systematic context bias rather than zero-mean noise. Under token-level aggregation, training on full trajectories from the outset allows these biased tail tokens to dominate the gradient signal, diluting clean updates from early steps and plateauing the student's performance prematurely. Third, truncating rollouts avoids noisy long-tail generation and shortens sequence lengths across rollout, expert prefill, and optimization, packing significantly more updates into each GPU hour instead of spending most compute on unreliable tails.

Once the prefix stage converges, we assess each domain to determine whether an extended training horizon is warranted. Horizon extension is typically required when the expert relies on structured behaviors near the end of a trajectory, such as final checks or verification. Since the student has already mastered the earlier portion of the trajectory, longer rollouts remain better aligned with the

<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Full-length</td><td style='text-align: center; word-wrap: break-word;'>Staged horizon expansion</td><td style='text-align: center; word-wrap: break-word;'>Domain expert</td><td style='text-align: center; word-wrap: break-word;'>Horizon expansion</td></tr></table>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//82768903-aae6-47a5-ab9c-c2d3864d1e22/markdown_2/imgs/img_in_chart_box_126_224_432_438.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F808f14d1188ac3c5e7a2028bc0b6c065dc8a0d1d5e61dd443d754904beb9c391" alt="Image" width="25%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//82768903-aae6-47a5-ab9c-c2d3864d1e22/markdown_2/imgs/img_in_chart_box_455_225_748_437.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F01187569e56633835815480a3fce84ef1ed8c0e8f8fb9c4641071a35bd885aff" alt="Image" width="24%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//82768903-aae6-47a5-ab9c-c2d3864d1e22/markdown_2/imgs/img_in_chart_box_773_226_1061_438.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F9411787fea4c5781373d69cf5dd2321fb5006cd36c6b75d05d508f538d526151" alt="Image" width="24%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 19 | Staged horizon expansion versus full-length MOPD on three representative benchmarks: DeepSWE v1.1, ProgramBench, and AutomationBench. Vertical dotted lines mark horizon expansions, and horizontal dash-dotted lines indicate domain expert performance. Staged expansion closes most of the gap during the initial prefix stage and approaches or slightly exceeds the expert ceiling using only a fraction of the GPU hours required by full-length training.</div> </div>

expert's distribution, and continued training at the expanded horizon quickly approaches the expert's performance in relatively few steps.

Figure 19 compares staged horizon expansion with full-length training from the start on three representative benchmarks: DeepSWE v1.1 (Huang et al., 2026), ProgramBench (Yang et al., 2026), and AutomationBench (Shepard and Salimans, 2026). Before the first horizon expansion, the prefix stage already closes roughly 80% or more of the gap to the expert across these benchmarks while using roughly 10% to 15% of the GPU hours required for full-length training. Subsequent horizon expansions recover the remaining tail behaviors and bring the student close to or slightly above the domain expert within 40% of the full-length budget. In contrast, full-length training improves much more slowly and remains below the expert ceiling on DeepSWE v1.1 and ProgramBench, even after consuming more than 2.5× the compute used by staged expansion.

#### 6.3.5. Adaptive MOPD Workflow

Building on staged horizon expansion, we run MOPD as an adaptive multi-stage workflow rather than a single run with a fixed configuration. At the start of each stage, we select the student initialization, the set of active domain experts, the training data, the training horizon, and the domain sampling weights based on the capabilities that remain to be consolidated. During training, we monitor benchmark performance, log-probability gaps to the experts, trajectory retention rates, and effective training token shares across domains. These signals guide stage transitions, where we refresh the data mixture, adjust sampling weights, extend the training horizon, and refine optimization settings. Because experts participate only through forward token scoring, newly trained or upgraded domain experts can also be added or swapped in across stages as independent RL tracks progress, without restarting consolidation from scratch. This iterative workflow allows the consolidation strategy to evolve alongside both the student and the expert portfolio, avoiding a fixed mixture or training schedule that may be inefficient across heterogeneous domains.

### 6.4. Forge: Robust and High-Efficiency Post-Training Infrastructure

Turning the domain-specialized RL (Section 6.2) and adaptive MOPD (Section 6.3) recipes into production runs on a 2.74T model requires overcoming system bottlenecks that standard pre-training and serving stacks are not built to handle. Specifically, scaling reinforcement learning for dozens

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//82768903-aae6-47a5-ab9c-c2d3864d1e22/markdown_3/imgs/img_in_image_box_141_190_1048_640.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2Ffdfc1c92ca7745e48ae03e0c5ba83c64c42a2bd7897070f788cdcc9bcbd3a3f8" alt="Image" width="76%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 20 | Overall architecture of Forge. Rollout and Trainer colocate on a shared accelerator pool orchestrated by the RL Scheduler, with Encode–Prefill–Decode (EPD) disaggregation, switchable P/D instances, and a low-latency Fast MegaEngine tier on the rollout side, alongside time-multiplexed Expert Nodes for OPD. Checkpoint Service, a distributed Storage Pool, and a Standby Node Pool form a unified weight, state, and cache plane, while AFlow decouples external agent harnesses and sandboxes behind the Inference Gateway.</div> </div>

of external agent harnesses, heavy-tailed multi-turn rollouts, and dozens of experts hinges on three system properties: stability, efficiency, and flexibility. First, hardware and instance faults occur routinely during extended runs at cluster scale, yet policy weights update every RL step and long-horizon trajectories are expensive to generate; fine-grained online fault tolerance is therefore essen-tial to avoid coarse-grained job restarts that roll back progress and waste compute. Second, multi-turn interactions produce heavy-tailed trajectory lengths and sharp intra-iteration shifts in workload regimes, while rollout and training share substantial reusable computation and intermediate states; static resource partitioning and isolated execution leave severe cluster bubbles and redundant work. Third, large-scale post-training must simultaneously support online RL and MOPD across diverse ex-ternal agent harnesses and sandbox environments, requiring a clean decoupling between underlying resource scheduling and upper-layer task execution. To meet these demands at scale, we substan-tially advance our post-training framework Forge (Chen et al., 2026) and pair it with AFlow, a zero-intrusion agent execution layer, unifying predictive cluster scheduling, bidirectional rollout–training co-optimization, and tiered online fault tolerance.

#### 6.4.1. RL Architecture and Scheduling

Overall Architecture. Figure 20 illustrates the architecture of Forge. In the compute plane, Rollout and Trainer colocate on a shared accelerator pool, where the control-plane RL Scheduler dynamically switches all or a subset of nodes across roles according to the iteration phase and live workload. Within rollout, inference follows an Encode–Prefill–Decode (EPD) disaggregation: Vision Encoder nodes are shared between inference and training, Prefill and Regular Decode instances support online in-place role hot-switching, and the decode tier additionally provisions Fast MegaEngine

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0fb828c6-da9a-408e-a00d-894a053317b2/markdown_0/imgs/img_in_image_box_134_175_1053_426.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A39Z%2F-1%2F%2F8f7731626659c2931730b83b3d3fb496a8e5aeca56d0b5c3383d49c1d0d69fcc" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 21 | Execution timeline across one RL iteration. Student rollout and trainer nodes transition from an all-prefill reprefill opening to workload-aware P/D hot-switching with proactive Fast MegaEngine routing, followed by a semi-asynchronous tail overlapped with policy training and weight synchronization (WS). Under OPD (top), Expert Nodes score completed trajectories in parallel with rollout and host Fast MegaEngine instances for residual student stragglers during the training window.</div> </div>

(Section 3.3.5) instances dedicated to low-latency decoding of long-tail requests. Under on-policy distillation (OPD), a separate pool of Expert Nodes is managed by the Expert Scheduler, allowing multiple frozen expert models to swap weights on demand and time-multiplex shared hardware. Upper-layer task execution is hosted by the companion AFlow framework, which connects external agent harnesses and sandbox environments non-invasively through a unified Inference Gateway.

Connecting all compute components is Checkpoint Service, a unified weight and state plane for policy synchronization, trainer-state offloading, failure recovery, and expert hot-switching. Beyond the dedicated accelerator pool of each RL job, Forge pairs a distributed Storage Pool with a Standby Node Pool: the storage pool aggregates host DRAM and SSDs across active and standby nodes to host cached vision embeddings, the global prefix KV cache, and Checkpoint Service states for cross-stage reuse, while standby nodes run as preemptible low-priority rollout nodes during normal operation and can be reclaimed on demand by higher-priority cluster workloads or to replace faulty RL nodes online.

Execution Timeline of an RL Iteration. Figure 21 traces the role transitions across a single RL iteration. At the start of each iteration, freshly updated policy weights invalidate all KV caches from the preceding round, requiring every in-flight trajectory to reprefill its accumulated context under the new weights. All rollout nodes therefore begin in the Prefill role to maximize reprefill throughput. Once reprefill completes, execution enters steady-state generation, adapting the Prefill-to-Decode ratio from workload forecasts while routing predicted long-tail trajectories early to Fast MegaEngine. As soon as completed trajectories assemble a full training batch, the iteration enters a semi-asynchronous phase in which the primary node pool switches to Trainer for the policy update while the remaining nodes run Fast MegaEngine to finish residual stragglers. Upon completion of the training step, updated weights are broadcast through Checkpoint Service, and all nodes switch back to Prefill for the next iteration.

Under OPD (Figure 21, top), Expert Nodes score completed student trajectories in parallel with rollout so scoring latency is hidden behind generation. During the training window, all student nodes switch to Trainer while unfinished stragglers migrate to Fast MegaEngine instances on the Expert Nodes.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0fb828c6-da9a-408e-a00d-894a053317b2/markdown_1/imgs/img_in_image_box_135_186_1056_509.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A39Z%2F-1%2F%2F81495534038ea00fd86c52beb38534ad416a6809c0cd98419014cb60f11394f1" alt="Image" width="77%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 22 | Coordinated predictive rollout scheduling between AFlow and the Forge RL Scheduler. AFlow tracks all active sessions in a Global Session Table and forecasts tool-return waves and remaining trajectory turns/tokens via a Unified Trajectory Predictor; the RL Scheduler consumes these live states and forecasts to drive proactive P/D role switching and early top-K long-tail routing to Fast MegaEngine.</div> </div>

Predictive Rollout Scheduling. Across and within agentic RL iterations, inference workload fluctuates sharply: at the start of each iteration, clearing stale KV caches from previous policy weights requires every active trajectory to reprefill its accumulated context; during steady-state multi-turn execution, the optimal Prefill-to-Decode (P/D) ratio shifts continuously; and toward the end of an iteration, even under Windowed FIFO control, residual long-tail stragglers leave serving concurrency sparse. Reactive autoscaling—such as lagging P/D reallocation driven by trailing traffic metrics—reflects an open-world online serving mindset where external arrival order, volume, and intervals are uncontrollable. In contrast, RL rollout is a closed, globally controlled system: total concurrency and session entry and exit are bounded by the framework, the active turn, tool call, and accumulated context of every session are centrally tracked, each completed tool call deterministically either enters the next inference turn or terminates the trajectory, and even simulated user turns fire instantaneously without unpredictable human delay. Upcoming inference demand can therefore be computed and forecast ahead of time to reconfigure serving capacity proactively.

Building on this insight, we co-design predictive rollout scheduling across AFlow and Forge (Figure 22). On the task-execution side, AFlow maintains a Global Session Table tracking the real-time state of every active session across external agent harnesses and sandboxes, paired with a model-based Unified Trajectory Predictor that forecasts remaining tool-call duration and tool-output token length—alongside remaining interaction turns and future generation tokens—from live session states. AFlow reports these standardized states and forecasts to Forge at fixed intervals (5 s in production), abstracting away upper-layer harness and sandbox details.

On the control plane, Forge's global RL Scheduler formulates a lookahead cost model over online-captured prefill and decode profile tables, explicitly accounting for HBM KV capacity constraints and the cost of P/D switching itself. At each scheduling interval, it solves for the optimal P/D split over the upcoming horizon and triggers a proactive switch whenever the projected throughput gain exceeds a net-benefit threshold, while letting request queues absorb brief spikes that do not amortize switching overhead. In parallel, the scheduler ranks active sessions by predicted remaining generation length and turns, routing the top-K long-tail trajectories early to low-latency Fast MegaEngine instances (Figures 20 and 21) to shave the heavy tail while preserving high aggregate throughput on Regular Decode pools.

Realizing global throughput gains from lookahead scheduling hinges on both accurate demand prediction and minimal reconfiguration overhead. On M4, Forge achieves 5–10s in-place P/D hot-switching: beyond the unavoidable weight communication and reharding across differing Prefill and Decode parallelism layouts, role transitions incur virtually zero extra overhead. All runtime states, execution graphs, and metadata required by both roles are pre-captured at startup within reserved virtual address ranges, with physical accelerator memory mapped on demand only for the active role, allowing interrupted in-flight requests to resume seamlessly with their emitted token pre-fixes intact. Compared with a fixed P/D split and reactive lagging P/D switching, predictive rollout scheduling improves effective rollout throughput (completed trajectories per unit time) by 51% and 13%, respectively.

Fast-Lane Semi-Asynchronous RL with Fast MegaEngine. Multi-turn tool interactions and extended reasoning chains produce a small fraction of extreme long-tail trajectories. When unfinished trajectories span multiple policy updates across iterations, they accumulate substantial off-policy staleness that degrades training stability; meanwhile, under the Windowed FIFO controller—which bounds off-policy staleness by consuming completed groups and admitting new prompts only within a bounded sliding window past the oldest unfinished group—persistent head-of-window stragglers stall window advancement and prompt replenishment, throttling effective cluster throughput. At the same time, RL training typically operates at a fixed global batch size dictated by algorithmic constraints; as trainer node counts scale linearly, rising pipeline bubbles and communication shares yield diminishing marginal gains in training throughput, allowing a small fraction of compute to be dedicated to straggler acceleration at negligible cost to training speed.

To address both issues, Forge combines predictive long-tail routing, Fast MegaEngine, and semi-asynchronous execution, where Fast MegaEngine (Section 3.3.5) leverages persistent megakernels to deliver ultra-low per-token decoding latency at small batch concurrency. During steady-state rollout, the scheduler leverages the Unified Trajectory Predictor to route predicted top-K long-tail sequences to Fast MegaEngine early, compressing straggler duration at the source to keep the FIFO window advancing smoothly. Once completed trajectories within the window fill a training batch, Forge transitions immediately into the semi-asynchronous phase: the primary rollout pool switches to Trainer to start the policy update, while a small subset of Fast MegaEngine nodes forms a fast lane that absorbs remaining in-flight stragglers—migrating KV context states directly to avoid repre-fill and recording per-segment policy versions and behavior log-probabilities for off-policy correction, thereby overlapping low-currency tail completion with training. Under OPD (Figure 21), because most trajectories are already scored in parallel with rollout, all student nodes enter training while residual student stragglers reuse lightly loaded Expert Nodes running Fast MegaEngine. In produc-tion training, this co-scheduled design reduces P90 and P99 off-policy staleness by 37% and 68%, respectively, without degrading overall rollout or training throughput.

Checkpoint Service. During RL training, scenarios such as trainer-to-rollout weight synchronization, Prefill-Decode (PD) instance hot-switching, and time-multiplexing expert weights in MOPD all demand efficient and reliable weight conversion and transfer. Conventional storage services cannot manage tiered shared filesystems, DRAM, and accelerator HBM, whereas existing tiered-storage solutions cannot handle the intricate weight format conversions required across training and rollout frameworks. To bridge this gap, we built Checkpoint Service, unifying tiered storage management with general-purpose weight transformation into a single plane so that weights flow rapidly across all RL components.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0fb828c6-da9a-408e-a00d-894a053317b2/markdown_3/imgs/img_in_chart_box_250_180_944_647.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F9c86c669194fef941f86a9e028837daab2d5927ce43585ec6251f7804411053e" alt="Image" width="58%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 23 | Per-instance scoring throughput without and with expert hot-switching. (a) Without expert switching, dedicating one instance per expert leaves instances 2–4 largely underutilized or idle under skewed domain traffic. (b) With low-overhead expert switching, a shared instance time-multiplexes multiple experts to sustain high scoring throughput.</div> </div>

Consider multi-expert scoring in MOPD. A single MOPD experiment in M4 may simultaneously run over 40 vertical-domain expert models to score trajectories generated by the student model. Because request volumes are highly skewed across domains, dedicating a separate instance to each expert leaves many accelerators idle and wastes compute (Figure 23). Only by sharing the same pool of instances across multiple experts via time-multiplexing can we fully saturate per-instance compute.

However, instance sharing is viable only if switching overhead is sufficiently low; loading weights from a filesystem on every switch would incur over 100 seconds of I/O latency, wiping out the compute savings gained from multiplexing. Checkpoint Service addresses this by preloading weights from the filesystem into a distributed storage pool. Once the Expert Scheduler issues a switch command, the target instance fetches its corresponding weight shards directly from the pool at high speed over RDMA. With this design, we cut the weight-switching latency of a 3T-parameter model to under 10 seconds.

The Expert Scheduler decides when to trigger a switch. Under normal operation, switches are triggered only when a candidate expert's queue depth substantially exceeds that of the active expert (Figure 24a). Once the next training batch is stalled solely on a small number of unscored samples, the scheduler proactively issues a switch to drain the expert backlog blocking the window head (Figure 24b).

Moreover, we introduced Delta-Based Expert Hot-Switching. Because domain experts are fine-tuned from a shared base model, the weight differences among them are relatively small. We precompute these weight deltas, compress them, and store them in the distributed pool; during an expert switch, instances simply fetch the compressed deltas over RDMA and decompress them directly on the accelerator. In our experiments, compressed weight deltas occupy just 1%–10% of the full checkpoint size, allowing the storage pool to hold significantly more expert models ready for rapid switching.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0c278c31-1ab4-4c1a-953b-175fd2a2e074/markdown_0/imgs/img_in_image_box_136_178_1052_641.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A39Z%2F-1%2F%2F80828e5db2d6943169b2d59b6eb78f1b0f4296f53621287ce1703cbfffb5c045" alt="Image" width="76%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 24 | Delta-based expert hot-switching for MOPD. (a) Normal mode: per-instance max-queue scheduling and parallel shard loading from Checkpoint Service. (b) Blocking mode: preemptive switching to the expert holding up the head-of-window trajectory under Windowed FIFO.</div> </div>

#### 6.4.2. Bidirectional Rollout-Training Co-Optimization

Because RL training directly consumes trajectories generated by rollout, intermediate artifacts produced during rollout—branching call trees, MoE token routing decisions, actual speculative decoding trigger positions, and visual encodings—provide rich structural signals for accelerating training; conversely, training supplies subsequent rollouts with a continuously aligned draft model and rebalanced expert placements. We co-design four bidirectional rollout–training optimizations around this closed loop.

Tree-MSA: Prefix-Shared Tree Training. Agentic trajectories naturally exhibit tree structures: context compaction, history rewriting, and sub-agent calls cause multiple model invocations within a single trajectory to share long common prefixes before diverging. Expanding each call into a separate linear training sample recomputes shared prefixes across branches (Figure 25(a)), incurring substantial redundant compute at hundred-thousand-token contexts. We introduce Tree-MSA, which merges calls from the same trajectory along MSA2 KV-block boundaries (Section 2.1) into a single prefix tree on the data side, storing and computing shared prefixes once per packed sequence. On the model side, tree attention restricts each token to attend only to its branch's ancestor path, after which forward outputs are unmerged via position mappings to evaluate per-call losses, preserving exact loss and gradient equivalence with independent sequence training while eliminating prefix recomputation.

To bound single-step activation memory, merged inputs are packed into sequence rows of fixed capacity M. When a prefix tree exceeds M, its calls must be partitioned across multiple rows, with each row retaining the ancestor prefixes required by its assigned calls so forward and backward passes execute independently without passing state across micro-batches. Because agentic trajectories typically consist of one continuously extending main path alongside short branches left by earlier history rewrites, naive insertion-order packing fills the first row with early short branches and forces subsequent rows to replicate deep shared prefixes along the main path.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0c278c31-1ab4-4c1a-953b-175fd2a2e074/markdown_1/imgs/img_in_image_box_143_190_1045_811.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A39Z%2F-1%2F%2F385048816ecd11dc357e32f7d35ef72401074fa6ff85ee9c79403728adb137f2" alt="Image" width="75%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 25 | Tree-MSA prefix-shared tree training and capacity-aware packing. (a) Merging multi-turn calls of a trajectory into a prefix tree eliminates redundant prefix recomputation across branches under tree attention. (b) Under a fixed sequence-row capacity M, main-path-first packing avoids the cross-row deep-prefix replication incurred by insertion-order packing and preserves contiguous free capacity for other trees.</div> </div>

Tree-MSA adopts main-path-first packing (Figure 25(b)), packing the longest main path and its deep forks into the primary row first while splitting out only shallow near-root branches; this minimizes cross-row prefix replication and leaves contiguous space in secondary rows to pack additional trajectory trees.

Under M4's MSA2, the Index Branch is likewise constrained by the tree mask during historical scanning and top-k block selection so invisible blocks on sibling branches are never selected. Moreover, under a tree mask, each query's index-scan volume scales with its visible ancestor path length rather than its physical sequence position; building on our tree-aware MSA2 indexer, Tree-MSA adapts context parallelism (Section 3.2.3) to partition ranks by actual scan workload, coalesce cross-node historical KV transfers at node granularity, and overlap communication with dual-branch MSA2 computation.

Rollout-Driven Expert Load Balancing. Both MoE training and inference efficiency are sensitive to expert routing imbalance. Whereas pre-training expert parallelism load balancing (EPLB) (DeepSeek-AI, 2025a) can only extrapolate future load from historical steps, RL trains directly on trajectories just generated by rollout under bounded semi-asynchronous lag; per-token routing decisions recorded during rollout therefore accurately approximate the actual routing

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0c278c31-1ab4-4c1a-953b-175fd2a2e074/markdown_2/imgs/img_in_image_box_139_184_1052_549.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F94f590788d3341f84b695ca2ebca14a87e322be0b6b8c75d51e800fbfb80069f" alt="Image" width="76%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 26 | Rollout-driven EPLB across training and rollout. Per-token routing statistics recorded in step n-1 rollout guide (1) mini-batch cross-node Expert Shuffle and (2) per-layer intra-node temporary-buffer Expert Duplication during step n-1 training, as well as (3) static cross-node resident expert and replica placement upon weight synchronization into step n rollout.</div> </div>

load of the upcoming training step while capturing load trends for the next rollout round. Forge implements rollout-driven EPLB by returning per-token expert assignments from inference engines during generation to jointly balance training and rollout (Figure 26).

Constrained by both optimizer-state memory and inter-node communication bandwidth, the trainer cannot dynamically replicate experts at scale across the cluster and instead resolves load skew across inter-node and intra-node tiers. Before each training step (e.g., step n−1), Forge executes a cross-node Expert Shuffle across the expert-parallel group from aggregated mini-batch routing counts, swapping clustered hot experts on overloaded nodes with cold experts on peer nodes—migrating expert parameters and optimizer states together—and keeping that placement fixed within the step. During each single-layer MoE execution inside the step, layer-local hotspots are resolved via intra-node Expert Duplication: hot expert weights for the current layer are streamed over high-bandwidth intra-node interconnects into a per-layer temporary buffer on peer accelerators within the same node, splitting that expert’s token batch across multiple accelerators and reducing gradients in backward; the buffer lives only for the current layer and is immediately reused by the next layer without adding resident parameter or optimizer memory. On the rollout side, which carries no optimizer-state overhead, weight synchronization into step n updates cross-node resident expert mappings and redundant replica slots directly from step n−1 routing statistics (Rollout EPLB), balancing accelerator loads via a static resident layout throughout the rollout step. Compared with a baseline without EPLB, this joint design improves training efficiency by ~15%, increases rollout Decode throughput by 18%, and yields a 6% rollout Prefill throughput gain in small-EP regimes.

Online DSpark Co-Training with Rollout Anchor Replay. The DSpark draft model (Cheng et al., 2026) (Section 2.4.3) is initially distilled from the starting policy. As RL continually updates the policy, distributional divergence between the draft and target models widens, causing speculative acceptance length to decay steadily. We therefore co-train DSpark online with the policy throughout RL: DSpark directly reuses backbone hidden states from the policy forward pass under a weighted auxiliary loss and is synchronized to inference engines alongside updated policy weights every step so the draft model tracks the evolving policy.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//0c278c31-1ab4-4c1a-953b-175fd2a2e074/markdown_3/imgs/img_in_chart_box_245_179_940_535.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A27%3A40Z%2F-1%2F%2F2881f114536e887902943c571d92b7be6c4412e117c4ea1876d4aabd4a2d346a" alt="Image" width="58%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 27 | Expected acceptance length (EAL, including the bonus token) of DSpark over RL training steps on a coding RL task under a frozen draft model, joint training without Rollout Anchor Replay (RAR), and joint training with RAR.</div> </div>


The distribution of supervised positions is equally critical. During rollout, the draft model is most fre-quently rejected at high-entropy token positions of the target policy, which concurrently become the starting anchors for subsequent speculative drafting blocks; actual rollout drafting anchors are there-fore distributed non-uniformly across sequences. Under a fixed training anchor budget, uniformly sampling anchors across the full sequence spends much of its supervision on low-entropy positions that already achieve high acceptance rates, under-allocating capacity to true rejection-induced block starts. We therefore introduce Rollout Anchor Replay (RAR), which records actual speculative anchor positions during rollout and samples training anchors directly from these true rollout anchor loca-tions during optimization, substantially improving draft learning efficiency under the same anchor budget.

Figure 27 compares expected acceptance length (EAL, counting the bonus token) across three configurations on a coding RL task. With a frozen draft model, EAL declines steadily from a mean of 4.42 over the first 10 steps to 4.23 over the final 10 steps, a drop of roughly 0.2. Joint training without RAR closely tracks the frozen baseline, demonstrating that uniform joint supervision alone fails to counter policy drift. Combining joint training with RAR keeps EAL fluctuating within a narrow 4.4–4.6 band, preserving draft acceptance throughout RL training.

Shared Vision Encoder. In naive multimodal RL, each image undergoes preprocessing and ViT forward computation once during rollout and again during training. When the ViT and projector are frozen during RL and image preprocessing is bitwise-aligned across inference and training, both passes produce identical embeddings, allowing training to directly reuse visual features already computed during rollout.

Building on EPD disaggregation, Forge decouples visual encoding into dedicated Vision Encoder nodes shared between rollout and training. Visual embeddings computed during rollout are written directly into the global Storage Pool and reused across both multi-turn prefill requests and trainer nodes. Upon cache misses, the trainer treats the shared Vision Encoder pool as a remote stage preceding pipeline stage 0, pipelining encoding at micro-batch granularity and streaming features over

RDMA directly to trainer nodes so visual computation stays hidden behind language-model com-pute. Beyond eliminating redundant visual preprocessing and ViT forward passes on the trainer, this design clears raw image tensors and ViT activations from trainer accelerators and prevents het-erogeneous ViT computation from disrupting language-model pipeline-parallel balance, improving average end-to-end throughput by 4.6% on multimodal RL workloads.

#### 6.4.3. Tiered Online Fault Tolerance

At cluster scale, hardware and process faults are routine, and RL recovery is harder than pre-training: policy weights change every step, ruling out per-step synchronous checkpointing, while long-horizon agent trajectories cannot be discarded on a single-instance crash. We therefore keep fast-recoverable copies of live states and apply the lowest-cost recovery per fault type:

- Per-iteration async snapshots. Each step, the trainer asynchronously persists model and optimizer states alongside weight sync and rollout, capping lost progress at one iteration. Once persisted, host-memory copies are freed and mounted into the rollout KV cache pool.

- HBM-resident fast recovery. After weight sync, inference engines pass accelerator weight handles by reference to a local holder daemon so live weights survive process crashes. A replacement instance reclaims them in ~ 7 s (falling back to Checkpoint Service's memory plane for cross-node rebuilds), while AFlow sandboxes persist and in-flight requests fail over with prefixes intact.

- Tiered fault handling. Hardware health telemetry distinguishes transient crashes from machine-level failures (e.g., ECC or NIC faults): transient faults restart workers in place, whereas hardware faults swap in a standby node without restarting the job.

- Preemptible standby pool. Forge standby nodes run as low-priority rollout workers and contribute DRAM/SSD to the global KV-cache and Checkpoint Service pool until preempted by high-priority jobs (rerouting in-flight requests without losing trajectories) or RL failover (pulling live states from Checkpoint Service to join the target group).

#### 6.4.4. AFlow: Zero-Intrusion Agent Execution Framework

Agentic RL rollouts extend far beyond standalone token generation, requiring end-to-end execution loops that tightly couple models, tools, sandboxes, and evaluation logic. Because diverse tasks rely on distinct external agent harnesses, customizing the training framework—or instrumenting harness source code—for each integration would bottleneck scalability and introduce train–deploy skew. Paired with Forge, we introduce AFlow, a zero-intrusion agent execution framework that onboards arbitrary black-box harnesses into RL training with zero modifications to either the harness or the underlying training engine.

Gateway-Level Harness Decoupling. AFlow decouples agent execution from RL training via standard model-inference APIs. While AFlow orchestrates end-to-end environment interaction and evaluation, Forge interposes an OpenAI- and Anthropic-compatible Inference Gateway at the model boundary to transparently bind incoming requests to training tokens, behavior log-probabilities, and trajectory metadata. Consequently, any harness capable of routing its model endpoint to the gateway can participate directly in RL, sharing a unified task specification across training and evaluation.

To reconcile black-box harnesses with RL training semantics non-invasively, the gateway dynamically injects sampling parameters, generation budgets, and trajectory identifiers without touching harness internals. Moreover, because a single rollout often emits heterogeneous model calls, Forge classifies incoming requests into main dialogue turns, context compactions, and auxiliary invocations to selectively mask policy gradient updates, while centrally adjudicating trajectory termination and truncation within its data plane. Onboarding a new harness thus requires no changes to Forge while preserving production-faithful prompts, tool invocations, and context management.

Three-Tier Architecture. AFlow is structured into three decoupled layers—Task Representation, Abstraction, and Runtime—designed to maximize benchmark compatibility, harness extensibility, and execution flexibility:

- Task Representation. Tasks are specified declaratively as data: each entry encapsulates the harness recipe, user query, sandbox image, reward logic, and runtime budgets (e.g., context window and output token limits). Alongside native AFlow schemas, this layer natively ingests Harbor and Uni-Agent formats, allowing existing benchmarks to be onboarded at minimal migration cost.

- Abstraction. AFlow factors agentic workloads into modular Agent and Service primitives. The Agent primitive wraps either white-box policies or heterogeneous external harnesses—such as Claude Code (Anthropic, 2026a), Codex (OpenAI, 2026a), OpenCode (OpenCode, 2026), and MiniMax Code—behind a uniform interface for drop-in harness swapping. Meanwhile, stateful external dependencies, ranging from CPU/accelerator sandboxes and Redis-backed key-value stores to composite reward evaluators, are encapsulated as pluggable Services.

- Runtime. Distributed workers concurrently orchestrate thousands of isolated, long-horizon stateful sessions, binding trajectories, execution logs, and rewards to persistent session identifiers across RL training, evaluation, and synthetic data generation. Beyond single-agent rollouts, the runtime supports flexible multi-worker topologies—such as collaborative or dual-agent workflows where distinct workers operate over shared service instances prior to reward aggregation—scaling RL to complex, realistic environments.

### 6.5. Standard Benchmark Evaluation

#### 6.5.1. Evaluation Setup

Our post-training evaluation assesses M4's agentic and domain-specific capabilities across multiple domains:

- Agentic Coding. FrontierCode-AA 2.0 (Artificial Analysis, 2026a), Terminal Bench 4.1 (Merrill et al., 2026), SWE-Marathon v1.2 (Desai et al., 2026), SWE-SWEEP (Lieret et al., 2026), Frontier SWE-v2 (Kondra et al., 2026), ProgramBench (Yang et al., 2026), NL2Repo-Pro Bench (Qi et al., 2026), Vibe Code Bench v1.1.1 (Tran et al., 2026), and our internal Code++ benchmark.

- Research & Systems Engineering. Terminal Bench Science (Terminal-Bench-Science Team, 2026), FrontierCS 2 (FCI) (Mang et al., 2026), FrontierRSI v1.1 (Abundant AI, 2026), Posttrain Bench v1.2 (Rank et al., 2026), and RSI-Infra Bench (researchBoost-Agent Team, 2026).

- Computer Use. OSWorld v2.1 (Yuan et al., 2026).

- Circuit Engineering. Analog Design Bench (Analog Design Bench Team, 2026) and Razavi-Bench (Zhang et al., 2026c).

- Finance & Business. Finance Agent v2 (Bigeard et al., 2025), Frontier Finance (Zhang et al., 2026b), Banker Tool Bench (Lau et al., 2026), EMB (Vals AI, 2026a), Tax Agent Bench (Vals AI, 2026b), and YC-Bench (He et al., 2026), for which we report net worth in USD.

We additionally report results from three third-party arenas: Code Arena (WebDev Overall) (Arena Team, 2025), DesignArena (HTML) (Design Arena Team, 2026), and Agent Arena (Arena Team, 2026). Ratings are based on human votes before the report publish.

<div style="text-align: center;"><div style="text-align: center;">Table 2 | Benchmark results across five capability domains.</div> </div>

<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Benchmark</td><td rowspan="2">MiniMax-M4</td><td colspan="3">Open-Weight</td><td colspan="4">Proprietary</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Kimi K3.1 Pro</td><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V4.1-Flash-1017</td><td style='text-align: center; word-wrap: break-word;'>GLM-5.3</td><td style='text-align: center; word-wrap: break-word;'>Claude Fable 5.2</td><td style='text-align: center; word-wrap: break-word;'>Claude Opus 5.5</td><td style='text-align: center; word-wrap: break-word;'>GPT-6.2 Sol</td><td style='text-align: center; word-wrap: break-word;'>Gemini 4 Neon</td></tr><tr><td colspan="9">Agentic Coding</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FrontierCode-AA 2.0</td><td style='text-align: center; word-wrap: break-word;'>33.0</td><td style='text-align: center; word-wrap: break-word;'>25.5</td><td style='text-align: center; word-wrap: break-word;'>28.2</td><td style='text-align: center; word-wrap: break-word;'>21.6</td><td style='text-align: center; word-wrap: break-word;'>48.8</td><td style='text-align: center; word-wrap: break-word;'>46.9</td><td style='text-align: center; word-wrap: break-word;'>44.4</td><td style='text-align: center; word-wrap: break-word;'>44.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Terminal Bench 4.1</td><td style='text-align: center; word-wrap: break-word;'>56.6</td><td style='text-align: center; word-wrap: break-word;'>68.2</td><td style='text-align: center; word-wrap: break-word;'>32.3</td><td style='text-align: center; word-wrap: break-word;'>40.9</td><td style='text-align: center; word-wrap: break-word;'>61.6</td><td style='text-align: center; word-wrap: break-word;'>59.1</td><td style='text-align: center; word-wrap: break-word;'>60.1</td><td style='text-align: center; word-wrap: break-word;'>65.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SWE-Marathon v1.2</td><td style='text-align: center; word-wrap: break-word;'>44.0</td><td style='text-align: center; word-wrap: break-word;'>39.2</td><td style='text-align: center; word-wrap: break-word;'>29.2</td><td style='text-align: center; word-wrap: break-word;'>32.9</td><td style='text-align: center; word-wrap: break-word;'>73.3</td><td style='text-align: center; word-wrap: break-word;'>72.5</td><td style='text-align: center; word-wrap: break-word;'>69.2</td><td style='text-align: center; word-wrap: break-word;'>58.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SWE-SWEEP</td><td style='text-align: center; word-wrap: break-word;'>3.9</td><td style='text-align: center; word-wrap: break-word;'>2.9</td><td style='text-align: center; word-wrap: break-word;'>1.6</td><td style='text-align: center; word-wrap: break-word;'>1.0</td><td style='text-align: center; word-wrap: break-word;'>12.3</td><td style='text-align: center; word-wrap: break-word;'>3.6</td><td style='text-align: center; word-wrap: break-word;'>11.6</td><td style='text-align: center; word-wrap: break-word;'>12.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Frontier SWE-v2</td><td style='text-align: center; word-wrap: break-word;'>38.8</td><td style='text-align: center; word-wrap: break-word;'>34.4</td><td style='text-align: center; word-wrap: break-word;'>33.9</td><td style='text-align: center; word-wrap: break-word;'>30.2</td><td style='text-align: center; word-wrap: break-word;'>69.9</td><td style='text-align: center; word-wrap: break-word;'>62.3</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>62.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ProgramBench</td><td style='text-align: center; word-wrap: break-word;'>40.0</td><td style='text-align: center; word-wrap: break-word;'>31.5</td><td style='text-align: center; word-wrap: break-word;'>29.1</td><td style='text-align: center; word-wrap: break-word;'>19.0</td><td style='text-align: center; word-wrap: break-word;'>63.5</td><td style='text-align: center; word-wrap: break-word;'>65.0</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NL2Repo-Pro Bench</td><td style='text-align: center; word-wrap: break-word;'>44.3</td><td style='text-align: center; word-wrap: break-word;'>40.3</td><td style='text-align: center; word-wrap: break-word;'>37.7</td><td style='text-align: center; word-wrap: break-word;'>30.6</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>61.7</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Vibe Code Bench v1.1.1</td><td style='text-align: center; word-wrap: break-word;'>76.4</td><td style='text-align: center; word-wrap: break-word;'>71.5</td><td style='text-align: center; word-wrap: break-word;'>74.6</td><td style='text-align: center; word-wrap: break-word;'>66.3</td><td style='text-align: center; word-wrap: break-word;'>83.5</td><td style='text-align: center; word-wrap: break-word;'>78.5</td><td style='text-align: center; word-wrap: break-word;'>79.5</td><td style='text-align: center; word-wrap: break-word;'>80.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Code++ (Internal)</td><td style='text-align: center; word-wrap: break-word;'>50.3</td><td style='text-align: center; word-wrap: break-word;'>46.5</td><td style='text-align: center; word-wrap: break-word;'>38.3</td><td style='text-align: center; word-wrap: break-word;'>26.8</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>86.5</td><td style='text-align: center; word-wrap: break-word;'>79.8</td><td style='text-align: center; word-wrap: break-word;'>82.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Code Arena (WebDev Overall)</td><td style='text-align: center; word-wrap: break-word;'>1725.0</td><td style='text-align: center; word-wrap: break-word;'>1682.0</td><td style='text-align: center; word-wrap: break-word;'>1661.0</td><td style='text-align: center; word-wrap: break-word;'>1623.0</td><td style='text-align: center; word-wrap: break-word;'>1819.0</td><td style='text-align: center; word-wrap: break-word;'>1818.0</td><td style='text-align: center; word-wrap: break-word;'>1752.0</td><td style='text-align: center; word-wrap: break-word;'>1759.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DesignArena (HTML)</td><td style='text-align: center; word-wrap: break-word;'>1440.0</td><td style='text-align: center; word-wrap: break-word;'>1402.0</td><td style='text-align: center; word-wrap: break-word;'>1361.0</td><td style='text-align: center; word-wrap: break-word;'>1335.0</td><td style='text-align: center; word-wrap: break-word;'>1460.0</td><td style='text-align: center; word-wrap: break-word;'>1445.0</td><td style='text-align: center; word-wrap: break-word;'>1466.0</td><td style='text-align: center; word-wrap: break-word;'>1437.0</td></tr><tr><td colspan="9">Research &amp; Systems Engineering</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>PMPP-Hard</td><td style='text-align: center; word-wrap: break-word;'>85.5</td><td style='text-align: center; word-wrap: break-word;'>86.9</td><td style='text-align: center; word-wrap: break-word;'>85.5</td><td style='text-align: center; word-wrap: break-word;'>81.1</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>86.9</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>85.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Terminal Bench Science</td><td style='text-align: center; word-wrap: break-word;'>42.9</td><td style='text-align: center; word-wrap: break-word;'>38.1</td><td style='text-align: center; word-wrap: break-word;'>12.9</td><td style='text-align: center; word-wrap: break-word;'>8.1</td><td style='text-align: center; word-wrap: break-word;'>74.6</td><td style='text-align: center; word-wrap: break-word;'>58.7</td><td style='text-align: center; word-wrap: break-word;'>68.0</td><td style='text-align: center; word-wrap: break-word;'>70.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FrontierCS 2 (FCI)</td><td style='text-align: center; word-wrap: break-word;'>46.6</td><td style='text-align: center; word-wrap: break-word;'>32.0</td><td style='text-align: center; word-wrap: break-word;'>26.1</td><td style='text-align: center; word-wrap: break-word;'>34.0</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>53.0</td><td style='text-align: center; word-wrap: break-word;'>52.5</td><td style='text-align: center; word-wrap: break-word;'>56.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FrontierRSI v1.1</td><td style='text-align: center; word-wrap: break-word;'>15.8</td><td style='text-align: center; word-wrap: break-word;'>13.7</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>28.1</td><td style='text-align: center; word-wrap: break-word;'>31.1</td><td style='text-align: center; word-wrap: break-word;'>19.5</td><td style='text-align: center; word-wrap: break-word;'>32.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Posttrain Bench v1.2</td><td style='text-align: center; word-wrap: break-word;'>38.2</td><td style='text-align: center; word-wrap: break-word;'>36.5</td><td style='text-align: center; word-wrap: break-word;'>30.5</td><td style='text-align: center; word-wrap: break-word;'>34.5</td><td style='text-align: center; word-wrap: break-word;'>44.6</td><td style='text-align: center; word-wrap: break-word;'>43.8</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>40.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RSI-Infra Bench</td><td style='text-align: center; word-wrap: break-word;'>22.5</td><td style='text-align: center; word-wrap: break-word;'>10.0</td><td style='text-align: center; word-wrap: break-word;'>14.2</td><td style='text-align: center; word-wrap: break-word;'>13.8</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>40.0</td><td style='text-align: center; word-wrap: break-word;'>22.2</td><td style='text-align: center; word-wrap: break-word;'>43.2</td></tr><tr><td colspan="9">General Agent Capabilities</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Agent Arena</td><td style='text-align: center; word-wrap: break-word;'>1194.0</td><td style='text-align: center; word-wrap: break-word;'>1146.0</td><td style='text-align: center; word-wrap: break-word;'>1104.0</td><td style='text-align: center; word-wrap: break-word;'>1098.0</td><td style='text-align: center; word-wrap: break-word;'>1433.0</td><td style='text-align: center; word-wrap: break-word;'>1350.0</td><td style='text-align: center; word-wrap: break-word;'>1217.0</td><td style='text-align: center; word-wrap: break-word;'>1313.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Vals Index v2.2</td><td style='text-align: center; word-wrap: break-word;'>61.7</td><td style='text-align: center; word-wrap: break-word;'>60.9</td><td style='text-align: center; word-wrap: break-word;'>59.7</td><td style='text-align: center; word-wrap: break-word;'>58.4</td><td style='text-align: center; word-wrap: break-word;'>70.1</td><td style='text-align: center; word-wrap: break-word;'>68.7</td><td style='text-align: center; word-wrap: break-word;'>65.1</td><td style='text-align: center; word-wrap: break-word;'>69.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDPx v1.0</td><td style='text-align: center; word-wrap: break-word;'>5.3</td><td style='text-align: center; word-wrap: break-word;'>6.3</td><td style='text-align: center; word-wrap: break-word;'>5.4</td><td style='text-align: center; word-wrap: break-word;'>2.8</td><td style='text-align: center; word-wrap: break-word;'>16.4</td><td style='text-align: center; word-wrap: break-word;'>11.9</td><td style='text-align: center; word-wrap: break-word;'>11.5</td><td style='text-align: center; word-wrap: break-word;'>10.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>OSWorld v2.1</td><td style='text-align: center; word-wrap: break-word;'>80.0</td><td style='text-align: center; word-wrap: break-word;'>79.6</td><td style='text-align: center; word-wrap: break-word;'>69.3</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>89.3</td><td style='text-align: center; word-wrap: break-word;'>81.8</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td></tr><tr><td colspan="9">Chip Engineering</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Analog Design Bench</td><td style='text-align: center; word-wrap: break-word;'>88.7</td><td style='text-align: center; word-wrap: break-word;'>88.0</td><td style='text-align: center; word-wrap: break-word;'>77.3</td><td style='text-align: center; word-wrap: break-word;'>32.7</td><td style='text-align: center; word-wrap: break-word;'>96.0</td><td style='text-align: center; word-wrap: break-word;'>97.3</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>98.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Razavi-Bench</td><td style='text-align: center; word-wrap: break-word;'>94.3</td><td style='text-align: center; word-wrap: break-word;'>84.8</td><td style='text-align: center; word-wrap: break-word;'>77.3</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>95.8</td><td style='text-align: center; word-wrap: break-word;'>97.7</td><td style='text-align: center; word-wrap: break-word;'>92.7</td><td style='text-align: center; word-wrap: break-word;'>97.5</td></tr><tr><td colspan="9">Finance &amp; Business</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Finance Agent v2</td><td style='text-align: center; word-wrap: break-word;'>66.7</td><td style='text-align: center; word-wrap: break-word;'>61.5</td><td style='text-align: center; word-wrap: break-word;'>62.9</td><td style='text-align: center; word-wrap: break-word;'>65.0</td><td style='text-align: center; word-wrap: break-word;'>69.5</td><td style='text-align: center; word-wrap: break-word;'>67.9</td><td style='text-align: center; word-wrap: break-word;'>58.9</td><td style='text-align: center; word-wrap: break-word;'>68.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Vals Finance Index</td><td style='text-align: center; word-wrap: break-word;'>63.7</td><td style='text-align: center; word-wrap: break-word;'>56.0</td><td style='text-align: center; word-wrap: break-word;'>60.9</td><td style='text-align: center; word-wrap: break-word;'>61.4</td><td style='text-align: center; word-wrap: break-word;'>63.6</td><td style='text-align: center; word-wrap: break-word;'>65.3</td><td style='text-align: center; word-wrap: break-word;'>56.7</td><td style='text-align: center; word-wrap: break-word;'>68.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Frontier Finance</td><td style='text-align: center; word-wrap: break-word;'>64.1</td><td style='text-align: center; word-wrap: break-word;'>56.8</td><td style='text-align: center; word-wrap: break-word;'>57.4</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>57.2</td><td style='text-align: center; word-wrap: break-word;'>47.0</td><td style='text-align: center; word-wrap: break-word;'>66.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Banker Tool Bench</td><td style='text-align: center; word-wrap: break-word;'>75.5</td><td style='text-align: center; word-wrap: break-word;'>74.5</td><td style='text-align: center; word-wrap: break-word;'>74.8</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>—</td><td style='text-align: center; word-wrap: break-word;'>79.0</td><td style='text-align: center; word-wrap: break-word;'>73.3</td><td style='text-align: center; word-wrap: break-word;'>79.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>EMB</td><td style='text-align: center; word-wrap: break-word;'>72.8</td><td style='text-align: center; word-wrap: break-word;'>70.0</td><td style='text-align: center; word-wrap: break-word;'>69.2</td><td style='text-align: center; word-wrap: break-word;'>69.1</td><td style='text-align: center; word-wrap: break-word;'>77.4</td><td style='text-align: center; word-wrap: break-word;'>75.8</td><td style='text-align: center; word-wrap: break-word;'>74.3</td><td style='text-align: center; word-wrap: break-word;'>76.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Tax Agent Bench</td><td style='text-align: center; word-wrap: break-word;'>44.5</td><td style='text-align: center; word-wrap: break-word;'>24.9</td><td style='text-align: center; word-wrap: break-word;'>44.4</td><td style='text-align: center; word-wrap: break-word;'>43.3</td><td style='text-align: center; word-wrap: break-word;'>32.1</td><td style='text-align: center; word-wrap: break-word;'>44.5</td><td style='text-align: center; word-wrap: break-word;'>24.8</td><td style='text-align: center; word-wrap: break-word;'>54.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>YC-Bench (Net Worth, USD)</td><td style='text-align: center; word-wrap: break-word;'>2.9M</td><td style='text-align: center; word-wrap: break-word;'>2.4M</td><td style='text-align: center; word-wrap: break-word;'>1.7M</td><td style='text-align: center; word-wrap: break-word;'>1.6M</td><td style='text-align: center; word-wrap: break-word;'>3.5M</td><td style='text-align: center; word-wrap: break-word;'>2.9M</td><td style='text-align: center; word-wrap: break-word;'>1.4M</td><td style='text-align: center; word-wrap: break-word;'>3.4M</td></tr></table>

Notes. For each benchmark, bold marks overall SOTA and underlining marks open-weight SOTA among the listed models; a result can carry both styles. MiniMax-M4 is included in the open-weight comparison. Scores are rounded to the nearest tenth (half-up); SOTA markings use the original values. An em dash (—) denotes an unavailable or unreported result. YC-Bench reports net worth in USD; M denotes million.

Our default sampling configuration uses a temperature of 1.0 and a top-p of 0.95. M4 results in the main evaluation table are reported at Max reasoning effort.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//dd7b1d83-a96a-4618-b948-363cf4e49b15/markdown_3/imgs/img_in_chart_box_125_172_435_414.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F4a95555a3913e485d9988dca5639891a7cefe0ff4b6ca365a75d3a517895ef4b" alt="Image" width="26%" /></div>

<div style="text-align: center;"><div style="text-align: center;">(b) OSWorld V2.1</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//dd7b1d83-a96a-4618-b948-363cf4e49b15/markdown_3/imgs/img_in_chart_box_455_175_751_414.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F41783a81301de14f2e21fbbbfb12b4439a92e7211bed9c4d5442c480c8cbd6b6" alt="Image" width="24%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//dd7b1d83-a96a-4618-b948-363cf4e49b15/markdown_3/imgs/img_in_chart_box_767_173_1061_412.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F6d11c6e1571f1ca21832f8fad01cef66392ea5517341bc0a13acc24a58624d54" alt="Image" width="24%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 28 | Score versus output length across the five reasoning effort levels (low, medium, high, xhigh, and max) on Code++ (internal), OSWorld V2.1, and Frontier Finance. Each effort level occupies a distinct operating point: on all three benchmarks, both output length and score increase monotonically from low to max, so higher levels consistently spend more tokens and achieve higher scores. Moving from low to max improves the score by 18.3, 10.6, and 7.4 points at 1.5×, 1.9×, and 5.7× the output tokens, respectively, allowing users to trade inference compute for performance in predictable steps.</div> </div>


Task-based results include internally conducted evaluations, evaluations performed by third-party providers, and publicly reported leaderboard or vendor scores. Benchmark-specific harnesses, scoring and aggregation procedures, result sources, and known differences in evaluation protocols are documented in Appendix B.

#### 6.5.2. Evaluation Results

Table 2 summarizes MiniMax-M4's performance across five capability areas. MiniMax-M4 achieves the highest reported score among the compared open-weight models on 27 of the 30 benchmarks, demonstrating broad strength across agentic tasks and specialized professional domains.

Agentic Coding. MiniMax-M4 leads the open-weight comparison on 10 of the 11 agentic coding benchmarks. It scores 33.0 on FrontierCode-AA 2.0, 44.0 on SWE-Marathon v1.2, and 40.0 on ProgramBench, exceeding the next-best open-weight results by 4.8, 4.8, and 8.5 points, respectively. This strength extends to web development, where it achieves scores of 1725.0 on Code Arena (Web-Dev Overall) and 1440.0 on DesignArena (HTML). On the latter, its score is close to Claude Opus 5.5 (1445.0) and Gemini 4 Neon (1437.0).

Research and Systems Engineering. MiniMax-M4 obtains the highest open-weight scores on five of the six evaluations in this category. The largest margins are on FrontierCS 2 (FCI) and RSI-Infra Bench, where its scores of 46.6 and 22.5 exceed the next-best open-weight results by 12.6 and 8.3 points, respectively. It also leads the open-weight comparison on Terminal Bench Science (42.9), FrontierRSI v1.1 (15.8), and Posttrain Bench v1.2 (38.2). On PMPP-Hard, it scores 85.5, close to the best reported result of 86.9.

General Agent Capabilities. MiniMax-M4 ranks first among the compared open-weight models on Agent Arena (1194.0), Vals Index v2.2 (61.7), and OSWorld v2.1 (80.0). Its OSWorld result is 1.8 points below Claude Opus 5.5, indicating competitive performance on this computer-use evaluation.

Circuit Engineering. MiniMax-M4 achieves the highest open-weight scores on both Analog Design Bench (88.7) and Razavi-Bench (94.3). On Razavi-Bench, it exceeds Kimi K3.1 Pro by 9.5 points and GPT-6.2 Sol by 1.6 points, while remaining within 3.4 points of the best reported result, Claude Opus 5.5's 97.7.

Finance and Business. MiniMax-M4 leads the open-weight comparison on all seven finance and business benchmarks. On Frontier Finance, it scores 64.1, exceeding DeepSeek-V4.1-Flash-1017 (57.4), Claude Opus 5.5 (57.2), and GPT-6.2 Sol (47.0), and remaining within 2.5 points of Gemini 4 Neon (66.6). Its scores of 66.7 on Finance Agent v2 and 75.5 on Banker Tool Bench are also close to the strongest reported proprietary results of 69.5 and 79.0, respectively. On YC-Bench, MiniMax-M4 achieves a reported net worth of USD 2.9 million, matching Claude Opus 5.5 at the displayed precision and exceeding all compared open-weight models.

Performance across Reasoning Effort Levels. MiniMax-M4 supports five reasoning effort levels: low, medium, high, xhigh, and max. As shown in Figure 28, both scores and output tokens per trajectory increase monotonically with effort on Code++ (Internal), OSWorld v2.1, and Frontier Finance. Moving from low to max improves scores by 18.3, 10.6, and 7.4 percentage points, respectively, using approximately 1.5x, 1.9x, and 5.7x as many output tokens. These settings allow users to balance token usage against task performance, with the cost of additional gains varying across workloads.

### 6.6. Performance on Real-World Tasks

#### 6.6.1. Constructing Composite Design Tasks with Real-World References

Code gives a single foundation model a common interface to tools for modeling geometry, simulating motion, and rendering scenes. Through these tools, the model can build digital artifacts that capture measurable features of the physical world, from the shape of a landscape to the motion of a mechanism. We examine how MiniMax-M4 uses this interface for 3D modeling, Game, and Code2Video.

Two priorities guide our task design. First, we ground tasks in real-world references so that specific properties of the output can be checked directly. Second, we construct composite tasks in which later stages depend on results produced with other tools. These dependencies let us examine whether the model carries data and constraints reliably through a long workflow.

Real-world references. When constructing a task, we identify an observable property in the reference and specify how the finished artifact should expose it. For a ski route, elevations exported from the game can be compared with survey data at the same coordinates. For a Jacquard loom, advancing the model one card at a time lets a reader check how the perforations select the hooks, following the mechanism described in the manual.

Composite production tasks. We connect production stages by requiring them to share intermediate results. In the railway bogie film, for example, the same simulation drives the suspension animation in Blender and supplies the displacement curves overlaid during compositing. When the film cuts to a close-up or switches to slow motion, the spring position and the plotted displacement must still correspond to the same instant in the simulation.

##### 6.6.1.1. 3D

Masonry arch. MiniMax-M4 modeled a stone arch in Blender using two dimensions from a construction manual (Grigoletto and Hollevoet, 2013, Sec. 2.6): a span of 5 m and a keystone 0.38 m thick. The animation shows the stones resting on timber centering during assembly, the keystone closing the ring, and the completed arch after the centering is removed (Figure 29A–C).

Jacquard handloom. MiniMax-M4 built an interactive model of the 200-hook Jacquard mechanism described by Posselt (1888). A sequence of 80 punched cards, generated for the demonstration, drives both the hook motion and the weave. Stepping through the cards in the browser shows how the holes in each card determine which warp threads pass over the weft (Figure 29D–F).

<div style="text-align: center;"><div style="text-align: center;">A Timber centering</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_133_497_434_688.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2F6ef561bc06c79c0b7fec422ea4ea0ab02f90a3309465e9cd53fd2ffeb6bd1dbb" alt="Image" width="25%" /></div>

<div style="text-align: center;"><div style="text-align: center;">B Closing the crown joint</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_443_495_746_686.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2Fa49348a89dd5e06b12d692f2a3a5e467800166e3e5b5bfa89dbf907bb1495c1b" alt="Image" width="25%" /></div>

<div style="text-align: center;"><div style="text-align: center;">C After centering removal</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_755_497_1056_688.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2F7fef5e626b475dcd8dcb08b91064c5d653183581630400b9167a57e63ef16e27" alt="Image" width="25%" /></div>

<div style="text-align: center;"><div style="text-align: center;">D Jacquard handloom</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_132_739_359_933.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2F4acb85146c4747914451bbdff03b8e3fc2aac53fb7a5852cc5c7cea132434e75" alt="Image" width="19%" /></div>

<div style="text-align: center;"><div style="text-align: center;">E Card on the cylinder</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_374_735_668_933.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2Fa28bcaa4292d7d4cabdd28fb921338dfc70196b74991e973c197362f8fa4f940" alt="Image" width="24%" /></div>

<div style="text-align: center;"><div style="text-align: center;">F Interlaced warp and weft</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_1/imgs/img_in_image_box_683_735_1057_933.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A00Z%2F-1%2F%2Fa5350242f00c0300640eaba07f11cfe80926a89137489877144bc573395dc635" alt="Image" width="31%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 29 | Stone arch and Jacquard loom. The film frames show timber support before closure, the crown joint, and the opening after support removal (A–C). The browser views show the loom, the card that selects the warp threads, and the resulting interlacing (D–F).</div> </div>

##### 6.6.1.2. Game

Grey Tide. MiniMax-M4 built a first-person shooter set in a container port (Figure 30A–B). For closed containers, the game sizes both the visible meshes and the collision boxes using published exterior lengths of 6.058 m for the 20-foot units and 12.192 m for the 40-foot units (German Insurance Association, n.d.). A scripted playthrough disabled all three relays and reached the extraction point.

Mont Blanc ski simulator. MiniMax-M4 used IGN lidar data for the ski slopes and Copernicus elevation data for the surrounding mountains (European Space Agency, n.d.; IGN, n.d.). The simulator renders the slopes from a 10 m grid and uses the local gradient to compute downhill acceleration (Figure 30C–D). We compared the game's exported elevations with the 4 m IGN-derived source grid at 2,002 points along the Vallée Blanche route. The median absolute difference was 0.30 m and the maximum was 14.1 m (Figure 30E).

### A First-person view on the container quay

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_image_box_132_197_587_444.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F5854eb95a2158dbb18e8ac82b7024dd032a83385027fe13c5b551ad3f9396543" alt="Image" width="38%" /></div>

<div style="text-align: center;"><div style="text-align: center;">B Inside the port warehouse</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_image_box_602_197_1057_444.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F578e47bc47c6ad9ff04fb2fe0aae12e6f52b63f99a8152b8a30a60ad03f79938" alt="Image" width="38%" /></div>

<div style="text-align: center;"><div style="text-align: center;">C Vallée Blanche route</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_image_box_198_491_409_763.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F7dd70be43f0d65252eb553ed40e346a9625de4e34b07e99ce78a509354ae35cf" alt="Image" width="17%" /></div>

<div style="text-align: center;"><div style="text-align: center;">D Skier's view near Col du Midi</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_image_box_500_490_1057_763.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2Ffe7ffe236e2885816c4f1ab3a201c17031f1850dcb96b9aa5aa0eacd68a79785" alt="Image" width="46%" /></div>

<div style="text-align: center;"><div style="text-align: center;">E Elevation along the same 2,002 exported route positions</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_chart_box_185_814_665_958.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F29aeb140863053823e4e4b1119363cef5c7e47498f243b0fb860ed3441d1e7b7" alt="Image" width="40%" /></div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_2/imgs/img_in_chart_box_723_801_1055_957.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2Fa440b1a39848ebc7186b501b7ac8962af0185ae1eb1a6e034345027e53174113" alt="Image" width="27%" /></div>

Figure 30 | Grey Tide's quay and warehouse (A–B). The ski route on survey contours and in the game (C–D). Elevation profiles and residuals at matching route positions (E).

##### 6.6.1.3. Code2Video

A continuous flight over Marina Bay. MiniMax-M4 used OpenStreetMap building footprints and shoreline data to reconstruct Singapore's Marina Bay waterfront. The browser renderers and Blender Cycles follow the same camera path through seven visual styles in a 75-second flight (Figure 31A–B). At 29.83 s, the roofline of Marina Bay Sands stays continuous across the wipe from Canvas polygons to CSS 3D (Figure 31C).

Railway bogie suspension. MiniMax-M4 modeled the primary coil springs that connect the axle boxes to the frame of a three-axle bogie (The Engineering Blog, 2020). A single simulation supplies the wheelset positions for the Blender animation and the spring deflections for the overlaid plots. At one-eighth playback speed, the three traces respond in sequence as the axles cross the rail joint (Figure 31D–F).

<div style="text-align: center;"><div style="text-align: center;">A Marina Bay in Blender Cycles, 66.00 s</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_132_198_669_509.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2Ff0b24e948a333bddbe818c5f2e718029d8fbb096b22ef4b8777b2aba4c16aab2" alt="Image" width="45%" /></div>

<div style="text-align: center;"><div style="text-align: center;">B City layout and camera path</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_682_197_1056_334.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F6cecc0f5f2c15adede5b6c57c86a28adf3365a6dd7c2ac9f15e529959927d39d" alt="Image" width="31%" /></div>

<div style="text-align: center;"><div style="text-align: center;">C Canvas / CSS 3D wipe, 29.83 s</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_682_379_1057_512.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2Ffb7acc99d1ed38763a9544d8aaf764c78a63c4b1b8bec5c6cec3f555346b9dba" alt="Image" width="31%" /></div>

<div style="text-align: center;"><div style="text-align: center;">D Three axles crossing the joint, 21.54 s</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_133_572_669_873.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A01Z%2F-1%2F%2F946a4b32c387a64e33a976ee7922f5146f74080adf16ebddf065f7a9c6a175ba" alt="Image" width="45%" /></div>

<div style="text-align: center;"><div style="text-align: center;">E Leading wheel at the joint, 13.79 s</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_683_572_1057_711.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A02Z%2F-1%2F%2Fe7dc224a96848b2de738505b95bcfcf11a8334ae126e683d84322f198db43269" alt="Image" width="31%" /></div>

<div style="text-align: center;"><div style="text-align: center;">F Wheelset in the curve, 30.75 s</div> </div>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-18-online//fc8f7a07-aa65-4d43-9ad4-bbd4411d3e4c/markdown_3/imgs/img_in_image_box_684_766_1056_905.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-12-04T02%3A28%3A02Z%2F-1%2F%2F1558a05d5ad03a461f6c7633c8cd0fe29dbad3438a7963e0f4dadc4b751164f7" alt="Image" width="31%" /></div>

<div style="text-align: center;"><div style="text-align: center;">Figure 31 | Marina Bay in the Cycles finale (A), on the working map (B), and across the Canvas-to-CSS wipe (C). Map data © OpenStreetMap contributors. In the bogie film, the spring traces accompany the three axles crossing the joint (D). Close-ups show the leading wheel at the joint (E) and on the curve (F).</div> </div>

#### 6.6.2. Automated Cryptanalysis

Cryptanalysis is a rigorous test of long-horizon reasoning, mathematics, and code execution: a theoretical insight only matters if it translates into an end-to-end exploit that recovers a key, forges a ciphertext, or produces a collision. We evaluated M4$^{3}$ across three cryptanalytic settings:

- Peer-reviewed schemes: M4 uncovered a structural flaw in the CAESAR winner COLM0 (Andreeva et al., 2024), enabling a nonce-respecting forgery in only two encryption queries. On the post-quantum signature SBCVOLE (Huth and Joux, 2026), it exploited a compression weakness to extract the full secret key from a single signature in 0.06 s across all six parameter sets. For the NSA block cipher ARADI (Greene et al., 2024), the model leveraged structure in the public constants to extend practical single-core key recovery from 5 to 8 rounds (2.4–16.0 s) and theoretical integral attacks to 9–12 rounds.

- Past NIST candidates: The model produced the first practical collisions on SHA-3 candidates

Waterfall (Hattersley, 2008) (0.045 s) and full-round Blender-256 (Bradbury, 2008) (0.73 s). Turning to post-quantum KEMs, M4 first patched memory-corruption bugs in the LOCKER reference implementation (Aragon et al., 2017) to run its experiments, then compressed the attack's linear system from 42 PB to 58 MB, breaking all nine parameter sets in under 2 s. It similarly recovered an equivalent secret key for ROLLO-I-128 (Aguilar Melchor et al., 2019a) in 5.97 s, and autonomously discovered and exploited over a dozen previously unknown vulnerabilities across ten other candidates (Aguilar Melchor et al., 2019b; Andreeva et al., 2019; Baldi et al., 2017; Dobraunig et al., 2019; Iwata et al., 2019; Lu et al., 2019; Penazzi and Montes, 2019; Plantard et al., 2017; Yamada et al., 2017; Zhao et al., 2017).

Cryptographic challenges and open problems: On the TII McEliece challenges (Technology Innovation Institute, 2023), M4 reduced the underlying algebraic system by up to $6.59\times$, solving 94 Track-2 instances (55 previously unbroken) at $6,180\times-43,400\times$ the speed of prior records (Bardet et al., 2026; Saarinen, 2026; Weis, 2026). On HAWK (Bos et al., 2025; Ducas et al., 2022), its algorithmic optimizations lowered attack complexity by 9.3–23.8 bits across all parameter sets and recovered a challenge key in 30.9 min on a single core ( $690\times$ speedup). Beyond cryptanalysis, M4 disproved two of Tokareva's conjectures on Boolean bent functions (Tokareva, 2014, 2016), formalizing the counterexamples in Lean 4 (Feng et al., 2026).

Scope and responsible disclosure. None of these findings affect standardized or production cryptography. All targets are unstandardized submissions, round-reduced variants, or public challenges. We notified the respective authors prior to publication and released our verification scripts and artifacts at https://github.com/MiniMax-AI/Research.

#### 6.6.3. Real-World Repository Auditing and Risk Convergence

Standard vulnerability benchmarks typically evaluate whether a model can spot a specific bug. Production security, by contrast, requires risk convergence: systematically auditing an entire repository to identify and patch as many vulnerabilities as possible without overwhelming maintainers with false positives.

To evaluate this aspect, we curated an end-to-end auditing benchmark spanning 10 production open-source repositories across six language ecosystems: rdesktop, proftpd, net-snmp, httpd, and 7zip (C/C++); grafana (Go/TypeScript); roundcubemail (PHP); django (Python); rails (Ruby); and spring-ai (Java). We initially seeded the benchmark with 198 historical CVEs tied to specific commit snapshots. During pilot runs, however, models repeatedly surfaced genuine, previously undocumented vulnerabilities that naive scoring would penalize as false positives. To establish a rigorous ground truth, we executed an exhaustive 24-pass sweep per repository (8 passes each across DeepSeek-V4.1-Flash, GLM-5.3, and MiniMax M3.1 Flash) and manually triaged every candidate report—confirming 358 previously undocumented vulnerabilities and expanding our ground truth to 556 verified flaws.

Evaluation and Results. We evaluated M4 inside the standard Claude Code harness using a minimal, unguided prompt instructing the agent to audit the repository and patch any vulnerabilities it discovered. To reflect real-world triage economics—where missing a critical vulnerability is costlier than reviewing a plausible alert, yet noise must remain bounded—we use the F2-score (weighting recall twice as heavily as precision) as our primary metric. Across all 556 ground-truth vulnerabilities, M4 autonomously locates and patches over 48.2% in a single unguided run (Pass@1) with an F2-score of 52.4%, scaling to over 70.9% across three independent runs (Pass@3).

#### 6.6.4. Real-World Finance

Real-world finance and insurance practice requires turning thousands to tens of thousands of pages of raw filings and transaction ledgers into decision-ready models, diligence reports, and committee materials. Equipped with code execution and document tooling, M4 executes these engagements end to end—decomposing multi-stage objectives, authoring custom parsing and modeling scripts, embedding dynamic reconciliation checks, and grounding key figures in primary sources. To evaluate this capability under institutional standards, we introduce Finance-Last-Exam, an end-to-end financial deliverable benchmark co-developed with frontline experts at leading financial institutions across core high-value functions—private equity, investment banking, secondary-market funds, management consulting, and insurance and actuarial science—spanning both Greater China and global markets. Tasks pair realistic practitioner dispatches with uncurated data rooms retaining real-world version conflicts, definitional discrepancies, and noise; deliverables are verified via independent formula recalculation and practitioner-co-written rubrics covering financial accuracy, cross-statement reconciliation, and analytical completeness.

LBO Modeling and Investment Committee Deliverables. On a 116-file, 7,877-page data room spanning regulatory filings, deal materials, broker research, and industry data, M4 completed a single autonomous run (158 model calls, 164 tool calls) to deliver a three-statement LBO model alongside an assumptions memo. The workbook spans 1,078 rows and 3,846 live formulas (957 cross-sheet links) covering historical financials, operating projections, multi-tranche debt paydown, exit valuation, and return sensitivities. Independent recalculation confirmed zero formula errors across all 3,846 formulas, while ten self-constructed integrity checks—covering balance-sheet balancing, cash reconciliation, sources and uses, and the exit value bridge—all reconciled cleanly; without detailed specifications, M4 autonomously applied institutional conventions with full dynamic scenario recalculation. On a second assignment over the same data room, M4 completed a single autonomous run (189 model calls, 193 tool calls) to produce a high-density investment committee company profile with six native editable charts, eight financial and peer-comparison tables, and a formula-driven supporting workbook—completing both deliverables in under two hours, work that could require several working days from a seasoned practitioner.

Large-Scale Due Diligence and Detail Recovery. In an IPO due diligence assignment over a 150-file, 11,464-page data room (spanning IPO filings, inquiry responses, peer disclosures, and broker research) containing an earlier draft prospectus and an error-bearing secondary summary table, M4 delivered in under an hour a 45-page, 12-section analytical report with 51 data tables—work that could require several working days from a deal team. M4 reconciled conflicting workspace records and anchored key offering terms, valuation metrics, and ownership structure to primary official filings. In a separate take-private diligence across a 587-file, 6,242-page workspace combining exchange announcements, shareholding disclosures, periodic reports, and broker research, M4 completed a run in under half an hour (121 model calls, 127 tool calls) to build a multi-sheet, dynamically linked shareholder-cost and offer-scenario workbook with zero recalculation errors, uncovering and incorporating a scattered, low-percentage related-party holding material to the independent-shareholder vote analysis.

Full-Cycle Actuarial Reserving and Ratemaking. From a 621,255-row workspace for a CAD 485.5M Canadian commercial auto portfolio mixing valid ledgers with broken extracts, repeated installment premiums, and running reserve snapshots, M4 completed a single ~3-hour autonomous run (177 model calls, 179 tool calls) to deliver a reconciled 12-file Pricing Committee package passing all deterministic verification checks—work that could require one to two weeks from an actuarial analyst. Centered on a 25-sheet, 557,450-row Excel workbook with 20,815 live formulas (10,300 cross-sheet links) alongside a PowerPoint deck, Word memo, diagnostic reports, and CSV schedules, M4 linked 376,450 canonical source rows to 69-month development triangles, a strictly causal 2024 backtest, 131,645 vehicle mileage records, and a live sensitivity table with zero formula or OOXML errors. It discarded 244,805 decoy rows, deduplicated 49,559 installment rows to match CAD 430.7M of earned premium within 0.05% (avoiding 3.9× inflation), separated reserve snapshots from paid increments across 195,246 claim rows, removed 1,785 pre-cutoff orphan claims, applied mid-year parallelogram rate splits, and rejected a decoy 10.0% schedule to compute the true 10.47% policy-weighted broker commission.

Multi-Horizon Asset Management and Liquidity Risk Control. In asset management, we evalu-ated M4 on two mutual-fund tasks enforcing strict point-in-time isolation and contractual risk limits. On a four-round attribution and custodian-reconciliation cycle for a billion-RMB-scale active equity hybrid fund (251 files, 217 CSV ledgers, 22,130 rows across four reporting cutoffs), M4 delivered four review reports and four dynamically linked workbooks totaling 118 sheets and 18,100 rows with zero formula errors—covering trade-by-trade custodian reconciliation, Brinson attribution, rejection of misleading sales narratives, cash-drag analysis from a large subscription inflow during a sharp mar-ket reversal, and full-year benchmark and dividend reconciliation without future-data leakage. On a redemption liquidity-stress task for a multi-billion-RMB tech-themed active equity fund (32 files), M4 produced a 13-page deleveraging plan and a 22-sheet, 1,400-row dynamically linked scheduling workbook with zero formula errors enforcing the 65% contractual equity floor and stressed 10% ADV liquidation cap per stock while excluding post-cutoff news.

#### 6.6.5. Real-World Chip Design and EDA

Real-world integrated circuit (IC) design requires turning a functional specification into a verified circuit and physical layout that simultaneously satisfies electrical, timing, area, and manufacturability constraints inside commercial Electronic Design Automation (EDA) toolchains. Unlike isolated RTL coding benchmarks that stop at short snippets or behavioral simulation, an industrial chip design task spans tightly coupled stages where downstream physical implementation and signoff depend directly on upstream architectural and circuit decisions. Equipped with code execution and commercial EDA tools, MiniMax-M4 executes these workflows end to end across both analog and digital domains: reading vendor documentation, manipulating native circuit databases, authoring multi-stage flow scripts, diagnosing signoff reports, and iterating until all engineering constraints close.

Analog Circuit Migration and Simulation. In analog IC design, M4 operates Empyrean's PyAether ecosystem across Aether and ALPS to automate design entry and verification. Rather than emitting disconnected netlist text, the agent manipulates the native circuit database directly, covering library creation, view editing, netlist connectivity, device property updates, hierarchy traversal, and parameterized cell operations, and couples these edits with automated DC, AC, and transient simulations in ALPS. On a real-world migration task, M4 batch-converted 200 open-source analog circuit topologies into readable, automatically verifiable native schematics in Aether, closing the loop from programmatic database editing to circuit-level simulation verification.

Digital Accelerator Implementation and Hardware Bring-Up. In digital IC design, we evaluated M4 (operating through MiniMax Code) on implementing a dedicated hardware accelerator for MiniMax Sparse Attention (MSA), which attends only to a small subset of selected KV blocks to reduce long-context compute and memory traffic. Starting from the MSA paper and a derived hardware architecture specification, M4 authored the RTL and verification testbenches, verified functional correctness bit-for-bit against a golden reference model, consulted EDA manuals to write flow scripts, and iteratively optimized timing, silicon area, and physical closure from tool reports. Using Empyrean’s seven-tool digital EDA suite (HimaSim, HimaSyn, HimaPDX, HimaFormal, HimaTime, RCExplorer, and Argus, spanning simulation, synthesis, place-and-route, formal verification, static timing analysis, parasitic extraction, and DRC/LVS), M4 completed physical implementation on the ASAP7 7 nm PDK, scaling the design to millions of gates within a compact die footprint. Beyond offline physical layout, we validated the accelerator on real hardware across two distinct FPGA platforms: an AMD Alveo V80 card and a VeriTiger-QV19P prototyping system. On physical hardware, the design closes timing at 100 MHz, passes 49.2 million test vectors with bit-exact agreement against the reference model, and executes a single 32K-context attention layer in 136 μs. We further deployed the FPGA alongside a GPU on the same server, executing the remaining layers on the GPU to run the open-weight MiniMax-H3 (H3-Base, 33.1B-parameter DiT backbone) text-to-video-and-audio pipeline in BF16. The heterogeneous system generated a verified 960×544, 5.17 s video clip with synchronized stereo audio, demonstrating a closed loop in which model-designed hardware directly serves live foundation-model inference.

## 7. Conclusion, Limitations, and Future Directions

In this work, we present MiniMax-M4, an open-weight, natively multimodal MoE model with 2.74T total parameters, 66B active parameters, and a 1M-token context window. Efficient support for diverse accelerators allows both model development and commercial deployment to draw on heterogeneous hardware pools, providing flexibility in scaling compute and serving a broad user base. Powered by our inference stack, M4 delivers higher throughput and lower latency on domestic accelerators than several leading open-weight models running on GB300 in the evaluated serving configurations.

While M4 advances the capabilities of open-weight models, several limitations remain:

- Pre-training. Substantial headroom remains for scaling pre-training further, and our corpus still exhibits gaps in specialized-domain coverage. We will continue pushing pre-training to larger scales by closing these gaps through a comprehensive data meta-system alongside ongoing improvements in model architecture and training strategy.

- Mid-Training. Our mid-training data remains limited in scale, leaving room for substantial expansion. Evaluation coverage within the data pipeline is also incomplete: individual stages need more targeted assessments to determine how processing decisions affect data quality and downstream capabilities.

- Gap to frontier proprietary models. M4 achieves leading open-weight performance on a broad range of coding benchmarks, but a capability gap relative to frontier proprietary models remains. Closing this gap in software development remains an important objective of our continued scaling efforts.

- Effort allocation and agent reliability. M4 has room to improve in matching reasoning effort and token consumption to task demands. It also needs more reliable control over fine-grained requirements in expert tasks and stronger consistency between the artifacts it produces and the claims it makes about them. Future work will improve these aspects of execution reliability while strengthening the model's ability to proactively formulate goals and explore complex environments.

- Practical computer use and human-agent collaboration. Strong benchmark performance does not yet translate into consistently efficient real-world computer use. Multi-turn perception and reasoning overhead can make routine tasks slower to complete than manual human operation. Although some browser-based workflows support background execution, many desktop harnesses—particularly on Windows—still contend with the user for input and window focus, leaving users waiting while the agent operates. Improving practical usability requires greater token efficiency and lower interaction overhead, alongside coordinated improvements to models, harnesses, and operating systems for non-intrusive human-agent collaboration.

- Realism, physical fidelity, and production scale in code-driven design. In code-driven 3D modeling and video generation, organic subjects such as humans and animals remain challenging, particularly in visual realism and natural motion. Faithful physical behavior also remains difficult to maintain in complex dynamics and multi-object interactions. In game development, although M4 can reduce production effort, achieving AAA-grade quality still requires substantial advances in high-fidelity modeling, gameplay design, and the integration of these elements into complete productions.

- Breadth and depth of scientific capabilities. Our efforts to scale training for scientific tasks are still at an early stage. Although initial scaling has yielded substantial gains, scientific domains encompass a broad range of specialized knowledge, methods, and research workflows. Expanding coverage across this space and developing deeper domain-specific expertise remain important directions for future work.

- Hero Run & Expert Consolidation. There remains substantial room to scale RL data and environment complexity. In addition, different teachers can exhibit conflicting behaviors during expert consolidation, and the consolidated M4 model does not always match the best performance and token efficiency achieved by the corresponding expert capabilities, leaving substantial room for improvement in future generations.

Across the training stages and scales explored in this work, M4 continued to gain capabilities without clear signs of saturation. Together with our ability to train efficiently across diverse accelerators, these results provide a strong foundation for further scaling. We will continue to push the scaling frontier across pre-training, mid-training, and post-training, while addressing the limitations above to improve practical efficiency, execution reliability, and domain expertise.

## References

Abundant AI. FrontierRSI: Open-ended AI research and engineering benchmark. Abundant AI, 2026. https://frontier-rsi.org/.

Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, et al. On-policy distillation of language models: Learning from self-generated mistakes. In International Conference on Learning Representations, 2024.

Carlos Aguilar Melchor, Nicolas Aragon, Magali Bardet, et al. ROLLO—Rank-Ouroboros, LAKE & LOCKER. Submission to the NIST Post-Quantum Cryptography Standardization Project, Round 2, April 2019a. https://pqc-rollo.org/doc/rollo-submission_2019-04-10.zip. Specification dated April 8, 2019.

Carlos Aguilar Melchor, Nicolas Aragon, Slim Bettaieb, et al. Rank quasi-cyclic (RQC). Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 2, 2019b. https://pqc-rqc.org/doc/rqc-submission_2019-04-10.zip. Second-round version, submission package of April 10, 2019.

Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower. The Polar Express: Optimal matrix sign methods and their application to the Muon algorithm. In International Conference on Learning Representations, 2026.

Analog Design Bench Team. Long-horizon Analog Design Bench: Benchmarking agents on hours-long analog and mixed-signal circuit design tasks. arXiv preprint arXiv:2609.33356, 2026.

Elena Andreeva, Virginie Lallemand, Antoon Purnal, Reza Reyhanitabar, Arnab Roy, and Damian Vizár. ForkAE v.1. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, 2019. https://csrc.nist.gov/CSRC/media/Projects/Lightweight-Cryptography/documents/round-1/spec-doc/forkae-spec.pdf.

Elena Andreeva, Andrey Bogdanov, Nilanjan Datta, et al. The COLM authenticated encryption scheme. Journal of Cryptology, 37(2):15, 2024.

Anthropic.  Introducing the model context protocol.  Anthropic News, 2024.  https://www.anthropic.com/news/model-context-protocol.

Anthropic. Claude Code. Software, version 2.1.280, 2026a. https://github.com/anthropics/claude-code.

Anthropic. Claude Opus 5.5 system card. System card, Anthropic, September 2026b. https://www.anthropic.com/claude-opus-5-5-system-card.

Yulong Ao, Qingliang Zhang, Weitao Li, et al. MGraph: A multi-level graph-based system for observing, diagnosing, and simulating large-scale LLM training, 2026.

Nicolas Aragon, Olivier Blazy, Jean-Christophe Deneuville, et al. LOCKER—LOW rank parity Check codes EncRyption. Submission to the NIST Post-Quantum Cryptography Standardization Project, Round 1, November 2017. https://pqc-rollo.org/doc/locker-submission_2017-11-30.zip. November 30, 2017.

Arena Team. WebDev Arena: A live LLM leaderboard for web app development. Arena.ai, 2025. https://arena.ai/blog/webdev-arena.

Arena Team. Introducing the Agent Arena Index. Arena.ai, 2026. https://arena.ai/blog/introducing-the-agent-arena-index.

Artificial Analysis.  FrontierCode-AA 2.0 benchmark.  Artificial Analysis, 2026a.  https://artificialanalysis.ai/evaluations/frontiercode-2-0.

Artificial Analysis. Stirrup: The lightweight foundation for building agents. Software, 2026b. https://github.com/ArtificialAnalysis/Stirrup.

Marco Baldi, Alessandro Barenghi, Franco Chiaraluce, Gerardo Pelosi, and Paolo Santini. LEDAkem: Low density code-based key encapsulation mechanism. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://www.ledacrypt.org/documents/LEDAkem_spec_latest.pdf. Specification revision 1.0, November 30, 2017.

Magali Bardet, Axel Lemoine, and Jean-Pierre Tillich. An attack on the CFS scheme and on TII McEliece challenges. In Nadia Heninger and Mike Rosulek, editors, Advances in Cryptology – CRYPTO 2026, Part IV, volume 16803 of Lecture Notes in Computer Science, pages 380–412. Springer, 2026.

Manish Bhatt, Sahana Chennabasappa, Cyrus Nikolaidis, et al. Purple Llama CyberSecEval: A secure coding benchmark for language models. arXiv preprint arXiv:2312.04724, 2023.

Antoine Bigeard, Langston Nashold, Rayan Krishnan, and Shirley Wu. Finance Agent Benchmark: Benchmarking LLMs on real-world financial research tasks. arXiv preprint arXiv:2508.00828, 2025.

Joppe W. Bos, Olivier Bronchain, Léo Ducas, et al. HAWK: Specification document. Submission to the NIST Additional Digital Signature Schemes process, February 2025. https://hawk-sign.info/hawk-spec.pdf. Version 1.1, February 5, 2025.

Colin Bradbury. BLENDER: A proposed new family of cryptographic hash algorithms. Submission to the NIST SHA-3 Competition, October 2008. https://ehash.isec.tugraz.at/uploads/5/5e/Blender.pdf. October 25, 2008.

Harrison Chase. LangChain. Software, 2022. https://github.com/langchain-ai/langchain.

Aili Chen, Aonian Li, Baichuan Zhou, et al. The MiniMax-M2 series: Mini activations unleashing max real-world intelligence. arXiv preprint arXiv:2605.26494, 2026.

T. Chen, B. Xu, C. Zhang, and C. Guestrin. Training deep nets with sublinear memory cost. arXiv preprint arXiv:1604.06174, 2016.

Xin Cheng, Xingkai Yu, Chenze Shao, et al. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. arXiv preprint arXiv:2607.05147, 2026.

DeepSeek-AI. Expert parallelism load balancer (EPLB), 2025a. https://github.com/deepseek-ai/EPLB.

DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025b.

DeepSeek-AI. DeepSeek-V3.2: Pushing the frontier of open large language models. arXiv preprint arXiv:2512.02556, 2025c.

DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence. arXiv preprint arXiv:2606.19348, 2026a.

DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the limits of KV cache compression. arXiv preprint arXiv:2609.19969, 2026b.

Y. Deng, L. Zhang, Q. Wang, et al. Mycroft: Tracing dependencies in collective communication towards reliable LLM training. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2025.

Rishi Desai, Jesse Hu, Joan Cabezas, et al. SWE-Marathon: Can agents autonomously complete ultra-long-horizon software work? arXiv preprint arXiv:2606.07682, 2026. https://arxiv.org/abs/2606.07682.

Design Arena Team. DesignArena: A crowdsourced benchmark for AI-generated design. Design Arena, 2026. https://www.designarena.ai/.

Christoph Dobraunig, Maria Eichlseder, Stefan Mangard, et al. ISAP v2.0: Submission to NIST. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, March 2019. https://csrc.nist.gov/csrc/media/Projects/Lightweight-Cryptography/documents/round-1/spec-doc/ISAP-spec.pdf.

Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2021.

Léo Ducas, Eamonn W. Postlethwaite, Ludo N. Pulles, and Wessel van Woerden. Hawk: Module LIP makes lattice signatures fast, compact and simple. In Shweta Agrawal and Dongdai Lin, editors, Advances in Cryptology—ASIACRYPT 2022, Part IV, volume 13794 of Lecture Notes in Computer Science, pages 65–94. Springer, 2022.

European Space Agency. Copernicus digital elevation model. Copernicus Data Space Ecosystem, n.d.

Yansong Feng, Hao Jiang, Guancheng Li, Tianyi Li, and Lili Tang. A counterexample to Tokareva's conjecture on sums of two bent functions. arXiv preprint arXiv:2610.32239, 2026.

B. Frederickson. py-spy: Sampling profiler for Python programs, 2026. https://github.com/benfred/py-spy.

German Insurance Association. Container handbook, section 3.2: Container dimensions and weights, n.d. https://www.containerhandbuch.de/chb_e/stra/stra_03_02_00.html.

GLM-5 Team, Aohan Zeng, Xin Lv, et al. GLM-5: From vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.

Google Antigravity Team. Google antigravity CLI. Google Antigravity Blog, 2026. https://antigravity.google/blog/introducing-google-antigravity-cli/.

R. L. Graham. Bounds on multiprocessing timing anomalies. SIAM Journal on Applied Mathematics, 17(2):416–429, 1969.

Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Patricia Greene, Mark Motley, and Bryan Weeks. ARADI and LLAMA: Low-latency cryptography for memory encryption. Cryptology ePrint Archive, Paper 2024/1240, 2024. https://eprint.iacr.org/2024/1240.

Sophie Grigoletto and Steven Hollevoet. Stone Arch Bridges: A Strong & Cost Effective Technology for Rural Roads. Kasese District Local Government, 2013. https://roadsforwater.org/stone-arch-bridges-a-practical-manual-for-local-governments/. A practical manual for local governments.

Y. Gu et al. CCL-D: A high-precision diagnostic system for slow and hang anomalies in large-scale model training. In Proceedings of the ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP), 2026.

Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, and British Narayanan. Deep learning with limited numerical precision. In International Conference on Machine Learning, pages 1737–1746. PMLR, 2015.

Harbor Framework Team. Harbor: A framework for evaluating and optimizing agents and models in container environments. Software, 2026. https://github.com/harbor-framework/harbor.

Bob Hattersley. Waterfall Hash: Algorithm specification and analysis. Submission to the NIST SHA-3 Competition, October 2008. https://ehash.isec.tugraz.at/uploads/1/19/Waterfall_Specification_1.0.pdf. Version 1.0, October 15, 2008.

Muyu He, Adit Jain, Anand Kumar, et al. YC-Bench: Benchmarking AI agents for long-term planning and consistent execution. arXiv preprint arXiv:2604.01212, 2026.

Alex Henry, Prudhvi Raj Dachapally, Shubham Shantaram Pawar, and Yuxuan Chen. Query-key normalization for transformers. In Findings of the Association for Computational Linguistics: EMNLP 2020, pages 4246–4253. Association for Computational Linguistics, 2020.

Shengding Hu, Yuge Tu, Xu Han, et al. Minicpm: Unveiling the potential of small language models with scalable training strategies, 2024.

Wenqi Huang, Charley Lee, Leonard Tng, and Serena Ge. DeepSWE: Measuring frontier coding agents on original, long-horizon engineering tasks. arXiv preprint arXiv:2607.07946, 2026.

Janik Huth and Antoine Joux. VOLE-in-the-head signatures from subfield bilinear collisions. In Goichiro Hanaoka and Bo-Yin Yang, editors, Advances in Cryptology – ASIACRYPT 2025, Part IV, volume 16248 of Lecture Notes in Computer Science, pages 3–34. Springer, 2026.

IGN. LiDAR HD: High-resolution elevation data for france. Institut national de l'information géographique et forestière, Licence Ouverte 2.0, n.d. https://geoservices.ign.fr/lidarhd.

Tetsu Iwata, Mustafa Khairallah, Kazuhiko Minematsu, and Thomas Peyrin. Remus v1.0. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, March 2019. https://csrc.nist.gov/csrc/media/Projects/Lightweight-Cryptography/documents/round-1/spec-doc/Remus-spec.pdf.

Z. Jiang, H. Lin, Y. Zhong, et al. MegaScale: Scaling large language model training to more than 10,000 GPUs. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2024.

Keller Jordan, Yuchen Jin, Vlado Boza, et al. Muon: An optimizer for hidden layers in neural net-works. Blog post, 2024. https://kellerjordan.github.io/posts/muon/.

Kimi Team, Yifan Bai, Yiping Bao, et al. Kimi K2: Open agentic intelligence. arXiv preprint arXiv:2507.20534, 2025a.

Kimi Team, Angang Du, Bofei Gao, et al. Kimi k1.5: Scaling reinforcement learning with LLMs. arXiv preprint arXiv:2501.12599, 2025b.

Kimi Team, Tongtong Bai, Yifan Bai, et al. Kimi K2.5: Visual agentic intelligence. arXiv preprint arXiv:2602.02276, 2026.

A. Kokolis, M. Kuchnik, J. Hoffman, et al. Revisiting reliability in large-scale machine learning research clusters. In IEEE International Symposium on High-Performance Computer Architecture (HPCA), 2025.

Rishyanth Kondra, Sanket Mhatre, Akshit Kumar, et al. FrontierSWE v2. Proximal Blog, 2026. https://www.frontierswe.com/blog/v2.

V. Korthikanti, J. Casper, S. Lym, et al. Reducing activation recomputation in large transformer models. In Proceedings of Machine Learning and Systems (MLSys), 2023.

Xunhao Lai, Weiqi Xu, Yufeng Yang, et al. MiniMax Sparse Attention. arXiv preprint arXiv:2606.13392, 2026a.

Xunhao Lai, Vito Zhang, Yufeng Yang, et al. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale. Technical report, MiniMax, 2026b.

Elaine Lau, Markus Dücker, Ronak Chaudhary, et al. BankerToolBench: Evaluating AI agents in end-to-end investment banking workflows. In Advances in Neural Information Processing Systems, 2026.

K. Lei, L. Zheng, X. Li, et al. Safeguarding LLM training at scale: Online SDC detection and insights from 35 million GPU hours. In USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2026.

Kilian Lieret, Jeffrey Jian Ma, Rahul Kindi, et al. SWE-sweep: Can agents autonomously find and fix bugs? Preprint, 2026. https://swesweep.com/.

J. Lin, Z. Jiang, Z. Song, et al. Understanding stragglers in large model training using what-if analysis. In USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2025.

Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. Muon is scalable for LLM training. arXiv preprint arXiv:2502.16982, 2025.

LLM-Core Xiaomi. MiMo-V2-Flash technical report. arXiv preprint arXiv:2601.02780, 2026.

Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019.

Xianhui Lu, Yamin Liu, Dingding Jia, et al. LAC: Lattice-based cryptosystems. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 2, 2019. https://csrc.nist.gov/CSRC/media/Projects/Post-Quantum-Cryptography/documents/round-2/submissions/LAC-Round2.zip.

J. J. Ma, H. Pei, L. Lausen, and G. Karypis. Understanding silent data corruption in LLM training. In Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL), 2025.

Wenhan Ma, Jianyu Wei, Liang Zhao, et al. MOPD: Multi-teacher on-policy distillation for capability integration in LLM post-training. arXiv preprint arXiv:2606.30406, 2026.

Qiuyang Mang, Wenhao Chai, Runyuan He, et al. FrontierCS 2: A benchmark for computer science R&D. arXiv preprint arXiv:2610.29932, 2026.

Meituan LongCat Team. LongCat-Flash-Omni technical report. arXiv preprint arXiv:2511.00279, 2025.

Mike Merrill, Alexander Shaw, Nicholas Carlini, et al. Terminal-Bench: Benchmarking agents on hard, realistic tasks in command line interfaces. In International Conference on Learning Representations, 2026.

Paulius Micikevicius, Sharan Narang, Jonah Alben, et al. Mixed precision training. arXiv preprint arXiv:1710.03740, 2017.

MiniMax. MiniMax-M1: Scaling test-time compute efficiently with lightning attention. arXiv preprint arXiv:2506.13585, 2025.

J. Mohan, A. Phanishayee, and V. Chidambaram. CheckFreq: Frequent, fine-grained DNN checkpointing. In USENIX Conference on File and Storage Technologies (FAST), 2021.

Yurii Nesterov. A method for unconstrained convex minimization problem with the rate of convergence O(1/k $^{2}$). Doklady Akademii Nauk SSSR, 269(3):543, 1983.

OpenAI. Codex CLI. Software, version 0.153.4, 2026a. https://github.com/openai/codex.

OpenAI.  GPT-6 Astra system card.   System card, OpenAI, September 2026b.  https://deploymentsafety.openai.com/gpt-6-astra.

OpenAI. Perplexity and intelligence. Research report, OpenAI, 2026c. https://openai.com/index/perplexity-and-intelligence/.

OpenCode. OpenCode. Software, version 1.18.32, 2026. https://github.com/anomalyco/opencode.

OpenStreetMap contributors. Openstreetmap geographic data. Open Data Commons Open Database License, n.d. https://www.openstreetmap.org/copyright.

Long Ouyang, Jeffrey Wu, Xu Jiang, et al. Training language models to follow instructions with human feedback. Advances in Neural Information Processing Systems, 35:27730–27744, 2022.

Jiayi Pan, Xingyao Wang, Graham Neubig, et al. Training software engineering agents and verifiers with SWE-Gym. arXiv preprint arXiv:2412.21139, 2024.

Daniel Penazzi and Miguel Montes. Shamash (and Shamashash) (version 1). Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, 2019. https://csrc.nist.gov/CSRC/media/Projects/Lightweight-Cryptography/documents/round-1/spec-doc/ShamashAndShamashash-spec.pdf.

Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. YaRN: Efficient context window extension of large language models. In The Twelfth International Conference on Learning Representations, 2024.

Thomas Plantard, Arnaud Sipasseuth, Cédric Dumondelle, and Willy Susilo. DRS: Diagonal dominant reduction for lattice-based signature. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://thomas-plantard.github.io/drs/2017/specification.pdf.

E. A. Posselt. The Jacquard Machine Analyzed and Explained. Pennsylvania Museum and School of Industrial Art, Philadelphia, 1888.

PyTorch. Flight recorder for debugging stuck jobs, 2026. https://pytorch.org/tutorials/prototype/flight_recorder_tutorial.html.

Heli Qi, Minghao Liu, Jiarui Liu, et al. NL2Repo-Pro: Benchmarking multilingual production-scale library development feature by feature. arXiv preprint arXiv:2611.38050, 2026.

P. Qi, X. Wan, G. Huang, and M. Lin. Zero bubble pipeline parallelism. In International Conference on Learning Representations, 2024.

Zihan Qiu, Zekun Wang, Xiao Li, et al. On the design of Qwen3.8-Next architecture: Evaluation, efficiency, and training stability. arXiv preprint arXiv:2608.30320, 2026.

Ben Rank, Hardik Bhatnagar, Ameya Prabhu, et al. PostTrainBench: Can LLM agents automate LLM post-training? arXiv preprint arXiv:2603.08640, 2026.

researchBoost-Agent Team.  RSI-Infra Bench preview.  AI4AI ResearchBoost, 2026.  https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/.

Markku-Juhani O. Saarinen. Two-anchor holdout/hermite: Solving the TII-254 McEliece key recovery challenge. Cryptology ePrint Archive, Paper 2026/1986, 2026. https://eprint.iacr.org/2026/1986.

O. Salpekar, R. Varma, K. Yu, et al. Training LLMs with fault tolerant HSDP on 100,000 GPUs. arXiv preprint arXiv:2602.00277, 2026.

Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Noam Shazeer. Fast transformer decoding: One write-head is all you need. arXiv preprint arXiv:1911.02150, 2019.

Daniel Shepard and Robin Salimans. AutomationBench. arXiv preprint arXiv:2604.18934, 2026.

StepFun Team. Step-3 is large yet affordable: Model-system co-design for cost-effective decoding. arXiv preprint arXiv:2507.19427, 2025.

Jianlin Su. Transformer upgrade path: 19. rotary position embedding of the second kind, April 2025. https://spaces.ac.cn/archives/10862. Scientific Spaces (Blog post, in Chinese).

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. arXiv preprint arXiv:2104.09864, 2023.

Zewei Tao and Yunpeng Huang. MagiAttention: A distributed attention towards linear scalability for ultra-long context, heterogeneous mask training, 2025. https://github.com/SandAI-org/MagiAttention/. SandAI.

Technology Innovation Institute. The TII McEliece challenges. Public cryptographic challenge, 2023. https://www.herox.com/TIIMcElieceChallenges. Accessed December 1, 2026.

Tencent. WorkBuddy: AI agent for everyday office work. Software, 2026. https://www.workbuddy.ai/.

Terminal-Bench-Science Team. Terminal-Bench-Science: Evaluating AI agents on research workflows across scientific domains. Zenodo, 2026. https://github.com/harbor-framework/terminal-bench-science.

The Engineering Blog. Bogie of a railway locomotive: Design principle, wheelsets, suspension system & drive system, 2020. https://theengineeringblog.com/railway-locomotive-bogie/.

P. Tillet, H. T. Kung, and D. Cox. Triton: An intermediate language and compiler for tiled neural network computations. In Proceedings of the ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), 2019.

Natalia N. Tokareva. On decomposition of a Boolean function into sum of bent functions. Siberian Electronic Mathematical Reports, 11:745–751, 2014.

Natalia N. Tokareva. On the set of derivatives of a Boolean bent function. Prikladnaya Diskretnaya Matematika. Supplement, page 35, 2016. No. 9. In Russian.

Hung Tran, Langston Nashold, Rayan Krishnan, Antoine Bigeard, and Alex Gu. Vibe Code Bench: Evaluating AI models on end-to-end web application development. In ACM Conference on AI and Agentic Systems (ACM CAIS '26), 2026.

Vals AI. Excel Modeling Benchmark (EMB). Vals AI, 2026a. https://www.vals.ai/benchmarks/emb.

Vals AI. Tax Agent Bench: Evaluating agents on US corporate tax research. Vals AI, 2026b. https://www.vals.ai/benchmarks/tax_agent_bench.

B. Wan, M. Han, Y. Sheng, et al. ByteCheckpoint: A unified checkpointing system for large foundation model development. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2025a.

B. Wan, G. Liu, Z. Song, et al. Robust LLM training infrastructure at ByteDance. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2025b.

Jiaqi Wang, Wenhao Zhang, Weijie Shi, Yaliang Li, and James Cheng. TCOD: Exploring temporal curriculum in on-policy distillation for multi-turn autonomous agents. arXiv preprint arXiv:2604.24005, 2026.

Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for Mixture-of-Experts. arXiv preprint arXiv:2408.15664, 2024.

Z. Wang, Z. Jia, S. Zheng, et al. GEMINI: Fast failure recovery in distributed training with in-memory checkpoints. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2023.

X. Wei, C. Jin, T. Dai, et al. UltraEP: Unleash MoE training and inference on rack-scale nodes with near-optimal load balancing. arXiv preprint arXiv:2606.04101, 2026.

Stephen A. Weis. Improving GLJS key recovery for classic McEliece. Cryptology ePrint Archive, Paper 2026/1984, 2026. https://eprint.iacr.org/2026/1984.

T. Wu, W. Wang, Y. Yu, et al. GREYHOUND: Hunting fail-slows in hybrid-parallel training at scale. In USENIX Annual Technical Conference (USENIX ATC), 2025.

Tianbao Xie, Danyang Zhang, Jixuan Chen, et al. OSWorld: Benchmarking multimodal agents for open-ended tasks in real computer environments. Advances in Neural Information Processing Systems, 37:52040–52094, 2024.

Y. Xiong, Y. Jiang, Z. Yang, et al. SuperBench: Improving cloud AI infrastructure reliability with proactive validation. In USENIX Annual Technical Conference (USENIX ATC), 2024.

Atsushi Yamada, Edward Eaton, Kassem Kalach, Philip Lafrance, and Alex Parent. QC-MDPC KEM. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://csrc.nist.gov/Projects/post-quantum-cryptography/post-quantum-cryptography-standardization/round-1-submissions.

An Yang, Anfeng Li, Baosong Yang, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.

John Yang, Carlos Jimenez, Alexander Wettig, et al. SWE-agent: Agent-computer interfaces enable automated software engineering. Advances in Neural Information Processing Systems, 37:50528–50652, 2024.

John Yang, Kilian Lieret, Jeffrey Ma, et al. Programbench: Can language models rebuild programs from scratch? arXiv preprint arXiv:2605.03546, 2026.

Z. Yao, P. Hu, C. Miao, et al. Holmes: Localizing irregularities in LLM training with mega-scale GPU clusters. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2025.

Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. CoCa: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.

Mengqi Yuan, Zilong Zhou, Xinzhuang Xiong, et al. OSWorld 2.0: Benchmarking computer use agents on long-horizon real-world tasks. arXiv preprint arXiv:2606.29537, 2026.

Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and Tri Dao. FlashAttention-4: Algorithm and kernel pipelining co-design for asymmetric hardware scaling. arXiv preprint arXiv:2603.05451, 2026.

Mario Zechner.  Pi coding agent.  Software, version 0.80.7, 2026.  https://github.com/earendil-works/pi.

Andy K Zhang, Neil Perry, Riya Dulepet, et al. Cybench: A framework for evaluating cybersecurity capabilities and risks of language models. In International Conference on Learning Representations, 2025.

Peiyuan Zhang, Matthew Noto, Wenxuan Tan, et al. Attn-QAT: 4-bit attention with quantization-aware training. In Proceedings of the 43rd International Conference on Machine Learning, 2026a.

Yuhao Zhang, O. Ozan Koyluoglu, Thejas Venkatesh, et al. FrontierFinance: A challenging benchmark for measuring frontier intelligence of finance agents. arXiv preprint arXiv:2608.11683, 2026b.

Zhishuai Zhang, Oscar Toomey, and Taekwang Jang. Razavi-Bench: Tracking AI progress in analog circuit reasoning. arXiv preprint arXiv:2611.20935, 2026c.

C. Zhao, S. Zhou, L. Zhang, et al. DeepEP: An efficient expert-parallel communication library, 2025. https://github.com/deepseek-ai/DeepEP.

Yunlei Zhao, Zhengzhong Jin, Boru Gong, and Guangye Sui. KCL: A modular and systematic approach to key establishment and public-key encryption based on LWE and its variants. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://csrc.nist.gov/CSRC/media/Projects/Post-Quantum-Cryptography/documents/round-1/submissions/OKCN_AKCN_CNKE.zip.

J. Zhou, L. Zeng, C. Chen, et al. ARGUS: Production-scale tracing and performance diagnosis for over 10,000-GPU clusters. arXiv preprint arXiv:2606.20374, 2026.

R. Zhu, Z. Jiang, C. Jin, et al. MegaScale-Infer: Serving mixture-of-experts at scale with disaggregated expert parallelism. arXiv preprint arXiv:2504.02263, 2025.

## Appendix

### A. Contributors

The contributors to the report are listed in alphabetical order as follows:

Alan Shen, An Chen, Aonian Li, Baichuan Zhou, Bangwei Gong, Ben Yu, Binyan Xu, Binyang Jiang, Bohan Zhang, Boji Shan, Canyu Cai, Changhao Li, Changqing Yu, Chao Han, Chenchu Zhou, Cheng Wang, Cheng Zhong, Cheng Zhu, Chenghao An, Chengjun Xiao, Chengyi Yang, Chenhao Zhang, Chenxi Wang, Chenyang Zhang, Chenyu Fang, Chi Zhang, Chi Zhou, Chuan Lin, Chunfu Zhou, Chunhao Zhang, Chunhui Du, Chunyu Zhao, Congchao Guo, Da Chen, Deming Ding, Dianjun Sun, Didi Zhu, Dingyan Zhang, Dong Chen, Dongxu Yang, Dongyu Zhang, Fanchen Meng, Fangqi Zhou, Feilong Tang, Fei Yu, Feng Ge, Gaofeng Liu, Gengcan Chen, Gengxin Li, Guancheng Li, Guangzhe Zhang, Guanle Wang, Guodong Zheng, Hai Cheng, Haichao Zhu, Haimo Zhang, Haitao Chen, Han Ding, Han Ke, Han Wu, Hanbo Song, Hang Shu, Hanglong Lv, Hao Jiang, Hao Zhang, Haohai Sun, Haojie Tang, Haonan Lu, Haotian Zhang, Haoyu Sun, Haoyu Tang, Haoyu Wang, Haoze Wu, Hezijian Xiao, Hongji Wu, Houle Yang, Huiyang Li, Jiachen Yu, Jiahao Zhao, Jiahao Zheng, Jialong Li, Jian Zhang, Jianhang Cao, Jianhui Li, Jianlong Yue, Jiaqi Huang, Jiaqi Wang, Jiarong Zhao, Jiarui Song, Jiawei Wang, Jiayao Li, Jiayi Liu, Jiayuan Song, Jiayuan Xin, Jichuan Zhang, Jie Wang, Jihao Gu, Jin Zhang, Jin Zhu, Jing Mai, Jingbo Chen, Jingkai Zhou, Jingtao Wu, Jingxian Chen, Jingxin Li, Jingxuan Hou, Jingyang Li, Jingze Zhuang, Jinkai Hu, Jinyao Guo, Jitao Liu, Jize Guo, Junjie Yan, Jun Tao, Jun Zhang, Jun Zhu, Junbin Ruan, Junhao Xu, Junjie Sheng, Junxi Qian, Kaicheng Shi, Kaixin Wang, Kang Xu, Ke Yang, Kecheng Xiao, Kewei Li, Keyu Duan, Kun Wang, Le Han, Lei Wang, Leyi Pan, Lianfei Yu, Liang Qing, Lidong Wang, Lili Tang, Lin Li, Lin Yang, Lingyu Yang, Lisheng Huang, Liyuan Zhang, Long Liao, Lu Chen, Lu Zhang, Lunbin Zeng, Mengxin Liu, Ming Li, Ming Xu, Mingliang Tao, Minlong Zhou, Mo Gu, Nan Hu, Ningxin Chen, Peilin Zhu, Peipei Sun, Peiyin Zhu, Peng Gao, Peng Lai, Peng Yu, Pengfei Jiang, Pengfei Li, Penglin Li, Pengyu Zhao, Qidi Xu, Qihua Han, Qijian Tian, Qin Wang, Qingchuan Li, Qingxin Ran, Qingyang Liu, Qingyao Li, Qingyuan Tian, Quan Chen, Quanliang Chen, Qunhong Zeng, Rong Tian, Rui Dong, Rui Gao, Ruichen Shao, Ruifeng Li, Ruilin Hu, Ruitao Leng, Ruiwen Zhou, Ruize Zhang, Rungeng Qiu, Runyu He, Runzhe Zhan, Shanqi Liu, Shaobo Wang, Shaopu Song, Shengdi Zhou, Shidong Yang, Shijie Xie, Shiqi Zhou, Shuai Liu, Shun Yao, Shuwen Li, Sichen Li, Sicheng Pan, Simin Xiong, Siqian Fu, Songlin Wu, Songquan Zhu, Taiyuan Yang, Tao He, Tao Li, Taozhu Zhou, Tian Xie, Tiancheng Qin, Tianrun Liang, Tianrun Zhang, Tianshuo Han, Tianyi Li, Tianyi Xu, Tianyu Wang, Tiehu Peng, Tong Chen, Vito Zhang, Wei Li, Wei Liu, Weiduan Sang, Weiqi Xu, Weitao Li, Weiwei Chen, Weixiang Chen, Weiyu Cheng, Weiyuan Xu, Wenhui Gu, Wenming Ding, Xi Su, Xiancai Chen, Xiang An, Xiangjun Song, Xiangxin Meng, Xiangyuan Wang, Xianzhen Luo, Xiao Deng, Xiaobo Li, Xiaodong Han, Xiaolong Li, Xiaoxu He, Xiaoyu He, Xiaoyu Tan, Xihao Song, Xincheng Wen, Xingjian Wu, Xingyi Han, Xinhao Song, Xinyu Guan, Xirui Nie, Xiule Lin, Xuan Lu, Xuan Ouyang, Xue Zhang, Xuesen Cai, Xuhang Chen, Xun Zou, Xunhao Lai, Xutong Li, Yan Gong, Yan Ying, Yan Zhang, Yang Wang, Yang Xiang, Yang Xu, Yang Zhang, Yansi Li, Yansong Feng, Yanxi Wu, Yao Yao, Ye Tang, Yichen Wang, Yicheng Chen, Yicun Yang, Yifang Qin, Yige Lou, Yiheng Cao, Yikuan Tuo, Yilun Jin, Yiwei Yin, Yiwen Huang, Yixuan Diao, Yizheng Zhu, Yonghong Duan, Yongshuo Huang, Yu Gao, Yu Wang, Yuan Li, Yuanxiang Ying, Yuanzhe Shen, Yudong Pan, Yufan Feng, Yufeng Yang, Yuhao Li, Yuhuan Liu, Yulin Hu, Yulong Ao, Yunan Huang, Yunji Li, Yuntao Wen, Yunyi Huang, Yunze Wu, Yusen Lin, Yusu Hong, Yutao Xie, Yuwen Liao, Yuxiang Tang, Yuxin Chen, Yuxin Zhang, Yuxuan Chen, Yuxuan Sun, Yuze Wenren, Zaiyuan Wu, Zehao Li, Zekun Li, Zeliang Chu, Zerui Chen, Zetao Liang, Zeyu Gu, Zezhou Wang, Zhaibin Cui, Zhaohui Wang, Zhaohui Zhong, Zhaowu Pan, Zhaoxuan Liu, Zhen Gao, Zheng Huang, Zheng Pan, Zhengbo Jiao, Zhengmao Zhu, Zhengting Wu, Zhengyuan Peng, Zhenhua Fan, Zhenjie Hong, Zhennan Shen, Zhenzhen Wang, Zhi Shi, Zhi Zhang, Zhichao Xu, Zhihang Lin, Zhihao Liang, Zhihao Luo, Zhikai Lei,

Zhilin Wang, Zhishuai Zhang, Zhitao He, Zhiwang Shi, Zhiwei He, Zhixuan Li, Zhiyi Wan, Zhiyuan Liu, Zhongyuan Li, Zichen Wen, Zihang Ma, Zijia Wu, Zijian Zhou, Zijun Sun, Zishan Huang, Ziyao Ren, Zuhao Zhang

### B. Evaluation Details

#### Agentic Coding

- FrontierCode-AA 2.0. Evaluated by Artificial Analysis using Stirrup (Artificial Analysis, 2026b). Source: https://artificialanalysis.ai/evaluations/frontiercode-2-0.

- Terminal Bench 4.1. Competitor scores come from Artificial Analysis. Neon uses the AA / Antigravity CLI (Google Antigravity Team, 2026) result cited by Google; other competitors use AA / mini-swe-agent results. Source: https://artificialanalysis.ai/evaluations/terminalbench-4-1.

- SWE-Marathon v1.2. Scores from https://www.abundant.ai/.

- SWE-SWEEP. MiniMax-M4 and Kimi K3.1 Pro are evaluated internally using mini-swe-agent 2.4.5, with four runs per task, scored by bugs resolved. Other scores are sourced primarily from the Gemini 4 Neon model card, supplemented by the official leaderboard and paper: https://swesweep.com/.

- Frontier SWE-v2. MiniMax-M4, Kimi K3.1 Pro, and DeepSeek-V4.1-Flash are evaluated internally. Other reported scores come from official traces. No official result is available for GPT-6.2 Sol.

- ProgramBench. MiniMax-M4 is evaluated internally using OpenCode v2.2.7. Other scores come from vendor technical blogs, or https://www.vals.ai/benchmarks/programbench when unavailable.

- NL2Repo-Pro Bench. Scores from https://tokenwave.ai/.

- Vibe Code Bench v1.1.1. Evaluated by https://www.vals.ai/ on a private test set.

- Code++ (Internal). Internally evaluated on 50 tasks with eight runs per task, reporting mean pass rate. Neon uses Antigravity CLI, GPT-6.2 Sol uses Codex, and all other models use Claude Code.

- Code Arena (WebDev Overall). Source: https://arena.ai/leaderboard/code/webdev. MiniMax-M4 uses AutoEval; competitor scores are based on human votes. Scores as of December 3, 2026.

- DesignArena (HTML). Source: https://www.designarena.ai/leaderboard?board=code&section=overall. Scores are based on human preference votes, as of December 3, 2026.

#### Research & Systems Engineering

- PMPP-Hard. Internally evaluated using Claude Code v2.1.126 for all models, with one run per task.

- Terminal Bench Science. Competitor scores come from vendors or the official leaderboard, with AA used for DeepSeek 1017. Evaluation configurations vary by model. Leaderboard: https://www.terminal-bench-science.ai/.

- FrontierCS 2 (FCI). Evaluated using the official protocol at https://frontier-cs.org/#leaderboard.

- FrontierRSI v1.1. Based on official evaluation results from https://frontier-rsi.org/#leaderboard.

- Posttrain Bench v1.2. MiniMax-M4 is evaluated internally under the official v1.2 configuration. Kimi and DeepSeek scores come from Moonshot's official model page; other scores come

<div style="text-align: center;"><div style="text-align: center;">Table 3 | Coefficients of the 10-step Newton–Schulz schedule used in M4.</div> </div>

| Step k | $a_{k}$ | $b_{k}$ | $c_{k}$ |
| --- | --- | --- | --- |
| 1 | 4.732508849 | -12.335020239 | 8.796253262 |
| 2 | 4.471004450 | -7.504230597 | 3.612792015 |
| 3 | 3.545602705 | -4.209203492 | 1.447531864 |
| 4 | 3.640357367 | -4.583299393 | 1.733817117 |
| 5 | 3.640357367 | -4.583299393 | 1.733817117 |
| 6 | 3.640357367 | -4.583299393 | 1.733817117 |
| 7 | 3.640357367 | -4.583299393 | 1.733817117 |
| 8 | 3.087466682 | -3.887196433 | 1.470488208 |
| 9 | 2.379997469 | -2.344821481 | 0.926746169 |
| 10 | 2.000000000 | -1.500000000 | 0.500000000 |

from the official leaderboard. No official result is available for GPT-6.2 Sol.

- RSI-Infra Bench. Based on official evaluation results from https://ai4ai-for-anything.github.io.

#### General Agent Capabilities

- Agent Arena. Source: https://arena.ai/leaderboard/agent. Reports the overall Agent Arena Index, as of December 3, 2026.

- Vals Index v2.2. Scores evaluated and provided by Vals.ai. Source: https://www.vals.ai/benchmarks/vals_index.

- GDPx v1.0 — Score. Scores evaluated and provided by SemiAnalysis. Source: https://gdpx.semianalysis.com/.

- OSWorld v2.1. MiniMax-M4 is evaluated internally on the Full Set using Claude Code and MiniMax's Computer-Use MCP (Anthropic, 2024). Competitor scores come from K3.1 Pro's technical report. Fable 5.2 uses Anthropic's Offline Set result, which is not directly comparable with Full Set scores.

#### Circuit Engineering

- Analog Design Bench. MiniMax-M4 and Fable 5.2 are evaluated internally using Claude Code, with three and one runs per task, respectively. Other scores come from the official leaderboard.

- Razavi-Bench. MiniMax-M4 is evaluated internally under the official protocol. Other reported competitor scores come from the official leaderboard at maximum reasoning effort.

#### Finance & Business

- Finance Agent v2. Scores evaluated and provided by Vals.ai.

- Vals Finance Index. Scores evaluated and provided by Vals.ai. Source: https://www.vals.ai/benchmarks/finance_index.

- Frontier Finance. Internally evaluated using a LangChain (Chase, 2022) reimplementation of Finance Agent v2, with three M3.1-Flash judging runs and majority voting.

- Banker Tool Bench. Internally evaluated using OpenCode 1.17.18, with M3.1-Flash as the judge model.

- EMB. Scores evaluated and provided by Vals.ai.

- Tax Agent Bench. Scores evaluated and provided by Vals.ai.

- YC-Bench (Net Worth, USD). Internally evaluated using the official harness, reporting the mean across seeds 1, 2, and 3, with the latest 20 conversation turns retained.

### C. Newton–Schulz Iterations

We use Newton–Schulz iterations to approximate the matrix sign function msign(X), where X is scaled such that all of its singular values lie below 1. We orient X so that the Gram matrix $X_k X_k^\top$ is formed along its smaller dimension (transposing X if it has more rows than columns, and transposing back afterward). Starting from $X_0 = X$, each step $k = 1, \ldots, 10$ takes the form

$$
X_{k}=a_{k}X_{k-1}+b_{k}(X_{k-1}X_{k-1}^{\top})X_{k-1}+c_{k}(X_{k-1}X_{k-1}^{\top})^{2}X_{k-1},
$$

where the iteration-specific coefficients ak, bk, and ck are given in Table 3.

