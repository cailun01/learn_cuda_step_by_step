# DELTA-MATCHING: CLOSING THE FINAL GAP OF NATIVE 8-BIT TRAINING FOR LLMs

Haozhan Tang $ ^{*} $

Carnegie Mellon University

Correspondence to: haozhant@andrew.cmu.edu

Hao Kang

Carnegie Mellon University

Han Cai

NVIDIA

Song Han

NVIDIA & Massachusetts Institute of Technology

Chenyan Xiong

Carnegie Mellon University

## ABSTRACT

Reliable FP8 attention remains a barrier to fully native 8-bit large language model training. We derive how forward-backward inconsistencies produce stale delta and empirically show how it distorts training dynamics. Our stale-delta hybrid runs show a modest loss gap at 569M parameters but substantial loss increases and downstream degradation at 1.67B and 5.29B. QK normalization, NoPE (no positional encoding), and lower-learning-rate context extension mitigate or delay degradation without eliminating it. This pattern suggests accumulated optimization error that smaller models and short runs can conceal. We propose Delta-Matching, proving that it restores the softmax gradient's zero-row-sum invariant under the stated numerical assumptions. It enables native block-scaled FP8 in every forward and backward attention-core matmul without architectural changes, smaller global batches, or auxiliary forward outputs. Across tested architectures, scales, and training stages, Delta-Matching matches BF16/FP32 mixed-precision training loss and overall downstream performance. We will release our implementation, trained models, and data recipes.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//512bb786-68fa-42f5-8735-a1403340679a/markdown_0/imgs/img_in_chart_box_246_878_982_1136.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A00Z%2F-1%2F%2F3524d9de1f464d015de678977ad35024655d5b35851fd01140fd9decd33937fa" alt="Image" width="60%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1: A 1.67B GDN/GQA hybrid trained on 30B Nemotron-CC tokens. Left. Delta-Matching tracks BF16/FP32 training loss; FP8 baselines degrade. Right. Delta-Matching matches BF16/FP32 validation loss and overall downstream performance. Section 4.1 details training and evaluation.</div> </div>


## 1 INTRODUCTION

FP8 promises faster, more memory-efficient large language model (LLM) training, with roughly twice BF16's peak Tensor Core throughput on Hopper (NVIDIA, 2023). Existing systems quantize training-state storage (Peng et al., 2023b; Xi et al., 2025) and linear-layer matmuls in both passes (DeepSeek-AI et al., 2025). Despite effective low-precision inference (Zhang et al., 2025c; Shah et al., 2024) and native FP8 training kernels (NVIDIA, 2026g; NVIDIA, 2026f; cuDNN Team @ NVIDIA, 2026), reliable attention training across architectures, tokens per step, scales, and durations remains unresolved.

We trace an FP8 attention failure to a saved-output shortcut for the backward row correction (Dao, 2024). Separately rounded forward and backward operands can invalidate this shortcut, producing stale delta that violates the softmax score gradient's zero-row-sum invariant (Section 3.2). Residuals can sharpen or flatten rows; despite near cancellation across rows, we observe persistent pressure on selected channel gains (Section 3.3).

We propose Delta-Matching, deriving the correction from unquantized probabilities and FP32 products of FP8 backward operands to restore the invariant under the stated numerical assumptions (Section 3.4). Matching output-gradient precision alone leaves a probability-quantization inconsistency that still degrades training (Section 4.2). Delta-Matching enables native block-scaled FP8 in every forward and backward attention-core matmul, without architectural changes, a smaller global batch, or an auxiliary forward output.

The failure persists in hybrids pairing Gated DeltaNet (GDN) with multi-head latent attention (MLA) (Yang et al., 2025; DeepSeek-AI et al., 2025), and Kimi Delta Attention (KDA) with grouped-query attention (GQA) (Kimi Team et al., 2025; Ainslie et al., 2023). QK normalization, proposed to mitigate related BF16 instability (Qiu & Yao, 2026), prevents catastrophic collapse in our FP8 GDN/GQA hybrid but leaves a substantial performance gap. Increasing head dimension from 128 to 256 does not help; removing attention's positional encoding (NoPE) while retaining position-sensitive recurrent layers only delays degradation (Sections 4.3 and 4.4).

Scale and duration also matter. At 569M parameters, GDN/GQA with stale delta has a modest validation-loss gap, largely preserving downstream performance. SageBwd pretraining (Zhang et al., 2026a) and the BF16 study by Qiu & Yao (2026) focus on this sub-billion regime. At 1.67B and 5.29B, models initially track BF16/FP32 before loss rises and downstream performance degrades, with earlier onset at 5.29B. During 8K-to-64K context extension at a lower learning rate following the Kimi K2 and DeepSeek-V3 recipe (Kimi Team et al., 2026b; DeepSeek-AI et al., 2025), the stale-delta baseline's training-loss gap over BF16/FP32 exceeds 0.01 only after roughly 19,000 optimizer steps (20B tokens; Section 4.6). These patterns suggest error accumulation over updates, accelerated at larger scales, which small-model or short-run evaluations can obscure.

Figure 1 summarizes 1.67B GDN/GQA pretraining on 30B tokens. We make three contributions.

- We identify a stale-delta failure mechanism in FP8 attention training through theoretical analysis and controlled experiments.

- We formulate Delta-Matching for native FP8 attention and prove that it restores the softmax-backward invariant under the stated numerical assumptions.

- Across tested attention and model architectures, scales, training stages, and linear-layer precisions, Delta-Matching matches BF16/FP32 mixed-precision (MP) attention references in training loss and overall downstream performance.

These findings clarify 8-bit training and offer a path to fully native 8-bit LLM training. We will open-source our implementation, trained models, and data recipes to accelerate LLM research.

## 2 BACKGROUND AND RELATED WORK

### 2.1 LOW-PRECISION TRAINING

FP8 uses OCP-standardized E4M3 and E5M2 formats (Micikevicius et al., 2022; 2023). MXFP8's shared E8M0 power-of-two scale for 32 values (Rouhani et al., 2023a;b) makes E4M3 practical in both passes (Mishra et al., 2025). H100 SXM peaks at 1,979 TFLOPS in FP8 versus 989 TFLOPS in BF16 (NVIDIA, 2023), and B200 reaches 4.5 versus 2.2 PFLOPS (NVIDIA, 2025). Blackwell adds native MXFP8/NVFP4 block scaling (NVIDIA, 2026c); NVFP4 offers 2× FP8 throughput, rising to 3× on Blackwell Ultra (Aubrey & Stam, 2025). Preliminary Rubin specifications list up to 17.5, 35, and 4 PFLOPS for FP8, NVFP4, and BF16, respectively (NVIDIA, 2026b). These are peak dense Tensor Core rates. Transformer Engine (TE) reports a roughly 1.7× FP8 GEMM speedup on Hopper; higher-precision operators limit overall gains (NVIDIA, 2026e).

FP8-LM and COAT quantize training-state storage (Peng et al., 2023b; Xi et al., 2025), while DeepSeek-V3 and Ling-1T apply FP8 to linear-layer GEMMs (DeepSeek-AI et al., 2025; Ling Team et al., 2025). NVIDIA studies simulated MXFP8 (Mishra et al., 2025) and NVFP4 pretraining (NVIDIA et al., 2026; NVIDIA et al., 2025b); Kimi K3 uses MXFP4 for routed-expert weights during post-training (Kimi Team et al., 2026a). Appendix A.1 details training scales, precision exceptions, and further hardware specifications. These systems use higher-precision attention cores (Figure 2a).

### 2.2 LOW-PRECISION ATTENTION

SageAttention's default accurate inference path uses INT8  $ QK^{\top} $ with FP16 PV (Zhang et al., 2025c); SageAttention2 combines INT4 Q, K with FP8 P, V (Zhang et al., 2025a); FlashAttention-3 provides an FP8 forward-only kernel on Hopper (Shah et al., 2024).

Training remains unsettled (Figure 2b). FlashAttention-4 evaluates FP16/BF16 forward and backward kernels (Zadouri et al., 2026). SageAttention3 matches full precision on tested fine-tuning tasks (Zhang et al., 2025b); SageBwd matches it on a 325M model at 260K tokens per optimizer step but retains a loss gap at 2.1M (Zhang et al., 2026a). Other approaches modify the architecture (Hernández Cano et al., 2025), retain selected products in BF16 (Ding et al., 2026), or evaluate emulated training only through language-modeling loss (Rouhani et al., 2023b). Qiu & Yao (2026) identify saved-output rounding errors in BF16/FP32 training and test the direct backward row correction as a stability intervention; related work studies early-warning monitors (Huang et al., 2026). Attn-QAT uses forward NVFP4 fake quantization and an auxiliary output for a consistent BF16 backward correction (Zhang et al., 2026b). Despite FP8/MXFP8 kernels for both passes (NVIDIA, 2026g; NVIDIA, 2026f; cuDNN Team @ NVIDIA, 2026), reliable native attention-core training remains understudied across hybrid architectures, tokens per optimizer step, and parameter scales.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//512bb786-68fa-42f5-8735-a1403340679a/markdown_2/imgs/img_in_image_box_223_757_997_1047.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2Fd58f8a1b45878dceb584b9a4b75915a29c699d5747185555583bbf8b0aaef6d5" alt="Image" width="63%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2: (a) DeepSeek-V3 uses FP8 for projections and FFNs in both passes, retaining higher precision for the $O(N^{2})$ attention core (DeepSeek-AI et al., 2025; Ling Team et al., 2025). Sub-8-bit recipes (dashed) mainly target FFNs (NVIDIA et al., 2025b; Kimi Team et al., 2026a). (b) Operand precision for seven attention-core matmuls (two forward, five backward). Of the two compared methods quantizing all seven to 8 bits, only Delta-Matching matches BF16/FP32 training.</div> </div>


### 2.3 ATTENTION PRELIMINARIES

Softmax attention. Given queries Q, keys K, values V, and head dimension d, softmax attention and its backward pass compute (Vaswani et al., 2017)

 $$ \begin{align*}S=Q K^{\top}/\sqrt{d},\qquad P=\mathrm{softmax}(S),\qquad O=P V,\\d V=P^{\top}d O,\quad d P=d O V^{\top},\quad d S=P\odot(d P-\delta),\quad d Q=d S K/\sqrt{d},\quad d K=d S^{\top}Q/\sqrt{d}.\end{align*} $$ 

Here $dX$ is the loss gradient for $X$, $\odot$ is elementwise multiplication, and $\delta_i = \sum_j P_{ij} dP_{ij}$ is broadcast across row $i$. Row-wise softmax remains in FP32 for stability (Ding et al., 2021; Zeng

et al., 2023; Qiu & Yao, 2026). FlashAttention recomputes $P$ blockwise during backward instead of storing it, using the exact-arithmetic saved-output correction $\delta_{i} = \langle dO_{i}, O_{i} \rangle$ (Dao et al., 2022; Dao, 2024). GQA shares key-value heads across query-head groups (Shazeer, 2019; Ainslie et al., 2023), MLA jointly compresses keys and values into latent vectors (DeepSeek-AI et al., 2025), and QK normalization controls logit growth (Henry et al., 2020; Dehghani et al., 2023; Wortsman et al., 2024).

Linear and hybrid attention. Linear attention uses a fixed-size recurrent state (Katharopoulos et al., 2020). GDN combines gating and delta-rule updates (Yang et al., 2025); hybrids interleave recurrent and softmax layers (NVIDIA et al., 2025a; Kimi Team et al., 2025; Qwen Team, 2025a; Qwen Team, 2025b). We evaluate GQA-only models and GDN/GQA, GDN/MLA, KDA/GQA, and Mamba-2/GQA hybrids. Appendix A.2 provides further architecture details.

## 3 THE STALE DELTA AND DELTA-MATCHING

We derive FP8 violations of the zero-row-sum invariant and trace their training effects. Delta-Matching restores the invariant under the stated assumptions and aligns training dynamics with BF16/FP32.

### 3.1 THE ZERO-ROW-SUM INVARIANT

The softmax backward pass computes  $ dS = P \odot (dP - \delta) $, where  $ \delta_i = \sum_j P_{ij} dP_{ij} $ is broadcast across row  $ i $. Since  $ \sum_j P_{ij} = 1 $ in exact arithmetic,

 $$ \sum_{j}d S_{i j}=\sum_{j}P_{i j}(d P_{i j}-\delta_{i})=\delta_{i}-\delta_{i}\sum_{j}P_{i j}=0. $$ 

This expresses softmax shift invariance, since adding a constant to a score row leaves its probabilities unchanged. It also gives  $ \sum_j dK_{jc} = 0 $ across tokens in each channel  $ c $ for keys entering  $ S = QK^\top / \sqrt{d} $ (Appendix A.3).

### 3.2 VIOLATION OF THE INVARIANT UNDER QUANTIZATION

Let $P$ and $dO$ denote FP32 softmax probabilities and BF16 output gradients before FP8 quantization. Hats denote dequantized FP8 operands, including block scales; the products $\widehat{O}=\widehat{P}\widehat{V}$ and $\widehat{dP}=\widehat{dO}\widehat{V}^{\top}$ use FP32 accumulation and output. Naive FP8 uses FlashAttention's saved-output correction $\delta_{i}^{\text{stale}} = \langle dO_{i}, \widehat{O}_{i} \rangle$ (Dao, 2024). Retaining BF16 $dO$ avoids its FP8 rounding but mismatches the $\widehat{dP}$ operands. For normalized $P$, identical effective $\widehat{V}$ in both passes, and no accumulation, output-storage, or reduction rounding, $dS_{ij}^{\text{stale}} = P_{ij}(\widehat{dP}_{ij} - \delta_{i}^{\text{stale}})$ has row sum

 $$ \sum_{j}dS_{ij}^{\mathrm{stale}}=\sum_{k}\widehat{dO}_{ik}\Big(\sum_{j}(\underbrace{P_{ij}-\widehat{P}_{ij}}_{\begin{subarray}{c}\text{probability}\\ \text{quantization error}\end{subarray}})\widehat{V}_{jk}\Big)+\sum_{k}(\underbrace{\widehat{dO}_{ik}-dO_{ik}}_{\begin{subarray}{c}\text{gradient}\\ \text{quantization error}\end{subarray}})\Big(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\Big). $$ 

The probability-quantization and gradient-quantization errors produce stale delta when they do not cancel (derivation in Appendix A.3). Qiu & Yao (2026) found a related output-rounding error in smaller-scale BF16/FP32 mixed-precision GPT-2 training.

We probe the FP8 kernel on BF16-recomputed activations from final 1.67B GDN/GQA checkpoints, covering six attention layers and 32 training windows. Before $dS$ quantization, stale delta produces normalized row-sum residuals of $1.1 \times 10^{-2}-4.7 \times 10^{-2}$, measured as window-averaged row medians on a common set of nonzero-gradient rows (Appendix C.1).

### 3.3 HOW INVARIANT VIOLATIONS CHANGE TRAINING DYNAMICS



<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//12cab121-5e28-4435-9dfa-8e7f17ba683d/markdown_1/imgs/img_in_chart_box_215_166_471_388.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2Fcee31979ef5aaa97e64434d2af33c7b69df89ea08bf853137008e755ab06ded8" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Stale delta sharpens or flattens attention rows.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//12cab121-5e28-4435-9dfa-8e7f17ba683d/markdown_1/imgs/img_in_chart_box_488_171_742_389.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2F11bf86718fc950452cd1afc5a2b6b8828f9ca6f4c98b1ac14410d6a4c44653f6" alt="Image" width="20%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//12cab121-5e28-4435-9dfa-8e7f17ba683d/markdown_1/imgs/img_in_chart_box_752_162_1005_389.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2F25594959df3d2a5bfa63d638439b9744fdc1607a30c7c1968406c0ba554c9571" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Favored channels show consistent gain increases.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">(c) Key RMSNorm gain trajectories over optimizer steps.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3: Stale delta distorts attention updates and amplifies selected channels. Last-layer data from a 1.67B GDN/GQA hybrid; (a,b) at step 6,000. (a) From shared FP8 logits, stale delta sharpens (left) or flattens (right) attention; Delta-Matching closely follows BF16/FP32 despite different forward logits. (b) Only stale delta combines strong sharpened-row preference with consistent gain increases in highlighted channels. (c) Stale delta selectively amplifies key RMSNorm gains, which stay controlled with Delta-Matching and BF16/FP32. Thick lines track channel 7; thin lines track the others. Appendix B.4 defines quantities and row selection.</div> </div>

<br>

The stale-delta residual is the score-gradient row sum  $ \varepsilon_i = \sum_j dS_{ij}^{\text{stale}} $. For fixed  $ P $ and  $ \widehat{dP} $, stale delta adds  $ \varepsilon_i P_{ij} $ to the matched-delta gradient. In isolation, this term biases a small logit update toward sharpening when  $ \varepsilon_i < 0 $ and flattening when  $ \varepsilon_i > 0 $ (Figure 3a). Even if residuals nearly cancel across rows, their effects need not cancel within channels. Channels favored by sharpened rows also show consistent upward pressure on key RMSNorm gains (Figure 3b).

Selective amplification compounds during training (Figure 3c). Eventually, a few channels account for more than 99% of  $ \sum_{c}(g_{q,c}g_{k,c})^{2} $ in affected layers, where  $ g_{q,c} $ and  $ g_{k,c} $ are channel  $ c $'s query and key RMSNorm gains. This concentration can amplify selected logit contributions and promote softmax saturation, focusing attention on a few keys. Appendix B.2.4 gives the setup for Figure 3.

### 3.4 DELTA-MATCHING

Building on the direct backward correction (Qiu & Yao, 2026), we formulate Delta-Matching for native FP8 attention. It uses FP32 probabilities before quantization and FP32 products of FP8 backward operands to correct both mismatches. Using  $ \widehat{dO} $ in the saved-output shortcut (consistent  $ dO $) removes only the gradient-quantization term under the assumptions of equation 2, leaving

 $$ \sum_{j}P_{ij}\bigl(\widehat{dP}_{ij}-\langle\widehat{dO}_{i},\widehat{O}_{i}\rangle\bigr)=\sum_{k}\widehat{dO}_{ik}\Bigl(\sum_{j}(\underbrace{P_{ij}-\widehat{P}_{ij}}_{\begin{subarray}{c}\text{probability}\\ \text{quantization error}\end{subarray}})\widehat{V}_{jk}\Bigr). $$ 

The forward output uses $\widehat{P}$ but the score gradient uses $P$, so consistent $dO$ retains a mismatch and still degrades training (Section 4.2).

For fixed normalized $P$ and $\widehat{dP}$, zero row sums in $dS_{ij} = P_{ij}(\widehat{dP}_{ij} - c_i)$ uniquely determine $c_i = \delta_i^{\mathrm{matched}}$, with

 $$ \delta_{i}^{\mathrm{m a t c h e d}}=\sum_{j}P_{i j}\widehat{d P}_{i j}. $$ 

The resulting gradient satisfies

 $$ \sum_{j}d S_{i j}^{\mathrm{m a t c h e d}}=\sum_{j}P_{i j}(\widehat{d P}_{i j}-\delta_{i}^{\mathrm{m a t c h e d}})=\delta_{i}^{\mathrm{m a t c h e d}}\Big(1-\sum_{j}P_{i j}\Big)=0. $$ 

Delta-Matching restores the invariant up to FP32 rounding before $dS$ quantization. In the same probe, median residuals rise from $1.4 \times 10^{-7} - 7.1 \times 10^{-7}$ to $2.7 \times 10^{-3} - 3.4 \times 10^{-3}$ after FP8 casting with fixed pre-cast normalization. Casting can introduce a signed offset, but stale-delta residuals remain $5.3 - 6.3 \times$ larger across layers (Appendix C.1). Ordinary FP8 operand errors remain, but the correction needs neither higher-precision attention matmuls nor an auxiliary forward

output. It closely follows BF16/FP32 attention updates without stale-delta sharpening or flattening and suppresses excessive gain growth (Figure 3). With both tested momentum-based optimizers, AdamW and Muon, stale delta distorts gain dynamics, while Delta-Matching tracks the corresponding BF16/FP32 reference (Appendix C.7.1).

Despite recomputation, our kernel achieves lower combined forward and backward latency on H100 than Hopper-optimized BF16 FlashAttention-3 (Shah et al., 2024). Appendices B.6 and C.2 detail kernel numerics and timing; kernel development is not our focus.

The alternative mitigations we test leave training-performance gaps or markedly different dynamics from BF16/FP32 (Appendix C.4).

## 4 EXPERIMENTS AND DISCUSSION

### 4.1 EXPERIMENT SETUP

Configuration. Our 1.67B-parameter base hybrid combines 18 Gated DeltaNet (Yang et al., 2025) layers and 6 grouped-query attention (Ainslie et al., 2023) layers. We pretrain it on 30B Nemotron-CC tokens (Su et al., 2025; NVIDIA et al., 2025c) at 8K context. Attention uses 16 query and 4 key-value heads of dimension 128, compatible with the evaluated cuDNN FP8 configuration. Each main experiment uses two initialization seeds. Appendices B.2.4, B.1, and B.4 give experiment configurations, data recipes, and reporting conventions.

Evaluation. All methods use BF16 evaluation with FlashAttention-2 (Appendix B.3). Validation cross-entropy (CE) uses held-out Nemotron-CC data. In-context recall uses regenerated RULER tasks at 4K and 8K (Hsieh et al., 2024) and the extraction-recall suite of Arora et al. (2024) over SWDE (Lockard et al., 2019), FDA (Arora et al., 2023), and SQuAD completion (Rajpurkar et al., 2018). General capabilities use five-shot TriviaQA exact match (Joshi et al., 2017), zero-shot MMLU (Hendrycks et al., 2021), and nine zero-shot commonsense benchmarks, LAMBADA (Paperno et al., 2016), HellaSwag (Zellers et al., 2019), PIQA (Bisk et al., 2019), ARC-Easy and ARC-Challenge (Clark et al., 2018), SciQ (Welbl et al., 2017), OpenBookQA (Mihaylov et al., 2018), WinoGrande (Sakaguchi et al., 2021), and COPA (Roemmele et al., 2011; Wang et al., 2019). CS9 is their unweighted mean. Appendix B.5 describes the evaluation protocols. SE denotes standard error; bold marks the best FP8 mean per column within each configuration.

### 4.2 DELTA-MATCHING AGAINST EXISTING FP8 ATTENTION TRAINING

<div style="text-align: center;"><div style="text-align: center;">Table 1: Comparison with existing FP8 attention training. Mean  $ \pm $ SE over two seeds; downstream scores are percentages. CS9 averages the nine individual benchmark accuracies in (b).</div> </div>


<div style="text-align: center;"><div style="text-align: center;">(a) Validation loss and downstream performance.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4178 \pm 0.0004 $</td><td style='text-align: center; word-wrap: break-word;'>$ 61.5 \pm 3.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 52.3 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.7 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.5 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.4 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.8 \pm 0.2 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 1.6105 \pm 0.0600 $</td><td style='text-align: center; word-wrap: break-word;'>$ 38.8 \pm 3.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 31.0 \pm 3.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 57.4 \pm 1.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 7.0 \pm 1.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 28.5 \pm 1.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 53.2 \pm 1.5 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.8970 \pm 0.0296 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.8 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.8 \pm 2.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.7 \pm 2.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 2.7 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.3 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.0 \pm 0.9 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Consistent dO)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4667 \pm 0.0175 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.4 \pm 3.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 43.2 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 63.6 \pm 2.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 12.9 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 33.0 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 57.3 \pm 0.5 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4162 \pm 0.0006 $</td><td style='text-align: center; word-wrap: break-word;'>$ 61.4 \pm 1.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.8 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 68.0 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.6 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.0 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.0 \pm 0.2 $</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">(b) Commonsense individual benchmark accuracy.</div> </div>




| Method | LAMBADA | HellaSwag | PIQA | ARC-E | SciQ | OBQA | WinoGrande | COPA | ARC-C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16/FP32 MP | $45.7 \pm 0.4$ | $57.0 \pm 0.3$ | $72.2 \pm 0.1$ | $63.1 \pm 1.5$ | $89.4 \pm 0.7$ | $37.0 \pm 0.6$ | $57.7 \pm 0.9$ | $70.5 \pm 0.5$ | $36.7 \pm 0.1$ |
| cuDNN/TE FP8 | $33.1 \pm 2.9$ | $47.0 \pm 2.7$ | $68.9 \pm 1.1$ | $56.7 \pm 0.8$ | $83.0 \pm 1.3$ | $34.8 \pm 2.2$ | $53.8 \pm 0.9$ | $69.5 \pm 0.5$ | $32.1 \pm 0.9$ |
| Naive FP8 (Stale Delta) | $24.2 \pm 0.9$ | $35.6 \pm 0.8$ | $63.5 \pm 0.8$ | $46.7 \pm 0.1$ | $77.3 \pm 1.3$ | $30.8 \pm 0.8$ | $52.7 \pm 0.0$ | $65.0 \pm 3.0$ | $26.8 \pm 0.6$ |
| Naive FP8 (Consistent dO) | $42.8 \pm 1.0$ | $54.3 \pm 0.8$ | $70.9 \pm 1.0$ | $60.4 \pm 0.4$ | $88.8 \pm 0.6$ | $35.6 \pm 2.2$ | $57.7 \pm 0.4$ | $70.5 \pm 1.5$ | $34.6 \pm 0.4$ |
| Delta-Matching (ours) | $46.7 \pm 0.2$ | $57.2 \pm 0.1$ | $72.4 \pm 0.0$ | $62.4 \pm 0.1$ | $89.8 \pm 0.1$ | $37.1 \pm 0.9$ | $57.9 \pm 1.1$ | $71.0 \pm 1.0$ | $36.3 \pm 0.9$ |

We compare cuDNN/TE FP8 (NVIDIA, 2026f; cuDNN Team @ NVIDIA, 2026; NVIDIA, 2026g), naive FP8 with stale delta, consistent dO, and Delta-Matching in the base setup (Section 4.1). BF16/FP32 MP denotes BF16 attention inputs with FP32 accumulation (Micikevicius et al., 2018) and uses FP8 FFNs (P1). Full FP8 additionally quantizes attention-core and projection GEMMs (P4), not other operations or training state (Appendix B.2.2). Consistent dO aligns the correction's output-gradient precision with the backward pass but retains the probability mismatch (Section 3.4).

Consistent dO reduces validation CE from 1.8970 with stale delta to 1.4667, still above BF16/FP32's 1.4178; cuDNN/TE FP8 reaches 1.6105 (Table 1a). Delta-Matching reaches 1.4162 and the best FP8 aggregate downstream means. Protecting dP in BF16 also preserves near-reference quality, but retains one higher-precision attention matmul and markedly different training dynamics (Appendix C.4.2).

Delta-Matching's individual commonsense benchmark means stay within 1.0 percentage point of BF16/FP32 (Table 1b). RULER-8K is lower at 47.8 versus 52.3; Section 4.6 examines context extension. Delta-Matching also matches BF16/FP32 with P4's FP8 GEMMs (Appendix C.3). The same pattern holds in a single-seed full-training comparison with Muon (Appendix C.7.2), where stale delta degrades performance and Delta-Matching matches the BF16/FP32 reference.

### 4.3 DELTA-MATCHING ACROSS ATTENTION VARIANTS

We compare BF16/FP32, stale delta, and Delta-Matching across three GDN/GQA variants (Appendix B.2.1). NoPE removes GQA's RoPE but retains order-sensitive Gated DeltaNet layers; no QK normalization removes GQA's query and key RMSNorm. Both use the base precision scopes. Head dimension 256 preserves total query and KV widths with 8 query and 2 KV heads, but all methods retain BF16 FFNs and attention projections (P0 versus P2 in Appendix B.2.2).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_0/imgs/img_in_chart_box_213_763_465_928.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2F38b09149e4edec7cefc029f6872411a7a8fb4d19864d59a79f81f5894171b49d" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) NoPE.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_0/imgs/img_in_chart_box_477_762_731_929.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2Fa8ba4cf5493fc85e66daf8824a6d99d60f324ec3e8b674b7575b6909db85ecf9" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) No QK-norm.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_0/imgs/img_in_chart_box_742_762_996_928.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A02Z%2F-1%2F%2F6b8ef3e0f0262b1baceb4031367cbb3418f3163addf45db3436b702506acbdbb" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) Head 256.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4: Training cross-entropy across GDN/GQA attention variants.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 2: Attention variants. Mean  $ \pm $ SE over two seeds; downstream scores are percentages. Individual commonsense benchmark accuracies appear in Appendix C.9.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Configuration</td><td rowspan="2">Method</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td rowspan="3">NoPE</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4210  $ \pm $ 0.0000</td><td style='text-align: center; word-wrap: break-word;'>58.0  $ \pm $ 3.0</td><td style='text-align: center; word-wrap: break-word;'>51.0  $ \pm $ 2.6</td><td style='text-align: center; word-wrap: break-word;'>65.4  $ \pm $ 0.8</td><td style='text-align: center; word-wrap: break-word;'>16.0  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>35.2  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>58.5  $ \pm $ 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.6572  $ \pm $ 0.0973</td><td style='text-align: center; word-wrap: break-word;'>38.2  $ \pm $ 2.7</td><td style='text-align: center; word-wrap: break-word;'>29.3  $ \pm $ 2.7</td><td style='text-align: center; word-wrap: break-word;'>53.3  $ \pm $ 2.7</td><td style='text-align: center; word-wrap: break-word;'>6.3  $ \pm $ 1.8</td><td style='text-align: center; word-wrap: break-word;'>28.9  $ \pm $ 1.9</td><td style='text-align: center; word-wrap: break-word;'>51.8  $ \pm $ 2.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.4216  $ \pm $ 0.0021</td><td style='text-align: center; word-wrap: break-word;'>58.6  $ \pm $ 1.1</td><td style='text-align: center; word-wrap: break-word;'>49.7  $ \pm $ 1.4</td><td style='text-align: center; word-wrap: break-word;'>64.7  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>15.7  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>32.7  $ \pm $ 1.2</td><td style='text-align: center; word-wrap: break-word;'>58.9  $ \pm $ 0.2</td></tr><tr><td rowspan="3">No QK-norm</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4214  $ \pm $ 0.0012</td><td style='text-align: center; word-wrap: break-word;'>58.5  $ \pm $ 1.9</td><td style='text-align: center; word-wrap: break-word;'>46.5  $ \pm $ 5.2</td><td style='text-align: center; word-wrap: break-word;'>65.7  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>16.1  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>35.0  $ \pm $ 0.7</td><td style='text-align: center; word-wrap: break-word;'>59.1  $ \pm $ 0.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="3">Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.4208  $ \pm $ 0.0014</td><td style='text-align: center; word-wrap: break-word;'>60.5  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>50.3  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>64.7  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>15.9  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>34.5  $ \pm $ 1.4</td><td style='text-align: center; word-wrap: break-word;'>58.9  $ \pm $ 0.5</td></tr><tr><td rowspan="3">Head 256</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4135  $ \pm $ 0.0003</td><td style='text-align: center; word-wrap: break-word;'>62.9  $ \pm $ 1.6</td><td style='text-align: center; word-wrap: break-word;'>52.8  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>66.2  $ \pm $ 2.4</td><td style='text-align: center; word-wrap: break-word;'>16.4  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>36.0  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>59.4  $ \pm $ 0.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>2.0709  $ \pm $ 0.0289</td><td style='text-align: center; word-wrap: break-word;'>11.5  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>7.7  $ \pm $ 0.7</td><td style='text-align: center; word-wrap: break-word;'>29.6  $ \pm $ 3.4</td><td style='text-align: center; word-wrap: break-word;'>1.4  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>26.1  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>44.0  $ \pm $ 0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.4146  $ \pm $ 0.0014</td><td style='text-align: center; word-wrap: break-word;'>62.3  $ \pm $ 1.2</td><td style='text-align: center; word-wrap: break-word;'>53.9  $ \pm $ 2.9</td><td style='text-align: center; word-wrap: break-word;'>66.9  $ \pm $ 0.8</td><td style='text-align: center; word-wrap: break-word;'>16.1  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>34.9  $ \pm $ 1.7</td><td style='text-align: center; word-wrap: break-word;'>58.9  $ \pm $ 0.2</td></tr></table>

Neither NoPE nor head dimension 256 eliminates stale-delta degradation (Figure 4, Table 2). Their validation CE gaps relative to BF16/FP32 are 0.2362 and 0.6574, respectively, while stale-delta training diverges without QK normalization. Delta-Matching stays within 0.0011 validation CE of the reference across all three variants, with broadly comparable downstream performance.

### 4.4 DELTA-MATCHING ACROSS MODEL ARCHITECTURES

We compare BF16/FP32, stale delta, and Delta-Matching in two other 1.67B hybrids using the base precision scopes. GDN/MLA replaces GQA with multi-head latent attention; KDA/GQA replaces Gated DeltaNet with Kimi Delta Attention and widens the FFN for parameter parity (Appendix B.2.1). Delta-Matching's correction applies only to the softmax-attention backward pass.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_1/imgs/img_in_chart_box_268_321_589_522.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A03Z%2F-1%2F%2F8dfc6371395d6ddbebca06adb3b05d8297de33eaff622e7505b70be773182885" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) 1.67B GDN/MLA hybrid.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_1/imgs/img_in_chart_box_616_320_936_522.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A03Z%2F-1%2F%2F7dbf2afbe6b13485503d7eb55b957793afa456ee695117a63a001019761e3301" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) 1.67B KDA/GQA hybrid.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5: Training cross-entropy for 1.67B GDN/MLA (left) and KDA/GQA (right) hybrids. Delta-Matching tracks BF16/FP32 in both; stale delta develops a substantial loss gap.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 3: Model architectures. Mean  $ \pm $ SE over two seeds; downstream scores are percentages. Individual commonsense benchmark accuracies appear in Appendix C.9.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Architecture</td><td rowspan="2">Method</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td rowspan="3">GDN/MLA</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4178 \pm 0.0032 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.9 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.4 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 66.7 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.7 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.3 \pm 1.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.2 \pm 0.0 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.9268 \pm 0.0844 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.9 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 18.9 \pm 5.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 42.9 \pm 4.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 2.0 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.1 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 46.0 \pm 1.3 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4181 \pm 0.0024 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.4 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 50.0 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 67.5 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 16.3 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.4 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.2 \pm 0.3 $</td></tr><tr><td rowspan="3">KDA/GQA</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 1.3994 \pm 0.0004 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.6 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 50.0 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 67.9 \pm 0.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 17.7 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.8 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.2 \pm 0.3 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.8224 \pm 0.1100 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.2 \pm 10.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 22.9 \pm 9.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.2 \pm 11.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 3.4 \pm 1.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.2 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 48.5 \pm 2.2 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.3988 \pm 0.0001 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.7 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 50.7 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 66.8 \pm 1.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 18.3 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.7 \pm 1.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.0 \pm 0.1 $</td></tr></table>

Figure 5 shows the corresponding training-loss trajectories. Stale delta raises validation CE by 0.5090 for GDN/MLA and 0.4230 for KDA/GQA relative to BF16/FP32 (Table 3). Delta-Matching stays within 0.0006 of each reference and improves every reported downstream mean over stale delta, with broadly comparable performance to BF16/FP32, although KDA/GQA's RULER-4K mean is lower at 60.7 versus 65.6.

Some pure-GQA and Mamba-2/GQA configurations retain near-reference loss despite severe gain corruption under stale delta, with masking probes suggesting compensation elsewhere (Appendix C.5). This motivates checking backward consistency and internal dynamics alongside loss and downstream performance.

### 4.5 DELTA-MATCHING ACROSS PARAMETER SCALES

We train 569M and 5.29B GDN/GQA models on 30B Nemotron-CC tokens with the base precision scopes and attention head dimension 256. Model dimensions appear in Appendix B.2.1. At 569M, naive FP8 has a modest validation CE gap with largely preserved downstream performance. At 5.29B, its CE reaches 1.9327 versus 1.3349 for BF16/FP32. RULER-8K falls from 53.5% to 16.3% and CS9 from 63.1% to 45.4% (Figure 6 and Table 4).

Delta-Matching stays within 0.0025 validation CE of BF16/FP32 at both scales. At 5.29B, its RULER means exceed the reference, with slightly lower extraction recall, MMLU, and CS9.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_2/imgs/img_in_chart_box_269_165_589_368.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A04Z%2F-1%2F%2F075b66e3b71d53a6f91fa71100a827ff7993f42c9d79c5f7bc62b7bc7b65ffed" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) 569M GDN/GQA hybrid.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_2/imgs/img_in_chart_box_617_166_936_368.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A05Z%2F-1%2F%2Fd40d490c1c26ee1c94bc7cbb02d66b142ce02f3f6a8182f0359eb38a017077b0" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) 5.29B GDN/GQA hybrid.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6: Training cross-entropy for (a) 569M and (b) 5.29B GDN/GQA hybrids on 30B Nemotron-CC tokens (Su et al., 2025; NVIDIA et al., 2025c). Delta-Matching tracks BF16/FP32 at both scales; naive FP8 has a larger loss gap at 5.29B.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 4: Parameter scales. Mean  $ \pm $ SE for two seeds per model (0.569B, 5.289B); downstream scores in percent. Individual commonsense benchmark accuracies are in Appendix C.9.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Parameters</td><td rowspan="2">Method</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td rowspan="3">0.569B</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.5233  $ \pm $ 0.0005</td><td style='text-align: center; word-wrap: break-word;'>45.4  $ \pm $ 0.5</td><td style='text-align: center; word-wrap: break-word;'>37.8  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>65.6  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>10.2  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>28.9  $ \pm $ 0.5</td><td style='text-align: center; word-wrap: break-word;'>54.7  $ \pm $ 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.5399  $ \pm $ 0.0144</td><td style='text-align: center; word-wrap: break-word;'>48.7  $ \pm $ 1.2</td><td style='text-align: center; word-wrap: break-word;'>40.6  $ \pm $ 1.1</td><td style='text-align: center; word-wrap: break-word;'>62.3  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>9.6  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>28.5  $ \pm $ 1.3</td><td style='text-align: center; word-wrap: break-word;'>53.8  $ \pm $ 0.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.5228  $ \pm $ 0.0015</td><td style='text-align: center; word-wrap: break-word;'>46.3  $ \pm $ 1.0</td><td style='text-align: center; word-wrap: break-word;'>38.2  $ \pm $ 0.8</td><td style='text-align: center; word-wrap: break-word;'>62.9  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>9.9  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>28.7  $ \pm $ 1.8</td><td style='text-align: center; word-wrap: break-word;'>54.6  $ \pm $ 0.0</td></tr><tr><td rowspan="3">5.289B</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.3349  $ \pm $ 0.0011</td><td style='text-align: center; word-wrap: break-word;'>65.6  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>53.5  $ \pm $ 1.8</td><td style='text-align: center; word-wrap: break-word;'>71.0  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>21.7  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>42.0  $ \pm $ 0.5</td><td style='text-align: center; word-wrap: break-word;'>63.1  $ \pm $ 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.9327  $ \pm $ 0.0349</td><td style='text-align: center; word-wrap: break-word;'>23.4  $ \pm $ 2.4</td><td style='text-align: center; word-wrap: break-word;'>16.3  $ \pm $ 5.8</td><td style='text-align: center; word-wrap: break-word;'>37.1  $ \pm $ 2.3</td><td style='text-align: center; word-wrap: break-word;'>2.0  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>26.3  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>45.4  $ \pm $ 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.3374  $ \pm $ 0.0005</td><td style='text-align: center; word-wrap: break-word;'>69.2  $ \pm $ 2.0</td><td style='text-align: center; word-wrap: break-word;'>58.6  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>70.3  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>21.6  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>41.3  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>62.0  $ \pm $ 0.4</td></tr></table>

### 4.6 DELTA-MATCHING DURING CONTEXT EXTENSION

We extend the 1.67B GDN/GQA hybrid from 8K to 64K on ProLong-derived data (Gao et al., 2025) (Appendix B.1). Methods share each initialization's completed BF16/FP32 checkpoint and train 28,000 steps with fresh optimizers at a peak learning rate of  $ 8 \times 10^{-4} $. The stale-delta loss gap exceeds 0.01 after roughly 19,000 steps (20B tokens; Figure 7). This follows the step-18,000 corpus expansion, which preserved optimizer state but reset TE's amplitude history (Appendix B.2.3); the timing therefore does not isolate duration or learning-rate effects.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ecc958e5-0e05-445d-ab5a-00502f3d9596/markdown_2/imgs/img_in_chart_box_298_979_925_1166.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A05Z%2F-1%2F%2Fdb822ed2574d0325720605d1791fb465b7dc67b1d6566cad38a0b6372022f0fd" alt="Image" width="51%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7: Training cross-entropy during context extension from 8K to 64K tokens for a 1.67B GDN/GQA hybrid. Both cuDNN/Transformer Engine FP8 seeds are shown.</div> </div>


Delta-Matching tracks BF16/FP32 on RULER (45.6% versus 46.0% at 64K) and exceeds stale delta on all recall metrics (Table 5). One of two cuDNN/TE FP8 runs diverges. Both BF16/FP32 and Delta-Matching lose MMLU and TriviaQA performance after extension (Appendix C.8).

<div style="text-align: center;"><div style="text-align: center;">Table 5: In-context recall after 8K-to-64K context extension. Mean  $ \pm $ SE over two seeds; cuDNN/TE FP8 seeds appear separately because one run diverged. Scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>RULER-4K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-16K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-32K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-64K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>Extraction  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>66.3  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>59.2  $ \pm $ 3.3</td><td style='text-align: center; word-wrap: break-word;'>55.1  $ \pm $ 3.7</td><td style='text-align: center; word-wrap: break-word;'>50.0  $ \pm $ 5.1</td><td style='text-align: center; word-wrap: break-word;'>46.0  $ \pm $ 4.5</td><td style='text-align: center; word-wrap: break-word;'>69.0  $ \pm $ 1.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="2">Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>67.1</td><td style='text-align: center; word-wrap: break-word;'>57.3</td><td style='text-align: center; word-wrap: break-word;'>54.5</td><td style='text-align: center; word-wrap: break-word;'>48.1</td><td style='text-align: center; word-wrap: break-word;'>40.3</td><td style='text-align: center; word-wrap: break-word;'>68.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>62.8  $ \pm $ 1.7</td><td style='text-align: center; word-wrap: break-word;'>56.2  $ \pm $ 1.5</td><td style='text-align: center; word-wrap: break-word;'>50.0  $ \pm $ 2.2</td><td style='text-align: center; word-wrap: break-word;'>45.8  $ \pm $ 0.8</td><td style='text-align: center; word-wrap: break-word;'>40.1  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>64.5  $ \pm $ 0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>67.6  $ \pm $ 4.4</td><td style='text-align: center; word-wrap: break-word;'>62.2  $ \pm $ 2.8</td><td style='text-align: center; word-wrap: break-word;'>55.4  $ \pm $ 1.1</td><td style='text-align: center; word-wrap: break-word;'>51.6  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>45.6  $ \pm $ 0.6</td><td style='text-align: center; word-wrap: break-word;'>67.9  $ \pm $ 0.6</td></tr></table>

## 5 CONCLUSION

We derive stale delta's violation of FP8 attention's zero-row-sum invariant and trace its training consequences empirically. Failures at larger scales and over longer runs are consistent with accumulated optimization error. QK normalization, NoPE, larger head dimensions, and lower-learning-rate context extension do not eliminate them. Other mitigations leave performance gaps or altered dynamics; some architectures conceal gain corruption behind near-reference performance.

Delta-Matching restores the invariant under the stated assumptions, enabling native FP8 in all seven attention-core matmuls without auxiliary forward outputs. Across tested attention variants, architectures, scales, and stages, it matches BF16/FP32 training loss and overall downstream performance. Appendix A.4 discusses limitations and future directions. These findings highlight forward-backward numerical consistency as essential for reliable 8-bit training and provide a solid, practical solution toward fully 8-bit LLM training.

#### AI USE STATEMENT

We used generative AI tools to assist with proof writing, method implementation, translation, and dataset cleaning and reformatting. We also used these tools to identify relevant literature, monitor experiments, and improve the clarity and readability of the manuscript. We have not used generative AI tools for any other tasks requiring disclosure. We have reviewed all AI-assisted work. The authors independently checked the correctness of the proofs, manually designed test cases to validate the method implementations, and manually inspected selected samples to check the data processing. We take responsibility for the final content of this work, including text, claims, or artifacts produced with the aid of generative AI.

#### ETHICS STATEMENT

We are not aware of any ethical issues associated with this work.

#### REPRODUCIBILITY STATEMENT

We state the numerical assumptions and derive the method in Section 3, with a detailed derivation of the quantization residual in Appendix A.3. Appendix B.1 documents data preparation, and Appendix B.2 specifies model architectures, training precision, optimization recipes, and experiment configurations. Evaluation settings and benchmark protocols are detailed in Appendices B.3 and B.5, with uncertainty reporting defined in Appendix B.4. We will release our implementation, trained models, and data recipes to support reproducibility.

## REFERENCES

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, and Sumit Sanghai. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 4895–4901, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.emnlp-main.298. URL https://aclanthology.org/2023.emnlp-main.298/.

Simran Arora, Brandon Yang, Sabri Eyuboglu, Avanika Narayan, Andrew Hojel, Immanuel Trummer, and Christopher Ré. Language models enable simple systems for generating structured views of heterogeneous data lakes, 2023. URL https://arxiv.org/abs/2304.09433.

Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, James Zou, Atri Rudra, and Christopher Ré. Simple linear attention language models balance the recall-throughput tradeoff. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pp. 1763–1840. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235/arora24a.html.

Kyle Aubrey and Nick Stam. Inside NVIDIA Blackwell Ultra: The chip powering the AI factory era. NVIDIA Technical Blog, August 2025. URL https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/. August 22, 2025.

Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, Charles Lovering, Niklas Muennighoff, Ellie Pavlick, Jason Phang, Aviya Skowron, Samson Tan, Xiangru Tang, Kevin A. Wang, Genta Indra Winata, François Yvon, and Andy Zou. Lessons from the trenches on reproducible evaluation of language models, 2026. URL https://arxiv.org/abs/2405.14782.

Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. Piqa: Reasoning about physical commonsense in natural language, 2019. URL https://arxiv.org/abs/1911.11641.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge, 2018. URL https://arxiv.org/abs/1803.05457.

cuDNN Team @ NVIDIA. How scales are applied in MXFP8 attention. The cuDNN Blog, 2026. URL https://nvidia.github.io/cudnn-frontend/mxfp8-attention-scaling/. Published 2026-04-20. Accessed 2026-09-26.

Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. In B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (eds.), International Conference on Learning Representations, volume 2024, pp. 35549–35562, 2024. URL https://proceedings.iclr.cc/paper_files/paper/2024/file/98ed250b203d1ac6b24bbcf263e3d4a7-Paper-Conference.pdf.

Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pp. 10041–10071. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235/dao24a.html.

Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (eds.), Advances in Neural Information Processing Systems, volume 35, pp. 16344–16359. Curran Associates, Inc., 2022. doi: 10.52202/068431-1189. URL https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf.

DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi

Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. Deepseek-v3 technical report, 2025. URL https://arxiv.org/abs/2412.19437.

Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Peter Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme Ruiz, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd Van Steenkiste, Gamaleldin Fathy Elsayed, Aravind Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Collier, Alexey A. Gritsenko, Vighnesh Birodkar, Cristina Nader Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetic, Dustin Tran, Thomas Kipf, Mario Lucic, Xiaohua Zhai, Daniel Keysers, Jeremiah J. Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), Proceedings of the 40th International Conference on Machine Learning, volume 202 of Proceedings of Machine Learning Research, pp. 7480–7512. PMLR, 23–29 Jul 2023. URL https://proceedings.mlr.press/v202/dehghani23a.html.

Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, and Jie Tang. Cogview: Mastering text-to-image generation via transformers. In M. Ranzato, A. Beygelzimer, Y. Dauphin, P.S. Liang, and J. Wortman Vaughan (eds.), Advances in Neural Information Processing Systems, volume 34, pp. 19822–19835. Curran Associates, Inc., 2021. URL https://proceedings.neurips.cc/paper_files/paper/2021/file/a4d92e2cd541fca87e4620aba658316d-Paper.pdf.

Siyu Ding, Mingchuan Ma, Jiabo Tong, Xingrun Xing, Ziming Wang, and Guoqi Li. Full-stack fp4: Stable llm pretraining with quantized projections, optimizers, and attention, 2026. URL https://arxiv.org/abs/2607.04422.

Leo Gao, Jonathan Tow, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Kyle McDonell, Niklas Muennighoff, Jason Phang, Laria Reynolds, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. A framework for few-shot language model evaluation, September 2021. URL https://doi.org/10.5281/zenodo.5371629.

Tianyu Gao, Alexander Wettig, Howard Yen, and Danqi Chen. How to train long-context language models (effectively). In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 7376–7399, Vienna, Austria, July 2025.

Association for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long.366. URL https://aclanthology.org/2025.acl-long.366/.

Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces, 2024. URL https://arxiv.org/abs/2312.00752.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding, 2021. URL https://arxiv.org/abs/2009.03300.

Alex Henry, Prudhvi Raj Dachapally, Shubham Shantaram Pawar, and Yuxuan Chen. Query-key normalization for transformers. In Trevor Cohn, Yulan He, and Yang Liu (eds.), Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 4246–4253, Online, November 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.findings-emnlp.379. URL https://aclanthology.org/2020.findings-emnlp.379/.

Alejandro Hernández Cano, Dhia Garbaya, Imanol Schlag, and Martin Jaggi. Towards fully fp8 gemm llm training at scale. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen (eds.), Advances in Neural Information Processing Systems, volume 38, Main Conference, pp. 56676–56701. Curran Associates, Inc., 2025. doi: 10.52202/085713-1896. URL https://proceedings.neurips.cc/paper_files/paper/2025/file/51ffd0668534ac8db7b4d89fe21d5486-Paper-Conference.pdf.

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. Ruler: What's the real context size of your long-context language models?, 2024. URL https://arxiv.org/abs/2404.06654.

Ruixuan Huang, Hantao Huang, Yifan Huang, Ansheng You, Zhenxing Zhang, and Shuai Wang. Mechanism-driven monitors for preemptive detection of llm training instability, 2026. URL https://arxiv.org/abs/2606.28116.

Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024. URL https://kellerjordan.github.io/posts/muon/.

Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. In Regina Barzilay and Min-Yen Kan (eds.), Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1601–1611, Vancouver, Canada, July 2017. Association for Computational Linguistics. doi: 10.18653/v1/P17-1147. URL https://aclanthology.org/P17-1147/.

Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In Hal Daumé III and Aarti Singh (eds.), Proceedings of the 37th International Conference on Machine Learning, volume 119 of Proceedings of Machine Learning Research, pp. 5156–5165. PMLR, 13–18 Jul 2020. URL https://proceedings.mlr.press/v119/katharopoulos20a.html.

Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T. Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. Kimi linear: An expressive, efficient attention architecture, 2025. URL https://arxiv.org/abs/2510.26692.

Kimi Team et al. Kimi K3: Open frontier intelligence, 2026a. URL https://arxiv.org/abs/2607.24653.

Kimi Team, Yifan Bai, Yiping Bao, Y. Charles, Cheng Chen, Guanduo Chen, Haitong Chen, Huarong Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen, Yuankun Chen, Yutian Chen, Zhuofu Chen, Jialei Cui, Hao Ding, Mengnan Dong, Angang Du, Chenzhuang Du, Dikang Du, Yulun Du, Yu Fan, Yichen Feng, Kelin Fu, Bofei Gao, Chenxiao Gao, Hongcheng Gao, Peizhong

Gao, Tong Gao, Yuyao Ge, Shangyi Geng, Qizheng Gu, Xinran Gu, Longyu Guan, Haiqing Guo, Jianhang Guo, Xiaoru Hao, Tianhong He, Weiran He, Wenyang He, Yunjia He, Chao Hong, Hao Hu, Yangyang Hu, Zhenxing Hu, Weixiao Huang, Zhiqi Huang, Zhao Huang, Tao Jiang, Zhenjiang Jiang, Xinyi Jin, Yongsheng Kang, Guokun Lai, Cheng Li, Fang Li, Haoyang Li, Ming Li, Wentao Li, Yang Li, Yanhao Li, Yiwei Li, Zhaowei Li, Zheming Li, Hongshan Lin, Xiaohan Lin, Zongyu Lin, Chengyin Liu, Chenyu Liu, Hongzhang Liu, Jingyuan Liu, Junqi Liu, Liang Liu, Shaowei Liu, T. Y. Liu, Tianwei Liu, Weizhou Liu, Yangyang Liu, Yibo Liu, Yiping Liu, Yue Liu, Zhengying Liu, Enzhe Lu, Haoyu Lu, Lijun Lu, Yashuo Luo, Shengling Ma, Xinyu Ma, Yingwei Ma, Shaoguang Mao, Jie Mei, Xin Men, Yibo Miao, Siyuan Pan, Yebo Peng, Ruoyu Qin, Zeyu Qin, Bowen Qu, Zeyu Shang, Lidong Shi, Shengyuan Shi, Feifan Song, Jianlin Su, Zhengyuan Su, Lin Sui, Xinjie Sun, Flood Sung, Yunpeng Tai, Hyi Tang, Jiawen Tao, Qifeng Teng, Chaoran Tian, Chensi Wang, Dinglu Wang, Feng Wang, Hailong Wang, Haiming Wang, Jianzhou Wang, Jiaxing Wang, Jinhong Wang, Shengjie Wang, Shuyi Wang, Si Wang, Xinyuan Wang, Yao Wang, Yejie Wang, Yiqin Wang, Yuxin Wang, Yuzhi Wang, Zhaoji Wang, Zhengtao Wang, Zhexu Wang, Chu Wei, Qianqian Wei, Haoning Wu, Wenhao Wu, Xingzhe Wu, Yuxin Wu, Chenjun Xiao, Jin Xie, Xiaotong Xie, Weimin Xiong, Boyu Xu, Jinjing Xu, L. H. Xu, Lin Xu, Suting Xu, Weixin Xu, Xinran Xu, Yangchuan Xu, Ziyao Xu, Jing Xu, Junjie Yan, Yuzi Yan, Hao Yang, Xiaofei Yang, Yi Yang, Ying Yang, Zhen Yang, Zhilin Yang, Zonghan Yang, Haotian Yao, Xingcheng Yao, Wenjie Ye, Zhuorui Ye, Bohong Yin, Longhui Yu, Enming Yuan, Hongbang Yuan, Mengjie Yuan, Siyu Yuan, Haobing Zhan, Dehao Zhang, Hao Zhang, Wanlu Zhang, Xiaobin Zhang, Yadong Zhang, Yangkun Zhang, Yichi Zhang, Yizhi Zhang, Yongting Zhang, Yu Zhang, Yutao Zhang, Yutong Zhang, Zheng Zhang, Haotian Zhao, Yikai Zhao, Zijia Zhao, Huabin Zheng, Shaojie Zheng, Longguang Zhong, Jianren Zhou, Xinyu Zhou, Zaida Zhou, Jinguo Zhu, Zhen Zhu, Weiyu Zhuang, and Xinxing Zu. Kimi K2: Open agentic intelligence, 2026b. URL https://arxiv.org/abs/2507.20534.

Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization, 2017. URL https://arxiv.org/abs/1412.6980.

Barak Lenz, Opher Lieber, Alan Arazi, Amir Bergman, Avshalom Manevich, Barak Peleg, Ben Aviram, Chen Almagor, Clara Fridman, Dan Padnos, Daniel Gissin, Daniel Jannai, Dor Muhlgay, Dor Zimberg, Edden Gerber, Elad Dolev, Eran Krakovsky, Erez Sa, Erez Schwartz, Gal Cohen, Gal Shachaf, Haim Rozenblum, Hofit Bata, Ido Blass, Inbal Magar, Itay Dalmedigos, Jhonathan Osin, Julie Fadlon, Maria Rozman, Matan Danos, Michael Gokhman, Mor Zusman, Naama Gidron, Nir Ratner, Noam Gator, Noam Rozen, Oded Fried, Ohad Leshno, Omer Antverg, Omri Abend, Or Dagan, Orit Cohavi, Raz Alon, Ro'i Belson, Roi Cohen, Rom Gilad, Roman Glozman, Shahar Lev, Shai Shalev-Shwartz, Shaked Meirom, Tal Delbari, Tal Ness, Tomer Asida, Tom Ben Gal, Tom Braude, Uriya Pumerantz, Joshua Cohen, Yonatan Belinkov, Yuval Globerson, Yuval Levy, and Yoav Shoham. Jamba: Hybrid transformer-mamba language models. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.), International Conference on Learning Representations, volume 2025, pp. 67959–67984, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/file/a9ed43fa31dc8b4a7d7a673d713dcb5f-Paper-Conference.pdf.

Ling Team, Ang Li, Ben Liu, Binbin Hu, Bing Li, Bingwei Zeng, Borui Ye, Caizhi Tang, Changxin Tian, Chao Huang, Chao Zhang, Chen Qian, Chenchen Ju, Chenchen Li, Chengfu Tang, Chilin Fu, Chunshao Ren, Chunwei Wu, Cong Zhang, Cunyin Peng, Dafeng Xu, Daixin Wang, Dalong Zhang, Dingnan Jin, Dingyuan Zhu, Dongke Hu, Fangzheng Zhao, Feifan Wu, Feng Zhu, Gangshan Wang, Haitao Zhang, Hailin Zhao, Hanxiao Zhang, Hanzi Wang, Hao Qian, Haoyi Yu, Heng Zhang, Hongliang Zhang, Hongzhi Luan, Huirong Dong, Huizhong Li, Jia Li, Jia Liu, Jialong Zhu, Jian Sha, Jianping Wei, Jiaolong Yang, Jieyue Ma, Jiewei Wu, Jinjing Huang, Jingyun Tian, Jingyuan Zhang, Jinquan Sun, Juanhui Tu, Jun Liu, Jun Xu, Jun Zhou, Junjie Ou, Junpeng Fang, Kaihong Zhang, Kaiqin Hu, Ke Shi, Kun Tang, Kunlong Chen, Lanyin Mei, Lei Liang, Lei Xu, Libo Zhang, Lin Ju, Lin Yuan, Ling Zhong, Lintao Ma, Lu Liu, Lu Yu, Lun Cai, Meiqi Zhu, Mengying Li, Min Chen, Minghao Xue, Minghong Cai, Mingming Yin, Peijie Jiang, Peilong Zhao, Pingping Liu, Qian Zhao, Qing Cui, Qingxiang Huang, Qingyuan Yang, Quankun Yu, Shaowei Wei, Shijie Lian, Shoujian Zheng, Shun Song, Shungen Zhang, Shuo Zhang, Siyuan Li, Song Liu, Ting Guo, Tong Zhao, Wanli Gu, Weichang Wu, Weiguang Han, Wenjing Fang, Wubin Wang, Xiang Shu, Xiao Shi, Xiaoshun Lan, Xiaolu Zhang, Xiaqing Sun, Xin Zhao, Xingyu Lu, Xiong Xu, Xudong Wang, Xudong Wang, Xuemin Yang, Yajie Yang, Yang Xiang, Yanzhe Li,

Yi Zhang, Yilong Wang, Yingxue Li, Yongzhen Guo, Yuzhuo Fu, Yuanyuan Wang, Yue Yang, Yue Yu, Yufeng Deng, Yun Zhang, Yunfei Yu, Yuqi Zhang, Yuxiao He, Zengke Gui, Zhaoxin Huan, Zhaoyang Wang, Zhibo Zhu, Zhihao Wang, Zhiqi Zhang, Zhoufei Wang, Zihang Zeng, Ziqi Liu, Zitao Xuan, and Zuoli Tang. Every activation boosted: Scaling general reasoner to 1 trillion open language foundation, 2025. URL https://arxiv.org/abs/2510.22115.

Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, et al. Muon is scalable for LLM training. arXiv preprint arXiv:2502.16982, 2025.

Colin Lockard, Prashant Shiralkar, and Xin Luna Dong. OpenCeres: When open information extraction meets the semi-structured web. In Jill Burstein, Christy Doran, and Thamar Solorio (eds.), Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pp. 3047–3056, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics. doi:10.18653/v1/N19-1309. URL https://aclanthology.org/N19-1309/.

Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization, 2019. URL https://arxiv.org/abs/1711.05101.

Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, and Hao Wu. Mixed precision training, 2018. URL https://arxiv.org/abs/1710.03740.

Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, and Hao Wu. Fp8 formats for deep learning, 2022. URL https://arxiv.org/abs/2209.05433.

Paulius Micikevicius, Stuart Oberman, Pradeep Dubey, Marius Cornea, Andres Rodriguez, Ian Bratt, Richard Grisenthwaite, Norm Jouppi, Chiachen Chou, Amber Huffman, Michael Schulte, Ralph Wittig, Dharmesh Jani, and Summer Deng. OCP 8-bit floating point specification (OFP8), revision 1.0. Open Compute Project, 2023. URL https://raw.github.com/opencomputeproject/FP8/main/OCP%208-bit%20Floating%20Point%20Specification%20(OFP8)%20Revision%201.0%202023-06-20.pdf.

Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun'ichi Tsujii (eds.), Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pp. 2381–2391, Brussels, Belgium, October-November 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1260. URL https://aclanthology.org/D18-1260/.

MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo, Da Chen, Dong Li, Enwei Jiao, Gengxin Li, Guojun Zhang, Haohai Sun, Houze Dong, Jiadai Zhu, Jiaqi Zhuang, Jiayuan Song, Jin Zhu, Jingtao Han, Jingyang Li, Junbin Xie, Junhao Xu, Junjie Yan, Kaishun Zhang, Kecheng Xiao, Kexi Kang, Le Han, Leyang Wang, Lianfei Yu, Liheng Feng, Lin Zheng, Linbo Chai, Long Xing, Meizhi Ju, Mingyuan Chi, Mozhi Zhang, Peikai Huang, Pengcheng Niu, Pengfei Li, Pengyu Zhao, Qi Yang, Qidi Xu, Qiexiang Wang, Qin Wang, Qiuhui Li, Ruitao Leng, Shengmin Shi, Shuqi Yu, Sichen Li, Songquan Zhu, Tao Huang, Tianrun Liang, Weigao Sun, Weixuan Sun, Weiyu Cheng, Wenkai Li, Xiangjun Song, Xiao Su, Xiaodong Han, Xinjie Zhang, Xinzhou Hou, Xu Min, Xun Zou, Xuyang Shen, Yan Gong, Yingjie Zhu, Yipeng Zhou, Yiran Zhong, Yongyi Hu, Yuanxiang Fan, Yue Yu, Yufeng Yang, Yuhao Li, Yunan Huang, Yunji Li, Yunpeng Huang, Yunzhi Xu, Yuxin Mao, Zehan Li, Zekang Li, Zewei Tao, Zewen Ying, Zhaoyang Cong, Zhen Qin, Zhenhua Fan, Zhihang Yu, Zhuo Jiang, and Zijia Wu. Minimax-01: Scaling foundation models with lightning attention, 2025. URL https://arxiv.org/abs/2501.08313.

Asit Mishra, Dusan Stosic, Simon Layton, and Paulius Micikevicius. Recipes for pre-training llms with mxfp8, 2025. URL https://arxiv.org/abs/2506.08027.

NVIDIA. NVIDIA H100 tensor core GPU architecture. Whitepaper, version 1.04, 2023. URL https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c.

NVIDIA. NVIDIA Blackwell architecture technical brief. Version 2.1, 2025. URL https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief.

NVIDIA. NVIDIA kicks off the next generation of AI with Rubin—six new chips, one incredible AI supercomputer. NVIDIA Newsroom, January 2026a. URL https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer. January 5, 2026.

NVIDIA. NVIDIA Vera Rubin NVL72. Product page, 2026b. URL https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/. Accessed 2026-09-26.

NVIDIA. Parallel thread execution ISA version 9.3. CUDA Toolkit 13.3 Documentation, 2026c. URL https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html. Section 9.7.17.10.7: Block Scaling for tcgen05.mma. Accessed 2026-09-26.

NVIDIA. Using FP8 and FP4 with Transformer Engine. Transformer Engine User Guide, version 2.18.0, 2026d. URL https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.18/user-guide/examples/fp8_primer.html. Accessed 2026-09-26.

NVIDIA. GEMM speedups across precisions. Transformer Engine User Guide, version 2.18.0, 2026e. URL https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.18/user-guide/features/low_precision_training/speedups.html. Accessed 2026-09-26.

NVIDIA. Attention. NVIDIA cuDNN Documentation, 2026f. URL https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html. Last updated Sep 02, 2026. Accessed 2026-09-26.

NVIDIA. Attention is all you need! Transformer Engine User Guide, version 2.18.0, 2026g. URL https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.18/user-guide/examples/attention/attention.html. Accessed 2026-09-26.

NVIDIA, Aaron Blakeman, Aarti Basant, Abhinav Khattar, Adithya Renduchintala, Akhiad Bercovich, Aleksander Ficek, Alexis Bjorlin, Ali Taghibakhshi, Amala Sanjay Deshmukh, Ameya Sunil Mahabaleshwarkar, Andrew Tao, Anna Shors, Ashwath Aithal, Ashwin Poojary, Ayush Dattagupta, Balaram Buddharaju, Bobby Chen, Boris Ginsburg, Boxin Wang, Brandon Norick, Brian Butterfield, Bryan Catanzaro, Carlo del Mundo, Chengyu Dong, Christine Harvey, Christopher Parisien, Dan Su, Daniel Korzekwa, Danny Yin, Daria Gitman, David Mosallanezhad, Deepak Narayanan, Denys Fridman, Dima Rekesh, Ding Ma, Dmytro Pykhtar, Dong Ahn, Duncan Riach, Dusan Stosic, Eileen Long, Elad Segal, Ellie Evans, Eric Chung, Erick Galinkin, Evelina Bakhturina, Ewa Dobrowolska, Fei Jia, Fuxiao Liu, Gargi Prasad, Gerald Shen, Guilin Liu, Guo Chen, Haifeng Qian, Helen Ngo, Hongbin Liu, Hui Li, Igor Gitman, Ilia Karmanov, Ivan Moshkov, Izik Golan, Jan Kautz, Jane Polak Scowcroft, Jared Casper, Jarno Seppanen, Jason Lu, Jason Sewall, Jiaqi Zeng, Jiaxuan You, Jimmy Zhang, Jing Zhang, Jinping Huang, Jinze Xue, Jocelyn Huang, Joey Conway, John Kamalu, Jon Barker, Jonathan Cohen, Joseph Jennings, Jupinder Parmar, Karan Sapra, Kari Briski, Kateryna Chumachenko, Katherine Luna, Keshav Santhanam, Kezhi Kong, Kirthi Sivamani, Krzysztof Pawelec, Kumar Anik, Kunlun Li, Lawrence McAfee, Leon Derczynski, Lindsey Pavao, Luis Vega, Lukas Voegtle, Maciej Bala, Maer Rodrigues de Melo, Makesh Narsimhan Sreedhar, Marcin Chochowski, Markus Kliegl, Marta Stepniewska-Dziubinska, Matthieu Le, Matvei Novikov, Mehrzad Samadi, Michael Andersch, Michael Evans, Miguel Martinez, Mike Chrzanowski, Mike Ranzinger, Mikolaj Blaz, Misha Smelyanskiy, Mohamed Fawzy, Mohammad Shoeybi, Mostofa Patwary, Nayeon Lee, Nima Tajbakhsh, Ning Xu, Oleg Rybakov, Oleksii Kuchaiev, Olivier Delalleau, Osvald Nitski, Parth Chadha, Pasha Shamis, Paulius Micikevicius, Pavlo Molchanov, Peter Dykas, Philipp Fischer, Pierre-Yves Aquilanti, Piotr Bialecki, Prasoon Varshney, Pritam Gundecha, Przemek Tredak, Rabeeh Karimi, Rahul Kandu, Ran El-Yaniv, Raviraj Joshi, Roger Waleffe, Ruoxi Zhang, Sabrina Kavanaugh, Sahil Jain, Samuel Kriman, Sangkug Lym, Sanjeev Satheesh, Saurav Muralidharan, Sean Narenthiran, Selvaraj Anandaraj, Seonmyeong Bak, Sergey Kashirsky, Seungju Han,

Shantanu Acharya, Shaona Ghosh, Sharath Turuvekere Sreenivas, Sharon Clay, Shelby Thomas, Shrimai Prabhumoye, Shubham Pachori, Shubham Toshniwal, Shyamala Prayaga, Siddhartha Jain, Sirshak Das, Slawek Kierat, Somshubra Majumdar, Song Han, Soumya Singhal, Sriharsha Niverty, Stefania Alborghetti, Suseella Panguluri, Swetha Bhendigeri, Syeda Nahida Akter, Szymon Migacz, Tal Shiri, Terry Kong, Timo Roman, Tomer Ronen, Trisha Saar, Tugrul Konuk, Tuomas Rintamaki, Tyler Poon, Ushnish De, Vahid Noroozi, Varun Singh, Vijay Korthikanti, Vitaly Kurin, Wasi Uddin Ahmad, Wei Du, Wei Ping, Wenliang Dai, Wonmin Byeon, Xiaowei Ren, Yao Xu, Yejin Choi, Yian Zhang, Ying Lin, Yoshi Suhara, Zhidong Yu, Zhiqi Li, Zhiyu Li, Zhongbo Zhu, Zhuolin Yang, and Zijia Chen. Nemotron-h: A family of accurate and efficient hybrid mamba-transformer models, 2025a. URL https://arxiv.org/abs/2504.03624.

NVIDIA, Aaron Blakeman, Aaron Grattafiori, Aarti Basant, Abhibha Gupta, Abhinav Khattar, Adi Renduchintala, Aditya Vavre, Akanksha Shukla, Akhiad Bercovich, Aleksander Ficek, Aleksandr Shaposhnikov, Alex Kondratenko, Alexander Bukharin, Alexandre Milesi, Ali Taghibakhshi, Alisa Liu, Amelia Barton, Ameya Sunil Mahabaleshwarkar, Amir Klein, Amit Zuker, Amnon Geifman, Amy Shen, Anahita Bhiwandiwalla, Andrew Tao, Anjulie Agrusa, Ankur Verma, Ann Guan, Anubhav Mandarwal, Arham Mehta, Ashwath Aithal, Ashwin Poojary, Asif Ahamed, Asit Mishra, Asma Kuriparambil Thekkumpate, Ayush Dattagupta, Banghua Zhu, Bardiya Sadeghi, Barnaby Simkin, Ben Lanir, Benedikt Schifferer, Besmira Nushi, Bilal Kartal, Bita Darvish Rouhani, Boris Ginsburg, Brandon Norick, Brandon Soubasis, Branislav Kisacanin, Brian Yu, Bryan Catanzaro, Carlo del Mundo, Chantal Hwang, Charles Wang, Cheng-Ping Hsieh, Chenghao Zhang, Chenhan Yu, Chetan Mungekar, Chintan Patel, Chris Alexiuk, Christopher Parisien, Collin Neale, Cyril Meurillon, Damon Mosk-Aoyama, Dan Su, Dane Corneil, Daniel Afrimi, Daniel Lo, Daniel Rohrer, Daniel Serebrenik, Daria Gitman, Daria Levy, Darko Stosic, David Mosallanezhad, Deepak Narayanan, Dhruv Nathawani, Dima Rekesh, Dina Yared, Divyanshu Kakwani, Dong Ahn, Duncan Riach, Dusan Stosic, Edgar Minasyan, Edward Lin, Eileen Long, Eileen Peters Long, Elad Segal, Elena Lantz, Ellie Evans, Elliott Ning, Eric Chung, Eric Harper, Eric Tramel, Erick Galinkin, Erik Pounds, Evan Briones, Evelina Bakhturina, Evgeny Tsykunov, Faisal Ladhak, Fay Wang, Fei Jia, Felipe Soares, Feng Chen, Ferenc Galko, Frank Sun, Frankie Siino, Gal Hubara Agam, Ganesh Ajianagadde, Gantavya Bhatt, Gargi Prasad, George Armstrong, Gerald Shen, Gorkem Batmaz, Grigor Nalbandyan, Haifeng Qian, Harsh Sharma, Hayley Ross, Helen Ngo, Herbert Hum, Herman Sahota, Hexin Wang, Himanshu Soni, Hiren Upadhyay, Huizi Mao, Huy C Nguyen, Huy Q Nguyen, Iain Cunningham, Ido Galil, Ido Shahaf, Igor Gitman, Ilya Loshchilov, Itamar Schen, Itay Levy, Ivan Moshkov, Izik Golan, Izzy Putterman, Jan Kautz, Jane Polak Scowcroft, Jared Casper, Jatin Mitra, Jeffrey Glick, Jenny Chen, Jesse Oliver, Jian Zhang, Jiaqi Zeng, Jie Lou, Jimmy Zhang, Jinhang Choi, Jining Huang, Joey Conway, Joey Guman, John Kamalu, Johnny Greco, Jonathan Cohen, Joseph Jennings, Joyjit Daw, Julien Veron Vialard, Junkeun Yi, Jupinder Parmar, Kai Xu, Kan Zhu, Kari Briski, Katherine Cheung, Katherine Luna, Keith Wyss, Keshav Santhanam, Kevin Shih, Kezhi Kong, Khushi Bhardwaj, Kirthi Shankar, Krishna C. Puvvada, Krzysztof Pawelec, Kumar Anik, Lawrence McAfee, Laya Sleiman, Leon Derczynski, Li Ding, Lizzie Wei, Lucas Liebenwein, Luis Vega, Maanu Grover, Maarten Van Segbroeck, Maer Rodrigues de Melo, Mahdi Nazemi, Makesh Narsimhan Sreedhar, Manoj Kilaru, Maor Ashkenazi, Marc Romeijn, Marcin Chochowski, Mark Cai, Markus Kliegl, Maryam Moosaei, Matt Kulka, Matvei Novikov, Mehrzad Samadi, Melissa Corpuz, Mengru Wang, Meredith Price, Michael Andersch, Michael Boone, Michael Evans, Miguel Martinez, Mikail Khona, Mike Chrzanowski, Minseok Lee, Mohammad Dabbah, Mohammad Shoeybi, Mostofa Patwary, Nabin Mulepati, Najeeb Nabwani, Natalie Hereth, Nave Assaf, Negar Habibi, Neta Zmora, Netanel Haber, Nicola Sessions, Nidhi Bhatia, Nikhil Jukar, Nikki Pope, Nikolai Ludwig, Nima Tajbakhsh, Nir Ailon, Nirmal Juluru, Nishant Sharma, Oleksii Hrinchuk, Oleksii Kuchaiev, Olivier Delalleau, Oluwatobi Olabiyi, Omer Ullman Argov, Omri Puny, Oren Tropp, Ouye Xie, Parth Chadha, Pasha Shamis, Paul Gibbons, Pavlo Molchanov, Pawel Morkisz, Peter Dykas, Peter Jin, Pinky Xu, Piotr Januszewski, Pranav Prashanth Thombre, Prasoon Varshney, Pritam Gundecha, Przemek Tredak, Qing Miao, Qiyu Wan, Rabeeh Karimi Mahabadi, Rachit Garg, Ran El-Yaniv, Ran Zilberstein, Rasoul Shafipour, Rich Harang, Rick Izzo, Rima Shahbazyan, Rishabh Garg, Ritika Borkar, Ritu Gala, Riyadh Islam, Robert Hesse, Roger Waleffe, Rohit Watve, Roi Koren, Ruoxi Zhang, Russell Hewett, Russell J. Hewett, Ryan Prenger, Ryan Timbrook, Sadegh Mahdavi, Sahil Modi, Samuel Kriman, Sangkug Lim, Sanjay Kariyappa, Sanjeev Satheesh, Saori Kaji, Satish Pasumarthi, Saurav Muralidharan, Sean Narenthiran, Shanmugam Ramasamy, Shantanu Acharya, Shaona Ghosh, Sharath Turuvekere Sreenivas, Shelby Thomas, Shiqing Fan, Shreya Gopal, Shrimai Prabhumoye, Shubham Pachori, Shubham Toshniwal, Shuoyang Ding, Siddharth Singh, Simeng Sun, Smita Ithape, Somshubra Majumdar, Soumya Singhal, Stas Sergienko, Stefania Alborghetti, Stephen Ge, Sugam Dipak Devare, Sumeet Kumar Barua, Suseella Panguluri, Suyog Gupta, Sweta Priyadarshi, Syeda Nahida Akter, Tan Bui, Teodor-Dumitru Ene, Terry Kong, Thanh Do, Tijmen Blankevoort, Tim Moon, Tom Balough, Tomer Asida, Tomer Bar Natan, Tomer Ronen, Tugrul Konuk, Twinkle Vashishth, Udi Karpas, Ushnish De, Vahid Noroozi, Venkat Srinivasan, Venmugil Elango, Victor Cui, Vijay Korthikanti, Vinay Rao, Vitaly Kurin, Vitaly Lavrukhin, Vladimir Anisimov, Wanli Jiang, Wasi Uddin Ahmad, Wei Du, Wei Ping, Wenfei Zhou, Will Jennings, William Zhang, Wojciech Prazuch, Xiaowei Ren, Yashaswi Karnati, Yejin Choi, Yev Meyer, Yi-Fu Wu, Yian Zhang, Yigong Qin, Ying Lin, Yonatan Geifman, Yonggan Fu, Yoshi Suhara, Yubo Gao, Zach Moshe, Zhen Dong, Zhongbo Zhu, Zihan Liu, Zijia Chen, and Zijie Yan. Nvidia nemotron 3: Efficient and open intelligence, 2025b. URL https://arxiv.org/abs/2512.20856.

NVIDIA, Aaron Blakeman, Aaron Grattafiori, Aarti Basant, Abhibha Gupta, Abhinav Khattar, Adi Renduchintala, Aditya Vavre, Akanksha Shukla, Akhiad Bercovich, Aleksander Ficek, Aleksandr Shaposhnikov, Alex Kondratenko, Alexander Bukharin, Alexandre Milesi, Ali Taghibakhshi, Alisa Liu, Amelia Barton, Ameya Sunil Mahabaleshwarkar, Amir Klein, Amit Zuker, Amnon Geifman, Amy Shen, Anahita Bhiwandiwalla, Andrew Tao, Ann Guan, Anubhav Mandarwal, Arham Mehta, Ashwath Aithal, Ashwin Poojary, Asif Ahamed, Asma Kuriparambil Thekkumpate, Ayush Dattagupta, Banghua Zhu, Bardiya Sadeghi, Barnaby Simkin, Ben Lanir, Benedikt Schifferer, Besmira Nushi, Bilal Kartal, Bita Darvish Rouhani, Boris Ginsburg, Brandon Norick, Brandon Soubasis, Branislav Kisacanin, Brian Yu, Bryan Catanzaro, Carlo del Mundo, Chantal Hwang, Charles Wang, Cheng-Ping Hsieh, Chenghao Zhang, Chenhan Yu, Chetan Mungekar, Chintan Patel, Chris Alexiuk, Christopher Parisien, Collin Neale, Damon Mosk-Aoyama, Dan Su, Dane Corneil, Daniel Afrimi, Daniel Rohrer, Daniel Serebrenik, Daria Gitman, Daria Levy, Darko Stosic, David Mosallanezhad, Deepak Narayanan, Dhruv Nathawani, Dima Rekesh, Dina Yared, Divyanshu Kakwani, Dong Ahn, Duncan Riach, Dusan Stosic, Edgar Minasyan, Edward Lin, Eileen Long, Eileen Peters Long, Elena Lantz, Ellie Evans, Elliott Ning, Eric Chung, Eric Harper, Eric Tramel, Erick Galinkin, Erik Pounds, Evan Briones, Evelina Bakhturina, Faisal Ladhak, Fay Wang, Fei Jia, Felipe Soares, Feng Chen, Ferenc Galko, Frankie Siino, Gal Hubara Agam, Ganesh Ajianagadde, Gantavya Bhatt, Gargi Prasad, George Armstrong, Gerald Shen, Gorkem Batmaz, Grigor Nalbandyan, Haifeng Qian, Harsh Sharma, Hayley Ross, Helen Ngo, Herman Sahota, Hexin Wang, Himanshu Soni, Hiren Upadhyay, Huizi Mao, Huy C Nguyen, Huy Q Nguyen, Iain Cunningham, Ido Shahaf, Igor Gitman, Ilya Loshchilov, Ivan Moshkov, Izzy Putterman, Jan Kautz, Jane Polak Scowcroft, Jared Casper, Jatin Mitra, Jeffrey Glick, Jenny Chen, Jesse Oliver, Jian Zhang, Jiaqi Zeng, Jie Lou, Jimmy Zhang, Jining Huang, Joey Conway, Joey Guman, John Kamalu, Johnny Greco, Jonathan Cohen, Joseph Jennings, Joyjit Daw, Julien Veron Vialard, Junkeun Yi, Jupinder Parmar, Kai Xu, Kan Zhu, Kari Briski, Katherine Cheung, Katherine Luna, Keshav Santhanam, Kevin Shih, Kezhi Kong, Khushi Bhardwaj, Krishna C. Puvvada, Krzysztof Pawelec, Kumar Anik, Lawrence McAfee, Laya Sleiman, Leon Derczynski, Li Ding, Lucas Liebenwein, Luis Vega, Maanu Grover, Maarten Van Segbroeck, Maer Rodrigues de Melo, Makesh Narsimhan Sreedhar, Manoj Kilaru, Maor Ashkenazi, Marc Romeijn, Mark Cai, Markus Kliegl, Maryam Moosaei, Matvei Novikov, Mehrzad Samadi, Melissa Corpuz, Mengru Wang, Meredith Price, Michael Boone, Michael Evans, Miguel Martinez, Mike Chrzanowski, Mohammad Shoeybi, Mostofa Patwary, Nabin Mulepati, Natalie Hereth, Nave Assaf, Negar Habibi, Neta Zmora, Netanel Haber, Nicola Sessions, Nidhi Bhatia, Nikhil Jukar, Nikki Pope, Nikolai Ludwig, Nima Tajbakhsh, Nirmal Juluru, Oleksii Hrinchuk, Oleksii Kuchaiev, Olivier Delalleau, Oluwatobi Olabiyi, Omer Ullman Argov, Ouyie Xie, Parth Chadha, Pasha Shamis, Pavlo Molchanov, Pawel Morkisz, Peter Dykas, Peter Jin, Pinky Xu, Piotr Januszewski, Pranav Prashanth Thombre, Prasoon Varshney, Pritam Gundecha, Qing Miao, Rabeeh Karimi Mahabadi, Ran El-Yaniv, Ran Zilberstein, Rasoul Shafipour, Rich Harang, Rick Izzo, Rima Shahbazyan, Rishabh Garg, Ritika Borkar, Ritu Gala, Riyadh Islam, Roger Waleffe, Rohit Watve, Roi Koren, Ruoxi Zhang, Russell J. Hewett, Ryan Prenger, Ryan Timbrook, Sadegh Mahdavi, Sahil Modi, Samuel Kriman, Sanjay Kariyappa, Sanjeev Satheesh, Saori Kaji, Satish Pasumarthi, Sean Narenthiran, Seonmyeong Bak, Sergey Kashirsky, Seth Poulos, Shahar Mor, Shanmugam Ramasamy, Shantanu Acharya, Shaona Ghosh, Sharath Turuvekere Sreenivas, Shelby Thomas, Shiqing Fan, Shreya Gopal, Shrimai Prabhumoye, Shubham Pachori, Shubham Toshniwal, Shuoyang Ding, Siddharth Singh, Simeng Sun, Smita Ithape, Somshubra Majumdar, Soumya Singhal, Stefania Alborghetti, Stephen Ge, Sugam Dipak Devare, Sumeet Kumar Barua, Suseella Panguluri, Suyog Gupta, Sweta Priyadarshi, Syeda Nahida Akter, Tan Bui, Teodor-Dumitru Ene, Terry Kong, Thanh Do, Tijmen Blankevoort, Tom Balough, Tomer Asida, Tomer Bar Natan, Tugrul Konuk, Twinkle Vashishth, Udi Karpas, Ushnish De, Vahid Noroozi, Venkat Srinivasan, Venmugil Elango, Vijay Korthikanti, Vitaly Kurin, Vitaly Lavrukhin, Wanli Jiang, Wasi Uddin Ahmad, Wei Du, Wei Ping, Wenfei Zhou, Will Jennings, William Zhang, Wojciech Prazuch, Xiaowei Ren, Yashaswi Karnati, Yejin Choi, Yev Meyer, Yi-Fu Wu, Yian Zhang, Ying Lin, Yonatan Geifman, Yonggan Fu, Yoshi Suhara, Yubo Gao, Zach Moshe, Zhen Dong, Zihan Liu, Zijia Chen, and Zijie Yan. Nemotron 3 nano: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning, 2025c. URL https://arxiv.org/abs/2512.20848.

NVIDIA, Felix Abecassis, Anjulie Agrusa, Dong Ahn, Jonah Alben, Stefania Alborghetti, Michael Andersch, Sivakumar Arayandi, Alexis Bjorlin, Aaron Blakeman, Evan Briones, Ian Buck, Bryan Catanzaro, Muya Chang, Jinhang Choi, Mike Chrzanowski, Eric Chung, Victor Cui, Steve Dai, Bita Darvish Rouhani, Carlo del Mundo, Deena Donia, Burc Eryilmaz, Henry Estela, Abhinav Goel, Oleg Goncharov, Yugi Guvvala, Robert Hesse, Russell Hewett, Herbert Hum, Ujval Kapasi, Brucez Khailany, Mikao Knight, Alex Kondratenko, Ronny Krashinsky, Ben Lanir, Simon Layton, Michael Lightstone, Daniel Lo, Paulius Micikevicius, Asit Mishra, Tim Moon, Deepak Narayanan, Chao Ni, Abhijit Paithankar, Satish Pasumarthi, Ankit Patel, Mostofa Patwary, Ashwin Poojary, Gargi Prasad, Sweta Priyadarshi, Yigong Qin, Xiaowei Ren, Oleg Rybakov, Charbel Sakr, Sanjeev Satheesh, Stas Sergienko, Pasha Shamis, Kirthi Shankar, Nishant Sharma, Mohammad Shoeybi, Michael Siu, Misha Smelyanskiy, Darko Stosic, Dusan Stosic, Bor-Ying Su, Frank Sun, Nima Tajbakhsh, Shelby Thomas, Przemek Tredak, Evgeny Tsykunov, Gandhi Vaithilingam, Aditya Vavre, Rangharajan Venkatesan, Roger Waleffe, Qiyu Wan, Hexin Wang, Mengdi Wang, Lizzie Wei, Hao Wu, Evan Wu, Keith Wyss, Ning Xu, Jinze Xue, Charlene Yang, Yujia Zhai, Ruoxi Zhang, Jingyang Zhu, and Zhongbo Zhu. Pretraining large language models with nvfp4, 2026. URL https://arxiv.org/abs/2509.25149.

Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Ngoc Quan Pham, Raffaella Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and Raquel Fernández. The LAMBADA dataset: Word prediction requiring a broad discourse context. In Katrin Erk and Noah A. Smith (eds.), Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1525–1534, Berlin, Germany, August 2016. Association for Computational Linguistics. doi: 10.18653/v1/P16-1144. URL https://aclanthology.org/P16-1144/.

Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, Huanqi Cao, Xin Cheng, Michael Chung, Leon Derczynski, Xingjian Du, Matteo Grella, Kranthi Gv, Xuzheng He, Haowen Hou, Przemyslaw Kazienko, Jan Kocon, Jiaming Kong, Bartłomiej Koptyra, Hayden Lau, Jiaju Lin, Krishna Sri Ipsit Mantri, Ferdinand Mom, Atsushi Saito, Guangyu Song, Xiangru Tang, Johan Wind, Stanisław Woźniak, Zhenyuan Zhang, Qinghua Zhou, Jian Zhu, and Rui-Jie Zhu. RWKV: Reinventing RNNs for the transformer era. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), Findings of the Association for Computational Linguistics: EMNLP 2023, pp. 14048–14077, Singapore, December 2023a. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-emnlp.936. URL https://aclanthology.org/2023.findings-emnlp.936/.

Houwen Peng, Kan Wu, Yixuan Wei, Guoshuai Zhao, Yuxiang Yang, Ze Liu, Yifan Xiong, Ziyue Yang, Bolin Ni, Jingcheng Hu, Ruihang Li, Miaosen Zhang, Chen Li, Jia Ning, Ruizhe Wang, Zheng Zhang, Shuguang Liu, Joe Chau, Han Hu, and Peng Cheng. Fp8-lm: Training fp8 large language models, 2023b. URL https://arxiv.org/abs/2310.18313.

Haiquan Qiu and Quanming Yao. Why low-precision transformer training fails: An analysis on flash attention. In C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust (eds.), International Conference on Learning Representations, volume 2026, pp. 70649–70672, 2026. URL https://proceedings.iclr.cc/paper_files/paper/2026/file/733209a1f12071a7ec979e8ffaeb1d99-Paper-Conference.pdf.

Qwen Team. Qwen3-Next: Towards ultimate training & inference efficiency. https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd, 2025a. Blog post, September 2025. Mirror: https://www.alibabacloud.com/blog/602580. Accessed 2026-09-06.

Qwen Team. Qwen3-Next-80B-A3B-Instruct model card. https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct, 2025b. Accessed 2026-09-06.

Pranav Rajpurkar, Robin Jia, and Percy Liang. Know what you don't know: Unanswerable questions for SQuAD. In Iryna Gurevych and Yusuke Miyao (eds.), Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pp. 784–789, Melbourne, Australia, July 2018. Association for Computational Linguistics. doi:10.18653/v1/P18-2124. URL https://aclanthology.org/P18-2124/.

Melissa Roemmele, Cosmin Adrian Bejan, and Andrew S. Gordon. Choice of plausible alternatives: An evaluation of commonsense causal reasoning. In Logical Formalizations of Commonsense Reasoning — Papers from the AAAI 2011 Spring Symposium (SS-11-06), pp. 90–95, 2011. URL https://cdn.aaai.org/ocs/2418/2418-10878-1-PB.pdf.

Bita Darvish Rouhani, Nitin Garegrat, Tom Savell, Ankit More, Kyung-Nam Han, Ritchie Zhao, Mathew Hall, Jasmine Klar, Eric Chung, Yuan Yu, Michael Schulte, Ralph Wittig, Ian Bratt, Nigel Stephens, Jelena Milanovic, John Brothers, Pradeep Dubey, Marius Cornea, Alexander Heinecke, Andres Rodriguez, Martin Langhammer, Summer Deng, Maxim Naumov, Paulius Micikevicius, Michael Siu, and Colin Verrilli. OCP microscaling formats (MX) specification, version 1.0. Open Compute Project, 2023a. URL https://www.opencompute.org/documents/ocpmicroscaling-formats-mx-v1-0-spec-final-pdf.

Bita Darvish Rouhani, Ritchie Zhao, Ankit More, Mathew Hall, Alireza Khodamoradi, Summer Deng, Dhruv Choudhary, Marius Cornea, Eric Dellinger, Kristof Denolf, Dusan Stosic, Venmugil Elango, Maximilian Golub, Alexander Heinecke, Phil James-Roxby, Dharmesh Jani, Gaurav Kolhe, Martin Langhammer, Ada Li, Levi Melnick, Maral Mesmakhosroshahi, Andres Rodriguez, Michael Schulte, Rasoul Shafipour, Lei Shao, Michael Siu, Pradeep Dubey, Paulius Micikevicius, Maxim Naumov, Colin Verrilli, Ralph Wittig, Doug Burger, and Eric Chung. Microscaling data formats for deep learning, 2023b. URL https://arxiv.org/abs/2310.10537.

Keisuke Sakaguchi, Ronan LeBras, Chandra Bhagavatula, and Yejin Choi. Winogrande: an adversarial winograd schema challenge at scale. Communications of the ACM, 64(9):99–106, August 2021. ISSN 1557-7317. doi: 10.1145/3474381. URL http://dx.doi.org/10.1145/3474381.

Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. In Marina Meila and Tong Zhang (eds.), Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pp. 9355–9366. PMLR, 18–24 Jul 2021. URL https://proceedings.mlr.press/v139/schlag21a.html.

Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: Fast and accurate attention with asynchrony and low-precision. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (eds.), Advances in Neural Information Processing Systems, volume 37, pp. 68658–68685. Curran Associates, Inc., 2024. doi: 10.52202/079017-2193. URL https://proceedings.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf.

Noam Shazeer. Fast transformer decoding: One write-head is all you need, 2019. URL https://arxiv.org/abs/1911.02150.

Dan Su, Kezhi Kong, Ying Lin, Joseph Jennings, Brandon Norick, Markus Kliegl, Mostofa Patwary, Mohammad Shoeybi, and Bryan Catanzaro. Nemotron-CC: Transforming Common Crawl into a refined long-horizon pretraining dataset. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), Proceedings of the 63rd Annual Meeting of the Association

for Computational Linguistics (Volume 1: Long Papers), pp. 2459–2475, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long.123. URL https://aclanthology.org/2025.acl-long.123/.

Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurelien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. Llama 2: Open foundation and fine-tuned chat models, 2023. URL https://arxiv.org/abs/2307.09288.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 30. Curran Associates, Inc., 2017. URL https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.

Alex Wang, Yada Pruksachatkun, Nikita Nangia, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, and Samuel Bowman. Superglue: A stickier benchmark for general-purpose language understanding systems. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 32. Curran Associates, Inc., 2019. URL https://proceedings.neurips.cc/paper_files/paper/2019/file/4496bf24afe7fab6f046bf4923da8de6-Paper.pdf.

Johannes Welbl, Nelson F. Liu, and Matt Gardner. Crowdsourcing multiple choice science questions. In Leon Derczynski, Wei Xu, Alan Ritter, and Tim Baldwin (eds.), Proceedings of the 3rd Workshop on Noisy User-generated Text, pp. 94–106, Copenhagen, Denmark, September 2017. Association for Computational Linguistics. doi: 10.18653/v1/W17-4413. URL https://aclanthology.org/W17-4413/.

Mitchell Wortsman, Peter Liu, Lechao Xiao, Katie Everett, Alexander Alemi, Ben Adlam, JD Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha Sohl-Dickstein, Kelvin Xu, Jaehoon Lee, Justin Gilmer, and Simon Kornblith. Small-scale proxies for large-scale transformer training instabilities. In B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun (eds.), International Conference on Learning Representations, volume 2024, pp. 49844-49869, 2024. URL https://proceedings.iclr.cc/paper_files/paper/2024/file/d848cb2c84f0bba7f1f73cf232734c40-Paper-Conference.pdf.

Haocheng Xi, Han Cai, Ligeng Zhu, Yao Lu, Kurt Keutzer, Jianfei Chen, and Song Han. Coat: Compressing optimizer states and activations for memory-efficient fp8 training. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.), International Conference on Learning Representations, volume 2025, pp. 42989–43011, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/file/6ac807c9b296964409b277369e55621a-Paper-Conference.pdf.

Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett, and Felix Berkenkamp (eds.), Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pp. 56501–56523. PMLR, 21–27 Jul 2024a. URL https://proceedings.mlr.press/v235/yang24ab.html.

Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang (eds.), Advances in Neural Information Processing Systems, volume 37, pp. 115491–115522. Curran Associates, Inc., 2024b. doi: 10.52202/079017-3668. URL https://proceedings.neurips.cc/paper_files/paper/2024/file/d13a3eae72366e61dfdc7eea82eeb685-Paper-Conference.pdf.

Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.), International Conference on Learning Representations, volume 2025, pp. 29687–29707, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/file/4904fad153f6434a7bcf04465d4be2cc-Paper-Conference.pdf.

Ted Zadouri, Markus Hoehnerbach, Jay Shah, Vijay Thakkar, and Tri Dao. Flashattention-4: Algorithm and kernel pipelining co-design for asymmetric hardware scaling. In A. Chowdhery and Z. Jia (eds.), Proceedings of Machine Learning and Systems, volume 8, pp. 912–926. MLSys, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/file/ae8b0b5838ba510daff1198474e7b984-Paper-Conference.pdf.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In Anna Korhonen, David Traum, and Lluís Márquez (eds.), Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pp. 4791–4800, Florence, Italy, July 2019. Association for Computational Linguistics. doi: 10.18653/v1/P19-1472. URL https://aclanthology.org/P19-1472/.

Aohan Zeng, Xiao Liu, Zhengxiao Du, Zihan Wang, Hanyu Lai, Ming Ding, Zhuoyi Yang, Yifan Xu, Wendi Zheng, Xiao Xia, Weng Lam Tam, Zixuan Ma, Yufei Xue, Jidong Zhai, Wenguang Chen, Peng Zhang, Yuxiao Dong, and Jie Tang. Glm-130b: An open bilingual pre-trained model, 2023. URL https://arxiv.org/abs/2210.02414.

Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, and Jianfei Chen. SageAttention2: Efficient attention with thorough outlier smoothing and per-thread INT4 quantization. In Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu (eds.), Proceedings of the 42nd International Conference on Machine Learning, volume 267 of Proceedings of Machine Learning Research, pp. 75097–75119. PMLR, 13–19 Jul 2025a. URL https://proceedings.mlr.press/v267/zhang25ae.html.

Jintao Zhang, Jia Wei, Haoxu Wang, Pengle Zhang, Xiaoming Xu, Haofeng Huang, Kai Jiang, Jianfei Chen, and Jun Zhu. Sageattention3: Microscaling fp4 attention for inference and an exploration of 8-bit training. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen (eds.), Advances in Neural Information Processing Systems, volume 38, Main Conference, pp. 53901–53931. Curran Associates, Inc., 2025b. doi: 10.52202/085713-1799. URL https://proceedings.neurips.cc/paper_files/paper/2025/file/4db397e0f760cc573c681e81a01a3dba-Paper-Conference.pdf.

Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, and Jianfei Chen. Sageattention: Accurate 8-bit attention for plug-and-play inference acceleration. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.), International Conference on Learning Representations, volume 2025, pp. 71566–71585, 2025c. URL https://proceedings.iclr.cc/paper_files/paper/2025/file/b286c344d38e10d2466c0514b78e2f36-Paper-Conference.pdf.

Jintao Zhang, Marco Chen, Haoxu Wang, Kai Jiang, Ion Stoica, Joseph E. Gonzalez, Jianfei Chen, and Jun Zhu. Sagebwd: A trainable low-bit attention, 2026a. URL https://arxiv.org/abs/2603.02170.

Peiyuan Zhang, Matthew Noto, Wenxuan Tan, Chengquan Jiang, Will Lin, Wei Zhou, and Hao Zhang. Attn-qat: 4-bit attention with quantization-aware training, 2026b. URL https://arxiv.org/abs/2603.00040.

### A EXTENDED DISCUSSION

We provide additional background on low-precision hardware, training systems, and attention architectures. We then derive the stale-delta quantization residual and its implications for key gradients.

### A.1 LOW-PRECISION HARDWARE AND TRAINING SYSTEMS

Formats and scaling. E4M3 and E5M2 are 8-bit floating-point formats (Micikevicius et al., 2022) standardized in OCP OFP8 (Micikevicius et al., 2023). The OCP Microscaling (MX) specification adds block-scaled formats such as MXFP8, sharing an 8-bit power-of-two E8M0 scale across each block of 32 values (Rouhani et al., 2023a;b). Per-tensor FP8 training typically uses E4M3 for forward tensors and the wider-range E5M2 for gradients; finer-grained MXFP8 scaling makes E4M3 practical for both passes, including activation gradients (Mishra et al., 2025).

Hardware capabilities and realized speedups. Tensor Core throughput figures below are peak dense rates. Hopper introduced FP8 Tensor Cores, with H100 SXM peaking at 1,979 TFLOPS in FP8 versus 989 TFLOPS in BF16 and Transformer Engine managing per-tensor scaling (NVIDIA, 2023; 2026d). B200 peaks at 4.5 PFLOPS in FP8 versus 2.2 PFLOPS in BF16, while Blackwell adds native Tensor Core block scaling for MXFP8 and NVFP4 (NVIDIA, 2025; 2026c). NVFP4 offers 2× the FP8 throughput on Blackwell and 3× on Blackwell Ultra (Aubrey & Stam, 2025). Preliminary Rubin specifications list training throughput of up to 17.5, 35, and 4 PFLOPS for FP8, NVFP4, and BF16, respectively, with 19.2 TB/s of HBM4 bandwidth per GPU; partner availability was announced for the second half of 2026 (NVIDIA, 2026b;a). Realized gains are smaller. Transformer Engine reports about a 1.7× FP8 GEMM speedup over BF16 on Hopper, with remaining BF16 operators, especially attention, limiting end-to-end speedups (NVIDIA, 2026e). FP32 remains standard for softmax because of training stability (Ding et al., 2021; Zeng et al., 2023; Qiu & Yao, 2026); H100 exponential throughput is largely precision-independent at about 3.9 TFLOPS, so FP8 primarily benefits the attention matmuls (Shah et al., 2024).

Training-system scope and precision exceptions. FP8-LM stores gradients, all-reduce traffic, and Adam's first moment in FP8, while COAT quantizes activations and both optimizer moments (Peng et al., 2023b; Xi et al., 2025). DeepSeek-V3 executes forward, activation-gradient, and weight-gradient GEMMs of its quantized linear layers in FP8 but retains the original precision for embeddings, the output head, gating, normalization, and attention operators (DeepSeek-AI et al., 2025). NVIDIA reports BF16 parity using simulated MXFP8 linear-layer GEMMs in an 8B model trained on 15T tokens (Mishra et al., 2025), and NVFP4 pretraining of a 12B model on 10T tokens with 16% of its linear layers retained in BF16 (NVIDIA et al., 2026). Nemotron 3, a hybrid Mamba-MoE architecture, uses native NVFP4 pretraining for up to 25T tokens, but retains QKV and attention output projections in BF16 and reports worse loss when jointly quantizing them with Mamba output projections (NVIDIA et al., 2025b). At the trillion-parameter scale, Ling-1T applies blockwise FP8 to most linear layers, reporting at most a 0.25% relative loss difference from BF16 after 900B tokens (Ling Team et al., 2025). Kimi K3 uses MXFP4 for routed-expert weights during post-training (Kimi Team et al., 2026a). These systems retain higher precision for the attention core by excluding it or restricting low-precision computation to linear or expert GEMMs (Peng et al., 2023b; Xi et al., 2025; DeepSeek-AI et al., 2025; Mishra et al., 2025; NVIDIA et al., 2026; Ling Team et al., 2025; NVIDIA et al., 2025b; Kimi Team et al., 2026a).

### A.2 ATTENTION AND HYBRID ARCHITECTURES

Softmax attention variants. Grouped-query attention (GQA) shares each key-value head across a group of query heads, interpolating between multi-head and multi-query attention (Shazeer, 2019; Ainslie et al., 2023). Multi-head latent attention (MLA) jointly compresses keys and values into a low-dimensional latent representation, reducing the inference KV cache while retaining softmax attention (DeepSeek-AI et al., 2025). QK normalization controls logit growth using scaled  $ \ell_{2} $ normalization (Henry et al., 2020) or LayerNorm (Dehghani et al., 2023; Wortsman et al., 2024).

Recurrent and hybrid architectures. Linear attention replaces softmax with kernel inner products, enabling recurrent computation with a constant-size state (Katharopoulos et al., 2020). Related

models use data-dependent gating (GLA, Mamba, and Mamba2) (Yang et al., 2024a; Gu & Dao, 2024; Dao & Gu, 2024), per-channel decay (RWKV) (Peng et al., 2023a), or delta-rule updates (DeltaNet) (Schlag et al., 2021; Yang et al., 2024b). Gated DeltaNet (GDN) combines gating and the delta rule (Yang et al., 2025), updating its recurrent state as

 $$ \mathbf{S}_{t}=\mathbf{S}_{t-1}\big(\alpha_{t}(\mathbf{I}-\beta_{t}\mathbf{k}_{t}\mathbf{k}_{t}^{\top})\big)+\beta_{t}\mathbf{v}_{t}\mathbf{k}_{t}^{\top}. $$ 

To address limitations in retrieval (MiniMax et al., 2025) and in-context learning (Lenz et al., 2025), hybrid models interleave recurrent and softmax layers. Nemotron-H devotes approximately 8% of its layers to attention (NVIDIA et al., 2025a); Kimi Linear uses three KDA layers per MLA layer (Kimi Team et al., 2025); and Qwen3-Next uses three GDN layers per gated-attention layer (Qwen Team, 2025a; b).

### A.3 PROOF OF THE QUANTIZATION RESIDUAL

We derive equation 2 for a fixed attention head. Indices i, j, and k denote query positions, key positions, and value channels, respectively.

Step 1. Fix the operands and assumptions. Throughout Section 3 and this proof, P and dO denote the FP32 softmax probabilities and BF16 output gradient before FP8 quantization. FP8-quantized operands  $ \widehat{P} $,  $ \widehat{dO} $, and  $ \widehat{V} $ are represented by their dequantized values including block scales. To isolate operand-quantization effects, we assume exact row normalization,

 $$ \sum_{j}P_{ij}=1. $$ 

For causal attention, masked entries of both $P$ and $\widehat{P}$ are zero, so all sums may include the full key index range. We assume FP32 accumulation and output for the forward product $\widehat{P}\widehat{V}$ and the backward product $\widehat{dO}\widehat{V}^{\top}$. The same effective $\widehat{V}$ is used in both passes, and we neglect FP32 accumulation and reduction rounding, as well as any output-storage rounding. Thus $\widehat{O}$ and $\widehat{dP}$ denote the FP32 outputs computed from quantized operands, with components

 $$ \widehat{O}_{i k}=\sum_{j}\widehat{P}_{i j}\widehat{V}_{j k},\qquad\widehat{d P}_{i j}=\sum_{k}\widehat{d O}_{i k}\widehat{V}_{j k}. $$ 

The saved-output correction uses the BF16 output gradient $dO$, while $\widehat{dP}$ uses its FP8-quantized counterpart $\widehat{dO}$. Thus the stale correction and score gradient are

 $$ \delta_{i}^{\mathrm{stale}}=\sum_{k}dO_{ik}\widehat{O}_{ik},\qquad dS_{ij}^{\mathrm{stale}}=P_{ij}\big(\widehat{dP}_{ij}-\delta_{i}^{\mathrm{stale}}\big). $$ 

Step 2. Expand the row sum. Define the row-sum residual as  $ \varepsilon_i $. Because  $ \delta_i^{\text{stale}} $ is constant across row  $ i $, equation 7 gives

 $$ \begin{align*}\varepsilon_{i}=\sum_{j}d S_{ij}^{\mathrm{stale}}&=\sum_{j}P_{ij}\widehat{dP}_{ij}-\delta_{i}^{\mathrm{stale}}\sum_{j}P_{ij}\\&=\sum_{j}P_{ij}\widehat{dP}_{ij}-\sum_{k}dO_{ik}\widehat{O}_{ik}.\end{align*} $$ 

Step 3. Substitute the products and interchange sums. Substituting equation 8 into equation 10 and interchanging the finite sums yields

 $$ \begin{align*}\varepsilon_{i}&=\sum_{j}P_{ij}\biggl(\sum_{k}\widehat{dO}_{ik}\widehat{V}_{jk}\biggr)-\sum_{k}dO_{ik}\biggl(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\biggr)\\&=\sum_{k}\widehat{dO}_{ik}\biggl(\sum_{j}P_{ij}\widehat{V}_{jk}\biggr)-\sum_{k}dO_{ik}\biggl(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\biggr).\end{align*} $$ 

Step 4. Add and subtract the common mixed term. Define the term that combines  $ \widehat{dO} $ with the quantized forward probabilities,

 $$ M_{i}=\sum_{k}\widehat{dO}_{ik}\biggl(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\biggr). $$ 

Adding and subtracting  $ M_{i} $ in equation 11 separates the two operand mismatches,

 $$ \begin{aligned}\varepsilon_{i}=&\Big[\sum_{k}\widehat{dO}_{ik}\Big(\sum_{j}P_{ij}\widehat{V}_{jk}\Big)-M_{i}\Big]+\Big[M_{i}-\sum_{k}dO_{ik}\Big(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\Big)\Big]\\=&\sum_{k}\widehat{dO}_{ik}\Big(\sum_{j}(\underbrace{P_{ij}-\widehat{P}_{ij}}_{\begin{subarray}{c}\text{probability}\\ \text{quantization error}\end{subarray}})\widehat{V}_{jk}\Big)+\sum_{k}(\underbrace{\widehat{dO}_{ik}-dO_{ik}}_{\begin{subarray}{c}\text{gradient}\\ \text{quantization error}\end{subarray}})\Big(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\Big).\end{aligned} $$ 

This is equation 2. The first term captures the mismatch between $P$ in the score gradient and $\widehat{P}$ in the saved forward output. The second captures the mismatch between $\widehat{dO}$ in the backward product and $dO$ in the saved-output correction. The contributions need not vanish or cancel, so a nonzero row sum is possible but not guaranteed. The assumptions exclude additional residuals from finite-precision normalization, accumulation, output storage, and reductions. The derivation applies before any subsequent quantization of $dS$.

Zero column sums of the key gradient. For the queries and keys entering  $ S = QK^{\top}/\sqrt{d} $, the key gradient is  $ dK = dS^{\top}Q/\sqrt{d} $. Using the exact-arithmetic zero-row-sum invariant in equation 1,

 $$ \sum_{j}d K_{j c}=\frac{1}{\sqrt{d}}\sum_{j}\sum_{i}d S_{i j}Q_{i c}=\frac{1}{\sqrt{d}}\sum_{i}Q_{i c}\sum_{j}d S_{i j}=0. $$ 

Thus, the key gradients sum to zero across tokens in each channel c.

### A.4 LIMITATIONS

Infrastructure and performance. Delta-Matching enables FP8 GEMMs in FFNs, attention projections, and all seven attention-core matmuls, but our training stack is not fully optimized. The correction uses a separate pass, leaving room for kernel fusion, improved memory reuse, and integration with neighboring quantizers. Further opportunities include reducing context-parallel communication costs by exchanging attention activations in FP8 and scheduling kernels to overlap recomputation with other backward computations. Our throughput measurements isolate attention kernels rather than end-to-end training performance or distributed scaling (Appendix C.2). They exclude input quantization and autograd-wrapper overhead for our FP8 kernels, while the baselines include wrapper overhead and cuDNN/TE FP8 also include input casting. Despite speedups over FA3 BF16, Delta-Matching is slower than cuDNN BF16 at head dimension 128 under this accounting. We have not compared runtime against the quality-preserving BF16-dP alternative in Appendix C.4.2. Turning numerical feasibility into system-level speed and memory savings remains an important engineering direction. Nearly full FP8 refers to these GEMM operands, not every operator or stored tensor (Appendix B.2.2).

Architecture and training scale. Our experiments reach 5.29B parameters with 30B-token base pretraining, but do not establish how stale-delta degradation behaves at substantially larger scales or longer durations. The 2.58B pure-GQA and 1.67B Mamba-2/GQA models exhibit severe attention-layer gain corruption despite small validation-loss gaps (Appendix C.5). We have not established whether further scaling these architectures would turn that corruption into substantial training-loss or downstream degradation. Masking probes suggest compensation elsewhere in the network but do not identify the compensating components or predict when that compensation might fail.

Optimizer coverage. Most experiments use AdamW, supplemented by a 28,610-step Muon-based study with one model configuration and initialization (Appendix C.7). Muon updates hidden matrices, while QK-normalization gains and other remaining parameters still use AdamW. The row-correction identity is optimizer-independent, but broader Muon coverage and other optimizer recipes remain untested.

Scope of the numerical guarantee. Delta-Matching restores the zero-row-sum invariant under the stated assumptions, up to FP32 rounding and before subsequent $dS$ quantization (Section 3.4). It does not remove ordinary FP8 operand errors or guarantee convergence and BF16-equivalent performance for arbitrary models and training recipes. Our evidence supports error accumulation over optimizer updates, but does not provide a quantitative law predicting the onset or magnitude of performance loss.

### B EXPERIMENT SETUP

We document the data recipes, training configurations, evaluation protocols, and FP8 attention kernel numerics. We also define reporting conventions and the quantities plotted in Figure 3.

### B.1 DATA RECIPE

Nemotron-CC v2.1. We use Nemotron-CC v2.1 (Su et al., 2025; NVIDIA et al., 2025c), restricted to its High-Quality and High-Quality-DQA subsets. Text is tokenized with the 32,000-entry Llama-2 tokenizer (Touvron et al., 2023). Each document is wrapped with BOS and EOS tokens, then concatenated into a token stream. We construct a validation split by independently holding out each document with probability 0.02 using a fixed seed, then shuffling the held-out documents. The validation stream contains 740,467 documents and 807,013,275 tokens. Packed windows can cross document boundaries without resetting positions or recurrent state.

ProLong-64K. For context extension, ProLong-64K data (Gao et al., 2025) are retokenized with the same Llama-2 tokenizer and repacked into 65,536-token chunks. Held-out windows are disjoint from the training pool. The validation stream contains 256 chunks totaling 16,777,216 tokens. Appendix B.5 specifies how these streams are scored.

### B.2 TRAINING CONFIGURATION

### B.2.1 MODEL ARCHITECTURES

Table 6 summarizes the model geometries. Each hybrid repeats three recurrent layers followed by one softmax-attention layer. All models use SwiGLU FFNs, RMSNorm before each token mixer and FFN, a final RMSNorm, and tied input and output embeddings with a 32,000-token vocabulary. RMSNorm uses  $ \epsilon = 10^{-6} $ and FP32 computation. Unless stated otherwise, attention uses query and key RMSNorm and a sigmoid output gate. Hybrid GQA applies RoPE to one quarter of each head with  $ \theta = 10^7 $.

<div style="text-align: center;"><div style="text-align: center;">Table 6: Model architectures. Parameter counts are in billions, rounded to four decimal places.  $ L_{r} $ and  $ L_{a} $ count recurrent and softmax-attention layers;  $ h_{q}/h_{kv} $ gives the query and key-value head counts, and d is the attention head dimension. For MLA, the head counts describe the expanded tensors entering the attention core.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>Params (B)</td><td style='text-align: center; word-wrap: break-word;'>$ L_r/L_a $</td><td style='text-align: center; word-wrap: break-word;'>Hidden</td><td style='text-align: center; word-wrap: break-word;'>FFN</td><td style='text-align: center; word-wrap: break-word;'>$ h_q/h_{kv} $</td><td style='text-align: center; word-wrap: break-word;'>d</td><td style='text-align: center; word-wrap: break-word;'>RoPE fraction</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/GQA</td><td style='text-align: center; word-wrap: break-word;'>0.5693</td><td style='text-align: center; word-wrap: break-word;'>15/5</td><td style='text-align: center; word-wrap: break-word;'>1280</td><td style='text-align: center; word-wrap: break-word;'>3840</td><td style='text-align: center; word-wrap: break-word;'>6/2</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/GQA</td><td style='text-align: center; word-wrap: break-word;'>1.6654</td><td style='text-align: center; word-wrap: break-word;'>18/6</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>6144</td><td style='text-align: center; word-wrap: break-word;'>16/4</td><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/GQA</td><td style='text-align: center; word-wrap: break-word;'>1.6654</td><td style='text-align: center; word-wrap: break-word;'>18/6</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>6144</td><td style='text-align: center; word-wrap: break-word;'>8/2</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/GQA</td><td style='text-align: center; word-wrap: break-word;'>5.2886</td><td style='text-align: center; word-wrap: break-word;'>24/8</td><td style='text-align: center; word-wrap: break-word;'>3072</td><td style='text-align: center; word-wrap: break-word;'>9216</td><td style='text-align: center; word-wrap: break-word;'>16/4</td><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/MLA</td><td style='text-align: center; word-wrap: break-word;'>1.6654</td><td style='text-align: center; word-wrap: break-word;'>18/6</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>6144</td><td style='text-align: center; word-wrap: break-word;'>16/16</td><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>1/2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>KDA/GQA</td><td style='text-align: center; word-wrap: break-word;'>1.6648</td><td style='text-align: center; word-wrap: break-word;'>18/6</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>8064</td><td style='text-align: center; word-wrap: break-word;'>16/4</td><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Pure GQA</td><td style='text-align: center; word-wrap: break-word;'>1.4749</td><td style='text-align: center; word-wrap: break-word;'>0/28</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>6144</td><td style='text-align: center; word-wrap: break-word;'>16/8</td><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mamba-2/GQA</td><td style='text-align: center; word-wrap: break-word;'>1.6665</td><td style='text-align: center; word-wrap: break-word;'>18/6</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>7104</td><td style='text-align: center; word-wrap: break-word;'>16/4</td><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>1/4</td></tr></table>

GDN/GQA and attention variants. GDN layers use key dimension 128, value dimension 256, width-4 convolutions on queries, keys, and values, and gated output RMSNorm. Key/value head counts are 10/10, 16/16, and 16/32 at 569M, 1.67B, and 5.29B parameters, respectively. The NoPE and no-QK-norm variants use the 1.67B, head-dimension-128 geometry. NoPE removes RoPE only

from the GQA layers, leaving the recurrent layers unchanged; no-QK-norm removes only the query and key RMSNorms. The Head Dim 256 variant uses 8 query and 2 KV heads instead of 16 and 4, preserving the total query and KV widths. Its precision and implementation settings also differ from the base configuration, as specified below.

GDN/MLA and KDA/GQA. MLA uses a KV latent of dimension 384 and a shared rotary key of dimension 64. A linear projection maps the 2048-dimensional hidden state to their combined 448-dimensional representation. After RMS normalization, the latent is projected to 1024-dimensional keys and 2048-dimensional values. Each query/key head contains 64 rotary and 64 non-rotary channels, normalized separately, with  $ \theta = 10^7 $. The GDN layers are unchanged from the base model. KDA instead uses 16 recurrent heads with key and value dimensions of 128, rank-128 decay and output gates, width-4 convolutions, and gated output RMSNorm. Its FFN width increases to 8064 for approximate parameter parity.

Pure GQA and Mamba-2/GQA. The pure GQA model has 28 attention layers, no recurrent layers or attention output gate, and full-head RoPE with  $ \theta = 10^6 $. The Mamba-2 hybrid retains the base GQA configuration and replaces GDN with Mamba-2 layers using 64 recurrent heads of dimension 64, state size 128, one group, expansion factor 2, convolution width 4, chunk size 256, and gated RMSNorm. Its FFN width increases to 7104 for approximate parameter parity.

### B.2.2 TRAINING GEMM PRECISION

Table 7 distinguishes attention-core precision from FFN and attention-projection precision. P0–P4 describe GEMM operands, not every operation or stored tensor in the model. FP8 attention retains higher precision for softmax, row reductions, and accumulation. Recurrent layers remain in BF16 with higher-precision internal computations; normalization, embeddings, and the output head are not converted to FP8 linear layers. Master parameters, AdamW states, and gradient reductions remain in FP32. The full FP8 configuration P4 thus covers the attention core, FFNs, and projections, not all model components.

<div style="text-align: center;"><div style="text-align: center;">Table 7: Training GEMM operand precision. Attention projections denote QKVO for GQA and include the latent and up-projections for MLA. Precision scope is independent of stale, consistent-dO, or matched delta construction.</div> </div>




| ID | Configuration | Attention core | FFNs | Projections |
| --- | --- | --- | --- | --- |
| P0 | BF16 reference | BF16 | BF16 | BF16 |
| P1 | FP8 FFNs only | BF16 | FP8 | BF16 |
| P2 | Attention-core-only FP8 | FP8 | BF16 | BF16 |
| P3 | FP8 attention and FFNs | FP8 | FP8 | BF16 |
| P4 | FP8 attention, FFNs, and projections | FP8 | FP8 | FP8 |

Our FP8 attention uses E4M3 operands with block scaling. Appendix B.6 specifies our FP8 attention quantizers, accumulation windows, and backward passes. FP8 linear layers use tensorwise dynamic scaling, with E4M3 inputs and weights and E5M2 output gradients for forward, input-gradient, and weight-gradient GEMMs. The cuDNN/Transformer Engine (TE) baseline uses HYBRID delayed scaling, a maximum-amplitude history of length 16, and BF16 external inputs and outputs.

Naive FP8 uses the saved-output correction, while the consistent dO uses the same rounded output-gradient values as the backward GEMM in that correction. Delta-Matching instead forms the correction from the backward operands as defined in Section 3.4. The cuDNN/TE baseline uses its own saved-output correction.

### B.2.3 OPTIMIZATION AND TRAINING RECIPES

Pretraining. Unless noted otherwise, stage-1 runs train for 28,610 optimizer steps on the Nemotron-CC training split in Appendix B.1. The global batch contains 128 sequences of 8192 tokens, giving 1,048,576 tokens per step and approximately 30B tokens overall. Except for the Muon-based study in Appendix C.7, we use AdamW (Kingma & Ba, 2017; Loshchilov & Hutter, 2019) with  $ \beta_1 = 0.9 $,  $ \beta_2 = 0.95 $,  $ \epsilon = 10^{-8} $, weight decay 0.1, and global gradient-norm clipping

at 1.0. One-dimensional parameters and embeddings, including the tied output head, are excluded from weight decay. The learning rate warms up linearly for 952 steps to  $ 2.4 \times 10^{-3} $, remains constant through step 22,888, and decays linearly to zero over the last 5722 steps. The objective adds a z-loss of  $ 10^{-4} $ times the mean squared log-partition to next-token cross-entropy. We use no dropout and keep the data order fixed across runs; the reported run seeds vary model initialization.

Initialization. Linear weights and embeddings use a zero-mean Gaussian with standard deviation 0.02; biases are zero. Weights named o_proj or down_proj are additionally scaled by  $ 1/\sqrt{2L} $ for L decoder layers. Recurrent parameters outside Linear modules, including convolutions and state-space parameters, retain their library initialization. MLA's value up-projection is an exception, with standard deviation  $ 0.02\sqrt{2048/384} $.

Context extension. Every method starts from the completed BF16/FP32 reference checkpoint of its initialization seed, with a fresh optimizer, rather than from its own stage-1 arm. We train on ProLong-64K for 28,000 steps with 16 sequences of 65,536 tokens per global batch, preserving 1,048,576 tokens per step and adding approximately 29.4B tokens. The learning rate warms up for 100 steps to  $ 8 \times 10^{-4} $, stays constant through step 26,000, and decays linearly to zero at step 28,000. Other optimizer settings follow pretraining. YaRN uses extension factor 8,  $ \beta_{fast} = 32 $, and  $ \beta_{slow} = 1 $; the post-RoPE query is multiplied by  $ (1 + 0.1 \ln 8)^2 \approx 1.459 $. At step 18,000, training resumes from the checkpoint with optimizer state and data-order continuity, while the selected corpus fraction expands from the first 60% to the first 85%. Transformer Engine's amplitude history is not checkpointed and restarts at this transition. All reported context-extension results use the final 28,000-step export.

### B.2.4 EXPERIMENT CONFIGURATIONS

Table 8 maps each result group to its model, precision scope, and hardware. MP denotes the BF16/FP32 attention reference, which already uses FP8 FFNs in P1 configurations. Its attention projections remain BF16, so MP–P4 comparisons also change projection precision. The naive and Delta-Matching arms within each main comparison share the same precision scope and attention implementation, differing in delta construction. Experiments use two initialization seeds unless otherwise noted.

<div style="text-align: center;"><div style="text-align: center;">Table 8: Configurations behind the result tables and diagnostic figures. P0–P4 are defined in Table 7. Each run uses eight GPUs of the listed type. The FP8-linear configurations are detailed in Appendix C.3.</div> </div>




| Results | Model or variant | MP | FP8 | GPUs |
| --- | --- | --- | --- | --- |
| Figure 3 | 1.67B GDN/GQA, d = 128 | P1 | P4 | H100 |
| Figure 9 | 1.67B GDN/GQA, Muon, d = 128 | P1 | P4 | H100 |
| Table 21 | 1.67B GDN/GQA, Muon and AdamW, d = 128 | P1 | P4 | H100 |
| Table 1a | 1.67B GDN/GQA, d = 128 | P1 | P4 | H100 |
| Table 2 | NoPE | P1 | P4 | H100 |
| Table 2 | No QK-norm | P1 | P4 | H200 |
| Table 2 | Head Dim 256 | P0 | P2 | H100 |
| Table 3 | 1.67B GDN/MLA | P1 | P4 | H200 |
| Table 3 | 1.67B KDA/GQA | P1 | P4 | H200 |
| Table 4 | 569M GDN/GQA | P1 | P4 | H100 |
| Table 4 | 5.29B GDN/GQA | P1 | P4 | H100 |
| Table 5 | 1.67B GDN/GQA, 64K | P1 | P4 | H100 |
| Table 12 | 1.67B GDN/GQA, d = 256 | P0/P1 | P3/P4 | H100 |
| Table 18 | 1.475B pure GQA | P0 | P2 | H100 |
| Table 19 | 1.67B Mamba-2/GQA | P1 | P4 | H200 |

Training dynamics in Figure 3. The BF16/FP32, stale-delta, and Delta-Matching runs share one initialization seed and data order, following the pretraining recipe in Appendix B.2.3. The diagnostics cover the first 6,000 steps of the 28,610-step learning-rate schedule, with panels (a, b) using step-6,000 checkpoints and panel (c) recording gains every 25 steps. Offline probe details are given in Appendix B.4.

Hardware and batching. Each run uses a single node with eight H100 GPUs (80GB each) or eight H200 GPUs (141GB each), with FSDP2 across all eight GPUs. Master parameters remain in FP32, while forward/backward parameters are BF16 before any FP8 operand casts. At 8K context, the usual per-GPU batch and accumulation count are 2 and 8; they are 4 and 4 for 569M and H200 runs, and 1 and 16 for 5.29B. At 64K, they are 1 and 2. Selective activation checkpointing is enabled for Head Dim 256, FP8-linear, pure-GQA, 569M, and context-extension runs, and for the first 5.29B seed; it is disabled otherwise.

### B.3 EVALUATION CONFIGURATION

All methods are evaluated from BF16 Hugging Face exports through the same inference path; FP8 is used during training, not benchmark evaluation. Exports preserve GQA or MLA, the recurrent layers, and the layer pattern. Attention uses FlashAttention-2 (Dao, 2024), with a BF16 KV cache for generation; GatedDeltaNet uses fla kernels with FP32 recurrent state. The bundled tokenizer matches Llama-2, and padding uses the EOS token. Harness-based benchmarks use unmodified lm-evaluation-harness 0.4.12 task definitions (Gao et al., 2021) with our model wrapper; RULER uses a separate evaluator. RULER, extraction, and TriviaQA use continuous-batching generation with greedy selection from FP32 logits; CS9 and MMLU use the model's forward pass. Their likelihood scores use BF16 log-softmax and BF16 answer sums, with exact ties resolved in favor of the first choice. Validation CE runs on one GPU with batch size 4 at 8K and 1 at 64K. Downstream evaluation is data-parallel over eight GPUs, with per-GPU batch sizes 32 for CS9, extraction, and TriviaQA, 16 for MMLU and base RULER, and 4 for context-extension RULER. The environment uses PyTorch 2.12.0+cu130, Transformers 5.9.0, flash_attn 2.8.3.post1, and flash-linear-attention 0.5.0.

### B.4 REPORTING CONVENTIONS AND UNCERTAINTY

Unless otherwise stated, tables report the arithmetic mean  $ \pm $ one standard error (SE) across initialization seeds. The SE is  $ s/\sqrt{n} $, where s is the sample standard deviation and n is the seed count specified in each caption. Reported benchmark error bars do not include benchmark-sampling uncertainty. For CS9 and extraction, we first compute each aggregate within a seed, then calculate its SE across seeds rather than averaging the component SEs. For metric values  $ x_1, \ldots, x_n $ from the individual seeds,

 $$ s=\sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_{i}-\bar{x})^{2}},\qquad\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_{i}. $$ 

For paired validation-loss contrasts, the SE is the sample standard deviation of per-window loss differences divided by  $ \sqrt{N} $, with  $ N = 2{,}000 $ windows at 8K or  $ N = 255 $ at 64K. For visual clarity, loss plots show only the first seed of each setting and use a logarithmic y-axis unless otherwise noted; tabulated metrics summarize all reported seeds.

Quantities in Figure 3. Panels (a, b) probe layer 23 on 8,192-token windows. For all three runs, we obtain activations and output gradients by rerunning each checkpoint entirely in BF16, including attention and FFN layers. This does not exactly replay training, which used FP8 FFNs in every run. (a) Let  $ P_8 $ be the softmax probabilities from logits computed with FP8 Q, K operands, before probability quantization, and  $ P_t $ the BF16/FP32 reference probabilities. Attention weight is the post-update probability $P'_i=\mathrm{softmax}(S_i-\eta_i dS_i)$. Both FP8 updates start from  $ S_i = \log P_{8,i} $, while the reference starts from  $ \log P_{t,i} $, over the causal row. The matched gradient is $dS_{8,i}=P_{8,i}\odot(dP_{8,i}-\delta_i^{\mathrm{matched}})$, where  $ dP_8 $ uses FP8 dO, V operands and  $ \delta_i^{\text{matched}} = \sum_j P_{8,ij} dP_{8,ij} $. Stale delta adds  $ \varepsilon_i P_{8,i} $, with  $ \varepsilon_i = \delta_i^{\text{matched}} - \delta_i^{\text{stale}} $; only this FP8 pair isolates the backward correction. The reference gradient  $ dS_t $ uses unquantized operands, and all three updates share  $ \eta_i = 1 / \max_j |dS_{t,ij}| $. Let  $ T_i $ index the eight largest entries of the pre-update  $ P_{t,i} $ for row selection. The plot shows the four keys with the largest post-update BF16/FP32 probabilities; Key rank orders them by those probabilities. Entropy annotations describe the full post-update row in nats. Rows are selected from window 100 of the step-6,000 Delta-Matching checkpoint, requiring  $ i \geq 1024 $, reference entropy between 1 and 3 nats, and  $ F_i = \|P_{8,i} - P_{t,i}\|_2 / \|P_{t,i}\|_2 \leq 0.05 $. Within each residual sign, rows are ranked by $|\varepsilon_i|\,\|P_{8,i}[T_i]\|_2/\|(dS_{8,i}-dS_{t,i})[T_i]\|_2$. The left row (head 5, row 5780) ranks first among negative

residuals; the right (head 5, row 1185) ranks fourth among positive residuals and first within head 5. Their ranking ratios are 32.2 and 12.7, and forward differences are 1.8% and 0.5%. Delta-Matching's plotted weights differ from BF16/FP32 by at most 0.016 per key.

(b) Each dot is a channel, colored by run, with channels 7, 23, 8, and 24 enlarged. The attention-weighted channel contribution is  $ L_{ic} = Q_{ic} \sum_j P_{8,ij} K_{jc}/\sqrt{d} $, using unquantized post-RoPE  $ Q, K $ and  $ d = 128 $. It measures a post-RoPE channel contribution, not a derivative with respect to the pre-RoPE gain. For each of 192 window/head samples (windows 100–111, each with 16 heads),  $ \Delta_{rc} $ is the mean  $ L_{ic} $ over rows with  $ \varepsilon_i < 0 $ minus its mean over rows with  $ \varepsilon_i > 0 $. Sharpened-row preference is $\bar{\Delta}_c/(s_c/\sqrt{192})$, where $\bar{\Delta}_c$ and $s_c$ are the mean and sample standard deviation of these 192 differences. This is a descriptive one-sample t-statistic, not a mean/SD effect size. The SE ignores dependence among heads sharing a window, so the statistic does not provide calibrated statistical significance. For BF16/FP32 and Delta-Matching, the probe computes the hypothetical stale-FP8 residual on each model's own layer-23 activations and output gradients; neither run applies this residual during training. For the stale run, the probe estimates the residual its kernel applies. Push consistency is  $ -m/\sqrt{v} $, where  $ m, v $ are each run's actual step-6,000 Adam first and second gradient moments for the key gain; positive values indicate upward adaptive-update pressure. The axes show a descriptive association, not an isolated estimate of the residual's contribution to gain updates.

(c) Gain is the learned key RMSNorm weight  $ g_{k,c} $ applied before RoPE, shared across heads and initialized to 1. For token j and channel c, RMSNorm computes

 $$ \widetilde{k}_{j,c}=g_{k,c}\frac{k_{j,c}}{\sqrt{\frac{1}{d}\sum_{r=1}^{d}k_{j,r}^{2}+\epsilon_{\mathrm{norm}}}}, $$ 

where  $ \epsilon_{norm} $ is the numerical stabilizer. Figure 3(c) records the learned parameter  $ g_{k,c} $ directly, not a separately computed statistic. Thick lines show  $ g_{k,7} $ and thin lines the other 127 channels, recorded every 25 steps with the same initialization seed, data order, and learning-rate schedule. The BF16/FP32 trace records FP32 parameters just after the update, one update later than the FP8 runs' logging of BF16 forward copies. The traces therefore have a one-step timing offset and small storage-rounding differences. Around step 6,000,  $ g_{k,7} $ reaches 5.4 with stale delta versus 1.2 with Delta-Matching.

### B.5 EVALUATION SUITE

Common Settings. We specify task variants, prompts, and metrics for reproducibility (Biderman et al., 2026). All downstream tasks use their full evaluation split. Prompts have no added BOS token or chat template. CS9, MMLU, and extraction are zero-shot; TriviaQA uses five demonstrations. Generation is greedy, while CS9 and MMLU use likelihood scoring.

Validation Cross-Entropy. At 8K, we score the first 2,000 contiguous windows of our shuffled Nemotron-CC validation stream. Each window contains 8,193 token IDs and yields 8,192 next-token predictions, for 16,384,000 predictions in total. Adjacent windows share one boundary token but no predicted positions. Within each window, causal attention crosses document boundaries without resetting positions or recurrent state. The BF16 forward pass produces logits that are cast to FP32 for token cross-entropy and batch sums; running totals use FP64. For N validation windows of  $ L + 1 $ token IDs, we report

 $$ \mathrm{CE_{val}}(\theta)=-\frac{1}{NL}\sum_{w=1}^{N}\sum_{t=1}^{L}\log p_{\theta}\Big(x_{t+1}^{(w)}\mid x_{1:t}^{(w)}\Big), $$ 

where  $ x_{t}^{(w)} $ is token t of window w and  $ p_{\theta} $ is the evaluated model's next-token distribution. Natural logarithms give mean negative log-likelihood over NL predicted tokens in nats per token. All methods use identical windows. The 64K protocol instead uses held-out ProLong data (Gao et al., 2025). Its 256 packed chunks of 65,536 tokens yield 255 prediction windows because each requires 65,537 token IDs, giving 16,711,680 predictions. Context-extended models are also evaluated on the same 8K Nemotron windows.

Extraction Recall. We use the Based extraction suite (Arora et al., 2024), comprising SWDE (Lockard et al., 2019), FDA (Arora et al., 2023), and SQuAD completion (Rajpurkar et al., 2018). The datasets are hazyresearch/based-swde-v2, hazyresearch/based-fda, and hazyresearch/based-squad, with 1,111, 1,102, and 2,984 validation examples, respectively. We use harness task version 0, which does not strip prompt or target whitespace. Generation budgets are 48, 48, and 256 tokens; SWDE and FDA stop at a newline, whereas SQuAD completion stops at a blank line. EOS also terminates generation. The 7,936-token input limit does not truncate any prompt. Each example scores one if its single supplied gold value occurs anywhere in the continuation as a case-insensitive literal substring, with no other normalization. This is neither SQuAD exact match nor token F1. The aggregate is the unweighted mean of the three task scores.

RULER. We regenerate the 13 RULER tasks (Hsieh et al., 2024) with the Llama-2 tokenizer and a fixed generation seed, using 500 examples per task and length. Five essay-haystack retrieval tasks use Project Gutenberg novels instead of Paul Graham essays, and the 4K q_a_2 task uses a patched generator. Our scores are therefore not directly comparable to published RULER results. The base protocol evaluates lengths 4,096 and 8,192; context-extension evaluation also includes 16,384,32,768, and 65,536. Nominal lengths include the generation budget, and prompts are not truncated. Generation budgets are 128 tokens for retrieval, 30 for variable tracking, 120 for common-word extraction, 50 for frequent-word extraction, and 32 for QA. Configured newline stops do not trigger with this tokenizer; generation ends at the token budget or a runtime EOS token (IDs 2 or 11). The official scorer measures the fraction of required references found as case-insensitive substrings for retrieval, variable tracking, and word extraction; QA scores one if any accepted reference is found. For each length, we average the 13 task scores, each rounded to two decimals. Empty predictions score zero, while missing predictions abort evaluation. Per-task results appear in Appendix C.10.

MMLU. We evaluate all 14,042 test questions from cais/mmlu using the zero-shot default harness task (Hendrycks et al., 2021). The model selects among answer labels A–D by conditional likelihood. The reported acc is weighted by each subject's question count, not an unweighted mean of the 57 subject scores. No prompt reaches the 4,096-token input limit.

Commonsense Individual Benchmark Accuracy. We evaluate nine individual commonsense benchmarks in the zero-shot setting and report their unweighted mean as CS9. We use character-length-normalized multiple-choice accuracy (acc_norm) for HellaSwag (Zellers et al., 2019), PIQA (Bisk et al., 2019), ARC-Easy and ARC-Challenge (Clark et al., 2018), SciQ (Welbl et al., 2017), and OpenBookQA (Mihaylov et al., 2018). LAMBADA (Paperno et al., 2016), WinoGrande (Sakaguchi et al., 2021), and COPA (Roemmele et al., 2011) use acc. For lambda_openai, accuracy requires every token of the target last word to be a greedy prediction; it is not multiple choice. SciQ includes the support passage, OpenBookQA uses only the question and choices, and COPA uses the SuperGLUE release (Wang et al., 2019). We use the full test splits for LAMBADA, ARC-Easy, ARC-Challenge, SciQ, and OpenBookQA, and full validation splits for HellaSwag, PIQA, WinoGrande, and COPA. No prompt reaches the 4,096-token input limit. Individual commonsense benchmark accuracies appear in Appendix C.9.

TriviaQA. We report five-shot, closed-book exact match on all 17,944 validation questions from mandarjoshi/trivia_qa, configuration rc.nocontext (Joshi et al., 2017). For each question, the harness samples five training examples with a fixed few-shot seed, using the first answer alias in each demonstration. Greedy generation produces at most 32 tokens and stops at a newline, period, comma, or EOS. No prompt reaches the 4,064-token input limit. The remove_whitespace filter strips surrounding whitespace. Exact match then ignores case and ASCII punctuation and accepts any supplied answer alias, but does not remove articles. This differs from the original TriviaQA normalization; we do not report F1.

### B.6 FP8 ATTENTION KERNEL NUMERICS

We summarize the numerical choices in our causal FP8 attention kernels for head dimensions 128 and 256. These are the implementations used for the kernel diagnostics and throughput measurements, not a specification of every earlier ablation kernel or vendor baseline. The FA3-style probability encoding is discussed separately in Appendix C.4.3.

### B.6.1 OPERANDS, SCALING, AND ACCUMULATION

Let $D$ be the head dimension and $\tau = D^{-1/2}$. The inputs $q, k, v, dO$ are BF16, with $q, k$ taken after QK normalization and RoPE where used. Before quantization, we multiply $q$ by $\tau$ in FP32 and subtract the FP32 mean key over sequence positions from $k$, separately for each channel and KV head. The fused RoPE producer rounds rotated channels to BF16 before applying $\tau$. Thus the dequantized query operand $\tilde{Q} = s_{Q}Q_{8} \approx \tau q$ already includes the attention scale. Native GQA shares key-value operands without repeating them.

For an input block X, E4M3 codes and their FP32 scale are

 $$ s_{X}=\mathrm{f l}_{32}\bigg(\frac{\max(\max|X|,10^{-30})}{448}\bigg),\qquad X_{8}=\mathcal{C}_{8}(X/s_{X}), $$ 

where $C_{8}$ rounds to nearest-even and saturates at $\pm448$. Here $fl_{32}$ denotes FP32 rounding, and decoded values are $s_{X}X_{8}$. Input producers use IEEE division for $X/s_{X}$. The $dO$ scale uses multiplication by $fl_{32}(1/448)$ in place of division. Input blocks span all channels and are separate for each sequence and head. Transposed layouts reuse the same codes and scales.

Table 9 summarizes block sizes and accumulation windows. Matrix products use FP8 codes with FP32 accumulator registers, with block scales applied to their results. The registers do not imply full FP32 internal accumulation of FP8 products. Long products therefore periodically promote partial results into a separate FP32 accumulator. Score and dP products contract over the head dimension; elementwise arithmetic and approximate base-two exponentials use FP32 fast math. The following arithmetic rules apply at both head dimensions, with the geometry differences listed in the table.

<div style="text-align: center;"><div style="text-align: center;">Table 9: Quantization blocks and accumulation windows of our FP8 attention kernels. Input blocks span all channels. Score-gradient tiles are query rows by keys.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Setting</td><td style='text-align: center; word-wrap: break-word;'>D = 128</td><td style='text-align: center; word-wrap: break-word;'>D = 256</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Q, dO quantization blocks</td><td style='text-align: center; word-wrap: break-word;'>128 query rows</td><td style='text-align: center; word-wrap: break-word;'>64 query rows</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>K, V quantization blocks</td><td style='text-align: center; word-wrap: break-word;'>64 keys</td><td style='text-align: center; word-wrap: break-word;'>32 keys</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Forward probability groups</td><td style='text-align: center; word-wrap: break-word;'>64 keys</td><td style='text-align: center; word-wrap: break-word;'>32 keys</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>dS quantization tiles</td><td style='text-align: center; word-wrap: break-word;'>$ 64 \times 128 $</td><td style='text-align: center; word-wrap: break-word;'>$ 64 \times 64 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Forward PV promotion window</td><td style='text-align: center; word-wrap: break-word;'>256 keys</td><td style='text-align: center; word-wrap: break-word;'>128 keys</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>dV promotion window</td><td style='text-align: center; word-wrap: break-word;'>512 query rows</td><td style='text-align: center; word-wrap: break-word;'>512 query rows</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>dK promotion window</td><td style='text-align: center; word-wrap: break-word;'>64 query rows</td><td style='text-align: center; word-wrap: break-word;'>64 query rows</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>dQ promotion window</td><td style='text-align: center; word-wrap: break-word;'>512 keys</td><td style='text-align: center; word-wrap: break-word;'>512 keys</td></tr></table>

### B.6.2 FORWARD PROBABILITY ENCODING

The forward pass visits key tiles from the causal diagonal toward key zero. It initializes a running row maximum  $ m = -\infty $, normalizer  $ \ell = 0 $, and FP32 output accumulator  $ O_{acc} = 0 $. Let TC denote a Tensor Core code product with FP32 accumulator registers. Scores are  $ S_{ij} = \mathrm{TC}(Q_{8,i}, K_{8,j}) $  $ f_{32}(s_Q s_K(j)) $, with future keys masked. Each tile updates  $ m_{new} = \max(m, \max_j S_{ij}) $, computes  $ \alpha = \exp(m - m_{new}) $, and replaces m by  $ m_{new} $. For each query row and key group g, it encodes the exponentials as

 $$ \begin{align*}\nu_{g}&=\max\left(\max_{j\in g}S_{j},~m-12\ln2\right),\quad w_{g}=\frac{\exp(\nu_{g}-m)s_{V}(g)}{448},\\C_{P,j}^{\mathrm{fwd}}&=\mathcal{C}_{8}(448\exp(S_{j}-\nu_{g})).\end{align*} $$ 

The group maximum maps to 448 unless the floor at $m-12$ ln 2 is active. Within a tile, initialize $T = C_{P,g_0}^{\text{fwd}} V_{8,g_0}$ and update $T \leftarrow T$ clip$(w_{g-1}/w_g, 10^{-30}, 10^{30}) + C_{P,g}^{\text{fwd}} V_{8,g}$ for each remaining group. Rescaling uses FP32, while code products accumulate through the Tensor Core. Promote once per tile using $O_{\text{acc}} \leftarrow \alpha O_{\text{acc}} + T w_{\text{last}}$. Crucially, $\ell \leftarrow \alpha \ell + \sum_j \exp(S_{ij} - m)$ uses exponentials before the FP8 cast. The normalized output $O = O_{\text{acc}}/\ell$ is stored in BF16, while LSE $m + \ln \ell$ is stored in FP32. This output-storage rounding is excluded from the ideal operand-error decomposition in Section 3.2.

### B.6.3 BACKWARD CORRECTION AND GRADIENT COMPUTATION

The backward pass reuses the input codes and scales and recomputes scores and  $ \hat{d}P $ from FP8 operands. Its scaled FP32 probabilities are

 $$ \begin{array}{r}{\Pi_{i j}=2^{\operatorname*{m i n}(\mathrm{T C}(Q_{8,i},K_{8,j})\mathrm{f l}_{32}(s_{Q}s_{K}\log_{2}e)-\mathrm{f l}_{32}(\mathrm{L S E}_{i}\log_{2}e)+8,12)}.}\end{array} $$ 

Ideally, with the exponent clamp inactive,  $ \Pi = 256 \exp(S - LSE) $; probabilities for future keys are zero. These reconstructed probabilities are not explicitly renormalized. They are used before FP8 casting to form both the correction and  $ dS $.

Matched correction.  $ \Delta t = \Delta t_c - \Delta t_c $

Score-gradient quantization. The next pass computes  $ dK $,  $ dV $ and stores quantized  $ dS $ for the final  $ dQ $ pass. Each key block visits 64-query-row blocks in ascending order from the causal diagonal to the sequence end. Its pre-cast intermediate is

 $$ U_{i j}=\Pi_{i j}\left[A_{i j}\operatorname{f l}_{32}(s_{d O}s_{V}s_{K}(j))-\operatorname{f l}_{32}(\delta_{i}s_{K}(j))\right]. $$ 

Ideally,  $ U_{ij} = 256s_K(j)P_{ij}(dP_{ij} - \delta_i) $. We cast each tile using one scale  $ \psi $,

 $$ C_{S,i j}=\mathcal{C}_{8}(U_{i j}\operatorname{f l}_{32}(1/\psi)),\qquad d S_{i j}^{\prime}=\frac{\psi C_{S,i j}}{256s_{K}(j)}. $$ 

The base scale is $\mathrm{fl}_{32}(\max|U|\mathrm{fl}_{32}(1/448))$. It is floored at $10^{-30}$ and, for nonempty tiles, at $g_{\max}256\,10^{-8}/s_Q$, where $g_{\max}$ is the largest preceding $dK$ tile weight $\psi2^{-8}s_Q$ for that key block, initialized to zero. Tiles whose base scale is below $10^{-30}$ store $\psi=0$ and zero codes. For $dK$, compute each $C_S^\top Q_8$ tile in a fresh Tensor Core accumulator, promote with weight $\psi2^{-8}s_Q$, update $g_{\max}$, and finally multiply the summed gradient by $\mathrm{fl}_{32}(1/s_K)$ per key-scale group.

For $dV$, the operand $C_P^{\mathrm{bwd}} = C_8(\Pi)$ has fixed decoding factor $2^{-8}$. Accumulate $(C_P^{\mathrm{bwd}})^\top dO_8$ in a Tensor Core accumulator $W$ with basis $f = 2^{-8}s_{dO}$. Initialize $W = 0$ and $f_{\mathrm{prev}} = 1$. Before each query block, rescale $W$ by \textit{clip}(f_{\mathrm{prev}}/f, 10^{-8}, 10^8)$ and update $f_{\mathrm{prev}} = f$ before adding the code product. Promote $Wf$ into the FP32 result at globally aligned 512-query-row boundaries and the final block, then reset $W$.

Query gradients and storage. The final pass owns 64 query rows and visits key tiles in ascending order up to the causal diagonal, using stored $C_S$ and $\psi$. Initialize the accumulators, window basis $\psi_w$, and running maximum $\psi_{\max}$ to zero. Skip tiles with $\psi = 0$ or $\psi < 10^{-8} \psi_{\max}$. For accepted tiles, rescale the current Tensor Core accumulator by clip($\psi_w/\psi, 10^{-8}, 10^8$), then add $C_S K_8$ and set $\psi_w = \psi$ and $\psi_{\max} = \max(\psi_{\max}, \psi)$. The first accepted tile initializes the accumulator directly. At globally aligned 512-key boundaries and the final tile, promote the accumulator times $\psi_w$ into FP32 $dQ$ if any tile was accepted. Reset the window accumulator and $\psi_w$, retaining $\psi_{\max}$. Finally scale $dQ$ by $\beta_{32}(\tau/256)$. Both stale and matched modes share these casts and gradient passes. The implementation stores FP8 score-gradient tiles between passes, so it does not eliminate quadratic intermediate storage. All three gradients are returned in BF16. For GQA, per-query-head $dK$, $dV$ are summed within each KV-head group in FP32 and rounded to BF16.

Gradient treatment and correction variants. Quantizers and key centering use straight-through gradients. The returned dQ, dK correspond to rotated queries and uncentered rotated keys; RoPE is differentiated afterward where used. In particular, the backward pass does not subtract the position-wise mean of dK as differentiation through key centering would require. Centering preserves softmax before quantization in exact arithmetic, but can change the quantized forward. Consistent dO replaces raw dO in the saved-output correction with its dequantized FP8 operand. The protected-dP variant retains stale delta and computes only dP from BF16 operands with FP32 accumulation, leaving only the  $ s_K $ scale fold in equation 21; other attention products retain their FP8 paths.

Delta-Matching enforces the pre-cast invariant for normalized probabilities in exact arithmetic. Approximate probability reconstruction, finite-precision accumulation, and the subsequent $dS$ cast remain distinct numerical effects. BF16 output-storage rounding additionally affects saved-output corrections, but not the matched correction, which does not consume $O$. Appendix C.1 measures the resulting pre- and post-cast residuals.

### C ADDITIONAL RESULTS

We measure kernel-level row-sum residuals and attention throughput, then extend the main experiments with FP8 linear layers, alternative state-delta mitigations, and studies of training dynamics across model architectures, parameter scales, tokens per optimizer step, and optimizer choices. We also report general capabilities after context extension and provide individual commonsense benchmark accuracies and per-task RULER results.

### C.1 ROW-SUM RESIDUALS BEFORE AND AFTER FP8 QUANTIZATION

Setup. We probe the final BF16/FP32 and Delta-Matching checkpoints of the 1.67B GDN/GQA model after 28,610 optimizer steps, using one shared initialization and the training configurations in Appendix B.2. The model has 16 query heads, four KV heads, and head dimension 128, with RoPE applied to 32 channels. We randomly sample 32 training windows of 8,192 tokens and capture post-RoPE Q, K, V, and dO at all six attention layers, indexed 3, 7, 11, 15, 19, and 23. Each checkpoint is rerun in BF16 to obtain these activations and gradients; the probe is not a replay of its FP8 training trajectory. Our FP8 kernel then performs input quantization and the forward and backward passes. The three corrections use identical inputs, with keys and values expanded to all 16 query heads; KV-head diagnostics sum each group's four contributions.

Measurement and common row set. The instrumented gradient pass records per-row sums of FP32  $ dS $ and  $ |dS| $, together with the FP8 codes and scales consumed by  $ dQ $ and  $ dK $. We decode the cast values as  $ dS'_i = C_{S,ij} \psi / (2^8 s_K(j)) $ (Appendix B.6.3). After excluding query positions  $ i < 64 $, we retain rows whose pre-cast denominator  $ \ell_i = \sum_j |dS_{ij}| $ is nonzero under all three corrections. This common set covers about 99.8% of candidate rows overall for either checkpoint. Writing  $ \ell'_i = \sum_j |dS'_{ij}| $, we measure

 $$ r_{i}^{\mathrm{p r e}}=\frac{\left|\sum_{j}d S_{i j}\right|}{\ell_{i}},\qquad r_{i}^{\mathrm{p o s t}}=\frac{\left|\sum_{j}d S_{i j}^{\prime}\right|}{\ell_{i}},\qquad r_{i}^{\mathrm{p o s t,o w n}}=\frac{\left|\sum_{j}d S_{i j}^{\prime}\right|}{\ell_{i}^{\prime}}. $$ 

Our primary post-cast statistic fixes each correction's own denominator across the cast, not across corrections. It retains rows whose cast gradient vanishes, assigning  $ r_i^{\text{post}} = 0 $. Only the own-denominator statistic excludes such rows.

We take row medians within each window and layer, averaging layers 3–19 within each window. Table 10 reports the mean  $ \pm $ one SE over 32 windows, not over seeds or individual rows. For across-layer ratios, we first average all six layer summaries within each window, then take the geometric mean of paired window-level ratios. The fixed- and own-denominator summaries agree within about 1.1% in every reported cell.

Correction-pass consistency. Delta-Matching forms its correction in a separate pass. We rerun the gradient pass with corrections zero and one. Writing its pre-cast row sum as  $ R_i(c) $, we infer  $ S_i^{PdP} = R_i(0) $ and  $ S_i^P = R_i(0) - R_i(1) $, giving  $ \delta_i^* = S_i^{PdP} / S_i^P $ under affine arithmetic. We separately measure the normalized discrepancy where its denominator is nonzero,

 $$ e_{i}=\frac{|\delta_{i}-\delta_{i}^{*}||S_{i}^{P}|}{\sum_{j}|d S_{i j}|}. $$ 

Delta-Matching’s window-averaged median discrepancy is  $ 1.4 \times 10^{-7} - 6.9 \times 10^{-7} $, with median inferred probability-normalization errors around  $ 3 \times 10^{-7} $. This checks scalar centering at FP32-level numerical error, not elementwise or bitwise agreement of the two passes’ probabilities and dP.

<div style="text-align: center;"><div style="text-align: center;">Table 10: Normalized score-gradient row-sum residuals on the common row set. The post-cast columns use the pre-cast denominator. Values are mean  $ \pm $ one SE over 32 windows of per-layer row medians, with layers 3–19 averaged within each window. Checkpoint headings identify the activation source, not the probe correction. All values are dimensionless fractions.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Correction</td><td colspan="2">Before FP8 cast</td><td colspan="2">After FP8 cast</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Layers 3–19</td><td style='text-align: center; word-wrap: break-word;'>Layer 23</td><td style='text-align: center; word-wrap: break-word;'>Layers 3–19</td><td style='text-align: center; word-wrap: break-word;'>Layer 23</td></tr><tr><td colspan="5">BF16/FP32 checkpoint activations</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Stale delta</td><td style='text-align: center; word-wrap: break-word;'>$ (1.1045 \pm 0.0075)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (4.660 \pm 0.057)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (1.1705 \pm 0.0085)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (4.679 \pm 0.056)10^{-2} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Consistent dO</td><td style='text-align: center; word-wrap: break-word;'>$ (2.466 \pm 0.031)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (6.103 \pm 0.047)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.898 \pm 0.052)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (8.62 \pm 0.11)10^{-3} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ (1.425 \pm 0.010)10^{-7} $</td><td style='text-align: center; word-wrap: break-word;'>$ (7.102 \pm 0.049)10^{-7} $</td><td style='text-align: center; word-wrap: break-word;'>$ (2.700 \pm 0.041)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.394 \pm 0.058)10^{-3} $</td></tr><tr><td colspan="5">Delta-Matching checkpoint activations</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Stale delta</td><td style='text-align: center; word-wrap: break-word;'>$ (1.0818 \pm 0.0083)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.212 \pm 0.046)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (1.1507 \pm 0.0091)10^{-2} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.249 \pm 0.046)10^{-2} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Consistent dO</td><td style='text-align: center; word-wrap: break-word;'>$ (2.408 \pm 0.033)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (4.346 \pm 0.056)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.883 \pm 0.054)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (6.72 \pm 0.11)10^{-3} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ (1.466 \pm 0.013)10^{-7} $</td><td style='text-align: center; word-wrap: break-word;'>$ (4.401 \pm 0.069)10^{-7} $</td><td style='text-align: center; word-wrap: break-word;'>$ (2.740 \pm 0.042)10^{-3} $</td><td style='text-align: center; word-wrap: break-word;'>$ (3.348 \pm 0.059)10^{-3} $</td></tr></table>

Residuals after quantization. Delta-Matching’s pre-cast residuals are consistent with FP32 rounding, but the FP8 cast raises the reported medians to  $ 2.7 \times 10^{-3} - 3.4 \times 10^{-3} $. On BF16/FP32 and Delta-Matching checkpoint activations, respectively, stale delta remains  $ 6.25 \times $ and  $ 5.29 \times $ larger across layers (log-ratio SE 0.011 in both cases), and  $ 13.82 \times $ and  $ 9.72 \times $ larger in layer 23. Consistent dO remains  $ 1.67 \times $ and  $ 1.53 \times $ larger across layers, with log-ratio SEs 0.004 and 0.003.

Key-gradient common mode. After summing each GQA group's four query-head contributions, we measure

 $$ c_{K}=\frac{\left\|\sum_{j}d K_{j}\right\|_{2}}{\left(\sum_{j}\|d K_{j}\|_{2}^{2}\right)^{1/2}}. $$ 

The sums include all 8,192 keys, and the gradients include all query rows, including those excluded from row statistics. For KV group g, exact arithmetic before inverse RoPE gives

 $$ \sum_{j}d K_{g,j}=\sum_{h\in g}\sum_{i}\bar{Q}_{h,i}\sum_{j}d S_{h,i j}^{\prime}, $$ 

where  $ \bar{Q} = s_Q Q_8 $ includes the attention scale (Appendix B.6.1). Measured kernel outputs also include matmul and storage rounding. We take the median over four KV heads before aggregating layers and windows. Stale delta's measured common mode is  $ 4.33\times $ and  $ 4.26\times $ larger than Delta-Matching across layers in the two checkpoint states, and  $ 7.21\times $ and  $ 7.14\times $ larger in layer 23. After inverse RoPE, the 96 unrotated content channels retain this ordering, with across-layer ratios of  $ 4.43\times $ and  $ 4.20\times $. The 32 rotary channels instead give  $ c_K \approx 0.34-0.43 $ under every correction. Position-dependent inverse rotations remove their cancellation guarantee, so nonzero common mode there alone does not indicate stale-delta error.

Signed casting offset. We isolate the cast's signed contribution using

 $$ \kappa_{i}=\frac{\sum_{j}d S_{i j}^{\prime}-\sum_{j}d S_{i j}}{\ell_{i}}. $$ 

This statistic includes the entire common row set, even when the cast gradient vanishes. We average over rows within each window, then report the mean and SE across windows. In layers 3–19, the absolute mean increment is at most  $ 8.0 \times 10^{-6} $ across corrections and checkpoints. In layer 23 of the Delta-Matching checkpoint, it is  $ (1.08 \pm 0.14) \times 10^{-3} $ for the matched correction and  $ (3.96 \pm 0.34) \times 10^{-3} $ for stale delta. Thus the cast error is neither necessarily unbiased nor identical across corrections. These signed row-sum offsets do not directly measure bias in parameter gradients or its training impact.

Takeaway. Delta-Matching reduces pre-cast row-sum residuals to FP32-level numerical error and retains lower residuals and KV-head common modes after FP8 quantization. The cast still introduces finite residuals and a checkpoint-dependent signed offset, so invariant preservation does not

imply an unbiased quantized gradient. These measurements cover two final checkpoints from one initialization and one head-dimension-128 kernel, not residual trajectories throughout training.

### C.2 ATTENTION KERNEL THROUGHPUT

Setup. We benchmark our FP8 attention implementation against FA3 BF16, cuDNN BF16, and cuDNN FP8 through Transformer Engine on one H100 SXM 80GB GPU in an otherwise idle eight-GPU node. Each call uses two 8,192-token sequences with causal attention and native GQA, without repeating key-value heads. Table 11 covers three attention shapes used by the 1.67B GDN/GQA base model, its head-dimension-256 variant, and the 2.58B pure-GQA model. The cuDNN BF16 baseline uses PyTorch scaled-dot-product attention forced to the cuDNN backend; the FP8 baseline uses Transformer Engine's delayed-scaling DotProductAttention.

Timing and accounting. Inputs are random normal tensors. We run five interleaved rounds, warming GPU clocks with three seconds of matrix products before timing each benchmark. Each round uses the median of 20 CUDA-event measurements after five warm-up calls. Forward timing enables gradients and saves softmax statistics; backward time is the forward-plus-backward time minus the training-forward time. Our FP8 kernel timings exclude input-quantizer time because quantization can be fused into adjacent operations; this benchmark uses prequantized inputs. Timings also exclude autograd-wrapper overhead but include Delta-Matching's separate row-correction pass. The BF16 baselines include autograd overhead, and cuDNN/TE FP8 also includes input casting, so these measurements are not like-for-like training-step comparisons. For batch size $B$, query-head count $H_q$, sequence length $N$, and head dimension $d$, nominal causal forward work is $2BH_qN^2d$ FLOPs and backward work is $5BH_qN^2d$ FLOPs. All methods receive the same FLOP count; the correction pass adds time but no credited work. We report mean throughput $\pm$ one SE across the five rounds.

<div style="text-align: center;"><div style="text-align: center;">Table 11: Attention kernel throughput. Values are TFLOP/s, reported as mean  $ \pm $ SE over five timing rounds. Parentheses give ratios to FA3 BF16 in the same column and shape. cuDNN/TE FP8 includes input casting and is unsupported at head dimension 256 in the measured training configuration.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Kernel</td><td style='text-align: center; word-wrap: break-word;'>Forward</td><td style='text-align: center; word-wrap: break-word;'>Backward</td><td style='text-align: center; word-wrap: break-word;'>Forward + backward</td></tr><tr><td colspan="4">Head dimension 128, 16 query heads, 4 key-value heads</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FA3 BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 386.9 \pm 2.9 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 230.6 \pm 0.5 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 260.7 \pm 0.6 (1.00\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 601.6 \pm 0.7 (1.55\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 472.9 \pm 6.5 (2.05\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 503.6 \pm 5.2 (1.93\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 525.4 \pm 1.4 (1.36\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 423.9 \pm 1.2 (1.84\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 448.7 \pm 1.1 (1.72\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, stale delta</td><td style='text-align: center; word-wrap: break-word;'>$ 661.0 \pm 1.7 (1.71\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 537.5 \pm 1.7 (2.33\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 567.8 \pm 1.2 (2.18\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ 661.0 \pm 1.7 (1.71\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 421.5 \pm 1.0 (1.83\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 470.2 \pm 0.8 (1.80\times) $</td></tr><tr><td colspan="4">Head dimension 256, 8 query heads, 2 key-value heads</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FA3 BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 703.6 \pm 5.5 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 391.6 \pm 5.1 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 448.3 \pm 4.7 (1.00\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 613.9 \pm 1.6 (0.87\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 372.3 \pm 5.6 (0.95\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 419.4 \pm 5.1 (0.94\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td colspan="3">Not supported</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, stale delta</td><td style='text-align: center; word-wrap: break-word;'>$ 696.6 \pm 1.2 (0.99\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 518.2 \pm 1.3 (1.32\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 559.1 \pm 0.9 (1.25\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ 696.6 \pm 1.2 (0.99\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 426.4 \pm 1.0 (1.09\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 479.5 \pm 0.8 (1.07\times) $</td></tr><tr><td colspan="4">Head dimension 256, 16 query heads, 4 key-value heads</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FA3 BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 643.5 \pm 11.1 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 419.5 \pm 2.7 (1.00\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 465.7 \pm 1.4 (1.00\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN BF16</td><td style='text-align: center; word-wrap: break-word;'>$ 658.9 \pm 0.5 (1.02\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 354.4 \pm 1.4 (0.84\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 408.3 \pm 1.3 (0.88\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td colspan="3">Not supported</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, stale delta</td><td style='text-align: center; word-wrap: break-word;'>$ 686.0 \pm 2.2 (1.07\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 516.9 \pm 2.5 (1.23\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 556.1 \pm 2.0 (1.19\times) $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ours, Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ 686.0 \pm 2.2 (1.07\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 426.0 \pm 1.1 (1.02\times) $</td><td style='text-align: center; word-wrap: break-word;'>$ 477.7 \pm 1.0 (1.03\times) $</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Takeaway. At head dimension 128, Delta-Matching reaches  $ 1.05\times $ the forward-plus-backward throughput of cuDNN/TE FP8. At head dimension 256, it reaches  $ 1.07\times $ and  $ 1.03\times $ FA3 BF16 throughput with 8 and 16 query heads, respectively. The corresponding stale-delta kernels reach  $ 1.27\times $,  $ 1.25\times $, and  $ 1.19\times $ these baselines. Delta-Matching's correction pass adds roughly 21–28% to stale-delta backward time.</div> </div>


### C.3 DELTA-MATCHING WITH FP8 LINEAR LAYERS

These runs use 8 query heads and 2 key-value heads of dimension 256, whereas Section 4.2 uses 16 query heads and 4 key-value heads of dimension 128 at the same total query width. Dimension 128 supports the evaluated cuDNN FP8 configuration; the vendor kernel is not evaluated here. Absolute results are not directly comparable across these head dimensions. Individual commonsense benchmark accuracies are reported in Table 28.

Using the precision scopes in Table 7, the BF16 baseline is P0 and reuses the Head Dim 256 reference; MP with FP8 FFNs is P1, stale and matched FP8 attention with FP8 FFNs are P3, and Delta-Matching with FP8 FFNs and projections is P4.

<div style="text-align: center;"><div style="text-align: center;">Table 12: Delta-Matching composes with FP8 linear layers. Mean  $ \pm $ standard error over two initialization seeds. Extraction scores are fractions; other downstream scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>Validation CE  $ \downarrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-4K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>Extraction  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>MMLU  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4135  $ \pm $ 0.0003</td><td style='text-align: center; word-wrap: break-word;'>62.94  $ \pm $ 1.56</td><td style='text-align: center; word-wrap: break-word;'>52.84  $ \pm $ 2.14</td><td style='text-align: center; word-wrap: break-word;'>0.6625  $ \pm $ 0.0240</td><td style='text-align: center; word-wrap: break-word;'>16.41  $ \pm $ 0.21</td><td style='text-align: center; word-wrap: break-word;'>35.97  $ \pm $ 0.22</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP + FP8 FFN</td><td style='text-align: center; word-wrap: break-word;'>1.4156  $ \pm $ 0.0008</td><td style='text-align: center; word-wrap: break-word;'>58.22  $ \pm $ 1.64</td><td style='text-align: center; word-wrap: break-word;'>49.21  $ \pm $ 1.95</td><td style='text-align: center; word-wrap: break-word;'>0.6751  $ \pm $ 0.0024</td><td style='text-align: center; word-wrap: break-word;'>16.01  $ \pm $ 0.21</td><td style='text-align: center; word-wrap: break-word;'>33.90  $ \pm $ 0.11</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP8 Attn (Stale Delta) + FP8 FFN</td><td style='text-align: center; word-wrap: break-word;'>2.0429  $ \pm $ 0.0166</td><td style='text-align: center; word-wrap: break-word;'>18.85  $ \pm $ 5.67</td><td style='text-align: center; word-wrap: break-word;'>14.09  $ \pm $ 5.86</td><td style='text-align: center; word-wrap: break-word;'>0.3401  $ \pm $ 0.0402</td><td style='text-align: center; word-wrap: break-word;'>1.54  $ \pm $ 0.15</td><td style='text-align: center; word-wrap: break-word;'>26.43  $ \pm $ 0.41</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FP8 FFN</td><td style='text-align: center; word-wrap: break-word;'>1.4150  $ \pm $ 0.0001</td><td style='text-align: center; word-wrap: break-word;'>64.11  $ \pm $ 3.22</td><td style='text-align: center; word-wrap: break-word;'>51.48  $ \pm $ 2.79</td><td style='text-align: center; word-wrap: break-word;'>0.6881  $ \pm $ 0.0107</td><td style='text-align: center; word-wrap: break-word;'>15.45  $ \pm $ 0.21</td><td style='text-align: center; word-wrap: break-word;'>34.78  $ \pm $ 0.13</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FP8 FFN + FP8 QKVO</td><td style='text-align: center; word-wrap: break-word;'>1.4164  $ \pm $ 0.0001</td><td style='text-align: center; word-wrap: break-word;'>59.54  $ \pm $ 2.12</td><td style='text-align: center; word-wrap: break-word;'>51.42  $ \pm $ 1.73</td><td style='text-align: center; word-wrap: break-word;'>0.6781  $ \pm $ 0.0011</td><td style='text-align: center; word-wrap: break-word;'>15.36  $ \pm $ 0.23</td><td style='text-align: center; word-wrap: break-word;'>35.60  $ \pm $ 0.03</td></tr></table>

Takeaway. Delta-Matching enables nearly full FP8 training, with FP8 operands for all FFN and attention-projection GEMMs and all seven attention-core matmuls, while matching the BF16/FP32 reference in validation loss and downstream performance. Recurrent layers, the output head, softmax, reductions, and accumulation retain higher precision. With the same FP8 FFNs, stale-delta attention instead substantially degrades validation loss and downstream performance.

### C.4 ALTERNATIVE METHODS FOR STALE-DELTA MITIGATION

We evaluate alternative state-delta corrections and probability encodings. Each has limitations in training dynamics or final model quality in the tested configurations.

### C.4.1 AUXILIARY BF16-OUTPUT CORRECTION

Derivation of the output error and remaining backward mismatch. We use the notation of Section 3.2, with normalized $P$ before probability quantization and $\widehat{dP} = \widehat{dO}\widehat{V}^{\top}$. We ignore backward matmul and row-reduction rounding and consider $dS$ before its subsequent quantization. For any row correction $c_i$,

 $$ \sum_{j}P_{i j}(\widehat{d P}_{i j}-c_{i})=\sum_{j}P_{i j}\widehat{d P}_{i j}-c_{i}\sum_{j}P_{i j}=\delta_{i}^{\mathrm{m a t c h e d}}-c_{i}. $$ 

The correction must therefore equal the backward pass's attention-weighted mean, regardless of output accuracy.

Let  $ O^{\text{ref}} $ be an auxiliary BF16 attention output from the original  $ Q, K, V $. It retains BF16 rounding and is not mathematically exact. The probe uses  $ \delta_i^{\text{ref}} = \langle dO_i, O_i^{\text{ref}} \rangle $ for the backward correction only, leaving the FP8 forward output unchanged. Write  $ O^{\text{FP8}} $ for that saved output, equal to  $ \widehat{O} $ under Section 3.2's ideal-product assumptions. Inserting the reference correction into the stale residual gives

 $$ \begin{align*}\varepsilon_{i}^{\mathrm{stale}}&=\delta_{i}^{\mathrm{matched}}-\langle dO_{i},O_{i}^{\mathrm{FP8}}\rangle\\&=\left(\delta_{i}^{\mathrm{matched}}-\delta_{i}^{\mathrm{ref}}\right)+\langle dO_{i},O_{i}^{\mathrm{ref}}-O_{i}^{\mathrm{FP8}}\rangle\\&=\varepsilon_{i}^{\mathrm{ref}}+\langle dO_{i},O_{i}^{\mathrm{ref}}-O_{i}^{\mathrm{FP8}}\rangle.\end{align*} $$ 

Replacing the output removes the second term, but  $ \varepsilon_i^{\text{ref}} $ need not vanish.

Define $O_i^b = \sum_j P_{ij} \widehat{V}_j$, the output implied by the backward operands. By bilinearity, $\delta_i^{\mathrm{matched}} = \langle \widehat{dO}_i, O_i^b \rangle$. Adding and subtracting $\langle dO_i, O_i^b \rangle$ yields

 $$ \begin{align*}\varepsilon_{i}^{\mathrm{ref}}&=\langle\widehat{dO}_{i},O_{i}^{b}\rangle-\langle dO_{i},O_{i}^{\mathrm{ref}}\rangle\\&=\langle\widehat{dO}_{i}-dO_{i},O_{i}^{b}\rangle+\langle dO_{i},O_{i}^{b}-O_{i}^{\mathrm{ref}}\rangle.\end{align*} $$ 

The gradient-quantization mismatch remains, and  $ O^{\text{ref}} $ need not equal  $ O^b $. Unlike consistent dO in Section 3.4, this intervention does not isolate the probability-cast error. These identities apply at fixed operands; they do not imply additive effects on training loss across trajectories.

Experimental setup. We compare BF16/FP32, stale delta, the auxiliary BF16-output correction, and Delta-Matching using one shared initialization and data order. The 1.665B GDN/GQA model has attention head dimension 256, with FP8 restricted to the attention core and BF16 projections and FFNs (P2 versus P0 in Table 7). Each run uses eight H100 GPUs and 128 packed Nemotron-CC v2.1 sequences of 8,192 tokens per step, totaling approximately 14.7B tokens over 14,000 steps. AdamW uses  $ \beta_{1}=0.9 $,  $ \beta_{2}=0.95 $, weight decay 0.1, and gradient clipping at 1.0. The learning rate warms up for 466 steps to  $ 2.4\times10^{-3} $, stays constant through step 11,200, and decays linearly to zero at step 14,000. The auxiliary BF16 forward is used only for delta; a fixed-input check confirmed unchanged forward output and dV, while dQ and dK changed. Stale and auxiliary-output runs use PyTorch RMSNorm and SwiGLU implementations, whereas Delta-Matching and BF16/FP32 use Liger implementations of the same operations. The effect of this implementation difference was not measured separately.

<div style="text-align: center;"><div style="text-align: center;">Table 13: Auxiliary BF16-output correction after 14,000 training steps. Validation CE is in nats per token on 32 shared 8,192-token windows, evaluated through the same BF16 attention path. Each method uses one initialization seed. Only means were recorded, so no standard errors are reported.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>Correction</td><td style='text-align: center; word-wrap: break-word;'>Validation CE  $ \downarrow $</td><td style='text-align: center; word-wrap: break-word;'>$ \Delta $CE vs MP</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>Reference</td><td style='text-align: center; word-wrap: break-word;'>1.4779</td><td style='text-align: center; word-wrap: break-word;'>0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ \langle dO_i, O_i^{FP8} \rangle $</td><td style='text-align: center; word-wrap: break-word;'>1.6346</td><td style='text-align: center; word-wrap: break-word;'>+0.1567</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Auxiliary BF16-output delta</td><td style='text-align: center; word-wrap: break-word;'>$ \langle dO_i, O_i^{ref} \rangle $</td><td style='text-align: center; word-wrap: break-word;'>1.5755</td><td style='text-align: center; word-wrap: break-word;'>+0.0976</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ \delta_i^{matched} $</td><td style='text-align: center; word-wrap: break-word;'>1.4781</td><td style='text-align: center; word-wrap: break-word;'>+0.0002</td></tr></table>

Results. The auxiliary output lowers final validation CE by 0.0591 nats relative to stale delta, but its CE remains 0.0974 above Delta-Matching (Table 13). These endpoint differences do not isolate the residual terms' costs; the second comparison also changes the RMSNorm/SwiGLU implementation. Delta-Matching finishes 0.0002 nats above BF16/FP32. No downstream benchmarks were evaluated for these runs.

The auxiliary-output run's training-loss gap to BF16/FP32 exceeds stale delta's in every 250-step bin starting from step 2,750 through 9,000, with a one-step spike of 1.83 nats above BF16/FP32 at step 5,420. Stale delta has the larger binned gap from step 10,250 onward. Delta-Matching stays within 0.0015 nats of BF16/FP32 in every 250-step bin from step 1,000 onward. The auxiliary output thus improves final loss without consistently improving training stability.

A higher-precision auxiliary output improves final loss but does not guarantee a correction consistent with the FP8 backward pass. Delta-Matching directly enforces that consistency and matches BF16/FP32 training and validation loss in this experiment without an additional forward pass.

### C.4.2 PROTECTING THE FRAGILE OPERATION

Setup. Following the SageBwd precision strategy in SageAttention3 (Zhang et al., 2025b), we compute  $ dP = dO V^{\top} $ with BF16 operands while retaining FP8 for the other six attention-core mammals and using the saved-output stale delta. This SageBwd-style implementation uses E4M3/BF16 rather than INT8/FP16. We use the base 1.67B GDN/GQA configuration from Section 4.1, with head dimension 128, two initialization seeds, and a shared data order. Each run trains for 28,610 steps on 30B Nemotron-CC tokens at 8K context (Appendix B.2.3). All methods use FP8 FFNs; the

<div style="text-align: center;"><div style="text-align: center;">FP8 attention variants also use FP8 projections. Relative to naive FP8, only the $dP$ precision path changes.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 14: Protecting dP in the base 1.67B GDN/GQA configuration. Results are mean  $ \pm $ one SE over two initialization seeds. Validation CE is in nats per token; downstream scores are percentages. The reference, naive FP8, and Delta-Matching rows reproduce Table 1a.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4178 \pm 0.0004 $</td><td style='text-align: center; word-wrap: break-word;'>$ 61.5 \pm 3.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 52.3 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.7 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.5 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.4 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.8 \pm 0.2 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.8970 \pm 0.0296 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.8 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.8 \pm 2.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.7 \pm 2.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 2.7 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.3 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.0 \pm 0.9 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SageBwd-style</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4175 \pm 0.0005 $</td><td style='text-align: center; word-wrap: break-word;'>$ 57.8 \pm 3.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 46.0 \pm 1.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 66.8 \pm 1.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.8 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.0 \pm 0.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.1 \pm 0.1 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4162 \pm 0.0006 $</td><td style='text-align: center; word-wrap: break-word;'>$ 61.4 \pm 1.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.8 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 68.0 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.6 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.0 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.0 \pm 0.2 $</td></tr></table>

Stable loss with different gain dynamics. The SageBwd-style runs track BF16/FP32 training loss within 0.0035 nats in every 2,000-step window and retain near-reference validation loss (Table 14). Downstream performance is broadly comparable, although RULER-8K remains lower at 46.0 versus 52.3, as it does for Delta-Matching at 47.8. Protecting dP avoids FP8 rounding of dO in that product, but the saved-output correction still does not enforce the zero-row-sum invariant.

The gain trajectories nevertheless differ substantially. In layer 19 of the first seed and layer 15 of the second, 64 and 29 of the 128 key gains exceed 4, respectively, with the largest reaching 27.1. Corresponding query gains are smaller than in BF16/FP32, whose gains remain balanced. This imbalance does not imply attention collapse. The affected layers retain near-reference entropy, and removing their attention outputs costs 0.90 and 1.01 times the reference's loss increase (Table 15). For nonrotary channels, the exact-arithmetic logits depend on  $ g_{q,c}g_{k,c} $, so key-gain growth need not sharpen attention when query gains decrease.

<div style="text-align: center;"><div style="text-align: center;">Table 15: Gain imbalance without attention collapse in the SageBwd-style runs. Counts cover all 128 channels. Entropy is averaged over 16 held-out windows and query positions 1,024 through 8,191.  $ \Delta CE_{mask} $ is the loss increase from zeroing the layer's attention output relative to each model's unmasked loss, with paired SE over 500 windows. Entropy is in nats and CE in nats per token. Layer indices are zero-based.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Seed</td><td style='text-align: center; word-wrap: break-word;'>Layer</td><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>$\#(g_{k,c} > 4)$</td><td style='text-align: center; word-wrap: break-word;'>Entropy</td><td style='text-align: center; word-wrap: break-word;'>$ \Delta CE_{mask} $</td></tr><tr><td rowspan="2">First</td><td rowspan="2">19</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>4.08</td><td style='text-align: center; word-wrap: break-word;'>0.1101  $ \pm $ 0.0022</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SageBwd-style</td><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>4.21</td><td style='text-align: center; word-wrap: break-word;'>0.0987  $ \pm $ 0.0021</td></tr><tr><td rowspan="2">Second</td><td rowspan="2">15</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>4.71</td><td style='text-align: center; word-wrap: break-word;'>0.0647  $ \pm $ 0.0013</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SageBwd-style</td><td style='text-align: center; word-wrap: break-word;'>29</td><td style='text-align: center; word-wrap: break-word;'>4.67</td><td style='text-align: center; word-wrap: break-word;'>0.0652  $ \pm $ 0.0014</td></tr></table>

Interaction with key centering. The kernel subtracts the sequence-mean key  $ \bar{K} $ before quantization and uses centered keys in the query-gradient product. Holding operands fixed and ignoring additional rounding, with  $ \tau = 1/\sqrt{d} $ and  $ \varepsilon_i = \sum_j dS_{ij} $,

 $$ d Q_{i}^{\mathrm{c e n t e r e d}}=\tau\sum_{j}d S_{i j}(K_{j}-\bar{K})=d Q_{i}^{\mathrm{u n c e n t e r e d}}-\tau\varepsilon_{i}\bar{K}. $$ 

A nonzero row sum therefore removes a term from the query gradient, while the key gradient retains its corresponding summed component  $ \sum_j dK_j = \tau \sum_i \varepsilon_i Q_i $. This asymmetry can contribute to the observed gain imbalance. In an 8,000-step diagnostic run, a proxy for this imbalance correlates with layer-19 log key gains at Spearman  $ -0.68 $. The proxy uses recorded summed key gradients and fixed checkpoint key offsets, so it supports the mechanism without measuring the exact update at each step. Delta-Matching removes the stale residual before  $ dS $ quantization, although subsequent rounding can leave a smaller residual. It has four layer-19 key gains above 4 in each seed, while all seven attention matmuls remain in FP8.

Protecting a single attention matmul with BF16 enables stable training in the tested setup, but leaves markedly different training dynamics. Despite near-reference loss, selected layers develop much larger key gains and smaller query gains than BF16/FP32.

### C.4.3 FA3-STYLE PROBABILITY ENCODING AND STALE DELTA

Setup and probability encoding. We compare FA3-style max-shift and Delta-Matching on the 1.67B GDN/GQA hybrid (head dimension 256), trained on 30B Nemotron-CC tokens with eight H100 GPUs (Appendix B.2.3). Only the attention core uses FP8 (P2 versus P0 in Table 7); projections and FFNs remain BF16. All evaluations use the same BF16 attention path. The BF16/FP32 reference reuses the Head Dim 256 runs in Table 2, whereas the Delta-Matching results come from separate runs using an earlier version of the Delta-Matching kernels with the same model geometry and precision scope.

FlashAttention-3 (FA3) scales the exponentials relative to the running row maximum by  $ 2^8 $ before casting to E4M3, reducing underflow (Shah et al., 2024). FA3-MS adapts this encoding to block-scaled values and FP8 backward; it is not a stock FA3 training kernel. Folding value scales into probability codes can round even the row-maximum code; our kernel maps each 32-key group's maximum to the exact E4M3 code 448. FA3-MS's externally matched correction reuses its backward operand codes, but separate accumulation can leave a mismatch. Our Delta-Matching kernel uses promoted accumulation in both passes and forms its correction from products used inside the backward pass.

<div style="text-align: center;"><div style="text-align: center;">Table 16: FA3-style max-shift versus Delta-Matching at head dimension 256. Validation CE is in nats per token; all downstream scores are percentages. CS9 is the unweighted mean accuracy over nine individual commonsense benchmarks. MP and Delta-Matching use the same two initialization seeds and report mean  $ \pm $ one SE. Each FA3-MS row uses one of those seeds. N/E denotes not evaluated.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">n</td><td rowspan="2">Validation CE  $ \downarrow $</td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1.41354  $ \pm $ 0.00026</td><td style='text-align: center; word-wrap: break-word;'>62.94  $ \pm $ 1.56</td><td style='text-align: center; word-wrap: break-word;'>52.84  $ \pm $ 2.14</td><td style='text-align: center; word-wrap: break-word;'>66.25  $ \pm $ 2.40</td><td style='text-align: center; word-wrap: break-word;'>16.41  $ \pm $ 0.21</td><td style='text-align: center; word-wrap: break-word;'>35.97  $ \pm $ 0.22</td><td style='text-align: center; word-wrap: break-word;'>59.41  $ \pm $ 0.81</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FA3-MS (stale)</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1.4445</td><td style='text-align: center; word-wrap: break-word;'>58.97</td><td style='text-align: center; word-wrap: break-word;'>51.51</td><td style='text-align: center; word-wrap: break-word;'>67.91</td><td style='text-align: center; word-wrap: break-word;'>13.71</td><td style='text-align: center; word-wrap: break-word;'>32.15</td><td style='text-align: center; word-wrap: break-word;'>57.21</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FA3-MS (externally matched)</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1.4349</td><td style='text-align: center; word-wrap: break-word;'>58.49</td><td style='text-align: center; word-wrap: break-word;'>45.05</td><td style='text-align: center; word-wrap: break-word;'>67.06</td><td style='text-align: center; word-wrap: break-word;'>15.09</td><td style='text-align: center; word-wrap: break-word;'>N/E</td><td style='text-align: center; word-wrap: break-word;'>58.10</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>1.41409  $ \pm $ 0.00019</td><td style='text-align: center; word-wrap: break-word;'>63.20  $ \pm $ 0.86</td><td style='text-align: center; word-wrap: break-word;'>52.28  $ \pm $ 1.17</td><td style='text-align: center; word-wrap: break-word;'>68.33  $ \pm $ 0.92</td><td style='text-align: center; word-wrap: break-word;'>16.30  $ \pm $ 0.16</td><td style='text-align: center; word-wrap: break-word;'>33.68  $ \pm $ 0.19</td><td style='text-align: center; word-wrap: break-word;'>59.35  $ \pm $ 0.07</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Results. FA3-MS with stale delta completed training without non-finite or skipped updates, but validation CE was  $ 0.0307 \pm 0.0002 $ above the same-initialization BF16/FP32 reference. External matching reduced this gap to  $ 0.0211 \pm 0.0002 $. Delta-Matching's two paired gaps were  $ 0.0001 \pm 0.0002 $ and  $ 0.0010 \pm 0.0002 $. These uncertainties are SEs over 2,000 validation windows, not across seeds. The FA3-MS variants share the RMSNorm and SwiGLU operations but differ in kernel implementations, whose effect was not isolated. Their single-initialization results do not establish a general downstream effect.</div> </div>


FA3-style max-shift avoided collapse in these runs but left a validation CE gap with stale or externally matched backward corrections. Delta-Matching with naive forward encoding stayed closer to the BF16/FP32 reference.

#### Takeaways.

- An auxiliary BF16 output lowers final validation loss but does not resolve the backward correction mismatch (Appendix C.4.1).

- Keeping one attention matmul in BF16 enables stable training but leaves markedly different gain dynamics in the tested setup (Appendix C.4.2).

- FA3-style max-shift FP8 forward leaves a validation-loss gap to BF16/FP32 with both stale-delta and externally matched backward corrections in the tested runs (Appendix C.4.3).

### C.5 ARCHITECTURES AND SCALES WHERE STALE-DELTA TRAINING STILL CONVERGES

Convergence can conceal stale-delta corruption. We inspect QK-normalization gains and mask the last attention layer's output. The 1.475B pure-GQA model retains near-reference gains, whereas the 2.58B pure-GQA and Mamba-2/GQA models have abnormal gains despite small loss gaps. Masking suggests compensation for the affected layers.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f6d58a2-4ce5-424f-bf92-90ea1fe61bc8/markdown_2/imgs/img_in_chart_box_214_275_531_474.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A29Z%2F-1%2F%2F02b8c30be88ca635051d8be9cd723c2842ba8a6b2d561e86f7507770df3fd53c" alt="Image" width="25%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Pure GQA LLM.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f6d58a2-4ce5-424f-bf92-90ea1fe61bc8/markdown_2/imgs/img_in_chart_box_673_275_990_477.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A30Z%2F-1%2F%2Fa81d0cd6cfbae00ed83640ca0b55595f7348cacc4dc24674f3e8ee9687549aa9" alt="Image" width="25%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Mamba-2/GQA hybrid.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8: Training cross-entropy for (a) a 1.475B pure GQA LLM and (b) a 1.67B Mamba-2/GQA hybrid, comparing BF16/FP32 mixed precision, naive FP8 with stale delta, and Delta-Matching.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 17: Last-attention-layer probes after 30B-token training, using one initialization seed per method and configuration. Masking zeros the attention output while retaining the residual and FFN.  $ \Delta CE_{mask} $ is the resulting CE increase, with paired SEs over 2,000 shared 8,192-token windows evaluated in BF16. SEs are rounded to four decimal places. The maximum gain product is  $ \max_c |g_{q,c}g_{k,c}| $; the top-six share is the percentage of  $ \sum_c(g_{q,c}g_{k,c})^2 $ in the six largest channels. The 1.475B pure-GQA rows use the same configuration as Table 18.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>Validation CE</td><td style='text-align: center; word-wrap: break-word;'>Max. gain product</td><td style='text-align: center; word-wrap: break-word;'>Top-six share (%)</td><td style='text-align: center; word-wrap: break-word;'>$ \Delta CE_{mask} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.67B GDN/GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4174</td><td style='text-align: center; word-wrap: break-word;'>3.1</td><td style='text-align: center; word-wrap: break-word;'>6.9</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0585 \pm 0.0003 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.8674</td><td style='text-align: center; word-wrap: break-word;'>2244.4</td><td style='text-align: center; word-wrap: break-word;'>99.9</td><td style='text-align: center; word-wrap: break-word;'>$ 0.1269 \pm 0.0010 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>1.4169</td><td style='text-align: center; word-wrap: break-word;'>3.7</td><td style='text-align: center; word-wrap: break-word;'>7.8</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0151 \pm 0.0001 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.67B Mamba-2/GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4144</td><td style='text-align: center; word-wrap: break-word;'>4.4</td><td style='text-align: center; word-wrap: break-word;'>9.6</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0288 \pm 0.0002 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.4215</td><td style='text-align: center; word-wrap: break-word;'>404.1</td><td style='text-align: center; word-wrap: break-word;'>87.3</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0119 \pm 0.0001 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>1.4147</td><td style='text-align: center; word-wrap: break-word;'>4.2</td><td style='text-align: center; word-wrap: break-word;'>9.0</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0165 \pm 0.0002 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.475B pure GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.5242</td><td style='text-align: center; word-wrap: break-word;'>4.1</td><td style='text-align: center; word-wrap: break-word;'>9.7</td><td style='text-align: center; word-wrap: break-word;'>$ 0.2585 \pm 0.0008 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.5263</td><td style='text-align: center; word-wrap: break-word;'>4.0</td><td style='text-align: center; word-wrap: break-word;'>9.4</td><td style='text-align: center; word-wrap: break-word;'>$ 0.2784 \pm 0.0011 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>1.5254</td><td style='text-align: center; word-wrap: break-word;'>3.9</td><td style='text-align: center; word-wrap: break-word;'>9.1</td><td style='text-align: center; word-wrap: break-word;'>$ 0.2180 \pm 0.0008 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2.58B pure GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4388</td><td style='text-align: center; word-wrap: break-word;'>2.2</td><td style='text-align: center; word-wrap: break-word;'>5.3</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0302 \pm 0.0002 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.4452</td><td style='text-align: center; word-wrap: break-word;'>878.9</td><td style='text-align: center; word-wrap: break-word;'>89.1</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0008 \pm 0.0000 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>1.4376</td><td style='text-align: center; word-wrap: break-word;'>2.5</td><td style='text-align: center; word-wrap: break-word;'>4.9</td><td style='text-align: center; word-wrap: break-word;'>$ 0.0095 \pm 0.0001 $</td></tr></table>

### C.5.1 PURE GROUPED QUERY ATTENTION LLM

We probe one of the two initializations of the 1.475B pure-GQA model shown in Figure 8a and Table 18. Its 28 attention layers use 16 query and 8 KV heads of dimension 128, full-head RoPE with  $ \theta = 10^6 $, and no attention output gate. Only the attention core uses FP8 through the Triton implementation; projections and FFNs remain BF16, corresponding to P2 against the P0 reference in Table 7. Stale delta raises validation CE by  $ 0.0020 \pm 0.0003 $ nats relative to MP, but the final layer's maximum gain product remains near the reference (4.0 versus 4.1). Masking this layer costs 0.2784 nats, compared with 0.2585 for MP, so the model still depends substantially on its final attention layer.

We also evaluate one seed per method at 2.58B parameters under the same 30B-token training recipe (Table 17). This model retains 28 attention layers, full-head RoPE, and no output gate, but uses hidden width 2560, FFN width 8192, and 16 query and 4 KV heads of dimension 256. Its FP8 methods use our FP8 attention kernels with P4 precision, including FP8 FFNs and attention projections, against a P1 MP reference. The larger stale-delta model's maximum final-layer gain product reaches 878.9, versus 2.2 for MP and 2.5 for Delta-Matching, with 89.1% of squared gain products concentrated in six channels. Pure GQA thus exhibits gain corruption at the larger scale, although head geometry, precision scope, and implementation also change.

Despite this corruption, the larger stale model's paired validation CE gap is only  $ 0.0064 \pm 0.0003 $ nats. Masking its last attention output costs just 0.0008 nats, versus 0.0302 for MP and 0.0095 for Delta-Matching. The stale model's penalty is about 3% of MP's. With that output masked in both models, stale-delta CE is 1.4460, below MP's 1.4690. Near-reference performance despite little dependence on the affected layer is consistent with compensation by the remaining 27 attention layers rather than gain repair, but the probe does not identify which components compensate.

<div style="text-align: center;"><div style="text-align: center;">Table 18: Evaluation of the 1.475B pure grouped-query attention LLM. Mean  $ \pm $ standard error over two initialization seeds. All scores except validation cross-entropy are percentages.</div> </div>




| Method | Validation CE $\downarrow$ | RULER-4K $\uparrow$ | RULER-8K $\uparrow$ | Extraction $\uparrow$ | TriviaQA $\uparrow$ | MMLU $\uparrow$ | CS9 $\uparrow$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16/FP32 MP | $1.5283 \pm 0.0041$ | $49.0 \pm 0.6$ | $37.2 \pm 3.1$ | $48.8 \pm 0.3$ | $10.7 \pm 0.0$ | $26.1 \pm 0.1$ | $54.6 \pm 0.3$ |
| Naive FP8 (Stale Delta) | $1.5249 \pm 0.0014$ | $52.1 \pm 2.7$ | $37.9 \pm 0.8$ | $48.2 \pm 0.2$ | $11.1 \pm 0.0$ | $26.3 \pm 0.4$ | $54.6 \pm 0.2$ |
| Delta-Matching (ours) | $1.5283 \pm 0.0029$ | $45.4 \pm 3.1$ | $36.0 \pm 1.2$ | $49.4 \pm 1.6$ | $10.7 \pm 0.1$ | $27.4 \pm 1.4$ | $54.8 \pm 0.2$ |

### C.5.2 MAMBA-2 AND GROUPED QUERY ATTENTION HYBRID LLM

The Mamba-2/GQA hybrid also retains near-reference validation loss and downstream performance under stale-delta training (Table 19). It shares the GDN/GQA hybrid's six-attention-layer layout, head geometry, and training recipe, but uses 18 Mamba-2 layers and a wider FFN. Table 17 probes one final checkpoint per method, separately from the two-seed benchmark averages.

Stale delta still inflates the last layer's gain products, with a maximum of 404.1 and a top-six share of 87.3%, versus 4.4 and 9.6% for MP. This maximum is below the GDN/GQA stale model's 2244.4 but far above Delta-Matching's 4.2. Yet the paired validation CE gap to MP is only  $ 0.0070 \pm 0.0002 $ nats, compared with  $ 0.4500 \pm 0.0016 $ for GDN/GQA.

Masking the affected Mamba-2/GQA layer costs 0.0119 nats, about 41% of MP's 0.0288-nat masking penalty. The layer still contributes, but less than in the GDN/GQA stale model, whose masking penalty is 0.1269 nats, more than twice its MP reference's 0.0585. With the last attention output masked, Mamba-2/GQA stale CE is 1.4334 versus 1.4432 for MP. These results are consistent with milder disruption and compensation elsewhere, despite having the same number of attention layers as GDN/GQA.

Takeaway. Near-reference loss conceals severe gain corruption in the 2.58B pure-GQA and Mamba-2/GQA models, unlike the smaller pure-GQA configuration. Masking suggests compensation elsewhere in the network, with attention-layer redundancy a plausible explanation for pure GQA. Delta-Matching maintains near-reference performance without the observed gain corruption.

<div style="text-align: center;"><div style="text-align: center;">Table 19: Evaluation of a Mamba-2/GQA hybrid LLM. Mean  $ \pm $ standard error over two initialization seeds. All scores except validation cross-entropy are percentages.</div> </div>




| Method | Validation CE $\downarrow$ | RULER-4K $\uparrow$ | RULER-8K $\uparrow$ | Extraction $\uparrow$ | TriviaQA $\uparrow$ | MMLU $\uparrow$ | CS9 $\uparrow$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16/FP32 MP | $1.4152 \pm 0.0008$ | $56.0 \pm 1.6$ | $46.5 \pm 1.2$ | $67.9 \pm 0.8$ | $15.5 \pm 0.5$ | $30.5 \pm 0.0$ | $58.6 \pm 0.5$ |
| Naive FP8 (Stale Delta) | $1.4191 \pm 0.0024$ | $61.8 \pm 0.1$ | $49.0 \pm 1.3$ | $68.4 \pm 0.6$ | $15.5 \pm 0.2$ | $31.7 \pm 2.0$ | $58.2 \pm 0.4$ |
| Delta-Matching (ours) | $1.4152 \pm 0.0004$ | $58.0 \pm 1.4$ | $48.0 \pm 0.6$ | $68.8 \pm 0.6$ | $15.8 \pm 0.1$ | $31.2 \pm 1.1$ | $58.4 \pm 0.6$ |

### C.6 ADDITIONAL STUDY ON TRAINING DYNAMICS

We test whether a larger global batch size reduces stale-delta degradation at a fixed token budget.

Setup. We train the 1.67B GDN/GQA hybrid with head dimension 256 on 30B Nemotron-CC tokens using 8,192-token windows and eight H100 GPUs. Only the attention core uses FP8 through the Triton implementation; projections and FFNs remain BF16 (P2 versus P0 in Table 7). We compare batches of 128 and 256 sequences, giving 1.05M and 2.10M tokens per step and 28,610 and 14,305 updates, respectively. Both use the recipe in Appendix B.2.3 and a peak learning rate of  $ 2.4 \times 10^{-3} $, with warmup and decay occupying the same fractions of training. At each batch size, stale-delta and Delta-Matching share the implementation, initialization, and data order, differing only in the backward correction.

<div style="text-align: center;"><div style="text-align: center;">Table 20: Effect of tokens per optimizer step at a fixed 30B-token budget. The 1.05M-token rows report mean  $ \pm $ one SE across three initialization seeds. The 2.10M-token rows use one of those seeds and have no across-seed error bars. Validation CE is in nats per token; other scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>Validation CE  $ \downarrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-4K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>Extraction  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>MMLU  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>CS9  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1.05M tokens per step,</td><td style='text-align: center; word-wrap: break-word;'>28,610 updates</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 1.41387 \pm 0.00036 $</td><td style='text-align: center; word-wrap: break-word;'>$ 62.38 \pm 1.06 $</td><td style='text-align: center; word-wrap: break-word;'>$ 52.16 \pm 1.41 $</td><td style='text-align: center; word-wrap: break-word;'>$ 67.21 \pm 1.69 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.86 \pm 0.17 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.16 \pm 0.53 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>$ 2.04837 \pm 0.02806 $</td><td style='text-align: center; word-wrap: break-word;'>$ 13.47 \pm 2.02 $</td><td style='text-align: center; word-wrap: break-word;'>$ 10.12 \pm 2.45 $</td><td style='text-align: center; word-wrap: break-word;'>$ 31.52 \pm 2.72 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.04 \pm 0.14 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.07 \pm 0.22 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>$ 1.41498 \pm 0.00088 $</td><td style='text-align: center; word-wrap: break-word;'>$ 63.80 \pm 1.69 $</td><td style='text-align: center; word-wrap: break-word;'>$ 55.14 \pm 2.10 $</td><td style='text-align: center; word-wrap: break-word;'>$ 67.59 \pm 0.86 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.69 \pm 1.00 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.91 \pm 0.12 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2.10M tokens per step,</td><td style='text-align: center; word-wrap: break-word;'>14,305 updates</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.6197</td><td style='text-align: center; word-wrap: break-word;'>46.64</td><td style='text-align: center; word-wrap: break-word;'>36.80</td><td style='text-align: center; word-wrap: break-word;'>59.45</td><td style='text-align: center; word-wrap: break-word;'>26.93</td><td style='text-align: center; word-wrap: break-word;'>52.69</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching</td><td style='text-align: center; word-wrap: break-word;'>1.4119</td><td style='text-align: center; word-wrap: break-word;'>57.25</td><td style='text-align: center; word-wrap: break-word;'>48.54</td><td style='text-align: center; word-wrap: break-word;'>68.29</td><td style='text-align: center; word-wrap: break-word;'>33.38</td><td style='text-align: center; word-wrap: break-word;'>59.18</td></tr></table>

A larger batch reduces the final loss gap. For the initialization shared across batch sizes, doubling the batch reduces the final validation CE gap between stale delta and Delta-Matching from  $ 0.6866 \pm 0.0022 $ to  $ 0.2078 \pm 0.0009 $ nats. Delta-Matching's own validation CE changes by only  $ -0.0014 \pm 0.0002 $ nats. These paired uncertainties are SEs over 2,000 held-out windows, not across seeds. Despite the smaller gap, the larger-batch stale run still trails Delta-Matching on every downstream metric in Table 20.

Earlier degradation but a smaller final gap. For the shared initialization, the larger-batch run deteriorates after fewer updates (7,590 versus 8,820), but has half as many total updates and starts learning-rate decay earlier in update count. Its smaller final gap therefore need not imply less error per update.

At matched updates 9,000–9,500, the gaps are similar, averaging 0.029 with the standard batch and 0.034 with the doubled batch, before either learning-rate schedule decays.

Takeaway. Increasing tokens per step reduces the observed stale-delta penalty at a fixed token budget but does not eliminate it. The results are consistent with error accumulating over optimizer updates, while Delta-Matching maintains similar validation loss and downstream task performance at both batch sizes.

### C.7 DELTA-MATCHING WITH MUON-BASED TRAINING

We test whether the stale-delta dynamics and the benefit of Delta-Matching extend beyond AdamW by training with Muon (Jordan et al., 2024; Liu et al., 2025).

Setup. We use the 1.665B GDN/GQA hybrid with 18 GatedDeltaNet and 6 GQA layers, 16 query heads, 4 KV heads, head dimension 128, QK normalization, and RoPE on 32 channels per head. Each run uses eight H100 GPUs and a batch of 128 sequences of 8,192 tokens from Nemotron-CC. The BF16/FP32 reference uses FP8 FFNs and BF16 attention and projections (P1). Naive FP8 and Delta-Matching use FP8 attention, QKVO projections, and FFNs (P4), differing only in the backward correction. All three share one initialization and data order with their stage-1 AdamW counterparts.

Optimizer and schedule. Muon updates the 222 two-dimensional hidden weight matrices in attention, GatedDeltaNet projections, and FFNs. It uses Nesterov momentum of 0.95, five Newton–Schulz iterations, and decoupled weight decay of 0.1. For an  $ m \times n $ matrix, the orthogonalized update is scaled by  $ 0.2\sqrt{\max(m,n)} $, following the Moonlight recipe (Liu et al., 2025) to reuse the AdamW learning rate. AdamW with  $ (\beta_1, \beta_2) = (0.9, 0.95) $ updates the remaining parameters, including tied embeddings, normalization and QK gains, GDN convolutions, and state-space scalars. We retain the 28,610-step warmup-stable-decay schedule, with 952 warmup steps, peak learning rate  $ 2.4 \times 10^{-3} $, and gradient-norm clipping at 1.0.

### C.7.1 MECHANISM PROBE

We first inspect the initial 4,500 updates, approximately 4.7B tokens, while the learning rate is still at its peak. The AdamW curves cover the same initial interval with the same model, initialization, data order, and learning-rate schedule.

Measurements. The carrier gain is  $ G_{23} = \frac{1}{3} \sum_{c \in \{7,8,24\}} g_{q,c} g_{k,c} $, averaged over three channels in the last attention layer. Its query and key RMSNorm gain vectors each have 128 entries, are shared across heads, and are initialized to one. The selected channels belong to the slow rotary pairs  $ (7, 23) $ and  $ (8, 24) $. Gains are logged every 25 updates and plotted without smoothing. The AdamW gain traces come from instrumented reruns with the same initialization, data order, and schedule as the corresponding stage-1 runs. Training cross-entropy is logged every 10 updates, with a rolling median over 51 logged points used for the plotted loss traces.

Results. Figure 9 shows that stale-delta gain growth persists under Muon-based training, although it is less pronounced than under AdamW during this interval. The Muon stale-delta run also develops a positive training-loss gap, whereas Delta-Matching closely follows the Muon BF16/FP32 gain trajectory without the rising loss gap. The AdamW stale-delta run exhibits stronger gain distortion even though its loss gap is not consistently positive, illustrating why short loss traces alone can miss the altered dynamics.

### C.7.2 FULL TRAINING AND DOWNSTREAM EVALUATION

We train the three Muon methods for the full 28,610 updates, approximately 30B tokens, and evaluate their final checkpoints with the same protocol as Table 1a. Tables 21 and 22 compare them with the corresponding individual AdamW runs sharing the same initialization and batches. All rows use one shared initialization; the AdamW values are individual-run results rather than the two-seed means in Table 1a. Per-task RULER scores are reported in Table 37.

Results. The Muon reference reaches lower validation CE than the paired AdamW reference, 1.3988 versus 1.4174, but stale delta still causes a large loss increase and downstream degradation. Relative to Muon's reference, stale delta raises validation CE by  $ 0.40888 \pm 0.00145 $ nats, while Delta-Matching differs by  $ -0.00024 \pm 0.00016 $ nats, with paired standard errors over 2,000 shared validation windows. Stale delta lowers RULER-8K from 53.0 to 26.2, TriviaQA from 16.5 to 3.3, and CS9 from 59.2 to 47.2. Delta-Matching retains near-reference validation loss and downstream performance, with higher RULER-8K, extraction, MMLU, and CS9 scores in this initialization.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3aa43971-441e-4e8c-91c5-116eff2acd62/markdown_0/imgs/img_in_chart_box_238_215_983_255.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A36Z%2F-1%2F%2Fd1052e8555968efb0ecab03cd8b6fb6ff369566da4f060c0cd4d898814164e5f" alt="Image" width="60%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3aa43971-441e-4e8c-91c5-116eff2acd62/markdown_0/imgs/img_in_chart_box_230_267_601_575.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A36Z%2F-1%2F%2Fe8bc07a5413af027aa6e9c9a15e53d7e707100fa072963e78700f732934b9056" alt="Image" width="30%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3aa43971-441e-4e8c-91c5-116eff2acd62/markdown_0/imgs/img_in_chart_box_607_269_1001_574.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-14T14%3A08%3A36Z%2F-1%2F%2F6c6b382ff0cd35eb92582ed18894aac09b7a84855fe48e6e7ad954c2cbc9e652" alt="Image" width="32%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9: Training dynamics with Muon-based updates (solid) and AdamW (dashed) over the first 4,500 optimizer steps. The left panel shows the layer-23 mean query-key gain product  $ G_{23} $ on a logarithmic axis; the right shows training cross-entropy relative to each optimizer's BF16/FP32 reference on a linear axis. Stale delta produces excess gain growth under both optimizer recipes, while Delta-Matching closely tracks the corresponding reference.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 21: Validation loss and downstream performance across optimizers. Results after 28,610 updates with one shared initialization and data order. Validation CE is in nats per token; downstream scores are percentages. CS9 is the unweighted mean of the nine benchmark accuracies in Table 22. Single-initialization results carry no standard errors.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="3">In-Context Recall  $ \uparrow $</td><td colspan="3">General Capabilities  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Optimizer</td><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>Validation CE  $ \downarrow $</td><td style='text-align: center; word-wrap: break-word;'>RULER-4K</td><td style='text-align: center; word-wrap: break-word;'>RULER-8K</td><td style='text-align: center; word-wrap: break-word;'>Extraction</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA</td><td style='text-align: center; word-wrap: break-word;'>MMLU</td><td style='text-align: center; word-wrap: break-word;'>CS9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Muon</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.3988</td><td style='text-align: center; word-wrap: break-word;'>62.1</td><td style='text-align: center; word-wrap: break-word;'>53.0</td><td style='text-align: center; word-wrap: break-word;'>68.2</td><td style='text-align: center; word-wrap: break-word;'>16.5</td><td style='text-align: center; word-wrap: break-word;'>36.2</td><td style='text-align: center; word-wrap: break-word;'>59.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.8077</td><td style='text-align: center; word-wrap: break-word;'>32.5</td><td style='text-align: center; word-wrap: break-word;'>26.2</td><td style='text-align: center; word-wrap: break-word;'>47.5</td><td style='text-align: center; word-wrap: break-word;'>3.3</td><td style='text-align: center; word-wrap: break-word;'>28.2</td><td style='text-align: center; word-wrap: break-word;'>47.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.3985</td><td style='text-align: center; word-wrap: break-word;'>61.2</td><td style='text-align: center; word-wrap: break-word;'>58.7</td><td style='text-align: center; word-wrap: break-word;'>70.6</td><td style='text-align: center; word-wrap: break-word;'>16.8</td><td style='text-align: center; word-wrap: break-word;'>38.1</td><td style='text-align: center; word-wrap: break-word;'>60.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AdamW</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>1.4174</td><td style='text-align: center; word-wrap: break-word;'>64.5</td><td style='text-align: center; word-wrap: break-word;'>54.5</td><td style='text-align: center; word-wrap: break-word;'>67.7</td><td style='text-align: center; word-wrap: break-word;'>15.3</td><td style='text-align: center; word-wrap: break-word;'>34.0</td><td style='text-align: center; word-wrap: break-word;'>59.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>1.8674</td><td style='text-align: center; word-wrap: break-word;'>25.2</td><td style='text-align: center; word-wrap: break-word;'>21.9</td><td style='text-align: center; word-wrap: break-word;'>47.6</td><td style='text-align: center; word-wrap: break-word;'>2.9</td><td style='text-align: center; word-wrap: break-word;'>26.4</td><td style='text-align: center; word-wrap: break-word;'>47.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>1.4169</td><td style='text-align: center; word-wrap: break-word;'>60.2</td><td style='text-align: center; word-wrap: break-word;'>48.3</td><td style='text-align: center; word-wrap: break-word;'>68.4</td><td style='text-align: center; word-wrap: break-word;'>15.4</td><td style='text-align: center; word-wrap: break-word;'>33.4</td><td style='text-align: center; word-wrap: break-word;'>59.2</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 22: Commonsense individual benchmark accuracy across optimizers. The same single-initialization runs as in Table 21. Scores are percentages; Avg is the unweighted mean of the nine benchmarks.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Optimizer</td><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>LAMBADA</td><td style='text-align: center; word-wrap: break-word;'>HellaSwag</td><td style='text-align: center; word-wrap: break-word;'>PIQA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Easy</td><td style='text-align: center; word-wrap: break-word;'>SciQ</td><td style='text-align: center; word-wrap: break-word;'>OpenBookQA</td><td style='text-align: center; word-wrap: break-word;'>WinoGrande</td><td style='text-align: center; word-wrap: break-word;'>COPA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Challenge</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td rowspan="3">Muon</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>47.5</td><td style='text-align: center; word-wrap: break-word;'>58.1</td><td style='text-align: center; word-wrap: break-word;'>71.7</td><td style='text-align: center; word-wrap: break-word;'>62.2</td><td style='text-align: center; word-wrap: break-word;'>90.8</td><td style='text-align: center; word-wrap: break-word;'>37.2</td><td style='text-align: center; word-wrap: break-word;'>58.5</td><td style='text-align: center; word-wrap: break-word;'>70.0</td><td style='text-align: center; word-wrap: break-word;'>36.9</td><td style='text-align: center; word-wrap: break-word;'>59.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>25.1</td><td style='text-align: center; word-wrap: break-word;'>37.8</td><td style='text-align: center; word-wrap: break-word;'>64.6</td><td style='text-align: center; word-wrap: break-word;'>47.7</td><td style='text-align: center; word-wrap: break-word;'>77.7</td><td style='text-align: center; word-wrap: break-word;'>29.8</td><td style='text-align: center; word-wrap: break-word;'>50.0</td><td style='text-align: center; word-wrap: break-word;'>64.0</td><td style='text-align: center; word-wrap: break-word;'>27.8</td><td style='text-align: center; word-wrap: break-word;'>47.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>48.1</td><td style='text-align: center; word-wrap: break-word;'>58.1</td><td style='text-align: center; word-wrap: break-word;'>73.2</td><td style='text-align: center; word-wrap: break-word;'>65.0</td><td style='text-align: center; word-wrap: break-word;'>90.5</td><td style='text-align: center; word-wrap: break-word;'>37.8</td><td style='text-align: center; word-wrap: break-word;'>60.5</td><td style='text-align: center; word-wrap: break-word;'>72.0</td><td style='text-align: center; word-wrap: break-word;'>38.7</td><td style='text-align: center; word-wrap: break-word;'>60.4</td></tr><tr><td rowspan="3">AdamW</td><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>46.1</td><td style='text-align: center; word-wrap: break-word;'>57.3</td><td style='text-align: center; word-wrap: break-word;'>72.1</td><td style='text-align: center; word-wrap: break-word;'>64.6</td><td style='text-align: center; word-wrap: break-word;'>90.1</td><td style='text-align: center; word-wrap: break-word;'>36.4</td><td style='text-align: center; word-wrap: break-word;'>56.7</td><td style='text-align: center; word-wrap: break-word;'>71.0</td><td style='text-align: center; word-wrap: break-word;'>36.8</td><td style='text-align: center; word-wrap: break-word;'>59.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>25.1</td><td style='text-align: center; word-wrap: break-word;'>36.4</td><td style='text-align: center; word-wrap: break-word;'>64.3</td><td style='text-align: center; word-wrap: break-word;'>46.5</td><td style='text-align: center; word-wrap: break-word;'>78.6</td><td style='text-align: center; word-wrap: break-word;'>31.6</td><td style='text-align: center; word-wrap: break-word;'>52.7</td><td style='text-align: center; word-wrap: break-word;'>68.0</td><td style='text-align: center; word-wrap: break-word;'>27.4</td><td style='text-align: center; word-wrap: break-word;'>47.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>46.5</td><td style='text-align: center; word-wrap: break-word;'>57.0</td><td style='text-align: center; word-wrap: break-word;'>72.4</td><td style='text-align: center; word-wrap: break-word;'>62.5</td><td style='text-align: center; word-wrap: break-word;'>89.9</td><td style='text-align: center; word-wrap: break-word;'>38.0</td><td style='text-align: center; word-wrap: break-word;'>56.8</td><td style='text-align: center; word-wrap: break-word;'>72.0</td><td style='text-align: center; word-wrap: break-word;'>37.2</td><td style='text-align: center; word-wrap: break-word;'>59.2</td></tr></table>

Takeaway. For this Muon-based recipe and shared initialization, the stale-delta distortion persists through full training, and Delta-Matching preserves reference-level model quality. This comparison changes the optimizer for hidden weight matrices; normalization gains, including the QK gains, remain on AdamW.

### C.8 GENERAL CAPABILITIES AFTER CONTEXT EXTENSION

Table 23 reports TriviaQA, MMLU, and CS9 results after context extension, complementing the in-context recall evaluation in Section 4.6. Delta-Matching matches the BF16/FP32 mean MMLU score and achieves a higher mean CS9 score, while TriviaQA remains variable across runs.

<div style="text-align: center;"><div style="text-align: center;">Table 23: General capabilities after context extension from 8K to 64K tokens. Results for the 1.67B GDN/GQA hybrid in Section 4.6. cuDNN/TE FP8 is reported separately for the first and second seeds; other rows report mean  $ \pm $ standard error over two initialization seeds. All scores are percentages. Individual commonsense benchmark accuracies appear in Table 27.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>TriviaQA  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>MMLU  $ \uparrow $</td><td style='text-align: center; word-wrap: break-word;'>CS9  $ \uparrow $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>4.7  $ \pm $ 4.6</td><td style='text-align: center; word-wrap: break-word;'>25.5  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>58.9  $ \pm $ 0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td colspan="3">Training diverged</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>1.2</td><td style='text-align: center; word-wrap: break-word;'>25.8</td><td style='text-align: center; word-wrap: break-word;'>58.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>13.0  $ \pm $ 1.0</td><td style='text-align: center; word-wrap: break-word;'>25.7  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>57.4  $ \pm $ 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>2.9  $ \pm $ 1.6</td><td style='text-align: center; word-wrap: break-word;'>25.5  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>59.9  $ \pm $ 0.0</td></tr></table>

### C.9 COMMONSENSE INDIVIDUAL BENCHMARK ACCURACY

We report accuracies on nine individual commonsense benchmarks. CS9 (Avg) is their unweighted mean. Table 24 reports individual benchmark accuracies for the attention variants in Table 2 (Section 4.3). Table 25 covers the model architectures in Table 3 (Section 4.4), and Table 26 covers the parameter scales in Table 4 (Section 4.5). Table 27 covers the context-extension runs in Table 23 (Section 4.6). Table 28 covers the FP8-linear runs in Table 12 (Appendix C.3).

<div style="text-align: center;"><div style="text-align: center;">Table 24: Commonsense individual benchmark accuracy across attention configurations. Mean  $ \pm $ standard error over two initialization seeds. Scores are percentages; Avg is the unweighted mean of the nine benchmarks. Results correspond to Table 2.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>LAMBADA</td><td style='text-align: center; word-wrap: break-word;'>HellaSwag</td><td style='text-align: center; word-wrap: break-word;'>PIQA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Easy</td><td style='text-align: center; word-wrap: break-word;'>SciQ</td><td style='text-align: center; word-wrap: break-word;'>OpenBookQA</td><td style='text-align: center; word-wrap: break-word;'>WinoGrande</td><td style='text-align: center; word-wrap: break-word;'>COPA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Challenge</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NoPE</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>45.3 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>57.1 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>72.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>63.2 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>88.8 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>37.2 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>56.8 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>68.5 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>36.4 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>58.5 \pm 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>31.6 \pm 4.9</td><td style='text-align: center; word-wrap: break-word;'>44.7 \pm 4.4</td><td style='text-align: center; word-wrap: break-word;'>67.1 \pm 1.6</td><td style='text-align: center; word-wrap: break-word;'>53.8 \pm 3.6</td><td style='text-align: center; word-wrap: break-word;'>82.3 \pm 4.6</td><td style='text-align: center; word-wrap: break-word;'>32.6 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>54.9 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>68.5 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>31.0 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>51.8 \pm 2.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>44.9 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>56.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>72.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>63.8 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>90.0 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>37.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>57.7 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>71.5 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>36.0 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>58.9 \pm 0.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>No QK-norm</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>46.9 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>57.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>72.4 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>65.3 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>89.2 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>36.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>57.2 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>70.5 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>36.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>59.1 \pm 0.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="3">Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>45.7 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>56.9 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>72.8 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>64.1 \pm 2.3</td><td style='text-align: center; word-wrap: break-word;'>89.6 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>36.7 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>58.9 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>69.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>36.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>58.9 \pm 0.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Head dimension = 256</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>45.9 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>57.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>72.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>64.2 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>89.7 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>38.2 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>58.5 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>71.5 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>37.2 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>59.4 \pm 0.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>18.1 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>32.6 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>62.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>42.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>72.4 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>29.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>50.5 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>62.0 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>25.4 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>44.0 \pm 0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>46.6 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>57.3 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>72.4 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>63.8 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>89.5 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>37.3 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>57.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>68.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>36.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>58.9 \pm 0.2</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 25: Commonsense individual benchmark accuracy across model architectures. Results for the 1.67B GDN/MLA and KDA/GQA hybrids in Table 3. Mean  $ \pm $ standard error over two initialization seeds. Scores are percentages; Avg is the unweighted mean of the nine benchmarks.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>LAMBADA</td><td style='text-align: center; word-wrap: break-word;'>HellaSwag</td><td style='text-align: center; word-wrap: break-word;'>PIQA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Easy</td><td style='text-align: center; word-wrap: break-word;'>SciQ</td><td style='text-align: center; word-wrap: break-word;'>OpenBookQA</td><td style='text-align: center; word-wrap: break-word;'>WinoGrande</td><td style='text-align: center; word-wrap: break-word;'>COPA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Challenge</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/MLA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>46.1 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>57.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>72.5 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>64.6 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>89.2 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>37.3 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>58.8 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>70.0 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>36.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>59.2 \pm 0.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>22.1 \pm 3.2</td><td style='text-align: center; word-wrap: break-word;'>34.9 \pm 1.6</td><td style='text-align: center; word-wrap: break-word;'>63.8 \pm 1.4</td><td style='text-align: center; word-wrap: break-word;'>45.9 \pm 2.0</td><td style='text-align: center; word-wrap: break-word;'>74.9 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>31.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>51.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>63.0 \pm 2.0</td><td style='text-align: center; word-wrap: break-word;'>26.9 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>46.0 \pm 1.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>46.1 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>56.9 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>72.8 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>63.7 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>89.5 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>38.0 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>58.4 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>70.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>37.2 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>59.2 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>KDA/GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>47.2 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>58.5 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>73.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>66.1 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>90.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>37.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>58.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>72.5 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>38.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>60.2 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>26.5 \pm 3.8</td><td style='text-align: center; word-wrap: break-word;'>38.6 \pm 3.7</td><td style='text-align: center; word-wrap: break-word;'>65.1 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>49.1 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>79.5 \pm 4.0</td><td style='text-align: center; word-wrap: break-word;'>32.0 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>51.9 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>66.0 \pm 2.0</td><td style='text-align: center; word-wrap: break-word;'>28.0 \pm 1.4</td><td style='text-align: center; word-wrap: break-word;'>48.5 \pm 2.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>47.3 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>58.4 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>73.0 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>65.2 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>90.2 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>37.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>59.7 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>70.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>37.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>60.0 \pm 0.1</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 26: Commonsense individual benchmark accuracy across parameter scales. Mean  $ \pm $ standard error over two initialization seeds. Scores are percentages; Avg is the unweighted mean of the nine benchmarks. Results correspond to Table 4.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>LAMBADA</td><td style='text-align: center; word-wrap: break-word;'>HellaSwag</td><td style='text-align: center; word-wrap: break-word;'>PIQA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Easy</td><td style='text-align: center; word-wrap: break-word;'>SciQ</td><td style='text-align: center; word-wrap: break-word;'>OpenBookQA</td><td style='text-align: center; word-wrap: break-word;'>WinoGrande</td><td style='text-align: center; word-wrap: break-word;'>COPA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Challenge</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td colspan="11">0.569BP parameters</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>39.9 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>49.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>69.7 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>58.1 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>87.2 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>33.3 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>54.0 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>69.0 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>31.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>54.7 \pm 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>39.8 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>49.1 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>70.0 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>58.1 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>84.0 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>33.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>52.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>66.0 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>31.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>53.8 \pm 0.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>39.4 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>50.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>70.3 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>56.3 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>86.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>34.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>54.7 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>68.5 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>31.6 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>54.6 \pm 0.0</td></tr><tr><td colspan="11">5.289B parameters</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>51.6 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>62.7 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>74.5 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>68.4 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>91.0 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>39.1 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>61.8 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>77.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>41.5 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>63.1 \pm 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>20.1 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>35.4 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>64.3 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>44.3 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>73.4 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>32.0 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>50.9 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>61.5 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>26.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>45.4 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>51.2 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>62.5 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>74.4 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>68.0 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>90.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>39.5 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>60.7 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>71.0 \pm 3.0</td><td style='text-align: center; word-wrap: break-word;'>40.6 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>62.0 \pm 0.4</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 27: Commonsense individual benchmark accuracy after context extension from 8K to 64K tokens. Results correspond to Table 23, using the benchmark metrics in Table 1b. cuDNN/TE FP8 is reported separately for the first and second seeds; other rows report mean  $ \pm $ standard error over two initialization seeds. Scores are percentages; Avg is the unweighted mean of the nine benchmarks.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>LAMBADA</td><td style='text-align: center; word-wrap: break-word;'>HellaSwag</td><td style='text-align: center; word-wrap: break-word;'>PIQA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Easy</td><td style='text-align: center; word-wrap: break-word;'>SciQ</td><td style='text-align: center; word-wrap: break-word;'>OpenBookQA</td><td style='text-align: center; word-wrap: break-word;'>WinoGrande</td><td style='text-align: center; word-wrap: break-word;'>COPA</td><td style='text-align: center; word-wrap: break-word;'>ARC-Challenge</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>57.1 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>58.2 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>73.3 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>54.2 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>86.7 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>36.7 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>58.5 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>72.5 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>32.7 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>58.9 \pm 0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="2">Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>55.5</td><td style='text-align: center; word-wrap: break-word;'>56.8</td><td style='text-align: center; word-wrap: break-word;'>72.9</td><td style='text-align: center; word-wrap: break-word;'>57.4</td><td style='text-align: center; word-wrap: break-word;'>85.9</td><td style='text-align: center; word-wrap: break-word;'>38.0</td><td style='text-align: center; word-wrap: break-word;'>59.4</td><td style='text-align: center; word-wrap: break-word;'>70.0</td><td style='text-align: center; word-wrap: break-word;'>33.4</td><td style='text-align: center; word-wrap: break-word;'>58.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 (Stale Delta)</td><td style='text-align: center; word-wrap: break-word;'>53.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>54.2 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>72.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>56.0 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>83.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>36.2 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>57.2 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>71.0 \pm 2.0</td><td style='text-align: center; word-wrap: break-word;'>32.5 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>57.4 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>56.6 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>58.0 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>72.9 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>58.2 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>88.3 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>36.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>58.8 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>75.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>34.5 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>59.9 \pm 0.0</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 28: Commonsense individual benchmark accuracy with FP8 linear layers. Configurations follow Appendix C.3. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages. Avg is the unweighted mean of the nine benchmarks.</div> </div>




| Method | LAMBADA $\uparrow$ | Hella $\uparrow$ | PIQA $\uparrow$ | ARC-e $\uparrow$ | SciQ $\uparrow$ | OBQA $\uparrow$ | Wino $\uparrow$ | COPA $\uparrow$ | ARC-c $\uparrow$ | Avg $\uparrow$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF16/FP32 MP | $45.9 \pm 0.0$ | $57.1 \pm 0.1$ | $72.3 \pm 0.1$ | $64.2 \pm 1.7$ | $89.7 \pm 0.5$ | $38.2 \pm 1.8$ | $58.5 \pm 0.1$ | $71.5 \pm 2.5$ | $37.2 \pm 0.6$ | $59.41 \pm 0.81$ |
| BF16/FP32 MP + FP8 FFN | $46.2 \pm 0.3$ | $57.2 \pm 0.0$ | $73.0 \pm 0.6$ | $64.0 \pm 0.4$ | $89.2 \pm 0.8$ | $37.3 \pm 0.7$ | $57.5 \pm 0.7$ | $73.0 \pm 2.0$ | $36.7 \pm 0.3$ | $59.36 \pm 0.02$ |
| FP8 Attn (Stale Delta) + FP8 FFN | $18.9 \pm 0.8$ | $33.2 \pm 0.3$ | $63.0 \pm 1.4$ | $43.0 \pm 1.0$ | $73.7 \pm 0.4$ | $29.9 \pm 0.5$ | $50.0 \pm 0.5$ | $59.0 \pm 3.0$ | $25.7 \pm 0.9$ | $44.04 \pm 0.55$ |
| Delta-Matching + FP8 FFN | $46.7 \pm 0.1$ | $56.9 \pm 0.2$ | $72.4 \pm 0.3$ | $63.2 \pm 1.3$ | $89.8 \pm 0.6$ | $36.3 \pm 0.3$ | $57.7 \pm 0.6$ | $65.0 \pm 2.0$ | $36.6 \pm 0.0$ | $58.29 \pm 0.51$ |
| Delta-Matching + FP8 FFN + FP8 QKVO | $46.3 \pm 0.3$ | $57.0 \pm 0.1$ | $72.3 \pm 0.1$ | $62.5 \pm 0.6$ | $90.6 \pm 0.4$ | $37.8 \pm 0.4$ | $57.8 \pm 0.9$ | $70.0 \pm 0.0$ | $36.2 \pm 0.5$ | $58.94 \pm 0.02$ |

### C.10 RULER SCORES BY TASK

We provide 13-task RULER breakdowns using the evaluation protocol in Appendix B.5. Table 29 breaks down the FP8 attention comparison in Table 1a (Section 4.2). Table 30 covers the NoPE, no-QK-normalization, and head-dimension-256 variants in Table 2 (Section 4.3). Table 31 covers the model architectures in Table 3 (Section 4.4); and Table 32 covers the parameter scales in Table 4 (Section 4.5). Table 33 breaks down the context-extension results in Table 5 (Section 4.6). Table 34 covers the FP8-linear runs in Table 12 (Appendix C.3). Tables 35 and 36 provide the breakdowns for Tables 18 and 19, respectively, in Appendix C.5. Table 37 covers the Muon and AdamW runs in Table 21 (Appendix C.7.2).

All scores are percentages, with mean  $ \pm $ one standard error across two initialization seeds unless a single seed is shown. Avg is the unweighted mean of the 13 tasks at each context length, computed within each seed before aggregation across seeds. The reported uncertainty reflects variation across seeds, not benchmark sampling. Naive FP8 uses stale delta; the consistent-dO variant is labeled separately. Diverged runs retain the Training diverged designation.

S1, S2, and S3 denote the three single-needle retrieval tasks; MK1, MK2, and MK3 denote the three multi-key tasks; MV and MQ denote multi-value and multi-query retrieval. VT is variable tracking, CWE and FWE are common- and frequent-word extraction, and QA1 and QA2 use SQuAD and HotpotQA, respectively. Each context length is split into two panels covering all 13 tasks and Avg.

<div style="text-align: center;"><div style="text-align: center;">Table 29: Per-task RULER scores for FP8 attention methods. 4K context. Results correspond to Table 1a. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">4K context</td><td rowspan="2">MK1</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>99.6  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>79.5  $ \pm $ 18.7</td><td style='text-align: center; word-wrap: break-word;'>95.3  $ \pm $ 2.9</td><td style='text-align: center; word-wrap: break-word;'>88.2  $ \pm $ 6.0</td><td style='text-align: center; word-wrap: break-word;'>19.6  $ \pm $ 5.6</td><td style='text-align: center; word-wrap: break-word;'>80.1  $ \pm $ 9.8</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.7  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>48.9  $ \pm $ 12.9</td><td style='text-align: center; word-wrap: break-word;'>50.7  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>41.9  $ \pm $ 16.1</td><td style='text-align: center; word-wrap: break-word;'>3.5  $ \pm $ 0.5</td><td style='text-align: center; word-wrap: break-word;'>31.9  $ \pm $ 9.8</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>97.9  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>96.3  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>19.0  $ \pm $ 2.8</td><td style='text-align: center; word-wrap: break-word;'>28.3  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>3.5  $ \pm $ 2.5</td><td style='text-align: center; word-wrap: break-word;'>0.3  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>15.6  $ \pm $ 0.7</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP8 (Consistent dO)</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>83.9  $ \pm $ 8.9</td><td style='text-align: center; word-wrap: break-word;'>90.8  $ \pm $ 6.0</td><td style='text-align: center; word-wrap: break-word;'>49.0  $ \pm $ 33.2</td><td style='text-align: center; word-wrap: break-word;'>10.3  $ \pm $ 7.9</td><td style='text-align: center; word-wrap: break-word;'>66.5  $ \pm $ 2.4</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>85.6  $ \pm $ 2.0</td><td style='text-align: center; word-wrap: break-word;'>93.9  $ \pm $ 1.3</td><td style='text-align: center; word-wrap: break-word;'>72.8  $ \pm $ 9.0</td><td style='text-align: center; word-wrap: break-word;'>24.3  $ \pm $ 4.1</td><td style='text-align: center; word-wrap: break-word;'>83.6  $ \pm $ 4.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">MQ</td><td colspan="3">4K context (continued)</td><td rowspan="2">QA1</td><td rowspan="2">QA2</td><td rowspan="2">Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>72.4 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>2.2 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>52.8 \pm 12.8</td><td style='text-align: center; word-wrap: break-word;'>34.7 \pm 10.1</td><td style='text-align: center; word-wrap: break-word;'>45.5 \pm 4.1</td><td style='text-align: center; word-wrap: break-word;'>29.8 \pm 2.2</td><td style='text-align: center; word-wrap: break-word;'>61.5 \pm 3.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>22.3 \pm 4.2</td><td style='text-align: center; word-wrap: break-word;'>0.7 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>32.6 \pm 7.2</td><td style='text-align: center; word-wrap: break-word;'>24.1 \pm 3.4</td><td style='text-align: center; word-wrap: break-word;'>27.5 \pm 3.9</td><td style='text-align: center; word-wrap: break-word;'>20.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>38.8 \pm 3.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>15.7 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>0.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>15.6 \pm 5.2</td><td style='text-align: center; word-wrap: break-word;'>1.5 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>16.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>12.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>24.8 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP8 (Consistent dO)</td><td style='text-align: center; word-wrap: break-word;'>61.9 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>5.6 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>47.8 \pm 3.6</td><td style='text-align: center; word-wrap: break-word;'>23.1 \pm 13.6</td><td style='text-align: center; word-wrap: break-word;'>41.3 \pm 5.1</td><td style='text-align: center; word-wrap: break-word;'>26.8 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>54.4 \pm 3.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>75.2 \pm 5.1</td><td style='text-align: center; word-wrap: break-word;'>11.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>34.8 \pm 11.1</td><td style='text-align: center; word-wrap: break-word;'>42.3 \pm 13.4</td><td style='text-align: center; word-wrap: break-word;'>43.8 \pm 8.6</td><td style='text-align: center; word-wrap: break-word;'>29.9 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>61.4 \pm 1.2</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 29: Per-task RULER scores for FP8 attention methods (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">8K context</td><td colspan="2">MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td colspan="2">MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>98.9  $ \pm $ 1.1</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>82.8  $ \pm $ 16.4</td><td style='text-align: center; word-wrap: break-word;'>88.4  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>68.7  $ \pm $ 12.1</td><td style='text-align: center; word-wrap: break-word;'>4.8  $ \pm $ 2.4</td><td style='text-align: center; word-wrap: break-word;'>54.5  $ \pm $ 7.1</td><td style='text-align: center; word-wrap: break-word;'>20.3  $ \pm $ 1.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>92.4  $ \pm $ 7.2</td><td style='text-align: center; word-wrap: break-word;'>98.3  $ \pm $ 0.7</td><td style='text-align: center; word-wrap: break-word;'>38.8  $ \pm $ 31.2</td><td style='text-align: center; word-wrap: break-word;'>38.3  $ \pm $ 3.5</td><td style='text-align: center; word-wrap: break-word;'>22.1  $ \pm $ 9.7</td><td style='text-align: center; word-wrap: break-word;'>1.3  $ \pm $ 0.3</td><td style='text-align: center; word-wrap: break-word;'>20.3  $ \pm $ 7.9</td><td style='text-align: center; word-wrap: break-word;'>15.6  $ \pm $ 1.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>75.0  $ \pm $ 20.4</td><td style='text-align: center; word-wrap: break-word;'>88.5  $ \pm $ 2.3</td><td style='text-align: center; word-wrap: break-word;'>7.8  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>26.4  $ \pm $ 0.4</td><td style='text-align: center; word-wrap: break-word;'>1.1  $ \pm $ 0.7</td><td style='text-align: center; word-wrap: break-word;'>0.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>15.9  $ \pm $ 1.2</td><td style='text-align: center; word-wrap: break-word;'>10.0  $ \pm $ 1.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP8 (Consistent dO)</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.7  $ \pm $ 0.1</td><td style='text-align: center; word-wrap: break-word;'>80.3  $ \pm $ 8.9</td><td style='text-align: center; word-wrap: break-word;'>73.0  $ \pm $ 12.4</td><td style='text-align: center; word-wrap: break-word;'>37.9  $ \pm $ 31.3</td><td style='text-align: center; word-wrap: break-word;'>2.0  $ \pm $ 1.6</td><td style='text-align: center; word-wrap: break-word;'>40.0  $ \pm $ 1.7</td><td style='text-align: center; word-wrap: break-word;'>56.8  $ \pm $ 3.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0  $ \pm $ 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.8  $ \pm $ 0.2</td><td style='text-align: center; word-wrap: break-word;'>63.7  $ \pm $ 3.7</td><td style='text-align: center; word-wrap: break-word;'>82.9  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>45.8  $ \pm $ 22.4</td><td style='text-align: center; word-wrap: break-word;'>4.3  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>56.8  $ \pm $ 3.4</td><td style='text-align: center; word-wrap: break-word;'>10.0  $ \pm $ 1.2</td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">MQ</td><td rowspan="2">VT</td><td colspan="2">8K context (continued)</td><td rowspan="2" colspan="2">QAI</td><td rowspan="2">QA2</td><td rowspan="2">Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>56.9 \pm 2.6</td><td style='text-align: center; word-wrap: break-word;'>4.2 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>27.6 \pm 4.9</td><td style='text-align: center; word-wrap: break-word;'>31.1 \pm 11.5</td><td style='text-align: center; word-wrap: break-word;'>35.6 \pm 2.4</td><td style='text-align: center; word-wrap: break-word;'>25.8 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>52.3 \pm 2.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8</td><td style='text-align: center; word-wrap: break-word;'>13.1 \pm 4.3</td><td style='text-align: center; word-wrap: break-word;'>8.9 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>16.1 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>18.7 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>18.6 \pm 2.6</td><td style='text-align: center; word-wrap: break-word;'>16.7 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>31.0 \pm 3.9</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>12.2 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>0.2 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>6.7 \pm 2.7</td><td style='text-align: center; word-wrap: break-word;'>2.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>9.0 \pm 2.6</td><td style='text-align: center; word-wrap: break-word;'>12.2 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>19.8 \pm 2.1</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP8 (Consistent dO)</td><td style='text-align: center; word-wrap: break-word;'>39.5 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>8.8 \pm 7.1</td><td style='text-align: center; word-wrap: break-word;'>12.0 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>13.8 \pm 12.6</td><td style='text-align: center; word-wrap: break-word;'>31.6 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>23.5 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>43.2 \pm 2.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>54.3 \pm 10.0</td><td style='text-align: center; word-wrap: break-word;'>6.3 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>13.0 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>37.6 \pm 7.7</td><td style='text-align: center; word-wrap: break-word;'>30.8 \pm 7.6</td><td style='text-align: center; word-wrap: break-word;'>26.2 \pm 2.4</td><td style='text-align: center; word-wrap: break-word;'>47.8 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 30: Per-task RULER scores across attention configurations. 4K context. Results correspond to Table 2. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>


 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 79.3\pm17.9 $$ 

 $$ 92.9\pm3.3 $$ 

 $$ 63.8\pm7.4 $$ 

 $$ 97.3\pm2.5 $$ 

 $$ 12.8\pm2.2 $$ 

 $$ 59.1\pm26.3 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 56.9\pm3.3 $$ 

 $$ 74.5\pm8.1 $$ 

 $$ 9.1\pm0.9 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 2.6\pm0.0 $$ 

 $$ 76.9\pm7.5 $$ 

 $$ 88.9\pm7.7 $$ 

 $$ 49.5\pm10.7 $$ 

 $$ 40.2\pm14.3 $$ 

 $$ 15.7\pm9.3 $$ 

 $$ 70.3\pm8.3 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 89.0\pm4.2 $$ 

 $$ 91.9\pm1.1 $$ 

 $$ 73.1\pm21.9 $$ 

 $$ 14.2\pm4.4 $$ 

 $$ 72.5\pm0.3 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 92.3\pm5.5 $$ 

 $$ 81.7\pm3.5 $$ 

 $$ 91.9\pm3.1 $$ 

 $$ 35.2\pm15.2 $$ 

 $$ 76.3\pm4.1 $$ 

 $$ 100.0+0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 91.8\pm3.2 $$ 

 $$ \begin{array}{r} 89.6\pm8.4 \end{array} $$ 

 $$ 74.3\pm18.5 $$ 

 $$ 10.3\pm0.9 $$ 

 $$ 93.8\pm3.0 $$ 

 $$ 5.0\pm4.6 $$ 

 $$ 21.1\pm5.5 $$ 

 $$ 18.9\pm9.3 $$ 

 $$ 71.3\pm4.9 $$ 

 $$ 0.9\pm0.5 $$ 

 $$ 0.6\pm0.6 $$ 

 $$ 13.6\pm4.9 $$ 

 $$ \mathbf{1}\mathbf{0}\mathbf{0}.\mathbf{0}\pm\mathbf{0}.\mathbf{0} $$ 

 $$ 100.0\pm0.0 $$ 

 $$ \begin{array}{l} 93.1\pm 0.3 \end{array} $$ 

 $$ 97.2\pm0.0 $$ 

 $$ 87.7\pm6.1 $$ 

 $$ \begin{array}{l} 13.8\pm8.8 \end{array} $$ 

 $$ \delta\circ.1\pm1.3 $$ 

 $$  Avg $$ 

 $$ 73.3\pm1.9 $$ 

 $$ 16.9\pm6.3 $$ 

 $$ 36.5\pm5.7 $$ 

 $$ 39.9\pm4.1 $$ 

 $$ 38.3\pm7.5 $$ 

 $$ 26.4\pm1.0 $$ 

 $$ 33.7\pm9.5 $$ 

 $$ 0.6\pm0.1 $$ 

 $$ 37.4\pm6.1 $$ 

 $$ 17.3\pm10.1 $$ 

 $$ 58.0\pm3.0 $$ 

 $$ 23.0\pm11.4 $$ 

 $$ 19.2\pm3.6 $$ 

 $$ 67.9\pm7.6 $$ 

 $$ 24.2\pm20.9 $$ 

 $$ 38.2\pm2.7 $$ 

 $$ 41.7\pm2.6 $$ 

 $$ 51.8\pm5.2 $$ 

 $$ 45.6\pm1.6 $$ 

 $$ 29.0\pm1.2 $$ 

 $$ 58.6\pm1.1 $$ 

 $$ 66.4\pm0.4 $$ 

 $$ 3.6\pm3.2 $$ 

 $$ 43.6\pm1.3 $$ 

 $$ 37.7\pm1.0 $$ 

 $$ 41.4\pm1.8 $$ 

 $$ 26.8\pm0.2 $$ 

 $$ 58.5\pm1.9 $$ 

 $$ 71.7\pm3.1 $$ 

 $$ 5.5\pm2.4 $$ 

 $$ 37.7\pm10.4 $$ 

 $$ 19.7\pm17.8 $$ 

 $$ 45.2\pm0.4 $$ 

 $$ 29.7\pm0.5 $$ 

 $$ 60.5\pm0.6 $$ 

 $$ 77.8\pm4.0 $$ 

 $$ 11.5+3.7 $$ 

 $$ 36.9+3.1 $$ 

 $$ 37.2\pm4.1 $$ 

 $$ 0.2\pm0.2 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 54.9+2.5 $$ 

 $$ 7.7\pm5.3 $$ 

 $$ 32.3\pm0.3 $$ 

 $$ 62.9\pm1.6 $$ 

 $$ 0.1\pm0.0 $$ 

 $$ 7.6\pm3.2 $$ 

 $$ 14.8\pm9.8 $$ 

 $$ 77.6\pm0.1 $$ 

 $$ 9.7\pm1.1 $$ 

 $$ 11.5\pm0.2 $$ 

 $$ 32.3\pm2.8 $$ 

 $$ 31.6\pm11.0 $$ 

 $$ 45.6\pm4.8 $$ 

 $$ 30.6\pm1.2 $$ 

 $$ 62.3\pm1.2 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 30: Per-task RULER scores across attention configurations (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">8K context</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NoPE</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>82.2 \pm 2.4</td><td style='text-align: center; word-wrap: break-word;'>88.2 \pm 2.6</td><td style='text-align: center; word-wrap: break-word;'>52.5 \pm 6.7</td><td style='text-align: center; word-wrap: break-word;'>4.5 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>54.5 \pm 9.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>98.9 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>78.5 \pm 20.5</td><td style='text-align: center; word-wrap: break-word;'>36.5 \pm 17.9</td><td style='text-align: center; word-wrap: break-word;'>44.4 \pm 8.6</td><td style='text-align: center; word-wrap: break-word;'>6.8 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>0.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>24.2 \pm 0.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>59.9 \pm 17.1</td><td style='text-align: center; word-wrap: break-word;'>85.7 \pm 6.5</td><td style='text-align: center; word-wrap: break-word;'>35.5 \pm 9.3</td><td style='text-align: center; word-wrap: break-word;'>6.9 \pm 4.5</td><td style='text-align: center; word-wrap: break-word;'>59.5 \pm 5.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>No QK-norm</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>98.9 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>80.9 \pm 8.1</td><td style='text-align: center; word-wrap: break-word;'>69.6 \pm 9.4</td><td style='text-align: center; word-wrap: break-word;'>44.0 \pm 26.0</td><td style='text-align: center; word-wrap: break-word;'>2.7 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>53.1 \pm 10.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>94.2 \pm 3.8</td><td style='text-align: center; word-wrap: break-word;'>73.8 \pm 4.2</td><td style='text-align: center; word-wrap: break-word;'>77.8 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>20.8 \pm 11.6</td><td style='text-align: center; word-wrap: break-word;'>47.2 \pm 9.0</td></tr></table>

 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 83.8\pm9.8 $$ 

 $$ \dot{8}3.\dot{4}\pm3.\dot{2} $$ 

 $$ 42.1\pm12.3 $$ 

 $$ 77.3\pm13.5 $$ 

 $$ 5.4\pm3.6 $$ 

 $$ 10.4\pm1.8 $$ 

 $$ 6.3\pm1.7 $$ 

 $$ 14.7\pm2.9 $$ 

 $$ 58.7\pm1.1 $$ 

 $$ 0.2\pm0.0 $$ 

 $$ 11.0\pm2.5 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 84.0\pm7.8 $$ 

 $$ 91.7\pm3.1 $$ 

 $$ 78.6\pm2.6 $$ 

 $$ 6.7\pm4.9 $$ 

 $$ 56.5\pm2.9 $$ 

 $$ 51.1\pm4.4 $$ 

 $$ 17.3\pm7.3 $$ 

 $$ 19.1\pm0.6 $$ 

 $$ 40.2\pm2.7 $$ 

 $$ 30.0\pm7.4 $$ 

 $$ 23.3\pm0.7 $$ 

 $$ 22.5\pm0.9 $$ 

 $$ 1.0\pm0.8 $$ 

 $$ 11.7\pm1.9 $$ 

 $$ 22.7\pm8.4 $$ 

 $$ 17.8\pm9.0 $$ 

 $$ 51.0\pm2.6 $$ 

 $$ 16.0\pm3.2 $$ 

 $$ 17.0\pm14.8 $$ 

 $$ 57.9\pm0.0 $$ 

 $$ 12.4\pm4.9 $$ 

 $$ 50.1\pm5.1 $$ 

 $$ 36.6\pm0.6 $$ 

 $$ 29.3\pm2.7 $$ 

 $$ 49.7\pm1.4 $$ 

 $$ 50.2\pm5.8 $$ 

 $$ 2.3\pm1.1 $$ 

 $$ 40.7\pm12.4 $$ 

 $$ 7.0\pm0.8 $$ 

 $$ 31.5\pm3.5 $$ 

 $$ 23.3\pm0.1 $$ 

 $$ 46.5\pm5.2 $$ 

 $$ 49.4\pm0.4 $$ 

 $$ 2.6\pm1.0 $$ 

 $$ 5.2\pm1.5 $$ 

 $$ 22.7\pm14.4 $$ 

 $$ 33.7\pm0.7 $$ 

 $$ 26.2\pm0.4 $$ 

 $$ 50.3\pm0.4 $$ 

 $$ 58.6\pm0.9 $$ 

 $$ 2.5\pm0.3 $$ 

 $$ \begin{array}{r} 8.8\pm4.2\end{array} $$ 

 $$ 37.7\pm3.7 $$ 

 $$ 44.0\pm3.8 $$ 

 $$ 26.7\pm0.5 $$ 

 $$ 1.1\pm1.1 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 2.9\pm2.1 $$ 

 $$ 51.5\pm3.2 $$ 

 $$ 5.4\pm0.0 $$ 

 $$ 13.7\pm0.5 $$ 

 $$ 12.0\pm5.9 $$ 

 $$ 42.2\pm4.9 $$ 

 $$ 37.0\pm6.4 $$ 

 $$ 7.7\pm0.7 $$ 

 $$ 26.9\pm2.3 $$ 

 $$ 53.9\pm2.9 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 31: Per-task RULER scores across model architectures. 4K context. Results correspond to Table 3. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="3">4K context</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/MLA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 72.8 \pm 11.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 92.0 \pm 2.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 63.3 \pm 14.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.0 \pm 9.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 63.9 \pm 11.1 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 99.9 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 97.7 \pm 2.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 9.5 \pm 1.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 40.5 \pm 7.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 5.3 \pm 4.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.6 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 17.2 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 94.5 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 92.9 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.8 \pm 6.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.7 \pm 6.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 79.1 \pm 7.1 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>KDA/GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 86.0 \pm 1.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 93.2 \pm 4.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 91.5 \pm 4.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 30.9 \pm 7.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 83.0 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 92.7 \pm 7.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 63.7 \pm 36.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 20.3 \pm 20.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.0 \pm 20.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 8.6 \pm 8.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 5.2 \pm 5.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 28.0 \pm 10.1 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 80.7 \pm 10.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 87.0 \pm 5.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 55.7 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.0 \pm 17.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 75.6 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td colspan="9">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GDN/MLA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 69.7 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 2.0 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.5 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 12.0 \pm 6.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 47.8 \pm 5.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 29.5 \pm 3.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.9 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 13.3 \pm 3.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.5 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.1 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 6.1 \pm 5.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.9 \pm 1.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 11.0 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.9 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 77.0 \pm 7.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 14.6 \pm 6.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.3 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.8 \pm 3.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.7 \pm 0.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 31.4 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.4 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>KDA/GQA</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 80.9 \pm 1.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.6 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 50.9 \pm 7.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 30.0 \pm 8.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 52.1 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 30.1 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.6 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 19.3 \pm 15.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.6 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.5 \pm 10.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.9 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.6 \pm 5.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 17.2 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.2 \pm 10.9 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 71.7 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 17.4 \pm 3.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.7 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.3 \pm 2.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.5 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 33.1 \pm 1.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 60.7 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 31: Per-task RULER scores across model architectures (continued). 8K context.</div> </div>


 $$ 100.0\pm0.0 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ \begin{array}{r} 85.1\pm3.1\end{array} $$ 

 $$ 77.0\pm1.8 $$ 

 $$ 52.4\pm10.8 $$ 

 $$ 6.6\pm3.4 $$ 

 $$ 47.6\pm2.4 $$ 

 $$ 84.4\pm13.0 $$ 

 $$ 68.7\pm30.7 $$ 

 $$ 2.8\pm1.8 $$ 

 $$ 32.4\pm10.0 $$ 

 $$ 1.8\pm1.6 $$ 

 $$ 99.8\pm0.2 $$ 

 $$ 0.2\pm0.2 $$ 

 $$ 14.8\pm2.1 $$ 

 $$ 99.7\pm0.1 $$ 

 $$ 87.3\pm1.5 $$ 

 $$ 76.8\pm0.2 $$ 

 $$ 47.9\pm9.7 $$ 

 $$ 8.0\pm4.6 $$ 

 $$ 56.8\pm8.2 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 99.7\pm0.3 $$ 

 $$ 92.4\pm7.6 $$ 

 $$ 70.1\pm16.3 $$ 

 $$ 64.5\pm34.9 $$ 

 $$ 86.4\pm5.0 $$ 

 $$ 27.8\pm27.8 $$ 

 $$ 58.0\pm6.0 $$ 

 $$ 30.9\pm13.5 $$ 

 $$ 14.8\pm8.2 $$ 

 $$ 46.1\pm6.1 $$ 

 $$ 98.0\pm2.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 3.1\pm2.7 $$ 

 $$ 22.8\pm8.0 $$ 

 $$ 1.1\pm1.1 $$ 

 $$ 76.1\pm5.9 $$ 

 $$ 82.4\pm4.2 $$ 

 $$ 41.5\pm10.9 $$ 

 $$ \begin{array}{r} 8.4\pm5.0\end{array} $$ 

 $$ 57.8\pm6.3 $$ 

 $$ 44.1\pm2.1 $$ 

 $$ 1.9\pm1.1 $$ 

 $$ 12.7\pm6.4 $$ 

 $$ 23.2\pm4.9 $$ 

 $$ 38.1\pm2.5 $$ 

 $$ 13.0\pm3.3 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 27.2\pm2.4 $$ 

 $$ 5.1\pm3.1 $$ 

 $$ 0.9\pm0.9 $$ 

 $$ 47.4\pm0.1 $$ 

 $$ 10.5\pm3.1 $$ 

 $$ 10.1\pm2.1 $$ 

 $$ 52.9\pm6.4 $$ 

 $$ 18.9\pm5.3 $$ 

 $$ 23.9\pm3.9 $$ 

 $$ 17.2\pm2.1 $$ 

 $$ 13.9\pm7.9 $$ 

 $$ 38.7\pm0.5 $$ 

 $$ 26.3\pm0.9 $$ 

 $$ 50.0\pm1.7 $$ 

 $$ 51.3\pm1.3 $$ 

 $$ 13.1\pm8.4 $$ 

 $$ 14.0\pm5.0 $$ 

 $$ 17.3\pm12.1 $$ 

 $$ 27.4\pm5.5 $$ 

 $$ 1.5\pm1.5 $$ 

 $$ 41.3+0.5 $$ 

 $$ 5.0\pm0.5 $$ 

 $$ 27.3\pm2.5 $$ 

 $$ 1.6\pm1.5 $$ 

 $$ 14.8\pm5.0 $$ 

 $$ 50.0\pm2.3 $$ 

 $$ 14.9\pm3.1 $$ 

 $$ 54.6\pm6.8 $$ 

 $$ 12.1\pm3.7 $$ 

 $$ 12.8\pm6.9 $$ 

 $$ 44.9\pm2.8 $$ 

 $$ 43.4\pm2.8 $$ 

 $$ 22.9\pm9.2 $$ 

 $$ 27.0\pm0.4 $$ 

 $$ 50.7\pm2.2 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 32: Per-task RULER scores across parameter scales. 4K context. Results correspond to Table 4. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="3">4K context</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.569B</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.0 \pm 6.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 82.8 \pm 1.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.7 \pm 1.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 4.4 \pm 0.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 54.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 93.9 \pm 6.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 56.7 \pm 23.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 92.1 \pm 1.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 40.0 \pm 19.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 6.3 \pm 2.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.5 \pm 14.2 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 41.0 \pm 8.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 81.7 \pm 3.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 3.1 \pm 0.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 53.4 \pm 3.5 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>5.289B</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 83.9 \pm 4.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 94.2 \pm 5.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 81.9 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 38.3 \pm 10.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 56.6 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 90.6 \pm 9.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 82.6 \pm 17.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 8.9 \pm 8.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 39.9 \pm 11.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 1.4 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 1.3 \pm 0.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 19.5 \pm 5.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 77.5 \pm 19.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 98.2 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 89.1 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.5 \pm 0.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 84.2 \pm 9.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td colspan="9">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0.569B</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 58.3 \pm 4.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 1.2 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.2 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 15.6 \pm 3.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 41.1 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.1 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.4 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 57.2 \pm 8.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.5 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.0 \pm 8.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.8 \pm 5.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 40.3 \pm 7.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.9 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 48.7 \pm 1.2 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 52.5 \pm 6.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 1.3 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.9 \pm 8.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.2 \pm 3.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.3 \pm 4.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 26.0 \pm 1.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 46.3 \pm 1.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>5.289B</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 67.2 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 36.9 \pm 20.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 49.9 \pm 7.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 52.2 \pm 4.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 57.2 \pm 0.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.6 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.6 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 6.3 \pm 5.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 0.1 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 11.3 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 9.2 \pm 8.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 20.4 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 12.4 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 23.4 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 84.5 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 29.3 \pm 4.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 55.3 \pm 1.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 62.8 \pm 6.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 49.4 \pm 6.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 33.2 \pm 2.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 69.2 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 32: Per-task RULER scores across parameter scales (continued). 8K context.</div> </div>


 $$ 99.6\pm0.4 $$ 

 $$ 99.2\pm0.6 $$ 

 $$ 10.4\pm0.2 $$ 

 $$ 66.5\pm3.5 $$ 

 $$ 36.2\pm1.8 $$ 

 $$ 1.1\pm1.1 $$ 

 $$ 43.1\pm0.5 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 99.1\pm0.9 $$ 

 $$ 50.6\pm17.6 $$ 

 $$ 79.2\pm5.2 $$ 

 $$ 24.9\pm9.5 $$ 

 $$ 0.9\pm0.3 $$ 

 $$ 98.7\pm1.1 $$ 

 $$ 42.1\pm6.1 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 29.5\pm18.3 $$ 

 $$ 69.8\pm1.6 $$ 

 $$ 26.7\pm0.9 $$ 

 $$ 0.3\pm0.3 $$ 

 $$ 40.3\pm3.6 $$ 

 $$ 99.8\pm0.2 $$ 

 $$ 99.1\pm0.7 $$ 

 $$ 75.2\pm21.0 $$ 

 $$ 79.7\pm1.3 $$ 

 $$ 57.5\pm40.7 $$ 

 $$ 88.5\pm5.7 $$ 

 $$ 1.1\pm1.1 $$ 

 $$ 68.7\pm1.7 $$ 

 $$ 25.5\pm8.7 $$ 

 $$ 16.6\pm9.8 $$ 

 $$ 47.1\pm6.5 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 0.4\pm0.2 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 17.6\pm6.4 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 90.2\pm1.0 $$ 

 $$ 95.5\pm1.1 $$ 

 $$ 73.1\pm11.1 $$ 

 $$ 19.8\pm1.0 $$ 

 $$ 63.0\pm6.0 $$ 

## 8K context (continued)

 $$ 47.5\pm5.1 $$ 

 $$ 2.1\pm1.5 $$ 

 $$ 15.5\pm0.2 $$ 

 $$ 16.2\pm7.5 $$ 

 $$ 40.4\pm4.2 $$ 

 $$ 30.8\pm1.6 $$ 

 $$ 23.4\pm1.8 $$ 

 $$ 0.3\pm0.0 $$ 

 $$ 10.7\pm2.9 $$ 

 $$ 25.4\pm7.5 $$ 

 $$ 37.8\pm0.4 $$ 

 $$ 31.7\pm1.5 $$ 

 $$ 22.6\pm1.6 $$ 

 $$ 2.3\pm0.7 $$ 

 $$ 37.9\pm5.2 $$ 

 $$ 13.0\pm2.1 $$ 

 $$ 40.6\pm1.1 $$ 

 $$ 24.4\pm10.9 $$ 

 $$ 30.6\pm3.4 $$ 

 $$ 22.7\pm0.3 $$ 

 $$ 38.2\pm0.8 $$ 

 $$ 54.1\pm0.8 $$ 

 $$ 20.9\pm18.8 $$ 

 $$ 4.5\pm1.9 $$ 

 $$ 4.8\pm1.4 $$ 

 $$ 37.2\pm5.2 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 48.3\pm2.1 $$ 

 $$ 4.9\pm1.9 $$ 

 $$ 1.9\pm0.9 $$ 

 $$ 10.1\pm0.7 $$ 

 $$ \begin{array}{r} 53.5\pm1.8 \end{array} $$ 

 $$ 58.8\pm1.8 $$ 

 $$ 13.0\pm1.0 $$ 

 $$ 16.2\pm13.1 $$ 

 $$ 15.3\pm0.7 $$ 

 $$ 58.1\pm0.2 $$ 

 $$ 41.6\pm2.2 $$ 

 $$ 16.3\pm5.8 $$ 

 $$ 29.6\pm1.4 $$ 

 $$ 58.6\pm0.1 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 33: Per-task RULER scores after context extension. 4K context. Results correspond to Table 5. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages. cuDNN/TE FP8 is reported separately for each seed, with no standard error.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">4K context</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S1</td><td style='text-align: center; word-wrap: break-word;'>S2</td><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>97.2 \pm 2.4</td><td style='text-align: center; word-wrap: break-word;'>75.0 \pm 7.8</td><td style='text-align: center; word-wrap: break-word;'>81.9 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>60.8 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>65.6 \pm 4.0</td><td style='text-align: center; word-wrap: break-word;'>90.8 \pm 0.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>99.4</td><td style='text-align: center; word-wrap: break-word;'>88.8</td><td style='text-align: center; word-wrap: break-word;'>98.4</td><td style='text-align: center; word-wrap: break-word;'>87.2</td><td style='text-align: center; word-wrap: break-word;'>61.4</td><td style='text-align: center; word-wrap: break-word;'>85.6</td><td style='text-align: center; word-wrap: break-word;'>85.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>92.8 \pm 7.2</td><td style='text-align: center; word-wrap: break-word;'>82.6 \pm 2.4</td><td style='text-align: center; word-wrap: break-word;'>80.1 \pm 11.5</td><td style='text-align: center; word-wrap: break-word;'>77.1 \pm 14.7</td><td style='text-align: center; word-wrap: break-word;'>52.8 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>76.5 \pm 1.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>88.3 \pm 7.5</td><td style='text-align: center; word-wrap: break-word;'>90.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>56.8 \pm 19.0</td><td style='text-align: center; word-wrap: break-word;'>69.7 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>82.3 \pm 6.4</td></tr><tr><td colspan="8">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>80.0 \pm 5.5</td><td style='text-align: center; word-wrap: break-word;'>53.5 \pm 2.9</td><td style='text-align: center; word-wrap: break-word;'>31.2 \pm 5.0</td><td style='text-align: center; word-wrap: break-word;'>56.1 \pm 7.0</td><td style='text-align: center; word-wrap: break-word;'>37.7 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>32.6 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>66.3 \pm 0.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>73.1</td><td style='text-align: center; word-wrap: break-word;'>32.2</td><td style='text-align: center; word-wrap: break-word;'>39.3</td><td style='text-align: center; word-wrap: break-word;'>55.8</td><td style='text-align: center; word-wrap: break-word;'>41.4</td><td style='text-align: center; word-wrap: break-word;'>24.4</td><td style='text-align: center; word-wrap: break-word;'>67.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>74.1 \pm 5.6</td><td style='text-align: center; word-wrap: break-word;'>15.8 \pm 7.2</td><td style='text-align: center; word-wrap: break-word;'>54.6 \pm 12.8</td><td style='text-align: center; word-wrap: break-word;'>45.7 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>34.4 \pm 2.8</td><td style='text-align: center; word-wrap: break-word;'>29.7 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>62.8 \pm 1.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>73.3 \pm 6.3</td><td style='text-align: center; word-wrap: break-word;'>55.7 \pm 5.4</td><td style='text-align: center; word-wrap: break-word;'>37.1 \pm 1.4</td><td style='text-align: center; word-wrap: break-word;'>56.8 \pm 1.9</td><td style='text-align: center; word-wrap: break-word;'>39.1 \pm 7.9</td><td style='text-align: center; word-wrap: break-word;'>29.7 \pm 3.9</td><td style='text-align: center; word-wrap: break-word;'>67.6 \pm 4.4</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 33: Per-task RULER scores after context extension (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">8K context</td><td rowspan="2">MK1</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 99.1 \pm 0.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 75.7 \pm 4.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 74.8 \pm 3.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.8 \pm 4.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.5 \pm 3.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.0 \pm 12.3 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>54.4</td><td style='text-align: center; word-wrap: break-word;'>80.8</td><td style='text-align: center; word-wrap: break-word;'>61.6</td><td style='text-align: center; word-wrap: break-word;'>76.4</td><td style='text-align: center; word-wrap: break-word;'>68.0</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 98.7 \pm 0.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 85.0 \pm 2.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 76.8 \pm 4.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 65.7 \pm 17.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 37.4 \pm 4.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 58.4 \pm 3.8 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 99.9 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 86.1 \pm 6.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 87.6 \pm 1.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.3 \pm 23.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 55.5 \pm 4.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 73.1 \pm 4.4 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td colspan="9">8K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 69.2 \pm 9.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 45.5 \pm 6.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 11.5 \pm 4.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 57.2 \pm 1.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.6 \pm 4.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 31.7 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 59.2 \pm 3.3 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>63.3</td><td style='text-align: center; word-wrap: break-word;'>14.6</td><td style='text-align: center; word-wrap: break-word;'>13.6</td><td style='text-align: center; word-wrap: break-word;'>53.9</td><td style='text-align: center; word-wrap: break-word;'>35.2</td><td style='text-align: center; word-wrap: break-word;'>23.6</td><td style='text-align: center; word-wrap: break-word;'>57.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 59.6 \pm 2.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 13.5 \pm 8.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 25.5 \pm 7.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 51.7 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 31.2 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 27.4 \pm 1.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 56.2 \pm 1.5 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 71.0 \pm 0.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 42.7 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 17.7 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'>$ 62.8 \pm 5.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 37.2 \pm 2.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 30.3 \pm 0.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 62.2 \pm 2.8 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 33: Per-task RULER scores after context extension (continued). 16K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">16K context</td><td rowspan="2" colspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>75.3 \pm 5.5</td><td style='text-align: center; word-wrap: break-word;'>70.5 \pm 3.9</td><td style='text-align: center; word-wrap: break-word;'>44.9 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>49.2 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>55.3 \pm 13.8</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>94.6</td><td style='text-align: center; word-wrap: break-word;'>80.4</td><td style='text-align: center; word-wrap: break-word;'>44.6</td><td style='text-align: center; word-wrap: break-word;'>56.8</td><td style='text-align: center; word-wrap: break-word;'>60.4</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>82.4 \pm 4.0</td><td style='text-align: center; word-wrap: break-word;'>74.7 \pm 2.7</td><td style='text-align: center; word-wrap: break-word;'>45.6 \pm 35.0</td><td style='text-align: center; word-wrap: break-word;'>27.9 \pm 2.9</td><td style='text-align: center; word-wrap: break-word;'>49.2 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>91.0 \pm 5.0</td><td style='text-align: center; word-wrap: break-word;'>81.2 \pm 3.0</td><td style='text-align: center; word-wrap: break-word;'>46.3 \pm 31.9</td><td style='text-align: center; word-wrap: break-word;'>36.0 \pm 9.4</td><td style='text-align: center; word-wrap: break-word;'>60.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">16K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>57.2  $ \pm $ 15.0</td><td style='text-align: center; word-wrap: break-word;'>34.9  $ \pm $ 7.4</td><td style='text-align: center; word-wrap: break-word;'>16.0  $ \pm $ 1.5</td><td style='text-align: center; word-wrap: break-word;'>50.3  $ \pm $ 3.3</td><td style='text-align: center; word-wrap: break-word;'>32.8  $ \pm $ 6.4</td><td style='text-align: center; word-wrap: break-word;'>30.2  $ \pm $ 1.2</td><td style='text-align: center; word-wrap: break-word;'>55.1  $ \pm $ 3.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="5">Training diverged</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>59.6</td><td style='text-align: center; word-wrap: break-word;'>10.2</td><td style='text-align: center; word-wrap: break-word;'>8.5</td><td style='text-align: center; word-wrap: break-word;'>42.5</td><td style='text-align: center; word-wrap: break-word;'>28.8</td><td style='text-align: center; word-wrap: break-word;'>22.2</td><td style='text-align: center; word-wrap: break-word;'>54.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>54.9  $ \pm $ 3.3</td><td style='text-align: center; word-wrap: break-word;'>3.0  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>21.7  $ \pm $ 5.6</td><td style='text-align: center; word-wrap: break-word;'>37.1  $ \pm $ 6.0</td><td style='text-align: center; word-wrap: break-word;'>26.9  $ \pm $ 3.7</td><td style='text-align: center; word-wrap: break-word;'>27.1  $ \pm $ 0.9</td><td style='text-align: center; word-wrap: break-word;'>50.0  $ \pm $ 2.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>60.6  $ \pm $ 2.6</td><td style='text-align: center; word-wrap: break-word;'>17.1  $ \pm $ 12.3</td><td style='text-align: center; word-wrap: break-word;'>14.9  $ \pm $ 3.9</td><td style='text-align: center; word-wrap: break-word;'>49.0  $ \pm $ 2.4</td><td style='text-align: center; word-wrap: break-word;'>32.6  $ \pm $ 3.4</td><td style='text-align: center; word-wrap: break-word;'>31.3  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>55.4  $ \pm $ 1.1</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 33: Per-task RULER scores after context extension (continued). 32K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">32K context</td><td colspan="2">MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td colspan="2">MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 99.4 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 77.6 \pm 0.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 64.2 \pm 11.8 $</td><td style='text-align: center; word-wrap: break-word;'>$ 34.6 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 43.8 \pm 7.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 43.9 \pm 16.3 $</td><td style='text-align: center; word-wrap: break-word;'>$ 43.9 \pm 16.3 $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>99.8</td><td style='text-align: center; word-wrap: break-word;'>79.6</td><td style='text-align: center; word-wrap: break-word;'>67.2</td><td style='text-align: center; word-wrap: break-word;'>38.8</td><td style='text-align: center; word-wrap: break-word;'>26.6</td><td style='text-align: center; word-wrap: break-word;'>57.1</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 99.8 \pm 0.2 $</td><td style='text-align: center; word-wrap: break-word;'>$ 84.9 \pm 2.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 66.2 \pm 1.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 35.9 \pm 24.9 $</td><td style='text-align: center; word-wrap: break-word;'>$ 18.5 \pm 1.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 42.9 \pm 0.6 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>$ 100.0 \pm 0.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 99.9 \pm 0.1 $</td><td style='text-align: center; word-wrap: break-word;'>$ 90.1 \pm 4.7 $</td><td style='text-align: center; word-wrap: break-word;'>$ 75.6 \pm 2.0 $</td><td style='text-align: center; word-wrap: break-word;'>$ 44.5 \pm 33.5 $</td><td style='text-align: center; word-wrap: break-word;'>$ 24.0 \pm 17.4 $</td><td style='text-align: center; word-wrap: break-word;'>$ 49.6 \pm 3.8 $</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">32K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>51.5  $ \pm $ 16.7</td><td style='text-align: center; word-wrap: break-word;'>23.2  $ \pm $ 2.8</td><td style='text-align: center; word-wrap: break-word;'>8.3  $ \pm $ 0.5</td><td style='text-align: center; word-wrap: break-word;'>43.1  $ \pm $ 1.9</td><td style='text-align: center; word-wrap: break-word;'>30.8  $ \pm $ 7.8</td><td style='text-align: center; word-wrap: break-word;'>29.2  $ \pm $ 1.0</td><td style='text-align: center; word-wrap: break-word;'>50.0  $ \pm $ 5.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>52.0</td><td style='text-align: center; word-wrap: break-word;'>7.8</td><td style='text-align: center; word-wrap: break-word;'>2.6</td><td style='text-align: center; word-wrap: break-word;'>48.3</td><td style='text-align: center; word-wrap: break-word;'>23.8</td><td style='text-align: center; word-wrap: break-word;'>21.2</td><td style='text-align: center; word-wrap: break-word;'>48.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>48.1  $ \pm $ 2.1</td><td style='text-align: center; word-wrap: break-word;'>4.5  $ \pm $ 2.8</td><td style='text-align: center; word-wrap: break-word;'>7.9  $ \pm $ 1.0</td><td style='text-align: center; word-wrap: break-word;'>36.0  $ \pm $ 3.4</td><td style='text-align: center; word-wrap: break-word;'>24.9  $ \pm $ 3.9</td><td style='text-align: center; word-wrap: break-word;'>25.2  $ \pm $ 2.6</td><td style='text-align: center; word-wrap: break-word;'>45.8  $ \pm $ 0.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>53.5  $ \pm $ 5.4</td><td style='text-align: center; word-wrap: break-word;'>19.3  $ \pm $ 12.6</td><td style='text-align: center; word-wrap: break-word;'>6.3  $ \pm $ 3.1</td><td style='text-align: center; word-wrap: break-word;'>49.7  $ \pm $ 3.9</td><td style='text-align: center; word-wrap: break-word;'>31.8  $ \pm $ 0.8</td><td style='text-align: center; word-wrap: break-word;'>27.1  $ \pm $ 1.7</td><td style='text-align: center; word-wrap: break-word;'>51.6  $ \pm $ 0.1</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 33: Per-task RULER scores after context extension (continued). 64K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">64K context</td><td colspan="3">MK2</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'>40.8 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>28.7 \pm 4.9</td><td style='text-align: center; word-wrap: break-word;'>37.1 \pm 9.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.2 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>80.6 \pm 7.4</td><td style='text-align: center; word-wrap: break-word;'>57.8 \pm 8.0</td><td style='text-align: center; word-wrap: break-word;'>16.4</td><td style='text-align: center; word-wrap: break-word;'>6.2</td><td style='text-align: center; word-wrap: break-word;'>37.6</td><td style='text-align: center; word-wrap: break-word;'>37.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>88.0</td><td style='text-align: center; word-wrap: break-word;'>71.4</td><td style='text-align: center; word-wrap: break-word;'>68.8</td><td style='text-align: center; word-wrap: break-word;'>19.6 \pm 19.6</td><td style='text-align: center; word-wrap: break-word;'>7.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>41.9 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>41.9 \pm 0.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>99.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>83.9 \pm 5.3</td><td style='text-align: center; word-wrap: break-word;'>83.1 \pm 6.1</td><td style='text-align: center; word-wrap: break-word;'>62.5 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>42.1 \pm 34.3</td><td style='text-align: center; word-wrap: break-word;'>10.5 \pm 9.3</td><td style='text-align: center; word-wrap: break-word;'>37.0 \pm 3.2</td><td style='text-align: center; word-wrap: break-word;'>37.0 \pm 3.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>98.6 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>85.0 \pm 5.6</td><td style='text-align: center; word-wrap: break-word;'>79.9 \pm 7.9</td><td style='text-align: center; word-wrap: break-word;'>73.3 \pm 6.1</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td colspan="9">64K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>45.1 \pm 11.0</td><td style='text-align: center; word-wrap: break-word;'>14.3 \pm 3.9</td><td style='text-align: center; word-wrap: break-word;'>2.0 \pm 0.9</td><td style='text-align: center; word-wrap: break-word;'>42.5 \pm 8.1</td><td style='text-align: center; word-wrap: break-word;'>26.9 \pm 7.7</td><td style='text-align: center; word-wrap: break-word;'>23.5 \pm 2.3</td><td style='text-align: center; word-wrap: break-word;'>46.0 \pm 4.5</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (1st seed)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Training diverged</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>cuDNN/TE FP8 (2nd seed)</td><td style='text-align: center; word-wrap: break-word;'>40.6</td><td style='text-align: center; word-wrap: break-word;'>10.0</td><td style='text-align: center; word-wrap: break-word;'>0.4</td><td style='text-align: center; word-wrap: break-word;'>44.2</td><td style='text-align: center; word-wrap: break-word;'>22.8</td><td style='text-align: center; word-wrap: break-word;'>17.4</td><td style='text-align: center; word-wrap: break-word;'>40.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>45.7 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>8.7 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>1.2 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>22.1 \pm 15.8</td><td style='text-align: center; word-wrap: break-word;'>25.4 \pm 3.6</td><td style='text-align: center; word-wrap: break-word;'>20.0 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>40.1 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>44.0 \pm 3.8</td><td style='text-align: center; word-wrap: break-word;'>17.9 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>1.1 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>48.7 \pm 4.1</td><td style='text-align: center; word-wrap: break-word;'>29.8 \pm 1.4</td><td style='text-align: center; word-wrap: break-word;'>24.5 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>45.6 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 34: Per-task RULER scores with FP8 linear layers. 4K context. Results correspond to Table 12. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages. FFN8 and QKVO8 denote FP8 FFNs and FP8 attention projections, respectively.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">4K context</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S1</td><td style='text-align: center; word-wrap: break-word;'>S2</td><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>91.8 \pm 3.2</td><td style='text-align: center; word-wrap: break-word;'>89.6 \pm 8.4</td><td style='text-align: center; word-wrap: break-word;'>93.8 \pm 3.0</td><td style='text-align: center; word-wrap: break-word;'>21.1 \pm 5.5</td><td style='text-align: center; word-wrap: break-word;'>71.3 \pm 4.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP + FFN8</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>72.9 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>91.9 \pm 3.3</td><td style='text-align: center; word-wrap: break-word;'>89.1 \pm 5.1</td><td style='text-align: center; word-wrap: break-word;'>5.1 \pm 1.9</td><td style='text-align: center; word-wrap: break-word;'>77.6 \pm 11.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 + FFN8</td><td style='text-align: center; word-wrap: break-word;'>86.7 \pm 13.3</td><td style='text-align: center; word-wrap: break-word;'>70.7 \pm 28.3</td><td style='text-align: center; word-wrap: break-word;'>6.4 \pm 6.2</td><td style='text-align: center; word-wrap: break-word;'>24.7 \pm 9.1</td><td style='text-align: center; word-wrap: break-word;'>0.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>0.3 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>14.5 \pm 5.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FFN8</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>97.1 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>94.9 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>77.7 \pm 7.1</td><td style='text-align: center; word-wrap: break-word;'>24.8 \pm 4.6</td><td style='text-align: center; word-wrap: break-word;'>78.9 \pm 15.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FFN8 + QKVO8</td><td style='text-align: center; word-wrap: break-word;'>98.8 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>85.1 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>97.5 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>81.0 \pm 6.6</td><td style='text-align: center; word-wrap: break-word;'>11.1 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>79.2 \pm 1.3</td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>77.8 \pm 4.0</td><td style='text-align: center; word-wrap: break-word;'>11.5 \pm 3.7</td><td style='text-align: center; word-wrap: break-word;'>36.9 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>37.2 \pm 4.1</td><td style='text-align: center; word-wrap: break-word;'>54.9 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>32.3 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>62.94 \pm 1.56</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP + FFN8</td><td style='text-align: center; word-wrap: break-word;'>72.5 \pm 7.1</td><td style='text-align: center; word-wrap: break-word;'>15.6 \pm 3.8</td><td style='text-align: center; word-wrap: break-word;'>25.9 \pm 7.0</td><td style='text-align: center; word-wrap: break-word;'>27.3 \pm 16.8</td><td style='text-align: center; word-wrap: break-word;'>48.7 \pm 1.9</td><td style='text-align: center; word-wrap: break-word;'>30.5 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>58.22 \pm 1.64</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8 + FFN8</td><td style='text-align: center; word-wrap: break-word;'>7.3 \pm 7.3</td><td style='text-align: center; word-wrap: break-word;'>1.0 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>7.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>0.1 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>12.4 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>12.3 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>18.85 \pm 5.67</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FFN8</td><td style='text-align: center; word-wrap: break-word;'>77.8 \pm 3.3</td><td style='text-align: center; word-wrap: break-word;'>11.9 \pm 11.5</td><td style='text-align: center; word-wrap: break-word;'>41.3 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>47.6 \pm 3.5</td><td style='text-align: center; word-wrap: break-word;'>50.1 \pm 1.1</td><td style='text-align: center; word-wrap: break-word;'>31.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>64.11 \pm 3.22</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching + FFN8 + QKVO8</td><td style='text-align: center; word-wrap: break-word;'>75.0 \pm 7.2</td><td style='text-align: center; word-wrap: break-word;'>7.5 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>33.4 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>28.9 \pm 20.1</td><td style='text-align: center; word-wrap: break-word;'>45.8 \pm 4.0</td><td style='text-align: center; word-wrap: break-word;'>30.7 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>59.54 \pm 2.12</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 34: Per-task RULER scores with FP8 linear layers (continued). 8K context.</div> </div>


 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 83.8\pm9.8 $$ 

 $$ 83.4\pm3.2 $$ 

 $$ 77.3\pm13.5 $$ 

 $$ 5.4\pm3.6 $$ 

 $$ 98.8\pm1.2 $$ 

 $$ 99.7\pm0.3 $$ 

 $$ 58.7\pm1.1 $$ 

 $$ 61.3\pm7.3 $$ 

 $$ \begin{array}{r} 81.9\pm3.7\end{array} $$ 

 $$ 70.6\pm5.0 $$ 

 $$ 54.4\pm29.6 $$ 

 $$ 66.0\pm30.0 $$ 

 $$ 2.1\pm0.3 $$ 

 $$ 1.1\pm0.9 $$ 

 $$ 23.6\pm4.0 $$ 

 $$ 55.0\pm13.9 $$ 

 $$ 0.4\pm0.2 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 0.2\pm0.2 $$ 

 $$ 91.5\pm1.7 $$ 

 $$ 86.7\pm1.3 $$ 

 $$ 46.9\pm18.1 $$ 

 $$ 10.9\pm7.8 $$ 

 $$ 5.4\pm0.2 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 98.9\pm1.1 $$ 

 $$ 74.5\pm6.9 $$ 

 $$ 89.8\pm4.8 $$ 

 $$ 70.1\pm1.9 $$ 

 $$ 52.2\pm5.7 $$ 

 $$ 2.7\pm0.3 $$ 

 $$ 2.5\pm0.3 $$ 

 $$ \begin{array}{r} 8.8\pm4.2\end{array} $$ 

 $$ 50.2\pm10.2 $$ 

 $$ 37.7\pm3.7 $$ 

 $$ 44.0\pm3.8 $$ 

 $$ 7.8\pm4.5 $$ 

 $$ 26.7\pm0.5 $$ 

 $$ 52.84\pm2.14 $$ 

 $$ 36.2\pm4.6 $$ 

 $$ 0.0\pm0.0 $$ 

 $$ 3.9+1.3 $$ 

 $$ 38.9\pm1.3 $$ 

 $$ 26.0\pm1.6 $$ 

 $$ 0.2\pm0.2 $$ 

 $$ 49.21+1.95 $$ 

 $$ 7.8\pm0.2 $$ 

 $$ 10.2\pm0.6 $$ 

 $$ 55.3\pm7.2 $$ 

 $$ 9.0\pm8.6 $$ 

 $$ 16.3\pm7.6 $$ 

 $$ 39.8\pm7.6 $$ 

 $$ 39.8\pm0.8 $$ 

 $$ \begin{array}{l} 14.09\pm5.86\\51\quad49\quad10\quad70 \end{array} $$ 

 $$ 26.2\pm0.6 $$ 

 $$ 9.7\pm0.1 $$ 

 $$ 37.3\leq4.0 $$ 

 $$ 27.5\pm0.9 $$ 

 $$ 51.42\pm1.73 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 35: Per-task RULER scores for the pure GQA model. 4K context. Results correspond to Table 18. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>


 $$ 99.9\pm0.1 $$ 

 $$ 98.0\pm1.0 $$ 

 $$ 52.3\pm0.3 $$ 

 $$ 82.6\pm5.4 $$ 

 $$ 58.2\pm14.8 $$ 

 $$ 11.7\pm5.9 $$ 

 $$ 100.0\pm0.0 $$ 

 $$ 98.9\pm0.9 $$ 

 $$ 45.4\pm15.5 $$ 

 $$ 63.2\pm5.4 $$ 

 $$ 78.2\pm5.0 $$ 

 $$ 73.8\pm16.6 $$ 

 $$ 19.1\pm13.9 $$ 

 $$ 54.4\pm10.8 $$ 

 $$ 99.9\pm0.1 $$ 

 $$ 62.6\pm37.4 $$ 

 $$ 74.4\pm18.8 $$ 

 $$ 68.7\pm12.1 $$ 

 $$ 39.0\pm28.0 $$ 

 $$ 7.8\pm1.2 $$ 

 $$ 52.0\pm6.2 $$ 



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">MQ</td><td rowspan="2">VT</td><td colspan="2">4K context (continued)</td><td rowspan="2">FWE</td><td rowspan="2">QA1</td><td rowspan="2">QA2</td><td rowspan="2">Avg</td></tr><tr><td colspan="2">CWE</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>43.5 \pm 10.3</td><td style='text-align: center; word-wrap: break-word;'>2.5 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>45.8 \pm 4.9</td><td style='text-align: center; word-wrap: break-word;'>12.0 \pm 9.2</td><td style='text-align: center; word-wrap: break-word;'>54.5 \pm 1.5</td><td style='text-align: center; word-wrap: break-word;'>30.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>49.0 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>55.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>0.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>41.6 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>13.7 \pm 9.1</td><td style='text-align: center; word-wrap: break-word;'>49.5 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'>28.4 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>52.1 \pm 2.7</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>50.8 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>5.4 \pm 4.2</td><td style='text-align: center; word-wrap: break-word;'>36.2 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>12.8 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>50.9 \pm 2.5</td><td style='text-align: center; word-wrap: break-word;'>29.4 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>45.4 \pm 3.1</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 35: Per-task RULER scores for the pure GQA model (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">8K context</td><td rowspan="2">MK1</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>99.2 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>97.0 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>39.7 \pm 11.1</td><td style='text-align: center; word-wrap: break-word;'>61.2 \pm 13.6</td><td style='text-align: center; word-wrap: break-word;'>23.8 \pm 11.0</td><td style='text-align: center; word-wrap: break-word;'>3.5 \pm 2.7</td><td style='text-align: center; word-wrap: break-word;'>33.7 \pm 12.0</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>99.7 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>66.9 \pm 14.7</td><td style='text-align: center; word-wrap: break-word;'>45.4 \pm 10.8</td><td style='text-align: center; word-wrap: break-word;'>64.2 \pm 0.8</td><td style='text-align: center; word-wrap: break-word;'>61.4 \pm 15.2</td><td style='text-align: center; word-wrap: break-word;'>6.5 \pm 5.5</td><td style='text-align: center; word-wrap: break-word;'>28.0 \pm 4.3</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>99.5 \pm 0.3</td><td style='text-align: center; word-wrap: break-word;'>73.5 \pm 24.5</td><td style='text-align: center; word-wrap: break-word;'>55.7 \pm 13.5</td><td style='text-align: center; word-wrap: break-word;'>59.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>31.3 \pm 19.7</td><td style='text-align: center; word-wrap: break-word;'>5.7 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>31.3 \pm 5.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

 $$  Avg $$ 

 $$ 29.7\pm11.7 $$ 

 $$ 1.4\pm0.2 $$ 

 $$ 19.9\pm3.0 $$ 

 $$ 9.8\pm7.1 $$ 

 $$ 26.8\pm0.6 $$ 

 $$ 37.8\pm5.0 $$ 

 $$ 34.0\pm4.2 $$ 

 $$ 18.4\pm1.5 $$ 

 $$ \mathrm{8.1\pm2.8} $$ 

 $$ 1.3\pm0.7 $$ 

 $$ 37.2\pm3.1 $$ 

 $$ 33.4\pm0.4 $$ 

 $$ 25.1\pm0.1 $$ 

 $$ 33.6\pm2.5 $$ 

 $$ 2.1\pm1.3 $$ 

 $$ 10.1\pm4.7 $$ 

 $$ 37.9\pm0.8 $$ 

 $$ 8.0\pm\pm v $$ 

 $$ 33.9\pm1.5 $$ 

 $$ 24.9\pm0.3 $$ 

 $$ 36.0\pm1.2 $$ 

<div style="text-align: center;"><div style="text-align: center;">Table 36: Per-task RULER scores for the Mamba-2/GQA hybrid. 4K context. Results correspond to Table 19. Mean  $ \pm $ standard error over two initialization seeds; scores are percentages.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td rowspan="2">S1</td><td rowspan="2">S2</td><td colspan="2">4K context</td><td rowspan="2">MK1</td><td rowspan="2">MK2</td><td rowspan="2">MK3</td><td rowspan="2">MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>76.0 \pm 3.0</td><td style='text-align: center; word-wrap: break-word;'>94.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>60.9 \pm 10.7</td><td style='text-align: center; word-wrap: break-word;'>8.3 \pm 2.7</td><td style='text-align: center; word-wrap: break-word;'>81.6 \pm 8.6</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>70.4 \pm 21.2</td><td style='text-align: center; word-wrap: break-word;'>94.7 \pm 2.1</td><td style='text-align: center; word-wrap: break-word;'>79.5 \pm 17.7</td><td style='text-align: center; word-wrap: break-word;'>17.5 \pm 5.5</td><td style='text-align: center; word-wrap: break-word;'>77.9 \pm 18.8</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>74.0 \pm 16.0</td><td style='text-align: center; word-wrap: break-word;'>93.4 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>76.6 \pm 13.4</td><td style='text-align: center; word-wrap: break-word;'>16.1 \pm 7.9</td><td style='text-align: center; word-wrap: break-word;'>72.1 \pm 12.0</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>70.3 \pm 8.5</td><td style='text-align: center; word-wrap: break-word;'>2.6 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>32.3 \pm 7.6</td><td style='text-align: center; word-wrap: break-word;'>19.3 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>50.6 \pm 3.4</td><td style='text-align: center; word-wrap: break-word;'>31.4 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>56.0 \pm 1.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>78.6 \pm 11.7</td><td style='text-align: center; word-wrap: break-word;'>15.7 \pm 12.7</td><td style='text-align: center; word-wrap: break-word;'>53.3 \pm 9.5</td><td style='text-align: center; word-wrap: break-word;'>29.6 \pm 8.7</td><td style='text-align: center; word-wrap: break-word;'>54.2 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>31.3 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>61.8 \pm 0.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>62.6 \pm 19.7</td><td style='text-align: center; word-wrap: break-word;'>14.3 \pm 5.2</td><td style='text-align: center; word-wrap: break-word;'>32.9 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>30.8 \pm 13.9</td><td style='text-align: center; word-wrap: break-word;'>49.5 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>31.6 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>58.0 \pm 1.4</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 36: Per-task RULER scores for the Mamba-2/GQA hybrid (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">8K context</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S1</td><td style='text-align: center; word-wrap: break-word;'>S2</td><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>67.7 \pm 4.7</td><td style='text-align: center; word-wrap: break-word;'>82.6 \pm 9.0</td><td style='text-align: center; word-wrap: break-word;'>17.3 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>1.2 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>66.9 \pm 6.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>99.8 \pm 0.2</td><td style='text-align: center; word-wrap: break-word;'>99.4 \pm 0.6</td><td style='text-align: center; word-wrap: break-word;'>69.6 \pm 1.8</td><td style='text-align: center; word-wrap: break-word;'>80.0 \pm 4.4</td><td style='text-align: center; word-wrap: break-word;'>68.7 \pm 19.9</td><td style='text-align: center; word-wrap: break-word;'>2.5 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>55.7 \pm 0.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0 \pm 0.0</td><td style='text-align: center; word-wrap: break-word;'>99.9 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>77.2 \pm 2.8</td><td style='text-align: center; word-wrap: break-word;'>79.6 \pm 1.6</td><td style='text-align: center; word-wrap: break-word;'>49.4 \pm 20.6</td><td style='text-align: center; word-wrap: break-word;'>4.4 \pm 3.6</td><td style='text-align: center; word-wrap: break-word;'>46.7 \pm 9.2</td></tr><tr><td colspan="8">8K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>56.5 \pm 3.0</td><td style='text-align: center; word-wrap: break-word;'>3.8 \pm 2.8</td><td style='text-align: center; word-wrap: break-word;'>19.3 \pm 2.6</td><td style='text-align: center; word-wrap: break-word;'>25.0 \pm 5.3</td><td style='text-align: center; word-wrap: break-word;'>35.7 \pm 0.5</td><td style='text-align: center; word-wrap: break-word;'>27.5 \pm 1.7</td><td style='text-align: center; word-wrap: break-word;'>46.5 \pm 1.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>48.6 \pm 2.8</td><td style='text-align: center; word-wrap: break-word;'>5.8 \pm 4.5</td><td style='text-align: center; word-wrap: break-word;'>18.2 \pm 0.4</td><td style='text-align: center; word-wrap: break-word;'>25.7 \pm 1.4</td><td style='text-align: center; word-wrap: break-word;'>37.0 \pm 1.2</td><td style='text-align: center; word-wrap: break-word;'>26.2 \pm 1.0</td><td style='text-align: center; word-wrap: break-word;'>49.0 \pm 1.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>47.7 \pm 15.6</td><td style='text-align: center; word-wrap: break-word;'>4.8 \pm 0.7</td><td style='text-align: center; word-wrap: break-word;'>19.1 \pm 0.1</td><td style='text-align: center; word-wrap: break-word;'>31.9 \pm 5.2</td><td style='text-align: center; word-wrap: break-word;'>35.4 \pm 3.4</td><td style='text-align: center; word-wrap: break-word;'>27.3 \pm 1.3</td><td style='text-align: center; word-wrap: break-word;'>48.0 \pm 0.6</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 37: Per-task RULER scores across optimizers. 4K context. Results correspond to the single-initialization runs in Table 21 (Appendix C.7.2). Scores are percentages and carry no across-seed standard errors.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">4K context</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S1</td><td style='text-align: center; word-wrap: break-word;'>S2</td><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Muon</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>85.0</td><td style='text-align: center; word-wrap: break-word;'>92.8</td><td style='text-align: center; word-wrap: break-word;'>91.4</td><td style='text-align: center; word-wrap: break-word;'>27.2</td><td style='text-align: center; word-wrap: break-word;'>75.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>98.6</td><td style='text-align: center; word-wrap: break-word;'>99.8</td><td style='text-align: center; word-wrap: break-word;'>37.6</td><td style='text-align: center; word-wrap: break-word;'>55.4</td><td style='text-align: center; word-wrap: break-word;'>9.6</td><td style='text-align: center; word-wrap: break-word;'>1.4</td><td style='text-align: center; word-wrap: break-word;'>22.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>89.4</td><td style='text-align: center; word-wrap: break-word;'>85.4</td><td style='text-align: center; word-wrap: break-word;'>90.4</td><td style='text-align: center; word-wrap: break-word;'>91.2</td><td style='text-align: center; word-wrap: break-word;'>28.8</td><td style='text-align: center; word-wrap: break-word;'>85.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AdamW</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>60.8</td><td style='text-align: center; word-wrap: break-word;'>98.2</td><td style='text-align: center; word-wrap: break-word;'>94.2</td><td style='text-align: center; word-wrap: break-word;'>25.2</td><td style='text-align: center; word-wrap: break-word;'>89.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>97.8</td><td style='text-align: center; word-wrap: break-word;'>94.2</td><td style='text-align: center; word-wrap: break-word;'>16.2</td><td style='text-align: center; word-wrap: break-word;'>29.2</td><td style='text-align: center; word-wrap: break-word;'>6.0</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>15.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>87.6</td><td style='text-align: center; word-wrap: break-word;'>92.6</td><td style='text-align: center; word-wrap: break-word;'>63.8</td><td style='text-align: center; word-wrap: break-word;'>20.2</td><td style='text-align: center; word-wrap: break-word;'>87.9</td></tr><tr><td colspan="8">4K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Muon</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>77.9</td><td style='text-align: center; word-wrap: break-word;'>25.8</td><td style='text-align: center; word-wrap: break-word;'>33.8</td><td style='text-align: center; word-wrap: break-word;'>22.9</td><td style='text-align: center; word-wrap: break-word;'>44.8</td><td style='text-align: center; word-wrap: break-word;'>29.6</td><td style='text-align: center; word-wrap: break-word;'>62.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>28.6</td><td style='text-align: center; word-wrap: break-word;'>3.0</td><td style='text-align: center; word-wrap: break-word;'>14.5</td><td style='text-align: center; word-wrap: break-word;'>4.9</td><td style='text-align: center; word-wrap: break-word;'>27.8</td><td style='text-align: center; word-wrap: break-word;'>19.0</td><td style='text-align: center; word-wrap: break-word;'>32.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>78.9</td><td style='text-align: center; word-wrap: break-word;'>24.2</td><td style='text-align: center; word-wrap: break-word;'>37.0</td><td style='text-align: center; word-wrap: break-word;'>1.3</td><td style='text-align: center; word-wrap: break-word;'>53.2</td><td style='text-align: center; word-wrap: break-word;'>29.8</td><td style='text-align: center; word-wrap: break-word;'>61.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AdamW</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>75.5</td><td style='text-align: center; word-wrap: break-word;'>3.0</td><td style='text-align: center; word-wrap: break-word;'>65.7</td><td style='text-align: center; word-wrap: break-word;'>44.8</td><td style='text-align: center; word-wrap: break-word;'>49.6</td><td style='text-align: center; word-wrap: break-word;'>32.0</td><td style='text-align: center; word-wrap: break-word;'>64.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>16.7</td><td style='text-align: center; word-wrap: break-word;'>0.6</td><td style='text-align: center; word-wrap: break-word;'>20.8</td><td style='text-align: center; word-wrap: break-word;'>1.8</td><td style='text-align: center; word-wrap: break-word;'>16.2</td><td style='text-align: center; word-wrap: break-word;'>12.0</td><td style='text-align: center; word-wrap: break-word;'>25.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>80.3</td><td style='text-align: center; word-wrap: break-word;'>11.7</td><td style='text-align: center; word-wrap: break-word;'>23.7</td><td style='text-align: center; word-wrap: break-word;'>28.9</td><td style='text-align: center; word-wrap: break-word;'>52.4</td><td style='text-align: center; word-wrap: break-word;'>33.0</td><td style='text-align: center; word-wrap: break-word;'>60.2</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 37: Per-task RULER scores across optimizers (continued). 8K context.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Method</td><td colspan="7">8K context</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>S1</td><td style='text-align: center; word-wrap: break-word;'>S2</td><td style='text-align: center; word-wrap: break-word;'>S3</td><td style='text-align: center; word-wrap: break-word;'>MK1</td><td style='text-align: center; word-wrap: break-word;'>MK2</td><td style='text-align: center; word-wrap: break-word;'>MK3</td><td style='text-align: center; word-wrap: break-word;'>MV</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Muon</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>93.8</td><td style='text-align: center; word-wrap: break-word;'>85.0</td><td style='text-align: center; word-wrap: break-word;'>75.8</td><td style='text-align: center; word-wrap: break-word;'>13.2</td><td style='text-align: center; word-wrap: break-word;'>49.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>97.8</td><td style='text-align: center; word-wrap: break-word;'>93.0</td><td style='text-align: center; word-wrap: break-word;'>5.6</td><td style='text-align: center; word-wrap: break-word;'>48.8</td><td style='text-align: center; word-wrap: break-word;'>1.6</td><td style='text-align: center; word-wrap: break-word;'>0.2</td><td style='text-align: center; word-wrap: break-word;'>24.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>99.4</td><td style='text-align: center; word-wrap: break-word;'>87.6</td><td style='text-align: center; word-wrap: break-word;'>88.0</td><td style='text-align: center; word-wrap: break-word;'>13.4</td><td style='text-align: center; word-wrap: break-word;'>74.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AdamW</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>66.4</td><td style='text-align: center; word-wrap: break-word;'>88.4</td><td style='text-align: center; word-wrap: break-word;'>80.8</td><td style='text-align: center; word-wrap: break-word;'>7.2</td><td style='text-align: center; word-wrap: break-word;'>61.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>95.4</td><td style='text-align: center; word-wrap: break-word;'>90.8</td><td style='text-align: center; word-wrap: break-word;'>7.4</td><td style='text-align: center; word-wrap: break-word;'>26.0</td><td style='text-align: center; word-wrap: break-word;'>1.8</td><td style='text-align: center; word-wrap: break-word;'>0.0</td><td style='text-align: center; word-wrap: break-word;'>14.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>100.0</td><td style='text-align: center; word-wrap: break-word;'>67.4</td><td style='text-align: center; word-wrap: break-word;'>82.0</td><td style='text-align: center; word-wrap: break-word;'>23.4</td><td style='text-align: center; word-wrap: break-word;'>2.2</td><td style='text-align: center; word-wrap: break-word;'>60.2</td></tr><tr><td colspan="8">8K context (continued)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Method</td><td style='text-align: center; word-wrap: break-word;'>MQ</td><td style='text-align: center; word-wrap: break-word;'>VT</td><td style='text-align: center; word-wrap: break-word;'>CWE</td><td style='text-align: center; word-wrap: break-word;'>FWE</td><td style='text-align: center; word-wrap: break-word;'>QA1</td><td style='text-align: center; word-wrap: break-word;'>QA2</td><td style='text-align: center; word-wrap: break-word;'>Avg</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Muon</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>57.8</td><td style='text-align: center; word-wrap: break-word;'>8.9</td><td style='text-align: center; word-wrap: break-word;'>19.8</td><td style='text-align: center; word-wrap: break-word;'>22.3</td><td style='text-align: center; word-wrap: break-word;'>37.0</td><td style='text-align: center; word-wrap: break-word;'>26.6</td><td style='text-align: center; word-wrap: break-word;'>53.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>23.8</td><td style='text-align: center; word-wrap: break-word;'>1.0</td><td style='text-align: center; word-wrap: break-word;'>6.0</td><td style='text-align: center; word-wrap: break-word;'>2.6</td><td style='text-align: center; word-wrap: break-word;'>20.2</td><td style='text-align: center; word-wrap: break-word;'>16.2</td><td style='text-align: center; word-wrap: break-word;'>26.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>60.8</td><td style='text-align: center; word-wrap: break-word;'>9.0</td><td style='text-align: center; word-wrap: break-word;'>23.7</td><td style='text-align: center; word-wrap: break-word;'>39.5</td><td style='text-align: center; word-wrap: break-word;'>39.8</td><td style='text-align: center; word-wrap: break-word;'>28.2</td><td style='text-align: center; word-wrap: break-word;'>58.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AdamW</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16/FP32 MP</td><td style='text-align: center; word-wrap: break-word;'>59.6</td><td style='text-align: center; word-wrap: break-word;'>5.2</td><td style='text-align: center; word-wrap: break-word;'>32.5</td><td style='text-align: center; word-wrap: break-word;'>42.6</td><td style='text-align: center; word-wrap: break-word;'>38.0</td><td style='text-align: center; word-wrap: break-word;'>26.8</td><td style='text-align: center; word-wrap: break-word;'>54.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Naive FP8</td><td style='text-align: center; word-wrap: break-word;'>11.2</td><td style='text-align: center; word-wrap: break-word;'>0.4</td><td style='text-align: center; word-wrap: break-word;'>9.4</td><td style='text-align: center; word-wrap: break-word;'>2.2</td><td style='text-align: center; word-wrap: break-word;'>11.6</td><td style='text-align: center; word-wrap: break-word;'>13.4</td><td style='text-align: center; word-wrap: break-word;'>21.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Delta-Matching (ours)</td><td style='text-align: center; word-wrap: break-word;'>64.3</td><td style='text-align: center; word-wrap: break-word;'>7.2</td><td style='text-align: center; word-wrap: break-word;'>9.4</td><td style='text-align: center; word-wrap: break-word;'>45.3</td><td style='text-align: center; word-wrap: break-word;'>38.4</td><td style='text-align: center; word-wrap: break-word;'>28.6</td><td style='text-align: center; word-wrap: break-word;'>48.3</td></tr></table>

