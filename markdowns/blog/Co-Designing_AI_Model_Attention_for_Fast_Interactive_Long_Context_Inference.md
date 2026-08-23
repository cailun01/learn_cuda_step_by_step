# Co-Designing AI Model Attention for Fast, Interactive Long-Context Inference

Jul 31, 2026 · Nidhi Bhatia, Samkit Jain, Sai Kishan Pampana, Ritika Borkar and Bita Darvish Rouhani

> Source: [https://developer.nvidia.com/blog/co-designing-ai-model-attention-for-fast-interactive-long-context-inference/](https://developer.nvidia.com/blog/co-designing-ai-model-attention-for-fast-interactive-long-context-inference/)  
> Series context: [AI Model Co-Design: Hardware-Friendly LLM Design](https://developer.nvidia.com/blog/ai-model-co-design-hardware-friendly-llm-design/)  
> Note: Figures 1–7 are hosted on the NVIDIA blog; open the Source link above to view them (local CDN fetch was blocked from this environment).

## AI-generated summary

* Dense attention performance is governed by group size (query heads per KV head), head dimension, and sequence length, each affecting prefill (compute-bound) and decode (memory-bound) phases differently; arithmetic intensity and GEMM shape analysis reveal that decode efficiency scales with group size, while prefill is dominated by sequence length.
* For optimal inference throughput and GPU utilization on NVIDIA hardware, set group size ($G$) high for decode, use head dimensions of 128 or 256 to match GPU tile and memory alignment, and minimize effective KV state via cache compression, sparse/sliding-window attention, or hybrid architectures (e.g., NVIDIA Nemotron 3).
* Parallelism strategies should be dictated by KV head count: tensor parallelism (TP) must not exceed KV heads (KH) to avoid KV duplication, and models with few KV heads should employ Attention Data Parallelism (ADP), KV Parallelism (KVP), or hybrid approaches (Wide EP, Helix Parallelism) as implemented in TensorRT-LLM.

---

As agentic and long-context workloads become common, the context lengths increase and attention consumes a larger share of inference time (Figure 1). Because attention now dominates that cost, how it is designed—not just how it is implemented—increasingly determines a model’s inference performance. Shaping model architecture around how GPUs execute it is the premise of AI model co-design. For a discussion of how model design choices impact both throughput and interactivity without sacrificing accuracy, see the previous post, [AI Model Co-Design: Hardware-Friendly LLM Design](https://developer.nvidia.com/blog/ai-model-co-design-hardware-friendly-llm-design/). 

This post examines how group size (query heads per KV head), head dimension, and sequence length shape the performance of dense attention, where every query attends to all keys and values along the sequence length. We distill that analysis, together with how attention is parallelized across GPUs, into four practical guidelines: a co-design checklist that helps model developers raise inference throughput and interactivity on NVIDIA GPUs. Stay tuned for a post covering sparse attention. 

*Figure 1. DeepSeek-R1 prefill time breakdown at 4K, 32K, and 128K context lengths, where the attention share rises from 18% to 85%*

Every analysis is grounded in two sources: analytical formulas from GEMM-shape arithmetic, and measured data from prefill and decode kernels with FP8 for both attention compute and the KV cache. 

| **Abbreviation** | **Definition**                                                          |
| ---------------- | ----------------------------------------------------------------------- |
| PB               | Prefill batch size                                                      |
| DB               | Decode batch size                                                       |
| QH               | Number of query heads                                                   |
| KH               | Number of KV heads (KH = QH for MHA, KH = QH/G for GQA, KH = 1 for MQA) |
| $G$              | Group size = QH/KH (query heads sharing one KV head)                    |
| Hsz              | Head dimension (typically 64, 128, or 256)                              |
| ISL              | Input sequence length (query tokens in prefill)                         |
| KVSL             | Average KV cache sequence length in a decode iteration                  |

*Table 1. Notations used in the equations featured in this post* 

## How are prefill and decode two different problems? 

Prefill processes the full prompt in parallel, producing large GEMM-M (= ISL × $G$) matmuls that are compute-bound. Without speculative decoding, decode generates one token at a time, producing small GEMM-M (= $G$) matmuls and becoming memory-bound by KV cache reads from high-bandwidth memory (HBM). 

Speculative decoding increases GEMM-M and can shift decode toward compute-bound. Because the query lengths, KV access, and bottleneck differ for prefill and decode (Table 2), each parameter is analyzed separately for each phase. 

| | **Prefill**      | **Decode**                 |                             |
| ------------------ | -------------------------- | --------------------------- |
| Query length       | Full input (ISL tokens)    | 1 token                     |
| KV context         | Prompt (ISL tokens)        | Full KV cache (KVSL tokens) |
| Attention GEMM-M   | ISL × $G$ (large)      | $G$ (small)             |
| Primary bottleneck | Compute (matmul + softmax) | HBM bandwidth (memory)      |

*Table 2. Prefill and decode differ in query length, KV context, attention GEMM-M, and primary bottleneck*

Note: With prefix caching, common in agentic and multiturn apps, a new turn may have a short ISL while attending to a large prefix cache. With a short ISL but long prefix cache, prefill behaves like decode.

## How arithmetic intensity governs compute- versus memory-bound behavior

The roofline bounds GPU performance by compute and bandwidth ceilings, as previously explained. Arithmetic intensity determines which binds (Equation 1): 

$$
\mathrm{Arithmetic\ Intensity} = \frac{\mathrm{Total\ FLOPs}}{\mathrm{Total\ bytes\ accessed}}
$$

The _ridge point_ marks the transition from memory-bound to compute-bound. Prefill lies well above it and is compute-bound, while decode lies below it and is memory-bound (Figure 2). Speculative decoding raises decode arithmetic intensity and can move it toward the ridge. 

*Figure 2. Roofline model showing decode on the memory-bound ramp and prefill on the compute-bound plateau* 

## How does the FlashAttention kernel compute attention on GPU? 

FlashAttention computes attention without materializing the full attention matrix. It streams tiles of $Q$, $K$, and $V$ from HBM to on-chip SRAM and fuses three steps into one pass: 

* First, batched matmul (BMM1) scores queries against keys
* Second, online softmax normalizes the scores using a running max and sum
* Third, second batched matmul (BMM2) weights the values

The BMMs run on Tensor Cores while the softmax exponentials run on special-function units. The BMM shapes drive the arithmetic intensity analysis that follows. 

*Figure 3. FlashAttention kernel with BMM1 and BMM2 on Tensor Cores and fused online softmax on special-function units. Image adapted from FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*

## GEMM shapes 

Attention performance follows from the shapes of its two matmuls. Table 3 lists the per-phase (Batch, M, N, K) dimensions of BMM1 and BMM2. 

| **BMM** | **Phase** | **Batch** | **M** | **N** | **K** | **Meaning** |
| ------- | --------- | --------- | ----- | ----- | ----- | ----------- |
| BMM1 | Prefill | PB × KH | ISL × $G$ | ISL | Hsz | Q · Kᵀ: score queries against keys |
| BMM1 | Decode | DB × KH | 1 × $G$ | KVSL | Hsz | |
| BMM2 | Prefill | PB × KH | ISL × $G$ | Hsz | ISL | Weights · V: aggregate values |
| BMM2 | Decode | DB × KH | 1 × $G$ | Hsz | KVSL | |

*Table 3. GEMM (Batch, M, N, K) shapes for BMM1 and BMM2*

For decode, GEMM-M = $G$, usually 8-16, far below a GPU tile-M of 64 or 128, limiting parallel work per tile. Larger $G$ loads less KV per token and amortizes each load across more query heads, improving utilization. The next section quantifies this effect. 

## Group size 

Group size ($G$) is the number of query heads that share one KV head. MHA has $G$ = 1, GQA has $G$ = 4, 8, 16, …, and MQA has $G$ = QH. 

Arithmetic intensity as a function of $G$. In the following formulas, “Bytes” refers to HBM bytes moved. For simplicity, assume 1 byte per element (that is, FP8 KV cache). 

### Prefill 

As $G$ grows, the 1/$G$ vanishes and arithmetic intensity approaches 2 × ISL. At ISL = 32K, raising $G$ from 8 to 16 improves arithmetic intensity by under 6%. In other words, prefill is dominated by ISL, not $G$. Figure 4 confirms this, varying $G$ from 1 (MHA) to 64 (MQA) changes prefill runtime by under 1%. Equations 2, 3, and 4:

$$
\begin{aligned}
\mathrm{FLOPs} &= 4 \times \mathrm{PB} \times \mathrm{QH} \times \mathrm{ISL}^{2} \times \mathrm{Hsz} \quad (\text{constant in } G) \\
\mathrm{Bytes} &= 2 \times \mathrm{PB} \times \mathrm{KH} \times \mathrm{Hsz} \times \mathrm{ISL} \times (G + 1) \\
\mathrm{AI} &= \frac{2 G \cdot \mathrm{ISL}}{G + 1} = \frac{2\,\mathrm{ISL}}{1 + 1/G} \rightarrow 2\,\mathrm{ISL} \quad (G \rightarrow \infty)
\end{aligned}
$$

### Decode (GEMM-M = $G$)

Doubling $G$ doubles decode arithmetic intensity. Raising $G$ from 1 to 8 gives an 8x gain by reducing memory traffic and improving GPU compute utilization. It is independent of KVSL: arithmetic intensity stays near 2 × $G$, so decode remains memory-bound unless $G$ is very large. Models such as NVIDIA Nemotron 3 adopted GQA with two KV heads, which makes decode more efficient. Equations 5, 6, and 7:

$$
\begin{aligned}
\mathrm{FLOPs} &= 4 \times \mathrm{DB} \times \mathrm{QH} \times \mathrm{KVSL} \times \mathrm{Hsz} \quad (\text{constant in } G) \\
\mathrm{Bytes} &= 2 \times \mathrm{DB} \times \mathrm{KH} \times \mathrm{Hsz} \times (G + \mathrm{KVSL}) \\
\mathrm{AI} &= \frac{2 G \cdot \mathrm{KVSL}}{G + \mathrm{KVSL}} \approx 2G \quad (\mathrm{KVSL} \gg G)
\end{aligned}
$$

Figure 4 shows decode runtime falls about 2x per doubling of $G$ because halving the KV heads halves the data loaded per token. Beyond $G$ = 16, the KVSL = 32K curve flattens. Its per-step kernel is small enough that two costs dominate: fixed setup and post-processing overhead, and the flash-decoding reduction from splitting KV across SMs to stay parallel with few KV heads. The longer KVSL = 128K kernel better amortizes these costs and continues tracking the 2x trend. 

Note: Speculative decoding raises effective GEMM-M to (1+$D$) × $G$, where $D$ is the number of draft tokens. Once large enough to fill compute tiles, decode moves toward compute-bound. 

*Figure 4. Normalized runtime versus $G$ (QH=64, Hsz=128, PB=1, DB=8; prefill ISL and decode KVSL as 32K and 128K). Prefill is flat in $G$ (compute-bound); decode falls ~2x per doubling of $G$ (memory-bound), from MHA ($G$=1) to MQA ($G$=64)*

**Guideline 1:** Choose $G$ for decode efficiency and push it high. Prefill runtime is flat in $G$, while decode arithmetic intensity ≈ 2 × $G$, so higher $G$ improves decode speed and GPU utilization. Speculative decoding is another lever to boost performance at a given $G$.

## Head dimension 

Unlike group size, head dimension (Hsz) does not affect arithmetic intensity. Doubling Hsz doubles both FLOPs (Equations 2 and 5) and bytes (Equations 3 and 6), leaving their ratio unchanged. Yet Figure 5 shows runtime increasing with Hsz because attention kernels perform three types of work that scale differently with Hsz. 

* **Matmul:** Grows with Hsz, but in aligned steps. The previous post recommends model dimensions that are multiples of 128 to align with GPU tile sizes and cache-line widths. A partially filled tile costs as much as a full tile, so Hsz = 64 pays for 128. Hsz ≥ 512 pushes close to the tensor memory (TMEM) capacity limit. That makes 128 and 256 the efficient choices.
* **Memory** (the KV state): Also grows with Hsz. Since the GPU moves data in 128-byte units, memory access, like matmul, is most efficient when Hsz is multiple of 128.
* **Softmax** is different: Its cost is independent of Hsz because it operates on attention-score matrix (query tokens × keys), which has no head dimension. Equations 8 and 9:

$$
Softmax ops (prefill) ≈ PB × QH × ISL²  \\
Softmax ops (decode) ≈ DB × QH × KVSL
$$

The balance between these determines Hsz cost in each phase (Figure 5).   

*Figure 5. Normalized runtime versus Hsz (QH=64, $G$=32, PB=1, DB=8; prefill ISL and decode KVSL as 32K and 128K). Runtime rises with Hsz* 

Prefill is compute-bound (matmul plus softmax). As Hsz grows, matmul FLOPs grow while softmax stays fixed. If prefill were pure matmul, doubling Hsz would double runtime; but the fixed softmax does not scale, so runtime rises less than Hsz does. Figure 5 confirms this: prefill climbs with Hsz but slower than Hsz grows. A wider Hsz amortizes softmax, shifting more kernel time to matmul and making prefill less softmax-bound. 

Decode is memory-bound (streaming the KV cache). Larger Hsz increases KV bytes per token (Equation 6), so runtime should scale with Hsz. Figure 5 confirms this, though slightly sublinearly because setup, post-processing, and flash-decoding reduction overheads don’t scale with Hsz and weigh more on the shorter KVSL = 32K kernel. 

**Guideline 2**: Use Hsz of 128 or 256. Hsz doesn’t change arithmetic intensity but must align with the hardware. Typically, Hsz = 64 still pays for a 128-wide tile, while Hsz ≥ 512 pushes close to the TMEM capacity limit. That makes 128 and 256 the sweet spot. 

## Sequence length 

Sequence length (ISL / KVSL) affects prefill and decode differently, because it enters each phase through a different variable: prefill processes all ISL input tokens together, while each decode step reads a KV cache of length KVSL. The two therefore scale at different rates (Figure 6). 

### Prefill scales quadratically 

Prefill performs ISL² work (every token attends to every token), while KV traffic grows only proportional to ISL (Eq. 2, 3). Arithmetic intensity therefore rises linearly with ISL, keeping prefill well above the ridge point and compute-bound. Doubling ISL should roughly quadruple runtime (Figure 6). At short ISL, scaling is below 4x because fixed setup and post-processing overheads dominate; quadratic scaling appears once ISL is large enough to amortize them. 

### Decode scales linearly 

Each step reads the full KV cache to generate one token, so bytes grow with KVSL while per-step work remains small (Equations 5 and 6). Arithmetic intensity stays near 2 × $G$, well below the ridge point, so decode remains memory-bound at all lengths. Doubling KVSL should double runtime, which Figure 6 confirms. At short KVSL, scaling is below 2x because setup, post-processing, and flash-decoding reduction overheads don’t scale with KVSL. Their share shrinks as KVSL grows. 

*Figure 6. Normalized runtime versus sequence length (QH=64, $G$=32, Hsz=256, PB=1, DB=8). Prefill scales as O(n²) with ISL; decode as O(n) with KVSL; both scale below the ideal rate at short lengths*

**Guideline 3**: Reduce effective KV state where possible. The use case sets sequence length, but the cost is asymmetric: prefill grows as ISL², while decode grows linearly with KVSL. Reduce effective KV state through KV-cache compression, sparse or sliding-window attention, or hybrid model architectures (like Nemotron 3) where only some layers carry the growing global KV state. 

## Tensor parallelism splits attention heads across GPUs 

Tensor parallelism (TP) splits the attention heads across GPUs, giving each GPU QH/TP query heads and KH/TP KV heads. It shards heads, not tokens. In Table 3, only the batch dimension, containing KH/TP, shrinks; the per-GPU GEMM shape and arithmetic intensity remain unchanged. 

TP has a practical limit: KV heads must divide evenly across GPUs. Once TP > KH, a group’s query heads span multiple ranks, each requiring a copy of the shared KV head. This duplicates KV state, adding memory and bandwidth overhead without benefit (Figure 7). Thus, keep TP ≤ KH so each GPU owns at least one complete group: one KV head and its $G$ query heads. 

Models with few KV heads (Nemotron 3 with two, for example), quickly exhaust TP because the cache cannot be sharded below one KV head per GPU without duplication. Attention must then scale differently: Attention Data Parallelism (ADP) shards requests, while KV Parallelism (KVP) shards long-sequence KV caches across GPUs. The FFN scales separately with Expert Parallelism (EP). 

TensorRT-LLM combines these as Wide EP (ADP for attention plus EP for the FFN), and Helix Parallelism (KVP for attention plus EP for the FFN). In both cases, KH determines efficient scaling. 

*Figure 7. Attention sharding strategies: when TP > KH, the KV cache is duplicated, adding memory and bandwidth overhead*

**Guideline 4**: Let KH determine the parallelism strategy. Keep TP ≤ KH so each GPU has a full KV head. Models with few KV heads (MQA with 1, or GQA with 2) exhaust TP quickly and are better served by ADP or KVP for attention plus EP for the MoE FFN (implemented as Wide EP and Helix Parallelism in TensorRT-LLM). 

## Get started co-designing AI model attention

Use the four guidelines summarized below as a model design checklist to get started co-designing AI model attention. These choices can improve GPU utilization, inference speed, throughput, and interactivity on the same hardware. 

* **Guideline 1**: Choose the group size ($G$) for decode and push it high. Prefill is not sensitive to group size.
* **Guideline 2**: Use a head dimension (Hsz) = 128 or 256 to align with the GPU tiles and 128-byte transfers while staying within TMEM budget. A larger head also hides softmax in prefill.
* **Guideline 3**: Reduce effective KV state through KV-cache compression, sparse or sliding-window attention, or hybrid models.
* **Guideline 4**: Match parallelism to KV head count (KH). Keep TP ≤ KH and scale a few KH models with Wide EP and Helix Parallelism.

## Acknowledgments 

_This post is an NVIDIA cross-team effort. We are grateful to Timmy Liu, Jatin Mitra, Tiyasa Mitra, Bhargava Gopireddy, Brian Pharris, Julien Demouth, and Eduardo Alvarez for their help._

---

## About the authors

- **Nidhi Bhatia** — Senior AI/ML engineer at NVIDIA; model–hardware co-design for generative AI inference.
- **Samkit Jain** — Senior deep learning performance architect at NVIDIA; generative AI inference performance and energy efficiency.
- **Sai Kishan Pampana** — Senior deep learning performance architect at NVIDIA; attention primitives (GQA, MLA, GDN, etc.).
- **Ritika Borkar** — Principal architect / senior manager at NVIDIA; model–hardware co-design; MLCommons board.
- **Bita Darvish Rouhani** — Senior distinguished engineer / manager at NVIDIA; algorithms–software–hardware co-design for cost-optimized generative AI inference; formerly co-founded OCP MX at Microsoft.
