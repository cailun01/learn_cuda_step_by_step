# The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch

Zejian Wang $ ^{*} $

wangzejian@kuaishou.com

KlingAI Research

Shanghai, China

Yubin Wang

wangyubin05@kuaishou.com

KlingAI Research

Beijing, China

Zhikang Mo

mozhikang@kuaishou.com

KlingAI Research

Shanghai, China

Yifan Zhao

zhaoyifan14@kuaishou.com

KlingAI Research

Shanghai, China

Chenhao Guan $ ^{*} $

guanchenhao@kuaishou.com

KlingAI Research

Shanghai, China

Zhuoru Ma

mazhuoru@kuaishou.com

KlingAI Research

Shanghai, China

Yiqiao Liao $ ^{\dagger} $ liaoyiqiao@kling.ai KlingAI Research Beijing, China

Kaihui Ren $ ^{*} $

renkaihui@kuaishou.com

KlingAI Research

Beijing, China

Xiaoling Zhou $ ^{*} $

zhouxiaoling03@kuaishou.com

KlingAI Research

Beijing, China

Yufeng Li

liyufeng06@kuaishou.com

KlingAI Research

Shanghai, China

Lin Zhang

zhanglin22@kuaishou.com

KlingAI Research

Shanghai, China

Jihu Guo $ ^{*} $

guojihu@kuaishou.com

KlingAI Research

Shanghai, China

Yingtong Xiong

xiongyingtong@kuaishou.com

KlingAI Research

Shanghai, China

Chengru Song $ ^{\dagger} $

songchengru@kuaishou.com

KlingAI Research

Beijing, China

## Abstract

Fully Sharded Data Parallelism (FSDP2) maintains parameters and gradients as per-parameter tensors, whereas its collective path operates on flat, rank-major buffers. Converting between these layouts copies all-gather outputs into parameter storage and packs gradients into full-group fp32 buffers. Layout conversion alone accounts for 6.4% of step time in Llama-3.1 70B training at 8K tokens per GPU. Communication kernels impose a second cost: a default NCCL reduce-scatter can slow a concurrent GEMM that would otherwise complete in a single wave by 69%.

We present TIDE, a set of zero-copy collectives built on public NCCL 2.31+ APIs. TIDE preserves FSDP2's per-parameter storage and compute kernels while folding layout placement into collective addressing. TIDE-AG delivers shards directly to parameter storage using NVSwitch multicast and paced recursive-doubling RDMA, with no SMs used for transport or placement. TIDE-RS consumes per-parameter bf16 gradients directly and reduces them into fp32 shards—a mixed-precision mode that NCCL does not provide—using copy engines and short-lived thread blocks (CTAs) for node-local accumulation and NVSwitch for cross-node reduction. A two-phase pipeline separates gradient reads from network progress; Slot-Reuse optionally stages gradients in vacated all-gather slots.

On 64 GPUs, TIDE reduces step time by up to 27.1% relative to Stock FSDP2 and 6.0% relative to FSDP2+SymmMem across Llama-3.1 70B, Wan2.2, and Qwen3-30B-A3B. It reduces reduce-scatter SM time by factors of 12.5–14.5 and cuts interference with concurrent compute by up to an order of magnitude. Its reduce-scatter buffer remains nearly constant from 16 to 64 GPUs at a fixed per-GPU output size, and its peak memory is up to 4.7 GiB below FSDP2+SymmMem's and, with Slot-Reuse on Wan2.2, below Stock FSDP2's.

### Keywords

distributed training, fully sharded data parallelism, collective communication, tensor layout, communication-computation overlap

## 1 Introduction

Fully Sharded Data Parallelism (FSDP2 [21, 51]), rooted in ZeRO-3 [35], is the workhorse paradigm for training dense and Mixture-of-Experts (MoE) foundation models [9, 20, 34] across hundreds to thousands of GPUs [17, 33]. FSDP2 shards parameters, gradients, and optimizer states across N data-parallel ranks, rebuilds each layer's parameters with an all-gather (AG), and aggregates its gradients with a reduce-scatter (RS).

<div style="text-align: center;"><div style="text-align: center;">Table 1: Design space of fully sharded communication subsystems.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Dimension</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem [32]</td><td style='text-align: center; word-wrap: break-word;'>Flat-Buffer FSDP [23, 45]</td><td style='text-align: center; word-wrap: break-word;'>PACE [27]</td><td style='text-align: center; word-wrap: break-word;'>TIDE (Ours)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Preserves DTensor storage</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>No (flat/uneven)</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>Yes</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG direct landing</td><td style='text-align: center; word-wrap: break-word;'>No</td><td style='text-align: center; word-wrap: break-word;'>No</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>Yes $ ^{\ddagger} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS input preparation</td><td style='text-align: center; word-wrap: break-word;'>Full-group pack</td><td style='text-align: center; word-wrap: break-word;'>Full-group pack</td><td style='text-align: center; word-wrap: break-word;'>Fused wgrad / copy</td><td style='text-align: center; word-wrap: break-word;'>SM staging / cast</td><td style='text-align: center; word-wrap: break-word;'>In-Place Read $ ^{\dagger} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG SM budget</td><td style='text-align: center; word-wrap: break-word;'>16-32</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>/</td><td style='text-align: center; word-wrap: break-word;'>0-1</td><td style='text-align: center; word-wrap: break-word;'>0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS SM budget</td><td style='text-align: center; word-wrap: break-word;'>16-32</td><td style='text-align: center; word-wrap: break-word;'>$ \approx 13 $</td><td style='text-align: center; word-wrap: break-word;'>/</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>8 $ ^{\S} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Extra buffer footprint</td><td style='text-align: center; word-wrap: break-word;'>3NS</td><td style='text-align: center; word-wrap: break-word;'>3NS private</td><td style='text-align: center; word-wrap: break-word;'>$ \Theta (NS) $</td><td style='text-align: center; word-wrap: break-word;'>2NS + rings</td><td style='text-align: center; word-wrap: break-word;'>$ \approx 1.1NS $</td></tr></table>

"/inherits the configured NCCL CTA budget. Buffer footprints are large-scale bf16/fp32 terms, with NS denoting one unsharded bf16 group; see Section 5.4.

Mixed-precision AG retains the fp32→bf16 cast. Slot-Reuse copies gradients into the vacated AG slot. TIDE uses short-lived sum and landing CTAs with tunable budgets; see Sections 2.2 and 6.3.

Wire speed is not end-to-end efficiency. Well-tuned large-message collectives approach link bandwidth on NVSwitch nodes with rail-aligned RoCEv2 or InfiniBand NICs, yet FSDP2 pays for more than wire time. Its model view is per-parameter: P independently shaped tensors, each with a persistent dimension-0 DTensor shard [4, 30]. Its collective path is rank-major and flat: NCCL sees contiguous buffers ordered by rank, and our target configurations reduce gradients in fp32. Translating between the two layouts and sharing SMs and HBM with the model cost three measurable forms of overhead (Figure 1, Section 2):

(1) Layout conversion and packing. Stock FSDP2 copies each rank-major all-gather output into per-parameter storage and packs bf16 gradients into a transient full-group fp32 buffer before each reduce-scatter, so each group's parameters and gradients briefly exist twice, and the copies take 0.33 s of each Llama-3.1 70B step at 8K tokens/GPU.

(2) SM wave quantization. Small-M GEMMs in MoE layers and narrow projections often finish in one wave of thread-block clusters. A reduce-scatter that stays resident for the whole transfer pushes part of that wave into a second one: NCCL's default reduce-scatter slows such a GEMM by 69%, and its symmetric-memory variant by 11% at the median.

(3) HBM direction contention. Per byte served, remote service reads and switch-reduction reads slow co-running memory-bound kernels  $ 2.2-4\times $ more than inbound copy-engine writes, depending on the clock regime (Section 2.4).

This overhead scales with sharded parameter bytes, whereas useful compute scales with activated parameters times tokens per GPU:

 $$  Recoverable~FSDP~Overhead~Fraction\propto\frac{\Psi_{total}}{\Psi_{active}\cdot T_{tok/gpu}}, $$ 

where  $ \Psi_{\text{total}} $ is the sharded parameter volume,  $ \Psi_{\text{active}} $ is the activated parameter count per token, and  $ T_{\text{tok/gpu}} $ is the per-GPU token budget per step. The overhead therefore grows under strong scaling, sequence parallelism, and sparse MoE routing ( $ \Psi_{\text{total}} \gg \Psi_{\text{active}} $). On dense Llama-3.1 70B, TIDE's absolute saving over Stock FSDP2 stays at 0.51–0.54 s from 16K to 32K tokens/GPU, so its relative reduction falls from 6.1% to 3.1% (Figure 8a).

Why existing approaches fall short. Existing systems fix one side of the problem or change FSDP2's storage contract (Table 1). PyTorch's symmetric-memory FSDP2 path [26, 32] removes all-gather transport SMs but keeps rank-major outputs, full-group gradient packing, and 13 reduce-scatter CTAs. AMD MORI [1] lands all-gather data directly within one node; PACE [27] extends direct placement to reduce-scatter but stages and converts its multi-tensor input in a 32-CTA SM ring. Megatron-FSDP [23] and veScale-FSDP [45] avoid packing by replacing per-parameter storage with persistent flat windows. Among the systems considered, none consumes per-parameter tensors directly across nodes, keeps fp32 reduction, and moves transport off SMs while leaving FSDP2's storage intact.

Our approach and contributions. Layout conversion in FSDP2 is a collective problem, not a copy problem. When the collective itself reads every tensor where the model stores it and delivers every result to its final address—with copy engines, RDMA, and NVSwitch moving the bytes and SMs performing only short-lived fp32 accumulation—the layout copies, the packing buffers, and most of the SM interference disappear together. TIDE builds such collectives on public NCCL 2.31+ APIs (Figure 2). They are zero copy in a precise sense: FSDP2's layout copies (all-gather copy-in and copy-out, and reduce-scatter packing) and their full-group buffers are gone; only required dtype casts, bounded multi-node staging, and an optional memory-saving gradient copy remain. The design also frees memory: all-gather slots double as parameter storage and, optionally, as reduce-scatter input. This paper makes three contributions:

- Zero-copy collectives (Sections 2 to 4): TIDE-AG and TIDE-RS consume FSDP2's per-parameter tensors without packing. TIDE-AG uses no SMs: copy engines multicast shards through NVSwitch, and paced recursive-doubling RDMA carries them across nodes. TIDE-RS reduces bf16 gradients into fp32 shards, a mixed-precision mode that NCCL lacks. Copy engines push slices to their owners, short-lived TMA CTAs sum them into fp32 node partials, and Latin-square placement lets the destination NVSwitch sum up to L nodes' partials in one reduction.

- Pipelining, memory, and runtime (Sections 5 and 6): A two-phase pipeline separates gradient reads from network progress. In-Place mode reads gradients where autograd leaves them and runs the next all-gather early; Slot-Reuse mode copies them into a vacated all-gather slot and frees their storage. For 64 nodes, the analysis in Section 5.4 bounds the live bytes during a layer's backward at 3.72NS (In-Place) and 2.29NS (Slot-Reuse), versus FSDP2's 4NS; TIDE's measured peak memory (Section 7.2) is up to 4.7 GiB below FSDP2+SymmMem's and, with Slot-Reuse, below Stock FSDP2's on Wan2.2. A topology-scoped rail communicator keeps connection, memory, submission, and SM costs bounded at scale.

• Evaluation (Section 7): On 64 GPUs, TIDE is the fastest system at every measured point across Llama-3.1 70B, Wan2.2, and Qwen3-30B-A3B, reducing step time by up to 27.1% relative to Stock FSDP2 and 6.0% relative to FSDP2+SymmMem. Training-shape replays attribute the gains to zero-SM all-gather and 12.5-14.5× less reduce-scatter SM time.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_0/imgs/img_in_chart_box_656_662_866_802.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A44Z%2F-1%2F%2Fec82a088a20c2a29dc011700ac99011afd8604a070bd5eb753016e779fa99749" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_0/imgs/img_in_chart_box_656_809_880_950.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A44Z%2F-1%2F%2Fbceab6a3f321297139fda3d1cd1ae604a9237790ee20b50a83511bb931a96bb7" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_0/imgs/img_in_chart_box_894_663_1088_803.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A45Z%2F-1%2F%2F37c6aa6e0a066602b5a947def8098042ce6bef83e501a8b4d9aa18150d118c1d" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_0/imgs/img_in_chart_box_889_807_1088_923.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A45Z%2F-1%2F%2F20ac302d4958e395ddd95ebd0485a3bd05fd5138b30d7d990a7c618b1cb39da1" alt="Image" width="16%" /></div>


— SM kernel ☐ temporary buffer — copy engine / RDMA

<div style="text-align: center;"><div style="text-align: center;">Figure 1: FSDP2's contract boundary for one parameter group (3 parameters, N = 4 ranks, shard size S; tile color marks the owning rank, and colored lines trace rank 1's pieces). Stock FSDP2 converts layouts with SM kernels and temporary buffers; TIDE writes each piece once, at its final address.</div> </div>

## 2 Motivation and Design Principles

Table 2 summarizes the notation used throughout the paper.

<div style="text-align: center;"><div style="text-align: center;">Table 2: Notation.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Symbol</td><td style='text-align: center; word-wrap: break-word;'>Meaning</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ M, L, N = ML $</td><td style='text-align: center; word-wrap: break-word;'>nodes, GPUs per NVSwitch domain, ranks</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ r = nL + l $</td><td style='text-align: center; word-wrap: break-word;'>node-major rank of local GPU l on node n</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ P, p $</td><td style='text-align: center; word-wrap: break-word;'>parameters in an FSDP2 group, parameter index</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ R_p, K_p $</td><td style='text-align: center; word-wrap: break-word;'>padded per-rank rows and row length of p</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ s_p, o_p $</td><td style='text-align: center; word-wrap: break-word;'>per-rank shard bytes and prefix offset of p</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ S, NS $</td><td style='text-align: center; word-wrap: break-word;'>per-rank packed shard bytes; unsharded group bytes</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ S_{fp32} $</td><td style='text-align: center; word-wrap: break-word;'>per-rank fp32 reduce-scatter output, 2S</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ B_{pack} $</td><td style='text-align: center; word-wrap: break-word;'>FSDP2&#x27;s packed fp32 reduce-scatter input</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ k $</td><td style='text-align: center; word-wrap: break-word;'>maximum concurrent rail transfers per round</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ W_{wave}, W $</td><td style='text-align: center; word-wrap: break-word;'>contributors per wave, number of waves</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ n_{out} $</td><td style='text-align: center; word-wrap: break-word;'>outbox blocks per bank</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ n_{stg} $</td><td style='text-align: center; word-wrap: break-word;'>local bf16 staging slots</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ n_{par} $</td><td style='text-align: center; word-wrap: break-word;'>inbox buffer generations (1 or 2)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ n_{part} $</td><td style='text-align: center; word-wrap: break-word;'>sub-slice passes per reduce-scatter</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ n_{ctx} $</td><td style='text-align: center; word-wrap: break-word;'>RMA contexts per communicator</td></tr></table>

### 2.1 The Layout Mismatch in FSDP2

Consider a cluster of $M$ nodes with $L$ GPUs per NVSwitch domain and $N = ML$ total ranks. We use node-major rank $r = nL + l$ for $n \in [0, M)$ and $l \in [0, L)$. An FSDP2 parameter group (FSDPParamGroup) manages $P$ parameters sharded along dimension 0. Logically reshape parameter $p \in [0, P)$ as $(D_p, K_p)$, where $D_p$ is its dimension-0 extent and $K_p$ is the product of its trailing dimensions. Its padded per-rank row count is $R_p = [D_p/N]$, shard byte size is $s_p = R_p K_p b_{\text{ag}}$ (where $b_{\text{ag}} \in \{2, 4\}$ is the all-gather item size), prefix byte offset is $o_p = \sum_{i < p} s_i$, and total packed shard size is $S = \sum_{p=0}^{P-1} s_p$.

The forward/recompute all-gather boundary. Stock FSDP2's foreach_all_gather packs (and, under mixed precision, casts to bf16) the rank's P shards into an S-byte send buffer. The rank-major all-gather output places rank r's shard of parameter p at byte offset rS + o_p, but compute kernels need each unsharded parameter as a contiguous ( $ D_p, K_p $) view, so that slice must land at the parameter-major landing offset

 $$ \begin{array}{c} Landing(p,r)\;=\;o_{p} N+rs_{p}.\end{array} $$ 

FSDP2 bridges the two with split_with_sizes_copy on the compute stream right before the layer runs: 2NS bytes of HBM traffic on the critical path, with both NS-byte buffers live.

The backward reduce-scatter boundary. After a layer’s backward pass, autograd leaves P unsharded gradients  $ G_P^{(u)} $ (typically bf16) on each source rank  $ u \in [0, N) $. Let  $ b_{\text{grad}} \in \{2, 4\} $ be the gradient item size and  $ S_{\text{grad}} = b_{\text{grad}} \sum_P R_P K_P $ the packed per-rank gradient shard size. Destination rank  $ r $ owns rows  $ \mathcal{I}_{P,r} = [r R_P, (r + 1) R_P] $ of each  $ G_P^{(u)} $ (rows past  $ D_P $ are zero). Because ncclReduceScatter reduces one rank-major buffer in its own datatype and our target configurations reduce in fp32, stock FSDP2 calls torch. _chunk_cat on the compute stream to slice, zero-pad, upcast, and pack all gradients into a transient fp32 buffer of

 $$ B_{pack}=4\sum_{p=0}^{P-1}NR_{p}K_{p}=\frac{4}{b_{grad}}NS_{grad} $$ 

bytes (2NS $ _{grad} $ for bf16 gradients) before the reduce-scatter can begin. Both copy kernels also wait on the compute stream for a host-to-device (H2D) copy of their address and size tables. This metadata copy is serialized with activation-prefetch H2D transfers and can therefore wait behind a much larger transfer, resulting in head-of-line blocking.

The two boundaries are inverse layout transformations that leave the mathematical collective unchanged. TIDE removes both by making placement part of the collective address map.

### 2.2 SM Wave Quantization

FSDP inserts collectives around every layer and overlaps them with neighboring compute on side streams, which provide concurrency but not isolation: SM-based communication kernels compete with model kernels for SMs, registers, and shared memory. High-throughput CUTLASS/CuTe tensor-memory-accelerator (TMA) GEMMs use over 200 KB of shared memory per thread block (CTA), so at most one CTA fits on each of the  $ N_{SM} = 148 $ SMs.

These GEMMs also launch CTAs as thread-block clusters, which the hardware co-schedules within one GPU processing cluster (GPC) [25]. A GPU therefore offers only  $ n_{slot} $ slots for clusters of a given size and footprint. With  $ n_{gemm} $ GEMM clusters and  $ n_{blk} $ slots blocked by resident communication CTAs, a first-order model predicts

 $$ T_{\mathrm{g e m m}}\approx\left\lceil\frac{n_{\mathrm{g e m m}}}{n_{\mathrm{s l o t}}-n_{\mathrm{b l k}}}\right\rceil T_{\mathrm{w a v e}}, $$ 

where  $ T_{wave} $ is the duration of one isolated wave [22]. A clustered communication kernel blocks at least one slot per cluster; single CTAs block none when they land outside the GEMM's slots and up to one each when they spread across GPCs.

Consider a small-M GEMM (256×8192×8192), as in MoE experts or narrow projections at small token counts. Its 128 CTAs form  $ n_{gemm} = 32 $ four-CTA clusters, and each CTA's 213 KB of shared memory and 255 registers per thread fill an SM. The GPU holds  $ n_{slot} = 33 $ such clusters, so the GEMM runs in one wave with one spare slot and 16 SMs outside any slot (Figure 3a). NCCL 2.31 launches four-CTA clusters by default; its 32 MiB reduce-scatter on 8 nodes runs 16 CTAs, whose four clusters take the spare slot and three GEMM slots. The 12 displaced GEMM CTAs run as a second wave (Figure 3b), slowing the GEMM by 69%. Capping NCCL at 8 CTAs still blocks two slots (67.8%). With cluster size 1, the eight CTAs fit outside the GEMM's slots (6.3%; Figure 4), but in the same runs the reduce-scatter takes 13.0 ms, about twice as long as TIDE's.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_3/imgs/img_in_image_box_112_172_1110_448.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A52Z%2F-1%2F%2Fb51fff8d87e023cf68907d6b0867b90fc85d0838ae87ae394e0d588c397b6ad0" alt="Image" width="81%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2: TIDE's collective paths (two nodes; four of eight GPUs shown). (a) All-gather: local multicast ①, rail RDMA ②, destination multicast ③. (b) Reduce-scatter: copy-engine staging ④, TMA fp32 sums ⑤, rail RDMA ⑥, NVSwitch reduction ⑦.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_3/imgs/img_in_chart_box_106_538_584_731.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A53Z%2F-1%2F%2F9750f150c568a81649b137dddf3953981b657926d0825ce09f3b33d7bec91d3b" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3: SM wave quantization for the  $ 256 \times 8192 \times 8192 $ GEMM (schematic; slot counts and CTA displacement measured with an SM-id probe, Table 5). Each  $ 2 \times 2 $ block is a slot for one four-CTA cluster; the bottom row holds the spare slot and the 16 SMs outside any slot.</div> </div>


We verify this accounting with an SM-id probe: a kernel with the GEMM's cluster shape and per-CTA footprint whose CTAs record their SM id and entry and exit timestamps. The measured occupancy is 33 clusters. During a 32 MiB reduce-scatter, default NCCL's four clusters push exactly the predicted 12 probe CTAs into a second wave in 64% of the probe windows (Stock FSDP2: 65%); capping NCCL at 8 CTAs pushes 4, and a 4-CTA cap and both TIDE configurations push none (Table 5).

Placement determines which kernels displace a wave; residence time determines how often. NCCL's ring and symmetric-memory reduce-scatter kernels stay resident for the whole transfer, polling peer progress, so every overlapping GEMM pays. Placement also separates the two NCCL kernels: the symmetric-memory kernel is resident just as long—its CTAs appear in over 90% of probe windows—yet displaces almost no GEMM CTA, because its 13 CTAs land on the SMs outside the GEMM's cluster slots. Its 11% one-wave slowdown is therefore not wave quantization but the HBM direction cost of switch-reduction reads (Section 2.4). A spin kernel that holds its CTAs for the whole GEMM shows the cost of residence: with its CTAs spread across GPCs, 8 single CTAs slow the GEMM by 66% and 20 by 271% (Figure 4). TIDE's 16 sum and 4 landing CTAs each live 0.2–0.4 ms and are resident for about a third of a reduce-scatter; together they slow the GEMM by less than 5%. A grouped GEMM

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//db485e37-872a-4d6a-97d4-57cc0d0aa02c/markdown_3/imgs/img_in_chart_box_648_542_1112_789.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A53Z%2F-1%2F%2Fbf71a1b6665c19fe4984b9b5d574efcaaa6aea88912d283453854b5b08c70120" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4: Slowdown of the  $ 256 \times 8192 \times 8192 $ GEMM versus communication CTAs at a fixed SM clock. Lines: spin kernels resident for the whole GEMM. Markers: 32 MiB reduce-scatter on 8 nodes (64-GPU median), with TIDE's short-lived CTAs at their peak count (labels: sum + landing CTAs; 16+4 is the training configuration); runs separate from Table 4.</div> </div>


that fills every SM (Qwen3-30B-A3B experts, 128 groups of 512 rows) has no spare capacity: every NCCL and symmetric-memory reduce-scatter we measured slows it by about 70%, even with cluster size 1 or a 4-CTA cap, whereas TIDE's training configuration slows it by about 5%.

Table 4 and Figure 11 show the resulting trade-off. Default NCCL finishes the reduce-scatter in 6.75 ms but slows the GEMM by 69.0%; capping it at 4 CTAs, one cluster in the spare slot, cuts the slowdown to 2.7% but stretches the reduce-scatter to 26.35 ms. TIDE's training configuration matches that 2.9% while finishing in 6.96 ms, faster than default NCCL: rather than capping an SM collective, it moves transport and peer waiting off SMs and spends its CTA budget only on local fp32 accumulation and landing.

Stream priority cannot clear the way either: CUDA does not preempt resident CTAs, so a high-priority kernel waits for a persistent GEMM to retire its CTAs. GEMMs built on Cluster Launch Control [24] admit it within two tile boundaries, which suits short-lived CTAs (Appendix B).

<div style="text-align: center;"><div style="text-align: center;">Table 3: HBM interference by traffic direction.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'></td><td colspan="2">Served traffic (GB/s)</td><td colspan="2">Victim slowdown</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Initiator</td><td style='text-align: center; word-wrap: break-word;'>Pull</td><td style='text-align: center; word-wrap: break-word;'>Push</td><td style='text-align: center; word-wrap: break-word;'>Pull</td><td style='text-align: center; word-wrap: break-word;'>Push</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SM</td><td style='text-align: center; word-wrap: break-word;'>788</td><td style='text-align: center; word-wrap: break-word;'>721</td><td style='text-align: center; word-wrap: break-word;'>46.7%</td><td style='text-align: center; word-wrap: break-word;'>12.1%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Copy engine</td><td style='text-align: center; word-wrap: break-word;'>838</td><td style='text-align: center; word-wrap: break-word;'>798</td><td style='text-align: center; word-wrap: break-word;'>43.9%</td><td style='text-align: center; word-wrap: break-word;'>11.0%</td></tr></table>

GPUs 1–7 of one NVSwitch node drive traffic at GPU 0, which runs a 256 MiB memory-bound victim. Slowdown: median victim kernel time during 10 s of traffic relative to the pre- and post-traffic baselines.

### 2.3 Limits of Symmetric Input Windows

NVSwitch reduces in the switch via PTX multimem. ld_reduce [24], so one might place unsharded gradients in a symmetric window and let each owner reduce the L = 8 local copies with a 2-CTA kernel. With per-parameter bf16 gradients and fp32 reduction, this fails either way:

(1) A bf16 window breaks fp32 semantics. The acc::f32. bf16x2 form of multimem. ld_reduce accumulates in fp32 but returns bf16x2, so every node partial is rounded to bf16 before cross-node accumulation, and small contributions can be lost as M grows.

(2) An fp32 window is prohibitive. multimem.ld_reduce. add.v4.f32 needs fp32 inputs: a persistent 2NS-byte symmetric allocation per active group (2× the unsharded bf16 group), plus either rewriting every gradient-producing kernel to write fp32 into window offsets or an SM cast-pack pass that reintroduces the traffic, SMs, and buffers TIDE removes.

TIDE instead consumes FSDP2's native bf16 gradients, stages bounded chunks, and accumulates once in fp32 locally.

### 2.4 The HBM Direction Tax

Even with an fp32 window, traffic direction matters: per byte served, remote service reads disrupt compute 2.2-4× more than inbound copy-engine writes, depending on the clock regime. In a 2×2 matrix of initiator (SM or copy engine) and direction (pull or push), GPUs 1-7 generate traffic against GPU 0 while it runs a 256 MiB bf16 memory-bound victim (Table 3).

Normalized by served bandwidth, pulls slow the victim by 5.2–5.9% per 100 GB/s and pushes by 1.4–1.7%. The asymmetry is not a power-cap artifact: at a fixed 1200 MHz SM clock, pulls cost 4.46 (SM) and 3.81 (copy engine) versus 2.04 and 1.21% per 100 GB/s for pushes, a 2.2–3.2× per-byte gap. Across the two clock regimes, a pull therefore costs 2.2–4× as much per byte as a push, and we quote this range rather than a single factor. A real 2-CTA switch-reduction collective slows the same victim by 27%, TIDE-RS by 2.6%. L2-resident victims (32–64 MiB) slow by at most 3.4%, so the cost is HBM contention, not L2 eviction. DRAM counters show no extra bytes, consistent with interleaved service reads lowering DRAM efficiency while inbound writes are coalesced before writeback.

Architectural synthesis. These findings shape TIDE-RS’s two levels (Figure 2b). Within a node, copy engines push unreduced bf16 gradients  $ \textcircled{4} $—half the bytes, in the low-interference direction—into small staging chunks, and 4–16 TMA CTAs  $ \textcircled{5} $ accumulate the  $ 8 \rightarrow 1 $ sum in fp32. Across nodes, each node contributes one 4-byte fp32 partial per element instead of eight 2-byte values ( $ 4 \times $ less input); partials arrive over rail RDMA  $ \textcircled{6} $, and multimem. ld_reduce. add. v4. f32  $ \textcircled{7} $ lets 1-4 landing CTAs fold up to 8 nodes per wave in fp32. Switch reads thus see only the  $ 4 \times $ smaller partial stream.

### 2.5 Design Requirements and Scope

TIDE targets six requirements:

- G1 (Preserve the FSDP2 contract): per-parameter dimension-0 DTensor shards, fp32 reduction, and unmodified compute kernels.

- G2 (Placement, not packing): land all-gather shards in parameter-major storage and consume per-parameter gradients directly, keeping only required dtype casts.

- G3 (Bound SM interference): no SMs for all-gather, and a reduce-scatter CTA budget independent of node count, with no peer polling on SMs in the default path.

- G4 (Scale across nodes):  $ O(\log M) $ all-gather rounds, about  $ O(M/k) $ wave-aligned reduce-scatter rounds with k concurrent rail transfers each, and rail communicators over M rather than N ranks.

- G5 (Bounded memory): no persistent full-group fp32 window, a closed-form memory model, and two time-memory modes.

G6 (Public NCCL APIs): public NCCL 2.31+ APIs only; unsupported groups fall back to stock collectives.

TIDE targets PyTorch 2.13, dimension-0 sharding, node-major deployments with up to eight GPUs per NVSwitch domain, rail-aligned RDMA NICs, NVSwitch multimem, and compute capability  $ \geq $ 9.0 with at least 207 KB of shared memory per block. It does not yet support CUDA-graph capture or asynchronous unshard; groups outside these contracts, including those with more than 256 trainable parameters, fall back to stock collectives.

## 3 TIDE-AG: Layout-Aware All-Gather

TIDE-AG makes parameter-major storage the final collective output: multi-node shards may transit a bounded receive stage, but FSDP2 never sees a rank-major buffer or performs copy-out. A copy engine multicasts each shard through NVSwitch into every local GPU ①, local GPU l forwards it over rail l ②, and a copy engine on each receiving node multicasts it into place ③ (Figure 2a). The final landing resides in an NCCL symmetric arena.

### 3.1 In-Place Shards and Paced Doubling

In-place shard adoption vs. mixed-precision cast. When a group's sharded dtype matches the all-gather dtype (e.g., bf16), TIDE reserves a persistent S-byte resident-shard region for it in the symmetric arena. At the first forward pass, the adapter copies each padded shard there once and repoints the sharded parameter and its DTensor local view to zero-offset views over it, so later all-gathers read shards in place without copy-in. Mixed-precision groups (fp32 master shards) keep FSDP2's fused cast but write its output into the first receive-stage slot once the previous call releases it.

Single-node multicast and multi-node Bruck recursive doubling. On a single node  $ (M = 1, N = L \leq 8) $, the arena is bound to NVSwitch multicast. After a stream-memory-operation entry fence, rank r issues one batched copy with P descriptors to each parameter's final multicast address, so every write reaches all L GPUs once instead of through L-1 peer unicasts. Cumulative completion counters prevent consumption until every local rank finishes.

<div style="text-align: center;"><div style="text-align: center;">(a) Recursive doubling on rail l (M = 5)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ea2f3278-0d75-4934-8dcc-f1e289e501d4/markdown_1/imgs/img_in_image_box_110_173_588_434.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A46Z%2F-1%2F%2Fe01403ba487a6f6ea5e5b82a019cd7f37505ac4512e802a319762ba32cc40846" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) One strided multicast copy per parameter (L = 2)</div> </div>


source pitch S

dest. pitch  $ Ls_{0} $

CE multicast to all L local GPUs

<div style="text-align: center;"><div style="text-align: center;">Figure 5: TIDE-AG on one rail. (a) Recursive doubling gathers  $ M = 5 $ shards in  $ \lceil \log_2 M \rceil = 3 $ rounds. (b) One strided copy per parameter multicasts a run of stage slots into every local GPU; hatched rows belong to the other local GPU.</div> </div>


Across  $ M > 1 $ nodes, FSDP2's default prefetch depth of one uses two alternating NS-byte landings, and a group needs a receive stage of  $ (M-1)S $ bytes (MS with a cast); without expert subgroups, both landings share that stage. Rather than an  $ (M-1) $-round ring, TIDE-AG runs Bruck's recursive doubling [5] in  $ R = \lceil \log_2 M \rceil $ rounds (Figure 5a). In round  $ d $, node  $ n $ forwards its first  $ c_d = \min(2^d, M-2^d) $ accumulated shard slots to rail peer  $ (n-2^d) \mod M $ and receives as many from  $ (n+2^d) \mod M $; since  $ \sum_{d} c_d = M-1 $, any  $ M $ is covered. As slots arrive, a copy-engine stream multicasts them into the parameter-major landing. Consecutive stage slots come from consecutive rail-peer ranks, so their rows in parameter  $ p $ have a constant destination pitch  $ L_{sp} $ and source pitch  $ S $ (Figure 5b). TIDE therefore merges each run of at least four slots into one strided copy and splits the last round into at most four groups, cutting descriptors from  $ O(MP) $ to  $ O(P \log M) $.

Lead-based round pacing and per-area credits. Unpaced multi-peer puts can trigger RoCE receiver incast and DCQCN rate cuts. TIDE therefore starts round  $ d \geq 1 $ only after the round's target confirms that round  $ d - 1 $ has arrived. To hide the roughly 0.12 ms signal round trip, each transfer is split into a head and a tail (8 MiB of heads in total by default); the receiver signals once all heads arrive, so the signal overlaps the tail. Without pacing, training sees  $ 9 \times $ more PFC pauses and  $ 2.6 \times $ more ECN marks. Per-area cumulative credits, emitted once every slot of a call has been scattered, guard receive-stage reuse across calls.

### 3.2 Decoupled Stream Completion

Three conditions differ: a landing is free to overwrite, its new parameters are ready to consume, and a remote receive stage may be reused. Serializing them on FSDP2's all_gather_stream would resynchronize local ranks behind the slowest sibling.

<div style="text-align: center;"><div style="text-align: center;">(a) Level 1 on node A: one fp32 partial per sub-slice</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ea2f3278-0d75-4934-8dcc-f1e289e501d4/markdown_1/imgs/img_in_image_box_633_181_1113_484.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A47Z%2F-1%2F%2F595cbc1e9f1c6899cfdf08252d8e25d03f8984377dcfc592c7a58d41f611c615" alt="Image" width="39%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ea2f3278-0d75-4934-8dcc-f1e289e501d4/markdown_1/imgs/img_in_chart_box_634_310_1110_481.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A47Z%2F-1%2F%2F6201428a4536f96442bb4e24f12249be736d0ffa2361f682f5e8b1e572d7aede" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6: Two-level TIDE-RS. (a) Copy engines stage local bf16 slices and bounded TMA CTAs form fp32 node partials. (b) Latin-square placement distributes contributors across destination GPUs so NVSwitch reduces each aligned sub-slice.</div> </div>


TIDE-AG therefore separates them across three internal streams. A readiness stream waits until the landing is free and publishes local readiness; the caller's stream flushes prior credits, queues the readiness waits and the R RDMA rounds, and forks scatters to a copy-engine stream; and a completion stream joins the scatters, runs the node-wide completion fence, and records the event that FSDP2 waits on before consuming the parameters. The next call's credit flush waits only for this rank's previous scatter, not for the previous node-wide fence or the slowest local sibling.

Safety requires a credit before stage reuse, completion before consumption, and the same call order on all ranks. Removing any one in fault injection causes detected corruption or a timeout.

## 4 TIDE-RS: Layout-Aware Reduce-Scatter

TIDE-RS applies TIDE's placement principle to FSDP2 gradient reduction (Figure 6). It consumes per-parameter gradients  $ \{G_p^{(u)}\} $ without rank-major packing, either directly in place or from a layout-preserving slot copy (Section 5.3). It materializes neither the transient  $ B_{pack} $ buffer in Equation (3) nor a persistent full-group symmetric input window, and produces on rank  $ r \in [0, N) $ the concatenated fp32 shard out $ _r = \bigoplus_{p=0}^{P-1} out_{p,r} $ of total byte size  $ S_{fp32} = 4 \sum_{p=0}^{P-1} R_p K_p $, where  $ \bigoplus $ concatenates the per-parameter shards

 $$ \mathrm{out}_{p,r}\leftarrow(\mathrm{accumulate}\ ?\ \mathrm{out}_{p,r}:0)+\alpha\sum_{u=0}^{N-1}G_{p}^{(u)}\big[\mathcal{I}_{p,r}\big]. $$ 

The output has stock FSDP2's packed per-rank layout;  $ \alpha $ folds FSDP2's divide factors and AVG or PREMUL_SUM scaling, and accumulate fuses gradient accumulation into the output.

TIDE-RS has two levels. Level 1 forms one fp32 node partial from the L local contributions—bf16 in our target configuration—using copy-engine pushes and a bounded TMA sum. Level 2 sends these partials over the rails and uses Latin-square placement so the destination NVSwitch combines up to L nodes per wave.

### 4.1 Level 1: Node-Local Reduction

For each destination node, every local GPU owns one sub-slice spanning its $L$ destination ranks. The other $L-1$ local ranks push their bf16 contributions into the owner's bounded staging area, while the owner reads its own contribution directly from the per-parameter gradient (Figure 6a). Staging is processed and reused in chunks; device-side counters prevent a chunk from being overwritten before the owner finishes reading it.

Coalescing the destination-rank axis. Flattening every destination row separately requires  $ (L-1)PML $ copy descriptors per rank per call (107,520 at  $ (L,M,P)=(8,64,30) $). The L destination ranks on one node are consecutive, however, so their slices within each parameter and their staging rows have constant source and destination pitches. One strided descriptor therefore replaces L flat copies for each owner, parameter, and destination node (plus a short tail for a final padded row), cutting the count to  $ (L-1)PM $. On six nodes, host issue time drops from 2.0 to 0.8 ms for P = 16 and from 3.6 to 1.2 ms for P = 30.

Keeping pace with the rail. At  $ L = 8 $, each 4-byte fp32 node partial requires eight bf16 reads (16 bytes) and one fp32 write (4 bytes), so Level 1 must process  $ 5\times $ the NIC output rate: 237.5 GB/s of logical read-plus-write traffic for a 47.5 GB/s rail. A warp-specialized TMA pipeline raises the kernel-only rate from 32 to 99 GB/s per CTA in this metric; on six nodes, a reduce-scatter takes 4.81 ms with four sum CTAs versus 4.60 ms with eight, so four CTAs keep up with a 400 Gb/s rail. The sum CTAs retire when the read phase completes and never poll peers, so extra CTAs add transient contention without reserving SMs for the network transfer; the pipeline can use more of them to meet an earlier gradient-read deadline.

### 4.2 Level 2: Latin-Square NVSwitch Waves

SM-resident baselines keep 13–16 CTAs active for the whole transfer (Section 2.2). TIDE-RS instead delegates cross-node fp32 summation to the destination node's NVSwitch via multimem.ld_reduce.relaxed.sys.global.add.v4.f32.

Latin-square sub-slice placement. For one multimem.ld_reduce to sum partials from several contributor nodes, they must sit at the same symmetric offset on distinct local GPUs  $ j \in [0, L) $ of destination node  $ m $, while rail alignment lets local rank  $ j $ on a sender reach only local rank  $ j $ on the receiver.

The idea is to trade contributor identity for GPU placement. Fix one sub-slice: if every contributor of a wave places its partial at the same offset on a different destination GPU, one reduction through the multicast pointer sums them all. The only problem is the assignment: no two contributors in a wave may land on the same GPU, yet each sender must still use its own rail. Rotating the assignment with the contributor index—a Latin square, shown for $L = 4$ in Figure 6b—satisfies both constraints at once, as Theorem 4.1 proves.

TIDE satisfies both constraints with a Latin-square sub-slice rotation (Figure 6b). Let  $ E_{\mathrm{stg}} $ be the aligned per-rank staging span. For the one-pass schedule, we split it into  $ L $ equal-capacity sub-slices  $ s \in [0, L) $, each with vector-aligned capacity  $ E_{\mathrm{sub}} \geq [E_{\mathrm{stg}}/L] $; the final live range may be shorter. For destination node  $ m $ and contributor node  $ n \in [0, M) $, define the send-order contributor index:

 $$ c(m,n)=\begin{cases}(m-n)\bmod M,&\text{if}n\neq m\ (1\leq c<M),\\M,&\text{if}n=m\text{(own node)}.\end{cases} $$ 

Write $\bar{c} = c \mod M$, so the own-node contributor has $\bar{c} = 0$. In step $c \in \{1, \ldots, M-1\}$, sender node $n$ targets $t = (n+c) \mod M$. Local rank $j \in [0, L)$ selects sub-slice

 $$ s~=~\left(j+\bar{c}\right)\bmod L $$ 

and performs Level 1 reduction for all $L$ ranks on destination node $t$. It stores the fp32 partials in a contiguous outbox block with $L$ rows of $E_{\text{sub}}$ elements, then transfers it over rail $j$ to inbox block $s$ on rank $(t, j)$. Equivalently, from the perspective of a fixed destination node $m$ and a fixed sub-slice $s \in [0, L)$, contributor $c$'s partial lands in inbox block $s$ of destination local GPU:

 $$ j(s,c)=(s-\bar{c})\bmod L. $$ 

For a fixed s, the rotation sends each contributor in a wave to a distinct destination GPU at the same symmetric offset, turning contributor identity into GPU placement so that one NVSwitch reduction folds up to L cross-node partials. Rail transfers use no SM kernel; only a short landing kernel runs after each wave arrives.

PROPOSITION 4.1 (MULTI-WAVE LATIN-SQUARE COLLISION-FREEDOM). Let  $ W_{\text{wave}} $ be the maximum contributors per wave and  $ w \in [0, W) $ the wave index. When the  $ M $ contributors  $ c \in \{1, \ldots, M\} $ are partitioned in increasing order into  $ W = \lceil M / W_{\text{wave}} \rceil $ waves of width  $ W_{\text{wave}} $ dividing  $ L $ (in particular, the default  $ W_{\text{wave}} = L $), no two contributors in the same wave map to the same local GPU  $ j(s, c) $ on destination node  $ m $ for any sub-slice  $ s \in [0, L) $.

Appendix D gives the proof and exhaustive planner validation.

Bounded waves and safe reuse. When $M > L$, contributors are split into waves of at most $L$ nodes. The inbox has $L$ symmetric blocks per buffer generation, with one generation for a single-wave schedule and two alternating generations otherwise—an inbox double buffer—so its size does not grow with $M$. Once a wave arrives, a fixed-size landing kernel reads the aligned blocks through the multicast pointer and accumulates their fp32 partials into the output. Blocks written by the previous wave on the same buffer generation but not the current one are zeroed before landing, and an own-node partial that would overwrite a buffer generation still being read goes to a spare block until that generation is free.

Wave-aligned network rounds. TIDE confines each network round to one wave, preserving the bounded inbox while exposing up to k concurrent rail transfers. Very large calls may repeat the same mapping over multiple passes without changing the buffer-generation or stale-block rules. Sections 5.2 and 6.3 describe pipelining and schedule selection.

### 4.3 Numerical Semantics and Determinism

TIDE-RS changes the association of the sum relative to stock FSDP2 but never narrows an intermediate partial. Level 1 adds the L-1 staged contributions in local-rank order, then the own contribution, in fp32 (add. rn. f32. bf16 rounds once on SM100+); Level 2 adds fp32 node partials in the NVSwitch. A plan fixes the topology, rank placement, and  $ (M, L, W_{wave}) $. Repeated executions of a plan are bitwise identical in outputs, losses, and parameters, as are runs that change tuning knobs that preserve operand grouping: CTA counts, chunk sizes, passes, staging slots, host- versus device-initiated execution, and In-Place versus Slot-Reuse. TIDE thus adds no nondeterminism of its own (Section 7.5). Standard-normal bf16 and fp32 inputs match a distributed fp64 reference within  $ 10^{-5} $ max( $ 1, \|y_{\text{ref}}\|_{\infty} $); integer inputs with exactly representable sums match stock FSDP2 bit for bit; and NaN and  $ \pm\infty $ inputs produce the expected output classes.

## 5 Pipelining and Memory Efficiency

Low-SM collectives must still become training-level overlap with bounded memory. TIDE separates gradient reads from network progress and makes gradient residence an explicit choice: In-Place keeps gradients in autograd storage and prefetches the next all-gather early, while Slot-Reuse moves them into a vacated all-gather slot and frees their storage immediately.

### 5.1 Scheduling and Allocator Constraints

Let  $ \ell $ index layers in forward order and  $ e $ successive reduce-scatter calls. When TIDE-RS reads autograd's gradients  $ \{G_p\} $ in place, they stay live until its Level 1 pushes and sums finish; FSDP2 keeps a collective's input until the next group's post_backward observes its completion event, which is therefore the default release point. Three constraints shape the schedule.

Read-network coupling. With one shared outbox bank, call e cannot start reading until call e - 1's sends release the bank, and forcing the compute stream to wait for reads puts their latency on the critical path. Local reads therefore need independent temporary state.

The host-time allocator paradox. Asynchronous reclamation via record_stream or a polling thread is GPU-safe, but PyTorch's caching allocator assigns blocks when the CPU enqueues work, one or two layers ahead of the GPU. By the time an event reports layer  $ \ell $ safe to free, later layers have already claimed fresh segments (Figure 13, Appendix E), so reclamation must happen at an allocator-visible host callback.

Backward prefetch inversion. FSDP2's post_backward enqueues the current reduce-scatter before the next pre_backward enqueues the next all-gather, which can then wait behind a whole multi-node network phase. Whether TIDE can move it ahead depends on the mode: In-Place leaves the landing slot free, whereas Slot-Reuse stores gradients there until reads complete.

### 5.2 Two-Phase Read-Network Pipelining

For call e, TIDE splits source consumption from inter-node progress and assigns its temporary state to bank b = e mod 2 (Figure 7):

- Read phase. As soon as backward produces  $ \{G_{p}\} $, Level 1 consumes them into an outbox bank and own-node spares without waiting for the previous call's network phase; a read-completion event marks when the source is no longer needed.

• Network phase. In collective order, rail rounds send ready outbox blocks and trigger the Level 2 wave landings (Section 4.2). A full outbox has a block for every remote output, so all reads

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//ea2f3278-0d75-4934-8dcc-f1e289e501d4/markdown_3/imgs/img_in_image_box_633_176_1112_489.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A48%3A54Z%2F-1%2F%2Fa849a08718d6d3022d2d40a817d21f9d074acb1dd82fec52aa6f72c0f90ac83e" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7: Backward scheduling in the two modes. In-Place lets the next all-gather run during reduce-scatter but briefly keeps two gradient groups live; Slot-Reuse copies gradients into a vacated all-gather slot and gates the slot's reuse on read completion.</div> </div>


proceed without waiting for the network; a partial outbox recycles blocks after their sends, overlapping the remaining reads with network progress.

Read completion thus controls source lifetime, per-round progress controls block reuse, and final completion preserves collective order.

Safety and progress. The schedule enforces three happens-before relations: gradients and slot copies stay live until read completion; an outbox block or inbox buffer generation is reused only after its previous send or landing; and every wait targets a producer already enqueued in the same collective order on all ranks. With Theorem 4.1, these give reclamation safety, buffer safety, and deadlock freedom; Appendix E details the event protocol and fault-injection checks.

### 5.3 In-Place and Slot-Reuse Modes

The two modes choose where gradients reside while TIDE-RS consumes them (Figure 7). Both preserve the parameter-major layout and avoid packing; they differ in gradient lifetime, all-gather slot availability, and the number  $ n_{out} $ of outbox blocks per bank. Let  $ RS_{net}(\ell) $ denote layer  $ \ell $'s network phase.

In-Place. TIDE reads  $ \{G_p\} $ directly. For the default one-pass plan, a full outbox holds all  $ M - 1 $ remote destinations ( $ n_{\text{out}} = M - 1 $), so read completion does not wait for the NIC; FSDP2 frees layer  $ \ell' $s gradients at the next group's post_backward, so two gradient groups are briefly live. Once layer  $ \ell $ has resharded and released its ring slot, TIDE issues the next backward all-gather ahead of  $ RS_{\text{net}}(\ell) $, tracking forward invocation order so that repeated checkpointed or accumulated invocations stay distinct.

Slot-Reuse. At post_backward(ℓ), the layer has vacated an all-gather slot with the same byte geometry as  $ \{G_p\} $. TIDE copies the gradients into it, keeping their layout, and frees their storage at the current host callback. The slot is now the reduce-scatter source, so its next all-gather waits for read completion instead of early prefetch. Since memory is already reclaimed, reads can follow network progress through a partial outbox that covers two consecutive rounds. With  $ k_i \leq k $ transfers in round  $ i $, the per-bank depth is

 $$ n_{\mathrm{o u t}}\;=\;\max_{i}\bigl(k_{i}+k_{i-1}\bigr)\;\leq\;2k,\qquad k_{-1}=0. $$ 

### 5.4 Bounded Memory Analysis

Within TIDE’s arena, the two modes differ only in outbox depth. We bound the per-GPU temporary RS staging AreaRS for our target configuration ( $ L = 8 $, bf16 inputs, one-pass pipeline), excluding the output shard, autograd gradients, and the shared all-gather ring and receive stage. Let S be one rank’s bf16 shard size in the largest group ( $ S_{fp32} = 2S $),  $ n_{stg} $ the local staging slots, and  $ n_{par} \in \{1, 2\} $ the number of inbox buffer generations. Then

 $$ \begin{array}{l l l}{\mathrm{A r e a_{R S}}}&{\leq}&{\big(4n_{\mathrm{s t g}}+8n_{\mathrm{p a r}}+2n_{\mathrm{o u t}}+2\big)S_{\mathrm{f p32}}.}\\ \end{array} $$ 

since each bf16 staging slot takes at most  $ 4S_{fp32} $, each buffer generation eight blocks, the two outbox banks  $ 2n_{out} $ blocks, and each bank one own-node spare. With the default  $ n_{stg} = 2 $,

 $$ \mathrm{Area}_{\mathrm{InPlace}}\leq\big(2M+8n_{\mathrm{par}}+8\big)S_{\mathrm{fp32}}~=~\left(\frac{1}{2}+\frac{2n_{\mathrm{par}}+2}{M}\right)NS, $$ 

 $$ \mathrm{Area_{Slot}}\leq\big(4k+8n_{\mathrm{par}}+10\big)S_{\mathrm{fp32}}\;=\;\frac{2k+4n_{\mathrm{par}}+5}{2M}\mathrm{NS}. $$ 

At fixed $k$, In-Place approaches $0.5NS$ as $M$ grows, whereas Slot-Reuse decays as $O(k/M)$. At $M = 64$, $n_{\mathrm{par}} = 2$, and $k = 4$, the bounds are $0.594NS$ and $0.164NS$ (fixed-size chunks lower In-Place to $0.56NS$).

During a layer’s backward, FSDP2 holds 4NS: the layer’s unsharded parameters, the prefetched all-gather output (allocated on another stream, so the reduce-scatter never reuses its memory), and the previous layer’s fp32 reduce-scatter input (2NS). TIDE’s two ring slots and receive stage  $ ((2 + 1/L)NS) $ replace the first two, so with the staging above and, for In-Place, the previous layer’s bf16 gradients (NS; Slot-Reuse keeps them in a vacated slot), TIDE holds at most 3.72NS under In-Place and 2.29NS under Slot-Reuse. Appendix F covers the adapter’s storage and expert-subgroup details.

## 6 Implementation and Runtime

TIDE comprises about 5,100 lines of C++/CUDA, 2,300 lines of Python, and 1,800 lines of tests. It uses only public NCCL 2.31 APIs (symmetric windows, local peer pointers, multicast bindings, and RMA puts and signals), so it runs on unmodified NCCL; all reported runs use stock NCCL 2.31.2. The FSDP2 adapter replaces FSDP2's internal all-gather, copy-out, reduce-scatter, unsharded-parameter allocation, and post-forward (and, for In-Place, backward-prefetch) hooks after checking their signatures; model code and compute kernels are unchanged. Neither collective copies metadata to the GPU per call: the reduce-scatter passes gradient pointers as kernel parameters and reads a segment table uploaded at registration. The control plane must scale too: TIDE bounds connection state with topology-scoped communicators, host submission with a small stream pool, and SM and memory use with plan selection.

### 6.1 Topology-Scoped Communicators

A single symmetric-window RMA communicator scales poorly. In NCCL 2.31's host RMA proxy, the first ncclCommWindowRegister opens a send and a receive RDMA queue pair (QP) from each of  $ n_{ctx} $ RMA contexts to every rank and runs an N-rank ring barrier after each connection:  $ O(n_{ctx}N^2) $ barrier steps and  $ 2n_{ctx}N $ QPs per GPU. Yet rank  $ r = nL + l $ only ever sends to its  $ M - 1 $ same-rail peers, so TIDE splits the domains:

(1) Node-local domain. The main N-rank communicator has no RMA contexts but keeps local symmetric addressing (LSA) peer pointers and NVSwitch multicast.

(2) Rail domains. ncclCommSplit forms L disjoint M-rank rail communicators with  $ n_{ctx} $ contexts each (four in our evaluation).

(3) Shared storage. Each arena is registered in both domains; the main handle serves LSA and multicast, the rail handle RMA.

Both communicators cap their unused NCCL channels at one. The split cuts per-GPU QPs by  $ L \times $ and barrier work by  $ L^2 \times $ (8× and 64× at  $ L = 8 $). On 8 nodes, with lazy connection, communicator state takes 0.21 GiB per GPU versus 6.95 GiB for eager 32-channel initialization, and the rail split plus RMA connection takes 1.3–1.7 s.

### 6.2 Bounded Host Execution

Long copy-descriptor chains can block host submission behind queued GPU work. TIDE spreads descriptor batches over a small pool of internal streams, with device-side slot counters preserving order, which keeps median enqueue latency at 0.62 ms for TIDE-AG and 0.80–0.82 ms for TIDE-RS across tested queue depths. The network phase is host-driven by default, and in training this host work stays hidden behind backward compute. Where NCCL's GPU-initiated networking (GIN) runs over GDAKI, an optional device path replaces per-round host calls with a 1-CTA kernel per wave (Appendix G); all reported results use the host path.

### 6.3 Plan Selection and Validation

Before the first registration, a calibrated first-order model picks the sum and landing CTA budgets, round width  $ k $, chunk size, pass count, and outbox depth from measured NIC, local-sum, landing, and per-round wait rates: it provisions enough local-sum throughput to feed the rail, bounds the landing tail, and widens rounds only when that amortizes peer waits (Appendix G). On our eight-node system, the solver selects k = 4 and four sum CTAs. Because overlap tightens the gradient-read deadline, the training configuration raises the sum budget to 16 (Section 7.1), which changes neither placement nor arithmetic. At installation, all ranks agree on tensor signatures, options, and capabilities; unsupported groups fall back to stock collectives, and inconsistent global capabilities abort. A 239-configuration test suite covers bitwise and tuning invariance, non-finite inputs, HSDP and expert subgroups, EMA/checkpoint paths, and 41 fault-injection negative tests over 11 fault kinds (Appendices E and F).

## 7 Evaluation

We ask how much step time and memory TIDE saves in training (Section 7.2), where the saving comes from (Section 7.3), and how the collectives scale (Section 7.4).

### 7.1 Experimental Setup

We use up to eight nodes, with eight GPUs per NVSwitch domain and one RDMA rail per GPU; all training runs use 64 GPUs. We train dense Llama-3.1 70B at 8K-32K tokens/GPU, the MoE Qwen3-30B-A3B at 16K-32K tokens/GPU, and the high-noise expert of Wan2.2-T2V-A14B, a 14B dense diffusion transformer, at 17 frames and local batch 1-4 (7.8K-31.2K tokens/GPU). We compare Stock FSDP2, FSDP2 with PyTorch Symmetric Memory (FSDP2+SymmMem), and TIDE, using In-Place for Llama and Qwen3 and Slot-Reuse for Wan; TIDE-RS runs 16 sum and 4 landing CTAs with k = 4. All systems share the model, precision, optimizer, activation checkpointing, and inputs. We report median step times over 40-100 post-warm-up steps from repeated launches and pair launches by round; memory is the whole-device peak.

### 7.2 End-to-End Performance and Memory

TIDE is the fastest system at every point (Figure 8a–c). On Llama it cuts step time by 16.2% at 8K tokens/GPU and 3.1% at 32K versus Stock, and from 16K to 32K it saves 0.51–0.54 s per step, 1.9–2.4× what FSDP2+SymmMem saves, so the relative reduction shrinks only because the step grows. Wan shows the same pattern on a shorter step: 7.4%, 2.8%, and 1.4% versus Stock at 7.8K, 15.6K, and 31.2K tokens/GPU, about twice what FSDP2+SymmMem saves at the two larger sizes. For Llama and Wan, every paired-t 95% interval against FSDP2+SymmMem excludes zero, and fixed-clock reruns of Llama 24K and Wan at 15.6K tokens/GPU keep the same ordering.

Qwen3 shows the largest gains, as Equation (1) predicts: sparse MoE routing activates only a small fraction of the sharded parameters per token, while every rank still gathers and reduces the full parameter volume, so the recoverable overhead is a larger share of the step. From 16K to 32K tokens/GPU, TIDE cuts step time by 27.1%, 21.4%, and 17.3% versus Stock and by 6.0%, 4.8%, and 4.3% versus FSDP2+SymmMem (Figure 8c).

TIDE uses less memory than FSDP2+SymmMem on all three models, and Slot-Reuse uses less than Stock on Wan (Figure 8d). At Llama 24K, FSDP2+SymmMem holds the same live bytes as Stock but peaks 6.6 GiB higher: its private pool reserves 9.4 GiB that no other tensor can share, more than TIDE's whole 6.1 GiB arena, which also holds the unsharded parameters. Stock takes the fp32 reduce-scatter input from the compute pool, where it shares memory with activations. In-Place therefore peaks 4.7 GiB below FSDP2+SymmMem, adding 1.9 GiB over Stock, mostly a communicator and an arena reserved once for the largest group (Llama's vocabulary layer); its reduce-scatter staging does not grow with the GPU count (Section 7.4). On Wan, Slot-Reuse peaks 1.0–1.4 GiB below Stock and 1.5–1.7 GiB below FSDP2+SymmMem. In-Place is only 0.3% faster at batch 2 and uses 0.8 GiB more, so Wan uses Slot-Reuse. On Qwen3 at 32K tokens/GPU, TIDE peaks 3.7 GiB below FSDP2+SymmMem (87.3 vs. 91.0 GiB), within 0.3 GiB of Stock.

### 7.3 Where the Gain Comes From

Both collectives contribute, and the gains add. Replacing one collective at a time, in separate In-Place launches, returns about half the combined saving: the all-gather alone is 50% of it at Llama 24K and 55% at Wan 15.6K, the reduce-scatter alone 58% and 43%, and the two shares sum to 108% and 98%.

TIDE removes the layout copies and keeps communication off the SMs. In a profile of one GPU during a Llama 8K step, Stock and FSDP2+SymmMem spend 0.33 and 0.32 s per step on those copies. Communication drops from 78 SM-s per step under Stock and 34 under FSDP2+SymmMem to 3.8, and a communication kernel is resident for 8% of the step instead of 89% and 59%. TIDE's GEMMs are 1.3% and 5.5% shorter than under the two baselines.

TIDE-AG is the fastest all-gather and barely slows concurrent compute; TIDE-RS cuts that slowdown several-fold (Figure 9; Table 6 lists the values). TIDE-AG uses no SMs, so concurrent compute slows by at most 0.5%. FSDP2+SymmMem cuts all-gather SM time by  $ 2.5-2.7\times $ but barely touches the reduce-scatter, whose packing and reduction still run on SMs. TIDE-RS uses  $ 12.5-14.5\times $ less SM time than either baseline, lowering the slowdown from 9.6-11.6% to 3.5% on Llama and from 20.6-23.2% to 2.1% on Wan.

The advantage holds beyond the training shapes. Only TIDE's training configuration finishes a 32 MiB reduce-scatter on 8 nodes faster than Stock FSDP2 while slowing a one-wave GEMM by less than 4% (Appendix A, Table 4, and Figure 11); against a large GEMM and a memory-bound kernel, the training configuration adds 4.2% and 1.6%, versus 13.6% and 13.3% for Stock FSDP2.

### 7.4 Scaling and Resource Efficiency

TIDE-AG stays ahead of FSDP2's fastest all-gather, copy-out included, and uses no SMs (Figure 10a). Across 1–8 nodes and 32–128 MiB shards the median speedup is 1.06–1.42×. On 128 MiB shards it grows from 1.13× at 16 GPUs to 1.42× at 64; 32 MiB shards stay between 1.06× and 1.22×.

TIDE-RS keeps a flat buffer while FSDP2's grows with the GPU count (Figure 10b). FSDP2 packs one fp32 block per GPU, each the size of the output shard, so a fixed output makes that buffer linear in the GPU count. TIDE-RS stays within 18–21 such blocks from two to eight nodes (0.58–0.64 GiB at 32 MiB outputs and 2.26–2.51 GiB at 128 MiB), and FSDP2's buffer is 3.2× as large at 64 GPUs for both sizes (0.9× and 1.7× at 16 and 32). For a fixed model, FSDP2 packs 2NS at every scale; the 64-node analysis of Section 5.4 bounds TIDE's staging at 0.59NS (In-Place) and 0.16NS (Slot-Reuse), at most 1.2 and 0.3 GiB per GPU on Llama's largest group against FSDP2's 3.9 GiB. On one node TIDE-RS is also 1.4–1.8× faster than both FSDP2 paths, and for 128 MiB outputs on eight nodes its median latency is lower than both (Table 8).

### 7.5 Correctness and Robustness

TIDE's training loss stays inside Stock FSDP2's own run-to-run variation (Figure 12 in Appendix C). Deterministic kernels stay off, because they would change timing, so two Stock runs already diverge and that spread is the reference. Over steps 500–1,000 of a 1,000-step run of Qwen3-30B-A3B, an MoE model, on public C4, the 50-step moving averages differ from a first Stock run by at most 0.73% for TIDE and 1.12% for a second Stock run. Validation with EMA weight swaps, asynchronous checkpoint save/resume, unsupported-group fallback, and peer-stall fail-stop also pass. These runs are in addition to the operator checks in Section 4.3.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_111_199_351_413.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A01Z%2F-1%2F%2F8db637eb08a675623b3dff78bf6ae9a87cafc01f90ff96895b9a17c89e7b44f3" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_360_198_574_413.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A03Z%2F-1%2F%2F15995c503629a26909e0250cda5e23d14d279ee0ae0c2e18c50a4b91021c5c8e" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_572_196_815_413.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A04Z%2F-1%2F%2F19eda1ab6c4995d4e92666169f54b3f2d9e2a7946e62e3959ed7e6b60729c078" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_828_199_1117_413.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A06Z%2F-1%2F%2F3d9fea74371bc5079d07d44c676d55b44de2a6c900fa330b73aadfb4c39ace10" alt="Image" width="23%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8: TIDE is fastest at every point and uses less memory than FSDP2+SymmMem (64 GPUs; Llama and Qwen3: In-Place; Wan: Slot-Reuse). (a–c) Time saved versus Stock; labels are the relative saving, Stock's step time is under each group, and error bars summarize run-to-run variation. (d) Peak memory versus Stock (repeats within 0.1 GiB).</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_115_560_437_761.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A07Z%2F-1%2F%2Fee37f87692df8d60eaabd4201bdd460aa63de6969d101ba1be33cd4622643a70" alt="Image" width="26%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_454_549_782_762.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A09Z%2F-1%2F%2F5f7085876f8ce10515d43a7ce5c408d675cd6901449a9f6824e08ea9231b864c" alt="Image" width="26%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_789_564_1116_761.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A10Z%2F-1%2F%2F20e825d1437cb6d03025898de41f7c8b2afa48f49c5baddc5db9af4aba2657f9" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9: TIDE-AG barely slows concurrent compute; TIDE-RS cuts that slowdown several-fold (training shapes, fixed SM clock; lower is better; labels are TIDE's values). (a) Isolated calls. (b) MLP GEMM (Llama) or self-attention (Wan).</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_113_880_345_1097.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A11Z%2F-1%2F%2F3863d634fefa8058352ad8068cb86ebbdeb68a1079f1cefab56fef94ed6e47ae" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6b7758ac-e55c-47ad-a694-96d4dfc07cdf/markdown_2/imgs/img_in_chart_box_350_880_582_1098.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A12Z%2F-1%2F%2Fa74fdb69382fbb38300186fc764f6ab2f11351e51585c33fa5f33272b4c22185" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10: TIDE-AG stays faster from 8 to 64 GPUs; its reduce-scatter buffer stays flat (Tables 7 and 8). (a) Median speedup over FSDP2's fastest all-gather. (b) Buffer per GPU.</div> </div>


## 8 Related Work

Sharded data parallelism and layout restructuring. ZeRO [35], ZeRO++ [42], MiCS [48], PyTorch FSDP [51], FSDP2 / TorchTitan [21], and SimpleFSDP [47] partition model states across data-parallel ranks, while Megatron-LM [18, 38] and DeepSpeed-MoE [34] combine data, tensor, sequence, and expert parallelism. FSDP2's per-parameter layout forces the packing and copy-out of Section 2.1; veScale-FSDP [45] and Megatron-FSDP [23] remove them by restructuring model storage around persistent flat or uneven collective buffers. TIDE instead preserves FSDP2's per-parameter DTensor storage and expresses non-contiguous placement through a byte table, analogous to MPI derived datatypes [11, 40].

Symmetric memory and direct placement. NCCL 2.28–2.31 [24, 26] exposes symmetric windows, copy-engine collectives, NVLink SHARP multimem, host RMA, and device GIN. Related symmetric memory and direct-placement systems include PyTorch's FSDP2 integration [32], AMD MORI [1], DeepEP [49], and NCCL PACE [27]. PyTorch's symmetric FSDP2 path removes all-gather transport SMs but keeps rank-major outputs and gradient packing, and its multi-node copy-engine all-gather is unpaced, which can trigger RoCE incast (Section 3.1). TIDE co-designs placement for both collectives while preserving FSDP2's storage contract.

Collective libraries and GPU-initiated communication. NCCL [26] is the de facto GPU collective library, and Hu et al. [14] dissect its protocols and algorithms. Blink [43], TACCL [37], and MSCCLang [8] generate or express topology-aware collective algorithms, and MSCCL++ [15] exposes GPU-driven communication primitives.

GPUDirect Async [2] lets the GPU trigger network operations prepared by the CPU, and Unat et al. [41] survey GPU-centric communication more broadly. TIDE adds no programming model: it composes NCCL's public copy-engine, symmetric-memory, multimem, and RMA primitives into collectives whose output layout matches FSDP2's storage.

GPU sharing and interference. Co-running kernels contend for SMs, registers, shared memory, and memory bandwidth. Chimera [29] and Simultaneous Multikernel [46] add hardware preemption and fine-grained sharing of each SM among kernels, while REEF [12], Orion [39], and Tally [50] preempt, schedule, or slice co-located DNN kernels in software to bound interference. For concurrent computation and communication, ConCCL [3] moves all-gather and all-to-all, but not reductions, onto GPU DMA engines, and FiCCO [28] explores DMA-based finer-grain overlap. TIDE shares this goal for FSDP2's collectives: it keeps transport off SMs, models the remaining SM cost by cluster slots and residence time (Section 2.2), and adds the direction-dependent HBM asymmetry of Section 2.4.

Overlap and in-network reduction. CoCoNet [16], decomposition pipelines [44], Centauri [7], T3 [31], FLUX [6], TileLink [52], and FlashOverlap [13] fuse or schedule compute-communication overlap across general, tensor-parallel, and MoE workloads. TIDE instead targets the FSDP2 layout boundary while leaving compute kernels unchanged. InfiniBand SHARP [10], SwitchML [36], and ATP [19] aggregate inside the inter-node network. TIDE instead maps remote partials onto destination GPUs so a node-local NVSwitch performs the final fp32 reduction across multi-node rail topologies, without programmable inter-node switch support.

## 9 Conclusion

Layout conversion in FSDP2 is a collective problem, not a copy problem. Solving it inside the collective lets TIDE keep FSDP2's per-parameter storage, overlap gradient reads with the network through a two-phase pipeline, and reuse all-gather slots as parameter storage and, optionally, as reduce-scatter input.

On 64 GPUs training Llama-3.1 70B, Wan2.2, and Qwen3-30B-A3B, TIDE is the fastest system at every measured point, cutting step time by up to 27.1% relative to Stock FSDP2 and 6.0% relative to FSDP2+SymmMem; its peak memory is up to 4.7 GiB below FSDP2+SymmMem's and, with Slot-Reuse on Wan2.2, below Stock FSDP2's. Its all-gather uses no SMs and is up to 1.42× faster than FSDP2's fastest all-gather plus copy-out, and in training-shape replays its reduce-scatter cuts interference with concurrent compute by 2.8–11×. Throughout, it preserves fp32 reduction and plan-scoped determinism.

Artifact availability. We intend to release TIDE's implementation, benchmark drivers, and automated correctness gate upon publication.

## References

[1] Advanced Micro Devices, Inc. 2026. [RFC] SDMA AllGather and Zero-Copy Output for PyTorch FSDP2. https://github.com/pytorch/pytorch/issues/186601. PyTorch RFC #186601.

[2] Elena Agostini, Davide Rossetti, and Sreeram Potluri. 2018. GPUDirect Async: Exploring GPU Synchronous Communication Techniques for InfiniBand Clusters. J. Parallel and Distrib. Comput. 114 (2018), 28–45. doi:10.1016/j.jpdc.2017.12.007

[3] Anirudha Agrawal, Shaizeen Aga, Suchita Pati, and Mahzabeen Islam. 2025. ConCCL: Optimizing ML Concurrent Computation and Communication with GPU DMA Engines. In 2025 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS). IEEE, Piscataway, NJ, USA, 1–11. doi:10.1109/ISPASS64960.2025.00018

[4] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, Geeta Chauhan, Anjali Chourdia, Will Constable, Alban Desmaison, Zachary DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalambarkar, Laurent Kirsch, Michael Lazos, Mario Lezcano, Yanbo Liang, Jason Liang, Yinghai Lu, C. K. Luk, Bert Maher, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark Saroufim, Marcos Yukio Siraichi, Helen Suk, Shunting Zhang, Michael Suo, Phil Tillet, Xu Zhao, Eikan Wang, Keren Zhou, Richard Zou, Xiaodong Wang, Ajit Mathews, William Wen, Gregory Chanan, Peng Wu, and Soumith Chintala. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2. Association for Computing Machinery, New York, NY, USA, 929-947. doi:10.1145/3620665.3640366

[5] Jehoshua Bruck, Ching-Tien Ho, Shlomo Kipnis, Eli Upfal, and Derrick Weathersby. 1997. Efficient Algorithms for All-to-All Communications in Multiport Message-Passing Systems. IEEE Transactions on Parallel and Distributed Systems 8, 11 (1997), 1143–1156. doi:10.1109/71.642949

[6] Li-Wen Chang, Wenlei Bao, Qi Hou, Chengquan Jiang, Ningxin Zheng, Yinmin Zhong, Xuanrun Zhang, Zuquan Song, Chengji Yao, Ziheng Jiang, Haibin Lin, Xin Jin, and Xin Liu. 2024. FLUX: Fast Software-based Communication Overlap on GPUs Through Kernel Fusion. arXiv:2406.06858 https://arxiv.org/abs/2406.06858

[7] Chang Chen, Xiuhong Li, Qianchao Zhu, Jiangfei Duan, Peng Sun, Xingcheng Zhang, and Chao Yang. 2024. Centauri: Enabling Efficient Scheduling for Communication-Computation Overlap in Large Model Training via Communication Partitioning. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3. Association for Computing Machinery, New York, NY, USA, 178–191. doi:10.1145/3620666.3651379

[8] Meghan Cowan, Saeed Maleki, Madanlal Musuvathi, Olli Saarikivi, and Yifan Xiong. 2023. MSCCLang: Microsoft Collective Communication Language. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2. Association for Computing Machinery, New York, NY, USA, 502–514. doi:10.1145/3575693.3575724

[9] William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. Journal of Machine Learning Research 23, 120 (2022), 1–39.

[10] Richard L. Graham, Vladimir Koushnir, Lion Levi, Alex Margolin, Tamir Ronen, Alexander Shpiner, Oded Wertheim, Eitan Zahavi, Devendar Bureddy, Pak Lui, Hal Rosenstock, Gilad Shainer, Gil Bloch, Dror Goldenberg, Mike Dubman, and Sasha Kotchubievsky. 2016. Scalable Hierarchical Aggregation Protocol (SHArP): A Hardware Architecture for Efficient Data Reduction. In 2016 First International Workshop on Communication Optimizations in HPC (COMHPC). IEEE, Piscataway, NJ, USA, 1–10. doi:10.1109/COMHPC.2016.006

[11] William Gropp, Ewing Lusk, and Anthony Skjellum. 1999. Using MPI: Portable Parallel Programming with the Message-Passing Interface (2nd ed.). MIT Press, Cambridge, MA, USA.

[12] Mingcong Han, Hanze Zhang, Rong Chen, and Haibo Chen. 2022. Microsecond-scale Preemption for Concurrent GPU-accelerated DNN Inferences. In 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI). USENIX Association, Berkeley, CA, USA, 539–558. https://www.usenix.org/conference/osdi22/presentation/han

[13] Ke Hong, Xiuhong Li, Minxu Liu, Qiuli Mao, Tianqi Wu, Zixiao Huang, Lufang Chen, Zhong Wang, Yichong Zhang, Zhenhua Zhu, Guohao Dai, and Yu Wang. 2026. Efficient and Adaptable Overlapping for Computation and Communication via Signaling and Reordering. In Proceedings of the 21st European Conference on Computer Systems (EuroSys). Association for Computing Machinery, New York, NY, USA, 1894–1911. doi:10.1145/3767295.3769370

[14] Zhiyi Hu, Siyuan Shen, Tommaso Bonato, Sylvain Jeaugey, Cedell Alexander, Eric Spada, James Dinan, Jeff Hammond, and Torsten Hoefler. 2025. Demystifying NCCL: An In-Depth Analysis of GPU Communication Protocols and Algorithms. In 2025 IEEE Symposium on High-Performance Interconnects (HOTI). IEEE, Piscataway, NJ, USA, 48–59. doi:10.1109/HOTI66940.2025.00024

[15] Changho Hwang, Peng Cheng, Roshan Dathathri, Abhinav Jangda, Saeed Maleki, Madan Musuvathi, Olli Saarikivi, Aashaka Shah, Ziyue Yang, Binyang Li, Caio Rocha, Qinghua Zhou, Mahdieh Ghazimirseaed, Sreevatsa Anantharamu, and Jithin Jose. 2026. MSCCL++: Rethinking GPU Communication Abstractions for AI Inference. In Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume ___.

2. Association for Computing Machinery, New York, NY, USA, 1201–1215. doi:10.1145/3779212.3790188

[16] Abhinav Jangda, Jun Huang, Guodong Liu, Amir Hossein Nodehi Sabet, Saeed Maleki, Youshan Miao, Madanlal Musuvathi, Todd Mytkowicz, and Olli Saarikivi. 2022. Breaking the Computation and Communication Abstraction Barrier in Distributed Machine Learning Workloads. In Proceedings of the 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems. Association for Computing Machinery, New York, NY, USA, 402–416. doi:10.1145/3503222.3507778

[17] Ziheng Jiang, Haibin Lin, Yinmin Zhong, Qi Huang, Yangrui Chen, Zhi Zhang, Yanghua Peng, Xiang Li, Cong Xie, Shibiao Nong, Yulu Jia, Sun He, Hongmin Chen, Zhihao Bai, Qi Hou, Shipeng Yan, Ding Zhou, Yiyao Sheng, Zhuo Jiang, Haohan Xu, Haoran Wei, Zhang Zhang, Pengfei Nie, Leqi Zou, Sida Zhao, Liang Xiang, Zherui Liu, Zhe Li, Xiaoying Jia, Jianxi Ye, Xin Jin, and Xin Liu. 2024. MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs. In 21st USENIX Symposium on Networked Systems Design and Implementation (NSD). USENIX Association, Berkeley, CA, USA, 745–760. https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng

[18] Vijay Anand Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. 2023. Reducing Activation Recomputation in Large Transformer Models. In Proceedings of Machine Learning and Systems (MLSys). MLSys, Miami, FL, USA, 341–353.

[19] ChonLam Lao, Yanfang Le, Kshiteej Mahajan, Yixi Chen, Wenfei Wu, Aditya Akella, and Michael Swift. 2021. ATP: In-Network Aggregation for Multi-Tenant Learning. In 18th USENIX Symposium on Networked Systems Design and Implementation (NSDI). USENIX Association, Berkeley, CA, USA, 741–761. https://www.usenix.org/conference/nsdi21/presentation/lao

[20] Dmitry Lepikhin, Hyouk Joong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. 2021. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. In International Conference on Learning Representations (ICLR). Open Review.net, Amherst, MA, USA, 35 pages. https://openreview.net/forum?id=qrwe7XHTmYb

[21] Wanchao Liang, Tianyu Liu, Less Wright, Will Constable, Andrew Gu, Chien-Chin Huang, Iris Zhang, Wei Feng, Howard Huang, Junjie Wang, Sanket Purandare, Gokul Nadathur, and Stratos Idreos. 2025. TorchTitan: One-stop PyTorch Native Solution for Production Ready LLM Pretraining. In International Conference on Learning Representations (ICLR). OpenReview.net, Amherst, MA, USA, 21 pages. https://openreview.net/forum?id=SFN6Wm7YBI

[22] NVIDIA Corporation. 2023. Matrix Multiplication Background User's Guide. https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html. NVIDIA Deep Learning Performance Documentation, Section 3.2, Wave Quantization.

[23] NVIDIA Corporation. 2025. Megatron-FSDP: High-Performance Fully Sharded Data Parallelism in Megatron-Core. https://docs.nvidia.com/megatron-core/. NVIDIA Megatron-Core Documentation.

[24] NVIDIA Corporation. 2025. Parallel Thread Execution ISA Version 9.0. https://docs.nvidia.com/cuda/parallel-thread-execution/. CUDA Toolkit Documentation.

[25] NVIDIA Corporation. 2026. CUDA C++ Programming Guide: Thread Block Clusters. https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html. CUDA Programming Guide, accessed October 25, 2026.

[26] NVIDIA Corporation. 2026. NVIDIA Collective Communications Library (NCCL) v2.31 Documentation. https://docs.nvidia.com/deeplearning/nccl/. NVIDIA Developer Documentation.

[27] NVIDIA Corporation. 2026. PACE: Parallelism-Aware Collective Engine. https://github.com/NVIDIA/nccl/tree/master/contrib/pace. NCCL contrib software.

[28] Shagnik Pal, Shaizeen Aga, Suchita Pati, Mahzabeen Islam, and Lizy K. John. 2026. FiCCO: Design Space Exploration of DMA-Based Finer-Grain Compute Communication Overlap. In 2026 IEEE International Symposium on Workload Characterization (IISWC). IEEE, Piscataway, NJ, USA, 15 pages. doi:10.1109/IISWC71020.2026.00030

[29] Jason Jong Kyu Park, Yongjun Park, and Scott A. Mahlke. 2015. Chimera: Collaborative Preemption for Multitasking on a Shared GPU. In Proceedings of the Twentieth International Conference on Architectural Support for Programming Languages and Operating Systems. Association for Computing Machinery, New York, NY, USA, 593–606. doi:10.1145/2694344.2694346

[30] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Köpf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. 2019. PyTorch: An Imperative Style, High-Performance Deep Learning Library. In Advances in Neural Information Processing Systems (NeurIPS). Curran Associates, Inc., Red Hook, NY, USA, 8024–8035.

[31] Suchita Pati, Shaizeen Aga, Mahzabeen Islam, Nuwan Jayasena, and Matthew D. Sinclair. 2024. T3: Transparent Tracking & Triggering for Fine-grained Overlap of Compute & Collectives. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems,

Volume 2. Association for Computing Machinery, New York, NY, USA, 1146-1164. doi:10.1145/3620665.3640410

[32] PyTorch Contributors. 2026. Enable Copy Engine All-Gather in FSDP. https://github.com/pytorch/pytorch/pull/176613. PyTorch Pull Request #176613.

[33] Kun Qian, Yongqing Xi, Jiamin Cao, Jiaqi Gao, Yichi Xu, Yu Guan, Binzhang Fu, Xuemei Shi, Fangbo Zhu, Rui Miao, Chao Wang, Peng Wang, Pengcheng Zhang, Xianlong Zeng, Eddie Ruan, Zhiping Yao, Ennan Zhai, and Dennis Cai. 2024. Alibaba HPN: A Data Center Network for Large Language Model Training. In Proceedings of the ACM SIGCOMM 2024 Conference. Association for Computing Machinery, New York, NY, USA, 691–706. doi:10.1145/3651890.3672265

[34] Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani Aminabadi, Ammar Ahmad Awan, Jeff Rasley, and Yuxiong He. 2022. DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale. In Proceedings of the 39th International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 162). PMLR, Cambridge, MA, USA, 18332–18346. https://proceedings.mlr.press/v162/rajbhandari22a.html

[35] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. 2020. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC). IEEE, Piscataway, NJ, USA, 1–16. doi:10.1109/SC41405.2020.00024

[36] Amedeo Sapio, Marco Canini, Chen-Yu Ho, Jacob Nelson, Panos Kalnis, Changhoon Kim, Arvind Krishnamurthy, Masoud Moshref, Dan Ports, and Peter Richtarik. 2021. Scaling Distributed Machine Learning with In-Network Aggregation. In 18th USENIX Symposium on Networked Systems Design and Implementation (NSDI). USENIX Association, Berkeley, CA, USA, 785–808. https://www.usenix.org/conference/nsdi21/presentation/sapio

[37] Aashaka Shah, Vijay Chidambaram, Meghan Cowan, Saeed Maleki, Madan Musuvathi, Todd Mytkowicz, Jacob Nelson, Olli Saarikivi, and Rachee Singh. 2023. TACCL: Guiding Collective Algorithm Synthesis Using Communication Sketches. In 20th USENIX Symposium on Networked Systems Design and Implementation (NSDI). USENIX Association, Berkeley, CA, USA, 593–612. https://www.usenix.org/conference/nsdi23/presentation/shah

[38] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv:1909.08053 https://arxiv.org/abs/1909.08053

[39] Foteini Strati, Xianzhe Ma, and Ana Klimovic. 2024. Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications. In Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys). Association for Computing Machinery, New York, NY, USA, 1075–1092. doi:10.1145/3627703.3629578

[40] Rajeev Thakur, Rolf Rabenseifner, and William Gropp. 2005. Optimization of Collective Communication Operations in MPICH. The International Journal of High Performance Computing Applications 19, 1 (2005), 49–66. doi:10.1177/1094342005051521

[41] Didem Unat, Ilyas Turimbetov, Mohammed Kefah Taha Issa, Doğan Sağbili, Flavio Vella, Daniele De Sensi, and Ismayil Ismayilov. 2026. The Landscape of GPU-Centric Communication. Comput. Surveys 58, 12 (2026), 1–36. doi:10.1145/3813799

[42] Guanhua Wang, Heyang Qin, Sam Ade Jacobs, Xiaoxia Wu, Connor Holmes, Zhewei Yao, Samyam Rajbhandari, Olatunji Ruwase, Feng Yan, Lei Yang, and Yuxiong He. 2024. ZeRO++: Extremely Efficient Collective Communication for Large Model Training. In International Conference on Learning Representations (ICLR). OpenReview.net, Amherst, MA, USA, 12 pages. https://openreview.net/forum?id=gx2BT0a9MQ

[43] Guanhua Wang, Shivaram Venkataraman, Amar Phanishayee, Nikhil Devanur, Jorgen Thelin, and Ion Stoica. 2020. Blink: Fast and Generic Collectives for Distributed ML. In Proceedings of the 3rd Conference on Machine Learning and Systems (MLSys). MLSys, Austin, TX, USA, 15 pages. https://proceedings.mlsys.org/paper_files/paper/2020/hash/cd3a9a55f7f3723133fa4a13628cdf03-Abstract.html

[44] Shibo Wang, Jinliang Wei, Amit Sabne, Andy Davis, Berkin Ilbeyi, Blake Hechtman, Dehao Chen, Karthik Srinivasa Murthy, Marcello Maggioni, Qiao Zhang, Sameer Kumar, Tongfei Guo, Yuanzhong Xu, and Zongwei Zhou. 2023. Overlap Communication with Dependent Computation via Decomposition in Large Deep Learning Models. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1. Association for Computing Machinery, New York, NY, USA, 93–106. doi:10.1145/3567955.3567959

[45] Zezhou Wang, Youjie Li, Zhiqi Lin, Jiacheng Yang, Cong Xie, Guanyu Feng, Zheng Zhong, Ziyue Huang, Hongyu Zhu, Zhi Zhang, Yanghua Peng, and Xin Liu. 2026. veScale-FSDP: Flexible and High-Performance FSDP at Scale. In Proceedings of the 9th Conference on Machine Learning and Systems (MLSys), Industry Track. MLSys, Bellevue, WA, USA, 14 pages. https://proceedings.mlsys.org/paper_files/paper/2026/hash/d5cd70b708f726737e2ebace18c3f71b-Abstract-Conference.html

[46] Zhenning Wang, Jun Yang, Rami G. Melhem, Bruce R. Childers, Youtao Zhang, and Minyi Guo. 2016. Simultaneous Multikernel GPU: Multi-tasking Throughput

Processors via Fine-Grained Sharing. In 2016 IEEE International Symposium on High Performance Computer Architecture (HPCA). IEEE, Piscataway, NJ, USA, 358–369. doi:10.1109/HPCA.2016.7446078

[47] Ruisi Zhang, Tianyu Liu, Will Feng, Andrew Gu, Sanket Purandare, Wanchao Liang, and Francisco Massa. 2024. SimpleFSDP: Simpler Fully Sharded Data Parallel with torch.compile. arXiv:2411.00284 https://arxiv.org/abs/2411.00284

[48] Zhen Zhang, Shuai Zheng, Yida Wang, Justin Chiu, George Karypis, Trishul Chilimbi, Mu Li, and Xin Jin. 2022. MiCS: Near-linear Scaling for Training Gigantic Model on Public Cloud. Proceedings of the VLDB Endowment 16, 1 (2022), 37–50. doi:10.14778/3561261.3561265

[49] Chenggang Zhao, Shangyan Zhou, Liyue Zhang, Chengqi Deng, Zhe Xu, Yibo Liu, Kuai Yu, Jiashi Li, and Liang Zhao. 2025. DeepEP: An Efficient Expert-Parallel Communication Library. https://github.com/deepseek-ai/DeepEP. Open-source software repository.

[50] Wei Zhao, Anand Jayarajan, and Gennady Pekhimenko. 2025. Tally: Non-Intrusive Performance Isolation for Concurrent Deep Learning Workloads. In

Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1. Association for Computing Machinery, New York, NY, USA, 1052–1068. doi:10.1145/3669940.3707282

[51] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, Alban Desmaison, Can Balioglu, Pritam Damania, Bernard Nguyen, Geeta Chauhan, Yuchen Hao, Ajit Mathews, and Shen Li. 2023. PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel. Proceedings of the VLDB Endowment 16, 12 (2023), 3848–3860. doi:10.14778/3611540.3611569

[52] Size Zheng, Jin Fang, Xuegui Zheng, Qi Hou, Wenlei Bao, Ningxin Zheng, Ziheng Jiang, Dongyang Wang, Jianxi Ye, Haibin Lin, Li-Wen Chang, and Xin Liu. 2025. TileLink: Generating Efficient Compute-Communication Overlapping Kernels Using Tile-Centric Primitives. In Proceedings of the 8th Conference on Machine Learning and Systems (MLSys). MLSys, Santa Clara, CA, USA, 16 pages.

## Appendix

### A Full Collective Measurements

This appendix lists the operator measurements behind Sections 2.2, 7.3 and 7.4: the reduce-scatter overlap experiment behind Section 2.2 (Table 4, plotted in Figure 11), the SM-id probe of CTA placement (Table 5), the training-shape replay of Figure 9 (Table 6), and all-gather and reduce-scatter latency and buffer memory across 1–8 nodes (Tables 7 and 8).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//9318a001-55cb-44ff-a3a8-50c031f5a6ff/markdown_2/imgs/img_in_chart_box_126_383_585_618.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A01Z%2F-1%2F%2F859d5d0ab5684176243d65c9005327da92f86202ea4be006affb29eb1181b882" alt="Image" width="37%" /></div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Configuration</td><td colspan="2">RS alone</td><td colspan="3">Victim slowdown (%)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>CTAs</td><td style='text-align: center; word-wrap: break-word;'>(ms)</td><td style='text-align: center; word-wrap: break-word;'>1-wave</td><td style='text-align: center; word-wrap: break-word;'>28-wave</td><td style='text-align: center; word-wrap: break-word;'>Elementwise</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>TIDE, training</td><td style='text-align: center; word-wrap: break-word;'>16 + 4</td><td style='text-align: center; word-wrap: break-word;'>6.96</td><td style='text-align: center; word-wrap: break-word;'>2.9</td><td style='text-align: center; word-wrap: break-word;'>4.2</td><td style='text-align: center; word-wrap: break-word;'>1.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>TIDE, 4+4</td><td style='text-align: center; word-wrap: break-word;'>4 + 4</td><td style='text-align: center; word-wrap: break-word;'>12.02</td><td style='text-align: center; word-wrap: break-word;'>1.3</td><td style='text-align: center; word-wrap: break-word;'>4.0</td><td style='text-align: center; word-wrap: break-word;'>0.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>9.01</td><td style='text-align: center; word-wrap: break-word;'>71.0</td><td style='text-align: center; word-wrap: break-word;'>13.6</td><td style='text-align: center; word-wrap: break-word;'>13.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>13</td><td style='text-align: center; word-wrap: break-word;'>7.45</td><td style='text-align: center; word-wrap: break-word;'>9.7</td><td style='text-align: center; word-wrap: break-word;'>10.6</td><td style='text-align: center; word-wrap: break-word;'>13.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL default</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>6.75</td><td style='text-align: center; word-wrap: break-word;'>69.0</td><td style='text-align: center; word-wrap: break-word;'>13.5</td><td style='text-align: center; word-wrap: break-word;'>7.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL symmetric</td><td style='text-align: center; word-wrap: break-word;'>13</td><td style='text-align: center; word-wrap: break-word;'>5.57</td><td style='text-align: center; word-wrap: break-word;'>11.4</td><td style='text-align: center; word-wrap: break-word;'>10.2</td><td style='text-align: center; word-wrap: break-word;'>13.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL, ≤ 8 CTAs</td><td style='text-align: center; word-wrap: break-word;'>≤ 8</td><td style='text-align: center; word-wrap: break-word;'>14.61</td><td style='text-align: center; word-wrap: break-word;'>67.8</td><td style='text-align: center; word-wrap: break-word;'>7.0</td><td style='text-align: center; word-wrap: break-word;'>7.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL, ≤ 4 CTAs</td><td style='text-align: center; word-wrap: break-word;'>≤ 4</td><td style='text-align: center; word-wrap: break-word;'>26.35</td><td style='text-align: center; word-wrap: break-word;'>2.7</td><td style='text-align: center; word-wrap: break-word;'>3.8</td><td style='text-align: center; word-wrap: break-word;'>4.1</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Figure 11: Reduce-scatter time versus one-wave GEMM slow-down (Table 4). Hollow markers: pre-packed fp32 input.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 4: Concurrent 32 MiB reduce-scatters on 8 nodes at a fixed SM clock (medians of three launches). Bold: lowest slowdown among rows no slower than Stock FSDP2.</div> </div>


Victims: the one-wave GEMM of Section 2.2, a GEMM of about 28 waves, and a 256 MiB elementwise kernel. NCCL rows start from pre-packed fp32 input.

### B Scheduler Characterization

A statically scheduled persistent GEMM launches  $ N_{SM} $ long-running CTAs that loop over tiles in software, so a higher-priority communication kernel must wait for one of them to retire. Dynamic persistent GEMMs based on Cluster Launch Control (CLC) [24], in contrast, request further work from the hardware scheduler at tile boundaries. Table 9 characterizes both with two probes during a running persistent GEMM. A high-priority communication kernel enters a CLC GEMM within two tile boundaries, whereas static or equal-priority scheduling delays it until the final GEMM wave. At low communication duty (one reduce-scatter every 16 GEMMs), cooperative CLC sharing slows the GEMM by 1.4% versus 4.9% with 16 statically reserved SMs under the power cap, and by 1.2% versus 13.7% at a fixed clock. This is cooperative scheduling, not

<div style="text-align: center;"><div style="text-align: center;">Table 5: SM-id probe during a 32 MiB reduce-scatter on 8 nodes at a fixed SM clock (two launches). The probe launches the one-wave GEMM's 32 four-CTA clusters, each CTA filling an SM and recording its SM id and entry and exit timestamps; displaced counts probe CTAs that start after the first wave. Resident CTAs come from a second probe with one CTA on each of the 148 SMs.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Configuration</td><td style='text-align: center; word-wrap: break-word;'>Displaced CTAs (mode)</td><td style='text-align: center; word-wrap: break-word;'>Windows hit (%)</td><td style='text-align: center; word-wrap: break-word;'>Resident CTAs (mean)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>TIDE, training</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>2.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>TIDE, 4+4</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>1.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>65</td><td style='text-align: center; word-wrap: break-word;'>13.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>12.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL default</td><td style='text-align: center; word-wrap: break-word;'>12</td><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>14.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL symmetric</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>7</td><td style='text-align: center; word-wrap: break-word;'>12.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL, ≤ 8 CTAs</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>63</td><td style='text-align: center; word-wrap: break-word;'>7.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>NCCL, ≤ 4 CTAs</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>3.5</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 6: Training-shape replay at a fixed SM clock (medians of three launches of 30 isolated calls).</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Op</td><td style='text-align: center; word-wrap: break-word;'>System</td><td style='text-align: center; word-wrap: break-word;'>Latency p50 (ms)</td><td style='text-align: center; word-wrap: break-word;'>Victim slowdown</td><td style='text-align: center; word-wrap: break-word;'>SM-ms per call</td></tr><tr><td colspan="5">Llama-3.1 70B</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>8.07</td><td style='text-align: center; word-wrap: break-word;'>6.60%</td><td style='text-align: center; word-wrap: break-word;'>218.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>7.23</td><td style='text-align: center; word-wrap: break-word;'>3.05%</td><td style='text-align: center; word-wrap: break-word;'>86.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>TIDE</td><td style='text-align: center; word-wrap: break-word;'>4.90</td><td style='text-align: center; word-wrap: break-word;'>0.33%</td><td style='text-align: center; word-wrap: break-word;'>0.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>14.12</td><td style='text-align: center; word-wrap: break-word;'>11.61%</td><td style='text-align: center; word-wrap: break-word;'>651.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>11.97</td><td style='text-align: center; word-wrap: break-word;'>9.60%</td><td style='text-align: center; word-wrap: break-word;'>584.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>TIDE</td><td style='text-align: center; word-wrap: break-word;'>10.60</td><td style='text-align: center; word-wrap: break-word;'>3.48%</td><td style='text-align: center; word-wrap: break-word;'>44.8</td></tr><tr><td colspan="5">Wan2.2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>3.88</td><td style='text-align: center; word-wrap: break-word;'>7.97%</td><td style='text-align: center; word-wrap: break-word;'>104.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>3.19</td><td style='text-align: center; word-wrap: break-word;'>2.66%</td><td style='text-align: center; word-wrap: break-word;'>38.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AG</td><td style='text-align: center; word-wrap: break-word;'>TIDE</td><td style='text-align: center; word-wrap: break-word;'>2.56</td><td style='text-align: center; word-wrap: break-word;'>0.48%</td><td style='text-align: center; word-wrap: break-word;'>0.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>6.12</td><td style='text-align: center; word-wrap: break-word;'>23.17%</td><td style='text-align: center; word-wrap: break-word;'>265.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>5.24</td><td style='text-align: center; word-wrap: break-word;'>20.63%</td><td style='text-align: center; word-wrap: break-word;'>240.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RS</td><td style='text-align: center; word-wrap: break-word;'>TIDE</td><td style='text-align: center; word-wrap: break-word;'>5.58</td><td style='text-align: center; word-wrap: break-word;'>2.05%</td><td style='text-align: center; word-wrap: break-word;'>19.2</td></tr></table>

preemption: it favors kernels with few short-lived CTAs, such as TIDE's sum and landing kernels, but statically scheduled persistent GEMMs remain non-preemptible.

### C Convergence

The run in Figure 12 trains Qwen3-30B-A3B (128 experts, eight active per token) from random initialization with four 4,096-token sequences per GPU. TIDE uses In-Place; the two Stock FSDP2 runs use the same configuration, so their difference measures ordinary run-to-run variation.

### D Latin-Square Collision-Freedom Proof

PROOF OF THEOREM 4.1. Let  $ c_0 $ be the first contributor in wave  $ w $ and  $ len $ that wave's contributor count. Within any wave  $ w \in [0, W) $, the contributor indices form a contiguous integer interval  $ [c_0, c_0 + len) $ of length  $ len \leq W_{wave} \leq L $. For all remote contributors  $ c \in \{1, \ldots, M-1\} $,  $ c \mod M = c $. If wave  $ w $ contains only remote contributors, their  $ (c \mod M) $ values are  $ len \leq L $ consecutive integers, which are pairwise incongruent modulo  $ L $; thus  $ j(s, c) = (s-c) \mod L $ is injective over wave  $ w $. The only contributor with  $ c \mod M = 0 $ is the own node  $ c = M $, which appears

<div style="text-align: center;"><div style="text-align: center;">Table 7: All-gather latency, min (median) ms, for  $ P = 30 $ tensors. "+ Copy-out" adds FSDP2's fused split_with_sizes_copy; TIDE lands directly. Bold: the fastest path that yields FSDP2's parameter layout; the last column compares medians.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Nodes (GPUs)</td><td style='text-align: center; word-wrap: break-word;'>Shard</td><td style='text-align: center; word-wrap: break-word;'>TIDE-AG (0 SM)</td><td style='text-align: center; word-wrap: break-word;'>NCCL Ring</td><td style='text-align: center; word-wrap: break-word;'>NCCL CE</td><td style='text-align: center; word-wrap: break-word;'>Ring + Copy-out</td><td style='text-align: center; word-wrap: break-word;'>CE + Copy-out</td><td style='text-align: center; word-wrap: break-word;'>vs. Best FSDP2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1 (8 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>0.38 (0.38)</td><td style='text-align: center; word-wrap: break-word;'>0.40 (0.41)</td><td style='text-align: center; word-wrap: break-word;'>0.35 (0.36)</td><td style='text-align: center; word-wrap: break-word;'>0.50 (0.51)</td><td style='text-align: center; word-wrap: break-word;'>0.45 (0.46)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.22 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2 (16 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>1.11 (1.12)</td><td style='text-align: center; word-wrap: break-word;'>1.35 (1.59)</td><td style='text-align: center; word-wrap: break-word;'>1.08 (1.10)</td><td style='text-align: center; word-wrap: break-word;'>1.53 (1.58)</td><td style='text-align: center; word-wrap: break-word;'>1.26 (1.28)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.14 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4 (32 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>2.57 (2.60)</td><td style='text-align: center; word-wrap: break-word;'>2.71 (2.79)</td><td style='text-align: center; word-wrap: break-word;'>3.14 (3.22)</td><td style='text-align: center; word-wrap: break-word;'>3.11 (3.14)</td><td style='text-align: center; word-wrap: break-word;'>3.56 (3.62)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.21 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8 (64 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>5.52 (5.86)</td><td style='text-align: center; word-wrap: break-word;'>5.46 (5.78)</td><td style='text-align: center; word-wrap: break-word;'>7.25 (7.42)</td><td style='text-align: center; word-wrap: break-word;'>6.15 (6.21)</td><td style='text-align: center; word-wrap: break-word;'>7.96 (8.19)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.06 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1 (8 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>1.40 (1.41)</td><td style='text-align: center; word-wrap: break-word;'>1.50 (1.52)</td><td style='text-align: center; word-wrap: break-word;'>1.27 (1.28)</td><td style='text-align: center; word-wrap: break-word;'>1.85 (1.87)</td><td style='text-align: center; word-wrap: break-word;'>1.61 (1.63)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.16 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2 (16 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>4.19 (4.20)</td><td style='text-align: center; word-wrap: break-word;'>5.29 (6.09)</td><td style='text-align: center; word-wrap: break-word;'>4.04 (4.13)</td><td style='text-align: center; word-wrap: break-word;'>5.99 (6.84)</td><td style='text-align: center; word-wrap: break-word;'>4.73 (4.76)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.13 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4 (32 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>9.76 (9.80)</td><td style='text-align: center; word-wrap: break-word;'>10.78 (13.48)</td><td style='text-align: center; word-wrap: break-word;'>12.03 (13.27)</td><td style='text-align: center; word-wrap: break-word;'>12.42 (13.01)</td><td style='text-align: center; word-wrap: break-word;'>13.64 (14.06)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.33 \times $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8 (64 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>20.89 (21.41)</td><td style='text-align: center; word-wrap: break-word;'>21.73 (23.41)</td><td style='text-align: center; word-wrap: break-word;'>28.01 (30.90)</td><td style='text-align: center; word-wrap: break-word;'>24.74 (30.35)</td><td style='text-align: center; word-wrap: break-word;'>31.00 (32.75)</td><td style='text-align: center; word-wrap: break-word;'>$ 1.42 \times $</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 8: Reduce-scatter latency, min (median) ms, and buffer (GiB/GPU) for  $ P = 16 $ bf16 gradients. FSDP2 columns include _chunk_cat; Bare NCCL starts from packed fp32. Bold: lowest among per-parameter paths, and the smaller buffer.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Nodes (GPUs)</td><td style='text-align: center; word-wrap: break-word;'>Output</td><td style='text-align: center; word-wrap: break-word;'>TIDE-RS</td><td style='text-align: center; word-wrap: break-word;'>Stock FSDP2</td><td style='text-align: center; word-wrap: break-word;'>FSDP2+SymmMem</td><td style='text-align: center; word-wrap: break-word;'>Bare NCCL</td><td style='text-align: center; word-wrap: break-word;'>Buffer (TIDE / FSDP2)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1 (8 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>0.41 (0.42)</td><td style='text-align: center; word-wrap: break-word;'>0.59 (0.60)</td><td style='text-align: center; word-wrap: break-word;'>0.60 (0.61)</td><td style='text-align: center; word-wrap: break-word;'>0.39 (0.40)</td><td style='text-align: center; word-wrap: break-word;'>0.29 / 0.28</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2 (16 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>2.08 (2.12)</td><td style='text-align: center; word-wrap: break-word;'>1.67 (1.75)</td><td style='text-align: center; word-wrap: break-word;'>1.16 (1.27)</td><td style='text-align: center; word-wrap: break-word;'>1.30 (1.45)</td><td style='text-align: center; word-wrap: break-word;'>0.58 / 0.53</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4 (32 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>3.70 (3.75)</td><td style='text-align: center; word-wrap: break-word;'>3.39 (4.06)</td><td style='text-align: center; word-wrap: break-word;'>3.06 (3.07)</td><td style='text-align: center; word-wrap: break-word;'>2.69 (2.78)</td><td style='text-align: center; word-wrap: break-word;'>0.61 / 1.03</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8 (64 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>32 MiB</td><td style='text-align: center; word-wrap: break-word;'>6.61 (8.12)</td><td style='text-align: center; word-wrap: break-word;'>6.82 (7.96)</td><td style='text-align: center; word-wrap: break-word;'>6.67 (6.84)</td><td style='text-align: center; word-wrap: break-word;'>5.40 (5.52)</td><td style='text-align: center; word-wrap: break-word;'>0.64 / 2.03</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1 (8 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>1.29 (1.33)</td><td style='text-align: center; word-wrap: break-word;'>2.23 (2.25)</td><td style='text-align: center; word-wrap: break-word;'>2.36 (2.37)</td><td style='text-align: center; word-wrap: break-word;'>1.44 (1.46)</td><td style='text-align: center; word-wrap: break-word;'>0.38 / 1.12</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2 (16 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>7.63 (7.68)</td><td style='text-align: center; word-wrap: break-word;'>6.70 (6.78)</td><td style='text-align: center; word-wrap: break-word;'>4.62 (4.96)</td><td style='text-align: center; word-wrap: break-word;'>5.17 (5.27)</td><td style='text-align: center; word-wrap: break-word;'>2.26 / 2.12</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>4 (32 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>13.93 (13.99)</td><td style='text-align: center; word-wrap: break-word;'>13.67 (14.02)</td><td style='text-align: center; word-wrap: break-word;'>11.64 (11.70)</td><td style='text-align: center; word-wrap: break-word;'>10.66 (11.30)</td><td style='text-align: center; word-wrap: break-word;'>2.38 / 4.12</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>8 (64 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>128 MiB</td><td style='text-align: center; word-wrap: break-word;'>25.02 (25.59)</td><td style='text-align: center; word-wrap: break-word;'>27.69 (34.77)</td><td style='text-align: center; word-wrap: break-word;'>26.42 (27.16)</td><td style='text-align: center; word-wrap: break-word;'>21.62 (23.91)</td><td style='text-align: center; word-wrap: break-word;'>2.51 / 8.12</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 9: Scheduler probes during a persistent GEMM. CLC normal/high: normal/high-priority communication.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>Static or CLC-normal</td><td style='text-align: center; word-wrap: break-word;'>CLC-high</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Communication admission</td><td style='text-align: center; word-wrap: break-word;'>Final GEMM wave</td><td style='text-align: center; word-wrap: break-word;'>≤ 2 tile boundaries</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Added RS latency</td><td style='text-align: center; word-wrap: break-word;'>0.38-0.90 ms</td><td style='text-align: center; word-wrap: break-word;'>0.09-0.54 ms</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GEMM penalty</td><td style='text-align: center; word-wrap: break-word;'>≈ 0 (RS waits)</td><td style='text-align: center; word-wrap: break-word;'>0.015-0.14 ms</td></tr></table>

Admission uses a synthetic communication kernel; latency (relative to no GEMM) and penalty use 64–512 MiB NCCL reduce-scatters submitted 30% into the GEMM, across power-capped and fixed-clock runs.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//9318a001-55cb-44ff-a3a8-50c031f5a6ff/markdown_3/imgs/img_in_chart_box_123_939_587_1220.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A08Z%2F-1%2F%2F9ce472b414d46074cec24c386d04f8688170577d31dd9f5ccf0525e699b4801b" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12: Qwen3-30B-A3B trained from scratch on public C4 (64 GPUs, 1,000 steps). (a) 50-step moving-average loss. (b) Difference from the first Stock run; Section 7.5 reports maxima over the shaded steps 500–1,000.</div> </div>


exclusively as the final element of the last wave  $ w = W - 1 $ alongside remote contributors  $ c \in [(W - 1)W_{\text{wave}} + 1, M - 1] $. Because

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//9318a001-55cb-44ff-a3a8-50c031f5a6ff/markdown_3/imgs/img_in_image_box_649_700_1098_882.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-11-17T11%3A49%3A10Z%2F-1%2F%2F5461171087bdadeee9c466d281da66a32e3f58919da269f1a3b0a3c6c926f264" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 13: Host-time allocation: the host allocates later layers' gradients before the GPU finishes reading layer  $ \ell $, so a GPU-safe release is too late for them to reuse its storage.</div> </div>


 $ W_{\text{wave}} \mid L $ (say  $ L = qW_{\text{wave}} $ for integer  $ q \geq 1 $), the open interval  $ ((W-1)W_{\text{wave}}, W \cdot W_{\text{wave}}) $ contains no multiple of  $ W_{\text{wave}} $, and hence no multiple of  $ L = qW_{\text{wave}} $. Therefore, every remote contributor in the final wave satisfies  $ c \bmod L \neq 0 = (M \bmod M) \bmod L $, and  $ j(s, c) $ is strictly injective across every wave w.

For non-divisor test widths  $ W_{wave} \nmid L $, the final wave can straddle a multiple of L alongside the own node  $ c = M $ (e.g., at  $ M = 9, L = 8 $,  $ W_{wave} = 3 $, wave  $ w = 2 $ holds  $ c \in \{7, 8, 9\} $, and  $ c = 8 $ and  $ c = 9 $ both have (c mod 9) mod 8 = 0), so the planner checks the per-wave inbox block bitmask and rejects such configurations. An offline regression test covers  $ M \in [2, 1024] $ at L = 8: all 458,304 accepted base plans ( $ M, W_{wave}, k, me $), where  $ me $ selects the memory-efficient variant, are collision-free and stale-block free, and 65,472 colliding plans are rejected; sub-slice pass counts  $ n_{part} \in \{2, 3, 4\} $ are checked separately for every eligible base plan.

Algorithm 1 Two-Phase Pipelined TIDE-RS (Epoch e, Bank b = e mod 2)

Require: Gradients  $ \{G_{p}\} $, output out, events readyEv, gateEv, readEv, stream  $ s_{comm} $
Read phase (waits only on readyEv)
1: for  $ J = 1 \ldots min(n_{out}, D_{rem}) $ do
2: wait until  $ outbox[b][J \mod n_{out}] $ is reusable
3: push and sum destination J; record sumEv[b][J]
4: end for
5: sum own-node partials into bank-b spares
6: if  $ n_{out} \geq D_{rem} $ then record readEv
7: end if
Network phase (behind call e - 1 and gateEv)
8: for wave w = 0  $ \ldots W - 1 $ with buffer generation q = w mod 2 do
9: for each k-way round in wave w do
10: wait for sums and credits; issue striped puts; wait for arrivals
11: mark sent outbox blocks reusable
12: if an unsummed destination remains then
13: sum it into the newly reusable block; record final readEv when all sources are consumed
14: end if
15: end for
16: copy the own-node spare if present; land wave w; mark buffer generation q reusable
17: end for
18: signal credits and record network-order completion

### E Pipeline Protocol Details

Rejected release schedules. Three alternatives motivate the split used in Section 5.2. First, returning read completion while consecutive calls shared one outbox bank tied the read event to the previous call's network phase and lengthened compute-stream waits. Second, forcing the compute stream to wait at a mid-layer release point exposed local-read latency on the critical path. Third, record_stream and event-polling release preserved GPU safety but occurred too late in host time (Figure 13); peak reserved memory grew because allocations for two later layers had already been enqueued.

Detailed event protocol. Let  $ D_{rem} = n_{part}(M - 1) $ be the number of remote destination blocks across all passes. Algorithm 1 gives the full schedule; a missing prefetch gate is treated as an already-complete event. Here J indexes remote destination blocks,  $ \text{outbox}[b] $ is bank b's reusable send storage, and  $ s_{comm} $ is the communication stream. Events readyEv, gateEv, and readEv signal source availability, the prefetch gate, and source-read completion;  $ \text{sumEv}[b][J] $ signals local reduction for destination J.

Protocol invariants. The implementation checks four invariants with fault-injection negative tests: (I1) every contributor lands exactly once and stale blocks from the previous use of the same buffer generation are zeroed; (I2) gradients or slot copies remain live through readEv; (I3) staging, outbox, and inbox storage is reused only after its previous consumer completes; and (I4) every event or memory-op wait has an earlier producer in the common collective order.

CUDA hardware work queues. With the default eight CUDA connections, blocking memory operations from the network phase aliased onto the same hardware FIFO as later local reads and stretched the read span; raising CUDA_DEVICE_MAX_CONNECTIONS to 32 removed the observed aliasing. This is an empirical requirement: CUDA does not guarantee each stream its own hardware queue.

### F FSDP2 Adapter and Expert Subgroups

Position-aware ring slots and ring-tail folding. Under FSDP2's default prefetch depth of 1, at most two ring groups are unsharded at once, so group g (in execution order) uses all-gather slot g mod 2, and TIDE sizes each slot for the groups assigned to it rather than for the global maximum. The final Transformer block (reshard_after_forward=False) is live only across the turn-around boundary and alternates with its predecessor like a ring group; TIDE folds it into the 2-slot ring and re-shards it after forward during no-gradient validation, saving a dedicated full-size slot.

Zero-offset views and PyTorch MemPool accounting. FSDP2 builds unsharded parameters with torch.as_strided at storage_offset=0, and EMA validation's copy.deepcopy of get_model_state_dict() raises invalid python storage if a DTensor's local tensor has a non-zero storage offset. TIDE's C++ adapter therefore roots a fresh at::Storage at the arena offset, with storage_offset() == 0 and its own version counter. To make symmetric arenas visible to torch.cuda.memory_reserved(), TIDE allocates the arena inside a torch.cuda.MemPool, registers the 2 MiB-aligned pointer with NCCL, and avoids a reference cycle.

Expert-parallel ($L_{\text{sub}} = 1$) rail lanes and HSDP. When MoE routed experts are sharded across $E_{\text{ep}} = L = 8$ modulo subgroups of size $N/E_{\text{ep}}$, each subgroup has $L_{\text{sub}} = 1$ rank per node ($M$ rail peers, no LSA peers), and TIDE specializes both collectives on a dedicated lane. All-gather runs $\lceil \log_2 M \rceil$ recursive-doubling RDMA rounds directly from landing to landing, with no receive-stage memory or copy-engine scatters. Reduce-scatter skips Level 1 staging, sends bf16 pieces across four rail parts into a double-buffered inbox, and uses a fixed eight-source TMA sum to combine the arriving blocks and own contribution in fp32. Under HSDP, the shard-group output proceeds to FSDP2's replica all-reduce.

### G Device-Initiated Path and Sizing Solver

Device-initiated network phase. When GIN runs over GDAKI, the optional device path runs the network phase as one 1-CTA kernel per wave plus a 1-CTA finalizer on a highest-priority stream. Before launching the kernel for wave w, the host queues waits for that wave's Level 1 sums and, for  $ w \geq 2 $, for the landing of wave w - 2, which last used the same inbox buffer generation. In each round, the kernel waits for per-peer credits, issues striped gin. put calls with a strong signal on the last chunk per peer and RMA context, waits for incoming data signals, and flushes its contexts before an outbox block is reused. Waits are timed against %globalt timer because SM cycle counters stretch under clock throttling. On timeout, the kernel records the NIC send-queue state in mapped host memory and parks in a loop of volatile reads, which the compiler cannot remove as a side-effect-free infinite loop; its completion event therefore never fires, and the host monitor exits fail-stop.

RoCE traffic-class alignment. GDAKI queue pairs do not inherit the NIC's global traffic class and otherwise use a lossy priority that can stall under congestion, so TIDE sets NCCL_GIN_IB_TC to the traffic class of the host RMA path before creating communicators.

Analytical sizing solver equations. With input itemsize  $ b_{\text{grad}} \in \{2, 4\} $ and wire time  $ t_{\text{NIC}} = (M - 1) S_{\text{fp32}} / \text{BW}_{\text{NIC}} $, the first-order solver selects $C_{\mathrm{sum}}$ and $C_{\mathrm{mc}}$. Here $\mathrm{BW}_{\mathrm{NIC}}$ is sustained per-rail throughput, $C_{\mathrm{sum}}$ and $C_{\mathrm{mc}}$ are sum and landing CTA budgets, $\mathrm{BW}_{\mathrm{sum}}$ and $\mathrm{BW}_{\mathrm{land}}$ their per-CTA rates, and $\mathrm{BW}_{\mathrm{cap}}$ the landing fabric ceiling:

 $$ C_{\mathrm{s u m}}=\left\lceil\gamma_{\mathrm{skew}}\cdot\left(\frac{L b_{\mathrm{grad}}}{4}+1\right)\frac{\mathrm{BW}_{\mathrm{NIC}}}{\mathrm{BW}_{\mathrm{sum}}}\right\rceil, $$ 

 $$ C_{\mathrm{m c}}=\min\left(\left\lfloor\frac{\mathrm{B W_{c a p}}}{\mathrm{B W_{l a n d}}}\right\rfloor,\left\lceil\frac{S_{\mathrm{f p32}}/n_{\mathrm{p a r t}}}{\eta_{\mathrm{t a i l}}\cdot t_{\mathrm{N I C}}\cdot\mathrm{B W_{l a n d}}}\right\rceil\right), $$ 

where  $ \gamma_{skew} = 1.5 $ absorbs arrival skew and  $ \eta_{tail} = 0.05 $ bounds the final-wave landing tail to 5% of  $ t_{NIC} $. Let  $ N_{rounds}(M - 1, k, W_{wave}) $ count network rounds for  $ M - 1 $ contributions at wave width  $ W_{wave} $ and at most  $ k $ transfers per round;  $ t_{rnd} $ is calibrated wait overhead. Round width  $ k $ starts at  $ \min(2, M - 1) $ and doubles up to  $ k_{max} = 4 $ whenever  $ N_{rounds}(M - 1, k, W_{wave}) \cdot t_{rnd} > 0.10 \cdot t_{NIC} $ and doubling  $ k $ reduces the round count. On the evaluation platform, calibration gives  $ BW_{NIC} = 47.5 $ GB/s,  $ BW_{sum} = 99 $ GB/s/CTA,  $ BW_{land} = 21 $ GB/s/CTA in situ with a 90 GB/s fabric ceiling, and  $ t_{rnd} = 1.3 $ ms.

