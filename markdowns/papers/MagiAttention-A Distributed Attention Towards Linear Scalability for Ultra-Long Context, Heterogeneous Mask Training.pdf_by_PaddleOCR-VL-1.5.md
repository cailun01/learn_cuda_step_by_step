# MagiAttention

A Distributed Attention Towards Linear Scalability for Ultra-Long Context, Heterogeneous Mask Training

### Overview

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_0/imgs/img_in_image_box_91_414_1101_1011.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A07Z%2F-1%2F%2F9d69c492fbaa871b92ac5f8f13817f8d829f4ade9273932695063d4f07635910" alt="Image" width="84%" /></div>


<div style="text-align: center; margin-bottom: 2em;">Fig. 1 Overview of MagiAttention: (1) FFA - an optimized kernel based on Flash-Attention 3, further supports flexible mask patterns; (2) The dispatch solver shards ultra-long data and dispatches for load-balanced computation; (3) GroupCast and GroupReduce primitives eliminate redundant communication; (4) The overlap solver adaptively partitons multi-stage computation/communication for optimal overlap; (5) Forward and backward timelines scheduled by MagiAttention. With all components together, MagiAttention enables linear scalability in training with ultra-long contexts and heterogeneous masks.</div>


Training large-scale video-generation models faces two tightly coupled challenges: (1) ultra-long contexts—reaching millions of tokens (e.g., ~4M)—which make attention prohibitively expensive in compute and memory, and (2) highly heterogeneous, irregular attention masks (e.g., block-causal + Patch-and-Pack) that break assumptions of existing kernels and distributed layouts, leading to fragmentation, load imbalance, wasted padding, and large communication overhead.

These same constraints also affect (multimodal) LLMs that aim to support ultra-long histories and flexible masking for agentic tasks with large retrievals and deep reasoning. Therefore, we require an efficient, mask-flexible, and scalable distributed attention solution.

To address these challenges, we propose `MagiAttention`, which targets these bottlenecks with kernel-level flexibility, while achieving distributed-level linear scalability across a broad range of training scenarios, particularly for those involving ultra-long contexts and heterogeneous masks like  `Magi-1`.

## Introduction

Training large-scale autoregressive diffusion models for video generation (e.g.,  `Magi-1`) creates two tightly coupled system challenges. First, training contexts can reach millions of tokens, so naive quadratic attention or inadequately sharded algorithms quickly become infeasible in both compute and memory. Second, practical data pipelines—for example, block-causal attention combined with Patch-and-Pack (PnP) processing  $ \underline{\text{Dehghani et al., 2023}} $ — produce highly heterogeneous, irregular masks and variable sequence lengths that violate assumptions made by standard attention kernels and distributed layouts. The combined effect is severe fragmentation, imbalanced compute across ranks, excessive padding, and large, often redundant, communication volumes.

Prior context-parallel solutions [Chen et al., 2024, Fang and Zhao, 2024, Gu et al., 2024, Jacobs et al., 2023, Liu et al., 2023] partially mitigate these issues but introduce new limitations: head-sharded designs impose divisibility constraints and reduce flexibility, ring-style P2P schemes scale but incur large communication and redundancy under sparse/varlen masks. While recent efforts [Ge et al., 2025, Wang et al., 2024, Zhang et al., 2024, NVIDIA, 2025] dynamically adjust CP sizes to avoid unnecessary sharding and redundant communication for shorter sequences, they still incur extra memory overhead for NCCL buffers and involve complex scheduling to balance loads and synchronize across different subsets of ranks.

Crucially, existing methods do not simultaneously (1) provide a unified, distributable representation for a wide class of mask patterns, (2) guarantee balanced compute across context-parallel (CP) ranks for arbitrarily structured masks, and (3) eliminate unnecessary data movement while enabling robust compute/communication overlap.

MagiAttention addresses these gaps by prioritizing kernel-level flexibility together with distributed-level scalability, which depends on meeting the following fundamental conditions:

+ Linearly Scalable Attention Kernel: The performance of the attention kernel should not degrade as CP size increases. To this end, we introduce  $ \underline{\text{Flex-Flash-Attention}} $, an extension of FlashAttention-3 (FA3), which natively considers the efficiency impact of attention mask partitioning in distributed environments. It supports distributable mask representations with a tailored kernel implementation to ensure scalability while accommodating a broader range of attention mask types.

+ Balanced Computational Workloads: Imbalances in the computational load across CP ranks lead to unavoidable idle bubbles that hinder scalability. MagiAttention is natively designed to ensure  $ \underline{\text{Computation Load Balancing}} $, mitigating such inefficiencies.

+ Full Overlap of Communication and Computation: Without sufficient overlap, increasing CP size results in communication-induced idle time on GPUs, impairing scalability.

MagiAttention introduces novel [Zero-Redundant Communication Primitives](#zero-redundant-communication-primitives) to minimize communication overhead, along with an [Adaptive Multi-Stage Overlap](#multi-stage-computationcommunication-overlap) strategy that enables effective communication-computation overlap.

By coordinating a mask-flexible kernel, a load-balancing dispatcher, and zero-redundancy communication with adaptive overlap, MagiAttention supports a broad spectrum of attention patterns while delivering distributed-level linear scalability across realistic ultra-long and heterogeneous training workloads.

Below, we briefly review current CP strategies in  $ \underline{\text{Related Work}} $, present the key designs in  $ \underline{\text{Methodology}} $, and report comprehensive experimental results that validate the approach in  $ \underline{\text{Experiments}} $.

We further elaborate upon preliminaries, extended functionalities, optimization techniques, and next-generation design in  [Miscellaneous](#miscellaneous), followed by the [Future Work](#future-work) section. Our evolving exploration seeks to broaden the scope and redefine the frontiers of distributed attention, optimizing its performance for large-scale model training and extending its efficacy to inference scenarios in the future.

## Related Work

To handle ultra-long contexts, context parallelism (CP) is essential, but existing CP strategies do not meet the real-world demanding settings.

DeepSpeed's  $ \underline{\text{Ulysses}} $  $ \underline{\text{Jacobs et al., 2023}} $ uses head-sharded attention with All-to-All transforms; it is easy to integrate but requires the number of heads to be divisible by the CP size, limiting scalability (e.g., GQA and when combined with head-aware tensor parallelism)  $ \underline{\text{Korthikanti et al., 2022, Shoeybi et al., 2020}} $.

Ring-Attention [Li et al., 2021, Liu et al., 2023, Wang et al., 2024] keeps sequence-sharded activations and relies on multi-stage ring-style P2P communication for online attention and overlap [Dao et al., 2022, Rabe and Staats, 2021, Wang et al., 2022]. It scales better than head-sharding but incurs large communication volumes and inefficient P2P primitives as CP size grows. Hybrid 2D schemes like  $ \underline{\text{USP}} $  $ \underline{\text{Fang and Zhao, 2024}} $ and  $ \underline{\text{LoongTrain}} $  $ \underline{\text{Chen et al., 2024, Gu et al., 2024}} $ combine  $ \underline{\text{Ulysses}} $ and  $ \underline{\text{Ring-Attention}} $ to reduce their weaknesses but still lack the fundamental efficiency and scalability needed for ultra-long contexts.

Irregular masks (e.g., varlen) worsen these issues (see  $ \underline{\text{Fig. 2}} $ below). Naive sequential even sharding creates uneven mask-area distribution and imbalanced compute across ranks. Custom zigzag sharding  $ \underline{\text{zhuzilin, 2024}} $ can rebalance specific varlen causal patterns but causes fragmentation, excessive padding, and kernel slowdowns, and it does not generalize to patterns such as the varlen block-causal mask used in autoregressive video generation for  `Magi-1`.

<div style="text-align: center;"><div style="text-align: center;">Ring-Attention Customized Sharding for Load-Balance</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_3/imgs/img_in_chart_box_101_574_337_860.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A09Z%2F-1%2F%2Ffac0853e2b092692c0c15ace3042d2e5273632cc2ca5e5669febb5ca2e20aa96" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_3/imgs/img_in_chart_box_349_575_585_862.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A09Z%2F-1%2F%2F357818d4292a57120fa6f2447aa31e2c4ff07c77aa0e6830f036217072eb1051" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_3/imgs/img_in_chart_box_602_575_838_861.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2F7713c15cd432db5c2537c0813d4d59db58333c9e3631c18ce62ec7fe7bbee8d6" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_3/imgs/img_in_chart_box_857_524_1094_858.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2F4590a66158e1df6d0ffff06c0c52470c32ec7911d2b6803021e5a3edfa0c8798" alt="Image" width="19%" /></div>


<div style="text-align: center; margin-bottom: 2em;">Fig. 2 Illustration of Ring-Attention's sharding strategies for load balancing: (a) full mask — sequential sharding across the global mask; (b) causal mask — tailored zigzag sharding [zhuzilin, 2024]; (c) varlen full mask — sequential sharding per packed sample; (d) varlen causal mask — per-sample zigzag sharding, which increases fragmentation and padding and degrades performance.</div>


Second, communication overhead worsens under sparse varlen masks because entire sequence chunks are transferred to all CP ranks—even when many ranks do not need them—yielding over 30% redundant communication, as shown in Zero-Redundant Communication Primitives. Third these inefficiencies undermine pipeline compute-communication overlap: imbalanced workloads and excessive communication make overlap fragile and constrain scalability.

Recent efforts like  $ \underline{\text{DCP}} $  $ \underline{\text{[Ge et al., 2025, Wang et al., 2024, Zhang et al., 2024]}} $ and  $ \underline{\text{Hybrid-CP [NVIDIA, 2025]}} $ reduce redundant sharding by dynamically assigning CP group sizes per sample based on sequence length. However, they introduce significant scheduling complexity, frequent cross-group synchronization, and extra NCCL buffer memory, lacking of a bottom-up redesign required for robust, mask-flexible, and scalable distributed attention.

## Methodology

#### Flex-Flash-Attention

##### AttnSlice Representation

Flash-Attention [Dao, 2023, Dao et al., 2025, Dao et al., 2022, Shah et al., 2024] delivers high throughput, memory efficiency, and native support for varlen-packed inputs, making it a cornerstone for large-scale training. However, its kernels assume regular mask structure and do not handle irregular, rank-distributed masks efficiently—causing fragmentation, load imbalance, excess padding, and higher communication—so a mask-flexible kernel that preserves Flash-Attention's performance is required [Dong et al., 2024, PyTorch, n.d., Wang et al., 2025].

Therefore, we introduce  $ \underline{\text{Flex-Flash-Attention}} $ (FFA), a kernel designed for distributed settings that flexibly handles diverse attention masks.  `FFA` adopts a  $ \underline{\text{distributable}} $ representation that decomposes an irregular mask into multiple computational units called AttnSlice. Each AttnSlice is the triplet (QRange, KRange, MaskType), denoting a submask confined to a contiguous 2D query-key region (see  $ \underline{\text{Fig. 3}} $ below).

Decompose the original mask into AttnSlice ① ~ ⑤ Rearrange into AttnSlice ⑥ ~ ⑩ for Distributed Attention

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//b31347c3-4039-4770-ad50-8f08376bad93/markdown_4/imgs/img_in_image_box_91_766_1102_1087.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F4f1d5d4ee0eebf53dda9ec56dc552d24f62ff2fc4b9947b99c054f013f88f050" alt="Image" width="84%" /></div>




Fig. 3 Illustration of the AttnSlice formulation for an irregular mask. The mask is decomposed into multiple AttnSlice units, allowing fractal patterns to be re-expressed after redistribution across CP ranks to support distributed attention. Note that computation load balancing across CP ranks is not considered in this illustration.

As illustrated in  $ \underline{\text{Fig. 4}} $ below, this formulation expresses a wide range of attention masks—including the varlen block-causal mask used in  `Magi-1`—as compositions of multiple triplets. These representations remain valid after sharding and rearrangement across ranks, making  `FFA` well suited for distributed attention computation.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_0/imgs/img_in_chart_box_89_66_1123_461.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A08Z%2F-1%2F%2Fd1ee8b7b003d839f3350b0173a9c49cb8c2e4e28fa083cf21453ae0b159942b7" alt="Image" width="86%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 4 Examples of mask patterns expressed using AttnSlice: (a)–(d) are standard FA3-compatible patterns; (e)–(h) are irregular masks beyond Flash-Attention's capability—e.g., the varlen block-causal mask—which FFA handles seamlessly while preserving FA3-comparable performance.</div> </div>


##### AttnSlice-level Parallelism in FFA

Built on Flash-Attention 3 (FA3) kernels [Shah et al., 2024], FFA leverages Hopper GPUs' TMA feature [NVIDIA, 2024] and implements AttnSlice-level parallelism with atomic operations for correctness (illustrated in Fig. 5 below). FFA delivers MFU comparable to FA3 while supporting the flexible AttnSlice formulation—see Attention Kernel Benchmark for detailed performance and flexibility comparisons.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_0/imgs/img_in_image_box_90_999_1096_1382.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A09Z%2F-1%2F%2F7cea3220da08d176c6983e52b78431aaec04fd66173a6c2a4ab73bc6b4a51801" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 5 Illustration of the FFA forward and backward kernels: data loading, on-chip computation, and atomic reduction for slice-level parallelism.</div> </div>


#### Basic Mask Types in AttnSlice

Although most mask patterns can be expressed with AttnSlice using the common types {FULL, CAUSAL}, some patterns—e.g., sliding-window—become inefficient because they require expressing each row individually. To represent such patterns compactly, we introduce two additional mask types, {INV-CAUSAL, BI-CAUSAL}. The following  $ \underline{\text{Fig. 6, Fig. 7, and Fig. 8}} $ illustrate examples of the current 4 supported mask types.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_104_308_314_589.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2F891ff867bfac1dc5220f0bf643c030bbbce811daf0ed2d3fcfad6fb3ad6f321e" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_362_308_571_588.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2F45b419e2d2277bc53327efea06ae477555a44fbaeda60c1cf16068ea05135a69" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_620_310_829_587.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2Ff1f2cfc3cbed0e6cab75f612fe81726793899f9cfe8575cf015bc7e3ebf6c77a" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_880_309_1086_585.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A10Z%2F-1%2F%2F192e5d0f7b92039cc410de8fc661bab2a449243a0456265112055fe02212aa8b" alt="Image" width="17%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 6 Illustrates the four supported mask types for seqlen_q == seqlen_k. Note: in this setting, BI-CAUSAL reduces to a mask where only the principal diagonal cells are valid.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_104_737_315_1018.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2Fd4c259bb6266e76715b95191a5398965b1ec4b79f4135c38395920e86241e589" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_362_737_571_1017.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F33de37aaa1af25c9ee4d57ffb0422ea08d51bc4437247a0e2f2b8f7313c71326" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_621_739_829_1017.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F87a218eb875494e9d0d024e658f3dbbb2e6416f18e07cb882330a25d9d6a8eb5" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_880_742_1086_1013.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2Ff7a879a19b656c5e008ed8277bdda68c58cbe6ad86ff9f89a135967a92404f9d" alt="Image" width="17%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 7 Illustration of the four supported mask types when seqlen_q < seqlen_k. This configuration commonly occurs when employing INV-CAUSAL and BI-CAUSAL masks.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_104_1166_315_1446.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F302abb3c9f6c5952309b56f329bcdc24089e13aaf55d29db9cf1ff7edb06735e" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_362_1168_571_1446.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F4cf26387ec49b803f75b2f3f8fd491db6c2a5fb7e0ea1c559638373c4b3a1ca8" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_621_1169_830_1444.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A12Z%2F-1%2F%2F24368d6b074000822031f92cf673347728cb8356bcfd625672df989923c69965" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_1/imgs/img_in_chart_box_880_1169_1086_1442.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A12Z%2F-1%2F%2F1a257e172c228a6f610829e7dd44c4f908c837830673382934d51e181c4eac04" alt="Image" width="17%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 8 Illustration of the four supported mask types for seqlen_q > seqlen_k. Note that BI-CAUSAL is empty and contains no valid cells.</div> </div>


Using the four supported mask types, we illustrate common sliding-window-style masks expressed via the AttnSlice formulation (see  $ \underline{Fig. 9} $ below).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//cb733537-fc08-4565-9240-58668f58ff25/markdown_2/imgs/img_in_chart_box_91_180_1101_433.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A13Z%2F-1%2F%2Fc5c0e3c5f20aff92e076ed2c4fa6147d34205a52f931a48637b06b4b0508b89e" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 9 Examples of common sliding-window-style mask patterns formulated by AttnSlice.</div> </div>


### Computation Load-Balancing

##### Dispatch Solver

In context-parallel training, heterogeneous attention masks across CP ranks create imbalanced computational workloads.  `Ring-Attention` (see  [Related Work](#related-work)) uses a partitioning strategy tailored to causal masks and therefore does not generalize to arbitrary patterns. To address this, we propose a generic, efficient  `dispatch solver` that balances workload across CP ranks for diverse attention types.

Concretely, we adopt a chunk-wise permutable sharding: partition the global mask evenly along the query dimension into chunks, each associated with a submask area  $ \{(C_i, \text{Area}(C_i))\}_{i=1}^n $, where  $ C_i $ denotes the i-th chunk,  $ \text{Area}(C_i) $ is its mask area,  $ n = \frac{\text{seqlen}}{\text{chunk\_size}} $, and  $ \text{chunk\_size} $ is a tunable granularity parameter.

These chunks are assigned equally to cp_size buckets so every bucket contains the same number of chunks (preserving token-level balance for non-attention stages). Each bucket's total mask workload is the summed submask area, written as  $ \{(B_j, \text{SumArea}(B_j))\}_{j=1}^{cp\_size} $.

Under this formulation, load balancing reduces to a combinatorial assignment problem: find an optimal mapping  $ f^* : \{C_i\}_{i=1}^n \to \{B_j\}_{j=1}^{cp\_size} $ that minimizes the maximum per-bucket area, as shown in the Eq (1) below.

$$
\begin{aligned}
f^* &= \arg\min_{f} \max_{j} \text{SumArea}(B_j) \\
\text{s.t.}\quad |B_j| &= \frac{n}{cp\_size}, \quad seqlen \bmod (cp\_size \times chunk\_size) = 0
\end{aligned}
\tag{1}
$$

Since this problem is NP-hard and mask patterns change across micro-batches, solving it exactly per iteration is impractical. We therefore use a practical greedy Min-Heap algorithm (illustrated in Fig. 10 below) that runs in  $ O(n \log n) $ and yields a fast, effective assignment with minimal runtime overhead.

Algorithm 1 Greedy Load-Balance Dispatch Algorithm via Min-Heap

Require: Chunk-area pairs  $ \{(C_i, Area(C_i))\}_{i=1}^n $, number of buckets  $ cp\_size $ ( $ cp\_size \mid n $)

Ensure: A dispatch mapping minimizing maximum bucket workload

1: Sort chunks  $ \{C_i\}_{i=1}^n $ in descending order by Area( $ C_i $)

2: Compute chunk capacity per bucket:  $ chunk\_per\_bucket \leftarrow n/cp\_size $

3: Initialize buckets: workload counters  $ W \leftarrow [0]^{cp\_size} $, chunk counters  $ count \leftarrow [0]^{cp\_size} $, and mapping  $ B_j \leftarrow \emptyset $,  $ \forall j $

4: Initialize min-heap  $ \mathcal{H} $ with tuples  $ (0, j) $ for each bucket  $ j \in [1, cp\_size] $

5: for each chunk  $ C_i $ in sorted order do

6: repeat

7:  $ (w_{\min}, j_{\min}) \leftarrow \text{extract-min}(\mathcal{H}) $

8:  $ \text{until count}[j_{\min}] < \text{chunk\_per\_bucket} $  $ \{\text{Select least-loaded bucket that is not full}\} $

9: Assign chunk:  $ B_{j_{\min}} \leftarrow B_{j_{\min}} \cup \{C_i\} $

10: Update workload and count:

 $ W[j_{\min}] \leftarrow W[j_{\min}] + \text{Area}(C_i) $,  $ count[j_{\min}] \leftarrow count[j_{\min}] + 1 $

11: Insert updated tuple  $ (W[j_{\min}], j_{\min}) $ back into  $ \mathcal{H} $

12: end for

13: return Bucket assignments  $ \{B_j\}_{j=1}^{cp\_size} $ and maximum bucket workload  $ \max_j W[j] $

<div style="text-align: center;"><div style="text-align: center;">Fig. 10 Greedy Load-Balance Dispatch Algorithm via Min-Heap</div> </div>


##### Static Attn Solver

Upon dispatching tensors along the seqlen dimension into n chunks, the global mask is partitioned into  $ n^{2} $ submasks and each CP rank is assigned with n submasks. Since each rank can process only one "host" submask along the principal diagonal of the global mask using local tensors, the remaining n−1 "remote" submasks require communication. This yields two essential but non-trivial meta structures:

- (1)  $ \underline{\text{CalcMeta}} $ : Encodes each submask as AttnSlice instances per rank (and per stage if using  $ \underline{\text{multi-stage overlap}} $) and supplies the arguments required by the  `FFA` kernels for calculation.

- (2) CommMeta: Describes the data exchanges with other CP peers—what input tensors to fetch for FFA and how to reduce partial outputs per rank (and per stage if using  $ \underline{\text{multi-stage-overlap}} $—producing the arguments for  $ \underline{\text{GroupCast/GroupReduce}} $ kernels for communication (see  $ \underline{\text{group collective primitives}} $ for details).

To produce these, we design the  $ \underline{\text{attn solver}} $ data structure: it consumes the  $ \underline{\text{dispatch solver}} $ output and emits the  $ \underline{\text{CalcMeta}} $ and  $ \underline{\text{CommMeta}} $ needed to run distributed attention (forward and backward), i.e., the argument bundles for  `FFA` and  $ \underline{\text{GroupCast/GroupReduce}} $ on each CP rank and stage. And we initially provide the  $ \underline{\text{static attn solver}} $ implementation that builds  $ \underline{\text{CalcMeta}} $ and  $ \underline{\text{CommMeta}} $ during the data preprocessing stage from the  $ \underline{\text{dispatch solver}} $ results, then invokes the  $ \underline{\text{overlap solver}} $ to derive multi-stage schedules.

However, this $ \underline{\text{static attn solver}} $ is based on the strong assumption that the global mask is static, i.e. (1) known at the data-processing stage for each micro-batch and (2) remains unchanged across the whole forward/backward passes at all attention layers. It also restricts to the $ \underline{\text{kv-comm only scheduling}} $, that only KV-related tensors are allowed to be communicated while QO-related tensors stay local—limiting scheduling flexibility and overlap potential.

##### Dynamic Attn Solver

The  $ \underline{\text{static attn solver}} $ handles most standard training cases but is limited and suboptimal for dynamic mask scenarios—e.g., layer-varying hybrid attention  $ \underline{\text{[MiniMax et al., 2025]}} $ or dynamic sparse masks determined at runtime  $ \underline{\text{[DeepSeek-AI et al., 2025, Yuan et al., 2025]}} $.

To address this, we are developing an experimental  $ \underline{\text{dynamic attn solver}} $ that dynamically balances computation (w/o relying on initial dispatch results by  $ \underline{\text{dispatch solver}} $) and minimizes communication under general  $ \underline{\text{scheduling with go-comm enabled}} $, relaxing the heuristics of the current  $ \underline{\text{kv-comm only scheduling}} $. Then it will be able to generate  $ \underline{\text{CalcMeta}} $ and  $ \underline{\text{CommMeta}} $ on-the-fly with negligible overhead during each attention-layer forward pass.

See the separate [blog post](https://sandai-org.github.io/MagiAttention/docs/v1.1.1/blog/dynamic_solver.html) for more details about the motivation, design, implementation, and preliminary results of the $ \underline{\text{dynamic attn solver}} $.

#### Zero-Redundant Communication Primitives

#### Ring P2P Redundancy Analysis

Ring-style implementations rely on point-to-point (P2P) send/recv primitives that lack fine-grained communication control, causing unnecessary data movement. To quantify this, we record remote key-value (KV) requests and their gradients (dKV) under a causal mask as a simple example shown in Fig. 11: in the forward pass  $ KV_{0} $ must be sent to all devices via  $ \underline{\text{BroadCast}} $, while  $ dKV_{0} $ requires to be reduced via  $ \underline{\text{AllReduce}} $ during the backward. However,  $ KV_{7} $ is required ONLY locally for its host  $ rank_{7} $ yet still circulates across all devices. This redundant even dissemination—and its cost—becomes more severe for varlen mask patterns.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//40f0dcf9-7f3e-439b-b9ac-57bfcb4f0a1d/markdown_0/imgs/img_in_chart_box_90_276_1100_474.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A07Z%2F-1%2F%2F8f8484edcbcc55667c52ff1f7cb2f1ad7109146744b9e568143d8797f92f5441" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) KV multi-stage ring p2p comm for causal mask (25% redundant)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//40f0dcf9-7f3e-439b-b9ac-57bfcb4f0a1d/markdown_0/imgs/img_in_chart_box_90_494_1102_643.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A07Z%2F-1%2F%2Fa3b4037d675356133db002bef9165dcbd9ca76fd3f42e2a33f7f87abd0391ab2" alt="Image" width="85%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) KV multi-stage ring p2p comm for varlen block-causal mask with last global block (33% redundant)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 11 Examples of redundant communication in Ring P2P with heterogeneous masks: (a) a simple causal mask incurs 25% redundant communication; (b) irregular masks, e.g., the varlen block-causal mask with the last global block, can exceed 33% redundancy.</div> </div>


##### Group Collective Primitives

To address this, as illustrated in the  $ \underline{Fig. 12} $ below, we introduce two communication primitives:  $ \underline{\text{GroupCast}} $ and  $ \underline{\text{GroupReduce}} $, which model the communication patterns of low-demand KV and dKV. For example, in the causal mask, KV $ _{5} $ on rank $ _{2} $ is required only by  $ \{Q_{6}, Q_{7}\} $ and should be sent exclusively to the target ranks  $ \{rank_{0}, rank_{1}\} $ via  $ \underline{\text{GroupCast}} $, while the partial dKV $ _{5} $ is collected and reduced back to rank $ _{2} $ via  $ \underline{\text{GroupReduce}} $ accordingly.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//40f0dcf9-7f3e-439b-b9ac-57bfcb4f0a1d/markdown_1/imgs/img_in_image_box_87_69_1123_468.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A08Z%2F-1%2F%2Ffcaaa5641da3273db6e0444cedb20e9a3339de00bb1b8929c5ecee043ead8d7a" alt="Image" width="87%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 12 Illustration of GroupCast/GroupReduce primitives implemented atop AlltoAll-v to achieve zero redundancy, shown using the varlen block-causal mask with the last global block. (a) For forward and backward passes, GroupCast builds a transfer table for KV send/receive buffers, invokes AlltoAll-v, and uses a custom Range-Gather kernel for pre-/post-processing. (b) In the backward pass, GroupReduce aggregates partial dKV via AlltoAll-v, employing Range-Gather for pre-processing and Range-Scatter-Reduce for post-processing.</div> </div>


##### AlltoAll-v Implementation

Since no existing communication kernels support group collectives, we prototyped GroupCast and GroupReduce on top of AlltoAll-v, achieving zero-redundant communication in forward and backward passes (see Fig. 12). This approach, however, requires additional pre-/post-processing: GroupCast must re-permute inputs for AlltoAll-v and restore outputs (Range-Gather), and GroupReduce also performs a reduction on the output (Range-Scatter-Reduce). Although we implemented these steps using optimized Triton kernels, the extra overhead remains non-negligible and might impact end-to-end performance.

Besides the extra pre-/post-processing D2D overhead, another obscure cost of the AlltoAll-v implementation is that it permits only a single send/recv buffer pair per peer pair and therefore does not natively support "cast" semantics. Thus, to send a tensor from one rank to a subset of peers of size m, one must allocate m separate send buffers—one per destination—and transfer them individually, even though the data are identical. This duplication incurs substantial communication overhead, which is particularly severe when the CP group includes internode peers using RDMA, whose bandwidth is much lower than intranode NVLink.

##### Native Implementation

To mitigate the extra overhead of the  $ \underline{\text{AlltoAll-v}} $ implementation aforementioned, we develop a native CUDA kernel implementation of group collectives inspired by DeepEP  $ \underline{\text{[Zhao et al., 2025]}} $ It not only removes the pre-/post-processing D2D copies but also significantly improves efficiency via the optimization of  $ \underline{\text{RDMA transfer de-duplication}} $, particularly for hierarchical CP groups spanning internode and intranode peers.

Although further optimizations remain, gains are already evident in the  $ \underline{\text{Attention Benchmark}} $, particularly when scaling up the hierarchical CP group size. Please see the separate  $ \underline{\text{blog post}} $ for more details about the motivation, design, implementation, and experimental results of the native implementation of group collectives.

### Multi-Stage Computation/Communication Overlap

#### Scheduling with KV-Comm Only

Leveraging previous optimizations, we combine an optimized kernel, load-balanced dispatch, and zero-redundant primitives to minimize communication overhead and maximize computation throughput individually. Now, to drive true linear scalability, we introduce an adaptive multi-stage computation/communication overlap strategy that effectively hides communication latency and can be tuned manually or automatically.

Similar to prior works [He et al., 2024, Liu et al., 2023, Zhao et al., 2023], we schedule pipeline stages to overlap computation and communication in both forward and backward passes (see Fig. 13). Each ranki partitions its remote KV/dKV exchanges into stages.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//40f0dcf9-7f3e-439b-b9ac-57bfcb4f0a1d/markdown_2/imgs/img_in_image_box_93_1078_1097_1492.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A09Z%2F-1%2F%2F7b42507d49e06a5ad598592bb9ed1c2a2bb0c66e4c8f4348139164d0dd5d9bd4" alt="Image" width="84%" /></div>


Fig. 13 Illustration of Magi Attention's multi-stage overlap scheduling. (a) Forward pass — a 4-stage schedule that overlaps computation (partial O and LSE) with prefetching of next-stage KV requests, hiding communication latency except for the final stage's computation. (b) Backward pass — a 3-stage schedule that overlaps computation (partial dQ, dKV), next-stage KV prefetches, and reduction of prior dKV requests, leaving only the final stage of partial dKV reduction exposed.

In the forward pass, the scheduler launches the  $ \underline{\text{GroupCast}} $ kernel to prefetch the next  $ (i+1) $-th stage of remote KV while asynchronously executing the current i-th stage of the  `FFA` kernel for partial attention. Since  $ \underline{\text{local qkv}} $ is always available for the initial stage, all communication latency is fully hidden, leaving only the final remote stage's computation exposed.

In the backward pass, the scheduler prefetches the next  $ (i+1) $-th stage of KV and invokes the GroupReduce kernel to reduce the prior  $ (i-1) $-th stage of partial dKV before executing the current i-th attention stage. This overlap conceals communication latency across stages, exposing only the final stage of partial dKV reduction.

##### Scheduling with QO-Comm Enabled

Initially, we follow the legacy heuristic that only KV-related tensors are communicated while QO-related tensors remain local, a common practice in prior works [Fang and Zhao, 2024, Liu et al., 2023]. This simplifies scheduling and often reduces communication, particularly in GQA settings where KV typically has lower volume than QO.

However, this heuristic is not fundamental and can be suboptimal for certain mask patterns and training setups. We therefore support a more general scheduler that permits communication of QO when advantageous. In the forward pass, the scheduler will prefetch the next stage of remote Q in addition to remote KV, overlapping both of them with the current FFA computation. And a major difference to KV-only schedule is that we also need to apply LSE-reduction for the previous stage's partial O, LSE while overlapping with the current stage of computation.

In the backward pass, the scheduler will prefetch the next stage of remote KV and Q, O, dO, LSE and concurrently sum-reduce the prior stage's partial dKV and dQ, overlapping with the current FFA backward computation.

Although the scheduler itself is already supported, enabling this mode also requires the  $ \underline{\text{dynamic}} $ attn  $ \underline{\text{solver}} $ to emit the corresponding  $ \underline{\text{CalcMeta}} $ and  $ \underline{\text{CommMeta}} $ for  `FFA` and the group-collective kernels, which is under active development (see  $ \underline{\text{Dynamic Attn Solver}} $). We will release it ▲ soon and continue to optimize it for better performance.

##### How to Ensure Kernels Actually Overlapped

While the CPU scheduler controls kernel launch order to favor overlap, the GPU Hyper-Q driver [Bradley, 2013] ultimately determines actual execution order non-deterministically, influenced by transient GPU resource occupancy as well. Ensuring reliable overlap between computation and communication kernels is therefore non-trivial.

See the separate [blog post](https://sandai-org.github.io/MagiAttention/docs/v1.1.1/blog/kernel_overlap.html) for practical techniques and our specific novel approaches.

#### Dynamic Overlap Stage Search

##### Warning

In practice, overlap_degree is typically tuned manually in  $ \{1, 2, 3, 4\} $. Automatic search by the overlap solver often underperforms because it requires accurate estimates of computation-to-communication ratios. We therefore recommend trying manual tuning for a few iterations to identify a suitable overlap_degree before enabling automatic search, which we will continue to improve for greater robustness.

To control overlap granularity, we introduce the tunable hyperparameter overlap_degree, indicating the number of remote stages to be partitioned, which adapts to varying computation-to-communication ratios across training setups, microbatches, and between forward and backward passes. It can be set manually by the user on their own training setup. Or, we provide an algorithm to choose automatically by the overlap solver using the dynamic search described in the following Fig. 14.

Algorithm 2 Dynamic Overlap Stage Search Algorithm

Require: Remote KV/dKV requests per rank; kernel cost models for FFA ( $ C_{ffa}(\cdot) $), GroupCast ( $ C_{gc}(\cdot) $), and Group-Reduce ( $ C_{gr}(\cdot) $), estimated via offline profiling; hyperparameters to control search range: ( $ min\_chunk\_size, max\_num\_chunks $)

Ensure: Optimal number of overlap stages for both forward and backward passes

1: for each rank; in parallel do

2: [Step 1: Communication Partition] Partition remote KV/dKV requests into  $ p_i $ fine-grained communication packages, with sizes bounded by hyperparameters ( $ min\_chunk\_size, max\_num\_chunks $)

3: [Step 2: Cost Evaluation]

4: for  $ s_i \leftarrow p_i $ to 1 do

5: Randomly assign  $ p_i $ communication packages into  $ s_i $ stages, and pack them

6: Estimate the overall timeline costs for both forward and backward as:

 $ C^{(fwd)}(s_i) \leftarrow \sum_{j=0}^{s_i-1} \underbrace{\max \left\{ C_{gc}(j+1), C_{ffa}(j) \right\}}_{overlapped} + \underbrace{C_{ffa}(s_i)}_{exposed} $

 $ C^{(bwd)}(s_i) \leftarrow \sum_{j=0}^{s_i} \underbrace{\max \left\{ C_{gc}(j+1), C_{ffa}(j), C_{gr}(j-1) \right\}}_{overlapped} + \underbrace{C_{gr}(s_i)}_{exposed} $

\{Where  $ C_{ffa}(0) $ denotes the host computation cost and  $ C_{gc}(s_i+1), C_{gr}(0), C_{gr}(-1) $ are all assigned to 0 to handle boundary conditions\}

7: end for

8: [Step 3: Local Selection]

9:  $ s_i^{*(fwd)} \leftarrow \arg\min_{s_i} C^{(fwd)}(s_i) $ \{Optimal forward stage count for rank\}

10:  $ s_i^{*(bwd)} \leftarrow \arg\min_{s_i} C^{(bwd)}(s_i) $ \{Optimal backward stage count for rank\}

11: end for

12: [Step 4: Global Synchronization]

13:  $ num\_stages^{(fwd)} \leftarrow \max_{i} s_i^{*(fwd)} $ via All-Reduce across all CP ranks

14:  $ num\_stages^{(bwd)} \leftarrow \max_{i} s_i^{*(bwd)} $ via All-Reduce across all CP ranks

15: return  $ num\_stages^{(fwd)}, num\_stages^{(bwd)} $

<div style="text-align: center;"><div style="text-align: center;">Fig. 14 Dynamic Overlap Stage Search Algorithm</div> </div>


### Experiments

#### Attention Benchmark

To evaluate the performance and flexibility of FFA kernels and to validate the distributed scalability of MagiAttention for ultra-long, heterogeneous-mask training, we benchmark throughput on modern GPUs (e.g., Hopper and Blackwell) for both kernels and distributed attention modules in forward and backward passes across diverse mask patterns (standard and irregular), comparing against state-of-the-art kernel- and distributed-level baselines.

We present representative distributed-level benchmarks below for the most commonly used varlen causal mask on both H100 and B200 GPUs, highlighting MagiAttention's performance and scalability versus other leading CP strategies.

For detailed benchmark settings and results, see the separate  $ \underline{\text{blog post}} $.

##### H100

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//3a1eea75-f8e9-49dc-9447-c35a2460e615/markdown_1/imgs/img_in_chart_box_93_391_1095_881.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2Fe84582c502393666dabd634dd11ec531899db96c12261d03301c462196343789" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 15 (a) Forward Pass</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//3a1eea75-f8e9-49dc-9447-c35a2460e615/markdown_1/imgs/img_in_chart_box_95_997_1095_1489.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A11Z%2F-1%2F%2F1c4b0a963e244f72a3debd29f0eac36ee383e29bfb98a3eefc9dff3199dc9ca2" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 16 (b) Backward Pass</div> </div>


Benchmarking  $ \boxed{\text{MagiAttention}} $'s performance and scalability against baselines on H100 for the  $ \boxed{\text{varlen causal}} $ mask.

##### B200

<div style="text-align: center;"><div style="text-align: center;">Benchmark results of causal document-fwd</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//3a1eea75-f8e9-49dc-9447-c35a2460e615/markdown_2/imgs/img_in_chart_box_93_345_1096_823.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A12Z%2F-1%2F%2F1ada9d1c00d7b17c97dc50b19d293d04ba0d86ffc68aa36711b0afd70ea5a615" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 17 (a) Forward Pass</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Benchmark results of causal_document-bwd</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//3a1eea75-f8e9-49dc-9447-c35a2460e615/markdown_2/imgs/img_in_chart_box_96_953_1095_1429.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-03-29T14%3A12%3A12Z%2F-1%2F%2F2533aab09cf18498b9e6e28bc87943b4a839df7b86ead6304693e3fbad575926" alt="Image" width="83%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 18 (b) Backward Pass</div> </div>


### Miscellaneous

#### Preliminaries

##### Flash Attention 2 Math Derivation

See the separate  $ \underline{\text{blog post}} $ for a detailed mathematical derivation of the Flash-Attention 2 forward and backward passes, which serves as the foundation for our Flex-Flash-Attention kernel design.

#### Extended Functionalities

##### FFA\_FA4 Backend for Blackwell

Since  `FFA` is built on  `FA3` kernels that are available only on Hopper, we provide a temporary `FFA_FA4` backend to enable  `MagiAttention` on Blackwell. `FFA_FA4` implements flexible masking via an  `HSTU Function` representation based on  `Flash-Attention 4` (FA4). See the separate [blog post](https://sandai-org.github.io/MagiAttention/docs/v1.1.1/blog/blackwell_ffa_fa4.html) for design details and the  $ \underline{Attention Kernel Benchmark} $ for Blackwell performance comparisons.

##### Attention Sink

See the separate  $ \underline{\text{blog post}} $ for a technical description of how we natively support learnable attention sink mechanism in  $ \underline{\text{Flex-Flash-Attention}} $ (kernel-level), `MagiAttention` (distributed level), and  $ \underline{\text{Flash-Attention}} $ (one of the  $ \underline{\text{MagiAttention Extensions}} $).

#### Muon QK-Clip

See the separate  $ \underline{\text{blog post}} $ for a technical description of how we natively support Muon QK-clip technique in  $ \underline{\text{Flex-Flash-Attention}} $ (kernel-level) and `MagiAttention` (distributed-level).

#### JIT Compilation in FFA

See the separate  $ \underline{\text{blog post}} $ for a technical description of how we support Just-In-Time (JIT)  $ \underline{\text{compilation in Flex-Flash-Attention}} $, to reduce pre-building overhead and deliver optimized kernels for varied attention patterns and training scenarios.

### Optimization Techniques

#### Optimize Sparse Attention in FFA

Sparse Attention is a promising research direction to trade model capacity for sub-quadratic attention cost using (static/dynamic) highly-sparse mask patterns [Beltagy et al., 2020, Child et al., 2019, Zaheer et al., 2021, Zhang et al., 2025]. Recent works such as NSA [Yuan et al., 2025] and DSA [DeepSeek-AI et al., 2025] from DeepSeek introduce novel (dynamic) trainable sparse attention mechanisms, bringing new opportunities for efficient training. Therefore we've been implementing targeted optimizations on FFA for sparse masks to natively support (distributed) trainable sparse attention, and share our preliminary results in the separate  $ \underline{\text{blog post}} $.

### Next-Generation Design

#### Distributed-Native FFA

See the separate [blog post](https://sandai-org.github.io/MagiAttention/docs/v1.1.1/blog/dist_native.html) for a technical proposal for the next major version update of `MagiAttention`: a  $ \underline{\text{distributed-native FFA}} $ kernel with fused warp-level communication primitives to further reduce communication overhead and kernel launch latency.

##### Attention Engine for Inference

See the separate  $ \underline{\text{blog post}} $ for a technical proposal of the next-generation design named  $ \underline{\text{Attention Engine}} $, which targets efficient distributed attention serving for inference scenarios.

### Future Work

- ☐ [WIP] Optimize FFA kernels on Hopper for improved performance, with emphasis on sparse attention scenarios.

- ☐ [WIP] Implement native GroupCast and GroupReduce communication kernels to reduce communication overhead and lower compute occupancy.

- ☐ [WIP] Extend the  $ \underline{\text{dynamic attn solver}} $ to better handle dynamic mask patterns (e.g.,  $ \underline{\text{hybrid attention, sparse attention}} $) for lower communication and improved load balance.

- ☐ Optimize static attn solver to reduce CPU meta-info overhead.

- ☐ Support individual OverlapConfig for forward and backward passes, and further extend the overlap solver to automatically determine optimal overlap strategies for forward and backward passes separately.

- ☐ Implement native FFA kernels on Blackwell to replace the temporary FFA_FA4 backend.

- ☐ Port FFA to additional GPU architectures (e.g., Ampere).

- ☐ Extend attention benchmarking for more GPU architectures beyond H100 and B200 (e.g., B300 and A100).

- ☐ Expand documentation with more examples and a tuning guide for varied training scenarios.

- ☐ Prepare a standalone technical report/paper detailing MagiAttention.

- ☐ Add support for additional attention patterns, including cross-attention and inference use cases.

- ☐ Upgrade `MagiAttention` to a distributed-native  `FFA` kernel with fused warp-level communication primitives

- ☐ Implement Attention Engine for distributed attention serving in inference scenarios.

▶ Done

+ Support MagiAttention on Blackwell with a temporary FFA_FA4 backend.

+ Support dynamic attn solver with query/output communication pattern to reduce communication in cases where KV-only communication is suboptimal.

+ Prototype native GroupCast and GroupReduce primitives with inter-/intra-node hierarchical optimization based on DeepEP.

+ Support learnable attention sink integration with StreamingLLM.

+ Refactor dist attn solver to support all four mask types and full overlapping strategies.

+ Improve the dispatch solver to reduce communication volume while maintaining compute balance, especially for varlen masks.

+ Build a comprehensive CP Benchmark validating MagiAttention across mask patterns and training settings.

+ Provide Documentation covering Installation, QuickStart, API reference, and Environment Variables.

### Citation

If you find MagiAttention useful in your research, please cite:
```
@misc{magiattention2025,
    title={MagiAttention: A Distributed Attention Towards Linear Scalability for Ultra-L
    author={Zewei, Tao and Yunpeng, Huang},
    year={2025},
    howpublished={\url{https://github.com/SandAI-org/MagiAttention/}},
}
```
## References

[1] Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: the long-document transformer. 2020. URL: https://arxiv.org/abs/2004.05150, arXiv:2004.05150.

[2] Thomas Bradley. Hyper-q example. 2 2013. URL: https://developer.download.nvidia.com/compute/DevZone/C/html_x64/6_Advanced/simpleHyperQ/doc/HyperQ.pdf.

[3] (1,2) Yukang Chen, Fuzhao Xue, Dacheng Li, Qinghao Hu, Ligeng Zhu, Xiuyu Li, Yunhao Fang, Haotian Tang, Shang Yang, Zhijian Liu, Ethan He, Hongxu Yin, Pavlo Molchanov, Jan Kautz, Linxi Fan, Yuke Zhu, Yao Lu, and Song Han. Longvila: scaling long-context visual language models for long videos. 2024. URL: https://arxiv.org/abs/2408.10188, arXiv:2408.10188.

[4] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. 2019. URL: https://arxiv.org/abs/1904.10509, arXiv:1904.10509

[5] Tri Dao. Flashattention-2: faster attention with better parallelism and work partitioning. arXiv preprint arXiv:2307.08691, 2023.

[6] Tri Dao, Guessous Driss, and Tsang Henry. Flashattention cute module [software documentation]. GitHub Repository README, 2025. URL: 🔄 Dao-AILab/flash-attention.

[7] (1,2) Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: fast and memory-efficient exact attention with io-awareness. Advances in Neural Information Processing Systems, 35:16344–16359, 2022.

[8] (1,2) DeepSeek-Al, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowe Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Haowen Luo Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jingchang Chen, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Lingxiao Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y Xu, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Panpan Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Songyang Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin

Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yiliang Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu, Yuheng Zou, Yukun Li, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J. Chen, R. L. Jin, S. S. Li, Shuang Zhou, Tianyu Sun, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dongjie Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shaoqing Wu, Shengfeng Ye, T. Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Zekai Zhang, Zhe Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: pushing the frontier of open large language models. 2025. URL: https://arxiv.org/abs/2512.02556, arXiv:2512.02556.

[9] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim Alabdulmohsin, Avital Oliver, Piotr Padlewski, Alexey Gritsenko, Mario Lučić, and Neil Houlsby. Patch n' pack: navit, a vision transformer for any aspect ratio and resolution. 2023. URL: https://arxiv.org/abs/2307.06304, arXiv:2307.06304.

[10] Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, and Horace He. Flex attention a programming model for generating optimized attention kernels. 2024. URL: https://arxiv.org/abs/2412.05496, arXiv:2412.05496.

[11] (1,2,3) Jiarui Fang and Shangchun Zhao. Usp: a unified sequence parallelism approach for long context generative ai. 2024. URL: https://arxiv.org/abs/2405.07719, arXiv:2405.07719.

[12] (1,2) Hao Ge, Junda Feng, Qi Huang, Fangcheng Fu, Xiaonan Nie, Lei Zuo, Haibin Lin, Bin Cui, and Xin Liu. Bytescale: efficient scaling of llm training with a 2048k context length on more than 12,000 gpus. 2025. URL: https://arxiv.org/abs/2502.21231, arXiv:2502.21231.

[13] (1,2) Diandian Gu, Peng Sun, Qinghao Hu, Ting Huang, Xun Chen, Yingtong Xiong, Guoteng Wang, Qiaoling Chen, Shangchun Zhao, Jiarui Fang, Yonggang Wen, Tianwei Zhang, Xin Jin, and Xuanzhe Liu. Loongtrain: efficient training of long-sequence llms with head-context parallelism. 2024. URL: https://arxiv.org/abs/2406.18485, arXiv:2406.18485.

[14] Horace He, Less Wright, Luca Wehrstedt, Tianyu Liu, and Wanchao Liang. [distributed w/ torchtitan] introducing async tensor parallelism in pytorch. https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487, 2024.

[15] (1,2) Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He. Deepspeed ulysses: system optimizations for enabling training of extreme long sequence transformer models. arXiv preprint arXiv:2309.14509, 2023. URL: https://arxiv.org/pdf/2309.14509.

[16] Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. Reducing activation recomputation in large transformer models. 2022. arXiv:2205.05198.

[17] Shenggui Li, Fuzhao Xue, Chaitanya Baranwal, Yongbin Li, and Yang You. Sequence parallelism: long sequence training from system perspective. arXiv preprint arXiv:2105.13120, 2021.

[18] (1,2,3,4) Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. arXiv preprint arXiv:2310.01889, 2023.

[19] MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, Cheng Zhu, Chunhao Zhang, Congchao Guo, Da Chen, Dong Li, Enwei Jiao, Gengxin Li, Guojun Zhang, Haohai Sun, Houze Dong, Jiadai Zhu, Jiaqi Zhuang, Jiayuan Song, Jin Zhu, Jingtao Han, Jingyang Li, Junbin Xie, Junhao Xu, Junjie Yan, Kaishun Zhang, Kecheng Xiao, Kexi Kang, Le Han, Leyang Wang, Lianfei Yu, Liheng Feng, Lin Zheng, Linbo Chai, Long Xing, Meizhi Ju, Mingyuan Chi, Mozhi Zhang, Peikai Huang, Pengcheng Niu, Pengfei Li, Pengyu Zhao, Qi Yang, Qidi Xu, Qiexiang Wang, Qin Wang, Qiuhui Li, Ruitao Leng, Shengmin Shi, Shuq Yu, Sichen Li, Songquan Zhu, Tao Huang, Tianrun Liang, Weigao Sun, Weixuan Sun, Weiyu Cheng, Wenkai Li, Xiangjun Song, Xiao Su, Xiaodong Han, Xinjie Zhang, Xinzhu Hou, Xu Min, Xun Zou, Xuyang Shen, Yan Gong, Yingjie Zhu, Yipeng Zhou, Yiran Zhong, Yongyi Hu, Yuanxiang Fan, Yue Yu, Yufeng Yang, Yuhao Li, Yunan Huang, Yunji Li, Yunpeng Huang, Yunzhi Xu, Yuxin Mao, Zehan Li, Zekang Li, Zewei Tao, Zewen Ying, Zhaoyang Cong, Zhen Qin, Zhenhua Fan, Zhihang Yu, Zhuo Jiang, and Zijia Wu. Minimax-01: scaling foundation models with lightning attention. 2025. URL: https://arxiv.org/abs/2501.08313, arXiv:2501.08313.

[20] NVIDIA. Accelerating transformers with nvidia cudnn 9. https://developer.nvidia.com/blog/accelerating-transformers-with-nvidia-cudnn-9/, 2024. Accessed: 2024-12-12.

[21] PyTorch.Torch.nn.functional.scaled_dot_product_attention - pytorch 2.6 documentation.https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html.

[22] Markus N Rabe and Charles Staats. Self-attention does not need $ o (n^2) $ memory. arXiv preprint arXiv:2112.05682, 2021.

[23] (1,2) Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: fast and accurate attention with asynchrony and low-precision. 2024. URL: https://arxiv.org/abs/2407.08608, arXiv:2407.08608.

[24] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: training multi-billion parameter language models using model parallelism. 2020. arXiv:1909.08053.

[25] GitHub User. [question] why should cuda_device_max_connections=1 should be set when using seq_parallel or async comm? NVIDIA/Megatron-LM#533, 2023.

[26] Guoxia Wang, Jinle Zeng, Xiyuan Xiao, Siming Wu, Jiabin Yang, Lujing Zheng, Zeyu Chen

