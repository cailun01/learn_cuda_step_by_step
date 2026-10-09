# Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers

Liangyu Wang $ ^{*1} $ Siqi Zhang $ ^{*2} $ Junjie Wang $ ^{3} $ Yiming Dong $ ^{2} $ Bo Zheng $ ^{2} $ Zihan Qiu $ ^{2} $ Shengkun Tang $ ^{4} $

Di Wang $ ^{1} $ Rui Men $ ^{2} $ Dayiheng Liu $ ^{2} $

$ ^{1} $ KAUST. $ ^{2} $ Alibaba Group. $ ^{3} $ Peking University. $ ^{4} $ MBZUAI. Correspondence to: Rui Men (menrui.mr@alibaba-inc.com), Dayiheng Liu (liudayiheng.ldyh@alibaba-inc.com).

$ ^{\dagger} $ Work done when Liangyu Wang, Junjie Wang, and Shengkun Tang were interns at Alibaba Group.

## Abstract

The scaling of Large Language Models (LLMs) drives interest in matrix-based optimizers (e.g., Shampoo, Muon, SOAP) for their convergence efficiency; yet their requirement for holistic updates conflicts with the tensor fragmentation in distributed frameworks like Megatron. Existing solutions are suboptimal: synchronous approaches suffer from computational redundancy, while layer-wise partitioning fails to reconcile this conflict without violating the geometric constraints of efficient communication primitives. To bridge this gap, we propose Canzona, a Unified, Asynchronous, and Load-Balanced framework that decouples logical optimizer assignment from physical parameter distribution. For Data Parallelism, we introduce an  $ \alpha $-Balanced Static Partitioning strategy that respects atomicity while neutralizing the load imbalance. For Tensor Parallelism, we design an Asynchronous Compute pipeline utilizing Micro-Group Scheduling to batch fragmented updates and hide reconstruction overhead. Extensive evaluations on the Qwen3 model family (up to 32B parameters) on 256 GPUs demonstrate that our approach preserves the efficiency of established parallel architectures, achieving a  $ 1.57\times $ speedup in end-to-end iteration time and reducing optimizer step latency by  $ 5.8\times $ compared to the baseline.

## 1. Introduction

The relentless scaling of Large Language Models (LLMs) (Qwen et al., 2025; Yang et al., 2025; Grattafiori et al., 2024; Guo et al., 2025; Kaplan et al., 2020; Hoffmann et al., 2022) has driven a continuous search for more efficient training algorithms. While element-wise optimizers like AdamW (Loshchilov & Hutter, 2017) and SGD (Ruder, 2016) remain the de facto standard, recent advances (Liu et al., 2025; Anil et al., 2020; Osawa et al., 2019; Wen et al., 2025) have demonstrated the superior convergence efficiency of Matrix-based Optimizers, such as Shampoo (Gupta et al., 2018), SOAP (Vyas et al., 2024), and Muon (Jordan et al.). Unlike element-wise optimizers that update parameters independently, these algorithms leverage second-order information or structural properties (e.g., via SVD (Golub & Van Loan, 2013) or Newton-Schulz iterations (Higham, 1997)) to accelerate training.

However, deploying matrix-based optimizers in modern massive-scale training stacks presents a fundamental system-algorithm conflict. To minimize memory footprints, state-of-the-art frameworks like Megatron (Shoeybi et al., 2019) employ aggressive sharding strategies: ZeRO-1 (Rajbhandari et al., 2020; Zhao et al., 2023) partitions optimizer states across Data Parallelism (DP) ranks, while Tensor Parallelism (TP) splits weight matrices across devices (Shoeybi et al., 2019). This sharding creates a strict Atomicity Constraint: matrix-based optimizers mathematically require access to the full tensor dimensions to perform holistic updates, but the distributed system physically fragments these tensors across disparate ranks. The details are illustrated in Appendix B.

Existing approaches struggle to reconcile this conflict without severe compromises. Naive strategies often resort to Synchronous Compute (SC) (see details in Section 3.1), where ranks perform redundant operations or block globally to preserve atomicity, significantly hindering scalability. Alternatively, solutions like layer-wise partitioning attempt to distribute the workload but fundamentally violate the geometric layout required by ZeRO primitives (see detailed analysis in Section 3.1 and Appendix D.2). By misaligning the global load-balancing with the physical bucket-based parameter partition, they lose the capability for efficient, bucket-based Reduce-Scatter, sacrificing system throughput for algorithmic correctness.

To bridge this gap, we propose a Unified, Asynchronous, and Load-Balanced framework designed to support generic matrix-based optimizers while preserving the efficiency of established parallel architectures. Our method decouples the logical assignment of optimizer tasks from the physical distribution of parameters. For DP, we introduce a Static Partitioning strategy that respects the Atomicity Constraint by assigning whole parameters to ranks, thereby enabling zero-communication local updates (Figure 1, "Ours"). For TP, we design an Asynchronous Compute pipeline that batches fragmented tensor updates into Micro-Groups, effectively hiding the communication overhead of reconstruction (Figure 2, Right). Crucially, our design respects both the Atomicity Constraint and the ZeRO-1 Geometric Constraints (see details in Section 3.1), allowing us to fully inherit the efficient, coalesced communication overlapping capabilities of the standard Forward-Backward pass.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//8cdac73c-f4a3-40bf-a756-d88a9cd63728/markdown_1/imgs/img_in_image_box_111_136_1079_476.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A08Z%2F-1%2F%2Fb239e32c52a6380ac7f54fd77ada074c3f5652a22b141a98d1943a2174a42061" alt="Image" width="79%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1. Comparison of Data Parallelism (DP) Partitioning Strategies. (Left) DP-SC: One way that can be directly used by those optimizers is DDP, which replicates optimizer states on all ranks, resulting in Redundant Compute where every rank performs identical matrix-based operations (synchronous). (Right) DP-ASC: Eliminates redundancy by partitioning states. Equal Chunk (Standard ZeRO-1, Gray Arrow and Line): Standard partitioning (e.g., for  $ \underline{\text{AdamW}} $) slices the buffer into uniform shards ( $ |B|/R $). This arbitrary slicing (dashed lines) violates the atomicity required by matrix-based optimizers. Ours (Static Partitioning, Orange / Green Arrow): We enforce parameter atomicity by respecting tensor boundaries. Load Imbalance (Orange Arrow, Line, and Box): A naive atomic assignment leads to significant computational stragglers and communication bubbles (dashed box) due to varying parameter costs. Load Balance (Green Arrow, Line, and Box): Our  $ \alpha $-Balanced algorithm optimizes the static layout, redistributing whole parameters to equalize the workload across ranks. Note: In this figure, the blocks labeled P represent the optimizer states and the associated update computation for those parameters. The parameters themselves remain replicated across ranks during the forward and backward passes (following the ZeRO-1 protocol).</div> </div>


A significant challenge introduced by this atomic assignment is load imbalance. Naive assignment leads to severe stragglers and computational bubbles, as depicted in Section 3.1 and 4.1. To address this, we propose Canzona, a unified, asynchronous, and load-Balanced framework for Distributed matrix-based optimizer. We formulate the partitioning as a load-balancing optimization problem. We propose an  $ \alpha $-Balanced Greedy LPT (Graham, 1969) algorithm for DP and a Micro-Group Scheduling algorithm for TP to equalize execution times across heterogeneous workloads. Our contributions are summarized as follows:

- A Unified and Decoupled System Architecture: We propose a unified distributed framework, Canzona, that reconciles the Atomicity Constraint of matrix-based optimizers with established ZeRO and TP paradigms. By fundamentally decoupling the logical optimizer assignment from the physical parameter distribution, our Static Partitioning (for DP) enables zero-communication during optimizer updates and preserves ZeRO-style geometric alignment between bucketed parameters and optimizer ownership, while our Asynchronous Micro-Group Pipeline (for TP) performs communication-efficient optimizer update via fused All-to-All. Crucially, Canzona provides a unified, optimizer-agnostic abstraction that assigns each optimizer task a designated host rank and executes these tasks asynchronously in parallel across ranks, enabling compute-compute overlap that substantially reduces optimizer-step makespan.

- Heterogeneity-Aware Load Balancing Algorithms: We identify that the non-linear computational complexity (e.g., cubic scaling) of matrix-based operators introduces severe workload heterogeneity, which naive partitioning fails to handle. We formulate this as a static scheduling problem and propose two dedicated offline algorithms: the  $ \alpha $-Balanced Greedy LPT algorithm for DP, and a Micro-Group Balanced Scheduling algorithm with greedy rollback for TP. These strategies effectively neutralize computational stragglers and eliminate pipeline bubbles.

- Large-Scale Verification and Efficiency: We evaluate our framework on a cluster of 256 GPUs training the Qwen3 model family (ranging from 1.7B to 32B parameters). Extensive experiments demonstrate that our strategy outperforms layerwise_optimizer, achieving a  $ 1.57\times $ speedup in end-to-end iteration time and reducing the specific optimizer step latency by  $ 5.8\times $. We further validate the generality of our approach across multiple emerging optimizers, including Muon, Shampoo, and SOAP.

## 2. Preliminary

Modern LLM training relies on Data Parallelism (DP) to scale training, yet its vanilla implementation, Distributed Data Parallelism (DDP), necessitates redundant state replication (Figure 1, Left). To improve memory efficiency, frameworks like Megatron adopt the “ZeRO-1” strategy, utilizing a contiguous param_and_grad_buffer organized into logical “Buckets” to pipeline communication (Reduce-Scatter/All-Gather) with computation. Complementing this, Tensor Parallelism (TP) is employed orthogonal to DP to uniformly split weight matrices across devices. However, a critical system-algorithm conflict arises: standard sharding strategies, specifically the “Equal Chunk” ZeRO-1 partition shown in Figure 1 and the uniform splitting in TP, arbitrarily fragment tensors to balance memory and computation without regard for parameter boundaries. This violation of the Atomicity Constraint precludes the use of Matrix-based Optimizers (e.g., Muon and Shampoo), which mathematically require holistic tensor access for matrix-based operations, thereby preventing efficient local updates. We provide a comprehensive review of these distributed training infrastructures and matrix-based optimizations in Appendix B

## 3. Load-Balanced Asynchronous Compute for Data Parallelism Matrix-based Optimizer

To satisfy the atomicity requirement of matrix-based optimizers at scale, we propose a decoupled execution framework that separates logical optimizer-task ownership from physical parameter placement. Under modern parallel training, atomicity-induced communication arises in two planes: (i) the DP plane, where parameters and optimizer states are sharded across data-parallel ranks (e.g., ZeRO-1-style bucketed layouts), and (ii) the TP plane, where individual tensors are partitioned across tensor-parallel ranks and must be reconstructed for holistic matrix updates.

We address these planes with complementary mechanisms. (1) DP (this section): we introduce Static Partitioning that respects both the Atomicity Constraint and the ZeRO-1 geometric bucket layout, so that each matrix update is executed locally by its designated owner rank without introducing additional collectives during the optimizer step, while retaining the training framework’s bucketed communication structure. (2) TP (Section 4): we assign each tensor-level optimizer task to a host rank and execute tasks asynchronously and in parallel across ranks (with load-balanced scheduling), enabling scalable distributed matrix computation during the optimizer step.

### 3.1. Design Paradigm Analysis: Why Static Layout?

While standard ZeRO-1 (“Equal Chunk” in Figure 1) eliminates redundancy by creating uniform shards ( $ |B|/R $), this arbitrary slicing violates the Atomic Constraint (Appendix B). As illustrated by the gray dashed lines, update responsibilities for tensors (e.g.,  $ P_2, P_8 $) are fragmented across ranks, rendering local holistic operations like SVD impossible without expensive reconstruction. To address this, we must adopt a strategy that respects parameter boundaries. We analyze three paradigms below:

Paradigm 1: Synchronous/Redundant Compute (The SC Baseline) A straightforward way to preserve atomicity is to revert to a DDP-style approach. This strategy replicates optimizer states across ranks, leading to severe computational redundancy where every device performs identical matrix-based operations (Figure 1 Left). While mathematically correct, this redundancy severely limits scalability.

Paradigm 2: Layerwise Partitioning (Layer-based Schedule). A recent proposal, such as NVIDIA's layerwise_optimizer ([Megatron-LM PR 2241](https://github.com/NVIDIA/Megatron-LM/pull/2241)), attempts to avoid tensor sharding by assigning optimizer states at the granularity of whole layers. However, this approach introduces a fundamental Geometric Incompatibility between the logical task assignment (determined by global load balancing) and the physical parameter partition (determined by ZeRO-1 geometry). As detailed in Appendix D.2 and visualized in Figure 15, if we preserve Megatron's param_and_grad_buffer and bucket-level coalesced communication, this ZeRO Geometric Incompatibility structurally precludes the use of the efficient, bucket-based Reduce-Scatter pipeline. Consequently, it forces the system to fallback to suboptimal communication paths: (1) It typically necessitates All-Reduce for gradient synchronization, which incurs  $ 2\times $ the communication volume compared to the Reduce-Scatter used in ZeRO-1 and significantly increases bandwidth requirements; and (2) because the updated parameters are not geometrically aligned with their owners, it requires an additional expensive All-Gather or Broadcast during the optimizer step to redistribute weights, introducing further runtime overhead.

Paradigm 3: Static Partitioning (Ours). To eliminate the aforementioned communication overheads, we adopt a Static Layout strategy corresponding to the “Ours” paradigm in Figure 1. Instead of ZeRO-1’s “equal chunk”, we enforce an Atomic Ownership Rule under ZeRO-1 Geometric Constraints: Given a “stride” size  $ S = |B|/R $ (total buffer size divided by ranks), a parameter  $ p $ is assigned exclusively to rank  $ r $ based on its starting position in the flattened buffer. Specifically, rank  $ r $ owns the optimizer states of  $ p $ if and only if:

 $$ (r-1)\cdot S\leq\mathrm{Start\_Index}(p)<r\cdot S $$ 

Crucially, by anchoring the ownership directly to the parameter's physical Start_Index, this strategy automatically satisfies the ZeRO-1 Geometric Constraints (See details in Appendix D.2). It ensures that every parameter's optimizer states reside fully on a single device (e.g., Rank 1 owns optimizer states of  $ P_1 $,  $ P_2 $ entirely as shown in Figure 1), respecting Atomicity Constraint, without scrambling the sequential rank ordering. This geometric alignment allows the system to fully inherit the efficient, coalesced Reduce-Scatter communication primitive.

Given the prohibitive overheads associated with Paradigms 1 and 2, we adopted the Static-Layout Partitioning strategy as our implementation.

The Challenge: Load Imbalance. While preserving atomicity is necessary, a naive static assignment leads to the “Load Imbalance” scenario depicted in Figure 1. Because matrix-based optimizers have non-linear computational costs, a rank assigned a heavy parameter (e.g., the large block on Rank 1 in the figure) becomes a computational straggler. This creates pipeline bubbles (highlighted by the dashed box in Figure 1) on other ranks, forcing them to wait and severely degrading global throughput, and introduce higher peak memory usage. (We also note that the variable chunk sizes of each bucket (labeled as “Bucket” in Figure 1) of the param_and_grad_buffer introduce Reduce-Scatter and All-Gather communication imbalance, but this is a secondary concern as it can be effectively hidden by overlapping communication with forward and backward computation. (Appendix C.5)) Our goal is to transform this state into the “Load Balance” state shown in the bottom right of Figure 1, where parameters are redistributed to equalize the workload. We formulate the problem as a load-balanced optimization problem below.

### 3.2. Load-Balance Optimization

Consider a distributed training setting with $R$ ranks and a param_and_grad_buffer chunked into $N$ logical buckets $\mathcal{B} = \{B_1, \ldots, B_N\}$. Each bucket $B_i$ consists of an ordered sequence of non-splitable parameters $P_i$. We assign a function $\mathcal{W}(p)$ (Typically $\mathcal{W}(p) = \text{numel}(p)$) to each parameter $p$, representing its primary resource cost (e.g., memory usage, computation, or communication). Note that while we assume linear costs here for simplicity, we provide a generalized explanation for non-linear optimizer costs in Appendix D.5.

Algorithm 1 $\alpha$-Balanced Greedy LPT Partitioning ($\S$ D.3)

Require: Buckets $\mathcal{B}$, Ranks $R$, Balance Factor $\alpha$

Require: Load function $\mathcal{W}(\cdot) = \text{numel}(p)$

Ensure: Partition vectors $\{\mathbf{s}_i\}$ for all $i$

1: Define: Let $\mathcal{W}^i = \sum_{p \in B_i} \mathcal{W}(p)$ be the total load of bucket $i$.

2: Define: Let $\Phi_i(u) = \sum_{p \in B_i [0:u]} \mathcal{W}(p)$ be the cumulative load up to cut point $u$.

3: Initialize: Global load vector $\mathbf{L} \leftarrow \mathbf{0}_R$

4: Target: $\mu \leftarrow (\sum_i \mathcal{W}^i)/R$

5: Sort: Virtual reorder $\mathcal{B}$ such that $\mathcal{W}^{\pi(1)} \geq \mathcal{W}^{\pi(2)} \geq \cdots \geq \mathcal{W}^{\pi(N)}$ (LPT based on Load, Virtual Inter-Bucket reorder)

6: for $t = 1$ to $N$ do

7: Let current bucket index $k = \pi(t)$

8: Step (1): Calculate Deficits (in Load domain)

9: $\mathbf{d} \leftarrow [\max(0, \mu - L_r)]_{r=1}^R; D_{\text{total}} \leftarrow \sum_r \mathbf{d}$

10: Step (2): Define Basis Vectors

11: $\mathbf{v}_{\text{even}} \leftarrow [1/R, \ldots, 1/R]$

12: $\mathbf{v}_{\text{fill}} \leftarrow \mathbf{d}/D_{\text{total}}$ if $D_{\text{total}} > 0$ else $\mathbf{v}_{\text{even}}$

13: Step (3): Blended Target Allocation

14: $\mathbf{v}^* \leftarrow (1 - \alpha)\mathbf{v}_{\text{even}} + \alpha\mathbf{v}_{\text{fill}}$

15: target\_alloc $\leftarrow \mathcal{W}^k \cdot \mathbf{v}^*$ {Target load for ranks}

16: Step (4): Discretization (Project Load to Valid Cuts, following Atomicity Constraint)

17: Init $s_{k,0} \leftarrow 0$; $C \leftarrow 0$

18: for $r = 1$ to $R - 1$ do

19: $C \leftarrow C + \text{target\_alloc}[r]$

20: {Find cut $u$ where cumulative load $\Phi_k(u)$ is closest to target $C$}

21: $s_{k,r} \leftarrow \arg\min_{u \in \mathcal{U}_k} |\Phi_k(u) - C| \text{ { Update global load with actual load of the slice }}$

22: $L_r \leftarrow L_r + (\Phi_k(s_{k,r}) - \Phi_k(s_{k,r-1}))$

23: end for

24: $s_{k,R} \leftarrow \text{Size}(B_k)$

25: $L_R \leftarrow L_R + (\Phi_k(s_{k,R}) - \Phi_k(s_{k,R-1}))$

26: end for

27: Return $\{\mathbf{s}_i\}$ sorted by original indices

The goal is to determine slicing vectors  $ \mathbf{s}_i $ for each bucket  $ B_i $. The cumulative load assigned to rank  $ r $ for bucket  $ B_i $ is  $ L_{i,r} = \sum_{p \in \text{range}(s_{i,r-1}, s_{i,r})} \mathcal{W}(p) $. We aim to optimize two objectives:

(1) Global DP Balance (Minimize Stragglers): Minimize the maximum deviation from the ideal mean load  $ \mu_{load} $:

 $$ \mathcal{J}_{\mathrm{DP}}=\max_{r}\left|\sum_{i=1}^{N}L_{i,r}-\mu_{load}\right| $$ 

(2) Fwd-Bwd Bucket Communication Balance (Minimize Idle Time): Ensure data volume within each bucket is distributed evenly:

 $$ \mathcal{J}_{\mathrm{C o m m}}=\sum_{i=1}^{N}\sum_{r=1}^{R}\left|S_{i,r}-\frac{\left|B_{i}\right|}{R}\right| $$ 

Crucially, those optimization objectives respect the ZeRO-1 Geometric Constraints (Appendix D.2) by shifting the slice boundaries  $ s_{i,r} $ within the bucket. Because the parameters are never physically reordered, the sequential, monotonic physical ordering is preserved. This "boundary-shifting" mechanism serves as the logical bridge that allows us to neutralize load imbalance while retaining the capability to launch optimal, coalesced Reduce-Scatter primitives.

Optimizing this discrete partitioning problem under strict atomicity constraints is NP-hard. We propose a heuristic approach named  $ \alpha $-Balanced Greedy LPT (Algorithm 1). By processing buckets in Longest Processing Time (LPT) order, we ensure that heavy parameter blocks are handled early when the flexible “deficits” space is largest. The algorithm employs a control parameter  $ \alpha \in [0,1] $ to interpolate between two objectives: (1) Global Load Balancing ( $ \alpha \to 1 $): Prioritizes filling the accumulated deficits of straggler ranks to minimize the global makespan and optimizer state memory usage. (2) Fwd-Bwd Bucket Communication Balance ( $ \alpha \to 0 $): Ignores historical accumulation and partitions the current bucket uniformly (approximating standard ZeRO-1 behavior).

### 3.3. System Workflow: Static-Layout Enforcement

##### The execution workflow consists of two stages:

1. Offline Planning (Setup Phase). Before training, the  $ \alpha $-Balanced Greedy LPT algorithm computes a Global Partition Map  $ \Pi $. For each rank r and bucket  $ B_i $,  $ \Pi $ defines the memory interval  $ [s_{i,r-1}, s_{i,r}) $ owned by that rank. Crucially, because we enforce the Atomicity Constraint, these intervals strictly align with parameter boundaries. Based on  $ \Pi $, we override the standard shard registration mechanism. Instead of allocating uniform chunks, each rank r allocates memory strictly proportional to its assigned load volume  $ S_{i,r} $, ensuring the physical buffer layout matches the logical partition.

2. Runtime Execution with Overlapping. During training, the data flow respects the static layout while preserving Megatron's efficient communication overlapping: (1) Backward (Variable-Size Reduce-Scatter): As gradients accumulate in bucket $B_{i}$, we trigger a non-uniform Reduce-Scatter operation. Unlike the standard implementation, which assumes equal split sizes, our communication primitive handles the variable shard sizes $S_{i,r}$ defined by $\Pi$. Importantly, since Megatron overlaps this communication with the backward computation of the subsequent bucket $(B_{i-1})$, the slight latency variance caused by the non-uniform data sizes is effectively hidden, maintaining high training throughput. (2) Optimizer Step (Load-Balanced Asynchronous Computation and Zero-Communication): Rank $r$ updates the parameters strictly within its assigned interval. Since the partition respects atomic boundaries, every parameter $p$ (with its gradient and optimizer state) is fully available locally. The matrix-based optimizer performs operations without any additional communication. (3) Forward (Variable-Size All-Gather): Before the forward pass, a non-uniform All-Gather reconstructs the full bucket parameters. Similar to the backward pass, this operation is overlapped with the forward computation of the previous bucket, minimizing the impact of size imbalance.

## 4. Tensor Parallelism with Load-Balanced Asynchronous Compute

While our DP strategy (Section 3) strictly enforces a zero-communication layout during optimizer step to protect the global network, Intra-node Tensor Parallelism (TP) presents a different challenge. Figure 2 compares the workflow of standard TP and our proposed strategy. In the standard TP Synchronous Compute (TP-SC) (Figure 2 Left, NVIDIA's layerwise_optimizer implementation), every rank must communicate and compute the full tensor for every parameter. This results in the Redundant Compute highlighted in the figure, where all devices perform identical operations (e.g., “Compute with Full  $ G_1 $”) regardless of the tensor ownership.

In contrast, our TP Asynchronous Compute (TP-ASC) (Figure 2 Right) eliminates this redundancy through a statically planned asynchronous computation pipeline. As shown in the “Micro Gradient Group j” block, we batch multiple tensors (e.g.,  $ G_1 $,  $ G_2 $,  $ G_3 $) into a single fused communication group. Crucially, our offline algorithm (Algorithm 2) assigns these tensors to specific Host Ranks to equalize the load W. We emphasize that this reconstruction communication is viable specifically because TP typically operates within the high-bandwidth Intra-node domain (e.g., via NVLink). This stands in sharp contrast to DP, which spans bandwidth-constrained Inter-node connections, thereby necessitating the strict zero-communication strategy we enforced in Section 3.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//9c155181-140c-4e8f-89d0-69a1007129f5/markdown_2/imgs/img_in_image_box_130_139_1056_409.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2Fabe5851f22a524634bbde34f4846207375e1640772b696800a54b331ecd2e2fd" alt="Image" width="75%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2. Optimizer Update Workflow Comparison of Tensor Parallelism (TP) Strategies. (Left) TP-SC: An intuitive approach that relies on synchronous collective communication (All-Gather) and redundant computation (performing the same tensor operations on all TP ranks), which limits scalability and efficiency. (Right) TP-ASC: Our proposed strategy utilizing Micro-Group Scheduling. Micro Gradient Group: Gradients are aggregated into micro groups (labeled as G in the figure) to saturate the All-to-All (dashed box) communication bandwidth, replacing the inefficient small-kernel calls. Load Balancing: Instead of fixed assignments, these groups are dynamically scheduled to Host Ranks. The distinct block lengths in the "Compute" phase illustrate our algorithm's ability to handle varying computational costs, minimizing the overall execution makespan.</div> </div>

### 4.1. Task Abstraction: The Asynchronous Compute Unit

To enable fine-grained scheduling, we abstract the update of each TP-split parameter p as an atomic "Compute Task" assigned to a specific Host Rank r. Since the scheduling decision is static (determined during the initialization phase), we can enforce strict locality for optimizer states. Specifically, the full optimizer states (e.g., momentum) will be initialized directly on their designated Host Ranks. Consequently, these states never require transmission throughout the training process.


Algorithm 2 Micro-Group Construction for TP load balance with Greedy Rollback (See § D.3 for a detailed walkthrough)

1: Input: Parameters $\mathcal{P}$, Cost Model $\mathcal{W}(\cdot)$, Ranks $R$, Cap $C_{max}$

2: Output: Sequence of Micro Groups $\mathbb{M}$

3: $\{Phase\ 1: Deterministic\ Global\ LPT\ Sort\}$

4: $\mathcal{P}_{sorted} \leftarrow \text{Sort}(\mathcal{P}, \text{key} = (\mathcal{W}(p), \text{ID}_p), \text{descending})$

5: $M_{curr} \leftarrow \emptyset$; $\mathbb{M} \leftarrow \emptyset$

6: $\{Phase\ 2: Partitioning\ with\ Rollback\}$

7: for $p$ in $\mathcal{P}_{sorted}$ do

8: $M_{test} \leftarrow M_{curr} \cup \{p\}$

9: $\{Min-Heap\ Solver\ to\ find\ optimal\ Host\ Ranks\}$

10: $L_{max} \leftarrow \text{MinHeapBalance}(M_{test}, R)$

11: if $L_{max} \leq C_{max}$ then

12: $M_{curr} \leftarrow M_{test}$ {Valid: Accept $p\}$

13: else

14: $\{Constraint\ Violated: Rollback\ \& Finalize\}$

15: $\mathbb{M.append}(M_{curr})$

16: $M_{curr} \leftarrow \{p\}$ {Start new micro group with $p\}$

17: end if

18: end for

19: $\mathbb{M.append}(M_{curr})$

20: return $\mathbb{M}$

Combined with the property that optimizer steps derive updates solely from gradients and states without requiring the weight parameters (P) immediately, we can optimize the data flow to strictly minimal communication. The lifecycle of a task group follows the execution stages visualized in the “Micro Gradient Group j” panel of Figure 2:

(1) All-to-All for gathering: Since full optimizer states are already resident on Host Ranks, we only aggregate the gradients  $ G $. We fuse the asynchronous gather operations of multiple tensors (e.g., Micro Group  $ j = \{G_1, G_2, G_3\} $ in Figure 2) into a single All-to-All collective. By batching parameters into Micro Groups, we ensure the data volume is sufficient to saturate the All-to-All bandwidth, avoiding the overhead of small messages while preventing the prohibitive memory peak caused by fusing all gradients globally. This efficiently routes the gradient shards to their designated Host Ranks where the corresponding optimizer states await. (2) Asynchronous Computation: Host Ranks execute the matrix-based operations using the gathered gradients and the locally resident optimizer states (e.g.,  $ \Delta W = \text{Muon}_{step}(G, \text{States}_{local}) $). This phase balances the workload by assigning heavy computations (like  $ G_2 $ in Figure 2) to dedicated ranks, while packing lighter tasks ( $ G_1, G_3 $) together. (3) All-to-All for scattering: Once the update tensors ( $ \Delta W $) are computed, the Host Ranks slice them into shards. These update shards are then scattered back to the original owners of the parameters via a fused All-to-All operation. (4) Local Update: Finally, as shown in the “Update Shard” block of Figure 2, each rank applies the received update shards to its local parameter shards (e.g.,  $ P_{i,local} \leftarrow P_{i,local} + \Delta W_{i,local} $). This guarantees mathematical correctness while avoiding the transmission of both model weights and optimizer states.

### 4.2. Workload Scheduling: Hierarchical Partitioning

While Figure 2 illustrates the example ideal execution flow for a single instance (Micro Group j), the system-level challenge lies in generalizing this balance across the entire model. We must rigorously partition the full parameter set  $ \mathcal{P} $ into a sequence of such Micro Groups  $ \mathbb{M} = \{M_1, \ldots, M_K\} $ and determine the optimal Host Rank assignments to minimize the overall execution time. We formulate this as a hierarchical partitioning problem with Lexicographical Objectives:


Priority 1: Minimize Computational Imbalance. Within each micro group  $ M_k $, we minimize the makespan across the  $ R $ ranks. Let  $ \mathcal{L}_{k,r} $ be the load on rank  $ r $ for group  $ M_k $:

 $$ \min\Phi_{1}(M_{k})=\max_{r}(\mathcal{L}_{k,r})-\min_{r}(\mathcal{L}_{k,r}) $$ 

Priority 2: Maximize Group Saturation. To reduce the total number of communication steps, we pack as much load as possible into each micro group without violating the memory/buffer capacity  $ C_{max} $:

 $$ \max\Phi_{2}(M_{k})=\sum_{r=1}^{R}\mathcal{L}_{k,r},\quad s.t.\max_{r}(\mathcal{L}_{k,r})\leq C_{max} $$ 

Algorithm: Global LPT with Greedy Rollback. We propose a deterministic heuristic (Algorithm 2) to solve this optimization problem offline. First, we use a Global Sort based on computational cost (LPT rule) to ensure determinism across ranks and prioritize heavy tasks (which are harder to balance). Second, we employ a Greedy Packing with Rollback strategy. We iteratively add parameters to a current micro group and simulate load distribution using a Min-Heap. If adding a parameter violates the  $ C_{max} $ constraint (indicating the makespan or memory has exceeded limits), we trigger a Rollback: the current group is finalized, and the parameter initiates a new group.

Note that, similar to Section 3.2, while we assume a simplified linear cost model  $ \mathcal{W}(p) = \text{numel}(p) $ in this section for clarity, our framework formulation fully supports the generalized non-linear complexity (detailed in Appendix D.5) inherent to optimizers like Muon and Shampoo.

Integration with Runtime Workflow. The sequence M generated by Algorithm 2 serves as the static execution plan. Effectively, this algorithm automatically chunks the continuous stream of gradients into discrete, load-balanced units—one of which corresponds to the example “Micro Gradient Group j” visualized in Figure 2. During training, the runtime system simply iterates through this precomputed sequence M. For each group  $ M_k $, it triggers the exact Asynchronous Compute Unit lifecycle described in Section 4.1, ensuring that the complex load balancing decisions made offline are executed efficiently with minimal runtime overhead.

### 4.3. Canzona: Framework for Unified, Asynchronous, and Load-Balanced Matrix-based Optimizer

We conclude our methodology by highlighting the cohesive design philosophy that spans both parallelism dimensions. Our framework establishes a strictly  $ \underline{\text{Unified}} $ architecture: neither the DP partitioner (Section 3.2) nor the TP scheduler (Section 4.2) requires modification to the optimizer's internal mathematics. Instead, we treat tensor updates as generic computational tasks defined solely by their cost metrics, making the system  $ \underline{\text{optimizer-agnostic}} $ and compatible with any current or future matrix-based optimizers. Furthermore, both DP and TP strategies converge on a fully  $ \underline{\text{Asynchronous}} $ execution model, ensuring that expensive TensorOps are asynchronously executed. Finally, by enforcing  $ \underline{\text{Load-Balanced}} $ static planning at both DP and TP levels, we effectively neutralize the cost loads that previously hindered the scaling of matrix-based optimizers.

## 5. Experiment

We evaluate our framework on a cluster with up to 512 GPUs, covering experimental setup (Section 5.1 and Appendix C.1), efficiency comparison (Section 5.2), and precision verification (Section 5.3). We provide extended analyses in Appendix C: (1) Full Performance Comparison against NVIDIA's layerwise_optimizer (Appendix C.2); (2) Scalability Analysis across DP/TP and model sizes (Appendix C.3); (3) Generalization to Shampoo and SOAP (Appendix C.4); and (4) Ablation Studies on hyper-parameters (Appendix C.5&C.6).

### 5.1. Experiment Setup

We evaluate the Qwen3 family (1.7B–32B) using the Muon optimizer (sequence length = 4096, batch size per-DP-rank=1) by default, with verification on Shampoo and SOAP. The number of GPUs varies by experiment and is specified in each subsection. We evaluate Canzona via its core strategy, LB-ASC (Load-Balanced Asynchronous Compute), against: (1) SC (Synchronous Compute (DDP/TP)); (2) NVlayerwise (NVIDIA's layerwise_optimizer); and (3) our ablation ASC (Asynchronous Compute (ZeRO-1/TP) (Decoupled architecture without load balancing).

### 5.2. Main Results

All experiments in this section are conducted on a large-scale cluster of 256 GPUs. The distributed topology is configured with a DP size of 32 and a TP size of 8.

Effectiveness of Load Balancing Strategies (Figure 3). We analyze how our proposed strategies mitigate the severe load imbalance inherent in matrix-based optimizers. For Data Parallelism (Figure 3c), standard static partitioning (“Without DP Load Balancing”) results in extreme stragglers, exhibiting a FLOPs imbalance ratio (Max/Avg) of  $ 3.24\times $ and a Memory imbalance ratio of  $ 2.46\times $. In contrast, our  $ \alpha $-Balanced Partitioning drastically reduces these ratios to  $ 1.43\times $ and  $ 1.11\times $, effectively flattening the workload distribution. For Tensor Parallelism (Figure 3b), the naive baseline similarly suffers from high variance (FLOPs Ratio:  $ 3.24\times $). By introducing our Micro-Group Scheduling, we improve the FLOPs ratio to  $ 2.46\times $ and the Memory ratio to  $ 1.16\times $. Crucially, as shown in the Makespan comparison (Figure 3a), this improved balance directly translates to efficiency: LB-ASC achieves the lowest maximum step time (1.05 TFLOPS equivalent) compared to SC and ASC, effectively eliminating the computation bubbles.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_1/imgs/img_in_chart_box_116_134_360_407.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A08Z%2F-1%2F%2F86bdacef6eaa107b87fef1ed830ae97e81a07b4f9a81465e51692eeeed084d33" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Efficiency Comparison</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_1/imgs/img_in_chart_box_365_133_1076_408.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A08Z%2F-1%2F%2F0a71f1ef2c644645aeb4be54a182ffc8ad476bd3fd1abfe8487a64bc3e9924a0" alt="Image" width="58%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Tensor Parallelism Load Balancing Analysis</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Without DP Load Balancing Mem Ratio: 2.4623x, FLOPs Ratio: 3.2384x</div> </div>


<div style="text-align: center;"><div style="text-align: center;">With DP Load Balancing (Mem Ratio: 1.1129x, FLOPs Ratio: 1.4342x)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_1/imgs/img_in_chart_box_119_495_613_731.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A09Z%2F-1%2F%2F5830d2a0160bc1579359f7422e2f15ffa4b97b80dcc0f06925ae40c54d8f8279" alt="Image" width="40%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_1/imgs/img_in_chart_box_615_479_1076_729.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A10Z%2F-1%2F%2F17323ef6f5eac2db560aa0de62879ad8974511eb154b05dbe3aadcc50de26978" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) Data Parallelism Load Balancing Analysis</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3. Main Results: (a) Efficiency Comparison: Our LB-ASC strategy outperforms baselines by effectively eliminating computational bubbles and maximizing device utilization. (b) & (c) Load Balancing Analysis: The visualized load distributions demonstrate that our proposed scheduling algorithms successfully flatten the workload variance for both Tensor Parallelism (b) and Data Parallelism (c), significantly mitigating the straggler problem compared to naive partitioning.</div> </div>


Comparison with layerwise_optimizer (Figure 4). We compare the end-to-end training iteration time against NVIDIA's layerwise_optimizer ("NV-layerwise"), the current best practice for preserving atomicity. As shown in Figure 4, our approach achieves a  $ 1.57\times $ speedup in total iteration time (0.877s vs. 1.381s). This performance gain stems from two critical sources: (1) Drastic Reduction in Optimizer Latency ( $ 5.8\times $ Speedup): Our optimizer step time drops from 0.383s to 0.066s. While NV-layerwise necessitates extra runtime Broadcast or All-Gather to redistribute updated parameters, our zero-communication DP strategy and asynchronous TP pipeline effectively hide the optimization overhead. (2) Improved Fwd-Bwd Efficiency ( $ 1.23\times $ Speedup): Our method also reduces the Forward-Backward pass time from 0.998s to 0.811s. This highlights a structural advantage: NV-layerwise suffers from the geometric conflict described in Appendix D.2, which structurally forces it to rely on gradient All-Reduce (incurring  $ 2\times $ communication volume), whereas our approach utilizes the more efficient, bucket-overlapped Reduce-Scatter.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_2/imgs/img_in_chart_box_203_137_485_378.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A12Z%2F-1%2F%2Ff92bb66e4847c0ccb72035ebec81b9902f02c7c7df419cc9b4b296247608c69d" alt="Image" width="23%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4. End-to-End Iteration Time Comparison: Our framework significantly outperforms layerwise_optimizer. The performance advantage is driven by two factors: (1) the elimination of runtime communication during the optimizer step via our decoupled design, and (2) the preservation of the ZeRO-1 Geometric Constraint mentioned in Appendix D.2.</div> </div>

### 5.3. Precision Verification

To ensure algorithmic correctness, we trained a Qwen3-1.7B model on 400B tokens using the Muon optimizer (DP=8, TP=4). As shown in Figure 5, the training loss trajectory of our strategy LB-ASC is indistinguishable from the standard synchronous baseline (SC). This confirms that our decoupled partitioning and scheduling strategies act as purely system-level optimizations, preserving the exact convergence behavior of the original matrix-based optimizer. More precision verification experiments can be found in Appendix C.4

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//78f1ce76-6f3a-4437-9c77-a8b76e98f9ae/markdown_2/imgs/img_in_chart_box_156_541_532_661.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A12Z%2F-1%2F%2F4b860a230663d9a8f09bd0f238f185b3b5572f32e747bc3ad4f8476628847f54" alt="Image" width="30%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5. Precision Verification: SC Baseline & LB-ASC (Ours)</div> </div>


## 6. Related Work

The deployment of matrix-based optimizers in distributed settings presents a unique system-algorithm conflict. While early works like Distributed K-FAC (Osawa et al., 2019) utilized approximate curvature to mitigate communication costs, modern exact optimizers (e.g., Muon, Shampoo) require strict atomicity that conflicts with standard sharding strategies like ZeRO (Rajbhandari et al., 2020). To resolve atomicity, approaches like NVIDIA's layerwise_optimizer assign states by layer but disregard ZeRO geometric constraints. As detailed in Appendix D.2, this Geometric Incompatibility precludes efficient bucket-based Reduce-Scatter, forcing a fallback to costly All-Reduce (2× volume). Conversely, our framework harmonizes atomicity with geometric partitioning, fully preserving the optimal communication primitives. Please refer to Appendix E for a comprehensive review.

## 7. Conclusion

In this paper, we presented a unified distributed optimization framework that resolves the fundamental conflict between matrix-based optimizers and modern parallel training strategies. By introducing the  $ \alpha $-Balanced Static Partitioning for DP and the Asynchronous Micro-Group Scheduling for TP, we successfully reconciled strict atomicity requirements with massive parallelism. Our extensive experiments on the Qwen3 model family demonstrate that our approach not only eliminates the heavy communication overhead of existing solutions but also effectively neutralizes the load imbalance inherent in second-order optimization, achieving a  $ 1.57\times $ end-to-end speedup.

## References

Ahn, K. and Xu, B. Dion: A communication-efficient optimizer for large models. arXiv e-prints, pp. arXiv—2504, 2025.

Anil, R., Gupta, V., Koren, T., Regan, K., and Singer, Y. Scalable second order optimization for deep learning. arXiv preprint arXiv:2002.09018, 2020.

Golub, G. H. and Van Loan, C. F. Matrix computations. JHU press, 2013.

Gong, W., Scetbon, M., Ma, C., and Meeds, E. Towards efficient optimizer design for llm via structured fisher approximation with a low-rank extension. arXiv preprint arXiv:2502.07752, 2025.

Graham, R. L. Bounds on multiprocessing timing anomalies. SIAM journal on Applied Mathematics, 17(2):416–429, 1969.

Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

Gupta, V., Koren, T., and Singer, Y. Shampoo: Preconditioned stochastic tensor optimization. In International Conference on Machine Learning, pp. 1842–1850. PMLR, 2018.

He, W., Han, K., Zhou, H., Chen, H., Liu, Z., Chen, X., and Wang, Y. Root: Robust orthogonalized optimizer for neural network training. arXiv preprint arXiv:2511.20626, 2025.

Higham, N. J. Stable iterations for the matrix square root. Numerical Algorithms, 15(2):227–242, 1997.

Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., Casas, D. d. L., Hendricks, L. A., Welbl, J., Clark, A., et al. Training compute-optimal

large language models. arXiv preprint arXiv:2203.15556, 2022.

Jordan, K., Jin, Y., Boza, V., Jiacheng, Y., Cecista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks, 2024. URL https://kellerjordan.github.io/posts/muon, 6.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361, 2020.

Khaled, A., Ozkara, K., Yu, T., Hong, M., and Park, Y. Muonbp: Faster muon via block-periodic orthogonalization. arXiv preprint arXiv:2510.16981, 2025.

Li, S., Zhao, Y., Varma, R., Salpekar, O., Noordhuis, P., Li, T., Paszke, A., Smith, J., Vaughan, B., Damania, P., et al. Pytorch distributed: Experiences on accelerating data parallel training. arXiv preprint arXiv:2006.15704, 2020.

Li, X.-L. Preconditioned stochastic gradient descent. IEEE transactions on neural networks and learning systems, 29 (5):1454–1466, 2017.

Liu, H., Li, Z., Hall, D., Liang, P., and Ma, T. Sophia: A scalable stochastic second-order optimizer for language model pre-training. arXiv preprint arXiv:2305.14342, 2023.

Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., Qin, Y., Xu, W., Lu, E., Yan, J., et al. Muon is scalable for llm training. arXiv preprint arXiv:2502.16982, 2025.

Loshchilov, I. and Hutter, F. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101, 2017.

Martens, J. and Grosse, R. Optimizing neural networks with kronecker-factored approximate curvature. In International conference on machine learning, pp. 2408–2417. PMLR, 2015.

Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., et al. Mixed precision training. arXiv preprint arXiv:1710.03740, 2017.

Osawa, K., Tsuji, Y., Ueno, Y., Naruse, A., Yokota, R., and Matsuoka, S. Large-scale distributed second-order optimization using kronecker-factored approximate curvature for deep convolutional neural networks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 12359–12367, 2019.

Qwen, :, Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H.,

Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., Lu, K., Bao, K., Yang, K., Yu, L., Li, M., Xue, M., Zhang, P., Zhu, Q., Men, R., Lin, R., Li, T., Tang, T., Xia, T., Ren, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Wan, Y., Liu, Y., Cui, Z., Zhang, Z., and Qiu, Z. Qwen2.5 technical report, 2025. URL https://arxiv.org/abs/2412.15115.

Rajbhandari, S., Rasley, J., Ruwase, O., and He, Y. Zero: Memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pp. 1–16. IEEE, 2020.

Ruder, S. An overview of gradient descent optimization algorithms. arXiv preprint arXiv:1609.04747, 2016.

Shi, H.-J. M., Lee, T.-H., Iwasaki, S., Gallego-Posada, J., Li, Z., Rangadurai, K., Mudigere, D., and Rabbat, M. A distributed data-parallel pytorch implementation of the distributed shampoo optimizer for training neural networks at-scale. arXiv preprint arXiv:2309.06497, 2023.

Shoeybi, M., Patwary, M., Puri, R., LeGresley, P., Casper, J., and Catanzaro, B. Megatron-lm: Training multibillion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053, 2019.

Vyas, N., Morwani, D., Zhao, R., Kwun, M., Shapira, I., Brandfonbrener, D., Janson, L., and Kakade, S. Soap: Improving and stabilizing shampoo using adam. arXiv preprint arXiv:2409.11321, 2024.

Wang, J., Zhou, P., Dong, Y., Li, H., Li, J., Zhou, X., Lao, Q., Fang, C., and Lin, Z. Conda: Column-normalized adam for training large language models faster. arXiv preprint arXiv:2509.24218, 2025.

Wen, K., Hall, D., Ma, T., and Liang, P. Fantastic pretraining optimizers and where to find them. arXiv preprint arXiv:2509.02046, 2025.

Xie, T., Luo, H., Tang, H., Hu, Y., Liu, J. K., Ren, Q., Wang, Y., Zhao, W. X., Yan, R., Su, B., et al. Controlled llm training on spectral sphere. arXiv preprint arXiv:2601.08393, 2026.

Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.

Zhao, Y., Gu, A., Varma, R., Luo, L., Huang, C.-C., Xu, M., Wright, L., Shojanazeri, H., Ott, M., Shleifer, S., et al. Pytorch fsdp: experiences on scaling fully sharded data parallel. arXiv preprint arXiv:2304.11277, 2023.

### A. Summary of Notations

<div style="text-align: center;"><div style="text-align: center;">Table 1. Summary of Notations</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Symbol</td><td style='text-align: center; word-wrap: break-word;'>Description</td></tr><tr><td colspan="2">System Settings &amp; Preliminaries</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>R</td><td style='text-align: center; word-wrap: break-word;'>Total number of ranks (DP ranks (Section 3) or TP ranks (Section 4))</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{B} $</td><td style='text-align: center; word-wrap: break-word;'>The set of logical buckets  $ \{B_1, B_2, ..., B_N\} $ in the param_and_grad_buffer</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ B_i $</td><td style='text-align: center; word-wrap: break-word;'>The  $ i $-th logical bucket consisting of ordered parameters</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ P_i $</td><td style='text-align: center; word-wrap: break-word;'>The sequence of non-splitable parameters  $ (p_{i,1}, ..., p_{i,M_i}) $ in  $ B_i $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ S $</td><td style='text-align: center; word-wrap: break-word;'>Uniform shard size  $ (\vert B\vert/R) $ in standard ZeRO partition</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{L}_r $</td><td style='text-align: center; word-wrap: break-word;'>The memory interval  $ [(r-1)S, rS) $ assigned to rank r in ZeRO</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ o_p $</td><td style='text-align: center; word-wrap: break-word;'>The starting memory offset (index) of parameter p in the flattened buffer</td></tr><tr><td colspan="2">Load Cost Metrics</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{C}_{\text{mem}}(p) $</td><td style='text-align: center; word-wrap: break-word;'>Memory usage cost of parameter p</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{C}_{\text{comp}}(p) $</td><td style='text-align: center; word-wrap: break-word;'>Computational cost of parameter p (FLOPs)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{C}_{\text{comm}}(p) $</td><td style='text-align: center; word-wrap: break-word;'>Communication cost of parameter p (parameter size, = numel(p))</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{W}_{\text{load}}(p) $</td><td style='text-align: center; word-wrap: break-word;'>Primary metric for load balancing ( $ \mathcal{C}_{\text{mem}} $ or  $ \mathcal{C}_{\text{comp}} $)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{W}_{\text{size}}(p) $</td><td style='text-align: center; word-wrap: break-word;'>Secondary metric for communication grouping (usually  $ \mathcal{C}_{\text{comm}} $)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{W}(p) $</td><td style='text-align: center; word-wrap: break-word;'>A general cost metric assigned to parameter p for load balancing</td></tr><tr><td colspan="2">Problem Formulation &amp; Load-Balance Algorithm for DP LB-ASC</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathbf{s}_i $</td><td style='text-align: center; word-wrap: break-word;'>Slicing vector  $ [s_{i,0}, ..., s_{i,R}] $ containing cut points for bucket  $ B_i $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{U}_i $</td><td style='text-align: center; word-wrap: break-word;'>Set of feasible (atomic) cut points for bucket  $ B_i $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ L_{i,r} $</td><td style='text-align: center; word-wrap: break-word;'>The cumulative load assigned to rank r in bucket  $ B_i $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ S_{i,r} $</td><td style='text-align: center; word-wrap: break-word;'>The data size assigned to rank r in bucket  $ B_i $. Here,  $ S_{i,r} = s_{i,r} - s_{i,r-1} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \alpha $</td><td style='text-align: center; word-wrap: break-word;'>Control parameter  $ \in [0,1] $ trading off between  $ \mathcal{J}_{\text{DP}} $ and  $ \mathcal{J}_{\text{Comm}} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>L</td><td style='text-align: center; word-wrap: break-word;'>Vector tracking the global accumulated load for each rank</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathbf{v}_{\text{even}} $</td><td style='text-align: center; word-wrap: break-word;'>Basis vector for perfectly even distribution</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathbf{v}_{\text{fill}} $</td><td style='text-align: center; word-wrap: break-word;'>Basis vector for deficit-filling distribution</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathbf{v}^* $</td><td style='text-align: center; word-wrap: break-word;'>Blended target allocation vector for the current bucket</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \Phi_i(u) $</td><td style='text-align: center; word-wrap: break-word;'>Cumulative load function of bucket  $ B_i $ up to cut point u</td></tr><tr><td colspan="2">Problem Formulation &amp; Load-Balance Algorithm for TP LB-ASC</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathbb{M} $</td><td style='text-align: center; word-wrap: break-word;'>The sequence of Micro Groups  $ \{M_1, ..., M_K\} $ generated by the scheduler</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ C_{\text{max}} $</td><td style='text-align: center; word-wrap: break-word;'>The maximum capacity constraint (memory or FLOPs) for a single Micro Group</td></tr></table>

### B. Extended Preliminary

### B.1. Data Parallelism and ZeRO

Data Parallelism (DP) is the dominant paradigm for training Large Language Models (LLMs). In standard Distributed Data Parallelism (DDP) (Li et al., 2020) (Figure 1), the model parameters and optimizer states are replicated across all parallel data ranks. While this enables parallel gradient computation, the redundancy of optimizer states consumes a significant portion of GPU memory—often 2–3× the model size for mixed-precision training (e.g., FP32 master weights (Micikevicius et al., 2017) and momentum).

Zero Redundancy Optimizer (ZeRO-1) (Rajbhandari et al., 2020) addresses this redundancy by partitioning the model states across data-parallel ranks. Specifically, ZeRO-1 (Optimizer State Partitioning) shards the optimizer states such that each rank is responsible for updating only a fraction  $ (1/R) $ of the total parameters. This linear reduction in memory footprint is crucial for scaling typically massive models.

Frameworks like Megatron (Shoeybi et al., 2019) implement ZeRO-1 through its DistributedOptimizer, which relies on a unified memory management structure known as the param_and_grad_buffer ("Flat" and "Bucket" boxes in Figure 1). (Because ZeRO-1 has become a default choice in Megatron, we will refer to ZeRO-1 as DP in the following text.)

Continuous Memory Buffer and Bucketing of param_and_grad_buffer. Instead of managing memory for each parameter tensor individually, Megatron flattens all model parameters (and their gradients) into several continuous memory buffers. To facilitate communication overlapping of forward and backward, each continuous buffer is logically divided into  $ N $ buckets. As parameters are registered, they are packed into these buckets sequentially. This contiguous layout is essential for high-performance collective communications, allowing a single large operation (e.g., Reduce-Scatter) to process multiple parameters simultaneously rather than launching many small kernels.

Uniform Partition Rule and ZeRO-1 Geometric Constraint. Crucially, Megatron imposes a strict geometric partition rule. For a bucket of size $B$, the buffer is rigidly divided into $R$ equal contiguous segments of size $S = |B|/R$, entirely agnostic to the boundaries of individual parameter tensors. Consequently, rank $r$ is hard-wired to process the $r$-th segment. This rigid positional mapping forms a fundamental ZeRO-1 Geometric Constraint that is essential for efficient communication primitives like Reduce-Scatter.

The typical training workflow with this buffer structure proceeds as follows:

- Backward Pass: As the backward pass proceeds, gradients are computed and accumulated into the buckets. Once the gradients for all parameters in a bucket are ready, a Reduce-Scatter operation is triggered across all DP ranks. This operation aggregates the gradients and shards them, such that each rank receives only its assigned continuous segment S. Importantly, this communication is overlapped with the backward computation of the subsequent bucket.

- Optimizer Step: Rank r performs the optimizer step (updating parameters) strictly on its assigned memory range  $ [(r-1)S, rS) $.

- Forward Pass: Before the forward computation for a bucket can begin, the updated parameter shards must be gathered from all ranks. An All-Gather operation is triggered in the first micro-step to reconstruct the full parameters for that bucket. Similar to the backward pass, this communication is overlapped with the forward computation of the previous bucket.

### B.2. Tensor Parallelism

While Data Parallelism distributes the batch dimension, Tensor Parallelism (TP) reduces the memory footprint of activation and parameters by partitioning the model execution itself across multiple devices. Megatron introduces an efficient TP scheme tailored for Transformer architectures, splitting individual weight matrices across multiple GPUs.

Specifically, Megatron utilizes two splitting strategies: Column Parallelism and Row Parallelism. In a Multi-Head Attention (MHA) or Feed-Forward Network (FFN) block, the first linear layer is typically column-parallelized (splitting the output dimension), while the second linear layer is row-parallelized (splitting the input dimension). This arrangement allows the output of the first layer to be fed directly into the second layer without synchronization, requiring only a single All-Reduce communication operation in the forward pass (and one in the backward pass) per block. TP is orthogonal to DP; typically, DP is applied across nodes while TP is applied within a node to minimize the latency of the frequent All-Reduce operations.

### B.3. Matrix-based Optimizers

Compatibility with Element-wise Optimizers. This rigid partition scheme works seamlessly for standard optimizers like AdamW (Loshchilov & Hutter, 2017) or SGD (Ruder, 2016). These optimizers are element-wise: the update for a parameter scalar w depends solely on its gradient g and its historical states (e.g., momentum m, v).

 $$ w_{t+1}^{(i)}=\mathrm{U p d a t e}(w_{t}^{(i)},g_{t}^{(i)},m_{t}^{(i)},v_{t}^{(i)}) $$ 

Since the operations on the  $ i $-th element are independent of the  $ j $-th element, cutting a parameter tensor at an arbitrary index does not affect mathematical correctness. The DistributedOptimizer can essentially treat the entire model as one giant 1D vector without awareness of tensor boundaries.

Matrix-based Optimizers. Recent advances in optimization have introduced algorithms that move beyond element-wise updates to utilize second-order information or structural properties of the weight matrices. We refer to these as Matrix-based Optimizers.

Examples include Muon (Jordan et al.), which applies Newton-Schulz iterations to orthogonalize weight matrices, and Shampoo (Gupta et al., 2018), which utilizes preconditioning matrices derived from the Kronecker product of gradients.

Unlike element-wise, these optimizers operate at tensor granularity. For a parameter  $ W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}} $, the update rule typically involves MatrixOp like Singular Value Decomposition (SVD) or Matrix Multiplication:

 $$ W_{t+1}=W_{t}-\eta\cdot MatrixOp(W_{t},\nabla W_{t}) $$ 

This imposes an Atomicity Constraint: the optimizer requires access to the complete dimensions of the tensor W to perform the update. The arbitrary slicing performed by the standard Megatron param_and_grad_buffer—which might cut a single parameter W across two different ranks—renders the local computation of MatrixOp impossible without expensive on-the-fly communication to reconstruct the tensor. Consequently, adapting DP or TP for matrix-based optimizers requires a partition strategy that respects parameter boundaries.

### C. More Experiments

### C.1. Full Experiment Setup

Models and Optimizers. We evaluate the scalability and efficiency of our framework using the Qwen3 (Yang et al., 2025) model family, scaling from 1.7B to 32B parameters. To verify the generality of our approach across different matrix-based algorithms, we conduct experiments with three representative second-order optimizers: Muon (Jordan et al.), Shampoo (Gupta et al., 2018), and SOAP (Vyas et al., 2024). Most of the experiments primarily report the detailed performance analysis using Qwen3-32B trained with the Muon optimizer, unless otherwise specified. The training configuration utilizes a batch-size per DP rank of 1 and a sequence length of 4096.

Baselines and Methods. We compare three distinct optimization strategies to demonstrate the effectiveness of our decoupled load-balancing framework:

- SC (Synchronous Compute, Baseline, Paradigm 1 in Section 3.1): Represents the naive practice (e.g., DDP for DP and All-Gather for TP). It employs naive non-partitioning (DP-SC) and synchronous collective communication (TP-SC), resulting in redundant computation and blocking synchronization.

- NV-layerwise (Baseline, Paradigm 2 in Section 3.1): NVIDIA's layerwise_optimizer implementation. It assigns optimizer states at the granularity of whole layers to respect tensor boundaries. However, as analyzed in Section 3 and Appendix D.2, this approach introduces a Geometric Incompatibility between task assignment and parameter partition. This mismatch precludes efficient bucket-based Reduce-Scatter overlapping and necessitating expensive All-Reduce operations.

- ASC (Asynchronous Compute, Paradigm 3 in Section 3.1): Adopts our proposed decoupled architecture to enable asynchronous execution (DP-ASC + TP-ASC) but utilizes naive partitioning without load-aware scheduling.

- LB-ASC (Load-Balance Asynchronous Compute, Our Framework's Core Strategy): The complete implementation of our proposed strategies (DP-LB-ASC + TP-LB-ASC), which integrates the  $ \alpha $-Balanced Static Partitioning for DP and the Greedy LPT scheduling for TP to minimize stragglers.

Evaluation Metrics. We analyze system performance using two primary metrics:

1. Runtime Breakdown: We report the wall-clock time for different training phases. To provide a comprehensive performance context, we include the  $ F_{wd} $-Bwd time (Forward and Backward pass) and standard AdamW optimizer time as references. The primary metric for comparison is the Target Optimizer time (e.g., Muon step latency). All reported timings are averaged over 10 runs and 10 steps within each run to ensure stability.


2. Load-Balance Ratio: To quantify the severity of the long-tail straggler problem, we define the Load-Balance Ratio  $ (R_{LB}) $ for both memory footprint and computational FLOPs:

$$ R_{LB}=\frac{\max_{r}(\mathcal{v}_{r})}{\mathrm{avg}_{r}(\mathcal{v}_{r})} $$

where $\mathcal{v}_{r}$ represents the metric value (Peak Memory or FLOPs) on rank  $ r $. An ideal balanced system yields  $ R_{LB} \approx 1.0 $, while a higher ratio indicates severe imbalance.

### C.2. Full Performance Comparison with layerwise_optimizer

To rigorously evaluate the superiority of our proposed framework over the current state-of-the-art solution for atomicity preservation, we conduct a comprehensive comparison against NVIDIA's layerwise_optimizer on a cluster with up to 256 GPUs. Figure 6 presents the step latency breakdown across the entire Qwen3 model family (1.7B, 4B, 8B, 14B, and 32B) under various Data Parallel (DP) and Tensor Parallel (TP) configurations.

Consistent Superiority. The results demonstrate that our proposed framework consistently outperforms NV-layerwise in every tested configuration. The total iteration time reduction ranges from significant to dramatic, driven primarily by the optimization of the optimizer step (Purple bar). For instance, in the Qwen3-32B (DP16-TP8) setting, our method reduces the specific optimizer latency by approximately 8.3x compared to NV-layerwise.

Robustness to Model Size. A key observation is that the performance gap widens as the model size increases. For smaller models like Qwen3-1.7B, the absolute time savings are noticeable but bounded by the relatively low computational cost of the optimizer. However, as we scale to Qwen3-32B, the matrix-based operations become computationally dominant. NV-layerwise, constrained by expensive collective All-Reduce and extra All-gather, exposes this latency fully. In contrast, our asynchronous pipeline effectively hides these expensive communication operators, resulting in a more pronounced speedup for larger models.

Robustness to Parallelism Strategies. We further observe that our advantage remains robust regardless of the specific parallelism split (e.g., comparing DP16-TP8 vs. DP32-TP4). While NV-layerwise shows sensitivity to the communication patterns induced by different TP sizes, our static partitioning and micro-group scheduling adapt to the changing topology, maintaining high throughput. This confirms that our load-balancing algorithms are agnostic to the specific dimension of parallelism employed.

<div style="text-align: center;"><div style="text-align: center;">DP16-TP4</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_135_314_358_480.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A03Z%2F-1%2F%2F2336ba82fd0b02cc69bf07bac53e1bd04c96db5011d9518ab215da7d277a5496" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fwd-Bwd time DP16-TP8</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_135_494_357_636.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A03Z%2F-1%2F%2F0936e8be7d8508825d70b1dc7f4f0ff6b836cce28b08f5a3263a9c9d27679db5" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_386_328_574_473.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F0c0ce18d3c3a9178b3e54bc01b5e5855d2f5b99d8a3ac894fe6e84e1f0fbc764" alt="Image" width="15%" /></div>


Muon time

DP32-TP4

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_386_487_573_633.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F9c81cae03d683c623b6b7034b7effdeef73e98a08c918b32a6a2df1375d4125f" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_603_327_790_473.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F5527a9d86d611db070bc44328b71b68fb17535611c0ba428971aed06e3f6ed52" alt="Image" width="15%" /></div>


DP64-TP4

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_603_492_790_635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F05f99f19c76f2df5d79bf719e60ecc9c377579f501a1e7d82333eca39caad07d" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_135_641_357_794.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F373c3c3266f1fa83306caa57299063fd1899016a643f7998bacf810a8fabc84e" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_819_320_1007_474.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F78a956dfeec62a433e70c313e94e4b294634ac7d55a8f4e8cc229690ae111d61" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_819_481_1007_635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F6df521f5c19ebb13ede9369238a0987e69f7d17ddc8b306be6c5f152d9a61bbe" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_384_645_574_794.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2Fef15933582cd9ca22b4f93ff00fc43f2aa9c83143a794384ead13a4d5c159b6d" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_602_650_791_794.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2Fc0d227bb92643facc6224addcdc211904bf52781b6b776fcd08c93faca5f64ff" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_136_799_356_954.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2F60e08694488d950671ab39260d0ce73a8b57f1526c67f6e7c8fd9457ff4b4193" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_819_648_1007_794.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2Fe23509b1edcd6a25b46b69dd86a0a9f7bf6484153079d0559f9064e6332ca9f8" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_384_806_574_954.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2F25e8f4aaf4ea7612a77afd724e0bd45121cc9745b4a0eed96ec021fe1a908d3b" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_601_807_790_956.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2F98e3ff51f558e8197be890d809709797f55cd10409ceda1ae4a394e17f4edd65" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_135_960_357_1160.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2Fe37fd85d84fe22196e629ef095f98c21ce5bfa733d6739f4cd7467b6d8bf86aa" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_818_807_1007_956.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2F38503cedb3ac89c33e40a0d6e6068a7dc3b47ff433355b2ed31b85cb57107f7a" alt="Image" width="15%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_370_964_574_1161.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2F65f902c86b312285b0f95b9f07b5fa544e32a1834ba702833c5f3969ab12ce7e" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_586_968_792_1158.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2F3dbb917c648e0fc0557d25f9f33e8804639efec3dfb1d9e6f5e89d74d7409671" alt="Image" width="16%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_1/imgs/img_in_chart_box_806_967_1007_1156.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2Febe9d177bb34704eb6b39cdea7b68de6b341d8076fd5ba4d1bc133b623295de5" alt="Image" width="16%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6. End-to-End Performance Comparison with NVIDIA layerwise_optimizer. We compare the breakdown of step latency between layerwise_optimizer (NV-layerwise) and our proposed framework across the Qwen3 model family (ranging from 1.7B to 32B parameters) under various parallelism configurations. (Top Row) Results for smaller models (1.7B, 4B) showing consistent latency reduction. (Bottom Row) Results for larger models (14B, 32B) where the computational complexity of the optimizer increases. Our method demonstrates robust scalability, with the performance gap widening as the model size and optimizer complexity grow, primarily due to the significant reduction in Optimizer Time (Purple bar).</div> </div>

Supplementary Experiment of Fwd-Bwd Communication Efficiency To quantitatively verify the effectiveness of communication overlap during the Forward-Backward (Fwd-Bwd) pass, we designed a comparative experiment. Since isolating precise communication and computation times within the complex pipelining of Fwd-Bwd is challenging, we established two reference baselines using the standard AdamW optimizer training in Megatron: (1) AdamW (All-Reduce, DDP), where gradients are collected via overlapping All-Reduce, representing the latency upper bound; and (2) AdamW (Reduce-Scatter, ZeRO-1), where Reduce-Scatter communication is optimally overlapped with computation (standard ZeRO-1 behavior), representing the theoretical lower bound.


Figure 7 demonstrates that our proposed framework successfully preserves the efficient bucket-based communication mechanism, achieving Fwd-Bwd latencies that closely track the AdamW (Reduce-Scatter) baseline. In contrast, the layerwise_optimizer exhibits latencies matching the AdamW (All-Reduce) baseline, confirming that its violation of ZeRO-1 geometric constraints prevents effective hiding of communication overhead. We note that in certain configurations, our Fwd-Bwd time is marginally higher than the ideal AdamW (Reduce-Scatter) setting. This minor discrepancy arises because our load-balancing strategy necessitates variable-sized parameter chunks (Section 3.3), introducing slight communication imbalances compared to AdamW's perfectly equal chunks. However, this impact is negligible compared to the significant performance penalty of the inefficient All-Reduce primitive.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//382340f3-6a23-422a-99b3-cecfc9dc3f7b/markdown_2/imgs/img_in_chart_box_113_1028_1078_1261.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A07Z%2F-1%2F%2Fc740aa51950639bc9e6448de4d4100af36826087f4e961413159c59cc3306bc6" alt="Image" width="78%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7. Verification of Communication Efficiency in Forward-Backward Pass. We compare the Fwd-Bwd step latency of our framework and the NV-layerwise against two controlled baselines: AdamW with All-Reduce (simulating the heavy communication volume necessitated by layer-wise partitioning) and Reduce-Scatter (representing the optimal ZeRO-1 communication volume). The results show that the NV-layerwise (blue) consistently aligns with the AdamW All-Reduce baseline (teal solid), confirming that its performance is bottlenecked by the 2x communication volume of All-Reduce operations despite overlapping. Conversely, our method (orange) closely tracks the AdamW Reduce-Scatter baseline (teal hatched), confirming that our static partitioning strategy successfully preserves the efficient communication capabilities of the underlying Megatron framework.</div> </div>

### C.3. Scaling Analysis

We investigate the scalability of our approach on a large-scale cluster of up to 512 GPUs from two dimensions: system size (Parallelism Scaling) and workload complexity (Model Size Scaling).

Parallelism Scaling (Figure 8). We fix the model size (Qwen3-32B) and scale the number of GPUs.

- Data Parallelism (Figure 8a): With 1P fixed at 4, as we scale the DP size from 16 to 128, the statistical variance in parameter sizes naturally leads to severe load imbalance in naive strategies. The ASC baseline exhibits a linear degradation in the load-balance ratio for both memory and FLOPs, leading to increased optimizer time due to stragglers. Conversely, our DP LB-ASC ( $ \alpha $-Balanced) strategy maintains a load-balance ratio close to the ideal 1.0, effectively neutralizing the straggler effect even at large scale (128 DP ranks).

- Tensor Parallelism (Figure 8b): Similarly, with PP fixed at 4 and DP fixed at 4, increasing TP size typically exacerbates the fragmentation of weight matrices. The baseline shows a sharp increase in computational imbalance. Our MicroGroup Scheduling (TP LB-ASC) successfully mitigates this, keeping the FLOPs load-balance ratio significantly lower than the baseline, thereby preserving low optimizer latency as the system scales.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_0/imgs/img_in_chart_box_150_565_1039_1148.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A03Z%2F-1%2F%2Fcea9ddc538c636328ffc391ffd970a402d743a86ec0c7efdb5828cd3757580a6" alt="Image" width="72%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Tensor Parallelism Size Scaling Analysis (Fix PP=4 and DP=4)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8. Parallelism Scaling Analysis. We evaluate the scalability of our load balancing algorithms as the degree of parallelism increases. (a) Data Parallelism Scaling: We fix the model (Qwen3-32B, Muon) and scale DP size from 16 to 128. While our proposed ASC suffers from increasing load imbalance (rising load-balance ratio) and slower convergence, our  $ \alpha $-Balanced strategy (DP LB-ASC) maintains a near-optimal load-balance ratio ( $ \approx $ 1.0) and stable optimizer time. (b) Tensor Parallelism Scaling: Similarly, scaling TP size from 2 to 8 reveals that our Micro-Group Scheduling (TP LB-ASC) effectively neutralizes the straggler effect that plagues the non-load-balanced ASC.</div> </div>

Model Size Scaling (Figure 9). We analyze how parameter heterogeneity affects load balancing as models grow from 1.7B to 32B. For these experiments, we fix the parallelism configuration to DP=16 and TP=4.

- DP Load Balance (Figure 9a): Larger models typically contain a wider variance of tensor shapes (e.g., larger embedding layers vs. smaller projection heads). This heterogeneity causes the naive partitioning's load-balance ratio to increase significantly with model size. Our LB-ASC strategy adapts to this heterogeneity, maintaining a flat LB profile.

- TP Load Balance (Figure 9b): Interestingly, for TP, the baseline imbalance does not strictly increase with model size but fluctuates based on the specific architecture (e.g., hidden dimension size). However, our greedy scheduling algorithm consistently finds a near-optimal packing, ensuring that our performance advantage is sustained across all model sizes.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_1/imgs/img_in_chart_box_181_131_591_370.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2Fd4e3efd9e533baef915431497283c99ff8440ab9689155748adc80c039fc0709" alt="Image" width="33%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_1/imgs/img_in_chart_box_592_131_1012_371.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2F09ab19eee69285d059960062e7b01763a4a181d470fb80158c4e92fee1ae7912" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Model Size Scaling with DP-load-balance Analysis</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_1/imgs/img_in_chart_box_182_437_590_670.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2Fa29d98edc925371edf9d6a241afd19e4608ecad4c52200a24b927620b982bc97" alt="Image" width="33%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_1/imgs/img_in_chart_box_593_437_1010_671.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A04Z%2F-1%2F%2Fccfa6155764df05a284387988a7f8ab8e66fac6a9b27089e3b9c2592ad8d1770" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Model Size Scaling with TP-load-balance Analysis</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9. Model Size Scaling Analysis. We evaluate the robustness of our load balancing algorithms across different model sizes (1.7B to 32B). (a) Data Parallelism: Larger models introduce greater parameter heterogeneity, causing the load-balance ratio of the baseline (ASC) to degrade significantly. Our LB-ASC strategy maintains a consistent balance. (b) Tensor Parallelism: The load imbalance fluctuates based on the specific hidden dimension alignment, yet our Greedy Scheduling consistently optimizes the packing.</div> </div>

### C.4. Generalization to Other Optimizers (Shampoo & SOAP)

To verify the generality of our framework beyond Muon, we evaluate its performance on Shampoo and SOAP, two other representative matrix-based optimizers. These algorithms involve distinct cubic-complexity operations (SVD and Eigendecomposition, respectively), serving as robust test cases for our system's adaptability.

Efficiency (Figures 10a & 11a). These experiments are conducted on 256 GPUs. Due to the significant memory overhead of Shampoo and SOAP preconditioners, we utilize Qwen3-14B with a configuration of PP=2, DP=32, and TP=4 to accommodate the state requirements. The matrix operations in Shampoo and SOAP incur high computational costs, as evidenced by the high latency in the SC baseline (e.g., Shampoo step takes 3.313s). The experimental results confirm that our proposed framework remains highly effective in this context. By applying our unified partitioning and scheduling strategy, we reduce the optimizer step time to 0.110s for Shampoo and similarly for SOAP. This represents a speedup of over 30x, demonstrating that our framework can successfully handle diverse matrix-based workloads without requiring algorithm-specific tuning.

Precision (Figures 10b & 11b). We validate correctness by training a Qwen3-1.7B model for 400B tokens using a DP=8, TP=4 configuration. The loss curves for both Shampoo and SOAP under our framework overlap perfectly with the standard synchronous baseline. It is important to emphasize that LB-ASC strategy is a purely system-level optimization. Unlike methods that approximate curvature or skip updates to save time, our approach strictly adheres to the original optimizer's mathematical definition. Consequently, there is zero mathematical precision loss, and the convergence behavior is identical to that of the baseline.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_2/imgs/img_in_chart_box_116_133_495_419.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2Fd5eb39b58937ad30a09cf261ccfc7df5d758595ddcee647a8560b9b24deb2906" alt="Image" width="30%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Efficiency Validation with Qwen3-14B</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_2/imgs/img_in_chart_box_501_137_1076_417.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A05Z%2F-1%2F%2F58f504521fb869503244dd18b87ff0d26f9695e338dd32b6d702cd9f8eca7948" alt="Image" width="46%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Precision Validation with Qwen3-1.7B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10. Generality Validation with Shampoo Optimizer. (a) Efficiency: Comparison of step time for Qwen3-14B using the Shampoo optimizer. The results demonstrate that our proposed LB-ASC strategy is equally effective for Shampoo, achieving a drastic speedup compared to both the synchronous (SC) and asynchronous (ASC) methods. (b) Precision: Training loss curves for Qwen3-1.7B confirm that our system optimizations do not alter the convergence trajectory compared to the synchronous baseline.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_2/imgs/img_in_chart_box_116_571_496_858.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2Fca139fdbd56b5dbfbbb03e4677741ce6dc0e17089a03d5d78dc604b4013a08f3" alt="Image" width="31%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Efficiency Validation with Qwen3-14B</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//725b322b-be5d-4210-a9c1-b2822a860b0d/markdown_2/imgs/img_in_chart_box_502_575_1075_855.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A06Z%2F-1%2F%2F33b9790c9ea5003db9d421f68ddb67d10f17a8a5c2664e4b190abea98563daf5" alt="Image" width="46%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Precision Validation with Qwen3-1.7B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 11. Generality Validation with SOAP Optimizer. (a) Efficiency: Step time comparison for Qwen3-14B trained with the SOAP optimizer. Similar to the Shampoo results, our framework generalizes well to SOAP, significantly reducing step latency. (b) Precision: The loss curve for Qwen3-1.7B confirms that our implementation introduces no algorithmic deviation, ensuring mathematical equivalence with standard synchronous training.</div> </div>

Load Balance (Figure 12). The load distribution analysis for Shampoo / SOAP further corroborates the effectiveness of our proposed LB-ASC strategy. Despite the different computational characteristics of Shampoo compared to Muon, our scheduler successfully flattens the workload variance (reducing the FLOPs load-balance ratio from > 2.0 to ≈ 1.05), ensuring efficient hardware utilization across all ranks.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_0/imgs/img_in_chart_box_112_374_613_644.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2Ff36797ae521c1a4f00f609c1f46983f75046add24cb463e6921d972a8a8ee2a0" alt="Image" width="40%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_0/imgs/img_in_chart_box_613_373_1077_644.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2F5ce87d9d872f6a9638d3159684da034a2cff69b34685c69a2f32d37c57bdee60" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Data Parallelism Load Balance Ratio</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_0/imgs/img_in_chart_box_303_700_885_1067.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A12Z%2F-1%2F%2F24a3b4208b077193c46233dfbd40aa613ca226cd413fcf7f04a950cd8f0aeb82" alt="Image" width="47%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Tensor Parallelism Load Balance Ratio</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12. Load Balance Analysis for Shampoo/SOAP. Visualization of the load distribution (Memory and FLOPs) across ranks for the Shampoo optimizer. Similar to the Muon results, the naive partitioning (Left) leads to significant computational bubbles and memory peaks, while our proposed load-balancing strategy (Right) effectively flattens the distribution, achieving a near-perfect load-balance ratio.</div> </div>


### C.5. DP Load Balance  $ \alpha $ Analysis

We conduct an ablation study on 128 GPUs (configured as PP=8, DP=16) to determine the optimal value of the control parameter  $ \alpha $ in our  $ \alpha $-Balanced Greedy LPT algorithm (Section 3.2). Recall that  $ \alpha \to 0 $ prioritizes uniform communication sizes (matching standard ZeRO), while  $ \alpha \to 1 $ prioritizes balanced optimizer computational load. As shown in Figure 13, as  $ \alpha $ increases from 0.0 to 1.0, the Muon time (Purple bar) decreases monotonically. This confirms that computational stragglers are the primary bottleneck during the optimizer step. Crucially, while increasing  $ \alpha $ introduces slight non-uniformity in the communication bucket sizes (potentially affecting Fwd-Bwd time), the Fwd-Bwd time (Green bar) remains relatively stable. This stability suggests that the efficient communication overlapping in Megatron effectively masks the minor communication imbalances introduced by our sizing strategy. Consequently, setting  $ \alpha = 1.0 $ yields the best end-to-end performance, justifying our design choice to prioritize computational load balancing in the final implementation.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_1/imgs/img_in_chart_box_204_145_980_434.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A13Z%2F-1%2F%2F66a0280a3a5bf9e3ab9636d21aeb64b334a0fc11fec55039a0fec8e44ba6a5f5" alt="Image" width="63%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 13. Sensitivity to DP Load-Balance Factor  $ \alpha $. We analyze the impact of the control parameter  $ \alpha $ (ranging from 0.0 to 1.0) on the total step latency for Qwen3-32B.  $ \alpha = 0 $ prioritizes communication size uniformity, while  $ \alpha = 1 $ prioritizes optimizer computational load balance. The results indicate that setting  $ \alpha = 1.0 $ yields the lowest total time, suggesting that computational stragglers in the optimizer are the dominant bottleneck, while communication imbalance in the Fwd-Bwd pass is effectively hidden by overlap.</div> </div>


### C.6. TP Communication Fusion Analysis

We analyze the impact of the Micro-Group Fusion strategy for Tensor Parallelism (Section 4.1) using 128 GPUs with DP=16 and TP=8. We vary the maximum capacity constraint ( $ C_{max} $) of the micro-groups, which dictates the buffer size for the fused All-to-All communication.

Figure 14 illustrates the Optimizer Time as a function of  $ C_{max} $. The “No-Fuse” baseline, which performs communication for each tensor individually, suffers from high latency ( $ \approx 0.11s $) due to the overhead of launching many small kernels and poor bandwidth utilization. Enabling fusion immediately drops the latency to  $ \approx 0.073s $. We observe that performance improves slightly as  $ C_{max} $ increases, stabilizing around 512MB. Beyond this point (1024MB, 2048MB), the latency plateaus, indicating that the All-to-All bandwidth is fully saturated. This result confirms that our fusion strategy is essential for efficiency and that the system is robust to the specific choice of  $ C_{max} $ provided it is sufficiently large to saturate the interconnect.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_1/imgs/img_in_chart_box_254_977_936_1297.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A13Z%2F-1%2F%2F4f1fac2b0c56f05c6e9a338978d21c8a5898bbe0fab5690bf1d9a7a02e9b5162" alt="Image" width="55%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 14. TP Micro-Group Fusion. We evaluate the impact of fusing tensor updates into Micro Groups with varying capacity constraints ( $ C_{max} $). "No-Fuse" represents treating each tensor individually. The results demonstrate that fusing communication significantly reduces optimizer time by saturating All-to-All bandwidth. Performance plateaus once  $ C_{max} $ exceeds 1024MB, indicating the optimal granularity for overlap.</div> </div>


### D. Supplementary Explanation

### D.1. Load-Balance Algorithm Latency

It is worth noting that the load-balancing algorithms described in Section 3.2 and Section 4.2 are executed strictly as a one-time offline planning step during model initialization. Consequently, they introduce  $ \underline{\text{almost zero overhead}} $ to the subsequent training iterations. Furthermore, the computational cost of this initialization phase itself is negligible: both algorithms are designed as efficient greedy heuristics with a time complexity dominated by sorting ( $ O(N \log N) $), where N is the number of parameter tensors or buckets (typically in the scale of thousands).

In our large-scale experiments with Qwen3-32B on 256 GPUs, the offline planning phase completes in milliseconds. This latency is orders of magnitude smaller than the heavy system initialization procedures, such as CUDA context creation, memory allocation, and NCCL communicator setup (which typically span tens of seconds to minutes). Consequently, the scheduling overhead is effectively imperceptible and cannot be distinguished from system noise during the model initialization stage.

Given that this overhead is effectively imperceptible and indistinguishable from system noise, we omit specific latency experiments for the load-balancing phase in our reported results.

### D.2. The Geometric Incompatibility of Layer-wise Partitioning

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//bf2eeac2-492f-41cb-976b-02cb79d706a6/markdown_2/imgs/img_in_image_box_116_613_1072_952.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A14Z%2F-1%2F%2Fcff5d2ad3f48d562a121558d170a55f2f6e456204d2a81d65a475b3ee3c62ae4" alt="Image" width="78%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 15. Visualization of Geometric Incompatibility. (Left) Ours: Our approach respects both Atomicity and the strict Geometric Constraints of ZeRO-1 primitives. By optimizing slice sizes (shifting boundaries) inside bucket without scrambling the physical parameter sequence, we preserve the contiguous bucket abstraction. This alignment enables the use of the optimal Reduce-Scatter primitive. (Right) Layer-wise: Strategies relying on Global Load Balancing (e.g., Global LPT) assign tasks purely by weight (e.g., assigning heavy parameter  $ P_3 $ to DP1) regardless of their physical location. This Data-Task Mismatch (visualized by the interleaved DP1/DP2 assignments in the bucket view) breaks bucket coalescing. Consequently, under Megatron ZeRO-1's fixed geometric slicing and bucket coalescing assumption, the system must abandon bucket-based Reduce-Scatter in favor of bucket-based All-Reduce or per-parameter-based Reduce-Scatter, incurring  $ \frac{2x}{} $ communication volume and higher latency. (Note: The visualization of the third bucket ( $ P_6 $,  $ P_7 $,  $ P_8 $,  $ P_9 $) in the right sub-figure is omitted here because its load-based assignment ( $ P_6 \in DP1 $,  $ \{P_7, P_8, P_9\} \in DP2 $) coincidentally aligns with the geometric rank order (monotonic), thus not violating the ZeRO-1 Geometric Constraint.)</div> </div>


Mechanism (The "Hybrid" ZeRO-1). Existing layer-wise strategies (e.g., NVIDIA's layerwise_optimizer) operate as a hybrid system to reconcile atomicity with distribution. During the Forward and Backward passes, they function in a DDP mode and utilize standard All-Reduce (incurring  $ 2\times $ communication volume compared to ZeRO-1's Reduce-Scatter) to synchronize gradients. However, for the Optimizer Step, they shard the optimizer states and employ a Global Load Balancing strategy (Global LPT) to assign the ownership of optimizer states. This assignment is based strictly on computational weights (e.g., placing heavy layers on specific ranks) to equalize execution time, disregarding the physical memory layout of the parameters.

The Conflict (ZeRO Geometric Incompatibility in Megatron). This design introduces a fundamental conflict between the logical task assignment and the physical communication primitives used in modern training stacks like ZeRO-1.

- ZeRO-1 Primitive (Position-Based): The efficient Reduce-Scatter primitive (Appendix B) relies on a strict Geometric Partitioning logic (Figure 15 (Right)). For a contiguous bucket of size $B$ across $R$ ranks, the primitive rigidly dictates that the $r$-th geometric slice (interval $\left[\frac{r-1}{R}B,\frac{r}{R}B\right)$) is sent to Rank $r$. The destination is determined solely by the data's physical position in the buffer.

- Layer-wise Logic (Weight-Based): In contrast, the layer-wise allocator assigns parameter update tasks based on load. As illustrated in Figure 15 (Right), a heavy parameter such as  $ P_{3} $ might be assigned to DP1 to balance the global workload, even though its physical position in the buffer falls within a region that geometrically belongs to or is interleaved with DP2. This creates a clear Data-Task Mismatch.

The Consequence: The "Lose-Lose" Dilemma. Due to this data-task mismatch, layer-wise approaches are forced to choose between two suboptimal communication paths:

- Option A: The Bandwidth Penalty (Forced All-Reduce). This is the default choice for current layerwise_optimizer implementations. Since the system cannot coalesce the geometrically-fragmented task assignments into a single geometry-based Reduce-Scatter, it defaults to All-Reduce. This broadcasts full gradients to all ranks, ensuring that every rank receives the necessary data regardless of its assignment. However, this incurs 2x the communication volume compared to ZeRO-1's Reduce-Scatter, significantly increasing the bandwidth requirement.

- Option B: The Latency Penalty (Forced Reduce-Scatter). Alternatively, one might attempt to enforce a Reduce-Scatter (sending only the specific parameter data to its assigned rank). However, this fundamentally breaks the Bucket Coalescing abstraction. Because the destination ranks are no longer geometrically aligned—visualized in Figure 15 as the interleaved assignment sequence  $ P_{1}(DP1) \rightarrow P_{2}(DP2) \rightarrow P_{3}(DP1) $—the system cannot launch a single monolithic kernel for the entire bucket. Instead, it must dismantle the bucket and trigger discrete, per-parameter communication kernels to route specific tensors to their arbitrary destinations. This introduces massive kernel launch overhead and prevents the system from saturating the interconnect bandwidth, shifting the bottleneck from bandwidth to latency.

Compounded Penalty on Parameter Update. Crucially, this geometric violation extends beyond gradient synchronization to parameter reconstruction. Under ZeRO-1 geometric constraints, the updated parameters are gathered via a bucket-based All-Gather that is efficiently overlapped with the Forward pass computation. However, because layer-wise partitioning misaligns the ownership of the updated parameters with their geometric shards, a standard coalesced All-Gather is impossible. Consequently, implementations are forced to either: (1) perform an explicit All-Gather or Broadcast within the Optimizer Step to redistribute weights (adding significant exposed latency, as observed in our baseline experiments); or (2) resort to inefficient per-parameter All-Gather operations during the Forward pass, which destroy the overlap efficiency.

In summary, our framework outperforms layer-wise approaches because our  $ \alpha $-Balanced Partitioning respects not only the Atomicity Constraint but also the Geometric Constraints of ZeRO-1 primitives. By optimizing slice sizes without breaking the sequential rank ordering, we retain the efficient, coalesced Reduce-Scatter capability in backward, and the corresponding overlapped, coalesced All-Gather in forward, that layer-wise strategies are structurally forced to abandon.

### D.3. Detailed Walkthrough of Load-Balancing Algorithms

In this section, we provide a rigorous walkthrough of the two core scheduling algorithms proposed in the paper. We explain the mathematical intuition behind the variable definitions and the algorithmic decisions.

Algorithm 1:  $ \alpha $-Balanced Static Partitioning (DP) The core challenge in DP is determining the cut points  $ s_{i,r} $ for a bucket  $ B_{i} $ such that we balance two objectives: DP Computational Load vs. Fwd-Bwd Bucket Communication Uniformity.

Intuition of the Control Parameter  $ \alpha $: The algorithm constructs a Target Allocation Vector  $ v^{*} $ for the current bucket by blending two basis vectors:

Algorithm 3 Micro-Group Construction with Greedy Rollback

1: Input: Parameters  $ \mathcal{P} $, Shapes  $ \mathcal{S} $, Capacity  $ C_{max} $, Ranks  $ R $

2: Output: List of Micro Groups  $ \mathbb{M}_{opt} $ where each  $ M \in \mathbb{M}_{opt} $ contains assignments  $ \{(p, rank)\} $

3: {Phase 1: Deterministic Global Sort}

4:  $ \mathcal{I}_{meta} \leftarrow [(\text{Cost}(p), p, s) $ for  $ p, s $ in zip $ (\mathcal{P}, \mathcal{S}) $]

5: Sort  $ \mathcal{I}_{meta} $ descending by Cost

6:  $ \mathbb{M}_{opt} \leftarrow [\mathcal{p}] $

7:  $ M_{curr} \leftarrow [\mathcal{p}] $ {Current candidate items}

8:  $ idx \leftarrow 0 $

9: while  $ idx < \text{Length}(\mathcal{I}_{meta}) $ do

10:    item  $ \leftarrow \mathcal{I}_{meta}[idx] $

11:     $ M_{curr} $.append(item)

12:    {Simulation Step: Try to solve partition for current candidate list}

13:    Assignments,  $ L_{max} \leftarrow \text{MINHEAPSOLVER}(M_{curr}, R) $

14:    if  $ L_{max} \leq C_{max} $ then

15:        {Valid: Item fits. Continue accumulating.}

16:     $ idx \leftarrow idx + 1 $

17:    else

18:    {Constraint Violated: Trigger Rollback}

19:     $ M_{curr} $.pop() {Remove the item that caused overflow}

20:    if  $ M_{curr} $ is empty then

21:        Error: Single item exceeds  $ C_{max} $.

22:    end if

23:    {Finalize the previous valid group}

24:    FinalAlloc,  $ -\leftarrow $ MINHEAPSOLVER $ (M_{curr}, R) $

25:     $ \mathbb{M}_{opt} $.append(FinalAlloc)

26:    {Start new group with the current item}

27:     $ M_{curr} \leftarrow [\mathcal{p}] $

28:    {Do not increment idx; retry item in next iteration}

29:    end if

30: end while

31: {Handle remaining items}

32: if  $ M_{curr} $ is not empty then

33:    FinalAlloc,  $ -\leftarrow $ MINHEAPSOLVER $ (M_{curr}, R) $

34:     $ \mathbb{M}_{opt} $.append(FinalAlloc)

35: end if

36: Return  $ \mathbb{M}_{opt} $

-  $ v_{fill} $ (The History Basis): Represents a compensatory strategy. It assigns more work to ranks that are currently “underloaded” (have a load deficit) based on previous allocations.

 $ v_{even} $ (The Geometry Basis): Represents a perfectly uniform partition based on data size  $ (1/R) $. This corresponds to the standard ZeRO-1 strategy.

The parameter  $ \alpha \in [0,1] $ controls this blend. If  $ \alpha = 1 $, the algorithm aggressively fills deficits (prioritizing compute balance). If  $ \alpha = 0 $, it ignores history (prioritizing communication uniformity).

#### Step-by-Step Execution:

1. Global Sorting (LPT Rule): We process buckets in descending order of their total cost  $ W $. This “Longest Processing Time” (LPT) rule is crucial because large rocks (heavy buckets) are harder to balance and should be placed when the “deficit voids” are most flexible.

2. Deficit Calculation: At step $t$, we calculate the current load vector $L$. The mean load $\mu$ represents the ideal average.

Algorithm 4 Subroutine: MinHeapSolver (LPT)

1: Input: Items I, Ranks R
2: Output: Allocation A, MaxLoad  $ L_{max} $
3: Sort I descending by Cost {Local LPT Sort}
4: PriorityQueue  $ PQ \leftarrow [(0, r) \text{ for } r \in (0..R-1)] $ {Min-Heap of (load, rank)}
5:  $ A \leftarrow [\text{[]} \text{ for } r \in (0..R-1]} $
6: for each item  $ (c, p, s) $ in I do
7:  $ \min_{load}, r_{best} \leftarrow heapq.heappop(PQ) $
8:  $ \mathcal{A}[r_{best}].append((p, s)) $
9:  $ \text{new\_load} \leftarrow \min_{load} + c $
10:  $ \text{heapq.heappush}(PQ, (new\_load, r_{best})) $
11: end for
12:  $ L_{max} \leftarrow \max_{(l, r) \in PQ}(l) $
13: Return A,  $ L_{max} $

The deficit vector  $ d = \max(0, \mu - L_r) $ identifies which ranks are lagging behind the ideal average.

3. Target Construction: We calculate a “fill proportion” vector  $ v_{fill} = d / \sum d $, which dictates how much of the current bucket should be given to each rank to help them catch up. The final target proportion is  $ v^* = (1 - \alpha)v_{even} + \alpha v_{fill} $.

4. Atomic Discretization: The target vector  $ v^{*} $ gives us a continuous “ideal” load. We iterate through the parameter list and place the cut point u strictly at parameter boundaries to minimize the distance to the target cumulative sum, thereby enforcing the Atomicity Constraint.

Algorithm 2: Micro-Group Scheduling with Greedy Rollback (TP) For TP, we must partition a stream of tensor updates into discrete  $ \underline{\text{Micro Groups}} $ (for fused communication) and assign them to  $ \underline{\text{Host Ranks}} $ (for computation). This is modeled as a Bin Packing Problem with an embedded Multiprocessor Scheduling Problem. Based on our implementation, we define a Two-Level Greedy Strategy detailed in Algorithm 3 and Algorithm 4.

##### Algorithmic Logic Explanation:

1. Global vs. Local Sorting: We perform a  $ \underline{\text{Global Sort}} $ (Line 5, Alg 3) of all parameters first. This ensures that we attempt to pack the largest, most difficult tensors into groups first, preventing "straggler tensors" from accumulating at the end. Inside the MinHeapSolver (Line 3, Alg 4), we perform a  $ \underline{\text{Local Sort}} $ as part of the standard Longest Processing Time (LPT) heuristic, which provides a reliable approximation for makespan minimization.

2. The Simulation & Rollback Mechanism: The core innovation is the feedback loop between the Bin Packing (Outer loop) and the Scheduling (Inner solver). Instead of estimating the cost of a group by simple summation ( $ \sum Cost/R $), we run the actual scheduling simulation (MinHeapSolver) at every step (Line 13, Alg 3). This calculates the exact makespan $L_{max}$ given the current items. If adding a new item causes $L_{max}$ to exceed $C_{max}$ (due to fragmentation or imbalance), we strictly enforce the limit by triggering a Rollback (Lines 18-26). The current group is finalized, and the overflow item becomes the seed for the next group.

3. Efficiency: Although simulating the solver at every step seems computationally intensive, the MinHeapSolver operates in  $ O(K \log R) $ for K items. Since the number of items per Micro Group (K) is small (typically < 50), this overhead is negligible during the offline planning phase.

### D.4. Discussion on the Choice of Training Framework

In the realm of large-scale distributed training, Megatron (Shoeybi et al., 2019) and PyTorch FSDP (Fully Sharded Data Parallel) (Zhao et al., 2023) represent the two dominant frameworks. In this work, we chose to implement and evaluate our strategies primarily within Megatron for two key reasons: (1) it remains the de facto standard for training massive-scale foundational models (e.g., GPT-3, Qwen) due to its highly optimized tensor parallelism and pipelining capabilities; and (2) its reliance on strict geometric partitioning provided the ideal testbed to demonstrate how our Static Partitioning respects ZeRO-1 Geometric Constraints to preserve coalesced communication overlapping, a feature structurally abandoned by other atomicity-preserving methods.


However, the principles of our proposed framework, particularly the Load-Balanced Asynchronous Compute (LB-ASC), are not limited to Megatron and can be generalized to FSDP. From a high-level system abstraction, the optimizer step in FSDP shares fundamental structural similarities with the Tensor Parallelism (TP) challenge we address in Section 4.

Specifically, both FSDP and TP fragment parameters across devices. To perform a matrix-based optimizer update (which requires strict atomicity), both paradigms necessitates an All-Gather operation to reconstruct the full parameter, followed by the computation, and a shard update. Therefore, our  $ \underline{\text{Micro-Group Scheduling}} $ and  $ \underline{\text{Asynchronous Compute}} $ pipeline are directly transferable to FSDP. By treating FSDP shards as logical units similar to TP splits, our load-balancing algorithm can similarly effectively neutralize stragglers and maximize throughput in an FSDP-based training stack.

It is crucial to note that adapting our TP LB-ASC strategy to FSDP requires distinct handling depending on the specific ZeRO stage employed.

- FSDP-ZeRO1 Scenario: In this configuration, gradients are typically not sharded (they are replicated across ranks within the sharding group). Since our TP LB-ASC primarily serves as a gradient reconstruction mechanism, the All-to-All communication depicted in Figure 2 can be skipped.

- FSDP-ZeRO2/3 Scenario: Here, gradients are sharded across devices. Consequently, the full execution flow of our TP LB-ASC (including the fused All-to-All reconstruction) is necessary within the optimizer step to assemble the required data.

Communication Overhead and Engineering Complexity in Hybrid Parallelism: Our choice is driven by the distinct communication characteristics of Tensor Parallelism (TP) versus Data Parallelism (DP). TP typically leverages high-bandwidth intra-node interconnects (e.g., NVLink); thus, while parameter-sharing is unavoidable, performing reconstruction communication within the TP group during the optimizer step is acceptable. In contrast, DP communication usually spans lower-bandwidth inter-node networks, making any synchronization within the DP group prohibitively expensive. (Notably, this bottleneck constitutes the primary drawback of the layerwise_optimizer baseline, which necessitates an expensive All-Reduce and an additional All-Gather operation over these slow links during the step.) A significant challenge arises when superimposing TP onto FSDP-ZeRO2/3: this hybrid setting necessitates a coupled 2D (DP+TP) communication mesh to reconstruct tensors fragmented across both dimensions. This not only forces expensive synchronization over the slower inter-node DP links but also introduces substantial engineering complexity to manage the hybrid topology. Megatron’s architecture avoids this by inherently decoupling DP and TP, enabling us to isolate synchronization strictly within the high-speed TP domain while keeping the DP dimension communication-free (via ZeRO-1).

### D.5. Discussion about Load-Balance Generalization with Non-linear Cost

While our framework mathematically supports arbitrary cost functions  $ \mathcal{W}(p) $ to handle the cubic complexity of matrix-based optimizers, in our practical implementation and experiments, we adopted the simplified linear metric  $ \mathcal{W}(p) = \text{numel}(p) $ primarily to enforce the Unified design philosophy of our framework. We justify this choice based on three key rationales:

- Optimizer-Agnostic Universality: A core contribution of this work is decoupling the system architecture from the specific optimization algorithm. By using numel as the universal cost metric, our partitioner remains strictly agnostic to the optimizer's internal complexity (whether  $ \mathcal{O}(N) $ or  $ \mathcal{O}(N^{3}) $), ensuring that the same infrastructure seamlessly supports Muon, Shampoo, SOAP, and future algorithms without modification.

- Shape-Cost Correlation: For standard Transformer architectures (e.g., Qwen), parameter tensors typically fall into grouped shapes where computational cost correlates strongly with parameter count, making numel an effective proxy.

- Implementation Robustness: This simplification avoids the engineering fragility of maintaining distinct cost models for every new optimizer, reducing system complexity while retaining high load-balancing efficiency as demonstrated in our experiments.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//baa692f7-397f-4055-b1fb-8fbae1e0b2ff/markdown_0/imgs/img_in_chart_box_839_1047_1081_1287.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2Ffcc9e5c01d1625209a5fd17f31ce73bbcd1f10744e70744f1abf632fc765e944" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 16. Cost Metric Ablation. Comparison of Muon step latency using Numel vs. exact FLOPs cost function. The difference is negligible ( $ \approx 10^{-4} $s).</div> </div>


To quantitatively validate the effectiveness of this simplification, we conducted a controlled experiment using the Qwen3-32B model with a parallelism configuration of DP=16 and TP=8.

We compared the execution makespan of the optimizer step when scheduling with the exact computational complexity  $ (\mathcal{W}(p) = \text{FLOPs}) $ versus the simplified parameter count  $ (\mathcal{W}(p) = \text{numel}(p)) $.

As illustrated in Figure 16, the performance difference is negligible: using FLOPs yields a latency of 0.0717s, while using Numel yields 0.0718s. The discrepancy is approximately  $ 10^{-4} $s. In the context of our broader results in Section C, where the performance gaps between different methods typically range from  $ 10^{-2} $s to  $ 10^{-1} $s, this minute deviation confirms that the shape-based cost metric (numel) serves as a highly accurate proxy for load balancing. It captures the dominant workload characteristics of Transformer blocks without introducing the engineering overhead of calculating exact FLOPs for every tensor.

### E. Extended Related Work

To situate our contributions, we classify existing distributed optimization strategies into three categories: (1) System-Level Compromises (e.g., Layer-wise Partitioning), which preserve mathematical exactness but sacrifice pipeline efficiency; (2) Algorithmic Approximations (e.g., Blocking/Shard-local), which sacrifice mathematical fidelity to fit system constraints; and (3) our proposed Canzona, which reconciles both without compromise.

### E.1. The Fundamental Conflict: Matrix-based Optimizers vs. Distributed Atomicity

Modern large-scale training relies on  $ \underline{\text{Geometric Sharding}} $ (e.g., ZeRO-1, Tensor Parallelism (§ B)) to distribute memory. Frameworks like Megatron flatten parameters into a contiguous param_and_grad_buffer and slice them uniformly (e.g., into 1/N shards) regardless of tensor boundaries.

- The Conflict: Matrix-based optimizers (e.g., Muon (Jordan et al.), Shampoo (Gupta et al., 2018), SOAP (Vyas et al., 2024), Conda (Wang et al., 2025), ROOT (He et al., 2025), PSGD (Li, 2017), Sophia (Liu et al., 2023), K-FAC (Martens & Grosse, 2015; Osawa et al., 2019), and (Xie et al., 2026)) are inherently non-separable. They require holistic access to the full weight matrix  $ W \in \mathbb{R}^{d_{in} \times d_{out}} $ to perform operations like SVD or Newton-Schulz iterations.

- The Gap: Standard geometric sharding violates this  $ \underline{\text{Atomicity Constraint}} $. A single weight matrix is often fragmented across multiple ranks, making local execution of these mathematical operations impossible without costly reconstruction.

### E.2. System-Level Attempts: Exactness at the Cost of Efficiency

To preserve the mathematical exactness of the optimizer, recent industrial implementations have adopted coarser-grained partitioning.

Layer-wise Partitioning (e.g., NVIDIA's layerwise. optimizer, Distributed Shampoo (Shi et al., 2023)). This approach assigns optimizer states at the granularity of whole layers to ensure atomicity. While mathematically correct, it introduces severe system-level bottlenecks driven by the Geometric Incompatibility (detailed in §D.2):

1. Structural Fallback to All-Reduce: Because the logical assignment conflicts with the geometric slicing of ZeRO primitives, the system cannot coalesce parameters into a single Reduce-Scatter kernel. It is structurally forced to fallback to All-Reduce operations (2 $ \times $ communication volume) and an additional Broadcast/All-Gather step during the optimizer update to synchronize the new parameters across ranks (as shown in Figure 4 and 6).

### E.3. Algorithmic Attempts: Efficiency at the Cost of Fidelity

To avoid the heavy communication of exact reconstruction, another line of research modifies the optimizer algorithm itself, introducing approximations.

Block-Diagonal Approximations (Small-Block Methods). Methods like Distributed Shampoo (Anil et al., 2020) and K-FAC (Osawa et al., 2019) approximate the full preconditioner with a block-diagonal matrix (e.g., approximating a  $ 4096 \times 4096 $ correlation with smaller blocks).

- Limitation: This ignores off-diagonal correlations. While effective for smaller models or specific architectures (e.g., CNNs), this “Small-Block” assumption may degrade convergence speed or solution quality for Large Language Models where dense correlations matter.

Shard-Local Orthogonalization (e.g., MuonBP). Recent proposals like MuonBP (Khaled et al., 2025) attempt to bypass global communication by performing orthogonalization strictly on the local share of the weight matrix.

- Limitation: This constitutes a  $ \underline{\text{Mathematical Approximation}} $. The "Local Newton-Schulz" update differs from the "Global Newton-Schulz" update. This creates a  $ \underline{\text{Directional Drift}} $ between the true gradient geometry and the applied update, which can lead to training instability or require frequent, expensive synchronization steps to correct.

Low-Rank and Subspace Approximations. To circumvent the prohibitive cost of full-rank matrix operations, a recent wave of optimizers proposes constraining the update trajectory to lower-dimensional manifolds to reduce communication and memory overheads. Dion (Ahn & Xu, 2025) introduces a distributed orthonormalization technique that replaces global Newton-Schultz iterations with decoupled momentum buffers and low-rank approximations, allowing states to evolve independently on shards without expensive synchronization. Similarly, methods utilizing dynamic subspace selection, such as (Gong et al., 2025), project second-order information onto predefined orthogonal bases of low-rank structures.

- Limitation: While these approaches drastically improve efficiency, they impose strong structural assumptions—effectively assuming weight updates lie strictly in a low-rank subspace. This constitutes a fundamental fidelity trade-off: unlike system-level attempts, which support the exact holistic update required by the original algorithm, these methods alter the optimization path, potentially degrading convergence quality in regimes where full-rank curvature information is critical.

Overall Limitation: Beyond the potential degradation in convergence fidelity and the need for further verification at scale, these algorithmic approximations fundamentally lack a Unified design philosophy. Instead of offering a general system solution, they often resort to ad-hoc, algorithm-specific modifications—such as tailoring strategies strictly for Muon (e.g., MuonBP)—which restricts their extensibility to other emerging or future matrix-based optimizers.

### E.4. Our Solution: Canzona (System-Level Exact, Efficient, and Unified Optimization)

Our framework, Canzona, distinguishes itself by simultaneously achieving  $ \underline{\text{Zero-Fidelity-Loss}} $, high system throughput, and broad universality. Unlike prior works that compromise on one or more of these axes, our framework delivers a comprehensive solution:

- System-Level Exactness (vs. Algorithmic Approximations): We strictly adhere to the original mathematical definition of the optimizer. By handling the atomicity constraint purely through memory layout and scheduling, rather than altering the update rule (e.g., via blocking or shard-local approximations), we guarantee Zero-Fidelity-Loss, ensuring convergence behaviors identical to single-device baselines.

- Straggler-Free Efficiency (vs. Layer-wise Partitioning): We address the system bottlenecks across both parallelism dimensions. For Data Parallelism, our  $ \alpha $-Balanced Static Partitioning preserves the computation balance during the optimizer update step. By successfully reconciling the Atomicity Constraint with ZeRO-1 Geometric Constraints, it allows us to fully inherit the efficient, coalesced communication overlapping of the standard ZeRO-1 pipeline and zero communication during optimizer step. Simultaneously, for Tensor Parallelism, our Asynchronous Micro-Group Scheduling eliminates the redundancy of synchronous execution. By batching fragmented updates and balancing computational loads, we effectively hide the expensive reconstruction overhead that limits existing layer-wise approaches.

- Unified and Agnostic Framework (vs. Specific Hacks): Crucially, our framework is designed as a Unified framework decoupled from specific optimizer logic. We treat tensor updates as generic computational tasks defined solely by cost metrics (e.g., numel). This makes our system Optimizer-Agnostic, allowing it to support not only Muon but also Shampoo, SOAP, and future matrix-based algorithms without requiring algorithm-specific "hacks" or re-engineering.
