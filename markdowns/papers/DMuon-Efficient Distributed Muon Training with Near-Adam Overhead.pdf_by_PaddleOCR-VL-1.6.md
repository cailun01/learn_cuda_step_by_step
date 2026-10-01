# DMuon: Efficient Distributed Muon Training with Near-Adam Overhead

X SQUARE ROBOT TEAM

Matrix-orthogonalization-based optimizers, exemplified by Muon, have demonstrated strong convergence behavior across a wide range of modern deep learning workloads. The matrix-aware updates offer a compelling alternative to conventional element-wise optimization, particularly as model architectures continue to grow in scale and heterogeneity. Yet contemporary distributed training infrastructure built around the assumption of element-wise optimizers is poorly matched to matrix-level optimizers such as Muon, whose updates couple entire weight matrices and require costly Newton-Schulz iterations. Vanilla Muon implementations incur more than  $ 2\times $ the cost of forward and backward passes. To close this gap, we present DMuon, an open-source distributed Muon implementation that integrates into existing training pipelines as a drop-in module, with no framework-level modifications. Across both embodied foundation model and large language model (LLM) training workloads, DMuon achieves a  $ 1.48 \times -3.01\times $ speedup in end-to-end step time and a  $ 6.85 \times -163.00\times $ speedup in optimizer-step time, bringing per-step latency to near-AdamW levels and enabling efficient scaling in our model training.

Date: June 26, 2026

Code: https://github.com/X-Square-Robot/dmuon

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//60ca1cb8-5f23-4528-a126-46a8486b6136/markdown_0/imgs/img_in_image_box_974_624_1052_681.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A57Z%2F-1%2F%2Fe844d38e599cce8b143f1886757bc692ff13851a1241fa5827d3b27a17403c8f" alt="Image" width="6%" /></div>


## 1 Introduction

Large-model training has begun to move beyond the element-wise optimization paradigm that has dominated since AdamW (16). Matrix-aware optimizers, most prominently Muon (11), apply a Newton–Schultz iteration to the momentum-aggregated gradient of each weight matrix, producing updates whose singular values are driven toward a near-uniform spectrum. Recent works suggest that this update geometry translates into meaningful practical benefits, Moonlight (15) reports approximately 2× higher compute efficiency than AdamW under compute-optimal pretraining, and Kimi-K2, DeepSeek-V4 (17, 7) have adopted Muon in production-scale training, providing further evidence that matrix-aware optimization is viable at frontier-model scale. The algorithmic promise of matrix-aware optimizers is therefore increasingly well established. Their deployment cost, however, remains a significant practical obstacle.

Modern distributed training stacks execute the optimizer step on shards of each parameter, one shard per rank. The implicit contract is that the optimizer's update rule is element-wise: AdamW's updates apply to a shard with no knowledge of any other shard. Muon breaks this contract. Its core computation, the Newton–Schulz iteration, operates on the full weight matrix rather than individual shards. Before a Muon update can be computed, the matrix must therefore be reconstructed, introducing communication that is absent from conventional element-wise optimizers. This additional communication is not a minor overhead. It appears at every optimizer step, for every matrix parameter, and scales with model size and distributed width. In practice, the cost of distributed Muon can rival or even exceed the combined wall-clock time of the forward and backward passes.

The extra per-step cost erodes Muon's FLOP-level advantage and weakens the wall-clock incentive to deploy it at scale. The penalty is particularly pronounced for embodied-model training. Compared to contemporary LLM and VLM pretraining (18, 23, 24, 3), whose forward–backward passes typically involve substantially more computation per optimizer step, VLA training (4, 10, 12, 33, 32, 31) typically uses much shorter temporal contexts. As a result, the forward–backward phase occupies a much smaller fraction of the step time, making optimizer overhead significantly harder to amortize.

Therefore, we present DMuon, a distributed Muon that closes the per-step performance gap to AdamW. Concretely, this work makes the following contributions:

import dmuon
dmuon.dedicate_params(model, mesh)
opt = dmuon.Muon(model)

<div style="text-align: center;"><div style="text-align: center;">(a) Programming interface</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//60ca1cb8-5f23-4528-a126-46a8486b6136/markdown_1/imgs/img_in_chart_box_173_279_585_581.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A58Z%2F-1%2F%2F3a39524aced106cdff46ec389298b136577426f5ce6f79ad2173c63fa41c6fbb" alt="Image" width="33%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Negligible per-step overhead</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//60ca1cb8-5f23-4528-a126-46a8486b6136/markdown_1/imgs/img_in_chart_box_636_282_1081_584.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A59Z%2F-1%2F%2Ff1b8028205ffc6a38f39c1cddc3896c56a0547ef591f5b350eb787b0e5a95eef" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) Faster wall-clock convergence</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1 (a) Three lines of code replace AdamW with DMuon, at a (b) negligible per-step overhead, yielding (c) faster wall-clock convergence. The  $ 3.1\times $ speedup is averaged across the four models in Section 5.1, and the loss curves are captured from our real training run of WALL-OSS-0.5.</div> </div>


Fine-grained communication optimization. We develop an owner-centric strategy that minimizes the communication overhead of distributed Muon execution while preserving exact optimizer semantics.

- Shape-adaptive execution stack. We develop a high-performance execution engine that combines batched Gram Newton–Schulz execution, symmetry-aware kernels, and DSL-driven autotuning, enabling efficient orthogonalization across heterogeneous matrix workloads.

• Computation-aware load balancing. We formulate owner assignment as a measured-cost optimization problem, leveraging runtime profiling to balance work across owners under batching, kernel-selection, and autotuning effects.

- Drop-in distributed module. We provide DMuon as a drop-in module that remains orthogonal to the host training framework and parallelism strategy. Existing training pipelines can benefit from distributed Muon with minimal integration effort while preserving exact optimizer semantics.

• Production-scale validation. We validate DMuon on both robotics and language-model training workloads, including the production training of WALL-OSS-0.5 and WALL-WM, demonstrating near-AdamW optimizer overhead while retaining Muon's convergence benefits.

In sum, as shown in Figure 1, DMuon enables Muon's convergence benefits to translate into practical training speedups. The following sections describe how DMuon combines communication, scheduling, and kernel optimizations to achieve these gains.

## 2 Background and Motivation

This section establishes the three pieces of context needed to motivate DMuon's design: the Muon optimizer and its Newton-Schulz iteration ( $ §2.1 $), the sharded-training abstractions DMuon operates under ( $ §2.2 $), and the structural mismatch between the two ( $ §2.3 $) that drives the system cost we set out to eliminate.

### 2.1 Muon and the Newton-Schulz Iteration

Muon (11) is a matrix-aware optimizer designed for two-dimensional parameters such as the weight matrices of linear and attention projections. For a weight matrix  $ W \in \mathbb{R}^{m \times n} $ with momentum-smoothed gradient  $ M_t $, the core update rule is

 $$ \begin{array}{r}{W_{t+1}=W_{t}-\eta\cdot\mathrm{N S}_{k}(M_{t}),}\end{array} $$ 

where  $ \mathrm{NS}_k(\cdot) $ denotes  $ k $ steps of a Newton–Schulz iteration that approximates the matrix sign function, equivalently the orthogonal factor  $ UV^\top $ of the SVD  $ M_t = U\Sigma V^\top $. Each Newton–Schulz step has the form

 $$ X_{i+1}=a X_{i}+b\;X_{i}X_{i}^{\top}X_{i}+c\;(X_{i}X_{i}^{\top})^{2}X_{i}, $$ 

where the coefficients $(a,b,c)$ are chosen to drive the singular values of $X_{i}$ toward unity. In practice, $k=5$ iterations are typically sufficient, and the computation is performed in reduced precision since only the singular subspace, rather than the singular values themselves, must be preserved.

The practical cost of Muon is dominated by the Newton–Schulz iteration. A single optimizer step requires multiple Newton–Schulz updates, each consisting primarily of large matrix multiplications. Consequently, the cost of orthogonalization grows rapidly with matrix dimensions and can become a substantial component of the overall training step.

As model sizes continue to increase, efficiently executing the Newton–Schulz iteration becomes critical for practical deployment. The remainder of this paper focuses on reducing the systems overhead associated with this computation.

### 2.2 Sharded Training Abstractions

Distributed training systems partition weight matrices in different ways. The location of shard boundaries determines how a matrix is stored, communicated, and reconstructed during training. We briefly review the three sharding schemes most relevant to matrix-aware optimization: ZeRO-style sharding, FSDP-style sharding, and tensor parallelism.

ZeRO-style: flatten then hard. ZeRO (19) (as realized by DeepSpeed (20)) first flattens a group of parameters into a single contiguous buffer and then partitions that buffer across data-parallel ranks. Hard boundaries are defined by storage layout rather than tensor structure, so a single matrix may span multiple ranks and share a hard with unrelated parameters.

FSDP: per-tensor sharding. FSDP2 (35) represents each parameter as a DTensor sharded along its leading dimension. Unlike ZeRO-style sharding, partition boundaries align with tensor structure, making reconstruction and communication local to an individual parameter. HSDP extends the same abstraction to a two-dimensional  $ D_{shard} \times D_{replica} $ mesh to reduce communication distance in multi-node deployments.

Tensor parallelism: shard along a semantic axis. Tensor parallelism (TP) (22) partitions weight matrices along model-semantic dimensions such as attention heads or MLP hidden channels. These partitions persist throughout execution and therefore become part of the model definition itself rather than merely a storage strategy.

### 2.3 Problems and Opportunities

Granularity mismatch. Given the sharding schemes in §2.2, the conflict with Muon is immediate: training systems expose matrix parameters in pieces, while Muon must run Newton–Schulz on a full reduced matrix gradient. As illustrated in Figure 2, for a matrix parameter  $ W \in \mathbb{R}^{m \times n} $, Muon requires  $ M = \frac{1}{D} \sum_{r=1}^{D} g_r $ before applying Eq. 2. Currently, a distributed system must therefore materialize the full matrix somewhere before running the Newton–Schulz iteration.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//82ac1c5e-d48b-4c86-86e2-1c39aec62f52/markdown_0/imgs/img_in_image_box_354_198_806_305.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A56Z%2F-1%2F%2F71ad6c5747e37167e920a4c0506520b3b4524f3803587aeebbea3268af104d6e" alt="Image" width="36%" /></div>


gradient  $ M $, sharded row-wise single owner rank

Each Newton–Schulz(NS) step's  $ XX^{\top} $ couples all rows of X, no row-wise decomposition exists without inter-rank communication.

<div style="text-align: center;"><div style="text-align: center;">Figure 2 The granularity mismatch. Sharded training partitions each weight matrix and its gradient across ranks, but the Newton-Schulz iteration (Eq. 2) requires the full matrix on a single device to compute  $ XX^{\top} $.</div> </div>


A straightforward way to satisfy this full-matrix requirement is gather-then-compute. Each rank materializes the full reduced matrix gradient, runs the Newton–Schulz iteration locally, and then keeps the portion of the resulting update corresponding to its local parameter  $ S^{'s} $. This strategy is simple and preserves Muon's update rule, but it exposes the two costs that an efficient distributed system must address: matrix materialization and redundant orthogonalization.

Matrix materialization. At every optimizer step, the full reduced matrix must be reconstructed from its distributed representation. This introduces optimizer-specific collective communication whose volume scales with matrix size and distributed width. The cost is especially pronounced because Muon operates at the level of individual matrices: each matrix must be made available as a coherent object before the Newton–Schulz iteration can begin.

Replicated orthogonalization. Once every rank has materialized the same matrix, the Newton–Schulz iteration is executed identically on all ranks. Aggregated optimizer compute is therefore multiplied by the number of ranks that redundantly run the same orthogonalization, even though each matrix only needs to be orthogonalized once. Since this iteration is already Muon's primary computational bottleneck, such redundant execution can cause the optimizer step to rival or exceed the combined cost of the forward and backward passes at scale.

Intuitively, the replication problem can be alleviated through owner-like execution, where each matrix is assigned to a designated owner. Yet removing redundant computation alone is not enough: communication and execution overheads quickly become the new bottlenecks. DMuon addresses these through a multi-level co-designed architecture, forming an integrated solution for efficient distributed Muon training ( $ §3 $).

## 3 System Design

Our goal is to make Muon practical in sharded distributed training while preserving its exact update rule, and simultaneously reduce its per-step overhead to a near-AdamW level. We address this challenge by employing system-level design rather than isolated optimizations: DMuon orchestrates runtime, scheduling, and kernel-level techniques to mitigate the granularity mismatch identified in §2.3. In this section, we present the overall system design of DMuon.

### 3.1 Design Overview

Figure 3 contrasts the gather-then-compute baseline with DMuon's owner-style execution. In the baseline, each rank materializes the full gradient of every matrix parameter and runs the same Newton–Schulz iteration locally, so optimizer compute is replicated across the data-parallel group. DMuon instead assigns each matrix parameter to a single owner rank. The owner maintains the authoritative optimizer state for that matrix and computes its Muon update once, while non-owner ranks materialize the parameter only when it is needed by forward or backward computation.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//82ac1c5e-d48b-4c86-86e2-1c39aec62f52/markdown_1/imgs/img_in_image_box_198_182_1028_632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A58Z%2F-1%2F%2Fbf209996ac674f0a9612c3f62c9defb3286cf7175a141bb4b615952d6dbce244" alt="Image" width="67%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3 DMuon assigns one owner rank per matrix parameter. Bottom-left, FSDP sharding: every rank all-gathers the full gradient G of every matrix and runs the same Muon step locally, redundant compute scales with the data-parallel width. Bottom-right, Load balance assignment: each matrix is assigned to a single owner, only the owner runs the Muon step, other ranks idle on that matrix.</div> </div>


This change removes redundancy, but it also turns distributed Muon into an owner-side execution problem: gradients must be routed to owners, updated parameters must be made visible to non-owners, owner workloads must be balanced, and the remaining Newton–Schulz computation must run efficiently. DMuon addresses these requirements through a coordinated system design rather than a single kernel or communication primitive.

At a high level, one DMuon training step proceeds in four phases:

1. Parameter materialization. Before a layer executes, the matrix parameters required by that layer are materialized from their owners into packed buffers consumed by the forward computation. This makes owner-held parameters appear to the model as ordinary local tensors during execution.

2. Gradient routing. During backward, gradients are accumulated into the same packed buffers and then reduced to the corresponding owners. The reduction produces the same averaged full-matrix gradient that a synchronous Muon reference would use, but materializes it only at the owner.

3. Owner-side Muon update. Each owner runs the Muon update for its assigned matrices and applies the result to its local authoritative copy. And non-matrix parameters continue to follow the optimizer path provided by the host training stack.

4. Asynchronous publication. After the owner updates its parameters, the new values are published back to the ranks that will need them in the next step. This publication is scheduled asynchronously so that its cost can be overlapped with useful work whenever possible.

The remainder of this section expands these pieces. We first describe the owner runtime and communication flow ( $ §3.2 $), then the efficient owner-side Muon execution path ( $ §3.3 $), the measurement-based owner assignment ( $ §3.4 $), and finally the full step-level pipeline ( $ §3.5 $).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//82ac1c5e-d48b-4c86-86e2-1c39aec62f52/markdown_2/imgs/img_in_image_box_147_149_984_628.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A42%3A59Z%2F-1%2F%2F86974bd143820dfbbbc132a2e2027fd5697684a885835e7ef24f19bceb5ad98d" alt="Image" width="68%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4 Balanced shard layout on a  $ 4 \times 8 $ example mesh (node  $ \times $ GPU). A closed-form XOR rule assigns each GPU one weight shard, columns are inter-node communication groups, rows intra-node groups (colors = blocks of eight consecutive IDs). The rule balances ownership across both dimensions while preserving locality.</div> </div>


### 3.2 Owner Centric Communication Optimization

Under the owner-style execution, each matrix update is computed once by an owner rank, and the updated parameter must be made available to the ranks that execute subsequent forward and backward computation. This removes replicated Newton–Schulz computation, but also gives owner communication a distinct asymmetric structure. In the forward pass, updated parameters are published from one owner to many consumers. In the backward pass, gradients from many ranks are reduced back to the owner. This asymmetry creates an optimization opportunity beyond simply replacing one collective with another.

We exploit this opportunity with a communication runtime tailored to the owner-style access pattern. Rather than treating parameter publication and gradient routing as uniform all-rank collectives, the runtime organizes them around the hierarchy of the training mesh and schedules them to expose overlap with computation. The remainder of this section shows how this communication structure is mapped onto the training mesh and pipelined across the forward and backward passes to reduce effective communication overhead.

#### 3.2.1 Fine-Grained Weight Layout

We reorganize both owner-to-all broadcasts and all-to-owner reductions into a two-stage hierarchy comprising intra-node and inter-node communication. The communication schedule is effective only when concurrent collectives avoid repeatedly contending for the same communication group. We therefore use a fine-grained owner-slot layout that disperses nearby matrix communication units across GPU columns while rotating their owner nodes across consecutive groups.

For a  $ 4 \times 8 $ deployment with four nodes and eight GPUs per node, let w denote the logical index of a matrix in the communication schedule. We map it to an owner slot by

 $$ \mathrm{g p u}(w)=w\bmod8,\qquad\mathrm{n o d e}(w)=(w\bmod4)\oplus\left(\left\lfloor\frac{w}{8}\right\rfloor\bmod4\right), $$ 

where  $ \oplus $ denotes bitwise XOR. The GPU assignment distributes consecutive matrices across the eight inter-node

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_0/imgs/img_in_image_box_157_165_1068_334.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2F0231ff9ce3b0d24ff204556b118a378d8ca5f43242eb06f49a567bf878e5b109" alt="Image" width="74%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_0/imgs/img_in_image_box_157_353_1069_574.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A12Z%2F-1%2F%2Fe53b04bf9ea03c7cf4164d310e709423c70f84dad95e9c89a8f3435c0a16e98f" alt="Image" width="74%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5 Forward and Backward pass(a) In the forward pass, IB groups 0–8 perform inter-group broadcasts concurrently. Since these broadcasts are assigned to different groups, they do not interfere with each other. The gathering of the next weight shard is then triggered selectively, rather than by all groups simultaneously, to limit peak memory occupancy. (b) In the backward pass, intra-group reduce operations may introduce communication interference. Therefore, we schedule the next broadcast before the reduce operation to avoid communication traffic contention. With the fine-grained weight layout, inter-group communication can be effectively overlapped.</div> </div>


columns, while the XOR term rotates the owner node across groups of eight matrices. As a result, a lookahead window of matrix publications is spread over different inter-node communication groups instead of being concentrated on a single column. This layout reduces collective-level contention and enables the forward and backward pipelines described next. Figure 4 illustrates the mapping on a  $ 4 \times 8 $ mesh.

#### 3.2.2 Forward Overlap

Figure 5(a) shows the forward pass detail. Forward computation consumes parameters in layer order, but parameter publication does not need to wait until the layer is reached. DMuon exploits this gap by decoupling the two stages of publication. The inter-node stage, which moves an owner-held weight to the corresponding GPU on each node, is issued ahead of use over a lookahead window of layers. With the fine-grained layout above, consecutive weights in this window are placed on different inter-node columns, so their cross-node broadcasts can progress concurrently with reduced collective-level contention.

The intra-node stage is delayed until the weight is close to consumption. Once the inter-node copy of layer l has arrived on each node, the runtime broadcasts it locally across the node shortly before layer l executes. This creates a forward pipeline: while layer l is computing, the runtime can materialize layer  $ l + 1 $ within each node and simultaneously launch inter-node publication for a later lookahead layer. The two communication stages use different parts of the training mesh, allowing them to overlap with each other and with forward compute.

Importantly, this overlap does not require abandoning the transient materialization lifecycle that keeps peak memory low in sharded training. Parameters are materialized before the corresponding layer consumes them and released once the layer finishes. As a result, the forward pipeline overlaps owner publication with compute while retaining the peak-memory benefits of FSDP-style parameter materialization, rather than requiring all owner-held weights to be resident on every rank simultaneously.

#### 3.2.3 Backward Overlap

Figure 5(b) shows the backward pass detail. The backward execution contains two communication tasks around each layer. Before a layer's backward computation can run, its parameters must be materialized from their owners. After the computation finishes, the resulting weight gradients must be routed back to the owners. These two tasks are ordered for the same layer, but they are independent across adjacent layers in the backward order. In particular, materializing the parameters for the next layer to be executed does not depend on completing the gradient reduction of the current layer.

DMuon exploits this independence by reordering backward communication into a pipelined schedule. For each layer, the logical stages are

 $$ \mathrm{b c a s t}_{\mathrm{i n t e r}}\;\rightarrow\;\mathrm{b c a s t}_{\mathrm{i n t r a}}\;\rightarrow\;\mathrm{c o m p u t e}\;\rightarrow\;\mathrm{r e d u c e}_{\mathrm{i n t r a}}\;\rightarrow\;\mathrm{r e d u c e}_{\mathrm{i n t e r}}. $$ 

The broadcast stages materialize the layer's parameters before backward compute, while the reduce stages deliver the resulting gradients to the owner. Across consecutive layers, these stages are overlapped: while the gradient of layer l is being reduced, the parameters of the next layer in the backward order can already be broadcast. This preserves all data dependencies, but avoids serializing parameter materialization and gradient routing across the entire backward pass.

The schedule also respects communication contention. Intra-node broadcasts and reductions share the same local fabric, so DMuon orders them to avoid interference. Inter-node communication, however, is spread across the column groups induced by the fine-grained weight layout, allowing broadcasts and reductions from different layers to make progress concurrently. The resulting pipeline keeps communication active on both sides of the backward computation while delivering gradients to owners before the next Muon update.

### 3.3 Efficient Gram Newton–Schulz Iteration

The owner-only strategy eliminates redundant Newton–Schulz (NS) computation across ranks, but the owner-side orthogonalization remains the dominant optimizer cost. To reduce it, DMuon adopts the Gram Newton–Schulz formulation of Zhang et al. (34), which carries the iteration entirely in Gram space. Write the NS step as  $ X_{i+1} = P_i X_i $, with  $ P_i := aI + bG_i + cG_i^2 $ a polynomial in the Gram matrix  $ G_i := X_i X_i^\top \in \mathbb{R}^{m \times m} $. Since  $ G_i $ is symmetric, so is  $ P_i $, and the Gram matrix admits the closed recurrence

 $$ G_{i+1}=P_{i}G_{i}P_{i}. $$ 

The iteration thus stays in the  $ m \times m $ Gram space rather than the original  $ m \times n $ space, reducing the dominant cost from  $ O(m^2n) $ to  $ O(m^3) $ whenever m < n.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_1/imgs/img_in_image_box_156_1088_293_1231.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A16Z%2F-1%2F%2Fac78a930d7f5a64357afb84ddec838ae3cba9243f9af17af6569e7e3c7a71cee" alt="Image" width="11%" /></div>


<div style="text-align: center;"><div style="text-align: center;">1 Muon workloads</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_1/imgs/img_in_image_box_309_1087_494_1228.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A17Z%2F-1%2F%2F5fb86113ebefe1cc3e443122b7ca821141ed70d599265ce39597f6c23d7a9f0e" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">2 Expand search space</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_1/imgs/img_in_image_box_498_1087_686_1228.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A17Z%2F-1%2F%2F34bfea6d5d23060beab515624e47337ab2533467c00f606072d101e48814b23d" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">3 JIT specialize</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_1/imgs/img_in_image_box_693_1086_879_1231.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A17Z%2F-1%2F%2Fa77395a4e1efd54c8afc421fe944343063d61dd61879db9696c46c0012c92ada" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">4 Profile & rank</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_1/imgs/img_in_image_box_882_1082_1077_1229.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A18Z%2F-1%2F%2F98709a945ff6e37ed704844d39e6846f303d9f338ff28ffaec338a851e342fec" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">5 Cache selected kernel</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6 Autotuning workflow for DMuon's Gram NS kernels. Given a Muon workload, the runtime expands a search space over tile shapes, block sizes, and software-pipeline configurations. Tile-level DSLs generate specialized kernel variants, which are benchmarked on the target hardware. The highest-throughput configuration is selected and stored in a persistent kernel cache. Subsequent invocations with matching workload characteristics bypass the search entirely and dispatch the cached kernel directly.</div> </div>


However, reducing arithmetic complexity alone does not guarantee efficient execution in practice. Large matrices typically saturate the GPU and achieve high tensor-core utilization, whereas many smaller matrices expose insufficient parallel work to occupy all streaming multiprocessors. This occupancy imbalance can be mitigated by a key property of the optimizer workload, unlike the forward and backward passes, whose computation is constrained by inter-layer dependencies, the Newton-Schulz iterations of different weight matrices are entirely independent once gradients have been reduced to their owners. DMuon exploits this independence through batched execution (Fig. 7): matrices that already saturate the device follow the standard execution path, while matrices below an occupancy threshold are grouped by shape and advanced through the Gram NS recurrence together as a single batched iteration. This increases available parallelism, improves device utilization, and amortizes kernel dispatch overhead across multiple matrices.

Beyond occupancy recovery through batching, the Gram-space formulation exposes a second optimization opportunity through symmetry. The Gram matrix  $ G = XX^{\top} $ is symmetric by construction, so computing all  $ m^2 $ entries with a general GEMM performs substantial redundant arithmetic. We therefore employ a SYRK-style execution path that computes only the lower triangular portion of  $ G $ in the mainloop and reconstructs the upper triangle in the epilogue. This preserves the dense output required by subsequent Gram NS steps while nearly halving the arithmetic work of the dominant Gram update. The symmetry-aware implementation is shared by both the batched and non-batched execution paths. Furthermore, the elementwise operations immediately following the Gram update are fused into the same epilogue, allowing intermediate values to be consumed before they are written back and reloaded from global memory. This eliminates an additional kernel invocation and avoids a separate memory round-trip for the elementwise stage.

Orthogonal to the occupancy and symmetry optimizations above, execution efficiency remains highly shape dependent. Transformer training repeatedly invokes only a small set of matrix shapes, but the performance-optimal kernel schedule varies considerably across them. Differences in problem size and aspect ratio can substantially change the best tile shape, software pipeline depth, and warp-level schedule, making a single static configuration suboptimal in practice. To accommodate this shape diversity, DMuon treats kernel scheduling as a shape-specific optimization problem (Fig. 6). We implement both the batched and non-batched Gram NS execution paths using tile-level DSLs, including TileLang $ ^{(29)} $ and CUTE DSL, which allow a large family of schedule variants to be generated from a common kernel template. The autotuner explores a search space spanning tile shapes, software pipeline depths, warp-level scheduling strategies, and memory layouts, and evaluates candidate schedules directly on the target hardware. When a matrix shape is encountered for the first time, DMuon benchmarks the candidate schedules and selects the empirically fastest configuration. The resulting schedule is recorded in a persistent kernel cache keyed by problem shape and execution mode, subsequent invocations of the same shape bypass the search entirely and dispatch the cached configuration directly. This amortization strategy is particularly effective for optimizer workloads, where the same parameter shapes recur throughout training, allowing tuning cost to be paid once while retaining shape-specialized performance for the later steps.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1e00e2c6-88fd-4614-be8e-0ad18d7cad50/markdown_2/imgs/img_in_chart_box_217_1050_1007_1261.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A19Z%2F-1%2F%2Fad6f512dde54d076609f32d6ce20557d2d0d335915cc59b5f2a19fb930d67b12" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7 Per-matrix time of the autotuned batched symmetric kernel, normalized to single-matrix execution (batch = 1), across the Gram-input shapes of our workload. The amortization grows as matrices shrink: small, near-square weights (right, e.g.,  $ 1024 \times 1024 $) underfill the device on their own and run up to 3× faster per matrix at batch 16, whereas large rectangular weights (left, e.g.,  $ 2048 \times 22016 $) already saturate the GPU and gain little.</div> </div>


### 3.4 Computation-Aware Load Balance

Under our parallel strategy, parameters are distributed across owner ranks at matrix granularity. Because Muon update cost varies substantially with matrix shape, the heterogeneous collection of weight matrices within a model leads to uneven workloads across owners. Without careful assignment, some owners become stragglers while others remain underutilized, causing the optimizer step time to be determined by the slowest rank. A naive round-robin assignment ignores the substantial variation in execution cost across matrix shapes. A more sophisticated approach is Longest-Processing-Time (LPT), which balances workload according to an analytical cost model. However, batching and autotuning introduce a much richer execution space: the runtime of a Muon update depends not only on matrix shape, but also on the selected batch size and kernel schedule. As a result, execution cost can no longer be accurately characterized by a simple analytical proxy.

Instead of relying on an approximate analytical model, owner assignment is driven by a measured execution-cost model. Parameters are first grouped by shape. Let $S$ denote the set of distinct matrix shapes and $n_s$ the number of parameters of shape $s \in S$. Since model parameter shapes remain fixed throughout training, the profiling process only needs to be performed once during initialization. For each shape $s$, we evaluate a candidate set of batch sizes $B_s$ and benchmark the owner-local Muon update under each configuration. The benchmark includes the complete execution path selected by the runtime, including batching behavior, kernel implementation, and autotuned schedules. Let $c_{s,b}$ denote the measured execution time of processing one batch of shape $s$ using batch size $b$. Unlike analytical estimates based on parameter count or FLOPs, $c_{s,b}$ directly reflects the actual execution characteristics of the target hardware.

Given the measured execution-cost model, owner assignment can be formulated as a mixed-integer linear program (MILP) that minimizes the predicted makespan across owner ranks. Let $R$ denote the set of owner ranks. For each shape $s$, batch size $b \in B_s$, and owner $r \in R$, the integer variable $x_{s,b,r}$ denotes the number of batches of that configuration assigned to owner $r$. Using the measured execution costs $c_{s,b}$, the resulting optimization problem is written as follows:

 $$ \begin{aligned}\min\quad&\max_{r\in R}\sum_{s,b}c_{s,b}x_{s,b,r}\\ s.t.\quad&\sum_{r,b}b x_{s,b,r}=n_{s},\quad&\forall s,\\&x_{s,b,r}\in\mathbb{Z}_{\geq0}.\end{aligned} $$ 

Minimizing the predicted makespan directly targets the optimizer-step critical path. The equality constraint guarantees that all matrices of a given shape are assigned exactly once. The resulting MILP is solved once during initialization using SciPy's (27) open-source MILP solver. Since model parameter shapes remain fixed throughout training, the optimization is performed only once and the resulting assignment is reused for all subsequent optimizer steps. In practice, the one-time solve cost is negligible compared to the duration of training.

However, the MILP solve time grows with the size of the search space, which the number of distinct shapes times the number of candidate owners. To bound the initialization overhead, we impose a threshold  $ S_{thr} $ on the search-space size: when the number of decision variables exceeds  $ S_{thr} $, we fall back to a greedy search assignment instead of solving the MILP exactly. This preserves the near-optimal balance of the MILP solver in the common regime while guaranteeing a bounded, predictable initialization cost at large scale.

### 3.5 The DMuon Training Step

Algorithm 1 summarizes one logical DMuon training step on a device mesh of size  $ G \times R $. A one-time setup (lines 1–2) assigns matrix parameters to owners and allocates owner-side parameter and optimizer state. Each training step then proceeds through four phases: forward parameter materialization, backward gradient routing, owner-side Muon update, and asynchronous publication. Notation:  $ \ell $ indexes hook-boundary modules, typically transformer blocks  $ (s_p^*, r_p^*) $ denotes the owner slot of parameter  $ W^{(p)} $,  $ M^{(p)} $ is the owner-side Muon momentum, and  $ S_{bc} $ and  $ S_{rd} $ denote the communication streams described in §3.2.

Algorithm 1 One DMuon training step on a device mesh of size  $ G \times R $.

Setup (once)
1:  $ (s_p^*, r_p^*) \leftarrow $ OwnerAssign( $ \{W^{(p)}\} $)  $ \triangleright $ §3.4
2: Allocate  $ W^{(p)} $ and  $ M^{(p)} $ only on owner  $ (s_p^*, r_p^*) $

Forward
3: for  $ \ell = 1, \ldots, L $ do
4:      $ S_{bc} : wait e_{pub}^{\ell} $; materialize  $ \{W^{(p)}\}_{p \in \ell} \rightarrow packed_{\ell} $
5:     forward( $ \ell $)
6: end for

Backward
7: for  $ \ell = L, \ldots, 1 $ do
8:      $ S_{bc} : materialize \{W^{(p)}\}_{p \in \ell} \rightarrow packed_{\ell} $
9:     backward( $ \ell $)  $ \rightarrow $ packed_{ $ \ell $}.grad $
10:     $ S_{rd} : reduce(Avg, dst = (s_p^*, r_p^*)) $ over  $ G \times R $
11: end for

Optimizer (owner-only)
12: for all owned  $ W^{(p)} $ do
13:      $ O^{(p)} \leftarrow \text{GramNS}_k(M^{(p)}) $  $ \triangleright $ §3.3
14:      $ W^{(p)} \leftarrow W^{(p)} - \eta O^{(p)} $
15: end for
16: non-matrix params: sharded AdamW through the host stack

Publish (async)
17: for  $ \ell = 1, \ldots, L $ do
18:      $ S_{bc} : publish \{W^{(p)}\}_{p \in \ell} $ from owners; record  $ e_{pub}^{\ell} $
19: end for

Algorithm 1 is written at the logical level, the communication operations in lines 4, 8, 10, and 18 are implemented by the hierarchical and pipelined schedule of §3.2. The important semantic property is that each owner receives the same averaged full-matrix gradient  $ \tilde{g}^{(p)} $ that a synchronous Muon reference would use, applies the same momentum and Newton–Schulz update, and then publishes the updated parameter for subsequent computation. Non-owner ranks materialize matrix parameters only as temporary execution buffers and do not hold authoritative optimizer state for them.

Forward and backward parameter materialization are issued ahead of use and pipelined with neighboring-layer computation. Gradient reductions are routed to owners while the backward pass continues over earlier layers. Parameter publication is decoupled across steps: after the owner update, updated weights are published asynchronously, and the next step waits only at the pre-forward hook of the layer that consumes the corresponding parameter. This organization preserves exact Muon semantics while reducing the effective optimizer overhead seen on the training critical path.

## 4 Implementation

DMuon is implemented in approximately 10K lines of Python code with custom kernel sources, packaged as a standalone Python module whose user-facing surface is three calls (dedicate_params, Muon, and the state-dict accessors) and which preserves the standard PyTorch optimizer protocol, and composes with a stock FSDP2 program with no source-level disruption.

Tensor-parallel composition. Tensor parallelism shards individual weight matrices across a TP group, so a matrix assigned to a single DP owner slot is itself distributed over several ranks. DMuon accommodates this by nesting a second level of ownership within the first: after the cost-aware DP partition ( $ \S3.4 $) assigns each matrix to a DP owner slot, a second pass over the matrices in that slot designates one rank of the TP group as the TP owner responsible for orthogonalizing it. TP-sharded parameters are identified at dedicate_params time by inspecting each parameter's DTensor placements: any Shard placement on a mesh dimension outside the DP mesh marks the parameter as TP-sharded. We re-read this placement metadata at hook registration rather than caching it, so that future changes to PyTorch's DTensor internals do not break DMuon. The backward

reduction delivers gradients that remain TP-sharded, one slice per rank of the owner's TP group, these slices are gathered at the TP owner, which assembles the full gradient, runs the same Gram-space Newton–Schulz as in the non-TP case ( $ \S $3.3), re-partitions the orthogonalized matrix, and scatters each peer its update slice. From this point the step is indistinguishable from the non-TP case: each rank applies its slice locally, and the asynchronous publish broadcasts slices across the DP group as before. TP handling is thus confined entirely to the optimizer step, the forward broadcast, backward reduction, and asynchronous publish all operate on the per-layer slices the host stack already maintains, and neither the TP nor the DP code path is modified. Users compose TP, DMuon, and data-parallel sharding in the same order they would with AdamW.

Non-owner placeholder. On non-owner ranks, the original parameters are replaced with a zero-size placeholder carrying the same dtype. This preserves all module-graph traversal code (Apex, PEFT, gradient clipping libraries that walk model. parameters()) while consuming negligible memory. The owner allocates a full-precision\_owned\_data tensor on the same device. During unshard, a packed buffer is filled from each owner's data and exposed back to user code as a persistent nn.Parameter whose storage is the packed buffer, autograd writes the gradient directly to this parameter's . grad field, avoiding an intermediate copy. Tied parameters (e.g., input embeddings aliased to an output head) are replaced at every alias, so no alias escapes outside DMuon.

Ownership strategy plug-in. The partition layer exposes load_balance, round_robin, and rank0 as named strategies. The latter two exist for ablation: rank0 forces a single fixed owner (all matrices on rank 0) to show what happens if the load-balance discipline is removed entirely. We include them as ablation handles, not as production recommendations.

Configurations. We adopt the Polar Express (2) coefficient set as the default for $k=5$ NS steps, with the standard $(a,b,c)$-quintic coefficients selectable via configuration. The choice is orthogonal to DMuon's systems contributions. We expose it because the symmetric kernel was tuned for the matrix shapes Polar Express produces in its later steps. A fine-grained analysis of the wgrad distribution over the course of training shows that its dynamic range stays well within what fp16 can represent. We therefore run the NS iteration in fp16 rather than bf16, the two are identical in cost on the tensor cores, but fp16's three additional mantissa bits give the iteration higher precision at no latency penalty. Across the NS iteration everything stays in fp16 except the on-chip accumulation. The orthogonalized update is cast to fp32 and applied to the fp32 master weights, and then cast back to the parameter's working dtype (bf16 in our deployments).

## 5 Evaluation

Our evaluation is organized in two parts. We first present the main result in 5.1: an end-to-end, per-step time comparison of DMuon against AdamW and an unoptimized distributed Muon (Muon-AG) on four production workloads (Wall-OSS-05, Pi0, Wall-WM and Qwen2.5). We then report a speedup breakdown in 5.2 that attributes the observed speedup to each design component.

Setup. All step-time measurements are collected on a A800-SXM4-80GB cluster (8 GPUs per node, NVLink within a node and 200 Gb/s InfiniBand across nodes) in bf16. The primary baseline is AdamW on the same setting. We additionally report Muon-AG, a vanilla distributed Muon that all-gathers the full gradient before computing the update.

### 5.1 End-to-End Step Time

Table 1 compares the three optimizers on the four workloads. The thesis is that DMuon brings Muon's per-step wall-clock to within a few percent of AdamW. The gather-then-compute Muon-AG baseline shows what a naive distributed Muon costs.

Across the evaluated workloads, DMuon remains close to AdamW in end-to-end training throughput, with an average step-time overhead within +2%. Compared with the gather-then-compute Muon-AG baseline, DMuon achieves a  $ 1.48 \times -3.01 \times $ speedup in end-to-end step time and a  $ 6.85 \times -163.00 \times $ speedup in optimizer-step time.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">Model</td><td rowspan="2">GPUs</td><td colspan="2">DMuon</td><td colspan="2">Vanilla</td><td colspan="2">Speedup</td><td rowspan="2">AdamW Step</td><td rowspan="2">$ \Delta_A $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Optim.</td><td style='text-align: center; word-wrap: break-word;'>Step</td><td style='text-align: center; word-wrap: break-word;'>Optim.</td><td style='text-align: center; word-wrap: break-word;'>Step</td><td style='text-align: center; word-wrap: break-word;'>Optim.</td><td style='text-align: center; word-wrap: break-word;'>Step</td></tr><tr><td rowspan="6">Wall-OSS</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>112</td><td style='text-align: center; word-wrap: break-word;'>1359</td><td style='text-align: center; word-wrap: break-word;'>1693</td><td style='text-align: center; word-wrap: break-word;'>2575</td><td style='text-align: center; word-wrap: break-word;'>15.12</td><td style='text-align: center; word-wrap: break-word;'>1.89</td><td style='text-align: center; word-wrap: break-word;'>1324</td><td style='text-align: center; word-wrap: break-word;'>2.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>71</td><td style='text-align: center; word-wrap: break-word;'>1339</td><td style='text-align: center; word-wrap: break-word;'>1758</td><td style='text-align: center; word-wrap: break-word;'>2647</td><td style='text-align: center; word-wrap: break-word;'>24.76</td><td style='text-align: center; word-wrap: break-word;'>1.98</td><td style='text-align: center; word-wrap: break-word;'>1328</td><td style='text-align: center; word-wrap: break-word;'>0.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>43</td><td style='text-align: center; word-wrap: break-word;'>1350</td><td style='text-align: center; word-wrap: break-word;'>1754</td><td style='text-align: center; word-wrap: break-word;'>2665</td><td style='text-align: center; word-wrap: break-word;'>40.79</td><td style='text-align: center; word-wrap: break-word;'>1.97</td><td style='text-align: center; word-wrap: break-word;'>1342</td><td style='text-align: center; word-wrap: break-word;'>0.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>29</td><td style='text-align: center; word-wrap: break-word;'>1390</td><td style='text-align: center; word-wrap: break-word;'>1798</td><td style='text-align: center; word-wrap: break-word;'>2740</td><td style='text-align: center; word-wrap: break-word;'>62.00</td><td style='text-align: center; word-wrap: break-word;'>1.97</td><td style='text-align: center; word-wrap: break-word;'>1364</td><td style='text-align: center; word-wrap: break-word;'>1.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>19</td><td style='text-align: center; word-wrap: break-word;'>1437</td><td style='text-align: center; word-wrap: break-word;'>1851</td><td style='text-align: center; word-wrap: break-word;'>2745</td><td style='text-align: center; word-wrap: break-word;'>97.42</td><td style='text-align: center; word-wrap: break-word;'>1.91</td><td style='text-align: center; word-wrap: break-word;'>1412</td><td style='text-align: center; word-wrap: break-word;'>1.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>18</td><td style='text-align: center; word-wrap: break-word;'>1519</td><td style='text-align: center; word-wrap: break-word;'>1977</td><td style='text-align: center; word-wrap: break-word;'>2857</td><td style='text-align: center; word-wrap: break-word;'>109.44</td><td style='text-align: center; word-wrap: break-word;'>1.88</td><td style='text-align: center; word-wrap: break-word;'>1496</td><td style='text-align: center; word-wrap: break-word;'>1.5</td></tr><tr><td rowspan="6">Pi0</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>80</td><td style='text-align: center; word-wrap: break-word;'>1597</td><td style='text-align: center; word-wrap: break-word;'>1124</td><td style='text-align: center; word-wrap: break-word;'>2369</td><td style='text-align: center; word-wrap: break-word;'>14.05</td><td style='text-align: center; word-wrap: break-word;'>1.48</td><td style='text-align: center; word-wrap: break-word;'>1498</td><td style='text-align: center; word-wrap: break-word;'>6.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>46</td><td style='text-align: center; word-wrap: break-word;'>1610</td><td style='text-align: center; word-wrap: break-word;'>1123</td><td style='text-align: center; word-wrap: break-word;'>2453</td><td style='text-align: center; word-wrap: break-word;'>24.41</td><td style='text-align: center; word-wrap: break-word;'>1.52</td><td style='text-align: center; word-wrap: break-word;'>1545</td><td style='text-align: center; word-wrap: break-word;'>4.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>30</td><td style='text-align: center; word-wrap: break-word;'>1620</td><td style='text-align: center; word-wrap: break-word;'>1147</td><td style='text-align: center; word-wrap: break-word;'>2440</td><td style='text-align: center; word-wrap: break-word;'>38.23</td><td style='text-align: center; word-wrap: break-word;'>1.51</td><td style='text-align: center; word-wrap: break-word;'>1581</td><td style='text-align: center; word-wrap: break-word;'>2.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>25</td><td style='text-align: center; word-wrap: break-word;'>1625</td><td style='text-align: center; word-wrap: break-word;'>1179</td><td style='text-align: center; word-wrap: break-word;'>2570</td><td style='text-align: center; word-wrap: break-word;'>47.16</td><td style='text-align: center; word-wrap: break-word;'>1.58</td><td style='text-align: center; word-wrap: break-word;'>1595</td><td style='text-align: center; word-wrap: break-word;'>1.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>1632</td><td style='text-align: center; word-wrap: break-word;'>1240</td><td style='text-align: center; word-wrap: break-word;'>2615</td><td style='text-align: center; word-wrap: break-word;'>77.50</td><td style='text-align: center; word-wrap: break-word;'>1.60</td><td style='text-align: center; word-wrap: break-word;'>1616</td><td style='text-align: center; word-wrap: break-word;'>0.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>14</td><td style='text-align: center; word-wrap: break-word;'>1648</td><td style='text-align: center; word-wrap: break-word;'>1308</td><td style='text-align: center; word-wrap: break-word;'>2665</td><td style='text-align: center; word-wrap: break-word;'>93.43</td><td style='text-align: center; word-wrap: break-word;'>1.62</td><td style='text-align: center; word-wrap: break-word;'>1637</td><td style='text-align: center; word-wrap: break-word;'>1.2</td></tr><tr><td rowspan="6">Wall-WM</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>472</td><td style='text-align: center; word-wrap: break-word;'>2986</td><td style='text-align: center; word-wrap: break-word;'>3707</td><td style='text-align: center; word-wrap: break-word;'>6212</td><td style='text-align: center; word-wrap: break-word;'>6.85</td><td style='text-align: center; word-wrap: break-word;'>2.08</td><td style='text-align: center; word-wrap: break-word;'>2539</td><td style='text-align: center; word-wrap: break-word;'>17.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>246</td><td style='text-align: center; word-wrap: break-word;'>2787</td><td style='text-align: center; word-wrap: break-word;'>4047</td><td style='text-align: center; word-wrap: break-word;'>6580</td><td style='text-align: center; word-wrap: break-word;'>15.45</td><td style='text-align: center; word-wrap: break-word;'>2.36</td><td style='text-align: center; word-wrap: break-word;'>2590</td><td style='text-align: center; word-wrap: break-word;'>7.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>181</td><td style='text-align: center; word-wrap: break-word;'>2796</td><td style='text-align: center; word-wrap: break-word;'>4046</td><td style='text-align: center; word-wrap: break-word;'>6609</td><td style='text-align: center; word-wrap: break-word;'>21.35</td><td style='text-align: center; word-wrap: break-word;'>2.36</td><td style='text-align: center; word-wrap: break-word;'>2615</td><td style='text-align: center; word-wrap: break-word;'>6.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>135</td><td style='text-align: center; word-wrap: break-word;'>2810</td><td style='text-align: center; word-wrap: break-word;'>4248</td><td style='text-align: center; word-wrap: break-word;'>6828</td><td style='text-align: center; word-wrap: break-word;'>30.47</td><td style='text-align: center; word-wrap: break-word;'>2.43</td><td style='text-align: center; word-wrap: break-word;'>2685</td><td style='text-align: center; word-wrap: break-word;'>4.7</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>99</td><td style='text-align: center; word-wrap: break-word;'>2895</td><td style='text-align: center; word-wrap: break-word;'>5105</td><td style='text-align: center; word-wrap: break-word;'>7748</td><td style='text-align: center; word-wrap: break-word;'>50.57</td><td style='text-align: center; word-wrap: break-word;'>2.79</td><td style='text-align: center; word-wrap: break-word;'>2794</td><td style='text-align: center; word-wrap: break-word;'>3.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>3011</td><td style='text-align: center; word-wrap: break-word;'>6265</td><td style='text-align: center; word-wrap: break-word;'>9061</td><td style='text-align: center; word-wrap: break-word;'>96.89</td><td style='text-align: center; word-wrap: break-word;'>3.01</td><td style='text-align: center; word-wrap: break-word;'>2915</td><td style='text-align: center; word-wrap: break-word;'>3.3</td></tr><tr><td rowspan="6">Qwen2.5-7B</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>214</td><td style='text-align: center; word-wrap: break-word;'>2715</td><td style='text-align: center; word-wrap: break-word;'>3469</td><td style='text-align: center; word-wrap: break-word;'>5934</td><td style='text-align: center; word-wrap: break-word;'>16.21</td><td style='text-align: center; word-wrap: break-word;'>2.19</td><td style='text-align: center; word-wrap: break-word;'>2590</td><td style='text-align: center; word-wrap: break-word;'>4.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>121</td><td style='text-align: center; word-wrap: break-word;'>2664</td><td style='text-align: center; word-wrap: break-word;'>3528</td><td style='text-align: center; word-wrap: break-word;'>6045</td><td style='text-align: center; word-wrap: break-word;'>29.16</td><td style='text-align: center; word-wrap: break-word;'>2.27</td><td style='text-align: center; word-wrap: break-word;'>2602</td><td style='text-align: center; word-wrap: break-word;'>2.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>79</td><td style='text-align: center; word-wrap: break-word;'>2636</td><td style='text-align: center; word-wrap: break-word;'>3511</td><td style='text-align: center; word-wrap: break-word;'>6033</td><td style='text-align: center; word-wrap: break-word;'>44.44</td><td style='text-align: center; word-wrap: break-word;'>2.29</td><td style='text-align: center; word-wrap: break-word;'>2624</td><td style='text-align: center; word-wrap: break-word;'>0.5</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>46</td><td style='text-align: center; word-wrap: break-word;'>2659</td><td style='text-align: center; word-wrap: break-word;'>3526</td><td style='text-align: center; word-wrap: break-word;'>6057</td><td style='text-align: center; word-wrap: break-word;'>76.65</td><td style='text-align: center; word-wrap: break-word;'>2.28</td><td style='text-align: center; word-wrap: break-word;'>2643</td><td style='text-align: center; word-wrap: break-word;'>0.6</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>128</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>2744</td><td style='text-align: center; word-wrap: break-word;'>3554</td><td style='text-align: center; word-wrap: break-word;'>6109</td><td style='text-align: center; word-wrap: break-word;'>110.61</td><td style='text-align: center; word-wrap: break-word;'>2.23</td><td style='text-align: center; word-wrap: break-word;'>2734</td><td style='text-align: center; word-wrap: break-word;'>0.4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>256</td><td style='text-align: center; word-wrap: break-word;'>22</td><td style='text-align: center; word-wrap: break-word;'>2850</td><td style='text-align: center; word-wrap: break-word;'>3604</td><td style='text-align: center; word-wrap: break-word;'>6219</td><td style='text-align: center; word-wrap: break-word;'>163.82</td><td style='text-align: center; word-wrap: break-word;'>2.18</td><td style='text-align: center; word-wrap: break-word;'>2844</td><td style='text-align: center; word-wrap: break-word;'>0.2</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 1 Scaling validation across GPU counts (A800-80GB, bf16). For each model we report the optimizer step time (Optim.) and the end-to-end per-step time (Step) in ms, for DMuon and the vanilla gather-then-compute distributed Muon. We additionally report the AdamW end-to-end per-step time. Speedup is computed as vanilla divided by DMuon for the optimizer time and the end-to-end step time, respectively. $\Delta_{A}$ denotes the relative cost of DMuon compared with AdamW, computed as $(Step_{DMuon} - Step_{AdamW})/Step_{AdamW} \times 100\%$.</div> </div>


The speedup comes from replacing global gather-then-compute execution with owner-side Newton–Schulz updates that are distributed across ranks and overlapped with the training step.

The remaining overhead relative to AdamW is not a scheduling artifact, but the irreducible critical-path cost left after load balancing. It is dominated by the Newton–Schulz time of the largest owner-side matrix update, which must still be computed at least once for every Muon step. Thus, DMuon removes the scalable part of Muon's distributed overhead, but cannot eliminate the final largest NS update without changing the optimizer itself. This makes DMuon a near-zero-overhead drop-in replacement for AdamW while preserving the Muon update.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4e820a40-507b-41ba-9a84-a32c86f58522/markdown_0/imgs/img_in_chart_box_146_1014_597_1321.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A11Z%2F-1%2F%2Fa66ccfd226c2d840e6ddfb25caae59e86cf239c2b9cdbf0c1de8c0d803db701c" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Optimizer compute time.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4e820a40-507b-41ba-9a84-a32c86f58522/markdown_0/imgs/img_in_chart_box_626_1010_1077_1321.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-10-01T14%3A43%3A12Z%2F-1%2F%2Ff0cbe87fe4626304dc7e8615d1cc52905c3fc4cd3a5b305547f41d272d9b127a" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) End-to-end training throughput.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8 Scaling results on Wall-OSS across 1–256 A800 GPUs. DMuon substantially reduces optimizer overhead and approaches AdamW-level throughput at larger scales.</div> </div>


Figure 8 reports the scaling trend on Wall-OSS from 1 to 256 A800 GPUs. At smaller GPU counts, Muon-based training admits a larger batch size than AdamW under the same memory budget, resulting in higher end-to-end throughput. As distributed width increases and memory pressure is progressively reduced, this batch-size advantage diminishes, causing DMuon throughput to gradually converge toward the AdamW baseline.

### 5.2 Speedup breakdown by component

Table 2 attributes DMuon’s optimizer-step speedup to its three main components, measured by disabling each in isolation on Wall-OSS-0.5 at 128 GPUs. The symmetric Gram kernel contributes the largest share (48%). Computing  $ GG^{T} $ as a symmetric GEMM rather than a general GEMM halves the arithmetic of the dominant products in every NS iteration, and this saving applies to each of the five iterations per matrix per step, making the kernel the single most effective lever. Owner scheduling with load balancing assignment accounts for a further 32%: dedicating one owner per matrix removes the  $ D\times $ redundant NS computation, while load balancing prevents the largest matrices from concentrating on a few ranks and turning into stragglers that idle the rest of the group. The remaining 16% comes from auto-tuning and NS batching, which selects kernel configurations per matrix shape and fuses the many small matrices of the model into fewer launches, reducing per-launch overhead that would otherwise dominate for sub-MFLOP problems. Together these components reduce the end-to-end cost of running Muon to within 2% of AdamW's step time on average, effectively closing the gap between Muon's per-step price and that of an element-wise optimizer.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Component</td><td style='text-align: center; word-wrap: break-word;'>Share of speedup</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Symmetric Gram kernel</td><td style='text-align: center; word-wrap: break-word;'>48%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Owner scheduling &amp; load balancing</td><td style='text-align: center; word-wrap: break-word;'>32%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Auto-tuning &amp; NS batching</td><td style='text-align: center; word-wrap: break-word;'>16%</td></tr><tr><td colspan="2">End-to-end step-time cost: 2% (avg. vs AdamW)</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 2 Per-component breakdown of DMuon's optimizer-step speedup. Each share is the fraction of the total optimizer-time reduction attributable to that component.</div> </div>


### 5.3 Limitations

DMuon is a set of mathematically equivalent reformulations of distributed Muon and does not change the update rule itself. It inherits Muon's convergence exactly and removes only systems overhead, not algorithmic cost. A limitation of DMuon is that its benefit is less pronounced in single-GPU training. While DMuon still reduces the optimizer-step time by approximately  $ 2\times $, it cannot leverage the additional benefits provided by distributed execution.

## 6 Related Work

DMuon sits at the intersection of three lines of work: matrix-aware optimizers, their distributed implementations, and hardware-aware kernels for the Newton-Schulz (NS) iteration.

Matrix-aware optimizers. Shampoo (9) and SOAP (28) precondition updates with Kronecker factors of the empirical Fisher. Muon (11) instead applies an NS polar-factor to the momentum-aggregated gradient, matching their quality with simpler state. Recent variants for the momentum-aggregated gradient, matching their quality with simpler state. Recent variants for the momentum-aggregated gradient, matching their quality with simpler state. Recent variants for the momentum-aggregated gradient are: (1), (2), (3), (4), (5), (6), (7), (8), (9), (10), (11), (12), (13), (14), (15), (16), (17), (18), (19), (20), (21), (22), (23), (24), (25), (26), (27), (28), (29), (30), (31), (32), (33), (34), (35), (36), (37), (38), (39), (40), (41), (42), (43), (44), (45), (46), (47), (48), (49), (50), (51), (52), (53), (54), (55), (56), (57), (58), (59), (60), (61), (62), (63), (64), (65), (66), (67), (68), (69), (70), (71), (72), (73), (74), (75), (76), (77), (78), (79), (80), (81), (82), (83), (84), (85), (86), (87), (88), (89), (90), (91), (92), (93), (94), (95), (96), (97), (98), (99), (100), (101), (102), (103), (104), (105), (106), (107), (108), (109), (110), (111), (112), (113), (114), (115), (116), (117), (118), (119), (120), (121), (122), (123), (124), (125), (126), (127), (128), (129), (130), (131), (132), (133), (134), (135), (136), (137), (138), (139), (140), (141), (142), (143), (144), (145), (146), (147), (148), (149), (150), (151), (152), (153), (154), (155), (156), (157), (158), (159), (160), (161), (162), (163), (164), (165), (166), (167), (168), (169), (170), (171), (172), (173), (174), (175), (176), (177), (178), (179), (180), (181), (182), (183), (184), (185), (186), (187), (188), (189), (190), (191), (192), (193), (194), (195), (196), (197), (198), (199), (200), (201), (202), (203), (204), (205), (206), (207), (208), (209), (210), (211), (212), (213), (214), (215), (216), (217), (218), (219), (220), (221), (222), (223), (224), (225), (226), (227), (228), (229), (230), (231), (232), (233), (234), (235), (236), (237), (238), (239), (240), (241), (242), (243), (244), (245), (246), (247), (248), (249), (250), (251), (252), (253), (254), (255), (256), (257), (258), (259), (260), (261), (262), (263), (264), (265), (266), (267), (268), (269), (270), (271), (272), (273), (274), (275), (276), (277), (278), (279), (280), (281), (282), (283), (284), (285), (286), (287), (288), (289), (290), (291), (292), (293), (294), (295), (296), (297), (298), (299), (300), (301), (302), (303), (304), (305), (306), (307), (308), (309), (310), (311), (312), (313), (314), (315), (316), (317), (318), (319), (320), (321), (322), (323), (324), (325), (326), (327), (328), (329), (330), (331), (332), (333), (334), (335), (336), (337), (338), (339), (340), (341), (342), (343), (344), (345), (346), (347), (348), (349), (350), (351), (352), (353), (354), (355), (356), (357), (358), (359), (360), (361), (362), (363), (364), (365), (366), (367), (368), (369), (370), (371), (372), (373), (374), (375), (376), (377), (378), (379), (380), (381), (382), (383), (384), (385), (386), (387), (388), (389), (390), (391), (392), (393), (394), (395), (396), (397), (398), (399), (400), (401), (402), (403), (404), (405), (406), (407), (408), (409), (410), (411), (412), (413), (414), (415), (416), (417), (418), (419), (420), (421), (422), (423), (424), (425), (426), (427), (428), (429), (430), (431), (432), (433), (434), (435), (436), (437), (438), (439), (440), (441), (442), (443), (444), (445), (446), (447), (448), (449), (450), (451), (452), (453), (454), (455), (456), (457), (458), (459), (460), (461), (462), (463), (464), (465), (466), (467), (468), (469), (470), (471), (472), (473), (474), (475), (476), (477), (478), (479), (480), (481), (482), (483), (484), (485), (486), (487), (488), (489), (490), (491), (492), (493), (494), (495), (496), (497), (498), (499), (500), (501), (502), (503), (504), (505), (506), (507), (508), (509), (510), (511), (512), (513), (514), (515), (516), (517), (518), (519), (520), (521), (522), (523), (524), (525), (526), (527), (528), (529), (530), (531), (532), (533), (534), (535), (536), (537), (538), (539), (540), (541), (542), (543), (544), (545), (546), (547), (548), (549), (550), (551), (552), (553), (554), (555), (556), (557), (558), (559), (560), (561), (562), (563), (564), (565), (566), (567), (568), (569), (570), (571), (572), (573), (574), (575), (576), (577), (578), (579), (580), (581), (582), (583), (584), (585), (586), (587), (588), (589), (590), (591), (592), (593), (594), (595), (596), (597), (598), (599), (600), (601), (602), (603), (604), (605), (606), (607), (608), (609), (610), (611), (612), (613), (614), (615), (616), (617), (618), (619), (620), (621), (622), (623), (624), (625), (626), (627), (628), (629), (630), (631), (632), (633), (634), (635), (636), (637), (638), (639), (640), (641), (642), (643), (644), (645), (646), (647), (648), (649), (650), (651), (652), (653), (654), (655), (656), (657), (658), (659), (660), (661), (662), (663), (664), (665), (666), (667), (668), (669), (670), (671), (672), (673), (674), (675), (676), (677), (678), (679), (680), (681), (682), (683), (684), (685), (686), (687), (688), (689), (690), (691), (692), (693), (694), (695), (696), (697), (698), (699), (700), (701), (702), (703), (704), (705), (706), (707), (708), (709), (710), (711), (712), (713), (714), (715), (716), (717), (718), (719), (720), (721), (722), (723), (724), (725), (726), (727), (728), (729), (730), (731), (732), (733), (734), (735), (736), (737), (738), (739), (740), (741), (742), (743), (744), (745), (746), (747), (748), (749), (750), (751), (752), (753), (754), (755), (756), (757), (758), (759), (760), (761), (762), (763), (764), (765), (766), (767), (768), (769), (770), (771), (772), (773), (774), (775), (776), (777), (778), (779), (780), (781), (782), (783), (784), (785), (786), (787), (788), (789), (790), (791), (792), (793), (794), (795), (796), (797), (798), (799), (800), (801), (802), (803), (804), (805), (806), (807), (808), (809), (810), (811), (812), (813), (814), (815), (816), (817), (818), (819), (820),

Muon at scale. Moonlight (15) established that Muon scales (a 16B MoE trained on 5.7T tokens at ~2× AdamW's token efficiency), and Kimi-K2 (17) confirmed the result at trillion-parameter scale. Gather-then-compute implementations (§2.3) in which every rank all-reduces the full gradient and runs NS redundantly, a strategy our measurements (Table 1) show carries a significant step-time penalty over AdamW.

Distributed matrix optimizers. Distributed Shampoo (21) introduced an owner-compute/all-gather paradigm for distributed matrix optimization under data-parallel training: the memory and computation of Shampoo updates are assigned to workers, and the resulting search directions are all-gathered at each step. Canzona (30) addresses a closely related problem in Megatron-style training stacks using an  $ \alpha $-balanced data-parallel partition and tensor-parallel micro-group scheduling, reporting a  $ 1.57\times $ end-to-end speedup on Qwen3-32B at 256 GPUs. In contrast, DMuon realizes owner-only Muon as a fine-grained overlap runtime for PyTorch FSDP2/HSDP's ZeRO-3-style execution, using scheduled broadcasts, two-stage reductions, and asynchronous update publishing to hide communication costs and alleviate peak memory pressure.

Sharded training stacks. ZeRO (19) partitions optimizer state, gradients, and parameters across DP ranks. FSDP (35) is its PyTorch-native realization, with FSDP2's DTensor representation adopted in modern stacks (14) and HSDP arranging ranks on a 2-D mesh to bound the all-gather radius. DMuon operates against these sharded-training contracts while preserving their external execution model, requiring no source-level modifications to the host training framework.

Hardware-aware Newton-Schulz. Gram Newton-Schulz (34) recasts each NS step as a recurrence in the Gram matrix  $ XX^{\top} $, reducing the work to one symmetric product plus a polynomial in the smaller Gram matrix. Polar Express (2) optimizes per-step coefficients for fixed iteration counts. DMuon adopts both as defaults and contributes a shape-specialized symmetric kernel tuned for the matrix shapes of production LLM and VLA transformers.

Automatic kernel generation. A complementary line of work synthesizes high-performance kernels automatically. Tensor compilers such as TVM (5) search over loop-level schedules, with AutoTVM (6) learning a cost model over hand-written templates, Ansor (36) and FlexTensor (37) generating the search space itself, and Tensor Comprehensions (26) deriving schedules from a polyhedral model. Closer to the hardware, tile-level programming languages Triton (25) and TileLang (29), expose tiles as first-class objects so that near-peak kernels can be written without descending to raw CUDA/PTX. DMuon's kernel implementation ( $ \S3.3 $) is inspired by these systems.

## 7 Conclusion

We presented DMuon, a distributed runtime and kernel stack for scaling the Muon optimizer on modern sharded-training systems. DMuon combines fine-grained communication optimization, computation-aware load balance, and high-performance kernel system to eliminate redundant optimizer computation and overlap the remaining work with training execution. DMuon maintains end-to-end step times within 2% of AdamW on average, making Muon a practical drop-in optimizer for large-scale production training.

### Contributors

DMuon is a collaborative effort of the X Square Robot team. The full contributor list is given below;  $ * $ denotes core contributors,  $ \dagger $ denotes the project lead, and  $ \ddagger $ denotes the corresponding author.

Vincent Chen $ ^{*} $ $ ^{\dagger} $, Starrick Liu $ ^{*} $, Regis Cheng $ ^{*} $, Dance Yang $ ^{*} $, Shalfun Li $ ^{*} $, Ryan Yu, Lucy Liang, Hang Su, Roy Gan, Hao Wang $ ^{\ddagger} $, Qian Wang.

## References

[1] Kwangjun Ahn, Byron Xu, Natalie Abreu, Ying Fan, Gagik Magakyan, Pratyusha Sharma, Zheng Zhan, and John Langford. Dion: Distributed orthonormalized updates. arXiv preprint arXiv:2504.05295, 2025. https://arxiv.org/abs/2504.05295.

[2] Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower. The Polar Express: Optimal matrix sign methods and their application to the Muon algorithm. arXiv preprint arXiv:2505.16932, 2025. https://arxiv.org/abs/2505.16932.

[3] Lucas Beyer, Andreas Steiner, André Pinto, et al. Paligemma: A versatile 3b vlm for transfer. arXiv preprint arXiv:2407.07726, 2024.

[4] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al.  $ \pi_{0} $: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024.

[5] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Haichen Shen, Meghan Cowan, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. TVM: An automated end-to-end optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2018.

[6] Tianqi Chen, Lianmin Zheng, Eddie Yan, Ziheng Jiang, Thierry Moreau, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. Learning to optimize tensor programs. In Advances in Neural Information Processing Systems (NeurIPS), 2018.

[7] DeepSeek-AI. Deepseek-v4: Towards highly efficient million-token context intelligence, 2026.

[8] Zhehang Du and Weijie Su. The Newton-Muon optimizer. arXiv preprint arXiv:2604.01472, 2026. https://arxiv.org/abs/2604.01472.

[9] Vineet Gupta, Tomer Koren, and Yoram Singer. Shampoo: Preconditioned stochastic tensor optimization. In ICML, 2018.

[10] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al.  $ \pi_{0.5} $: A vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

[11] Keller Jordan, Yuchen Jin, Vlado Boza, You Jiacheng, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks. https://kellerjordan.github.io/posts/muon/, 2024. Blog post.

[12] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024.

[13] Zichong Li, Liming Liu, Chen Liang, Weizhu Chen, and Tuo Zhao. NorMuon: Making muon more efficient and scalable. arXiv preprint arXiv:2510.05491, 2025. https://arxiv.org/abs/2510.05491.

[14] Wanchao Liang, Tianyu Wang, et al. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. arXiv preprint arXiv:2410.06511, 2024. https://arxiv.org/abs/2410.06511.

[15] Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Feng, Chao Lu, Hanwen Hao, Han Yu, Wei Lin, et al. Muon is scalable for LLM training. arXiv preprint arXiv:2502.16982, 2025. https://arxiv.org/abs/2502.16982.

[16] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101, 2017.

[17] Moonshot AI. Kimi K2: Open agentic intelligence. arXiv preprint arXiv:2507.20534, 2025. https://arxiv.org/abs/2507.20534.

[18] OpenAI. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

[19] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. ZeRO: Memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, 2020. https://arxiv.org/abs/1910.02054.

[20] Jeff Rasley, Samyam Rajbhandari, Olatunji Ruwase, and Yuxiong He. DeepSpeed: System optimizations enable training deep learning models with over 100 billion parameters. In Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD), 2020.

[21] Hao-Jun Michael Shi, Tsung-Hsien Lee, Shintaro Iwasaki, Jose Gallego-Posada, Zhijing Li, Kaushik Rangadurai, Dheevatsa Mudigere, and Michael Rabbat. A distributed data-parallel PyTorch implementation of the distributed shampoo optimizer for training neural networks at-scale. arXiv preprint arXiv:2309.06497, 2023. https://arxiv.org/abs/2309.06497.

[22] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. MegatronLM: Training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053, 2019. https://arxiv.org/abs/1909.08053.

[23] Qwen Team. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024.

[24] Qwen Team. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

[25] Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), 2019.

[26] Nicolas Vasilache, Oleksandr Zinenko, Theodoros Theodoridis, Priya Goyal, Zachary DeVito, William S. Moses, Sven Verdoolaege, Andrew Adams, and Albert Cohen. Tensor comprehensions: Framework-agnostic high-performance machine learning abstractions. arXiv preprint arXiv:1802.04730, 2018.

[27] Pauli Virtanen, Ralf Gommers, Travis E. Oliphant, Matt Haberland, Tyler Reddy, David Cournapeau, Evgeni Burovski, Pearu Peterson, Warren Weckesser, Jonathan Bright, et al. Scipy 1.0: Fundamental algorithms for scientific computing in python. Nature Methods, 17(3):261–272, 2020.

[28] Nikhil Vyas, Depen Morwani, Rosie Zhao, Itai Shapira, David Brandfonbrener, Lucas Janson, and Sham Kakade. SOAP: Improving and stabilizing Shampoo using Adam. arXiv preprint arXiv:2409.11321, 2024.

[29] Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, and Zhi Yang. TileLang: A composable tiled programming model for AI systems. arXiv preprint arXiv:2504.17577, 2025. https://arxiv.org/abs/2504.17577.

[30] Liangyu Wang, Siqi Zhang, Junjie Wang, Yiming Dong, Bo Zheng, Zihan Qiu, Shengkun Tang, Di Wang, Rui Men, and Dayiheng Liu. Canzona: A unified, asynchronous, and load-balanced framework for distributed matrix-based optimizers. arXiv preprint arXiv:2602.06079, 2026. https://arxiv.org/abs/2602.06079.

[31] Wei Wu, Fan Lu, Yunnan Wang, Shuai Yang, Shi Liu, Fangjing Wang, Shuailei Ma, He Sun, Yong Wang, Zhenqi Qiu, Houlong Xiong, Ziyu Wang, Shuai Zhou, Yiyu Ren, Kejia Zhang, Hui Yu, Jingmei Zhao, Qian Zhu, Ran Cheng, Yong-Lu Li, Yongtao Huang, Xing Zhu, Yujun Shen, and Kecheng Zheng. A pragmatic vla foundation model. arXiv preprint arXiv:2601.18692, 2026.

[32] Ryan Yu, Pushi Zhang, Starrick Liu, Brae Liu, Miracle Kang, Shalfun Li, Lights Shi, Ellie Ma, Ping Yang, Chris Pan, Jerry Chen, Dongxiu Liu, Rain Sun, Miles Guo, Byron Zhang, Hugo Zhou, Zach Xu, Vincent Chen, Harrison Huang, James Wang, Dance Kuzi, Andy Zhai, Hang Su, Roy Gan, Lucy Liang, Hao Wang, and Qian Wang. Wall-oss-0.5 technical report, 2026. https://arxiv.org/abs/2605.30877.

[33] Andy Zhai, Brae Liu, Bruno Fang, Chalse Cai, Ellie Ma, Ethan Yin, Hao Wang, Hugo Zhou, James Wang, Lights Shi, Lucy Liang, Make Wang, Qian Wang, Roy Gan, Ryan Yu, Shalfun Li, Starrick Liu, Sylas Chen, Vincent Chen, and Zach Xu. Igniting vlms toward the embodied space, 2025. https://arxiv.org/abs/2509.11766.

[34] Jack Zhang, Noah Amsel, Berlin Chen, and Tri Dao. Gram Newton-Schulz: A fast, hardware-aware Newton–Schulz algorithm for muon. https://dao-lab.ai/blog/2026/gram-newton-schulz/, 2026. Blog post; companion code at https://github.com/Dao-AILab/gram-newton-schulz.

[35] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, et al. PyTorch FSDP: Experiences on scaling fully sharded data parallel. Proceedings of the VLDB Endowment, 2023. https://arxiv.org/abs/2304.11277.

[36] Lianmin Zheng, Chengfan Jia, Minmin Sun, Zhao Wu, Cody Hao Yu, Ameer Haj-Ali, Yida Wang, Jun Yang, Danyang Zhuo, Koushik Sen, Joseph E. Gonzalez, and Ion Stoica. Ansor: Generating high-performance tensor programs for deep learning. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2020.

[37] Size Zheng, Yun Liang, Shuo Wang, Renze Chen, and Kaiwen Sheng. FlexTensor: An automatic schedule exploration and optimization framework for tensor computation on heterogeneous system. In Proceedings of the 25th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), 2020.

