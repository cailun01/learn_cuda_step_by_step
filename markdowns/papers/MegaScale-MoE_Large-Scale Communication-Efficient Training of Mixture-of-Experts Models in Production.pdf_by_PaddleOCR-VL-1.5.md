# MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production

Chao Jin $ ^{1,2,\circ,*} $, Ziheng Jiang $ ^{1,\circ} $, Zhihao Bai $ ^{1} $, Zheng Zhong $ ^{1} $, Juncai Liu $ ^{1} $, Xiang Li $ ^{1} $, Ningxin Zheng $ ^{1} $, Xi Wang $ ^{1} $, Cong Xie $ ^{1} $, Qi Huang $ ^{1} $, Wen Heng $ ^{1} $, Yiyuan Ma $ ^{1} $, Wenlei Bao $ ^{1} $, Size Zheng $ ^{1} $, Yanghua Peng $ ^{1} $, Haibin Lin $ ^{1} $, Xuanzhe Liu $ ^{2} $, Xin Jin $ ^{2,\dagger} $, Xin Liu $ ^{1,\dagger} $

 $ ^{1} $ByteDance Seed,  $ ^{2} $Peking University

°Equal Contribution, *Work done at ByteDance Seed, †Corresponding authors

## Abstract

We present MegaScale-MoE, a production system tailored for the efficient training of large-scale mixture-of-experts (MoE) models. MoE emerges as a promising architecture to scale large language models (LLMs) to unprecedented sizes, thereby enhancing model performance. However, existing MoE training systems experience a degradation in training efficiency, exacerbated by the escalating scale of MoE models and the continuous evolution of hardware.

Recognizing the pivotal role of efficient communication in enhancing MoE training, MegaScale-MoE customizes communication-efficient parallelism strategies for attention and FFNs in each MoE layer and adopts a holistic approach to overlap communication with computation at both inter-and intra-operator levels. Additionally, MegaScale-MoE applies communication compression with adjusted communication patterns to lower precision, further improving training efficiency. When training a 352B MoE model on 1,440 NVIDIA Hopper GPUs, MegaScale-MoE achieves a training throughput of 1.41M tokens/s, improving the efficiency by 1.88× compared to Megatron-LM. We share our operational experience in accelerating MoE training and hope that by offering our insights in system design, this work will motivate future research in MoE systems.

Correspondence: Xin Jin, Xin Liu

## 1 Introduction

As the size of Large Language Models (LLMs) [7, 16, 47] grow, so does the scale of their training regimes. The escalation in training scale has made efficiency improvements not just desirable but crucial [17]. As a company building AI products for billions of users, we remain committed to training LLMs with hundreds of billions of parameters on thousands of GPUs. Consequently, even marginal gains in training efficiency can significantly reduce computational resource consumption and training time, directly influencing the feasibility and sustainability of developing state-of-the-art LLMs.

Within the landscape of LLM architectures, Mixture-of-Experts (MoE) models stand out for their sparse activation [7, 9, 16, 44], which dynamically routes input tokens to a selected set of specialized network components, known as experts, rather than to all parameters. This design leads to sub-linear scaling of FLOPs required as the model size increases, thereby significantly reducing the computational cost. Recent industrial advancements [2, 3, 8, 25, 40] have demonstrated the potential of MoE models, achieving an order-of-magnitude reduction in training cost compared to dense models with equivalent model quality.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_1/imgs/img_in_chart_box_192_196_533_380.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A08Z%2F-1%2F%2F8c4cc4ab9da345b793064e7c75f417401842ddfe122e9fd4b49f35e8a69b0cf8" alt="Image" width="27%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1 Evolution of NVIDIA GPUs.</div> </div>


Despite the lower training costs of MoE models, we observe a critical performance bottleneck during training from a systems perspective—communication. For instance, when training an internal model on NVIDIA Hopper GPUs, communication accounts for 43.6% of the total time during the forward pass and 32% over the entire training process. Two primary factors contribute to this bottleneck. First, MoE models inherently introduce more communication overhead. Compared to dense model training, MoE model training requires distribution across more GPUs for model parallelism due to its larger parameter size. Second, enabling sparse computation requires two extra all-to-all communications in both the forward and backward passes to dispatch and aggregate tokens, respectively, which hinders ongoing computation.

Moreover, as hardware advances, the imbalance between computation and communication becomes increasingly pronounced, with communication overhead growing more dominant. Alongside improvements in model architectures, hardware capabilities have evolved rapidly, with GPUs achieving significantly higher processing speeds (Figure 1). Concurrently, reductions in training precision have been adopted to enhance efficient and cost-effective training [25, 36]. These trends lead to a scenario where the raw computation time decreases, making the relative impact of communication overhead a more critical bottleneck. For instance, simply extending existing tensor parallelism to multi-node setups has been observed to push communication overhead beyond 50% in certain cases. As a result, optimizing communication is essential for sustaining and improving the scalability of MoE model training, particularly in distributed environments where frequent data synchronization across multiple GPUs is required.

In this paper, we present the design, implementation, and operational experience of MegaScale-MoE, a production system optimized for efficient large-scale MoE training. By meticulously addressing the communication bottleneck, MegaScale-MoE strives to push the boundaries of MoE training, achieving significant improvements in performance and efficiency.

MegaScale-MoE addresses the communication problem in MoE training from three key aspects. First, MegaScale-MoE reduces the communication volume by customizing parallelism strategies for the attention and FFN modules in each MoE layer. We compare the parallelism strategies in existing LLM training frameworks, comprehensively considering their impact on large-scale training, including the communication volume and whether communication can be effectively overlapped (i.e., whether it lies on the critical path). Based on this analysis, we select the optimal combination of parallelism strategies for MoE training.

Second, MegaScale-MoE fully overlaps communication with computation at the operator level. MegaScale-MoE partitions the forward and backward passes of each MoE layer into distinct computation and communication operators. For inter-operator overlap, MegaScale-MoE employs a holistic scheduling strategy that carefully reorders communication and computation operators during both forward and backward propagation, hiding communication within independent computations. This approach also optimizes GPU memory usage. MegaScale-MoE utilizes selective activation rematerialization, retaining only a subset of activations in GPU memory during the forward pass, and recomputing or re-communicating to obtain the required activations during the backward pass. With this holistic scheduling, MegaScale-MoE effectively hides the rematerialization overhead, achieving comparable performance while storing only half of the activations.

To overlap communication on the critical paths, MegaScale-MoE employs a fine-grained approach that splits communication into tiles and aligns with the GPU compute pattern, fusing these tile-level communications into the compute kernels. For MoE models with token dispatch, MegaScale-MoE fuses an efficient local scatter operation into the kernel and reorganizes the computation tasks along the scattered dimension to mitigate communication bottlenecks from multiple data sources. This fine-grained overlap occurs within each node, leveraging the high-bandwidth connectivity between GPUs.

Third, MegaScale-MoE leverages communication compression to further enhance MoE training efficiency. Specifically, for widely-used BF16 mixed-precision training, MegaScale-MoE reduces the internode parameter synchronization precision from FP32 to BF16, halving the associated overhead. In FP8 training, MegaScale-MoE replaces BF16 reduce-scatter with FP8 communication, incorporating tai

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_2/imgs/img_in_image_box_216_195_511_390.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A09Z%2F-1%2F%2F9ebd1ca70ae1104040f643eff271ae809e3a42f8d32055ab8258ea29bc0fabd6" alt="Image" width="24%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2 Mixture-of-Experts (MoE) layer.</div> </div>


lored quantization strategies and FP32 reduction to decrease communication volume while preserving convergence stability.

MegaScale-MoE is deployed in our datacenters to train MoE models for our products. Compared to the state-of-the-art open-source LLM training framework, Megatron-LM [46], MegaScale-MoE achieves up to  $ 1.88\times $ higher MFU (Model FLOPs Utilization) when training a 352B MoE model on 1,440 NVIDIA Hopper GPUs. With comprehensive communication optimizations, MegaScale-MoE powers large-scale training in our production, efficiently scaling to trillions of parameters and thousands of GPUs while saving millions of GPU hours.

## 2 Background

### 2.1 Mixture-of-Experts for Transformer

The Mixture of Experts (MoE) mechanism is an advanced approach designed to boost the performance of Transformer [49] models, which are increasingly pivotal in the realm of LLMs [2, 7, 16, 25]. It extends the Transformer architecture by integrating multiple expert networks within the feed-forward network (FFN) component. As illustrated in Figure 2, MoE models dynamically route input tokens to the most relevant experts based on their characteristics. This routing is managed by a trainable gating mechanism that selects the best-suited experts for each token. This architectural innovation enables MoE models to scale in capacity without a proportional increase in inference costs, as only a subset of experts is activated for each input.

### 2.2 Large-scale LLM Training

Training large language models at scale on tens of thousands of GPUs is a complex system engineering challenge that requires multiple systems techniques. To distribute the training workload, a combination of parallelism strategies such as data, tensor, and pipeline parallelism is necessary [17, 41, 46], as each

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_2/imgs/img_in_image_box_647_196_1070_470.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A09Z%2F-1%2F%2F7172c446e59857951136a18984c4ecff9ef3c036685a6b1ff9eeabc372470e15" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3 Different parallelism strategies for self-attention. "TP" denotes partitioning along the dimension of hidden size, while "SP" denotes partitioning along the dimension of sequence length.</div> </div>


approach has limitations that prevent relying on a single method for effective scaling.

Data parallelism uniformly distributes the training data across all devices, with each device replicating the model parameters and optimizer states. To synchronize the parameters after each training iteration, data parallelism performs an all-reduce communication operation. Zero Redundancy Optimizer (ZeRO) [38] improves over data parallelism by distributing model states across all participating devices. ZeRO unfolds across three progressive stages, each designed to increasingly conserve memory, though this comes with the trade-off of elevated communication.

Tensor parallelism distributes compute-intensive tensor operations over multiple devices, enabling parallel computation and significantly accelerating the training process. The specific partitioning strategy and the dependencies among operators within the model dictate that tensor parallelism may necessitate gathering split inputs (all-gather) or merging outputs (reduce-scatter). In LLM training, operators like LayerNorm and Dropout, though less compute-intensive, require substantial activation memory. To tackle this problem, a variant of tensor parallelism known as sequence parallelism [18] is proposed, which partitions these operators along the dimension of sequence length. For long-context training, several works [1, 14, 46] apply sequence parallelism or tensor parallelism to different operators in self-attention. Figure 3 illustrates the mainstream parallelism strategies for attention, namely tensor, sequence, and context parallelism (TP, SP, and CP), which we analyze in §3.1.

Pipeline parallelism enhances efficiency by dividing

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_3/imgs/img_in_image_box_147_201_589_441.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A10Z%2F-1%2F%2F7b97e3e441b836a622d534546401fdcea425e8131648145b043654381b451111" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4 Design space for large-scale MoE training.</div> </div>


model layers into stages that are processed on different devices, enabling pipelined execution. Each batch is split into several micro-batches for this purpose. To minimize pipeline bubbles, various scheduling strategies have been developed, e.g., GPipe [12], PipeDream 1F1B [31] and Interleaved 1F1B [32], etc. Megatron-LM adopts Interleaved 1F1B pipeline scheduling, further dividing each stage on one device into multiple virtual stages to reduce the pipeline bubble rate.

Expert parallelism is tailored for training MoE models by distributing experts across multiple devices, alleviating memory pressure and enabling parallel processing. To efficiently assign tokens to the appropriate experts and retrieve their outputs, all-to-all communication is typically employed.

## 3 Communication-Efficient Parallelism

With the rise of MoE models and the evolution of hardware compute capabilities, communication overhead has become increasingly critical in MoE training in production. In this section, we delve into the parallelism strategies employed to reduce communication volume and meet other training requirements, such as high GEMM (General Matrix Multiplication) efficiency.

Figure 4 shows the design space of parallelism strategies for large-scale MoE training, excluding the outermost data parallelism. We start with inter-node parallelism. Expert parallelism alleviates memory pressure from MoE models' large parameter size by distributing experts across nodes but incurs per-layer cross-node communication, harming training efficiency. Similarly, tensor parallelism's high communication overhead makes it more efficient to limit TP to a single node. Following prior work [17], we adopt pipeline parallelism to distribute model parameters,

Symbol Description
b micro-batch size
s sequence length
h hidden dimension size
n model parallelism (TP, SP, or EP) size
m the ratio between the number of query heads and that of key-value heads
k number of experts that each token is routed to

<div style="text-align: center;"><div style="text-align: center;">Table 1 Description of symbols.</div> </div>


reduce communication, and overlap communication of different micro-batches.

Prior large-scale MoE training systems, such as Megatron-LM [46] and DeepSpeed-MoE [40], incorporate tensor parallelism to scale up training by partitioning the model parameters within the node. However, in our practice, we observe two issues with this approach: (1) TP partitions the expert dimension, which negatively impacts GEMM efficiency; and (2) TP introduces significant communication overhead, which remains constant as the parallelism size increases, eventually causing communication to exceed computation on modern hardware.

To address these issues, we tailor parallelism strategies for MoE model components. For feed-forward networks (i.e., experts), we replace tensor parallelism with expert parallelism and use custom communication modes optimized for varying top-k and expert sizes, ensuring communication overhead stays lower than tensor parallelism. For other components, we apply sequence parallelism, partitioning along the sequence dimension instead of the batch dimension, allowing scaling without increasing global batch size. This also reduces communication on critical paths compared to tensor parallelism. The additional memory and DP communication overhead remain manageable due to the parameter asymmetry across components. We detail the rationale and analysis of this intra-node parallelism strategy in the following sections. Table 1 lists the key symbols.

### 3.1 Sequence Parallelism for Attention

Due to the inherent parallelizability of the expert components in MoE models, most prior work on MoE training [20, 40] focuses on optimizing expert parallelism, while data parallelism (DP) is typically applied to the non-MoE components such as attention. However, when scaling up MoE training, this approach proves insufficient due to the  $ n \times $ activation memory consumption. This issue arises because DP splits the batch dimension both across and within nodes. Compared to other intra-node parallelism strategies shown in Figure 4, applying DP to attention forces each GPU within a node to process one

micro-batch simultaneously, increasing the activation size by  $ 8\times $, which often results in out-of-memory issues.

To enable scalable MoE training, implementing intranode parallelism for the attention module is crucial. Tensor parallelism (TP) is commonly employed to parallelize attention operations within nodes. However, it introduces inevitable communication costs due to all-gathering and reduce-scattering activations along the critical path. With the increasing gap between computational FLOPs and communication bandwidth, we find that the TP communication overhead can even surpass the computation time of self-attention. This communication-dominated bottleneck limits the ability to overlap communication and computation, ultimately reducing training efficiency.

We adopt sequence parallelism (SP), as proposed in DeepSpeed-Ulysses [14], to scale MoE training and effectively reduce communication along the critical path. SP is commonly used in long-context training to address memory challenges associated with long inputs. We find it also works well in large-scale MoE training. First, it significantly reduces communication overhead compared to TP, especially when using grouped-query attention [4]. Second, while it introduces some parameter redundancy and increased communication overhead during parameter synchronization, the unique characteristics of MoE models make these trade-offs manageable and acceptable.

Communication efficiency. When utilizing TP, the communication volume in attention is

 $$ 2bsh(n-1)/n. $$ 

With SP, the communication volume decreases to

 $$ 2bsh(n-1)/n\times(2+2/m)/n, $$ 

where m represents the ratio between the number of query heads and that of key-value heads. Assuming the model is trained on a NVIDIA Hopper GPU workstation with an NVLink domain of size 8, the communication latency for sequence parallel attention can be reduced to about one-fourth of that required by tensor-parallel attention.

Data communication & memory overhead. A notable difference between SP and TP attention is how parameters are distributed across devices: TP shards the attention weights, while SP replicates them. This raises the concern about the potential increase in communication overhead for synchronizing gradients and parameters. Counterintuitively, given the intra- and

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_4/imgs/img_in_chart_box_665_211_1041_449.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A11Z%2F-1%2F%2F27ed95df6658ac45a39a4b2cabb83efa706b5855e73d06b334b271a1fdf7fd29" alt="Image" width="30%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//56111a81-ed47-4a64-b7b4-f61cdb514c67/markdown_4/imgs/img_in_image_box_656_463_1035_528.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A11Z%2F-1%2F%2F7ce72440d727fa05e493d098db746020de66fdbc5490ef5ab937147f1ead2356" alt="Image" width="30%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Overlapping in hierarchical communication.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5 Hierarchical communication for parameter synchronization in SP attention.</div> </div>


inter-node bandwidth asymmetry and the adoption of hierarchical communication operations in modern communication libraries [33] as shown in Figure 5 and analyzed in Appendix A.1, although SP attention requires synchronization of  $ n \times $ more parameters compared to TP attention, the difference in communication overhead is minimal in practical scenarios.

On the other hand, the additional GPU memory consumption introduced by SP attention is minimal in MoE training. For large-scale MoE models with tens to hundreds of experts, the majority of GPU memory is consumed by the expert parameters. Our experiments, detailed in §6.2, confirm that the extra parameter synchronization and memory overhead of SP attention remain manageable.

Balanced vs. imbalanced. In addition to the Ulysses-style SP attention, we also explored other forms, including context parallelism (CP) [1], which partitions all activations along the sequence dimension. CP attention, however, faces workload imbalance due to causal masking in attention, as each token only attends to previous tokens. To mitigate this, we attempted the zigzag strategy by grouping the head and tail partitions of the sequence on the same GPU, although achieving perfect balance remains challenging. Consequently, in large-scale training, the entire training process is often constrained by the most imbalanced data batch. Moreover, this imbalance disturbs the training pipeline, thereby reducing overall training efficiency.

[b, s/n, h] [bsk/n, h] [e, h] [e, h] [e, h] [e, h] [bsk/n, h] [b, s/n, h]
→Scatter1→A⊥-to-A⊥→Scatter2→FFN→Gather2→A⊥-to-A⊥→Gather1→
(a) Typical EP implementation.
[b, s/n, h] [b, s, h] [e, h] [e, h] [b, s, h] [b, s/n, h]
→A⊥-Gather→Scatter & Drop→FFN→Fill & Gather→Reduce-Scatter→

<div style="text-align: center;"><div style="text-align: center;">(b) EP implementation in MegaScale-MoE when top-k > n.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6 Communication-efficient expert parallelism. e represents the number of tokens routed to the worker.</div> </div>


### 3.2 Expert Parallelism for Feed-forward Network

In the choice of parallelism strategies for the feed-forward network component, expert parallelism (EP) consistently outperforms tensor parallelism. TP partitions the hidden dimension of each expert, reducing GEMM efficiency, whereas EP maintains full expert computation on each device. Theoretically, the communication cost for EP is

 $$ 2k/n\times bsh(n-1)/n, $$ 

 $$ 2bsh(n-1)/n. $$ 

while for TP it is

Although their relative efficiency depends on the ratio  $ k/n $, we design an adaptive communication strategy for different top-k values to minimize the communication volume of EP.

Efficient communication pattern. Figure 6 compares the typical EP implementation with MegaScale-MoE's approach. The standard EP implementation requires two all-to-all communications for token dispatch and aggregation. Additionally, a scatter operation may be required before sending and after receiving tokens to ensure that tokens assigned to the same expert reside in a contiguous memory space.

When the top-k value exceeds n, we replace traditional all-to-all communication with all-gather and reduce-scatter. First, an all-gather operation collects tokens from all workers. Then, a local scatter operation discards unneeded tokens, retaining only those required by the experts on the current worker. After expert computation, the tokens are assembled into a complete tensor. This approach enables a gather operation before communication, followed by a reduce-scatter to produce the final result, ensuring that EP's communication overhead remains equal to or lower than TP's.

In practical training, all-to-all communication is less efficient than all-gather and reduce-scatter, as it requires each worker to communicate with all others,

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_0/imgs/img_in_chart_box_694_197_1003_371.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A07Z%2F-1%2F%2F141524afca51acd3b21ea3008b211695edce7bbd42d7526de1d61f632108a106" alt="Image" width="25%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7 Comparison of AG, RS, and A2A for token dispatch.</div> </div>


whereas all-gather and reduce-scatter follow a ring-based communication pattern with only neighboring workers. As shown in Figure 7, the communication time for these three operations in Mixtral-8×7B reveals that when top-k > 6, the all-gather-based EP implementation is more efficient.

Efficient operators. Instead of using torch.scatter_add and torch.gather for tensor scattering and gathering like Megatron-LM, we develop efficient scatter and gather operators directly using CUDA. Based on the token routing results, we pre-calculate the mapping from each row of the input tensor (representing a token) to the corresponding row in the output tensor. The scatter and gather operators then perform data transfers efficiently according to this mapping.

Load balance. A well-known challenge in MoE model training is load balancing across experts [20, 24]. To address this, we use auxiliary loss and token dropping to balance the workload across GPUs within each node. Similar to DeepSeek-V2 [24], we treat the experts placed on the same GPU as a group and calculate the balance loss and computational capacity for each device rather than for each individual expert.

## 4 Communication-computation Overlap

After optimizing parallelism strategies to minimize communication volume, we further reduce the communication overhead to nearly zero using comprehensive communication-computation overlapping techniques. Training large models involves integrating various techniques, which increases the complexity of communication overlap. For instance, at any given moment, the device might concurrently handle computation and communication kernels, overlap PP and DP communications, and manage data transfers between the device and host. Existing frameworks like MegatronLM assemble attention and FFN modules into MoE layers and rely on the torch.autograd package for

backward propagation, which limits the flexibility of communication overlap. In contrast, MegaScale-MoE decomposes the attention and FFN modules of each MoE layer into operators that run as GPU kernels, enabling fine-grained communication overlap through flexible scheduling.

### 4.1 Inter-operator Overlap

We overlap communication operators with independent computation operators by executing them asynchronously on different CUDA streams. To achieve optimal performance during the training process, we adopt a specifically hand-tailored, holistic scheduling strategy.

Holistic scheduling. From the caller's perspective, we implement a unified macro module to execute the entire MoE layer's forward and backward passes, thereby expanding our scheduling flexibility. For instance, during the backward pass, various communication operators can be overlapped with dependency-free computations, such as activation recomputation, to improve efficiency. From the runtime perspective, a key challenge is efficiently managing concurrent communication tasks by resolving resource conflicts to prevent blocking and maximize throughput. This requires careful coordination, such as determining the number of SMs allocated to each communication operator, to minimize interference and optimize overall throughput.

Selective activation rematerialization. The holistic scheduling strategy also helps reduce memory usage without compromising training speed. Compared to dense models with equivalent computational requirements, MoE models exert significantly higher memory pressure during training due to their parameter count being several times larger. In addition to employing ZeRO optimizations  $ [38] $ to eliminate redundant optimizer states across DP groups, we further optimize memory usage through selective activation rematerialization. This approach reduces activation memory requirements by re-performing computation and communication operators that can be overlapped with other necessary operators.

Figure 8a illustrates the forward pass of a Mixtral [16] MoE layer and highlights key activations produced during this process. MegaScale-MoE strategically retains activations that are computationally expensive to recompute, while recalculating others generated by memory-intensive operations or communication operations. This minimizes dependencies on backward computation, enabling rematerialization operations

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_1/imgs/img_in_image_box_667_198_1040_563.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A08Z%2F-1%2F%2Fd004027adb955ac0608bf4cf0daa991f79eee210dcc3f910a34d17776240a1c5" alt="Image" width="30%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Forward pass of a MoE layer.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_1/imgs/img_in_image_box_663_589_1044_704.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A08Z%2F-1%2F%2Fef24ba11fecc8c62829ff934ec97dbfc4395524ef866d314bffab3d2f4709a8c" alt="Image" width="31%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Backward pass snippet with activation rematerialization. Figure 8 Selective activation rematerialization.</div> </div>


to overlap with other computations and communications, avoiding delays in the critical path. For example, as shown in Figure 8b, the backward pass of the GroupedGEMM operator for FC2 requires the activation  $ fc2\_in $ and the gradient of  $ fc2\_out $ (denoted as  $ \Delta f_{c2\_out} $) as inputs. MegaScale-MoE recomputes  $ fc2\_in $ and overlaps this operator with gradient communication (i.e., all-gather for  $ \Delta f_{fn\_out} $). Similarly,  $ ffn\_in $ is obtained through re-performing RMSNorm and all-gather, with these operators hidden within the preceding communication and the FC2 GroupedGEMM, respectively. MegaScale-MoE also places the weighted sum of  $ ffn\_out $ immediately after the SwiGLU [43] activation function to eliminate the need to store  $ ffn\_out $. This reordering ensures computational consistency by avoiding operators that cross non-linear boundaries.

Our analysis in Appendix A.2 and experiments in §6.2 show that MegaScale-MoE reduces the activation memory by  $ \sim 50\% $ while maintaining the same training speed.

### 4.2 Intra-operator Overlap

Although inter-operator overlap effectively hides communication latency, squeezing all bubbles in the execution timeline remains non-trivial—especially in the forward pass, where no rematerialization or gradient computation operators exist to overlap with communication. Some forward operators directly depend

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_2/imgs/img_in_image_box_144_194_1025_458.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A10Z%2F-1%2F%2F0f24a8795e9b3067486d886012cb8aa557770df79a2551b3125b54e8ad401627" alt="Image" width="71%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Fine-grained overlap of A2A+GEMM. (c) Fine-grained overlap of AG+Scatter+GroupedGEMM.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9 Fine-grained intra-operator communication-computation overlap.</div> </div>


on communication, such as token dispatch for expert computation, making overlap impossible unless another micro-batch is introduced, which increases memory pressure.

A widely adopted solution [17, 48, 50] is to decompose operators into smaller parallel ones to enable pipelining by executing them on separate CUDA streams. However, this approach introduces non-negligible overhead: (i) complex stream control, involving host interference and causing random bubbles due to the non-deterministic feature of CPU control; (ii) imperfect tail computation, increasing overall computation latency.

To address the above issues, we use intra-operator overlap to exploit the parallelism for communication and computation operators with direct dependency. The core idea is to fuse these operators and break down the workloads into tiles. Following prior work  $ [5, 15, 51, 53] $, we implement barriers in device memory between communication and computation operators. These barriers allow fine-grained notifications between computation and communication at the tile level. Additionally, as the barriers reside in device memory, they eliminate the need for host interference, enabling further performance improvements. We implement two types of kernels, overlapping with GEMMs and overlapping with MoE GroupedGEMMs, for the attention and FFN modules, respectively.

Overlapping with GEMMs. We first introduce the intra-operator communication-computation overlap for GEMM kernels. Specifically, we implement all-to-all(A2A)+GEMM and GEMM+A2A kernels for Output and QKV Projections in SP attention, respectively, where X+Y means Y executed after X. Figure 9 shows the data flow and overlapping pattern in A2A+GEMM. The GEMM on local data and communication for remote data starts simultaneously. We leverage dedicated GPU copy engines for data transfer, ensuring that all SMs (streaming multiprocessors) are fully utilized for computation. Once a remote data tile arrives at local memory, a signal notifies the GEMM kernel to continue its computation on the arrived tile. For GEMM+A2A, the all-to-all operation is fused into the GEMM kernel. Each tile of GEMM computation ends with a remote data transfer that writes the output data tile to remote ranks. We also implement all-gather+GEMM and GEMM+reduce-scatter kernels for tensor parallelism, which are similar to A2A+GEMM and GEMM+A2A.

For A2A+GEMM and GEMM+A2A, we allocate a small number of SMs for communication as all-to-all is more complex than all-gather and reduce-scatter. The number of SMs for communication is tuned to make communication and computation exhibit similar latency. Moreover, multiple ranks may simultaneously read from or write to the same device, potentially causing contention in NVLink. To mitigate this, we apply swizzling [5, 51, 53] to reorder tile communication and computation so that the arrival of communication tiles aligns with the pace of computation tiles.

Overlapping with GroupedGEMMs For expert parallelism with token dispatch and combine, we aim to overlap communication with GroupedGEMMs. We implement two types of overlapping kernels: all-gather+scatter+GroupedGEMM and GroupedGEMM+gather+reduce-scatter. Unlike the overlapping techniques for GEMM kernels, MoE GroupedGEMMs require token shuffling (scatter/gather). As a result, each computation tile may depend on tokens from multiple ranks. To effectively overlap computation with communication, we sort the token order to minimize the number of dependent ranks for each computation tile. Additionally, since

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_3/imgs/img_in_image_box_163_202_562_382.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A11Z%2F-1%2F%2F9a3eb6a72cf2e8474156b9b33c8b4b5357914bb51735b4b6fc4afb92556019eb" alt="Image" width="32%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10 DP communication compression.</div> </div>


each tile has its own dependencies, the signal control for each tile varies depending on the MoE routing, which is determined dynamically.

In detail, for AG+scatter+GroupedGEMM, we re-order tokens along the sequence dimension based on their routed expert index. Then, for each expert, we sort the routed tokens according to their source rank index. Finally, we slice the sorted sequence into blocks and perform GroupedGEMM using a sequence of computation tiles. Specifically, as shown in Figure 9c, we fuse the local scatter into the kernel by selecting rows of input data based on the index mapping. The GroupedGEMM computation for each expert is divided into tiles, with each tile depending on only a subset or even a single source rank. This reduces the overall waiting time for each computation block, avoids redundant loading of expert parameters, and improves the overlap between computation and communication tiles.

## 5 Communication Compression

We further reduce communication overhead by applying communication compression. To maintain convergence stability, mixed-precision training frameworks typically transfer tensors awaiting reduction in higher precision, such as FP32, to ensure more accurate accumulation. A common example of this is gradient reduce-scatter in data parallelism.

DP communication compression. As MoE model parameters increase, so does the communication overhead for parameter and gradient synchronization in data parallelism. Prior work has explored gradient compression to mitigate this cost. In our BF16 mixed-precision training, we carefully apply FP32-to-BF16 precision reduction for gradient synchronization, balancing efficiency and convergence stability.

Specifically, as shown in Figure 10, we retain the main gradients in FP32 during local gradient accumulation in pipeline parallelism. After each model stage completes accumulation, instead of relying solely on reduce-scatter for gradient synchronization, we cast



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Name</td><td style='text-align: center; word-wrap: break-word;'>#layers</td><td style='text-align: center; word-wrap: break-word;'>h</td><td style='text-align: center; word-wrap: break-word;'>#heads</td><td style='text-align: center; word-wrap: break-word;'>m</td><td style='text-align: center; word-wrap: break-word;'>$ h_{ffn} $</td><td style='text-align: center; word-wrap: break-word;'>#experts</td><td style='text-align: center; word-wrap: break-word;'>top-k</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Internal-352B</td><td style='text-align: center; word-wrap: break-word;'>60</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>14336</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mixtral-8×7B</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>14336</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mixtral-8×22B</td><td style='text-align: center; word-wrap: break-word;'>56</td><td style='text-align: center; word-wrap: break-word;'>6144</td><td style='text-align: center; word-wrap: break-word;'>48</td><td style='text-align: center; word-wrap: break-word;'>6</td><td style='text-align: center; word-wrap: break-word;'>16384</td><td style='text-align: center; word-wrap: break-word;'>8</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Hunyuan-Large</td><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>6400</td><td style='text-align: center; word-wrap: break-word;'>80</td><td style='text-align: center; word-wrap: break-word;'>10</td><td style='text-align: center; word-wrap: break-word;'>18304</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Phi-3.5-MoE</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>4096</td><td style='text-align: center; word-wrap: break-word;'>32</td><td style='text-align: center; word-wrap: break-word;'>4</td><td style='text-align: center; word-wrap: break-word;'>6400</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeekMoE</td><td style='text-align: center; word-wrap: break-word;'>28</td><td style='text-align: center; word-wrap: break-word;'>2048</td><td style='text-align: center; word-wrap: break-word;'>16</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1408</td><td style='text-align: center; word-wrap: break-word;'>64</td><td style='text-align: center; word-wrap: break-word;'>6</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 2 Model configurations in evaluation.</div> </div>


gradients to BF16 and perform all-to-all communication within the data parallel group to gather the required gradient shards, which are then locally aggregated in FP32. Our results show that this approach introduces negligible precision loss compared to directly performing reduce-scatter with FP32, while reducing gradient communication overhead by 50%.

This approach minimizes risk for two key reasons. First, it performs a one-time conversion of accumulated gradients to BF16 during communication, while the local gradient accumulation is maintained in FP32 precision. Second, instead of using ring-style reduce for BF16 gradient communication, it employs all-to-all communication, with the final reduction computed using FP32 summation. This design prevents precision loss that could arise from repeated accumulation of BF16 values in ring-based reductions.

We observe that casting large gradients and performing all-to-all communication increases peak memory consumption, potentially causing out-of-memory errors. To mitigate this, we develop a memory-efficient operator that in-places BF16 gradients into half of the FP32 input buffer while using the remaining half as the output buffer for BF16 all-to-all communication, preventing peak memory growth.

Communication compression for FP8 training. In low-precision FP8 training, the proportion of communication time increases due to reduced computation time. To mitigate communication overhead, we explore compressing communication volume using FP8 precision with appropriate quantization techniques. Currently, we apply communication compression in FP8 MoE training with tensor parallelism, focusing on reduction scenarios prone to overflow or underflow. For example, we adopt the E4M3 format (4-bit exponent and 3-bit mantissa) for all tensors. Similar to DP reduce-scatter compression, we replace BF16 TP reduce-scatter with FP8 all-to-all in forward propagation and perform reduction in FP32 precision. In the corresponding backward propagation, we apply FP8 all-gather for gradients. Notably, simply reducing precision leads to loss misalignment with BF16 training. To mitigate this, we apply per-token activation quantization for forward communication and



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>System</td><td style='text-align: center; word-wrap: break-word;'>#GPUs</td><td style='text-align: center; word-wrap: break-word;'>Iteration Time (s)</td><td style='text-align: center; word-wrap: break-word;'>Throughput (tokens/s)</td><td style='text-align: center; word-wrap: break-word;'>Training Time for 1T Tokens (days)</td></tr><tr><td rowspan="5">Megatron-LM</td><td style='text-align: center; word-wrap: break-word;'>240</td><td style='text-align: center; word-wrap: break-word;'>39.94</td><td style='text-align: center; word-wrap: break-word;'>151.1k</td><td style='text-align: center; word-wrap: break-word;'>76.61</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>480</td><td style='text-align: center; word-wrap: break-word;'>19.56</td><td style='text-align: center; word-wrap: break-word;'>301.1k</td><td style='text-align: center; word-wrap: break-word;'>38.38</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>720</td><td style='text-align: center; word-wrap: break-word;'>13.70</td><td style='text-align: center; word-wrap: break-word;'>430.5k</td><td style='text-align: center; word-wrap: break-word;'>26.88</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>960</td><td style='text-align: center; word-wrap: break-word;'>10.82</td><td style='text-align: center; word-wrap: break-word;'>550.2k</td><td style='text-align: center; word-wrap: break-word;'>21.23</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1440</td><td style='text-align: center; word-wrap: break-word;'>7.90</td><td style='text-align: center; word-wrap: break-word;'>746.6k</td><td style='text-align: center; word-wrap: break-word;'>15.50</td></tr><tr><td rowspan="5">MegaScale-MoE</td><td style='text-align: center; word-wrap: break-word;'>240</td><td style='text-align: center; word-wrap: break-word;'>21.61</td><td style='text-align: center; word-wrap: break-word;'>272.9k ( $ 1.81\times $)</td><td style='text-align: center; word-wrap: break-word;'>42.41</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>480</td><td style='text-align: center; word-wrap: break-word;'>11.83</td><td style='text-align: center; word-wrap: break-word;'>498.6k ( $ 1.65\times $)</td><td style='text-align: center; word-wrap: break-word;'>23.21</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>720</td><td style='text-align: center; word-wrap: break-word;'>7.97</td><td style='text-align: center; word-wrap: break-word;'>740.1k ( $ 1.72\times $)</td><td style='text-align: center; word-wrap: break-word;'>15.64</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>960</td><td style='text-align: center; word-wrap: break-word;'>6.12</td><td style='text-align: center; word-wrap: break-word;'>963.8k ( $ 1.77\times $)</td><td style='text-align: center; word-wrap: break-word;'>12.01</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1440</td><td style='text-align: center; word-wrap: break-word;'>4.19</td><td style='text-align: center; word-wrap: break-word;'>1407.7k ( $ 1.88\times $)</td><td style='text-align: center; word-wrap: break-word;'>8.22</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 3 Strong-scaling training performance for the 352B MoE model on NVIDIA H800 GPUs. The number in parentheses in the throughput column represents the speedup of MegaScale-MoE compared to Megatron-LM.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_4/imgs/img_in_chart_box_181_495_546_645.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A12Z%2F-1%2F%2F93885251a12198ebb02248739c967aa5741a0ff489db1588c8f6fb36a54d879d" alt="Image" width="29%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 11 Weak-scaling training performance for the 352B MoE model on NVIDIA H800 GPUs.</div> </div>


## 6 Evaluation

per-channel quantization for backward communication. In backward propagation, we further group quantization along the token dimension using a small group size (e.g., 128).

In this section, we present a comprehensive evaluation of MegaScale-MoE, covering overall training performance ( $ \S6.1 $), ablation studies of MegaScale-MoE's key optimizations ( $ \S6.2 $), and the effectiveness of the precision-communication co-design ( $ \S6.3 $). Table 2 lists the configurations of the MoE models used in our evaluation, detailing hidden size (h), FFN intermediate size ( $ h_{ffn} $), number of experts, and top-k values. The evaluation is conducted on NVIDIA H800 GPUs unless otherwise specified, with the specifications provided in Table 4.

### 6.1 Training Performance

MegaScale-MoE is built on top of Megatron-LM [46], a state-of-the-art open-source LLM training system that supports 3D parallelism strategies and is continuously updated to incorporate the latest optimizations from the community. Our evaluation uses the Megatron-LM on GitHub [30] with commit hash f1f03922, selected for its stability at the commencement of our experiments months ago. For fair comparison, we use the same global batch size for Megatron-LM and MegaScale-MoE and choose the optimal parallelism configurations for the two systems, re-

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_4/imgs/img_in_chart_box_635_200_856_334.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A12Z%2F-1%2F%2F16d81396bb1f215d0d54a86914199254513dd7f9d489e663b8c7a5a288de0d57" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Iteration time breakdown.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//04823370-34cf-452f-925d-59562473eb12/markdown_4/imgs/img_in_chart_box_853_200_1075_347.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A12Z%2F-1%2F%2Fd69ca03d435008e91ee2f7eba99d29239b7221374a74e59d9b6d8cfc0a8a749b" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12 Performance breakdown of training Mixtral-8×7B on different GPUs.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td rowspan="2">GPU</td><td rowspan="2">Compute Cap-ability (TFLOPS)</td><td colspan="2">Memory Spec.</td><td style='text-align: center; word-wrap: break-word;'>NVLink</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Cap. (GB)</td><td style='text-align: center; word-wrap: break-word;'>Bw. (TB/s)</td><td style='text-align: center; word-wrap: break-word;'>Bw. (GB/s)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>H800</td><td style='text-align: center; word-wrap: break-word;'>989</td><td style='text-align: center; word-wrap: break-word;'>80</td><td style='text-align: center; word-wrap: break-word;'>3.4</td><td style='text-align: center; word-wrap: break-word;'>400</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>A100</td><td style='text-align: center; word-wrap: break-word;'>312</td><td style='text-align: center; word-wrap: break-word;'>80</td><td style='text-align: center; word-wrap: break-word;'>2.0</td><td style='text-align: center; word-wrap: break-word;'>600</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>H20</td><td style='text-align: center; word-wrap: break-word;'>148</td><td style='text-align: center; word-wrap: break-word;'>96</td><td style='text-align: center; word-wrap: break-word;'>4.0</td><td style='text-align: center; word-wrap: break-word;'>900</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 4 Specifications of different NVIDIA GPUs.</div> </div>


spectively. Specifically, MegaScale-MoE employs SP attention and EP within each node, while MegatronLM adopts TP within each node, with both systems configured with a PP size of 15. Sequence length is 8,192 and vocabulary size is 65,536.

Scalability. Table 3 compares the strong-scaling training performance of Megatron-LM and MegaScale-MoE on the 352B MoE model. We scale the number of GPUs while keeping the global batch size fixed at 720. Across all settings, MegaScale-MoE achieves 1.65–1.88× speedups over Megatron-LM. As the number of GPUs increases, the MFU (Model FLOPs Utilization) of MegaScale-MoE declines from 32.48% to 27.89%. This is expected, as the batch size is fixed and the number of micro-batches for each pipeline decreases with more GPUs, leading to more bubbles.

Figure 11 presents the weak-scaling training performance of Megatron-LM and MegaScale-MoE on the same model. We scale the global batch size from 360 to 1,080 in proportion to the number of GPUs (from 480 to 1,440). MegaScale-MoE achieves a 1.74-1.79× training throughput compared to Megatron-LM. As the scale increases, Megatron-LM's throughput drops by 2.74% due to increased communication overhead, whereas MegaScale-MoE exhibits near-linear scalability, benefiting from comprehensive communication overlap.

Performance breakdown on different GPUs. We conduct a deep dive into MegaScale-MoE to further understand the performance of training a MoE model in production environments. We train Mixtral-8×7B on 32 NVIDIA H800, H20, and A100 GPUs, respectively. The specifications of GPUs we used are listed in Table 4. We set the DP size as four, the TP size as eight for Megatron-LM, and the SP and EP size

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_0/imgs/img_in_chart_box_184_195_539_342.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A20Z%2F-1%2F%2F7723bde3a5d79790f25234d74514b71298b0274b7abeb9f35b985119353d39ed" alt="Image" width="29%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 13 Parallelism efficiency for different models.</div> </div>


as eight for MegaScale-MoE. As shown in Figure 12b, across the four kinds of GPUs, MegaScale-MoE consistently outperforms Megatron-LM by up to  $ 1.58\times $ in MFU. Figure 12a demonstrates the iteration time breakdown of Megatron-LM and MegaScale-MoE. Exposed communication time represents the communication time that is not overlapped with computation operations. FlashAttention and GEMMs are the operations we count when calculating MFU. The performance gain primarily results from MegaScale-MoE's communication-efficient parallelism strategies and fine-grained overlapped communication.

Note that the MFU value decreases as GPU compute capability increases. This is because, unlike dense models, MoE models involve many memory-intensive operations like routing, local scatter, and gather, which remain time-consuming since memory bandwidth does not scale as quickly as compute capabilities. Additionally, GEMM efficiency declines with increasing compute capability, as it also relies on memory loading, constrained by memory bandwidth.

### 6.2 Ablation Study

Parallelism strategy. We first compare the training efficiency under various intra-node parallelism strategies using a single node with eight NVIDIA H800-SXM GPUs. We denote parallelism strategies as  $ X+Y $, where X represents the parallelism strategy for attention, and Y corresponds to that for experts. The available parallelism strategies for attention include TP and our SP, whereas for experts, the choices are TP and EP. To isolate the performance benefits of optimized parallelism, we disable other system optimizations.

We measure the training MFU of one internal and five open-source MoE models with diverse model configurations as listed in Table 2. The global batch size is set to 32, and we adjust the number of layers for each model to fit within the GPU memory. Figure 13 shows that MegaScale-MoE's parallelism strategy, SP+EP, consistently outperforms the other three parallelism strategies, achieving 14.9%-32.9% higher MFU compared to TP+TP. The performance gains are attributed to two main factors. First, as discussed

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_0/imgs/img_in_chart_box_630_201_856_352.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A21Z%2F-1%2F%2F6ac4cd94df6c848d00a0b43f23a235c4d0cd781e3d628c2f7a6994388095617b" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) DP=4.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_0/imgs/img_in_chart_box_856_200_1082_352.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A21Z%2F-1%2F%2F8929d3a95480bb9f1a543ffdd7958cbc657d5f4d8e123fb9a91ea483e4d551fc" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) DP=8.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 14 Parameter synchronization time under SP and TP attention.</div> </div>


in §3, SP and EP effectively reduce the communication volume compared to TP, thereby decreasing communication overhead. Second, TP partitions the FFN module along the intermediate size dimension, which results in lower GEMM efficiency.

To provide a more comprehensive evaluation of the parallelism strategy, we also report the additional overhead introduced by the replicated attention parameters in SP. In terms of memory usage, SP incurs a 1.2%–5.4% higher memory footprint compared to TP, requiring 1.7%–8.1% more memory to store parameters, gradients, and optimizer states across all seven models. This overhead is manageable considering the significant performance gains achieved by SP.

For the parameter synchronization time, we follow large-scale training setups and set the size of the TP or SP to 8, effectively parallelizing each layer within a single node. The attention parameter size on each GPU is varied from 384 MB to 1536 MB, while the FFN parameter size is fixed at 10 GB per GPU, reflecting typical real-world training setups. We run MegaScale-MoE with SP and TP attention, using 4 and 8 DP groups, which correspond to a total of 32 and 64 GPUs, respectively. Figure 14 shows that the synchronization times for SP and TP attention are consistently comparable, differing by only 0.3%–3.1%. This aligns with our hypothesis that SP and TP would exhibit similar performance characteristics in DP communication latency.

Intra-operator communication overlap. We then measure the duration of four key communication and the corresponding computation operators in the forward pass: (i) QKV Projection paired with all-to-all, (ii) all-to-all with Output Projection, (iii) all-gather with scatter and GroupedGEMM, and (iv) GroupedGEMM with gather and reduce-scatter, as depicted in Figure 8. Figure 15 demonstrates that across all six models, MegaScale-MoE achieves a  $ 1.2-4.7\times $ reduction in the combined time of communication and computation operators compared

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_141_200_376_393.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A22Z%2F-1%2F%2Fa1889584400b03935df12d2ac1c79b98323266117a276c394269e946276251fd" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_376_211_611_393.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A22Z%2F-1%2F%2F054338924b8ffbb056caac5bc76fe123d7f573352a511060f13c6d13572f16b8" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_620_217_846_390.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A22Z%2F-1%2F%2Ff1ed1fecd1a01bae55568f3eb2b63315bd7a5b4a4aa200e7bd67e4c9cc65ed59" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_856_219_1080_392.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A22Z%2F-1%2F%2F8e68d749c5f4d57c35c19149d08b0fdaecc7fd45553442fe45240121ea78286d" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 15 Overlapped communication-computation time vs. non-overlapped time of each layer. M1-M6 represent the six models listed from top to bottom in Table 2; A2A, AG, and RS refer to all-to-all, all-gather, and reduce-scatter, respectively.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_143_490_364_649.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A23Z%2F-1%2F%2F59112f21468b4b39393d0ea19b1cf74f322c7228fa132395d3c0c26ef02ae1b2" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_356_490_589_650.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A23Z%2F-1%2F%2Feac892cbdd9b68f6215c8044c86dd86bca4c523c13ff35d21eb3e6cd99a80ced" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 16 Ablation study of selective activation remate-rialization (SAR).</div> </div>


to the baseline lacking fine-grained overlap. And MegaScale-MoE reduces the training iteration time by 7.1%-12.9% due to intra-operator communication-computation overlap.

Selective activation rematerialization. We compare MegaScale-MoE to a baseline that disables selective activation rematerialization (No SAR), which stores all activations in GPU memory during training. We evaluate both methods by training Mixtral-8×7B and Mixtral-8×22B on 128 NVIDIA H800 GPUs. Figure 16 shows the memory usage breakdown and the training MFU. Compared to No SAR, MegaScale-MoE reduces activation memory consumption by 45.5% and 57.2% for the two models, respectively, resulting in overall memory reductions of 21.3% and 35%, while maintaining the training performance difference within 0.5%.

##### Data parallelism communication compression. We

Data.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_669_488_1034_624.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A23Z%2F-1%2F%2F7d42c3ea0d76d2aa9e37f4b3f82ed6e5290ad3b8ce964711c36e3116e0c76df7" alt="Image" width="29%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 17 The training loss curve of MegaScale-MoE with DP communication compression.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_627_692_847_842.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A24Z%2F-1%2F%2Fe9c165099f08308ee4d2ac6af552c5f222f63586f199d88eb489af1045df5e36" alt="Image" width="17%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Training from scratch (35B).</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_1/imgs/img_in_chart_box_850_696_1074_842.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A24Z%2F-1%2F%2Fdd48f67fdcbe91dc4b9bfa5f87cf1a2f12537f167880fc67bf862367a5596c7e" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Training from checkpoints (176B).</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 18 The loss curve of MegaScale-MoE in FP8 and BF16.</div> </div>


### 6.3 Model Convergence

We evaluate model convergence with MegaScale-MoE. Figure 18 demonstrates the loss curves of training a 35B MoE model from scratch and continuing training a 176B MoE model from a checkpoint, with results shown for both BF16 and FP8 precision. MegaScale-MoE ensures stable convergence and consistent training loss across BF16 and FP8 formats.

## 7 Experience

In this section, we describe our deployment and operational experience of MegaScale-MoE.

Deployment experience. MegaScale-MoE has been deployed in our production environment and is responsible for the majority of large-scale MoE training tasks within our company. It enables the training of models with trillions of parameters, supports single training jobs scaling beyond 10,000 GPUs, with individual training tasks running for several months. By combining the aforementioned techniques, MegaScale

MoE minimizes idle communication time and optimizes memory usage in MoE training without compromising model performance, ultimately saving millions of GPU hours in large-scale MoE training. Figure 19 shows the model convergence from a real production run, which trains a proprietary MoE model with 200B parameters, 20B activated for each token. This run uses over 10,000 GPUs and lasts for months. The loss continues to converge with a stable training process.

Beyond ensuring training convergence, we introduce additional engineering optimizations. Existing FP8 training implementations [23, 48] store model parameters in BF16, requiring frequent FP8 conversion for GEMM computations, adding casting and transpose overhead. To address this, we use a multi-precision optimizer to store model parameters directly in FP8, while keeping main parameters in FP32 with separate buffers for different data types. This lowers memory consumption and halves parameter all-gather communication in data parallelism.

FP8 training. We have made extensive efforts to maintain the convergence stability of FP8 training. For example, we observe that the SwiGLU operator significantly expands the numerical range. To address this, we replace per-tensor quantization with higher-precision per-token quantization  $ (1 \times h) $. Additionally, since multiplying SwiGLU with the gating weight further amplifies the dynamic numerical range, we shift the gating weight multiplication back to after the FC2 output, reducing quantization errors.

Scale up. When training MoE models, an intriguing engineering question arises: can we indefinitely scale the training size by increasing model parameters without raising computational load? This approach is impractical in tensor parallelism, as scaling up the model necessitates a higher TP degree to accommodate additional parameters. While increased TP reduces per-GPU computation, the communication overhead remains constant, as shown in Formula 1 and 4, leading to progressively longer communication times and reduced training efficiency. In other words, TP has inherent scalability limitations and often relies on high-speed intra-node links to mitigate communication delays.

In contrast, when scaling training with SP and EP, the communication volume decreases as the parallel size n increases, as shown in Formula 2 and 3. This implies that, in theory, this parallelism strategy can scale to significantly larger sizes. However, in practical hierarchical infrastructures, a critical challenge emerges: can this approach maintain training

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//65c94d03-bc99-40e2-a425-c0283dbe0bd3/markdown_2/imgs/img_in_chart_box_632_197_1077_362.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A10%3A26Z%2F-1%2F%2F319ab23ba2d11e91571b657e8877e4692b353de1c2b415cdbca759b19cc6d3b3" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 19 The normalized training loss curve of a real production run on more than 10,000 GPUs for months, training a MoE model with 20B activated and 200B total parameters on multi-trillion tokens. Different colors indicate training restarts.</div> </div>


efficiency when scaling beyond the NVLink domain, where bandwidth drops to RDMA levels?

Formally, for a SwiGLU structure incorporating a MoE mechanism, the ratio R between computation time and communication time is defined as:

 $$  comm\_{t}ime=\frac{2k\times bsh(n-1)/n/n}{bandwidth}, $$ 

 $$  comp\_{t}ime=\frac{3k\times bsh\times h_{ffn}/n}{peak}. $$ 

 $$ R=\frac{comp\_{t}ime}{comm\_{t}ime} $$ 

 $$ =3/2\times h_{f f n}\times\frac{b a n d w i d t h}{p e a k}\times n/(n-1) $$ 

 $$ \approx3/2\times h_{f f n}\times\frac{b a n d w i d t h}{p e a k} $$ 

To sustain training efficiency, the FFN's computation time must exceed the communication time, ensuring effective overlap of communication overhead. Therefore, our goal is to maintain  $ R > 1 $, leading to two key insights:

- The value of R is independent of the number of experts, top-k, hidden dimension, parallelism size, or input size, providing flexibility in selecting algorithm parameters.

- R is solely determined by the expert’s intermediate dimension, computational peak, and communication bandwidth. Consequently, on fixed hardware, as long as the expert dimension is sufficiently large, the MoE model can be scaled while maintaining training efficiency from an engineering perspective.

Holistic vs. automatic. We have invested substantial engineering efforts in inter-operator communication-computation overlap, including determining operator execution order, concurrency of communication and computation, and SM allocation for communication.

These manual interventions provide deeper insights into training dynamics, enabling targeted optimizations. As training progresses and experience accumulates, we seek to automate operator scheduling within the search space to optimize the training process at a fine-grained level and achieve optimal performance. We leave automatic optimization for future work.

## 8 Related Work

Large model training. LLM research has led to the development of scalable, efficient, and robust training techniques to meet the substantial computational demands of these models. DeepSpeed [41] features the Zero Redundancy Optimizer (ZeRO) [38, 39, 42], which shards model parameters, gradients, and optimizer states across participating GPUs in data parallelism, enabling the scaling of LLMs with manageable memory consumption. Megatron-LM [46] focuses on intra-layer model parallelism techniques, partitioning the parameters and computation of each layer. Pipeline parallelism assigns the parameters and computation of a contiguous subset of layers to each GPU[12, 31], breaks a batch into micro-batches, and processes the micro-batches in a pipelined fashion. MegaScale [17] shows how combining tensor, pipeline, and data parallelism can be an efficient strategy to train large multi-billion parameter models at unprecedented scale.

Mixture-of-Expert training. To address the computational challenges of training advanced neural networks, the machine learning field has increasingly adopted Mixture-of-Experts architectures. Subsequently, a number of parallel deep learning frameworks have been proposed for training or running inference on MoEs on multi-GPU clusters. DeepSpeed-MoE [40] significantly reduces training costs through model architecture designs and compression techniques. HetuMoE [34] utilizes a hierarchical all-to-all communication strategy to achieve performance speedup. SE-MoE [45] distinguishes itself by focusing on scalable and efficient training with heterogeneous resources like CPU memory and SSDs. Furthermore, Tutel [13] offers a dynamic solution for MoE models, employing adaptive parallelism and pipelining. FasterMoE [11] introduces a comprehensive suite of optimizations such as dynamic shadowing, fine-grained scheduling, and congestion-avoiding expert selection strategies. Janus [28] proposes a data-centric paradigm shift for MoE models, aiming to lower communication demands and boost training efficiency. Recently, DeepSeek-V3 [25] proposes a series of algorithm-system co-optimizations, such as efficient cross-node all-to-all and DualPipe, to enhance the efficiency of large-scale MoE training. We are also exploring algorithm-system co-design to further reduce training costs.

Long-context training. While Megatron-LM [18, 46] opts to partition only specific operations along the sequence dimension, various methods of sequence parallelism [19, 22, 27] have been explored for training models requiring long contexts. The Blockwise Parallel Transformer [26] method implements blockwise computation of self-attention and the fusion of FFNs based on online softmax calculations. Ring Attention [22, 27] introduces a ring-style communication mechanism integrated with self-attention calculations, facilitating the exchange of key and value chunks. We adopt the all-to-all style of SP attention from DeepSpeed Ulysses [14], which partitions attention by heads rather than sequence length, due to its reduced communication volume and balanced computation pattern.

Communication-computation overlap. Several frameworks [10, 21, 29, 37, 52] focus on overlapping communication with computation in distributed deep learning training with a single parallelism strategy. Some compiler-style work [15, 35, 50] provides fine-grained overlap among kernels, but excessive partitioning of GEMM kernels can result in low GPU utilization. Centauri [6] enhances communication overlap for LLM training with 3D parallelism by communication partitioning and hierarchical scheduling. Similar to Centauri, our inter-operator communication overlap hides communication within independent computation by reordering operators. We further conceal communication on critical paths through intra-operator overlap, without compromising GPU utilization. DualPipe, proposed by DeepSeek-V3 [25], overlaps communication and computation within different forward and backward chunks and requires storing  $ 2 \times $ the model parameters. In contrast, MegaScale-MoE achieves this overlap within a single forward or backward chunk without incurring additional memory overhead.

## 9 Conclusion

In this paper, we offer an in-depth look at the design, implementation, and deployment of MegaScale-MoE, a production-grade system built to efficiently train MoE models. MegaScale-MoE exploits communication-efficient approaches, including parallelism strategies with lower communication

volume, inter- and intra-operator communication-computation overlap, and communication compression with adjusted communication patterns to unleash the compute capabilities of high-performance GPUs. MegaScale-MoE achieves 1.41M tokens/s in throughput when training a 352B MoE model on 1,440 NVIDIA Hopper GPUs, a 1.88× improvement over Megatron-LM. By sharing our insights on accelerating large-scale MoE training, we hope our work will inspire future research.

## References

[1] Context parallelism in megatron-lm, 2025. https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/context_parallel.html.

[2] Introducing dbrx: A new state-of-the-art open llm, 2025. URL https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm.

[3] Open release of grok-1, 2025. URL https://x.ai/blog/grok-os.

[4] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. arXiv preprint arXiv:2305.13245, 2023.

[5] Li-Wen Chang, Wenlei Bao, Qi Hou, Chengquan Jiang, Ningxin Zheng, Yinmin Zhong, Xuanrun Zhang, Zuquan Song, Chengji Yao, Ziheng Jiang, et al. Flux: fast software-based communication overlap on gpus through kernel fusion. arXiv preprint arXiv:2406.06858, 2024.

[6] Chang Chen, Xiuhong Li, Qianchao Zhu, Jiangfei Duan, Peng Sun, Xingcheng Zhang, and Chao Yang. Centauri: Enabling efficient scheduling for communication-computation overlap in large model training via communication partitioning. In  $ \underline{\text{ACM ASPLOS}} $, 2024.

[7] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways.  $ \underline{\text{Journal of Machine Learning Research}} $, 2023.

[8] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, Barret Zoph, Liam Fedus, Maarten P Bosma, Zongwei Zhou, Tao Wang, Emma Wang, Kellie Webster, Marie Pellat, Kevin Robinson, Kathleen Meier-Hellstern, Toju Duke, Lucas Dixon, Kun Zhang, Quoc Le, Yonghui Wu, Zhifeng Chen, and Claire

Cui. GLaM: Efficient scaling of language models with mixture-of-experts. In  $ \underline{\text{International Conference on Machine Learning (ICML)}} $, 2022.

[9] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity.  $ \underline{\text{Journal of Machine Learning Research}} $, 2022.

[10] Sayed Hadi Hashemi, Sangeetha Abdu Jyothi, and Roy Campbell. Tictac: Accelerating distributed deep learning with communication scheduling. Proceedings of Machine Learning and Systems, 2019.

[11] Jiaao He, Jidong Zhai, Tiago Antunes, Haojie Wang, Fuwen Luo, Shangfeng Shi, and Qin Li. Fastermoe: modeling and optimizing training of large-scale dynamic pre-trained models. In ACM PPoPP, 2022.

[12] Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Dehao Chen, Mia Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V Le, Yonghui Wu, et al. Gpipe: Efficient training of giant neural networks using pipeline parallelism.  $ \underline{\text{Neural Information Processing Systems}} $, 2019.

[13] Changho Hwang, Wei Cui, Yifan Xiong, Ziyue Yang, Ze Liu, Han Hu, Zilong Wang, Rafael Salas, Jithin Jose, Prabhat Ram, et al. Tutel: Adaptive mixture-of-experts at scale. Proceedings of Machine Learning and Systems, 2023.

[14] Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He. Deepspeed ulysses: System optimizations for enabling training of extreme long sequence transformer models. arXiv preprint arXiv:2309.14509, 2023.

[15] Abhinav Jangda, Jun Huang, Guodong Liu, Amir Hossein Nodehi Sabet, Saeed Maleki, Youshan Miao, Madanlal Musuvathi, Todd Mytkowicz, and Olli Saarikivi. Breaking the computation and communication abstraction barrier in distributed machine learning workloads. In ACM ASPLOS, 2022.

[16] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. Mixtral of experts. arXiv preprint arXiv:2401.04088, 2024.

[17] Ziheng Jiang, Haibin Lin, Yinmin Zhong, Qi Huang, Yangrui Chen, Zhi Zhang, Yanghua Peng, Xiang Li, Cong Xie, Shibiao Nong, Yulu Jia, Sun He, Hongmin Chen, Zhihao Bai, Qi Hou, Shipeng Yan, Ding Zhou, Yiyao Sheng, Zhuo Jiang, Haohan Xu, Haoran Wei, Zhang Zhang, Pengfei Nie, Leqi Zou, Sida Zhao, Liang Xiang, Zherui Liu, Zhe Li, Xiaoying Jia, Jianxi Ye, Xin Jin, and Xin Liu. MegaScale: Scaling large

language model training to more than 10,000 GPUs. In USENIX NSDI, 2024.

[18] Vijay Anand Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. Reducing activation recomputation in large transformer models. Proceedings of Machine Learning and Systems, 2023.

[19] Dacheng Li, Rulin Shao, Anze Xie, Eric P. Xing, Xuezhe Ma, Ion Stoica, Joseph E. Gonzalez, and Hao Zhang. Distflashattn: Distributed memory-efficient attention for long-context llms training. arxiv preprint arXiv:2310.03294, 2024.

[20] Jiamin Li, Yimin Jiang, Yibo Zhu, Cong Wang, and Hong Xu. Accelerating distributed {MoE} training and inference with lina. In USENIX ATC, 2023.

[21] Shen Li, Yanli Zhao, Rohan Varma, Omkar Salpekar, Pieter Noordhuis, Teng Li, Adam Paszke, Jeff Smith, Brian Vaughan, Pritam Damania, et al. Pytorch distributed: Experiences on accelerating data parallel training. arXiv preprint arXiv:2006.15704, 2020.

[22] Shenggui Li, Fuzhao Xue, Chaitanya Baranwal, Yongbin Li, and Yang You. Sequence parallelism: Long sequence training from system perspective. arXiv preprint arXiv:2105.13120, 2021.

[23] Wanchao Liang, Tianyu Liu, Less Wright, Will Constable, Andrew Gu, Chien-Chin Huang, Iris Zhang, Wei Feng, Howard Huang, Junjie Wang, et al. Torchtitan: One-stop pytorch native solution for production ready llm pre-training. arXiv preprint arXiv:2410.06511, 2024.

[24] Aixin Liu, Bei Feng, Bin Wang, Bingxuan Wang, Bo Liu, Chenggang Zhao, Chengqi Dengr, Chong Ruan, Damai Dai, Daya Guo, et al. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. arXiv preprint arXiv:2405.04434, 2024.

[25] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024.

[26] Hao Liu and Pieter Abbeel. Blockwise parallel transformers for large context models.  $ \underline{\text{Neural Information Processing Systems}} $, 2024.

[27] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. arXiv preprint arXiv:2310.01889, 2023.

[28] Juncai Liu, Jessie Hui Wang, and Yimin Jiang. Janus: A unified distributed training framework for sparse mixture-of-experts models. In  $ \underline{\text{ACM SIGCOMM}} $, 2023.

[29] Kshiteej Mahajan, Ching-Hsiang Chu, Srinivas Sridharan, and Aditya Akella. Better together: Jointly optimizing ml collective scheduling and execution planning using {SYNDICATE}. In USENIX NSDI, 2023.

[30] Megatron-LM. GPU optimized techniques for training transformer models at-scale, 2025. https://github.com/NVIDIA/Megatron-LM.

[31] Deepak Narayanan, Aaron Harlap, Amar Phanishayee, Vivek Seshadri, Nikhil R Devanur, Gregory R Ganger, Phillip B Gibbons, and Matei Zaharia. Pipedream: generalized pipeline parallelism for dnn training. In ACM SOSP, 2019.

[32] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, et al. Efficient large-scale language model training on GPU clusters using Megatron-LM. In International Conference for High Performance Computing, Networking, Storage and Analysis, 2021.

[33] NCCL. Optimized primitives for inter-GPU communication, 2025. https://github.com/NVIDIA/nccl.

[34] Xiaonan Nie, Pinxue Zhao, Xupeng Miao, Tong Zhao, and Bin Cui. Hetumoe: An efficient trillion-scale mixture-of-expert distributed training system. arXiv preprint arXiv:2203.14685, 2022.

[35] Suchita Pati, Shaizeen Aga, Mahzabeen Islam, Nuwan Jayasena, and Matthew D. Sinclair. T3: Transparent tracking & triggering for fine-grained overlap of compute & collectives. In ACM ASPLOS, 2024.

[36] Houwen Peng, Kan Wu, Yixuan Wei, Guoshuai Zhao, Yuxiang Yang, Ze Liu, Yifan Xiong, Ziyue Yang, Bolin Ni, Jingcheng Hu, et al. Fp8-lm: Training fp8 large language models. arXiv preprint arXiv:2310.18313, 2023.

[37] Yanghua Peng, Yibo Zhu, Yangrui Chen, Yixin Bao, Bairen Yi, Chang Lan, Chuan Wu, and Chuanxiong Guo. A generic communication scheduler for distributed dnn training acceleration. In  $ \underline{\text{ACM SOSP}} $, 2019.

[38] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: Memory optimizations toward training trillion parameter models. In International Conference for High Performance Computing, Networking, Storage and Analysis, 2020.

[39] Samyam Rajbhandari, Olatunji Ruwase, Jeff Rasley, Shaden Smith, and Yuxiong He. Zero-infinity: Breaking the GPU memory wall for extreme scale deep learning. In International Conference for High

Performance Computing, Networking, Storage and Analysis, 2021.

[40] Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani Aminabadi, Ammar Ahmad Awan, Jeff Rasley, and Yuxiong He. DeepSpeed-MoE: Advancing mixture-of-experts inference and training to power next-generation AI scale. In International Conference on Machine Learning (ICML), 2022.

[41] Jeff Rasley, Samyam Rajbhandari, Olatunji Ruwase, and Yuxiong He. Deepspeed: System optimizations enable training deep learning models with over 100 billion parameters. In  $ \underline{\text{ACM SIGKDD}} $, 2020.

[42] Jie Ren, Samyam Rajbhandari, Reza Yazdani Aminabadi, Olatunji Ruwase, Shuangyan Yang, Minjia Zhang, Dong Li, and Yuxiong He. Zero-offload: Democratizing billion-scale model training. In USENIX ATC, 2021.

[43] Noam Shazeer. Glu variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.

[44] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv preprint arXiv:1701.06538, 2017.

[45] Liang Shen, Zhihua Wu, WeiBao Gong, Hongxiang Hao, Yangfan Bai, HuaChao Wu, Xinxuan Wu, Jiang Bian, Haoyi Xiong, Dianhai Yu, et al. Semoe: A scalable and efficient mixture-of-experts distributed training and inference system. arXiv preprint arXiv:2205.10034, 2022.

[46] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053, 2019.

[47] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288, 2023.

[48] TransformerEngine. A library for accelerating Transformer models on NVIDIA GPUs, including using 8-bit floating point (FP8) precision on Hopper and Ada GPUs, to provide better performance with lower memory utilization in both training and inference., 2025. https://github.com/NVIDIA/TransformerEngine.

[49] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Neural Information Processing Systems, 2017.

[50] Shibo Wang, Jinliang Wei, Amit Sabne, Andy Davis, Berkin Ilbeyi, Blake Hechtman, Dehao Chen, Karthik Srinivasa Murthy, Marcello Maggioni, Qiao Zhang, et al. Overlap communication with dependent computation via decomposition in large deep learning models. In ACM ASPLOS, 2022.

[51] Shulai Zhang, Ningxin Zheng, Haibin Lin, Ziheng Jiang, Wenlei Bao, Chengquan Jiang, Qi Hou, Weihao Cui, Size Zheng, Li-Wen Chang, et al. Comet: Fine-grained computation-communication overlapping for mixture-of-experts. arXiv preprint arXiv:2502.19811, 2025.

[52] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, Alban Desmaison, Can Balioglu, Pritam Damania, Bernard Nguyen, Geeta Chauhan, Yuchen Hao, Ajit Mathews, and Shen Li. Pytorch fsdp: Experiences on scaling fully sharded data parallel. Proceedings of the VLDB Endowment, 2023.

[53] Size Zheng, Jin Fang, Xuegui Zheng, Qi Hou, Wenlei Bao, Ningxin Zheng, Ziheng Jiang, Dongyang Wang, Jianxi Ye, Haibin Lin, et al. Tilelink: Generating efficient compute-communication overlapping kernels using tile-centric primitives. arXiv preprint arXiv:2503.20313, 2025.

### A Appendix

### A.1 Hierarchical Communication for Parameter Synchronization

Let the full attention weights size be P, the dimension of model parallelism (TP or SP) be n, and the data parallel size be d. Typically, GPUs for model parallelism are located on the same node, requiring intra-node communication, whereas data parallelism spans across nodes, requiring inter-node communication. Consider a data parallelism group containing d devices, each holding the identical partition of the parameter.

For parameter synchronization in TP attention, communication involves data of size P/n across d devices in two primary steps in LLM training:

- inter-node reduce-scatter operation, where the data size is  $ P/n $, on d devices.

- inter-node all-gather operation, where the data size is  $ P/n $, on d devices.

leading to primarily inter-node communication, with a communication volume of  $ 2P/n(d-1)/d $.

With SP attention, the parameter synchronization involves the entire data of size  $ P $ across  $ n \times d $ devices. Considering the discrepancy between intra-node and inter-node network bandwidth, this process can be implemented by four-step hierarchical communication, where the replicated parameters are first reduced within a node and then reduced across nodes, before being distributed back to each device. Figure 5a illustrates a hierarchical communication example where  $ n = 3 $ and  $ d = 2 $. The detailed steps are as follows.

- intra-node reduce-scatter operation, where the data size is P, on n devices.

- inter-node reduce-scatter operation, where the data size is  $ P/n $, on d devices.

- inter-node all-gather operation, where the data size is  $ P/n $, on d devices.

- intra-node all-gather operation, where the data size is P, on n devices.

The inter-node communication volume in SP attention remains at  $ 2P/n(d-1)/d $, with additional intra-node volume of  $ 2P(n-1)/n $.

Moreover, due to the distinct resources for intra-node and inter-node communications, these steps can be segmented into small chunks and pipelined to efficiently hide each other as shown in Figure 5b.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Activation</td><td style='text-align: center; word-wrap: break-word;'>Shape</td><td style='text-align: center; word-wrap: break-word;'>Obtained From</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>hidden</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># Input</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ln1_out</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># RMSNorm(hidden)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>qkv</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h(1+2/m)]</td><td style='text-align: center; word-wrap: break-word;'># MatMul(ln1_out, qkv_weight)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>q_rope</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># RopeEmbedding(q)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>k_rope</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h/m]</td><td style='text-align: center; word-wrap: break-word;'># RopeEmbedding(k)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>qkv_a2a</td><td style='text-align: center; word-wrap: break-word;'>[b, s, h(1+2/m)/n]</td><td style='text-align: center; word-wrap: break-word;'># All-to-All(q_rope, k_rope, v)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>attn</td><td style='text-align: center; word-wrap: break-word;'>[b, s, h/n]</td><td style='text-align: center; word-wrap: break-word;'># SelfAttention(qkv_a2a)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>attn_a2a</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># All-to-All(attn)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>attn_out</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># MatMul(attn_a2a, out_weight)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ln2_in</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># Add(hidden, attn_out)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ln2_out</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># RMSNorm(ln2_in)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ln2_out_ag</td><td style='text-align: center; word-wrap: break-word;'>[b*s, h]</td><td style='text-align: center; word-wrap: break-word;'># All-Gather(ln2_out)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ffn_in</td><td style='text-align: center; word-wrap: break-word;'>[b*s*k/n, h]</td><td style='text-align: center; word-wrap: break-word;'># Scatter(ln2_out_ag)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>fc1_out</td><td style='text-align: center; word-wrap: break-word;'>[b*s*k/n, fh]</td><td style='text-align: center; word-wrap: break-word;'># GroupedGEMM(ffn_in, fcl_weight)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>fc3_out</td><td style='text-align: center; word-wrap: break-word;'>[b*s*k/n, fh]</td><td style='text-align: center; word-wrap: break-word;'># GroupedGEMM(ffn_in, fcl_weight)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>fc2_in</td><td style='text-align: center; word-wrap: break-word;'>[b*s*k/n, fh]</td><td style='text-align: center; word-wrap: break-word;'># Silu(fc1_out, fcl_out)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>fc2_out</td><td style='text-align: center; word-wrap: break-word;'>[b*s*k/n, h]</td><td style='text-align: center; word-wrap: break-word;'># GroupedGEMM(fc2_in, fcl_weight)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>fc2_out_rs</td><td style='text-align: center; word-wrap: break-word;'>[b, s, h]</td><td style='text-align: center; word-wrap: break-word;'># Gather(fc2_out)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ffn_out</td><td style='text-align: center; word-wrap: break-word;'>[b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># Reduce_Scatter(fc2_out_rs)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>hidden(next)</td><td style='text-align: center; word-wrap: break-word;'>b, s/n, h]</td><td style='text-align: center; word-wrap: break-word;'># Add(ln2_in, ffn_out)</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Figure 20 Activation shapes in rematerialization.</div> </div>


The ratio of inter-node communication latency and intra-node communication latency is

 $$ \frac{1}{n}\times\frac{intra-node bandwidth}{inter-node bandwidth}\times\frac{n(d-1)}{d(n-1)} $$ 

Consider a typical training scenario involving an H100 SXM machine, where the NVLink bandwidth is 450 GB/s, and the inter-device NIC communication bandwidth is 50 GB/s. In this context, the latency of inter-node communication can easily surpass that of intra-node communication. This implies that the communication within a node can overshadow that between nodes. Consequently, in such scenarios, the synchronization of gradients and parameters with SP attention is, in fact, consistent with TP attention.

### A.2 Selective Activation Rematerialization

Figure 20 illustrates the shapes of the key activations produced during forward propagation, with the highlighted activations retained for backward propagation. Let the model parallelism size within one MoE layer be n and the intermediate hidden size of one expert be fh. The total activation of a single MoE layer is

 $$ (2n+2k+3kf+12+5/m)bsh/n, $$ 

which we have reduced to

 $$ (2kf+4+2/m)bsh/n. $$ 

