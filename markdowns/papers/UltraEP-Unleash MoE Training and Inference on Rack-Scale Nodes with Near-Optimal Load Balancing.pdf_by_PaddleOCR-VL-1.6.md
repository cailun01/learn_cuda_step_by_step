# UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing

Xinming Wei $ ^{1*} $ Chao Jin $ ^{1} $ Tuo Dai $ ^{2} $ Yinmin Zhong $ ^{1} $ Shan Yu $ ^{3} $ Chengxu Yang $ ^{4} $ Bingyang Wu $ ^{1} $

Zili Zhang $ ^{1} $ Jing Mai $ ^{1} $ Qianchao Zhu $ ^{4} $ Zhouyang Li $ ^{4} $ Yuliang Liu $ ^{4\dagger}} $ Guojie Luo $ ^{1\dagger} $

 $ ^{1} $School of Computer Science, Peking University  $ ^{2} $RedNote

 $ ^{3} $Shanghai AI Laboratory  $ ^{4} $Independent Researcher

## Abstract

Large-scale expert parallelism (EP) is becoming pivotal for training and serving frontier MoE models, but it also amplifies device-level expert load imbalance into compute stragglers, token all-to-all bottlenecks, and activation-memory spikes. Existing balancers redistribute experts periodically based on historical load, which becomes unreliable for production deployments with non-stationary load patterns.

We present UltraEP, the first exact-load, real-time balancer for large-EP MoE training and serving prefill on rack-scale nodes (RSNs). Built upon the extended scale-up connectivity of RSNs, UltraEP rebalances every microbatch and layer on critical paths, which requires nontrivial co-design of plan solving and expert replication communication to minimize exposed overhead. To this end, UltraEP eagerly reacts to post-gating load with efficient quota-driven planning, and executes the resulting irregular expert-state transfers with RSN-native persistent tile streaming and relay-based fanout mitigation. Averaged across MoE models from 106B to 671B parameters in training and prefill, UltraEP achieves 94.3% of the force-balanced ideal throughput, delivering 1.49× improvement over non-balancing, while reducing the final inter-rank imbalance from 1.30–4.01 to 1.01–1.04. Additionally, we validate UltraEP’s scalability and robustness in production MoE training with 2560 GPUs.

## 1 Introduction

Mixture-of-Experts (MoE) models have become a dominant paradigm for scaling large language models (LLMs), offering high model capacity with sparse activation [6, 8, 15, 26, 53, 62, 63]. To accommodate larger MoE models, expert parallelism (EP) is widely adopted, where experts are distributed across devices and tokens are dynamically routed via all-to-all communication [16, 20, 26, 47]. Compared to other forms of model parallelism, EP scales more efficiently, exposing abundant parallelism while maintaining high arithmetic intensity. In production, large-scale expert parallelism (large-EP), such as 32- or 64-way EP, has been indispensable for training and serving MoE models with hundreds of billions of parameters [8, 35, 50, 61].

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_0/imgs/img_in_image_box_644_390_1094_624.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A33%3A38Z%2F-1%2F%2F24d52b922a02497a8cb20efde49a2dcbeb730404b971c31e27d4b5d05346d287" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1. UltraEP differs from prior solutions in load fidelity, decision timing, and balancing frequency.</div> </div>


However, large-EP amplifies a fundamental challenge: expert load imbalance. As illustrated in Fig. 3, tokens are un-evenly distributed across experts due to input diversity and routing dynamics, leading to skewed workload across devices [38, 60, 66]. This imbalance manifests in expert computation stragglers, token all-to-all bottlenecks, and activation memory spikes on overloaded devices. As the EP degree increases, these effects compound, significantly widening the gap between achieved and ideal performance [61].

Existing solutions mainly mitigate imbalance by predicting incoming load and adjusting expert-to-device placement accordingly [12, 64, 67, 68]. EPLB [12], a widely used balancer, adopts a redundant expert strategy, heuristically replicating high-load experts on multiple devices. Although EPLB is agnostic to load estimator, common deployments [51, 59] use recent routing history and rebalance periodically to amortize the planning and rearrangement overhead (Fig. 1). Its effectiveness, however, depends on the stationarity of the load patterns. On frontier MoE models with hundreds of experts, we observe that expert popularity shifts sharply across microbatches, layers, and data domains in both training and serving ( $ §3 $). Stale predictions then produce inaccurate placements, leaving substantial residual imbalance (Fig. 6).

This observation motivates a shift from prediction-based to exact-load balancing (Fig. 1). However, exact load becomes available only after gating, forcing balancing operations onto the critical path. The exposed overhead includes plan solving and expert rearrangement communication, with weight transfers in forward execution and additional gradient or

optimizer-state movement in training. In standard RDMA clusters, high-bandwidth scale-up connectivity is confined to a single 4/8-GPU node, while inter-node traffic relies on slower scale-out networks. Under large-EP, moving substantial expert states across multiple nodes is prohibitively expensive and impractical on the hot path.

The emergence of rack-scale nodes (RSNs) [2, 39, 42, 73] fundamentally changes this design space. By extending the scale-up links across dozens of GPUs in a full rack, RSNs can keep an entire EP group on a high-bandwidth domain, making hot-path balancing physically viable. Fig. 2 depicts this paradigm shift. However, RSNs are necessary but not sufficient, with two pivotal  $ \underline{\text{challenges}} $: The control plane must make a high-quality balancing decision within the short window between gating and token dispatch. The data plane must then execute irregular, volatile expert state transfers that are poorly backed by static collectives, underutilizing RSN bandwidth. Without careful co-design, these overheads can easily negate the balancing gain.

We present UltraEP, the first system to achieve exact expert load balancing in real-time for large-EP MoE training and serving prefill on RSNs, attaining near force-balanced ideal throughput. As shown in Fig. 1, it rebalances eagerly at the granularity of each microbatch and layer with minimal hot-path latency. It is GPU-native without host-side bottlenecks, and optimized for the unique communication patterns of expert replication on RSNs. With dedicated memory layout (e.g., reusing redundant expert buffers across layers), it reduces memory overhead by dozens of times. It preserves training equivalence by reducing replica gradients back to main experts before optimizer updates.

UltraEP comprises two key  $ \underline{\text{innovations}} $ to tackle the control- and data-plane challenges. First, we propose a quota-driven planner that jointly optimizes expert replication and token reroute (which redirects each token of a replicated expert to one of its physical instances). Each quota specifies the final token load assigned to an expert instance. These quotas couple replica creation and token reroute: a replica is materialized only when it carries useful load, and reroute then realizes the solved quota split with locality. Unlike EPLB, which rebalances on stale load and leaves reroute to a separate heuristic (e.g., round-robin), UltraEP directly optimizes the post-reroute load with an efficient threshold-based binary search. Second, UltraEP tailors RSN-native communication for dynamic expert traffic induced by real-time replication. It streams expert transfers as device-side tile-level tasks to saturate the bandwidth. For hot experts with many replicas, UltraEP builds chunk-streaming relay trees that split hotspot fan-out traffic across ranks with spare bandwidth.

UltraEP is designed for production deployment. It is compatible with common tensor, pipeline, and data parallelism. We implement UltraEP as a standalone runtime, allowing seamless integration into established training and serving stacks. On cutting-edge MoE models from 106B to 671B

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_1/imgs/img_in_image_box_665_143_1082_433.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A33%3A59Z%2F-1%2F%2F1acfd5e7a434052f9b52bb0e57830eb9743bbfc6df189fd27acef31340cd7aed" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Rack-Scale Nodes</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2. Illustration of expanded scale-up domain within a rack-scale node, compared with the standard RDMA cluster.</div> </div>


parameters, UltraEP sustains 94.6 % of the force-balanced ideal throughput in training and 93.9 % in serving prefill on average. It also improves training throughput by an average of  $ 1.42\times $ over Megatron-LM [56] and serving prefill throughput by  $ 1.56\times $ over SGLang [70], while keeping post-balancing inter-rank imbalance around 1.01–1.04. UltraEP outperforms prevalent balancers, even strengthened EPLB with exact load, validating quota-driven planning. It also accelerates expert replication by  $ 3.1\times–5.5\times $ over mainstream communication backends, showing the advantage of RSN-tailored communication. In 2560-GPU production MoE training on 15T tokens, UltraEP stabilizes training with over 92 % of ideal throughput while preserving convergence.

This paper makes the following contributions.

- We characterize non-stationary expert load imbalance in MoE training and serving prefill at scale ( $ §3 $).

- We design UltraEP, the first exact-load balancer in real time for large-EP MoE deployment on RSNs ( $ §4 $).

- We build quota-based planning ( $ §5 $) and RSN-native expert-state communication ( $ §6 $) for hot-path balancing.

- We validate UltraEP's near-optimal balancing quality, near-ideal throughput, and production scalability ( $ §8 $).

## 2 Background

### 2.1 Rack-Scale Node

As shown in Fig. 2, a rack-scale node (RSN) expands the scale-up domain from a single 4/8-GPU server to a full rack, typically spanning 64+ GPUs [2, 39, 42, 73]. An RSN is still composed of multiple servers, but GPUs across servers remain directly connected via a rack-wide scale-up fabric [29, 40, 58]. Compared with scale-out, scale-up offers much higher per-GPU bandwidth (hundreds of GB/s to ~TB/s) and load/store-style memory semantics, whereas scale-out uses network message passing and typically provides only tens of GB/s per NIC. For MoE models, an EP group can often be contained

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_2/imgs/img_in_image_box_106_143_588_297.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A34%3A29Z%2F-1%2F%2Ff3fb4c86a8a3d4ee04c2cb2d2c4c749488e26c1ffe6bdbb416c888e0754e42f6" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3. An illustrative example of MoE forward under expert parallelism (EP): 4 experts, EP = 2, and top-k = 2.</div> </div>


within one RSN, keeping expert dispatch on the fast scale-up fabric rather than the slower scale-out network.

### 2.2 Distributed MoE Training and Inference

MoE Architecture Evolution. Early MoE models (e.g., GShard [26], Mixtral [21], Switch Transformer [15]) adopt a coarse-grained design with a small number of large experts. Each expert is a wide feed-forward network, and the gating network produces expert scores, selects a small top-k subset of experts for each token, and uses the corresponding top-k weights to scale and combine expert outputs.

Currently, frontier MoE models, including Google’s Gemini-3 Pro [7] and GLaM [14], OpenAI’s GPT-OSS [43], DeepSeek’s DeepSeekMoE [6] and DeepSeek-V3/R1 [8, 11], Qwen MoE families [62, 63], and Meta’s Llama-4 [34], have evolved toward fine-grained MoE models, utilizing hundreds of experts where each individual expert is smaller and computationally lighter. This trend improves expert specialization and scaling flexibility, but it also makes routing distribution and expert load balancing much more dynamic.

LLM Inference. LLM inference consists of two phases: prefill and decode. Prefill is compute-bound, processing the prompt in parallel and filling the KV cache. Decode is memory-bound because each step must repeatedly fetch large model weights and KV cache entries from memory, while the per-token computation is too small to hide these transfers. These phases directly shape user-visible latency metrics such as time to first token (TTFT) and time per output token (TPOT), where TTFT is largely determined by prefill and TPOT reflects steady-state decode speed. Established improvements include prefill-decode (PD) disaggregation [45, 71] or chunked prefill [1] to reduce PD interference. PD disaggregation isolates the two phases on different resources or execution paths, while chunked prefill breaks long prompts into smaller pieces and batches them together with decode requests.

Expert Parallelism (EP). As illustrated in Fig. 3, EP [26] partitions experts across GPUs and routes tokens to the GPUs that host their selected experts. Each rank first computes gating decisions for its local tokens, performs a global exchange of routing metadata to determine per-peer send/receive sizes and offsets, and then dispatches tokens via all-to-all communication. Upon receiving tokens, each rank groups them by expert, executes grouped GEMM over the resulting expert batches, and returns the tokens through a combine phase that mirrors dispatch. Compared with general-purpose communication libraries, DeepEP [9] optimizes token all-to-all with high-performance kernels, topology-aware scheduling, and potential deduplication or overlapping.

MoE training and inference typically combine tensor parallelism (TP) [56], pipeline parallelism (PP) [19, 27, 36, 46], and data parallelism (DP) [48, 52], with EP as the primary scaling axis for experts. EP improves (1) computational efficiency by aggregating tokens to increase per-expert GEMM batch size, and (2) communication efficiency by keeping all-to-all volume independent of expert count. In practice, EP is usually an inner parallel mode nested within an outer PP/DP layout, where each MoE layer forms an EP group. Within each EP group, attention blocks are often replicated (attention-side DP [23, 30]), while experts are partitioned across GPUs and participate in the all-to-all token exchange.

Relationship between Algorithm- and System-Side Load Balancing in MoE Training. Algorithm-side routing regularization and system-side balancing are complementary rather than interchangeable. Training-time auxiliary routing losses primarily stabilize optimization, prevent routing collapse [53], and preserve expert specialization. For example, GShard encourages balanced utilization in expectation via an auxiliary loss that aligns each expert's average router probability with its realized token fraction [26], while DeepSeek-MoE updates an expert-wise routing bias from recent load to downweight overloaded experts and upweight underutilized ones without interference gradients [8, 60]. Both promote balance over time but cannot ensure per-microbatch realized load balance, especially for fine-grained MoE models at large-EP scale. System-side techniques therefore correct runtime imbalance; they cannot replace routing losses because they do not serve the modeling objectives.

## 3 Expert Load Analysis

We observe highly skewed, heterogeneous, and dynamic expert load distributions in both serving and training. This section illustrates these load patterns and evaluates the effectiveness of EPLB under such load and large-EP.

Serving Prefill (Fig. 4). In serving, the prefill stage is the primary source of expert load imbalance. For memory-bound decode, we discover that the impact of compute-side imbalance is largely diluted by memory access latency. Increasing the batch size can improve compute intensity, but that conflicts with strict SLOs for decode TPOT [71]. Therefore, the practical balancing target is prefill, where throughput is prioritized to reduce TTFT. As shown in Fig. 4, expert popularity varies sharply across semantic transitions, including science, coding, and mixed-domain traffic. Even within a single domain, the hot experts drift from one batch to the next, while mixed-domain inputs superimpose multiple routing patterns.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_3/imgs/img_in_chart_box_108_139_587_427.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A34%3A41Z%2F-1%2F%2F10bb6290abcd5c59a119a58c0c318db99f189cbfa5b7e776e86bd4d5535a5999" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4. Prefill-time expert load distribution shifts across forward steps, data domains, and layers. Sampled on Qwen3235B [62] (top-8 activated of 128 experts) with EP=64. The imbalance ratio denotes the max per-expert load by mean.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_3/imgs/img_in_chart_box_105_563_593_1022.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A34%3A41Z%2F-1%2F%2F812c2e734dcf8e31a409b125ffc9544e1a2b745366f51c633f1dc8cae6a5e081" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5. Training-time expert load distributions in the initial (first 25) and late (3500–3510 of 4500 total global batches) stages. Sampled on GLM4.5-106B-A12B [57] (top-8 activated of 128 experts, trained with GShard-style auxiliary loss) and DeepSeek-V3 [8] (top-8 activated of 256 experts, using DeepSeek-style auxiliary loss) within one EP64 group.</div> </div>


and make the imbalance even less predictable. This yields a workload that is both highly skewed and non-stationary.

Training (Fig. 5). Training exhibits a different yet equally challenging pattern. Early in training, expert loads are highly unstable because router specialization has not yet stabilized. As training proceeds, the average distribution becomes smoother, but strong dynamics remain. Across global batches, auxiliary-loss negative feedback continually re-adjusts expert utilization; even DeepSeek-style router compensation

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//fed5b306-31a5-496f-a5c1-b14fa67e4c68/markdown_3/imgs/img_in_chart_box_645_145_1109_342.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A34%3A42Z%2F-1%2F%2F4ab7737378090c1151af639ee31ccd175ac311407dbebf607b3462c435342d09" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6. Rank-level imbalance before and after EPLB, computed from previously recorded loads with EP=64. EPLB rebalancing interval is 50 batches for prefill and 3 global batches for training, respectively. Prefill (left) uses mixed data, while training (right) shows the  $ 3510^{th} $ global batch.</div> </div>


that proactively equalizes experts does not eliminate the oscillation. Inter-microbatch jitter from sampling randomness also remains visible at a finer granularity, which is even more pronounced on DeepSeek-V3 training.

Limitations of History-Based Balancing (Fig. 6). We study how EPLB mitigates rank-level imbalance under large-EP. With fewer experts per EP rank, large-EP directly translates routing dynamics across experts into pronounced interrank skew. However, EPLB relies on historical load statistics and cannot track fast, non-stationary load shifts in either prefill or training. When the realized load deviates from the statistics used to derive the expert layout, EPLB can even worsen imbalance, creating spikes and new stragglers. This motivates a real-time design that reacts to the instantaneous load rather than extrapolating from stale measurements.

## 4 UltraEP System Design

UltraEP targets real-time expert load balancing with exact load. Each EP group is inside an RSN scale-up domain, while cross-rack scale-out expansion uses PP and DP. UltraEP is tailored for both training and serving prefill. It solves expert replication and token rerouting plans on the fly, performs weight distribution to materialize redundant experts, and aggregates replicas' gradients during the corresponding backward passes in training. This section first introduces UltraEP's expert placement and memory management ( $ \S4.1 $), then overviews the forward/backward execution pipeline ( $ \S4.2 $), formulates the per-layer real-time optimization problem ( $ \S4.3 $), and finally distills the practical control-plane and data-plane challenges ( $ \S4.4 $).

### 4.1 Expert Layout and Memory Management

As illustrated in Fig. 7, we use logical expert to denote the expert identity defined by the model, and physical expert to denote a concrete storage slot on a rank. Every rank reserves the same number of main and redundant slots. A main slot hosts the original physical instance of a logical expert, whereas a redundant slot either hosts one replica of a logical

<div style="text-align: center;"><div style="text-align: center;">Table 1. Notation used in UltraEP.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Symbol</td><td style='text-align: center; word-wrap: break-word;'>Meaning</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{R} $</td><td style='text-align: center; word-wrap: break-word;'>All ranks in one EP group, with size  $ R := |\mathcal{R}| $.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ h(e) $</td><td style='text-align: center; word-wrap: break-word;'>Home rank of logical expert e, hosting its main instance.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{H}(e) $</td><td style='text-align: center; word-wrap: break-word;'>Host ranks of expert e&#x27;s physical instances.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ N_{\text{layers}} $</td><td style='text-align: center; word-wrap: break-word;'>Number of MoE layers in the underlying model.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ N_{\text{slot}} $</td><td style='text-align: center; word-wrap: break-word;'>Number of redundant slots on each rank.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{E} $</td><td style='text-align: center; word-wrap: break-word;'>All logical experts in one EP group.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \mathcal{E}_r $</td><td style='text-align: center; word-wrap: break-word;'>Main experts on rank r, i.e.,  $ \{e \in \mathcal{E} \mid h(e) = r\} $.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \Lambda = \{\lambda_{r,e}\} $</td><td style='text-align: center; word-wrap: break-word;'>Global load matrix;  $ \lambda_{r,e} $ is the token load from source rank r assigned to logical expert e.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ U = \{u_{e,r}\} $</td><td style='text-align: center; word-wrap: break-word;'>Solved load quota table;  $ u_{e,r} &gt; 0 $ iff rank r hosts a physical instance of expert e, which carries post-reroute load  $ u_{e,r} $.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ X = \{x_{r,s}\} $</td><td style='text-align: center; word-wrap: break-word;'>Redundant slot assignment;  $ s \in [N_{\text{slot}}] $,  $ x_{r,s} = e $ if slot s on rank r hosts a replica of expert e, and otherwise  $ \emptyset $.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ Q = \{q_{r,e,t}\} $</td><td style='text-align: center; word-wrap: break-word;'>Reroute split from source rank r to expert e&#x27;s physical instance on rank t, satisfying  $ \sum_{t \in \mathcal{H}(e)} q_{r,e,t} = \lambda_{r,e} $ and  $ \sum_{r \in \mathcal{R}} q_{r,e,t} = u_{e,t} $.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ u_{\min} $</td><td style='text-align: center; word-wrap: break-word;'>Minimum useful quota of a newly created replica.</td></tr></table>

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e1d4525-d5ec-4ea9-9cbd-207a9d2ff2e1/markdown_0/imgs/img_in_image_box_110_606_582_831.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A02Z%2F-1%2F%2Ffc2413f9a5a2e3ca07469984a134c8d9d7eb6bd057f71ec6f14427de4be99317" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7. Expert layout and buffer management (example: 8 experts, single layer, EP = 4,  $ N_{slot} = 1 $). Redundant expert slots reuse weight and gradient buffers across layers, with no optimizer state. Main experts retain the full set of buffers.</div> </div>


expert or remains empty. This fixed layout keeps the runtime clean and deterministic, and yields a one-to-many logical-to-physical mapping: each logical expert has one fixed main instance and zero or more redundant replicas.

Replication Only. UltraEP adopts replication-only balancing. It never reorders main experts. This reordering-free design is effective because large-EP reduces the number of local main experts per rank (often two or four). At that point, reordering brings diminishing marginal benefits; it can only reshuffle a tiny local set while incurring substantial state migration, control complexity, and locality disruption. In contrast, the cost-effective replication expands the service capacity of the actual bottlenecks.

Cross-Layer Buffer Reuse. For main experts, UltraEP preserves the standard training/serving memory layout. For each redundant slot, it keeps no optimizer state (optimizer updates are applied only on main experts) while sharing weight/gradient buffer across layers. In Qwen3-235B-A22B

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e1d4525-d5ec-4ea9-9cbd-207a9d2ff2e1/markdown_0/imgs/img_in_image_box_632_146_1112_293.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A03Z%2F-1%2F%2F04b115cf5e780528e7721884a75ef76f5ebfee146dd247a2e9224d8f4a56ffbd" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8. MoE forward pass with UltraEP enabled.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td colspan="7">Layer i</td><td colspan="2">Layer i - 1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Stream</td><td style='text-align: center; word-wrap: break-word;'>MoE (Wgrad)</td><td style='text-align: center; word-wrap: break-word;'>MoE (Dgrad)</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Gate</td><td style='text-align: center; word-wrap: break-word;'>Attention</td><td style='text-align: center; word-wrap: break-word;'></td><td colspan="2">MoE (Wgrad)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Comm. Stream</td><td style='text-align: center; word-wrap: break-word;'>Disp.</td><td style='text-align: center; word-wrap: break-word;'>Weight Distribution</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Comb.</td><td style='text-align: center; word-wrap: break-word;'>Replica Wgrad Reduction</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Disp.</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Figure 9. MoE backward pass with UltraEP enabled.</div> </div>


(94 MoE layers, 128 experts), this reduces a single redundant slot from 3.3 GB weights and 6.6 GB gradients to 36 MB and 72 MB per rank, at the cost of a tight, per-layer weight-materialization deadline on the forward critical path ( $ §4.2 $).

### 4.2 Computation-Communication Pipelines

Forward: Eager Planning and Expert Replication (Fig. 8). UltraEP first reuses the existing notify-dispatch for later token all-to-all, to gather global routing information. Given this exact load, every rank deterministically computes an identical replication and reroute plan with no extra synchronization. Reroute converts the router output from token-to-logical-expert assignments into token-to-physical-expert. Both are fully on-device without host boundedness. Once replication is decided, UltraEP distributes main-expert weights to their remote replicas on each rank. This synchronization can overlap with reroute, but token dispatch should wait for it to finish to avoid bandwidth contention. As a result, planning and weight replication both stay on the critical path. This imposes strict timeliness requirements.

Backward: Weight Rematerialization and Gradient Reduction (Fig. 9). Backward execution starts by restoring the redundant expert weights to the same state in forward pass. This communication can overlap with weight gradient (Wgrad) computation, until the start of data gradient (Dgrad) to avoid race conditions. After MoE backward finishes, every main expert aggregates the gradients contributed by all of its remote replicas into the main gradient buffer. This reduction preserves equivalence with the no-replica formulation and must finish before the next MoE layer begins, since the redundant gradient buffer is also reused across layers. Backward execution does not solve replication again, and it reuses the cached metadata from the forward pass. The reverse reroute is effectively a scatter-to-gather inversion of the forward assignment with negligible overhead.

### 4.3 Problem Formulation

We formulate an online optimization problem solved independently for each EP group. Table 1 introduces the notation.

**Input.** Static metadata ( $ \mathcal{R}, \mathcal{E}, h, N_{\mathrm{slot}} $) and runtime load  $ \Lambda $.

**Output.** A quota-aware replication plan  $ U = \{u_{e,t}\} $ and a reroute split  $ q_{r,e,t} $ consistent with  $ U $.

Objective. The forward objective is to minimize

 $$ T_{\mathrm{s o l v e\_{r} e p}}^{f w d}+\max\left(T_{\mathrm{r e r o u t e}}^{f w d},T_{\mathrm{w\_{d} i s t r}}^{f w d}\right)+T_{\mathrm{t o k\_{a}2a}}^{f w d}+T_{\mathrm{m o e}}^{f w d}. $$ 

Here the terms denote the latencies of plan solving, reroute, weight distribution, token all-to-all, and MoE compute.

The corresponding backward objective is

 $$ \min\quad T_{\mathrm{t o k\_{a}2a}}^{b w d}+T_{\mathrm{m o e}}^{b w d}. $$ 

Backward reuses forward replication and reroute metadata, with replica-specific communication hidden under computation. Thus, only token all-to-all and MoE compute remain on the exposed path, as shown in Fig. 9.

We model the MoE compute terms using the busiest postreroute rank, with  $ T_{moe}^{bwd} \approx 2T_{moe}^{fwd} $ to account for both Wgrad and Dgrad computation.

 $$ T_{\mathrm{m o e}}^{f w d/b w d}\propto\max_{r\in\mathcal{R}}\sum_{e\in\mathcal{E}}u_{e,r}. $$ 

Similarly, token all-to-all is dominated by the busiest sender or receiver rank, and backward follows the same imbalance pattern as forward under the same load distribution.

 $$ T_{\mathrm{t o k}_{-}\mathrm{a2a}}^{f w d/b w d}\propto\max_{r\in\mathcal{R}}\max\left(\sum_{e\in\mathcal{E}}\lambda_{r,e},\sum_{e\in\mathcal{E}}u_{e,r}\right). $$ 

In training, the number of tokens sent by each rank  $ \sum_{e} \lambda_{r,e} $ is fixed by the microbatch shape and parallelism configuration; in prefill, it is upper-bounded by the chunked-prefill size.

Since weight-distribution latency is dominated by the rank hosting the hottest main experts, we approximate its cost by

 $$ T_{w_{-}\mathrm{d i s t r}}^{f w d}\propto\max_{r\in\mathcal{R}}\sum_{e\in\mathcal{E}_{r}}\left(\left|\mathcal{H}(e)\right|-1\right), $$ 

Constraints. First, main expert placement is immutable. Second, each rank has a redundant-slot budget of  $ N_{slot} $, and no logical expert may appear more than once on the same rank. Third, the backward communication introduced by replicas must be fully hidden to ensure no visible overhead is created in backward. Fourth, we additionally require every newly created replica to carry at least a quota of  $ u_{min} $.

### 4.4 Practical Challenges

Control Plane: Tiny Decision Window. Real-time balancing uses exact load and thus avoids prediction error. However, solving the plan must deliver high balancing quality under a tight latency budget. We resolve this challenge in §5.

- Combinatorial Decision Space at Large-EP. Prior systems decouple placement and reroute. Placement is planned ahead with sufficient budget, while online reroute either applies round-robin allocation or patches prediction drift under strict replica-count constraints [13]. With exact load, optimal balance requires replication to provision reroute capacity with flexible replica candidates, substantially enlarging the decision space at large-EP.

-  $ \underline{\text{Robustness to Non-Stationary Loads.}} $ Hot experts can shift quickly across microbatches. The solver must remain stable and fast under frequent distribution changes, rather than overfitting to transient patterns.

Data Plane: RSN Bandwidth Underutilization. RSNs offer high scale-up bandwidth, yet balancing traffic is asymmetric and highly dynamic, exposing new system bottlenecks. Existing communication stacks are optimized for static, predictable collectives and adapt poorly to the irregular traffic in UltraEP. We resolve this challenge in §6.

- Magnified Non-Payload Overhead. For irregular weight or gradient synchronization on RSNs, the bottleneck shifts from link bandwidth to control-path overheads, including task tiling and pipelining, data staging, and dynamic addressing, preventing bandwidth saturation. Blindly scaling up parallelism is wasteful and can contend with overlapped backward computation for the same resources.

-  $ \underline{\text{Fan-Out Bottleneck of Hot Experts}} $. Expert replication induces a dynamic subgroup multicast pattern. Under largeEP and skewed load, popular main experts with considerable replicas can incur large fan-out overhead that offsets balancing gains. Some RSNs support offloading multicast to the switch, but this typically assumes predetermined communication groups and delivery modes. In contrast, expert replication yields sparse and volatile groups that can change across layers and microbatches.

## 5 Quota-Driven Planning

UltraEP plans balancing as a joint replication-reroute problem driven by exact runtime load. Instead of deciding replicas first and then patching them with a separate reroute policy, we directly solve the final per-instance load quota U. Replication materializes the physical instances needed to realize U, and reroute then induces a rank-wise split q consistent with the quota targets. Algorithm 1 depicts the full picture.

### 5.1 Replication

Threshold Formulation. Let  $ \lambda_e = \sum_{r \in \mathcal{R}} \lambda_{r,e} $ denote the total load of expert  $ e $, and  $ \ell_r = \sum_{e \in \mathcal{E}_r} \lambda_e $ the initial load on rank  $ r $. We seek the smallest load threshold  $ \tau $ such that every rank can be brought below  $ \tau $ using replications alone. For a candidate  $ \tau $, define

 $$ \operatorname{e x c}_{r}(\tau)=\operatorname*{m a x}(\ell_{r}-\tau,0),\qquad\operatorname{s l k}_{r}(\tau)=\operatorname*{m a x}(\tau-\ell_{r},0). $$ 

Here  $ \text{exc}_r(\tau) $ and  $ \text{slk}_r(\tau) $ denote the excess load rank  $ r $ must shed and slack load it can still absorb, respectively. A threshold  $ \tau $ is feasible if excess load can be reassigned from overloaded ranks to admissible ranks without violating slack, the per-rank slot budget, or the no-duplicate constraint, such that every rank ends with load at most  $ \tau $.

Quota Construction. UltraEP binary-searches  $ \tau $ between the average rank load and the initial maximum rank load, and runs a greedy feasibility oracle for each probe. For a candidate  $ \tau $, the oracle visits overloaded ranks by descending residual excess and their main experts by descending  $ \lambda_e $. It transfers as much load as possible from the hottest remaining expert to the admissible rank with the largest slack, subject to quota floor  $ u_{min} $. Accepted transfers both create a replica and update its quota in the temporary plan  $ \tilde{U} $, so the placement already encodes useful reroute capacity. If all residual excess is drained, the probe records  $ \tilde{U} $ and searches for a smaller threshold; otherwise the probe is infeasible and the search moves upward.  $ \underline{\text{Why efficient}} $: By using quota as the coupling variable, each probe reserves reroute capacity while choosing replicas. This avoids enumerating replica sets or token-level routes, and prevents ineffective replicas that would satisfy placement heuristics but receive little traffic.

### 5.2 Reroute

Quota Decomposition with Locality. Once U is fixed, reroute no longer revisits the balancing objective; it only materializes a source-wise split Q whose aggregate load matches the solved quotas. For each expert, UI traEP first lets tokens originating from the same host rank consume that host's quota. Prioritizing local quota only changes which source rank consumes a solved quota, not the quota itself. Therefore, token locality reduces cross-rank traffic without breaking the solved threshold. Reroute then distributes the residual source demand over the remaining quotas in proportion to their residual capacity, with deterministic rounding to preserve both per-source demand and per-instance quota.

Token Assignment. Quotas specify aggregate source-to-instance counts, whereas all-to-all dispatch requires a per-token destination. Each rank stores the resulting decomposition as cumulative quotas ordered by the physical instances of each logical expert with a lightweight prefix scan. During dispatch, the j-th local token of pair  $ (r, e) $ is sent to the first physical instance whose cumulative quota covers j. This reduces token assignment to a small, rank-localized upper-bound lookup, independent of the optimization procedures.

### 5.3 GPU-Native Solving

UltraEP implements quota solving fully on device, avoiding CPU synchronization and device-host metadata movement on the hot path. The main challenge is that the algorithm is not a simple data-parallel scan: each binary-search probe mutates excess, slack, slot occupancy, and per-expert replica

Algorithm 1: Replication&Reroute Joint Solving

Input: Load $\Lambda = \{\lambda_{r,e}\}$, $N_{\text{slot}}$, quota floor $u_{\text{min}}$

Output: Slot assignment $X$, quotas $U$, reroute split $Q$

1 Function SolveReplication($\Lambda$, $N_{\text{slot}}$, $u_{\text{min}}$)

2 Precompute $\lambda_{e} \leftarrow \sum_{r} \lambda_{r,e}$ and $\ell_{r} \leftarrow \sum_{e \in \mathcal{E}_{r}} \lambda_{e}$

3 $\tau_{\text{lo}} \leftarrow \left\lceil \frac{1}{R} \sum_{r} \ell_{r} \right\rceil$, $\tau_{\text{hi}} \leftarrow \max_{r} \ell_{r}$

4 while $\tau_{\text{lo}} < \tau_{\text{hi}}$ do

5 $\left\lceil \frac{\tau \leftarrow \left\lfloor \frac{\tau_{\text{lo}} + \tau_{\text{hi}}}{2} \right\rfloor}{2} \right\rceil$

6 $exc_{r} \leftarrow \max(\ell_{r} - \tau, 0)$, $\text{slk}_{r} \leftarrow \max(\tau - \ell_{r}, 0)$

7 Initialize $\tilde{u}_{e,h(e)} \leftarrow \lambda_{e}$ and $\tilde{u}_{e,t} \leftarrow 0$ for $t \neq h(e)$

8 $foreach\ overloaded\ rank\ r\ in\ descending\ exc_r$ do

9 $foreach\ main\ expert\ e \in \mathcal{E}_{r}$ in descending $\lambda_{e}$ do

10 $cap_{e} \leftarrow remaining\ transferable\ load\ of\ e$

11 while $exc_{r} > 0$ and $cap_{e} > 0$ do

12 $\left\lceil \frac{\mathcal{T} \leftarrow \text{admissible}\ host\ ranks\ under\ slack}{\text{slot, and no-duplicate\ constraints}}$

13 if $\mathcal{T} = \emptyset$ then break

14 $t^{\star} \leftarrow \arg\max_{t \in \mathcal{T}}\ \text{slk}_{t}$

15 $\delta \leftarrow \min(exc_{r}, \text{slk}_{t^{\star}}, cap_{e})$

16 if $\delta < u_{\min}$ then break

17 $\tilde{u}_{e,h(e)} \leftarrow \tilde{u}_{e,h(e)} - \delta$

18 $\tilde{u}_{e,t^{\star}} \leftarrow \tilde{u}_{e,t^{\star}} + \delta$

19 $exc_{r} - \delta$, $\text{slk}_{t^{\star}} - \delta$, $cap_{e} - \delta$

20 if $\sum_{r} exc_{r} = 0$ then

21 $U \leftarrow \tilde{U}$, $\tau_{\text{hi}} \leftarrow \tau$ // Feasible

22 Materialize $\tilde{U}$ into slot assignment $X$

23 else

24 $\left\lfloor \frac{\tau_{\text{lo}}}{\tau} \leftarrow \tau + 1\right\rfloor$ // Infeasible

25 return $X, U$

26 Function SolveReroute($\Lambda, U$)

27 $foreach\ logical\ expert\ e \leftarrow \mathcal{H}(e)$ do

28 $foreach\ host\ rank\ t \in \mathcal{H}(e)$ do

29 $q_{t,e,t} \leftarrow \min(\lambda_{t,e}, u_{e,t}) // Consume\ local\ quota$

30 $\hat{\lambda}_{t,e} \leftarrow \lambda_{t,e} - q_{t,e,t}$ // Residual demand

31 $\tilde{u}_{e,t} \leftarrow u_{e,t} - q_{t,e,t}$ // Residual quota

32 $foreach\ source\ rank\ r\ with\ \hat{\lambda}_{r,e} > 0\ do$

33 $foreach\ host\ rank\ t \in \mathcal{H}(e)$ with $\tilde{u}_{e,t} > 0$ do

34 $\left\lfloor \frac{q_{r,e,t} \leftarrow \text{round}\left(\hat{\lambda}_{r,e} \times \frac{\tilde{u}_{e,t}}{\sum_{t^{\prime}} \tilde{u}_{e,t^{\prime}}}\right)}{\text{return } Q}\right\rfloor$

35 Materialize $Q = \{q_{r,e,t}\}$ with per-token assignment.

36 $return Q$

37 $(X, U) \leftarrow \text{SolveReplication}(\Lambda, N_{\text{slot}}, u_{\min})$

38 $Q \leftarrow \text{SolveReroute}(\Lambda, U)$

39 return $X, U, Q$

sets, while the greedy oracle has sequential dependencies across accepted transfers. U1traEP exploits warp-level parallelism and data locality. With one cooperative thread block on a single SM, it stages the load matrix and placement state in shared memory, evaluates multiple threshold probes across warps, and uses warp-level reductions to find admissible high-slack targets under the slot and no-duplicate constraints. The same kernel emits the final slot mapping,

quotas, and cumulative reroute metadata, turning quota solving from a CPU-side combinatorial search into a compact GPU-resident feasibility problem.

## 6 RSN-Native Balancing Communication

UltraEP's balancing traffic is a runtime-adaptive sparse transfer graph over RSN scale-up fabrics, rather than a regular collective. It serves two paths: (1) both forward weight distribution and backward redistribution from each main expert to remote replicas, and (2) backward gradient reduction from those replicas back to main experts. The main goal is therefore high effective bandwidth under a volatile per-layer plan, not merely peak link rate. We optimize the two bottlenecks identified in §4.4: non-payload overhead (§6.1) and hot-expert fan-out (§6.2).

### 6.1 Persistent Tile Streaming for Data Transfers

Both weight distribution and gradient reduction use the same execution unit: the weight or gradient of each expert is divided into fixed-size tiles, and the solved placement plan is compiled into device-resident transfer tasks over these tiles. Instead of issuing a transfer per replica, UltraEP runs a persistent kernel whose thread blocks repeatedly pull the next tile from the global task stream. For weight distribution, each source tile is staged once into shared memory and stored to all remote replica destinations. For gradient reduction, gradient tiles from remote replicas are loaded and accumulated into the local gradient buffer of main experts, and then cleared in place for reuse in later layers. The kernels double-buffer the shared-memory tile within each thread block: while tile i is being stored or reduced, the block fetches the next tile index and starts the load for tile i+1. Thus, plan-dependent task lookup, address translation, and synchronization overhead are folded into the tile pipeline and hidden by data movement, rather than exposed as separate control steps for every replica transfer.

Overlap-Aware Footprint. The tile-streaming kernels expose the number of resident thread blocks as the main resource knob, which is sized with the overlap window. On the forward critical path, weight distribution launches sufficient thread blocks to increase in-flight tile loads and remote stores. On overlapped backward paths, the footprint is bounded explicitly with configurable SM residency. The shared memory usage is also bounded to the active pipeline buffers, to minimize the contention with other compute-intensive backward kernels scheduled on the same SM. Thus UltraEP can spend more occupancy on the hot path to saturate RSN scale-up bandwidth, while preserving enough headroom for concurrent overlapped kernels during backward.

### 6.2 Chunk Streaming Relay for Hotspot Fan-Out

Persistent tile streaming keeps each single transfer efficient, but a hot expert can still bottleneck on fan-out traffic. The

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3e1d4525-d5ec-4ea9-9cbd-207a9d2ff2e1/markdown_3/imgs/img_in_chart_box_636_140_1110_582.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A07Z%2F-1%2F%2F3f2dca0ffbde36ed7020cf522386fc922ecc6bbaf208a9de82af6d69fe3b01bd" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) Chunk Streaming Two-Stage Relay</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10. Relay schemes for hot expert fan-out, supposing one expert on rank 0 that multicasts to replica ranks 1–9, with ranks 2, 5, and 8 selected as relays. For clarity, the figure omits leaf ranks and finer-grained tiles. Each rank displays the state of send/receive channels along the timeline.</div> </div>


exposed bound is sender-side: each rank has at most  $ N_{slot} $ inbound replicas, but may need to push several hot experts to many destinations. For experts whose replica count exceeds the relay threshold, UltraEP builds a lightweight two-stage relay: the source rank first seeds a small relay set, and each relay then forwards to its assigned leaves. The relay frontier is chosen near  $ \sqrt{|H(e)|} - 1 $, which approximately balances the two stages and reduces the source's critical fan-out accordingly. The relay scheduling works on chunks of consecutive tiles rather than whole experts, so a relay rank can forward a chunk immediately after it arrives. After all tiles of a stage-one chunk reach the relay rank, the kernel writes the per-chunk ready flag; stage two waits on the corresponding flag and immediately sends that chunk from the local relay buffer to its leaves. As shown in Fig. 10, this chunk-level streaming pipelines the two stages without waiting for the whole expert or introducing global inter-stage barriers.

Load-Aware Relay Scheduling. The kernel builds the relay topology that balances outgoing traffic of all ranks. It first tracks the volume of sending bytes assigned to each rank by the replication plan, then processes relay-eligible hot experts one by one. For each, it selects first-stage relays from the expert's replica ranks with the smallest sending volume. The remaining replicas are attached to the relays whose sending volume would remain smallest after taking the new leaf. Before moving to the next hot expert, the sending volumes of the source rank and its relays are updated to the send

<div style="text-align: center;"><div style="text-align: center;">Table 2. RSN configuration.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>Value</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GPUs per rack | server</td><td style='text-align: center; word-wrap: break-word;'>64 | 4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Peak BF16 FLOPs</td><td style='text-align: center; word-wrap: break-word;'>2250 TFLOPS/GPU</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GPU memory | bandwidth</td><td style='text-align: center; word-wrap: break-word;'>190 GB | 8 TB/s</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>CPU memory | bandwidth</td><td style='text-align: center; word-wrap: break-word;'>960 GB | up to 512 GB/s</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Intra-rack bandwidth</td><td style='text-align: center; word-wrap: break-word;'>900 GB/s</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Inter-rack bandwidth</td><td style='text-align: center; word-wrap: break-word;'>400 Gbps</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 3. Evaluated models and parallelism settings.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model (Params)</td><td style='text-align: center; word-wrap: break-word;'>Layers (All/MoE)</td><td style='text-align: center; word-wrap: break-word;'>Experts (Top-k)</td><td style='text-align: center; word-wrap: break-word;'>Parallelism (Training | Serving)</td><td style='text-align: center; word-wrap: break-word;'>$ N_{slot} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GLM4.5-106B-A12B [57]</td><td style='text-align: center; word-wrap: break-word;'>46 / 45</td><td style='text-align: center; word-wrap: break-word;'>128 (8)</td><td style='text-align: center; word-wrap: break-word;'>EP64-DP2 (128 GPUs) | -</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Qwen3-235B-A22B [62]</td><td style='text-align: center; word-wrap: break-word;'>94 / 92</td><td style='text-align: center; word-wrap: break-word;'>128 (8)</td><td style='text-align: center; word-wrap: break-word;'>EP64-DP4 (256 GPUs) | EP64 (64 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GLM4.7-358B-A32B [17]</td><td style='text-align: center; word-wrap: break-word;'>92 / 89</td><td style='text-align: center; word-wrap: break-word;'>160 (8)</td><td style='text-align: center; word-wrap: break-word;'>- | EP40 (40 GPUs)</td><td style='text-align: center; word-wrap: break-word;'>4</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V3-671B-A37B [8]</td><td style='text-align: center; word-wrap: break-word;'>61 / 60</td><td style='text-align: center; word-wrap: break-word;'>256 (8)</td><td style='text-align: center; word-wrap: break-word;'>EP64-PP4 (256 GPUs) | -</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RefMoE-288B-A16B</td><td style='text-align: center; word-wrap: break-word;'>46 / 45</td><td style='text-align: center; word-wrap: break-word;'>256 (8)</td><td style='text-align: center; word-wrap: break-word;'>EP32-PP4-DP20 (2560 GPUs) | -</td><td style='text-align: center; word-wrap: break-word;'>4</td></tr></table>

for relays and leaves, respectively. This scheduling only decides the relay trees, and each edge still adopts the chunk streaming transfer. In this way, the hot expert's fan-out is split across ranks with spare sending capacity.

## 7 Implementation

We design UltraEP as a standalone runtime decoupled from both training/serving frameworks and MoE token all-to-all backends. The core library contains about 9.6K lines of C++ (including device kernels) and Python code. We integrate UltraEP into Megatron-LM [56] for training and SGLang [70] for serving; both stay below 1K lines of additional code. We use DeepEP [9] (hybrid-ep branch optimized for intra-rack communication, v1.2.1+7febc6e) for token dispatch/combine in both frameworks. Being fully on-device, UltraEP avoids host-device transfers and preserves the graph capturing of device operations.

RSN Memory Semantics. For communication over RSN scale-up fabrics, we adopt GPU-initialized, one-sided peer-memory access. At initialization, all ranks allocate symmetric buffers for redundant weights/gradients, placement/load metadata, and other flags, then resolve intra-RSN peer handles into device-resident address tables. Transfer kernels consume compact task descriptors and access peer buffers through load/store primitives.

End-to-End Integration. UltraEP maintains redundant experts as layer-shared internal buffers, while persistent model states of main experts are backed by external frameworks. These redundant experts are excluded from framework-side parameter/gradient buckets, optimizer state, and checkpoints. After weight initialization in SGLang or bucket construction in Megatron-LM, UltraEP lazily registers the weight and gradient pointers of main experts during model forward. For backward, UltraEP dynamically assigns each in-flight MoE invocation a virtual layer ID, which hashes the placement and reroute metadata with the specific (real layer, microbatch) in a ring buffer. Carried through torch.autograd, this ID allows backward weight re-materialization and gradient reduction to retrieve the matching forward balancing plan from UltraEP's internal state. By setting the ring size to the maximum in-flight microbatches, we accommodate PP and virtual PP [37] while keeping UltraEP agnostic to PP scheduling details across microbatches and stages. Because UltraEP only operates within EP groups, it remains orthogonal to attention-side DP, TP, and model-wide DP.

## 8 Evaluation

### 8.1 Setup

Testbed Our evaluation runs on a public-cloud RSN cluster, where each rack contains 64 GPUs (16 servers). Table 2 summarizes the hardware attributes of the RSNs. For research prototyping, serving prefill uses one rack, whereas training uses two or four racks. We also perform a production-scale MoE training with 2560 GPUs.

Models and Parallelism We evaluate five MoE models spanning diverse scales, sparsity levels, and parallelism configurations. Table 3 summarizes their key characteristics. All experiments use bf16 precision. For  $ \underline{\text{serving}} $, we evaluate Qwen3-235B [62] and GLM4.7-358B [17]. Each runs a prefill server within one rack, under EP64 or EP40, DP attention, and a chunked prefill size of 4K. For  $ \underline{\text{training}} $, we benchmark GLM4.5-106B [57] on 128 GPUs (2 racks), and Qwen3-235B [62] plus DeepSeek-V3 [8] on 256 GPUs (4 racks). In production, we train an in-house model called RefMoE-288B on 2560 GPUs (40 racks). Training uses intra-rack EP, with DP- or PP-based inter-rack scaling.

Training Recipes. For prototyping, we train the three open-source models with Megatron-LM, disabling system-side balancing while saving intermediate checkpoints for evaluation. Each run lasts about 4500 global batches, with the batch size ramping from 1024 to 5120. For production scalability, we train RefMoE-288B with our internal training stack and enable UltraEP. The prototyping and production training runs use 200B and 15T tokens, respectively, sampled from our high-quality in-house corpus. GLM4.5-106B and Qwen3-235B use the GShard load-balancing loss with weight  $ 10^{-2} $, whereas DeepSeek-V3 and RefMoE follow the DeepSeek recipe with routing bias update speed  $ 10^{-3} $ and sequence-level loss weight  $ 10^{-4} $. Training the three prototyping models consumes about 77.7K GPU hours in total, while the production run consumes about 1.5M GPU hours.

Serving Workloads. We construct queries from realistic reasoning workloads: (1)  $ \underline{\text{STEM}} $, including coding (Codeforces [5], SWE-bench [22]), mathematics (DAPO-Math-17K

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_163_163_461_341.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A55Z%2F-1%2F%2F9602d7f652d1d8f19f35446c305a2ad1de81b6d1859541fba4e0556359bc316b" alt="Image" width="24%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_480_170_761_341.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A55Z%2F-1%2F%2F61458cf110f50297bd58c5d4683586e95204966ed6a539407cb120f99353ba74" alt="Image" width="22%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_181_347_462_481.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A55Z%2F-1%2F%2F8f183f8ce29972097724dafcff335b98fa0c8e09f9784c1acb7dadd63e5d89ba" alt="Image" width="22%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_779_170_1059_341.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A56Z%2F-1%2F%2Fab3cadac3c2c900fb88439ccc970f343fe0768c9fab3b73cd70431b742446693" alt="Image" width="22%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) GLM4.5-106B-A12B</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_481_348_760_481.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A56Z%2F-1%2F%2F06ecbbd533cc0085eccadca443593a43b1d37c87db5c8576d544ac039e08e5c1" alt="Image" width="22%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Qwen3-235B-A22B</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_780_347_1059_481.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A57Z%2F-1%2F%2Fc741494ecdf8ab638cc9f898d8735eca1ba9b6f9d9502da35795b57b307019e2" alt="Image" width="22%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(c) DeepSeek-V3-671B-A37B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 11. End-to-End Training Performance: Varying throughput across 20 training iterations on three models.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_1/imgs/img_in_chart_box_128_572_1091_832.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A57Z%2F-1%2F%2F5821a117fa94cf7f064eaa75498a4ded92ce319ad85e3e88ee1dd3f39d2b6426" alt="Image" width="78%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Qwen3-235B-A22B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">(b) GLM4.7-358B-A32B</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12. End-to-End Prefill Performance: RPS-mean TTFT trade-offs on two data domains and two models.</div> </div>


[65]), science (GPQA [49], OpenScience [41]), and (2)  $ \underline{\text{Mixed,}} $ with additional multi-task, long-context queries from LongBench [3]. Input lengths range from several hundred to tens of thousands of tokens. We generate traces with a Poisson arrival process at different request rates.

Baselines. We compare UltraEP against the following baselines, with tuned compatibility on the underlying RSNs.

Megatron-LM [56]: dev branch, commit e93814b.

- LPLB [13]: a linear-programming solver that augments EPLB with reroute adjustment for each microbatch in training. It enforces at most one replica per expert to reduce overhead. We pair it with EPLB in Megatron-LM.

- SGLang [70]: main branch, v0.5.9+bbe9c7e.

- EPLB+ (w/ exact load): to isolate the benefit of our exact-load quota solving, we replace UltraEP's planning with

- EPLB [12]: a widely used algorithm for computing balanced expert placement plans, based on recent load. We optimize its integration into SGLang and Megatron-LM on RSNs for negligible balancing overhead. We use 50 prefill steps and 3 global batches as the rebalancing frequency for serving and training, respectively. standard EPLB and round-robin reroute while keeping the communication mechanism unchanged.

- Ideal: a force-balanced upper bound in Megatron-LM and SGLang, where we modify the router to dispatch tokens evenly across experts for perfect balancing.

Metrics. For  $ \underline{\text{training}} $, we report achieved throughput in TFLOPS/GPU by resuming late-stage checkpoints and running a short continuation window representative of the whole training process. This avoids resource-intensive full training of every balancing baseline. For  $ \underline{\text{serving}} $, we report overall prefill latency, i.e., TTFT as a function of requests per second (RPS). We also report per-rank max/mean imbalance ratios, averaged across all layers and batches.

### 8.2 End-to-End Performance

Across training and serving prefill, UltraEP sustains an average 94.6% and 93.9% of the ideal performance and consistently outperforms all baselines under varying load.

Training (Fig. 11). To evaluate steady-state training performance, each baseline resumes the same model checkpoint at the  $ 3500^{th} $ global batch and runs for 20 more, which is long

UltraEP : Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_2/imgs/img_in_chart_box_115_145_353_353.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A59Z%2F-1%2F%2F5bffa8bd2c3209512e121ebef3ded0c0816de1ef84ff1aefa11e30653737efe9" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Forward</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_2/imgs/img_in_chart_box_357_145_580_353.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A26%3A59Z%2F-1%2F%2Fa874e9a1cd1b3a0d13860865666c72b88e1bf3b777758a264da85d341acd0a12" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Backward</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 13. Latency breakdown of forward and backward passes during Qwen3-235B-A22B training.</div> </div>


enough to cover multiple EPLB balancing intervals and capture the dynamic load changes. On all three models, UltraEP keeps the average per-rank imbalance at only 1.01–1.03 after balancing and delivers stable throughput across global batches. In contrast, baseline throughput oscillates visibly because their balancing plans lag the realized hot experts and the resulting stragglers change over time. Averaged across three models, EPLB, LPLB, EPLB+, and UltraEP improve throughput by 20%, 12%, 29%, and 42% over Megatron-LM, respectively. LPLB is constrained by its limited replica budget and solving overhead. For DeepSeek-V3 (c), routing compensation reduces the overall imbalance but enlarges short-term load swings ( $ §3 $), where EPLB and LPLB show similar or even worse performance than Megatron-LM, while UltraEP remains above 96% of the ideal. The remaining gap to force-balancing mainly comes from uneven routing in realistic MoE training, instead of rank-level imbalance or hot-path balancing overhead; we further analyze this in  $ §8.3 $.

Serving Prefill (Fig. 12) Prefill load is even more skewed and non-stationary than training because request semantic domains, prompt lengths, batch composition, and arrival times all change drastically. Under this stronger turbulence, UltraEP yields larger gains, and still reaches 90%–97% of ideal throughput. Compared with SGLang and EPLB, UltraEP achieves 1.56× and 1.29× throughput, respectively. UltraEP also consistently outperforms EPLB+, with 5%–24% gains. To ensure identical load conditions in balancing quality comparisons, we record the full routing trace of SGLang under full load, and replay it under other evaluated balancing algorithms. UltraEP sustains 1.01–1.04 realized imbalance across all models and domains.

### 8.3 Latency Breakdown

In Fig. 13, we decompose the forward and backward latency of Qwen3-235B-A22B training, averaged per MoE layer, to illustrate the impact of UltraEP in depth. Without balancing, Megatron-LM suffers large inflation in both MoE compute and token all-to-all. With UltraEP, we first inspect the non-MoE part. Compared with the ideal, the extra latency is 0.33 ms in forward and negligible in backward, which constitutes

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_2/imgs/img_in_chart_box_645_146_1105_351.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A00Z%2F-1%2F%2Fae7ecabe13d98ba358fd38ffc52cca145dc8da28604b86c38a9b6eec6a52c688" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Training (GLM4.5-106B-A12B) (b) Prefill (Qwen3-235B-A22B)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 14. Breakdown of peak GPU memory.</div> </div>


only 1.8 % of the total latency. This indicates minimized hot-

path overhead and the effectiveness of overlapping. The MoE

compute term is already close to the ideal, with slight con-

trol overhead induced by redundant physical experts. This

confirms that rank-level load imbalance is mostly removed.

For the remaining token all-to-all term, ULtraEP increases la-

tency by 33 % and 10 % in forward and backward, respectively.

This stems from uneven token routing in reality, distinct

from synthetic uniform dispatch in the ideal. For DeepEP,

this irregularity translates into minor stalls within its internal

token dispatch pipelines. Overall, ULtraEP eliminates

most load imbalance with negligible hot-path overhead and

moderate increase in compute and communication latency.

### 8.4 Activation Memory Footprint

Besides latency, balancing also reshapes the peak activation footprint, especially on the hottest receiving ranks. Fig. 14 breaks down the peak GPU memory in both training and prefill for two models and highlights the MoE-related activation component. For training, we disable activation checkpointing $ ^{1} $ to expose the layer-accumulated activation upper bound, and the witnessed peak is during initial stages with high load skewness. In contrast, serving only keeps transient activation of the current layer during forward. Without balancing, we observe  $ 2\times $ and  $ 11\times $ higher peak memory of MoE activation than the ideal for training and serving, respectively. By flattening receive-side hot spots, UltraEP substantially reduces the MoE activation peak and remains close to the ideal. This directly lowers out-of-memory risk, improves model scaling headroom, and can avoid the extra performance loss from activation checkpointing.

### 8.5 Ablation Study

Balancing Quality. We compare our quota solver with EPLB+ to isolate its benefits. Fig. 15 shows comprehensive balancing quality, while Table 4 summarizes other relevant metrics. Across all training and prefill evaluations, UltraEP demonstrates a distribution closer to the ideal and a much smaller tail than EPLB+. Under severe initial imbalance and

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_132_144_348_236.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A01Z%2F-1%2F%2Fde6dbda0841f00f1bdb37924be724fcf39183ece067f85ca03631366eed81c3d" alt="Image" width="17%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_356_144_582_237.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A01Z%2F-1%2F%2F3341a3d5abfcd2c2d91b44f05ab14a379cd897c303f86401e4738ad441872c15" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_116_240_582_379.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A02Z%2F-1%2F%2F9ae2185fb9f0bc2d7f8fcdd122d3986b98192f8c16261cd84cde208eaea9bd3a" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(Total Experts, EP Size,  $ N_{slot} $)  $ \times $ Init Imbalance</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 15. In-depth comparison of balancing quality between EPLB+ and UltraEP.  $ \underline{\text{Upper}} $: imbalance distribution of all training and prefill evaluations;  $ \underline{\text{Lower}} $: simulated balancing effect across various MoE, EP, and redundancy settings. The initial load is synthesized with a power-law distribution that resembles realistic skewness in MoE routing.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Table 4. Balancing metrics averaged across simulations in Fig. 15, including solving time, consumed redundant slots, maximum replica fan-out, and traffic ratio (which denotes effective in-flight tokens not absorbed by local ranks).</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metrics (Avg)</td><td style='text-align: center; word-wrap: break-word;'>EPLB+</td><td style='text-align: center; word-wrap: break-word;'>Ours</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Result Imbalance</td><td style='text-align: center; word-wrap: break-word;'>1.19</td><td style='text-align: center; word-wrap: break-word;'>1.03</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Solving Time (ms)</td><td style='text-align: center; word-wrap: break-word;'>0.153</td><td style='text-align: center; word-wrap: break-word;'>0.111</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \sum_{e}|H(e)| $</td><td style='text-align: center; word-wrap: break-word;'>107</td><td style='text-align: center; word-wrap: break-word;'>45</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>$ \max_{e}|H(e)| $</td><td style='text-align: center; word-wrap: break-word;'>8.5</td><td style='text-align: center; word-wrap: break-word;'>6.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>In-flight Token Ratio</td><td style='text-align: center; word-wrap: break-word;'>99.9 %</td><td style='text-align: center; word-wrap: break-word;'>96.0 % (98.4 % w/o locality)</td></tr></table>

tighter replica budget, EPLB+ shows much higher imbalance up to 1.4, while UltraEP still keeps it below 1.1. At the same time, UltraEP saves solving latency by 27.4%, consumes 57.9% fewer redundant slots, and reduces token traffic by 3.9% with locality. This comes from UltraEP's direct optimization of the post-reroute load bound, which is the actual objective of balancing, rather than the pre-reroute imbalance that EPLB+ focuses on. Unlike EPLB+, which blindly replicates experts based on pre-reroute hotness, UltraEP only materializes a replica when it brings sufficient balancing gain. This accounts for UltraEP's resource efficiency, which significantly reduces expert replication traffic.

Communication Performance. To isolate the effectiveness of our purpose-built, RSN-oriented communication optimizations, we adapt mainstream communication backends with RSN support for expert replication and compare them with UltraEP under identical balancing plans. We tune DeepEP for expert transfer on top of its original token-dispatch substrate, and use PyTorch distributed [28] batch send/recv as a more general baseline. As shown in Fig. 16, UltraEP shows  $ 3.1 \times -5.5 \times $ speedup over torch. distributed and DeepEP under all imbalance levels. For large-fan-out experts under

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_645_147_1104_338.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A02Z%2F-1%2F%2Fd427930952d1f6c5dc2379054b14c95f8e1fe7b076cc0914aa3dbc0bfb869cbb" alt="Image" width="37%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Init Imbalance | # of Relay-enabled Main Experts (Ours)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 16. Communication latency of expert-weight distribution under various imbalance levels (as in Fig. 15), comparing PyTorch distributed [28] batch send/recv, DeepEP, the no-relay ablation, and UltraEP, on Qwen3-235B and EP64.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_645_500_840_685.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A02Z%2F-1%2F%2F59466804dd03dc2cd73ab6fd020390eeed122943f7df915f72c2c519922b3152" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) LM Loss</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//cc8c7392-0654-47d9-b2da-1a048f29d5ba/markdown_3/imgs/img_in_chart_box_847_502_1103_684.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-30T03%3A27%3A02Z%2F-1%2F%2F7b48c8296b3272910d4ccce047247919585fdc29bacc7bc7ebcde5e0ac08bbb4" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Throughput</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 17. Throughput and loss of 2560-GPU RefMoE-288B training with UltraEP enabled. Panel (b) plots the stable training phase after batch-size ramp-up. We sample no-balancing throughput from continuation-run intervals with UltraEP disabled. For the ideal, we report the best measured force-balanced throughput to factor out environmental variability in thousand-GPU training.</div> </div>


high imbalance, enabling relay further provides  $ 1.3 \times -1.8 \times $ gains. As the fan-out degree grows, UltraEP sustains near-constant latency around 0.28 ms, while the no-relay variant shows linearly increasing latency. Under lower imbalance, the adaptive policy keeps relay inactive and incurs only negligible control-path overhead for relay logic. The relay design effectively mitigates the fan-out bottleneck.

### 8.6 Production-Scale MoE Training

To evaluate production scalability, we deploy UltraEP in RefMoE-288B training on 2560 GPUs with intra-RSN EP and inter-RSN DP/PP. As shown in Fig. 17, despite the hardware and network variability at this scale, UltraEP sustains over 92% of the force-balanced throughput, significantly enhancing stability with an average gain of 9.6% compared to no-balancing. The loss curve follows the expected pretraining trajectory because UltraEP changes only the physical execution logic while preserving training semantics. These results demonstrate that UltraEP can scale smoothly to thousand-GPU MoE training on larger RSN clusters, while maintaining near-optimal load balancing and convergence.

## 9 Related Work

System-Side MoE Load Balancing. EPLB [12] and LPLB [13] are standalone balancers agnostic to load acquisition, computing expert layouts or reroutes with given load. They are widely deployed, e.g., EPLB is fully supported in SGLang [70] and vLLM [25] for MoE EP serving. Most research systems instead focus on providing such load estimates from history, cross-layer correlation, or profiled execution, then prefetch or re-layout expert shards before exact load is known [18, 31, 32, 38, 64, 67, 68, 72]. These predictive designs lack practicality for highly dynamic fine-grained MoE models at large EP and RSN settings, whereas ULtraEP reacts to realized load to achieve near-optimal balancing.

MoE Computation and Communication Optimization. MoE communication libraries [9, 24, 33] focus on specialized token all-to-all kernels across heterogeneous GPU and NIC platforms. Computation optimizations mainly utilize kernel fusion to improve grouped-GEMM efficiency, or further fuse FFN execution with token dispatch and combine [10, 16]. Other systems overlap MoE compute and token communication with fine-grained scheduling [8, 18, 20, 23, 44, 54, 55, 69]. These optimizations are orthogonal to and can be stacked with ULtraEP for cumulative gains.

## 10 Conclusion

UltraEP enables exact-load expert balancing for large-EP MoE training and serving prefill on RSNs. By coupling quota-based planning with RSN-native expert-state communication, UltraEP reacts to realized routing and performs real-time balancing, while keeping hot-path overhead small. Our evaluation validates its near-ideal throughput, near-optimal balancing quality, and production scalability. Because UltraEP covers both training and inference, the same abstraction can naturally extend to reinforcement learning (RL) pipelines that alternate these two procedures.

## References

[1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI). 117–134.

[2] AMD. 2025. AMD Helios: Advancing Openness in AI Infrastructure Built on Meta’s 2025 OCP Open Rack for AI Design. Technical Report. Advanced Micro Devices, Inc. https://www.amd.com/en/blogs/2025/amd-helios-ai-rack-built-on-metas-2025-ocp-design.html

[3] Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. 2024. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL). 3119–3137. doi:10.18653/v1/2024.acl-long.172

[4] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. 2016. Training Deep Nets with Sublinear Memory Cost. arXiv preprint arXiv:1604.06174 (2016). doi:10.48550/arXiv.1604.06174

[5] Codeforces. 2026. Codeforces. https://codeforces.com/. Official website.

[6] Damai Dai, Chengqi Deng, Chenggang Zhao, R.X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, et al. 2024. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL). 1280–1297.

[7] Google DeepMind. 2025. Gemini 3 Pro Model Card. https://deepmind.google/models/model-cards/gemini-3-pro/

[8] DeepSeek-AI. 2024. DeepSeek-V3 Technical Report. arXiv preprint arXiv:2412.19437 (2024).

[9] DeepSeek-AI. 2025. DeepEP: A high-performance communication library for MoE training and inference. https://github.com/deepseekai/DeepEP.

[10] DeepSeek-AI. 2025. DeepGEMM: Clean and Efficient FP8 GEMM Kernels with Fine-Grained Scaling. https://github.com/deepseek-ai/DeepGEMM.

[11] DeepSeek-AI. 2025. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv preprint arXiv:2501.12948 (2025).

[12] DeepSeek-AI. 2025. EPLB: Expert Parallelism Load Balancer. https://github.com/deepseek-ai/EPLB.

[13] DeepSeek-AI. 2025. LPLB: An early research stage expert-parallel load balancer based on linear programming. https://github.com/deepseekai/LPLB.

[14] Nan Du, Yanping Huang, Andrew M. Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, Barret Zoph, Liam Fedus, Maarten P. Bosma, Zongwei Zhou, Tao Wang, Emma Wang, Kellie Webster, Marie Pellat, Kevin Robinson, Kathleen Meier-Hellstern, Toju Duke, Lucas Dixon, Kun Zhang, Quoc V. Le, Yonghui Wu, Zhifeng Chen, and Claire Cui. 2022. GLaM: Efficient Scaling of Language Models with Mixture-of-Experts. In Proceedings of the 39th International Conference on Machine Learning (ICML). PMLR, 5547–5569.

[15] William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. Journal of Machine Learning Research (JMLR) 23, 120 (2022), 1–40.

[16] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. 2023. MegaBlocks: Efficient Sparse Training with Mixture-of-Experts. In Proceedings of the 6th MLSys Conference.

[17] GLM Team. 2026. GLM-4.7: Advanced Agentic and Reasoning Foundation Models. Technical Report. Zhipu AI. https://docs.z.ai/guides/llm/glm-4.7

[18] Jiaao He, Jidong Zhai, Tiago Antunes, Haojie Wang, Fuwen Luo, Shangfeng Shi, and Qin Li. 2022. FasterMoE: Modeling and Optimizing Training of Large-Scale Dynamic Pre-Trained Models. In Proceedings of the 27th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP). 120–134. doi:10.1145/3503221.3508418

[19] Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Orhan, Prafulla Dhariwal, Mia Xu Chen, Yonghui Chen, Quoc V Lee, Jiquan Ngiam, and Quoc V Le. 2019. GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism. In Advances in Neural Information Processing Systems (NeurIPS).

[20] Changho Hwang, Yongqiang Xiong, Mao Yang, Fan Yang, Peng Cheng, Joe Chau, Prabhat Ram, Jithin Jose, Rafael Salas, Zilong Wang, et al. 2023. Tutel: Adaptive Mixture-of-Experts at Scale. In Proceedings of the 6th MLSys Conference.

[21] Albert Q. Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of Experts. arXiv preprint arXiv:2401.04088 (2024).

[22] Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R. Narasimhan. 2024. SWE-bench: Can Language Models Resolve Real-world GitHub Issues?. In International Conference on Learning Representations (ICLR). https://openreview.net/forum?id=VTF8yNQM66

[23] Chao Jin, Ziheng Jiang, Zhihao Bai, Zheng Zhong, Juncai Liu, Xiang Li, Ningxin Zheng, Xi Wang, Cong Xie, Qi Huang, et al. 2025. Megascale-moe: Large-scale communication-efficient training of mixture-of-experts models in production. arXiv preprint arXiv:2505.11432 (2025).

[24] kvcache-ai. 2026. Mooncake EP and Mooncake Backend. https://github.com/kvcache-ai/Mooncake.

[25] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with Paged Attention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP). 611–626. doi:10.1145/3600006.3613165

[26] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. 2021. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. In International Conference on Learning Representations (ICLR).

[27] Shigang Li and Torsten Hoefler. 2021. Chimera: Efficiently Training Large-Scale Neural Networks with Bidirectional Pipelines. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC). ACM. doi:10.1145/3458817.3476145

[28] Shen Li, Yanli Zhao, Rohan Varma, Omkar Salpekar, Pieter Noordhuis, Teng Li, Adam Paszke, Jeff Smith, Brian Vaughan, Pritam Damania, et al. 2020. PyTorch distributed: experiences on accelerating data parallel training. Proceedings of the VLDB Endowment 13, 12 (2020), 3005–3018.

[29] Heng Liao, Bingyang Liu, Xianping Chen, Zhigang Guo, Chuanning Cheng, Jianbing Wang, Xiangyu Chen, Peng Dong, Rui Meng, Wenjie Liu, et al. 2025. Ub-mesh: a hierarchically localized nd-fullmesh datacenter network architecture. IEEE Micro (2025).

[30] Dennis Liu, Zijie Yan, Xin Yao, et al. 2025. MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core. arXiv preprint arXiv:2504.14960 (2025). doi:10.48550/arXiv.2504.14960

[31] Juncai Liu, Jessie Hui Wang, and Yimin Jiang. 2023. Janus: A Unified Distributed Training Framework for Sparse Mixture-of-Experts Models. In Proceedings of the ACM SIGCOMM 2023 Conference. 486–498. doi:10.1145/3603269.3604869

[32] Xinyi Liu, Yujie Wang, Fangcheng Fu, et al. 2026. LAER-MoE: Load-Adaptive Expert Re-Layout for Efficient Mixture-of-Experts Training.

In Proceedings of the 31st International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS). doi:10.1145/3779212.3790180

[33] Ziming Mao, Yihan Zhang, Chihan Cui, Kaichao You, Zhongjie Chen, Zhiying Xu, Scott Shenker, Costin Raiciu, Yang Zhou, and Ion Stoica. 2026. UCCL-EP: Portable Expert-Parallel Communication. arXiv:2512.19849 [cs.DC] doi:10.48550/arXiv.2512.19849

[34] Meta. 2025. Llama 4 Model Card. http://llama.meta.com/docs/modelcards-and-prompt-formats/llama4/

[35] Meta and NVIDIA Team. 2026. Driving vLLM WideEP and Large-Scale Serving Toward Maturity on Blackwell (Part I). Technical Report. https://vllm.ai/blog/dsr1-gb200-part1

[36] Deepak Narayanan, Aaron Harlap, Amar Phanishayee, Vivek Seshadri, Nikhil R Devanur, Gregory R Ganger, Phillip B Gibbons, and Matei Zaharia. 2019. PipeDream: Generalized Pipeline Parallelism for DNN Training. In Proceedings of the 27th ACM Symposium on Operating Systems Principles (SOSP). 1–15. doi:10.1145/3341301.3359490

[37] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, et al. 2021. Efficient large-scale language model training on gpu clusters using megatronlm. In Proceedings of the international conference for high performance computing, networking, storage and analysis. 1–15.

[38] Xiaonan Nie, Xupeng Miao, Zilong Wang, et al. 2023. FlexMoE: Scaling Large-Scale Sparse Pre-Trained Model Training via Dynamic Device Placement. Proceedings of the ACM on Management of Data (SIGMOD) 1, 1 (2023), 1–19. doi:10.1145/3588964

[39] NVIDIA. 2024. NVIDIA Blackwell Architecture Technical Overview. Technical Report. NVIDIA Corporation. https://www.nvidia.com/en-us/data-center/gb200-nvl72/

[40] NVIDIA. 2025. NVIDIA NVLink and NVLink Switch. Technical Report. NVIDIA Corporation. https://www.nvidia.com/en-us/data-center/nvlink/

[41] NVIDIA. 2025. OpenScience. https://huggingface.co/datasets/nvidia/OpenScience. Dataset card.

[42] NVIDIA. 2026. NVIDIA Vera Rubin POD: Seven Chips, Five Rack-Scale Systems, One AI Supercomputer. Technical Report. NVIDIA Corporation. https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer/

[43] OpenAI. 2025. gpt-oss-120b & gpt-oss-20b Model Card. arXiv preprint arXiv:2508.10925 (2025).

[44] Xinglin Pan, Wenxiang Lin, Lin Zhang, Shaohuai Shi, Zhenheng Tang, Rui Wang, Bo Li, and Xiaowen Chu. 2025. FSMoE: A Flexible and Scalable Training System for Sparse Mixture-of-Experts Models. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS). 524–539. doi:10.1145/3669940.3707272

[45] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. In 51st ACM/IEEE Annual International Symposium on Computer Architecture (ISCA). 118–132.

[46] Penghui Qi, Xinyi Wan, Guangxing Huang, and Min Lin. 2024. Zero Bubble (Almost) Pipeline Parallelism. In International Conference on Learning Representations (ICLR).

[47] Samyam Rajbhandari, Conglong Li, Zhewei Yao, Minjia Zhang, Reza Yazdani Aminabadi, Ammar Ahmad Awan, Jeff Rasley, and Yuxiong He. 2022. DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale. In International Conference on Machine Learning (ICML). PMLR, 18332–18346.

[48] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. 2020. ZeRO: Memory optimizations toward training trillion parameter models. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC). 1–16.

doi:10.1109/SC41405.2020.00024

[49] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. 2024. GPQA: A Graduate-Level Google-Proof Q&A Benchmark. In Conference on Language Modeling (COLM). https://openreview.net/forum?id=Ti67584b98

[50] SGLang. 2025. Deploying DeepSeek with PD Disaggregation and Large-Scale Expert Parallelism on 96 H100 GPUs. Technical Report. The SGLang Team. https://lmsys.org/blog/2025-05-05-large-scale-ep/

[51] SGLang. 2025. EPLB Deployment in SGLang. https://www.lmsys.org/blog/2025-05-05-large-scale-ep/#expert-parallelism-load-balancer

[52] Christopher J Shallue, Jaehoon Lee, Joseph Antognini, Jascha Sohl-Dickstein, Roy Frostig, and George E Dahl. 2019. Measuring the effects of data parallelism on neural network training. Journal of Machine Learning Research (JMLR) 20, 1 (2019), 1–49.

[53] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. In International Conference on Learning Representations (ICLR).

[54] Shaohuai Shi, Xinglin Pan, Xiaowen Chu, and Bo Li. 2023. PipeMoE: Accelerating Mixture-of-Experts through Adaptive Pipelining. In IEEE Conference on Computer Communications (INFOCOM). 1–10. doi:10.1109/INFOCOM53939.2023.10228874

[55] Shaohuai Shi, Xinglin Pan, Qiang Wang, Chengjian Liu, Xiaozhe Ren, Zhongzhe Hu, Yu Yang, Bo Li, and Xiaowen Chu. 2024. ScheMoE: An Extensible Mixture-of-Experts Distributed Training System with Tasks Scheduling over Heterogeneous Networks. In Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys). 236–249. doi:10.1145/3627703.3650083

[56] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. doi:10.48550/arXiv.1909.08053

[57] GLM-4.5 Team, Zhipu AI, and Tsinghua University. 2025. GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models. arXiv preprint arXiv:2508.06471 (2025).

[58] UALink Consortium 2025. UALink 200G 1.0 Specification. UALink Consortium. Open industry standard for scale-up accelerator interconnects.

[59] vLLM. 2025. EPLB Configuration in vLLM. https://docs.vlm.ai/en/latest/serving/expert_parallel_deployment/#expert-parallel-load-balancer-eplb

[60] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. 2024. Auxiliary-loss-free load balancing strategy for mixture-of-experts. arXiv preprint arXiv:2408.15664 (2024).

[61] Zijie Yan, Hongxiao Bai, Xin Yao, Dennis Liu, Tong Liu, Hongbin Liu, Pingtian Li, Evan Wu, Shiqing Fan, Li Tao, et al. 2026. Scalable Training of Mixture-of-Experts Models with Megatron Core. arXiv preprint arXiv:2603.07685 (2026).

[62] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. 2025. Qwen3 technical report. arXiv preprint arXiv:2505.09388 (2025).

[63] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengqiang Li, Chengyuan Li, Dayihao Liu, Fei Huang, et al. 2024. Qwen2 Technical Report. arXiv preprint arXiv:2407.10671 (2024).

[64] Jaehoon Yang, Yushin Kim, Seokwon Moon, Yeonhong Park, and Jae W. Lee. 2026. LIBRA: EFFECTIVE YET EFFICIENT LOAD BALANCING FOR LARGE-SCALE MOE INFERENCE. In International Conference on Learning Representations (ICLR).

[65] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, et al. 2025. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv preprint arXiv:2503.14476 (2025). doi:10.48550/arXiv.2503.14476

[66] Yan Zeng, Chengchuang Huang, Yipeng Mei, et al. 2025. EfficientMoE: Optimizing Mixture-of-Experts Model Training With Adaptive Load Balance. IEEE Transactions on Parallel and Distributed Systems (TPDS) 36, 4 (2025), 677–688. doi:10.1109/TPDS.2025.3539297

[67] Mingshu Zhai, Jiaao He, Zixuan Ma, Zan Zong, Runqing Zhang, and Jidong Zhai. 2023. SmartMoE: Efficiently Training Sparsely-Activated Models through Combining Offline and Online Parallelization. In USENIX Annual Technical Conference (ATC). 961–975.

[68] Junyi Zhang, Chuanhu Ma, Xiong Wang, and Yuntao Nie. 2025. PopFetcher: Towards Accelerated Mixture-of-Experts Training Via Popularity Based Expert-Wise Prefetch. In USENIX Annual Technical Conference (ATC).

[69] Shulai Zhang, Ningxin Zheng, Haibin Lin, Ziheng Jiang, Wenlei Bao, Chengquan Jiang, Qi Hou, Weihao Cui, Size Zheng, Li-Wen Chang, et al. 2025. Comet: Fine-grained computation-communication overlapping for mixture-of-experts. Proceedings of Machine Learning and Systems 7 (2025).

[70] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient Execution of Structured Language Model Programs. In Advances in Neural Information Processing Systems (NeurIPS).

[71] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24). 193–210.

[72] Qianchao Zhu, Xucheng Ye, Yuliang Liu, Haodong Ouyang, and Chengru Song. 2026. PROBE: Co-Balancing Computation and Communication in MoE Inference via Real-Time Predictive Prefetching. arXiv:2602.00509 [cs.DC] doi:10.48550/arXiv.2602.00509

[73] Pengfei Zuo, Huimin Lin, Junbo Deng, Nan Zou, Xingkun Yang, Yingyu Diao, Weifeng Gao, Ke Xu, Zhangyu Chen, Shirui Lu, et al. 2025. Serving large language models on huawei cloud matrix 384. arXiv preprint arXiv:2506.12708 (2025).

