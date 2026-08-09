# TAOT: Topology-Aware Optimal Transport for Dynamic Expert Replica Placement in MoE Training

> Source: [https://arxiv.org/html/2608.03676](https://arxiv.org/html/2608.03676)  
> PDF: [https://arxiv.org/pdf/2608.03676](https://arxiv.org/pdf/2608.03676)  
> arXiv:2608.03676v1 [cs.DC] 04 Aug 2026

Lingyun Zhang1, Henghua Zhang1,†, Shilei Gu1, Kai Mo1, Shuai Han1, Shiyong Li1, Yanpeng Wang1, Dou Shen1,†

## Abstract

Mixture-of-Experts (MoE) has become a key architecture for scaling large language models (LLMs), yet its dynamic routing causes severe load imbalance in expert-parallel training. Existing dynamic-replica methods copy hot experts onto idle ranks to share computation, but they optimize load balance alone and ignore the cost of moving expert weights across a multi-node topology, so the resulting cross-node communication can outweigh the balancing gain and inflate training cost. We present TAOT, a topology-aware optimal transport method for dynamic expert-replica placement. TAOT models the overload on hot ranks and the spare capacity on lightly loaded ranks as a balanced entropy-regularized optimal transport problem with a communication-cost matrix, solves it with Sinkhorn-Knopp iterations to produce rank-level flow hints, and combines integer replica matching with token assignment into an executable schedule. At the system level, it overlaps guest-weight transfer with home-expert computation to hide the communication overhead. Experiments show TAOT achieves a $1.43\times$ end-to-end MoE training speedup, reaches balance quality competitive with or better than existing state-of-the-art methods, and attains the lowest weighted expert-communication cost across all configurations, with up to a $74\%$ reduction.

1 Baidu, Inc.  ·  † Corresponding authors.

## Introduction

The continued scaling of large language models (LLMs) is pushing training systems from dense Transformers (Vaswani et al. 2017) toward sparsely activated expert models. Mixture-of-Experts (MoE) replaces the dense feed-forward (FFN) sublayer in a standard Transformer with several feed-forward experts, and each token activates only a few of them, so that model size is partly decoupled from the per-step computation (Shazeer et al. 2017; Lepikhin et al. 2021; Fedus, Zoph, and Shazeer 2022; Cai et al. 2025). This property makes MoE a foundational architecture for training trillion-parameter models, and it has been adopted by GLaM (Du et al. 2022), Mixtral (Jiang et al. 2024), DeepSeek-V3 (Liu et al. 2024), Qwen3 (Yang et al. 2025), Kimi-K2 (Kimi Team et al. 2025), and Llama 4 (Adcock et al. 2026).

In distributed training, expert parallelism (EP) is the core way to support large-scale MoE (Shoeybi et al. 2019; Rajbhandari et al. 2022; Hwang et al. 2023). Different experts are placed on different GPU ranks, and after the router selects experts for each token, an All-to-All communication step dispatches tokens to the target ranks for computation. However, as the input, the training stage, and the degree of expert specialization vary, the token count on each expert can be highly skewed (He et al. 2022; Nguyen et al. 2026; Skiadopoulos et al. 2026). In synchronous training, the iteration time is set by the slowest rank, so a rank that holds a few hot experts becomes a global straggler and drags down the overall training throughput.

Prior work mitigates imbalance at two levels: the model-algorithm level and the training-system level. Algorithm-level methods use auxiliary balance losses, capacity factors, expert-choice routing, or auxiliary-loss-free bias adjustment to steer tokens toward a more uniform distribution (Fedus, Zoph, and Shazeer 2022; Liu et al. 2024; Zoph et al. 2022; Zhou et al. 2022). They improve the long-term statistical distribution, but they must trade off expressiveness, token dropping, wasted capacity, and stability, and they cannot remove the instantaneous imbalance at the micro-batch level. System-level methods keep the routing decision fixed and, once the routing is determined, rearrange where computation happens through parallelism switching, expert remapping, hot-expert replication, token scheduling, or expert-weight migration (He et al. 2022; Nguyen et al. 2026; Skiadopoulos et al. 2026; Zhai et al. 2023; Zeng et al. 2025; Zhao et al. 2025; Qi, Liu, and Zhao 2026; Liu et al. 2026; NVIDIA Megatron-LM Team 2025; DeepSeek-AI 2025). They do not change the routing target, but they introduce new problems such as replica-weight transfer, optimizer-state migration, extra token forwarding, hardware dependence, or online-solving overhead.

This paper focuses on an underrated but critical question in system-level balancing: where should a replicated expert be placed. A typical replica mechanism reserves a spare slot on a lightly loaded rank, temporarily copies the weights of a hot expert onto it, and lets the lightly loaded rank take over part of the token computation, thereby reducing the straggler load without changing the routing. However, existing placement strategies aim only at “best load balance”: they treat spare capacity as a homogeneous resource and ignore that the effective bandwidth and cost of intra-node NVLink differ markedly from those of inter-node InfiniBand/RDMA. Two schemes with almost identical balancing quality can therefore incur completely different communication cost, depending on whether expert weights are moved across nodes. This observation leads to the central idea of this paper: MoE replica placement should not optimize load balance alone, but should also treat the communication topology as an objective in the planning. In other words, replica planning must strike the best trade-off between peak-shaving capability and the cost of moving expert weights.

Building on this, we propose TAOT (Topology-Aware Optimal Transport), a topology-aware replica-planning and communication-overlapping scheme for MoE guest-expert placement. While preserving the peak-shaving effect, TAOT steers replication toward intra-node placement as much as possible, and thus greatly reduces cross-node communication and the cost of moving expert weights. Furthermore, once expert communication has been effectively reduced, we hide the weight-distribution overhead introduced by the guest-expert mechanism inside the computation of the home experts on the same rank, achieving computation-communication overlap between hot and cold experts.

We implement TAOT on an in-house training framework built on Megatron-Core. The results show that TAOT improves the end-to-end training speed by $42.82\%$ over Megatron-LM. At the same time, TAOT reaches competitive or state-of-the-art balance quality compared with existing methods at the algorithmic level, and obtains the lowest weighted expert-communication cost across all configurations, with a reduction of up to $74\%$ .

The contributions of this paper are summarized as follows:

- Topology-aware dynamic replica-placement modeling. TAOT is the first to jointly and explicitly model the per-rank peak-shaving gain and the topology-dependent cost of moving expert weights in guest-expert placement. It obtains the lowest expert-communication cost compared with existing state-of-the-art methods while keeping competitive or state-of-the-art balance results.

- A GPU-friendly, low-overhead planning algorithm. We formulate rank-level flow planning as an entropy-regularized optimal transport problem and solve it with Sinkhorn-Knopp iterations, producing a soft topology prior that guides integer replica matching.

- A communication-overlapping execution design. We overlap guest-weight transfer with home-expert computation to further hide the communication overhead introduced by the dynamic replicas.

## Related Work

MoE was first introduced into deep learning by Shazeer et al. (2017) in a sparsely gated form. GShard and Switch Transformer later scaled it to trillion parameters (Lepikhin et al. 2021; Fedus, Zoph, and Shazeer 2022), and GLaM, Mixtral, and DeepSeek-V3 further confirmed its capacity and performance advantages at a comparable compute budget (Liu et al. 2024). To relieve expert load imbalance, routing-level methods typically regulate expert load via auxiliary losses, capacity limits, token dropping, expert choice, or dynamic bias adjustment: ST-MoE targets stability (Zoph et al. 2022), Expert Choice Routing inverts token-choice so experts pick tokens for better balance (Zhou et al. 2022), and BASE Layers and Hash Layers explore alternative assignment schemes (Lewis et al. 2021; Roller et al. 2021), with surveys likewise listing routing balance as a core issue in MoE scaling (Cai et al. 2025). Such methods suppress long-term hot spots at the algorithmic level, but they aim at training stability and expert utilization rather than device-level execution time: an overly strong auxiliary loss weakens semantic routing, capacity limits and expert-choice may drop tokens, and even auxiliary-loss-free routing acts mainly on statistical balance, failing to guarantee equal instantaneous load across EP ranks on any given micro-batch.

System-level dynamic-balancing methods reduce stragglers without changing routing semantics, by adjusting the parallelism strategy, expert layout, expert replicas, or token execution location. One line adaptively tunes parallelism or capacity: FasterMoE replicates hot experts via performance-model-based dynamic shadowing and pipelines the schedule (He et al. 2022), SmartMoE switches online among an offline-built pool of parallel strategies (Zhai et al. 2023), and EfficientMoE assigns distinct capacities to hot and cold experts to cut static-graph waste (Zeng et al. 2025). Another centers on hot-expert replication and weight migration: Echo in Megatron-LM quickly matches replicas by overflow amount (NVIDIA Megatron-LM Team 2025), LLEP greedily migrates overloaded tokens and expert weights to the least-loaded rank as approximate online spill scheduling (Nguyen et al. 2026), and SYMI statically shards optimizer states to lower state-migration cost (Skiadopoulos et al. 2026). These serve different problems—strategy switching, state migration, token scheduling, or capacity prediction—and none treats topology-aware placement of guest replicas under multi-node EP as a core objective. Additionally, DynamicMoE uses ARIMA to predict load and adjust capacity (Wen et al. 2026), and FLEX-MoE performs capacity-constrained expert assignment for federated settings (Zhang et al. 2026).

![Figure 1: The TAOT system architecture](../../imgs/taot_2608.03676/x1.png)

Figure 1: The TAOT system architecture.

Some work also relies on specific communication paradigms or hardware. LAER-MoE splits expert parameters across several devices and, under a fixed parameter- and gradient-communication pattern, plans the recovery location to balance load (Liu et al. 2026). FEPLB uses the NVLink Copy Engine on Hopper for intra-node movement that barely occupies SM, but confines balancing within a node (Qi, Liu, and Zhao 2026). Unlike both, TAOT targets the standard EP setting: it neither depends on LAER-MoE’s fixed, complex communication paradigm nor confines balancing within a node as FEPLB does. The closest work to ours, LPLB, models token-to-spare-slot assignment as a linear program and limits replica communication paths with predefined graph structures such as Cube, Hypercube, or Torus (DeepSeek-AI 2025), when the EP scale grows or hot spots mismatch the fixed adjacency, local capacity is easily exhausted first while distant idle ranks are constrained by the graph, shrinking the feasible region. TAOT instead uses a continuous communication-cost matrix and a soft topology preference, directly expressing in the optimization the trade-off of preferring intra-node placement while allowing cross-node placement when necessary, which better fits multi-node EP with micro-batch-level dynamic hot spots.

Overall, existing MoE load-balancing research has covered strategy switching, capacity prediction, expert replication, and expert re-layout, but none of the existing schemes considers both the peak-shaving gain and the associated expert-movement cost in the objective function. TAOT effectively fills this gap.

## Method

This section first formalizes the guest-expert placement problem, and then presents a three-stage topology-aware optimal transport (OT) planning algorithm. Figure 1 shows the TAOT system architecture. After the router makes its routing decision, we collect the load of each rank and feed it into the three-stage TAOT planner to produce the replica plan. In the forward pass, each rank overlaps the expert-dispatch communication with the home GEMM. In the backward pass, the weight gradients produced by the guest experts are sent back to the home rank through a reverse All-to-All (A2A) and accumulated there.

### Problem Formulation

Consider a distributed training cluster with $R$ EP ranks and $E$ experts in total. Each rank holds $E/R$ disjoint experts, and the home rank of expert $e$ is denoted by $r_{e}$ . For a given micro-batch, let $n_{re}$ be the number of tokens that rank $r$ sends to expert $e$ . After dispatch, rank $r$ must compute all tokens that its experts $\mathcal{E}_{r}$ receive from every rank, so its actual computation load is $\ell_{r}=\sum_{e\in\mathcal{E}_{r}}\sum_{r^{\prime}}n_{r^{\prime}e}$ , with global mean $\bar{\ell}$ . We write the overload and the spare capacity of a rank as $\text{excess}_{r}=\max(\ell_{r}-\bar{\ell},0)$ and $\text{spare}_{r}=\max(\bar{\ell}-\ell_{r},0)$ , and use them to split ranks into a hot set $\mathcal{H}$ and a cold set $\mathcal{C}$ . The load imbalance is defined as

| $$\rho=\frac{\max_{r}\ell_{r}-\bar{\ell}}{\bar{\ell}}.$$ | (1) |
| --- | --- |

In training, the iteration time is set by the maximum load, so driving $\rho$ close to zero is the core goal. To absorb the imbalance without changing the routing, we reserve $K$ spare slots on each rank to temporarily host the hot experts copied from overloaded ranks, we call these guest experts.

Let $z_{er}\in\{0,1\}$ be the replica-placement indicator ( $e$ is held by a hot rank and $r\in\mathcal{C}$ is the target cold rank). Once the placement $\mathbf{z}$ is fixed, the token routing is adjusted accordingly, and $\rho(\mathbf{z})$ is the residual imbalance after adjustment. The replica-placement objective is

| $\displaystyle\min_{\mathbf{z}\in\{0,1\}}$ | $\displaystyle\quad\underbrace{\rho(\mathbf{z})}_{\text{residual imbalance}}+\mu\cdot\underbrace{\sum_{e,\,r}z_{er}\cdot W_{r_{e},\,r}}_{\text{weighted replica comm.\ cost}}$ | (2) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad\sum_{e}z_{er}\leq K,\quad\forall r\in\mathcal{C}$ | |

where $\mu>0$ trades off the balance quality against the communication cost, and $W_{r_{e},r}$ is the topology communication cost from the home rank of expert $e$ to the target cold rank: it is $1$ for intra-node and $\lambda$ for inter-node.

### Topology-Aware Optimal Transport Planning

Solving the two-objective problem jointly is complex, so we decompose it into three stages. Phase 1 plans the global flow direction at the rank level with optimal transport and builds a topology-aware soft flow hint. Phase 2 works at the expert level and combines the flow hint, the spill amount, and the spare capacity to produce an integer replica assignment in a column-first manner. Phase 3 works at the token level and uses a Lagrange auction to finish the exact assignment of each rank to the spare slots.

Phase 1: Sinkhorn-Knopp topology-aware flow planning. Phase 1 sets up a rank-level balanced optimal transport problem with a topology cost: taking the overload $\mathbf{s}$ of each rank as the supply and the spare capacity $\mathbf{d}$ as the demand, it seeks a transport plan under the topology cost matrix $W$ :

| $\displaystyle T^{*}=\arg\min_{T\geq 0}$ | $\displaystyle\quad\langle T,W\rangle$ | (3) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad T\mathbf{1}=\mathbf{s},\quad T^{\top}\mathbf{1}=\mathbf{d}.$ | |

This OT needs an LP solver and is hard to implement on GPUs. Adding a negative-entropy regularizer relaxes it, and the optimal solution then has a Gibbs-kernel structure $T^{*}_{\varepsilon}=\text{diag}(\mathbf{u})M\,\text{diag}(\mathbf{v})$ , where $M_{ij}=\exp(-W_{ij}/\varepsilon)$ and the scaling vectors $(\mathbf{u},\mathbf{v})$ are obtained by alternating Sinkhorn-Knopp GEMV iterations. When $\varepsilon=\lambda$ , the ratio of the intra-node to the inter-node kernel value is $\exp((\lambda-1)/\lambda)>1$ , which forms a soft topology preference. Expanding the rank-level plan to the expert dimension by home rank gives the OT flow-hint matrix $T_{\text{er}}$ , whose normalized form serves as the third-level scoring signal in Phase 2.

Phase 2: Column-first iterative matching. Phase 1 gives a continuous flow reference, but replica placement is inherently an integer decision: each cold rank holds at most $K$ complete replicas, and several cold ranks may compete for the same hot expert. Phase 2 therefore refines the continuous flow into the binary decision of “which expert goes to which spare slot.” It first sorts the experts within each hot rank by load in ascending order and, through cumulative-excess differencing, computes the spill amount $\text{spill}_{e}$ that each expert can share out. When expert $e$ is placed on cold rank $r$ , this match transfers at most $\min(\text{spill}_{e},\text{spare}_{r})$ tokens, i.e., the maximum balance improvement of the match. We score each candidate placement of an expert accordingly:

| $\displaystyle\text{score}_{er}={}$ | $\displaystyle\underbrace{\min(\text{spill}_{e},\ \text{spare}_{r})}_{\text{main: balance gain}}+\alpha\underbrace{B_{er}}_{\text{second: topology pref.}}$ | (4) |
| --- | --- | --- |
| | $\displaystyle+1\alpha\underbrace{(T_{\text{er}})_{\text{norm}}}_{\text{third: OT flow hint}}$ | |

where $\alpha=\bar{\ell}R/E$ is a scale-alignment factor that makes the main term far larger than the second, ensuring that balance takes priority over topology preference. $B_{er}$ is the topology-preference matrix ( $1$ intra-node, $w_{\text{inter}}<1$ inter-node, $0$ for itself), and the OT hint only acts as a global reference when scores tie. We adopt column-first iterative matching from the viewpoint of the cold ranks: in each round every cold rank independently picks the highest-scoring candidate expert, conflicts are resolved by an arbitration mechanism, and losers re-select in the next round (see the Phase 2 part of Algorithm 1).

Phase 3: Lagrange auction token assignment. Phase 2 fixes “expert $e$ plans $A_{es}$ tokens for spare slot $s$ ,” but the tokens of expert $e$ are spread over several ranks, so we still need the actual contribution $X_{r^{\prime}es}$ of each rank $r^{\prime}$ , subject to $\sum_{r^{\prime}}X_{r^{\prime}es}=A_{es}$ and $\sum_{s}X_{r^{\prime}es}\leq n_{r^{\prime}e}$ . A direct proportional split would introduce floating-point truncation error and ignore the topology preference. Phase 3 therefore introduces a Lagrange multiplier (price) $p_{r^{\prime}}$ for the rank-capacity constraint. In each round every spare slot bids for a source rank by net gain $B_{r^{\prime}s}-p_{r^{\prime}}$ (topology bonus minus current price), after a winning rank is assigned, its price increases monotonically, so its competitiveness naturally decays in the next round. This embeds the topology preference while spreading the load evenly (see the Phase 3 part of Algorithm 1).

Algorithm 1 TAOT Planning (Phase 2 & Phase 3)

Input: $\text{spill}_{e}$ , $\text{spare}_{r}$ , topology-preference matrix $B$ , OT hint $T_{\text{er}}$ , per-rank holdings $n_{re}$ , replica number $K$ , price step $\varepsilon$ , iterations $T_{\max}$ Output: $A_{es}$ (planned amount), $X_{rs}$ (tokens rank $r$ sends to spare slot $s$ )

1: // Phase 2: column-first iterative matching

2: $U_{er}\,\mathord{\leftarrow}\,0$ ; $A_{es}\,\mathord{\leftarrow}\,0$

3: for $k=0,\ldots,K-1$ do

4: $m_{r}\,\mathord{\leftarrow}\,0$

5: for $\text{inner}=0,\ldots,|\mathcal{C}|-1$ do

6: $s_{er}\,\mathord{\leftarrow}\,\min(\text{spill}_{e},\text{spare}_{r})+\alpha B_{er}+0.1\alpha(T_{\text{er}})_{\text{norm}}$

7: $s_{er}\,\mathord{\leftarrow}\,-\infty$ if $e\in\mathcal{E}_{r}\vee U_{er}\vee m_{r}\vee\text{spare}_{r}{\leq}0\vee\text{spill}_{e}{\leq}0$

8: $e^{*}_{r}\,\mathord{\leftarrow}\,\arg\max_{e}s_{er}$ ; $\mathcal{V}\,\mathord{\leftarrow}\,\{r:\max_{e}s_{er}>-\infty\}$

9: $P_{er}\,\mathord{\leftarrow}\,\mathbf{1}[r\in\mathcal{V}]\,\mathbf{1}[e^{*}_{r}{=}e]$ ; $r^{*}_{e}\,\mathord{\leftarrow}\,\arg\max_{r}(s\odot P)_{er}$

10: $\delta_{er}\,\mathord{\leftarrow}\,\mathbf{1}[r^{*}_{e}{=}r]P_{er}$ ; $g_{er}\,\mathord{\leftarrow}\,\delta_{er}\min(\text{spill}_{e},\text{spare}_{r})$

11: $\text{spill}_{e}\mathrel{-}{=}\sum_{r}g_{er}$ ; $\text{spare}_{r}\mathrel{-}{=}\sum_{e}g_{er}$

12: $U_{er}\mathrel{|}{=}\delta_{er}$ ; $m_{r}\mathrel{|}{=}(\sum_{e}\delta_{er}>0)$

13: end for

14: $A\,\mathord{\leftarrow}\,A+\text{scatter}(g,\ \text{slot }k)$

15: end for

16: // Phase 3: Lagrange auction token assignment

17: $p_{r}\,\mathord{\leftarrow}\,0$ ; $X_{rs}\,\mathord{\leftarrow}\,0$

18: for $t=1,\ldots,T_{\max}$ do

19: $s_{rs}\,\mathord{\leftarrow}\,B_{rs}-p_{r}$ ; $s_{rs}\,\mathord{\leftarrow}\,-\infty$ if $n_{r,e_{s}}{\leq}0\vee A_{e_{s},s}{\leq}0$

20: $r^{*}_{s}\,\mathord{\leftarrow}\,\arg\max_{r}s_{rs}$ ; $c_{rs}\,\mathord{\leftarrow}\,\mathbf{1}[r^{*}_{s}{=}r]$

21: $s^{*}_{r}\,\mathord{\leftarrow}\,\arg\max_{s}(s\odot c)_{rs}$

22: $x_{r}\,\mathord{\leftarrow}\,\min(n_{r,e_{s^{*}_{r}}},A_{e_{s^{*}_{r}},s^{*}_{r}})\,\mathbf{1}[s^{*}_{r}\text{ valid}]$

23: $X_{r,s^{*}_{r}}\mathrel{+}{=}x_{r}$ ; $n_{r,e_{s^{*}_{r}}}\mathrel{-}{=}x_{r}$ ; $A_{e_{s^{*}_{r}},s^{*}_{r}}\mathrel{-}{=}x_{r}$

24: $p_{r}\mathrel{+}{=}\varepsilon\,\mathbf{1}[x_{r}>0]$

25: end for

## Experiments

This section evaluates TAOT. We first describe the experimental setup, then give the end-to-end performance comparison, then compare balance quality and communication cost with SOTA methods along two dimensions, then evaluate the scalability, sensitivity, and online planning overhead of TAOT, and finally ablate the roles of the balanced Sinkhorn flow hint and the topology-cost modeling.

### Experimental Setup

All end-to-end experiments run on 4 $\times$ 8 A800 GPUs. We use the Qwen3-30B-A3B MoE model on the Pile-test dataset (Gao et al. 2020), and compare four methods: Megatron-LM, ECHO, LPLB, and LLEP. As the balancing and communication behavior is corpus-independent, Pile-test is chosen only to provide representative, realistic expert-routing traffic. For metrics, balance quality uses the final imbalance (each rank’s largest load deviation from the average after balancing, as a fraction) and the improvement (initial minus final imbalance, in pp). We also report the number of intra-/inter-node expert transfers and the weighted expert-communication cost (with a 1:3 intra/inter ratio).

### End-to-End Performance

Figure 2 shows the end-to-end speedup of TAOT on Qwen3-30B-A3B and the accuracy-consistency check. Performance is measured by the forward-plus-backward (F+B) time of a single iteration (the mean of 10 consecutive steps after 20 warm-up steps). TAOT reduces this time from 155.4 ms to 108.8 ms, an end-to-end speedup of $42.82\%$ . The right plot compares the lm loss over 100 steps: the error range of TAOT relative to standard EP is $-0.878$ ‰ to $2.237$ ‰, with a mean absolute relative error of $0.297$ ‰, staying stably within $\pm 3$ ‰. This shows that the guest-expert path neither changes the target-expert semantics of the tokens nor breaks the update semantics in which guest gradients are returned and accumulated to the home expert during back-propagation. The speedup comes from better load balance and from expert communication being effectively hidden, not from sacrificing numerical precision.

![Figure 2: TAOT end-to-end speedup and loss consistency](../../imgs/taot_2608.03676/x2.png)

Figure 2: TAOT end-to-end speedup and loss consistency.

### Balance Quality and Communication Cost

To evaluate the balance quality and communication cost of the algorithm itself, we construct five initial imbalance levels of 10%, 20%, 30%, 50%, and 70%, and compare with three SOTA methods under EP=16 and EP=32. Table 1 summarizes the results of each method, where LPLB uses the Cube topology at EP=16 and the Torus 4 $\times$ 8 topology at EP=32. Figure 3 shows how the final imbalance and the weighted cost change with the initial imbalance.

![Figure 3: Balance effect and weighted expert-communication cost](../../imgs/taot_2608.03676/x3.png)

Figure 3: Balance effect and weighted expert-communication cost of each method.

Since LLEP reserves no spare slot, it can reach any target imbalance level by adjusting its transfer threshold. We therefore align LLEP’s final imbalance to that of TAOT to compare their routing communication cost fairly under the same balance quality, so LLEP does not enter the balance-quality ranking. In the end-to-end experiments above, expert communication and computation take a ratio of about 1:7. Thus, when two methods differ by only 1 pp in imbalance, a communication reduction of about 7% can offset the extra cost from the computation tail. As the EP scale grows, this critical value drops further: the larger the EP, the shorter the per-rank computation window and the more transfer candidates, so communication takes a larger share. We therefore report balance quality and communication cost as two separate metrics, rather than merging them into a single metric via a coefficient.

Table 1: Comprehensive comparison of load-balancing performance across different EP scales and initial balance conditions. For the improvement and the weighted comm. cost, the best in each group is shown in bold.

| Improve |
| --- |
| (pp) |

| Weighted |
| --- |
| comm. cost |

| Intra-node |
| --- |
| transfer |

| Inter-node |
| --- |
| transfer |

| Improve |
| --- |
| (pp) |

| Weighted |
| --- |
| comm. cost |

| Intra-node |
| --- |
| transfer |

| Inter-node |
| --- |
| transfer |

| Initial | Method | EP=16 | | | | EP=32 | | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | 10% | ECHO (Megatron-LM) | -9.4 | 24 | 6 | 6 | -9.5 | 72 | 3 | 23 |
| LLEP (ICML 2026) | -9.4 | | 20 | 5 | 5 | -9.5 | 44 | 5 | 13 |
| LPLB (DeepSeek) | -8.8 | | 32 | 32 | 0 | -8.6 | 128 | 32 | 32 |
| TAOT (Ours) | -9.4 | | 17 | 8 | 3 | -9.5 | 38 | 17 | 7 |
| 20% | ECHO (Megatron-LM) | -18.8 | 27 | 6 | 7 | -18.9 | 72 | 3 | 23 |
| | LLEP (ICML 2026) | -18.9 | 21 | 6 | 5 | -19.1 | 51 | 3 | 16 |
| | LPLB (DeepSeek) | -19.3 | 32 | 32 | 0 | -18.4 | 128 | 32 | 32 |
| | TAOT (Ours) | -18.9 | 15 | 9 | 2 | -19.1 | 38 | 17 | 7 |
| 30% | ECHO (Megatron-LM) | -27.7 | 24 | 9 | 5 | -28.2 | 75 | 6 | 23 |
| | LLEP (ICML 2026) | -28.7 | 22 | 7 | 5 | -28.4 | 42 | 3 | 13 |
| | LPLB (DeepSeek) | -28.9 | 32 | 32 | 0 | -27.6 | 128 | 32 | 32 |
| | TAOT (Ours) | -28.7 | 18 | 9 | 3 | -28.4 | 37 | 16 | 7 |
| 50% | ECHO (Megatron-LM) | -48.2 | 30 | 9 | 7 | -49.1 | 71 | 8 | 21 |
| | LLEP (ICML 2026) | -48.5 | 23 | 8 | 5 | -49.4 | 58 | 4 | 18 |
| | LPLB (DeepSeek) | -49.6 | 32 | 32 | 0 | -47.2 | 128 | 32 | 32 |
| | TAOT (Ours) | -48.5 | 18 | 12 | 2 | -49.4 | 44 | 14 | 10 |
| 70% | ECHO (Megatron-LM) | -68.2 | 42 | 6 | 12 | -66.4 | 74 | 5 | 23 |
| | LLEP (ICML 2026) | -68.9 | 29 | 5 | 8 | -66.7 | 40 | 4 | 12 |
| | LPLB (DeepSeek) | -69.5 | 32 | 32 | 0 | -63.0 | 128 | 32 | 32 |
| | TAOT (Ours) | -68.9 | 27 | 9 | 6 | -66.7 | 33 | 18 | 5 |

Balance quality. At EP=16, TAOT is close to the best overall: it ties for best at 10%, and from 20% to 70% it trails LPLB by only about 1 pp, while turning this small gap into a communication drop that is more valuable to the end-to-end result. This is a “low-communication trade-off under near-best balance,” not a plain ranking loss. At EP=32, TAOT is best or tied for best in all cases, showing that as the scale grows it keeps low communication and gains stronger peak-shaving.

LPLB degrades from EP=16 to EP=32 because of the coupling between the hard topology and the load distribution. At EP=16, each rank holds 16 experts, the Cube topology fits the 2-node, 8-card layout, and hot spot overflow can be fully absorbed by nearby ranks within a node. At EP=32, each rank holds only 8 experts, hot spots are split across more nodes, and the Torus 4 $\times$ 8 fixes the migration paths onto adjacent edges, so as the imbalance grows, the capacity around the hot spots is exhausted first while distant idle ranks are unreachable under the topology constraint. TAOT, in contrast, forms a soft topology preference through the balanced Sinkhorn flow hint: it takes the low-cost path when intra-node capacity is enough and accesses cross-node capacity in increasing order of cost when it is not, so the many more low-load ranks at EP=32 instead enlarge its candidate space for offloading.

Expert communication cost. TAOT has the lowest cost across all ten configurations. At EP=16 it is 15–27, up to 53% lower than LPLB’s fixed 32; at EP=32 it is 33–44, up to 55% lower than ECHO and up to 74% lower than LPLB.

LPLB plans all spare slots with a predefined Cube/Torus graph, so its cost is set by the topology scale and barely changes with hot spot strength (EP=16: a fixed 32 intra-node and 0 inter-node copies; EP=32: a fixed 32+32 copies, i.e., 128 weighted units), offsetting part of the balance gain end to end. The LLEP result shows the same target imbalance does not imply the same communication efficiency: at 70% and EP=32, TAOT costs 33 while LLEP costs 40. The difference lies in the placement strategy: LLEP fills idle ranks by load via LPT scheduling and lacks continuous topology-cost modeling, whereas TAOT puts intra-/inter-node communication cost directly into placement and consumes low-cost capacity first, making fewer cross-node copies under the same target.

In summary, at EP=16 TAOT trades a tiny residual imbalance for the lowest communication cost, and at EP=32 it leads in both balance quality and communication cost. This is because a larger scale offers more low-load ranks for offloading, and the balanced Sinkhorn flow hint can make fuller use of the global capacity without being bound by fixed adjacency. This trend is confirmed in Figure 3. In terms of imbalance, TAOT is stably second-best at EP=16 and turns to best or tied for best at EP=32, while LPLB rises to 7.0% in the high-imbalance region at EP=32, reflecting the shrinking feasible region of the Torus, and ECHO also falls behind in the high-imbalance region for lacking global topology modeling. In terms of communication cost, LPLB is fixed at 32 and 128 and decoupled from the hot spot strength, while TAOT, ECHO, and LLEP transfer on demand, with TAOT the lowest throughout.

### Scalability and Parameter Sensitivity

![Figure 4: Scalability and parameter-sensitivity results of TAOT](../../imgs/taot_2608.03676/x4.png)

Figure 4: Scalability and parameter-sensitivity results of TAOT.

This section evaluates TAOT under different EP scales, initial imbalance levels, and numbers of guest slots per rank, as well as the running time of the balancing algorithm under different initial imbalance levels. The imbalance is constructed following LLEP, i.e., routing 30%, 50%, 70%, and 90% of the tokens to the same rank and sending the rest at random. Figure 4 shows the four groups of results.

EP scalability. As shown in Figure 4(a), the speedup of TAOT keeps rising as the EP scale grows from EP4 to EP16, up to 1.79 $\times$ . This shows that a larger EP scale offers richer global spare capacity and a larger search space for topology-aware planning, so TAOT can find more low-communication-cost offloading paths for hot spot tokens.

Imbalance scalability. As shown in Figure 4(b), when the initial imbalance rises from 30% to 90%, the speedup of TAOT grows from 1.21 $\times$ to 1.75 $\times$ , showing stronger adaptability to highly imbalanced cases. The more severe the initial imbalance, the more prominent the computation tail of the hot ranks, and the larger the tail load that the guest-expert mechanism can cut, while the topology-aware cost matrix suppresses cross-node transfer cost, so the peak-shaving gain is kept in the end-to-end execution.

Guest-slot sensitivity. As shown in Figure 4(c), the gain rises as the number of guest slots per rank grows from 1 to 4 and peaks at 4, then stops growing and drops slightly at 8 and 16, reflecting the trade-off between offloadable capacity and system overhead. Considering both performance and memory (memory stays basically the same as Base when the number of slots is at most 2), 2 guest slots per rank is the better choice in this experiment.

Balancing-algorithm overhead. As shown in Figure 4(d), the online planning overhead of TAOT stays below 1% of the forward time and does not scale linearly with the imbalance. This shows that the TAOT algorithm is light enough to be applied at the micro-batch granularity without becoming a new system bottleneck.

In summary, the gain of TAOT grows with the EP scale, thanks to the global spare capacity offered by a larger parallel domain, and also grows with the imbalance, thanks to the effective conversion of the hot spot tail load. The guest slots have a clear empirical optimal range that balances load, communication, and memory under limited resources. Together with the below-1% online overhead, this shows that the main gain comes from the algorithm design and the system execution path itself.

### Ablation Study

To analyze how each design in the TAOT algorithm affects the result, this section performs an algorithm-level ablation at EP=32 and an initial imbalance of 70%, and reports the mean and standard deviation over several random seeds. Table 2 treats the Phase 1 flow hint and the Phase 2 communication-cost modeling as two switches. Phase 3 only assigns tokens and does not change the replica location, so it is not ablated.

Table 2: Ablation of the TAOT planning algorithm.

| Phase 1 flow hint | Phase 2 comm. cost | Final imbalance | Intra transfers | Inter transfers | Weighted cost |
| --- | --- | --- | --- | --- | --- |
| $\times$ | $\times$ | $1.95\% \pm 0.18$ | $4.67 \pm 1.70$ | $18.33 \pm 1.25$ | $59.67 \pm 2.36$ |
| $\times$ | $\checkmark$ | $2.00\% \pm 0.82$ | $14.67 \pm 0.94$ | $10.00 \pm 1.41$ | $44.67 \pm 3.86$ |
| $\checkmark$ | $\checkmark$ | $\mathbf{1.48\%} \pm 0.26$ | $\mathbf{15.00} \pm 0.82$ | $\mathbf{9.67} \pm 1.70$ | $\mathbf{44.00} \pm 4.55$ |

The ablation shows that the two components each do their own job and neither can be dropped. After adding Phase 2, the number of inter-node transfers drops from 18.33 to 10.00 and the weighted communication cost drops from 59.67 to 44.67, while the imbalance stays at about 2%, showing that it constrains replicas to the intra-node side first while keeping the peak-shaving ability. Adding Phase 1 on top of this further drops the imbalance from 2.00% to 1.48%, and the communication cost drops as well, showing that the rank-level flow hint, as a global reference, avoids the case where the local greediness of column-first matching makes some communication paths unreasonable, thus further improving balance quality and lowering communication cost. Under the two working together, the best balance-communication trade-off is reached.

## Conclusion

We present TAOT, a topology-aware optimal transport method for dynamic expert-replica placement, which addresses the load imbalance caused by dynamic routing in MoE expert-parallel training while controlling the cost of moving expert weights. The method unifies the peak-shaving gain and the cross-node communication cost between overloaded and lightly loaded ranks into an entropy-regularized optimal transport problem, and combines Sinkhorn flow hints, integer replica matching, and token assignment to generate an executable schedule. At the system level, it further hides the communication overhead by overlapping guest-weight transfer with home-expert computation.

## References

- Adcock et al. (2026) Adcock, A.; Srivastava, A.; Dubey, A.; et al. 2026. The Llama 4 Herd: Architecture, Training, Evaluation, and Deployment Notes. arXiv preprint arXiv:2601.11659.
- Cai et al. (2025) Cai, W.; Jiang, J.; Wang, F.; et al. 2025. A Survey on Mixture of Experts in Large Language Models. IEEE Transactions on Knowledge and Data Engineering.
- DeepSeek-AI (2025) DeepSeek-AI. 2025. LPLB: Linear-Programming-Based Load Balancer for Mixture-of-Experts Models. https://github.com/deepseek-ai/LPLB.
- Du et al. (2022) Du, N.; et al. 2022. GLaM: Efficient Scaling of Language Models with Mixture-of-Experts. In International Conference on Machine Learning (ICML), 5547–5569. PMLR.
- Fedus, Zoph, and Shazeer (2022) Fedus, W.; Zoph, B.; and Shazeer, N. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. Journal of Machine Learning Research, 23(120): 1–39.
- Gao et al. (2020) Gao, L.; Biderman, S.; Black, S.; Golding, L.; Hoppe, T.; Foster, C.; Phang, J.; He, H.; Thite, A.; Nabeshima, N.; Presser, S.; and Leahy, C. 2020. The Pile: An 800GB Dataset of Diverse Text for Language Modeling. arXiv preprint arXiv:2101.00027.
- He et al. (2022) He, J.; Zhai, J.; Antunes, T.; Wang, H.; Luo, F.; Shi, S.; and Li, Q. 2022. FasterMoE: Modeling and Optimizing Training of Large-Scale Dynamic Pre-Trained Models. In Proceedings of the 27th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP), 120–134.
- Hwang et al. (2023) Hwang, C.; Cui, W.; Xiong, Y.; Yang, Z.; Liu, Z.; Hu, H.; Wang, Z.; Salas, R.; Jose, J.; Ram, P.; et al. 2023. Tutel: Adaptive Mixture-of-Experts at Scale. Proceedings of Machine Learning and Systems, 5: 269–287.
- Jiang et al. (2024) Jiang, A. Q.; et al. 2024. Mixtral of Experts. arXiv preprint arXiv:2401.04088.
- Kimi Team et al. (2025) Kimi Team; Bai, Y.; Bao, Y.; et al. 2025. Kimi K2: Open Agentic Intelligence. arXiv preprint arXiv:2507.20534.
- Lepikhin et al. (2021) Lepikhin, D.; Lee, H.; Xu, Y.; Chen, D.; Firat, O.; Huang, Y.; Krikun, M.; Shazeer, N.; and Chen, Z. 2021. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. In International Conference on Learning Representations (ICLR).
- Lewis et al. (2021) Lewis, M.; Bhosale, S.; Dettmers, T.; Goyal, N.; and Zettlemoyer, L. 2021. BASE Layers: Simplifying Training of Large, Sparse Models. In International Conference on Machine Learning (ICML), 6265–6274. PMLR.
- Liu et al. (2024) Liu, A.; et al. 2024. DeepSeek-V3 Technical Report. arXiv preprint arXiv:2412.19437.
- Liu et al. (2026) Liu, X.; Wang, Y.; Fu, F.; Xiao, X.; Li, H.; Li, J.; and Cui, B. 2026. LAER-MoE: Load-Adaptive Expert Re-Layout for Efficient Mixture-of-Experts Training. In International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), volume 2, 1055–1072.
- Nguyen et al. (2026) Nguyen, X.-P.; Pandit, S.; Xu, A.; Xiong, C.; and Joty, S. 2026. Least-Loaded Expert Parallelism: Load Balancing an Imbalanced Mixture-of-Experts. In International Conference on Machine Learning (ICML).
- NVIDIA Megatron-LM Team (2025) NVIDIA Megatron-LM Team. 2025. MoE ECHO: Unlocking Sync-Free, Full CUDA-Graph Support for Dropless MoE via Elastic Cloning. Megatron-LM Pull Request #2368. https://github.com/NVIDIA/Megatron-LM/pull/2368.
- Qi, Liu, and Zhao (2026) Qi, S.; Liu, H.; and Zhao, S. 2026. FEPLB: Exploiting Copy Engines for Nearly Free MoE Load Balancing in Distributed Training. arXiv preprint arXiv:2604.19654.
- Rajbhandari et al. (2022) Rajbhandari, S.; Li, C.; Yao, Z.; Zhang, M.; Aminabadi, R. Y.; Awan, A. A.; Rasley, J.; and He, Y. 2022. DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale. In International Conference on Machine Learning (ICML), 18332–18346. PMLR.
- Roller et al. (2021) Roller, S.; Sukhbaatar, S.; Szlam, A.; and Weston, J. 2021. Hash Layers for Large Sparse Models. In Advances in Neural Information Processing Systems (NeurIPS), volume 34, 17555–17566.
- Shazeer et al. (2017) Shazeer, N.; Mirhoseini, A.; Maziarz, K.; Davis, A.; Le, Q.; Hinton, G.; and Dean, J. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. In International Conference on Learning Representations (ICLR).
- Shoeybi et al. (2019) Shoeybi, M.; Patwary, M.; Puri, R.; LeGresley, P.; Casper, J.; and Catanzaro, B. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv preprint arXiv:1909.08053.
- Skiadopoulos et al. (2026) Skiadopoulos, A.; Zhao, M.; Gandhi, S.; Norrie, T.; Mukherjee, S.; and Kozyrakis, C. 2026. SYMI: Efficient Mixture-of-Experts Training via Model and Optimizer State Decoupling. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 75–92.
- Vaswani et al. (2017) Vaswani, A.; Shazeer, N.; Parmar, N.; Uszkoreit, J.; Jones, L.; Gomez, A. N.; Kaiser, L.; and Polosukhin, I. 2017. Attention Is All You Need. In Advances in Neural Information Processing Systems (NeurIPS), volume 30.
- Wen et al. (2026) Wen, J.-L.; Li, X.-J.; Yao, J.-P.; Sun, H.-F.; and An, X.-R. 2026. Consensus-Expert DynamicMoE: ARIMA-Based Capacity Prediction with Adaptive Load Balancing for Sparse Models. International Journal of Computational Intelligence Systems, 19(1): 157.
- Yang et al. (2025) Yang, A.; et al. 2025. Qwen3 Technical Report. arXiv preprint arXiv:2505.09388.
- Zeng et al. (2025) Zeng, Y.; Huang, C.; Mei, Y.; Zhang, L.; Su, T.; Ye, W.; Shi, W.; and Wang, S. 2025. EfficientMoE: Optimizing Mixture-of-Experts Model Training with Adaptive Load Balance. IEEE Transactions on Parallel and Distributed Systems, 36(4): 677–688.
- Zhai et al. (2023) Zhai, M.; He, J.; Ma, Z.; Zong, Z.; Zhang, R.; and Zhai, J. 2023. SmartMoE: Efficiently Training Sparsely-Activated Models through Combining Offline and Online Parallelization. In 2023 USENIX Annual Technical Conference (USENIX ATC 23), 961–975.
- Zhang et al. (2026) Zhang, B.; Chen, X.; Zhang, S.; Zhang, S.; Zhou, X.; and Sun, M. 2026. FLEX-MoE: Federated Mixture-of-Experts with Load-Balanced Expert Assignment. In Proceedings of the AAAI Conference on Artificial Intelligence.
- Zhao et al. (2025) Zhao, C.; Wu, W.; Song, L.; Xu, Y.; and Yuan, Y. 2025. MicroMoE: Fine-Grained Load Balancing for Mixture-of-Experts with Token Scheduling. arXiv preprint arXiv:2511.16947.
- Zhou et al. (2022) Zhou, Y.; Lei, T.; Liu, H.; Du, N.; Huang, Y.; Zhao, V.; Dai, A. M.; Chen, Z.; Le, Q. V.; and Laudon, J. 2022. Mixture-of-Experts with Expert Choice Routing. In Advances in Neural Information Processing Systems (NeurIPS), 7103–7114.
- Zoph et al. (2022) Zoph, B.; Bello, I.; Kumar, S.; Du, N.; Huang, Y.; Dean, J.; Shazeer, N.; and Fedus, W. 2022. ST-MoE: Designing Stable and Transferable Sparse Expert Models. arXiv preprint arXiv:2202.08906.

## Appendix A Supplementary Details for the Method

Due to space limits, the Method section of the main paper gives only the key steps of the problem formulation and the three-phase planning algorithm. This appendix provides the complete version: the full problem formulation with all definitions (§A.1), and the three planning phases with their full derivations and the two planning algorithms in full (§A.2–A.4).

### A.1 Problem Formulation

To cast the guest expert placement problem into a unified optimization framework rather than relying entirely on topology-unaware greedy heuristics, we first establish a mathematical model.

Consider a distributed training cluster with $R$ EP ranks deploying $E$ experts in total, where each rank holds $E/R$ experts with disjoint expert sets across ranks. Let $\mathcal{E}_{r}$ denote the set of experts held by rank $r$ , and let $r_{e}$ denote the home rank of expert $e$ . For a given micro-batch, let $n_{re}$ denote the number of tokens sent by rank $r$ to expert $e$ . After All-to-All dispatch, the actual computational load on rank $r$ is

| $$\ell_{r}=\sum_{e\in\mathcal{E}_{r}}\sum_{r^{\prime}=0}^{R-1}n_{r^{\prime}e}.$$ | (5) |
| --- | --- |

Let the global mean load be $\bar{\ell}=\frac{1}{R}\sum_{r}\ell_{r}$ . The excess load and spare capacity of rank $r$ are

| $$\mathrm{excess}_{r}=\max(\ell_{r}-\bar{\ell},\ 0),\quad\mathrm{spare}_{r}=\max(\bar{\ell}-\ell_{r},\ 0).$$ | (6) |
| --- | --- |

The load imbalance ratio is

| $$\rho=\frac{\max(\ell_{0},\,\ell_{1},\,\ldots,\,\ell_{R-1})-\bar{\ell}}{\bar{\ell}}.$$ | (7) |
| --- | --- |

In synchronous training, overall latency is determined by $\max_{r}\ell_{r}$ ; reducing $\rho$ to near zero is the primary objective. The sets of hot ranks and cold ranks are

| $$\mathcal{H}=\{r\mid\mathrm{excess}_{r}>0\},\quad\mathcal{C}=\{r\mid\mathrm{spare}_{r}>0\}.$$ | (8) |
| --- | --- |

Let $z_{er}\in\{0,1\}$ be the replica placement indicator, where $e$ is an expert held by a hot rank ( $r_{e}\in\mathcal{H}$ ) and $r\in\mathcal{C}$ is the target cold rank. Once a placement scheme $\mathbf{z}$ is determined, token routing is adjusted accordingly; let $\rho(\mathbf{z})$ denote the residual imbalance after adjustment. The optimization objective is

| $\displaystyle\min_{\mathbf{z}\in\{0,1\}^{E\times|\mathcal{C}|}}$ | $\displaystyle\quad\underbrace{\rho(\mathbf{z})}_{\text{residual imbalance}}+\mu\cdot\underbrace{\sum_{e,r}z_{er}\cdot W_{r_{e},r}}_{\text{weighted replica comm.\ cost}}$ | (9) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad\sum_{e}z_{er}\leq K,\quad\forall r\in\mathcal{C}$ | |

where $\mu>0$ is a trade-off coefficient between balancing effectiveness and communication cost, and $W_{r_{e},r}$ is the communication cost from the home rank $r_{e}$ of expert $e$ to target cold rank $r$ , defined by the cluster topology:

| $$W_{r_{e},r}=\begin{cases}1&\text{if }r_{e}\text{ and }r\text{ are on the same node}\\ \lambda&\text{if }r_{e}\text{ and }r\text{ are on different nodes.}\end{cases}$$ | (10) |
| --- | --- |

The parameter $\lambda>1$ reflects the bandwidth disparity between inter-node and intra-node links; we set $\lambda=3$ in our experiments. The fundamental limitation of existing replica placement strategies is that their objectives include only the $\rho(\mathbf{z})$ term, with communication cost $W_{r_{e},r}$ entirely absent, causing replicas to scatter across inter-node ranks and incurring unnecessary inter-node communication overhead. This paper incorporates $W_{r_{e},r}$ into the replica-placement objective, weighted by the 0/1 indicator $z_{er}$ , to reflect the fixed topology-dependent cost of transmitting guest expert weights during expert dispatch. Because this objective jointly involves discrete replica selection, spare-slot capacity constraints, and integer token assignment, we do not directly solve the mixed-integer problem. Instead, we use Sinkhorn-Knopp iterations to construct a rank-level topology-aware flow hint, and then generate an executable plan through discrete matching and token assignment.

### A.2 Phase 1: Sinkhorn-Knopp Topology-Aware Flow Planning

The bi-objective problem above involves both discrete replica placement decisions and continuous token allocation, and direct joint solving causes the problem scale to grow rapidly with the EP degree. We decompose it into three cooperative, progressively refined phases. Phase 1 uses balanced optimal transport to generate rank-level topology-aware soft flow hints; Phase 2 combines the flow hints with residual spillover and spare capacity to produce integer replica assignments at expert granularity, using column-priority competition to ensure fair scheduling across ranks; Phase 3 performs precise token-to-spare-slot assignment at token granularity via a Lagrangian auction.

When deciding which hot ranks’ excess load should be offloaded to which cold ranks, we prefer routing overflow along intra-node bandwidth. This is a global trade-off problem in which greedy incremental allocation cannot guarantee globally consistent topology preferences. Phase 1 formulates a rank-level topology-cost optimal transport problem: the excess-load vector $\mathbf{s}\in\mathbb{R}^{R}$ provides supply, and the spare-capacity vector $\mathbf{d}\in\mathbb{R}^{R}$ provides demand, with zero supply on non-hot ranks and zero demand on non-cold ranks. Since both vectors are defined with respect to the same mean load $\bar{\ell}$ , they have equal total mass in exact arithmetic:

| $$\sum_{r=0}^{R-1}s_{r}=\sum_{r=0}^{R-1}d_{r}.$$ | (11) |
| --- | --- |

Therefore, Phase 1 uses balanced OT rather than unbalanced OT. Given the topology cost matrix $W\in\mathbb{R}^{R\times R}$ , the rank-level transport plan $T^{*}\in\mathbb{R}^{R\times R}_{\geq 0}$ satisfies equality marginal constraints:

| $\displaystyle T^{*}=\arg\min_{T\geq 0}$ | $\displaystyle\quad\langle T,W\rangle$ | (12) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad T\mathbf{1}=\mathbf{s},\quad T^{\top}\mathbf{1}=\mathbf{d}.$ | |

The raw OT problem requires LP solving, which is complex to implement on GPU. Introducing a negative-entropy regularization term $H(T)=-\sum_{ij}T_{ij}\log T_{ij}$ relaxes it to

| $\displaystyle T^{*}_{\varepsilon}=\arg\min_{T\geq 0}$ | $\displaystyle\quad\langle T,W\rangle-\varepsilon H(T)$ | (13) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad T\mathbf{1}=\mathbf{s},\quad T^{\top}\mathbf{1}=\mathbf{d}.$ | |

The optimal solution of this relaxed problem possesses a Gibbs kernel structure. Constructing the Gibbs kernel matrix $M\in\mathbb{R}^{R\times R}$ with elements $M_{ij}=\exp(-W_{ij}/\varepsilon)$ , the optimal solution takes the form

| $$T^{*}_{\varepsilon}=\mathrm{diag}(\mathbf{u})\,M\,\mathrm{diag}(\mathbf{v}).$$ | (14) |
| --- | --- |

Setting $\varepsilon=\lambda$ , the kernel value ratio between intra-node and inter-node entries is

| $$\frac{M_{\mathrm{intra}}}{M_{\mathrm{inter}}}=\exp\!\left(\frac{\lambda-1}{\lambda}\right).$$ | (15) |
| --- | --- |

This induces soft topological preferences. Unlike LPLB, which imposes predefined graph topologies (Cube, Torus) as hard constraints, soft preferences preserve a larger candidate space under extreme imbalance: when intra-node capacity is insufficient, inter-node ranks remain feasible candidates with higher cost rather than being removed by a fixed graph. The scaling vectors $(\mathbf{u},\mathbf{v})$ are solved via alternating Sinkhorn-Knopp GEMV iterations:

| $$\mathbf{u}^{(t+1)}=\frac{\tilde{\mathbf{s}}}{M\,\mathbf{v}^{(t)}},\qquad\mathbf{v}^{(t+1)}=\frac{\mathbf{d}}{M^{\top}\mathbf{u}^{(t+1)}},$$ | (16) |
| --- | --- |

where $\tilde{\mathbf{s}}=\gamma\mathbf{s}$ and $\gamma=\min(1,\sum_{r}d_{r}/\max(\sum_{r}s_{r},\epsilon_{0}))$ . In exact arithmetic, $\tilde{\mathbf{s}}=\mathbf{s}$ ; this scaling is only an implementation safeguard against integer mean loads, finite precision, or anomalous inputs that make the total supply slightly exceed the total demand. After a fixed number of iterations, we obtain $T=\mathrm{diag}(\mathbf{u})M\mathrm{diag}(\mathbf{v})$ . The implementation further applies a column-cap safeguard:

| $$T_{ij}\,\mathord{\leftarrow}\,{}T_{ij}\cdot\min\!\left(1,\frac{d_{j}}{\sum_{i}T_{ij}+\epsilon_{0}}\right),$$ | (17) |
| --- | --- |

which ensures that the flow hint does not numerically exceed each target rank’s spare capacity. These supply scaling and column cap operations are not an unbalanced OT solver; they are feasibility safeguards around a balanced Sinkhorn flow hint. The Phase 1 output is not executed directly. Instead, the rank-level plan is expanded to the expert dimension according to each expert’s home rank. This yields the OT flow hint matrix $T_{\mathrm{er}}\in\mathbb{R}^{E\times R}$ , where each element $(T_{\mathrm{er}})_{e,r}=T_{r_{e},r}$ represents the Phase 1 flow strength for offloading expert $e$ from its home rank $r_{e}$ to cold rank $r$ . Its normalized form is used as the third-level scoring signal in Phase 2.

### A.3 Phase 2: Column-Priority Iterative Matching

Phase 1 provides a rank-level flow hint, but replica placement is fundamentally an integer decision. Each cold rank accommodates at most $K$ complete expert replicas, and multiple cold ranks may simultaneously contend for the same hotspot expert. Phase 2 combines this hint with residual spillover and spare capacity to produce concrete binary decisions of the form which expert is placed in which spare slot.

Within each hot rank, experts are sorted in ascending order of load, and the spillover amount $\mathrm{spill}_{e}$ that each expert can externally absorb is computed via cumulative excess differencing. Let $x_{r,1}\leq x_{r,2}\leq\cdots\leq x_{r,E/R}$ be the sorted expert loads; the cumulative excess of rank $r$ at position $k$ is

| $$\sigma_{r,k}=\max\!\left(\sum_{j=1}^{k}x_{r,j}-\bar{\ell},\ 0\right),$$ | (18) |
| --- | --- |

and the marginal spillover contribution at sorted position $k$ is

| $$\tilde{s}_{r,k}=\sigma_{r,k}-\sigma_{r,k-1},\quad(\sigma_{r,0}=0).$$ | (19) |
| --- | --- |

After remapping to original expert indices we obtain $\mathrm{spill}\in\mathbb{R}^{E}$ , ensuring lightly loaded experts have zero spillover while heavily loaded experts progressively assume spill responsibility in proportion to their marginal contribution. Meanwhile, $\mathrm{spare}_{r}=\max(\bar{\ell}-\ell_{r},0)$ denotes the remaining capacity that cold rank $r$ can accept relative to the mean load $\bar{\ell}$ . Therefore, when expert $e$ is placed on cold rank $r$ , at most $\min(\mathrm{spill}_{e},\mathrm{spare}_{r})$ tokens can be redistributed, which represents the maximum load-balance improvement achievable by this match.

Phase 2 selects $K$ hot experts for each cold rank $r$ and determines allocation amounts $g_{er}\geq 0$ to maximize total redistributed load:

| $\displaystyle\max_{g_{er}\geq 0}$ | $\displaystyle\quad\sum_{e,\,r\in\mathcal{C}}g_{er}$ | (20) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad\sum_{r}g_{er}\leq\mathrm{spill}_{e},\quad\forall e$ | |
| | $\displaystyle\quad\sum_{e}g_{er}\leq\mathrm{spare}_{r},\quad\forall r\in\mathcal{C}$ | |
| | $\displaystyle\quad|\{e\mid g_{er}>0\}|\leq K,\quad\forall r\in\mathcal{C}.$ | |

A three-level priority score is defined for each (cold rank $r$ , hot expert $e$ ) pair:

| $$\begin{split}\mathrm{score}_{er}=&\underbrace{\min(\mathrm{spill}_{e},\ \mathrm{spare}_{r})}_{\text{primary: balance gain}}\\ &+\alpha\underbrace{B_{er}}_{\begin{subarray}{c}\text{secondary:}\\ \text{topo.\ pref.}\end{subarray}}+0.1\alpha\underbrace{(T_{\mathrm{er}})_{\mathrm{norm}}}_{\begin{subarray}{c}\text{tertiary:}\\ \text{OT hint}\end{subarray}}\end{split}$$ | (21) |
| --- | --- |

where $\alpha=\bar{\ell}R/E$ is a dimensional alignment coefficient ensuring the primary term dominates the secondary, so balance effectiveness takes priority over topological preference. $(T_{\mathrm{er}})_{\mathrm{norm}}=T_{\mathrm{er}}/\max(\mathrm{excess}_{r_{e}},\epsilon_{0})$ denotes the normalized OT flow hint. It measures the relative strength of the Phase 1 recommendation to offload expert $e$ from its home rank $r_{e}$ to cold rank $r$ , and serves as a global-optimality tiebreaker. The topology preference matrix $B_{er}$ is

| $$B_{er}=\begin{cases}1&\text{if }e\text{ and rank }r\text{ are intra-node}\\ w_{\mathrm{inter}}&\text{if }e\text{ and rank }r\text{ are inter-node, }w_{\mathrm{inter}}<1\\ 0&\text{if }e\text{ belongs to rank }r\text{ (home).}\end{cases}$$ | (22) |
| --- | --- |

The choice of matching direction is critical. If experts are iterated as the outer loop (row-priority), heavily loaded experts greedily occupy all spare slots, leaving lightly loaded ranks with insufficient scheduling opportunities and residual imbalance of 7–10%. To address this, we propose column-priority iterative matching from the cold rank perspective. In each round, every cold rank independently selects its highest-scoring candidate expert. If multiple cold ranks select the same expert, a conflict arbitration mechanism keeps the best match and lets the losing cold ranks re-enter the next round. This perspective shift guarantees each cold rank an independent competition opportunity per round, reducing residual imbalance to 1–2%. The detailed procedure is given in Algorithm 2; the outer loop runs $K$ times, the inner loop resolves conflicts with a fixed iteration count, and the entire procedure is free of dynamic branches.

Algorithm 2 Column-Priority Iterative Matching (Phase 2)

0: Spillover $\mathrm{spill}_{e}$ , spare capacity $\mathrm{spare}_{r}$ , topology preference matrix $B_{er}$ , OT hint $T_{\mathrm{er}}$ , replica count $K$

0: $A\in\mathbb{Z}_{\geq 0}^{E\times S}$ : planned token count from expert $e$ to spare slot $s$ ( $S=|\mathcal{C}|\times K$ )

1: $U_{er}\,\mathord{\leftarrow}\,0\ (\forall e,r)$ ; $A_{es}\,\mathord{\leftarrow}\,0\ (\forall e,s)$ { $U_{er}{=}1$ : expert $e$ assigned to rank $r$ }

2: for $k\,\mathord{\leftarrow}\,0,1,\ldots,K-1$ do

3: $m_{r}\,\mathord{\leftarrow}\,0\ (\forall r)$ {cold ranks matched in this round}

4: for $\mathrm{inner}\,\mathord{\leftarrow}\,0,1,\ldots,|\mathcal{C}|-1$ do

5: // Step 1: Compute scores and mask invalid entries

6: $\mathrm{score}_{er}\,\mathord{\leftarrow}\,{}\min(\mathrm{spill}_{e},\mathrm{spare}_{r})\,+\,\alpha B_{er}\,+\,0.1\alpha(T_{\mathrm{er}})_{\mathrm{norm}}$

7: if $e\in\mathcal{E}_{r}$ or $U_{er}{=}1$ or $m_{r}{=}1$ or $\mathrm{spare}_{r}{\leq}0$ or $\mathrm{spill}_{e}{\leq}0$ then

8: $\mathrm{score}_{er}\,\mathord{\leftarrow}\,-\infty$

9: end if

10: // Step 2: Cold ranks choose best experts

11: $e^{*}_{r}\,\mathord{\leftarrow}\,{}\arg\max_{e}\;\mathrm{score}_{er}$ ; $\mathcal{V}\,\mathord{\leftarrow}\,{}\{r\,|\,\max_{e}\,\mathrm{score}_{er}{>}-\infty\}$

12: // Step 3: Resolve expert-rank conflicts

13: $P_{er}\,\mathord{\leftarrow}\,\mathbf{1}[r\in\mathcal{V}]\cdot\mathbf{1}[e^{*}_{r}{=}e]$

14: $r^{*}_{e}\,\mathord{\leftarrow}\,\arg\max_{r}\,(\mathrm{score}\odot P)_{er}$ $(\forall\,e\!:\!\sum_{r}P_{er}{>}0)$

15: $\delta_{er}\,\mathord{\leftarrow}\,\mathbf{1}[r^{*}_{e}{=}r]\cdot P_{er}$

16: // Step 4: Update assignments and residuals

17: $g_{er}\,\mathord{\leftarrow}\,\delta_{er}\cdot\min(\mathrm{spill}_{e},\;\mathrm{spare}_{r})$

18: $\mathrm{spill}_{e}\mathrel{-}=\textstyle\sum_{r}g_{er}$ ; $\mathrm{spare}_{r}\mathrel{-}=\textstyle\sum_{e}g_{er}$

19: $U_{er}\,\mathord{\leftarrow}\,{}U_{er}\vee\delta_{er}$ ; $m_{r}\,\mathord{\leftarrow}\,{}m_{r}\vee(\textstyle\sum_{e}\delta_{er}{>}0)$

20: end for

21: $A\,\mathord{\leftarrow}\,{}A+\mathrm{scatter}(g,\;\text{spare slot }k)$

22: end for

### A.4 Phase 3: Lagrangian Auction Token Assignment

Phase 2 determines that expert $e$ plans to assign $A_{es}$ tokens to spare slot $s$ ; however, tokens for expert $e$ are distributed across multiple ranks ( $n_{r^{\prime}e}$ tokens per rank $r^{\prime}$ ), requiring determination of the actual contribution $X_{r^{\prime}es}$ from each rank $r^{\prime}$ , subject to

| $$\sum_{r^{\prime}}X_{r^{\prime}es}=A_{es},\quad\sum_{s}X_{r^{\prime}es}\leq n_{r^{\prime}e},\quad X_{r^{\prime}es}\geq 0.$$ | (23) |
| --- | --- |

Proportional allocation introduces floating-point rounding errors and ignores topological preference. Phase 3 therefore introduces a Lagrangian auction mechanism. Introducing Lagrange multipliers (prices) $p_{r^{\prime}}\geq 0$ for the rank capacity constraints, the augmented objective is

| $\displaystyle\max_{X\geq 0}$ | $\displaystyle\quad\sum_{r^{\prime},s}\left(B_{r^{\prime}s}-p_{r^{\prime}}\right)X_{r^{\prime}s}$ | (24) |
| --- | --- | --- |
| s.t. | $\displaystyle\quad\sum_{r^{\prime}}X_{r^{\prime}s}\leq d_{s},\quad X_{r^{\prime}s}\leq n_{r^{\prime}e_{s}},$ | |

where $B_{r^{\prime}s}$ is the topology bonus ( $1$ for intra-node, $w_{\mathrm{inter}}$ for inter-node) and $d_{s}=A_{e_{s}s}$ is the planned allocation for spare slot $s$ . In each round, each spare slot bids for a source rank by net profit:

| $$\mathrm{winner}(s)=\arg\max_{r^{\prime}}\,(B_{r^{\prime}s}-p_{r^{\prime}}).$$ | (25) |
| --- | --- |

After a winning rank completes its allocation, its price monotonically increases ( $p_{r^{\prime}}\,\mathord{\leftarrow}\,{}p_{r^{\prime}}+\varepsilon$ ), naturally reducing its competitiveness in subsequent rounds, thereby achieving fair load distribution with embedded topological preference. A fixed iteration count ensures CUDA Graph compatibility, eliminates floating-point truncation, and guarantees exact token conservation. The complete procedure is given in Algorithm 3.

Algorithm 3 Lagrangian Auction Token Assignment (Phase 3)

0: Token counts $n_{re}$ (per rank per expert), planned allocation $A_{es}$ (from Alg. 2), topology bonus $B_{rs}$ , price step $\varepsilon$ , iteration count $T_{\max}$

0: $X_{rs}\in\mathbb{Z}_{\geq 0}$ : actual token count from rank $r$ to spare slot $s$

1: $p_{r}\,\mathord{\leftarrow}\,0\ (\forall r)$ ; $X_{rs}\,\mathord{\leftarrow}\,0\ (\forall r,s)$ {Initialize Lagrange multipliers}

2: for $t\,\mathord{\leftarrow}\,1,2,\ldots,T_{\max}$ do

3: // Step 1: Spare slots bid for source ranks

4: $\mathrm{score}_{rs}\,\mathord{\leftarrow}\,{}B_{rs}-p_{r}$

5: if $n_{r,e_{s}}\leq 0$ or $A_{e_{s},s}\leq 0$ then

6: $\mathrm{score}_{rs}\,\mathord{\leftarrow}\,-\infty$

7: end if

8: $r^{*}_{s}\,\mathord{\leftarrow}\,\arg\max_{r}\;\mathrm{score}_{rs}$

9: // Step 2: Ranks serve highest-profit slots

10: $c_{rs}\,\mathord{\leftarrow}\,\mathbf{1}[r^{*}_{s}{=}r]$

11: $s^{*}_{r}\,\mathord{\leftarrow}\,\arg\max_{s}\,(\mathrm{score}\odot c)_{rs}$

12: // Step 3: Compute allocation (bounded by $n_{re}$ , $A_{es}$ )

13: $x_{r}\,\mathord{\leftarrow}\,{}\min(n_{r,e_{s^{*}_{r}}},\;A_{e_{s^{*}_{r}},s^{*}_{r}})\cdot\mathbf{1}[s^{*}_{r}\text{ valid}]$

14: // Step 4: Update $X$ , $n$ , $A$ , and Lagrange multipliers

15: $X_{r,s^{*}_{r}}\,\mathord{\leftarrow}\,{}X_{r,s^{*}_{r}}+x_{r}$

16: $n_{r,e_{s^{*}_{r}}}\,\mathord{\leftarrow}\,{}n_{r,e_{s^{*}_{r}}}-x_{r}$

17: $A_{e_{s^{*}_{r}},s^{*}_{r}}\,\mathord{\leftarrow}\,{}A_{e_{s^{*}_{r}},s^{*}_{r}}-x_{r}$

18: $p_{r}\,\mathord{\leftarrow}\,{}p_{r}+\varepsilon\cdot\mathbf{1}[x_{r}{>}0]$

19: end for

## Appendix B Supplementary Details for the Experiments

This appendix reports the full computing environment (§B.1), the complete set of training hyperparameters (§B.2), and the implementation and usage of TAOT (§B.3).

### B.1 Computing Environment

All end-to-end experiments run on four training nodes, each with eight NVIDIA A800-SXM4-80GB GPUs (32 GPUs in total). GPUs within a node are connected by NVLink, and inter-node communication uses InfiniBand; this two-tier interconnect is exactly the source of the intra-/inter-node cost gap modeled by the topology cost matrix $W$ , with the inter-node factor set to $\lambda=3$ in our experiments. The distributed training system is an in-house framework built on Megatron-Core. Table 3 lists the detailed hardware and software configuration of each node.

Table 3: Per-node hardware and software environment.

| Component | Specification |
| --- | --- |
| CPU | 2 $\times$ Intel Xeon Platinum 8350C @ 2.60 GHz |
| | (32 cores/socket, 2 threads/core) |
| Memory | 1.5 TiB DRAM |
| GPU | 8 $\times$ NVIDIA A800-SXM4-80GB |
| Intra-node | NVLink |
| Inter-node | InfiniBand |
| OS | Ubuntu 24.04.2 LTS (kernel 5.15.0-124) |
| GPU driver | 535.230.02 |
| CUDA | 12.9 (V12.9.86) |
| PyTorch | 2.8.0 (NVIDIA NGC 25.06) |
| cuDNN / NCCL | 9.16.0 / 2.27.3 |
| Libraries | transformers 5.3.0, triton 3.3.0 |

### B.2 Training Hyperparameters

The end-to-end evaluation uses the Qwen3-30B-A3B MoE model on the Pile-test dataset under the TP4 PP2 EP16 parallel configuration. Since TAOT operates purely at the system-execution level and does not alter the routing semantics or the model outputs, its balancing and communication behavior is independent of the specific corpus; Pile-test only serves as a representative pretraining workload that produces realistic expert-routing traffic. To prevent routing-level regularization from masking the behavior of system-level dynamic balancing, the MoE auxiliary load-balancing loss is disabled, so the routing distribution is determined by the model itself. Table 4 lists the complete set of hyperparameters.

Table 4: End-to-end training hyperparameters.

| Hyperparameter | Value |
| --- | --- |
| Model / sequence | |
| Model | Qwen3-30B-A3B (MoE) |
| Rotary base | 1,000,000 |
| Sequence length | 32,768 |
| Max position emb. | 32,768 |
| Init method std | 0.006 |
| Optimization | |
| Micro-batch size | 3 |
| Global batch size | 96 |
| Optimizer | Adam ( $\beta_{1}{=}0.9$ , $\beta_{2}{=}0.95$ , $\epsilon{=}10^{-8}$ ) |
| Learning rate | $1.0\times 10^{-5}$ (min $1.0\times 10^{-6}$ ) |
| LR schedule | cosine, warmup fraction 0.002 |
| Train / decay iters | 50,000 / 50,000 |
| Weight decay | 0.1 |
| Grad clip | 1.0 |
| Norm epsilon | $10^{-6}$ |
| Precision | bf16 (precision-aware optimizer) |
| Initial loss scale | 65,536 |
| MoE / routing | |
| Router top- $k$ | 8 |
| Router dtype | fp32 |
| Aux-loss | disabled |
| Grouped GEMM | enabled |
| Parallelism / memory | |
| TP / PP / EP | 4 / 2 / 16 |
| Expert TP size | 1 |
| Virtual PP stages | 3 |
| Sequence parallel | enabled |
| Distributed optimizer | ZeRO-1 |
| Recomputation | full, block, 24 layers |
| Comm. backend | NCCL |

### B.3 Implementation and Usage

TAOT is integrated into the training framework as an extension of the guest-expert mechanism and is enabled through command-line arguments. Two functions are exposed to the user. The topology-aware expert-dispatch planner is selected with --moe-echo-algorithm, which chooses the specific planning algorithm used in the planning phases. The communication overlap is turned on with --moe-echo-expert-dispatch-overlap, which overlaps guest-expert weight transfer with home-expert computation to hide the communication latency. A minimal configuration enables --moe-enable-echo, sets the number of spare (guest) expert slots per rank with --moe-num-echo-experts, and selects the planning algorithm with --moe-echo-algorithm sinkhorn (sinkhorn for TAOT). Table 5 lists all available command-line arguments.

Table 5: Command-line arguments exposed by TAOT.

| Argument | Description |
| --- | --- |
| Core | |
| --moe-enable-echo | Enable guest-expert load balancing. |
| --moe-num-echo-experts K | Spare expert slots per rank ( $K$ ; a multiple of the EP degree). |
| --moe-echo-algorithm sinkhorn | Planning algorithm: sinkhorn (TAOT). |
| Efficiency | |
| --moe-echo-expert-dispatch-overlap | Overlap guest-expert dispatch with home-expert computation. |
| --moe-echo-expert-dispatcher-type | Collective backend for expert-parameter fetch: alltoall or hybridep. |
| Diagnostics | |
| --moe-echo-log-steps 1,3,5 | Log dispatch statistics at the given global steps. |
| --moe-echo-log-layers 1,2,3,4 | Restrict logging to the given transformer layers. |
| --moe-echo-log-file PATH | Output file for dispatch diagnostics. |

A few arguments deserve further explanation. --moe-num-echo-experts sets the number of spare (guest) expert slots reserved per rank ( $K$ ); it must be a multiple of the EP degree so that the reserved slots are distributed evenly across all EP ranks. --moe-echo-expert-dispatcher-type selects the communication backend used to fetch guest-expert parameters: alltoall uses a plain All-to-All, while hybridep uses a dedicated communication library as an alternative backend.

The three diagnostic arguments control logging. --moe-echo-log-steps specifies the global training steps at which dispatch statistics are recorded (e.g. 1,3,5); --moe-echo-log-layers restricts logging to the given transformer layers (e.g. 1,2,3,4); and --moe-echo-log-file sets the output file path for the diagnostics. When enabled, TAOT produces a per-step, per-layer report organized into four parts: (1) the per-rank and per-expert load before echo routing, with hot ranks and hot experts marked; (2) the cloning plan, listing for each cloned hot expert its target spare slot, whether the copy is intra- or inter-node, and the number of tokens rerouted, followed by a topology summary of intra-/inter-node copy counts and the weighted communication cost; (3) the projected per-rank load after routing; and (4) a load-balance improvement summary reporting the imbalance before and after, the peak-load reduction, the fraction of tokens rerouted, and the final intra-/inter-node copy counts and weighted cost. This report makes the balancing behavior of each planning invocation directly inspectable.
