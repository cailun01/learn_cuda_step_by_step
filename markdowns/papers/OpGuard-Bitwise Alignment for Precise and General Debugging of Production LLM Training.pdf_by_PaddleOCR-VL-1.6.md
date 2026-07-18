# OPGUARD: Bitwise Alignment for Precise and General Debugging of Production LLM Training

Ziming Zhou and Yinjie Zhao, University of Michigan; Hang Zhu, Wenxiao Wang, Zhihao Bai, Yun Zhang, Shuguang Wang, and Haibin Lin, ByteDance Seed; Peng Huang, University of Michigan

https://www.usenix.org/conference/osdi26/presentation/zhou-ziming

This paper is included in the Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation.

July 13-15, 2026 · Seattle, WA, USA

ISBN 978-1-939133-55-7

Open access to the Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation is sponsored by

# OPGUARD: Bitwise Alignment for Precise and General Debugging of Production LLM Training

Ziming Zhou $ ^{1} $, Yinjie Zhao $ ^{1} $, Hang Zhu $ ^{2} $, Wenxiao Wang $ ^{2} $, Zhihao Bai $ ^{2} $, Yun Zhang $ ^{2} $, Shuguang Wang $ ^{2} $, Haibin Lin $ ^{2} $, Peng Huang $ ^{1} $

 $ ^{1} $University of Michigan   $ ^{2} $ByteDance Seed

## Abstract

Large-scale LLM training runs on many GPUs for weeks atop rapidly evolving software stacks. Bugs or hardware glitches can silently corrupt the computation and only surface much later. Debugging becomes finding a needle in a haystack across time. Developers often use another training run and compare their loss, gradient norms, etc. But these aggregate signals are noisy and easily diluted across millions of operations, offering little guidance on why the divergence occurs.

This paper introduces bitwise alignment as a correctness or-acle and debugging primitive for LLM training, and OpGUARD, a practical system that realizes it at production scale. OpGUARD discovers semantic-stable operator boundaries across heterogeneous training stacks, and wraps them with lightweight fingerprinting. A schedule-tolerant mapper computes the longest prefix where two executions produce bitwise-identical tensors. The first mismatching point becomes a pivot for debugging and is presented with rich context. By carefully controlling benign nondeterminism, OpGUARD makes the first mismatch strong evidence of error. OpGUARD has been deployed at ByteDance across pre-training and post-training workloads. It diagnosed over twenty production issues, including subtle kernel races and silent data corruptions missed by existing checks, reducing debugging time from days to minutes.

## 1 Introduction

Large language model (LLM) training runs on a large number of GPUs for weeks [19, 29] on top of a complex software stack composed of user code, compilers, libraries, CUDA kernels, distributed runtime, etc. This stack also undergoes frequent updates [28], so bugs and hardware glitches are inevitable [17, 22]. Their symptoms are often subtle, such as loss spikes, gradient-norm drift, degraded model quality [35, 43, 77, 87].

When such an anomaly arises, developers need to determine (1) is the run truly buggy, and if so, (2) what the root cause is. This is challenging for several reasons. First, rerunning a training job consumes substantial resources, limiting the number of diagnostic reruns developers can afford. Second, the observed signals, such as loss and gradient norms, are only composite metrics aggregated over millions of operations and devices, so an error is easily diluted. Third, LLM training is prone to numerical variations [12, 19, 27, 80], so an anomaly may be harmless noise or early sign of a serious fault.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c65ed20f-cc64-4988-98e7-75a4aa3b3d53/markdown_1/imgs/img_in_image_box_634_359_1113_635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A10%3A04Z%2F-1%2F%2F1a8f0f607b27fc36d788fa2f294872104ba5b214a09cf76a7a75a5f87ccae44e" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1. A tiny race in embedding backward affects one GPU's embedding shard. The next forward step reads the corrupt weight and propagates the error through its TP group and downstream layers. By the time the loss diverges, most GPUs already hold bad tensors.</div> </div>


A production incident illustrates the challenge. In one of our thousand-GPU vision-language model training runs, an alert on the gradient-norm curve was raised after over 3,000 steps. Expert developers spent five days running repeated experiments, toggling flags, and swapping kernels, but made no progress. The root cause turned out to lie in an embedding backward kernel, which had a tiny race condition that perturbed a few rows under rare token patterns (Figure 1).

To cope with the challenge, developers often compare a suspect run with a reference run. The reference run may come from an older release, a branch before a suspected feature, with different flags, with an alternative CUDA kernel, or even on another framework. This comparative strategy has been well studied in conventional debugging: delta debugging and related techniques compare executions, changes, or program states to isolate the minimal failure-inducing input or code [38, 95, 96, 99]. However, in LLM training, today's comparisons still rely on composite signals. Thus, they inherit the same ambiguity that can hide real bugs or raise false alarms. Even when two loss curves clearly differ, they offer little guidance on what causes the divergence. In the above case, developers repeatedly compared signals across runs (Figure 2), but this alone was insufficient to localize the bug.

Our insight is that effective comparisons for LLM training must be unambiguous and early enough. Composite signals have high ambiguity because they mix the effects of many operations and surface long after the original error; low-level code execution traces expose irrelevant details, creating many

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c65ed20f-cc64-4988-98e7-75a4aa3b3d53/markdown_2/imgs/img_in_chart_box_109_143_340_291.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A10%3A06Z%2F-1%2F%2F4fc7359d3a014774fac7a02bdd2c8a0d0ba67b77aa1f184c46e21b58de2d227a" alt="Image" width="18%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c65ed20f-cc64-4988-98e7-75a4aa3b3d53/markdown_2/imgs/img_in_chart_box_355_141_584_296.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A10%3A07Z%2F-1%2F%2Fe1b4c0740222435076adb281c13da3ca2938cc427e521e0dcc8d3c240ed5ae28" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2. Loss and gradient-norm comparisons between a good run and the buggy run around Steps 3050–3450 for Figure 1. The bottom plot highlights where the buggy run first diverges and by how much.</div> </div>


benign differences when compared; tolerance-based tensor comparisons still leave ambiguity with ad-hoc thresholds.

Based on this insight, this paper proposes bitwise alignment as a new correctness oracle and debugging primitive for LLM training. Given two comparable training executions, we view each as a sequence of model-level computation boundaries and compute the longest prefix over which the tensors at corresponding boundaries match bit-for-bit. The first boundary failing this check is then the earliest point where the two runs diverge, regardless of how similar their aggregate metrics might still appear. This provides precise correctness criterion and the first diff becomes the debugging pivot.

At first glance, bitwise alignment seems infeasible for LLM training, which contains numerous sources of nondeterminism such as multi-threading and non-associative reductions. Production pipelines add further complexity through operator fusion, recomputation, graph capture, and backend-specific rewrites. These behaviors suggest that two training runs would diverge quickly, making bitwise alignment too fragile.

This intuition overlooks an opportunity: modern stacks provide substantial determinism control. Randomness can be seeded; kernel libraries expose deterministic modes [18, 24, 50, 51, 82]; data pipelines can be made reproducible[67, 83]; deterministic algorithms exist [20, 65, 73]. However, current determinism settings are scattered and used ad-hocly to improve reproducibility, not to systematically localize bugs.

We design OPGUARD, a system that realizes the idea for production LLM training. OPGUARD leverages existing determinism but organizes it to support debugging, and adds new mechanisms to make bitwise alignment feasible.

In practice, we find the space of bitwise-alignable runs is much broader than expected. With modest care, we can align runs that are several commits apart, runs that enable new features (e.g., activation recomputation [11]), and even runs from different training stacks (e.g., DeepSpeed vs. our custom runtime), as long as they implement the same model computation. This observation underpins our design of OPGUARD and its applicability in complex, evolving LLM training pipelines.

Realizing this versatility requires addressing several challenges. Full-stack determinism is too costly, if not infeasible, for production environments. OPGUARD does not seek absolute determinism. Instead, it identifies and neutralizes avoidable sources of variation for bitwise comparison to be well-posed.

Even so, unavoidable nondeterminism and complexities in production pipelines still pose problems. How to make bitwise alignment robust even when the underlying stack is not fully deterministic and contains aggressive optimizations? Production jobs routinely enable kernel fusion, recomputation, compute-communication overlap, evolving sharding layouts, and graph-captured executions. These optimizations reorder and regroup kernels, so any alignment scheme tied to a particular execution plan is brittle. Large organizations like ByteDance also use multiple training frameworks——PyTorch, DeepSpeed, Megatron, and internal runtimes——whose APIs differ substantially. Correctness checks defined in terms of specific framework APIs are therefore too restrictive and limits available reference runs. Finally, tensors are enormous, making full tensor dumps prohibitively expensive. Their representations can also change under sharding or reshuffling.

To address these challenges, OPGUARD identifies and instruments a small set of semantic-stable boundaries—the lowest-level Python operators that correspond to model semantics, such as linear projections, layer normalization, and attention blocks. These points represent the same mathematical transformation across frameworks. Because these boundaries sit above kernel choices and scheduler decisions, they also become execution-stable: even if one run fuses kernels, overlaps communication differently, or uses a different CUDA Graph capture, the same semantic boundary is still reached and observed. OPGUARD uses a short preflight phase that runs each stack to efficiently discovers these stable boundaries.

OPGUARD automatically inserts a lightweight device-side fingerprint kernel around these boundaries, which emits a constant-size, scale-stable fingerprint. During the main run, OPGUARD records only these fingerprints. This reduces the trace size and ensures the comparison does not depend on the size, layout, or sharding of the underlying tensor. Afterward, OPGUARD uses a schedule-tolerant mapping algorithm to reliably align the fingerprint streams from two executions. It computes their longest bitwise-identical prefix, and reports the first boundary that differs, together with its immediate context. OPGUARD further includes UI support that presents this boundary as a pivot in a unified timeline so developers can visually inspect how the discrepancy propagates.

OPGUARD has been deployed in production in ByteDance for 8 months. It seamlessly supports different pre-training and post-training frameworks and heterogeneous hardware backends. This ease of integration is because OPGUARD observes model-level tensors rather than framework APIs or internals.

To date, OPGUARD has helped diagnose 20 production bug cases, including resolving 11 long-standing difficult cases like the motivating example. They cover a variety of subtle issues, such as nondeterministic races in communication-overlap paths, one-bit routing errors in MoE routing kernels that later explode into shape mismatches, and long-standing cross-stack mismatches such as different loss masking policies between Megatron and FSDP. Across these cases, OPGUARD reduces

diagnosis time from days to minutes. In a separate online SDC-detection mode, OPGUARD has also detected more than 21 silent-data-corruption (SDC) [44] cases. We also evaluated OPGUARD in open-source training ecosystems. It enabled the diagnosis of 4 new reproducible issues and 6 long-standing bugs whose cumulative resolution time exceeded fifteen days.

Besides diagnosis, teams have used OPGUARD as a reliable correctness oracle in scenarios where system changes introduce subtle correctness regressions, including new overlap schedules, recompute policies, sharding layouts, heterogeneous backends such as GPUs and NPUs, and compiler-generated execution paths. These workflows routinely alter execution order, precision, kernel fusion, or parallel boundaries—changes that are notoriously hard to validate and historically have caused silent divergences in production training. OPGUARD provides a principled way to confirm correctness of low-level optimizations. This allows teams to safely innovate on scheduling, parallelism, and compilation.

In summary, this paper makes the following contributions:

In summary, this paper makes the following contributions:

• We formulate bitwise alginment as a new correctness oracle and practical debugging primitive for LLM training.

- We evaluate OPGUARD across production pre-training and post-training pipelines in ByteDance as well as open-source stacks. The results demonstrate its impact.

## 2 Background and Motivation

- We design and implement OPGUARD, a system that realizes this primitive into a practical and scalable workflow.

LLM training requires extensive computation distributed across many devices. A single training run traverses layers of software and hardware: user code that defines the model, optimizer, and configuration; distributed framework that implements data, tensor, and pipeline parallelism [79] across accelerators; runtime that schedules operators and manages multiple CUDA streams [52]; compiler and kernel-generation framework that lower operators into fused CUDA kernels [91].

### 2.1 Correctness Challenges in Large Training Stacks

Our experience in operating large training pipelines suggests that faults can originate from any part of this stack. A small deviation in user code can change the intended computation. Mistakes in the parallelism partitioning, or microbatch ordering, can cause different devices to see inconsistent parameters or activations. Races between transfers and computation can corrupt intermediate state. A collective may reuse a stale buffer or misroute a shard. At lower levels, corner-case kernel fusion bugs, nondeterministic kernels, and hardware-level issues such as silent data corruption, can all produce wrong activations or gradients. Even the systems surrounding a ML framework, such as dataloaders and caching service, may supply incorrect or reordered batches that appear valid.

Moreover, these faults seldom produce an observable symptom at the moment they occur. They often initially affect only a single device or a handful of tensor elements. As computation intensifies and training state synchronizes, this local error gradually propagates. Eventually it manifests as some visible anomaly, e.g., a drift in gradient norms. By that time, the original fault is often many layers and operations away. Worse still, the same symptom can be caused by many possible faults.

These characteristics make correctness debugging in LLM training notoriously challenging. An apparently abnormal signal may turn out to be harmless noise, while a subtle deviation may be the first sign of a serious underlying fault. Localizing the true root cause is akin to finding a needle in a haystack spread across time.

### 2.2 Existing Solutions and Their Gaps

Substantial tools have been created for debugging individual training components. Framework-level debuggers and anomaly modes (e.g., TensorFlow Debugger [84], PyTorch Autograd Anomaly [69]) focus on the training program and catch obvious mis-specifications. GPU correctness and sanitization tools (e.g., cuCatch, NVIDIA Compute Sanitizer, GPUBurn) target kernel behavior and memory errors [8, 39, 54, 81]; MPI and communication checkers such as MUST [86] focus on collectives; hardware-focused tools like DCGM diagnostics [57] watch for device faults; and cluster monitoring systems track service and data anomalies. These tools are useful for identifying local issues, but each tool focuses on a narrow slice of the system. They do not answer the core questions developers face during correctness incidents of an end-to-end training task: (1) is this run still performing the computation as intended? (2) where in this long execution did the misbehavior first occur?

In practice, engineers routinely rely on a pragmatic strategy: they run a candidate training job next to a known-good one with the same checkpoint and seed, then compare their loss curves, gradient norms, activations, and related metrics. This approach is popular because it provides a concrete baseline for an otherwise fuzzy notion of correctness, while fitting naturally into existing rollout workflows. When the two runs match, engineers gain confidence; when they differ, there might be a bug that warrants investigation.

However, these comparisons only operate at composite signals that aggregate the effect of millions of operations, masking subtle discrepancies for long periods while amplifying harmless numeric fluctuations. Across real incidents, we observe that they help reveal two runs have diverged, but they offer little insight about why. Debugging remains a tedious trial-and-error by toggling flags, adjusting settings, swapping kernels, etc. Each rerun consumes costly cluster resources.

What is missing is a precise comparison mechanism to augment this practice. It must surface faults soon as they occur, while pinpointing what causes the divergence. It should remain robust under production training stacks and only reveal true differences in model computation semantics. In addition, it should not require extensive changes to a training pipeline, disable core optimizations, or incur severe slow-down.

## 3 Abstraction: Bitwise Alignment

To address the challenges and gaps described in §2, we advocate for bitwise alignment as a correctness oracle and debugging primitive for LLM training.

Definition 1 (Bitwise alignment). Consider two training executions  $ E_1 $ and  $ E_2 $ that are expected to compute the same model. Each execution produces a sequence of observable boundaries:  $ E_1 = \langle b_1^1, \ldots, b_m^1 \rangle $ and  $ E_2 = \langle b_1^2, \ldots, b_m^2 \rangle $. A boundary  $ b $ has an identifying model-level operator  $ \sigma(b) $ with an input/output tensor state  $ T(b) $. An alignment between  $ E_1 $ and  $ E_2 $ is an order-preserving partial matching  $ A = \langle (b_{i_1}^1, b_{j_1}^2), \ldots, (b_{i_k}^1, b_{j_k}^2) \rangle $, where  $ \sigma(b_{i_r}^1) = \sigma(b_{j_r}^2) $. Bitwise alignment is the longest prefix of  $ A $ such that every matched pair satisfies  $ T(b_{i_r}^1) \equiv_\text{bit} T(b_{j_r}^2) $.

### 3.1 Alignment Spectrum

A useful way to think about correctness in LLM training is to examine it along a spectrum of alignment strengthen.

At the weakest level, behavior alignment judges whether the overall behavior of a model, e.g., its accuracy, BLEU score [60], or loss curve, remains statistically consistent across runs. This level suffices for high-level monitoring and regression testing but offers no visibility into internal correctness: two runs can exhibit identical accuracy yet silently diverge in intermediate activations or gradients.

A stronger level is numerical alignment, which compares two tensors and treat them as equal if they are close enough, as in torch.allclose [68]. This appears robust, since it tolerates small differences, but in practice it is an unreliable oracle. A  $ 10^{-4} $ difference in logits may be acceptable but may indicate a serious bug for a loss or normalization constant. Choosing a single tolerance that works across layers, data regimes, and models is difficult. In addition, due to floating-point arithmetic's non-associativity, small discrepancies arising from reduction trees, fusion patterns, or accumulation paths will change the results even when the underlying computation is mathematically the same. Raising the tolerance reduces false alarms but will also mask small-but-systematic drifts caused by actual bugs (e.g., losing a few rows in a gradient, missing an update, or corrupting a subset of parameters) [40]. Numerical alignment is inherently ambiguous.

At the strongest level lies bitwise alignment, which demands that the tensors match exactly, bit for bit, across operations in both forward and backward passes. This binary predicate removes ambiguity entirely: two runs are either identical or not. When they differ, the first mismatched operation marks the precise boundary where equivalence breaks, exposing the responsible kernel, reduction order, race, etc. Therefore, it provides strong diagnostic power.

### 3.2 Make Bitwise Alignment a Precise Oracle

For bitwise alignment to serve as a precise oracle, mismatches should indicate a real difference in computation logic rather than incidental noise. This requires three key conditions.

Comparable replay. The two executions should be comparable, i.e., implement the same mathematical logic. They need not be identical binaries. Many useful comparisons intentionally differ in implementation. A related assumption is that an execution can be reproduced given the same data, seeds, and environment. This is often feasible. Unlike conventional systems where reproduction is hard [59, 98], LLM training is fundamentally more reproducible. Its computation follows a mostly static graph of tensor operations, and its inputs are drawn from fixed datasets instead of dynamic, unknown user requests. If two pipelines intentionally read or preprocess data differently, they should first align the input, e.g., using the same checkpoint or captured post-preprocessing tensors. Reproducing a faulty run is generally feasible even when the underlying bug is a data race. LLM training is computation-intensive and repetitive: an operator is often invoked thousands of times per training step and millions of times over a run, which creates abundant opportunities for the race to manifest.

Feasible, however, does not mean cheap. Replaying a large training job consumes substantial resources and time, so a debugging system should require as few reruns as possible. OPGUARD uses one captured faulty run and a reference run to expose the first boundary divergence; the faulty execution itself need not be deterministic.

Controlled nondeterminism. LLM training stacks contain various sources of nondeterminism that can introduce variation between runs even when they do not change the intended computation. We distinguish two categories. Controlled nondeterminism is benign variation in the execution environment, e.g., RNG streams, data order, library kernel choices, collective topologies, and numeric modes. Residual nondeterminism is variation that remains after these controls are fixed, typically because user code, third-party kernels, or hardware behavior is schedule-sensitive. The former should be stabilized so that bitwise comparison is well-posed; the latter is intentionally left visible and treated as a bug signal. §4.2 describes how OPGUARD enforces this split.

Model-level boundaries. Bitwise comparison should be applied at a granularity that yields stable and precise outputs. Comparing at full training steps or whole layers would be too coarse to localize faults. Comparing at every Python-level callsite would be too noisy and inconsistent: many functions do not operate on tensors, and those that do may be reordered, fused, or eliminated by tracing and compilation passes. Conversely, if the comparison is too low-level, e.g., framework internals or temporary buffers, it becomes highly sensitive to implementation details. Small changes in heuristics, autotuning, or vendor libraries can add, rename, or remove temporary tensors without affecting the model semantics.

We find the right granularity for bitwise alignment are model-level operators whose input and output tensors are materialized in every valid execution of the model, e.g., a linear projection, a layer-normalization call, an attention block,

or an MLP submodule. We call those comparison points model-level boundaries. By materialized tensors we mean those that any faithful implementation should produce and pass to the next model-level operator as opposed to transient buffers, which a compiler may create, rename, or eliminate. These tensors define the contract between adjacent model components. Backends may change kernel schedules, fusion plans, or temporary buffers, but changing a boundary tensor changes the model computation. A match at such a boundary implies that the proceeding components' transformations are equivalent for that input; a mismatch marks the first component that has divergent transformation. This granularity is stable across framework and backend because different optimizations should preserve model logic; yet it remains fine-grained to localize the divergence to a small region of model code.

## 4 Design of OPGUARD

We design OPGUARD, a system to realize the bitwise alignment abstraction. Our goal is to make OPGUARD practical for production training pipelines. OPGUARD also aims to make bitwise alignment broadly applicable as a general and powerful debugging primitive so it can support comparing executions across frameworks, compilers, libraries, hardware backends, and distributed runtimes, as long as both runs represent the same model computation. Otherwise, bitwise alignment would only be a narrow regression check for nearly identical binaries, which would greatly limit its utility.

Achieving these goals requires turning the insights discussed in §3.2 into concrete mechanisms. Production training pipelines are highly complex and contain aggressive optimizations such as operator fusion, and graph capture and rewriting. These complexities introduce several design challenges for OPGUARD. First, the stable comparison points required by bitwise alignment are not directly exposed by single API surface. OPGUARD needs to efficiently discover the boundaries without requiring users to rewrite models or disable optimizations. Second, production training runs generate enormous tensors. Dumping full tensors is infeasible. OPGUARD should extract lightweight, scale-independent observations that are still informative. Third, even after benign nondeterminism is neutralized, two executions likely will not emit outputs in exactly the same order. OPGUARD should align partially ordered observations and recover the longest prefix.

### 4.1 Overview

OPGUARD addresses these challenges with a three-phase workflow that compares a suspect execution against a reference run (Figure 3) for post-failure root cause diagnosis. OPGUARD has a separate deployment mode for online SDC detection, which is discussed in §6.4. The Preflight phase (§4.3) runs a few iterations in eager mode to discover model-level boundaries (§3.2) shared by both runs, and produces an alignment plan. The Guarded Execution phase (§4.4) wraps the discovered boundaries with input/output fingerprinting and runs the full

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7ac16024-2534-4289-b629-771cc9d118cf/markdown_1/imgs/img_in_image_box_636_143_1113_363.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2F9fbda256ba3e5f66baf82205e9640ec0ad78d3d155d39f71aeccab1b5ca55db3" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3. OPGUARD workflow.</div> </div>


training job, producing compact fingerprint logs. Determinism control ( $ §4.2 $) is applied in this phase as well as in Preflight. The Alignment phase ( $ §4.5 $,  $ §4.6 $) processes the two logs offline. A schedule-tolerant mapper first identifies anchors to partition each trace into windows; within each window, the mapper pairs the remaining boundaries despite fusion, overlap, and asynchrony. Prefix certification then walks the matched boundary pairs to compute the longest bitwise-identical prefix and report the earliest divergent boundary. A visual debugging UI presents this boundary along with surrounding context for engineers to quickly triage and pinpoint the root cause.

### 4.2 Determinism Control

As discussed in §3.2, bitwise alignment is only well-defined if nondeterminism is controlled. Conventional deterministic multithreading systems [6, 7, 15, 16, 42, 46, 47] force reproducible execution by controlling thread schedules, system-call results, and external inputs. One extreme for LLM training is full-stack bitwise determinism, exemplified by PaLM [12]. PaLM's training pipeline was engineered so that, starting from any checkpoint, resuming training produces bitwise identical results. Achieving this required carefully constraining the entire hardware and software stack. Outside such bespoke stacks, this level of control is rare. While mainstream frameworks such as PyTorch and TensorFlow offer deterministic modes, they are best-effort and do not eliminate nondeterminism. Enforcing bitwise determinism across heterogeneous fleets (mixed GPU generations, different drivers/compilers, evolving libraries) is also fragile. A single library upgrade or kernel change can break the assumption.

OPGUARD's goal differs from deterministic runtimes and from PaLM's full-stack discipline. It does not aim to make every run absolutely bitwise deterministic or to impose a deterministic scheduler, which can severely slow down production workloads. Instead, it identifies and fixes controlled nondeterminism: avoidable sources of variation that would otherwise make two runs with the same intended computation perform different arithmetic and make bitwise alignment meaningless. Many numerical differences between runs arise from sources that have nothing to do with model correctness: different shuffling orders, RNG streams, collective algorithms or bucketizations, kernel variants, or numeric modes. If these



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Surface</td><td style='text-align: center; word-wrap: break-word;'>Controlled?</td><td style='text-align: center; word-wrap: break-word;'>What remaining nondeterminism means</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Randomness &amp; data order\n(dropout, shuffling, sampling)</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>We fix all RNG seeds and sampler settings so that both executions see the same mini-batch sequence and the same stochastic draws. If runs still diverge here, it reflects data/config drift.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Framework / library kernels\n(torch ops, cuBLAS/cuDNN, fused kernels)</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>We enable deterministic algorithms and pin kernel choices so that, given the same inputs, the library computes in the same arithmetic order. After this, mismatches usually indicate version/flag skew or a latent library bug, not benign nondeterminism.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Hardware collective / reduction order\n(NCCL tree/ring, chunking, topology)</td><td style='text-align: center; word-wrap: break-word;'>Yes</td><td style='text-align: center; word-wrap: break-word;'>We pin NCCL&#x27;s algorithm and topology so all partial sums follow the same reduction tree. Different trees lead to different FP accumulation orders, so we treat those as different configurations and should not compare them. If the hardware produces different bits despite identical inputs and kernel, this constitutes silent data corruption (SDC).</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>User / third-party code &amp; scheduling\n(custom CUDA kernels, host concurrency, warp/SM timing)</td><td style='text-align: center; word-wrap: break-word;'>No</td><td style='text-align: center; word-wrap: break-word;'>We do not fix CPU thread schedules, warp/SM timing, or user kernel design. Correct kernels must be schedule-invariant. If scheduling changes bits (racy atomics, missing sync, uninitialized memory), that is a bug, not benign nondeterminism, so OPGUARD is meant to expose it.</td></tr></table>

Table 1. OPGUARD distinguishes controlled nondeterminism from residual nondeterminism. Controlled nondeterminism inside the stack (RNG, framework kernels, hardware reduction order) is stabilized so bitwise comparison is well-posed. Residual nondeterminism after these controls is treated as a bug signal when it changes output.

choices differ between runs, they no longer perform the same arithmetic, making bitwise comparison meaningless.

As Table 1 lists, these are exactly the categories OPGUARD controls. The controls are lightweight and do not disable core optimizations or alter user-visible training logic.

Specifically, OPGUARD applies nondeterminism controls at five surfaces. First, it makes randomness and input order replayable by fixing CPU/CUDA RNG state, dropout streams, dataloader workers, sampler state, and distributed initialization, so both executions consume the same mini-batches and stochastic draws. Second, it pins arithmetic choices inside framework and vendor libraries: deterministic algorithm modes, fixed cuDNN/cuBLAS workspace behavior, disabled autotuning, and consistent numeric modes such as TF32 settings keep kernels using the same implementation and accumulation order. Third, it fixes distributed reduction order by pinning collective algorithm, protocol, topology, and bucketization; otherwise two correct runs can differ solely because floating-point partial sums follow different trees. Fourth, when comparing from a checkpoint, it restores all state that affects future execution, including RNG streams, optimizer state, dataloader position, and scheduler counters. Finally, for comparisons across tensor-parallel configurations, OPGUARD can use a TP-simulator mode that executes the full unsharded arithmetic while preserving the logical parallel configuration, preventing sharding-induced reduction-order changes from being mistaken for faults.

Importantly, OPGUARD does not suppress residual nondeterminism in user/third-party code or fix scheduling. Schedule-sensitive custom or third-party kernels (e.g., CUDA/Triton kernels with race conditions or nondeterministic reductions) are treated as part of the system under test rather than stabilized or reasoned about internally. If such a kernel is not schedule-invariant, OPGUARD surfaces the effect as a divergence. Thus controlled nondeterminism is noise that OPGUARD removes, while residual nondeterminism is evidence that the tested system has a latent correctness problem. The exhaustive knob-level recipe is detailed in Appendix A.5.

### 4.3 Preflight: Discovering Stable Model Boundaries

OPGUARD splits debugging into two phases: a short Preflight phase that determines where bitwise comparison should occur and whether the two executions share those points, followed by Guarded Execution that instruments only those points. This separation enables low overhead for long training runs.

Preflight's goal is to discover a shared set of boundaries across two executions that are expected to compute the same model-level transformation. These boundaries should define a stable comparison grid: regardless of differences in compiler passes, fusion strategies, or kernel schedules, the same boundaries in two runs should see the same logical tensors. Thus, same computation is a contract on boundary values, not source code or kernel identity.

We use the MoE block in Figure 4 as a running example throughout the design. The block dispatches tokens with all_to_all_dispatch, normalizes activations with fused_rmsnorm, runs expert computation with grouped_gemm_experts, and combines expert outputs with moe_combine. One execution may fuse adjacent kernels or schedule communication on different streams, but if it implements the same MoE block, it should expose the same logical tensors at the boundaries.

Preflight assumes the runs start from equivalent checkpoints, consume the same training examples in the same microbatch order, make the same seeded random choices, and use the same numerical contract for each boundary (e.g., precision policy, normalization formula, optimizer update rule, and collective reduction order). They may still use different kernels, fusion plans, recomputation strategies, graph-capture schedules, or physical sharding layouts, as long as those choices implement the same boundary-to-boundary tensor transformation.

As discussed in  $ \S $3.2, choosing the right boundary granularity is critical. OPGUARD chooses model-level operators whose input and output tensors are materialized in every valid

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//7ac16024-2534-4289-b629-771cc9d118cf/markdown_3/imgs/img_in_image_box_156_145_1066_623.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A56Z%2F-1%2F%2F6a0845536a9de4e5be0d63762a5231f512d513a0dc9637e9bd6f735d7df24881" alt="Image" width="74%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4. OPGUARD components on one running MoE-block example. (a) Preflight discovers stable model-level boundaries and guarded execution installs input/output XOR probes at those boundaries. (b) Schedule-tolerant alignment pairs boundary logs despite fusion, overlap, and local reordering. (c) Prefix certification reports the first mismatching aligned boundary as the debugging pivot.</div> </div>


execution of the model, specifically the lowest Python-level operators that directly initiate device work (through C++/CUDA kernels), e.g., linear, layer_norm, attention blocks, the four MoE operators in Figure 4. These operators are explicit in model code and define the model computation, while existing in every major training stack. They form a consistent logical order despite backend differences. Bugs must eventually perturb a tensor passed through one boundary.

OPGUARD discovers these boundaries automatically. It executes each pipeline for a few iterations, and enables Python-and device-level tracing for tensor-producing operations. It then inspects the stack frames of these operations and filters out frames originating from JIT internals, compilation runtimes, and vendor libraries. From the remaining frames, OPGUARD selects the nearest user-defined operator as a candidate.

OPGUARD then identifies the device work caused by each candidate operator. This is needed to (1) filter Python call sites to operators that actually launch device work; (2) provide runtime context (streams, launch order, timing, etc.) for later stages. This attribution is non-trivial. A single model-level operator may trigger multiple CUDA or Triton kernels, call vendor libraries, issue collectives, or runtime-scheduled launches. The device trace alone cannot name the model operator that caused these launches, while the Python trace alone does not expose their concrete runtime behavior.

OPGUARD therefore uses a layered attribution scheme. Its Python tracer records the operator intent (function names, callsite, argument summaries). Device-level tracer records kernel launches, memory operations, collectives, streams, and timestamps using the device profiling interface [55] and kernel-launch interception. OPGUARD merges the two views into a unified stream that associates each Python-level operator with the set of device activities it triggers. This provides both the stable operator identifiers for instrumentation and concrete context for attaching fingerprints and later debugging.

### 4.4 Guarded Execution: Fingerprinting at Boundaries

After preflight identifies the boundaries to observe, OPGUARD instruments only those sites during guarded full training execution. The instrumentation is done with framework operators instead of a separate profiling runtime. At each boundary, the original callsite is replaced with a small wrapper that launches a pre-op fingerprint kernel, invokes the original operator, and then launches a post-op fingerprint kernel. All other model code is untouched. Since the wrappers are normal framework operators, they preserve the original execution mode (eager, torch.compile, CUDA Graphs). In Figure 4a, the callsites for all_to_all_dispatch, fused_rmsnorm, grouped_gemm_experts, and moe_combine are replaced with wrappers.

Each wrapper emits a compact trace entry containing the boundary identifier, tensor metadata (shape, dtype, device, stream), rank id, and a local monotonic timestamp. The fingerprint kernels read the input/output tensors and compute a lightweight XOR hash; they add no tensor copies or control logic. Appendix A.4 analyzes the fingerprint's sensitivity to tensor precision, value distributions, and corruption modes.

Correct placement is essential. Modern training stacks routinely overlap computation and communication across

multiple streams, and many operators execute asynchronously. Fingerprints must run exactly where tensors become valid and on the same execution stream as the operator they guard. Thus, each wrapper launches its fingerprint kernels on the operator's own stream and attaches them to the same synchronization points (completion handles, wait_stream sites). This placement embeds fingerprinting into the existing stream graph without introducing additional synchronization or reordering.

Figure 4a illustrates this placement rule on the MoE block. The output probe for all_to_all_dispatch attaches after the collective handle completes; probes around fused_rmsnorm run on its stream; and the probe before grouped_gemm_experts respects the wait edge from the collective stream. In each case, the trace records the tensor at the device-time point where the program consumes or produces it, together with the callsite and local stream-order constraints. The runtime appends these entries to one log in device-dependency order, reusing existing handles and streams so logging adds no cross-stream synchronization and does not alter scheduling.

### 4.5 Schedule-Tolerant Alignment

The mapper looks for high-confidence, order-preserving partial matching. A pair of events are only matched when they share the same boundary identifier, tensor shape and dtype, and rank. A positive score would be given if they have relatively close device-time and operator index. Matching events should preserve relative order: if event a precedes event b in one log, their counterparts should appear in the same order in the other log. Gaps are allowed but penalized. They represent inserted or fused work that remain unmatched.

Even when two executions implement the same computation, their fingerprint logs rarely line up position by position. Stream overlap, fusion, graph rewrites, and backend-specific kernels can introduce local reordering or extra events without changing the boundary values. A positional diff would confuse such schedule skew with real tensor drift.

The mapper’s alignment algorithm runs in three stages. First, it constructs anchors from boundaries that are unique in a local region, appear in both logs, and preserve relative order. A boundary is used as an anchor only when its symbolic operator name and tensor metadata are unambiguous among nearby events. These anchors split the logs into small windows, preventing repeated kernels or ambiguous metadata from pulling the mapper into a globally inconsistent alignment.

Second, within each anchor window, OPGUARD runs a banded monotone dynamic programming algorithm (listed in Appendix A.3). Production traces are mostly ordered: stream overlap, fusion, and graph rewrites usually create short local displacements rather than arbitrary permutations. The band keeps the search near the diagonal, covering these local skews while avoiding the cost and instability of unconstrained global matching. If a true counterpart falls outside the window or is ambiguous, OPGUARD leaves it as a gap.

Third, OPGUARD performs a conservative rescue pass for missed matches that move slightly across anchor boundaries, such as repeated reduction events emitted at different times. The pass scans nearby unmatched events using device-time windows and fingerprint metadata, and adds a pair only when it is consistent with the established monotone alignment.

In Figure 4b, for example, one MoE run records all_to_all_dispatch, fused_rmsnorm, grouped_gemm, and moe_combine; the other reorders grouped_gemm around normalization and fuses fused_rmsnorm with a cast. Anchors keep the shared boundaries in order, local DP absorbs the short displacement, and fused work simply remains unmatched.

### 4.6 Prefix Certification and Fault Localization

Given two aligned traces, what engineers want is not a long list of discrepancies but a single, trustworthy pivot that separates equivalent behavior from a real tensor divergence. In the running example (Figure 4c), the two runs agree through dispatch and normalization, but the first mismatching aligned boundary is moe_combine; this boundary becomes the debugging pivot.

OPGUARD therefore computes a certified prefix: the longest run of matched boundary pairs whose fingerprints agree on both sides. It walks the aligned sequence of boundaries and, at each one, checks whether both executions produced the same tensor. For most boundaries, this is a comparison of the attached fingerprints; suspected mismatches are confirmed with a one-time byte-level tensor comparison. The longest run of successful checks is the certified prefix.

This prefix yields a strong invariant: everything before that point is bitwise identical; everything after is downstream and allowed to differ for benign or faulty reasons. If both runs are supposed to implement the same computation at the reported boundary, a mismatch is strong evidence of a real fault. If instead it reflects an intentional change in the computation (e.g., a different masking convention), the certified prefix still tells engineers exactly how far the two runs behave the same.

OPGUARD reports the first divergent boundary together with its context, including the Python operator, stream, tensor metadata, rank, and timing information. Not all boundary differences are important. Some boundaries legitimately disagree on performance or configuration-dependent values, e.g., XPU utilization $ ^{[10]} $, peak-memory metrics, profiling buffers, RNG state $ ^{[71]} $, sliced views, padded regions, or scratch workspaces. These differences are difficult to eliminate completely with static rules, but easy for engineers to discard in the visualizer. In one major pre-training framework, engineers found only five such cases: three were padded output tensors allocated inside an operator, where the extra elements were never consumed, and two were RNG-state records whose differences stayed in framework bookkeeping while neighboring model tensors still matched. OPGUARD shows the certified prefix as a marker in the timeline, the matching operators around the first divergence, the argument or output that differs, and the corresponding callstack/source location. If the mismatch is isolated

in the middle of otherwise matching neighboring operators, it is usually a false positive rather than a propagated model-state difference. Engineers can then discard the harmless tensor and, when appropriate, add a small filter rule.

## 5 Implementation

We implement OPGUARD with 25.6K lines of code (86.7% Python, 11.3% C++, and 1.1% CUDA).

Identifying Instrumentation Sites in Source Code. Once preflight ( $ §4.3 $) determines which operators to observe, OPGUARD must locate the corresponding source-level sites. This step should tolerate the small, routine edits engineers make during debugging (reordering expressions, inserting print logs, extracting helpers) without new preflight run. OPGUARD therefore uses a pattern-driven watcher rather than line-number tracking. For each traced operation, it re-parses the surrounding source using both abstract syntax tree (AST) and concrete syntax tree (CST). The AST captures the operator's program role (receiver, arguments, operation type), while the CST preserves syntactic structure and keeps instrumentation transparent: engineers may inspect the generated patches when desired, but routine use requires no manual confirmation.

This approach reliably identifies tensor-producing sites across diverse syntactic patterns, including fused expressions, helper-function refactorings, triton kernel launches, and in-place indexed writes. Because instrumentation is inserted statically, OPGUARD preserves the framework's native dispatch and scheduling behavior, avoiding the perturbations of runtime monkeypatching. The code block in Figure 4a illustrates the resulting code-level transformations. Appendix A.2 details the matching rules and algorithms.

Runtime Trace Batching. During tracing, each rank accumulates trace records in an in-memory buffer that batches thousands of entries before flushing them to disk. This batching amortizes queue synchronization, JSON conversion, and file I/O costs. A background consumer thread on each rank then finalizes and writes each batch, offloading all heavyweight CPU work (serialization, I/O, and tensor-to-bytes conversion) from the critical GPU path. As a result, batching eliminates nearly all GPU-CPU synchronization points and reduces tracing overhead to negligible levels. Keeping dump_mode="summary" transfers only XOR signatures, while full tensor dumps are reserved for explicit debugging.

Distributed Trace Collection and Ordering. OPGUARD collects traces on each GPU rank independently and should later assemble them into a consistent global order. Each instrumented operator thus carries two ordering metadata:

(1) Intra-rank ordering. Operations within rank may execute on multiple CUDA streams are completed out of submission order. OPGUARD uses the GPU \%globaltimer values recorded around each XOR kernel to derive a monotonic device-time order that respects inter-stream dependencies.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//afd803c6-df4c-409b-bb8d-d1ac3072ae8d/markdown_1/imgs/img_in_image_box_634_147_1116_344.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A56Z%2F-1%2F%2F855bee11f3cc57eda34c71fae74fd16b3de40baf9fc502cd94c15b132ba010c0" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5. Perfetto visualization for Bug 21.</div> </div>


(2) Inter-rank ordering. Device clocks are not synchronized across ranks. OPGUARD thus orders operators using their Python-level launch timestamps. These reflect global program order and are consistent across nodes; rank ID and per-rank sequence numbers break ties deterministically.

This lightweight scheme yields a coherent global timeline without clock synchronization or CUDA barriers. It assumes that inter-node clock skew is negligible relative to operator latencies, which in our workloads span  $ 10^{-4}-10^{-1} $ seconds. Unlike Spanner [13], which uses bounded clock uncertainty to enforce consistency, our goal is diagnosis. A skewed clock can at worst misorder a few near-concurrent events and does not obscure the divergence OPGUARD is designed to identify.

Trace Visualization. OPGUARD exports its aligned traces to Perfetto [63], the timeline viewer used by torch.profiler, so engineers can inspect divergences without learning a new UI. Each GPU rank is shown as a separate lane with tracks for Python operators, kernel launches, and callstacks. Because OPGUARD reconstructs a logical timeline, all slices are rendered with uniform width, focusing the view on ordering rather than noisy kernel durations. Aligned operators are color-coded and flow links connect corresponding slices across the two executions. This makes the first divergent boundary immediately visible and allows engineers to examine its neighborhood, jump to the source, and check whether later operations re-converge. By embedding alignment metadata and tensor signatures into Perfetto, OPGUARD turns distributed tensor drift into a familiar profile-style visualization (Figure 5).

## 6 Evaluation

Our evaluation answers: (1) how effectively does OPGUARD diagnose production failures in LLM training? (2) how accurately does it localize the first divergent operator under weakened configurations? (3) while designed for software debugging, does OPGUARD help with hardware-induced SDC? (4) how robust is alignment when two executions differ in trace shape? (5) what are the coverage and runtime overheads of OPGUARD across workloads and scales?

### 6.1 Deployment Status and Scale

OPGUARD is deployed in ByteDance's production training environment and is actively used by more than 15 engineering teams across pre-training, post-training, vision-language training, heterogeneous hardware, platform, and compiler

groups. It is exercised on end-to-end model training jobs as well as compiler and kernel pipelines that introduce new fused operators and hardware-specific optimizations.

Debugging Workflow. When a run shows loss drift, nondeterminism, routing instability, or shape errors, engineers first try lightweight triage such as toggling flags, switching kernels, or bisecting the model. Cases unresolved by these approaches are escalated to OPGUARD: engineers pick a reference run or configuration, replay both executions from a shared checkpoint with instrumentation, and inspect the first divergent operator in the visualizer. In this workflow, OPGUARD is the second-line and often final localization tool for difficult cases.

Rollout Timeline. OPGUARD was piloted within pre-training groups from Aug.–Oct. 2025, during which it was validated on real production failures and integrated with job orchestration tools. It was rolled out the broader infrastructure organizations in Nov. 2025. Adoption has since expanded across training, compiler, runtime, and platform teams. OPGUARD is now routinely invoked in production debugging.

### 6.2 Production Failure Diagnosis

Scale and Deployment Modes. OPGUARD has been applied on production jobs of up to 512 XPUs, covering diverse training pipelines. It exposes three deployment modes. In trusted mode, OPGUARD skips a small allowlist of high-confidence primitives and instruments the remaining operators. In full mode, OPGUARD instruments every operator boundary. Engineers use trusted mode by default for reactive two-run debugging and switch to full mode when they need complete coverage. The same debugging workflow can run either as a smaller-scale replay using fewer machines than the original job or as a targeted rerun from a shared checkpoint. The third mode, online SDC detection ( $ §6.4 $), runs continuously alongside long-running production jobs and checks only the communication boundaries needed to identify suspect machines.

Following deployment, OPGUARD has been applied on 20 production failures escalated by engineers. We evaluate all cases, without filtering by reproducibility, complexity, or expected outcome. Across all cases, OPGUARD quickly localized the culprit operators, reducing triage time from multi-day investigations to minutes. Engineers shared positive feedback after using OPGUARD during incident response, e.g.,

“We had been chasing the wrong subsystem for almost a week. OPGUARD showed the exact kernel in under fifteen minutes.”

“Without OPGUARD, we would never have noticed that the drift originated in a single-row race. The loss precision is too low and gives us no clue where to start.”

Table 2 summarizes a representative subset of 11 failures with reliable engineering logs. “Manual triage” measures the time from when a ticket was opened to when engineers identified the root cause and proposed a fix. The fixes themselves are small (typically < 10 LOC), so this interval is dominated by diagnosis. The OPGUARD times are coarse-grained estimates provided by engineers: the time to open OPGUARD's UI, inspect the surfaced first-difference operator, and confirm its correspondence to the actual faulty region. The remaining cases are similar but lack precise timestamps. Table 3 lists the full set and the first diff OPGUARD identifies.

Case Study: (Bug 1). The motivating example (Figure 1) illustrates the challenges of manual diagnosis. The underlying bug is a small race condition in a fused embedding-backward kernel that only corrupts a few floats, which were quickly diluted by gradient aggregation. We observe that the diagnosis was misled due to the lack of spatial and temporal localization. Logs offered little clue about which kernel, device, or communication path was at fault. When symptoms (gradient-norm spike) appeared, they surfaced in different training steps and downstream layers across reruns. Engineers focused debugging efforts on the forward step where the symptom showed up, while the race occurred in the previous backward step.

OPGUARD pinpoints the earliest divergent operator. Across all evaluated failures, this operator lied inside the faulty kernel or its first consumer, which is precise enough for engineers to finish localization with a few quick checks such as selective gradient overrides or microbenchmarks.

In this case, when the same bug reappeared in a later run around Step 1535 instead of Step 3081, engineers did not need to identify that step manually. OPGUARD surfaced the earliest boundary divergence, independent of where the symptom manifested. An early version of OPGUARD did not wrap autograd-launched fused kernels, so it reported the next forward read of the corrupted embedding weights. Even this one-hop signal was decisive: adding a one-line gradient hook restored determinism, confirming embedding backward as the origin. Pinpointing the fused kernel required only one additional targeted test. In current deployments, where OPGUARD wraps backward kernels, it would directly report the embedding backward kernel. This PyTorch kernel introduced the bug seven years ago and is in active use [74].

Case Study: (Bug 12). This case illustrates a different challenge: the first-difference boundary is precise, but the causal mechanism is non-obvious. OpGUARD isolated the earliest divergence to a single torch. scatter_ inside the expert-group repacking logic, where a one-bit SDC misrouted a token to the wrong expert group. Yet the externally visible symptom (a row-level shape mismatch in the backward pass) appeared unrelated to a forward-pass dispatch error, making it difficult for engineers to mentally connect the two.

What made the case tractable is that OPGUARD wraps more than the first diff. After OPGUARD reported the divergent scatter, engineers simply walked the trace downstream and found a shape mismatch in the expert-aggregation op roughly 30 operators later. This hop-by-hop propagation made the causal chain explicit and ruled out alternative hypotheses such



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Case</td><td style='text-align: center; word-wrap: break-word;'>Symptom</td><td style='text-align: center; word-wrap: break-word;'>Root Cause</td><td style='text-align: center; word-wrap: break-word;'>Manual</td><td style='text-align: center; word-wrap: break-word;'>OPGUARD</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 1</td><td style='text-align: center; word-wrap: break-word;'>Loss diverges after ~3080; clean grad-norm</td><td style='text-align: center; word-wrap: break-word;'>Racy torch.embedding backward kernel</td><td style='text-align: center; word-wrap: break-word;'>5 days</td><td style='text-align: center; word-wrap: break-word;'>15 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 4</td><td style='text-align: center; word-wrap: break-word;'>Stream race in FP32 RMSNorm</td><td style='text-align: center; word-wrap: break-word;'>CUDA stream race</td><td style='text-align: center; word-wrap: break-word;'>5 days</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 9</td><td style='text-align: center; word-wrap: break-word;'>Undeterministic backward kernel</td><td style='text-align: center; word-wrap: break-word;'>Deterministic flag upset</td><td style='text-align: center; word-wrap: break-word;'>3 days</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 10</td><td style='text-align: center; word-wrap: break-word;'>Reduce-scatter mismatch by different nccl topology</td><td style='text-align: center; word-wrap: break-word;'>Topology-dependent FP associativity</td><td style='text-align: center; word-wrap: break-word;'>3 days</td><td style='text-align: center; word-wrap: break-word;'>10 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 12</td><td style='text-align: center; word-wrap: break-word;'>Shape mismatch on XPU pool A</td><td style='text-align: center; word-wrap: break-word;'>Boolean scatter SDC</td><td style='text-align: center; word-wrap: break-word;'>14 days</td><td style='text-align: center; word-wrap: break-word;'>30 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 14</td><td style='text-align: center; word-wrap: break-word;'>Routing drift in MoE</td><td style='text-align: center; word-wrap: break-word;'>Histogram bin mismatch</td><td style='text-align: center; word-wrap: break-word;'>4 hours</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 16</td><td style='text-align: center; word-wrap: break-word;'>Fused embedding backward drift</td><td style='text-align: center; word-wrap: break-word;'>Kernel race condition</td><td style='text-align: center; word-wrap: break-word;'>8 days</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 17</td><td style='text-align: center; word-wrap: break-word;'>Loss mismatch under activation offload</td><td style='text-align: center; word-wrap: break-word;'>CUDA stream misuse</td><td style='text-align: center; word-wrap: break-word;'>2 days</td><td style='text-align: center; word-wrap: break-word;'>20 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 18</td><td style='text-align: center; word-wrap: break-word;'>Backward attention drift</td><td style='text-align: center; word-wrap: break-word;'>Triton kernel missing barrier</td><td style='text-align: center; word-wrap: break-word;'>4 days</td><td style='text-align: center; word-wrap: break-word;'>10 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 19</td><td style='text-align: center; word-wrap: break-word;'>Incorrect QKV projections</td><td style='text-align: center; word-wrap: break-word;'>Implicit contiguity assumption</td><td style='text-align: center; word-wrap: break-word;'>5 days</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 20</td><td style='text-align: center; word-wrap: break-word;'>Divergence after resume</td><td style='text-align: center; word-wrap: break-word;'>Optimizer step var overwrite</td><td style='text-align: center; word-wrap: break-word;'>3 days</td><td style='text-align: center; word-wrap: break-word;'>5 min</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 2. Subset of evaluated production bugs (full set in Table 3). OPGUARD numbers are estimated debugging time provided by engineers.</div> </div>


as scheduling races or misconfigured parallelism. Most of the 30 min debugging time was therefore spent stress-testing the operator to confirm SDC and validating the propagation path.

False Positives. Across all 20 failures, OPGUARD surfaced no false positives after initial adaptation. When first applied to a new model or backend, engineers typically encounter 2–10 benign differences arising from predictable patterns: unused padded regions [2], pinned-memory copy_ operations that cannot be wrapped as normal kernels [72] (e.g., host-to-device copies from dataloader buffers), internal helper buffers, GPU-side performance counters, or scratch workspaces with undefined contents. None affects model outputs.

Distinguishing these from real corruptions is quick: engineers confirm an FP in 2-3 minutes using OPGUARD's visualizer. Each FP corresponds to a one-line filter rule; once added, the pattern never reappears for future runs on the same workflow. Because these rules accumulate over time, the FP rate quickly converges to zero.

Research Baselines. Besides the debugging tools engineers used in manual debugging, we evaluate four research solutions: DeepLocalize [89], DeepDiagnosis [88], DeepFD [9], and TTrace [34]. The first three systems are state-of-the-art for single-device architectural or hyperparameter bugs [32, 48], but they detect only 2 of 20 cases (Bug 3 and Bug 15). These are the only incidents whose root causes manifest as deterministic, single-layer faults in a standard computational graph (the failure model these tools are designed for).

TTrace is the closest prior system performing differential numerical comparison. It targets distributed training but relies on (1) a trusted single-device reference, (2) threshold-based numerical comparison, and (3) deterministic operator replays. Only 4 of our 20 cases have a native single-GPU path; for the others, we supply a multi-device reference via our deterministic replay to give TTrace the most faithful possible environment.

Under this adapted setup, TTrace successfully flags 11 cases. Its blame windows, however, remain coarse (on average 6.91 modules and 45.64 kernels), and it fails on all cases involving extremely small corruptions, nondeterministic kernels, or intermittent multi-stream races. These limitations stem from TTrace's perturbation-based calibration: numerical deviations smaller than the learned perturbation envelope are treated as benign, causing small drifts from bugs to be missed or attributed far downstream. In cases such as Bug 9 and Bug 16, only a few floating-point entries in a gradient-shared hard-core corrupted before being attenuated by reductions—well below TTrace's detection threshold. Moreover, TTrace's heavy tensor-dump instrumentation perturbs execution enough that some bug races become harder to reproduce.

### 6.3 Open-source Bug Diagnosis

We further evaluate OpGUARD on 10 real open-source issues drawn from Megatron-LM, DeepSpeed, GPT-Neox, and HuggingFace Transformers. [4, 21, 79, 90] These cases span kernel nondeterminism, stream-ordering races, MoE dispatcher inconsistencies, and cache-management faults, etc. For each issue, we build the comparison from the smallest reproducer available in the public report: the reference is either a self-replay, a known-good configuration, a single-GPU/TP-simulator run, a stable library version, or an equivalent API or framework path. Both executions use the same inputs, seeds, and checkpoint when applicable, and OpGUARD establishes alignment by retaining only model-level boundaries observed in both traces. OpGUARD successfully produces a precise first-difference operator for 8 of 10 cases, including four long-standing unresolved issues where prior discussions had converged on incorrect or incomplete explanations. The surfaced operators, as summarized in Table 4, directly identify the corrupted tensor or boundary and map cleanly to the underlying faulty kernel, cache rule, or collective implementation. The remaining cases, where OpGUARD does not yet apply cleanly, are discussed in §7.

### 6.4 Silent Data Corruption (SDC) Detection

OPGUARD initially targets software-level correctness faults. Once deployed at scale, we observed a useful side effect: the same tensor-consistency checks that localize software bugs also surface silent data corruptions in hardware. When a single device begins producing inconsistent tensors, OPGUARD flags

that divergence just like any other bug, and the first-difference report naturally attributes the fault to a specific computation or communication operator on that device. This operator-level attribution is valuable for subsequent vendor diagnostics, which typically only report that a card is “unhealthy” without identifying which workload or kernel exposes the fault.

We evaluate this emergent capability of OPGUARD in its online and offline SDC-detection modes. In online mode, it runs alongside long-running production jobs and isolates suspect machines as soon as inconsistencies are observed. In offline mode, it replays training traces and pinpoints the exact operation where divergence first occurs. Throughout our evaluation, we compare OPGUARD against the existing production baseline of vendor-provided device health checks (e.g., NVIDIA's EUD [53], AMD's ROCm Validation Suite (RVS) [1], and analogous pre-flight diagnostics on other accelerators). These checks are executed before a training job is officially launched, and a machine is removed from service only if one of these diagnostics reports an error. Machines that pass these vendor diagnostics are considered healthy and are eligible to run large-scale training workloads.

To date, OPGUARD has detected 21 distinct SDC machines that all successfully passed these pre-flight health checks. In other words, these 21 machines were invisible to the baseline but were flagged by OPGUARD during actual training. Each detection was subsequently validated through targeted stress testing and on-device EDC (error detection/correction) verification [100], and the confirmed faulty hardware was reported to engineers for further diagnosis and remediation.

### 6.5 Ablation Study

We evaluate how OPGUARD components affect localization. For each production case, we compare the full configuration's localization index  $ i_{full} $ with an ablated variant  $ i_{abl} $, reporting  $ \Delta $ops =  $ i_{abl} - i_{full} $. Thus  $ \Delta $ops = 0 means identical localization, while positive or negative values indicate later or earlier detections. Operators are globally ordered using machine and GPU timestamps.

We study five settings: (1) reducing instrumentation to 40 manual probes; (2–3) removing determinism controls and applying numerical tolerances of  $ 10^{-5} $ and  $ 10^{-3} $; (4) replacing the XOR signature with a scalar sum; and (5) using a synchronous tracer that inserts global device synchronizations.

Figure 6 summarizes the results. Each column shows the twenty bugs under a different ablation, with markers indicating  $ \Delta $ops clipped to  $ [-20, 20] $. The value above each column reports how many bugs remain perfectly localized ( $ \Delta $ops = 0).

We make three findings. First, reducing instrumentation severely degrades localization: only 2/20 bugs remain pinpointed, and many detections drift by tens of operators. Second, removing determinism controls substantially increases drift, especially at tolerance  $ 10^{-3} $, which yields only 7/20 exact localizations and several large outliers. Third, sum-based checking appears to work on easier cases but misses

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3dd3e245-9e87-4292-bf1d-5e7fab137f20/markdown_0/imgs/img_in_chart_box_632_144_1114_363.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2F92111cf94a30b32f719c661f8cb9e0cced45617693cfdaf815a9351e05ac733e" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Ablation setting</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6. Localization regression under ablations.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3dd3e245-9e87-4292-bf1d-5e7fab137f20/markdown_0/imgs/img_in_chart_box_634_429_1118_632.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2F345d60f5bd0ab9bc22a928bd38dbb35ef7cd513fa42a6126471f86d283afc290" alt="Image" width="39%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7. Alignment remains robust under real trace divergence.</div> </div>


subtle one-token or one-bit corruptions, leading to delayed detections; only 14/20 bugs remain precisely localized. The synchronous tracer preserves 16/20 cases but causes four bugs to become unreproducible due to perturbing concurrency.

### 6.6 Alignment Robustness to Trace Divergence

The mapper ( $ §4.5 $) targets aligning executions that are comparable but typically do not produce identical traces due to fused kernels, helper operations, or local schedules. We evaluate whether the mapper can tolerate these differences and still identify the expected first-difference operator.

We sample nine paired traces: three production replays and six open-source replays. The sample covers self-replay, configuration tweaks, library-version changes, and cross-stack comparisons. For each pair, we evaluate alignment only over the comparable prefix preceding the expected first difference. This excludes subsequent divergence caused by the bug itself.

We measure alignment difficulty in three ways: (1) trace-length ratio captures the difference in event counts between the two comparable prefixes; (2) unmatched-event fraction measures the fraction of boundary events that the mapper classifies as insertions or deletions; (3) mapper pressure, measured as maximum DP window, the largest region that the mapper must align after partitioning the traces with anchors. A large window indicates that anchors are sparse or ambiguous, forcing the mapper to solve a harder local alignment problem.

Figure 7 relates the unmatched-event fraction to the maximum DP window. Marker shape distinguishes production and open-source traces, color denotes the source of trace divergence, and marker size denotes matched-prefix length.

The mapper reaches the expected first-difference operator in all nine trace pairs. Figure 7 shows that real trace divergence

is present but remains alignable. The median trace-length ratio is  $ 1.005\times $, and the largest is  $ 1.048\times $. The median unmatched-event fraction is 0; seven of nine cases are below 2.4%. Bug 14 has the largest fraction, 7.43%, but the mapper still identifies the expected first difference.

Anchor construction keeps the alignment problem local. The median anchor density is 15.1% (minimum 9.5%), and the median maximum DP window is 96 events. Two open-source pairs require larger windows (390 and 484 events), but these remain small relative to traces containing thousands of events.

The traces show two trends. First, production traces require smaller DP windows than open-source traces (54–103 events versus wider outliers). This matches our experience: their custom kernels and fused model-level operators often serve as distinctive anchors, whereas open-source framework traces contain longer sequences of generic operations such as view, copy_, linear, and helper bookkeeping calls. Second, unmatched events tend to increase as the two executions' implementations differ more: self-replay has little, configuration and library changes add localized gaps, and the cross-stack case has the largest unmatched fraction.

### 6.7 Aligned Coverage

A runtime tracer is only useful if it sees the kernels where failures occur. If a CUDA kernel is missing from the trace, any bug inside that kernel may be incorrectly attributed to its neighbors, sending engineers to debug the wrong part of the program. We therefore evaluate aligned kernel coverage: the fraction of profiler-recorded CUDA kernels that OPGUARD associates with a model-level operator.

To measure this, we run each workload with OPGUARD under torch.profiler, which provides the full set of kernels launched during the step; OPGUARD's trace contains kernel slices grouped by high-level ops. Coverage is the fraction of baseline kernels that appear inside a OPGUARD operator boundary. We evaluate eight training pipelines spanning LLM pretraining (with and without torch.compile [5]), VLM pretraining [75], RL actor/critic/rollout training [36], and two open-source systems (Megatron [79] and VERL [78]). These capture both eager and graph-based execution modes.

Across all workloads (Figure 8), OPGUARD achieves at least 95% aligned kernel coverage, with many workloads reaching 98%–100%. The remaining small gaps mainly occur when a single Python source line launches multiple CUDA ops; OPGUARD attaches one probe per line, so only the first launch is tagged. These launches occur contiguously in practice and do not affect localization: the divergence boundary still lands on the correct kernel or its immediate consumer.

### 6.8 Practicality and Overhead

Figure 9 reports the runtime overhead of OPGUARD across pre-training and RL workloads from 8 to 512 XPUs. Online SDC detection adds effectively no cost ( $ \approx 1.00 \times -1.01 \times $); trusted mode incurs  $ \approx 1.25 \times -1.45 \times $ overhead; and full mode costs

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3dd3e245-9e87-4292-bf1d-5e7fab137f20/markdown_1/imgs/img_in_chart_box_682_142_1065_361.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2Ff1d761a048e8c4c88961334ca461b0edcadc6c7b825dc33408eea413b8dea3dd" alt="Image" width="31%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8. Aligned kernel coverage of OPGUARD across workloads.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3dd3e245-9e87-4292-bf1d-5e7fab137f20/markdown_1/imgs/img_in_chart_box_635_412_879_606.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2Fcb1583a671283aee2733468ea05c72842b22287e99b3158c0d59bfc23c27b4b8" alt="Image" width="19%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3dd3e245-9e87-4292-bf1d-5e7fab137f20/markdown_1/imgs/img_in_chart_box_879_414_1115_600.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A55Z%2F-1%2F%2Fc3f77d8eeed9bd122ddc5eb63661e28b51045deb169a2c2569a5f08ef6b53ad3" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9. Runtime overhead under different deployment modes.</div> </div>


 $ \approx 1.8\times-1.95\times $. RL workloads show slightly higher slowdowns because they contain more inference- and control-heavy paths where checker kernels amortize less, but overhead is essentially flat with scale. Figure 9(b) further shows that even OpGUARD's full mode is far cheaper than conventional debugging: a global-sync tracer slows training by  $ \approx 3.75\times $, and full tensor dumping would impose an infeasible  $ \sim 3000\times $ cost.

The overhead gap follows from the amount of instrumentation each mode enables. Online SDC detection checks sparse communication boundaries, so its added XOR kernels are tiny compared with the data already in flight. Trusted mode avoids many checker launches on high-confidence primitives such as GEMMs and basic elementwise ops, which would otherwise dominate runtime; this balance makes it our standard configuration for production debugging. Full mode pays more for exhaustive operator coverage and is mainly used for stubborn or deeply latent bugs.

## 7 Discussions

Engineers consistently emphasized that precise, operator-level evidence is what accelerates debugging. Ambiguous signals rarely justify deep investigation. OPGUARD's concrete divergence boundary provides such evidence. While fully automated debugging is ideal, engineers also noted that the first-diff localization is typically sufficient: once OPGUARD surfaces the earliest corrupted tensor or kernel, they can reason about the root cause using their own domain expertise.

OPGUARD relies on the two executions sharing a comparable model prefix: they must reach the same model-level boundaries with the same logical inputs, RNG choices, numerical policies, and distributed reduction rules. If a bug occurs before this prefix, or a version change intentionally changes one of these contracts, OPGUARD can only report the earliest

downstream operator both executions reach in a comparable way. In Bug 29, for example, an early preprocessing regression changed model inputs, so the first alignable model operator was already affected. Such cases arise mainly from implementation differences in high-level preprocessing rather than faults in the model or runtime layers OPGUARD targets.

Downscaled replay also changes the execution environment. Reducing a job from thousands of machines to hundreds may remove the faulty device that exposed an SDC, and smaller runs often create different memory pressure, allocator behavior, and scheduling. We observed this in one SDC incident: the failure appeared in a 1024-machine production run but did not reproduce in a 512-machine replay because the replay excluded the faulty machine. Thus, downscaled replay is best viewed as a debugging accelerator when the bug still reproduces, not a proof that a bug is absent. If the replay no longer reaches a comparable divergent execution, OpGUARD cannot localize or explain that particular fault.

## 8 Related Work

Bug Detection and Monitoring for ML Training. Empirical studies have shown the prevalence of bugs and reliability issues in ML training [26, 31, 37, 93, 94, 97], which motivate work to detect bugs. Differential-testing tools [41, 62, 64, 92] expose inconsistencies in models, libraries, and compilers. Specialized analyzers such as PyTea [33], RANUM [37], and CUDASanitizer [54] aim to catch shape, numerical, or concurrency defects. TrainCheck [35] learns invariants to monitor training and detect silent errors at runtime. These solutions focus on detection and not diagnosis.

Fault Localization in ML Programs. Other work aims to diagnose faults by identifying specific model components or code regions responsible for erroneous behavior. DeepLocalize [89] correlates runtime metrics with suspicious layers. DeepDiagnosis [88] infers fault types and localizes them to model components or configuration issues. DeepFD [9] learns classifiers over rich runtime features to predict fault types and link them to faulty source statements. UMLAUT [76], Theia [45], and NeuraLint [49] combine structural analyses with behavioral signals to detect architectural defects or hyperparameter issues, while neuron/operator ranking methods [25] inspect trained models for internal inconsistencies. These approaches operate primarily at the framework or Python-operator level and assume single-node training environments.

Equivalence Checking. TrainVerify [43] uses symbolic reasoning to verify a parallel execution plan is mathematically equivalent to its single-device logical definition. It targets statically eliminating parallelization related bugs, and does not concern implementation or runtime behavior. TTrace [34] records full intermediate tensors and compares them numerically against a trusted single-device reference implementation. Such recording incurs high overhead and the tolerances its comparisons rely on are brittle. OPGUARD targets debugging large-scale LLM training. It uses two production executions rather than requiring a single-device reference, which is often unavailable for large models. OPGUARD introduces bitwise alignment and controls nondeterminism, while designing techniques to make the alignment robust across production-grade optimizations such as fusion, asynchrony, and graph capture.

Comparative Debugging. OPGUARD builds on a long tradition of comparative debugging. Delta debugging [95] and related techniques isolate the root cause to a failure-inducing input or change, a cause-effect chain [96], a statistically suspicious predicate [38], or instruction sequence [99]. OPGUARD shares the same high-level principle. Its contribution is to make this strategy precise for LLM training, where executions are expensive, tensor states are enormous, benign nondeterminism is pervasive, and implementation traces differ significantly. It introduces bitwise alignment with stable model-level boundaries, exact tensor equality, and certified-prefix localization.

Deterministic Replay. Deterministic multithreading [6, 7, 14–16, 42, 46, 47] and replay [3, 23, 30, 58, 61, 85] make conventional software executions reproducible by controlling thread schedules, synchronization, system-call results, and external inputs. These systems inspired OpGUARD's use of controlled nondeterminism, but their goals differ. They seek to constrain whole executions by imposing strict scheduling discipline. In production LLM training, full-stack deterministic scheduling is rarely practical: it can impose high overhead and is fragile across heterogeneous hardware, libraries, drivers, compilers, etc. OpGUARD instead controls only the sources of variation that would make bitwise alignment ill-posed while leaving residual schedule-sensitive behavior visible as a bug signal.

## 9 Conclusion

Debugging correctness issues in LLM training is notoriously difficult. We propose bitwise alignment as a precise correctness oracle and debugging primitive for addressing this challenge. We realize the ideas in OPGUARD, which controls avoidable non-determinism, discovers semantic-stable boundaries, fingerprints them, and uses schedule-tolerant alignment with prefix certification to surface the divergence. OPGUARD has been deployed across production pre-training and post-training pipelines, and helped engineers debug various difficult failures, reducing debugging time from days to minutes.

## Acknowledgments

We thank our shepherd and anonymous reviewers for feedback that improved the paper, and Chandler Nie, Zuquan Song, Dongyu Xu, and Weiqi Feng for valuable contributions and feedback. This work was supported in part by NSF grants CNS-2317698, CNS-2317751, and CCF-2318937.

## References

[1] Advanced Micro Devices, Inc. 2025. ROCm Validation Suite (RVS) Documentation. Advanced Micro Devices, Inc. https://rocm.docs.

amd.com/projects/ROCmValidationSuite/en/latest/ RVS 1.3.0 Documentation, accessed June 6, 2026.

[2] Osayamen Jonathan Aimuyo, Byungsoo Oh, and Rachee Singh. 2025. FlashMoE: Fast Distributed MoE in a Single Kernel. arXiv:2506.04667 [cs.DC] https://arxiv.org/abs/2506.04667 See Section 3.2.1 "In-place Padding for Payload Efficiency"; accessed June 6, 2026.

[3] Gautam Altekar and Ion Stoica. 2009. ODR: Output-Deterministic Replay for Multicore Debugging. In Proceedings of the ACM SIGOPS 22nd Symposium on Operating Systems Principles (Big Sky, Montana, USA) (SOSP '09). Association for Computing Machinery, New York, NY, USA, 193–206. https://doi.org/10.1145/1629575.1629594

[4] Alex Andonian, Quentin Anthony, Stella Biderman, Sid Black, Preetham Gali, Leo Gao, Eric Hallahan, Josh Levy-Kramer, Connor Leahy, Lucas Nestler, Kip Parker, Michael Pieler, Jason Phang, Shivanshu Purohit, Hailey Schoelkopf, Dashiell Stander, Tri Songz, Curt Tigges, Benjamin Thérien, Phil Wang, and Samuel Weinbach. 2023. GPT-NeoX: Large Scale Autoregressive Language Modeling in PyTorch. EleutherAI. https://doi.org/10.5281/zenodo.5879544

[5] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, Geeta Chauhan, Anjali Chourdia, Will Constable, Alban Desmaison, Zachary DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalambarkar, Laurent Kirsch, Michael Lazos, Mario Lezzano, Yanbo Liang, Jason Liang, Yinghai Lu, C. K. Luk, Bert Maher, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark Saroufim, Marcos Yukio Siraichi, Helen Suk, Shunting Zhang, Michael Suo, Phil Tillet, Xu Zhao, Eikan Wang, Keren Zhou, Richard Zou, Xiaodong Wang, Ajit Mathews, William Wen, Gregory Chanan, Peng Wu, and Soumith Chintala. 2024. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (La Jolla, CA, USA) (ASPLOS '24). Association for Computing Machinery, New York, NY, USA, 929–947. https://doi.org/10.1145/3620665.3640366

[6] Amittai Aviram, Shu-Chun Weng, Sen Hu, and Bryan Ford. 2010. Efficient system-enforced deterministic parallelism. In Proceedings of the 9th USENIX Conference on Operating Systems Design and Implementation (Vancouver, BC, Canada) (OSDI '10). USENIX Association, USA, 193–206. https://www.usenix.org/conference/osdi10/efficient-system-enforced-deterministic-parallelism

[7] Tom Bergan, Owen Anderson, Joseph Devietti, Luis Ceze, and Dan Grossman. 2010. CoreDet: a compiler and runtime system for deterministic multithreaded execution. In Proceedings of the Fifteenth International Conference on Architectural Support for Programming Languages and Operating Systems (Pittsburgh, Pennsylvania, USA) (ASPLOS XV). Association for Computing Machinery, New York, NY, USA, 53–64. https://doi.org/10.1145/1736020.1736029

[8] Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. 2012. GPUVerify: a verifier for GPU kernels. In Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications (Tucson, Arizona, USA) (OOPSLA '12). Association for Computing Machinery, New York, NY, USA, 113–132. https://doi.org/10.1145/2384616.2384625

[9] Jialun Cao, Meiziniu Li, Xiao Chen, Ming Wen, Yongqiang Tian, Bo Wu, and Shing-Chi Cheung. 2022. DeepFD: automated fault diagnosis and localization for deep learning programs. In Proceedings of the 44th International Conference on Software Engineering (Pittsburgh, Pennsylvania) (ICSE '22). Association for Computing Machinery, New York, NY, USA, 573–585. https://doi.org/10.1145/3510003.3510099

[10] Adam Casson. 2023. Transformer FLOPs — Adam Casson's Blog. (2023). https://adamcasson.com/posts/transformer-flops online; accessed June 6, 2026.

[11] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. 2016. Training Deep Nets with Sublinear Memory Cost. arXiv:1604.06174 [cs.LG] https://arxiv.org/abs/1604.06174

[12] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, et al. 2023. PaLM: Scaling Language Modeling with Pathways. Journal of Machine Learning Research 24, 240 (2023), 1–113. https://www.jmlr.org/papers/v24/22-1144.html See §5 on “Bitwise determinism” for engineering practices at 8B, 62B, and 540B scales.

[13] James C. Corbett, Jeffrey Dean, Michael Epstein, Andrew Fikes, Christopher Frost, J. J. Furman, Sanjay Ghemawat, Andrey Gubarev, Christopher Heiser, Peter Hochschild, Wilson Hsieh, Sebastian Kanthak, Eugene Kogan, Hongyi Li, Alexander Lloyd, Sergey Melnik, David Mwaura, David Nagle, Sean Quinlan, Rajesh Rao, Lindsay Rolig, Yasushi Saito, Michal Szymaniak, Christopher Taylor, Ruth Wang, and Dale Woodford. 2013. Spanner: Google's Globally Distributed Database. ACM Trans. Comput. Syst. 31, 3, Article 8 (Aug. 2013), 22 pages. https://doi.org/10.1145/2491245

[14] Heming Cui, Jiri Simsa, Yi-Hong Lin, Hao Li, Ben Blum, Xinan Xu, Junfeng Yang, Garth A. Gibson, and Randal E. Bryant. 2013. Parrot: A Practical Runtime for Deterministic, Stable, and Reliable Threads. In Proceedings of the Twenty-Fourth ACM Symposium on Operating Systems Principles (Farminton, Pennsylvania) (SOSP '13). Association for Computing Machinery, New York, NY, USA, 388–405. https://doi.org/10.1145/2517349.2522735

[15] Heming Cui, Jingyue Wu, John Gallagher, Huayang Guo, and Junfeng Yang. 2011. Efficient deterministic multithreading through schedule relaxation. In Proceedings of the Twenty-Third ACM Symposium on Operating Systems Principles (Cascais, Portugal) (SOSP '11). Association for Computing Machinery, New York, NY, USA, 337–351. https://doi.org/10.1145/2043556.2043588

[16] Heming Cui, Jingyue Wu, Chia-Che Tsai, and Junfeng Yang. 2010. Stable deterministic multithreading through schedule memoization. In Proceedings of the 9th USENIX Conference on Operating Systems Design and Implementation (Vancouver, BC, Canada) (OSDI '10). USENIX Association, USA, 207–221. https://www.usenix.org/conference/osdi10/stable-deterministic-multithreading-through-schedule-memoization

[17] Daniel and Michael Han. 2024. Fixing All Gemma Bugs. https://unsloth.ai/blog/gemma-bugs Accessed: June 6, 2026.

[18] Dao-AILab. 2025. FlashAttention. https://github.com/Dao-AILab/flash-attention See README §2.4 "ALiBi attention with linear bias—deterministic backward pass"; accessed June 6, 2026.

[19] DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, et al. 2025. DeepSeek-V3 Technical Report. arXiv:2412.19437 [cs.CL] https://arxiv.org/abs/2412.19437

[20] DeepSpeed Team. 2025. Megatron-DeepSpeed: Reproducibility. https://github.com/deepspeedai/Megatron-DeepSpeed/blob/3e1da1fbb226fd4d19aad33afcb33c2f6ed0eb26/README.md#reproducibility Commit 3e1da1f.

[21] deepspeedai.2020–2025. DeepSpeed: Deep Learning Optimization Library. https://github.com/deepspeedai/DeepSpeed GitHub repository, accessed December 11, 2025.

[22] Harish D. Dixit. 2022. Detecting silent errors in the wild: Combining two novel approaches to quickly detect silent data corruptions at scale. https://engineering.fb.com/2022/03/17/productionengineering/silent-errors/ Accessed June 6, 2026.

[23] George W. Dunlap, Samuel T. King, Sukru Cinar, Murtaza A. Basrai, and Peter M. Chen. 2002. ReVirt: Enabling Intrusion Analysis Through Virtual-Machine Logging and Replay. In Proceedings of the Fifth Symposium on Operating Systems Design and Implementation (OSDI '02). Boston, MA, 14 pages. https://www.usenix.org/conference/osdi-02/revirt-enabling-intrusion-analysis-through-virtual-machine-logging-and-replay

[24] edubart. 2025. machine-kernels-llama2.c. https://github.com/edubart/machine-kernels-llama2.c GitHub repository; minimalLLaMA2 kernels with deterministic variants; accessed June 6, 2026.

[25] Hasan Ferit Eniser, Simos Gerasimou, and Alper Sen. 2019. DeepFault: Fault Localization for Deep Neural Networks. In Fundamental Approaches to Software Engineering, Reiner Hähnle and Wilvan der Aalst (Eds.). Springer International Publishing, Cham, 171–191. https://link.springer.com/chapter/10.1007/978-3-030-16722-6_10

[26] Yanjie Gao, Yichen He, Xinze Li, Bo Zhao, Haoxiang Lin, Yoyo Liang, Jing Zhong, Hongyu Zhang, Jingzhou Wang, Yonghua Zeng, Keli Gui, Jie Tong, and Mao Yang. 2024. An Empirical Study on Low GPU Utilization of Deep Learning Jobs. In Proceedings of the IEEE/ACM 46th International Conference on Software Engineering (Lisbon, Portugal) (ICSE '24). Association for Computing Machinery, New York, NY, USA, Article 96, 13 pages. https://doi.org/10.1145/3597503.3639232

[27] Yanjie Gao, Ruiming Lu, Haoxiang Lin, and Yueguo Chen. 2025. An Empirical Study of Issues in Large Language Model Training Systems. In FSE 2025. ACM. https://dl.acm.org/doi/10.1145/3696630.3728538 The ACM International Conference on the Foundations of Software Engineering, Industry Track.

[28] gotthra. 2025. Meta PyTorch Team 2025 H2 Roadmaps. https://dev-discuss.pytorch.org/t/meta-pytorch-team-2025-h2-roadmaps/3184 Accessed: June 6, 2026.

[29] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. 2024. The Llama 3 Herd of Models. arXiv:2407.21783 [cs.AI] https://arxiv.org/abs/2407.21783

[30] Zhenyu Guo, Xi Wang, Jian Tang, Xuezheng Liu, Zhilei Xu, Ming Wu, M. Frans Kaashoek, and Zheng Zhang. 2008. R2: An Application-Level Kernel for Record and Replay. In Proceedings of the 8th USENIX Conference on Operating Systems Design and Implementation (San Diego, California) (OSDI '08). USENIX Association, USA, 193–208. https://www.usenix.org/conference/osdi-08/r2-application-level-kernel-record-and-replay

[31] Qinghao Hu, Zhisheng Ye, Zerui Wang, Guoteng Wang, Meng Zhang, Qiaoling Chen, Peng Sun, Dahua Lin, Xiaolin Wang, Yingwei Luo, Yonggang Wen, and Tianwei Zhang. 2024. Characterization of large language model development in the datacenter. In Proceedings of the 21st USENIX Symposium on Networked Systems Design and Implementation (Santa Clara, CA, USA) (NSDI'24). USENIX Association, USA, Article 39, 21 pages. https://www.usenix.org/conference/nsdi24/presentation/hu

[32] Nargiz Humbatova, Jinhan Kim, Gunel Jahangirova, Shin Yoo, and Paolo Tonella. 2025. An empirical study of fault localisation techniques for deep neural networks. Empirical Software Engineering 30 (062025). https://doi.org/10.1007/s10664-025-10657-7

[33] Ho Young Jhoo, Sehoon Kim, Woosung Song, Kyuyeon Park, DongKwon Lee, and Kwangkeun Yi. 2021. A Static Analyzer for Detecting Tensor Shape Errors in Deep Neural Network Training Code. arXiv:2112.09037 [cs.LG] https://arxiv.org/abs/2112.09037

[34] Haitian Jiang, Shaowei Zhu, Zhen Zhang, Zhenyu Song, Xinwei Fu, Zhen Jia, Yida Wang, and Jinyang Li. 2025. TTrace: Lightweight Error Checking and Diagnosis for Distributed Training. arXiv:2506.09280 [cs.DC] https://arxiv.org/abs/2506.09280

[35] Yuxuan Jiang, Ziming Zhou, Boyu Xu, Beijie Liu, Runhui Xu, and Peng Huang. 2025. Training with confidence: catching silent errors in deep learning training with automated proactive checks. In Proceedings of the 19th USENIX Symposium on Operating Systems Design and Implementation (Boston, MA, USA) (OSDI '25). USENIX Association, USA, Article 18, 313-329 pages. https://www.usenix.org/conference/osdi25/presentation/jiang

[36] Vijay R. Konda and John N. Tsitsiklis. 1999. Actor-critic algorithms. Advances in Neural Information Processing Systems 12 (1999), 1008–1014. https://proceedings.neurips.cc/paper_files/paper/1999/file/

6449f44a102fde848669bdd9eb6b76fa-Paper.pdf

[37] Linyi Li, Yuhao Zhang, Luyao Ren, Yingfei Xiong, and Tao Xie. 2023. Reliability Assurance for Deep Neural Network Architectures against Numerical Defects. In Proceedings of the 45th International Conference on Software Engineering (Melbourne, Victoria, Australia) (ICSE '23). IEEE Press, 1827–1839. https://doi.org/10.1109/ICSE48619.2023.00156

[38] Ben Liblit, Mayur Naik, Alice X. Zheng, Alex Aiken, and Michael I. Jordan. 2005. Scalable Statistical Bug Isolation. In Proceedings of the 2005 ACM SIGPLAN Conference on Programming Language Design and Implementation (Chicago, IL, USA) (PLDI '05). Association for Computing Machinery, New York, NY, USA, 15–26. https://doi.org/10.1145/1065010.1065014

[39] William Lin. 2019. GPU Burn: A Multi-GPU CUDA Stress Test Tool. https://github.com/wilicc/gpu-burn GitHub repository, Accessed: June 6, 2026.

[40] Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Yu Shen. 2025. When Speed Kills Stability: Demystifying RL Collapse from the Training–Inference Mismatch. https://yingru.notion.site/RL-Collapse-271211a558b7808d8b12d403fd15edda. Accessed June 6, 2026.

[41] Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. 2023. NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (Vancouver, BC, Canada) (ASPLOS 2023). Association for Computing Machinery, New York, NY, USA, 530–543. https://doi.org/10.1145/3575693.3575707

[42] Tongping Liu, Charlie Curtsinger, and Emery D. Berger. 2011. Dthreads: Efficient Deterministic Multithreading. In Proceedings of the 23rd ACM Symposium on Operating Systems Principles (Cascais, Portugal) (SOSP '11). Association for Computing Machinery, New York, NY, USA, 327–336. https://doi.org/10.1145/2043556.2043587

[43] Yunchi Lu, Youshan Miao, Cheng Tan, Peng Huang, Yi Zhu, Xian Zhang, and Fan Yang. 2025. TrainVerify: Equivalence-Based Verification for Distributed LLM Training. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles (Lotte Hotel World, Seoul, Republic of Korea) (SOSP '25). Association for Computing Machinery, New York, NY, USA, 237–253. https://doi.org/10.1145/3731569.3764850

[44] Jeffrey Jian Ma, Hengzhi Pei, Leonard Lausen, and George Karypis. 2025. Understanding Silent Data Corruption in LLM Training. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (Vienna, Austria) (ACL '25). Association for Computational Linguistics, 20372–20394. https://doi.org/10.18653/v1/2025.acl-long.996

[45] Ruchira Manke, Mohammad Wardat, Foutse Khomh, and Hridesh Rajan. 2025. Leveraging Data Characteristics for Bug Localization in Deep Learning Programs. ACM Trans. Softw. Eng. Methodol. 34, 6, Article 157 (July 2025), 29 pages. https://doi.org/10.1145/3708473

[46] Timothy Merrifield, Sepideh Roghanchi, Joseph Devietti, and Jakob Eriksson. 2019. Lazy Determinism for Faster Deterministic Multithreading. In Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems (Providence, RI, USA) (ASPLOS '19). Association for Computing Machinery, New York, NY, USA, 879–891. https://doi.org/10.1145/3297858.3304047

[47] Omar S. Navarro Leija, Kelly Shiptoski, Ryan G. Scott, Baojun Wang, Nicholas Renner, Ryan R. Newton, and Joseph Devietti. 2020. Reproducible Containers. In Proceedings of the Twenty-Fifth International Conference on Architectural Support for Programming Languages and Operating Systems (Lausanne, Switzerland) (ASPLOS '20). Association for Computing Machinery, New York, NY, USA, 167–182.

https://doi.org/10.1145/3373376.3378519

[48] Thanh-Dat Nguyen, Haoye Tian, Bach Le, Patanamon Thongtanunam, and Shane McIntosh. 2025. A Systematic Survey on Debugging Techniques for Machine Learning Systems. arXiv:2503.03158 [cs.SE] https://arxiv.org/abs/2503.03158

[49] Amin Nikanjam, Houssem Ben Braiek, Mohammad Mehdi Morovati, and Foutse Khomh. 2021. Automatic Fault Detection for Deep Learning Programs Using Graph Transformations. ACM Trans. Softw. Eng. Methodol. 31, 1, Article 14 (Sept. 2021), 27 pages. https://doi.org/10.1145/3470006

[50] NVIDIA 2024. NVIDIA cuDNN Documentation. NVIDIA. https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-892/api/index.html#cudnnDeterminism_t See Section 3.1.2.7 "cudnnDeterminism_t"; accessed June 6, 2026.

[51] NVIDIA 2025. cuBLAS Documentation: Results Reproducibility. NVIDIA. https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility See Section 2.1.4 "Results Reproducibility" for toolkit, architecture, SM-count, and multi-stream workspace constraints; accessed June 6, 2026.

[52] NVIDIA Corporation 2023. CUDA C Programming Guide. NVIDIA Corporation. https://docs.nvidia.com/cuda/cuda-c-programming-guide/ Describes CUDA streams, kernel scheduling, and asynchronous execution.

[53] NVIDIA Corporation 2023. DCGM Diagnostics: End User Diagnostics (EUD). NVIDIA Corporation. https://docs.nvidia.com/datacenter/dcgm/3.1/user-guide/dcgm-diagnostics.html#end-user-diagnostics-eud NVIDIA DCGM Documentation, version 3.1, accessed June 6, 2026.

[54] NVIDIA Corporation 2025. Compute Sanitizer Documentation. NVIDIA Corporation. https://docs.nvidia.com/compute-sanitizer/index.html Accessed June 6, 2026.

[55] NVIDIA Corporation 2025. CUDA Profiling Tools Interface (CUPTI). NVIDIA Corporation. https://developer.nvidia.com/cupti Accessed: June 6, 2026.

[56] NVIDIA Corporation 2025. NCCL_ALGO — NCCL Algorithm Environment Variables. NVIDIA Corporation. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-algo Accessed June 6, 2026.

[57] NVIDIA Corporation 2025. NVIDIA DCGM Diagnostics: GPU Memory Plugin — NVIDIA DCGM Documentation. NVIDIA Corporation. https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html

[58] Robert O'Callahan, Chris Jones, Nathan Froyd, Kyle Huey, Albert Noll, and Nimrod Partush. 2017. Engineering Record and Replay for Deployability. In Proceedings of the 2017 USENIX Conference on Usenix Annual Technical Conference (Santa Clara, CA, USA) (USENIX ATC '17). USENIX Association, USA, 377–389. https://www.usenix.org/conference/atc17/technical-sessions/presentation/ocallahan

[59] Jia Pan, Haoze Wu, Tanakorn Leesatapornwongsa, Suman Nath, and Peng Huang. 2024. Efficient Reproduction of Fault-Induced Failures in Distributed Systems with Feedback-Driven Fault Injection. In Proceedings of the 30th Symposium on Operating Systems Principles (Austin, TX, USA) (SOSP '24). Association for Computing Machinery, New York, NY, USA, 18 pages. https://doi.org/10.1145/3694715.3695979

[60] Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. 2002. BLEU: a method for automatic evaluation of machine translation. In Proceedings of the 40th Annual Meeting on Association for Computational Linguistics (Philadelphia, Pennsylvania) (ACL'02). Association for Computational Linguistics, USA, 311–318. https://doi.org/10.3115/1073083.1073135

[61] Soyeon Park, Yuanyuan Zhou, Weiwei Xiong, Zuoning Yin, Rini Kaushik, Kyu H. Lee, and Shan Lu. 2009. PRES: Probabilistic Replay with Execution Sketching on Multiprocessors. In Proceedings of the

ACM SIGOPS 22nd Symposium on Operating Systems Principles (Big Sky, Montana, USA) (SOSP '09). Association for Computing Machinery, New York, NY, USA, 177–192. https://doi.org/10.1145/1629575.1629593

[62] Kexin Pei, Yinzhi Cao, Junfeng Yang, and Suman Jana. 2019. DeepX-plore: automated whitebox testing of deep learning systems. Commun. ACM 62, 11 (Oct. 2019), 137–145. https://doi.org/10.1145/3361566

[63] Perfetto Project. 2025. Perfetto: System profiling, app tracing and trace analysis. https://perfetto.dev/ Accessed June 6, 2026.

[64] Hung Viet Pham, Thibaud Lutellier, Weizhen Qi, and Lin Tan. 2019. CRADLE: Cross-backend validation to Detect and Localize bugs in Deep learning libraries. In Proceedings of the 41st International Conference on Software Engineering (Montreal, Quebec, Canada) (ICSE '19). IEEE Press, 1027–1038. https://doi.org/10.1109/ICSE.2019.00107

[65] PyTorch Core Team 2025. Distributed Communication Package — torch.distributed. PyTorch Core Team. https://docs.pytorch.org/docs/stable/distributed.html See notes on “globally consistent execution order of collectives across ranks”; accessed June 6, 2026.

[66] PyTorch Core Team 2025. Distributed Communication Package — torch.distributed. PyTorch Core Team. https://docs.pytorch.org/docs/stable/distributed.html#synchronous-and-asynchronous-collective-operations Accessed June 6, 2026

[67] PyTorch Core Team 2025. Reproducibility — PyTorch: Controlling Sources of Randomness. PyTorch Core Team. https://docs.pytorch.org/docs/2.8/notes/randomness.html#controlling-sources-of-randomness Accessed June 6, 2026.

[68] PyTorch Core Team 2025. torch.allclose — PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/generated/torch.allclose.html Accessed June 6, 2026.

[69] PyTorch Core Team 2025. torch.autograd.set_detect_anomaly — PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/autograd.html#torch.autograd.set_detect_anomaly

[70] PyTorch Core Team 2025. torch.backends.cuda.matmul.allow_tf32 — PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/backends.html#torch.backends.cuda.matmul.allow_tf32 Accessed June 6, 2026.

[71] PyTorch Core Team 2025. torch.get_rng_state — PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/generated/torch.get_rng_state.html Accessed June 6, 2026.

[72] PyTorch Core Team 2025. torch.Tensor.copy_— PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/generated/torch.Tensor.copy_.html Accessed June 6, 2026.

[73] PyTorch Core Team 2025. torch.use_deterministic_algorithms — PyTorch Documentation. PyTorch Core Team. https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html Accessed June 6, 2026.

[74] PyTorch developers. 2018. More efficient kernels that avoid deprecated shuffles in Embedding and LookupTable. https://github.com/pytorch/pytorch/commit/db14f3f33c8ddc9c910ca2188f8787dd81b97b52_File_aten/src/ATen/native/cuda/Embedding.cu, lines 74–79.

[75] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. 2021. Learning Transferable Visual Models From Natural Language Supervision. In Proceedings of the 38th International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 139), Marina Meila and Tong Zhang (Eds.). PMLR, 8748–8763. https://proceedings.mlr.press/v139/radford21a.html

[76] Eldon Schoop, Forrest Huang, and Bjoern Hartmann. 2021. UMLAUT: Debugging Deep Learning Programs using Program Structure and Model Behavior. In Proceedings of the 2021 CHI Conference on Human Factors in Computing Systems (Yokohama, Japan) (CHI '21). Association for Computing Machinery, New York, NY, USA, Article 1111111111.

310, 16 pages. https://doi.org/10.1145/3411764.3445538

[77] Shreya Shankar, Labib Fawaz, Karl Gyllstrom, and Aditya G. Parameswaran. 2023. Moving Fast With Broken Data. arXiv:2303.06094 [cs.DB] https://arxiv.org/abs/2303.06094

[78] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. 2025. HybridFlow: A Flexible and Efficient RLHF Framework. In Proceedings of the Twentieth European Conference on Computer Systems (Rotterdam, Netherlands) (EuroSys '25). Association for Computing Machinery, New York, NY, USA, 1279–1297. https://doi.org/10.1145/3689031.3696075

[79] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2020. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. arXiv:1909.08053 [cs.CL] https://arxiv.org/abs/1909.08053

[80] Sho Takase, Shun Kiyono, Sosuke Kobayashi, and Jun Suzuki. 2025. Spike No More: Stabilizing the Pre-training of Large Language Models. In Second Conference on Language Modeling (COLM '25). https://openreview.net/forum?id=52YBEzcl0l

[81] Mohamed Tarek Ibn Ziad, Sana Damani, Aamer Jaleel, Stephen W. Keckler, and Mark Stephenson. 2023. cuCatch: A Debugging Tool for Efficiently Catching Memory Safety Violations in CUDA Applications. Proc. ACM Program. Lang. 7, PLDI, Article 111 (June 2023), 24 pages. https://doi.org/10.1145/3591225

[82] TensorFlow 2025. tf.config.experimental.enable_op_determinism — TensorFlow Documentation. TensorFlow. https://www.tensorflow.org/api_docs/python/tf/config/ experimental/enable_op_determinism Accessed June 6, 2026.

[83] TensorFlow Datasets Team 2021. TFDS and Determinism. TensorFlow Datasets Team. https://www.tensorflow.org/datasets/determinism Accessed June 6, 2026.

[84] TensorFlow Team 2025. TensorFlow Debugger v2 — TensorFlow Documentation. TensorFlow Team. https://www.tensorflow.org/tensorflow/debugger_v2

[85] Kaushik Veeraraghavan, Dongyoon Lee, Benjamin Wester, Jessica Ouyang, Peter M. Chen, Jason Flinn, and Satish Narayanasamy. 2011. DoublePlay: Parallelizing Sequential Logging and Replay. In Proceedings of the Sixteenth International Conference on Architectural Support for Programming Languages and Operating Systems (Newport Beach, California, USA) (ASPLOS XVI). Association for Computing Machinery, New York, NY, USA, 15–26. https://doi.org/10.1145/1950365.1950370

[86] VI-HPS. 2024. MUST: MPI Usage Error Detection Tool. https://www.vi-hps.org/tools/must.html

[87] Borui Wan, Gaohong Liu, Zuquan Song, Jun Wang, Yun Zhang, Guangming Sheng, Shuguang Wang, Houmin Wei, Chenyuan Wang, Weiqiang Lou, Xi Yang, Mofan Zhang, Kaihua Jiang, Cheng Ren, Xiaoyun Zhi, Menghan Yu, Zhe Nan, Zhuolin Zheng, Baoquan Zhong, Qinlong Wang, Huan Yu, Jinxin Chi, Wang Zhang, Yuhan Li, Zixian Du, Sida Zhao, Yongqiang Zhang, Jingzhe Tang, Zherui Liu, Chuan Wu, Yanghua Peng, Haibin Lin, Wencong Xiao, Xin Liu, and Liang Xiang. 2025. Robust LLM Training Infrastructure at ByteDance. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles (Lotte Hotel World, Seoul, Republic of Korea) (SOSP '25). Association for Computing Machinery, New York, NY, USA, 186–203. https://doi.org/10.1145/3731569.3764838

[88] Mohammad Wardat, Breno Dantas Cruz, Wei Le, and Hridesh Rajan. 2022. DeepDiagnosis: automatically diagnosing faults and recommending actionable fixes in deep learning programs. In Proceedings of the 44th International Conference on Software Engineering (Pittsburgh, Pennsylvania) (ICSE '22). Association for Computing Machinery, New York, NY, USA, 561–572. https://doi.org/10.1145/3510003.3510071

[89] Mohammad Wardat, Wei Le, and Hridesh Rajan. 2021. DeepLocalize: Fault Localization for Deep Neural Networks. In Proceedings of the

43rd International Conference on Software Engineering (Madrid, Spain) (ICSE '21). IEEE Press, 251–262. https://doi.org/10.1109/ICSE43902.2021.00034

[90] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander M. Rush. 2020. Transformers: State-of-the-Art Natural Language Processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations. Association for Computational Linguistics, 38–45. https://www.aclweb.org/anthology/2020.emnlp-demos.6

[91] Mengdi Wu, Xinhao Cheng, Shengyu Liu, Chunan Shi, Jianan Ji, Man Kit Ao, Praveen Velliengiri, Xupeng Miao, Oded Padon, and Zhihao Jia. 2025. Mirage: a multi-level superoptimizer for tensor programs. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation (Boston, MA, USA) (OSDI '25). USENIX Association, USA, Article 13, 18 pages. https://dl.acm.org/doi/10.5555/3767901.3767914

[92] Chenyuan Yang, Yinlin Deng, Jiayi Yao, Yuxing Tu, Hanchi Li, and Lingming Zhang. 2023. Fuzzing Automatic Differentiation in DeepLearning Libraries. In Proceedings of the 45th International Conference on Software Engineering (Melbourne, Victoria, Australia) (ICSE'23). IEEE Press, 1174–1186. https://doi.org/10.1109/ICSE48619.2023.00105

[93] Yilin Yang, Tianxing He, Zhilong Xia, and Yang Feng. 2022. A comprehensive empirical study on bug characteristics of deep learning frameworks. Information and Software Technology 151 (2022), 107004. https://doi.org/10.1016/j.infsof.2022.107004

[94] Xiao Yu, Haoxuan Chen, Feifei Niu, Xing Hu, Jacky Wai Keung, and Xin Xia. 2025. Towards Understanding Bugs in Distributed Training and Inference Frameworks for Large Language Models. arXiv:2506.10426 [cs.SE] https://arxiv.org/abs/2506.10426

[95] Andreas Zeller. 1999. Yesterday, My Program Worked. Today, It Does Not. Why?. In Proceedings of the 7th European Software Engineering Conference Held Jointly with the 7th ACM SIGSOFT International Symposium on Foundations of Software Engineering (Toulouse, France) (ESEC/FSE-7). Springer-Verlag, Berlin, Heidelberg, 253–267. https://dl.acm.org/doi/10.1145/318774.318946

[96] Andreas Zeller. 2002. Isolating Cause-Effect Chains from Computer Programs. In Proceedings of the 10th ACM SIGSOFT Symposium on Foundations of Software Engineering (Charleston, South Carolina, USA) (SIGSOFT '02/FSE-10). Association for Computing Machinery, New York, NY, USA, 1–10. https://doi.org/10.1145/587051.587053

[97] Ru Zhang, Wencong Xiao, Hongyu Zhang, Yu Liu, Haoxiang Lin, and Mao Yang. 2020. An empirical study on program failures of deep learning jobs. In Proceedings of the 42nd International Conference on Software Engineering (Seoul, South Korea) (ICSE '20). Association for Computing Machinery, New York, NY, USA, 1159–1170. https://doi.org/10.1145/3377811.3380362

[98] Yongle Zhang, Serguei Makarov, Xiang Ren, David Lion, and Ding Yuan. 2017. Pensieve: Non-Intrusive Failure Reproduction for Distributed Systems using the Event Chaining Approach. In Proceedings of the 26th Symposium on Operating Systems Principles (Shanghai, China) (SOSP '17). Association for Computing Machinery, New York, NY, USA, 19–33. https://doi.org/10.1145/3132747.3132768

[99] Yongle Zhang, Kirk Rodrigues, Yu Luo, Michael Stumm, and Ding Yuan. 2019. The Inflection Point Hypothesis: A Principled Debugging Approach for Locating the Root Cause of a Failure. In Proceedings of the 27th ACM Symposium on Operating Systems Principles (Huntsville, Ontario, Canada) (SOSP '19). Association for Computing Machinery, New York, NY, USA, 131–146. https://doi.org/10.1145/3341301.3359650

[100] Wenxin Zheng, Wenxiao Wang, Yun Zhang, Mingcong Han, Bin Xu, Jinyu Gu, Xingda Wei, Haibo Chen, Zuquan Song, Gaohong Liu,

Yucheng Nie, Zhe Nan, Zhuolin Zheng, Huan Yu, Shuguang Wang, Ziming Zhou, Hang Zhu, Wencong Xiao, and Xin Liu. 2026. SDCs in the Wild: Characterizing and Diagnosing SDC-defective GPUs in Production LLM Training. In 20th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2026, Seattle, WA, USA, July 13–15, 2026. USENIX Association. https://www.usenix.org/conference/osdi26/presentation/zheng

### A Implementation Details

### A.1 Preflight Operator Capturing

This appendix describes the mechanisms used by OPGUARD to capture both semantic operator intent and concrete device execution.

Python-Level Monkeypatching. At the semantic layer, OP-GUARD instruments high-level tensor operations by wrapping relevant Python callsites through dynamic monkeypatching. This unified mechanism subsumes multiple pathways, including __torch_dispatch__ and Triton's JITFunction.run, ensuring that all user-visible tensor operators—including custom Triton kernels—are intercepted before reaching the runtime.

Each intercepted call records the operator name, tensor metadata, argument summaries, and the Python callstack. This provides lightweight, framework-agnostic attribution to user code while introducing negligible overhead.

CUPTI: Comprehensive Device-Level Visibility. CUPTI (CUDA Profiling Tools Interface) supplies a stream of GPU activity records, including kernel launches, memory transfers, and synchronization events. These callbacks reveal exactly which kernels execute on the device, independent of Python semantics, fusion decisions, or scheduling.

However, CUPTI callbacks run asynchronously inside CUDA driver threads, which makes Python callstack collection unreliable—the interpreter may have already advanced beyond the callsite that triggered the kernel. Moreover, CUPTI callbacks can occasionally interact poorly with internal driver threads, creating rare reentrancy or deadlock hazards.

Despite these limitations, CUPTI is the default backend in OPGUARD because it provides nearly exhaustive device-level visibility with minimal runtime interference.

CUDA API Interception: Safe Fallback Path. When CUPTI is unsafe or unavailable, OpGUARD falls back to intercepting CUDA runtime and driver APIs such as cudaLaunchKernel, cuLaunchKernel, and cublasLtMatmul. This mechanism captures every kernel launch along with its stream and device association, and is highly robust even in applications that create custom CUDA contexts or employ heavy multithreading.

The tradeoff is wrapper completeness: new kernels introduced by vendor or third-party libraries must be added to the wrapper registry to maintain coverage.

Portability. For NPUs and other emerging XPU architectures, we are implementing analogous backends that expose kernel-launch activity streams comparable to the CUDA mechanisms above. All backends conform to the same operator-execution attribution model, keeping the upper layers of OP-GUARD hardware-agnostic.

### A.2 Instrumentation Recognition

Extraction of Instrumentation Entries. For each operator recorded during preflight tracing, OPGUARD re-parses the corresponding source file using both the abstract syntax tree (AST) and the concrete syntax tree (CST). The recognizer identifies the smallest AST node representing the operator and emits an InstrumentationEntry containing:

• operator form (call, assignment, augmented assignment, subscript write);

symbol and attribute names:

- structural tags (receiver, argument shapes, keyword structure):

- metadata propagated from runtime traces (kernel symbols, stream IDs).

Entries represent all potential instrumentation sites surfaced during preflight, including user-defined operators, Triton kernels, and implicit tensor writes.

Signature-Based Matching. To locate instrumentation sites robustly across minor code edits, OPGUARD performs tag-based signature matching. Rather than relying on fixed line numbers or function names, the recognizer compares extracted syntax tags against a library of operator templates using weighted-overlap scores. Tags include operator category, argument structure, receiver patterns, and indicator variables associated with device-kernel launches. The highest-scoring template determines which operator is being instrumented.

This matching model tolerates refactorings such as helper-function extraction, expression rewrites, and reordering of arguments, while still identifying the semantically correct operator.

Specialized Structural Patterns. Some operator forms require dedicated handling. Here are the two main cases:

- Triton kernels: The recognizer identifies Triton-style launches of the form kernel[grid](...) using structural cues such as grid blocks, pointer-style arguments, Triton-specific meta-arguments, and runtime correlation with kernel symbols.

- Indexed writes: Assignments such as x[i] = v are treated as in-place updates (e.g., index_put). The recognizer rewrites these sites into small shims that route through controlled OPGUARD instrumentation while preserving evaluation semantics.

### A.3 Window Alignment Algorithm

Algorithm 1 gives the dynamic program used inside each anchor-bounded alignment window. Anchor construction and the rescue pass are described in Section 4.5; the algorithm below focuses on the local monotone matching step.

Algorithm 1: AlignWindowDP( $ F_1[i_0..i_1] $,  $ F_2[j_0..j_1] $)

Input: Two sequences of boundary events  $ F_1[i_0..i_1] $ and  $ F_2[j_0..j_1] $.

Output: Matches, a monotone, non-crossing set of pairs.

Initialize DP table  $ D[u, v] $ for  $ u \in [i_0..i_1] $,  $ v \in [j_0..j_1] $.

Constrain the band: only fill entries with  $ |(u-i_0)-(v-j_0)| \leq b $.

for  $ u \leftarrow i_0 $ to  $ i_1 $ do

    for  $ v \leftarrow j_0 $ to  $ j_1 $ do

        if  $ |(u-i_0)-(v-j_0)| > b $ then

            └ continue

            // Skip, match, or gap

             $ s_{match} \leftarrow D[u-1, v-1] + \text{score}(F_1[u], F_2[v]) $

             $ s_{gap1} \leftarrow D[u-1, v] + \text{gap} $

             $ s_{gap2} \leftarrow D[u, v-1] + \text{gap} $

             $ D[u, v] \leftarrow \text{max}(s_{match}, s_{gap1}, s_{gap2}) $

Backtrack from  $ (i_1, j_1) $ to  $ (i_0, j_0) $, collecting pairs  $ (u, v) $ where the transition chose score $ (F_1[u], F_2[v]) $.

return Matches

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//784454b2-1dfa-40ad-9709-e17df567705d/markdown_0/imgs/img_in_chart_box_110_632_585_819.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A57Z%2F-1%2F%2F1805e1c7a26a65121ddc0bacab70ffe920bc539476833df34f90fe0a47a1c1f6" alt="Image" width="38%" /></div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//784454b2-1dfa-40ad-9709-e17df567705d/markdown_0/imgs/img_in_chart_box_109_838_584_1018.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-07-18T08%3A08%3A57Z%2F-1%2F%2Fe83cd0970cb0bfad1ab8779190324804d5c862f7b9d440dea7dd333761844865" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10. Sensitivity of the XOR fingerprint under row-level cor-ruptions in bfloat16 and float16.</div> </div>


### A.4 XOR Fingerprints

To determine whether two tensors are bitwise identical, OP-GUARD employs a constant-size XOR fingerprint: a deterministic reduction over the raw byte stream of the tensor. Given a contiguous byte array  $ \{b_1, \ldots, b_N\} $, the fingerprint is

 $$ \mathrm{X O R}(b_{1},\ldots,b_{N})\;=\;b_{1}\oplus b_{2}\oplus\cdots\oplus b_{N}. $$ 

Kernel implementation. At each instrumented Python or CUDA op, OPGUARD launches a custom CUDA reduction on the same stream as the operator. The kernel processes the tensor in coalesced 4-byte lanes, reducing to a 32-bit signature in a single pass. If the total byte count is not a multiple of four, the remaining 1-3 bytes are padded with zeros to form the final word, ensuring identical semantics to the CUDA kernel. XOR is order-insensitive, precision-agnostic, and flips on any bit change. Runtime is on par with native torch.sum/mean and typically below torch.std, imposing negligible overhead. The CPU fallback follows the same rule by packing the byte stream into 4-byte words (zero-padding any leftover bytes) and XOR-reducing them.

Sensitivity. Across all tested tensor precisions (FP32, BF16, FP16), value distributions (normal, uniform, positive-normal, exponential), and corruption modes (full-row overwrite, partial overwrite, small-noise injection, circular shifts), fingerprints diverge after only 1–2 corrupted rows (Figure 10). A single-bit flip always flips the fingerprint. In contrast, numeric summaries (e.g., sum, mean, variance) frequently require tens to hundreds of corrupted rows to manifest detectable changes, particularly under low-precision formats where numeric cancellation is common.

Known blind spots. XOR is intentionally a lightweight fingerprint rather than a cryptographic hash, and it inherits XOR's algebraic blind spots. In particular, it is insensitive to byte order: a pure permutation of tensor contents, such as swapping two rows, preserves the fingerprint. More generally, structured changes can cancel when the byte-level differences XOR to zero, for example two identical corruptions introduced an even number of times. We consider this acceptable for OPGUARD's operating point for three reasons. First, the production failures we target are silent value corruptions, stale reads, missed writes, precision/path regressions, and communication inconsistencies, all of which typically introduce non-canceling byte changes at the first faulty boundary. Second, OPGUARD records shape, dtype, device, rank, stream, and boundary identity alongside the fingerprint, so XOR is not used to validate semantic reordering or layout changes in isolation. Third, the constant-size XOR kernel is cheap enough to run continuously at many boundaries; replacing it with a stronger order-sensitive hash would reduce coverage or increase perturbation. When a bug hypothesis is specifically permutation-sensitive, OPGUARD can rerun that small region with full tensor dumps or a stronger checker, but this has not been needed for the cases in our study.

Collision probability. As a linear map $\{0,1\}^{8N} \to \{0,1\}^{32}$, XOR admits collisions in principle, but only when the two tensors differ by a byte vector whose XOR reduces exactly to zero. For random corruptions, the probability is $2^{-32}$ ($2^{-64}$ for a 64-bit variant), negligible relative to typical sources of training noise. No collision was observed in millions of trials.

False positives and negatives. False positives cannot occur because the fingerprint is deterministic and purely byte-based. False negatives require two distinct tensors to reduce to the same XOR value, which for random corruptions occurs with the same  $ 2^{-32} $ probability noted above. A more subtle structural false negative may arise only when a tensor contains a permutation or deliberate, perfectly duplicated byte sequences

that appear an even number of times, allowing their contributions to cancel. We observed the latter once while diagnosing Bug 29, where the model carried two identical embedding tables for interface uniformity. Such duplication does not arise in optimized production or open-source training pipelines.

Precision-independence and practicality. Because the fingerprint operates directly on raw bytes, its sensitivity is invariant to the tensor's numeric precision and underlying distribution. The overhead consists of two small reduction kernels per operator boundary ( $ \approx 0.8\times-\approx 1.1\times $ the cost of torch.sum), making the method suitable for continuous use over multi-day runs.

### A.5 Practical Determinism Controls

The main paper summarizes the control surfaces that make bit-wise alignment well-defined. This section records the concrete knobs we use in practice. These controls are lightweight and do not alter model semantics or disable core optimizations.

Controlled randomness and initialization. We set consistent seeds for CPU and CUDA RNGs [71], dropout streams, and dataloader workers [67], and use deterministic distributed initialization so that all ranks construct identical parameters and mini-batch sequences [66].

Deterministic kernel and library behavior. Reproducible kernel selection is achieved with torch.use_deterministic_algorithms, deterministic cuDNN modes, disabled autotuning, and TF32 disabled (torch.backends.cuda.matmul.allow_tf32 = False) [70]. For cuBLAS, setting a fixed workspace configuration (e.g., CUBLAS_WORKSPACE_CONFIG=16:8) prevents stream-dependent workspace choices and keeps accumulation order stable. cuBLAS reproducibility also assumes the same toolkit version, GPU architecture, and SM count across runs; multi-stream use requires either a user-provided workspace or CUBLAS_WORKSPACE_CONFIG [51].

Deterministic attention and MoE operations. Certain fused attention and MoE kernels vary in reduction order or token grouping. We select deterministic variants using internal control flags that enforce stable indexing and stable accumulation patterns, preventing kernels that compute the same math but use unstable internal scheduling or reduction orders from causing bitwise drift.

Deterministic collectives. Floating-point collectives must follow the same reduction tree. We therefore pin the collective algorithm, protocol, and topology so that partial sums are accumulated in an identical order across runs. [56] Residual divergence under fixed topology indicates a true correctness fault or silent data corruption (SDC) (Bug 10 and Bug 12).

Checkpoint-resume determinism. To resume bitwise-identically, all parallel ranks restore their RNG states, optimizer state, dataloader position, and scheduler counters. With complete restoration, a resumed run continues bitwise from saved prefix.

Bitwise Comparability Across Parallelism. We also achieve bitwise comparability across different parallelism degrees, including internal and open-source Megatron-style tensor parallelism (TP). Because standard TP changes arithmetic order via tensor sharding and parallel reductions, we introduce a TP-simulator mode:

- The logical TP size remains > 1, but each rank executes the full, unsharded computation: embeddings, attention projections, activations, and logits are replicated locally.

- Standard TP modules (vocab-parallel embedding, column-/row-parallel linear layers, dot-product attention, and parallel cross-entropy) are replaced with virtual TP layers that avoid scattering, reconstruct full inputs on each rank, and use collectives only as numerical no-ops.

- Parameter shapes, padded vocabulary sizes, and RNG streams are overridden to match the TP=1 configuration.

- Optimizer-side reductions (e.g., gradient-norm all-reduce and distributed parameter synchronization) are routed through degenerate single-rank paths.

Under this mode, all ranks observe identical inputs, parameters, gradients, and updates, yielding training trajectories that are bitwise identical between TP=1 and virtual TP. This enables OPGUARD to compare executions across different parallelism settings without conflating arithmetic reordering with faults (Bug 23).

### B Diagnosed Cases

### B.1 Production Cases

Detailed diagnoses for the 20 production failures are summarized in Table 3, highlighting symptoms, root causes, and the precise operator boundary where OPGUARD first detects divergence.

### B.2 Open-source Cases

Detailed diagnoses for the 10 open-source issues are summarized in Table 4, showing how OPGUARD isolates the earliest semantic boundary that diverges across implementations.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>ID</td><td style='text-align: center; word-wrap: break-word;'>Category</td><td style='text-align: center; word-wrap: break-word;'>Symptom</td><td style='text-align: center; word-wrap: break-word;'>Root cause</td><td style='text-align: center; word-wrap: break-word;'>First diff</td><td style='text-align: center; word-wrap: break-word;'>Reference run</td><td style='text-align: center; word-wrap: break-word;'>Scale</td><td style='text-align: center; word-wrap: break-word;'>Step at 1st diff</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 1</td><td style='text-align: center; word-wrap: break-word;'>Kernel race</td><td style='text-align: center; word-wrap: break-word;'>Loss jump after ~3080;\nclean grad-norm</td><td style='text-align: center; word-wrap: break-word;'>Racy fused embedding-bwd kernel</td><td style='text-align: center; word-wrap: break-word;'>Embedding-bwd grad</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>3080</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 2</td><td style='text-align: center; word-wrap: break-word;'>Kernel nondet</td><td style='text-align: center; word-wrap: break-word;'>NaNs;\nfwd/recompute mismatch</td><td style='text-align: center; word-wrap: break-word;'>Nondet varlen Flash-Attn kernel</td><td style='text-align: center; word-wrap: break-word;'>Attn fwd/recompute</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 3</td><td style='text-align: center; word-wrap: break-word;'>Recompute bug</td><td style='text-align: center; word-wrap: break-word;'>Mismatch on long sequences</td><td style='text-align: center; word-wrap: break-word;'>Missing transpose in recompute path</td><td style='text-align: center; word-wrap: break-word;'>Post-recompute act.</td><td style='text-align: center; word-wrap: break-word;'>Config tweak (recompute=False)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 4</td><td style='text-align: center; word-wrap: break-word;'>Stream ordering</td><td style='text-align: center; word-wrap: break-word;'>Run-to-run expert drift</td><td style='text-align: center; word-wrap: break-word;'>Input format conversion races default stream</td><td style='text-align: center; word-wrap: break-word;'>Expert input</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>35</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 5</td><td style='text-align: center; word-wrap: break-word;'>RoPE impl mismatch</td><td style='text-align: center; word-wrap: break-word;'>Early attention drift</td><td style='text-align: center; word-wrap: break-word;'>Mixed PyTorch/CUDA RoPE impls</td><td style='text-align: center; word-wrap: break-word;'>RoPE output</td><td style='text-align: center; word-wrap: break-word;'>Config tweak (rope_backend=pytorch)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 6</td><td style='text-align: center; word-wrap: break-word;'>Dtype drift</td><td style='text-align: center; word-wrap: break-word;'>Small reproducible loss drift</td><td style='text-align: center; word-wrap: break-word;'>Different bfl16 cast points in MTP norm</td><td style='text-align: center; word-wrap: break-word;'>MTP norm</td><td style='text-align: center; word-wrap: break-word;'>X-stack (&gt;10k LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 7</td><td style='text-align: center; word-wrap: break-word;'>Optimizer impl</td><td style='text-align: center; word-wrap: break-word;'>Loss drift across stacks</td><td style='text-align: center; word-wrap: break-word;'>PyTorch vs. fused AdamW accumulate differently</td><td style='text-align: center; word-wrap: break-word;'>Post-optimizer weights</td><td style='text-align: center; word-wrap: break-word;'>X-stack (&gt;10k LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 8</td><td style='text-align: center; word-wrap: break-word;'>State overwrite</td><td style='text-align: center; word-wrap: break-word;'>Loss drift after EMA validation</td><td style='text-align: center; word-wrap: break-word;'>Validation overwrites tensors reused by training</td><td style='text-align: center; word-wrap: break-word;'>Next-step params</td><td style='text-align: center; word-wrap: break-word;'>Config tweak (ema_validation=False)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 9</td><td style='text-align: center; word-wrap: break-word;'>Kernel nondet</td><td style='text-align: center; word-wrap: break-word;'>Inconsistent attn gradients</td><td style='text-align: center; word-wrap: break-word;'>Deterministic flag disabled in bwd kernel</td><td style='text-align: center; word-wrap: break-word;'>Attn bwd output</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 10</td><td style='text-align: center; word-wrap: break-word;'>Collective topology</td><td style='text-align: center; word-wrap: break-word;'>Node-type-specific loss drift</td><td style='text-align: center; word-wrap: break-word;'>Different NCCL tree leads to different FP reduction order</td><td style='text-align: center; word-wrap: break-word;'>Reduce-scatter</td><td style='text-align: center; word-wrap: break-word;'>Self (same Python stack, NCCL/top differs)</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 11</td><td style='text-align: center; word-wrap: break-word;'>Recompute bug</td><td style='text-align: center; word-wrap: break-word;'>Recompute  $ \neq $ forward (bitwise)</td><td style='text-align: center; word-wrap: break-word;'>Wrong microbatch index + mismatched cast order</td><td style='text-align: center; word-wrap: break-word;'>Early recompute act.</td><td style='text-align: center; word-wrap: break-word;'>Config tweak (recompute=False)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>2</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 12</td><td style='text-align: center; word-wrap: break-word;'>Hardware SDC</td><td style='text-align: center; word-wrap: break-word;'>Rare MoE shape crash (pool A only)</td><td style='text-align: center; word-wrap: break-word;'>Boolean scatter flips 1 bit on some XPUs</td><td style='text-align: center; word-wrap: break-word;'>Router mask</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>4232</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 13</td><td style='text-align: center; word-wrap: break-word;'>Hardware SDC</td><td style='text-align: center; word-wrap: break-word;'>Same MoE crash on pool B</td><td style='text-align: center; word-wrap: break-word;'>Same scatter op shows low-freq SDC</td><td style='text-align: center; word-wrap: break-word;'>Router mask</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>4955</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 14</td><td style='text-align: center; word-wrap: break-word;'>Config mismatch</td><td style='text-align: center; word-wrap: break-word;'>Divergence from MoE layer 2</td><td style='text-align: center; word-wrap: break-word;'>Histogram bin count inconsistent across stacks</td><td style='text-align: center; word-wrap: break-word;'>Histogram output</td><td style='text-align: center; word-wrap: break-word;'>X-stack (&gt;10k LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 15</td><td style='text-align: center; word-wrap: break-word;'>Init bug</td><td style='text-align: center; word-wrap: break-word;'>Immediate drift</td><td style='text-align: center; word-wrap: break-word;'>Pad-token embedding not zeroed</td><td style='text-align: center; word-wrap: break-word;'>Padded-token embedding</td><td style='text-align: center; word-wrap: break-word;'>X-stack (&gt;10k LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 16</td><td style='text-align: center; word-wrap: break-word;'>Kernel race</td><td style='text-align: center; word-wrap: break-word;'>Deterministic drift at fixed step</td><td style='text-align: center; word-wrap: break-word;'>Shared-mem read before sync in custom kernel</td><td style='text-align: center; word-wrap: break-word;'>Embedding-bwd grad</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>220</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 17</td><td style='text-align: center; word-wrap: break-word;'>Offload misuse</td><td style='text-align: center; word-wrap: break-word;'>Small persistent drift</td><td style='text-align: center; word-wrap: break-word;'>GPU upload races default stream</td><td style='text-align: center; word-wrap: break-word;'>Reloaded activation</td><td style='text-align: center; word-wrap: break-word;'>Stable (310 LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 18</td><td style='text-align: center; word-wrap: break-word;'>Kernel race</td><td style='text-align: center; word-wrap: break-word;'>Occasional bwd NaNs / drift</td><td style='text-align: center; word-wrap: break-word;'>Triton bwd uses shared mem before barrier</td><td style='text-align: center; word-wrap: break-word;'>Attn bwd output</td><td style='text-align: center; word-wrap: break-word;'>Self</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>95</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 19</td><td style='text-align: center; word-wrap: break-word;'>Layout assumption</td><td style='text-align: center; word-wrap: break-word;'>Attention drift after minor schedule change</td><td style='text-align: center; word-wrap: break-word;'>Fused QKV kernel assumes contiguous input</td><td style='text-align: center; word-wrap: break-word;'>QKV projection</td><td style='text-align: center; word-wrap: break-word;'>Stable (260 LOC)</td><td style='text-align: center; word-wrap: break-word;'>Down</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 20</td><td style='text-align: center; word-wrap: break-word;'>Checkpoint bug</td><td style='text-align: center; word-wrap: break-word;'>Resume diverges in-stantly</td><td style='text-align: center; word-wrap: break-word;'>Name collision zeroes optimizer step tensor</td><td style='text-align: center; word-wrap: break-word;'>Optimizer step tensor</td><td style='text-align: center; word-wrap: break-word;'>Config tweak (checkpoint=False)</td><td style='text-align: center; word-wrap: break-word;'>Full</td><td style='text-align: center; word-wrap: break-word;'>1</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 3. Summary of 20 production failures diagnosed using OPGUARD. The table reports the first divergent tensor, the reference run used for comparison, replay scale, and the training step where the first mismatch appeared. Reference runs are grouped as self-replay (Self), last stable commit (Stable), configuration tweak, or cross-stack comparison (X-stack); parenthesized LOC counts are approximate code differences.</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>ID</td><td style='text-align: center; word-wrap: break-word;'>Category</td><td style='text-align: center; word-wrap: break-word;'>Symptom</td><td style='text-align: center; word-wrap: break-word;'>Root cause</td><td style='text-align: center; word-wrap: break-word;'>Reference run</td><td style='text-align: center; word-wrap: break-word;'>OpGuard first diff</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 21</td><td style='text-align: center; word-wrap: break-word;'>Stream race</td><td style='text-align: center; word-wrap: break-word;'>Inconsistent loss when overlap-comm is set to true</td><td style='text-align: center; word-wrap: break-word;'>Race between default stream and reduction stream</td><td style='text-align: center; word-wrap: break-word;'>Config tweak\n(overlap_comm=False)</td><td style='text-align: center; word-wrap: break-word;'>Modified tensor on the reduction stream</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 22</td><td style='text-align: center; word-wrap: break-word;'>Kernel bug</td><td style='text-align: center; word-wrap: break-word;'>Non-deterministic model outputs with context length 1</td><td style='text-align: center; word-wrap: break-word;'>Kernel implicitly use the cached states</td><td style='text-align: center; word-wrap: break-word;'>Self-replay\n(same input)</td><td style='text-align: center; word-wrap: break-word;'>Wrong kernel output</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 23</td><td style='text-align: center; word-wrap: break-word;'>TP consistency</td><td style='text-align: center; word-wrap: break-word;'>Tensor parallelism produces diver-gent loss</td><td style='text-align: center; word-wrap: break-word;'>Diff padded vocab size in diff TP size</td><td style='text-align: center; word-wrap: break-word;'>Single-GPU\nTP simulator</td><td style='text-align: center; word-wrap: break-word;'>Padded vocab</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 24</td><td style='text-align: center; word-wrap: break-word;'>Collective op impl</td><td style='text-align: center; word-wrap: break-word;'>Precision issue caused by different token dispatchers in MoE training</td><td style='text-align: center; word-wrap: break-word;'>Diff calculation impl between all-toall and allgather</td><td style='text-align: center; word-wrap: break-word;'>Config tweak\n(AllGather dispatcher)</td><td style='text-align: center; word-wrap: break-word;'>Backward output grad</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 25</td><td style='text-align: center; word-wrap: break-word;'>Stream race</td><td style='text-align: center; word-wrap: break-word;'>Deepspeed overlap-comm data race</td><td style='text-align: center; word-wrap: break-word;'>Race between default stream and reduction stream</td><td style='text-align: center; word-wrap: break-word;'>Config tweak\n(overlap_comm=False)</td><td style='text-align: center; word-wrap: break-word;'>Corrupted tensors caused by race</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 26</td><td style='text-align: center; word-wrap: break-word;'>Kernel bug</td><td style='text-align: center; word-wrap: break-word;'>Non-deterministic inference with customized injected kernel</td><td style='text-align: center; word-wrap: break-word;'>Incorrect offset when slicing the workspace</td><td style='text-align: center; word-wrap: break-word;'>Config tweak\n(kernel inject off)</td><td style='text-align: center; word-wrap: break-word;'>Diff tensor directly after the wrong kernel</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 27</td><td style='text-align: center; word-wrap: break-word;'>Impl mismatch</td><td style='text-align: center; word-wrap: break-word;'>Different vision embedding out-puts across different library versions</td><td style='text-align: center; word-wrap: break-word;'>Numerical implementation lead to diff rounding order</td><td style='text-align: center; word-wrap: break-word;'>Stable library version\n(&gt;5K LOC)</td><td style='text-align: center; word-wrap: break-word;'>Patch coordinate grid</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 28</td><td style='text-align: center; word-wrap: break-word;'>Cache bug</td><td style='text-align: center; word-wrap: break-word;'>Qwen-2-VL generates inconsistent logits between generate and call</td><td style='text-align: center; word-wrap: break-word;'>Cached RoPE deltas not reset when the cache is None</td><td style='text-align: center; word-wrap: break-word;'>API path\n(mode=generate)</td><td style='text-align: center; word-wrap: break-word;'>Get-rope-index output</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 29</td><td style='text-align: center; word-wrap: break-word;'>Init bug</td><td style='text-align: center; word-wrap: break-word;'>Accuracy regression across diff versions</td><td style='text-align: center; word-wrap: break-word;'>Position id prepared wrong</td><td style='text-align: center; word-wrap: break-word;'>Stable library version\n(&gt;5K LOC)</td><td style='text-align: center; word-wrap: break-word;'>Vision patch end output</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bug 30</td><td style='text-align: center; word-wrap: break-word;'>Init bug</td><td style='text-align: center; word-wrap: break-word;'>Inconsistent loss between Deep-Speed and DDP on single GPU</td><td style='text-align: center; word-wrap: break-word;'>Perform an extra step when init optimizer</td><td style='text-align: center; word-wrap: break-word;'>Cross-stack DDP</td><td style='text-align: center; word-wrap: break-word;'>Diff loss</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 4. Summary of 10 open-source issues evaluated using OPGUARD. The reference column reports the run or configuration used for alignment; the first eight cases produced precise first-difference operators, while the last two expose current alignment limits.</div> </div>


