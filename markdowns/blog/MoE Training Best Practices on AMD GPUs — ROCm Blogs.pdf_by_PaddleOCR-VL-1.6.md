# MoE Training Best Practices on AMD GPUs

## Contents

MoE Model Overview

Representative Models

• Profiling and Analysis Workflow

4. Baseline Bottleneck Highlights

5. Performance Optimizations

• Model-Specific Optimization Guide

• Summary

Acknowledgments

• References

Endnotes

• Disclaimers

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//1cec7545-30d0-49dd-93f5-a3a570737ba6/markdown_1/imgs/img_in_image_box_134_61_1104_662.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A01%3A59Z%2F-1%2F%2F677228e8d154ad56c20924594d193a742fb775a62289691b00a7ae3767e68c9e" alt="Image" width="81%" /></div>


15 min read. | 3553 total words.

AI, Developers

December 16, 2025 by Wen Xie, Xiaoming Peng, Xiaobo Chen, Lihuan Zhang, Liying Li, Ruibin Zhang, Cheng Yao, Kyle Zhao, Zhen Huang, Yuankai Chen, Yanyuan Qin, Mou Li, Chaojun Hou, Yao Fu, Liz Li, Andy Luo, Zhenyu Gu.

AI/ML Performance Optimization

Software tools & optimizations

This blog covers best practices for training Mixture-of-Experts (MoE) models on AMD Instinct™ MI300/MI355-series $ ^{[a]} $ GPUs with the ROCm ecosystem. Whether you’re new to MoE distributed architectures or optimizing trillion-parameter models, this guide will help you identify bottlenecks and maximize efficiency on AMD hardware.

You'll learn about:

- Large-scale sparse model distributed training strategies

- Key performance bottlenecks and how to diagnose them

Practical optimization techniques for AMD platforms

All feature demonstrations and benchmarking results in this guide have been evaluated using Primus as the foundation.  $ \underline{\text{Primus/Primus-LM}} $ is a highly flexible and high-performance framework purpose-built for large-scale foundation model training and inference on AMD GPUs. As the training framework layer of the Primus ecosystem, Primus-LM collaborates with components such as  $ \underline{\text{Primus-Turbo}} $ (high-performance operators) and  $ \underline{\text{Primus-SaFE}} $ and compatibility infrastructure) to deliver a comprehensive, scalable, and product.

For more information, including configuration examples and advanced optimizations, please refer to the official  $ \underline{\text{Primus documentation}} $ $ ^{[b]} $ and  $ \underline{\text{GitHub repository}} $.

## MoE Model Overview

Mixture of Experts (MoE) is an architecture that efficiently scales neural networks by routing inputs through specialized sub-models called “experts.” Instead of activating the entire model for every input, a gating mechanism dynamically selects the most relevant experts, allowing only a fraction of the network to process each token.

Key benefits:

- Large capacity with efficient compute: Maintain billions of parameters while using only a subset during inference.

• Specialized expertise: Each expert learns to handle specific patterns in the data.

- Cost-effective scaling: Increase model size without proportionally increasing computation.

MoE models have proven highly effective in natural language processing and are increasingly used for massively scaled language models.

## Representative Models

Most modern open-source MoE models follow DeepSeek-style $ ^{[c]} $ architectures, ranging from 16B to 200B+ parameters. To evaluate how increasing scale impacts memory, performance, and optimization strategies, we also include 1T and 2T MoE models.

The configurations for these representative models are summarized in Table 1 below, which shows the total parameter count, active parameters, and corresponding configuration file names:

Table 1: Representative MoE model configurations with parameter counts and configuration files



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Model</td><td style='text-align: center; word-wrap: break-word;'>Total Params</td><td style='text-align: center; word-wrap: break-word;'>Active Params</td><td style='text-align: center; word-wrap: break-word;'>Notes</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeek-v2-Lite</td><td style='text-align: center; word-wrap: break-word;'>16B</td><td style='text-align: center; word-wrap: break-word;'>2.4B</td><td style='text-align: center; word-wrap: break-word;'>deepseek_v2_lite.yaml</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeek-v2</td><td style='text-align: center; word-wrap: break-word;'>236B</td><td style='text-align: center; word-wrap: break-word;'>21B</td><td style='text-align: center; word-wrap: break-word;'>deepseek_v2.yaml</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MoE-1T</td><td style='text-align: center; word-wrap: break-word;'>1T</td><td style='text-align: center; word-wrap: break-word;'>44B</td><td style='text-align: center; word-wrap: break-word;'>moe_1T.yaml</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MoE-2T</td><td style='text-align: center; word-wrap: break-word;'>2T</td><td style='text-align: center; word-wrap: break-word;'>80B</td><td style='text-align: center; word-wrap: break-word;'>moe_2T.yaml</td></tr></table>

## Profiling and Analysis Workflow

To identify performance bottlenecks during MoE training, we recommend this workflow:

### Step 1: Torch Profiler

Torch Profiler provides comprehensive runtime traces that record operator execution times, memory consumption, and GPU utilization, enabling fine-grained visibility into your training workload. After generating a trace with Torch Profiler, you can load it into  $ \underline{\text{https://ui.perfetto.dev/}} $ for interactive timeline analysis. This web-based tool allows you to examine system-level bottlenecks—such as CPU/GPU overlap, kernel scheduling, kernel launch delays, and idle gaps—and to inspect the performance characteristics of individual kernels. For more systematic or in-depth analysis, especially when you need hierarchical breakdowns and optimization recommendations, you can further utilize AMD's TraceLens tool (introduced in the following section).

### Step 2: Detailed Bottleneck Analysis with TraceLens

 $ \underline{\text{TraceLens}} $ is an AMD-developed Python tool that automates trace analysis and delivers actionable insights. Key features include:

- Hierarchical Performance Breakdown: Visualize bottlenecks from high-level GPU timelines down to individual operators

• Roofline and Efficiency Analysis: Assess operation efficiency (TFLOP/s, memory bandwidth) and identify compute vs. memory-bound kernels

- Multi-GPU Communication Diagnostics: Separate communication time from

• Trace Comparison & Diff: Compare traces to measure optimization impact and identify regressions

• Replay Generation: Create minimal reproducers for targeted debugging and kernel verification

- Simple API: Get started quickly with ready-made scripts or extend it with a flexible Python interface

### Step 3: Memory Projection

 $ \underline{\text{Memory projection}} $ provides comprehensive VRAM usage analysis across layers, optimizer states, and expert routing. This guides targeted adjustments to model structure, parallelization strategy, and memory optimizations for better scaling efficiency.

## Step 4: Pipeline Parallelism Visualization

Primus includes a built-in pipeline parallelism visualization tool  $ \underline{\text{pp_vis}} $ that helps diagnose pipeline-stage utilization across ranks. Use this tool to discover pipeline bubbles or imbalances that limit throughput.

## 4. Baseline Bottleneck Highlights

Unlike dense models, MoE training introduces unique challenges. The MoE layer juggles multiple experts and relies on routers to dispatch tokens dynamically. This complexity creates several performance pitfalls:

• Grouped GEMM overhead: Even with multi-stream tricks to overlap expert computations, timeline traces show noticeable gaps with room for improvement

• All-to-all communication: These collectives can consume a large chunk of runtime, especially when scaling beyond a single node with EP  $ \geq $ 8

- CPU sync & launch delays: Profiling often reveals large gaps between kernels caused by numerous small operations and CPU-side synchronizations that stall the launch queue

- Too many small kernels: MoE layers contain many fine-grained operators, which stress the kernel launch path and increase CPU overhead

Pipeline load imbalance: Using  $ \underline{\text{pp_vis}} $, we've identified cases where unever.

• Memory pressure: GPU memory is always constrained. Pushing too hard forces recomputation, burning extra FLOPs just to fit the model

## 5. Performance Optimizations

To address the MoE training bottlenecks above, we've developed the following optimizations:

### Feature 1: Turbo Grouped GEMM

Description: Primus-Turbo uses fused CK (Composable Kernel) grouped GEMM to process all experts in a single kernel launch, outperforming the traditional multi-stream approach that still suffers from scheduling overhead.

Primus-Turbo also supports selecting the fastest grouped GEMM backend for different kernels in forward and backward passes, further boosting performance.

As shown in Figure 1 below, we compared the performance of Primus-Turbo's optimized grouped GEMM implementation against the original multi-stream version on MI325x hardware. The results demonstrate significant speedup across different batch sizes and expert configurations:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//451fcf2e-69d4-4a47-8a52-4b7e716ca85a/markdown_0/imgs/img_in_chart_box_138_974_1101_1418.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A02Z%2F-1%2F%2Ffbc537e92a16559ee69571f27eb446af54d5d39bf0258af345eb270ee535f96d" alt="Image" width="80%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1: Grouped GEMM speedup comparison after Primus-Turbo autotune versus multi-stream implementation (benchmarked on MI325x)</div> </div>


### Feature 2: DeepEP[d] Acceleration

Description: DeepEP optimizes expert token dispatch by significantly reducing redundant cross-node data movement required by traditional all-to-all communication.

Key improvements:

- GPU-based index calculation instead of CPU-side coordination

• Eliminates costly CPU-GPU synchronizations for a fully sync-free pipeline

• Higher scaling efficiency, especially critical for large-scale, multi-node training

Built on open-source DeepEP and tuned for Primus, this solution accelerates dispatch and router operations while minimizing communication bottlenecks.

Figure 2 below illustrates the architectural differences between traditional AllToAll communication and DeepEP's optimized approach. The diagram shows how DeepEP minimizes redundant data transmission between GPUs by intelligently routing tokens to experts, reducing cross-node data movement and eliminating costly CPU-GPU synchronizations:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//451fcf2e-69d4-4a47-8a52-4b7e716ca85a/markdown_1/imgs/img_in_image_box_126_790_1109_1312.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A03Z%2F-1%2F%2F1f5ed0992fd392560d45f4791541177f7734cde44a717b5936e7dddcde68b801" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2: DeepEP architecture showing optimized token routing to minimize redundant data transmission between GPUs</div> </div>


### Feature 3: Sync-Free MoE

Description: The dynamic shapes in MoE (such as allocating device memory based on kernel results) can lead to device-to-host synchronization and significant CPU overhead. This increases device idle time and impacts training performance, especially when context parallelism is enabled.

We've eliminated all CPU synchronization throughout the MoE pipeline—from Router to Dispatcher, Permutation, and GroupMLP—reducing idle time.

Figure 3 below illustrates the sync-free MoE workflow, highlighting how to compute and communication operations can proceed without CPU-GPU synchronization barriers. The diagram shows the optimized pipeline where Router, Dispatcher, Permutation, and GroupMLP stages operate in a fully asynchronous manner:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//451fcf2e-69d4-4a47-8a52-4b7e716ca85a/markdown_3/imgs/img_in_image_box_138_58_1008_1170.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A05Z%2F-1%2F%2Fa0ebb149c7c5f349e6d0949d77fbaa6c10a84ab11994f01bc675842b44ddcf01" alt="Image" width="73%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3: Sync-Free MoE workflow showing asynchronous pipeline execution without CPU-GPU synchronization barriers</div> </div>


Primus provides the --turbo_sync_free_moe_stage option with four levels (as detailed in Table 2 below):

Table 2: Sync-Free MoE optimization levels showing progressive synchronization removal stages



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Level</td><td style='text-align: center; word-wrap: break-word;'>Value</td><td style='text-align: center; word-wrap: break-word;'>Description</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>0</td><td style='text-align: center; word-wrap: break-word;'>Default</td><td style='text-align: center; word-wrap: break-word;'>Disable sync-free MoE (standard baseline implementation)</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>1</td><td style='text-align: center; word-wrap: break-word;'>Remove synchronization for Router and Permutation</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>2</td><td style='text-align: center; word-wrap: break-word;'>Remove synchronization for Router, DeepEP, and GroupMLP</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>3</td><td style='text-align: center; word-wrap: break-word;'>Remove all MoE synchronization (full sync-free pipeline)\n▲ Warning: This mode consumes significantly more GPU memory. Only use it if you have sufficient memory available.</td></tr></table>

Sync-Free related parameters in Primus-Megatron MoE:

• Router (Level 1+):

    o fused_group_topk_routing_with_aux_score : Enable router fusion

Permutation (Level 1+):

o moe_permutation_fusion : Enable permutation fusion

• DeepEP (Level 2+):

use_cuda_num_token_per_expert: Return num_tokens_per_experts as a CUDA tensor

num_worst_token: Eliminate notify-dispatch CPU busy-wait

• GroupMLP (Level 2+):

use_turbo_groupmlp : Use Turbo's GroupMLP with CUDA num_token_per_experts parameter

o use_turbo_groupmlp_act : Use Turbo's activation with CUDA num_token_per_experts parameter

### Feature 4: 1F1B A2A Overlap

Description: The 1F1B (1-Forward-1-Backward) a2a overlap scheduling optimizes both compute and communication resource utilization during MoE training.

Traditional approach: Communication for expert dispatch and aggregation (all-to-all or DeepEP) occurs sequentially with the forward/backward passes, leaving hardware idle.

1F1B approach: Interleaves communication for one micro-batch with the backwar computation of the preceding micro-batch. While calculating backward gradients for micro-Skip to main content

pipeline stalls. Specifically, one more forward pass is added in the warmup phase based on the vanilla interleaved-1f1b-pipeline parallelism so as to create independence between the forward pass and the subsequent backward pass in the steady 1f1b phase, keeping the same bubble rate and almost same peak memory. Then the computation and a2a communication can be overlapped between the adjacent forward pass and backward pass, contributing to the speedup of the 1f1b phase, which could be even faster by splitting the input gradient compute and the parameters gradient compute at larger scales where communication costs dominate.

As you can see in Figure 4 below, the diagram illustrates how to compute and communication streams are overlapped in the 1F1B scheduling approach. The figure shows the timeline of forward passes, backward passes, and communication operations, demonstrating how communication for micro-batch N overlaps with the backward computation of micro-batch N-1:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//96be6cec-ffdc-426a-aa80-e437001ee165/markdown_0/imgs/img_in_image_box_127_626_1102_1394.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A01%3A58Z%2F-1%2F%2F2c68702cfc6927b67dc7e798cd6e714d37db6e100a8a15ab8040091f85bb45d9" alt="Image" width="81%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4: 1F1B A2A overlap scheduling showing interleaved communication and computation streams to reduce pipeline stalls</div> </div>


### Feature 5: Arbitrary Pipeline Partition

Description: This feature allows custom or manual pipeline partitioning schemes instead of the default automatic partitioning. By specifying an explicit pipeline layout, you can finely control how model layers are divided across pipeline stages.

Benefits:

• Achieve an optimal balance between memory usage and compute efficiency

• Tailor partitioning to specific hardware setups or model architectures

- Minimize memory bottlenecks and achieve more even stage workloads

• Experiment with new partitioning strategies for large models

To use this feature, specify your desired partition pattern in the configuration, ensuring it reflects the target balance between computational resources and available memory per device.

### Feature 6: Recompute Selected Layers

Description: Recompute specific transformer layers to save activation memory without enabling full recomputation.

##### Usage:

--recompute_layer_ids 0,1,2,3

Example: Recomputes the first four transformer layers to save activation memory.

Note: Keep  $ \underline{\text{RECOMPUTE_LAYERS}} $ at 0 so this option remains the only recompute control.

### Feature 7: Loss Fusion Helper

Description: Modern LLMs often have massive vocabulary sizes, making loss computation memory-intensive. Loss fusion combines calculations into a single kernel, reducing both memory footprint and kernel overhead.

### Feature 8: CPU Launch Optimization

Description: In large-scale MoE training, CPU kernel launch efficiency is critical due to the high number of operators. We optimize this through:

1. NUMA Binding: Pins each GPU process to its associated NUMA socket for improved memory and compute access

Usage:

export ENABLE_NUMA_BINDING=1

This improves memory bandwidth utilization and training stability for large models.

2. Increase HIP Kernel Argument Pool Size: During MoE model training, a large number of operators require frequent kernel launches. If the HIP kernel launch argument pool size is insufficient, it can cause launch bottlenecks and stalls. To address this, we increase the kernel argument pool size to 12MB, which is sufficient to meet the requirements of most large-scale MoE model training workloads and helps ensure efficient and smooth kernel launches.

Usage:

export HSA_KERNARG_POOL_SIZE=12582912

### Feature 9: Manual GC Helper

Description: Forces periodic host garbage collection to mitigate long-running Python memory fragmentation on multi-day training runs.

In our experiments with large-scale MoE models, even with load balancing enabled, iteration time can fluctuate noticeably. Enabling manual GC effectively eliminates these jitters, leading to more stable and consistent training performance.

Note: All subsequent benchmarking results in this guide use manual GC enabled by default to ensure fair and reliable comparisons.

## Model-Specific Optimization Guide

This section provides practical guidance for optimizing different DeepSeek model variants on Primus/AMD MI-series hardware. Each subsection covers a specific model family with advice on configuration, baseline performance, bottleneck analysis, and advanced tuning.

### DeepSeek-V2-Lite Optimization

#### Overview and Configuration for V2-Lite

 $ \underline{\text{DeepSeek-V2-Lite}} $ is a memory and compute-efficient variant designed for high-throughput pretraining. Table 3 below provides the detailed model specifications:

<div style="text-align: center;"><div style="text-align: center;">Table 3: DeepSeek-V2-Lite model specifications</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Variant</td><td style='text-align: center; word-wrap: break-word;'>Total Params</td><td style='text-align: center; word-wrap: break-word;'>Active Params</td><td style='text-align: center; word-wrap: break-word;'>Transformer Layers</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V2-Lite</td><td style='text-align: center; word-wrap: break-word;'>16B</td><td style='text-align: center; word-wrap: break-word;'>2.4B</td><td style='text-align: center; word-wrap: break-word;'>27</td></tr></table>

Configuration files:

• Model Config: primus/configs/models/megatron/deepseek_v2_lite.yaml

Pretrain Script:  $ \underline{\text{examples/moe_package/run_deepseek_v2_lite_pretrain_mi355x.sh}} $

#### Baseline Performance Testing

AMD MI300X/MI355X series GPUs offer exceptionally large memory pools, making them ideal for scaling up micro-batch sizes (MBS) to maximize throughput and efficiency. Specifically, the MI300X features 192 GB of HBM3 memory per card with a peak memory bandwidth of approximately 5.325 TB/s, while the MI355X (part of the MI350 series) provides 288 GB of HBM3E memory per card with bandwidth up to 8 TB/s. The most effective way to leverage these substantial resources is to increase the micro-batch size (MBS).

Scaling strategies:

• EP (Expert Parallel size): Enables scaling of individual expert models across d

As shown in Figure 5 below, we evaluated the impact of increasing the micro-batch size (MBS) during DeepSeek-V2-Lite training on AMD MI355X hardware. The chart demonstrates a clear relationship between larger micro-batch sizes and improved throughput (tokens/s), while also showing the corresponding increase in GPU memory utilization:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//96be6cec-ffdc-426a-aa80-e437001ee165/markdown_4/imgs/img_in_chart_box_130_245_1109_682.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A00Z%2F-1%2F%2F3f9051dc1872d3d2ce56a36aa827cb7bdd2060b43c5c58cc1b657f769a6b2f25" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5: DeepSeek-V2-Lite M1355 batch size scaling showing throughput (tokens/s) and memory usage across different micro-batch sizes</div> </div>


#### V2-Lite Performance Optimization

Our key optimization strategies for DeepSeek-V2-Lite on AMD MI-series hardware:

## 1. Manual Garbage Collection (GC) for Performance Stability

During MoE training, iteration time can fluctuate significantly due to memory allocation behavior. Manual garbage collection stabilizes the training process and reduces time variations. All subsequent benchmarks use manual GC enabled by default.

## 2. Loss Fusion to Optimize Memory Footprint

With extremely large vocabulary sizes, loss computation becomes memory-intensive. Loss fusion reduces memory usage for this phase while improving overall end-to-end throughput.

## 3. DeepEP Optimization for AllToAll Communication

AllToAll-based inter-device communication is a critical bottleneck as token traffic a parallelism scale up. DeepEP optimization reduces redundant token data transfer,

<div style="text-align: center;"><div style="text-align: center;"> $ \underline{\text{Skip to main content}} $</div> </div>


## 4. Sync-Free Mode to Resolve CPU D2H Synchronization Overheads

Profiling shows that CPU device-to-host (D2H) synchronizations in MoE layers induce large kernel launch latencies, preventing effective overlapping of communication and computation. Sync-free mode eliminates these synchronizations, resulting in well-overlapped, higher-performance kernel launches.

## 5. NUMA Binding for Improved CPU Affinity and Memory Access

On multi-socket (NUMA) systems, poor CPU thread placement degrades throughput. NUMA binding ensures better CPU affinity, reduces memory latency, and boosts pipeline scheduling efficiency.

## 6. Micro-Batch Size (MBS) Scaling via Memory Savings

The combined optimizations above reduced peak memory usage from 99.79% to 84.28% for MBS=12 training runs. This memory headroom allows increasing micro-batch size to 14, unlocking additional throughput improvements and maximizing hardware utilization.

### Results $ ^{[1]} $

Figure 6 below presents the cumulative impact of each optimization feature on DeepSeek-V2-Lite training performance on MI355X hardware. The chart displays both the absolute throughput (tokens/s) achieved after applying each optimization and the corresponding speedup relative to the baseline configuration:

<div style="text-align: center;"><div style="text-align: center;">DeepSeekV2Lite MI355X SingleNode Training Benchmark</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3630d32f-694b-4aaa-ae9a-f70faf77f804/markdown_0/imgs/img_in_chart_box_139_1067_1101_1540.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A00Z%2F-1%2F%2F72aeb2cf528692260397cf03f0a4ef8fadb3d04f544fa61a9c2510780ec93d56" alt="Image" width="80%" /></div>


<div style="text-align: center;"><div style="text-align: center;"> $ \underline{\text{Skip to main content}} $</div> </div>


### DeepSeek-V2 Optimization

#### Overview and Configuration for V2

DeepSeek-V2 models scale up in size and complexity, optimized for maximum parallel throughput on MI-series hardware. Table 4 below provides the detailed model specifications:

<div style="text-align: center;"><div style="text-align: center;">Table 4: DeepSeek-V2 model specifications</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Variant</td><td style='text-align: center; word-wrap: break-word;'>Total Params</td><td style='text-align: center; word-wrap: break-word;'>Active Params</td><td style='text-align: center; word-wrap: break-word;'>Transformer Layers</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V2</td><td style='text-align: center; word-wrap: break-word;'>236B</td><td style='text-align: center; word-wrap: break-word;'>21B</td><td style='text-align: center; word-wrap: break-word;'>60</td></tr></table>

Configuration files:

• Model Config: primus/configs/models/megatron/deepseek_v2.yaml

Pretrain Script:  $ \underline{\text{examples/moe_package/run_deepseek_v2_pretrain_mi355x.sh}} $

#### V2 Performance Optimization

Our key optimization strategies for DeepSeek-V2:

1. Manual Garbage Collection (GC) for performance stability

2. Loss Fusion to optimize memory footprint

3. DeepEP Optimization for AllToAll communication

4. NUMA Binding for improved CPU affinity and memory access

5. Sync-Free Mode to resolve CPU D2H synchronization overheads

6. Interleaved Pipeline Parallelism (Interleaved PP) to reduce pipeline bubble ratio

Note: We observed that enabling VPP (Virtual Pipeline Parallelism) further enhances the effectiveness of sync-free mode.

### Results $ ^{[2]} $

Figure 7 below presents the cumulative impact of each optimization feature on DeepSeek-V2 training performance on MI355X hardware. The chart displays both the absolute throughput (tokens/s) achieved after applying each optimization and the corresponding speedup relative to the baseline configuration:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3630d32f-694b-4aaa-ae9a-f70faf77f804/markdown_2/imgs/img_in_chart_box_137_316_1100_802.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A02Z%2F-1%2F%2Fc102643ddbdd2c6368d70e464cf464ca242f7e3b886f97a5b3003ea2cdc349e2" alt="Image" width="80%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7: DeepSeek-V2 MI355 optimization results showing cumulative throughput (tokens/s) and speedup relative to baseline</div> </div>


#### Future Optimization Directions

• Explore deeper fusion between permute operations and DeepEP kernels

• Investigate more effective scheduling to further overlap communication and computation

• Continue tuning pipeline partition and recompute strategies for larger model fits

## Optimizing 1 Trillion+ Parameter Models

#### Overview and Configuration

optimization techniques. Table 5 below provides the specifications for our ultra-large models:

<div style="text-align: center;"><div style="text-align: center;">Table 5: 1T+ parameter MoE model specifications</div> </div>




<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Variant</td><td style='text-align: center; word-wrap: break-word;'>Total Params</td><td style='text-align: center; word-wrap: break-word;'>Active Params</td><td style='text-align: center; word-wrap: break-word;'>Transformer Layers</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MoE-1T</td><td style='text-align: center; word-wrap: break-word;'>1T</td><td style='text-align: center; word-wrap: break-word;'>44B</td><td style='text-align: center; word-wrap: break-word;'>96</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MoE-2T</td><td style='text-align: center; word-wrap: break-word;'>2T</td><td style='text-align: center; word-wrap: break-word;'>80B</td><td style='text-align: center; word-wrap: break-word;'>96</td></tr></table>

Configuration files:

primus/configs/models/megatron/moe_1T.yaml

primus/configs/models/megatron/moe_2T.yaml

#### Memory Projection

Memory projection is crucial when training ultra-large models. Without careful analysis, you can waste significant time adjusting model architecture or distributed training strategies just to fit the model in GPU memory.

We simulated distributed training of 1T and 2T parameter models on a 1024-GPU cluster, breaking down memory footprint across: model parameters, gradients, activations, optimizer states, and main param/grad used in mixed precision training.

Key finding: Unlike smaller models, ultra-large models have memory consumption dominated by activations.

1T Model, 768 GPUs – Memory Usage Analysis

Key observations:

- Activations are the largest memory consumer

o Enabling CP2 (context parallelism) reduces activation memory by about half, saving  $ \sim $76GB per GPU

o However, aggressive checkpointing may hurt performance

• Increasing EP (8→16) doesn't significantly lower memory but adds all-to-all communication time

- Raising PP (24→48) doesn't substantially reduce memory; instead, it increases pipeline bubbles and activation memory

Conclusions:

• MI300X optimal config: PP24 EP8 CP2

- MI355X optimal config: PP24 EP8 (no checkpointing needed)

As shown in Figure 8 below, we present a detailed memory usage breakdown for the 1T model across different parallelism configurations on 768 GPUs. The chart shows memory consumption categorized by model parameters, gradients, activations, optimizer states, and mixed precision training overhead. This analysis clearly demonstrates that activations dominate memory usage and that context parallelism (CP2) provides the most effective memory savings:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3630d32f-694b-4aaa-ae9a-f70faf77f804/markdown_4/imgs/img_in_chart_box_127_606_1100_1170.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A03Z%2F-1%2F%2Ff5b57e4827b44aa7a5a643c37c35f2403d1d0a464777d2701cf7cdb1fa67fff1" alt="Image" width="81%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8: 1T model memory projection showing memory usage breakdown across different parallelism configurations on 768 GPUs</div> </div>


2T Model, 768 GPUs – Memory Usage Analysis

Key observations:

##### • Activations again dominate memory usage

o Enabling CD2 halves activation memory saving ~131GB per GPI

• With CP2, EP8 doesn't fit on MI300X but works on MI355X

• Increasing EP (8→16) doesn't reduce memory, only adds all-to-all communication time

• Increasing PP (24→48) doesn't help with memory, but increases pipeline bubbles and activation memory

Conclusions:

• MI300X optimal config: PP24 EP16 CP2

• MI355X optimal config: PP24 EP8 CP2 (benefits from larger DP sizes)

As shown in Figure 9 below, we present a detailed memory usage breakdown for the 2T model across different parallelism configurations on 768 GPUs. Similar to the 1T model, the chart categorizes memory consumption by model parameters, gradients, activations, optimizer states, and mixed precision training overhead. The analysis demonstrates that activations remain the primary memory consumer, and context parallelism (CP2) continues to provide substantial memory savings even at this larger scale:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a4d2773-6b79-4f9b-a559-71771c0257cf/markdown_0/imgs/img_in_chart_box_128_694_1106_1190.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A11Z%2F-1%2F%2F2eff201b38a0194edf63590a13bd506e3661cc59552a13b37e0aaf1e1b8c19a1" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9: 2T model memory projection showing memory usage breakdown across different parallelism configurations on 768 GPUs</div> </div>


#### Pipeline Bubble Projection and Insights

When scaling to many machines, the global batch size is often constrained, meaning iteration contains fewer microbatches (lower gradient accumulation, or GA). In pip.....

Solution: Interleaved pipeline parallelism (Interleaved PP) significantly reduces bubbles and maintains efficiency.

Example calculation:

Suppose we have 64 nodes with the configuration: PP=16, EP=8, global tokens=2M, microbatch size=1.

Effective GA:

 $$ GA=\frac{2M\ \mathrm{tokens}}{4096\ \mathrm{seq}}\div\left(\frac{64\times8}{16}\right)\div1=16 $$ 

With vanilla pipeline parallelism (VPP=1), bubble ratio:

 $$ \text{bubble ratio}=\frac{PP-1}{PP-1+GA\times VPP}=\frac{16-1}{16-1+16\times1}\approx48.43\% $$ 

With interleaved pipeline (VPP=6), bubble ratio:

 $$ \text{bubble ratio}=\frac{15}{15+16\times6}\approx13.51\% $$ 

This is a substantial reduction. We verified these calculations on a 64-node setup, and measured bubble ratios that closely matched the theoretical estimates. As shown in Figure 10 below, the chart compares the measured pipeline bubble ratios for different Virtual Pipeline Parallelism (VPP) configurations against the theoretical predictions. The results demonstrate excellent agreement between theory and practice, confirming that interleaved pipeline parallelism effectively reduces bubble overhead:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a4d2773-6b79-4f9b-a559-71771c0257cf/markdown_2/imgs/img_in_chart_box_128_61_1107_514.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A13Z%2F-1%2F%2F6c9a773e262a3a5a461f6230ee049450472d733cb4cac21fb89fe20e2c64ce91" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10: Pipeline bubble ratio comparison between theoretical and measured values for different VPP configurations on 64-node setup</div> </div>


Summary: Interleaved pipeline parallelism (VPP) effectively mitigates pipeline bubble overheads at large scales, preserving computational efficiency for ultra-scale training.

#### Optimizing Inter-Node Token Dispatch and Combine

In our studies, as EP (Expert Parallelism) increases, training scalability degrades rapidly. Through detailed profiling, we discovered that all-to-all communication accounts for 25%–30% of total training time.

Solution: DeepEP optimization significantly improves communication efficiency and ensures good EP scaling performance.

Experiment: 2T model on 1024 MI300X GPUs, comparing AllToAll vs. DeepEP across different EP sizes.

Results:

• As EP increases, AllToAll performance drops sharply

• DeepEP demonstrates much better scalability and maintains nearly flat performance

• End-to-end, DeepEP delivers  $ 1.05 \times $ to  $ 7.66 \times $ speedup over AllToAll

<div style="text-align: center;"><div style="text-align: center;">Figure 11 below presents a detailed time breakdown comparison between AllToAll  $ \underline{\text{Skip to main content}} $</div> </div>


the 2T model with 1024 MI300X GPUs. The chart illustrates how DeepEP significantly reduces communication overhead as EP scales, maintaining more consistent performance compared to the traditional AllToAll approach:

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a4d2773-6b79-4f9b-a559-71771c0257cf/markdown_3/imgs/img_in_chart_box_131_208_1108_639.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A14Z%2F-1%2F%2F9188bf5203ddd6ecc71d78072e53d4b17cc130dbdfc8606fc24f7f0434a47d3f" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 11: Time breakdown comparing AllToAll vs DeepEP communication strategies showing reduced communication overhead with DeepEP</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12 below demonstrates the end-to-end scalability of DeepEP across different EP configurations. The chart shows how DeepEP maintains strong performance scaling as Expert Parallelism increases, in stark contrast to AllToAll communication which degrades significantly:</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//4a4d2773-6b79-4f9b-a559-71771c0257cf/markdown_4/imgs/img_in_chart_box_137_72_1108_671.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A14Z%2F-1%2F%2F65dd41925f37d6ec478ef6b757547696b2d7fa19e8f1a35706080784290de56e" alt="Image" width="81%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 12: End-to-end EP scaling comparison demonstrating DeepEP's superior scalability across different Expert Parallelism configurations</div> </div>


#### Other MoE Optimizations

1F1B A2A Overlap: In ultra-large models, One-Forward-One-Backward overlapping further hides communication overhead and improves throughput. By interleaving forward and backward passes, communication and computation proceed concurrently, reducing idle time. More details and corresponding experiments of popular LLMs like DeepSeek-V3 will be published in a tech blog soon.

Fine-grained PP Partition Adjustment: Carefully tuning pipeline parallel (PP) splits enables more balanced workload distribution, minimizing pipeline bubbles and waiting time between stages for smoother execution.

Selective Recomputation: Only specific pipeline stages perform recomputation rather than having every virtual pipeline parallel (VPP) stage recompute identical layers, reducing redundant work and boosting performance.

## Summary

This blog summarizes best practices for training MoE models on AMD GPUs. It covers a range of optimization strategies that can be applied during MoE training, including communication and pipeline parallelism improvements. Comprehensive performance analysis and benchmarking are provided for both common MoE models and two ultra-large models exceeding 1 trillion parameters. These practical guidelines are informed by real experimental results, ensuring their effectiveness in real-world scenarios. We believe these insights can help users achieve optimal performance when training MoE models on AMD GPU platforms.

## Acknowledgments

We would like to express our sincere gratitude to the following teams and individuals for their invaluable contributions and collaboration, their expertise and support have been instrumental in advancing the progress of this project.

composable_kernel(CK) Team: Thomas Ning, Sami Remes, Shyh-Chyi Lin, Aviral Goel

aiter Team: Curlas Huang, Shengnan Xu, Jim Guo, Dan Yao

AIG-Models Team: Arthur Huang, Dong Li

ROCm/DeepEP Team: Amir Akbarzadeh, Li Li

rocSHMEM Team: Aurelien Bouteiller, Edgar Gabriel

mori Team: Di Tian, Yutong Wu

## References

a.  $ \underline{\text{AMD Instinct™ MI355X GPUs}} $: Official product page for the AMD MI355X accelerator cards used in all experiments in this guide.

b.  $ \underline{\text{Megatron-LM}} $: Widely used framework for large-scale Transformer model training and MoE implementation, serving as a benchmark and comparison baseline.

c DeenSeek Huanina Face Model Definitions: Pretrained DeenSeek models and associated

Skip to main content

### Endnotes

##### [1] Test Environment

DeepSeek-V2-Lite pretraining throughput (tokens/second/GPU) was tested with BF16 precision on a single MI355X node with a maximum sequence length of 4096 tokens. Server manufacturers may vary configurations, which can yield different results. Performance may also vary based on the use of the latest drivers and optimizations.

AMD system configuration:

• Dual AMD EPYC 9575F 64-core processor

• 8× AMD Instinct MI355X GPUs

• 2 NUMA nodes per socket

• Host OS: Ubuntu 22.04.5 LTS with Linux kernel 6.8.0-87-generic

• Host GPU driver: ROCm 7.1 + amdgpu 6.16.6

VBIOS version: 00156977

• PyTorch 2.9.0

• AMD ROCm 7.1.0 software

##### [2] Test Environment

DeepSeek-V2 pretraining throughput (tokens/second/GPU) was tested with BF16 precision on 4 MI355X nodes (32 GPUs total) using a maximum sequence length of 4096 tokens. Server manufacturers may vary configurations, which can yield different results. Performance may also vary based on the use of the latest drivers and optimizations.

AMD system configuration:

• Dual AMD EPYC 9575F 64-core processor

32× AMD Instinct MI355X GPUs

• 2 NUMA nodes per socket

• Host OS: Ubuntu 22.04.5 LTS with Linux kernel 6.8.0-87-generic

• Host GPU driver: ROCm 7.1 + amdgpu 6.16.6

• PyTorch 2.9.0

• AMD ROCm 7.1.0 software

### Disclaimers

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.

## 7 reactions

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//11c64439-5db7-42e5-afbf-7a8c204382f7/markdown_2/imgs/img_in_image_box_522_626_716_666.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-21T06%3A02%3A04Z%2F-1%2F%2F890945ea781196897cf1475846c9f0562d631e4d1a5805808e4e5d990db3da80" alt="Image" width="16%" /></div>


 $ \underline{\text{0 comments}} $ - powered by g $ \underline{\text{iscus}} $

Terms and Conditions

Privacy

Trademarks

Supply Chain Transparency

Fair and Open Competition

UK Tax Strategy

Cookie Policy

Cookie Settings

© 2025 Advanced Micro Devices, Inc

