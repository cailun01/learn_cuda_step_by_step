# mKernel: Fast Multi-GPU, Multi-Node Fused Kernels

## nKernel

By: Ziming Mao, and the UCCL team

Date: May 25, 2026

##### TL;DR

mKernel is a collection of fast multi-GPU, multi-node fused kernels that enable intra-node communication, inter-node RDMA, and compute inside a single persistent kernel.

Code: github.com/uccl-project/mKernel

### Host-driven GPU communication is increasingly the bottleneck.

AI training and serving are limited by GPU communication. In production, communication can consume 43.6% of the forward pass and 32% of end-to-end training time on GPUs [1], and inter-device communication can account for up to 47% of total execution time across popular MoE models and frameworks [2].

The traditional approach is host-driven: the CPU runs the control path, calls into a library (NCCL/NVSHMEM), and the library issues the collective. It increasingly does not align with modern AI workloads for two reasons:

1. CPU-mediated control creates more visible pipeline bubbles as GPUs get faster. Accelerators are getting faster, but not the CPU. Rack-scale GPU systems now expose hundreds of PFLOP/s to exaFLOP/s-class compute: a GB300 NVL72 rack integrates 72 Blackwell Ultra GPUs and 36 Grace CPUs, delivering 720 PFLOP/s FP8/FP6, 1.44 EFLOP/s FP4 Tensor Core performance, and 130 TB/s of all-to-all intra-rack NVLink bandwidth [4]. At these speeds, even microsecond-scale host orchestration overhead — a cudaLaunchKernel, a CPU-side "all writes done" check, an inter-stream event — shows up directly as pipeline bubbles.

2. Fine-grained overlap is needed to maximize performance. Host-driven systems overlap by launching compute and communication kernels on separate streams, but their decisions are still made at coarse kernel boundaries — leaving more finer-grained overlap on the table.

The natural answer is GPU-driven communication: let the GPU itself trigger fine-grained transfers, where communication is fused into the same kernel as the compute. However, most existing fused kernel libraries operate under a single node, if not, a single GPU.

mKernel is our attempt at the missing piece: GPU-driven, fused kernels that deliver fine-grained compute–communication overlap across both intra-node NVLink and inter-node RDMA, while staying portable across various networking backends (ConnectX-7, AWS EFA, and more on the way).

##### What mKernel does

mKernel is a small, focused library of persistent CUDA kernels — each of which fuses intra-node NVLink communication, inter-node RDMA, and dense compute into a single kernel.

- Multi-GPU + multi-node, in one kernel. Intra-node NVLink and inter-node RDMA both live inside the same persistent kernel.

Fine-grained intra-kernel overlap. Compute and communication overlap at tile/chunk granularity, covering both the intra-node and inter-node GPU communication.

Persistent kernel with SM specialization. CTAs self-assign roles, such as compute, intra-comm, inter-send, inter-reduce. The split (e.g. number of SMs dedicated to each role) is tunable per shape.

- GPU-driven networking, built on libibverbs. mKernel uses GPU-initiated RDMA writes without depending on NCCL or NVSHMEM. We find that writing the communication backend from scratch is helpful to maximize performance as well as cater to heterogenous networking devices.

#### The five fused kernels



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Kernels</td><td style='text-align: center; word-wrap: break-word;'>What it fuses</td><td style='text-align: center; word-wrap: break-word;'>Description</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AllGather + GEMM</td><td style='text-align: center; word-wrap: break-word;'>AllGather  $ \rightarrow $ GEMM</td><td style='text-align: center; word-wrap: break-word;'>Each rank holds a shard of A. While ranks gather peers' shards over NVLink/RDMA, the local GEMM consumes tiles as soon as they arrive.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GEMM + AllReduce</td><td style='text-align: center; word-wrap: break-word;'>GEMM  $ \rightarrow $ AllReduce</td><td style='text-align: center; word-wrap: break-word;'>Computes C = A @ B and reduces partial outputs across all ranks in one launch.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MoE Dispatch + GEMM</td><td style='text-align: center; word-wrap: break-word;'>All-to-All dispatch  $ \rightarrow $ grouped GEMM</td><td style='text-align: center; word-wrap: break-word;'>Routes MoE tokens to their expert ranks (intra-node NVLink + inter-node all-to-all) and runs the per-expert</td></tr><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>grouped GEMM in the same kernel.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ring Attention</td><td style='text-align: center; word-wrap: break-word;'>Ring KV exchange  $ \rightarrow $ FlashAttention</td><td style='text-align: center; word-wrap: break-word;'>Sequence-parallel attention across ranks: each step rotates a KV chunk around the ring while the local FlashAttention consumes the previously-received chunk.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GEMM + ReduceScatter</td><td style='text-align: center; word-wrap: break-word;'>GEMM  $ \rightarrow $ ReduceScatter</td><td style='text-align: center; word-wrap: break-word;'>Computes  $ C = A @ B $ and reduce-scatters the output across ranks. Each output tile is reduced and forwarded to its owning rank as soon as it's produced</td></tr></table>





#### Evaluation setup

We evaluate mKernel on two 2-node  $ \times $ 8-H200 clusters that differ only in the internode fabric (CX7, EFA).



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Testbed</td><td style='text-align: center; word-wrap: break-word;'>Nodes  $ \times $ GPUs</td><td style='text-align: center; word-wrap: break-word;'>Intra-node</td><td style='text-align: center; word-wrap: break-word;'>Inter-node transport</td><td style='text-align: center; word-wrap: break-word;'>NIC</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>AWS EFA</td><td style='text-align: center; word-wrap: break-word;'>2  $ \times $ 8 H200</td><td style='text-align: center; word-wrap: break-word;'>NVLink</td><td style='text-align: center; word-wrap: break-word;'>AWS EFA / SRD</td><td style='text-align: center; word-wrap: break-word;'>16  $ \times $ 200 Gb/s EFA per node</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>ConnectX-7</td><td style='text-align: center; word-wrap: break-word;'>2  $ \times $ 8 H200</td><td style='text-align: center; word-wrap: break-word;'>NVLink</td><td style='text-align: center; word-wrap: break-word;'>InfiniBand</td><td style='text-align: center; word-wrap: break-word;'>8  $ \times $ 400 Gb/s NVIDIA ConnectX-7 per node</td></tr></table>

mKernel is benchmarked against several baselines for each workload, including: NCCL, Triton-distributed, Flux, Mercury, MagiAttention, Transformer-Engine, and ring-flash-attention. We are still doing further benchmarking on larger scale.

##### Results on AWS EFA

<div style="text-align: center;"><div style="text-align: center;">AllGather + GEMM, 2 nodes x 8 H200 EFA (world=16, N=M/16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c6b7e3e9-9fff-4e52-b202-fd5226316b23/markdown_4/imgs/img_in_chart_box_102_73_1088_628.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A11Z%2F-1%2F%2F85c1c863d5f0f15010a107fd3ee37cedde3f608c1c327edf315c2b9b4ab829d3" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">AllGather + GEMM</div> </div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + AllReduce, 2 nodes x 8 H200 EFA (world=16, K=M/16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//c6b7e3e9-9fff-4e52-b202-fd5226316b23/markdown_4/imgs/img_in_chart_box_102_777_1088_1332.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A11Z%2F-1%2F%2F0be2a1e0af91dca2bccac31029bf5153ac451a5afbef60ebd9e3dc9500da4110" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + AllReduce</div> </div>


<div style="text-align: center;"><div style="text-align: center;">MoE Dispatch + GEMM, 2 nodes x 8 H200 EFA (world=16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_0/imgs/img_in_chart_box_102_82_1086_589.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A10Z%2F-1%2F%2F7842d52f69bc224466452cd712f2faaacadc7c80538afe19baceb568e584e45c" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">MoE Dispatch + GEMM</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Ring Attention, 2 nodes x 8 H200 EFA (world=16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_0/imgs/img_in_chart_box_101_786_1086_1309.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A10Z%2F-1%2F%2Fb1f3a6ab9959749b08bd3e30ab4f685075a17911082b9b221f4d0187f8d57238" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Ring Attention</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_1/imgs/img_in_chart_box_102_67_1087_635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A11Z%2F-1%2F%2F36be4f5a90b26715bddaada417ade56fda95b5ddebe8016fd417b112d98e6d4d" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + ReduceScatter</div> </div>


##### Results on ConnectX-7

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_1/imgs/img_in_chart_box_98_890_1088_1499.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A11Z%2F-1%2F%2Fd19384d82ca723ba5d41ff8479a3d8d878036be12be9c0974ae4e6216c2d94ea" alt="Image" width="83%" /></div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + AllReduce</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Ring Attention, 2 nodes x 8 H200, CX7 (world=16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_2/imgs/img_in_chart_box_102_90_1087_635.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A12Z%2F-1%2F%2F8dc7a2507ec9ce5471e0ee4db639088633eb798e4527c88d3045184205eb5a0f" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Total sequence length (B=4, H=16, D=128, non-causal)</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Ring Attention</div> </div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + ReduceScatter, 2 nodes x 8 H200, CX7 (world=16, K=N/16)</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_2/imgs/img_in_chart_box_102_784_1087_1355.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A12Z%2F-1%2F%2F5e1080271db1811296b5a59bbb12f3b93060b73782407ea189d11cde15e9ea54" alt="Image" width="82%" /></div>


<div style="text-align: center;"><div style="text-align: center;">GEMM + ReduceScatter</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_3/imgs/img_in_chart_box_102_70_1088_715.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A12Z%2F-1%2F%2Fc85a2757dced066eafbb28dea5f2bd206acf15c8121d575f6867213d525e552a" alt="Image" width="82%" /></div>


#### Roadmap

Fused, GPU-driven multi-node kernels (AG+GEMM, GEMM+AR, dispatch+GEMM, ring attention, GEMM+RS).

✓ ConnectX-7 and AWS EFA backends.

- Full support for heterogeneous accelerators and NICs, with topology-aware accelerator/NIC discovery, placement, and routing.

- Inter-node megakernels: collapsing several fused steps into a single megakernel that spans an entire transformer layer.

Blackwell GPU support.

## References

1. Chao Jin et al. MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production. EuroSys, 2026.

2. Shulai Zhang et al. Comet: Fine-grained Computation-communication Overlapping for Mixture-of-Experts. MLSys, 2025.

3. Google Cloud. TPU7x (Ironwood). Google Cloud Documentation, 2026.

4. Microsoft Azure. ND GB300-v6 Sizes Series. Azure Virtual Machines Documentation, 2026.

Fused Kernels RDMA

Publish on 2026-05-25

Enjoy the blog? Give UCCL a star Stars 1.4k

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_4/imgs/img_in_image_box_93_416_1098_608.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A13Z%2F-1%2F%2F52f3f2b99bb800b2f1bd3eb5d5c9160ff120334132bf06453c53029c6c745abd" alt="Image" width="84%" /></div>


MRC SRv6 SRD Multi-plane UCCL-Tran 2026-05-26

Reading OpenAI's MRC Through a UCCL Lens

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//3412a9e1-125b-4ecb-8e8c-c01075a69e52/markdown_4/imgs/img_in_image_box_90_871_1099_1040.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A13Z%2F-1%2F%2F54892da067e6b4b7dc00ea923791ec5362dea76d86466cd6fa62d96c43cee6d4" alt="Image" width="84%" /></div>


LLM Training Fault Tolerance Systems OSDI 2026-05-18

When Your AI Training Cluster Crashes at 3 AM: How TrainMover Cuts Recovery Time to 20 Seconds

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//6748625e-0ef1-4297-b5d8-8f461140a1b1/markdown_0/imgs/img_in_image_box_134_141_1099_848.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-31T08%3A26%3A08Z%2F-1%2F%2F2b9f29a266df0ce3e3d55fda01450a1e4b4a8ea9cabb50acdc71e37ad524d5f5" alt="Image" width="81%" /></div>


RDMA EFA 2026-04-13

A Practitioner Guide to AWS EFA Programming

UCCL © 2026

UC Berkeley Sky Lab UC Davis ArtSy Lab

