# Markdowns 索引

本目录收集 OCR / 整理后的 Markdown 文档。每条含**关键字**列，可用编辑器全局搜索关键字定位文档。

- 文档总数：**75**
- [Papers](#papers)：60 篇
- [Reports](#reports)：8 篇
- [Blog](#blog)：7 篇

## 如何使用关键字

- 在下表「关键字」列填写或修改标签，多个关键字用 ` / ` 分隔。
- 尚未标注的条目显示为 `—`，可直接改成你的标签。
- 在 Cursor / VS Code 中对 `README.md` 搜索关键字（如 `MoE`、`Pipeline`）即可筛选相关文档。

### 当前关键字一览（可点击搜索）

- `Training`（30）
- `GPU Kernel`（17）
- `Hardware`（17）
- `MoE`（17）
- `Communication`（13）
- `Pipeline Parallelism`（9）
- `Attention`（8）
- `Debugging/Profiling`（5）
- `FP8/Quantization`（5）
- `FlashAttention`（4）
- `Memory`（4）
- `Transformer`（4）
- `DeepSeek`（3）
- `Tensor Parallelism`（3）
- `Inference`（2）
- `Muon Optimizer`（2）
- `NCCL`（2）
- `Data Parallelism`（1）
- `Data Pipeline`（1）
- `Kimi`（1）
- `Mamba`（1）
- `NVSHMEM`（1）
- `Nemotron`（1）
- `RL`（1）

## Papers

| 文档 | 关键字 |
| --- | --- |
| [BPIPE-Memory-Balanced Pipeline Parallelism for Training Large Language Models](papers/BPIPE-Memory-Balanced%20Pipeline%20Parallelism%20for%20Training%20Large%20Language%20Models.pdf_by_PaddleOCR-VL-1.6.md) | `Pipeline Parallelism` / `Memory` / `Training` |
| [CODA-Rewriting Transformer Blocks as GEMM-Epilogue Programs](papers/CODA-Rewriting%20Transformer%20Blocks%20as%20GEMM-Epilogue%20Programs.pdf_by_PaddleOCR-VL-1.6.md) | `GPU Kernel` / `Transformer` |
| [Comet_Fine-grained Computation-communication Overlapping for Mixture-of-Experts](papers/Comet_Fine-grained%20Computation-communication%20Overlapping%20for%20Mixture-of-Experts.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Communication` |
| [Demystifying NCCL-An In-depth Analysis of GPU Communication Protocols and Algorithms](papers/Demystifying%20NCCL-An%20In-depth%20Analysis%20of%20GPU%20Communication%20Protocols%20and%20Algorithms.pdf_by_PaddleOCR-VL-1.6.md) | `NCCL` / `Communication` / `Hardware` |
| [Demystifying NVSHMEM_A System-Level Analysis on Symmetric Memory and Device-Initiated Operations in GPU Communication](papers/Demystifying%20NVSHMEM_A%20System-Level%20Analysis%20on%20Symmetric%20Memory%20and%20Device-Initiated%20Operations%20in%20GPU%20Communication.pdf_by_PaddleOCR-VL-1.6.md) | `NVSHMEM` / `Communication` / `Hardware` |
| [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](papers/Efficient%20Large-Scale%20Language%20Model%20Training%20on%20GPU%20Clusters%20Using%20Megatron-LM.pdf_by_PaddleOCR-VL-1.5.md) | `Tensor Parallelism` / `Training` / `Hardware` |
| [Eliminating Hidden Serialization in Multi-Node Megakernel Communication](papers/Eliminating%20Hidden%20Serialization%20in%20Multi-Node%20Megakernel%20Communication.pdf_by_PaddleOCR-VL-1.6.md) | `Communication` / `GPU Kernel` |
| [Eliminating Multi-GPU Performance Taxes-A Systems Approach to Efficient Distributed LLMs](papers/Eliminating%20Multi-GPU%20Performance%20Taxes-A%20Systems%20Approach%20to%20Efficient%20Distributed%20LLMs.pdf_by_PaddleOCR-VL-1.6.md) | `Hardware` |
| [EVT-Accelerating deep learning training with epilogue visitor tree](papers/EVT-Accelerating%20deep%20learning%20training%20with%20epilogue%20visitor%20tree.pdf_by_PaddleOCR-VL-1.6.md) | `GPU Kernel` / `Training` |
| [FlashAttention-2-Faster Attention with Better Parallelism and Work Partitionin](papers/FlashAttention-2-Faster%20Attention%20with%20Better%20Parallelism%20and%20Work%20Partitionin.pdf_by_PaddleOCR-VL-1.5.md) | `FlashAttention` / `Attention` |
| [FlashAttention-3_Fast and Accurate Attention with Asynchrony and Low-precision](papers/FlashAttention-3_Fast%20and%20Accurate%20Attention%20with%20Asynchrony%20and%20Low-precision.pdf_by_PaddleOCR-VL-1.5.md) | `FlashAttention` / `FP8/Quantization` / `Attention` |
| [FlashAttention-4- Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](papers/FlashAttention-4-%20Algorithm%20and%20Kernel%20Pipelining%20Co-Design%20for%20Asymmetric%20Hardware%20Scaling.pdf_by_PaddleOCR-VL-1.5.md) | `FlashAttention` / `Attention` / `GPU Kernel` |
| [FlashAttention-T_Towards Fully Tensorized Attention by Exploiting Tensor–Vector Parallelism](papers/FlashAttention-T_Towards%20Fully%20Tensorized%20Attention%20by%20Exploiting%20Tensor%E2%80%93Vector%20Parallelism.pdf_by_PaddleOCR-VL-1.5.md) | `FlashAttention` / `Attention` |
| [FlashMoE-Fast Distributed MoE in a Single Kernel](papers/FlashMoE-Fast%20Distributed%20MoE%20in%20a%20Single%20Kernel.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `GPU Kernel` |
| [FlashOverlap-A Lightweight Design for Efficiently Overlapping Communication and Computation](papers/FlashOverlap-A%20Lightweight%20Design%20for%20Efficiently%20Overlapping%20Communication%20and%20Computation.pdf_by_PaddleOCR-VL-1.6.md) | `Communication` |
| [FLUX-Fast Software-based Communication Overlap On GPUs Through Kernel Fusion](papers/FLUX-Fast%20Software-based%20Communication%20Overlap%20On%20GPUs%20Through%20Kernel%20Fusion.pdf_by_PaddleOCR-VL-1.6.md) | `Communication` / `GPU Kernel` / `Hardware` |
| [FUSCO_High-Performance Distributed Data Shuffling via Transformation-Communication Fusion](papers/FUSCO_High-Performance%20Distributed%20Data%20Shuffling%20via%20Transformation-Communication%20Fusion.pdf_by_PaddleOCR-VL-1.5.md) | `Communication` / `GPU Kernel` |
| [Gated Attention for Large Language Models- Non-linearity, Sparsity, and Attention-Sink-Free](papers/Gated%20Attention%20for%20Large%20Language%20Models-%20Non-linearity%2C%20Sparsity%2C%20and%20Attention-Sink-Free.pdf_by_PaddleOCR-VL-1.5.md) | `Attention` |
| [GPipe-Easy Scaling with Micro-Batch Pipeline Parallelism](papers/GPipe-Easy%20Scaling%20with%20Micro-Batch%20Pipeline%20Parallelism.pdf_by_PaddleOCR-VL-1.5.md) | `Pipeline Parallelism` |
| [Graphene-An IR for Optimized Tensor Computations on GPUs](papers/Graphene-An%20IR%20for%20Optimized%20Tensor%20Computations%20on%20GPUs.pdf_by_PaddleOCR-VL-1.5.md) | `GPU Kernel` / `Hardware` |
| [LatentMoE-Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](papers/LatentMoE-Toward%20Optimal%20Accuracy%20per%20FLOP%20and%20Parameter%20in%20Mixture%20of%20Experts%20.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` |
| [MagiAttention-A Distributed Attention Towards Linear Scalability for Ultra-Long Context, Heterogeneous Mask Training](papers/MagiAttention-A%20Distributed%20Attention%20Towards%20Linear%20Scalability%20for%20Ultra-Long%20Context%2C%20Heterogeneous%20Mask%20Training.pdf_by_PaddleOCR-VL-1.5.md) | `Attention` / `Training` |
| [MegaScale-MoE_Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production](papers/MegaScale-MoE_Large-Scale%20Communication-Efficient%20Training%20of%20Mixture-of-Experts%20Models%20in%20Production.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` / `Communication` / `Training` |
| [Megatron-LM- Training Multi-Billion Parameter Language Models Using Model Parallelism](papers/Megatron-LM-%20Training%20Multi-Billion%20Parameter%20Language%20Models%20Using%20Model%20Parallelism.pdf_by_PaddleOCR-VL-1.5.md) | `Tensor Parallelism` / `Training` |
| [Memory-Efficient Pipeline-Parallel DNN Training](papers/Memory-Efficient%20Pipeline-Parallel%20DNN%20Training.pdf_by_PaddleOCR-VL-1.5.md) | `Pipeline Parallelism` / `Memory` / `Training` |
| [MiniMax Sparse Attention](papers/MiniMax%20Sparse%20Attention.pdf_by_PaddleOCR-VL-1.6.md) | `Attention` |
| [mKernel_ Fast Multi-GPU, Multi-Node Fused Kernels](papers/mKernel_%20Fast%20Multi-GPU%2C%20Multi-Node%20Fused%20Kernels.pdf_by_PaddleOCR-VL-1.6.md) | `GPU Kernel` / `Hardware` |
| [MoEBlaze-Breaking the Memory Wall for Efficient MoE Training on Modern GPUs](papers/MoEBlaze-Breaking%20the%20Memory%20Wall%20for%20Efficient%20MoE%20Training%20on%20Modern%20GPUs.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` / `Memory` / `Training` / `Hardware` |
| [MUON IS SCALABLE FOR LLM TRAINING](papers/MUON%20IS%20SCALABLE%20FOR%20LLM%20TRAINING.pdf_by_PaddleOCR-VL-1.5.md) | `Muon Optimizer` / `Training` |
| [Muon_An optimizer for hidden layers in neural networks_Keller Jordan blog](papers/Muon_An%20optimizer%20for%20hidden%20layers%20in%20neural%20networks_Keller%20Jordan%20blog.pdf_by_PaddleOCR-VL-1.5.md) | `Muon Optimizer` |
| [NCCL EP-Towards a Unified Expert Parallel Communication API for NCCL](papers/NCCL%20EP-Towards%20a%20Unified%20Expert%20Parallel%20Communication%20API%20for%20NCCL.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `NCCL` / `Communication` |
| [Neutrino_Fine-grained GPU Kernel Profiling via Programmable Probing](papers/Neutrino_Fine-grained%20GPU%20Kernel%20Profiling%20via%20Programmable%20Probing.pdf_by_PaddleOCR-VL-1.5.md) | `GPU Kernel` / `Hardware` / `Debugging/Profiling` |
| [OpGuard-Bitwise Alignment for Precise and General Debugging of Production LLM Training](papers/OpGuard-Bitwise%20Alignment%20for%20Precise%20and%20General%20Debugging%20of%20Production%20LLM%20Training.pdf_by_PaddleOCR-VL-1.6.md) | `Training` / `Debugging/Profiling` |
| [ParallelKittens-Systematic and Practical Simplification of Multi-GPU AI Kernels](papers/ParallelKittens-Systematic%20and%20Practical%20Simplification%20of%20Multi-GPU%20AI%20Kernels.pdf_by_PaddleOCR-VL-1.6.md) | `GPU Kernel` / `Hardware` |
| [PipeDream-Generalized Pipeline Parallelism for DNN Training](papers/PipeDream-Generalized%20Pipeline%20Parallelism%20for%20DNN%20Training.pdf_by_PaddleOCR-VL-1.5.md) | `Pipeline Parallelism` / `Training` |
| [Pipeline Parallelism with Controllable Memory](papers/Pipeline%20Parallelism%20with%20Controllable%20Memory.pdf_by_PaddleOCR-VL-1.6.md) | `Pipeline Parallelism` |
| [PithTrain-A Compact and Agent-Native MoE Training System](papers/PithTrain-A%20Compact%20and%20Agent-Native%20MoE%20Training%20System.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Training` |
| [Pretraining Large Language Models with NVFP4](papers/Pretraining%20Large%20Language%20Models%20with%20NVFP4.pdf_by_PaddleOCR-VL-1.6.md) | `Training` |
| [PyTorch Distributed-Experiences on Accelerating Data Parallel Training](papers/PyTorch%20Distributed-Experiences%20on%20Accelerating%20Data%20Parallel%20Training.pdf_by_PaddleOCR-VL-1.5.md) | `Data Parallelism` / `Training` |
| [Recipes for Pre-training LLMs with MXFP8](papers/Recipes%20for%20Pre-training%20LLMs%20with%20MXFP8.pdf_by_PaddleOCR-VL-1.6.md) | `FP8/Quantization` / `Training` |
| [Reducing Activation Recomputation in Large Transformer Models](papers/Reducing%20Activation%20Recomputation%20in%20Large%20Transformer%20Models.pdf_by_PaddleOCR-VL-1.5.md) | `Memory` / `Transformer` |
| [RobustRL_Role-Based Fault Tolerance System for RL Post-Training](papers/RobustRL_Role-Based%20Fault%20Tolerance%20System%20for%20RL%20Post-Training.pdf_by_PaddleOCR-VL-1.6.md) | `Training` |
| [Safeguarding LLM Training at Scale-Online SDC Detection and Insights from 35 Million GPU Hours](papers/Safeguarding%20LLM%20Training%20at%20Scale-Online%20SDC%20Detection%20and%20Insights%20from%2035%20Million%20GPU%20Hours.pdf_by_PaddleOCR-VL-1.6.md) | `Training` / `Hardware` / `Debugging/Profiling` |
| [Scalable Training of Mixture-of-Experts Models with Megatron Core](papers/Scalable%20Training%20of%20Mixture-of-Experts%20Models%20with%20Megatron%20Core.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` / `Tensor Parallelism` / `Training` |
| [Scaling Llama 3 Training with Efficient Parallelism Strategies](papers/Scaling%20Llama%203%20Training%20with%20Efficient%20Parallelism%20Strategies.pdf_by_PaddleOCR-VL-1.5.md) | `Training` |
| [SDCs in the Wild-Characterizing and Diagnosing SDC-Defective GPUs in Production LLM Training](papers/SDCs%20in%20the%20Wild-Characterizing%20and%20Diagnosing%20SDC-Defective%20GPUs%20in%20Production%20LLM%20Training.pdf_by_PaddleOCR-VL-1.6.md) | `Training` / `Hardware` / `Debugging/Profiling` |
| [SonicMoE-Accelerating MoE with IO and Tile-aware Optimizations](papers/SonicMoE-Accelerating%20MoE%20with%20IO%20and%20Tile-aware%20Optimizations.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` |
| [SonicMoE-blackwell](papers/SonicMoE-blackwell.md) | `MoE` / `Hardware` |
| [Speeding Up Expert Parallelism By Replacing All-To-All By All-Gather And Reduce-Scatter Collectives](papers/Speeding%20Up%20Expert%20Parallelism%20By%20Replacing%20All-To-All%20By%20All-Gather%20And%20Reduce-Scatter%20Collectives.pdf_by_PaddleOCR-VL-1.5.md) | `MoE` / `Communication` |
| [Switch Transformers-Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](papers/Switch%20Transformers-Scaling%20to%20Trillion%20Parameter%20Models%20with%20Simple%20and%20Efficient%20Sparsity.pdf_by_PaddleOCR-VL-1.5.md) | `Transformer` |
| [Syncopate_Efficient Multi-GPU AI Kernels via Automatic Chunk-Centric Compute-Communication Overlap](papers/Syncopate_Efficient%20Multi-GPU%20AI%20Kernels%20via%20Automatic%20Chunk-Centric%20Compute-Communication%20Overlap.pdf_by_PaddleOCR-VL-1.6.md) | `Communication` / `GPU Kernel` / `Hardware` |
| [Teaching The Old Dog New Tricks-Building Efficient Data Pipelines for Large-Scale LLM Pre-training](papers/Teaching%20The%20Old%20Dog%20New%20Tricks-Building%20Efficient%20Data%20Pipelines%20for%20Large-Scale%20LLM%20Pre-training.pdf_by_PaddleOCR-VL-1.6.md) | `Pipeline Parallelism` / `Training` / `Data Pipeline` |
| [Tessera-A Holistic Pipeline Parallelism Framework for Trillion-Parameter Heterogeneous MoE Training](papers/Tessera-A%20Holistic%20Pipeline%20Parallelism%20Framework%20for%20Trillion-Parameter%20Heterogeneous%20MoE%20Training.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Pipeline Parallelism` / `Training` |
| [The Engineering behind PufferLib 4.0's 20,000,000 step_second RL Training](papers/The%20Engineering%20behind%20PufferLib%204.0%27s%2020%2C000%2C000%20step_second%20RL%20Training.pdf_by_PaddleOCR-VL-1.5.md) | `Training` / `RL` |
| [TileLink-Generating Efficient Compute-Communication Overlapping Kernels using Tile-Centric Primitives](papers/TileLink-Generating%20Efficient%20Compute-Communication%20Overlapping%20Kernels%20using%20Tile-Centric%20Primitives.pdf_by_PaddleOCR-VL-1.6.md) | `Communication` / `GPU Kernel` |
| [TMA-Adaptive FP8 Grouped GEMM- Eliminating Padding Requirements in Low-Precision Training and Inference on Hopper](papers/TMA-Adaptive%20FP8%20Grouped%20GEMM-%20Eliminating%20Padding%20Requirements%20in%20Low-Precision%20Training%20and%20Inference%20on%20Hopper.pdf_by_PaddleOCR-VL-1.5.md) | `FP8/Quantization` / `GPU Kernel` / `Training` / `Inference` / `Hardware` |
| [Towards Fully FP8 GEMM LLM Training at Scale](papers/Towards%20Fully%20FP8%20GEMM%20LLM%20Training%20at%20Scale.pdf_by_PaddleOCR-VL-1.5.md) | `FP8/Quantization` / `GPU Kernel` / `Training` |
| [UltraEP-Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing](papers/UltraEP-Unleash%20MoE%20Training%20and%20Inference%20on%20Rack-Scale%20Nodes%20with%20Near-Optimal%20Load%20Balancing.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Training` / `Inference` |
| [UniEP_Unified Expert-Parallel MoE MegaKernel for LLM Training](papers/UniEP_Unified%20Expert-Parallel%20MoE%20MegaKernel%20for%20LLM%20Training.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `GPU Kernel` / `Training` |
| [ZERO BUBBLE PIPELINE PARALLELISM](papers/ZERO%20BUBBLE%20PIPELINE%20PARALLELISM.pdf_by_PaddleOCR-VL-1.5.md) | `Pipeline Parallelism` |

## Reports

| 文档 | 关键字 |
| --- | --- |
| [DeepSeek-V3 Technical Report](reports/DeepSeek-V3%20Technical%20Report.pdf_by_PaddleOCR-VL-1.5.md) | `DeepSeek` |
| [DeepSeek-V3.2_Boosting_Long_context_efficiency_with_deepseek_sparse_attention](reports/DeepSeek-V3.2_Boosting_Long_context_efficiency_with_deepseek_sparse_attention.pdf_by_PaddleOCR-VL-1.5.md) | `Attention` / `DeepSeek` |
| [DeepSeek-V4_Towards Highly Efficient Million-Token Context Intelligence](reports/DeepSeek-V4_Towards%20Highly%20Efficient%20Million-Token%20Context%20Intelligence.pdf_by_PaddleOCR-VL-1.5.md) | `DeepSeek` |
| [dots.llm1 Technical Report](reports/dots.llm1%20Technical%20Report.pdf_by_PaddleOCR-VL-1.6.md) | — |
| [Kimi K3-Open Frontier Intelliogence](reports/Kimi%20K3-Open%20Frontier%20Intelliogence.pdf_by_PaddleOCR-VL-1.6.md) | `Kimi` |
| [LongCat-Flash Technical Report](reports/LongCat-Flash%20Technical%20Report.pdf_by_PaddleOCR-VL-1.5.md) | — |
| [MAI-Thinking-1-Building a Hill-Climbing Machine](reports/MAI-Thinking-1-Building%20a%20Hill-Climbing%20Machine.pdf_by_PaddleOCR-VL-1.6.md) | — |
| [Nemotron 3 Ultra-Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](reports/Nemotron%203%20Ultra-Open%2C%20Efficient%20Mixture-of-Experts%20Hybrid%20Mamba-Transformer%20Model%20for%20Agentic%20Reasoning.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Mamba` / `Nemotron` / `Transformer` |

## Blog

| 文档 | 关键字 |
| --- | --- |
| [CUDA Core Dump_An Effective Tool to Debug Memory Access Issues and Beyond _ vLLM Blog](blog/CUDA%20Core%20Dump_An%20Effective%20Tool%20to%20Debug%20Memory%20Access%20Issues%20and%20Beyond%20_%20vLLM%20Blog.pdf_by_PaddleOCR-VL-1.5.md) | `Debugging/Profiling` |
| [FP8 quantization in LLM pretraining_per-tensor, blockwise FP8, MXFP8 — Arkadii Bessonov](blog/FP8%20quantization%20in%20LLM%20pretraining_per-tensor%2C%20blockwise%20FP8%2C%20MXFP8%20%E2%80%94%20Arkadii%20Bessonov.pdf_by_PaddleOCR-VL-1.6.md) | `FP8/Quantization` / `Training` |
| [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance-a Worklog](blog/How%20to%20Optimize%20a%20CUDA%20Matmul%20Kernel%20for%20cuBLAS-like%20Performance-a%20Worklog.md) | `GPU Kernel` |
| [MoE Training Best Practices on AMD GPUs — ROCm Blogs](blog/MoE%20Training%20Best%20Practices%20on%20AMD%20GPUs%20%E2%80%94%20ROCm%20Blogs.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Training` / `Hardware` |
| [NVIDIA Blackwell Tops MLPerf Training 6.0 with Industry-Leading Scale and Performance _ NVIDIA Technical Blog](blog/NVIDIA%20Blackwell%20Tops%20MLPerf%20Training%206.0%20with%20Industry-Leading%20Scale%20and%20Performance%20_%20NVIDIA%20Technical%20Blog.pdf_by_PaddleOCR-VL-1.6.md) | `Training` / `Hardware` |
| [Outperforming cuBLAS on H100_ a Worklog](blog/Outperforming%20cuBLAS%20on%20H100_%20a%20Worklog.pdf_by_PaddleOCR-VL-1.6.md) | — |
| [基于 1F1B 的 MoE A2A 通信计算 Overlap - NVIDIA 技术博客](blog/%E5%9F%BA%E4%BA%8E%201F1B%20%E7%9A%84%20MoE%20A2A%20%E9%80%9A%E4%BF%A1%E8%AE%A1%E7%AE%97%20Overlap%20-%20NVIDIA%20%E6%8A%80%E6%9C%AF%E5%8D%9A%E5%AE%A2.pdf_by_PaddleOCR-VL-1.6.md) | `MoE` / `Pipeline Parallelism` / `Communication` |
