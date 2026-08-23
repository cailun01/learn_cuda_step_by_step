# Boosting MoE Training Throughput with Advanced Fusion Kernels

> 来源：[Boosting MoE Training Throughput with Advanced Fusion Kernels](../../../../markdowns/blog/Boosting%20MoE%20Training%20Throughput%20with%20Advanced%20Fusion%20Kernels.md)  
> 原文：[developer.nvidia.com/blog/boosting-moe-training-throughput-with-advanced-fusion-kernels](https://developer.nvidia.com/blog/boosting-moe-training-throughput-with-advanced-fusion-kernels/)  
> 代码：[cudnn-frontend](https://github.com/NVIDIA/cudnn-frontend/tree/develop/benchmark/cutedsl_fusion_kernels)  
> 作者：Rachit Garg, Matthew Nicely（NVIDIA, Jun 2026）

## 概述

NVIDIA 用 CuTe DSL 写了一组面向稠密 / MoE 训练的融合 MLP kernel，目标不是换算法，而是硬件感知的软件 codesign：让 Tensor Core 尽量一直在干活。

做法可以收成三件事：

1. **Weight 重排 + GEMM epilogue**：把 GLU（SwiGLU / GeGLU）和 scale / clamp / bias 塞进 GEMM，消掉中间 tensor 的 HBM 往返。
2. **GPU 侧维护每组 token 数**：去掉 host–device 同步，整 iteration 可以走 CUDA Graph（sync-free MoE）。
3. **MXFP8 / NVFP4 量化融进同一 kernel**：再消掉一轮 memory-bound 的 quantize / transpose / amax。

Kernel 级相对未融合路径约 **1.3×–2×**（前向最高 1.3×，反向最高 2.1×）。端到端：DeepSeek-V3 预训练约 **+8%**，GPT-OSS 预训练约 **+93%**。可通过 cuDNN Frontend、Transformer Engine、Megatron-Core 调用。

## 它解决什么问题

对标准训练 iteration 里的 MoE block 做 profiling 后，认为吞吐主要卡在三处：

1. **Activation 瓶颈**：SwiGLU / GeGLU 等是 memory-bound，中间结果大进大出，Tensor Core 空转。
2. **CPU 同步开销**：每个 expert 的 token 数运行时才知道。传统 grouped GEMM 要回 host 拿 shape 再 launch；CPU 跟不上 GPU 就会露出来，也拦着整 iteration 的 CUDA Graph。
3. **量化开销**：MXFP8 / NVFP4 的 quantize + transpose（以及 amax）同样是 memory-bound，又多一轮读写。

对应地，他们为 sync-free MoE 写了三类 kernel：

| Kernel | 融什么 |
|--------|--------|
| `GroupGemm + Quantize` | grouped GEMM 后直接量化 |
| `GroupGemm + Activation + Quantize/Transpose` | 前向：FC1 + 激活 + 量化 / 转置 |
| `GroupGemm + dActivation + Quantize/Transpose` | 反向：FC2 dgrad + dActivation + 量化 / 转置 |

支持的激活：SwiGLU、GeGLU、sReLU，以及 clamp / scale。Weight gradient 仍走未融合路径。

## 核心设计

### 1. 把 GLU 融进 GEMM epilogue

标准 SwiGLU：

$$
\mathrm{SwiGLU}(x, W, V, b, c, \beta) = \mathrm{Swish}_{\beta}(xW + b) \otimes (xV + c)
$$

GLU 要把 FC1 输出拆成 **input** 和 **gate** 两半再相乘。这两半通常由不同 thread block 算出，融合时只能先写回 global memory。

做法是：把 weight 按 input / gate **列交错重排（repack）**，让同一个 thread block 同时拿到两半 tile，在 epilogue 里直接算 SwiGLU，不必再走 global memory。反向同理：epilogue 里算 dSwiGLU，再量化写回。

Kernel 约束的是 **layout**，不是权重从哪来。常见存法是整段 gate 列在前、整段 up 列在后（或两套独立矩阵），沿 N 切 tile 时一个 CTA 往往只能拿到一半；交错之后变成「一块 input、一块 gate、……」。这是 **一次性预处理**，不是每个 iteration 都做。Blog 提到 checkpoint 加载，只是因为那时本来就要搬完全部 weight，顺便 permute 列几乎免费。从零训练同样可用：`init` 完立刻 repack，或直接按 packed layout 初始化。若要和标准 checkpoint 格式互存，save 时再 unpack 回去即可。

额外还能把 scale、clamp、bias 一并融进 epilogue。中间 tensor 的读写被消掉，剩下的访存也能和 GEMM 重叠。

关键点：融合的前提是「同一 CTA 同时看到 gate 和 up」。他们用 **静态 layout 变换** 满足这个约束，而不是运行时跨 CTA 交换。

### 2. 去掉 host–device 同步，做到 sync-free MoE

传统 grouped GEMM 要在 host 上知道每组 token 数，才能设 block 数、launch kernel。常见实现是按组（local expert）在多 stream 上分别 launch。这带来两个问题：

- launch 次数随 local expert 数线性增长；
- 必须有一个同步点，把 shape 取回 host 再 launch。

新 kernel 把 **每组 token 计数放在 GPU 显存里**，不再依赖 CPU 拿 shape。这样：

- 不再按 local expert 数去 launch 一堆 kernel；
- 整 iteration 可以走 **CUDA Graph**；
- CPU 不再成为 MoE 路径上的瓶颈。

这是训练场景里比「少写几次 HBM」更关键的一点：expert 负载是动态的，host 一旦介入，Graph 就接不上。

### 3. 把 MXFP8 / NVFP4 量化融进 GEMM

低精度预训练里，activation 之后还要 quantize + transpose，再喂给窄精度 GEMM。

- **MXFP8**：原先要读 BF16 activation，再写 MXFP8 和一份给反传用的 transpose。现在量化直接融进 GEMM，省掉 BF16 中间读写。
- **NVFP4**：前向顺带产出 BF16 和 per-tensor amax；反向算转置 Hadamard rotation 的 amax。amax 也不再单独扫一遍内存。

量化从独立的 memory-bound kernel，变成 GEMM epilogue 的一部分。

## 从 kernel 涨速到训练涨速

Microbenchmark（相对 Transformer Engine 未融合路径，GB200）：

- 前向最高约 **1.3×**
- 反向最高约 **2.1×**

为把 kernel 收益变成端到端吞吐，还加了两个系统级能力，方便和通信重叠：

- **Dynamic Scheduling**：方便和 EP / DP 通信 kernel 重叠。
- **Configurable Cluster Margin**：故意少占一些 SM，给别的 kernel 留并发空间。

端到端收益因此不只来自 kernel 变快，还来自 **整图 CUDA Graph + 通信重叠**：

- DeepSeek-V3 预训练：约 **+8%**
- GPT-OSS 预训练：约 **+93%**

两个数字差这么大，说明 GPT-OSS 路径上 CPU sync / launch 暴露得更重；sync-free + Graph 的贡献大于「GLU 少写几次 HBM」。

## 如何使用

同一套 kernel 挂在三层抽象上：

| 层 | 版本 | 用法 |
|----|------|------|
| **cuDNN Frontend** | v1.23.0+ | 直接调，或走 wrapper（首次编译、后续复用 cache）。AOT 编成 cubin 落盘仍在做。 |
| **Transformer Engine** | v2.15+ | `transformer_engine.pytorch.ops` + `Sequential`，内部 pattern match 到 cuDNN fused kernel。 |
| **Megatron Core** | 26.04-alpha.rc2+ | 打开对应 knob。 |

## 后续计划

- 更多融合模式、JAX 等框架。
- Activation recompute、编译 heuristic、AOT、继续削 CPU overhead。
- 欢迎在 cuDNN frontend 提 PR / issue 加新激活。

