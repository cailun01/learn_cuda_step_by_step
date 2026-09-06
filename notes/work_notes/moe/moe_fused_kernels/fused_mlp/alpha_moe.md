# Alpha-MoE: A Megakernel for Faster Tensor-Parallel Inference

> 来源：[Alpha-MoE A megakernel for faster tensor parallel inference](../../../../markdowns/blog/Alpha-MoE_A-Megakernel-for-Faster-Tensor-Parallel-Inference_Report.pdf_by_PaddleOCR-VL-1.6.md)  
> 原文 / 代码：[github.com/Aleph-Alpha/Alpha-MoE](https://github.com/Aleph-Alpha/Alpha-MoE)  
> 作者：Szymon Ożóg, Eric Schreiber, Lukas Blübaum（Aleph Alpha, Dec 2025）

## 概述

面向 **MoE 推理、Tensor Parallel、Hopper** 的 FP8 W8A8（8-bit weight / 8-bit activation）融合 megakernel。把

**Up-Proj + Gate GEMM → SwiGLU → activation 量化 → Down-Proj → 本卡 combine**

收进一个 persistent kernel。Routing 和跨卡 AllReduce 仍在外面。

相对 vLLM / SGLang 里现有的 Triton MoE kernel，最高约 **2×**（文中写 200% speed improvements）。端到端（Qwen3-Next-80B、DeepSeek-R1 vs SGLang）大约 Throughput +10%、TTFT +19.7%、ITL +8.6%、E2E +9.1%。

动机不是「融合一定更快」，而是 **高 TP 把矩阵 shard 切得很瘦，算子从 compute-bound 滑向 memory-bound**，这时少写 HBM 才划算。

## 它解决什么问题

Serving MoE 常见两条路：

| | Expert Parallel | Tensor Parallel |
|--|-----------------|-----------------|
| 切法 | 沿 expert 维 | Up 沿行切，Down 沿列切 |
| 利用 | GPU 利用率好，但要很大 batch 才喂饱 expert | 各卡负载均匀 |
| 痛点 | 延迟敏感 / 中小规模难做 | **TP 一大，shard 维度变小，算子变 memory-bound** |

本文盯的是后者。W8A8 的 MoE 层大致七步：

1. Routing
2. Up + Gate GEMM
3. SwiGLU
4. 量化 activation，喂下一趟 GEMM
5. Down GEMM
6. 本卡 combine
7. AllReduce 做跨卡 combine

Alpha-MoE 融 **2–6**。除 Hopper 常规手段（producer/consumer、多 stage load、WGMMA、async store）外，多了两招，专门对付「高 TP + 要融 SwiGLU 和 Down」。

## 核心设计

### 1. SwiGLU weight 按 8 行交错

融合 SwiGLU 且不加访存，必须让 **Up 和 Gate 的结果落在同一条 thread 的寄存器里**。

Hopper WGMMA 的输出布局里，每个 thread 拿着 **隔 8 行的两块 tile**。所以他们把 Up / Gate 的 weight **按 8 行一块交错**。第一段 GEMM 结束后，同一 thread 已经同时持有 Up 和 Gate，激活可以在寄存器里做完，不必写回。

这和另外几篇是同一类「改 layout，让 gate / up 共 tile」，但粒度跟的是 **WGMMA 寄存器映射（8 行）**，不是 128 列 tile，也不是 TMA 运行时 gather。约束仍是 layout：init / load 时交错一次即可。

### 2. Persistent Down Projection

高 TP 下 Down 沿列切，**K（中间维的本卡 shard）变得很小**。bytes in flight 不够，算存重叠差，带宽吃不满。

但 shard 足够小之后（他们观察到 `moe_intermediate_size` shard 到 **256** 就开始有收益；DeepSeek TP16 评测里每卡 shard 是 **128**），可以把 **整段 Up + Gate 结果留在 smem**，Down GEMM 在 **同一个 block** 里做完：

- Activation 整段 Down 都住在 smem，不用回 global memory 再读。
- 上一行的乘加和下一行从 global 的 fetch 重叠。

这是和 Prime Flash 相反的体制：

- **Prime Flash**：CTA 只拥有 $H$ 的一片，写不出完整 $y$，所以把 Down 做成 **split-K**，用全局 `out` 归约。
- **Alpha-MoE**：高 TP 把 $H$ 切到能塞进 smem，一个 block 拥有 **完整的本卡中间行**，Down 不必 split-K。

所以「Down 能不能融」在这里成立，是因为 **TP 把问题 2 直接切没了**，不是因为他们另做了一套跨 CTA 归约。

Profiling 也指向这一点：相对 SGLang 拆开的 MoE 层，**最大头来自 Persistent Down**，不是 SwiGLU 本身。

## 实验结果

Standalone（DeepSeek 形状，TP16，256 experts + 1 shared，每卡 `moe_intermediate_size = 128`，hidden $= 7168$）：各 batch、各种 expert 均衡上都快于当时 vLLM / SGLang 的方案。H100、batch 8192 的分解图用来说明 Down 是大头。

端到端：

- DeepSeek-R1 / gsm8k：精度不掉（原文 0.960 → Alpha-MoE 0.975；吞吐 1078 → 1130 token/s）。
- Qwen3-Next-80B、DeepSeek vs SGLang：平均 Throughput **+10.0%**，TTFT **+19.7%**，ITL **+8.6%**，E2E **+9.1%**。

AllReduce 和 routing 不在 megakernel 里，所以端到端数字小于 standalone kernel 的「最高 2×」是预期内的。

以独立 Python 包发布，带找最优配置的脚本。

