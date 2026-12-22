# FacetMoE 阅读笔记：MXFP8 Expert 计算优化

> 论文：*FacetMoE: Rethinking MoE Training for Fine-Grained Experts* ([arXiv:2612.12992](https://arxiv.org/abs/2612.12992))  
> 本地全文：[FacetMoE-Rethinking MoE Training for Fine-Grained Experts.md](../../../../../markdowns/papers/FacetMoE-Rethinking%20MoE%20Training%20for%20Fine-Grained%20Experts.pdf_by_PaddleOCR-VL-1.8.md)  
> 前置背景知识：[prerequisites.md](./prerequisites.md)（MoE 前反向与 $\pi/S$ 推导、FP8 量化算子清单、`feature-reduction GEMM` / `Gather-on-Load` / TMEM 等核心术语）  
> 笔记范围：仅聚焦论文中 **MXFP8 Expert 计算优化**相关内容（对应原文 §2.3、§3.3、§4.4、Appendix A、Appendix C.2–C.4）。

---

## 一句话总结

在细粒度 MoE（Fine-Grained MoE）训练中，单个 expert 变窄导致算术强度下降，单纯把 GEMM 替换成 MXFP8 远不足以释放硬件性能——真正的瓶颈在于**跨 kernel 的 BF16 中间张量落盘**、**1D MXFP8 缩放导致的双份 FP8 副本**以及 **activation checkpointing 下重算 preactivation 的 HBM 读写**。FacetMoE 通过 **Kernel 融合 + 按需加载（Gather-on-Load）+ $32\times 32$ 共享 FP8 表示 + 片上融合激活重放（Fused Activation Replay）** 四项协同设计，重构了整条 MXFP8 expert 前反向数据流。

---

## 符号与术语表

| 符号 | 含义 |
| --- | --- |
| $E$ | MoE 层中的总 expert 数量 |
| $K$ | 每个 token 激活的 expert 数量（Top-$K$） |
| $n$ | 单个 expert 的 FFN 中间层宽度（intermediate dimension） |
| $m$ | 细粒度切分倍数（把原来 1 个大 expert 拆成 $m$ 个更窄的小 expert：$(E,K,n)\to(mE,mK,n/m)$） |
| $T$ | 输入 token 总数 |
| $T_e$ | 第 $e$ 个 expert 接收到的 token 数（均匀路由下平均为 $T_e = TK/E$） |
| $P$（或 $N$） | 路由后的 token–expert 对的总数，$P = TK$ |
| $d$ | token 隐藏层维度（hidden dimension） |
| $b$ / $b_{16}$ / $b_8$ | 单元素存储字节数（BF16 为 $b_{16}=2$，FP8 为 $b_8=1$） |
| $\pi$ / $S$ | 路由掩码（routing mask）与对应的路由权重/分数（routing scores） |

> **符号来源说明**：FacetMoE 的专家计算符号体系（包括维度 $T, T_e, E, K, d, n$、路由 $\pi, S$、前向路径 $X \xrightarrow{W_1} H \xrightarrow{\mathrm{SwiGLU}} A \xrightarrow{W_2} Y \xrightarrow{S} O$、反向等价改写中的 $dO, dA', dA, A', dH, dS, dW_1, dW_2$，乃至 Figure 2 的配色规范）均直接沿用自 **SonicMoE**（FacetMoE 的 MXFP8 expert 层本身即基于 SonicMoE / QuACK 改造而来；仅额外增加了 $m, b, P, Q_b(\cdot)$ 等缩放与量化符号）。关于各张量形状与反向梯度推导的详细示例，可直接参考本仓库的 [sonicmoe_gradient_notations.ipynb](../../../moe/moe_fused_kernels/sonicmoe/sonicmoe_gradient_notations.ipynb)。

---

## 1. 背景与痛点：为什么细粒度 MoE 的 MXFP8 不够快？（§2.3）

### 1.1 细粒度 MoE 缩放如何拉低算术强度

设每个 expert 的中间维度为 $n$，将 expert 粒度放大 $m$ 倍的变换为：

$$
(E, K, n) \longrightarrow (mE, mK, n/m)
$$

总参数量（$\propto En$）、单 token 激活参数量（$\propto Kn$）和总 FLOPs 都不变，且均匀路由下每个 expert 平均接收的 token 数 $T_e = TK/E$ 也不变。

以 SwiGLU expert 的前向计算为例：
- Up-projection（gate + up 合并为 $W_{1,e} \in \mathbb{R}^{d \times 2n}$）：$H_e = X_{\pi,e} W_{1,e} \in \mathbb{R}^{T_e \times 2n}$，计算量 $2 \cdot T_e \cdot d \cdot 2n = 4 T_e n d$ FLOPs
- Activation：$A_e = \mathrm{SwiGLU}(H_e) \in \mathbb{R}^{T_e \times n}$（逐元素操作 FLOPs 相对 GEMM 忽略）
- Down-projection（$W_{2,e} \in \mathbb{R}^{n \times d}$）：$Y_e = A_e W_{2,e} \in \mathbb{R}^{T_e \times d}$，计算量 $2 \cdot T_e \cdot n \cdot d = 2 T_e n d$ FLOPs
- **总计算量**：$4 T_e n d + 2 T_e n d = 6 T_e n d$ FLOPs

假设输入 $X_{\pi,e}$ 与输出 $Y_e$ 为 BF16（2 字节/元素），权重 $W_{1,e}, W_{2,e}$ 与中间激活 $A_e$ 每元素占 $b$ 字节（BF16 为 $b=2$，FP8 约 $b=1$），并忽略 $H_e$ 的读写（假设 Up-proj 与 SwiGLU 已融合）和量化 scale 开销，逐项统计前向 HBM 访存量：
- **输入 / 输出（BF16）**：读 $X_{\pi,e}$ ($2 T_e d$) + 写 $Y_e$ ($2 T_e d$) = $4 T_e d$
- **权重（每元素 $b$ 字节）**：读 $W_{1,e}$ ($b \cdot 2nd$) + 读 $W_{2,e}$ ($b \cdot nd$) = $b \cdot 3nd$
- **中间激活 $A_e$（每元素 $b$ 字节）**：写出 $A_e$ ($b \cdot T_e n$) + Down-proj 读入 $A_e$ ($b \cdot T_e n$) = $b \cdot 2 T_e n$

因此前向总 HBM 访存量为：

$$
B(b) = 4 T_e d + b(3nd + 2 T_e n)
$$

将总计算量除以总访存量，分子分母同除以 $T_e n d$，再代入均匀路由 $T_e = TK/E$（即 $\frac{1}{T_e} = \frac{E}{TK}$），即得算术强度：

$$
\mathcal{I}(b) = \frac{6 T_e n d}{4 T_e d + b(3nd + 2 T_e n)} = \frac{6}{\frac{4}{n} + b\left(\frac{2}{d} + \frac{3}{T_e}\right)} = \frac{6}{\frac{4}{n} + b\left(\frac{2}{d} + \frac{3E}{TK}\right)}
$$

分母三项分别对应三类访存的单位计算开销：$\frac{4}{n}$ 来自输入/输出 $X, Y$，$b\cdot\frac{2}{d}$ 来自中间激活 $A$，$b\cdot\frac{3E}{TK}$ 来自权重 $W_1, W_2$。

**核心推论**：
- 当 expert 变窄（$n$ 减小）而 $T_e = TK/E$ 不变时，$\frac{4}{n}$ 增大，算术强度 $\mathcal{I}(b)$ 持续下降，expert 计算越来越容易受 **HBM 带宽限制**。
- 降低 $b$（采用 MXFP8）可以提升算术强度并加速 Tensor Core GEMM，但 MXFP8 要求**沿归约轴量化**，在真实训练管线中引入了两类额外开销。

### 1.2 现有 MXFP8 实现的两大额外开销

1. **跨 kernel 的中间 BF16 张量物化（额外 HBM 读写）**
   - 未融合前向：SwiGLU 将 $A_e$ 以 BF16 写入 HBM，独立量化 kernel 再读回并转为 FP8。
   - 未融合反向（开启 Activation Checkpointing 时的**重算 $H_e$**）：
     - **为什么需要重算 $H_e$（Activation Replay）**：$H_e = X_{\pi,e} W_{1,e} \in \mathbb{R}^{T_e \times 2n}$ 是前向 SwiGLU 之前的中间结果（包含 gate 和 up 两路，总元素数 $2TKn$，主配置下仅单层 BF16 就占 **5 GiB**）。反向计算 SwiGLU 梯度（$dH_e = \mathrm{dSwiGLU}(H_e, dA_e)$）和重建 $A_e$ 给 $dW_2$ 用时都必须依赖 $H_e$，但把所有层的 $H_e$ 从前向保存到反向显存装不下，因此训练时通常在前向算完后**直接丢弃 $H_e$**，到反向传播时再用 $X_{\pi,e}$ 和 $W_{1,e}$ **重新乘一遍算出 $H_e$**。
     - **未融合的问题**：传统方案（含 Transformer Engine v2.19）会先用独立 GEMM 重算 $H_e$ 并以 BF16 写回 HBM（同时另一路下投影梯度 $dA'_e$ 也写回 HBM），再由 SwiGLU backward kernel 全部读出，带来一轮额外的 HBM 读写和临时显存峰值。
2. **1D MXFP8 沿归约轴缩放导致的双份 FP8 副本**
   - **为什么必须存两份不同的 FP8 数据（payload）**：标准 1D MXFP8 要求沿矩阵乘的归约轴每 32 个元素共享 1 个 scale。若同一个张量在两次 GEMM 中的归约轴正交，按行切条（$1\times 32$）和按列切条（$32\times 1$）算出的 scale 不同，导致同一元素除以不同 scale 后舍入出的 **FP8 数值本身就不一样**，因此无法共用同一份 FP8 payload。
   - **权重 $W_{1,e}, W_{2,e}$**：前向用 $W$（沿输入维归约），反向 dgrad 用 $W^\top$（沿输出维归约），归约轴正交，因此每个权重需存两份不同方向的 FP8 payload。
   - **激活梯度 $dH_e \in \mathbb{R}^{T_e \times 2n}$**：同样需要两份完整的 FP8 副本：
     - 副本 1（特征轴量化 $Q_{1\times 32}(dH_e)$）：给 dgrad GEMM $dX_{\pi,e} = dH_e\,(T_e \times \mathbf{2n}) \cdot W_{1,e}^\top\,(\mathbf{2n} \times d)$ 使用（归约轴为 $2n$）；
     - 副本 2（token 轴量化 $Q_{32\times 1}(dH_e)$）：给 wgrad GEMM $dW_{1,e} = X_{\pi,e}^\top\,(d \times \mathbf{T_e}) \cdot dH_e\,(\mathbf{T_e} \times 2n)$ 使用（归约轴为 $T_e$）。

**这两类开销对速度与显存的影响对照**（实际上两者都会**同时**拖慢速度并增加显存，只是机制不同）：

| 额外开销 | 对计算速度的影响 | 对显存占用的影响 |
| --- | --- | --- |
| **1. 中间 BF16 落盘**（$A_e$、重算 $H_e$、$dA'_e$） | ✅ **显著拖慢**：多出完整的 BF16 写 HBM + 读 HBM 带宽开销，以及独立 kernel 启动开销（细粒度 MoE 偏 memory-bound，影响尤为明显） | ✅ **抬高临时峰值显存**：必须为中间 BF16 张量分配完整缓冲区（如主配置下仅重算的 $H_e$ 就多占 5 GiB） |
| **2. 双份 FP8 副本**（权重 $W_{1,e}, W_{2,e}$、激活梯度 $dH_e$） | ✅ **拖慢**：同一张量需沿两个方向各做一次量化，增加冗余量化计算与 HBM 读写流量 | ✅ **显著增加显存占用**：(1) 权重多存一份 FP8 副本，会在整个训练步里持续占用显存（主配置下仅 $W_1$ 就多占 2.5 GiB）；(2) $dH_e$ 多存一份副本，则会直接推高反向阶段的峰值显存 |

### 1.3 与现有主流实现的对比

| 实现 | 前向融合 (Up+SwiGLU+Q) | 反向融合 (dA'+dSwiGLU+Q) | 权重共享 FP8 (2D scale) | $dH$ 共享 FP8 (2D scale) | 重计算 $H$ 融合进反向 (Fused Replay) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **TorchAO** | ❌ | ❌ | ❌（双份副本） | ❌（双份副本） | ❌ |
| **Transformer Engine (v2.19)** | ✅ | ✅ | ✅ | ❌（仍为 1D 双份） | ❌（重算 $H$ 写 BF16 到 HBM） |
| **FacetMoE (本文)** | ✅ | ✅ | ✅ | ✅ | ✅（$H$ 与 $dA'$ 全程片上消费） |

---

## 2. 核心设计：IO 高效的 MXFP8 Expert 管线（§3.3 & Appendix A）

![Overview of FacetMoE MXFP8 expert layer](https://arxiv.org/html/2612.12992v1/workflow.svg)

> **图例说明**（原文位于图上方）：
> - 🟨 **黄色空心大框**：单个 **Kernel** 边界（框内白色小框为同一融合 kernel 的片上步骤，不落盘 HBM）
> - 🟩 **绿色框**：**FP8** 张量 &emsp; 🟦 **蓝色框**：**BF16** 张量 &emsp; ⬜ **灰色框**：路由元数据——**索引 $\pi$**（routing indices/mask，记录每个 token 被分配到哪些 expert，用于按 expert gather 和按 token 汇总）与**分数 $S$**（routing scores，router 输出的 Top-$K$ 门控权重 $S_{t,e}$，用于前向加权求和 $O_t = \sum S_{t,e} Y_{e,t}$ 及反向梯度缩放）
> - 🟪 **紫色粗边框**：前向/反向 **Pass 最终输出**（$O$、$dX$、$dS$、$dW_2$、$dW_1$）
> - **红字 $X$**：为反向 **Activation Replay**（重算 $H$）跨前反向保留的输入张量

整条管线包含 6 个 Grouped GEMM（前向 2 个 + 反向 4 个，其中 $dH$ kernel 内部融合了重算 GEMM），各操作数的量化粒度汇总如下（原文 Table 9，$P = TK$ 为路由后的 token-expert 对总数）：

| 阶段 | GEMM 计算 | 左操作数（Row） | 右操作数 | 输出 |
| --- | --- | --- | --- | --- |
| **前向** | Up-proj + SwiGLU：$A = \mathrm{SwiGLU}(X_\pi W_1)$ | $Q_{1\times 32}(X)$ $[T\times d]$，kernel 内按需 gather | $Q_{32\times 32}(W_1)$ $[d\times 2n]$ | $Q_{1\times 32}(A)$ $[P\times n]$（epilogue 直接输出） |
| **前向** | Down-proj：$Y = A W_2$ | $Q_{1\times 32}(A)$ $[P\times n]$ | $Q_{32\times 32}(W_2)$ $[n\times d]$ | $Y$ (BF16) $[P\times d]$，按 $S$ 加权汇总到 $O$ |
| **反向** | $dH$ kernel（融合 Replay $H=X_\pi W_1$ + $dA'=dO_\pi W_2^\top$ + dSwiGLU） | $Q_{1\times 32}(dO)$ 与 $Q_{1\times 32}(X)$ $[T\times d]$，kernel 内按需 gather | $Q_{32\times 32}(W_2)$ 与 $Q_{32\times 32}(W_1)$ | $Q_{32\times 32}(dH)$ $[P\times 2n]$、$Q_{32\times 1}(A')$ $[P\times n]$、$dS$ 部分和 |
| **反向** | Up-proj dgrad：$d\tilde{X} = dH W_1^\top$ | $Q_{32\times 32}(dH)$ $[P\times 2n]$ | $Q_{32\times 32}(W_1)$ | $d\tilde{X}$ (BF16) $[P\times d]$，汇总到 $dX$ |
| **反向** | Down-proj wgrad：$dW_2 = {A'}^\top dO_\pi$ | $Q_{32\times 1}(dO_\pi)$ $[P\times d]$（quantizer 显式 gather） | $Q_{32\times 1}(A')$ $[P\times n]$ | BF16 $[n\times d]$ |
| **反向** | Up-proj wgrad：$dW_1 = X_\pi^\top dH$ | $Q_{32\times 1}(X_\pi)$ $[P\times d]$（quantizer 显式 gather） | $Q_{32\times 32}(dH)$ $[P\times 2n]$ | BF16 $[d\times 2n]$ |

---

### 2.1 优化一：融合 FP8 计算与路由感知加载（Fused FP8 Computation）

> **什么是“路由感知加载”（Routing-aware operand preparation）？**  
> 传统 Grouped GEMM 不关心路由表 $\pi$，只能先用独立 gather kernel 把 $T$ 行原始 token 按 $\pi$ 复制重排成 $TK$ 行写入 HBM（Top-32 时写流量膨胀 32 倍）。FacetMoE 让 Grouped GEMM **直接读取路由表 $\pi$**，在从 HBM 加载操作数 tile 时按 $\pi$ 间接寻址抓取对应 token 行（Gather-on-Load），从而彻底省去 $TK \times d$ 的显式 gather 落盘（适用于沿特征轴归约的 GEMM，因为 $Q_{1\times 32}$ 单行量化与路由分组无关）。

#### (1) Epilogue 融合（消除中间 BF16 落盘）
- **前向**：Up-projection Grouped GEMM kernel 在 epilogue 中直接完成 $\mathrm{SwiGLU}(H_e)$ 与沿特征轴量化 $Q_{\mathrm{feat}}(A_e)$，$H_e$ 和未量化的 BF16 $A_e$ 均停留在片上（tensor buffer + 寄存器），不落盘到 HBM。
  - **节省带宽（原文公式 15）**：相对未融合的激活–量化路径，省去 $A$（$TKn$ 元素）的一次 BF16 写和一次 BF16 读：
    $$\Delta B_A \simeq 2 b_{16} T K n$$
    （主配置 $T=32{,}768, K=32, n=1{,}280, b_{16}=2$ 条件下，单次约省 **5.0 GiB** HBM 流量。）
- **反向**：将**下投影激活梯度 Grouped GEMM**（$dA'_e = dO_{\pi,e} W_{2,e}^\top$）与 **SwiGLU backward** 及 **FP8 量化** 融合进同一个 kernel（即 Figure 2 反向的 `Down-proj act grad` / $dH$ kernel；2.3 节进一步把重算 $H_e$ 的 Grouped GEMM 也融了进来）：
  - 在 epilogue 片上寄存器中直接完成分数缩放（$dA_e = S_e \odot dA'_e$）→ SwiGLU backward（算出 $dH_e$、重建 $A'_e = S_e \odot A_e$、累加 $dS$ 部分和）→ 量化写出 $Q_{32\times 32}(dH_e)$ 和 $Q_{32\times 1}(A'_e)$，全程不落盘中间 BF16 张量。
  - **节省带宽（补充推导）**：按每个跨 kernel 的 BF16 张量省去“1 写 + 1 读”（$2 b_{16}|V|$）计算（不含 2.3 节重算 $H$ 额外省掉的 $4 b_{16} T K n$）：
    - 消除 $dA'$（$TKn$ 元素）的 BF16 落盘：$\Delta B_{dA'} \simeq 2 b_{16} T K n$（主配置约 **5.0 GiB**）；
    - 若对比**完全未融合**（SwiGLU backward 写出 BF16 后再由独立量化 kernel 读回）的路径，还同步消除了未量化 BF16 $dH$（$2TKn$ 元素，$4 b_{16} T K n \approx 10.0\text{ GiB}$）和 $A'$（$TKn$ 元素，$2 b_{16} T K n \approx 5.0\text{ GiB}$）的落盘，三项合计：
    
    $$\Delta B_{\mathrm{bwd\text{-}fuse}} \simeq (2 + 4 + 2)\,b_{16} T K n = 8 b_{16} T K n \quad (\text{主配置约 } 20.0\text{ GiB})$$

#### (2) Routing-Aware Operand Preparation（Gather-on-Load）

![Figure 3: FP8 operand preparation for feature-reduction GEMMs](../../../../../imgs/facetmoe/fig3.png)

- **常规做法（Explicit Gather）**：先按路由表 $\pi$ 把输入显式重排成 expert-ordered 的 $TK \times d$ FP8 张量写入 HBM，再由 Grouped GEMM 读取。
- **FacetMoE 做法（Gather-on-Load）**：
  - 对于**沿特征轴归约**的 GEMM（前向 Up-proj、反向 Replay 与 Down-proj dgrad）：仅在原始 token 顺序下对 $X$ 和 $dO$ 做一次 $Q_{1\times 32}$ 量化（只占 $T \times d$）。
  - 提前只对体积极小的 **scale 表** 按 expert 重排打包（在主配置 $T=32{,}768$ 下，重排后的 scale 表大小仅为显式 gather FP8 payload 的 **$\approx 1/30$**）。
  - Grouped GEMM 在加载操作数时，按 $\pi$ 直接从 token-order FP8 payload 中按需 gather 对应行，彻底省去 $TK \times d$ 大小的 FP8 写 HBM 开销。
- **关键边界（为什么 wgrad 不做融合量化，Appendix A.1）**：
  - 对于**沿路由 token 轴归约**的 wgrad GEMM（$dW_1, dW_2$），仍然由独立的 along-token quantizer 显式 gather 并生成 $Q_{32\times 1}(X_\pi)$ 和 $Q_{32\times 1}(dO_\pi)$（生命周期仅覆盖单个 GEMM）。
  - 原因：如果把 along-token 量化融合进 wgrad GEMM，**每个输出 tile 都会重复做一次量化**。在论文固定配置下每个 tile 宽 256 列，主配置下会导致 up-proj 重复量化 10 次、down-proj 重复量化 5 次，得不偿失。

---

### 2.2 优化二：共享 FP8 表示（Shared FP8 Representations, 32 * 32 2D Scaling）

![One 32x32 block of a weight](../../../../../imgs/facetmoe/fig4.png)

#### 三步实现“单份 Payload + 零重量化 + 零 HBM 转置”
1. **量化阶段（$32\times 32$ 共享单一 scale，解决“数值能否复用”）**：对 $W_{1,e}$、$W_{2,e}$ 和 $dH_e$ 的每个 **$32\times 32$ 分块**（1024 个元素）只求一次最大绝对值，算出**唯一一个 2 的幂次 scale** $s_{\mathrm{blk}}$ 进行量化。无论沿行取 32 个元素还是沿列取 32 个元素，都在同一个 $32\times 32$ 块内、共享同一个 $s_{\mathrm{blk}}$，因此两个方向的 FP8 数值完全一致，反向**彻底无需重新量化**。
2. **Scale 布局（1 份 FP8 Payload + 2 套极小 Scale 表）**：MXFP8 Tensor Core 要求沿归约轴每 32 个元素对应 1 个 UE8M0 scale 并按 128-row swizzle 排布。FacetMoE 在 pass 开始时用一个很小的 layout kernel，把同一个 $s_{\mathrm{blk}}$ 按两个归约方向各自展开成硬件要求的 scale 表。1 个 $32\times 32$ 块的 payload 占 **1024 字节**，展开后的 scale 仅占 **32 字节（约为 payload 的 $1/32 \approx 3\%$）**，空间与时间代价极低。
3. **读取阶段（GEMM 直接复用同一份 HBM Payload）**：HBM 中全程只存 **1 份 FP8 payload**，反向 GEMM 直接加载该 payload（结合转置方向的 scale 表在片上完成布局适配），**不再起独立的 HBM-to-HBM transpose kernel**：
   - $W_{1,e}, W_{2,e}$：前向、重算（replay）、反向 dgrad 三个 GEMM 共享同一份 FP8 权重 payload。
   - $dH_e$：反向 dgrad（$dH_e W_{1,e}^\top$）与 wgrad（$X_{\pi,e}^\top dH_e$）共享同一份 FP8 payload（Transformer Engine v2.19 仅对权重做了 2D scaling，$dH_e$ 仍是双份 1D）。

#### 对比常见工程做法：“W 只存一份，用到 $W^\top$ 时现场做 transpose”
- **若原本是 1D MXFP8**：由于行切条（$1\times 32$）与列切条（$32\times 1$）的 scale 不同，直接物理转置前向 FP8 矩阵无法喂给 MXFP8 Tensor Core，所谓“现场 transpose”实际上必须**重读 BF16 权重或反量化后再按正交轴重量化**，额外消耗大量 HBM 带宽与算力。
- **若原本已是 2D scaling，只是在 HBM 里起独立 transpose kernel 生成 $W^\top$**：虽然省下了常驻双份显存，但每次反向仍多出一轮完整的 **HBM 读 $W$ + 写 $W^\top$**（主配置下 $W_1 + W_2$ 共 3.75 GiB，单次转置即多出 **7.5 GiB** HBM 流量）以及临时 $W^\top$ 的显存峰值。FacetMoE 将转置适配下沉到 GEMM 加载/片上阶段、配合两套预排 scale 表，同时消灭了常驻双份显存和独立转置的 HBM 流量。

#### 边界与显存收益
- **为什么 $X_\pi, dO_\pi$ 不共享**：因为路由改变了 expert 内 token 行的分组，导致 wgrad 中沿 token 轴共享 scale 的行组合与前向不同，因此保留独立 1D 量化。
- **显存节省**：
  $$\Delta M_{\mathrm{FP8}} \simeq b_8 (3Edn + 2TKn)$$
  例如在 $E=512, d=2048, n=1280$ 配置下，**仅省去 $W_1$ 的第二份 FP8 副本就可节省 2.5 GiB**，同时消除了重复量化与额外 HBM 流量。
- **精度权衡**：$32\times 32$ 比 $1\times 32$ 更粗，正常高斯分布和 1.05B token 端到端训练中几乎无损，仅在极端 outlier 压力测试下会放大 $dW_{\mathrm{gate}}$ 误差（详见 3.3 节；消融证实误差主要来自权重 2D scaling，$dH$ 用 2D scaling 几乎无影响）。

---

### 2.3 优化三：片上融合激活重放（Fused Activation Replay）与 Tensor Buffer 调度

在开启 activation checkpointing 时，前向不保存 preactivation $H_e$，反向需要重新计算 $H_e = X_{\pi,e} W_{1,e}$。Transformer Engine 等现有方案仍用单独的 GEMM 重算 $H_e$ 并以 BF16 写入 HBM，再由 SwiGLU backward 读回。

FacetMoE 将 **Replay GEMM 直接融合进反向 $dH$ kernel**，使 $H_e$ 和 $dA'_e$ 全程停留在片上，一次性完成 SwiGLU backward、重建 $A'_e = S_e \odot A_e$、累加路由分数梯度 $dS_e$，并在写出 HBM 前分别做 $Q_{32\times 32}(dH_e)$ 和 $Q_{32\times 1}(A'_e)$ 量化。

#### 核心原理：为什么能把 Replay GEMM 融进反向 $dH$ kernel？

1. **传统 Two-Kernel Replay 的数据流痛点**：

$$
\begin{aligned}
\text{Kernel 1 (Replay GEMM):}\quad & X, W_1 \xrightarrow{\;\mathrm{GEMM}\;} H_e = X_{\pi,e} W_{1,e} \xrightarrow{\;\text{write HBM}\;} H_e\;(\text{BF16},\; 5\text{ GiB}) \\[4pt]
\text{Kernel 2 (Backward } dH\text{):}\quad & dO, W_2 \xrightarrow{\;\mathrm{GEMM}\;} dA'_e,\;\; H_e \xleftarrow{\;\text{read HBM}\;} \text{HBM} \xrightarrow{\;\mathrm{dSwiGLU} + Q\;} \widehat{dH}_e,\; \widehat{A'}_e,\; dS_e
\end{aligned}
$$

   $H_e$ 是纯一次性的中间产物（用完即丢），但因为两个 GEMM 分属不同 kernel，被迫绕道 HBM 走了一趟“写 5 GiB + 读 5 GiB = 10 GiB”的额外流量，并撑高 5 GiB 临时显存峰值。

2. **片上融合成立的三个数学前提（Tile 级对齐与局部独立性）**：
   - **输出坐标完全对齐**：对于任意一块 work unit $u$（负责 expert $e$ 的某 256 个 token 行 × 某 256 个激活通道），重算 $H_{e,u} = X_{\pi,e,u} W_{1,e,u}$ 与计算梯度 $dA'_{e,u} = dO_{\pi,e,u} W_{2,e,u}^\top$ **落在同一批 token 行和同一批激活通道上**（只是 $H_{e,u}$ 因包含 gate/up 两路，列宽是 $dA'_{e,u}$ 的 2 倍）。
   - **后续运算全部 tile 内局部完成**：拿到当前 tile 的 $H_{e,u}$ 和 $dA'_{e,u}$ 后，分数缩放（$dA = S \odot dA'$）、`dSwiGLU`、重建 $A' = S \odot A$，以及写出前的量化 $Q_{32\times 32}(dH)$ 与 $Q_{32\times 1}(A')$ 全是**逐元素或 32×32/32×1 块内局部操作**，完全不需要等待其他通道 tile 算完。
   - **$dS$ 可先做局部点积再归约**：路由分数梯度 $dS_{t,e} = \langle dA'_{e,t}, A_{e,t} \rangle$ 是沿整个通道维 $n$ 的内积，可天然拆成每个通道 tile 内各自累加局部部分和 $\widetilde{dS}_{e,u} = \langle dA'_{e,u}, A_{e,u} \rangle$ 写回 HBM，最后由极轻量的 `ReduceWorkUnits` 把各通道 tile 的部分和加总还原出完整的 $dS$。

3. **融合后的片上数据流（FLOPs 不变，HBM 零落盘）**：
   ```text
   单个融合 dH kernel (按 work unit u 并行):
     读 X, W1 ──> 片上算 H_{e,u}   ──┐
                                     ├──> 片上 dSwiGLU + 重建 A' + 累加局部 dS + FP8 量化 ──> 只写 dH(FP8), A'(FP8), 局部 dS
     读 dO, W2 ─> 片上算 dA'_{e,u} ──┘
   ```
   每算完一小块 tile 就当场在片上消费并丢弃 $H_{e,u}$ 和 $dA'_{e,u}$——**重算的 GEMM FLOPs 一点没少，但整张 BF16 $H$ 和 $dA'$ 从头到尾不再经过 HBM**。

#### 核心硬件挑战：片上 Tensor Buffer 容量不足与分块调度

![Figure 5: Tensor buffer scheduling in fused activation replay](../../../../../imgs/facetmoe/fig5.png)

> **前置 CUDA / Blackwell 硬件背景**：
> - **Work unit（一对 Thread Block / 2CTA）**：2 个协同的 Thread Block 作为一个调度单元，共同负责结果矩阵中一块 **256 行（token）× 256 列（激活通道）** 的输出 tile。
> - **片上 Tensor Buffer（Blackwell TMEM）vs 寄存器（Registers）**：Tensor Core 做 GEMM 的 FP32 累加结果必须先写入 TMEM（总容量为 **512 列**），而 SwiGLU backward、量化等逐元素 epilogue 运算只能由 CUDA Core 在**寄存器**上执行。Epilogue 线程通过 `MoveToRegs` 将数据从 TMEM 搬入寄存器后，对应的 TMEM 区域即被释放，供下一轮 GEMM 复用。
> - **MMA 与 Epilogue 并行（Warp Specialization）**：同一 kernel 内，MMA warp 负责发射 Tensor Core GEMM，epilogue warp 负责后处理与写回 HBM，两者可以流水线重叠执行。

- **容量冲突（为什么塞不下）**：一个 work unit 处理 256 个激活通道，SwiGLU backward 同时需要两个输入——**$dA'_e$ 占 256 列**，而包含 gate/up 两路的 **$H_e$ 占 $256 \times 2 = 512$ 列**。TMEM 总共只有 **512 列**，如果把完整的 512 列 $H_e$ 一次性留在 TMEM 中，就完全没有空间存放 256 列的 $dA'_e$。
- **分块流水调度（Algorithm 3）**：将 512 列的 TMEM 划分为两个 256 列区域——**`replay 区域`**（256 列）和 **`activation-gradient 区域`**（256 列），并把 512 列的 $H_e$ 沿通道维拆成前/后两半（$H^{(1)}, H^{(2)}$，各 256 列，分别对应前/后 128 个激活通道的 gate+up）：
  1. **算 $H^{(1)}$（256 列）**：$H_{e,u}^{(1)} = \mathrm{GEMM}(\widehat{X}_{e,u}^{(1)}, \widehat{W}_{1,e}^{(1)})$，写入 TMEM 的 `replay 区域`；
  2. **搬走 $H^{(1)}$ 腾出空间**：立刻通过 `MoveToRegs` 将 $H_{e,u}^{(1)}$ 搬到 epilogue 寄存器，**释放 `replay 区域`**；
  3. **算 $dA'$（256 列）**：$dA'_{e,u} = \mathrm{GEMM}(\widehat{dO}_{e,u}, \widehat{W}_{2,e}^\top)$，写入 TMEM 的 `activation-gradient 区域`（保留直至两轮 epilogue 全部读完）；
  4. **复用 `replay 区域` 算 $H^{(2)}$（256 列）**：$H_{e,u}^{(2)} = \mathrm{GEMM}(\widehat{X}_{e,u}^{(2)}, \widehat{W}_{1,e}^{(2)})$；
  5. **Epilogue 分两轮（$h = 1, 2$）消化并流水线重叠**：
     - **$h=1$（前 128 通道）**：直接使用已在寄存器中的 $H^{(1)}$，并从 `activation-gradient 区域` 读出前一半 $dA'$；**该轮 epilogue 与第 4 步计算 $H^{(2)}$ 的 GEMM 并行重叠**；
     - **$h=2$（后 128 通道）**：先将 `replay 区域` 的 $H^{(2)}$ 搬入寄存器（**再次释放 `replay 区域`，让下一个 work unit 的 $H^{(1)}$ replay GEMM 与当前第 2 轮 epilogue 并行重叠**），再读出后一半 $dA'$；待本轮消费完 $dA'$ 后释放 `activation-gradient 区域`，启动下一个 work unit 的 $dA'$ GEMM；
     - 每轮 epilogue 完成 `dSwiGLU`、重建 $(A')^{(h)} = S \odot A^{(h)}$、累加 $\widetilde{dS} \mathrel{+}= \langle (dA')^{(h)}, A^{(h)} \rangle$，并将量化后的 $Q_{32\times 32}(dH)$ 与 $Q_{32\times 1}(A')$ 写回 HBM。

#### 显存与带宽收益

$$
M_H = 2 b_{16} T K n, \qquad \Delta B_{\mathrm{replay}} \simeq 2 M_H = 4 b_{16} T K n
$$

- 在主配置（$T=32{,}768, K=32, n=1280$）下，消除一个 **5 GiB** 的临时 BF16 张量 $H$，每次反向重放减少约 **10 GiB** 的 HBM 流量。

#### 关键工程细节（Appendix A.2）
- **Chunking 协同**：由于 $H$ 不再落盘，按 chunk 切分 token（默认 2 chunks）后，所有按路由对分配的临时张量生命周期都被限制在单个 chunk 内，大幅压低大 batch 峰值显存。
- **128-channel Fallback**：当通道数只有 128 时，回退到 two-kernel replay（与 fused 路径在单测中验证 **bit-for-bit 一致**）；所有评测模型形状均走 fused 路径。
- **SwiGLU 导数数值保护**：two-FMA 计算 SiLU 导数在超大 gate preactivation $h^{\mathrm{g}}$ 下可能产生最高 $h^{\mathrm{g}} \cdot 2^{-24}$ 的相对误差，因此在导数计算中将 SiLU 截断在 **32**（大于 32 时 FP32 下 SiLU 斜率已舍入为 1；$\le 32$ 时与未截断结果逐位一致）。

---

## 3. 实验结果与数值精度分析（§4.4 & Appendix C.2–C.4）

### 3.1 算子与整步吞吐（§4.4.1 & Appendix C.2）

在完整 expert 层训练步（前向 + 反向 + 权重量化）上，FacetMoE 相对各基线的加速比：

| 基线系统 | 前向加速比 | 反向加速比 | 整步加速比（范围） | 主配置 ($T=32{,}768$) 整步加速比 |
| --- | :---: | :---: | :---: | :---: |
| **Megatron-Core (TE v2.19)** | 1.17–3.05× | 1.33–2.06× | **1.34–2.07×** | 1.51× |
| **PyTorch (TorchAO)** | 1.98–4.08× | 1.98–3.45× | **1.68–2.38×** | 2.19× |
| **DeepGEMM++** | 1.16–1.45× | 1.26–1.49× | **1.33–1.61×** | 1.49× |
| **QuACK++** | 1.13–1.32× | 1.14–1.33× | **1.22–1.36×** | 1.34× |
| **SonicMoE (BF16)** | — | — | **1.24–1.80×** | 1.77× |

- **绝对吞吐**：主配置下前向最高 **2,157 TFLOPS**，反向最高 **1,625 TFLOPS**。
- **随 Top-$K$ 增大优势扩大**：$K$ 从 8 增至 32 时，相对 QuACK++ 的加速比从前向 1.27×→1.31×、反向 1.28×→1.32×；因为路由对 $TK$ 越大，省去显式 gather 与中间张量落盘的收益越高。
- **时间拆解（Figure 10）**：虽然 FacetMoE 把 row gather、激活、量化、replay 全塞进了 GEMM kernel，但大幅压缩了 GEMM 之外的独立 kernel 耗时，验证了“优化整条管线而非只卷单 GEMM 吞吐”的思路。

### 3.2 显存效率与消融（§4.4.2 & Appendix C.3）

- **单 chunk（$T \le 32{,}768$）**：相对 QuACK++，前向峰值显存降 **5–18%**，反向峰值显存降 **39–42%**；跨 5 个公开模型配置（GLM-5.2、Qwen3.5-397B-A17B、DeepSeek-V4-Flash、Kimi K3、Nemotron 3 Ultra），反向峰值显存降 **26–52%**。
- **相对 SonicMoE BF16**：单 chunk 峰值显存为 BF16 的 **0.42–0.61×**，多 chunk 下降至 **0.24–0.35×**。
- **Chunking 效果**：token 数翻三倍（32,768 → 98,304）时，FacetMoE 反向峰值显存仅从 11.18 GiB 增至 12.22 GiB（**+9.3%**）；若关闭 chunking，98,304 tokens 时会暴涨至 **25.56 GiB**。
- **Fused Replay 消融（Table 16）**：相比两段式 replay，融合 $dH$ kernel 耗时降至 **0.69–0.84×**（主配置）和 **0.84–0.96×**（公开模型）；在 98,304 tokens 时，反向峰值显存从 **24.31 GiB 降至 12.22 GiB**（省去每个 chunk 5.0 GiB 的 $H$）。

### 3.3 数值精度与 2D Scaling 的 Trade-off（§4.4.3 & Appendix C.4）

$32\times 32$ 共享表示比标准 1D MXFP8（$1\times 32$ / $32\times 1$）缩放粒度更粗，论文做了针对性测试（以 FP32 为参考计算相对 $L_1$ 误差）：

| 张量 | 高斯输入：FacetMoE | 高斯输入：标准 1D MXFP8 | 压力输入（Outlier）：FacetMoE | 压力输入（Outlier）：标准 1D MXFP8 |
| --- | :---: | :---: | :---: | :---: |
| $O$ | 0.066 | 0.066 | 0.053 | 0.055–0.059 |
| $dX$ | 0.068 | 0.068 | 0.050 | 0.049 |
| $dW_{\mathrm{gate}}$ | 0.069 | 0.069 | **0.075** | 0.062 |
| $dW_{\mathrm{up}}$ | 0.066 | 0.066 | 0.048 | 0.047 |
| $dW_2$ | 0.066 | 0.066 | 0.062 | 0.059–0.060 |

**关键结论**：
1. **高斯输入下几乎无损**：与标准 1D MXFP8 误差都在 0.066–0.069，5 次随机采样与 QuACK++ 差异在 **0.2% 以内**。
2. **极端 Outlier 压力测试下的误差归因**：4 个张量误差为标准的 0.88–1.05×，唯独 $dW_{\mathrm{gate}}$ 放大到 **1.21–1.35×**（小幅值行的 99 分位误差更明显：3.45 vs 1.06）。
3. **权重 2D scaling 是主要误差源**：消融实验中，只要**把权重恢复为 1D scaling、保留 $dH_e$ 为 $32\times 32$ 2D scaling**，$dW_{\mathrm{gate}}$ 的整体误差和 99 分位行误差就立刻回落到标准 MXFP8 水平（0.062 / 1.06）。
4. **SiLU 导数截断（cap=32）很关键**：在极端压力测试（最大 gate preactivation 达 $9.3\times 10^{10}$）下，cap 将 8,192 tokens 处的 $dX$ 误差从 **3.68 压降到 0.109**。
5. **端到端训练稳定性（Appendix C.5）**：在 FG-OLMoE（4,000 steps）和 Nemotron 3 Super 120B（1,000 steps）两个 1.05B-token 训练任务上，全程 **0 NaN/Inf**，验证 loss 曲线与标准 MXFP8 HybridEP 几乎完全重合（后半程平均差仅 $+0.0010$）。

---

## 4. 工程启发与对比小结

1. **MXFP8 优化的核心不是“换 dtype”，而是“消灭 HBM 往返”**：细粒度 MoE 的 $n$ 变小后，算子外的数据搬运（显式 gather、BF16 中间激活、activation checkpointing 重算的 $H$）会迅速吃掉 FP8 Tensor Core 的算力红利（文中甚至观察到 Nemotron 3 Super 上未融合的 MXFP8 A2A 比 BF16 A2A 还慢 11.8%、显存还多 11.1 GiB）。
2. **不是所有量化都适合融合进 GEMM**：FacetMoE 明确划清了边界——feature-reduction GEMM 适合 token-order 预量化 + Gather-on-Load；而 wgrad 的 along-token 量化一旦融合进 GEMM 会按输出 tile 数量倍增计算量，显式 quantizer 反而更优。
3. **$32\times 32$ 共享表示是显存与精度的极佳甜点**：相比 DeepSeek-V3 FP8（`1×128` 激活 + `128×128` 权重，且发现对激活梯度做 `128×128` block-wise 量化会导致发散），MXFP8 凭借硬件原生 `32` 细粒度（$32\times 32$ 块面积仅为 $128\times 128$ 的 $1/16$），得以把 **2D 共享缩放安全推广到激活梯度 $dH$**，同时省下权重和 $dH$ 的双份副本；且如果某任务对 $dW_{\mathrm{gate}}$ 极度敏感，也可以仅回退权重的 1D scaling。
4. **Blackwell TMEM 容量约束下的微架构级编排**：Fused Activation Replay 展示了一个很典型的 Blackwell kernel 设计范式——当两个需要协同的 GEMM 输出（$H$ 的 512 通道 + $dA'$ 的 256 通道）塞不下片上 tensor buffer 时，通过**拆分重放 tile + 及时 `MoveToRegs` 腾出 TMEM + epilogue 分轮消费**，就能在不增加 HBM 读写的前提下完成片上融合。

---

## 5. 延伸讨论：Hopper GPU + `128×128` FP8 能否迁移本文优化？

对于目前在 **Hopper GPU** 上使用 DeepSeek 风格 **`1×128`（激活）+ `128×128`（权重）** FP8 量化的训练系统，FacetMoE 的四项优化不能全盘照搬，需结合 Hopper 硬件约束（FP8 WGMMA 仅支持 K-major、无独立 TMEM）与数值边界做取舍：

| FacetMoE 优化项 | Hopper + `128×128` 能否用 | 具体落地建议与原因 |
| --- | :---: | --- |
| **1. Epilogue 融合**（前向 SwiGLU+Q / 反向 dSwiGLU+Q） | ✅ 强烈推荐 | 不依赖 Blackwell 硬件；直接在 WGMMA epilogue 中融合激活与量化，消除 BF16 $A, dA', dH$ 落盘 |
| **2. Gather-on-Load**（特征轴归约 GEMM） | ✅ 强烈推荐 | `1×128` 量化在单行内完成、与路由无关；仅预量化 $T\times d$ 并在 GEMM 加载 tile 时按 $\pi$ 逐行 gather，省去 $TK\times d$ 显式 gather（`wgrad` 的 `128×1` 仍保持独立 quantizer） |
| **3. 共享 FP8 — 权重 $W_1, W_2$** | ✅ 强烈推荐 | `128×128` 2D scaling 已保证 $W$ 与 $W^\top$ 数值完全一致；针对 Hopper FP8 WGMMA 仅支持 K-major 的限制，将“独立 HBM-to-HBM transpose kernel”下沉为 GEMM 加载到 SMEM 后的**片上转置**，同时省掉双份权重显存和 HBM 转置流量 |
| **3. 共享 FP8 — 激活梯度 $dH$** | ❌ 不可照搬 | DeepSeek-V3 Appendix B.2 已验证对激活梯度做 `128×128` block-wise 量化会导致训练发散；应保留 `1×128`（给 dgrad）与 `128×1`（给 wgrad）两份副本，但在 **SwiGLU backward 的同一个 epilogue 内一次量化写出两份**，省去中间 BF16 $dH$ 的 HBM 读写 |
| **4. 片上 Fused Activation Replay** | ⚠️ 不推荐硬做 | Hopper 没有独立 TMEM，WGMMA 累加器直接占用线程寄存器（上限 255/线程），同 kernel 内保活 $H$ 与 $dA'$ 极易触发寄存器 spill 或被迫缩小 tile 损失吞吐；务实方案是保留 **two-kernel replay + Chunking**（按 2–4 个 chunk 切分 token 压低重算 $H$ 的峰值显存） |

