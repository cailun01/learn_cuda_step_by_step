# FacetMoE (MXFP8) 前置背景知识导读

> 本文档是 [FacetMoE 阅读笔记（notes.md）](./notes.md) 的配套前置知识手册，专门拆解读懂论文 MXFP8 Expert 计算优化所必需的基础概念：
> 1. MoE Expert 的完整前向/反向计算过程，以及路由索引 $\pi$ 与分数 $S$ 的作用；
> 2. 引入 FP8 / MXFP8 之后，训练管线里多出了哪些量化与布局算子；
> 3. 核心 GPU / CUDA 术语（Epilogue 融合、`feature-reduction` vs `token-reduction` Grouped GEMM、`Gather-on-Load`、2D 共享表示、TMEM / Warp Specialization）。
>
> 配套代码验证：可结合本仓库的 [sonicmoe_gradient_notations.ipynb](../../../moe/moe_fused_kernels/sonicmoe/sonicmoe_gradient_notations.ipynb) 跑一遍 PyTorch toy example，对照核验所有张量形状与梯度公式。

---

## 一、MoE 层的完整计算过程（前向 + 反向全流程）

在 Transformer Block 中，MoE 层用来替换原来的稠密 FFN（Dense MLP）。一个完整的 MoE 层包含四个阶段：**Router 路由 → Token 分发（Gather / Dispatch）→ Expert FFN 计算 → Expert 聚合（Scatter-Add / Combine）**。

为了不抽象，下面全程用一个极小的具体例子贯穿：
- 输入 **$T = 3$ 个 token**（隐藏维 $d$），共有 **$E = 4$ 个 expert**，每个 token 激活 **$K = 2$ 个 expert**（Top-2），每个 expert 的 FFN 中间层宽度为 $n$。
- 路由后的 token–expert 对总数：$P = TK = 3 \times 2 = 6$。
- **矩阵乘法约定（采用 PyTorch `nn.Linear` 习惯）**：权重形状为 **$(\mathrm{out}, \mathrm{in})$**（即 $W_r \in \mathbb{R}^{E \times d}$、$W_{1,e} \in \mathbb{R}^{2n \times d}$、$W_{2,e} \in \mathbb{R}^{d \times n}$），前向写 $Y = X W^\top$，反向 dgrad 写 $dX = dY W$，反向 wgrad 写 $dW = dY^\top X$。
  > *对照提示*：FacetMoE / SonicMoE 原文采用 BLAS / CUTLASS 的 $(\mathrm{in}, \mathrm{out})$ 约定（前向写 $XW$、dgrad 写 $dY W^\top$、wgrad 写 $X^\top dY$），两者数学完全等价，回看 [notes.md](./notes.md) 或论文公式时只需把 $W$ 视作转置即可。

---

### 1.1 前向传播：四个阶段逐步拆解

```text
输入 X (T×d, token-order)
  │
  ├──[阶段 1: Router]──> Z = X W_r^T (T×E) ──> Top-K + Softmax/Sigmoid ──> 索引 π, 分数 S
  │
  └──[阶段 2: 分发 / Gather (用 π)]──> X_π (P×d, expert-order)
        ──[阶段 3a: Up-proj]──────> H   (P×2n) = [H^gate | H^up]
        ──[阶段 3b: SwiGLU]───────> A   (P×n)  = SiLU(H^gate) ⊙ H^up
        ──[阶段 3c: Down-proj]────> Y   (P×d)
        ──[阶段 4: 聚合 (用 π, S)]──> 输出 O (T×d, token-order)
```

#### 阶段 1：Router 路由（产出 $\pi$ 和 $S$）
1. **线性投影**：输入 $X \in \mathbb{R}^{T \times d}$ 与 Router 权重 $W_r \in \mathbb{R}^{E \times d}$ 相乘，算出每个 token 对所有 $E$ 个 expert 的原始打分（logits）：
   $$Z = X W_r^\top \in \mathbb{R}^{T \times E}$$
   *（注意：Router 对数值误差极敏感，微小扰动就可能改变 Top-$K$ 离散选择，因此通常保持 FP32 计算。）*
2. **Top-$K$ 选择 + 分数归一化（Softmax / Sigmoid）**：对每一行 $Z_t$ 选出得分最高的 $K$ 个 expert，并计算对应的门控权重，产出两样东西：
   - **路由索引 / 掩码 $\pi$（Routing Indices / Mask）—— 决定“谁去哪”**：
     - 数学上写成二值掩码 $\pi \in \{0, 1\}^{T \times E}$，$\pi_{t,e} = 1$ 表示 token $t$ 被路由给 expert $e$。
     - **离散、不可微**（反向没有 $d\pi$），专门负责指导数据搬运。
     - 在 $T=3, E=4, K=2$ 的例子里，假设路由结果为：`t0 → {e1, e3}`、`t1 → {e0, e1}`、`t2 → {e1, e2}`。
   - **路由分数 $S$（Routing Scores）—— 决定“占多大比重”**：
     - $S_{t,e} \in \mathbb{R}$ 是每个被选中 expert 的标量权重（例如对 `t0`：$S_{0,1} = 0.7,\ S_{0,3} = 0.3$）。
     - **连续、可微**，反向必须算出梯度 $dS$ 回传给 Router 更新 $W_r$。

#### 阶段 2：Token 分发 / Gather（从 `token-order` 变成 `expert-order`）

> **为什么“分发”过程叫做 Gather？**  
> 在并行计算里，**Gather（收集）** 指 **“间接读、顺序写”**（`out[i] = src[idx[i]]`），**Scatter（散布）** 指 **“顺序读、间接写”**（`out[idx[i]] += src[i]`）。所谓 **“间接”**，是指线程 `i` 不能直接按 `i` 连续访问，而是必须**先查一遍索引表拿到 `row = idx[i]`，再跳过去读/写**（内存地址跳跃、非连续，类似随机读/写）：
> - 虽然从 token 视角看像在把 token “分发（Dispatch）”给各 expert，但在 GPU kernel 里是**站在目标数组 `X_pi`（expert 视角）开线程**：线程 `i` 顺序写 `X_pi[i]`，先查 `row = gather_idx[i]` 再跳去读 `X[row]` **抓（gather）回来**拼成连续矩阵——写地址各不相同，**完全没有写冲突**。
> - 反过来，如果用 Scatter 间接写（`out[idx[i]] += ...`），当两个线程查到同一个 `row`（例如多个 expert 写回同一个 `token 0`）时会**撞车（写冲突）**，只能靠 `atomicAdd` 排队写。因此阶段 4 的聚合逻辑上虽对应 Scatter-Add，但实际高性能 kernel（如 SonicMoE / FacetMoE）也会反过来按 token 开线程做 **Gather-and-Sum** 来避免 `atomicAdd`。

为了用 GPU 批量计算每个 expert，需要按 $\pi$ 把分给同一个 expert 的 token 凑到一起：
- 把 $\pi$ 整理成每个 expert 的索引列表与长度（`offsets`）：
  - `e0` 收到 `[t1]`（$T_0 = 1$）
  - `e1` 收到 `[t0, t1, t2]`（$T_1 = 3$）
  - `e2` 收到 `[t2]`（$T_2 = 1$）
  - `e3` 收到 `[t0]`（$T_3 = 1$）
- 由此出现 MoE 中最关键的**两种内存排布**：
  - **Token-order（$T \times d$）**：按原始 token 顺序 `[t0, t1, t2]` 存放（共 3 行）；
  - **Expert-order（$P \times d$，$P = TK$）**：按 expert 分组展开成 `[t1 | t0, t1, t2 | t2 | t0]`（共 6 行，记作 $X_\pi$；Top-32 时体积会膨胀 32 倍）。
- *（多卡专家并行 EP 时，在阶段 2 之前/之中会插入跨卡通信——传统方案用 All-to-Allv 把 token 发给对应 expert 所在的 GPU，FacetMoE 改用 AllGather。）*

#### 阶段 3：Expert 内部计算（SwiGLU FFN）
对每个 expert $e \in \{0, \dots, E-1\}$，设它分到了 $T_e$ 个 token，输入矩阵为 $X_{\pi,e} \in \mathbb{R}^{T_e \times d}$，依次做三步（所有 expert 打包成 Grouped GEMM 并行算）：

1. **Up-projection（升维，gate + up 合并为一个 GEMM）**：
   把 gate 权重 $W_{1,e}^{\mathrm{gate}} \in \mathbb{R}^{n \times d}$ 和 up 权重 $W_{1,e}^{\mathrm{up}} \in \mathbb{R}^{n \times d}$ 按行拼成单个矩阵 $W_{1,e} \in \mathbb{R}^{2n \times d}$，一次矩阵乘直接算出两路 preactivation（字面意思：pre-activation，“激活前输出”）：
   $$H_e = X_{\pi,e} W_{1,e}^\top \in \mathbb{R}^{T_e \times 2n}, \qquad H_e = \bigl[\, H_e^{\mathrm{gate}} \;\big|\; H_e^{\mathrm{up}} \,\bigr] \quad (\text{各 } T_e \times n)$$
   - **$T_e$ 与 $TK$ 的区别，以及为什么整层 $H$ 有 $2TKn$ 个元素**：
     - **$T_e$** 是**单个** expert $e$ 收到的 token 数，因此单个 expert 的 $H_e$ 只有 $T_e \times 2n$ 个元素；
     - **$TK$（即 $P$）** 是**所有 $E$ 个 expert 收到的 token 数总和**——因为共有 $T$ 个输入 token、每个 token 路由给 $K$ 个 expert，所以 $\sum_{e=0}^{E-1} T_e = TK$（在前面的例子中，$T=3, K=2 \implies TK = 6 = T_0 + T_1 + T_2 + T_3 = 1+3+1+1$）；
     - 因此，把全部 $E$ 个 expert 的 $H_e$ 拼在一起组成的**整层 $H$**，形状是 $(TK) \times 2n$，总元素数为 $\sum_{e=0}^{E-1} (T_e \cdot 2n) = \mathbf{2TKn}$。
2. **SwiGLU 门控激活（降回 $n$ 维）**：
   对 gate 分支做 SiLU（$\mathrm{SiLU}(x) = x \cdot \sigma(x)$），再与 up 分支逐元素相乘：
   $$A_e = \mathrm{SwiGLU}(H_e) = \mathrm{SiLU}\bigl(H_e^{\mathrm{gate}}\bigr) \odot H_e^{\mathrm{up}} \in \mathbb{R}^{T_e \times n}$$
3. **Down-projection（投回隐藏维 $d$）**：
   $$Y_e = A_e W_{2,e}^\top \in \mathbb{R}^{T_e \times d}, \qquad W_{2,e} \in \mathbb{R}^{d \times n}$$

> **补充：Grouped GEMM 是怎么算的？有没有 Padding？**
> - **怎么算（为什么不是循环跑 $E$ 次 GEMM）**：每个 expert 分到的 token 数 $T_e$ 各不相同，既不能用要求等长的 `torch.bmm`，也不能用 Python 循环 launch 512 次小 GEMM（launch 开销极高且打不满 SM）。**Grouped GEMM** 把全部 $E$ 个 expert 打包进 **1 次 kernel launch**：所有 expert 的行紧凑拼在一起，用一张 `offsets` 表（如 `[0, 1, 4, 5, 6]`）标出各 expert 的起止行；每个 expert 按 tile 大小（如 $B_M=128/256$）拆成若干输出 tile，GPU 各 SM 上的 Thread Block 通过 **Tile Scheduler** 动态领取 `(expert_id, tile_m, tile_n)`，加载对应的 `W[expert_id]` 和该 expert 的 token tile 并行计算。
> - **有没有 Padding？要分两层看**：
>   1. **计算上的 Tile Padding（Tile Quantization，无法完全避免）**：Tensor Core 指令按固定 tile 尺寸发射。若某 expert 有 $T_e = 130$ 行、$B_M = 128$，仍需分配 2 个 tile（覆盖 256 行），多出的 126 行在加载时被硬件/掩码填 0、写回时丢弃，但 Tensor Core 算力仍按满 tile 消耗（FacetMoE 在尾 tile 很短时可切换更窄的 Tensor Core 指令以减少浪费）。
>   2. **HBM 内存里的显式对齐 Padding（取决于实现）**：不少传统实现（如 MegaBlocks、部分 Megatron/DeepGEMM 基线）要求在 HBM 中把每个 expert 的行数**显式补零对齐**到 32 或 128 的倍数，额外消耗显存和量化流量；而 **FacetMoE（基于 QuACK / CuTe DSL）支持非对齐的 ragged 分组**，HBM 中的 token payload **无需显式补零**（尾块越界由硬件加载自动填 0），仅在体积极小的 MXFP8 scale 表打包时按 Tensor Core 要求做 128-row 对齐。
>
> *（注：整个阶段 3 内部**不涉及路由分数 $S$**，$S$ 直到阶段 4 才乘上去。）*

#### 阶段 4：Expert 聚合（Expert Aggregation / Scatter-Add）
用 $\pi$ 找回每个路由对原来的 token 位置，并用分数 $S_{t,e}$ 对同一个 token 激活的 $K$ 个 expert 输出做加权求和，得到最终输出 $O \in \mathbb{R}^{T \times d}$：

$$
O_t = \sum_{e:\ \pi_{t,e}=1} S_{t,e} \cdot Y_{e,t} = \sum_{e=0}^{E-1} \pi_{t,e} \cdot S_{t,e} \cdot Y_{e,t}
$$

- **下标 $e:\ \pi_{t,e}=1$ 的含义**：读作“遍历所有满足 $\pi_{t,e} = 1$ 的 expert $e$ 并求和”——也就是**只把 token $t$ 选中的那 $K$ 个 expert 的输出加起来**（Python 等价于 `sum(S[t, e] * Y[e, t] for e in range(E) if pi[t, e] == 1)`）。因为 $\pi_{t,e} \in \{0, 1\}$，也可以等价地把 $\pi_{t,e}$ 直接乘进求和项里。
- **$\pi$ 在阶段 4 到底起了什么作用？** 阶段 3 算完后，HBM 里的 `Y` 是按 **expert-order** 存放的 6 行：
  ```text
  Y[0] = e0 算出的 t1
  Y[1] = e1 算出的 t0   <── token 0 的第 1 份结果在这里
  Y[2] = e1 算出的 t1
  Y[3] = e1 算出的 t2
  Y[4] = e2 算出的 t2
  Y[5] = e3 算出的 t0   <── token 0 的第 2 份结果在这里
  ```
  没有 $\pi$，GPU 根本不知道这 6 行里哪几行属于 `token 0`、哪几行属于 `token 1`。$\pi$ 就是那张“寻址地图”，告诉聚合 kernel：
  - `O[0] = 0.7 * Y[1] + 0.3 * Y[5]`（把 `e1` 和 `e3` 算出的 `t0` 找回来加权求和）
  - `O[1] = S[1, e0] * Y[0] + S[1, e1] * Y[2]`
  - `O[2] = S[2, e1] * Y[3] + S[2, e2] * Y[4]`

*（多卡 EP 时，此处对应跨卡 Combine 通信——传统方案用 All-to-Allv，FacetMoE 改用 ReduceScatter。）*

**前向小结**：
- **$\pi$ 出场 2 次**：阶段 2（$T \to P$ Gather）与阶段 4（$P \to T$ Scatter-Add）；
- **$S$ 出场 1 次**：阶段 4 对各 expert 输出加权求和。

---

### 1.2 反向传播：从 $dO$ 一路推回全部梯度（$dW_2, dW_1, dW_r, dX$）

反向传播收到上游梯度 $dO \in \mathbb{R}^{T \times d}$，需要算出所有可学习参数的梯度（$dW_1, dW_2, dW_r$）以及传给前一层的输入梯度 $dX \in \mathbb{R}^{T \times d}$。

#### (1) 先看最朴素的链式法则（以及为什么显存会爆）
设上游梯度 $dO \in \mathbb{R}^{T \times d}$ 的第 $t$ 行为 **$dO_t \in \mathbb{R}^{d}$**（单个 token 的 $d$ 维梯度向量），每个路由对的门控分数 **$S_{t,e} \in \mathbb{R}$ 是一个标量**。从阶段 4 的 $O_t = \sum_{e:\ \pi_{t,e}=1} S_{t,e} \cdot Y_{e,t}$ 直接往回求导（以 `token 0` 的 $O_0 = 0.7\,Y_{1,0} + 0.3\,Y_{3,0}$ 为例，其中 $O_0, Y_{1,0}, Y_{3,0}, dO_0$ 都是 $d$ 维向量，$S_{0,1}=0.7$ 和 $S_{0,3}=0.3$ 是标量）：
1. 对 $Y_{e,t}$ 求导：$dY_{e,t} = S_{t,e} \cdot dO_t \in \mathbb{R}^{d}$（标量 $S_{t,e}$ 乘以 $d$ 维向量 $dO_t$，例如 $dY_{1,0} = 0.7\,dO_0,\ dY_{3,0} = 0.3\,dO_0$）
   - 形状：$Y$ 与 $dY$ 同形——单个 expert 为 $\mathbb{R}^{T_e \times d}$，整层拼起来为 $\mathbb{R}^{P \times d}$（即 $(TK) \times d$，共 $TKd$ 个元素）。
2. 对标量 $S_{t,e}$ 求导：$dS_{t,e} = \langle dO_t,\ Y_{e,t} \rangle \in \mathbb{R}$（两个 $d$ 维向量 $dO_t, Y_{e,t}$ 做内积得 1 个标量，例如 $dS_{0,1} = \langle dO_0, Y_{1,0} \rangle$，**需要前向缓存 $Y$**）
   - 形状：$S$ 与 $dS$ 同形——每个路由对是 1 个标量，整层仅存选中的 Top-$K$ 项为 $\mathbb{R}^{T \times K}$（按 expert-order 展开为 $\mathbb{R}^{P}$，单 expert 为 $\mathbb{R}^{T_e}$，共 $TK$ 个元素）。
3. 对阶段 3c 的 Down-proj $Y_e = A_e W_{2,e}^\top$ 求导：
   - $dA_e = dY_e W_{2,e} \in \mathbb{R}^{T_e \times n}$
   - $dW_{2,e} = dY_e^\top A_e \in \mathbb{R}^{d \times n}$

**致命问题**：在细粒度 MoE（如 $K = 32$）下，$Y$ 和 $dY$ 的大小都是 $O(TKd)$，随 Top-$K$ 线性暴涨，缓存 $Y$ 和物化 $dY$ 会直接打爆显存。

#### (2) SonicMoE & FacetMoE 的等价改写（彻底消除 $Y$ 和 $dY$）

> **改写思路（过渡）**：第 (1) 步的最终目标只是为了算出 3 个量——**$dA_e$、$dS_{t,e}$、$dW_{2,e}$**，而 $Y_e$ 和 $dY_e$ 都只是中间过桥用的大张量（各占 $TKd$）。为了彻底甩掉它们，我们直接把 **$dY_e = S_e \odot dO_{\pi,e}$**（其中 $dO_{\pi,e} \in \mathbb{R}^{T_e \times d}$ 是 expert $e$ 对应的上游梯度，$S_e \in \mathbb{R}^{T_e \times 1}$ 是各行的标量分数，$\odot$ 表示把每行的标量乘到整行上）和 **$Y_e = A_e W_{2,e}^\top$** 代入第 (1) 步的三个公式，利用标量 $S_e$ 可以在矩阵乘法里自由挪动位置的性质做等价化简：

1. **改写 $dA_e$（把“乘 $S_e$”挪到矩阵乘之后，从而不生成 $dY_e$）**：
   - 原本：$dA_e = dY_e W_{2,e} = (S_e \odot dO_{\pi,e}) W_{2,e}$
   - 因为 $S_e$ 对每行只是一个标量，先乘 $S_e$ 再右乘 $W_{2,e}$，与**先右乘 $W_{2,e}$ 再乘 $S_e$** 完全一样：
     $$dA_e = S_e \odot \underbrace{\bigl(dO_{\pi,e} W_{2,e}\bigr)}_{\text{记作 } dA'_e \in \mathbb{R}^{T_e \times n}}$$
   - 于是先算出中间量 **$dA'_e = dO_{\pi,e} W_{2,e}$**（带一撇表示“还没乘路由分数 $S_e$”），再按行乘 $S_e$ 即得 $dA_e = S_e \odot dA'_e$。全程只需 $dO_{\pi,e}$（可 Gather-on-Load），**彻底不再需要 $dY_e$**。

2. **改写 $dS_{t,e}$（把 $Y_{e,t} = A_{e,t} W_{2,e}^\top$ 代入，顺手复用 $dA'$，从而不缓存 $Y$）**：
   - 原本：$dS_{t,e} = \langle dO_t,\ Y_{e,t} \rangle$
   - 代入 $Y_{e,t} = A_{e,t} W_{2,e}^\top$，把矩阵 $W_{2,e}^\top$ 从内积右边挪到左边（因为 $\langle u, v M^\top \rangle = u (v M^\top)^\top = u M v^\top = \langle u M, v \rangle$）：
     $$dS_{t,e} = \langle dO_t,\ A_{e,t} W_{2,e}^\top \rangle = \langle \underbrace{dO_t W_{2,e}}_{dA'_{e,t}},\ A_{e,t} \rangle = \langle dA'_{e,t},\ A_{e,t} \rangle$$
   - 上一步刚算好 $dA'$，而 $A_e = \mathrm{SwiGLU}(H_e)$ 在紧接着的 SwiGLU backward 里顺手就能重建出来，因此前向算完 $Y$ 就可以直接丢弃，**彻底不再需要缓存 $Y$**。

3. **改写 $dW_{2,e}$（把“乘 $S_e$”从 $dO_{\pi,e}$ 挪到 $A_e$ 上，同样不生成 $dY_e$）**：
   - 原本：$dW_{2,e} = dY_e^\top A_e = (S_e \odot dO_{\pi,e})^\top A_e$
   - 矩阵乘按行求和时，每行的标量因子 $S_e$ 乘在左矩阵还是右矩阵上结果完全相同：
     $$dW_{2,e} = (S_e \odot dO_{\pi,e})^\top A_e = dO_{\pi,e}^\top \underbrace{(S_e \odot A_e)}_{\text{记作 } A'_e \in \mathbb{R}^{T_e \times n}} = dO_{\pi,e}^\top A'_e \in \mathbb{R}^{d \times n}$$
   - 这里把加权后的激活记作 **$A'_e = S_e \odot A_e$**（尺寸仅 $T_e \times n$，远小于 $dY_e$ 的 $T_e \times d$），至此 **$Y$ 和 $dY$ 在整条反向链路中彻底消失**。

#### (3) SwiGLU 反向（同时算出 $dH_e$ 并顺带重建 $A_e$）
由 $A_e = \mathrm{SiLU}(H_e^{\mathrm{gate}}) \odot H_e^{\mathrm{up}}$，设 $g = H_e^{\mathrm{gate}},\ u = H_e^{\mathrm{up}}$，利用 $\mathrm{SiLU}'(g) = \sigma(g)\bigl(1 + g(1 - \sigma(g))\bigr)$：
- $dH_e^{\mathrm{up}} = dA_e \odot \mathrm{SiLU}(g)$
- $dH_e^{\mathrm{gate}} = dA_e \odot u \odot \mathrm{SiLU}'(g)$
- 拼接成 $dH_e = \bigl[\, dH_e^{\mathrm{gate}} \;\big|\; dH_e^{\mathrm{up}} \,\bigr] \in \mathbb{R}^{T_e \times 2n}$
- 同时手里已经有 $\mathrm{SiLU}(g)$ 和 $u$，顺手相乘就重建出了 $A_e = \mathrm{SiLU}(g) \odot u$，立刻供上面的 $dS = \langle dA', A \rangle$ 和 $A' = S \odot A$ 使用！

#### (4) Up-proj 反向与 Expert 聚合（得到 $dW_1$ 与 $dX_{\mathrm{expert}}$）
由 $H_e = X_{\pi,e} W_{1,e}^\top$：
1. **Up-proj 权重梯度**：
   $$dW_{1,e} = dH_e^\top X_{\pi,e} \in \mathbb{R}^{2n \times d}$$
2. **Up-proj 输入梯度（按路由对）**：
   $$d\tilde{X}_e = dH_e W_{1,e} \in \mathbb{R}^{T_e \times d}$$
3. **用 $\pi$ 做反向 Expert Aggregation（$P \to T$）**：同一个 token 路由去的 $K$ 个 expert 都会各自传回一份梯度，按 $\pi$ 加回原 token 位置：
   $$(dX_{\mathrm{expert}})_t = \sum_{e:\ \pi_{t,e}=1} d\tilde{X}_{e,t} \in \mathbb{R}^{T \times d}$$

#### (5) Router 反向与双路输入梯度汇合（得到 $dW_r$ 与最终 $dX$）
前面算出的 $dS$ 回传给 Router：
1. 经过 Softmax/Sigmoid 的反向（固定离散的 Top-$K$ 掩码 $\pi$），把 $dS$ 转为 logit 梯度 $dZ \in \mathbb{R}^{T \times E}$；
2. 对 $Z = X W_r^\top$ 求导，得到 Router 权重梯度与 Router 支路的输入梯度：
   $$dW_r = dZ^\top X \in \mathbb{R}^{E \times d}, \qquad dX_{\mathrm{router}} = dZ W_r \in \mathbb{R}^{T \times d}$$
3. 因为输入 $X$ 在前向时分叉流向了 **Expert 分支** 和 **Router 分支**，最终传给上一层的总梯度是两路之和：
   $$dX = dX_{\mathrm{expert}} + dX_{\mathrm{router}}$$

#### (6) Activation Checkpointing（重算 $H$ / Activation Replay）的位置
回头看第 (3) 步的 SwiGLU 反向：计算 $dH_e$ 和重建 $A_e$ 都必须用到前向的 **$H_e \in \mathbb{R}^{T_e \times 2n}$**。因为 $H$ 包含 gate/up 两路（$2TKn$ 元素，主配置单层 BF16 就占 **5 GiB**），训练时开启 Activation Checkpointing：
- **前向**：算完 $A_e$ 后**直接丢弃 $H_e$**，跨前反向只保留原始输入 **$X$**（$T \times d$，Figure 2 中的红字 $X$）和路由 $\pi, S$；
- **反向**：在算 SwiGLU 反向之前，用 $H_e = X_{\pi,e} W_{1,e}^\top$ **重算一遍 $H_e$**（即 Activation Replay）。

---

### 1.3 端到端极简 PyTorch 等价实现（对照上文逐行核验）

```python
import torch
import torch.nn.functional as F

# 形状约定 (PyTorch nn.Linear 风格):
# X: (T, d), W_r: (E, d), W1: (E, 2n, d), W2: (E, d, n)

def moe_forward_and_manual_backward(X, W_r, W1, W2, dO, K=2):
    T, d = X.shape
    E, two_n, _ = W1.shape
    n = two_n // 2

    # ---------- Forward ----------
    # 1. Router
    Z = X @ W_r.T                              # (T, E)
    top_vals, top_idx = torch.topk(Z, K, dim=-1)  # (T, K) -> top_idx 即路由索引 π
    S = F.softmax(top_vals, dim=-1)            # (T, K) -> 路由分数 S

    # 2~4. 按 expert 计算（实际 GPU 上用 Grouped GEMM 并行）
    O = torch.zeros_like(X)                    # (T, d)
    for e in range(E):
        tok_ids, k_pos = (top_idx == e).nonzero(as_tuple=True)  # 查 π：哪些 token 分给 expert e
        if tok_ids.numel() == 0:
            continue
        X_e = X[tok_ids]                       # Gather: (T_e, d)
        H_e = X_e @ W1[e].T                    # Up-proj: (T_e, 2n)
        g, u = H_e[:, :n], H_e[:, n:]
        A_e = F.silu(g) * u                    # SwiGLU: (T_e, n)
        Y_e = A_e @ W2[e].T                    # Down-proj: (T_e, d)
        O[tok_ids] += S[tok_ids, k_pos, None] * Y_e  # Scatter-Add + 分数 S 加权

    # ---------- Backward (SonicMoE / FacetMoE 等价路径，不缓存 Y, dY, H) ----------
    dX_expert = torch.zeros_like(X)
    dS = torch.zeros_like(S)
    dW1 = torch.zeros_like(W1)
    dW2 = torch.zeros_like(W2)

    for e in range(E):
        tok_ids, k_pos = (top_idx == e).nonzero(as_tuple=True)
        if tok_ids.numel() == 0:
            continue
        X_e  = X[tok_ids]                      # (T_e, d)
        dO_e = dO[tok_ids]                     # (T_e, d)
        s_e  = S[tok_ids, k_pos, None]         # (T_e, 1)

        # (a) Activation Replay: 重算 H_e
        H_e = X_e @ W1[e].T                    # (T_e, 2n)
        # (b) Down-proj dgrad: 先算未乘 S 的 dA'
        dA_prime = dO_e @ W2[e]                # (T_e, n)
        dA_e = s_e * dA_prime                  # (T_e, n)
        # (c) SwiGLU backward + 重建 A_e
        g, u = H_e[:, :n], H_e[:, n:]
        sig = torch.sigmoid(g)
        silu_g = g * sig
        silu_grad = sig * (1.0 + g * (1.0 - sig))
        A_e = silu_g * u                       # 重建 A_e: (T_e, n)
        dH_e = torch.cat([dA_e * u * silu_grad, dA_e * silu_g], dim=-1)  # (T_e, 2n)
        # (d) 用 dA' 和 A 算 dS（无需 Y），用 A' = S ⊙ A 算 dW2（无需 dY）
        dS[tok_ids, k_pos] = (dA_prime * A_e).sum(dim=-1)
        A_prime = s_e * A_e                    # (T_e, n)
        dW2[e] = dO_e.T @ A_prime              # (d, n)
        # (e) Up-proj dgrad & wgrad + 按 π 汇总 dX_expert
        dW1[e] = dH_e.T @ X_e                  # (2n, d)
        dX_expert[tok_ids] += dH_e @ W1[e]     # (T_e, d) -> Scatter-Add

    # (f) Router backward: dS -> dZ -> dW_r, dX_router，最后与 dX_expert 汇合
    dZ_top = S * (dS - (dS * S).sum(dim=-1, keepdim=True))  # Softmax backward
    dZ = torch.zeros_like(Z).scatter_(1, top_idx, dZ_top)   # (T, E)
    dW_r = dZ.T @ X                            # (E, d)
    dX_router = dZ @ W_r                       # (T, d)
    dX = dX_expert + dX_router                 # (T, d)
    return O, dX, dW_r, dW1, dW2
```

---

## 二、为了做 FP8 / MXFP8 计算，额外引入了哪些量化与布局算子？

很多读者第一次看 Figure 2 时会疑惑：BF16 时代只有 GEMM 和 SwiGLU，为什么换成 MXFP8 之后冒出一堆 `Row quantizer`、`Along-token quantizer`、`gather scales`？

### 2.1 一条核心硬件规则：必须沿归约轴（$K$ 维）分块量化

在矩阵乘 $C\,(M\times N) = A\,(M\times K) \cdot B\,(K\times N)$ 中，Tensor Core 沿 **$K$ 维（归约轴）** 每 32 个元素（MXFP8）切成一段做点积，再统一乘一次缩放因子：

$$
\text{第 } b \text{ 段（32 个元素）} = \bigl(\text{scale}_A[i, b] \cdot \text{scale}_B[b, j]\bigr) \cdot \sum_{k=32b}^{32b+31} \widehat{A}[i, k] \cdot \widehat{B}[k, j]
$$

> **常见修饰符号小注**（与 FacetMoE 原文一致）：
> - **头顶尖角 $\widehat{A}$（hat）**：表示**量化后的低精度 FP8 数据（payload）**，用来和未量化的高精度张量 $A$（BF16/FP32）区分，满足 $A \approx \mathrm{scale}_A \cdot \widehat{A}$（如 $\widehat{X}, \widehat{W}_1, \widehat{dH}$）。
> - **头顶波浪线 $\widetilde{dS}$、$d\tilde{X}$（tilde）**：表示**尚未做完最终加总/归约的局部中间结果**（如 $d\tilde{X}$ 是按路由对算出的输入梯度，归约汇总后才得到 $dX$；$\widetilde{dS}$ 是单个 work unit 累加出的部分和）。

- **硬件底层的原生要求（1D 沿 $K$ 维）**：MXFP8 Tensor Core **本身并没有“2D 量化指令”**，它只认沿 $K$ 维每 **32** 个连续元素 1 个 8-bit 2 的幂次 scale（UE8M0）：
  - 对左矩阵 $A\,(M\times K)$：$K$ 在列上 → 硬件按 **1 行 × 32 列（$Q_{1\times 32}$，横条）** 读 scale；
  - 对右矩阵 $B\,(K\times N)$：$K$ 在行上 → 硬件按 **32 行 × 1 列（$Q_{32\times 1}$，竖条）** 读 scale。
- **软件层的 2D 量化技巧（为什么权重是 $32\times 32$ 仍叫满足沿 $K$ 维规则？）**：
  - 所谓权重（或 $dH$）用 **$Q_{32\times 32}$ 二维量化**，是软件层故意加的一个**更强特例**——强行把相邻 32 条 `32×1` 竖条（共 1024 个元素）合并共用**同一个 scale $s_{\mathrm{blk}}$**。
  - 喂给 Tensor Core 时，硬件依然按沿 $K$ 维的 1D 方式读 scale，只是这 32 条竖条里填的都是同一个 $s_{\mathrm{blk}}$（反向转置后按横条读，32 条横条里填的也都是同一个 $s_{\mathrm{blk}}$）。这也是为什么 FacetMoE 需要一个小 **Scale Layout Kernel** 把 1 个 $s_{\mathrm{blk}}$ 复制展开成两套 1D scale 表。
- **Hopper FP8（DeepSeek-V3 风格）同理**：块大小换成 **128**（激活按 `1×128` 沿 $K$ 维量化；权重本来 `128×1` 就够，软件故意合成 `128×128` 共用 1 个 scale，同样是为了让 $W$ 和 $W^\top$ 共享同一份 FP8 数值）。

**推论**：只要同一个张量在两次 GEMM 里的归约轴不同（一次沿特征维、一次沿 token 维），在标准 1D 量化下就**必须按不同方向分别量化成两份不同的 FP8 数据**；而 2D 量化正是通过让横/竖共用同一个 $s_{\mathrm{blk}}$ 来破局。

### 2.2 引入的 5 类外围算子清单

把 BF16 MoE 改造成 MXFP8 MoE 时，除 6 个 Grouped GEMM 外，还会引入以下外围算子：

| 算子名称 | 对应记号 | 干什么用 | 出现在哪 |
| --- | --- | --- | --- |
| **1. 行量化器（Row Quantizer）** | $Q_{1\times 32}(X),\ Q_{1\times 32}(dO)$ | 对 token-order 的 BF16 输入沿特征维每 32 个元素求 `absmax`、算 scale 并转 FP8 | 前向入口（量化 $X$）、反向入口（量化 $dO$ 和重算用的 $X$） |
| **2. Scale 重排/打包（Scale Gather & Pack）** | $\mathrm{Gather}(s_X, \pi)$ | 把 token-order 的 scale 表按 $\pi$ 重排成 expert-order，并打包成 Tensor Core 要求的 128-row swizzle 格式（体积仅为 FP8 payload 的 $\approx 1/30$） | 紧跟在 Row Quantizer 之后 |
| **3. 沿 Token 量化器（Along-Token Quantizer）** | $Q_{32\times 1}(X_\pi),\ Q_{32\times 1}(dO_\pi)$ | 先按 $\pi$ 把同一 expert 的 token 行聚到一起，再沿 **token 维** 每 32 行求一个 scale 并转 FP8，输出 $P\times d$ 大小的 expert-order FP8 张量 | 反向两个 wgrad GEMM（$dW_1, dW_2$）之前 |
| **4. 权重量化器 + Scale 布局（Weight Quantizer & Layout）** | $Q_{32\times 32}(W_1),\ Q_{32\times 32}(W_2)$ | 将 BF16 master weight 按 $32\times 32$ 块量化为 1 份 FP8 payload，并用小 layout kernel 把同一个 scale 展开为前向/反向两套 Tensor Core 布局表 | 每个训练步开始时 |
| **5. （未融合基线才有的）显式 Gather 与独立激活量化** | `Gather(X, π)`、`Quant(A)`、`Quant(dH)` | 在 HBM 里把 $T$ 行复制成 $P=TK$ 行，或把 SwiGLU 输出的 BF16 读出再转 FP8 | TorchAO / 未融合基线中；**FacetMoE 通过融合将其消灭** |

> **为什么“只把 GEMM 换 FP8”可能反而更慢？**  
> 因为第 5 类未融合算子会触发大量 HBM 读写（显式 gather 写 $TKd$、BF16 $A/dA'/dH$ 落盘、重算 $H$ 落盘、双份 FP8 副本）。在细粒度 MoE（$n$ 很窄、偏 memory-bound）下，这些额外的 HBM 搬运时间甚至会超过 FP8 Tensor Core 省下来的计算时间。

---

## 三、核心 GPU / CUDA 术语逐个击破

### 3.1 GEMM 的三段式骨架与 Epilogue 融合

GPU 上的一个 Tiled GEMM kernel 执行过程分为三段：

```text
每个 Thread Block 负责计算输出矩阵 C 中的一块小 tile (B_M × B_N)：
  1. Prologue（序言）  : 预取第一批 A、B 的 tile 从 HBM -> SMEM
  2. Mainloop（主循环）: 沿归约维 K 分块循环：
                         从 HBM 加载下一块 A/B tile，同时 Tensor Core 做 MMA 累加到片上累加器
  3. Epilogue（尾声）  : 主循环结束，拿到这块 tile 的完整 FP32 累加结果 -> 做后处理 -> 写回 HBM
```

- **什么是 Epilogue 融合**：在传统实现里，Epilogue 只是把 FP32 累加结果转成 BF16 写回 HBM，然后下一个 kernel（如 SwiGLU、FP8 量化）再把它从 HBM 读回来算。**Epilogue 融合**就是在写回 HBM 之前，趁数据还热乎地躺在片上寄存器里，**顺手把 SwiGLU 和 FP8 量化直接算完，只把最终的 FP8 结果写一次 HBM**。

---

### 3.2 Grouped GEMM：`feature-reduction GEMM` vs `token-reduction GEMM`

- **什么是 Grouped GEMM**：把 $E$ 个 expert 各自的矩阵乘打包进**一次 GPU kernel launch** 里执行。因为每个 expert 分到的 token 数 $T_e$ 各不相同，这种变长维度也叫 **ragged / varlen**。
- **MoE 的 6 个 Grouped GEMM 按归约轴（$K$ 维）分为截然不同的两类**：

| 类型 | 别名（SonicMoE） | 归约轴（$K$ 维） | 包含哪些 GEMM | 量化特点 |
| --- | --- | --- | --- | --- |
| **Feature-reduction GEMM** | `varlen-M` Grouped GEMM | **特征维**（$d$ 或 $n$，固定不变）；$M = T_e$ 变长 | 前向 Up-proj ($d$)、前向 Down-proj ($n$)、反向 Replay ($d$)、反向 Down-proj dgrad ($d$)、反向 Up-proj dgrad ($2n$) | 量化沿行内特征做（$Q_{1\times 32}$），**单行独立、不跨 token** → 可以提前只量化 $T$ 行，再 **Gather-on-Load** |
| **Token-reduction GEMM** | `varlen-K` Grouped GEMM | **路由后的 token 维**（$T_e$，每个 expert 不同）；$M, N$ 固定 | 反向 $dW_2 = dO_\pi^\top A'$、反向 $dW_1 = dH^\top X_\pi$ | 量化沿列内 token 做（$Q_{32\times 1}$），**必须跨 32 个路由到同一 expert 的 token** → 不能在路由前量化 |

- **为什么 `token-reduction GEMM`（wgrad）不把量化融进 Mainloop？**
  - **先看什么是 Mainloop**：Mainloop 就是分块矩阵乘中沿归约维 $K$ 一截一截搬 tile 做乘加累加的 `for k in range(0, K, B_K):` 主循环。
  - **为什么塞进 Mainloop 会重复计算**：以 $dW_1\,(2n \times d) = dH^\top\,(2n \times T_e) \cdot X_\pi\,(T_e \times d)$ 为例，主配置 $2n = 2560$、每块输出 tile 跨 256 维，于是沿 $2n$ 维会被切成 **$2560 / 256 = 10$ 个不同的 Thread Block**（Block 0 ~ Block 9）。这 10 个 Block 算的是 $dW_1$ 的不同行，但在各自的 `for k` Mainloop 里**全都要读同一份 $X_\pi$**。如果把 $X_\pi$ 的 along-token 量化塞进 Mainloop（边读 BF16 边量化成 FP8），10 个 Block 就会把同一份 $X_\pi$ **白白重复量化 10 次**（down-proj 则是 $1280 / 256 = 5$ 次）。因此在 GEMM 外面先跑 **1 次**独立的 `Along-token quantizer` 生成 $Q_{32\times 1}(X_\pi)$ 和 $Q_{32\times 1}(dO_\pi)$ 反而更划算。
  - **对比 Epilogue 融合为什么不会重复**：Mainloop 的**输入**会被多个输出 tile 重复读取；而 Epilogue 在循环结束后只针对当前 Block 独占的输出 tile 执行 **1 次**，因此把 SwiGLU 和量化融进 Epilogue 永远不会重复计算。

---

### 3.3 Gather-on-Load（路由感知加载）

![Figure 3: FP8 operand preparation for feature-reduction GEMMs](../../../../../imgs/facetmoe/fig3.png)

拆开三个英文词，字面就是全部意思：
- **Load**：GEMM 计算前，把矩阵块从 **HBM 加载（Load）到片上 SMEM**；
- **Gather**：按路由索引表 $\pi$，把属于当前 expert 的分散 token 行**挑（Gather）出来拼成连续的一块**；
- **Gather-on-Load** = **“在 GEMM 从 HBM 往 SMEM 加载（Load）数据的那一刻，顺手就把挑行（Gather）干了”**。

沿用前面 **$T=3$ 个 token（`t0, t1, t2`）、$K=2$（共 6 行路由任务 `[t1 | t0, t1, t2 | t2 | t0]`）** 的例子，对照 **Figure 3** 的上下两张子图看 **HBM ↔ SMEM** 的数据流：

- **常规做法（Figure 3(a) Explicit Gather）**：为了伺候只会“按顺序连续读”的传统 GEMM，必须先在 **HBM 里抄出一张 6 行的临时大表 `X_pi_fp8`**，再让 GEMM 读：
  ```text
  第 1 步（独立 Gather/Quant kernel）：
    HBM: X_fp8 [t0, t1, t2] (3行)
         ──按路由读──> GPU ──写回 HBM──> HBM: X_pi_fp8 [t1 | t0, t1, t2 | t2 | t0] (6行)
                                              ▲ 多占 6 行显存，多出 6 行 HBM 写！

  第 2 步（GEMM kernel）：
    HBM: X_pi_fp8 (6行) ──按顺序 Load 6行──> SMEM ──> Tensor Core 算矩阵乘
  ```
- **FacetMoE 做法（Figure 3(b) Gather-on-Load）**：HBM 里全程**只留 3 行的 `X_fp8`**（根本不建 `X_pi_fp8`，只把体积仅 $1/30$ 的 scale 表提前按 expert 排好），GEMM 往 SMEM 搬数据时自己按 $\pi$ 挑行：
  ```text
  HBM 里全程只有 3 行的 X_fp8 [t0, t1, t2]（绝不新建 6 行的 X_pi_fp8！）

  直接启动 GEMM kernel：
    · 负责 e0 的线程块查路由表 π：“我要 [t1]”       ──读 X_fp8[1]───────────> SMEM ──> Tensor Core 算 e0
    · 负责 e1 的线程块查路由表 π：“我要 [t0,t1,t2]” ──读 X_fp8[0], [1], [2]──> SMEM ──> Tensor Core 算 e1
    · 负责 e3 的线程块查路由表 π：“我要 [t0]”       ──读 X_fp8[0]───────────> SMEM ──> Tensor Core 算 e3
  ```

对应的极简 Mainloop 加载伪代码：
- 常规做法（Figure 3(a) Explicit Gather）：
```py
# Step 1 (阶段 2 的量化 + 显式 Gather/Permute，独立于 GEMM 之外):
#   无论是“先量化 X(T×d)->X_fp8(T×d) 再按 π 复制”，还是“Gather+量化合写”，
#   都会在进 GEMM 前把膨胀 K 倍的 X_pi_fp8(TK×d) 完整写一遍 HBM！
# Step 2 (GEMM Mainloop): 连续读取 X_pi_fp8
tile_A = load_from_HBM(X_pi_fp8[m_start : m_start + B_M, k : k + B_K])
```
- FacetMoE 做法（Figure 3(b) Gather-on-Load）：
```python
# Step 1 (Row quantizer): 只在原顺序量化 X(T×d) -> X_fp8(T×d)，仅对极小的 scale 表做 gather
# Step 2 (GEMM Mainloop): 把路由表 pi 传进 GEMM，按行间接寻址直接从 X_fp8 抓取到 SMEM！
row_ids = pi[expert_id, m_start : m_start + B_M]   # 查路由表得到原始 token 行号
tile_A  = load_from_HBM(X_fp8[row_ids, k : k + B_K])
```

- **收益**：进到 **SMEM** 之后，每个 expert 拿到的矩阵块与常规做法完全一致；唯一区别是彻底省掉了 **HBM 里那张 $TK \times d$ 大小的 `X_pi_fp8` 临时表的写入和显存占用**（Top-32 时相当于省掉 32 倍输入体积的 HBM 写）。

---

### 3.4 Shared FP8 Representation（32×32 2D Scaling）

用一个 **$2\times 2$ 的具体数字矩阵**（类比 32×32）手算一遍就能看透（设简化量化规则：每组求 `scale = absmax`，组内每个数除以 `scale`）：

$$
M = \begin{pmatrix} 1 & 2 \\ 10 & 20 \end{pmatrix}
$$

- **1D Scaling 的痛点（必须存 2 份完全不同的 FP8 副本）**：
  - 前向 GEMM 按“行”量化（类比 `1×32`）：第 0 行除以 `2`，第 1 行除以 `20` $\implies$ **FP8 副本 #1** $= \begin{pmatrix} \mathbf{0.5} & 1.0 \\ 0.5 & 1.0 \end{pmatrix}$，行 scale `= [2, 20]`。
  - 反向 GEMM 按“列”量化（类比 `32×1`）：第 0 列除以 `10`，第 1 列除以 `20` $\implies$ **FP8 副本 #2** $= \begin{pmatrix} \mathbf{0.1} & 0.1 \\ 1.0 & 1.0 \end{pmatrix}$，列 scale `= [10, 20]`。
  - 同一个左上角元素 `1` 分别变成了 **`0.5`** 和 **`0.1`**，两份 FP8 矩阵里的数值本身就不同，HBM 里被迫存两份完整 payload。
- **2D Scaling 的破局（整块共用 1 个 scale，只存 1 份 FP8 payload）**：
  - 整块 4 个数合起来求 **1 个** `scale = 20`，全部除以 `20`，只生成 **唯一 1 份 FP8 payload**：
    $$\widehat{M} = \begin{pmatrix} 0.05 & 0.1 \\ 0.5 & 1.0 \end{pmatrix}$$
  - 前向 GEMM 直接读这份 $\widehat{M}$、行 scale 表填 `[20, 20]`；反向 GEMM **也直接读同一份 $\widehat{M}$**、列 scale 表填 `[20, 20]`，两个方向还原出来都是原矩阵 $M$。
- **放大回真实的 32×32 显存账**：
  - 1D 缩放存 2 份 FP8 payload：$1024 \times 2 = \mathbf{2048\text{ B}}$；
  - 2D 共享缩放只存 **1 份 FP8 payload（1024 B）** + **2 套极小的 scale 表**（合计 **1088 B**，显存几乎砍半）：
    - **为什么需要“2 套”**：MXFP8 Tensor Core 硬件要求 scale 必须按**当前 GEMM 的归约方向**排布成特定的内存格式（128-row swizzle layout），因此用小 layout kernel 把**完全相同的** $s_{\mathrm{blk}}$ 值分别按“前向归约方向”和“反向转置归约方向”各展开排布一套，GEMM 启动时直接喂给硬件。
    - **为什么说“极小”**：每 32 字节 FP8 元素才配 1 字节（UE8M0）scale，1 套 scale 表只有 payload 的 $1/32 \approx 3.1\%$（32 B），2 套加起来也仅 64 B（~6.25%）。例如主配置下 $W_1$ 省去第二份 payload 可省 **2.5 GiB**，多存第 2 套 scale 表仅需约 **80 MiB**。
  - *（精度代价也能一眼看出：左上角 `1` 被整块最大值 `20` 压成了 `0.05`，当块内有极端 outlier 时，小数位精度会略微下降。）*
- **和 Per-Tensor 量化有什么区别？**  
  上面的 $2\times 2$ 只是大矩阵里的**单个小块**。32×32 2D Scaling 与 Per-Tensor 的共同点是**行列对称**（都能让前反向共享 1 份 FP8 payload），但**颗粒度天差地别**——以 $W_1 \in \mathbb{R}^{2560 \times 2048}$（524 万个元素）为例，Per-Tensor 整张矩阵共用 **1 个** scale（单个 outlier 拖垮全部 524 万个数），而 32×32 2D Scaling 把矩阵切成 **$80 \times 64 = 5{,}120$ 个独立方块**，每个方块独立算 scale，outlier 最多只影响自己那 1,024 个元素：

| 量化策略 | 1 个 scale 管多少元素 | 能否前反向共享 1 份 FP8？ | 抗 Outlier 精度 |
| --- | :---: | :---: | :---: |
| **1D MXFP8 (`1×32` / `32×1`)** | 32 | ❌（横竖不对称，需存 2 份） | 最高 |
| **2D MXFP8 (`32×32`，FacetMoE)** | 1,024 | ✅（对称，只存 1 份） | 很高（权重与 $dH$ 均稳） |
| **2D Hopper FP8 (`128×128`，DeepSeek-V3)** | 16,384 | ✅（对称，只存 1 份） | 中（权重稳，$dH$ 用会发散） |
| **Per-Tensor Scaling** | 数百万（整张矩阵） | ✅（对称，只存 1 份） | 最低（单点 outlier 影响全局） |

---

### 3.5 片上存储层次、TMEM 与 Warp Specialization（看懂 2.3 节 Fused Replay 的钥匙）

GPU 上不同存储器的容量与速度关系（以 NVIDIA Blackwell 为例）：

```text
HBM (显存，几十~百 GB，最慢)
  ↕  TMA 异步搬运
SMEM (Shared Memory，每 SM ~228 KB，线程块内共享)
  ↕  Tensor Core (UMMA)
TMEM (Tensor Memory / Tensor Buffer，Blackwell 新增，每 SM 512 列 FP32，专放 GEMM 累加结果)
  ↕  MoveToRegs (tcgen05.ld)
Registers (寄存器，CUDA Core 做 SwiGLU / 量化等逐元素运算的私有高速空间)
```

- **Warp Specialization（角色分工 + 流水线重叠）**：同一个 kernel 内的线程分成不同角色——**MMA warp** 专职发 Tensor Core 指令算 GEMM 并把结果写进 TMEM；**Epilogue warp** 专职用 `MoveToRegs` 把结果从 TMEM 搬进寄存器做 SwiGLU 和量化并写回 HBM。只要 TMEM 里的数据被搬走，MMA warp 就能立刻复用那块 TMEM 算下一块，与 Epilogue warp 并行重叠。
- **Hopper 与 Blackwell 的关键差异**：Hopper **没有独立的 TMEM**，WGMMA 的累加器直接占满线程寄存器（每线程最多 255 个），这也是为什么 FacetMoE 的片上 Fused Replay 能在 Blackwell 上用 TMEM + 寄存器倒腾出来，而在 Hopper 上很难直接照搬。

---

## 四、把所有概念拼回 Figure 2（阅读对照清单）

现在回头看 [notes.md 第 2 节](./notes.md) 中的 Figure 2（`workflow.svg`），按下面 4 步就能一眼看懂每个框：

1. **看黄色大框（Kernel 边界）**：每个黄框 = 1 次 GPU kernel launch；黄框里面的白色小框都在片上（TMEM/寄存器）串联完成，**不经过 HBM**。
2. **看绿色框（FP8）和蓝色框（BF16）**：前向 `Up-proj` 黄框输入是绿色 `X`（$T\times d$，靠 `π` 做 **Gather-on-Load**），内部算完 `H` 和 `A` 直接输出绿色 `A`（**Epilogue 融合**），没有蓝色 BF16 中间产物。
3. **看反向最大的黄框 `Down-proj act grad`（$dH$ kernel）**：把 `dA' GEMM`、`replay GEMM (H)` 和 `dSwiGLU + quantize` 全融在了一起（**Fused Activation Replay**），一口气吐出绿色 `dH`（$32\times 32$ **共享 FP8**）、绿色 `A'` 和紫色 `dS`。
4. **看最下方两个 wgrad 黄框（`Down-proj weight grad`、`Up-proj weight grad`）**：它们是 **token-reduction GEMM**，所以前面各自配了一个独立的 `Along-token quantizer` 黄框，把 $dO$ 和 $X$ 显式 gather 并按 $32\times 1$ 量化，避免在 GEMM 内重复量化；其中 `Up-proj weight grad` 直接复用了上面算好的共享 FP8 `dH`。
