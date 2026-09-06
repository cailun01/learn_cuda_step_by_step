# Fused MLP 四篇对照

> 对照对象（同目录笔记）：
>
> - [NVIDIA Fusion Kernels](boosting_moe_training_throughput.md)（训练，CuTe DSL）
> - [Tile-Level Activation Overlap](tile_level_activation_overlap.md)（稠密推理，CUTLASS SM90）
> - [Prime Flash MoE](prime_flash_moe.md)（MoE 推理，Blackwell）
> - [Alpha-MoE](alpha_moe.md)（MoE + 高 TP 推理，Hopper W8A8）

四篇都在做同一件事的不同切片：**别把 SwiGLU MLP / MoE FFN 的中间量写回 HBM，再立刻读回来。** 相同的是两条结构约束；不同的是场景（训练 / 推理、稠密 / MoE、有没有 TP）决定了「融到哪一步」以及「用哪种 layout / 调度把约束满足掉」。

## 1. 共同的计算图

稠密 SwiGLU MLP（Tile-Level、NVIDIA 的稠密部分）：

$$
\mathrm{Gate} = A W_1,\quad
\mathrm{Up} = A W_2,\quad
\mathrm{act} = \mathrm{SiLU}(\mathrm{Gate}) \odot \mathrm{Up},\quad
y = \mathrm{act}\, W_{\mathrm{down}}
$$

本文符号（四篇原文用过 $K$、$N$、$D$ 等不同字母，这里统一如下）：

| 符号 | 含义 | 形状 |
|------|------|------|
| $M$ | token 数（`batch × seq`；MoE 里常是 sorted 后的 routed token–expert 对数） | — |
| $D$ | hidden dim（模型宽）。Tile-Level 称 $K$，Prime Flash 后文有时也用 $K$ 表示 $D$ | — |
| $H$ | FFN 中间维（`intermediate_size` / `moe_intermediate_size`） | — |
| $N$ | **第一段 GEMM 的输出列维**。Gate / Up 分开算时 $N = H$；拼成 $[\mathrm{Gate} \mid \mathrm{Up}]$ 时 $N = 2H$ | — |
| $t$ | token（或 routed pair）下标 | $0 \le t < M$ |
| $j$ | 中间维列下标 | $0 \le j < H$ |
| $A$ | 输入激活 | $M \times D$ |
| $W_1, W_2$ | Gate / Up 权重 | $D \times H$ |
| $\mathrm{Gate}, \mathrm{Up}, \mathrm{act}$ | 门控、上投影、SwiGLU 输出 | $M \times H$ |
| $W_{\mathrm{down}}$ | Down 权重 | $H \times D$ |
| $y$ | MLP / expert FFN 输出 | $M \times D$ |

CUTLASS / CuTe 里 GEMM 写成 $C_{M \times N} = A_{M \times K} B_{K \times N}$，下文的 $N$ 就是上表「第一段 GEMM 的输出列维」，**不是** hidden dim。沿 $N$ 切 tile = 沿输出列切块。

MoE 只是每个 routed $(t, e)$ 换一套 $(W_{1,e}, W_{2,e})$，最后按 routing weight 求和。W8A8 / MXFP8 路径上，$\mathrm{act}$ 之后往往还要 **quantize（+ transpose / scale）** 再喂 Down。

未融合时，典型 HBM 往返是：

1. 写出 Gate、Up（或拼在一起的 $2H$）
2. 读回来做 SwiGLU
3. 写出 $\mathrm{act}$
4. （FP8 / MXFP8 / NVFP4 等场景）再读 $\mathrm{act}$ 做 quantize，写出低精度 $\mathrm{act}$ + scale
5. 读低精度 $\mathrm{act}$ 做 Down

`torch.compile`无法实现融合，因为要跨 **两套不同 weight 的 GEMM**，再接逐元素门控。四篇都认为必须手写 tile / CTA 级融合。

## 2. 两条硬约束（所有融合都绕不开）

Prime Flash 把问题说得最干净。要把 $\mathrm{act}$ 留在片上，**算出它的 CTA 必须自己用掉它**。

**问题 1：SwiGLU 要配对的两列。**  
$\mathrm{act}[t,j]$ 需要 $\mathrm{Gate}[t,j]$ 和 $\mathrm{Up}[t,j]$。自然 $[\mathrm{Gate} \mid \mathrm{Up}]$ 布局把输出排成 $N = 2H$ 列：左边 $H$ 列全是 Gate，右边 $H$ 列全是 Up，所以同一 $j$ 的两半隔了 $H$ 列（下标 $j$ 与 $j+H$）。

GEMM 不会让一个 CTA 算完整张 $M \times 2H$，而是沿输出列（$N$ 维）切成宽度 $\mathrm{TILE}_N$ 的小块（常见 64 / 128 / 256，远小于 $2H$）。每个 CTA 只负责其中一块连续列。布局不交错时，这块列几乎总是整段落在左半（只有 Gate）或右半（只有 Up）。即便碰巧跨过 $H$ 分界，拿到的也是 $\mathrm{Gate}[:,H-\varepsilon{:}H]$ 和 $\mathrm{Up}[:,0{:}\varepsilon]$，对不上同一个 $j$。因此同一 CTA 算不出 $\mathrm{act}[t,j]$。不改 layout / 调度，就要跨 CTA 换数据，或先把 Gate / Up 写回 HBM。

**问题 2：Down 要整行 $H$。**  

$$
y[t,:] = \sum_{j=0}^{H-1} \mathrm{act}[t,j]\, W_{\mathrm{down}}[j,:]
$$

只拿着 $j$ 的一个切片，写不出任何一个完整输出元素。要融合 Down，必须二选一：让一个 CTA 拥有完整中间行，或接受跨 CTA 的部分和归约。

四篇对问题 1 **全部解决**；对问题 2 只有 Prime Flash 和 Alpha-MoE 动手，而且解法相反。

```text
            Gate GEMM ──┐
                        ├─ SwiGLU ─ (quantize?) ─ Down ─ (combine / AllReduce)
            Up   GEMM ──┘
                 ▲ 问题1：gate/up 必须共计算单元
                                    ▲ 问题2：谁拥有完整 H
```

## 3. 相同点

### 3.1 目标一样：提高算术强度，别让 Tensor Core 空转

未融合时激活 / 量化是 memory-bound。融合消掉中间量之后，计算强度（AI）上升，一部分配置从 memory-bound 跨到 compute-bound。*Tile-Level* 这篇论文把这量化成：消掉 $4MN$ 个 BF16 中间元素，计算强度（AI）涨 6–247%。NVIDIA / Prime Flash / Alpha-MoE 说的是同一句话，只是中间量分别叫 activation、BF16 再量化、W8A8 scale。

### 3.2 问题 1 的解法相同：改「谁和谁落在同一个 tile」

没有人靠运行时跨 CTA 交换 gate / up。四家都让 **同一 CTA（或同一 thread）在寄存器 / accumulator / smem 里同时看到配对**，差别只在交错发生在哪一层：

| | 交错发生在哪 | 要不要改全局存储 |
|--|--------------|------------------|
| NVIDIA | weight **列**交错，GEMM epilogue 里算 GLU | 要（一次性 repack） |
| Tile-Level K2 | $W_1,W_2$ 列交错成 $W_{\mathrm{fused}}$，EVT 里 `PairMulStore` | 要 |
| Tile-Level K1 | **不交错**；同一 CTA 顺序算 Gate → Swish → Up | 不要 |
| Alpha-MoE | 按 **8 行**交错，对齐 Hopper WGMMA 寄存器映射 | 要 |
| Prime Flash | 仿射地址编进 **TMA tensor map**，硬件 gather | **不要**（消费标准 $[E,N,K]$） |

NVIDIA / Tile-Level K2 / Alpha-MoE 都是 **列（或 8 行）交错**：把 $\mathrm{Gate}[:,j]$ 和 $\mathrm{Up}[:,j]$ 排进同一段连续列。这样算出 $\mathrm{act}[t,j]=\mathrm{SiLU}(\mathrm{Gate}[t,j])\odot\mathrm{Up}[t,j]$ 时，两个操作数已经在**同一个 CTA / thread 的寄存器或 accumulator 里**，不必向别的 CTA 要数据，也不必先写 HBM。得到这种布局的手段是对 weight 做一次 permute（NVIDIA 原文叫 repack），init / load 时做完即可，不是每个 iteration 做，也不是必须从 checkpoint 启动。Prime Flash 把同一仿射关系推到 TMA 描述符上，存储仍是 $[\mathrm{Gate} \mid \mathrm{Up}]$，加载时才交错，省掉预处理。Tile-Level K1 是唯一的「时间重叠」路线：不交错，用 Pingpong 空窗把 Swish 藏进 Up 的 TMA load。

### 3.3 量化融进 epilogue 是同一招，用途不同

NVIDIA（训练）和 Prime Flash / Alpha-MoE（推理）都把 quantize 从独立 memory-bound kernel 收进 GEMM / SwiGLU epilogue：

- NVIDIA：MXFP8 写出量化 + 反传用 transpose；NVFP4 顺带 amax。为了 **下一层低精度 GEMM 和反向**。
- Prime Flash：MXFP8 在 smem 里当场出 e4m3 + e8m0，立刻喂 **同一 kernel 的 Down**。
- Alpha-MoE：W8A8，SwiGLU 之后量化，立刻喂 **同一 block 的 Persistent Down**。
- Tile-Level 没做量化（只评 BF16），但作者明确预期 FP8 / INT8 下激活相对更贵，融合更划算——和另外三篇的动机一致。

### 3.4 融合收益：怎么评估、何时不划算

四篇都不认为融合一定更快，但评测量的不是同一层，数字不能横比。各自的不划算边界写在下面各小节里。

四套评测对照：

| | 测什么 | 基线 | GPU | 含 Down？ | 含通信 / 反向？ |
|--|--------|------|-----|-----------|-----------------|
| Tile-Level | 稠密 MLP kernel（Up+Gate + SwiGLU） | eager cuBLAS + 独立 SwiGLU；`torch.compile` | H100 | 否 | 否 |
| NVIDIA | 训练 GroupGEMM + 激活 + 量化；再报到预训练 | TE 未融合路径 | GB200 | 否 | 反向有 dActivation；端到端含 Graph / EP·DP |
| Prime Flash | MoE 前向（up + SwiGLU + down） | `grouped_mm` / `scaled_grouped_mm`；per-expert loop | B200 | 是（fused 或 split） | routing / sort 在计时外；CUDA Graph replay |
| Alpha-MoE | MoE TP megakernel；再报到 serving | vLLM / SGLang 的 Triton MoE | H100 | 是 | standalone 无 AllReduce；E2E 有 |

#### 3.4.1 Tile-Level：$M/D$ 越大，融合收益越大

单卡、无 TP，Qwen-2.5 的 $(D,H)$，随机 BF16。$M \in \{256,512,1024,2048,4096\}$。原文 $(K,N)=(D,H)$。

未融合时 Gate / Up 各写一次、再各读一次，中间量流量 $4MH$ 个 BF16。融合后只留 $A$、两份 weight 和 $\mathrm{act}$。中间量相对 weight 的体积比：

$$
\frac{MH}{DH} = \frac{M}{D}
$$

$M/D$ 大，表示 Gate/Up 中间量相对 weight 更重，消掉这趟 HBM 往返更值。但 $M$ 和 $D$ 都能改这个比值，要分开看。

**轴 1：固定 $M$，换模型（改 $D$）。** $M/D$ 越大，融合收益越大。模型变大是 $D$ 变大，比值变小，收益下降：0.5B 峰值 2.47×，72B 大 batch 0.99×。标题和表里「随模型下降」都指这一轴。

**轴 2：固定模型，加大 $M$。** $M/D$ 也会变大，加速比却不一定涨（0.5B：2.47× → 2.15×）。原因不在 SwiGLU（它一直是 memory-bound），而在它前面的两段稠密 GEMM $A W_1$、$A W_2$（不是 GroupedGEMM，也没测 Down）。$M$ 变大后 weight 复用变好，这两段更接近 compute-bound，整段 MLP 从卡 HBM 变成卡 Tensor Core。融合只削得掉 SwiGLU 那截访存，GEMM 已经吃满时墙上时间就几乎不动。

| 模型 | $D$ | $H$ | $M/D$ at $M{=}256$ | $M/D$ at $M{=}4096$ | 峰值 vs eager | $M{=}4096$ |
|------|-----|-----|---------------------|----------------------|---------------|------------|
| 0.5B | 896 | 4864 | 0.29 | 4.57 | **2.47×**（K2） | ~2.15× |
| 1.5B | 1536 | 8960 | 0.17 | 2.67 | 1.77× | ~1.35× |
| 14B | 5120 | 13824 | 0.05 | 0.80 | 1.32× | ~1.11× |
| 72B | 8192 | 29568 | 0.03 | 0.50 | 1.25× | **0.99×** |

轴 1 上收益下降，还有两件叠加：

1. **可融的那段变短。** SwiGLU + 物化占 MLP 时间：0.5B 上 30–37%，72B 只剩 8–9%。
2. **大模型上两段 GEMM 更重。** 消 $4MH$ 对算术强度的提升：0.5B 最高 +247%，72B 只剩 +6–76%。20 组里基线 7 组 memory-bound，融合后剩 4 组。2.0–2.5× 都出现在「未融合卡带宽、融合后卡 Tensor Core」。0.5B、$M=4096$ 利用率 36.9% → **79.5%**。同一 CTA 既要 Gate 又要 Up，超大 GEMM 上 tiling 不如 cuBLAS，约 1–3% 计算开销；72B、$M=4096$ 中间量已不值这几个点，变成 0.99×。

**fusion efficiency** $=\Delta t_{\mathrm{actual}} / \Delta t_{\mathrm{memory}}$：0.5B 上 K1 ≈ 99%、K2 ≈ 107%（store 重叠超线性）；14B / 72B 掉到 69–77%。

`torch.compile` 相对 eager 是 0.34–0.94×，用来证明编译器融不了两个不同 $W$，不是和 2.47× 同一条曲线。限制：无端到端、只 BF16、没比 TensorRT-LLM。

#### 3.4.2 NVIDIA：kernel 一层、训练一层，两套账

Microbenchmark（GB200，相对 TE **未融合**路径，多种激活）：前向最高约 **1.3×**，反向最高约 **2.1×**。反向更高，是因为 dActivation + 量化 / 转置本来更 memory-bound，融进 epilogue 省下的往返相对更重。

他们不满足于 kernel 倍数，还报了全栈预训练：

| 设定 | 端到端 |
|------|--------|
| DeepSeek-V3 | 约 **+8%** |
| GPT-OSS | 约 **+93%** |

同一套 fused GroupGEMM，端到端差一个数量级。解释是：GPT-OSS 路径上 **CPU 拿 per-expert token 数 + 多次 launch** 暴露得更重，sync-free + 整 iteration CUDA Graph 的贡献大于「GLU 少写几次 HBM」。DeepSeek-V3 计算 / 通信已经更满，kernel 融合只能切出个位数。

为把 kernel 收益接到训练吞吐，他们还留了 Dynamic Scheduling 和 Cluster Margin，故意少占 SM，方便和 EP / DP 通信重叠。所以 NVIDIA 的「收益」是三层叠起来的：**epilogue 少访存 + 去掉 host sync + 和通信并发**。只拿 1.3× 去对 Tile-Level 的 2.47×，比的不是同一件事。

没有像 Tile-Level 那样按 $M/D$ 扫模型尺度；也没有单独拆「量化融合贡献了多少」。wgrad 仍未融合，反向加速里没有这块。

#### 3.4.3 Prime Flash：少写 $\mathrm{act}$ 的收益 vs split-K 归约的代价

B200。形状 $E{=}32$，top-k${=}4$，$D{=}2048$，$H{=}1024$（原文 $K{=}D$，$N{=}2048$ 是第一段 GEMM 的 $N{=}2H$）。基线已是 `grouped_mm`（bf16）/ `scaled_grouped_mm`（MXFP8），不是 per-expert for-loop（loop 只当第三条曲线）。Routing / sort / gather / scatter **在计时外**；两边 CUDA Graph replay，报的是 GPU 时间。

文中总括：相对 grouped GEMM 最高约 **2.4×**，4k–128k token 大约 **2.3×**。

真正的评估论点不是「融合永远 2.3×」，而是 fused / split 两笔账：

| | 每个 routed $(t,e)$ |
|--|---------------------|
| 省下的 $\mathrm{act}$ | $H$ 个值：bf16 **2 KB**，mxfp8 **1 KB** |
| fused 多付的归约 | $C{=}H/128{=}8$ 条宽 $D$ 的部分输出：8 × 4 KB = **32 KB** |

小 token 时 `out` 还在 L2，32 KB 归约便宜，一次 launch + 不写 $\mathrm{act}$ 赢（`split=False`）。token 变多、累加器局部性变差，归约随 $M$ 涨、写一次 $\mathrm{act}$ 不涨，就切到 split（默认）。4k–128k 上宣布的 ~2.3×，走的是 **默认 split**：仍有 Trick 1（gate/up 交错）和片上 SwiGLU，但 Down 不再 split-K。

MXFP8 另画了一张基线：up 仍是 MXFP8，SwiGLU 输出不 requantize、直接进 bf16 `grouped_mm`。这张图量的是 **HBM 上 requantize 那一趟的价钱**；fused kernel 把量化收在片上，所以即使用「更便宜的」基线比，也能看到中间 requantize 有多贵。

限制：计时不含 routing；没有端到端 serving；fused 默认不作为扫全区间的推荐。

#### 3.4.4 Alpha-MoE：standalone 大头在 Down，端到端被 AllReduce 稀释

两层：

**Standalone kernel**（DeepSeek 形状，TP16，256 experts + 1 shared，每卡 $H_{\mathrm{shard}}{=}128$，$D{=}7168$）。基线是当时 vLLM / SGLang 的 Triton MoE。各 batch、各种 expert 均衡都更快，文中写最高约 **2×**（200% speed improvements）。H100、batch 8192 的分层分解指出：**最大头是 Persistent Down**，不是 SwiGLU。这和「高 TP 下 Down 的 $K$ 太瘦、未融合时带宽吃不满」一致——融合收益来自 $\mathrm{act}$ 住 smem + 算存重叠，而不是消 Gate/Up 中间量（那块在高 TP 上已经不大）。

**端到端 serving**（Qwen3-Next-80B、DeepSeek-R1 vs SGLang）：

| 指标 | 平均 |
|------|------|
| Throughput | **+10.0%** |
| TTFT | **+19.7%** |
| ITL | **+8.6%** |
| E2E | **+9.1%** |

DeepSeek-R1 / gsm8k：精度不掉（0.960 → 0.975），输出吞吐 1078 → 1130 token/s。

Standalone ~2× 变成 E2E ~+10%，因为 routing 和跨卡 AllReduce **不在 megakernel 里**。高 TP 下 AllReduce 往往才是层时间的大头，kernel 再快也只能切计算那一段。TTFT 涨得比 ITL 多，更像 prefill（计算更重）吃到融合，decode 仍偏通信。

他们没有 $M/D$ 扫描，也没有 2 KB vs 32 KB 那种显式字节账；评测假设是「TP 已经把 $H$ 切到 128–256」。shard 不够瘦时 Persistent Down 不成立，这套数字不适用。

#### 四套数字并排放时要记住什么

- **2.47× / 2.4× / 2× / 1.3×** 基线不同（eager cuBLAS vs grouped_mm vs Triton vs TE），GPU 代际不同，融到的算子深度不同。
- Tile-Level 的自变量是 **模型尺度 $D$**；Prime Flash 是 **token 数 vs 归约是否住 L2**；Alpha-MoE 是 **TP 把 $H$ 切多瘦 + 通信占多少**；NVIDIA 是 **host 是否挡 Graph**。
- 只有 NVIDIA 和 Alpha-MoE 报了端到端；前者是预训练吞吐，后者是推理 serving，也不能互比。

## 4. 不同点

### 4.1 场景：决定了「还要额外解决什么」

| | NVIDIA | Tile-Level | Prime Flash | Alpha-MoE |
|--|--------|------------|-------------|-----------|
| 训练 / 推理 | **训练**（前向 + 反向） | 推理，只前向 | 推理，只前向 | 推理，只前向 |
| 稠密 / MoE | 两者都做 | **稠密** | **MoE** | **MoE** |
| 并行 | 预留和 EP/DP 通信重叠 | 单卡，无 TP | 单卡 grouped GEMM（routing 在计时外） | **高 TP**（AllReduce 在 kernel 外） |
| 硬件 | GB200 / CuTe DSL | H100 SM90 / CUTLASS | B200 / 手写 tcgen05 | Hopper / WGMMA |
| 精度 | BF16 + MXFP8 / NVFP4 | BF16 | bf16 + MXFP8 | FP8 W8A8 |

训练多出来的东西（只有 NVIDIA 碰）：

- **dActivation** 融进反向 GEMM epilogue
- **sync-free GroupGEMM**：每组 token 数放 GPU，去掉 host 拿 shape，才能整 iteration CUDA Graph
- wgrad 仍未融合

推理 MoE 多出来的东西（Prime Flash / Alpha-MoE）：

- token gather / scatter、top-k 加权
- 要不要把 Down 和 combine 收进同一 kernel

高 TP 多出来的东西（只有 Alpha-MoE 当主问题）：

- 中间维本卡 shard 变得很小 → Persistent Down 反而可行
- 跨卡 AllReduce **不融**，所以端到端 +10% 远小于 standalone 最高 2×

### 4.2 停手位置：融到哪一步

按计算图从左到右：

```text
Up+Gate GEMM → SwiGLU → quantize → Down → 本卡 combine → AllReduce / 通信
     │              │         │        │         │              │
     └─ 四家都到 ───┴─ 三家 ─┴─ 两家 ─┴─ 一家    没人融进同一 kernel
        (K1/K2/epilog)   (除 Tile-Level)  (Prime+Alpha) (Alpha)
```

- **Tile-Level**：停在 $\mathrm{act} = \mathrm{SiLU}(\mathrm{Gate})\odot\mathrm{Up}$。Down 仍是另一次 GEMM。这是最干净的「问题 1 only」。
- **NVIDIA**：停在 GroupGEMM + 激活 + 量化 / 转置（以及反向 dActivation）。**不把 Down 收进 megakernel**。训练还要写梯度，fused up+down 更难。
- **Prime Flash**：试图连 Down 一起融；账算不过就退回 split（$\mathrm{act}$ 写一次，$C=1$）。
- **Alpha-MoE**：连本卡 combine 一起融；routing 和 AllReduce 故意留在外面。

### 4.3 问题 2：融 Down 的两种相反体制

这是四篇里最值得对齐的分歧。

**Prime Flash：中间维太大，CTA 只切到一片。**  
$C = H/128$（默认 $H{=}1024$ 则 $C{=}8$）。Down 做成 split-K，部分输出往全局 `out` 上 `red.global.add` / `cp.reduce.async.bulk`。融合的代价是归约流量（~32 KB / pair）大于省下的 $\mathrm{act}$（2 KB）。所以默认 **split**，fused 只在小 token、L2 还能住下累加器时赢。

**Alpha-MoE：高 TP 把中间维切瘦。**  
DeepSeek TP16 每卡 `moe_intermediate_size = 128`，整段 Up+Gate 结果能进 smem。一个 block 拥有 **完整的本卡中间行**，Down 在同一 block 里跑完，不需要 split-K。问题 2 被并行策略切没了，不是被归约算法解掉的。Profiling 显示加速的大头是 Persistent Down，不是 SwiGLU。

对照：

| | 本卡 $H$ 大（无 TP / 低 TP） | 本卡 $H$ 很小（高 TP） |
|--|------------------------------|------------------------|
| 代表 | Prime Flash fused | Alpha-MoE |
| CTA 拥有 | $H$ 的一片 | 完整本卡中间行 |
| 融 Down 的手段 | split-K + 全局原子加 | $\mathrm{act}$ persistent 在 smem |
| 主要税 | 归约带宽 | smem 容量 / occupancy |
| 退路 | `split=True`，$\mathrm{act}$ 写一次 | 不走这条 megakernel |

NVIDIA 和 Tile-Level 不进这张表：他们根本不融 Down。

### 4.4 问题 1 的实现粒度

同一家族，硬件接口不同：

- **列交错 / $W_{\mathrm{fused}}$**（NVIDIA、Tile-Level K2）：GEMM 输出 $N$ 维变成 $2N$ 或「半 tile input + 半 tile gate」。Epilogue / EVT 做逐元素门控。预处理一次。
- **8 行交错**（Alpha-MoE）：对齐 WGMMA「每个 thread 隔 8 行持有两块」的寄存器图，粒度比 128 列 tile 更细，落在 **thread** 而不是 CTA tile。
- **TMA 仿射 gather**（Prime Flash）：地址对 $(r, b \bmod 2, \lfloor b/2 \rfloor, e)$ 仿射，编进 tensor map。256 列 accumulator 里 0–127 gate、128–255 up。存储保持 `[E,N,K]`。
- **时间重叠、不改 layout**（Tile-Level K1）：顺序两段 GEMM，Swish 塞进 Pingpong consumer 空窗。大 batch、SM 已饱和时，不必为了 occupancy 去扩成 $[M,2N]$。

没有哪一种严格更优：小 batch 要 occupancy（K2 / 交错后 grid 变大）；大 batch 要 epilogue 效率（K1）；不想动 checkpoint 布局就用 TMA gather；Hopper 上要对齐 WGMMA 就用 8 行。

### 4.5 系统层：通信、Graph、调度

| | NVIDIA | Tile-Level | Prime Flash | Alpha-MoE |
|--|--------|------------|-------------|-----------|
| CUDA Graph | **整 iteration sync-free** 是卖点 | 不讨论 | benchmark 用 Graph replay；kernel 本身不解决 host shape | 不强调 |
| 和通信重叠 | Dynamic Scheduling + Cluster Margin，给 EP/DP 留 SM | 无 | 无（单 kernel 内 producer/consumer） | AllReduce 在外，不重叠进 megakernel |
| 多 kernel 衔接 | 三类 fused kernel + 未融合 wgrad | 单 kernel | fused 一发；split 用 **PDL** 把 down 序言和 up 收尾重叠 | persistent 单 kernel |

NVIDIA 端到端数字（尤其 GPT-OSS +93%）不能拿来和另外三篇的 kernel 倍数比：那是 **CPU 不再挡 Graph** 的收益。Tile-Level 的 2.47×、Prime Flash 的 2.4×、Alpha-MoE standalone 的 ~2× 才比较接近「少写中间量」这一档。

### 4.6 收益曲线为什么长得不一样

- **Tile-Level**：收益随 **模型变大** 单调下降。小模型 / 小 batch 最赚（中间量占比高，且基线更 memory-bound）。
- **Prime Flash**：收益随 **token 数** 在 fused / split 之间切换。归约随 token 涨，写 $\mathrm{act}$ 不涨。
- **Alpha-MoE**：收益随 **TP 把 shard 切多瘦** 出现。切不瘦就塞不进 smem，Persistent Down 不成立。
- **NVIDIA**：kernel 倍数中等，端到端取决于原来 CPU / launch 暴露多少。

数字不能横比的原因：基线不同（eager cuBLAS vs TE unfused vs grouped_mm vs Triton serving）、是否含 routing / AllReduce、是否含反向、GPU 代际不同。

## 5. 一张总表

| 维度 | NVIDIA Fusion Kernels | Tile-Level Overlap | Prime Flash MoE | Alpha-MoE |
|------|----------------------|--------------------|-----------------|-----------|
| 场景 | 训练，稠密 / MoE | 稠密推理 | MoE 推理 | MoE + 高 TP 推理 |
| 硬件 | GB200，CuTe DSL | H100，CUTLASS 3.x | B200，手写 | Hopper，WGMMA |
| 问题 1 | 列交错 + epilogue | K1 时间重叠；K2 列交错 + EVT | TMA map 加载时交错 | 8 行交错对齐寄存器 |
| 问题 2 | 不碰 | 不碰 | split-K，或退回写 $\mathrm{act}$ | TP 切瘦后 smem persistent |
| 量化 | MXFP8 / NVFP4 进 epilogue，含反传 transpose / amax | 无 | MXFP8 片上当场量化喂 Down | W8A8 量化喂 Down |
| 反向 | dActivation 融合；wgrad 不融合 | 无 | 无 | 无 |
| 动态 shape | GPU 侧 token 计数，sync-free Graph | 静态 dense GEMM | grouped，routing 在外 | grouped + TP |
| 宣称加速 | kernel 1.3–2.1×；DSV3 +8%，GPT-OSS +93% | vs eager 最高 2.47× | vs grouped_mm 约 2.3–2.4× | vs Triton 最高 ~2×；E2E ~+10% |
| 融合何时不划算 | 本来就不 CPU-bound 时，端到端头小 | 大模型大 batch | 归约挤出 L2 | 中间维 shard 不够瘦 |

## 6. 可以抽出的设计原则

1. **先满足问题 1。** 用 layout（列 / 8 行 / TMA gather）或时间重叠（Pingpong），让 gate 和 up 共计算单元。图级融合做不到。
2. **量化跟着激活走。** 低精度路径上，独立 quantize kernel 往往和激活一样贵；能进 epilogue 就别再扫一遍 BF16。
3. **问题 2 看本卡 $H$ 有多大。**  
   - $H$ 小（高 TP）：$\mathrm{act}$ 住 smem，Down 同 block（Alpha-MoE）。  
   - $H$ 大：要么不融 Down（Tile-Level、NVIDIA），要么 split-K 并准备好按 token 数退回物化（Prime Flash）。
4. **训练多出来的瓶颈经常是 host，不是 HBM。** 动态 expert 负载 + launch 次数会挡住 CUDA Graph；sync-free 的收益可以大于融合本身。
5. **数字跟基线和是否含通信走。** Kernel 2× 和端到端 +8% / +10% 说的不是同一层；AllReduce、routing、wgrad、attention 都可能把瓶颈搬走。

一句话收束：

> 四篇共享「GLU 要共 tile」这一招；差在停手位置。只做推理、不管 Down，就是 Tile-Level；训练还要量化、反向和 Graph，就是 NVIDIA；单卡 MoE 还想吞 Down，就要付 split-K 的税（Prime Flash）；高 TP 把 Down 的 $K$ 切瘦了，才能把 Down 做成 smem-resident 的第二段 GEMM（Alpha-MoE）。
