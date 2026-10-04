# Dion3：全栈加速正交更新

> 原文：Amsel 等，*Dion3: Full-stack orthogonal updates*（[arXiv:2608.11612](https://arxiv.org/html/2608.11612)，2026-08-12）
> 本地：[Dion3 OCR 稿](../../../../markdowns/papers/Dion3-Full-Stack%20Orthogonal%20Updates.pdf_by_PaddleOCR-VL-1.6.md)（已按 arXiv HTML 改正过）
> 实现：[microsoft/dion](https://github.com/microsoft/dion)、[Dao-AILab/gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz)
> 相关：[`muon_blog.md`](./muon_blog.md)

Dion3 降低 Muon 每一步的正交化成本。训练损失不差于 Muon。大模型上，优化器步最多约快 6 倍。

写法接近 ASD-STE100：短句、一句一事、术语先定义再使用。学术名词（Muon、polar、Gram 矩阵）保留。

---

## 1. 术语

| 词 | 含义（本文只用这一个意思） |
|---|---|
| 权重矩阵 \(W\) | 一层里的二维参数，形状 \(n\times m\) |
| 梯度 \(G\) | 当前步对 \(W\) 的梯度 |
| 动量矩阵 \(M\) | 梯度的指数滑动平均 |
| 正交化 / polar | 若 \(X=U\Sigma V^\top\)，则 \(\mathrm{polar}(X)=UV^\top\)。作用：平衡更新的奇异值 |
| Newton–Schulz (NS) | 用 5 次矩阵多项式近似 polar。复杂度约 \(O(n^3)\) |
| 纵横比 \(\alpha\) | \(\alpha=m/n\)（约定 \(n\le m\)）。\(\alpha=1\) 为正方。\(\alpha\) 越大，矩阵越扁 |
| 选择比例 \(f\) | 每步拿来正交化的行（或列）比例。\(f=1\) 等于 Muon |
| 优化器步时间 | 只计 `optimizer.step`，不计前向和反向 |

**Muon 一步：**

1. \(M \leftarrow \mu M + G\)
2. \(W \leftarrow W - \eta\,\mathrm{polar}(M)\)

**NorMuon：** 先做 polar，再用行二阶矩缩放每一行，最后把 Frobenius 范数拉回与 Muon 相同。额外计算相对 polar 很小。

---

## 2. 问题

Muon 常用更少步达到同一损失。但每一步更贵。

贵的原因有两个：

1. **计算。** polar 是立方复杂度。Adam 是逐元素、线性复杂度。
2. **通信。** FSDP 把 \(M\) 分片到多卡。polar 需要先拼成完整矩阵。这需要 all-to-all。

Kimi K2、GLM-5 用过 Muon。那些训练依赖特定架构和并行方式。换模型或换集群后，Muon 仍可能太慢。

论文目标：在多种模型、多种并行下，降低正交化成本。

---

## 3. Dion3 做了四件事

四件事可以单独用。合在一起更快。

1. **Gram Newton–Schulz：** 改 NS 的计算顺序。数学结果与标准 NS 相同。
2. **对称 GEMM kernel：** 只算下三角，再拷到上三角。
3. **选行更新：** 每步只正交化一部分行。
4. **Megabatch：** 同一形状的矩阵打成一批再通信。

两层软件：

- `gram-newton-schulz`：替换 Muon 的 NS。含 CuteDSL kernel。
- `dion`：优化器、选行规则、分布式通信。可替换 Muon。

---

## 4. Gram Newton–Schulz

标准 NS 直接在大矩阵 \(X\in\mathbb{R}^{n\times m}\) 上迭代。每轮多次矩形乘法。

Gram 版本用恒等式：

\[
\mathrm{polar}(X)=(XX^\top)^{-1/2}X
\]

步骤：

1. 算小 Gram 矩阵 \(XX^\top\)，形状 \(n\times n\)。
2. 在这个小对称矩阵上迭代，近似 \((XX^\top)^{-1/2}\)。
3. 把结果乘回 \(X\)。

矩形乘法只在开头和结尾各一次。\(\alpha\) 越大，节省越多。

典型设定：\(T=5\)，\(\alpha=4\)（MLP 中间维约为 hidden 的 4 倍）。相对带对称 GEMM 的标准 NS，约少 55% FLOP。相对不带对称 GEMM 的常见实现，约少 68%。

\(\alpha=1\) 时退回标准 NS。原因：启动的 GEMM 更少，墙钟时间更短。

**稳定问题。** 半精度下，\(XX^\top\) 会出现虚假负特征值。NS 对负数会发散。

**做法：** 在第 3 轮 restart。用当前近似重算 Gram 矩阵。把 \(Q\) 重置为单位阵。计算用 float16，不用 bfloat16。

---

## 5. 对称 GEMM

\(XX^\top\) 和 \(A^2\) 是对称的。kernel 只算下三角和主对角线。然后把下三角拷到上三角。

目标硬件：Hopper、Blackwell。大矩阵上相对 cuBLAS 约 2 倍。

Gram NS 的对称乘法比标准 NS 多。所以这个 kernel 对 Gram NS 收益更大。

---

## 6. 选行更新（会改优化轨迹）

每一步：

1. 选 \(k=\lceil fn\rceil\) 行。选 \(\ell_1\) 范数最大的行。
2. 只对这块 \(k\times m\) 子矩阵做 polar。
3. 只更新这些行的 \(W\)。
4. 只用 \(\mu\) 衰减这些行的 \(M\)。其他行不衰减。这叫 error feedback。

推荐 \(f=1/4\) 或 \(f=1/8\)。

选行还是选列：

- 权重沿某维分片：沿同一维选。
- 否则：选较短的那一维。
- 分布式默认：每个 shard 内选 top-\(f\)。全局选择可选，但要多一次同步。

**学习率。** 只更新 \(f\) 比例的行，有效步长变小。保持更新的 Frobenius 范数不变，用：

\[
\eta'=\eta/\sqrt{f}
\]

例子：NorMuon 用 \(\eta=0.01\)。则 \(f=1/4\) 时用 \(\eta=0.02\)。动量系数仍用 \(\mu=0.9\)。

**实现注意：**

- 选行会打断编译器的权重更新融合。用自定义 Triton kernel 做衰减和更新。
- NorMuon 的归一化在 float32 里做。
- 小模型上 kernel 启动次数变多。用 CUDA Graph 捕获并回放。

\(f=1\) 时，轨迹几乎等于 Muon / NorMuon。

---

## 7. Megabatch

FSDP 下，polar 前要拼 \(M\)。朴素做法：按 `world_size` 一批一批做。通信轮次约为 \(O(N/\texttt{world\_size})\)。\(N\) 是需要正交化的矩阵个数。每轮启动有固定开销。小消息也吃不满带宽。

Megabatch：同一形状的所有矩阵打成一批。Transformer 只有少数几种权重形状。通信轮次变为 \(O(1)\)，与深度无关。

Megabatch 只改数据何时移动。不改 checkpoint 格式，不改正交化公式。

何时有效：矩阵小（NS 便宜），且每张卡上同形状矩阵很多。例：1B 模型、8 卡 FSDP，优化器步从 80.7 ms 降到 52.1 ms（约 −35%）。14B 上 NS 占主导，收益约 2%–6%。

跨 pod 的数据并行还可以只同步被选中的子矩阵 \(M[\mathcal{S},:]\)。行集合 \(\mathcal{S}\) 必须能在同步 \(M\) 之前定下来（例如随机选）。

---

## 8. 结果

**质量（选行会改轨迹）**

- Gram NS + kernel：训练曲线与标准 NS 几乎相同。
- \(f=1\)：与 NorMuon 几乎重合。最终验证损失差 0.0005。
- 1B、100B tokens、ClimbMix：调好 \(\eta\) 后，\(f<1\) 的验证损失比调好的 NorMuon 低约 0.01。最低点在 \(f=1/8\)。
- 3B–14B、10B tokens、\(f=1/4\)：验证损失全面更低。14B 低 0.027。12 项下游平均：14B 高 0.7 个百分点。4B 下游低 0.3 个百分点。

作者原目标是便宜近似 Muon。损失变好是他们设定里的观察。泛化范围未完全验证。

**速度（相对标准 Muon，都开 megabatch）**

- 对称 kernel + Gram NS：密模型合计约 1.5× 或更高。高 \(\alpha\)（如 Gemma MLP \(\alpha=8\)、细粒度 MoE）约 2×。
- 再加 \(f=1/2\)：大约再快 2×。合计约 3.6×。
- 再加 \(f=1/4\)：大约再快 3.7×。合计约 6.5×。
- 7B、4 张 GH200：Muon 优化器步相对 AdamW 从约 26× 降到约 4×。Dion3 仍慢于 AdamW。差距变小。

Muon 优化器步占总训练时间：约 1% 到 17%。取决于并行是否能把 NS 藏在反向后面。

---

## 9. 使用顺序

1. 先换 Gram NS + 对称 kernel。轨迹几乎不变。
2. 打开 megabatch。尤其在通信瓶颈时打开。
3. 再降 \(f\)。从 \(1/4\) 或 \(1/8\) 开始。
4. 学习率改为 \(\eta/\sqrt{f}\)。先不要改 \(\mu\)。
5. 小模型打开 CUDA Graph。
6. 权重更新用融合 kernel。NorMuon 归一化用 float32。

**不要做：**

- 不要在半精度下跑无 restart 的朴素 Gram NS。训练会发散。
- 不要把 \(\alpha=4\) 写成 \(\alpha=4^3\)。那是 OCR 把脚注粘进公式。
- 不要假设选行一定提高下游精度。4B 上下游略差。

---

## 10. 和 Dion / Trion 的差别

Dion 先做低秩近似，再正交化。Trion 用 DCT 列代替幂迭代。Dion3 更简单：直接丢掉未选中的行。节省的 NS 计算量同类。实现和分布式更简单。error feedback 仍然保留。
