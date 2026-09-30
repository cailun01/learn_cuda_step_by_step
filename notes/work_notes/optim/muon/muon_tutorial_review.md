# muon-tutorial 核对

> 教程：Jen Wei，*Understanding the Muon Optimizer*（[bird-of-paradise/muon-tutorial](https://huggingface.co/datasets/bird-of-paradise/muon-tutorial)）
> 本地：[`muon-tutorial/README.md`](../../../../../../muon-tutorial/README.md)、[`muon-tutorial/Muon.ipynb`](../../../../../../muon-tutorial/Muon.ipynb)
> 对照：Keller Jordan 的博客和参考实现，见 [`muon_blog.md`](./muon_blog.md)

结论：教程把 Muon 的主线讲对了，Newton-Schulz 的系数和矩阵分支的动量公式也和参考实现对得上。不能把它当成正确实现来抄。伪代码和 README 里的教学函数有会改算法的错误；notebook 里矩阵参数和向量参数用了两套动量；实验把 Muon 用到了输出层，基线也没有调到同一水平。README 后半有几条使用建议，博客里没有对应证据。

---

## 1. 讲对的部分

这些和博客一致，可以保留：

- Muon 作用在隐藏层的矩阵上。更新顺序是：动量攒梯度，Newton-Schulz 近似正交化，再写回参数。
- 动机是更新矩阵的奇异值很斜，少数方向占掉步长。正交化把奇异值拉平。
- 系数 \((a,b,c)=(3.4445,-4.7750,2.0315)\)，默认 5 步。notebook 里 `zeropower_via_newtonschulz5` 的循环

  \[
  A = XX^\top,\quad B = bA + cA^2,\quad X \leftarrow aX + BX
  \]

  就是博客的五次迭代。高矩阵先转置，让 Gram 矩阵落在短边，也是对的。
- 迭代的目标不是精确的 \(UV^\top\)。notebook 从参考实现抄来的注释写得比 README 正文准确：5 步之后是 \(US'V^\top\)，\(S'\) 的对角大约散在 \([0.5,1.5]\)。
- 嵌入、输出头、偏置不该走 Muon，隐藏层矩阵才走；卷积核要先展成矩阵。这是 README 第 4、5 节的文字，和博客一致。
- 形状缩放 \(\sqrt{\max(1, n/m)}\) 是参考实现里的做法，用来把更新元素的典型大小对齐到 \(1/\sqrt{\mathrm{fan\_in}}\)。
- 除以范数是为了让谱范数不超过 1，好让多项式迭代留在收敛区间。代码用的是 Frobenius 范数（`X.norm()`）。因为 \(\sigma_{\max} \le \|X\|_F\)，这样除完之后谱范数确实 \(\le 1\)。注释里的 “spectral norm” 说的是这个保证，不是说代码算了谱范数。

矩阵分支的动量也和参考实现相同。\(\beta=0.95\) 时：

```python
momentum.lerp_(grad, 1 - beta)                 # M = β M + (1-β) G
update = momentum * beta + grad * (1 - beta)   # Nesterov：U = β M + (1-β) G
```

这就是 EMA 再做一次 lookahead。参考实现写成 `grad.lerp_(momentum, beta)`，数值相同。教程这里没有改坏。

---

## 2. 伪代码和实现不是同一个算法

notebook 开头的 “Muon sudo code” 和后面的 `Muon` 类对不上。按伪代码实现，会得到另一个优化器。

### 2.1 动量公式写了两套，还多了一个 dampening

伪代码的输入里有 dampening \(\tau\)，更新写成：

```text
b_t ← μ · b_{t-1} + (1-τ) · g_t
若 nesterov：b_t ← g_t + μ · b_t    # 或者 b_t ← (1-μ)·g_t + μ·b_t
```

旁边那两个 Nesterov 式被写成可以互换。它们不是同一个更新。

| | 缓冲 | Nesterov 当步更新 |
| --- | --- | --- |
| 参考实现、教程的矩阵分支 | \(M=\beta M+(1-\beta)G\) | \(U=\beta M+(1-\beta)G\) |
| PyTorch SGD（dampening = 0） | \(B=\mu B+G\) | \(G+\mu B\) |
| 伪代码的另一个“或者” | 没写清缓冲 | \((1-\mu)G+\mu B\) |

\(\tau\) 在类的参数里不存在，循环里也没有用到。矩阵分支走第一行。向量分支走第二行（见下一节）。伪代码把这两套并排放着，读的人无法知道该实现哪一个。

另外，伪代码在 \(t=1\) 时跳过动量累积，直接用 \(g_t\)。参考实现从 \(M_0=0\) 起每步都做 EMA，第一步就是 \(M_1=(1-\beta)G_1\)。

### 2.2 权重衰减在伪代码里被下一行盖掉

伪代码先写

```text
θ_t ← θ_{t-1} · (1 - γλ)
```

最后又写

```text
θ_t ← θ_{t-1} - γ · b_t
```

第二行的右边仍是 \(\theta_{t-1}\)，第一行的衰减结果没有被用到。Python 实现是对的：先 `p.mul_(1 - lr * weight_decay)`，再 `p.add_(update, alpha=-lr)`，这是 AdamW 那种 decoupled weight decay。默认 `weight_decay=0`，所以教程自己的实验没有踩到这条。

---

## 3. `Muon` 类里的实现问题

### 3.1 矩阵和向量用了两套动量

`p.ndim >= 2` 时走 Keller 的 EMA + Nesterov。`p.ndim < 2`（偏置、Norm 的 gain）时是：

```python
buf.mul_(momentum).add_(grad)          # B = μ B + G
if nesterov:
    buf = grad + momentum * buf        # 临时量，不写回缓冲
p.add_(buf, alpha=-lr)
```

这是 PyTorch SGD 在 dampening = 0 时的 Nesterov，缓冲的递推和矩阵分支不同。同一个 `momentum=0.95` 在两边意义不一样：

- 矩阵分支里，梯度每次以 \(1-\beta=0.05\) 的权重进入缓冲；正交化还会把尺度抹掉，学习率直接对应谱范数。
- 向量分支里，梯度以权重 1 进入缓冲，缓冲幅度大约是梯度的 \(1/(1-\mu)\approx 20\) 倍，再乘学习率写回去。正交化不会帮它把尺度拉回来。

博客的做法是向量参数改用 AdamW，并单独设学习率。教程用这套 SGD 把偏置和权重绑在同一个 `lr=0.01` 上。

`buf = grad + momentum * buf` 只改了局部变量，没有把 Nesterov 的结果写进 `state['momentum_buffer']`。这点和 PyTorch SGD 一致：缓冲里存的是 heavy-ball，当步更新是临时算出来的。

### 3.2 卷积的形状缩放用错了维度

参考实现先把 4 维卷积核展成 `(out, fan_in)`，再用**展平之后**的形状做缩放：

```python
update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
```

教程的 `muon_update` 在展平、正交化之后写的是：

```python
update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
```

`grad` 仍是 `(out, in, kH, kW)`。`size(-2)/size(-1)` 是核的高除以宽。3×3 卷积上这个比是 1，缩放被固定成 1。

展平后该用的比是 `out / (in·kH·kW)`。notebook 里的 CIFAR 网络只有第一层卷积是高矩阵：`(32, 3, 3, 3)` 展平为 `(32, 27)`，正确因子是 \(\sqrt{32/27}\approx 1.09\)，教程给了 1。后面两层卷积展平后是宽矩阵，因子本来就是 1，这里碰巧一致。

同目录的 `optimized_muon_update` 用的是展平后的 `update.size`，这一处是对的。两条路径在卷积上不一致。

`optimized_muon_update` 对所有 `ndim > 2` 都 `view(size(0), -1)`。教育版只特殊处理 4 维，3 维张量会原样进 `zeropower_via_newtonschulz5`，被当成一批矩阵、只正交化最后两维。参考实现只把 4 维卷积核展平。

### 3.3 README 里的教学函数展平之后不会还原形状

README 第 6 节的函数先保存 `original_shape`，再把 `G` 展成二维，最后用展平之后的 `G.ndim > 2` 决定要不要 `view` 回去。展平之后 `G.ndim` 已经是 2，这个分支永远不走。4 维参数会收到一个二维更新，形状对不上。

notebook 里的 `Muon.step` 没有用这段。它在 `muon_update` 返回后，对 4 维参数做了 `view(org_shape)`。要抄的话抄 notebook 的类，不要抄 README 里这段。

---

## 4. 实验没有在比 Muon 和调好的 AdamW

notebook 把**整个** `model.parameters()` 交给一个 `Muon`。MNIST 的 `fc3`、CIFAR 的 `fc2` 都是输出层，按博客和教程自己的第 5 节，应该用 AdamW。卷积核会走 Muon，这点和博客一致；分类头不应该走。

学习率：

| | Muon | SGD | AdamW |
| --- | --- | --- | --- |
| MNIST，3 epoch，batch 64 | `1e-2`，动量 0.95 | `1e-2`，**没有动量**，没有 weight decay | `1e-3`，weight decay `0.01` |
| CIFAR-10，5 epoch，batch 128 | `1e-2` | `1e-2`，动量 0.9，weight decay `5e-4` | `1e-3`，weight decay `1e-4` |

MNIST 上 SGD 连动量都没有。AdamW 的学习率比 Muon 小 10 倍，而且两边的 weight decay 也不一样。Muon 的 \(\eta\) 是谱范数步长，AdamW 的学习率是另一套刻度，数字不能直接拿来比大小。博客后半专门讲的就是这件事：新优化器看起来的大幅优势，经常来自没有调够的 AdamW。

表格里的算术是对的：MNIST 最终训练损失 \(0.0717 \to 0.0475\)，大约低 34%；CIFAR 测试准确率 \(71.66\% \to 80.79\%\)，大约高 13 个相对百分点。这两个数字只说明「这组超参、这个小模型、这几个 epoch 上，教程的 Muon 损失更低」。MNIST 报的是训练损失，没有测试集。

`Relative Speed` 是「本行耗时 / 最快那行的耗时」。Muon 的 1.32x 表示它比 SGD **更慢**，不是更快。CIFAR 上三者都在 50 秒附近，只能说明这个小网络里优化器不是瓶颈。README 第 9 节又写 T 系列 GPU 上 Muon 慢了 30–40 倍。两处都可能是真的，第 7 节的 “no overhead” 不能外推。

第 9 节第 3 条用「Muon `lr=1e-2` 明显好于 AdamW `lr=1e-3`」来说明正交化允许更大学习率。正交化之后步长由谱范数决定，学习率的刻度确实和 AdamW 不同，通常会用更大的数。这条实验没有搜索过 AdamW 的学习率，不能用来证明「调参补不回这个差距」。

---

## 5. README 里写过头的说法

博客的经验观察是：Transformer 隐藏层上，SGD-momentum 和 Adam 的二维更新条件数很高，几乎低秩。教程第 1 节把它写成了一条定量结论：一张 \(256\times 128\) 的权重（32768 个参数）实际只有大约 10–20 个维度在学习，其余参数容量被浪费。

10–20 这个数没有出处。低秩说的是**更新矩阵作为线性映射**只有少数几个奇异方向有明显步长。\(UV^\top\) 一般仍然是稠密矩阵，每个参数都会变。被压小的是映射的方向，不是「大多数参数收到 0 更新」。

正交化也不会在梯度里不存在的方向上造出更新。\(\varphi(0)=0\)，精确为 0 的奇异值保持为 0。5 步、斜率约 3.44，抬起来的是归一化之后还没小到噪声的那些奇异值。README 写的 “learning across the entire parameter space” 比这件事大。

第 5 节的使用范围，和博客的证据范围也不一样：

| 教程写的 | 博客里的情况 |
| --- | --- |
| 预训练可以用 | 证据来自 NanoGPT speedrun、CIFAR-10 speedrun，以及当时做到 1.5B 的训练 |
| 领域适应可以用 | 博客没有这项实验 |
| 微调、LoRA、RLHF/DPO 不该用 | 博客把它列为开放问题，没有否定结论 |
| 小 batch 多半不行 | 博客没有这条。FLOP 额外开销大约是 \(Tm/B\)，小 batch 会让**正交化的相对计算量**变大，这是开销，不是「优化会失败」 |

教程自己的 MNIST / CIFAR 实验就是 batch 64 和 128，同时又在第 5 节写小 batch 不适合。两处互相打架。

日期：算法公开是 2024 年 10 月（Keller 的帖子），设计长文是 2024-12-08。README 写 “October 2024” 可以指公开时间。致谢里的 “paper” 指的是这篇博客，不是一篇会议论文。

---

## 6. 如果只想从这份教程学实现

以 notebook 的 `muon_update` 矩阵分支为准，再改三处，就和 Keller 的单机参考实现对齐：

1. 只有隐藏层的二维权重，以及展平后的卷积核，走这段。嵌入、输出头、偏置、Norm 的标量用 AdamW，不要走类里那个向量 SGD 分支。
2. 形状缩放用正交化之后、展平之后的矩阵形状：`update.size(-2) / update.size(-1)`。
3. 不要按开头的伪代码实现。dampening、\(t>1\) 才累积动量、以及会盖掉权重衰减的那一行，都不是 Muon。

README 第 6 节那个函数不要用：4 维输入展平后不会变回原形状。

MNIST / CIFAR 的损失和准确率表可以当作「这份代码在这组超参下跑出来的曲线」，不能当作 Muon 相对 AdamW 的结论。

按这三条改过的实现写在第 7 节。

---

## 7. 按教程改过的单机实现

下面这份保持教程 `Muon` 类的结构：EMA 动量、Nesterov lookahead、5 步 Newton-Schulz、AdamW 式 weight decay。相对 notebook 只改了三处实现，并删掉了向量参数上的另一套 SGD。

1. 形状缩放用正交化之后的矩阵尺寸。卷积先展成 `(out, in·kH·kW)`，再用这个二维形状算 \(\sqrt{\max(1, n/m)}\)，最后变回原来的 4 维。
2. `ndim` 不是 2 或 4 时直接报错。偏置、Norm 的向量不再走 heavy-ball SGD。
3. 嵌入和输出头虽然也是二维，调用方不要放进 `Muon`。它们和向量参数一起交给 AdamW。

动量从第 1 步起就是 \(M_t = \beta M_{t-1} + (1-\beta) G_t\)，\(M_0 = 0\)。没有 dampening。weight decay 先乘在参数上，再减去 \(\eta O_t\)，不会被后一次赋值盖掉。

这是 Keller 博客所链接的单机参考实现，不是后来大规模训练里的分布式改法。默认学习率 `0.02` 是那份参考实现的默认值，单位大约是方形层上每步更新的谱范数。教程实验里用的是 `0.01`。

```python
import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """五次 Newton-Schulz。奇异向量不动，奇异值走 φ(x)=ax+bx^3+cx^5。"""
    if G.ndim < 2:
        raise ValueError(f"Newton-Schulz expects a matrix, got ndim={G.ndim}")
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    # 行数更多时转到短边，Gram 矩阵是 m×m 而不是 n×n。
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    # Frobenius 范数 ≥ 谱范数，除完以后每个奇异值都在 [0, 1]。
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


@torch.no_grad()
def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    # M = β M + (1-β) G。lerp_ 会改动量缓冲，不改 grad。
    momentum.lerp_(grad, 1 - beta)
    if nesterov:
        # U = β M + (1-β) G，比缓冲更靠近当前梯度。
        update = momentum.mul(beta).add(grad, alpha=1 - beta)
    else:
        update = momentum

    original_shape = update.shape
    if update.ndim == 4:
        # (out, in, kH, kW) → (out, in·kH·kW)。动量缓冲仍是 4 维。
        update = update.reshape(update.shape[0], -1)
    elif update.ndim != 2:
        raise ValueError(
            f"Muon update expects a 2D weight or a 4D conv filter, got {tuple(original_shape)}"
        )

    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    # 用展平后的行、列，不用卷积核的 kH/kW。
    update = update.mul(max(1, update.size(-2) / update.size(-1)) ** 0.5)
    return update.reshape(original_shape).to(dtype=grad.dtype)


class Muon(Optimizer):
    """隐藏层矩阵用的 Muon。嵌入、输出头、偏置和其它向量用 AdamW。"""

    def __init__(self, params, lr=0.02, momentum=0.95, steps=5,
                 weight_decay=0.0, nesterov=True):
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        params = list(params)
        for p in params:
            if p.ndim not in (2, 4):
                raise ValueError(
                    f"Muon only accepts 2D hidden weights or 4D conv filters, got ndim={p.ndim}. "
                    "Put embeddings, output heads, biases, and gains in AdamW."
                )
        defaults = dict(lr=lr, momentum=momentum, steps=steps,
                        weight_decay=weight_decay, nesterov=nesterov)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            steps = group["steps"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)

                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)

                update = muon_update(
                    grad, state["momentum_buffer"],
                    beta=momentum, ns_steps=steps, nesterov=nesterov,
                )
                p.add_(update, alpha=-lr)

        return loss


def split_hidden_and_aux(model, head_names):
    """head_names 是输出层权重的参数名。嵌入层名字里带 embed 的也不进 Muon。"""
    hidden, aux = [], []
    head_names = set(head_names)
    for name, p in model.named_parameters():
        is_hidden_matrix = p.ndim in (2, 4) and "embed" not in name and name not in head_names
        (hidden if is_hidden_matrix else aux).append(p)
    return hidden, aux
```

教程里两个网络的分法：

```python
# MNIST MLP：fc1、fc2 是隐藏层，fc3 是 10 类输出头
hidden, aux = split_hidden_and_aux(model, head_names={"fc3.weight"})

# CIFAR CNN：三层卷积和 fc1 是隐藏层，fc2 是 10 类输出头
hidden, aux = split_hidden_and_aux(model, head_names={"fc2.weight"})

opt_muon = Muon(hidden, lr=0.02, momentum=0.95)
opt_adam = torch.optim.AdamW(aux, lr=3e-4)

opt_muon.zero_grad()
opt_adam.zero_grad()
loss.backward()
opt_muon.step()
opt_adam.step()
```

对应的更新是：

\[
\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta)\, G_t \\
U_t &= \beta M_t + (1-\beta)\, G_t \\
O_t &= \mathrm{NewtonSchulz5}(\mathrm{flatten}(U_t)) \\
O_t &\leftarrow O_t \cdot \sqrt{\max(1, n/m)} \\
W &\leftarrow (1 - \eta\lambda)\, W - \eta\, O_t
\end{aligned}
\]

关掉 Nesterov 时，第二行换成 \(U_t = M_t\)。\(n,m\) 是送进 Newton-Schulz 的那个矩阵的行数和列数。卷积在展平之后取这两个数。
