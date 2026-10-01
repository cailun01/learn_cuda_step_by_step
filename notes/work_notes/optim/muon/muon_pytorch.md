# PyTorch 官方 Muon（`torch.optim.Muon`）

> 源码：`pytorch-2.14.1/torch/optim/_muon.py`（本笔记按这份文件的代码读，不按类文档里的公式）
> 导出：`torch/optim/__init__.py` 把 `Muon` 挂到 `torch.optim.Muon`
> 系数来源：Keller Jordan 的 [Muon 帖子](https://kellerjordan.github.io/posts/muon/)，以及 [KellerJordan/Muon `muon.py`](https://github.com/KellerJordan/Muon/blob/f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd/muon.py#L16)
> 同目录：动机和参考实现见 [`muon_blog.md`](./muon_blog.md)；教程里哪些能抄见 [`muon_tutorial_review.md`](./muon_tutorial_review.md)；单机五行对照见 [`muon_code_walkthrough.ipynb`](./muon_code_walkthrough.ipynb)

这份实现是 Keller 的单机算法，再加上两种可选的学习率缩放。一次 `step` 对每个二维参数做四件事：EMA 动量、可选的 Nesterov lookahead、bfloat16 里的五次 Newton–Schulz、用解耦权重衰减和缩放后的学习率写回参数。没有 foreach 内核，也没有卷积展平。

类文档里的动量写成了另一套递推。读更新时以 `_single_tensor_muon` 为准，见第 3 节。

---

## 1. 文件里各段做什么

| 位置 | 作用 |
| --- | --- |
| `EPS`、`DEFAULT_A/B/C`、`DEFAULT_NS_STEPS` | \(10^{-7}\)，\((3.4445,\ -4.7750,\ 2.0315)\)，5 步。和参考实现同一组数 |
| `_zeropower_via_newtonschulz` | 把一张二维矩阵近似正交化，返回 bfloat16 |
| `_adjust_lr` | 按矩阵形状把学习率乘上一个因子。默认因子是 Keller 的 \(\sqrt{\max(1,A/B)}\) |
| `Muon` | 参数检查、动量状态、`step` 按 param group 调用下面的函数 |
| `Muon.__doc__` | 构造完类之后整段换上。算法说明、参数表、示例都在这里 |
| `_single_tensor_muon` | 真正的更新循环 |
| `muon` | 函数式入口。`foreach=True` 直接报错，否则调用上面那个循环 |

`step` 不把 `foreach` 传下去，函数式入口里它保持 `None`，于是走逐张量循环。显式 `foreach=True` 会得到 `Foreach is not supported for Muon yet`。

---

## 2. 代码实际执行的更新

默认 `momentum=0.95`、`nesterov=True`、`adjust_lr_fn=None`。`None` 和 `"original"` 在 `_adjust_lr` 里是同一个分支。

记参数矩阵为 \(W\)，形状 \(A \times B\)，当前梯度为 \(G\)，动量缓冲为 \(M\)，动量系数 \(\beta\) 就是构造参数 `momentum`。

\[
\begin{aligned}
M_t &= \beta M_{t-1} + (1-\beta)\, G_t \\
U_t &=
  \begin{cases}
    \beta M_t + (1-\beta)\, G_t & \text{nesterov=True} \\
    M_t & \text{nesterov=False}
  \end{cases} \\
O_t &= \mathrm{NS}^{(a,b,c)}_{k}(U_t) \\
W &\leftarrow (1 - \eta\lambda)\, W - \eta_{\mathrm{adj}}\, O_t
\end{aligned}
\]

\(\eta\) 是组里的 `lr`，\(\lambda\) 是 `weight_decay`。权重衰减用的是 \(\eta\) 本身。形状因子只进 \(\eta_{\mathrm{adj}}\)：

\[
\eta_{\mathrm{adj}} =
\begin{cases}
\eta\sqrt{\max(1,\ A/B)} & \texttt{None} \text{ 或 }\texttt{"original"} \\
\eta\cdot 0.2\sqrt{\max(A,\ B)} & \texttt{"match\_rms\_adamw"} \\
\eta\sqrt{A/B} & \texttt{"spectral\_unclamped"}
\end{cases}
\]

Nesterov 打开时可以把 lookahead 收成对上一步缓冲的一步 EMA：

\[
U_t = \beta^2 M_{t-1} + (1-\beta^2)\, G_t
\]

\(M_0 = 0\)。第一步就是 \(M_1 = (1-\beta)G_1\)，没有「第一步跳过动量」。缓冲里存的是 \(M_t\)，lookahead 只存在局部变量 `update` 里。

`"original"` 下，\(\eta_{\mathrm{adj}}=\eta\sqrt{\max(1,A/B)}\) 乘在学习率上，和同目录单机笔记里把 \(\sqrt{\max(1,n/m)}\) 乘在 \(O_t\) 上，乘积相同。两边的权重衰减都用未缩放的 \(\eta\)。差别在第 8 节：默认的 \(\eta,\lambda\) 不同，而且官方只接受二维参数。

---

## 3. 动量：`lerp_` 做的是 EMA

`_single_tensor_muon` 里每个参数的前两行：

```python
buf.lerp_(grad, 1 - momentum)
update = grad.lerp(buf, momentum) if nesterov else buf
```

`lerp_(end, w)` 是原地的 \((1-w)\,\mathrm{self} + w\,\mathrm{end}\)。第一行 \(w=1-\beta\)，缓冲被改成

\[
M \leftarrow \beta M + (1-\beta)\, G
\]

`grad` 本身不被改。第二行没有下划线，是新张量：

\[
U = (1-\beta)\, G + \beta M
\]

`nesterov=False` 时 `update` 直接指向缓冲。下一行 Newton–Schulz 会把局部变量重新绑到一块 bfloat16 张量上，缓冲继续只存 \(M_t\)。

类文档写的是另一套：

```text
B_t ← μ B_{t-1} + g_t
若 nesterov：B̃_t ← g_t + μ B_t
否则：      B̃_t ← B_t
```

这是 PyTorch SGD 在 dampening 为 0 时的 heavy-ball。梯度以权重 1 进入缓冲，缓冲幅度大约是梯度的 \(1/(1-\mu)\)。\(\mu=0.95\) 时大约是 20 倍。正交化会把矩阵尺度抹掉，所以两套公式正交化之后的方向差，比这个倍数本身小；缓冲里存的数、以及 `nesterov=False` 时送进 Newton–Schulz 的矩阵，仍然是两个递推。`muon_tutorial_review.md` 第 2.1 节把这两套并排放过。官方代码走 EMA 那一行，类文档走 SGD 那一行。

构造时只检查 `momentum >= 0`，不检查小于 1。\(\beta=1\) 时 `lerp_` 的权重是 0，缓冲一直是 0；Nesterov 打开时 lookahead 也是 0，这一步只剩下权重衰减。

---

## 4. Newton–Schulz

```python
def _zeropower_via_newtonschulz(grad, ns_coefficients, ns_steps, eps):
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram_matrix = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.size(0) > grad.size(1):
        ortho_grad = ortho_grad.T
    return ortho_grad
```

`addmm(input, mat1, mat2, beta, alpha)` 计算 `beta * input + alpha * (mat1 @ mat2)`。两行分别是

\[
\begin{aligned}
B &= bA + c\, A^2 \\
X &\leftarrow aX + BX
\end{aligned}
\]

其中 \(A = XX^\top\)。合起来就是奇异值上的五次多项式 \(\varphi(x)=ax+bx^3+cx^5\)，奇异向量不动。推导和「5 步之后是 \(US'V^\top\)，对角大约散在 \([0.5,1.5]\)」都在函数文档字符串里，和参考实现的注释一致。系数、步数的来源见 `muon_blog.md` 第 4、5 节。

几处和公式并行的实现选择：

- 输入必须是二维。`ns_steps >= 100` 或系数不是 3 个数会在这里抛 `ValueError`。步数的上界在 `step` 里查，构造时不查。`ns_steps=0` 能通过检查，循环不跑，返回值是只做过归一化（以及可能的转置）的矩阵。
- 先转置再归一化。行数大于列数时，Gram 矩阵落在短边。Frobenius 范数在转置下不变，所以和「先归一化再转置」是同一个缩放。方形矩阵不转置。
- 归一化是 \(X / \max(\|X\|_F,\ \varepsilon)\)，\(\varepsilon = 10^{-7}\)。因为 \(\sigma_{\max}\le\|X\|_F\)，除完以后谱范数不超过 1，多项式才留在收敛区间。博客和同目录单机笔记写的是除以 \(\|X\|_F+\varepsilon\)。范数远大于 \(10^{-7}\) 时两者相同。
- 整个迭代在 bfloat16 里做，返回值也是 bfloat16。动量缓冲不加这个转换。写回时 `param.add_` 会把更新转到参数自己的 dtype。
- 范数是整张矩阵的 `norm()`，没有 `dim=`。函数不处理一批矩阵，也不处理四维卷积核。

---

## 5. 学习率缩放

`_adjust_lr` 只看 `param.shape` 的前两维，称为 \(A,B\)。对 `nn.Linear.weight` 这就是 `(out, in)`，文档里的 fan-out、fan-in。

| `adjust_lr_fn` | 乘在 \(\eta\) 上的因子 | 文档指向 |
| --- | --- | --- |
| `None`、`"original"` | \(\sqrt{\max(1,\ A/B)}\) | Keller 的参考实现 |
| `"match_rms_adamw"` | \(0.2\sqrt{\max(A,\ B)}\) | Moonshot，*Muon is Scalable for LLM Training*。用来直接沿用 AdamW 上调过的学习率和权重衰减 |
| `"spectral_unclamped"` | \(\sqrt{A/B}\) | Bernstein，*Deriving Muon*。和 original 同一形式，宽矩阵不再被夹到 1 |

其它字符串在 `Muon.__init__` 里拒绝。`_adjust_lr` 末尾还有一个 `adjusted_ratio = 1.0` 的分支，合法构造走不到。

original 的作用和 `muon_blog.md` 第 2 节相同：正交化之后半正交矩阵的元素 RMS 大约是 \(1/\sqrt{\text{行数}}\)；高矩阵乘上 \(\sqrt{A/B}\) 之后，RMS 对齐到 \(1/\sqrt{B}\)，也就是 \(1/\sqrt{\mathrm{fan\_in}}\)。宽矩阵（\(A<B\)）这个因子已经是 1。方形层上因子是 1，\(\eta_{\mathrm{adj}}=\eta\)，学习率仍然直接对应这一步更新的谱范数。

`"spectral_unclamped"` 在宽矩阵上是一个小于 1 的数，步长会比 original 小。它改的是这个标量，不改变 Newton–Schulz 本身。博客里「谱范数不超过 \(\eta\) 的最速下降」说的是更新方向取 \(UV^\top\)，和这个开关不是同一句话。

---

## 6. 写回参数

缩放和学习率用完之后：

```python
adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
param.mul_(1 - lr * weight_decay)
param.add_(update, alpha=-adjusted_lr)
```

第一行用的是组里的原始 `lr`，不是 `adjusted_lr`。`weight_decay=0` 时这里乘的是 1，参数数值不变。第二行是 \(W \leftarrow W - \eta_{\mathrm{adj}} O\)。

Newton–Schulz 在这两行之前就算完了。\(O\) 只依赖梯度和动量，权重衰减只依赖 \(W\) 和 \(\eta\lambda\)，所以和「先衰减、再减更新」的最终结果相同。类文档里权重衰减和 `AdjustLR` 那三行与这段代码一致；对不上的是它上面的动量两行。

`lr` 可以是单元素张量。`__init__` 拒绝多于一个元素的张量，也拒绝负数。`step` 里 `_to_scalar` 把一维单元素张量收成标量再参加上面的乘加。

---

## 7. `Muon.step` 怎么走到这段循环

构造时对每个参数检查 `ndim == 2`。偏置、Norm 的向量、四维卷积核会在这里被拒绝。复数和稀疏要等到 `step`：`_init_group` 看到复数参数或稀疏梯度就抛 `RuntimeError`。某个参数这一步没有梯度，就跳过，也不会给它建状态。

第一次见到梯度时：

```python
state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
```

状态只有这一份缓冲，dtype 和设备跟梯度走。没有 Adam 的二阶矩。

`_init_group` 的返回值固定是 `False`，表示「没有复数」。复数在返回之前就已经抛掉了。`_single_tensor_muon` 仍保留 `has_complex` 参数，为真时再抛一次。从 `Muon.step` 走不到那个分支。

一个 param group 一套超参。组内每个二维参数各走一遍第 2 节的更新。

---

## 8. 默认值和同目录单机笔记

| | 官方 `Muon` | `muon_tutorial_review.md` 第 7 节 |
| --- | --- | --- |
| 学习率 | `1e-3` | `0.02`（Keller 参考实现的默认值，方形层上大约是每步谱范数） |
| 权重衰减 | `0.1` | `0` |
| 动量、Nesterov、NS 系数、步数、\(\varepsilon\) | `0.95`、开、\((3.4445,-4.7750,2.0315)\)、5、`1e-7` | 相同 |
| 动量公式 | EMA，见第 3 节 | 相同 |
| 形状因子 | 乘在学习率上，默认 original | 乘在 \(O_t\) 上，只有 original 这一种 |
| 接受的参数 | 仅二维 | 二维权重，或四维卷积核（先展平再正交化） |
| 嵌入、输出头 | 文档说交给 AdamW；示例按 `ndim==2` 切分，这两类二维参数会进 Muon | `split_hidden_and_aux` 按名字排除 |

不改参数直接 `Muon(params)` 时，步长和衰减都不是 Keller 那组默认值。要和单机笔记对齐，二维隐藏层上应显式写成 `lr=0.02`、`weight_decay=0.0`，并让 `adjust_lr_fn` 保持默认。

官方示例：

```python
muon_params = [p for p in model.parameters() if p.ndim == 2]
other_params = [p for p in model.parameters() if p.ndim != 2]
```

嵌入和分类头都是二维，会进 `muon_params`。文档正文写了 embedding 应该用 AdamW，和博客一致；示例没有按名字再拆一次。Q、K、V 合成一个矩阵时，官方会把整块做一次 Newton–Schulz。博客里「三者分开正交化」是使用上的实验结论，这个文件里没有对应逻辑。

卷积要先在调用方展成 `(out, in·kH·kW)`，用展平后的二维参数构造 `Muon`，`step` 之后再变回四维。官方的形状因子用的是参数自己的 `shape[:2]`，展平之后这个形状才是 `(out, fan_in)`。动量缓冲会按这个二维形状保存，不能和未展平的四维梯度混用。
