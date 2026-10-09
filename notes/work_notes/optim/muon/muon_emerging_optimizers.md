# Emerging Optimizers 里的 Muon

> 类：`Emerging-Optimizers/emerging_optimizers/orthogonalized_optimizers/muon.py`
> 更新循环：同目录 `orthogonalized_optimizer.py` 的 `OrthogonalizedOptimizer.step`
> Newton–Schulz：同目录 `muon_utils.py`；SYRK 内核在 `emerging_optimizers/triton_kernels/`
> 同目录：Keller 的算法见 [`muon_blog.md`](./muon_blog.md)；PyTorch 官方实现见 [`muon_pytorch.md`](./muon_pytorch.md)；数据并行切分见 [`layer_wise_optimizer.md`](./layer_wise_optimizer.md)
> 大规模训练这篇博客的本地摘录：[`Advancing Emerging Optimizers for Accelerated LLM Training with NVIDIA Megatron`](../../../../markdowns/blog/Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md)

`Muon` 这个类很薄。它规定系数、步数和形状缩放，真正的一步更新在基类里：先做权重衰减，再做 EMA 动量，然后调用 `newton_schulz`，最后把缩放后的正交矩阵减回参数。张量并行的正交化在 `newton_schulz_tp`，不在 `Muon.step` 里。按层切数据并行是 Megatron Core 的事，这个库的 `Muon` 不包含它。

默认是 `lr=3e-4`、`momentum=0.95`、`weight_decay=0.01`、`nesterov=False`、`coefficient_type="quintic"`、`num_ns_steps=5`、`scale_mode="spectral"`、`extra_scale_factor=1.0`、`use_syrk=False`、`fp32_matmul_prec="medium"`。

---

## 1. 功能

### 1.1 一次 step

`OrthogonalizedOptimizer.step` 对每个有梯度的参数按这个顺序做。\(W\) 的形状是 \(A \times B\)，在 `nn.Linear.weight` 上就是 `(out, in)`。\(\beta\) 是 `momentum`。

\[
\begin{aligned}
W &\leftarrow (1 - \eta\lambda)\, W \\
M_t &= \beta M_{t-1} + (1-\beta)\, G_t \\
U_t &=
  \begin{cases}
    \beta M_t + (1-\beta)\, G_t & \text{nesterov=True} \\
    M_t & \text{nesterov=False}
  \end{cases} \\
O_t &= s \cdot \texttt{extra\_scale\_factor} \cdot \mathrm{NS}(U_t) \\
W &\leftarrow W - \eta\, O_t
\end{aligned}
\]

动量是 `buf.lerp_(grad, 1-β)`，缓冲从 0 开始，dtype 跟参数走。Nesterov 默认关，送去正交化的是 \(M_t\)。打开时 lookahead 只存在局部变量里，不写回缓冲。

权重衰减默认 `"decoupled"`：先乘在参数上，不进动量。另外三种：

| `weight_decay_method` | 这一步做什么 |
| --- | --- |
| `"decoupled"` | \(W \leftarrow W - \eta\lambda W\) |
| `"independent"` | \(W \leftarrow W - \lambda W\)，衰减不乘学习率 |
| `"l2"` | 把 \(\lambda W\) 加进梯度，随后进入动量 |
| `"palm"` | \(W \leftarrow W - \eta^2\lambda W\) |

`orthogonalize` 只接受二维张量。卷积展平、QKV 拆开要子类改写这个函数；基类文档里给了拆 QKV 的例子，`Muon` 没有做。

### 1.2 Newton–Schulz 在算什么

`scaled_orthogonalize_fn` 调用 `muon_utils.newton_schulz`。行数大于列数时先转置，让 Gram 矩阵落在短边，迭代完再转回来。一步是

\[
A = XX^\top,\qquad
B = bA + cA^2,\qquad
X \leftarrow aX + BX
\]

也就是奇异值上的 \(\varphi(x)=ax+bx^3+cx^5\)。\(c=0\) 时跳过 \(A^2\)，只做 \(X \leftarrow aX + bAX\)。二维用 `addmm`，三维一批矩阵用 `baddbmm`，两条路径分开是为了让 PyTorch 选到同一种内核。

默认 `"quintic"` 是五组不同的 \((a,b,c)\)，五步里每步用一组，来自 modded-nanogpt。Keller 那组 \((3.4445,-4.7750,2.0315)\) 在这里叫 `"simple"`，五步都重复它。

| `coefficient_type` | 系数怎么用 | 步数超过表长时 |
| --- | --- | --- |
| `"simple"` | Keller 一组，重复 | 循环 |
| `"quintic"`（默认） | 五组，每步一组 | 循环 |
| `"polar_express"` | Polar Express，系数里已经含 \(1.01\) 的安全因子 | 重复最后一组 |
| `"cans"` | Remez + 自适应区间 | 重复最后一组 |
| `"aol"` | flash-newton-schulz 那组 | 循环 |
| `"deepseekv4"` | 前 8 步 Keller，后 2 步 \((2,-1.5,0.5)\) | 重复最后一组 |
| `"cubic5"` | 五步三次式，\(c=0\)，必须正好 5 步 | 步数不对直接报错 |
| `"custom"` | 调用方传入 | 由调用方决定 |

`Muon` 构造时把步数和系数表固定进闭包。这几个属性建完之后不能改。

### 1.3 形状缩放

正交化之后乘 \(s \cdot \texttt{extra\_scale\_factor}\)。\(s\) 用原始矩阵的行、列，学习率本身不改，权重衰减仍用原来的 \(\eta\)。

| `scale_mode` | \(s\) | 来源 |
| --- | --- | --- |
| `"shape_scaling"` | \(\sqrt{\max(1,\ A/B)}\) | Keller |
| `"spectral"`（默认） | \(\sqrt{\max(A,\ B)}\) | Moonshot 的矩阵尺寸项，默认没有前面的 \(0.2\) |
| `"unit_rms_norm"` | \(\sqrt{A/B}\) | Scion / Bernstein，宽矩阵不再夹到 1 |

类文档说把 `extra_scale_factor` 设成 `0.2`，更新的 RMS 才接近 AdamW。默认是 `1.0`。`get_muon_scale_factor` 的文档还写了另一个解析因子 \(\sqrt{(1-\beta_1)/(1+\beta_1)}\)，\(\beta_1\) 是 AdamW 的一阶动量系数；类的默认值没有用它。

### 1.4 张量并行不在 `step` 里

`newton_schulz_tp` 有两种模式，给 Megatron 那一侧调用。`partition_dim is None` 时退回单卡的 `newton_schulz`。

- `"duplicated"`：先在 TP 组里 all-gather 出整张矩阵，每张卡做完整的 Newton–Schulz，再切回自己的那一块。一次更新只有这一次通信，计算是重复的。
- `"distributed"`：矩阵保持切分。切在第 0 维时强制转置，使分片落在正交化用的短边上；每步 \(XX^\top\) 之后对 Gram 矩阵做一次 all-reduce。计算少，通信按迭代步数来。

[博客](../../../../markdowns/blog/Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md)里的 blockwise（各卡只正交化自己那一块、不再通信）这个函数没有实现。分片若落在较长的那一维，`"distributed"` 会在长边上做 Newton–Schulz，文档写明这是浪费计算。

---

## 2. 精度

同一次更新里，动量一直是 float32，只有正交化那五步落在 bfloat16。系数表和学习率缩放不改 dtype，它们改的是奇异值落在哪、以及写回参数的那一步有多大。

### 2.1 动量留在 float32

缓冲按参数的 dtype 建，梯度直接拿来做 `lerp_`。`newton_schulz` 入口拒绝其它 dtype：

```python
if x.dtype != torch.float32:
    raise TypeError(f"Input tensor x must be in float32, got {x.dtype}")
```

参数若是 bfloat16，梯度一般也是 bfloat16，缓冲跟着是 bfloat16，进这个函数就会报错。交给这个 `Muon` 的权重得是 float32。

`step` 里和精度有关的只有包住正交化的那一层：

```python
state["momentum_buffer"].lerp_(grad, 1 - group["momentum"])
# nesterov 打开时 grad = grad.lerp(buf, momentum)，否则 grad = buf
with utils.fp32_matmul_precision(self.fp32_matmul_prec):
    orth_grad = self.orthogonalize(p, grad, **group_kwargs)
```

`fp32_matmul_prec` 默认是 `"medium"`。这个 `with` 只把 PyTorch 的全局开关设成 `"medium"`，不改张量的 dtype。

### 2.2 五步迭代才转成 bfloat16

归一化还在 float32 里做完。然后才看到 `"medium"`，把矩阵拷成 bfloat16，五步都用这块拷贝，循环结束再转回 float32：

```python
if torch.get_float32_matmul_precision() == "medium":
    # PyTorch doesn't really have FP32 I/O BF16 compute kernels for precision "medium"
    # We explicitly convert to BF16 and back to FP32.
    X = X.to(torch.bfloat16)
for a, b, c in coeff_iter:
    X = ns_step_fn(X, a, b, c, tp_group=tp_group)
X = X.to(torch.float32)
```

注释里的「float32 输入输出、bfloat16 计算」指另一种内核：矩阵在内存里仍是 float32，张量核用 bfloat16 做乘加，点积的累加写回 float32。下一步读到的还是这份 float32。PyTorch 的 `"medium"` 不会选出这种内核，所以这里改成整份拷贝。

拷成 bfloat16 之后，每一步 `addmm` 的结果就是 bfloat16，下一步直接拿它当输入。五步之间一共舍入五次，尾数大约只剩 7 位。那种累加结果留在 float32 的内核，步与步之间保留的是大约 23 位尾数。差别在这五次中间结果上。最后那句 `X.to(torch.float32)` 补不回已经丢掉的位。

`fp32_matmul_prec="highest"` 时，上面的 `if` 不进去，五步都是 float32 矩阵乘，最后的 `to(float32)` 什么也不做。SYRK 写在这个 `if` 里面，float32 迭代也不会启用，见第 3.2 节。

### 2.3 归一化的 \(\varepsilon\) 和 float64

单卡路径是

```python
X = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=eps)
```

`F.normalize` 用 \(\max(\|X\|_F,\ \varepsilon)\) 当分母。`newton_schulz` 的 \(\varepsilon\) 默认 \(10^{-15}\)。Keller 和 PyTorch 官方是 \(10^{-7}\)。梯度的 Frobenius 范数远大于 \(10^{-7}\) 时，两个分母相同。只有更新已经接近 0 时，才会一个除以 \(10^{-15}\)、一个除以 \(10^{-7}\)。

`normalize_in_double` 是另一条路：先把元素转成 float64 再平方求和。float32 里大约 \(10^{-20}\) 的数平方会变成 0，范数就被算成 0。float64 不会。`Muon` 调用 `newton_schulz` 时没传这个参数，所以一直走 float32 归一化。这条路忽略 \(\varepsilon\)：范数在 float64 里恰好是 0 时会直接做除法。

### 2.4 系数决定奇异值落在哪

这和 dtype 无关。`"quintic"` 五步用五组不同的 \((a,b,c)\)。前几组原点斜率大，把很小的奇异值乘上去；后几组把它们收到 1 附近。`"simple"` 五步都用 Keller 的 \((3.4445,-4.7750,2.0315)\)，迭代故意不停在 1 上，五步之后奇异值大约散在 \([0.5,1.5]\)。`"deepseekv4"` 先用 Keller 那组做 8 步，再用 \((2,-1.5,0.5)\) 做 2 步。第二组会把 \((0,1]\) 收向 1。

### 2.5 只有分片正交化才把 Gram 矩阵抬到 float32

`"distributed"` 才有这段。本卡算出的 Gram 矩阵可能已经是 bfloat16，多卡相加之前先转成 float32，all-reduce 完再转回迭代用的 dtype：

```python
A = X @ X.mT
if tp_group is not None:
    A = A.to(torch.float32)
    torch.distributed.all_reduce(A, op=torch.distributed.ReduceOp.SUM, group=tp_group)
    A = A.to(X.dtype)
```

单卡的 `Muon.step` 不传 `tp_group`，Gram 矩阵一直停在迭代用的 dtype 上。

### 2.6 默认步长大约是 Moonshot 配方的 5 倍

正交化把矩阵的整体大小抹掉了。`"spectral"` 再乘 \(\sqrt{\max(A,B)}\) 把大小补回来。Moonshot 在这上面还乘 \(0.2\)，这样同一个学习率的更新 RMS 才接近 AdamW。这个 \(0.2\) 是 `extra_scale_factor`，默认是 `1`。默认 `"spectral"` 且 `extra_scale_factor=1` 时，同一个 `lr=3e-4` 大约是 Moonshot「\(0.2\sqrt{\max(A,B)}\)」的 5 倍。要从 AdamW 搬学习率，把这个额外因子设成 `0.2`。

---

## 3. 性能

### 3.1 短边转置

\(n \times m\) 且 \(n>m\) 时先转置。每步的三次矩阵乘落在边长为 \(m\) 的 Gram 矩阵上，FLOPs 是 \(4nm^2+2m^3\)。不转置时三次方项会落在较长的那一维。这和 Keller 的参考实现是同一处节省。`"distributed"` 若分片在长边上，转置方向被 `partition_dim` 固定，这处节省用不上。

### 3.2 SYRK：少算对称矩阵乘的上三角

Newton–Schulz 的一步是三次矩阵乘：

\[
A = XX^\top,\qquad B = bA + c\,A^2,\qquad X \leftarrow aX + BX
\]

SYRK 换掉的是前两次。第三次 \(BX\) 的结果一般不对称，仍然走普通 `addmm`。`use_syrk` 默认关闭；打开之后，`newton_schulz_step_tsyrk` 把前两次写成：

```python
A = triton_kernels.tsyrk_ex(X)                 # A = X X^T
B = triton_kernels.tsyrk_ex(A, A, alpha=c, beta=b)  # B = c A A^T + b A
X = torch.addmm(X, B, X, alpha=1.0, beta=a)   # 仍是普通 GEMM
```

\(A\) 对称，所以 \(A^\top=A\)，第二行的 \(AA^\top\) 就是 \(A^2\)。

#### 对称矩阵的特点，以及它带来的机会

方阵 \(M\) 对称，就是 \(M=M^\top\)，元素满足 \(M_{ij}=M_{ji}\)。\(n\times n\) 一共 \(n^2\) 个数。对角线以外，\(M_{ij}\) 和 \(M_{ji}\) 是同一个数写在两个位置，只算一次，再抄到另一侧。对角线上 \(i=j\)，\(M_{ii}\) 没有另一个位置，这 \(n\) 个数每个都要算。真正要算出来的只有

\[
\frac{n(n+1)}{2}
\]

个，大约是全矩阵的一半。另一半是这些数的拷贝。

前两次乘的结果恰好是这种矩阵。

\(A=XX^\top\) 的第 \(i\) 行第 \(j\) 列，是 \(X\) 的第 \(i\) 行和第 \(j\) 行做点积。点积与顺序无关：

\[
A_{ij} = X_{i,:}\cdot X_{j,:} = X_{j,:}\cdot X_{i,:} = A_{ji}
\]

所以 \(A\) 是对称矩阵。\(A\) 对称时 \((A^2)^\top = (A^\top)^2 = A^2\)，\(A^2\) 也对称。

机会就在这里：下三角（含对角线）算完，上三角按转置抄过去，数学结果和把每个位置都做一次点积相同。抄一个数只是写内存；做一个点积要沿 \(K\) 维做一遍乘加。\(K\) 是模型宽度时，点积比拷贝贵得多。

#### 默认做法，以及它为什么把同一对点积算了两遍

`use_syrk=False` 时走 `newton_schulz_step`：

```python
A = X @ X.mT
B = torch.addmm(A, A, A, alpha=c, beta=b)  # B = b A + c (A @ A)
X = torch.addmm(X, B, X, alpha=1.0, beta=a)
```

`X @ X.mT` 和 `A @ A` 都是通用 GEMM。通用 GEMM 不看结果对不对称，输出方阵上每个位置各发一块计算。\(A_{ij}\) 和 \(A_{ji}\) 是同一对行的点积，只是左右换了，却各算一遍。

设转置之后 \(X\) 是 \(m\times n\)（\(m\le n\)），结果 \(A\) 是 \(m\times m\)。一次通用 GEMM 的乘加次数按 \(2\times\text{行}\times\text{列}\times K\) 算：

| 乘 | 形状 | 乘加次数 |
| --- | --- | --- |
| \(XX^\top\) | \((m\times n)(n\times m)\) | \(2m^2 n\) |
| \(A^2\) | \((m\times m)(m\times m)\) | \(2m^3\) |
| \(BX\) | \((m\times m)(m\times n)\) | \(2m^2 n\) |

前两次里，大约一半的点积和另一半重复。正方形（\(m=n\)）时三次都是 \(2m^3\)，整步 \(6m^3\)，其中约 \(2m^3\) 是在重算上三角。

#### SYRK 怎么做

内核算的是 \(D = \alpha\, AA^\top + \beta C\)，输入输出都是 bfloat16，tile 内部的累加用 float32。名字里的 rank-k 指 \(A\) 的列数 \(K\)：输出的每个元素是长度为 \(K\) 的点积。

线程块不覆盖整个方阵。程序编号 `pid` 用

\[
m = \left\lfloor\frac{\sqrt{8\cdot\mathrm{pid}+1}-1}{2}\right\rfloor
\]

直接映射到下三角的 tile 坐标，并保证行 tile 号 \(\ge\) 列 tile 号。上三角没有对应的线程块，那些点积不会再做。

一个落在对角线下方的 tile 算完后写两次：自己的位置写一份，转置后写到对角线另一侧。对角线上的 tile 只写一次。Muon 这条调用没有把 `skip_upper_triangle` 打开，所以上三角仍然有数，只是数是抄来的。

对角线上的 tile 是一块矩形，里面同时有对角线以下和以上的元素，整块都要算，不能再切半。所以前两次省下的乘加略少于一半。正方形上，整步从大约 \(6m^3\) 降到大约 \(4m^3\)：省掉的是前两次的重复半边，第三次原样保留。

默认关闭。能用上要同时满足：

- `fp32_matmul_prec` 是 `"medium"`。SYRK 的替换写在 bfloat16 分支里面，float32 迭代不会走到。
- 行、列都是 8 的倍数。bfloat16 一个元素 2 字节，8 个元素是 16 字节，这是 TMA 的对齐要求。不满足的形状会打一条错误日志并退回 GEMM。
- Triton 至少 3.4.0，且 GPU 是 SM80、SM90、SM100 或 SM103。版本或架构不对时，构造函数把 `use_syrk` 设回 `False`。

三维输入走 `batched_tsyrk_ex`。Hopper 上的 tile 配置按共享内存预算裁过，并按矩阵边长做了 autotune。

### 3.3 少做一次矩阵乘

`"cubic5"` 把每一步的 \(c\) 设成 0。`newton_schulz_step` 看到 \(c=0\) 就不再算 \(A^2\)，每步从三次矩阵乘变成两次。这是一条固定 5 步的系数表，默认的 `"quintic"` 不用它。

### 3.4 张量并行的两种开销

`"duplicated"` 把通信收成每步更新一次 all-gather，每张卡都做完整的 5 步迭代。网络延迟是主要成本时用它。

`"distributed"` 把计算分到各卡，每步迭代在第一次矩阵乘之后 all-reduce 一次 Gram 矩阵。5 步就是 5 次 all-reduce。计算是主要成本时用它。SYRK 在这条路径上仍然可用，但 all-reduce 传的是镜像之后的完整 Gram 矩阵，不是只传下三角。[博客](../../../../markdowns/blog/Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md)里说的「把通信融进 SYRK、按 tile 隐藏」不在当前这版内核里。

`Muon.step` 两条都不走。单卡类每次正交化只看见本进程上的那一张矩阵。
