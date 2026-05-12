作者的核心思路可以概括成一句话：**不是把整个训练“全都改成 FP8”，而是做一个“以 FP8 为主、关键点保留高精度、并配套专门量化与累加机制”的混合精度训练框架。**

论文里最关键的描述在这里：

```311:381:markdowns/papers/DeepSeek-V3 Technical Report.pdf_by_PaddleOCR-VL-1.5.md
### 3.3. FP8 Training
...
Building upon widely adopted techniques in low-precision training ... we propose a mixed precision framework for FP8 training.
...
all three GEMMs associated with the Linear operator, namely Fprop ..., Dgrad ..., and Wgrad ..., are executed in FP8.
...
we maintain the original precision ... for the following components: the embedding module, the output head, MoE gating modules, normalization operators, and attention operators.
...
for activations, we group and scale elements on a 1x128 tile basis ...
for weights, we group and scale elements on a 128x128 block basis ...
...
we adopt the strategy of promotion to CUDA Cores for higher precision ...
...
we adopt the E4M3 format on all tensors for higher precision.
...
we calculate the maximum absolute value online for each 1x128 activation tile or 128x128 weight block.
```

以及附录里的验证结论：

```1336:1344:markdowns/papers/DeepSeek-V3 Technical Report.pdf_by_PaddleOCR-VL-1.5.md
### B.1. FP8 v.s. BF16 Training
We validate our FP8 mixed precision framework with a comparison to BF16 training ...
... demonstrate that the relative error remains below 0.25% with our high-precision accumulation and fine-grained quantization strategies.

### B.2. Discussion About Block-Wise Quantization
...
block-wise quantization of activation gradients leads to
model divergence ...
```

## 1. 他们是怎么做 FP8 训练的

整体上，作者采用的是**混合精度 FP8 训练**：

1. **把最重的 GEMM/Linear 计算放到 FP8**
   线性层相关的三类 GEMM 都用 FP8：
   - `Fprop`：前向
   - `Dgrad`：对激活的反向
   - `Wgrad`：对权重的反向

   这些 GEMM 的输入是 FP8，输出是 `BF16` 或 `FP32`。这样做的目标是同时拿到更高吞吐和更低显存占用。

2. **不是所有模块都用 FP8**
   他们明确把一些对数值更敏感的模块保留在 `BF16/FP32`：
   - embedding
   - output head
   - MoE gating
   - normalization
   - attention

   这说明他们的策略不是“极端低精度”，而是“把 FP8 用在最值得用的地方”。

3. **激活缓存、MoE 通信也尽量低精度**
   - 线性层反向需要的激活会缓存成 FP8，减少显存。
   - MoE 路由中的部分激活/梯度在通信前也量化成 FP8，降低通信带宽压力。
   - 但 forward/backward 的 combine 关键部分仍保留 `BF16`，避免精度掉太多。

4. **优化器状态也做了分层处理**
   - AdamW 的一阶、二阶矩用 `BF16`
   - 但 **master weights** 和用于 batch accumulation 的 **gradients** 仍保留 `FP32`

   也就是说，状态存储并非统一 FP8，而是按敏感度分配精度。

## 2. 他们是怎么保证 FP8 训练精度的

这部分是论文最有价值的地方，核心有 6 点。

### 2.1 细粒度量化，专门对付 outlier
作者认为 FP8 最大问题是动态范围小，容易被激活/梯度中的 outlier 拖垮。

所以他们没有做粗粒度的 tensor-wise scaling，而是做了**更细粒度的分组缩放**：

- **激活**：按 `1x128` tile 分组缩放
- **权重**：按 `128x128` block 分组缩放

这样每个小组各自算 scale，就不会因为少数极端值让整个 tensor 的量化精度变差。

这里的“粒度”可以理解成：**一个 scaling factor 到底负责多少个元素**。

- 如果是 **tensor-wise**，那就是整个张量共用一个 scale，粒度最粗。
- 如果是 **1x128**，那就是每 `128` 个连续通道共用一个 scale。
- 如果是 **128x128**，那就是每 `16384` 个元素共用一个 scale。

所以从粗到细，大致可以理解为：

`tensor-wise  >  block-wise(128x128)  >  tile-wise(1x128)`

粒度越细，每组内部的数值分布越集中，outlier 对整组 scale 的破坏就越小；代价是需要维护更多 scale，也需要在 GEMM 中支持更细粒度的反量化。

更具体地说，这里的分组方式是围绕 **GEMM 的维度结构**设计的。假设线性层前向是：

`Y = XW`

其中：

- `X` 是激活，形状可近似看成 `M x K`
- `W` 是权重，形状可近似看成 `K x N`
- `Y` 是输出，形状是 `M x N`

那么：

- 对激活做 `1x128`，意思是：如果线性层输入原始形状是 `[micro_batch_size, sequence_length, hidden_size]`，那么在做 GEMM 前通常会展平成 `X[num_tokens, hidden_size]`，其中 `num_tokens = micro_batch_size * sequence_length`。这里的 `X` 每一行就是一个 token，对应原张量里的一个 `x[b, s, :]`；所谓“通道维 `K`”，指的就是展平后 `X` 的第二维，也就是原始张量的 `hidden_size` 这一维。`1x128` 就是沿着这条 `hidden_size / K` 维，每 `128` 个元素分一组量化。
- 对权重做 `128x128`，意思是：对 `W` 在 `K x N` 平面上，每 `128 x 128` 个参数分一组。

这样设计背后的直觉是：

- **激活的异常值更像“按 token 出现”**。某个 token 的某些通道可能特别大，所以按“每个 token、每 128 个通道”单独缩放更稳。
- **权重相对更静态、更规则**，用 `128x128` 的二维 block 能在精度和实现开销之间取得更好的平衡。

还要注意，论文里说的 per-group scaling factors 是沿着 **GEMM 的内积维 `K`** 引入的。也就是说，在做点积时，不同的 `K` 段会用不同 scale，而不是整行或整列只用一个 scale。这一点很关键，因为 FP8 误差往往正是在长 `K` 维累加时被放大的。

另外，激活在前向和反向里看到的“方向”并不一样：

- 前向时，激活通常以 `1x128` tile 的方式量化并存储；
- 到反向 `Dgrad/Wgrad` 时，经常需要把它看成转置后的访问模式，所以会出现论文附录里提到的 `128x1` 视角。

这里不要把 `1x128` 和 `128x1` 理解成“同一个时刻有两套互相矛盾的量化粒度”，更准确地说，它们是**同一份激活在不同 GEMM 视角下的两种布局**。

以线性层为例，前向是：

`Y = XW`

其中 `X` 的形状是 `[num_tokens, hidden_size]`。这时 `X` 的每一行对应一个 token，所以前向把激活量化成 `1x128` 很自然，意思就是：

- 固定一个 token；
- 沿着它的 `hidden_size` 维；
- 每 `128` 个元素共用一个 scale。

但在反向里，尤其是计算权重梯度时，会用到：

`dW = X^T dY`

这时参与 GEMM 的已经不是 `X`，而是 `X^T`。`X` 原来按行组织的 `1x128` 小段，经过转置后，就会变成 `128x1` 的列状小段。也就是说：

```text
前向视角:
X = [num_tokens, hidden_size]

token0 -> [ h0 h1 h2 ... h127 ] [ h128 ... h255 ] ...
          <---- 1x128 tile ---->

反向求 dW 视角:
X^T = [hidden_size, num_tokens]

          [ h0   ]
          [ h1   ]
          [ h2   ]
          [ ...  ]
          [ h127 ]
          <128x1>
```

所以，`1x128 -> 128x1` 本质上是同一批数值在 `X` 和 `X^T` 两种矩阵视角下的变化。论文里专门提到 backward 里要从 `1x128` 转成 `128x1`，不是因为作者想额外引入一种新粒度，而是因为反向 GEMM 的访问方向变了，原来的量化 tile 不再和新的矩阵读取方式天然对齐。

这也解释了为什么这一步会比较麻烦：如果硬件不能直接高效支持“转置后读取 + 量化格式转换”，那就只能把前向缓存的激活先读出来、反量化、转置、再重新量化成 `128x1`，于是会产生额外的内存读写与格式转换开销。

这也是为什么作者没有简单把激活也统一成 `128x128 block`。虽然 block-wise 在工程上更省事，因为转置后更容易复用，但它会把**多个 token 混在同一个 scale 组里**。一旦某些 token 的 activation gradient 特别大，就会把这一整块的 scale 拉大，导致其他正常 token 的小值被量化得更粗，最后误差沿着 Dgrad 链式传播，甚至训练发散。

特别重要的一点是：**激活和梯度不能简单也做成 block-wise**。附录 `B.2` 直接给了反例，Dgrad 如果做 block-wise quantization，会在 16B MoE 上训练发散。作者推测原因是 activation gradient 在 token 之间分布极不均衡，存在 token 相关的 outlier，block 级缩放压不住。

#### 补充：DeepGEMM 里的三个 FP8 量化算子

`DeepGEMM` 在 `deep_gemm/utils/math.py` 里提供了三个和论文粒度很对应的量化函数：

- `per_token_cast_to_fp8`
- `per_channel_cast_to_fp8`
- `per_block_cast_to_fp8`

它们的共同逻辑其实是一致的：

1. 先把输入张量看成一个 `2D matrix`
2. 按某种粒度把元素分组
3. 对每组求 `amax = max(abs(x))`
4. 用 `sf = amax / 448.0` 得到 scale
5. 用 `x / sf` 缩放后转成 `torch.float8_e4m3fn`
6. 返回 `(量化后的 FP8 张量, scale 张量)`

这里的 `448.0` 可以理解成 `E4M3` 可表示范围上界；而 `use_ue8m0=True` 时，会把 scale 再向上取整到 `2` 的幂，方便硬件处理，也和论文里提到的 round scaled / integral power of 2 思路一致。

这三个函数的区别，不在于“怎么算 scale”，而在于：**一个 scale 覆盖哪一组元素**。

##### 1. `per_token_cast_to_fp8`

它的输入是一个二维张量 `x[m, n]`。代码里先把第二维 `n` pad 到 `128` 的倍数，再做：

`x_view = x_padded.view(m, -1, 128)`

这意味着：

- 固定第 1 维的一行；
- 沿着第 2 维每 `128` 个元素切一组；
- 每组单独求一个 scale。

所以它的语义就是：

- **每一行内部按 128 个元素分组量化**
- scale 的形状是 `[m, ceil(n / 128)]`

如果把 `x` 看成线性层输入激活 `X[num_tokens, hidden_size]`，那么它正好对应论文里的：

- **activation `1x128` tile quantization**

也就是：

- 每个 token 一行
- 沿 `hidden_size / K` 维
- 每 `128` 个元素共享一个 scale

##### 2. `per_channel_cast_to_fp8`

它同样接收 `x[m, n]`，但要求 `m % 128 == 0`，然后做：

`x_view = x.view(-1, 128, n)`

再对中间那一维 `128` 做 `amax`。这意味着：

- 固定第 2 维的某一列；
- 沿着第 1 维每 `128` 行切一组；
- 每组单独求一个 scale。

所以它的语义就是：

- **每一列内部按 128 个元素分组量化**
- scale 的形状是 `[m / 128, n]`

从几何上看，它对应的是 **`128x1` 的列状分组**。如果把输入看成转置后的激活 `X^T[hidden_size, num_tokens]`，那它就正好对应前面说的：

- 前向缓存的是 `1x128`
- 反向按 `X^T` 视角消费时，变成 `128x1`

所以可以把它理解成：**`per_channel_cast_to_fp8` 更接近“转置视角下的激活量化”**。

`DeepGEMM` 的测试里也能看到这一点：有些 `einsum` 场景会先把 `[b, h, d]` reshape 成 `[b, h*d]`，再做 `per_channel_cast_to_fp8`，最后 scale 被 reshape 成 `[ceil_div(b, 128), h, d]`。这说明它是在“沿 batch/token 这一维分组”，而不是沿 hidden 维分组。

##### 3. `per_block_cast_to_fp8`

它会把 `x[m, n]` 的两维都 pad 到 `128` 的倍数，然后做：

`x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)`

接着对这两个 `128` 维一起取 `amax`，所以它的语义是：

- 在二维平面上按 `128x128` 切块
- 每个 block 共用一个 scale
- scale 的形状是 `[ceil(m / 128), ceil(n / 128)]`

这就直接对应论文里的：

- **weight `128x128` block quantization**

因为权重矩阵通常写成 `W[K, N]`，对它做 `per_block_cast_to_fp8`，就是在 `K x N` 平面上每 `128x128` 个参数共用一个 scale。

##### 4. 把三者和论文里的粒度一一对应起来

如果用线性层的 GEMM 记号：

- 激活：`X[M, K]`
- 权重：`W[K, N]`

那么大致可以这样记：

- `per_token_cast_to_fp8(X)`  
  对应 **`1x128` activation tile**，即每个 token 的 hidden 向量按 `K` 维每 128 个元素分组。

- `per_channel_cast_to_fp8(X^T)`  
  对应 **`128x1` activation tile**，即同一份激活在转置后、按列访问时的量化布局。

- `per_block_cast_to_fp8(W)`  
  对应 **`128x128` weight block**，即权重矩阵上的二维 block 量化。

所以，这三个函数可以看成是 DeepSeek 论文里三种典型 FP8 粒度在工程实现里的直接映射：

- `per_token` = 前向激活 / 按 token 切 `1x128`
- `per_channel` = 转置视角激活 / 按列切 `128x1`
- `per_block` = 权重 / 二维切 `128x128`

### 2.2 提高累加精度，不信任默认 Tensor Core FP8 累加
作者发现 H800 上 FP8 GEMM 的默认累加精度只有大约 14 bit，K 很大时误差会明显放大；他们举的例子里，`K=4096` 时最大相对误差接近 `2%`。

所以他们用了一个关键技巧：

- Tensor Core 先做一段低精度 MMA
- 每累计到一个间隔 `N_C=128`
- 就把中间结果提升到 CUDA Cores
- 在 CUDA Core 的 `FP32 register` 中做**全精度 FP32 累加**

这本质上是在修正 FP8 GEMM 的“乘法可以低精度、但累加不能太差”的问题。论文明确说，这个策略是他们能把 FP8 训练跑稳的重要原因。

### 2.3 统一使用 E4M3，优先 mantissa 精度
很多 FP8 方案会混用：
- 前向用 `E4M3`
- 反向/梯度用 `E5M2`

但这篇论文选择了**所有 tensor 都用 `E4M3`**。原因是他们更看重 mantissa 精度，而不是更大的 exponent 范围。

之所以敢这样做，是因为前面的**细粒度 scaling** 已经弥补了动态范围不足的问题。换句话说：

- 动态范围问题：靠小组缩放解决
- 有效精度问题：靠 `E4M3` 更多 mantissa 保证

### 2.4 在线量化，而不是 delayed quantization
很多框架用 delayed quantization，用历史统计值来估当前 scale。作者认为这会让 scale 不够准，也增加系统复杂度。

他们改成了**online quantization**：

- 对每个 `1x128` activation tile 或 `128x128` weight block
- 在线计算当前最大绝对值
- 直接据此求 scale
- 再量化成 FP8

这能让 scale 更贴合当前数据分布，减少量化误差。

### 2.5 关键路径保留高精度
除了前面说的 attention、norm、gating 等模块保留高精度，作者还对一些特殊激活做了额外保护：

1. **attention 后接 linear 的输入**
   - 这部分激活对反向也敏感
   - 他们用了一个定制的 `E5M6` 格式
   - 并要求 scaling factor 是 `2` 的整数幂，减少重排/转置时的额外量化误差

2. **MoE combine 关键部分保留 BF16**
   - forward/backward combine 不降到 FP8
   - 防止 MoE 通信链路中的关键位置累计误差过大

### 2.6 用实验验证“精度损失在可接受范围内”
他们不是只讲方法，还做了 BF16 对照实验：

- 小模型：约 `16B` 参数，训练 `1.33T` tokens
- 大模型：约 `230B` 参数，训练约 `0.9T` tokens

结论是：**FP8 相对 BF16 的 loss 相对误差始终低于 `0.25%`**。作者认为这个误差已经落在训练随机性带来的波动范围内。

## 3. 一句话总结

如果把这篇论文的 FP8 训练方案压缩成最核心的结论，就是：

- **怎么做 FP8 训练**：把主要 GEMM 计算、部分激活缓存和部分通信放到 FP8，但对 attention、norm、gating、embedding、output head 以及 master weight / 累积梯度等关键部分保留更高精度。
- **怎么保证精度**：靠 **细粒度量化 + 高精度 FP32 累加 + 全 E4M3 + 在线量化 + 关键模块保高精度 + 特殊路径额外保护** 这套组合拳，而不是单靠某一个技巧。

如果你愿意，我可以继续把这一部分再整理成一版更适合做笔记的格式，比如：
1. `FP8 训练流程图版`
2. `精度保障机制表格版`
3. `与 Transformer Engine / 常见 FP8 方案的差异版`