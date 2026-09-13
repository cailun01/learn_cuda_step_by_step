# FSDP1 第一性原理：Andrew Gu 那封设计帖

> 原文：[dev-discuss *Rethinking PyTorch Fully Sharded Data Parallel (FSDP) from First Principles*](https://dev-discuss.pytorch.org/t/rethinking-pytorch-fully-sharded-data-parallel-fsdp-from-first-principles/1019)（2023-01，[`@awgu`](https://dev-discuss.pytorch.org/u/awgu)）  
> 内部笔记外发。作者后来说：**这篇写的是 FSDP1**，不要当成 FSDP2。不写 autograd，也不写 caching allocator（那半边见 [CCA 邮单](./torch_fsdp1_cca.md)）。
>
> 帖子 `#8`（[`ringohoffman`](https://dev-discuss.pytorch.org/t/rethinking-pytorch-fully-sharded-data-parallel-fsdp-from-first-principles/1019/8)，2023-09）问共享参数能不能靠「每模块多个 `FlatParamHandle`」做。楼里 Andrew 没回这一问。
>
> 和本目录其它笔记：
> - FSDP1 论文（同一套 `FlatParameter` / wrap / $F$）：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)
> - FSDP1 × allocator：[`torch_fsdp1_cca.md`](./torch_fsdp1_cca.md)
> - FSDP2 拆掉 `FlatParameter`：[`torch_fsdp2_torchtitan.md`](./torch_fsdp2_torchtitan.md)
> - 演进：[`fsdp_evolution.md`](./fsdp_evolution.md)

论文讲算法和数字。这封帖把 **FSDP1 为什么长成包装器 + 一块扁参数** 从约束往下推，并记下 2023 年初已经做完的拆分：`FlatParamHandle`、`use_orig_params`、hook 版 `fully_shard`。后面 FSDP2 同名 API 仍按 unit 分组，只是不再 flatten。

---

## 1. 先把词钉死

**数据并行：** 参数复制，各 rank 算本地 grad，AllReduce 出全局 grad，优化器也复制一份。

**切分数据并行：** 参数切开，算前 AllGather，用完丢掉。每 rank 只管自己那一段，所以只要对应的 grad shard：完整本地 grad 做 ReduceScatter，优化器也只 step shard。峰值 = 切过的参数 / 梯度 / 优化器状态 + **同时物化的那几块完整参数**里最大的。

**FSDP：** sharding factor = 世界规模，不复制。论文和这封帖都叫它 ZeRO-3 的一种实现，难点是嵌进 PyTorch。factor 改成机内卡数就是 HSDP。

从 Fairscale 上收进 PyTorch。性能是一等约束：不快的设计等于不能用。

---

## 2. 通信两条约束 → `FlatParameter`

对着 NCCL、NVIDIA GPU：

1. 各 rank 输入要一样大，才能走更快的 `all_gather_into_tensor` / `reduce_scatter_tensor`（不是吃列表、不均分的那对）
2. 总量固定时，少发几次、每次大一点，更好

于是有 `FlatParameter`：1D，把 $n$ 个原参数 flatten 再 concat，右边可 pad 到均分。它是通信原子，也拥有这些原参数的存储。

算某个原参数时，整块必须已经 unshard，只能在这段计算外再 reshard。所以一块里应装「差不多同时用到」的参数；理想情况每个 forward / backward 每块只 unshard/reshard 一次，AG 次数最少。

**关键问题：** 给定模型，参数怎么分进各块？

---

## 3. 构造规则：包装器 + 模块树

`FullyShardedDataParallel` 是模块包装器，构造时和运行时都改被包的模块。Eager 下构造时只有静态 `nn.Module` 树，只能赌作者把该在一起的参数放进同一棵子树。

**规则 1：** `FullyShardedDataParallel(module)` 把 `module` 里还没被压扁的参数打成**一块**新的 `FlatParameter`，挂在这个 FSDP 实例上。

从 `print(model)` 就能读出谁属于哪一块，好查。只包根模块 = 全世界一块 = 没有 overlap，峰值带着整模完整参数。要多块，就必须嵌套 / 递归 wrap。

手写：自底向上 `submodule = FullyShardedDataParallel(submodule)`。模型大了用 auto wrap（参数量阈值、目标类型）。

更早一层历史：双包装 `FullyShardedDataParallel(FlattenParamsWrapper(module))`。前者负责 AG，后者把原参数设成 AG 结果上的 view。两者合在一起才是逻辑上的 unshard。

---

## 4. 何时 unshard：四个点

**约束 3：** 正确性上，模块算 forward/backward 时参数必须是完整的，只能在这段外 reshard。显存上活得越短越好；吞吐上 unshard/reshard 次数越少越好。

**规则 2：** 固定一块、固定一次 forward 或 backward，只 unshard + reshard **各一次**。块数定了，AG 次数就钉在「块数 × 2」，算法本身不再加通信。

规则 1 + 2 + 约束 3 把时刻钉死。拥有这块的那个模块（规则 1 保证一对一）：

| 点 | 做什么 |
|---|---|
| pre-forward | unshard |
| post-forward | reshard |
| pre-backward | 该模块 forward 输出上的 tensor 要算 grad 之前 unshard |
| post-backward | `FlatParameter` 自己的 grad 算完 reshard |

另外还有整次 forward 前的 root pre-forward，以及整次 backward 后的 final callback。

---

## 5. 拆开：`FlatParamHandle`

旧设计：一个 `FullyShardedDataParallel` 实例直接管它那一块（四个点都写在包装器里）。Andrew 的点：wrap 不是必须的；规则 1 把「一个包装器 = 一块扁参数」绑死，把「我们故意选了这条简化规则」藏起来了。

一旦分组定了，可以拆成两层：

- 上层编排：何时对哪些块 unshard/reshard（可以是包装器，也可以不是）
- 下层 **`FlatParamHandle`**：严格 1:1 管一块的数据

2022 年已经按这个拆过内部。拆完之后 `FlatParameter` 就是一个普通 `nn.Parameter`。

同一套 unshard/reshard 代码，不管调用来自 forward、backward 还是 checkpoint。这条纪律让后面加 `use_orig_params` 能「差不多直接能用」。

---

## 6. `use_orig_params=True`

优化器默认 step `module.parameters()` 里登记的那些。旧路径登记的是 `FlatParameter`，原参数被摘掉、换成普通 `Tensor`，优化器只看见扁的，原参数没了。

切完之后仍可按 SPMD 给原参数定义语义：这个 rank 的 shard 里有这段，就返回这段（以及对应 grad）；没有就空 tensor / `None`。但切法不尊重原 shape，返回的是**压扁后的 shard**，张量结构没了。

打开 `use_orig_params=True` 之后，`named_parameters()` 出的是原来的 FQN，不是 `.flat_param`。一块里可以混不同 `requires_grad`、可以给优化器分 param group。当时希望以后默认打开。

回帖里有人以为这个旗标只是「允许冻参数」。Andrew：冻 / 不冻能进同一块是效果之一，不只干这个；不同 weight decay 的 param group（全都可以训）也靠它。更好的名字不是 `allow_frozen_params`。

---

## 7. 从包装器到 hook 版 `fully_shard`

当时还有一套更宽的 eager composable API 合同：**保住模块树和 `named_parameters()` 的原 FQN**。包装器管数据、FQN 带 `_fsdp_wrapped_module`，都违约。`FlatParamHandle` + `use_orig_params` 是履约的前提。

落地：pre/post-forward 改成 `nn.Module` hook；包装器上的逻辑抽到 `_FSDPState`；露出 `fully_shard`。

三步图（帖里的箭头）：

1. 包装器和 `FlatParameter` 中间插入 `FlatParamHandle`
2. 逻辑上：上层可以不再是包装器，只在模块上挂 hook
3. `fully_shard` 当上层，可以对多个模块 / 多块（1:k）

**这里的 `fully_shard` 仍建 `FlatParameter`。** 只是不再换类、FQN 干净。FSDP2 后来沿用这个名字，存储改成 per-parameter `DTensor`，不要扁参数。Andrew 2024-07 自己划清：这篇是 FSDP1；FSDP2 分组方式一样，通信前用 copy 拼，不再 flatten/concat。

一次 `fully_shard` = 一个 FSDP unit。要自底向上：先子模块，最后根。先包根再包孩子会炸。只包根能跑，但没有 overlap，没意义。

---

## 8. 当时看成下一步的两件事

### 8.1 换一种切块

关键问题还是「怎么分组」。两条路：在现有合法切法里搜得更好；或放宽合法切法。

用两个数参数化：（每块每次 forward/backward 的 unshard/reshard 次数，每次涉及几个模块）

| 类 | 含义 |
|---|---|
| 当时 | (1 对, 1 个模块) —— 规则 1 |
| 新类 | (1 对, 2 个模块) —— A 模块 unshard，B 模块才 reshard |

新类能把**两个兄弟模块**打进一块，不必带上父亲。这违反规则 1，现有包装器做不了；hook 版上层可以编排，兄弟可以 n:1 对着一个 `FlatParamHandle`。

2022 夏试过，吞吐和显存都有苗头。用第一轮执行顺序来选切法，稳健性不够，有一串 blocker。FSDP2 **没有**沿用「看第一轮执行顺序」；分组仍由用户对哪些模块调用 `fully_shard` 决定。

Andrew 后来对「自动分组」的态度：不要做进 FSDP 核心。DeepSpeed 那样对新用户友好，生产和专家场景难插手、难解释。FSDP 保持手写 unit，自动工具做在上面，最好按领域做。

### 8.2 省显存的微调

微调时大部分参数冻住，本不该占 grad / 优化器状态。`FlatParameter` 拥有一整段存储：`use_orig_params=False` 时一块里不能有不同的 `requires_grad`；`True` 时能标，但**只要有一个要 grad，整块都有 grad**，冻住的那几段是零。

一个解法：放宽规则 1，每个模块最多两块——要 grad 的一块，不要的一块。通信最多 2 倍，换 grad 显存。实现上「每模块多个 `FlatParamHandle`」大部分已经能跑，卡在 checkpoint；值不值得加复杂度，当时没拍板。

LoRA 用户回帖踩过 `FlatParameter requires uniform requires_grad`。Andrew：当时设计仍是每模块最多一个 handle。

### 8.3 更远

HSDP 已经是「$F$ 不必等于 $W$」。若 NCCL 有好用的 all-gatherv / reduce-scatterv，约束 1 能松，就可以换成**保 shape 的切法**，Shampoo 这类非逐点优化器才吃得下——和论文 §7.2.1「切法切断参数边界」是同一个坑。编译器可以用来搜切法，或撑更宽的那一类构造。

`FlatParameter` / `FlatParamHandle` 被说成「共享连续存储的一组 tensor」和「管这块数据的实体」，作者觉得可能不止 FSDP 用得上。FSDP2 后来把「连续存储」从参数表示里拆走，分组还在。

---

## 9. 楼里和 `#8`

**不连续参数。** 当时不支持 channels-last / sparse。有人问有没有实际参数用这些 layout，提问者自己也还没上。

**`#8` 共享参数。** 问：每模块多个 `FlatParamHandle`（微调那节）能不能用来加强共享参数？计划有没有？楼里没有回答。论文的建议仍是放到 LCA unit，整段使用期间不切；FSDP2 也还在啃共享参数。多个 handle 按「冻 / 不冻」拆存储，和「同一权重出现在两个地方」不是同一个问题，帖子没把两条线接上。

**FSDP2 分组。** 用户对哪些模块调用 `fully_shard`，逻辑分组与 FSDP1 对同一批模块 wrap 相同。通信时对组内参数 / 梯度做 device copy。例子看 torchtitan 的 Llama。

**套用时的坑（2024）。** `fully_shard` 必须自底向上。对 `named_modules()` 里每个 `Linear` / `MultiheadAttention` 都包一遍，会把 Attention 里的 `NonDynamicallyQuantizableLinear` 再包一层，重叠。只包根能跑但没 overlap。
