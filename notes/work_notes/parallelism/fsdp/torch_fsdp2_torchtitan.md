# PyTorch FSDP2：用户 API 与系统设计

> 主要来源：
> - 用户向文档：[pytorch/torchtitan `docs/fsdp.md`](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md)
> - 设计 RFC：[pytorch/pytorch#114299](https://github.com/pytorch/pytorch/issues/114299)「\[RFC\] Per-Parameter-Sharding FSDP」（2023-11，`@awgu`）
> - RFC 全文存档（正文 + 截至 2026-11 的 82 条评论）：[`Per-Parameter-Sharding_FSDP_pytorch_issue114299.md`](../../../../markdowns/blog/Per-Parameter-Sharding_FSDP_pytorch_issue114299.md)
>
> RFC 是 FSDP2 的设计文档，FSDP1 的 `FlatParameter` 只出现在 RFC 的 Motivation 一节。torchtitan 那篇写的是同一套设计的用户侧摘要，系统细节则让读者回看 RFC。
>
> 这里说的 FSDP1 和 FSDP2 都指 **PyTorch 官方的两代实现**，不是 Megatron-FSDP 的 v1/v2。
>
> 同目录相关笔记：
> - 演进总览：[`fsdp_evolution.md`](./fsdp_evolution.md)
> - FSDP1 论文：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)
> - FSDP1 为什么必须做 CPU 同步：[`torch_fsdp1_cca.md`](./torch_fsdp1_cca.md)
> - FSDP1 的 `fully_shard` 仍是扁平参数：[`torch_fsdp1_first_principles.md`](./torch_fsdp1_first_principles.md)
> - Megatron 侧如何吸收：[`mfsdp_v2_design.md`](./mfsdp_v2_design.md)

---

## 1. 为什么重写

FSDP1（`FullyShardedDataParallel`）已经能把参数分组通信，也能把通信与计算重叠，所以通信本身不是重写的主因。RFC 和 torchtitan 都把根因定在 **`FlatParameter`** 上：FSDP1 先把一个 unit（一次 FSDP 包装覆盖的模块子树）里的参数 flatten、再 concat，然后把整段既当作一个通信组（bucket），也当作模块上的「那一个」参数。

通信侧因此很规整：一块连续内存，一次 all-gather（AG）、一次 reduce-scatter（RS），几乎不需要额外的 copy。代价是「组里的一段」不再是独立的 tensor，此后凡是需要按单个参数处理的逻辑，都得绕开这层表示。

### 1.1 FSDP1 的不足

RFC 和 torchtitan 列的是重写的理由，并不是 FSDP1 的全部问题。它们对根因的判断是对的：通信本身已经足够干净，卡住的是 `FlatParameter`——它把参数的表示方式固定住了。下面按「说得对」「说得过头或表述有混淆」「没进重写清单」三类分开讨论。依据见 FSDP1 [论文](./torch_fsdp1_paper.md)、[第一性原理帖](./torch_fsdp1_first_principles.md)、[allocator 讨论帖](./torch_fsdp1_cca.md)。

**无法按单个参数区别对待（可组合性）**：冻结一部分参数、只对一部分参数做类型转换（cast）、在同一层里混用 fp8 和 `bf16`，抽象看都是「对某个 `nn.Parameter` 单独做一件事」。这些参数一旦进了 `FlatParameter`，就只剩下一段 offset。`@awgu` 在 2023 年 1 月的设计帖里已经说明过这个限制：`use_orig_params=False` 时，同一块里的原参数必须共享同一个 `requires_grad` 取值；`use_orig_params=True` 时各原参数可以分别设置 `requires_grad`，但底层存储仍是一整块——**只要有任何一个参数需要梯度，整块 `FlatParameter` 都会分配完整梯度**。被冻结的参数对应的梯度槽位依然存在，值是 0，显存照样占着。

所以 RFC 说「冻结的和未冻结的参数进同一个通信组会多占显存」是对的：问题不在完全不能混，而在混了也省不下梯度存储。把每个模块拆成两个 `FlatParamHandle`（要梯度的一块、不要梯度的一块）能省下这部分显存，代价是通信量最多翻倍；FSDP1 没有把它作为默认做法。

精度方面，fp8 和其他精度进同一次 AG 时，dtype、对齐、通信体积都被绑在整组上。FSDP1 的混合精度是按**整块** `FlatParameter` 做 cast，不能在同一组里按参数选精度。这一条 RFC 说得准确。

**Checkpoint 又慢又复杂**：训练侧的表示是扁平分片，而 DCP（Distributed Checkpoint）要的却是每个参数一个分片的 `DTensor`，两种表示对不上。FSDP1 为此要维护三种 state dict，具体差别见 §2.4。

参数的 **FQN**（fully-qualified name，模块树上的完整路径，例如 `layer1.attn.q_proj.weight`）之所以会多出 `_fsdp_wrapped_module.` 这类前缀，是因为包装器改了模块树，而不是扁平参数本身造成的。FSDP1 后期已经有 hook 版 `fully_shard` 加 `use_orig_params`，FQN 可以保持原样。因此下面两件事应当分开说：(a) 包装器改模块树导致 FQN 变化；(b) 扁平分片与按参数的 checkpoint 对不上。

**和其他并行方式组合困难**：问题在于，扁平分片的边界是 concat 之后的第几个元素，而不是某个参数的第几行。把它和张量并行的 `DTensor` 叠在一起，或者改 `device mesh`，都得对着这段 offset 反推。论文里已经能用 `parallelize_module` 做 2D，困难在于实现，而不在于做不到。RFC 把「保持 FQN、能和 DDP / activation checkpoint 组合」写成硬性约束，针对的是包装器改模块树这一条；扁平参数切断了原 tensor 的 shape 是另一类问题，优化器一节讲得更清楚（见下文）。

**编译器难以改通信分组**：`torch.compile` 若要改 AG/RS 的分组，面对的是一整块 `FlatParameter`，而不是一张「参数 → 通信组」的映射表。`@awgu` 当时也说过，编译器可以用来**搜索 `FlatParameter` 的切法**；但那是在「已经 flatten 好的块」这个集合里搜，不是把参数拆开再重新编组——RFC 要的是后者。方向是对的：FSDP1 也考虑过编译器，只是目标不同。

**显存不确定，要靠 CPU 同步来压**：`record_stream` 让 `del`（Python 侧释放引用）和 `blockFree`（把内存块交还给 allocator）不在同一时刻发生，显存峰值因此不稳定。`limit_all_gathers` 用 CPU 同步保证第 i 层回收完成后才去 all-gather 第 i+2 层。`@janeyx99` 在那篇 allocator 笔记里写得很清楚：这就是把同时在飞的 all-gather **限制成最多 2 层**，forward 的 overlap 依然存在（刚好超前一层），并不是 overlap 完全消失。代价是 CPU 被卡住、层与层之间留出约 200µs 的空隙；backward 里 autograd 自己 malloc，这个限制管不到，显存尖峰依旧存在。FairScale 和 DeepSpeed ZeRO 也采用 `record_stream`。Natalia 的观点是：这个 API 适合「把 tensor 交给用户、由用户在旁路 stream 上使用」的场景；FSDP 控制的是整条计算路径，不必依赖它。

**初始化流程别扭**：RFC 写「必须先物化再切分」，这个说法过于绝对。FSDP1 论文里已经有 deferred init：在 fake device 上记录初始化操作，再按 unit replay 到 GPU。剩下的问题才是真正的差异：跨 unit 的初始化依赖会断；常见路径仍然先在 GPU 或 CPU 上建出完整模型再切分；「先在 meta 上切分、只分配分片存储」这条路径只有 FSDP2 才走顺（`to_empty` 加用户自己的 `init_weights`）。要防的是这条 meta 流程上漏初始化或初始化两遍；但这不等于说 FSDP1 完全没有延迟初始化。

**API 和实现过于庞杂**：开关之所以多，是因为包装器、扁平参数、原参数这三套表示要互相转换。`use_orig_params=True` 只是在扁平参数上再暴露出原来的参数 view，复杂度依然存在——`@awgu` 在 RFC 里也是这么说的。非测试代码约 14k 行缩减到约 3k 行，这是 RFC 给出的数字。不过 2023 年初 FSDP1 已经把 `FlatParamHandle` 和 hook 版 `fully_shard` 拆了出来，体积在缩小；FSDP2 去掉的是扁平参数本身，并不是从「只有包装器」一步跳到 mixin。

这些不足可以归结为一句：**通信侧的表示（一块 flat buffer）反过来决定了参数表示。**

**RFC 没有写、但 FSDP1 论文自己列为局限的两点**：

- **优化器数学不等价**（论文 §7.2.1）。原因在切分方式，不在「用了 FSDP」本身。

  `FlatParameter` 先把 unit 里所有参数 flatten、concat，再按 **1D 元素个数**均分成 $F$ 段。切在哪里只看「第几个元素」，不看「这是哪个 `nn.Parameter`、它原来是几乘几」。假设一块里有三个长度为 10 的参数、切到 4 张卡：pad 成 32 后每卡 8 个元素，0 号卡拿到第一个参数的前 8 个，1 号卡拿到的则是它剩下的 2 个加上第二个参数的前 6 个。优化器 `step` 看到的就是这段 1D 分片。

  逐元素的更新（Adam 的一阶、二阶动量）仍然和单卡一致，因为每个元素各自独立更新。会出问题的是那些**必须拿到「某个原参数的完整张量、并且保持原 shape」**的计算：

  - 这个参数的范数（LAMB 的 trust ratio、按参数做的裁剪）：每张卡手里都不是完整的那一个 tensor，有的卡上的数据还混着别的参数，因此无法在本地算出这个参数的 `norm`。
  - 近似二阶方法（Shampoo 等）：要按矩阵的行、列估计预条件子，而 1D 分片里已经没有行、列的概念。
  - 所有参数上的全局统计量（例如全局 grad norm）：必须额外通信才能拼回来。

  论文指出，要修就得改成不均分、padding 或增加通信。`@awgu` 寄希望于 NCCL 的 all-gatherv 和**保 shape 的切法**。FSDP2 把每个参数单独做成 `DTensor(Shard(0))`：不再把两个参数合并进同一段 1D，切的是第 0 维，Adam 的逐元素更新和「按行」的结构都比扁平化更贴合原 tensor；但单个参数仍可能被切开，按整个 tensor 做的范数和预条件仍然要跨 rank 归约，并不像论文所说的那样「与本地训练数学等价」。Muon / BlockAtomic 是这条线的后续工作，不在 RFC 列出的四条理由里。

- **共享参数**（论文 §7.2.2）。这里的「共享」指同一个 `nn.Parameter` 对象被两个模块引用（典型例子：`embed.weight is lm_head.weight`）。

  `FlatParameter` **拥有** unit 里所有原参数的 storage，原参数只是这块 1D 上的 view。下面把这块被共享的权重记为 W。同一份权重只能被**一个** `FlatParameter` 拥有；若它进入两个 unit，就等于有两个 owner：unit0 算完 embed 就立刻释放完整参数（reshard），其他 rank 上的分片被丢弃，W 的 storage 缩回本卡那一截（或直接空掉）；随后 unit1 计算 lm_head 又需要完整的 W，autograd 与 view 对不上，报 **missing storage** 或 **size mismatch**。

  论文给出的办法是把 W 放进所有使用点的**最低公共祖先（LCA）** 那个 unit。embed 和 lm_head 的 LCA 往往就是 root，于是 W 从第一次用到最后一次用都保持 unsharded，几乎横跨整个 forward 与 backward。这样一来，显存峰值就不再停留在「一次只物化一个 unit」的水平：这块 `FlatParameter` 会长期驻留。作者当时还在寻找更好的管理方式。

  FSDP2 里每个参数各自是一个 `DTensor`，不再出现「两块 `FlatParameter` 抢同一段 storage」的问题。但 `fully_shard` 是自底向上**替换**模块上的 Parameter 对象的：先切 embed，`embed.weight` 变成新的 DTensor，而 `lm_head.weight` 仍指着旧对象，Python 层的对象同一性被打破，两边各留一份。在 `torch.swap_tensor()` 可用之前，只能沿用和 FSDP1 相同的约束：共享的权重必须由**同一次** `fully_shard` 调用接管。这一点没有写进 §1.1 是合理的：这次重写并没有解决它，自然不该当作卖点。

**不算重写理由、也不必写进 §1.1 的三点**：全切比 DDP 多出约 50% 的通信量（即约为 DDP 的 1.5 倍，这是全切固有的开销，FSDP2 依然存在）；padding 最多 $F-1$ 个元素（Megatron、veScale 更在意这一点）；channels-last 和不连续参数在当时就不被支持。

### 1.2 FSDP2 用什么换

提案是**每个参数沿 dim-0 单独切分**（per-parameter sharding），训练时的参数表示就是 `DTensor(Shard(0))`。通信仍然按 `fully_shard` 分组打一次 AG/RS，但组内不再合并成一个逻辑参数。下文把「all-gather 出完整参数」称为 unshard，把「释放完整参数、只留分片」称为 reshard。

这套设计正好对应 RFC 列出的四条重写理由：

1. **灵活的 fp8 all-gather**：fp8 和其他精度可以进同一个通信组，AG 前后各做一次按参数的变换（per-param transform）。
2. **灵活的冻结参数**：冻结的和未冻结的参数可以进同一个通信组，且不额外占用显存。
3. **无需通信的 sharded state dict**：训练侧表示和 checkpoint 表示一致。
4. **编译器可以改通信分组**：分组本身就是「哪些参数在同一个 group」，`torch.compile` 之后可以改。

torchtitan 把用户可感知的变化归纳成两条：参数变成 `DTensor(Shard(0))`；显存管理不再依赖 `recordStream`，也不靠 CPU 同步压峰值。

代价 RFC 写得很直接：collectives 前后各多一次 copy（把各参数的 shard 拼进连续缓冲、再拆出来）。这部分开销最初靠自定义 copy kernel 和 fast path 压低。后来 `shard_placement_fn` 支持沿第 i 维切分（i > 0）时，AG 之后还要再 copy 一次，参数才能连续。

torchtitan 给出的数字：Llama-7B、8×H100 上，FSDP2 的 MFU 比 FSDP1 更高、峰值显存低 7%，loss 对齐（[torchtitan#165](https://github.com/pytorch/torchtitan/pull/165)）。在 7B 这个规模上，copy 带来的开销还抵不上「显存确定 + 路径更简单」带来的收益；到更大模型上，copy 的成本才会显现（参见 [veScale-FSDP](https://arxiv.org/abs/2602.22437) 中的数字）。

---

## 2. 用户 API（torchtitan + RFC）

新的 API 不向后兼容 FSDP1 的构造函数，但模型和优化器的 checkpoint 应当可以迁移。API 有意做得更小：

```python
@contract(state_cls=FSDPState)
def fully_shard(
    module: nn.Module,
    *,
    mesh: Optional[DeviceMesh] = None,
    reshard_after_forward: Union[bool, int] = True,
    mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
    offload_policy: OffloadPolicy = OffloadPolicy(),
) -> nn.Module:
    ...
```

`@contract` 检查 FQN（`named_parameters()` / `named_buffers()` / `named_modules()` 给出的名字）在调用前后不变，并在模块上挂载 state。这是它和 DDP、activation checkpoint、TorchRec 共用的一套可组合性约定。

### 2.1 参数对照

| FSDP1 | FSDP2 | 说明 |
|---|---|---|
| `module` | `module` | 不再是包装器对象 |
| `process_group` / `device_mesh` | `mesh` | 1D = FSDP；2D = HSDP（0 维复制、1 维分片）；`None` 表示用默认 process group（PG）建一个 1D 全局 mesh |
| `sharding_strategy` | `reshard_after_forward` | 见下表 |
| `cpu_offload` | `offload_policy` | RFC 里是 `offload_type="cpu"`；torchtitan 另提 `pin_memory`（当时可能尚未实现） |
| `mixed_precision` | `mp_policy` | 去掉 `buffer_dtype`，新增 `output_dtype` |
| `auto_wrap_policy` | **删** | 不再是 wrapper，不必把子模块赋回父模块 |
| `backward_prefetch` | **删** | 固定为 `BACKWARD_PRE`；`BACKWARD_POST` 在嵌套时会预取错对象（[pytorch#108190](https://github.com/pytorch/pytorch/issues/108190)） |
| `forward_prefetch` | **当时未实现** | torchtitan 写的是「还在讨论」 |
| `param_init_fn` | **删** | 由 meta 初始化流程替代 |
| `device_id` | **删** | 由 `mesh.device_type` 决定 |
| `sync_module_states` | **删** | — |
| `limit_all_gathers` | **删** | 不再用 CPU 同步压峰值 |
| `use_orig_params` | **删** | 没有 `FlatParameter` 了 |
| `no_sync` | `set_requires_gradient_sync` | HSDP 在梯度累加的最后一个 step 用 `set_requires_all_reduce` |
| `ignored_modules` / `ignored_states` | `ignored_params` | — |

`mp_policy`（RFC 定义）：

- `param_dtype`：unshard 之后的参数 dtype，同时也是 AG 的 dtype 和计算 dtype。
- `reduce_dtype`：RS 的 dtype；取 `None` 时继承 `param_dtype`。常见配置是用 `bf16` 计算、`fp32` 做归约。
- `output_dtype`：把 forward 的浮点输出再 cast 一次，便于不同 submodule 使用不同精度。
- `cast_forward_inputs`：默认 `True`，会把输入 cast 到 `param_dtype`。

### 2.2 `reshard_after_forward`

| 值 | 行为 | 对标 |
|---|---|---|
| `True` | forward 后释放完整参数，backward 时重新 all-gather | ZeRO-3 / `FULL_SHARD` |
| `False` | forward 后保留完整参数，backward 不再 all-gather | ZeRO-2 / `SHARD_GRAD_OP` |
| `int`（如 8） | forward 后重分片到更小的 world size（通常是节点内），backward 的 AG 范围随之变小 | ZeRO++ hpZ |

| FSDP1 | FSDP2 | DeepSpeed |
|---|---|---|
| 1 PG + `FULL_SHARD` | 1D mesh + `True` | ZeRO-3 |
| 1 PG + `SHARD_GRAD_OP` | 1D mesh + `False` | ZeRO-2 |
| 2D mesh + `HYBRID_SHARD` | 2D mesh + `True` | MiCS |
| 2D mesh + `_HYBRID_SHARD_ZERO2` | 2D mesh + `False` | — |
| — | 1D/2D + `int` | ZeRO++ hpZ |

和 Megatron 的 `Placements` 对照：FSDP2 用「mesh 维数 + 一个 bool/int」表达策略，Megatron-FSDP v2 则把 param / grad / optim 按轴分别声明。

### 2.3 对模块做了什么

每调用一次 `fully_shard(module)`，就构造**一个通信组**：`module.parameters()` 中尚未被内层 `fully_shard` 接管的参数，一起 AG、一起 RS。调用必须自底向上——先 TransformerBlock，再 root。如果只对根模块做 shard，就会退化成一次巨大的 AG，没有任何 overlap。

实现机制已经不再是包装器：

1. `@contract` 把 `FSDPState` 挂在模块上，用 `fully_shard.state(module)` 取回。
2. 动态换类：构造 `FSDPTransformer(FSDPModule, Transformer)` 并把 `module.__class__` 指过去。FQN 不变，父模块也不需要替换对子模块的引用。
3. `named_parameters()` 返回的值变成分片的 `DTensor`，优化器和 `clip_grad_norm_` 看到的就是它。

```python
cls = module.__class__
new_cls = type(f"FSDP{cls.__name__}", (FSDPModule, cls), {})
module.__class__ = new_cls
```

共享参数的处理和 FSDP1 一样：必须由**同一次** `fully_shard` 调用接管。自底向上替换参数会拆掉 Python 层的引用共享；在 `torch.swap_tensor()` 可用之前，这一点无法绕过。

### 2.4 训练循环要改的调用

| FSDP1 | FSDP2 |
|---|---|
| `model.state_dict()` 返回完整参数（往往要通信） | 返回**分片**的 DTensor，无需通信 |
| `optim.state_dict()` 留在本地 | **分片**，无需通信 |
| `summon_full_params()` | `DTensor.full_tensor()` |
| `FSDP.clip_grad_norm_()` | `nn.utils.clip_grad_norm_()` |
| `ShardedGradScaler` | `amp.GradScaler` |

FSDP1 有三种 state dict：full（要 AG）、sharded（要先 AG 再切成按参数的形式）、local（`ShardedTensor` 包着 `FlatParameter`，换并行拓扑后无法加载）。FSDP2 **只做 sharded**：训练表示和 checkpoint 一致，full 可以在事后从 sharded 表示组装。

### 2.5 Meta-device 初始化

FSDP1 必须在分片**之前**就把参数物化到 GPU（走 `reset_parameters` 或 `param_init_fn`），既不能漏初始化，也不能初始化两遍。

FSDP2 的流程是：先在 meta 设备上建图并完成 `fully_shard`（参数仍在 meta），再用 `to_empty("cuda")` 只分配分片存储，最后调用用户自己的 `init_weights()`。它依赖 DTensor 与 `_apply` 的 `swap_tensors`，在已经分片的表示上替换底层存储。

```python
with torch.device("meta"):
    model = Transformer()
for module in model.modules():
    if isinstance(module, TransformerBlock):
        fully_shard(module)
fully_shard(model)
model.to_empty(device="cuda")
model.init_weights()
```

---

## 3. 系统设计（RFC）

### 3.1 类怎么拆

优先保住 FQN，才能和别的分布式 API 组合。

| FSDP2 | 角色 | 对应 FSDP1 的 |
|---|---|---|
| `fully_shard` | 前端 API，作用在一个 module 上 | 构造函数 |
| `FSDPModule` | 无状态 mixin，用于动态构造子类、提供 `unshard` / `reshard` | 包装器本身 |
| `FSDPState` | 挂在 module 上的 FSDP 状态；**无论有没有托管参数都要承担一部分工作**（root hook、stream 同步） | `FullyShardedDataParallel` 的一部分 |
| `FSDPParamGroup` | 一个通信组，每个 State 最多对应一个（没有托管参数时为 0） | `FlatParamHandle` |
| `FSDPParam` | 组里的**一个**参数 | 大致对应 `FlatParameter` 里的一段 |

初始化流程是：校验参数 → 图遍历找出托管的模块（遇到已经 `fully_shard` 的、或 DDP `replicate` 的就停下）→ 必要时把 meta 设备上的参数物化成真实张量 → 搬到 `mesh` 指定的设备 → 把参数切成 `DTensor(Shard(0))`。如果原参数本身已经是 DTensor，就再叠一个 FSDP 的 `Shard(0)` placement。

### 3.2 Runtime 在干什么

Runtime 只做两件事：参数被用到之前，先对分片做 all-gather 得到完整参数，用完立即释放；backward 算出梯度后，再把梯度 reduce-scatter 回分片。

- forward 中参数的「存活」区间，就是 `nn.Module.forward()` 的执行期。
- backward 中参数的「存活」区间，从模块输出的梯度算完开始，到模块输入和参数的梯度都算完为止。

在 `forward()` 之外使用参数（例如调用 `generate()`，或父模块直接访问子模块的 `weight`）会打破这个定义，RFC 后文有专门讨论。

每个 `FSDPParamGroup` 提供两个基本操作：**Unshard**（分配缓冲并做 all-gather，得到完整参数）和 **Reshard**（释放 all-gather 得到的完整参数）。

调度顺序如下（嵌套 unit 时这些区间会相互嵌套；每个区间内 pre-backward hook 只应触发一次）：

```
Root pre-forward          惰性初始化、stream 同步、把输入搬到 GPU
  State pre-forward       按需 cast 输入
  Group pre-forward       Unshard
  —— module.forward() ——
  Group post-forward      Reshard
  State post-forward      按需 cast 输出
Root post-forward
Root pre-backward         往引擎上注册 callback
  Group pre-backward      Unshard；必要时预取
  Group post-backward     Reshard + RS（挂在自定义 autograd.Function 上，前向与反向都是恒等映射）
Root post-backward        finalize、stream/event 同步、清理数据结构
```

### 3.3 一个参数身上有几份 tensor

`FSDPParam` 把「逻辑参数」和「通信缓冲」区分开，才能在 AG 前后插入变换（fp8 cast 就插在这里）：

| 名字 | 是什么 |
|---|---|
| Original | 交给 `fully_shard` 时模块上的参数 |
| Sharded | `DTensor(Shard(0))`，常驻 GPU（CPU offload 除外）；**优化器 step 作用在它上面** |
| All-gather input | 送给 AG 的 `torch.Tensor`；默认与 sharded 同数据 |
| All-gather output | AG 的结果；默认与 unsharded 同数据 |
| Unsharded | 给 forward/backward 用的完整参数，也是 autograd 的 leaf |

```
AG input  = pre-AG-transform(sharded)     # 例如 fp32 → fp8
unsharded = post-AG-transform(AG output)
```

`reshard_after_forward` 取 `int` 时，还会多一份临时数据，用于 forward 之后重分片到较小的 world size。于是每个参数有三个状态：`SHARDED` / `SHARDED_POST_FORWARD` / `UNSHARDED`，其中 `SHARDED` 与 `SHARDED_POST_FORWARD` 之间不允许直接互转。

forward 结束后要释放完整参数、backward 时再恢复，用的是 `untyped_storage().resize_(0)` 和 `resize_(orig_size)`。autograd 在 forward 时已经抓住了这个 tensor（或它的 view），FSDP 在 autograd 不知情的情况下把 storage 收掉，并保证在 pre-backward 之前恢复回来。RFC 自己称这是 hack；换成 saved tensor hooks 并不好处理，尤其当 unsharded 参数是 `DTensor` 子类时。

### 3.4 Collectives：为什么选 copy-in / copy-out

改成按参数分片之后，一次 all-gather 必须把许多不连续的 shard 合并到同一次通信里。有两条路：

1. **copy-in / copy-out**（最终选中）：先把数据拷进连续缓冲，通信，再拷回各参数。
2. NCCL group coalescing：把多个小通信合并成一次。

内部 benchmark 显示第一种的有效带宽更高，而且除了 copy 之外和 FSDP1 的集合通信完全一致，因此更值得信任；coalescing 作为备选方案保留。

All-gather 的流程：

1. 分配一块连续的 AG output。
2. 让 AG input 成为这块 buffer 的 view。
3. 把每个 `sharded_param` 拷到本 rank 对应的 offset，形成**交错布局**：`(p1_s1, p2_s1, p3_s1, p1_s2, p2_s2, p3_s2)`。
4. 执行 all-gather。
5. 再 copy-out，把每个参数的 shard 拼回完整的连续权重（当时用 view 加循环 `torch.cat` 实现）。

走 copy 路径**不需要**为 unsharded 参数补齐（pad），NCCL coalescing 才需要。这就是「FSDP2 copy 更多」的确切含义：通信本身仍然是一次大 AG，多出来的开销在进出缓冲区时的搬运。

reduce-scatter 的过程相反：把各 `unsharded.grad` 拷进交错的 RS input，执行 RS，再 view 回 `sharded_param.grad` 累加。这里的 copy-in 用 `_foreach_copy_` 而不是 `cat`：一是它能顺带处理 `bf16`→`fp32` 的 dtype 转换；二是 autograd 给出的梯度没有 padding，若强行 pad，参与拼接的 tensor 数量最坏会翻倍。

在 Llama 上，AG 用 for 循环加 `cat` 的带宽反而比 `_foreach_copy_` 更好。

fp8 AG：通信组里只要有 fp8 权重，就先 view 成 1 字节 dtype，再做 all-gather，结束后恢复原 dtype。与 float8-experimental / Transformer Engine（TE）的接口见 [pytorch#114733](https://github.com/pytorch/pytorch/issues/114733)。

### 3.5 Stream 和为什么不用 `recordStream`

FSDP2 用了四条 stream：

| Stream | 用途 |
|---|---|
| AG copy-in | 让 copy-in 与 forward 计算、RS 重叠 |
| AG | 让 AG 与 forward/backward 计算重叠 |
| RS | 让 RS 与 backward 计算重叠，也可顺带排队除法一类的小算子 |
| All-reduce（HSDP） | 与 AG/RS/backward 重叠 |

一块内存如果被多个 stream 使用，就必须做同步。`recordStream` 把同步推给 CUDA caching allocator：CPU 侧 `free` 掉了，GPU 侧却仍在使用，allocator 于是不敢回收，显存峰值会一直上浮到「GPU 侧用完才真正释放」的水平。FairScale、PyTorch FSDP1、DeepSpeed ZeRO 都采用这条路径。FSDP2 改为**用 event 手动同步**，显存峰值可以确定，也不会卡住 CPU（FSDP1 的 `limit_all_gathers` 正是在卡 CPU）。

关键分配的落点：

- AG output 分配在 **AG stream** 上，但 copy-out 在 **default stream** 上执行，因此 unsharded 参数在 default stream 上创建，autograd 反向时就不会自己插入 `recordStream` 调用。
- RS input/output 分配在 **RS stream** 上，因此分片的梯度也落在 RS stream 上。
- RS input **不能**分配在 default stream 上，否则 default stream 上后续的 kernel 可能复用这块仍在 RS 中使用的内存。
- AG stream 与 RS stream **不共享 tensor**，彼此之间无需同步。

AG 的 event 安排：copy-in 结束后，让 AG stream 等它；AG 结束后，让 default stream 等它；copy-out 结束后，让 AG stream 和 copy-in stream 等它。
RS 的 event 安排：copy-in 结束后，让 default stream 等它，之后才能释放 autograd 算出的完整梯度。

Megatron-FSDP v2 的设计文档在 §7.3 里说「FSDP2 的 copy-in 走单独 stream、和 backward 不在同一 stream，因此融合被关掉」，依据就是这里（[`mfsdp_v2_design.md`](./mfsdp_v2_design.md)）。

### 3.6 Prefetch

RFC 里画了 explicit 和 implicit 两套图（issue 里只有图，文字说明很少）。backward 的 prefetch 固定为 `BACKWARD_PRE`：在计算本层 backward **之前**，就把下一层参数 all-gather 出来。`forward_prefetch` 当时还没有实现，torchtitan 文档里仍标为 not yet implemented。

和 Megatron-FSDP v2 设计文档 §7 对照（[`mfsdp_v2_design.md`](./mfsdp_v2_design.md)，符号沿用其 §7.1：`DO` 是释放 AG 输出 buffer，`AO` 是分配 AG 输出 buffer）：FSDP2 **有** backward prefetch；它不需要做的是「用扁平 AG 输出 buffer 的 `DO_i` 挡住下一层 `AO_{i+1}`」这一类调度，因为每个参数有自己独立的 unsharded 存储，不存在整组 buffer 的释放依赖。

---

## 4. RFC 里几个当时未决的问题

**Auto wrap（自动包装）**：它并不是「自动判断该对哪些层做 shard」，只是按 policy 做后序遍历并调用 `fully_shard`。开源用户用得多，Meta 内部用得少。RFC 倾向于把它做成 `fully_shard` 之上的 `post_order_apply`，而不是重新加回构造函数。

**`buffer_dtype`**：FSDP1 对 buffer 没有高低精度两份拷贝，保存 checkpoint 时原地 cast 回高精度，精度会丢。FSDP2 先不实现 `buffer_dtype`；真要做的话，应当对齐参数的语义（保留两份拷贝）。

**要不要在旧 `FullyShardedDataParallel` 上加 `use_per_param=True`**：RFC 倾向于不做，需要完整能力（例如 `reshard_after_forward=int`）就直接用 `fully_shard`。

**共享参数与 `swap_tensor`**：见 §2.3。

---

## 5. 和 Megatron-FSDP v2

| PyTorch FSDP2 | Megatron-FSDP v2 |
|---|---|
| `fully_shard` + 动态换类 / `FSDPState` | 同样调用 `fully_shard`，用 `FsdpModule` mixin 加 `FsdpContext` |
| 一次调用构造一个通信组，嵌套调用时排除内层已接管的参数 | 所有权规则相同（[`mfsdp_v2_design.md`](./mfsdp_v2_design.md) §2.2） |
| `reshard_after_forward` | `Placements` 按轴、按 param/grad/optim 分别声明 |
| 参数即 `DTensor(Shard(0))`，通信靠 copy 拼连续缓冲 | 优化器和 checkpoint 看 DTensor；**计算与存储走扁平 `DBuffer`**，从根本上省掉这次 copy |
| 不用 `recordStream`，改用 event 同步 | 同样要求 |
| backward prefetch 固定为 `BACKWARD_PRE`；当时没有 forward prefetch | 单独的 prefetch / double-buffer 子设计 |
| copy-in 使用单独的 stream | Megatron 认为这使 copy 无法与 backward 融合 |
| HSDP = 2D mesh | HSDP/HFSDP 用 placements 组合 |

读完这两份材料，PyTorch 侧可以归结为几个问题：「为什么去掉 `FlatParameter`、用户需要改哪些 API、unshard/reshard 挂在哪些 hook 上、copy 的开销从哪里来、显存为什么可以确定」。Muon / BlockAtomic / `DBuffer.redistribute` 是 Megatron 和 veScale 在这之后补上的内容，不在 RFC 的范围内。
