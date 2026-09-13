# PyTorch FSDP2：用户 API 与系统设计

> 两份原文：
> - 用户向：[pytorch/torchtitan `docs/fsdp.md`](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md)
> - 设计 RFC：[pytorch/pytorch#114299](https://github.com/pytorch/pytorch/issues/114299) *\[RFC\] Per-Parameter-Sharding FSDP*（2023-11，`@awgu`）
>
> RFC 是 FSDP2 的设计文档，FSDP1 的 `FlatParameter` 只写在 Motivation。torchtitan 那篇是同一套东西的 API 缩写，系统细节指回 RFC。
>
> 这里的 FSDP1 / FSDP2 **都是 PyTorch 官方两代**，不是 Megatron-FSDP v1/v2。
>
> 和本目录其它笔记：
> - 演进总览：[`fsdp_evolution.md`](./fsdp_evolution.md)
> - FSDP1 论文：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)
> - FSDP1 为何必须 CPU sync：[`torch_fsdp1_cca.md`](./torch_fsdp1_cca.md)
> - FSDP1 的 `fully_shard` 还是扁参数：[`torch_fsdp1_first_principles.md`](./torch_fsdp1_first_principles.md)
> - Megatron 怎么吸收：[`mfsdp_v2_design.md`](./mfsdp_v2_design.md)

---

## 1. 为什么重写

FSDP1（`FullyShardedDataParallel`）已经能分桶、能 overlap。通信本身不是它的主因。RFC 和 torchtitan 都把根因钉在 **`FlatParameter`**：一个 FSDP unit 里的参数先 flatten、再 concat，整段当作一个通信 bucket、也当作模块上「那一个」参数。

通信因此很干净（一块连续内存，一次 AG / 一次 RS，几乎不用 copy）。但「桶里的一段」不再是独立 tensor，后面所有要对**单个参数**做事的路径都别扭。

### 1.1 FSDP1 的不足

RFC / torchtitan 列的是重写理由，不是 FSDP1 的全部问题。根因判断对：通信已经够干净，卡在 `FlatParameter` 把参数表示绑死。下面按「说得对 / 说得过重或写混了 / 没写进重写清单」分开。依据见 FSDP1 [论文](./torch_fsdp1_paper.md)、[第一性原理帖](./torch_fsdp1_first_principles.md)、[allocator 讨论帖](./torch_fsdp1_cca.md)。

**对单个参数无法区别对待（可组合性）。**  
冻一部分、cast 一部分、fp8 和 bf16 混在同一层，逻辑上都是「对这个 `nn.Parameter` 做一件事」。进了 `FlatParameter` 之后，它们只是一段 offset。Andrew 2023-01 已经把微调写成同一件事：`use_orig_params=False` 时，同一块里的原参数必须共享同一个 `requires_grad`；`True` 时各原参数可以分别设置 `requires_grad`，但存储仍是一整块——**其中任何一个需要梯度，整块 `FlatParameter` 都会分配完整梯度**。冻住的那些参数对应的梯度槽位还在，值是 0，显存照占。所以 RFC 说「冻的和没冻的进同一通信组多占显存」是对的：不是完全不能混，是混了也省不了梯度存储。拆成每模块两块 handle（要梯度的一块、不要的一块）能省，通信最多翻倍，FSDP1 没当成默认。

fp8 和其它精度进同一 AG：dtype、对齐、通信体积绑在整桶上。FSDP1 混合精度是按**整块** FlatParameter 做 cast，不能在同一桶里按参数选精度。这一点 RFC 说得准确。

**Checkpoint 又慢又复杂。**  
训练表示是扁平 shard，DCP 要的是每个参数一个 sharded `DTensor`。三种 state dict：full 要 AG；sharded 要先 AG 再切回 per-param；local 无通信但换拓扑不能 load。训练表示和常用 ckpt 不一致。这一点成立。

参数的 **FQN**（fully-qualified name，模块树上的完整路径，例如 `layer1.attn.q_proj.weight`）被包装器加上 `_fsdp_wrapped_module.` 这类前缀，是包装器改了模块树导致的，不是扁参数本身改的。FSDP1 已经有 hook 版 `fully_shard` + `use_orig_params`，FQN 可以保持原样。不要把「包装器改了名字」和「扁平 shard 对不上 per-param ckpt」写成一件事。

**和其他并行方式组合困难。**  
是的：扁平 shard 的边界是 concat 之后第几个 element，不是某个参数的第几行。和张量并行的 `DTensor` 叠在一起、或改 device mesh，都要对着这段 offset 反推。论文已经能用 `parallelize_module` 做 2D，是难，不是做不到。RFC 把「保持 FQN、和 DDP / activation checkpoint 组合」写成一等约束，针对的是包装器改模块树；扁参数切断原 tensor 的 shape 是另一条，优化器那节更清楚（见下）。

**编译器难以改通信分组。**  
`torch.compile` 若要改 AG/RS 分组，面对的是一整块 `FlatParameter`，不是一张「参数 → 通信组」表。Andrew 当年也说编译器可以用来**搜索 FlatParameter 的切法**，那是在「已经拍扁的块」这个集合里搜，不是把参数拆开再重新编组。RFC 要的是后者。方向对，FSDP1 并非没想过编译器。

**显存不确定，要用 CPU 去压。**  
`record_stream` 让 `del` 和 `blockFree` 不是同一时刻，峰值不稳定。`limit_all_gathers` 用 CPU 同步保证第 i 层回收完再 AG 第 i+2 层。Jane 写得很清楚：这是**限制成同时最多 2 层**，forward 的 overlap 还在（刚好超前一层），并不是 overlap 完全没有。代价是 CPU 被卡住、层间空约 200µs；backward 里 autograd 自己 malloc，这个限制管不住，尖刺还在。Fairscale / DeepSpeed ZeRO 也走 `record_stream`。Natalia：这个 API 适合「旁路 stream 交出 tensor 给用户」；FSDP 控制整条路径，不必靠它。

**初始化别扭。**  
RFC 写「必须先物化再切」，说得过太绝对。FSDP1 论文已经有 deferred init（在 fake device 上记录初始化操作，再按 unit replay 到 GPU）。剩下的才是：跨 unit 的 init 依赖会断；常见路径仍是先在 GPU/CPU 上建完整模型再切；**在 meta 上先切、只分配分片存储**这条 FSDP2 才走顺（`to_empty` + 用户 `init_weights`）。「漏 init / init 两遍」是这条 meta 流程要防的，不是 FSDP1 完全没有延迟初始化。

**API 和实现过于庞杂。**  
开关多，因为包装器、扁平参数、原参数三套表示要互相转换。`use_orig_params=True` 只是在扁参数上再露出原来的 param view，复杂度还在——Andrew 自己也这么写。非测试代码约 14k 行收到约 3k 行，是 RFC 给的数字。但 2023 年初 FSDP1 已经把 `FlatParamHandle` 和 hook 版 `fully_shard` 拆出来了，体积在缩小；FSDP2 去掉的是扁参数本身，不是从「只有包装器」一步跳到 mixin。

这些不足的共同点仍然成立：**通信表示（一块 flat buffer）绑架了参数表示。**

**FSDP2 RFC 没写、但 FSDP1 自己写进局限的：**

- **优化器数学不等价**（论文 §7.2.1）。原因在切法，不在「用了 FSDP」本身。

  `FlatParameter` 先把 unit 里所有参数 flatten、concat，再按 **1D 元素个数**均分成 $F$ 段。切在哪只看「第几个 element」，不看「这是哪个 `nn.Parameter`、它原来是几乘几」。一块里三个长度 10 的参数、切到 4 卡，pad 成 32，每卡 8 个元素：0 号卡拿到第一个参数的前 8 个；1 号卡拿到它剩下 2 个，再拼上第二个参数的前 6 个。优化器 `step` 看见的就是这段 1D shard。

  逐元素的更新（Adam 的一阶 / 二阶动量）仍然和单卡一致：每个 element 独立。会坏的是**必须看见「某一个原参数的全部、并且还是原来的 shape」**的计算：
  - 这个参数的范数（LAMB 的 trust ratio、按参数做的 clip）——各卡手里都不是完整的那一个 tensor，有的卡还和别的参数拼在一起，本地 `norm` 没有定义。
  - 近似二阶（Shampoo 等）——要按矩阵的行 / 列估预条件，1D 切片里已经没有行、列。
  - 全体参数上的全局量（全局 grad norm）——要额外通信才能拼回来。

  论文说要修就得不均分、padding 或加通信。Andrew 把希望寄在 NCCL 的 all-gatherv + **保 shape 的切法**。FSDP2 每个参数单独 `DTensor(Shard(0))`：不再把两个参数熔进同一段 1D，切的是第 0 维，Adam 和「按行」的结构都比 flatten 干净；但一个参数仍可能被切开，按整个 tensor 做的范数 / 预条件仍然要跨 rank 归约，不是论文说的「和本地训练数学等价」。Muon / BlockAtomic 是这条线的后续，不是 RFC 四条里的。
- **共享参数**（论文 §7.2.2）。这里的「共享」是同一个 `nn.Parameter` 对象被两个模块引用（典型：`embed.weight is lm_head.weight`）。

  `FlatParameter` **拥有** unit 里所有原参数的 storage；原参数只是这块 1D 上的 view。一块权重因此只能进**一块** FlatParameter。进两块等于两份 owner：unit0 算完 embed 就 reshard，peer shard 丢掉，W 的 storage 缩回本卡那一截（或空掉）；后面 unit1 算 lm_head 还要完整的 W，autograd / view 对不上，报的是 **missing storage** 或 **size mismatch**。

  论文的办法：把 W 放进所有使用点的 **最低公共祖先（LCA）** 那个 unit。embed 和 lm_head 的 LCA 往往是 root，于是 W 从第一次用到最后一次用都保持 unshard——几乎整段 forward + backward。峰值不再是「一次只物化一个小 unit」，这块 FlatParameter 会活很久。作者当时还在找更好的管法。

  FSDP2 每个参数单独是 `DTensor`，不再有「两块 FlatParameter 抢同一段 storage」。但 `fully_shard` 自底向上**换掉** `module` 上的 Parameter 对象：先切 embed，`embed.weight` 变成新的 DTensor，`lm_head.weight` 还指着旧对象，Python 身份共享断了，两边各一份。当时要等 `torch.swap_tensor()` 原地换，别的引用才能跟着走。没这个之前，约束和 FSDP1 一样：共享的那块必须进**同一个** `fully_shard`。没写进 1.1 合理：重写没把这题做掉，不能当卖点。

**不是重写理由、不必塞进 1.1 的：** 全切比 DDP 多 1.5× 通信量（算法税，FSDP2 还在）；padding 最多 $F-1$ 个 element（Megatron / veScale 更在意）；channels-last / 不连续参数当时就不支持。

### 1.2 FSDP2 用什么换

提案：**每个参数沿 dim-0 单独切**（per-parameter sharding），训练时就是 `DTensor(Shard(0))`。通信仍按 `fully_shard` 分组打一次 AG/RS，但组内不再熔成一个逻辑参数。

直接对上 1.1 的四件事：

1. **灵活的 fp8 all-gather**：fp8 和其它精度可以进同一桶，AG 前后用 per-param transform
2. **灵活的冻结参数**：冻的和没冻的进同一通信组，不额外占显存
3. **无通信的 sharded state dict**：训练表示和 checkpoint 一致
4. **编译器可以改通信分组**：分组是「哪些参数在一个 group」，`torch.compile` 以后可以改

torchtitan 把用户能直接感到的收成两条：参数变成 `DTensor(Shard(0))`；显存不用 `recordStream`、也不靠 CPU sync。

代价 RFC 写得很直：collectives 前后多一次 copy（把各 param 的 shard 拼进/拆出连续缓冲）。用自定义 copy kernel / fast-path 压。后来 `shard_placement_fn` 支持切 dim-i（i>0）时，AG 后还要再 copy 一次才能让参数连续。

torchtitan 数字：Llama-7B、8×H100，FSDP2 比 FSDP1 MFU 更高、峰值显存低 7%，loss 对齐（[torchtitan#165](https://github.com/pytorch/torchtitan/pull/165)）。7B 上 copy 税盖不过「确定显存 + 路径更简单」；更大模型上 copy 才会露出来（veScale 的数字）。

---

## 2. 用户 API（torchtitan + RFC）

不向后兼容 FSDP1 构造函数；模型/优化器 checkpoint 应能迁。API 故意收小：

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

`@contract` 检查 FQN（`named_parameters` / buffers / modules）不变，并在模块上挂 state。这是和 DDP、activation checkpoint、TorchRec 一套的可组合性约定。

### 2.1 参数对照

| FSDP1 | FSDP2 | 说明 |
|---|---|---|
| `module` | `module` | 不再是包装器 |
| `process_group` / `device_mesh` | `mesh` | 1D = FSDP；2D = HSDP（0 维复制，1 维分片）；`None` 用默认 PG 建 1D 全局 mesh |
| `sharding_strategy` | `reshard_after_forward` | 见下表 |
| `cpu_offload` | `offload_policy` | RFC 里 `offload_type="cpu"`；torchtitan 另提 `pin_memory`（当时可能未落地） |
| `mixed_precision` | `mp_policy` | 去掉 `buffer_dtype`；新增 `output_dtype` |
| `auto_wrap_policy` | **删** | 不再是 wrapper，不必把 child 赋回 parent |
| `backward_prefetch` | **删** | 写死 `BACKWARD_PRE`；`BACKWARD_POST` 嵌套时会 prefetch 错（[pytorch#108190](https://github.com/pytorch/pytorch/issues/108190)） |
| `forward_prefetch` | **当时未实现** | torchtitan 写「还在讨论」 |
| `param_init_fn` | **删** | 被 meta 初始化流替代 |
| `device_id` | **删** | 跟 `mesh.device_type` |
| `sync_module_states` | **删** | |
| `limit_all_gathers` | **删** | 不用 CPU sync 压峰值 |
| `use_orig_params` | **删** | 没有 FlatParameter |
| `no_sync` | `set_requires_gradient_sync` | HSDP 累加最后一步用 `set_requires_all_reduce` |
| `ignored_modules` / `ignored_states` | `ignored_params` | |

`mp_policy`（RFC）：

- `param_dtype`：unshard 后参数 dtype = AG dtype = 计算 dtype
- `reduce_dtype`：RS dtype；`None` 继承 `param_dtype`。常见 `bf16` 算、`fp32` reduce
- `output_dtype`：forward 浮点输出再 cast，给不同 submodule 不同精度用
- `cast_forward_inputs`：默认 True，把输入 cast 到 `param_dtype`

### 2.2 `reshard_after_forward`

| 值 | 行为 | 对标 |
|---|---|---|
| `True` | forward 后丢掉 unshard，backward 再 AG | ZeRO-3 / `FULL_SHARD` |
| `False` | forward 后留下完整参数，backward 不再 AG | ZeRO-2 / `SHARD_GRAD_OP` |
| `int`（如 8） | forward 后只切到更小 world size（常是节点内），backward AG 范围变小 | ZeRO++ hpZ |

| FSDP1 | FSDP2 | DeepSpeed |
|---|---|---|
| 1 PG + `FULL_SHARD` | 1D mesh + `True` | ZeRO-3 |
| 1 PG + `SHARD_GRAD_OP` | 1D mesh + `False` | ZeRO-2 |
| 2D mesh + `HYBRID_SHARD` | 2D mesh + `True` | MiCS |
| 2D mesh + `_HYBRID_SHARD_ZERO2` | 2D mesh + `False` | — |
| — | 1D/2D + `int` | ZeRO++ hpZ |

和 Megatron `Placements`：FSDP2 用「mesh 维数 + 一个 bool/int」；MFSDP v2 把 param / grad / optim 按轴拆开声明。

### 2.3 对模块做了什么

一次 `fully_shard(module)` = **一个通信组**：`module.parameters()` 里还没被内层领走的参数，一起 AG、一起 RS。必须 bottom-up：先 TransformerBlock，再 root。只 shard 根模块 = 一次巨大 AG，没有 overlap。

机制不是包装：

1. `@contract` 挂 `FSDPState`，`fully_shard.state(module)` 取。
2. 动态换类：`FSDPTransformer(FSDPModule, Transformer)`，`module.__class__ = ...`。FQN 不变，parent 不用换 child。
3. `named_parameters()` 的值变成 sharded `DTensor`。优化器和 `clip_grad_norm_` 看到的就是它。

```python
cls = module.__class__
new_cls = type(f"FSDP{cls.__name__}", (FSDPModule, cls), {})
module.__class__ = new_cls
```

共享参数：和 FSDP1 一样，必须进**同一个** `fully_shard` 实例。bottom-up 换参数会拆掉 Python 引用共享；当时等 `torch.swap_tensor()`。

### 2.4 训练循环要改的调用

| FSDP1 | FSDP2 |
|---|---|
| `model.state_dict()` → 完整（往往要通信） | **分片** DTensor，无通信 |
| `optim.state_dict()` → 本地 | **分片**，无通信 |
| `summon_full_params()` | `DTensor.full_tensor()` |
| `FSDP.clip_grad_norm_()` | `nn.utils.clip_grad_norm_()` |
| `ShardedGradScaler` | `amp.GradScaler` |

FSDP1 三种 state dict：full（要 AG）、sharded（要先 AG 再切成 per-param）、local（`ShardedTensor` 包着 `FlatParameter`，换拓扑不能 load）。FSDP2 **只做 sharded**：训练表示和 ckpt 一致，full 可以事后从 sharded 拼。

### 2.5 Meta-device 初始化

FSDP1 必须在 shard **之前**物化到 GPU（`reset_parameters` 或 `param_init_fn`），既不能漏 init，也不能 init 两遍。

FSDP2：先 meta 建图、先 `fully_shard`（参数仍在 meta），再 `to_empty("cuda")` 只分配分片存储，最后用户 `init_weights()`。靠 DTensor + `_apply` 的 `swap_tensors`，在已经 sharded 的表示上换底层存储。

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

优先保 FQN，才能和别的分布式 API 组合。

| FSDP2 | 角色 | 对 FSDP1 |
|---|---|---|
| `fully_shard` | 前端，打在一个 module 上 | 构造函数 |
| `FSDPModule` | 无状态 mixin，用来动态造子类、加 `unshard`/`reshard` | 包装器本身 |
| `FSDPState` | 挂在 module 上的 FSDP 状态；**不管有没有托管参数都会做事**（root hook、stream sync） | `FullyShardedDataParallel` 的一部分 |
| `FSDPParamGroup` | 一个通信组，每个 State 最多一个（没托管参数则为 0） | `FlatParamHandle` |
| `FSDPParam` | 组里的**一个**参数 | 大致对应 `FlatParameter` 里的一段 |

初始化：校验参数 → 图遍历找托管模块（碰到已 `fully_shard` 或 DDP `replicate` 就停）→ 必要时物化 meta → 搬到 `mesh` 设备 → 把参数切成 `DTensor(Shard(0))`。原参数若已经是 DTensor，就再叠一维 FSDP 的 `Shard(0)`。

### 3.2 Runtime 在干什么

两件事：用到之前 AG、用完丢掉；backward 算出 grad 后 RS。

- Forward 的「活着」区间 = `nn.Module.forward()`
- Backward 的「活着」区间 = 输出 grad 算完 → 输入 grad 和 param grad 都算完

`forward()` 外用参数（`generate()`、parent 直接摸 child.weight）会打破这个定义，RFC 后文另说。

每个 `FSDPParamGroup` 两个基元：**Unshard**（分配 + AG）、**Reshard**（释放 AG 出来的完整参数）。

调度（嵌套 unit 时这些区间会套在一起；pre-backward hook 每个区间只能跑一次）：

```
Root pre-forward          惰性初始化、stream sync、输入上 GPU
  State pre-forward       按需 cast 输入
  Group pre-forward       Unshard
  —— module.forward() ——
  Group post-forward      Reshard
  State post-forward      按需 cast 输出
Root post-forward
Root pre-backward         往引擎上挂 callback
  Group pre-backward      Unshard；需要则 prefetch
  Group post-backward     Reshard + RS（挂在自定义 autograd.Function 上，正反向都是 identity）
Root post-backward        finalize、stream/event、清数据结构
```

### 3.3 一个参数身上有几份 tensor

`FSDPParam` 把「逻辑参数」和「通信缓冲」拆开，才能在 AG 前后做变换（fp8 cast 就插在这里）：

| 名字 | 是什么 |
|---|---|
| Original | 交给 `fully_shard` 时模块上的参数 |
| Sharded | `DTensor(Shard(0))`，常驻 GPU（除非 CPU offload）；**优化器 step 走它** |
| All-gather input | 送给 AG 的 `torch.Tensor`；默认和 sharded 同数据 |
| All-gather output | AG 结果；默认和 unsharded 同数据 |
| Unsharded | 给 forward/backward 用的完整参数，autograd 的 leaf |

```
AG input  = pre-AG-transform(sharded)     # 例如 fp32 → fp8
unsharded = post-AG-transform(AG output)
```

`reshard_after_forward` 为 `int` 时还有一份「forward 后切到较小 world size」的临时数据。于是每个参数三个状态：`SHARDED` / `SHARDED_POST_FORWARD` / `UNSHARDED`。不允许 `SHARDED` ↔ `SHARDED_POST_FORWARD` 直接跳。

Forward 后要丢掉 unshard、backward 再变回来：用 `untyped_storage().resize_(0)` / `resize_(orig_size)`。autograd 在 forward 里已经抓住了这个 tensor（或它的 view）；FSDP 背着 autograd 把 storage 收掉，保证 pre-backward 之前加回来。RFC 称这是 hack；换成 saved tensor hooks 不好办，尤其 unshard 是 `DTensor` subclass 时。

### 3.4 Collectives：为什么选 copy-in / copy-out

per-parameter 之后，一次 AG 要把许多不连续的 shard 凑成一次通信。两条路：

1. **copy-in / copy-out**（选中）：先拷进连续缓冲，通信，再拷回各 param
2. NCCL group coalescing：多个小通信合成一次

内部 benchmark：1 的有效带宽更高，而且除了 copy 以外和 FSDP1 的集体通信一样，更敢信。coalescing 当备选。

All-gather：

1. 分配一块连续 AG output
2. AG input 是这块的 view
3. 把每个 `sharded_param` copy 到本 rank 对应 offset → **交错布局**  
   `(p1_s1, p2_s1, p3_s1, p1_s2, p2_s2, p3_s2)`
4. All-gather
5. 再 copy-out 拼成每个参数连续的完整权重（当时是 view + 循环 `torch.cat`）

copy 路径 **不必给 unshard 参数 pad**；NCCL coalescing 要 pad。这就是「FSDP2 copy 更多」的精确含义：通信本身仍是一次大 AG，贵的是进出缓冲的搬运。

Reduce-scatter 反向：把各 `unsharded.grad` copy 进交错 RS input（`_foreach_copy_`，方便 bf16→fp32），RS，再 view 回 `sharded_param.grad` 累加。不用 `cat` 是因为 autograd 给的 grad 没有 padding，pad 的话 tensor 数最坏翻倍。

Llama 上 AG 的 for-loop + `cat` 带宽反而比 `_foreach_copy_` 好。

fp8 AG：组里只要有 fp8 权重，就先按 1-byte dtype view 再 AG，完了恢复原 dtype。和 float8-experimental / TE 的接口见 [pytorch#114733](https://github.com/pytorch/pytorch/issues/114733)。

### 3.5 Stream 和为什么不用 `recordStream`

四条 stream：

| Stream | 用来 |
|---|---|
| AG copy-in | copy-in 和 forward 计算、RS overlap |
| AG | AG 和前/反向计算 overlap |
| RS | RS 和反向计算 overlap；顺带排队除法之类 |
| All-reduce（HSDP） | 和 AG/RS/反向 overlap |

跨 stream 用同一块内存必须同步。`recordStream` 把同步推给 CUDA caching allocator：CPU 上 `free` 了，GPU 上还有人用，allocator 不敢回收，峰值飘到「GPU 用完才真释放」。Fairscale / PyTorch FSDP1 / DeepSpeed ZeRO 都走这条。FSDP2 改成 **event 手动同步**，峰值确定，也不卡 CPU（FSDP1 的 `limit_all_gathers` 就是卡 CPU）。

关键分配落点：

- AG output 分配在 **AG stream**，但 copy-out 在 **default stream** → unshard 参数生在 default stream → autograd 反向时不会自己插 `recordStream`
- RS input/output 分配在 **RS stream** → sharded grad 也在 RS stream
- RS input **不能**分在 default：否则 default 上的后续 kernel 可能复用这块还在 RS 里的内存
- AG stream 和 RS stream **不共享 tensor**，彼此不用同步

AG 的 event：copy-in 完 → AG stream wait；AG 完 → default wait；copy-out 完 → AG / copy-in stream wait。  
RS 的 event：copy-in 完 → default wait，才能释放 autograd 算出的完整 grad。

这就是 Megatron runtime 文档说「FSDP2 copy-in 走单独 stream、和 backward 不同 stream 所以融不上」的出处。

### 3.6 Prefetch

RFC 画了 explicit / implicit 两套图（issue 里是图，文字很少）。backward 写死 PRE（在算本层 backward **之前**就把下一层参数 AG 出来）。`forward_prefetch` 当时还没做，torchtitan 仍标 not yet implemented。

和 Megatron 第 7 节对照：FSDP2 **有** backward prefetch；它不必做的是「扁平 AG 输出 buffer 的 `DO_i` 挡住下一层 `AO_{i+1}`」那一套，因为每个 param 自己的 unshard 存储，没有整桶 buffer 的释放依赖。

---

## 4. RFC 里几个当时未决的问题

**Auto wrap。** 不是「自动找出该 shard 哪些层」，只是按 policy 后序遍历调用 `fully_shard`。开源用户用得多，Meta 内部用得少。RFC 倾向做成 `fully_shard` 之上的 `post_order_apply`，而不是再塞回构造函数。

**`buffer_dtype`。** FSDP1 对 buffer 没有高低精度两份，存 ckpt 时原地 cast 回高精度，精度丢掉。FSDP2 先不做；真要做应对齐参数语义（两份拷贝）。

**要不要在旧 `FullyShardedDataParallel` 上加 `use_per_param=True`。** RFC 倾向不做：要完整能力（`reshard_after_forward=int`）就直接用 `fully_shard`。

**共享参数、`swap_tensor`。** 见 §2.3。

---

## 5. 和 Megatron-FSDP v2

| PyTorch FSDP2 | Megatron v2 |
|---|---|
| `fully_shard` + 动态换类 / `FSDPState` | 同样调用，`FsdpModule` mixin + `FsdpContext` |
| 一个调用 = 一个通信桶，嵌套排除内层 | 所有权契约相同 |
| `reshard_after_forward` | `Placements` 分轴、分 param/grad/optim |
| 参数即 `DTensor(Shard(0))`，通信靠 copy 拼连续缓冲 | 优化器/ckpt 看 DTensor；**计算存储走扁平 `DBuffer`**，从根上少这次 copy |
| 不用 `recordStream`，event 同步 | 同样要求 |
| backward prefetch 写死 PRE；forward prefetch 当时没有 | 单独的 prefetch / double-buffer 子设计 |
| copy-in 单独 stream | Megatron 认为这让 copy 和 backward 融不上 |
| HSDP = 2D mesh | HSDP/HFSDP 用 placements 组合 |

读完这两份，PyTorch 侧可以落到：「为什么去掉 FlatParameter、用户改哪些 API、unshard/reshard 挂在哪些 hook、copy 税从哪来、显存为什么确定」。Muon / BlockAtomic / `DBuffer.redistribute` 是 Megatron / veScale 在这之后补的，不在 RFC 范围里。
