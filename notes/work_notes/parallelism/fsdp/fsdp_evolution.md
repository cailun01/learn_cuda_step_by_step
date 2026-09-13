# FSDP 演进：从 ZeRO 到 PyTorch FSDP1/2 再到 Megatron-FSDP v2

> 写这篇是因为 [`mfsdp_v2_design.md`](./mfsdp_v2_design.md) 默认读者已经熟悉这条线。当时笔记是按 Megatron 设计文档转写的，对 PyTorch 两代 FSDP 没有对过原文。
>
> 本稿读过的资料（2026-09-13）：
> - PyTorch FSDP1 论文笔记：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)（[arXiv:2304.11277](https://arxiv.org/abs/2304.11277)）
> - FSDP1 × CUDACachingAllocator：[CCA 邮单](./torch_fsdp1_cca.md)（Jane Xu / Alban，2023-09）
> - FSDP1 第一性原理：[设计帖](./torch_fsdp1_first_principles.md)（Andrew Gu，2023-01）
> - PyTorch 官方：[FSDP2 `fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)、[FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
> - torchtitan 用户文档笔记：[`torch_fsdp2_torchtitan.md`](./torch_fsdp2_torchtitan.md)（原文 [torchtitan `docs/fsdp.md`](https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md)）
> - [veScale-FSDP](https://arxiv.org/abs/2602.22437)（MFSDP v2 的 BlockAtomic / DBuffer 直接引用它）
> - 本地 MFSDP v1：`megatron_fsdp/fully_shard.py`、`megatron_fsdp.py`、`param_and_grad_buffer.py`
> - MFSDP v2 设计：`mfsdp_design.md` @ `787649a`
>
> **还没读、所以不能装懂的：** PyTorch FSDP1/FSDP2 的实现源码（`torch/distributed/fsdp/`）、allocator 源码（`record_stream` 的语义见 [`torch_fsdp1_cca.md`](./torch_fsdp1_cca.md)，不是源码）、MFSDP v1 那份 5k 行 `param_and_grad_buffer.py` 的调度细节。第 7 节时间线里「FSDP2 不必 prefetch」是 Megatron 设计文档的说法，官方 FSDP2 文档其实**有** prefetch；两者谈的不是同一层问题，见 §4。

---

## 1. 先把名字分开

同一套词在不同仓库里指不同东西：

| 名字 | 是谁 | API |
|---|---|---|
| DDP | PyTorch `DistributedDataParallel` | 包装整个模型，AllReduce 梯度 |
| ZeRO-1/2/3 | DeepSpeed | 分片优化器 / +梯度 / +参数 |
| **PyTorch FSDP1** | `torch.distributed.fsdp.FullyShardedDataParallel` | **包装器** `nn.Module`，`auto_wrap_policy` |
| **PyTorch FSDP2** | `torch.distributed.fsdp.fully_shard` | **就地 mixin**，对每个 unit 调一次 |
| **Megatron-FSDP v1** | `megatron_fsdp.MegatronFSDP` / `fully_shard_model` | 生产路径，命名策略 `no_shard/optim/...` |
| **Megatron-FSDP v2** | `megatron_fsdp.experimental.fully_shard` | 设计中的长期路径，`Placements` |

PyTorch 已经把 FSDP1 标成 deprecated，教程归档。Megatron 的 v1 **还在生产**，v2 是另一条代码路径，不要和 PyTorch 的 1/2 对号入座成「同一代换皮」。

---

## 2. 一条线上在解什么问题

所有 FSDP 都是把 DDP 的一次 AllReduce **拆成** ReduceScatter（梯度）+ AllGather（参数）：

```
DDP:     每卡一份完整模型  →  backward 后 AllReduce(grad)
FSDP:    平时只留 1/N 参数 →  算前 AllGather → 算完丢掉 →  grad 做 ReduceScatter
```

差别不在「要不要分片」，而在 **怎么切、怎么存、怎么管显存、通信和计算怎么叠**。

```
DeepSpeed ZeRO          按层把参数拍扁再切（element-wise，可切断任意 tensor）
        ↓
PyTorch FSDP1           同样拍扁（FlatParameter），通信更好；显存被 record_stream 搞不确定
        ↓
PyTorch FSDP2           不拍扁：每个 parameter 单独 Shard(0) 成 DTensor
                        好用、显存确定；但 AG 后要从交错地址 copy 回各个 param（贵）
        ↓
Megatron-FSDP v1        回到拍扁（要通信效率），再 padding 成「看起来像 Shard(0) DTensor」
                        好跑；padding 浪费、策略写死、和 DistributedOptimizer 缠在一起
        ↓
Megatron-FSDP v2        API 学 FSDP2（per-module fully_shard）
                        存储学 FSDP1 / veScale（一块 DBuffer，可 redistribute）
                        切法比两者都细：Flat / TensorAtomic / BlockAtomic，按 DP 轴独立声明
```

veScale 把切法分成三档，和上面完全对齐：

| 切法 | 谁在用 | 问题 |
|---|---|---|
| Element-wise（任意切断） | ZeRO、FSDP1 | 切断矩阵 / 量化 block，Muon、MXFP8 都难受 |
| Row-wise even `Shard(0)` | FSDP2 | 不切断行，但仍可能切断 32 行的量化 block；而且 param 内存不连续 → copy |
| Block / Ragged（原子块 + 不均分） | veScale；MFSDP v2 的 BlockAtomic / TensorAtomic | 为 structure-aware 训练准备的 |

---

## 3. 四代分别长什么样

### 3.1 DDP → ZeRO

DDP：参数复制，梯度 AllReduce。显存随模型线性涨。

ZeRO 把「一份完整状态」拆开：

| 级别 | 分谁 | Megatron CLI 对应 |
|---|---|---|
| ZeRO-1 | 只要优化器状态 | `--data-parallel-sharding-strategy optim` |
| ZeRO-2 | + 梯度 | `optim_grads` |
| ZeRO-3 / FSDP | + 参数 | `optim_grads_params` |

HSDP = 内层 ZeRO-3 + 外层复制（跨节点少通信）。HFSDP = 内层 ZeRO-3 + 外层只分优化器。这是 Megatron v2 `Placements` 表的来源，不是新发明。

### 3.2 PyTorch FSDP1

- **包装器**：`FullyShardedDataParallel(module)`，父子要重新挂。
- **FlatParameter**：一个 FSDP unit 里的参数 flatten → concat → chunk。一次 AG / 一次 RS 打整桶，通信效率高。
- **代价：** 某个 rank 上「第 i 个参数从哪到哪」要对着扁平 offset 反推；改 TP/EP、冻一部分参数、存 sharded state dict，都别扭。存完整权重往往还要再 AG 一次。
- **显存：** 通信在别的 stream 上，用 `tensor.record_stream(comm_stream)` 告诉 allocator「计算 stream 先释放也别回收，通信还在用」。allocator 因此无法精确知道块何时真正空闲，峰值显存 run-to-run 会飘。`limit_all_gathers=True` 用 CPU 同步压峰值，又把 overlap 掐死。

这就是设计文档第 7.3 节「FSDP1 用 `record_stream`」的出处。**说的是 PyTorch FSDP1。**

### 3.3 PyTorch FSDP2

官方自己列的相对 FSDP1 的变化（tutorial + `fully_shard` 文档）：

1. 每个参数是 `DTensor(Shard(0))`，不再有 FlatParameter。`state_dict()` 直接是 sharded，不必为了存盘再 AG。
2. **不是包装器**：`type(module)` 变成 `FSDPModule` 和原类型的 joint class，FQN 不变，parent 不用换 child。
3. 必须 **bottom-up** 对 submodule 调 `fully_shard`，再调 root。只 wrap 根模块 = 一次巨大 AG，没有 overlap。
4. 嵌套所有权：外层不拥有内层已经管过的参数。MFSDP v2 把这条原样搬过来。
5. 不用 `record_stream`，alloc/free 落在同一 stream，显存确定，也不要 FSDP1 那种 CPU sync。
6. 砍掉一堆 FSDP1 旋钮：`auto_wrap_policy`、`backward_prefetch`（写死 PRE）、`use_orig_params`（本来就没有 FlatParameter）、`limit_all_gathers`。

**通信分组仍是「一个 `fully_shard` 调用 = 一次 AG/RS」**，不是「一个 parameter 一次通信」。per-parameter 指的是**存储表示**，不是通信粒度。很多人（包括我写第一版笔记时）会把这两件事混在一起。

**FSDP2 的性能税（veScale Table 1，GPT-OSS-120B / 64 GPU）：**

| | AllGather | 之后 Copy-Out | ReduceScatter | 之前 Copy-In |
|---|---|---|---|---|
| Shard(0) | 43.7 ms | **5.2 ms** | 94.2 ms | **12.4 ms** |
| Shard(1) | 44.4 ms | **13.7 ms** | 95.4 ms | **23.1 ms** |

每个 param 单独 shard 之后，AG 拿到的是交错地址，要 copy 回各个 `.data`。设计文档说「FSDP2 copy 更多、实现更简单」，指的就是这个，有数字。

### 3.4 Megatron-FSDP v1

veScale 对它的定性：为了速度，**放弃 FSDP2 的 per-param，回到 FSDP1 式 concat**；再插入 padding，让这段扁平 shard **假装**是 `Shard(0)` DTensor，好走 DCP。padding 没规划好就会同时加大通信和显存。行切仍然对不齐 MXFP8 的 32 行 block，也喂不饱 Muon。

代码侧对得上：

- 入口是 `fully_shard_model`，策略是枚举 `NO_SHARD / OPTIM / OPTIM_GRADS / OPTIM_GRADS_PARAMS`，外层轴另写 HSDP/HFSDP。
- 运行时核心是 `ParamAndGradBuffer` + `AllGatherPipeline` / `GradReducePipeline`（扁平桶 + 流水线），不是 per-param DTensor。
- 可以当独立包用（没有 MCore 就走本地 `DistributedDataParallelConfig`），但进 MCore 训练循环就和 `DistributedOptimizer` 绑在一起。

### 3.5 Megatron-FSDP v2 想站在哪

一句话：**API 和所有权学 PyTorch FSDP2，通信存储学扁平 buffer（FSDP1 / v1 / veScale DBuffer），切法用 `Placements` 超出前两代。**

| 从 FSDP2 拿 | 从 FSDP1 / v1 留 | 新加 |
|---|---|---|
| `fully_shard(module)` mixin | 一块连续 `DBuffer`，一次 AG/RS | 每 DP 轴独立的 param/grad/optim placement |
| 嵌套 unit、外层不拥有内层 | 不为每个 param copy | `TensorAtomic`（Muon） |
| DTensor 给优化器 / checkpoint | | `BlockAtomic(32)`（MXFP8） |
| 不用 `record_stream` | | 和 MCore 解耦的优化器路径 |

所以 v2 **不是**「Megatron 版 FSDP2」。若只做成 FSDP2 换皮，会把 copy 税和「切不断 block」一起带进来，而这正是设计文档要避开的。

---

## 4. 设计文档里我原来没读懂的三处

### 4.1 「FSDP2 甚至不必 prefetch `AG_{i+1}`」

官方 FSDP2 **有** prefetch，也强调必须按层 `fully_shard` 才能 overlap。

Megatron `runtime_schedule.md` 说的更窄：FSDP1/MFSDP 用**一块** AG 输出 buffer。第 i 层算完要 `DO_i`（释放这块）之后，第 i+1 层才能 `AO_{i+1}`。不提前发 `AG_{i+1}`，它就会排在 `DO_i` 后面，叠不上 `Fwd_i`。

FSDP2 每个 param 自己的存储，没有「整桶 buffer 的释放挡住下一层 AG」这条依赖，所以**不必用延迟 `DO_i` / 提前 `AG_{i+1}` 这套扁平缓冲调度**。这不是「FSDP2 不做 prefetch」。

第一版笔记把这两句话糊在一起了，不准确。

### 4.2 `record_stream`

不是「FSDP1 写了个 bug」。多 stream 时，计算 stream 上的 tensor 被通信 stream 异步用着，过早 free 会 use-after-free。`record_stream` 是 PyTorch 的标准挡板，副作用是 allocator 不敢回收，峰值飘。FSDP2 / MFSDP v2 的对策是：**这块 buffer 的 alloc 和 free 发生在同一条 stream 上**，用 event 同步，不靠 `record_stream`。

### 4.3 per-parameter ≠ 一次通信一个参数

FSDP2 和 MFSDP v2 都是「一个 `fully_shard` 调用 = 一个通信组 = 一次 AG/RS」。  
per-parameter 只描述 **DTensor 怎么表示每一个 `.data`**。  
MFSDP 的 `Flat` 是「组内拍扁再切」；FSDP2 的 `Shard(0)` 是「每个 tensor 自己切」。通信次数可以一样，copy 次数不一样。

---

## 5. 现在理解到哪，还缺什么

**比较有把握：**

- ZeRO 三级、HSDP/HFSDP 和 `Placements` 表怎么对上
- PyTorch FSDP1（FlatParameter + 包装器 + `record_stream`）vs FSDP2（DTensor + mixin + 确定显存 + copy 税）
- MFSDP v1 为什么回到拍扁、为什么要 padding
- MFSDP v2 为什么同时学两边，以及 TensorAtomic / BlockAtomic 是在补「切法和结构不对齐」

**还没核、读设计文档时不该装懂：**

1. PyTorch FSDP2 的实际 CUDA stream 图（copy-in 是否单独 stream、和 Megatron 那两张 png 是否一致）——只读了文档文字
2. `record_stream` 在 Caching Allocator 里的精确生命周期（只读了二手综述）
3. MFSDP v1 `ParamAndGradBuffer` 的 prefetch / double buffer 和 v2 `schedule.py` 差在哪——文件太大，只看了入口
4. veScale 的 RaggedShard planner 和 MFSDP v2 `BlockAtomic` 是不是同一套算法——设计只说「motivated by」，没说实现等价
5. MCore `FullyShardedOptimizer`（PR #5865）现在落地到哪一步

下一步若要继续补，优先读：`torch/distributed/fsdp/_fully_shard/` 的 hook 和 buffer 回收，再对照 `experimental/schedule.py` 和 v1 的 `AllGatherPipeline`。
