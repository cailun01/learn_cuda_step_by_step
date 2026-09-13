# Megatron-FSDP v2 设计笔记

> 原文：
> - [mfsdp_design.md @ 787649a](https://github.com/NVIDIA/Megatron-LM/blob/787649a6065be9a70e2b1c931283569b7ac9bc32/megatron/core/distributed/fsdp/src/docs/mfsdp_design.md)
> - 子设计 [optimizer.md](https://github.com/NVIDIA/Megatron-LM/blob/787649a6065be9a70e2b1c931283569b7ac9bc32/megatron/core/distributed/fsdp/src/docs/optimizer.md)
> - 子设计 [runtime_schedule.md](https://github.com/NVIDIA/Megatron-LM/blob/787649a6065be9a70e2b1c931283569b7ac9bc32/megatron/core/distributed/fsdp/src/docs/runtime_schedule.md)
>
> 作者：@wujingyue, @cspades, @shjwudp, @Autumn1998
> Tracker：https://github.com/orgs/NVIDIA/projects/276
>
> 本地对照：`Megatron-LM` `main` `b1fe7599e`（MCore 0.20.0），`megatron/core/distributed/fsdp/`。
> 设计文档 commit `787649a` 比本地 `main` 更新；核心抽象已在 `megatron_fsdp/experimental/` 落地，部分 Placement（TensorAtomic / BlockAtomic）仍是设计态。
>
> 前置背景（ZeRO → PyTorch FSDP1/2 → MFSDP v1/v2）：见 [`fsdp_evolution.md`](./fsdp_evolution.md)。不熟悉这条线时，第 7.3 节的 FSDP1/FSDP2 对比会读错。

---

## 问题和动机

MFSDP v1 是生产路径，能跑，但架构撑不住下一代需求：

- **Bucketing / prefetch 难自动最优。** v1 按较大 FSDP unit 切桶，粒度粗，无法按模块精细控制何时 unshard / reshard。
- **新兴优化器（Muon / SOAP）。** 需要「不要横切单个 tensor」的 *tensor-atomic* 分片；v1 的 dim-0 flat shard 会切断矩阵。
- **低精度（MXFP8）分片复杂。** 一个 32×1 的 MXFP8 block 可能被切到多个 rank，host 端要做两级 absmax reduce，还要定制量化 kernel。
- **v1 和 MCore 的 `DistributedOptimizer`（分布式优化器）缠在一起。** 这个类大约 3k 行，大量 `if use_megatron_fsdp` 旁路，读代码成本高，也难独立演进。下文优化器章节里若写「分布式优化器」，都指它，不要和第 7 节时间线里的 `DO`（释放 all-gather 输出）搞混。

这些能力很难在现有 `megatron_fsdp` 上干净加上去，所以 v2 走**独立代码路径**，而不是在 v1 上继续打补丁。

---

## 假设

- FSDP 的最优桶和预取**无法全局自动决定**，必须把空间（谁在一个 bucket）和时间（何时 unshard）控制权交给调用方。
- 参数 / 梯度 / 优化器状态的分片策略应该**按 DP 轴独立声明**，而不是写死 HSDP / HFSDP 等命名策略。
- 计算期看到的是临时 unshard 的 plain Tensor；优化器和 checkpoint 看到的是持久 DTensor。两者通过 ParameterGroup 配对，而不是改 `nn.Module` 树结构。
- **回边（backedge）必须用弱引用。** 正向所有权是 `Module → ParameterGroup → DBuffer`；prefetch 元数据、ownership 标记、hook 回调会再指回 `nn.Module` 树，这些反向指针就是回边。若用强引用，模块和图形成引用环，`del model` 后 CUDA storage 要等循环 GC 才释放（见 [PR #6230](https://github.com/NVIDIA/Megatron-LM/pull/6230)）。

---

## 解决方案概述

| 维度 | v2 做法 | 相对 v1 |
|---|---|---|
| API | 对每个 FSDP unit 调 `fully_shard`，类似 PyTorch FSDP2 | 更细：per-module，可嵌套 |
| 分片声明 | `Placements`：每条 DP 轴分别指定 param / grad / optim | 不再 special-case HSDP/HFSDP 名字 |
| 存储 | `DBuffer`：一组逻辑 tensor 挤进一块连续 local buffer | 类似 v1 的 flat buffer，但可 `redistribute` |
| 优化器 | 独立包 `megatron_fsdp`（不依赖 MCore）用 hook；MCore 训练栈新开 `FullyShardedOptimizer` | 不再往 `DistributedOptimizer` 里加分支 |
| 代码位置 | `megatron_fsdp/experimental/`，和 v1 并存于 `main` | v1 继续维护，parity 后逐步迁用户 |

本设计只覆盖**核心抽象**。MXFP8、CUDA Graphs、double buffering、prefetch、NCCL user buffer、HFSDP、offload、checkpoint 另有 follow-on 文档；其中 prefetch / double buffering 已在 `runtime_schedule.md`，优化器在 `optimizer.md`。

---

## 1. 代码路径与版本入口

```
megatron/core/distributed/fsdp/
├── mcore_fsdp_adapter.py          # MCore 训练入口；按 megatron_fsdp_version 选 V1/V2
├── src/docs/mfsdp_design.md       # 本设计
├── src/megatron_fsdp/             # v1 生产路径（仍维护）
└── src/megatron_fsdp/experimental/  # v2 长期路径
    ├── fully_shard.py             # Placements / fully_shard / fully_shard_context
    ├── module.py                  # FsdpModule mixin + FsdpContext
    ├── parameter_group.py
    ├── dbuffer.py
    ├── placement.py               # 目前落地的主要是 Flat
    ├── optimizer.py               # fully_shard_optimizer（hooks）
    ├── schedule.py
    └── checkpoint.py
```

CLI：`--megatron-fsdp-version {1,2}`（默认 1）。adapter 里：

```text
megatron_fsdp_version == 2  →  FullyShardedDataParallelV2
否则                        →  FullyShardedDataParallelV1
```

命名策略到 `Placements` 的映射也写在 adapter 里（见第 3.2 节），直接对应设计文档的表。

演进计划：experimental 在 `main` 与 production 并存 → 按模型（如 MLPerf）打到性能 parity → 逐步迁用户 → production 变 legacy。原型曾在 [@shjwudp/mfsdp_refactor](https://github.com/shjwudp/Megatron-LM/tree/mfsdp_refactor) 验证 MXFP8 / overlap / prefetch / DCP / EP / TracePoolAllocator。

---

## 2. API：`fully_shard` 与嵌套所有权

### 2.1 签名（设计）

```py
def fully_shard(
    module: nn.Module,
    mesh: DeviceMesh,
    placements: Placements,
    mixed_precision_policy: MixedPrecisionPolicy | None,
    offload_policy: OffloadPolicy | None,
) -> None
```

必须对**每一个**构成 FSDP unit 的 `nn.Module` 调用。`fully_shard` 把 `FsdpModule` mixin 挂到原模块上，parent 不用换 child 引用。

当前 experimental 实现还多了 `grad_divisor`、`schedule_policy`，`offload_policy` 尚未作为公开参数出现。必须包在 `fully_shard_context(...)` 里，退出 context 时 finalize prefetch 顺序。

### 2.2 嵌套 unit 的所有权

外层 unit **只拥有自己 scope 内、且不被内层 unit 管理的参数**。和 FSDP2 一致：

```
RootModule FSDP unit
├── owns RootModule.* params
├── does NOT own SubmoduleA.* params
└── does NOT own SubmoduleB.* params

SubmoduleA / SubmoduleB 各自拥有自己的参数
```

**契约：** 参数不能逃出最低的 `FsdpModule` 祖先。否则在模块边界 unshard/reshard 不安全（[PR #4899](https://github.com/NVIDIA/Megatron-LM/pull/4899)）。

对 MCore 用户的含义：v1 的 `enable_fine_grained_param_gather_hook` 只把 **all-gather** 拆到 submodule，reduce-scatter 仍粗。v2 直接对 submodule 调 `fully_shard`，AG 和 RS 都在 submodule 粒度发生。

兼容层：计划另做 `fully_shard_compat(...)`，签名对齐 PyTorch FSDP2，内部转成 MFSDP `fully_shard`。MCore 走 adapter，对训练脚本尽量透明。

---

## 3. Placement：按轴声明，而不是按名字

### 3.1 Placement 种类

| 类型 | 含义 | 面向谁 | 落地情况 |
|---|---|---|---|
| `Replicate` | 不分片，每 rank 一份完整拷贝 | 用户 | 用 PyTorch DTensor 的 |
| `Partial` | 未 reduce 的完整梯度，只部分累加 | **内部**，不给用户 | 用 DTensor `Partial` |
| `Flat` | 当前 v1 风格：整个 unit 沿 dim-0 拍平再切 | 逐元素优化器（Adam） | **已落地**，`Flat(Shard)` |
| `TensorAtomic` | 不切断单个 parameter | Muon / SOAP | 设计中 |
| `BlockAtomic(block_size)` | 不切断 `block_size` 行的块 | MXFP8 / blockwise 量化 | 设计中 |
| `PerTensor` | FSDP2 式 per-tensor dim-0 | 需要时才用 | 默认不用（多一次 copy） |

`BlockAtomic(32)` 的动机：MXFP8 一个 scaling block 是 32 行。若 32 行被切到两个 rank，就要两级 absmax。block-atomic 保证每个 32-row block 只属于一个 rank。

设计文档里的示意图：8×4 张量、block=2 行，前面的参数已经占掉 rank 0/1 和部分 rank 2，于是 block 0→rank2，block 1/2→rank3，block 3→rank4。**块是原子的，但块之间仍按 residual 容量填充 ranks。**

当前 `experimental/placement.py` 明确写了：DBuffer 直接复用 DTensor 的 `Replicate` / `Partial`，**DBuffer 自有的只有 `Flat`**。TensorAtomic / BlockAtomic 还没进这个文件。

### 3.2 `Placements` 与常见策略

```py
@dataclass
class Placements:
    dp_axes: list[MeshAxis]   # outer → inner
    parameter: list[Placement]
    gradient: list[Placement]
    optimizer: list[Placement]
```

三条 list 等长，对应每条 DP 轴。v2 **不**再把 HSDP/HFSDP 写成特殊 case，而是用这三列组合出来。

`N` = 内层 DP shard 维，`M` = 外层 DP 维（仅 HSDP/HFSDP）。

| 策略 | Parameters | Gradients | Optimizer |
|---|---|---|---|
| DDP / `no_shard` | replicate (N) | partial (N) | replicate (N) |
| ZeRO-1 / `optim` | replicate (N) | partial (N) | shard (N) |
| ZeRO-2 / `optim_grads` | replicate (N) | shard (N) | shard (N) |
| ZeRO-3 / FSDP | shard (N) | shard (N) | shard (N) |
| **HSDP** | shard (N), replicate (M) | shard (N), partial (M) | shard (N), replicate (M) |
| **HFSDP** | shard (N), replicate (M) | shard (N), partial (M) | shard (N×M)，拍平整个 DP |

adapter 里的逐轴表（`_DATA_PARALLEL_PLACEMENTS`）就是上面这张表的代码版：

```text
no_shard:            Replicate, Partial(avg), Replicate
optim:               Replicate, Partial(avg), Shard(0)
optim_grads:         Replicate, Shard(0),     Shard(0)
optim_grads_params:  Shard(0),  Shard(0),     Shard(0)
```

HSDP = 外层 `no_shard` + 内层 ZeRO-3；HFSDP = 外层 `optim` + 内层 ZeRO-3。梯度**从不 replicate**：一条轴要么还是 `Partial`（未 reduce），要么已经 `Shard`（reduce-scatter 完）。reduce op 必须是 `avg`，否则一次 `redistribute` 会跨两条轴，被 DBuffer 拒绝。

也可以组合表外的东西，例如外层 ZeRO-1、内层 ZeRO-2：

```py
Placements(
    dp_axes=[dp_outer, dp_inner],
    parameter=[Replicate(), Replicate()],
    gradient=[Partial(), Flat()],
    optimizer=[Flat(), Flat()],
)
```

便捷构造函数（设计里举例，未必要全部落地）：

```py
def hfsdp(dp_outer, dp_inner) -> Placements:
    return Placements(
        dp_axes=[dp_outer, dp_inner],
        parameter=[Replicate(), Flat()],
        gradient=[Partial(), Flat()],
        optimizer=[Flat(), Flat()],
    )
```

对应 Megatron CLI：

| CLI | 对应 |
|---|---|
| `--data-parallel-sharding-strategy` | 内层（或唯一）DP 轴 |
| `--outer-dp-sharding-strategy {no_shard,optim}` | 外层轴，HSDP / HFSDP |
| `--expert-data-parallel-sharding-strategy` | Expert 参数可走另一套（更窄的 EDP 组） |

---

## 4. 核心积木

### 4.1 所有权树

```
nn.Module / FsdpModule
├── active nn.Parameter          # 模块上当前可见的那一个
├── FsdpParameterGroup
│   ├── 成对的 sharded / unsharded nn.Parameter
│   └── DBuffers
└── shared FsdpContext
    ├── communication streams
    └── prefetch-order metadata
```

构造完成后，**所有回边必须是 weakref**。回边 = 从 FSDP 运行时对象指回 `nn.Module` 树的指针（prefetch 元数据、ownership 标记、hook 回调）。正向边 `Module → Group → Buffer` 是强引用；回边若也是强引用就成环，`del model` 后 persistent CUDA storage 要等循环 GC 才掉。

### 4.2 `FsdpContext`

- `fully_shard_context` 创建，同一 scope 内所有 `FsdpModule` 共享。
- 退出时识别 FSDP root，finalize **静态** forward / backward prefetch 顺序。
- 每设备一条 AG stream、一条 RS stream；计算走 PyTorch current stream。也可 `--unify-communication-stream` 合成一条，减 fragmentation，但 AG/RS 不能再并行（见第 7 节）。
- HSDP/HFSDP 的 last-microbatch 状态。
- 可选 NCCL symmetric-memory pool（`--use-nccl-ub` / `use_symmetric_memory`）。

### 4.3 `FsdpModule`

挂在原模块上的 mixin。

- forward / backward hook 驱动：物化参数、reshard、梯度 reduce、预取下一层 AG。
- `phase`：`RESTING` / `FORWARD` / `BACKWARD`。激活重算时嵌套 forward hook **保持 `BACKWARD`**。
- 按 dtype 和 `requires_grad` 把本 unit 拥有的参数分成若干 `ParameterGroup`。

### 4.4 `ParameterGroup`

一个 group 里：

| 缓冲 | 角色 | 分片来自 |
|---|---|---|
| sharded `nn.Parameter` | `.data` 是 DTensor，指向 `main_weight`；**优化器看见的就是它** | — |
| 模块上原来的 `nn.Parameter` | 计算期 `.data` 是临时 replicated buffer（从 `model_weight` 物化），`.grad` 是临时 full grad | — |
| `model_weight` | 持久计算精度权重 | `Placements.parameter`；dtype/placement 相同时可 alias `main_weight` |
| `main_weight` | 持久优化器精度权重 | `Placements.optimizer` |
| `main_grad` | 持久梯度（可训练 group） | `Placements.gradient`，dtype 由 mixed precision 配 |

### 4.5 `DBuffer`

一组可能不同 shape 的逻辑 tensor，存在**一块连续 local buffer** 里。类比 DTensor，但管的是一组而不是一个。

- `local_buffer`：本 rank 的连续 shard。
- `mesh` + 每轴 `placements`。**mesh 只含 DP 轴**；调用方（ParameterGroup）再把返回的 DTensor 接上 TP / EP 轴。
- `GlobalLayout`：全局 shape 和稳定 offset，用来算每个 rank 的 local range。
- `redistribute(new_placements)`，以及 `allgather` / `allreduce` / `reduce_scatter` / `scatter`。sharded→sharded 保持 global layout；优化器子设计用它在 `Flat` ↔ `TensorAtomic` 之间转换。
- `get_local_tensor(i)` / `get_dtensor(i)`：给优化器和分布式 checkpoint。

实现约束：`Flat` 必须是 placement list 的 **suffix**，保证 local buffer 是全局 buffer 的一段连续区间。一次 `redistribute` 最多改一条轴。

---

## 5. 训练一步里参数长什么样

**关键契约：一个 FsdpModule 拥有的参数，只在它自己的 forward / backward 期间 unshard。**

| 阶段 | 动作 | `param.data` | `param.grad` |
|---|---|---|---|
| `fully_shard` 后 / 新 iteration | `optimizer.zero_grad(set_to_none=True)` | DTensor ← `main_weight` | None 或 zeroed DTensor ← `main_grad` |
| Pre-forward | 切到 unsharded；AG `model_weight` → `param.data` | 完整 plain Tensor | None |
| Forward 中 | 无 | 不变 | 不变 |
| Post-forward | 释放 unshard；切回 sharded | DTensor ← `main_weight` | None 或 DTensor ← `main_grad` |
| Pre-backward | 再 AG `model_weight` | 完整 plain Tensor | None |
| Backward 中 | Autograd 写 `param.grad` | 不变 | 完整 plain Tensor |
| Post-backward | RS `param.grad` 累加进 sharded grad；释放；切回 | DTensor ← `main_weight` | DTensor ← `main_grad` |
| 还有 microbatch | 回到 pre-forward | 不变 | 不变 |
| `optimizer.step()` | 更新 `main_weight` | DTensor ← `main_weight` | DTensor ← `main_grad` |
| Post-step | 把 `main_weight` 量化/同步到 `model_weight` | 同上 | 同上 |

HSDP / HFSDP 额外两步：

1. **最后一个 microbatch 的 post-backward**：再按 `Placements.optimizer` 做一次 reduce-scatter，让这次 RS 和 backward 计算 overlap，而不是暴露在 `optimizer.step()` 前。
2. **第一个 microbatch 的 pre-forward**：在整个 DP（outer+inner）上 all-gather 参数。

这就是 `--hfsdp-param-gather-overlap` 一类开关要管的调度。

---

## 6. 优化器子设计

FSDP 不能直接丢给普通 `torch.optim.Optimizer`，因为：

1. **计算权重精度低于主权重**：`step()` 之后必须把更新后的 `main_weight` 同步回 `model_weight`。
2. **主梯度精度低于主权重**：`step()` 之前要么优化器自己能吃低精度 grad，要么显式 upcast。
3. **矩阵优化器（Muon / SOAP）**：optimizer state 的 shape / 分片布局可能和 `main_weight` 不同，step 前后都要 `redistribute`。
4. **Offload**：参数/梯度/状态跨设备时，需要显式协调，不是一次 `step()` 能包住的。

### 6.1 两条集成路径

`megatron_fsdp` 有两种用法：**独立包（standalone）** 是 PyPI 上的 `megatron-fsdp`，只提供 `fully_shard`，不依赖 Megatron Core 的优化器 / DDP / 训练循环；**MCore 内嵌** 则必须接上现有的优化器、scheduler、checkpoint、训练循环合同。

| 路径 | 做法 | 原因 |
|---|---|---|
| 独立包 `megatron_fsdp` | **不依赖** MCore 优化器 | 开源用户不该被拖进 `DistributedOptimizer` / DDP 合同 |
| MCore 里的 v1 | 继续用 `DistributedOptimizer`（浅复用，大量 bypass） | 历史包袱 |
| MCore 里的 v2 | 新开瘦的 `FullyShardedOptimizer`，继承 `MixedPrecisionOptimizer` | 参考 [PR #5865](https://github.com/NVIDIA/Megatron-LM/pull/5865) |

否决了「独立包也复用 `DistributedOptimizer`」和「v2 继续往 `DistributedOptimizer` 里加分支」（后者的原型是 [PR #5813](https://github.com/NVIDIA/Megatron-LM/pull/5813)）。

### 6.2 三种包装方式

| 方式 | 适用 | 评价 |
|---|---|---|
| Hooks（pre/post step） | 逐元素优化器（Adam） | 简单；当前 experimental `fully_shard_optimizer` 就是这条 |
| Composition（包一层） | 矩阵优化器 | Muon 需要「已完全拥有的参数做 step」和「部分拥有的参数做 redistribute」overlap，hooks 表达不了 |
| Subclassing | 慎用 | 和基类行为耦合重（Inheritance Tax） |

近期末态会同时存在三个实现，职责分开，可以接受：

1. 独立包 `megatron_fsdp.experimental` 里的优化器（hooks / 本地包装）
2. MCore `DistributedOptimizer`：DDP + MFSDP v1
3. MCore `FullyShardedOptimizer`：MFSDP v2

v1 退役后，`DistributedOptimizer` 里的 FSDP 分支应删掉。`DistributedOptimizer` 和 `FullyShardedOptimizer` 再统一需要一次大重构，不是现在的目标。

---

## 7. Runtime schedule：overlap / prefetch / double buffer

子设计回答：AG、计算、RS、分配/释放 user buffer 怎么排，才能藏通信、又不用 `record_stream`。

### 7.1 符号

这里的缩写全部来自 runtime 时间线，**`DO` = Deallocate Output，不是 `DistributedOptimizer`。**

| 记号 | 全称 | 含义 |
|---|---|---|
| AO | Allocate Output | 分配 all-gather 的输出 buffer（通常是 NCCL user buffer） |
| DO | Deallocate Output | 释放 all-gather 的输出 buffer |
| AI | Allocate Input | 分配 reduce-scatter 的输入 buffer（通常是 NCCL user buffer） |
| DI | Deallocate Input | 释放 reduce-scatter 的输入 buffer |
| CI | Copy In | 把数据拷进通信输入 |
| CO | Copy Out | 从通信输出拷回 |
| GA | Gradient Accumulation | 梯度累加 |
| AG\_i | All-Gather of layer i | 第 i 层参数 all-gather（unshard） |
| RS\_i | Reduce-Scatter of layer i | 第 i 层梯度 reduce-scatter |
| Fwd\_i / Bwd\_i | Forward / Backward of layer i | 第 i 层前向 / 反向计算 |

原文图在 `docs/images/runtime_schedule/`（GitHub 上是 png，这里用文字还原关键依赖）。

### 7.2 为什么必须 prefetch

**Forward：** `AG_{i+1}` 必须在 `DO_i` **之前**发出，否则 `AG_{i+1}` 和 `Fwd_i` overlap 不上。没有 prefetch 时，`AG_{i+1}` 由 layer i+1 的 pre-forward 触发，排在 layer i 的 `DO_i` 之后，而 `DO_i` 又在 `Fwd_i` 之后。

**Backward：** `AG_{i-1}` 必须在 `DO_i` 和 `RS_i` 之前发出，才能和 `Bwd_i` overlap。

更坑的一点：AG 和 RS **共用同一个 NCCL communicator** 时，即使走两条 CUDA stream，host 端 launch 顺序仍被 communicator 强制串行（仓库里有 `async_op=True/False` 两份 repro script）。没有 prefetch，`AG_{i-1}` 会排在 `RS_i` 后面，也就是 `Bwd_i` 后面。给 AG 单独 communicator 能解开这条顺序，但还是要 prefetch 才能够早。

[PR #5719](https://github.com/NVIDIA/Megatron-LM/pull/5719) 按静态 `nn.Module.modules()` 顺序 prefetch 下一个 `FsdpModule`，天然是 double buffer，也可以更激进。这是当前选定方案。

静态顺序的限制：

1. `forward()` 调用子模块的顺序可能和 `__init__` / `modules()` 不同，还可能多次调用同一个 submodule。
2. runtime 顺序若 run-to-run 不确定，CUDA Graph 直接挂。
3. 不同输入尺寸可能要不同顺序。可以 capture / 计算多套 order 供 runtime 选。

这些可以用 record-and-replay 部分补上，设计里还没定死。

### 7.3 对比过的方案

**PyTorch FSDP1（不是 Megatron-FSDP v1）：** 用 `record_stream` 防止 AG output 被过早释放 → CUDA caching allocator 显存非确定。PyTorch FSDP2 因此不用 `record_stream`，改为**同一 stream 上 alloc/free**。

**PyTorch FSDP2（不是 Megatron-FSDP v2）：** per-parameter shard，copy 次数更多，实现简单——甚至不必 prefetch `AG_{i+1}`（或延迟 `DO_i`，这里的 DO 是释放 AG 输出）就能 overlap。另外 backward 和 copy-in 不同 stream，融合被关掉。Megatron-FSDP 走 flat buffer，必须自己管 prefetch。

版本对照：本文 **MFSDP v1 / v2** = Megatron 自己的两代实现；本节对比的 **FSDP1 / FSDP2** = PyTorch 官方 `torch.distributed.fsdp` 的两代。

**单通信 stream：** AG+RS 共用一条 stream，allocator 的 per-stream pool 更好复用、更确定；代价是 AG/RS 不能再独立推进。有 workload 测过分开更快，要实测。experimental 已用 `unify_communication_stream` 暴露这个权衡（[issue #6471](https://github.com/NVIDIA/Megatron-LM/issues/6471)）。

**Delayed execution（[PR #5124](https://github.com/NVIDIA/Megatron-LM/pull/5124)）：** 不预测下一层，把 `DO_i`（backward 还有 `RS_i`）推迟到下一层 AG 发出之后。优点是动态顺序也能 prefetch；缺点是 post-backward 逻辑散落在 callback 队列里，难维护。**目前不用。** 默认队列目标长度 1 = double buffer；也可按 module 配更长队列或内存预算。

---

## 8. 和 MoE / Parallel Folding 的关系

设计正文只把 EP 列在 prototype 已验证的 composability 里。落到 MCore 训练侧，和之前 MoE 笔记对齐的点：

- FSDP mesh 是 **DP 子 mesh**。Expert 参数走更窄的 EDP 组，用 `--expert-data-parallel-sharding-strategy` 单独声明，不必和 Attention 同一套 ZeRO 级别。
- DBuffer 不管 TP/EP；ParameterGroup 把 DTensor 再接上 TP/EP 轴。这和 Parallel Folding「Attention 一套组、MoE 一套组」兼容。
- v1 已有「双 DeviceMesh」（稠密主 mesh + 专家 mesh）。v2 用 `Placements` + 不同 module 上不同 `fully_shard` 表达同一件事，粒度更细。

---

## 9. 设计已写、实现未齐

| 能力 | 设计位置 | 2026-09 本地 `main` |
|---|---|---|
| `fully_shard` / 嵌套 unit / `Placements` | 主文档 | 已有 |
| `Flat` / `Replicate` / `Partial` + DBuffer redistribute | 主文档 | 已有 |
| HSDP / HFSDP 用 placements 组合 | 主文档 + adapter | adapter 已按表实现 |
| `TensorAtomic` / `BlockAtomic` | 主文档 | **未进** `placement.py` |
| `fully_shard_compat`（FSDP2 签名） | 主文档 | 未见 |
| `offload_policy` | 主文档 API | 未见公开参数 |
| standalone hooks 优化器 | optimizer.md | `fully_shard_optimizer` 已有 |
| MCore `FullyShardedOptimizer` | optimizer.md / PR #5865 | 方向，未替代 DO |
| 静态 prefetch + double buffer | runtime_schedule.md / PR #5719 | `schedule.py` + context finalize |
| delayed-execution prefetch | PR #5124 | 明确不做 |
| MXFP8 / CUDA Graph / NCCL UB / checkpoint 细节 | 声明为 follow-on | 原型验证过，主设计不展开 |

---

## 10. 一句话

MFSDP v2 把「叫什么策略」换成「每条 DP 轴上 param/grad/optim 各怎么放」，把「框架替你选桶」换成「对每个 module 调 `fully_shard`」，底层用 `DBuffer` 做可 redistribute 的扁平存储。这是为了同时吃下 **Muon 式 tensor-atomic**、**MXFP8 式 block-atomic**，以及和 FSDP2 同构的 per-module 控制；v1 生产路径暂时并存，parity 后再切。
