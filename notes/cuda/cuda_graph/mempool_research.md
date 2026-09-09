# CUDA Graph 显存 overhead：调研提纲

## 前言

训练开 CUDA Graph 后，显存比 eager 高。这个差额从哪来、能不能用 CUDA VMM 压下去。

VMM remap 这条思路来自知乎文 [如何解决 CUDA Graph 的静态显存开销](https://zhuanlan.zhihu.com/p/2031867129746679499)（本地摘录：[how_to_solve_cuda_graph_memory_overhead.md](../../../markdowns/blog/how_to_solve_cuda_graph_memory_overhead.md)）。原文的核心观察是：Graph 节点记下的是 **虚拟地址**，replay 要求指针值不变，于是物理页被绑死、图活着就不能 `cudaFree`。作者提出用 CUDA VMM（`cuMemAddressReserve` + `cuMemMap` / `Unmap`）让 **VA（virtual address，虚拟地址）不变、换绑 PA（physical address，物理地址）**，图空闲时把物理页让出去。配套实现叫 zcg，未开源。机制、术语和实现缺口已整理在 [static_memory.md](static_memory.md)。

本提纲接着那篇笔记往下做：把 overhead 对到 PyTorch `CUDACachingAllocator` 的 **哪套空闲表、哪块 segment**，再判断原文那种 remap 在 Megatron 训练路径上有没有对应的机制可改。`expandable_segments` 也用 VMM，但目标是 segment 按页伸长，和「同一 VA 换 PA」不是一回事。

> 目的：搞清开 CUDA Graph 后多出来的显存，在 `CUDACachingAllocator` 里记在 **default pool 还是 graph private pool**，物理上是 **`cudaMalloc` segment 还是 `expandable_segments`**。弄清这两件事之后，再判断 VMM remap 有没有对应的机制可改。
>
> 原则：先读代码和官方注释，再对照 `memory_stats` / snapshot 测量。不先假设「optimizer 在图外」或「VMM 不行」。

allocator **没有「第几层」这种官方分层**。下面说的「池 / 表」都是同一套 `CUDACachingAllocator` 里的记账结构：

```text
CUDACachingAllocator（每张 GPU 一个 DeviceCachingAllocator）
  ├── default pool：eager 分配用的 Block 空闲表（再按 small/large、stream 细分）
  ├── graph_pools[MempoolId]：capture 时用的另一套 Block 空闲表（graph-private pool）
  └── 每张表里的 Block 落在若干 segment 上
        ├── 普通路径：一次 cudaMalloc 得到一块 segment
        └── expandable_segments：用 CUDA VMM（cuMemCreate / cuMemMap）按页扩展的 segment
```

「表」= 某一套 **Block 空闲表**（`BlockPool`）。default 一套，每个 `MempoolId` 再一套。它们共享同一套 C++ allocator，只是 **空闲块不互相拿去用**。

**default pool** 就是 PyTorch 注释里的 *default pools*：没有 `beginAllocateToPool`、也不在 `torch.cuda.graph(..., pool=...)` 里时，分配记在这里。日常 eager 的参数、Adam、dataloader 输出、`StaticBufferLoader` 的克隆，只要没被显式 diversion 进某个 `MempoolId`，都在这套表上。相对的是 `graph_pools[MempoolId]`：只在 capture（或 Megatron 手动 `beginAllocateCurrentThreadToPool`）期间用。

## 0. 先钉死的术语（调研起点，不是结论）

PyTorch `CUDACachingAllocator` 原文（`Note [Interaction with CUDA graph capture]`）：

- Capture 时 Graph 节点记下的是当时的 **虚拟地址（指针值）**。replay 时必须还能用同一批地址，所以这些地址在 Graph 存活期间不能被别的分配占用。
- Capture 期间的分配走 **graph-private memory pool**（`graph_pools[MempoolId]` 那套 Block 空闲表）。
- **同一套 graph private pool 内部**，capture 期间 malloc/free 和 default pool一样会复用，**不比 default 更浪费**。
- 真正多出来的是：`graph_pools[MempoolId]` 这套空闲表在 capture 过程中达到的 **历史峰值用量（high-water mark）** 会从 default pool里划走。PyTorch 原话是 *reserve its high-water mark of used memory away from the default pools*：峰值用到过的那些地址，只要服务过的 Graph 还活着，就不还给 default pool——**不论这张 Graph 正在 replay 还是空闲**。
- Graph 销毁前，这些地址 **不会 `cudaFree`**。

「high-water mark」是 allocator 用语：一段时间内 **曾经同时占用过的最大量**，不是当前 live tensor 之和。例如 capture 里峰值用了 10 GB，后来 Python 侧只留下 2 GB 输出，graph private pool 仍按 10 GB 占用，default pool用不了这 10 GB。

Megatron 的 `torch.cuda.graph_pool_handle()` / `pool=` / `_cuda_beginAllocateCurrentThreadToPool` 就是在选这个 `MempoolId`。  
`cuda_graph_use_single_mempool` 只决定 **几张 Graph 是否共用同一个 MempoolId**，不改变「峰值用量从 default 划走」这条语义。

`expandable_segments` 也用 CUDA VMM，但解决的是 **segment 怎么向 CUDA 要物理页、怎么按页变长**，默认给 eager 减碎片。它 **不一定** 改变 graph private pool「峰值不还给 default」的规则；capture 期间甚至可能禁止 unmap。所以不能因为「PyTorch 已经用了 VMM」就认为 Graph 的额外 reserved 已经被处理掉。这是 Q3 要单独查的原因。

## 1. 调研问题（按依赖排序）

### Q1. Megatron 三条 impl 各自进哪张 pool？

| `--cuda-graph-impl` | 入口 | pool 怎么来 | warmup 是否进同一个 graph private pool |
| --- | --- | --- | --- |
| `local` | `CudaGraphManager` / `_CudaGraphRunner` | `CudaGraphManager.global_mempool` | 待查：静态 I/O 用 `alloc_tensor_from_graph_mempool`；warmup 本体呢 |
| `transformer_engine` | TE `make_graphed_callables` | 待查 TE | local 的 TE wrapper 在 capture 前后有 `empty_cache` |
| `full_iteration` | `FullCudaGraphWrapper` | `get_graph_pool(use_single_mempool)` | **前 N 步 eager 无 pool=**，capture 才 `pool=` |

必须按 `--cuda-graph-impl` 谈 overhead，不能混着说。

对照代码：

- `megatron/core/transformer/cuda_graphs.py`
- `megatron/core/full_cuda_graph.py`
- `megatron/core/optimizer/optimizer_cuda_graph.py`
- `megatron/core/tensor_parallel/gtp_cuda_graphs.py`（`cuda_graph_pool_allocation`：GRAPHED 链 **warmup 时就进 CG pool**）
- TE `pytorch/graph.py` `make_graphed_callables`

### Q2. 多出来的 reserved memory 记在 default pool 还是 graph private pool？

对 **同一模型、同一并行、开关 Graph** 各跑到稳定 iteration 取样。

对照 PyTorch 2.12.0（`torch/cuda/memory.py`、`c10/cuda/CUDACachingAllocator.cpp`）后的结论：

**`torch.cuda.memory_stats()` 达不到 Q2。**  
它来自 `DeviceStats`，只按 **small_pool / large_pool**（约 1MB 为界的分配尺寸）切开。文档里的 `all` 是这两种尺寸的合计，**不是** default vs graph private pool。graph pool 里的分配也打进同一套 `allocated_bytes` / `reserved_bytes`，没有按 `MempoolId` 分列的 key。

**`torch.cuda.memory_snapshot()` 可以。**  
Python 侧 `mempool_id=None` 会传 C++ 的 `{0,0}`。`DeviceCachingAllocator::snapshot` 在 `{0,0}` 时走 `get_all_blocks()`（default 空闲表 + 所有 `graph_pools` + `active_blocks`），**不是**只看 default。C++ 这里有一行注释写反了（else 分支实际是 default id，却写成 non-default）。非零 `MempoolId` 才只扫对应 `PrivatePool`。

每个 segment 带：

- `segment_pool_id`：C++ 的 `owner_private_pool_id`。`{0,0}` 是 default；否则是 `MempoolId`
- `total_size` / `allocated_size` / `active_size`：这块 segment 向 CUDA 要了多少、其中多少已分给 tensor
- `is_expandable`：是否 expandable_segments（顺带回答 Q3）
- `stream`：用于假说 D

按 `segment_pool_id` 分组求和即可得到 default vs 每个 graph private pool 的 reserved。也可以 `memory_snapshot(mempool_id=handle)` 只取某一个 `MempoolId`（Megatron 的 `graph_pool_handle()`）。

示例：

```python
from collections import defaultdict

segs = torch.cuda.memory_snapshot()  # list of segment dicts
by_pool = defaultdict(lambda: {"reserved": 0, "allocated": 0, "active": 0})
for s in segs:
    pid = tuple(s["segment_pool_id"])  # (0, 0) = default
    by_pool[pid]["reserved"] += s["total_size"]
    by_pool[pid]["allocated"] += s["allocated_size"]
    by_pool[pid]["active"] += s["active_size"]
```

`memory_stats()` 仍有用：看全局 `reserved_bytes.all.current` 和 eager 对照；**拆来源必须用 snapshot。** `_dump_snapshot` 是同一份数据的 pickle，给 pytorch.org/memory_viz 看，字段相同。

不要只看一个总数。还需要对比的时间点：

1. capture **刚结束** vs 稳定 replay 若干 step 之后（看 default 里 warmup 缓存有没有被 `empty_cache` 清掉）
2. 开关 Graph 时 `max_memory_allocated` / `max_memory_reserved`（来自 stats，全局合计）

这里的 **segment** 是 PyTorch `CUDACachingAllocator` 的概念：一次 `cudaMalloc`（或 expandable 路径上一次大块预约）得到的大块，再切成若干 `Block` 给 tensor。caching allocator 还按 **CUDA stream** 给 segment 分组，不同 stream 上的空闲块默认不能互相拿去用，所以多 stream capture 会再抬高 `reserved`。`full_cuda_graph.py` 注释里的 per-stream segment 就是这个意思。

预期对照（待实验证实或证伪）：

| 假说 | 若成立，数字会长这样 |
| --- | --- |
| A. Graph pool 峰值用量从 default 划走 | Graph 开：graph pool reserved 是 **另向 CUDA 要的一截**（约等于 capture 峰值）；default 里参数/Adam 两边都有，对「Graph 比 eager 多」没有贡献。多出来的是 graph pool 这一截，以及 default 里若还留着 warmup 缓存则会再叠一份 |
| B. warmup 双份 | capture 后 default reserved 仍接近 eager 峰值，直到某次 `empty_cache` |
| C. 静态输入副本 | `StaticBufferLoader` 在 capture 前、default pool；和 pool 隔离无关 |
| D. 按 stream 隔离的 segment | 不用 shared capture stream 时 reserved 再抬一截（full-iter 注释已点名） |
| E. 多张 MempoolId | `use_single_mempool=False` 时 train/eval/optimizer 相加 |

**没有 snapshot，不能判断 VMM 是否适用。**

### Q3. graph private pool 的物理后端是 `cudaMalloc` 还是 expandable segment？

allocator 里 Block 可以挂 `ExpandableSegment*`。要查：

- Graph private pool 新向 CUDA 要的大块，会不会走 `cuMemMap` 那条 expandable 路径
- capture 期间是否禁止 `cuMemUnmap`（NVIDIA 文档：expandable 在 capture 中不能 reclaim）
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 开着时，Graph 相对 eager 的额外显存是变大还是变小

这直接决定：若再对 Graph 做 VMM remap，是 **补上 expandable_segments 目前覆盖不到的 Graph pool 行为**，还是和现有 expandable 路径重复、甚至冲突。

### Q4. 空闲 block 在 Graph 存活期间能不能还给 CUDA / default pool？

读 allocator：`release_cached_blocks` / `free_blocks` / `graph_pools_freeable` / `releasePool`。

已知语义（§0）：Graph 活着时 **不 cudaFree** graph private pool 里用过的地址。待确认：

- 该 pool 里 **从未被 Graph 节点记录过指针的** 空闲 block 呢？（第二次 capture 共用 pool 时新 malloc 又 free 的）
- `empty_cache()` 对 graph pool 是 no-op 还是只清 default
- Megatron 何时调用 `empty_cache`：`local` / TE 路径在 `_start_capturing` / `_finish_capturing` 里有调用；**full-iter 的 capture 路径里有没有对应的 `empty_cache`**，需要对照代码确认

### Q5. 回顾原文 VMM 做了什么，以及本调研里最小作用域是什么？

#### 原文在解什么问题

《[如何解决 CUDA Graph 的静态显存开销](https://zhuanlan.zhihu.com/p/2031867129746679499)》（本地摘录 `markdowns/blog/how_to_solve_cuda_graph_memory_overhead.md`，笔记 `notes/cuda/cuda_graph/static_memory.md` §7）：

CUDA Graph capture 记下的是 **指针值**。`cudaMalloc` 把虚拟地址和物理页绑在一起，PyTorch 只能靠 graph-private pool 保证这些地址不被 eager 占用，于是 Graph 活着时，capture 达到过的峰值物理显存 **一直占着**，不能给别的 Graph / 别的分配用。作者把这叫 **静态显存绑定**。

#### 用了 VMM 的哪条性质

用了 VMM 可以实现 **虚拟地址和物理页可以分开管**：

| API | 作用 |
| --- | --- |
| `cuMemAddressReserve` | 先占住一段虚拟地址，不占物理显存 |
| `cuMemCreate` | 单独创建物理块（handle） |
| `cuMemMap` / `cuMemUnmap` | 把物理块绑到 / 从这段虚拟地址上拆下来 |
| `cuMemSetAccess` | 设访问权限 |

核心是：**虚拟地址不变，可以换绑物理页**（`vmm_remap` = 同一 VA 上 unmap + map + setAccess）。Graph 节点里的指针仍然有效，物理页可以在 Graph 空闲时还回共享池。

作者的 zcg 把这套做成替换全局 `CUDACachingAllocator` 的透明 allocator。实现未开源；缺口见 `static_memory.md` §10。

这和 PyTorch `expandable_segments` 同属 VMM API，目标不同：expandable 是 **一段虚拟地址上按页伸长/收缩物理后端**，减少 default pool碎片；原文 zcg 是 **Graph 要的那批虚拟地址保持不变，物理页可在多张 Graph 之间交还**。

#### 和本调研的关系

Q1–Q4 要先确认：Megatron 开 Graph 后多出来的 reserved，是不是就是「graph private pool 的峰值物理页还不回去」。若是，才和原文要解的是同一类问题，才谈 VMM remap。

只有 Q2 显示 **graph pool reserved 明显大于 replay 时仍然 live 的 tensor**，并且这块在非 replay 期间 default pool还在向 CUDA 要新的大块时，才值得考虑用同一条性质（虚拟地址不变、换绑物理页）。

即便如此，约束仍见 `static_memory.md` §10。这里对象收窄成 **这一个 `MempoolId` 对应的那些 segment**，而不是替换全进程 allocator：

- 不替换全局 `CUDACachingAllocator`
- Graph 存活期间虚拟地址不回收
- unmap 与 replay 所在 stream 的 happens-before
- capture 中禁止 unmap
- NCCL / GTP 已 register 的 buffer 排除

原文 VMM remap 对上的是 **graph private pool 里那批被 Graph 记下的虚拟地址**：物理页交还，指针不变。调研的主假说仍是：相对 eager 多出来的 reserved 主要在 **`graph_pools[MempoolId]`**。

Q2 也可能测到差额在 **default pool**（例如 full-iter 的 `StaticBufferLoader` 在 capture 之前就把输入 `clone` 进 CUDA，eager 没有这套常驻副本）。那是另一笔、和 private pool 无关的开销；对那一套地址做「Graph pool 物理页 remap」没有效果。

先看 snapshot 差额在哪套空闲表，再决定 VMM 是否值得做。

## 2. 建议阅读顺序

1. PyTorch `c10/cuda/CUDACachingAllocator.cpp`：`Note [Interaction with CUDA graph capture]`、`PrivatePool`、`beginAllocateToPool`、`releasePool`、expandable + capture  
2. `aten/src/ATen/cuda/CUDAGraph.cpp`：`pool` 参数如何变成 `MempoolId`  
3. NVIDIA [Memory Issues — CUDA Graph Best Practice](https://docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html)  
4. NVIDIA [TE and Megatron CUDA Graphs](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/te-megatron-cuda-graphs.html)  
5. NVIDIA [CUDA Graph Best Practice for PyTorch](https://docs.nvidia.com/dl-cuda-graph/latest/)
6. Megatron `docs/user-guide/features/cuda_graph.md` + 上表三份实现  
7. `docs/api-guide/core/generalized_tensor_parallel.md` 里「Allocate-in-pool at creation」（GTP 已经在 **避免 capture 内分配**）  
8. xLLM `SharedVMMAllocator`：对照「多段虚拟地址共享同一批物理页」，不是调研主线，只作实现参考

## 3. 建议实验（最小集）

同一 job 只改 `--cuda-graph-impl`：

1. `none`
2. 你现在用的 impl（`local` / `te` / `full_iteration`）
3. 若是 full-iter：再扫 `--optimizer-cuda-graph` 开/关、`cuda_graph_use_single_mempool` 开/关

每次记录 capture 结束瞬间和 step 50 的 stats + snapshot。有 GTP 时再加一档：确认 GRAPHED buffer 是否已在 CG pool（文档声称 warmup 已进池）。

## 4. 明确先不做的

- 不实现 zcg、不换全局 allocator  
- 不把「比 eager 多」直接等同于文章里的多 shape `sum(shape)`  
- 不在没看 snapshot 之前否决或批准 VMM

## 5. 当前已核对、仍算「未测」的代码事实

- full-iter 文档：**一张图罩 fwd+bwd，默认不含 optimizer**；optimizer 是另一张图 + 可选同一 MempoolId。  
- GTP：GRAPHED AG/RS 和量化权重 **创建时就进 CG pool**，就是为了 capture 里不再 malloc。  
- full-iter 注释承认 **按 stream 隔离的 segment 会抬 `memory_reserved`**，并用 shared capture stream 压。  
- `debug_cuda_graph_pool_memory*.py` 在注释里被引用，**当前树里没找到文件**，需要的话向 Megatron 要或自己写等价脚本。
