> 对照：[bpipe.md](./bpipe.md)、[re_evaluating_bpipe.md](./re_evaluating_bpipe.md)
>
> K3 原文：[Kimi K3: Open Frontier Intelligence](../../../../../markdowns/reports/Kimi%20K3-Open%20Frontier%20Intelliogence.pdf_by_PaddleOCR-VL-1.6.md) §5.2.2「Balancing activations across PP ranks」
>
> Megatron 调度笔记：[1f1b_pipeline_parallel_schedule.md](../1f1b_pipeline_parallel_schedule.md)、[interleaved_1f1b_vpp_schedule.md](../interleaved_1f1b_vpp_schedule.md)
>
> 代码：`/home/cailun/codes/deep_learning/mlsys/megatron_codes/Megatron-LM`

# PP 激活远端均衡：K3、BPIPE 与 Megatron

BPIPE 和 Kimi K3 的「Balancing activations across PP ranks」是**同一类问题、同一类杠杆**：1F1B / 交错 1F1B 里靠前 PP rank 因 warmup 常驻更多激活，前段先 OOM、后段显存空着；不改计算切分，把多余激活远程放到别的 PP rank，反向前再取回。

不能据此断定 K3 实现了 BPIPE。BPIPE 是成对 evictor–acceptor + Algorithm 1 + Belady + pair-adjacent；K3 只写了用 Mooncake Transfer Engine 做 remote-offload，挂在 unified activation manager 上，和 FP8、重算、CPU offload 叠用。

在当前 Megatron-LM 里**做 BPIPE 式远端 GPU 均衡是可行的**，挂点在两条 1F1B schedule 和 `saved_tensors_hooks`，不是 `input_tensors` 那两个 FIFO。现成没有这条路：细粒度 offload 的目的地是 CPU，`--delta-offload-bytes-across-pp-ranks` 只是「后段少往 CPU 扔」。做成 K3 那种可组合 remote-offload，工作量在存储抽象和与 overlap / CUDA Graph 的共存。

---

## K3 这段和 BPIPE 是否同一思路

K3 §5.2.2 原句：交错 1F1B 下激活因 warmup 不均，resident 份数随 PP rank 增大而减少；用 Mooncake 把激活 remote offload 到其他 PP rank，避免 OOM，使各 rank 激活显存均衡。

| | BPIPE | Kimi K3 这一段 |
|---|---|---|
| 要削的不均 | 普通 1F1B 的 \(\mu(s)=p-s\)（附录 A 接到交错，\(\mu_{\mathrm{opt}}=pv+1\)） | 交错 1F1B，同样「rank 越大常驻越少」 |
| 手段 | GPU↔GPU evict/load | remote-offload（Mooncake） |
| 调度 / 放置 | \(s\leftrightarrow p-s-1\)、Algorithm 1、Belady、pair-adjacent | 文中没写 |
| 在系统里的位置 | 整篇论文就这件事 | 内存栈里的一条策略 |

K3 的 unified activation manager：每个 `save_for_backward` 的 tensor 挂可插拔 storage backend；重计算、量化、offload / remote-offload 都是 policy，可按 tensor 组合。K3 里多数激活是 **block-wise FP8 + offload/remote-offload**，element-wise 走重算。Mooncake 是通用 RDMA 搬运栈（出身是推理 KV），不等于 BPIPE 那套时序。

更稳的说法：**同类问题、同类杠杆（后段空闲显当外置缓存）；K3 是工程化的 remote-offload，不是「我们实现了 BPIPE」的声明。** 要对齐实现，还得看扔给哪些 rank、何时 evict/prefetch、是否先量化再传。

BPIPE 附录 A 已经覆盖交错 1F1B，和 K3 用的 schedule 家族对得上；BPIPE 主实验仍是普通 1F1B。

---

## Megatron-LM 里做这件事是否可行

| 目标 | 在这份 Megatron-LM 上 |
|---|---|
| BPIPE 原文：普通 1F1B + 成对 evict/load | **可行**，挂点清楚，工作量中等 |
| BPIPE 附录 A / K3：交错 1F1B（VPP） | **也可做**，按 virtual microbatch / per-chunk stash 重写调度 |
| K3 整段：unified manager + FP8 + Mooncake + 和重算自由组合 | **方向对，但是另一个项目** |

### 已经有的、能用的

**调度是显式时间线，Algorithm 1 的输入 \(C\) 对得上。**

- 普通 1F1B：`megatron/core/pipeline_parallel/schedules.py` 的 `forward_backward_pipelining_without_interleaving()`。warmup 份数 `pp_world_size - pp_rank - 1`，和 \(\mu(s)=p-s\) 同一件事。
- VPP：`forward_backward_pipelining_with_interleaving()`。单位是 `(microbatch_id, model_chunk_id)`，stash 按 chunk 分队列。附录 A 的 \(\mu_{\mathrm{opt}}=pv+1\) 对应这条时间线。

**该搬的不是 P2P 边界那一份，而是 autograd 里 saved 的激活。**

`input_tensors` / `output_tensors` 只是 stage 边界，方便 `backward_step` 对上 autograd；`deallocate_pipeline_outputs` 还会把已发给下游的 `output.data` 扔掉。峰值显存在 `forward_step` 里各层 `save_for_backward` 的 tensor。只 evict 边界 tensor 削不动 Fig. 3 那种 37 GiB 差。

**搬走 / prefetch 的钩子已经有了，目的地是 CPU。**

`megatron/core/pipeline_parallel/fine_grained_activation_offload.py`：`saved_tensors_hooks`，forward 异步 D2H、backward 前 H2D，认 VPP（per-chunk handler、独立 stream）。`--delta-offload-bytes-across-pp-ranks` 的注释：后段 inflight 少，少 offload 也不抬峰值。这是**同一笔不均账的 CPU 版**，不是 BPIPE。

层粒度 `cpu_offloading` 仍和 PP 互斥；细粒度这条已经和 PP / VPP 一起用。两条 schedule 结束时都会 `_reset_activation_offload`。

**通信上可以对非相邻 PP rank 发。**

`P2PCommunicator` 现在只连 `prev/next`，走的是整个 `pp_group`。配对 \(s\leftrightarrow p-s-1\) 可以再开 pair group + 独立 stream，不必改相邻 stage 的 1F1B P2P。

### 要新写的

1. **Remote-GPU backend。** 现成 pool 是 pinned CPU。BPIPE / K3 要对端 GPU 缓冲 + 反向前 load。K3 还要和 FP8、重算叠在同一套 policy 上；Megatron 里量化、重算、offload 是分开的开关，没有 unified storage abstraction。
2. **和计算交错的 evict/load 时刻。** 不能只在 `forward_step` 结束「能扔就扔」。BPIPE 要 warmup 顶到 \(\mu_{\mathrm{opt}}\) 再扔、steady 里 backward 前 load、必要时再 evict 更晚才用的 mb。必须插进两条 schedule 循环，并和 `overlap_p2p_comm`、`combined_1f1b` 排 stream。
3. **VPP 比普通 1F1B 难。** 同一真实 rank 上有的 chunk 在等 forward、有的在等 backward。K3 写的就是 interleaved，对齐 K3 必须走这条。
4. **pair-adjacent 是放置问题。** 默认 `order` 大致 `tp-cp-ep-dp-pp`，优先 TP 机内。配对同节点可能拆开相邻 stage，和「相邻 PP 走 NVLink」可能打架；TP=单机卡数时激活仍走跨机（BPIPE Table 6 有不赚的点）。
5. **没有 Mooncake。** 训练侧用 NCCL / NVSHMEM / `batch_isend_irecv` 就够做原型。Mooncake 不是落地前提。
6. **和现有省显存叠车。** CUDA Graph、`combined_1f1b`（EP A2A overlap）、细粒度 CPU offload、重算、`deallocate_pipeline_outputs` 抢同一批激活和同一条带宽。仓库里已有 offload × A2A overlap 的兼容测试，叠特性要单独验。

---

## 值不值得做

[Re-evaluating BPipe](./re_evaluating_bpipe.md) 在这份代码上更刺：默认 Flash Attention + 重算 + 细粒度 CPU offload 之后，**纯搬激活换更大 mb** 的账可能翻。K3 还愿意做，是因为交错 1F1B + AttnRes 跨层激活 + 万亿 MoE，前段仍可能先爆；他们还先量化再 remote-offload，带宽账和 2023 年 BPIPE 不是同一笔。

若目标是验证这段是否还赚钱：

1. 先在普通 1F1B、关 CUDA Graph / combined 1F1B 上做同步 evict/load 原型（对、不错）。
2. 再异步 + 接到 VPP `schedule_table`。
3. 若要对齐 K3，把 `PipelineOffloadManager` 的 backend 抽成 CPU / remote-PP / quantize，而不是再写一套 hook。实现方案见 [activation_manager_plan.md](./activation_manager_plan.md)。

**一句话：** Megatron-LM 里做「后段 GPU 当外置缓存」可行；调度笔记里的两条 1F1B 是挂载面，最该复用的是 `saved_tensors_hooks`。做成 K3 那种可组合 remote-offload，工作量在存储抽象和与 overlap/graph 的共存，不在「算不算得出配对」。
