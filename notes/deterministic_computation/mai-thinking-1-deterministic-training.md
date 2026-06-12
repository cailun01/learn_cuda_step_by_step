# MAI-Thinking-1 的确定性训练与正确性保障

> 来源：`markdowns/papers/MAI-Thinking-1-Building a Hill-Climbing Machine.pdf_by_PaddleOCR-VL-1.6.md` §2.6.3、§2.8.1–§2.8.3、§6.2

## 总览

MAI-Thinking-1 把 deterministic training 视为一项 **first-class infrastructure property**，不是单个框架开关或单个 kernel 的局部约束。论文给出的目标是：

> 在固定硬件拓扑、模型配置和软件版本下，两个使用相同硬件资源与配置的预训练 run 会产生按位一致的模型。

因此，确定性覆盖的范围包括：

1. 数据进入训练循环的顺序。
2. checkpoint/restart 后所有有状态信息的恢复。
3. GPU kernel 内部 reduction/accumulation 的固定顺序。
4. 网络 collective 的固定拓扑和固定归约顺序。
5. 集群健康、链路稳定和 silent data corruption 防护。
6. golden 配置的 exactness 测试与历史数值变更追踪。

这套设计服务于三个目标：科学复现、开发敏捷性、系统健康调试。代价是可能牺牲一部分 MFU，但 MAI 把这种损失纳入 goodput 指标进行工程权衡。

---

## 一、确定性目标：bitwise reproducibility

MAI 的确定性定义比“loss 大致一致”更严格：对于固定配置，预训练过程要 **bitwise reproducible**。

这意味着：

- loss、gradient norm、weight checksum 等训练指标可以逐步精确对齐。
- checkpoint 之后恢复训练，不应该因为数据顺序、RNG、FP8 scaling history 或 collective 拓扑变化而走向另一条数值路径。
- 如果系统软件、GPU kernel 或数值 recipe 被修改，产生不同结果是允许的，但这类变化必须进入显式历史记录，而不是作为隐性漂移存在。

论文中特别强调，确定性不只是 model-code concern。在 frontier scale 训练中，完整执行基座也必须稳定：坏设备、坏链路、拓扑变化和 silent data corruption 都可能破坏训练正确性。

---

## 二、数据流水线：固定 micro-batch 顺序

### 问题

大规模训练会用异步 dataloader 和 worker prefetch 隐藏 I/O 延迟。异步机制如果不受控，会导致不同 run 或 restart 后 pending batch queue 的内容和顺序不同。

这会直接破坏确定性：

```text
run A: step t 使用 micro-batch X
run B: step t 使用 micro-batch Y
        ↓
forward/backward 输入不同
        ↓
模型权重从这一刻开始分叉
```

### MAI 的做法

对于给定的数据并行 worker 配置，MAI 固定训练 micro-batch 的顺序。即使 worker 异步预取 batch，也要保证 pending batch queue 在多次运行和重启路径中一致。

这说明其 dataloader 设计不仅记录“读到了哪个样本”，还要控制异步队列中已预取但尚未消费的数据边界，否则 restart 后容易出现 off-by-one 或 batch reorder。

---

## 三、Checkpoint：保存所有状态，而不只是权重

### 3.1 完整状态保存

论文明确列出 checkpoint 保存的 stateful data：

| 状态 | 为什么影响确定性 |
|------|------------------|
| Model weights | 当前模型参数本身 |
| Optimizer state | AdamW/momentum 等状态决定后续更新 |
| FP8 scaling history | FP8 delayed scaling 依赖历史 amax，遗漏会改变后续量化尺度 |
| Dataloader progress | 决定 restart 后读到哪个 micro-batch |
| Random-number generators | dropout、stochastic rounding、采样等随机路径需要复现 |

这里比较重要的是 **FP8 scaling history**。MAI 的 FP8 操作使用 1024-step history 的 delayed scaling。如果 checkpoint 只保存当前 scale，而不保存历史窗口，恢复后 FP8 量化尺度可能不同，进而改变 GEMM 输入和梯度。

### 3.2 分布式 checkpoint 与快速恢复

YOLO 使用分布式 checkpoint，并针对大规模训练做了工程优化：

- 基于 PyTorch DCP，但重写 metadata creation 和 serialization 路径，降低 CPU 内存和 GC 压力。
- 预计算并缓存 DCP save plan，避免在 checkpoint critical path 中重复计算。
- 异步 checkpoint：训练进程先把 tensors 从 device 复制到 host，然后由单独 checkpointing process 写入持久存储。
- checkpoint commit 做跨 rank 协调，确保原子提交。
- checkpoint load 时，replicated state 先从 storage 加载一次，再通过 NCCL broadcast，避免存储热点。

这些优化表面上是 fault tolerance 和 goodput，但也服务于确定性：checkpoint 必须频繁、完整、原子且可恢复，否则 restart 可能引入状态缺口。

### 3.3 Restart 后确定性校验

MAI 在快速恢复路径中使用 Ray actors 和 hot standbys 做 in-job restart，减少 pod 重建开销。论文还提到：restart 后会通过对比 recomputed steps 的历史 loss metrics 来验证确定性。

也就是说，restart 不是“恢复成功就继续”，而是要确认重算步与历史轨迹一致。

---

## 四、GPU Kernel：固定浮点累加顺序

### 4.1 核心原因：浮点加法不满足结合律

GPU kernel 中最常见的非确定性来源是 reduction 和 accumulation。浮点加法不满足结合律，所以同一组数只要累加顺序不同，就可能得到不同 bit pattern：

```text
((a + b) + c) 可能不同于 (a + (b + c))
```

因此，MAI 不依赖 unordered GPU atomics。因为 `atomicAdd` 的累加顺序由 scheduler、SM 完成时间和内存系统竞争决定，同一输入多次运行也可能不同。

MAI 的原则是：**所有需要可复现的 accumulation 都按 prescribed order 执行**。

### 4.2 RMSNorm backward：两阶段 tiled reduction

论文给出的第一个例子是 RMSNorm backpropagation。

常规写法可能让多个线程块直接把 partial gradient atomic 到同一输出位置，这会让累加顺序不固定。MAI 改成两阶段：

1. **第一阶段 kernel**：materialize per-tile partial sums。  
   每个 tile 的局部结果写入独立位置，不直接竞争最终输出。

2. **finalization kernel**：按固定顺序 reduce partials。  
   最终归约路径固定，输出可按位复现。

示意：

```text
原始路径：
tile_0 / tile_1 / tile_2 ... --atomicAdd(顺序不固定)--> grad

MAI 路径：
tile_0 --> partial[0]
tile_1 --> partial[1]
tile_2 --> partial[2]
...
partial[0], partial[1], partial[2] ... --固定顺序--> grad
```

这和许多确定性 kernel 的通用模式一致：用额外 workspace 和一个 finalization pass，把不确定并发写改成确定性归约树。

### 4.3 MoE routing top-k：stable sort 避免 tie-breaking 非确定性

第二个例子是 MoE routing 中的 top-k selection。

Top-k 不只涉及“选出分数最高的 k 个 expert”，还涉及分数相同或非常接近时的 tie-breaking。如果使用非稳定排序或并行选择算法，不同 run 中 equal score 的 expert 顺序可能不同。

MAI 的 kernel 使用 **stable sort**，让 tie-breaking 规则固定。这样同一个 token 在同样 router logits 下会路由到同样的 expert 顺序，避免后续 MoE dispatch、Grouped GEMM、combine 和 gradient accumulation 发生分叉。

### 4.4 数值精度 recipe 与确定性

MAI 的训练默认使用混合精度：

- 权重和激活默认 BF16。
- forward GEMM 使用 FP8 E4M3。
- data-gradient 使用 FP8 E5M2。
- weight-gradient 使用 BF16 compute，并做 FP32 gradient accumulation。
- FP8 使用 1024-step delayed scaling。

同时，一些数值敏感位置保留 FP32：

- pre-softmax activations：attention scores、MoE router logits、final output logits。
- MoE combine。
- 从 input embedding 到 output 的 residual stream。
- embedding weights、RMSNorm weights、router weights。
- 主参数、optimizer momentum buffers、AdamW computation。
- data-parallel all-reduce 和 micro-batch gradient accumulation buffers。
- MoE routing 和 final vocabulary weight GEMM。

这些选择不等同于确定性本身，但降低了数值敏感路径上的舍入噪声。对确定性来说，关键是：一旦采用 FP8 delayed scaling、stochastic rounding 或 FP32 accumulation，这些相关历史状态和 RNG 状态都必须进入 checkpoint。

---

## 五、Network Collectives：固定通信归约路径

### 5.1 Collective 也是浮点 reduction

all-reduce、reduce-scatter 等 collective 本质上也是跨 GPU 的浮点归约。即使每个 rank 的本地梯度完全一致，如果通信拓扑或归约树变化，累加顺序也可能变化。

因此，MAI 对通信层也做 deterministic 约束。

### 5.2 禁用 NVLink SHARP

论文明确说 MAI 禁用 **NVLink SHARP**，以确保 collective operations deterministic，代价是性能下降。

SHARP 这类 in-network / fabric-side reduction 能提升通信性能，但可能让归约路径由硬件或 runtime 动态决定。对于追求 bitwise reproducibility 的训练，MAI 选择牺牲部分性能来固定行为。

### 5.3 固定 NCCL topology

MAI 还强制 NCCL topology 在不同 run 之间保持一致，使 rack 内 reduction 总是使用相同 accumulation order。

这点很关键：即使使用同样的 NCCL collective，如果拓扑选择、ring/tree 顺序或 rank placement 变化，浮点归约顺序也会变化。

---

## 六、集群级确定性：执行基座必须稳定

§6.2 把 determinism 放到 training stability 和 goodput 的框架下讨论。MAI 的观点是：在 frontier scale，确定性依赖整个执行基座。

需要处理的问题包括：

- silent data corruption。
- InfiniBand / NVLink link flap 和 link down。
- crashloop、node failure、OOM、pod termination。
- checkpoint stall 和手动 requeue。
- 通信拓扑变化。
- 不健康设备或链路进入训练 job。
- checkpoint/restart 边界上 reduction 和 accumulation 顺序变化。

这些问题有些会直接 crash，有些不会 crash 但会导致 silent goodput loss 或数值路径改变。因此 MAI 把 MFU drop 也当作 production incident：即使训练还在 stepping，只要有效吞吐下降，GPU-hours 就在被低效消耗。

### Goodput 视角

MAI 使用 goodput 作为生产 KPI：

```text
goodput = ideal training duration / actual wall-clock duration
```

实际 wall-clock duration 中的额外开销包括：

- failure 后重启前的时间。
- 从上一个 durable checkpoint 开始的 recomputation。
- startup 和 actor scheduling delay。
- placement perturbation。
- checkpoint progress 被阻塞。
- recovery 后 MFU 降低。

最终 MAI-Base-1 在 8K GB200 GPU 预训练中达到 90.0% goodput。总 overhead 51 小时，其中 recomputation 6.5 小时，non-stepping time 14 小时，MFU drop 18 小时。这个结果说明他们已经把“活下来”做得较好，剩余瓶颈更多转向 checkpoint、网络、内存压力和硬件健康变化带来的效率损失。

---

## 七、Golden 配置与数值变更历史

MAI 还用 deterministic training 来建立 numerical correctness 的信心。

测试系统会追踪一组 **golden model configurations**，并对训练指标做 exactness comparison，包括：

- loss。
- gradient norms。
- weight tensor checksums。

这不意味着任何数值变化都被禁止。升级系统软件、修改 GPU kernel、改变浮点行为时，训练结果发生变化是可以接受的。但变化必须是显式的、可解释的，并进入软件历史。

换句话说，determinism 在这里也是一种工程审计工具：它让“预期数值变化”和“意外数值漂移”可以被区分。

---

## 八、关键要点归纳

| 层面 | MAI 的做法 | 目标 |
|------|------------|------|
| 数据流水线 | 固定 micro-batch 顺序；异步 prefetch 也保持 pending queue 一致 | 输入序列不分叉 |
| Checkpoint | 保存 weights、optimizer、FP8 scaling history、dataloader progress、RNG | restart 后状态完整 |
| RMSNorm backward | per-tile partial sums + finalization kernel 固定顺序归约 | 避免 unordered atomic |
| MoE routing top-k | stable sort | 避免 tie-breaking 非确定性 |
| Mixed precision | FP8 delayed scaling；敏感路径保留 FP32；状态进入 checkpoint | 控制数值敏感路径 |
| Collective | 禁用 NVLink SHARP；固定 NCCL topology | 跨 GPU reduction 顺序固定 |
| Restart | hot standby 快速恢复；recomputed steps 对比历史 loss | 验证恢复路径确定 |
| 集群健康 | 排除坏设备/坏链路，防 SDC，稳定拓扑 | 保证执行基座正确 |
| 测试体系 | golden configs exactness comparison | 追踪预期数值变化 |

---

## 九、工程启示

1. **确定性是全栈属性**  
   只改 GPU kernel 不够。数据顺序、checkpoint 状态、collective 拓扑、restart 行为和硬件健康都会影响 bitwise reproducibility。

2. **atomic 与动态拓扑是主要风险点**  
   unordered GPU atomics 和动态通信归约树都会让浮点累加顺序不固定。MAI 的处理方式是显式 materialize partials，再按固定顺序归约。

3. **FP8 训练必须 checkpoint scaling history**  
   delayed scaling 依赖历史 amax。恢复时如果历史窗口不一致，即使权重相同，后续 FP8 量化路径也可能不同。

4. **determinism 可以帮助定位系统健康问题**  
   当 golden run 不再 exact match 时，问题可能来自 kernel、collective、数据、checkpoint、链路或硬件。按位复现让排查边界更清晰。

5. **确定性与 goodput 是共同优化目标**  
   禁用 SHARP、增加 finalization kernel、保存更多状态都会带来开销。MAI 的策略不是无条件追求峰值 MFU，而是在确定性、恢复能力和实际 goodput 之间做生产级权衡。

