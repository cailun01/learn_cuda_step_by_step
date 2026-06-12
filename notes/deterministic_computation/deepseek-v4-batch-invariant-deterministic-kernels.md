# DeepSeek-V4 的 Batch-Invariant 与 Deterministic Kernel

> 来源：`markdowns/papers/DeepSeek-V4_Towards Highly Efficient Million-Token Context Intelligence.pdf_by_PaddleOCR-VL-1.5.md` §3.3 High-Performance Batch-Invariant and Deterministic Kernel Libraries

## 总览

DeepSeek-V4 在训练和推理基础设施中，把 kernel 的目标从“算得快”扩展为三件事同时成立：

1. **高性能**：尽量接近或超过常规高性能 kernel，例如 cuBLAS / split-k / split-KV 路径。
2. **Batch Invariance**：同一个 token 的输出，不因它在 batch 中的位置或 batch 组成变化而产生 bit-level 差异。
3. **Determinism**：训练中重复执行同一路径时，尤其是反向传播中的归约和通信，结果按位一致。

可以把二者区别理解为：

| 概念 | 关注问题 | 典型破坏来源 |
|------|----------|--------------|
| Batch invariance | 同一个 token 换 batch 位置/换 batch 组合后，输出是否仍按位一致 | split-KV、split-k、batch-dependent 调度、不同累加路径 |
| Determinism | 同一输入和同一执行配置下，多次运行是否按位一致 | `atomicAdd`、并发写、非固定顺序 reduction |

DeepSeek-V4 的核心做法不是简单禁用高性能并行策略，而是**重写关键 kernel 的任务划分和归约顺序**：凡是会改变浮点累加顺序的地方，都要显式固定计算路径；凡是性能因此下降的地方，再用双 kernel、buffer 隔离、确定性 reduction 等方式补回来。

---

## 一、Batch Invariance

Batch invariance 的定义是：给定某个 token，它的输出应该只由 token 自身和模型状态决定，而不应该受它在 batch 内的位置、同 batch 中其他样本长度、或者 runtime 调度方式影响。

这对大模型训练和推理很重要：

- 预训练、后训练、推理链路可以按位对齐，方便排查线上线下不一致。
- batch size、packing、sequence length 分布变化时，模型行为不发生微小但不可复现的数值漂移。
- 调试 loss spike 或长上下文异常时，可以排除 batch 调度带来的随机因素。

### 1.1 Attention：不用普通 split-KV，改为双 kernel 策略

#### 问题：split-KV 会破坏 batch invariance

Attention decoding 中，常见高性能做法是 **split-KV**：把同一个 sequence 的 KV 计算切到多个 SM 上并行执行，再把部分结果归约回来。

这能提升负载均衡，但会引入两个问题：

1. **同一个 token 的计算路径可能随 batch 状态变化**  
   batch 内不同 sequence 长度、位置、packing 方式不同，会影响一个 sequence 被拆到哪些 SM、拆成多少片、以及后续归约路径。

2. **浮点加法不满足结合律**  
   即使数学上都是同一组元素求和，`((a + b) + c)` 与 `(a + (b + c))` 的浮点结果也可能不同。split-KV 改变了部分和的形成与合并顺序，因此无法保证 bitwise identical。

所以 DeepSeek-V4 为了 batch invariance，不能直接使用普通 split-KV。

#### 新问题：不用 split-KV 会带来 wave quantization

如果简单改成“一个 sequence 只由一个 SM 计算”，累加路径稳定了，但 GPU 利用率会下降。

原因是 GPU 执行 block/CTA 时通常以一波一波（wave）的形式占满 SM。假设任务数不能整除 SM 数，最后一波只有少量 block 在运行，很多 SM 空闲，这就是论文中提到的 **wave-quantization problem**。

在 decoding 场景中，batch 小、sequence 数少或长度分布不均时，这个问题尤其明显：为了保持确定的单 SM 路径，可能牺牲大量并行度。

#### 方案：dual-kernel batch-invariant decoding

DeepSeek-V4 设计了两个 attention decoding kernel：

| Kernel | 任务划分 | 目的 |
|--------|----------|------|
| Kernel 1 | 一个完整 sequence 的 attention output 在单个 SM 内计算 | 保证满 wave 时高吞吐，并天然固定累加路径 |
| Kernel 2 | 对最后未填满的 wave，允许多个 SM 服务同一个 sequence | 降低尾波 latency，缓解 SM 空闲 |

关键点在第二个 kernel：它虽然使用多个 SM 处理同一个 sequence，但不能退回普通 split-KV 的非固定归约方式。论文强调它会**精心设计计算路径，使第二个 kernel 的累加顺序与第一个 kernel 相同**。

也就是说，多 SM 并行只用于改善尾波性能，最终可观察到的浮点累加顺序仍要模拟单 SM kernel 的顺序，从而保证两个 kernel 输出按位一致。

#### 分布式共享内存的作用

第二个 kernel 使用 thread-block cluster 内的 **distributed shared memory（DSM）** 做跨 SM 高速数据交换。

这在工程上很关键：

- 多个 SM 协作同一个 sequence 时，需要交换 partial state 或中间结果。
- 如果通过 global memory 交换，延迟和带宽成本都较高。
- DSM 提供 cluster 范围内更快的数据共享路径，使“多 SM 协作但保持确定累加路径”的额外开销可控。

最终效果是：大多数满 wave 工作走单 SM 的稳定路径；尾波走多 SM 协作路径降低 latency；两个路径通过相同累加顺序保持 bitwise identity。

### 1.2 Matrix Multiplication：用 DeepGEMM 替代 cuBLAS，并尽量放弃 split-k

#### 问题：cuBLAS 和 split-k 不保证 batch invariance

论文指出传统 cuBLAS 不能满足 DeepSeek-V4 所需的 batch invariance，因此 DeepSeek-V4 用 **DeepGEMM** 端到端替换矩阵乘法路径。

小 batch GEMM 常用 **split-k** 提升性能：把 K 维拆成多段，不同 SM/CTA 分别计算 partial sum，最后再归约成完整输出。

split-k 对小 M/N、大 K 的场景很有用，因为它能把原本不够多的 output tiles 扩展成更多并行任务。但它的问题和 split-KV 类似：

- partial sum 的数量和归约顺序可能依赖 shape、batch size、调度策略。
- 多段 K 的合并顺序不同，会导致浮点舍入路径不同。
- 因此同一个 token 在不同 batch 中可能得到 bit-level 不一致的 GEMM 输出。

#### 方案：大多数场景放弃 split-k

DeepSeek-V4 的策略是：**在大多数场景中放弃 split-k**，避免 K 维拆分后的非固定 partial reduction。

这会带来直接的性能风险：小 batch 时 output tile 数少，不拆 K 就可能无法填满 SM。

论文没有展开这些 GEMM 优化的具体清单，只给出结论：DeepSeek-V4 引入了一组优化，使其矩阵乘实现能在主要场景下匹配甚至超过标准 split-k 性能。

从 batch-invariant 约束看，这些优化必须满足一个原则：

> 可以改变 tiling、调度、pipeline、访存和 epilogue，但不能让同一个输出元素的 K 维累加顺序随 batch 状态变化。

因此，DeepGEMM 在这里承担的不只是“更快的 FP8 GEMM”，还承担了“受控累加路径的 GEMM backend”角色。

---

## 二、Deterministic Kernel

Determinism 关注的是训练路径重跑时是否按位一致。论文指出，非确定性通常来自 **non-deterministic accumulation order**，尤其是反向传播中的 `atomicAdd`。

原因仍然是浮点加法不满足结合律：

```text
不同线程/SM 的到达顺序不固定
        ↓
atomicAdd 的实际累加顺序不固定
        ↓
同一组梯度元素可能形成不同舍入路径
        ↓
结果不按位一致
```

DeepSeek-V4 主要处理了三个位置。

### 2.1 Attention Backward：每个 SM 独立 buffer，再做全局确定性求和

#### 问题

稀疏 attention 的 backward 中，KV token 的梯度会被多个 query/token/tile 贡献。常规实现常用 `atomicAdd` 把不同线程块算出的梯度累加到同一个 KV gradient 地址。

这会导致：

- 不同 SM 的执行完成时间不固定。
- `atomicAdd` 到同一地址的先后顺序不固定。
- 梯度累加结果可能出现 bit-level 差异。

#### 方案

DeepSeek-V4 不让多个 SM 直接 atomic 到同一个最终梯度位置，而是：

1. **为每个 SM 分配独立 accumulation buffer**。  
   每个 SM 把自己的 partial gradient 写到独立区域，避免并发写同一地址。

2. **后续做一次 global deterministic summation**。  
   所有 SM buffer 准备好之后，用固定顺序把它们归约到最终梯度。

这个方案把“不确定的并发 atomic 累加”改成了“两阶段确定性归约”：

```text
原始路径：
SM0/SM1/SM2/... --atomicAdd(顺序不固定)--> dKV

DeepSeek-V4 路径：
SM0 --> buffer[0]
SM1 --> buffer[1]
SM2 --> buffer[2]
...
buffer[0], buffer[1], buffer[2], ... --固定顺序求和--> dKV
```

代价是额外 workspace 和一次确定性 reduction，但换来按位可复现。

### 2.2 MoE Backward：token 顺序预处理 + 跨 rank buffer 隔离

#### 问题

MoE backward 中，expert parallelism 会让多个 rank / SM 同时向某个接收 rank 的 buffer 写数据。非确定性主要来自两个层面：

1. **写入位置协商不固定**：多个发送方同时写入时，谁先拿到位置、谁先落盘可能随调度变化。
2. **累加顺序不固定**：同一 expert 或同一 token 的梯度聚合顺序可能随通信到达顺序变化。

#### 方案

DeepSeek-V4 使用两类约束：

- **单 rank 内 token order preprocessing**  
  在每个 rank 内预先整理 token 顺序，让后续 dispatch/combine/backward 聚合按固定 token order 执行。

- **多 rank 间 buffer isolation**  
  不让多个 rank 直接竞争同一个接收 buffer 的相同区域，而是通过 buffer 隔离固定写入区域和聚合边界。

这样可以同时保证：

- expert parallelism 的 send 结果确定。
- MoE backward 的累加顺序确定。

本质上，这是把“运行时协商写入位置”前移成“计算前确定布局”，减少并发通信对数值路径的影响。

### 2.3 mHC 中的 Matrix Multiplication：保留 split-k，但拆分输出并做确定性 reduction

#### 问题

mHC 中有一个输出维度只有 24 的矩阵乘。这个 shape 非常小，小 batch 下如果完全不用 split-k，GPU 并行度会严重不足。

因此，论文说这里 **被迫使用 split-k**。

但 naive split-k 会导致非确定性：

- K 维被拆成多个 split part。
- 每个 split part 产生 partial output。
- 如果直接 atomic 或用非固定顺序合并 partial output，结果不按位一致。

#### 方案

DeepSeek-V4 的处理是：

1. 每个 split part **单独输出**，不直接写最终结果。
2. 后续启动一个 kernel，按固定顺序对 split parts 做 deterministic reduction。

也就是把 split-k 从：

```text
split_part_0 / split_part_1 / ... --不固定合并--> C
```

改成：

```text
split_part_0 --> C_partial[0]
split_part_1 --> C_partial[1]
...
C_partial[0], C_partial[1], ... --固定顺序 reduction--> C
```

这保留了 split-k 带来的并行度，同时避免 naive split-k 的非确定性归约。

---

## 三、设计模式总结

DeepSeek-V4 这些实现背后有几个共同模式：

| 场景 | 原始高性能做法 | 问题 | DeepSeek-V4 做法 |
|------|----------------|------|------------------|
| Attention decoding | split-KV | 同一 sequence 跨 SM 后归约顺序变化，破坏 batch invariance | 双 kernel；满 wave 单 SM，尾 wave 多 SM，但累加顺序与单 SM 路径一致 |
| GEMM | cuBLAS / split-k | batch-dependent 或 split partial reduction 可能改变累加路径 | DeepGEMM 端到端替换；大多数场景放弃 split-k，并优化非 split-k 性能 |
| Attention backward | `atomicAdd` 累加 KV 梯度 | atomic 到达顺序不固定 | 每 SM 独立 buffer，之后全局固定顺序求和 |
| MoE backward | 多 rank/SM 并发写接收 buffer | 写入位置和累加顺序不固定 | rank 内 token order preprocessing，rank 间 buffer isolation |
| mHC 小 GEMM | split-k | naive split-k reduction 非确定 | split part 单独输出，后续 deterministic reduction |

可以抽象成一条原则：

> 高性能 kernel 可以并行，但数值上可见的 reduction order 必须被固定。

---

## 四、与普通“确定性开关”的区别

很多框架里的 deterministic mode 往往是粗粒度开关：禁用某些非确定性算法，或退回较慢实现。

DeepSeek-V4 的做法更接近系统级 kernel library 设计：

- 不是只要求单个算子确定，而是要求 **pre-training、post-training、inference pipeline bitwise alignment**。
- 不是简单关闭 split-KV/split-k，而是在性能损失明显的地方设计替代路径。
- 不是依赖 atomic 的运气，而是显式引入 workspace、buffer isolation 和 deterministic reduction。
- batch invariance 和 determinism 分开处理：前者关注 batch 变化导致的路径变化，后者关注同一路径重复运行时的并发乱序。

这也是为什么论文强调这些 kernel 对 debugging、stability analysis 和 consistent post-training behavior 有帮助：它们让数值差异不再被 batch 组成和并发调度放大。

---

## 五、工程启示

1. **确定性问题本质上是 reduction order 问题**  
   Attention、GEMM、MoE backward 看似不同，但核心都在于多个 partial result 如何合并。

2. **batch-invariant 比普通 deterministic 更强**  
   普通 deterministic 只要求同一输入同一配置重跑一致；batch-invariant 还要求 token 换 batch 环境后仍一致。

3. **split-k / split-KV 是性能优化，也是数值风险点**  
   它们通过拆分 reduction 维度换取并行度，但只要 partial reduction 顺序不固定，就可能破坏按位一致。

4. **性能补偿要在不改变数值路径的前提下做**  
   DeepSeek-V4 的双 attention kernel 和 mHC split-k deterministic reduction 都是在保留并行度的同时，固定最终累加顺序。

5. **确定性需要全链路设计**  
   只改 forward kernel 不够，反向梯度累加、MoE 通信写入、特殊小 shape GEMM 都需要一起处理，否则训练仍无法按位复现。

