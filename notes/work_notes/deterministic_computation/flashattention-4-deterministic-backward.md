# FlashAttention-4 的 Deterministic Backward

> 来源：`markdowns/papers/FlashAttention-4- Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling.pdf_by_PaddleOCR-VL-1.5.md` §3.2.3、§3.2.4、§3.3、§5.2

## 总览

FlashAttention-4 的确定性计算主要集中在 **attention backward pass**。论文的目标不是把整个 attention 算子简单切到低性能的串行路径，而是在 Blackwell GPU 的新硬件特性上重新组织 backward pipeline，并提供一个性能开销较小的 deterministic execution mode。

核心问题是：

1. backward 中 `dQ` 需要跨 KV block 做 reduction。
2. 普通高性能实现会让多个 CTA 对同一个输出 tile 做 global memory reduction / atomic add。
3. global atomic 的实际累加顺序由调度和完成时间决定，因此会引入非确定性。
4. 在 GQA 场景中，`dK` / `dV` 也会受到跨 CTA reduction 的影响。

FlashAttention-4 的解决路径可以概括为两层：

| 层面 | 作用 |
|------|------|
| 2-CTA backward 重构 | 用 Blackwell 2-CTA MMA + DSMEM 改写 `dQ` 计算，减少 shared memory traffic，并把 global atomic reduction 数量减半 |
| deterministic backward mode | 用 semaphore lock 按预定义顺序串行化 global reductions，保证可复现 |

---

## 一、为什么 backward 会非确定

FlashAttention backward 需要计算：

```text
dV = P^T dO
dP = dO V^T
dS = P * (dP - D)
dQ = dS K
dK = dS^T Q
```

其中 `dQ` 的累加维度跨 KV sequence。FA backward 通常把 KV sequence 切成多个 block，由不同 CTA 处理。这样同一个 `dQ` tile 会收到多个 CTA 的 partial contribution。

如果这些 CTA 直接对 global memory 中的 `dQ` 做 atomic add，就会出现：

```text
CTA_A partial dQ
CTA_B partial dQ
CTA_C partial dQ
        ↓
atomicAdd 到同一 dQ tile，实际顺序不固定
        ↓
浮点舍入路径不固定
        ↓
backward 结果不按位一致
```

这不是数学公式的问题，而是浮点加法不满足结合律：

```text
((a + b) + c) 可能不同于 (a + (b + c))
```

因此，只要多个 CTA 对同一梯度位置的合并顺序不固定，训练就无法 bitwise reproducible。

---

## 二、2-CTA backward：先减少 atomic 数量

### 2.1 Blackwell 的 2-CTA MMA

Blackwell 支持 **2-CTA tensor core MMA mode**：同一个 thread block cluster 内的一对 CTA 协作执行一次 MMA。

这个模式的关键特性：

- 两个 CTA 作为一个更大的 tile 工作。
- accumulator 沿 M 维拆给两个 CTA。
- operand B 沿 N 维拆给两个 CTA，每个 CTA 只需要 staging 一半 B。
- MMA 可以跨 CTA pair 访问 tensor memory。
- kernel 必须以固定 CTA pair 启动，并在整个 kernel 中保持一致的 2-CTA mode。

这个硬件能力主要是为了降低 shared memory 容量和带宽压力，但对 deterministic backward 也有间接帮助：它改变了 `dQ` 的切分方式，让 atomic 次数可以减少。

### 2.2 backward 的 shared memory 瓶颈

FlashAttention-4 backward 每个迭代包含 5 个 MMA：

| MMA | 含义 |
|-----|------|
| `S^T = K Q^T` | 重算 attention score |
| `dP^T = V dO^T` | 反传到 softmax 概率 |
| `dV = P^T dO` | V 梯度 |
| `dS` elementwise | softmax backward |
| `dQ = dS K` | Q 梯度 |
| `dK = dS^T Q` | K 梯度 |

论文的 roofline 分析显示，在典型 `M = N = d = 128` 下，backward 的 shared memory traffic 时间约为 3328 cycles，高于 MMA compute 的 2560 cycles。也就是说，Blackwell 上 backward 主要受 shared memory bandwidth 限制。

2-CTA backward 使用 `M = 256, N = K = 128` 的 MMA tile，让两个 CTA 共同处理一个更大的 tile，从而大致减半 operand B 的 shared memory traffic。

### 2.3 `dQ` 的特殊问题：2-CTA 切 M，不切 reduction 轴

普通 2-CTA MMA 沿 M 维切 output accumulator。但 `dQ = dS K` 的 reduction 轴是 KV block 方向，也就是 `N`。如果直接使用 2-CTA 切分，每个 CTA 仍然需要为自己负责的 rows 拿到完整 reduction 数据。

FlashAttention-4 的做法是：

1. 两个 CTA 位于同一个 thread block cluster。
2. 使用 **distributed shared memory（DSMEM）** 交换一半 `dS` tile。
3. 重新打包 `dS`，使每个 CTA 拥有 `M/2` 行，但持有完整的 `2N` reduction。
4. 每个 CTA 执行形如：

```text
(M/2, 2N) × (2N, d) -> (M/2, d)
```

这样，每个 CTA 只写自己负责的一半 `dQ` tile。

### 2.4 atomic reduction 数量减半

论文指出，`dQ` 这种 decomposition 的额外收益是：**global atomic reductions 数量减半**。

原因是：

- 1-CTA 模式下，每个 CTA 可能写完整 `dQ` tile。
- 2-CTA 模式下，每个 CTA 只写一半 `dQ` tile。
- 因此每轮 inner loop 中需要的 global atomic update 也减少一半。

这并没有彻底消除非确定性，但降低了两件事：

- atomic 的性能成本。
- deterministic mode 中需要串行化的 reduction 数量。

---

## 三、Deterministic backward：用 semaphore lock 固定 global reduction 顺序

### 3.1 非确定性来源

FlashAttention-4 backward kernel 的非确定性来自 **inter-CTA reductions in global memory**：

- 一般场景影响 `dQ`。
- GQA 场景下还会影响 `dK` / `dV`。

当多个 CTA 都要写同一个梯度 tile 时，如果让它们自由 atomic，硬件调度顺序不稳定，结果就不稳定。

### 3.2 标准方案：semaphore lock 串行化

FlashAttention-4 提供 deterministic execution mode，采用标准的 lock-based 方案：用 semaphore lock 串行化 global reductions。

具体逻辑：

```text
for CTA in predefined_order:
    acquire semaphore lock for this output tile
    reduce partial result into global memory
    release lock by incrementing semaphore counter
```

也就是每个写入同一个 `dQ` tile 的 CTA，必须按照预定义顺序拿锁、做 reduction、释放锁。这样同一个 tile 的浮点累加顺序固定，结果可复现。

可以把它看成把原来的：

```text
CTA_A / CTA_B / CTA_C --atomicAdd(顺序不固定)--> dQ
```

改成：

```text
CTA_A -> CTA_B -> CTA_C --固定顺序 reduction--> dQ
```

### 3.3 acquire-release 的代价

lock-based 确定性方案有两个主要性能成本：

1. **memory fence 成本**  
   semaphore write 需要 device-wide visibility。为了保证 acquire-release 语义正确，必须发 memory fence。

2. **CTA 等待成本**  
   如果一个 CTA 要写某个 `dQ` tile，但前序 CTA 还没完成，它必须 stall。

这也是为什么 deterministic backward 不能只靠“加锁”解决。加锁保证正确性，但 naive CTA order 会让许多 CTA 在锁上排队，吞吐下降明显。

---

## 四、调度优化：降低确定性锁等待

### 4.1 batch/head swizzling

论文说一般情况下会在 **head 和 batch 维度做 CTA swizzling** 来减少 stalls。

直观理解：

- 如果很多 CTA 很快同时争抢同一个 `dQ` tile 的锁，等待会很严重。
- swizzle 改变 CTA 的执行线性顺序，让工作在 batch/head/tile 之间更均匀分散。
- 同时也要考虑 L2 cache 容量，避免为了减少锁冲突而破坏 KV/head 数据局部性。

实验图中也专门对比了 non-causal attention 下的 batch/head swizzle 与 naive 策略。

### 4.2 causal masking 下的 SPT schedule

对于 causal masking，tile 的工作量天然不均衡：

- 靠近对角线的 query block 可见 KV 少，mainloop 短。
- 越往后，可见 KV 多，mainloop 长。

如果按普通顺序启动，短任务和长任务交错不当，会导致某些 CTA 在 deterministic lock 上长时间等待。

FlashAttention-4 对 causal deterministic backward 使用特殊顺序：

1. KV blocks 按 **descending order** 启动。
2. query blocks 从 diagonal 开始按 **ascending order** 遍历。
3. `dQ` reductions 按 **descending query block index** 排序。

论文称这个策略为 **shortest-processing-time-first（SPT）schedule**。它的目标是确保没有 CTA 在第一次 `dQ` 写入时就被 stall。

### 4.3 LPT schedule 的关系

在普通 forward/backward scheduling 中，FlashAttention-4 还使用 **longest-processing-time-first（LPT）** 来缓解 causal 或 varlen 的负载不均衡。

LPT 的思路是让长任务先执行，减少尾部 straggler。对于 causal masking，FA4 会：

- batch 作为最外层维度。
- 在 heads 上做 swizzle。
- 将 heads 分段，避免超过 L2 cache。
- 对 mblocks 使用 reverse order。

但在 deterministic backward 的锁等待问题上，论文单独强调了 SPT 顺序，因为此处优化目标不是单纯 makespan，而是让 lock acquisition 的关键路径更顺。

---

## 五、性能结果

论文 §5.2 给出 deterministic backward 的性能结论：

- FlashAttention-4 的 2-CTA backward 在长序列和 causal masking 下有稳定加速。
- deterministic backward 通过 swizzling 和 scheduling 显著快于 naive deterministic 实现。
- 最好情况下，deterministic backward 可以达到 **1-CTA nondeterministic backward 约 75% 的速度**。

这说明确定性模式仍有明显开销，但不是灾难性的串行退化。FA4 的关键是先用 2-CTA 重构减少 atomic 数量，再用 carefully swizzled lock order 降低等待。

---

## 六、与 DeepSeek-V4 / MAI 的对比

| 系统 | 非确定性来源 | 解决方式 |
|------|--------------|----------|
| DeepSeek-V4 Attention Backward | KV 梯度 `atomicAdd` 顺序不固定 | 每 SM 独立 accumulation buffer，再全局确定性求和 |
| MAI RMSNorm Backward | 多 tile partial gradient 归约顺序不固定 | per-tile partial sums + finalization kernel 固定顺序归约 |
| FlashAttention-4 Backward | 多 CTA 对 `dQ` 等 global tile 做 reduction 顺序不固定 | semaphore lock 按预定义顺序串行化 global reductions |

三者都在处理同一个根因：**浮点 reduction order 必须固定**。

差异在于工程取舍：

- DeepSeek-V4 / MAI 更偏向 materialize partial buffers，再启动确定性 reduction。
- FlashAttention-4 面对 attention backward 的高频 global reductions，采用 lock-based serialization，并通过调度优化减少等待。
- FlashAttention-4 还利用 Blackwell 2-CTA MMA 和 DSMEM，把需要串行化的 atomic reduction 数量先减半。

---

## 七、工程启示

1. **确定性 backward 的核心不是 forward softmax，而是梯度归约**  
   FA4 的 deterministic section 主要处理 `dQ`，以及 GQA 下的 `dK` / `dV`，因为这些位置存在跨 CTA global memory reduction。

2. **减少 atomic 数量本身就是确定性优化的前置条件**  
   即使最终仍要用 lock 串行化，atomic/reduction 次数越少，确定性模式的性能损失越小。

3. **加锁保证正确性，调度决定性能**  
   semaphore lock 可以固定顺序，但 naive CTA order 可能导致严重 stall。FA4 的 batch/head swizzle 和 causal SPT schedule 是 deterministic mode 能保持可用性能的关键。

4. **硬件新特性会改变确定性实现方式**  
   Blackwell 的 TMEM、2-CTA MMA、DSMEM 让 FA4 可以重新组织 `dQ` tile 和 pipeline。确定性方案不是独立于硬件的抽象开关，而是与 kernel pipeline 共同设计。

5. **确定性模式适合强化学习训练等需要可复现调试的场景**  
   论文在 introduction 中明确提到 deterministic execution mode 是为了 reproducible training，尤其服务于 reinforcement learning applications。

