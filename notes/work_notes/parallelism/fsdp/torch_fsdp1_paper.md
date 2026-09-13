# PyTorch FSDP1 论文：*Experiences on Scaling Fully Sharded Data Parallel*

> 原文：[arXiv:2304.11277](https://arxiv.org/html/2304.11277)（v2, 2023-09-12），PVLDB 16(12):3848–3860, 2023  
> markdown 格式：[`markdowns/papers/PyTorch FSDP-Experiences on Scaling Fully Sharded Data Parallel.pdf_by_PaddleOCR-VL-1.6.md`](../../../markdowns/papers/PyTorch%20FSDP-Experiences%20on%20Scaling%20Fully%20Sharded%20Data%20Parallel.pdf_by_PaddleOCR-VL-1.6.md)  
> 作者：Zhao, Gu, Varma, Luo 等（Meta AI）。对应实现是 PyTorch 2.0 beta 的 `FullyShardedDataParallel`。
>
> 这里的 FSDP **就是后来说的 PyTorch FSDP1**，不是 FSDP2，也不是 Megatron-FSDP。
>
> 和本目录其它笔记：
> - 演进总览：[`fsdp_evolution.md`](./fsdp_evolution.md)
> - FSDP1 和 caching allocator / `record_stream`：[CCA 邮单](./torch_fsdp1_cca.md)
> - FSDP1 为什么是包装器 + 扁参数：[第一性原理帖](./torch_fsdp1_first_principles.md)
> - FSDP2 为什么拆掉这篇的核心构造：[`torch_fsdp2_torchtitan.md`](./torch_fsdp2_torchtitan.md)
> - Megatron 怎么吸收：[`mfsdp_v2_design.md`](./mfsdp_v2_design.md)

读完这篇，可以落到：FSDP1 相对 DDP / ZeRO 站在哪、`FlatParameter` 为什么被选中、通信和显存分别怎么压、论文自己承认的坑。后面 FSDP2 骂的那些点，这篇大多写成了优点。

---

## 1. 论文在说什么

大模型训练能力当时还卡在少数团队手里。现成办法各有硬伤：流水线 / 张量并行绑架构或要改模型代码；ZeRO 一类方案往往踩框架内部接口，框架一改就碎。作者要的是 **和 PyTorch Tensor / dispatcher / CUDA caching allocator 一起设计的原生方案**，用法尽量像本地训练。

算法动机来自 DeepSpeed 的 ZeroRedundancyOptimizer，实现重写。做法：

1. 把模型拆成若干 **FSDP unit**（用户函数控制切法）
2. 每个 unit 里的参数 flatten + concat，变成一块 `FlatParameter`，再按 rank 均分
3. 算之前 AllGather 还原完整参数，算完立刻丢掉 peer shard
4. backward 完 ReduceScatter 梯度和参数，优化器状态全程只留 shard

峰值参数显存 ≈ **整模 shard + 最大那个 unit 的完整参数**。一次只物化一个 unit。

小模型上对标 DDP；大模型 DDP 装不下。评测用到 512×80GB A100。PyTorch 2.0 时还是 beta，但已经在生产和研究里跑过。

论文里 **FSDP** = 这套技术，**FullyShardedDataParallel** = Python 包装器。

---

## 2. 三种放大模型的路，FSDP 选哪条

| 路 | 代表 | 卡在哪 |
|---|---|---|
| 复制 | DDP | 参数 + 梯度 + 优化器必须整份塞进一张卡。40GB 上十亿参数就容易 OOM |
| 分区 | Pipeline、Tensor RPC | 模型必须能切成 stage，或改作者代码插远程计算；工业集群多数只吃 SPMD |
| 切参数 | 这篇、ZeRO | 每卡只有一份 shard，本地算不起来，要补通信 |

切完参数有两条补法：

- **通信激活**：永远不物化完整参数。通信插在两个有依赖的计算中间，很难 overlap（除非重排无关计算或跨 iteration）。
- **按需通信参数**：算前把参数 AG 回来。参数通信和**前面的**计算没有数据依赖，可以 overlap。代价是每个 unit 的完整参数必须塞得进一张卡。

FSDP 走第二条。作者认为当时绝大多数大模型够用；哪天真有单个 unit 都装不下，再和第一条拼。

推荐模型 DHEN 的稀疏表走第一条（通信激活），稠密部分走 FSDP。

---

## 3. 一次 iteration 在干什么

六个 layer 切成三个 unit：`[layer0, layer3]`、`[layer1, layer2]`、`[layer4, layer5]`（切法不必须按执行顺序）。以 unit1 为例：

- **Forward**：进 layer1 之前 AG 出 layer1+layer2 的完整参数 → 本地算 → 丢掉刚收集的 peer shard
- **Backward**：回到 layer2 之前再 AG → autograd 算完这两层 → 丢掉 peer shard → ReduceScatter 梯度

全程只有一个 unit 是完整的，其它保持 shard。优化器状态从不 gather。

四个设计压力：

1. **体验**：DDP 能先在目标设备上建完整模型；大模型连 init 都装不下
2. **硬件层次**：机内高带宽岛、机间低带宽、还有 rack/pod
3. **算力利用率**：通信不能把 GPU 晾着
4. **显存规划**：PyTorch caching allocator 在快 CPU + 多 stream 下会碎片化；大家又喜欢把显存用满

对策分别是：deferred init、可配置 sharding factor、overlap + prefetch、rate limiter（最多两个在飞的 AllGather）。

---

## 4. `FlatParameter`：这篇的中心构造

### 4.1 为什么要拍扁

作者先测通信，再倒推出存储格式。两件事决定效率：

1. **输入要均分。** NCCL AllGather / ReduceScatter 要各 rank 输入一样大。PyTorch ProcessGroup 能吃不均分、也能吃 tensor 列表，但要多一次 copy；不均分还会退化成 group Broadcast。实验里 All-Gather Base + 均分最快。
2. **单次要够大。** 总量固定 $2^{30}\approx 1\text{B}$ FP32，AllGather 小于 $33\text{M}$ 元素之后总时间飙。

于是一个 FSDP unit 里所有参数合成一块 1D `FlatParameter`：flatten → concat → 右侧 pad 到能被 sharding factor $F$ 整除 → 切成 $F$ 段，每 rank 一段。padding 最多 $F-1$ 个元素。原参数和梯度都是这块存储上的 view。

收益写得很满：任意 shape 都能切；unshard / shard 布局正好是 AllGather / ReduceScatter 要的，**通信进出都不用 copy**。这就是后来 FSDP2 愿意付 copy 税才能拆掉的东西。

$4\times 3$ 的 `nn.Linear` 切到 16 卡：每卡一个 element，最后一卡拿 padding。

### 4.2 显存–吞吐权衡

模型 $\Psi$ 个元素，拆成 $N$ 块 FlatParameter，大小 $\psi_1,\ldots,\psi_N$。峰值参数显存

$$
O\Big(\sum_i \frac{\psi_i}{F} + \max_i \psi_i\Big)
$$

前一项是常驻 shard（总和固定），后一项是当前物化的那一块。集体通信次数 $O(N)$。unit 切细：峰值低、通信次数多；切粗反过来。用户用 wrap 粒度拧这个旋钮。

### 4.3 和 autograd 怎么接

不绕引擎。forward 前用 autograd 可见的 `torch.split()` / `torch.view()` 把原参数变成 unsharded FlatParameter 的 view。引擎自然按 split 的反向，把各参数 grad 写回对应 offset。FlatParameter 的 grad 定稿后才跑 hook，里面做 ReduceScatter。没用到的参数、多次 forward 再一次 backward，都跟着引擎走。

### 4.4 怎么决定一块里装谁

理想边界对齐执行顺序。构造时只有静态 `nn.Module` 树，作者习惯把 layer / block 写成嵌套模块，参数局部性往往够用。规则：标注过的模块里、还没被内层领走的参数，进同一块 FlatParameter。残差上收到父模块。

他们也试过：先切很碎，跑完第一轮看执行顺序，再按顺序把小块拼回去。

---

## 5. Sharding factor $F$

$F$ = 参数被切到多少个 rank 上。

| $F$ | 名字 | 通信 |
|---|---|---|
| $1$ | 全复制 | 就是 DDP，AllReduce 梯度 |
| $W$（world size） | 全切 | 显存最低；ring 上通信量约 DDP 的 **1.5×** |
| $1 < F < W$ | 混合（HSDP） | 组 $S_i$ 内切，互补组 $R_j$ 内复制 |

混合的梯度：先在每个 $S_i$ 里 ReduceScatter，再在每个 $R_j$ 里 AllReduce。等价于 $\sum_r g_r = \sum_i\sum_{r\in S_i} g_r$。

机内 $G$ 卡、全集群 $W$ 卡时，取 $F=W/G$：AG/RS 留在机内，同 local rank 跨机构成复制组。每卡跨机流量：

| 策略 | 跨机流量（模型大小 $M$） |
|---|---|
| 全复制 | $2M\frac{W-1}{W}$ |
| 全切 | $3M\frac{W-1}{W}$ |
| 混合 | $2M\frac{W-1}{GW}$ |

混合还有一档用途：比 DDP 大一点、又不够吃满全切的中等模型，调 $F$ 就能在显存和吞吐之间毕业式过渡。

---

## 6. 通信怎么 overlap、怎么 prefetch

### 6.1 为什么不能抄 DDP 的 `wait()`

`ProcessGroupNCCL` 有自己的 NCCL stream。异步 collective 返回 `Work`，`Work.wait()` 卡 CPU。集体通信启动前会和**当前 stream**同步。

DDP backward：AllReduce **先于**要 overlap 的计算发出，`wait()` 那套路能叠。FSDP eager forward：不知道下一块 FlatParameter 是谁，AllGather **只能跟在**当前计算后面发。如果还走默认 stream，ProcessGroup 会等当前计算结束才启动 AG，假依赖把 overlap 掐死。

解法：AG 发到**另一条 CUDA stream**，同步对着 stream，不对着 `Work`。最外层 unit 的参数 forward 后故意不释放，backward 开头不用再 AG 一次（图 5 里没有 AG0）。

### 6.2 Backward prefetch

每 rank 一张卡，AG 和 RS 共用一个 process group，集体通信在同一条 NCCL stream 上串行。默认顺序：当前 RS → 下一块 AG。RS 挡住下一个 AG，再挡住下一层反传，两条通信连着暴露在关键路径上。

prefetch：先发下一块 AG，再发当前 RS。eager 里「下一块是谁」用**当轮 forward 的逆序**当 backward 顺序的代理，每 iteration 重录，跨 iteration 动态图也能用。

### 6.3 Forward prefetch

CPU 慢、发不下下一次 forward AG 时用。要求图跨 iteration 静态，按上一轮 forward 顺序，在当前 unit 计算前把下一块 AG 发出去。

### 6.4 梯度累积

- **带通信**：照常 RS，各 rank 存 shard。多 iteration 不清 grad 即可。
- **不带通信**：不跨 rank 减，各 rank 存完整 grad。显存换通信。

---

## 7. Rate limiter：这篇里的显存故事

Caching allocator 在 CPU 上决定用哪块，等不到 GPU kernel 真跑。单 stream 可以按序复用；producer / consumer 两条 stream 没有跨 stream 顺序，CPU 跑太快时 producer 的块不敢回收。块还是 **per-stream** 的，producer 占着的不能给 default stream 上的 activation 用。GPU 其实还有空，allocator 却认为没有，于是一串 `cudaFree` + `cudaMalloc` retry，吞吐掉下去。

FSDP 的 AG 输出（完整 FlatParameter）分在 producer stream，计算用它们在 consumer（默认）stream。CPU 快的时候下一次 AG 分不到能复用的块。

**Rate limiter：故意卡住 CPU，最多两个在飞的 AllGather**——刚好还能 overlap。这就是后来 API 里的 `limit_all_gathers`。FSDP2 笔记写的「FSDP1 用 CPU sync 压峰值」，出处在这里。这篇几乎不谈 `recordStream`。尖刺和「为何必须 CPU sync」见 [dev-discuss 笔记](./torch_fsdp1_cca.md)。

评测里 rate limiter **不是永远赚**：T5-11B 最高约 5×；RegNet 没加速；DeepViT 还多 5%（通信定义关键路径时，推迟 AG 会挡住计算）。判据用 `torch.cuda.memory_stats()['num_alloc_retries']`，不要只看 latency。

---

## 8. 实现层

### 8.1 两条 API

| API | 做法 | 副作用 |
|---|---|---|
| `FullyShardedDataParallel` 包装器 | 换掉子模块 | 结构变、FQN 脏 |
| `fully_shard` 标注 | 挂 forward/backward hook | 树和 FQN 都还在 |

注意：这里的 `fully_shard` **不是** FSDP2 那个。FSDP2 后来沿用了这个名字，语义改成 per-parameter `DTensor`。

### 8.2 初始化三条路

Deferred init：参数放在 fake device 上，记录 init 操作；搬到 GPU 时 replay。理想情况每 rank 只物化自己的 shard，但用户 `init` 可能依赖完整参数，所以还是 **一次一个 unit：搬到 GPU → replay → shard → 下一个**。

跨 unit 的 init 依赖会破：被依赖的参数可能已经 reshard 丢掉了。另外两条：

- 整模在 GPU 上 init（init 比训练省，可能仍装得下），**优化器必须在 FSDP 切完之后建**
- 整模在 CPU 上，按 unit stream 到 GPU 立刻 shard。跨模块依赖安全，但 CPU 带宽差，比 deferred 慢

unit 边界：手写 wrap，或构造时传 `auto_wrap_policy`。

### 8.3 Runtime hook

Forward：包装器覆写 `forward()`；`fully_shard` 用 `register_forward_pre_hook` / `register_forward_hook`。

Backward 三处：

- 每个 unit 的 forward 输出 tensor 上 `register_hook`：激活 grad 出来时、进入该 unit backward 之前插通信
- `queue_callback()`：整个 GraphTask 结束前等未完成通信，避免优化器提前吃 grad
- FlatParameter 的 `AccumulateGrad`：参数 grad 累加完立刻 RS（比 tensor hook 更早，不等输入激活的 grad）

### 8.4 原生混合精度

低精度算、高精度 step；参数 / 梯度通信 / buffer 精度可分开设。一般两份精度会把显存从 $K_{\text{full}}\Psi$ 涨到 $(K_{\text{low}}+K_{\text{full}})\Psi$。FSDP 常驻的是 shard，动态分配的才是完整参数，所以完整那一项从 $K_{\text{full}}\max\psi_i$ 掉到 $K_{\text{low}}\max\psi_i$。cast 按 FlatParameter 在 pre-forward（以及 RAF 时的 pre-backward）做一次，不像 `autocast` 逐 op。集体通信也可走低精度。FP16 用他们自己的 **sharded gradient scaler**（本地 scaler 在分片 grad 上数学不等价）。

---

## 9. 数字

硬件：最多 512×A100 80GB，2 Tb/s RoCE。指标：每卡 TFLOPS、batch latency、peak allocated / active / reserved。

| 实验 | 结果 |
|---|---|
| T5 611M / 2.28B | FSDP ≈ DDP |
| T5 > 2.28B | DDP OOM；FSDP 能跑 11B，开 BF16 TFLOPS 更高 |
| GPT-175B backward prefetch | 约 **18%**，跨集群规模都在 |
| Rate limiter | T5 最高 ~5×；RegNet 无收益；DeepViT −5% |
| DHEN 768B sparse + 550M dense | Full+RAF 显存最低、QPS 低；Hybrid+NRAF 反过来。加卡则每卡 shard 变小、峰值下降 |
| minGPT 175B，bs=1 / 2 | >173 / >186 TFLOPS/GPU ≈ A100 BF16 峰值 312 的 55% / 60%；128→512 近线性。128 卡 bs=2 因 backward 碎片化掉下去（backward 占 iteration 85.56%，正常约 67%，allocator 吃满 80GB） |
| T5-11B，8→512 | 显存都没顶满，但每卡 TFLOPS 仍掉 **7%**：大集群上通信压过计算，叠不满 |

RAF = forward 后丢掉 AG 来的 shard，backward 再 AG；NRAF = 完整参数留到 backward 结束。评测大模型默认 Full + prefetch + rate limiter + activation checkpoint + BF16 + Adam。

---

## 10. 和别人的差别（论文自己的说法）

- **ZeRO / cross-replica sharding**：也能切，但常用 Broadcast/Gather，负载不均；而且改框架内部存储。FSDP 要原生、和核心组件共设计。
- **MiCS**：全局 AllReduce 再在 partition 里切，每卡要扛完整梯度。FSDP 用 AG + RS，一次只物化一层；混合时 AG 世界规模更小，比 MiCS 两跳 AG 更短。AG 在关键路径上，这一点作者很在意。
- 流水线、序列并行、Megatron 3D、Alpa / GSPMD / FlexFlow：有效，但绑结构或要搜索。FSDP 定位是 **DP 轴上的即插替换**，减冗余，不取代其它轴。

---

## 11. 组合并行，以及论文承认的坑

**和流水线：** 每个 stage 包一层 FSDP 功能上能跑。默认全切会让每个 micro-batch 都 AG 一遍。改用 NRAF，stage 参数留在卡上，仍然切梯度和优化器。

**和张量并行：** TP 计算时参数保持切分（单个 submodule 都装不下时必须）。当时的原型：`parallelize_module` + `DTensor` 管一维，FSDP 管另一维。TP 通信挡计算，放机内；FSDP 放机间。

**数学不等价。** 优化器 step 走的是 FlatParameter 切出来的 shard，边界可以切断任意原参数。依赖「某个参数未切时的值」（向量范数）、「张量结构」（近似二阶）或「全体参数上的全局状态」的优化器会坏。要修就得不均分、padding 或加通信。作者把「优化器和切分共设计」写成未解问题——后来 Muon / BlockAtomic 就是冲着这个来的。

**共享参数。** 一块参数不能进两块 FlatParameter，所有使用点都必须已经 unshard。错了就是 storage 丢失或 size mismatch（前面的 unit 已经 reshard）。建议放到 LCA unit，整段使用期间都不切。可能让一块 FlatParameter 活太久。

---

## 12. 读完对照 FSDP2 / Megatron

这篇把 `FlatParameter` 写成正确解：均分、大桶、零拷贝集体通信。FSDP2 RFC 承认通信因此干净，但单参数语义、ckpt、冻/fp8、编译器分组全被绑死，所以改成 per-parameter `DTensor(Shard(0))`，重新付 copy 税。

Rate limiter（最多两个在飞 AG）是 FSDP1 压峰值的办法；FSDP2 改成 event 同步、不用 `recordStream`。这篇正文几乎不提 `recordStream`。

论文里的 `fully_shard` 只是「不换包装器、保 FQN」；FSDP2 同名 API 已经是另一套状态机。

Megatron-FSDP v2 的立场更接近这篇对通信的判断（扁平缓冲少 copy），API 则学 FSDP2。
