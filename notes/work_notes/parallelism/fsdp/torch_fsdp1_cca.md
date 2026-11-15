# FSDP1 和 CUDACachingAllocator：Jane Xu 那封邮单

> 原文：[dev-discuss *FSDP & CUDACachingAllocator: an outsider newb perspective*](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486)（2023-09，[`@janeyx99`](https://dev-discuss.pytorch.org/u/janeyx99)）  
> 全文存档（11 层讨论 + 全部配图）：[`FSDP_CUDACachingAllocator_an_outsider_newb_perspective.md`](../../../../markdowns/blog/FSDP_CUDACachingAllocator_an_outsider_newb_perspective.md)  
> 主要内容来自 Alban Desmaison 的讲解；其中 Ke Wen 和 Andrew Gu 核对了 FSDP 的 CPU 指令顺序，Soumith 一侧的 Colesbury 核对了 allocator 部分。讨论的对象是 **PyTorch FSDP1**，当时 FSDP2 还没有落地。
>
> 帖子 `#5`（[`cirquit`](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/5)，2023-11）复现了同一问题：T5 会出现显存碎片，GPT-2 不会；当时的临时方案是打开 `expandable_segments=True`。
>
> 同目录相关笔记：
> - FSDP1 论文（有 rate limiter，几乎不写 `record_stream`）：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)
> - FSDP1 设计拆分（那份帖子不涉及 allocator）：[`torch_fsdp1_first_principles.md`](./torch_fsdp1_first_principles.md)
> - FSDP2 为什么改用 event 同步：[`torch_fsdp2_torchtitan.md`](./torch_fsdp2_torchtitan.md) §3.5
> - 演进：[`fsdp_evolution.md`](./fsdp_evolution.md)

论文把 rate limiter 描述成「卡住 CPU、最多两个在途的 all-gather」。这封「邮单」（dev-discuss 上那篇邮件列表帖）补上了论文没写的另一半：**显存峰值上的尖刺来自 `record_stream`；rate limiter 的作用是让 CPU 去猜 allocator 什么时候会 `blockFree`。** 帖子结尾已经给出了 FSDP2 方案的雏形。

帖子里限定了讨论范围：关闭 explicit prefetch，只讨论 forward，其余细节不展开。

---

## 1. 两个糟心事（原文叫 Boo）

Jane 把两处别扭的设计标成 **Boo #1 / #2**：「Boo」是口语里的喝倒彩，不是术语，也不是某种同步原语。后文出现的 *booeyness* 指的就是这两件让人喝倒彩的事。

### Boo #1：要 overlap，但嘴不能塞太满

FSDP 一层一层地处理参数：通信 stream 去 all-gather（AG）下一层的参数，计算 stream 处理当前层，两者重叠之后通信看起来就「免费」了。理想情况下通信永远超前一层，说明 CPU 跑在 GPU 前面——这正是性能的来源，后面还会反复出现。

但 FSDP 存在的理由就是单卡装不下全部参数，prefetch 过于激进就会 OOM。于是有了 **rate limit：同时最多保留 2 层**，通信最多超前一层。它和论文里的 `limit_all_gathers`（「at most two inflight AllGathers」）是同一个机制。

理想情况下，上一层算完就立刻发起下一层的 AG。实际上 CPU 收到「上一层结束」的信号之后，还要做一番准备才能发起下一层的 AG，中间会空出约 **200µs**（Jane 后来说明，这个数字出自一份内部 profiler 幻灯片，不是公开链接）。

### Boo #2：profile 上的尖刺

期望的显存曲线是每层算完就下降。实际看到的却是一根根尖塔：层结束时用户已经 `del` / `free` 了 Tensor，曲线却还会继续上涨一会儿，然后突然大幅下降。

Jane 的原话是 *gap between when a free is requested vs when it's completed*：CPU 上的 `free` 和 allocator 把这块标成可复用（`blockFree`）并不在同一时刻。在这段间隔里，下一层已经开始 `malloc`，只能去拿新的块，所以曲线先上涨；等到某次 `malloc` 时 allocator 才发现旧层可以回收，才一下子降下去。后文会说明，这段间隔的根源是 `record_stream`。

下文把三个词区分开，不再混用：

| 词 | 是什么 |
|---|---|
| `free` / `del` | 用户侧删除 Tensor |
| `cudaFree()` | 把内存还给 CUDA，会同步设备上**所有** stream |
| `blockFree` | allocator 认为这块内存可以复用（不是真实 API） |

`empty_cache()` 会调用 `cudaFree()`，代价很高。碎片严重时，缓存里没有足够大的块，allocator 只能先把 reserved 的内存全部 `cudaFree` 再重新 `cudaMalloc`——这比直接 `cudaMalloc` 还慢。

---

## 2. Allocator 如何支持多 stream

**单 stream 的情况。** 缓存的意义在于不把块立刻还给 CUDA，这样下次分配就少一次 `cudaMalloc` / `cudaFree`。CPU 因此不必等 GPU 算完再 `cudaFree`，也就能跑到 GPU 前面。`del A` **并不意味着**这块内存立刻能给别人用：分配和 `blockFree` 都算作这条 stream 上的「使用」，与 kernel 一样按顺序排队。只要只有一条 stream，顺序本身就保证了安全。

**每条 stream 各有自己的缓存池。** 分配时记下这块内存属于哪条 stream，以后只给同一条 stream 复用。别的 stream 来申请同样大小的内存时，即使卡上还有空闲，allocator 也不会把这块交出去，而是先 `cudaFree`，再按请求的那条 stream 重新分配。默认情况下 PyTorch 只有 default stream，不会遇到这条规则；FSDP 至少还要一条通信 stream，就会遇上。

**跨 stream 之间没有自动的先后顺序。** Alban 的说法是：*life works by events, you wait for events*。`wait()` 阻塞的对象要么是某条 stream，要么是 CPU；阻塞 CPU 就等于不让它跑到 GPU 前面。

典型事故：A 在 S0 上算完，S1 在 `wait` 之后要使用 A，而此时 CPU 已经 `del A`。S0 上再分配时可能复用 A 的物理内存，S1 上的 `B = A * 3` 就会读到脏数据。单 stream 下成立的那套排队保证，跨 stream 就不再成立。

**`record_stream()` 既解决了问题，也是尖刺的来源。** 它给 A 的内存加上元数据：只要别的 stream 还在使用，就不能 `blockFree`，A 必须等到 S1 上那次计算完成。Jane 原文写道：**`record_stream` 是「请求了 `free` 却不立刻 `blockFree`」的唯一原因。**

更关键的实现细节是：`del` 本身并不会 `blockFree`。要到**下一次 `malloc`** 时，allocator 才检查这块能否复用。所以从 CPU 的角度看，A 何时能回收是 **非确定的**——你不知道下一次分配会复用 A，还是会再 `cudaMalloc` 一块（最坏再触发一轮 `cudaFree`）。用户或 CPU 只能去猜；最保险的猜法是做 CPU 同步，而这样做的性能代价最大。

Natalia Gimelshein（`@ngimel`）后来补充：`record_stream` 本身并不坏。第三方库（通信、数据预处理）在旁路 stream 上创建 tensor 再交回用户，用户不应该自己插同步——这种场景下它是对的，代价是非确定性和显存尖刺。**FSDP 控制全部路径，不必依赖它**；event 可以直接写在应用代码里。allocator 如果在 `blockFree` 时改成 stream 同步，会卡住旁路 stream，因此不应该作为默认行为。

---

## 3. 回到 FSDP1

每一层涉及的 CPU 指令顺序如下（Jane 和 Andrew 核对过）：

1. all-gather 第 i 层
2. 计算 stream 等待参数就绪
3. 计算第 i 层
4. `record_stream`，防止第 i 层的内存被错误复用
5. `delete` 第 i 层

通信和计算在逻辑上可以重叠。尖刺的来源是：`allgather i+2` 与「第 i 层何时 `blockFree`」的先后顺序不确定。如果 AG 抢在 `blockFree` 之前发生，allocator 只能新开一块内存，活跃显存随之上跳；等到后面某次中间结果分配时，allocator 才发现第 i 层已经可以回收，活跃显存又骤降。

上面这套时序缺了 rate limiter。加上之后：CPU 同步保证第 i 层已经 `blockFree`，才允许发起 `allgather i+2`。**forward 上的尖刺因此被按住。**

backward 上的尖刺依然存在。Rate limiter 主要约束 FSDP 自己的 collective；而 autograd 还会往其他 stream 上排队、自己调用 `malloc`。这些分配同样会和不确定的 `blockFree` 抢时间：前面二十次 `malloc` 都复用不了第 i 层的块，活跃显存一路上堆，直到第 21 次 allocator 才完成一次回收。Jane 说细节需要问 Andrew 和 Ke，她的理解是 backward 里不只有 FSDP 的 AG 需要对齐。

所以，论文评测里「T5 打开 rate limiter 能快 5 倍、DeepViT 反而变慢」和这篇邮单对得上：limiter 用 **CPU 同步换取确定的回收时机**。它在 forward 上有效，到 backward 加 autograd 就不够用了。

---

## 4. 提案：不再依赖 CPU 同步

FSDP 团队当时已经在讨论去掉 CPU 同步，把负担从 CPU 挪到通信 stream 上：

1. 去掉 `record_stream`
2. 去掉 rate limiter 的 CPU 同步
3. **把 `del i` 推迟到下一层的计算已经排进队列之后**
4. 改用 event：在第 i 层之后 enqueue 一个 `event i`，`del i` 之前让通信 stream 等待这个 event

`del` 必须发生在第 `i+1` 层的计算已经提交（schedule）之后。否则通信 stream 还没把下一层的 AG 发出去，就要 busy-wait 等待 `event i`，重叠消失，等于退回单 stream 的行为。

CPU 从此不需要猜「这块能不能 `blockFree`」，无论是 autograd 还是 FSDP 的任务都可以照常排队。但尖刺**并不保证**消失：在 activation checkpoint 等路径上，autograd 自己还会插入 `record_stream`，会破坏这套「不用 `record_stream`」的假设。

这正是后来 FSDP2 的 RFC 与 torchtitan 文档里写的「不用 `recordStream`、改用 event 手动同步、不依赖 CPU 同步」。2023-09 的这篇帖子已经把方案完整写出；11 月的 RFC（#114299）沿的是同一条线。

Will Constable 问：有问题的是 `recordStream` 还是 CPU 同步？能否让 `recordStream` 只做标记，同步仍然交给 stream 之间的等待？Jane 的回答是：两者可以拆开，CPU 也可以选择「不管」。但对 FSDP 来说，要去掉 CPU 同步，最直接的做法是先去掉引入非确定性的 `record_stream`。

---

## 5. 帖子 `#5`：T5 复现，GPT-2 没有出现

[`cirquit` 回帖](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/5)（2023-11）：

- 他们在 **T5 家族**上复现了 Jane 描述的非确定分配
- **GPT-2 上看不到**同样的碎片与非确定分配
- 两者最大的结构差异是：T5 是 encoder-decoder，GPT-2 是 decoder-only；他们没有进一步解释为什么 GPT-2 上不会出现
- 临时方案：通过环境变量打开 CUDA caching allocator 的 **`expandable_segments=True`**（该选项当时刚进官方文档），把碎片压下去

这和 FSDP1 论文 §5.3 一致：rate limiter 对 T5 极有效，对其他模型无效甚至有害——T5 这条路径特别容易把 allocator 逼进「先堆后塌」的状态。

后面几层没有改变主线：200µs 那个链接指向内部 slide；有人尝试复现跨 stream 的 `del A` 却没有触发错误，Jane 的解释是需要在 S0 上再分配一块同样大小的内存，allocator 才会把 A 的块交出去并覆盖它。另有人问 DeepSpeed ZeRO 用两个 bucket 切换通信是否安全，Andrew 给出的原则是：在把新的梯度拷进预分配 buffer 之前，default stream 必须等待上一次 reduction。

---

## 6. 与论文、FSDP2 的对照

| 机制 | FSDP1 论文 | 这封邮单 | FSDP2 |
|---|---|---|---|
| 最多 2 个在途 AG | 写成 rate limiter | Boo #1，在 forward 上压住尖刺 | 不要 CPU 同步 |
| 显存峰值不稳定、有尖刺 | 几乎只谈 `cudaMalloc` retry | 根因是 `record_stream` 加上「`malloc` 时才 `blockFree`」 | 改用 event，不用 `record_stream` |
| backward | 评测里 128 卡 bs=2 出现碎片化 | limiter 管不住 autograd 的 `malloc` | 分配落点刻意避开 autograd 插入 `record_stream` 的位置 |

论文 §3.4 只讲到「producer / consumer 两条 stream，内存块不能跨 stream 复用」。这篇邮单补上了第三步：跨 stream 的安全靠 `record_stream` 维持，而它把回收时机变得非确定，CPU 于是只能同步等待。
