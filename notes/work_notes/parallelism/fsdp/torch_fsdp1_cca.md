# FSDP1 和 CUDACachingAllocator：Jane Xu 那封邮单

> 原文：[dev-discuss *FSDP & CUDACachingAllocator: an outsider newb perspective*](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486)（2023-09，[`@janeyx99`](https://dev-discuss.pytorch.org/u/janeyx99)）  
> 知识从 Alban Desmaison 卸下来，Ke Wen / Andrew Gu 核过 FSDP 指令序，Soumith 侧 Colesbury 核过 allocator。写的是 **PyTorch FSDP1**（当时还没有 FSDP2 落地）。
>
> 帖子 `#5`（[`cirquit`](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/5)，2023-11）是同一问题的复现：T5 会碎、GPT-2 不碎，workaround 是 `expandable_segments=True`。
>
> 和本目录其它笔记：
> - FSDP1 论文（有 rate limiter，几乎不写 `record_stream`）：[`torch_fsdp1_paper.md`](./torch_fsdp1_paper.md)
> - FSDP1 设计拆分（这篇不写 allocator）：[`torch_fsdp1_first_principles.md`](./torch_fsdp1_first_principles.md)
> - FSDP2 为什么改 event 同步：[`torch_fsdp2_torchtitan.md`](./torch_fsdp2_torchtitan.md) §3.5
> - 演进：[`fsdp_evolution.md`](./fsdp_evolution.md)

论文把 rate limiter 写成「卡住 CPU、最多两个在飞 AG」。这封邮单补上论文没写的半边：**峰值尖刺来自 `record_stream`，rate limiter 是 CPU 去猜 allocator 何时 `blockFree`。** FSDP2 提案在文末已经成型。

帖子自己限定：关掉 explicit prefetch，只画 forward，其它细节不管。

---

## 1. 两个糟心事（原文叫 Boo）

Jane 把两处设计别扭标成 **Boo #1 / #2**：口语里喝倒彩，不是术语，也不是某种同步原语。后面还写 *booeyness*，就是「这两件让人倒彩的事」。

### Boo #1：要 overlap，嘴又不能塞太满

FSDP 一层一层来。通信 stream 去 AG 下一层参数，计算 stream 算当前层，叠上才「免费」。理想情况通信永远超前一层，说明 CPU 跑在 GPU 前面——这是性能主题，后面反复出现。

但 FSDP 存在的理由就是参数装不下。prefetch 太猛会 OOM。于是 **rate limit = 同时最多 2 层**，通信最多超前一层。和论文 `limit_all_gathers` / 「at most two inflight AllGathers」是同一旋钮。

完美世界里，上一层算完立刻发下一层 AG。实际上 CPU 收到「上一层完了」之后还要准备下一次 AG，中间空约 **200µs**（后来 Jane 说这是内部 profiler 幻灯片，不是公开链接）。

### Boo #2：profile 上的尖刺

期望的显存曲线是一层完就掉。实际看到尖塔：层结束时用户已经 `del` / `free` 了 Tensor，曲线却还涨一会儿，然后一下子塌下去。

Jane 原话是 *gap between when a free is requested vs when it's completed*：CPU 上的 `free` 和 allocator 把这块标成可复用（`blockFree`）不是同一时刻。中间这段时间里，下一层已经开始 `malloc`，只能去拿新块，所以曲线先涨；等到某次 `malloc` 时 allocator 才发现旧层能回收，才一下子掉下去。后面会写，这段间隔的原因是 `record_stream`。

三个词后面不再混用：

| 词 | 是什么 |
|---|---|
| `free` / `del` | 用户侧删 Tensor |
| `cudaFree()` | 还给 CUDA，会同步设备上**所有** stream |
| `blockFree` | allocator 认为这块能复用（不是真实 API） |

`empty_cache()` 走 `cudaFree()`，贵。碎片严重时，缓存里没有够大的块，allocator 只能先把 reserve 全 `cudaFree` 再 `cudaMalloc`——比直接 `cudaMalloc` 还慢。

---

## 2. Allocator 怎么长到多 stream

**单 stream。** Caching 的意义是不把块立刻还给 CUDA，下次分配少一次 `cudaMalloc`/`cudaFree`。CPU 不必等 GPU 算完再 `cudaFree`，才能跑到 GPU 前面。`del A` **不是**这块立刻能给别人用；分配和 `blockFree` 都算这条 stream 上的「使用」，和 kernel 一样排队。单 stream 里顺序就是安全。

**每条 stream 各自一块缓存池。** 分配时记下这块属于哪条 stream，以后只给同一条复用。别的 stream 来要同样大小的内存，即使卡上还有空闲，allocator 也不会把这块交出去，而是 `cudaFree` 再按请求的那条 stream 重分。默认 PyTorch 只有 default stream，碰不到这条。FSDP 至少还要一条通信 stream，就会碰到。

**跨 stream 没有自动顺序。** Alban 的话：life works by events, you wait for events。`wait()` 卡的是某条 stream 或 CPU。卡 CPU = 不让它跑到前面。

典型事故：A 在 S0 上算完，S1 `wait` 之后用 A，CPU 已经 `del A`。S0 上再分配可能复用 A 的物理内存，S1 上的 `B = A * 3` 读到脏数据。单 stream 的排队不变量跨 stream 不成立。

**`record_stream()` 是英雄，也是尖刺的来源。** 它给 A 的内存加元数据：别的 stream 还在用，就不能 `blockFree`。A 要等到 S1 上那次计算做完。Jane 写：**`record_stream` 是「请求 free 了却不立刻 blockFree」的唯一原因。**

更关键的实现细节：`del` 本身不 `blockFree`。要到**下一次 `malloc`**，allocator 才检查这块能不能复用。所以从 CPU 看，A 何时能回收是 **非确定的**——你不知道下一次分配是复用 A，还是再 `cudaMalloc` 一块（最坏再触发一轮 `cudaFree`）。用户 / CPU 只能猜，最稳的猜法是 CPU sync，性能上最亏。

Natalia Gimel'farb 后来说：`record_stream` 本身不坏。第三方库（通信、数据预处理）在旁路 stream 上造 tensor、交回用户，用户不该自己插同步——这时它是对的，代价就是非确定和尖刺。**FSDP 控制全部路径，不必靠它**；event 可以写在应用代码里。allocator 若在 `blockFree` 时改成 stream 同步，会卡住旁路 stream，不该当默认。

---

## 3. 套回 FSDP1

每层 CPU 指令顺序（Jane + Andrew 核对过）：

1. AllGather 第 i 层
2. 计算 stream wait，等参数齐
3. 算第 i 层
4. `record_stream`，防止 i 的内存被错复用
5. `delete` 第 i 层

通信和计算逻辑上能叠。尖刺：`allgather i+2` 和「第 i 层何时 `blockFree`」谁先谁后是非确定的。AG 若抢在 `blockFree` 前，就新开一块，active 往上跳；后面某个中间结果分配时 allocator 才发现 i 能回收，一下子掉下去。

上面这张图缺了 rate limiter。加上之后：CPU 同步保证第 i 层已经 `blockFree`，才允许 `allgather i+2`。**Forward 上的尖刺被按住了。**

Backward 尖刺还在。Rate limiter 主要盯 FSDP 自己的 collective；autograd 还会往别的 stream 上排队、自己 `malloc`。这些分配同样和非确定的 `blockFree` 抢跑：前面二十次 `malloc` 复用不了 i，active 往上堆，第 21 次 allocator 才醒过来，一次回收。Jane 说细节要问 Andrew / Ke，她的理解是 backward 里不只有 FSDP AG 要对齐。

所以论文评测里 T5 开 rate limiter 能快 5 倍、DeepViT 反而慢，和这封邮单对得上：limiter 是 **CPU sync 换确定回收**。Forward 有效，backward + autograd 不够。

---

## 4. 提案：别再麻烦 CPU

FSDP 组当时已经在说不要 CPU sync。负担从 CPU 挪到通信 stream：

1. 去掉 `record_stream`
2. 去掉 rate limiter 的 CPU sync
3. **把 `del i` 推迟到下一层算完已经排进队列之后**
4. 用 event：`layer i` 后 enqueue `event i`，`del i` 前通信 stream `wait` 这个 event

`del` 必须晚于 `layer i+1` 的计算已经 schedule。否则通信 stream 还没把下一层 AG 发出去就要 busy-wait `event i`，overlap 没了，等于退回单 stream。

CPU 从此不用猜「这块能不能 blockFree」，该排 autograd 还是 FSDP 都接着排。尖刺**不保证**消失：activation checkpoint 等路径上，autograd 自己还会插 `record_stream`，会搅这套「无 record_stream」的假设。

这就是后来 FSDP2 RFC / torchtitan 写的「不用 `recordStream`、event 手动同步、不靠 CPU sync」。2023-09 这封邮单已经把方案写完；11 月的 RFC（#114299）是同一条线。

Will Constable 问：坏的是 `recordStream` 还是 CPU sync？能不能 `recordStream` 只打标、同步仍用 stream-stream？Jane 的回答：两者可拆，CPU 也可以「不管」。但 FSDP 要去掉 CPU sync，最直接的是先去掉引入非确定的 `record_stream`。

---

## 5. 帖子 `#5`：T5 复现，GPT-2 没有

[`cirquit` 回帖](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/5)（2023-11）：

- Jane 写的非确定分配，他们在 **T5 家族**上复现了
- **GPT-2 上看不到**同样的碎片 / 非确定分配
- 两边最大结构差：T5 encoder-decoder，GPT-2 decoder-only；他们不知道为什么 GPT-2 不显形
- 应急：环境变量打开 CUDA caching allocator 的 **`expandable_segments=True`**（当时刚进官方文档），把碎片压下去

这和 FSDP1 论文 §5.3 一致：rate limiter 对 T5 极有效，对其它模型无效甚至有害——T5 这条路径特别容易把 allocator 逼进「先堆后塌」。

后几楼不改主线：200µs 图是内部 slide；有人复现跨 stream `del A` 没炸，Jane 说要在 S0 上再分配一块同样大小的内存，allocator 才会把 A 的块给出去覆盖。另有人问 DeepSpeed ZeRO 双 bucket 切通信是否安全，Andrew 的原则：往预分配 buffer 拷新 grad 之前，default stream 要 wait 上一次 reduction。

---

## 6. 读完对照论文 / FSDP2

| 机制 | FSDP1 论文 | 这封邮单 | FSDP2 |
|---|---|---|---|
| 最多 2 个在飞 AG | 写成 rate limiter | Boo #1，forward 压尖刺 | 不要 CPU sync |
| 峰值飘、尖刺 | 几乎只谈 `cudaMalloc` retry | 根因是 `record_stream` + 「malloc 时才 blockFree」 | event，不用 `record_stream` |
| backward | 评测里 128 卡 bs=2 碎片化 | limiter 管不住 autograd 的 malloc | 分配落点刻意避开 autograd 再插 `record_stream` |

论文 §3.4 停在「producer/consumer 两条 stream，块不能跨 stream 复用」。这封邮单把第三步补上：跨 stream 安全靠 `record_stream`，它把回收时刻变成非确定，CPU 只好 sync。
