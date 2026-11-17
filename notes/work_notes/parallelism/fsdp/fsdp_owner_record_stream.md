# 掉坑record_stream记录：多CUDA streams时要用 wait_event

https://zhuanlan.zhihu.com/p/2088983670220768453

**1分钟版本** ：CUDA caching allocator 只知道 tensor 是在哪条 stream 上**分配** 的。当 producer stream 分配一个 buffer、consumer stream 读取它时，应保留该 buffer 的 Python 引用，并在 consumer stream 上记录一个 CUDA event。随后，**先** 让 producer stream 对这个事件调用 wait_event，**再** 释放引用。不要一上来就用 Tensor.record_stream：它能保证正确性，但会把 memory reuse 的时机交给 allocator 的 event polling，导致 peak memory 取决于 CPU 比 GPU 超前了多少。

英文版本我发在了[https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/](https://docs.pytorch.org/devlogs/eager/2026-09-29-cross-stream-memory-without-record-stream/)

通信与计算的重叠，本质上就是让两条 CUDA stream 分别作为 producer stream 和 consumer stream。在一个参考 FSDP2 前向过程的简化 pipeline 中，all-gather stream 是 producer stream，负责获取每一层的完整参数；compute stream 是 consumer stream，使用这些参数执行 forward compute。当第 1 层正在计算时，第 2 层的 all-gather 已经在进行，因此通信可以被计算掩盖。

![](https://pic1.zhimg.com/v2-34e72519f3f7694635f92f5f2f6f309c_r.jpg)

producer stream / consumer stream pipeline：AG stream 上的 all-gather 提前执行，与 compute stream 上的 forward compute 重叠

实现这种重叠并不难。但要同时避免 memory 中的数据被破坏，并让 memory usage 保持可预测，就需要多留意一些细节。本文用单 GPU 示例逐一分析几种方案，不涉及 torch.distributed。同样的分析也适用于其他通过 side stream 搬运数据的场景，例如使用独立 H2D/D2H stream 的激活值卸载。

完整的可运行脚本放在文末附录。所有图中，上方的 lane 表示 CUDA stream，下方的 lane 表示 memory block。**颜色标识 kernel 正在读写的 memory block** 。

## CUDA stream、事件与 CUDA caching allocator

CUDA stream 是一个 GPU 工作的先进先出（FIFO）队列。同一条 stream 上的工作按顺序执行，不同 stream 上的工作则可能重叠。下面两个原语用于建立跨 stream 的执行顺序，而且**两者都作用于 GPU 端，不会阻塞 CPU** ：

- `s.wait_stream(other)`：从此刻起加入 s 队列的工作，要等待**当前已经加入**  other 队列的所有工作完成。
- `s.wait_event(e)`：控制粒度更细。从此刻起加入 s 队列的工作，只需等待另一条 stream 执行到 `e = other.record_event()` 所记录的那个时间点。

![](https://pic4.zhimg.com/v2-043d8199eb1d65b62a7908a66725e72b_r.jpg)

`q.wait_stream(p)` 让 stream q 等待 stream p 中已入队的全部工作；`q.wait_event(e)` 只让 q 等待到记录事件 e 的位置

> **先分清两种「事件」。** 本节起会反复出现「事件」，它们都是 **CUDA event**（`torch.cuda.Event`，底层 `cudaEvent_t`），但有两种来源，作用完全不同：
>
> | 谁创建 | 出现在本文哪里 | 起什么作用 | 影响什么 |
> |---|---|---|---|
> | 你自己：`stream.record_event()` | 「修复方案一 / 二」 | 建立跨 stream 的**执行顺序**：让 AG stream 等到 forward 读完 | 只改执行顺序；不阻塞 CPU，不改变回收时机 |
> | allocator：`record_stream` 内部的 `insert_events` | 「常规修复：`record_stream`」 | 判断这块**能否回收**：由后续 `malloc` 轮询 `cudaEventQuery` 决定 | 只改回收时机；不建立 stream 间的顺序 |
>
> 两者的区别正好是这个话题的核心：`record_stream` 只做了第二种（知道「别人用过」），却把「何时能复用」交给轮询；两处修复方案补的则是第一种（自己建立顺序）。后文单独写「事件」时，按上下文判断是哪一种。

[CUDA caching allocator](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/)会为每个 block 记录它是在哪条 stream 上**分配** 的；block 释放后，也只会被交给**同一条 stream 上** 后续的分配请求。当你对一个 tensor 执行 del 时，allocator 的推理是：“allocation stream 上所有访问这个 block 的 kernel，都在 del 之前入队。因此，这条 stream 上之后入队的 kernel 一定在它们之后执行，而这也是唯一有可能再次分配到该 block 的 stream。”这个推理在单条 stream 内成立，却无法说明其他 stream 的情况。allocator**根本不知道另一条 stream 仍在读取这个 block** 。

> **笔记**：上一段把「结论、推理、边界」压缩到同一句话里，尝试分解为三条记账规则、一条排队事实、一个推论：
>
> 1. **归属 stream**：每个 block 记着它是被哪条 stream 分配的。
> 2. **`del` 不等于还给 CUDA**：引用归零只是把 block 标成「可复用」，显存仍留在 allocator 的池子里——否则「交给后续的分配请求」无从谈起（原文隐含，这里点明）。
> 3. **只有归属 stream 能复用它**：别的 stream 来申请同样大小的内存，allocator 会另做一次 `cudaMalloc`，申请新的显存（原文只说了「交给同一条 stream」，这半句是补充）。
> 4. **同一条 stream 是 FIFO 队列**：在同一条 stream 上，凡是读写过这块内存的 kernel，都必然在 del 之前入队（入队时必须持有该 tensor 的引用）。同一条 stream 又是 FIFO，所以 del 之后才入队的 kernel（它们用的是复用这块内存的新 tensor）一定排在这些旧 kernel 之后执行。
> 5. **推论**：跨 stream 时，规则 1、3 只认 allocation stream——除非显式调用 `record_stream`，否则 allocator 只知道这个 block 是在哪条 stream 上分配的，别的 stream 读过它这件事没有任何记录。所以「allocator 根本不知道另一条 stream 仍在读取」是必然结果，而不是它漏做了什么。
>
> 一句话记法：**一块内存只会被它的归属 stream 复用；而这条 stream 的 FIFO 顺序，保证复用这块内存的 kernel 一定排在所有旧访问之后。**

## 问题所在：allocator 只看得见一条 stream

下面是一个 naive pipeline。**producer stream（ag_stream）** 对每一层的参数执行“all-gather”（用 torch.full 模拟），**consumer stream（default stream）** 则执行 matmul。wait_stream 保证 forward compute 在生成其所需参数的 all-gather 之后才开始。

```python
prev_params = all_gather(ag_stream, layer_id=1)

for layer_id in range(2, NUM_LAYERS + 1):
    default.wait_stream(ag_stream)   # fwd L waits for AG L
    result = forward(prev_params, x, layer_id - 1)

    del prev_params   # matmul is still running!

    prev_params = all_gather(ag_stream, layer_id)
```

> **笔记（针对上面的代码块）**：
>
> 1. **两个调用都只是入队。** `all_gather()` 在这里是辅助函数，正文开头交代过它内部用 `torch.full` 分配并填充该层参数（完整实现在文末附录）；`forward()` 里的 matmul 排进 default stream。两者在 CPU 上都是微秒级返回，**GPU 可能一行都还没执行**。
> 2. **`del` 是立即生效的真释放。** GPU kernel 只持有显存裸指针，不持有 Python 引用；引用计数一归零，allocator 就认为这块 block 没人用了，与 GPU 算没算完无关。
> 3. **下一次分配会把同一地址拿回去。** 循环里的 `all_gather(ag_stream, layer_id)` 在 `ag_stream` 上申请同样大小的显存，按前面讲的归属 stream 规则，allocator 会把刚释放的那块（记为 block A）交回来。
> 4. **两个方向只同步了一个。** `default.wait_stream(ag_stream)` 给的是「计算等通信」——参数到齐才开始算；缺的是反方向的「通信等计算」——AG L2 要往 A 里写之前，得先等 fwd L1 读完。
> 5. **于是 A 被反复覆盖。** 文末 demo 里 `NUM_LAYERS=4`，循环只跑 `layer_id=2,3,4` 三次，AG L2/L3/L4 每次都拿到 A；fwd L1 读到的权重从 1.0 变成 2.0/3.0/4.0，这就是后面 `max_diff` 不为零的来源。
>
> 与直觉相反的地方集中在下面几处，逐条对照：
>
> | 直觉上会以为 | 实际上 |
> |---|---|
> | `del prev_params` 要等 matmul 用完才生效 | 立即生效，只把引用计数减到 0；GPU 还在读也照删 |
> | `forward()` 返回时 L1 已经算完 | 只是把 matmul 入队；返回时 GPU 可能一行都没跑 |
> | `wait_stream` 让两条 stream 双向同步 | 只同步了「计算等通信」，反向的「通信等计算」没有 |
> | allocator 知道这块还在被另一条 stream 读 | 它只记 allocation stream，别的 stream 的读不在它的信息里 |
> | `del` 之后下一次分配会另开一块，所以不会覆盖 | 正因为 `del` 了，allocator 才把同一地址原样还回来 |
> | 变量 `prev_params` 还在，内存就还在 | 变量名与显存生命周期脱钩，重绑定或 `del` 就释放 |
> | 一层只占一块参数 buffer，说明内存很省 | 这块 buffer 被反复复用，正是覆盖发生的地方；正确方案固定要 2 块 |
>
> **补一句：释放为什么是“立刻”的。** CPython 用引用计数管理对象——每个对象带一个计数，`del` 或重绑定让它减一，减到 0 就**当场**析构。对 Tensor 来说，析构会释放 storage（若还有别的 view 共享同一 storage，则要等最后一个引用消失），allocator 随即把这块标成可复用。所以释放时刻是确定的：就在那一行，而不是稍后某个时间点——这正是下一行分配能拿回同一块内存的原因。
>
> 反过来，如果 `del` 之后块没被释放，该查的是“谁还拿着它”，而不是怀疑释放机制没生效。常见的持有者是容器（list / dict）、闭包、异常 traceback、autograd graph 里的 saved tensor、同一 storage 的其他 view，以及 notebook 里的 `_`（上一条语句的结果）。`sys.getrefcount(t)` 能看计数（注意它自己的实参也会 +1）。
>
> 一句话：**问题不在于 `del`，而在于 `del` 之后 `ag_stream` 没有等 `compute stream`。** 下面两个修复方案，本质上都是把这条缺失的边补上。

matmul 刚刚**入队** ，CPU 就会执行 del prev_params，远早于 matmul 完成的时间。这个 block 是在 ag_stream 上分配的，所以 allocator 只考虑 ag_stream 上的工作，判断该 block 可以复用，并立即将它交给下一次 all-gather。于是，AG L2 写入 block A，覆盖了第 1 层的参数，而 fwd L1 仍在读取这些参数。AG L3 和 AG L4 也一样，因为没有任何依赖关系要求 ag_stream 等待 compute stream：

![](https://pic1.zhimg.com/v2-fab7e2904b906f081d20e615fb87e444_r.jpg)

错误情况：释放 L1 的引用后，allocator 先后把 block A 交给 AG L2、AG L3 和 AG L4，而 fwd L1 仍在读取它

这并非只存在于理论中的竞态条件。在 H100 上，每次运行都会出现数据损坏：

```
=== BUGGY: no lifetime management ===
trial  0: CORRUPT  max_diff=10876.0  (expected 0)
trial  1: CORRUPT  max_diff=10854.0  (expected 0)
trial  2: CORRUPT  max_diff=10882.0  (expected 0)
[FAIL] 50/50 trials corrupted, at most 1 param blocks per run (4 layers)
```

每个元素的正确值应为 HIDDEN * 1 = 4096。每一个被第 k 层覆盖的权重，都会让结果增加 k - 1。max_diff 超过 2 * 4096，说明 fwd L1 读取到了大量已被 AG L4 覆盖的权重，即读到了 4.0，而不是 1.0；否则不可能出现如此大的差值。

是否发生数据损坏，以及发生的频率，取决于各个 kernel 的执行时序。因此，这类错误可能在某一种 GPU 或模型规模下通过测试，在另一种情况下却失败。不要因为“成功跑过一次”就认为没有问题。

## 常规修复：record_stream，以及为什么我们避免使用它

专门为这个问题设计的 API 是 [Tensor.record_stream](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html)：告诉 allocator，另一条 stream 也使用了这个 tensor。

```py
    result = forward(prev_params, x, layer_id - 1)
    prev_params.record_stream(default)          # "default also used this block"
    del prev_params
    prev_params = all_gather(ag_stream, layer_id)
```

> **完整版本**：与「问题所在」一节的 buggy 代码相比，只多了一行 `record_stream`，其余完全相同：

```python
prev_params = all_gather(ag_stream, layer_id=1)

for layer_id in range(2, NUM_LAYERS + 1):
    default.wait_stream(ag_stream)              # fwd L waits for AG L
    result = forward(prev_params, x, layer_id - 1)
    #################################################
    # 新增：default 也会使用 prev_params 所在 block
    prev_params.record_stream(default)
    #################################################
    del prev_params                             # matmul is still running!

    prev_params = all_gather(ag_stream, layer_id)
```

这个方案能保证正确性（0/50 trials corrupted）。allocator 内部会执行以下操作：

1. [recordStream](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L2667-L2678)将 default 加入该 block 的 stream_uses 集合。
2. 执行 del 时，由于 stream_uses 不为空，该 block[不会被释放](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L2586-L2604)。相反，[insert_events](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L4492-L4508)会在每条被记录的 stream 上记录一个 CUDA event，并暂时保留这个 block，等待事件完成。
3. 通常，只有**之后** 的某次分配通过 [prepare_for_malloc](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L1794-L1811)调用 [process_events](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L4530)，且 cudaEventQuery 返回事件已经完成时，这个 block 才会回到可用池中。

因此，复用时机不再由你在代码中建立的 stream 执行顺序决定，而是取决于**CPU 发起下一次分配请求时，GPU**  **是否恰好已经完成了之前的工作** 。在正常运转的 pipeline 中，CPU 会领先于 GPU 提交工作，因此答案通常是“还没有”：

![](https://pica.zhimg.com/v2-9e9b2aded0664b52b09761793f195176_r.jpg)

record_stream：AG stream 上的每次分配发生时，前一 block 的事件尚未被轮询确认完成，因此每层都分配到一个新的 block

```
=== RECORD_STREAM: correct, allocator polls events ===
[PASS] 0/50 trials corrupted, at most 4 param blocks per run (4 layers)
```

四层，四个 block。CPU 在 fwd L1 完成之前就已经提交了全部四次 all-gather，因此每次分配时，前一个 block 对应的事件都尚未完成，只能另外分配一个新的 block。存活 buffer 的数量上限由 **CPU 超前了多少** 决定，而不是由你设计的双 buffer pipeline 决定。这会带来三个实际问题：

- **peak memory 不确定。**  CPU 速度、kernel 时序，以及其他会改变这场竞速的因素，都会影响 peak memory。FSDP1 [通过 record_stream](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/torch/distributed/fsdp/_flat_param.py#L1828-L1832)释放未分片参数，并提供一个 CPU 端的[“rate limiter”](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/torch/distributed/fsdp/fully_sharded_data_parallel.py#L351-L360)来限制 memory 增长：limit_all_gathers=True，默认开启。它通过阻塞 CPU 线程，把 all-gather 后参数的 memory usage 限制在两个 FSDP 实例所需的范围内。
- **在 memory pressure 下会发生隐式同步。**  等待事件完成的 block 无法复用，所以缓存中可用的 memory 会更快耗尽。如果没有合适的 cached block，并且 cudaMalloc 失败，allocator 的 OOM 重试路径会调用 [release_cached_blocks](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/c10/cuda/CUDACachingAllocator.cpp#L4210-L4220)。该函数会通过 cudaEventSynchronize，在 CPU 上等待**所有** 尚未完成的 record_stream 事件，之后才能回收这些 block。
- **很容易漏记某条 stream。**  正确性依赖于记录所有 consumer stream，但漏掉一条时，代码并不会给出任何提示。

[record_stream 的文档字符串](https://github.com/pytorch/pytorch/blob/1a0b56b882d23423ac97d2799f6c4c6fd2957836/torch/_tensor_docs.py#L3994-L4005)也说明了这一点，并指出了替代方案：

即使不使用 record_stream，也可以安全地使用在 side stream 上分配的 tensor；但必须手动确保：在释放 tensor 之前，所有非 creation stream 对该 tensor 的使用，都已通过同步依赖关联回 creation stream。

record_stream 仍有适用场景：例如不常执行的路径中的一次性交接，或者某个库需要把在 side stream 上创建的 tensor 返回给调用方，而不希望调用方操心 stream 的细节。但对于 lifetime 完全由你掌控、持续运转的 pipeline，最好自行建立返回 creation stream 的同步依赖。下面两节介绍具体做法。

## 修复方案一：用 wait_event 暂停 producer stream

“同步回 creation stream”最直接的做法，是在 forward compute 之后记录一个事件，并要求 ag_stream 在该 block 能够再次被分配出去之前，先等待这个事件：

```py
    result = forward(prev_params, x, layer_id - 1)
    fwd_done = default.record_event()

    ag_stream.wait_event(fwd_done)  # 1. order ag_stream after fwd
    del prev_params                 # 2. only then release the block
    prev_params = all_gather(ag_stream, layer_id)
```

> **完整版本**：与「问题所在」一节的 buggy 代码相比，这里只在 `del` 之前插了两行——
> `default.record_event()` 在 consumer 上记一个点（“fwd L 读到这里”），
> `ag_stream.wait_event(fwd_done)` 让 allocation stream 的后续工作等这个点。其余代码一字未改：

```python
prev_params = all_gather(ag_stream, layer_id=1)

for layer_id in range(2, NUM_LAYERS + 1):
    default.wait_stream(ag_stream)              # fwd L waits for AG L
    result = forward(prev_params, x, layer_id - 1)
    #################################################
    # 新增：在 consumer 上记一个点
    fwd_done = default.record_event()
    # 新增：复用之前先等这个点。
    # 一定要在 del 语句之前，不能放 del 后面
    ag_stream.wait_event(fwd_done)
    #################################################
    del prev_params         # matmul is still running!

    prev_params = all_gather(ag_stream, layer_id)
```

这个方案既正确，也只使用一个 block。在 CPU 端，下一次 all-gather 会立即拿到相同的地址。这没有问题：它的 kernel 排在 wait_event 之后，所以在 fwd L1 完成之前不能写入。但这也让整个 pipeline 串行化了。AG L2 必须等到 fwd L1 完成后才能开始，因此 compute stream 每次都得空等对应的 all-gather：

![](https://pica.zhimg.com/v2-0e9a0364821c1cc62fdd72bb14aa383a_r.jpg)

暂停 producer stream：AG stream 在复用唯一的 block 之前等待每次 forward compute 完成，导致 all-gather 与 forward compute 串行执行。

**必须保持的 invariant。**  所有可能分配到这个 block 的请求，都发生在该 block 的 allocation stream 上。因此，只要保证**在释放 block 之前，先把**  **wait_event**  **加入 allocation stream 的队列** ，就足够了。一定要把 wait_event 放在 del **之前** ，而不是之后。如果先 del，任何插入这两步之间的分配请求——来自 hook、其他模块或其他库——都有可能拿到这个 block，而它提交的 kernel 不会受“等待 consumer stream 完成”这一依赖关系约束。

> **笔记：四个 stream 名字，其实说的是两件事**
>
> 这一节前后出现了 creation stream、allocation stream、producer stream、compute stream，容易混在一起。落到这个 demo 的代码上，它们只有两条物理 stream：
>
> | 名字 | 属于哪套说法 | 在本 demo 里指谁 |
> |---|---|---|
> | creation stream | `record_stream` 文档的用语（“sync back to the creation stream”） | `ag_stream` |
> | allocation stream | allocator 内部的叫法（每个 block 记着自己在哪条 stream 上分配） | `ag_stream`（同一条） |
> | producer stream | 数据流视角：谁往里写 | `ag_stream`（all-gather 写参数） |
> | consumer stream / compute stream | 数据流视角：谁读它 | `default`（matmul 读参数） |
>
> 两组词回答的是两个不同问题，不要混：
>
> - **allocation / creation stream** 回答「这块内存归哪条 stream」——只有这条 stream 的后续分配才可能复用它，所以 `wait_event` 必须加到**这条** stream 的队列里。上面那条 invariant 之所以用 allocation stream 的说法，正是这个原因。
> - **producer / consumer** 回答「数据往哪流」——决定谁等谁：consumer 读完之后，producer 才能覆盖。
>
> 在这个 demo 里两者恰好重合（分配在 `ag_stream`，写也在 `ag_stream`），但 FSDP2 的 forward 就不重合：参数缓冲分配在 **copy-in stream** 上，all-gather 在 **all-gather stream** 上原地进行，copy-out 在 **compute stream** 上完成。所以原文后面特意写了一句「copy-in stream as the allocation stream」——判断能否复用，看的是**分配**那条 stream，而不是执行 all-gather 的那条。
>
> 判别法：读到任何一个 stream 名字，先问「这块内存是谁分配的」（决定 wait 加在哪条 stream 上），再问「谁写、谁读」（决定 wait 的方向）。

## 修复方案二（推荐）：保留引用，延后 wait_event

要保留通信与计算的重叠，就不要在刚刚**提交完** 第 1 层 forward compute 时释放它的 block，而是保留一个 Python 引用。只要引用仍然存活，allocator 就无法回收这个 block，因此 AG L2 会拿到**另一个 block** 并立即开始执行。再过一步才释放 L1 的 block，同样要先调用 wait_event：

```py
keepalive, keepalive_event = None, None
prev_params = all_gather(ag_stream, layer_id=1)

for layer_id in range(2, NUM_LAYERS + 1):
    if keepalive is not None:
        ag_stream.wait_event(keepalive_event)   # 1. order ag_stream after fwd
        del keepalive                           # 2. only then release the block

    default.wait_stream(ag_stream)
    result = forward(prev_params, x, layer_id - 1)
    fwd_done = default.record_event()

    keepalive, keepalive_event = prev_params, fwd_done   # don't free yet
    prev_params = all_gather(ag_stream, layer_id)        # gets a different block
```

> **笔记：`record_event()` 和 `wait_event()` 功能回顾**
>
> 直接套用本文第一节（`## CUDA stream、事件与 CUDA caching allocator`）里的定义：
>
> - `default.record_event()`：在 default 队列的**当前位置**记录一个 event，并返回这个 event 对象。它标记的是 `default` 执行到的一个时间点——本文第一节 `wait_event` 定义中写的 `e = other.record_event()`，产生的就是这个 `e`。在这段代码里，它紧跟 `forward(prev_params, x, layer_id - 1)`，所以标记的位置是「第 `layer_id - 1` 层的 forward 被加入 default 队列之后」。下一轮循环时，这个 event 以 `keepalive_event` 的身份交给 `wait_event` 使用，等的也正是这一层。
> - `ag_stream.wait_event(keepalive_event)`：本文第一节的定义是「从此刻起加入 s 队列的工作，只需等待另一条 stream 执行到 e = other.record_event() 所记录的那个时间点」。把 `s` 换成 `ag_stream` 就是这里的情形：之后加入 `ag_stream` 队列的工作（包括下一次 all-gather 的写入）要等到 `keepalive_event` 所记录的那一层 forward 执行完；而在此之前已经加入队列的 all-gather 不受影响。
>
> 两点容易混的：
>
> 1. 两个调用都**不阻塞 CPU**——本文第一节那句是「两者都作用于 GPU 端，不会阻塞 CPU」，它们只是往队列里追加顺序约束。
> 2. `wait_event` **不负责释放内存**。它约束的是「之后加入 `ag_stream` 队列的工作什么时候可以开始」；块什么时候能被复用，由 `del` 决定。

> **笔记：上述代码在做什么**
>
> 相对上一节，多出的两个变量各有分工：
>
> - `keepalive`：上一轮参数的引用。只要它活着，allocator 就不能回收那块 block；
> - `keepalive_event`：上一轮 forward 在 compute stream 上记的 event，表示“那一层的读已经入队到这里”。
>
> 一次迭代的四步：
>
> 1. 开头处理**上一轮**暂存的块：`keepalive`是`prev_params`的引用。先 `ag_stream.wait_event(keepalive_event)` 排一个等待，再 `del keepalive` 把它交回池子——**释放是 `del` 干的**，`wait_event` 只负责让「复用它」的那次写入排在 `keepalive_event` 所记录的那一层 forward 读完之后；
> 2. `forward(...)` 读当前块，并在 compute stream 上记一个新的 event；
> 3. 把当前块连同它的 event 存进 `keepalive`（先不释放）；
> 4. 申请下一层参数——第 3 步还引用着当前块，所以只能拿到**另一块**，all-gather 因此能立刻开跑。
>
> 三轮走下来，两块缓冲乒乓：
>
> | 迭代 | ① 开头处理 | ② forward 读 | ④ 申请拿到 | ③ 暂存 |
> |---|---|---|---|---|
> | `layer_id=2` | 无（`keepalive` 为空） | A | A 仍被引用 → **新块 B** | A + E1 |
> | `layer_id=3` | `wait(E1)` → `del A` | B | A 已空闲 → **复用 A** | B + E2 |
> | `layer_id=4` | `wait(E2)` → `del B` | A | B 已空闲 → **复用 B** | A + E3 |
>
> 为什么复用是安全的：`wait_event` 只是入队，`del` 才让块立刻可被分配——所以第 ④ 步在 CPU 侧马上拿到 A，但**写 A 的 kernel 排在 wait 之后**。一句话：**分配可以提前发生，写入不能提前发生**。
>
> 和方案一的差别：方案一是“释放前就等”，AG 被串行化；方案二是“先让块可复用，只把等待提前入队”，AG 不必等 forward，代价是固定多一块 buffer。

![](https://pic4.zhimg.com/v2-ac44e58658d2dddf8a7ac678fe9238a1_r.jpg)

保留引用：持有 L1 的引用让 AG L2 使用第二个 block；AG stream 直到即将复用 block A 时，才等待 fwd_done

只有在准备把 block A 复用于 AG L3 之前，producer stream 才会等待；而到了这个时候，fwd L1 通常已经完成或接近完成。compute stream 从不会因为 buffer 复用而等待，它只等待自己真正需要的 all-gather。只要每次 all-gather 的耗时都短于 forward compute，这个等待就能被掩盖。代价既明确又固定：**额外一个**  **buffer，换来通信与计算的重叠** 。两个 block 交替使用：

```
=== PIPELINED: keep ref + wait_event ===
[PASS] 0/50 trials corrupted, at most 2 param blocks per run (4 layers)
```

这个模式也可以推广到更深的 pipeline：如果允许同时有 N 个 buffer 处于使用中，就在队列里保留 N 个引用，并对最早的那个引用执行“先等待、后释放”。memory bound 由你选定的数量决定，不再取决于 CPU 提交工作时超前了多少。

| 方案                            | 正确性 | producer stream 与 consumer stream 能否重叠 | 参数 block 数量（4 层示例，每次运行的最大值） | block 复用时机由谁决定         |
| ----------------------------- | --- | -------------------------------------- | --------------------------- | ---------------------- |
| 不做 lifetime management        | ✗   | ✓                                      | 1                           | 没有约束，存在竞态              |
| record_stream                 | ✓   | ✓                                      | 4，随 CPU 超前程度增长              | allocator 在后续分配时轮询事件   |
| 暂停 producer stream：wait_event | ✓   | ✗                                      | 1                           | stream 上的执行顺序          |
| 保留引用 + wait_event             | ✓   | ✓                                      | 2，由设计固定                     | stream 上的执行顺序 + 你持有的引用 |

## 检查清单

当 buffer 跨 stream 使用时：

1. **明确 allocation stream。** 只有这条 stream 上的后续分配才能复用该 block，因此也只有这条 stream 需要建立执行顺序约束。
2. consumer stream 最后一次使用 buffer 后，**在 consumer stream 上记录一个事件** 。
3. **保留一个 Python 引用** （keepalive），你希望 producer stream 继续向前推进多久，就将引用保留多久。
4. **先在 allocation stream 上调用**  **wait_event，再执行**  **del** ，顺序不能颠倒。
5. **决定允许多少个 buffer 同时在途。** 一个意味着停下来等待，两个意味着乒乓交替，N 个意味着使用队列。明确指定这个数量，不要让它成为 CPU 提前提交工作的副作用。

## 附录：demo script

cross_stream_demo.py（单 GPU，不使用 torch.distributed）

```python
"""
跨 CUDA stream 的 producer stream / consumer stream pipeline——单 GPU 演示。

模拟 FSDP2 的 all-gather → 前向传播 pipeline：producer stream
"获取"每一层的参数，同时 consumer stream 使用上一层的参数
执行 forward compute（matmul）。

运行：python cross_stream_demo.py
要求：1 张 CUDA GPU。
"""
import torch

HIDDEN = 4096
BATCH = 4096
PARAM_SIZE = HIDDEN * HIDDEN  # 16M 个浮点数 = 64 MB
NUM_LAYERS = 4


# 记录每次 all-gather 输出的地址，用于统计一次运行用了多少个不同的 block
param_ptrs: list[int] = []


def all_gather(stream: torch.cuda.Stream, layer_id: int) -> torch.Tensor:
    """模拟 AG：在 `stream` 上分配并填充参数 buffer。"""
    with torch.profiler.record_function(f"AG L{layer_id}"):
        with torch.cuda.stream(stream):
            params = torch.full((PARAM_SIZE,), float(layer_id), device="cuda")
    param_ptrs.append(params.data_ptr())
    return params


def forward(params: torch.Tensor, x: torch.Tensor, layer_id: int) -> torch.Tensor:
    """模拟前向传播：与该层的权重矩阵进行 matmul。"""
    with torch.profiler.record_function(f"fwd L{layer_id}"):
        weight = params.view(HIDDEN, HIDDEN)
        return x @ weight


def check_results(results: list[tuple[torch.Tensor, int]]) -> float:
    max_diff = 0.0
    for result, layer_id in results:
        expected = float(HIDDEN) * layer_id
        max_diff = max(max_diff, (result - expected).abs().max().item())
    return max_diff


# ---------------------------------------------------------------------------
# 错误版本：不做 lifetime management
# ---------------------------------------------------------------------------

def buggy(x: torch.Tensor) -> float:
    ag_stream = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    results = []

    # 预取 L1
    prev_params = all_gather(ag_stream, layer_id=1)

    for layer_id in range(2, NUM_LAYERS + 1):
        # 执行上一层的前向传播（仅入队，不进行 CPU 同步）
        default.wait_stream(ag_stream)
        result = forward(prev_params, x, layer_id - 1)
        results.append((result, layer_id - 1))

        # 释放上一层参数——matmul 仍在 GPU 上运行
        del prev_params

        # 预取下一层——可能在 matmul 仍读取该 block 时复用已释放的 block
        prev_params = all_gather(ag_stream, layer_id)

    # 最后一层
    default.wait_stream(ag_stream)
    result = forward(prev_params, x, NUM_LAYERS)
    results.append((result, NUM_LAYERS))
    del prev_params

    torch.cuda.synchronize()
    return check_results(results)


# ---------------------------------------------------------------------------
# 停顿版本：producer stream 在每次复用 block 前，先等待对应的前向传播完成
# ---------------------------------------------------------------------------

def stall_producer(x: torch.Tensor) -> float:
    ag_stream = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    results = []

    prev_params = all_gather(ag_stream, layer_id=1)

    for layer_id in range(2, NUM_LAYERS + 1):
        default.wait_stream(ag_stream)
        result = forward(prev_params, x, layer_id - 1)
        fwd_done = default.record_event()
        results.append((result, layer_id - 1))

        # 停顿：AG 等待前向传播完成后，才能复用 block
        ag_stream.wait_event(fwd_done)
        del prev_params
        prev_params = all_gather(ag_stream, layer_id)

    default.wait_stream(ag_stream)
    result = forward(prev_params, x, NUM_LAYERS)
    fwd_done = default.record_event()
    results.append((result, NUM_LAYERS))
    ag_stream.wait_event(fwd_done)
    del prev_params

    torch.cuda.synchronize()
    return check_results(results)


# ---------------------------------------------------------------------------
# 保留引用版本：保留 Python 引用，并在 del 之前调用 wait_event
# ---------------------------------------------------------------------------

def keep_ref(x: torch.Tensor) -> float:
    ag_stream = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    results = []
    keepalive = None     # 上一轮迭代的参数（保留其引用）
    keepalive_event = None

    prev_params = all_gather(ag_stream, layer_id=1)

    for layer_id in range(2, NUM_LAYERS + 1):
        # 释放上一轮迭代保留的引用（先 wait_event，再 del）
        if keepalive is not None:
            ag_stream.wait_event(keepalive_event)
            del keepalive

        # 当前层的前向传播
        default.wait_stream(ag_stream)
        result = forward(prev_params, x, layer_id - 1)
        fwd_done = default.record_event()
        results.append((result, layer_id - 1))

        # 不要对 prev_params 执行 del——将其保存为 keepalive
        keepalive = prev_params
        keepalive_event = fwd_done

        # 预取下一层——由于 keepalive 保留着引用，因此会获得另一个 block
        prev_params = all_gather(ag_stream, layer_id)

    # 释放最后一个保留的引用
    if keepalive is not None:
        ag_stream.wait_event(keepalive_event)
        del keepalive

    # 最后一层
    default.wait_stream(ag_stream)
    result = forward(prev_params, x, NUM_LAYERS)
    fwd_done = default.record_event()
    results.append((result, NUM_LAYERS))
    ag_stream.wait_event(fwd_done)
    del prev_params

    torch.cuda.synchronize()
    return check_results(results)


# ---------------------------------------------------------------------------
# record_stream：结果正确，但何时复用 memory 由 allocator 通过轮询事件决定
# ---------------------------------------------------------------------------

def record_stream(x: torch.Tensor) -> float:
    ag_stream = torch.cuda.Stream()
    default = torch.cuda.default_stream()
    results = []

    prev_params = all_gather(ag_stream, layer_id=1)

    for layer_id in range(2, NUM_LAYERS + 1):
        default.wait_stream(ag_stream)
        result = forward(prev_params, x, layer_id - 1)
        results.append((result, layer_id - 1))

        # 告知 allocator：default stream 也使用过这个 block
        prev_params.record_stream(default)
        del prev_params

        prev_params = all_gather(ag_stream, layer_id)

    default.wait_stream(ag_stream)
    result = forward(prev_params, x, NUM_LAYERS)
    results.append((result, NUM_LAYERS))
    prev_params.record_stream(default)
    del prev_params

    torch.cuda.synchronize()
    return check_results(results)


# ---------------------------------------------------------------------------
# 运行测试
# ---------------------------------------------------------------------------

def run_trials(label: str, fn, x: torch.Tensor, trials: int) -> None:
    corrupted = 0
    max_blocks = 0
    for t in range(trials):
        param_ptrs.clear()
        diff = fn(x)
        max_blocks = max(max_blocks, len(set(param_ptrs)))
        if diff > 1e-6:
            corrupted += 1
            if corrupted <= 3:
                print(f"  trial {t:2d}: CORRUPT  max_diff={diff:.1f}  (expected 0)")
    status = "PASS" if corrupted == 0 else "FAIL"
    print(f"  [{status}] {corrupted}/{trials} trials corrupted, "
          f"at most {max_blocks} param blocks per run ({NUM_LAYERS} layers)\n")


if __name__ == "__main__":
    TRIALS = 50

    torch.cuda.synchronize()
    x = torch.ones(BATCH, HIDDEN, device="cuda")
    _w = torch.empty(PARAM_SIZE, device="cuda"); del _w
    torch.cuda.synchronize()

    print(f"Config: HIDDEN={HIDDEN}, BATCH={BATCH}, NUM_LAYERS={NUM_LAYERS}")
    print(f"Expected per element: HIDDEN * layer_id\n")

    print("=== BUGGY: no lifetime management ===")
    run_trials("buggy", buggy, x, TRIALS)

    print("=== RECORD_STREAM: correct, allocator polls events ===")
    run_trials("record_stream", record_stream, x, TRIALS)

    print("=== STALL: wait_event (correct but serialized) ===")
    run_trials("stall", stall_producer, x, TRIALS)

    print("=== PIPELINED: keep ref + wait_event ===")
    run_trials("pipelined", keep_ref, x, TRIALS)
```

在一张 H100 上的输出：

```text
Config: HIDDEN=4096, BATCH=4096, NUM_LAYERS=4
Expected per element: HIDDEN * layer_id

=== BUGGY: no lifetime management ===
  trial  0: CORRUPT  max_diff=10876.0  (expected 0)
  trial  1: CORRUPT  max_diff=10854.0  (expected 0)
  trial  2: CORRUPT  max_diff=10882.0  (expected 0)
  [FAIL] 50/50 trials corrupted, at most 1 param blocks per run (4 layers)

=== RECORD_STREAM: correct, allocator polls events ===
  [PASS] 0/50 trials corrupted, at most 4 param blocks per run (4 layers)

=== STALL: wait_event (correct but serialized) ===
  [PASS] 0/50 trials corrupted, at most 1 param blocks per run (4 layers)

=== PIPELINED: keep ref + wait_event ===
  [PASS] 0/50 trials corrupted, at most 2 param blocks per run (4 layers)
```

## 追问：为什么 all_gather 一定拿到 matmul 正在读的那块显存

前面那句「同一块被反复覆盖」容易被读成巧合。拆开看，是**两个机制各管一段**：什么时候可以复用（Python 决定），复用哪一块（allocator 决定）。

### 两个机制各管一段

| 问题 | 谁回答 | 具体做了什么 |
|---|---|---|
| 这块显存什么时候变成空闲？ | **Python 引用计数** | `del` 或重绑定 → 引用归零 → Tensor 析构 → 调用 `CUDACachingAllocator::free(ptr)`，块回到**它所属 stream** 的池子 |
| 下一次分配拿哪一块？ | **torch caching allocator** | `malloc(size, stream)` 在**该 stream** 的空闲块里做 best-fit：够大就原地返回（地址不变），不够就 `cudaMalloc` 新段 |

关键在两边**都缺一条信息**：

- Python 只知道「没人引用了」，不知道 GPU 上还有 kernel 在读它——kernel 拿的是裸指针，不增加引用计数；
- allocator 只知道「哪条 stream、多大尺寸」，不知道 GPU 执行到哪了。

于是「块被合法地复用」和「GPU 还在读它」可以同时成立。这就是整个 bug 的土壤，不是某一行的失误。

### 为什么在这个 demo 里是「必然」

`malloc(64 MB, ag_stream)` 的候选集是：

> { 所有空闲、尺寸 ≥ 64 MB、且 allocation stream == ag_stream 的块 }

demo 让这个集合**永远是单元素**，靠的是三件事：

1. **池按 stream 隔离。** 每块带着 allocation stream 标签，释放后只回到同一条 stream 的池子里。`x`、`result`、`_w` 都在 default stream 上分配，永远不会出现在 ag_stream 的候选集里。
2. **尺寸精确相等。** 每层参数是 `HIDDEN * HIDDEN` 个 float = 16,777,216 × 4 B = 64 MiB，与刚释放那块一模一样。best-fit 不需要退而求其次找更大的块，也不需要 split（切分），返回的 `data_ptr` 就是刚才那个地址。
3. **这条 stream 上只有这一种分配。** `buggy()` 里只有 `all_gather` 会切到 ag_stream，且每次申请的尺寸都相同；而每次 trial 都 `torch.cuda.Stream()` 新建一条流，池子从空开始。

三条叠加 → 候选集大小恒为 1 → **必然同一地址**。demo 里 `len(set(param_ptrs))` 恒等于 1、输出里 "at most 1 param blocks per run"，数的不是「分配过几次」，而是「出现过几个不同地址」。

### 池子里到底有什么

| 分配 | 大小 | 落在哪条 stream | 会不会成为 ag_stream 的候选 |
|---|---|---|---|
| `x = torch.ones(BATCH, HIDDEN)` | 64 MB | default | 不会（不同池） |
| `_w = torch.empty(PARAM_SIZE)`，随后 `del` | 64 MB | default | 不会（不同池） |
| 每层 `params = torch.full(PARAM_SIZE)` | 64 MB | **ag_stream** | **是**，而且这是唯一候选 |
| `result = x @ weight` | 64 MB | default | 不会（不同池，且被 `results` 持有不放） |

这也顺带解释了为什么「每层只占一块」不是省出来的设计，而是复用得太早的结果。

### 换成 record_stream 版本，候选集怎么变

`prev_params.record_stream(default)` 之后再 `del`，块**不回到空闲池**：allocator 给每条 `stream_uses` 记一个 event，把块挂成 pending（`memory_snapshot()` 里状态通常是 `active_pending_free`），等后续某次分配轮询到事件完成，才真正放回池子。

于是每轮的候选集都是**空**，只能 `cudaMalloc` 新块——这就是「4 层 4 块」的来历。块数不取决于你设计的双缓冲，而取决于 CPU 超前了多少，所以那个版本「正确但峰值不可控」。

### 什么时候就不再是「必然」

- **尺寸变了**：请求更大，得找更大的块或新开一段；请求更小，可能 split 出一半。
- **池里有多个够大的空闲块**：best-fit 挑最小的那个；同尺寸时按实现里的排序（stream、地址）决定，仍然是确定的，但**不一定是刚释放的那块**。
- **块被真正还给 CUDA**：`empty_cache()`、OOM 重试时的 `release_cached_blocks`、`expandable_segments` 的重映射，都会让下次只能 `cudaMalloc`，地址随之改变。
- **分配发生在别的 stream**：按 per-stream 规则根本拿不到这块。
- **真实 FSDP**：参数尺寸五花八门，还有 bucket、梯度、临时张量，池里常有多个候选 —— 「复用同址」从必然退化成大概率。

**但要注意**：从「必然」退化成「大概率」并不降低风险。池里任何一块空闲内存，都可能是某次尚未读完的迭代留下的。正确性不能建立在「地址多半不同」上，这正是原文那句「别因为跑过一次就放心」的含义。

### 怎么自己验证

```py
torch.cuda.memory_snapshot()    # 每个 segment 的每个 block：addr / size / state / stream
torch.cuda.memory_allocated()   # 已经分配给 tensor 的字节数
torch.cuda.memory_reserved()    # 向 CUDA 申请的总量；与 allocated 的差 = 池里空闲待复用的部分
len(set(param_ptrs))            # demo 的统计法：本次运行用过几个不同地址
```

`memory_snapshot()` 里每个 block 带 `stream` 字段，可以直接看到「ag_stream 的池里只有那一块」；`state` 字段能看出它当时是 `active_allocated`、`active_pending_free`（被 `record_stream` 挂住）还是 `inactive`。不同版本的字段名可能略有出入，但语义一致。

### 三个常见误解

| 误解 | 实际 |
|---|---|
| 「Python 把这些回收了，地址就能复用」 | Python 只负责通知 allocator 空闲；地址由 allocator 的池和 best-fit 决定 |
| 「`cudaMalloc` 会复用地址」 | 不会。`cudaMalloc` 拿的是新显存；复用是 caching allocator 在复用自己缓存的块 |
| 「池里的块按先来后到分配」 | 不按时间顺序，按 best-fit；同尺寸再按实现里的排序 |

### 和 Python 的交界：view 会改变释放条件

还有一个容易漏的点：`params.view(HIDDEN, HIDDEN)` 不分配新显存，它和 `params` 共享同一块 storage。所以「这块 storage 什么时候释放」取决于**所有**引用它的 tensor，而不只是 `params` 这个名字。

FSDP 里 unsharded 参数常常是 all-gather 输出缓冲的 view，这也是原文说「autograd 在 forward 里抓住了这个 tensor（或它的 view）」的原因：哪怕你 `del` 了参数名，只要 view 还活着（或者 autograd 的 saved tensor 还挂着），storage 就不会释放。

## 参考资料

- [torch.Tensor.record_stream](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html) 与 [CUDA 语义：CUDA stream](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams)
- [CUDA caching allocator 何时会产生 memory fragmentation？](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/)
- [FSDP 与 CUDACachingAllocator：一位门外新手的视角](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486) （Jane Xu）
- [[RFC] 逐参数分片的 FSDP（FSDP2）](https://github.com/pytorch/pytorch/issues/114299)