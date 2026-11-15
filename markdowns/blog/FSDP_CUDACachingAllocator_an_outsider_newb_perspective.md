# FSDP & CUDACachingAllocator: an outsider newb perspective

> **来源**：<https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486>  
> **论坛**：dev-discuss.pytorch.org · 分类 `distributed`  
> **原帖作者**：@janeyx99（Jane (Yuan) Xu）  
> **发帖时间**：2023-09-05 20:06:34 UTC  
> **最后回复**：2024-12-13 16:14:04 UTC  
> **互动**：11 层（首帖 + 10 条回复） · 12774 次浏览  
> **抓取时间**：2026-11-14（Asia/Shanghai）

> 正文与回复按发帖顺序全文收录；文中图片已下载到本地 `FSDP_CUDACachingAllocator_imgs/`，引用路径相对本文件。

---

## 1 楼 · @janeyx99（Jane (Yuan) Xu） · 2023-09-05 20:06:34 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/1)*

Hello there. The main motivator of this discussion is:

  1. Questionable profile results for FSDP which led to
  2. Ke W. + Alban D. + Andrew G. discussing solutions which led to
  3. my benefiting from Alban’s takeaways which hopefully leads to
  4. your learning more about how the PyTorch CUDACachingAllocator works + how the multistreamness of FSDP makes it all complicated.

Disclaimer: For this note, we will be focusing on the multistreamness of FSDP and ignoring most other details–e.g., we will assume explicit prefetching is disabled and we will only be diagramming the forward case (hopefully WLOG).

### FSDP Basics & Rate Limiter (Boo #1)

Let’s start with some ground facts about FSDP. FSDP works on layers at a time and enables perf wins by overlapping the data-fetching part of the next layer with the computation of the current layer. This overlap means that the data-fetching (or the all-gather of the parameters) can be “hidden” and therefore seems to occur without cost. Enabling this overlap requires using at least a computation stream and a separate communication stream, and the most rudimentary model looks like this:

![图 1](../../imgs/FSDP_CUDACachingAllocator_imgs/fig01.png)

**Ideally, the communication stream always fetches data at least one layer ahead so that the computation stream is always busy.** This eagerness is desirable–it signifies the CPU is able to run ahead and schedule more things. We like when the CPU is able to run ahead.

BUT! There’s a memory constraint! The whole point of using FSDP is because you cannot fit all your params in one machine.

![图 2](../../imgs/FSDP_CUDACachingAllocator_imgs/fig02.png)

There’s a big risk that your workload will just go out of memory (OOM) from trying to fit too many things. When communication prefetching is _too_ eager, it is taking more bites than FSDP can chew and soon its mouth becomes too full and no chewing can happen at all.

To prevent not being able to keep chewing (OOMs), FSDP enforces a rate limit on how many layers can exist concurrently, and the limit is currently 2. **Thus, the communication stream always fetches data at most one layer ahead.**

![图 3](../../imgs/FSDP_CUDACachingAllocator_imgs/fig03.png)

And in a perfect world, the next allgather should start right when the previous layer is done, but, in practice, there is [~200µs of gap](<https://docs.google.com/presentation/d/1ne_g0Nn-6QGq27lCAkiB8MmOTIKO_t0qKWWPuTQ0Tjo/edit#slide=id.g25f90c7fa4e_1_16>) due to literally just overhead on the CPU. In other words, once the CPU gets the signal that the previous layer is done, it still needs to do some setup to prepare for all-gathering the next layer’s parameters, meaning precious time on the GPU is wasted. Boo.

![图 4](../../imgs/FSDP_CUDACachingAllocator_imgs/fig04.png)

### FSDP Interesting Profiling Result (Boo #2)

Another unrelated but equally important boo is this interesting profiling result. Take a look–does anything _stand out_ to you? Maybe those pointy spikes _standing_ taller than the rest?

![图 5](../../imgs/FSDP_CUDACachingAllocator_imgs/fig05.jpg)

To be absolutely clear, we are expecting something more like:

![图 6](../../imgs/FSDP_CUDACachingAllocator_imgs/fig06.png)

When we zoom in on the spires, we see memory build up even after a previous layer is done and its memory should be freed, but only for a little time. Very soon after, the memory seems to be jolted from a nap–it realizes it could be freed and frees a lot at once. More technically speaking, memory is requested to be freed at the end of a layer, but there is a small time gap when that memory is not yet freed but the new layer has started needing memory.

![图 7](../../imgs/FSDP_CUDACachingAllocator_imgs/fig07.jpg)

If you’re wondering any or all of the following, you are thinking along the right direction:

  * “why is there a gap between when a free is requested vs when it’s completed?”
  * “max memory usage shouldn’t be bottlenecked by spikes! a lot of memory capacity is currently wasted!”
  * “ahhhh this must be the diagram of somebody debugging an OOM on a smaller batch”
  * “but seriously, why isn’t the memory freed immediately when the layer’s done?”

Keep both booeyness in mind as we switch gears to understanding our PyTorch CUDACachingAllocator. We’ll start with a simple model and build up gradually, and, by the end, hopefully satiate some of your curiosity.

Since we will talk a lot about freeing memory, I will attempt to be precise by using the following terminology:

  * free: the user facing call when a Tensor is deleted
  * `cudaFree()`: the call into the CUDA API for releasing GPU memory
  * blockFree: not a real API; refers to when our CUDACachingAllocator considers a block as freed and reusable.

### V1: Single-stream-no-nonsense CUDACachingAllocator

It suffices to start with its name. **CUDA** - ah, we are working with CUDA memory (vs CPU). **Caching** - so there’s some sort of caching involved, we’ll get to it soon. **Allocator** - I guess we handle the allocation and freeing of memory. Put all together: the CUDACachingAllocator is PyTorch’s way of interfacing with CUDA memory. It’s special because it will hold on to memory instead of freeing it back to CUDA so that the next time you need memory, it can pull from that cache without making another potentially expensive `cudaFree()`/`cudaMalloc()` call.

This amortizes very well normally and is more performant than calling directly into CUDA every time memory is needed. However, there are times when trying to allocate memory will take longer than a `cudaMalloc()`. For example, when there is poor fragmentation and none of the chunks of reserved memory are big enough to serve the new allocation, the CUDACachingAllocator is forced to `cudaFree()` all its reserved memory (with `empty_cache()`) before calling `cudaMalloc()`:

![图 8](../../imgs/FSDP_CUDACachingAllocator_imgs/fig08.png)

Calling `empty_cache()` is expensive due to `cudaFree()` triggering a synchronization between all the streams on the device, which is why people should avoid fragmentation as much as possible. When memory is well managed, our CUDACachingAllocator is so reliable that people normally never have to think about it when they run PyTorch.

Disclaimer: my illustration above is an oversimplified view where the CUDACachingAllocator seems to work on one long block of CUDA memory. In actuality, the CUDACachingAllocator works on memory in varying-sized blocks with some additional complexity for releasing memory. Moreover, you might be wondering if the memory for C, E, G, and I got reallocated in order to be condensed. Nope! They are still at their places in memory. Rather, when the allocator calls `cudaMalloc()` for J, CUDA will virtually map noncontiguous physical memory to contiguous blocks of virtual memory. The reason I drew it condensed is to show that the CUDACachingAllocator no longer has any cached blocks at the end.

### V2: Introducing CUDA streams

Let’s peek a little lower. CUDA allows parallelizing computation through streams, though the general vibe with streams is that they are tricky to get correct–and if you’re looking for parallelism wins, you should consider that GPUs are already designed for parallelism and maximize there. Hence, for simplicity and sanity, PyTorch uses one stream for everything which is our default stream.

I think of streams as queues of tasks. The machine will tack your desired computation onto the queue of the stream you specified. Streams can be scheduled at the same time if they’re independent, or, in other words, they need different parts of the physical data (e.g., the memory controller getting data from the CPU vs the SMs doing compute on some unrelated data).

There is a single memory space that all streams can access, which is convenient but can be dangerous! For internal correctness and simplicity of implementation, our CUDACachingAllocator, when allocating Tensors, will tag that block of memory with the stream that made the request. With this metadata, one can verify when executing kernels that **only Tensors on the same stream can be used together**. This invariant has benefits! Since we are only able to control the order of operations within a stream and NOT across streams, we are able to get safety and performance through our CUDACachingAllocator.

Consider a workload where we allocate some memory A, use it in computation, and then free it in order to reuse that memory for another Tensor C. Here’s how the single-stream model would look like _if we had no CUDACachingAllocator_ and just directly interfaced with CUDA:

![图 9](../../imgs/FSDP_CUDACachingAllocator_imgs/fig09.png)

This workload is definitely safe, but we lose performance when the CPU must be sync’d with the GPU and wait for `A + B` to be done before `cudaFree()`’ing A. When the CPU is forced to wait, the next GPU kernel launch is consequently forced to wait, meaning there will be larger gaps in GPU usage as well.

On the contrary, when we allow the CUDACachingAllocator to manage the memory for us, we avoid a CPU-GPU sync. **We then enable the CPU to “get ahead” of the GPU–this allows us to hide overhead and in turn maximize GPU usage.** By the way, the concept of having the CPU get ahead is a huge theme in performance optimization. Don’t forget it.

![图 10](../../imgs/FSDP_CUDACachingAllocator_imgs/fig10.png)

Note that when the CPU does `del A` is NOT when A’s memory can be considered reusable from anywhere (that would be disastrous). We can instead logically think of allocations and blockFrees as “usages” of the memory associated with streams, just like kernel launches. Since PyTorch operates on one stream, we can trust that the order of operations will be queued correctly on the stream. For example, if we wanted to access/peek at C after malloc C from the CPU, the stream would insert that request after A is blockFreed and C is ready to go.

This sense of safety applies to single streams only! For example, if you enqueued a task onto a different stream to peek at C, it IS likely you may access the contents of A instead of C because there’s no guarantee of synchronization across streams. You would have to manually synchronize–this is part of why streams are unsafe!

One effect of the CUDACachingAllocator tagging blocks by stream is that the blocks will keep that tag during its entire lifetime. When a request for memory comes in from a certain stream, the CUDACachingAllocator will first give out blocks with the same stream tag if available. If not available…well…this is another reason the CUDACachingAllocator would need to `cudaFree()` and reallocate memory (which, if you recall, is slow). Even if you have enough memory on the machine, if it’s tied to a different stream, our CUDACachingAllocator will `cudaFree()` its reserved memory to reallocate for your particular stream. Again, this problem is only relevant when multiple streams are used. In the default PyTorch case, you should not run into this as everything uses a single stream.

### V3: Stream Synchronization

It is time to address the cross stream case. In V2, we discussed having multiple streams but we did not talk about mingling the streams. Instead, we mentioned how each stream is meant to safely keep to itself through our CUDACachingAllocator tagging memory with streams. We will soon get there, but, first, let’s familiarize some terminology.

“How life works is you have events, and you just wait for the events to happen.” - Alban Desmaison (08.18.2023)

The following workload schedules events on stream 0 and has stream 1 and the CPU wait for the events. Keep in mind the happenings of the events below can shift left or right based on the queue situation in the streams.

![图 11](../../imgs/FSDP_CUDACachingAllocator_imgs/fig11.png)

Tasks that need to happen are denoted as events, and calling `wait()` on those events for a particular stream or CPU will trigger a blocking wait on the stream or CPU. For example, in the diagram above, stream 1 cannot run any computation once it is called to wait for Ev1 until the event completes in stream 0. Likewise, the CPU is blocked and cannot run anything once it is called to wait for Ev2 until the second event completes. Minor tinkling of alarm bells should occur in your brain if you’ve remembered our general perf theme of “**letting the CPU get ahead as much as possible** ”. Blocking the CPU is exactly the opposite of letting it get ahead! We should be minimizing blocking the CPU as much as possible. For the purpose of illustrating the blocking waits, I had drawn the events above as if they take a long time, but they are usually very short and are created in conjunction with other kernels to schedule synchronization. The following example should help clarify.

Alllll right. Study the following workload:

  1. we designate `A` to S0
  2. we compute `A *= 2` on S0
  3. create an event Ev on stream 0 (if you’re using PyTorch’s API, you should [`record`](<https://pytorch.org/docs/stable/generated/torch.cuda.Event.html#torch.cuda.Event.record>) it on s0 as well for technicality)
  4. we ask S1 to `wait` for Ev to force it to wait for A’s computation
  5. we compute `B = A * 3` on S1
  6. we’re done with `A` so we delete `A`

What could go wrong?

![图 12](../../imgs/FSDP_CUDACachingAllocator_imgs/fig12.png)

Did you figure out what could go wrong yet? Don’t read on if you want some more time to ruminate.

Okay, time’s up! The issue: A is considered deleted but we still need it for `B = A * 3` on stream 1! Oh no! If we allocate more data on stream 0 after, that data may unsafely reuse the memory of A and the result of B will be all messed up! Recall that there is no automatic synchronization across streams. Our single-stream invariant of everything queuing up in order no longer holds in this world…

…but in comes our hero `record_stream()`!

With the `Tensor.record_stream(stream)` [API](<https://pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html>), the CUDACachingAllocator provides a way to synchronize across streams. `record_stream()` adds metadata associated with the memory of A to prevent it from getting `del`’d if another stream still needs A. A’s memory will be kept active until stream 1 has completed `B = A * 3`.

![图 13](../../imgs/FSDP_CUDACachingAllocator_imgs/fig13.png)

`record_stream()` **is the only reason why a requested free is not immediately blockFreed**. (Does this remind you of a profile we had mentioned earlier?) It is important to note that, with our CUDACachingAllocator, `del` doesn’t literally blockFree anything. It is only during a later `malloc` where our CUDACachingAllocator has to evaluate whether a block of memory can be reused. Consider the following allocations of C and E.

![图 14](../../imgs/FSDP_CUDACachingAllocator_imgs/fig14.png)

When the CUDACachingAllocator sees the request for allocating C, it knows that the memory of A cannot be blockFreed yet, so it will either serve C with another cached block or `cudaMalloc()` new memory and, in the worst case, trigger a `cudaFree()` if there’s insufficient memory. On the other hand, by the time the request for allocating E rolls around, the CUDACachingAllocator observes that no more streams are using A so it _can_ reuse A’s memory. From the CPU or user perspective, this is nondeterministic! You have no idea when A can be blockFreed so you do not know whether malloc C, E, or whatever will need new memory or just reuse A’s memory.

This nondeterminism is no bueno, because the onus is now on the user/CPU to do the guesswork in avoiding large spikes/OOMs. You can imagine that the CPU would ideally want to know when A’s been blockFreed before it starts new allocations. The safest way to do this is with a CPU sync…which…we should all know by now is unideal for perf.

We are about to dive into FSDP, which means the diagrams are going to get complicated. For simplicity, I will no longer be explicitly drawing the event creation after kernels. Instead, I will lump the kernel + event as one box and signify which kernel is intended to be waited for. In the diagrams, instead of:

![图 15](../../imgs/FSDP_CUDACachingAllocator_imgs/fig15.png)

You will see:

![图 16](../../imgs/FSDP_CUDACachingAllocator_imgs/fig16.png)

### Bringing FSDP back into the picture

Why did we talk so much about multiple streams when basic PyTorch only uses a single stream? Well, FSDP needs at least one other stream for the communication collectives (the allgathers). So…FSDP oversimplified (and wrong, but this is a good thought exercise anyway):

![图 17](../../imgs/FSDP_CUDACachingAllocator_imgs/fig17.png)

The above diagram, while much simpler than actual FSDP, can certainly be confusing, so let’s break it down. First, we notice that FSDP always enqueues instructions in the following order for each layer i:

  1. allgather layer i
  2. tell the computation stream to wait for the params to be ready
  3. compute layer i
  4. use record_stream to prevent i’s memory from getting reused incorrectly
  5. delete layer i

Feel free to take some time and follow the arrows, ascertaining that the computation and communication are indeed logically overlapped. When your brain is satisfied, notice the sad face and try to reason through why a spike may happen here.

Since `allgather i+2` can nondeterministically overlap with when the memory for layer i can be considered blockFreed, the `allgather i+2` will use a new block of memory if it happens _before_ layer i’s memory is blockFreed, leading to a big jump in active memory usage. Later on, once more computations need memory for intermediates, the CUDACachingAllocator will notice the memory for layer i can be blockFreed and start blockFreeing all of it. Maybe it’s something like:

![图 18](../../imgs/FSDP_CUDACachingAllocator_imgs/fig18.jpg)

If that makes sense, good. If you’re raising your eyebrows, that’s good too, because I’m going to have to tell you that I lied and the oversimplified FSDP diagram was wrong. How come?

  1. There are actually 2 (not 1) communication streams, NCCL and allgather, who work together to make everything sync properly. This fact does not make a big difference to our understanding, but if you’re curious about the hard truth, you can ask us later (;
  2. More glaringly, I didn’t include the FSDP rate limiter! You would recall that the FSDP rate limiter is a CPU side sync that would prevent `allgather i+2` from happening until layer i was all blockFreed. Thus, the diagram with the rate limiter in action would look like:

![图 19](../../imgs/FSDP_CUDACachingAllocator_imgs/fig19.png)

Your immediate reaction is probably: “so then wouldn’t the spike we just talked about **not** happen?”

And indeed you would be correct! The FSDP rate limiter _does_ successfully prevent the spikes in the _forward passes_ by preventing that overlap. It instead uses a CPU sync to ascertain that layer i’s memory is all blockFreed before allocating memory for layer i+2. However, behold that all the spikes occur in the backward, where stream interaction with the autograd engine gets a lot more dicey and it’s not just FSDP allgathers that need to be synchronized.

![图 20](../../imgs/FSDP_CUDACachingAllocator_imgs/fig20.jpg)

Naturally, you would wonder why the FSDP rate limiter doesn’t work the same way with the backward pass. I will admit I am not the person who knows the most details here (talk to Andrew or Ke), but my understanding is that the FSDP rate limiter was designed to work with mainly FSDP collectives, and if other stream ops get enqueued (e.g., by the autograd engine), synchronization can get weird.

Consider the following allocations that are coming from the autograd engine and **not** FSDP below.

![图 21](../../imgs/FSDP_CUDACachingAllocator_imgs/fig21.png)

Since the mallocs nondeterministically overlap with when the memory for layer i is blockFreed, the autograd mallocs will start racking up more memory before, suddenly, one of the mallocs causes the CUDACachingAllocator to realize layer i’s memory can be blockFreed and starts blockFreeing everything. That was a long sentence–if you didn’t find it confusing, skip the next two paragraphs. Otherwise, imagine that the allocations are, in essence:

`malloc a`

`malloc b`

`malloc c`

…

`malloc s`

`malloc t`

`malloc u` ← when layer i is blockFreed

`malloc v`

…

The first 20 mallocs (from a to t) will _not_ be able to reuse i’s memory and will thus incur new active memory. On `malloc u`, the 21st malloc, the CUDACachingAllocator will see that all of i’s memory can be reused! It will then start reusing that memory and counting it as blockFreed. For visualization purposes:

![图 22](../../imgs/FSDP_CUDACachingAllocator_imgs/fig22.jpg)

Well this is unfortunate: it looks like we need more synchronization. Maybe we should add something like the FSDP rate limiter to deal with the autograd engine…

Or _should_ we? Remember, the FSDP rate limiter is a CPU sync! A perf killer, that one!

### A Proposal: Stop burdening the CPU

FSDP is saying no to CPU syncs! Rather than placing the burden on the CPU of needing to sync on when memory can be cleared (the current case with `record_stream`, `del`, and the rate limiter), the proposed solution is to shift that burden to the communication stream instead. How?

  1. No more `record_stream`
  2. No more CPU sync from rate limiter
  3. Delay the `del` to after the next layer
  4. We still need to synchronize somehow–add a stream to stream sync through queuing and waiting for an event!

Put altogether:

![图 23](../../imgs/FSDP_CUDACachingAllocator_imgs/fig23.png)

Effectively, we replace the need for a CPU sync with a stream - stream sync through enqueuing `event i` after `layer i`. Before we delete i’s memory, we add a `wait` for this event to ensure that `layer i` has completed. This allows the CPU to get ahead and relaxes the need for a sync to ascertain whether a layer’s memory could be blockFreed. We let the streams sync among themselves.

Hence, it is key to delay the `del i` to be after `layer i+1`’s compute has been scheduled so that the communication stream could get some work in (allgathering the next layer) before being forced to busy-wait for `event i`. Otherwise, we would be disabling the parallelizing power of overlapping communication with computation, and we might as well revert back to a single stream model!

Both these changes work together in unsubscribing the CPU from handling the nondeterminism regarding when memory could actually be blockFreed. By having the streams figure out when they need to block and wait, our CPU can carefreely skip along and keep scheduling tasks, whether the tasks are from the autograd engine or FSDP or something else entirely. While we hope for this proposal to help improve FSDP perf and memory usage, we know it is sadly NOT guaranteed that the spikes will now disappear. There are simply too many issues going on to fit into one note, and some problems remain uninvestigated. One thing we do know is that the autograd engine, especially when using activations checkpointing, may insert `record_stream`s itself that will muck with our `record_stream`-free system. This, on top of all the other weird stream stuff autograd may do, will disturb our peace and should be looked into eventually.

### Acknowledgements

Thanks [@albanD](<https://dev-discuss.pytorch.org/u/alband>) for being the main offloader of knowledge + for answering my questions at every turn,

Thanks [@colesbury](<https://dev-discuss.pytorch.org/u/colesbury>) for fact-checking the CUDACachingAllocator parts,

Thanks Ke Wen for reviewing the content and thanks [@awgu](<https://dev-discuss.pytorch.org/u/awgu>) for verifying the order of CPU instructions in the FSDP diagrams,

Thanks [@mikaylagawarecki](<https://dev-discuss.pytorch.org/u/mikaylagawarecki>) for offering to read over the note to ensure everything made sense,

And, of course, thank you for reading~

---

## 2 楼 · @wconstab（Will Constable） · 2023-09-08 01:03:26 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/2)*

Thanks for writing that great note [@janeyx99](<https://dev-discuss.pytorch.org/u/janeyx99>)!

One thing I still want to understand is whether recordStream is bad or just the cpu-sync? Is it possible to use recordStream to mark an event on a stream and then use only stream-stream syncs?

Another thing I didn’t get was how del is really implemented in CudaCachingAllocator. In the case of reusing a block, can CCA support inserting (recording) an event on the stream of a tensor that’s deleted, and waiting on the stream corresponding to a newly malloc’d tensor? In the case of an actual cudaFree call, is a cpu sync unavoidable?

---

## 3 楼 · @ngimel（Natalia Gimelshein） · 2023-09-08 05:30:04 UTC

*回复 2 楼  |  [本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/3)*

record_stream is not bad, but it has a very particular purpose that maybe not suited for fsdp case. Suppose you are writing a third-party package (or even pytorch package) that returns tensors created on a side stream and you want your users to not think much about using them safely. This is a typical case for communication routines or data-preprocessing. Then record_stream is your friend, you create a tensor on a side stream, call `record_stream` to current stream and returned tensors are just like the tensors that users would naturally create, as far as safe usage goes. You are paying for this with non-determinism and potential memory spikes, but users don’t have to insert additional syncs in the user code. It’s impossible to achieve this effect without CCA support, so it’s a good think CCA provides this mechanism.

In FSDP case, we are controlling everything, so we don’t have to rely on this, and we also don’t need CCA to support recording events, all this can be done in application code.

CCA could potentially have an option of doing stream synchronization when the block is freed instead of just recording an event and later checking on it, but it probably shouldn’t be default behavior, because it would stall side stream, and in many cases that can be undesirable and will slow down existing codes that rely on current behavior.

---

## 4 楼 · @janeyx99（Jane (Yuan) Xu） · 2023-09-11 15:36:05 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/4)*

Thanks [@ngimel](<https://dev-discuss.pytorch.org/u/ngimel>) for the comprehensive response. Another way of thinking about this that may be helpful is realizing that record_stream introduces nondeterminism, and the nondeterminism puts the onus on the CPU to deal with it. That’s where the CPU sync comes in–the CPU is verifying the del situation before allocating new memory. Technically, as [@ngimel](<https://dev-discuss.pytorch.org/u/ngimel>) mentioned, these two concepts are decoupled, and the CPU could just not “care”! By replacing the record_stream calls with stream-stream syncs, the CPU can trust that the streams will wait on each other properly, so the CPU can be carefree and schedule whatever it wants without needing to sync. In a sense, the responsibility has shifted from the CPU to the streams.

In the specific case for FSDP, removing the need for a CPU sync would require addressing the nondeterminism introduced by record_stream, and the most straightforward way to do that is to remove/replace record_stream calls.

---

## 5 楼 · @cirquit · 2023-11-15 13:14:31 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/5)*

I’ve found another artifact related to this discussion. First, we reproduced the problems detailed by [@janeyx99](<https://dev-discuss.pytorch.org/u/janeyx99>) with FSDP and the T5 model family. Second, we only observed the non-deterministic allocation to happen while training the T5 model family, but not the GPT2 model family.

The most significant change between them is that T5 is an encoder-decoder model, and GPT2 is decoder only. I have no further idea why the memory fragmentation is not visible with GPT2.

If anybody else stumbles into this thread in hopes of a quick fix, we have evaluated `expandable_segments=True` as a CUDA caching allocator parameter added to the environment variables to help keep the fragmented memory to a minimum. It was recently added officially as a documented parameter [here](<https://pytorch.org/docs/stable/notes/cuda.html#environment-variables>).

For a detailed analysis of this, feel free to check out [our blog post on this issue](<https://medium.com/@alex.isenko/why-utilizing-the-maximum-amount-of-memory-almost-never-leads-to-a-better-training-throughput-63ddbdf1585f>).

---

## 6 楼 · @anonymous_user_83259（Konstantin Sergeev） · 2024-10-19 08:19:49 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/6)*

> **@janeyx99** 写道：
>
> [~200µs of gap](<https://docs.google.com/presentation/d/1ne_g0Nn-6QGq27lCAkiB8MmOTIKO_t0qKWWPuTQ0Tjo/edit#slide=id.g25f90c7fa4e_1_16>)

Is this meant to be a private link? Does anyone recall what was contained inside at the time?

---

## 7 楼 · @anonymous_user_83259（Konstantin Sergeev） · 2024-10-19 09:19:21 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/7)*

> **@janeyx99** 写道：
>
> Alllll right. Study the following workload:
>
>   1. we designate `A` to S0
>   2. we compute `A *= 2` on S0
>   3. create an event Ev on stream 0 (if you’re using PyTorch’s API, you should [`record`](<https://pytorch.org/docs/stable/generated/torch.cuda.Event.html#torch.cuda.Event.record>) it on s0 as well for technicality)
>   4. we ask S1 to `wait` for Ev to force it to wait for A’s computation
>   5. we compute `B = A * 3` on S1
>   6. we’re done with `A` so we delete `A`
>
> What could go wrong?
>
> ![图 12](../../imgs/FSDP_CUDACachingAllocator_imgs/fig12.png)

Also, how can I replicate this example unsafe use of memory? My code attempt did not work:

```
import torch
assert torch.cuda.is_available()

torch.manual_seed(0)
C = torch.randn(1000, device='cuda')*2*3 # sanity check for expected A * 2 * 3 value
torch.cuda.synchronize()
torch.manual_seed(0)

stream0 = torch.cuda.Stream()
stream1 = torch.cuda.Stream()

# Stream 0
with torch.cuda.stream(stream0):
    A = torch.randn(1000, device='cuda')
    A *= 2
    Ev = torch.cuda.Event()
    Ev.record(stream0)

# Stream 1
with torch.cuda.stream(stream1):
    stream1.wait_event(Ev)
    # attempted extra delay to trigger, didn't work:
    # for i in range(10): torch.randn(1024,1024, device='cuda') @ torch.randn(1024,1024, device='cuda')
    B = A * 3

# Prematurely delete A on the CPU
del A
torch.cuda.synchronize()

# this assert never fails.
assert torch.equal(B,C), "memory error triggered!"
```

---

## 8 楼 · @janeyx99（Jane (Yuan) Xu） · 2024-10-19 13:54:28 UTC

*回复 6 楼  |  [本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/8)*

[@anonymous_user_83259](<https://dev-discuss.pytorch.org/u/anonymous_user_83259>) the 200us was indeed a link to the internal slide show, it was just a profiler trace exhibiting 200us of a gap.

---

## 9 楼 · @janeyx99（Jane (Yuan) Xu） · 2024-10-19 13:58:56 UTC

*回复 7 楼  |  [本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/9)*

The intended harm in that example is that A’s memory would be overwritten too early, as it’s marked del’d before the computation is done. This means that, to repro an error, you should allocate some more memory of the same size in stream 0–the CUDACachingAllocator would be expected to give you the previous memory taken up by A and override it with the new tensor.

---

## 10 楼 · @shiyu2021（Shiyu2021） · 2024-12-11 08:16:28 UTC

*[本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/10)*

> **@wconstab** 写道：
>
> Thanks for writing that great note [@janeyx99](<https://dev-discuss.pytorch.org/u/janeyx99>)!

In deepspeed zero code, I found the same issue. In the stage_1_and_2.py, deepspeed have two options named contiguous_grads and overlap_comm. When the grad of a parameter is ready (Api is called and returned, not really executing completed), deepspeed copy the grad to a buffer (preallocated), and when the buffer is full, call all_reduce within a reduction stream. According to my understanding，this will be confilict beacuse the computation stream still fill the buffer with new grads while the communication stream is processing the old grads. Deepspeed uses two buffers, one is for computation and the other one is for communication and switch the buffer when computation buffer is full. Just like this:

```
if param.numel() + elements_in_bucket > bucket_element_size:
    reduction_stream.wait(current_stream):
    with torch.cuda.stream(reduction_stream):
        do_communication(self.ipg_buckets[self.ipg_index])
    self.ipg_index = 1 - self.ipg_index

    bucket = self.ipg_buckets(self.ipg_index)
    copy_param_grad_to_bucket()
```

There is no sync furthermore. I wonder is this mechanism safe enouch to avoid block conflict? Maybe the compuation is much faster than communication and when communicate bucket1， the compute and communication will operate the same buffer.

---

## 11 楼 · @awgu（Andrew） · 2024-12-13 16:14:04 UTC

*回复 10 楼  |  [本楼链接](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486/11)*

I would need to understand their code more deeply, but as long as before the new grads are copied to the preallocated buffer, the default stream (current stream) waits for the last reduction, then that should be fine.
