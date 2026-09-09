# CUDA Graph：机制、静态显存绑定，以及解绑思路

> 原文：[如何解决 CUDA Graph 的静态显存开销（上）](https://zhuanlan.zhihu.com/p/2031867129746679499) / [（下）](https://zhuanlan.zhihu.com/p/2052198027717300459)
>
> 本地摘录：`markdowns/blog/how_to_solve_cuda_graph_memory_overhead.md`
>
> 本笔记只整理原文中与 **CUDA Graph** 相关的部分：launch overhead、Capture / Instantiate / Replay、静态显存绑定、VMM remap、Parameter Indirection。MegaKernel / PTX 融合路线只作对照，不展开。
>
> 文末「其他文献」之前有一节实现缺口，不属于原文。附录是对照 [jd-opensource/xllm](https://github.com/jd-opensource/xllm) `VMMTorchAllocator` 的备忘。

## 1. 为什么需要 CUDA Graph

GPU kernel 本身可能只跑 10–100 μs，但 CPU 侧一次 `cuLaunchKernel` 大约 2–5 μs。对「小而快」的 kernel 串，launch overhead 和执行时间同量级。

从 `torch.matmul(a, b)` 到真正 launch，还要再走一层更厚的栈：

1. **Python**：pybind11 解包 `PyObject*` → `at::Tensor`（GIL、boxing/unboxing）
2. **Dispatcher**：按 `DispatchKeySet` 查表，选 CUDA / CPU / Meta 实现
3. **C++ 准备**：shape / stride / broadcast、kernel variant 选择（CUTLASS tile、cuBLAS 等）
4. **Driver**：填 grid/block、shared memory、stream、kernel args，再 pushbuffer 进 GPU command queue

所以问题不只是 driver 的 2–5 μs，而是整条 Python → C++ → driver 链。

解 launch overhead 常见两条路：

| 维度 | CUDA Graph | MegaKernel |
| --- | --- | --- |
| 核心思路 | 录制 launch 序列，replay 跳过 CPU 准备 | 融成一个 kernel，只 launch 一次 |
| 侵入性 | 低，不改算子 | 高，要重新生成 / 编译 kernel |
| 主要代价 | **静态显存绑定** | 编译复杂、通用性差、资源冲突 |

工程上 Graph 更务实：零侵入、生态成熟（PyTorch / TensorRT / ORT）。本文后面都围着 Graph 的那个代价转。

## 2. CUDA Graph 是什么

一句话：**把 CPU 端的 launch 准备工作提前做完，运行时只负责播放。**

核心 API：

- `cudaStreamBeginCapture`：开始录制。此后提交到该 stream 的操作**不真正执行**，只记成图节点。
- `cudaStreamEndCapture`：结束录制，得到 `cudaGraph_t`（模板 DAG）。
- `cudaGraphInstantiate`：把模板变成可执行的 `cudaGraphExec_t`。
- `cudaGraphLaunch`：一次提交整张图。

CPU 视角：N 次 `cuLaunchKernel` → **1 次** `cudaGraphLaunch`。驱动做一次 pushbuffer，GPU Command Processor 按预录制顺序调度。

PyTorch 对应物是 `torch.cuda.CUDAGraph`：capture 模式下跑一遍前向，Runtime 自动记录 CUDA 操作。

### 2.1 三个对象，不要混

原文 256 / 282 行把 Instantiate 阶段写成了 “Instance”，是笔误。官方阶段名是 **Instantiate**，API 是 `cudaGraphInstantiate`。

| 对象 | 类型 | 含义 |
| --- | --- | --- |
| Graph | `cudaGraph_t` | capture 得到的模板，还不能执行 |
| **Instantiate** | `cudaGraphInstantiate` | 把模板编译成可执行图 |
| GraphExec | `cudaGraphExec_t` | 实例化后的可执行图 |

生命周期：

```text
Capture  →  Instantiate  →  Launch / Replay
  │              │                │
  │              │                └─ cudaGraphLaunch(graphExec, stream)
  │              └─ cudaGraph_t  →  cudaGraphExec_t
  └─ 记录操作描述（不是结果），得到 cudaGraph_t
```

## 3. Capture：记录的是描述，不是结果

`cudaStreamBeginCapture` 之后，`cudaLaunchKernel` / `cudaMemcpyAsync` / `cudaMemsetAsync` 等变成 DAG 的 **node**，先后顺序变成 **edge**。

对一个 kernel launch 节点，Graph 保存的是：

- kernel 函数指针
- grid / block 维度
- shared memory 大小
- **参数指针值**（不是参数内容）
- 输入 / 输出内存地址

关键约束由此而来：**replay 时 tensor 的虚拟地址必须与 capture 时完全一致。** 地址变了，kernel 读到的是错指针，结果是 SEGV 或静默数据损坏。

## 4. Instantiate：预填充硬件调度描述符

`cudaGraph_t` 只是模板。`cudaGraphInstantiate` 转成 `cudaGraphExec_t` 时做三件事：

1. **依赖验证**：DAG 无环、节点间内存依赖合法。
2. **资源预分配**：为每个 launch 节点预分配 QMD、semaphore、Const Bank 槽位。replay 时不再申请。
3. **命令序列生成**：把 DAG 转成 GPU Command Processor 能直接消费的命令。

NVIDIA 具体 packet 不公开。原文用 AMD HSA 的 **AQL Packet** 类比：预先填好 kernel 入口、grid/block、kernarg 地址、completion signal，按依赖排好。Replay 时驱动一次性提交这组描述符，CPU 不再逐个 launch。

```c
typedef struct hsa_kernel_dispatch_packet_s {
    uint16_t header;          // packet type, barrier, fence scope
    uint16_t setup;           // grid dimensions
    uint16_t workgroup_size_x, workgroup_size_y, workgroup_size_z;
    uint32_t grid_size_x, grid_size_y, grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;   // kernel 入口地址
    void*    kernarg_address; // kernel 参数地址
    hsa_signal_t completion_signal;
} hsa_kernel_dispatch_packet_t;
```

## 5. Launch / Replay：一次提交，背靠背执行

`cudaGraphLaunch(graphExec, stream)`（PyTorch 里是 `g.replay()`）从 CPU 看只是一次 pushbuffer。

GPU 侧：

- Command Processor 按预录制顺序调度 kernel
- kernel 间依赖用硬件 memory fence / semaphore，不靠 CPU
- 上一个 kernel 刚结束，下一个的 warp 就可以进 SM → **back-to-back**，几乎没有空闲间隙

收益量级（原文口径）：每个 kernel 几百微秒的 CPU 准备，压到整个 graph 几微秒。

代价同样不可妥协：

- 输入 shape / 执行参数 / 动态分支变了，要重新 capture（常常还要重新 instantiate）
- **VA 必须冻结**

## 6. 静态显存绑定：根因和 PyTorch 默认解法

`cudaMalloc` 把 **虚拟地址（VA）和物理页（PA）绑死**。Graph 节点里存的是指针值，所以 replay 期间这些 VA 不能被回收、也不能被别的分配占用。

PyTorch `CUDACachingAllocator` 用 **Pool Isolation** 保证这件事：

1. 进入 Graph capture 时，为该 Graph 建一个 **独立 memory pool**
2. capture 期间的 `torch.empty` / `torch.zeros` / autograd 中间变量都从该 pool 出
3. Graph pool 与全局 pool 隔离：Graph 占用的内存不会被其他分配回收，其他分配也不会占用 Graph 的地址

协议挂钩：`beginAllocateToPool` / `endAllocateToPool` / `releasePool`。

结果：地址稳定，但 **显存常驻**。多 shape、多执行配置时，每个 Graph 一份私有池，物理显存按 `sum(graphs)` 涨，而不是 `max(graphs)`。

## 7. 解绑思路一：CUDA VMM（zero-cuda-graph）

根因是 VA/PA 绑死。CUDA 10.2 起的 **Virtual Memory Management（VMM）** 把两者拆开：

- 预留 VA，不占物理显存
- 创建物理块（handle），按需 map 到任意 VA
- **VA 不变，换绑不同 PA**

### 7.1 四个 API

| API | 作用 | H100 中位数 |
| --- | --- | --- |
| `cuMemAddressReserve` | 预留 VA | ~1 μs |
| `cuMemCreate` | 创建物理块 handle | ~10–15 μs |
| `cuMemMap` | PA → VA | ~0.4 μs |
| `cuMemSetAccess` | 设访问权限 | ~77–98 μs |

`cuMemAddressReserve` 的 VA 是空的：只占虚拟地址空间。`cuMemMap` 之后才有物理后端。

落到 Graph 上的时间线：

```text
Capture 前   cuMemAddressReserve  →  稳定 VA（不占显存）
Capture 时   tensor 落在这些 VA 上，Graph 记下指针值
Replay 前    cuMemMap 正确的物理块到这些 VA
Graph 空闲   cuMemUnmap，物理块归还共享池，给其他 Graph 用
```

### 7.2 zcg 的设计要点

作者把上述思路做成对应用透明的 PyTorch Allocator：**zero-cuda-graph（zcg）**。`import zcg` 时，在第一次 CUDA 分配之前用 `changeCurrentAllocator()` 换成 `VMMAllocator`。

**双通道**（阈值默认 16MB，对应激活/碎片 vs 权重/KV Cache 的双峰）：

- **SmallAllocator（< 16MB）**：启动时 reserve 32GB VA；address-ordered best-fit；碰到未映射的 2MB 页再 `cuMemMap`；释放时 coalescing。
- **LargeAllocator（≥ 16MB）**：每次独立 reserve VA；从 16/32/64/128/256 MB 五档物理块贪心拼接（如 769MB = 3×256 + 1×16）；释放时 unmap 归还。大小池物理块严格隔离，避免大块被切碎后无法复用。

**PhysicalMemoryManager**：分配优先走 free list（避开 `cuMemCreate`）；释放回 free list 而不是立刻 `cuMemRelease`。OOM 时：按大小降序 purge → 全量 trim → 真 OOM。

**与 Graph 衔接的关键原语**：

```cpp
void vmm_remap(CUdeviceptr va, size_t size,
               const std::vector<CUmemGenericAllocationHandle>& old_handles,
               const std::vector<CUmemGenericAllocationHandle>& new_handles);
```

同一 VA 上 `cuMemUnmap` + `cuMemMap` + `cuMemSetAccess`。tensor 看到的地址不变，只换物理后端。因此：

- capture 录稳定 VA
- 换执行配置不必重新 capture，remap 后直接 `graph.replay()`
- Graph 空闲时 unmap，物理页回共享池

zcg 仍实现 PyTorch 的 pool isolation 协议，只是池背后的物理页可以共享。

### 7.3 VMM 的性能墙（H100 80GB）

| 操作 | 2 MB | 16 MB | 64 MB | 256 MB |
| --- | --- | --- | --- | --- |
| `cuMemAddressReserve` | 0.98 μs | 1.01 μs | 0.96 μs | 0.95 μs |
| `cuMemCreate` | 9.75 μs | 11.96 μs | 10.55 μs | 14.70 μs |
| `cuMemMap` | 0.43 μs | 0.44 μs | 0.45 μs | 0.47 μs |
| `cuMemSetAccess` | 77.00 μs | 77.16 μs | 77.48 μs | 97.61 μs |
| `cuMemUnmap` | 36.30 μs | 36.50 μs | 36.23 μs | 36.69 μs |
| `cuMemRelease` | 35.85 μs | 38.89 μs | 49.41 μs | 90.83 μs |

要点：

1. **`cuMemSetAccess` 是绝对瓶颈**，占 reserve→create→map→access 的 80%+（改 GPU 页表 access 位）。
2. `cuMemMap` 极便宜（~0.4 μs），**`cuMemUnmap` 贵（~36 μs）**，因为要 flush TLB。
3. `cuMemCreate` + `cuMemRelease` 往返 45–106 μs；release 的 p99 可达毫秒级（16MB p99 = 1193 μs）。热路径绝不能频繁 create/release。

作者结论：zcg 做了缓存 / 惰性释放来藏开销，但仍没解决碎片和性能；代码留在上家实习公司，**没有开源**。

## 8. 解绑思路二：Parameter Indirection（仍用 Graph）

VMM 解的是「物理页常驻」。换指针 / 换参数时，另一种想法是：**Graph 永远读固定地址，真实指针放在间接 buffer 里。**

灵感来自 [PyGraph](https://arxiv.org/abs/2503.19779)（Triton 编译期 LLVM pass 改 PTX）。原文尝试在 **SASS / cubin** 层做同样的事，不依赖编译器配合。

### 8.1 原理（sm70–sm89）

参数指针在 constant bank 0。朴素 SASS：

```text
LDC.64 R2, c[0x0][0x0]      ; 从 cbank 加载参数指针 x
LDG.E  R3, [R2 + offset]    ; 用 R2 当指针访存
```

在 `LDC.64` 后插入一次解引用：

```text
LDC.64 R2, c[0x0][0x0]      ; 槽里现在是「指向 buffer 的指针」
LDG.E.64 R2, [R2]           ; 多解引用一次，R2 才是真正的 x
LDG.E  R3, [R2 + offset]    ; 后续不变
```

host 把固定 buffer 地址写进参数槽，buffer 里放真实指针。Graph 捕获的 launch 永远读固定地址；换指针只改 buffer，不必重新 instantiate。

实现上：解析 cubin 的 `.nv.info.<kernel>`（`EIATTR_KPARAM_INFO`）定位哪些参数是指针、在 cbank 的 offset；用 CuAssembler 查表得到 `LD.E.64.SYS` 编码；注入后平移 ELF section / EXIT 偏移 / relocation。

### 8.2 Hopper+ 为什么翻车

sm90+ 指针从「朴素 64-bit 地址」变成 **128-bit 描述符**（基地址 + 长度 + 权限 + 缓存属性），装进 **uniform register（UR）**：

```text
LDCU.64 UR4, c[0x0][0x358]    ; 描述符 → UR4
LDC.64  R2, c[0x0][0x388]     ; 字节偏移 → R2
LDG.E R2, desc[UR4][R2.64]    ; 描述符 + 偏移 寻址，带 bounds check
```

设想的 `LD.E.64 UR4, [UR4]` 在 sm90+ 是非法指令。作者统计 libcublasLt 里所有写 UR 的指令，来源只有四类：cbank（`ULDC` / `LDCU.*`）、特殊寄存器（`S2UR`）、其他 UR、普通寄存器转换（`R2UR`）。**没有「从 device/global memory deref 进 UR」的指令。**

这是 ISA 硬约束：描述符含 bounds / 权限，若能从任意内存解引用出来，bounds check 形同虚设。所以 SASS 间接化在 Hopper / Blackwell 上是结构性死路。PyGraph 走编译期 PTX，厂商配合时更可持续。

## 9. Graph 相关方案怎么选

| | 默认 Graph + Pool Isolation | Graph + VMM（zcg） | Graph + Parameter Indirection |
| --- | --- | --- | --- |
| 解决什么 | launch overhead | 物理显存常驻 | 换指针要重新 instantiate |
| 侵入性 | 零（PyTorch 几行） | 换 Allocator，上层无感 | 改 cubin 或编译器 pass |
| 代价 | 每张 Graph 一份常驻显存 | `cuMemSetAccess` / unmap / 尾延迟 | sm90+ ISA 不允许 deref 进 UR |
| 开源 | PyTorch 内置 | **作者未开源** | PyGraph 有论文；原文 SASS 实现未作为完整项目放出 |

原文还有第三条路：**不用 Graph**，PTX 层融成 persistent kernel + GPU-Initiated 通信。那是另一条执行模型，不在本笔记范围。

一句话记忆：

- Graph 把多次 launch 收成一次 replay，本质是预填充的硬件调度描述符。
- 它 freeze 的是 **虚拟地址**，所以默认只能 pool isolation。
- 要共享物理页，就用 VMM 在同一 VA 上 remap；要换指针而不重实例化，就用间接参数。前者卡在 driver 页表开销，后者在 Hopper+ 卡在 ISA。

## 10. 要实现原文 VMM 方案还缺什么（非原文）

文章把 **思路** 讲清楚了。按这个去写一个能跑的 zcg，缺的是「接口契约」和「运行时状态机」，不是再缺几个 VMM API 名字。

### 10.1 和 Graph 真正咬合的状态机（最大缺口）

文里时间线是四步：reserve VA → capture → replay 前 map → 空闲 unmap。没写清的是 **谁在什么时候、对哪段 VA 调用这些操作**。

缺这些约定，实现会在几个点上分叉：

- **「Graph 空闲」怎么定义。** replay 是异步的。unmap 必须等这条 stream 上的 graph 跑完，否则是 use-after-unmap。缺：和 `cudaGraphLaunch` 的 event/stream 同步协议。
- **`vmm_remap` 的调用方。** 这是内部原语还是用户 API？谁持有 `old_handles` / `new_handles`？用户 tensor 往往不是 VMM handle，而是 `CUDACachingAllocator` 的指针，**没法直接 remap 上去**。
- **「换执行配置不必重新 capture」几乎没落地路径。** Graph 冻的是 **指针值**。若新输入不在 capture 时的 VA 上，要么 `copy_` 进静态 buffer（vLLM/xLLM 那套），要么输入本身也是 VMM 且能导出 handle。文章把 remap 写成换配置的充分条件，没写输入从哪来。
- **Pool isolation 和共享物理页怎么同时成立。** 协议要求 Graph 有私有 pool，zcg 又说物理页可交还。缺：每个 Graph pool 对应哪段 VA、unmap 后 VA 是否仍占用、下一张 Graph 是 map 到自己的 VA（xLLM：多 VA 同一 PA）还是复用同一 VA（zcg 文案）。这两种实现差很多，文章混着讲。
- **Capture 期间禁令。** capture 中 `cuMemUnmap` / `cuMemSetAccess` / `cuMemRelease` 是否合法，文章没提。PyTorch expandable segments 在 capture 里会禁止 unmap。你自己的 allocator 必须有同样的 guard，否则 capture 直接失败。

没有这套状态机，写出来的多半是「能 malloc 的 VMM allocator」，不是「Graph 可以不常驻显存」。

### 10.2 PyTorch allocator 协议只点了 3 个函数

`beginAllocateToPool` / `endAllocateToPool` / `releasePool` 远远不够。自定义 `CUDAAllocator` 还要处理：

| 缺口 | 为什么绕不开 |
| --- | --- |
| 完整虚函数表 | `malloc`/`free`/`recordStream`/`emptyCache`/`snapshot`/`getDeviceStats`/`recordHistory`……接口随 PyTorch 版本一直在加 |
| deleter / `DataPtr` | 释放路径、stream 亲和、跨 stream `record_stream` |
| 延迟释放 | 默认 caching allocator 用 event 做 deferred free；VMM unmap 更需要「GPU 用完再动页表」 |
| `changeCurrentAllocator` 时机 | 第一次 CUDA 分配之前；`import torch` 之后、cuBLAS 初始化之前怎么保证 |
| 和新接口的关系 | 较新 PyTorch 把 `markCaptureBegin/End` 和 `beginAllocateToPool` 拆开了；`use_mem_pool` 不是 capture |
| 和 expandable segments / `cudaMallocAsync` 互斥 | 两边都是全局 allocator，不能叠 |

文章只保证「`import zcg` 之后 `torch.empty` 走 VMM」。Graph、autograd、NCCL、expander 这些边角，一篇博客里都没给出行为。

### 10.3 VMM 驱动细节：对齐、属性和「何时能碰页表」

四个 API 的开销表有了，能写对调用序列还缺：

- **`cuMemGetAllocationGranularity`**：H100 上常见 2MB。所有 reserve/create/map 必须按这个对齐。SmallAllocator 的「2MB 页」是粒度还是自己选的，没定义。
- **`CUmemAllocationProp`**：location、type（pinned）、handle type、alloc flags。多卡还要 `CUmemAccessDesc` 的 peer。
- **`cuMemSetAccess` 的范围。** 77 μs 是整段还是按 2MB？能否对已 map 的 VA 只 set 一次、后续 remap 跳过？这是藏开销的关键，文章说「做了一系列优化」但 **一条优化都没写**。
- **unmap 与 TLB。** 正在跑的 kernel、peer 访问、NCCL 注册过的 buffer，unmap 后是 illegal access。缺：和 NCCL `register`、IPC、expandable segment 的交互。

这些不查 CUDA Driver API 文档 + 自己测，抄文章会在对齐和 capture 合法性上直接报错。

### 10.4 两个 allocator 的内部不变量几乎是空的

**SmallAllocator（32GB VA + best-fit）**

- 32GB 怎么来的？单卡 HBM 不够、多 Graph 同时 capture、还是拍脑袋？
- 这段 VA 是 **全局一份** 还是 **每 Graph pool 一份**？全局一份则各 Graph 地址不同，和「remap 到旧 VA」矛盾；每 pool 一份则 32GB×N 的 VA 规划完全没写。
- address-ordered best-fit 的数据结构、锁、和 stream-ordered 分配的关系。
- Graph capture 时中间 tensor free 再 alloc：VA 可以复用，但 **物理页能不能 unmap**？按 CUDA Graph 语义，capture 记过的地址在 replay 前必须一直有效（至少 VA 有效）。小块 coalescing 和「不能回收 Graph 用过的 VA」怎么切。

**LargeAllocator（5 档贪心拼接）**

- 贪心规则：优先大档？允许浪费多少？17MB、257MB、769MB 以外的例子。
- 多 handle 拼成一段 VA 后，`vmm_remap` 的 handle 向量怎么和这段 VA 对齐；新旧 handle 数量/大小不一致怎么办。
- 释放时「VA 段释放」：Graph 还活着时能不能释放 VA？按 Graph 语义是不能的。那 Large 的释放策略只适用于 eager，Graph 路径要另一套，文章没分。

**PhysicalMemoryManager**

- free list 按什么索引（size class？地址？）
- purge「按大小降序」会不会把下一张 Graph 马上要用的块打掉
- OOM 时 Graph 正在 replay、unmap 会不会把正在用的页回收掉

作者自己说碎片和性能没解决，但这部分 **失败模式也没描述**，复现不出他踩过的坑。

### 10.5 用户可见 API 和正确性边界

一个能用的 zcg 至少要回答：

1. 应用怎么表达「这张 Graph 要 replay 了，把物理页 map 回来」？
2. 怎么表达「这张 Graph 暂时不用了，把物理页还回去」？
3. 权重 / KV cache 走 LargeAllocator，激活走 Small，Graph 里两者都有——unmap 粒度是整 pool 还是按 tensor？
4. 多 stream、多线程、多 GPU 谁持锁？
5. `torch.cuda.memory_allocated()` / `max_memory_allocated` / snapshot 怎么报，否则没法调显存。

这些在文章里都是 0。

### 10.6 作者声称做过、但完全没写的优化

这是复现成本和原文差距最大的一块。没有这些，热路径会比默认 allocator 差一个数量级（单次 `cuMemSetAccess` 就 80 μs）：

- 如何避免每次 alloc 都 `SetAccess`
- 如何避免每次 free 都 `Unmap`
- Graph 来回切时，是保持 map、只在 OOM 时 unmap，还是每次切都 remap
- 物理块 cache 的命中率、分档是否够
- 碎片具体长什么样（VA 外部碎片 vs 5 档内部碎片）

### 10.7 若只想做一个「能验证想法」的最小原型

不必一次做透明全局 allocator。缺的信息里，**可以自己拍板** 的是：单设备、单 stream、固定几个 buffer、手动 `reserve → map → capture → unmap → remap → replay`。

**不能拍板、必须先设计清楚** 的是：

1. Graph 存活期间 VA 永不回收，只动 PA。
2. unmap/remap 与 stream 的 happens-before。
3. 输入是 copy 进静态 VA，还是输入也必须是 VMM handle。
4. capture 中禁止 unmap/setAccess。

和原文 zcg 的差别要心里有数：那是「替换全进程 PyTorch allocator + 双通道 + pool 协议 + 自动 remap」。文章在这一层只给了架构图，没有协议、没有代码、没有优化清单。文末 xLLM 是另一条更窄的路（多 VA 共享 PA、只服务 Graph capture），可参考状态机，但 **不是** 这篇文章描述的 zcg。

---

# 其他文献
## xLLM 的 `VMMTorchAllocator`（非原文）

> 以下不属于知乎原文，是对照开源实现做的备忘。
>
> 来源：[jd-opensource/xllm #912](https://github.com/jd-opensource/xllm/commit/37da582fb4127a6aeed85bed7684edfa44299dfb)（`feat: add VMMTorchAllocator to reuse multi shape graph buffer`）。

和 zcg 要解决的是同一件事：多 shape CUDA Graph 时，PyTorch private pool 让物理显存按 `sum(shape)` 涨。xLLM 走的是 **一份物理页、映射进多段 VA**：每个 shape 自己 capture 一套独立虚拟地址（Graph 指针互不冲突），物理 handle 则挂到所有 VA 上。结果是：

| | 默认 private pool | xLLM VMM |
| --- | --- | --- |
| 物理显存 | `sum(shape)` | `max(shape)` |
| 虚拟地址空间 | `max(shape)` | `sum(shape)` |

注意方向和 zcg **相反**：

| | 原文 zcg | xLLM `SharedVMMAllocator` |
| --- | --- | --- |
| VA | 固定，进程内不变 | 每个 shape 新开一段 VA |
| PA | Graph 空闲时 unmap，换绑到同一 VA | 同一组 handle 同时 map 进所有 VA |
| 换 shape | remap 后 replay **同一张** Graph | 每张 Graph 绑自己的 VA，replay 无额外开销 |
| 并发 | 物理页可在 Graph 间交还 | **同一 physical pool 的多张 Graph 不能同时跑**（会互相覆盖物理内容） |

推理 decode 本来就是选一个 bucket 再 replay 一张图，所以「不能并发」对 xLLM 可接受。Prefill / Decode 用不同 `physical_pool_id`，物理池隔离，互不抢页。

**三层结构**（`xllm/core/platform/`）：

```text
CudaGraphExecutorImpl
  reset_vmm_allocator_offset()     // capture 前切 VA
  c10::cuda::MemPoolContext          // 把后续分配路由进 VMM
        │
        ▼
VMMTorchAllocator                   // PyTorch CUDAAllocator 薄封装
  raw_alloc / raw_alloc_with_stream  → SharedVMMAllocator::allocate()
  raw_delete                         → no-op（capture 期内分配常驻）
        │
        ▼
SharedVMMAllocator                  // 真正管 VA / PA
  VirtualSpace[]                    // 每 shape 一段 VA
  PhyMemHandle[]                    // 共享物理块
  switch_to_new_virtual_space()     // 新 VA + 把已有 handle map 进去
  extend_mapping()                  // 物理不够时 create，并 map 到 *所有* VA
        │
        ▼
vmm_api  →  cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess
```

**Capture 流程**：

1. `reset_vmm_allocator_offset(physical_pool_id)` → `switch_to_new_virtual_space()`：`cuMemAddressReserve` 一段新 VA，把已有物理 handle 全部 `cuMemMap` 上去。
2. `c10::cuda::MemPoolContext(get_or_create_vmm_mempool(physical_pool_id, shape_id))`：该 scope 内的分配走 `VMMTorchAllocator`。
3. `graph->capture(...)`：中间 tensor 从当前 VA 的 bump offset 出。某 shape 比已有物理页更大时，`extend_mapping` 扩物理块并同步 map 到所有已有 VA。

开关：`FLAGS_enable_graph_vmm_pool`（关则退回每 executor 一个普通 graph pool）。

**输入侧另一半**：VMM 只管 capture 期中间显存。输入 / 输出用 `CudaGraphPersistentParam` 按 **max shape** 预分配一份，replay 时 `copy_` 到 buffer 前缀，再 `slice` 成 actual shape 喂给 forward。所以输入侧也是 `max(shape)`，不是每张图一份。

**和 zcg 比，读代码时记得这几条**：

- `VMMTorchAllocator` 本身 **不实现** `beginAllocateToPool`（调用会 `LOG(FATAL)`）。隔离靠外层的 `c10::cuda::MemPool`，不是替换全局 `CUDACachingAllocator`。
- `raw_delete` 是空操作：物理页 allocator 生命周期内不还，VA 也留到析构。文档自己标了：以后按 Graph 生命周期回收 VA。
- Capture 切 VA 的代价是 O(物理页数)——要把全部 handle map 进新空间，含 `cuMemSetAccess`。Replay 路径零额外开销。
- 每段 VA 大约按 1.125× 卡上显存预留（80GB 卡约 90GB VA）。48-bit VA 空间下，上千个 shape 理论上够用。
- 目前只接了 CUDA；ACLGraph / MLUGraph 架构留了口，VMM API 还没接。

相关文件：

- `xllm/core/platform/vmm_torch_allocator.h`
- `xllm/core/platform/shared_vmm_allocator.{h,cpp}`
- `xllm/core/runtime/cuda_graph_executor_impl.{h,cpp}`
- 设计说明在 #912 的 commit message / `docs/en/features/graph_mode.md`（「Multi-Shape Reusable Memory Pool」）
