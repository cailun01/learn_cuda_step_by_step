# 如何解决 CUDA Graph 的静态显存开销（上）

https://zhuanlan.zhihu.com/p/2031867129746679499
https://zhuanlan.zhihu.com/p/2052198027717300459

为什么我排得完美无缺的通算流水完全不 work？**kernel launch overhead**  是什么，如何解决？

作为 cudaGraph 文章的上半部分，我就来抛砖引玉一下：

1. 一次 `cuLaunchKernel` 到底做了多少事，开销从哪里来？
2. 解决 launch overhead 的两种思路：CUDA Graph vs MegaKernel。
3. 为什么 MegaKernel 理论上更优，实践中却很难普及？
4. CUDA Graph 的底层机制，以及它为什么必须绑定静态显存。
5. 如何用 CUDA VMM（Virtual Memory Management）解绑虚拟地址与物理内存，让 Graph 不再需要常驻显存。

而在下半部分，我会介绍一个更加优雅的做法。


---


## 1. CUDA Launch 的机制和开销

做过 GPU 性能优化的人，或多或少都碰过这样的场景：GPU kernel 本身跑得很快，但整体的 wall-clock 时间却被 CPU 端的算子下发速度拖慢了。

问题的根源往往在于：PyTorch 的封装很厚。每次 `torch.op()` 到 `cuLaunchKernel` 之间，有一条很长的调用链。

### 1.1 开销有多大

单次 `cuLaunchKernel` driver 调用的纯开销约为 2-5 μs。如果 workload 由大量 "小而快" 的 kernel 组成（每个只跑 10-100 μs），launch overhead 和实际执行时间处于同一数量级。问题是，这只是 driver 层面的开销。PyTorch 用户从 Python 层发起一个算子调用，要额外走过多层栈。

### 1.1.1 torch 的 dispatch 链条

从 `torch.matmul(a, b)` 到 `cuLaunchKernel`，中间要走过四层：

**Python 层** 

`torch.matmul(a, b)` 先进入 pybind11 封装的 C++ 函数入口。pybind11 解析 Python 参数列表，把 `PyObject*` 解包为 `at::Tensor`。如果输入是 list/tuple（如 `torch.stack(tensors, dim=0)`），pybind11就需要逐个元素遍历、类型检查、unbox。

**Dispatcher** 

解包后的 `at::Tensor` 进入 `c10::Dispatcher`。Dispatcher 读取 tensor 的 `DispatchKeySet`（包含 device type、layout、dtype 等信息），做动态分发：CUDA kernel？CPU fallback？Meta tensor？Dispatcher 查全局函数表，找到对应的 kernel 实现——通常是 `at::native::matmul_cuda`。Dispatcher 的设计支持插件式扩展（如 XLA、MLIR backend），代价是每次调用都做一次运行时查表。

**C++ 层准备** 

进入 CUDA kernel 之前，还有大量准备工作：参数合法性检查、shape broadcast、stride 计算、选择具体的 kernel variant。以 GEMM 为例，PyTorch 后端要根据 M/N/K 的大小、数据类型、是否转置，决定调用 CUTLASS 的哪个 tile config，还是直接走 cuBLAS。这个 "kernel selection" 不是免费的——它涉及多次条件分支和查找。

**Kernel launch** 

最终走到 `cudaLaunchKernel`，填充参数结构体（grid/block dims、shared memory、stream、kernel args），调用 driver API。driver 内部再做一次 pushbuffer，把命令写进 GPU 的 command queue。

### 1.1.2 Python-C++ 转换开销

上面说的每一层都有具体的 CPU 时间消耗：

- **GIL 开销** ：Python 调用 C++ 算子时，pybind11 在 GIL 保护下做 Python 对象到 C++ 对象的转换。
- **参数打包** ：PyTorch 的 C++ API 接受 `at::Tensor`，但需要实例化。 
- **返回值的 boxing** ：C++ 层执行完后，`at::Tensor` 要重新包装成 `THPVariable` 返回给 Python。
- **动态分派开销** ：PyTorch 每次调用都要查 `DispatchKeySet`、查全局函数表。

这还只是所有从pytorch下发都需要走的路，就更别说训练&推理框架为了支持各种各样功能，在python侧写的各种屎山代码了。


---


## 2. 解决 Launch Overhead 的两种思路

就我所知，有两条路线能解决overhead：CUDA Graph和算子融合 mega kernel

### 2.1 CUDA Graph

CUDA Graph hack了kernel launch的行为，它让多个kernel可以用一次cuda driver调用就直接排到 gpu 执行队列中，避免了各种cpu侧的开销。

CUDA Graph 提供了三个核心 API：

- **`cudaStreamBeginCapture`** ：开始录制，stream 上的后续操作不会真正执行，而是被记录为图节点。
- **`cudaStreamEndCapture`** ：结束录制，返回一个 `cudaGraph_t` 对象，包含所有被捕获的操作及其依赖关系。
- **`cudaGraphLaunch`** ：执行已实例化的图，一次性把所有 kernel 的 launch 信息提交给 GPU。

从 CPU 的角度看，原本多次独立的 `cuLaunchKernel` 调用，现在变成 **1 次 `cudaGraphLaunch`** 。驱动只需要做一次 pushbuffer 提交，GPU 的 Command Processor 就能按预录制的顺序自动调度所有 kernel。

**优势** ：

- **零侵入** ：不需要改算子实现，不需要重新编译模型。PyTorch 里几行代码就能用上。
- **生态成熟** ：PyTorch (`torch.cuda.CUDAGraph`)、TensorRT、ONNX Runtime 都支持。
- **调度优化** ：因为 Graph 知道完整的依赖关系，运行时可以进行 kernel overlap、内存传输与计算并行等优化。

**代价** ：

- **静态显存绑定** ：replay 时所有 tensor 的地址必须与 capture 时完全一致。这意味着 graph 占用的内存不能释放，也不能被其他 graph 复用。
- **灵活性差** ：如果输入 shape 变了、执行参数变了、或者计算图有动态分支，就需要重新 capture。

### 2.2 算子融合与 MegaKernel

与 Graph 的 "录制-重播" 思路不同，MegaKernel 走另一条路：**既然 launch 次数多是因为 kernel 数量多，那把 kernel 数量减少到 1 个。** 

### 2.2.1 算子融合：编译期的局部优化

算子融合是最轻量级的 MegaKernel 形式。编译器（如 TVM、Triton、XLA）在生成代码时，把相邻的、数据依赖紧密的算子合并到同一个 kernel 里。典型融合模式：

- **横向融合（Horizontal Fusion）** ：多个独立的 element-wise 操作共享同一个输入，合并成一个 kernel 同时计算。
- **纵向融合（Vertical Fusion）** ：把 producer 和 consumer 合并。例如 `layernorm → linear` 可以融合成 `fused_layernorm_linear`，避免中间结果写回 global memory。

融合的好处：减少了 kernel 数量，也就减少了 launch 次数；同时消除了中间结果的 global memory 读写，提升了内存带宽利用率。

但传统编译器融合有天花板：通常只能合并相邻的、简单的算子。对于复杂计算结构（如 Attention 中的 QKV split、rotary embed、score matmul、softmax、value matmul），整个 Attention 算子本身就是一个巨大的 "融合块"，编译器很难再把它和前后的 LayerNorm、FFN 进一步融合。

### 2.2.2 MegaKernel：软件硬化工艺

MegaKernel 是算子融合的终极形态：把整个计算流程（或一个完整的 layer）编译成 **单一的一个 persistent kernel** 。

以 Persistent Kernel 类方案（如 Mirage MPK）为例，其工作方式大致如下：用户在高层 API 中定义计算图（如 `rmsnorm_linear_layer`、`attention_layer`），系统根据计算图生成一段完整的 CUDA C++ 代码，包含所有算子的 fused 实现，然后调用 `nvcc` 编译成共享库。运行时只 launch **一次**  这个 kernel。Kernel 内部维护一个 task queue 和 event 机制，按调度顺序执行不同的子任务（如 matmul、attention、elementwise），全部在同一个 kernel 内完成。

**优势** ：

- **极致低延迟** ：只 launch 一次，彻底消灭了 CPU launch overhead。
- **全局调度优化** ：所有算子在一个 kernel 内，可以通过scratchpad甚至寄存器传递中间结果；scheduler 可以根据硬件状态动态调整任务分配。

**局限** ：

- **通用性差** ：每个计算结构都需要单独生成和编译，pass也难写，难以像 Graph 那样 "一键套用"。
- **硬件资源争抢** ：不同算子的最优并行策略可能冲突，不是所有算子都可以做融合。
- **编译器行为无法预料** : 对于90%的算子工程师来说，nvcc都是黑盒，各种微观的执行行为都无法预料。

### 2.3 两条路线的对比

| 维度   | CUDA Graph                    | MegaKernel                   |
| ---- | ----------------------------- | ---------------------------- |
| 核心思路 | 录制 launch 序列，replay 跳过 CPU 准备 | 融合所有算子为一个 kernel，只 launch 一次 |
| 侵入性  | 低，不改算子实现                      | 高，需要重新生成/编译 kernel           |
| 易用性  | 高，PyTorch 几行代码                | 低，需要专用编译器和 runtime           |
| 灵活性  | 中，shape 变化需 re-capture        | 低，计算结构变化需重新编译                |
| 优化空间 | 有限，只能做调度级优化                   | 大，可做跨算子的全局优化                 |
| 主要代价 | 静态显存绑定                        | 编译复杂、通用性差、资源冲突               |

从工程落地的角度看，**CUDA Graph 是更务实的选择** ：足够简单，收益足够明显，不需要触碰算子实现, 对于多年不接触本科数学的infra工程师，如果能用好CUDA Graph，已经能把MFU等指标打到很高的水平了。但 Graph 的静态显存绑定是一个不容忽视的代价，尤其对于需要支持多种输入尺寸、多种执行参数变体的服务。

MegaKernel 理论上能提供更极致的性能，但实践中往往面临编译器不成熟的问题，不知道多少年以后能够解决。如果有编译器能提供for loop这种级别的原语优化，而不是图级别的优化就好了(难道是[luminal](https://github.com/luminal-ai/luminal)**？）** 


---


## 3. MegaKernel 的尝试与瓶颈

MegaKernel 的思路非常诱人：把整个计算流程编译成一个 persistent kernel，只 launch 一次，从根本上消灭 CPU launch overhead。学术界和工业界在这条路线上做了不少探索，以 Persistent Kernel 为代表的工作（如 Mirage MPK）是其中一类方案。

但 MegaKernel 并没有像 CUDA Graph 那样成为 GPU 优化的 "标配"。为什么理论上更优的方案，在实践中难以普及？

### 3.1 Persistent Kernel

在深入讲局限性之前，先快速了解 Persistent Kernel 类方案是怎么工作的。

这类方案的核心流程可概括为四步：

**① 高层计算图定义** ：用户通过 Python API 定义计算图（如一个 transformer layer 的完整前向）。 **② C++ 代码生成** ：系统遍历计算图结构，生成一份完整的 CUDA 代码，包含所有算子的 fused 实现，以及内部的 task graph 重建、kernel 初始化、任务分发等逻辑。 **③ nvcc 编译** ：生成的 `.cu` 文件通过 `nvcc` 编译成共享库（`.so`）。 **④ Persistent 执行** ：运行时只 launch 一次这个 persistent kernel。Kernel 内部维护 task queue 和 event 机制，按调度顺序执行不同子任务，全部在同一个 kernel 内完成。CPU 只需要发一次 launch 命令。

Mirage Persistent Kernel 的工程实现相当精巧，但它也集中暴露了 MegaKernel 路线的结构性困难。

### 3.2 MegaKernel 为什么难：三重瓶颈

### 瓶颈一：nvcc 闭源，无法精确控制资源

Persistent Kernel 生成的 CUDA 代码最终还是要经过 `nvcc → ptxas → SASS` 的编译链路。而 **nvcc 的后端（ptxas）是闭源的** 。这意味着：

- **寄存器分配不可控** ：你希望某个 critical path 的 kernel 多用寄存器减少 spilling，但 ptxas 的启发式分配可能做出相反的决定。
- **指令调度不可控** ：ptxas 的 instruction scheduler 对 warp-level 并行有自己的理解，但它不了解你的 task graph 结构。可能把两个独立 task 的指令交错在一起，导致流水线气泡。
- **Shared memory 布局受限** ：虽然可以通过 `__shared__` 显式分配，但编译器对 bank conflict 的优化、对 dynamic shared memory 的处理，仍然存在黑盒。

更根本的问题是：**MegaKernel 的代码生成器在和 nvcc "博弈"** 。生成器假设 "我生成了正确的 CUDA 代码，nvcc 会把它编译成高效的 SASS"，但实际上 nvcc 的优化目标（通用性）和 MegaKernel 的目标（特定 task graph 的极致性能）并不一致。这不是编译器能自动解决的。

### 瓶颈二：计算密集型与访存密集型算子的融合困境

这是 MegaKernel 最致命的理论限制。

GPU 上不同类型的算子，最优并行策略完全不同：

| 算子类型                             | 瓶颈        | 最优策略                                                                        |
| -------------------------------- | --------- | --------------------------------------------------------------------------- |
| 计算密集型（GEMM）                      | 算力（FLOPS） | 占用尽可能多的 SM，每个 SM 上高寄存器用量、复杂的 warp-level 协作（如 CUTLASS 的 warp-specialized 模式） |
| 访存密集型（LayerNorm、Activation、RoPE） | 内存带宽      | 低寄存器用量、高 occupancy、简单的 element-wise 并行                                      |
| 通信密集型（AllReduce、NCCL）            | 互联带宽      | 需要与计算 overlap，或者专门的 communication warp                                      |

把它们塞进**同一个 kernel**  时，冲突就出现了：

- GEMM 需要大量寄存器和 shared memory，导致 SM occupancy 降低；但 element-wise 算子需要高 occupancy 来隐藏内存延迟。**两者共享同一套 SM 资源，互相拖累。** 
- Attention 中的 online softmax 需要跨 warp 同步（warp shuffle、shared memory reduction），而 MoE 的 routing 需要动态任务分发（不同输入走不同 expert）。**同步模式完全不同，硬融合导致严重负载不均衡。** 
- AllReduce 需要 NVLink / IB 通信，而计算需要 SM 的 CUDA core。通信和计算的 overlap 在独立 kernel 中可以通过 multi-stream 实现，但在 single kernel 中，需要 warp-specialized 方式分配 "communication warps" 和 "compute warps"，代码复杂度剧增。

Persistent Kernel 类方案的应对方式是 **task-based 调度** ：每次只执行一个 task（如一个 GEMM tile 或一个 LayerNorm block），执行完通过 event counter 同步，再取下一个 task。这缓解了资源冲突，但代价是：

- **Task dispatch overhead** ：每次切换 task 要从 global memory 读 task descriptor、检查 dependency event、更新 completion counter。虽然比 CPU launch 快，但相比纯硬件调度的独立 kernel launch，仍然不是零成本。
- **Locality 损失** ：GEMM 的 warp-specialized 策略依赖同一个 block 内的 warp 长期协作。如果 task dispatch 把不同 task 分配给同一个 block 的不同迭代，协作模式被打破。

### 瓶颈三：通用性与工程维护成本

MegaKernel 是**计算图特化的** 。为某个模型结构生成的 MegaKernel，不能直接用给另一个结构不同的模型，因为：

- 计算结构不同（Dense FFN vs MoE、不同 Attention 变体）
- 融合模式不同（哪些层可以 fuse、哪些必须分开）
- 硬件目标不同（Hopper 的 TMA vs Blackwell 的 TMEM / PDL）

以 Persistent Kernel 类方案为例，每个模型都需要专门的构建配置，硬编码每层的 grid/block 配置、task 注册顺序、tensor partition 方案。这意味着：

- 新模型接入需要手写配置，不能自动从 PyTorch model 转换。
- 超参数调优（grid_dim、block_dim、worker/scheduler 比例）需要针对不同 GPU 架构重新实验。
- 调试困难：persistent kernel 一旦卡住，传统的 CUDA profiler（如 Nsight Compute）很难定位是哪一个 task 出了问题。

这个代价在我看来是其在现实场景下无法落地的原因。

### 3.3 MegaKernel 的适用边界

MegaKernel 并非万能药。它最适合的场景：

- **计算结构固定** ：如 production 中的单一模型服务，不会频繁更换计算图。
- **延迟极度敏感** ：如低延迟实时计算，每毫秒都很宝贵（TileRT：[https://github.com/tile-ai/TileRT](https://github.com/tile-ai/TileRT)是不错的参考）。
- **有专门的老师傅** ：投入人力维护计算图特定的配置和调参。


---


## 4. CUDA Graph — 普适但不好用

MegaKernel 面临编译复杂度高、通用性差、资源冲突等多重瓶颈。有没有一种方案，既能享受 "单次提交、多次执行" 的低 launch overhead，又不需要重写算子、不需要计算图特化编译？

CUDA Graph 就是这样的方案。核心思想一句话：**把 CPU 端的 launch 准备工作提前做完，运行时只负责 "播放"。** 

这一章从机制层面理解 Graph 是怎么工作的，然后聚焦它的核心代价——静态显存绑定。

### 4.1 Graph 的核心机制：Capture → Instantiate → Launch

CUDA Graph 的生命周期分三个阶段。可以借助 ROCm/HIP 的公开文档（ROCr Runtime）来理解其底层实现，因为 AMD 的 HIP Graph 与 NVIDIA 的 CUDA Graph 在 API 层面几乎一一对应，底层机制也高度相似。

### 4.1.1 Capture：录制操作序列

Graph 的 capture 语义是：当你调用 `cudaStreamBeginCapture` 时，CUDA Runtime 进入捕获模式。此后所有提交到该 stream 的操作——`cudaLaunchKernel`、`cudaMemcpyAsync`、`cudaMemsetAsync` 等——**不会真正执行** ，而是被记录为图中的一个**节点（node）** ，节点之间的先后顺序形成**边（edge）** ，最终构成一张**有向无环图（DAG）** 。

PyTorch 中对应的用法是通过 `torch.cuda.CUDAGraph` 对象，在 capture 模式下执行前向传播，Runtime 自动记录所有 CUDA 操作。

Capture 的关键在于：**它记录的不是 "操作的结果"，而是 "操作的描述"** 。对于一个 kernel launch 节点，Graph 保存：

- Kernel 函数指针
- Grid / Block 维度
- Shared memory 大小
- 参数指针（注意：是**指针值** ，不是参数内容）
- 输入输出内存地址

这意味着 Graph replay 时，kernel 看到的内存地址必须与 capture 时**完全一致** 。这是 Graph 所有显存问题的根源。

### 4.1.2 Instantiate：实例化可执行图

捕获得到的 `cudaGraph_t` 只是一个 "模板"，还不能直接执行。需要调用 `cudaGraphInstantiate` 把它转换成 `cudaGraphExec_t`（可执行图）。

Instantiate 阶段做很多重要的预处理：

- **依赖验证** ：检查 DAG 中是否存在环，检查节点之间的内存依赖是否合法。
- **资源预分配** ：为每个 kernel launch 节点预分配 QMD、semaphore、Const Bank 槽位。这些资源在 instance 时就从 pool 中取出并初始化好，replay 时不需要再申请。
- **命令序列生成** ：把 DAG 转换成 GPU Command Processor 能够直接消费的命令序列。

> 以下展示的是 **AMD HSA 的公开 AQL Packet（Architected Queuing Language Packet）结构** ，用于类比理解 GPU 调度原语的设计。NVIDIA 的具体实现不公开，但逻辑相似。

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

CUDA Graph 的 Instantiate 阶段本质上就是预先生成一组类似 AQL Packet 的硬件调度描述符，并按依赖关系排好序。Replay 时，驱动只需要把这组描述符一次性提交给 GPU，Command Processor 就能按顺序自动执行，无需 CPU 反复介入。

### 4.1.3 Launch / Replay：一次提交，全自动执行

Instantiate 完成后，执行 Graph 只需要一次 API 调用（`g.replay()` 或 `cudaGraphLaunch(graphExec, stream)`）。

从 CPU 的角度看，这只是一次 pushbuffer 提交。GPU 收到命令后，Command Processor 按预录制的顺序依次调度每个 kernel，不需要 CPU 再介入。kernel 之间如果有依赖（比如下一个 kernel 需要等上一个 kernel 的内存写入可见），则通过硬件级别的 memory fence 和 semaphore 机制保证。

**性能收益** ：

- CPU launch overhead 从 "每个 kernel 几百微秒" 降到 "整个 graph 几微秒"。
- GPU 的 kernel 执行可以做到**背靠背（back-to-back）** ：上一个 kernel 刚结束，下一个 kernel 的 warp 就已经准备好进入 SM，几乎没有空闲间隙。

### 4.2 Graph 的代价：静态显存绑定

CUDA Graph 的机制决定了它有一个不可妥协的约束：**replay 时所有 tensor 的虚拟地址必须与 capture 时完全一致。** 

因为在 capture 阶段，Graph 节点保存的是**指针值** 。如果 replay 时某个 tensor 被 free 后又重新分配到了不同的地址，kernel 读到的是错误的指针，结果必然是 SEGV 或静默的数据损坏。

### 4.2.1 Pool Isolation：PyTorch 的默认解法

PyTorch 的 CUDA Memory Allocator（`CUDACachingAllocator`）为了支持 Graph，引入了 **Pool Isolation**  机制：

- 当进入 Graph capture 时，Allocator 会为这个 Graph 创建一个**独立的 memory pool** 。
- Capture 期间的所有分配（`torch.empty`、`torch.zeros`、autograd 中间变量）都从这个 pool 中出。
- Graph 的 pool 与全局 pool **隔离** ：Graph 占用的内存不会被其他分配回收，其他分配也不会占用 Graph 的地址。

这样做保证了地址稳定，但代价是**内存常驻** ：

### 4.3 小结与过渡

CUDA Graph 通过 Capture-Instantiate-Replay 机制，把多次 kernel launch 的 CPU 开销压缩到几乎为零。它的底层本质是一套预填充的硬件调度描述符（类比 HSA AQL Packet），GPU Command Processor 可以按序自动执行，无需 CPU 反复介入。

但这份简单是有代价的：**Graph 要求虚拟地址在 capture 和 replay 之间保持不变** ，导致 PyTorch 只能为每个 Graph 隔离独立的 memory pool，内存常驻不可复用。


---


## 5. 用 VMM 解除 Graph 的静态显存绑定

问题的根因是：传统 `cudaMalloc` 把虚拟地址和物理内存绑死了，导致 CUDA Graph 只能依赖 pool isolation 来保证地址稳定，进而造成显存常驻。

CUDA 从 10.2 开始引入了 **Virtual Memory Management（VMM）** 。它把 "虚拟地址空间" 和 "物理内存" 彻底拆成两个独立概念，让我们可以：

- **预留虚拟地址** ，不占任何物理显存；
- **创建物理内存块** ，按需映射到任意虚拟地址；
- **在不改变虚拟地址的前提下** ，换绑不同的物理内存。

这一章介绍 zero-cuda-graph（zcg）——一个完全基于 VMM 的 PyTorch Allocator，它利用虚拟/物理解耦，让 CUDA Graph 的 replay 不再需要常驻专属显存。

### 5.1 VMM 核心 API：四步解耦

VMM 的核心可用四个 API 概括：

| API                 | 作用               | 开销（H100 中位数） |
| ------------------- | ---------------- | ------------ |
| cuMemAddressReserve | 预留一段虚拟地址空间       | ~1 μs        |
| cuMemCreate         | 创建一块物理内存（handle） | ~10-15 μs    |
| cuMemMap            | 把物理内存映射到虚拟地址     | ~0.4 μs      |
| cuMemSetAccess      | 设置虚拟地址的访问权限      | ~77-98 μs    |

**关键洞察** ：`cuMemAddressReserve` 预留的 VA 是 "空的"——只占用虚拟地址空间，不消耗物理显存。只有 `cuMemMap` 之后，这段 VA 才有物理后端。

这意味着我们可以：

1. **Capture 前** ：用 `cuMemAddressReserve` 预留好所有 tensor 需要的虚拟地址。
2. **Capture 时** ：tensor 分配在这些稳定的 VA 上，Graph 节点记录下的指针值永远不会变。
3. **Replay 前** ：把正确的物理内存 `cuMemMap` 到这些 VA 上（如果之前 unmap 过）。
4. **Graph 空闲时** ：`cuMemUnmap` 掉物理内存，归还到共享池中，供其他 Graph 使用。

### 5.2 zero-cuda-graph 的整体设计

zcg 的目标是把上述思路落地为一个**对应用完全透明** 的 PyTorch Allocator。用户只需要在脚本开头 `import zcg`，之后所有的 `torch.empty()`、`torch.zeros()`、autograd 中间变量分配都会自动走 VMM 路径。

### 5.2.1 Allocator 替换机制

PyTorch 的内存分配通过一个全局的 `c10::cuda::CUDACachingAllocator` 指针管理。这个指针在**第一次 CUDA 分配之前** 可以通过 `changeCurrentAllocator()` 原子替换。

zcg 利用了这个机制：`import zcg` 时，C++ 扩展自动注册 `VMMAllocator`，替换掉默认的 `CUDACachingAllocator`。此后上层完全无感知——`torch.empty()` 的返回值看起来和普通指针没有任何区别，但底层已经从 `cudaMalloc` 切换到了 VMM。

```python
 import zcg
 import torch
 ​
 x = torch.randn(1024, 1024, device="cuda")  # 走 VMM 分配
```

### 5.2.2 双通道分配策略

深度学习工作负载中的张量大小呈明显的**双峰分布** ：大量 1KB-10MB 的小张量（激活值、临时缓冲区、梯度碎片），和少量 16MB-数百 MB 的大张量（权重、KV Cache）。

zcg 用一个可配置的阈值（默认 16MB）将分配请求路由到两条独立路径：

**SmallAllocator（< 16MB）** 

- 启动时一次性 `cuMemAddressReserve` 32GB 虚拟地址空间（不占显存）。
- 内部维护 address-ordered best-fit 空闲链表做 sub-allocation。
- 当分配触及未映射的 2MB 页面时，向物理内存池申请一个 2MB 块并 `cuMemMap`。
- 释放时做相邻空闲区间的 coalescing 合并。

这个设计的优点是地址空间紧凑连续，locality 好，同时物理内存是弹性的——只有真正被用到的页面才有物理后端。

**LargeAllocator（≥ 16MB）** 

- 每次分配独立 reserve 一段 VA。
- 从 5 个固定档位（16/32/64/128/256 MB）的物理块池中，通过**贪心算法** 拼接出所需大小。例如 769MB = 3×256MB + 1×16MB。
- 释放时 `cuMemUnmap` 所有物理块归还池中，VA 段释放。

两个池的物理块严格隔离：大块永远不会被拆碎给小分配用——如果一个 256MB 块被切出 1MB 给小 tensor，剩下的 255MB 就变成了难以复用的碎片。

### 5.2.3 物理块生命周期管理

`PhysicalMemoryManager` 是所有物理内存的唯一入口和出口。

- **分配时** ：优先从 free list 复用物理块（命中即可跳过 `cuMemCreate`）。
- **释放时** ：物理块回到 free list，而不是立即 `cuMemRelease`——这是第一层惰性。
- **OOM 时** ：三级回收策略：

1. **选择性 purge** ：按大小降序释放 free list 中的物理块，释放到够用就停。
2. **全量 trim** ：清空所有缓存物理块。
3. **真 OOM** ：抛出异常。

### 5.2.4 CUDA Graph 池隔离与 VMM Remap

zcg 完整支持 PyTorch 的 CUDA Graph pool isolation 协议（`beginAllocateToPool` / `endAllocateToPool` / `releasePool`）。但在此基础上，它提供了一个关键的原语：

```cpp
 void vmm_remap(CUdeviceptr va, size_t size,
                const std::vector<CUmemGenericAllocationHandle>& old_handles,
                const std::vector<CUmemGenericAllocationHandle>& new_handles);
```

这个函数在同一虚拟地址上执行 `cuMemUnmap` + `cuMemMap` + `cuMemSetAccess`。所有引用这段 VA 的 tensor 完全无感知，因为地址没变，只是背后的物理块换了。

**这正是 CUDA Graph 的理想路径** ：

- Capture 阶段：tensor 分配在 VMM 管理的 VA 上，Graph 记录下稳定的指针值。
- 不同执行配置切换时：不需要重新 capture Graph，只需要把新输入对应的物理内存 remap 到旧的 VA 上，然后直接 `graph.replay()`。
- Graph 空闲时：unmap 物理块，内存归还共享池。

### 5.3 VMM 不是银弹：性能代价与优化

VMM 给了虚拟/物理解耦的能力，但这些 API 调用本身有开销。如果每次 `torch.empty()` 都要走一遍 reserve → create → map → setAccess 的完整链路，性能会远差于默认 allocator 的 free-list 命中路径。

### 5.3.1 Raw API 开销剖析

以下是在 **NVIDIA H100 80GB HBM3**  上的测量结果：

| 操作                  | 2 MB     | 16 MB    | 64 MB    | 256 MB   |
| ------------------- | -------- | -------- | -------- | -------- |
| cuMemAddressReserve | 0.98 μs  | 1.01 μs  | 0.96 μs  | 0.95 μs  |
| cuMemCreate         | 9.75 μs  | 11.96 μs | 10.55 μs | 14.70 μs |
| cuMemMap            | 0.43 μs  | 0.44 μs  | 0.45 μs  | 0.47 μs  |
| cuMemSetAccess      | 77.00 μs | 77.16 μs | 77.48 μs | 97.61 μs |
| cuMemUnmap          | 36.30 μs | 36.50 μs | 36.23 μs | 36.69 μs |
| cuMemRelease        | 35.85 μs | 38.89 μs | 49.41 μs | 90.83 μs |

几个关键发现：

1. **`cuMemSetAccess` 是绝对瓶颈** 。它占了完整链路（reserve→create→map→access）耗时的 **80% 以上** 。这个开销来自 driver 内部修改 GPU 页表的 access permission 位。
2. **`cuMemMap` 极其便宜（0.4 μs），但 `cuMemUnmap` 很贵（36 μs）** 。因为 unmap 需要 flush TLB。
3. **`cuMemCreate` + `cuMemRelease` 往返 45-106 μs** ，且 release 的 p99 尾部延迟可达 **毫秒级** （实测 16MB 的 p99 为 1193 μs）。热路径上绝对不能频繁调用它们。

### 5.4 小结

zero-cuda-graph 的核心思路是利用 CUDA VMM API 的虚拟/物理解耦能力，构建一个完全透明的 PyTorch Allocator。它让 CUDA Graph capture 时录制的虚拟地址在整个进程生命周期内保持不变，而物理内存可以在背后自由 remap 和共享。但 `cuMemSetAccess` 的瓶颈性能、`cuMemUnmap` 的 TLB flush 代价、以及 driver 层面的尾部延迟抖动，仍然是 VMM 路线需要面对的现实约束。

对于追求 "开箱即用" 的服务体验来说，**zcg + CUDA Graph 的组合提供了一个务实的中间地带** ：既享受了 Graph 的低 launch overhead，又没有静态显存常驻的包袱。

不过非常遗憾的是，尽管目前zero-cuda-graph做了一系列优化来隐藏开销，但还是无法解决碎片化/性能的问题。（不过最主要的是我把这个项目的所有代码落在上家实习的公司了，现在得重新实现😂）


---


## 结语与预告

zero-cuda-graph 展示了一种可能：不修改模型代码、不重新编译算子，只需要换一个 Allocator，就能让 CUDA Graph 的物理内存动态共享。

但这只是一次原始尝试。在下半部分，我将介绍另一条更具野心的路线

### 参考

[1] Mirage: Compiling LLMs into a MegaKernel via Persistent Kernels: [https://github.com/mirage-project/mirage](https://github.com/mirage-project/mirage)

[2] Deep learning at the speed of light. :[https://github.com/luminal-ai/luminal](https://github.com/luminal-ai/luminal)

[3]TileRT: Tile-Based Runtime for Ultra-Low-Latency LLM Inference:[https://github.com/tile-ai/TileRT](https://github.com/tile-ai/TileRT)

[4] NVIDIA. CUDA C++ Programming Guide [https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)

[5] NVIDIA. CUDA Driver API — Virtual Memory Management [https://docs.nvidia.com/cuda](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)

# 如何解决 CUDA Graph 的静态显存开销（下）

接上文：如何解决 CUDA Graph 的静态显存开销（上）

VMM 能通过控制物理内存映射来消除 CUDA Graph 的静态显存占用，但接口本身不够快。上一篇实测，cuMemSetAccess 单次约 77–98 μs，cuMemCreate + cuMemRelease 往返 45–106 μs，release 的 p99 尾部延迟甚至能到毫秒级。

本文聊两条更 hacking 的绕路。

**路线一（SASS 重写）** ：在 cubin 二进制层面改造 kernel，把指针参数改成"指针的指针"（Parameter Indirection），从根上消灭"换参数要重新实例化"。灵感来自 PyGraph [1]——他们在 Triton 编译期用 LLVM pass 做同样的事，我选在 SASS 层做。这条路在 sm70–sm89 上可以跑通，但在 Hopper/Blackwell 上直接翻车。

**路线二（PTX 融合 + GPU-Initiated 通信）** ：干脆不用 Graph。整条流水融合成一个 persistent kernel，算子之间用硬件 grid 同步替代 host 的依赖管理，GPU 自己发 copy engine 和网络通信，替代 host 驱动的 cudaMemcpy 及其他操作。

## 1. 预备知识：CUDA kernel 的编译产物

### 1.1 三级编译

```text
  your_kernel.cu
       │  nvcc（前端：语法解析、AST、优化）
       ▼
  your_kernel.ptx      ← PTX：虚拟 ISA，文本格式，无限虚拟寄存器
       │  ptxas（后端：寄存器分配、指令调度、控制码计算）
       ▼
  your_kernel.cubin    ← SASS：真实硬件 ISA，二进制，固定物理寄存器
       │  driver 加载到 GPU
       ▼
  GPU 执行
```

PTX 是虚拟 ISA，文本格式，用无限虚拟寄存器（`%r0`、`%r1`、…），设计目标是跨代兼容。SASS 是真实硬件执行的二进制指令，每条 8 字节（sm7x+）：低 32 位是指令主体（opcode + 寄存器号 + 立即数），高 32 位是控制码（stall count / yield / wait-barrier / read-barrier），由 ptxas 根据数据依赖图自动计算。

### 1.2 cubin 的 ELF 结构

cubin 是 ELF 文件。每个 kernel 对应几个 section：

| Section                      | 内容                                                  |
| ---------------------------- | --------------------------------------------------- |
| .text.&lt;kernel&gt;         | SASS 指令字节流，8 字节一条                                   |
| .nv.info.&lt;kernel&gt;      | kernel 元数据：寄存器数、shared memory 大小、参数布局、EXIT/bar 偏移列表 |
| .nv.constant0.&lt;kernel&gt; | constant bank 0 的初始数据（kernel 参数在 launch 时写到这里）      |
| .rel.text.&lt;kernel&gt;     | 重定位条目（如果有符号引用）                                      |

`.nv.info.<kernel>` 用 NVIDIA 私有的 EIATTR 格式编码元数据，包括参数类型和在 constant bank 中的偏移——这是后面定位"哪些参数是指针"的依据。

## 2. 路线一：SASS 指针重写

### 2.1 设想：Parameter Indirection

灵感来自 PyGraph [1]。其核心思路是 Parameter Indirection：把 kernel 的每个指针参数从"直接传值"改成"传一个间接指针"，kernel 内部多解引用一次。cudaGraph 捕获的 launch 永远读固定地址，换指针只需更新间接 buffer 的内容，graph 不需要重新实例化。

PyGraph 在 Triton 编译期用 LLVM pass 改写 PTX。如果在 SASS 层做同样的事，不依赖编译器配合，理论上对任何 nvcc 产出的 kernel 都适用。

一个朴素 kernel 的 SASS（sm75）长这样：

```text
  LDC.64 R2, c[0x0][0x0]      ; 从 constant bank 0 的 offset 0 加载参数指针 x
  LDG.E  R3, [R2 + offset]    ; 用 R2 当指针访存
```

参数指针的值存在 `c[0x0][0x0]`——constant bank 0 的一个 8 字节槽位，host 在 launch 时把指针值写进去。

如果在 `LDC.64` 后面插入一条解引用指令：

```text
  LDC.64 R2, c[0x0][0x0]      ; 参数槽里现在装的是"指向 buffer 的指针"
  LDG.E.64 R2, [R2]           ; ★ 多解引用一次，R2 现在才是真正的 x 地址
  LDG.E  R3, [R2 + offset]    ; 后续完全不变
```

host 把固定地址的 buffer 地址传进参数槽，buffer 里放真实的指针值。cudaGraph 捕获的 launch 永远读固定地址，换指针只需更新 buffer 内容——graph 完全不动。

### 2.2 定位参数指针与编码注入指令

要从 cubin 里知道"哪些参数是指针、在 constant bank 的哪个 offset"，解析 `.nv.info.<kernel>` 的 EIATTR_KPARAM_INFO 即可得到参数类型和偏移。

注入的 `LD.E.64.SYS Rd, [Rd]` 不需要从零推导编码。CuAssembler 的指令仓库里有真实的二进制码，查表得到基编码后替换寄存器号即可。

### 2.4 cubin 的字节级 patch

注入指令后 `.text.<kernel>` section 变长，需要修正 ELF section 偏移表、`.nv.info` 中的指令偏移列表（EXIT_INSTR_OFFSETS 等）以及 relocation 条目。本质上是对 ELF 结构和内部偏移表做一遍平移更新。

### 2.6 Hopper+ 上的问题

sm90 上同一段逻辑的 SASS 变成了这样：

```text
  LDCU.64 UR4, c[0x0][0x358]    ← 加载"描述符"到 UR4（uniform register）
  LDC.64  R2, c[0x0][0x388]     ← 加载字节偏移到 R2
  LDG.E R2, desc[UR4][R2.64]    ← 用"描述符 + 偏移"寻址
```

sm90+ 把指针参数从"朴素 64-bit 地址"升级成了 **128-bit 描述符** ：基地址 + 长度 + 权限 + 缓存属性，打包在 16 字节里。访存指令 `desc[UR4][R2.64]` 不是"用 R2 当指针"，而是"用 UR4 当描述符（含 bounds check）、用 R2 当字节偏移"。

设想的注入方案 `LD.E.64 UR4, [UR4]` 在 sm90+ 上是非法指令。为验证这一点，统计了 libcublasLt.so 千万级指令里所有"写到 UR 寄存器"的指令，按 opcode 分类：

```text
  529166 UMOV          ← UR ← UR / immediate
  401592 UIADD3        ← UR ← UR 算术
  333923 ULDC          ← UR ← cbank
  174281 ULDC.64       ← UR ← cbank
  113995 LDCU.64       ← UR ← cbank
  108437 S2UR          ← UR ← 特殊寄存器
   96193 R2UR          ← UR ← 普通寄存器
    ...
   12927 LDCU.128      ← UR ← cbank
```

**全部 UR 写入只有四种来源** ：cbank（ULDC/LDCU.*）、特殊寄存器（S2UR）、其他 UR（UMOV/UIADD3/…）、普通寄存器转换（R2UR）。**没有任何一条指令是"从 device/global 内存 deref 出值装进 UR"** 。

这是 ISA 级的硬约束。描述符含 bounds 和权限信息，如果能从任意内存 deref 出来，恶意代码就能伪造任意描述符，bounds check 形同虚设。这个约束是结构性的，不是外部工程努力能绕过的。

### 2.7 小结

SASS 理论上是最好的一条路，但它在赌 ISA 不会改变。更可持续的方向是利用厂商主动暴露的能力，而不是去对抗它。

## 3. 路线二：定制 kernel + PTX 融合 + GPU-Initiated 通信

### 3.1 换一个思路

SASS 重写试图在 kernel 外面解决"动态参数"问题。退一步想：Graph 到底在优化什么？它在优化 **CPU 侧的准备开销** ——把多次 launch 压缩成一次 replay。但 Graph 没改变 GPU 的执行模型：kernel 之间仍然通过 global memory 传数据，仍然依赖 host 驱动依赖关系。

如果能把整条流水编译成一个 kernel，内部用硬件同步原语替代 host 的依赖管理，用 GPU 自己发起的通信替代 host 驱动的 cudaMemcpy 和 NCCL——那 Graph 就不需要了。

### 3.2 为什么在 PTX 层做融合

把多个 kernel 融合成一个，有三个层面可选：

- **C++ 源码层** ：把 `__global__` 改成 `__device__`，手动加 task_id，手写 persistent shell。侵入性高，不可扩展。
- **SASS/cubin 层** ：要自己算控制码、重建 nvinfo——等于重写 ptxas。
- **PTX 层** ：只管拼文本，ptxas 搞定不开源的部分。寄存器是虚拟无限的，重命名永远安全；控制码由 ptxas 根据数据依赖图重算；nvinfo 由 ptxas 重新生成。不需要碰任何二进制层面的东西。

这是三个层面中的甜蜜点。

### 3.3 PTX 的格式

PTX 是文本格式。一个 kernel 是一个 `.entry` 块，包含参数声明（`.param`）、寄存器声明（`.reg`）、指令体和 `ret;`。示例：

```text
  .visible .entry vec_fill(
      .param .u64 vec_fill_param_0,
      .param .u32 vec_fill_param_1
  )
  {
      .reg .b32 %r<5>;
      .reg .b64 %rd<5>;
 ​
      ld.param.u64 %rd1, [vec_fill_param_0];
      ld.param.u32 %r1,  [vec_fill_param_1];
 ​
      mov.u32 %r2, %tid.x;
      mad.lo.s32 %r3, %r4, %r5, %r2;
 ​
      st.global.f32 [%rd1], %r1;
      ret;
  }
```

`%tid.x`、`%ctaid.x`、`%ntid.x` 是只读特殊寄存器；标签形如 `BB0_2`（nvcc 生成的基本块编号）。

### 3.4 融合的机械操作

两个 `.entry` 融合成一个，需要做四件事：寄存器重命名（给第二个 kernel 的寄存器编号加偏移，避免冲突）、参数列表合并（同名同类型参数可复用）、body 拼接（去掉中间 `ret;`，用 `bar.sync` 衔接）、标签加 phase 前缀（如 `BB0_2` → `P1_BB0_2`，避免冲突）。PTX 虚拟寄存器的无限性让这些操作总是安全的。

### 3.5 cooperative launch：让 bar.sync 变成 grid sync

`bar.sync 0` 本身只是 CTA（block）内同步。要变成 grid 级同步，需要 **cooperative launch** ：

```text
  cudaLaunchCooperativeKernel(
      kernel,
      grid_size, 1, 1,     // grid dim
      block_size, 1, 1,    // block dim
      &shared_mem,
      stream,
      args
  );
```

cooperative launch 的约束是 **grid size ≤ SM 数量 × 每 SM 最大驻留 block 数** 。driver 保证所有 block 同时被调度到 SM 上。此时 `bar.sync 0` 就成了事实上的 grid barrier——所有 block 都在 SM 上活着，没有 block 会在 barrier 前被换出。

这就是"kernel 之间的同步"在单 kernel 里的表达：原本由 host 保证的"前一个 kernel 完成后才开始下一个"，现在由硬件 barrier 保证。

### 3.6 persistent 模式的代价

cooperative launch 要求 grid size 受限。这意味着 persistent kernel 模式：grid size 固定（等于 SM 数或更小），每个 block 用 task-stride loop 串行处理多个 tile：

```text
 int tile = blockIdx.x;
 while (tile < num_tiles) {
     compute(tile);
     tile += gridDim.x;
 }
 grid.sync();
```

代价是有一大堆算子要重写😭

### 3.7 融合之后：通信怎么办

计算 kernel 融合好了，但一个真实流水不只有计算，这也通常是sync点：

```text
 GEMM → 数据搬运 → LayerNorm → AllReduce → GEMM
```

"数据搬运"在 Graph 模型里是 host 发起的。融合成单 kernel 后，它们必须由 **GPU 自己发起** 。

### 3.7.1 GPU-Initiated Copy Engine（gpuceio）

传统 cudaMemcpy 是 host 向 copy engine 提交 DMA 请求。GPU-initiated copy 则是 kernel 内部的通信 warp 把 copy 描述符塞进 ring buffer，通知后台线程批量提交给 copy engine。

> 为什么不在 kernel 里直接调 cudaMemcpy？cudaMemcpy 是 driver API，只能从 host 调用。GPU 代码能做的只是把"我想要一次 copy"的意图通过共享内存传递给 host，让 host 代为提交。

我实现了一个叫 gpuceio 的库，核心设计是 **三阶段 RDMA 风格 API** ：post → commit → wait。

**post（device 端）** ：通信 warp 的每个 lane 往 ring buffer 里写一个 copy 描述符（dst、src、bytes）。这是 warp-aggregated 的——32 个 lane 同时写 32 个描述符，用 `__shfl_sync` 做 leader election 和偏移量同步，lock-free。ring buffer 存在 **mapped pinned memory**  里（`cudaHostAllocMapped`），GPU 和 CPU 共用同一地址。

**commit（device 端）** ：warp leader 执行 `__threadfence_system()`（确保描述符写入对 CPU 可见），然后更新 doorbell 计数器 `head_pub`，通知 host 有新工作。

**CPU proxy 线程** ：一个后台 `std::thread`，循环做两件事：

1. **提交** ：看到 `head_pub` 前进，将对应描述符批量打包，调 `cudaMemcpyBatchAsync`（CUDA 12.8+）提交到 copy engine stream，然后 record 一个轻量 `cudaEvent`（带 `cudaEventDisableTiming`），把完成 ticket 记入 FIFO。
2. **轮询完成** ：用 `cudaEventQuery` 检查 FIFO 头部的 event 是否 ready，ready 就把 `completed` 计数器推进到对应 ticket。

**wait（device 端）** ：通信 warp spin 在 `completed` 计数器上，等自己的 ticket。用 `__nanosleep(128)` 做轻量 backoff。

**关键细节——为什么用 out-of-band completion 而不是 callback？**  `cudaLaunchHostFunc` 每次 batch 完成都要回 host，内部有锁，高频场景下是瓶颈。out-of-band 的 event poll 是无锁的：proxy 线程独立轮询，GPU 只看 `completed` 计数器，两者完全解耦。

这个设计里 host 仍在介入（proxy 线程提交 `cudaMemcpyBatchAsync`），但介入被压缩到了后台批量提交线程，不占用主线程的 launch 路径。真正的"零 host 介入"需要硬件支持 GPU 直接驱动 copy engine。

### 3.8 完整的流水

把 PTX 融合 + gpuceio + gpunetio 组合起来，一个跨节点的计算流水长这样：

```text
 Phase 1: GEMM          (compute warps)
     bar.sync 0         (grid 同步)
 Phase 2: 数据搬运       (comm warp 通过 gpuceio 发起 copy engine)
     bar.sync 0
 Phase 3: LayerNorm     (compute warps)
     bar.sync 0
 Phase 4: AllReduce     (comm warp 通过 gpunetio 直接敲 NIC doorbell)
     bar.sync 0
 Phase 5: GEMM          (compute warps)
```

host 侧只有一次 `cuLaunchCooperativeKernel`。没有 cudaMemcpy，没有 NCCL 调用，没有 stream 管理，没有 cudaGraph。

## 4. 两条路线的本质对比

| 维度    | SASS 指针重写         | PyGraph (Parameter Indirection) | PTX 融合 + GPU-Initiated 通信 |
| ----- | ----------------- | ------------------------------- | ------------------------- |
| 核心思路  | cubin 层改造指针参数     | 编译期（LLVM/PTX）做参数间接化             | 整条流水融合成 single kernel     |
| 解决什么  | cudaGraph 重新实例化开销 | cudaGraph 重新实例化开销               | 彻底消灭 host 介入              |
| 实现层面  | SASS/cubin 二进制    | Triton LLVM pass（PTX 层）         | PTX 文本拼接                  |
| 实现稳定性 | 低                 | 高                               | 高                         |
| 适用架构  | sm70–sm89         | sm80+                           | sm80+ 逐步增强，sm90+ 最成熟      |

SASS 重写是一个"精致的 hack"——在特定架构窗口内非常优雅，但生命周期受限于 ISA 兼容性。

PTX 融合 + GPU-Initiated 通信则是 NVIDIA 自己在推动的方向——每一代新架构都在增强 GPU 的自主能力（TMA、`cp.async`、GPUDirect RDMA、IBGDA、cooperative groups）。这条路更"正统"，但目前还处于"各组件就绪、组合待验证"的阶段。

## 5. 回顾

尽管三种方案都是玩具，但侧重点也会有些许不同

**cudaGraph + VMM**  是方便的选择：零侵入、生态成熟、用 VMM 解开静态显存绑定。代价是更大的启动开销。

**SASS 指针重写**  和 **PyGraph**  用同一种思想（Parameter Indirection）消灭 Graph 的静态显存开销，同时避免了 VMM 的额外 host 开销。但比较难以和厂商配合。

**PTX 融合 + GPU-Initiated 通信**  则彻底绕开 CPU，把整条流水变成 GPU 自驱动的 persistent kernel。通用性好，但需要额外实现不少代码，有很大的工作量。

## 参考资料

- [1] Ajay Nayak, Ashish Panwar, Arkaprava Basu. *PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch*. arXiv:2503.19779, 2025. [PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch](https://arxiv.org/abs/2503.19779)
- NVIDIA PTX ISA Specification
- NVIDIA Cooperative Groups
- CuAssembler — SASS 指令编码反推的基础
- DOCA GPUNetIO — GDAKI 网络通信的 NVIDIA 官方库（开源版）