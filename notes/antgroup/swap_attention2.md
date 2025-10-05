pytorch h2d/d2h memcpy优化 - Seven的文章 - 知乎
https://zhuanlan.zhihu.com/p/1941908605034041861


讲解思路

1、利用了 pytorch 提供的哪些 hook，这些 pytorch 提供的 hook 生效的时机是什么？以及各个 hook 是如何分工的。
2、利用了 pytorch 模型的嵌套特点，递归的给 module 加上 hook。
3、SwapPrefetch 类的作用
3.1、处理流水并行的特性：维护了一个队列，按 micro batch 的处理顺序，记录下来要执行 d2h 的激活值。在队列当中，每个 micro batch 都有一个栈，在反向时，从队列中对应 micro batch 的栈拿激活值。
3.2、如何处理 slice tensor。

4、SwapTensor的作用

我同意你的建议。以“总-分-总”结构介绍。不够我不想讲解策略生成层 (adaptor.py)，因为实际上他人讲述是，我会简化问题，让模型的所有 layer 都应用这个功能。

请你按“模型修改层”和“执行引擎层 ”概述。然后用下面的思路讲解：

1、利用了 pytorch 提供的哪些 hook，这些 pytorch 提供的 hook 生效的时机是什么？
2、利用了 pytorch 模型的嵌套特点，递归的给 module 加上 hook。
3、SwapPrefetch 类的作用
3.1、处理流水并行的特性：维护了一个队列，按 micro batch 的处理顺序，记录下来要执行 d2h 的激活值。在队列当中，每个 micro batch 都有一个栈，在反向时，从队列中对应 micro batch 的栈拿激活值。cur_micro_num这个关键指针的作用。
3.2、如何处理 slice tensor。把处理过程拆解为前向和反向。
4、SwapTensor的作用。包括1. 状态机管理；2. 封装异步IO。

注意事项：我发现你喜欢用比喻，由于我讲解的对象是业内人士，对问题的背景和行业的术语都比较了解，所以请不要用比喻。

## 讲解
好的，面试官。遵照您的要求，我将省略策略生成层，并假设策略是为模型所有相关层启用此功能。我将以“总-分-总”的结构，聚焦于**模型修改层**和**执行引擎层**进行阐述，并且全程使用专业术语。

### 概述 (总)

这套内存优化系统在架构上可以清晰地划分为两个核心层次：

1.  **模型修改层 (`swap_attention_apply.py`)**: 这一层的功能是**静态代码注入 (Static Instrumentation)**。它接收一个预设的策略，通过递归遍历PyTorch模型，将特定的钩子函数和包装器精确地注入到目标模块中，从而在不改变模型定义的情况下，赋予其运行时进行内存交换的能力。

2.  **执行引擎层 (`prefetch.py`)**: 这一层是系统的**运行时核心 (Runtime Core)**。它负责在训练的`forward`和`backward`过程中，执行所有具体的内存操作。这包括管理张量的状态机、调度异步的D2H/H2D数据传输、处理复杂的内存共享情况以及在流水线并行下进行精确的状态同步。

下面，我将按照您提供的提纲，对这两个层次的具体实现进行详细讲解。

---

### 详细讲解 (分)

#### 1. PyTorch Hook的应用与生效时机

本系统精巧地利用了三种PyTorch钩子，各自在不同的时机生效，以实现异步调度：

*   **`torch.autograd.graph.saved_tensors_hooks`**:
    *   **生效时机**: 这是最特殊的一种钩子。它通过一个上下文管理器(`with`)生效。在前向传播中，当PyTorch的自动微分引擎决定需要保存一个张量以备反向传播使用时，注册的`pack_hook`会被调用。在反向传播中，当引擎需要使用这个被保存的张量时，`unpack_hook`会被调用。
    *   **作用**: 这是注入核心**交换逻辑**的入口。`pack_hook`用于启动D2H，`unpack_hook`用于同步H2D。

*   **`module.register_forward_hook()`**:
    *   **生效时机**: 这是一个 **Post-Forward Hook**。它在模块自身的`forward()`方法**执行完毕之后**，但在其输出返回给上层之前被调用。
    *   **作用**: 用作**D2H同步与清理的触发器**。通过在目标模块的后继模块上注册此钩子，可以在为异步拷贝提供并行窗口后，再执行同步并释放显存的操作。

*   **`module.register_backward_hook()`**:
    *   **生效时机**: 这是一个 **Post-Backward Hook**。它在模块的梯度计算**完成之后**被调用。
    *   **作用**: 用作**H2D预取的触发器**。通过在目标模块的后继模块上注册此钩子，可以利用反向传播的计算间隙，提前启动前置层激活张量的H2D拷贝。

#### 2. 递归注入钩子

模型修改层通过`AdaptiveRecomputeSwapReg`类中的`register_recursive_apply_prefetch`方法，利用了PyTorch模型的**嵌套组合特性**来自动化地注入钩子。

*   该方法以深度优先的方式递归遍历模型的`named_children()`。
*   在递归的每一层，它会检查当前模块的上下文信息（如模块名、层ID），并与传入的策略列表进行匹配。
*   一旦匹配成功，它会根据策略对当前模块执行三种操作之一：1) 注入`saved_tensors_hooks`包装器；2) 注册`forward/backward`钩子；3) 注入重计算逻辑。
*   一个关键设计是，一旦对一个模块（例如一个完整的Transformer Block）应用了修改，递归就会在该分支**终止**（通过`return`语句），避免了对其内部子模块的重复或错误操作，确保了操作的模块粒度。

#### 3. `SwapPrefetch` 类的作用

`SwapPrefetch`是执行引擎的核心，它以单例模式存在，作为全局的状态管理器和调度器。

**3.1. 处理流水线并行的特性**

为处理流水线并行（PP/VPP）中多微批次（micro-batch）的复杂调度，`SwapPrefetch`设计了精巧的状态管理机制：

*   它维护了一个核心数据结构`self.prefetch_list`，这是一个**按微批次索引的列表**。在前向传播过程中，每个微批次产生的、需要D2H的激活张量（`SwapTensor`对象）会被顺序地存入`self.prefetch_list`中对应微批次的子列表里。
*   由于反向传播的执行顺序与前向相反（LIFO），`prefetch_list`中每个微批次的子列表在逻辑上扮演了**栈**的角色。在反向传播时，系统会从后向前处理这些微批次。
*   **`self.cur_micro_num`指针的作用**: 这个整型变量是实现正确索引的关键。在前向传播结束后，它被设置为指向逻辑上**最后一个**微批次的索引。在反向传播过程中，`h2d`和`unpack_hook`函数都使用`self.cur_micro_num`来定位到当前正在进行反向计算的微批次所对应的激活张量列表。每当一个微批次的反向传播完全结束后，该指针会根据调度逻辑向前移动，指向下一个待处理的微批次。

**3.2. 如何处理Slice Tensor**

对切片张量的处理分为前向和反向两个阶段：

*   **前向阶段 (信息收集与索引)**:
    1.  在`pack_hook`中，通过`tensor.storage().size() != tensor.numel()`识别出切片张量。
    2.  使用一个临时的字典`self.slice_tensor_storage_ptr`，以张量的`storage().data_ptr()`（物理内存地址）为键，构建一个索引。
    3.  该索引的值是一个列表，其中存储了所有共享这块物理内存的切片张量在`prefetch_list`中的未来坐标。
    4.  在`sync_d2h`中，这个充满元数据的临时字典会被归档到全局的`self.slice_tensor_storage_ptr_list`中。

*   **反向阶段 (决策与执行)**:
    1.  在`h2d`函数触发对一个切片张量的预取时，会调用`h2d_special_tensor`。
    2.  该函数会查询`slice_tensor_storage_ptr_list`，找到共享同一`storage`的所有`SwapTensor`的坐标列表。
    3.  它通过坐标**识别出此列表中的第一个`SwapTensor`**，并将其认定为“主张量”。
    4.  对于“主张量”，调用`launch_h2d(..., flag=True)`，该调用会先在NPU上分配内存（`resize_`），然后再拷贝数据。
    5.  对于所有后续的“次张量”，则调用`launch_h2d(..., flag=False)`，**跳过内存分配**，直接将数据拷贝到“主张量”已分配好的内存区域的相应偏移位置。

#### 4. `SwapTensor` 的作用

`SwapTensor`是执行引擎的原子操作单元，它封装了单个张量的交换逻辑。

1.  **状态机管理**:
    *   `SwapTensor`内部通过`self.stat`属性维护了一个四态状态机：`"device"`, `"d2h"` (device-to-host in progress), `"host"`, `"h2d"` (host-to-device in progress)。
    *   每个`launch_*`和`wait_*`方法都会原子性地检查和转换这个状态，确保了操作的幂等性和流程的正确性。例如，`launch_d2h`只有在状态为`"device"`时才会执行。

2.  **封装异步IO**:
    *   它将复杂的底层异步IO操作封装在简洁的方法中。
    *   例如，`launch_d2h`封装了`torch.npu.Event`的创建与记录、跨Stream的等待（`stream.wait_event`）、以及根据张量类型（是否为切片）选择最高效的`.copy_`或`.storage().copy_`异步拷贝操作。
    *   `wait_d2h_finished`则封装了可选的阻塞式等待（`wait_stream`）和核心的显存释放操作（`resize_(0)`）。这为上层`SwapPrefetch`提供了清晰、高级的API，隐藏了底层的复杂性。

---

### 总结 (总)

综上所述，模型修改层通过递归和多种PyTorch钩子，对模型进行了非侵入式的静态功能增强。随后，在训练的动态过程中，执行引擎层的`SwapPrefetch`作为全局调度器，利用其精巧的数据结构处理流水线并行和切片张量等复杂情况，而`SwapTensor`则作为具体的执行单元，通过内部状态机和封装的异步IO，完成了每一次精确、高效的内存交换。两者各司其职，紧密协作，共同构成了一套完整的、自动化的内存优化解决方案。