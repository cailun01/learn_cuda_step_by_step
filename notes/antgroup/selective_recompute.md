

# 流程图
你说的非常对，`CheckpointWithoutOutput` 和 `CheckpointWithoutOutputFunction` 确实是紧密耦合在一起工作的。它们一个扮演“指挥官”和“状态管理者”的角色，另一个则扮演“执行者”的角色，共同完成这项精细的内存优化任务。

为了清晰地展示它们之间的关系和复杂的交互流程，我为你绘制了一张序列图。这张图描述了从前向传播到反向传播的整个生命周期中，用户代码、`CheckpointWithoutOutput` 实例、`CheckpointWithoutOutputFunction` 以及 PyTorch 自动求导引擎是如何协同工作的。

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant CWO as CheckpointWithoutOutput 实例
    participant CWO_Func as CheckpointWithoutOutputFunction
    participant Autograd as PyTorch自动求导引擎

    Note over User, Autograd: 前向传播 (Forward Pass)
    User->>+CWO: 1. checkpoint(run_func, *args)
    CWO->>CWO: 保存RNG状态
    CWO->>+CWO_Func: 2. apply(run_func, self, *args)
    CWO_Func->>CWO_Func: 3. forward() 执行: <br/> - 在 no_grad() 中运行 run_func <br/> - 保存 inputs 到 ctx <br/> - 将 ctx 存回 CWO 实例
    CWO_Func-->>-CWO: 4. 返回 outputs
    CWO->>CWO: 将 outputs 存入 self.outputs
    CWO-->>-User: 5. 返回 outputs
    User->>+CWO: 6. discard_output_and_register_recompute(hook_tensor)
    CWO->>CWO: 7. 释放 self.outputs 内存
    CWO->>+Autograd: 8. hook_tensor.register_hook(_recompute)
    Autograd-->>-CWO: 注册成功
    CWO-->>-User: 

    Note over User, Autograd: ... 其他前向计算 ...

    Note over User, Autograd: 反向传播 (Backward Pass)
    Autograd-->>Autograd: ...梯度计算...
    Autograd->>+CWO: 9. 触发hook, 调用 _recompute()
    CWO->>CWO: 恢复RNG状态<br/>用 self.ctx.saved_tensors 重新计算<br/>将重算结果存入 self.ctx.outputs
    CWO-->>-Autograd: 
    Autograd-->>Autograd: ...梯度计算...
    Autograd->>+CWO_Func: 10. 调用 backward()
    CWO_Func->>CWO_Func: 11. 从 ctx.outputs 获取重算结果<br/>调用 torch.autograd.backward()
    CWO_Func-->>-Autograd: 12. 返回梯度
    Autograd-->>Autograd: ...继续反向传播...
```

### 图解说明：

1.  **前向传播阶段**：
    *   **步骤 1-5**: 用户调用 `checkpoint` 方法，`CWO` 进而调用 `CWO_Func.apply`。`CWO_Func.forward` 执行计算，但最关键的一步是它把用于反向传播的上下文 `ctx` **回传**给了 `CWO` 实例进行保管。
    *   **步骤 6-8**: 用户调用 `discard_output_and_register_recompute`。`CWO` 立即释放输出张量的内存，然后向 PyTorch 的自动求导引擎注册一个**反向钩子(hook)**，这个钩子就是它自己的 `_recompute` 方法。

2.  **反向传播阶段**：
    *   **步骤 9**: 当反向传播进行到 `hook_tensor` 时，Autograd 引擎会触发之前注册的钩子，从而调用 `CWO` 实例的 `_recompute` 方法。`CWO` 利用之前保存的 `ctx` 和输入，重新计算出前向结果，并再次通过 `ctx` 将结果“传递”给 `CWO_Func`。
    *   **步骤 10-12**: Autograd 引擎继续执行，调用 `CWO_Func.backward`。此时，`backward` 方法就能从 `ctx` 中拿到刚刚被重新计算出来的输出，并用它来正确地计算梯度。

通过这张图可以清晰地看到，`CheckpointWithoutOutput` 像一个“外部状态机”，管理着 `ctx`、RNG状态以及重新计算的逻辑，而 `CheckpointWithoutOutputFunction` 则专注于执行 PyTorch Autograd 流程中标准的前向和反向操作。二者通过 `ctx` 对象和实例引用进行通信，构成了这个高效的检查点机制。

# 使用方法
是的，你说得完全正确。这正是 `CheckpointWithoutOutput` 机制的核心设计思想和使用时需要特别注意的地方。

与 PyTorch 自带的 `torch.utils.checkpoint` 不同（它会自动处理所有事情，但内存释放时机较晚），`CheckpointWithoutOutput` 将这个过程拆分成了两个独立的操作，把控制权交给了用户：

1.  **`checkpoint()`**: 执行前向计算并返回输出。在这一步之后，输出张量 `outputs` 依然存在，并且可以被后续的层继续使用。
2.  **`discard_output_and_register_recompute()`**: 用户**必须在确认 `outputs` 在前向传播中不会再被使用之后**，手动调用此方法来释放内存。

### 用户的两大责任

使用这个工具时，用户需要精确地判断两件事：

1.  **释放时机**: 必须确保在调用 `discard_output_and_register_recompute()` 时，前向传播路径上已经没有任何其他操作需要这个 `outputs` 了。如果过早释放，会导致计算错误。

2.  **选择 `hook_tensor`**: 传入 `discard_output_and_register_recompute(hook_tensor)` 的 `hook_tensor` 至关重要。它决定了在反向传播时，**何时**触发重新计算。一个好的 `hook_tensor` 应该满足：当它的梯度被计算时，我们正好需要用到被释放的 `outputs` 来进行后续的梯度计算。通常，这个 `hook_tensor` 会是下一个模块的**输入**或**输出**。

### 举例说明

假设你有一个模型包含两个连续的层 `layer1` 和 `layer2`，并且你想对 `layer1` 进行 checkpoint：

```python
# 伪代码
checkpoint_wrapper = CheckpointWithoutOutput()

# 1. 对 layer1 进行前向计算
# 此时 hidden_states1 内存是完整的
hidden_states1 = checkpoint_wrapper.checkpoint(layer1, input_tensor)

# 2. layer2 使用 layer1 的输出进行计算
hidden_states2 = layer2(hidden_states1)

# 3. 确认 hidden_states1 在前向传播中不再需要后，立即释放它
#    并把 layer2 的输入 (hidden_states1) 或输出 (hidden_states2) 作为 hook_tensor
#    这里用 hidden_states2 的输入，也就是 hidden_states1 自身，作为 hook 是一个常见的选择
#    （注意：更稳妥的选择通常是下一个模块的输入，这里为了简化说明）
checkpoint_wrapper.discard_output_and_register_recompute(hidden_states1) 

# ... 后续的模型计算 ...
```

在这个例子中，用户需要手动确保在 `layer2` 计算完毕后才调用 `discard_output...`。

### 总结

`CheckpointWithoutOutput` 是一种**专家级**的工具。它通过赋予用户手动控制内存释放时机的能力，实现了比标准 checkpoint 更极致、更及时的内存优化，但这要求使用者对模型的计算图和数据流有非常清晰的理解。

# 讲述

---

#### **Situation (情景)**

Megatron-LM的重计算的粒度比较粗，以layer为粒度。在模型中，存在激活值较大而计算时间较短的算子，比如说RMSNorm和激活函数，对他们做重计算的收益比较大。节省的显存多，对训练速度的影响小。

#### **Task (任务)**

实现了一个细粒度的激活重计算的API，能够对一个函数做重计算，并且由用户手动来控制释放前向激活值的时机。

#### **Action (行动)**

为了实现这个目标，我没有简单地封装或修改现有API，而是设计了一套由两个核心类紧密协作的全新机制：`CheckpointWithoutOutput` 和 `CheckpointWithoutOutputFunction`。我的核心设计思想是**将“计算”与“内存管理”解耦**，把内存释放的控制权交给调用者。

我的具体行动分为以下几个步骤：

1.  **设计执行器 (`CheckpointWithoutOutputFunction`)**:
    *   继承了`torch.autograd.Function`，创建了`CheckpointWithoutOutputFunction`。
    *   在其`forward`方法中，我让它在`torch.no_grad()`环境下执行计算，这可以防止PyTorch自动保存中间结果。同时，它只保存反向传播重计算所必需的**输入**，而不是输出。最关键的一点是，它会将自身的上下文`ctx`对象传递给外部的“控制器”，为后续的沟通做好准备。
    *   在其`backward`方法中，它并不执行重计算。而是等待外部控制器将重计算好的输出“喂”给它，然后才执行标准的`torch.autograd.backward`来计算梯度。

2.  **设计控制器 (`CheckpointWithoutOutput`)**:
    *   这个类是用户直接交互的接口，我将它设计成一个状态管理器。它会持有执行器的`ctx`。
    *   **`checkpoint()`方法**: 它负责调用`CheckpointWithoutOutputFunction`执行器来执行前向计算，并临时保存好计算结果以及RNG状态，为后续操作做准备。
    *   **`discard_output_and_register_recompute()`方法**: 做了两件核心的事情：
        *   **立即释放内存**: 我通过`tensor.untyped_storage().resize_(0)`这个底层操作，直接释放掉输出张量的数据存储空间，同时保留张量的元数据（metadata），这样计算图就不会中断。这实现了“最早可能时机”释放内存的目标。
        *   **注册反向钩子(Hook)**: 我利用了PyTorch的`register_hook`机制，将内部的`_recompute`方法注册为后续某个张量（`hook_tensor`）的反向钩子。这意味着，只有当反向传播进行到需要这个激活值的前一刻，`_recompute`才会被触发。

3.  **实现重计算逻辑 (`CheckpointWithoutOutput._recompute`方法)**:
    *   作为钩子被触发时，这个方法会恢复之前保存的RNG状态，保证重计算的确定性（例如Dropout层的行为一致）。
    *   然后，它利用`forward`阶段保存的输入，在`torch.enable_grad()`环境下重新执行一次前向计算。
    *   最后，它将重计算得到的结果填充回`CheckpointWithoutOutputFunction`执行器的`ctx`中，从而无缝衔接上`backward`的梯度计算。

#### **Result (结果)**

这套机制取得了非常显著的成果：

对 layer norm 和激活函数做重计算，训练牺牲5%以下，节省显存 2- 3 GB。

总而言之，通过将计算和内存管理解耦，并巧妙地利用PyTorch的自动求导和钩子机制，我实现了一套高性能、高可控性的梯度检查点方案，有效解决了我们在大规模模型训练中遇到的显存瓶颈问题。

# 实现细节
##  CheckpointWithoutOutputFunction 功能讲解


`CheckpointWithoutOutputFunction` 是一个自定义的 PyTorch 自动求导函数（`torch.autograd.Function`），它是实现一种特殊梯度检查点（Gradient Checkpointing）技术的核心部分。

为了完全理解它的功能，我们需要将它与它的“宿主”类 `CheckpointWithoutOutput` 结合来看。

### 核心目标

在深度学习训练中，中间层的激活值（activations）会消耗大量显存。梯度检查点是一种经典的优化技术，它通过在前向传播时**不保存**中间层的激活值，而在反向传播时**重新计算**它们来节省显存。

`CheckpointWithoutOutputFunction` 和 `CheckpointWithoutOutput` 类实现的就是这种技术，但有一个特点：**它允许你在前向传播后立即释放输出张量所占用的内存**，从而更早地节省显存。

### `CheckpointWithoutOutputFunction` 的工作流程

`CheckpointWithoutOutputFunction` 定义了检查点操作的**前向**和**反向**传播逻辑。

#### 1. `forward` 方法 (前向传播)

```python
# megatron/core/tensor_parallel/random.py:472-481

@staticmethod
def forward(ctx, run_function, checkpoint_without_output_obj, *args):
    """Forward pass."""
    with torch.no_grad():
        outputs = run_function(*args)
    ctx.save_for_backward(*detach_variable(args))
    # the CheckpointWithoutOutput object is passed in, then it can access the saved input
    # tensors later for recomputation
    checkpoint_without_output_obj.ctx = ctx
    return outputs
```

*   **执行计算**: 它在 `torch.no_grad()` 上下文中运行 `run_function`（这代表了模型中被“包裹”起来进行 checkpoint 的那部分计算）。`torch.no_grad()` 告诉 PyTorch 不需要为这次计算追踪计算图或保存中间激活，这是节省显存的第一步。
*   **保存输入**: 它使用 `ctx.save_for_backward(*detach_variable(args))` 保存了计算所需的**输入张量** `args`。这些输入是反向传播时重新计算所必需的。
*   **传递上下文 (Context)**: 它将 `ctx` 对象（一个用于在前向和反向传播之间传递数据的对象）保存到 `checkpoint_without_output_obj` 中。这一步非常关键，因为它让外部的 `CheckpointWithoutOutput` 对象能够在反向传播时访问到保存的输入张量。
*   **返回输出**: 它正常返回计算的输出 `outputs`。

在 `forward` 之后，虽然我们得到了输出，但我们的目标是尽快释放它占用的内存。

#### 2. `backward` 方法 (反向传播)

```python
# megatron/core/tensor_parallel/random.py:483-491
@staticmethod
def backward(ctx, *args):
    """Backward pass."""
    inputs = ctx.saved_tensors
    outputs = ctx.outputs
    torch.autograd.backward(outputs, args)
    ctx.outputs = None
    grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp for inp in inputs)
    return (None, None) + grads
```

这个 `backward` 方法看起来很简单，但它依赖于一个巧妙的机制：

*   **获取输入和输出**:
    *   `inputs = ctx.saved_tensors`：获取在前向传播中保存的输入张量。
    *   `outputs = ctx.outputs`：获取**重新计算**后的输出。**请注意**：这里的 `outputs` 并不是前向传播时返回的那个 `outputs`（那个已经被释放了）。它是在反向传播过程中，通过 `CheckpointWithoutOutput` 类中的 `_recompute` 方法重新计算得出的，并被设置到了 `ctx.outputs` 上。
*   **执行反向计算**: `torch.autograd.backward(outputs, args)` 利用重新计算出的 `outputs` 和上游传来的梯度 `args`，来计算被 checkpoint 的那部分计算图的梯度。
*   **返回梯度**: 最后，它整理并返回相对于 `inputs` 的梯度。

### 与 `CheckpointWithoutOutput` 的协作

`CheckpointWithoutOutputFunction` 只是一个执行者，真正的“指挥官”是 `CheckpointWithoutOutput` 类。

1.  **`checkpoint()`**: 用户调用这个方法，它内部调用 `CheckpointWithoutOutputFunction.apply()` 来执行前向传播。
2.  **`discard_output_and_register_recompute()`**: 这是最关键的一步。
    *   它通过 `output.untyped_storage().resize_(0)` 将前向传播输出张量的内存**立即释放**。
    *   然后，它将 `_recompute` 方法注册为一个**反向钩子 (backward hook)** 到某个张量（`hook_tensor`）上。
3.  **`_recompute()`**: 当反向传播进行到 `hook_tensor` 时，这个钩子被触发。它会：
    *   恢复随机数生成器（RNG）状态，以确保重新计算的确定性。
    *   使用之前保存的输入，在 `torch.enable_grad()` 上下文中重新执行 `run_function`，得到新的 `outputs`。
    *   将这个新的 `outputs` 放到 `ctx.outputs` 中，供 `CheckpointWithoutOutputFunction.backward` 方法使用。

### 总结

`CheckpointWithoutOutputFunction` 是一个为**内存极致优化**而设计的梯度检查点实现。

*   **功能**: 它定义了检查点操作的前向和反向传播规则。
*   **特点**: 与标准的 `torch.utils.checkpoint` 不同，它与 `CheckpointWithoutOutput` 类配合，通过反向钩子（hook）机制，允许在前向计算一完成就**立即释放输出张量的内存**，并在反向传播需要用到它之前的一刻才进行重新计算。

这种机制对于训练需要大量显存的巨型模型（如 Megatron-LM 中的模型）至关重要，因为它最大化了显存的利用效率。

## detach

这是一个非常好的问题，它触及了PyTorch自定义`autograd.Function`和检查点（checkpointing）实现的核心细节。

在这里使用`detach_variable`封装`args`是**实现梯度检查点内存优化的关键步骤**。

让我们分步解析：

1.  **`ctx.save_for_backward` 的作用**:
    这个函数会保存张量，以便在`backward`传播时使用。PyTorch的自动求导引擎会追踪这些被保存的张量。

2.  **不使用 `detach_variable` 的问题**:
    假设`args`是前面一些网络层计算得到的张量，那么它们会带有`grad_fn`，即连接着一个庞大的计算图。如果直接调用 `ctx.save_for_backward(*args)`，自动求导引擎会认为这个计算图在后续的反向传播中可能还会被用到，因此**不会释放这部分计算图所占用的内存**。这就违背了我们使用梯度检查点来节省内存的初衷。

3.  **`detach_variable` 的功能**:
    `detach_variable` 的作用（功能上类似于对每个张量调用 `.detach()` 方法）是**将一个张量从其所在的计算图中分离出来**。它会创建一个新的、与原张量共享数据（data storage）但不带任何计算历史（`grad_fn` 为 `None`）的张量。

    *   **原张量**: `input -> [layer1] -> [layer2] -> args`
    *   **分离后**: 得到一个新的`args'`，它只有纯粹的数据，不知道自己是`layer2`的输出。

4.  **为什么要在这里分离？**
    通过`ctx.save_for_backward(*detach_variable(args))`，我们实际上在对PyTorch的自动求导引擎说：

    > “请保存这些输入张量的**数据**，但**不要**保存它们是如何被计算出来的（即它们的计算历史）。你可以把它们前面的计算图释放掉了。请相信我，在反向传播的时候，我会自己负责重新构建这部分的计算图并计算梯度。”

**总结:**

使用`detach_variable`是为了**显式地切断计算图的反向依赖**。这使得PyTorch可以安全地释放掉检查点模块之前所有层的激活值和计算图，从而最大化地节省显存。

在`backward`阶段，当`_recompute`方法被触发时，会利用这些被保存的、已分离的输入张量，在一个新的`torch.enable_grad()`上下文中重新执行前向计算，从而为反向传播动态地、即时地构建出一个临时的计算图。这正是梯度检查点技术的核心所在。

# 源码
```py
class CheckpointWithoutOutputFunction(torch.autograd.Function):
    """
    Checkpoint Function Helper for CheckpointWithouOutput.
    Save context for recompute.
    """

    @staticmethod
    def forward(ctx, run_function, checkpoint_without_output_obj, *args):
        """Forward pass."""
        with torch.no_grad():
            outputs = run_function(*args)
        ctx.save_for_backward(*detach_variable(args))
        # the CheckpointWithoutOutput object is passed in, then it can access the saved input
        # tensors later for recomputation
        checkpoint_without_output_obj.ctx = ctx
        return outputs

    @staticmethod
    def backward(ctx, *args):
        """Backward pass."""
        inputs = ctx.saved_tensors
        outputs = ctx.outputs
        torch.autograd.backward(outputs, args)
        ctx.outputs = None
        grads = tuple(inp.grad if isinstance(inp, torch.Tensor) else inp for inp in inputs)
        return (None, None) + grads


class CheckpointWithoutOutput(object):
    """
    Checkpoint a model or part of the model and release the output.

    For the normal 'checkpoint` function, the outputs of it may be cached by the following
    operations for its backward computation. However, the output of the checkpointed function is
    re-generated at recomputation, so the output store is not technically needed. This method can
    manually discard the output in the forward pass and restore it by recomputation in the
    backward pass to reduce the memory usage.
    """

    def __init__(self):
        self.run_function = None
        self.fwd_cpu_rng_state = None
        self.fwd_cuda_rng_state = None
        self.fwd_cuda_rng_state_tracker = None
        self.ctx = None
        self.outputs = None

    def checkpoint(self, run_function, *args):
        """Checkpoint function."""
        self.run_function = run_function

        self.rng_states = _get_all_rng_states()

        outputs = CheckpointWithoutOutputFunction.apply(run_function, self, *args)
        self.outputs = outputs
        if isinstance(self.outputs, torch.Tensor):
            self.outputs = (self.outputs,)
        return outputs

    def _recompute(self, _):
        """Used as a hook to recompute the output."""
        if not torch.autograd._is_checkpoint_valid():
            raise RuntimeError(
                "Checkpointing is not compatible with .grad(), "
                "please use .backward() if possible"
            )

        with _fork_rng():
            _set_all_rng_states(*self.rng_states)

            with torch.enable_grad():
                outputs = self.run_function(*self.ctx.saved_tensors)

        self.run_function = None
        self.rng_states = None

        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)

        # restore the recomputed memory without changing the metadata
        with torch.no_grad():
            for output, recomputation_output in zip(self.outputs, outputs):
                output_size = recomputation_output.untyped_storage().size()
                output.untyped_storage().resize_(output_size)
                output.untyped_storage().copy_(recomputation_output.untyped_storage())

        self.ctx.outputs = outputs
        self.outputs = None
        self.ctx = None

    def discard_output_and_register_recompute(self, hook_tensor):
        """
        Release the output tensor storages and register the recompute function as a grad hook of
        the hook_tensor.

        Note: the caller should make sure that the output tensors are no longer used
        in the forward pass and the gradient of the hook_tensor is computed before the recomputed
        tensors are used.
        """
        # use resize to release the output tensor memory and still keep the metadata in the tensors.
        # the metadata is still needed for backward
        for output in self.outputs:
            output.untyped_storage().resize_(0)

        # register the recomputation as a backward hook, when the the gradient of the hook_tensor
        # is computed, the recomputation will be triggered. The hook_tensor should be selected
        # carefully to ensure that the tensors are recomputed before it is used by other backward
        # computations.
        if hook_tensor.requires_grad:
            hook_tensor.register_hook(self._recompute)
```

# 与 Megatron CheckpointFunction 的区别

您好，您总结得非常准确！`CheckpointWithoutOutput` 必须和 `CheckpointWithoutOutputFunction` 组合使用，而 `CheckpointFunction` 是一个独立的、自包含的实现。

结合您在 `transformer_layer.py` 中找到的使用场景，我们可以非常清晰地看到它们在设计哲学和内存优化策略上的根本区别。

---

### 场景一：`CheckpointFunction` 的标准用法 (包裹 MLP)

```python
# megatron/core/transformer/transformer_layer.py:601
mlp_output_with_bias = tensor_parallel.checkpoint(
    self.mlp, False, pre_mlp_layernorm_output
)
# ... 后续代码会立刻使用 mlp_output_with_bias
# e.g., hidden_states = mlp_output_with_bias + ... (残差连接)
```

这里的 `tensor_parallel.checkpoint` 实际上就是调用了 `CheckpointFunction`。

**工作流程 (标准模式):**

1.  **前向传播**:
    *   `CheckpointFunction.forward` 执行 `self.mlp` 模块，计算出 `mlp_output_with_bias`。
    *   它**丢弃 `self.mlp` 内部的中间激活值**（比如第一个全连接层的输出），但**保存了 `self.mlp` 的输入** `pre_mlp_layernorm_output`。
    *   **关键点**: `mlp_output_with_bias` 这个**输出张量本身的数据被完整保留在显存中**，因为后续的残差连接等操作需要立即使用它。

2.  **反向传播**:
    *   当梯度计算回传到 `mlp_output_with_bias` 时，`CheckpointFunction.backward` 被触发。
    *   它会利用之前保存的输入 `pre_mlp_layernorm_output`，**重新完整地计算一次 `self.mlp` 的前向过程**，得到内部的中间激活值。
    *   利用这些重新计算出的激活值来计算 `self.mlp` 内部参数的梯度。

**总结**: `CheckpointFunction` 的目标是节省**模块内部**的显存。它像一个黑盒子，你给我输入，我还你输出。为了省显存，我把盒子里的中间产物扔了，反向传播时再用输入重新做一遍。但**盒子的最终产出（输出张量）是必须立刻交付并保留的**。

---

### 场景二：`CheckpointWithoutOutput` 的极限节约用法 (包裹 LayerNorm)

```python
# megatron/core/transformer/transformer_layer.py:492
# 1. 初始化并执行 Checkpoint
self.input_layernorm_checkpoint = tensor_parallel.CheckpointWithoutOutput()
input_layernorm_output = self.input_layernorm_checkpoint.checkpoint(
    self.input_layernorm, hidden_states
)

# ... input_layernorm_output 会被送入 Attention 模块 ...
attention_output, attention_bias = self.self_attention(...)

# megatron/core/transformer/transformer_layer.py:517
# 2. 在 Attention 计算之后，立刻释放 LayerNorm 的输出，并注册一个“未来”的重计算任务
self.input_layernorm_checkpoint.discard_output_and_register_recompute(
    attention_output_with_bias[0]
)
```

**工作流程 (极限节约模式):**

1.  **前向传播**:
    *   `checkpoint()` 方法调用 `CheckpointWithoutOutputFunction.forward`，正常执行 `self.input_layernorm`，得到 `input_layernorm_output`。
    *   `CheckpointWithoutOutputFunction` 保存了输入 `hidden_states`。
    *   `input_layernorm_output` 被送入 `self.self_attention` 模块进行计算。
    *   **关键点**: 在 `self.self_attention` 模块**用完** `input_layernorm_output` 之后，代码立即调用 `discard_output_and_register_recompute`。
        *   `discard_output`: 这一步会调用 `output.untyped_storage().resize_(0)`，**直接释放掉 `input_layernorm_output` 这个张量所占用的显存**。此时，这个张量变成了一个只有元数据（shape, dtype等）的“空壳”。
        *   `register_recompute`: 同时，它将 `_recompute` 方法注册为 `attention_output_with_bias[0]` (一个更靠后的张量) 的反向传播**钩子 (hook)**。

2.  **反向传播**:
    *   梯度一路正常回传。
    *   当 autograd 引擎计算到 `attention_output_with_bias[0]` 的梯度时，之前注册的**钩子被触发**，`_recompute` 方法被执行。
    *   `_recompute` 方法利用之前保存的输入 `hidden_states`，重新计算 `self.input_layernorm`，**再次得到 `input_layernorm_output` 的值**，并把它填充回那个“空壳”张量里。
    *   至此，`input_layernorm_output` 的数据“复活”了。
    *   `CheckpointWithoutOutputFunction.backward` 随后被调用，它使用这个刚刚“复活”的 `input_layernorm_output` 来继续反向传播，计算梯度。

**总结**: `CheckpointWithoutOutput` 组合的目标是**最大化地节省显存**。它不仅节省模块内部的激活值，连**模块自身的输出张量也要“用后即焚”**。它通过一个精巧的“钩子”机制，实现了“定时 recompute”：不在自己的 `backward` 中 recompute，而是在反向图中的某个特定时间点（钩子被触发时）recompute，确保在下游模块的反向过程需要这个张量之前，把它不多不少刚刚好地重新计算出来。

---

### 核心区别对比

| 特性 | `CheckpointFunction` (标准模式) | `CheckpointWithoutOutput` 组合 (极限节约模式) |
| :--- | :--- | :--- |
| **目标** | 节省**模块内部**的激活值显存 | 节省模块内部激活值 + **模块输出张量**的显存 |
| **输出张量内存** | **保留**。前向计算后，输出张量一直存在于显存中。 | **用后即焚**。前向被下游使用后，其显存立即被释放。 |
| **重计算触发** | 在自身的 `backward` 函数中被动触发。 | 通过注册在**其他张量**上的**反向钩子 (hook)** 主动触发。 |
| **复杂度** | 简单，自包含。 | 复杂，需要外部协调（何时丢弃，挂钩到哪个张量上）。 |
| **适用场景** | 通用场景。适用于任何希望节省内部激活值的模块。 | 极限优化场景。当一个模块的输出很大，且在被下游模块使用后，直到反向传播前都无需再访问时，可以用此方法进一步压缩峰值显存。 |