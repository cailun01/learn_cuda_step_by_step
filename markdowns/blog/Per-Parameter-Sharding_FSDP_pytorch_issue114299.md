# [RFC] Per-Parameter-Sharding FSDP

> **来源**：<https://github.com/pytorch/pytorch/issues/114299>  
> **仓库**：pytorch/pytorch · Issue #114299  
> **作者**：@awgu  
> **创建时间**：2023-11-21 20:01:48 UTC  
> **最近更新**：2025-08-28 02:35:24 UTC  
> **状态**：Open（开放中）  
> **标签**：`triaged`, `module: fsdp`  
> **评论数**：82  
> **抓取时间**：2026-11-14（Asia/Shanghai）

---

## 正文 / Description

### Motivation
As we looked toward next-generation training, we found limitations in our existing [FSDP](https://arxiv.org/abs/2304.11277), mainly from the _flat parameter_ construct. To address these, we propose a simpler FSDP design that shards each parameter on dim-0 (hence, "per-parameter sharding") that enables:
1. Flexible fp8 all-gather: fp8 weights and other non-fp8 parameters can be flexibly mixed in the same all-gather
2. Flexible frozen parameters: frozen and non-frozen parameters can be flexibly mixed in the same communication group without using extra memory
3. Communication-free sharded state dicts: matching the training and state dict representation simplifies and speeds up checkpointing
4. Future communication optimization in the compiler: a partial graph compiler like `torch.compile` can change the communication groups for all-gather/reduce-scatter

Overall, we strive for simplicity and composability in the new design.

We have validated the prototype on Llama-like models, achieving on-par throughput while using less memory. The only performance downside to this approach are extra copies before/after collectives; however, we mitigate this with custom copy kernels/fast-paths.

We welcome any and all feedback on this effort!

**Major Updates:**
- Initial support for sharding on dim-i (i > 0) has landed but currently incurs some extra copies to make the parameter contiguous after all-gather (and the inverse before reduce-scatter). See https://github.com/pytorch/pytorch/pull/137496.
- Support for passing a `List[nn.Module]` to FSDP to 'wrap' together has landed https://github.com/pytorch/pytorch/pull/130949.

### API
The API is _not_ backward compatible with the existing FSDP (though model/optimizer checkpoints should be). We use this rewrite as a chance to simplify the constructor and expose new capabilities. A tentative API looks like:
```python
@contract(state_cls=FSDPState)
def fully_shard(
  module: nn.Module,
  *,
  mesh: Optional[DeviceMesh] = None,
  reshard_after_forward: Union[bool, int] = True,
  mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
  offload_policy: OffloadPolicy = OffloadPolicy(),
) -> nn.Module:  # return value only used by `contract` for checks
```

```python
@dataclass
class MixedPrecisionPolicy:
  param_dtype: Optional[torch.dtype] = None
  reduce_dtype: Optional[torch.dtype] = None
  output_dtype: Optional[torch.dtype] = None
  cast_forward_inputs: bool = True
@dataclass
class OffloadPolicy:
  offload_type: Optional[str] = None  # "cpu"
```
Naming and organization are open to feedback!

- [`@contract`](https://github.com/pytorch/pytorch/blob/b5dd37f23efecdd27d1ff8862dcd59613c36211d/torch/distributed/_composable/contract.py#L26) checks that the API (`fully_shard`) [preserves `named_parameters()`/`named_buffers()`/`named_modules()`](https://github.com/pytorch/pytorch/blob/b5dd37f23efecdd27d1ff8862dcd59613c36211d/torch/distributed/_composable/contract.py#L149-L163) and [embeds a state and registry](https://github.com/pytorch/pytorch/blob/b5dd37f23efecdd27d1ff8862dcd59613c36211d/torch/distributed/_composable/contract.py#L94-L97) on the module. This is a broader composability effort with other distributed training APIs (e.g. DDP, AC, and TorchRec).
- `module` gives the module to shard with FSDP. The call to `fully_shard` constructs _one_ communication group, where the group's parameters include those in `module.parameters()` except those already assigned to another API (whether `fully_shard` or other). The group's parameters and gradients are all-gathered and reduce-scattered together, respectively.
- `mesh` gives the `DeviceMesh` over which FSDP shards. It can be a 1D mesh for normal FSDP or a 2D mesh for HSDP, where sharding is on the inner dimension. If `mesh is None`, then FSDP constructs a global 1D mesh by default. The mesh's `device_type` gives the device used for initialization and training.
- `reshard_after_forward` controls the parameter behavior after forward and can trade off memory and communication.
    - If `True`, then this reshards parameters after forward and all-gathers in backward.
    - If `False`, then this keeps the unsharded parameters in memory after forward and avoids the all-gather in backward.
    - If an `int`, then this represents the world size to reshard to after forward. It should be in `(1, shard world size)`, e.g. the intra-node size.
    - With respect to [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/), `True` is analogous to ZeRO-3; `False` is analogous to ZeRO-2; and an `int` is analogous to [ZeRO++](https://www.deepspeed.ai/tutorials/zeropp/) hpZ. 
- `mp_policy` controls various mixed precision options.
    - `param_dtype` specifies the unsharded parameter dtype, which controls the all-gather dtype and the dtype for forward/backward computation.
    - `reduce_dtype` specifies the reduce-scatter dtype. If `None`, this inherits from `param_dtype`. A common example is `param_dtype=torch.bfloat16` and `reduce_dtype=torch.float32`.
    - `output_dtype` specifies the dtype to cast floating-point forward outputs. This is useful for cases where different submodules have different mixed precision policies.
    - `cast_forward_inputs` specifies whether to cast forward floating-point input tensors to `param_dtype`. This is `True` by default to ensure correctness for typical use cases. However, this can be set to `False` if the user wants to handle cast (e.g. if one input tensor should _not_ be cast).
- `offload_policy` gives whether to enable CPU offloading. This may be extended in the future for [NVMe offloading](https://github.com/pytorch/pytorch/issues/76924), but that is not planned as of today.

Functionally, applying `fully_shard` to a module:
-  Replaces its parameters with `DTensor`s with `(Shard(0),)` placement (meaning that they are sharded over a 1D mesh on dim-0)
- Registers forward hooks to (1) all-gather/free parameters and (2) register backward hooks that similarly all-gather/free parameters and also reduce-scatter gradients
- Overrides some existing `nn.Module` methods and exposes some new methods on the module

To achieve communication and computation overlap, the user must apply `fully_shard` to different modules (hence constructing multiple communication groups) plus the root module. For transformer architectures, this conventionally means applying `fully_shard` to each transformer block and then to the overall model.
```python
for module in model.modules();
  if isinstance(module, TransformerBlock):
    fully_shard(module, **fsdp_kwargs)
fully_shard(model, **fsdp_kwargs)
```

![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig01.png)

### System Design
The design is mostly inspired from existing FSDP with some new considerations for composability with other distributed training APIs, where preserving fully-qualified names (FQNs) is greatly preferred.

#### Overview
- `fully_shard`: frontend API; applied to a module
- `FSDPModule`: lightweight stateless class for overriding existing `nn.Module` methods and adding new methods; used to dynamically construct the subclass (e.g. `FSDPLinear` from `Linear` and `FSDPModule`)
- `FSDPState`: class for FSDP-related state corresponding to the module; embedded on the module using `@contract`
- `FSDPParamGroup`: class for one parameter communication group; at most 1 per `FSDPState` (0 if no managed parameters)
- `FSDPParam`: class for one parameter in the communication group

![sys_overview](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig02.png)


Compared with existing FSDP:
- `fully_shard` + `FSDPState` together are analogous to `FullyShardedDataParallel`.
- `FSDPParamGroup` is analogous to `FlatParamHandle`, and `FSDPParam` is _roughly_ analogous to `FlatParameter`.

We can generally partition the FSDP logic into three components: (1) initialization, (2) runtime (i.e. forward/backward), and (3) checkpointing. The runtime has the greatest complexity.

#### FSDP Initialization
The initialization generally logic consists of:
1. Validating and normalizing user arguments
2. Determining the managed modules and their parameters/buffers
3. Materializing meta-device modules if needed
5. Moving states to `device`
6. Sharding parameters

(1) to (4) live in `fully_shard.py` and `_fsdp_init.py`. (5) goes through `_fsdp_state.py` to `_fsdp_param_group.py` to `_fsdp_param.py`

We compute managed modules with a graph traversal (e.g. DFS) from the passed-in module, stopping at and excluding any module with a non-composable API (e.g. `replicate` for DDP) or `fully_shard` already applied.

#### FSDP Runtime
The runtime goals are:
1. All-gather parameters before they are used and free them after they are used (in both forward/backward)
2. Reduce-scatter gradients after they are computed (in backward)

In forward, we define the parameters' _live_ interval by `nn.Module.forward()`. In backward, we define the live interval starting from when the gradients wrt. the module outputs have been computed to when the gradients wrt. the module inputs and wrt. the parameters have been computed. These definitions map to points in the execution accessible by `nn.Module` and autograd hooks.

The forward definition can be unsound when parameters are used outside their owning module's `forward()`. For example, this can happen when users define a custom method that runs forward logic like `generate()` or when a parent module uses a child module's parameter without calling `forward()`. We discuss handling these cases later.

##### `FSDPParamGroup` & `FSDPState`
Each `fully_shard` call embeds an `FSDPState` object on the module. This `FSDPState` can have one `FSDPParamGroup` if it manages nonzero parameters. Then, this `FSDPParamGroup` manages a group of parameters, represented as `FSDPParam`s. 

Comparing `FSDPState` and `FSDPParamGroup`:
- `FSDPParamGroup` is responsible for logic that only happens if there are managed parameters.
- `FSDPState` is responsible for logic that happens regardless of if there are managed parameters.

Each `FSDPParamGroup` defines two base operations around parameters:
- Unshard: allocates and all-gathers parameters
- Reshard: frees all-gathered parameters


##### FSDP Runtime Schedule
The runtime schedule looks roughly like:
- Root pre-forward (`register_forward_pre_hook()` in `_fsdp_state.py`): lazy initialization if needed; stream synchronization; move inputs to GPU if needed
- For each state/parameter group:
	- State pre-forward (`register_forward_pre_hook()` in `_fsdp_state.py`): cast forward inputs if needed
	- Parameter group pre-forward (in `_fsdp_param_group.py`): unshard parameters
	- Parameter group post-forward (in `_fsdp_param_group.py`): reshard parameters
	- State post-forward (`register_forward_hook()` in `_fsdp_state.py`): cast forward outputs if needed
- Root post-forward (`register_forward_hook()` in `_fsdp_state.py`)
- Root pre-backward (`register_hook()` on module output tensors in `_fsdp_state.py`): queue callback
- For each parameter group:
	- Pre-backward (`register_hook()` on module output tensors in `_fsdp_param_group.py`): unshard parameters; prefetch parameters if needed
	- Post-backward (`autograd.Function.backward` in `_fsdp_param_group.py`): reshard parameters; reduce-scatter gradients
- Root post-backward final callback (`_execution_engine.queue_callback()` in `_fsdp_state.py`): finalize parameter group backwards; stream/event synchronization; reset data structures

In practice, the nesting of parameter groups' modules can lead to some of the (pre-forward, post-forward) and (pre-backward, post-backward) intervals to be nested. Some care must be taken to ensure each pre-backward hook only runs once per (pre-backward, post-backward) interval; there may be multiple such intervals in the case a module participates multiple times per forward.

For the post-backward hook, the custom autograd function forward is an identity function on the input tensors that require gradients, and the backward is an identity function that additionally calls the post-backward hook.

![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig03.png)

##### `FSDPParam`
To understand how the unshard and reshard operations are implemented, we examine the `FSDPParam` class.

As a general framework, each `FSDPParam` considers the following tensors:
- Original parameter:
    - This is the parameter on the module when passed to FSDP.
- Sharded parameter:
    - This derives by sharding the original parameter on dim-0 via `DTensor`'s `Shard(0)` placement.
    - This is always in GPU memory (unless CPU offloading is enabled).
    - If the original parameter is a `torch.Tensor`, then this is a 1D `DTensor` with `(Shard(0),)` placements.
    - If the original parameter is a `DTensor`, then this is a 2D `DTensor` with an additional `Shard(0)` placement along the FSDP mesh dim.
    - This implies that the optimizer step runs through `DTensor`'s operator dispatch, making reducing CPU overhead critical. This can be achieved mostly via foreach or fused optimizer implementations, which amortize the overheads over tensor lists.
- All-gather input:
    - This is the `torch.Tensor` passed to the all-gather as input.
    - For the default `torch.Tensor` original parameter case, this has the same data as the sharded parameter.
- All-gather output:
    - This is the `torch.Tensor` resulting from all-gathering the all-gather input.
    - For the default `torch.Tensor` original parameter case, this has the same data as the unsharded parameter.
- Unsharded parameter:
    - This is the parameter used for forward/backward computation derived from the all-gather output.
    - This is the leaf for autograd.

We distinguish between sharded parameter vs. all-gather input and between unsharded parameter vs. all-gather output to allow for pre-all-gather and post-all-gather transformations:
- All-gather input = pre-all-gather transform(sharded parameter)
- Unsharded parameter = post-all-gather transform(all-gather output)

For example, for a `Float8Linear` weight, the pre-all-gather transform can be to cast the fp32 weight to fp8 and return its `torch.Tensor` data.

When `reshard_after_forward` is an `int`, there is a another tensor for the temporary data constructed from the `unsharded_param` by chunking to the post-forward world size. Overall, this means that each `FSDPParam` can be in one of three states: `SHARDED`, `SHARDED_POST_FORWARD`, or `UNSHARDED`. The only disallowed state transitions are between `SHARDED` and `SHARDED_POST_FORWARD`.

##### FSDP & Autograd
To implement freeing the unsharded parameter after forward and restoring it before backward, FSDP uses `untyped_storage().resize_(0)` and `resize_(orig_storage_size)`. This is a _hacky_ trick to make autograd work, even in the presence of aliases. Autograd packs a reference to `unsharded_param` (or possibly a view of it) in forward; FSDP frees the storage unbeknownst to autograd on the promise that it will restore it before the gradient computation in backward; and FSDP does so in the pre-backward hook.

Replacing this with saved tensor hooks is tricky due to the problem of how to reconstruct a packed tensor from its base tensor. This is especially tricky when the unsharded parameter is a  tensor subclass like `DTensor`.

##### FSDP Collectives
FSDP relies on batched all-gather and reduce-scatter for communication efficiency. (HSDP additionally relies on all-reduce, but we omit that for brevity.) When using per-parameter sharding, the options include (1) copy-in/copy-out and (2) NCCL group coalescing. Our internal benchmarks show that the former is achieves higher bandwidth utilization than the latter (and aside from the copies, is the same as the existing FSDP collectives, making them more trustable), so we choose that approach. (Adding group coalescing as an option may be future work.)

For all-gather:
- Allocate a contiguous tensor for the all-gather output
- Set the all-gather input as a view into the all-gather output
- Copy each `sharded_param` into the rank's all-gather input at the appropriate offset
	- This gives an interleaved layout like `(p1 shard1, p2 shard1, p3 shard1, p1 shard2, p2 shard2, p3 shard2)` for parameters `p1`, `p2`, `p3` and 2 ranks
- All-gather
- Copy each parameter's shards out to make them contiguous
	- This is currently implemented as viewing to get `(p1 shard1, p1 shard2)`, ..., `(p3 shard1, p3 shard2)` and calling `torch.cat` on the shards in a for loop

Note: For this copy-in/out approach, the unsharded parameter does not need to be padded, but for NCCL group coalescing it does.

For reduce-scatter:
- Allocate a contiguous tensor for the reduce-scatter input
- Copy each `unsharded_param.grad` into the reduce-scatter input
    - This similarly gives an interleaved layout like `(g1 shard1, g2 shard1, g3 shard1, g1 shard2, g2 shard2, g3 shard2)` for parameters `g1`, `g2`, `g3` and 2 ranks
    - This is currently implemented using `torch._foreach_copy_`
- Allocate a separate tensor for reduce-scatter output
- Reduce-scatter
- View each new sharded parameter gradient from the reduce-scatter output and accumulate with `sharded_param.grad` as needed

We find that for loop + `torch.cat` achieves better memory bandwidth than `torch._foreach_copy_` for Llama models (however more extensive microbenchmarking may be valuable). We use `_foreach_copy_` for reduce-scatter (1) for simplicity when handling the possible dtype cast (e.g. when the source is bf16 but destination is fp32) and (2) because autograd does not compute the gradients with padding (and we do not know how to make it do so). For (2), we want to avoid worst-case doubling the number of tensors to concatenate due to the padding per gradient.

![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig04.png)
![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig05.png)

To implement "fp8 all-gather", we check if the parameter group has any fp8 weights. If so, then we use some additional logic to view tensors using a 1-byte dtype before all-gathering and restoring the original dtype after.

##### FSDP, Streams, & Avoiding `recordStream`
Per-parameter-sharding FSDP uses a few different streams for overlapping:
- All-gather copy-in stream: overlap copy-in with forward compute and reduce-scatter
- All-gather stream: overlap all-gather with forward/backward computation
- Reduce-scatter stream: overlap with backward computation; convenient to queue additional work like division
- (For HSDP) all-reduce stream: overlap with all-gather/reduce-scatter/backward computation ([details](https://github.com/pytorch/pytorch/pull/106080))

When a tensor is allocated in one stream and used in another, PyTorch requires extra synchronization to ensure correctness since streams do not synchronize with each other by default. One option is to use `recordStream`, which offloads the synchronization burden to the CUDA caching allocator but means that memory is not freed until _GPU_ uses finish (which could be much later than the CPU free). Another option is to manually manage the stream dependencies using explicit synchronization. Refer to [@janeyx99 's note](https://dev-discuss.pytorch.org/t/fsdp-cudacachingallocator-an-outsider-newb-perspective/1486) for more details.

Fairscale FSDP, PyTorch FSDP, and DeepSpeed ZeRO use `recordStream`. Per-parameter-sharding FSDP uses manual synchronization instead since doing so can deterministically achieve the desired memory usage (often saving memory in real workloads) without any blocking of the CPU thread.

For all-gather, we allocate the all-gather output tensor in the all-gather stream, but we copy out its contents in the default stream so that the unsharded parameters are allocated in the default stream. This ensures that autograd will not insert any of its own `recordStream` calls in backward. For reduce-scatter, we allocate the reduce-scatter input and output in the reduce-scatter stream, so since we view into the output, the sharded gradients are allocated in the reduce-scatter stream.

For all-gather, the synchronization is as follows:
- We record an event after the all-gather copy-in for the all-gather stream to wait on.
- We record an event after the all-gather for the default stream to wait on.
- We record an event after the all-gather copy-out for the all-gather copy-in/all-gather streams to wait on.

For reduce-scatter, the synchronization is as follows:
- We record an event after the reduce-scatter copy-in for the default stream to wait on before freeing the autograd-computed gradients.
- We do not allocate the reduce-scatter input in the default stream because then we must have the default stream wait for the reduce-scatter (or else after, the reduce-scatter input will be freed with its memory incorrectly reused in the default stream).
- We do not allocate the reduce-scatter output in the default stream even though its lifetime should contain the reduce-scatter itself for simplicity. I.e., this one could go either way.
- There does not need to be any synchronization between the reduce-scatter stream and the all-gather stream since they do not share tensors. The all-gather stream operates on the all-gather output (and input, which is a view into it), and the reduce-scatter stream operates on the reduce-scatter input (with gradients copied in) and the reduce-scatter output.

Other synchronization:
- When CPU offloading is enabled, we record an event after the non-blocking gradient D2H offload for the CPU to block on at the end of backward (to ensure that the copy finishes).
- We record an event after resharding after forward to a different world size for the all-gather copy-in/all-gather streams to wait on since that data is allocated in the default stream and used in the all-gather copy-in stream.

Explicit prefetch:
![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig06.png)

Implicit prefetch:
![Image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig07.png)


#### FSDP Checkpointing
Existing FSDP supports three kinds of state dicts: full, sharded, and local. We define a "clean" fully-qualified name (FQN) to be one without any `nn.Module` wrapper prefixes (e.g. `_fsdp_wrapped_module.` for FSDP or `module.` for DDP).
- A full state dict maps clean FQN to unsharded `torch.Tensor`. Since this may use too much GPU memory, it offers `rank0_only: bool` and `offload_to_cpu: bool` options. This requires all-gathering parameters.
- A sharded state dict maps clean FQN to sharded `DTensor`. For existing FSDP, this requires all-gathering parameters and resharding to per-parameter sharding.
- A local state dict maps clean FQN to the sharded `FlatParameter` as a `ShardedTensor`. This does not require communication but cannot be loaded into a different distributed training setup.

For per-parameter-sharding FSDP, we only support sharded state dict.
- Getting a full state dict can be implemented as a post-processing step to saving the sharded state dict.
- Sharded and local state dicts are equivalent since the training and checkpointing representation match.

### FSDP Dynamic Subclass
To avoid modifying fully-qualified names but still be able to override and add new methods, we dynamically construct a subclass and change the passed-in module's class:
```python
@contract(state_cls=FSDPState)  
def fully_shard(module: nn.Module, ...) -> nn.Module:  
  ...
  cls = module.__class__  
  new_cls =  type(f"FSDP{cls.__name__}", (FSDPModule, cls), {})  
  module.__class__ = new_cls  
  return module  
  
class FSDPModule:  
  # Override `nn.Module` methods as desired  
  # Add new methods as desired
```

### fp8
See https://github.com/pytorch/pytorch/pull/114733#issuecomment-1832374773 for some description of (1) the plan for fp8 and FSDP and (2) what we require from the fp8 library (e.g. float8-experimental or TransformerEngine).


### Discussion

**What about auto wrapping?**
For context, auto wrapping refers to "automatically" traversing the module tree and applying FSDP via the `auto_wrap_policy` argument. It _does not_ refer to automatically finding the right modules to apply FSDP to. For example, for `fully_shard`, the existing `ModuleWrapPolicy` is effectively equivalent to the following code:
```python
for module in model.modules():
  if isinstance(module, module_classes):
    fully_shard(module, **kwargs)
fully_shard(model, **kwargs)
```
More precisely, auto wrapping follows a post-order traversal to determine which modules to apply the API to and with which kwargs, performs some checks, and then actually makes the function calls. This post-order traversal applies to other APIs as well like activation checkpointing, for which there exists an `apply_activation_checkpointing()` API that calls into original FSDP `_recursive_wrap()` subroutine for the traversal.

One option then is to simply expose an API like:
```python
def post_order_apply(
  fn: Callable, module: nn.Module, policy, ignored_modules: Iterable[nn.Module], **kwargs
):
```
This is similar to `nn.Module.apply()` with some more functionality. `fully_shard` will need to be special-cased to always apply to the root module (e.g. as indicated by an attribute on the function itself like `fully_shard._force_root = True`).

The majority of open source users use auto wrapping, whereas internally only a few do. If people feel strongly, we can once again include an argument like `apply_policy` to `fully_shard` to mimic `auto_wrap_policy`. (Since `fully_shard` is not a "wrapper" in the existing sense, so "wrap" may be a misnomer.) In that case, activation checkpointing will have a standalone function for the post-order apply as well.


**Should we support `buffer_dtype`?**
Existing FSDP supports a `buffer_dtype` argument for enabling buffer mixed precision. However, the current semantics are not exactly aligned with the semantics for parameters. For buffers, existing FSDP does not maintain both the low and high precision copies. Instead, when saving a state dict, it in-place casts the buffers back to the high precision (losing the numeric precision).

For now, we defer implementing `buffer_dtype` for simplicity. If there is a future motivating use case, then we may consider maintaining both low and high precision copies (at the cost of higher memory usage) to align the semantics with parameters.

**How does FSDP work with shared parameters?**
For any API like `fully_shard` that (1) swaps existing parameters with new ones and (2) can be applied bottom-up, there is no way to preserve sharedness after the parameter swap. We need something like `torch.swap_tensor()` that preserves the references even after swapping (to-do: check if it supports swapping a `torch.Tensor` with a subclass like `DTensor`).

Thus, for now, we impose the same requirement as existing FSDP: shared parameters must be assigned to the same `fully_shard` instance. This requires some care with how `fully_shard` is applied.

**What about existing FSDP?**
One option is to add another argument to `FullyShardedDataParallel` like `use_per_param: bool = False` that if set to `True` calls into `fully_shard`. We can remap arguments or warn/error on invalid ones. This might help some users migrate. However, if users want the full power of `fully_shard` (e.g. `reshard_after_forward` as an `int`), then they should use `fully_shard` directly. We are preferring to not do this.

### Progress Tracker
The main code has landed in PyTorch. See https://github.com/pytorch/pytorch/issues/120003 for the remaining gaps, which may take more time to fill.

Some notes:
- The current non-test code sits at ~3k lines, whereas the existing FSDP non-test code sits at ~14k lines.
- We integrate fp8 all-gather first with https://github.com/pytorch-labs/float8_experimental.


cc @zhaojuanmao @mrshenli @rohan-varma @fegin @penguinwu @albanD @wanchaol @wconstab 

---

## 评论 / Comments

以下为 issue 下的全部 82 条评论，按时间正序排列（每条下方附原评论链接）。

### 1. @awgu · 2023-11-21 20:05:31 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1821602457)

See https://github.com/pytorch/pytorch/issues/114286 for tracing with `torch.compile`.

---

### 2. @mvpatel2000 · 2023-11-29 22:59:32 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1832835000)

> Flexible fp8 all-gather: fp8 weights and non-fp8 parameters can be flexibly mixed in the same all-gather (as long as their reduce-scatter uses the same dtype)

is this a hard constraint (reduce-scatter is same dtype)? I think there are a lot of benefits for fp8 all-gather but bf16 reduce-scatter

---

### 3. @awgu · 2023-11-30 05:01:17 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1833111891)

> > Flexible fp8 all-gather: fp8 weights and non-fp8 parameters can be flexibly mixed in the same all-gather (as long as their reduce-scatter uses the same dtype)
> 
> is this a hard constraint (reduce-scatter is same dtype)? I think there are a lot of benefits for fp8 all-gather but bf16 reduce-scatter

Sorry, my wording might be confusing. fp8 all-gather but bf16 reduce-scatter is exactly the use case we want to support :)
Maybe the pseudocode in the first part of this comment helps clarify things: https://github.com/pytorch/pytorch/pull/114733#issuecomment-1832374773

For a transformer block, we want to support something like:
- All-gather fp8 linear weights, bf16 layer norm parameters, and optional bf16 linear biases in one all-gather kernel (by viewing everything as an 8-bit dtype)
- Reduce-scatter bf16 linear weight gradients, layer norm gradients, and linear bias gradients (_all_ bf16) in one reduce-scatter kernel

For float8-experimental and TransformerEngine (I think), we can specify the dtype in which the fp8 weight's gradient should be returned, so the constraint is that that dtype should match the dtype used for other parameters, e.g. bf16.

If there is high demand for further allowing mixed dtypes for the reduce-scatter, we can consider allowing issuing 2 (or multiple) reduce-scatters for this communication group. (The fundamental constraint is that one reduce-scatter kernel can only use one dtype at the moment.)


---

### 4. @mvpatel2000 · 2023-11-30 06:59:42 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1833211237)

> For a transformer block, we want to support something like:
> 
> * All-gather fp8 linear weights, bf16 layer norm parameters, and optional bf16 linear biases in one all-gather kernel (by viewing everything as an 8-bit dtype)
> * Reduce-scatter bf16 linear weight gradients, layer norm gradients, and linear bias gradients (_all_ bf16) in one reduce-scatter kernel

Got it, thanks! This is super helpful :). The writeup is phenomenal, thank you for sharing everything in detail. Very excited for this!

---

### 5. @mvpatel2000 · 2023-11-30 07:08:15 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1833219353)

> Getting a full state dict can be implemented as a post-processing step to saving the sharded state dict.

@awgu would you mind detailing the recommended approach a bit more? I'm not sure I fully understand the post process step in mind. Thank you!

---

### 6. @awgu · 2023-11-30 07:27:46 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1833239349)

> > Getting a full state dict can be implemented as a post-processing step to saving the sharded state dict.
> 
> @awgu would you mind detailing the recommended approach a bit more? I'm not sure I fully understand the post process step in mind. Thank you!

Good question! This part is not fully fleshed out yet. I will discuss more with @fegin who is our expert on state dict.

My current understanding:
- FSDP's full state dict maps "clean" fully-qualified names (FQNs) to unsharded (i.e. full) `torch.Tensor`s, where "clean" means no `_fsdp_wrapped_module.` prefix, and it offers the options of rank-0-only and offloading to CPU.
- Given a sharded state dict mapping clean FQNs to sharded `DTensor`s, we can implement the full state dict behavior using normal  `torch` and `DTensor` APIs.
    - The FQNs are clean already from not using an `nn.Module` wrapper but instead the dynamic subclass.
    - For `rank0_only=False`, we can use [`redistribute()`](https://github.com/pytorch/pytorch/blob/5c3f03e2dd661dd1858fdcebb5d1448a8e23097b/torch/distributed/_tensor/api.py#L399) to convert from `Shard(0)` to `Replicate()` placement.
    - For `rank0_only=True`, we want to `gather()` the `DTensor` to rank 0. I am not familiar with exactly how this would work since it is not SPMD, but it should be doable. cc: @wanchaol 
    - For `offload_to_cpu=True`, we can make sure to call `.cpu()` while looping over the `DTensor`s.

The main part that is unclear to me is the precise API. We can imagine something like:
```
from ... import from_full_state_dict, to_full_state_dict
fsdp_model = ...
sharded_sd = fsdp_model.state_dict()
full_sd = to_full_state_dict(sharded_sd, rank0_only, offload_to_cpu)
...
sharded_sd = from_full_state_dict(full_sd)
fsdp_model.load_state_dict(sharded_sd)
```
However, I am not sure if we want to instead offload those helper functions to distributed checkpointing. Let us get back to you.

---

### 7. @wconstab · 2023-12-01 00:17:57 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1835036317)

> device gives the device for both initialization and training. Managed parameters and buffers are moved to this device before fully_shard returns. Aside from testing, this is typically a CUDA (or CUDA-like) device.


How important is it that fully_shard materializes the params on device eagerly?  For composability reasons, what if we wanted to do further model splitting (e.g. pipeline splitting) after applying fully_shard? 

---

### 8. @awgu · 2023-12-01 14:20:07 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1836196333)

> > device gives the device for both initialization and training. Managed parameters and buffers are moved to this device before fully_shard returns. Aside from testing, this is typically a CUDA (or CUDA-like) device.
> 
> How important is it that fully_shard materializes the params on device eagerly? For composability reasons, what if we wanted to do further model splitting (e.g. pipeline splitting) after applying fully_shard?

Thanks @wconstab  for reading and good question! First, let me share my thinking leading to that point, and we can see what we can do. This will be pretty verbose, but these days I want to document/share as much of what I am thinking as possible to avoid only one person holding many of the design constraints in their head.
- DDP _does not_ move parameters to GPU for the user because DDP supports CPU training. Since DDP only needs to be applied at the top level, users can simply do `DDP(model.cuda(), **kwargs)`.
- FSDP historically did not support CPU training, and FSDP has as further constraint that users cannot move the entire model to GPU at once.
    - @rohan-varma has landed changes to support CPU training for existing FSDP (https://github.com/pytorch/pytorch/pull/112145); however, it still requires that torch is built with CUDA. We would have to conditionally disable CUDA constructs (e.g. streams) based on the device.
- Because FSDP did not support or target CPU training, the `device_id` argument was a convenient way for FSDP to move managed module states to GPU for the user. However, without `device_id`, the user is responsible for the move. If the user forgot, then a FSDP would detect this upon the first forward and raise an error (which is not a great UX).
- Because the vast majority of FSDP usages want the model on GPU after initialization, I was thinking to change the default behavior for `fully_shard` to be to move to GPU.
    - For manual wrapping usages, users typically materialize the module to pass to FSDP directly on CUDA or do so on CPU and immediately call `.cuda()`.
    - For auto wrapping usages, users either use `device_id` or move the entire sharded model from CPU to GPU after auto wrapping (where the former is faster since flattening/sharding happens on GPU). 
    - Side note: We need to be disciplined on CUDA tensor construction inside FSDP. Otherwise, FSDP may not respect the device passed to `device_id`/`device` (https://github.com/pytorch/pytorch/issues/112658). Since https://github.com/pytorch/pytorch/issues/113300 was fixed, the onus is completely on FSDP to plumb correctly.

---

Returning to your question:
- For 3D parallelism (PP + TP + FSDP), I was originally expecting the order of sharding to be PP -> TP -> FSDP. Do you think there are cases where PP should be applied after already sharding with FSDP?
- If we want to support the usage you mentioned, I was thinking we want to pass `device="meta"`, so FSDP shards the parameters on meta device and does not materialize them. This will require _some deferred initialization API_ call later to materialize the sharded parameters (with appropriate randomness).

The current PR does not support this aforementioned `device="meta"` usage. I think that the deferred initialization API will _need_ to have FSDP-specific logic. Why? Because FSDP supports CPU offloading.
- Context: Where is `device` used in FSDP _after_ initialization?
    - (1) It defines the unsharded parameter's device.
    - (2) FSDP moves forward input tensors to this device if needed for the user. (This is in a similar vein to the initialization; since FSDP only supported GPU, we wanted minimal friction for users. We can revisit this choice though.)
- Without CPU offloading, we could do the following:
    - Context: Lazy initialization (`_lazy_init`) refers to when the FSDP modules must be finalized in terms of wrapping and device. It typically is upon the 1st forward, but it may be called for some other functions if needed. (We can also consider exposing a public API for manually calling this.)
    https://github.com/pytorch/pytorch/blob/b6d42318b4655aaf399b0ad71e37832bb38a9fd8/torch/distributed/_composable/fsdp/_fsdp_state.py#L66-L69
    - The order of operations would be: `fully_shard` initialization on meta device -> deferred initialization call to materialize sharded parameters on GPU -> use the sharded parameters' device to derive the new `device` in `_lazy_init`.
    - We make the `unsharded_param` construction lazy (running in `_lazy_init`), where we change `self.device` here (which is the one passed through the `device` arg) to get the device from the `sharded_param`, which we expect to be moved to GPU now by the deferred initialization API: https://github.com/pytorch/pytorch/blob/b6d42318b4655aaf399b0ad71e37832bb38a9fd8/torch/distributed/_composable/fsdp/_fsdp_param.py#L306-L312
    We reset `FSDPState._device`, which is used to move input tensors to GPU for the user, to the sharded parameters' device (need uniform device!). This moving behavior right now is only for the root FSDP to avoid unnecessary CPU overhead in the typical case.
- With CPU offloading:
    - The issue is that we _do not_ want to move offloaded sharded parameters to GPU. The deferred initialization API _must_ ignore these parameters. However, without some FSDP-specific handling, there is no way to know distinguish that those parameters are meant to be kept on CPU!
    - Furthermore, with CPU offloading, we _cannot_ derive the `unsharded_param` device from the `sharded_param` device, which is always CPU. This would require a second sort of `compute_device` argument that is _only_ used when CPU offloading. In that case, I would vote for it to be added to `OffloadPolicy`, but even then, it might also be confusing to users.
    - Is this meta device initialization actually to be used with CPU offloading (i.e. is this a real composition that we care about)? I am not sure. However, I would prefer to error on the side of caution and keep things as composable as possible.



---

### 9. @wconstab · 2023-12-01 16:02:18 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1836360430)

A few responses while i think of them

> If the user forgot, then a FSDP would detect this upon the first forward and raise an error (which is not a great UX)

I could be wrong, but i think its acceptable to just raise errors for wrong device (as long as we can reliably do so instead of silently proceeding and doing something wrong or with bad perf due to on-demand copies or something).  I think i'd prefer simplicity of the system over convenience in this case.

> FSDPState._device, which is used to move input tensors to GPU for the user

I'm also wondering if this is a needed convenience or if its really just enabling worse user code- in some cases its actually important to know this (if you want to ensure your dataloader is producing tensors on the right device for instance).

> For 3D parallelism (PP + TP + FSDP), I was originally expecting the order of sharding to be PP -> TP -> FSDP. Do you think there are cases where PP should be applied after already sharding with FSDP?

A few answers to this. (1) is we may need to define an order of composition due to overall constraints, but we haven't yet.  so lets try to align on that as a team.  My own assumption was to do TP -> DP -> PP, but I have heard good arguments for the PP-first approach.  (2) is we might want to be more flexible in allowing different orderings, that certainly seems like "composability" in its extreme, but may not be possible.

> With CPU offloading:

ill have to come back to this point, haven't thought about it.

---

### 10. @mvpatel2000 · 2023-12-01 23:17:43 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1836909421)

Minor comment while FSDP is being redesigned: it would be nice to expose forward/backward prefetch limits in the public API in the rewrite for CPU bottlenecked workloads for cases with non-homogenous wrapping where setting these to the default value 1 is insufficient

---

### 11. @awgu · 2023-12-01 23:33:12 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1836921703)

> Minor comment while FSDP is being redesigned: it would be nice to expose forward/backward prefetch limits in the public API in the rewrite for CPU bottlenecked workloads for cases with non-homogenous wrapping where setting these to the default value 1 is insufficient

We hear you! We plan to include it in `CommPolicy` (I renamed it from `PrefetchPolicy` originally since we can expose some other options too in the future, e.g. should the all-gather/reduce-scatter streams use high priority? should we allow for using NCCL group coalescing instead of copy-in/out for collectives?).

---

### 12. @mvpatel2000 · 2023-12-01 23:44:39 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1836929378)

> We hear you! We plan to include it in `CommPolicy` (I renamed it from `PrefetchPolicy` originally since we can expose some other options too in the future, e.g. should the all-gather/reduce-scatter streams use high priority? should we allow for using NCCL group coalescing instead of copy-in/out for collectives?).

Thanks!! That's great :D 

---

### 13. @mvpatel2000 · 2023-12-04 16:13:24 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1838976403)

@awgu This rewrite basically solves almost all my concerns with FSDP, so I'm going to get greedy and ask for one more :) 

When writing activation checkpointing with FSDP, one annoying bit is that it requires modules to be wrapped with activation checkpointing. This is useful for simple activation checkpointing at block level, but it makes selective checkpointing very difficult. 

As an example, consider a transformer with an expansion_ratio of 4 and gelu as an activation function. I would really like gelu to not store a copy of activations, especially because it is in the expanded state. Currently, I have two options:

- write a custom backward pass with `torch.autograd.Function` which works but is brittle to changes and annoying
- move gelu + mlp2 in the FFN into a separate torch module, which is horrible from a readability perspective

Currently, the API lets me target modules and say disable storing input except for the start of the module. Ideally, I would like an API that lets me specify a layer and disable caching input for that layer so I can just specify gelu without writing nasty code

This may already be possible! If so, please feel free to correct me. Also feel free to say this rewrite won't be able to address this

---

### 14. @mvpatel2000 · 2023-12-04 16:15:17 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1838979995)


> > For 3D parallelism (PP + TP + FSDP), I was originally expecting the order of sharding to be PP -> TP -> FSDP. Do you think there are cases where PP should be applied after already sharding with FSDP?
> 
> A few answers to this. (1) is we may need to define an order of composition due to overall constraints, but we haven't yet. so lets try to align on that as a team. My own assumption was to do TP -> DP -> PP, but I have heard good arguments for the PP-first approach. (2) is we might want to be more flexible in allowing different orderings, that certainly seems like "composability" in its extreme, but may not be possible.
> 

Adding in unsolicited two cents -- I prefer PP first because I would like to change my FSDP config inside different PP blocks. The use case I am thinking of is pipelining across two different clusters with different hardware setups that require different FSDP params for optimal performance. I would suspect the PP first would give an easier user interface for this scenario

---

### 15. @awgu · 2023-12-04 19:31:59 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1839338580)

@mvpatel2000 For the selective activation checkpointing, I do not think there is anything publicly available in PyTorch at this moment, but there is an example publicly in xFormers: [implementation](https://github.com/facebookresearch/xformers/blob/238341a48300ba7112908cb6c591d9a46196e714/xformers/checkpoint.py#L98), [unit test](https://github.com/facebookresearch/xformers/blob/238341a48300ba7112908cb6c591d9a46196e714/tests/test_checkpoint.py#L37). We have to check if this composes with FSDP, but since it is based on `saved_tensors_hooks`, I think it should work.

Let me look into the plan around PyTorch-native support for this so that it can be more easily accessible. So far, I think selective activation checkpointing is only available as part of `torch.compile`.

---

### 16. @awgu · 2023-12-11 20:23:54 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-1850831321)

Two updates:
1. Evaluating on internal recommendation models, the current all-gather copy-out and reduce-scatter copy-in have too much CPU overhead and achieve poor GPU memory bandwidth when written using native PyTorch. We are investigating **custom kernels** for these copies, which serve as the main performance differentiator between flat-parameter and per-parameter sharding. The main gain comes from bypassing framework overheads.
2. In that evaluation, we encountered the tradeoff of whether we want to overlap the _next_ all-gather copy-in with the _current_ all-gather copy-out. We discuss this trade off in depth below.

---

**Should we overlap the next all-gather copy-in with the current all-gather copy-out?**
In the original implementation, we _do not_ overlap these to save memory. The pattern looks like:
- Allocate all-gather output tensor and _view_ into it for the all-gather input tensor
- Copy-in the sharded parameters into the all-gather input tensor
- All-gather
- Copy-out the unsharded parameters

In particular, the all-gather input and output share the same base tensor. To only have a single all-gather tensor alive at once, we have the next copy-in to wait for the current copy-out (i.e. we do not allocate the next all-gather tensor until the previous one is no longer used). However, this means that the copy-out and copy-in are fully exposed (i.e. not overlapped with communication).

If we want to overlap them (and if doing so does not degrade the overall copy and collective performances), then we must change the synchronization to allow both the current and next all-gather tensors to be alive at once. We implemented this in https://github.com/pytorch/pytorch/pull/114733/commits/1106d4fa8a9159c5a3b294ce766f1312f73a3a6b. However, we cannot enable this by default because it increases FSDP's peak memory usage for frozen-parameter cases.

Without any frozen parameters, the memory contribution looks like:
- In forward: 2x "layer size" from current all-gather and current copy-out
- In backward: 3x "layer size" from current parameters, current gradients, and next all-gather.
Therefore, assuming that the true peak memory happens in backward, we can safely use 3x "layer size" in forward without increasing the peak memory.

However, with frozen parameters (e.g. in parameter-efficient fine-tuning), the backward contribution looks closer to ~2x from current parameters, small current gradients, and next all-gather. As such, we cannot safe use 3x "layer size" without risking increasing the peak memory. Namely, for workloads prioritizing memory, having the copy-out and copy-in exposed to save an extra 1-2 GB may be worth it. Thus, we probably need to gate this behavior behind a flag or more generally a `"reduce_memory"` mode vs. a `"increase_throughput"` mode.


Another option is to make the all-gather input not a view into the all-gather output. I am not sure if this is desirable though because it will still require an extra `1/W` factor of memory for the small-scale memory-constrained case and includes extra copying inside the NCCL all-gather in the large-scale throughput-focused case. I.e., it might be a medium point, but it might not be good for either case.

Update: Even for Llama-7B and 8 GPUs, the increase is only ~0.3 GB, so we may just overlap always.





---

### 17. @YangFei1990 · 2024-04-16 23:56:03 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2060087433)

Maybe a naive question, what is the motivation to replace the parameters with `DTensors`? From what I see the collectives are still controlled by the FSDP implementation itself (all-gather/reduce-scatter) and there is no auto-completion for CCs. 
A bit confused what role does `DTensor` play here.

---

### 18. @awgu · 2024-04-17 01:54:49 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2060198593)

@YangFei1990 That is a good question!

We use `DTensor` as the sharded parameter representation since it provides a few benefits:
1. Since `DTensor`s hold their sharding information directly on themselves (at the tensor level), users can manipulate them directly. For example, instead of having to implement a `summon_full_params()` API, the user could use `DTensor` APIs directly like `DTensor.full_tensor()` to convert to a replicated `torch.Tensor` (all-gathering sharded dimensions appropriately). The same applies to their gradients.
2. We can rely on `DTensor` infra for ops like `clip_grad_norm_`, which otherwise would require custom distributed implementations that are aware of the sharding. In fact, we are able to directly use `torch.nn.utils.clip_grad_norm_` with this FSDP implementation now ([example](https://github.com/pytorch/pytorch/blob/1fd9e320ea415c4b221799863a334c842bdb6ff2/test/distributed/_composable/fsdp/test_fully_shard_clip_grad_norm_.py#L70)).
3. We can rely on `DTensor` infra for random ops (i.e. `DTensor` will ensure that random ops are correct with respect to the tensor's global shape). This allows us to provide a simpler meta-device initialization flow, where we can shard on meta device and materialize onto GPU _after_ sharding ([example](https://github.com/pytorch/pytorch/blob/1fd9e320ea415c4b221799863a334c842bdb6ff2/test/distributed/_composable/fsdp/test_fully_shard_init.py#L511-L523)).
4. We can have `model.state_dict()` and `optimizer.state_dict()` directly use `DTensor` like FSDP1's sharded state dict. Alternatively, we could have model state dict pre-save hooks to wrap with `DTensor` and pre-load hooks to unwrap from `DTensor`, but this would not work optimizer state dict, where the sharding info is not available on the optimizer. (In other words, this makes `model.state_dict()` and `optimizer.state_dict()` produce valid sharded state dicts out-of-the-box.)

This being said, making the sharded parameters `DTensor`s can lead to some sharp edges. For example, we would need to figure out our `DTensor` custom op support story in order for users to plug in an optimizer that uses a custom op, or if the user is not using `DTensor` for their tensor parallelism, then having `DTensor` only represent 1 dimension of sharding may be confusing.

Let me know what you think!

---

### 19. @YangFei1990 · 2024-04-17 17:29:16 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2061833581)

Thanks @awgu for the detailed explanation, very helpful! 
So from my perspective usage of `Dtensor` for FSDP is ok even if user does not use `Dtensor` for TP, it is something user should handle. However the custom ops are a bit concerning, how does `Dtensor` perform for custom ops? Given here `Dtensor` is not responsible for any CC auto-completion, I would expect they just act like normal tensors?   
A side question, does `Dtensor` provide any benefit for `torch.compile`?

---

### 20. @awgu · 2024-04-17 19:20:11 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2062036197)

> So from my perspective usage of Dtensor for FSDP is ok even if user does not use Dtensor for TP, it is something user should handle. 

That makes sense to me!

> However the custom ops are a bit concerning, how does Dtensor perform for custom ops?

We should have some proposal/design for this soon. cc: @wanchaol @wz337 
In my naive understanding, the main requirements are that the user needs to register the custom op through normal PyTorch mechanisms (torch library?) and then provide some sharding rules (for which we may provide some utilities for common ones).

> Given here Dtensor is not responsible for any CC auto-completion, I would expect they just act like normal tensors?

Yes, we do not use the `DTensor`s for communication inside the FSDP runtime, so we effectively manipulate them like normal tensors.

> A side question, does Dtensor provide any benefit for torch.compile?

I think it should. cc: @wanchaol @bdhirsh @yf225 on the latest status here

---

### 21. @wanchaol · 2024-04-17 23:47:14 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2062708859)

> We should have some proposal/design for this soon. cc: @wanchaol @wz337 In my naive understanding, the main requirements are that the user needs to register the custom op through normal PyTorch mechanisms (torch library?) and then provide some sharding rules (for which we may provide some utilities for common ones).

Yes! @YangFei1990 The main thing we need to do here is to make sure the custom op in the third party optimizers are registered in the PyTorch way (i.e. going through dispatcher, torch.Library), and they defines a sharding strategy for the custom op, @wz337 is working on a proposal soon. Once the custom op is going through the disapatcher, defining the sharding strategy can be as easy as `register_sharding(custom_op, pointwise_strategy)` if the custom op is pointwise op, a bit more involved if it's not pointwise. We'll by default support all `torch.optim` optimizers and for custom optimizers there will be a tutorial to document what to do.

The main motivation on this is that FSDP performs sharding, and for optimizer computation one could not simply assume it's local shard computation as it might be wrong numerically. Today FSDP1 only works for pointwise optimizers, but it can't deal with non-pointwise optimizers (i.e. AdaFactor) easily because the sharding information got lost in optimizer computation.


---

### 22. @rishabh135 · 2024-04-26 20:57:01 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2080109096)

@wanchaol This looks really relevant for some of my work as well, can you please share the proposal for the custom op when it is live?

Thanks, appreciate the details.

---

### 23. @ad8e · 2024-04-29 03:16:45 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081823135)

> For HSDP, we assume sharding on the 0th mesh dim and replication on the 1st mesh dim

Shouldn't it be the other way around? Sharding on the last dimension (with the adjacent device ranks, thus more comms) and replication on the first dimension.

---

### 24. @awgu · 2024-04-29 03:21:57 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081826775)

> > For HSDP, we assume sharding on the 0th mesh dim and replication on the 1st mesh dim
> 
> Shouldn't it be the other way around? Sharding on the last dimension (with the adjacent device ranks, thus more comms) and replication on the first dimension.

Good catch! Let me fix this. We should be sharding on the 1st mesh dim and replicating on 0th mesh dim.

---

### 25. @awgu · 2024-04-29 03:24:20 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081828589)

@ad8e I did a quick command + f to search but could not find it. Could you point me to where it says that?

---

### 26. @ad8e · 2024-04-29 03:24:41 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081828876)

It's at https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md

---

### 27. @awgu · 2024-04-29 03:25:45 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081829713)

@ad8e Thanks! Let me submit a PR tomorrow to fix it.

---

### 28. @ad8e · 2024-04-29 03:36:11 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081836997)

I'm curious how FSDP would work with Expert Parallel. Consider this mesh on an 8 GPU system:
Attention: [tp: 2] [dp: 4]
Feedforward: [expert parallel: 4] [dp: 2]

Notice that the dp world size is different between the attention and feedforward layers. Does this mean sharding with FSDP two separate times, and then the interleaving FSDP instances cooperate with each other?

We aren't currently training this way, but I think it's how the major MoE labs are functioning. TP world size can't be too big, but EP world size must be very big or else weight transfer comms explode (or else PP is required, with dropless MoE).

---

### 29. @ad8e · 2024-04-29 04:03:17 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081853812)

@awgu Would it help you if I migrated our internal codebase to FSDP2 now, or would you prefer more time to work on it first? I can try copying the interface from torchtitan, then compare to FSDP1. We get 53% MFU on an HGX. I can start after CoreWeave updates their images to 2.3.

---

### 30. @awgu · 2024-04-29 04:16:35 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081862596)

@ad8e I will admit that I am not caught up on the current MoE approaches but would be interested to learn more.

> Does this mean sharding with FSDP two separate times, and then the interleaving FSDP instances cooperate with each other?

This makes sense to me. We can shard the Attention and FFN in separate FSDP groups (with different FSDP `mesh` args) and include collectives to "reshard" activations when changing DP size.

I think that the stream synchronization in FSDP1/2 should still be correct even with different NCCL process groups across FSDP groups.

By the way, if I wanted to read up more on current MoE parallelization approaches, do you have any recommendations?

---

> Would it help you if I migrated our internal codebase to FSDP2 now, or would you prefer more time to work on it first? I can try copying the interface from torchtitan, then compare to FSDP1. We get 53% MFU on an HGX. I can start after CoreWeave updates their images to 2.3.

I think FSDP2 would be ready to try out. The main functionality is all landed (notable gaps listed in https://github.com/pytorch/pytorch/issues/120003). Your feedback would be much appreciated.

Edit: There might have been some relevant PRs that landed after 2.3 branch cut 🤔 
If you are pinned to 2.3, then maybe it is worth waiting until 2.4. Perhaps, this is the challenge with having FSDP in-core as opposed to out-of-core.

---

### 31. @ad8e · 2024-04-29 04:34:15 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2081874349)

> By the way, if I wanted to read up more on current MoE parallelization approaches, do you have any recommendations?

The approaches I believe people are using are:

1. Dropless MoE (megablocks), with pipeline parallel. Mixtral and DBRX both claim to be dropless. Megablocks has a paper, but I'm not sure it's very useful. Databricks did most of the engineering for this.
2. Old-school MoE: expert parallel. This drops tokens, but it might be more efficient training-wise. OpenAI and Google used this before; I'm not sure what they're doing now. ST-MoE is the paper for this: https://arxiv.org/abs/2202.08906
3. Non-LLM MoE: I've heard good things about Soft MoE: https://arxiv.org/abs/2308.00951. I'm not knowledgeable about this.

The key differentiation between expert layers and normal layers is that the expert layer has an absurd width, so the weights are very expensive to store and communicate, but the activations are just normal-size. Since the weights are so big, it's difficult to communicate them as FSDP does. This is why MoE pushes towards less-desirable parallelization techniques: PP and EP.

There are people more knowledgeable than me in the [(inactive) MoE reading group in the EleutherAI discord](https://discord.com/invite/zBGx3azzUn). I'm not an expert; I'm mostly speculating on these frontier labs based on my own MoE experiences. I believe `main_horse` specializes in MoEs.

> I think that the stream synchronization in FSDP1/2 should still be correct even with different NCCL process groups across FSDP groups.

That's really impressive.

> Edit: There might have been some relevant PRs that landed after 2.3 branch cut

I'll see if CoreWeave's nightly images start working. They are currently broken, but CW's 2.3 work may fix their issues.

---

### 32. @mvpatel2000 · 2024-04-29 13:45:27 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2082798010)

@awgu @ad8e some additional commentary on MoEs. [LLMFoundry](https://github.com/mosaicml/llm-foundry) provides a repo to train dropless MoEs via [MegaBlocks](https://github.com/databricks/megablocks), eg see yaml [here](https://github.com/mosaicml/llm-foundry/blob/main/scripts/train/yamls/pretrain/testing-moe.yaml). These are trainable with FSDP1 -- we will eventually migrate to FSDP2. 

> I think that the stream synchronization in FSDP1/2 should still be correct even with different NCCL process groups across FSDP groups.

I can confirm this. The biggest challenge however is that FSDP _over_ synchronizes. We would want communication/computation to better overlap between blocks, but sharing a PG from torch's perspective breaks that. See this [PR](https://github.com/pytorch/pytorch/pull/116611) (not merged) which attempted to fix this, which was abandoned at the time since torch had an (unrelated) bug in nightly which caused DTensor training to NaN which we originally (incorrectly) attributed to this PR. 

I believe the write long term solution is to wait on specific events and not the entire stream. We got around this by hacking a lot of stuff into torch autograd engine and FSDP monkeypatches, both of which are dispreferred. 

@awgu I can send you some example traces offline if helpful. 

---

### 33. @ad8e · 2024-05-08 20:07:41 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2101340700)

PyTorch nightly's dataloader broke when using 16 GPUs, so I wasn't able to test FSDP2. I'll try again some other time.

---

### 34. @ad8e · 2024-05-14 01:27:56 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2109103103)

Feedback:

Loading appears to be through DCP. DCP is a mess currently; it's poorly documented and the APIs are not good. I had difficulty guessing the interfaces: why the model should be wrapped in a ModelWrapper, why the state dict must be wrapped in another dict, whether `get_model_state_dict` is compatible with FSDP1/FSDP2/DTensor, which device the model should be on (`meta` doesn't work), whether to use `StateDictType` or `dcp.state_dict.StateDictOptions`, what `torch_save_to_dcp` actually does, how to separate the model and optimizer files (I gave up), and what the error messages mean when it complains about key errors or empty model dicts. `no_dist` was removed from the interface, but it's still required for re-saving a single torch save file, so I had to call internal functions. DCP isn't your project, but the integration caused significant issues.

I wasn't able to get FSDP2 working, because it reports `RuntimeError: aten.embedding.default: got mixed torch.Tensor and DTensor, need to convert all torch.Tensor to DTensor before calling distributed operators!`, where the embedding is the first op in a normal Llama3 transformer. I don't have a good testcase and didn't try torchtitan, so I'll ignore this issue.

The model init flow is painful. I can use a meta device context for model creation with FSDP2, but there are two types of tensors: temporary buffers (like attention masks and rotary caches), and parameters. The first type does not cooperate with meta devices and `to_empty`. If I try to init these buffers on the GPU and the params on the meta device, it's still unclear how to selectively call `to_empty` on just the buffers I want, since `to_empty` is a `nn.Module` function, and `Module.device()` doesn't exist to detect if a module was already initialized. It's also strange having the buffer ignore the device context, and using `device='cuda'` is only possible with `torch.cuda.set_device(local_rank)`, which was deprecated.

When not loading a model from checkpoint, I need to implement `model.init_weights` so that I can call it after FSDP sharding. This separates the parameter declaration from the init functions, but they logically belong together. Maybe the right pattern here would be for me to override reset_parameters. I haven't yet figured out how to handle the RNG state across GPUs; maybe I don't need to worry about it?

DTensor doesn't support fused layers (like QKV as a single matrix).

`_register_load_state_dict_pre_hook` didn't work.

---

### 35. @awgu · 2024-05-14 10:26:40 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2109839363)

Thanks @ad8e for the detailed feedback! This is helpful.

> I wasn't able to get FSDP2 working, because it reports RuntimeError: aten.embedding.default: got mixed torch.Tensor and DTensor, need to convert all torch.Tensor to DTensor before calling distributed operators!, where the embedding is the first op in a normal Llama3 transformer. I don't have a good testcase and didn't try torchtitan, so I'll ignore this issue.

FSDP1 and FSDP2 rely on the almost exactly same mechanism for all-gathering parameters: being an `nn.Module` wrapper to override `nn.Module.forward` and using an `nn.Module` forward pre-hook, respectively. The assumption (which is not always correct) is that a parameter is only used inside its `forward`. For FSDP2, the manifested error message is the one you saw: the parameters were not switched from sharded to unsharded, so they are still `DTensor`s during forward. The experience to hit this error and have to work around it is understandably unpleasant, but the silver lining is that it can generally be worked around by changing how `fully_shard` is called or the module `forward` definition to make sure a module's parameters are used only in its `forward`.

> The model init flow is painful. 

What you said is fair! Meta-device init has been a longstanding challenge for us with a lot of opposing opinions. I am not sure if you are familiar with the way FSDP1 does it, but with FSDP2, we were trying to at least improve upon that.

> there are two types of tensors: temporary buffers (like attention masks and rotary caches), and parameters. The first type does not cooperate with meta devices and to_empty. If I try to init these buffers on the GPU and the params on the meta device, it's still unclear how to selectively call to_empty on just the buffers I want

I wanted to understand better why you want to initialize the buffers on GPU. This seems related to your gripe with `model.init_weights` since the torchtitan Llama implementation initializes the buffers on meta first and has `model.init_weights` initialize the buffers. IIUC, there is a constraint that your buffers need to be initialized directly on GPU? Then, for not being able to conditionally apply `model.to_empty()` semantics to specific tensors, we may discuss with PyTorch Core (e.g. can we add a predicate to `to_empty` or just allow user to provide their own lambda?).

> It's also strange having the buffer ignore the device context

This sounds like it is still related to having to initialize the buffers directly on GPU while inside a `with torch.device("meta")` context.

> using device='cuda' is only possible with torch.cuda.set_device(local_rank), which was deprecated

PyTorch's messaging on this seems wrong 🤔 . We should probably clarify. `torch.cuda.set_device(local_rank)` is heavily used for distributed. I see `DeviceMesh` calling it, it being recommended for DDP and in FSDP docs, and it being prevalent through existing distributed code.

> _register_load_state_dict_pre_hook didn't work.

What do you mean by "didn't work"?

---

### 36. @ad8e · 2024-05-14 20:57:30 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2111126732)

> For FSDP2, the manifested error message is the one you saw: the parameters were not switched from sharded to unsharded, so they are still DTensors during forward

After you mentioned the model isn't being unsharded, I tried changing `model.forward(x)` to `model(x)`, which fixed it. FSDP1 permitted this but FSDP2 did not. My model's params were already only used inside `forward`, so I didn't have to change them.

After this issue was resolved, I hit an OOM with Llama-3 8B on an 8xH100, which is unexpected but I still have no testcase so I'm diagnosing things.

> I am not sure if you are familiar with the way FSDP1 does it, but with FSDP2, we were trying to at least improve upon that.

Yeah, it had different problems. For large models, I just tolerated the model being init-then-also-loaded, slowly on 1 CPU.

> IIUC, there is a constraint that your buffers need to be initialized directly on GPU?

This only applies to [Flash's RotaryEmbedding](https://github.com/Dao-AILab/flash-attention/blob/5cdabc2809095b98c311283125c05d222500c8ff/flash_attn/layers/rotary.py#L346), which expects to init the buffer during `__init__`, and isn't something we can change. In the non-FSDP case, it must be init on CPU or GPU, but not on Meta. (If it's init on CPU, then `model.to('cuda')` would move it to GPU.) For now, after FSDP has finished, I iterate through the model's modules and detect instances of FlashRotary, then call `module.inv_freq = module._compute_inv_freq(device)` specifically for this buffer type. I'm ok keeping a special case for FlashRotary if it's the only special case.

I don't have a good idea of how the init flow should work; our main issue is that we have an interface boundary. We have a variety of different model files, such as Llama and Mixtral. These model files know their initialization scales and what their buffers are. Then we have wrapper code, with these options: (FSDP/no FSDP), (inference/training), (init from scratch/load). This creates an interface issue: I would like the wrapper and model code to be agnostic of each other's options.

Let's consider the current torchtitan FSDP sharding process. We init the model on meta device, then we TP-shard, then we FSDP-shard. The model's memory is allocated during FSDP sharding. Persistent parameters are created after FSDP sharding: by `init_weights` from scratch, or by loading from checkpoint. The only issue is the non-persistent buffers. A non-persistent buffer can be created at a few points:

1. during initial model creation, ignoring the meta device. But then the FSDP sharding function would have to be aware of it and preserve its memory by using `to()` instead of using `to_empty()`.
2. During FSDP's `param_init_fn`, which is inside the trainer code, which doesn't know about the model's internal details. Maybe I could add a method to the relevant modules, like `module.if_this_method_exists,_call_this_method_to_initialize_buffers_during_FSDP_init()`. An ideal case would be to automatically detect all non-persistent buffers and call `reset_parameters` for only these buffers. However, there isn't a good way to detect "modules consisting of non-persistent buffers".
3. After FSDP sharding. `init_weights` is not the right place to initialize non-persistent buffers, since it would initialize the persistent parameters too, which is unnecessary if the model is loaded from checkpoint. So there would be both `init_buffers` and `init_params`.

> What do you mean by "didn't work"?

The hook I registered didn't run. It did run with FSDP1, before I overhauled everything, but I don't know which change I made was responsible.

```
    self._register_load_state_dict_pre_hook(self.load_hook)

    def load_hook(self, state_dict, prefix, *args):
        print("I ran!")  # doesn't appear with FSDP2+DCP, but did appear with FSDP1+load_state_dict. Maybe it's a DCP issue with set_model_state_dict vs load_state_dict
        if prefix + "wq.weight" in state_dict:
            wq = state_dict.pop(prefix + "wq.weight")
            wk = state_dict.pop(prefix + "wk.weight")
            wv = state_dict.pop(prefix + "wv.weight")
            state_dict[prefix + "wqkv.weight"] = torch.cat([wq, wk, wv])
```

---

### 37. @ad8e · 2024-05-15 05:21:05 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2111608172)

Torch nightly, loading Llama3-8B from checkpoint:

FSDP2: TP2 DP4: loss starts at 13.4
FSDP1: TP2 DP4: loss starts at 3.6. To change FSDP1<->FSDP2, I swap a short FSDP section and everything else is the same.

FSDP2: DP8, LR=0.0: loss starts at 3.6, but the run freezes after step 1.
FSDP2, DP8, LR=4e-5: loss starts at 3.6, but OOMs on rank 0 on step 2. The other ranks don't OOM. This is an H100 SXM (80 GB), with context length 8192, batch size 1.
FSDP1: DP8: loss starts at 3.6

The beginning of the run complains that `/usr/local/lib/python3.10/dist-packages/torch/distributed/optim/__init__.py:28: UserWarning: TorchScript support for functional optimizers isdeprecated and will be removed in a future PyTorch release. Consider using the torch.compile optimizer instead.`, which could be a Nightly problem. FSDP2 doesn't work on 2.3 either.

Eta Syra fixed the CoreWeave nightly images, so I no longer have to bug her every time I try a Nightly. I'll stick to FSDP1 for my runs for now, but if you have anything you want me to test, I can do so occasionally. (FSDP1 has issues as well, such as the process_group argument not working with TP; we have to use the undocumented device_mesh argument. Probably related [to this](https://github.com/pytorch/pytorch/blame/8bf9e99cead36db15fb7c09455f2b3fb4f6015f3/torch/distributed/fsdp/fully_sharded_data_parallel.py#L494).)

---

### 38. @weifengpy · 2024-05-15 06:47:30 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2111709170)

> FSDP2: TP2 DP4: loss starts at 13.4

@ad8e I happen to debug this numeric issue recently in FSDP2. For my case, it's because of incorrect code in loading model state dict. For non-zero ranks, `mode.parameters()` shows exrtremely tiny value (e-13). Are you interested in doing the same debugging? or feel free to share code around loading model state dict

for Llama3-8B, vocab size is `128 * 256`, thus a random initialized model should yield loss `10.3` (`-numpy.log(128 * 256)`). `13.4` shows something went wrong obviously (maybe on non-zero ranks)

---

### 39. @weifengpy · 2024-05-15 06:50:24 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2111712983)

> FSDP2: DP8, LR=0.0: loss starts at 3.6, but the run freezes after step 1

are you interested in using `py-spy` to print stacktrace for each rank so we can have a better guess of what went wrong? 

or do you think it's simply because of OOM? OOM with `8192, batch size 1` shows something wrong during model init.  Any chance to include memory traces? https://pytorch.org/blog/understanding-gpu-memory-1/ 

---

### 40. @ad8e · 2024-05-15 07:22:25 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2111770020)

I'll try to diagnose the high loss and freezes tomorrow, but I have some high priority projects that may push this work back.

I'm not sure what the reason for the freeze is. FSDP1 takes 80.4 GB out of 85.9 GB max (H100) with the same setup, so the FSDP2 failure could be something like torch.compile not working with layers or non-persistent buffers. Torchtitan had some workarounds, but I ignored them since I didn't see any error messages.

---

### 41. @ad8e · 2024-05-26 06:45:49 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2132091218)

I'm sure the freeze after step 1 is not caused by OOM, since this model I'm testing with has all its transformer layers removed, so it takes little memory.

I poked `py-spy` for a while but couldn't get it working. Calling `ps` produces a waterfall of `pt_main_thread`, and `py-spy` isn't able to see any of them. I'm on CW-hosted H100s, so this is their slurm-on-kubernetes system, called "SUNK". 
```root@slurm-h100-reserved-212-01:/app# ps -e
    PID TTY          TIME CMD
      1 ?        00:00:03 s6-svscan
     18 ?        00:00:00 rc.init
     19 ?        00:00:00 s6-supervise
     20 ?        00:00:00 s6-linux-init-s
     27 ?        00:00:00 s6-supervise
     28 ?        00:00:00 s6-supervise
     29 ?        00:00:00 s6-supervise
     36 ?        00:00:00 s6-ipcserverd
     56 ?        00:00:00 bash
     61 ?        00:00:00 sshd
     75 ?        00:00:00 bash
     77 ?        00:01:13 slurmd
3899441 ?        00:00:00 slurmstepd
3899445 ?        00:00:00 slurm_script
3899459 ?        00:00:00 srun
3899460 ?        00:00:00 srun
3899468 ?        00:00:13 slurmstepd
3899474 ?        00:00:57 pt_main_thread
3899475 ?        00:01:00 pt_main_thread
...
3903753 ?        00:00:00 pt_main_thread
3903756 ?        00:00:00 pt_main_thread
3904087 ?        00:00:07 wandb-service(2
3904179 ?        00:00:00 git
3904518 pts/0    00:00:00 ps
root@slurm-h100-reserved-212-01:/app# sudo py-spy dump --pid 3903756
Error: Failed to get process executable name. Check that the process is running.
Reason: Permission denied (os error 13)
Reason: Permission denied (os error 13)
```

---

### 42. @ad8e · 2024-05-26 06:55:13 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2132093512)

High loss testcase: I train a model, then load it in both FSDP1 and FSDP2, 2x2 DP/TP. Final loss of saved model is 4. Starting loss of model when loaded with FSDP1 is 4, and starting loss when loaded with FSDP2 is 5.

Model config (llama3):
```
hidden_dim: 16
n_layer: 1
n_head: 2
kv_heads: 2
vocab_dim: 4096
multiple_of: 8
ffn_dim_multiplier: 0.1
```

Code I used to print, which prints (rank, local tensor shard), then (full tensor):
```
# I enable this block for FSDP1
for n, p in model.named_parameters():
    print(f"{dist.get_rank()} {n}, {(p)}")
with FSDP.summon_full_params(model, writeback=False, rank0_only=True, offload_to_cpu=True):
    if dist.get_rank() == 0:
        for n, p in model.named_parameters():
            print(f"{n} {torch.std_mean(p.to_local())} {p}")  # std_mean doesn't work without calling to_local

# I enable this block for FSDP2
for n, p in model.named_parameters():
    print(f"{dist.get_rank()} {n}, {(p)}")
for n, p in model.named_parameters():
    ab = p.full_tensor()
    if dist.get_rank() == 0:
        print(f"{n} {torch.std_mean(ab)} {ab}")
```
Results:
[2x2fsdp.txt](https://github.com/pytorch/pytorch/files/15446462/2x2fsdp.txt)
[2x2fsdp2.txt](https://github.com/pytorch/pytorch/files/15446463/2x2fsdp2.txt)

One note: even though I used summon_full_params() with FSDP1, it still doesn't contain the full tensor, only half of it. Probably due to DTensor TP.

The same floating point numbers are in both FSDP1 and FSDP2, so I assume they are just rearranged incorrectly. `w2` might be arranged oddly, but I can't tell.

My load function:
```
@torch.no_grad
def load_fsdp(model, opt, path):
    dist.barrier()

    if opt is not None:
        state_dict = {"model": ModelWrapper(model), "optimizer": OptimizerWrapper(model, opt)}
    else:
        state_dict = {"model": ModelWrapper(model)}

    # if you see an error here, check that args.load_optimizer matches the file you're loading from
    dcp.load(
        state_dict,
        checkpoint_id=path,
    )
    dist.barrier()
```

---

### 43. @awgu · 2024-05-26 15:10:04 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2132254189)

@ad8e The data layout is wrong for FSDP2 right now for `(Shard(0), Shard(0))` placement, and maybe that is related to your issue since you are loading in a model that originated with different sharding.

If you were to use a `DTensor` with `(Shard(0), Shard(0))` over a `(DP, TP)` mesh normally, then `DTensor` would shard dims from left to right, meaning that for DP=2 and TP=2, `DTensor` would first shard on dim-0 for DP and then shard on dim-0 for TP.

However, when using FSDP2 with `DTensor` TP, FSDP2 manually constructs the `DTensor`s today, where we first apply TP and then FSDP. In this case, we first shard on dim-0 for TP and then shard on dim-0 for DP, which is different from above. We do this (DP shards after TP has already sharded) so that after FSDP's all-gather, we have a contiguous TP shard (i.e. FSDP just undoes the DP sharding to get a normal TP-sharded tensor).

The solution (cc: @wanchaol) is to introduce a strided sharding placement to capture this difference. @XilunWu is working on it in https://github.com/pytorch/pytorch/pull/126697.

---

### 44. @ad8e · 2024-05-26 17:36:14 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2132295223)

> you are loading in a model that originated with different sharding

Correct: I trained without any sharding, then loaded with sharding turned on.

---

### 45. @ad8e · 2024-06-18 20:54:40 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2176955242)

What shapes will the parameters have when seen by the optimizer? I have an optimizer which would like to see the attention matrix as per-head QKV, in order to do per-head normalization. Is there a way for me to retrieve these heads, or will they be arbitrarily-shaped flat parameters?

---

### 46. @awgu · 2024-06-18 21:01:24 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2176965536)

@ad8e Since the sharded parameters are `DTensor`s, their `.shape` attribute will be the global shape (without sharding), but their `._local_tensor` / `.to_local()` `torch.Tensor` will have the sharded shape, which is just the global shape sharded on dim-0 (with padding if needed to make dim-0 divisible by the FSDP world size).

(no flat parameter)

---

### 47. @awgu · 2024-06-18 21:08:10 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2176976665)

(Concretely, for sharding on dim-0, we just follow `torch.chunk(tensor, fsdp_world_size, dim=0)[fsdp_rank]`. If there are fewer than `fsdp_world_size` chunks returned, the latter ranks just get an empty tensor.)

---

### 48. @ad8e · 2024-06-18 21:31:23 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2177043693)

That works. Since all the local shards are the same size except for the empty shards, I can do index arithmetic to reconstruct where each local shard belongs in its tensor, then do distributed communication to recover the power of a full optimizer. Good design.

---

### 49. @newsweet · 2024-07-22 02:55:00 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2241947167)

May I ask when the init_policy parameter will be supported in the full_shard API?

---

### 50. @awgu · 2024-07-22 02:57:06 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2241949002)

Upon more thought, I do not think we should support `init_policy` directly. Materializing from meta-device _before_ sharding and broadcasting module states _before_ sharding could be pre-pended to `fully_shard` in a pre-processing step. 

---

### 51. @newsweet · 2024-07-22 03:30:47 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2241974370)

> Upon more thought, I do not think we should support `init_policy` directly. Materializing from meta-device _before_ sharding and broadcasting module states _before_ sharding could be pre-pended to `fully_shard` in a pre-processing step.

Will fully_shard now broadcasting module states before sharding？Where is broadcasting implemented?

---

### 52. @awgu · 2024-07-22 04:06:38 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2242001175)

No, `fully_shard` will not broadcast. I am saying that you could imagine inserting your own logic to do the broadcasting before calling `fully_shard`.

---

### 53. @newsweet · 2024-07-22 05:14:32 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2242105706)

> * sync_module_states

Therefore, broadcasting is performed by setting sync_module_states to True in fsdp1.  And In fsdp2, I need to do broacast ing by myself before calling fully_shard. Is my understanding correct?

---

### 54. @awgu · 2024-07-22 11:32:15 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2242736078)

@newsweet Yes.

---

### 55. @InhabitancyCocoon · 2024-08-02 08:17:24 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2264832437)

> Communication-free sharded state dicts: matching the training and state dict representation simplifies and speeds up checkpointing

Hi, would you explain more details into this feature ?  I can't find related source code in the nightly version.
It will be great if you can provide some basic code snippets

---

### 56. @awgu · 2024-08-02 16:23:20 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2265743142)

@InhabitancyCocoon I think there is nothing in the source code because it happens implicitly :)

The parameters are registered on the module as sharded `DTensor`s. When you call `module.state_dict()`, the returned `state_dict` will have these sharded `DTensor`s as values. FSDP1's sharded state dict is exactly defined as mapping parameter name to sharded `DTensor`, but for FSDP2, this is already the representation, meaning that there is nothing to do.

---

### 57. @ad8e · 2024-08-03 03:30:39 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2266352419)

> I tried changing `model.forward(x)` to `model(x)`, which fixed it. FSDP1 permitted this but FSDP2 did not.

This is still true in 2.4.0; using `model.forward(inputs)` is disallowed but `model(inputs)` is ok. Changing `model(inp)` to `model.forward(inp)` in [this testcase](https://x.com/marksaroufim/status/1810695541963251924) demonstrates the issue (with `torchrun --standalone --nproc_per_node=1 test_fsdp_basic.py`). If this is the expected behavior, documenting the restriction would help new users.

lm-evaluation-harness calls the forward function instead of the model, which is where I encountered this behavior again.

---

### 58. @awgu · 2024-08-03 03:33:13 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2266353071)

Good point. We should document it. This is the downside of using module hooks -- hooks only run if you go through `_call_impl` via `module(inputs)` instead of `module.forward(inputs)`.

---

### 59. @YangFei1990 · 2024-08-13 18:16:09 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2286847538)

Hi @awgu thanks for all the updates here! A few questions
- How does FSDP2 work with 3rd party libraries? Namely TP/FP8 from Nvidia's transformer engine
- Is there any timeline for FSDP2 GA?

---

### 60. @awgu · 2024-08-13 18:37:49 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2286883232)

@YangFei1990 We have not done much explicit testing with current TransformerEngine, but I suspect it should work (just without fp8 all-gather and bf16 all-gather instead).

I think FSDP2 is already in the 2.4 release as prototype. We will work on promoting it to beta etc. through the next few releases, but the code is mainly there. The PRs we open these days are mainly just minor fixes or changes for new features like more parallelism composability. 

---

### 61. @YangFei1990 · 2024-08-13 18:43:16 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2286893111)

> @YangFei1990 We have not done much explicit testing with current TransformerEngine, but I suspect it should work (just without fp8 all-gather and bf16 all-gather instead).
> 
> I think FSDP2 is already in the 2.4 release as prototype. We will work on promoting it to beta etc. through the next few releases, but the code is mainly there. The PRs we open these days are mainly just minor fixes or changes for new features like more parallelism composability.

Thanks for the info. Could you expand for the new features like more parallelism composability? What are planned? Wondering if there is anything for pipeline parallelism integration? 

---

### 62. @awgu · 2024-08-13 19:26:35 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2286976933)

I think @fegin  is helping add some HSDP + TP support right now. There might be some other things in motion, but I would need to check.

For PP, I think we want to make our OSS PP + FSDP performant. We just need to invest some time on that. Hopefully, we can do it soon, maybe in Q4 of this year or soon after :/

---

### 63. @ad8e · 2024-08-20 05:15:18 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2297982738)

I would like to be able to manipulate the weights before the all-gather is performed.

My usecase is: I want to multiply the weights of a Linear by a constant. My code looks like: `output = F.linear(input, weight * constant_with_grad)`. This constant is calculated as a formula of the other weights in the network, as an efficient implementation of something derived from [EDM2](https://arxiv.org/abs/2312.02696). The important thing is that gradients can backprop through the constant.

With FSDP2 sharding: I would like to multiply `weight` by `constant_with_grad` before the all-gather, so that each GPU does the multiplication in a sharded fashion, rather than all GPUs doing the full multiplication. Since the constant depends only on the weights of the network, not the input, I can provide the constant at the beginning of the model forward.

---

### 64. @awgu · 2024-08-20 12:04:39 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2298692762)

@ad8e Thanks for sharing your use case!

Disclaimer: The current support for something like this might end up with slower performance than the default because tracing through FSDP code is still a work-in-progress.

We currently support an arbitrary pre-all-gather transformation, but there are two notable limitations:
1. How do you specify it? You must define a method `fsdp_pre_all_gather` on the sharded parameter, specifically the local tensor wrapped by `DTensor`. The PyTorch Core endorsed way to do this is to use a tensor subclass since then the subclass can propagate its type through the few ops FSDP2 uses for sharding (like `chunk`, `new_zeros`). However, subclasses can introduce extra overheads in other places, e.g. grad clipping and optimizer.
2. If you define the pre-all-gather transformation, then it overrides the mixed precision policy, and you would need to cast e.g. from fp32 to bf16/fp16 yourself.
https://github.com/pytorch/pytorch/blob/2bd02e0c82c6d76157244655256062bade5070ae/torch/distributed/_composable/fsdp/_fsdp_param.py#L624-L639
Most recently, we added a fast path for the mixed precision cast (https://github.com/pytorch/pytorch/pull/133369) to reduce overhead (for some recsys models with large number of `nn.Parameter`s). When you define a pre-all-gather transformation for a tensor, the tensor falls back to the default behavior of calling the transformation per tensor without horizontal fusion.

If you really wanted to try this out, I think you could monkey patch the `fsdp_pre_all_gather` (and accompanying `fsdp_post_all_gather`) onto the sharded local tensors. [Here](https://github.com/pytorch/ao/blob/ac8ce4ceb548c264a2f508f7b6a1f413d8d4454c/torchao/float8/fsdp_utils.py#L203-L251) is a code pointer for these definitions for fp8 all-gather. Looking at this now, I can already see some challenges for supporting your use case. The signatures for the `fsdp_pre_all_gather`/`fsdp_post_all_gather` were mainly written to support fp8 and NF4 specifically.

```
def fsdp_pre_all_gather(self, mesh: DeviceMesh):
    constant_with_grad = ...  # TODO: how to get this?
    param_dtype = ...  # TODO: need this but only passed to post-all-gather :/
    scaled_tensor = self.to(param_dtype) * constant_with_grad
    metadata = None
    return (scaled_tensor,) metadata

def fsdp_post_all_gather(
    self,
    all_gather_outputs: Tuple[torch.Tensor, ...],
    metadata: Any,
    param_dtype: torch.dtype,
    *,
    out: Optional[torch.Tensor] = None,
):
    all_gather_output = all_gather_outputs[0]  # all-gathered scaled tensor
    tensors_to_free = (all_gather_output,)
    return all_gather_output, tensors_to_free
```

I am thinking maybe we should change the signature of the `fsdp_pre_all_gather` to:
```
def fsdp_pre_all_gather(
    self,
    mesh: DeviceMesh,
    module: nn.Module,  # owning module (e.g. `lin` if this is `lin.weight`)
    mp_policy: MixedPrecisionPolicy,  # policy of the owning FSDP module
):
```
This probably helps a lot with flexibility since then people can store arbitrary state on the `module` and use it in the pre-all-gather transformation. Having the `mp_policy` upfront also helps to respect it if needed. The main pain I can see is how to deal with the fact that this change is not backward compatible, so we will need version guards.

@ad8e your feedback here would be helpful too. One reason we made this transform specified at the tensor level is because then different parameters all-gathered together can have different transforms -- e.g. if there are >1 dtype in the group, then we view as uint8 before all-gather and view back after. 

cc: @weifengpy as well for the transform signature discussion



---

### 65. @ad8e · 2024-08-22 01:40:00 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2303464738)

> subclasses can introduce extra overheads in other places, e.g. grad clipping and optimizer.

Wow, I didn't know this.

> we added a fast path for the mixed precision cast

I probably won't implement the sharded multiplication then. If I have to give up horizontal fusion on the cast, it's likely not worth it. On 2.4, the casts without fusion look like ![Screenshot 2024-08-21 at 6 33 15 PM](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig08.png) on the GPU. If MixedPrecisionPolicy is added to the per-tensor function signature, then my understanding is that the user will also not be able to achieve horizontal fusion, so it's probably not the right place for it.

---

### 66. @awgu · 2024-08-22 01:45:27 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2303495363)

> If MixedPrecisionPolicy is added to the per-tensor function signature, then my understanding is that the user will also not be able to achieve horizontal fusion, so it's probably not the right place for it.

I think included it there would be more so that the user can try to respect if if the user wants to (since now the `param_dtype` and `reduce_dtype` are available to the user), but I agree it is probably not worth forgoing the horizontal fusion in your case.

For the workloads I have seen so far, the horizontal fusion is not so much important for the GPU perf as it is for reducing CPU overhead. The GPU kernels are usually overlapped (which may be bad in some cases), but this means generally they are not a perf bottleneck. The GPU overhead of issuing per-parameter `aten::to` is what can be slow/problematic when there are a lot of `nn.Parameter`s.

---

### 67. @ad8e · 2024-08-22 01:54:28 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2303525491)

> the horizontal fusion is not so much important for the GPU perf as it is for reducing CPU overhead

Yes, that's the case in our image model as well. Here's the casts:
![Screenshot 2024-08-21 at 6 51 52 PM](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig09.png)

---

### 68. @DevinXYang · 2024-09-16 21:37:12 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2354071772)

Hi, thanks for your great work!
I wonder if I can load model param before applying fully_shard, does it work? or I must load it after I warp fully_shard.
What I hope is I can load model param on CPU and `fully_shard` will automatically send them to right place, I've seen you example on torchtune, just feels a little complicated for loading param.

---

### 69. @awgu · 2024-09-16 22:03:59 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2354108188)

I think you can load the model before applying `fully_shard`. You would want to load an unsharded state dict (i.e. no sharding on the parameters). FSDP2 should move the parameters to CUDA for you in its constructor.

---

### 70. @kchen92 · 2024-10-28 21:39:21 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2442683313)

Hi, thanks for the great work. I have a use case where I'd like to delete the model and free the allocated memory. From what I understand, typically this should work:
```
del model
gc.collect()
torch.cuda.empty_cache()
```

However, in the case of an FSDP model, it seems the GPU memory isn't freed. In that case, how should I free the memory?

Alternatively, would such an approach work in FSDP1?

---

### 71. @awgu · 2024-10-29 14:20:41 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2444413187)

@kchen92 Could you share a repro? The memory snapshot tool would make it easier to debug this. 

---

### 72. @kchen92 · 2024-11-04 18:24:24 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2455413892)

Just to follow up on this, clearing [this var](https://github.com/pytorch/pytorch/blob/85c3c4132dcd11ad7c8be3d2203a69b4c231f538/torch/distributed/_composable_state.py#L10) seemed to fix the issue.

---

### 73. @awgu · 2024-11-04 18:28:21 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2455421337)

@kchen92 oh nice catch! We should fix this and use weakref in that.

Edit: https://github.com/pytorch/pytorch/pull/139650

---

### 74. @zigzagcai · 2024-11-18 10:45:46 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2482659482)

Thanks for such a detailed blog that can help everybody learn the details of FSDP2!

---

### 75. @g-ziyan · 2024-12-10 10:07:18 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2531087724)

Hi, when I initialized the FSDP2 module on a GPU instead of the meta-device, I noticed that it consumes more memory. It appears that FSDP2 does not deallocate the original parameters. Is there a specific reason for this behavior? If this is the expected user response, is there an elegant way to address this issue?
![image](../../imgs/Per-Parameter-Sharding_FSDP_imgs/fig10.png)

---

### 76. @awgu · 2024-12-10 14:30:50 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2531798313)

@g-ziyan do you have a repro? Perhaps, we have a reference cycle 🤔 

Can you try to call `gc.collect()` right after the initialization?

---

### 77. @jeromeku · 2025-02-08 17:50:25 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2645872072)

@awgu 

How is all-gathering of params of differing datatypes within a module implemented?

E.g., if I have a layer with quantized tensor subclass parameter that stores its data is `int` and another `float` parameter within the same layer, how does FSDP2 coalesce collective calls? 

---

### 78. @awgu · 2025-02-08 18:13:20 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-2645887705)

If we have `FSDPParam`s with different all-gather input dtypes (which requires the `fsdp_pre_all_gather`/`fsdp_post_all_gather` tensor-level extension point to specify today), then we will save the dtype, view each tensor as `uint8`, and run all-gather in `uint8`:
https://github.com/pytorch/pytorch/blob/eee5622b98d547199391803170fa19cea6525448/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L144-L155
https://github.com/pytorch/pytorch/blob/eee5622b98d547199391803170fa19cea6525448/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py#L288-L296

---

### 79. @sourabh2k15 · 2025-07-09 05:35:19 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-3051184258)

@awgu  thanks for the amazing work and writeup! Is it possible to have a specific submodule have Replicate sharding strategy instead of Shard(0) or Shard(1) ? 

---

### 80. @weifengpy · 2025-07-09 06:30:39 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-3051309587)

> [@awgu](https://github.com/awgu) thanks for the amazing work and writeup! Is it possible to have a specific submodule have Replicate sharding strategy instead of Shard(0) or Shard(1) ?

for that specific module, are you open to try fully_shard(mesh=(Replicate, Shard)) with shard world size of 1, and replicate world size of N? it's equivalent to replicate 

@mori360 and others are working on Replicate API  https://github.com/pytorch/pytorch/issues/152710

---

### 81. @HOOLoLo · 2025-07-24 02:05:20 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-3111710408)

@awgu 
Hi, sorry for bother u, I wanna know if fsdp2 supports cut part of model , and the left part use data parallel ? 
The scenario is as follows: If the model uses FSDP entirely, there will still be remaining memory on card. Therefore, it is desired to use DP partially to trade space for time.
I tried use hsdp for the left part which's device mesh's shard dim is 1 to implement this, but there is still extra copy in/out which will affect performance.

---

### 82. @weifengpy · 2025-07-24 02:10:44 UTC

[原评论链接](https://github.com/pytorch/pytorch/issues/114299#issuecomment-3111719460)

> The scenario is as follows: If the model uses FSDP entirely, there will still be remaining memory on card. Therefore, it is desired to use DP partially to trade space for time.

try DDP with ignored parameters? We can let DDP ignore fsdp wrapped parameters


> I tried use hsdp for the left part which's device mesh's shard dim is 1 to implement this, but there is still extra copy in/out which will affect performance.

that's accurate observation! we are hardening our composable replicate api for such purpose. At this moment,  DDP with ignored parameters are the right way 
