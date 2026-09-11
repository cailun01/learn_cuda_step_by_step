> 对照：[pp_activation_remote_balance.md](./pp_activation_remote_balance.md)、[bpipe.md](./bpipe.md)
>
> 挂载：Megatron-LM `schedules.py` 两条 1F1B；复用 `saved_tensors_hooks`，不新开 autograd。
>
> 代码：`/home/cailun/codes/deep_learning/mlsys/megatron_codes/Megatron-LM`

# Activation Manager 实现方案

目标是做成 K3 那种 **「激活存在哪、以什么格式存在」和模型计算脱钩** 的一层，PP 远端均衡只是其中一个 backend 的放置规则。不从零写训练循环，也不先上 Mooncake。

---

## 目标和非目标

**做：**

- 每个 `save_for_backward` 的 tensor 变成 `Handle`；pack / unpack 走统一入口。
- Policy 可叠：keep、quantize、cpu-offload、remote-pp。重算是「不 pack」，挂在 function 上，不和搬走抢同一个 tensor。
- 标注不进层实现：上下文或 module 注册表，模型代码不写 `offload()`。
- GPU 分配只走主计算 stream，单一 pool。传输可以在旁路 stream。
- Prefetch 按层（或按 offload group），和 F/B 重叠。
- 先普通 1F1B 正确，再 VPP，再和 `combined_1f1b` / CUDA Graph 共存。

**不做（v1）：**

- 不 evict `input_tensors` / `output_tensors`。那是 PP 边界，`deallocate_pipeline_outputs` 已经在扔 `.data`。
- 不改 pair-adjacent 拓扑。v1 用现有 `pp_group` 对 \(s\leftrightarrow p-s-1\) 建 pair group，跨机也先跑通。
- 不上 Mooncake。`dist.isend` / `irecv` 或 NVSHMEM 即可。
- 不在 v1 开 CUDA Graph、`combined_1f1b`、层粒度 `cpu_offloading`。和现成 `fine_grained_activation_offloading` **互斥**，避免两套 hooks 抢同一个 save。

---

## 分层

```text
标注 / 默认表          PolicyResolver
        │
        ▼
pack / unpack          ActivationManager   ← saved_tensors_hooks
        │
        ├─ 变换         Quantize / Dequantize
        ├─ 放置         Placement (本卡 / CPU / pair rank)
        └─ 搬运         Backend.store / prefetch / load / release
        │
GPU pool（主 stream）   ComputePool
PP 时刻表               ScheduleDriver（插在 1F1B 循环）
```

四件事分开，不要合成一个 `offload()`：

| 层 | 只回答 | 不回答 |
|---|---|---|
| Resolver | 这个 tensor 用哪条 policy 链 | 什么时候传 |
| Manager | pack 出 handle、unpack 还原 | 对端是谁 |
| Placement | 这个 handle 放哪、何时该走 | 怎么拷 |
| Backend | 字节怎么搬 | 量化格式、μ_opt |

PP 均衡是 Placement，不是新的 manager。

---

## 核心对象

```text
Policy = 有序变换列表，例如 [QuantizeFP8, PlaceRemote]
Handle = {id, shape, dtype, policy, location, event, nbytes}
```

`location` 取值：`gpu_pool` / `cpu` / `remote(rank, slot)`。autograd 只持有 Handle。PlaceRemote 的 tensor **先留在 GPU**，等 Driver 按 \(\mu_{\mathrm{opt}}\) evict 再 `store`；PlaceCPU 可在 pack 时立刻搬走。

Resolver / 默认表见下一节接口。`Recompute` 不进 pack，v1 仍用 Megatron 现有 checkpoint。

---

## 接口设计

约定：下面是 **v1 契约**，先普通 1F1B。签名里的 `Tensor` 是 `torch.Tensor`。`Handle` 必须是纯 Python 对象（可被 `saved_tensors_hooks` 存住），**不能**再持有要释放的 GPU storage。

### 1. 类型

```python
# act_manager/types.py

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Sequence, Tuple

class LocationKind(Enum):
    GPU = auto()
    CPU = auto()
    REMOTE = auto()

class Phase(Enum):
    WARMUP = auto()
    STEADY = auto()
    COOLDOWN = auto()

class PlaceKind(Enum):
    KEEP = auto()      # 留本卡
    CPU = auto()
    REMOTE = auto()    # 对端 PP rank；何时走由 Placement + Driver 决定

@dataclass(frozen=True)
class MicrobatchKey:
    mb: int
    chunk: int = 0     # 普通 1F1B 恒为 0；VPP 以后用

@dataclass(frozen=True)
class ViewMeta:
    size: Tuple[int, ...]
    stride: Tuple[int, ...]
    storage_offset: int

@dataclass
class Location:
    kind: LocationKind
    rank: Optional[int] = None   # REMOTE 时是 pair 的 global rank
    slot: Optional[int] = None   # 对端 / CPU slab 下标

@dataclass
class Handle:
    hid: int
    key: MicrobatchKey
    group: str                   # 层 / offload group 名，prefetch 按这个聚
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    storage_offset: int
    dtype: object                # torch.dtype
    nbytes: int
    place: PlaceKind
    quant: Optional[str]         # None | "fp8_block"；P0/P1 必须是 None
    location: Location
    ready_event: object = None   # torch.cuda.Event；未完成的 store/prefetch
    # pack 之后、尚未 store 时，manager 用 hid 在私有表里找 GPU tensor
    # Handle 本身不持有该 tensor
```

`saved_tensors_hooks` 的 `pack` 返回 `Handle`，`unpack` 吃 `Handle`。不要返回 tensor。

### 2. Policy 与 Resolver

```python
# act_manager/policy.py

from contextlib import contextmanager
from typing import Optional, Protocol
from torch import Tensor

@dataclass(frozen=True)
class Policy:
    place: PlaceKind
    quant: Optional[str] = None          # None | "fp8_block"
    min_nbytes: int = 1 << 20            # 小于此值视为 Keep

class PolicyResolver(Protocol):
    def resolve(self, tensor: Tensor) -> Policy:
        """优先级：tensor annotation > act_policy 上下文 > 默认表 > Keep。"""
        ...

def mark_tensor(tensor: Tensor, policy: Policy) -> Tensor:
    """调试 / 个别例外。写 tensor._act_policy，不改计算。"""
    ...

@contextmanager
def act_policy(policy: Policy):
    """包一层或一个 function。模型代码只包上下文，不写 store/load。"""
    ...

def default_resolver(
    *,
    pp_rank: int,
    pp_size: int,
    min_nbytes: int,
    enable_remote: bool,
) -> PolicyResolver:
    """
    默认表（可被 TransformerConfig 覆盖）：
    - numel * element_size < min_nbytes，或 _do_not_offload → Keep
    - enable_remote 且本 rank 是 evictor → PlaceRemote
    - 否则 PlaceCPU 或 Keep（P0 用 PlaceCPU 验 hooks）
    Recompute 不在这里返回，由 checkpoint wrapper 负责。
    """
    ...
```

Resolver **只选 policy，不发起传输**。量化格式是 policy 字段，真正的 quantize/dequantize 是 Manager 里的变换，不是 Backend。

### 3. ComputePool

```python
# act_manager/pool.py

from typing import Protocol
from torch import Tensor

class ComputePool(Protocol):
    def alloc(self, nbytes: int, *, dtype, shape, stride, storage_offset) -> Tensor:
        """只在当前 compute stream 上分配或复用 slab，返回 view。"""
        ...

    def free(self, tensor: Tensor) -> None:
        """归还 slab。必须仍在 compute stream 上调用。"""
        ...

    def reset_iteration(self) -> None:
        ...
```

硬约束：`xfer_stream` 上禁止 `alloc` / `free`。Backend 只能 `copy` 已经 `alloc` 好的 storage。

### 4. Backend

```python
# act_manager/backend.py

from typing import Protocol
from torch import Tensor

class StorageBackend(Protocol):
    kind: LocationKind

    def store(self, src: Tensor, handle: Handle) -> None:
        """
        把 src 的 storage 搬走。异步则只 record handle.ready_event。
        返回后 Manager 可以 pool.free(src)。
        不改 handle.quant / shape。
        """
        ...

    def prefetch(self, handle: Handle, dst: Tensor) -> None:
        """
        把字节拉进 dst（dst 已由 Manager 从 ComputePool.alloc 出来）。
        不阻塞；完成记到 handle.ready_event。
        """
        ...

    def wait(self, handle: Handle) -> None:
        """当前 compute stream wait handle.ready_event。已完成则 no-op。"""
        ...

    def release(self, handle: Handle) -> None:
        """对端 / CPU slot 归还。GPU Keep 无 slot 则 no-op。"""
        ...
```

三个实现，对 Driver / Manager 同一套方法：

| 类 | `store` | `prefetch` |
|---|---|---|
| `GpuBackend` | no-op，`location=GPU` | no-op |
| `CpuBackend` | D2H 到 pinned | H2D 到 `dst` |
| `RemotePpBackend` | `isend` 到 `handle.location.rank` | `irecv` 到 `dst` |

`RemotePpBackend` 构造：

```python
class RemotePpBackend:
    def __init__(
        self,
        *,
        pair_group,              # dist.ProcessGroup，只有 evictor↔acceptor
        xfer_stream,             # 独立于 P2PCommunicator
        max_slots: int,          # 按 μ_opt 估的 acceptor slab 数
        sync: bool = True,       # P0/P1 先 True
    ): ...
```

不提供 `load(handle) -> Tensor`：还原 view 是 Manager 的事（wait + dequant + `ViewMeta`），Backend 只保证字节在 `dst` 里。

### 5. Placement

```python
# act_manager/placement.py

from typing import List, Optional, Protocol, Sequence

class Placement(Protocol):
    def pair_rank(self, pp_rank: int, pp_size: int) -> Optional[int]:
        """s ↔ p-s-1 的 group-local rank。最内一对或 p<4 返回 None。"""
        ...

    def is_evictor(self, pp_rank: int, pp_size: int) -> bool:
        ...

    def mu_opt(self, pp_size: int, vp_chunks: int = 1) -> int:
        """普通 1F1B: ceil((p+2)/2)；VPP: p*v+1。"""
        ...

    def decide_after_forward(
        self,
        *,
        key: MicrobatchKey,
        phase: Phase,
        resident_keys: Sequence[MicrobatchKey],
        mu_opt: int,
    ) -> List[MicrobatchKey]:
        """
        本步 F 结束后，哪些 mb 该 evict。
        warmup：μ 将超则扔刚存的（或 Belady）。
        steady：按 μ_opt；cooldown：空列表。
        """
        ...

    def decide_before_backward(
        self,
        *,
        key: MicrobatchKey,
        phase: Phase,
        next_op_is_forward: bool,
        evicted_keys: Sequence[MicrobatchKey],
        resident_keys: Sequence[MicrobatchKey],
        mu_opt: int,
    ) -> tuple[List[MicrobatchKey], List[MicrobatchKey]]:
        """
        返回 (prefetch, evict)。
        key 已被扔 → prefetch 它。
        next_op_is_forward 且 prefetch 会超 μ_opt → 再 evict 更晚才用的 mb。
        cooldown：只 prefetch，evict 为空。
        """
        ...
```

Placement **不调 Backend**，只出 mb 列表。Belady 用的「何时再用」由 Driver 按 1F1B 时间线传入（Driver 知道下一个 B 的 mb）。v1 实现类：`BpipePlacement`。

### 6. Manager

```python
# act_manager/manager.py

from typing import Dict, Optional
from torch import Tensor

class ActivationManager:
    def __init__(
        self,
        *,
        resolver: PolicyResolver,
        pool: ComputePool,
        backends: Dict[LocationKind, StorageBackend],
        placement: Placement,
        pp_rank: int,
        pp_size: int,
    ): ...

    # --- 生命周期 ---
    def begin_iteration(self) -> None: ...
    def end_iteration(self) -> None:
        """release 所有还在远端 / CPU 的 handle；pool.reset_iteration。"""
        ...

    def begin_microbatch(self, key: MicrobatchKey) -> None: ...
    def end_microbatch(self, key: MicrobatchKey) -> None: ...

    def begin_group(self, name: str) -> None:
        """层 / offload group。后续 pack 打上 handle.group=name。"""
        ...

    def end_group(self, name: str) -> None: ...

    # --- hooks：只在 forward_step 的 context 里启用 ---
    def __enter__(self) -> "ActivationManager":
        """saved_tensors_hooks(self.pack, self.unpack).__enter__()"""
        ...

    def __exit__(self, *exc) -> None: ...

    def pack(self, tensor: Tensor) -> Handle:
        """
        resolve →（可选）quantize 到 pool 新缓冲
        → 登记到 (key, group) → location=GPU
        → 若 policy.place==CPU：立刻 backends[CPU].store，free 原 tensor
        → 若 REMOTE / KEEP：原 tensor 留在 manager 的 gpu_live[hid]
        PlaceRemote 不在 pack 里 store。
        """
        ...

    def unpack(self, handle: Handle) -> Tensor:
        """
        若 location!=GPU：pool.alloc → backend.prefetch（若还没 prefetch）
        → backend.wait → dequant → 返回 compute stream 上的 tensor
        若仍在 gpu_live：直接还。
        """
        ...

    # --- 给 Driver，按 mb / group 批量 ---
    def evict(self, keys: Sequence[MicrobatchKey]) -> None:
        """这些 mb 下所有 REMOTE handle：store + free gpu_live。"""
        ...

    def prefetch(self, keys: Sequence[MicrobatchKey], groups: Optional[Sequence[str]] = None) -> None:
        """
        为 unpack 准备 dst（pool.alloc）并 backend.prefetch。
        groups=None 表示该 mb 全部 group；backward 前可先拉下一层。
        """
        ...

    def release(self, keys: Sequence[MicrobatchKey]) -> None:
        """该 mb backward 结束后调用，对端 / CPU slot 归还。"""
        ...

    def resident_keys(self) -> Sequence[MicrobatchKey]:
        """本卡 gpu_live 还盖着的 mb（μ 的计数单位）。"""
        ...

    def evicted_keys(self) -> Sequence[MicrobatchKey]: ...
```

`gpu_live` 是 Manager 私有表：`hid -> Tensor`。Handle 进 autograd 之后，这是本卡唯一持有 GPU storage 的地方。`evict` 把它 `store` 掉再 `free`。

量化：`pack` 里若 `policy.quant` 非空，先写成量化缓冲再登记；`unpack` 里反量化。P0/P1 `quant is None`，这两步跳过。

### 7. Driver（`schedules.py` 只认这个）

```python
# act_manager/driver.py

class ScheduleDriver:
    def __init__(self, manager: ActivationManager, placement: Placement): ...

    def on_forward_begin(self, key: MicrobatchKey, phase: Phase) -> None:
        self.manager.begin_microbatch(key)

    def on_forward_end(self, key: MicrobatchKey, phase: Phase) -> None:
        to_evict = self.placement.decide_after_forward(
            key=key,
            phase=phase,
            resident_keys=self.manager.resident_keys(),
            mu_opt=self.placement.mu_opt(...),
        )
        if to_evict:
            self.manager.evict(to_evict)
        self.manager.end_microbatch(key)

    def on_backward_begin(
        self,
        key: MicrobatchKey,
        phase: Phase,
        *,
        next_op_is_forward: bool,
    ) -> None:
        prefetch, evict = self.placement.decide_before_backward(
            key=key,
            phase=phase,
            next_op_is_forward=next_op_is_forward,
            evicted_keys=self.manager.evicted_keys(),
            resident_keys=self.manager.resident_keys(),
            mu_opt=self.placement.mu_opt(...),
        )
        if evict:
            self.manager.evict(evict)
        if prefetch:
            self.manager.prefetch(prefetch)

    def on_backward_end(self, key: MicrobatchKey, phase: Phase) -> None:
        self.manager.release([key])
```

`schedules.py` **禁止**直接调 `Placement` 或 `Backend`。普通 1F1B 插入点：

```text
warmup loop:
    driver.on_forward_begin(key, WARMUP)
    with manager:          # 仅包 forward_step
        output = forward_step(...)
    driver.on_forward_end(key, WARMUP)

steady loop:
    driver.on_forward_begin(fwd_key, STEADY)
    with manager:
        output = forward_step(...)
    driver.on_forward_end(fwd_key, STEADY)

    driver.on_backward_begin(bwd_key, STEADY, next_op_is_forward=True)
    backward_step(...)     # unpack 发生在这里
    driver.on_backward_end(bwd_key, STEADY)

cooldown loop:
    driver.on_backward_begin(bwd_key, COOLDOWN, next_op_is_forward=False)
    backward_step(...)
    driver.on_backward_end(bwd_key, COOLDOWN)

iteration 结束:
    manager.end_iteration()
```

`next_op_is_forward`：steady 里 B 之前通常紧挨着刚做完的 F（或即将做的 F），对应 Algorithm 1「\(C_{i-1}\) 是 FORWARD 则可能超 \(\mu_{\mathrm{opt}}\)」。warmup 无 backward；cooldown 恒 `False`。

层 prefetch：`transformer_layer` 的 backward 前可再调 `manager.prefetch([key], groups=[prev_layer_name])`。v1 可以不做，P1 先整 mb prefetch。

### 8. 配置与互斥

```python
# 挂在 TransformerConfig 上，v1 字段

enable_act_manager: bool = False
act_manager_place: str = "cpu"      # "cpu" | "remote"
act_manager_sync: bool = True
act_min_offloaded_tensor_size: int = 1 << 20
```

`enable_act_manager=True` 时 assert：

- `fine_grained_activation_offloading is False`
- `cpu_offloading is False`
- `cuda_graph_impl` 不是在捕 graph
- `overlap_moe_expert_parallel_comm` / `combined_1f1b` 先关（P4 再开）

### 9. 谁依赖谁

```text
schedules.py  →  ScheduleDriver
ScheduleDriver  →  ActivationManager + Placement
ActivationManager  →  PolicyResolver + ComputePool + StorageBackend
RemotePpBackend  →  pair_group, xfer_stream, ComputePool（只用已 alloc 的 dst）
BpipePlacement  →  只吃 key / phase / μ，不吃 Tensor
```

不允许：Backend 调 Placement、Resolver 调 Backend、`forward_step` 里手写 `isend`。

### 10. 先实现的空壳（P0）

按这个顺序就能单测，不必等 PP：

1. `Handle` / `Policy` / `ComputePool` 的假实现（`torch.empty` + 记账）
2. `GpuBackend` + `CpuBackend`（sync）
3. `ActivationManager.pack/unpack` + `act_policy`
4. 单卡：`Keep` vs `PlaceCPU` 对一条 `y = x @ w` 的 backward
5. 再接 `ScheduleDriver` + 假 Placement（永远不 evict / 永远 evict 最老 mb）
6. 最后才是 `BpipePlacement` + `RemotePpBackend`

---

## 和 Megatron 怎么接

---

## 和 Megatron 怎么接

**Hooks。** 不要新开 autograd。`torch.autograd.graph.saved_tensors_hooks(pack, unpack)` 已经是 `PipelineOffloadManager` 的做法：

- `pack(tensor) -> Handle`：Resolver → 量化（可选）→ 按 Placement 决定是否立即 `store` → 还 pool。
- `unpack(handle) -> Tensor`：若未 prefetch 完就 `wait(event)` → 反量化 → 给 backward。

挂载面：`forward_step()` 外包一层 manager context，和现在 fine-grained offload 的 enter/exit 同一位置。iteration 结束 `_reset`，和现有 `_reset_activation_offload` 对称。

**不要改的：** `P2PCommunicator` 的 prev/next。pair 通信另开 `pair_group` + 独立 stream，避免和 1F1B 边界 P2P 抢同一条 `batch_isend_irecv`。

**ComputePool。** 预分配若干 GPU slab（按最大激活块对齐）。所有 `empty` / `set_` 在主计算 stream 上做。传输 stream 只 `copy` 已有 storage，禁止在旁路 stream `malloc`。这是 K3「single memory pool, allocate on main compute stream」对应的硬约束，也是现成 CPU offload 碎片的根。

**Backend 接口（三个实现）：**

```text
store(src, handle)      # 发出，记 event；src 可随后释放
prefetch(handle)        # 把字节往 ComputePool 拉，不阻塞
load(handle) -> tensor  # wait + 还原 view
release(handle)         # 对端 / CPU slot 归还
```

- `GpuBackend`：no-op，location 保持 `gpu_pool`。
- `CpuBackend`：现成 pinned pool 可抄 `OffloadTensorPool`。
- `RemotePpBackend`：pair rank 上预留 acceptor slab（一对合计按 \(\mu_{\mathrm{opt}}\) 估）。v1 用 `pp_group` 里 `isend/irecv`；形状静态则不必每次传 shape。

**Placement（BPIPE 那套放这里）：**

- 配对 \(s \leftrightarrow p-s-1\)；\(p<4\) 或最内一对：不 remote。
- 目标：本 rank 常驻 Handle 数 \(\leq \mu_{\mathrm{opt}}\)（普通 1F1B：\(\lceil(p+2)/2\rceil\)；VPP 以后再换 \(pv+1\)）。
- 扔哪个 microbatch：Belady，扔最晚才用到的。时间线由 `ScheduleDriver` 提供，Placement 不扫 schedule。

---

## 何时 evict / prefetch

`ScheduleDriver` 只插普通 1F1B 三个阶段（先 `without_interleaving`）：

```text
warmup  每个 forward 后：
        若本 rank μ 将超过 μ_opt → Placement.evict(刚存下的 mb，或 Belady)
        异步 store，不 wait

steady  backward 前：
        若下一步 B 的 mb 已 remote → prefetch(i-1)，再 load
        若 i-1 本身是 forward、load 会超 μ_opt → 先 evict 更晚的 mb（C_{i-3}）
        forward 后按 μ_opt 再决定要不要 evict

cooldown  只 prefetch + load，不再 evict
```

对应 BPIPE Algorithm 1 / Fig. 4。Driver 读的是「当前 step 是 F 还是 B、mb index」，和 `schedules.py` 循环变量一一对应，不要在 hook 里猜。

Prefetch **按层 group**，不按单个 tensor：进入 layer \(i\) backward 之前，拉 layer \(i-1\)（或 \(i-k\)）整组 Handle。pack 可以很细，网络往返不要一样细。

异步：store/prefetch 在 `xfer_stream`，用 event 和主 stream 握手。v0 可以全程同步，先保证数值对。

---

## 分阶段

**P0 — 对、不错（普通 1F1B）**

- Manager + Gpu/Cpu backend + 上下文标注。
- 关 Graph / combined 1F1B / 现成 fine-grained offload。
- 小模型（GPT 13B 量级或更小）对 loss / 梯度：Keep vs CpuOffload 对齐。
- 同步 store/load。

**P1 — 远端**

- `RemotePpBackend` + 固定配对 + Algorithm 1。
- 先不量化。看峰值显存是否按 \(\mu_{\mathrm{opt}}\) 压平，以及同步传输的迭代时间（论文同步约 +11%）。
- 再改异步（论文异步约 +1.1%）。

**P2 — 量化叠上去**

- pack 时 block-wise FP8，unpack 反量化。和 remote 串成 `QuantizeFP8 + PlaceRemote`。
- 对梯度误差设阈值；先只量化 GEMM 输入，softmax / router 保持高精度。

**P3 — VPP**

- Handle 按 `(mb, chunk)` 分桶，Driver 读 `schedule_table`。
- \(\mu_{\mathrm{opt}}=pv+1\)。同一真实 rank 上不同 chunk 的 evict/load 不要混队列。

**P4 — 共存**

- 和 `overlap_p2p_comm`、`combined_1f1b` 排 stream。
- CUDA Graph：pack 形状必须静态，event 外置（现成 fine-grained 已经在踩这条）。
- 这时再考虑替换 `PipelineOffloadManager`，而不是一开始改它。

---

## 验收

1. **数值：** P0/P1 关量化，同 seed 下 loss 与基线对齐（或仅 bf16 噪声）。
2. **显存：** 前段峰值下降、后段上升，差接近 \(\mu_{\mathrm{opt}}\) 而不是 \(p\) vs \(1\)。对照 BPIPE Fig. 8 的「压平」而不是绝对 GiB。
3. **时间：** 同步明显变慢；异步应接近基线。若异步仍 >5%，先查是否在旁路 stream 分配、是否按 tensor 发了太多 P2P。
4. **互斥：** 打开本 manager 时 assert 现成 fine-grained offload 为关。
5. **不做假加速：** 同一配置几乎不该更快。赚的是「Megatron 会 OOM 的 mb / 少重算能跑」。和 [bpipe.md](./bpipe.md)、[re_evaluating_bpipe.md](./re_evaluating_bpipe.md) 同一套评判；FA + 重算开着时，先看显存再看 MFU。

---

## 坑

- 两套 `saved_tensors_hooks` 不能套。v1 和 fine-grained offload 互斥。
- view / 非连续 tensor：抄现成 offload 的 storage + `(size, stride, offset)`，不要先 `contiguous()` 再传一份额外缓冲。
- MoE 动态 shape：MoonEP 式静态 \(S\times K\) 之前，Remote backend 必须能传 shape，或按 worst-case slab。
- acceptor 显存是设计（一对 \(p+2\)），不是泄漏。小卡上后段会被填满，收益变薄。
- 和 EP A2A、PP P2P 抢 NIC：pair 走 NVLink 时还好；TP 铺满单机走 IB 时，先量化再传，或把 evict+load 摊到 B+F（BPIPE 附录 B）。

---

## 文件落点（Megatron 树内，尚未写）

```text
megatron/core/pipeline_parallel/act_manager/
  types.py            Location, Handle, MicrobatchKey, Phase, Policy
  policy.py           PolicyResolver, act_policy, mark_tensor
  pool.py             ComputePool
  backend.py          StorageBackend；gpu / cpu / remote 三个实现可同文件或拆开
  placement.py        Placement, BpipePlacement
  manager.py          ActivationManager（pack/unpack/evict/prefetch）
  driver.py           ScheduleDriver
```

`schedules.py` 只在 warmup/steady/cooldown 调 `driver.on_forward_end` / `on_backward_begin`，不要把 Algorithm 1 写进 schedule 函数。

---

**一句话：** 先做成「hooks + pool + 可插 backend」，PP 均衡是 Placement；P0 同步 CPU 证明 hooks 对，P1 再 remote。量化、VPP、Graph 往后排。和 [pp_activation_remote_balance.md](./pp_activation_remote_balance.md) 的判断一致：难的不是算出配对，是存储抽象和与现有 overlap 共存。
