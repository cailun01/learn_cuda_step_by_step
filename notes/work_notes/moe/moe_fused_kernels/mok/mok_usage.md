# Mixture-of-Kittens (MoK) 使用说明

> 源码 README：[mixture-of-kittens/README.md](file:///home/cailun/codes/deep_learning/mlsys/mixture-of-kittens/README.md)  
> 原理概述：[mok_overview.md](./mok_overview.md)  
> 博客：[cursor.com/blog/mixture-of-kittens](https://cursor.com/blog/mixture-of-kittens)

本文说明如何安装 MoK，以及如何用官方推荐的 functional 层跑通 MXFP8 / BF16 前后向。细节以仓库内 `mok/functional.py`、`mok/ops.py` 为准。

## 1. 环境与安装

### 1.1 要求

| 项 | 要求 |
|----|------|
| GPU | NVIDIA Blackwell SM100 或 SM103（如 GB200 / GB300 NVL72） |
| Python | ≥ 3.12 |
| PyTorch | ≥ 2.10，且构建目标为 CUDA 13.0+ |
| CUDA toolkit | ≥ 13.0，major/minor 需与 PyTorch 所带 CUDA 一致 |

示例（PyTorch 2.10 + CUDA 13.0）：

```bash
python -m pip install "torch==2.10.0+cu130" --index-url https://download.pytorch.org/whl/cu130
```

### 1.2 安装

默认编译 SM103：

```bash
pip install . --no-build-isolation
# 或
python setup.py install
```

编译 SM100：

```bash
MOK_ARCH=SM100 pip install . --no-build-isolation
```

校验：

```bash
python -c "import mok; print(mok.__version__)"
```

开发模式：

```bash
pip install -e . --no-build-isolation
make   # 修改 C++/CUDA 后快速重编
```

多卡单测：

```bash
torchrun --standalone --nproc-per-node=<num-gpus> -m pytest -s <test-path>
```

## 2. API 分层：用哪一层

| 层 | 路径 | 职责 |
|----|------|------|
| Ops | `mok/ops.py` | 直接调 CUDA kernel；自行管理 symmetric tensor 与调用顺序 |
| Functional | `mok/functional.py` | 管理 workspace、建通信调度表、编排 forward/backward；生产推荐 |

除非要自己拼通信/计算流水线，否则用 functional 层即可。典型调用顺序：

```text
MoKConfig → get_workspace / create_workspace
         →（MXFP8 时）ops.mxfp8_quantize 预量化 routed 权重
         → build_schedule(topk_experts)
         → forward(...)  → 保存 schedule + forward_context
         → backward(...)
```

## 3. Config：五个性能相关超参

```python
from mok import functional

config = functional.MoKConfig(
    fwd_num_comm_sms=40,              # 默认 40
    bwd_num_comm_sms=28,              # 默认 28
    minibatch_size=4096,              # 默认 4096
    macrobatch_size=131072,           # 默认 131072
    schedule_capacity_multiplier=0.5, # 默认 0.5
)
```

| 字段 | 含义 | README 建议 | 代码约束（`build_schedule` 校验） |
|------|------|-------------|-----------------------------------|
| `fwd_num_comm_sms` | 前向通信 SM 数 | 4–52 | 正偶数；须小于设备 SM 总数（至少留 1 个 compute SM） |
| `bwd_num_comm_sms` | 反向通信 SM 数 | 4–52 | 同上 |
| `minibatch_size` | 计算–通信 overlap 粒度 \(T\) | 2048–16384 | 正整数且能被 256 整除 |
| `macrobatch_size` | token 环形缓冲容量 | 尽量大，占满可用显存；很大时环只绕一圈 | 正整数且为 `minibatch_size` 的倍数 |
| `schedule_capacity_multiplier` | 预估「落到单 rank 的 token 比例」上界 | 默认 0.5；训练前期 imbalance 大时可调高，稳定后降回约 0.5；设为 1 接近最坏情况但增加 padding / 调度开销 | 正有限数；实际 capacity ≈ `num_local_tokens * topk * max(2, ceil(ep_size * multiplier))` |

另有 `all_gather_top_experts_chunk_bytes`（默认 2048），控制 all-gather routing 的分块字节数，须为正且为 16 的倍数，并整除本 rank 的 route buffer 字节数。最优值依赖 workload，上线前应 sweep。

与原理文档的对应关系：

- `fwd/bwd_num_comm_sms` → inter-SM 中的 comms SM 数量  
- `minibatch_size` → 通信–计算握手粒度  
- `macrobatch_size` → ring buffer（macrobatch）容量  
- `schedule_capacity_multiplier` → 通信调度表长度上界（避免按精确 count 回 CPU 分配）

## 4. Workspace：跨卡 symmetric memory

MoK 用 PyTorch symmetric memory 在 EP group 内分配同尺寸跨卡 buffer（dispatch/combine 的源/目的，以及 barrier、all-gather routing 等）。整套缓冲与元数据合称 workspace。

| API | 行为 |
|-----|------|
| `functional.get_workspace(...)` | 按 `(group, device, num_local_tokens, hidden_size, topk, schedule_capacity_factor)` 缓存；推荐每模型一个、跨层复用 |
| `functional.create_workspace(...)` | 每次新建，调用方自管生命周期 |
| `functional.clear_workspace_cache()` | 各 rank 同步后清空缓存 |

创建时要求：EP group 内各 rank 的 `num_local_tokens`、`hidden_size`、`topk` 必须一致（内部 all-gather 校验）。

Symmetric buffer 分配昂贵，应避免每 step / 每层重复创建。

## 5. 通信调度表：`build_schedule`

每个 step（或每次 routing 变化后）调用一次：

```python
schedule = functional.build_schedule(
    workspace,
    config,
    topk_experts,              # int64 [num_local_tokens, topk]，全局 expert id
    num_local_experts=num_local_experts,
)
```

内部大致流程：

1. 将 `topk_experts` 转为 int32，经 symmetric memory all-gather 到各 rank；
2. device 侧构造本 rank 的通信调度表（对应博客中的 pull-dispatch schedule）；
3. 返回 `MoKSchedule`：`peer_rank`、`peer_token_idx`、`num_tokens`、`tokens_per_expert`。

同一份 `schedule` 应传入本 step 的 `forward` 与 `backward`（与 overview 中「一张表复用四个通信算子」一致）。

## 6. MXFP8 权重预量化

激活仍以 BF16 传入 `forward` / `backward`；routed 权重在外部预量化为 MXFP8（shared expert 保持 BF16）。权重 M、N 维须能被 128 整除。

```python
from mok import ops

# return_normal=True, return_transposed=True：前向用 normal，反向部分路径需要 transpose
(
    w_routed_gate_fp8, w_routed_gate_sc,
    w_routed_gate_t_fp8, w_routed_gate_t_sc,
) = ops.mxfp8_quantize(w_routed_gate, True, True)
# 对 w_routed_up、w_routed_down 同样处理
```

`mxfp8_quantize` 返回 `(x_fp8, x_sc, x_fp8_t, x_sc_t)`；未请求的布局为 `None`。预量化放在 MoK 外，便于与 FSDP 等重叠。

## 7. Forward / Backward

### 7.1 张量约定（README 示例）

| 符号 | dtype / shape |
|------|----------------|
| `x` | bf16 `[num_local_tokens, hidden_size]` |
| `topk_experts` | int64 `[num_local_tokens, topk]` |
| `router_weights` | fp32 `[num_local_tokens, topk]` |
| shared gate/up/down | bf16 `[I,H]` / `[I,H]` / `[H,I]` |
| routed gate/up/down | bf16 或 MXFP8；`[num_local_experts, …]` |
| `d_output` | bf16 `[num_local_tokens, hidden_size]` |

### 7.2 精度选择

- Routed 权重传入 BF16 tensor → 走 BF16 megakernel。
- Routed 权重传入 `(fp8, scale)` 元组 → 走 MXFP8 megakernel。
- Backward 的 MXFP8 路径中，gate/up 需要 `(fp8, sc, fp8_t, sc_t)` 四元组；down 在 README 示例中传转置布局 `(fp8_t, sc_t)`。

### 7.3 调用骨架（MXFP8）

```python
import torch.distributed as dist
from mok import functional, ops

config = functional.MoKConfig()  # 按 workload 调参
workspace = functional.get_workspace(
    config,
    dist.group.WORLD,  # 换成你的 EP process group
    device=x.device,
    num_local_tokens=num_local_tokens,
    hidden_size=hidden_size,
    topk=topk,
)

# 预量化 routed 权重（略，见上节）

schedule = functional.build_schedule(
    workspace, config, topk_experts, num_local_experts=num_local_experts,
)

output, forward_context = functional.forward(
    config, workspace, schedule,
    x, router_weights,
    w_shared_gate, w_shared_up, w_shared_down,
    (w_routed_gate_fp8, w_routed_gate_sc),
    (w_routed_up_fp8, w_routed_up_sc),
    (w_routed_down_fp8, w_routed_down_sc),
)

(
    d_x, d_router_weights,
    d_w_routed_gate, d_w_routed_up, d_w_routed_down,
    d_w_shared_gate, d_w_shared_up, d_w_shared_down,
) = functional.backward(
    config, workspace, schedule, forward_context,
    d_output, x, router_weights,
    w_shared_gate, w_shared_up, w_shared_down,
    (w_routed_gate_fp8, w_routed_gate_sc, w_routed_gate_t_fp8, w_routed_gate_t_sc),
    (w_routed_up_fp8, w_routed_up_sc, w_routed_up_t_fp8, w_routed_up_t_sc),
    (w_routed_down_t_fp8, w_routed_down_t_sc),
)
```

`forward` 返回的 `MoKForwardContext` 保存 routed/shared 中间激活（MXFP8 下为 fp8+scale），供 `backward` 使用；勿在 backward 前丢弃。

BF16 时把 routed 权重直接以 bf16 tensor 传入 `forward` / `backward` 即可（无需 `mxfp8_quantize`）。

## 8. 接入训练时的实践建议

1. 先固定模型 shape 与 EP group，创建一次 workspace 并跨层复用。  
2. 对目标 shape sweep：`minibatch_size`、`fwd/bwd_num_comm_sms`、`macrobatch_size`。  
3. 每 step：router → `build_schedule` → `forward`；autograd 或显式 `backward` 时复用同一 `schedule` 与 `forward_context`。  
4. MXFP8：在权重更新后、MoE 计算前调用 `mxfp8_quantize`；shared expert 保持 BF16。  
5. `schedule_capacity_multiplier`：若某 step 真实落到单 rank 的 token 超过 capacity，调度会失败或行为异常——前期可偏大，稳定后降到约 0.5 以减 padding 开销。  
6. 需要自行控制内存生命周期时用 `create_workspace` + 显式销毁/换组；用缓存时注意 `clear_workspace_cache` 前各 rank 先同步。

## 9. Ops 层何时使用

Functional 不够用时再下沉到 `mok/ops.py`，例如：

- 只要 `mxfp8_quantize` / `schedule` / `barrier_all` 等单算子；
- 自己编排 `dispatch_mlp_swiglu_combine_fwd_*` / `*_bwd_*` 与 epilogue；
- 已有一套 symmetric buffer 管理，不想走 `MoKWorkspace`。

此时需自行保证：跨卡 buffer 已 rendezvous、barrier 语义正确、通信调度表与 buffer 布局一致。

## 10. 相关路径

| 内容 | 位置 |
|------|------|
| 安装与示例 | `mixture-of-kittens/README.md` |
| Functional API | `mok/functional.py` |
| Ops / 量化 | `mok/ops.py` |
| 单层 benchmark | `benchmarks/` |
| 原理笔记 | [mok_overview.md](./mok_overview.md) |
