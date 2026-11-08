# PDL 实战示例：FlashInfer 与 sgl-kernel

> 本文从 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)、[sgl-kernel](https://github.com/sgl-project/sglang/tree/main/sgl-kernel) 和 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 各选取 PDL 实战案例，说明 host 侧 launch、primary trigger、secondary sync 如何配合。

3个库都支持两种写法：

| 层级 | CUDA C API | PTX 等价 |
|---|---|---|
| 等待 upstream | `cudaGridDependencySynchronize()` | `griddepcontrol.wait` |
| 触发 downstream | `cudaTriggerProgrammaticLaunchCompletion()` | `griddepcontrol.launch_dependents` |
| Host launch | `cudaLaunchAttributeProgrammaticStreamSerialization` | — |

---

## 示例 1：FlashInfer — MoE Routing Split-TopK

### 场景

MoE routing 需要将 expert scores 做 TopK，再生成 permutation index。FlashInfer 在 **E ≥ 160、小 batch** 时走 **Split-TopK path**：把 TopK 和 permutation 拆成两个 kernel，通过 PDL 重叠执行。

源码与注释：

- `flashinfer/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom.cu`（约 L1156–1289）
- Launch 宏：`flashinfer/include/flashinfer/trtllm/fused_moe/RoutingDevKernel.h`（`LAUNCH_PDL_ROUTING`）

### Pipeline 结构

```
同一 stream 上顺序提交：

  [Primary] routingIndicesBlockScoresKernel     TopK，写 mPtrTopKPacked
       │  cudaTriggerProgrammaticLaunchCompletion()
       ▼
  [Secondary] routingIndicesClusterKernel       读 mPtrTopKPacked，做 permutation
       │  cudaGridDependencySynchronize()
       ▼
     依赖 primary 输出的工作
```

Host 侧调用（split path）：

```cpp
launchBlockScoresKernel(mutableData, stream);   // Step 1: primary
mutableData.mPtrScores = nullptr;               // 告知 downstream 走 pre-computed topK 路径
runPostTopKPipeline(mutableData, stream);        // Step 2: secondary（cluster kernel）
```

### 为什么 Split-TopK 适用于 PDL

Split-TopK 不是「随便拆两个 kernel 再加 PDL」，而是 **算法拆分与 PDL 语义天然对齐**。下面分三层说明。

#### 1.  fused 单 kernel 无法用 PDL，拆分是前提

原 fused single-cluster kernel 在同一次 launch 里顺序做 **TopK → cluster barrier → permutation**。PDL 要求 **两个独立 kernel、同一 stream、primary trigger + secondary sync**；单 kernel 内部没有「提前 launch 第二个 kernel」的接口。

源码注释（L1168）写得很直接：

> **No PDL overlap: everything happens in one kernel.**

Split-TopK 把 pipeline 拆成：

| 阶段 | Kernel | 输出 |
|---|---|---|
| TopK | `routingIndicesBlockScoresKernel` | 写 `mPtrTopKPacked` |
| Permutation | `routingIndicesClusterKernel`（`LoadExpertIdxFromGlobal=true`） | 读 `mPtrTopKPacked`，写 permutation index |

Host 在 Step 1 完成后设 `mPtrScores = nullptr`，secondary **跳过 TopK 分支**，只做 permutation——依赖关系收敛到 **单一 buffer `mPtrTopKPacked`**，handoff 边界清晰。

#### 背景补充：TopK、packed scores、Permutation 分别是什么

MoE 一层的路由可以粗分为两步：**先决定每个 token 去哪些 expert**，**再按 expert 把 token 重新排好队**。

**① 输入：每个 token 对每个 expert 有一个 score**

形状 `[num_tokens, num_experts]`，存在 `mPtrScores` 里。例如 3 个 token、256 个 expert，就是 3×256 张「选票表」。

**② TopK：每张表里选出得分最高的 K 个 expert**

若 `topK = 2`，token 0 可能选出 expert `(17, score=0.9)` 和 `(42, score=0.7)`。  
每个 token 各选 K 个，一共 `num_tokens × topK` 条结果。

**③ packed scores = 把 (score, expert_id) 打包写进 `mPtrTopKPacked`**

源码里的结构体：

```cpp
struct PackedScoreIdx {
  DataType score;   // 该 expert 的分数
  int16_t idx;      // expert 编号
};
```

Buffer 形状 `[num_tokens, topK]`。Primary kernel **每个 token 占 1 个 block**，在 Phase 4 写入：

```cpp
// tokenIdx = blockIdx.x；laneIdx = 0..topK-1
params.mPtrTopKPacked[tokenIdx * topK + laneIdx] = {score, expertIdx};
```

**「所有 token 的 packed scores」** = 这 `num_tokens × topK` 条 `(score, expert_id)` **全部**写进 `mPtrTopKPacked` 之后，才允许 trigger。  
PDL 规定：所有 primary block 都执行完 `cudaTriggerProgrammaticLaunchCompletion()` 后，secondary 才能安全读取该 buffer（否则可能读到还没写完的 token 行）。

Concrete 例子（3 tokens，topK=2）：

```
mPtrTopKPacked 写入完成后：

  token 0 → [(0.9, expert 17), (0.7, expert 42)]
  token 1 → [(0.8, expert  3), (0.6, expert 99)]
  token 2 → [(0.5, expert 17), (0.4, expert  3)]
```

**④ Permutation：按 expert 把 token「归类排队」**

Expert 计算要 **同一 expert 的 token 连续存放**（方便 batched GEMM）。Permutation 读 TopK 结果，生成各类 index，例如：

- `expandedIdx → permutedIdx`：第 i 个 (token, k) 对在 expert 批次里排第几
- 统计每个 expert 分到多少 token，再做 prefix scan

Secondary（Cluster kernel）在 `LoadExpertIdxFromGlobal=true` 时 **不再做 TopK**，直接从 `mPtrTopKPacked` 读 expert_id，做 histogram + permutation。

```
TopK 输出（按 token 组织）          Permutation 输出（按 expert 组织）
token 0 → expert 17, 42     →     expert  3 ← token 1, token 2
token 1 → expert  3, 99     →     expert 17 ← token 0, token 2
token 2 → expert 17,  3     →     expert 42 ← token 0
                                  expert 99 ← token 1
```

因此表格里「Primary 在 trigger 前必须完成的工作」= **整张 `mPtrTopKPacked` 表写满**；Secondary 依赖的正是这张表。

#### 2. 满足 PDL 的依赖结构

对照 [PDL 适用条件](./programmatic-dependent-launch.md)：

| PDL 要求 | Split-TopK 如何满足 |
|---|---|
| Secondary **确实依赖** primary 的部分结果 | Cluster kernel 的 `routingPermutation<..., LoadExpertIdxFromGlobal=true>` 必须从 `mPtrTopKPacked` 读 TopK 结果 |
| Primary 在 trigger 前完成「启动 secondary 前必须完成的工作」 | Primary 在 **`mPtrTopKPacked` 整张表写满**（每个 token 的 topK 条 `{score, expert_id}` 都落盘）后，各 block 才 `cudaTriggerProgrammaticLaunchCompletion()`（见上文「背景补充」） |
| Secondary 在 sync 后才读 primary 结果 | Cluster kernel 开头 `cudaGridDependencySynchronize()`，保证 `mPtrTopKPacked` 可见 |
| 同一 stream 顺序 launch | `launchBlockScoresKernel` → `runPostTopKPipeline` 共用同一 `stream` |
| Host 侧 secondary 设置 PDL attribute | `LAUNCH_PDL_ROUTING` 宏对两个 kernel 均设置 `cudaLaunchAttributeProgrammaticStreamSerialization`（由 `mUsePdl` 控制） |

Trigger 与 sync 的时机与数据依赖一致，不是「为了用 PDL 而硬插指令」。

#### 3. 拆分后两个 kernel 都有足够工作量，PDL 才有收益空间

PDL 要有效，primary 和 secondary 各自都需要 **non-trivial 的执行时间**，overlap 才能摊平 launch 开销或隐藏 latency。

**Primary（BlockScores）** 每个 token 一个 block，工作量大且随 E 增长：

- Phase 1：全 block 并行 preprocess（Sigmoid / Softmax 等，E 大时 grid-stride 多轮）
- Phase 2：warp 0 sort-based `reduceTopK`
- Phase 3：postprocess + 写 `mPtrTopKPacked`

只有 warp 0 持有 K 维寄存器数组（~64 regs/thread，2 blocks/SM），相比 fused kernel 每个 warp 都背 K 维数组（~99 regs/thread，1 block/SM）occupancy 更高——**primary 本身就更长、更适合当 PDL 的 upstream**。

**Secondary（Cluster）** 在 sync 之后仍有重活：

- 8-block cluster 的 `__cluster_barrier_arrive/wait`
- `routingPermutation`：跨 token / expert 的 histogram、prefix scan、写 permutation index

Primary 执行 TopK 的这段时间里，secondary 可以被 **提前 launch**（PDL），在 `cudaGridDependencySynchronize()` 处阻塞，从而 **把 secondary 的 launch latency 藏进 primary 的计算**；primary trigger 之后，secondary 立即开始 cluster permutation，而不必等 host 再调度一次「等 primary 完全退出再 launch」。

#### 4. 与「为何要做 Split」相互强化

Split 的直接动机是 fused kernel 的 **寄存器 spill** 和 **idle-warp cluster barrier stall**（L1160–1167）。这两点导致 fused 路径又慢、又无法 PDL。

Split-TopK 同时解决两个问题：

```
fused 单 kernel：  高寄存器压力 + idle warp stall + 无法 PDL overlap
       ↓ split
BlockScores：      低寄存器 TopK specialist（primary，末尾 trigger）
       ↓ PDL
Cluster：          仅 permutation（secondary，开头 sync），launch 可与 primary 重叠
```

因此 PDL 不是 Split 的「附加优化」，而是 **Split 设计目标的一部分**——注释 L1156–1176 标题就是 *the two overlapping via PDL*。

#### 5. 何时启用：Split + PDL 的开销值得

并非所有 shape 都走 Split-TopK。Dispatch 规则（L1181）：

```
useSplit = useSingleCluster && !useSingleBlock && numExperts >= 160
```

- **E ≥ 160**：两个 kernel 的 launch + PDL handoff 开销被 TopK/permutation 收益和 overlap 摊平，B200 上测得 **1.17×–3.62×**
- **E = 128**：overhead 与收益大致抵消（~1.0×–1.11×），默认不走 split
- **numTokens < 17**：已有更优的 block/dynblock 路径，不进 cluster split 分支

即：**只有在 primary/secondary 都足够「重」、且 fused 路径明显吃亏时，才启用 Split-TopK + PDL**——符合「值得用 PDL」的场景条件。

#### 6. 与 ideal PDL 模式的差异（诚实说明）

Split-TopK 的 secondary **在 kernel 最开头就 `cudaGridDependencySynchronize()`**，sync 之前几乎没有独立 preamble（不像 sgl-kernel DSV3 示例里 A loader 可以先跑）。

因此这里的 PDL 收益主要来自：

1. **隐藏 secondary 的 launch latency**（primary 计算 TopK 期间提前 launch cluster kernel）
2. **Split 带来的 occupancy / 寄存器改善**（与 PDL 正交但同源）
3. **避免 serial「primary 完全结束 → driver launch secondary」的硬性串行**

而不是「secondary 大量 preamble 与 primary 后半段深度 overlap」那种最理想形态。即便如此，对 E 大、K 大、小 batch 的 MoE routing，这已经是 FlashInfer 里 **结构最完整、注释最明确的 PDL pipeline**。

### Primary：`routingIndicesBlockScoresKernel`

**职责**：每个 token 一个 block，block 并行 preprocess + warp-0 sort-based TopK，结果写入 `mPtrTopKPacked`。

**PDL 行为**：

1. 可选 `cudaGridDependencySynchronize()`（链式接入更上游 kernel 时）
2. TopK 计算与 global memory 写入
3. **`cudaTriggerProgrammaticLaunchCompletion()`** — 写完 packed scores 后触发 downstream

```cpp
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  if (params.mUsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
  }
#endif
```

注释原文（L983–985 附近）：

> Trigger the secondary kernel AFTER writing all packed scores, so the next kernel sees the completed `mPtrTopKPacked` writes.

### Secondary：`routingIndicesClusterKernel`

**职责**：cluster 级 permutation，从 `mPtrTopKPacked` 读取 TopK 结果（`LoadExpertIdxFromGlobal=true`），不再自己做 TopK。

**PDL 行为**：

1. **`cudaGridDependencySynchronize()`** — 等待 primary 完成且 global memory 可见
2. 读取 `mPtrTopKPacked` 并执行 permutation

```cpp
if (params.mUsePdl) {
  cudaGridDependencySynchronize();
}
// ... 读取 mPtrTopKPacked，routingPermutation<..., LoadExpertIdxFromGlobal=true>
```

### Host 侧 PDL 开关

通过 `Data::mUsePdl` 控制，launch 宏设置 attribute：

```cpp
attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attributes[0].val.programmaticStreamSerializationAllowed = int(data.mUsePdl);
cudaLaunchKernelEx(&config, kernelTyped, params);
```

### 时间线示意

```
Primary (BlockScores):  [preprocess + topK + write packed] → trigger
Secondary (Cluster):                         [launch] → sync → [permutation]
                                              ↑________________↑
                                    launch latency 可被 primary 尾部隐藏
```

---

## 示例 2：sgl-kernel — DeepSeek V3 Router GEMM + Fused A GEMM

### 场景

DeepSeek V3 低延迟推理路径中，**Router GEMM**（hidden × experts）与 **Fused A GEMM**（activation × weight）在同一 stream 上串联。Router 输出 router logits 后，Fused GEMM 需要读 activation；其中 **权重矩阵 A 不依赖 Router 结果**，**activation 矩阵 B 依赖上游**，是典型的「部分依赖」PDL 场景。

源码（源自 TensorRT-LLM `dsv3MinLatencyKernels`）：

- Primary：`sgl-kernel/csrc/gemm/dsv3_router_gemm_bf16_out.cu`（float 版本同理）
- Secondary：`sgl-kernel/csrc/gemm/dsv3_fused_a_gemm.cu`
- Python 入口：`sgl_kernel.dsv3_router_gemm` / `sgl_kernel.dsv3_fused_a_gemm`

### Pipeline 结构

```
同一 stream 上（推理框架侧顺序调用）：

  [Primary] router_gemm_kernel_*_output          mat_a × mat_b → router scores
       │  griddepcontrol.launch_dependents
       ▼
  [Secondary] fused_a_gemm_kernel                权重 A 加载 ∥ Router 尾部
       │  B loader: griddepcontrol.wait（等 Router 写完 activation）
       ▼
     MMA 计算
```

典型调用方式：

```python
# 同一 cuda stream 上顺序调用（框架侧保证 stream 一致）
router_out = sgl_kernel.dsv3_router_gemm(hidden, router_weight, out_dtype=...)
hidden_out = sgl_kernel.dsv3_fused_a_gemm(activation, weight)
```

### Primary：`router_gemm_kernel_bf16_output`

**PDL 三要素**：

1. **Preamble（不依赖 downstream）**：预计算 `k_bases[]` 索引
2. **`griddepcontrol.wait`**：若链上有更上游 kernel，在此等待
3. **GEMM 主循环 + 写 `out`**
4. **`griddepcontrol.launch_dependents`**：允许 Fused GEMM 提前 launch

```cpp
// preamble: 预计算 k 维索引（与 upstream 无关）
#pragma unroll
for (int ki = 0; ki < k_iterations; ki++) {
  k_bases[ki] = ki * k_elems_per_k_iteration + tid * VPT;
}

asm volatile("griddepcontrol.wait;");

// ... GEMM 主循环，写 out[m * kNumExperts + n_idx]

asm volatile("griddepcontrol.launch_dependents;");
```

Host launch：

```cpp
attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attrs[0].val.programmaticStreamSerializationAllowed = getEnvEnablePDL();
cudaLaunchKernelEx(&config, router_gemm_kernel_..., output, mat_a, mat_b);
```

### Secondary：`fused_a_gemm_kernel`

Kernel 内按 warp 分工，**只有 B loader（activation）需要等 upstream**：

| Warp 组 | 工作 | PDL |
|---|---|---|
| warp 0–1 | `GmemLoaderA`：加载权重 | 无 `griddepcontrol.wait`，可立即开始 |
| warp 2–3 | `GmemLoaderB`：加载 activation | `issue_mainloop()` 开头 `griddepcontrol.wait` |
| warp 4 | 初始化 mbarrier | preamble |
| warp 4+ | MMA 计算 | 内部 pipeline |

B loader 中的 sync（L286–288）：

```cpp
__device__ void issue_mainloop() {
  asm volatile("griddepcontrol.wait;");
  // ... cp.async 加载 activation（依赖 Router / upstream 输出）
}
```

Kernel 末尾 trigger downstream：

```cpp
asm volatile("griddepcontrol.launch_dependents;");
```

Host 同样通过 `getEnvEnablePDL()` 控制 attribute。

### PDL 开关

sgl-kernel 通过环境变量启用（SM ≥ 90 时生效）：

```cpp
// sgl-kernel/include/utils.h
// 设置 TRTLLM_ENABLE_PDL=1 启用
enablePDL = getBoolEnv("TRTLLM_ENABLE_PDL");
```

### 为何这是「完整」PDL 示例

符合 CUDA 文档中的理想模式：

- **Secondary 有 substantial preamble**：barrier 初始化、A 侧 swizzle 预计算、A 矩阵 cp.async 均可在 `wait` 之前或并行进行
- **依赖点精确分离**：仅 B loader（activation）在 `griddepcontrol.wait` 之后读 global memory
- **Primary 在结果写完后 trigger**：Router GEMM 写完 `out` 后 `launch_dependents`

时间线：

```
Primary (Router GEMM):   [k_bases] → [wait] → [GEMM + write out] → launch_dependents
Secondary (Fused A):              [launch] → [barrier init + A load/prepare] → [B: wait] → [B load + MMA]
                                   ↑___________________________↑
                                   A 侧工作与 Router 尾部重叠
```

---

## 示例 3：DeepGEMM — JIT 统一 PDL + MQA Logits Pipeline

### 是否使用 PDL

**是。** DeepGEMM 在 JIT launch 层面对 **几乎所有自研 kernel** 统一接入 PDL，而不是像 FlashInfer MoE 那样只在特定 path 上启用。

核心文件：

- `csrc/jit/handle.hpp` — `construct_launch_config()` 设置 launch attribute
- `csrc/jit/kernel_runtime.hpp` — 每次 `KernelRuntime::launch()` 读取 `device_runtime->get_pdl()`
- `deep_gemm/__init__.py` — 暴露 `set_pdl()` / `get_pdl()`

### 与 FlashInfer / sgl-kernel 的差异

| 点 | DeepGEMM |
|---|---|
| **Host 侧** | 全局开关：`deep_gemm.set_pdl(True)`（默认 **False**） |
| **Device 侧 secondary** | 广泛使用 `cudaGridDependencySynchronize()`，注释为 *Wait for primary kernel completion* |
| **Device 侧 primary** | **不显式**调用 `cudaTriggerProgrammaticLaunchCompletion()` / `griddepcontrol.launch_dependents`；依赖 kernel **正常退出时的隐式 trigger** |
| **覆盖范围** | FP8/FP4 GEMM、MQA logits、layout/transform、clean_logits 等 JIT kernel 共用同一套机制 |

DeepGEMM 采用的是「**链式 secondary + 隐式 primary trigger**」模式：只要同一 stream 上连续 launch 多个 kernel，下游 kernel 设 PDL attribute 并在读 global memory 前 `cudaGridDependencySynchronize()` 即可。

Host launch（`handle.hpp`）：

```cpp
if (enable_pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
}
cudaLaunchKernelEx(&config, kernel, ...);
```

Python 开关：

```python
import deep_gemm
deep_gemm.set_pdl(True)   # 默认 False，需显式开启
```

### 完整 Pipeline 示例：MQA Logits → Clean Logits

DeepGEMM 里最清晰的多 kernel PDL 链在 **MQA（Multi-Query Attention）logits** 路径：`csrc/apis/attention.hpp`。

同一 stream 上顺序 launch：

```
[Primary] smxx_fp8_mqa_logits / sm100_fp4_mqa_logits     计算 Q×KV logits，写 logits tensor
       │  （隐式 trigger：kernel 退出）
       ▼
[Secondary] smxx_clean_logits（可选，clean_logits=True）  把无效 KV 区间填 -inf
       │  cudaGridDependencySynchronize()
       ▼
     读/写 logits（依赖 primary 结果）
```

Host 侧（`attention.hpp` L175–189）：

```cpp
smxx_fp8_mqa_logits(..., logits, ...);   // primary

if (clean_logits)
    smxx_clean_logits(logits, cu_seq_len_k_start, cu_seq_len_k_end,
                      1, seq_len, seq_len_kv, stride_logits);  // secondary
```

#### Primary：`sm90_fp8_mqa_logits`（SM90 代表）

在 `cudaGridDependencySynchronize()` **之前** 有大量 **不依赖 downstream 的 preamble**：

- Prefetch TMA descriptor
- 初始化 cluster barrier
- 配置 shared memory pipeline

```cpp
// ... TMA prefetch、barrier init、__syncthreads() ...

// Wait for primary kernel completion（若链上有更上游 kernel）
cudaGridDependencySynchronize();

// ... TMA load Q/KV + WGMMA 写 logits ...
```

对这条 MQA 链而言，primary 本身 sync 处等待的是 **更上游 kernel**（若存在）；对 secondary `clean_logits` 来说，**本 kernel 就是 primary**，靠 **kernel 退出时的隐式 trigger** 放行 downstream。

#### Secondary：`smxx_clean_logits`

典型 **preamble → sync → dependent work** 结构（`smxx_clean_logits.cuh`）：

```cpp
// ① preamble：与 upstream 无关
for (uint32_t i = threadIdx.x; i < BLOCK_KV; i += kNumWarps * 32)
    smem_buffer[i] = neg_inf;          // 预填 -inf 到 shared memory
cute::tma_store_fence();
__syncthreads();
// ... 按 SM/warp 分配 token 任务 ...

// ② sync：等 MQA logits kernel 写完
cudaGridDependencySynchronize();

// ③ dependent work：向 logits 无效区间 bulk copy -inf
cute::SM90_BULK_COPY_S2G::copy(smem_buffer, logits + ..., ...);
```

语义：MQA kernel 只计算每个 token 有效 KV 区间的 logits；`clean_logits` 把 padding / 无效位置填 `-inf`，方便后续 softmax。Secondary **必须等 primary 的 logits 写完后** 才能安全 patch。

时间线：

```
Primary (MQA logits):  [TMA prefetch + barrier init] → [sync?] → [GEMM 写 logits] → 隐式 trigger
Secondary (clean):              [launch] → [smem 填 -inf + 任务划分] → sync → [bulk patch logits]
                                 ↑________________________________↑
                                 preamble 可与 primary 尾部重叠
```

### 其他 DeepGEMM 中的 PDL 用法

| 路径 | 角色 | 说明 |
|---|---|---|
| `impls/sm90_fp8_gemm_1d1d.cuh` 等 GEMM | Secondary | barrier / tensor map 初始化在 sync **之前**；sync 后启动 TMA+WGMMA 主循环 |
| `impls/smxx_layout.cuh` | Secondary | scale factor layout/transform，sync 后读 upstream 写好的 FP32 SF |
| `scheduler/paged_mqa_logits.cuh` | Secondary | `smxx_paged_mqa_logits_metadata` 在 sync 后读 `context_lens` 生成 schedule metadata |
| `impls/sm90_fp8_mqa_logits.cuh` | Primary/链中节点 | 同上 MQA 主 kernel |

Paged MQA 常见调用顺序（用户侧两次 API，同一 stream）：

```python
schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms)
logits = deep_gemm.fp8_paged_mqa_logits(q, kv_cache, ..., schedule_meta, clean_logits=True)
```

`metadata` kernel 与 `paged_mqa_logits` / `clean_logits` 之间也可通过 PDL 链接（metadata 带 sync，主 kernel 带 PDL attribute）。

### DeepGEMM PDL 的特点（小结）

1. **基础设施化**：不是单点优化，而是 JIT 层统一 `enable_pdl` 透传。
2. **偏 secondary 显式化**：大量 `cudaGridDependencySynchronize()`，primary 侧少用手动 trigger。
3. **preamble 友好**：GEMM、clean_logits、MQA 等 kernel 常在 sync 前做 barrier/TMA/smem 初始化，适合 PDL overlap。
4. **默认关闭**：需 `deep_gemm.set_pdl(True)` 才生效；单 kernel 单独调用几乎无收益。

---

## 三例对比

| 维度 | FlashInfer MoE Split-TopK | sgl-kernel DSV3 Router + Fused A | DeepGEMM MQA + Clean Logits |
|---|---|---|---|
| **Primary** | `routingIndicesBlockScoresKernel` | `router_gemm_kernel_*_output` | `smxx_fp8_mqa_logits` 等 |
| **Secondary** | `routingIndicesClusterKernel` | `fused_a_gemm_kernel` | `smxx_clean_logits` |
| **Primary trigger** | 显式 `cudaTriggerProgrammaticLaunchCompletion` | 显式 `griddepcontrol.launch_dependents` | **隐式**（kernel 退出） |
| **Secondary sync** | 显式 `cudaGridDependencySynchronize` | 显式 `griddepcontrol.wait` | 显式 `cudaGridDependencySynchronize` |
| **依赖数据** | `mPtrTopKPacked` | activation 矩阵 B | `logits` tensor |
| **Secondary preamble** | 较少 | 丰富（A loader + barrier） | 中等（smem 填 -inf + 任务划分） |
| **开关** | `Data::mUsePdl` | `TRTLLM_ENABLE_PDL=1` | `deep_gemm.set_pdl(True)` |
| **覆盖方式** | 特定 routing path | 特定 DSV3 kernel | **JIT 全局** |
| **典型收益** | Split 降寄存器 + PDL 重叠 | A/B 非对称依赖重叠 | 隐藏 clean_logits launch latency + preamble overlap |

---

## 其他值得看的 PDL 代码（备查）

### FlashInfer

| 路径 | 说明 |
|---|---|
| `csrc/fmhaReduction.cu` + `trtllm/fmha/fmhaKernels.cuh` | FMHA primary → reduction secondary，`enable_pdl` 统一控制 |
| `include/flashinfer/mamba/kernel_checkpointing_ssu_common.cuh` | `load_pre_pdl_wait_data` / `load_post_pdl_wait_data` 显式拆分依赖前后加载 |
| `include/flashinfer/gemm/tgv_gemm.cuh` | 在指定 `k_tile` 中途 `launch_dependents`，更激进的 overlap |
| `include/flashinfer/norm.cuh` | 链式节点模式：`wait` 在头、`launch_dependents` 在尾（轻量接入） |

### sgl-kernel

| 路径 | 说明 |
|---|---|
| `csrc/elementwise/pos_enc.cuh` | RoPE + KV cache 写入的 PDL pipeline |
| `csrc/gemm/dsv3_router_gemm_float_out.cu` | Router GEMM float 输出版，PDL 结构同 bf16 版 |

### DeepGEMM

| 路径 | 说明 |
|---|---|
| `csrc/jit/handle.hpp` | 所有 JIT kernel 的 PDL launch attribute |
| `impls/sm90_fp8_gemm_1d1d.cuh` | GEMM 在 sync 前初始化 barrier，sync 后读 upstream 矩阵 |
| `impls/smxx_layout.cuh` | SF layout/transform secondary kernel |
| `scheduler/paged_mqa_logits.cuh` | Paged MQA schedule metadata secondary |

---

## 使用注意

1. **同一 stream**：Primary 与 secondary 必须在同一 CUDA stream 顺序提交。
2. **并发不保证**：PDL 只提供 overlap 机会，不能假设一定并发，否则可能死锁。
3. **必须 sync**：Secondary 读 primary 的 global memory 前必须 `wait` / `cudaGridDependencySynchronize`。
4. **单独调用无收益**：只 launch 一个带 PDL 指令的 kernel、没有配对的 upstream/downstream，几乎拿不到 overlap 收益（测试除外）。

---

## 参考

- [CUDA Programming Guide — Programmatic Dependent Launch](./programmatic-dependent-launch.md)
- FlashInfer split-topK 注释：`trtllm_fused_moe_routing_custom.cu` L1156–1176
- sgl-kernel PDL 环境变量：`sgl-kernel/include/utils.h` — `getEnvEnablePDL()`
- DeepGEMM PDL API：`deep_gemm.set_pdl()` / `csrc/jit/device_runtime.hpp`
- DeepGEMM MQA pipeline：`csrc/apis/attention.hpp` — `fp8_fp4_mqa_logits` + `smxx_clean_logits`
