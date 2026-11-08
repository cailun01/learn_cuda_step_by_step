# Programmatic Dependent Launch (PDL)

> 参考：[CUDA Programming Guide — Programmatic Dependent Launch and Synchronization](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

## 是什么

**Programmatic Dependent Launch（PDL，程序化依赖启动）** 是 CUDA 从 **compute capability 9.0**（Hopper 及更新架构）起提供的一种机制：允许**依赖 primary kernel 的 secondary kernel 在 primary 尚未完全结束时就提前启动**，从而有机会与 primary 并行执行。

## 背景：传统做法的问题

在普通 CUDA stream 里，依赖关系通常是串行的：

```
primary_kernel 执行完 → secondary_kernel 才启动
```

如果 `secondary_kernel` 依赖 `primary_kernel` 的输出，这种串行是合理的。但很多 kernel 开头有一段 **preamble（前导工作）**——例如清零 buffer、加载常量——**并不依赖 primary 的结果**。

传统模式下，这些 preamble 必须等到 primary 完全结束才能开始，白白浪费了时间，还要额外承担 secondary 的 launch latency。

## 核心思路

PDL 让 **secondary kernel 可以在 primary 还在跑的时候就被 driver 提前 launch**，前提是 primary 已经"准备好"让 secondary 启动。

典型时间线：

```
primary:     [独立工作] → trigger → [可与 secondary 重叠的工作]
secondary:              [launch] → [独立 preamble] → sync → [依赖 primary 结果的工作]
```

primary 的前半段和 secondary 的 preamble 可以重叠，launch latency 也能被 primary 的执行隐藏。

## 适用条件

使用 PDL 需要同时满足 **硬件、API 用法、依赖关系、场景** 四类条件。其中前两类是「能合法使用」，后两类是「值得使用」。

### 硬件条件

- GPU **compute capability ≥ 9.0**（Hopper 及更新架构，如 H100）
- 低于 SM 9.0 的 GPU **不支持** PDL 的重叠执行能力

### 必须满足的 API / 编程条件

这是「能合法使用 PDL」的硬性要求：

| 角色 | 要求 |
|---|---|
| **Primary kernel** | 在合适时机，**所有 thread block** 调用 `cudaTriggerProgrammaticLaunchCompletion()`；若不调用，则隐式等到所有 block 退出后才 trigger |
| **Secondary kernel** | 必须用 **`cudaLaunchKernelEx`** 启动，并设置 `cudaLaunchAttributeProgrammaticStreamSerialization = 1` |
| **Secondary kernel** | 在读取 primary 写入 global memory 的结果前，**必须**调用 `cudaGridDependencySynchronize()`（或其他等价同步手段） |
| **Launch 顺序** | Primary 和 secondary 必须在 **同一个 CUDA stream** 中 launch，且 secondary 在 host 侧排在 primary 之后提交 |

缺少 secondary 的 launch attribute，或缺少 device 侧 sync，行为都是 **未定义 / 可能读到脏数据**。

### 依赖关系条件

PDL 针对的是 **有依赖、但又不完全串行** 的情况：

- Secondary **确实依赖** primary 的部分结果（否则直接用多 stream 并发 launch 即可，不需要 PDL）
- Primary 在 trigger 之前，已完成 secondary **启动前必须完成** 的工作
- Secondary 在 `cudaGridDependencySynchronize()` 之前，有一段 **不依赖 primary 结果** 的工作（preamble），例如清零 buffer、加载常量、初始化 shared memory 等

如果 secondary 从头到尾都依赖 primary 的输出，PDL **没有收益**，和普通串行 launch 一样。

### 值得使用的场景条件（性能收益）

文档强调 PDL 能带来收益，当且仅当：

> Secondary kernel 能在 sync 之前完成 **大量与 primary 结果无关的工作**。

典型例子：pipeline 中下游 kernel 有较长 preamble，可以和 primary 的后半段重叠（attention、GEMM 等 multi-kernel pipeline）。

### 不能假设的条件

- **不能假设一定会并发执行** — PDL 只是提供 overlap 的 *机会*（opportunistic），硬件/driver 不保证 overlap
- **不能依赖「一定会 overlap」来写控制流** — 否则可能 **死锁**
- **不能省略 sync** — secondary block 可能在 primary 写 global memory 之前就 launch，数据此时 **不可见**

### 不适合用 PDL 的情况

| 情况 | 更合适的做法 |
|---|---|
| Secondary **完全不依赖** primary | 普通多 stream 并发 launch |
| Secondary **全程依赖** primary 输出，几乎没有独立 preamble | 普通串行 launch，PDL 无意义 |
| GPU **低于 SM 9.0** | 无法使用 PDL API |

### 条件归纳

- **能用 PDL：** SM 9.0+ GPU + 同一 stream 的 primary/secondary + trigger + extensible launch attribute + grid dependency sync
- **值得用 PDL：** secondary 有 substantial 的独立 preamble，且 primary 在 trigger 后还有可与之重叠的工作

## 关键 API

### 1. Primary kernel：`cudaTriggerProgrammaticLaunchCompletion()`

Primary 在完成"必须在 secondary 启动前完成"的工作后，**所有 thread block** 调用这个函数，告诉 driver：**可以 launch secondary 了**。

如果 primary 从未调用 trigger，则会在**所有 block 退出后**隐式触发。

### 2. Secondary kernel：`cudaGridDependencySynchronize()`

Secondary 启动后可以先做不依赖 primary 的工作；在需要 primary 结果之前，调用 `cudaGridDependencySynchronize()`，**阻塞直到所有依赖的 primary kernel 完成，且结果已 flush 到 global memory**。

### 3. Host 侧 launch 属性

Secondary 必须用 extensible launch API，并设置：

```cpp
attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute.val.programmaticStreamSerializationAllowed = 1;
```

这告诉 driver：secondary **不必等 primary 完全结束**就可以提前 launch。

## 代码示例

```cpp
__global__ void primary_kernel() {
    // Initial work that should finish before starting secondary kernel

    // Trigger the secondary kernel
    cudaTriggerProgrammaticLaunchCompletion();

    // Work that can coincide with the secondary kernel
}

__global__ void secondary_kernel() {
    // Independent work

    // Will block until all primary kernels the secondary kernel is dependent on
    // have completed and flushed results to global memory
    cudaGridDependencySynchronize();

    // Dependent work
}

cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
configSecondary.attrs = attribute;
configSecondary.numAttrs = 1;

primary_kernel<<<grid_dim, block_dim, 0, stream>>>();
cudaLaunchKernelEx(&configSecondary, secondary_kernel);
```

Driver 会在所有 primary thread block 都 launch 并执行 `cudaTriggerProgrammaticLaunchCompletion` 后，才 launch secondary kernel。

## 重要约束与注意事项

| 点 | 说明 |
|---|---|
| **同一 stream** | Primary 和 secondary 必须在同一个 CUDA stream 中 launch |
| **必须显式同步** | Secondary 在读写 primary 结果前，必须用 `cudaGridDependencySynchronize()` 或其他等价手段 |
| **并发不保证** | PDL 只是**提供并行机会**，不保证一定 overlap；**不能假设一定会并发**，否则可能死锁 |
| **数据可见性** | Secondary block 可能在 primary 写入 global memory 之前就 launch，所以 sync 必不可少 |

## CUDA Graphs 中的用法

PDL 也支持 CUDA Graph，可通过：

- **Stream capture** 自动捕获
- **Edge data**：在上下游 kernel 节点之间设置 `cudaGraphDependencyTypeProgrammatic`，配合 `cudaGraphKernelNodePortLaunchCompletion` 或 `cudaGraphKernelNodePortProgrammatic` 端口

这样 Graph 里的 downstream kernel 中的 `cudaGridDependencySynchronize()` 就能正确感知 upstream kernel 的完成状态。

Stream capture 与 edge data 的对应关系：

| Stream 代码 | 对应的 graph edge |
|---|---|
| `cudaLaunchAttributeProgrammaticStreamSerialization` | `cudaGraphDependencyTypeProgrammatic` + `from_port = cudaGraphKernelNodePortProgrammatic` |
| `cudaLaunchAttributeProgrammaticEvent`（`triggerAtBlockStart = 0`） | 同上 |
| `cudaLaunchAttributeProgrammaticEvent`（`triggerAtBlockStart = 1`） | `cudaGraphDependencyTypeProgrammatic` + `from_port = cudaGraphKernelNodePortLaunchCompletion` |

## 一句话总结

**PDL = 在保持 kernel 间依赖语义的前提下，由 primary 在 device 侧"程序化"地触发 secondary 的提前 launch，让 secondary 的前导工作与 primary 的后半段重叠，从而减少 idle 时间和 launch 开销。** 典型场景是 attention、GEMM 等 pipeline 中，下游 kernel 有大量不依赖上游结果的初始化工作。
