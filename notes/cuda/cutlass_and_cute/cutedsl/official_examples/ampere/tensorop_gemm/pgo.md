基于性能分析的 tensorop_gemm 学习

完整kernel：notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/tensorop_gemm.py\

把功能拆分后，在 notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm 目录有：
tensorop_gemm_v1.py ~ tensorop_gemm_v8.py
文档位于 notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/tensorop_step_by_step.md。


从V1到V8，每一步都新增了一些功能。理论上，应该可以从性能测试结果和性能分析工具中看到性能优化的收益。

GPU 环境：
驱动：581.57
docker 容器名称：ngc-2506
例如：可以通过以下方式查看GPU状态：
```
docker exec ngc-2506 bash -c 'nvidia-smi'
```
查看容器内的CUDA版本：
```
docker exec ngc-2506 bash -c 'nvcc -V'
```

对 tensorop_gemm_v1.py 到 tensorop_gemm_v8.py 依次做性能测试，用 ncu 工具分析这些 kernel 的性能。

ncu 也在 docker 容器内：
```
docker exec ngc-2506 bash -c 'ncu --version'
```

容器内安装了 python3, torch, cutlass-dsl

# 性能测试任务拆解
## 任务分析表

下面这张表基于 `tensorop_gemm_v1_notes.md` 到 `tensorop_gemm_v8_notes.md` 的说明整理，目标不是重复实现细节，而是把每个版本的**优化点、预期收益、profiling 关注点**对应起来，便于后续用 benchmark 和 `ncu` 学习。

| 版本 | 相对前一版的核心变化 | 主要解决的问题 | 预期收益 | benchmark / ncu 重点关注 |
| --- | --- | --- | --- | --- |
| V1 | 最小可运行版本：同步 GMEM→SMEM、`autovec_copy` 做 SMEM→Reg、无 swizzle、无流水线、无边界处理 | 先把 Tensor Core GEMM 的最小闭环跑通 | 作为基线；性能通常最差，但最容易理解 | 总耗时、Tensor Core 是否真正工作、DRAM 吞吐、SM 利用率、warp stall（尤其是 memory dependency / barrier） |
| V2 | **只改 SMEM 布局**：引入 swizzle layout，消除/缓解 bank conflict | V1 中 MMA 从 SMEM 读数据时 bank conflict 严重 | 共享内存访问冲突减少，MMA feeding 更顺畅，通常有中等提升 | shared memory 相关 stall、shared throughput、bank conflict 指标、总耗时 |
| V3 | **只改 SMEM→Reg 拷贝**：`autovec_copy` → `ldmatrix`，并引入 dual view / retile | 通用 LDS 加载不能直接产出 MMA 需要的寄存器布局，带宽利用和寄存器重排效率差 | SMEM→Reg 更高效，加载后直接符合 MMA 期望布局；常见收益较大 | 指令构成（`ldmatrix` 是否出现）、LSU 利用率、shared load 效率、Tensor Core pipe 活跃度、总耗时 |
| V4 | **只改 GMEM→SMEM 拷贝**：同步 `CopyUniversalOp` → 异步 `cp.async` | 同步 `LDG + STS` 需要寄存器中转，线程阻塞，且无法为流水线做准备 | 降低寄存器中转开销，缩短 GMEM→SMEM 路径，为后续重叠铺路；单独收益可能有限但很关键 | 指令构成（`cp.async` 是否出现）、寄存器压力、global load 行为、memory stall 变化、总耗时 |
| V5 | **单 stage → 3-stage SMEM pipeline**，实现 cp.async 与计算重叠 | V4 虽有 `cp.async`，但 `wait_group(0)` 立即等待，本质仍是串行 | 真正隐藏一部分 GMEM 延迟，理论上是第一次明显的大跃迁 | 总耗时、memory stall 显著下降、eligible warps 增加、SM busy 提升、cp.async/wait_group 的重叠效果 |
| V6 | **寄存器流水线 + 指令交错**：预取下一个 `k_block`，让 LSU 和 MMA 同时忙 | V5 的 `ldmatrix` 和 `gemm` 仍基本串行，LSU 与 MMA 轮流空闲 | 更好地重叠 SMEM→Reg 加载与 Tensor Core 计算，通常是第二个大跃迁 | Tensor Core pipe 利用率、LSU 与 MMA 并行程度、short scoreboard / math pipe 利用、总耗时 |
| V7 | **谓词系统 + 边界处理 + SMEM epilogue**，支持任意尺寸（M/N 仅需 8 对齐，K>=1） | V6 只能处理 tile 整倍数尺寸；真实场景需要处理残块 | 通用性大幅提升；在整齐尺寸下可能略有额外开销，在非整齐尺寸下则是正确性必需 | 两类 case 都要测：整齐尺寸看额外开销，非整齐尺寸看 correctness 与性能退化；关注 control flow、predicated copy、额外 epilogue 成本 |
| V8 | **Threadblock Rasterization**：重映射 CTA 调度次序，提高 A 的 L2 命中 | 默认 CTA 顺序下，跨 wave 的 A tile 复用不稳定，L2 命中不足 | 计算逻辑不变，主要改善大矩阵场景下的 cache locality；收益依赖问题规模 | 大尺寸问题上的总耗时、L2 hit rate、global memory traffic、不同 `raster_factor` 下收益趋势 |

## 建议的 profiling 学习主线

为了让性能分析更有“因果链”，建议按下面的对照顺序学习，而不是平均用力地看 `V1~V8`：

1. `V1 -> V2`
   主题：**共享内存布局**
   看点：swizzle 是否真的减少 bank conflict。

2. `V2 -> V3`
   主题：**SMEM→寄存器加载**
   看点：`ldmatrix` 是否提升 fragment 装载效率。

3. `V3 -> V4`
   主题：**GMEM→SMEM 路径**
   看点：`cp.async` 本身带来的变化有多大，以及它为流水线做了哪些准备。

4. `V4 -> V5`
   主题：**异步拷贝真正重叠**
   看点：3-stage pipeline 是否显著降低 memory latency 暴露。

5. `V5 -> V6`
   主题：**寄存器流水线 / 指令交错**
   看点：LSU 和 MMA 是否开始同时忙碌。

6. `V6 -> V7`
   主题：**通用性代价**
   看点：边界处理引入了多少额外控制流和 epilogue 成本。

7. `V7 -> V8`
   主题：**调度与缓存局部性**
   看点：rasterization 是否提升 L2 reuse，收益是否依赖矩阵规模。

## 建议的实验分组

为了避免一开始就被 `ncu` 输出淹没，建议分三组实验：

### 第一组：纯 benchmark，快速找出跃迁点

- 固定一组**规则尺寸**：`M=N=K=4096` 
- 对 `V1~V8` 全部计时
- 输出表格：

| 版本 | 新增优化 | 平均耗时 | 相对 V1 加速比 |
| --- | --- | --- | --- |

目标：先找出哪些版本是真正的“性能跳变点”。

### 第二组：关键版本对照 profiling

优先挑下面几组做 `ncu` 深挖：

- `V1 vs V2`：布局优化
- `V2 vs V3`：`ldmatrix`
- `V4 vs V5`：SMEM pipeline
- `V5 vs V6`：寄存器流水线
- `V7 vs V8`：rasterization

目标：把“代码变化”映射到“硬件行为变化”。

### 第三组：非整齐尺寸测试

专门用于 V7/V8：

- 例如：`M=4032, N=3584, K=4065`
- 对比 `V6`（若能跑则行为受限）与 `V7/V8`

目标：理解 predicate / residual_k / SMEM epilogue 的真实作用和代价。

## 每一版分析时建议回答的问题

后面每看一个版本，都尽量回答下面 5 个问题：

1. 这一版**只新增了什么**？
2. 它理论上应该改善哪类瓶颈？
3. benchmark 是否证明它确实更快？
4. `ncu` 哪些指标支持这个判断？
5. 它是否为后续版本铺路，即使本版收益不大？

如果按这个框架记笔记，最后得到的就不是一堆零散 profiling 截图，而是一条完整的学习主线：

`布局优化 → 专用加载 → 异步搬运 → 多级流水线 → 边界处理 → 调度优化`

## benchmark 基础设施

为了保证后续 `V1~V8` 的计时结果可比较、可复现，这个目录里新增了两个 Python 模块：

- `bench_utils.py`
- `benchmark_versions.py`

它们的分工是：

| 模块 | 职责 |
| --- | --- |
| `bench_utils.py` | 提供底层 GPU kernel 计时能力 |
| `benchmark_versions.py` | 统一导入 `V1~V8`，生成输入、编译 kernel、调用计时器并汇总输出 |

这样的拆分有两个好处：

1. 不污染 `tensorop_gemm_v1.py ~ tensorop_gemm_v8.py` 里的教学代码。
2. 所有版本都走同一套输入生成、warmup、repeat、L2 flush 策略，结果才真正可比。

### `bench_utils.py` 说明

这个文件提供了底层计时工具，设计思路参考了 DeepGEMM 的 `deep_gemm/testing/bench.py`，核心目标是：**尽量测到 GPU kernel 本身的时间，而不是 CPU 侧 launch 开销或偶然缓存命中带来的波动。**

核心接口：

- `bench_cuda_kernel(fn, ...)`
- `CudaTimerResult`
- `format_timer_result(result)`

#### `bench_cuda_kernel(fn, ...)`

输入一个零参数函数 `fn()`，该函数内部完成一次 kernel launch；计时器会对其做多轮 warmup 和 repeat，最后返回统计结果。

目前实现的关键策略如下：

| 策略 | 作用 |
| --- | --- |
| `torch.cuda.Event(enable_timing=True)` | 使用 GPU 事件计时，避免 CPU 墙钟误差 |
| `warmup_iters` | 预热，避免首次编译、首次分配、lazy init 污染结果 |
| `iters_per_repeat` | 每次 repeat 内执行多次 `fn()`，摊薄 CPU launch overhead |
| `repeats` | 独立重复多次，观察波动而不只看单次结果 |
| `flush_l2` | 每个 repeat 前用一块大 buffer 扰动 L2，减少 cache 偶然命中影响 |
| `torch.cuda.synchronize()` | 在关键阶段同步，确保计时边界正确 |

返回值 `CudaTimerResult` 包含：

- `repeat_times_s`
- `mean_s / median_s / min_s / max_s / stdev_s`
- 以及对应的毫秒属性：`mean_ms`、`median_ms` 等

这意味着后续 benchmark 不应该只记录“一个时间”，而应至少记录：

- 均值
- 中位数
- 最小值
- 标准差

其中：

- **mean** 反映总体平均性能
- **median** 更稳健，受偶发抖动影响更小
- **min** 可以近似看作“接近理想状态”的性能下界
- **stdev** 可以帮助判断结果是否稳定

### `benchmark_versions.py` 说明

这个文件是统一 benchmark 入口，负责把 `V1~V8` 组织成一套可执行的测试流程。

它内部主要做了 5 件事：

#### 1. 版本注册

通过 `VersionSpec` 和 `VERSION_SPECS` 统一描述每个版本：

- 版本名，如 `v1`
- 对应 kernel 类，如 `TensorOpGemmV1`
- 尺寸约束：`M/N/K` 的倍数要求和最小值
- 简短说明，如 `ldmatrix`、`cp.async`

这样 runner 就不需要硬编码一堆分支。

#### 2. 统一输入生成

通过 `make_inputs(M, N, K)` 构造：

- `a_torch`
- `b_torch`
- `c_torch`

其布局与各版本 `run()` 中的输入构造保持一致：

- `A`: `(M, K)`，M-major
- `B`: `(N, K)`，N-major
- `C`: `(M, N)`，row-major

这样所有版本吃到的是**同一类输入**，避免“不同脚本各自造数据”导致结果不可比。

#### 3. 统一编译

通过：

- `make_cute_tensors(...)`
- `compile_version(...)`

先把 PyTorch Tensor 包装成 CuTe runtime tensor，再调用 `cute.compile(...)` 编译对应版本的 kernel。

#### 4. 统一 correctness check

通过 `check_correctness(...)`，可选地在计时前运行一次正确性校验：

```python
ref = torch.einsum("mk,nk->mn", ...)
```

这个检查默认关闭，因为 benchmark 的重点是性能；但在首次跑新尺寸或排查问题时很有用。

#### 5. 统一 CLI 输出

脚本入口 `main()` 支持：

- `--versions v1,v2,v3` 或 `--versions all`
- `--M --N --K`
- `--warmup_iters`
- `--iters_per_repeat`
- `--repeats`
- `--no_flush_l2`
- `--l2_flush_mb`
- `--check`

输出是一张统一表格：

| 列 | 含义 |
| --- | --- |
| `version` | 版本号 |
| `description` | 本版核心优化 |
| `status` | `ok` / `skip` |
| `timing` | `mean/median/min/max/stdev` 摘要 |

如果某个版本与当前问题规模不兼容，例如：

- `V1~V4` 要求 `M,N` 是 `128` 的倍数、`K` 是 `32` 的倍数
- `V5~V6` 还要求 `K >= 64`
- `V7~V8` 只要求 `M,N` 是 `8` 的倍数、`K >= 1`

runner 会在统一入口中报出 `skip`，而不是在各个脚本里以不同形式失败。

## 推荐使用方式

### 1. 先单版本验证 benchmark 链路

例如先测 `V1`：

```bash
docker exec ngc-2506 bash -c 'python3 "/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/benchmark_versions.py" --versions v1 --M 4096 --N 4096 --K 4096 --check'
```

### 2. 再跑全部版本，找性能跳变点

```bash
docker exec ngc-2506 bash -c 'python3 "/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/benchmark_versions.py" --versions all --M 4096 --N 4096 --K 4096'
```

### 3. 若要更快地扫一遍，可以降低 repeat

```bash
docker exec ngc-2506 bash -c 'python3 "/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/benchmark_versions.py" --versions all --M 4096 --N 4096 --K 4096 --iters_per_repeat 20 --repeats 3'
```

### 4. 对 V7/V8 做非整齐尺寸测试

```bash
docker exec ngc-2506 bash -c 'python3 "/home/cailun/codes/cuda_codes/learn_cuda_step_by_step/notes/cuda/cutlass_and_cute/cutedsl/official_examples/ampere/tensorop_gemm/benchmark_versions.py" --versions v7,v8 --M 4032 --N 3584 --K 4065 --check'
```

## 现阶段建议

有了这两个模块之后，后续的工作顺序建议固定为：

1. 先用 `benchmark_versions.py` 建立 `V1~V8` 的基线耗时表。
2. 从中找出真正的性能跳变点。
3. 只对跳变最明显的相邻版本做 `ncu` 深挖。
4. 再把 benchmark 结果与 profiling 指标对应起来。

这样既能保证测量工具本身可靠，也能避免一开始就陷入海量 `ncu` 输出。

## 当前环境下的特殊说明

- `V2` 当前在本机容器环境中**主动跳过**。
- 原因不是逻辑错误，而是当前 `nvidia-cutlass-dsl + CUDA` 组合下，`V2` 的 **swizzled SMEM + 非 ldmatrix 的 SMEM→Register 路径** 在编译阶段会触发崩溃。
- 因此后续 profiling 主线建议按：`V1 -> V3 -> V4 -> ... -> V8` 推进；`V2` 作为概念学习版本保留，暂不参与实际 benchmark。