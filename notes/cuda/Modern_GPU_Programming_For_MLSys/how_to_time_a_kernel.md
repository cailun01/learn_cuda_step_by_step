# 怎么给一个 kernel 计时

目标只有一个：**测到的数，换了人、换一天、换一次运行，还能对得上。** 做不到这一点，后面所有优化都是在噪声上做决定。

原理与反例见[This Kernel Was Faster Yesterday](../../../markdowns/blog/In_Pursuit_of_High-Fidelity_GPU_Kernel_Benchmarking.md)（时钟、功耗、缓存、云厂商差异）与 [书的附录-GPU Kernel 性能测量与分析](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/benchmarking_gpu_kernels.md)。本文只给能直接用的骨架和判据。

拿到时间之后怎么用，见 [怎么画一张 roofline](how_to_draw_a_roofline.md)；用不用 profiler、什么时候用，见 [NCU 速查](ncu_cheatsheet.md)。

## 最小可用的骨架

```cpp
// time_kernel.cu —— 只测 kernel 本身，不含分配与 H2D
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// 刷 L2：把大缓冲读一遍。sink 是为了不让编译器删掉整个循环。
__global__ void flush_l2(const float* buf, size_t n, float* sink) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (; i < n; i += (size_t)blockDim.x * gridDim.x) acc += buf[i];
    if (acc == 1234.5678f) *sink = acc;
}

int main() {
    const int N = 1 << 20;
    const int bytes = N * sizeof(float);
    const int block = 256, grid = (N + block - 1) / block;

    float *a, *b, *c, *flush, *sink;
    cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&c, bytes);
    cudaMalloc(&flush, 512ull << 20);          // 大于 L2
    cudaMalloc(&sink, sizeof(float));
    cudaMemset(a, 0, bytes); cudaMemset(b, 0, bytes);

    cudaStream_t s; cudaStreamCreate(&s);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);

    const int WARMUP = 50, TRIALS = 50;

    // 1) 预热：把频率和功耗带到稳态
    for (int i = 0; i < WARMUP; ++i)
        vector_add<<<grid, block, 0, s>>>(a, b, c, N);
    cudaStreamSynchronize(s);

    // 2) 重复测量
    std::vector<float> ms;
    for (int i = 0; i < TRIALS; ++i) {
        flush_l2<<<1024, 256, 0, s>>>(flush, (512ull << 20) / sizeof(float), sink);
        cudaEventRecord(t0, s);
        vector_add<<<grid, block, 0, s>>>(a, b, c, N);
        cudaEventRecord(t1, s);
        cudaEventSynchronize(t1);
        float v; cudaEventElapsedTime(&v, t0, t1);   // 毫秒
        ms.push_back(v);
    }

    std::sort(ms.begin(), ms.end());
    printf("median %.3f us | p10 %.3f | p90 %.3f\n",
           ms[TRIALS / 2] * 1e3, ms[TRIALS / 10] * 1e3, ms[TRIALS * 9 / 10] * 1e3);
    return 0;
}
```

骨架里只有四个要点：事件和 kernel 在**同一个 stream**；先 **warm-up**；每轮前**刷 L2**；跑**多次取分布**。

## 五条规则

| 规则 | 为什么 | 不做的后果 |
|---|---|---|
| 事件与 kernel 在同一个 stream | 跨 stream 的事件同步会立刻返回，不会等另一个 stream 上的工作 | 测出接近 0 的时间 |
| 先 warm-up | 首次含 JIT、冷缓存、频率爬升 | 首轮慢几倍，混进平均 |
| 每轮前刷 L2 | 否则第二轮起数据都在缓存里 | 报出偏乐观的数，且无法复现 |
| 重复 50 次以上，报中位数与分位 | 单次会被噪声吃掉 | 一次运行的偶然值被当成结论 |
| kernel-only 与端到端分开 | 前者不含分配与 H2D | 把 host 开销算到 kernel 头上 |

## 两个判据

**判据一：测量本身稳不稳。** 同一份代码、同一个配置，连跑两次，**中位数差异应小于 1%**。做不到，先修测量，不要拿去比较优化。

**判据二：结论会不会被降频污染。** 同一个 kernel，只改 trial 数、平均时间就变，多半是撞到了功耗墙（也可能是预热不足或缓存效应）。处理方式二选一：报稳态段（丢掉前若干轮），或固定 trial 数并在报告里写明。

## 三个“看起来对但错”的写法

| 写法 | 错在哪 | 改法 |
|---|---|---|
| 记时间后没同步 | 只测到了提交 | `cudaEventSynchronize` 之后再取 |
| 在 Python 里用 `time.time()` 包住一次 CUDA 调用 | 默认 stream 是异步的，测到的是 host 侧返回的时间 | 用 CUDA events，或先 `torch.cuda.synchronize()` 再读表 |
| 对 1–2 µs 的 kernel 只用一对事件测一次 | `cudaEventElapsedTime` 分辨率约 0.5 µs | 把 K 次迭代包进一对事件，再除以 K |

## 微秒级 kernel 的处理

```cpp
const int K = 100;
cudaEventRecord(t0, s);
for (int i = 0; i < K; ++i) kernel<<<grid, block, 0, s>>>(args);
cudaEventRecord(t1, s);
cudaEventSynchronize(t1);
float per_call; cudaEventElapsedTime(&per_call, t0, t1);
per_call /= K;   // 注意：这一段之前要先刷 L2，否则测到的是缓存命中后的速度
```

代价是 K 次之间互相影响（前一次的写回可能还在路上），所以这只适合**同一 kernel 的自比较**，不适合不同实现的绝对对比。

## 报告格式

一张小表就够，比贴一堆原始数字有用：

| 配置 | warm-up | trials | 中位数 | p10 | p90 | SM 时钟 | 功耗 |
|---|---|---|---|---|---|---|---|
| vector_add, N=1M | 50 | 50 | 12.3 µs | 12.1 | 12.9 | 1980 MHz | 180 W |

时钟与功耗这样采：`nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -l 1`。

## 与另外两件事的分工

| 工具 | 用来做什么 | 不能做什么 |
|---|---|---|
| CUDA events（本文） | 比较实现、报绝对性能 | 解释为什么慢 |
| Nsight Compute | 解释原因（哪一级、哪条指令） | 报绝对性能（它会控制时钟、清缓存、重放 kernel） |
| Nsight Systems | 看整体时间线、找最耗时的 kernel | 看 kernel 内部 |

一句话：**能比快慢的只有本文这套；ncu 负责回答“为什么”。**

## 进阶：为什么你的数和 Nsight 对不上

同一个 kernel，换一个工具就换一个数。这不是谁错了，而是每一步都少算或多算了一段。GPU Mode 第 56 期的主讲人 Georgii Evtushenko 把这条链拆得很清楚（转写在 [Kernel Benchmarking Tales](../../../markdowns/blog/Kernel_Benchmarking_Tales.md)，框架是 [NVBench](https://github.com/NVIDIA/nvbench)）。

| 做法 | 结果 | 差在哪 |
|---|---|---|
| Nsight Systems（懒加载） | 92 µs | 含首次模块加载 |
| Nsight Compute | 114 µs | **把时钟锁到了基频** |
| Nsight Compute，不锁频 | 57 µs | 接近真实，但只算 kernel 本体 |
| `chrono`，无同步 | 4 µs | 只测到 launch |
| `chrono` + `cudaDeviceSynchronize` | 100 µs | 又回到懒加载的量级 |
| 加 warm-up | 57 µs | **L2 也被预热了**，偏乐观 |
| 加 L2 flush | 66 µs | 冷缓存，仍慢一截 |
| CUDA events + 阻塞 stream | ≈ Nsight Systems | 去掉 CPU 同步与 launch latency |

四个修正各自解决一个问题：不锁频、急切加载（`CUDA_MODULE_LOADING=EAGER` 或 warm-up）、用 events 代替 `chrono`、阻塞 stream。

### 1. 阻塞 stream：把 T0 推到 kernel 真正开始前

即使事件和 kernel 在同一 stream，`cudaEventRecord(start)` 之后到 kernel 真正开始之间，还有一段 **launch latency** 被算了进去。

做法是：先用一个**自旋 kernel** 占住这个 stream（它在 device 上等一个标志位），再把 start 事件和你的 kernel 依次排在它后面。此时 CPU 有充裕时间完成所有 launch，然后 host 侧写标志位释放自旋 kernel，GPU 就会**连续执行** start 事件 → kernel → stop 事件，launch 开销被藏在了等待里。

**实现要点**（对应 NVBench 的 `blocking_kernel`）：

- 自旋 kernel 轮询 device 上的一个 `volatile` 标志位；host 把它写成非零，kernel 才退出。整段等待发生在 GPU 上，CPU 已经把所有 launch 排完了。
- 顺序必须是：**刷 L2 → 同步 → 阻塞 → 记录 start 事件 → 你的 kernel → 记录 stop 事件 → 解除阻塞 → 同步**。阻塞点在 start 事件之前，才有效。
- 必须有超时兜底（NVBench 默认 30 s）：一旦 launcher 里有 `cudaDeviceSynchronize`、`cudaStreamSynchronize`、`cudaFree` 这类会等待 GPU 的调用，自旋 kernel 永远等不到解除，**必然死锁**。NVBench 到期后会打印“可能死锁”并强制放行。
- 所以这类 launcher 要用 `exec_tag::sync` 显式告知；框架收到后会把阻塞关掉（同时把节流阈值设为 0，因为同步会污染频率读数）。代价是 launch 开销又回到测量里。
- 阻塞期间不要排太多工作，头文件建议控制在几十个 launch 以内；另外它**不保证**其他 stream 的 kernel 不会插进来。

### 2. 不要锁频，改检测节流

- **锁高频没用**：功耗墙一到，硬件照样降频；
- **锁低频更危险**：他举的例子是把线程块大小从 300 改成 1000，在 2.2 GHz 下是退化，在 2.5 GHz 下是提升。在低频下得到的结论，到用户机器上会反转。
- 正确做法：测量期间读频率（NVML 或 CUPTI），设一个阈值，**把低于阈值的样本丢掉**，而不是拿去平均。

**实现要点**（对应 `measure_cold::record_measurements`）：

- 每个样本记完时间，立刻读一次当前 SM 频率，与设备的默认 SM 频率比较。
- 低于阈值（NVBench 默认 **75%**）→ 这个样本**不计入统计**，并让线程 sleep 一小段让 GPU 降温；初始 0.05 s。
- 连续被丢多次说明光靠小睡不够，于是**指数退避**：每次把等待时间增加 `min(当前等待 × 1.5, 0.5 s)`，直到温度与频率恢复。
- 丢弃发生在统计之前，所以它改变的是**样本集合**，不是方差计算：报告里的 min/mean/median 只来自未降频的样本。
- 阈值是“相对默认 SM 频率”的比例，不是绝对 MHz——换卡不用改参数。

### 3. 噪声有两个来源，量级差很多

- **降频**：连续跑十万次，频率一路下滑，时间差约 **35%**；
- **算法本身**：同一频率区间内仍有约 **2%** 的波动，来自内部的并发非确定性。

所以“多测几次”解决不了全部问题：先剔掉降频样本，再看剩下的分布。

### 4. 要测多少次：熵饱和

不必固定 10 万次。把每次测得的时间当成一个随机变量，跟踪它的**香农熵**：新样本越来越不意外时，熵停止增长，就停。

他的实测是约 **800 次**就能覆盖 10 万次测到的时间与频率范围。

**实现要点**（对应 `entropy_criterion`）：

- 把每次测到的时间量化成离散值，统计各值出现次数 `c_i`，用 `H = log2(n) − (Σ c_i·log2 c_i)/n` 算香农熵。
- 只在最近 **299** 个样本的滑动窗口上算熵，避免早期噪声拖住判据。
- 对“样本序号 → 熵”做**在线线性回归**；熵拟合出来的斜率折算成角度，小于约 **0.048°** 且拟合优度 **r² > 0.36** 时停止——含义是“熵已经压平，新样本不再带来信息”。
- 还有个下限：样本数要超过 `min_samples`（NVBench 默认 **10**）才允许判停，否则前几个样本的熵波动会误触发。
- 两个参数（角度、r²）都可调：想更快出结果，把角度放宽，代价是分布覆盖变差。

### 5. 两种测量模式

| 模式 | 适用 | 注意 |
|---|---|---|
| 单次调用 | 比较不同实现 | 每轮刷 L2，报分布 |
| 批量（batched） | 热循环：连续的 GEMM、依赖 L2 驻留的算法 | **不刷 L2、不检测节流**，测的是“连续跑多快” |

同一个 kernel 在两种模式下的最优参数可能不同：他举的例子是在 DeviceSelect 里加一个延迟，单次调用变慢、批量反而变快。

### 6. 输入数据本身会影响时间

同样走完全相同的代码路径，全是常数、全选或全不选，都比均匀分布省电；电流小、发热少、降频慢，于是时间更短。**基准输入要接近真实分布**，否则你测的是散热，不是 kernel。

## 参考实现

上面三件事在 NVBench 里对应的实现，按建议阅读顺序：

| 文件 | 看什么 |
|---|---|
| `nvbench/detail/measure_cold_launch_timer_core.cuh` | 单次测量的时序：刷 L2 → 同步 → 阻塞 → 事件 → kernel → 解除阻塞 |
| `nvbench/blocking_kernel.cu`、`.cuh` | 自旋 kernel、超时兜底、头文件里对坑的说明 |
| `nvbench/detail/l2flush.cuh` | 按 `cudaDevAttrL2CacheSize` 分配缓冲并每轮 memset |
| `nvbench/detail/measure_cold.cu` | `record_measurements`：降频检测、丢弃、指数退避 |
| `nvbench/detail/entropy_criterion.cxx` | 熵的计算、滑动窗口、线性回归与停止条件 |
| `nvbench/detail/state_exec.cuh` | exec tag 的分发；`sync` 时如何关掉阻塞与节流检测 |

合计不到 800 行。读完这六个文件，比读十篇博客更清楚“一次正确的测量”长什么样。

## 常见问题

| 现象 | 先查 |
|---|---|
| 两次运行差 10% 以上 | 有没有 warm-up、有没有刷 L2、有没有别的进程占 GPU |
| 时间随 trial 数变化 | 功耗墙导致降频；看 `power.draw` 是否顶到上限 |
| 时间比理论值小 | 大概率没同步；或数据全在 L2 里 |
| 换机器结果差很多 | 正常，云厂商的卡型号与设置可能不同；只比同一台的相对值 |
