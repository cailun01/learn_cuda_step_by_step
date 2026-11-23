# 怎么给一个 kernel 计时

目标只有一个：**测到的数，换一个人、换一天、再跑一次，仍然吻合。** 做不到这一点，后面的优化就只能根据噪声做决定。

原理和反例见 [This Kernel Was Faster Yesterday](../../../markdowns/blog/In_Pursuit_of_High-Fidelity_GPU_Kernel_Benchmarking.md)（时钟、功耗、缓存、云厂商差异）和 [书的附录《GPU Kernel 性能测量与分析》](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/benchmarking_gpu_kernels.md)。本文只保留可以直接照着做的示例，以及判断测量是否可信的标准。

拿到时间之后怎样使用，见 [怎么画一张 roofline](how_to_draw_a_roofline.md)。要不要用 profiler、什么时候用它，见 [NCU 速查](ncu_cheatsheet.md)。

## 最小可用的示例

计时之前，先把输出和参考结果逐项对过。输出算错时，测到的时间不能拿来比较。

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

int main() {
    const int N = 1 << 20;
    const int bytes = N * sizeof(float);
    const int block = 256, grid = (N + block - 1) / block;

    float *a, *b, *c;
    cudaMalloc(&a, bytes); cudaMalloc(&b, bytes); cudaMalloc(&c, bytes);
    cudaMemset(a, 0, bytes); cudaMemset(b, 0, bytes);

    // 每轮写入这块缓冲，使被测数据不再留在 L2 中。
    // 缓冲容量取设备报告的 L2 容量的两倍。
    int l2_bytes = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);
    size_t flush_bytes = l2_bytes > 0 ? static_cast<size_t>(l2_bytes) * 2 : (256ull << 20);
    void* flush = nullptr;
    cudaMalloc(&flush, flush_bytes);

    cudaStream_t s; cudaStreamCreate(&s);
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);

    const int WARMUP = 50, TRIALS = 50;

    // 1) 预热：完成首次模块加载，并把频率带到稳态
    for (int i = 0; i < WARMUP; ++i)
        vector_add<<<grid, block, 0, s>>>(a, b, c, N);
    cudaStreamSynchronize(s);

    // 2) 重复测量。memset 排在 t0 之前，这段写入不计入结果。
    std::vector<float> ms;
    for (int i = 0; i < TRIALS; ++i) {
        cudaMemsetAsync(flush, 0, flush_bytes, s);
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

这个示例有四个要点。事件和 kernel 放在**同一个 stream** 上。先做 **warm-up**。要测冷缓存时，每轮在 start 事件之前**写入**一块大于 L2 的缓冲。同一配置要**跑多次，报告中位数和分位数**。

在这条 stream 上，写入排在 start 事件前面，中间没有同步。写入还没做完，kernel 的 launch 已经进入队列，所以两个事件之间不含这段 launch 延迟。如果先同步、等 GPU 空闲，再提交 kernel，这段延迟就会进入计时区间。那种测法见后面的阻塞 stream。

热循环本来就要使用 L2 里留下的数据时，不要每轮写这块缓冲。那种测法见后面的批量模式。

## 五条规则

| 规则 | 为什么 | 不做的后果 |
|---|---|---|
| 事件和 kernel 放在同一个 stream 上 | 事件若记在另一条 stream 上，同步只等待那条 stream，而被测 kernel 仍在原来的 stream 上 | 测出的时间接近 0 |
| 先做 warm-up | 第一次运行要加载模块，缓存是冷的，频率还在上升 | 第一轮会慢几倍，并混进平均值 |
| 冷缓存比较时，每轮在 start 事件前写入一块大于 L2 的缓冲。热循环要保留 L2 中的数据时，不写这块缓冲。两种实现用同一种做法 | 从第二轮起，被测数据还在 L2 里，测到的时间会偏短。热循环若把 L2 清空，测到的是另一种用法 | 一次比较里混进两种缓存状态，换一次运行就不能吻合 |
| 重复多次，报告中位数和分位数 | 单次结果会被噪声盖住 | 一次运行的偶然值被当成结论 |
| 只测 kernel 的时间和端到端时间分开报告 | 只测 kernel 时，不包含内存分配和主机到设备的拷贝 | 主机侧的开销被算进 kernel 的时间 |

## 两个判据

**判据一：测量本身是否稳定。** 同一份代码、同一个配置，先增加 warm-up 次数，直到连续几轮的结果不再朝同一个方向变化。如果还在变化，先看温度和 SM 时钟，把测量修好，再比较优化。对于 1–2 µs 的 kernel，`cudaEventElapsedTime` 的分辨率大约是 0.5 µs。两次中位数若只相差 1%，这个差值已经小于分辨率。这种 kernel 应使用后面的 K 次循环，再看时间分布。

**判据二：降频有没有改变结论。** 同一个 kernel，只改变 trial 数，报出的时间就会变化。这多半是遇到了功耗上限，也可能是预热不足，或缓存状态不同。可以只报告频率稳定之后的那一段，丢掉前面若干轮；也可以把 trial 数固定下来，并在报告里写明。

## 三个“看起来对但错”的写法

| 写法 | 错在哪 | 改法 |
|---|---|---|
| 记录时间之后没有同步 | 只测到了 kernel 的提交，没有测到它的执行 | 在 `cudaEventSynchronize` 返回之后再读取时间 |
| 在 Python 里用 `time.time()` 包住一次 CUDA 调用 | 默认 stream 是异步的。测到的是主机函数返回的时刻，GPU 上的 kernel 可能还没结束 | 改用 CUDA events；若仍用主机计时，先调用 `torch.cuda.synchronize()`，再读取时间 |
| 对 1–2 µs 的 kernel 只用一对事件测一次 | `cudaEventElapsedTime` 的分辨率大约是 0.5 µs | 把 K 次调用放进同一对事件里，再把总时间除以 K |

## 微秒级 kernel 的处理

```cpp
const int K = 100;
cudaEventRecord(t0, s);
for (int i = 0; i < K; ++i) kernel<<<grid, block, 0, s>>>(args);
cudaEventRecord(t1, s);
cudaEventSynchronize(t1);
float per_call; cudaEventElapsedTime(&per_call, t0, t1);
per_call /= K;
```

如果只在循环开始前清空一次 L2，只有第一次访问的是冷缓存。把总时间除以 K 之后，得到的几乎是热缓存下的速度。这 K 次调用还会互相影响，因为前一次写回的数据可能还没完成。这种做法只适合**同一个 kernel 的前后比较**，例如改变 block 大小。比较不同实现的绝对时间时，使用单次调用，并且两边采用同一种缓存策略：测冷缓存时每轮清空 L2，测热循环时不清空。

## 报告格式

一张小表就够用，比贴出一堆原始数字更清楚。下面这一行只说明表格怎么填，不是上面示例跑出来的结果：

| 配置 | warm-up | trials | 中位数 | p10 | p90 | SM 时钟 | 功耗 |
|---|---|---|---|---|---|---|---|
| vector_add, N=1M（示例） | 50 | 50 | 12.3 µs | 12.1 | 12.9 | 1980 MHz | 180 W |

时钟和功耗用下面的命令采集：`nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -l 1`。

## 与另外两件事的分工

| 工具 | 用来做什么 | 不能做什么 |
|---|---|---|
| CUDA events（本文） | 比较实现、报绝对性能 | 解释为什么慢 |
| Nsight Compute | 解释原因（哪一级、哪条指令） | 报绝对性能（它会控制时钟、清缓存、重放 kernel） |
| Nsight Systems | 看整体时间线、找最耗时的 kernel | 看 kernel 内部 |

比较快慢时，用本文这套 CUDA events。Nsight Compute 用来回答时间花在哪一级硬件、哪条指令上。Nsight Systems 用来看这段时间落在整条时间线的哪个位置。

## 进阶：为什么这些数和 Nsight 不一致

同一个 kernel，换一个工具就会得到另一个数。每个数覆盖的时间区间不一样。GPU Mode 第 56 期的主讲人 Georgii Evtushenko 按步骤讲过这些差异（转写在 [Kernel Benchmarking Tales](../../../markdowns/blog/Kernel_Benchmarking_Tales.md)，框架是 [NVBench](https://github.com/NVIDIA/nvbench)）。

| 做法 | 结果 | 这个数包含什么 |
|---|---|---|
| Nsight Systems，懒加载 | 92 µs | NVTX 区间包含首次模块加载的时间 |
| Nsight Compute，锁在基频 | 114 µs | 时钟被锁在基频。这台 A6000 Ada 的报告约为 900 MHz，而这张卡可以升到约 3 GHz |
| Nsight Compute，不锁频 | 57 µs | 时钟没有被锁定。这时 Nsight Systems 仍是 92 µs，两者的差距来自懒加载 |
| 两边都改为急切加载 | 两个工具接近 | 设置 `CUDA_MODULE_LOADING=EAGER` 之后，两个工具的结果接近。剩下的小差距是：NCU 按每个 kernel 分别计时，Nsight Systems 把两个 kernel 之间的空隙也算进区间 |
| `chrono`，不同步 | 4 µs | 只测到了提交 kernel 的时间 |
| `chrono` + `cudaDeviceSynchronize` | 100 µs | 这段时间又包含懒加载，量级回到 92 µs 那个水平 |
| 加上 warm-up | 57 µs | 模块已经加载，L2 里也已经有这次要读的数据 |
| 加上 L2 清空，计时器仍是 `chrono` | 66 µs | 这一行比上一行的热缓存结果慢。GPU 完成后，CPU 还要同步并记下结束时刻，这段时间仍在结果里，所以离急切加载之后的 Nsight Systems 还远 |
| 换成 CUDA events | 更接近，仍然偏长 | CPU 同步的时间已经不在区间里。start 事件到 kernel 真正开始之间还有 launch latency |
| 再加阻塞 stream | 与急切加载之后的 Nsight Systems 一致 | launch latency 落在 start 事件之前，不再计入。这里对齐的是急切加载之后的 Nsight Systems。第一行的 92 µs 仍包含懒加载 |

这几步各自去掉一段多余时间。放开时钟。用 `CUDA_MODULE_LOADING=EAGER` 去掉首次模块加载；warm-up 也能完成加载，但会把数据留在 L2 里，所以之后还要再清空一次 L2。用 CUDA events 去掉 CPU 同步。用阻塞 stream 去掉 launch latency。

### 1. 阻塞 stream：让 start 事件紧挨着 kernel 开始

上面示例里的写入和 kernel 排在同一条 stream 上，中间没有同步，所以两个事件之间不含 launch latency。下面这种测法会把 launch latency 算进去：清空 L2 之后先同步，此时 GPU 已经空闲，CPU 再调用 `cudaEventRecord(start)` 并提交 kernel。start 事件到 kernel 真正开始之间的时间，就是 **launch latency**。

做法是先用一个自旋 kernel 占住这条 stream。这个 kernel 在设备上等一个标志位。随后把 start 事件和被测 kernel 依次排在它后面。这时 CPU 有足够的时间完成所有 launch。然后主机把标志位写成非零，自旋 kernel 退出。GPU 会连续执行 start 事件、被测 kernel 和 stop 事件。launch 的开销发生在自旋等待期间，不计入 start 和 stop 之间。

**实现要点**（对应 NVBench 的 `blocking_kernel`）：

- 自旋 kernel 轮询设备上的一个 `volatile` 标志位。主机把它写成非零后，kernel 才退出。整段等待发生在 GPU 上，此时 CPU 已经把所有 launch 排完。
- 顺序是：**清空 L2 → 同步 → 阻塞 → 记录 start 事件 → 被测 kernel → 记录 stop 事件 → 解除阻塞 → 同步**。阻塞要放在 start 事件之前，这段等待才不会进入计时区间。
- 必须有超时保护，NVBench 的默认值是 30 秒。launcher 里一旦调用 `cudaDeviceSynchronize`、`cudaStreamSynchronize`、`cudaFree` 这类会等待 GPU 的接口，自旋 kernel 就永远等不到解除，测量会死锁。NVBench 到期后会打印“可能死锁”，并强制解除阻塞。
- 这类 launcher 要用 `exec_tag::sync` 明确告诉框架。框架收到后会关掉阻塞，并把降频阈值设为 0，因为同步期间读到的频率不能代表 kernel 运行时的频率。代价是 launch 开销又会计入测量结果。
- 阻塞期间不要排入太多工作。NVBench 的头文件注释建议把 launch 数量控制在几十个以内。这个做法也不能阻止其他 stream 上的 kernel 插入执行。

### 2. 不锁频率，改为检测降频

- **锁在高频率上没有用。** 功耗一到上限，硬件仍会降低频率。
- **锁在低频率上，会得出不能推广到用户机器上的结论。** 演讲里的例子是把线程块从 300 改成 1000：在 2.2 GHz 下性能变差，在 2.5 GHz 下性能变好。在低频率下得到的结论，到用户机器上会反过来。
- 测量期间读取频率（用 NVML 或 CUPTI），设一个阈值。低于阈值的样本不进入统计。

**实现要点**（对应 `measure_cold::record_measurements`）：

- 每个样本记完时间后，立刻读一次当前 SM 频率，并与设备的默认 SM 频率比较。
- 当前频率低于默认频率的阈值时，这个样本不进入统计。NVBench 的默认阈值是 **75%**。线程先睡眠一小段时间，让 GPU 降温；初始等待是 0.05 秒。
- 连续多次丢弃样本后，短暂睡眠仍不够，于是加长等待。每次把等待时间增加 `min(当前等待 × 1.5, 0.5 秒)`，直到温度和频率恢复。
- 丢弃发生在统计之前。进入 min、mean、median 的只有未降频的样本。方差也只在这些样本上计算。
- 阈值取默认 SM 频率的一个比例，而不是绝对 MHz。换一张卡时，这个比例不用改。

### 3. 噪声有两个来源，两者的量级差很多

- **降频：** 连续跑十万次时，频率持续下降，最慢和最快大约相差 **35%**。
- **算法本身：** 同一频率区间内仍有大约 **2%** 的波动。这个波动来自算法内部并发执行的不确定性。

所以多次测量不能单独解决全部问题。先去掉降频的样本，再看剩下的分布。

### 4. 要测多少次：熵不再上升时停止

不必固定测 10 万次。把每次测得的时间当成一个随机变量，跟踪它的香农熵。新样本带来的新信息越来越少时，熵停止增长，测量就可以停止。

演讲中的实测是：大约 **800 次**已经覆盖 10 万次所测到的时间范围和频率范围。

**实现要点**（对应 `entropy_criterion`）：

- 把每次测到的时间量化成离散值，统计每个值出现的次数 `c_i`，用 `H = log2(n) − (Σ c_i·log2 c_i)/n` 计算香农熵。
- 只在最近 **299** 个样本的滑动窗口上计算熵，避免早期噪声一直影响停止判断。
- 对「样本序号 → 熵」做在线线性回归。把拟合斜率换算成角度，角度小于约 **0.048°** 且拟合优度 **r² > 0.36** 时停止。两个条件同时满足，表示熵随样本数不再上升，新样本不再带来信息。
- 样本数要超过 `min_samples` 才允许停止，NVBench 的默认值是 **10**。样本更少时，前几个样本的熵波动容易让停止判断提前触发。
- 角度和 r² 都可以调整。把角度阈值放宽后，停止会更早，测到的时间分布覆盖会变差。

### 5. 两种测量模式

| 模式 | 适用情况 | 注意 |
|---|---|---|
| 单次调用 | 比较不同实现 | 每轮清空 L2，报告时间分布 |
| 批量（batched） | 热循环，例如连续的 GEMM，以及依赖数据留在 L2 中的算法 | 不清空 L2，也不检测降频。测的是连续运行有多快 |

同一个 kernel 在两种模式下的最优参数可能不同。演讲里的例子是在 DeviceSelect 中加一段延迟：单次调用变慢，批量运行变快。

### 6. 输入数据本身会影响时间

代码路径完全相同时，输入若全是常数、全被选中或全不被选中，都比均匀分布更省电。电流更小，发热更少，降频更慢，于是时间更短。基准输入要接近真实分布。否则测到的时间主要随散热和降频变化，不能代表这份 kernel 在真实输入上的时间。

## 参考实现

上面几件事在 NVBench 里对应下面这些文件，按这个顺序读：

| 文件 | 看什么 |
|---|---|
| `nvbench/detail/measure_cold_launch_timer_core.cuh` | 单次测量的顺序：清空 L2 → 同步 → 阻塞 → 事件 → kernel → 解除阻塞 |
| `nvbench/blocking_kernel.cu`、`.cuh` | 自旋 kernel、超时保护，以及头文件里写明的失败情况 |
| `nvbench/detail/l2flush.cuh` | 按 `cudaDevAttrL2CacheSize` 分配缓冲，并在每轮 memset |
| `nvbench/detail/measure_cold.cu` | `record_measurements`：检测降频、丢弃样本、加长等待 |
| `nvbench/detail/entropy_criterion.cxx` | 熵的计算、滑动窗口、线性回归和停止条件 |
| `nvbench/detail/state_exec.cuh` | exec tag 怎样分发；`sync` 时怎样关掉阻塞和降频检测 |

这六个文件合计不到 800 行。读完之后，一次测量里各步的顺序就清楚了。

## 常见问题

| 现象 | 先检查什么 |
|---|---|
| 两次运行相差 10% 以上 | 有没有做 warm-up，有没有按你选的缓存策略清空 L2，有没有别的进程占用 GPU |
| 时间随 trial 数变化 | 功耗到达上限后频率会下降。查看 `power.draw` 是否已经到达上限 |
| 时间比理论值小 | 多半是没有同步，或者被测数据全程留在 L2 里 |
| 换一台机器后结果差很多 | 云厂商的卡型号和设置可能不同。只比较同一台机器上的相对值 |
