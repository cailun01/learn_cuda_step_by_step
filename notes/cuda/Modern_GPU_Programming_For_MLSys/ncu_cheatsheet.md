# NCU 速查：三次使用

这是一张操作卡，不是教程。读法的入门版是 [怎么读一份 profile](how_to_read_a_profile.md)，上限怎么算见 [怎么画一张 roofline](how_to_draw_a_roofline.md)，字段的完整解释在 [书的附录](../../../markdowns/books/Modern_GPU_Programming_For_MLSys/zh/appendix/benchmarking_gpu_kernels.md)，按周安排见 [四周路线图](learning_path.md)。

**用法：找自己的一个 kernel，按下面三次各做一遍，每次只回答一个问题，答完就停。** 三次之后，日常要用的字段基本就记住了；其余查表即可。

## 开始之前

一条原则：**NCU 只用来解释原因，比较性能用不带 profiler 的计时**（那套流程见 [怎么给一个 kernel 计时](how_to_time_a_kernel.md)）。 它控制时钟、清 cache、可能重放 kernel，所以报告里的 `Duration` 不能拿来和别的实现比。

采集第一份报告（`basic` 就够）：

```bash
ncu --config-file off --profile-from-start off \
    --kernel-name 'regex:.*你的kernel名.*' \
    --launch-count 1 \
    --set basic \
    --replay-mode kernel --cache-control all --clock-control boost \
    --export reports/first --force-overwrite \
    ./你的程序 参数
```

打开图形界面：`ncu-ui reports/first.ncu-rep`。

## 第一次：工作够不够把 GPU 占满

**只看两个数**，其余全部跳过。

| 看哪里 | 字段 | 判读 |
|---|---|---|
| `LaunchStats` | `Grid Size`、`Waves Per SM` | `Waves Per SM` ≈ 1 或不到 1：block 数只够一波，很多 SM 分不到第二份工作 |
| `Occupancy` | `Block Limit` 各项、theoretical / achieved | 哪个 `Block Limit` 最小，它就是理论上限的瓶颈（寄存器、SMEM 还是线程数） |

**常见误读**

- `Waves Per SM = 1` 不是“刚好合适”，而是“没有余量”；尾部还可能有半波空闲。
- occupancy 低不等于慢。它只说明并发驻留少；是否影响速度要看第三次的 scheduler。
- `Block Limit` 里最小的那一项才是约束，不要看第一行。

**停手条件**：能说出“这次 launch 提供了 N 个 block，全卡一轮能容纳 M 个，所以是 N/M 波；理论上限卡在 X 资源上”。

## 第二次：算还是搬

**只看 `SpeedOfLight` 三栏**：Compute、Memory、DRAM。

| 结果 | 含义 | 下一步 |
|---|---|---|
| Compute 最高 | 计算侧最接近自身峰值 | 进第三次，看是哪条管线、为什么发不出指令 |
| Memory 高、DRAM 低 | 某条片上路径繁忙，外部显存没吃满 | 查 L2、L1、shared memory，不要先怀疑 HBM |
| DRAM 也高 | 外部 HBM 接近饱和 | 减少搬运：更大的 tile、复用、改布局或调度 |
| 两栏都低 | 既没算满也没搬满 | 先回到第一次，确认 block 数；再看第三次的等待类别 |

**常见误读**

- Memory 高 ≠ HBM 满。DRAM 单独指外部显存接口，两者要分开读。
- Compute 高 ≠ 算力用满。`Issue Slots Busy` 很低时，是管线在跑长指令，不是发得出去。

**停手条件**：能说出“它现在偏向计算侧还是访存侧，依据是哪一栏，离峰值大约多少”。

## 第三次：谁在等，具体卡在哪

按固定顺序走，前一步答不出就不要跳到下一步。

1. **`ComputeWorkloadAnalysis`** → `Pipe Utilization (% of elapsed cycles)`：哪条计算管线 active 最高（Tensor / FMA / ALU / LSU…）。
2. **同一 section 的 `Issue Slots Busy`**：发射槽用了多少。管线高、发射槽低，说明多周期指令在跑。
3. **`SchedulerStats`** → `No Eligible`：多大比例的周期找不到可发射的 warp。
4. **`WarpStateStats`** → `Warp State (All Cycles)`：最高的那一类就是等待原因。
5. **`SourceCounters`**：把等待落到具体的 SASS 行或源码行。

| 最高的等待类别 | 通常在等什么 | 常见改法 |
|---|---|---|
| `Long Scoreboard` | L1TEX 处理的内存操作（可能来自 L1、L2 或 DRAM） | 提前加载、预取、增加 stage、提高驻留 warp |
| `Barrier` | 同步：mbarrier、`__syncthreads` | 增加缓冲级数、减少每 tile 同步次数 |
| `MIO Throttle` | 访存指令队列满 | 减少指令数、向量化、换更宽的存取 |
| `Not Selected` | 有就绪 warp 但轮不到 | 通常是好事，说明有并行可发 |
| `Math Pipe Throttle` | 某条计算管线排满 | 换管线、减少不必要的数学 |

**常见误读**

- `Warp State` 的百分比是**每条已发射指令对应的 warp-cycle 占比**，不是 kernel 时间占比。
- 一个 kernel 只应贴一个“主要受限”标签，但标签要由证据链得出，不能由第一份报告的数字直接下结论。

**停手条件**：能写出一句可验证的假设，例如“如果我提前一级加载 K，`Long Scoreboard` 应该下降，`Duration` 应该缩短 X%”。

## GUI 怎么读

三个页面够用，其余都是字典。

| 页面 | 回答什么 | 终端等价 |
|---|---|---|
| Details 顶部 `GPU Speed Of Light` | 算还是搬 | `--section SpeedOfLight` |
| Details 里的 `Memory Workload Analysis` → Memory Chart | 数据怎么流、哪一级没拦住 | `--section MemoryWorkloadAnalysis_Chart` |
| `Source` 页 | 具体哪条指令在等 | `--section SourceCounters` |

### Memory Chart 的五个读法

这张图**从左到右**是数据流向：SM 侧 → L1/TEX → L2 → Device Memory。

1. **先看最右边的设备内存**：箭头颜色最热、最粗的那条，就是当前最接近饱和的路径。
2. **再看 L2 的命中率**：它决定有多少请求继续往下走。命中去 HBM 的比例要和上一步的流量对得上。
3. **看 L1/TEX 的命中率**：0% 说明每次访问都往下送。要分清是“本来就没有复用”，还是用了绕过 L1 的访问方式（TMA、`.cg`、streaming 修饰符）。
4. **比较 shared memory 与 global 的流量**：两者同量级时，SMEM 自己也可能成为瓶颈，下一步查 bank conflict，而不是继续盯着 HBM。
5. **看指令数与请求数是否相等**：一条指令对应一个请求，说明访问是合并的；差很多倍说明访存被打散。

| 图元 | 含义 |
|---|---|
| 绿色方块（Global / Shared / DSMEM） | 指令类型与条数，不是流量 |
| 蓝色方块（L1/TEX、L2、GCC、ICC…） | 存储单元与它的命中率 |
| 箭头 | 数据流量，粗细与流量成正比 |
| 箭头上的 `TB/s`、`M Req` | 该路径的吞吐、请求数 |
| 右侧色条 0–100% | 这条路径占自身峰值的比例：蓝紫偏低，橙黄偏高 |

**三个值得追的信号**

- L1 命中 0% 而 global 请求量大 → 要么无复用，要么绕过了 L1；
- SMEM 流量与 global 同量级 → 查 shared memory 的 bank conflict；
- L2 命中率明显低于理论复用次数 → tile 太小，或调度让相邻 CTA 打了同一份数据。

### 在 GUI 里怎么切

- 左上角选 kernel（一次采集可能有多个 launch）；
- 左侧栏是 section 列表，和终端 `--section` 一一对应；
- 想看逐行，右键某条指标选 “Show in Source”，或直接切到 `Source` 页；
- 报告里的 rule 与 `Est. Speedup` 只是提示，用于排优先级，不是结论。

## 速查表

| 我问的问题 | 打开哪个 section | 先看哪个字段 | 常见误读 |
|---|---|---|---|
| grid 够不够 | `LaunchStats` | `Waves Per SM` | ≈1 不是“刚好”，是“只够一波” |
| 一个 SM 能驻留多少 | `Occupancy` | 最小的 `Block Limit` | 低占用率不等于慢 |
| 算还是搬 | `SpeedOfLight` | Compute / Memory / DRAM | Memory 高 ≠ HBM 满 |
| 哪条管线忙 | `ComputeWorkloadAnalysis` | `Pipe Utilization (elapsed)` | 与 `% of peak instructions` 分母不同 |
| 为什么发不出指令 | `SchedulerStats` | `No Eligible` | 分母只算有 warp 存活的周期 |
| 在等什么 | `WarpStateStats` | 最高的等待类别 | 百分比按每条指令的 warp-cycle 归一化，不是时间 |
| 数据怎么流 | `MemoryWorkloadAnalysis_Chart` | 最热的那条箭头 | 绿色方块是指令数，不是流量 |
| 哪条指令在等 | `SourceCounters` | SASS 行 | 需要编译时带 line info |

## 什么时候停

满足任一条就停手：

- 能写出上面那种“改什么、哪个数会变、变多少”的假设；
- 连续两份报告指向同一处，且已经无法再细分；
- 再往下查需要换一种采集（例如 `SourceCounters` 要重新编译带行号），而当前假设不依赖它。

分析的目的不是把指标看全，而是**得到一个可以被下一次测量否定的判断**。
