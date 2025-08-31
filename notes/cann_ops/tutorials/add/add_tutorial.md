# Add Custom 建议教程
好的，没问题。正如你所说，只看代码示例而没有详细解释，确实很难理解其背后的设计思想。

结合你提供的 `AddCustom` 算子代码，我为你梳理并生成一个简易的 Ascend C 教程，帮助你理解代码中各个部分的作用以及“为什么”要这么设计。

---

## Ascend C 编程入门教程 (基于 `AddCustom` 样例)

Ascend C 是华为昇腾计算架构下的C++编程语言，专门用于在昇腾 AI 处理器上进行高性能计算核（Kernel）的开发。它与NVIDIA的CUDA C/C++类似，都遵循一套**异构计算**模型。

下面我们将通过 `AddCustom` 这个简单的向量加法例子，来剖析 Ascend C 编程的核心概念。

### 1. 核心概念：异构计算与内存层级

在 Ascend C 的世界里，你需要时刻记住两个关键点：

*   **主机端 (Host) vs 设备端 (Device)**:
    *   **Host**: 指的是 CPU，负责常规的逻辑控制，如准备数据、下发计算任务。
    *   **Device**: 指的是昇腾 AI 处理器（我们称之为 NPU），其内部包含强大的计算单元，如 **AI Core**，专门负责大规模的并行计算。
    *   我们的 `add_custom.cpp` 中定义的代码，绝大部分都是在 **Device** 上的 AI Core 中运行的。

*   **内存层级 (Memory Hierarchy)**: 这是性能的关键！
    *   **Global Memory (GM)**: 位于 NPU 板卡上，容量大但速度相对较慢。所有输入输出的原始数据（如 `x`, `y`, `z` 张量）都存放在这里。代码中的 `GM_ADDR` 就代表全局内存地址。
    *   **Local Memory (LM)**: 位于 AI Core 内部，可以理解为它的高速缓存（如 L1 Buffer）。容量很小但速度极快。**AI Core 只能直接对自己 Local Memory 中的数据进行计算**。

> **核心思想**: 为了实现高性能计算，我们必须将数据从慢速的 Global Memory 搬运到快速的 Local Memory，在 Local Memory 中完成计算，再将结果写回到 Global Memory。

### 2. 代码结构解析：一个典型的 Ascend C Kernel

让我们看一下 `add_custom.cpp` 的主体结构。它完美地诠释了上述思想。

```cpp
// 1. Kernel入口函数 (Host与Device的接口)
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, AddCustomTiling tiling)
{
    KernelAdd op;
    op.Init(x, y, z, tiling.totalLength, tiling.tileNum);
    op.Process();
}

// 2. Kernel逻辑实现类
class KernelAdd {
public:
    // 初始化阶段
    __aicore__ inline void Init(...)
    // 执行阶段
    __aicore__ inline void Process()
private:
    // 具体的任务阶段
    __aicore__ inline void CopyIn(...)
    __aicore__ inline void Compute(...)
    __aicore__ inline void CopyOut(...)
    // ...成员变量...
};
```

#### 2.1. Kernel 入口函数 (`add_custom`)

这是整个 Kernel 的入口，由 Host 端在启动计算任务时调用。

*   `extern "C"`: C++关键字，用于告诉编译器使用C语言的函数命名规则，防止名称混淆，确保 Host 能正确找到这个函数。
*   `__global__`: Ascend C 关键字，表明这是一个可以由 Host 调用的全局核函数，是整个并行计算任务的起点。
*   `__aicore__`: Ascend C 关键字，明确指示这个函数将在 Device 端的 AI Core 上执行。
*   **参数**: 它接收来自 Global Memory 的数据指针（`x`, `y`, `z`）和 `AddCustomTiling` 结构体。这个结构体是从 Host 传来的配置信息，告诉 Kernel 如何划分任务。

#### 2.2. `AddCustomTiling` 结构体 (`add_custom_tiling.h`)

```c++
struct AddCustomTiling{
    uint32_t tileNum;
    uint32_t totalLength;
};
```

这个结构体非常简单，但意义重大。它定义了 Host 和 Device 之间的“通信协议”。Host 通过填充这个结构体，告诉 Device 总共有多少数据（`totalLength`），以及打算把这些数据切分成多少块（`tileNum`）来处理。这种数据划分的策略，就叫做 **Tiling**。

### 3. 核心思想：Tiling 与数据并行

为什么需要 Tiling？

因为 Global Memory 中的数据量（例如 `8 * 2048`）远大于 AI Core 的 Local Memory 容量。我们不可能一次性把所有数据都加载进来计算。

**Tiling** 就是将大任务分解为小任务的核心方法。

1.  **数据分块 (Block)**: 首先，整个任务会根据 NPU 上可用的 AI Core 数量进行划分。每个 AI Core 分配到一个数据块（Block）。`AscendC::GetBlockNum()` 和 `AscendC::GetBlockIdx()` 这两个函数就是用来获取总核心（块）数和当前核心（块）的ID。
    ```cpp
    // 每个AI Core负责处理的数据长度
    this->blockLength = totalLength / AscendC::GetBlockNum();
    // 设定每个AI Core要操作的数据的起始地址
    xGm.SetGlobalBuffer((__gm__ half *)x + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
    ```

2.  **数据分片 (Tile)**: 即使是分配给一个 AI Core 的数据块（Block），也可能大于 Local Memory。因此，还需要进一步将这个块切分为更小的片（Tile），一片一片地搬入 Local Memory 进行处理。
    ```cpp
    // tileNum由Host传入，决定一个Block要切成多少片
    this->tileNum = tileNum;
    // 计算每个Tile的长度
    this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
    ```
    `BUFFER_NUM` 在这里是2，代表使用了双缓冲技术，这是下面要讲的流水线优化的关键。

### 4. 核心思想：流水线 (Pipeline) 作业

为了最大化利用 AI Core 的计算能力，我们不希望它在等待数据搬运时处于空闲状态。因此，`add_custom` 样例采用了一个经典的三段式流水线设计：**数据拷入 (CopyIn) -> 计算 (Compute) -> 数据拷出 (CopyOut)**。

这三个阶段可以并行工作，极大地隐藏了数据搬运的延迟。

`KernelAdd::Process` 函数清晰地展示了这个流程：

```cpp
__aicore__ inline void Process()
{
    // 循环处理每一个Tile
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);   // 启动第 i 块数据的拷入
        Compute(i);  // 对第 i-1 块数据进行计算
        CopyOut(i);  // 将第 i-2 块的计算结果拷出
    }
}
```
*（注意：实际并行是由硬件和 `TPipe`/`TQue` 机制保证的，代码的串行书写只是逻辑表达）*

Ascend C 提供了 `TPipe` 和 `TQue` 这两个强大的工具来实现流水线。

*   `AscendC::TPipe pipe;`: 定义一个流水线对象。
*   `AscendC::TQue<...> inQueueX, outQueueZ;`: 定义输入和输出队列。队列是流水线中各个阶段之间交换数据的“传送带”。

#### 4.1. `Init` 初始化

在 `Init` 函数中，我们为流水线准备好内存：
```cpp
// 为输入队列x、y和输出队列z在Local Memory中分配空间
pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
```
`BUFFER_NUM` 为2，意味着每个队列都有两个缓冲区，这就是“双缓冲”。当 `CopyIn` 正在向缓冲区1写入数据时，`Compute`可以同时读取缓冲区0的数据，实现了并行。

#### 4.2. 流水线各阶段详解

*   **`CopyIn(int32_t progress)`: 数据搬入**
    ```cpp
    // 1. 在Local Memory中为x分配一个张量空间（从inQueueX的缓冲区池里拿一个）
    AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    // 2. 将Global Memory中的一小片数据(tileLength)拷贝到刚分配的Local Memory空间
    AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
    // 3. 将填充好数据的xLocal张量放入输入队列，通知Compute阶段“数据准备好了”
    inQueueX.EnQue(xLocal);
    ```

*   **`Compute(int32_t progress)`: 核心计算**
    ```cpp
    // 1. 从输入队列中取出一个已经由CopyIn准备好的Local Tensor
    AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    // ... 对yLocal做同样操作 ...
    // 2. 为输出结果分配一个Local Memory空间
    AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
    // 3. **执行真正的加法计算**，输入输出都位于高速的Local Memory
    AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);
    // 4. 将计算结果zLocal放入输出队列，通知CopyOut阶段“结果算好了”
    outQueueZ.EnQue<half>(zLocal);
    // 5. 释放已使用完的输入Tensor，让缓冲区可以被CopyIn复用
    inQueueX.FreeTensor(xLocal);
    ```

*   **`CopyOut(int32_t progress)`: 结果写回**
    ```cpp
    // 1. 从输出队列中取出一个已经计算好的结果
    AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
    // 2. 将Local Memory中的结果拷贝回Global Memory的指定位置
    AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
    // 3. 释放已写回的输出Tensor，让缓冲区可以被Compute复用
    outQueueZ.FreeTensor(zLocal);
    ```

### 总结

通过这个 `AddCustom` 样例，我们可以总结出编写一个高性能 Ascend C Kernel 的标准流程：

1.  **定义接口**: 使用 `__global__` 和 `__aicore__` 定义一个 C 风格的核函数入口，并设计一个 `Tiling` 结构体用于 Host/Device 通信。
2.  **数据并行划分 (Tiling)**: 在 `Init` 阶段，根据总任务量和硬件核心数，计算出每个核心负责的数据块（Block），并进一步规划如何将块切分成片（Tile）进行处理。
3.  **搭建流水线 (Pipeline)**: 利用 `TPipe` 和 `TQue` 构建 `CopyIn -> Compute -> CopyOut` 的三段式流水线，并为每个阶段的缓冲队列（Queue）在 Local Memory 中分配好空间。
4.  **实现流水线逻辑**:
    *   `CopyIn`: 使用 `DataCopy` 将数据从 GM 搬运到 LM。
    *   `Compute`: 在 LM 中执行核心计算，如 `Add`。
    *   `CopyOut`: 使用 `DataCopy` 将结果从 LM 写回到 GM。
5.  **资源管理**: 在流水线流转过程中，通过 `AllocTensor`、`EnQue`、`DeQue`、`FreeTensor` 来管理 Local Memory 缓冲区的分配、流转和释放。

希望这个分解说明能帮助你更好地理解 Ascend C 的编程思想。这套“Tiling + Pipeline”的模式是 Ascend C 高性能编程的基石。

# Dubble Buffer
问得好！`BUFFER_NUM = 2` 这个参数是 Ascend C 编程中一个非常关键的性能优化点。它直接关联到我们上一节教程中提到的**流水线（Pipeline）效率**。

简单来说，**`BUFFER_NUM = 2` 的作用是实现“双缓冲（Double Buffering）”，这是最大化硬件利用率、隐藏数据搬运延迟的核心技术。**

下面我们来详细拆解它对性能的影响。

### 1. 为什么需要缓冲？回顾流水线

我们知道，AI Core 的工作分为三个阶段：
1.  **CopyIn**: 从 Global Memory (GM) 搬数据到 Local Memory (LM)。
2.  **Compute**: AI Core 在 Local Memory 中进行计算。
3.  **CopyOut**: 将 Local Memory 中的结果搬回到 Global Memory。

如果只有一个缓冲区（`BUFFER_NUM = 1`），那么这三个阶段对于同一个数据块来说，必须串行执行。过程会像这样：

`[为数据块1 CopyIn] -> [为数据块1 Compute] -> [为数据块2 CopyIn] -> [为数据块2 Compute] ...`

你会发现，当 **CopyIn** 模块在工作时，**Compute** 模块是空闲的，反之亦然。AI Core 的计算单元是宝贵的硬件资源，这种空闲状态意味着巨大的性能浪费。

### 2. `BUFFER_NUM = 2`：双缓冲如何工作

设置 `BUFFER_NUM = 2` 后，系统会在 Local Memory 中为每个队列（`inQueueX`, `inQueueY`, `outQueueZ`）开辟**两个**缓冲区。

这使得 `CopyIn` 和 `Compute` 可以并行工作：

*   **时刻 T1**: `CopyIn` 正在将**数据块1**写入**缓冲区A**。
*   **时刻 T2**: `CopyIn` 完成了缓冲区A的写入。它立刻开始将**数据块2**写入**缓冲区B**。与此同时，`Compute` 模块开始读取**缓冲区A**中的**数据块1**进行计算。
*   **时刻 T3**: `CopyIn` 完成了缓冲区B的写入，`Compute` 也完成了对数据块1的计算。此时 `CopyIn` 开始写入**数据块3**到**缓冲区A**（因为A已经空闲），而 `Compute` 则开始读取**缓冲区B**中的**数据块2**进行计算。

这个过程就像一个接力赛，数据搬运和计算单元无缝衔接，互相不等待。

#### 性能影响：

1.  **隐藏数据延迟 (Latency Hiding)**: 这是最核心的优点。从 Global Memory 到 Local Memory 的数据拷贝是需要时间的。通过双缓冲，当计算单元在处理当前数据时，数据拷贝单元已经在预取下一份数据。计算单元处理完后，下一份数据已经“近在咫尺”，无需等待漫长的拷贝过程，从而将拷贝时间“隐藏”在了计算时间之内。

2.  **提升硬件利用率**: 由于计算单元（Compute）和数据搬运单元（CopyIn/CopyOut）能够同时工作，AI Core 的整体利用率被大大提高，从而提升了算子的吞吐率（Throughput）。

### 3. 代码中的体现

我们再来看代码，理解 `BUFFER_NUM` 是如何影响逻辑的：

1.  **定义队列**：
    ```cpp
    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    ```
    这里模板参数中的 `BUFFER_NUM` 直接告诉编译器，这个队列拥有两个缓冲区。

2.  **计算 `tileLength`**：
    ```cpp
    this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
    ```
    `tileLength` 是**单次**拷贝和计算的数据量。因为我们现在有两个缓冲区，为了让两个缓冲区的数据总量加起来等于之前的单缓冲区大小，每个缓冲区的大小就需要减半。所以这里要除以 `BUFFER_NUM`。

3.  **计算 `loopCount`**:
    ```cpp
    int32_t loopCount = this->tileNum * BUFFER_NUM;
    ```
    因为单次处理的数据量 `tileLength` 减半了，所以为了处理完 `blockLength` 的总数据量，循环次数就需要加倍。
    > 总处理量 = `loopCount * tileLength` = `(tileNum * BUFFER_NUM) * (blockLength / tileNum / BUFFER_NUM)` = `blockLength`。
    >
    > 可以看到，总数据量没变，但是处理的“步长”变小了，“步数”变多了，为流水线并行创造了条件。

### 4. 如果 `BUFFER_NUM` 设置为其他值会怎样？

*   **`BUFFER_NUM = 1` (单缓冲)**: 如前所述，流水线会产生大量的“气泡”（即空闲等待），性能会急剧下降。这通常只在调试或逻辑非常简单的场景下使用。

*   **`BUFFER_NUM > 2` (例如3，多重缓冲)**: 在更复杂的流水线中，如果 `CopyIn`, `Compute`, `CopyOut` 三个阶段耗时不均，例如 `Compute` 时间远小于 `CopyIn`，那么使用三重甚至更多缓冲可以进一步平滑数据流，提供更好的性能。但它会占用更多宝贵的 Local Memory 资源。对于 `AddCustom` 这种简单的算子，双缓冲通常已经足够，是性价比最高的选择。

**总结来说，`BUFFER_NUM = 2` 是 Ascend C 中实现高性能计算的基石，它通过双缓冲技术实现了计算和数据准备的并行，最大程度地压榨了硬件性能。**

# tile 参数
当然可以。`totalLength` 和 `tileNum` 是 `AddCustomTiling` 结构体的两个核心字段，它们共同定义了算子在硬件上执行的**“任务划分策略”**，直接决定了算子的性能。

我们可以把 `totalLength` 理解为**“总工作量”**，而 `tileNum` 则是**“如何完成工作的策略”**。

下面我们结合 `pybind11.cpp` (Host端，任务的下发者) 和 `add_custom.cpp` (Device端，任务的执行者) 来详细解释。

---

### 1. `totalLength`：定义总工作量

`totalLength` 非常直观，它代表需要处理的元素总数。

#### 在 `pybind11.cpp` (Host端) 中：

在 `run_add_custom` 函数中，`totalLength` 是根据输入张量 `x` 的形状（shape）动态计算出来的：

```cpp
// pybind11.cpp: L23-L26
uint32_t totalLength = 1;
for (uint32_t size : x.sizes()) {
    totalLength *= size;
}
```

例如，如果输入的张量 `x` 的 shape 是 `[8, 2048]`，那么 `totalLength` 就会被计算为 `8 * 2048 = 16384`。

#### 在 `add_custom.cpp` (Device端) 中：

Kernel 接收到 `totalLength` 后，用它来做**第一次任务划分**：将总工作量平均分配给所有可用的 AI Core。

```cpp
// add_custom.cpp: L18
this->blockLength = totalLength / AscendC::GetBlockNum();
```

*   `AscendC::GetBlockNum()`: 获取本次任务分配到的 AI Core 的总数。
*   `blockLength`: 每个 AI Core 需要处理的数据量。

**对性能的影响**:

*   **基本影响**: `totalLength` 直接决定了计算的总量。**`totalLength` 越大，算子执行的总时间就越长**。这是显而易见的。
*   **数据亲和性与对齐**: 在实际高性能场景中，`totalLength` 的值最好能被 AI Core 数量 (`GetBlockNum()`)、`tileNum` 以及硬件的向量计算单元长度（例如 128 或 256 个元素）整除。如果不能整除，就需要额外的代码来处理“尾巴”数据，这会增加逻辑复杂度并可能略微影响性能。在这个简单的样例中，它假设了数据可以被完美整除。

---

### 2. `tileNum`：定义任务执行的粒度

`tileNum` 是一个**性能调优的关键参数**。它决定了分配给单个 AI Core 的任务 (`blockLength`) 需要被进一步切分成多少个更小的片（Tile）来执行。

#### 在 `pybind11.cpp` 和 `add_custom.cpp` (Host端) 中：

在这个样例中，`tileNum` 的值并不是动态计算的，而是通过一个辅助函数 `GenerateAddCustomTiling` 在 C++ 端硬编码（hardcode）的：

```cpp
// pybind11.cpp: L27
AddCustomTiling* tiling = GenerateAddCustomTiling(totalLength);

// add_custom.cpp: L88
uint32_t tileNum = 8;
```

这里将 `tileNum` 固定为 8。

#### 在 `add_custom.cpp` (Device端) 中：

`tileNum` 直接决定了**单次流水线处理的数据块大小 `tileLength`**：

```cpp
// add_custom.cpp: L19-L20
this->tileNum = tileNum;
this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
```

`tileLength` 就是每次 `CopyIn` -> `Compute` -> `CopyOut` 流水线操作处理的数据量。

**对性能的影响 (核心)**:

`tileNum` 的选择是一个**典型的权衡（Trade-off）**。它不是越大越好，也不是越小越好。

*   **如果 `tileNum` 太小 (例如设为 1)**:
    *   **`tileLength` 会变得很大** (`blockLength / 1 / 2`)。
    *   **优点**: 每次计算的数据块很大，可以充分利用向量计算单元的并行能力。
    *   **缺点**:
        1.  **内存限制**: `tileLength` 可能会超出 AI Core 内部高速缓存 (Local Memory) 的容量，导致程序直接崩溃。这是最主要的硬性约束。
        2.  **流水线效率低**: 因为数据块很大，`CopyIn` 和 `Compute` 的执行时间都会很长。这可能导致流水线的一个阶段成为瓶颈，另一个阶段长时间等待，产生“流水线气泡”，无法有效隐藏数据搬运延迟。

*   **如果 `tileNum` 太大 (例如设为 1024)**:
    *   **`tileLength` 会变得非常小**。
    *   **优点**:
        1.  **内存友好**: 肯定不会超出 Local Memory 的大小。
        2.  **流水线流畅**: 每次处理的数据量很小，`CopyIn` 和 `Compute` 切换得非常快，流水线可以跑得很“平顺”。
    *   **缺点**:
        1.  **开销（Overhead）占比过高**: 每次启动 `DataCopy` 或者 `Add` 计算，本身都有固定的指令开销。如果 `tileLength` 太小（比如只有几个元素），那么这些固定的启动开销占总时间的比例就会变得非常高，真正用于有效数据计算的时间反而很少。这就好像你寄一千封信，每封信只写一个字，贴邮票和写地址的时间远比写信内容的时间要多。
        2.  **向量利用率不足**: 如果 `tileLength` 小于硬件向量单元的长度，那么计算单元就无法“喂饱”，造成算力浪费。

#### 结论：寻找“甜点值”

`tileNum` 的最佳值需要在一个“甜点区（sweet spot）”中寻找。这个值需要保证计算出的 `tileLength`：
1.  **足够小**，能够完全放入 Local Memory。
2.  **足够大**，能够摊平指令开销，并充分利用向量计算单元。
3.  **大小适中**，使得 `CopyIn` 和 `Compute` 的耗时大致相当，让流水线最高效地运转。

在样例中 `tileNum = 8` 是一个经验值，对于 `AddCustom` 这个简单的算子和特定硬件来说，它可能就是一个比较好的“甜点值”。在实际开发复杂算子时，`tileNum` 往往是需要通过性能测试来反复调试和优化的最重要参数之一。