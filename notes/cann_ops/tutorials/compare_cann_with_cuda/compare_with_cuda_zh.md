# CANN训练营Ascend C算子开发基础阶段笔记 — 与CUDA的对比学习

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-0f3050406380

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-7c03ca6fc8c1

# 第 1 部分

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-0f3050406380

## 写在前面
由于工期紧张，而且我已经有很多全面和高质量的笔记，我只选择了一些我认为与CUDA密切相关的知识点写在笔记中。

## 基本概念
SIMD
SIMD，即单指令多数据计算：Simple Instruction Multi Data，一条指令可以处理多个数据。

Ascend C的计算API都是SIMD风格的。

### 并行计算
两种常见的方法：SPMD并行和流水线并行

#### SPMD并行计算原理：

1.  启动一组运行相同程序的进程
2.  将待处理的数据进行拆分，并将拆分后的数据分发到不同的片段进行处理。
3.  每个进程在自己的数据分片上执行三个任务

#### 流水线并行：

1.  启动一组进程
2.  对数据进行分段
3.  每个进程处理所有数据切片，并且只对输入数据切片执行一个任务（类似于操作系统中的时间片轮转）

## 与CUDA的对比学习
CUDA架构也支持SIMD操作。在CUDA中，这通常是通过其多线程并行执行模型实现的，其中多个线程可以同时执行相同的指令但处理不同的数据。这在CUDA中被称为warp级并行处理，每个warp包含32个同时执行相同指令的线程。

然而，在讨论CUDA时，应更强调其SIMT特性；
CUDA中的SIMT（单指令，多线程）：

CUDA实际上使用的是SIMT架构，这是一种与SIMD类似但又不同的并行计算模型。在SIMT中，单个指令由多个线程同时执行，每个线程处理不同的数据。这种方法使CUDA能够高效地管理和执行GPU上的大量线程，提供高度的并行性。
在CUDA中，一组线程（通常是32个线程，称为一个warp）同时执行相同的指令序列。虽然每个线程执行相同的指令，但它们可以独立地操作不同的数据元素，从而允许个性化的数据处理。

CUDA中的并行计算方法：
CUDA的并行计算方法，包括SPMD和流水线并行，仍然适用。然而，这些并行计算方法是在SIMT框架下实现的，这意味着它们是通过多个线程而不是仅仅多个数据点来执行的。

## Ascend C编程模型和范式
并行计算架构抽象

### SPMD编程模型简介

#### 多级API封装
1.  计算API，包括标量计算API、向量计算API和矩阵计算API，分别实现了调用标量计算单元、向量计算单元和立方计算单元执行计算的功能。
2.  数据传输API。上述计算API基于Local Memory数据进行计算，因此需要先将数据从Global Memory传输到Local Memory，然后使用计算连接完成计算，最后从Local Memory移出到Global Memory。执行传输过程的接口称为数据传输接口，例如DataCopy接口。
3.  内存管理API，用于分配和管理内存，例如AllocTensor和FreeTensor接口。
4.  任务同步API，用于完成任务间的通信和同步，例如EnQue和DeQue接口。对于这类API，开发者无需关注内部实现逻辑，可以通过简单的API接口完成。

#### 与CUDA的对比学习
CUDA中的计算API：

CUDA提供了各种类型的计算API，包括用于标量、向量和矩阵操作的函数。这些计算通常在CUDA核函数中实现，利用CUDA的多线程能力执行并行计算。
在CUDA中，对应于Ascend C中的标量、向量和立方计算单元，CUDA使用不同类型的内存访问和操作模式，例如共享内存、寄存器和全局内存。

CUDA中的数据处理API：
CUDA中的数据处理主要涉及全局内存（global memory）和本地内存（例如共享内存）之间的数据传输。CUDA提供了各种内存复制函数，例如cudaMemcpy，用于在主机（CPU）和设备（GPU）之间以及设备内不同内存区域之间移动数据。

CUDA中的内存管理API：
CUDA提供了一系列用于内存分配和释放的API，例如cudaMalloc、cudaFree等。这些函数用于在GPU的全局内存中分配和释放空间。

CUDA中的任务同步API：
CUDA中的任务同步主要通过流（streams）和事件（events）来实现。可以使用cudaStreamSynchronize和cudaEventSynchronize等API来实现不同CUDA流中任务的同步。

CUDA还提供了一种队列机制来控制核函数的执行和内存操作，使开发者能够有效地组织和同步GPU上的并行任务。

#### 孪生调试
Ascend C提供了一种调试方法，即在CPU侧创建一个NPU模型并模拟其计算行为来调试业务功能。同一套算子代码可以用于在CPU域调试精度，在NPU域调试性能。
CPU域调试
1.  运行并启用ASSERT，初步拦截算子指令或框架使用错误，例如参数超限和芯片不支持的指令数据地址重叠等。
2.  您可以使用gdb单步调试算子以计算精度，或者直接在代码中编写printf(…)来观察值的输出。
NPU域调试
2.  可以使用工具在真实芯片上获取性能分析数据，以进行精细的性能调优。

### 与CUDA的对比学习
CUDA中的CPU域调试：

CUDA提供了在CPU上进行调试的能力，主要通过NVIDIA的Nsight Eclipse Edition或Visual Studio插件。这些工具允许开发者在CPU上单步调试CUDA代码。
CUDA代码可以在主机（CPU）侧编译和运行，以初步测试算法的正确性。虽然这并不完全等同于在CPU上模拟GPU的行为，但它提供了一种检查和验证CUDA算子的方法。
使用像assert这样的语句可以帮助初步拦截算子指令或框架使用中的错误。开发者还可以使用标准的调试技术，如断点、单步执行和打印语句来调试代码。
CUDA中的NPU/GPU域调试：

CUDA提供了性能调优工具，例如NVIDIA Visual Profiler和Nsight Compute。这些工具允许开发者收集和分析在GPU上执行的CUDA代码的性能数据。
这些工具可以帮助开发者识别性能瓶颈，优化内存访问模式和执行配置等。

## 通用数据定义
### GlobalTensor

[GlobalTensor](./images/)

### LocalTensor
与CUDA的对比学习：
在CUDA中，也存在全局内存和本地内存的概念，但通常以不同的术语出现：

CUDA中的全局内存：
在CUDA中，全局内存是一种可以在所有线程和核函数中访问的内存类型。它类似于Ascend C中的GlobalTensor，用于存储需要在整个CUDA程序中访问的数据。
CUDA提供了cudaMalloc等API来分配全局内存，以及cudaMemcpy在全局内存和主机内存之间复制数据。

CUDA中的共享内存：
CUDA中的共享内存类似于Ascend C的LocalTensor，是GPU上一种更快的内存类型。它仅在单个CUDA块内的所有线程之间共享。共享内存用于存储需要由块内多个线程协同处理的数据。
CUDA核函数可以声明使用共享内存，并通过特定的API加载和存储数据。

对于PPT中的代码片段：
SetGlobalBuffer方法用于设置或复制数据到GlobalTensor中，这在CUDA中可以通过直接访问全局内存指针或使用cudaMemcpy来实现。
GetValue和SetValue方法用于访问和修改LocalTensor的元素，这在CUDA中可以通过声明共享内存数组并直接访问它们来实现。

### 单算子实现
主机侧算子实现：

### Kernel侧算子实现：

### Tiling

Local Memory的存储空间不能完全容纳算子的输入和输出。需要每次移入一部分输入进行计算然后移出，再移入下一部分输入进行计算，直到得到完整的最终结果。这种数据分段分块计算的过程称为Tiling。根据算子的形状等信息，确定数据分割算法相关参数（如每次传输的块大小、总循环次数等）的计算程序，称为Tiling实现。

形状推导

1.  验证算子参数，以实现程序鲁棒性并提高定位效率。
2.  根据算子的输入张量描述、算子逻辑和算子属性，推断算子的输出张量描述，包括张量的形状、数据类型和数据布局格式。这样，可以在算子组合准备阶段为所有张量静态分配内存，以避免动态内存分配带来的开销。

CUDA中的Tiling：

在CUDA中，tiling通常指将数据分解成小块（tiles）以便在GPU上进行高效计算的过程。由于GPU的共享内存比全局内存访问速度更快，这种方法可以减少全局内存访问次数和延迟，从而提高性能。
CUDA开发者需要编写代码来确定每个tile的大小以及如何在核函数内部迭代计算，以确保所有数据都得到处理。这通常涉及计算网格和块的大小，以及可能需要的循环次数。

CUDA中的形状推断：

在CUDA中，形状推断不是一个内置功能，但在TensorFlow和PyTorch等深度学习框架中，形状推断是在框架层面提供的。对于自定义CUDA算子，开发者需要根据输入张量的维度和算子的操作手动计算输出张量的形状。

形状推导有助于在运行核函数之前确定内存分配的大小，并确保输入和输出张量的维度一致，这对于整体内存管理和程序正确性至关重要。

### 算子功能调试

UT测试（单元测试）

测试算子代码的正确性，并验证输入和输出结果与设计的一致性。UT专注于确保算子程序能够正常运行，所选的场景组合应能覆盖算子代码的所有分支（通常覆盖率应达到100%），从而降低算子代码在不同场景下的编译失败率。

ST测试（系统测试）

在将自定义算子部分添加到算子库后，可以通过ST（SystemTest）进行测试，以验证算子功能在真实硬件环境中的正确性。
ST测试的主要功能是：基于算子测试用例定义文件.json生成单个算子om文件；使用AscendCL接口加载并执行单个算子om文件，以验证算子执行结果的正确性。ST测试将覆盖算子实现文件、算子原型定义和算子信息库。它不会测试算子适配插件。

在CUDA中执行UT和ST测试时，还需要考虑GPU的异构计算特性，以及并行计算可能引入的同步和竞争条件问题。调试工具（如CUDA GDB、Nsight Compute）和性能分析工具（如NVIDIA Visual Profiler）在这些测试阶段也非常有用，可以帮助开发者定位问题和优化性能。具体来说，这两种方法只是测试过程，与Ascend C没有本质区别，因此本部分不做比较研究。

# 第 2 部分

## Tiling
Tiling结构定义：用于存储Tiling相关参数。
2. 在主机端使用 `__global__ aicore void add_custom` 函数自定义算子。
3. 在主机端为Tiling数据分配内存，然后将数据从主机复制到设备，并使用acldrtMallocHost和acldrtMemcpy函数执行内存操作。

### 与CUDA的对比学习

Tiling结构定义：

在CUDA中，您可以定义一个C++结构体来存储核函数的执行参数，例如每个tile的大小、迭代次数等。这些参数可以在启动核函数时传递给它。

自定义算子：

在CUDA中，自定义算子通常通过编写CUDA核函数来实现。这些函数在GPU上并行执行，并由执行配置（即线程块的大小和数量）定义。
内存管理：

CUDA中的内存管理涉及主机（CPU）和设备（GPU）之间的内存分配和数据传输。使用cudaMalloc、cudaFree管理设备内存，并使用cudaMemcpy在主机和设备之间传输数据。

对于更大的数据结构，可能需要使用cudaMallocPitch和cudaMemcpy2D来优化内存访问模式并减少碎片。
主机和设备之间的数据传输：

在CUDA中，从主机内存到设备内存（或反之）的数据传输是通过cudaMemcpy函数执行的，它有几个变体，例如cudaMemcpyAsync，可以与CUDA流一起使用以实现异步数据传输。

核函数执行：

在CUDA中，执行核函数需要定义线程网格（grid）和线程块（block）的维度。每个线程块可以被认为是一个“tile”，在执行过程中处理输入数据的子集。
以下是关于如何在CUDA中使用的示例代码：

```cpp
// CUDA 示例代码

// 定义与Tiling相关的配置结构
struct TilingConfig {
    int tileWidth;
    int tileHeight;
    int iterations;
};

// 实现自定义并行计算的CUDA核函数
__global__ void customKernel(float* input, float* output, TilingConfig config) {
    // 计算当前线程的全局索引
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // 简单示例操作：将输入元素加倍
    if(idx < config.tileWidth && idy < config.tileHeight) {
        for(int iter = 0; iter < config.iterations; ++iter) {
            // 这里可以根据实际的Tiling逻辑执行数据处理
            output[idy * config.tileWidth + idx] = 2 * input[idy * config.tileWidth + idx];
        }
    }
}

// 主机代码
int main() {
    TilingConfig config = {32, 32, 100}; // 假设每个tile是32x32，迭代100次
    size_t size = config.tileWidth * config.tileHeight * sizeof(float);
    float *input, *output;

    // 在主机和设备上分配内存
    cudaMallocManaged(&input, size);
    cudaMallocManaged(&output, size);

    // 初始化输入数据
    for(int i = 0; i < config.tileWidth * config.tileHeight; ++i) {
        input[i] = i; // 示例数据
    }

    // 配置执行参数
    dim3 blocks(1, 1); // 使用单个块
    dim3 threads(config.tileWidth, config.tileHeight); // 每个块的大小

    // 启动核函数
    customKernel<<<blocks, threads>>>(input, output, config);

    // 等待GPU完成
    cudaDeviceSynchronize();

    // 释放内存
    cudaFree(input);
    cudaFree(output);

    return 0;
}
```

注意：从以下章节开始，由于概念部分的内容与基础阶段高度相似，因此删除了一些部分，只显示了比较学习的代码部分。

### 动态形状场景的Tiling解析函数

在Ascend C中，CPU模式和NPU模式涉及指针转换。使用宏函数CONVERT_TILING_DATA将_ubuf_ uint8_t*转换为__ubuf_tilingstruct*。CPU模式和NPU模式之间的逻辑差异。使用宏函数INIT_TILING_DATA来区分不同的tiling数据初始化过程。

要在CUDA中实现类似的功能，我们可以使用不同的函数来处理CPU和GPU模式下的数据转换和初始化过程：

```cpp
// 定义Tiling结构以存储Tiling操作的参数
struct TilingData {
    dim3 gridSize;
    dim3 blockSize;
    int tileWidth;
    int tileHeight;
    // 可以添加更多Tiling参数
};

// 用于转换指针的函数
TilingData* convertToTilingData(uint8_t* ptr) {
    // 在CUDA中，您可以直接转换指针类型
    return reinterpret_cast<TilingData*>(ptr);
}

// 初始化TilingData的函数
void initTilingData(TilingData* tilingData, int totalWidth, int totalHeight, int maxTileWidth, int maxTileHeight) {
    // 根据输入和硬件约束计算Tiling参数
    // 这里的逻辑将类似于Ascend C中的宏INIT_TILING_DATA
    tilingData->tileWidth = min(maxTileWidth, totalWidth);
    tilingData->tileHeight = min(maxTileHeight, totalHeight);
    // ... 计算其他参数
}

// 显示如何在CUDA中使用这些函数的示例函数
void exampleUsage(uint8_t* ptr, int totalWidth, int totalHeight) {
    // 转换指针
    TilingData* tilingData = convertToTilingData(ptr);

    // 初始化TilingData
    initTilingData(tilingData, totalWidth, totalHeight, 16, 16); // 假设最大Tile大小为16x16

    // 根据tilingData配置并启动CUDA核函数
    // ...
}
```

### CPU下的算子调试
使用GDB调试：

在Ascend C环境中，您可以使用GDB在CPU模式下调试代码。调试前，需要设置环境变量，然后启动GDB，设置断点，运行程序，查看变量值，继续执行到下一个断点等。
提供了常用的GDB命令，例如run、break、continue、print、list、backtrace、display和quit退出调试。
使用打印信息进行调试：

在Ascend C CPU模式下，建议使用标准的C/C++打印函数，例如printf、std::cout，因为NPU模式可能不支持这些标准输出函数。
与CUDA调试的比较：

使用GDB调试：

在CUDA中，有类似的GDB调试方法，但专门用于CUDA的GDB版本称为cuda-gdb。cuda-gdb允许开发者调试在GPU上运行的CUDA代码。
CUDA调试命令与传统的GDB类似，但也包括一些CUDA特定的命令，例如检查GPU寄存器的状态或在特定的CUDA线程上设置断点。
使用打印信息进行调试：

在CUDA中，您可以在设备代码中使用printf来打印调试信息。从CUDA 5.0开始，可以在设备代码中使用printf，尽管存在一些限制，例如在CUDA核函数中不支持宽字符和浮点格式化。

### NPU下的算子调试
调试输出文件：

在NPU模式下，调试生成的主要输出文件包括*.dump和*.vcd文件，它们记录了执行过程中的详细信息。
日志文件：

对于AI Core，调试信息记录在*_core*_summary_log文件中，波形数据保存在*_core0_wave.vcd文件中。
性能分析：

调试工具可以帮助开发者了解NPU中的模型执行过程和性能瓶颈。通过分析日志和波形文件，可以识别AI Core利用率等关键性能指标。
波形分析工具：

*.vcd文件可以使用专门的波形分析工具进行可视化和分析，为开发者提供执行细节的图形表示，以便于识别和解决问题。

与CUDA的比较：

调试输出：

在CUDA中，调试输出通常不包括波形文件。CUDA调试更多地依赖于cuda-gdb或Nsight等工具来提供代码执行的见解。
性能分析：

CUDA提供了Nsight Compute和Nsight Systems等工具来分析GPU上的核函数性能。这些工具提供了详细的性能指标，如内存访问模式、执行时间和流水线效率。
波形分析：

CUDA通常不提供波形分析工具，因为GPU架构和波形分析在NPU硬件调试中更常见。CUDA的性能分析侧重于通过软件工具优化代码和内存访问模式。
日志文件：

CUDA调试和性能分析信息通常通过控制台输出或可视化界面显示，而不是通过日志文件。

### Ascend C算子交付部分
#### 主机侧
总结：
头文件 (<KERNEL_NAME>_tiling.h)：

该头文件定义了与Tiling相关的数据结构，用于存储和处理Tiling操作所需的参数。
它包含宏定义和函数声明，这些是设置和管理Tiling过程所必需的。

源文件 (<KERNEL_NAME>.cpp)：

源文件包含实现Tiling逻辑的函数，例如如何分割数据以及如何处理不同的数据块。
它还包含形状推导函数，根据算子的输入形状、逻辑和属性确定输出形状。

此外，源文件还定义了算子注册过程，包括输入、输出和属性规范，以及与tiling和形状推导相关的函数。
这些文件构成了算子主机侧代码的基础，确保相应的NPU计算任务可以在CPU上准确设置和执行。

比较CUDA中的类似概念：

CUDA核函数文件：

在CUDA中，算子（或核函数）的实现通常包含在.cu文件中，这类似于Ascend C中的.cpp文件。
与<KERNEL_NAME>_tiling.h类似，CUDA中可能有一个头文件（通常是.cuh或.h）定义了核函数所需的所有数据结构和辅助函数。

CUDA核函数注册和执行：

CUDA没有类似于Ascend C的算子注册机制，因为对CUDA核函数的调用更直接，是通过CUDA运行时API或CUDA驱动API直接从主机代码中调用的。

形状推导不是CUDA的内置功能。它由深度学习框架本身处理，或者需要开发者在主机代码中实现。

Tiling和形状推导：

CUDA中的Tiling策略需要开发者在核函数中实现，并且可能需要在主机代码中进行复杂的计算以确定网格和块的大小。
CUDA还允许通过核函数中的内置变量获取当前线程的索引和维度。这些变量有助于实现Tiling逻辑。

#### Kernel侧
Kernel侧代码示例展示了如何在Ascend平台上使用Tiling技术处理动态形状数据。这里的关键步骤包括获取Tiling数据、初始化计算操作，以及根据Tiling键（TILING_KEY_IS）决定是否执行计算过程。

#### 与CUDA比较
在CUDA中，处理动态形状数据的过程类似，但没有直接的tiling键或宏。您需要在核函数中手动管理数据的分块和处理。示例代码如下：

```cpp
__global__ void myKernel(float* input, float* output, int totalLength, int tileNum) {
    extern __shared__ float tile[]; // 使用共享内存作为tile

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tileSize = totalLength / tileNum; // 假设totalLength可以被tileNum整除
    int tileOffset = blockIdx.x * tileSize;

    // 判断当前线程是否在当前tile范围内
    if (idx < totalLength) {
        // 根据当前块的tile进行处理
        
        tile[threadIdx.x] = input[tileOffset + threadIdx.x];
        __syncthreads(); // 同步当前块的线程

        // 对tile中的数据进行进一步处理
        // 然后写回全局内存
        output[tileOffset + threadIdx.x] = tile[threadIdx.x];
    }
}

// 主机代码
void launchMyKernel(float* input, float* output, int totalLength, int tileNum) {
    int tileSize = totalLength / tileNum; // 计算每个tile的大小
    dim3 blockSize(tileSize); // 假设blockSize可以被tileSize整除
    dim3 gridSize(tileNum);

    // 这里假设每个tile正好由一个块处理，所以共享内存的大小就是一个tile的大小。
    myKernel<<<gridSize, blockSize, tileSize * sizeof(float)>>>(input, output, totalLength, tileNum);
    cudaDeviceSynchronize(); // 等待核函数执行完成
}
```

在这个CUDA示例中，定义了一个核函数myKernel，它使用共享内存来存储每个tile的数据。通过计算tileSize和tileOffset来确定每个线程应该处理多少数据。在主机函数launchMyKernel中，根据总数据长度和tile数量计算网格和块的大小，并启动核函数。

### UT/ST 测试
开发完成后，需要进行测试工作。详情如下：

UT（单元测试）过程：
单元测试是对程序最小可测试部分的测试，通常是单个函数或方法的验证。
单元测试的关键目的是验证该代码片段的逻辑是否按预期工作。
UT测试需要达到尽可能高的代码覆盖率，理想情况下是100%，以确保所有代码路径都得到测试。
ST（系统测试）过程：
系统测试在软件开发过程的后期进行，以验证整个系统是否满足指定要求。
ST测试的重点是确保软件作为一个整体在运行时表现如预期。
在ST测试中，通常使用.json格式的测试用例文件来指导测试过程，并使用专业的测试软件或框架执行。
与CUDA比较

在CUDA中执行单元测试（UT）和系统测试（ST）通常涉及编写特定的测试代码来验证算子的正确性和性能。单元测试通常针对单个功能或特定条件，而系统测试则更全面，考虑到整个系统的行为。

CUDA UT测试：
在CUDA中，单元测试可以使用Google Test等框架来确保单个CUDA核函数的正确性。
CUDA代码的测试可能需要模拟GPU上的数据处理，并验证内存复制和同步操作是否正确执行。

CUDA ST测试：
CUDA应用程序的系统测试可能涉及整个应用程序的编译、链接、运行和输出验证。
系统测试通常涉及运行实际数据集，以验证是否满足性能和准确性要求。
例如，可以使用NVIDIA Nsight Systems进行性能分析，以及使用自动化脚本测试不同的输入条件和工作负载。
下面给出了一个用于UT测试的Google Test的代码部分。

```cpp
// add.cu
__global__ void addKernel(int *c, const int *a, const int *b, size_t n) {
    size_t index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}

// add_test.cu
#include <gtest/gtest.h>
#include "add.cu"

class AddKernelTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化数据并分配内存
        cudaMalloc(&d_a, size * sizeof(int));
        cudaMalloc(&d_b, size * sizeof(int));
        cudaMalloc(&d_c, size * sizeof(int));
        
        // ... 初始化d_a和d_b的数据
    }

    void TearDown() override {
        // 释放内存
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }

    int *d_a = nullptr;
    int *d_b = nullptr;
    int *d_c = nullptr;
    size_t size = 1024;
};

TEST_F(AddKernelTest, CanAddVectors) {
    // 调用CUDA核函数
    addKernel<<<(size + 255) / 256, 256>>>(d_c, d_a, d_b, size);
    
    // 等待CUDA操作完成
    cudaDeviceSynchronize();
    
    // 检查结果（此处简化了检查过程）
    int *h_c = new int[size];
    cudaMemcpy(h_c, d_c, size * sizeof(int), cudaMemcpyDeviceToHost);
    
    for (size_t i = 0; i < size; ++i) {
        ASSERT_EQ(h_c[i], /* 期望值 */);
    }
    
    delete[] h_c;
}
```

#### CUDA系统测试示例
系统测试通常在更高级别上完成，您可能有一个执行完整应用程序流程的测试驱动程序。这类测试往往不是在代码级别完成的，而是在构建或部署过程中执行的：

```
# 系统测试脚本示例 (bash)
#!/bin/bash

# 编译CUDA程序
nvcc -o my_app main.cu

# 运行程序可能涉及多个不同的输入集
./my_app input1.dat
./my_app input2.dat
# ...

# 检查输出文件是否符合预期
# ...

# 报告测试结果
echo "All system tests passed."
```

请注意，在CUDA中执行UT和ST测试时，由于GPU操作通常是异步的，您需要确保在测试期间相关操作已完成。这可以通过调用cudaDeviceSynchronize()来实现，它会等待直到GPU完成所有先前的操作。