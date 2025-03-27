https://github.com/NVIDIA/cutlass/blob/main/media/docs/cute/00_quickstart.md


# CuTe 入门指南

CuTe 是一组用于定义和操作线程与数据的分层多维布局的 C++ CUDA 模板抽象。CuTe 提供了 `Layout` 和 `Tensor` 对象，这些对象紧凑地封装了数据的类型、形状、内存空间和布局，同时为用户执行复杂的索引计算。这使得程序员能够专注于算法的逻辑描述，而 CuTe 则负责处理机械的簿记工作。借助这些工具，我们可以快速设计、实现和修改所有密集线性代数操作。

CuTe 的核心抽象是分层多维布局，这些布局可以与数据数组组合以表示张量。布局的表示能力强大到足以表示我们实现高效密集线性代数所需的几乎所有内容。布局还可以通过函数组合进行组合和操作，在此基础上，我们构建了大量常见操作，例如分块和分区。

## 系统要求

CuTe 与 CUTLASS 3.x 共享相同的软件要求，包括使用支持 C++17 的 NVCC 主机编译器。

## 知识前提

CuTe 是一个 CUDA C++ 头文件库，需要 C++17（2017 年发布的 C++ 标准版本）。

在本教程中，我们假设读者具备中级 C++ 经验。例如，我们假设读者知道如何阅读和编写模板函数和类，以及如何使用 `auto` 关键字推导函数的返回类型。我们将温和地介绍 C++，并解释一些您可能已经知道的内容。

我们还假设读者具备中级 CUDA 经验。例如，读者必须知道设备代码和主机代码之间的区别，以及如何启动内核。

## 构建测试和示例

CuTe 的测试和示例作为 CUTLASS 正常构建过程的一部分进行构建和运行。


CuTe 的单元测试位于 [`test/unit/cute`](../../../test/unit/cute) 子目录中。
CuTe 的示例位于 [`examples/cute`](../../../examples/cute) 子目录中。

## 库组织

CuTe 是一个仅包含头文件的 C++ 库，因此无需构建源代码。库头文件包含在顶层 [`include/cute`](../../../include/cute) 目录中，库的组件按表示其语义的目录分组。


|    目录    |    内容    |
|--------------------|--------------------|
| [`include/cute`](../../../include/cute) | 顶层中的每个头文件对应于 CuTe 的基本构建块之一，例如 [`Layout`](../../../include/cute/layout.hpp) 和 [`Tensor`](../../../include/cute/tensor.hpp)。 |
| [`include/cute/container`](../../../include/cute/container) | 类似 STL 的对象的实现，例如元组、数组和对齐数组。 |
| [`include/cute/numeric`](../../../include/cute/numeric) | 基本数值数据类型，包括非标准浮点类型、非标准整数类型、复数和整数序列。 |
| [`include/cute/algorithm`](../../../include/cute/algorithm) | 实用算法的实现，例如复制、填充和清除，这些算法在可用时自动利用特定架构的特性。 |
| [`include/cute/arch`](../../../include/cute/arch) | 特定架构的矩阵-矩阵乘法和复制指令的封装。 |
| [`include/cute/atom`](../../../include/cute/atom) | `arch` 中指令的元信息以及分区和分块等实用工具。


## 教程


本目录包含一个以 Markdown 格式编写的 CuTe 教程。文件 [`0x_gemm_tutorial.md`](./0x_gemm_tutorial.md) 解释了如何使用 CuTe 组件实现密集矩阵-矩阵乘法。它提供了 CuTe 的广泛概述，因此是一个很好的起点。


本目录中的其他文件讨论了 CuTe 的特定部分。



+ [`01_layout.md`](./01_layout.md) 描述了 `Layout`，CuTe 的核心抽象。
+ [`02_layout_algebra.md`](./02_layout_algebra.md) 描述了更高级的 `Layout` 操作和 CuTe 布局代数。
+ [`03_tensor.md`](./03_tensor.md) 描述了 `Tensor`，这是一个将 `Layout` 与数据数组组合在一起的多维数组抽象。
+ [`04_algorithms.md`](./04_algorithms.md) 总结了 CuTe 在 `Tensor` 上操作的通用算法。
+ [`0t_mma_atom.md`](./0t_mma_atom.md) 演示了 CuTe 的元信息以及与我们 GPU 的特定架构矩阵乘法累加（MMA）指令的接口。
+ [`0x_gemm_tutorial.md`](./0x_gemm_tutorial.md) 逐步介绍了如何使用 CuTe 从头开始构建 GEMM。
+ [`0y_predication.md`](./0y_predication.md) 解释了如果分块不能均匀地适应矩阵时该怎么办。
+ [`0z_tma_tensors.md`](./0z_tma_tensors.md) 解释了 CuTe 用于支持 TMA 加载和存储的高级 `Tensor` 类型。



## 快速提示



### 如何在主机或设备上打印 CuTe 对象？



`cute::print` 函数为几乎所有 CuTe 类型提供了重载，包括指针、整数、步幅、形状、布局和张量。当有疑问时，尝试在其上调用 `print`。



CuTe 的打印函数在主机或设备上都可以工作。请注意，在设备上打印是昂贵的。即使只是在设备上保留打印代码，即使它从未被调用（例如，在运行时未执行的 `if` 分支中打印），也可能会生成较慢的代码。因此，在调试后务必删除在设备上打印的代码。



您可能还希望只在每个线程块的线程 0 或网格的线程块 0 上打印。`thread0()` 函数仅在内核的全局线程 0（即线程块 0 的线程 0）上返回 `true`。一个常见的习惯用法是仅在全局线程 0 上打印 CuTe 对象。



```c++
if (thread0()) {
 print(some_cute_object);
}
```



某些算法依赖于某些线程或线程块，因此您可能需要在非零的线程或线程块上打印。头文件 [`cute/util/debug.hpp`](../../../include/cute/util/debug.hpp) 中包含函数 `bool thread(int tid, int bid)`，该函数在运行在线程 `tid` 和线程块 `bid` 上时返回 `true`。



#### 其他输出格式
一些 CuTe 类型具有使用不同输出格式的特殊打印函数。

`cute::print_layout` 函数将以纯文本表格的形式显示任何秩为 2 的布局。这对于可视化从坐标到索引的映射非常有用。
`cute::print_tensor` 函数将以纯文本多维表格的形式显示任何秩为 1、2、3 或 4 的张量。张量的值将被打印出来，因此您可以在复制后验证数据块是否符合预期。
`cute::print_latex` 函数将打印 LaTeX 命令，您可以使用这些命令通过 `pdflatex` 构建格式良好且带颜色的表格。这对于 `Layout`、`TiledCopy` 和 `TiledMMA` 非常有用，可以帮助您了解 CuTe 中的布局模式和分区模式。

