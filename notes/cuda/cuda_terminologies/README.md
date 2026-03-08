按字母排序（不计下划线等符号）。
定义；使用案例；必要时截图。

## extern `__shared__`

ref:
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#shared-memory-variable-declarations

## expf & __expf

CUDA支持expf以及其他数学函数，但在CUDA中有几个需要注意的点：

1. **CUDA特有的快速数学函数**：
   - CUDA提供了`__expf()`这样的内部函数，它比标准的`expf()`更快但精度略低

2. **数学函数的变体**：
   - 标准精度：`expf()` (单精度浮点)
   - 快速版本：`__expf()` (更快但精度略低)
   - 双精度：`exp()` (双精度浮点)
3. **性能差异**：
   - `__expf()` 通常比 `expf()` 快2-3倍
   - 但精度会略低（通常在单精度浮点数的可接受范围内）
   - 对于softmax这样的操作，使用`__expf()`是常见的优化手段
4. **使用建议**：
   - 如果应用对精度要求不是特别高（如深度学习），优先使用 `__expf()`
   - 如果需要更高的精度，使用标准的 `expf()`
   - 对于双精度计算，使用 `exp()`


## float4

ref:
https://forums.developer.nvidia.com/t/the-float-and-float4-types-in-cuda/65061

cuda编程中，转为float4是什么？ - 有了琦琦的棍子的回答 - 知乎
https://www.zhihu.com/question/574968879/answer/3005751704

## lane
> Threads within a warp are referred to as lanes, and may have an index between 0 and warpSize-1 (inclusive)

ref: 
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#warp-shuffle-functions

## pragma unroll

默认情况下，编译器会展开具有已知循环次数的小型循环。然而，可以使用 #pragma unroll 指令来控制任何给定循环的展开。此指令必须直接放置在循环前，并且仅适用于该循环。它后面可以选择性地跟随一个整数常量表达式（ICE）。如果缺少整数常量表达式，且循环的执行次数是常量，则该循环将被完全展开。如果整数常量表达式的值为1，编译器将不会展开该循环。如果整数常量表达式的计算结果是非正整数或大于 int 数据类型可表示的最大值的整数，则该 pragma 指令将被忽略。

**Integral Constant Expression (ICE)**
> Integral Constant Expression (ICE)，即整数常量表达式，是一种在编译期就能确定其值的表达式。这种表达式仅包含整型常量、枚举常量、`sizeof` 表达式（结果为整数类型）以及其他一些在编译时就能计算出具体数值的元素。ICE 不允许包含变量或任何运行时才能确定值的成分。在C和C++编程语言中，整数常量表达式主要用于需要编译时常量的地方，比如数组大小的定义、枚举成员的初始化、`case` 标签以及用于控制编译器优化行为如循环展开的指令（例如 `#pragma unroll` 后跟随的可选参数）等场景。对于 `#pragma unroll` 指令来说，当你提供一个 ICE 作为参数时，它告诉编译器应该将循环展开多少次。如果这个表达式的值是1，则表示不要展开该循环；如果是一个大于1的值，则指定要展开的具体次数；如果没有提供 ICE 并且循环的执行次数是常量，那么编译器会尝试完全展开这个循环。然而，如果提供的 ICE 是非正整数或者超出了 `int` 类型能够表示的最大范围，那么这个 `#pragma unroll` 指令将会被忽略。

ref:
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#pragma-unroll

## `__restrict__`

ref:
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#restrict

## `__shfl*`
ref:
https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#warp-shuffle-functions

`__shfl_sync()` 内置函数允许在不使用共享内存的情况下，在同一个warp内的线程之间交换变量。这种交换对于warp内所有活跃的、并在掩码中被命名的线程同时发生，根据数据类型的不同，每个线程可以移动4或8字节的数据。

warp内的线程被称为通道（lanes），它们的索引范围是从0到warpSize-1（闭区间）。支持四种源通道寻址模式：

- `__shfl_sync()`：直接从指定通道复制
- `__shfl_up_sync()`：从相对于调用者具有较低lane ID的通道复制
- `__shfl_down_sync()`：从相对于调用者具有较高lane ID的通道复制
- `__shfl_xor_sync()`：根据自身lane ID与指定值的按位异或结果选择复制的通道

线程只能读取那些积极参与`__shfl_sync()`命令的其他线程的数据。如果目标线程未激活，则获取的值是未定义的。

所有的`__shfl_sync()`内置函数都有一个可选的width参数，它会改变该内置函数的行为。这个width值必须是[1, warpSize]范围内2的幂（即1, 2, 4, 8, 16或32）。其他值的结果是未定义的。

- `__shfl_sync()` 返回由srcLane给出ID的那个线程持有的var值。如果width小于warpSize，则warp的每个子段表现为独立实体，逻辑通道ID起始于0。如果srcLane超出[0:width-1]范围，返回的值对应于srcLane模width的var值（即在同一子段内）。
  
- `__shfl_up_sync()` 通过从调用者的通道ID减去delta来计算源通道ID。然后返回相应通道ID所持的var值：实际上，这就相当于将var沿着warp向上移动了delta个通道。如果width小于warpSize，则每个warp子段都作为独立实体行为，逻辑通道ID从0开始。源通道索引不会围绕width值循环，因此实际上较低的delta通道保持不变。
  
- `__shfl_down_sync()` 通过向调用者的通道ID添加delta来计算源通道ID。返回相应通道ID所持的var值：这实际上等效于将var沿warp向下移动了delta个通道。如果width小于warpSize，则每个warp子段都作为独立实体行为，逻辑通道ID从0开始。和`__shfl_up_sync()`一样，源通道ID不会绕过width值，因此较高的delta通道保持不变。
  
- `__shfl_xor_sync()` 通过对调用者通道ID与laneMask进行按位异或操作来计算源通道ID。返回相应通道ID所持的var值。如果width小于warpSize，则每组连续的width个线程能够访问来自前面组的元素，但如果试图访问后续组的元素，则返回其自身的var值。此模式实现了类似树形归约和广播中使用的蝶形(butterfly)寻址模式。

新的带有_sync后缀的shuffle内置函数接收一个指示参与调用的线程的掩码。掩码中代表线程的通道ID的每一位都必须为那些参与的线程设置，以确保在硬件执行内置函数之前这些线程正确汇聚。每个调用线程在其掩码中的位必须被设置，并且掩码中所有未退出的线程必须执行相同的内置函数并使用相同的掩码，否则结果是未定义的。

这些内置函数并不意味着内存屏障，也不保证任何内存顺序。

**butterfly addressing pattern**
通义APP的回答：
> 蝶形寻址模式（butterfly addressing pattern）是一种特定的数据访问和处理模式，常用于并行计算和高效算法实现中，特别是在执行如快速傅里叶变换（FFT）、树形归约（tree reduction）以及广播操作时。这种模式的名字来源于其在数据交换过程中形成的图形结构与蝴蝶翅膀的相似性。在蝶形寻址模式中，数据元素按照一定的规则进行配对和交换。具体来说，在每一步迭代中，每个元素会根据其当前索引和一个步长值或掩码来确定与其配对的另一个元素，并进行数据交换或合并操作。随着迭代过程的发展，这些配对关系形成了类似蝴蝶翅膀的交叉图案，因此得名“蝶形”。以CUDA编程中的`__shfl_xor_sync()`函数为例，该函数可以通过指定laneMask来进行按位异或操作，从而确定源通道ID，实现了类似于蝶形寻址的数据交换模式。这种方式非常适合于实现并行前缀和（parallel prefix sum）、树形归约等需要层次化、并行化数据交换和处理的算法。通过蝶形寻址模式，可以在保持高性能的同时简化复杂算法的实现过程。

## thread divergence

GPU 硬件层次和调度方式 - Captain Jack的文章 - 知乎
https://zhuanlan.zhihu.com/p/337947104

> 由于 warp 内是完全一致的指令，所以如果 warp 里面有 if A else B 的分支会顺序执行（所有需要执行 A 内容的线程完成指令后，再跑需要执行 B 相关的指令，最后再执行后续的指令）。如果一个 warp 中实际 if else 的分叉比较多的话，就需要增加调度，增加等待概率（极限情况是 32 threads 的逻辑路径全不一样，那么在 warp 级别上来看就会有 32 倍的性能丢失）。

https://www.cnblogs.com/hellobb/p/10695915.html

> 因为一个warp中的所有线程在执行到if语句时，就会出现分裂，如果大家都是执行的相同的分支，那也没什么，但但凡有一个线程执行另一个分支，那么整个warp会把两个分支都执行一遍，然后每个线程扔掉它们各自不需要的结果，这种现象称为thread divergence