【CUDA编程概念】一、什么是bank conflict？ - likewind1993的文章 - 知乎
https://zhuanlan.zhihu.com/p/659142274

# 【CUDA编程概念】一、什么是bank conflict？

## 前言
搜了不少答案，大多是在避免Bank Conflict，很难找到一个关于Bank Conflict的详细定义，这里找了些资料来尝试解释下（可能理解也有偏差，欢迎指出）。

## 一、基础概念
先简单复习下相关概念

**GPU调度执行流程**：
+ SM调度单位为一个warp（一个warp内32个Thread）
+ shared_memory 可以 被一个warp中的所有（32个）线程进行访问

**GPU中的Shared Memory**：

先看段[cuda-c-programming-guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html?highlight=bank#shared-memory-5-x)中关于shared memory及bank的介绍：
> Shared memory has 32 banks that are organized such that successive 32-bit words map to successive banks. Each bank has a bandwidth of 32 bits per clock cycle.

即：
+ shared_memory 映射到大小相等的32个Bank上，Bank的数据读取带宽为32bit / cycle；

**Shared Memory到Bank的映射方式**：

连续映射（即原文的 successive 32-bit words map to successive banks），按4Byte或者8Byte映射到同一个Bank，可通过`cudaDeviceSetSharedMemConfig`配置（`cudaSharedMemBankSizeFourByte` 或者 `cudaSharedMemBankSizeEightByte`），也可以通过`cudaDeviceGetSharedMemConfig`返回当前配置。

PS：这里BankSize并不是指某个Bank的实际大小，指的是连续BankSize数据映射到同一个Bank上。

举例：对shared memory访问addr的逻辑地址，实际映射到BankIndex为：
```
BankIndex = (addr / banksize) % bankNum(32)
```
所以，Bank中的数据是分层组织的，借用[CUDA Shared Memory](https://www.cnblogs.com/1024incn/p/4605502.html)这篇博客中的图来做个示意（图中BankSize = 4Byte），在这种情况下，Bank0的实际大小是 4Byte * 层数

![bank](./imgs/v2-7cb74504a5c7b81130bc6ad4d562220c_1440w.jpg)

关于访问shared memory中Bank的介绍，[《Using Shared Memory in CUDA C/C++》](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)里还有一段：
> To achieve high memory bandwidth for concurrent accesses, shared memory is divided into equally sized memory modules (banks) that can be accessed simultaneously. Therefore, any memory load or store of n addresses that spans b distinct memory banks can be serviced simultaneously, yielding an effective bandwidth that is b times as high as the bandwidth of a single bank. 为了在并发访问时实现高内存带宽，共享内存被划分为大小相等的内存模块（称为存储体，banks），这些模块可以同时被访问。因此，任何涉及 n 个地址的内存加载或存储操作，如果跨越了 b 个不同的存储体，则可以同时进行服务，从而实现的带宽是单个存储体带宽的 b 倍。

有了上述的背景概念后，我们可以对读写过程先算下理论时间复杂度：

假设读写shared memory次数为 N， 一次读写的时间复杂度为 O(1)，那么读写 N，次所需时间复杂度为 O(N)。

假设shared_memory被分成 B 块Bank，并且可以被进行同时访问，那么理想情况下，读写 N 次所需的时间复杂度为 O(N/B)。

## 二、Bank Conflict
这里先贴张图，来自cuda-c-programming-guide，下图中左边没有Bank Conflict ； 中间存在Bank Conflict，称为2-way Bank Conflict；右边没有Bank Conflict。
![bank conflict](./imgs/v2-bda838be655464250983e4b723c2f1be_1440w.jpg)

这里有个问题，当不同线程读写同一个Bank中的数据时，会发生什么？

回到《Using Shared Memory in CUDA C/C++》：
> However, if multiple threads’ requested addresses map to the same memory bank, the accesses are serialized. The hardware splits a conflicting memory request into as many separate conflict-free requests as necessary, decreasing the effective bandwidth by a factor equal to the number of colliding memory requests. An exception is the case where all threads in a warp address the same shared memory address, resulting in a broadcast. Devices of compute capability 2.0 and higher have the additional ability to multicast shared memory accesses, meaning that multiple accesses to the same location by any number of threads within a warp are served simultaneously. 然而，如果多个线程请求的地址映射到同一个存储体（memory bank），这些访问会被串行化。硬件会将发生冲突的内存请求拆分为尽可能多的无冲突请求，这会导致有效带宽降低，降低的比例等于发生冲突的内存请求数量。一个例外情况是，当一个线程束（warp）中的所有线程都访问同一个共享内存地址时，会导致广播（broadcast）。计算能力为 2.0 或更高的设备还具有额外的多播（multicast）共享内存访问能力，这意味着在一个线程束中，任意数量的线程对同一位置的多次访问可以同时被处理。

上面主要有两点：

1. 当多个线程读写同一个Bank中的数据时，会由硬件把内存读写请求，拆分成 conflict-free requests，进行顺序读写。
2. 例外情况，当一个warp中的所有线程读写同一个地址时，会触发broadcast机制，此时不会退化成顺序读写。

注：上面提到触发broadcast机制的条件是all threads acess same address，但在翻阅cuda-c-programming-guide以及最新版本的[NVProfGuide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)时，发现只要是多个thread 读写就会触发broadcast（不需要All）

另外关于读写同一地址时的行为，在NVProfGuide里，给出了更明确的流程：

> When multiple threads make the same read access, one thread receives the data and then broadcasts it to the other threads. When multiple threads write to the same location, only one thread succeeds in the write; which thread that succeeds is undefined. 当多个线程进行相同的读取访问时，其中一个线程会接收数据，然后将其广播给其他线程。而当多个线程写入同一位置时，只有一个线程的写入会成功；具体哪个线程成功是未定义的。

即，
+ 多个线程读同一个数据时，仅有一个线程读，然后broadcast到其他线程；
+ 多个线程写同一个数据时，仅会有一个线程写成功（不过这里没有提及是否会将写操作执行多次（即a. 多个线程写入，最后一个线程随机写完; or b. 随机挑选一个线程执行写入），具体流程存疑）。

如cuda-c-programming-guide 中给了BroadCast示意图：
+ 左边模拟随机访问
+ 中间Thread 3,4,6,7,9访问Bank5中同一个地址
+ 右边多个Thread访问 Bank12, Bank20 触发广播机制

![bank conflict](./imgs/v2-58cf88e53e0c0501b51d320ddc1927a1_1440w.jpg)

依据Bank Conflict的定义以及BroadCast的触发条件来看，该图中的左/中/右三种访问形式，均没有“Bank Conflict”情况。

所以，这里用一句话解释什么是Bank Conflict：

在访问shared memory时，因多个线程读写同一个Bank中的不同数据地址时，导致shared memory**并发读写**退化成**顺序读写**的现象叫做Bank Conflict；

特别地，当同一个Bank的内存访问请求数为 M 时，叫做M-way Bank Conflict；

回到开始读写N次的理论时间复杂度 O(N/B)， 我们可以看到，当存在M-way Bank Conflict时，时间复杂度变成 O(M * N / B)（退化了M倍）。

## 三、如何发现存在Bank Conflict？
关于检测 Bank Conflict ， 目前NVProf工具已经可以检测出某段Kernel函数存在Bank Conflict）
```
Updates in 2023.2
...
Added support for rules to highlight individual source lines. Lines with global/local memory access with high excessive sector counts and shared accesses with many bank conflicts are automatically detected and highlighted.
...
```
另关于如何避免Bank Conflict的解法（如在CUDA Best Practices里提到的增加Padding等）

## 参考资料
感兴趣的读者，可以参考下其他人对bank conflict的定义：

stackoverflow：[什么是bank conflict？](https://stackoverflow.com/questions/3841877/what-is-a-bank-conflict-doing-cuda-opencl-programming)

### wiki: [什么是Mmeory bank](https://en.wikipedia.org/wiki/Memory_bank)

A memory bank is a logical unit of storage in electronics, which is hardware-dependent. In a computer, the memory bank may be determined by the memory controller along with physical organization of the hardware memory slots. In a typical synchronous dynamic random-access memory (SDRAM) or double data rate SDRAM (DDR SDRAM), a bank consists of multiple rows and columns of storage units, and is usually spread out across several chips. In a single read or write operation, only one bank is accessed, therefore the number of bits in a column or a row, per bank and per chip, equals the memory bus width in bits (single channel). The size of a bank is further determined by the number of bits in a column and a row, per chip, multiplied by the number of chips in a bank.

存储体（memory bank）是电子学中存储的逻辑单元，其具体实现依赖于硬件。在计算机中，存储体可能由内存控制器以及硬件内存插槽的物理组织方式决定。在典型的同步动态随机存取存储器（SDRAM）或双倍数据速率同步动态随机存取存储器（DDR SDRAM）中，一个存储体由多行多列的存储单元组成，并且通常分布于多个芯片上。在单次读取或写入操作中，只有一个存储体被访问，因此每个存储体和每个芯片中，一列或一行的位数等于内存总线宽度（以位为单位，单通道）。存储体的大小进一步由每芯片的列位数和行位数与该存储体中芯片数量的乘积决定。

Some computers have several identical memory banks of RAM, and use bank switching to switch between them. Harvard architecture computers have (at least) two very different banks of memory, one for program storage and another for data storage.

一些计算机具有多个相同的 RAM 存储体，并通过存储体切换（bank switching）在它们之间进行切换。哈佛架构（Harvard architecture）计算机至少拥有两个截然不同的存储体，一个用于程序存储，另一个用于数据存储。