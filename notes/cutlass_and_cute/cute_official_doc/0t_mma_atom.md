https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/cute/0t_mma_atom.md

# CuTe 对矩阵乘法累加指令的支持

在本文件中，我们将详细解释 CuTe 如何支持我们 GPU 的矩阵乘法累加（MMA）硬件指令。

MMA 是特定于架构的。不同代的 GPU 架构引入了不同的 MMA 指令集。然而，CuTe 的特性（如 `Layout`）使得可以在通用的 CUDA C++ 代码中使用 MMA。我们通过多个步骤来实现这一点。

1. 我们将每个 MMA 的 PTX 指令封装在一个“Operation”结构体中。
2. 对于每个 Operation 结构体，我们定义一个“Traits”结构体，该结构体定义了使用该 Operation 所需的所有元信息。
3. 结合上述内容，“Atom”是 PTX Operation 结构体与元信息 Traits 结构体的组合，并提供了为该 Operation 构建 `cute::Tensor` “片段”的方法，以及在现有 `cute::Tensor` 上使用该 Operation 的方法。
4. 结合多个 Atom，“TiledMMA”提供了通过创建 Atom 的布局和交错来构建更复杂分区模式的工具。

## CuTe MMA Atoms

CuTe 将每个 MMA 暴露给通用的 CUDA C++ 代码，作为一对结构体：一个“Operation”结构体和一个以 Operation 结构体类型为模板的 `MMA_Traits` 结构体。


“Operation”结构体暴露了该特定操作的 PTX 指令。它定义了它期望的参数和接口。Operation 结构体具有最小的软件依赖——它们不使用布局、张量或非标准数值数据类型——并且仅描述指令的物理输入和输出。不同的结构体具有不同的名称，描述 MMA 指令的功能。我们将在下面解释命名方案。

相应的 `MMA_Traits` 结构体特化定义了关于 Operation 的元信息，例如逻辑计算类型、操作的逻辑形状以及操作中线程和值的 `Layout`。`MMA_Traits` 结构体将 Operation 作为模板参数。CuTe 为它支持的每个 Operation 类型特化了 `MMA_Traits`。

这两个类型一起构成了一个“Atom”，它将线程和数据布局的复杂性从 PTX 指令的调用点解耦。Atom 的 Traits 结构体暴露了与单个 MMA 操作相关的信息，无论它操作的粒度如何。

CuTe MMA atoms 暴露了单个 MMA 操作的语义。无论 MMA 在硬件层面的操作如何，这都是正确的。CuTe 支持在各种硬件层面操作的 MMA atoms，包括

+ 单个线程（例如，融合乘法加法（FMA）指令）；
+ 四对(quadpair)（Volta架构）；
+ 单个 warp（Ampere架构）；以及
+ warpgroup（Hopper架构）。

### Operation 结构体

#### 文件位置

CuTe 在 [`include/cute/arch`](../../../include/cute/arch) 目录中提供其 Operation 结构体，文件名为以 `mma` 开头的头文件。

#### Operation 结构体的名称

CuTe Operation 结构体的名称主要编码了它封装的 PTX 指令。这些名称通常包括

+ 它首次支持的架构，
+ 它接受的 M、N 和 K 维度，
+ 它接受的类型，以及
+ A 和 B 输入的排列。

例如，下面的 Volta 部分将引用在 [`include/cute/arch/mma_sm70.hpp`](../../../include/cute/arch/mma_sm70.hpp) 中定义的 `SM70_8x8x4_F32F16F16F32_NT` Operation 结构体。



+ “SM70” 指的是 Volta。
+ “8x8x4” 指的是 M = 8、N = 8 和 K = 4，即四对执行的 MMA 操作的维度（见下文）。这在 PTX 中反映为 `.m8n8k4.`。
+ “F32F16F16F32” 指的是四个矩阵操作数 A、B、C 和 D 的元素类型。MMA 计算 D = C + A * B，因此我们从左到右读取类型：D 是 F32（`float`），A 是 F16（half），B 是 F16（half），C 是 F32（`float`）。这在 PTX 指令名称中反映为 `.f32.f16.f16.f32`。
+ “NT” 意味着 PTX 指令设计为输入 A 为 M-major（未转置，列优先），输入 B 为 N-major（转置，行优先）。这在 PTX 指令名称中反映为 `.col.row.`。

#### 内容

一个 Operation 结构体包含以下成员。

##### 类型别名（Type aliases）

一个 Operation 结构体有四个公共类型别名：`DRegisters`、`ARegisters`、`BRegisters` 和 `CRegisters`。例如，在 [`include/cute/arch/mma_sm70.hpp`](../../../include/cute/arch/mma_sm70.hpp) 中定义的 `SM70_8x8x4_F32F16F16F32_NT` Operation 结构体定义如下。

```c++
using DRegisters = float[8];
using ARegisters = uint32_t[2];
using BRegisters = uint32_t[2];
using CRegisters = float[8];
```

这显示了每个线程为矩阵 A、B、C 和 D 传递给 PTX 指令的值的数量。对于这个 Operation，每个线程为 C 和 D 传递 8 个 F32 值（因此是 `float[8]`），为 A 和 B 传递 4 个 F16 值（因此是 `uint32_t[2]`；指令将两个 16 位的 F16 值打包在两个 32 位的 `uint32_t` 值中）。



##### `fma` 静态成员设备函数

一个 Operation 结构体定义了一个公共的 `static void fma` 函数。它用 `CUTE_HOST_DEVICE` 宏标记，该宏添加了 `__host__ __device__` 注解。不同的 Operation 根据 PTX MMA 指令定义了 `fma` 接受不同数量的参数。实现通过宏保护 PTX 指令的使用，并在未定义宏时调用 `fma` 时触发 `assert`。这确保了在 Atom 中使用此 Operation 的测试和示例仍然可以编译，即使 PTX 指令不可用。


### Traits

#### 文件位置

CuTe 在 [`include/cute/atom`](../../../include/cute/atom) 目录中提供其 Traits 结构体，文件名为以 `mma_traits` 开头的头文件。


#### 内容

一个 `MMA_Traits` 特化定义了以下公共类型别名。

+ `ValTypeD`: D 矩阵的逻辑计算类型
+ `ValTypeA`: A 矩阵的逻辑计算类型
+ `ValTypeB`: B 矩阵的逻辑计算类型
+ `ValTypeC`: C 矩阵的逻辑计算类型
+ `Shape_MNK`: MMA 操作的逻辑 MxNxK 形状
+ `ThrID`: 单个 MMA 操作内的逻辑线程映射（指定线程、四对、warp 或 warpgroup 视图）
+ `ALayout`: (线程, 值) 对到 MxK A 矩阵坐标的映射
+ `BLayout`: (线程, 值) 对到 NxK B 矩阵坐标的映射
+ `CLayout`: (线程, 值) 对到 MxN C 矩阵坐标的映射


#### 示例

为 `SM70_8x8x4_F32F16F16F32_NT` Operation 特化的 `MMA_Traits` 位于头文件 [`include/cute/atom/mma_traits_sm70.hpp`](../../../include/cute/atom/mma_traits_sm70.hpp) 中。它看起来像这样。

```c++
template <>
struct MMA_Traits<SM70_8x8x4_F32F16F16F32_NT>
{
  using ValTypeD = float;
  using ValTypeA = half_t;
  using ValTypeB = half_t;
  using ValTypeC = float;

  using Shape_MNK = Shape<_8,_8,_4>;
  using ThrID   = SM70_QuadPair;
  using ALayout = SM70_8x4_Col;
  using BLayout = SM70_8x4_Col;
  using CLayout = SM70_8x8_32b;
};
```

下一节将详细解释这些类型别名。

## Volta

本节及后续章节展示了如何构建 MMA atoms 的示例。我们不会尝试为所有 GPU 架构和 MMA 解释这一过程，而是通过选定的示例来说明开发新 atoms 的过程。


Volta 架构实现了一个 HMMA 指令，其中一组称为四对（quadpair，QP）的 8 个线程协作共享数据并执行 8x8x4（fp32 或 fp16）矩阵乘法累加。（由于一个 warp 有 32 个线程，它将跨 4 个 QP 执行 MMA，分块大小为 16x16x4）。

我们首先看看如何将 HMMA 指令的线程和数据分区的 ISA 语义编码到 Traits 结构体中。HMMA NT 指令的线程-数据布局如下：

<p align="center">

 <img src="./images/HMMA.8x8x4.NT.png" alt="HMMA.8x8x4.NT.png" height="400"/>

</p>


### 类型



上述 HMMA NT 使用的类型如下：



```cpp
 using ValTypeD = float;
 using ValTypeA = half_t;
 using ValTypeB = half_t;
 using ValTypeC = float;
```

`MMA_Traits` 的其余部分将以这些类型为单位进行描述。

### 形状

上述 HMMA NT 的形状为 8x8x4：

```cpp
 // MMA 的逻辑形状
 using Shape_MNK = Shape <_8,_8,_4>;
```

### 线程 ID

如果 warp 中的 32 个线程通过 [0 ... 31] 进行逻辑索引，那么上述图像包含线程 [0,1,2,3]U[16,17,18,19]。这些线程组成了第 0 个四对。我们可以编写一个线程映射，将 MMA 的 8 个逻辑线程 ID [0,1,2,3,4,5,6,7] 映射到 warp 的四对线程索引 [0,1,2,3]U[16,17,18,19]。该布局函数有 4 个元素，步幅为 1，其中 2 个元素的步幅为 16。基于此，我们编写一个表示四对的布局：

```cpp
  // Mapping from (logical thread id) -> (thread idx)
  using ThrID = Layout<Shape <_4, _2>,
                       Stride<_1,_16>>;
```

再次说明，此布局函数将 MMA 操作的逻辑线程 ID [0,8) 映射到 warp 的四对线程索引 [0,4)U[16,20)。

### 累加器映射

让我们仔细看看 QP 内的 8 个线程如何映射到 A、B 和 C 矩阵。对于 C 和 D 矩阵，上述图像在下面进一步分解。左侧显示了整个 QP 级别的视图，右侧仅显示了线程 0 拥有的值。

<p align="center">

 <img src="../../images/cute/HMMA.8x8x4.quadpair.C.png" alt="HMMA.8x8x4.quadpair.C.png" height="400"/>

</p>



我们希望将这一指令级别视图的元信息编码到 CuTe 中。具体来说，此图中的 QP 级别视图对应于 [SM70_F32F16F16F32](../../../include/cute/arch/mma_sm70.hpp) 的四个 MMA traits。这些结构体包含 `Element` 类型、`Shape_MNK` 以及我们上面构建的 `ThrID` 映射。现在，让我们看一下 `CLayout` 的定义，即累加器的线程-数据布局。`CLayout` 的任务是构建 `(logical_thr_id, logical_val_id)` 与 C 矩阵中的 `(m, n)` 坐标之间的映射，然后可以用于构建更复杂的布局和操作，如 16x16x4 WMMA。



我们可以从上面的图片开始构建 `CLayout`。与任何 CuTe 布局一样，它是一对 `Shape` 和相应的 `Stride`。让我们先看看形状。我们知道 HMMA 使用 8 个线程，每个线程拥有 8 个值。因此，我们的映射形状必须沿两个模式的大小为 8。基于此，我们有

```cpp
  // (T8,V8) -> (m,n)
  using CLayout = Layout<Shape <_8, _8>,
                         Stride<_?, _?>;  // Stride to be filled in below
```

这不应与 C 矩阵的逻辑 8x8 形状混淆。这是 8 个线程乘以 8 个值。我们现在希望将这些值映射到 (m,n) 坐标。由于 CuTe 布局返回索引而不是坐标，我们选择 (m,n) 坐标的列优先编码：

```
(logical_thr_id, logical_val_id) -> (m, n) == m + n * M
```

基于此，我们可以开始思考如何构建 `CLayout` 中的步幅。让我们首先看看线程之间的步幅。注意

+ `(T0,V0)` 位于 `(m,n) = (0,0) = 0`
+ `(T1,V0)` 位于 `(m,n) = (1,0) = 1`
+ `(T2,V0)` 位于 `(m,n) = (0,2) = 16`
+ `(T3,V0)` 位于 `(m,n) = (1,2) = 17`
+ `(T4,V0)` 位于 `(m,n) = (4,0) = 4`
+ `(T5,V0)` 位于 `(m,n) = (5,0) = 5`
+ `(T6,V0)` 位于 `(m,n) = (4,2) = 20`
+ `(T7,V0)` 位于 `(m,n) = (5,2) = 21`


其中 `T4`、`T5`、`T6`、`T7` 是 MMA 的第 4、5、6、7 个逻辑线程 ID，对应于 warp 的线程索引 16、17、18、19（记录在 `ThrID` 映射中！）。

我们注意到该模式可以转录为布局。我们可以通过以下方式找到 8 个线程的位置：

```cpp
  using CLayout = Layout<Shape <Shape <_2,  _2, _2>, _8>,
                         Stride<Stride<_1, _16, _4>, _?>;
```

使用完全相同的方法，我们可以沿 `logical value id` 模式构建步幅。

+ `(T0,V0)` 位于 `(m,n) = (0,0) = 0`
+ `(T0,V1)` 位于 `(m,n) = (0,1) = 8`
+ `(T0,V2)` 位于 `(m,n) = (2,0) = 2`
+ `(T0,V3)` 位于 `(m,n) = (2,1) = 10`
+ `(T0,V4)` 位于 `(m,n) = (0,4) = 32`
+ `(T0,V5)` 位于 `(m,n) = (0,5) = 40`
+ `(T0,V6)` 位于 `(m,n) = (2,4) = 34`
+ `(T0,V7)` 位于 `(m,n) = (2,5) = 42`


我们注意到该模式也可以转录为布局。我们可以通过以下方式找到 8 个值的位置：

```cpp
  // (T8,V8) -> (m,n)
  using CLayout = Layout<Shape <Shape <_2, _2,_2>, Shape <_2,_2, _2>>,
                         Stride<Stride<_1,_16,_4>, Stride<_8,_2,_32>>>;
```


就是这样！我们可以验证此布局中的每个 `(tid,vid)` 坐标都可靠地映射到正确的（编码的）`(m,n)` 坐标。


在 F16 累加器的情况下，布局要简单得多。累加器的每一行 `(m, :)` 由一个线程持有，这使得布局如下：

```cpp
  using CLayout = Layout<Shape <_8,_8>,
                         Stride<_1,_8>>;
```

### A 和 B 布局映射

A 和 B 矩阵的布局取决于源矩阵是否转置。下图展示了在 NT 和 TN 转置情况下，A 和 B 矩阵的线程 ID 到数据所有权的映射。

<p align="center">

 <img src="../../images/cute/HMMA.8x8x4.quadpair.AB.png" alt="HMMA.8x8x4.quadpair.AB.png" height="400"/>

</p>

让我们首先看看 A 矩阵的 TN 布局（图中的右侧）。同样，这里有相同的 8 个逻辑线程，但这次每个线程只拥有 4 个元素。因此，`ALayout` 的形状将是 `Shape<_8, _4>`。至于步幅，我们再次需要在 `(m, k) == m + k * M` 之间进行类似的映射。沿着 `M` 模式，我们从 `(T0, V0)` 到 `(T1, V0)`，步幅为 1，适用于所有 8 个线程。对于 `K` 模式，当我们横向移动时，我们从 `(T0, V0)` 到 `(T0, V1)`，步幅为 8，适用于所有 4 个值。因此，A 布局为：



```cpp

 // (T8,V4) -> (m,k)

 using ALayout = Layout<Shape <_8,_4>,

             Stride<_1,_8>>;

```



源 B 布局的构建方式与 TN HMMA 类似，只是为了方便起见，我们希望将其写为 `(N,K)` 而不是 `(K,N)`。对于步幅，当我们沿着 `N` 模式移动时，我们从 `(T0, V0)` 到 `(T1, V0)`，步幅为 1，适用于所有 8 个线程。当我们沿着 `K` 模式移动时，从 `(T0, V0)` 到 `(T0, V1)`，步幅为 8，适用于所有 4 个值。因此，B 布局与 A 布局相同：



```cpp

 // (T8,V4) -> (n,k)

 using BLayout = Layout<Shape <_8,_4>,

             Stride<_1,_8>>;

```



在 NT 情况下的布局稍微复杂一些（图中的左侧）。沿着 A 的 `M` 模式向下移动，我们首先看到 `T0` 的四个值，然后看到 `T4` 的四个值。这意味着我们首先有 4 个值的步幅为 1，然后是从 `T0` 到 `T4` 的步幅为 4。因此，我们沿 `M` 模式有两个子步幅。对于 `K` 模式，当我们横向移动时，我们简单地增加 `thr_id`，保持 `val_id` 不变，步幅为 8，适用于 4 个线程。这使得 A 布局为：



```cpp

 // (T8,V4) -> (m,k)

 using ALayout = Layout<Shape <Shape <_4,_2>,_4>,

             Stride<Stride<_8,_4>,_1>>;

```



对于 B 的 `(N,K)` 排序，布局是相同的。



```cpp

 // (T8,V4) -> (n,k)

 using BLayout = Layout<Shape <Shape <_4,_2>,_4>,

             Stride<Stride<_8,_4>,_1>>;

```



对于 NN 和 TT 转置，它们只是我们迄今为止看到的 A 和 B 布局的组合。



## Hopper



现在，我们准备看一下首次在 Hopper 架构中引入的更大的 GMMA 操作（Group MMA）。这些 MMA 指令以 128 个线程（4 个 warp）的粒度操作，这些线程统称为一个 warpgroup。



### 线程 ID



在 Hopper GMMA 的情况下，线程 ID 基于简单的 1D 连续布局分配，这使得 `thrID` 变得简单：



```cpp

using ThrID = Layout<_128, _1>;

```



### 累加器映射



在 GMMA 中，累加器是分层映射的，从核心矩阵的概念开始，逐步构建整个 C 矩阵分块的布局。让我们首先看看这个核心矩阵。我们在这里只考虑 fp16 累加器，但 fp32 累加器的扩展非常简单，我们稍后会看到。



每个核心矩阵的布局如下图所示。

<p align="center">

 <img src="../../images/cute/gmma_coremat_cd_fp16.png" alt="gmma_coremat_cd_fp16.png" height="600"/>

</p>



与 Volta 示例一样，线程 ID 仅是逻辑的，它们在 warpgroup 中属于哪个 warp 并不重要。



然后 GMMA 首先沿 M 模式垂直分块核心矩阵，然后沿 N 模式重复该列核心矩阵以构建完整的 MxN 分块。这种分块如下图所示。



<p align="center">

 <img src="../../images/cute/gmma_wg_n_slice.png" alt="gmma_wg_n_slice.png" height="600"/>

</p>



有了这张图，我们再次准备好开始构建 `SM90_64x128x16_F16F16F16F16_TN` atom 的 `CLayout`。与之前一样，我们正在构建 `(logical_thr_id, logical_val_id) -> (m, n)` 坐标空间之间的映射。



首先，让我们跟随前几个线程和值。我们立即看到它们沿 `N` 模式排列，具有成对的值和四个线程。这给了我们：



```cpp

// (T128,V4) -> (M64,N8)

using CLayout = Layout<Shape <Shape < _4, ...>, Shape < _2, ...>>,

            Stride<Stride<_128, ...>, Stride<_64, ...>>>;

```



为了完成第一个 8x8 核心矩阵，四个线程沿 `M` 模式重复八次：



```cpp

// (T128,V4) -> (M64,N8)

using CLayout = Layout<Shape <Shape < _4, _8, ...>, Shape < _2, ...>>,

            Stride<Stride<_128, _1, ...>, Stride<_64, ...>>>;

```



然后，当我们移动到下一个核心矩阵时，我们再次回到 `T0`，但这次是 `(T0, V2)`。



```cpp

// (T128,V4) -> (M64,N8)

using CLayout = Layout<Shape <Shape < _4, _8, ...>, Shape < _2, _2>>,

            Stride<Stride<_128, _1, ...>, Stride<_64, _8>>>;

```



最后，我们得到这个整个模式重复四次，每个 warp 一次，沿 `M` 模式从 `(m,n) = (16,0) = 16` 开始。属于同一个 warp 的两个核心矩阵堆叠在一起。这使得 M 的最终子模式的大小为 4。至于步幅，这次我们移动到 `(T32, V0)`，步幅为 32。



```cpp

// (T128,V4) -> (M64,N8)

using CLayout = Layout<Shape <Shape < _4, _8, _4>, Shape < _2, _2>>,

            Stride<Stride<_128, _1, _16>, Stride<_64, _8>>>;

```



这是 64x8 累加器的完整 `CLayout`。GMMA 指令包括 64xN 变体，其中 `N = [16,32,64,128,256]`，其中这个 64x8 模式被重复，为每个线程提供额外的值。由于这从 `(m,n) = (0,8) = 512` 开始，这很容易在我们的 `CLayout` 中考虑。例如，64x128 的 `CLayout` 是：



```cpp

// (T128,V64) -> (M64,N128)

using CLayout = Layout<Shape <Shape < _4, _8, _4>, Shape < _2, _2, _16>>,

            Stride<Stride<_128, _1, _16>, Stride<_64, _8, _512>>>;

```



其中我们看到了 16 个 64x8 分块的副本。



### A 和 B 布局映射



直接从共享内存中消费 A 和 B 源的 GMMA atoms 有点有趣。GMMA 描述符是在共享内存中的整个 A 和/或 B 数据分块上构建的，而不是按线程分区。也就是说，每个线程都看到整个数据分块，并且分块没有重新排序，因此可以在其上构建描述符。在 `ALayout` 形式中，这可以表示为：



```cpp

// (T128,V64x8) -> (M64,K16)

using ALayout = Layout<Shape <_128, Shape <_64,_16>>,

            Stride< _0, Stride< _1,_64>>>;

```



也就是说，所有线程都映射到 `(m,k) = (0,0) = 0` 元素，并且值（和值的形状）保持不变。然后，GMMA 描述符构造函数可以检查此数据的 `(M,K)` 布局，并创建适当的 GMMA 描述符，或者生成错误消息，说明数据对于 GMMA 来说是无效的布局。



## `TiledMMA`s



我们可以通过组合和交错多个 atoms 来创建更复杂的模式。



让我们从 `SM70_8x8x4_F32F16F16F32_NT` 开始。

```cpp

MMA_Atom mma = MMA_Atom<SM70_8x8x4_F32F16F16F32_NT>{};

print_latex(mma);

```

<p align="center">

 <img src="../../images/cute/HMMA.8x8x4.NT_Atom.png" alt="HMMA.8x8x4.NT_Atom.png" height="400"/>

</p>



上述代码等同于：

```cpp

  TiledMMA mma = make_tiled_mma(SM70_8x8x4_F32F16F16F32_NT{},

                 Layout<Shape<_1,_1,_1>>{},  // Atoms 的布局

                 Tile<_8,_8,_4>{});      // 分块器

  print_latex(mma);

```

因为它是一个单一的 atom，并且具有 8x8x4 的自然分块大小。



我们可以使用四个这样的四对 MMA 来创建一个类似于 WMMA 的对象：

```cpp

  TiledMMA mma = make_tiled_mma(SM70_8x8x4_F32F16F16F32_NT{},

                 Layout<Shape <_2,_2>,

                     Stride<_2,_1>>{});  // 2x2 n-major 布局的 Atoms

  print_latex(mma);

```

<p align="center">

 <img src="../../images/cute/HMMA.8x8x4.NT_2x2.png" alt="HMMA.8x8x4.NT_2x2.png" height="400"/>

</p>

这个 `TiledMMA` 跨线程复制了 `MMA_Atom`，正如我们在 `C` 矩阵中看到的 `T4`、`T8` 和 `T12` 线程，这些线程之前没有使用过。`C` 矩阵的每个象限都是一个新的四对的 atom 分区模式的副本，这种复制遵循 `(2,2):(2,1)` 布局。



上述代码现在表示一个 16x16x4 MMA，但我们可以立即将这个“分块大小”扩展到 32x32x4：

```cpp
TiledMMA mma = make_tiled_mma(SM70_8x8x4_F32F16F16F32_NT{},
                                Layout<Shape <_2,_2>,
                                       Stride<_2,_1>>{},  // 2x2 n-major layout of Atoms
                                Tile<_32,_32,_4>{});      // 32x32x4 tiler
print_latex(mma);
```

<p align="center">

 <img src="../../images/cute/HMMA.8x8x4.NT_2x2_32x32x4.png" alt="HMMA.8x8x4.NT_2x2_32x32x4.png" height="400"/>

</p>

这个 `TiledMMA` 跨值而不是线程复制了之前的 `TiledMMA`。我们可以看到 `C` 矩阵中的 `T0V8`、`T16V8` 和 `T8V8` 值，这些值之前没有使用过。`C` 矩阵的每个象限都是之前 `TiledMMA` 分区模式的副本，用于一组新的值。



继续下去，我们看到 `T0` 从 `A` 矩阵接收了八个值。这些读取发生在以下坐标：

```
T0V0 => ( 0,0)
T0V1 => ( 1,0)
T0V2 => ( 2,0)
T0V3 => ( 3,0)
T0V4 => (16,0)
T0V5 => (17,0)
T0V6 => (18,0)
T0V7 => (19,0)
```

这些坐标是分开的，但我们可能希望它们彼此相邻。也就是说，我们希望对 `M` 模式进行置换以创建另一个有效的 `TiledMMA`。

```cpp
    TiledMMA mma = make_tiled_mma(SM70_8x8x4_F32F16F16F32_NT{},
                                  Layout<Shape <_2,_2>,
                                         Stride<_2,_1>>{},       // 2x2 n-major layout of Atoms
                                  Tile<Layout<Shape <_4,_4,_2>,
                                              Stride<_1,_8,_4>>, // Permutation on M, size 32
                                       _32,                      // Permutation on N, size 32 identity
                                       _4>{});                   // Permutation on K, size 4 identity
    print_latex(mma);
```

<p align="center">

 <img src="./images/HMMA.8x8x4.NT_2x2_32Mx32x4.png" alt="HMMA.8x8x4.NT_2x2_32Mx32x4.png" height="400"/>

</p>

该布局 `(4,4,2):(1,8,4)` 被读作一个散射置换，告诉原始图像中的 m 坐标在新图像中的位置。

```
旧 m 坐标： 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
新 m 坐标： 0 1 2 3 8 9 10 11 16 17 18 19 24 25 26 27 4 5 6 7 12 13 14 15 20 21 22 23 28 29 30 31
```
这仅对 M 模式进行置换（在 `A` 和 `C` 中相应地），并将所有线程的访问在 `A` 矩阵中的 m 坐标中连续排列。例如，在设计共享内存或寄存器的布局时，这很方便。上图中的 MMA 指令现在在逻辑 m 坐标中有效地交错。当然，N 模式和 K 模式中的置换也是有效的。


要了解如何使用这些 `TiledMMA` 来分区数据张量，请参阅 [`0x_gemm_tutorial.md`](./0x_gemm_tutorial.md)。

