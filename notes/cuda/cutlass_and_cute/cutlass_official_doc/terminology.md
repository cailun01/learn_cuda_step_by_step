
# [CUTLASS 术语表](https://github.com/NVIDIA/cutlass/blob/v3.8.0/media/docs/terminology.md)

**cute::Layout（布局）**: 一种由分层的 `cute::Shape` 和 `cute::Stride` 元组组成的词汇类型，在 CUTLASS 3.0 中广泛用于表示和操作线程与数据布局。更多细节请参阅 [CuTe 特定张量类型文档](/media/docs/cute/03_tensor.md)。

**cute::Tensor（张量）**: 一个由 `cute::Layout` 支持的指针，用于表示张量。更多细节请参阅 [CuTe 特定张量类型文档](/media/docs/cute/03_tensor.md)。

**Capacity（容量）**: （标量）存储多维对象所需的物理元素数量；以类型 `LongIndex` 表示。
 - 示例：列主矩阵的容量为 `lda * N`。

**Element（元素）**: 描述多维张量、数组或矩阵中单个项目的数据类型。

**Extent（范围）**: （向量值）多维索引空间每个维度的逻辑大小。与 [C++ 标准库](https://en.cppreference.com/w/cpp/types/extent) 一致。
 - `Coord<N> extent()`
 - `Index extent(int dim)`

**Fragment（片段）**: 一个寄存器支持的元素数组，用于存储线程对一个瓦片（Tile）的部分内容。

**Index（索引）**: 表示与逻辑维度对齐的数量的有符号整数。

**Layout（布局）**: 将张量的逻辑坐标映射到线性偏移量（作为 `LongIndex`）的函数对象；如果存在步幅向量，则拥有这些向量。

**LongIndex（长索引）**: 表示内存中偏移量的有符号整数；通常比 `Index` 类型更宽。

**Numeric Type（数值类型）**: 一种用于表示实值量的 CUTLASS 数据类型；可直接复制。

**Pitch Linear（线性间距）**: 从用户定义的 2D 大小获得的线性内存分配，指定瓦片的连续维度和跨步维度。

**Planar Complex（平面复数）**: 将复数张量表示为两个实值张量，其中一个部分包含实部元素，另一部分包含虚部元素，两者布局相同但通过偏移量分离。

**Policy（策略）**: 扩展模板接口的附加细节，指导内部实现；通常用于针对已知高效的特定设计点。

**Rank（秩）**: 多维索引空间、数组、张量或矩阵中的维度数量。与 [C++ 标准库](https://en.cppreference.com/w/cpp/types/rank) 一致。

**Register（寄存器）**: 在设备代码中，寄存器是存储静态大小元素数组的最高效方式。如果所有访问都通过 `constexpr` 索引或在完全展开的循环内进行，数组可能被预期存储在寄存器中。

**Residue（残差）**: 部分瓦片或矩阵计算，可能需要特殊处理以确保功能正确性或性能。

**Size（大小）**: （标量）张量中逻辑元素的数量；等于 `extent()` 的每个成员的乘积。
 - `LongIndex size()`

`sizeof_bits<T>::value`: 返回数值类型或数组大小（以比特为单位）的模板模式。

**Storage（存储）**: 在适当情况下，指用于存储元素打包集合的替代类型；可用于处理位级打包或将类型安全地用于联合体。

**TensorRef（张量引用）**: 包含基指针和 _Layout_ 对象，用于引用无限大小的张量对象。

**TensorView（张量视图）**: 包含 _TensorRef_ 和有限数学对象的范围。

**Tile（瓦片）**: 张量的分区，其范围和布局在编译时已知且恒定。

**Trait（特性）**: 完全特化类型的特征，通常用于元编程反射。

**View（视图）**: 包含对数据结构的引用但不拥有该结构的对象；通常，视图的构造是轻量级的。

**Warp（线程束）**: 一组以锁步方式执行的硬件线程；线程束级别的操作通常依赖于线程束内线程之间的协作。

`AlignedBuffer<T, N>`: 静态大小数组类型；联合体安全，不对元素保证构造。

`Array<T, N>`: 用于容纳数值类型的容器——处理小型数值类型的位打包（例如 `int4_t`, `uint4_t`, `bin1_t`）。

 `sizeof(Array<T, N>)` - 以字节为单位返回预期值，最小存储为 `1 B`: `(sizeof_bits<T>::value * N) / 8`。

**Operator（运算符）**: 对矩阵或张量对象执行计算的对象。可能会根据执行模型层次结构中的作用域进一步细化。自 CUTLASS 3.0 起已弃用，替换为 [来自 CuTe 的 MMA 和 Copy 原子操作](/media/docs/cute/0t_mma_atom.md)。

**Tile Iterator（瓦片迭代器）**: 用于访问和遍历张量中一系列瓦片的抽象；CUTLASS 规定了 [瓦片迭代器的形式概念](tile_iterator_concept.md)。自 CUTLASS 3.0 起已弃用，在等效使用场景中被 `cute::Layout` 替代以表示数据张量。

**Thread Map（线程映射）**: 定义线程如何映射到给定瓦片的抽象。自 CUTLASS 3.0 起已弃用，在等效使用场景中被 `cute::Layout` 替代以表示线程张量。