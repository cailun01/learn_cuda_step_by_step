PyTorch显存管理介绍与源码解析（三） - kaiyuan的文章 - 知乎
https://zhuanlan.zhihu.com/p/692614846

PyTorch中expandable_segments模块的构建依赖的关键特性是CUDA的虚拟地址管理，所以首先要聊一下虚拟地址，然后分析pytorch是如何利用它来构建新的segment管理。

在cuda driver API中提供虚拟地址操作相关的功能VMM（Virtual Memory Management，参看CUDA Toolkit Documentation），通过它我们能够创建一个新的、地址连续的虚拟内存。

为什么需要引入虚拟地址？使用物理显存时经常遇到一个场景：当物理地址上面有多个离散的显存片段时，我们无法将其作为一个整体使用。举个例子：物理空间上有多个片段容量小于1GB离散空闲空间，且这些片段的空间总和超过了1GB，但是当需要申请一个连续的1GB显存时会报OOM错误。

有了虚拟地址管理，可通过VMM把离散的物理显存映射到一个新的虚拟地址段，并把这个地址给到应用，这样我们就能够获得足够大的空间。