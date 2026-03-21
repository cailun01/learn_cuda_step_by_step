# 如何评价 CUTLASS 4.0 和 Python 版 CuTe DSL？

如何评价 CUTLASS 4.0 和 Python 版 CuTe DSL？ - Anonymous的回答 - 知乎
https://www.zhihu.com/question/1906035334489276939/answer/2016512664633878080

恰好这周来北京参加CUDA Meet Up，晚上和各位大佬一起吃饭的时候也聊到了CuTeDSL，所以我借着这个问题也表达一下自己的观点。

既然是回答，那么先说结论：CUTLASS 3.0中引入的CuTe(C++ API)和CUTLASS 4.0中进一步引入的CuTeDSL，都预示着一个重要的转变——**深度学习时代的算子编程模型正在由SIMT编程模型转向面向Tile的编程模型。** 

或许大家可能会认为像Triton，TileLang一类的DSL才是真正意义上面向Tile编程的DSL，但实际上，我们已经能够从CuTeDSL中找到一些面向Tile编程的影子。比如，大家常用的`TiledMMA`，`TiledCopy`，本质上都是在描述一个Collective（可以是ThreadBlock，Warp，Warp Group）所处理的Tile。通常，我们使用CuTeDSL时，可以通过`local_tile`等API从Tensor中slice出当前Collective所处理的Tile，而我们在使用Triton时，通过`program_id` + Offset Pointer获取当前Program所处理的Tile。这两种方式本质上都是面向Tile的操作，它们是等价的，只是DSL前端的表达形式不同而已。

但是目前主流NVIDIA GPU的架构仍然是SIMT的架构，所以我们不得不将Tile编程模型进一步转换为SIMT编程模型，才能运行在硬件上。在CuTeDSL中，我们通常会通过`TiledMMA`或`TiledCopy`的`get_slice`方法，获取`ThrMMA`和`ThrCopy`，此时基本的执行单元从Collective下沉到线程，通常我们还会通过`ThrMMA`和`ThrCopy`的partition相关方法获取当前线程所处理数据，**这个过程就意味着从Tile编程模型向SIMT编程模型的转变** 。而在Triton中，这个过程由编译器后端完成（Triton IR->Triton GPU IR），不再需要程序员的介入。相比之下，TileLang则是选取了一种折中的处理方式，即允许程序员手动控制，也允许编译器后端自动完成。

无论是阅读还是编写CuTe相关的代码，最好明确区分代码中面向Tile的部分和面向SIMT的部分，这样有助于理清程序的结构，尽可能避免由于混合编程模型所导致的错误。

最后，我们也对未来的发展做一些展望（仅代表个人观点）。Hopper架构引入了TMA，Blackwell架构引入了tcgen05，这些硬件单元不再需要以SIMT的形式使用，**而是完全协处理器化，使用单个线程即可操作硬件单元处理Tile。** 我个人认为，这代表在某种程度上，硬件单元的设计在向软件编程模型的方向上靠拢，这种趋势可能会进一步发展，或许未来可能还会有其它硬件单元被协处理器化，以规避SIMT架构带来的复杂性。总体来说，GPU可能会朝着一种所谓“众核NPU”的方向发展。
