# CODA 论文笔记

> 针对 [CODA 论文](../../markdowns/papers/CODA-Rewriting%20Transformer%20Blocks%20as%20GEMM-Epilogue%20Programs.pdf_by_PaddleOCR-VL-1.6.md) 的问题与解答，默认记录在此文档。

## Rank-1 Tensor 和 Rank-2 Tensor

这里的 `Rank` 指的是张量的维度数，不是线性代数里矩阵的“秩”。

- `Rank-1 Tensor`：一维张量，也就是向量。例如 shape 为 `[N]` 的数组。论文中提到的 `Vector (Rank-1 Tensor) loads and stores`，可以理解为加载或存储一行/一列向量，并把它广播到输出 tile 上。
- `Rank-2 Tensor`：二维张量，也就是矩阵。例如 shape 为 `[M, N]` 的数组。论文中提到的 `Tile (Rank-2 Tensor) loads and stores`，可以理解为加载或存储一个矩阵小块，也就是 GEMM 里的 tile。

简单记忆：

- `Rank-1 Tensor` = 向量
- `Rank-2 Tensor` = 矩阵

## Reparameterization / Reparameterize

在这篇 CODA 论文里，`reparameterization` 可以理解为“重新参数化”或“代数改写”：不改变整体数学结果，但改变计算的表达方式和执行位置，让原本分散在 GEMM 前后的一些 memory-bound 操作可以被搬进 GEMM 的 epilogue 里执行。

这里的 `reparameterize` 不是指重新训练模型参数，也不是改变模型语义；它更强调把计算公式重写成 GPU 上更高效的形式。例如标准 Transformer 里可能是：

```text
GEMM -> RMSNorm -> GEMM
```

CODA 会尝试把其中一部分归一化、残差、激活、reduction 等操作改写为：

```text
GEMM + epilogue work -> lightweight auxiliary reduction -> GEMM + epilogue work
```

这样做的核心原因是：GEMM 的输出 tile 还在片上存储或寄存器中时，直接在 epilogue 里完成局部变换，可以减少中间张量写入 global memory 后再读回来的开销。

简单记忆：

- `reparameterize` = 把同一个计算改写成另一种等价/近似等价的执行形式
- 在 CODA 中，目标是把 Transformer 周围的 memory-bound 操作融合进 GEMM epilogue
- 重点不是改变模型功能，而是改变计算图和 kernel 边界，以减少内存访问、提高 GPU 执行效率

## Pairwise

`pairwise` 的字面意思是“成对的”或“两两配对的”。在这篇 CODA 论文里，它通常指一种局部变换：一次操作不是只看一个 feature 值，而是同时看一对相邻或配对的 feature 值。

它和 `elementwise` 的区别是：

- `elementwise`：逐元素操作，每个 feature 独立变换。例如对每个元素单独做激活函数。
- `pairwise`：成对操作，把两个相邻/配对的 feature 一起作为输入，然后产生一个或两个输出。

论文中的典型例子：

- `RoPE`：对一对 feature 做旋转，输入两个值，输出两个旋转后的值。
- `SwiGLU`：把 gate stream 和 value stream 配对，两个输入组合成一个输出。
- `SwiGLU backward`：一个输入梯度会展开成配对输入上的两个梯度，属于维度扩展的 pairwise 操作。

在 CODA 里强调 `pairwise`，是因为这些操作如果单独作为 kernel 执行，通常要先把 GEMM 输出写到 global memory，再读回来拆成 pair 做计算。CODA 会把配对的 feature 安排在 GEMM 输出维度上相邻，让 epilogue 在寄存器里直接对这些 pair 做计算，从而减少额外的内存读写。

简单记忆：

- `pairwise` = 两个 feature 配成一组一起算
- 相比 `elementwise`，它会引入相邻 feature 之间的局部依赖
- 在 CODA 中，它适合放进 GEMM epilogue，因为配对数据已经在 tile/寄存器附近，可以就地计算

## Output Tile

`output tile` 指的是 GEMM 输出矩阵中的一个小块。GEMM 计算通常不会一次性把整个输出矩阵算完，而是把输出矩阵切成很多 tile，每个线程块或 warp 负责其中一块。

例如矩阵乘法：

```text
C = A x B
```

如果 `C` 是一个很大的矩阵，GPU kernel 会把 `C` 切成多个小矩形区域：

```text
C = [
  tile_00  tile_01  tile_02
  tile_10  tile_11  tile_12
  tile_20  tile_21  tile_22
]
```

其中每个 `tile_ij` 就可以理解为一个 `output tile`。

在 CODA 论文里，`output tile remains on chip` 的意思是：GEMM mainloop 刚算出某个输出 tile 时，这块结果还在 GPU 的片上资源中，例如寄存器、shared memory 或其他靠近计算单元的存储，还没有写回 global memory。CODA 利用这个时机，在 GEMM epilogue 中直接对这个 output tile 做 scaling、activation、residual update、partial reduction 等操作。

这样做的好处是避免流程变成：

```text
GEMM 算出 output tile -> 写回 global memory -> 下一个 kernel 再读回来处理
```

而是变成：

```text
GEMM 算出 output tile -> epilogue 直接处理 -> 最终结果写回 global memory
```

简单记忆：

- `output tile` = GEMM 输出矩阵的一小块
- `on chip` = 还在 GPU 片上资源里，没有落到 global memory
- CODA 的核心机会 = 趁 output tile 还在片上时，把周围的 memory-bound 操作融合进 epilogue

## Abstract 核心句理解

原文：

> CODA is based on the observation that many Transformer operators exposed as separate framework kernels can be algebraically reparameterized to execute while a GEMM output tile remains on chip, before it is written to memory.

### 中文翻译

CODA 基于这样一个观察：许多在框架里以独立 kernel 形式暴露的 Transformer 算子，可以通过代数改写（reparameterize），在 GEMM 的 output tile 仍留在片上、尚未写回内存之前完成执行。

### 怎么理解

这句话可以拆成四层：

1. **现状**：在 PyTorch 等框架里，Transformer 往往被拆成很多独立算子，例如 `Linear`、`RMSNorm`、`SiLU`、`残差相加`，每个算子通常对应一个或几个独立 kernel。
2. **问题**：这种拆分会让中间结果反复写入 global memory，再被下一个 kernel 读回来，产生大量 memory-bound 开销。
3. **CODA 的观察**：这些算子并不一定要“先落盘、再处理”。很多操作可以通过代数改写，挪到 GEMM 刚算出的 output tile 还在片上时执行。
4. **关键时机**：`while a GEMM output tile remains on chip, before it is written to memory` 指的是 GEMM mainloop 已经算出一块输出，但 epilogue 还没把它写回 global memory 的窗口期。CODA 就在这个窗口里做归一化、激活、残差等操作。

### 一个直观例子

标准写法：

```text
h = x @ W          # GEMM kernel，结果写回 global memory
y = RMSNorm(h)     # 另一个 kernel，再从 global memory 读 h
```

CODA 的思路：

```text
h = x @ W          # GEMM mainloop 算出 output tile
epilogue(h)        # tile 还在片上，直接做 RMSNorm 等变换
store y            # 最后才把结果写回 global memory
```

数学上可能还是“先 GEMM、再 Norm”，但执行上把 Norm 融合进了 GEMM epilogue，避免了一次完整的内存往返。

### 简单记忆

- `exposed as separate framework kernels` = 框架里看起来是彼此独立的算子
- `algebraically reparameterized` = 不改语义，只改计算表达和执行位置
- `remains on chip` = 结果还在寄存器/片上缓存里，没落到 global memory
- 这句话就是 CODA 的核心动机：趁 GEMM 输出还在片上时，把周围算子融合进去

### 英文简化重写

**原版（拗口）：**

> CODA is based on the observation that many Transformer operators exposed as separate framework kernels can be algebraically reparameterized to execute while a GEMM output tile remains on chip, before it is written to memory.

**简化版（推荐）：**

> CODA is built on a simple idea: many Transformer operations that frameworks run as separate kernels can be rewritten and fused into the GEMM epilogue, so they run while the output tile is still on chip and has not yet been written to memory.

**更口语版：**

> In typical frameworks, Transformer ops are split into many separate kernels. CODA shows that many of these ops can instead run right after a GEMM, while the output tile is still on chip, instead of first writing it to memory and reading it back later.

**极简版：**

> CODA fuses many Transformer ops into the GEMM epilogue, so they run on-chip before the result is written to memory.

## Locality Constraint（局部性约束）

原文：

> This flexibility operates under a locality constraint. An epilogue sees only the local output tile, its accumulators, and consistently indexed auxiliary tensors, meaning that operations requiring global reductions or cross-tile communication must be reformulated into tile-local pieces or handled in a separate pass.

### 中文翻译

这种灵活性是在局部性约束下运作的。epilogue 只能看到本地的 output tile、对应的累加器，以及索引方式一致的辅助张量。因此，那些需要全局归约（global reduction）或跨 tile 通信（cross-tile communication）的操作，必须被改写成 tile 内的局部计算，或者放到单独的一轮 kernel 里处理。

### 怎么理解

这句话是在说：**epilogue 能融合很多操作，但它的“视野”很小，只能处理当前这一块 tile 上的数据。**

可以拆成三层：

1. **`locality constraint`（局部性约束）**
   epilogue 不是对整个输出矩阵有全局视野，它一次只处理一个 output tile。

2. **epilogue 能看到什么**
   - `local output tile`：当前这块 GEMM 输出
   - `accumulators`：算这块 tile 时用的累加寄存器
   - `consistently indexed auxiliary tensors`：和这块 tile 索引对齐的辅助数据，例如对应的 residual 片段、权重向量片段等

3. **epilogue 不能直接做什么**
   - `global reductions`：需要汇总整个矩阵/整行/整列的操作，例如 RMSNorm 要对整行 hidden dim 求均值
   - `cross-tile communication`：需要多个 tile 之间交换信息的操作

   这类操作不能直接塞进 epilogue，只能：
   - **改写成 tile-local pieces**：每个 tile 先算局部 partial result
   - **separate pass**：再用一个轻量 auxiliary kernel 把各 tile 的 partial 合并

### 论文里的例子：RMSNorm

RMSNorm 需要对一个 token 的整行 hidden dimension 做归约，但一个 output tile 往往只覆盖 hidden dim 的一部分。

所以 CODA 的做法是：

```text
GEMM epilogue：每个 tile 先算 partial sum of squares
        ↓
auxiliary kernel：把所有 tile 的 partial 合并，得到整行的 r
        ↓
下一个 GEMM epilogue：用 r 做缩放
```

这就是 `reformulated into tile-local pieces or handled in a separate pass` 的具体含义。

### 和 CODA 的关系

CODA 接受这个约束，不去改已经高度优化的 GEMM mainloop，而是把 epilogue 当作一个“只能看本地 tile”的可编程接口，在它允许的范围内融合 memory-bound 计算；超出范围的部分，用 auxiliary kernel 补上。

### 简单记忆

- `locality constraint` = epilogue 视野只限于当前 tile
- `global reduction` = 需要看完整行/列/矩阵的归约
- `cross-tile communication` = 需要多个 tile 互相配合
- 解决办法 = tile 内先算 partial + 单独一轮轻量 kernel 合并

### 英文简化重写

> Epilogue fusion is powerful, but limited: an epilogue can only see the current output tile and matching local data. So any operation that needs a full global reduction or communication across tiles must be split into tile-local partial work, plus a separate lightweight pass to combine the results.

## Epilogue Visitor Tree (EVT)

论文引用 [4]：Z. Chen 等，*EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree*，ASPLOS 2024。这是 CUTLASS 里用来描述和实现 **epilogue fusion** 的一种编程抽象。

### 一句话解释

**Epilogue Visitor Tree（EVT）** 把 GEMM epilogue 里要做的后处理操作，组织成一棵可组合的“访问者树”：每个节点是一种小操作（load / compute / store / reduce），树从叶子到根依次执行，在 accumulator 还在片上时完成变换，再写回 global memory。

### 为什么需要 EVT

GEMM epilogue 能融合的操作很多：scaling、bias、activation、residual、类型转换、tile-wise reduction……组合方式是指数级增长的。如果每种组合都手写一个 kernel，工程上不可维护。

EVT 的思路是：

- 把 epilogue 拆成一组**可复用的小原语**（visitor）
- 用**树结构**把这些原语组合起来
- 把这棵树**直接嵌进 CUTLASS GEMM kernel**，和 mainloop 一起编译执行

这样既保留高性能 GEMM mainloop，又能灵活定制 epilogue。

### 核心概念

| 概念 | 含义 |
|------|------|
| **Visitor（访问者）** | epilogue 里的一个小操作单元，例如加载 bias、做 `acc * alpha`、加 residual、存结果 |
| **Tree（树）** | 多个 visitor 按依赖关系组织成树；叶子是基本操作，非叶子节点把子节点输出作为自己的输入 |
| **Visit（访问/遍历）** | GEMM 算出每个 output tile 后，按树结构递归执行各 visitor，变换寄存器里的 accumulator fragment |
| **Composable（可组合）** | 不同 visitor 可以像搭积木一样拼成新的 epilogue，不必重写整个 kernel |

### 一个最简单的例子

融合 `D = alpha * (A @ B) + beta * C`：

```text
        store(D)
           |
        compute: alpha * acc + beta * C
          /    \
    load(C)   fetch(acc)
```

- `fetch(acc)`：从 GEMM mainloop 拿到累加结果
- `load(C)`：加载 residual 矩阵 C 的对应 tile
- `compute`：做缩放和加法
- `store(D)`：写回 global memory

### 和 CODA 的关系

CODA **不是直接照搬 CUTLASS EVT 的全部实现**，而是 **受 EVT 启发**，采用同样的“原语 + 组合”思路：

1. 固定高性能 GEMM mainloop
2. 定义一组 Transformer 专用的 epilogue primitives（论文 3.1 节的 5 类）
3. 把这些 primitives 组合成 epilogue program

论文附录 B.1 里的代码就是典型 EVT 风格组合。例如 GEMM-Residual-PartialRMSNorm 组合了三个 visitor：

```text
EVTList([
  EVTResidual,                  # D = acc + C
  EVTColBlockReductionStore,    # 存 partial mean-of-squares
  EVTRowVecMulPostAct,          # side output: D * W
])
```

对应计算：

1. `EVTResidual`：残差相加，`D = acc + C`
2. `EVTColBlockReductionStore`：在当前 tile 内做 partial reduction，写出 partial statistics
3. `EVTRowVecMulPostAct`：用 RMSNorm 权重 `W` 做逐列缩放，作为 side output

CODA 把这棵树当作 epilogue 的“程序表示”，由编译器/代码生成器嵌进 GEMM kernel。

### 和“手写融合 kernel”的区别

| 方式 | 特点 |
|------|------|
| 手写融合 kernel | 灵活，但每种融合都要从头写 CUDA，难维护 |
| EVT | 用树组合已有 visitor，复用 mainloop，组合成本低 |
| CODA | 在 EVT 思想上，进一步为 Transformer 定义更高层的 epilogue primitives，并支持人/LLM 组装 |

### 简单记忆

- **EVT** = 用树结构组合 epilogue 小操作的 CUTLASS 抽象
- **Visitor** = epilogue 里的一个原子操作（load / compute / store / reduce）
- **CODA 依赖 EVT 的思想**：固定 mainloop + 可组合 epilogue primitives
- **价值** = 避免“每种融合手写一个 kernel”，同时避免“算完 GEMM 再 launch 新 kernel”

### 延伸阅读

- 论文 [4]：EVT 原始工作（ASPLOS 2024）
- [Colfax Research: Epilogue Fusion in CUTLASS with EVT](https://research.colfax-intl.com/epilogue_visitor_tree/)：CUTLASS EVT 教程，含树 visitor、reduction、拓扑 visitor 等
