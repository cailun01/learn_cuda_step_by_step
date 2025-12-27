"""
https://leetgpu.com/challenges/color-inversion

Write a program to invert the colors of an image. The image is represented as a 1D array of RGBA (Red, Green, Blue, Alpha) values, where each component is an 8-bit unsigned integer (unsigned char).

Color inversion is performed by subtracting each color component (R, G, B) from 255. The Alpha component should remain unchanged.

The input array image will contain width * height * 4 elements. The first 4 elements represent the RGBA values of the top-left pixel, the next 4 elements represent the pixel to its right, and so on.

Implementation Requirements
Use only native features (external libraries are not permitted)
The solve function signature must remain unchanged
The final result must be stored in the array image

Example 1:
Input: image = [255, 0, 128, 255, 0, 255, 0, 255], width=1, height=2
Output: [0, 255, 127, 255, 255, 0, 255, 255]

Example 2:
Input: image = [10, 20, 30, 255, 100, 150, 200, 255], width=2, height=1
Output: [245, 235, 225, 255, 155, 105, 55, 255]
Constraints
1 ≤ width ≤ 4096
1 ≤ height ≤ 4096
width * height ≤ 8,388,608.
"""

import cutlass
import cutlass.cute as cute

CONST_255_U8 = cute.Uint8(255)

@cute.kernel
def kernel(image, width ,height):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    blk_dim, _, _ = cute.arch.block_dim()
    idx = bidx * blk_dim + tidx
    if(idx % 4 < 3 and idx < width * height * 4):
        image[idx] = CONST_255_U8 - image[idx]

# image are tensors on the GPU
@cute.jit
def solve(image: cute.Tensor, width: cute.Int32, height: cute.Int32):
    block_dim = (256,1,1)

    grid = (cute.ceil_div(width * height * 4, 256), 1, 1)
    kernel(image, width ,height).launch(
        grid = grid,
        block = block_dim,
    )

"""
好的，我来为你详细介绍一下 **RGBA** 格式。这是计算机图形学和图像处理中最基础、最常见的颜色存储格式之一。

### 1. RGBA 的含义

RGBA 代表四个通道（Channel），每个字母代表一个分量：

*   **R (Red, 红色)**: 红色光的强度。
*   **G (Green, 绿色)**: 绿色光的强度。
*   **B (Blue, 蓝色)**: 蓝色光的强度。
*   **A (Alpha, 透明度)**: 这是一个特殊的通道，控制像素的**不透明度**。

### 2. 数值范围与数据类型

在你的代码中，每个分量是一个 **8位无符号整数 (uint8 / unsigned char)**。这意味着每个分量的取值范围是 **0 到 255**。

*   **R, G, B**:
    *   `0`: 该颜色光完全关闭（黑色）。
    *   `255`: 该颜色光最强。
    *   例如：`(255, 0, 0)` 是纯红，`(255, 255, 255)` 是纯白，`(0, 0, 0)` 是纯黑。

*   **Alpha (A)**:
    *   `0`: **完全透明** (Invisible)。你看不到这个像素，它背后的东西会完全显示出来。
    *   `255`: **完全不透明** (Opaque)。它是实心的，你看不到它背后的东西。
    *   `128`: 半透明。

### 3. 内存布局 (关键点)

这是理解你那段 CUDA/CuTe 代码的关键。

虽然我们在逻辑上把一个像素看作一个整体 `(R, G, B, A)`，但在计算机内存（特别是你代码处理的一维数组）中，它们通常是**交错排列 (Interleaved)** 的。

假设你有 2 个像素：
*   像素 0: 红色 `(255, 0, 0, 255)`
*   像素 1: 绿色 `(0, 255, 0, 255)`

在内存数组 `image` 中，它们是这样平铺的：

| 数组索引 (`idx`) | 0 | 1 | 2 | **3** | 4 | 5 | 6 | **7** | ... |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **通道** | R | G | B | **A** | R | G | B | **A** | ... |
| **像素归属** | <font color="red">像素 0</font> | <font color="red">像素 0</font> | <font color="red">像素 0</font> | <font color="red">像素 0</font> | <font color="
...

Let me reevaluate and take a different approach.



没问题，我接着刚才被截断的地方继续解释 **内存布局**，这对于理解你的代码至关重要。

### 3. 内存布局 (Memory Layout)

在你的代码中，图像数据被铺平成了一个巨大的一维数组。

假设有 2 个像素：
*   **像素 0 (红色)**: `R=255, G=0, B=0, A=255`
*   **像素 1 (绿色)**: `R=0, G=255, B=0, A=255`

在内存数组 `image` 中，它们是这样依次排列的：

| 数组索引 (`idx`) | 0 | 1 | 2 | **3** | 4 | 5 | 6 | **7** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **通道** | R | G | B | **A** | R | G | B | **A** |
| **数值** | 255 | 0 | 0 | **255** | 0 | 255 | 0 | **255** |
| **像素归属** | <----- 像素 0 -----> | | <----- 像素 1 -----> | |

**规律：** 每 4 个数据构成一个完整的像素。

### 4. 代码中的 `idx % 4 < 3` 是什么意思？

基于上面的排列，我们来看代码中的条件判断：

```python
if(idx % 4 < 3 ...):
    image[idx] = 255 - image[idx]
```

我们对索引 `idx` 取模 4 (`idx % 4`)，结果只可能是 0, 1, 2, 3。

*   **结果为 0**: 对应 **R (红)** -> `0 < 3` 成立 -> **反转**
*   **结果为 1**: 对应 **G (绿)** -> `1 < 3` 成立 -> **反转**
*   **结果为 2**: 对应 **B (蓝)** -> `2 < 3` 成立 -> **反转**
*   **结果为 3**: 对应 **A (Alpha)** -> `3 < 3` **不成立** -> **跳过**

这就是为什么你的代码能精确地只修改颜色，而不动透明度。

### 5. 为什么不反转 Alpha？

在图像处理中，“反转颜色”通常是指制作底片效果（黑变白，蓝变黄等）。

*   **R/G/B**: 决定了我们看到的颜色。反转它们会改变色相和亮度。
*   **Alpha**: 决定了像素的存在感（透明度）。
    *   如果你反转了 Alpha，原本**看不见的透明背景** (`A=0`) 会变成 **完全不透明的黑块/白块** (`A=255`)。
    *   原本**清晰的实心物体** (`A=255`) 会变成 **完全消失** (`A=0`)。

这通常不是我们想要的效果（除非你是想做某种特殊的蒙版反转），所以在常规的“滤镜”操作中，Alpha 通道通常保持不变。

这段代码使用了 **CuTe DSL** (CUTLASS 的 Python 接口) 来解决 LeetGPU 上的“颜色反转”挑战。

它的目标是将图像（以 RGBA 格式存储的一维数组）中的 R、G、B 分量进行反转（即 `255 - value`），但保持 Alpha（透明度）分量不变。

下面是对代码的详细解释：

### 1. 导入与常量定义 (Line 28-31)

```python
import cutlass
import cutlass.cute as cute

CONST_255_U8 = cute.Uint8(255)
```
*   导入了 `cutlass.cute` 库，允许在 Python 中编写类似 CUDA C++ 的内核代码。
*   定义了一个常量 `CONST_255_U8`，显式指定为 `Uint8` 类型。这是为了确保后续减法运算在 8 位无符号整数范围内进行。

### 2. GPU Kernel 函数 (Line 33-40)

这是在 GPU 线程上实际执行的逻辑。

```python
@cute.kernel
def kernel(image, width ,height):
    # 1. 计算线程的全局索引
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    blk_dim ,_,_ = cute.arch.block_dim()
    idx = bidx*blk_dim + tidx
    
    # 2. 核心逻辑判断
    if(idx%4<3 and idx < width*height*4):
        image[idx] = CONST_255_U8- image[idx]
```

*   **索引计算 (`idx`)**:
    *   代码使用了标准的 CUDA 索引计算模式：`blockIdx.x * blockDim.x + threadIdx.x`。
    *   这里把整个图像看作一个巨大的**一维字节数组**，长度为 `width * height * 4`。每个线程负责处理数组中的**一个字节**（即一个颜色分量），而不是一个像素。

*   **逻辑判断 (`if`)**:
    *   `idx < width * height * 4`: 边界检查，防止越界访问。
    *   `idx % 4 < 3`: 这是处理 RGBA 逻辑的关键。
        *   图像数据排列为：`[R, G, B, A, R, G, B, A, ...]`
        *   索引模 4 的结果：
            *   `0`: R (Red) -> `0 < 3` (True) -> 执行反转
            *   `1`: G (Green) -> `1 < 3` (True) -> 执行反转
            *   `2`: B (Blue) -> `2 < 3` (True) -> 执行反转
            *   `3`: A (Alpha) -> `3 < 3` (False) -> **跳过** (题目要求 Alpha 不变)

*   **执行反转**:
    *   `image[idx] = CONST_255_U8 - image[idx]`: 仅对 R, G, B 分量执行 `255 - current_value` 操作。

### 3. Host 端启动函数 (Line 43-51)

这是在 CPU 上运行的函数，负责配置和启动 GPU 内核。

```python
@cute.jit
def solve(image: cute.Tensor, width: cute.Int32, height: cute.Int32):
    block_dim = (256,1,1)

    # Grid 大小计算
    grid = (cute.ceil_div(width*height*4, 256),1,1)
    
    # 启动 Kernel
    kernel(image, width ,height).launch(
        grid = grid,
        block = block_dim,
    )
```

*   **`block_dim`**: 设置每个 Block 有 256 个线程。
*   **`grid`**: 计算需要多少个 Block。
    *   总元素数量是 `width * height * 4` (所有像素的所有分量)。
    *   使用 `cute.ceil_div` (向上取整除法) 确保即使总数不能被 256 整除，最后一个 Block 也能覆盖剩余元素。
*   **`.launch(...)`**: 按照计算出的 Grid 和 Block 维度启动 `kernel`。

### 总结

这种实现方式是一种**细粒度（Fine-grained）**的方法：
1.  它没有把每个像素当作一个整体（`uchar4` 或 `int`）来处理，而是把每个颜色分量（`uint8`）拆分给单独的线程。
2.  **优点**: 逻辑非常直观，索引计算简单。
3.  **缺点**: 存在 **Warp Divergence (线程束分歧)**。在同一个 Warp (32个线程) 中，处理 Alpha 分量的线程会闲置（因为 `if idx%4 < 3` 为假），而处理 RGB 的线程在工作。不过对于这种简单的计算密集度较低的任务，这种性能损耗通常是可以接受的。
"""