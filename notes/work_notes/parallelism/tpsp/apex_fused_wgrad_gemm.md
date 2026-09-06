# APEX `gradient_accumulation_fusion` 的 wgrad GEMM 实现讲解

这篇笔记讲解下面三个来自 APEX 的源文件：

- `/home/cailun/codes/deep_learning/mlsys/apex/csrc/megatron/fused_weight_gradient_dense.cpp`
- `/home/cailun/codes/deep_learning/mlsys/apex/csrc/megatron/fused_weight_gradient_dense_cuda.cu`
- `/home/cailun/codes/deep_learning/mlsys/apex/csrc/megatron/fused_weight_gradient_dense_16bit_prec_cuda.cu`

它们为 Megatron-LM 中 `gradient_accumulation_fusion` 提供了两个关键接口：

- `wgrad_gemm_accum_fp32`
- `wgrad_gemm_accum_fp16`

在 `megatron/core/tensor_parallel/layers.py` 里，当 `LinearWithGradAccumulationAndAsyncCommunication.backward()` 开启融合路径时，会调用：

- `fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(...)`
- `fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(...)`

其中：

- `fp32` 路径把权重梯度累加到 `float32` 的 `main_grad`
- `fp16` 路径既用于 `float16`，也用于 `bfloat16`

## 1. 先说一个最重要的结论

虽然这些文件名里有 `cuda.cu`，很多人第一反应会以为这里实现了一个手写的 `__global__` CUDA kernel，但这几份代码实际上 **没有手写 GEMM kernel**。

它们做的核心事情是：

1. 用 PyBind 把函数暴露给 Python
2. 把高维输入 reshape 成 2D
3. 根据 dtype 分派到不同模板实例
4. 调用 `cublasGemmEx`
5. 用 `beta = 1.0` 把 GEMM 结果直接累加到现有 `d_weight`

也就是说，真正的“kernel”是由：

- cuBLAS
- Tensor Core

在底层启动的，而不是这几份代码自己实现的 block / warp 级 GEMM。

因此更准确的描述是：

> 这几个文件实现的是 APEX 的 fused weight-gradient accumulation 的 **C++/CUDA 封装层**，核心数值计算由 `cublasGemmEx` 完成。

这点非常重要，因为它决定了我们应该怎样理解“fusion”：

- 不是“APEX 自己写了一个新的 GEMM kernel”
- 而是“把权重梯度 GEMM 直接写进主梯度 buffer，省掉额外的梯度加法步骤”

## 2. 它和 Megatron 中 `gradient_accumulation_fusion` 的关系

前面在 `layers.py` 中我们已经看到，TP backward 里有这样一段逻辑：

- 如果 `weight.main_grad.dtype == torch.float32`，调用 `wgrad_gemm_accum_fp32(...)`
- 如果 `weight.main_grad.dtype in (torch.float16, torch.bfloat16)`，调用 `wgrad_gemm_accum_fp16(...)`

这意味着 APEX 这边承担的是：

- 给定 `input`
- 给定 `grad_output`
- 给定一个已经存在的 `weight.main_grad`

直接做：

$$
\text{main\_grad} \mathrel{+}= \text{grad\_output}^T \cdot \text{input}
$$

传统非融合路径则通常是：

1. 先算出一个临时 `grad_weight`
2. 再额外执行一次 `main_grad.add_(grad_weight)`

而这里融合后的思路是：

1. 直接把 GEMM 的输出累加到 `main_grad`
2. 省掉临时 `grad_weight`
3. 省掉额外的加法 kernel

所以这里的 “fusion” 本质上是：

- **weight gradient compute**
- **gradient accumulation**

融合到同一个 GEMM 调用里。

## 3. 先看最外层：`fused_weight_gradient_dense.cpp`

这个文件很短，但它定义了 Python 侧能看到的接口。

里面只做了两件事：

1. 声明两个 CUDA stub
2. 用 `PYBIND11_MODULE` 暴露给 Python

暴露出来的函数名是：

- `wgrad_gemm_accum_fp32`
- `wgrad_gemm_accum_fp16`

注意这里没有单独暴露一个 `wgrad_gemm_accum_bf16`。  
也就是说：

- bf16 路径在 Python 接口层并没有一个独立名字
- 它和 fp16 共用 `wgrad_gemm_accum_fp16`

这和 `layers.py` 中的调用方式是一致的：  
Megatron 对 `float16` 和 `bfloat16` 共用同一个 16-bit accumulation 入口。

## 4. `fused_weight_gradient_dense_cuda.cu`：FP32 累加版本

这个文件实现的是：

- 输入可以是 `float` / `half` / `bfloat16`
- 输出累加缓冲区 `d_weight` 是 `float`

也就是：

- 低精度输入
- FP32 累加

这是训练中最常见也最稳妥的主梯度存储方式。

### 4.1 三个 `gemmex_wrapper` 重载

文件一开始定义了三个同名的 `gemmex_wrapper(...)`：

1. `at::BFloat16* A, at::BFloat16* B, float* C`
2. `at::Half* A, at::Half* B, float* C`
3. `float* A, float* B, float* C`

它们的共同点是：

- 都调用 `cublasGemmEx`
- 输出 `C` 都是 `float`
- compute type 也都是 `CUDA_R_32F`
- 算法都使用 `CUBLAS_GEMM_DEFAULT_TENSOR_OP`

这说明：

- 即使输入是 half / bf16，权重梯度的累加仍然放在 FP32 中
- 这是典型 mixed precision 训练里的“低精度乘，高精度累加”思路

### 4.2 `alpha = 1.0`, `beta = 1.0` 是整个 fusion 的关键

在 `wgrad_gemm_accum_fp32_cuda(...)` 里：

- `alpha = 1.0`
- `beta = 1.0`

调用形式本质上是：

$$
C = \alpha A B^T + \beta C
$$

也就是：

$$
d\_weight = input \cdot d\_output^T + d\_weight
$$

注意这里不是覆盖，而是累加。

这正是 `gradient_accumulation_fusion` 的核心：

- 不是“算出 wgrad”
- 而是“把这次 microbatch 的 wgrad 累加进现有主梯度”

如果这里 `beta` 是 `0.0`，那就只是普通 GEMM；  
正因为 `beta = 1.0`，它才真正实现了 accumulation fusion。

### 4.3 数学形状怎么对应

代码里调用 `cublasGemmEx` 时传入的是：

- `m = in_dim`
- `n = out_dim`
- `k = hidden_dim`

其中：

- `input_2d.shape = [hidden_dim, in_dim]`
- `d_output_2d.shape = [hidden_dim, out_dim]`
- `d_weight.shape = [out_dim, in_dim]`

再结合：

- `transa = CUBLAS_OP_N`
- `transb = CUBLAS_OP_T`

它做的是：

$$
C_{in\_dim \times out\_dim} = A_{hidden\_dim \times in\_dim}^T ? 
$$

但要注意 cuBLAS 使用列主序解释，而 PyTorch tensor 默认是行主序。  
这类 wrapper 通常利用“行主序矩阵等价于列主序转置解释”来把 PyTorch 中的：

$$
\text{grad\_weight} = \text{grad\_output}^T \cdot \text{input}
$$

映射到一次 `cublasGemmEx` 调用中。

对于阅读源码来说，最重要的不是死抠 cuBLAS 的列主序细节，而是知道：

- 这次 GEMM 的输入是 `input_2d` 和 `d_output_2d`
- 目标是把它们乘起来后累加到 `d_weight`
- `d_weight` 的逻辑含义就是权重梯度缓冲区

### 4.4 为什么先把输入 reshape 成 2D

stub 里先做：

- 如果 `input.dim() > 2`，则 `input.view({-1, last_dim})`
- 如果 `d_output.dim() > 2`，则 `d_output.view({-1, last_dim})`

这是因为线性层前向通常处理的是：

- `[sequence, batch, hidden]`

而权重梯度 GEMM 更自然的形状是：

- `[tokens, in_dim]`
- `[tokens, out_dim]`

也就是把前面的若干维合并成一个大的 batch 维。  
在 Transformer 语境下，这个 `hidden_dim` 实际上更像：

- `tokens = sequence * batch`

所以这里的 `hidden_dim` 命名并不表示模型 hidden size，而是 GEMM 的“样本数 / 批量维”。

## 5. `fused_weight_gradient_dense_16bit_prec_cuda.cu`：16-bit 累加版本

这个文件实现的是：

- 输入是 `half` 或 `bfloat16`
- 输出 `d_weight` 也是 `half` 或 `bfloat16`

也就是：

- 16-bit 输入
- 16-bit 输出存储
- 但内部 compute type 仍然是 `CUDA_R_32F`

这点很关键。

### 5.1 它为什么还叫 `fp16`，却也支持 bf16

文件名和导出函数名都用了 `fp16`，但代码实际上有两个 wrapper：

1. bf16 版本
2. fp16 版本

并且在 dispatch 时用的是：

- `DISPATCH_HALF_AND_BFLOAT`

这说明：

- 这里的 `fp16` 更像是“16-bit precision path”的历史命名
- 不是字面上只支持 IEEE FP16

所以在 Megatron 里，当 `main_grad.dtype == torch.bfloat16` 时，它同样会走这个 `wgrad_gemm_accum_fp16` 入口。

### 5.2 这里的 accumulation 语义和 FP32 版本完全一样

同样设置了：

- `alpha = 1.0`
- `beta = 1.0`

所以数学上仍然是：

$$
d\_weight \mathrel{+}= \text{grad\_output}^T \cdot \text{input}
$$

只不过这次输出缓冲区 `d_weight` 自身是 16-bit。

### 5.3 compute type 依然是 FP32

不管是 bf16 wrapper 还是 fp16 wrapper，这里 `cublasGemmEx` 都传了：

- `computeType = CUDA_R_32F`

这意味着：

- 乘法和累加在 Tensor Core 路径上以 FP32 计算精度执行
- 但最终结果写回到 `at::Half` 或 `at::BFloat16` 的 `d_weight`

所以它不是“纯 16-bit 算和累加”，而是：

- 16-bit 输入
- FP32 compute
- 16-bit output storage

这是一种常见但需要谨慎理解的混合精度路径。

## 6. 为什么说这些文件“没有自己写 kernel”

很多人看到 `.cu` 文件，会下意识找：

- `__global__`
- `dim3 grid`
- `dim3 block`
- shared memory
- warp-level tile

但这三份文件里没有这些东西。

真正出现的 CUDA 层对象只有：

- `cublasHandle_t`
- `cudaStream_t`
- `cublasGemmEx(...)`

所以如果严格说“实现了两个 cuda kernel”，这个说法并不准确。更准确的说法是：

- 它们实现了 **两个 CUDA 扩展入口**
- 每个入口内部调用了 cuBLAS 的 GEMM kernel

也就是说：

- APEX 自己写的是封装层
- cuBLAS 写的是实际执行矩阵乘法的 kernel

这个区分非常重要，因为它解释了为什么这些代码很短，但性能却很好：

- 因为重活不是它自己做的，而是交给了高度优化的 cuBLAS Tensor Core 实现

## 7. 所谓 fusion，究竟“融”掉了什么

这里最容易误解的地方是：  
很多人会以为 fusion 意味着“把两个数学操作写进一个手写 kernel”。  
但这里的 fusion 更准确地说是：

### 7.1 它融合的是“GEMM 结果写回 + 梯度累加”

普通流程是：

1. 调一次 GEMM 得到临时 `grad_weight`
2. 再调用一个加法 kernel：
   - `main_grad.add_(grad_weight)`

融合流程则是：

1. 直接调用一次 GEMM
2. 用 `beta = 1.0` 让输出写进已有的 `main_grad`

于是省掉了：

- 一个临时 wgrad tensor
- 一个独立的加法 kernel
- 一次额外的读写显存流量

### 7.2 它没有融合 dgrad 通信

要注意，这里的 fusion 只针对 **wgrad accumulation**。

它并没有把：

- dgrad all-reduce
- wgrad GEMM

合成一个单一 CUDA kernel。

Megatron 的策略是：

1. TP backward 先发起 dgrad 异步 all-reduce
2. 同时调用这个 fused wgrad GEMM
3. 最后等待通信完成

所以“重叠”发生在：

- 异步 NCCL 通信
- cuBLAS GEMM

之间，而不是在 APEX 手写 kernel 内部。

## 8. 这些接口为什么适合 Megatron 的 `main_grad`

前面 DDP / TP 笔记都强调过一个核心概念：

- `weight.main_grad`

Megatron 希望尽量让梯度直接进入主梯度缓冲区，而不是先落到 `weight.grad` 再搬运。

而 APEX 这里的接口刚好满足这个需求：

- 第三个参数 `d_weight` 不是临时输出
- 它就是目标缓冲区

因此在 `layers.py` 中，Megatron 可以直接写：

- `fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(total_input, grad_output, weight.main_grad)`

或者：

- `fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16(total_input, grad_output, weight.main_grad)`

这正好把 TP backward 和 DDP 的 grad buffer 体系接起来了。

## 9. 这三个文件分别扮演什么角色

如果从分层角度看，可以把它们理解成下面三层。

### 9.1 `fused_weight_gradient_dense.cpp`

角色：

- Python 绑定层

职责：

- 把两个 CUDA stub 导出成 Python 可调用函数

### 9.2 `fused_weight_gradient_dense_cuda.cu`

角色：

- FP32 主梯度累加路径

职责：

- 支持 float / half / bf16 输入
- 输出累加到 float32 `d_weight`

### 9.3 `fused_weight_gradient_dense_16bit_prec_cuda.cu`

角色：

- 16-bit 主梯度累加路径

职责：

- 支持 half / bf16 输入
- 输出累加到同 dtype 的 16-bit `d_weight`

## 10. dtype 路径怎么选

这几个文件里的 dtype 路径可以总结成下面这样。

### 10.1 `wgrad_gemm_accum_fp32`

输入支持：

- `float`
- `half`
- `bfloat16`

输出：

- `float`

适用场景：

- `weight.main_grad` 是 FP32

### 10.2 `wgrad_gemm_accum_fp16`

输入支持：

- `half`
- `bfloat16`

输出：

- 与输入同为 `half` 或 `bfloat16`

适用场景：

- `weight.main_grad` 是 FP16 或 BF16

### 10.3 dispatch 宏起什么作用

这里用到的宏来自：

- `/home/cailun/codes/deep_learning/mlsys/apex/csrc/type_shim.h`

例如：

- `DISPATCH_FLOAT_HALF_AND_BFLOAT`
- `DISPATCH_HALF_AND_BFLOAT`

它们的作用是：

- 根据 `input_2d.scalar_type()` 在 C++ 模板层选择正确的 `scalar_t`

这样 Python 侧只需要调一个函数名，底层就能自动走到对应的数据类型实例。

## 11. 这几个实现的性能优势到底来自哪里

如果把它们和朴素实现对比，性能收益主要来自三点。

### 11.1 直接用 cuBLAS Tensor Core GEMM

最核心的乘法本来就是 GEMM，交给 cuBLAS 是最自然的高性能选择。

### 11.2 避免单独的梯度加法 kernel

通过 `beta = 1.0`，把 accumulation 融入 GEMM 输出。

### 11.3 避免中间临时 wgrad tensor

结果直接写进目标 `main_grad` buffer，减少一次显存写入和一次后续读取。

所以其性能本质不是来自“手写了一个比 cuBLAS 更快的 kernel”，而是来自：

- 使用了高度优化的 cuBLAS GEMM
- 同时省掉了额外的内存流量和加法步骤

## 12. 这类实现的局限和风险

虽然它很快，但也有一些使用前提。

### 12.1 强依赖张量形状和布局符合 GEMM 预期

它假定：

- `input` 最后一维是 `in_dim`
- `d_output` 最后一维与权重输出维匹配
- reshape 成 2D 后逻辑正确

如果上层传入张量布局不合适，这种底层接口不会像高层 PyTorch 那样给你很多保护。

### 12.2 接口本身只负责 wgrad accumulation

它不负责：

- dgrad all-reduce
- hook 管理
- DDP bucket 调度

这些都由 Megatron 外层系统完成。

### 12.3 bf16 路径名字容易误导

虽然接口叫 `fp16`，但它同时处理 bf16。  
阅读代码时如果只看函数名，不看 dispatch 和 wrapper，很容易误解。

## 13. 从源码阅读角度，最值得抓住的三件事

如果你以后重读这些文件，最重要的是抓住下面三点。

### 13.1 它不是自写 GEMM kernel，而是 cuBLAS 封装

不要把精力浪费在寻找并不存在的 block / warp tile 逻辑上。

### 13.2 fusion 的关键在 `beta = 1.0`

这是 accumulation 能直接发生在输出缓冲区上的根本原因。

### 13.3 `d_weight` 的语义是“已有主梯度缓冲区”

这决定了它能和 Megatron 的 `weight.main_grad` 无缝对接。

## 14. 一句话总结

可以把这三个 APEX 文件概括为：

> 它们并没有手写一个新的权重梯度 CUDA kernel，而是把权重梯度 GEMM 封装成对 `cublasGemmEx` 的调用，并利用 `beta = 1.0` 把 GEMM 输出直接累加到 `main_grad`。这样就把 “wgrad compute + grad accumulation” 融合成一次高性能 Tensor Core GEMM。

如果你后面继续深挖，最自然的下一步是把这篇笔记和 `row_and_column_parallel_linear.md` 里的 `LinearWithGradAccumulationAndAsyncCommunication.backward()` 对照起来看。那时你会非常清楚：

- Megatron 什么时候发起 dgrad all-reduce
- APEX 什么时候接手 wgrad accumulation
- `main_grad` 又是如何把 TP 和 DDP 串起来的
