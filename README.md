# 学习CUDA的难点
+ 典型的知识的诅咒（The Curse of Knowledge）
+ 教材问题
    + 教材内容陈旧，很多教材还在讲CUDA 9
    + 基本不讲解Tensor Core编程、NCCL
    + 不介绍cutlass、cute
    + 不介绍debug和profile工具（如santizer或ncu）
+ 官方教程对初学者不友好
    + 官方文档常常不给完整代码。不知道如何使用CUDA特性。
    + cuda samples和cutlass examples有完整代码，但没有讲解。


# 应对
把能找到的CUDA代码、文章、文献全都汇总到一起，结合AI的解释学习CUDA。遇到不会的概念，通过全局搜索寻找代码和解释。

# 项目汇总

| 项目 | 文献 | 作者账号（知乎、X、微信公众号） |
| --- | --- | --- |
| [cudacodes](./third-party/cudacodes/softmax/README.md) | [Learning CUDA by optimizing softmax: A worklog](https://maharshi.bearblog.dev/optimizing-softmax-cuda/) | [mrsiipa](https://x.com/mrsiipa) |
| [cfx-article-src](./third-party/cfx-article-src/README.md) | [colfax_research](./notes/colfax_research/README.md) | [colfaxintl](https://x.com/colfaxintl) |
| [Cute-Learning](third-party/Cute-Learning/README.md) | [基于 CUTE 的 GEMM 优化【1】—— Baseline 实现](https://zhuanlan.zhihu.com/p/695063154)<br>[基于 CUTE 的 GEMM 优化【2】—— 高效 GEMM 实现，超越 Cublas 20%](https://zhuanlan.zhihu.com/p/696028389) | [水木皇工仔](https://www.zhihu.com/people/shui-mu-huang-gong-zi) |
| [cutlass-kernels](third-party/cutlass-kernels/README.md) | | [colfaxintl](https://x.com/colfaxintl) |
| [fast.cu](third-party/fast.cu/README.md) | [Outperforming cuBLAS on H100: a Worklog](notes/outperforming-cublas-on-h100-a-worklog/README.md) | [Pranjal Shankhdhar](https://www.linkedin.com/in/pranjal-shankhdhar-380461112) |
| [SGEMM_CUDA](third-party/SGEMM_CUDA/README.md) | [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog](https://siboehm.com/articles/22/CUDA-MMM) | |

# 注意
更新submodule时，不要使用--recursive。因为没有下载submodule的submodule。