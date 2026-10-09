# Muon 接到数据并行时的 Layer-wise optimizer

Muon 的 Newton-Schulz 要看到一整张 Linear 权重的梯度。数据并行如果仍按元素把这张矩阵切到多张卡上，单卡算不出这次更新。

NVIDIA 的做法是在 Megatron Core 里换一种数据并行切分：每张矩阵整张分给某一个数据并行 rank，本卡做正交化，再用变长 all-gather 把更新后的权重收齐。Emerging-Optimizers 里的 `Muon` 类不做这件事。

场景、和按元素切分的对比、以及 `LayerWiseDistributedOptimizer` 怎么接在 Megatron DDP 上，写在：

[Layer-wise optimizer：数据并行里按整张矩阵切优化器状态](../../parallelism/ddp/layer_wise_optimizer.md)

本目录的算法笔记仍然是 [`muon_blog.md`](./muon_blog.md)、[`muon_emerging_optimizers.md`](./muon_emerging_optimizers.md) 和 [`gram_newton_schulz.md`](./gram_newton_schulz.md)。博客原文的本地摘录是 [`Advancing Emerging Optimizers`](../../../../markdowns/blog/Advancing_Emerging_Optimizers_for_Accelerated_LLM_Training_with_NVIDIA_Megatron.md)。张量并行下的 duplicated、distributed、blockwise 在那篇博客的 “Distributed Newton-Schulz” 一节，不在上面那篇数据并行笔记里展开。
