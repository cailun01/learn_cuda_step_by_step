# What is PermutationMNK in TiledMMA in CUTLASS 3.4 changes?
[[QST] What is PermutationMNK in TiledMMA in CUTLASS 3.4 changes? · NVIDIA/cutlass · Discussion #1345](https://github.com/NVIDIA/cutlass/discussions/1345)

[cute 之 MMA抽象](https://zhuanlan.zhihu.com/p/663092747)提到了PermutationMNK的问题。

Thanks for the question, my update to the CuTe documentation and examples is still pending but should be available soon.

The easiest way to think about it is that the Permutation parameter is a Tiler for the MNK modes of the MMA. That is, it is a set of three layouts that are applied to the M-mode, N-mode, and K-mode individually before applying the TV-layouts and projective slicing. These layouts can act to permute the M-mode, N-mode, and K-mode individually to make the TV-partitioning patterns more manageable/intuitive and effectively interleave individual MMAs.
