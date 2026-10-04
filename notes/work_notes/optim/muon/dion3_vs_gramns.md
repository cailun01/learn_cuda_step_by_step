# Dion3 vs Gram Newton–Schulz

> Dion3 论文：[arXiv:2608.11612](https://arxiv.org/html/2608.11612) · 本地：[OCR 稿](../../../../markdowns/papers/Dion3-Full-Stack%20Orthogonal%20Updates.pdf_by_PaddleOCR-VL-1.6.md)
> Dion3 笔记：[`dion3.md`](./dion3.md)
> Gram NS blog：[tridao.me](https://tridao.me/blog/2026/gram-newton-schulz/) · 本地：[正文](../../../../markdowns/blog/Gram_Newton-Schulz_A_Fast_Hardware-Aware_Newton-Schulz_Algorithm_for_Muon.md) · [图](../../../../imgs/Gram_Newton-Schulz_imgs/)
> 实现：[microsoft/dion](https://github.com/microsoft/dion)、[Dao-AILab/gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz)
> 相关：[`muon_blog.md`](./muon_blog.md)

**Blog 只加速 Newton–Schulz 本身；Dion3 是整条优化器栈。** 两边重叠的是 Gram NS + 对称 GEMM。Dion3 另外改了更新规则和分布式通信。

作者有重叠（Zhang、Amsel、Chen、Dao）。Blog 更像论文第 4、5 节和第 B 附录的展开讲解。

## 范围

| | Blog（Gram NS） | Dion3 论文 |
|---|---|---|
| 改什么 | 只换 `polar` 的实现 | 算法 + kernel + 更新规则 + 通信 |
| 优化器名字 | **GramMuon** = Muon + Gram NS | **Dion3** |
| 轨迹变不变 | 几乎不变（有限精度差） | \(f=1\) 几乎不变；\(f<1\) 是新优化器 |
| 软件 | `gram-newton-schulz` + 对称 GEMM | 上面那套 **再加** `dion` |

Blog 自己的定位：Gram NS 与标准 NS **数学上相同**，所以能接几乎所有 Muon 变体。Dion 原文仍调用标准 NS；这篇 blog 加速的是 NS 黑盒。

## Blog 有、论文也有

这两项两边写的是同一套东西：

1. **Gram Newton–Schulz**：在 \(XX^\top\) 上迭代，矩形乘法只剩一头一尾。
2. **CuteDSL 对称 GEMM**：只算下三角。Hopper / Blackwell。

稳定做法也一样：半精度虚假负特征值 → 第 3 轮 restart → 用 float16。

Blog 把稳定性讲得更细：更多特征值图、特征向量漂移、restart 怎么选。还提到一份 **autotune 脚本**，给一组多项式系数找 restart 位置。论文把这些收进附录 B。

数字也对齐：\(T=5,\alpha=4\) 时约少 55% / 68% FLOP。正交化墙钟约 **1.5×–2×**。Kimi K2 那种扁专家矩阵上，blog 写「最多约 50%」。论文附录 A 对同一设定也写约 2×。

## 只有 Dion3 有

论文多出来的两层，blog 基本不谈：

**1. 选行更新（Dion3 规则）**  
每步只正交化 \(f\) 比例的行，error feedback 不衰减没选中的行。推荐 \(f=1/4\) 或 \(1/8\)。学习率按 \(\eta'=\eta/\sqrt{f}\) 缩放。这会改优化轨迹。论文里 \(f<1\) 的验证损失还略好。

**2. Megabatch / 分布式**  
同形状矩阵打成一批，通信轮次变成 \(O(1)\)。还可只同步被选中的子矩阵。`dion` 包管 FSDP2 / DDP。

叠加之后：大模型优化器步相对标准 Muon 约 **6×**（7B、4×GH200 上相对 AdamW 从约 26× 降到约 4×）。Blog 的 40%–50% 只覆盖前两项。

## 怎么选

- **只想换更快的 NS、不改 Muon 行为：** 看 [Gram NS blog](../../../../markdowns/blog/Gram_Newton-Schulz_A_Fast_Hardware-Aware_Newton-Schulz_Algorithm_for_Muon.md)，装 [`gram-newton-schulz`](https://github.com/Dao-AILab/gram-newton-schulz)。那就是 GramMuon。
- **还要压缩通信、或用 \(f<1\) 再砍计算：** 看 [Dion3 笔记](./dion3.md) / [论文](../../../../markdowns/papers/Dion3-Full-Stack%20Orthogonal%20Updates.pdf_by_PaddleOCR-VL-1.6.md)，装 [`dion`](https://github.com/microsoft/dion)。

包含关系可以写成：

```
Blog / GramMuon  =  Gram NS + 对称 kernel
Dion3            =  GramMuon + 选行 + megabatch
```

\(f=1\) 且开 megabatch 时，Dion3 就是分布式版 GramMuon。\(f<1\) 才是另一条优化路径。