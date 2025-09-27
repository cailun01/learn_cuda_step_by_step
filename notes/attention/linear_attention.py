import torch
import torch.nn.functional as F

def linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Linear Attention（Transformers are RNNs）详解 - 大师兄的文章 - 知乎
    https://zhuanlan.zhihu.com/p/719570478

    Linear attention with ELU kernel.
    Input shape: (batch, num_heads, seq_len, head_dim)
    """
    # Apply feature map: φ(x) = ELU(x) + 1
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0

    # Compute KV = φ(K)^T @ V  --> (B, H, D, D)
    kv = torch.matmul(phi_k.transpose(-2, -1), v)

    # Compute normalizer: Z = φ(Q) @ (sum_n φ(K_n))^T
    k_sum = phi_k.sum(dim=-2, keepdim=True)  # (B, H, 1, D)
    z = torch.matmul(phi_q, k_sum.transpose(-2, -1)) + eps  # (B, H, N, 1)

    # Compute output: (φ(Q) @ KV) / Z
    output = torch.matmul(phi_q, kv)
    output = output / z

    return output


def causal_linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Causal linear attention with ELU kernel.
    This implementation uses a cumulative sum (prefix scan) to ensure causality.
    It's equivalent to the recurrent formulation but can be computed in parallel.
    Input shape: (batch, num_heads, seq_len, head_dim)
    """
    # Apply feature map: φ(x) = ELU(x) + 1
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0

    # Numerator calculation:
    # At each position i, the numerator is φ(q_i) @ (sum_{j=1 to i} φ(k_j) @ v_j^T)

    # 1. Compute the outer product of φ(k) and v for each position.
    # We reshape k to (B, H, N, D, 1) and v to (B, H, N, 1, D) and then do a batched matmul.
    kv_outer_product = torch.matmul(phi_k.unsqueeze(-1), v.unsqueeze(-2))

    # 2. Compute the cumulative sum along the sequence length dimension.
    # The sequence dimension is the third one (index 2).
    cumulative_kv = torch.cumsum(kv_outer_product, dim=2)

    # 3. Multiply with φ(q) to get the numerator.
    # We reshape q to (B, H, N, 1, D) to perform a batched matmul with cumulative_kv.
    numerator = torch.matmul(phi_q.unsqueeze(-2), cumulative_kv).squeeze(-2)

    # Denominator calculation:
    # At each position i, the denominator is φ(q_i) @ (sum_{j=1 to i} φ(k_j))

    # 1. Compute the cumulative sum of φ(k).
    cumulative_k = torch.cumsum(phi_k, dim=2)

    # 2. Compute the dot product between φ(q) and the cumulative sum of φ(k).
    # This is done by element-wise multiplication and then summing over the last dimension.
    denominator = (phi_q * cumulative_k).sum(dim=-1, keepdim=True) + eps

    # Compute the final output
    output = numerator / denominator

    return output

"""
好的，我们来把 `causal_linear_attention` 函数的计算过程写成数学公式。

### 核心公式

设：
*   \( Q, K, V \) 分别是输入的查询（Query）、键（Key）、值（Value）矩阵，其中每一行是一个向量。
*   \( q_i, k_i, v_i \) 分别是第 \(i\) 个位置（token）对应的查询、键、值向量。
*   \( \phi(\cdot) \) 是一个核函数（特征映射），在代码中是 \( \phi(x) = \text{ELU}(x) + 1 \)。
*   \( o_i \) 是第 \(i\) 个位置对应的输出向量。

因果线性注意力的核心思想是，对于序列中的第 \(i\) 个位置，其输出 \(o_i\) 是通过一个归一化的加权和计算得出的，但这个加权和**只包含从位置 1 到位置 \(i\) 的信息**。

其计算公式如下：

\[ o_i = \frac{ \phi(q_i)^T \left( \sum_{j=1}^{i} \phi(k_j) v_j^T \right) }{ \phi(q_i)^T \left( \sum_{j=1}^{i} \phi(k_j) \right) + \epsilon } \]

这个公式利用了矩阵乘法的结合律 `(A @ B) @ C = A @ (B @ C)`，将标准注意力中 `softmax` 内的 `Q @ K^T` 操作拆开，从而避免了生成一个 `(seq_len, seq_len)` 的巨大中间矩阵。

---

### 公式分步解析

我们可以把上面的公式拆分成**分子（Numerator）**和**分母（Denominator）**两部分，这正好对应了代码中的计算步骤。

#### 1. 分子 (Numerator)

分子的计算公式为：
\[ \text{Numerator}_i = \phi(q_i)^T \left( \sum_{j=1}^{i} \phi(k_j) v_j^T \right) \]

这对应代码中的 `numerator` 变量，其计算过程如下：

*   **`kv_outer_product`**: 首先，计算每个位置 `j` 上键和值的**外积（outer product）**，即 \( \phi(k_j) v_j^T \)。这是一个 \( d \times d_v \) 的矩阵（其中 \(d\) 是 `head_dim`）。
    ```python
    kv_outer_product = torch.matmul(phi_k.unsqueeze(-1), v.unsqueeze(-2))
    ```
*   **`cumulative_kv`**: 然后，沿着序列长度的维度，计算这些外积矩阵的**累积和（cumulative sum）**。在第 `i` 个位置，我们就得到了和式 \( S_i = \sum_{j=1}^{i} \phi(k_j) v_j^T \)。
    ```python
    cumulative_kv = torch.cumsum(kv_outer_product, dim=2)
    ```
*   **`numerator`**: 最后，用第 `i` 个位置的查询向量 \( \phi(q_i)^T \) 左乘这个累积和矩阵 \( S_i \)，得到最终的分子。
    ```python
    numerator = torch.matmul(phi_q.unsqueeze(-2), cumulative_kv).squeeze(-2)
    ```

#### 2. 分母 (Denominator)

分母是归一化项，其计算公式为：
\[ \text{Denominator}_i = \phi(q_i)^T \left( \sum_{j=1}^{i} \phi(k_j) \right) + \epsilon \]

这对应代码中的 `denominator` 变量，其计算过程如下：

*   **`cumulative_k`**: 首先，计算键向量 \( \phi(k) \) 沿着序列长度维度的**累积和**。在第 `i` 个位置，我们得到 \( Z_i = \sum_{j=1}^{i} \phi(k_j) \)。
    ```python
    cumulative_k = torch.cumsum(phi_k, dim=2)
    ```
*   **`denominator`**: 然后，计算查询向量 \( \phi(q_i) \) 与这个累积和向量 \( Z_i \) 的**点积（dot product）**，并加上一个很小的数 \( \epsilon \) 防止除以零。
    ```python
    denominator = (phi_q * cumulative_k).sum(dim=-1, keepdim=True) + eps
    ```

#### 3. 最终输出

将分子和分母逐元素相除，就得到了第 `i` 个位置的最终输出 \( o_i \)。

\[ o_i = \frac{\text{Numerator}_i}{\text{Denominator}_i} \]

```python
output = numerator / denominator
```
"""

import torch
from torch import nn
from typing import Optional

# 从 linear_attention.py 导入我们写好的因果线性注意力函数
from notes.attention.linear_attention import causal_linear_attention


class CausalLinearAttention(nn.Module):
    """
    A PyTorch module for Causal Linear Attention.

    This module integrates the causal linear attention mechanism into a standard
    multi-head attention structure, including input projections for query, key,
    and value, and a final output projection. It is designed to be a drop-in
    replacement for a standard attention layer in a decoder-style transformer.
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim or hidden_size // num_heads
        self.inner_dim = self.num_heads * self.head_dim

        # Input projection layers
        self.q_proj = nn.Linear(self.hidden_size, self.inner_dim)
        self.k_proj = nn.Linear(self.hidden_size, self.inner_dim)
        self.v_proj = nn.Linear(self.hidden_size, self.inner_dim)
        # Output projection layer
        self.o_proj = nn.Linear(self.inner_dim, self.hidden_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
    ):
        bsz, q_len, _ = hidden_states.size()

        # 1. Project and reshape Q, K, V
        # The output shape is (bsz, num_heads, q_len, head_dim)
        query_states = (
            self.q_proj(hidden_states)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 2. Compute causal linear attention
        # The output shape is (bsz, num_heads, q_len, head_dim)
        attn_output = causal_linear_attention(query_states, key_states, value_states)

        # 3. Reshape and project the output
        # First, reshape to (bsz, q_len, inner_dim)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(bsz, q_len, self.inner_dim)
        )
        # Then, apply the output projection
        attn_output = self.o_proj(attn_output)

        return attn_output