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

我们可以把上面的公式拆分成 **分子（Numerator）** 和 **分母（Denominator）** 两部分，这正好对应了代码中的计算步骤。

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