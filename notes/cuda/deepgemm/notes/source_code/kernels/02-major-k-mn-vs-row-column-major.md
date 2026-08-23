# 02 — 背景：CuTe K/MN-major 与 row/column-major

> **读者**：不熟悉 CUTLASS/CuTe 命名、但在读 DeepGEMM 源码或 [Layout 系列](../scaffolding/08-utils-layout.md) 的开发者。  
> **范围**：只讲 DeepGEMM 实际用到的 **`cute::UMMA::Major`**（SM100；SM90 等价 **`cute::SM90::GMMA::Major`**）与 PyTorch stride 的对应关系。  
> **不展开**：CuTe `Layout` 代数、`logical_divide` 等（DeepGEMM 几乎不用，见 [00-cutlass-cute-primer §3](../../plan/00-cutlass-cute-primer.md#3-两个layout-不要混淆)）。

---

## 1. 一句话

**K-major / MN-major 描述的是：在 GEMM 矩阵的二维视图 `(MN, K)` 里，哪一维在内存中最连续。**

| CuTe `Major` | 内存上连续的一维 | 对 `(MN, K)` 张量（最后一维是 K） |
|--------------|------------------|-----------------------------------|
| **`K`** | **K**（`stride(-1) == 1`） | 沿 K 走步长 1 → 等价于该矩阵的 **row-major（行主序）** |
| **`MN`** | **MN**（`stride(-2) == 1`） | 沿 M/N 走步长 1 → 等价于该矩阵的 **column-major（列主序）** |

更精确地说，CUTLASS 文档常写 **M-major / N-major / K-major**：A 的外层自由维是 M，B 的外层自由维是 N。`cute::UMMA::Major::MN` 是 descriptor 层把这两种「外层自由维连续」合并成一个枚举；在 DeepGEMM 的 A/B 判定里，可以统一记成 `(MN, K)`。

DeepGEMM 的判定代码（[`csrc/utils/layout.hpp`](../../../csrc/utils/layout.hpp)）：

```21:24:csrc/utils/layout.hpp
static cute::UMMA::Major get_major_type_ab(const torch::Tensor& t) {
    major_check(t);
    return t.stride(-1) == 1 ? cute::UMMA::Major::K : cute::UMMA::Major::MN;
}
```

CuTe 枚举（[`cute/arch/mma_sm100_desc.hpp`](../../../third-party/cutlass/include/cute/arch/mma_sm100_desc.hpp)）：

```cpp
enum class Major : uint8_t { K = 0, MN = 1 };
```

---

## 2. 为什么叫 K / MN，不叫 row / column？

GEMM 里不同矩阵的「行」含义不同：

| 矩阵 | 逻辑形状 | DeepGEMM 说的 **MN 维** | **K 维** |
|------|----------|-------------------------|----------|
| **A** | `(M, K)` | M | K |
| **B**（NT 路径常见） | `(N, K)` | N | K |
| **C / D** | `(M, N)` | M（`-2`） | N（`-1`，但 **不是**  contraction 的 K） |

CuTe / WGMMA / UMMA 硬件文档统一用 **contracting 维 = K**、**batch/自由维 = MN**，避免「A 的行 / B 的行」混称。  
DeepGEMM 对 A/B 只看 **最后两维** `(mn, k)`，与 batch / group 维无关。

---

## 3. 与 row-major / column-major 的对照

以下均指 **PyTorch 2D 张量** `t.shape == (mn, k)`，`major_check` 要求 `stride(-2)==1` 或 `stride(-1)==1`（二者之一，即无 general strided 斜切）。

### 3.1 对照表

| 存储习惯 | 典型 stride `(stride(-2), stride(-1))` | CuTe Major | 谁连续 |
|----------|----------------------------------------|------------|--------|
| **Row-major**（C / NumPy / PyTorch contiguous 默认） | `(k, 1)` | **K** | K |
| **Column-major**（Fortran / MATLAB 列主） | `(1, mn)` | **MN** | MN |
| 同一逻辑 `(mn,k)` 的转置物理存储 / MN 连续视图 | `(1, mn)` | **MN** | MN |

**记忆**：对 `(mn, k)` 矩阵，**K-major = row-major，MN-major = column-major**。  
CuTe 用 contraction 维名字，不用 row/column 字眼。

注意不要把 **`.T` 操作本身** 和 **同一逻辑矩阵的物理布局** 混在一起：`t.T` 会改变张量的逻辑 shape。DeepGEMM 最终只看传入张量最后两维的 stride；只要当前解释为 `(mn,k)` 时 `stride(-2)==1`，就是 MN-major。

### 3.2 小例子：A 为 `(M, K) = (4, 8)`

逻辑元素 `A[m, k]`，**row-major / K-major**（contiguous）：

```text
内存顺序: (0,0)(0,1)…(0,7)(1,0)…(3,7)
stride = (8, 1)  →  stride(-1)=1  →  K-major
```

**column-major / MN-major**（MN 连续）：

```text
内存顺序: (0,0)(1,0)(2,0)(3,0)(0,1)…(3,7)
stride = (1, 4)  →  stride(-2)=1  →  MN-major
```

同一逻辑矩阵，两种 layout 元素顺序不同；GEMM kernel + TMA descriptor 必须与实际 stride 一致。

### 3.3 输出 C / D：DeepGEMM 单独规定

C/D 不是 `(mn, k)` 而是 `(M, N)`。库 **强制 row-major 输出**（最后一维 N 连续）：

```26:29:csrc/utils/layout.hpp
static void check_major_type_cd(const torch::Tensor& t) {
    // NOTES: the library only supports row-major output layouts
    major_check(t);
    DG_HOST_ASSERT(t.stride(-1) == 1);
}
```

这里没有 K/MN 术语——就是 **N 连续**，即 `(M, N)` 的 row-major。

---

## 4. TMA 视角：inner / outer 维

Host 建 TMA 描述符时，DeepGEMM 把 **连续维 = inner box 的一维**（[`runtime_utils.hpp`](../../../csrc/jit_kernels/impls/runtime_utils.hpp)）：

```14:19:csrc/jit_kernels/impls/runtime_utils.hpp
static std::pair<int, int> get_inner_outer_dims(const cute::UMMA::Major& major, const int& k, const int& mn) {
    return major == cute::UMMA::Major::K ? std::make_pair(k, mn) : std::make_pair(mn, k);
}
static int get_non_contiguous_dim(const cute::UMMA::Major& major) {
    return major == cute::UMMA::Major::K ? -2 : -1;
}
```

| Major | TMA inner 维（box 内连续） | TMA outer 维（跨步进） |
|-------|---------------------------|------------------------|
| K | K | MN |
| MN | MN | K |

TMA 一次搬一个 **inner 连续** 的 tile；Major 告诉硬件哪边是 inner。

---

## 5. DeepGEMM 里谁要求哪种 Major？

### 5.1 矩阵 A / B（FP8 / FP4 / BF16）

| 场景 | A / B Major | 源码 / 说明 |
|------|-------------|-------------|
| **SM90 FP8** | A、B 均 **K-major** | `fp8_requires_k_major()`；1d2d 等 `DG_HOST_ASSERT(major_a/b == K)` |
| **普通 BF16 GEMM（SM90 / SM100）** | A、B 按实际 stride 推断，K 或 MN 均可 | `bf16_gemm_nt` 调 `get_major_type_ab(a/b)`，再传给 `sm90_bf16_gemm` / `sm100_bf16_gemm` |
| **普通 SM100 FP8 / FP4** | **K 或 MN 均可** | 四布局 `nt/nn/tn/tt`；测试里 `MajorTypeAB` 枚举两种 |
| **m-grouped A**（多 group） | A 必须 **K-major** | `make_tma_a_desc`：`num_groups>1` 时 `assert(major==K)` |
| **m-grouped masked** | A、B 通常都要求 **K-major** | API 入口有 `major_a == K and major_b == K` 断言 |

SM90 上最常见的 **`fp8_gemm_nt`**：A `(M,K)`、B `(N,K)` 若均为 **PyTorch contiguous**，则均为 **K-major**（README 所称 NT 的 row-major A +「逻辑上 transposed B」并不改变 **stride 判定**——contiguous 的 `(N,K)` 仍是 K-major）。

CUTLASS 3.x 文档里的核心说法是：统一把输入看成 `[M/N, K, L]`，**K-major** 表示第 1 个输入内层 K mode 连续，**MN-major** 表示第 0 个外层 mode 连续。若从 CUTLASS 2.x `RowMajor` / `ColumnMajor` tag 映射过来，要注意 B 在 2.x BLAS 语境里常写成 `K x N`：A `RowMajor` → K-major，A `ColumnMajor` → M-major；B `RowMajor`（`K x N`）→ N-major，B `ColumnMajor`（`K x N`）→ K-major。DeepGEMM 直接绕过这些 tag，用传入 PyTorch tensor 的最后两维 stride 推出 `Major::K` 或 `Major::MN`。

测试里 cuBLAS 对照（[`tests/test_fp8_fp4.py`](../../../tests/test_fp8_fp4.py)）：

```python
major_opt  = 'N' if major_a.is_k_major() else 'T'   # A
major_opt += 'T' if major_b.is_k_major() else 'N'   # B
```

K-major → cuBLAS **N**（未转置）；MN-major → **T**（转置）。

### 5.2 Scaling factor（SF）— 几乎总是 **MN-major**

TMA 读 SF 时 Host **写死** MN（[`make_tma_sf_desc`](../../../csrc/jit_kernels/impls/runtime_utils.hpp)）：

```253:253:csrc/jit_kernels/impls/runtime_utils.hpp
    DG_HOST_ASSERT(major == cute::UMMA::Major::MN);
```

SF 逻辑 shape `(mn, sf_k)`，期望 **`stride(-2)==1`**，`stride(-1)==tma_aligned_mn`——即 **MN 连续**，与 A/B 默认 contiguous **相反**。  
因此需要 [`smxx_layout.cuh`](../../../deep_gemm/include/deep_gemm/impls/smxx_layout.cuh) 做 transform（导读 [11 §0](../scaffolding/11-smxx-layout-kernels.md#0-问题背景为什么需要-layout-kernel)）。

**注意**：SF 的「MN-major」与 A 的「MN-major」是 **同一套 stride 语言**，但 SF **几乎从不** 取 K-major；A/B 在 SM90 FP8 路径上基本要求 K-major，而普通 BF16 dense GEMM 与 SM100 dense GEMM 可以按实际 stride 取 K 或 MN。

---

## 6. 三个「layout」别混

| 名字 | 是什么 | 例子 |
|------|--------|------|
| **CuTe `Major`** | A/B/SF 最后两维谁连续 | `get_major_type_ab` |
| **DeepGEMM SF layout** | recipe、UE8M0 pack、TMA 对齐 | [08-utils-layout](../scaffolding/08-utils-layout.md)、[09-apis-layout](../scaffolding/09-apis-layout.md) |
| **Heuristics `Layout`** | tile 配置 `block_m/n/k`、swizzle | [04-heuristics-config](../scaffolding/04-heuristics-config.md) |
| **GEMM 后缀 nt/nn/tn/tt** | 相对 NT 主路径 A/B **逻辑转置** | [01-api-bindings §4](./01-api-bindings.md#4-命名约定gemm-族) |

`fp8_gemm_nt` 的 **nt** 说的是 **算子语义**（`D = A @ B.T`），不是直接等于「A row-major、B col-major」八个字；**最终以 tensor stride 推出的 `Major` 为准**。

---

## 7. 从 PyTorch 操作到 Major

| 你做的事 | 对 `(mn, k)` 的 Major |
|----------|------------------------|
| `t` contiguous | **K** |
| 构造一个最后两维 `stride(-2)==1`、`stride(-1)==mn_aligned` 的视图 / tensor | **MN** |
| `t.T.contiguous()` 再 `t.T`（利用视图保留 MN 连续物理布局） | **MN**（`test_layout` 里测 SF pack 的 trick） |
| `t.mT` / 物理转置使 `stride(-2)==1` | **MN** |
| 3D batch `(G, mn, k)` contiguous | 最后两维仍是 **K**（`stride(-1)==1`） |

判定 **只看 stride**，不看 `.is_contiguous()` 的全局标志：非 contiguous 但 `stride(-2)==1` 仍可能是 MN-major。  
这是 DeepGEMM 针对 PyTorch 2D/3D tensor 的简化判定；通用 CuTe `Layout` 可能有多模态 stride，CUTLASS 文档建议用 `is_major<...>()` / `is_k_major()` 一类 helper，而不是手写 `get<0>(stride)==1`。

---

## 8. 数据流简图

```mermaid
flowchart LR
  subgraph pytorch [PyTorch 张量 最后两维 mn x k]
    RM["contiguous\nstride k,1"]
    CM["MN 连续\nstride 1,mn"]
  end
  subgraph cute [CuTe Major]
    KMAJ["Major::K"]
    MNMAJ["Major::MN"]
  end
  subgraph hw [DeepGEMM 消费]
    AB["A/B TMA\ninner=K 或 MN"]
    SF["SF TMA\n固定 MN-major"]
    CD["C/D 输出\nstride -1 = 1"]
  end
  RM --> KMAJ --> AB
  CM --> MNMAJ --> AB
  CM --> MNMAJ --> SF
  RM -->|"layout kernel 变换"| MNMAJ --> SF
```

---

## 9. 自检

- [ ] 能根据 `stride(-1)` / `stride(-2)` 说出 K-major 还是 MN-major  
- [ ] 能说明对 `(mn,k)`：**K-major ≈ row-major，MN-major ≈ column-major**  
- [ ] 能解释 SF 为何通常是 MN-major，而 SM90 的 A/B 通常是 K-major  
- [ ] 能区分 CuTe `Major`、SF layout recipe、heuristics `Layout`、GEMM `nt/nn` 后缀  
- [ ] 知道 C/D 只检查 `stride(-1)==1`（row-major 输出）

---

## 10. 延伸阅读

| 文档 | 内容 |
|------|------|
| [00-cutlass-cute-primer §3–§4](../../plan/00-cutlass-cute-primer.md) | DeepGEMM 里 CuTe 最小集 |
| [08-utils-layout.md](../scaffolding/08-utils-layout.md) | `get_major_type_ab`、`fp8_requires_k_major` |
| [11-smxx-layout-kernels §0](../scaffolding/11-smxx-layout-kernels.md#0-问题背景为什么需要-layout-kernel) | SF 为何要 MN-major transform |
| [09a-cuTensorMapEncodeTiled.md](../scaffolding/09a-cuTensorMapEncodeTiled.md) | TMA box 与 stride |
| CuTe 源码 | [`mma_sm90_gmma.hpp`](../../../third-party/cutlass/include/cute/arch/mma_sm90_gmma.hpp) `SM90::GMMA::Major` |

---

**返回**：[kernels 目录](./README.md) · [scaffolding 索引](../scaffolding/README.md)
