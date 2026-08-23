# 1.2 Layout / Scaling Factor（6/6）：`tests/test_layout.py`

> **学习计划**：[02-phase1-scaffolding.md](../../plan/02-phase1-scaffolding.md) §1.2 阅读顺序第 6 项  
> **源码**：[`tests/test_layout.py`](../../../tests/test_layout.py)  
> **依赖**：[`tests/generators.py`](../../../tests/generators.py) `enumerate_sf_layout` / `enumerate_k_grouped_sf_layout`  
> **被测 API**：[12-utils-layout-py.md](../scaffolding/12-utils-layout-py.md) 中的 `get_mn_major_*`、`get_k_grouped_*`  
> **前置**：[10-smxx-layout-jit.md](../scaffolding/10-smxx-layout-jit.md)、[11-smxx-layout-kernels.md](../scaffolding/11-smxx-layout-kernels.md)

---

## 1. 这个测试文件做什么？

[`test_layout.py`](../../../tests/test_layout.py) **不跑完整 GEMM**，只验证 **SF layout transform** 的：

1. **正确性** — CUDA JIT 路径 vs PyTorch 参考实现（或 stride 契约）
2. **性能** — `bench_kineto` 统计 kernel 名 `transpose` / `pack_fp32_into_ue8m0` 的耗时与有效带宽

覆盖三条 C++ 路径（经 Python re-export）：

| 测试分支 | Python API | 对应 device kernel |
|----------|------------|-------------------|
| `use_ue8m0=False` | `get_mn_major_tma_aligned_tensor` | `transpose_fp32` |
| `use_ue8m0=True`（单 group / batched） | `get_mn_major_tma_aligned_packed_ue8m0_tensor` | `transpose_and_pack` 或 `pack_fp32` |
| `test_k_grouped_*` | `get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor` | `pack_fp32_into_ue8m0` + `ks[]` |

---

## 2. 如何运行

```bash
# 推荐：pytest 收集两个 test_* 函数
python -m pytest tests/test_layout.py -v

# 或直接脚本（打印 Perf 行，无 pytest 报告）
python tests/test_layout.py
```

**环境要求**：

- CUDA GPU + 已编译 `deep_gemm._C`
- **CUDA ≥ 12.1**（TMA 符号存在；见 [12 §3](../scaffolding/12-utils-layout-py.md#3-两段-import-与-cuda-门控)）
- 在 **WSL/本机 GPU** 上跑；无 GPU 时 import 或 kernel launch 会失败

`__main__` 里固定 `torch.manual_seed(1)`、`random.seed(1)`；`enumerate_k_grouped_sf_layout` 内 `ks` 仍依赖 `random`，种子保证可复现。

---

## 3. 文件结构

```text
test_layout.py
├── get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl   # UE8M0 参考实现（纯 PyTorch）
├── test_sf_layout_kernels()                                  # 主矩阵：transpose + pack
├── test_k_grouped_sf_layout_kernels()                        # K-grouped pack
└── __main__                                                  # 顺序调用上述两个 test
```

**注意**：函数名以 `test_` 开头，pytest 会当作用例；但实现是 **`print` + `assert`**，不是 `pytest.mark.parametrize`，失败时直接 `AssertionError`。

---

## 4. 测试数据从哪来？

### 4.1 `enumerate_sf_layout()`（[`generators.py` L204–213](../../../tests/generators.py)）

```python
for use_ue8m0 in (False, True):
    for with_transpose in (True, False):
        for mn in (4096, 4097, 8192):
            for k in (128, 7168, 7296):
                for num_groups in (1, 2, 4):
                    for gran_k in gran_k_list:  # SM90: (128,); SM100: (32, 128)
                        set_mk_alignment_for_contiguous_layout(gran_k)
                        yield mn, k, with_transpose, use_ue8m0, num_groups, gran_k
```

| 参数 | 取值 | 测什么 |
|------|------|--------|
| `mn` | 4096, **4097**, 8192 | TMA 对齐（4097 非 4 对齐）、尾 block |
| `k` | 128, 7168, **7296** | 不同 `sf_k`（JIT 模板常量）；7296/4 整除边界 |
| `num_groups` | 1, 2, 4 | 2D vs 3D batch `(G, mn, sf_k)` |
| `use_ue8m0` | T/F | SM90 只测 transpose；T 时测 UE8M0 pack |
| `with_transpose` | T/F | 控制输入是 **contiguous** 还是 **MN-major**（见 §5.2） |
| `gran_k` | 128 或 32+128 | 与架构一致；影响 `sf_k = ceil_div(k, gran_k)` |

用例数：SM90 约 **108** 组，SM100 约 **216** 组（`gran_k` 多一倍）。

### 4.2 `enumerate_k_grouped_sf_layout()`（L216–223）

```python
for mn in (4096, 7168):
    for num_groups, avg_k in ((16, 2048), (8, 4096), (72, 384), (128, 256)):
        for gran_k in gran_k_list:
            ks = [align(int(random.uniform(0.7, 1.3) * avg_k), gran_k) for _ in range(num_groups)]
            yield mn, ks, num_groups, gran_k
```

| 字段 | 含义 |
|------|------|
| `ks` | 各 group **原始 K**（非 sf_k） |
| `sf_ks[i]` | `ks[i] // gran_k` — FP32 SF 在 K 维行数 |
| `packed_sf_ks[i]` | `ceil_div(ks[i], gran_k * 4)` — packed INT 行数 |

SM90 上也会跑 generator，但 **`get_k_grouped_*` 的 SM100 pack 路径** 才是主场景；SM90 K-grouped 在 C++ 里走 FP32 transpose（本文件始终 `use_ue8m0=True` + k-grouped pack API）。

---

## 5. `test_sf_layout_kernels` 逐步读

### 5.1 构造 FP32 SF

```46:50:tests/test_layout.py
    for mn, k, with_transpose, use_ue8m0, num_groups, gran_k in enumerate_sf_layout():
        x = torch.randn((num_groups * mn, k), dtype=torch.bfloat16, device='cuda')
        x, fp32_sf = per_token_cast_to_fp8(x, use_ue8m0=use_ue8m0, gran_k=gran_k)
        fp32_sf = fp32_sf if num_groups == 1 else fp32_sf.view(num_groups, mn, -1)
        fp32_sf = fp32_sf if with_transpose else fp32_sf.transpose(-1, -2).contiguous().transpose(-1, -2)
```

1. 随机 BF16 激活 → `per_token_cast_to_fp8` 得 FP8 + **FP32 scale**（形状 `(tokens, sf_k)`，`sf_k = padded_k // gran_k`）。
2. 多 group 时 reshape 为 `(G, mn, sf_k)`。
3. **`with_transpose` 技巧**（测不同 **物理 layout**）：

| `with_transpose` | 物理 layout | 触发的 kernel（UE8M0 时） |
|------------------|-------------|---------------------------|
| `True` | **contiguous**（K 在最后一维连续） | `transpose_and_pack_fp32_into_ue8m0` |
| `False` | **MN-major**（`stride(-2)==1`） | `pack_fp32_into_ue8m0` |

实现：`transpose(-1,-2).contiguous().transpose(-1,-2)` — 逻辑 shape 不变，内存变为 MN 连续。见 [02-major-k-mn-vs-row-column-major.md](../kernels/02-major-k-mn-vs-row-column-major.md#7-从-pytorch-操作到-major)。

### 5.2 分支 A：`use_ue8m0=False` — SM90 transpose

```60:69:tests/test_layout.py
        else:
            impl, name = get_mn_major_tma_aligned_tensor, 'transpose'
            transposed_sf = get_mn_major_tma_aligned_tensor(fp32_sf)
            tma_aligned_mn, sf_k = get_tma_aligned_size(mn, fp32_sf.element_size()), ceil_div(k, gran_k)
            ...
            assert transposed_sf.stride()[-2:] == (1, tma_aligned_mn)
            assert torch.equal(fp32_sf, transposed_sf)
```

| 断言 | 含义 |
|------|------|
| `shape[-2:] == (mn, sf_k)` | K 维块数与 gran 一致 |
| `stride(-2:,) == (1, tma_aligned_mn)` | **MN-major + TMA 对齐**（[08 §6.2](../scaffolding/08-utils-layout.md)） |
| `torch.equal(fp32_sf, transposed_sf)` | **逻辑元素不变**（同下标同值），仅 stride 变 |
| grouped `stride(0)` | batch 维 `tma_aligned_mn * sf_k` |

`bench_kineto` 的 kernel 名 **`transpose`** 对应 JIT cache 名 [`"transpose_fp32"`](../../../csrc/jit_kernels/impls/smxx_layout.hpp)。

### 5.3 分支 B：`use_ue8m0=True` — SM100 pack

```53:59:tests/test_layout.py
        if use_ue8m0:
            impl, name = get_mn_major_tma_aligned_packed_ue8m0_tensor, 'pack_fp32_into_ue8m0'
            packed_sf = get_mn_major_tma_aligned_packed_ue8m0_tensor(fp32_sf)
            ref_packed_sf = get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(fp32_sf)
            assert torch.equal(packed_sf, ref_packed_sf)
            assert packed_sf.shape == ref_packed_sf.shape
            assert all([packed_sf.stride(i) == ref_packed_sf.stride(i) for i in range(packed_sf.dim())])
```

- **参考实现** `get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl`（L19–41）与 C++ [`get_mn_major_tma_aligned_packed_ue8m0_tensor_torch`](../../../csrc/jit_kernels/impls/smxx_layout.hpp) **同算法**：
  1. `>> 23` → UE8M0 字节
  2. pad `mn` / `k` 到对齐
  3. 4 字节 pack 成 `int32`
  4. 转置为 MN-major stride
- **bit 级** `torch.equal`，比 transpose 分支更严。
- Profiling 名 **`pack_fp32_into_ue8m0`**：contiguous 路径实际可能是 `transpose_and_pack` cubin，但 profiler 可能仍显示同一符号族；fallback 到 PyTorch 时 **无** 该 kernel 名 → `bench_kineto` 可能 `AssertionError` → 被捕获，`t=0`（L74–76）。

**本 enumerate 未覆盖的 Host fallback**（见 [10 §5.3](../scaffolding/10-smxx-layout-jit.md#53-get_mn_major_tma_aligned_packed_ue8m0_tensor--sm100-主路径)）：`(mn*sf_k)%4!=0` 且 `num_groups>1` 时 C++ 走 `_torch`；当前 `num_groups>1` 且 mn=4097 等可能触发，正确性仍靠 `torch.equal` 对 ref，perf 行可能为 0 GB/s。

---

## 6. PyTorch 参考实现（L19–41）

```19:41:tests/test_layout.py
def get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(x: torch.Tensor) -> torch.Tensor:
    ...
    ue8m0_tensor = (x.view(torch.int) >> 23).to(torch.uint8)
    ...
    aligned_mn = get_tma_aligned_size(mn, 4)
    aligned_k = align(k, 4)
    padded = torch.zeros((b, aligned_mn, aligned_k), ...)
    padded[:, :mn, :k] = ue8m0_tensor
    padded = padded.view(-1).view(dtype=torch.int).view(b, aligned_mn, aligned_k // 4)
    transposed = torch.zeros((b, aligned_k // 4, aligned_mn), ...).mT
    ...
```

与 device 上 UE8M0 pack（[11 §3](../scaffolding/11-smxx-layout-kernels.md#3-ue8m0-pack-位布局三-kernel-共用)）语义一致；**测的是 layout + pack 结果**，不是 `ceil_to_ue8m0` 本身（输入 SF 已由 `per_token_cast_to_fp8(..., use_ue8m0=True)` 处理）。

---

## 7. `test_k_grouped_sf_layout_kernels`

### 7.1 数据构造

```84:89:tests/test_layout.py
        x = torch.randn((sum(ks), mn), dtype=torch.bfloat16, device='cuda')
        x, fp32_sf = per_channel_cast_to_fp8(x, use_ue8m0=True, gran_k=gran_k)
```

- **`per_channel_cast_to_fp8`**：K 维拼接的 2D `(sum(ks), mn)`，SF 为 **`(sf_k_total, mn)` contiguous** — 对应 [11 §6.4](../scaffolding/11-smxx-layout-kernels.md#64-k-groupedknumgroups--1-与-input_offset) 的 K-grouped 输入。

### 7.2 正确性：按 group 拆分对比

```92:97:tests/test_layout.py
        packed_sf = get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(fp32_sf, ks_tensor, ks, gran_k)
        split_packed_sf = packed_sf.split(packed_sf_ks)
        split_fp32_sf = fp32_sf.split(sf_ks)
        for i in range(num_groups):
            ref_packed_sf = get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(split_fp32_sf[i].T).T
            assert torch.equal(split_packed_sf[i], ref_packed_sf), f'{i=}'
```

| 步骤 | 说明 |
|------|------|
| `split_fp32_sf[i]` | 第 i 组 FP32 SF，shape `(sf_k_i, mn)` |
| `.T` | 变为 `(mn, sf_k_i)` 供 **单 group** 参考实现 |
| `torch_impl(...).T` | 参考输出 `(packed_sf_k_i, mn)`，与 `split_packed_sf[i]` 对齐 |

等价于：K-grouped 整体 pack = 各 group 单独 pack 再拼接（在 K 维），验证 `input_offset` / `ks[]` 逻辑。

### 7.3 性能

单次 `bench_kineto` 测 `get_k_grouped_*`；`count_bytes` 含 `fp32_sf`、`packed_sf`、`ks_tensor`。

---

## 8. 性能测试细节

```72:78:tests/test_layout.py
        try:
            t = bench_kineto(lambda: impl(fp32_sf), name)
        except AssertionError as e:
            t = 0
        print(f' > Perf ... {t * 1e6:4.0f} us | ... GB/s')
```

[`bench_kineto`](../../../deep_gemm/testing/bench.py)：

- 用 **Kineto / torch.profiler** 找 CUDA 表里 **kernel 名字符串** 含 `name` 的行
- 要求 **至多匹配一行**；fallback（PyTorch copy、无 JIT kernel）→ 抛 `AssertionError` → 本测试 **吞掉并打印 0 us**
- 默认每次 profile 前 **8GB zero_** 清 L2

环境变量 `DG_USE_NVIDIA_TOOLS=1` 时跳过 profiling，返回 dummy `1` 秒。

---

## 9. 与 C++ / 文档的对照表

| 测试条件 | 预期 C++ 路径 | 文档 |
|----------|---------------|------|
| `use_ue8m0=False`, contiguous | `get_mn_major_tma_aligned_tensor` → `transpose_fp32` | [10 §4.2](../scaffolding/10-smxx-layout-jit.md#42-get_mn_major_tma_aligned_tensor--sm90-路径) |
| `use_ue8m0=True`, `with_transpose=True` | `transpose_and_pack_*` | [11 §5](../scaffolding/11-smxx-layout-kernels.md#5-transpose_and_pack_fp32_into_ue8m0--contiguous-输入一条龙) |
| `use_ue8m0=True`, `with_transpose=False`, `mn%4==0`, `G=1` | `pack_fp32_into_ue8m0` | [11 §6](../scaffolding/11-smxx-layout-kernels.md#6-pack_fp32_into_ue8m0--已转置输入--k-grouped) |
| `test_k_grouped_*` | `get_k_grouped_*` → `pack` + `ks` | [10 §4.4](../scaffolding/10-smxx-layout-jit.md#44-get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor) |

---

## 10. 本测试 **不** 覆盖什么

| 未覆盖 | 说明 |
|--------|------|
| `transform_sf_into_required_layout` | 完整 recipe / arch 分支在 `apis/layout.hpp`；见 [09](../scaffolding/09-apis-layout.md) |
| SM90 1D2D SFB `(128,128)` 不 transform | 无 `check_sf_layout` sm90 路径单测 |
| Host PyTorch fallback 单独标记 | 与 JIT 共用 assert，仅 perf 为 0 暗示 |
| `mn % 4 != 0` + MN-major + UE8M0 | pack kernel Host 要求；4097 + `with_transpose=False` 可能走 `_torch` |
| 非 CUDA / 无 TMA 构建 | import 或符号缺失 |

扩展测试时可从 [generators](../../../tests/generators.py) 加 `(mn, sf_k) % 4` 边界或显式 assert fallback。

---

## 11. 建议动手

```bash
# 只跑 SM90 transpose 相关（需改 generator 或本地过滤）
python -m pytest tests/test_layout.py::test_sf_layout_kernels -v -s 2>&1 | head -50

# 看 JIT 是否命中
export DG_JIT_DEBUG=1
python tests/test_layout.py 2>&1 | grep -E 'transpose|pack_fp32'
```

单 case 调试示例：

```python
import torch
from deep_gemm.utils import per_token_cast_to_fp8, get_mn_major_tma_aligned_tensor

mn, k, gran_k = 4097, 128, 128
x = torch.randn(mn, k, device='cuda', dtype=torch.bfloat16)
_, sf = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=gran_k)
out = get_mn_major_tma_aligned_tensor(sf)
print(out.shape, out.stride(), sf.stride())
```

---

## 12. 自检

- [ ] 能说明 `with_transpose=False` 如何构造 **MN-major** 输入  
- [ ] 能解释 transpose 分支为何 `torch.equal` 仍成立  
- [ ] 能解释 UE8M0 分支为何需要 **独立 PyTorch 参考**  
- [ ] 能说明 K-grouped 测试为何 `split` + 单 group ref + `.T`  
- [ ] 知道 perf 为 0 可能是 **fallback 或无 kernel 名**，不一定是 JIT 失败  
- [ ] 知道本文件测的是 **`get_*`**，不是完整 GEMM dispatch  

---

## 13. 系列索引（§1.2 Layout）

| 篇 | 文档 | 源码 |
|----|------|------|
| 10 | [10-smxx-layout-jit.md](../scaffolding/10-smxx-layout-jit.md) | `smxx_layout.hpp` |
| 11 | [11-smxx-layout-kernels.md](../scaffolding/11-smxx-layout-kernels.md) | `smxx_layout.cuh` |
| 12 | [12-utils-layout-py.md](../scaffolding/12-utils-layout-py.md) | `layout.py` |
| **13**（本篇） | `13-test-layout.md` | `tests/test_layout.py` |

§1.2 Layout 阅读链至此完结；下一步 [§1.3 JIT 编译流程](./14-jit-compiler.md)（`14`–`17` 篇）。
