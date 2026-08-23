# Bit-wise 对齐专题研究

> 本文档供后续专门研究 DeepGEMM 的 **bit-wise 可复现性 / 数值对齐** 问题。与主学习路线（性能、kernel 结构）互补，可按需独立推进。

**相关文档**：[架构说明](../source_code/arch/architecture.md)、[CUTLASS/CuTe 须知](./00-cutlass-cute-primer.md)

---

## 1. 问题定义

在 DeepGEMM 语境下，「bit-wise 对齐」通常指以下几类目标（层次不同，不要混为一谈）：

| 层次 | 含义 | 典型对比 |
|------|------|----------|
| **A. 自洽可复现** | 同一 GPU、同一输入、多次 launch 结果逐 bit 相同 | `torch.equal(y1, y2)` |
| **B. 与参考实现 bit-wise 一致** | GPU 结果与 CPU/PyTorch 参考逐 bit 相同 | `torch.equal(gpu, ref)` |
| **C. 跨环境一致** | 不同 SM 数、不同 driver、不同 CUDA 版本仍 bit-wise 相同 | 分布式训练 reproducibility |

DeepGEMM **官方测试主要验证数值正确性（容差）**，不保证 B 或 C。仅个别测试（如 Mega MoE baseline 对比）要求 `torch.equal`。

---

## 2. 库的官方正确性模型

### 2.1 测试用什么指标

| 测试 | 断言方式 | 阈值 |
|------|----------|------|
| `tests/test_fp8_fp4.py` | `calc_diff` / `max_diff` | 0.001 ~ 0.02（视 FP4 配置） |
| `tests/test_bf16.py` | `calc_diff` | 1e-5 |
| `tests/test_einsum.py` | `calc_diff` | 1e-5 ~ 1e-10 |
| `tests/test_mega_moe.py` | **`torch.equal`**（fused vs baseline） | 严格 bit-wise |

`calc_diff` 是 cosine 距离（非 bit-wise）：

```5:11:deep_gemm/testing/numeric.py
def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim
```

### 2.2 设计 implication

- FP8/FP4 路径：**量化误差 + tile 累加顺序** 使 bit-wise 与 `float()` matmul 参考不一致是预期行为。
- 库的目标是 **TFLOPS 与容差内正确**，不是 reproducible research 级别的 bit-wise 语义。

---

## 3. 写回机制分类（研究核心）

DeepGEMM 输出写回 global memory 主要有三类机制，**bit-wise 风险不同**：

### 3.1 `TMA_STORE`（覆盖写）

- **PTX 语义**：`cp.async.bulk.tensor.*.global.shared::cta`（普通 TMA store）
- **特点**：每个输出元素在单次 kernel 内通常 **只有一个 CTA 写一次**
- **bit-wise 风险**：**低**（自洽可复现性较好；仍可能与 CPU 参考不同）

**典型路径**：

| Kernel | 文件 |
|--------|------|
| SM90 FP8 1D2D forward | `impls/sm90_fp8_gemm_1d2d.cuh` |
| SM90/SM100 BF16 forward（无 accumulate） | `impls/sm90_bf16_gemm.cuh` 等 |
| Mega MoE combine 写回 | `impls/sm100_fp8_fp4_mega_moe.cuh`（部分 `TMA_STORE_2D`） |
| HC prenorm split | `impls/sm90_tf32_hc_prenorm_gemm.cuh`（split 维用 `TMA_STORE_3D`） |

### 3.2 `TMA_REDUCE_ADD`（硬件 reduce-add）

- **PTX 语义**：`cp.reduce.async.bulk.tensor.*.global.shared::cta.add.bulk_group`
- **CuTe 封装**：`cute::SM90_TMA_REDUCE_ADD_{1,2,3}D`
- **特点**：`gmem[addr] += smem_tile`（硬件原子加）
- **bit-wise 风险**：
  - **单写者**（每地址一次 reduce）：较低，但仍可能与顺序不同的 FP 参考不同
  - **多写者**（多 CTA 对同一地址并发 reduce）：**高**，FP32 加法不满足结合律

**触发条件**：JIT 中 `kWithAccumulation = c.has_value()`，或 kernel 硬编码始终 REDUCE。

**源码索引**：

| 场景 | 文件 | 备注 |
|------|------|------|
| accumulate GEMM epilogue | `epilogue/sm100_store_cd.cuh` | `conditional_t<kWithAccumulation, REDUCE, STORE>` |
| swap_ab epilogue | `epilogue/sm100_store_cd_swap_ab.cuh` | 同上 |
| SM90 FP8 1D1D | `impls/sm90_fp8_gemm_1d1d.cuh` L330 | **始终** `TMA_REDUCE_ADD_2D` |
| SM90/SM100 BF16 accumulate | `impls/sm90_bf16_gemm.cuh` L370 | 条件 REDUCE |
| SM100 FP8 1D1D / FP4 | `impls/sm100_fp8_gemm_1d1d.cuh`、`sm100_fp8_fp4_gemm_1d1d.cuh` | 条件 REDUCE |
| SM100 einsum split-K | `impls/sm100_bmk_bnk_mn.cuh` L255 | **始终** REDUCE；**多 CTA 写同一 (m,n)** |

Host 侧 accumulate 开关：

```95:95:csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
        .with_accumulation = c.has_value(),
```

Epilogue 分支：

```126:128:deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh
                    using cute_tma_t = cute::conditional_t<kWithAccumulation,
                                            cute::SM90_TMA_REDUCE_ADD_2D, cute::SM90_TMA_STORE_2D>;
```

### 3.3 `atomicAdd` / PTX atomic（显式原子）

- **特点**：细粒度、多线程/多 CTA 竞争同一地址
- **bit-wise 风险**：**高**（并发 FP 加顺序不确定）

**典型路径**：

| 场景 | 文件 |
|------|------|
| SM90 einsum split-K | `impls/sm90_bmk_bnk_mn.cuh` L168–173 |
| Mega MoE dispatch / EP | `impls/sm100_fp8_fp4_mega_moe.cuh`（`atomicAdd_block`、`atomic_add_sys`） |
| Barrier / workspace | `comm/barrier.cuh`、`ptx/ld_st.cuh` |

SM90 einsum 的 split-K 写回：

```168:173:deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh
                atomicAdd(reinterpret_cast<float2*>(d + (row + 0) * SHAPE_N + col + i * 8),
                          make_float2(accum[i * 4 + 0], accum[i * 4 + 1]));
```

SM100 同路径改用 `TMA_REDUCE_ADD`（同为多 CTA 竞争，风险同类）。

---

## 4. 路径—风险矩阵

| API / 场景 | 写回机制 | 多 CTA 写同一输出元素？ | 与 PyTorch ref bit-wise | 自洽可复现（同机多次） |
|------------|----------|-------------------------|-------------------------|------------------------|
| `fp8_gemm_nt` SM90 1D2D forward | `TMA_STORE` | 否 | ❌ 不保证 | ✅ 通常可 |
| `fp8_gemm_*` accumulate（`c=d`） | `TMA_REDUCE` | 否（每 tile 一次） | ❌ 顺序不同 | ✅ 通常可 |
| `fp8` 1D1D / wgrad | `TMA_REDUCE` | 否 | ❌ | ✅ 通常可 |
| `k_grouped_*` | `TMA_REDUCE` | 否（写到 `D[g,m,n]` 不同 slice） | ❌ | ✅ 通常可 |
| `einsum('bmk,bnk->mn')` FP32 | SM90: `atomicAdd`；SM100: `TMA_REDUCE` | **是**（split-K） | ❌ | ⚠️ 不保证 |
| `einsum` BF16 | workspace FP32 + `copy_` | split-K 在 FP32 workspace | ❌ | ⚠️ workspace 阶段同左 |
| Mega MoE fused vs baseline | 混合 | EP 有 atomic | baseline 对比要求 **`torch.equal`** | 需实测 |
| MQA / Attention | 非 GEMM epilogue | 视 kernel | 容差 ~1e-3 | 待查 |

---

## 5. 非 bit-wise 的来源（即使单写者）

即使只有 **一个 CTA** 写每个输出元素，仍可能与参考 **bit-wise 不一致**：

1. **FP8 block scale 顺序**：WGMMA tile 内 scale 乘法顺序 vs PyTorch 逐元素模拟  
2. **BF16 舍入**：epilogue `cast_into_bf16_and_pack` vs `ref.to(bfloat16)`  
3. **FP32 accumulate vs BF16 输出**：中间 FP32、最后 cast 的路径差异  
4. **UE8M0 pack**：SM100 layout transform 与 CPU 模拟 pack 可能差 1 ULP  
5. **`-0` vs `+0`**：REDUCE 到零初值时 IEEE 边角（罕见但存在）  
6. **TF32 / fast math**：HC 等路径若启用近似指令  

这些属于 **数值语义** 问题，不是并发 reduce 问题，但会阻碍 bit-wise 对齐。

---

## 6. 建议研究路线

### Phase R0：建立基线（1 天）

- [ ] 读本文档 + `tests/generators.py` 中 `accumulate` / `generate_normal` 语义  
- [ ] 写一个小脚本：对 **SM90 1D2D forward** 跑 100 次 `torch.equal` 自比对  
- [ ] 同一脚本对比 `torch.equal(gpu, ref)` vs `calc_diff < max_diff`  

### Phase R1：写回机制审计（2–3 天）

- [ ] 用 ripgrep 扫全库 `TMA_REDUCE|TMA_STORE|atomicAdd|atomic_add`（见 §8）  
- [ ] 对每个 hit 标注：**单写者 / 多写者**、dtype、是否 accumulate  
- [ ] 画出 split-K einsum 的 blockIdx → output 映射（`sm100_bmk_bnk_mn.cuh` L96–103）  

### Phase R2：并发 reduce 实验（2–3 天）

**目标**：验证 split-K 路径是否 **同机多次 launch bit-wise 不稳定**。

```python
# 伪代码：einsum FP32 accumulate
a = torch.randn(s, m, k, device='cuda', dtype=torch.bfloat16)
b = torch.randn(s, n, k, device='cuda', dtype=torch.bfloat16)
d = torch.randn(m, n, device='cuda', dtype=torch.float32)
c = d.clone()

results = []
for _ in range(100):
    d.copy_(c)
    deep_gemm.einsum('bmk,bnk->mn', a, b, d, c=d)
    results.append(d.clone())

# 检查是否全部 torch.equal
all_equal = all(torch.equal(results[0], r) for r in results[1:])
```

- [ ] SM90 vs SM100 对比  
- [ ] 固定 `CUDA_LAUNCH_BLOCKING=1` 是否改变结果（通常不改变并发 reduce 顺序）  
- [ ] 变 `set_num_sms` 是否改变 bit  pattern  

### Phase R3：accumulate 语义（2 天）

- [ ] `fp8_gemm` with `c=d`：单次 REDUCE vs CPU `d + a@b` 的 bit 差异统计  
- [ ] SM90 1D1D **始终 REDUCE** 在 `d` 未初始化（`empty`）vs `zeros` vs 随机 `c` 的行为  
- [ ] 阅读 `make_tma_cd_desc` 与 REDUCE 对 FP32 的要求（accumulate 必须 FP32 输出）  

### Phase R4：Mega MoE 与 EP（按需）

- [ ] `test_mega_moe.py` L189：`torch.equal(fused, baseline)` 在什么条件下成立  
- [ ] dispatch 阶段 `atomic_add_sys` 是否影响 **最终** `y` 的 bit-wise（combine 阶段是否掩盖）  
- [ ] 多 rank 时 bit-wise 是否仍成立  

### Phase R5：文档化结论（持续）

- [ ] 维护一张「API → 是否保证 bit-wise」表  
- [ ] 若需训练 reproducibility：列出 **安全 API 清单** 与 **应避开的 API**  

---

## 7. 实验环境与控制变量

研究 bit-wise 时建议 **固定**：

```bash
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # 若对比 cuBLASLt 路径
# DeepGEMM 侧
export DG_JIT_CACHE_DIR=/tmp/dg_cache_fixed   # 固定 JIT，排除 compile 差异
# 可选
python -c "import deep_gemm; deep_gemm.set_num_sms(132)"  # 固定 SM 占用
```

记录：GPU 型号、driver、CUDA、PyTorch、DeepGEMM commit。

**注意**：`DG_JIT_DEBUG` 不改变数值，只影响编译日志。

---

## 8. 源码检索命令

```bash
cd /path/to/DeepGEMM

# 写回机制
rg 'TMA_REDUCE|TMA_STORE' deep_gemm/include --glob '*.cuh'

# 原子操作
rg 'atomicAdd|atomic_add' deep_gemm/include --glob '*.cuh'

# accumulate 编译期开关
rg 'with_accumulation|kWithAccumulation' csrc deep_gemm/include

# 测试中的严格比较
rg 'torch\.equal|bitwise|max_diff' tests
```

---

## 9. 关键源码清单

| 主题 | 路径 |
|------|------|
| TMA REDUCE epilogue | `deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh` |
| SM90 FP8 1D2D STORE | `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` ~L431 |
| SM90 FP8 1D1D REDUCE | `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh` ~L330 |
| SM90 einsum atomicAdd | `deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh` |
| SM100 einsum TMA REDUCE | `deep_gemm/include/deep_gemm/impls/sm100_bmk_bnk_mn.cuh` |
| einsum dispatch | `csrc/apis/einsum.hpp` |
| accumulate Host 开关 | `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp` 等 |
| k-grouped D layout | `csrc/jit_kernels/impls/runtime_utils.hpp` `make_tma_cd_desc` |
| CuTe TMA REDUCE PTX | `third-party/cutlass/include/cute/arch/copy_sm90_tma.hpp` ~L1204 |
| Mega MoE atomic | `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh` |
| 数值测试工具 | `deep_gemm/testing/numeric.py` |
| FP8 容差 | `tests/generators.py` `QuantConfig.max_diff` |

---

## 10. 初步结论（待实验确认）

| 命题 | 当前判断 |
|------|----------|
| DeepGEMM 全局保证 bit-wise 与 PyTorch 一致？ | **否**；官方测容差 |
| `TMA_REDUCE` 保证确定性？ | **否**；多 CTA 并发 reduce 时尤其不保证 |
| forward SM90 1D2D 同机可复现？ | **大概率是**；待 Phase R0 验证 |
| split-K einsum 同机可复现？ | **大概率否**；SM90/SM100 均有并发累加 |
| accumulate（单写者 REDUCE）与 ref bit-wise？ | **否**；累加顺序与 FP8 scale 路径不同 |
| Mega MoE fused vs baseline bit-wise？ | 测试 **要求** equal；条件见 `test_mega_moe.py` |

---

## 11. 开放问题（research backlog）

1. Hopper/Blackwell 硬件对 **并发 TMA REDUCE_ADD** 的加法顺序是否有文档说明？  
2. `cp.reduce.async.bulk` 与 `atomicAdd` 在 determinism 上是否有差异？  
3. SM90 1D1D 对 **未初始化** `d`（`torch.empty`）做 REDUCE 的行为是否 UB？  
4. k-grouped 的 `D[num_groups, M, N]` 与最终业务需要的 `[M,N]` 累加关系？  
5. 能否通过 **serial split-K epilogue**（单 CTA reduce）换取 bit-wise 以牺牲性能？  
6. FP8 training 是否需要 bit-wise，还是容差足够？（产品/训练框架问题）  

---

## 12. 与主学习计划的衔接

| 主计划阶段 | 与本专题关系 |
|------------|--------------|
| 第 2 阶段 SM90 1D2D | 优先研究 **TMA_STORE** 路径（低风险基线） |
| 第 2 阶段 1D1D / wgrad | 研究 **TMA_REDUCE** 单写者语义 |
| 第 3 阶段 SM100 epilogue | `sm100_store_cd*.cuh` 中 REDUCE/STORE 分支 |
| 第 4 阶段 Mega MoE | EP atomic + `torch.equal` 测试 |
| einsum（任意阶段） | **高风险**；建议 Phase R2 优先  

---

**返回**：[计划总览](./README.md) | [资源与检查清单](./06-resources.md)
