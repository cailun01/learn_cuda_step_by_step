# CUDA TMA 详细入门教程（面向 DeepGEMM / Hopper）

> 目标：基于你指定的 10 份 PTX 文档，把 CUDA TMA 的核心机制讲清楚，并且让你能直接看懂 `TMA-Adaptive FP8 Grouped GEMM-Eliminating Padding Requirements in Low-Precision Training and Inference on Hopper` 论文中的关键段落（尤其是 residual、descriptor pool、two-phase load-store、misalignment）。

---
## TMA 资料
https://modal.com/gpu-glossary/device-hardware/tensor-memory-accelerator
https://research.colfax-intl.com/tutorial-hopper-tma/
https://veitner.bearblog.dev/tma-introduction/
https://veitner.bearblog.dev/use-tma-without-cuda/

## 文档列表

### 第一批（必读，先打通论文 2.2/2.3）

1. `ptx-isa-markdown/cuda_skill/references/ptx-docs/5-state-spaces-types-and-variables/5.5.8-tensor-map.md`  
   - 看什么：tensor map/descriptor 到底描述了哪些字段。  
   - 对应论文：为什么要 descriptor pool（静态描述、运行时选择）。

2. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.9.25-data-movement-and-conversion-instructions-asynchronous-copy.md`  
   - 看什么：`cp.async.bulk.tensor` 这一类 TMA 异步拷贝语义。  
   - 对应论文：two-phase load/store 的底层指令模型。

3. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier.md`  
   - 看什么：`mbarrier` 的 arrive/wait 与异步 copy 协同。  
   - 对应论文：为什么 two-phase 必须有严格同步，避免覆盖/越界问题。

4. `ptx-isa-markdown/cuda_skill/references/ptx-docs/8-memory-consistency-model/8.9.1.1-asynchronous-operations.md`  
   - 看什么：异步操作可见性、顺序性基础。  
   - 对应论文：two-phase “安全重叠写”成立的内存语义前提。

5. `ptx-isa-markdown/cuda_skill/references/ptx-docs/5-state-spaces-types-and-variables/5.5.7-swizzling-modes.md`  
   - 看什么：swizzle 与 shared memory 布局/对齐关系。  
   - 对应论文：2.3 节“misalignment issues”和 128B 对齐约束。

---

### 第二批（建议读，补全实现视角）

6. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.9.28-data-movement-and-conversion-instructionstensormapreplace.md`  
   - 看什么：tensormap 字段运行时替换（地址/stride/swizzle）机制。  
   - 对应论文：descriptor runtime selection 思想的“硬件接口”。

7. `ptx-isa-markdown/cuda_skill/references/ptx-docs/5-state-spaces-types-and-variables/5.5.3.3-out-of-boundary-access.md`  
   - 看什么：tile 访问边界与越界行为。  
   - 对应论文：two-phase 为什么能“覆盖完整 residual 且不越界”。

8. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.13.16-parallel-synchronization-and-communication-instructionstensormapcp_fenceproxy.md`  
   - 看什么：tensor map copy/fence proxy。  
   - 对应论文：TMA descriptor更新后何时可见。

9. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.15.4-async-proxy.md`  
   - 看什么：async proxy 概念。  
   - 对应论文：TMA + 计算流水并发时的顺序保证。

10. `ptx-isa-markdown/cuda_skill/references/ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md`    
    - 看什么：WGMMA 基本语义。  
    - 对应论文：理解为什么 `S_B` 只需少量标量就够（每步消费规模小）。


---

## 你可以这样学（最省时间）

- 第 1 轮只读第一批（1~5），目标 2 小时内：
  - 回答 3 个问题：  
    1) descriptor 里哪些字段和 residual 相关？  
    2) 16B/128B 对齐分别约束哪一侧？  
    3) two-phase 为什么不会越界？
- 第 2 轮再读第二批（6~10），把论文图 1、附录 A/B 对上代码。

---

如果你愿意，我下一步可以基于这 10 个文件，给你做一份“检查题清单”（每个文件 2 个问题），你读完自测就知道是否真正吃透。

## 0. 先建立全局图：TMA 在 Hopper 里扮演什么角色

把 Hopper 上的一次 FP8 Grouped GEMM 简化成 3 条“流水线”：

1. **数据搬运流水线**（global <-> shared）
   - 由 `cp.async.bulk` / `cp.async.bulk.tensor` 这一类异步拷贝承担
   - 受 tensor-map descriptor（TMA descriptor）控制
2. **计算流水线**（shared -> Tensor Core）
   - 由 `wgmma.mma_async` 执行矩阵乘加
3. **同步与可见性流水线**
   - 由 `mbarrier` + proxy fence（`fence.proxy.*`、`tensormap.cp_fenceproxy`）保证“什么时候数据可读、什么时候descriptor修改生效”

你可以把 TMA 理解成：**“硬件 DMA + 2D/ND 张量语义 + 异步同步协议”**。  
它的价值不只是“拷贝快”，更是“能把拷贝、对齐、越界填充、swizzle、同步都变成硬件可理解的规则”。

---

## 1. Tensor-map（descriptor）到底是什么

参考文档：
- `5.5.8-tensor-map.md`
- `9.7.9.28-data-movement-and-conversion-instructionstensormapreplace.md`

### 1.1 基本定义

- Tensor-map 是一个 **128-byte opaque object**（不透明对象）
- 可以放在 `.const` / `.param` / `.global`（有些操作也支持 `.shared::cta` 中的副本）
- 它描述：
  - 数据的基地址（global address）
  - rank、每个维度的长度与 stride
  - element type
  - swizzle mode / swizzle atomicity
  - fill mode（越界填 0 还是 OOB-NaN）（OOB的意思是 Out Of Boundary ）

这就是 TMA 的“配置文件”：`cp.async.bulk.tensor` 不需要你每次传复杂参数，而是读 descriptor。

完整链路：host 侧创建 descriptor -> 作为 kernel 参数传入 -> kernel 里用 TMA 指令消费。
```c++
// DeepGEMM创建 TMA tensormap的例子。
// DeepGEMM/csrc/jit_kernels/impls/runtime_utils.hpp
static CUtensorMap make_tma_2d_desc(const torch::Tensor& t,
                                    int gmem_inner_dim, int gmem_outer_dim,
                                    int smem_inner_dim, int smem_outer_dim,
                                    const int& gmem_outer_stride,
                                    const int& swizzle_mode, const int& swizzle_base = 0,
                                    const bool& allow_tf32 = false) {

CUtensorMap tensor_map;
// ... 
DG_CUDA_DRIVER_CHECK(lazy_cuTensorMapEncodeTiled(
   &tensor_map, aten_dtype_to_tensor_map_dtype(t.scalar_type(), allow_tf32),
   2, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
   CU_TENSOR_MAP_INTERLEAVE_NONE, mode_into_tensor_map_swizzle(swizzle_mode, swizzle_base),
   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
return tensor_map;
```

### 1.2 tensormap.replace 的意义

`tensormap.replace` 可以原地改 descriptor 的字段（例如 base address、dim、stride、swizzle、fill）。  
它是弱内存操作，改完后**不能假设别的 proxy 立刻看见**，必须配合 fence（后面讲）。

这个能力对应论文里的一个关键点：  
**“不想每个 residual 都新建完整 descriptor，就改已有 descriptor 的字段”**，从而降低动态开销。

proxy定义: 
`proxy` 是 CUDA/PTX 内存模型里的概念（更准确说是 **PTX ISA** 层概念，CUDA 在 Hopper 的异步指令会用到它）。

你可以把它理解成：**同一块内存，有不同“访问通道/视角”**。  
不同通道之间的可见性不是自动强一致，所以需要显式 `fence.proxy...`。

在你当前教程上下文里，常见有这几类：

- `generic proxy`：普通 load/store 的通道
- `async proxy`：`cp.async.bulk`、`wgmma.mma_async` 这类异步指令所在通道
- `tensormap proxy`：tensor-map（descriptor）相关访问通道

所以"它是弱内存操作，改完后不能假设别的 proxy 立刻看见"这句话含义是：

- `tensormap.replace` 改了 descriptor 后，
- 不能立刻假设其他 proxy（比如 generic/async）都看到了新值，
- 需要 `fence.proxy...` 做跨 proxy 同步（例如 `fence.proxy.tensormap::generic.*`）。

这就是为什么 DeepGEMM 里会有 `tensor_map_release_cta()` / `tensor_map_acquire_cta(...)`。

---

## 2. Async copy：从 cp.async 到 cp.async.bulk

参考文档：
- `9.7.9.25-data-movement-and-conversion-instructions-asynchronous-copy`
- `8.9.1.1-asynchronous-operations.md`

### 2.1 非 bulk：`cp.async`

- 粒度：4/8/16 字节
- 常用于 Ampere/Hopper 的细粒度 GMEM->SMEM 预取
- 完成机制：`cp.async.commit_group` + `cp.async.wait_group/wait_all`，或接 mbarrier

### 2.2 bulk：`cp.async.bulk`

- 粒度：`size` 必须是 **16B 的倍数**
- `src/dst` 地址必须 **16B 对齐**
- 支持方向（核心）：
  - global -> shared::cta（mbarrier completion）
  - shared::cta -> global（bulk_group completion）
- 语义是异步且弱序，需要显式 completion 机制

### 2.3 为什么这对论文很关键

论文要处理 grouped GEMM 中的不规则 residual。  
如果只用常规路径，经常要 padding 到固定块，浪费带宽与算力。  
TMA 路径通过 descriptor + bulk copy 能更灵活描述“实际有效区域”，减少 padding 依赖。

---

## 3. mbarrier：异步世界里的“完成证明”

参考文档：
- `9.7.13.15-parallel-synchronization-and-communication-instructionsmbarrier`

### 3.1 你必须掌握的 4 个对象状态

mbarrier 内部跟踪：
- current phase
- pending arrival count
- expected arrival count
- tx-count（Hopper 新增，用于异步事务）

phase 完成条件：  
**pending arrival == 0 且 tx-count == 0**

### 3.2 和 async copy 的组合范式

典型流程：
1. `mbarrier.init`
2. 发起异步操作（比如 `cp.async.bulk...mbarrier::complete_tx::bytes`）
3. `mbarrier.test_wait` / `mbarrier.try_wait`
4. 返回 true 后再消费数据

直觉上就是：
- `expect_tx`：我预计会有多少异步事务
- `complete_tx`：硬件在事务完成时递减
- `test_wait`：确认“数据真的到了，且可见”

tx的定义：
这里的 `tx` 是 **transaction**（事务）的缩写。  
在 `mbarrier` 语境下，它专指：**被这个 mbarrier 跟踪的异步内存事务**。

`tx-count` 就是：**当前 phase 里还有多少“未完成事务量”**。

你可以这样记：

- `expect_tx(x)`：先告诉 mbarrier，“我后面总共会有 x 的异步事务量”
- 异步拷贝完成时，硬件做 `complete_tx(y)`：把 `tx-count` 减去 y
- 当 `tx-count` 减到 0，且 `pending arrival` 也为 0，这个 phase 才算完成

在你这段上下文里（`cp.async.bulk...mbarrier::complete_tx::bytes`），单位通常是 **bytes**。  
所以这里的 `tx-count` 常可直观理解为：**还没完成的异步拷贝字节数**（按该指令定义的单位计数）。

简化例子：

- 你发起两次 bulk copy：每次 256B
- 先 `expect_tx(512)`
- 第一次完成后 `tx-count = 256`
- 第二次完成后 `tx-count = 0`
- 再配合 arrival 条件满足，`test_wait` 才会 true。

### 3.3 常见坑

- 未 init 就操作 mbarrier：UB (Undefined Behavior) 风险
- phase 管理混乱（上一 phase 没收敛就进入下一 phase）：UB 风险
- 把 mbarrier 当成普通 barrier 用，但忽略 tx-count：会提前读到未完成数据

---

## 4. Proxy 模型：为什么“改了 descriptor 还不生效”

参考文档：
- `9.7.15.4-async-proxy.md`
- `9.7.13.16-parallel-synchronization-and-communication-instructionstensormapcp_fenceproxy.md`
- `8.9.1.1-asynchronous-operations.md`

### 4.1 关键概念

Hopper 的一些操作在 **不同 proxy 域** 执行（generic proxy / async proxy / tensormap proxy）。  
跨 proxy 访问同一内存，需要 **cross-proxy fence**。

所以你会看到这些组合：
- `fence.proxy.async`：generic <-> async
- `tensormap.cp_fenceproxy...tensormap::generic...`：把更新后的 tensor-map 从共享副本复制出去并建立单向 release

### 4.2 为什么论文里反复强调 descriptor 更新与同步

因为如果你动态改了 descriptor（例如 residual 的 box_dim），却没做正确 fence：  
后续 `cp.async.bulk.tensor` 可能读到旧 descriptor，出现错读或性能异常。

---

## 5. Swizzle 与对齐：TMA 性能和正确性的底层约束

参考文档：
- `5.5.7-swizzling-modes.md`
- `9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction`（matrix descriptor 格式部分）

### 5.1 Swizzle 的动机

- 避免 shared memory bank conflict
- 匹配 WGMMA 对 tile 布局的访问模式
- 在不同 major-ness（K-major / MN-major）下提供更高吞吐

### 5.2 你需要记住的“工程规则”

- swizzle 模式和起始对齐绑定（32B/64B/128B 模式各有 pattern 起点要求）
- descriptor 中 stride 的编码是按固定规则压缩（例如 `x >> 4`）
- base offset 不是总为 0，不满足 pattern 对齐时必须计算非零 offset

这正是你之前问“row height/column width、block_N 为何影响 descriptor”的根本原因：  
**descriptor不是只存 shape，它还编码了布局和对齐语义。**

---

## 6. OOB（越界）处理：为什么 residual 能“免 padding”

参考文档：
- `5.5.3.3-out-of-boundary-access.md`
- `9.7.9.28-...tensormapreplace.md`（fill_mode）

TMA tensor op 支持 bounding box 跨界检测，且有两种填充策略：
- Zero fill
- OOB-NaN fill

这让你在处理尾块（residual）时，可以描述“理论 tile”，但由硬件处理超界元素，不一定要显式 padding 原始张量。

这正是论文优化“消除 padding 依赖”的硬件基础之一。

---

## 7. WGMMA 与 TMA 的连接点

参考文档：
- `9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md`
- `9.7.15.4-async-proxy.md`

### 7.1 WGMMA 的关键事实

- `wgmma.mma_async` 是异步操作，完成要 `wgmma.commit_group + wgmma.wait_group`
- A 可以寄存器或 shared，B 必须在 shared
- shared 起始地址要求 16B 对齐
- 需要 `wgmma.fence` 来隔离寄存器访问

### 7.2 对你当前问题的直接结论

在 FP8 GEMM 中，WGMMA 负责乘加，不负责你论文里的 residual descriptor 管理。  
descriptor pool / two-phase load-store 属于 **TMA + 调度层** 的优化，目标是喂给 WGMMA 更平滑的数据流。

---

## 8. 对应论文：把“概念”映射到“实现动作”

下面是你读论文时可以直接套用的映射表：

1. **Descriptor Pool**
   - 本质：预建多组 tensor-map（多种 residual 尺寸）
   - 作用：减少运行时 descriptor 生成/修改成本

2. **Optimal Descriptor（按 block_N）**
   - 本质：从 pool 里选一个满足当前 residual 且对齐更优的descriptor
   - 作用：降低 misalignment 引发的额外访问/同步代价

3. **Two-phase load-store**
   - 本质：分两段搬运/写回覆盖 residual，有重叠区域以保证完整覆盖
   - 作用：避免“为了对齐而大规模 padding”

4. **Misalignment Issues（2.3 节）**
   - 本质：descriptor 对齐约束 + 残块尺寸不规则导致的效率损失
   - 作用：解释为什么 naive residual 处理会退化

---

## 9. 一个“最小可理解”伪流程（贴近 DeepGEMM 思维）

```text
for each group g:
  1) 根据 M^g 计算 full tiles + residual
  2) 从 descriptor pool 选 residual 对应 descriptor
     （必要时 tensormap.replace 修改字段）
  3) 做 proxy fence，保证 descriptor 更新可见
  4) 发起 cp.async.bulk.tensor 到 shared，并绑定 mbarrier
  5) mbarrier.wait -> 数据可见
  6) 执行 wgmma.mma_async (可能多组)
  7) wgmma.wait_group 后消费累加结果
  8) residual 写回时采用 two-phase store，减少 padding
```

如果你读到某段代码看不懂，就问自己它属于这 8 步中的哪一步，通常立刻能定位语义。

---

## 10. 你现在最该掌握的 12 条“记忆点”

1. TMA 的核心不是“拷贝”，是“descriptor + async 协议 + 对齐规则”。
2. `cp.async.bulk` 的 `size/src/dst` 都有硬约束（16B 对齐、16B 倍数）。
3. 异步完成不能靠“感觉”，必须 wait（group 或 mbarrier）。
4. mbarrier phase 完成看两个计数：arrival 和 tx-count。
5. tensor-map 更新后要 fence，不然可能读旧值。
6. proxy 模型是 Hopper 上最常见的“看起来对但会错”的来源。
7. swizzle 不是可选装饰，而是 shared 访问性能关键。
8. descriptor stride/base-offset 编码不等于原始 stride 值。
9. OOB fill 是 residual 免 padding 的硬件支点。
10. WGMMA 是 compute 引擎，TMA 是 feed/store 引擎，二者要用同步粘合。
11. `wgmma.mma_async` 的结果可见性同样依赖 commit/wait。
12. 论文里的优化，几乎都可还原成“descriptor 管理 + 对齐感知 + 异步同步”。

---

## 11. 建议你的阅读顺序（最省时间版本）

按下面顺序重读 10 个文档，效率最高：

1. `5.5.8-tensor-map.md`（先认识 descriptor）
2. `9.7.9.25-...asynchronous-copy.md`（再看 copy 指令族）
3. `9.7.13.15-...mbarrier.md`（补齐 completion 机制）
4. `8.9.1.1-asynchronous-operations.md`（统一异步内存模型）
5. `9.7.15.4-async-proxy.md`（理解 proxy）
6. `9.7.13.16-...tensormapcp_fenceproxy.md`（descriptor 更新可见性）
7. `5.5.7-swizzling-modes.md`（布局与对齐）
8. `9.7.15.5-...wgmma.mma_async...md`（看 compute 端约束）
9. `5.5.3.3-out-of-boundary-access.md`（残块越界语义）
10. `9.7.9.28-...tensormapreplace.md`（动态 descriptor 修改）

---

## 12. 下一步我可以继续做什么

如果你愿意，我下一步可以给你两份“配套材料”：

1. **论文 2.2/2.3 对照注释版**：把每一段文字直接标注到 TMA 指令/机制上。  
2. **DeepGEMM 代码定位图**：把这些概念映射到你本地 `DeepGEMM` 的具体文件和函数（例如 scheduler、descriptor 选择、store 路径）。

---

## 13. DeepGEMM 代码定位图（TMA 概念 -> 文件/函数）

下面这张“定位图”只针对你当前本地 `DeepGEMM` 代码（SM90 路径）。

### 13.1 从 API 到 Kernel 的定位骨架

1. **Python/C++ API 分发层**
   - `DeepGEMM/csrc/apis/gemm.hpp`
   - 作用：把 `m_grouped/k_grouped` 等 API 分到 SM90 的 `1d2d/1d1d` runtime 入口

2. **JIT Runtime + descriptor 构建层**
   - `DeepGEMM/csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp`
   - `DeepGEMM/csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp`
   - 作用：选 config、构建 `CUtensorMap`、拼 launch args、JIT 编译并 launch

3. **CUDA Kernel 执行层**
   - `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`
   - `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`
   - 作用：scheduler 调度 + TMA load/store + WGMMA + scale promote + 写回

---

### 13.2 Scheduler（你最关心的“任务切片与分配”）

**代码位置**
- `DeepGEMM/deep_gemm/include/deep_gemm/common/scheduler.cuh`
- 核心符号：`Scheduler<...>`、`get_next_block()`、`get_swizzled_block_idx()`、`is_tma_multicast_valid()`、`get_global_idx()`

**对应概念**
- `GroupedGEMM` 的 group/block 级调度
- 按 `BLOCK_M/BLOCK_N` 切块后，做 persistent scheduling
- 处理 `MGroupedContiguous` / `MGroupedMasked` / `KGroupedContiguous` 的不同索引逻辑
- 处理 SM90 下 multicast 是否可用（奇偶块、peer CTA 存活）

**你读代码时的抓手**
- 看 `get_next_block()`：决定“下一个 CTA 干哪个 tile”
- 看 `get_global_idx()`：决定“tile 对应全局内存哪个偏移”
- 看 `is_tma_multicast_valid()`：决定“这一块能否开 TMA multicast”

---

### 13.3 Descriptor 选择/构建（host 侧）

**代码位置**
- `DeepGEMM/csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp`
- `DeepGEMM/csrc/jit_kernels/impls/sm90_fp8_gemm_1d1d.hpp`
- `DeepGEMM/csrc/jit_kernels/impls/runtime_utils.hpp`

**核心函数**
- `get_best_config<SM90ArchSpec>(...)`
- `make_tma_a_desc(...)`
- `make_tma_b_desc(...)`
- `make_tma_cd_desc(...)`
- `make_tma_sf_desc(...)`

**对应概念**
- 论文里说“descriptor 选择”的第一层，在 DeepGEMM 里表现为：
  - 先选 block/swizzle/stage/multicast 配置（`get_best_config`）
  - 再按该配置构建 A/B/SF/D 的 tensor-map（`make_tma_*_desc`）
- `runtime_utils.hpp` 里最终走 `lazy_cuTensorMapEncodeTiled(...)`，这是 descriptor 真正编码点

**注意点**
- `make_tma_cd_desc(...)` 明确把 D 写回拆成适配 swizzle 的 TMA store 盒子
- `make_tma_sf_desc(...)` 会对 `shape_mn` 做 TMA 对齐（`get_tma_aligned_size`）

---

### 13.4 SF（scale factor）布局变换路径

**代码位置**
- `DeepGEMM/csrc/apis/layout.hpp`
- `DeepGEMM/csrc/jit_kernels/impls/smxx_layout.hpp`

**核心函数**
- `transform_sf_into_required_layout(...)`
- `transform_k_grouped_sf_into_required_layout(...)`
- `get_mn_major_tma_aligned_tensor(...)`
- `get_mn_major_tma_aligned_packed_ue8m0_tensor(...)`

**对应概念**
- “输入 shape/stride 要满足 TMA 布局要求”在 host 侧的实现入口就在这里
- 对 SM90 FP32 SF，主路径是转成 **MN-major + TMA-aligned**
- 这就是你之前问的 `transform_k_grouped_sf_into_required_layout` 的落地代码区

---

### 13.5 Descriptor 动态更新（K-grouped 的关键）

这部分是你要理解“论文 residual/descriptor 池思想”时最像的代码。

**代码位置**
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/common/tma_utils.cuh`

**关键动作（在 `sm90_fp8_gemm_1d1d.cuh` 的 K-grouped 分支）**
- 把 base descriptor 先放到 shared（`smem_tensor_map_*`）
- 每当 group 切换：
  - `tensor_map_replace_global_addr_in_smem(...)`
  - `tensor_map_replace_global_inner_dim_stride_in_smem(...)`
  - 把更新后的 descriptor 写到 `tensor_map_buffer`（global）
  - `tensor_map_release_cta()` / `tensor_map_acquire_cta(...)` 保证跨 proxy 可见性

**对应 PTX 概念**
- `tensormap.replace.*`
- `fence.proxy.tensormap::generic.release/acquire`

**解释**
- 这就是“复用 descriptor + 动态改字段”的真实实现，不是每组都重建全部 descriptor

---

### 13.6 TMA load 路径（kernel 内）

**代码位置**
- `DeepGEMM/deep_gemm/include/deep_gemm/common/tma_utils.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`

**核心符号**
- `tma_copy<...>(...)`（封装 SM90/SM100 的 TMA load/multicast 变体）
- `full_barrier.arrive_and_expect_tx(...)`
- `full_barriers[stage_idx]->wait(phase)`
- `empty_barriers[stage_idx]->arrive(...)`

**对应概念**
- producer/consumer pipeline：TMA warp-group 供数，math warp-group 消费
- 通过 barrier phase + tx-count 做异步完成控制
- multicast 是否启用由 scheduler 判定

---

### 13.7 Compute + dequant（WGMMA 后的 promote）

**代码位置**
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`
- `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh`

**核心符号**
- `WGMMA::wgmma(...)`
- `warpgroup_arrive()` / `warpgroup_commit_batch()` / `warpgroup_wait<0>()`
- `// Promote with scales` 代码块

**对应概念**
- WGMMA 做 FP8 MMA
- DeepGEMM 在 kernel 内用 `scale_a * scale_b * accum` 做 promote（你之前问过这点）

---

### 13.8 Store 路径（你特别关心）

#### A) `1d2d` 路径（`sm90_fp8_gemm_1d2d.cuh`）
- 先把 `final_accum` 写到 shared（含 swizzle/padding 地址计算）
- `cute::tma_store_fence()`
- `cute::SM90_TMA_STORE_2D::copy(...)`（batched 时 `SM90_TMA_STORE_3D::copy(...)`）
- `cute::tma_store_arrive()`

#### B) `1d1d` 路径（`sm90_fp8_gemm_1d1d.cuh`）
- shared 写回后 `cute::tma_store_fence()`
- `cute::SM90_TMA_REDUCE_ADD_2D::copy(...)`
- `cute::tma_store_arrive()`

**对应概念**
- “store 路径”不是直接 global store，而是 shared staging + TMA store
- 不同 kernel 采用不同 store 指令族（普通 store vs reduce-add）

---

### 13.9 论文概念与当前主线代码的关系（避免混淆）

1. **已直接对应到主线代码的**
   - scheduler 驱动 grouped 调度
   - descriptor 动态替换（K-grouped）
   - proxy fence 保证 descriptor 可见性
   - TMA load/store pipeline + barrier 协议

2. **你论文里强调但主线不一定“同名实现”的**
   - “Descriptor Pool / Optimal Descriptor（按 block_N）”在论文里是更系统化策略；主线里你能看到的是 descriptor 复用与动态替换机制基础
   - “Two-phase load-store”如果在你当前分支没有同名实现，通常意味着论文优化在专门分支（你之前提到的 `tma_adaptive_main`）更完整

---

### 13.10 实操定位建议（看代码时按这个顺序跳）

1. `sm90_fp8_gemm_1d2d.hpp` 或 `sm90_fp8_gemm_1d1d.hpp` 看 `get_best_config` + `make_tma_*_desc`
2. 进对应 `.cuh`，先看 `Scheduler` 初始化和 `while (scheduler.get_next_block(...))`
3. 看 TMA warp-group 分支：`tma_copy` + barrier
4. 看 math warp-group 分支：`WGMMA` + `Promote with scales`
5. 看末尾 store：`tma_store_fence` + `SM90_TMA_*_copy`
6. 若是 K-grouped，再单独看 descriptor replace + proxy fence 代码段

# 术语
## opaque object（不透明对象）
它的意思是：**“你知道它是什么，知道怎么用它，但你不应该（也不能）关心或修改它的内部结构。”**

你可以把它理解为一个 **“黑盒” (Black Box)**。

### 1. 核心含义
*   **字面意思**：Opaque 意为“不透明的”，你看不到盒子内部。
*   **技术含义**：该对象的内部数据布局（内存里每个字节代表什么）对使用者是隐藏的。
*   **使用方式**：你只能通过官方提供的 **API 函数** 来创建、初始化或操作它，而不能直接访问其成员变量或手动修改其二进制内容。

### 2. 结合你的 CUDA 文档上下文
在你提供的这段关于 **Tensor-Map (TMA)** 的描述中：

> "The tensor-map is a 128-byte opaque object..."

这意味着：
1.  **大小固定**：你知道它占用 **128 字节** 的内存空间。
2.  **结构未知**：虽然你知道它是 128 字节，但这 128 字节里具体哪几位表示“维度”，哪几位表示“地址”，哪几位表示“步长”，**对程序员是隐藏的**。
3.  **不可手动填充**：你不能自己定义一个 `struct` 然后 `memset` 或者逐个字段赋值。
4.  **必须通过 API 初始化**：你必须调用 CUDA 提供的 API（例如 `cuTensorMapEncodeTiled`）来填充这 128 字节。
5.  **硬件直接消费**：这 128 字节是专门给 GPU 硬件单元（TMA 单元）或 PTX 指令（如 `cp.async.bulk.tensor`）看的，硬件知道如何解码这 128 字节，但人类不需要知道。

### 3. 为什么要设计成 Opaque Object？
NVIDIA 这样设计主要有以下几个好处：

*   **硬件抽象与兼容性**：
    如果未来 GPU 架构升级（比如从 Hopper 到 Blackwell），Tensor-Map 的内部编码格式可能会变。如果是透明结构（公开字段），你的代码可能会因为依赖了旧的字段布局而崩溃。如果是 Opaque 的，NVIDIA 只需要更新驱动/API 的内部实现，你的代码（调用 API 的部分）不需要修改。
*   **安全性**：
    防止用户填入非法的组合。通过 API 初始化，驱动程序可以检查参数是否合法（例如维度是否匹配、地址是否对齐），避免硬件出错。
*   **简化编程**：
    程序员不需要关心复杂的位掩码（bitmask）或特定的对齐要求，只需关注逻辑参数（如张量形状、数据类型）。

### 4. 代码对比示例

#### ❌ 错误的做法（把它当透明结构）
假设你试图猜测它的内部结构并直接赋值（这是禁止的）：
```c
// 伪代码，千万不要这样做
struct MyTensorMap {
    uint64_t address;
    int32_t dim0;
    // ... 猜测的其他字段
};
struct MyTensorMap map;
map.address = 0x1000; // 错误！内部布局可能不是这样的
map.dim0 = 128;
```

#### ✅ 正确的做法（把它当不透明对象）
```c
// 1. 分配 128 字节内存 (通常在 .global 或 .const 空间)
cuTensorMap tensor_map; // 实际上是一个 128 字节的对齐结构

// 2. 通过 API 初始化 (黑盒填充)
cuTensorMapEncodeTiled(
    &tensor_map,             // 不透明对象的指针
    CUtensorMapDataType::F32,// 数据类型
    2,                       // 维度
    globalAddress,           // 全局地址
    globalDim,               // 全局维度
    stride,                  // 步长
    // ... 其他参数
);

// 3. 在 Kernel 中直接使用
// PTX 指令会直接读取这 128 字节，不需要你解析它
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [...], [tensor_map], ...;
```

### 5. 其他常见的 Opaque Object 例子
为了帮助你理解，这里有一些其他领域的例子：

*   **C 语言中的 `FILE*`**：
    当你使用 `fopen` 时，返回一个 `FILE*` 指针。你知道用它来读写文件，但你不知道 `FILE` 结构体内部具体有哪些字段（缓冲区指针、文件描述符等），也不应该直接修改 `file_ptr->buffer`。
*   **CUDA Stream (`cudaStream_t`)**：
    它是一个不透明句柄。你只知道用它来同步或异步执行，不知道它内部是环状缓冲区还是其他结构。
*   **操作系统中的 Handle**：
    Windows API 中大量的 `HANDLE`，比如文件句柄、进程句柄，都是不透明对象。

### 总结
在 CUDA 文档中看到 **opaque object** 时，请遵循以下原则：
1.  **不要** 尝试解析它的内部字节。
2.  **不要** 手动 `memset` 或复制它（除非是整体拷贝且文档允许）。
3.  **必须** 使用官方提供的 API 来初始化和配置它。
4.  把它当作一个**“通行证”**或**“令牌”**：你持有它，传给硬件，硬件就能干活，至于令牌里写了什么，你不需要知道。