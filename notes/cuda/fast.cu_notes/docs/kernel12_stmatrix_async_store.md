# Kernel 12：`stmatrix` 加速写 `sC` + 分 Consumer TMA Store

对应源码：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_12.cuh`  
对照基线：`/home/cailun/codes/cuda_codes/fast.cu/examples/matmul/matmul_11.cuh`（Hilbert + 异步 Store）  
（多根工作区里也可 `@fast.cu/examples/matmul/matmul_12.cuh`。）  
Blog：OCR 副本与 Substack 正文在 Kernel 11 / Conclusion 后**没有 Kernel 12 章节**（blog 主线止于 Hilbert ≈764 TFLOPs）。  
本文件是仓库后续增量（README 记录的 HEAD 含 `kernel12` PR），**只对照源码相对 Kernel 11 的 diff**。  
前序：[kernel11_hilbert_curves.md](kernel11_hilbert_curves.md)、[kernel10_async_stores.md](kernel10_async_stores.md)

术语沿用 Kernel 10/11：`sC`、TMA `store_async`、双 Consumer、Hilbert `Schedule<2>`、cluster。  
本文**主线是把「寄存器 → sC」从标量 store 换成 warp 级 `stmatrix`，并让每个 Consumer 各自提交自己的 TMA Store**。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| 和 blog / Kernel 11 的关系 | §一句话；§为何 blog 没有 |
| `stmatrix` 改了啥 | §主线 1：stmatrix |
| 为何 `sC` 要 pad、C map 变 72 | §主线 2：padding |
| 谁发 TMA、barrier 为何变 128 | §主线 3：分 Consumer Store |
| 对着源码 | §源码锚点 |

---

## 一句话

Kernel 11 已是「Hilbert + 寄存器→`sC`→TMA→GMEM」。Kernel 12 不动调度与 MMA，只改 **写回 `sC` 的方式** 和 **TMA Store 的粒度**：

1. 用 **`stmatrix.sync.aligned.m8n8.x4.trans`** 按 wgmma accumulator 布局批量写入 SMEM（源码注释指向 PTX stmatrix / WGMMA fragment 图）。  
2. **`sC` 按 Consumer 加 padding**（`B_WG_M+8`），C 的 TMA box 开 `padding`（最快维 72）。  
3. 每个 Consumer 组自己 `bar.sync(128)` 后由 **`tid==0` `store_async` 本条带**，不再 256 人齐步、单线程搬整块 `sC`。

Hilbert / cluster / multicast / `ScaleD=0` **保持 Kernel 11**。仓库 `matmul.cu` 可选 `case 12` 跑本 kernel。

---

## 为何 blog 没有

Blog Conclusion 停在 Kernel 11。  
`matmul_12.cuh` 是后续 PR 叠在 11 上的 Store 路径精修，**没有独立 blog 叙事或官方 TFLOPs 表**；读本文以源码 diff 为准。

---

## 相对 Kernel 11 改了什么

| 项 | Kernel 11 | Kernel 12 | 意图 |
| --- | --- | --- | --- |
| 寄存器→`sC` | 标量 `block_sC[...] = v` | **`stmatrix` ×4×b16** | 匹配 fragment，少指令/更好 SMEM 通路 |
| `sC` 形状 | `C[BN*BM]` | **`C[BN*(BM+(BM/64)*8)]`** | 每 Consumer 条带 +8 行 pad |
| 条带步长 | `B_WG_M` | **`B_WG_M_PADDED = B_WG_M+8`** | 与 pad / stmatrix 寻址一致 |
| 写完同步 | `bar.sync …, 256`（两 Consumer 一起） | **每组 `bar.sync(wg_idx+2), 128`** | 组内齐即可发本条带 TMA |
| 谁 `store_async` | `threadIdx.x==128` 搬整块 `sC` | **每 Consumer `tid==0` 搬 `block_sC`** | 两条带并行提交 |
| TMA 坐标 | 整 tile `(m*BM, n*BN)` | **条带 `(m*BM+wg_idx*B_WG_M, n*BN)`** | 与分条 store 对齐 |
| C tensor map | `<BN, BM, swizzle=false>` | **`<BN, BM/num_consumers, false, padding=true>`** | box 高=64、宽维 pad 到 72 |

---

## 主线 1：`stmatrix` 写 `sC`

算完一个输出 tile 后（仍先 `cp.async.bulk.wait_group 0`）：

```cpp
// fp32 累加器 → bf16 临时
d_bf16[k] = (bf16)d[m_it][w/16][k];

asm volatile(
  "stmatrix.sync.aligned.m8n8.x4.trans.shared::cta.b16 "
  "[%0], {%1, %2, %3, %4};"
  :: "r"(addr), "r"(data_ptr[0]), ...);
```

要点：

- **`.trans` + `.x4`**：一次交 4 个 `m8n8` b16 tile，布局与 wgmma `D` fragment 对齐（源码引用 PTX §stmatrix 与 WGMMA register fragment 图）。  
- 地址用预计算的 `base_addr`（按 `warp`/`lane` 编进 padded `block_sC`），再加 `(w*B_WG_M_PADDED + m_it*WGMMA_M)*sizeof(bf16)`。  
- 相对 Kernel 11 手写 8 次标量 store：更短、且按硬件期望的矩阵布局落 SMEM，便于后续 TMA 按 box 读出。

---

## 主线 2：`sC` padding 与 C 的 TMA box

```cpp
// SMEM
bf16 C[BN * (BM + (BM/64)*8)];  // BM=128 → +16；即每 Consumer +8

constexpr int B_WG_M_PADDED = B_WG_M + 8;  // 64+8=72
bf16* block_sC = sC + wg_idx * B_WG_M_PADDED * BN;
```

| 量 | 值（本配置） |
| --- | --- |
| 每 Consumer 逻辑高 | `B_WG_M = 64` |
| 每 Consumer 带 pad 高 | **72** |
| 整块 `sC` 高 | `72×2 = 144 = BM+16` |

Host 侧 C map：

```cpp
create_tensor_map<BN, BM/NUM_CONSUMERS, /*swizzle=*/false, /*padding=*/true>(C, N, M);
// smem_box_shape[0] = padding ? 72 : 64
// BlockMajorSize = 64（一条 Consumer 带）
```

TMA 每次从 **一条 padded 条带**（72×… 几何）搬到 GMEM 对应 `B_WG_M` 行区域；pad 吸收 stmatrix/swizzle 对齐需求，避免和「紧凑 `B_WG_M` 步长」拧在一起。

---

## 主线 3：分 Consumer 提交 TMA Store

Kernel 11：

```text
两 Consumer 都写完整块 sC
→ bar.sync(256)
→ 仅 thread 128 store_async(整块 sC)
```

Kernel 12：

```text
本 Consumer 用 stmatrix 写完自己的 block_sC
→ bar.sync(本 wg，128 人)
→ 本组 tid==0：
     store_async(tensorMapC, block_sC,
                 num_block_m*BM + wg_idx*B_WG_M,
                 num_block_n*BN)
→ commit_group
```

效果：

- 两组 Consumer **不必互相等** 才开始 TMA（只需组内 128 齐）。  
- 两条 TMA Store 可重叠发出（各写 C 的不同 M 条带）。  
- 与「双 Consumer 算不同 `B_WG_M`」的分工一致，Store 侧也按条带拆开。

---

## 路径对比（写回）

```text
Kernel 11:
  regs --标量--> sC[整块 BM×BN] --单次 TMA--> GMEM

Kernel 12:
  regs --stmatrix--> sC[条带0 | pad] --TMA--> GMEM 行带 0
                 \-> sC[条带1 | pad] --TMA--> GMEM 行带 1
```

前面的 Hilbert 发牌、cluster multicast、K 维流水线不变。

---

## 本仓库配置（`runKernel12`）

与 Kernel 11 相同的 launch 骨架：

```cpp
BM=128, BN=256, BK=64, QSIZE=3
CLUSTER_M=2, CLUSTER_N=1, NUM_SM=128
+ Hilbert _dspace
+ d_tma_map_C = create_tensor_map<BN, 64, false, true>(...)
```

---

## 源码要点

1. Consumer 入口预计算 `base_addr`（与 `wg_idx`、lane/warp 绑定）。  
2. Tile 末：`wait_group` → fp32→bf16 → `stmatrix` 双重循环（`m_it` × `w`）。  
3. `bar.sync(wg_idx+2, 128)`；`tid==0` 对本 `block_sC` `store_async`。  
4. `create_tensor_map` 新增模板参数 `padding`；仅 C 启用。  
5. 其余：同 Kernel 11（`Schedule<2>`、cluster、`load_async_multicast`、`ScaleD=0` 首条等）。

---

## 与 Blog / 前序对齐

| 项 | 说明 |
| --- | --- |
| Blog Kernel 12 | **无**；本文纯源码笔记 |
| 相对 Kernel 10/11 的 async store | 仍是 regs→SMEM→TMA；12 优化中间「落 SMEM」与「谁提交 TMA」 |
| 性能数字 | 源码/blog 均未在 OCR 正文给出；需自行 benchmark `matmul.cu` case 12 |

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `stmatrix.…m8n8.x4.trans.…` | fragment→SMEM |
| `B_WG_M_PADDED` / `C[BN*(BM+…)]` | 条带 padding |
| `base_addr` + `w*B_WG_M_PADDED` | stmatrix 寻址 |
| `bar.sync(wg_idx+2, 128)` | 单 Consumer 组内齐 |
| `store_async(…, block_sC, m*BM+wg*B_WG_M, …)` | 分条带 TMA |
| `create_tensor_map<…, false, true>` | C box 带 72 padding |

---

## 阅读顺序建议

1. 先有 [kernel10_async_stores.md](kernel10_async_stores.md) 的 `sC`+TMA 图像  
2. 再读本文三条主线（stmatrix → pad → 分条 Store）  
3. Hilbert 仍见 [kernel11_hilbert_curves.md](kernel11_hilbert_curves.md)  
4. 性能以本地跑 `runKernel12` 为准（blog 无表）
