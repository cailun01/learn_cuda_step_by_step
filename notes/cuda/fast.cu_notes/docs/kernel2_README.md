# Kernel 2 笔记导航

对应源码：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)

**Blog 导航**

| Blog | 与本仓库关系 |
| --- | --- |
| [Pranjal — Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) | 主对照；Kernel 2 ≈ 本仓库路径起点 |
| [Hamza — Optimising GEMM on H100](https://hamzaelshafie.bearblog.dev/worklog-optimising-gemm-on-nvidia-h100-for-cublas-like-performance-wip/) | Kernel 7 ≈ 本仓库主路径；store 带 α/β |
| [Simon — CUDA Matmul → cuBLAS-like（A6000）](https://siboehm.com/articles/22/CUDA-MMM) | 前作；Hopper 前的 tiling / 寄存器路径 |
| [Aleksa — Matmul / CPT4 swizzle](https://www.aleksagordic.com/blog/matmul#cpt4) | SMEM swizzle 深挖 |

本页是 Kernel 2 学习文档的**入口**。正文分工不同，按目标选路径即可。

---

## 文档一览

| 文件 | 角色 | 适合 |
| --- | --- | --- |
| [kernel2_developer_path.md](kernel2_developer_path.md) | **开发者拼装**：目标 → API 购物单 → 焊装顺序 | 想按「作者怎么造」读，而不是被动跟行号 |
| [kernel2_tma_tutorial.md](kernel2_tma_tutorial.md) | **教程总览**：TMA 背景、两条硬件管道、Host/Device 主路径 | 第一次读；建立全局图 |
| [kernel2_descriptors.md](kernel2_descriptors.md) | **描述符深挖**：`CUtensorMap` / `cuTensorMapEncodeTiled`、最快维、`make_smem_desc`、LBO/SBO | 卡在 map 参数或 smem desc |
| [kernel2_compute_notes.md](kernel2_compute_notes.md) | **源码走读**：`matmulKernel2` 逐段（barrier、`arrive_tx`、wgmma、store） | 对着 `.cuh` 跟控制流 |

```text
                    kernel2_README.md  ← 你在这里
                           │
           ┌───────────────┼───────────────┬──────────────┐
           ▼               ▼               ▼              ▼
   developer_path   tma_tutorial    descriptors    compute_notes
    （目标→焊装）     （管道总览）     （两类描述符）    （逐行执行）
```

---

## 推荐阅读顺序

### A. 第一次学 Kernel 2（默认）

1. （可选）[developer_path](kernel2_developer_path.md)：先建立「要造什么 / 先焊哪块」  
2. [tutorial](kernel2_tma_tutorial.md) §1–§4（背景 + 两条管道 + 伪代码走读）  
3. [compute_notes](kernel2_compute_notes.md) §1 → §3 → §4 → §5（对着源码）  
4. 遇阻再进 [descriptors](kernel2_descriptors.md)（tensor map / `make_smem_desc`）

### B. 只想搞懂「地图怎么填」

1. [tutorial](kernel2_tma_tutorial.md) §5（检查清单）  
2. [descriptors](kernel2_descriptors.md) 全文前半（`create_tensor_map` 逐步读）

### C. 只想搞懂异步同步 / wgmma

1. [compute_notes](kernel2_compute_notes.md) §2（barrier）、§3（`arrive_tx`）、§4（fence / commit / wait / `mma_async`）  
2. 需要 PTX 空间修饰符 / `cde`→`ptx` 证据时看 [tutorial](kernel2_tma_tutorial.md) §1.2

### D. Store 映射看不懂

→ [compute_notes](kernel2_compute_notes.md) §5（`row` / `col` / 三层循环）

---

## 主题速查

| 主题 | 去哪 |
| --- | --- |
| 按开发者思路：目标 / 购物单 / 焊装顺序 | [developer_path](kernel2_developer_path.md) |
| TMA 是什么、官方 API 分层 | [tutorial](kernel2_tma_tutorial.md) §1 |
| WMMA → MMA → WGMMA 简史；65536 MAC | [tutorial](kernel2_tma_tutorial.md) §1.1b |
| TMA swizzle / 少手写 pad；Aleksa 深挖 | [tutorial](kernel2_tma_tutorial.md) §1.1 |
| `cde::` ↔ `cuda::ptx::` 证据 | [tutorial](kernel2_tma_tutorial.md) §1.2 |
| `shared::cta` vs `shared::cluster` | [tutorial](kernel2_tma_tutorial.md) §1.2；[descriptors](kernel2_descriptors.md) PTX 示例旁注 |
| 最快维、A/B map 参数 | [descriptors](kernel2_descriptors.md) |
| `tma_map_host` vs `tma_map_d`、map 缓存限制 | [descriptors](kernel2_descriptors.md) 生命周期；[tutorial](kernel2_tma_tutorial.md) §7 |
| `make_smem_desc` / LBO / SBO；**SBO=1024 手算**；`encode>>4` | [descriptors](kernel2_descriptors.md) 后半 |
| descriptor bits 51–49（base offset） | [descriptors](kernel2_descriptors.md) Matrix Descriptor 表 |
| `__cvta_generic_to_shared` 为何必须 | [descriptors](kernel2_descriptors.md)「逐行在干什么」 |
| A/B/D 放置规则（B 必须 SMEM） | [compute_notes](kernel2_compute_notes.md) §4 `wgmma64` |
| `barrier` / `init` / `arrive_tx` | [compute_notes](kernel2_compute_notes.md) §2–§3 |
| `wgmma.fence` / `commit_group` / `wait_group` | [compute_notes](kernel2_compute_notes.md) §4 |
| `wgmma.mma_async.m64n64k16` | [compute_notes](kernel2_compute_notes.md) §4 |
| 为何 4 次 wgmma、`BK=64` | [compute_notes](kernel2_compute_notes.md) §4；[tutorial](kernel2_tma_tutorial.md) §4 |
| Store：`row` / fragment 写回 | [compute_notes](kernel2_compute_notes.md) §5 |
| Store 无 α/β vs Hamza | [compute_notes](kernel2_compute_notes.md) §5 末、§6 |
| 与 blog 差异 | [compute_notes](kernel2_compute_notes.md) §6 |

---

## 源码锚点

| 代码 | 笔记 |
| --- | --- |
| `create_tensor_map` / `allocate_and_create_tensor_map` | [descriptors](kernel2_descriptors.md)、[tutorial](kernel2_tma_tutorial.md) §5 / §7 |
| `make_smem_desc` / `matrix_descriptor_encode` | [descriptors](kernel2_descriptors.md) |
| `matmulKernel2` 主体 | [compute_notes](kernel2_compute_notes.md) |
| `runKernel2`（map 缓存、尺寸 assert） | [tutorial](kernel2_tma_tutorial.md) §7 |

---

## 本地 CUDA 文档根路径

三份正文引用官方文档时，相对此根：

```text
/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/
```

常用子路径：`cuda-guide/04-special-topics/`、`ptx-docs/9-instruction-set/`、`cuda-driver-docs/modules/`。
