**结论：这份 MD 能跟上原文结构，但作为 PDF OCR 结果，错误很多，不能当可信副本用。** 正文大段缺失、脚注几乎全丢，代码损坏尤其严重。

对照原文：[Worklog: Optimising GEMM on NVIDIA H100…](https://hamzaelshafie.bearblog.dev/worklog-optimising-gemm-on-nvidia-h100-for-cublas-like-performance-wip/)

---

### 1. 正文缺失（高优先级）

| 原文有、MD 没有 | 位置 |
|---|---|
| 前 7 个 kernel 只用 FP32、二阶段再上 Tensor Core / 混合精度、与 cuBLAS 的对比方式 | Introduction |
| “All code is available… FP32 and BF16+FP32 mixed precision” | Introduction 末 |
| SM fuse-off / manufacturing yield 说明 | H100 Architecture |
| “In practice, an SM can host multiple thread blocks…” | Warp Schedulers |
| 228 KiB SMEM 并非精确值、`228 − num_blocks * 1 KiB` | SMEM & L1 |
| register shuffle 例外说明 | Register Memory |
| 电影院座位类比讲 remapping | Kernel 1 |
| Speed of Light / power throttling / Horace He 长注 | Kernel 1 末 |

MD 里只剩 `$^{1}$`…`$^{20}$` 之类标记，**脚注正文基本都没了**。

---

### 2. 代码损坏（最严重）

原文：
```cpp
float* __restrict__ C, int M, int N, int K, ...
```

MD 常见误识：
- `float* __int M, int N, int K`（Kernel 1）
- `float* int M, int N, int K`（Kernel 2）
- 全文 **0 处** 正确的 `__restrict__ C`

其它明显坏例：

- Kernel 1：函数在 remapping 后过早 `}`，`if`/`for` 被甩到函数外  
- Kernel 5：`ROWS_PER_THREAD, COLS_PER_THREAD>` 被吞成  
  `ROWS_PER_global__void sgemm_vectorised(...)`  
- Epilogue：原文约十几行正确写法；MD 被展开成大量错误赋值、括号不闭合，且  
  - `#undef` → `#十万def`  
  - `__bfloat162float` → `_bfloat162float`  
  - 正确的 `row + 8 + row_tile_base_C` / `d[...][2]`/`[3]` 布局丢失  
- `reinterpret_cast<float4？(`（乱码问号）多处  
- `sgemm_1D_registertiling` 在 MD 中搜不到完整函数名  

---

### 3. 标识符 / 术语 OCR 错

| MD | 原文 |
|---|---|
| `ptxs` | `ptxas` |
| `Streaming ASsembler` | `Streaming ASSembler` |
| `block $_1$dx` / `thread $_1$dx` | `blockIdx` / `threadIdx` |
| `subtitle` | `subtile` |
| `shared4`（某处） | `sharedA` |
| `tx COLS_PER_THREAD` 等 | 乘号 `*` 常被吃掉 |

`GoodBolt` 与网页一致（作者笔误，本应是 Godbolt），不算 OCR 独有问题。

---

### 4. 格式与附属问题

- 图片变成百度 OCR 临时 URL，会过期；原文链接（GitHub、LinkedIn、Aleksa 等）多变成无链接下划线文本  
- 部分图注被 OCR 进正文（如 “block at row 3…”），网页 HTML 正文未必有这些字  
- 页脚被识别成 `Powered by Bear $\Omega\bullet\bullet\bullet$`  
- 段落常被 PDF 分页切断（例如 SoL 那句被拆进居中 div）

---

### 建议

若要学习或引用，**以网页原文为准**；这份 MD 只适合当带图草稿。若要一份干净 MD，更稳妥的是直接从网页转 Markdown，而不是修这份 OCR——代码和脚注修复量很大。

需要的话我可以按网页原文重生成一份干净 Markdown（保留结构、代码和脚注）。