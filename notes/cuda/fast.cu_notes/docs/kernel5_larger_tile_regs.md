# Kernel 5：推大 Tile + 双 Consumer + 寄存器重分配

对应源码：[`examples/matmul/matmul_5.cuh`](../examples/matmul/matmul_5.cuh)  
对照基线：[`examples/matmul/matmul_4.cuh`](../examples/matmul/matmul_4.cuh)（Producer/Consumer + 环形队列）  
Blog：[Outperforming cuBLAS on H100](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) → **Kernel 5: Pushing Tile size limit**（以章节标题为准；文首总表偶有编号偏移）  
本地 OCR 副本（可选）：`learn_cuda_step_by_step/markdowns/blog/Outperforming cuBLAS on H100_ a Worklog.pdf_by_PaddleOCR-VL-1.6.md`（约 426–476 行）  
前序：[kernel4_hiding_load_latency.md](kernel4_hiding_load_latency.md)

术语沿用 Kernel 4：**warp-group**（128 线程）、**槽**、`full`/`empty`、`QSIZE`。  
本文**核心主题是 register spilling**：为何一推大 tile 就崩，以及 Kernel 5 如何解。  
流水线握手细节以 [kernel4_hiding_load_latency.md](kernel4_hiding_load_latency.md) 为主，本文只写相对增量。

**阅读地图**

| 你想… | 看哪 |
| --- | --- |
| **spill 是什么、为何慢** | **§Register spilling（必读）** |
| Kernel 5 怎么解 spill | §Register spilling → Kernel 5 的两层解法 |
| Kernel 4 → 5 配置差 | §相对 Kernel 4 |
| SMEM / grid / TMA | §本仓库配置；§资源与 grid |
| 双 Consumer / `setmaxnreg` | §双 Consumer；§寄存器重分配 |
| barrier 257 握手 | §Barrier bootstrap（257） |
| 对着源码 | §源码要点 |

本地 CUDA 文档根：

```text
/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/
```

---

## 一句话

在 Kernel 4（藏 Load）之上，把输出 tile 推到 **`128×256`**：同一块 A tile（`128×64`）服务更宽的 N，算术强度更高。若仍用 1 个 Consumer，每线程寄存器顶满 → **register spilling** → wgmma 被串行化 → 吞吐约 **123 TFLOPs**。  
Kernel 5 的**主解法**是加 **第二个 Consumer**，把累加器按 M 切开；再用 **`setmaxnreg`** 把预算从 Producer 挪给 Consumer（锦上添花）。

Blog：双 Consumer ≈ **610 TFLOPs**；再加 `setmaxnreg` ≈ **631**（table **631.9**；Kernel 4 ≈ 498）。

---

## Register spilling（原因 + Kernel 5 解法）

### 官方在说什么

出处：`cuda-guide/02-basics/writing-cuda-kernels.md`（§Registers / §Local Memory）；上限见 `hopper-tuning-guide`（每线程最多 **255** 个 32-bit 寄存器，H100 SM 共 **64K** 寄存器）。

| 概念 | 含义 |
| --- | --- |
| **寄存器** | SM 上、线程私有的最快存储；编译器分配，程序员间接影响 |
| **Local memory** | 逻辑上「线程私有」，**物理上在 device memory（类似全局内存）**；延迟/带宽与 GMEM 同级 |
| **Register spilling** | 内核要用的寄存器 **超过可用额度** 时，编译器把一部分变量 **spill 到 local memory**，用时再 load 回来 |

指南写明：自动变量在「核用的寄存器超过可用」时会进 local memory，**这就是 register spilling**。  
检测：`nvcc -Xptxas=-warn-spills` / `-warn-lmem-usage`，或 `-res-usage` 看 local memory 用量。

为何性能会崩：

1. Spill 访问 ≈ **全局内存延迟**，比寄存器慢几个数量级。  
2. 若 spill 夹在 **异步 Tensor Core（wgmma）流水线**中间，编译器/硬件无法再把多条 `mma_async` 好好 batch → blog 的 *「wgmma serialized due to insufficient register resources」*。  
3. Occupancy 与 spill 常互相牵扯：强行 `-maxrregcount` 压寄存器可能多驻留几个 block，但 **更容易 spill**。

两道「墙」要分清：

| 墙 | 限制 | 本例里 |
| --- | --- | --- |
| **每线程上限** | **≤ 255** regs/线程 | 单 Consumer 扛 `128×256` 时，**先撞这堵墙** |
| **每 SM 总量** | 64K regs/SM | 整 block 累加器未必先爆（blog：输出大约只占一半） |

所以：spill 往往是 **「每线程太肥」**，不一定是「整 SM 寄存器不够」。

### 本问题里 spill 怎么发生的（Blog 失败案例）

失败配置 = **在 Kernel 4 骨架上硬推 `BN=256`**：仍 **256 线程（1 Producer + 1 Consumer）**，ptxas 符号名仍是 blog 里的 **`matmulKernel4`**。不是算法公式错了，而是 **单 Consumer 扛不下更大累加器**。

```text
输出元素：128 × 256 = 32768 个 fp32 累加槽位
摊到 128 线程：32768 / 128 = 256 个 fp32 累加槽位/线程
再叠加循环变量、指针、临时量
→ 超过硬件每线程 255 寄存器上限 → spill
```

（blog 原文写 *「32768 registers」*，实际指 **32768 个 fp32 累加元素**，不是 32768 个硬件寄存器。见 §与 Blog 的差异。）

后果（blog）：ptxas C7511 警告 + 吞吐约 **123 TFLOPs**（相对 Kernel 4 的 ~498 约 5× 倒退）。  
根因不是「SMEM 不够」，而是 **累加器把每线程撑爆**。

想复现（不必改仓库）：把 Kernel 4/5 改成 `BN=256` 且 `NUM_THREADS=256`（1 Consumer）即可观察 spill。

### Kernel 5 的两层解法

```text
主药（消除致命 spill）：
  1 Producer + 2 Consumer
  输出按 M 切成两块 64×256
  → 每 Consumer 累加器约减半 → 每线程不再需要 256 个累加槽位
  → wgmma 可再 batch → ~610 TFLOPs
  （blog Profiling：此时 compiler 默认约 168 regs/线程；
    block 合计 168×384 ≈ 64512，已贴 SM 上限）

辅药（在能跑的前提下再挤）：
  setmaxnreg：Producer dec 到 24，Consumer inc 到 240
  → 空转组吐出寄存器，计算组吃进 CTA 寄存器池
  → ~631 TFLOPs（blog 猜测还减轻 bank conflict）
```

| 步骤 | 做什么 | 主要解决 |
| --- | --- | --- |
| **双 Consumer** | `NUM_THREADS=128*3`，`B_WG_M=64`，`d[B_WG_M/…]` | **每线程**寄存器墙 / spill / wgmma 串行 |
| **`setmaxnreg`** | Producer `dec`，Consumer `inc` | 组间寄存器 **倾斜**（不是消 spill 的主因） |
| **`QSIZE` 5→3** | 每槽 B 变大后的 SMEM 折中 | SMEM 预算，与 spill 正交 |

一句话对照官方定义：  
指南说 spill = 寄存器不够 → 落到 local memory；Kernel 5 先用 **更多线程分摊累加器** 让「够用」，再用 Hopper **`setmaxnreg`**（`ptx-simple/ptx-isa-misc.md`：按 warp-group 从 CTA 寄存器池借还）做精细分配。

**资源不是免费 lunch：** 384 线程 + ≈144 KB SMEM + 双 Consumer 高寄存器（setmaxnreg 后仍约 64512/block）→ 通常 **每 SM 仅 1 个 block 或极低 occupancy**。631 TFLOPs 是用资源堆出来的吞吐，不是「加指令就白捡」。

---

## 相对 Kernel 4 改了什么

| 项 | Kernel 4 | Kernel 5 | 意图 |
| --- | --- | --- | --- |
| 输出 tile | `128×128` | **`128×256`** | 更大 N → 更大 wgmma；**同一块 A（128×64）复用到更宽 N** |
| wgmma | `m64n128k16` | **`m64n256k16`**（`WGMMA_N=BN`） | 一条指令盖住整块 BN |
| 线程 | 256 = 1P + 1C | **384 = 1P + 2C**（`128*3`） | **摊薄每线程寄存器，消 spill** |
| `QSIZE` | 5 | **3** | BN 变大 → 每槽 SMEM 更大，减深度保预算 |
| 动态 SMEM | **160 KB** | **≈144 KB** | 单槽 32→48 KB，深度 5→3 |
| Barrier expected | `128+1=129` | **`2*128+1=257`** | 两个 Consumer 组都要报到 |
| 累加器 `d` | `d[BM/…][…]`（整块 BM） | **`d[B_WG_M/…][…]`**，按 `wg_idx` 切 M | 每 Consumer 只扛 `64×256` |
| `setmaxnreg` | 无（`num_regs` 写了没用） | **Producer `dec`，Consumer `inc`** | 寄存器倾斜到计算组 |
| Grid `N/BN` | `N/128` | **`N/256`（约一半）** | 同样 M×N，N 方向 block 更少 |
| 流水线骨架 | full/empty 环形 | **不变** | 仍是藏 Load |

---

## Blog 叙事（与上一节对应）

1. 在 Kernel 4 骨架上硬上 `BN=256`（仍 1 Consumer）→ spill / ~123 TFLOPs。  
2. 2 Consumer → ~610；`QSIZE` 5→3；compiler 约 **168 regs/线程**。  
3. `setmaxnreg` 24/240 → ~631（631.9）。

---

## 本仓库配置（`runKernel5`）

```cpp
BM = 128, BN = 256, BK = 64
NUM_THREADS = 128 * 3   // 384：wg_idx 0=Producer；1、2=Consumer
QSIZE = 3
```

| 派生量 | 值 |
| --- | --- |
| `num_consumers` | `(384/128)-1 = 2` |
| `B_WG_M` | `BM/2 = 64` |
| `WGMMA_N` | `256` → `wgmma256` |
| `init` expected | `2*128+1 = 257` |
| 每槽 A+B | `(128×64 + 64×256) × 2` bf16 = **48 KB** |
| 总动态 SMEM | `3 × 48 KB` = **147456 B ≈ 144 KB** |

| | Kernel 4 | Kernel 5 |
| --- | --- | --- |
| 每槽 A+B | **32 KB** | **48 KB**（B 变宽） |
| `QSIZE` | 5 | 3 |
| 总动态 SMEM | **160 KB** | **≈144 KB** |

「BN 变大 → 单槽更大 → `QSIZE` 从 5 降到 3」：总 SMEM 略降，但每槽更深的 B 换来更大输出 tile。

`M` 须被 **128** 整除，`N` 须被 **256** 整除。

---

## 资源与 grid

| | Kernel 4 | Kernel 5 |
| --- | --- | --- |
| 每 block 输出 | `128×128` | `128×256`（**2×**） |
| Grid | `(M/128)×(N/128)` | `(M/128)×(N/256)` → **N 方向 block 约一半** |
| 线程 / block | 256 | **384** |
| 动态 SMEM | 160 KB | **≈144 KB** |
| 寄存器 / block（setmaxnreg 后） | （未倾斜） | **64512**（贴 65536） |

### TMA / tensor map（相对 Kernel 4）

- B 的 `boxDim` / `allocate_and_create_tensor_map<BN, BK>`：`BN=256`（A 仍是 `<BM, BK>` = `128×64`）。  
- 目标仍是 `&sB[qidx*BK*BN]`（与 `&sA[qidx*BK*BM]`）；GMEM 坐标仍是 `block_k_iter*BK`、`num_block_n*BN` / `num_block_m*BM`。  
- `make_smem_desc` 仍用 LBO=16、SBO=1024——与 Kernel 2–4 相同，靠 descriptor **基址偏移** 选条带，不改 stride 常数。

---

## 双 Consumer：怎么切 M

```cpp
// Consumer 入口
--wg_idx;   // 原 wg_idx=1,2 → 本地 0,1，当作 consumer 编号
float d[B_WG_M/WGMMA_M][WGMMA_N/16][8];  // [1][16][8]：每线程扛 64×256 的一份 fragment

// 计算
wgmma_sA = sA + qidx*BK*BM + BK*(m_it + wg_idx*B_WG_M/WGMMA_M)*WGMMA_M;
// store
yo = m_it*WGMMA_M + wg_idx*B_WG_M;
for (int w = 0; w < WGMMA_N/16; ++w) { ... }  // w = 0..15（Kernel 4 为 0..7）
```

| Consumer（本地 `wg_idx`） | 负责的 C 行带（tile 内） |
| --- | --- |
| 0 | 行 `0 … 63`（`yo` 基址 0） |
| 1 | 行 `64 … 127`（`yo` 基址 64） |

两者共享同一槽的 `sA`/`sB`（整块 `128×64` A 与 `64×256` B），只是从 A 的不同 M 条带出发做 `m64n256k16`。

| 每 K 槽 wgmma | Kernel 4（1 Consumer） | Kernel 5（每 / 合计） |
| --- | --- | --- |
| M 条带 | `BM/WGMMA_M = 2` | `B_WG_M/WGMMA_M = 1`（每 Consumer） |
| K 切片 | `BK/WGMMA_K = 4` | 同 **4** |
| 指令形态 | 8× `m64n128k16` | 每 Consumer **4× `m64n256k16`**；两组合计 **8× `wgmma256`** |
| Store `w` 圈数 | `WGMMA_N/16 = 8` | **`16`**（`d[…][16][8]` 第二维） |

相对 Kernel 4：那里 `B_WG_M` 算了但没用、且只有 1 个 Consumer；这里 **真正按 `B_WG_M` / `wg_idx` 切开**，多 Consumer 闭环。  
两个 Consumer 各持一份 `d[B_WG_M/…]`，合起来覆盖整块 `BM×BN`；Kernel 3 曾有 `sizeof(d)*NUM_THREADS` 的 `static_assert`，Kernel 5 **未**做编译期断言。

---

## Barrier bootstrap（257）

`init(&empty[i], num_consumers*128+1)` → **257**。相对 Kernel 4 的 **129（128+1）**：

1. **启动时：** 每个 Consumer 线程对 **每个** `empty[i]` 各 `arrive` 一次 → 每槽 **256** 次（2×128）。  
2. **Producer 第一次** `empty.wait(empty.arrive())` 再 **+1** → 凑满 **257**，才能进槽写。  
3. **稳态还槽：** 256 个 Consumer 各 `empty[qidx].arrive()`；Producer 下一轮再 `arrive` +1。  
4. `full` 侧：仍是 Producer `arrive_tx` 一次（A+B 字节和）；两个 Consumer 各自 `wait(full)`（expected 同样是 257，但 Consumer 侧用 `arrive`+`wait` 的参与方式与 Kernel 4 相同，只是人数翻倍）。

细节与时序图见 Kernel 4 笔记；此处只强调 **expected 从 129 → 257**。

---

## 寄存器重分配（`setmaxnreg`）

```cpp
template <uint32_t RegCount>
__device__ void warpgroup_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(RegCount));
}
template <uint32_t RegCount>
__device__ void warpgroup_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(RegCount));
}
```

源码结构（**不是只有 `tid==0`**）：

```cpp
if (wg_idx == 0) {
    warpgroup_reg_dealloc<num_regs>();   // Producer 整组 128 线程都执行 dec
    if (tid == 0) { /* 仅 TMA */ }
} else {
    warpgroup_reg_alloc<num_regs>();     // 每个 Consumer 整组 128 线程都执行 inc
    --wg_idx;
    ...
}
```

| 角色 | 本仓库常数 | 谁执行 | 次数 |
| --- | --- | --- | --- |
| Producer | **24**（`dec`） | **整组 128 线程** | 该组一次 |
| Consumer 组 1 | **240**（`inc`） | **整组 128 线程** | 该组一次 |
| Consumer 组 2 | **240**（`inc`） | **整组 128 线程** | 该组一次 |

两个 Consumer 是 **两组各 128 线程各执行一次 `inc`**，不是「256 线程共一条」。  
`tid==0` 只约束 **TMA 发射**，与 `setmaxnreg` 无关。

`num_regs` 三分支（模板预留；**仅 `num_consumers==2` 与当前 `runKernel5` 一致**）：

| `num_consumers` | Producer | Consumer | 当前 launch |
| --- | --- | --- | --- |
| 1 | 24 | 256 | 否 |
| **2** | **24** | **240** | **是** |
| ≥3 | 32 | 160 | 否 |

要点（对照 `ptx-simple/ptx-isa-misc.md` → `setmaxnreg`）：

- `imm-reg-count` 范围 **24..256**，且为 **8 的倍数**；`.dec` 吐出、`.inc` 借入（可能阻塞直到池里有货）。  
- **同一 warp-group 内所有 warp 必须执行同一条**；连续两次调用之间需同步；`.inc` 新拿到的寄存器内容未定义。  
- 进入主循环前调用（与 blog 一致）。  
- 这是 Kernel 4 里写了却没用的 `num_regs` 的落地。  
- 总量：`240×128×2 + 24×128 = 64512 < 65536`；目的是 **倾斜分配**。

---

## 源码要点（相对 Kernel 4 的增量）

流水线骨架与 Kernel 4 **相同**（`full`/`empty` 环形、K 循环内无 `__syncthreads`）。差异在线程数、`B_WG_M`、`setmaxnreg`、BN/TMA。

### Producer

1. **整组 128 线程** `warpgroup_reg_dealloc<num_regs>()`（不是只有 `tid==0`）。  
2. 其后 **127 线程空转**；仅 `tid==0`：等 `empty` → 双 TMA 进 `qidx` 槽 → `arrive_tx(full)`。  
3. K 循环结束后 **Producer 先退出**；不参与 store。

### Consumer（两组并行）

1. **各整组 128 线程** `warpgroup_reg_alloc<num_regs>()`。  
2. `--wg_idx` → consumer 编号 0/1。  
3. 预 `empty[i].arrive()`（每槽累计 256，见 §Barrier bootstrap）。  
4. K 循环：`full` → wgmma（`B_WG_M` 条带，4× `wgmma256`）→ `empty`。  
5. **各自 store** 自己的 M 条带：`yo = m_it*WGMMA_M + wg_idx*B_WG_M`，`w = 0..15`。

### 并行边界（易漏）

```text
bootstrap: init + __syncthreads
  → 之后 K 循环内再无 block sync
Producer:  for k: wait empty → TMA → arrive_tx(full)  → 结束
Consumer×2: 预 arrive empty[]
           for k: wait full → wgmma(本条带) → arrive empty
           各自 store 本条带（两组并行写不同行）
```

### 未变

`uint8_t smem[]` + cast、`#pragma nv_diag_suppress`、环形 `qidx`、Host map 缓存 / `DB` 形参未传入 kernel、`make_smem_desc` 的 LBO/SBO。

---

## 与 Blog 的差异 / 对齐

| 项 | Blog | 本仓库 |
| --- | --- | --- |
| `128×256` + 2 Consumer + `QSIZE=3` | ✅ | ✅ |
| `init(..., 2*128+1)` | ✅ | `num_consumers*128+1` |
| `setmaxnreg` 24 / 240 | ✅ | ✅（封装成 `warpgroup_reg_*`） |
| 失败案例 ~123 TFLOPs | `matmulKernel4` + `BN=256` + 1 Consumer | 未单独留坏配置；直接交付正确形态 |
| ~610 → ~631（631.9） | 分两步讲 | 源码一步到位（已含 setmaxnreg） |
| 「32768 registers」 | 笔误/口语：指 **32768 个 fp32 累加元素** | 正文按元素写 |
| 双 Consumer 后 ~168 regs/线程 | Profiling 数字 | 笔记已收录 |

---

## 数据量直觉

| | Kernel 4 | Kernel 5 |
| --- | --- | --- |
| 每 block 输出 | `128×128` | `128×256`（**2×**） |
| 每轮 B SMEM | `64×128` | `64×256`（**2×**） |
| 每槽 / 总 SMEM | 32 KB / **160 KB** | 48 KB / **≈144 KB** |
| Consumer 数 | 1 | **2** |
| 每 Consumer 累加器覆盖 | 整块 `128×128` | **`64×256`** |
| 每 K 槽 wgmma | 8× n128 | **8× n256**（两组合计） |
| Store `w` 圈 | 8 | **16** |
| 队列深度 | 5 | **3** |
| Blog TFLOPs | ~498 | ~610 → ~631 |

更大 tile 提高算术强度 / **复用同一块 A 的 Load**；双 Consumer + `setmaxnreg` 解决「每线程寄存器墙」——代价是线程、SMEM、寄存器把 occupancy 压得很低。

---

## 源码锚点

| 代码 | 作用 |
| --- | --- |
| `runKernel5`：`BN=256`，`NUM_THREADS=128*3`，`QSIZE=3` | 大 tile + 双 Consumer |
| `sizeof(SMem<…>)` ≈ 147456 | 动态 SMEM ≈144 KB |
| `warpgroup_reg_alloc` / `dealloc`（整组执行） | `setmaxnreg.inc/dec` |
| `num_consumers`，`init(..., 257)` | 双 Consumer 握手 |
| `--wg_idx`，`B_WG_M`，`d[B_WG_M/…]` | M 方向分条带 |
| `wgmma` → `wgmma256`；`k_it`×4 | 每 Consumer 每槽 4 次 |
| `w < WGMMA_N/16`（16 圈） | BN=256 的 store |
| `yo = m_it*WGMMA_M + wg_idx*B_WG_M` | 两组各自 store |
| `allocate_and_create_tensor_map<BN, BK>` | B box `64×256` |

---

## 阅读顺序建议

1. 本文 §Register spilling → 双 Consumer / `setmaxnreg` / 257 bootstrap  
2. 流水线细节回 [kernel4_hiding_load_latency.md](kernel4_hiding_load_latency.md)  
3. 下一步 → Blog Kernel 6（藏 Store）/ 本仓库 `matmul_6.cuh`——会改 **grid 调度** 等，不是在本 kernel 上小改参数
