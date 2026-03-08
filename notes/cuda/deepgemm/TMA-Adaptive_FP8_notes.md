# 学习切入点
非常好的学习切入点。你这个判断是对的：这篇论文本质上就是把 **Hopper 的 TMA 约束** 和 **MoE GroupedGEMM 的变长特性**“对齐”起来。

下面我按这两个维度给你一份“学习地图”。

---

## 1) Hopper 的 TMA：你要抓住哪些硬件事实

先记住一句话：**TMA 很快，但它喜欢“规则、对齐、静态描述”的数据访问**。

### A. TMA 是什么（在这篇论文语境里）
- TMA 用于把二维/多维 tile 在 global memory 和 shared memory 之间高效异步搬运。
- 对 FP8 GroupedGEMM 这种“搬运很多 tile”的场景非常关键。

### B. 这篇论文依赖的三个关键约束
1. **描述符（descriptor）是静态配置风格**  
   - 你在 kernel 启动前/模板实例化阶段会固定很多几何信息。  
   - 问题：MoE 中每个 group 的残块行数不同，单一 descriptor 很难覆盖所有 residual case。
2. **global memory 对齐要求（文中强调 16-byte）**
3. **shared memory 对齐要求（文中强调 128-byte）**  
   - 尤其 residual 行起点不规则时，TMA load/store 很容易撞到对齐问题。

### C. 对应到论文的核心痛点
- 传统做法为了“规避不规则 residual + 对齐难题”，会把每组 $M^{g}$ padding 到固定粒度（如 128）。
- 代价是：额外内存、额外搬运、额外无效计算。

---

## 2) MoE 的 GroupedGEMM：你要抓住哪些计算特征

先记住一句话：**MoE 让每个 expert 的 token 数 $M^{g}$ 是动态的，不同组长度不同**。

### A. 计算形态（论文表 1）
对每个 group `g`：
- $A^{g}$: $M^{g}$ x K
- $B^{g}$: K x N
- $C^{g}$: $M^{g}$ x N
- 同时有 FP8 的 scale 张量（如 $S_A^g$, $S_B^g$）。

### B. 为什么它天然“难喂给 TMA”
- `K, N` 常常固定，但 $M^{g}$ 每组不同。  
- kernel 的 tile（$block_M$ / $block_N$ / $block_K$）是固定的。  
- 所以最后一块经常出现 residual 行（$M^{g}$ mod $block_M$ != 0）。

### C. 传统 baseline（论文对比对象）
- 先把每组 pad 到对齐边界，再跑 grouped gemm。  
- 简单但浪费，论文就是要把这一步“去掉或大幅缩小影响”。

---

## 3) 论文方法如何把两者“拼起来”

你可以把论文方案理解成两个模块：

### 模块1：Descriptor Pool + Runtime Selection
- 预置一组 descriptor（行数是 1/2/4/... 的幂次规模）。
- residual 来了就动态挑一个最合适的 descriptor。
- 这解决了“单一静态 descriptor 无法覆盖变长 residual”的问题。

### 模块2：Two-Phase Load/Store（两阶段）
- residual 块不再靠 padding 扩张，而是两次 TMA 操作覆盖有效区（允许可控重叠）。
- 目标：不越界、不错写、尽量少搬运无效数据。

### 模块3：Alignment-aware 策略
- 用 over-fetch 等方式保证 global 对齐。
- 限制某些 tile 维度（例如文中提到 $block_N$ 取 64 倍数）保证 shared 对齐。

---

## 4) 你可以用这个顺序读论文（效率高）

1. **先读 2.1**：确认符号和 MoE grouped 的张量形状。  
2. **再读 2.2**：把“descriptor pool + two-phase”看懂（这是主创新）。  
3. **再读 2.3 + Appendix A/B**：把“为什么必须这么做（对齐/边界）”补齐。  
4. **最后看实验**：重点看和 `N`、group 数、`M` 的关系，不只看最高加速比。

---

## 5) 你在本地代码里可重点对照的点（已拉的 `tma_adaptive_main`）

- 多个 `tma_d_desc_*rows`（descriptor pool 证据）
- residual 分支里的两次 TMA store（two-phase 证据）
- 与 padding baseline 的对比测试脚本（实验思路证据）

---

如果你愿意，我下一步可以给你做一份“论文段落 ↔ 代码函数”的一一映射表（比如第 2.2 节对应哪个 `.cuh` 片段），你读起来会更快。  

参考链接：  
- Hopper 架构综述（论文引用）：[NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)  
- CUDA Programming Guide（TMA 对齐相关章节，论文引用）：[CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#table-alignment-multi-dim-tma)  
- 论文对应代码仓库：[sukoncon/TMA-Adaptive-FP8-Grouped-GEMM](https://github.com/sukoncon/TMA-Adaptive-FP8-Grouped-GEMM)

# residual 含义
在这篇论文里，**residual(残块/余量)** 指的是：  
某个 group 的行数 $M^g$ 不能被 kernel 的 tile 行高 $block_M$ 整除后，最后剩下的那一小段行。

可写成：

$$
\text{res}^g = M^g \bmod block_M
$$

---

直观上：

- 前面完整的块：每块有 $block_M$ 行，能正常按整块处理；
- 最后一块如果不满 $block_M$，这“不满的行数”就是 residual。

例如：

$$
M^g = 253,\quad block_M = 128
$$

则：

$$
\text{res}^g = 253 \bmod 128 = 125
$$

意思是：
- 前面有 1 个完整块（128 行）；
- 末尾还剩 125 行，这 125 行就是 residual。

---

MA/GEMM kernel 的数据搬运和计算通常按固定 tile 做。  
当出现 residual 时，就会遇到：
- 边界处理（不能越界）
- 对齐处理（global/shared 对齐要求）
- 是否需要 padding 的问题

这篇论文的核心就是：**尽量不靠显式 padding，而是专门处理 residual 块**。

# 2.2 节

2.2 节的核心是在回答一个问题：  
**每个 group 的 residual 行数不一样，TMA 描述符又偏静态，怎么在不 padding 的情况下安全写回？**

---

## 1) 这两个“集合/表达式”是做什么的

### (1) Descriptor Pool（预定义集合）

论文写的是一个集合：

$$
\mathcal{D}_{pool} = \left\{
\left[2^i,\; block_N\right]
\;\middle|\;
i \in \mathbb{N},\;
0 \le i \le \lfloor \log_2(block_M)\rfloor
\right\}
$$

作用：  
- 预先准备一组可用的 TMA 描述符（行高是 $1,2,4,\dots$ 的幂次，列宽固定 $block_N$）。
- 这样运行时遇到不同 residual，不需要临时新建 descriptor，只要“选一个”。

可把它理解成“**候选工具箱**”。

---

### (2) Runtime Selection（运行时选最优）

对每个 group，残行数是：

$$
res^g = M^g \bmod block_M
$$

然后选：

$$
\mathcal{D}_{opt}^g =\left[2^{\lfloor \log_2(res^g)\rfloor}, \; block_N\right]
$$

作用：  
- 选出“不超过 residual 的最大 2 的幂行高”描述符。
- 这是 two-phase 的基础：先覆盖一段，再从尾部覆盖一段，允许少量重叠。

可把它理解成“**从工具箱里挑当前 group 最合适那把工具**”。

---

## 2) Two-Phase 在做什么（直觉）

设：

$$
p = 2^{\lfloor \log_2(res^g)\rfloor}
$$

- 第一段写 $p$ 行，从 residual 开始位置写入；
- 第二段再写 $p$ 行，从 residual 末尾倒着贴齐写入；
- 两段可能重叠，但可保证：
  - 覆盖完整 residual 区间；
  - 不越界；
  - 不需要把整组数据先 pad 到 $block_M$。

---

## 3) 你问的符号分别有什么作用

### A. 中括号 $[a, b]$
在这篇里它不是“区间”语义，更多是“二维形状/参数对”：
- 在 descriptor 里 [$rows$, $cols$] 表示某个 TMA 描述符对应的 tile 尺寸。
- 在行号描述里 $[start, end]$ 才是区间（包含端点）。

---

### B. 向下取整 $\lfloor x \rfloor$
表示“不大于 $x$ 的最大整数”。

在这里：$ \lfloor \log_2(res^g)\rfloor $

用于找到最大幂次，使得：$ 2^{\lfloor \log_2(res^g)\rfloor} \le res^g $

即“选一个不超过 residual 的最大 2 的幂”。

---

### C. 向上取整 $\lceil x \rceil$
表示“不小于 $x$ 的最小整数”。

这节附近常用于对齐/分块个数，比如：

$$
\left\lceil \frac{K}{128} \right\rceil
$$

含义是“按 128 为粒度，需要多少块”，常见于 scale 张量大小或对齐计算。

---

## 4) 一句话总结 2.2
它在工程上就是：

- **先离线准备一组幂次行高 descriptor（pool）**，
- **再按每个 group 的 residual 动态选 descriptor（opt）**，
- **通过两次 TMA 写回覆盖 residual**，从而减少或避免 padding 开销。

## 例子
当然可以。下面用几个具体数值例子，把 2.2 节的三步（descriptor pool、runtime selection、two-phase）串起来。

---

先固定一个常见配置：$block_M=128$，$block_N=128$。  
那么 descriptor pool 是：

$$
\mathcal{D}_{pool}=\{[1,128],[2,128],[4,128],[8,128],[16,128],[32,128],[64,128],[128,128]\}
$$

其中第一维是“行高”，第二维是列宽（固定为 $block_N$）。

### 例子1：$M^g=253$（论文风格例子）

- residual：$res^g=M^g \bmod block_M=253 \bmod 128=125$
- 选描述符：
  $p=2^{\lfloor \log_2(125)\rfloor}=64$，所以 $\mathcal{D}_{opt}^g=[64,128]$

设该组 residual 的全局起始行为 $S=M^g-res^g=128$，结束行为 $E=M^g-1=252$。

Two-phase：

1) 第一段写入区间 $[S,\;S+p-1]=[128,\;191]$  
2) 第二段写入区间 $[E-p+1,\;E]=[189,\;252]$

两段重叠区间是 $[189,191]$（3行）。  
并集正好是 $[128,252]$，覆盖全部 125 行 residual。

---

### 例子2：$M^g=300$

- $res^g=300 \bmod 128=44$
- $p=2^{\lfloor \log_2(44)\rfloor}=32$，$\mathcal{D}_{opt}^g=[32,128]$
- residual 全局区间：$[256,299]$

Two-phase：

1) 第一段：$[256,287]$  
2) 第二段：$[268,299]$

重叠 $[268,287]$（20行），并集是 $[256,299]$，完整覆盖 44 行 residual。

---

### 例子3：$M^g=193$（residual 很小）

- $res^g=193 \bmod 128=65$
- $p=2^{\lfloor \log_2(65)\rfloor}=64$
- residual 区间：$[128,192]$

Two-phase：

1) 第一段：$[128,191]$  
2) 第二段：$[129,192]$

重叠非常大（$[129,191]$），但仍然合法；并集是 $[128,192]$，完整覆盖 65 行。

---

### 例子4：边界情况（residual 正好是2的幂）

取 $M^g=192$：

- $res^g=64$
- $p=64$

residual 区间：$[128,191]$

Two-phase 两次都是同一个区间 $[128,191]$。  
这时第二次基本是“重复覆盖”，但逻辑统一、实现简单，仍满足安全性。

---

## 一个通用观察（你可以记住）

设 $res=res^g,\; p=2^{\lfloor \log_2(res)\rfloor}$，则一定有 $p \le res < 2p$。  
所以 two-phase 里“两段各写 $p$ 行”一定可以覆盖全部 residual，只是会有重叠。  重叠行数可写为 $2p-res$。

---

如果你愿意，我可以再给你画一个“行号时间线图”（纯文本版），把这几个例子的第一段/第二段/重叠区域可视化。

## 行高、列宽的含义
在这个语境里，“行高/列宽”是指 **一次 TMA 搬运（或一次 tile）覆盖的二维块大小**。

- **行高**：这个块沿着“行方向”有多少行（例如 64 行、128 行）
- **列宽**：这个块沿着“列方向”有多少列（例如 128 列）

如果用一个 tile 记作 `[h, w]`，那：
- $h$ 就是行高
- $w$ 就是列宽

---

结合你在看那篇论文（GroupedGEMM）：

- 论文里的 descriptor 形如 $[2^i,\;block_N]$
- 这里 $2^i$ 就是“行高”
- $block_N$ 就是“列宽”

也就是说，它在 runtime 会挑一个“高 = 1/2/4/.../64/128，宽 = block_N”的搬运块来处理 residual。

---

直观类比：
- 把矩阵看成表格，
- 你每次搬一块“长方形贴片”，
- 贴片的“高”=行高，“宽”=列宽。

# M 和 N 对 descirptor 的影响
你这个问题非常关键。核心是：**这两个维度在 descriptor 里扮演的角色不一样**。

## 先说结论
- $block_M$ 决定“需要多少种行高”（因为 residual 发生在 $M$ 方向）。
- $block_N$ 决定“每次写回的列宽”（在该 kernel 配置下是固定常量）。

所以论文里的 $\mathcal{D}_{opt}^g=[2^{\lfloor \log_2(res^g)\rfloor},\,block_N]$ 里，真正“按 group 动态变化”的只有第一项（行高），第二项（列宽）其实是固定的。

---

## 为什么 Pool 由 $block_M$ 决定
residual 定义是 $res^g=M^g \bmod block_M$，它只和 $M$ 方向有关。  
你要覆盖 residual，就要准备不同“行高”的 descriptor（1,2,4,...）。

因此 pool 的上界来自 $block_M$：

$$
2^i \le block_M
$$

也就是最多准备到不超过 $block_M$ 的幂次行高。

---

## 为什么公式里又有 $block_N$
因为 descriptor 描述的是一个二维 tile：$[\text{rows},\text{cols}]$。  
在这篇方法里，列方向沿用 kernel 的输出 tile 宽度，所以固定写成 $block_N$。

换句话说：
- 第一维（rows）为适配 residual 需要动态选；
- 第二维（cols）为了匹配 GEMM 的 N 向分块与 TMA 对齐，固定为 $block_N$。

---

## $M$ 和 $N$ 分别起什么作用
- $M$：决定是否有尾块、尾块多大（即 $res^g$），直接驱动“选哪个行高 descriptor”。
- $N$：决定列向 tile 组织和对齐约束（论文里还提到常取 $block_N$ 为 64 的倍数），但不决定 residual 大小。

---

你可以把它理解成：  
**同一把“宽度固定”的刷子（$block_N$），根据每个 group 剩余高度（$res^g$）选不同“刷子高度”（$2^i$）。**

# 2.2 节 tow-phase load-store
可以，下面把 two-phase load-store 拆开讲，并配一张“行号图”。

## 1) 先定义符号

对某个 group $g$：

- 残块行数：$res^g = M^g \bmod block_M$
- 选择的幂次行高：$p = 2^{\lfloor \log_2(res^g)\rfloor}$

残块在全局输出 $C^g$ 的行区间是：

$$
S = M^g - res^g,\quad E = M^g - 1
$$

也就是全局行区间 $[S, E]$。

---

## 2) Two-phase 的两次操作到底做什么

论文里的写法可理解为：

- **Phase-A**：写前半段
  - shared 行：$[0,\, p-1]$
  - global 行：$[S,\, S+p-1]$

- **Phase-B**：写后半段（尾部对齐）
  - shared 行：$[res^g-p,\, res^g-1]$
  - global 行：$[E-p+1,\, E]$

> 直觉：第一次从残块头部写一段，第二次从残块尾部再写一段，中间允许重叠。

---

## 3) 为什么一定能覆盖完整 residual

因为 $p = 2^{\lfloor \log_2(res^g)\rfloor}$，所以总有：

$$
p \le res^g < 2p
$$

- 两段各写 $p$ 行，共 $2p$ 行“尝试覆盖”
- 其中重叠行数是 $2p - res^g$
- 并集长度正好是 $res^g$

所以恰好覆盖整个 $[S,E]$，且不需要把 $res^g$ pad 到 $block_M$。

---

## 4) 具体例子（最典型）

设：

$$
block_M=128,\quad M^g=253,\quad res^g=125,\quad p=64
$$

则：

- $S=128,\ E=252$
- Phase-A global：$[128,191]$
- Phase-B global：$[189,252]$

重叠区：$[189,191]$（3行）。注意：`191 - 128 + 1 == 64`

### 行号图（global 视角）

```text
Residual global range: [128 ................................................. 252]

Phase-A writes:       [128 --------------------------- 191]
Phase-B writes:                                 [189 ------------------------ 252]
Overlap:                                        [189 --- 191]
Union:                 [128 ----------------------------------------------- 252]
```

### 行号图（shared -> global 映射）

```text
Phase-A: shared [  0 ..  63]  -> global [128 .. 191]
Phase-B: shared [ 61 .. 124]  -> global [189 .. 252]
```

你会看到 overlap 对应的是“同一批有效 residual 数据”的重复写入（论文称 safe overlapping write），所以是安全的。

---

## 5) 为什么这招有价值

传统做法：先把每组补齐到 $block_M$ 再算。  
two-phase 做法：直接处理真实 residual，不必显式 padding 整组张量，减少额外内存与搬运。

---

如果你愿意，我可以下一步把这个 two-phase 过程和你本地 `tma_adaptive_main` 分支里对应的 kernel 代码逐行对上（哪几行是 Phase-A，哪几行是 Phase-B）。

# 2.3 节
2.3 节做的事可以概括为一句话：  
**在不做显式 padding 的前提下，把 two-phase 方案里可能出现的 TMA 对齐问题“补齐到硬件可接受”。**

---

## 本节到底做了什么

它做了两件对齐修复：

1. **针对输出 $C^g$ 的 residual 第二次 TMA 操作**  
   - 第二次起始行是 $res^g - 2^{\lfloor \log_2(res^g)\rfloor}$，这个行号不规则。  
   - 为了保证 shared 侧 128B 对齐，论文约束 $block_N$ 为 64 的倍数（BF16 下每行字节数与此相关）。

2. **针对 $S_A^g$ 的 TMA 读取**  
   - $S_A^g$ 每行字节跨度是 $4\lceil K/128\rceil$（FP32 scale）。  
   - 这个跨度不一定让每个 group 的起始地址天然满足 16B 对齐。  
   - 论文用 boundary-aligned prefetch（向前多取一些行，再配合后续行）让 TMA 起始地址对齐；最后只使用中间有效的 $block_M$ 行参与计算。

---

## “misalignment issues”具体指什么

这里的 misalignment 指的是：**TMA copy 的起始地址或行步长没有落在硬件要求的对齐边界上**，常见表现是：

- 不能合法发起某些 TMA 传输（描述符/访问形状不满足约束）；
- 或者需要退化处理，影响性能；
- 更严重时可能触发错误访问风险（尤其边界 residual 场景）。

在这节里，论文重点说了两类：

### A) $C^g$ 的 second-phase 行起点错位
second-phase 从一个“非整块边界行”开始，若每行字节数与 128B 关系不好，就会导致 shared memory 侧地址不对齐。  
所以他们用 $block_N$ 倍数约束来保证“无论 residual 怎么变，起点都可对齐”。

### B) $S_A^g$ 的 group 起始地址错位
因为 $S_A^g$ 行跨度是 $4\lceil K/128\rceil$ 字节，这个值不一定是 16 的倍数，累加到某个 group 后可能落在“非16B边界”。  
他们通过 over-fetch/预取窗口移动，让真正发起 TMA 的地址满足 16B 对齐，再在计算阶段只取中间有效区。


## 例子
一个“可算清楚”的 2.3 节例子，分成两部分：  
1) 为什么 second-phase 会有 shared 侧对齐风险；  
2) 为什么 $S_A^g$ 会有 global 侧 16B 对齐风险，以及 over-fetch 怎么修。

---

### 例子设定

取一组常见参数：

- $block_M = 128$
- $block_N = 96$（故意先取一个不是 64 倍数的值，便于说明问题）
- $K = 3584$
- 数据类型：输出 $C$ 为 BF16（每元素 2 字节），$S_A$ 为 FP32（每元素 4 字节）

---

### A) second-phase 对 $C^g$ 的 misalignment（shared 侧）

在 two-phase 里，second-phase 的起始行是：

$$
r_{start} = res^g - 2^{\lfloor \log_2(res^g)\rfloor}
$$

假设某组 $res^g = 125$，则：

$$
2^{\lfloor \log_2(125)\rfloor}=64,\quad r_{start}=125-64=61
$$

### 每行字节数
对 $C$ 来说，一行字节是：

$$
bytes\_per\_row = 2 \cdot block_N
$$

若 $block_N=96$：

$$
bytes\_per\_row = 192
$$

second-phase 的共享内存起始偏移（相对块首）近似是：

$$
offset = r_{start}\cdot bytes\_per\_row = 61\cdot 192 = 11712
$$

看 128B 对齐：

$$
11712 \bmod 128 = 64 \ne 0
$$

=> **不满足 128B 对齐**，这就是 misalignment risk。

---

### 为什么论文要求 $block_N$ 是 64 的倍数
若 $block_N = 64t$，则：

$$
bytes\_per\_row = 2\cdot block_N = 128t
$$

无论从哪一行开始：

$$
r\cdot bytes\_per\_row = r\cdot 128t
$$

都天然是 128 的倍数，second-phase 起点就不会因为行号变化而破坏 128B 对齐。

---

### B) $S_A^g$ 的 16B misalignment（global 侧）

论文写 $S_A^g$ 每行跨度是：

$$
stride_{SA} = 4\left\lceil \frac{K}{128}\right\rceil \text{ bytes}
$$

代入 $K=3584$：

$$
\left\lceil\frac{3584}{128}\right\rceil = 28,\quad stride_{SA}=4\cdot 28=112\text{ bytes}
$$

112 不是 16 的整数倍吗？  
其实：

$$
112 \bmod 16 = 0
$$

这个例子里是对齐的。为了展示 misalignment，再换一个 $K$：

取 $K=3456$：

$$
\left\lceil\frac{3456}{128}\right\rceil = 27,\quad stride_{SA}=4\cdot27=108
$$

则：

$$
108 \bmod 16 = 12
$$

如果某个 group 基址是 $Addr_{SA}^g$，直接从该基址起读，可能不是 16B 边界。

---

### over-fetch 的直觉
论文做法是往前挪若干行 $row_{prev}^g$，找一个满足：

$$
\left(Addr_{SA}^g - row_{prev}^g \cdot stride_{SA}\right)\bmod 16 = 0
$$

的起点，从这个“对齐起点”发起 TMA（多取前面的行），再配合后续行形成窗口，最后只用中间的有效 $block_M$ 行计算。  
这就把“地址对齐”问题转成“多取一点数据 + 丢弃无效边缘”。

---

## 一句话总结这个例子

- second-phase 的 residual 起点行是动态的，若 $block_N$ 选得不好，会把 $C$ 的 shared 地址推到非 128B 边界。  
- $S_A^g$ 因为行跨度是 $4\lceil K/128\rceil$，不总是 16B 对齐，所以要用 over-fetch 找对齐起点。  
- 2.3 节就是把这两类 misalignment 系统性修掉。

# 附录 A
附录 A 这一段是在做一件事：**逐个操作数检查 TMA 对齐是否满足（global 16B、shared 128B）**，并说明哪里天然满足、哪里需要专门处理。

按对象总结如下：

- **$A^g$**
  - global：每行偏移是 $K$ 字节；很多 LLM 配置里 $K \bmod 16 = 0$，所以通常天然满足 16B 对齐。
  - shared：通过分配时把起始地址设为 128B 对齐，避免受 residual 或 $block_K$ 影响。

- **$B^g$**
  - 结论与 $A^g$ 类似（论文这里省略细节）。

- **$S_A^g$（A 的 scale）**
  - global：每行偏移是 $4\lceil K/128 \rceil$ 字节，可能不是 16 的倍数，存在对齐风险。
  - 处理：用 2.3 节的 over-fetch（边界对齐预取）修正。
  - shared：同样通过预设 128B 对齐起始地址解决。

- **$S_B^g$（B 的 scale）**
  - 不需要做 TMA load（每次 WGMMA 只用很少几个 scale 值），所以不成为主要对齐瓶颈。

- **$C^g$（输出）**
  - shared：每行偏移是 $2\cdot block_N$ 字节；two-phase 的第二段起点可能导致错位。
  - 处理：约束 $block_N$ 为 64 的倍数，保证 128B 对齐。
  - global：每行偏移是 $2N$ 字节；常见模型下通常满足 16B 对齐。

一句话：**附录 A 是对论文 2.3 的“硬件对齐正确性说明”，解释为什么这些约束（如 $block_N$ 取 64 倍数、对 $S_A$ 做 over-fetch）是必要且足够的。**

# $S_B^g$（B 的 scale）为什么不需要TMA load?

$S_A^g$ 走 TMA、$S_B^g$ 不走 TMA，本质就是由 **GroupedGEMM 的计算形态**决定的：

- GroupedGEMM 里每个 group 的 $M^g$ 不同，变化主要发生在 **M 维**。
- $S_A^g$ 是按 M 方向“每行/每token”关联的 scale，随 $M^g$ 变化而变化，数据量大、搬运频繁、且有 residual 边界问题。
- $S_B^g$ 更多是按 K/N block 组织，和 M 的变长耦合弱得多；每次 MMA 实际只消费很少几个 `scale_b` 标量。

所以会出现你看到的设计：

- **与 M 变长强耦合**的 `A` / $S_A^g$ / `C^g`：重点做 TMA 对齐、descriptor 选择、two-phase residual。
- **与 M 变长弱耦合**的 $S_B^g$：不值得单独走 TMA 流，直接标量读取更经济。

一句话：**GroupedGEMM 的“变长在 M 维”这个特点，正是 2.2/2.3 以及 $S_A^g$ vs $S_B^g$ 不同处理策略的根因。**

**两者访问规模和访问模式完全不同**，这决定了 $S_A^g$ 值得用 TMA，而 $S_B^g$ 不值得。

## 一句话先说结论
- $S_A^g$：量大、按二维 tile 规则搬运、与 $A$ 同步流式读取，**适合 TMA**。  
- $S_B^g$：量小、每次 MMA 只用很少几个标量，**直接 `__ldg` + shared 缓存更划算**。

---

## 关键差别 1：每个 stage 需要的数据量

按论文符号（你文档表 1）：

- $S_A^g$ 形状约是 $M^g \times \lceil K/128 \rceil$（每个 token/行都有 scale）
- $S_B^g$ 形状约是 $\lceil K/128 \rceil \times \lceil N/128 \rceil$（按 block 的 scale）

对一个 tile 来说：

- $S_A^g$ 需要覆盖一整块 `block_M` 行的 scale（代码里对应 `SMEM_SCALES_A_SIZE_PER_STAGE`，并且用 `tma_copy(... tensor_map_scales_a ...)` 搬运）
- $S_B^g$ 每个迭代通常只取 1~2 个 `scale_b`（代码里 `scale_b_0` / `scale_b_1`）

所以 $S_A^g$ 是“块状数据搬运”，$S_B^g$ 是“少量标量读取”。

---

## 关键差别 2：访问模式与线程协作方式

在 `tma_adaptive_main` 的 kernel 里：

- $S_A^g$ 和 `A/B` 一样走 TMA pipeline（TMA warp 发起，barrier 同步，阶段化双缓冲）
- $S_B^g$ 由 math warp 直接从全局读到 shared：
  - `local_scales_b = scales_b + ...`
  - `st_shared(..., __ldg(local_scales_b + i))`
  - 后续计算再 `ld_shared(...)`

也就是：
- $S_A^g$：和主数据流（A/B）一致，适合放进 TMA 主流水线；
- $S_B^g$：可在计算线程侧“顺手”加载，且能与别的操作重叠，没必要额外上 TMA 描述符链路。

---

## 关键差别 3：对齐压力来源不同

你前面看的附录 A 也对应这点：

- $S_A^g$ 行跨度是 $4\lceil K/128 \rceil$ 字节，容易触发 16B 对齐问题，所以论文专门设计了 over-fetch 对齐。
- $S_B^g$ 不走 TMA load，因此不需要为它单独满足那套 TMA 对齐/descriptor 机制。

# 附录 B
附录 B 本质是在做一件事：**用一个具体数值例子证明 2.2 的 two-phase 方案“能覆盖完整 residual、且不越界”**。

它讲的核心流程是：

- 给定一个 group，输出是 $[M^g, N]$，例如文中 residual 示例可理解为
  - $block_M = 128$
  - $res^g = 125$
- 先按 2.2 的规则选 descriptor：
  - $\mathcal{D}_{opt}^g = [64, 128]$
- 然后做两次 TMA load-store：
  1) 第一段覆盖 residual 前半：global 行 $128\sim191$
  2) 第二段覆盖 residual 后半：global 行 $189\sim252$
- 两段有 3 行重叠（$189\sim191$），但并集正好覆盖全部 125 行 residual。

附录 B 要证明的不是“更快”本身，而是“这个写法在边界上是正确且安全的”：

- 覆盖完整有效行（不漏）
- 不写到无效/越界区域
- 即使有重叠也不会破坏结果
- 同时保留静态 descriptor 框架（只需从 pool 中选择，而不是动态新建任意 descriptor）

一句话：**附录 B 是 2.2 的 correctness 示例与直观可视化。**

# 附录C
附录 C 主要做两件事：

## 附录 C 讲了什么

- **C.1：实验里怎么生成各组的 $M^g$**
  - 给定总 $M$ 和组数 $G$，先随机生成一组长度，再按比例缩放，最后把误差补到最后一组。
  - 目的：保证 $\sum_g M^g = M$，同时让每组大小有随机性，模拟 MoE 路由后的不均匀分配。

- **C.2：相关系数矩阵**
  - Table 2：`acceleration(%)` 与 `M/N/K/groups` 的相关性
  - Table 3：`memory saving(%)` 与 `M/N/K/groups` 的相关性

---

## 从 Table 2（加速）看出的结论

看最后一列 `acceleration (%)`：

- 与 **N 强负相关**（-0.8991）：N 越大，加速越小（影响最大）。
- 与 **M 弱正相关**（0.0959）：M 变大时，加速略增，但不强。
- 与 **groups 弱正相关**（0.1036）：组数增大时，加速略增。
- 与 **K 近乎无关**（-0.0274）：K 的影响很弱。

可总结：**加速主要被 N 主导，N 越大收益越容易被摊薄。**

---

## 从 Table 3（内存节省）看出的结论

看最后一列 `memory saving (%)`：

- 与 **groups 强正相关**（0.6356）：组数越多，节省越明显。
- 与 **M 中等负相关**（-0.5460）：总 M 越小，节省越明显；M 越大，节省比例下降。
- 与 **N/K 几乎无关**（0.0051 / 0.0036）。

可总结：**内存节省主要由“分组数量”和“序列总长度”决定，本质和 padding 几何开销一致。**

---

一句话归纳附录 C 的信息价值：  
**作者通过随机化 $M^g$ 构造更贴近 MoE 的测试分布，然后用相关系数证明：性能收益与内存收益受不同维度主导（加速受 N 主导，内存节省受 groups 与 M 主导）。**

## M 列（table 第一列释义）

你说的 table 2 第一列（列名是 `M`）这 5 个数，含义是：**每一行变量和 `M` 的相关系数**。

按行对应起来就是：

1. `1.00`：`corr(M, M)`  
   - 变量和自己相关，恒等于 1。

2. `$4.44 \times 10^{-16}$`：`corr(N, M)`  
   - 近似 0，表示 N 和 M 在他们实验采样里基本线性无关。

3. `$7.75 \times 10^{-17}$`：`corr(K, M)`  
   - 也近似 0，K 和 M 基本无关。

4. `$-3.43 \times 10^{-18}$`：`corr(groups, M)`  
   - 也近似 0，groups 和 M 基本无关。

5. `0.0959`：`corr(acceleration, M)`  
   - acceleration 和 M 的相关系数，弱正相关（非常弱）。

---

你可以把第一列理解成：

- “拿 `M` 当参照，分别看其他变量与 `M` 的线性相关程度”。

同理：
- 最后一列其实就是“acceleration 与各变量的相关性”；
- 对称位置数值相同（因为相关矩阵是对称的），比如 `corr(M,N)=corr(N,M)`。

如果你愿意，我可以把 table 2 和 table 3 都改写成“逐行人话版”（每个变量影响强弱排序），你就不用盯矩阵看了。