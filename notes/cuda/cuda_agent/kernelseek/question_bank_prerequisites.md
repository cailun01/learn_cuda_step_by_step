# 问题库的前置条件

[附录 A 的 101 条问题](README.md) 记录的是专家提问的结果，专家背后的判断过程并没有写出来。这份文档给每一组加上两个字段：**前置概念**（你得先知道哪些词）和**前置能力**（你得先做过哪些动作）。两组都齐了再读那一组，否则读到的是名词，无法变成自己的判断。

按周安排的练习见 [四周路线图](../../Modern_GPU_Programming_For_MLSys/learning_path.md)。

## 总表

| 组 | 问题编号 | 前置能力（能做什么） | 大致时间 |
|---|---|---|---|
| A 范围与分诊 | 1–6 | 给每个 shape 单独计时并列成表 | 第 1 周末 |
| B 上界与 regime | 7–13 | 会算算术强度与两条上限 | 第 1 周末 |
| C harness 与测量 | 14–18 | 有固定的计时流程（warm-up、重复、取中位数） | 第 1 周末 |
| D host、launch、路由 | 19–26 | 能区分端到端时间与 kernel-only 时间 | 第 2 周 |
| E 存储层次与搬运 | 27–36 | 会读 Memory Chart，会算理论字节数 | 第 2–3 周 |
| F 计算发射与指令 | 37–46 | 见过 SASS/PTX 的大致形状 | 第 3 周 |
| G 占用率与寄存器 | 47–55 | 会读 Occupancy 与 Block Limit | 第 3 周 |
| H 异步与流水 | 56–66 | 能画出一轮迭代的依赖链 | 第 3–4 周 |
| I 调度与负载均衡 | 67–74 | 会算 waves，改过 tile 顺序 | 第 4 周起 |
| J 低精度数值 | 75–78 | 对过高精度参考测误差 | 第 4 周起 |
| K 有参考实现时 | 79–83 | 跑过两个实现并逐项对比 | 有对照实现时 |
| L Ampere 清单 | 84–87 | 知道 Ampere 的 MMA 与异步搬运是什么 | 接触 Ampere 时 |
| M Hopper 清单 | 88–93 | 知道 warpgroup、TMA、cluster | 接触 Hopper 时 |
| N Blackwell 清单 | 94–101 | 知道 tcgen05、TMEM、2-SM MMA | 接触 Blackwell 时 |
| O 算子 plug-in | — | 能描述自己算子的五个槽 | 要换算子时 |
| A.2 自问清单 | 8 条 | 以上大部分 | 第 4 周后 |
| A.3 类别表 | 8 类 | 不需要前置，当参考读 | 随时 |

## A. 范围与分诊（1–6）

- **前置概念**：场景、逐场景计时、regime、extent、kernel body 与 host launcher 的区别。
- **前置能力**：能给每个 shape 单独计时并列成一张表；能说清哪些代码在 kernel 里、哪些在 host 上。
- **读不懂时**：先完成路线图第 1 周，写一个 vector add 与一个朴素 matmul，各测一次。

## B. 上界与 regime（7–13）

- **前置概念**：算术强度、roofline、拐点、字节数下限、FLOPs、规格峰值与可持续峰值的区别。
- **前置能力**：会算 `字节数 ÷ 带宽` 与 `FLOPs ÷ 峰值`；会算算术强度并对拐点。
- **读不懂时**：[怎么画一张 roofline](../../Modern_GPU_Programming_For_MLSys/how_to_draw_a_roofline.md)。

## C. harness 与测量（14–18）

- **前置概念**：噪声、warm-up、L2 flush、锁频、kernel-only 与端到端、方差。
- **前置能力**：有一套固定的计时流程，重复若干次取中位数；知道自己的数波动多大。
- **读不懂时**：路线图第 1 周的任务 1.2。

## D. host、launch、路由（19–26）

- **前置概念**：D2H 拷贝、描述符建立、launch 开销、grid 填充不足、路由开关。
- **前置能力**：能测出端到端时间与 kernel 时间的差值；知道自己代码的 host 侧每步做了什么。
- **读不懂时**：路线图第 2 周，先学会把时间归到 kernel 内或 kernel 外。

## E. 存储层次与数据搬运（27–36）

- **前置概念**：合并访存、sector、L2 命中率、shared memory 复用、bank conflict、流式写出、间接访存。
- **前置能力**：会读 Memory Chart；会算理论字节数并与实测流量对比。
- **读不懂时**：[NCU 速查](../../Modern_GPU_Programming_For_MLSys/ncu_cheatsheet.md) 的 Memory Chart 五步。

## F. 计算发射与指令构成（37–46）

- **前置概念**：指令构成、MMA 形状、发射槽、长依赖链、谓词化与边界检查。
- **前置能力**：见过 SASS 或 PTX 的大致形状（知道寄存器、访存、MMA 长什么样），不要求会写。
- **读不懂时**：先看一遍自己 kernel 的 SASS，对着 `Pipe Utilization` 找一条指令。

## G. 占用率、寄存器、共享内存（47–55）

- **前置概念**：occupancy、寄存器上限、spill、活跃区间、SMEM 与 TMEM 预算。
- **前置能力**：会读 Occupancy 的 `Block Limit`，知道哪个资源在卡上限。
- **读不懂时**：路线图第 2 周，用 `basic` 报告看一次 `Block Limit`。

## H. 异步与流水（56–66）

- **前置概念**：多级流水、mbarrier 相位、wait 的位置、真依赖与假依赖、双缓冲。
- **前置能力**：能画出一轮迭代里 load / compute / store 的依赖链，并指出谁在等谁。
- **读不懂时**：路线图第 3 周的三级跳，或 [tcgen05 for dummies](../../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)。

## I. 调度与负载均衡（67–74）

- **前置概念**：尾波、persistent kernel、tile 顺序、L2 复用、split-K 与 combine。
- **前置能力**：会算 `Waves Per SM`；改过 tile 的遍历顺序并观察过效果。
- **读不懂时**：路线图第 4 周，看 Paul Chan 的 v4、v5 两版对比。

## J. 低精度数值（75–78）

- **前置概念**：缩放粒度、e4m3 与 e8m0、误差累积、末尾归一化。
- **前置能力**：对过高精度参考测过误差；知道自己的误差容忍度是多少。
- **读不懂时**：先读 [MXFP8 那篇](../../../../markdowns/blog/MXFP8_GEMM_up_to_99_percent_of_cuBLAS_performance.md) 的 “(Optional background on MXFP8)” 一节。

## K. 若能测到另一个实现（79–83）

- **前置概念**：稳态二进制、同一批 buffer 与 flag、派发路径、profile 对比。
- **前置能力**：跑过两个实现并逐项对比；能确认自己比的是稳态而不是冷启动。
- **读不懂时**：等你有了一份可运行的对照实现再来。

## L / M / N. 三张架构清单（84–101）

- **前置概念**：
  - Ampere：tensor core MMA、`cp.async`、双缓冲；
  - Hopper：warpgroup、TMA、mbarrier、cluster；
  - Blackwell：`tcgen05.mma`、TMEM、2-SM MMA、`tcgen05.cp`。
- **前置能力**：能读懂该架构的一份 profile；知道该架构的异步原语有哪些。
- **读不懂时**：对应架构的入门材料——[tcgen05 for dummies](../../cuda_blog/tcgen05_for_dummies/1_tma_and_mbarrier_for_dummies.md)（Hopper/Blackwell）。
- **注意**：三张清单是**检查表**，不是教程。没有对应架构的经验时，读起来像在核对一份你没填过的表。

## O. 算子 plug-in（5 个槽）

- **前置概念**：regime、不规则工作、非 MMA 单元、归约切分、间接加载。
- **前置能力**：能用这五个槽描述自己正在优化的算子，每个槽各写一句。
- **读不懂时**：先回答"我的算子在哪一层吃时间"，再回来填这五个槽。

## A.2 技能包的自问清单（8 条）

- **前置概念**：A–J 组的全部。
- **前置能力**：能在每一轮迭代后回答"这一轮的差距在哪、下一轮测什么"。
- **什么时候读**：第 4 周之后，开始连续让 agent 改 kernel 时。这 8 条是"每轮都问"的，不是"读一遍"的。

## A.3 人类消息的类别表（8 类）

- **前置概念**：无。
- **前置能力**：无。当参考读，用来看"有经验的人实际会问哪几类问题"。
- **注意**：表里的计数来自论文的 162 条人类消息，不是你的使用统计。

## 怎么用这份文档

1. **先看总表的"大致时间"一列**，只读自己已经过线的那几组；
2. 每组两条（前置概念、前置能力）只要有一条不满足，就先补那条，不要硬读；
3. 读一条问题时，如果卡住，多半是缺概念而不是缺问题——把问题抄下来，去补对应的概念，补完再回来看它。
