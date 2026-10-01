# OpGuard

## 摘要与第一章概述

大规模 LLM 训练叠在快速演进的软件栈上，成百上千卡连跑数周。bug 或硬件毛刺会静默写坏计算，很晚才在 loss spike、gradient-norm 漂移、模型变差上露出来。这时要回答两件事：这趟是否真的有 bug，以及根因在哪。

难处有三。重跑太贵，诊断次数有限；loss / grad norm 是百万级算子和设备上的聚合量，局部错误被稀释；训练本身就有数值抖动，异常可能是无害噪声，也可能是严重故障的早期信号。生产里有一个例子：千卡视觉语言模型跑了 3000 多步才在 grad-norm 上报警，专家花五天开关 flag、换 kernel，毫无进展。根因是 embedding backward 里一个很小的 race，只在罕见 token 模式下扰动几行；下一轮 forward 读到坏权重，再经 TP 组和后续层扩散，等 loss 散开时多数 GPU 上的 tensor 已经坏了。

常见做法是拿嫌疑 run 和参考 run 对拍。参考可以来自旧版本、关某个特性的分支、另一套 flag / kernel，甚至另一个框架。传统调试里的 delta debugging 也是这个思路，但 LLM 训练今天仍在比复合信号：两条 loss 曲线明明不同，也指不出从哪个算子开始分散。有效的对照必须足够早、足够不含糊。复合信号来得晚、混了太多算子；底层执行轨迹又太细，比出一堆无害差异；带容差的 tensor 比对则依赖拍脑袋阈值。

本文因此把 **bitwise alignment** 当作正确性判定标准和调试原语：把两趟可比较的训练看成一串模型级计算边界，算出对应边界上 tensor 逐 bit 相同的最长前缀。第一个对不上的边界，就是两趟最早分叉处，哪怕此时聚合指标看起来还很像。这个最早 diff 就是调试支点。

乍看不可行：多线程、非结合归约、算子融合、重计算、graph capture、后端改写，两趟似乎很快就会对不上。但现代栈其实有不少确定性旋钮（seed、deterministic kernel、可复现数据管线），只是散落各处，多半用来提高可复现性，很少用来系统定位 bug。实际可对齐的范围也比预想更宽：隔几个 commit、打开 activation recomputation、甚至 DeepSpeed 对自研 runtime，只要实现同一套模型计算，都能对齐。

OPGUARD 不追求全栈绝对确定性，只识别并压掉可避免的差异，让逐 bit 比较问得清。它找的是一小批 **语义稳定边界**：对应模型语义的最低层 Python 算子（linear、layernorm、attention 等）。这些点跨框架表示同一数学变换，又在 kernel / 调度之上，所以对融合、通信重叠、CUDA Graph 也稳定。正式训练前用短预跑 (preflight) 发现这些边界；正式跑时在边界前后插轻量 fingerprint kernel，只记固定长度指纹，不 dump 整 tensor；事后用对调度不敏感的 mapper (schedule-tolerant mapping, 在 §4.5 Schedule-Tolerant Alignment)对齐两趟指纹流，报告最长逐 bit 相同前缀和第一个分叉点，并在统一时间线上当作调试 pivot 。

字节跳动已上线 8 个月，覆盖预训练 / 后训练和异构后端。生产上定位了 20 个 bug（含 11 个长期疑难），另有 21 起静默数据损坏；开源栈上新定位 4 个可复现问题和 6 个长期 bug。除排障外，也当正确性 oracle，用来验收 overlap、recompute、sharding、GPU/NPU、编译路径等底层改动。

---

## 第 2 章概述：背景与动机

训练穿过整层软硬件栈：用户代码（模型、优化器、配置）→ 分布式框架（DP / TP / PP）→ runtime（算子调度、多 CUDA stream）→ 编译与 kernel 生成（融合后的 CUDA kernel）。

**故障可来自栈上任何一层（§2.1）。** 用户代码偏一点就改了本意；并行切分或 microbatch 顺序错了，不同设备看到不一致的参数或 activation；传输和计算抢跑会写坏中间状态；collective 可能复用过期 buffer 或把 shard 送错；再往下有融合边角 bug、非确定 kernel、静默硬件损坏；外围的 dataloader、缓存也可能给出看起来合法、其实错序或错误的 batch。

这些故障很少在出事当下露出来。起初往往只坏一张卡或几个元素，随着计算和同步扩散，很晚才变成 grad-norm 漂移之类的可见异常。那时根因已经隔了很多层和算子，而且同一症状对应多种可能故障。异常信号可能是无害噪声，细微偏差也可能是严重故障的第一声；定位像跨时间大海捞针。

**现有工具各管一段，答不上端到端的两问（§2.2）。** 框架调试器 / anomaly 模式抓明显写错；GPU sanitizer 抓 kernel 和内存；MUST 一类查通信；DCGM 看设备；集群监控看服务和数据。它们对局部问题有用，但不回答：(1) 这趟是否还在算本该算的东西？(2) 这条很长的执行里，异常最早出现在哪？

工程上常用的务实办法：同一 checkpoint 和 seed，把嫌疑作业和已知正常的一趟并着跑，比 loss、grad-norm、activation。有具体基线，也嵌得进现有 rollout。对上就放心，对不上再查。但比的是百万级算子揉成的复合信号：细微差异被长时间掩住，无害数值抖动被放大。能看出两趟已经散了，说不清为什么。调试仍是开关 flag、改配置、换 kernel 的试错，每次重跑都消耗昂贵的集群算力。

缺的是一套精确对拍：故障一发生就露面，并指出分叉原因；在生产栈上稳健，只暴露模型计算语义上的真差异；而且不必大改流水线、关掉核心优化、或严重拖慢。

---

## 第 3 章概述：Bitwise Alignment 抽象

第 3 章把 bitwise alignment 收成一条可判定的定义，并说明它何时能当精确 oracle。

**定义。** 两趟训练应算同一套模型（同一数学逻辑），不必是同一份二进制：一边融合了 kernel，一边没融合，也可以比。

每趟执行不是只看最后的 loss，而是沿途记下一些可观察点，叫 **boundary**。每个边界 \(b\) 有两样东西：\(\sigma(b)\) 是它对应的模型级算子（例如一次 `linear`、`layernorm` 或 `attention`），\(T(b)\) 是这个点上的输入/输出 tensor（实际系统里用 fingerprint 代表）。于是 \(E_1 = \langle b_1^1, b_2^1, \ldots \rangle\)、\(E_2 = \langle b_1^2, b_2^2, \ldots \rangle\) 是两趟记下的边界序列。两边长度可以不同：一边融合、多了 helper，事件就会多几个或少几个。

不能按下标硬比：\(E_1\) 的第 3 个事件不一定对应 \(E_2\) 的第 3 个。对齐 \(A\) 是一串配对 \(\langle (E_1\text{ 的某个边界},\; E_2\text{ 的某个边界}),\; \ldots \rangle\)，三条规则：

1. **只配 \(\sigma\) 相同的**：两边都得是 `layernorm`，不能拿 `linear` 对 `attention`。
2. **partial（部分）**：有的边界可以不配。被融合掉、多出来的 cast，就空着。
3. **order-preserving（保序）**：相对顺序不能交叉。\(E_1\) 里 A 在 B 前面，配对后在 \(E_2\) 里也必须如此。

这就是 **order-preserving partial matching**。配对只说明「这是同一个算子」，还要问这个算子上的 tensor 是否 **逐 bit 相同**。从 \(A\) 的第一对开始检查，连续相同就继续，第一次 \(T\) 不同就停。**Bitwise alignment** 是前面那截全部对上的前缀；第一对匹配的就是最早分叉，调试从这里开始。后面即使还有碰巧对上的边界，也不算进这条前缀——要的是「从开头连续同意到哪」。

小例子。参考 run \(E_2\)：`dispatch → rmsnorm → gemm → combine`。嫌疑 run \(E_1\)（rmsnorm 和 cast 融在一起，gemm 稍晚出现）：`dispatch → rmsnorm+cast → gemm → combine`。对齐 \(A\) 可能是：

| 配对 | \(\sigma\) | tensor 是否逐 bit 相同 |
| --- | --- | --- |
| dispatch ↔ dispatch | 相同 | 相同 |
| rmsnorm ↔ rmsnorm | 相同 | 相同 |
| （cast 不配） | — | — |
| gemm ↔ gemm | 相同 | **不同** |
| combine ↔ combine | 相同 | （不再计入前缀） |

Bitwise alignment 是前两对：`dispatch`、`rmsnorm`。第一个 mismatch 是 `gemm`，也就是 pivot。`cast` 被漏配，这是调度/融合差异，不是在这里判错。

一句话：先按算子名做成保序、可漏配的配对表，再从表头往下比 tensor 的 bit，连续相同的那一截就是 bitwise alignment，第一处不同就是分叉点。

**对齐谱（§3.1）。** 正确性从弱到强排成一条谱。

- **Behavior alignment**（最弱）：accuracy / BLEU / loss 曲线统计上差不多。够做监控和回归，看不见内部；两条 run 精度一样，中间 activation / gradient 仍可能已散。
- **Numerical alignment**（中间）：`allclose` 一类，够近就算相等。阈值难选：logits 上 \(10^{-4}\) 也许无事，loss 或归一化常数上可能是严重 bug。浮点非结合律又会让归约树、融合、累加路径差出小数，即使数学上同一计算。放宽容差少误报，也会盖住系统性小漂移（丢几行 gradient、漏 update）。所以它天生含糊。
- **Bitwise alignment**（最强）：前后向对应 tensor 必须逐 bit 相同。只有相同或不同；第一个 mismatch 标出等价破裂的边界，诊断力最强。

**当精确 oracle 的三个条件（§3.2）。** mismatch 应表示计算逻辑真的不同，而不是偶然噪声。

1. **Comparable replay。** 两边实现同一套数学逻辑即可，不必同一份二进制；实现可以故意不同。给定同一数据、seed、环境，LLM 训练比传统系统更好复现：计算图大体静态，输入来自固定数据集。数据预处理若不同，先对齐输入（同一 checkpoint 或预处理后的 tensor）。race 也往往能复现，因为同一算子一步里调用几千次、一趟里百万次。复现可行但不便宜，所以系统应少重跑：OPGUARD 用一趟已捕获的故障 run 加一趟参考 run 暴露第一处分叉，故障 run 本身不必确定。
2. **Controlled nondeterminism。** 分两类。受控的是良性环境差异（RNG、数据顺序、kernel 选择、collective 拓扑、数值模式），应稳住，让逐 bit 比较问得清。压住之后仍在的残余非确定性（用户代码、第三方 kernel、硬件对调度敏感）故意留下，当作 bug 信号。
3. **Model-level boundaries。** 粒度要对：整步或整层太粗，定位不准；每个 Python 调用点太吵（很多不碰 tensor，还会被 fuse / 消去）；框架内部或临时 buffer 又太贴实现，autotune、厂商库一变就增删改名。合适的是每个合法实现都会物化并交给下一模型组件的 tensor：linear、layernorm、attention、MLP 等。这些是相邻组件之间的契约。后端可改 kernel、融合、临时缓冲；改了边界 tensor 就是改了模型计算。对上意味着此前变换等价，对不上标出第一个变换分叉的组件。跨框架稳定，又细到能缩到一小段模型代码。

---

# OpGuard 摘要词汇

出处：论文摘要。训练跑在大量 GPU 上、持续数周，**atop** 快速演进的软件栈。bug 或硬件 **glitches** 会静默污染计算，很晚才暴露。调试像跨时间在 **haystack** 里找针。开发者常对照另一趟训练的 loss、gradient norm 等，但这些聚合信号噪声大，且容易在百万级算子上被 **diluted**，几乎说不清为何发散。

本文把 bitwise alignment 当作正确性 **oracle** 和调试原语，并用 OpGUARD 在生产规模落地。OpGUARD 在异构训练栈上找出语义稳定的算子边界，再包一层轻量 **fingerprinting**。一个对调度不敏感的 mapper 算出两趟执行产生逐 bit 相同 tensor 的最长前缀。第一个不一致点成为调试 **pivot**，并带上丰富上下文。通过仔细控制 **benign** 非确定性，第一个 mismatch 就能作为错误的强证据。

---

## 单词

### atop
- 字面：在……之上（= on top of）。
- 文中：`runs ... atop rapidly evolving software stacks`，训练叠在不断更新的软件栈上跑。
- 近义：on top of, upon。

### glitches
- 字面：短暂、偶发的故障或毛刺（常用复数）。
- 文中：`hardware glitches`，硬件瞬时异常，可能静默写坏结果。
- 近义：fault, hiccup, malfunction。比 bug 更偏「偶发、难复现」。

### haystack
- 字面：干草堆。习语 `a needle in a haystack`：大海捞针。
- 文中：`finding a needle in a haystack across time`，错误信号稀、时间跨度长，难定位。
- 近义：needle in a haystack ≈ 极难找的目标。

### diluted
- 字面：被稀释。
- 文中：`aggregate signals ... easily diluted across millions of operations`，局部错误被百万级算子平均掉，loss / grad norm 看不出源头。
- 近义：watered down, washed out, averaged away。

### oracle
- 字面：神谕；CS 里指可判定对错的权威参照。
- 文中：`bitwise alignment as a correctness oracle`，两趟结果逐 bit 对齐，作为「对不对」的判定标准。
- 近义：ground truth, reference, authority。test oracle = 测试里判断输出是否正确的标准。

### fingerprint / fingerprinting
- fingerprint 是 CS / 软件工程里的常用比喻，不是 OpGuard 自造词。人的指纹短、能辨认整个人；软件里也对「很大的对象」算出一段短特征码，用来辨认或对拍，不必留下原件。
- 「提取指纹」不是从代码里抠出什么隐藏标记，而是：**对一个大对象做一次确定性压缩，得到短小精悍的摘要**。常见同类说法：checksum、digest、hash。浏览器缓存、文件去重、git blob 都是这个思路。
- 为什么需要：训练里一个 tensor 可能很大，两趟训练全程 dump 再逐元素比不现实。指纹是固定长度的小值，日志小，比较也快。
- 文中做法：在语义稳定的算子边界前后各插一个 device kernel，对 input/output tensor 的原始字节做 XOR 归约，得到常数大小、与精度无关的 fingerprint。主训练只记这些指纹，不存完整 tensor。两趟日志对齐后，指纹相同就认为对应 tensor 逐 bit 一致；第一个对不上的边界就是调试 pivot。
- 它不是密码学哈希：要的是轻、敏、够用。附录 A.4 说单 bit 翻转一定会改 fingerprint；XOR 对纯置换等结构变化有盲区，但文中认为生产里的静默损坏通常不会踩中。
- 近义：hashing, checksum, digest。强调可对齐、可比较。

### pivot
- 字面：枢轴、转折点；也作动词「转向」。
- 文中：`the first mismatching point becomes a pivot for debugging`，第一个 bit 不一致处是调试支点，从这里往回追根因。
- 近义：anchor, starting point, fulcrum。

### benign
- 字面：良性的、无害的。
- 文中：`benign nondeterminism`，无害的非确定性（如合法的归约顺序、调度差异），不是 bug。压住这类差异后，第一个 mismatch 才更像真错误。
- 近义：harmless, innocuous。反义：malicious / harmful。

### toggling
- 字面：来回拨开关（toggle 的现在分词）。
- 文中：`toggling flags`，反复开/关训练开关，试着复现或排除问题。
- 近义：flipping, switching on and off。

### ad-hoc
- 字面：临时的、就事论事的、没有统一原则的。
- 文中：`ad-hoc thresholds`，容差比对时拍脑袋定阈值，缺少原则，歧义仍在。
- 近义：improvised, arbitrary, case-by-case。反义：systematic, principled。

### underpin
- 字面：从下面撑住；作为基础支撑。
- 文中：`This observation underpins our design`，可对齐范围比预期更广，这一观察支撑了 OPGUARD 的设计和适用范围。
- 近义：support, ground, form the basis of。

### versatility
- 字面：多用途、适应性强。
- 文中：`Realizing this versatility`，指上面说的：隔几个 commit、开新特性、甚至跨训练栈都能做 bitwise alignment。
- 近义：flexibility, generality, adaptability。

### neutralize / neutralizes
- 字面：中和、抵消、让它不再起作用。
- 文中：`neutralizes avoidable sources of variation`，把能避开的差异源压掉，好做逐 bit 比较。
- 近义：cancel out, suppress, eliminate the effect of。

### well-posed
- 字面：提法良好、问题设定得当。数学里 well-posed problem：解存在、唯一、且对输入稳定。
- 文中：`for bitwise comparison to be well-posed`，先消掉可避免的差异，逐 bit 比较才是一个问得清的问题，而不是先天对不上。
- 注意：这里的 posed 属于 **well-posed**，不是后文 `still pose problems`（构成问题）那个 pose。
- 反义：ill-posed。

### preflight
- 字面：起飞前检查；正式开跑前的预检。
- 文中：`a short preflight phase`，正式训练前先短跑各栈，自动发现语义稳定的算子边界。
- 近义：warmup, dry run, reconnaissance pass。

### long-standing
- 字面：长期存在的、悬而未决的。
- 文中：`11 long-standing difficult cases`，拖了很久、一直没查清的疑难。
- 近义：long-lived, persistent, lingering。

### composite
- 字面：合成的、复合的（由多部分拼成，不是单一来源）。
- 文中：`composite signals`，loss、gradient norm 这类指标，把百万级算子的效果揉成一个数。能看出两趟已经散了，但掩住细微差异、放大无害数值抖动，说不清为什么散。
- 近义：aggregate, combined, mixed。反义：atomic, fine-grained。

### trial-and-error
- 字面：试错。没有原理指引，换一个设置试一次，不行再换。
- 文中：`tedious trial-and-error by toggling flags, adjusting settings, swapping kernels`，靠开关 flag、改配置、换 kernel 一遍遍试，都每次重跑都占用、消耗昂贵的集群算力。
- 近义：guess-and-check, hit-or-miss。反义：systematic localization。

### spectrum
- 字面：光谱。引申为从一端到另一端、按强度排列的连续谱。
- 文中：`Alignment Spectrum`，正确性对拍从弱到强排成一条谱：最弱是 behavior alignment（accuracy / BLEU / loss 曲线统计上差不多），中间是 numerical alignment（`allclose` 容差内算相等），最强是 bitwise alignment（逐 bit 相同）。
- 近义：continuum, range, scale。不是「几种互不相关的类别」，而是同一根轴上强弱不同。

### suffice
- 字面：足够、够用。`X suffices for Y` = X 对 Y 这件事够了。
- 文中：`This level suffices for high-level monitoring and regression testing`，行为对齐够做高层监控和回归，但看不见内部对不对。
- 近义：be enough, be adequate。名词 sufficiency。

### drift
- 字面：漂移、慢慢偏走。
- 文中：`small-but-systematic drifts`，数值一点点、但有规律地偏掉，例如丢几行 gradient、漏一次 update、坏掉一部分参数。和偶发抖动不同：jitter 是无害噪声，drift 是持续往同一方向偏。
- 近义：deviation, shift。相关：gradient-norm drift（第一章里 grad-norm 慢慢跑偏）。

---

## 句法

### OpGUARD makes the first mismatch strong evidence of error

结构：**make + 宾语 + 宾语补足语**，即 `make A B` = 使 A 成为 B。

- **OpGUARD**：主语
- **makes**：谓语，「使……成为……」，不是「制造了一个 mismatch」
- **the first mismatch**：宾语，第一个不一致点
- **strong evidence of error**：宾语补足语（名词短语），说明宾语变成了什么

同类：`make him captain`（让他当队长）、`make the result a fact`。

整句：OpGUARD 把「第一次对不上的地方」变成「这里真的出错了」的硬证据。前面还有 `By carefully controlling benign nondeterminism`：先压住无害的非确定性，第一个 mismatch 才不像噪声。

### evidence of error

`evidence of X` = X 的证据 / 表明发生了 X。

- **evidence of error** = 出错的证据（证明计算已经错了）
- **strong** 修饰 evidence：很硬、很靠得住
- 所以 **strong evidence of error** = 出错的强证据

同类：`evidence of a bug`、`evidence of corruption`、`evidence of divergence`。

### the longest prefix over which ... match

原句：`compute the longest prefix over which the tensors at corresponding boundaries match bit-for-bit`。

**over which** = 在这段前缀上 / 在这段范围内。`which` 指代前面的 **prefix**。

拆开：

- 先有一个 prefix（对应边界上的一段前缀）
- **over which** 引出定语从句，说明这段前缀满足什么条件
- 从句：`the tensors ... match bit-for-bit`（对应边界上的 tensor 逐 bit 相同）

整句：算出最长的那截前缀，使得在这截上对应边界的 tensor 完全一致。

同类：`the interval over which the signal is stable`（信号保持稳定的那段区间）、`the region over which the two runs agree`。
