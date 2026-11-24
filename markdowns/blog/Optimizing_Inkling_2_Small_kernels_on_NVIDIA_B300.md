# Optimizing Inkling 2 Small's kernels on NVIDIA B300

*RightNow AI 用自研的 AI kernel engine 重写 Inkling 2 Small（594B MoE）的 kernel，在 8 张 B300 上做到换 batch 布局后输出逐位一致*

来源：<https://www.rightnowai.co/blog/bit-identical-fp4-moe-kernels-on-blackwell>

作者：Jaber Jaber（RightNow AI）

日期：2026-11-22

---

![Same bits at 1 or 64 rows: a prompt fed one row per step and 64 rows per step gives the same hash of its logits.](../../imgs/rightnowai_inkling_b300/bit-identical-fp4-moe-kernels-on-blackwell.png)

RightNow AI is a YC-backed GPU research lab. We optimized the kernels of Inkling 2 Small, Thinking Machines' 594B parameter mixture of experts, on 8 NVIDIA B300 GPUs. Every kernel, test, config and result is open source at [github.com/RightNow-AI/inkling-b300-kernels](https://github.com/RightNow-AI/inkling-b300-kernels).

Thinking Machines pretrained, midtrained and post-trained this model in NVFP4, and their [model card](https://thinkingmachines.ai/model-card/inkling-2-small/) calls it "the native precision for the model". We run those numbers as they were trained: the NVFP4 experts of layers 0 to 39 on Blackwell's block-scaled FP4 tensor cores, the MXFP8 experts of layers 40 to 47 on its block-scaled FP8 ones.

| Measured on B300 GPUs, 2026-11-21 | Result |
|---|---|
| Same logits, 64 rows per step against 1 row per step, full model on 8 GPUs | 0 of 599 rows differ, bit for bit |
| Next-token log-probability difference from vLLM, same model and GPUs | 0.025 nats mean, 0.13 at p95 |
| w13 expert GEMM, one GPU, one token, rebuilt against our first kernel | 5.1x faster on NVFP4, 7.5x on MXFP8, same bits |
| Kernel test suites on one B300, 8 ranks emulated | 10 of 10 pass |

Reference vLLM nightly at tensor parallel 8, temperature 0

Every kernel here was written by our AI kernel engine: coding agents that write CUDA, run our test harness and keep or revert each change. A kernel was kept only after it passed its gates.

## Why this needs CUDA

NVFP4 stores 4 bit E2M1 values with an E4M3 scale for every block of 16. Blackwell's tensor cores read those scales directly: one tcgen05.mma instruction, kind::mxf4nvf4.block_scale.block16, multiplies the model's own bytes.

AMD's MI350X and MI355X do not. In AMD's own words, their [FP4 compute support is limited to MXFP4](https://rocm.blogs.amd.com/software-tools-optimization/nvfp4-to-mxfp4/README.html), whose blocks are 32 wide with power of two scales, so an NVFP4 checkpoint must first be converted to MXFP4 to use that path. On Blackwell the model runs in the numbers it was trained in.

## Same bits at 1 or 64 rows

Most inference engines are close, not exact. A token's result depends on what else shares its step, because the batch changes how sums are split and floating point addition is not associative.

Thinking Machines named the fix [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): a row's result may not depend on the batch at all. We keep it through NVFP4 and MXFP8 block-scaled tensor cores, experts split across 8 GPUs and every exchange between them.

- **Every reduction has a fixed shape.** Sums run in fixed chunks and balanced trees, sums across GPUs fold in rank order in FP32, and the build turns off automatic contraction, so every fused multiply-add is one we wrote on purpose.
- **Every property has a broken twin.** Each bit-identity property is paired with a deliberately broken variant that must be caught. Where a break cannot move the bits, such as reordering sums that are exact, the log says so instead of counting it.
- **The proof runs on the real model.** Feeding each prompt 64 positions per step and 1 position per step gives identical logits on all 599 rows we compared. Every cell below is one row: hover or tab through it to see both hashes.

![Logit hash per row：599 个格子，每个是一行；全绿表示「64 行一步」与「1 行一步」的哈希一致，高亮格显示该行两个哈希完全相同](../../imgs/rightnowai_inkling_b300/logit-hash-grid.png)

*原文图注：每一行的 FP32 logits 哈希，8 张 B300 跑完整模型，分别按「每步 64 行」与「每步 1 行」喂入，4 个 prompt 共 599 行，测于 2026-11-21。*

*这张图怎么看：一个格子是一行，绿色表示两种喂法下该行的 logit 哈希相同。原文是可交互的——鼠标悬停或按 Tab 切换格子，下方会显示这一行在两种喂法下的哈希；截图里选中的是 essay 第 0 行，两个哈希都是 `61984ec4553e0829`。四个分组各自标了计数（essay 143/143、code 152/152、math 157/157、explain 147/147），合计 599/599：换 batch 布局后不是「大多数一致」，而是**逐行逐位一致**。*

Every chunked sum in our expert GEMMs ends in this balanced tree; each add is an explicit round-to-nearest add that the compiler never fuses into a multiply-add, and the swap at the top is the broken twin our tests must catch.

```cpp
// Balanced tree over the chunk lanes, (c0+c1)+(c2+c3) for 4; `swap` is the negative control.
template <int NC>
__device__ __forceinline__ float chunk_tree(float (&v)[NC], int inject) {
  if (NC >= 4 && (inject & 1)) {
    const float t = v[1];
    v[1] = v[2];
    v[2] = t;
  }
#pragma unroll
  for (int w = 1; w < NC; w *= 2)
#pragma unroll
    for (int i = 0; i + w < NC; i += 2 * w) v[i] = __fadd_rn(v[i], v[i + w]);
  return (inject & 8) ? __uint_as_float(__float_as_uint(v[0]) + 1u) : v[0];
}
```

## Kernel 1: NVFP4 experts split across GPUs, exactly

The activations of an NVFP4 expert are quantized at run time with an FP32 scale per token, computed from the maximum over the whole row. SGLang's recipe for this model says the [NVFP4 experts cannot be TP-sharded](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small), "because their activation scales must cover each expert's full input width", so engines run them with expert parallelism, whole experts per GPU.

We sharded them anyway: one eighth of every expert's columns per GPU, and an exchange of the row maximum. A maximum does not depend on the order it is taken in, so the exchange is exact and the quantizer matches the reference's four over six rule bit for bit.

![Two panels of 8 GPU boxes. Left, whole experts per GPU: uneven stacks, the busiest GPU sets the step. Right, one eighth of every expert: equal stacks, one max per row exchanged](../../imgs/rightnowai_inkling_b300/split.png)

How the NVFP4 experts of layers 0 to 39 split across 8 GPUs, the max exchange tested 2026-11-21

Each GPU takes the largest magnitude in its own 288 columns of the row, and every GPU then folds the 8 maxima it receives with fmaxf, which gives the same bits in any order; the fma line is the order-dependent twin our permutation test must catch.

```cpp
__global__ void hmax_kernel(const uint16_t* __restrict__ h, long long h_rstride, int A, float* __restrict__ lmax,
                            long long zs, long long ts) {
  const int a = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const uint16_t* row = h + (long long)r * h_rstride + (long long)a * kInterRank;
  float m = 0.0f;
  for (int i = lane; i < kInterRank; i += 32) m = fmaxf(m, fabsf(__uint_as_float((uint32_t)row[i] << 16)));
#pragma unroll
  for (int s = 16; s >= 1; s /= 2) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, s));
  if (lane == 0) lmax[(long long)r * zs + amax_off(a, ts)] = m;
}
// What every receiving rank computes from the 8 received maxima: amax = max over the 8 shards, in the order `order`
// (identity when null; any order gives the same bits, the test permutes it). Control bit 2: an order-dependent combine
// m = fma(m, 0.5, v) (must be caught by the permutation test).
__device__ __forceinline__ float amax_fold8(const float* lmax, long long zs, long long off, const int* order) {
  const bool ctl = (kInkInjectMoe & 4) != 0;
  float m = __ldcg(lmax + (long long)(order ? order[0] : 0) * zs + off);
  for (int i = 1; i < kTP; ++i) {
    const float v = __ldcg(lmax + (long long)(order ? order[i] : i) * zs + off);
    m = ctl ? __fmaf_rn(m, 0.5f, v) : fmaxf(m, v);
  }
  return m;
}
```

- The exchange gives the same bits in all 8 rank orders we tested, with the 8 ranks emulated on one B300, and an order-dependent combine is caught.
- Every GPU reads an equal slice of every active expert, so no GPU reads more expert bytes than the others. The price is one more exchange per FP4 layer.

A second form exchanges the activation itself instead of its maximum, and splits w2 by output rows instead of by K.

Every GPU then quantizes the full row on its own, the closing all-reduce of FP32 partials becomes an all-gather of BF16 slices, and each GPU sends 3.2 times fewer bytes per FP4 layer: 40 KB against 129 KB at one row, 0.32 MB against 1.03 MB at an 8 row verify step.

It rounds where SGLang rounds, each expert's output to BF16 before the sum, and shows zero error against an FP64 model of those rounding points on the FP4 layer we tested.

## Kernel 2: the block-scaled GEMM, rebuilt for one token

Both kernels run tcgen05.mma with the weights as M, 128 rows per tile, and the tokens swapped into N, with FP32 accumulators and the block scales in tensor memory.

In the rebuilt kernel a single thread feeds the tensor core: for each K step it copies the weight and token block scales into TMEM with tcgen05.cp, then issues one block-scaled tcgen05.mma whose accumulate predicate is off on the chunk's first K step, so every chunk starts from a zeroed FP32 accumulator.

```cpp
__device__ __forceinline__ void tc_cp_sf(uint32_t taddr, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(desc) : "memory");
}
template <int F>
__device__ __forceinline__ void tc_mma(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb,
                                       uint32_t accumulate) {
  if constexpr (F == kNVF4)
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
        " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\n}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb)
        : "memory");
  // ...
}
// ...
for (int j = 0; j < ns; ++j) {
  const uint32_t ca = tm + N + 8 * (s * KS + j), cbk = ca + 4;  // the slot's own scale columns
  tc_cp_sf(ca, smem_desc(saddr(sl.sfa[j]), 128, 128));
  tc_cp_sf(cbk, smem_desc(saddr(sl.sfb[j]), 128, 128));
  tc_mma<F>(tm, smem_desc(saddr(sl.a[j]), 128, 256), smem_desc(saddr(sl.b[j]), 128, 256),
            instr_desc<F>(N, 0), ca, cbk, kl0 + j != 0 ? 1u : 0u);
}
```

At one token, the w13 GEMM on each GPU streams 11.9 MB of FP4 weights and scales per layer. Our first kernel gave each expert tile one CTA and walked K in stages it never overlapped: 40 CTAs on 148 SMs, at 114 GB/s.

The rebuilt kernel splits the fixed K chunks across CTAs and pipelines every stage's loads under the MMAs. Each chunk is still the same chain of block-scaled MMAs in the same K order from a zeroed accumulator, and the last CTA to arrive combines the chunks in the same fixed tree, so every output keeps its bits.

Each CTA writes its chunk's FP32 partials, fences and takes a ticket; the last one to arrive resets the counter for the next CUDA graph replay, reads every chunk through L2 in chunk order and sums them in the same fixed tree.

```cpp
__threadfence();  // this thread's partials, gpu scope
__syncthreads();
if (tid == 0) {
  int* cnt = p.split_cnt + ((long long)rank * kSplitCols + u) * kSplitTiles + tile;
  const int last = atomicAdd(cnt, 1) == NC - 1;
  if (last) {
    *reinterpret_cast<volatile int*>(cnt) = 0;  // every chunk of this tile arrived: 0 for the next launch (graphs)
    __threadfence();
  }
  sm.last = last;
}
__syncthreads();
if (!sm.last) return;
// ...
    float vg[NC], vu[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      vg[k] = __ldcg(pc + k * CS);
      vu[k] = __ldcg(pc + k * CS + 1);
    }
    // ...
    const float ag = chunk_tree<NC>(vg, inject), au = chunk_tree<NC>(vu, inject);
```

![w13/w2 GEMM 每次 launch 的耗时对比：1 token 视图下，first kernel 与 rebuilt 在四种组合上的微秒数与加速比](../../imgs/rightnowai_inkling_b300/w13-gemm-1token.png)

*原文图注：单张 B300 上一次专家 GEMM launch，first kernel 对 rebuilt；NVFP4 用 layer 0、MXFP8 用 layer 40，L2 已刷，9 次测量的中位数。*

*这张图怎么看：左上角可切换 **1 token / 8 tokens**（截图是 1 token 视图）；灰条是 first kernel，绿条是 rebuilt，右侧数字是加速比；底部面板给的是同一行的字节预算——w13 在 layer 0 读 11.94 MB 权重、8 个专家，first kernel 用 104.4 µs（114 GB/s），rebuilt 用 20.5 µs（583 GB/s），加速主要来自把带宽吃满，而不是少读数据。*

| 用例（1 token） | first kernel (µs) | rebuilt (µs) | 加速 |
|---|---|---|---|
| w13 · NVFP4 | 104.4 | 20.5 | 5.1× |
| w13 · MXFP8 | 184.3 | 24.6 | 7.5× |
| w2，第一种形式 · NVFP4 | 14.3 | 14.3 | 1.0× |
| w2，第一种形式 · MXFP8 | 20.5 | 16.3 | 1.3× |
| w2，第二种形式 · NVFP4 | 55.8 | 16.9 | 3.3× |
| w2，第二种形式 · MXFP8 | 88.0 | 19.1 | 4.6× |

At 8 tokens per step, with 40 distinct experts per layer, the rebuilt w13 reads 1.39 TB/s on NVFP4 and 1.84 TB/s on MXFP8, against the 6.85 TB/s we measured for a B300's memory, so this kernel still has headroom.

Against the first kernel, on layers 0 and 40 at 1 to 64 rows and over three CUDA graph replays, every intermediate is bit for bit equal: 0 of 512 rows differ.

## Kernel 3: a depth mix in one round

Inkling mixes the outputs of earlier layers before every attention and every expert block: a softmax over up to nine earlier outputs, then a normalization. Done directly, each mix needs two reductions across the GPU.

We keep the Gram matrix of the earlier outputs, computed once when each block closes, so the mix's norm comes from that matrix and one new column: one reduction instead of two, 2 rounds per layer instead of 4, counted.

The norm lands within 1.6e-7 relative of the direct one in our tests, with a compensated sum and a fallback to the direct second round for any row where cancellation could exceed the gate.

Folding the expert router into the same reduction changed the top 8 experts of 1.1% and 1.6% of tokens on the real routers of layers 0 and 40, so it stays out: a change that moves routing is not lossless.

## How close to vLLM

The full model on 8 GPUs, teacher-forced on vLLM's own continuations of 4 prompts, against vLLM's log-probabilities at 595 positions. vLLM run twice agrees with itself exactly, so every difference below is between the two engines' arithmetic, not noise.

![按位置排列的距离：四组 prompt 各一组竖线，每根线是一行的 nats 距离](../../imgs/rightnowai_inkling_b300/distance-by-position.png)

![同样的行按距离从小到大排序：绝大多数贴在 0 附近，长尾在右端](../../imgs/rightnowai_inkling_b300/distance-sorted.png)

*原文图注：在 595 个 teacher-forced 行上，比较同一模型、同一批 GPU 下两个引擎的 next-token log-probability 距离（nats）；温度 0。*

*这两张图怎么看：同一批数据两种排法，左上角按钮切换。**BY POSITION** 按 prompt 分组（essay / code / math / explain），横轴是行号，纵轴是该行与 vLLM 的 log-probability 差；**SORTED** 把同样这些行按差值从小到大重排，一眼能看出分布形状。灰虚线是 mean 与 p95。图例里贴 0 的那条是 **vLLM 自己跑两次的对比**，处处为 0——说明差异来自两个引擎的算术，不是测量噪声。*

| 统计量 | 值（nats） |
|---|---|
| mean | 0.0249 |
| median | 0.0016 |
| p95 | 0.1285 |
| max | 0.7269 |
| vLLM 自己跑两次 | 0.0000 |

*中位数 0.0016 远小于均值 0.0249：大多数行几乎完全一致，是 explain 组里少数几行（SORTED 图最右侧的陡升）把均值拉高了。*

## Where the step goes today

Our engine still runs a decode step as separate launches under CUDA graphs: about 16 ms per step at one row without the draft, on 8 B300 GPUs. The largest cost is the expert GEMM of our first kernel, which the rebuilt kernel cuts about fivefold in isolation but which is not in the engine yet.

![一步解码里各类 kernel 的耗时：堆叠条按毫秒排序，总计 16.76 ms](../../imgs/rightnowai_inkling_b300/kernel-time-per-step.png)

*原文图注：8 张 B300 之一上、单行、无 draft 时，用 Nsight Systems 量到的每步 kernel 时间；不开 profiler 时一步是 16.35 ms。*

*这张图怎么看：上面是八类工作的堆叠条，右边数字是该类在这一步里占的毫秒数；把鼠标放到某一条上（截图里选中的是 Exchanges and waits），下面会展开这一类内部的明细。*

| 类别 | 毫秒 | 占比 |
|---|---|---|
| Expert GEMMs | 5.94 | 35.4% |
| Exchanges and waits | 4.93 | 29.4% |
| Depth mix and conv | 2.45 | 14.6% |
| Attention | 1.39 | 8.3% |
| Router and work list | 0.88 | 5.3% |
| Dense BF16 GEMMs | 0.63 | 3.8% |
| Quantize and combine | 0.48 | 2.9% |
| Embed and sample | 0.03 | 0.2% |
| **合计** | **16.76** | |

被选中的 Exchanges and waits 占 29.4%，内部是三个 kernel：`push_kernel` 3.29 ms（把数据推到每张卡）、`fold_kernel` 1.23 ms（等待并求和各部分）、`i2_amax_kernel` 0.40 ms（等待并折叠每行的最大值）。**通信加等待接近三分之一**，这正是正文下一步要做持久化 megakernel 的原因。

Expert GEMMs 占 35.4%，内部按 kernel 拆开是：`w13` NVFP4 4.03 ms、`w13` MXFP8 1.42 ms、`w2` NVFP4 0.36 ms、`w2` MXFP8 0.12 ms。

The next piece is one persistent decode program per GPU: every layer in one resident kernel, with the exchanges inside it.

Our byte and latency budget for one verify step reads about 7.8 GB per GPU across 154 exchanges, with Inkling's own speculative draft at 3.35 tokens per step and an assumed 45 distinct experts per layer, which we have not measured yet.

On that budget the program targets about 1,900 tokens per second per user, a projection with a range of about 1,630 to 2,160. For scale, vLLM with the same draft runs this model at 666 tokens per second per user on our own 8 B300 node. The next post reports our measured number, bit for bit.

## The configs

The full source, the test suites and the cloud runner that produced every result are at [github.com/RightNow-AI/inkling-b300-kernels](https://github.com/RightNow-AI/inkling-b300-kernels), under the Apache 2.0 license.

Every kernel is built for the B300's architecture-specific target, with contraction off:

```bash
nvcc -O3 -std=c++17 -fmad=false -lineinfo \
  -gencode arch=compute_103a,code=[sm_103a,compute_103a] \
  -Xcompiler -ffp-contract=off -Isrc -o build/engine_ink src/inkling/engine_ink.cu
```

The full model on 8 GPUs, teacher-forced at 64 rows per step and at 1, and the speed line:

```bash
engine_ink --model Inkling-2-Small --ranks 8 --devices 8 --attn i1 --moe i2 \
  --prompts-file seqs.txt --n 1 --ctx 4096 --chunk 64 --dump ours.jsonl
engine_ink --model Inkling-2-Small --ranks 8 --devices 8 --attn i1 --moe i2 \
  --prompts-file seqs.txt --n 1 --ctx 4096 --chunk 1 --dump ours_c1.jsonl
engine_ink --model Inkling-2-Small --ranks 8 --devices 8 --attn i1 --moe i2 \
  --prompt 1000,2000,3000,4000 --n 257 --ctx 4096
```

The reference:

```bash
vllm serve Inkling-2-Small --served-model-name thinkingmachines/Inkling-2-Small \
  --tensor-parallel-size 8 --max-model-len 32768 --max-num-seqs 8 --max-logprobs 20
```

## Conditions

Our engine and the vLLM reference ran on one cloud node of 8 NVIDIA B300 SXM6 GPUs, driver 620.70.06, with peer to peer access between all 8 GPUs; the kernel suites and GEMM timings ran on one of its GPUs.

Checkpoint thinkingmachines/Inkling-2-Small at revision 885d78bf. Reference: vLLM nightly image sha256:c17e9d88. vLLM's speed with the draft (2026-11-21) and the 6.85 TB/s memory bandwidth (2026-11-20) were measured on our own 8 B300 node; everything else on 2026-11-21.
