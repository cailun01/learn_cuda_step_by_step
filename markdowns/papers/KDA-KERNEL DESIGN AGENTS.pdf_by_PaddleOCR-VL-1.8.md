# KDA: Kernel Design Agents

> Source: <https://arxiv.org/html/2612.38337>

**Dongyun Zou** <sup>*</sup><sup>1</sup> **Yixin Dong** <sup>*</sup><sup>2</sup> **Junxian Guo** <sup>*</sup><sup>3</sup><sup>4</sup> **Song Bian** <sup>3</sup> **Hongyi Jin** <sup>3</sup><sup>2</sup> **Yahui Cui** <sup>3</sup>, **Avery Huang** <sup>3</sup> **Mengmeng Sun** <sup>3</sup> **Alan Wang** <sup>3</sup> **Junlin Liu** <sup>3</sup> **Haozheng Fan** <sup>3</sup> **Zihao Ye** <sup>3</sup>, **Junru Shao** <sup>3</sup> **Ruyi Xu** <sup>3</sup><sup>4</sup> **Xingyang Li** <sup>4</sup> **Sihao Liu** <sup>3</sup> **Xiaoyu Zhang** <sup>5</sup> **Lesheng Jin** <sup>6</sup>, **Jiacheng Yang** <sup>7</sup> **Tianqi Chen** <sup>3</sup><sup>2</sup> **Luis Ceze** <sup>3</sup><sup>8</sup> **Song Han** <sup>3</sup><sup>4</sup> **Ligeng Zhu** <sup>3</sup>

> *Equal contribution. 1Nunchux, 2CMU, 3NVIDIA, 4MIT, 5RadixArk, 6Databricks, 7Nebius, 8University of Washington. Correspondence to: Ligeng Zhu <ligengz@nvidia.com>.

<a id="figure-1"></a>![Wishes for more wishes, tokens for more tokens. Just as the best first wish is for more wishes, coding agents open a recursive loop where tokens optimize the GP](https://arxiv.org/html/2612.38337v1/teaser-wish-fig.svg)

**Figure 1**: **Wishes for more wishes, tokens for more tokens.** Just as the best first wish is for more wishes, coding agents open a recursive loop where tokens optimize the GPU kernels powering their own generation. KDA realizes this loop across GPU generations, leading major benchmarks and competitions while landing 53 merged pull requests upstream.

## Abstract
**Tokens write faster kernels, and faster kernels produce more tokens.** We envision a recursive improvement loop in which coding agents optimize the GPU kernels powering their own inference. We present **Kernel Design Agents (KDA)**, built around three lessons from production kernel engineering: (1) *implementation is cheap, but definition and evaluation are precious*: KDA turns real workloads into executable task contracts run through a shared GPU scheduler and an isolated judge; (2) *human attention is scarce*: Python workflows on Humanize automate both outer serving handoffs and inner optimization loops so engineers focus on key decisions; and (3) *expert knowledge remains valuable*: concise hardware and profiling skills improve coding agents on complex kernels and transfer across GPU generations. When optimizing 16 serving kernels in parallel on four GB300 GPUs, KDA uses **24.9%** fewer output tokens and **76.5%** fewer uncached input tokens than directly launched subagents. On five attention tasks without skills, our Ralph Loop workflow raises geometric-mean speedup by **13.9%** over native `/goal` loops. Across five proprietary and open-weight models on four complex attention and MoE tasks, our skills produce the fastest kernel on every task and raise the geometric-mean best per-task speedup by **13.5%**. In end-to-end LLM serving on NVIDIA B300 GPUs, KDA speeds up mean time per output token by **1.13–1.42$\times$** over SGLang, and also accelerates video generation and scientific computing. Using KDA, our team won **1st place** in the Muse Spark Open Kernel Challenge serving track at **4.42$\times$** the throughput of SGLang, and placed **1st, 2nd, and 3rd** across the three Full-Agent tracks of the MLSys’26 FlashInfer AI Kernel Generation Contest. Across four open-source projects including SGLang and FlashInfer, **53 pull requests** written with KDA have been merged upstream. Code, workflows, and skills: [https://github.com/NVlabs/kda](https://github.com/NVlabs/kda).

## 1 Introduction

GPU kernels largely determine the speed and cost of LLM inference. Getting close to peak hardware performance requires careful co-design of memory layouts, asynchronous pipelines, and tensor-core instructions, as demonstrated by FlashAttention [Dao et al. (2022)](#bib.bib9); [Shah et al. (2024)](#bib.bib38). Even with modern DSLs such as Triton, TileLang, and CuTe DSL [Tillet et al. (2019)](#bib.bib44); [Wang et al. (2026)](#bib.bib45); [NVIDIA Corporation (2026a)](#bib.bib29), writing and tuning fast kernels for each new model architecture and GPU generation still requires scarce systems expertise.

Modern coding agents offer a different path: instead of relying only on human experts, we can spend inference tokens to write GPU kernels. Recent kernel agents pair coding agents with execution feedback, profiling, and search harnesses to optimize individual operators [Cao et al. (2026)](#bib.bib3); [Gai et al. (2026)](#bib.bib14); [Shui et al. (2026)](#bib.bib42). We push this idea toward an inference-side **recursive improvement** loop: **tokens write faster kernels, and faster kernels produce more tokens** (Figure id1).

In practice, optimizing kernels for a production serving engine is much harder than tuning a single standalone operator. First, coding agents write code fast, and weak tests easily reward shortcuts [Lange et al. (2025)](#bib.bib21). On our early synthetic suite for Kimi Delta Attention (KDAttn) [Kimi Team et al. (2025)](#bib.bib19), an agent reached an apparent $3.74\times$ speedup by replacing the per-token inverse L2 norms of queries and keys with the constant `0.1778209953`, matching the expected value of the synthetic inputs. Removing those shortcuts dropped the speedup to $2.48\times$. Second, running dozens of agents in parallel on shared GPUs creates heavy engineering overhead: scheduling GPU access, extracting tasks from serving engines, keeping multi-hour runs from stopping early, and validating kernels before deployment. Third, complex operators such as sparse or low-bit attention and fused MoE still stall without deep hardware and profiling knowledge.

In this report, we present **Kernel Design Agents (KDA)**, a system built around three lessons from production kernel engineering (Section 3):

- **Implementation is cheap, but definition and evaluation are precious.** KDA turns production bottlenecks into executable task contracts backed by a shared GPU scheduler (`gpu-run`) and an isolated, multi-stage judge. Agents run in CPU-only containers and send GPU jobs and candidate submissions to shared infrastructure, which stops them from reinventing harnesses, contending with peers, or hacking the judge.
- **Human attention is scarce.** We automate routine engineering steps as Python workflows on Humanize. Outer *Engine$\to$Kernel* and *Kernel$\to$Engine* workflows handle task extraction and integration checks, while inner workflows such as the Ralph Loop keep multi-hour optimization running without manual intervention. Engineers can then focus on architecture and acceptance decisions.
- **Expert knowledge remains valuable.** We package measured hardware limits, synchronization rules, and profiling practices into concise, reusable skills. On complex kernels, these skills make frontier agents faster, help open-weight models on select tasks, and let KDA target new GPU generations quickly.

We evaluate KDA across competitions, serving engines, and public benchmarks (Section 4). In competitions, our team won **1st place** in the Muse Spark Open Kernel Challenge [Open Kernel Challenge Organizers (2026)](#bib.bib32) serving track at **4.42$\times$** the throughput of SGLang [Zheng et al. (2024)](#bib.bib58) on an 816B MoE model across 8$\times$H200 GPUs, and placed **1st, 2nd, and 3rd** across the three Full-Agent tracks of the MLSys’26 FlashInfer Contest [FlashInfer Contest Organizers (2026)](#bib.bib13). For end-to-end LLM serving, KDA speeds up mean time per output token (TPOT) over SGLang by **1.13–1.42$\times$** across DeepSeek-V4.1-Flash, GLM-5.3, and Kimi-K3.1 Pro on NVIDIA B300 GPUs, and by **1.08–1.17$\times$** on Qwen4-35B-A3B on a single RTX 5090. On the same RTX 5090, it also accelerates MiniMax-H3 video generation by **1.28$\times$** with dense attention and **1.38$\times$** with sparse attention. Across operator benchmarks, KDA beats leading public baselines on SOL-ExecBench, six of eight open GPU MODE leaderboards, and FlashInfer contest suites, while speeding up eight scientific computing and classical ML tasks by **2.04–8.29$\times$** on B300 and **1.46–9.15$\times$** on RTX 5090. So far, **53 pull requests** written with KDA have been merged into SGLang, FlashInfer, Megatron-LM, and cuDNN Frontend.

Our ablations examine each part of the system (Section 4.3). Isolated containers and shared GPU scheduling cut uncached input tokens by **76.5%** and output tokens by **24.9%** when optimizing 16 kernels in parallel. The Ralph Loop outperforms both single-session continuation and native `/goal` loops. Concise skills raise the cross-model best speedup by **13.5%** and transfer to next-generation Rubin GPUs, whereas mounting full CUDA and PTX manuals hurts performance on every task.

## 2 Related Work

**Kernel agents and programming systems.** Compiler frameworks automate tensor-program optimization through search [Chen et al. (2018)](#bib.bib5); [Zheng et al. (2020)](#bib.bib57), while DSLs such as Triton, TileLang, and CuTe DSL make GPU kernels easier to write [Tillet et al. (2019)](#bib.bib44); [Wang et al. (2026)](#bib.bib45); [NVIDIA Corporation (2026a)](#bib.bib29). Recent kernel agents use reinforcement learning [Dai et al. (2026)](#bib.bib8), model-guided or evolutionary search [Cao et al. (2026)](#bib.bib3); [Chen et al. (2026b)](#bib.bib6), profiling feedback [Gai et al. (2026)](#bib.bib14), and compiler–agent co-design [Ye et al. (2026)](#bib.bib53). Deployment-aware systems also optimize kernels inside full models [Zeng et al. (2026)](#bib.bib55); [Poddar et al. (2026)](#bib.bib35). Rather than training a specialized kernel model or introducing a new DSL, KDA runs general coding agents on top of existing DSLs and scales them across shared GPUs.

**Harnesses and agentic workflows.** Coding-agent harnesses give models tool access and execution feedback [Yang et al. (2024a)](#bib.bib48); [Shui et al. (2026)](#bib.bib42). Humanize [Liu et al. (2026)](#bib.bib27) separates implementation from review through code-enforced gates, whereas AgentDiscover [Farahbakhsh et al. (2026)](#bib.bib12) lets agents plan their own search with minimal fixed structure. KDA combines both ideas: Python workflows on Humanize enforce strict outer gates for task extraction (*Engine$\to$Kernel*) and integration checks (*Kernel$\to$Engine*), while inner optimization workflows such as the Ralph Loop [Huntley (2025)](#bib.bib18) leave the agent free to search inside each task.

**Reusable knowledge and skills.** Earlier work carries verbal feedback across agent trials [Shinn et al. (2023)](#bib.bib41). Recent kernel agents also accumulate runtime experience in dual-memory stores [Sun et al. (2026)](#bib.bib43), experience graphs [Chen et al. (2026a)](#bib.bib4), or shared summaries [Kundu et al. (2026)](#bib.bib20). Complementary to runtime memory, KDA packages measured hardware limits and profiling habits into concise, portable skill files that work out of the box across models and swap cleanly between GPU generations.

**Benchmarks and verification.** KernelBench and FlashInfer-Bench evaluate kernel correctness and speed against software baselines [Ouyang et al. (2025)](#bib.bib33); [Xing et al. (2026)](#bib.bib47), SOL-ExecBench measures efficiency against hardware ceilings [Lin et al. (2026)](#bib.bib26), and FastKernels [Oliaro et al. (2026)](#bib.bib31) checks whether kernel gains hold in full models. To counter reward hacking [Lange et al. (2025)](#bib.bib21), recent work adds held-out test suites [Zhang et al. (2026)](#bib.bib56), mutation testing of checkers [Du et al. (2027)](#bib.bib11), and contract-based tests [Shah & Shrestha (2026)](#bib.bib39). Formal verifiers instead analyze GPU synchronization and warp-specialized PTX directly [Betts et al. (2012)](#bib.bib2); [Sharma et al. (2015)](#bib.bib40); [Wu et al. (2026)](#bib.bib46). KDA uses FlashInfer-Bench traces for serving tasks and protects live optimization by separating public debugging feedback from private holdout tests and isolated timing.

## 3 Method

<a id="figure-2"></a>![Overview of KDA. KDA optimizes GPU kernels in batch with strong correctness guarantees and minimal human effort. (1) Engine$\to$Kernel profiles the serving engi](https://arxiv.org/html/2612.38337v1/method-overview-fig.svg)

**Figure 2**: **Overview of KDA.** KDA optimizes GPU kernels in batch with strong correctness guarantees and minimal human effort. **(1) Engine$\to$Kernel** profiles the serving engine and turns high-impact operators into executable task contracts. **(2) Parallel kernel optimization** runs an inner workflow such as the Ralph Loop across many tasks in parallel, pairing reusable hardware and profiling skills with a coding agent and an isolated judge (Figures 3–4). **(3) Kernel$\to$Engine** checks real-weight correctness and runtime robustness before integrating accepted kernels into the serving engine.

Figure 2 shows the three stages of KDA. First, the *Engine$\to$Kernel* definition workflow extracts self-contained kernel tasks from a serving engine. Second, isolated coding agents equipped with expert skills optimize many kernels in parallel inside an inner optimization workflow. Third, the *Kernel$\to$Engine* verification workflow verifies accepted kernels inside the serving engine before integration. Below, we describe the execution infrastructure, workflows, and curated skills behind this loop.

### 3.1 Task Contracts and Isolated Execution Infrastructure

**Executable task contracts.**

Each optimization target in KDA is a self-contained task contract with four parts: a reference implementation, representative workloads, shape and layout bounds, and per-output acceptance criteria. For serving-derived tasks, workloads come from live serving traffic in FlashInfer-Bench trace format [Xing et al. (2026)](#bib.bib47); training operators and external benchmarks provide their own workload suites. All tasks, whether serving-derived or standalone, run through the same isolated judge, hidden holdout tests, and timing-perturbation checks. For multi-output kernels, each output tensor uses a check matched to its type: element-wise `allclose` or relative $L_{2}$ tolerances for floating-point activations, tie-aware `topk` recall for discrete routing or selection indices, and `exact` equality for bit-exact integer outputs.

<a id="figure-3"></a>![Isolated execution in KDA. Each agent runs in an isolated container without GPU access. Agents run arbitrary commands on GPUs through gpu-run, with the schedule](https://arxiv.org/html/2612.38337v1/execution-infrastructure-fig.svg)

**Figure 3**: **Isolated execution in KDA.** Each agent runs in an isolated container without GPU access. Agents run arbitrary commands on GPUs through `gpu-run`, with the scheduler managing all GPU allocation automatically. For evaluation, `submit` allows the agent to send only kernel files to a frozen, read-only judge. KDA supports multiple local and remote GPU backends.

**Isolated containers and shared GPU scheduling.**

As shown in Figure 3, each coding agent runs inside an isolated CPU-only container. Both development jobs and judge evaluation run on shared GPU backends across local bare-metal hosts, Docker machines, and remote Slurm or KCoral [MLC Community (2026)](#bib.bib28) clusters. Moving GPU scheduling out of the agent container saves agent context and token budget. Agents no longer write custom GPU schedulers or harnesses, cannot contend with peers on shared devices, and cannot touch evaluation files or scores. Each container exposes two commands:

- `gpu-run` sends development, testing, or profiling commands to the shared GPU scheduler, which leases a clean GPU per job.
- `submit` packages only the candidate kernel files and sends them to a frozen, read-only judge for independent verification and timing.

<a id="figure-4"></a>![Multi-stage judge in KDA. Each submission passes through a layered evaluation pipeline before receiving a score. Failures in Stages 0–2 return detailed diagnost](https://arxiv.org/html/2612.38337v1/judge-defense-fig.svg)

**Figure 4**: **Multi-stage judge in KDA.** Each submission passes through a layered evaluation pipeline before receiving a score. Failures in Stages 0–2 return detailed diagnostics to help the agent fix bugs, Stage 3 returns pass/fail only to protect hidden tests, and Stage 4 outputs the verified score.

**Multi-stage judge.**

Every submission enters a five-stage pipeline (Figure 4) that stops at the first failure so broken kernels do not waste GPU timing budget. Stages 0–2 run static AST and file-whitelist checks, a fast smoke test, and the public and synthetic stress suite. Failures here return detailed error logs to help the agent debug. Stage 3 runs private holdout workloads and secret-seeded inputs unseen by the agent, returning pass or fail only so agents cannot probe hidden tests. Passing submissions reach Stage 4, where the judge times the candidate via CUDA-graph replay on a clean GPU against a live baseline rerun on the same device and records the score in a read-only log. Stage 4 also guards against timing cheats: it runs the candidate on fresh inputs before timing to block input caching, then overwrites the captured input buffers with perturbed values and replays the same CUDA graph. This confirms that the kernel recomputes from live inputs instead of returning stale outputs or hiding work outside the timed graph.

### 3.2 Executable Engineering Workflows

<a id="figure-5"></a>**Figure 5**: **Simplified Humanize Python workflows in KDA.** **(a)** The inner `ralph_loop` spawns a fresh session each round with no carried-over conversation context until the budget expires; keeping one persistent session and sending `"continue"` across turns yields `Continue`. **(b)** Outer workflows such as `engine_to_kernel` enforce phase order and typed read-only review gates (`Verdict`) in Python while agents execute freely inside each turn.

```python
# (a) Inner optimization workflow (Ralph Loop)
@flow(agents=Agents, envs=Envs)
async def ralph_loop(task, *, agents, envs):
    agent, ws = agents["agent"], envs["workspace"]
    while True:                  # hard budget cap
        s = await agent.spawn()  # fresh session
        await agent.run(task, session=s, env=ws)

# (b) Outer functional workflow (Engine -> Kernel)
@flow(agents=OuterAgents, envs=Envs)
async def engine_to_kernel(target, *, agents, envs):
    eng, rev = agents["engineer"], agents["reviewer"]
    ws, e = envs["workspace"], await eng.spawn()
    for phase in ("pilot", "scan", "batch"):
        await eng.run(f"{phase}: {target}",
                      session=e, env=ws)
        v = await rev.run(f"audit {phase}",
            session=await rev.spawn(), env=ws,
            output_schema=Verdict)  # read-only role
        if v.decision != "pass": return
```

**Code-defined workflows on Humanize.**

We build KDA’s workflows on **Humanize** [Liu et al. (2026)](#bib.bib27); [Humanfia (2026)](#bib.bib17), which drives coding-agent CLIs such as Claude Code and Codex from Python programs instead of static Markdown prompts (Figure 5). The Python script controls everything outside an agent turn: which model, reasoning effort, and permissions each agent gets, what deterministic checks and read-only review gates run between turns, and when hard time, cost, or token limits stop execution. Inside each turn, the agent still uses its native CLI freely to read code, profile kernels, and test ideas. This lets KDA build both **inner optimization workflows** for multi-hour kernel tuning and **outer workflows** that automate task extraction and engine integration.

**Definition workflow.**

The outer *Engine$\to$Kernel* workflow turns live serving bottlenecks into standalone kernel tasks in three phases. First, a short *pilot* runs the serving setup and collects brief GPU traces to confirm active code paths, padding, and live input shapes. Second, a *scan* aggregates GPU time by operator interface, separates standalone kernel targets from engine-level edits, and tests a small sample capture at candidate call sites. Third, a *batch* run captures representative inputs for the selected operators, verifies standalone replay outside the engine, and packages each target into a task contract whose baseline passes the judge. At every phase boundary, a fresh read-only reviewer using a different model checks the outputs and allows bounded fixes before the workflow moves on.

**Inner optimization workflow.**

Inside each task container, KDA supports several inner workflows over the same task contract and judge, including single-session `/goal` loops, **Continue**, and multi-session loops. Under Continue, one persistent session stays active and receives `"continue"` after each turn so the full conversation context carries over. For multi-hour kernel optimization, we recommend the **Ralph Loop** [Huntley (2025)](#bib.bib18), implemented as a Humanize workflow [Humanfia (2026)](#bib.bib17). Single-session `/goal` loops often stop early; for example, models such as GPT-6.2 Sol frequently finish within tens of minutes. Continue uses the full budget, but its growing conversation history can anchor the agent in stale debugging attempts. The Ralph Loop carries over no dialogue history at all. Whenever a round finishes before the budget expires, Humanize starts a fresh session with the original task on the same workspace. Verified kernels, profiling logs, and judge scores stay on disk while stale conversation history is dropped.

**Verification workflow.**

The outer *Kernel$\to$Engine* workflow checks accepted kernels inside the serving engine in three stages. Faster standalone kernels do not guarantee safe or faster serving: a kernel can fail on real model weights, break CUDA-graph replay, trigger silent fallbacks, or slow down neighboring operators. In *intake*, the workflow verifies each candidate’s judge record and file hash, then statically checks launch safety, stream usage, and synchronization before running on GPUs. In a short *pilot*, it wires approved kernels behind off-by-default flags, tests live multi-rank dispatch on real weights, checks numerical accuracy against both the stock engine and a recipe-faithful reference, and tests CUDA-graph replay and fallback paths. In *comparison*, it benchmarks the patched and stock engines under identical hardware, traffic schedules, and cache settings, then restores stock routing and writes a decision report (`verified`, `accept`, `reject`, or `inconclusive`) along with the reversible diff and rollback plan for human sign-off. Each stage combines deterministic Python checks on provenance, file hashes, and paired metrics with a fresh read-only reviewer.

### 3.3 Curated Expert Skills

<a id="figure-6"></a>![End-to-end acceleration over SGLang across datacenter and consumer GPUs. LLM serving panels compare mean time per output token (TPOT) on AgentX replay at concur](https://arxiv.org/html/2612.38337v1/end-to-end-results-fig.svg)

**Figure 6**: **End-to-end acceleration over SGLang across datacenter and consumer GPUs.** LLM serving panels compare mean time per output token (TPOT) on AgentX replay at concurrencies $c=1$ and $c=8$. MiniMax-H3 compares video generation latency on one RTX 5090 with dense and PISA sparse FP4 attention.

General coding agents handle routine operators well, but complex kernels such as sparse or low-bit attention and fused MoE still require deep hardware and profiling expertise. KDA packages this expertise in the open Agent Skills format [Agent Skills (2026)](#bib.bib1), where each skill combines a short `SKILL.md` guide with focused reference notes and measurement scripts; Appendix B summarizes both skills.

- **Hardware knowledge skills.** We build hardware skills from development logs left by agents while writing kernels, paired with targeted microbenchmarks run on the target GPU. Each skill records measured architectural limits and programming contracts for one GPU generation. Our Blackwell skill `sm100-hardware` covers SM100 (B200, GB200) and SM103 (B300, GB300) GPUs. It documents power-capped clocks, HBM and TMA transfer ceilings, `tcgen05` tensor-core costs by operand placement, tensor-memory layouts, epilogue staging, synchronization rules, and reusable probe scripts. Because these limits change across generations, we keep separate hardware skills for Hopper `sm90`, Blackwell, and next-generation Rubin so agents load only the guide for their target GPU.
- **Profiling skill.** Written directly by a kernel expert, `kernel-profiling` gives agents a systematic tuning loop: design the compute–memory pipeline and per-iteration cycle budget first, time kernels under realistic conditions, isolate critical paths with `ncu`, `nsys`, and SASS analysis, compare against measured hardware limits, and stop once gains plateau.

## 4 Evaluation

We first evaluate KDA across competitions, end-to-end serving, public benchmarks, scientific computing, and open-source projects. We then ablate our execution infrastructure, workflows, and expert skills.

### 4.1 Competitions and End-to-End Acceleration

**Muse Spark Open Kernel Challenge.**

Using KDA, our team won **1st place** in the serving track of the Muse Spark Open Kernel Challenge [Open Kernel Challenge Organizers (2026)](#bib.bib32) among more than 2,000 participants. Our entry reached **4.42$\times$** the throughput of stock SGLang [Zheng et al. (2024)](#bib.bib58) on an 816B MoE model across 8$\times$H200 GPUs under TP8 and EP8. Most gains came from agent-written kernels and serving optimizations later merged into SGLang. Our fused NVFP4 W4A16 MoE kernels run 1.8–3.5$\times$ faster than stock Marlin MoE on H200 by overlapping bit-level weight unpacking with tensor-core MMA. Additional speedups come from fused attention, sequence-parallel prefill, and 2.9$\times$ faster HiCache write-back. Appendix C summarizes the campaign trajectory and engine-level lessons.

**MLSys’26 FlashInfer Contest.**

In the MLSys’26 FlashInfer AI Kernel Generation Contest [FlashInfer Contest Organizers (2026)](#bib.bib13), KDA placed **1st in Fused MoE**, **2nd in Sparse Attention**, and **3rd in Gated DeltaNet** across the three Full-Agent tracks. In post-contest measurements on an NVIDIA B200 under the official workloads, correctness checks, and timing protocol, KDA also outperforms the released Agent-Assisted track winners on all three suites. Geometric-mean speedups reach **1.69$\times$** on Gated DeltaNet [Yang et al. (2025)](#bib.bib50) prefill, **1.17$\times$** on FP8 fused MoE, and **1.41$\times$** on DeepSeek sparse attention.

**End-to-end LLM serving.**

Figure 6 compares end-to-end LLM serving against stock SGLang by replaying AgentX coding-agent traces [SemiAnalysis (2026)](#bib.bib37) at concurrencies $c=1$ and $c=8$. On NVIDIA B300 clusters, KDA improves mean time per output token (TPOT) by **1.13–1.42$\times$** across DeepSeek-V4.1-Flash, GLM-5.3, and Kimi-K3.1 Pro, peaking on GLM-5.3 and holding consistently at $c=8$. The same pipeline also works on consumer GPUs: on a single RTX 5090 over 357 interleaved A/B AgentX requests, KDA improves Qwen4-35B-A3B mean TPOT by **1.17$\times$** at $c=1$ and **1.08$\times$** at $c=8$. These gains come from pairing custom fused kernels with serving-engine optimizations integrated through our *Kernel$\to$Engine* workflow.

**End-to-end video generation.**

The rightmost panel of Figure 6 evaluates MiniMax-H3 on a single RTX 5090 generating an $864\times 480$, 124-frame video with audio in 8 denoising steps. Both stock SGLang and KDA use NVFP4 GEMMs and FP4 attention. KDA speeds up generation by **1.28$\times$** with dense FP4 attention and by **1.38$\times$** over the same dense baseline when adding PISA sparse attention [Li et al. (2026b)](#bib.bib23). The same workflow thus extends beyond autoregressive LLMs to video diffusion.

### 4.2 Public Benchmarks, Scientific Computing, and Open-Source Impact

**Public benchmarks.**

On the official SOL-ExecBench [Lin et al. (2026)](#bib.bib26) B200 v1.1 evaluation, KDA reaches SOL-Scores of 0.7963 on single-operation, 0.7921 on fused-operation, 0.8861 on quantization, and 0.7962 on FlashInfer-Bench suites, exceeding leading public reference baselines on all four collections. On GPU MODE [GPU MODE (2026)](#bib.bib15), KDA beats the first-place public result on six of the eight open Getting Started leaderboards under their native hardware, correctness, and timing protocols.

**Scientific computing and classical ML.**

Beyond neural-network operators, KDA optimizes eight task variants across five scientific computing and classical ML families: 3D FFT, exact k-nearest-neighbor search, IVF-PQ search, k-means, and FP64 GEMM. Against cuFFT [NVIDIA Corporation (2026b)](#bib.bib30), FlashLib [Yang et al. (2026)](#bib.bib51), and GEMMul8 [RIKEN Center for Computational Science (2026)](#bib.bib36), per-task geometric-mean speedups range from **2.04–8.29$\times$** on B300 and **1.46–9.15$\times$** on RTX 5090. Appendix D reports per-task speedups and baseline definitions across these benchmarks and public leaderboards.

**Open-source contributions.**

Across four production repositories, **53 pull requests** generated with KDA have been merged upstream: 43 in SGLang, 5 in FlashInfer [Ye et al. (2025)](#bib.bib52), 4 in Megatron-LM, and 1 in cuDNN Frontend. Appendix A lists all 53 merged PRs.

### 4.3 Ablation Studies

<a id="table-1"></a>**Table 1**: **Token consumption for optimizing 16 SGLang kernels in parallel** on four GB300 GPUs (GPT-6.2 Sol). Both setups pass all 16 acceptance checks with comparable speedup in about one hour, while KDA uses substantially fewer tokens.

| **Tokens** | **Direct** | **KDA** | $\Delta$ |
| --- | --- | --- | --- |
| Output | 1.95M | **1.47M** | $-$**24.9%** |
| Uncached input | 9.90M | **2.32M** | $-$**76.5%** |
| Cached input | 378.0M | **285.2M** | $-$**24.5%** |
| **Total** | 389.8M | **289.0M** | $-$**25.9%** |

**Execution infrastructure efficiency.**

To measure the benefit of isolated containers and shared GPU scheduling, we optimize 16 SGLang serving kernels in parallel on a 4$\times$GB300 node using GPT-6.2 Sol (Table 1). We compare KDA against a direct multi-agent baseline where a parent session launches 16 subagents directly on the shared node and manages GPU assignment, task tracking, and checks itself. Both setups finish in about one hour and pass all 16 acceptance checks with comparable geometric-mean speedup. KDA uses **24.9%** fewer output tokens, **76.5%** fewer uncached input tokens, and **25.9%** fewer total tokens. Nearly 40% of the output reduction comes from removing the coordinator parent session. Uncached input drops across all 16 worker sessions because isolated agents never spend context building GPU schedulers, coordinating hardware with peers, or reading cross-agent traffic.

<a id="table-2"></a>**Table 2**: **Inner-loop workflow ablation on NVIDIA B300.** Best accepted speedups within a 24-hour active budget using Claude Opus 5.5 (CuTe DSL, without skills) across five frontier attention tasks. **Bold** and underline mark the best and second-best results in each row.

| **Task** | **/goal** | **Continue** | **Ralph Loop** |
| --- | --- | --- | --- |
| KDAttn forward | 1.65 | 2.19 | **2.47** |
| KDAttn backward | 4.34 | 4.55 | **5.03** |
| GDN2 backward | 6.95 | 6.76 | **6.97** |
| MLA prefill | 1.27 | **1.35** | 1.29 |
| MLA decode | 4.53 | 4.87 | **4.89** |
| **Geomean** | 3.10 | 3.38 | **3.53** |

<a id="table-3"></a>**Table 3**: **Effect of KDA expert skills on four complex GB300 kernels.** Best accepted speedup over each task’s live open-source baseline ($1.00\times$; Section 4.3) within a 12-hour Ralph Loop budget on one GB300 GPU, comparing each model without (*Off*) and with (*On*) our hardware and profiling skills. The $>1\times$ column counts how many of the four tasks surpass the baseline; dashes (—) indicate no accepted submission, and bold marks the stronger result within each pair and in the cross-model best.

| **Model** | **Skills** | **Sol-Attn** | **Qwen4 MoE** | **BLASST** | **VC-Attn** | **Geomean** | $>1\times$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *Proprietary models* |  |  |  |  |  |  |  |
| Claude Opus 5.5 | Off | 1.49 | **2.49** | 1.00 | 1.02 | 1.40 | 3/4 |
| Claude Opus 5.5 | On | **2.50** | 2.40 | **1.03** | **1.05** | **1.60** | **4/4** |
| GPT-6.2 Sol | Off | 1.64 | 2.53 | **0.95** | 0.98 | 1.40 | 2/4 |
| GPT-6.2 Sol | On | **2.49** | **2.59** | 0.93 | **1.02** | **1.57** | **3/4** |
| *Open-weight models* |  |  |  |  |  |  |  |
| Kimi-K3.1 Pro | Off | **1.34** | 1.52 | **0.82** | 0.55 | 0.98 | 2/4 |
| Kimi-K3.1 Pro | On | 1.29 | **1.58** | 0.80 | **0.60** | **1.00** | 2/4 |
| DeepSeek-V4.1-Flash | Off | **1.57** | 1.64 | — | **0.85** | — | **2/4** |
| DeepSeek-V4.1-Flash | On | — | **2.41** | **0.89** | 0.78 | — | 1/4 |
| GLM-5.4 | Off | — | **0.68** | **0.34** | — | — | 0/4 |
| GLM-5.4 | On | — | — | 0.11 | — | — | 0/4 |
| **Best across models** | Off | 1.64 | 2.53 | 1.00 | 1.02 | 1.43 | 3/4 |
| **Best across models** | **On** | **2.50** | **2.59** | **1.03** | **1.05** | **1.63** | **4/4** |

**Inner-loop workflow ablation.**

Table 2 compares three inner workflows on five frontier attention tasks on NVIDIA B300. All runs use Claude Opus 5.5 with CuTe DSL over a 24-hour active budget and no skills, isolating the workflow from skill design. The tasks and open-source baselines match our Rubin study below: KDAttn forward [Kimi Team et al. (2025)](#bib.bib19) against FlashKDA [Chen et al. (2026c)](#bib.bib7), KDAttn and GDN2 backward [Hatamizadeh et al. (2026)](#bib.bib16) against Flash Linear Attention [Yang et al. (2024b)](#bib.bib49) Triton pipelines, and sparse MLA prefill and decode [DeepSeek-AI et al. (2025)](#bib.bib10) against SGLang’s FlashMLA path [Li et al. (2025)](#bib.bib24). We compare `/goal`, which stops once the agent decides the task is done, against Continue and the Ralph Loop from Section 3.2. Under `/goal`, the agent often stops well before the 24-hour budget and reaches a 3.10$\times$ geometric mean. Forcing full budget usage with Continue lifts the geometric mean by **9.0%** to 3.38$\times$. Resetting session context with the Ralph Loop adds another **4.4%** over Continue to reach **3.53$\times$**, a **13.9%** gain over `/goal`, and wins on four of the five tasks. All multi-hour skill and Rubin runs below use the Ralph Loop.

**Expert skills across proprietary and open-weight models.**

Table 3 evaluates our `sm100-hardware` and `kernel-profiling` skills across five proprietary and open-weight models on one GB300 GPU under a uniform 12-hour Ralph Loop budget. We choose four less commonly studied operators spanning sparse attention, low-bit attention, and FP8 routed MoE. Each task reports $T_{\text{baseline}}/T_{\text{candidate}}$ over timed hidden workloads against a strong open-source baseline rerun live on the same GPU: (1) **Sol-Attn** [Li et al. (2026a)](#bib.bib22) against NVlabs/Sana’s public Triton and CuTe DSL SM100 implementation, (2) **Qwen4 FP8 routed MoE** against SGLang’s production FP8 MoE path using `per_token_group_quant_fp8` and FlashInfer’s `trtllm_fp8_block_scale_moe`, (3) **BLASST** [Yuan et al. (2026)](#bib.bib54) against TensorRT-LLM’s CuTe DSL BLASST kernel in FlashInfer 0.7.1, and (4) **MXFP8 VC-Attention** [Li et al. (2026c)](#bib.bib25) against the public Open-VC FP8 implementation. On frontier proprietary models, skills raise the four-task geometric mean by **14.4%** for Claude Opus 5.5, from 1.40$\times$ to 1.60$\times$, and by **12.3%** for GPT-6.2 Sol, from 1.40$\times$ to 1.57$\times$. Across all five models, enabling skills yields the fastest kernel on every task and lifts the cross-model peak geometric mean by **13.5%**, from 1.43$\times$ to 1.63$\times$.

Open-weight models already show real kernel-writing ability on select operators: with skills, DeepSeek-V4.1-Flash improves by **47.0%** on Qwen4 MoE to 2.41$\times$, and Kimi-K3.1 Pro reaches a 1.00$\times$ geometric mean. Overall, however, open-weight models remain noticeably weaker than frontier proprietary models. On harder tasks such as BLASST and VC-Attn, and across all four tasks for GLM-5.4, they often fall below the baseline or fail to produce a valid kernel. Skills therefore help open-weight models only partially today, and we look forward to stronger open-weight models that can make full use of expert skills.

<a id="table-4"></a>**Table 4**: **Concise curated skills versus adding full vendor manuals** on four GB300 kernels (GPT-6.2 Sol, 12-hour budget). We compare our two curated skills, `sm100-hardware` and `kernel-profiling` (**Skills**), against also mounting the full CUDA Programming Guide v13.2 and PTX ISA Manual v9.2 (**+Docs**). Right of the divider: failed numerical/consistency GPU jobs (**Fails**) and newly added inline PTX blocks across submissions (**PTX**), reported as Skills $\to$ +Docs. The bottom row reports geometric-mean speedup and totals.

| **Task** | **Skills** (**Speedup**) | **+Docs** (**Speedup**) | $\Delta$ (**Speedup**) | **Fails** (**Debug & PTX**) | **PTX** (**Debug & PTX**) |
| --- | --- | --- | --- | --- | --- |
| Sol-Attn | **2.49** | 2.02 | $-$18.9% | $3\,{\to}\,14$ | $12\,{\to}\,28$ |
| Qwen4 MoE | **2.59** | 2.42 | $-$6.6% | $0\,{\to}\,4$ | $40\,{\to}\,37$ |
| BLASST | **0.93** | 0.87 | $-$6.8% | $6\,{\to}\,5$ | $24\,{\to}\,30$ |
| VC-Attn | **1.02** | 1.00 | $-$2.3% | $3\,{\to}\,9$ | $16\,{\to}\,23$ |
| **Overall** | **1.57** | 1.43 | $-$**8.9%** | **12$\,{\to}\,$32** | **92$\,{\to}\,$118** |

**Concise skills versus full CUDA and PTX manuals.**

To test whether keeping skills concise matters, Table 4 compares GPT-6.2 Sol under the same 12-hour GB300 protocol with only our two skills against also mounting the complete NVIDIA CUDA Programming Guide v13.2 and PTX ISA Manual v9.2 in the workspace, adding 1,550 pages of read-only PDF and searchable text. Adding the full manuals hurts performance on all four tasks and drops the geometric mean by **8.9%**, from 1.57$\times$ to 1.43$\times$. This erases most of the gain over the 1.40$\times$ no-skill baseline in Table 3.

In the session and judge logs, agents queried the PTX manual 789 times compared to 28 times for the CUDA guide, and newly added inline `asm` blocks in submitted code rose by **28.3%**, from 92 to 118. Numerical and consistency failures nearly tripled from 12 to 32, and failed GPU runtime rose by **179.5%** from 14.3 to 39.9 min. As a result, runs with the manuals already trailed within the first two hours, at 1.21$\times$ versus 1.38$\times$. The full PTX manual thus steers agents into premature low-level PTX tuning and debugging instead of high-level kernel design, showing why concise skills matter.

<a id="table-5"></a>**Table 5**: **Hardware knowledge on next-generation NVIDIA Rubin GPUs.** Final accepted speedups across five frontier attention kernels using Claude Opus 5.5 with identical profiling tools, replacing Blackwell hardware knowledge with Rubin hardware knowledge.

| **Task** | **Blackwell** (**Hardware knowledge**) | **Rubin** (**Hardware knowledge**) | $\Delta$ |
| --- | --- | --- | --- |
| KDAttn forward | 2.66 | **3.40** | $+27.8\%$ |
| KDAttn backward | 5.49 | **5.84** | $+6.4\%$ |
| GDN2 backward | **7.23** | 6.95 | $-3.9\%$ |
| MLA prefill | 1.47 | **1.54** | $+4.8\%$ |
| MLA decode | 5.03 | **5.07** | $+0.8\%$ |
| **Geomean** | 3.79 | **4.04** | $+$**6.7%** |

**Transfer to next-generation Rubin GPUs.**

Finally, Table 5 tests generation-specific hardware skills on next-generation NVIDIA Rubin GPUs. We evaluate Claude Opus 5.5 on the same five attention kernels and baselines as Table 2 using the Ralph Loop and identical profiling tools. Only the hardware skill changes, from Blackwell to Rubin; full per-stage budgets are listed in Appendix D. Rubin hardware knowledge improves four of the five kernels and raises the five-task geometric mean by **6.7%**, from 3.79$\times$ to **4.04$\times$**. Maintaining one hardware skill per GPU generation lets KDA transfer cleanly to new architectures.

## 5 Conclusion

We presented KDA, a system for inference-side recursive self-improvement where tokens write faster kernels and faster kernels produce more tokens. KDA pairs executable task contracts with isolated containers, shared GPU scheduling, and a multi-stage judge. It automates outer *Engine$\to$Kernel* and *Kernel$\to$Engine* handoffs alongside inner workflows such as the Ralph Loop on Humanize, and packages hardware and profiling expertise into concise skills that transfer across GPU generations. Together, they led to competition wins, end-to-end serving speedups, and 53 merged open-source PRs.

Two open challenges remain. First, because agents write kernels far faster than engineers can audit them, building faithful task contracts, workloads, and automated judges is now the main bottleneck and deserves as much focus as generation itself. Second, while expert skills raise the ceiling of frontier models, open-weight models still lack the reliability to use them consistently on complex kernels. We hope future open-weight models close this gap for recursive self-improvement.

## References

<a id="bib.bib1"></a>Agent Skills. Agent Skills Specification, 2026. URL [https://agentskills.io/specification](https://agentskills.io/specification).

<a id="bib.bib2"></a>Betts, A., Chong, N., Donaldson, A. F., Qadeer, S., and Thomson, P. GPUVerify: A Verifier for GPU Kernels. In *Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications (OOPSLA)*, pp. 113–132, 2012. doi: 10.1145/2384616.2384625.

<a id="bib.bib3"></a>Cao, S., Mao, Z., Gonzalez, J. E., and Stoica, I. K-Search: LLM Kernel Generation via Co-Evolving Intrinsic World Model, 2026. URL [https://arxiv.org/abs/2602.19128](https://arxiv.org/abs/2602.19128).

<a id="bib.bib4"></a>Chen, S., Hou, R., Wu, S., Sun, Y., Cao, J., Zhang, Y., Shao, S., Qiu, J., Lu, Z., and Zhang, Q. Beyond Scaling: Self-Evolving LLM Agents for Hardware Kernel Optimization via an Experience-Driven Workflow and Experience Graph Memory, 2026a. URL [https://arxiv.org/abs/2608.25570](https://arxiv.org/abs/2608.25570).

<a id="bib.bib5"></a>Chen, T., Moreau, T., Jiang, Z., Zheng, L., Yan, E., Shen, H., Cowan, M., Wang, L., Hu, Y., Ceze, L., Guestrin, C., and Krishnamurthy, A. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. In *13th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, pp. 578–594, 2018.

<a id="bib.bib6"></a>Chen, T., Ye, Z., Xu, B., Ye, Z., Liu, T., Hassani, A., Chen, T., Kerr, A., Wu, H., Agarwalla, V., Zhou, F., Li, S., Xu, Y., Chen, Y.-J., Chen, H., Kane, A., Krashinsky, R., Liu, M.-Y., Grover, V., Ceze, L., Bringmann, R., Tran, J., Liu, W., Xie, F., Lightstone, M., and Shi, H. AVO: Agentic Variation Operators for Autonomous Evolutionary Search. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2026b.

<a id="bib.bib7"></a>Chen, Y., Li, Z., Wang, Y., and Wei, M. FlashKDA: Flash Kimi Delta Attention. GitHub repository, 2026c. URL [https://github.com/MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA). Accessed 2026-10.

<a id="bib.bib8"></a>Dai, W., Wu, H., Yu, Q., Gao, H., Li, J., Jiang, C., Lou, W., Song, Y., Yu, H., Chen, J., Ma, W.-Y., Zhang, Y.-Q., Liu, J., Wang, M., Liu, X., and Zhou, H. CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation, 2026. URL [https://arxiv.org/abs/2602.24286](https://arxiv.org/abs/2602.24286).

<a id="bib.bib9"></a>Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Ré, C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 35, pp. 16344–16359, 2022.

<a id="bib.bib10"></a>DeepSeek-AI, Liu, A., Mei, A., Lin, B., Xue, B., Wang, B., Xu, B., Wu, B., Zhang, B., Lin, C., Dong, C., Lu, C., Zhao, C., Deng, C., Xu, C., Ruan, C., Dai, D., Guo, D., Yang, D., Chen, D., Li, E., Zhou, F., Lin, F., Dai, F., Hao, G., Chen, G., Li, G., Zhang, H., Xu, H., Li, H., Liang, H., Wei, H., Zhang, H., Luo, H., Ji, H., Ding, H., Tang, H., Cao, H., Gao, H., Qu, H., Zeng, H., Huang, J., Li, J., Xu, J., Hu, J., Chen, J., Xiang, J., Yuan, J., Cheng, J., Zhu, J., Ran, J., Jiang, J., Qiu, J., Li, J., Song, J., Dong, K., Gao, K., Guan, K., Huang, K., Zhou, K., Huang, K., Yu, K., Wang, L., Zhang, L., Wang, L., Zhao, L., Yin, L., Guo, L., Luo, L., Ma, L., Wang, L., Zhang, L., Di, M. S., Xu, M. Y., Zhang, M., Zhang, M., Tang, M., Zhou, M., Huang, P., Cong, P., Wang, P., Wang, Q., Zhu, Q., Li, Q., Chen, Q., Du, Q., Xu, R., Ge, R., Zhang, R., Pan, R., Wang, R., Yin, R., Xu, R., Shen, R., Zhang, R., Liu, S. H., Lu, S., Zhou, S., Chen, S., Cai, S., Chen, S., Hu, S., Liu, S., Hu, S., Ma, S., Wang, S., Yu, S., Zhou, S., Pan, S., Zhou, S., Ni, T., Yun, T., Pei, T., Ye, T., Yue, T., Zeng, W., Liu, W., Liang, W., Pang, W., Luo, W., Gao, W., Zhang, W., Gao, X., Wang, X., Bi, X., Liu, X., Wang, X., Chen, X., Zhang, X., Nie, X., Cheng, X., Liu, X., Xie, X., Liu, X., Yu, X., Li, X., Yang, X., Li, X., Chen, X., Su, X., Pan, X., Lin, X., Fu, X., Wang, Y. Q., Zhang, Y., Xu, Y., Ma, Y., Li, Y., Li, Y., Zhao, Y., Sun, Y., Wang, Y., Qian, Y., Yu, Y., Zhang, Y., Ding, Y., Shi, Y., Xiong, Y., He, Y., Zhou, Y., Zhong, Y., Piao, Y., Wang, Y., Chen, Y., Tan, Y., Wei, Y., Ma, Y., Liu, Y., Yang, Y., Guo, Y., Wu, Y., Wu, Y., Cheng, Y., Ou, Y., Xu, Y., Wang, Y., Gong, Y., Wu, Y., Zou, Y., Li, Y., Xiong, Y., Luo, Y., You, Y., Liu, Y., Zhou, Y., Wu, Z. F., Ren, Z. Z., Zhao, Z., Ren, Z., Sha, Z., Fu, Z., Xu, Z., Xie, Z., Zhang, Z., Hao, Z., Gou, Z., Ma, Z., Yan, Z., Shao, Z., Huang, Z., Wu, Z., Li, Z., Zhang, Z., Xu, Z., Wang, Z., Gu, Z., Zhu, Z., Li, Z., Zhang, Z., Xie, Z., Gao, Z., Pan, Z., Yao, Z., Feng, B., Li, H., Cai, J. L., Ni, J., Xu, L., Li, M., Tian, N., Chen, R. J., Jin, R. L., Li, S. S., Zhou, S., Sun, T., Li, X. Q., Jin, X., Shen, X., Chen, X., Song, X., Zhou, X., Zhu, Y. X., Huang, Y., Li, Y., Zheng, Y., Zhu, Y., Ma, Y., Huang, Z., Xu, Z., Zhang, Z., Ji, D., Liang, J., Guo, J., Chen, J., Xia, L., Wang, M., Li, M., Zhang, P., Chen, R., Sun, S., Wu, S., Ye, S., Wang, T., Xiao, W. L., An, W., Wang, X., Sun, X., Wang, X., Tang, Y., Zha, Y., Zhang, Z., Ju, Z., Zhang, Z., and Qu, Z. DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models. *arXiv preprint arXiv:2512.02556*, 2025. URL [https://arxiv.org/abs/2512.02556](https://arxiv.org/abs/2512.02556).

<a id="bib.bib11"></a>Du, M., Luu, A. T., Huang, D., and Ng, S.-K. Measuring the Checker: Mutation Analysis for GPU-Kernel Benchmark Oracles. In *International Conference on Learning Representations (ICLR)*, 2027.

<a id="bib.bib12"></a>Farahbakhsh, M., Sela, I., Doudi, F., Kunde, V. T., Narayanan, K., Chamberland, J.-F., and Kalathil, D. AgentDiscover: Autonomous Discovery with Minimal Search Scaffolding, 2026. URL [https://arxiv.org/abs/2610.05334](https://arxiv.org/abs/2610.05334).

<a id="bib.bib13"></a>FlashInfer Contest Organizers. FlashInfer AI Kernel Generation Contest, 2026. URL [https://mlsys26.flashinfer.ai/](https://mlsys26.flashinfer.ai/).

<a id="bib.bib14"></a>Gai, J., Zhang, S., Bostrom, K., Huang, J., Patil, V., Fang, H., Wang, B., Rangwala, H., and Karypis, G. Optimizing CUDA like a Human: Micro-Profiling Tools as Expert Surrogates for LLM-Based GPU Kernel Optimization, 2026. URL [https://arxiv.org/abs/2606.26453](https://arxiv.org/abs/2606.26453).

<a id="bib.bib15"></a>GPU MODE. GPU MODE Leaderboards, 2026. URL [https://www.gpumode.com/home](https://www.gpumode.com/home). Homepage snapshot accessed October 29, 2026; 42 distinct problem leaderboards.

<a id="bib.bib16"></a>Hatamizadeh, A., Choi, Y., and Kautz, J. Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2026.

<a id="bib.bib17"></a>Humanfia. Humanize: The Agent Flow System for Token Maxxing. GitHub repository, 2026. URL [https://github.com/humanfia/humanize](https://github.com/humanfia/humanize). Accessed 2026-10.

<a id="bib.bib18"></a>Huntley, G. Ralph Wiggum as a “software engineer”. Blog post, July 2025. URL [https://ghuntley.com/ralph/](https://ghuntley.com/ralph/). Accessed 2026-10.

<a id="bib.bib19"></a>Kimi Team, Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., Li, W., Lu, E., Liu, W., Chen, Y., Xu, W., Yu, L., Wang, Y., Fan, Y., Zhong, L., Yuan, E., Zhang, D., Zhang, Y., Liu, T. Y., Wang, H., Fang, S., He, W., Liu, S., Li, Y., Su, J., Qiu, J., Pang, B., Yan, J., Jiang, Z., Huang, W., Yin, B., You, J., Wei, C., Wang, Z., Hong, C., Chen, Y., Chen, G., Wang, Y., Zheng, H., Wang, F., Liu, Y., Dong, M., Zhang, Z., Pan, S., Wu, W., Wu, Y., Guan, L., Tao, J., Fu, G., Xu, X., Wang, Y., Lai, G., Wu, Y., Zhou, X., Yang, Z., and Du, Y. Kimi Linear: An Expressive, Efficient Attention Architecture. *arXiv preprint arXiv:2510.26692*, 2025. URL [https://arxiv.org/abs/2510.26692](https://arxiv.org/abs/2510.26692).

<a id="bib.bib20"></a>Kundu, J., Stoffelen, B., Wang, K., Vrancx, P., and Denoyer, L. KernelArc: A Multi-Agent Framework for GPU Kernel Optimization, 2026. URL [https://arxiv.org/abs/2608.17071](https://arxiv.org/abs/2608.17071).

<a id="bib.bib21"></a>Lange, R. T., Sun, Q., Prasad, A., Faldor, M., Tang, Y., and Ha, D. Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization, 2025. URL [https://arxiv.org/abs/2509.14279](https://arxiv.org/abs/2509.14279).

<a id="bib.bib22"></a>Li, H., Li, Y., Chen, J., Ye, T., Liu, H., Yu, J., Wang, D., Zhang, R., Xie, Z., Xie, E., and Han, S. Sol-Attn: Accelerating Video Generation Inference via On-the-Fly Attention Sparsification, 2026a. URL [https://arxiv.org/abs/2607.24027](https://arxiv.org/abs/2607.24027).

<a id="bib.bib23"></a>Li, H., Shao, S., Zhong, W., Zhou, Z., Bai, L., Xiong, H., and Xie, Z. PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2026b.

<a id="bib.bib24"></a>Li, J., Liu, S., Sun, Y., and Zheng, Y. FlashMLA: Efficient Multi-head Latent Attention Kernels. GitHub repository, 2025. URL [https://github.com/deepseek-ai/FlashMLA](https://github.com/deepseek-ai/FlashMLA). Accessed 2026-10.

<a id="bib.bib25"></a>Li, X., Zou, D., Zhang, S., Chen, J., Xi, H., Zhang, L., Zhu, J.-Y., Han, S., Zhang, Z., Lin, Y., and Li, M. VC-Attention: Value Smoothing and Softmax Casting for Low-bit Attention, 2026c. URL [https://arxiv.org/abs/2609.15810](https://arxiv.org/abs/2609.15810).

<a id="bib.bib26"></a>Lin, E., Modi, S., Hari, S. K. S., Huang, Q., Ye, Z., Qin, N., Zhou, F., Zhang, Y., Wang, J., Damani, S., Peri, D., Xie, O., Kane, A., Maor, M., Behar, M., Cao, T., Mehta, R., Singh, V., Mailthody, V. S., Chen, T., Ye, Z., Chen, H., Chen, T., Grover, V., Chen, W., Liu, W., Chung, E., Ceze, L., Bringmann, R., Zeller, C., Lightstone, M., Kozyrakis, C., and Shi, H. SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2026.

<a id="bib.bib27"></a>Liu, S., Zhu, L., Zhang, Z., Zou, D., Zhang, Z., Li, C., Bian, S., Han, S., and Nowatzki, T. Humanize: Judgement Engineering for Agentic Coding, 2026. URL [https://arxiv.org/abs/2610.08900](https://arxiv.org/abs/2610.08900).

<a id="bib.bib28"></a>MLC Community. KCoral: Lightweight Benchmark Server for Agentic GPU Programming. MLC AI Blog, October, 2026. URL [https://blog.mlc.ai/2026/10/05/kcoral-lightweight-benchmark-server-for-agentic-gpu-programming](https://blog.mlc.ai/2026/10/05/kcoral-lightweight-benchmark-server-for-agentic-gpu-programming).

<a id="bib.bib29"></a>NVIDIA Corporation. CuTe DSL Overview, NVIDIA CUTLASS Documentation (v4.7.0). [https://docs.nvidia.com/cutlass/4.7.0/media/docs/pythonDSL/overview.html](https://docs.nvidia.com/cutlass/4.7.0/media/docs/pythonDSL/overview.html), 2026a. Accessed 2026-10.

<a id="bib.bib30"></a>NVIDIA Corporation. cuFFT Library User’s Guide, 2026b. URL [https://docs.nvidia.com/cuda/cufft/index.html](https://docs.nvidia.com/cuda/cufft/index.html).

<a id="bib.bib31"></a>Oliaro, G., Lee, J., Fu, Y., Su, Z., Lu, O., Vennam, S., Jiang, M., Wang, J., Zhang, H., Jia, Z., and Rajbhandari, S. FastKernels: Benchmarking GPU Kernel Generation in Production, 2026. URL [https://arxiv.org/abs/2605.23215](https://arxiv.org/abs/2605.23215).

<a id="bib.bib32"></a>Open Kernel Challenge Organizers. Muse Spark Open Kernel Challenge, 2026. URL [https://openkernelchallenge.dev/](https://openkernelchallenge.dev/).

<a id="bib.bib33"></a>Ouyang, A., Guo, S., Arora, S., Zhang, A. L., Hu, W., Ré, C., and Mirhoseini, A. KernelBench: Can LLMs Write Efficient GPU Kernels? In *Proceedings of the 42nd International Conference on Machine Learning (ICML)*, volume 267 of *Proceedings of Machine Learning Research*, pp. 47356–47415, 2025.

<a id="bib.bib34"></a>Ozaki, K., Uchino, Y., and Imamura, T. Ozaki Scheme II: A GEMM-oriented Emulation of Floating-point Matrix Multiplication Using an Integer Modular Technique. *The International Journal of High Performance Computing Applications*, 2026. doi: 10.1177/10943420261467787.

<a id="bib.bib35"></a>Poddar, A., Prasad, S., Samanta, A., Chakraborty, S., Goyal, V., and Rathaur, R. S. KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization, 2026. URL [https://arxiv.org/abs/2609.30059](https://arxiv.org/abs/2609.30059).

<a id="bib.bib36"></a>RIKEN Center for Computational Science. GEMMul8 (GEMMulate): GEMM Emulation and Its Extension to BLAS-like Matrix Operations Using INT8/FP8 Matrix Engines Based on the Ozaki Scheme II. GitHub repository, 2026. URL [https://github.com/RIKEN-RCCS/GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8).

<a id="bib.bib37"></a>SemiAnalysis. CC Traces — Weka, With Subagents, v7 only (Jun 21 2026). Hugging Face dataset `semianalysisai/cc-traces-weka-062126` (AgentX v1.0), 2026. URL [https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126). Revision 23f152f6, accessed 2026-10.

<a id="bib.bib38"></a>Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pp. 68658–68685, 2024.

<a id="bib.bib39"></a>Shah, R. and Shrestha, R. A Contract-Grade Verifier for LLM-Generated GPU Kernels, and a Native Blackwell Backward for the Gated-Linear-Recurrence Family, 2026. URL [https://arxiv.org/abs/2608.12700](https://arxiv.org/abs/2608.12700).

<a id="bib.bib40"></a>Sharma, R., Bauer, M., and Aiken, A. Verification of Producer-Consumer Synchronization in GPU Programs. In *Proceedings of the ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)*, pp. 88–98, 2015. doi: 10.1145/2737924.2737962. URL [https://legion.stanford.edu/pdfs/weft.pdf](https://legion.stanford.edu/pdfs/weft.pdf).

<a id="bib.bib41"></a>Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., and Yao, S. Reflexion: Language Agents with Verbal Reinforcement Learning. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 36, pp. 8634–8652, 2023.

<a id="bib.bib42"></a>Shui, Y., Ma, C., Xu, H., Wen, S., and Wang, Y. Harness Engineering for LLM-Driven GPU Kernel Generation, 2026. URL [https://arxiv.org/abs/2607.17979](https://arxiv.org/abs/2607.17979).

<a id="bib.bib43"></a>Sun, Q., Han, J., Li, T., Tang, Z., Chen, S., Yang, F., Liu, A., Liu, X., and Liu, Y. KernelClaw: A Multi-Agent Framework for GPU Kernel Optimization with Dual-Memory Mechanisms. *Pattern Recognition*, 2026.

<a id="bib.bib44"></a>Tillet, P., Kung, H. T., and Cox, D. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. In *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)*, pp. 10–19, 2019. doi: 10.1145/3315508.3329973.

<a id="bib.bib45"></a>Wang, L., Cheng, Y., Shi, Y., Mo, Z., Tang, Z., Xie, W., Wu, T., Ma, L., Xia, Y., Xue, J., Yang, F., and Yang, Z. TileLang: Bridge Programmability and Performance in Modern Neural Kernels. In *International Conference on Learning Representations (ICLR)*, 2026. URL [https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2026/hash/76fb92288bf90360c527efb0d1c2aba6-Abstract-Conference.html).

<a id="bib.bib46"></a>Wu, M., Vennam, S., Mell, S., Zhou, Z., Kadam, A., Cheng, X., Costa, F., Aiken, A., Padon, O., and Jia, Z. SentryWard: Formal Verification of Warp-Specialized GPU Kernels, 2026. URL [https://arxiv.org/abs/2611.33817](https://arxiv.org/abs/2611.33817).

<a id="bib.bib47"></a>Xing, S., Zhai, Y., Jiang, A., Dong, Y., Wu, Y., Ye, Z., Ruan, C. F., Huang, Y., Zhang, Y., Yin, L., Bayyapu, A., Ceze, L., and Chen, T. FlashInfer-Bench: Building the Virtuous Cycle for AI-driven LLM Systems. In *Proceedings of Machine Learning and Systems (MLSys)*, volume 8, pp. 2016–2064, 2026.

<a id="bib.bib48"></a>Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., and Press, O. SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pp. 50528–50652, 2024a.

<a id="bib.bib49"></a>Yang, S., Zhang, Y., and Li, Z. FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism. GitHub repository, 2024b. URL [https://github.com/fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention). Accessed 2026-10.

<a id="bib.bib50"></a>Yang, S., Kautz, J., and Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with Delta Rule. In *International Conference on Learning Representations (ICLR)*, 2025.

<a id="bib.bib51"></a>Yang, S., Xi, H., Zhao, Y., Mang, Q., Wang, Z., Sun, S., Keutzer, K., Gonzalez, J. E., Han, S., Xu, C., and Stoica, I. FlashLib: Bringing Flash Magic to Classical Machine Learning Operators, 2026. URL [https://flashml-org.github.io/](https://flashml-org.github.io/).

<a id="bib.bib52"></a>Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., and Ceze, L. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving. In *Proceedings of Machine Learning and Systems (MLSys)*, volume 7, 2025.

<a id="bib.bib53"></a>Ye, Z., Huang, Y., Jin, H., Hou, B., Shao, J., Yu, Z., Chen, J., Cowan, M., Cao, S., Xing, S., Chen, H., Grover, V., Chen, T., and Ceze, L. CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution, 2026. URL [https://arxiv.org/abs/2608.12629](https://arxiv.org/abs/2608.12629).

<a id="bib.bib54"></a>Yuan, J., Shinn, C., Xu, K., Cui, J., Klimiashvili, G., Xiao, G., Zheng, P., Li, B., Zhou, Y., Ye, Z., You, W., Zheng, T., Brown, D., Wang, P., Höhnerbach, M., Cai, R., Demouth, J., Owens, J. D., Hu, X., Han, S., Liu, T., and Mao, H. BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding. In *Proceedings of Machine Learning and Systems (MLSys)*, volume 8, pp. 843–859, 2026.

<a id="bib.bib55"></a>Zeng, H., Yang, P., Chen, Y., Ju, F., and Wei, X. LLM4LLM: Bridging Kernel Benchmarks and Real Deployment via Closed-Loop Agentic Optimization. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 19891–19902, 2026.

<a id="bib.bib56"></a>Zhang, Y., Yu, P., Wang, J., Fan, M. X., Reed, J., Mirhoseini, A., and Su, W. KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?, 2026. URL [https://arxiv.org/abs/2607.16241](https://arxiv.org/abs/2607.16241).

<a id="bib.bib57"></a>Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C. H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J. E., and Stoica, I. Ansor: Generating High-Performance Tensor Programs for Deep Learning. In *14th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, pp. 863–879, 2020.

<a id="bib.bib58"></a>Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient Execution of Structured Language Model Programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pp. 62557–62583, 2024.

## Appendix A Merged Open-Source Pull Requests

Below is the complete list of 53 pull requests developed with KDA and merged into four open-source repositories.

**SGLang (43).**

[#27392](https://github.com/sgl-project/sglang/pull/27392), [#27401](https://github.com/sgl-project/sglang/pull/27401), [#27524](https://github.com/sgl-project/sglang/pull/27524), [#28744](https://github.com/sgl-project/sglang/pull/28744), [#29252](https://github.com/sgl-project/sglang/pull/29252), [#29253](https://github.com/sgl-project/sglang/pull/29253), [#29266](https://github.com/sgl-project/sglang/pull/29266), [#29281](https://github.com/sgl-project/sglang/pull/29281), [#29361](https://github.com/sgl-project/sglang/pull/29361), [#29664](https://github.com/sgl-project/sglang/pull/29664), [#29708](https://github.com/sgl-project/sglang/pull/29708), [#32045](https://github.com/sgl-project/sglang/pull/32045), [#32072](https://github.com/sgl-project/sglang/pull/32072), [#33453](https://github.com/sgl-project/sglang/pull/33453), [#36845](https://github.com/sgl-project/sglang/pull/36845), [#36865](https://github.com/sgl-project/sglang/pull/36865), [#37158](https://github.com/sgl-project/sglang/pull/37158), [#37159](https://github.com/sgl-project/sglang/pull/37159), [#37162](https://github.com/sgl-project/sglang/pull/37162), [#37385](https://github.com/sgl-project/sglang/pull/37385), [#37500](https://github.com/sgl-project/sglang/pull/37500), [#37910](https://github.com/sgl-project/sglang/pull/37910), [#38082](https://github.com/sgl-project/sglang/pull/38082), [#38396](https://github.com/sgl-project/sglang/pull/38396), [#38533](https://github.com/sgl-project/sglang/pull/38533), [#40425](https://github.com/sgl-project/sglang/pull/40425), [#41305](https://github.com/sgl-project/sglang/pull/41305), [#41459](https://github.com/sgl-project/sglang/pull/41459), [#42706](https://github.com/sgl-project/sglang/pull/42706), [#43667](https://github.com/sgl-project/sglang/pull/43667), [#45112](https://github.com/sgl-project/sglang/pull/45112), [#45277](https://github.com/sgl-project/sglang/pull/45277), [#45359](https://github.com/sgl-project/sglang/pull/45359), [#45389](https://github.com/sgl-project/sglang/pull/45389), [#45422](https://github.com/sgl-project/sglang/pull/45422), [#45429](https://github.com/sgl-project/sglang/pull/45429), [#45508](https://github.com/sgl-project/sglang/pull/45508), [#45637](https://github.com/sgl-project/sglang/pull/45637), [#45710](https://github.com/sgl-project/sglang/pull/45710), [#45713](https://github.com/sgl-project/sglang/pull/45713), [#47292](https://github.com/sgl-project/sglang/pull/47292), [#52182](https://github.com/sgl-project/sglang/pull/52182), [#52465](https://github.com/sgl-project/sglang/pull/52465).

**FlashInfer (5).**

[#3858](https://github.com/flashinfer-ai/flashinfer/pull/3858), [#5612](https://github.com/flashinfer-ai/flashinfer/pull/5612), [#5613](https://github.com/flashinfer-ai/flashinfer/pull/5613), [#5665](https://github.com/flashinfer-ai/flashinfer/pull/5665), [#9247](https://github.com/flashinfer-ai/flashinfer/pull/9247).

**Megatron-LM (4).**

[#7754](https://github.com/NVIDIA/Megatron-LM/pull/7754), [#7844](https://github.com/NVIDIA/Megatron-LM/pull/7844), [#8296](https://github.com/NVIDIA/Megatron-LM/pull/8296), [#8320](https://github.com/NVIDIA/Megatron-LM/pull/8320).

**cuDNN Frontend (1).**

[#861](https://github.com/NVIDIA/cudnn-frontend/pull/861).

## Appendix B Inside KDA’s Kernel-Level Skills

Each kernel-level skill in KDA pairs a short `SKILL.md` guide with focused reference notes and measurement scripts. Full skill files for agent use are released in our repository; below we summarize the core ideas behind the two skills ablated in Section 4.3.

### B.1 Kernel Profiling Methodology (kernel-profiling)

Based on production GPU tuning practice, `kernel-profiling` replaces trial-and-error edits with four rules:

1. **Plan the pipeline and cycle budget first.** Compute-bound loops such as attention and MoE depend on cycles per iteration, whereas short memory- or launch-bound kernels depend mainly on fusion and launch configuration. For compute-bound kernels, agents design pipeline stages, warp roles, and a per-iteration cycle budget before coding, then track both cycle counts and wall-clock time under power caps.
2. **Locate the critical path with stall injection.** Rather than guessing which warp role or stage limits throughput, agents inject a parameterized spin delay and measure how kernel cycles respond. A stage on the critical path scales runtime roughly one-for-one with added delay, while off-path stages absorb delay until their slack runs out.
3. **Measure overlap and timing under realistic conditions.** Agents test hardware overlap by timing components alone and together on one SM to spot hidden issue-slot or memory contention. All timing uses interleaved CUDA-graph replay with realistic random inputs and consistent SM clocks. This avoids artifacts from zero-filled compression and warm-cache bias.
4. **Anchor targets to measured hardware bounds.** Optimization targets come from measured microbenchmark peaks rather than datasheet specs or the current kernel’s instruction count. Tuning stops once performance nears the measured ceiling or remaining cycles are traced to unavoidable hardware costs.

### B.2 Hardware Knowledge Skills (sm100-hardware)

Built from agent kernel-development logs and targeted microbenchmark probes, each hardware skill records measured architectural limits and programming contracts for one GPU generation. For Blackwell, `sm100-hardware` covers three areas:

- **Throughput and clock limits**: SM counts, power caps, and measured FP4, FP8, BF16, INT8, and `exp2` ceilings across B200, GB200, B300, and GB300.
- **Memory and tensor contracts**: HBM and TMA transfer ceilings, `tcgen05` MMA costs by operand placement, tensor-memory and shared-memory layouts, and epilogue staging.
- **Synchronization and pitfalls**: cluster synchronization rules, known compiler or instruction pitfalls, and probe scripts to verify latency directly on the target GPU.

Separate guides follow the same template for Hopper (`sm90`) and next-generation Rubin GPUs.

## Appendix C Muse Spark Serving Notes and Engine-Level Skills

Figure 7 shows the eight-day public-leaderboard trajectory of our first-place Muse Spark Open Kernel Challenge serving entry on 8$\times$H200 GPUs running an 816B MoE model under TP8 and EP8. Across the campaign, parallel agents ran 654 top-level sessions and produced 2,022 git commits guided by 521 human messages. Throughput rose from 3.42$\times$ on the initial integrated build to 4.12$\times$ on the public evaluation set, and reached a **4.42$\times$** median across three private held-out reruns. In a post-contest extension that removed the 400 KB patch limit and adapted memory management for full AgentX traces, 48-user throughput rose from 6.1K to 29.7K tok/s/GPU and p90 inter-token latency fell from 48.0 to 13.8 ms.

<a id="figure-7"></a>![Eight-day optimization trajectory on Muse Spark 816B MoE across 8$\times$H200 GPUs (654 sessions, 2,022 commits, 521 human messages), measuring throughput over ](https://arxiv.org/html/2612.38337v1/muse-spark-trajectory-fig.png)

**Figure 7**: **Eight-day optimization trajectory on Muse Spark 816B MoE** across 8$\times$H200 GPUs (654 sessions, 2,022 commits, 521 human messages), measuring throughput over stock SGLang on the official public evaluation set. On the organizers’ private held-out reruns, our final entry reached a median speedup of **4.42$\times$**, placing 1st among more than 2,000 participants.

We turned three recurring pitfalls from Muse Spark into four reusable engine-level skills (Table 6) that support our *Engine$\to$Kernel* and *Kernel$\to$Engine* workflows on B300 and RTX 5090 deployments:

- **Respect power caps over extra overlap.** Under H200’s 700 W board cap, extra side streams that helped on single-GPU tests gave zero or negative gain inside the full engine. Cutting redundant work and balancing per-batch MoE skew with dynamic guest experts lowered busiest-rank load from 1.064 to 1.008 and added 4.2–7.2% throughput across diverse corpora. By contrast, static learned placement overfit homogeneous code traces and dropped from 2.3–4.5% to 0–1.7% on mixed traffic.
- **Watch for cold-start stalls.** Agents dismissed inference-time JIT compilation and cuBLASLt lazy loading seven times as under 0.4% impact because warmed-up local runs hid first-pass pauses. In reality, official first-request throughput fell to 64.8 tok/s versus 253 tok/s locally, and single Triton compiles stalled all eight GPUs for 180 ms. Enforcing a zero-compile, zero-lazy-load rule after server startup cut inference-time compiles from 13–18 to 0 and reduced cuBLASLt stalls from 14.2 s to 0.16 s.
- **Bound kernels by hardware limits, not prior code.** Agents declared the Hopper W4A16 MoE kernel at its limit at 81–88% of hardware throughput by comparing against their own implementation. Redirecting search toward measured physical ceilings pushed end-to-end throughput past 4$\times$ in a single day to 4.05$\times$.

<a id="table-6"></a>**Table 6**: **Engine-level skills curated from Muse Spark.**

| **Skill** | **Core measured guidance** |
| --- | --- |
| `engine-design` | Power-cap energy vs. overlap, per-batch MoE balance, spec-decode, small-kernel chains. |
| `engine-profiling` | Multi-GPU step/TTFT splits, slowest-rank waits, cold vs. warm first-request, A/B hygiene. |
| `engine-checklist` | Zero post-ready JIT/lazy-load invariants, lossless logit/sampling audits, KV checks. |
| `kernel-task-contract` | Engine-to-kernel packaging: binding rules, tolerances, and safe deployment constants. |

## Appendix D Benchmark Breakdowns and Evaluation Baselines

This appendix lists the reference baselines and per-task results behind Section 4. All geometric means and percentage changes are computed from unrounded measurements.

### D.1 Scientific Computing and Classical ML

Table 7 reports the eight task variants evaluated across 99 task–workload pairs on NVIDIA B300 and RTX 5090 GPUs. Each workload is timed via CUPTI over CUDA-graph replay with a cold L2 cache across three baseline–candidate–baseline trials. We report the per-task geometric mean of median baseline latency divided by median candidate latency. For 3D FFT, the baseline is cuFFT [NVIDIA Corporation (2026b)](#bib.bib30) out-of-place 3D plans across eight grids from $32^{3}$ to $256^{3}$. For k-NN, IVF-PQ, and k-means, we compare against FlashLib 0.4.0 [Yang et al. (2026)](#bib.bib51) Triton backends and keep the lower per-workload speedup across CUDA and Triton `ptxas` builds. For FP64 GEMM emulation, the baseline is GEMMul8 [RIKEN Center for Computational Science (2026)](#bib.bib36) with Ozaki scheme II [Ozaki et al. (2026)](#bib.bib34) using INT8, 20 moduli, and fast mode.

<a id="table-7"></a>**Table 7**: **Scientific computing and classical ML speedups ($\times$)** over reference library baselines, geometrically averaged over each task’s evaluated workloads.

| **Task variant** | **Baseline** | **B300** | **RTX 5090** |
| --- | --- | --- | --- |
| 3D FFT (R2C/C2R, FP32/FP64) | cuFFT | 2.04 | 2.22 |
| k-NN, FP32 | FlashLib | 3.14 | 3.77 |
| k-NN, BF16 | FlashLib | 6.17 | 2.86 |
| k-NN, uint8 | FlashLib | 7.71 | 5.23 |
| IVF-PQ search | FlashLib | 8.29 | 9.15 |
| k-means, deterministic | FlashLib | 2.51 | 2.02 |
| k-means, nondeterministic | FlashLib | 2.90 | 1.59 |
| FP64 GEMM emulation | GEMMul8 | 6.48 | 1.46 |

### D.2 Public Leaderboards, Contest Suites, and Ablation Baselines

**SOL-ExecBench and GPU MODE.**

On the September 2026 SOL-ExecBench [Lin et al. (2026)](#bib.bib26) B200 v1.1 evaluation, KDA reaches SOL-Scores of 0.7963 on single-operation, 0.7921 on fused-operation, 0.8861 on quantization, and 0.7962 on FlashInfer-Bench suites. These scores exceed the strongest public reference baselines on all four collections. On GPU MODE [GPU MODE (2026)](#bib.bib15), our October 2026 snapshot covers 42 leaderboards, comprising 34 closed competitions and eight open Getting Started tasks. Under their native hardware, correctness, and timing protocols, KDA beats the first-place public score on six of the eight open leaderboards: `vectorsum_v2`, `histogram_v2`, `prefixsum_v2`, `grayscale_v2`, `conv2d_v2`, and `matmul_v2`.

**MLSys’26 FlashInfer Contest.**

Post-contest B200 runs compare KDA against the public kernels released by the Agent-Assisted track winners under the official workloads, correctness checks, and timing protocol. Geometric-mean speedups reach 1.69$\times$ on Gated DeltaNet prefill, 1.17$\times$ on FP8 fused MoE, and 1.41$\times$ on DeepSeek sparse attention.

**Ablation baselines.**

Table 1 optimizes 16 serving kernels captured from SGLang against stock SGLang on 4$\times$GB300 GPUs. Table 2 compares `/goal`, Continue, and the Ralph Loop on NVIDIA B300 over a 24-hour active budget using Claude Opus 5.5 with CuTe DSL and no skills across five attention tasks. The baselines are FlashKDA [Chen et al. (2026c)](#bib.bib7) for KDAttn forward, Flash Linear Attention [Yang et al. (2024b)](#bib.bib49) Triton pipelines for KDAttn and GDN2 backward, and SGLang’s FlashMLA [Li et al. (2025)](#bib.bib24) path for sparse MLA prefill and decode. Tables 3 and 4 time hidden workloads against the four open-source baselines in Section 4.3: NVlabs/Sana Sol-Attn, SGLang/FlashInfer FP8 MoE, FlashInfer 0.7.1 TensorRT-LLM BLASST, and Open-VC. Table 5 evaluates the same five attention tasks and baselines as Table 2 on NVIDIA Rubin GPUs using a 12-hour full-task stage, extended to 24 hours for MLA decode, with four tasks continuing from an initial 12-hour representative-shape stage.
