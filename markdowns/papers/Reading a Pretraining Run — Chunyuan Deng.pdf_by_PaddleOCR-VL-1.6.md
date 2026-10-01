# Reading a Pretraining Run

Chunyuan Deng · September 2026

##### ▶ Contents

This post gives a broad view of the metrics worth tracking during pretraining. Every lab has its own dashboard, so this list is necessarily opinionated. It can also help when testing a new architecture or optimizer: instead of looking only at loss, we can see how the change affects the model and the training system as a whole.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Level</td><td style='text-align: center; word-wrap: break-word;'>Meaning</td><td style='text-align: center; word-wrap: break-word;'>How often</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>P0</td><td style='text-align: center; word-wrap: break-word;'>Alert. Check it every step. Keep this list to about ten metrics. If one crosses its limit, stop the run or page someone.</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>P1</td><td style='text-align: center; word-wrap: break-word;'>Debug. Open these when a P0 metric looks wrong. Most are per-layer or per-tensor, so no one needs to watch them all day.</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>P2</td><td style='text-align: center; word-wrap: break-word;'>Details. Turn these on for one investigation, such as a closer look at one parameter, expert, or data source.</td><td style='text-align: center; word-wrap: break-word;'>On demand</td></tr></table>

PART I · WHERE TO LOOK

## 1. First screen

If you make only one dashboard, put these nine signals on it. Record all but the last one every step.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>LOSS\nGlobal and worst-rank mean\nIs training improving, and is one worker or shared much worse than the rest?</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GRADIENTS\nGlobal norm and clip rate</td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>LOSS\nBy source and modality</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Is one data source or modality getting worse while the overall loss stays flat?</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>STABILITY\nCo-spike count</td></tr></table>



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Often warns you before the loss does.</td><td style='text-align: center; word-wrap: break-word;'>Did loss and gradient norm jump on the same step?</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SYSTEM\nStep time and throughput\nShows stalls, replays, slow workers, and communication slowdowns.</td><td style='text-align: center; word-wrap: break-word;'>SYSTEM\nPeak memory, max over ranks\nShows how close the fullest GPU is to running out of memory.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>EXPERTS\nExpert load MaxVio\nCatches a router sending too many tokens to a few experts.</td><td style='text-align: center; word-wrap: break-word;'>NUMERICS\nAbsolute max at the output\nCatches overflow or bad values before they affect the loss.</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>QUALITY\nHeld-out loss per byte\nShows whether more training is still helping. Run it every 0.5–2% of training.</td><td style='text-align: center; word-wrap: break-word;'></td></tr></table>

When something looks wrong, start here: job state → loss → gradient norm and spikes → step time → memory → expert balance. If those do not explain the problem, open the per-layer charts.

## 2. All metrics

Here is the full list. The later sections define each metric and explain how to combine values from different workers.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>What it catches</td><td style='text-align: center; word-wrap: break-word;'>How often</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>LOSS</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Global mean  $ L $</td><td style='text-align: center; word-wrap: break-word;'>Whether training is improving; the main number for comparing runs</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Worst-rank mean  $ L_{max} $</td><td style='text-align: center; word-wrap: break-word;'>A bad worker or data shard hidden inside  $ L $</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Loss by source and modality</td><td style='text-align: center; word-wrap: break-word;'>A domain or modality regressing under a flat global curve</td><td style='text-align: center; word-wrap: break-word;'>Every 1-10 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GRADIENTS AND STABILITY</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Global norm  $ G_{2} $</td><td style='text-align: center; word-wrap: break-word;'>Numerical stability; moves before the loss</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Clip rate</td><td style='text-align: center; word-wrap: break-word;'>A clip threshold that no longer matches the run</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Co-spike count</td><td style='text-align: center; word-wrap: break-word;'>Loss and gradient norm jumping at the same time</td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Robust spike score  $ z_t $</td><td style='text-align: center; word-wrap: break-word;'>Spikes, without assuming a Gaussian</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Mean and max  $ |g| $</td><td style='text-align: center; word-wrap: break-word;'>Typical scale versus one exploding element</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Zero fraction  $ Z_g $</td><td style='text-align: center; word-wrap: break-word;'>Dead paths, underflow, parameters getting no gradient</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Skip and replay counters</td><td style='text-align: center; word-wrap: break-word;'>Steps dropped by the spike guard; nondeterministic replays</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SYSTEM</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Step time, throughput</td><td style='text-align: center; word-wrap: break-word;'>Stalls, replays, slow shards</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Peak memory, max over ranks</td><td style='text-align: center; word-wrap: break-word;'>Headroom before the first out-of-memory failure</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Compute rate  $ \Phi $</td><td style='text-align: center; word-wrap: break-word;'>Hardware efficiency against a fixed FLOP estimator</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Straggler score  $ S $</td><td style='text-align: center; word-wrap: break-word;'>One rank setting the pace for the job</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Communication wait</td><td style='text-align: center; word-wrap: break-word;'>Time spent waiting for communication</td><td style='text-align: center; word-wrap: break-word;'>Every 10 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Device and host stats</td><td style='text-align: center; word-wrap: break-word;'>Thermal, allocator, and network causes</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>TENSORS AND OPTIMIZER</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Absolute maximum</td><td style='text-align: center; word-wrap: break-word;'>Overflow, non-finite values, silent corruption</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>RMS and absolute mean</td><td style='text-align: center; word-wrap: break-word;'>Scaled drift in activations, gradients, updates</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Zero fraction</td><td style='text-align: center; word-wrap: break-word;'>Sparsity, underflow, inactive paths</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Update ratio  $ \rho $</td><td style='text-align: center; word-wrap: break-word;'>Updates too small to matter, or large enough to damage</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Excess kurtosis</td><td style='text-align: center; word-wrap: break-word;'>Heavy tails; low-precision risk</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Optimizer chain, per parameter change</td><td style='text-align: center; word-wrap: break-word;'>Which stage introduced a scale or direction</td><td style='text-align: center; word-wrap: break-word;'>On demand</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>EXPERTS</td><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'></td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MaxVio, imbalance ratio  $ I $</td><td style='text-align: center; word-wrap: break-word;'>Routing collapse and wasted expert compute</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr></table>







<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Metric</td><td style='text-align: center; word-wrap: break-word;'>What it catches</td><td style='text-align: center; word-wrap: break-word;'>How often</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Shard imbalance</td><td style='text-align: center; word-wrap: break-word;'>One expert-parallel group slowing down the step</td><td style='text-align: center; word-wrap: break-word;'>Every step</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Normalized entropy  $ H_{norm} $</td><td style='text-align: center; word-wrap: break-word;'>The router sending more work to fewer experts</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Per-expert load, router scores</td><td style='text-align: center; word-wrap: break-word;'>Which expert, and by how much</td><td style='text-align: center; word-wrap: break-word;'>On demand</td></tr><tr><td colspan="3">RESIDUAL PATHS</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Relative branch scale  $ R_b $</td><td style='text-align: center; word-wrap: break-word;'>A branch too weak to matter, or one that dominates</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Block importance  $ B $, angle A</td><td style='text-align: center; word-wrap: break-word;'>Layers that stopped changing the stream</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Bfloat16 no-op fraction</td><td style='text-align: center; word-wrap: break-word;'>Residual updates lost to rounding</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Gate saturation fraction</td><td style='text-align: center; word-wrap: break-word;'>Gated branches closing permanently</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td colspan="3">MODALITY</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Token share  $ \pi^{(\mu)} $</td><td style='text-align: center; word-wrap: break-word;'>Data-mix and packing changes</td><td style='text-align: center; word-wrap: break-word;'>Every 1-10 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Media scale ratio  $ \gamma $</td><td style='text-align: center; word-wrap: break-word;'>Media embeddings that are too small or too large</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Encoder gradient share  $ S_{enc} $</td><td style='text-align: center; word-wrap: break-word;'>An encoder that stopped learning</td><td style='text-align: center; word-wrap: break-word;'>Every 100 steps</td></tr><tr><td colspan="3">EVALUATION</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Held-out NLL, bits per byte</td><td style='text-align: center; word-wrap: break-word;'>Generalization and the scaling trend</td><td style='text-align: center; word-wrap: break-word;'>Every 0.5-2%</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Choice accuracy</td><td style='text-align: center; word-wrap: break-word;'>Task performance with a fixed evaluation setup</td><td style='text-align: center; word-wrap: break-word;'>Key checkpoints</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Greedy generation</td><td style='text-align: center; word-wrap: break-word;'>Problems that only show up when the model writes an answer</td><td style='text-align: center; word-wrap: break-word;'>Key checkpoints</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Media gain</td><td style='text-align: center; word-wrap: break-word;'>Whether media inputs carry information at all</td><td style='text-align: center; word-wrap: break-word;'>Key checkpoints</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Sampled generation, IoU</td><td style='text-align: center; word-wrap: break-word;'>Coverage under sampling; grounding quality</td><td style='text-align: center; word-wrap: break-word;'>Final checkpoints</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Averaged-weight evaluation</td><td style='text-align: center; word-wrap: break-word;'>A less noisy way to compare checkpoints</td><td style='text-align: center; word-wrap: break-word;'>Every evaluation</td></tr></table>

How often to record them. As a starting point, compute cheap alerts every step, scan tensors every 100 steps, and evaluate every 0.5-2% of training. If you see a problem, sample more often or replay the step.

Comparing runs. If batch sizes differ, compare by tokens seen or estimated FLOPs, not by step.

## 3. Loss

Suppose the job has $R$ GPU ranks, with one training process on each rank. Rank $r$ has $T_r$ token positions. For token $t$, $\ell_{r,t}$ is the loss and $m_{r,t}$ is 1 when that token is a valid target, or 0 when it should be ignored.

Global mean loss L. Po Add up the loss for every valid token on every rank, then divide by the number of valid tokens.

 $$ {\cal L}=\frac{\sum_{r=1}^{R}\sum_{t=1}^{T_{r}}m_{r,t}\ell_{r,t}}{\sum_{r=1}^{R}\sum_{t=1}^{T_{r}}m_{r,t}}. $$ 

Use L to track whether training is improving and to compare runs at different scales.

Local mean loss  $ L_{r} $. P1 Average the valid-token loss on one rank.

 $$ {\cal L}_{r}=\frac{\sum_{t=1}^{T_{r}}m_{r,t}\ell_{r,t}}{\sum_{t=1}^{T_{r}}m_{r,t}}. $$ 

If a rank has no valid targets, skip it. Do not record a zero.

Worst-rank loss  $ L_{max} $. Po Take the largest local mean across all ranks.

 $$ \begin{array}{r}{L_{\mathrm{m a x}}=\underset{1\leq r\leq R}{\operatorname*{m a x}}L_{r}.}\end{array} $$ 

This maximum is across GPU ranks, not tokens or examples. It can expose a bad worker or an unusual data shard hidden by the global average.

Loss by source and modality.  $ p_0 $ Use  $ \mu $ for a fixed data source or modality. Set  $ m_{r,t}^{(\mu)} $ to 1 when a valid token belongs to that group. Report the group's loss and its share of all tokens together.

 $$ {\cal L}^{(\mu)}=\frac{\sum_{r,t}m_{r,t}^{(\mu)}\ell_{r,t}}{\sum_{r,t}m_{r,t}^{(\mu)}},\qquad\pi^{(\mu)}=\frac{\sum_{r,t}m_{r,t}^{(\mu)}}{\sum_{r,t}m_{r,t}}. $$ 

A group with only a small share of the tokens can get worse for thousands of steps without noticeably changing  $ L $. Compare each group with its own past, not with other groups. Different

Combining ranks: if ranks have different numbers of valid tokens, do not average their  $ L_{r} $ values. Add the loss sums and token counts separately, then divide.

## 4. Gradients and spikes

Let  $ g = (g_1, \ldots, g_P) $ contain all  $ P $ gradient values. Measure them after gradient accumulation and loss unscaling, but before global clipping.

Global gradient norm  $ G_{2} $. Po The Euclidean norm over all gradient elements.

 $$ G_{2}=\sqrt{\sum_{j=1}^{P}g_{j}^{2}}. $$ 

This is the main stability signal. It often changes before the loss when a run starts to fail.

Clip rate. Po Count how often the gradient norm is above the clip threshold c during the last W steps:

 $$ \mathrm{C l i p}=\frac{1}{W}\sum_{t}\mathbf{1}[G_{2,t}>c]. $$ 

A low, steady rate is normal. If it keeps rising, clipping is reducing the effective learning rate too often.

Mean absolute gradient  $ G_{mean} $. P1 The average absolute gradient element.

 $$ G_{mean}=\frac{1}{P}\sum_{j=1}^{P}|g_{j}|. $$ 

This shows the usual gradient size and is not easily skewed by one extreme value.

Maximum absolute gradient  $ G_{max} $. P1 The largest absolute gradient element.

 $$ G_{\max}=\max_{1\leq j\leq P}|g_{j}|. $$ 

This catches one exploding value that can disappear in the mean.

Gradient zero fraction  $ Z_{g} $. P1 Exact zeros divided by the element count.

 $$ Z_{g}=\frac{1}{P}\sum_{j=1}^{P}\mathbf{1}[g_{j}=0]. $$ 

Here,  $ \mathbf{1}[\mathcal{C}] $ is 1 when  $ \mathcal{C} $ is true and 0 otherwise. If the zero fraction rises, some paths may be inactive, values may be underflowing, or some parameters may not be getting gradients. Report embeddings and expert parameters separately because they are sparse by design.

Record when you measure. Say whether a gradient is scaled, accumulated, or clipped. Values taken at different points in the optimizer cannot be compared.

#### Spike detection

To find spikes in a positive metric  $ x_t $, first take  $ u_t = \log(x_t + \varepsilon) $. The small  $ \varepsilon > 0 $ keeps the log well defined. Let  $ W_t $ be a window of earlier u values.

Rolling median $q_{t}$ and deviation $D_{t}$. P1 The median gives a recent baseline. $D_{t}$ measures the usual variation without being pulled up by one spike.

 $$ q_{t}=\operatorname{m e d i a n}(W_{t}),\qquad D_{t}=\operatorname{m e d i a n}_{u\in W_{t}}|u-q_{t}|. $$ 

Robust spike score  $ z_{t} $. P1 Compare the current value with that recent baseline:

 $$ z_{t}=0.6745\frac{\left|u_{t}-q_{t}\right|}{D_{t}+\varepsilon}. $$ 

The factor 0.6745 makes this behave like a standard z-score when the log values are normally distributed. Run it separately for loss and gradient norm.

Co-spike indicator  $ C_{t} $. P0 Mark a step only when loss and gradient norm both spike.

 $$ C_{t}=\mathbf{1}[\mathrm{l o s s~s p i k e~a t~s t e p}t]\mathbf{1}[\mathrm{g r a d i e n t-n o r m~s p i k e~a t~s t e p}t]. $$ 

This is the spike alert worth paging on. Also record how often it happens and how large the spikes are.

Skip and replay counters. P1 Count skipped updates, replayed steps, and replays that did not reproduce the original loss.

Pay special attention when the same input produces a different loss on replay. That points to hardware or nondeterminism rather than the data itself.

Choose thresholds from healthy runs. Do not tune the window length or the  $ z_{t} $ cutoff around one failure.

## 5. System health

Let  $ \tau_r $ be the step time on rank  $ r $. The whole step finishes when the slowest rank finishes, so its wall time is  $ \tau = \max_r \tau_r $.

Token throughput TPS. PO Divide the number of valid tokens in a step,  $ N_{tok} $, by the step time:

 $$  TPS=\frac{N_{tok}}{\tau}. $$ 

Include data loading, forward, backward, optimizer, and synchronization in  $ \tau $.

Compute rate  $ \Phi $. Po If one step takes an estimated  $ F_{step} $ operations across D devices:

 $$ \Phi=\frac{F_{\mathrm{s t e p}}}{D\tau}. $$ 

Use the same FLOP estimate for every run you compare. Otherwise the number can change even when the hardware does not.

Straggler score S. P1 Divide the slowest rank's step time by the median rank's step time.

 $$ S=\frac{\tau}{median_{r}(\tau_{r})+\varepsilon}. $$ 

 $ S \approx 1 $ means the ranks are moving together. A larger value means one slow rank is holding up the job.

Peak memory. PO For each interval, record the largest allocated or reserved byte count across all ranks.

This shows which device is closest to running out of memory. Reset peak counters at fixed, documented points so neighboring samples cover the same length of time.

Allocated and reserved memory. P1 Live tensors use allocated memory. The allocator holds reserved memory, including cached blocks.

If the gap between reserved and allocated memory keeps growing, look for fragmentation or an oversized cache.

Communication wait  $ W_{comm} $. P1 Let  $ \tau_{wait} $ be the time spent waiting for collective communication that does not overlap with compute:

 $$ \begin{array}{r}{W_{\mathrm{c o m m}}=\frac{\tau_{\mathrm{w a i t}}}{\tau}.}\end{array} $$ 

Also record the number of calls and the bytes sent. That tells you whether the time comes from many small calls or one large, bandwidth-limited call.

Device and host stats. P1 Utilization, power, temperature, clock speed, process memory, CPU load, page faults, and network traffic.

Use these numbers to tell a model slowdown from a host, cooling, memory, or network problem.

Measure without changing the work. Put device events around the real asynchronous wait and read them at an existing synchronization point. Adding a new host sync changes the overlap you are trying to measure.

Count network traffic once per node. If every local rank reads the same network interface, the reported traffic will be multiplied.

## 6. Tensor checks

For a tensor  $ \boldsymbol{x} = (x_1, \ldots, x_N) $ with  $ N $ values, you can calculate all of the checks below in one pass through memory.

Absolute maximum. PO The largest absolute element.

 $$  AbsMax(x)=\max_{1\leq j\leq N}|x_{j}|. $$ 

This is the quickest way to catch an outlier, overflow, or local explosion. At the model output, treat it as PO because it often rises before the loss.

Root mean square. P1 Square each value, take the mean, then take the square root.

 $$ \mathrm{R M S}(x)=\sqrt{\frac{1}{N}\sum_{j=1}^{N}x_{j}^{2}}. $$ 

RMS shows the overall scale and can be compared across tensors of different sizes. To combine ranks correctly, add their squared sums and element counts first, then compute the RMS.

Absolute mean. P1 Take the absolute value of each element, then average them.

 $$  AbsMean(x)=\frac{1}{N}\sum_{j=1}^{N}|x_{j}|. $$ 

This shows the usual size without positive and negative values canceling out. A large gap between the absolute mean and RMS suggests a few unusually large values.

Zero fraction $Z_{x}$. P1 Exact zeros divided by $N$.

 $$ Z_{x}=\frac{1}{N}\sum_{j=1}^{N}\mathbf{1}[x_{j}=0]. $$ 

A rising zero fraction can mean more sparsity, underflow, or an inactive path.

Excess kurtosis  $ \kappa $. P2 This measures how heavy the tails are. Here  $ \mu $ is the tensor's mean.

 $$ \kappa=\frac{\frac{1}{N}\sum_{j=1}^{N}(x_{j}-\mu)^{4}}{\left(\frac{1}{N}\sum_{j=1}^{N}(x_{j}-\mu)^{2}\right)^{2}}-3. $$ 

A large positive value means a few values sit far out in the tails, which can be risky at low precision. It is undefined if every value is the same. This is usually useful for weights, but rarely for activations.

Where to measure. Useful points include embeddings, logits, query/key/value tensors, normalized queries and keys, attention outputs, feed-forward activations, residual streams, expert inputs and outputs, parameter gradients, and applied updates. Give activations and gradients different names so you can compare the forward and backward paths.

Finding an explosion. Start at the model output and follow the absolute maximum backward through each block, then through the attention and feed-forward layers. Investigate the first layer where it jumps.

Combining ranks: add sums and element counts before computing a mean. For a maximum, take the largest value across ranks. Do not average local maxima or ratios with different denominators.

#### Relative update size

Relative update size  $ \rho $. P1 For parameter tensor w and applied update  $ \Delta w $:

 $$ \rho=\frac{\mathrm{R M S}(\Delta w)}{\mathrm{R M S}(w)+\varepsilon}. $$ 

If  $ \rho $ keeps falling toward zero, the updates may be too small to matter. A sudden rise means the update is large for that parameter. Unlike the raw update norm, this ratio can be compared across layers and runs.

Optimizer chain. P2 Record the raw gradient, normalized gradient, preconditioned direction, and final update separately.

If the scale or direction changes, these values tell you where it happened. They are too noisy for the main dashboard, so turn them on only while debugging.

Name the exact point. Say whether each optimizer value comes before or after normalization, preconditioning, weight decay, learning-rate scaling, and clipping.

## 7. Expert balance

Suppose there are $E$ experts. Let $c_i$ be the number of valid tokens sent to expert $i$, and let $\bar{c} = \frac{1}{E} \sum_i c_i$ be the average load.

Imbalance ratio I and maximum violation. PO Compare the busiest expert with the average expert.

 $$ I=\frac{\operatorname*{m a x}_{1\leq i\leq E}c_{i}}{\bar{c}},\qquad\mathrm{M a x V i o}=\frac{\operatorname*{m a x}_{1\leq i\leq E}c_{i}-\bar{c}}{\bar{c}}=I-1. $$ 

With perfect balance, I = 1 and MaxVio = 0. A MaxVio of 0.25 means the busiest expert gets 25% more tokens than average. MaxVio is easier to read on a dashboard because good balance appears as zero.

Shard imbalance. PO The same ratio applied to expert-parallel shard loads.

Balanced experts do not always mean balanced communication groups. A busy shard can still slow down the whole step.

Routing entropy  $ H $ and  $ H_{\text{norm}} $.  $ p_1 $ With normalized loads  $ p_i = c_i / \sum_j c_j $:

 $$ H=-\sum_{i=1}^{E}p_{i}\log p_{i},\qquad H_{\mathrm{n o r m}}=\frac{H}{\log E}. $$ 

 $ H_{norm} = 0 $ means all work is concentrated; 1 means even routing. A sharp drop shows that the router is favoring a few experts, often before the imbalance ratio makes it obvious.

Per-expert load and router scores. P2 Per-expert token fractions, routing bias terms, top-k margin distributions.

Open these details after the summary metric shows a problem. They tell you which expert is responsible.

Ignore padding and invalid tokens. If no valid token reaches a layer, skip its ratio. An empty shard is missing data, not a measured zero.

## 8. Residual paths

For one token, let  $ s \in \mathbb{R}^d $ be the residual stream before a block. The block adds branch output  $ b \in \mathbb{R}^d $, giving  $ a = s + b $.

Relative branch scale  $ R_b $.  $ \mathrm{p0} $ Compare the size of the branch,  $ N_b = \|b\|_2 $, with the size of the stream,  $ N_s = \|s\|_2 $.

 $$ R_{b}=\frac{N_{b}}{N_{s}+\varepsilon}. $$ 

A small value means the branch may be too weak to matter. A large value means it may dominate the stream. Plot this for every layer to see how much each block changes the model state. Also plot $N_{s}$ and $N_{b}$, because the ratio alone cannot tell whether the branch shrank or the stream grew.

For vectors u and v, cosine similarity is

 $$ \cos(u,v)=\frac{u^\top v}{\|u\|_{2}\|v\|_{2}+\varepsilon}. $$ 

Block importance B and angular distance A. P1 These measure how much the block changes the stream's direction.

 $$ B=1-\cos(s,a),\qquad A=\frac{\operatorname{a r c c o s}(\cos(s,a))}{\pi}. $$ 

 $ B = 0 $ means the direction did not change, and A is always between 0 and 1. If a block's B trends toward zero, it is doing little even when its branch norm looks large.

BF16 no-op fraction  $ F_{\text{noop}} $. P1 Let  $ Q_{\text{BF16}}(\cdot) $ mean rounding to bfloat16. Count the nonzero branch updates that disappear after the rounded addition.

 $$ F_{\mathrm{n o o p}}=\frac{1}{d}\sum_{j=1}^{d}\mathbf{1}\left[Q_{\mathrm{B F}16}(s_{j}+b_{j})=Q_{\mathrm{B F}16}(s_{j})\mathrm{~\wedge~}b_{j}\neq0\right]. $$ 

A large value means bfloat16 is too coarse to keep many residual updates. This tends to rise with the stream norm, so check it beside $N_{s}$.

Gate saturation fraction. P1 For a learned gate, let  $ \beta_j = \sigma(g_j/T) $, where  $ \sigma $ is the logistic function and  $ T $ is the temperature. Count the channels below a threshold  $ \theta $.

 $$ \begin{array}{r}{F_{\mathrm{g a t e}}(\theta)=\frac{1}{d}\displaystyle\sum_{j=1}^{d}\mathbf{1}[\beta_{j}<\theta].}\end{array} $$ 

Try a few thresholds, such as  $ \theta \in \{0.05, 0.1, 0.25\} $. If nearly all gates are closed, the branch contributes little and may not recover.

Keep tokens separate. Compute these values for each valid token, then report the mean and high percentiles. If you flatten tokens and features together, unusual tokens can disappear in the average.

## 9. Modality paths

In a multimodal run, the overall curves can look healthy while the image or audio path gets worse, or never helps at all. These three training metrics catch most of those problems. Section 10 checks whether the media actually changes the model's answers.

Token share  $ \pi^{(\mu)} $. Po The fraction of valid targets belonging to modality  $ \mu $, defined in Section 3 alongside  $ L^{(\mu)} $.

Plot this beside the loss for each modality. A change can reveal a new data mix, a packing bug, or a decoder that dropped a hard. Any of these can move the loss without a change in the model itself.

Media scale ratio  $ \gamma $. Po Let  $ e^{(\text{media})} $ be the media embeddings entering the language model, and  $ e^{(\text{text})} $ the text embeddings entering at the same point.

 $$ \gamma=\frac{\mathrm{R M S}(e^{\mathrm{(m e d i a)}})}{\mathrm{R M S}(e^{\mathrm{(t e x t)}})+\varepsilon}. $$ 

Near 1, media and text enter at about the same scale. If the ratio stays small, the model can ignore media tokens. If it is large, media tokens can dominate the early layers. In either case, check the projector before blaming the encoder.

Encoder gradient share  $ S_{enc} $. P1 Squared gradient norm of the encoder parameters over the squared global norm.

 $$ S_{\mathrm{e n c}}=\frac{\|g_{\mathrm{e n c}}\|_{2}^{2}}{\|g\|_{2}^{2}}. $$ 

Compare this with the encoder's share of all parameters. Near zero means the encoder is barely learning. An unusually high value early in training may point to the same projector-scale problem as  $ \gamma $. Break it down by layer only when you need more detail.

Media length varies. Samples can contain different numbers of tiles or frames, so weight these metrics by token count instead of averaging samples. If a rank gets no media, it has no measurement; do not record a zero.

PART IV · EVERY CHECKPOINT

## 10. Evaluation

On the held-out set, let M be the number of valid tokens and  $ \ell_{k} $ the loss for token k.

Negative log-likelihood and perplexity. P0 Average the held-out token losses. Perplexity is the exponential of that average.

 $$ \mathrm{N L L}=\frac{1}{M}\sum_{k=1}^{M}\ell_{k},\qquad\mathrm{P P L}=\exp(\mathrm{N L L}). $$ 

Perplexity is just another way to show NLL. Compare it only when the tokenizer and loss normalization stay the same.

Bits per byte. Po Let  $ N_{byte} $ be the number of source bytes covered by those tokens:

 $$ \mathrm{B P B}=\frac{\sum_{k=1}^{M}\ell_{k}}{N_{\mathrm{b y t e}}\log2}. $$ 

If tokenizers differ, bits per byte is safer than token-level perplexity because it does not depend on vocabulary size or token boundaries.

Choice accuracy. Po For Q questions, compare each prediction  $ \hat{a}_{q} $ with the correct answer  $ a_{q} $:

 $$  Accuracy=\frac{1}{Q}\sum_{q=1}^{Q}\mathbf{1}[\hat{a}_{q}=a_{q}]. $$ 

For multiple choice, score each option with length-normalized NLL. Do not change the prompt format or answer cleanup during the run.

Greedy generation. Po Generate at temperature 0, clean up the answer for the task, then score it with exact match, pass@1, or a symbolic checker.

This catches problems that likelihood scores miss. Run it on every important checkpoint, not just the final one.

Media gain  $ \Delta_{media} $. PO Compute the same score once with the media input and once without it.

 $$ \Delta_{\mathrm{m e d i a}}=Q_{\mathrm{w i t h}}-Q_{\mathrm{w i t h o u t}}. $$ 

This tells you whether the model is using the media or answering from the text alone. If  $ \Delta_{\text{media}} \approx 0 $, the media adds no measurable value on this evaluation.

Pass at $k$. p1 For one problem, sample $n$ answers. If $c$ pass and $k \leq n$:

 $$ \widehat{\mathrm{p a s s@}k}}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}. $$ 

If $n - c < k$, the estimate is 1. Pass@1 measures one attempt. Larger values of $k$ ask whether repeated sampling can find a correct answer.

Intersection over union. P1 For predicted region  $ \mathcal{P} $ and reference  $ \mathcal{G} $:

 $$ \mathrm{I o U}=\frac{|\mathcal{P}\cap\mathcal{G}|}{|\mathcal{P}\cup\mathcal{G}|}. $$ 

A score of 0 means no overlap; 1 means the regions match exactly. Make this P0 when grounding is a main goal of the run.

Averaged-weight evaluation. P1 Evaluate a running average of the weights alongside the raw ones.

Raw checkpoints can be noisy enough to change which of two training setups looks better. Pick either raw or averaged weights for comparisons and use the same choice throughout the run.

Keep the evaluation fixed. Version the dataset, tokenizer, prompt, decoding settings, answer

Be careful with extrapolation. When a scaling fit predicts beyond the runs you measured, report a range instead of one exact number.

PART V · PRACTICE

## 11. Common mistakes

These mistakes are easy to miss because the charts can still look reasonable.



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Mistake</td><td style='text-align: center; word-wrap: break-word;'>What goes wrong</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Everything is PO</td><td style='text-align: center; word-wrap: break-word;'>Too many alerts become noise, so people stop trusting them</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Wrong reduction group</td><td style='text-align: center; word-wrap: break-word;'>Each parallel group combines a different set of values</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Unclear maximum</td><td style='text-align: center; word-wrap: break-word;'>Say whether the maximum is over tensor values, tokens, examples, or GPU ranks</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Ambiguous timing</td><td style='text-align: center; word-wrap: break-word;'>Scaled, accumulated, clipped, and applied gradients are different values</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Duplicate recomputation</td><td style='text-align: center; word-wrap: break-word;'>Activation checkpointing may run a forward check twice and count it twice</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Empty shards</td><td style='text-align: center; word-wrap: break-word;'>Recording missing data as zero pulls every average down</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Padding counted as tokens</td><td style='text-align: center; word-wrap: break-word;'>Padding changes the reported loss, routing, and modality statistics</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Over-smoothing</td><td style='text-align: center; word-wrap: break-word;'>A smoothed curve can hide short spikes; keep the raw curve too</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Too many label values</td><td style='text-align: center; word-wrap: break-word;'>Raw parameter names and sample IDs can overwhelm the metric store</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Sensitive artifacts</td><td style='text-align: center; word-wrap: break-word;'>Keep raw samples and token traces off by default, restrict access, and delete them soon</td></tr></table>

## 12. Keeping monitoring cheap

1. Choose the tensor locations while building the model, and register each hook once.

2. If a step is not being sampled, skip the scan itself, not just the write.

3. Compute all local statistics for a tensor in one pass through memory.

4. Group values by reduction type and send one collective for each group.

5. Move summaries only. Keep full tensors on the device.

6. Write results in the background so storage does not slow down training.

Let K be the number of steps between samples. Keep every K-th sample, all warm-up and final steps, every unusual step, and 50-100 steps on either side of an unusual event. Small runs can use K = 1. On long runs, use 100-200 for expensive checks while cheap alerts still run every step.

An alert cannot recover detailed measurements from before it fired. If you need that context, keep a short in-memory ring buffer or replay the batch with more checks enabled.

These timings and priorities are starting points. Measure the cost on your model, parallel setup, and hardware before recording anything more often.

CITE THIS POST

@misc{deng2026pretraining,
    author = {Chunyuan Deng},
    title = {Reading a Pretraining Run},
    year = {2026},
    url = {https://charlesdddd.github.io/blog/reading-a-pretraining-run.html}
}

