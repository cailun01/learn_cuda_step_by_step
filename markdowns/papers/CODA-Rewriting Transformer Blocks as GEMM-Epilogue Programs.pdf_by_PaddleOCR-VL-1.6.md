# CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs

Han Guo $ ^{1*} $ Jack Zhang $ ^{2} $ Arjun Menon $ ^{2} $

Driss Guessous $ ^{4} $ Vijay Thakkar $ ^{4} $ Yoon Kim $ ^{1} $ Tri Dao $ ^{2,3} $

 $ ^{1} $Massachusetts Institute of Technology  $ ^{2} $Princeton University  $ ^{3} $Together AI  $ ^{4} $Meta

hanguo@mit.edu

## Abstract

Transformer training systems are built around dense linear algebra, yet a nontrivial fraction of end-to-end time is spent on surrounding memory-bound operators. Normalization, activations, residual updates, reductions, and related computations repeatedly move large intermediate tensors through global memory while performing little arithmetic, making data movement an increasingly important bottleneck in otherwise highly optimized training stacks. We introduce CODA, a GPU kernel abstraction that expresses these computations as GEMM-plus-epilogue programs. CODA is based on the observation that many Transformer operators exposed as separate framework kernels can be algebraically reparameterized to execute while a GEMM output tile remains on chip, before it is written to memory. The abstraction fixes the GEMM mainloop and exposes a small set of composable epilogue primitives for scaling, reductions, pairwise transformations, and accumulation. This constrained interface preserves the performance structure of expert-written GEMMs while remaining expressive enough to cover nearly all non-attention computation in the forward and backward pass of a standard Transformer block. Across representative Transformer workloads, both human- and LLM-authored CODA kernels achieve high performance, suggesting that GEMM-plus-epilogue programming offers a practical path toward combining framework-level productivity with hardware-level efficiency. $ ^{2} $

## 1 Introduction

LLM training has become just as much of a systems problem as a modeling one. FLOPs in modern Transformer-based LLMs are dominated by matrix multiplications and attention, whose kernels have been heavily optimized for Tensor Core execution. Yet Transformers, and deep learning architectures more broadly, also contain normalization, activations, residual updates, reductions, and other bandwidth-limited operations that move large tensors through memory while doing little arithmetic. Prior work has shown that data movement is a central bottleneck in Transformer training [7]; as Figure 1 shows, when training a LLaMA-3-style 1B model on a single H100 using TorchTitan [11], these non-GEMM operations account for a nontrivial fraction

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_0/imgs/img_in_chart_box_701_1072_998_1306.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A53Z%2F-1%2F%2Fceb40c1cc8fd9696a6324e29340f8feaeab2ae92018537cb85de0562000e0cf5" alt="Image" width="24%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1: Runtime breakdown for LLaMA-3-style 1B model training on a single H100 using TorchTitan.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_1/imgs/img_in_image_box_217_112_1005_220.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A54Z%2F-1%2F%2F088160ff1ecb514dc72100f0985e12c9f9e396f72c51a910e623a482b157b688" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2: Forward pass of a standard Transformer layer. The top row shows the canonical formulation, which maps to a mix of compute- and memory-bound kernels. We reparameterize the computation so that most memory-bound operations are subsumed into the epilogues of compute-bound kernels.</div> </div>


of end-to-end runtime. As hardware increasingly accelerates low-precision matrix multiplication through formats such as FP8 and FP4, this bottleneck is becoming more important, as the cost of materializing intermediate tensors does not improve at the same rate.

Existing programming models make this issue difficult to address. High-level frameworks such as PyTorch express Transformer blocks as operator sequences, with autograd making the backward pass similarly convenient. This is productive, but operator boundaries often become materialization boundaries and obscure fusion opportunities across forward and backward computation. Production-level LLM systems therefore often bypass framework abstractions with hand-written backward passes or custom kernels, as in large-scale LLaMA training [5] and inference systems [9, 25]. This work asks whether there is a middle ground. That is, is it possible to recover much of the performance of custom kernels without giving up the structure needed for programmability and automation?

Our starting observation is that many Transformer computations that appear at the framework level as separate operators can be algebraically reparameterized as GEMM-plus-epilogue programs (Figure 2). In this form, a highly optimized GEMM mainloop produces output tiles, while a programmable epilogue performs tile-local transformations before the result is written to memory (Figure 3). This is efficient on GPUs because the epilogue operates on data that is already produced by the GEMM tile, avoiding additional global-memory round trips for intermediate tensors. With modern pipelined schedules, this epilogue work can often be placed in the shadow of other tiles' mainloops, as in Hopper Ping-Pong GEMM and Blackwell TMEM-based pipelines. Thus, we extend the epilogue beyond a place for simple post-processing such as scaling or bias addition, elevating it into a structured interface for fusing memory-bound computation into the lifetime of a GEMM tile.

Based on the above, we introduce CODA, a kernel abstraction prototype that realizes this interface. CODA keeps the GEMM mainloop fixed and exposes a small set of composable epilogue primitives for scaling, reductions, pairwise transformations, and accumulation. This programming model is deliberately constrained and yet expressive, as after reparameterization, these primitives cover nearly the entire forward and backward pass of a standard Transformer model while preserving efficiency. CODA inserts computation into the epilogue of a known high-performance GEMM before intermediate tensors are materialized in global memory, capturing a broad class of memory-bound computations surrounding dense linear algebra. Transformers are our primary application, but the same GEMM-plus-epilogue view applies more broadly whenever high-throughput matrix multiplication is surrounded by tile-expressible, data-movement-bound computations.

Finally, this structure makes automation more practical. Epilogue fusion is already established in high-performance GEMM libraries, but applying it to Transformer workloads remains a low-level engineering task. CODA targets this gap by providing Transformer-specific epilogue primitives on top of a tuned GEMM mainloop. Human or LLM-based authors can assemble these primitives into reparameterized Transformer kernels rather than synthesizing arbitrary CUDA. Across representative workloads, both authoring modes achieve high performance, suggesting that domain-specific epilogue abstractions can make established GEMM fusion techniques more programmable for LLM kernels.

## 2 Background and Related Works

### 2.1 Programming Models for LLM Systems

Modern LLM systems are programmed at multiple abstraction levels. Frameworks such as PyTorch and JAX express models as tensor-operator graphs and integrate naturally with automatic differentiation, but operator boundaries often become materialization ones.

Compiler systems lower tensor programs to optimized kernels through graph rewriting, scheduling, code generation, and autotuning [1, 2, 19]. Algebraic reformulation is another important source of

performance, as shown by TASO [8] and Mirage [22]. However, rapidly evolving accelerators make peak performance a moving target for general-purpose compilers.

Closer to the hardware level, programmers use kernel DSLs and libraries such as Triton [19], ThunderKittens [14, 13, 17], TileLang [20], CuTeDSL [18], Gluon, and TLX, or rely on specialized LLM kernels in vLLM [9], SGLang [25], FlashInfer [23], and Liger Kernels [6]. These approaches deliver high performance, but extending them to new transformations or backward computations still requires substantial low-level engineering.

### 2.2 GEMM Mainloops and Epilogue Fusion

Matrix multiplication is the central compute primitive in modern LLM workloads. A high-performance GEMM kernel is typically divided into a mainloop and an epilogue. The mainloop performs the tiled matrix multiply-accumulate computation, while the epilogue transforms the computed output tile and efficiently writes it back to global memory.

The epilogue is a natural place to implement fusions because the output of the matmul is already present on chip close to compute cores. Practical epilogues commonly perform scaling, bias addition, activations, residual updates, data type conversions, tile-wise reductions and other output elementwise operations, avoiding separate kernel launches and extra global-memory round trips. Modern kernel libraries formalize this separation directly: CUTLASS [18] represents GEMM kernels as a composition of a collective mainloop and a collective epilogue, while Epilogue Visitor Trees further express epilogues as compositions of primitives [4].

This flexibility operates under a locality constraint. An epilogue sees only the local output tile, its accumulators, and consistently indexed auxiliary tensors, meaning that operations requiring global reductions or cross-tile communication must be reformulated into tile-local pieces or handled in a separate pass. CODA builds on this interface,

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_2/imgs/img_in_image_box_699_469_1011_777.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A55Z%2F-1%2F%2F160a1428f29fc160665c3c387821701747001966c312ce8c0fd3220e55bf2f8d" alt="Image" width="25%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3: A GEMM mainloop computes output tiles; the epilogue transforms each tile before the final global memory store.</div> </div>


keeping the high-performance GEMM mainloop fixed and using the epilogue as a programmable site for nearby memory-bound computation.

## 3 CODA

The previous section argued that GEMM epilogues are a natural place to fuse memory-bound computation into dense linear algebra. We now describe CODA, a GPU kernel abstraction that realizes this idea. Section 3.1 identifies a small set of epilogue primitives that map efficiently to GPU execution. Section 3.2 shows how the non-attention and non-embedding portions of the Transformer forward and backward pass can be reparameterized using these primitives. Finally, Section 3.3 describes their implementation and our LLM-oriented authoring workflow.

### 3.1 Efficient Epilogue Primitives

CODA programs the GEMM epilogue while keeping the mainloop fixed and highly optimized. For each output tile, an epilogue may load auxiliary data, transform accumulator values, emit auxiliary results, and store the final output. This interface is deliberately restricted to tile-local computation rather than arbitrary global communication. Our epilogue template, shown in Section B.1, is inspired by Epilogue Visitor Trees [4]. CODA provides five classes of epilogue primitives:

1. Elementwise and pairwise maps: apply local transformations to accumulator values, including residual updates, activations, RoPE-style rotations, and SwiGLU-style gates.

2. Vector (Rank-1 Tensor) loads and stores: load row or column vectors, broadcast them over an output tile, and optionally write vector-valued auxiliary results.

3. Tile (Rank-2 Tensor) loads and stores: load or store matrix tiles, such as residual streams, saved activations, or intermediate values needed by the backward pass.

4. Tile (Rank-2 Tensor) reductions: compute partial reductions over rows or columns of an output tile, to be combined later by a lightweight auxiliary kernel.

5. Stateful transforms: maintain running tile state, such as the max and sum-exp statistics used in online log-sum-exp and cross-entropy.

These primitives are intentionally narrow, operating at a level low enough to compile to efficient epilogue code and expressive enough to capture the memory-bound operations surrounding GEMMs in our Transformer reparameterizations, as shown next.

### 3.2 Reparameterizing Transformers as Epilogues

We now show that the primitive set above is sufficient for much of Transformer computation. After lightweight algebraic reparameterization, many non-attention and non-embedding components of a standard Transformer forward pass can be written as

 $$ h=x W,\qquad\mathrm{E p i l o g u e:}\quad\mathbf{y}[i,j]=\mathbf{f}[i,j](\mathbf{h}[i,j]), $$ 

where  $ [i, j] $ indexes an output tile and  $ \pmb{f}[i, j] $ is the tile function implemented in the GEMM epilogue. The epilogue is either fully tile-local, or tile-local up to partial results that are combined by a lightweight auxiliary reduction. We first apply this view to the forward pass, then show that independent tile functions preserve the same GEMM-epilogue structure in the backward pass.

#### 3.2.1 GEMM-Residual-RMSNorm-GEMM Pattern

A recurring pattern in pre-normalized Transformers is a GEMM followed by a residual update and normalization, then another GEMM. This pattern appears across several adjacent sublayers:

1. attention output projection  $ \rightarrow $ residual stream  $ \rightarrow $ RMSNorm  $ \rightarrow $ MLP gate/up projection;

2. MLP down projection  $ \rightarrow $ residual stream  $ \rightarrow $ RMSNorm  $ \rightarrow $ attention QKV projection;

3. final MLP down projection → residual stream → final RMSNorm → language modeling head.

Although these cases are usually written as parts of different modules, they share the same computational structure:

 $$ \boldsymbol{y}=\mathrm{RMSNorm}(\boldsymbol{x}\boldsymbol{W}_{0}+\boldsymbol{z},\boldsymbol{\gamma})\boldsymbol{W}_{1}=\Big(r\left(\boldsymbol{x}\boldsymbol{W}_{0}+\boldsymbol{z}\right)\odot\boldsymbol{\gamma}\Big)\boldsymbol{W}_{1}, $$ 

where $z$ denotes the residual stream and $r = 1/\text{rms}(\boldsymbol{x}W_0 + z)$ is the row-wise inverse RMS factor. This pattern crosses the usual module boundary: it couples the output projection of one sublayer with the input projection of the next.

Residual addition and multiplication by the RMSNorm weight  $ \gamma $ are tile-local, so they can be fused into a GEMM epilogue. The row-wise factor r, however, requires a reduction across the hidden dimension, which is larger than a single output tile. In the canonical computation, r is applied before the second GEMM, creating an apparent dependency between normalization and the next projection. We address the reduction by splitting it into two levels. The first GEMM epilogue computes tile-local partial reductions, and a small auxiliary kernel reduces these partials across tiles to obtain r. Since the auxiliary kernel reads a few partial values per tile rather than the full activation tensor, its memory traffic is much smaller than that of a standalone RMSNorm.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_3/imgs/img_in_image_box_536_1068_1006_1260.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A56Z%2F-1%2F%2F2a672db44b3179d0a6599d59cf06cef9a5e4b357303e97057082be23aaa2cea7" alt="Image" width="38%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4: GEMM-RMSNorm-GEMM reparameterization.</div> </div>


The apparent dependency on r can be

removed algebraically. Since $r$ is shared across the row, it commutes with the second GEMM:

 $$ \boldsymbol{y}=\Big(r\left(\boldsymbol{x}\boldsymbol{W}_{0}+\boldsymbol{z}\right)\odot\boldsymbol{\gamma}\Big)\boldsymbol{W}_{1}=r\left(\left(\boldsymbol{x}\boldsymbol{W}_{0}+\boldsymbol{z}\right)\odot\boldsymbol{\gamma}\right)\boldsymbol{W}_{1}. $$ 

Thus, the row-wise scale does not need to be applied before the second GEMM. It can instead be delayed to the epilogue of the second GEMM, after the projection has been computed.

Concretely, the computation decomposes into two GEMMs and one lightweight reduction (Figure 4):

GEMM 1:

 $$ h_{0}=x W_{0},\quad\mathrm{E p i l o g u e~1:} $$ 

 $$ \begin{aligned}\boldsymbol{h}_{1}[i,j]&=\boldsymbol{h}_{0}[i,j]+\boldsymbol{z}[i,j],\\\boldsymbol{h}_{2}[i,j]&=\boldsymbol{h}_{1}[i,j]\odot\boldsymbol{\gamma}[j],\\\widehat{\boldsymbol{r}}[i,j]&=\operatorname{partial RMS}(\boldsymbol{h}_{1}[i,j]),\end{aligned} $$ 

GEMM 2:

 $$ \boldsymbol{h}_{3}=\boldsymbol{h}_{2}\boldsymbol{W}_{1}, $$ 

Epilogue 2:

 $$ \boldsymbol{y}[i,j]=r[i]\,h_{3}[i,j]. $$ 

Here  $ r = 1/\sqrt{\text{reduce}(\widehat{r}) + \epsilon} $ is computed by a small auxiliary reduction over the tile partials. This decomposition replaces a standalone RMSNorm kernel with tile-local epilogue work around the two GEMMs, plus a lightweight auxiliary reduction.

In Figure 5, we benchmark this reparameterization against existing implementations on LLaMA-style configurations with a batch of 16K tokens. We vary the hidden dimension across representative model scales, with  $ d \in \{2048, 4096, 8192\} $ corresponding roughly to 1B, 7B, and 70B models, respectively. Our GEMM-Epilogue kernel is generated by an LLM provided with the above abstractions (explained in more detail in Section 3.3.1).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_4/imgs/img_in_chart_box_769_311_1008_539.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A57Z%2F-1%2F%2F5e124091a1e31086924558c80179355ed18a0fa285a587407da0266dbcc86feb" alt="Image" width="19%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5: Benchmarks.</div> </div>


Numerics. The reparameterization changes where the RMSNorm scale is applied: the row-wise factor r is delayed from before the second GEMM to the second GEMM epilogue. We compare BF16 GEMM RMSNorm-GEMM outputs against an FP32 reference on Llama-3 8B layers. We report the errors of CODA and QuACK, on which our GEMM template is based, normalized by the error of the standard PyTorch path. Figure 6 suggests that a more accurate GEMM mainloop can reduce numerical error, and that CODA's reparameterized epilogue can reduce it further.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_4/imgs/img_in_chart_box_804_585_996_771.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A57Z%2F-1%2F%2Fb1fb219c4ace3a0ebc04c13add2ead5d6b85eed12c693cbffca6a4009a128ebc" alt="Image" width="15%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6: Relative error.</div> </div>


#### 3.2.2 GEMM with Pairwise Activations

A second common pattern in Transformers is a GEMM followed by a pairwise activation. Unlike an elementwise activation, which transforms each feature independently, a pairwise activation consumes two adjacent feature values and produces one or two outputs.

 $$ \boldsymbol{h}=\boldsymbol{x}\boldsymbol{W},\qquad\boldsymbol{h}_{a}[i,j],\boldsymbol{h}_{b}[i,j]=\mathrm{s p l i t}\left(\boldsymbol{h}[i,j]\right),\qquad\boldsymbol{y}[i,j]=\boldsymbol{f}[i,j]\left(\boldsymbol{h}_{a}[i,j],\boldsymbol{h}_{b}[i,j]\right). $$ 

This form captures several operations in Transformer blocks:

• RoPE rotates each feature pair and returns two outputs;

• SwiGLU combines gate and value stream into one output;

- SwiGLU backward pass maps one incoming gradient into gradients for both paired inputs.

Pairwise activations couple neighboring feature lanes and may change the feature dimension. A naive implementation materializes the GEMM output, splits it into paires, and applies the activation in a separate kernel. This adds memory traffic and sometimes materializes an expanded intermediate, as in SwiGLU.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//dff5f8cc-6b6f-411b-aa7c-94a929c5e77e/markdown_4/imgs/img_in_image_box_709_948_1004_1181.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A57Z%2F-1%2F%2F16f9241e8293b5d00cc310f2ac7e1eed026d9b828d0521a0312c9d5496cee498" alt="Image" width="24%" /></div>


Instead, we arrange paired features to be adjacent along the output-feature dimension. This matches the Hopper Tensor Core accumulator layout exposed to the epilogue, where each

<div style="text-align: center;"><div style="text-align: center;">Figure 7: Pairwise activations operate on local feature pairs in the GEMM epilogue.</div> </div>


thread holds a small tuple of adjacent output values in registers before they are stored. The epilogue can therefore apply f directly to each pair with register-level computation.

This removes the standalone activation kernel and avoids materializing the paired intermediate in global memory. The same idea applies to dimension-preserving operations such as RoPE, dimension-reducing operations such as SwiGLU, and dimension-expanding operations in the backward pass, as long as the pairing is reflected in the GEMM output layout. See Figure 8 for performance benchmarks.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f73e671-79fb-42e1-a34c-bddf2c61f68b/markdown_0/imgs/img_in_chart_box_215_110_1008_361.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A31Z%2F-1%2F%2F17d65e0a7da9d54b6f2582d8fca74e854e08678a201e6d4ef24f920709a0698a" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8: Kernel-level speedups for representative GEMM-plus-epilogue primitives across MNK sizes. RoPE uses an output dimension of 3N for QKV projections, and cross-entropy uses a 32K vocabulary. Speedups are relative to cuBLAS with torch.compile.</div> </div>


#### 3.2.3 GEMM with Cross-Entropy Loss

Cross-entropy loss can also be expressed as a GEMM with epilogue-side reductions, as shown by Cut Cross-Entropy [21]. Let  $ h_i = x_i W_{\text{lm}} $ be the logits for token  $ i $, and let  $ y_i $ be its target label. The per-token loss is

 $$ \ell_{i}=-\boldsymbol{h}_{i,\boldsymbol{y}_{i}}+\log\sum_{k}\exp(\boldsymbol{h}_{i,k}). $$ 

Thus, the loss decomposes into an indexed logit and a row-wise log-sum-exp over vocabulary entries.

Both terms fit the GEMM-plus-epilogue pattern. The indexed logit can be selected from the GEMM output tile using the target label, while the LSE can be accumulated as tile-local maximum and sum-exp statistics. A small auxiliary reduction then combines these statistics across tiles, avoiding a standalone memory-bound softmax over the full logits. $ ^{3} $ See Figure 8 for performance benchmarks.

#### 3.2.4 Backward Pass

The preceding sections show that much of the Transformer forward pass can be reparameterized as GEMMs with epilogues, plus lightweight auxiliary reductions. We now show that the backward pass preserves the same structure.

GEMM with elementwise epilogue. Consider two GEMMs separated by an elementwise epilogue:

 $$ h=x W_{0},\qquad h^{\prime}=f(h),\qquad y=h^{\prime}W_{1}, $$ 

where $f$ is applied elementwise. Given an upstream gradient $\nabla_y \mathcal{L}$, reverse-mode differentiation gives

 $$ \nabla_{h^{\prime}}\mathcal{L}=\nabla_{y}\mathcal{L}W_{1}^{\top},\qquad\nabla_{h}\mathcal{L}=\nabla_{h^{\prime}}\mathcal{L}\odot f^{\prime}(h),\qquad\nabla_{x}\mathcal{L}=\nabla_{h}\mathcal{L}W_{0}^{\top}. $$ 

Thus, the backward computation has the same structure as the forward computation: GEMM, local transformation, GEMM. The only difference is the direction of fusion. In the forward pass, $f$ is fused into the epilogue of the preceding GEMM that produces $h$; in the backward pass, multiplication by $f'(h)$ is fused into the epilogue of the following GEMM that produces $\nabla_{h'} \mathcal{L}$ (Figure 9).

Theorem 1. Consider a sequence of GEMM-with-epilogue blocks followed by a final GEMM:

 $$ \begin{aligned}{\boldsymbol{h}_{\ell}}&{{}=\boldsymbol{x}_{\ell-1}\boldsymbol{W}_{\ell},}&{\quad\boldsymbol{x}_{\ell}[i,j]}&{{}=\boldsymbol{f}_{\ell}[i,j](\boldsymbol{h}_{\ell}[i,j]),}&{\quad\ell}&{{}=1,\ldots,L-1,}\\ {\boldsymbol{h}_{L}}&{{}=\boldsymbol{x}_{L-1}\boldsymbol{W}_{L}.}&{}&{{}}&{}\\ \end{aligned} $$ 

Assume each tile function  $ f_{\ell}[i,j] $ acts only on its corresponding GEMM output tile. Then the activation gradients can be computed with the same GEMM-with-epilogue structure:

 $$ \begin{array}{r l}{\nabla_{\boldsymbol{x}_{\ell-1}}\mathcal{L}=\nabla_{h_{\ell}}\mathcal{L}\boldsymbol{W}_{\ell}^{\top},\qquad\nabla_{h_{\ell-1}}\mathcal{L}[i,j]=\boldsymbol{g}_{\ell-1}[i,j]\big(\nabla_{\boldsymbol{x}_{\ell-1}}\mathcal{L}[i,j],~\boldsymbol{h}_{\ell-1}[i,j]\big),}&{\qquad\ell=L,\ldots,2,}\\ {\qquad\mathbf{\Pi}_{1},\mathbf{\Pi}_{2},\mathbf{\Pi}_{3}=\mathbf{a}\mathbf{w}\mathbf{r}^{\top},}\end{array} $$ 

 $$ \nabla_{x_{0}}\mathcal{L}=\nabla_{h_{1}}\mathcal{L}\boldsymbol{W}_{1}^{\top}. $$ 

Here  $ g_\ell[i,j] $ is the tile-local backward rule for  $ f_\ell[i,j] $: it maps the gradient of the epilogue output tile  $ x_\ell[i,j] $ to the gradient of the epilogue input tile  $ h_\ell[i,j] $. The weight gradients are GEMMs:

 $$ \nabla_{W_{\ell}}\mathcal{L}=\boldsymbol{x}_{\ell-1}^{\top}\nabla_{h_{\ell}}\mathcal{L},\qquad\ell=1,\ldots,L. $$ 

Thus, tile-local epilogues in the forward pass induce tile-local epilogues in the backward pass, while the surrounding linear maps remain GEMMs.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f73e671-79fb-42e1-a34c-bddf2c61f68b/markdown_1/imgs/img_in_image_box_216_115_1005_226.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A34Z%2F-1%2F%2Fd7efe8c0a6d3ec830c059d4b9fec397fab2de802fc6ee8dfb5bdc0990aca4718" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9: Forward and backward fusion for GEMM–epilogue blocks. Forward epilogues attach to the GEMM that produces their input, while backward epilogues attach to the GEMM that produces the gradient with respect to their output.</div> </div>


Proof sketch. For the GEMM  $ h_\ell = x_{\ell-1} W_\ell $, reverse-mode differentiation gives

 $$ \nabla_{x_{\ell-1}}\mathcal{L}=\nabla_{h_{\ell}}\mathcal{L}W_{\ell}^{\top},\qquad\nabla_{W_{\ell}}\mathcal{L}=x_{\ell-1}^{\top}\nabla_{h_{\ell}}\mathcal{L}, $$ 

which are both GEMMs. For the epilogue  $ \boldsymbol{x}_{\ell}[i,j] = \boldsymbol{f}_{\ell}[i,j](\boldsymbol{h}_{\ell}[i,j]) $, define the local backward rule by

 $$ \nabla_{h_{\ell}}\mathcal{L}[i,j]=g_{\ell}[i,j](\nabla_{x_{\ell}}\mathcal{L}[i,j],~h_{\ell}[i,j]). $$ 

Since each  $ f_{\ell}[i,j] $ depends only on its own tile, the corresponding  $ g_{\ell}[i,j] $ also acts only on that tile. The backward pass therefore introduces no new cross-tile communication and preserves the GEMM-with-epilogue structure.

RMSNorm backward. RMSNorm is the main case where the backward pass is not purely tile-local. Its backward rule introduces two reductions: a row-wise statistic needed for the input gradient, and a feature-wise reduction across rows for the RMSNorm weight gradient. A direct implementation computes both in a standalone RMSNorm backward kernel, requiring additional reads of activation-sized tensors. However, the row-wise statistic can be moved to a neighboring GEMM boundary. Consider

 $$ h_{0}=x W_{0},\qquad h_{1}=f(h_{0}),\qquad h_{2}=\operatorname{R M S N o r m}(h_{1},\gamma),\qquad y=h_{2}W_{1}. $$ 

RMSNorm backward requires the row-wise inner product

 $$ \boldsymbol{s}=\frac{1}{d}\operatorname{s u m}_{\mathrm{c o l s}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\boldsymbol{h}_{2}\right). $$ 

Using  $ \nabla_{h_2}\mathcal{L} = \nabla_y \mathcal{L} W_1^\top $ and  $ y = h_2 W_1 $, this statistic can be equivalently written as

 $$ \boldsymbol{s}=\frac{1}{d}\operatorname{s u m}_{\mathrm{c o l s}}\left(\nabla_{\boldsymbol{y}}\mathcal{L}\odot\boldsymbol{y}\right). $$ 

This identity changes where the statistic is computed. Instead of launching a standalone RMSNorm backward kernel to read  $ h_2 $ and  $ \nabla_{h_2} \mathcal{L} $, we accumulate the same row-wise quantity at a boundary where  $ y $ and  $ \nabla_y \mathcal{L} $ are already available, thereby exposing the computation to epilogue fusion.

In consecutive Transformer patterns, each GEMM epilogue can therefore accumulate the row-wise statistic needed by the preceding RMSNorm backward. The RMSNorm weight gradient is handled similarly by emitting tile partials for the reduction across rows. Overall, RMSNorm backward becomes GEMM-epilogue kernels plus lightweight auxiliary reductions over tile partials. We give the full derivation and kernel organization in Section A.2, with benchmarks in Figure 11.

### 3.3 Implementation

We implement CODA on top of CuTeDSL, which provides Python-level kernel authoring while retaining low-level control over details such as layouts and memory movement.

Data movement. Vector loads handle small broadcast operands such as RMSNorm weights. These values are staged once in shared memory and reused across subtiles. Tile loads handle larger operands such as residual activations, and uses Tensor Memory Accelerator transfers between global memory and shared memory, allowing data movement to overlap with epilogue computation. Stores follow similar tile-granular path for transformed outputs, saved intermediates, and reduction partials.

Local computation. Pairwise maps act on neighboring features, covering dimension-preserving operations such as RoPE, dimension-reducing operations such as SwiGLU, and dimension-expanding operations in the backward pass. When a map changes the feature dimension, the epilogue performs

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f73e671-79fb-42e1-a34c-bddf2c61f68b/markdown_2/imgs/img_in_chart_box_221_107_999_497.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A36Z%2F-1%2F%2F5cd5a558daaefb85869d4700091d7831fa291f2e243a288c69b9a2f8c830752b" alt="Image" width="63%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10: Kernel-level speedups on reparameterized Transformer kernels relative to cuBLAS with torch.compile. Raw GEMM baselines using PyTorch/cuBLAS and QuACK are included as reference ceilings, since they execute only the matrix multiplication and no epilogue work. the corresponding local layout adjustment, such as compacting dimension-reducing outputs or packing pairs of 16-bit values for dimension-expanding outputs.</div> </div>


Reductions. Tile-wise reductions follow the ownership of GEMM output fragments. Row-wise reductions are accumulated by the warp that owns the row. Column-wise reductions may span multiple warps, so each warp first produces a partial result, and these partials are combined through shared memory.

#### 3.3.1 LLM-Oriented Authoring

CODA is designed both for LLM workloads and for LLM-assisted authoring. Rather than asking a model to synthesize arbitrary CUDA or discover a hardware schedule from scratch, CODA exposes a constrained space of epilogue programs around expert-designed GEMM mainloops. Its primitives already encode efficient implementation strategies, so LLM-based authoring becomes a problem of composing vector loads, tile loads, pairwise maps, reductions, and stores for a given Transformer computation. This lightweight use of LLMs is complementary to prior work on kernel generation, which often relies on orchestration, search, execution feedback, or post-training [12, 16, 3, 10, 24].

Because CuTeDSL is relatively new, current models have limited exposure to its idioms. We therefore provide curated demonstrations for each abstraction. In practice, the repository itself acts as a growing demonstration set, with new kernels being written by adapting and composing existing examples.

Compositions. Transformer kernels often combine several epilogue operations, such as residual addition and RMSNorm scaling. Monolithic fused epilogues lead to large, repetitive implementations that are difficult to place in context. CODA instead represents each epilogue as a composition of reusable primitives: the LLM specifies the local epilogue program, while the library supplies the fixed GEMM mainloop and implementation pattern for each primitive. New fused kernels are therefore assembled from reusable building blocks instead of being rewritten from scratch.

## 4 Experiments

After the reparameterizations in Section 3.2, we obtain a compact benchmark suite of GEMM-plus-epilogue kernels spanning the Transformer++ forward and backward pass (Section C.1). The suite covers nearly all computation outside attention, embeddings, auxiliary reductions, and lightweight glue operations. We evaluate two implementations. CODA (LLM) uses Claude Code to generate most kernels from a written specification, curated examples, and a running log of implementation tips, with lightweight human supervision. CODA (human) is written by human programmers using the same high-level reparameterizations, but without access to the exact CODA primitive set.

We compare against cuBLAS with torch.compile, as well as optimized LLM kernel libraries including Liger Kernel [6] and FlashInfer [23]. Because our reparameterized kernels do not always

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2f73e671-79fb-42e1-a34c-bddf2c61f68b/markdown_3/imgs/img_in_chart_box_229_120_991_629.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-08T12%3A53%3A38Z%2F-1%2F%2F8bf840affe001cf49e444e07226959d74d46cce5ea1c35c51939f354e1979912" alt="Image" width="62%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 11: Block-level speedups for reparameterized Transformer kernel sequences, including auxiliary reductions and lightweight glue operations. Here, a layer denotes two consecutive GEMM-Residual-RMSNorm-GEMM blocks with the SwiGLU and RoPE activations, respectively.</div> </div>


have one-to-one counterparts in existing libraries, we compose the closest available optimized primitives and fall back to PyTorch operators as needed. We apply torch.compile to each method when compatible. Additional setup details are given in Section C.2.

Kernel Benchmarks. We first evaluate CODA at the individual-kernel level. Unless otherwise noted, we use square GEMM shapes with  $ M = N = K \in \{4096, 8192\} $. For cross-entropy kernels, we set the vocabulary dimension to 32768. For RoPE kernels, we use  $ N_{\text{rope}} = 3N $ to account for QKV-style projections and use precomputed cos and sin tables. $ ^4 $ For kernels that emit partial reductions, we benchmark only the fused GEMM kernel with reduction tile size 128; auxiliary reductions are included in the block-level benchmarks below. We benchmark functions using Triton's do_bench and show means and standard deviations across 30 runs.

We evaluate two groups of kernels from Section C.1. The first group consists of standard Transformer-style kernels, such as GEMM with RoPE, SwiGLU, or cross-entropy epilogues. These kernels have close counterparts in existing libraries, so we compare against cuBLAS with torch.compile, Liger Kernels, and FlashInfer when applicable. Results are shown in Figure 8.

The second group consists of reparameterized Transformer forward and backward kernels, which generally do not have one-to-one equivalents in existing libraries. For these kernels, we primarily compare against cuBLAS with torch.compile, and additionally report raw GEMM from PyTorch/cuBLAS and QuACK. $ ^{5} $ These raw GEMM omit epilogue work and therefore serve as reference ceilings for the attainable throughput. Results are shown in Figure 10.

Block Benchmarks. We next benchmark kernel sequences corresponding to Transformer sublayers and full layers, which we call blocks. We use hidden sizes in  $ \{2048, 4096, 8192\} $, roughly matching 1B, 7B, and 70B model scales, with FFN expansion rate 8/3 rounded to multiples of 256 and vocabulary size 32768. Unlike isolated kernel benchmarks, these measurements include auxiliary reductions and lightweight glue operations.

For the forward pass, we compare each reparameterized sequence against the closest available sequence of optimized operators. For the backward pass, the reparameterization changes the dependency structure: each sublayer emits partial statistics needed by the preceding RMSNorm backward. Individual backward sublayers therefore do not have direct PyTorch counterparts, so we report backward results at the full-layer level. In CODA, a layer consists of two consecutive GEMM-Residual-RMSNorm-GEMM blocks covering the SwiGLU and RoPE paths. Results are shown in Figure 11.

## 5 Conclusion and Limitations

CODA reparameterizes much of Transformer computation as GEMM epilogues, reducing memory-bound overhead while preserving GEMM efficiency. Its constrained abstraction supports high-performance kernels authored by both humans and LLMs.

Limitations. Our reparameterizations target a common Transformer architecture; extending them to broader model families is future work. CODA currently focuses on single-GPU kernels and does not yet address distributed execution. Finally, while reparameterization improves efficiency, it can obscure module boundaries and algorithmic semantics, making integration with framework-level abstractions more challenging.

### Acknowledgment

We thank Beshr Islam Bouli, Kaiming Cheng, Xinle Cheng, Ryan Chin, Tarushii Goel, Wentao Guo, Lucas Torroba Hennigen, Alicia Li, Mayank Mishra, Jyothish Pari, Caiming Xiong, Nicholas Yap, Tianyuan Zhang, and Adam Zweiger for helpful discussion. We gratefully acknowledge the support of the Schmidt Sciences AI2050 fellowship, the Google ML and Systems Junior Faculty Awards, the Google Research Scholar program, and the National Science Foundation (Award #2441872).

## References

[1] J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, et al. Pytorch 2: Faster machine learning through dynamic python bytecode transformation and graph compilation. In Proceedings of the 29th ACM international conference on architectural support for programming languages and operating systems, volume 2, pages 929–947, 2024.

[2] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, et al. {TVM}: An automated {End-to-End} optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18), pages 578–594, 2018.

[3] W. Chen, J. Zhu, Q. Fan, Y. Ma, and A. Zou. Cuda-llm: Llms can write efficient cuda kernels. arXiv preprint arXiv:2506.09092, 2025.

[4] Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding, and Y. Xie. Evt: Accelerating deep learning training with epilogue visitor tree. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3, pages 301–316, 2024.

[5] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

[6] P.-L. Hsu, Y. Dai, V. Kothapalli, Q. Song, S. Tang, S. Zhu, S. Shimizu, S. Sahni, H. Ning, and Y. Chen. Liger kernel: Efficient triton kernels for llm training. arXiv preprint arXiv:2410.10989, 2024.

[7] A. Ivanov, N. Dryden, T. Ben-Nun, S. Li, and T. Hoefler. Data movement is all you need: A case study on optimizing transformers. Proceedings of Machine Learning and Systems, 3:711–732, 2021.

[8] Z. Jia, O. Padon, J. Thomas, T. Warszawski, M. Zaharia, and A. Aiken. Taso: optimizing deep learning computation with automatic generation of graph substitutions. In Proceedings of the 27th ACM Symposium on Operating Systems Principles, pages 47–62, 2019.

[9] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with paged attention. In Proceedings of the 29th symposium on operating systems principles, pages 611–626, 2023.

[10] R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha. Towards robust agentic cuda kernel benchmarking, verification, and optimization. arXiv preprint arXiv:2509.14279, 2025.

[11] W. Liang, T. Liu, L. Wright, W. Constable, A. Gu, C.-C. Huang, I. Zhang, W. Feng, H. Huang, J. Wang, et al. Torchtitan: One-stop pytorch native solution for production ready llm pre-training. arXiv preprint arXiv:2410.06511, 2024.

[12] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini. Kernelbench: Can llms write efficient gpu kernels? arXiv preprint arXiv:2502.10517, 2025.

[13] B. Spector, J. Juravsky, S. Sul, O. Dugan, D. Lim, D. Fu, S. Arora, and C. Ré. Look ma, no bubbles! designing a low-latency megakernel for llama-1b, 2025.

[14] B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré. Thunderkittens: Simple, fast, and adorable ai kernels. arXiv preprint arXiv:2410.20399, 2024.

[15] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu. Roformer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.

[16] S. Su, X. Sun, X. Li, A. Wang, J. Li, and C. Shum. Cuda-l2: Surpassing cublas performance for matrix multiplication through reinforcement learning. arXiv preprint arXiv:2512.02551, 2025.

[17] S. H. Sul, S. Arora, B. F. Spector, and C. Ré. Parallelkittens: Systematic and practical simplification of multi-gpu ai kernels. arXiv preprint arXiv:2511.13940, 2025.

[18] V. Thakkar, P. Ramani, C. Cecka, A. Shivam, H. Lu, E. Yan, J. Kosaian, M. Hoemmen, H. Wu, A. Kerr, M. Nicely, D. Merrill, D. Blasig, A. Atluri, F. Qiao, P. Majcher, P. Springer, M. Hohnerbach, J. Wang, and M. Gupta. CUTLASS, Jan. 2023. URL https://github.com/NVIDIA/cutlass.

[19] P. Tillet, H.-T. Kung, and D. Cox. Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pages 10–19, 2019.

[20] L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, W. Xie, L. Ma, Y. Xia, J. Xue, F. Yang, et al. Tilelang: A composable tiled programming model for ai systems. arXiv preprint arXiv:2504.17577, 2025.

[21] E. Wijmans, B. Huval, A. Hertzberg, V. Koltun, and P. Krähenbühl. Cut your losses in large-vocabulary language models. In International Conference on Learning Representations, 2025.

[22] M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia. Mirage: A {Multi-Level} superoptimizer for tensor programs. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25), pages 21–38, 2025.

[23] Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy, et al. Flashinfer: Efficient and customizable attention engine for llm inference serving. Proceedings of Machine Learning and Systems, 7, 2025.

[24] M. Yuksekgonul, D. Koceja, X. Li, F. Bianchi, J. McCaleb, X. Wang, J. Kautz, Y. Choi, J. Zou, C. Guestrin, et al. Learning to discover at test time. arXiv preprint arXiv:2601.16175, 2026.

[25] L. Zheng, L. Yin, Z. Xie, C. L. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, et al. Sglang: Efficient execution of structured language model programs. Advances in neural information processing systems, 37:62557–62583, 2024.

### A Backward Pass

### A.1 Tile-wise Epilogue

Partition the GEMM output $h$ into tiles $h_{[i,j]}$. A tile-wise epilogue applies an independent transformation to each tile:

 $$ \boldsymbol{h}=\boldsymbol{x}\boldsymbol{W}_{0},\qquad\boldsymbol{h}^{\prime}=\begin{bmatrix}\boldsymbol{f}[0,0]\left(\boldsymbol{h}[0,0]\right)&\cdots&\boldsymbol{f}[0,N]\left(\boldsymbol{h}[0,N]\right)\\\vdots&\ddots&\vdots\\\boldsymbol{f}[M,0]\left(\boldsymbol{h}[M,0]\right)&\cdots&\boldsymbol{f}[M,N]\left(\boldsymbol{h}[M,N]\right)\end{bmatrix},\qquad\boldsymbol{y}=\boldsymbol{h}^{\prime}\boldsymbol{W}_{1}. $$ 

The backward pass has the same block structure.

 $$ \nabla_{h^{\prime}}\mathcal{L}=\nabla_{\mathbf{y}}\mathcal{L}\mathbf{W}_{1}^{\top},\qquad\nabla_{h}\mathcal{L}=\left[\begin{matrix}{\mathbf{g}[0,0]\left(\nabla_{h^{\prime}}\mathcal{L}[0,0]\right)}&{\cdots}&{\mathbf{g}[0,N]\left(\nabla_{h^{\prime}}\mathcal{L}[0,N]\right)}\\ {\vdots}&{\ddots}&{\vdots}\\ {\mathbf{g}[M,0]\left(\nabla_{h^{\prime}}\mathcal{L}[M,0]\right)}&{\cdots}&{\mathbf{g}[M,N]\left(\nabla_{h^{\prime}}\mathcal{L}[M,N]\right)}\\ \end{matrix}\right],\qquad\nabla_{\mathbf{x}}\mathcal{L}=\nabla_{h}\mathcal{L}\mathbf{W}_{0}^{\top}. $$ 

Here each  $ g[i,j] $ is the local backward rule for the corresponding tile:

 $$ \begin{array}{r}{\boldsymbol{g}[i,j](\Delta)=\mathrm{u n v e c}\Big(\boldsymbol{J}_{[i,j]}^{\top}\mathrm{v e c}(\Delta)\Big),\qquad\boldsymbol{J}_{[i,j]}=\frac{\partial\mathrm{v e c}\left(f[i,j]\left(\boldsymbol{h}[i,j]\right)\right)}{\partial\mathrm{v e c}\left(\boldsymbol{h}[i,j]\right)}.}\end{array} $$ 

Thus, each gradient tile depends only on the corresponding forward tile and upstream gradient tile. No cross-tile communication is introduced, so the backward operation remains tile-local and can be implemented as a GEMM epilogue. As shown in Figure 9, the only structural change is the direction of fusion: forward epilogues are fused into the GEMM that produces their input, while backward epilogues are fused into the GEMM that produces the gradient with respect to their output.

### A.2 GEMM-RMSNorm-GEMM Backward Pass

We now describe the backward pass for the GEMM-epilogue-RMSNorm-GEMM pattern. RMSNorm is the first case where the backward pass is not purely tile-local. The reason is simple: RMSNorm contains a row-wise normalization factor, so its backward pass needs a row-wise statistic. In addition, the RMSNorm weight  $ \gamma $ is shared across rows, so its gradient requires a reduction across the row dimension. The goal of this section is to show that these are the only non-local pieces. Everything else can still be fused into GEMM epilogues, with the non-local pieces handled by lightweight reductions over tile partials.

Consider the forward computation

 $$ h_{0}=x W_{0},\qquad h_{1}=f(h_{0}),\qquad h_{2}=\operatorname{R M S N o r m}(h_{1},\gamma),\qquad y=h_{2}W_{1}. $$ 

Let  $ r $ be the row-wise inverse RMS factor. We write  $ \overline{r} = r1^\top $ and  $ \overline{\gamma} = 1\gamma^\top $ for the broadcasts of  $ r $ and  $ \gamma $ to the shape of  $ h_1 $. Then

 $$ h_{2}=\overline{{\boldsymbol{r}}}\odot\boldsymbol{h}_{1}\odot\overline{{\boldsymbol{\gamma}}}. $$ 

Given the upstream gradient  $ \nabla_y \mathcal{L} $, the first backward operation is the GEMM

 $$ \nabla_{h_{2}}\mathcal{L}=\nabla_{y}\mathcal{L}W_{1}^{\top}. $$ 

The RMSNorm backward can be written as

 $$ \begin{aligned}\nabla_{\boldsymbol{h}_{1}}\mathcal{L}&=\overline{\boldsymbol{r}}\odot\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\overline{\boldsymbol{\gamma}}-\overline{\boldsymbol{r}}\odot\boldsymbol{h}_{1}\odot\overline{\boldsymbol{s}}\right),\\\nabla_{\boldsymbol{\gamma}}\mathcal{L}&=\operatorname{sum}_{\mathrm{rows}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\boldsymbol{h}_{1}\odot\overline{\boldsymbol{r}}\right),\end{aligned} $$ 

where  $ \overline{s} = s1^{\top} $ broadcasts one scalar per row. The row-wise statistic s is

 $$ \begin{aligned}\boldsymbol{s}&=\frac{1}{d}\odot\boldsymbol{r}\odot\operatorname{sum}_{\mathrm{c o l s}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\overline{\boldsymbol{\gamma}}\odot\boldsymbol{h}_{1}\right),\\&=\frac{1}{d}\operatorname{sum}_{\mathrm{c o l s}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\overline{\boldsymbol{r}}\odot\overline{\boldsymbol{\gamma}}\odot\boldsymbol{h}_{1}\right),\\&=\frac{1}{d}\operatorname{sum}_{\mathrm{c o l s}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\boldsymbol{h}_{2}\right),\\ \end{aligned} $$ 

where $d$ is the hidden dimension. This expression identifies the two non-local operations in RMSNorm backward. The statistic $s$ is a reduction across columns, producing one scalar per row. The weight gradient $\nabla_{\gamma}\mathcal{L}$ is a reduction across rows, producing one scalar per hidden feature.

A standalone RMSNorm backward kernel would compute these reductions by reading activation-sized tensors. The key observation is that the row-wise statistic  $ s $ can be moved to a different boundary. Using  $ \nabla_{h_2} \mathcal{L} = \nabla_y \mathcal{L} W_1^\top $ and  $ y = h_2 W_1 $, we have

 $$ \begin{aligned}\boldsymbol{s}&=\frac{1}{d}\operatorname{sum}_{\mathrm{cols}}\left(\nabla_{\boldsymbol{h}_{2}}\mathcal{L}\odot\boldsymbol{h}_{2}\right),\\&=\frac{1}{d}\operatorname{sum}_{\mathrm{cols}}\left(\left(\nabla_{\boldsymbol{y}}\mathcal{L}\boldsymbol{W}_{1}^{\top}\right)\odot\boldsymbol{h}_{2}\right)\\&=\frac{1}{d}\operatorname{diag}\left(\left(\nabla_{\boldsymbol{y}}\mathcal{L}\boldsymbol{W}_{1}^{\top}\right)\boldsymbol{h}_{2}^{\top}\right)\\&=\frac{1}{d}\operatorname{diag}\left(\nabla_{\boldsymbol{y}}\mathcal{L}\left(\boldsymbol{h}_{2}\boldsymbol{W}_{1}\right)^{\top}\right)\\&=\frac{1}{d}\operatorname{sum}_{\mathrm{cols}}\left(\nabla_{\boldsymbol{y}}\mathcal{L}\odot\left(\boldsymbol{h}_{2}\boldsymbol{W}_{1}\right)\right)\\&=\frac{1}{d}\operatorname{sum}_{\mathrm{output}}\left(\nabla_{\boldsymbol{y}}\mathcal{L}\odot\boldsymbol{y}\right).\\ \end{aligned} $$ 

Intuitively, the RMSNorm backward needs the inner product between an activation and its gradient along each row. The identity above says that this inner product can be computed either before or after the following GEMM. This lets us compute the statistic at a boundary where  $ \boldsymbol{y} $ and  $ \nabla_{\boldsymbol{y}} \mathcal{L} $ are already available.

This is useful because Transformer layers contain consecutive GEMM–epilogue–RMSNorm–GEMM patterns. During the backward pass of one pattern, the GEMM that produces  $ \nabla_x \mathcal{L} $ already has access to both x and  $ \nabla_x \mathcal{L} $. Since this x is the output of the preceding pattern, the epilogue of the current pattern can accumulate the RMSNorm statistic needed by the preceding pattern:

 $$ \widehat{\mathbf{s}}_{\mathrm{p r e v}}=\mathrm{r e d u c e T i l e}_{\mathrm{c o l s}}\left(\mathbf{x}\odot\nabla_{\mathbf{x}}\mathcal{L}\right),\qquad\mathbf{s}_{\mathrm{p r e v}}=\frac{1}{d}\mathrm{r e d u c e}\left(\widehat{\mathbf{s}}_{\mathrm{p r e v}}\right). $$ 

Thus, each pattern computes the row-wise RMSNorm backward statistic required by the pattern before it. The reduction is still present, but it is now a small reduction over tile partials rather than a standalone activation-sized RMSNorm backward kernel.

The RMSNorm weight gradient is handled similarly, except that its reduction is across rows rather than columns. We accumulate tile partials in the RMSNorm backward epilogue:

 $$ \begin{array}{r}{\widehat{\nabla_{\gamma}\mathcal{L}}=\mathrm{r e d u c e T i l e}_{\mathrm{r o w s}}\left(\nabla_{h_{2}}\mathcal{L}\odot\boldsymbol{h}_{1}\odot\overline{{\boldsymbol{r}}}\right),\qquad\nabla_{\gamma}\mathcal{L}=\mathrm{r e d u c e}_{\mathrm{r o w s}}\left(\widehat{\nabla_{\gamma}\mathcal{L}}\right).}\end{array} $$ 

Putting these pieces together, the backward pass is organized as follows:

GEMM 1:

 $$ \nabla_{h_{2}}\mathcal{L}=\nabla_{y}\mathcal{L}\boldsymbol{W}_{1}^{\top}, $$ 

 $$ \begin{array}{r l}{\mathrm{E p i l o g u e~1:}}&{{}\nabla_{h_{1}}\mathcal{L}=\overline{{\boldsymbol{r}}}\odot\left(\nabla_{h_{2}}\mathcal{L}\odot\overline{{\boldsymbol{\gamma}}}-h_{1}\odot\overline{{\boldsymbol{r}}}\odot\overline{{\boldsymbol{s}}}\right),}\end{array} $$ 

 $$ \nabla_{h_{0}}\mathcal{L}=g(\nabla_{h_{1}}\mathcal{L}), $$ 

 $$ \begin{array}{r}{\widehat{\nabla_{\gamma}\mathcal{L}}=\mathrm{r e d u c e T i l e}_{\mathrm{r o w s}}\left(\nabla_{h_{2}}\mathcal{L}\odot\boldsymbol{h}_{1}\odot\overline{{\boldsymbol{r}}}\right),}\end{array} $$ 

GEMM 2:

 $$ \nabla_{x}\mathcal{L}=\nabla_{h_{0}}\mathcal{L}\boldsymbol{W}_{0}^{\top}, $$ 

Epilogue 2:

 $$ \begin{array}{r}{\widehat{\boldsymbol s}_{\mathrm{p r e v}}=\mathrm{r e d u c e T i l e}_{\mathrm{c o l s}}\left(\boldsymbol x\odot\nabla_{\boldsymbol x}\mathcal{L}\right),}\end{array} $$ 

Auxiliary reductions:

 $$ \boldsymbol{s}_{\mathrm{p r e v}}=\frac{1}{d}\mathrm{r e d u c e}_{\mathrm{c o l s}}\left(\widehat{\boldsymbol{s}}_{\mathrm{p r e v}}\right), $$ 

 $$ \begin{array}{r}{\nabla_{\gamma}\mathcal{L}=\mathrm{r e d u c e_{r o w s}}\left(\widehat{\nabla_{\gamma}\mathcal{L}}\right).}\end{array} $$ 

Here g denotes the tile-local backward rule for the epilogue f. The statistic s used in Epilogue 1 is assumed to have already been accumulated by the following pattern in the backward order.

Finally, the output of a pattern often passes through another epilogue before the next pattern begins:

 $$ \boldsymbol{h}_{0}=\boldsymbol{x}\boldsymbol{W}_{0},\qquad\boldsymbol{h}_{1}=f_{0}(\boldsymbol{h}_{0}),\qquad\boldsymbol{h}_{2}=\mathrm{R M S N o r m}(\boldsymbol{h}_{1},\gamma),\qquad\boldsymbol{h}_{3}=\boldsymbol{h}_{2}\boldsymbol{W}_{1}\qquad\boldsymbol{y}=f_{1}(\boldsymbol{h}_{3}). $$ 

In this case, the statistic should be accumulated using the pre-epilogue tensor  $ h_{3} $ and its gradient. The backward rule for  $ f_{1} $ is tile-local, so it can be fused before accumulating the statistic:

GEMM 2:

 $$ \nabla_{\pmb{x}}\mathcal{L}=\nabla_{h_{0}}\mathcal{L}\pmb{W}_{0}^{\top}, $$ 

Epilogue 2:

 $$ \nabla_{\overleftarrow{h_{3}}}\mathcal{L}=\overleftarrow{f_{1}}(\nabla_{x}\mathcal{L}), $$ 

 $$ \widehat{\boldsymbol{s}}_{\mathrm{p r e v}}=\mathrm{r e d u c e T i l e}_{\mathrm{c o l s}}\left(\overleftarrow{\boldsymbol{h}}_{3}\odot\nabla_{\overleftarrow{\boldsymbol{h}}_{3}}\mathcal{L}\right) $$ 

Here  $ \overleftarrow{h}_{3} $ denotes the pre-epilogue GEMM output from the preceding pattern, and  $ \overleftarrow{f}_{1} $ denotes the local backward rule for its following epilogue. This case preserves the same structure: apply the local backward epilogue first, then accumulate the row-wise statistic from the pre-epilogue activation and its gradient.

Overall, this organization removes the activation-sized RMSNorm backward kernel. The remaining non-local work consists only of reductions over tile partials: a column reduction for the row-wise RMSNorm statistic, and a row reduction for the RMSNorm weight gradient. The GEMMs and local backward updates are fused into GEMM epilogues, preserving the same GEMM-plus-epilogue structure used in the forward pass.

### B CODA

### B.1 Epilogue Template

--- Mainloop ---
# ....
# --- Pre-loop: visitor tree entry points ---
epilogue.consumer_begin(...)
epilogue.producer_begin(...)

# --- Main loop: epilogue tiles ---
for epidx in range(num_epi_tiles):
    # Per-tile visitor entry
    epilogue.consumer_begin_loop(...)
    # Producer-side async load (e.g., TMA)
    epilogue.producer_tma_load(...)
    # Core epilogue computation
    rD = load_accumulator_fragment(...)
    epilogue.consumer_visit(rD, ...)
    # Registers -> shared memory
    store_regs_to_smem(...)
    # Pre-store visitor hook
    epilogue.consumer_smem_store(...)
    tma_store_from_smem_to_gmem(...)
    epilogue.consumer_tma_store(...)
    # Per-tile visitor exit
    epilogue.consumer_end_loop(gmem_coord)

# --- Post-loop: visitor tree finalization ---
epilogue.consumer_end(...)

<div style="text-align: center;"><div style="text-align: center;">Listing 1: Epilogue Kernel Abstraction.</div> </div>


### B.2 Epilogue Example

def _create_mean_sq_reduction_op(element_type, inv_block_size):
    """Create a reduction op that accumulates mean of squares:  $ acc + val^{2} * inv\_block\_size $. $
    inv_block_size.

    The combine_fn squares each new element and scales by 1/block_size before adding to the accumulator. The warp-level reduction uses standard addition since partial sums are already accumulated and scaled.
    """
    init_value = element_type(0.)
    inv_bs = element_type(inv_block_size)
    _sq_combine = lambda x, y: x + y * y * inv_bs

_add_wrp = lambda tree_x, tree_y: pytree.tree_map(operator.add, tree_x, tree_y)

return BlockReductionOp(
    combine_fn=lambda tree_x, tree_y: pytree.tree_map(_sq_combine, tree_x, tree_y),
    reduce_ssa=None,
    reduce_wrp=lambda xs: pytree.tree_map(
        lambda x: cute.arch.warp_reduction(
            x,
            op=add_wrp,
            threads_in_group=HOPPER_WARP_REDUCTION_WIDTH,
        ),
        xs,
    ),
    init_value=init_value,
)

class EVTRowVecMulPostAct(EpilogueVisitorTree):
    """
    Loads a per-N row vector W (cp.async to smem, then s2r), multiplies the accumulator by W into a separate register tile, and stores that scaled tile to a side output mPostAct via TMA. tRS_rD itself is left unchanged so the main D output (the unscaled GEMM result) is unaffected.
    This mirrors the rowvec=norm_weight side-output path of trainstation's 'gemm_partial_rms_fwd', kept local to this kernel rather than as a general-purpose rapier EVT.
    Inputs:
        - GEMM output (in registers): [M x N], unchanged by this op
        - mRowVec: [L, N] - RMSNorm weight, broadcast along M
    Outputs:
        - mPostAct: [M x N] = D * W (side output, written via TMA)
    """
    @struct_utils.mlir_namedtuple
    class EpilogueArguments(NamedTuple):
        mPostAct: cute.Tensor | None
        mRowVec: cute.Tensor | None
    @struct_utils.register_pytree_dataclass
    @dataclass
    class EpilogueParams(EpilogueVisitorTree.EpilogueParams):
        mPostAct: cute.Tensor | None
        mRowVec: cute.Tensor | None
        epi_tma_atom: cute.CopyAtom
        epi_gmem_layout: cutlass.utils.LayoutEnum
        epi_smem_layout_staged: cute.Layout
    @struct_utils.register_pytree_dataclass
    @dataclass
    @dataclass
    class EpilogueTensorsSMem(EpilogueVisitorTree.EpilogueTensorsSMem):
        sPostAct: cute.Tensor | None
        sRowVec: cute.Tensor | None
    @struct_utils.register_pytree_dataclass
    @dataclass
    class EpilogueTensors(EpilogueVisitorTree.EpilogueTensors):
        tDsPostAct: cute.Tensor
        tDgPostAct: cute.Tensor
        tRS_sPostAct: cute.Tensor
        epi_tma_atom: cute.CopyAtom
        tiled_copy_postact_r2s: cute.TiledCopy
        tDsRowVec: cute.Tensor | None
    @struct_utils.register_pytree_dataclass
    @dataclass
    class EpilogueTensorsLoop(EpilogueVisitorTree.EpilogueTensorsLoop):
        tDsPostAct: cute.Tensor
        tDgPostAct: cute.Tensor
        tRS_rPostAct: cute.Tensor
        tRS_sPostAct: cute.Tensor
        epi_tma_atom: cute.CopyAtom
        tiled_copy_postact_r2s: cute.TiledCopy
        tDrRowVec_epi: cute.Tensor | None
    @struct_utils.register_pytree_dataclass
    @dataclass
    class EpiloguePipelines(EpilogueVisitorTree.EpiloguePipelines):
        pass

92

def __init__(
    self,
    acc_dtype: type[cute.Numeric],
    post_act_dtype: type[cute.Numeric],
    tile_shape_mnk: tuple[int, int, int],
    buffer_align_bytes: int,
    ) -> None:
    super().__init__(
        self.arch = 90
        self.acc_dtype = acc_dtype
        self.post_act_dtype = post_act_dtype
        self.container_dtype = post_act_dtype
        self.tile_shape_mnk = tile_shape_mnk
        self.buffer_align_bytes = buffer_align_bytes
    @cute.jit
    def to_underlying_arguments(
        self,
        epi_tile: cute.Tile,
        epi_stage: int,
        epi_load_stage: int,
        epi_args: EpilogueArguments,
    ) -> EpilogueParams:

    if cutlass.const_expr(epi_args.mPostAct is not None):
        mPostAct = misc_utils.static_assert_is_Tensor(epi_args.mPostAct)
        misc_utils.static_assert(get_dtype(mPostAct) is self.container_dtype)
        (
            epi_gmem_layout,
            epi_smem_layout_staged,
            epi_tma_atom,
            epi_tma_tensor,
        ) = epilogue_utils.prepare_tma(
            tma_op="s2g",
            epi_tile=epi_tile,
            epi_stage=epi_stage,
            epi_tensor=mPostAct,
        )

    if cutlass.const_expr(epi_args.mRowVec is not None):
        misc_utils.static_assert(epi_args.mPostAct is not None)
        mRowVec = misc_utils.static_assert_is_Tensor(epi_args.mRowVec)
        mRowVec = layout_utils.assumed_align_stride(
            mRowVec,
            assumed_align=4,
        )
        else:
        mRowVec = None

    return self.EpilogueParams(
        mPostAct=epi_tma_tensor,
        mRowVec=mRowVec,
        epi_tma_atom=epi_tma_atom,
        epi_gmem_layout=epi_gmem_layout,
        epi_smem_layout_staged=epi_smem_layout_staged,
    )

@cute.jit
def prefetch_tma_descriptors(
    self,
    epi_params: EpilogueParams,
    ) -> None:
    cute.nvgpu.cpasync.prefetch_descriptor(epi_params.epi_tma_atom)

@cute.jit
def consumer_begin(
    self,
    tile_copy_r2s: cute.TiledCopy,
    tile_coord_mnkl: cute.Coord,
    tidx: cute.Int32,
    tiled_mma: cute.TiledMma,
    tRS_rD_layout: cute.Layout,
    epi_tile: cute.Tile,
    epi_num_threads: int,
    epi_num_matrices: int,
    epi_barrier: cutlass.pipeline.NamedBarrier,
    epi_params: EpilogueParams,
    epi_tensors_smem: EpilogueTensorsSMem,
) -> EpilogueTensors:

Side output (PostAct) TMA setup
mPostAct = misc_utils.static_assert_is_Tensor(epi_params.mPostAct)
sPostAct = misc_utils.static_assert_is_Tensor(epi_sensors.smem.sPostAct)
tiled_copy_postact_r2s, , , tRS_sPostAct = epilogue_utils.prepare_copy_r2s_sm90(
tiled_copy_r2s = tiled_copy_r2s,
tidx = tidx,
dst = sPostAct,
epi_layout = epi_params.epi_gmem_layout,
epi_dtype = self.container_dtype,
acc_dtype = self.acc_dtype,
gPostAct = mPostAct[None, None, batch_idx]
gPostAct = cute_local_tile(gPostAct, (tile_M, tile_N), (m_idx, n_idx))
gPostAct = cute_zipped_divide(gPostAct, epi_tile)

tDsPostAct, tDgPostAct = cute_nvgpu.cpasync_tma_partition(
atom = epi_params.epi_tma_atom,
cta_coord = 0,
cta_layout = cute_make_layout(1),
smem_tensor = cute_group_modes(sPostAct, 0, cute_rank(sPostAct) - 1),
gmem_tensor = cute_group_modes(gPostAct, 0, cute_rank(gPostAct) - 1),

# RowVec cp.async load (per-N broadcast across M)
if cutlass.const_expr(epi_params.mRowVec is not None):
    mRowVec = misc_utils.static_assert_is_Tensor(epi_params.mRowVec)
    sRowVec = misc_utils.static_assert_is_Tensor(epi_sensors.smem.sRowVec)
    mRowVec = mRowVec[batch_idx, None]
    gRowVec = cute_local_tile(mRowVec, (tile_N, ), (n_idx,))
    cRowVec = cute_make_identity_tensor(tile_N)
    limit_n = min(mRowVec.shape[0] - n_idx * tile_N, tile_N)
    memory_utils.g2s_copy_id(
        src = gRowVec,
        dst = sRowVec,
        crd = cRowVec,
        shape = (limit_n, ),
        num_threads = epi_num_threads,
        thread_index = tidx,
    )
    sRowVec_view_layout = cute_make_layout(
        shape = (tile_M, tile_N),
        stride = (0, 1),
    )
    sRowVec_view = cute_make_tensor(
        iterator = sRowVec.iterator,
        layout = sRowVec_view_layout,
    )
    tDsRowVec = thr_copy_r2s.partition_S(
        cute_flat_divide(sRowVec_view, epi_tile)
    )
    cute_arch_cp_async_commit_group()
    cute_arch_cp_async_wait_group(0)
    epi_barrier.arrive_and_wait()
    else:
        tDsRowVec = None
    return self.EpilogueTensors(
        tDsPostAct = tDsPostAct,
        tDgPostAct = tDgPostAct,
        tRS_sPostAct = tRS_sPostAct,
        epi_tma_atom = epi_params.epi_tma_atom,
        tiled_copy_postact_r2s = tiled_copy_postact_r2s,
        tDsRowVec = tDsRowVec,
    )

@cute.jit
def consumer_end(
    self,
    tiled_copy_r2s = cute_TiledCopy,
    tile_coord_mnkl = cute_Coord,
    tidx: cute_Int32,
    shape_mnkl = cute_Shape,
    epi_tile = cute_Tile,
    epi_num_threads = int,
    epi_barrier = cutlass.pipeline_NamedBarrier,
    epi_params = EpilogueParams,
)

epi_sensors: EpilogueTensors,
epi_tensors_smem: EpilogueTensorsSMem,
) -> None:
pass

@cute.jit
def consumer_begin_loop(
    self,
    epi_coord: cute_Coord,
    epi_params: EpilogueParams,
    epi_tensors: EpilogueTensors,
    epi_pipelines: EpiloguePipelines,
) -> tuple[EpilogueTensorsLoop, EpiloguePipelines]:

if cutlass.const_expr(epi_tensors.tDsRowVec is not None):
    tDsRowVec = misc_utils.static_assert_is_Tensor(epi_tensors.tDsRowVec)
    tDsRowVec_cur = cute_group_modes(tDsRowVec, 3, cute_rank(tDsRowVec))
    tDsRowVec_cur = tDsRowVec_cur[None, None, None, epi_coord]
    tDsRowVec_cvt = memory_utils.s2r_copy_1d(tDsRowVec_cur, dtype=self.acc_dtype)
    else:
        tDsRowVec_cvt = None

    return (
        self.EpilogueTensorsLoop(
            tDsPostAct=epi_tensors.tDsPostAct,
            tDsPostAct=epi_tensors.tDsPostAct,
            tDsPostAct=None,
            tRS_sPostAct=epi_tensors.tRS_sPostAct,
            epi_tma_atom=epi_tensors.epi_tma_atom,
            tled_copy_postact_r2s=epi_tensors.tled_copy_postact_r2s,
            tDsRowVec_epi=tDsRowVec_cvt,
        ),
        self.EpiloguePipelines(),
)

@cute.jit
def consumer_visit(
    self,
    tRS_rD: cute_Tensor,
    shape_mnk: cute_Shape,
    epi_params: EpilogueParams,
    epi_tensors_loop: EpilogueTensorsLoop,
) -> EpilogueTensorsLoop:

tRS_rPostAct = creation_utils.allocate_tensor_like(
    tensor=tRS_rD,
    memspace="rmem",
    smem_allocator=None,
    dtype=self.acc_dtype,
)

if cutlass.const_expr(self.arch < 100):
    if cutlass.const_expr(epi_tensors_loop.tDsRowVec_epi is not None):
        tDsRowVec_epi = misc_utils.static_assert_is_Tensor(epi_tensors_loop.tDsRowVec_epi)
        for i in cutlass.range_constexpr(cute.size(tRS_rPostAct)):
            tRS_rPostAct[i] = tRS_rD[i] * tDsRowVec_epi[i]
        else:
            for i in cutlass.range_constexpr(cute.size(tRS_rPostAct)):
                tRS_rPostAct[i] = tRS_rD[i]

    else:
        raise NotImplementedError

    tRS_rPostAct = dtype_utils.convert(
        tRS_rPostAct,
        dtype=self.post_act_dtype,
    )

    return self.EpilogueTensorsLoop(
        tDsPostAct=epi_tensors_loop.tDsPostAct,
        tDsPostAct=epi_tensors_loop.tDsPostAct,
        tDsPostAct=episensors_loop.tDsPostAct,
        tRS_rPostAct=tRS_rPostAct,
        tRS_sPostAct=episensors_loop.tRS_sPostAct,
        epis_tma_atom=episensors_loop.epis_tma_atom,
        tiled_copy_postact_r2s=episensors_loop.tiled_copy_postact_r2s,
        tDsRowVec_epi=episensors_loop.tDsRowVec_epi,
)

@cute.jit
def consumer_smem_store(
    self,
    epi_coord: cute_Coord,

35
epi_buffer: cute.Int32,
36
epi_params: EpilogueParams,
37
epi_tensors_loop: EpilogueTensorsLoop,
38
-> None:
39
tiled_copy = epi_tensors_loop.tiled_copy.postact_r2s
40
tRS_rPostAct = misc_utils.static.assert_is_Tensor(epi_tensors_loop.tRS_rPostAct_tRS_sPostAct = misc_utils.static.assert_is_Tensor(epi_tensors_loop.tRS_sPostAct_src = tiled_copy.retile(tRS_rPostAct)
41
dst = tRS_sPostAct[None, None, None, epi_buffer]
42
cute.copy(atom=tiled_copy, src=src, dst=dst)
43
@cute.jit
def consumer_tma_store(
    self,
    epi_coord: cute.Coord,
    epi_buffer: cute.Int32,
    epi_params: EpilogueParams,
    epi_tensors_loop: EpilogueTensorsLoop,
    -> None:
    atom = epi_tensors_loop.epi_tma_atom
    tDsPostAct = misc_utils.static.assert_is_Tensor(epi_tensors_loop.tDsPostAct)
    tDgPostAct = misc_utils.static.assert_is_Tensor(epi_tensors_loop.tDgPostAct)
    src = tDsPostAct[None, epi_buffer]
    dst = tDgPostAct[None, epi_coord]
    cute.copy(atom=atom, src=src, dst=dst)
44
@cute.jit
def get_smem_struct(
    self,
    epi_load_stage: int,
    epi_num_threads: int,
    epi_params: EpilogueParams,
    -> type[EpilogueSharedStorage]:
    if cutlass.const_expr(epi_params.mPostAct is not None):
        post_act_smem_size = cute.cosize(epi_params.epi_smem_layout_staged)
    else:
        post_act_smem_size = 0
    if cutlass.const_expr(epi_params.mRowVec is not None):
        mRowVec = misc_utils.static.assert_is_Tensor(epi_params.mRowVec)
        row_vec_dtype = get_dtype(mRowVec)
        row_vec_smem_size = epilogue_utils.get_smem_size_vector(
            mTensor = mRowVec,
            epi_tile = self.tile_shape_mnk[1],
            epi_num_threads = epi_num_threads,
        else:
        row_vec_dtype = cute.Float32
        row_vec_smem_size = 0
    @cute.struct
    class SharedStorage(EpilogueSharedStorage):
        sPostAct: cute.struct.Align[cute.struct.MemRange[self.container_dtype, post_act_smem_size], self.buffer_align_bytes]
        sRowVec: cute.struct.Align[cute.struct.MemRange[row_vec_dtype, row_vec_smem_size], 16]
    return SharedStorage
@cute.jit
def get_smem_tensors(
    self,
    storage: EpilogueSharedStorage,
    epi_num_threads: int,
    epi_params: EpilogueParams,
    -> EpilogueTensorsSMem:
    if cutlass.const_expr(epi_params.mPostAct is not None):
        sPostAct = storage.sPostAct.get_tensor(
            epi_params.epi_smem_layout_staged_outer,
            swizzle = epi_params.epi_smem_layout_staged_inner,
        )
    else:
        sPostAct = None
    if cutlass.const_expr(epi_params.mRowVec is not None):
        sRowVec_layout = cute.make_layout(self.tile_shape_mnk[1])
        sRowVec = storage.sRowVec.get_tensor(sRowVec_layout)
    else:
        sRowVec = None

return self.EpilogueTensorsSMem(
    sPostAct=sPostAct,
    sRowVec=sRowVec,
)
@cute.jit
def get_smem_bytes_per_stage(
    self,
    epi_tile: cute_Tile,
    epi_num_threads: int,
    epi_args: EpilogueArguments,
) -> tuple[int, int, int];
epi_smem_bytes_fixed = 0
epi_smem_bytes_per_stage_cst = 0
epi_smem_bytes_per_stage_pld = 0

if cutlass.const_expr(epi_args.mPostAct is not None):
    mPostAct = misc_utils.static_assert_is_Tensor(epi_args.mPostAct)
    misc_utils.static_assert(get_dtype(mPostAct) is self.container_dtype)
    epi_smem_bytes_per_stage_cst = epi_smem_bytes_per_stage_cst + (
        epilogue_utils.get_epi_smem_bytes_per_stage_matrix(
            mTensor=mPostAct,
            epi_tile=epi_tile,
        )
    )
    if cutlass.const_expr(epi_args.mRowVec is not None):
        mRowVec = misc_utils.static_assert_is_Tensor(epi_args.mRowVec)
        epi_smem_bytes_fixed = epi_smem_bytes_fixed + (
            epilogue_utils.get_epi_smem_bytes_per_stage_fixed_vector(
            mTensor=mRowVec,
            epi_tile=self.tile_shape_mnk[1],
            epi_num_threads=epi_num_threads,
        )
    return (
        epi_smem_bytes_fixed,
        epi_smem_bytes_per_stage_cst,
        epi_smem_bytes_per_stage_pld,
    )

def prepare_epilogue()
    shape_mnkl: tuple[int, int, int],
    tile_shape_mn: tuple[int, int],
    C: torch.Tensor,
    S: torch.Tensor,
    W: torch.Tensor,
    O: torch.Tensor,
) -> tuple[
    Callable[..., EpilogueVisitorTree],
    EpilogueVisitorTree.EpilogueArguments,
    dict,
    tuple,
]

"""Prepare epilogue for GEMM with residual, partial mean-of-squares, and fused per-N RMSNorm-weight scaling - mirrors trainstation's 'gemm_partial_rms_fwd'."
    Composes three EVT visitors:
    1. EVTResidual: D = acc + C
    2. EVTColBlockReductionStore: S[m, nb] = mean(D[m, nb*bs:(nb+1)*bs]^{-2})
    3. EVTRowVecMulPostAct (local): O[m, n] = D[m, n] * W[n], side output via TMA
    The partial sum-of-squares is computed on the *unscaled* D, so a downstream rstd reduction sees the GEMM output before W is applied. tRS_rD is preserved so the main D output is also unscaled.
    Args:
        shape_mnkl: Problem shape (M, N, K, L) where L is batch dimension.
        tile_shape_mn: CTA tile shape (tile_M, tile_N).
        C: Residual matrix of shape (M, N).
        S: Output for partial mean-of-squares of shape (M, num_blocks) in fp32.
        W: RMSNorm weight of shape (N,), broadcast across M.
        O: Output of shape (M, N) for D * W.
    Returns:
        Tuple of (epi_cls, epi_args, epi_outs, epi_keys).
    M, N, K, L = shape_mnkl

epi_dtype = torch2cute_dtype_map[C.dtype]
post_act_dtype = torch2cute_dtype_map[O.dtype]

epi_cls = lambda acc_dtype, tile_shape_mnk, buffer_align_bytes: EVTList([
    EVTResidual(
        acc_dtype=acc_dtype,
        epi_dtype=epi_dtype,
        tile_shape_mnk=tile_shape_mnk,
        buffer_align_bytes=buffer_align_bytes,
    ),
    EVTColBlockReductionStore(
        reduction_op=create_mean_sq_reduction_op(
            element_type=acc_dtype,
            inv_block_size=1.0 / tile_shape_mnk[1],
        ),
        tile_shape_mnk=tile_shape_mnk,
    ),
    EVTRowVecMulPostAct(
        acc_dtype=acc_dtype,
        post_act_dtype=post_act_dtype,
        tile_shape_mnk=tile_shape_mnk,
        buffer_align_bytes=buffer_align_bytes,
    ),
    EVTResidual.EpilogueArguments([
        mMatrix=C,
        ),
        EVTColBlockReductionStore.EpilogueArguments(
        mColVec=S,
        EVTRowVecMulPostAct.EpilogueArguments(
        mPostAct=0,
        mRowVec=W,
        ),
    ])

epi_keys = (
    C.dtype,
    S.dtype,
    W.dtype,
    O.dtype,
    EVTResidual,
    EVTColBlockReductionStore,
    EVTRowVecMulPostAct,
)
epi_outs = {}

return epi_cls, epi_args, epi_outs, epi_keys

<div style="text-align: center;"><div style="text-align: center;">Listing 2: Kernel Example.</div> </div>


### C Experiments

### C.1 List of Kernels

We summarize the kernels implemented in CODA. Each kernel is a GEMM followed by an epilogue program.

### C.1.1 Basic Epilogue Kernels

We first list three basic GEMM-plus-epilogue kernels. These are useful for isolating individual epilogue primitives, although they are not always used directly in the Transformer forward pass.

Kernel 1: GEMM with RoPE. This kernel applies RoPE [15] to pairs of adjacent features in the GEMM output:

 $ D = AB, $
 $ O = \mathrm{RoPE}(D). $

Kernel 2: GEMM with SwiGLU. This kernel applies a fused SwiGLU activation to an interleaved GEMM output:

 $$ \begin{aligned}\boldsymbol{D}&=\boldsymbol{A}\boldsymbol{B},\ $$ \boldsymbol{G},\boldsymbol{U}]&=interleaved Split(\boldsymbol{D}),\\\boldsymbol{O}&=silu(\boldsymbol{G})\odot\boldsymbol{U}.\end{aligned} $$ 

Kernel 3: GEMM with partial cross-entropy. This kernel computes logits, selects the target logit, and emits block-wise log-sum-exp statistics for the cross-entropy loss:

 $$ \begin{aligned}\boldsymbol{Z}&=\boldsymbol{A}\boldsymbol{B},\\\boldsymbol{z}_{tgt}&=\boldsymbol{Z}[\boldsymbol{y}],\\\widehat{l}_{lse}&=reduce Tile_{\log\sum exp}(\boldsymbol{Z}).\end{aligned} $$ 

### C.1.2 Forward-Pass Kernels

The following kernels implement the reparameterized Transformer forward pass. They compose the basic epilogue primitives with RMSNorm scaling, residual updates, and partial reductions.

Kernel 4: GEMM with residual, partial RMSNorm, and weight scaling. This kernel implements the first stage of the GEMM–Residual–RMSNorm–GEMM pattern. It forms the residual-updated activation, emits partial RMS statistics, and applies the RMSNorm weight:

 $$ \begin{aligned}\boldsymbol{D}&=\boldsymbol{A}\boldsymbol{B}+\boldsymbol{C},\\\widehat{\boldsymbol{r}}&=\mathrm{reduceTile}_{\mathrm{cols}}(\boldsymbol{D}\odot\boldsymbol{D}),\\\boldsymbol{O}&=\boldsymbol{D}\odot\boldsymbol{\gamma}.\end{aligned} $$ 

Kernel 5: GEMM with RMSNorm scaling. This kernel consumes a precomputed row-wise normalization factor and applies it in the GEMM epilogue:

 $$ \begin{aligned}&D=AB,\\&O=D\odot r.\\ \end{aligned} $$ 

Kernel 6: GEMM with RMSNorm and SwiGLU. This kernel composes row-wise RMSNorm scaling with SwiGLU, corresponding to the MLP gate/up projection:

 $$ \begin{aligned}\boldsymbol{D}&=\boldsymbol{A}\boldsymbol{B},\\\boldsymbol{D}^{\prime}&=\boldsymbol{D}\odot\boldsymbol{r},\ $$ \boldsymbol{G},\boldsymbol{U}]&=interleaved Split(\boldsymbol{D}^{\prime}),\\\boldsymbol{O}&=silu(\boldsymbol{G})\odot\boldsymbol{U}.\end{aligned} $$ 

Kernel 7: GEMM with RMSNorm and RoPE. This kernel composes row-wise RMSNorm scaling with RoPE, corresponding to QKV projection followed by rotary positional embedding:

 $$ \begin{aligned}\boldsymbol{D}&=\boldsymbol{A}\boldsymbol{B},\\\boldsymbol{D}^{\prime}&=\boldsymbol{D}\odot\boldsymbol{r},\\\boldsymbol{O}&=\operatorname{RoPE}(\boldsymbol{D}^{\prime}).\end{aligned} $$ 

Kernel 8: GEMM with RMSNorm and partial cross-entropy. This kernel adds row-wise RMSNorm scaling before target-logit selection and partial log-sum-exp reduction, corresponding to the language-modeling head:

 $$ \begin{aligned}\boldsymbol{Z}&=(A\boldsymbol{B})\odot\boldsymbol{r},\\\boldsymbol{z}_{tgt}&=\boldsymbol{Z}[\boldsymbol{y}],\\\widehat{l}_{lse}&=reduce Tile_{\log\sum exp}(\boldsymbol{Z}).\end{aligned} $$ 

### C.1.3 Backward-Pass Kernels

Finally, we list the backward kernels. These kernels mirror the forward structure: each performs a GEMM, applies the local backward rule in the epilogue, and emits partial reductions needed by neighboring RMSNorm backward computations.

Kernel 9: GEMM with residual and RMSNorm backward. This kernel implements the local part of RMSNorm backward. Let $C$ denote the RMSNorm input, $r$ the row-wise inverse RMS factor, $\gamma$ the RMSNorm weight, and $z_{\Delta z}$ the row-wise RMSNorm backward statistic:

 $$ \boldsymbol{D}=\boldsymbol{A}\boldsymbol{B}^{\top}, $$ 

 $$ C_norm=C\odot r, $$ 

 $$ {\cal O}_{\mathrm{o u t}}={\cal O}_{\mathrm{i n}}+\left({\cal D}\odot\gamma-{\cal C}_{\mathrm{n o r m}}\odot z_{\Delta z}\right)\odot{\bf r}, $$ 

 $$ C_{\mathrm{o u t}}=C_{\mathrm{n o r m}}\odot\gamma, $$ 

 $$ \begin{array}{r}{\widehat{\nabla_{\gamma}\mathcal{L}}=\mathrm{r e d u c e T i l e}_{\mathrm{r o w s}}\left(D\odot C_{\mathrm{n o r m}}\right).}\end{array} $$ 

Kernel 10: GEMM with SwiGLU backward. This kernel computes the backward pass of a fused SwiGLU epilogue and emits the row-wise statistic needed by the preceding RMSNorm backward. Let Z be the saved interleaved pre-activation tensor:

 $$ \boldsymbol{D}=\boldsymbol{A}\boldsymbol{B}^{\top}, $$ 

 $$ [G,U]=interleavedSplit(\mathbf{Z}), $$ 

 $$ \boldsymbol{O}=\mathrm{s i l u}(\boldsymbol{G})\odot\boldsymbol{U}. $$ 

 $$ \nabla_{U}\mathcal{L}=D\odot\operatorname{s i l u}(G). $$ 

 $$ \nabla_{G}\mathcal{L}=D\odot U\odot\left(\sigma(G)+\mathrm{s i l u}(G)\odot\left(1-\sigma(G)\right)\right), $$ 

 $$ \begin{array}{r}{\nabla_{Z}\mathcal{L}=\mathrm{i n t e r l e a v e d C o n c a t}\left(\nabla_{G}\mathcal{L},\nabla_{U}\mathcal{L}\right),}\end{array} $$ 

 $$ \begin{array}{r}{\widehat{z_{\Delta z}}=\mathrm{r e d u c e T i l e}_{\mathrm{c o l s}}\left(G\odot\nabla_{G}\mathcal{L}+U\odot\nabla_{U}\mathcal{L}\right).}\end{array} $$ 

### C.2 Setup Details

Experiments are conducted using a single H100 GPU. We use the following package versions.

1. PyTorch 2.10.0

2. CuTeDSL 4.4.2

3. Liger Kernels 0.8.0

4. FlashInfer 0.6.10.post1

5. QuACK Kernels 0.4.1

