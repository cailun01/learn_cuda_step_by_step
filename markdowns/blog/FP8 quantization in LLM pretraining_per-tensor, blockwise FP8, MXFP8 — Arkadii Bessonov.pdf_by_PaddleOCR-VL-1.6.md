# FP8 quantization in LLM pretraining: pertensor, blockwise FP8, MXFP8

Jun 27, 2026 · fp8, mxfp8, quantization, llm, pretraining, low-precision, blockwise-fp8, microscaling, blackwell, deepseek

## Introduction

#### Motivation

Modern LLMs are very large, and the cost of pretraining them is one of the field's central constraints. Reduced-precision number formats are one of the most promising directions to reduce that cost: faster computation and less traffic across the wires. For example, an FP8 matmul moves roughly half the bytes of a BF16 one and runs on faster hardware paths built specifically for it. At the scale of a frontier pretraining run it is a game-changer.

Everyone has a working intuition for BF16, but lower-precision data types remain a black box for most. Part of the problem is the lack of accessible material. The most recent knowledge lives in papers.

This post tries to make the whole picture concrete and visual: how quantization works in each of these formats, and where each kind of quantized tensor gets used. The focus is pretraining specifically, which is what I work on. Pretraining has both a forward and a backward pass, which means three matmuls and three tensor roles (weights, activations, gradients) that may each want their own format, and that is where most of the structure lives. Inference has its own hard problems with reduced precision, but that is a separate conversation.

Scope. Everything below assumes the dense matmul case; the intuition transfers directly to one expert of an MoE layer. I cover only FP8 here, because FP4 deserves a separate post.

#### Why you can't just .to(dtype)

With BF16, dropping precision is trivial: tensor.to(torch.bfloat16) and you're done. BF16 keeps all 8 exponent bits of FP32, so the dynamic range survives intact; you just get a coarser mantissa. FP16 needs global loss scaling because its 5-bit exponent leaves gradients underflowing, but BF16 has largely displaced it, so the practical reflex is "just call .to(dtype)".

FP8 breaks that reflex entirely. Its dynamic range is tiny compared to what you're used to:



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Format</td><td style='text-align: center; word-wrap: break-word;'>Exp / Mant</td><td style='text-align: center; word-wrap: break-word;'>Max</td><td style='text-align: center; word-wrap: break-word;'>Min normal</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BF16</td><td style='text-align: center; word-wrap: break-word;'>8/7</td><td style='text-align: center; word-wrap: break-word;'>$ \sim 3.4 \cdot 10^{38} $</td><td style='text-align: center; word-wrap: break-word;'>$ \sim 1.2 \cdot 10^{-38} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>FP16</td><td style='text-align: center; word-wrap: break-word;'>5/10</td><td style='text-align: center; word-wrap: break-word;'>65,504</td><td style='text-align: center; word-wrap: break-word;'>$ \sim 6.1 \cdot 10^{-5} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>E4M3</td><td style='text-align: center; word-wrap: break-word;'>4/3</td><td style='text-align: center; word-wrap: break-word;'>448</td><td style='text-align: center; word-wrap: break-word;'>$ 2^{-6} \approx 1.6 \cdot 10^{-2} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>E5M2</td><td style='text-align: center; word-wrap: break-word;'>5/2</td><td style='text-align: center; word-wrap: break-word;'>57,344</td><td style='text-align: center; word-wrap: break-word;'>$ 2^{-14} \approx 6.1 \cdot 10^{-5} $</td></tr></table>

A plain cast to E4M3 doesn't work. A typical weight tensor sits near or below E4M3's smallest normal magnitude ( $ 2^{-6} \approx 0.016 $). Most elements either underflow to zero or survive only with a coarse 3-bit mantissa. Activations and gradients carry occasional outliers, so they also overflow past 448. So to use FP8 at all you need to map values into FP8's narrow range via scale factors. Everything in this post lives in that mapping: how the scale is computed, how fine-grained it is, what dtype it uses, and how it interacts with the matmul.

Note. I won't re-derive the basics of quantization here — this MIT course is a good starting point.

Before getting into the FP8 variants themselves, let's pin down the minimal computation model we will use here.

#### One matmul, no architecture

To keep this concrete and architecture-agnostic, the whole post lives inside a single abstract linear layer:

 $$ Y=X\cdot W $$ 

Tensor shapes throughout the post:

• X — rows are tokens, columns are input channels.

• W — rows are input channels, columns are output channels.

• Y, dY — rows are tokens, columns are output channels.

I'll describe every 1D quantization tiling as either per-row or per-column (the universal language — works for any 2D matrix). For X and dY that maps to the more intuitive per-token (per-row) and per-channel (per-column).

That single layer is general enough. The entire story of FP8 is visible in this notation. In training, it turns into  $ \text{three} $ matmuls, each with its own specifics that we'll go through case by case:



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Matmul</td><td style='text-align: center; word-wrap: break-word;'>Equation</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Fprop</td><td style='text-align: center; word-wrap: break-word;'>$ Y = X \cdot W $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Dgrad</td><td style='text-align: center; word-wrap: break-word;'>$ dX = dY \cdot W^{\top} $</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Wgrad</td><td style='text-align: center; word-wrap: break-word;'>$ dW = X^{\top} \cdot dY $</td></tr></table>

Across all the recipes below, the convention is the same: the operands going into each matmul are low-precision, but the output usually comes out in higher precision.

### FP8 formats: E4M3 and E5M2

FP8 is the reduced-precision format you're most likely to encounter in low-precision pretraining today. It has had native tensor-core support since the Hopper generation, the first NVIDIA tensor core that could load FP8 operands and run the matmul directly on dedicated FP8 paths, at roughly twice the BF16 throughput. Blackwell carries this forward and adds the microscaled variants of FP8 we'll get to in the MXFP8 section.

The OCP standard defines two FP8 formats, and which one you reach for depends on the tensor:

• E4M3 — 4 exponent bits, 3 mantissa bits. More precision, narrower range.

- E5M2 — 5 exponent bits, 2 mantissa bits. Wider range, coarser precision.

The intuition is bit budgeting: each exponent bit doubles the dynamic range, each mantissa bit doubles the precision within each binade — and FP8 only has 8 bits total to

split between them. That one traded bit is what makes E4M3 suit weights and activations, and E5M2 suit gradients.

The three subsections below are all FP8 and differ in how the scale is attached: its granularity, dtype, and layout (going from coarsest to finest):

1. Per-tensor — one scale for the whole tensor. The original recipe.

2. Blockwise — 1D tiles and 2D blocks (the most common configuration uses side 128, with 1D for activations and gradients, 2D for weights).

3. MXFP8 - 1 × 32 micro-blocks with a power-of-two scale, native on Blackwell.

## General idea of FP8 quantization

Before splitting into granularities, the core mechanism is the same in all three. Only a few axes vary between them.

Take a group of values you want to quantize (for example, the whole tensor). The dynamic range of FP8 is fixed and small, so if you cast the raw values directly, most elements either underflow to zero or overflow. Instead you rescale them into the format's range. Find the largest magnitude in the group, the absolute max:

 $$ \operatorname{a m a x}=\operatorname*{m a x}_{i}|x_{i}| $$ 

That value should map to the largest number the format can represent (448 for E4M3, 57,344 for E5M2), so the scale is the ratio:

 $$ s=\frac{\mathrm{a m a x}}{\mathrm{F P8}_{\mathrm{m a x}}} $$ 

Quantizing divides by the scale (pulling everything into FP8 range), then rounds to the nearest representable FP8 value; dequantizing multiplies back out:

 $$ x_{\mathrm{f p}8}=\mathrm{r o u n d}\biggl(\frac{x}{s}\biggr),\qquad\hat{x}=s\cdot x_{\mathrm{f p}8} $$ 

That's the whole operation. The scale s is stored alongside the quantized tensor (its dtype depends on the recipe), and the matmul uses it to descale after accumulation. Ideally we would also center the distribution at zero before scaling, but in practice our tensors are usually near zero-mean already, and the shift would only complicate the matmul.

The three axes that distinguish every FP8 variant in this post are what group the amax is taken over, which data type is used for the scale, and which FP8 element dtype we use. Now let's walk through each FP8 variant.

### Per-tensor FP8

The simplest thing you can do is to rescale the whole tensor at once. One scalar per tensor — easy to compute and cheap to store.

Every tensor wants a different thing from its 8 bits. Depending on the tensor's role (weight, activation, gradient), we pick a different FP8 element dtype — E4M3 for forward-pass tensors, E5M2 for gradients. Below we briefly cover each case.

#### Fprop

Forward-pass values (weights and activations) are sensitive to losing precision, so it's worth spending bits on the mantissa (E4M3) to keep as much resolution in the given range as possible.

 $$ \mathbf{F}\mathbf{p}\mathbf{r}\mathbf{o}\mathbf{p}:\mathbf{\Lambda}\mathbf{\Lambda}\mathbf{Y}=\mathbf{X}\mathbf{\Lambda}\mathbf{\Lambda}\mathbf{\Lambda}\mathbf{W}\quad\mathbf{\Lambda}\mathbf{\Lambda}\mathbf{X}\to\mathbf{\Lambda}\mathbf{E}4\mathbf{M}3,\quad\mathbf{\Lambda}\mathbf{\Lambda}\mathbf{W}\to\mathbf{\Lambda}\mathbf{E}4\mathbf{M}3 $$ 

Figure 1 and Figure 2 below show how the per-tensor scheme applies to W and X respectively — each is mapped into the E4M3 range via an FP32 scalar scale, and the resulting (FP8 tensor, FP32 scalar) pairs are what the matmul consumes.

#### Wgrad

For Wgrad we use the activation  $ X $ and the output gradient  $ dY $:

 $$ \mathbf{Wgrad:}\quad dW=X^{\top}\cdot dY\quad X^{\top}\rightarrow\mathbf{E}4\mathbf{M}3,\quad dY\rightarrow\mathbf{E}5\mathbf{M}2 $$ 

Gradients are the opposite of weights and activations: they tolerate coarser precision well, but span a wide range of magnitudes and can't afford to underflow to zero on the small end, so they want exponent bits over mantissa bits (E5M2). Figure 3 shows the per-tensor gradient layout — same as weights and activations, but the FP8 tensor uses E5M2 instead. X stays in E4M3 and is usually already saved from the forward pass in FP8.

This split is really a symptom of per-tensor scaling rather than a property of gradients themselves. With a single scale stretched across an entire tensor, that one scale has to cover the gradient's full dynamic range with no local adaptation — which is exactly what

forces the wider-range E5M2. As we'll see, once the scale becomes fine-grained (blockwise, then MXFP8), the range is absorbed locally and this pressure disappears: those schemes drop E5M2 and run gradients in E4M3 too.

#### Dgrad

For Dgrad we need the weight  $ W^{\top} $ and the gradient  $ dY $. The weight stays in E4M3 (as discussed in the Fprop section) and  $ dY $ stays in E5M2 (as discussed in the Wgrad section):

<div style="text-align: center;"><div style="text-align: center;">Dgrad:  $ dX = dY \cdot W^{\top} $  $ dY \to \mathrm{E5M2} $,  $ W^{\top} \to \mathrm{E4M3} $</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//b2ac1fc1-bf94-4f4f-bcbc-ada93cfc4398/markdown_1/imgs/img_in_image_box_86_515_342_927.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A15Z%2F-1%2F%2Fe51276726eefcf48b4f57f2b1c7a16ee972c5ae7658561edc67188bbc46c2ce4" alt="Image" width="21%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1. Per-tensor FP8 weight scaling: one FP32 scalar for the entire tensor.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//b2ac1fc1-bf94-4f4f-bcbc-ada93cfc4398/markdown_1/imgs/img_in_image_box_426_515_680_926.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A15Z%2F-1%2F%2F35f230045ea3753629b084a3d288240c484bce28f4aa1a74f9943fd0ccaac9c9" alt="Image" width="21%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2. Per-tensor FP8 activation scaling: one FP32 scalar for the entire tensor.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//b2ac1fc1-bf94-4f4f-bcbc-ada93cfc4398/markdown_1/imgs/img_in_image_box_782_514_1029_925.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A15Z%2F-1%2F%2F4d51652714d7c7298b540c1d513af61ac6065039aa4929b65b181d5a32d32820" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3. Per-tensor FP8 gradient scaling: one FP32 scalar for the entire tensor.</div> </div>


Two properties make per-tensor scaling exceptionally clean at the matmul level.

#### First, the quantization of the transposed tensor is derivable from the quantized

tensor itself, with no need to go back to the higher-precision original. The scale is a single scalar, identical for  $ W $ and  $ W^{\top} $, so getting  $ W^{\top} $ in FP8 only requires reordering the FP8 elements, not a fresh amax pass and re-quantization from the BF16 master. The physical shuffle may still be required, since GEMM kernels often expect contiguous operands, but it's a pure low-precision data movement. As we'll see, this is special to per-tensor: in general, you cannot derive the quantization of a transposed tensor from the existing quantization alone, and finer-grained recipes need either a re-quantization from the BF16 master or a separately stored second layout.

Second, the matmul itself has no layout requirement coming from quantization. Because each tensor's scale is a single scalar, dequantization is a scalar multiply, and a

scalar commutes with every linear operation inside the matmul — the outer matrix product, the inner sums, the element-wise multiplies:

 $$ \begin{array}{l}\left(\alpha\boldsymbol{A}\right)\left(\beta\boldsymbol{B}\right)=\left(\alpha\beta\boldsymbol{A}\right)\boldsymbol{B}=\boldsymbol{A}\left(\alpha\beta\boldsymbol{B}\right)=\alpha\beta\left(\boldsymbol{A}\boldsymbol{B}\right).\end{array} $$ 

The FP8 kernel consumes plain FP8 tensors and accumulates in higher precision with no awareness of the scales; the factor  $ s_{X}s_{W} $ can be applied wherever it's cheapest.

Per-tensor scaling has a simple enough structure to adapt to almost any distributed-training scenario. For example, you can skip the per-step amax computation entirely and reuse the tensor's historical statistics instead. TransformerEngine's delayed scaling keeps a short rolling history of each tensor's amax and uses the max of that history as the current scale, with no real-time reduction. Tricks like this let every shard of the same tensor be quantized independently against a shared historical scale, which makes low-precision communication trivial to implement.

However, one scale has to cover every value in the tensor, which makes the scheme fragile to outliers. A single unusually large element stretches the scale to fit it, and everything smaller gets crushed toward zero (see Representation ranges for a comparison across recipes). The finer-grained schemes later in this post exist precisely to fix that. But per-tensor is still the right baseline, and for runs that aren't enormous it can work perfectly well.

#### Blockwise FP8

Per-tensor's outlier fragility is what motivates the next step: instead of one scale for the whole tensor, attach a scale to each block of values. An outlier then stretches only its own block's scale, and the rest of the tensor keeps its dynamic range intact. The approach became popular after the DeepSeek-V3 technical report, which showed FP8 working reliably for a frontier-scale pretraining run. In exchange for the extra outlier safety, we introduce some complexity in the quantization kernels and a small per-block scale overhead.

Because the local scale is fine-grained enough to absorb gradient range on its own, blockwise FP8 uses E4M3 for every operand. The per-tensor E4M3/E5M2 split goes away (see the per-tensor Wgrad discussion for why E5M2 was needed there in the first place).

There are three tile geometries in play, which we'll denote with the following notation for any matrix A:

1. Quantization of $A$ with $2\mathbf{D}$ square blocks — $A_{\blacksquare}$.

2. Quantization of $A$ with $1\mathrm{D}$ per-row tiles $-A_\bullet$.

3. Quantization of $A$ with $1\mathrm{D}$ per-column tiles $-A_{\parallel}$.

The key rule for picking a tile geometry: the scale should be constant across the contracted dimension of the matmul. For  $ X \cdot W $, the contracted dimension is the columns of  $ X $ (equivalently, the rows of  $ W $) — the axis the inner sum runs over. Keeping the scale constant along it means we rescale the reduced sum once at the end, instead of mixing different scales inside a single dot product. This doesn't need to be global (as in per-tensor) — local is enough, which is exactly what blockwise FP8 and MXFP8 exploit.

#### Fprop

Weights are usually stable for quantization, so they can take a coarser block. In DeepSeek-V3 the weights use  $ 2D\ 128 \times 128 $ blocks. Activations are less stable, and the standard is to use 1D tiles for them: a more granular structure isolates outliers in small regions and keeps more elements unaffected by being scaled against an outlier. (There's no strong evidence that 2D-block activation quantization is unstable the way 2D-block gradient quantization is, but 1D has become the de facto choice.)

Since Fprop is  $ Y = X \cdot W $ and  $ W $ is quantized as  $ W_{\blacksquare} $, the direction for  $ \mathbf{1D} $ blocks in  $ X $ is per-row,  $ X_{\blacksquare} $ (which for  $ X $ is the token direction). Intuitively this also keeps each token's quantization independent.

Fprop:  $ Y = X \cdot W $  $ X \to X_{\blacksquare} $ in E4M3,  $ W \to W_{\blacksquare} $ in E4M3

Figure 4 shows the 2D weight tiling and Figure 5 shows the 1D per-row activation tiling. When the weight or activation dimensions aren't divisible by the block size, we have to pad, typically with zeros, which doesn't affect the block amax. In practice, the model configuration is usually chosen so that padding is unnecessary or minimal.

#### Wgrad

In blockwise FP8, the Wgrad operand layouts are slightly less obvious. Recall the contracted-dim principle: the scale must be constant along the axis the sum runs over. The DeepSeek team also argued that quantizing gradients in 2D blocks is unstable, so dY has to be 1D. The de facto standard is to keep activations 1D as well. With both

constraints active, the only tile direction that works for $X^{\prime}$ in Wgrad is along its rows, i.e. $X$ quantized per-column ($X_{\parallel}$, Figure 6). The same constraint forces $dY$ to be quantized per-column (Figure 6) as well.

Wgrad:  $ dW = X^\top \cdot dY \quad X^\top \to (X^\top)_\bullet $ in E4M3,  $ dY \to dY_\bullet $ in E4M3

Different kernel implementations may impose their own physical-layout requirements (transposes, swizzling, etc.), but the logical pattern matches what's shown above.

#### Dgrad

Dgrad is structurally similar to Fprop:

Dgrad:  $ dX = dY \cdot W^\top $  $ dY \to dY_\bullet $ in E4M3,  $ W^\top \to W_\blacksquare^\top $ in E4M3

The 2D-block weight tiling is theoretically symmetric under transposition:  $ W^{\top} $'s quantization would be derivable from  $ W $'s FP8 data and scale-block layout with both axes flipped, no re-quantization needed. In practice, implementations often don't exploit this and store both transpose-pair quantizations of  $ W $ side by side, the same dual-storage trick used in MXFP8 below. TransformerEngine's blockwise mode does this by default during training (though in principle one layout would suffice, since the transpose can be derived from it later). The contracted-dim principle pins  $ dY $ to per-row,  $ dY_{\square} $, the same layout as  $ X $ in Fprop, shown in Figure 5.  $ W^{\top} $ uses the same 2D layout shown in Figure 4.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2cfc6b53-3d83-4244-a97c-2a7de39c67ff/markdown_0/imgs/img_in_image_box_85_1023_326_1431.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A14Z%2F-1%2F%2F9f18108762e21c8365fbe95f123b75d54c05fb8818b4f145d8122d9254ac67cf" alt="Image" width="20%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4. Blockwise FP8 **2D** tiling: square blocks, each with its own FP32 scale.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2cfc6b53-3d83-4244-a97c-2a7de39c67ff/markdown_0/imgs/img_in_image_box_439_1021_656_1428.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A14Z%2F-1%2F%2F81f8a82cf596084c97b8df0c5497d4d35c793fb414190009ac019ee83bd8a87b" alt="Image" width="18%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 5. Blockwise FP8 perrow tiling: each  $ {}^{**}1D^{**} $ tile with its own FP32 scale.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2cfc6b53-3d83-4244-a97c-2a7de39c67ff/markdown_0/imgs/img_in_image_box_778_1021_1092_1433.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A15Z%2F-1%2F%2Fb131ca7c078c7f067308eea1d7b88ca1dc6d4cf42437931b670aabcbda11dd3b" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 6. Blockwise FP8 per-column tiling: each  $ * $1D $ * $ tile with its own FP32 scale.</div> </div>


#### MXFP8

MXFP8 builds on the general FP8 quantization mechanism, but at a finer granularity and with a different scale dtype than blockwise FP8 explained above. Every tensor is

quantized in fixed  $ \mathbf{1D} $ blocks of 32 elements, and each block's scale is stored in  $ \mathbf{E8M0} $ — 8 bits of pure exponent, no mantissa or sign, encoding one of 255 powers of two  $ 2^k $ for  $ k \in \{-127, \ldots, 127\} $ (range  $ 2^{-127} \approx 5.9 \cdot 10^{-39} $ to  $ 2^{127} \approx 1.7 \cdot 10^{38} $). So every scale lands exactly on a power of two — adjacent representable scales differ by a factor of 2. The scale itself is less precise than blockwise FP8's FP32 scale, but the finer granularity localizes outliers to smaller regions, reducing their impact on the rest of the tensor.

MXFP8 has native hardware support on NVIDIA GPUs starting with Blackwell. By the OCP MX spec, one E8M0 scale is shared across 32 elements along the reduction (contracted) dimension; Blackwell's scaled MMA instruction consumes that scale directly per 32-element K-chunk, so the descale on GEMM inputs fuses with the matmul instruction itself — no extra in-kernel descale operations / HBM round-trip. This is why MXFP8 retains most of FP8's throughput advantage on Blackwell. The fusion covers only the input descale, though: the initial BF16→MXFP8 quantization is still its own memory-bound pass over the tensor, and because row-wise and column-wise MXFP8 tensors are numerically distinct (in general, one cannot be derived from the other), both must be produced explicitly when both layouts are needed. There are also constraints on how data is physically laid out in memory (swizzling).

Applying the same contracted-dim rule, we can derive the quantization layout for each of the three matmuls.

#### Fprop

In Blockwise FP8 we saw weights quantized in 2D blocks; in MXFP8 the contracted-dim rule is satisfied with 1D blocks instead.

Fprop:  $ Y = X \cdot W $  $ X \to X_{\bullet} $ in E4M3,  $ W \to W_{\blacksquare} $ in E4M3

So we quantize $X$ per-row (Figure 7) and $W$ per-column (Figure 8), both as 1D 32-element blocks, each with its own E8M0 scale.

#### Wgrad

For Wgrad the contracted dimension is the token direction (the row dim of X and dY), not the input-channel direction as in Fprop, so the tile orientations flip relative to what we saw there.

Wgrad:  $ dW = X^\top \cdot dY \quad X^\top \rightarrow (X^\top)_{\square} \text{ in } \mathrm{E}4\mathrm{M}3,\quad dY \rightarrow dY_{\square} \text{ in } \mathrm{E}4\mathrm{M}3 $

The subtle but important point: the  $ X' $ tiling MXFP8 needs here (same shape as Figure 8, but applied to  $ X $) is orthogonal to the per-row tiling (Figure 7) that  $ X $ used in Fprop. These are two different quantizations of the same  $ X $, not a transposed view of one.

In practice we don't pay this twice: the forward pass quantizes X into both layouts at once. The quantization kernel is memory-bound, so producing both layouts in a single pass costs next to nothing in compute and saves a redundant HBM read plus a second kernel launch later. (This dual-layout-in-one-pass trick isn't MXFP8-specific — it's also how blockwise FP8 handles the same orthogonal-layout problem.) Depending on the implementation, the Fprop copy may be freed after Fprop or kept alongside the Wgrad copy for the rest of the step; either policy is valid.

#### Dgrad

Dgrad has the same orthogonal-layout issue as Wgrad, but applied to W instead of X. Fprop used W tiled per-column in the W-frame; Dgrad needs  $ W^{\top} $ tiled per-column in the  $ W^{\top} $-frame, which corresponds to W tiled per-row, physically a different set of tiles than Fprop used. The contracted-dim rule also forces dY to flip from per-column (Wgrad) to per-row (Dgrad).

Dgrad:  $ dX = dY \cdot W^\top $  $ dY \to dY_\bullet $ in E4M3,  $ W^\top \to (W^\top)_\bullet $ in E4M3

dY is usually quantized in both layouts at once via a fused kernel in the backward pass, the same dual-pass trick.  $ W^{\top} $ is trickier: in Blockwise FP8's Dgrad we could in principle transpose the existing quantized weights, because the 2D-block layout is transpose-symmetric. In MXFP8, with 1D blocks, in general you cannot derive the column-direction quantization from the row-direction one (or vice versa). So there is engineering freedom in how to handle it:

• Quantize W into both layouts during forward and keep both alive through backward. Total FP8 weight memory comes out at roughly the same as BF16 (two 8-bit copies plus a small per-block scale overhead). This is what TransformerEngine does by default, as we noted earlier.

- Drop the Fprop layout  $ W_{\blacksquare} $ after Fprop and keep only  $ (W^{\top})_{\blacksquare} $ for Dgrad (especially helpful when distributed sharding isn't a concern).

• Keep only the BF16 master and re-quantize  $ (W^{\top})_{\bullet} $ on demand at the start of Dgrad.

• And so on.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2cfc6b53-3d83-4244-a97c-2a7de39c67ff/markdown_3/imgs/img_in_image_box_91_296_362_698.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A17Z%2F-1%2F%2F92925f07ba02551898f3d4cf684487714a2f06d1f4511aac77a868a8566c0874" alt="Image" width="22%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 7. MXFP8 per-row tiling: **1D** 32-element blocks along the row direction (per-token for $X$, $dY$), each with its own E8M0 scale.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//2cfc6b53-3d83-4244-a97c-2a7de39c67ff/markdown_3/imgs/img_in_image_box_593_293_906_698.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A18Z%2F-1%2F%2Fc15e63498c539eeb5e4fefe675019bb397889190033d5b20e16f3a146510cd59" alt="Image" width="26%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 8. MXFP8 per-column tiling: **1D** 32-element blocks along the column direction (per-channel for $X$, $dY$), each with its own E8M0 scale.</div> </div>


At first glance at Figure 7 and Figure 8, MXFP8 clearly has more scales than blockwise FP8 with block size 128, and both have many more than per-tensor (which has exactly one). Suppose we have a tensor of size  $ n \times m $, with the relevant dimensions divisible by the block sizes (128 for blockwise, 32 for MXFP8). Let's compare memory consumption across the three recipes.

## Memory efficiency

#### Weights

- Per-tensor: a single FP32 scalar plus 8-bit data:  $ M_{W}^{\text{PerTensor}} = 4 + nm \approx nm $ bytes. The scalar is rounding error against the tensor itself.

- Blockwise FP8: 2D  $ 128 \times 128 $ blocks, FP32 scales, 8-bit FP8 data:  $ M_{W}^{\text{BlockFP8}} = 4 \cdot \frac{nm}{128^2} + nm $ bytes.

- MXFP8: 1D 32-element blocks, E8M0 (8-bit) scales, 8-bit FP8 data:  $ M_{W}^{\text{MXFP8}} = \frac{nm}{32} + nm $ bytes.

 $$ \frac{M_{W}^{\mathrm{BlockFP8}}}{M_{W}^{\mathrm{MXFP8}}}=\frac{4/128^{2}+1}{1/32+1}=\frac{1+1/4096}{1+1/32}=\frac{4097}{4224}\approx0.97, $$ 

i.e. for weights, blockwise FP8 takes about 3% less memory than MXFP8. Per-tensor and blockwise are indistinguishable:

 $$ \frac{M_{W}^{PerTensor}}{M_{W}^{BlockFP8}}\approx\frac{1}{1+1/4096}\approx0.9998 $$ 

That's about 0.02% apart. The 2D  $ 128 \times 128 $ block amortizes the per-block FP32 scale so well that almost no overhead is left to save.

#### Activations / gradients

For activations and gradients we use 1D blocks in both blockwise and MXFP8, and memory consumption doesn't depend on quantization direction.

• Blockwise FP8: 1D 128-element block with an FP32 scale:  $ M_{X}^{\text{BlockFP8}} = 4 \cdot \frac{nm}{128} + nm = \frac{nm}{32} + nm $ bytes.

• MXFP8: 1D 32-element block with an E8M0 scale:  $ M_X^{MXFP8} = \frac{nm}{32} + nm $ bytes.

So  $ \frac{M_{X}^{\text{BlockFP8}}}{M_{X}^{\text{MXFP8}}} = 1 $. For activations and gradients the two block-scaled recipes use  $ \text{exactly} $ the same  $ \text{memory} $: scale overhead works out to  $ \frac{1}{32} $ byte per element either way (4 bytes / 128 elements = 1 byte / 32 elements).

Per-tensor has no per-block overhead:

 $$ M_{X}^{\mathrm{P e r T e n s o r}}=4+n m\approx n m, $$ 

so  $ \frac{M_{X}^{\text{PerTensor}}}{M_{X}^{\text{BlockFP8}}} = \frac{M_{X}^{\text{PerTensor}}}{M_{X}^{\text{MXFP8}}} \approx \frac{32}{33} \approx 0.97 $. Per-tensor saves the full ~3% the  $ \mathbf{1D} $ blocks pay for their scales.

## Summary



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'>Recipe</td><td style='text-align: center; word-wrap: break-word;'>Weights</td><td style='text-align: center; word-wrap: break-word;'>Activations / gradients</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Per-tensor</td><td style='text-align: center; word-wrap: break-word;'>$ \approx $ nm</td><td style='text-align: center; word-wrap: break-word;'>$ \approx $ nm</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Blockwise FP8</td><td style='text-align: center; word-wrap: break-word;'>$ (1 + \frac{1}{4096}) $ nm</td><td style='text-align: center; word-wrap: break-word;'>$ \frac{33}{32} $ nm</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>MXFP8</td><td style='text-align: center; word-wrap: break-word;'>$ \frac{33}{32} $ nm</td><td style='text-align: center; word-wrap: break-word;'>$ \frac{33}{32} $ nm</td></tr></table>

So memory-wise the three recipes are within ~3% of each other across both weights and

activations: per-tensor is always the cheapest, blockwise sits in between (tying per-

tensor on weights and matching MXFP8 on activations), and MXFP8 is most expensive

on weights but ties blockwise on activations. Since in pretraining we typically care more

about activation memory (it scales with batch size in tokens) than weight memory,

blockwise and MXFP8 are indistinguishable on the metric that matters most.

## Representation precision

This section focuses on the two block-scaled recipes: blockwise FP8 and MXFP8. Both wrap E4M3 data (max ≈ 448, min normal =  $ 2^{-6} $, min subnormal =  $ 2^{-9} $) with a per-block scale, so within one block the set of representable magnitudes is the E4M3 grid stretched by the scale. The interesting difference between the two recipes is not in the scale's range — FP32 spans ~  $ 10^{\pm38} $ and E8M0 spans  $ 2^{\pm127} \approx 10^{\pm38} $, essentially the same envelope — but in the scale's precision.

Blockwise FP8 (FP32 scale). The scale is effectively continuous, so we can pick  $ s = \frac{\max}{448} $ exactly and land the block's maximum right at E4M3's top. The block uses the full E4M3 dynamic range,  $ \frac{448}{2^{-9}} \approx 2.3 \cdot 10^5 $, with no slack at either end.

MXFP8 (E8M0 scale). The scale snaps to a power of two, so we have to round $s$ up to the next $2^k$ to avoid clipping. In the worst case the chosen $s$ is up to a factor of two larger than the ideal one — and that cost is asymmetric. The window of representable magnitudes shifts up by up to one binade: the headroom at the top (data values up to $448\cdot s$) is unused and harmless, but at the bottom we lose roughly one binade of coverage. The underflow threshold ($2^{-9}\cdot s$) doubles, so more small magnitudes get rounded to zero; inside the subnormal zone the absolute grid step also doubles, halving the resolution near zero. (In the normal zone the spacing is set by the 3 mantissa bits and is unaffected by the scale.)

The waste vanishes when  $  \text{amax}/448  $ is already a power of two (i.e.  $  \text{amax} = 1.75 \cdot 2^k  $); the worst case is when  $  \text{amax}  $ sits just above one of those break-even values and we have to round all the way up to the next  $  2^k  $.

So MXFP8 trades up to one binade of per-block bottom-end coverage for a smaller scale value (1-byte E8M0 vs. 4-byte FP32) with proportionally finer locality (32-element blocks vs. blockwise's  $ 1 \times 128 / 128 \times 128 $), and hardware support. The finer block size is exactly what limits how badly the worst-case "2 $ \times $ too large" hurts in practice: smaller blocks have a smaller intra-block magnitude range, so even with a rounded-up scale

most of the block's values stay in the normal zone — only the truly small ones get pushed into the widened subnormal/underflow region.

Figure 9 shows how the RMS quantization error is distributed across recipes for random tensors sampled from  $ N(0,1) $. RMS error is usually sensitive to outliers, but with a clean standard-normal source the plot reflects each recipe's typical (non-outlier) behaviour. For comparison we also include a hypothetical 1D recipe with block size 32 and an FP32 scale, which isolates the effect of the scale dtype against MXFP8 (same block size, only the scale precision differs). For  $ N(0,1) $ samples the block amax grows like  $ \sqrt{2\ln n} $, so it stays modest across blocks; the picture changes when outliers appear (Figure 10).

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//17e2738f-5797-4cca-a327-68a2518e8d5d/markdown_2/imgs/img_in_chart_box_90_498_1094_970.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A15Z%2F-1%2F%2F3009082c27accc4fd8e3419b1f4c4068b99f35d4be2c0c025021169ecebcce50" alt="Image" width="84%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 9. RMS quantization error across FP8 recipes for tensors sampled from $N(0,1)$.</div> </div>


Since the scale is determined by the largest magnitude in the block, an outlier stretches the scale and pushes the rest of the values into the gaps of the representation grid. Different inputs end up rounded to the same quantized point. Figure 10 illustrates this: as an outlier emerges, the grid spacing near the bulk of values widens and precision degrades.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-16-online//17e2738f-5797-4cca-a327-68a2518e8d5d/markdown_3/imgs/img_in_chart_box_329_56_864_537.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-06-30T08%3A43%3A16Z%2F-1%2F%2Facced8ccaa7caf576f747e438225d0b541169f713e7ed61aedd412252a3bbb32" alt="Image" width="44%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 10. FP8 precision degradation under outlier-driven scaling: a larger scale widens the representation grid, and many distinct inputs round to the same quantized point.</div> </div>


### Takeaways

Training frontier-scale language models is expensive enough that reducing arithmetic precision (fewer bytes per tensor, faster tensor cores, less interconnect bandwidth) is one of the most promising cost levers we have. FP8 has had hardware support since Hopper (2022), but adoption in pretraining has been comparatively slow: practical guides have been scarce, the tooling (TransformerEngine, MX kernels in CUTLASS, DeepSeek-style implementations, custom in-house stacks) is fragmented and moving fast, and the engineering to make it converge at scale isn't trivial.

This post laid out the main FP8 recipes used in practice today: per-tensor, blockwise (

 $ 1 \times 128 / 128 \times 128 $, DeepSeek-style), and MXFP8 ( $ 1 \times 32 $ microscaling on

Blackwell). The focus was on how each recipe attaches its scale and why — tile geometry,

the contracted-dim rule, the dual-layout requirement in MXFP8, and the basic memory

and representation trade-offs. What I did not cover here are the stability tricks (custom

rounding, accumulation strategies, stochastic rounding, loss-scaling refinements, ...) and

the kernel-level efficiency optimizations (swizzling, kernel fusion, ...) — those are real and

important, but each deserves its own post.

Even when a recipe looks less stable or less precise on paper, that doesn't always translate to worse convergence on large models. Per-tensor is in theory the least stable (one scale has to cover every value in the tensor), but it's still used by modern LLMs (e.g. Microsoft's MAI-Thinking 1) because (a) LLMs tend to be more robust to this extra

quantization noise than the theory suggests, (b) the recipe is much simpler to implement, and (c) outlier emergence can often be reduced through architectural choices.

FP4 (MXFP4, NVFP4) was originally on my list for this post, but it has its own set of tricks worth a dedicated treatment. FP8 turned out long enough on its own that bundling the two would have made for an unwieldy post. So FP4 gets its own follow-up.

If you found this useful, follow me on X, where I post interesting papers and my own writing.

## References

##### Specs and standards

• OCP Microscaling (MX) Formats Specification, v1.0 — Open Compute Project, 2023. Defines MXFP8, MXFP6, MXFP4, MXINT8, and the E8M0 shared-exponent scale used in this post's MXFP8 section. Spec PDF.

• OCP 8-bit Floating Point (OFP8) Specification, v1.0 — Open Compute Project, 2023. Defines E4M3 and E5M2, including the modified E4M3 encoding that gives max = 448. Spec PDF.

##### Hardware

• NVIDIA Hopper architecture: FP8 data format — NVIDIA Developer Blog, 2022.

First NVIDIA tensor cores with native FP8 (E4M3 / E5M2) support. Article.

- CUTLASS Blackwell functionality — NVIDIA, 2024. Documents the scaled-MMA instructions (tcgen05.mma.scaled) on Blackwell supporting MXFP8 / MXFP6 / MXFP4 / NVFP4 with hardware-fused descale. CUTLASS docs.

##### Papers

- FP8 Formats for Deep Learning — Micikevicius et al. (NVIDIA, Arm, Intel), 2022.

Original proposal for E4M3 / E5M2 element formats and per-tensor scaling for training. arXiv:2209.05433.

• DeepSeek-V3 Technical Report — DeepSeek-AI et al., 2024. Frontier-scale FP8 pretraining run that popularized the blockwise recipe ( $ 1 \times 128 $ activation/gradient tiles,  $ 128 \times 128 $ weight blocks, FP32 scales). arXiv:2412.19437.

##### Software

- NVIDIA TransformerEngine — open-source PyTorch/JAX library implementing FP8 training recipes (per-tensor delayed scaling, blockwise, MXFP8, NVFP4). GitHub repository; per-tensor delayed scaling docs.

## Background

• MIT 6.5940 — TinyML and Efficient Deep Learning Computing — Song Han, MIT, Fall 2024. Quantization basics. Course page.

##### Models cited

• Microsoft MAI-Thinking 1 — an example of per-tensor FP8 in a modern LLM.

Technical report.

