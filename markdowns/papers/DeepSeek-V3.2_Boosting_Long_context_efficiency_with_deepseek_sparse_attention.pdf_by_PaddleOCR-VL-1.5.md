# DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention

DeepSeek-AI

research@deepseek.com

## Abstract

We introduce DeepSeek-V3.2-Exp, an experimental sparse-attention model, which equips DeepSeek-V3.1-Terminus with DeepSeek Sparse Attention (DSA) through continued training. With DSA, a fine-grained sparse attention mechanism powered by a lightning indexer, DeepSeek-V3.2-Exp achieves significant efficiency improvements in both training and inference, especially in long-context scenarios. The model checkpoints are available at https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp.

## 1. Architecture

Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2-Exp is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

Prototype of DSA. The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The lightning indexer computes the index score  $ I_{t,s} $ between the query token  $ \mathbf{h}_t \in \mathbb{R}^d $ and a preceding token  $ \mathbf{h}_s \in \mathbb{R}^d $, determining which tokens to be selected by the query token:

 $$ I_{t,s}=\sum_{j=1}^{H^{I}}w_{t,j}^{I}\cdot\mathrm{R e L U}\left(\mathbf{q}_{t,j}^{I}\cdot\mathbf{k}_{s}^{I}\right), $$ 

where  $ H^I $ denotes the number of indexer heads;  $ \mathbf{q}_{t,j}^I \in \mathbb{R}^{d^I} $ and  $ w_{t,j}^I \in \mathbb{R} $ are derived from the query token  $ \mathbf{h}_t $; and  $ \mathbf{k}_s^I \in \mathbb{R}^{d^I} $ is derived from the preceding token  $ \mathbf{h}_s $. We choose ReLU as the activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores  $ \{I_{t,s}\} $ for each query token  $ \mathbf{h}_{t} $, our fine-grained token selection mechanism retrieves only the key-value entries  $ \{\mathbf{c}_{s}\} $ corresponding to the top-k index scores. Then, the attention output  $ \mathbf{u}_{t} $ is computed by applying the attention mechanism between the query token  $ \mathbf{h}_{t} $ and the sparsely selected key-value entries  $ \{\mathbf{c}_{s}\} $:

 $$ \mathbf{u}_{t}=\mathrm{A t t n}\big(\mathbf{h}_{t},\big\{\mathbf{c}_{s}\big|I_{t,s}\in\mathrm{T o p-k}\big(I_{t,:}\big)\big\}\big). $$ 

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//21dc16bf-28eb-466e-bdad-4a6839e2e1e7/markdown_1/imgs/img_in_image_box_156_165_1030_618.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A43%3A04Z%2F-1%2F%2Fe65a70bf6e4e302c93525abe4c97d837601b560089972ae6a6437535c6379576" alt="Image" width="73%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1 | Attention architecture of DeepSeek-V3.2-Exp, where DSA is instantiated under MLA. The green part illustrates how DSA selects the top-k key-value entries according to the indexer.</div> </div>


Instantiate DSA Under MLA. For the consideration of continued training from DeepSeek-V3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2-Exp. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA $ ^{1} $, where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 1. We also provide an open-source implementation of DeepSeek-V3.2-Exp $ ^{2} $ to specify the details unambiguously.

## 2. Training

Starting from a base checkpoint of DeepSeek-V3.1-Terminus, whose context length has been extended to 128K, we perform continued pre-training followed by post-training to create DeepSeek-V3.2-Exp.

### 2.1. Continued Pre-Training

The continued pre-training of DeepSeek-V3.2-Exp consists of two training stages. For both stages, the distribution of training data is totally aligned with the 128K long context extension data used for DeepSeek-V3.1-Terminus.

Dense Warm-up Stage. We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the t-th query token, we first aggregate the main attention scores by summing across all attention heads.

This sum is then L1-normalized along the sequence dimension to produce a target distribution  $ p_{t,:} \in \mathbb{R}^{t} $. Based on  $ p_{t,:} $, we set a KL-divergence loss as the training objective of the indexer:

 $$ \mathcal{L}^{I}=\sum_{t}\mathbb{D}_{\mathrm{K L}}\big(p_{t,:}\left\|\mathrm{S o f t m a x}\big(I_{t,:}\big)\right). $$ 

For warm-up, we use a learning rate of  $ 10^{-3} $. We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens.

Sparse Training Stage. Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set  $ S_t = \{s \mid I_{t,s} \in \text{Top-k}(I_{t,:})\} $:

 $$ \mathcal{L}^{I}=\sum_{t}\mathbb{D}_{\mathrm{K L}}\big(p_{t,S_{t}}\left\|\mathrm{S o f t m a x}\big(I_{t,S_{t}}\big)\right). $$ 

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only  $ \mathcal{L}^I $, while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of  $ 7.3 \times 10^{-6} $, and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

### 2.2. Post-Training

After continued pre-training, we perform post-training to create the final DeepSeek-V3.2-Exp. The post-training of DeepSeek-V3.2-Exp also employs sparse attention in the same way as the sparse continued pre-training stage. In pursuit of a rigorous assessment of the impact of introducing DSA, for DeepSeek-V3.2-Exp, we maintain the same post-training pipeline, algorithm, and data as used for DeepSeek-V3.1-Terminus, which are detailed as follows.

Specialist Distillation. For each task, we initially develop a specialized model dedicated exclusively to that particular domain, with all specialist models being fine-tuned from the same pre-trained DeepSeek-V3.2 base checkpoint. In addition to writing tasks and general question-answering, our framework encompasses five specialized domains: mathematics, competitive programming, general logical reasoning, agentic coding, and agentic search. Each specialist is trained with large-scale Reinforcement Learning (RL) computing. Furthermore, we employ different models to generate training data for long chain-of-thought reasoning (thinking mode) and direct response generation (non-thinking mode). Once the specialist models are prepared, they are used to produce the domain-specific data for the final checkpoint. Experimental results demonstrate that models trained on the distilled data achieve performance levels only marginally below those of domain-specific specialists, with the performance gap being effectively eliminated through subsequent RL training.

Mixed RL Training. For DeepSeek-V3.2-Exp, we still adopt Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025; Shao et al., 2024) as the RL training algorithm. Unlike in previous DeepSeek models, which are trained with multi-stage reinforcement learning, we merge reasoning, agent, and human alignment training into one RL stage. This approach effectively balances performance across diverse domains while circumventing the catastrophic forgetting issues commonly associated with multi-stage training paradigms. For reasoning and



<table border=1 style='margin: auto; word-wrap: break-word;'><tr><td style='text-align: center; word-wrap: break-word;'></td><td style='text-align: center; word-wrap: break-word;'>Benchmark (Metric)</td><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V3.1-Terminus</td><td style='text-align: center; word-wrap: break-word;'>DeepSeek-V3.2-Exp</td></tr><tr><td rowspan="3">General</td><td style='text-align: center; word-wrap: break-word;'>MMLU-Pro (EM)</td><td style='text-align: center; word-wrap: break-word;'>85.0</td><td style='text-align: center; word-wrap: break-word;'>85.0</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>GPQA-Diamond (Pass@1)</td><td style='text-align: center; word-wrap: break-word;'>80.7</td><td style='text-align: center; word-wrap: break-word;'>79.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Humanity&#x27;s Last Exam (Pass@1)</td><td style='text-align: center; word-wrap: break-word;'>21.7</td><td style='text-align: center; word-wrap: break-word;'>19.8</td></tr><tr><td rowspan="3">Search Agent</td><td style='text-align: center; word-wrap: break-word;'>BrowseComp (Acc.)</td><td style='text-align: center; word-wrap: break-word;'>38.5</td><td style='text-align: center; word-wrap: break-word;'>40.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>BrowseComp_zh (Acc.)</td><td style='text-align: center; word-wrap: break-word;'>45.0</td><td style='text-align: center; word-wrap: break-word;'>47.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SimpleQA (Acc.)</td><td style='text-align: center; word-wrap: break-word;'>96.8</td><td style='text-align: center; word-wrap: break-word;'>97.1</td></tr><tr><td rowspan="3">Code</td><td style='text-align: center; word-wrap: break-word;'>LiveCodeBench (2408-2505) (Pass@1)</td><td style='text-align: center; word-wrap: break-word;'>74.9</td><td style='text-align: center; word-wrap: break-word;'>74.1</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Codeforces-Div1 (Rating)</td><td style='text-align: center; word-wrap: break-word;'>2046</td><td style='text-align: center; word-wrap: break-word;'>2121</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Aider-Polyglot (Acc.)</td><td style='text-align: center; word-wrap: break-word;'>76.1</td><td style='text-align: center; word-wrap: break-word;'>74.5</td></tr><tr><td rowspan="3">Code Agent</td><td style='text-align: center; word-wrap: break-word;'>SWE Verified (Agent mode)</td><td style='text-align: center; word-wrap: break-word;'>68.4</td><td style='text-align: center; word-wrap: break-word;'>67.8</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>SWE-bench Multilingual (Agent mode)</td><td style='text-align: center; word-wrap: break-word;'>57.8</td><td style='text-align: center; word-wrap: break-word;'>57.9</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>Terminal-bench (Terminus 1 framework)</td><td style='text-align: center; word-wrap: break-word;'>36.7</td><td style='text-align: center; word-wrap: break-word;'>37.7</td></tr><tr><td rowspan="2">Math</td><td style='text-align: center; word-wrap: break-word;'>AIME 2025 (Pass@1)</td><td style='text-align: center; word-wrap: break-word;'>88.4</td><td style='text-align: center; word-wrap: break-word;'>89.3</td></tr><tr><td style='text-align: center; word-wrap: break-word;'>HMMT 2025 (Pass@1)</td><td style='text-align: center; word-wrap: break-word;'>86.1</td><td style='text-align: center; word-wrap: break-word;'>83.6</td></tr></table>

<div style="text-align: center;"><div style="text-align: center;">Table 1 | Evaluations of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp. Overall, DeepSeek-V3.2-Exp does not show substantial performance degradation compared with DeepSeek-V3.1-Terminus. The performance of DeepSeek-V3.2-Exp on GPQA, HLE, and HMMT 2025 is lower than that of DeepSeek-V3.1-Terminus because DeepSeek-V3.2-Exp generates fewer reasoning tokens. However, this performance gap closes when using intermediate checkpoints that produce a comparable number of tokens.</div> </div>


agent tasks, we employ rule-based outcome reward, length penalty, and language consistency reward. For general tasks, we employ a generative reward model where each prompt has its own rubrics for evaluation. Our reward design carefully balances two key trade-offs: (1) length versus accuracy and (2) language consistency versus accuracy.

## 3. Evaluations

Model Capabilities. We evaluate DeepSeek-V3.2-Exp on a suite of benchmarks, which focus on diverse capabilities, and compare it with DeepSeek-V3.1-Terminus in Table 1. While DeepSeek-V3.2-Exp significantly improves computational efficiency on long sequences, we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short-and long-context tasks. In addition, we also compare the reinforcement learning training curves of DeepSeek-V3.2-Exp and DeepSeek-V3.1-Terminus, as shown in Figure 2. The performance of both models on BrowseComp and SWE Verified improves steadily throughout the training process, with closely aligned curves, which reflects the training stability of DSA.

Inference Costs. DSA reduces the core attention complexity of the main model from  $ O(L^{2}) $ to  $ O(Lk) $, where  $ k \ll L $ is the number of selected tokens. Although the lightning indexer still has a complexity of  $ O(L^{2}) $, it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//21dc16bf-28eb-466e-bdad-4a6839e2e1e7/markdown_4/imgs/img_in_chart_box_154_187_570_497.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A43%3A07Z%2F-1%2F%2Fc916e4eb387522fc1a8eef44b5fb25b8d587920633cd06ff7b03fcf4a14959ff" alt="Image" width="34%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) BrowseComp Training Curve</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//21dc16bf-28eb-466e-bdad-4a6839e2e1e7/markdown_4/imgs/img_in_chart_box_611_185_1031_497.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A43%3A07Z%2F-1%2F%2F86107793c5843f88005a608a7638fd00f2fee0f9049935669286202da7b04f62" alt="Image" width="35%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) SWE Training Curve</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 2 | RL training curve of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp on BrowseComp and SWE Verified. The solid and dashed lines denote the accuracy and average output tokens, respectively.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//21dc16bf-28eb-466e-bdad-4a6839e2e1e7/markdown_4/imgs/img_in_chart_box_152_685_573_999.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A43%3A07Z%2F-1%2F%2Fdff007d01f499dbf8bb0ea8e474df0cf89a7843dc5cdfc568a30e47dbd7e7c39" alt="Image" width="35%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) Prefilling</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//21dc16bf-28eb-466e-bdad-4a6839e2e1e7/markdown_4/imgs/img_in_chart_box_610_686_1032_999.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A43%3A08Z%2F-1%2F%2Fe28e4f2f9be74c0aa9763b8a852a418c5dce20213d062f5d28ee4fc57daf7dbd" alt="Image" width="35%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) Decoding</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 3 | Inference costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp on H800 clusters.</div> </div>


a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

Future Validation in Real World. Although our internal evaluations show promising results of DeepSeek-V3.2-Exp, we are actively pursuing further large-scale testing in real-world scenarios to uncover potential limitations of the sparse attention architecture.

## References

DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. CoRR, abs/2405.04434, 2024. doi: 10.48550/ARXIV.2405.04434. URL https://doi.org/10.48550/arXiv.2405.04434.

DeepSeek-AI. Deepseek-r1 incentivizes reasoning in llms through reinforcement learning.  $ \underline{\text{Nature, 645(8081):633-638, 2025.}} $

Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, M. Zhang, Y. K. Li, Y. Wu, and D. Guo. Deepseek-math: Pushing the limits of mathematical reasoning in open language models. CoRR, abs/2402.03300, 2024. doi: 10.48550/ARXIV.2402.03300. URL https://doi.org/10.48550/arXiv.2402.03300.

N. Shazeer. Fast transformer decoding: One write-head is all you need.  $ \underline{\text{CoRR}} $, abs/1911.02150, 2019. URL http://arxiv.org/abs/1911.02150.

J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, Z. Zhang, Z. Xie, Y. Wei, L. Wang, Z. Xiao, Y. Wang, C. Ruan, M. Zhang, W. Liang, and W. Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In W. Che, J. Nabende, E. Shutova, and M. T. Pilehvar, editors, Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2025, pages 23078–23097. Association for Computational Linguistics, 2025. URL https://aclanthology.org/2025.acl-long.1126/.

## Appendices

### A. MHA and MQA Modes of MLA

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//5d180828-4620-413b-9b5f-ea6277cbb916/markdown_0/imgs/img_in_image_box_148_803_586_1115.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A42%3A13Z%2F-1%2F%2Fe0e9baff621e4d5c831ed25a30aab8780b544201597e693906f30a29705ae039" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(a) MHA mode of MLA.</div> </div>


<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//5d180828-4620-413b-9b5f-ea6277cbb916/markdown_0/imgs/img_in_image_box_604_795_1037_1117.jpg?authorization=bce-auth-v1%2FALTAKDN8mY5KlNI7zaRpLmOqrw%2F2026-05-16T06%3A42%3A13Z%2F-1%2F%2F3f85da828668cae21dab0c22d8747eeb108b0125a36b6c535460d8a96d842be3" alt="Image" width="36%" /></div>


<div style="text-align: center;"><div style="text-align: center;">(b) MQA mode of MLA.</div> </div>


<div style="text-align: center;"><div style="text-align: center;">Figure 4 | Illustration of the MHA and MQA modes of MLA. For DeepSeek-V3.1-Terminus, the MHA mode is used for training and prefilling, while the MQA mode is used for decoding.</div> </div>


Figure 4 illustrates two aspects of MLA – the MHA and MQA modes – as well as the transformation between them.

