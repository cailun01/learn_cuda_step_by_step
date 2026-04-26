03 Apr 2026

# Speeding Up Expert Parallelism By Replacing All-To-All By All-Gather And Reduce-Scatter Collectives

N/A

Follow this and additional works at: https://www.tdcommons.org/dpubs_series

# SPEEDING UP EXPERT PARALLELISM BY REPLACING ALL-TO-ALL BY ALL-GATHER AND REDUCE-SCATTER COLLECTIVES

## ABSTRACT

The technology described in this paper relates to parallel processing in machine learning models, particularly speeding up expert parallelism in mixture-of-expert (MoE) architectures. A technique for replacing traditional all-to-all network collective communications with all-gather and reduce-scatter operations is proposed. For expert dispatch, accelerators can locally perform routing and top-k calculations by utilizing an all-gather operation and discarding unassigned tokens. For expert collect, a reduce-scatter operation can combine expert output activations over the network. These collective communication strategies can decrease network payload sizes and improve bandwidth utilization, particularly as the number of experts activated per token increases. Thus, training and inference for large langue models (LLMs) can be optimized by improving the speed of the expert parallelism (EP). By streamlining how data is exchanged across multiple chips, this technique significantly increases processing speeds of artificial intelligence (AI) products. In addition to the improvement in speed, the change to all-gather and reduce-scatter operations addresses the high computational costs that occur when MoE models activate multiple experts per token.

## BACKGROUND

Large language models and other machine learning architectures often employ mixture-of-expert (MoE) layers to scale model capacity while managing computational costs. Expert parallelism distributes these experts across multiple processing accelerators. In a traditional arrangement, this parallelization relies heavily on all-to-all collective communications to exchange data between accelerators. Specifically, a first all-to-all operation, often referred to as expert dispatch, routes tokens from an attention layer to their selected experts. A second all-to-all

As the model architecture evolves to use modular experts, a higher number of experts are activated per token, and the payload size for all-to-all communications grows proportional to the number of activated experts. Thus, the scaling of the payload size in proportion with the number of experts can turn the all-to-all communication step into a performance bottleneck, constraining the overall training and inference speed of models that use modular experts.
DESCRIPTION
To address the performance constraints of traditional expert parallelism, the present disclosure describes a method for replacing all-to-all collective communications with all-gather and reduce-scatter operations. In a standard mixture-of-expert layer, tokens from an attention block are processed by a router that assigns weights to token and expert pairs. For each token, a subset of experts is selected based on a top-k routing strategy. The tokens are subsequently duplicated, sorted by their expert assignments, and transmitted to the destination processing accelerators using an all-to-all communication. After the experts process the tokens, the output activations are transmitted back to the source accelerators via a second all-to-all communication, where they are multiplied by the router weights and summed.
The present disclosure describes a method for replacing the all-to-all collective communications with all-gather and reduce-scatter operations. Figure 1 provides an overview diagram of a technique for the proposed expert parallelism communication in which all-to-all collective communications are replaced by all-gather and reduce-scatter communication. The proposed expert parallelism includes two phases: an expert dispatch phase and an expert collect phase.

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//2087d376-a1b7-4ccd-be68-3d93ec1bcdc1/markdown_3/imgs/img_in_image_box_372_178_946_1162.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A16%3A50Z%2F-1%2F%2Fc98817f6d671f30a9a6b61dfbb6a5d2096d6fa7aba963f20ffd5bb95f248dede" alt="Image" width="46%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Figure 1: An overview of expert parallelism communication</div> </div>


For the expert dispatch phase, an all-gather operation can be utilized as follows. In step 1, instead of transmitting duplicated tokens to specific destination devices via an all-to-all operation, each processing accelerator gathers all the tokens from the attention output across the entire expert

parallelism group. In step 2, once a device has gathered all tokens, the device performs the routing and top-k calculations locally. In step 3, the device performs token filtering, dropping tokens that do not map to the local experts residing on that specific accelerator. In step 4, the local expert processes perform the remaining pipeline by exclusively performing computations only for the locally selected tokens. Thus, the all-gather approach can be advantageous for the expert dispatch phase because the cost of gathering all tokens is decoupled from the top-k multiplier. The payload size for the all-gather dispatch of the present techniques is determined by the number of tokens per chip, the number of devices participating in expert parallelism, and the model dimension. In contrast, in the traditional approach, the all-to-all payload size is multiplied by the top-k factor and a modularity factor, making the operation more costly as the modularity increases. Thus, as the top-k value increases, the all-gather dispatch strategy of the present techniques becomes increasingly more efficient relative to the all-to-all dispatch strategy of the traditional approach.

For the expert collect phase, the present technique utilizes a reduce-scatter operation. While all-gathering the expert output activations is a possible alternative, doing so would result in the payload growing significantly because each token yields an output activation from every activated expert. To mitigate this payload expansion, a reduce-scatter operation is employed. In step 5, during the reduce-scatter process, the expert output activations corresponding to a specific token are added together within the local network so that the network payload does not grow by a factor of top-k. The performance of the reduce-scatter operation can be influenced by the activation precision used during the computation, such as eight-bit, six-bit, or four-bit floating-point formats. Because the reduce-scatter operation involves addition, it typically uses a sixteen-bit floating-point format, which may affect the overall communication speed compared to lower precision transfers. However, even with precision adjustments, the reduce-scatter operation often outperforms a

traditional all-to-all operation for expert collection, particularly when the top-k value is high. The routing weights for each token and expert pair can also be sent to the corresponding experts during this phase, but the tensor size for these weights is relatively small and introduces minimal overhead.

After the expert dispatch and expert collect phases are completed for the tokens, in step 6, the output activations are transmitted back to the source accelerators from whom the tokens were received. The source accelerators receive and process the output activations.

It is to be understood that the performance characteristics of these communication strategies are also influenced by the underlying network topology, such as a torus network. The effective bandwidth of an all-to-all operation is typically limited by the minimum bisection bandwidth across all dimensions of the network. Conversely, the bandwidth for an all-gather operation scales with the number of physical interconnect dimensions utilized. As the number of devices in the expert parallelism group scales, the all-to-all bandwidth scales up faster than the all-gather bandwidth. By analyzing the ratio of the communication payload sizes and the available network bandwidth, an optimal collective communication strategy can be determined for a given hardware configuration and model architecture. This flexibility allows the system to adapt to various deployment environments.

Moreover, the selection of collective communication strategies can be performed independently for the expert dispatch and expert collect phases. For instance, a system may implement an all-gather operation for expert dispatch while continuing to use an all-to-all operation for expert collect if the reduce-scatter operation proves less efficient for a specific configuration. Alternatively, both phases can be upgraded to use the all-gather and reduce-scatter operations. This independent substitution strategy ensures that an optimal communication method can be selected for each phase of the machine learning workload, whether the workload is during

the forward pass and backward pass of training, or during inference serving. Moreover, a measure of how much speeding up is expected by changing from all-to-all communication for each stage can be made. For example, if the network configuration is already optimized for all-to-all communication, the change to expert dispatch or expert collect may not provide an improvement. Therefore, a comparison can be made for optimal communication method for a given network and workload such that the best configuration can be selected. The approaches described herein are broadly applicable to various models and hardware accelerators and can be combined with other parallelization techniques to further enhance computational efficiency.

Figure 2 illustrates an example architecture for all-gather for the expert dispatch, and Figure 3 illustrates an example architecture for the reduce-scatter for the expert collect. As mentioned above, a system can implement both phases, i.e., both the all-gather and the reduce-scatter, or implement just one phase while continuing to use all-to-all for the other phase.

## All-gather for expert dispatch

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//28d2460b-080c-4539-bf6c-ec46da28a9f8/markdown_2/imgs/img_in_image_box_149_214_942_1163.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A16%3A50Z%2F-1%2F%2F5808c1b2ded6ea42369718c80054d967abfbe2af8c57ae308759c81acf2aac2d" alt="Image" width="64%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 2: An illustration of an example architecture for all-gather for expert dispatch</div> </div>


### Reduce-scatter for expert collect

<div style="text-align: center;"><img src="https://pplines-online.bj.bcebos.com/deploy/official/paddleocr/pp-ocr-vl-15//28d2460b-080c-4539-bf6c-ec46da28a9f8/markdown_3/imgs/img_in_image_box_238_222_984_1144.jpg?authorization=bce-auth-v1%2FALTAKzReLNvew3ySINYJ0fuAMN%2F2026-04-12T10%3A16%3A51Z%2F-1%2F%2F2b3a3d6ac5849541c1937c46ef68d437865c57be6cd679d63ba3bd848db68c92" alt="Image" width="60%" /></div>


<div style="text-align: center;"><div style="text-align: center;">Fig. 3: An illustration of an example architecture for reduce-scatter for expert collect</div> </div>


For the expert dispatch phase, as shown in Figure 2, each processing accelerator can gather all tokens from the attention outputs across an expert parallelism group, for example, from tensor processing units (TPUs) 0 and 1. The accelerator can perform routing and top-k calculations locally.

The accelerator can perform token filtering dropping tokens that do not map to the local experts residing on the accelerator. Only the remaining tokens are forwarded for the remaining pipeline for performing computations exclusively for the locally selected tokens. The expert output from the dispatch phase can then be forwarded for the next phase. If the reduce-scatter is used in the next phase, the process can proceed as shown in Figure 3. The expert output activations from the expert dispatch phase corresponding to a specific token can be added together within the local network. The addition can include sorting the tokens into their original spots, locally combining the sorted tokens, and adding together expert output activations corresponding to each specific token within the local network. The expert output can be forwarded to the attention from whom the token was received.

The all-gather and reduce-scatter experts of this paper have advantages in that the amount of communication across the devices is reduced. Thus, the training of models, such as LLMs, can take less time and can consume less resources.

