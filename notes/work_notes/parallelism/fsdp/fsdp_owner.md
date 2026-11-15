如何看待Pytorch 原生Fully Sharded Data Para
https://www.zhihu.com/question/642793891/answer/2086065052273189587

disclaim: fsdp2作者，掩面看完大家吐槽，分享下我的视角

1. **关于“zero stage开到1和2都已经足够了”，需不需要zero3** 

**OOM是第一考虑** : FSDP2在TorchTune里会处理batch size = 1的LoRA finetuning。GPU memory有限的情况下，不OOM，把job跑起来就很开心了，这时候zero3 / fully_shard(model, reshard_after_forward=True) 就是那个救命稻草

**省出来的memory可以增加batch size: ** 在不OOM的情况下，我们有两个选

- zero2 / reshard_after_forward=False，避免AG暴露，把GPU memory用在full parameter上 
- zero3 / reshard_after_forward=True, 把GPU memory用在增加batch size上，但AG可能会暴露
- 本质上，我们在不OOM的情况下，找一个Token per second最大化的方案，FSDP2 reshard_after_forward=True/False就是这个开关

**2. ”FSDPv2引入了DTensor的抽象来做4D并行“，DTensor抽象在MoE失效** 

**sharding metadata是第一考虑：** DTensor最有用的部分是sharding metadata，比如

- Shard(0)表示把parameter按dim0切开，例如MoE里的dim0是number_of_expert
- Shard(1)表示把parmaeter按dim1切开，例如FeedForward里w13是[2, F, D]，dim0太小，按dim1切开可以省掉很多padding
- 这些sharding metadata主要给DCP (checkpointing)使用，可以把DTensor看成是sharding metadata的container，可以不用DTensor，但一定要有这些sharding metadata

**DTensor用于forward/backward已经淡出舞台：** DTensor是在Tensor Parallel的背景下的产物，Shard(0) / Shard(1)非常适合描述matmul input和weight的切分。但模型后来走向MoE，虽然不适合表达token dispatch - combine，但compute过后用DTensor描述expert parallel按Shard(0)切分dim0 number_of_experts非常合适，依然是sharding metadata最有用

**3. "要求一个sharded模块里面的dtype都一样", 很不方便的** 

**积极改正，支持fp32/bf16混合：** RMSNorm, MoE gate, KDA部分weight要求fp32，其他weight可以进行bf16 compute，感谢社区反馈，我们最近就会加上这个支持：[https://github.com/pytorch/pytorch/pull/196626](https://github.com/pytorch/pytorch/pull/196626) ，并且在TorchTitan里展示如何使用

**为啥当初要求dtype一样: ** 这就需要扯个虚的，pytorch设计原则是"Simple Over Easy", "Explicit is better than implicit"

- 一个fully_shard(layer)确定性对应一个all-gather和一个reduce-scatter：有几个dtype就触发几个collective属于easy over simple, implicit over explicit
- all-gather是可以把bf16/fp32放在一起的，这就是为什么我们改进mixed precision，可以给param配置不同的param_dtype: [https://github.com/pytorch/pytorch/pull/196626](https://github.com/pytorch/pytorch/pull/196626)
- reduce-scatter一定需要同一个dtype：因为有gradient reduction (sum / avg)，NCCL或者手写comm kernel都需要指定一个dtype，好在目前fp32 gradient reduction是一个普遍需求，无论param是bf16还是fp32

**4. "这玩意貌似就是meta的一个老哥在维护"：** 是在说我？

欢迎大家来pytorch发issue，比如fp32/bf16 mixed precision就给我狠狠上了一课：[https://github.com/pytorch/pytorch/issues/156784](https://github.com/pytorch/pytorch/issues/156784) ，不要客气，@weifengpy： [https://github.com/weifengpy](https://github.com/weifengpy)