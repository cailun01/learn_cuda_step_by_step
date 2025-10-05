# adapt from https://github.com/huggingface/picotron/blob/main/picotron/tensor_parallel/tensor_parallel.py

tp_process_group = torch.distributed.new_group(backend="nccl")

class CopyToModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_output):
        if tp_process_group.get_world_size() == 1:
          return grad_output
        dist.all_reduce(grad_output, op=dist.ReduceOp.SUM, group=tp_process_group)
        return grad_output


class ColumnParallelLinear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tp_world_size: int = 1,
        tp_rank: int = 0,
    ) -> None:
        super(ColumnParallelLinear, self).__init__()

        self.tp_world_size = tp_process_group.get_world_size()
        self.tp_rank = tp_process_group.get_rank()

        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

        self.output_size_per_partition = out_features // tp_world_size
        self.weight = torch.nn.Parameter(torch.Tensor(self.output_size_per_partition, self.in_features))
        if bias:
            self.bias = torch.nn.Parameter(torch.Tensor(self.output_size_per_partition))
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with the default initialization method used for nn.Linear in PyTorch
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.output_size_per_partition
        weight_list = torch.split(master_weight, self.output_size_per_partition, dim=0)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, input_):
        input_parallel = CopyToModelParallelRegion.apply(input_)
        output = F.linear(input_parallel, self.weight, self.bias)
        return output


class ReduceFromModelParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if tp_process_group.get_world_size() == 1:
            return x
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=tp_process_group)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class RowParallelLinear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
    ) -> None:
        super(RowParallelLinear, self).__init__()

        self.tp_world_size = tp_process_group.get_world_size()
        self.tp_rank = tp_process_group.get_rank()

        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

        self.input_size_per_partition = in_features // tp_world_size
        self.weight = torch.nn.Parameter(torch.Tensor(self.out_features, self.input_size_per_partition))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.out_features))
            # Always initialize bias to zero.
            with torch.no_grad():
                self.bias.zero_()
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weight tensor with same dtype and device as self.weight
        master_weight = torch.empty(
            self.out_features, 
            self.in_features, 
            dtype=self.weight.dtype,
            device=self.weight.device,
            requires_grad=False
        )
        
        # Calculate bound based on master weight's input dimension
        k = 1 / master_weight.size(1)
        bound = math.sqrt(k)    
        torch.nn.init.uniform_(master_weight, -bound, bound)
        
        # Split the model into size of self.input_size_per_partition
        weight_list = torch.split(master_weight, self.input_size_per_partition, dim=1)
        self.weight.data = weight_list[self.tp_rank].contiguous()

    def forward(self, x):
        # X_i * W_i^T + b
        output_parallel = F.linear(x, self.weight)
        # All-reduce across all the partitions.
        output = ReduceFromModelParallelRegion.apply(output_parallel)
        return output if self.bias is None else output + self.bias