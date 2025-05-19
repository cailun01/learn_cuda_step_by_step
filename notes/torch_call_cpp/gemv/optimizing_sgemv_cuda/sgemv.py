import os
import torch
from torch.utils.cpp_extension import load

# Set CUDA architecture for RTX 4090
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"

# Build the extension
sgemv = load(
    name="sgemv",
    sources=["0_native.cu", "build_sgemv.cc"],
)

mat = torch.randn(100, 100, device="cuda")
vec = torch.randn(100, device="cuda")
baseline = torch.matmul(mat, vec)

naive_res = sgemv.naive_sgemv(mat, vec)

print(torch.allclose(naive_res, baseline))