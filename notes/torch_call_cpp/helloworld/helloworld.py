import os
from torch.utils.cpp_extension import load

# Set CUDA architecture for RTX 4090
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"

# Build the extension
helloworld = load(
    name="helloworld",
    sources=["helloworld.cc", "build_helloworld.cc"],
)

i = helloworld.hello_world_func()
print(f"hello_world function result: {i}")