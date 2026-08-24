# 学习版 SM90 BF16 GEMM（不再依赖 CUTLASS / DeepGEMM 头文件）
# 需要：CUDA 12+、Hopper (sm_90a)
#
#   make
#   make run
#   make run M=256 N=256 K=512

NVCC     ?= $(firstword $(wildcard /usr/local/cuda/bin/nvcc /usr/local/cuda-12/bin/nvcc) nvcc)
ARCH     ?= sm_90a
TARGET   := sm90_bf16_gemm_learn

NVCCFLAGS := -std=c++20 -O3 -arch=$(ARCH) \
             --expt-relaxed-constexpr \
             -Xcompiler -Wno-psabi

LIBS := -lcuda

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cu kernel.cuh
	$(NVCC) $(NVCCFLAGS) main.cu -o $@ $(LIBS)

run: $(TARGET)
	@if [ -n "$(M)" ]; then ./$(TARGET) $(M) $(N) $(K); else ./$(TARGET); fi

clean:
	rm -f $(TARGET)
