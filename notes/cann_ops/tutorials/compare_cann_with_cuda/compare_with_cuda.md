# Notes on the basic stage of CANN training camp Ascend C operator development — Comparative study with CUDA

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-0f3050406380

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-7c03ca6fc8c1

# Part 1

https://medium.com/@xiaodouzi6661/notes-on-the-basic-stage-of-cann-training-camp-ascend-c-operator-development-comparative-study-0f3050406380

## write first
Due to the tight construction period and the fact that I already have a lot of comprehensive and high-quality notes, I only selected some knowledge points that I think are strongly related to CUDA and wrote them in the notes.

## basic concepts
SIMD
SIMD, that is, single instruction multiple data computing: Simple Instruction Multi Data, one instruction can process multiple data

Ascend C’s computing APIs are all SIMD style.

### parallel computing
Two common methods: SPMD parallelism and pipeline parallelism

#### SPMD parallel computing principle:

1. Start a group of processes that run the same program

2. Split the data to be processed and distribute the split data into different pieces for processing.

3. Each process performs three tasks on its own data fragmentation

#### Pipeline parallelism:

1. Start a set of processes

2. Segment the data

3. Each process processes all data slices and only performs one task for input data slices (similar to time slice rotation in the operating system)

## Comparative learning CUDA
The CUDA architecture also supports SIMD operations. In CUDA, this is typically achieved through its multi-threaded parallel execution model, where multiple threads can execute the same instructions simultaneously but process different data. This is called warp-level parallel processing in CUDA, with each warp containing 32 threads executing the same instructions simultaneously.

However, when discussing CUDA, more emphasis should be placed on its SIMT characteristics;
SIMT (Single Instruction, Multiple Thread) in CUDA:

CUDA actually uses the SIMT architecture, a parallel computing model similar to but different from SIMD. In SIMT, a single instruction is executed simultaneously by multiple threads, each thread processing different data. This approach enables CUDA to efficiently manage and execute a large number of threads on the GPU, providing a high degree of parallelism.
In CUDA, a group of threads (usually 32 threads, called a warp) execute the same sequence of instructions simultaneously. Although each thread executes the same instructions, they can operate on different data elements independently, allowing personalized data processing.

Parallel computing methods in CUDA:
CUDA’s parallel computing methods, including SPMD and pipelined parallelism, still apply. However, these parallel computing methods are implemented under the SIMT framework, meaning that they are executed through multiple threads rather than just multiple data points.

## Ascend C programming model and paradigm
Parallel Computing Architecture Abstraction

### Introduction to SPMD programming model

#### Multi-level API encapsulation
1. Computing APIs, including scalar computing AP1 vector computing API and matrix computing API, respectively implement the function of calling Scalar computing unit, Vector computing unit, and Cube computing unit to perform calculations.
2. Data transfer API. The above calculation API performs calculations based on Loal Memory data, so the data needs to be transferred from Glbal Memory to Local Memory first, then use the calculation connection to complete the calculation, and finally move out from Local Memory to Global Memory. The interface that performs the transfer process is called the data transfer interface, such as the DataCopy interface.
3. Memory management API, used to allocate and manage memory, such as AllocTensor and FreeTensor interfaces.
4. Task synchronization API to complete communication and synchronization between tasks, such as EnQue and DeQue interfaces. For this type of API, developers do not need to pay attention to the internal implementation logic and can complete it using a simple AP) interface.

#### Comparative learning CUDA
Computing API in CUDA:

CUDA provides various types of computing APIs, including functions for scalar, vector, and matrix operations. These calculations are usually implemented in CUDA kernels, which take advantage of CUDA’s multi-threading capabilities to perform parallel calculations.
In CUDA, corresponding to the Scalar, Vector, and Cube computing units in Ascend C, CUDA uses different types of memory access and operation modes, such as shared memory, registers, and global memory.

Data handling API in CUDA:

Data handling in CUDA mainly involves data transfer between global memory (global memory) and local memory (such as shared memory). CUDA provides various memory copy functions, such as cudaMemcpy, for moving data between the host (CPU) and device (GPU) and between different memory areas within the device.

Memory management API in CUDA:

CUDA provides a series of APIs for memory allocation and release, such as cudaMalloc, cudaFree, etc. These functions are used to allocate and free space in the GPU’s global memory.
Task synchronization API in CUDA:

Task synchronization in CUDA is mainly implemented through streams and events. Synchronization of tasks in different CUDA streams can be achieved using APIs such as cudaStreamSynchronize and cudaEventSynchronize.

CUDA also provides a queue mechanism for controlling kernel function execution and memory operations, allowing developers to effectively organize and synchronize parallel tasks on the GPU.

#### Twin debugging
Ascend C provides a debugging method, which is to create an npu model on the cpu side and simulate its computing behavior to debug business functions. The same operator code can be used to debug accuracy in the cpu domain and debug performance in the npu domain.
CPU domain debugging
1. Run and enable ASSERT to initially intercept operator instructions or framework usage errors, such as parameters exceeding limits and instruction data addresses overlapping, which the chip does not support.
Instructions, etc. 2. You can use gdb to single-step the debugging operator to calculate the accuracy, or you can directly write printf(…) in the code to observe the output of the value.
NPU domain debugging
2. Tools can be used to obtain profiling data on real chips for fine performance tuning.

### Comparative learning CUDA
CPU domain debugging in CUDA:

CUDA provides the ability to debug on the CPU, primarily through NVIDIA’s Nsight Eclipse Edition or Visual Studio plug-in. These tools allow developers to step into and debug CUDA code on the CPU.
CUDA code can be compiled and run on the host (CPU) side to initially test the correctness of the algorithm. While this is not exactly equivalent to simulating the behavior of a GPU on a CPU, it provides a way to inspect and validate CUDA operators.
Using statements like assert can help initially intercept errors in operator instructions or framework usage. Developers can also use standard debugging techniques such as breakpoints, single-stepping, and print statements to debug code.
NPU/GPU domain debugging in CUDA:

CUDA provides tools for performance tuning, such as NVIDIA Visual Profiler and Nsight Compute. These tools allow developers to collect and analyze performance data for CUDA code executing on the GPU.
These tools can help developers identify performance bottlenecks, optimize memory access patterns and execution configurations, and more.

## Common data definitions
### GlobalTensor

### LocalTensor
Comparative learning CUDA:
In CUDA, the concepts of global memory and local memory also exist, but usually appear in different terms:

Global Memory in CUDA:
In CUDA, global memory is a memory type that can be accessed in all threads and kernel functions. It is similar to the GlobalTensor in Ascend C and is used to store data that needs to be accessed throughout the CUDA program.
CUDA provides APIs such as cudaMalloc to allocate global memory, and cudaMemcpy to copy data between global memory and host memory.

Shared Memory in CUDA:
Shared Memory in CUDA is similar to Ascend C’s LocalTensor and is a faster memory type on the GPU. It is only shared among all threads within a single CUDA block. Shared memory is used to store data that needs to be processed cooperatively by multiple threads within a block.
CUDA kernel functions can declare the use of shared memory and load and store data through specific APIs.

For the code snippet in PPT:
The SetGlobalBuffer method is used to set or copy data into a GlobalTensor, which in CUDA can be achieved by directly accessing the global memory pointer or using cudaMemcpy.
The GetValue and SetValue methods are used to access and modify the elements of a LocalTensor, which can be achieved by declaring shared memory arrays in CUDA and accessing them directly.

### Single operator implementation
Host side operator implementation:

### Kernel side operator implementation:

### Tilling

The storage of Local Memory cannot fully accommodate the input and output of the operator. It is necessary to move a part of the input each time for calculation and then move it out, and then move the next part of the input for calculation until the complete final result is obtained. This data is segmented and calculated in blocks. The process is called Tiling. The calculation program that determines the relevant parameters of the data segmentation algorithm (such as the block size of each transfer and the total number of cycles) based on the shape and other information of the operator is called Tiling implementation.

Shape derivation

1. Verification of operator parameters to achieve program robustness and improve positioning efficiency.
2. Based on the operator’s input tensor description, operator logic, and operator attributes, infer the operator’s output tensor description, including the shape, data type, and data layout format of the tensor. In this way, memory can be statically allocated for all tensors during the operator composition preparation stage to avoid the overhead caused by dynamic memory allocation.

Tiling in CUDA:

In CUDA, tiling usually refers to the process of breaking data into small pieces (tiles) for efficient computation on the GPU. Since the GPU’s shared memory is accessed faster than global memory, this approach can reduce global memory access times and latency, thereby improving performance.
CUDA developers need to write code to determine the size of each tile and how to iterate calculations inside the kernel to ensure that all data is processed. This usually involves calculating the size of the grid and blocks, as well as the number of loops that may be required.

Shape Inference in CUDA:

In CUDA, shape inference is not a built-in feature, but in deep learning frameworks such as TensorFlow and PyTorch, shape inference is provided at the framework level. For custom CUDA operators, developers need to manually calculate the shape of the output tensor based on the dimensions of the input tensor and the operation of the operator.
Shape derivation helps determine the size of memory allocations before running the kernel and ensures that the dimensions of the input and output tensors are consistent, which is critical for overall memory management and program correctness.

### Operator function debugging

UT testing (unit testing)

Test the correctness of the operator code and verify the consistency of the input and output results with the design. UT focuses on ensuring that the operator program can run normally, and the selected scenario combination should be able to cover all branches of the operator code (generally, the coverage rate should reach 100%), thereby reducing the compilation failure rate of the operator code in different scenarios.

ST test (system test)

After the custom operator part is added to the operator library, it can be tested by ST (SystemTest) to verify the correctness of the operator function in a real hardware environment.
The main function of ST testing is: based on operator test case definition files. json to generate a single operator om file; use the AscendCL interface to load and execute the single operator om file to verify the correctness of the operator execution results. The ST test will cover the operator implementation file, operator prototype definition and operator information library. It will not Test the operator adaptation plug-in.

When performing UT and ST testing in CUDA, you also need to consider the heterogeneous computing characteristics of GPUs, as well as synchronization and race condition issues that may be introduced by parallel computing. Debugging tools (such as CUDA GDB, Nsight Compute) and performance analysis tools (such as NVIDIA Visual Profiler) are also very useful during these testing phases to help developers locate problems and optimize performance. Specifically, these two methods are just testing processes and have no essential difference from Ascend C, so no comparative study will be done in this part.

# Part 2

## Tiling
Tiling structure definition: used to store Tiling related parameters.
2. Use the __global__ aicore void add_custom function on the host side to customize the operator.
3. Allocate memory for Tiling data on the host side, then copy the data from the host to the device, and use the acldrtMallocHost and acldrtMemcpy functions to perform memory operations.
Comparative learning CUDA

Tiling structure definition:

In CUDA, you can define a C++ structure to store the execution parameters of the kernel, such as the size of each tile, the number of iterations, etc. These parameters can be passed to the kernel when starting it.
Custom operator:

In CUDA, custom operators are usually implemented by writing CUDA kernel functions. These functions are executed in parallel on the GPU and are defined by the execution configuration (i.e. the size and number of thread blocks).
Memory management:

Memory management in CUDA involves memory allocation and data transfer between the host (CPU) and device (GPU). Use cudaMalloc, cudaFree to manage device memory, and use cudaMemcpy to transfer data between the host and the device.
For larger data structures, it may be necessary to use cudaMallocPitch and cudaMemcpy2D to optimize memory access patterns and reduce fragmentation.
Data transmission between Host and Device:

In CUDA, data transfer from host memory to device memory (or vice versa) is performed through the cudaMemcpy function, which has several variants, such as cudaMemcpyAsync, which can be used with CUDA streams to achieve asynchronous data transfer.

Kernel function execution:

In CUDA, executing the kernel function requires defining the dimensions of the thread grid (grid) and thread block (block). Each thread block can be thought of as a “tile” that processes a subset of the input data during execution.
Here is a sample code on how to use it in CUDA:

```cpp
// CUDA sample code

// Define Tiling-related configuration structures
struct TilingConfig {
    int tileWidth;
    int tileHeight;
    int iterations;
};

// CUDA Kernel function to implement customized parallel computing
__global__ void customKernel(float* input, float* output, TilingConfig config) {
    // Calculate the global index of the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    // Simple example operation: double input elements
    if(idx < config.tileWidth && idy < config.tileHeight) {
        for(int iter = 0; iter < config.iterations; ++iter) {
            // Here you can perform data processing based on the actual Tiling logic
            output[idy * config.tileWidth + idx] = 2 * input[idy * config.tileWidth + idx];
        }
    }
}

// Host Code
int main() {
    TilingConfig config = {32, 32, 100}; // Assume each tile is 32x32 and iterate 100 times
    size_t size = config.tileWidth * config.tileHeight * sizeof(float);
    float *input, *output;

    // Allocate memory on host and device
    cudaMallocManaged(&input, size);
    cudaMallocManaged(&output, size);

    // Initialize input data
    for(int i = 0; i < config.tileWidth * config.tileHeight; ++i) {
        input[i] = i; // Sample data
    }

    // Configure execution parameters
    dim3 blocks(1, 1); // Use a single block
    dim3 threads(config.tileWidth, config.tileHeight); // The size of each block

    // Start Kernel
    customKernel<<<blocks, threads>>>(input, output, config);

    // Wait for GPU to finish
    cudaDeviceSynchronize();

    // free memory
    cudaFree(input);
    cudaFree(output);

    return 0;
}
```

Note: Starting from the following chapters, since the content of the conceptual part is highly similar to the basic stage, some parts have been deleted and only the code part of comparative learning is shown.

### Tiling parsing function for dynamic shape scenes

In Ascend C, CPU mode and NPU mode involve pointer conversion. Use macro function CONVERT_TILING_DATA to convert _ubuf_ uint8_t* into __ubuf_tilingstruct*. The logical difference between CPU mode and NPU mode. Use macro function INIT_TILING DATA to distinguish different tiling data. initialization process.
To implement similar functionality in CUDA, we can use different functions to handle the data conversion and initialization process in CPU and GPU modes:

In Ascend C, CPU mode and NPU mode involve pointer conversion. Use macro function CONVERT_TILING_DATA to convert _ubuf_ uint8_t* into __ubuf_tilingstruct*. The logical difference between CPU mode and NPU mode. Use macro function INIT_TILING DATA to distinguish different tiling data. initialization process.
To implement similar functionality in CUDA, we can use different functions to handle the data conversion and initialization process in CPU and GPU modes:
```cpp
// Define the Tiling structure to store the parameters of the Tiling operation
struct TilingData {
    dim3 gridSize;
    dim3 blockSize;
    int tileWidth;
    int tileHeight;
    // More Tiling parameters can be added
};

// Function for converting pointers
TilingData* convertToTilingData(uint8_t* ptr) {
    // In CUDA you can cast pointer types directly    return reinterpret_cast<TilingData*>(ptr);
}

// Function to initialize TilingData
void initTilingData(TilingData* tilingData, int totalWidth, int totalHeight, int maxTileWidth, int maxTileHeight) {
    // Calculate Tiling parameters based on input and hardware constraints
    // The logic here will be similar to the macro INIT_TILING_DATA in Ascend C
    tilingData->tileWidth = min(maxTileWidth, totalWidth);
    tilingData->tileHeight = min(maxTileHeight, totalHeight);
    // ... calculate other parameters
}

// Example functions showing how to use these functions in CUDA
void exampleUsage(uint8_t* ptr, int totalWidth, int totalHeight) {
    // conversion pointer
    TilingData* tilingData = convertToTilingData(ptr);

    // InitializeTilingData
    initTilingData(tilingData, totalWidth, totalHeight, 16, 16); // Assume the maximum Tile size is 16x16

    // Configure and start the CUDA kernel according to tilingData
    // ...
}
```

### Operator debugging under CPU
Debugging with GDB:

In the Ascend C environment, you can use GDB to debug code in CPU mode. Before debugging, you need to set environment variables, then start GDB, set breakpoints, run the program, view variable values, continue execution to the next breakpoint, etc.
Provides commonly used GDB commands, such as run, break, continue, print, list, backtrace, display and quit to exit debugging.
Use print information for debugging:

In Ascend C CPU mode, it is recommended to use standard C/C++ printing functions, such as printf, std::cout, because NPU mode may not support these standard output functions.
Comparison with CUDA for debugging:

Debugging with GDB:

In CUDA, similar GDB debugging methods are available, but the version of GDB specifically for CUDA is called cuda-gdb. cuda-gdb allows developers to debug CUDA code running on the GPU.
CUDA debugging commands are similar to traditional GDB, but also include some CUDA-specific commands, such as checking the state of GPU registers or setting breakpoints on specific CUDA threads.
Use print information for debugging:

In CUDA, you can use printf in device code to print debugging information. Starting with CUDA 5.0, printf can be used in device code, although there are some limitations, such as wide character and floating point formatting not being supported in the CUDA kernel.

### Operator debugging under NPU
Debug output file:

In NPU mode, the main output files generated by debugging include *.dump and *.vcd files, which record detailed information during the execution process.
Log file:

For AI Core, debugging information is recorded in the *_core*_summary_log file, and waveform data is saved in the *_core0_wave.vcd file.
Performance analysis:

Debugging tools can help developers understand the Model execution process and performance bottlenecks in the NPU. By analyzing logs and waveform files, key performance indicators such as AI Core utilization can be identified.
Waveform analysis tools:

*.vcd files can be visualized and analyzed using specialized waveform analysis tools, providing developers with a graphical representation of execution details to facilitate problem identification and resolution.

Compare with CUDA:

Debug output:

In CUDA, debug output usually does not include wave files. CUDA debugging relies more on tools like cuda-gdb or Nsight to provide insights into code execution.
Performance analysis:

CUDA provides tools such as Nsight Compute and Nsight Systems to analyze kernel performance on the GPU. These tools provide detailed performance indicators such as memory access patterns, execution time, and pipeline efficiency.
Waveform analysis:

CUDA generally does not provide waveform analysis tools because GPU architecture and waveform analysis are more common in NPU hardware debugging. Performance analysis of CUDA focuses on optimizing code and memory access patterns through software tools.
Log file:

CUDA debugging and performance analysis information is usually displayed through console output or visual interface, rather than through log files.

### Ascend C operator delivery parts
#### Host side
[host_side](./images/host_side1.webp)

Summarize:
Header file (<KERNEL_NAME>_tiling.h):

This header file defines Tiling-related data structures that are used to store and process parameters required for Tiling operations.
It contains macro definitions and function declarations, which are necessary to set up and manage the Tiling process.
Source file (<KERNEL_NAME>.cpp):

The source file contains functions that implement the Tiling logic, such as how to split the data and how to process different data chunks.
It also contains shape derivation functions that determine the output shape based on the input shape, logic, and properties of the operator.
In addition, the source file also defines the operator registration process, including input, output and attribute specifications, as well as functions related to tiling and shape derivation.
These files form the basis of the host-side code of the operator, ensuring that the corresponding NPU computing tasks can be accurately set up and executed on the CPU.

Compare similar concepts in CUDA:

CUDA Kernel file:

In CUDA, the implementation of an operator (or kernel) is usually contained in a .cu file, which is similar to the .cpp file in Ascend C.
Similar to <KERNEL_NAME>_tiling.h, there may be a header file in CUDA (usually .cuh or .h) that defines all the data structures and auxiliary functions required by the kernel function.
CUDA Kernel registration and execution:

CUDA does not have an operator registration mechanism similar to Ascend C, because the call to the CUDA kernel is more direct and is called directly from the Host code through the CUDA Runtime API or CUDA Driver API.
Shape derivation is not a built-in function in CUDA. It is handled by the framework itself in the deep learning framework, or the developer needs to implement it in the host code.
Tiling and shape derivation:

The Tiling strategy in CUDA requires developers to implement it in the kernel function, and may require complex calculations in the Host code to determine the size of the grid and block.
CUDA also allows the index and dimension of the current thread to be obtained through built-in variables in the kernel. These variables help implement Tiling logic.

#### Kernel side
The Kernel side code example shows how to use Tiling technology to process dynamic shape data on the Ascend platform. The key steps here include obtaining Tiling data, initializing the calculation operation, and deciding whether to perform the calculation process based on the Tiling key (TILING_KEY_IS).

#### Compare CUDA
In CUDA, the process for handling dynamic shape data is similar, but there are no direct tiling keys or macros. You need to manually manage the chunking and processing of data in the kernel function. The sample code is as follows:

```cpp
__global__ void myKernel(float* input, float* output, int totalLength, int tileNum) {
    extern __shared__ float tile[]; // Use shared memory as tiles

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tileSize = totalLength / tileNum; // Assume that totalLength can be divided by tileNum
    int tileOffset = blockIdx.x * tileSize;

    // Determine whether the current thread is within the scope of the current tile
    if (idx < totalLength) {
        // Process according to the tile of the current block
        
        tile[threadIdx.x] = input[tileOffset + threadIdx.x];
        __syncthreads(); // Synchronize the threads of the current block

        // Further processing of data in tiles
        // Then write it back to global memory
        output[tileOffset + threadIdx.x] = tile[threadIdx.x];
    }
}

// Host Code
void launchMyKernel(float* input, float* output, int totalLength, int tileNum) {
    int tileSize = totalLength / tileNum; // Calculate the size of each tile
    dim3 blockSize(tileSize); // Assume blockSize is evenly divisible by tileSize
    dim3 gridSize(tileNum);

    // It is assumed here that each tile is processed by exactly one block, so the size of the shared memory is the size of one tile.
    myKernel<<<gridSize, blockSize, tileSize * sizeof(float)>>>(input, output, totalLength, tileNum);
    cudaDeviceSynchronize(); // Wait for kernel execution to complete
}
```

In this CUDA example, a kernel function myKernel is defined that uses shared memory to store data for each tile. Determine how much data each thread should process by calculating tileSize and tileOffset. In the Host function launchMyKernel, calculate the size of the grid and block based on the total data length and the number of tiles, and start the kernel.

### UT/ST Test
When development is completed, testing work needs to be carried out. Details are as follows:

UT (unit testing) process:
Unit testing is testing of the smallest testable part of a program, usually the verification of a single function or method.
The key purpose of unit testing is to verify that the logic of that piece of code works as expected.
UT testing needs to achieve the highest possible code coverage, ideally 100%, to ensure all code paths are tested.
ST (system test) process:
System testing is performed at a later stage in the software development process to verify that the entire system meets specified requirements.
The focus of ST testing is to ensure that the software as a whole behaves as expected when run.
In ST testing, test case files in .json format are usually used to guide the testing process and are executed using professional testing software or frameworks.
Compare CUDA

Performing unit testing (UT) and system testing (ST) in CUDA usually involves writing specific test code to verify the correctness and performance of operators. Unit tests usually target a single feature or specific condition, while system tests are more comprehensive, taking into account the behavior of the entire system.
CUDA UT test:
In CUDA, unit testing may use frameworks such as Google Test to ensure the correctness of a single CUDA kernel.
Testing of CUDA code may require simulating data processing on the GPU and verifying that memory copies and synchronization operations are performed correctly.
CUDA ST test:
System testing of CUDA applications may involve compiling, linking, running, and output verification of the entire application.
System testing typically involves running actual data sets to verify that performance and accuracy requirements are met.
For example, performance analysis can be performed with NVIDIA Nsight Systems, as well as using automated scripts to test different input conditions and workloads.
The code part of a Google Test for UT testing is given below.

```cpp
// add.cu
__global__ void addKernel(int *c, const int *a, const int *b, size_t n) {
    size_t index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n) {
        c[index] = a[index] + b[index];
    }
}

// add_test.cu
#include <gtest/gtest.h>
#include "add.cu"

class AddKernelTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize data and allocate memory
        cudaMalloc(&d_a, size * sizeof(int));
        cudaMalloc(&d_b, size * sizeof(int));
        cudaMalloc(&d_c, size * sizeof(int));
        
        // ... Initialize the data of d_a and d_b
    }

    void TearDown() override {
        // freeMemory
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_c);
    }

    int *d_a = nullptr;
    int *d_b = nullptr;
    int *d_c = nullptr;
    size_t size = 1024;
};

TEST_F(AddKernelTest, CanAddVectors) {
    // Call the CUDA kernel
    addKernel<<<(size + 255) / 256, 256>>>(d_c, d_a, d_b, size);
    
    // Wait for the CUDA operation to complete
    cudaDeviceSynchronize();
    
    // Inspection results (the inspection process is simplified here)
    int *h_c = new int[size];
    cudaMemcpy(h_c, d_c, size * sizeof(int), cudaMemcpyDeviceToHost);
    
    for (size_t i = 0; i < size; ++i) {
        ASSERT_EQ(h_c[i], /* expected value */);
    }
    
    delete[] h_c;
}
```

#### CUDA system testing example
System testing is usually done at a higher level, you might have a test driver that performs the complete application flow. This type of testing tends not to be done at the code level, but is performed during the build or deployment process:

```
# System test script example (bash)
#!/bin/bash

# Compile CUDA program
nvcc -o my_app main.cu

# Running a program may involve multiple different sets of inputs
./my_app input1.dat
./my_app input2.dat
# ...

# Check if the output file is as expected
# ...

# Report test results
echo "All system tests passed."
```

Note that when performing UT and ST tests in CUDA, since GPU operations are usually asynchronous, you need to ensure that the relevant operations are completed during the test. This can be achieved by calling cudaDeviceSynchronize(), which waits until the GPU completes all previous operations.