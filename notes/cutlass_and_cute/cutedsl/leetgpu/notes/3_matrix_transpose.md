# Solution 1
## 代码

```py
import cutlass
import cutlass.cute as cute


@cute.kernel
def transpose_kernel(input: cute.Tensor, output: cute.Tensor, rows: cute.Int32, cols: cute.Int32) -> None:
    tx, ty, _ = cute.arch.thread_idx()
    dx, dy, _ = cute.arch.block_dim()
    bx, by, _ = cute.arch.block_idx()
    row = ty + dy * by
    col = tx + dx * bx

    if row < rows and col < cols:
        output[col, row] = input[row, col]


@cute.jit
def solve(input: cute.Tensor, output: cute.Tensor, rows: cute.Int32, cols: cute.Int32):
    block_size = 32

    grid_size = (cute.ceil_div(cols, block_size), cute.ceil_div(rows, block_size), 1)
    block_sizes = (block_size, block_size, 1)
    transpose_kernel(input, output, rows, cols).launch(
        grid=grid_size,
        block=block_sizes
    )


if __name__ == "__main__":
    import torch
    from cutlass.cute.runtime import from_dlpack

    rows = 1024
    cols = 1024

    # 初始化数据
    input_tensor = torch.randn((rows, cols), dtype=torch.float32, device="cuda")
    output_tensor = torch.zeros((cols, rows), dtype=torch.float32, device="cuda")

    # 转换为 cute tensor
    input_cute = from_dlpack(input_tensor)
    output_cute = from_dlpack(output_tensor)

    # 运行 solve
    solve(input_cute, output_cute, rows, cols)

    # 验证
    expected = input_tensor.T
    assert torch.allclose(output_tensor, expected), "测试失败: 结果不匹配"
    print("测试通过!")

```

## profile
### ncu profile 

```bash
ncu python3 3_matrix_transpose_solution_1.py
```

#### profile结果分析

```

  kernel_cutlass_transpose_kernel_tensorptrf32gmemo1024102410241_tensorptrf32gmemo1024102410241___0 (32, 32, 1)x(32, 32, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.23
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        77606
    Memory Throughput                 %        85.48
    DRAM Throughput                   %        23.13
    Duration                         us        34.78
    L1/TEX Cache Throughput           %        43.41
    L2 Cache Throughput               %        85.48
    SM Active Cycles              cycle     69763.41
    Compute (SM) Throughput           %         2.67
    ----------------------- ----------- ------------

    INF   This workload is utilizing greater than 80.0% of the available compute or memory performance of the device.   
          To further improve performance, work will likely need to be shifted from the most utilized to another unit.   
          Start by analyzing L2 in the Memory Workload Analysis section.                                                

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                  1024
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte            8.19
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread         1048576
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                   8
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            4
    Block Limit Shared Mem                block            8
    Block Limit Warps                     block            1
    Theoretical Active Warps per SM        warp           32
    Theoretical Occupancy                     %        66.67
    Achieved Occupancy                        %        36.55
    Achieved Active Warps Per SM           warp        17.55
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 45.17%                                                                                    
          The difference between calculated theoretical (66.7%) and measured achieved occupancy (36.6%) can be the      
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Local Speedup: 33.33%                                                                                    
          The 8.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (66.7%) is limited by the number of warps within  
          each block.                                                                                                   

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     82261.33
    Total DRAM Elapsed Cycles        cycle      4268032
    Average L1 Active Cycles         cycle     69763.41
    Total L1 Elapsed Cycles          cycle      9814868
    Average L2 Active Cycles         cycle     65555.11
    Total L2 Elapsed Cycles          cycle      2494116
    Average SM Active Cycles         cycle     69763.41
    Total SM Elapsed Cycles          cycle      9814868
    Average SMSP Active Cycles       cycle     64894.80
    Total SMSP Elapsed Cycles        cycle     39259472
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.004%                                                                                          
          One or more SMs have a much higher number of active cycles than the average number of active cycles.          
          Additionally, other SMs have a much lower number of active cycles than the average number of active cycles.   
          Maximum instance value is 5.50% above the average, while the minimum instance value is 7.37% below the        
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 9.436%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 11.15% above the average, while the minimum instance value is 17.43% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.004%                                                                                          
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L1 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 5.50% above the average, while the minimum instance value is 7.37% below    
          the average.                                                            
```

基于代码和 ncu (Nsight Compute) 的 Profile 结果，以下是对该 Naive Matrix Transpose（朴素矩阵转置）实现的初步分析：

### 1. 核心 Kernel 定位
在 Profile 结果中，真正对应你写的转置代码的 Kernel 是：
`kernel_cutlass_transpose_kernel_tensorptrf32gmemo1024102410241_tensorptrf32gmemo1024102410241___0` (Profile 第 263 行)。
其他大量的 `vectorized_elementwise_kernel` 和 `elementwise_kernel` 是 PyTorch 在初始化数据 (`torch.randn`) 和验证结果时产生的，可以忽略。

### 2. 代码层面的性能瓶颈分析
从代码逻辑来看，这是最基础的转置实现，存在经典的 **非合并内存访问 (Uncoalesced Memory Access)** 问题。

```python
    # tx 对应列索引 col 的变化 (连续线程 tx 0,1,2... 对应 col 0,1,2...)
    col = tx + dx * bx
    row = ty + dy * by

    # input Shape: (rows, cols) -> (1024, 1024)
    # output Shape: (cols, rows) -> (1024, 1024)

    # 读取：input[row, col]
    # 同一个 Warp 内，row 不变，col 连续变化。
    # 内存地址连续 (Row-Major)，这是 合并访问 (Coalesced)，效率高。
    
    # 写入：output[col, row]
    # 同一个 Warp 内，row 不变，col 连续变化。
    # 在 output 矩阵中，col 是第一维（行索引）。
    # output[0, row], output[1, row]... 在内存中相隔一整行 (1024 * 4 bytes)。
    output[col, row] = input[row, col]
```

**结论**：**写入操作是非合并的**。同一个 Warp 的 32 个线程试图写入 32 个在内存中相距甚远的地址。这将导致大量的内存事务（Memory Transactions），极大地浪费显存带宽。

### 3. NCU Profile 数据解读

#### A. 吞吐量分析 (SOL - Speed Of Light)
*   **Memory Throughput**: **85.48%** (第 271 行)
*   **Compute (SM) Throughput**: **2.67%** (第 277 行)

**分析**：
1.  这是一个典型的 **Memory Bound (显存受限)** Kernel。
2.  85.48% 的内存吞吐量看起来很高，但这具有欺骗性。由于发生了非合并写入，显存控制器非常忙碌地处理大量零散的内存请求。
    *   例如：写入 4 个字节可能触发了一次 32 字节甚至更长的 Cache Line 传输。
    *   虽然硬件报告带宽利用率高（总线很忙），但**有效带宽 (Effective Bandwidth)** 很低。绝大部分传输的数据是无用的（Write Over-fetch）。

#### B. Cache 行为
*   **L2 Cache Throughput**: **85.48%** (第 275 行)
*   **L1/TEX Cache Throughput**: **43.41%** (第 274 行)

**分析**：
L2 吞吐量与 DRAM 吞吐量一致且处于高位，说明 L2 缓存没能有效过滤掉对显存的请求。这是非合并写的典型特征：每个线程都穿透 L1 直接冲击 L2 和 DRAM。

#### C. 占用率 (Occupancy)
*   **Achieved Occupancy**: **36.55%** (第 315 行)
*   **Theoretical Occupancy**: **66.67%** (第 314 行)

**分析**：
实际占用率偏低。虽然可以通过调整 Block Size 或 Register 使用来优化，但在当前的场景下，**占用率不是主要矛盾**。即使提高了占用率，显存带宽依然是瓶颈（已经被非合并写塞满了）。

### 总结
这个 Kernel 是一个教科书式的 **Naive Transpose** 案例：
1.  **读**是合并的（高效）。
2.  **写**是跨步/非合并的（低效，性能杀手）。
3.  Profile 显示的高 Memory Throughput 实际上反映了硬件在低效地处理大量离散的内存请求。

**优化方向**：
需要使用 **Shared Memory (共享内存)** 进行 Tiling (分块)。
1.  将数据从 Global Memory **合并读取** 到 Shared Memory Tile。
2.  在 Shared Memory 内部进行转置（调整索引）。
3.  从 Shared Memory **合并写入** 到 Global Memory。
这样可以将读写操作都变成合并访问，大幅提升有效带宽。

#### 完整profile结果
```
==PROF== Connected to process 577 (/usr/bin/python3.12)
==PROF== Profiling "distribution_elementwise_grid..." - 0: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 1: 0%....50%....100% - 8 passes
==PROF== Profiling "kernel_cutlass_transpose_kern..." - 2: 0%....50%....100% - 8 passes
==PROF== Profiling "elementwise_kernel" - 3: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 4: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 5: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 6: 0%....50%....100% - 8 passes
==PROF== Profiling "elementwise_kernel" - 7: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 8: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 9: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 10: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 11: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 12: 0%....50%....100% - 8 passes
==PROF== Profiling "elementwise_kernel" - 13: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 14: 0%....50%....100% - 8 passes
==PROF== Profiling "vectorized_elementwise_kernel" - 15: 0%....50%....100% - 8 passes
==PROF== Profiling "reduce_kernel" - 16: 0%....50%....100% - 8 passes
==PROF== Disconnected from process 577
[577] python3.12@127.0.0.1
  void at::<unnamed>::distribution_elementwise_grid_stride_kernel<float, 4, void templates::normal_and_transform<float, float, at::CUDAGeneratorImpl *, void templates::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void at::<unnamed>::distribution_nullary_kernel<float, float, float4, at::CUDAGeneratorImpl *, void templates::normal_and_transform<float, float, at::CUDAGeneratorImpl *, void templates::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T3, T4)::[lambda(curandStatePhilox4_32_10 *) (instance 2)], void templates::normal_kernel<at::CUDAGeneratorImpl *>(const at::TensorBase &, double, double, T1)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 2)]::operator ()() const::[lambda(float) (instance 1)]>(at::TensorIteratorBase &, T4, const T5 &, T6)::[lambda(int, float) (instance 1)]>(long, at::PhiloxCudaState, T3, T4) (768, 1, 1)x(256, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.12
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        13423
    Memory Throughput                 %        31.14
    DRAM Throughput                   %         0.81
    Duration                         us         6.05
    L1/TEX Cache Throughput           %        15.44
    L2 Cache Throughput               %        31.14
    SM Active Cycles              cycle     10476.60
    Compute (SM) Throughput           %        52.68
    ----------------------- ----------- ------------

    OPT   This workload exhibits low compute throughput and memory bandwidth utilization relative to the peak           
          performance of this device. Achieved compute throughput and/or memory bandwidth below 60.0% of peak           
          typically indicate latency issues. Look at Scheduler Statistics and Warp State Statistics for potential       
          reasons.                                                                                                      

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   256
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                    768
    Registers Per Thread             register/thread              40
    Shared Memory Configuration Size           Kbyte           16.38
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          196608
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                   1
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            6
    Block Limit Shared Mem                block           16
    Block Limit Warps                     block            6
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        67.59
    Achieved Active Warps Per SM           warp        32.44
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 32.41%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (67.6%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle       493.33
    Total DRAM Elapsed Cycles        cycle       734208
    Average L1 Active Cycles         cycle     10476.60
    Total L1 Elapsed Cycles          cycle      1701622
    Average L2 Active Cycles         cycle      4985.56
    Total L2 Elapsed Cycles          cycle       431460
    Average SM Active Cycles         cycle     10476.60
    Total SM Elapsed Cycles          cycle      1701622
    Average SMSP Active Cycles       cycle     10454.10
    Total SMSP Elapsed Cycles        cycle      6806488
    -------------------------- ----------- ------------

  void at::vectorized_elementwise_kernel<4, at::FillFunctor<float>, std::array<char *, 1>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.09
    SM Frequency                    Ghz         2.21
    Elapsed Cycles                cycle         7571
    Memory Throughput                 %        55.04
    DRAM Throughput                   %         0.17
    Duration                         us         3.42
    L1/TEX Cache Throughput           %        27.31
    L2 Cache Throughput               %        55.04
    SM Active Cycles              cycle      3914.15
    Compute (SM) Throughput           %         3.41
    ----------------------- ----------- ------------

    OPT   This kernel grid is too small to fill the available resources on this device, resulting in only 0.7 full      
          waves across all SMs. Look at Launch Statistics for more details.                                             

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           32
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        28.99
    Achieved Active Warps Per SM           warp        13.92
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 71.01%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (29.0%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle        58.67
    Total DRAM Elapsed Cycles        cycle       414720
    Average L1 Active Cycles         cycle      3914.15
    Total L1 Elapsed Cycles          cycle       961888
    Average L2 Active Cycles         cycle      3991.78
    Total L2 Elapsed Cycles          cycle       243180
    Average SM Active Cycles         cycle      3914.15
    Total SM Elapsed Cycles          cycle       961888
    Average SMSP Active Cycles       cycle      3748.70
    Total SMSP Elapsed Cycles        cycle      3847552
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 10.67%                                                                                          
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 20.48% above the average, while the minimum instance value is 28.77% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 11.71%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 23.46% above the average, while the minimum instance value is 45.77% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 10.67%                                                                                          
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 20.48% above the average, while the minimum instance value is 28.77% below the      
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 10.12%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 17.13% above the average, while the minimum instance value is 3.58% below the       
          average.                                                                                                      

  kernel_cutlass_transpose_kernel_tensorptrf32gmemo1024102410241_tensorptrf32gmemo1024102410241___0 (32, 32, 1)x(32, 32, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.23
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        77606
    Memory Throughput                 %        85.48
    DRAM Throughput                   %        23.13
    Duration                         us        34.78
    L1/TEX Cache Throughput           %        43.41
    L2 Cache Throughput               %        85.48
    SM Active Cycles              cycle     69763.41
    Compute (SM) Throughput           %         2.67
    ----------------------- ----------- ------------

    INF   This workload is utilizing greater than 80.0% of the available compute or memory performance of the device.   
          To further improve performance, work will likely need to be shifted from the most utilized to another unit.   
          Start by analyzing L2 in the Memory Workload Analysis section.                                                

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                  1024
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte            8.19
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread         1048576
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                   8
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            4
    Block Limit Shared Mem                block            8
    Block Limit Warps                     block            1
    Theoretical Active Warps per SM        warp           32
    Theoretical Occupancy                     %        66.67
    Achieved Occupancy                        %        36.55
    Achieved Active Warps Per SM           warp        17.55
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 45.17%                                                                                    
          The difference between calculated theoretical (66.7%) and measured achieved occupancy (36.6%) can be the      
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Local Speedup: 33.33%                                                                                    
          The 8.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (66.7%) is limited by the number of warps within  
          each block.                                                                                                   

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     82261.33
    Total DRAM Elapsed Cycles        cycle      4268032
    Average L1 Active Cycles         cycle     69763.41
    Total L1 Elapsed Cycles          cycle      9814868
    Average L2 Active Cycles         cycle     65555.11
    Total L2 Elapsed Cycles          cycle      2494116
    Average SM Active Cycles         cycle     69763.41
    Total SM Elapsed Cycles          cycle      9814868
    Average SMSP Active Cycles       cycle     64894.80
    Total SMSP Elapsed Cycles        cycle     39259472
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.004%                                                                                          
          One or more SMs have a much higher number of active cycles than the average number of active cycles.          
          Additionally, other SMs have a much lower number of active cycles than the average number of active cycles.   
          Maximum instance value is 5.50% above the average, while the minimum instance value is 7.37% below the        
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 9.436%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 11.15% above the average, while the minimum instance value is 17.43% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.004%                                                                                          
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L1 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 5.50% above the average, while the minimum instance value is 7.37% below    
          the average.                                                                                                  

  void at::elementwise_kernel<128, 4, void at::gpu_kernel_impl_nocast<at::BinaryFunctor<float, float, bool, at::<unnamed>::CompareEqFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) (2048, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.22
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        37341
    Memory Throughput                 %        79.71
    DRAM Throughput                   %        59.73
    Duration                         us        16.74
    L1/TEX Cache Throughput           %        38.53
    L2 Cache Throughput               %        79.71
    SM Active Cycles              cycle     31492.06
    Compute (SM) Throughput           %         8.65
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to see where the   
          memory system bottleneck is. Check memory replay (coalescing) metrics to make sure you're efficiently         
          utilizing the bytes transferred. Also consider whether it is possible to do more work per memory access       
          (kernel fusion) or whether there are values you can (re)compute.                                              

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   2048
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          262144
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                1.33
    -------------------------------- --------------- ---------------

    OPT   Est. Speedup: 50%                                                                                             
          A wave of thread blocks is defined as the maximum number of blocks that can be executed in parallel on the    
          target GPU. The number of blocks in a wave depends on the number of multiprocessors and the theoretical       
          occupancy of the kernel. This kernel launch results in 1 full waves and a partial wave of 512 thread blocks.  
          Under the assumption of a uniform execution duration of all thread blocks, this partial wave may account for  
          up to 50.0% of the total runtime of this kernel. Try launching a grid with no partial wave. The overall       
          impact of this tail effect also lessens with the number of full waves executed for a grid. See the Hardware   
          Model (https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-hw-model) description for     
          more details on launch configurations.                                                                        

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           32
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        80.12
    Achieved Active Warps Per SM           warp        38.46
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 19.88%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (80.1%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle       102144
    Total DRAM Elapsed Cycles        cycle      2052096
    Average L1 Active Cycles         cycle     31492.06
    Total L1 Elapsed Cycles          cycle      4973082
    Average L2 Active Cycles         cycle     28987.42
    Total L2 Elapsed Cycles          cycle      1199736
    Average SM Active Cycles         cycle     31492.06
    Total SM Elapsed Cycles          cycle      4973082
    Average SMSP Active Cycles       cycle     31280.75
    Total SMSP Elapsed Cycles        cycle     19892328
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.577%                                                                                          
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 8.11% above the average, while the minimum instance value is 17.66% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.982%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 8.67% above the average, while the minimum instance value is 25.30% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.577%                                                                                          
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 8.11% above the average, while the minimum instance value is 17.66% below the       
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::AUnaryFunctor<float, float, float, binary_internal::MulFunctor<float>>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.19
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        17871
    Memory Throughput                 %        78.43
    DRAM Throughput                   %        78.43
    Duration                         us         8.03
    L1/TEX Cache Throughput           %        15.12
    L2 Cache Throughput               %        26.18
    SM Active Cycles              cycle     11275.33
    Compute (SM) Throughput           %         2.10
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              28
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        44.54
    Achieved Active Warps Per SM           warp        21.38
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 55.46%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (44.5%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     64185.33
    Total DRAM Elapsed Cycles        cycle       982016
    Average L1 Active Cycles         cycle     11275.33
    Total L1 Elapsed Cycles          cycle      1954382
    Average L2 Active Cycles         cycle     10635.89
    Total L2 Elapsed Cycles          cycle       574236
    Average SM Active Cycles         cycle     11275.33
    Total SM Elapsed Cycles          cycle      1954382
    Average SMSP Active Cycles       cycle     11061.29
    Total SMSP Elapsed Cycles        cycle      7817528
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.016%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 8.30% above the average, while the minimum instance value is 13.74% below the average.      

  void at::vectorized_elementwise_kernel<4, at::AbsFunctor<float>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.19
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        15939
    Memory Throughput                 %        62.62
    DRAM Throughput                   %        62.62
    Duration                         us         7.17
    L1/TEX Cache Throughput           %        14.91
    L2 Cache Throughput               %        29.36
    SM Active Cycles              cycle     11609.02
    Compute (SM) Throughput           %         2.07
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              30
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        45.83
    Achieved Active Warps Per SM           warp        22.00
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 54.17%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (45.8%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     45741.33
    Total DRAM Elapsed Cycles        cycle       876544
    Average L1 Active Cycles         cycle     11609.02
    Total L1 Elapsed Cycles          cycle      1981984
    Average L2 Active Cycles         cycle     11059.94
    Total L2 Elapsed Cycles          cycle       512136
    Average SM Active Cycles         cycle     11609.02
    Total SM Elapsed Cycles          cycle      1981984
    Average SMSP Active Cycles       cycle     11370.81
    Total SMSP Elapsed Cycles        cycle      7927936
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.033%                                                                                          
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 8.05% above the average, while the minimum instance value is 13.21% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 7.169%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 9.76% above the average, while the minimum instance value is 14.01% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.033%                                                                                          
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 8.05% above the average, while the minimum instance value is 13.21% below the       
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::CUDAFunctorOnSelf_add<float>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.15
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        15694
    Memory Throughput                 %        61.43
    DRAM Throughput                   %        61.43
    Duration                         us         7.07
    L1/TEX Cache Throughput           %        14.33
    L2 Cache Throughput               %        29.91
    SM Active Cycles              cycle     11347.27
    Compute (SM) Throughput           %         1.99
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              32
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        45.12
    Achieved Active Warps Per SM           warp        21.66
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 54.88%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (45.1%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     44085.33
    Total DRAM Elapsed Cycles        cycle       861184
    Average L1 Active Cycles         cycle     11347.27
    Total L1 Elapsed Cycles          cycle      2060976
    Average L2 Active Cycles         cycle     10769.72
    Total L2 Elapsed Cycles          cycle       504216
    Average SM Active Cycles         cycle     11347.27
    Total SM Elapsed Cycles          cycle      2060976
    Average SMSP Active Cycles       cycle     11104.18
    Total SMSP Elapsed Cycles        cycle      8243904
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.53%                                                                                           
          One or more SMs have a much higher number of active cycles than the average number of active cycles.          
          Additionally, other SMs have a much lower number of active cycles than the average number of active cycles.   
          Maximum instance value is 9.27% above the average, while the minimum instance value is 9.04% below the        
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 7.613%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 11.04% above the average, while the minimum instance value is 14.76% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.53%                                                                                           
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L1 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 9.27% above the average, while the minimum instance value is 9.04% below    
          the average.                                                                                                  

  void at::elementwise_kernel<128, 2, void at::gpu_kernel_impl_nocast<at::CUDAFunctor_add<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) (4096, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.21
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        42518
    Memory Throughput                 %        80.91
    DRAM Throughput                   %        60.66
    Duration                         us        19.07
    L1/TEX Cache Throughput           %        44.67
    L2 Cache Throughput               %        80.91
    SM Active Cycles              cycle     37707.95
    Compute (SM) Throughput           %         6.72
    ----------------------- ----------- ------------

    INF   This workload is utilizing greater than 80.0% of the available compute or memory performance of the device.   
          To further improve performance, work will likely need to be shifted from the most utilized to another unit.   
          Start by analyzing L2 in the Memory Workload Analysis section.                                                

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   4096
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          524288
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                2.67
    -------------------------------- --------------- ---------------

    OPT   Est. Speedup: 33.33%                                                                                          
          A wave of thread blocks is defined as the maximum number of blocks that can be executed in parallel on the    
          target GPU. The number of blocks in a wave depends on the number of multiprocessors and the theoretical       
          occupancy of the kernel. This kernel launch results in 2 full waves and a partial wave of 1024 thread         
          blocks. Under the assumption of a uniform execution duration of all thread blocks, this partial wave may      
          account for up to 33.3% of the total runtime of this kernel. Try launching a grid with no partial wave. The   
          overall impact of this tail effect also lessens with the number of full waves executed for a grid. See the    
          Hardware Model (https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-hw-model)            
          description for more details on launch configurations.                                                        

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           32
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        83.37
    Achieved Active Warps Per SM           warp        40.02
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 16.63%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (83.4%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle    118121.33
    Total DRAM Elapsed Cycles        cycle      2336768
    Average L1 Active Cycles         cycle     37707.95
    Total L1 Elapsed Cycles          cycle      5353010
    Average L2 Active Cycles         cycle     33008.69
    Total L2 Elapsed Cycles          cycle      1366164
    Average SM Active Cycles         cycle     37707.95
    Total SM Elapsed Cycles          cycle      5353010
    Average SMSP Active Cycles       cycle     37228.19
    Total SMSP Elapsed Cycles        cycle     21412040
    -------------------------- ----------- ------------

  void at::vectorized_elementwise_kernel<4, at::AbsFunctor<float>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.20
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        16167
    Memory Throughput                 %        62.25
    DRAM Throughput                   %        62.25
    Duration                         us         7.26
    L1/TEX Cache Throughput           %        13.92
    L2 Cache Throughput               %        28.94
    SM Active Cycles              cycle     11594.08
    Compute (SM) Throughput           %         1.93
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              30
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        43.17
    Achieved Active Warps Per SM           warp        20.72
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 56.83%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (43.2%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     46106.67
    Total DRAM Elapsed Cycles        cycle       888832
    Average L1 Active Cycles         cycle     11594.08
    Total L1 Elapsed Cycles          cycle      2122338
    Average L2 Active Cycles         cycle     11111.33
    Total L2 Elapsed Cycles          cycle       519624
    Average SM Active Cycles         cycle     11594.08
    Total SM Elapsed Cycles          cycle      2122338
    Average SMSP Active Cycles       cycle     11336.72
    Total SMSP Elapsed Cycles        cycle      8489352
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.073%                                                                                          
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 7.25% above the average, while the minimum instance value is 12.73% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.269%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 9.17% above the average, while the minimum instance value is 15.80% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.073%                                                                                          
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 7.25% above the average, while the minimum instance value is 12.73% below the       
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::AbsFunctor<float>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.15
    SM Frequency                    Ghz         2.21
    Elapsed Cycles                cycle        15452
    Memory Throughput                 %        62.66
    DRAM Throughput                   %        62.66
    Duration                         us         6.98
    L1/TEX Cache Throughput           %        12.80
    L2 Cache Throughput               %        30.29
    SM Active Cycles              cycle     11318.19
    Compute (SM) Throughput           %         1.77
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              30
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        44.42
    Achieved Active Warps Per SM           warp        21.32
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 55.58%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (44.4%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     44381.33
    Total DRAM Elapsed Cycles        cycle       849920
    Average L1 Active Cycles         cycle     11318.19
    Total L1 Elapsed Cycles          cycle      2308450
    Average L2 Active Cycles         cycle     10765.50
    Total L2 Elapsed Cycles          cycle       496404
    Average SM Active Cycles         cycle     11318.19
    Total SM Elapsed Cycles          cycle      2308450
    Average SMSP Active Cycles       cycle     11093.46
    Total SMSP Elapsed Cycles        cycle      9233800
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.652%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 9.19% above the average, while the minimum instance value is 13.56% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.094%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 6.53% above the average, while the minimum instance value is 1.98% below the        
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::AUnaryFunctor<float, float, bool, at::<unnamed>::CompareEqFunctor<float>>, std::array<char *, 2>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.17
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        15513
    Memory Throughput                 %        64.75
    DRAM Throughput                   %        64.75
    Duration                         us         6.98
    L1/TEX Cache Throughput           %         9.06
    L2 Cache Throughput               %        26.34
    SM Active Cycles              cycle     11307.81
    Compute (SM) Throughput           %         3.46
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              30
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        40.26
    Achieved Active Warps Per SM           warp        19.33
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 59.74%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (40.3%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle        45916
    Total DRAM Elapsed Cycles        cycle       850944
    Average L1 Active Cycles         cycle     11307.81
    Total L1 Elapsed Cycles          cycle      2014482
    Average L2 Active Cycles         cycle      9942.19
    Total L2 Elapsed Cycles          cycle       498384
    Average SM Active Cycles         cycle     11307.81
    Total SM Elapsed Cycles          cycle      2014482
    Average SMSP Active Cycles       cycle     11108.71
    Total SMSP Elapsed Cycles        cycle      8057928
    -------------------------- ----------- ------------

  void at::vectorized_elementwise_kernel<4, at::BinaryFunctor<float, float, bool, at::<unnamed>::CompareEqFunctor<float>>, std::array<char *, 3>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.20
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        14519
    Memory Throughput                 %        66.16
    DRAM Throughput                   %        66.16
    Duration                         us         6.53
    L1/TEX Cache Throughput           %         9.33
    L2 Cache Throughput               %        28.26
    SM Active Cycles              cycle     10977.59
    Compute (SM) Throughput           %         3.77
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the    
          DRAM bottleneck. Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the       
          bytes transferred. Also consider whether it is possible to do more work per memory access (kernel fusion) or  
          whether there are values you can (re)compute.                                                                 

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              38
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           12
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        40.74
    Achieved Active Warps Per SM           warp        19.56
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 59.26%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (40.7%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     44033.33
    Total DRAM Elapsed Cycles        cycle       798720
    Average L1 Active Cycles         cycle     10977.59
    Total L1 Elapsed Cycles          cycle      1847520
    Average L2 Active Cycles         cycle      9432.78
    Total L2 Elapsed Cycles          cycle       466308
    Average SM Active Cycles         cycle     10977.59
    Total SM Elapsed Cycles          cycle      1847520
    Average SMSP Active Cycles       cycle     10773.67
    Total SMSP Elapsed Cycles        cycle      7390080
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 5.51%                                                                                           
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 7.24% above the average, while the minimum instance value is 9.32% below the average.       
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.556%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 8.78% above the average, while the minimum instance value is 12.30% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.51%                                                                                           
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 7.24% above the average, while the minimum instance value is 9.32% below the        
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::BinaryFunctor<bool, bool, bool, binary_internal::MulFunctor<bool>>, std::array<char *, 3>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.23
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        10333
    Memory Throughput                 %        48.11
    DRAM Throughput                   %        48.11
    Duration                         us         4.64
    L1/TEX Cache Throughput           %         8.08
    L2 Cache Throughput               %        19.84
    SM Active Cycles              cycle      6338.74
    Compute (SM) Throughput           %         8.31
    ----------------------- ----------- ------------

    OPT   This kernel grid is too small to fill the available resources on this device, resulting in only 0.7 full      
          waves across all SMs. Look at Launch Statistics for more details.                                             

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              32
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        41.86
    Achieved Active Warps Per SM           warp        20.09
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 58.14%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (41.9%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     22826.67
    Total DRAM Elapsed Cycles        cycle       569344
    Average L1 Active Cycles         cycle      6338.74
    Total L1 Elapsed Cycles          cycle      1331494
    Average L2 Active Cycles         cycle      5207.67
    Total L2 Elapsed Cycles          cycle       332136
    Average SM Active Cycles         cycle      6338.74
    Total SM Elapsed Cycles          cycle      1331494
    Average SMSP Active Cycles       cycle      6187.94
    Total SMSP Elapsed Cycles        cycle      5325976
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.163%                                                                                          
          One or more SMs have a much higher number of active cycles than the average number of active cycles.          
          Additionally, other SMs have a much lower number of active cycles than the average number of active cycles.   
          Maximum instance value is 10.11% above the average, while the minimum instance value is 8.14% below the       
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 7.155%                                                                                          
          One or more SMSPs have a much higher number of active cycles than the average number of active cycles.        
          Additionally, other SMSPs have a much lower number of active cycles than the average number of active         
          cycles. Maximum instance value is 12.03% above the average, while the minimum instance value is 12.14% below  
          the average.                                                                                                  
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.163%                                                                                          
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L1 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 10.11% above the average, while the minimum instance value is 8.14% below   
          the average.                                                                                                  
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.129%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 10.86% above the average, while the minimum instance value is 7.39% below the       
          average.                                                                                                      

  void at::elementwise_kernel<128, 4, void at::gpu_kernel_impl_nocast<at::<unnamed>::CompareFunctor<float>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3) (2048, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.23
    SM Frequency                    Ghz         2.23
    Elapsed Cycles                cycle        38011
    Memory Throughput                 %        78.58
    DRAM Throughput                   %        57.46
    Duration                         us        17.02
    L1/TEX Cache Throughput           %        40.38
    L2 Cache Throughput               %        78.58
    SM Active Cycles              cycle     32021.40
    Compute (SM) Throughput           %         9.93
    ----------------------- ----------- ------------

    OPT   Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to see where the   
          memory system bottleneck is. Check memory replay (coalescing) metrics to make sure you're efficiently         
          utilizing the bytes transferred. Also consider whether it is possible to do more work per memory access       
          (kernel fusion) or whether there are values you can (re)compute.                                              

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   2048
    Registers Per Thread             register/thread              16
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          262144
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                1.33
    -------------------------------- --------------- ---------------

    OPT   Est. Speedup: 50%                                                                                             
          A wave of thread blocks is defined as the maximum number of blocks that can be executed in parallel on the    
          target GPU. The number of blocks in a wave depends on the number of multiprocessors and the theoretical       
          occupancy of the kernel. This kernel launch results in 1 full waves and a partial wave of 512 thread blocks.  
          Under the assumption of a uniform execution duration of all thread blocks, this partial wave may account for  
          up to 50.0% of the total runtime of this kernel. Try launching a grid with no partial wave. The overall       
          impact of this tail effect also lessens with the number of full waves executed for a grid. See the Hardware   
          Model (https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-hw-model) description for     
          more details on launch configurations.                                                                        

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           32
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        78.75
    Achieved Active Warps Per SM           warp        37.80
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 21.25%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (78.7%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle       100024
    Total DRAM Elapsed Cycles        cycle      2088960
    Average L1 Active Cycles         cycle     32021.40
    Total L1 Elapsed Cycles          cycle      4663284
    Average L2 Active Cycles         cycle     29217.36
    Total L2 Elapsed Cycles          cycle      1221480
    Average SM Active Cycles         cycle     32021.40
    Total SM Elapsed Cycles          cycle      4663284
    Average SMSP Active Cycles       cycle     31741.98
    Total SMSP Elapsed Cycles        cycle     18653136
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.161%                                                                                          
          One or more SMs have a much lower number of active cycles than the average number of active cycles. Maximum   
          instance value is 7.01% above the average, while the minimum instance value is 11.37% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.758%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 7.76% above the average, while the minimum instance value is 18.67% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 6.161%                                                                                          
          One or more L1 Slices have a much lower number of active cycles than the average number of active cycles.     
          Maximum instance value is 7.01% above the average, while the minimum instance value is 11.37% below the       
          average.                                                                                                      

  void at::vectorized_elementwise_kernel<4, at::BinaryFunctor<bool, bool, bool, at::BitwiseAndFunctor<bool>>, std::array<char *, 3>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.10
    SM Frequency                    Ghz         2.21
    Elapsed Cycles                cycle         9884
    Memory Throughput                 %        50.04
    DRAM Throughput                   %        50.04
    Duration                         us         4.48
    L1/TEX Cache Throughput           %         7.93
    L2 Cache Throughput               %        20.90
    SM Active Cycles              cycle      6459.82
    Compute (SM) Throughput           %         8.71
    ----------------------- ----------- ------------

    OPT   This kernel grid is too small to fill the available resources on this device, resulting in only 0.7 full      
          waves across all SMs. Look at Launch Statistics for more details.                                             

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              32
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        41.06
    Achieved Active Warps Per SM           warp        19.71
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 58.94%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (41.1%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle        22632
    Total DRAM Elapsed Cycles        cycle       542720
    Average L1 Active Cycles         cycle      6459.82
    Total L1 Elapsed Cycles          cycle      1269488
    Average L2 Active Cycles         cycle         5330
    Total L2 Elapsed Cycles          cycle       317232
    Average SM Active Cycles         cycle      6459.82
    Total SM Elapsed Cycles          cycle      1269488
    Average SMSP Active Cycles       cycle      6294.72
    Total SMSP Elapsed Cycles        cycle      5077952
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.166%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 9.71% above the average, while the minimum instance value is 12.80% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.405%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Additionally, other L2 Slices have a much lower number of active cycles than the average number of active     
          cycles. Maximum instance value is 8.94% above the average, while the minimum instance value is 6.98% below    
          the average.                                                                                                  

  void at::vectorized_elementwise_kernel<4, at::BinaryFunctor<bool, bool, bool, at::BitwiseOrFunctor<bool>>, std::array<char *, 3>>(int, T2, T3) (1024, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.13
    SM Frequency                    Ghz         2.21
    Elapsed Cycles                cycle        10114
    Memory Throughput                 %        48.11
    DRAM Throughput                   %        48.11
    Duration                         us         4.58
    L1/TEX Cache Throughput           %         8.01
    L2 Cache Throughput               %        20.22
    SM Active Cycles              cycle      6393.17
    Compute (SM) Throughput           %         7.21
    ----------------------- ----------- ------------

    OPT   This kernel grid is too small to fill the available resources on this device, resulting in only 0.7 full      
          waves across all SMs. Look at Launch Statistics for more details.                                             

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   1024
    Registers Per Thread             register/thread              31
    Shared Memory Configuration Size           Kbyte           32.77
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block        byte/block               0
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread          131072
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.67
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block           16
    Block Limit Shared Mem                block           32
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        39.56
    Achieved Active Warps Per SM           warp        18.99
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 60.44%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (39.6%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     22290.67
    Total DRAM Elapsed Cycles        cycle       556032
    Average L1 Active Cycles         cycle      6393.17
    Total L1 Elapsed Cycles          cycle      1306818
    Average L2 Active Cycles         cycle      5325.97
    Total L2 Elapsed Cycles          cycle       325080
    Average SM Active Cycles         cycle      6393.17
    Total SM Elapsed Cycles          cycle      1306818
    Average SMSP Active Cycles       cycle      6214.88
    Total SMSP Elapsed Cycles        cycle      5227272
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 6.108%                                                                                          
          One or more SMSPs have a much lower number of active cycles than the average number of active cycles. Maximum 
          instance value is 10.03% above the average, while the minimum instance value is 15.56% below the average.     
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 5.684%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 9.64% above the average, while the minimum instance value is 7.28% below the        
          average.                                                                                                      

  void at::reduce_kernel<512, 1, at::ReduceOp<bool, at::func_wrapper_t<bool, at::and_kernel_cuda(at::TensorIterator &)::[lambda() (instance 1)]::operator ()() const::[lambda() (instance 12)]::operator ()() const::[lambda(bool, bool) (instance 1)]>, unsigned int, bool, 4, 4>>(T3) (1, 128, 1)x(512, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz        10.17
    SM Frequency                    Ghz         2.22
    Elapsed Cycles                cycle        13438
    Memory Throughput                 %        18.68
    DRAM Throughput                   %        18.68
    Duration                         us         6.05
    L1/TEX Cache Throughput           %        10.83
    L2 Cache Throughput               %         7.99
    SM Active Cycles              cycle      8430.38
    Compute (SM) Throughput           %        11.89
    ----------------------- ----------- ------------

    OPT   This kernel grid is too small to fill the available resources on this device, resulting in only 0.3 full      
          waves across all SMs. Look at Launch Statistics for more details.                                             

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   512
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                    128
    Registers Per Thread             register/thread              32
    Shared Memory Configuration Size           Kbyte           16.38
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block             512
    Static Shared Memory Per Block        byte/block              16
    # SMs                                         SM             128
    Stack Size                                                  1024
    Threads                                   thread           65536
    # TPCs                                                        64
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                0.33
    -------------------------------- --------------- ---------------

    OPT   If you execute __syncthreads() to synchronize the threads of a block, it is recommended to have at least two  
          blocks per multiprocessor (compared to the currently executed 1.0 blocks) This way, blocks that aren't        
          waiting for __syncthreads() can keep the hardware busy.                                                       

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            4
    Block Limit Shared Mem                block            9
    Block Limit Warps                     block            3
    Theoretical Active Warps per SM        warp           48
    Theoretical Occupancy                     %          100
    Achieved Occupancy                        %        33.95
    Achieved Active Warps Per SM           warp        16.30
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 66.05%                                                                                    
          The difference between calculated theoretical (100.0%) and measured achieved occupancy (34.0%) can be the     
          result of warp scheduling overheads or workload imbalances during the kernel execution. Load imbalances can   
          occur between warps within a block as well as across blocks of the same kernel. See the CUDA Best Practices   
          Guide (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) for more details on     
          optimizing occupancy.                                                                                         

    Section: GPU and Memory Workload Distribution
    -------------------------- ----------- ------------
    Metric Name                Metric Unit Metric Value
    -------------------------- ----------- ------------
    Average DRAM Active Cycles       cycle     11493.33
    Total DRAM Elapsed Cycles        cycle       738304
    Average L1 Active Cycles         cycle      8430.38
    Total L1 Elapsed Cycles          cycle      1760396
    Average L2 Active Cycles         cycle      4391.03
    Total L2 Elapsed Cycles          cycle       431856
    Average SM Active Cycles         cycle      8430.38
    Total SM Elapsed Cycles          cycle      1760396
    Average SMSP Active Cycles       cycle      8405.32
    Total SMSP Elapsed Cycles        cycle      7041584
    -------------------------- ----------- ------------

    OPT   Est. Speedup: 14.73%                                                                                          
          One or more SMs have a much higher number of active cycles than the average number of active cycles. Maximum  
          instance value is 24.02% above the average, while the minimum instance value is 6.02% below the average.      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 14.74%                                                                                          
          One or more SMSPs have a much higher number of active cycles than the average number of active cycles.        
          Maximum instance value is 24.13% above the average, while the minimum instance value is 6.05% below the       
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 14.73%                                                                                          
          One or more L1 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 24.02% above the average, while the minimum instance value is 6.02% below the       
          average.                                                                                                      
    ----- --------------------------------------------------------------------------------------------------------------
    OPT   Est. Speedup: 8.602%                                                                                          
          One or more L2 Slices have a much higher number of active cycles than the average number of active cycles.    
          Maximum instance value is 23.50% above the average, while the minimum instance value is 18.61% below the      
          average.                                                                                                      


```