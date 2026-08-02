# Kernel 2 教程：Hopper 上的 TMA + wgmma

> 全套笔记入口：[kernel2_README.md](kernel2_README.md)

对应源码：[`examples/matmul/matmul_2.cuh`](../examples/matmul/matmul_2.cuh)  
深挖（tensor map / smem desc）：[`kernel2_descriptors.md`](kernel2_descriptors.md)  
逐段走读：[`kernel2_compute_notes.md`](kernel2_compute_notes.md)  
Blog：[Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)

本教程先交代 **TMA 是什么、官方有哪些 API**，再进入 Kernel 2：看数据怎么流，拆两条管道（TMA / wgmma），最后回 Host 启动路径。  
阅读目标：跟完一次 K 维迭代后，能说清每个函数「服务哪块硬件、搬不搬数据」。

**阅读地图**

| 目标 | 路径 |
| --- | --- |
| 只想跟一遍 kernel | 本文 §2–§4 → [compute_notes](kernel2_compute_notes.md) §1–§5 |
| 卡在 tensor map 参数 | 本文 §5 检查清单 → [kernel2_descriptors.md](kernel2_descriptors.md)「逐步读 create_tensor_map」 |
| 卡在 barrier / wgmma 异步 | [compute_notes](kernel2_compute_notes.md) §2、§4 |
| 卡在 `make_smem_desc` | [kernel2_descriptors.md](kernel2_descriptors.md) 完整版；本文 §6 / 附录 C 仅速查 |

**本地文档根路径**（下文相对此根）：  
`/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/`

---

## 1. TMA 背景：Hopper 上的异步拷贝引擎

### 1.1 是什么、解决什么

**TMA**（Tensor Memory Accelerator）是 Hopper（H100）架构新增的硬件拷贝引擎，专门做 **global memory ↔ shared memory** 之间的大块 / 多维异步传输。NVIDIA 称 Hopper 为 “first truly asynchronous GPU”：数据搬移可以和计算端到端重叠，而不必让大量 CUDA 线程自己算地址、经寄存器中转。

参考：

- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- [PyTorch: Deep Dive on the Hopper TMA Unit](https://pytorch.org/blog/hopper-tma-unit/)

核心能力（综合上述博文与 CUDA Programming Guide）：

| 能力 | 说明 |
| --- | --- |
| 异步双向拷贝 | GMEM→SMEM 与 SMEM→GMEM；可与计算重叠 |
| 1D–5D tensor | 用 **tensor map（copy descriptor）** 描述布局，按**坐标**取 tile，硬件算 stride / 边界 |
| 单线程发起 | 一个线程即可 kick off；其余线程继续干活或在 barrier 上等待 |
| 直达 SMEM | 不必像旧路径那样大量占用寄存器做中转 |
| Swizzle | 写入 SMEM 时可按模式摆放，减轻 bank conflict，对接 wgmma |
| Cluster multicast | 同一 Thread Block Cluster 内可把数据送到多个 SM 的 SMEM（本 Kernel 2 未用） |
| Store 侧附加操作 | SMEM→GMEM 时可带 reduce（add/min/max）或 bitwise（本 Kernel 2 未用） |

相对上一代（A100）的差异：

| | A100（典型 `cp.async` / LDGSTS） | Hopper TMA |
| --- | --- | --- |
| 谁算地址 | 大量线程循环生成地址 | 硬件按 descriptor + 坐标生成 |
| 谁参与搬运 | 许多线程参与 bulk 拷贝 | **单线程**发起即可 |
| 寄存器压力 | 搬运路径常占大量寄存器 | 生产者线程可很轻量 |
| 多维布局 | 软件手算 stride / 边界 | tensor map 一次描述，反复按坐标取出 tile |
| Bank conflict | 常靠手写 padding / 精心下标 | TMA **128B swizzle** 把布局交给硬件（少手写 pad） |

因此 TMA 特别适合 matmul 这类「按 K 维反复搬 A/B tile、同时 Tensor Core 计算」的流水线，也方便后续做 producer / consumer（warp specialization）——那是更后面的 kernel 优化，Kernel 2 先把「TMA load + wgmma」跑通。

Swizzle 图案的更深图解（外部）：[Aleksa Gordić — Matmul / CPT4 swizzle](https://www.aleksagordic.com/blog/matmul#cpt4)。

### 1.1b Tensor Core 编程怎么演进到 WGMMA

Kernel 2 用的 `wgmma` 不是一开始就有的。简史：

| 阶段 | 接口 | 协作规模 | 喂数方式 |
| --- | --- | --- | --- |
| Volta+ | `nvcuda::wmma` | **warp（32）** | API 抽象碎片 |
| Turing / Ampere | PTX `mma.sync` | **warp（32）** | 常配合 `ldmatrix` 从 SMEM 拉 fragment |
| **Hopper** | PTX `wgmma.mma_async` | **warp-group（128）** | A/B 以更大 tile 已在 SMEM（常靠 **TMA + swizzle**） |

Hopper 把 MMA 从「一个 warp 的小块」放大到「四个 warp 一起的大块」；同时用 TMA 解决「怎么把正确 swizzle 的大 tile 快速塞进 SMEM」。本仓库 Kernel 2 = 这条 Hopper 路径的最小完整拼装。

**一条指令有多「重」：**  
`wgmma.mma_async.m64n64k16` 对 shape `M=64,N=64,K=16` 做 `D = A*B+D`，乘加次数约：

```text
64 × 64 × 16 = 65,536 次 MAC
```

CUDA core 上常见 FMA 一次只做 **1** 次乘加；同一工作量要发约 6.5 万条标量 FMA。这就是上 Tensor Core 后吞吐跳变的数量级直觉（具体 TFLOP/s 还受带宽、占用率等限制）。

### 1.2 官方编程接口分层

按 **Host 建描述符 → Device 发起拷贝 → 同步完成** 理解即可。第三方（Triton / CUTLASS）也是包在这些接口之上，本仓库直接写 CUDA C++ / Driver API。

#### `CUtensorMap`（tensor map）是什么

§1.1 里说的 **tensor map（copy descriptor）**，在 CUDA Driver / Runtime 里对应类型是 **`CUtensorMap`**：

| 点 | 说明 |
| --- | --- |
| 是什么 | **128 字节**的描述符，告诉 TMA：全局矩阵多大、stride 怎么走、每次搬多大 tile、进 SMEM 要不要 swizzle |
| 为何需要 | 多维 TMA（`cp.async.bulk.tensor`）**必须**带它；设备端只再传 **起始坐标**，不必手算每个地址 |
| opaque | 不公开内部位域；用官方 API **创建/改字段**，整块传给 device，不要自己解析 |
| 谁创建 | **Host** 上调用（如 `cuTensorMapEncodeTiled`）；本仓库再 `cudaMemcpy` 到 device 供 kernel 使用 |

**和「指针」差在哪？**（很多读者习惯 `ptr[i]` / `A[m*K+k]`）

| | 普通指针 `bf16* p` | `CUtensorMap` |
| --- | --- | --- |
| 本身是什么 | 一块内存的**起始地址** | 一份**布局说明书**（里面也含基址，但不只是地址） |
| 你怎么取数 | 自己算偏移：`p[j*ld + i]` | 交给 TMA：`map + 坐标 (c0,c1)` → 硬件按说明书搬一整块 tile |
| 多维 / swizzle | 软件循环、手算 stride、手摆 SMEM | 写进 map 一次，反复按坐标取 |
| 能 `*p` 读元素吗 | 能 | **不能**当指针解引用；只能整块交给 TMA / 官方 API |

map **不是**「更花哨的指针」：指针回答「数据在哪」；map 回答「整块张量怎么摆、每次搬哪一块矩形」。一维连续 bulk（`cp.async.bulk`）往往只要指针+长度；**多维 tile** 才必须上 map。

**`CUtensorMap` = 给 TMA 用的「地图」句柄，不是用来 `[]` 取单个元素的指针。**  
字段怎么填、最快维、生命周期 → [`kernel2_descriptors.md`](kernel2_descriptors.md)；下文先看有哪些 API。

#### Host：创建 tensor map（Driver API）

| API | 作用 |
| --- | --- |
| `cuTensorMapEncodeTiled` | 创建 **tiled** 布局的 `CUtensorMap`（matmul 常用） |
| `cuTensorMapEncodeIm2col` | 创建 im2col 类布局（卷积） |
| `cuTensorMapReplaceAddress` | 只替换已有 map 的全局基址 |

本仓库 Kernel 2：`create_tensor_map` → **`cuTensorMapEncodeTiled`**。

#### Device：发起拷贝（CUDA C++ / libcu++）

| API | 场景 | 是否需要 tensor map |
| --- | --- | --- |
| `cuda::memcpy_async` / `cuda::device::memcpy_async_tx` / `cuda::ptx::cp_async_bulk` | 一维连续 bulk | 通常 **不需要** |
| `cuda::ptx::cp_async_bulk_tensor` 或 `cuda::device::experimental::cp_async_bulk_tensor_*` | 多维 tensor tile | **需要** |

本仓库 Kernel 2（[`matmul_2.cuh`](../examples/matmul/matmul_2.cuh)）走的是 **`cuda::device::experimental`**（别名 `cde`），不是直接写 `cuda::ptx::*`：

```cpp
namespace cde = cuda::device::experimental;
cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tensorMapA, k, m, barA);
cde::fence_proxy_async_shared_cta();
```

##### `matmul_2.cuh` 用到的 `cde` API（各干什么）

文件里只有这两处 `cde::` 调用（外加第 5 行的命名空间别名）：

| 调用 | 功能 | 在本 kernel 里何时用 |
| --- | --- | --- |
| `cde::cp_async_bulk_tensor_2d_global_to_shared(dest, tensorMap, c0, c1, bar)` | 发起 **2D TMA**：按 tensor map + 坐标 `(c0,c1)` 从 **global → shared** 搬一块 tile；完成信号挂在 `cuda::barrier` 上 | K 循环内，仅 `threadIdx.x == 0` 对 A/B 各发一次 |
| `cde::fence_proxy_async_shared_cta()` | 对 **shared** 做 async-proxy fence，使本 CTA 对 SMEM 的写入对 TMA 等 async 代理可见 | barrier `init` 之后、全员 `__syncthreads` 之前（thread 0 执行一次） |

说明：`cuda::barrier` / `barrier_arrive_tx` / `arrive` / `wait` 属于 **`cuda::` / `cuda::device::`**，**不是** `experimental`；它们负责同步，真正「搬数据」的是上面的 TMA 封装。

##### 证据：`cde::..._2d_global_to_shared` ≡ 转调 `cuda::ptx::cp_async_bulk_tensor`

（CUDA 13.1 / CCCL，容器路径示例：`/usr/local/cuda-13.1/targets/x86_64-linux/include/cccl/`）

1. **命名空间**：`namespaces.h` 把  
   `_LIBCUDACXX_BEGIN_NAMESPACE_CUDA_DEVICE_EXPERIMENTAL` → `namespace cuda::device::experimental`，  
   `_CUDA_VPTX` → `::cuda::ptx::...`。

2. **薄封装**（`cuda/barrier` 头文件）：

```cpp
// Experimental exposure of TMA PTX:
// - cp_async_bulk_tensor_{1,2,3,4,5}d_global_to_shared
// - fence_proxy_async_shared_cta
inline _CCCL_DEVICE void cp_async_bulk_tensor_2d_global_to_shared(
  void* __dest, const CUtensorMap* __tensor_map, int __c0, int __c1,
  ::cuda::barrier<::cuda::thread_scope_block>& __bar)
{
  const int32_t __coords[]{__c0, __c1};
  _CUDA_VPTX::cp_async_bulk_tensor(           // ≡ cuda::ptx::cp_async_bulk_tensor
    _CUDA_VPTX::space_cluster,
    _CUDA_VPTX::space_global,
    __dest, __tensor_map, __coords,
    barrier_native_handle(__bar));
}

inline _CCCL_DEVICE void fence_proxy_async_shared_cta()
{
  _CUDA_VPTX::fence_proxy_async(_CUDA_VPTX::space_shared);  // ≡ cuda::ptx::fence_proxy_async
}
```

3. **落到 PTX**（`cuda/__ptx/instructions/generated/cp_async_bulk_tensor.h`，2D / cluster←global）：

```text
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
    [dst], [tensorMap, {c0, c1}], [mbar];
```

因此：Programming Guide 主推的 `cuda::ptx::cp_async_bulk_tensor`，与本仓库用的 `cde::cp_async_bulk_tensor_2d_global_to_shared`，是 **同一条调用链上的两层**——后者把「2d + global→shared + barrier」参数固化进函数名，内部仍调用前者。

#### Device：同步（barrier / mbarrier）

| API | 作用 |
| --- | --- |
| `cuda::barrier` + `init` | block 内异步屏障 |
| `cuda::device::barrier_arrive_tx` | 声明本次 TMA 预期字节数并 arrive |
| `barrier::arrive` / `wait` | 其它线程 arrive；全体等待传输完成 |

本仓库 Kernel 2 即「thread 0 发 TMA + `arrive_tx`，其余 `arrive`，再 `wait`」。

#### PTX（底层指令）

| 指令 | 作用 |
| --- | --- |
| `cp.async.bulk` | 一维 bulk |
| `cp.async.bulk.tensor.{1d,2d,3d,4d,5d}` | 多维；操作数含 `[tensorMap, coords]` 与 mbarrier |
| `prefetch.tensormap` | 预取 tensor map |
| `tensormap.replace` | 设备侧改 map 字段 |
| `fence.proxy.tensormap` | tensormap 相关内存序 |

多维 load 的典型形态。Programming Guide 概念示例常用 `shared::cta`；**本仓库 `cde::` 封装实际发出 `shared::cluster`**（见上文 §1.2 证据）：

```text
cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
    [smem], [tensorMap, {coord0, coord1}], [mbar];
```

#### 文档落点（本地副本）

相对上文「本地文档根路径」：

| 主题 | 路径 |
| --- | --- |
| TMA 用法与示例 | `cuda-guide/04-special-topics/async-copies.md` |
| `cuTensorMapEncode*` | `cuda-driver-docs/modules/group__cuda__tensor__memory.md` |
| `cp.async.bulk.tensor` | `ptx-docs/9-instruction-set/` 下 data-movement 相关章节 |

### 1.3 接到 Kernel 2

Kernel 2 就是上述接口的一份最小完整拼装：

1. Host：`cuTensorMapEncodeTiled` 为 A/B 建 tiled tensor map  
2. Device：`cp_async_bulk_tensor_2d_global_to_shared` + `cuda::barrier` 把 tile 搬进 SMEM  
3. Device：`wgmma` 做乘加（另需 smem matrix descriptor，见后文）  

下面从「Kernel 2 在算什么」开始，按源码走读。

---

## 2. 开篇：Kernel 2 在算什么

对应 blog *Outperforming cuBLAS on H100* 的 **Kernel 2: Using Tensor Core instructions**（约 317 TFLOPs）。

设定（与本仓库一致）：

| 项 | 值 |
| --- | --- |
| 问题 | `C = A × B`，bf16，大矩阵（如 4096³） |
| 布局 | A row-major；B、C column-major |
| Tile | `BM = BN = BK = 64`（隐含：`M/N/K` 能被 64 整除） |
| 线程 | 128（一个 warp-group；与 wgmma `.aligned` 前提一致） |
| 乘加指令 | `wgmma.mma_async.m64n64k16` |
| 硬件 / 环境 | **SM90+（Hopper）**；需 TMA + wgmma + Driver `cuTensorMapEncodeTiled` |

入口：

```cpp
runKernel2(...)           // Host：建 TMA map，launch
  → matmulKernel2<...>    // Device：按 K 切块加载 + wgmma + 写回
```

算法骨架和 Simon 那一类 matmul 一样：每个 block 算一块 `BM×BN` 的 C，沿 K 以 `BK` 为步长累加。  
**变的不是数学，而是 Hopper 要求你用 TMA 加载、用 wgmma 计算。**

---

## 3. 为什么代码看起来零散：两条硬件管道

读 `matmul_2.cuh` 时容易被这些名字打断：

- `create_tensor_map` / `CUtensorMap` / `cuTensorMapEncodeTiled`
- `make_smem_desc` / `matrix_descriptor_encode`
- `barrier` / `cp_async_bulk_tensor_2d_...`
- `wgmma64` / `warpgroup_*`

它们不是算法步骤，而是 **Hopper 专用硬件的编程接口**：

```text
Host 一次：
  cuTensorMapEncodeTiled  →  tensor map  →  拷到 device

Device 每个 K 块：
  TMA（吃 tensor map）     GMEM ──tile──► SMEM
  make_smem_desc           只生成「读法」，不搬数据
  wgmma（吃 smem desc）    SMEM ──乘加──► 寄存器 d
  最后写回                 寄存器 d ────► GMEM C
```

| 描述符 | 硬件 | 谁创建 | 搬数据吗 | 一句话 |
| --- | --- | --- | --- | --- |
| `CUtensorMap` | **TMA** | Host `create_tensor_map` | 否（只描述布局） | 整幅矩阵 + 每次抠多大 + 128B swizzle |
| 64-bit smem desc | **wgmma** | Device `make_smem_desc` | **否** | SMEM 地址 + LBO/SBO + swizzle |

常见误解：

> `make_smem_desc` 是把共享内存搬到寄存器给 wgmma 用？

**不对。** 它只打包描述符；真正读 SMEM、写寄存器累加器的是 `wgmma.mma_async` 硬件指令。

因此：`create_tensor_map`、`make_smem_desc`、`matrix_descriptor_encode` **都是为了满足 Hopper 硬件接口**，不是 matmul 数学上的必要概念。

---

## 4. 先走读一遍 kernel（建立全局图）

对应 `matmulKernel2`（约 90–166 行）。忽略描述符细节，只看控制流：

```cpp
// 每个 block 负责一块 BM×BN 的 C
__shared__ bf16 sA[BM*BK], sB[BK*BN];
float d[WGMMA_N/16][8];   // 累加器在寄存器，warp-group 分摊
memset(d, 0, sizeof(d));

// 初始化 barrier（TMA 完成通知用）
init(&barA / &barB);

for (block_k_iter = 0 .. K/BK - 1) {
    // ---- Load：TMA ----
    // thread 0 发起两次 2D TMA（A 和 B），带坐标
    // 全体 arrive + wait，直到 sA/sB 就绪
    __syncthreads();

    // ---- Compute：wgmma ----
    // warpgroup_arrive() = wgmma.fence（不是 barrier arrive）
    warpgroup_arrive();
    wgmma64<1,1,1,0,0>(d, &sA[0],           &sB[0]);          // k = 0..15
    wgmma64<1,1,1,0,0>(d, &sA[WGMMA_K],     &sB[WGMMA_K]);    // k = 16..31
    wgmma64<1,1,1,0,0>(d, &sA[2*WGMMA_K],   &sB[2*WGMMA_K]);
    wgmma64<1,1,1,0,0>(d, &sA[3*WGMMA_K],   &sB[3*WGMMA_K]);  // BK=64 = 4×16
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    // 注意：此处没有再 __syncthreads()；下一轮 TMA 靠 barrier + wait_group 同步
}

// ---- Store：寄存器 → GMEM C（按 wgmma 布局手工写回；C 不走 TMA）----
```

要点：

1. **加载**靠 TMA + barrier（单线程发令，全 block 等待）。
2. **计算**靠 4 次 `m64n64k16` 拼满 `BK=64`（模板 `<1,1,1,0,0>` = 累加 / 不取负 / 不转置）。
3. **写回**本 kernel 仍用手写映射（后续 kernel 才会异步 store）；**`C` 不在 tensor map 里**。

下面两节分别拆「管道 A（TMA）」和「管道 B（wgmma）」。

---

## 5. 管道 A：TMA 与 `CUtensorMap`

> **详解锚点：** 参数逐步推导、最快维、生命周期见 [`kernel2_descriptors.md`](kernel2_descriptors.md)。本节保留检查清单与本仓库数字，避免与深挖笔记双份维护。

### 5.1 角色

**TMA**（Tensor Memory Accelerator）是 Hopper 上负责多维数组 GMEM↔SMEM 异步拷贝的硬件单元。  
多维拷贝必须提供 **tensor map**：一张 128 字节的 **opaque** 描述符。

- 官方：CUDA C++ Programming Guide → *Using TMA to transfer multi-dimensional arrays*  
  本地（相对根路径）：`cuda-guide/04-special-topics/async-copies.md`
- Driver API：`cuTensorMapEncodeTiled` → `cuda-driver-docs/modules/group__cuda__tensor__memory.md`
- PTX：`cp.async.bulk.tensor`，操作数是 `[tensorMap, tensorCoords]`

**opaque** 的意思：你能拿到这 128 字节，但不应解析内部字段；只通过官方 API 创建，再整块传给设备。  
（详见附录 A；更细见 [kernel2_descriptors.md](kernel2_descriptors.md)。）

### 5.2 Host：`create_tensor_map` 填什么

目标：告诉 TMA 三件事——

1. 全局矩阵多大、怎么 stride（`globalDim` + `globalStrides`）
2. 每次抠多大 tile（`boxDim`）
3. 进 SMEM 要不要 swizzle（本代码：`CU_TENSOR_MAP_SWIZZLE_128B`）

```cpp
cuTensorMapEncodeTiled(
    tma_map, BFLOAT16, /*rank=*/2, gmem_ptr,
    globalDim, globalStrides, boxDim, elementStrides,
    INTERLEAVE_NONE, SWIZZLE_128B, L2_NONE, OOB_NONE);
```

**维度顺序（官方）：** *the fastest moving dimension comes first.*  
「最快维」= 下标 +1 时地址只跳 1 个元素的那一维（见附录 B）。

对本仓库：

| 矩阵 | 内存布局 | `globalDim` | `boxDim` |
| --- | --- | --- | --- |
| A | row-major `M×K`，K 最快 | `{K, M}` | `{BK, BM}` |
| B | column-major，K 最快 | `{K, N}` | `{BK, BN}` |

`runKernel2` 里的调用：

```cpp
allocate_and_create_tensor_map<BM, BK>(A, M/BM, K/BK);  // A
allocate_and_create_tensor_map<BN, BK>(B, N/BN, K/BK);  // B
```

对照 `create_tensor_map` 里的还原：

```text
globalDim[0] = BlockMinorSize * blocks_width   // 最快维
globalDim[1] = BlockMajorSize * blocks_height
```

`gmem_prob_stride + 1`：API 要的 `globalStrides` 长度为 **rank−1**（不含维 0）；数组 `[0]` 是占位，真正 stride 在 `[1]` = `K * sizeof(bf16)`。

数字例子（`M=K=4096`，`BM=BK=64`，A）：

```text
globalDim     = {4096, 4096}
globalStrides = {8192}          // 字节
boxDim        = {64, 64}
swizzle       = 128B
```

### 5.3 为什么有两个 `CUtensorMap` 变量

`allocate_and_create_tensor_map`：

```cpp
CUtensorMap *tma_map_d;      // device
cudaMalloc(&tma_map_d, ...);
CUtensorMap tma_map_host;    // host 栈
create_tensor_map(&tma_map_host, ...);           // CPU 上 encode
cudaMemcpy(tma_map_d, &tma_map_host, ...);       // H2D
return tma_map_d;
```

| 变量 | 作用 |
| --- | --- |
| `tma_map_host` | 给 Driver API 填写的临时副本 |
| `tma_map_d` | Kernel / TMA 实际读取的 device 副本 |

编码在 Host，消费在 Device，所以不能只用一个。  
（官方更推荐 `__grid_constant__` 传参；本仓库用全局指针并缓存到 `d_tma_map_A/B`。）

### 5.4 Device：坐标只决定「从哪抠」

```cpp
cp_async_bulk_tensor_2d_global_to_shared(
    &sA[0], tensorMapA,
    block_k_iter * BK,    // dim0 = k
    num_block_m * BM,     // dim1 = m
    barA);
```

map 已写死 box 与布局；**坐标 = tile 左上角**。  
同步：thread 0 发 TMA + `barrier_arrive_tx`；其它线程 `arrive`；全体 `wait`。

检查清单：

1. 谁是最快维 → `globalDim[0]`
2. `globalStrides[0] = globalDim[0] * sizeof(T)`（无 padding）
3. `boxDim` 对齐 / ≤256；给 wgmma 用时 `boxDim[0]*sizeof(T) ≤ 128`（128B swizzle）
4. Host encode → 上 device → kernel 只改坐标

---

## 6. 管道 B：wgmma 与 `make_smem_desc`

> **完整版（位域 / LBO/SBO / 位运算）在 [`kernel2_descriptors.md`](kernel2_descriptors.md)。** 本节只保留「和 kernel 怎么接」；附录 C 为 5 行速查。

### 6.1 角色

`wgmma.mma_async` 从 **SMEM** 读 A/B，累加到 **寄存器**里的 D。  
它不接受裸 `bf16*`，而要 64-bit **matrix descriptor**。

- 官方：PTX *Matrix Descriptor Format*  
  本地：`ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md`

| | Tensor map | Smem desc |
| --- | --- | --- |
| 硬件 | TMA | wgmma |
| 创建处 | Host | Device |
| 大小 | 128 B opaque | 64-bit 寄存器值 |
| 是否搬数据 | 否 | **否** |

### 6.2 `make_smem_desc` 在拼什么

```cpp
uint64_t desc = 0x0000000000000000;
desc |= encode(addr);                 // bits 13–0：SMEM 起始地址
desc |= encode(16) << 16;             // bits 29–16：LBO
desc |= encode(1024) << 32;           // bits 45–32：SBO（1024 字节）
desc |= 1llu << 62;                   // bits 63–62：128B swizzle
```

编码公式（官方）：

```text
matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
```

即写入字段的是「字节量右移 4 位」，不是原始字节数。  
`matrix_descriptor_encode` 就是这一公式的 C++ 写法。

**LBO / SBO**（PTX 官方名）：

| 缩写 | 全称 | 直观含义 |
| --- | --- | --- |
| LBO | Leading dimension Byte Offset | 沿主方向走一步加多少字节 |
| SBO | Stride dimension Byte Offset | 沿另一方向走一步加多少字节 |

它们描述的是 **SMEM 里 wgmma 原子布局的跨度**，不要和 TMA 的「最快维」混为一谈（最快维管 GMEM 逻辑布局）。  
本 kernel 两边都选 **128B swizzle**，LBO/SBO 与之配套。

位运算 `&` `>>` `<<` `|` `|=` 见附录 C。

### 6.3 在 `wgmma64` 里如何消费

```cpp
uint64_t desc_a = make_smem_desc(&sA[0]);
uint64_t desc_b = make_smem_desc(&sB[0]);
// wgmma.mma_async.m64n64k16.f32.bf16.bf16  d, desc_a, desc_b, ...
```

数据路径再次强调：

```text
TMA 已把 tile 放进 sA/sB
    → make_smem_desc 只说明「怎么读」
    → wgmma 硬件读 SMEM、写寄存器 d
```

---

## 7. Host 启动路径

```cpp
void runKernel2(int M, int N, int K, bf16 *A, bf16 *B, bf16 *C) {
    // 首次：创建并缓存 A/B 的 tensor map
    if (!d_tma_map_A) {
        d_tma_map_A = allocate_and_create_tensor_map<BM, BK>(A, M/BM, K/BK);
        d_tma_map_B = allocate_and_create_tensor_map<BN, BK>(B, N/BN, K/BK);
        _prev_m/n/k = M/N/K;
    }
    assert(尺寸未变);  // map 绑死了基址与 shape

    matmulKernel2<BM,BN,BK,64,64,16,128>
        <<<(M/BM)*(N/BN), 128>>>(M, N, K, C, d_tma_map_A, d_tma_map_B);
}
```

#### `runKernel2` 的限制（教学代码，务必知道）

| 点 | 说明 |
| --- | --- |
| 只在首次建 map | `if (!d_tma_map_A)`；之后复用缓存指针 |
| **基址不会因换 buffer 更新** | assert 只查 `M/N/K`；若尺寸不变但 **`A`/`B` 指针变了**，map 仍指向旧 GMEM → 静默错结果 |
| map 从不 `cudaFree` | 进程级泄漏；教学可接受，生产需释放或改用 `__grid_constant__` |
| 整除假设 | `M/N/K` 须能被 64（`BM/BN/BK`）整除；无泛化 launch 检查 |
| 环境 | Hopper SM90+、bf16、128 线程 = 1 warp-group |
| **`C` 不在 tensor map** | store 是手写 scalar 写回（见 compute_notes §5） |

到这里，整条链路闭合：

1. Host 填好 TMA「地图」  
2. Device 按坐标 TMA 进 SMEM  
3. Device 填 smem desc，wgmma 累加  
4. 写回 C  

---

## 8. 收束

Kernel 2 相对 Kernel 1 的跃迁，来自三件套一起上：

1. **wgmma**（Tensor Core 乘加）  
2. **TMA**（带 128B swizzle 的多维加载）  
3. **barrier**（等 TMA 完成）  

记住两句就够：

- **Tensor map** = 给 TMA 的 GMEM↔SMEM「地图」  
- **`make_smem_desc`** = 给 wgmma 的 SMEM「读法」（不搬数据）  

更碎的追问记录见 [`kernel2_descriptors.md`](kernel2_descriptors.md)。

---

## 附录 A：opaque 是什么

文档说 tensor map 是 *opaque object*，不是「加密」，而是约定：

**能拿到 128 字节，但不公开内部布局；只用官方 API 创建/修改，整块传递。**

| | 透明结构体 | Opaque |
| --- | --- | --- |
| 例子 | `struct { int w, h; }` | `CUtensorMap`、`cudaStream_t` |
| 用法 | 直接读字段 | 只认官方入口 |

---

## 附录 B：最快维与 row/column-major

**术语来源（官方）：** CUDA Programming Guide  
> the fastest moving dimension comes first  
本地：`cuda-guide/04-special-topics/async-copies.md`

定义：下标 +1 时，地址增加最少（通常 1 个元素）的维。

| 布局 | 最快维 | 地址公式 |
| --- | --- | --- |
| row-major | 列（最后一维） | `row * ncols + col` |
| column-major | 行（第一维） | `col * nrows + row` |

本仓库 A、B 的最快维碰巧都是 **K**，故 map 的 dim0 都是 K。

---

## 附录 C：位运算小抄（读 `make_smem_desc`）

> 完整推导见 [`kernel2_descriptors.md`](kernel2_descriptors.md)。此处只留拼装顺序：

```text
desc = 0
desc |= encode(addr)          // 低位：地址
desc |= encode(16) << 16      // LBO
desc |= encode(1024) << 32    // SBO
desc |= 1llu << 62            // 128B swizzle
```

`encode(x) = (x & 0x3FFFF) >> 4`；`1llu` 避免 `1 << 62` 在 32 位 `int` 上溢出。

---

## 附录 D：官方文档路径速查

相对文首「本地文档根路径」：

| 主题 | 路径 |
| --- | --- |
| TMA / tensor map 创建 | `cuda-guide/04-special-topics/async-copies.md` |
| `cuTensorMapEncodeTiled` | `cuda-driver-docs/modules/group__cuda__tensor__memory.md` |
| wgmma matrix descriptor / LBO·SBO | `ptx-docs/9-instruction-set/9.7.15.5-asynchronous-warpgroup-level-matrix-multiply-accumulate-operation-usingwgmmamma_asyncinstruction.md` |
| PTX tensor-map 简述 | `ptx-docs/5-state-spaces-types-and-variables/5.5.8-tensor-map.md` |

根目录：  
`/home/cailun/codes/cuda_codes/auto_kernel/agent-gpu-skills/cuda_skill/references/`
