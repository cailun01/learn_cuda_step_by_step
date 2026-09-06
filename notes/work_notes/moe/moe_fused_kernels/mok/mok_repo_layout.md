# Mixture-of-Kittens 仓库关键文件梳理

> 依据：`mixture-of-kittens/setup.py`、`Makefile`，并对照 `pyproject.toml`、`MANIFEST.in`、`csrc/`、`mok/`。  
> 源码根目录：`/home/cailun/codes/deep_learning/mlsys/mixture-of-kittens`  
> 相关笔记：[mok_overview.md](./mok_overview.md)、[mok_usage.md](./mok_usage.md)

## 1. 构建链路（setup.py → Makefile → NVCC）

安装时并不用 `torch.utils.cpp_extension.CUDAExtension` 列一堆 `.cu` 源文件，而是：

1. `setup.py` 注册空源扩展名 `mok._C`，自定义 `MoKBuildExtension`；
2. 校验 Linux / Make / Python≥3.12 / PyTorch 2.10+cu13 / NVCC 13.x / ThunderKittens submodule；
3. 调用仓库根目录 `make`，传入：

| Make 变量 | 默认 / setup 传入 | 含义 |
|-----------|------------------|------|
| `SRC` | `csrc/bindings.cu` | 唯一编译单元（其余以 header 形式 include） |
| `HEADERS` | `csrc/*.cuh` | 依赖头；任一变更触发重链 |
| `OUT` | `mok/_C*.so`（扩展后缀由 Python 决定） | 产出共享库 |
| `ARCH` | `MOK_ARCH` 或 `SM103` | `SM100` → `sm_100a`；`SM103` → `sm_103a` |
| `THUNDERKITTENS_ROOT` | `third_party/ThunderKittens` | `-I${TK}/include` |
| `NVCC` / `PYTHON` / PyTorch include&lib | 由 setup 注入 | 链接 `torch_python` / `torch_cuda` / `c10` 等 |

因此：CUDA 侧「会进最终 `.so` 的关键代码」= `bindings.cu` + 它所 include 的全部 `csrc/*.cuh`（再加 ThunderKittens / ATen / PyTorch 头）。

`MANIFEST.in` 也反映了同一边界：打包需带上 `Makefile`、`csrc/*.{cu,cuh}`、以及 `third_party/ThunderKittens/include`。

## 2. 仓库结构总览

```text
mixture-of-kittens/
├── setup.py / Makefile / pyproject.toml   # 构建入口
├── MANIFEST.in / .gitmodules
├── mok/                                   # Python 包（pip 安装内容）
│   ├── __init__.py                        # 导出 functional, ops
│   ├── functional.py                      # 生产推荐 API
│   ├── ops.py                             # torch.library 封装 → mok._C
│   └── _fake_impls.py                     # fake/meta 实现（编译期/导出辅助）
├── csrc/                                  # CUDA 实现（编进 mok._C）
│   ├── bindings.cu                        # pybind11 入口（唯一 .cu）
│   ├── mok_megakernel.cuh                 # MoE megakernel 主体（最大）
│   ├── scheduler.cuh                      # 通信调度表构造
│   ├── mxfp8.cuh                          # MXFP8 量化
│   └── utils.cuh                          # barrier / all-gather / epilogue
├── third_party/ThunderKittens/            # submodule：kittens.cuh 等
├── tests/                                 # pytest + torchrun
├── benchmarks/                            # 相对 DeepEP/NCCL/HybridEP 等
├── figures/                               # README 配图
└── README.md / LICENSE / CONTRIBUTING.md
```

规模大致（行数，便于判断「该读哪」）：

| 文件 | 约行数 | 角色 |
|------|--------|------|
| `csrc/mok_megakernel.cuh` | ~3260 | 前后向 megakernel 核心 |
| `mok/ops.py` | ~1065 | Python ↔ C++ 算子声明与校验 |
| `mok/functional.py` | ~700 | Config / Workspace / schedule / fwd/bwd |
| `csrc/utils.cuh` | ~310 | 辅助 kernel |
| `csrc/mxfp8.cuh` | ~280 | 量化 kernel |
| `mok/_fake_impls.py` | ~320 | FakeTensor 等 |
| `csrc/scheduler.cuh` | ~185 | schedule kernel |
| `csrc/bindings.cu` | ~80 | 导出符号表 |

## 3. CUDA 关键文件（Makefile 真正编译的对象）

### 3.1 `csrc/bindings.cu` — 扩展入口

`#include` 四个本仓库头，并用 `PYBIND11_MODULE` 导出（与 `ops.py` 一一对应）：

| 导出符号 | 实现所在 | 作用 |
|----------|----------|------|
| `all_gather_top_experts` | `utils.cuh` | 跨 EP rank 收集 top-k expert id |
| `barrier_all` | `utils.cuh` | 跨卡 barrier（symmetric memory） |
| `schedule` | `scheduler.cuh` | 构造通信调度表 |
| `mxfp8_quantize` | `mxfp8.cuh` | BF16 → MXFP8（normal / transpose） |
| `dispatch_mlp_swiglu_combine_fwd_mxfp8` | `mok_megakernel.cuh` | MXFP8 前向 megakernel |
| `dispatch_mlp_swiglu_combine_bwd_mxfp8` | `mok_megakernel.cuh` | MXFP8 反向 megakernel |
| `dispatch_mlp_swiglu_combine_fwd_bf16` | `mok_megakernel.cuh` | BF16 前向 |
| `dispatch_mlp_swiglu_combine_bwd_bf16` | `mok_megakernel.cuh` | BF16 反向 |
| `fwd_epilogue` / `bwd_epilogue` | `utils.cuh` | 加权求和等收尾 |

读代码入口顺序建议：`bindings.cu` → 按上表跳到对应 `.cuh`。

### 3.2 `csrc/mok_megakernel.cuh` — 核心

主体模板结构约：

```text
template <int NUM_DEVICES, RoutedPrecision>
struct dispatch_mlp_swiglu_combiner { ... }
```

内含 forward / backward 的 globals、SM 任务划分（comms vs compute）、dispatch / MLP-SwiGLU / combine、macrobatch / minibatch 相关逻辑。博客中的 pull/push、inter-SM、ring buffer 主要落在此文件。

依赖：`kittens.cuh`（ThunderKittens）、`mxfp8.cuh`、`utils.cuh`、ATen empty/zeros 等。

### 3.3 `csrc/scheduler.cuh`

`namespace scheduler`：根据 all-gather 后的 routing 构造本 rank 的 `{peer_rank, peer_token_idx, ...}`，供 megakernel 消费。对应博客「通信调度表」与 `functional.build_schedule`。

### 3.4 `csrc/mxfp8.cuh`

`namespace mxfp8_quantize`：权重预量化；被 ops 层 `mxfp8_quantize` 与 megakernel 路径共用（megakernel 内也会 include）。

### 3.5 `csrc/utils.cuh`

`namespace utils`：精度枚举、`all_gather_top_experts`、`barrier_all`、`fwd_epilogue` / `bwd_epilogue` 等小而关键的跨卡/收尾工具。

### 3.6 `third_party/ThunderKittens`

`.gitmodules` 指向 HazyResearch/ThunderKittens。编译强制要求存在 `include/kittens.cuh`；setup 会在缺失时 `git submodule update --init`。这是所有 CUDA kernel 的底层原语库，不是 MoK 业务逻辑，但属于构建关键依赖。

## 4. Python 关键文件（`pyproject.toml` 打包的 `mok*`）

### 4.1 `mok/__init__.py`

导出 `functional`、`ops`，版本 `0.1.0`。加载时 `import torch`，并拉取 `_fake_impls`（为 custom op 注册 fake）。

### 4.2 `mok/ops.py`

对 `mok._C` 的薄封装：每个 `torch.library.custom_op` 对应 bindings 里的一个 `m.def`。负责 dtype/shape/contiguous 等校验后调用 `_C.*`。读 functional 之前，用本文件对照「Python 参数 ↔ C++ 入口」。

### 4.3 `mok/functional.py`

生产路径：

- 数据类：`MoKConfig`、`MoKSchedule`、`MoKWorkspace`、`MoKForwardContext`
- Workspace：`create_workspace` / `get_workspace` / `clear_workspace_cache`（PyTorch symmetric memory）
- `build_schedule` → `ops.all_gather_top_experts` + `ops.schedule`
- `forward` / `backward` → 选 MXFP8 或 BF16 的 `dispatch_mlp_swiglu_combine_*`，再 `fwd_epilogue` / `bwd_epilogue`

这是「怎么用 MoK」的源码级真相；`mok_usage.md` 即据此整理。

### 4.4 `mok/_fake_impls.py`

为 custom op 提供 fake/meta 实现，便于编译器、导出、非执行路径；一般不承载算法逻辑。

## 5. 按阅读目的选文件

| 目的 | 优先打开 |
|------|----------|
| 安装 / 架构开关 | `setup.py`、`Makefile`、`pyproject.toml` |
| 调用顺序与超参 | `mok/functional.py`、`README.md` |
| 算子边界与参数校验 | `mok/ops.py` ↔ `csrc/bindings.cu` |
| 通信调度表算法 | `csrc/scheduler.cuh` |
| Megakernel / overlap / ring | `csrc/mok_megakernel.cuh` |
| MXFP8 量化细节 | `csrc/mxfp8.cuh` |
| Barrier / epilogue / routing gather | `csrc/utils.cuh` |
| 正确性 | `tests/test_functional*.py`、`test_ops.py` |
| 性能对比 | `benchmarks/bench_mok.py` 及 `bench_*` 基线 |

## 6. 数据流与文件归属（简图）

```text
User / Trainer
    │
    ▼
mok/functional.py          ── workspace / config / schedule 编排
    │
    ▼
mok/ops.py                 ── custom_op 校验
    │
    ▼
mok/_C.so  ◄── NVCC(bindings.cu + *.cuh + ThunderKittens)
    │
    ├─ scheduler.cuh       通信调度表
    ├─ mok_megakernel.cuh  dispatch + FFN + combine（fwd/bwd）
    ├─ mxfp8.cuh           量化
    └─ utils.cuh           all-gather / barrier / epilogue
```

## 7. 构建时「非关键但相关」

| 路径 | 说明 |
|------|------|
| `tests/` | `make test` → `pytest`；多卡需 `torchrun`（见 README） |
| `benchmarks/` | 单层 MoE 对比；不参与 `mok._C` 链接 |
| `figures/` | README 插图 |
| `CONTRIBUTING.md` / `LICENSE` | 贡献与 Apache-2.0 |

这些不进入 Makefile 的 `$(SRC) $(HEADERS)` 依赖图，但属于仓库功能闭环。

## 8. 小结

从 `setup.py` + `Makefile` 可直接抽出的构建关键集是：

1. `csrc/bindings.cu`（唯一编译单元）  
2. `csrc/{mok_megakernel,scheduler,mxfp8,utils}.cuh`（全部业务 CUDA）  
3. `third_party/ThunderKittens/include`（编译依赖）  
4. 产出 `mok/_C*.so`，由 `mok/ops.py` / `mok/functional.py` 使用  

Python 侧业务关键则是 `mok/functional.py`（编排）与 `mok/ops.py`（算子边界）；其余为测试、benchmark 与文档。
