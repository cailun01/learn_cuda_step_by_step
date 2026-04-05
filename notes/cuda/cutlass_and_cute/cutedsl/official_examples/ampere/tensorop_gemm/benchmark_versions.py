"""Unified benchmark runner for tensorop_gemm_v1 ~ tensorop_gemm_v8."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import torch

from cutlass_workarounds import install_cutlass_dsl_workarounds

install_cutlass_dsl_workarounds()

import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from bench_utils import bench_cuda_kernel, format_timer_result_with_tflops

from tensorop_gemm_v1 import TensorOpGemmV1
from tensorop_gemm_v2 import TensorOpGemmV2
from tensorop_gemm_v3 import TensorOpGemmV3
from tensorop_gemm_v4 import TensorOpGemmV4
from tensorop_gemm_v5 import TensorOpGemmV5
from tensorop_gemm_v6 import TensorOpGemmV6
from tensorop_gemm_v7 import TensorOpGemmV7
from tensorop_gemm_v8 import TensorOpGemmV8


@dataclass(frozen=True)
class VersionSpec:
    name: str
    kernel_cls: type
    m_multiple: int
    n_multiple: int
    k_multiple: int | None
    k_min: int
    description: str


VERSION_SPECS: tuple[VersionSpec, ...] = (
    VersionSpec("v1", TensorOpGemmV1, 128, 128, 32, 32, "baseline"),
    VersionSpec("v2", TensorOpGemmV2, 128, 128, 32, 32, "swizzle smem"),
    VersionSpec("v3", TensorOpGemmV3, 128, 128, 32, 32, "ldmatrix"),
    VersionSpec("v4", TensorOpGemmV4, 128, 128, 32, 32, "cp.async"),
    VersionSpec("v5", TensorOpGemmV5, 128, 128, 32, 64, "3-stage smem pipeline"),
    VersionSpec("v6", TensorOpGemmV6, 128, 128, 32, 64, "register pipeline"),
    VersionSpec("v7", TensorOpGemmV7, 8, 8, None, 1, "predication + smem epilogue"),
    VersionSpec("v8", TensorOpGemmV8, 8, 8, None, 1, "rasterization"),
)

VERSION_MAP = {spec.name: spec for spec in VERSION_SPECS}


def validate_problem_size(spec: VersionSpec, M: int, N: int, K: int) -> None:
    if M % spec.m_multiple != 0:
        raise ValueError(
            f"{spec.name}: M={M} must be a multiple of {spec.m_multiple}"
        )
    if N % spec.n_multiple != 0:
        raise ValueError(
            f"{spec.name}: N={N} must be a multiple of {spec.n_multiple}"
        )
    if spec.k_multiple is not None and K % spec.k_multiple != 0:
        raise ValueError(
            f"{spec.name}: K={K} must be a multiple of {spec.k_multiple}"
        )
    if K < spec.k_min:
        raise ValueError(f"{spec.name}: K={K} must be >= {spec.k_min}")


def make_inputs(
    M: int,
    N: int,
    K: int,
    *,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create tensors matching the layouts expected by tensorop_gemm versions."""
    a_torch = (
        torch.empty(K, M, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)
        .to(device=device)
    )
    b_torch = (
        torch.empty(K, N, dtype=torch.int32)
        .random_(-2, 2)
        .to(dtype=torch.float16)
        .permute(1, 0)
        .to(device=device)
    )
    c_torch = torch.zeros(M, N, dtype=torch.float16, device=device)
    return a_torch, b_torch, c_torch


def make_cute_tensors(
    a_torch: torch.Tensor,
    b_torch: torch.Tensor,
    c_torch: torch.Tensor,
):
    """Wrap PyTorch tensors into CuTe runtime tensors."""
    mA = from_dlpack(a_torch, assumed_align=16)
    mB = from_dlpack(b_torch, assumed_align=16)
    mC = from_dlpack(c_torch, assumed_align=16)
    return mA, mB, mC


def compile_version(
    spec: VersionSpec,
    mA,
    mB,
    mC,
):
    """Instantiate and compile one tensorop_gemm version."""
    kernel = spec.kernel_cls()
    return cute.compile(kernel, mA, mB, mC)


def make_bench_callable(
    compiled_kernel,
    mA,
    mB,
    mC,
) -> Callable[[], None]:
    """Return a zero-argument callable suitable for `bench_cuda_kernel`."""

    def _fn() -> None:
        compiled_kernel(mA, mB, mC)

    return _fn


def check_correctness(
    compiled_kernel,
    a_torch: torch.Tensor,
    b_torch: torch.Tensor,
    c_torch: torch.Tensor,
    mA,
    mB,
    mC,
) -> None:
    """Run one launch and compare against an FP32 reference."""
    c_torch.zero_()
    compiled_kernel(mA, mB, mC)
    torch.cuda.synchronize()

    ref = torch.einsum(
        "mk,nk->mn",
        a_torch.to(dtype=torch.float32),
        b_torch.to(dtype=torch.float32),
    ).to(dtype=torch.float16)
    torch.testing.assert_close(
        c_torch.cpu(),
        ref.cpu(),
        atol=1e-3,
        rtol=1e-5,
    )


def benchmark_version(
    spec: VersionSpec,
    *,
    M: int,
    N: int,
    K: int,
    warmup_iters: int,
    iters_per_repeat: int,
    repeats: int,
    flush_l2: bool,
    l2_flush_bytes: int,
    correctness_check: bool,
) -> str:
    validate_problem_size(spec, M, N, K)

    a_torch, b_torch, c_torch = make_inputs(M, N, K)
    mA, mB, mC = make_cute_tensors(a_torch, b_torch, c_torch)
    compiled_kernel = compile_version(spec, mA, mB, mC)

    if correctness_check:
        check_correctness(compiled_kernel, a_torch, b_torch, c_torch, mA, mB, mC)

    fn = make_bench_callable(compiled_kernel, mA, mB, mC)
    result = bench_cuda_kernel(
        fn,
        warmup_iters=warmup_iters,
        iters_per_repeat=iters_per_repeat,
        repeats=repeats,
        flush_l2=flush_l2,
        l2_flush_bytes=l2_flush_bytes,
    )
    return format_timer_result_with_tflops(result, M=M, N=N, K=K)


def benchmark_torch_matmul(
    *,
    M: int,
    N: int,
    K: int,
    warmup_iters: int,
    iters_per_repeat: int,
    repeats: int,
    flush_l2: bool,
    l2_flush_bytes: int,
    correctness_check: bool,
) -> str:
    a_torch, b_torch, c_torch = make_inputs(M, N, K)

    def _fn() -> None:
        torch.matmul(a_torch, b_torch.transpose(0, 1), out=c_torch)

    if correctness_check:
        _fn()
        torch.cuda.synchronize()
        ref = torch.einsum(
            "mk,nk->mn",
            a_torch.to(dtype=torch.float32),
            b_torch.to(dtype=torch.float32),
        ).to(dtype=torch.float16)
        torch.testing.assert_close(
            c_torch.cpu(),
            ref.cpu(),
            atol=1e-3,
            rtol=1e-5,
        )

    result = bench_cuda_kernel(
        _fn,
        warmup_iters=warmup_iters,
        iters_per_repeat=iters_per_repeat,
        repeats=repeats,
        flush_l2=flush_l2,
        l2_flush_bytes=l2_flush_bytes,
    )
    return format_timer_result_with_tflops(result, M=M, N=N, K=K)


def parse_versions(version_arg: str) -> list[VersionSpec]:
    if version_arg == "all":
        return list(VERSION_SPECS)

    names = [name.strip().lower() for name in version_arg.split(",") if name.strip()]
    specs = []
    for name in names:
        if name not in VERSION_MAP:
            raise ValueError(
                f"Unknown version '{name}'. Available: all, "
                + ", ".join(VERSION_MAP)
            )
        specs.append(VERSION_MAP[name])
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified benchmark runner for tensorop_gemm_v1 ~ v8"
    )
    parser.add_argument(
        "--versions",
        type=str,
        default="all",
        help="Comma-separated versions like v1,v2,v3 or 'all'",
    )
    parser.add_argument("--M", type=int, default=4096, help="Problem size M")
    parser.add_argument("--N", type=int, default=4096, help="Problem size N")
    parser.add_argument("--K", type=int, default=4096, help="Problem size K")
    parser.add_argument(
        "--warmup_iters",
        type=int,
        default=10,
        help="Untimed warmup launches per version",
    )
    parser.add_argument(
        "--iters_per_repeat",
        type=int,
        default=50,
        help="Timed launches inside one repeat",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Independent timing repeats per version",
    )
    parser.add_argument(
        "--no_flush_l2",
        action="store_true",
        help="Disable L2 flush between repeats",
    )
    parser.add_argument(
        "--l2_flush_mb",
        type=int,
        default=256,
        help="L2 flush buffer size in MiB",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run one correctness check before timing",
    )
    parser.add_argument(
        "--no_torch_matmul_ref",
        action="store_true",
        help="Disable the GPU torch.matmul reference row",
    )

    args = parser.parse_args()

    specs = parse_versions(args.versions)
    l2_flush_bytes = args.l2_flush_mb * 1024 * 1024

    print("=" * 96)
    print("tensorop_gemm unified benchmark")
    print("=" * 96)
    print(
        f"Problem size: M={args.M}, N={args.N}, K={args.K} | "
        f"warmup={args.warmup_iters}, "
        f"iters/repeat={args.iters_per_repeat}, repeats={args.repeats}, "
        f"flush_l2={not args.no_flush_l2}, l2_flush_mb={args.l2_flush_mb}"
    )
    print()
    print(
        f"{'version':<8} {'description':<28} {'status':<8} {'timing'}"
    )
    print("-" * 96)

    for spec in specs:
        try:
            summary = benchmark_version(
                spec,
                M=args.M,
                N=args.N,
                K=args.K,
                warmup_iters=args.warmup_iters,
                iters_per_repeat=args.iters_per_repeat,
                repeats=args.repeats,
                flush_l2=not args.no_flush_l2,
                l2_flush_bytes=l2_flush_bytes,
                correctness_check=args.check,
            )
            print(f"{spec.name:<8} {spec.description:<28} {'ok':<8} {summary}")
        except Exception as exc:  # pragma: no cover - CLI error reporting path
            print(f"{spec.name:<8} {spec.description:<28} {'skip':<8} {exc}")

    if not args.no_torch_matmul_ref:
        try:
            summary = benchmark_torch_matmul(
                M=args.M,
                N=args.N,
                K=args.K,
                warmup_iters=args.warmup_iters,
                iters_per_repeat=args.iters_per_repeat,
                repeats=args.repeats,
                flush_l2=not args.no_flush_l2,
                l2_flush_bytes=l2_flush_bytes,
                correctness_check=args.check,
            )
            print(f"{'torch':<8} {'torch.matmul ref':<28} {'ok':<8} {summary}")
        except Exception as exc:  # pragma: no cover - CLI error reporting path
            print(f"{'torch':<8} {'torch.matmul ref':<28} {'skip':<8} {exc}")


if __name__ == "__main__":
    main()
