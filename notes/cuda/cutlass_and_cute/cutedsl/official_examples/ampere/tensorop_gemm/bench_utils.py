"""Small CUDA kernel benchmarking helpers for tensorop_gemm.

This module borrows the core timing idea from DeepGEMM:
1. warm up before timing,
2. use CUDA events instead of CPU wall time,
3. run multiple kernel launches inside one timed region to amortize launch overhead,
4. optionally flush L2 between repeats to reduce cache effects.
"""

from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Callable

import torch


@dataclass(frozen=True)
class CudaTimerResult:
    """Summary of repeated CUDA kernel timing results."""

    repeat_times_s: tuple[float, ...]
    mean_s: float
    median_s: float
    min_s: float
    max_s: float
    stdev_s: float
    warmup_iters: int
    iters_per_repeat: int
    repeats: int
    flush_l2: bool
    l2_flush_bytes: int

    @property
    def mean_ms(self) -> float:
        return self.mean_s * 1e3

    @property
    def median_ms(self) -> float:
        return self.median_s * 1e3

    @property
    def min_ms(self) -> float:
        return self.min_s * 1e3

    @property
    def max_ms(self) -> float:
        return self.max_s * 1e3

    @property
    def stdev_ms(self) -> float:
        return self.stdev_s * 1e3


def _make_l2_flush_buffer(num_bytes: int, device: torch.device) -> torch.Tensor:
    """Allocate an int32 buffer used to perturb L2 cache state."""
    num_int32 = max(1, num_bytes // 4)
    return torch.empty(num_int32, dtype=torch.int32, device=device)


def bench_cuda_kernel(
    fn: Callable[[], None],
    *,
    warmup_iters: int = 10,
    iters_per_repeat: int = 50,
    repeats: int = 5,
    flush_l2: bool = True,
    l2_flush_bytes: int = 256 * 1024 * 1024,
    device: str | torch.device = "cuda",
) -> CudaTimerResult:
    """Benchmark a CUDA kernel-like callable with CUDA events.

    Args:
        fn: Zero-argument callable that launches one or more CUDA kernels.
        warmup_iters: Untimed warmup launches to stabilize JIT/setup effects.
        iters_per_repeat: Number of timed launches per repeat. A value > 1
            reduces CPU launch overhead in the final per-launch estimate.
        repeats: Number of independent repeats used to summarize variance.
        flush_l2: If True, perturb L2 state before each repeat.
        l2_flush_bytes: Size of the temporary buffer used for L2 flushing.
        device: CUDA device used for synchronization and the flush buffer.

    Returns:
        `CudaTimerResult` containing per-repeat timings and summary stats.
        All times are per `fn()` launch rather than per repeat.
    """

    if warmup_iters < 0:
        raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters}")
    if iters_per_repeat <= 0:
        raise ValueError(
            f"iters_per_repeat must be > 0, got {iters_per_repeat}"
        )
    if repeats <= 0:
        raise ValueError(f"repeats must be > 0, got {repeats}")
    if l2_flush_bytes <= 0:
        raise ValueError(f"l2_flush_bytes must be > 0, got {l2_flush_bytes}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available, cannot benchmark kernels")

    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {torch_device}")

    flush_buffer = None
    if flush_l2:
        flush_buffer = _make_l2_flush_buffer(l2_flush_bytes, torch_device)

    torch.cuda.synchronize(torch_device)

    for _ in range(warmup_iters):
        fn()
    torch.cuda.synchronize(torch_device)

    repeat_times_s: list[float] = []
    for _ in range(repeats):
        if flush_buffer is not None:
            flush_buffer.zero_()
        torch.cuda.synchronize(torch_device)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(iters_per_repeat):
            fn()
        end_event.record()
        torch.cuda.synchronize(torch_device)

        elapsed_s = start_event.elapsed_time(end_event) / iters_per_repeat / 1e3
        repeat_times_s.append(elapsed_s)

    stdev_s = (
        statistics.stdev(repeat_times_s)
        if len(repeat_times_s) > 1
        else 0.0
    )

    return CudaTimerResult(
        repeat_times_s=tuple(repeat_times_s),
        mean_s=statistics.mean(repeat_times_s),
        median_s=statistics.median(repeat_times_s),
        min_s=min(repeat_times_s),
        max_s=max(repeat_times_s),
        stdev_s=stdev_s,
        warmup_iters=warmup_iters,
        iters_per_repeat=iters_per_repeat,
        repeats=repeats,
        flush_l2=flush_l2,
        l2_flush_bytes=l2_flush_bytes,
    )


def format_timer_result(result: CudaTimerResult) -> str:
    """Format a timing summary for CLI printing."""
    return (
        f"mean={result.mean_ms:.3f} ms, "
        f"median={result.median_ms:.3f} ms, "
        f"min={result.min_ms:.3f} ms, "
        f"max={result.max_ms:.3f} ms, "
        f"stdev={result.stdev_ms:.3f} ms, "
        f"repeats={result.repeats}, "
        f"iters/repeat={result.iters_per_repeat}"
    )


def gemm_tflops(M: int, N: int, K: int, time_s: float) -> float:
    """Compute GEMM throughput in TFLOPS using 2*M*N*K FLOPs."""
    if time_s <= 0:
        raise ValueError(f"time_s must be > 0, got {time_s}")
    flops = 2.0 * M * N * K
    return flops / time_s / 1e12


def format_timer_result_with_tflops(
    result: CudaTimerResult,
    *,
    M: int,
    N: int,
    K: int,
) -> str:
    """Format timing summary together with mean/median TFLOPS."""
    mean_tflops = gemm_tflops(M, N, K, result.mean_s)
    median_tflops = gemm_tflops(M, N, K, result.median_s)
    return (
        f"{format_timer_result(result)}, "
        f"mean_tflops={mean_tflops:.2f}, "
        f"median_tflops={median_tflops:.2f}"
    )
