"""Local runtime workarounds for CUTLASS DSL packaging issues."""

from __future__ import annotations

import importlib
import sys
import types


def install_cutlass_dsl_workarounds() -> None:
    """Install local workarounds needed by this tutorial codebase.

    CUTLASS DSL 4.3.1 may import `cutlass.cute.experimental` while computing
    its internal version hash during `cute.compile(...)`. On CUDA < 13.1,
    importing that package raises `NotImplementedError`, even though these
    tensorop_gemm examples do not use any experimental CuTe feature.

    We pre-install a tiny stub module so the package scan can continue.
    """

    module_name = "cutlass.cute.experimental"
    if module_name in sys.modules:
        return

    try:
        importlib.import_module(module_name)
        return
    except ModuleNotFoundError:
        return
    except NotImplementedError as exc:
        if "Cuda toolkit 13.1 and above" not in str(exc):
            raise

    stub = types.ModuleType(module_name)
    stub.__path__ = []
    stub.__package__ = module_name
    sys.modules[module_name] = stub
