# Compiler Internals

This section explains how the TIRx compiler lowers an authored module into a
CPU-side launcher and GPU device code. It follows the compilation pipeline from
high-level TIRx constructs through host/device separation and CUDA code
generation.
