#include <torch/extension.h>

torch::Tensor naive_sgemv(torch::Tensor mat, torch::Tensor vec);

PYBIND11_MODULE(sgemv, m) {
    m.def("naive_sgemv", &naive_sgemv, "A function that computes the product of a matrix and a vector");
}