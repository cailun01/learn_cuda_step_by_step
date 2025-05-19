#include <torch/extension.h>

int hello_world();

PYBIND11_MODULE(helloworld, m) {
    m.def("hello_world_func", &hello_world, "A function that prints 'Hello, World!'");
}