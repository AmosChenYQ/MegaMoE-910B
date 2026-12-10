#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <deep_jit/python_api.hpp>

#include "apis/runtime.hpp"
#include "apis/mega_moe.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#pragma GCC diagnostic pop

aclrtStream mega_moe::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

// ReSharper disable once CppParameterMayBeConstPtrOrRef
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "MegaMoE-910C C++ library";

    mega_moe::config::register_apis(m);
    mega_moe::api::register_apis(m);
    deep_jit::register_python_api(m, mega_moe::jit);
}
