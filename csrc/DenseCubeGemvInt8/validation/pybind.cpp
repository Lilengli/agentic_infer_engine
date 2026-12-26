#include <dlfcn.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"

inline void *GetMultiOpApiFuncAddr(const char *apiName)
{
    void *addr = dlsym(RTLD_DEFAULT, apiName);
    if (addr != nullptr) {
        return addr;
    }
    return GetOpApiFuncAddr(apiName);
}

#define GetOpApiFuncAddr GetMultiOpApiFuncAddr

at::Tensor dense_cube_gemv_int8(at::Tensor a, at::Tensor b)
{
    int64_t m = a.size(0);
    int64_t n = b.size(0); // b is [N, K] K-contiguous transposed layout
    at::Tensor c = torch::empty(
        {m, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    EXEC_NPU_CMD(aclnnDenseCubeGemvInt8, a, b, c);
    return c;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("dense_cube_gemv_int8", &dense_cube_gemv_int8, "");
}
