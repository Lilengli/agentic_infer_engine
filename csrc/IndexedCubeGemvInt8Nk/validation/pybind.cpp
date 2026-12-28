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

at::Tensor indexed_cube_gemv_int8_nk(at::Tensor a, at::Tensor b, at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(1); // b is [E, N, K]
    at::Tensor c = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    EXEC_NPU_CMD(aclnnIndexedCubeGemvInt8Nk, a, b, expert_idx, c);
    return c;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("indexed_cube_gemv_int8_nk", &indexed_cube_gemv_int8_nk, "");
}
