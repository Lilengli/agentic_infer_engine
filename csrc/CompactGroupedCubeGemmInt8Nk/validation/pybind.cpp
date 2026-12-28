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

at::Tensor compact_grouped_cube_gemm_int8_nk(
    at::Tensor a_grouped,
    at::Tensor b_experts,
    at::Tensor active_experts,
    at::Tensor active_starts,
    at::Tensor active_counts,
    at::Tensor num_active)
{
    int64_t num_pairs = a_grouped.size(0);
    int64_t n = b_experts.size(1); // b_experts is [E, N, K]
    at::Tensor c_grouped = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a_grouped.device()));
    EXEC_NPU_CMD(
        aclnnCompactGroupedCubeGemmInt8Nk,
        a_grouped, b_experts, active_experts, active_starts, active_counts, num_active, c_grouped);
    return c_grouped;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("compact_grouped_cube_gemm_int8_nk", &compact_grouped_cube_gemm_int8_nk, "");
}
