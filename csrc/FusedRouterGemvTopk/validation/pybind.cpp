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

std::vector<at::Tensor> fused_router_gemv_topk(at::Tensor x, at::Tensor gate_weight, int64_t top_k)
{
    int64_t num_tokens = x.size(0);
    at::Tensor topk_weights = torch::empty({num_tokens, top_k}, x.options());
    at::Tensor topk_indices = torch::empty(
        {num_tokens, top_k},
        torch::TensorOptions().dtype(torch::kLong).device(x.device()));
    EXEC_NPU_CMD(aclnnFusedRouterGemvTopk, x, gate_weight, topk_weights, topk_indices);
    return {topk_weights, topk_indices};
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("fused_router_gemv_topk", &fused_router_gemv_topk, "");
}
