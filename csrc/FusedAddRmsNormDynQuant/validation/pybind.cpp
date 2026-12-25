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

std::vector<at::Tensor> fused_add_rms_norm_dyn_quant(
    at::Tensor x,
    at::Tensor residual,
    at::Tensor weight)
{
    int64_t num_tokens = x.size(0);
    int64_t hidden = x.size(1);
    auto dev = x.device();
    at::Tensor normed = torch::empty({num_tokens, hidden}, x.options());
    at::Tensor new_residual = torch::empty({num_tokens, hidden}, x.options());
    at::Tensor x_q = torch::empty({num_tokens, hidden}, torch::TensorOptions().dtype(torch::kChar).device(dev));
    at::Tensor x_scale = torch::empty({num_tokens}, torch::TensorOptions().dtype(torch::kFloat).device(dev));
    EXEC_NPU_CMD(
        aclnnFusedAddRmsNormDynQuant,
        x, residual, weight, normed, new_residual, x_q, x_scale);
    return {normed, new_residual, x_q, x_scale};
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("fused_add_rms_norm_dyn_quant", &fused_add_rms_norm_dyn_quant, "");
}
