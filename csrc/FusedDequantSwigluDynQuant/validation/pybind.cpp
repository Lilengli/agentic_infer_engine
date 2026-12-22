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

std::vector<at::Tensor> fused_dequant_swiglu_dyn_quant(
    at::Tensor gu_i32,
    at::Tensor x_scale,
    at::Tensor w_scale,
    at::Tensor expert_idx)
{
    int64_t num_pairs = gu_i32.size(0);
    int64_t inter = gu_i32.size(1) / 2;
    at::Tensor act_i8 = torch::empty(
        {num_pairs, inter},
        torch::TensorOptions().dtype(torch::kChar).device(gu_i32.device()));
    at::Tensor act_scale = torch::empty(
        {num_pairs},
        torch::TensorOptions().dtype(torch::kFloat).device(gu_i32.device()));
    EXEC_NPU_CMD(
        aclnnFusedDequantSwigluDynQuant,
        gu_i32, x_scale, w_scale, expert_idx, act_i8, act_scale);
    return {act_i8, act_scale};
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("fused_dequant_swiglu_dyn_quant", &fused_dequant_swiglu_dyn_quant, "");
}
