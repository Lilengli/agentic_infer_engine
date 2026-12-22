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

at::Tensor fused_zero_copy_moe_gate_up(
    at::Tensor x,
    at::Tensor w_gate_up,
    at::Tensor topk_indices)
{
    int64_t bsz = x.size(0);
    int64_t top_k = topk_indices.size(1);
    int64_t inter = w_gate_up.size(1) / 2;
    at::Tensor act = torch::empty({bsz, top_k, inter}, x.options());
    EXEC_NPU_CMD(aclnnFusedZeroCopyMoEGateUp, x, w_gate_up, topk_indices, act);
    return act;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Stage-2 Kernel 2A: FusedZeroCopyMoEGateUp";
    m.def("fused_zero_copy_moe_gate_up", &fused_zero_copy_moe_gate_up, "");
}
