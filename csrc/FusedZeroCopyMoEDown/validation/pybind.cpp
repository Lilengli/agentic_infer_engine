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

at::Tensor fused_zero_copy_moe_down(
    at::Tensor act,
    at::Tensor w_down,
    at::Tensor topk_indices,
    at::Tensor topk_weights)
{
    int64_t bsz = act.size(0);
    int64_t hidden = w_down.size(1);
    at::Tensor out = torch::empty({bsz, hidden}, act.options());
    EXEC_NPU_CMD(aclnnFusedZeroCopyMoEDown, act, w_down, topk_indices, topk_weights, out);
    return out;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Stage-2 Kernel 2B: FusedZeroCopyMoEDown";
    m.def("fused_zero_copy_moe_down", &fused_zero_copy_moe_down, "");
}
