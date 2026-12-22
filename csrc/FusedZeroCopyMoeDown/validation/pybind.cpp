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

at::Tensor fused_qk_norm_rope_kv_scatter(
    at::Tensor qkv,
    at::Tensor q_weight,
    at::Tensor k_weight,
    at::Tensor cos_table,
    at::Tensor sin_table,
    at::Tensor pos_index,
    at::Tensor k_cache_layer,
    at::Tensor v_cache_layer)
{
    int64_t bsz = qkv.size(0);
    int64_t head_dim = q_weight.size(0);
    int64_t kv_heads = k_cache_layer.size(1);
    int64_t total_heads = qkv.size(1) / head_dim;
    int64_t q_heads = total_heads - 2 * kv_heads;

    at::Tensor q_out = torch::empty({bsz, q_heads, 1, head_dim}, qkv.options());
    EXEC_NPU_CMD(
        aclnnFusedQkNormRopeKvScatter,
        qkv,
        q_weight,
        k_weight,
        cos_table,
        sin_table,
        pos_index,
        q_out,
        k_cache_layer,
        v_cache_layer);
    return q_out;
}

at::Tensor fused_zero_copy_moe_gate_up(
    at::Tensor x,
    at::Tensor w_gate_up,
    at::Tensor topk_indices)
{
    int64_t bsz = x.size(0);
    int64_t top_k = topk_indices.size(1);
    int64_t inter = w_gate_up.size(1) / 2;
    at::Tensor act = torch::empty({bsz, top_k, inter}, x.options());
    EXEC_NPU_CMD(aclnnFusedZeroCopyMoeGateUp, x, w_gate_up, topk_indices, act);
    return act;
}

at::Tensor fused_zero_copy_moe_down(
    at::Tensor act,
    at::Tensor w_down,
    at::Tensor topk_indices,
    at::Tensor topk_weights)
{
    int64_t bsz = act.size(0);
    int64_t hidden = w_down.size(1);
    at::Tensor out = torch::empty({bsz, hidden}, act.options());
    EXEC_NPU_CMD(aclnnFusedZeroCopyMoeDown, act, w_down, topk_indices, topk_weights, out);
    return out;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Combined Stage-2 Custom Ascend C Ops";
    m.def("fused_qk_norm_rope_kv_scatter", &fused_qk_norm_rope_kv_scatter, "");
    m.def("fused_zero_copy_moe_gate_up", &fused_zero_copy_moe_gate_up, "");
    m.def("fused_zero_copy_moe_down", &fused_zero_copy_moe_down, "");
}
