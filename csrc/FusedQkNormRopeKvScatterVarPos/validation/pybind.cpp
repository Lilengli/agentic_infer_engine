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
        qkv, q_weight, k_weight, cos_table, sin_table, pos_index,
        q_out, k_cache_layer, v_cache_layer);
    return q_out;
}

at::Tensor fused_qk_norm_rope_kv_scatter_var_pos(
    at::Tensor qkv,
    at::Tensor q_weight,
    at::Tensor k_weight,
    at::Tensor cos_table,
    at::Tensor sin_table,
    at::Tensor positions,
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
        aclnnFusedQkNormRopeKvScatterVarPos,
        qkv, q_weight, k_weight, cos_table, sin_table, positions,
        q_out, k_cache_layer, v_cache_layer);
    return q_out;
}

at::Tensor indexed_cube_gemv(at::Tensor a, at::Tensor b, at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(2);
    at::Tensor c = torch::empty({num_pairs, n}, a.options());
    EXEC_NPU_CMD(aclnnIndexedCubeGemv, a, b, expert_idx, c);
    return c;
}

std::vector<at::Tensor> fused_topk_softmax_renorm(at::Tensor logits, int64_t top_k)
{
    int64_t num_tokens = logits.size(0);
    at::Tensor topk_weights = torch::empty({num_tokens, top_k}, logits.options());
    at::Tensor topk_indices = torch::empty(
        {num_tokens, top_k},
        torch::TensorOptions().dtype(torch::kLong).device(logits.device()));
    EXEC_NPU_CMD(aclnnFusedTopkSoftmaxRenorm, logits, topk_weights, topk_indices);
    return {topk_weights, topk_indices};
}

at::Tensor fused_moe_weighted_sum(at::Tensor x, at::Tensor weights)
{
    int64_t num_tokens = x.size(0);
    int64_t hidden = x.size(2);
    at::Tensor y = torch::empty({num_tokens, hidden}, x.options());
    EXEC_NPU_CMD(aclnnFusedMoeWeightedSum, x, weights, y);
    return y;
}

at::Tensor indexed_cube_gemv_int8(at::Tensor a, at::Tensor b, at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(2);
    at::Tensor c = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    EXEC_NPU_CMD(aclnnIndexedCubeGemvInt8, a, b, expert_idx, c);
    return c;
}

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

at::Tensor fused_dequant_weighted_sum(
    at::Tensor dn_i32,
    at::Tensor act_scale,
    at::Tensor w2_scale,
    at::Tensor expert_idx,
    at::Tensor topk_weights)
{
    int64_t num_tokens = dn_i32.size(0);
    int64_t hidden = dn_i32.size(2);
    at::Tensor y = torch::empty({num_tokens, hidden}, topk_weights.options());
    EXEC_NPU_CMD(
        aclnnFusedDequantWeightedSum,
        dn_i32, act_scale, w2_scale, expert_idx, topk_weights, y);
    return y;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Combined Stage-2 (BF16) + Stage-3 (W8A8) + Stage-4 (Regime-II VarPos) Custom Ops";
    m.def("fused_qk_norm_rope_kv_scatter", &fused_qk_norm_rope_kv_scatter, "");
    m.def("fused_qk_norm_rope_kv_scatter_var_pos", &fused_qk_norm_rope_kv_scatter_var_pos, "");
    m.def("indexed_cube_gemv", &indexed_cube_gemv, "");
    m.def("fused_topk_softmax_renorm", &fused_topk_softmax_renorm, "");
    m.def("fused_moe_weighted_sum", &fused_moe_weighted_sum, "");
    m.def("indexed_cube_gemv_int8", &indexed_cube_gemv_int8, "");
    m.def("fused_dequant_swiglu_dyn_quant", &fused_dequant_swiglu_dyn_quant, "");
    m.def("fused_dequant_weighted_sum", &fused_dequant_weighted_sum, "");
}
