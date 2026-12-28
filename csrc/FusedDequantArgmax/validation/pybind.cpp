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

std::vector<at::Tensor> fused_moe_compact_group_int8(
    at::Tensor x_q,
    at::Tensor x_sc,
    at::Tensor topk_idx,
    int64_t num_experts)
{
    int64_t bsz = x_q.size(0);
    int64_t hidden = x_q.size(1);
    int64_t top_k = topk_idx.size(1);
    int64_t num_pairs = bsz * top_k;
    auto dev = x_q.device();

    at::Tensor x_grouped = torch::empty({num_pairs, hidden}, x_q.options());
    at::Tensor x_sc_grouped = torch::empty({num_pairs}, x_sc.options());
    at::Tensor exp_grouped = torch::empty({num_pairs}, topk_idx.options());
    at::Tensor inv_perm = torch::empty({bsz, top_k}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_experts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_starts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_counts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor num_active = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(dev));

    EXEC_NPU_CMD(
        aclnnFusedMoeCompactGroupInt8,
        x_q, x_sc, topk_idx,
        x_grouped, x_sc_grouped, exp_grouped, inv_perm,
        active_experts, active_starts, active_counts, num_active);
    return {x_grouped, x_sc_grouped, exp_grouped, inv_perm, active_experts, active_starts, active_counts, num_active};
}

at::Tensor compact_grouped_cube_gemm_int8(
    at::Tensor a_grouped,
    at::Tensor b_experts,
    at::Tensor active_experts,
    at::Tensor active_starts,
    at::Tensor active_counts,
    at::Tensor num_active)
{
    int64_t num_pairs = a_grouped.size(0);
    int64_t n = b_experts.size(2);
    at::Tensor c_grouped = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a_grouped.device()));
    EXEC_NPU_CMD(
        aclnnCompactGroupedCubeGemmInt8,
        a_grouped, b_experts, active_experts, active_starts, active_counts, num_active, c_grouped);
    return c_grouped;
}

at::Tensor fused_dequant_gather_weighted_sum(
    at::Tensor dn_grouped_i32,
    at::Tensor act_scale_grouped,
    at::Tensor w2_scale,
    at::Tensor topk_idx,
    at::Tensor topk_weights,
    at::Tensor inv_perm)
{
    int64_t num_tokens = topk_idx.size(0);
    int64_t hidden = dn_grouped_i32.size(1);
    at::Tensor y = torch::empty({num_tokens, hidden}, topk_weights.options());
    EXEC_NPU_CMD(
        aclnnFusedDequantGatherWeightedSum,
        dn_grouped_i32, act_scale_grouped, w2_scale, topk_idx, topk_weights, inv_perm, y);
    return y;
}

std::vector<at::Tensor> fused_moe_compact_group_bf16(
    at::Tensor x,
    at::Tensor topk_idx,
    int64_t num_experts)
{
    int64_t bsz = x.size(0);
    int64_t hidden = x.size(1);
    int64_t top_k = topk_idx.size(1);
    int64_t num_pairs = bsz * top_k;
    auto dev = x.device();

    at::Tensor x_grouped = torch::empty({num_pairs, hidden}, x.options());
    at::Tensor inv_perm = torch::empty({bsz, top_k}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_experts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_starts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor active_counts = torch::empty({num_experts}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    at::Tensor num_active = torch::empty({1}, torch::TensorOptions().dtype(torch::kInt32).device(dev));

    EXEC_NPU_CMD(
        aclnnFusedMoeCompactGroupBf16,
        x, topk_idx,
        x_grouped, inv_perm, active_experts, active_starts, active_counts, num_active);
    return {x_grouped, inv_perm, active_experts, active_starts, active_counts, num_active};
}

at::Tensor compact_grouped_cube_gemm_bf16(
    at::Tensor a_grouped,
    at::Tensor b_experts,
    at::Tensor active_experts,
    at::Tensor active_starts,
    at::Tensor active_counts,
    at::Tensor num_active)
{
    int64_t num_pairs = a_grouped.size(0);
    int64_t n = b_experts.size(2);
    at::Tensor c_grouped = torch::empty({num_pairs, n}, a_grouped.options());
    EXEC_NPU_CMD(
        aclnnCompactGroupedCubeGemmBf16,
        a_grouped, b_experts, active_experts, active_starts, active_counts, num_active, c_grouped);
    return c_grouped;
}

at::Tensor fused_gather_weighted_sum_bf16(
    at::Tensor dn_grouped,
    at::Tensor topk_weights,
    at::Tensor inv_perm)
{
    int64_t num_tokens = topk_weights.size(0);
    int64_t hidden = dn_grouped.size(1);
    at::Tensor y = torch::empty({num_tokens, hidden}, topk_weights.options());
    EXEC_NPU_CMD(
        aclnnFusedGatherWeightedSumBf16,
        dn_grouped, topk_weights, inv_perm, y);
    return y;
}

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

std::vector<at::Tensor> fused_dequant_gather_add_rms_norm(
    at::Tensor dn_i32,
    at::Tensor act_scale,
    at::Tensor w2_scale,
    at::Tensor topk_idx,
    at::Tensor topk_weights,
    at::Tensor inv_perm,
    at::Tensor residual,
    at::Tensor next_norm_weight)
{
    int64_t num_tokens = topk_idx.size(0);
    int64_t hidden = dn_i32.size(1);
    auto dev = dn_i32.device();
    at::Tensor normed = torch::empty({num_tokens, hidden}, topk_weights.options());
    at::Tensor new_residual = torch::empty({num_tokens, hidden}, topk_weights.options());
    at::Tensor normed_q = torch::empty({num_tokens, hidden}, torch::TensorOptions().dtype(torch::kChar).device(dev));
    at::Tensor normed_scale = torch::empty({num_tokens}, torch::TensorOptions().dtype(torch::kFloat).device(dev));
    EXEC_NPU_CMD(
        aclnnFusedDequantGatherAddRmsNorm,
        dn_i32, act_scale, w2_scale, topk_idx, topk_weights, inv_perm, residual, next_norm_weight,
        normed, new_residual, normed_q, normed_scale);
    return {normed, new_residual, normed_q, normed_scale};
}

at::Tensor dense_cube_gemv_int8(at::Tensor a, at::Tensor b)
{
    int64_t m = a.size(0);
    int64_t n = b.size(0);
    at::Tensor c = torch::empty(
        {m, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    EXEC_NPU_CMD(aclnnDenseCubeGemvInt8, a, b, c);
    return c;
}

at::Tensor fused_dequant_qk_norm_rope_kv_scatter(
    at::Tensor qkv_i32,
    at::Tensor x_scale,
    at::Tensor w_scale,
    at::Tensor q_weight,
    at::Tensor k_weight,
    at::Tensor cos_table,
    at::Tensor sin_table,
    at::Tensor pos_index,
    at::Tensor k_cache_layer,
    at::Tensor v_cache_layer)
{
    int64_t bsz = qkv_i32.size(0);
    int64_t head_dim = q_weight.size(0);
    int64_t kv_heads = k_cache_layer.size(1);
    int64_t total_heads = qkv_i32.size(1) / head_dim;
    int64_t q_heads = total_heads - 2 * kv_heads;

    at::Tensor q_out = torch::empty({bsz, q_heads, 1, head_dim}, q_weight.options());
    EXEC_NPU_CMD(
        aclnnFusedDequantQkNormRopeKvScatter,
        qkv_i32, x_scale, w_scale, q_weight, k_weight, cos_table, sin_table, pos_index,
        q_out, k_cache_layer, v_cache_layer);
    return q_out;
}

std::vector<at::Tensor> fused_dequant_add_rms_norm_dyn_quant(
    at::Tensor wo_i32,
    at::Tensor x_scale,
    at::Tensor w_scale,
    at::Tensor residual,
    at::Tensor weight)
{
    int64_t num_tokens = wo_i32.size(0);
    int64_t hidden = wo_i32.size(1);
    auto dev = wo_i32.device();
    at::Tensor normed = torch::empty({num_tokens, hidden}, residual.options());
    at::Tensor new_residual = torch::empty({num_tokens, hidden}, residual.options());
    at::Tensor x_q = torch::empty({num_tokens, hidden}, torch::TensorOptions().dtype(torch::kChar).device(dev));
    at::Tensor x_scale_out = torch::empty({num_tokens}, torch::TensorOptions().dtype(torch::kFloat).device(dev));
    EXEC_NPU_CMD(
        aclnnFusedDequantAddRmsNormDynQuant,
        wo_i32, x_scale, w_scale, residual, weight, normed, new_residual, x_q, x_scale_out);
    return {normed, new_residual, x_q, x_scale_out};
}

at::Tensor indexed_cube_gemv_int8_nk(at::Tensor a, at::Tensor b, at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(1);
    at::Tensor c = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a.device()));
    EXEC_NPU_CMD(aclnnIndexedCubeGemvInt8Nk, a, b, expert_idx, c);
    return c;
}

at::Tensor compact_grouped_cube_gemm_int8_nk(
    at::Tensor a_grouped,
    at::Tensor b_experts,
    at::Tensor active_experts,
    at::Tensor active_starts,
    at::Tensor active_counts,
    at::Tensor num_active)
{
    int64_t num_pairs = a_grouped.size(0);
    int64_t n = b_experts.size(1);
    at::Tensor c_grouped = torch::empty(
        {num_pairs, n},
        torch::TensorOptions().dtype(torch::kInt32).device(a_grouped.device()));
    EXEC_NPU_CMD(
        aclnnCompactGroupedCubeGemmInt8Nk,
        a_grouped, b_experts, active_experts, active_starts, active_counts, num_active, c_grouped);
    return c_grouped;
}

at::Tensor indexed_cube_gemv_bf16_nk(at::Tensor a, at::Tensor b, at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(1);
    at::Tensor c = torch::empty({num_pairs, n}, a.options());
    EXEC_NPU_CMD(aclnnIndexedCubeGemvBf16Nk, a, b, expert_idx, c);
    return c;
}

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

at::Tensor fused_dequant_argmax(at::Tensor logits_i32, at::Tensor w_scale)
{
    int64_t num_tokens = logits_i32.size(0);
    at::Tensor next_token = torch::empty(
        {num_tokens},
        torch::TensorOptions().dtype(torch::kLong).device(logits_i32.device()));
    EXEC_NPU_CMD(aclnnFusedDequantArgmax, logits_i32, w_scale, next_token);
    return next_token;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Unified 24-Op Custom Ascend C Suite (Stage-2/3/4/5 + Scenario-1 V2 Round-5)";
    m.def("fused_qk_norm_rope_kv_scatter", &fused_qk_norm_rope_kv_scatter, "");
    m.def("fused_qk_norm_rope_kv_scatter_var_pos", &fused_qk_norm_rope_kv_scatter_var_pos, "");
    m.def("indexed_cube_gemv", &indexed_cube_gemv, "");
    m.def("fused_topk_softmax_renorm", &fused_topk_softmax_renorm, "");
    m.def("fused_moe_weighted_sum", &fused_moe_weighted_sum, "");
    m.def("indexed_cube_gemv_int8", &indexed_cube_gemv_int8, "");
    m.def("fused_dequant_swiglu_dyn_quant", &fused_dequant_swiglu_dyn_quant, "");
    m.def("fused_dequant_weighted_sum", &fused_dequant_weighted_sum, "");
    m.def("fused_moe_compact_group_int8", &fused_moe_compact_group_int8, "");
    m.def("compact_grouped_cube_gemm_int8", &compact_grouped_cube_gemm_int8, "");
    m.def("fused_dequant_gather_weighted_sum", &fused_dequant_gather_weighted_sum, "");
    m.def("fused_moe_compact_group_bf16", &fused_moe_compact_group_bf16, "");
    m.def("compact_grouped_cube_gemm_bf16", &compact_grouped_cube_gemm_bf16, "");
    m.def("fused_gather_weighted_sum_bf16", &fused_gather_weighted_sum_bf16, "");
    m.def("fused_add_rms_norm_dyn_quant", &fused_add_rms_norm_dyn_quant, "");
    m.def("fused_dequant_gather_add_rms_norm", &fused_dequant_gather_add_rms_norm, "");
    m.def("dense_cube_gemv_int8", &dense_cube_gemv_int8, "");
    m.def("fused_dequant_qk_norm_rope_kv_scatter", &fused_dequant_qk_norm_rope_kv_scatter, "");
    m.def("fused_dequant_add_rms_norm_dyn_quant", &fused_dequant_add_rms_norm_dyn_quant, "");
    m.def("indexed_cube_gemv_int8_nk", &indexed_cube_gemv_int8_nk, "");
    m.def("compact_grouped_cube_gemm_int8_nk", &compact_grouped_cube_gemm_int8_nk, "");
    m.def("indexed_cube_gemv_bf16_nk", &indexed_cube_gemv_bf16_nk, "");
    m.def("fused_router_gemv_topk", &fused_router_gemv_topk, "");
    m.def("fused_dequant_argmax", &fused_dequant_argmax, "");
}
