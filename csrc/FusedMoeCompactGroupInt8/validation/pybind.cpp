#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"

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

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("fused_moe_compact_group_int8", &fused_moe_compact_group_int8, "");
}
