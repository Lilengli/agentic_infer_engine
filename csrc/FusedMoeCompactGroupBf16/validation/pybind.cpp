#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"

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

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.def("fused_moe_compact_group_bf16", &fused_moe_compact_group_bf16, "");
}
