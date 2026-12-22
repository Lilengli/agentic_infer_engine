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

at::Tensor indexed_cube_gemv(
    at::Tensor a,
    at::Tensor b,
    at::Tensor expert_idx)
{
    int64_t num_pairs = expert_idx.size(0);
    int64_t n = b.size(2);
    at::Tensor c = torch::empty({num_pairs, n}, a.options());
    EXEC_NPU_CMD(aclnnIndexedCubeGemv, a, b, expert_idx, c);
    return c;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "µSmith-Ascend Combined Stage-2 Hybrid AIV+AIC Custom Ascend C Ops";
    m.def("fused_qk_norm_rope_kv_scatter", &fused_qk_norm_rope_kv_scatter, "");
    m.def("indexed_cube_gemv", &indexed_cube_gemv, "");
}
