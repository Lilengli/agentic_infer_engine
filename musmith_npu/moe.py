"""Scenario-1 Specialized MoE block for Qwen3-30B-A3B (BF16 + W8A8 Pure-AIC Zero-Copy Kernels)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dist_utils import DistContext, all_reduce_sum
from .kernels import get_kernel

try:
    import torch_npu
    HAS_TORCH_NPU = True
except Exception:
    torch_npu = None
    HAS_TORCH_NPU = False

_S1_MOE_PERMUTE_PROBED = False
_S1_HAS_MOE_PERMUTE = False


def _probe_s1_moe_permute(device: torch.device) -> bool:
    """Strict expert-ID-dependent self-test for CANN npu_moe_token_permute/unpermute in Scenario-1 Prefill."""
    global _S1_MOE_PERMUTE_PROBED, _S1_HAS_MOE_PERMUTE
    if _S1_MOE_PERMUTE_PROBED:
        return _S1_HAS_MOE_PERMUTE
    _S1_MOE_PERMUTE_PROBED = True
    if not (
        HAS_TORCH_NPU
        and device.type == "npu"
        and hasattr(torch_npu, "npu_moe_token_permute")
        and hasattr(torch_npu, "npu_moe_token_unpermute")
    ):
        return False
    try:
        g = torch.Generator(device="cpu").manual_seed(2026)
        x = torch.randn((6, 64), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        idx = torch.tensor([[2, 0], [3, 2], [0, 3], [2, 3], [0, 2], [3, 0]], dtype=torch.int32, device=device)
        w = torch.tensor(
            [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.3, 0.7], [0.9, 0.1]],
            dtype=torch.bfloat16,
            device=device,
        )
        perm_x, row_idx = torch_npu.npu_moe_token_permute(x, idx)
        ones = torch.ones((idx.numel(),), dtype=torch.int64, device=device)
        glist = torch.zeros((4,), dtype=torch.int64, device=device)
        glist.scatter_add_(0, idx.reshape(-1).to(torch.int64), ones)
        exp_mult = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
        scaled = (perm_x.float() * torch.repeat_interleave(exp_mult, glist).unsqueeze(-1)).to(x.dtype)
        y = torch_npu.npu_moe_token_unpermute(scaled, row_idx, w)
        exp_per_tok = (exp_mult[idx.long()] * w.float()).sum(dim=-1, keepdim=True)
        y_ref = (x.float() * exp_per_tok).to(x.dtype)
        err = (y.float() - y_ref.float()).abs().max().item()
        _S1_HAS_MOE_PERMUTE = err < 5e-2
    except Exception:
        _S1_HAS_MOE_PERMUTE = False
    return _S1_HAS_MOE_PERMUTE


def dynamic_quant_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric INT8 dynamic quantization: [..., K] -> ([..., K] int8, [...] float32)."""
    if HAS_TORCH_NPU and x.device.type == "npu" and hasattr(torch_npu, "npu_dynamic_quant"):
        return torch_npu.npu_dynamic_quant(x)
    xf = x.float()
    scale = (xf.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
    xq = torch.round(xf / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return xq, scale


def quant_linear(
    x_q: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8: torch.Tensor,
    w_sc: torch.Tensor,
    out_dtype: torch.dtype,
    weight_nk: bool = False,
) -> torch.Tensor:
    """W8A8 Linear: x_q [..., K] int8, x_sc [...] fp32, w_i8 ([N, K] if weight_nk else [K, N]) int8, w_sc [N] fp32."""
    orig_shape = x_q.shape[:-1]
    k_dim = x_q.shape[-1]
    w_kn = w_i8.t() if weight_nk else w_i8
    n_dim = w_kn.shape[1]
    xq_2d = x_q.reshape(-1, k_dim)
    xsc_1d = x_sc.reshape(-1)
    if HAS_TORCH_NPU and x_q.device.type == "npu" and hasattr(torch_npu, "npu_quant_matmul"):
        y = torch_npu.npu_quant_matmul(
            xq_2d, w_kn, w_sc, pertoken_scale=xsc_1d, output_dtype=out_dtype
        )
        return y.view(*orig_shape, n_dim)
    y = (xq_2d.float() @ w_kn.float()) * w_sc.unsqueeze(0) * xsc_1d.unsqueeze(-1)
    return y.to(out_dtype).view(*orig_shape, n_dim)


class SpecializedQwen3MoE(nn.Module):
    """TP=1/2/4 Specialized MoE for Scenario 1 (B=1..4) supporting both BF16 and W8A8."""

    def __init__(
        self,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        ctx: DistContext,
        dtype: torch.dtype,
        decode_impl: str = "cube_gmm",
        quant: str = "bf16",
        moe_grouped_min_b: int = 4,
        moe_layout: str = "kn",
    ) -> None:
        super().__init__()
        assert moe_intermediate_size % ctx.world_size == 0
        self.hidden_size = hidden_size
        self.inter_local = moe_intermediate_size // ctx.world_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.ctx = ctx
        self.decode_impl = decode_impl
        self.quant = quant
        self.is_w8a8 = (quant == "w8a8")
        self.moe_grouped_min_b = int(moe_grouped_min_b)
        self.moe_layout = moe_layout
        self.is_nk = (moe_layout == "nk")
        self._identity_inv_perm_cache: dict[int, torch.Tensor] = {}

        # Keep tiny 0.5 MB router gate in BF16 for exact routing
        self.gate_weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=dtype, device=ctx.device),
            requires_grad=False,
        )

        w13_shape = (
            (num_experts, 2 * self.inter_local, hidden_size)
            if self.is_nk
            else (num_experts, hidden_size, 2 * self.inter_local)
        )
        w2_shape = (
            (num_experts, hidden_size, self.inter_local)
            if self.is_nk
            else (num_experts, self.inter_local, hidden_size)
        )

        if self.is_w8a8:
            self.register_buffer("w_gate_up_i8", torch.empty(w13_shape, dtype=torch.int8, device=ctx.device))
            self.register_buffer(
                "w_gate_up_scale",
                torch.empty((num_experts, 2 * self.inter_local), dtype=torch.float32, device=ctx.device),
            )
            self.register_buffer("w_down_i8", torch.empty(w2_shape, dtype=torch.int8, device=ctx.device))
            self.register_buffer(
                "w_down_scale",
                torch.empty((num_experts, hidden_size), dtype=torch.float32, device=ctx.device),
            )
        else:
            self.w_gate_up = nn.Parameter(
                torch.empty(w13_shape, dtype=dtype, device=ctx.device),
                requires_grad=False,
            )
            self.w_down = nn.Parameter(
                torch.empty(w2_shape, dtype=dtype, device=ctx.device),
                requires_grad=False,
            )

    def _route(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Scenario-1 V2 Round-5: 16-Core AIV + SyncAll FusedRouterGemvTopk replaces BOTH
        # F.linear(x, gate_weight) + FusedTopkSoftmaxRenorm (saves ~12us/layer x 48 = -0.58ms!)
        fused_gemv_topk = get_kernel("fused_router_gemv_topk")
        if (
            fused_gemv_topk is not None
            and self.norm_topk_prob
            and x_2d.device.type == "npu"
            and x_2d.dtype == torch.bfloat16
            and 1 <= x_2d.shape[0] <= 8
            and self.hidden_size <= 3072
            and self.num_experts <= 256
            and (self.num_experts % 8) == 0
        ):
            topk_weights, topk_indices = fused_gemv_topk(x_2d, self.gate_weight, self.top_k)
            return topk_weights, topk_indices

        router_logits = F.linear(x_2d, self.gate_weight)  # [T, E]
        fused_router = get_kernel("fused_topk_softmax_renorm")
        if (
            fused_router is not None
            and self.norm_topk_prob
            and x_2d.device.type == "npu"
            and router_logits.dtype == torch.bfloat16
            and x_2d.shape[0] <= 16
        ):
            topk_weights, topk_indices = fused_router(router_logits, self.top_k)
            return topk_weights, topk_indices

        routing_probs = F.softmax(router_logits.float(), dim=-1)
        topk_weights, topk_indices = torch.topk(routing_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-12)
        return topk_weights.to(x_2d.dtype), topk_indices

    def _swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        if HAS_TORCH_NPU and gate_up.device.type == "npu" and hasattr(torch_npu, "npu_swiglu"):
            return torch_npu.npu_swiglu(gate_up, dim=-1)
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _get_identity_inv_perm(self, bsz: int, device: torch.device) -> torch.Tensor:
        """Cached static [B, K] int32 identity map so IndexedCubeGemvInt8 shares FusedDequantGatherAddRmsNorm."""
        t = self._identity_inv_perm_cache.get(bsz)
        if t is None or t.device != device:
            t = torch.arange(bsz * self.top_k, dtype=torch.int32, device=device).view(bsz, self.top_k)
            self._identity_inv_perm_cache[bsz] = t
        return t

    # ---------------- BF16 Paths ----------------
    def _forward_indexed_cube_decode_bf16(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x_2d.shape[0]
        # Scenario-1 V2 (L2.2/L4.2): at B >= moe_grouped_min_b (default 4), real-weight Zipf collisions
        # (~20 unique experts vs 32 pairs -> 62% duplicate reads!) make CompactGroupedCubeGemmBf16 much faster!
        # Scenario-1 V2 Round-4: Zero-Stride [E, N, K] Pure-AIC BF16 GEMV when moe_layout='nk'!
        if self.is_nk:
            indexed_gemv_nk = get_kernel("indexed_cube_gemv_bf16_nk")
            fused_wsum = get_kernel("fused_moe_weighted_sum")
            flat_idx = topk_indices.reshape(-1)
            gate_up = indexed_gemv_nk(x_2d, self.w_gate_up, flat_idx)
            act = self._swiglu(gate_up)
            out = indexed_gemv_nk(act, self.w_down, flat_idx).view(num_tokens, self.top_k, self.hidden_size)
            if fused_wsum is not None:
                return fused_wsum(out, topk_weights)
            return (out * topk_weights.unsqueeze(-1)).sum(dim=1)

        if num_tokens >= self.moe_grouped_min_b:
            grp_op = get_kernel("fused_moe_compact_group_bf16")
            grp_gemm = get_kernel("compact_grouped_cube_gemm_bf16")
            grp_wsum = get_kernel("fused_gather_weighted_sum_bf16")
            if grp_op is not None and grp_gemm is not None and grp_wsum is not None:
                x_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(
                    x_2d, topk_indices, self.num_experts
                )
                gu = grp_gemm(x_g, self.w_gate_up, act_exp, act_st, act_cnt, num_act)
                act = self._swiglu(gu)
                dn = grp_gemm(act, self.w_down, act_exp, act_st, act_cnt, num_act)
                return grp_wsum(dn, topk_weights, inv_perm)

        indexed_gemv = get_kernel("indexed_cube_gemv")
        fused_wsum = get_kernel("fused_moe_weighted_sum")
        flat_idx = topk_indices.reshape(-1)
        gate_up = indexed_gemv(x_2d, self.w_gate_up, flat_idx)
        act = self._swiglu(gate_up)
        out = indexed_gemv(act, self.w_down, flat_idx).view(num_tokens, self.top_k, self.hidden_size)
        if fused_wsum is not None:
            return fused_wsum(out, topk_weights)
        return (out * topk_weights.unsqueeze(-1)).sum(dim=1)

    def _forward_cube_gmm_bf16(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        w13_kn = self.w_gate_up.transpose(1, 2) if self.is_nk else self.w_gate_up
        w2_kn = self.w_down.transpose(1, 2) if self.is_nk else self.w_down
        if _probe_s1_moe_permute(x_2d.device):
            idx_i32 = topk_indices.to(torch.int32)
            x_sorted, row_idx = torch_npu.npu_moe_token_permute(x_2d, idx_i32)
            flat_idx = topk_indices.reshape(-1)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            group_list = torch.zeros(self.num_experts, dtype=torch.int64, device=x_2d.device)
            group_list.scatter_add_(0, flat_idx, ones)
            gate_up = torch_npu.npu_grouped_matmul(
                [x_sorted], [w13_kn], bias=None, group_list=group_list,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            act = self._swiglu(gate_up)
            down = torch_npu.npu_grouped_matmul(
                [act], [w2_kn], bias=None, group_list=group_list,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            return torch_npu.npu_moe_token_unpermute(down, row_idx, topk_weights)

        flat_idx = topk_indices.reshape(-1)
        _, order = torch.sort(flat_idx)
        tok_ids = torch.div(order, self.top_k, rounding_mode="floor")
        x_sorted = x_2d.index_select(0, tok_ids)
        ones = torch.ones_like(flat_idx, dtype=torch.int64)
        group_list = torch.zeros(self.num_experts, dtype=torch.int64, device=x_2d.device)
        group_list.scatter_add_(0, flat_idx, ones)

        gate_up = torch_npu.npu_grouped_matmul(
            [x_sorted], [w13_kn], bias=None, group_list=group_list,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        act = self._swiglu(gate_up)
        down = torch_npu.npu_grouped_matmul(
            [act], [w2_kn], bias=None, group_list=group_list,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        w_sorted = topk_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
        out = torch.zeros_like(x_2d)
        out.index_add_(0, tok_ids, (down * w_sorted).to(x_2d.dtype))
        return out

    def _forward_compact_bmm_bf16(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x_2d.shape[0]
        flat_idx = topk_indices.reshape(-1)
        w13 = self.w_gate_up.index_select(0, flat_idx)
        w2 = self.w_down.index_select(0, flat_idx)
        if self.is_nk:
            w13 = w13.transpose(1, 2)
            w2 = w2.transpose(1, 2)
        x_bmm = x_2d.unsqueeze(1).expand(num_tokens, self.top_k, self.hidden_size).reshape(num_tokens * self.top_k, 1, self.hidden_size)
        gate_up = torch.bmm(x_bmm, w13)
        act = self._swiglu(gate_up)
        out = torch.bmm(act, w2).view(num_tokens, self.top_k, self.hidden_size)
        return (out * topk_weights.unsqueeze(-1)).sum(dim=1)

    def _forward_grouped_prefill_bf16(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        num_tokens = x_2d.shape[0]
        final_out = torch.zeros_like(x_2d)
        flat_idx = topk_indices.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        tok_ids = torch.arange(num_tokens, device=x_2d.device).repeat_interleave(self.top_k)
        sorted_exp, order = torch.sort(flat_idx)
        sorted_tok = tok_ids[order]
        sorted_w = flat_w[order]
        unique_exps, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
        offset = 0
        for exp_id, cnt in zip(unique_exps.tolist(), counts.tolist()):
            t_slice = sorted_tok[offset : offset + cnt]
            w_slice = sorted_w[offset : offset + cnt].unsqueeze(-1)
            x_e = x_2d.index_select(0, t_slice)
            w13_e = self.w_gate_up[exp_id].t() if self.is_nk else self.w_gate_up[exp_id]
            w2_e = self.w_down[exp_id].t() if self.is_nk else self.w_down[exp_id]
            gate_up = torch.matmul(x_e, w13_e)
            act = self._swiglu(gate_up)
            y_e = torch.matmul(act, w2_e)
            final_out.index_add_(0, t_slice, (y_e * w_slice).to(final_out.dtype))
            offset += cnt
        return final_out

    # ---------------- W8A8 Paths ----------------
    def _run_w8a8_down_int32(
        self,
        x_2d: torch.Tensor,
        topk_indices: torch.Tensor,
        x_q: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run W8A8 MoE up through INT32 Down-projection, returning (dn_i32 [P,H], act_sc [P], inv_perm [B,K])."""
        num_tokens = x_2d.shape[0]
        if x_q is None or x_sc is None:
            x_q, x_sc = dynamic_quant_per_token(x_2d)

        deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")

        # Scenario-1 V2 (L2.2/L4.2): at B >= moe_grouped_min_b, switch to CompactGroupedCubeGemmInt8(Nk)
        # so real-weight expert collisions cut HBM traffic by up to 38%!
        if num_tokens >= self.moe_grouped_min_b:
            grp_op = get_kernel("fused_moe_compact_group_int8")
            grp_gemm = get_kernel("compact_grouped_cube_gemm_int8_nk" if self.is_nk else "compact_grouped_cube_gemm_int8")
            if grp_op is not None and grp_gemm is not None and deq_swi_q is not None:
                x_g, xsc_g, exp_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(
                    x_q, x_sc, topk_indices, self.num_experts
                )
                gu_i32 = grp_gemm(x_g, self.w_gate_up_i8, act_exp, act_st, act_cnt, num_act)
                act_i8, act_sc = deq_swi_q(gu_i32, xsc_g, self.w_gate_up_scale, exp_g)
                dn_i32 = grp_gemm(act_i8, self.w_down_i8, act_exp, act_st, act_cnt, num_act)
                return dn_i32, act_sc, inv_perm

        gemv_i8 = get_kernel("indexed_cube_gemv_int8_nk" if self.is_nk else "indexed_cube_gemv_int8")
        flat_idx = topk_indices.reshape(-1)
        gu_i32 = gemv_i8(x_q, self.w_gate_up_i8, flat_idx)  # [P, 2*I] int32
        act_i8, act_sc = deq_swi_q(gu_i32, x_sc, self.w_gate_up_scale, flat_idx)  # [P, I] int8, [P] fp32
        dn_i32 = gemv_i8(act_i8, self.w_down_i8, flat_idx)  # [P, H] int32
        inv_perm = self._get_identity_inv_perm(num_tokens, x_2d.device)
        return dn_i32, act_sc, inv_perm

    def _forward_indexed_cube_decode_w8a8(
        self,
        x_2d: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        x_q: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage-3 + Scenario-1 V2 W8A8 Zero-Copy Pure-AIC INT8 Cube + Fused AIV Dequant Epilogues."""
        num_tokens = x_2d.shape[0]
        dn_i32, act_sc, inv_perm = self._run_w8a8_down_int32(x_2d, topk_indices, x_q=x_q, x_sc=x_sc)
        if num_tokens >= self.moe_grouped_min_b and get_kernel("fused_dequant_gather_weighted_sum") is not None:
            return get_kernel("fused_dequant_gather_weighted_sum")(
                dn_i32, act_sc, self.w_down_scale, topk_indices, topk_weights, inv_perm
            )
        deq_wsum = get_kernel("fused_dequant_weighted_sum")
        return deq_wsum(
            dn_i32.view(num_tokens, self.top_k, self.hidden_size),
            act_sc.view(num_tokens, self.top_k),
            self.w_down_scale,
            topk_indices,
            topk_weights,
        )

    def forward_decode_w8a8_fused_cross_layer(
        self,
        x_2d: torch.Tensor,
        residual_2d: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        x_q: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scenario-1 V2 Cross-Layer Fused MoE (TP=1 W8A8):
        Fuses Layer[L].MoE_Down_Dequant_WeightedSum + Layer[L+1].ResidualAdd + InputRMSNorm + DynQuant!
        Returns: (next_normed_bf16 [B,H], new_residual_bf16 [B,H], next_normed_q [B,H], next_normed_scale [B]).
        """
        assert self.is_w8a8 and self.ctx.world_size == 1
        topk_weights, topk_indices = self._route(x_2d)
        fused_tail = get_kernel("fused_dequant_gather_add_rms_norm")
        gemv_name = "indexed_cube_gemv_int8_nk" if self.is_nk else "indexed_cube_gemv_int8"
        if (
            fused_tail is not None
            and x_2d.device.type == "npu"
            and x_2d.dtype == torch.bfloat16
            and abs(eps - 1e-6) < 1e-9
            and self.hidden_size <= 3072
            and get_kernel(gemv_name) is not None
            and get_kernel("fused_dequant_swiglu_dyn_quant") is not None
        ):
            dn_i32, act_sc, inv_perm = self._run_w8a8_down_int32(x_2d, topk_indices, x_q=x_q, x_sc=x_sc)
            next_normed, new_res, next_q, next_sc = fused_tail(
                dn_i32,
                act_sc,
                self.w_down_scale,
                topk_indices,
                topk_weights,
                inv_perm,
                residual_2d,
                next_norm_weight,
            )
            return next_normed, new_res, next_q, next_sc

        # Exact fallback (used on CPU unit tests or when custom kernel is not built yet)
        if x_2d.device.type == "npu" and get_kernel(gemv_name) is not None:
            moe_out = self._forward_indexed_cube_decode_w8a8(
                x_2d, topk_weights, topk_indices, x_q=x_q, x_sc=x_sc
            )
        else:
            moe_out = self._forward_cpu_ref_w8a8(x_2d, topk_weights, topk_indices)
        new_res_f32 = moe_out.float() + residual_2d.float()
        new_res = new_res_f32.to(x_2d.dtype)
        inv_rms = torch.rsqrt(new_res_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        norm_f32 = new_res_f32 * inv_rms * next_norm_weight.float()
        next_normed = norm_f32.to(x_2d.dtype)
        next_sc = (norm_f32.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
        next_q = torch.round(norm_f32 / next_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        return next_normed, new_res, next_q, next_sc

    def _forward_cube_gmm_w8a8(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """W8A8 Prefill path via CANN npu_moe_token_permute + npu_grouped_matmul + unpermute."""
        w13_kn = self.w_gate_up_i8.transpose(1, 2) if self.is_nk else self.w_gate_up_i8
        w2_kn = self.w_down_i8.transpose(1, 2) if self.is_nk else self.w_down_i8
        if _probe_s1_moe_permute(x_2d.device):
            idx_i32 = topk_indices.to(torch.int32)
            x_sorted, row_idx = torch_npu.npu_moe_token_permute(x_2d, idx_i32)
            xq_sorted, xsc_sorted = dynamic_quant_per_token(x_sorted)
            flat_idx = topk_indices.reshape(-1)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            group_list = torch.zeros(self.num_experts, dtype=torch.int64, device=x_2d.device)
            group_list.scatter_add_(0, flat_idx, ones)

            gate_up = torch_npu.npu_grouped_matmul(
                [xq_sorted], [w13_kn], bias=None,
                scale=[self.w_gate_up_scale.to(x_2d.dtype)], per_token_scale=[xsc_sorted],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=x_2d.dtype,
            )[0]
            act = self._swiglu(gate_up)
            act_q, act_sc = dynamic_quant_per_token(act)
            down = torch_npu.npu_grouped_matmul(
                [act_q], [w2_kn], bias=None,
                scale=[self.w_down_scale.to(x_2d.dtype)], per_token_scale=[act_sc],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=x_2d.dtype,
            )[0]
            return torch_npu.npu_moe_token_unpermute(down, row_idx, topk_weights)

        x_q, x_sc = dynamic_quant_per_token(x_2d)
        flat_idx = topk_indices.reshape(-1)
        _, order = torch.sort(flat_idx)
        tok_ids = torch.div(order, self.top_k, rounding_mode="floor")
        xq_sorted = x_q.index_select(0, tok_ids)
        xsc_sorted = x_sc.index_select(0, tok_ids)
        ones = torch.ones_like(flat_idx, dtype=torch.int64)
        group_list = torch.zeros(self.num_experts, dtype=torch.int64, device=x_2d.device)
        group_list.scatter_add_(0, flat_idx, ones)

        gate_up = torch_npu.npu_grouped_matmul(
            [xq_sorted], [w13_kn], bias=None,
            scale=[self.w_gate_up_scale.to(x_2d.dtype)], per_token_scale=[xsc_sorted],
            group_list=group_list, split_item=2, group_type=0, group_list_type=1,
            output_dtype=x_2d.dtype,
        )[0]
        act = self._swiglu(gate_up)
        act_q, act_sc = dynamic_quant_per_token(act)
        down = torch_npu.npu_grouped_matmul(
            [act_q], [w2_kn], bias=None,
            scale=[self.w_down_scale.to(x_2d.dtype)], per_token_scale=[act_sc],
            group_list=group_list, split_item=2, group_type=0, group_list_type=1,
            output_dtype=x_2d.dtype,
        )[0]
        w_sorted = topk_weights.reshape(-1).index_select(0, order).unsqueeze(-1)
        out = torch.zeros_like(x_2d)
        out.index_add_(0, tok_ids, (down * w_sorted).to(x_2d.dtype))
        return out

    def _forward_cpu_ref_w8a8(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """Exact CPU W8A8 reference for unit testing."""
        x_q, x_sc = dynamic_quant_per_token(x_2d)
        num_tokens = x_2d.shape[0]
        out = torch.zeros_like(x_2d)
        for b in range(num_tokens):
            acc = torch.zeros(self.hidden_size, dtype=torch.float32, device=x_2d.device)
            for k in range(self.top_k):
                e = int(topk_indices[b, k].item())
                w13_e = self.w_gate_up_i8[e].t().float() if self.is_nk else self.w_gate_up_i8[e].float()
                w2_e = self.w_down_i8[e].t().float() if self.is_nk else self.w_down_i8[e].float()
                gu = (x_q[b : b + 1].float() @ w13_e) * self.w_gate_up_scale[e] * x_sc[b]
                act = self._swiglu(gu)
                aq, asc = dynamic_quant_per_token(act)
                dn = (aq.float() @ w2_e) * self.w_down_scale[e] * asc[0]
                acc += dn.squeeze(0) * topk_weights[b, k].float()
            out[b] = acc.to(x_2d.dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        is_decode: bool = False,
        pre_quant_xq: torch.Tensor | None = None,
        pre_quant_xsc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size)
        topk_weights, topk_indices = self._route(x_2d)

        if self.is_w8a8:
            gemv_i8_name = "indexed_cube_gemv_int8_nk" if self.is_nk else "indexed_cube_gemv_int8"
            if (is_decode or x_2d.shape[0] <= 16) and x_2d.device.type == "npu":
                if (
                    get_kernel(gemv_i8_name) is not None
                    and get_kernel("fused_dequant_swiglu_dyn_quant") is not None
                    and get_kernel("fused_dequant_weighted_sum") is not None
                ):
                    out = self._forward_indexed_cube_decode_w8a8(
                        x_2d, topk_weights, topk_indices, x_q=pre_quant_xq, x_sc=pre_quant_xsc
                    )
                else:
                    out = self._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
            elif HAS_TORCH_NPU and x_2d.device.type == "npu":
                out = self._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
            else:
                out = self._forward_cpu_ref_w8a8(x_2d, topk_weights, topk_indices)
        else:
            gemv_bf_name = "indexed_cube_gemv_bf16_nk" if self.is_nk else "indexed_cube_gemv"
            if is_decode or x_2d.shape[0] <= 16:
                if (
                    get_kernel(gemv_bf_name) is not None
                    and x_2d.device.type == "npu"
                    and x_2d.dtype == torch.bfloat16
                ):
                    out = self._forward_indexed_cube_decode_bf16(x_2d, topk_weights, topk_indices)
                else:
                    out = self._forward_compact_bmm_bf16(x_2d, topk_weights, topk_indices)
            else:
                if HAS_TORCH_NPU and x_2d.device.type == "npu" and hasattr(torch_npu, "npu_grouped_matmul"):
                    out = self._forward_cube_gmm_bf16(x_2d, topk_weights, topk_indices)
                else:
                    out = self._forward_grouped_prefill_bf16(x_2d, topk_weights, topk_indices)

        out = all_reduce_sum(out, self.ctx)
        return out.view(orig_shape)
