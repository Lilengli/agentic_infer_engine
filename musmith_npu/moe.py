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
) -> torch.Tensor:
    """W8A8 Linear: x_q [..., K] int8, x_sc [...] fp32, w_i8 [K, N] int8, w_sc [N] fp32 -> [..., N] out_dtype."""
    orig_shape = x_q.shape[:-1]
    k_dim = x_q.shape[-1]
    n_dim = w_i8.shape[1]
    xq_2d = x_q.reshape(-1, k_dim)
    xsc_1d = x_sc.reshape(-1)
    if HAS_TORCH_NPU and x_q.device.type == "npu" and hasattr(torch_npu, "npu_quant_matmul"):
        y = torch_npu.npu_quant_matmul(
            xq_2d, w_i8, w_sc, pertoken_scale=xsc_1d, output_dtype=out_dtype
        )
        return y.view(*orig_shape, n_dim)
    y = (xq_2d.float() @ w_i8.float()) * w_sc.unsqueeze(0) * xsc_1d.unsqueeze(-1)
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

        # Keep tiny 0.5 MB router gate in BF16 for exact routing
        self.gate_weight = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=dtype, device=ctx.device),
            requires_grad=False,
        )

        if self.is_w8a8:
            self.register_buffer(
                "w_gate_up_i8",
                torch.empty((num_experts, hidden_size, 2 * self.inter_local), dtype=torch.int8, device=ctx.device),
            )
            self.register_buffer(
                "w_gate_up_scale",
                torch.empty((num_experts, 2 * self.inter_local), dtype=torch.float32, device=ctx.device),
            )
            self.register_buffer(
                "w_down_i8",
                torch.empty((num_experts, self.inter_local, hidden_size), dtype=torch.int8, device=ctx.device),
            )
            self.register_buffer(
                "w_down_scale",
                torch.empty((num_experts, hidden_size), dtype=torch.float32, device=ctx.device),
            )
        else:
            self.w_gate_up = nn.Parameter(
                torch.empty((num_experts, hidden_size, 2 * self.inter_local), dtype=dtype, device=ctx.device),
                requires_grad=False,
            )
            self.w_down = nn.Parameter(
                torch.empty((num_experts, self.inter_local, hidden_size), dtype=dtype, device=ctx.device),
                requires_grad=False,
            )

    def _route(self, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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

    # ---------------- BF16 Paths ----------------
    def _forward_indexed_cube_decode_bf16(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        indexed_gemv = get_kernel("indexed_cube_gemv")
        fused_wsum = get_kernel("fused_moe_weighted_sum")
        num_tokens = x_2d.shape[0]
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
        flat_idx = topk_indices.reshape(-1)
        _, order = torch.sort(flat_idx)
        tok_ids = torch.div(order, self.top_k, rounding_mode="floor")
        x_sorted = x_2d.index_select(0, tok_ids)
        ones = torch.ones_like(flat_idx, dtype=torch.int64)
        group_list = torch.zeros(self.num_experts, dtype=torch.int64, device=x_2d.device)
        group_list.scatter_add_(0, flat_idx, ones)

        gate_up = torch_npu.npu_grouped_matmul(
            [x_sorted], [self.w_gate_up], bias=None, group_list=group_list,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        act = self._swiglu(gate_up)
        down = torch_npu.npu_grouped_matmul(
            [act], [self.w_down], bias=None, group_list=group_list,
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
            gate_up = torch.matmul(x_e, self.w_gate_up[exp_id])
            act = self._swiglu(gate_up)
            y_e = torch.matmul(act, self.w_down[exp_id])
            final_out.index_add_(0, t_slice, (y_e * w_slice).to(final_out.dtype))
            offset += cnt
        return final_out

    # ---------------- W8A8 Paths ----------------
    def _forward_indexed_cube_decode_w8a8(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """Stage-3 W8A8 Zero-Copy Pure-AIC INT8 Cube + Fused AIV Dequant Epilogues (B=1..4, ACLGraph-safe)."""
        gemv_i8 = get_kernel("indexed_cube_gemv_int8")
        deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
        deq_wsum = get_kernel("fused_dequant_weighted_sum")
        num_tokens = x_2d.shape[0]
        flat_idx = topk_indices.reshape(-1)

        x_q, x_sc = dynamic_quant_per_token(x_2d)  # [B, H] int8, [B] fp32
        gu_i32 = gemv_i8(x_q, self.w_gate_up_i8, flat_idx)  # [B*K, 2*I] int32
        act_i8, act_sc = deq_swi_q(gu_i32, x_sc, self.w_gate_up_scale, flat_idx)  # [B*K, I] int8, [B*K] fp32
        dn_i32 = gemv_i8(act_i8, self.w_down_i8, flat_idx).view(num_tokens, self.top_k, self.hidden_size)
        return deq_wsum(dn_i32, act_sc.view(num_tokens, self.top_k), self.w_down_scale, topk_indices, topk_weights)

    def _forward_cube_gmm_w8a8(
        self, x_2d: torch.Tensor, topk_weights: torch.Tensor, topk_indices: torch.Tensor
    ) -> torch.Tensor:
        """W8A8 Prefill path via CANN npu_grouped_matmul."""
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
            [xq_sorted], [self.w_gate_up_i8], bias=None,
            scale=[self.w_gate_up_scale.to(x_2d.dtype)], per_token_scale=[xsc_sorted],
            group_list=group_list, split_item=2, group_type=0, group_list_type=1,
            output_dtype=x_2d.dtype,
        )[0]
        act = self._swiglu(gate_up)
        act_q, act_sc = dynamic_quant_per_token(act)
        down = torch_npu.npu_grouped_matmul(
            [act_q], [self.w_down_i8], bias=None,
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
                gu = (x_q[b : b + 1].float() @ self.w_gate_up_i8[e].float()) * self.w_gate_up_scale[e] * x_sc[b]
                act = self._swiglu(gu)
                aq, asc = dynamic_quant_per_token(act)
                dn = (aq.float() @ self.w_down_i8[e].float()) * self.w_down_scale[e] * asc[0]
                acc += dn.squeeze(0) * topk_weights[b, k].float()
            out[b] = acc.to(x_2d.dtype)
        return out

    def forward(self, x: torch.Tensor, is_decode: bool = False) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size)
        topk_weights, topk_indices = self._route(x_2d)

        if self.is_w8a8:
            if (is_decode or x_2d.shape[0] <= 16) and x_2d.device.type == "npu":
                if (
                    get_kernel("indexed_cube_gemv_int8") is not None
                    and get_kernel("fused_dequant_swiglu_dyn_quant") is not None
                    and get_kernel("fused_dequant_weighted_sum") is not None
                ):
                    out = self._forward_indexed_cube_decode_w8a8(x_2d, topk_weights, topk_indices)
                else:
                    out = self._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
            elif HAS_TORCH_NPU and x_2d.device.type == "npu":
                out = self._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
            else:
                out = self._forward_cpu_ref_w8a8(x_2d, topk_weights, topk_indices)
        else:
            if is_decode or x_2d.shape[0] <= 16:
                if (
                    get_kernel("indexed_cube_gemv") is not None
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
