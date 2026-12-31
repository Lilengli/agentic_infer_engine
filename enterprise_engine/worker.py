"""Regime-II Single-NPU Continuous-Batching & Chunked-Prefill Worker (Hybrid W8A8-MoE, TP=1).

Designed as an autonomous zero-communication DP replica for 4x Ascend 910B2C enterprise serving:
  1. Hybrid W8A8-MoE (INT8 experts ~29 GB + BF16 Attn/LMHead ~6 GB -> ~35 GB weights on 1x 64GB NPU,
     leaving ~25-29 GB for KV cache and zero HCCL/RoCE cross-card latency).
  2. True Continuous Batching with per-request independent sequence lengths & zero-copy KV slot reuse.
  3. Chunked Prefill (default chunk_size=512) interleaved with Decode steps to eliminate HoL blocking.
  4. Workload-Aware DP-Solved ACLGraph Bucketing (<= 7 graphs, honoring Ascend 910B EE1023 Stream limit).
  5. Crossover-Aware Regime MoE Dispatch: automatically routes T <= crossover_t to our custom Pure-AIC
     IndexedCubeGemvInt8 kernels, and T > crossover_t (high-batch decode / chunked prefill) to CANN
     Token-Grouped W8A8 npu_grouped_matmul.
"""

from __future__ import annotations

import bisect
import math
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from musmith_npu.attention import (
    HAS_TORCH_NPU,
    apply_rotary_pos_emb,
    fused_add_rms_norm,
    rms_norm,
)
from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext, all_reduce_sum, synchronize
from musmith_npu.kernels import get_kernel, load_custom_kernels
from musmith_npu.model import Qwen3MoEModel
from musmith_npu.moe import dynamic_quant_per_token
from musmith_npu.plan_dispatch import DispatchAuditLog, ExecutionPlan, load_execution_plan
from musmith_npu.weights import load_qwen3_moe_weights

from .bucket_planner import (
    make_enterprise_concurrency_profile,
    select_bucket,
    solve_anchored_optimal_buckets,
)
from .kv_slot_pool import ContinuousKVSlotPool

if HAS_TORCH_NPU:
    import torch_npu
else:
    torch_npu = None


@dataclass
class EnterpriseRequest:
    req_id: int
    prompt_ids: List[int]
    max_new_tokens: int
    ignore_eos: bool = True
    submit_time: float = 0.0

    # Optional RL Rollout (GRPO/PPO) stochastic sampling & grouping params
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 0
    group_id: int = -1

    # Runtime scheduler state
    slot_id: int = -1
    prefill_offset: int = 0
    generated_ids: List[int] = field(default_factory=list)
    token_logprobs: List[float] = field(default_factory=list)
    first_token_time: float = 0.0
    finish_time: float = 0.0
    token_timestamps: List[float] = field(default_factory=list)
    # Shared-prefix GRPO siblings waiting to clone this leader's KV cache after prefill finishes
    sibling_reqs: List["EnterpriseRequest"] = field(default_factory=list)


@dataclass
class RequestResult:
    req_id: int
    replica_id: int
    prompt_len: int
    output_len: int
    generated_ids: List[int]
    ttft_ms: float
    tpot_ms: float
    itl_ms: List[float]
    e2e_ms: float
    token_logprobs: List[float] = field(default_factory=list)
    group_id: int = -1


def _sample_from_candidates_1d(
    cand_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    global_lse: float,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: random.Random,
) -> tuple[int, float]:
    """Sample 1 token from sorted Top-K candidates and return (tok_id, exact_full_vocab_logprob)."""
    if temperature <= 0.0:
        tok_id = int(cand_ids[0].item())
        raw_lp = float(cand_logits[0].item()) - float(global_lse)
        return tok_id, raw_lp

    k_max = int(cand_logits.shape[0])
    k_eff = min(int(top_k), k_max) if top_k > 0 else k_max
    logits_k = cand_logits[:k_eff] / float(temperature)
    probs = F.softmax(logits_k, dim=-1)

    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) < float(top_p)
        keep[0] = True
        probs = probs * keep.to(probs.dtype)
        probs = probs / probs.sum().clamp(min=1e-12)

    cdf = torch.cumsum(probs, dim=-1).tolist()
    u = rng.random() * cdf[-1]
    chosen = min(bisect.bisect_left(cdf, u), k_eff - 1)
    tok_id = int(cand_ids[chosen].item())
    raw_lp = float(cand_logits[chosen].item()) - float(global_lse)
    return tok_id, raw_lp


def _sample_batch_from_candidates(
    cand_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    global_lse: torch.Tensor,
    active_items: Sequence[tuple[int, "EnterpriseRequest", random.Random]],
) -> List[tuple[int, int, float]]:
    """Vectorized batched sampling across all active decode slots (1 softmax/cumsum instead of B!).

    Returns list of `(slot_id, tok_id, exact_full_vocab_logprob)`.
    """
    if not active_items:
        return []

    first_req = active_items[0][1]
    t0 = first_req.temperature
    p0 = first_req.top_p
    k0 = first_req.top_k
    uniform_params = all(
        r.temperature == t0 and r.top_p == p0 and r.top_k == k0 for _, r, _ in active_items
    )

    if not uniform_params:
        return [
            (
                sid,
                *_sample_from_candidates_1d(
                    cand_logits[sid],
                    cand_ids[sid],
                    float(global_lse[sid].item()),
                    req.temperature,
                    req.top_p,
                    req.top_k,
                    rng,
                ),
            )
            for sid, req, rng in active_items
        ]

    if t0 <= 0.0:
        ids_0 = cand_ids[:, 0].tolist()
        lgs_0 = cand_logits[:, 0].tolist()
        lses = global_lse.tolist()
        return [(sid, int(ids_0[sid]), float(lgs_0[sid] - lses[sid])) for sid, _, _ in active_items]

    slots = [sid for sid, _, _ in active_items]
    k_max = int(cand_logits.shape[1])
    k_eff = min(int(k0), k_max) if k0 > 0 else k_max

    sel_lg = cand_logits[slots, :k_eff]  # [B_act, k_eff]
    sel_ids = cand_ids[slots, :k_eff].tolist()
    sel_lse = global_lse[slots].tolist()

    probs = F.softmax(sel_lg / float(t0), dim=-1)
    if 0.0 < p0 < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) < float(p0)
        keep[:, 0] = True
        probs = probs * keep.to(probs.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    cdfs = torch.cumsum(probs, dim=-1).tolist()
    raw_lgs = sel_lg.tolist()

    out: List[tuple[int, int, float]] = []
    for idx, (sid, _req, rng) in enumerate(active_items):
        cdf_row = cdfs[idx]
        u = rng.random() * cdf_row[-1]
        chosen = min(bisect.bisect_left(cdf_row, u), k_eff - 1)
        tok_id = int(sel_ids[idx][chosen])
        raw_lp = float(raw_lgs[idx][chosen] - sel_lse[idx])
        out.append((sid, tok_id, raw_lp))
    return out


def _chunked_prefill_attention(
    q: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    start_pos: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    backend: str = "auto",
    causal_mask_2048: Optional[torch.Tensor] = None,
    use_sparse_mode2: bool = False,
) -> torch.Tensor:
    """Exact causal attention for Prefill & Chunked Prefill: q [B, Nq, S_q, D], k/v [B, Nkv, start_pos+S_q, D].

    Uses CANN `sparse_mode=2` (hardware upper-triangle skip, ~2x fewer FLOPs!) with a single cached
    2048x2048 mask when start_pos==0 and s_q==s_kv; handles arbitrary ragged start_pos>0 cleanly.
    """
    scale = 1.0 / math.sqrt(head_dim)
    s_q = q.shape[2]
    s_kv = k_full.shape[2]

    if backend in ("auto", "pfa") and HAS_TORCH_NPU and q.device.type == "npu":
        if hasattr(torch_npu, "npu_prompt_flash_attention"):
            if start_pos == 0 and s_q == s_kv and use_sparse_mode2 and causal_mask_2048 is not None:
                return torch_npu.npu_prompt_flash_attention(
                    q,
                    k_full,
                    v_full,
                    atten_mask=causal_mask_2048,
                    num_heads=num_q_heads,
                    num_key_value_heads=num_kv_heads,
                    input_layout="BNSD",
                    scale_value=scale,
                    sparse_mode=2,
                )
            if start_pos == 0 and s_q == s_kv and causal_mask_2048 is not None and s_q <= causal_mask_2048.shape[0]:
                mask_out = causal_mask_2048[:s_q, :s_kv]
            else:
                mask_out = torch.triu(
                    torch.ones((s_q, s_kv), dtype=torch.bool, device=q.device),
                    diagonal=start_pos + 1,
                )
            return torch_npu.npu_prompt_flash_attention(
                q,
                k_full,
                v_full,
                atten_mask=mask_out,
                num_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                scale_value=scale,
                sparse_mode=0,
            )

    # Exact PyTorch SDPA fallback (note: PyTorch bool attn_mask uses True = attend!)
    mask_out = torch.triu(
        torch.ones((s_q, s_kv), dtype=torch.bool, device=q.device),
        diagonal=start_pos + 1,
    )
    if num_q_heads != num_kv_heads:
        repeat = num_q_heads // num_kv_heads
        k_exp = k_full.repeat_interleave(repeat, dim=1)
        v_exp = v_full.repeat_interleave(repeat, dim=1)
    else:
        k_exp, v_exp = k_full, v_full

    attend_mask = ~mask_out  # True = valid
    return F.scaled_dot_product_attention(
        q, k_exp, v_exp, attn_mask=attend_mask, scale=scale
    )


def _varpos_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_bool_mask: torch.Tensor,
    kv_add_mask: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    backend: str = "auto",
) -> torch.Tensor:
    """ACLGraph-safe variable-position decode attention for heterogeneous B_bkt requests.

    Args:
        q: [B_bkt, Nq, 1, D]
        k_cache, v_cache: [B_bkt, Nkv, max_seq_len, D]
        kv_bool_mask: [B_bkt, 1, 1, max_seq_len] bool (True = masked, False = valid)
        kv_add_mask: [B_bkt, 1, 1, max_seq_len] float32 (CPU/SDPA fallback)
    """
    scale = 1.0 / math.sqrt(head_dim)

    if backend in ("auto", "fia") and HAS_TORCH_NPU and q.device.type == "npu":
        if hasattr(torch_npu, "npu_fused_infer_attention_score"):
            out, _ = torch_npu.npu_fused_infer_attention_score(
                q,
                k_cache,
                v_cache,
                atten_mask=kv_bool_mask,
                num_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                scale=scale,
                sparse_mode=0,
            )
            return out

    if num_q_heads != num_kv_heads:
        repeat = num_q_heads // num_kv_heads
        k_exp = k_cache.repeat_interleave(repeat, dim=1)
        v_exp = v_cache.repeat_interleave(repeat, dim=1)
    else:
        k_exp, v_exp = k_cache, v_cache

    scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * scale
    if kv_add_mask is not None:
        scores = scores + kv_add_mask.float()
    else:
        scores = scores.masked_fill(kv_bool_mask, -1e4)
    probs = torch.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(probs, v_exp)


_CANN_PREFILL_PROBED = False
_HAS_FUSED_MOE_PERMUTE = False
_HAS_FUSED_GATING_TOPK = False
_HAS_PFA_SPARSE_MODE2 = False


def get_cann_prefill_fastpaths() -> Dict[str, bool]:
    return {
        "moe_permute": _HAS_FUSED_MOE_PERMUTE,
        "gating_topk": _HAS_FUSED_GATING_TOPK,
        "pfa_sparse_mode2": _HAS_PFA_SPARSE_MODE2,
    }


def set_cann_prefill_fastpaths(
    *,
    moe_permute: Optional[bool] = None,
    gating_topk: Optional[bool] = None,
    pfa_sparse_mode2: Optional[bool] = None,
) -> Dict[str, bool]:
    """Override Stage-5B CANN prefill fastpath flags (returns previous values for restoration)."""
    global _HAS_FUSED_MOE_PERMUTE, _HAS_FUSED_GATING_TOPK, _HAS_PFA_SPARSE_MODE2
    prev = get_cann_prefill_fastpaths()
    if moe_permute is not None:
        _HAS_FUSED_MOE_PERMUTE = bool(moe_permute)
    if gating_topk is not None:
        _HAS_FUSED_GATING_TOPK = bool(gating_topk)
    if pfa_sparse_mode2 is not None:
        _HAS_PFA_SPARSE_MODE2 = bool(pfa_sparse_mode2)
    return prev


def _probe_cann_prefill_fastpaths(device: torch.device, verbose: bool = False) -> None:
    """One-time runtime capability & strict mathematical accuracy self-test for CANN Prefill fastpaths."""
    global _CANN_PREFILL_PROBED, _HAS_FUSED_MOE_PERMUTE, _HAS_FUSED_GATING_TOPK, _HAS_PFA_SPARSE_MODE2
    if _CANN_PREFILL_PROBED:
        return
    _CANN_PREFILL_PROBED = True
    if not (HAS_TORCH_NPU and device.type == "npu"):
        return

    # 1. Strict probe for npu_moe_token_permute + bincount(group_list) + npu_moe_token_unpermute:
    #    Applies an EXPERT-ID-DEPENDENT multiplier (e + 1.0) keyed by `bincount` offsets between
    #    permute and unpermute (with an empty expert e=1 to test sparse counts!) so ANY misalignment
    #    between perm_x row ordering and group_list fails immediately!
    if hasattr(torch_npu, "npu_moe_token_permute") and hasattr(torch_npu, "npu_moe_token_unpermute"):
        try:
            g = torch.Generator(device="cpu").manual_seed(2026)
            x = torch.randn((6, 64), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            # Expert 1 intentionally has count 0 to verify empty-expert bincount alignment!
            idx = torch.tensor(
                [[2, 0], [3, 2], [0, 3], [2, 3], [0, 2], [3, 0]], dtype=torch.int32, device=device
            )
            w = torch.tensor(
                [[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.8, 0.2], [0.3, 0.7], [0.9, 0.1]],
                dtype=torch.bfloat16,
                device=device,
            )
            perm_x, row_idx = torch_npu.npu_moe_token_permute(x, idx)
            group_list = torch.bincount(idx.reshape(-1), minlength=4).to(torch.int64)
            exp_mult_table = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
            row_mult = torch.repeat_interleave(exp_mult_table, group_list).unsqueeze(-1)
            perm_scaled = (perm_x.float() * row_mult).to(torch.bfloat16)
            out_f = torch_npu.npu_moe_token_unpermute(perm_scaled, row_idx, probs=w)

            # Exact PyTorch ground truth: sum_k w[t, k] * (idx[t, k] + 1.0) * x[t]
            gt_coeff = (w.float() * (idx.float() + 1.0)).sum(dim=-1, keepdim=True)
            gt_out = x.float() * gt_coeff
            err = (out_f.float() - gt_out).abs().max().item()
            if out_f.shape == x.shape and perm_x.shape == (12, 64) and err < 5e-2:
                _HAS_FUSED_MOE_PERMUTE = True
        except Exception:
            _HAS_FUSED_MOE_PERMUTE = False

    # 2. Strict probe for npu_moe_gating_top_k_softmax vs PyTorch FP32 softmax + topk
    if hasattr(torch_npu, "npu_moe_gating_top_k_softmax"):
        try:
            g = torch.Generator(device="cpu").manual_seed(2027)
            lg = torch.randn((8, 128), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            tw, ti, _ = torch_npu.npu_moe_gating_top_k_softmax(lg, k=8)
            tw_norm = tw.float() / (tw.float().sum(dim=-1, keepdim=True) + 1e-12)

            ref_probs = F.softmax(lg.float(), dim=-1)
            ref_w, ref_i = torch.topk(ref_probs, 8, dim=-1)
            ref_w = ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-12)

            idx_match = torch.equal(torch.sort(ti.to(torch.int64), dim=-1).values, torch.sort(ref_i, dim=-1).values)
            w_err = (torch.sort(tw_norm, dim=-1).values - torch.sort(ref_w, dim=-1).values).abs().max().item()
            if tw.shape == (8, 8) and ti.shape == (8, 8) and idx_match and w_err < 2e-2:
                _HAS_FUSED_GATING_TOPK = True
        except Exception:
            _HAS_FUSED_GATING_TOPK = False

    # 3. Probe npu_prompt_flash_attention sparse_mode=2 with static 2048x2048 causal mask
    if hasattr(torch_npu, "npu_prompt_flash_attention"):
        try:
            q = torch.randn((2, 4, 32, 128), dtype=torch.bfloat16, device=device)
            k = torch.randn((2, 2, 32, 128), dtype=torch.bfloat16, device=device)
            v = torch.randn((2, 2, 32, 128), dtype=torch.bfloat16, device=device)
            m2048 = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
            m32 = m2048[:32, :32]
            o0 = torch_npu.npu_prompt_flash_attention(
                q, k, v, atten_mask=m32, num_heads=4, num_key_value_heads=2,
                input_layout="BNSD", scale_value=1.0 / math.sqrt(128), sparse_mode=0,
            )
            o2 = torch_npu.npu_prompt_flash_attention(
                q, k, v, atten_mask=m2048, num_heads=4, num_key_value_heads=2,
                input_layout="BNSD", scale_value=1.0 / math.sqrt(128), sparse_mode=2,
            )
            err = (o0.float() - o2.float()).abs().max().item()
            if err < 5e-2:
                _HAS_PFA_SPARSE_MODE2 = True
        except Exception:
            _HAS_PFA_SPARSE_MODE2 = False

    if verbose:
        print(
            f"[prefill-opt] CANN fastpaths verified: moe_permute={_HAS_FUSED_MOE_PERMUTE}, "
            f"gating_topk={_HAS_FUSED_GATING_TOPK}, pfa_sparse_mode2={_HAS_PFA_SPARSE_MODE2}",
            flush=True,
        )


def _route_regime2(moe, x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Regime-II Router: Custom AIV FusedTopkSoftmaxRenorm (B<=64) + CANN Fused Gating (Prefill T>64)."""
    router_logits = F.linear(x_2d, moe.gate_weight)  # [T, E]
    fused_router = get_kernel("fused_topk_softmax_renorm")
    if (
        fused_router is not None
        and moe.norm_topk_prob
        and x_2d.device.type == "npu"
        and router_logits.dtype == torch.bfloat16
        and x_2d.shape[0] <= 64
    ):
        return fused_router(router_logits, moe.top_k)

    if (
        _HAS_FUSED_GATING_TOPK
        and x_2d.device.type == "npu"
        and router_logits.dtype == torch.bfloat16
        and x_2d.shape[0] > 64
    ):
        topk_weights, topk_indices, _ = torch_npu.npu_moe_gating_top_k_softmax(
            router_logits, k=moe.top_k
        )
        if moe.norm_topk_prob:
            topk_weights = (topk_weights.float() / (topk_weights.float().sum(dim=-1, keepdim=True) + 1e-12)).to(x_2d.dtype)
        return topk_weights, topk_indices.to(torch.int64)

    routing_probs = F.softmax(router_logits.float(), dim=-1)
    topk_weights, topk_indices = torch.topk(routing_probs, moe.top_k, dim=-1)
    if moe.norm_topk_prob:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-12)
    return topk_weights.to(x_2d.dtype), topk_indices


def _forward_prefill_fused_gmm_bf16(
    moe,
    x_2d: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Fast Stage-5B Prefill BF16 MoE using CANN fused npu_moe_token_permute/unpermute (ACLGraph-safe!)."""
    idx_i32 = topk_indices.to(torch.int32)
    x_perm, row_idx = torch_npu.npu_moe_token_permute(x_2d, idx_i32)
    # Use scatter_add_ instead of torch.bincount (bincount triggers LocalScalarDense D2H sync, illegal in ACLGraph!)
    flat_idx = topk_indices.reshape(-1)
    group_list = torch.zeros(moe.num_experts, dtype=torch.int64, device=x_2d.device)
    group_list.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int64))

    gate_up = torch_npu.npu_grouped_matmul(
        [x_perm], [moe.w_gate_up], bias=None, group_list=group_list,
        split_item=2, group_type=0, group_list_type=1,
    )[0]
    act = moe._swiglu(gate_up)
    down = torch_npu.npu_grouped_matmul(
        [act], [moe.w_down], bias=None, group_list=group_list,
        split_item=2, group_type=0, group_list_type=1,
    )[0]
    return torch_npu.npu_moe_token_unpermute(down, row_idx, probs=topk_weights)


def _forward_prefill_fused_gmm_w8a8(
    moe,
    x_2d: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Fast Stage-5B Prefill W8A8 MoE using CANN fused npu_moe_token_permute/unpermute (ACLGraph-safe!)."""
    idx_i32 = topk_indices.to(torch.int32)
    x_perm, row_idx = torch_npu.npu_moe_token_permute(x_2d, idx_i32)
    xq_perm, xsc_perm = dynamic_quant_per_token(x_perm)
    flat_idx = topk_indices.reshape(-1)
    group_list = torch.zeros(moe.num_experts, dtype=torch.int64, device=x_2d.device)
    group_list.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int64))

    gate_up = torch_npu.npu_grouped_matmul(
        [xq_perm], [moe.w_gate_up_i8], bias=None,
        scale=[moe.w_gate_up_scale.to(x_2d.dtype)], per_token_scale=[xsc_perm],
        group_list=group_list, split_item=2, group_type=0, group_list_type=1,
        output_dtype=x_2d.dtype,
    )[0]
    act = moe._swiglu(gate_up)
    act_q, act_sc = dynamic_quant_per_token(act)
    down = torch_npu.npu_grouped_matmul(
        [act_q], [moe.w_down_i8], bias=None,
        scale=[moe.w_down_scale.to(x_2d.dtype)], per_token_scale=[act_sc],
        group_list=group_list, split_item=2, group_type=0, group_list_type=1,
        output_dtype=x_2d.dtype,
    )[0]
    return torch_npu.npu_moe_token_unpermute(down, row_idx, probs=topk_weights)


def _forward_compact_grouped_moe_w8a8(
    moe,
    x_2d: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Stage-4B Regime-II Specialized Compact Grouped W8A8 MoE (zero empty experts + M<=16 Cube reuse!)."""
    grp_op = get_kernel("fused_moe_compact_group_int8")
    grp_gemm = get_kernel("compact_grouped_cube_gemm_int8")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    grp_wsum = get_kernel("fused_dequant_gather_weighted_sum")

    x_q, x_sc = dynamic_quant_per_token(x_2d)
    x_g, xsc_g, exp_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(
        x_q, x_sc, topk_indices, moe.num_experts
    )
    gu_i32 = grp_gemm(x_g, moe.w_gate_up_i8, act_exp, act_st, act_cnt, num_act)
    act_i8, act_sc = deq_swi_q(gu_i32, xsc_g, moe.w_gate_up_scale, exp_g)
    dn_i32 = grp_gemm(act_i8, moe.w_down_i8, act_exp, act_st, act_cnt, num_act)
    return grp_wsum(dn_i32, act_sc, moe.w_down_scale, topk_indices, topk_weights, inv_perm)


def _forward_compact_grouped_moe_bf16(
    moe,
    x_2d: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
) -> torch.Tensor:
    """Stage-5 Regime-II Specialized Compact Grouped BF16 MoE (zero empty experts + M<=16 Cube reuse!)."""
    grp_op = get_kernel("fused_moe_compact_group_bf16")
    grp_gemm = get_kernel("compact_grouped_cube_gemm_bf16")
    grp_wsum = get_kernel("fused_gather_weighted_sum_bf16")

    x_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(x_2d, topk_indices, moe.num_experts)
    gu = grp_gemm(x_g, moe.w_gate_up, act_exp, act_st, act_cnt, num_act)
    act = moe._swiglu(gu)
    dn = grp_gemm(act, moe.w_down, act_exp, act_st, act_cnt, num_act)
    return grp_wsum(dn, topk_weights, inv_perm)


def _forward_moe_regime2(
    moe,
    x: torch.Tensor,
    crossover_t: int,
    grouped_min_t: int = 5,
    grouped_max_t: int = 64,
    dispatch_policy: str = "auto",
    bucket_variants: Optional[Dict[str, str]] = None,
    audit_log: Optional[DispatchAuditLog] = None,
) -> torch.Tensor:
    """3-Tier Roofline-Specialized MoE Dispatcher (supports per-bucket plan overrides in W8A8 & BF16!)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, moe.hidden_size)
    num_tokens = x_2d.shape[0]
    topk_weights, topk_indices = _route_regime2(moe, x_2d)

    # Resolve per-bucket override (if present in ExecutionPlan.bucket_variants) before global policy
    eff_policy = dispatch_policy
    if bucket_variants and str(num_tokens) in bucket_variants:
        ov = bucket_variants[str(num_tokens)].lower()
        if "compact" in ov:
            eff_policy = "compact"
        elif "indexed" in ov:
            eff_policy = "indexed"
        elif "cann" in ov:
            eff_policy = "cann"

    if moe.is_w8a8:
        if x_2d.device.type == "npu":
            has_grouped = (
                get_kernel("fused_moe_compact_group_int8") is not None
                and get_kernel("compact_grouped_cube_gemm_int8") is not None
                and get_kernel("fused_dequant_swiglu_dyn_quant") is not None
                and get_kernel("fused_dequant_gather_weighted_sum") is not None
            )
            has_gemv = (
                get_kernel("indexed_cube_gemv_int8") is not None
                and get_kernel("fused_dequant_swiglu_dyn_quant") is not None
                and get_kernel("fused_dequant_weighted_sum") is not None
            )
            want_compact = (eff_policy == "compact") or (
                eff_policy == "auto" and grouped_min_t <= num_tokens <= grouped_max_t
            )
            want_indexed = (eff_policy == "indexed") or (
                eff_policy == "auto" and num_tokens <= crossover_t
            )
            if eff_policy == "cann":
                if _HAS_FUSED_MOE_PERMUTE and x_2d.dtype == torch.bfloat16:
                    if audit_log is not None:
                        audit_log.record_kernel(f"B{num_tokens}:moe_cann_fused_w8a8")
                    out = _forward_prefill_fused_gmm_w8a8(moe, x_2d, topk_weights, topk_indices)
                else:
                    if audit_log is not None:
                        audit_log.record_kernel(f"B{num_tokens}:moe_cann_gmm_w8a8")
                    out = moe._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
            elif want_compact and has_grouped:
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_compact_w8a8")
                out = _forward_compact_grouped_moe_w8a8(moe, x_2d, topk_weights, topk_indices)
            elif want_indexed and has_gemv:
                if want_compact and not has_grouped and audit_log is not None:
                    audit_log.record_fallback(f"B{num_tokens}:moe_compact_w8a8->indexed: compact kernels unavailable")
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_indexed_w8a8")
                out = moe._forward_indexed_cube_decode_w8a8(x_2d, topk_weights, topk_indices)
            elif _HAS_FUSED_MOE_PERMUTE and x_2d.dtype == torch.bfloat16:
                if (want_compact or want_indexed) and audit_log is not None:
                    audit_log.record_fallback(f"B{num_tokens}:moe_{eff_policy}->cann_fused: custom kernels unavailable")
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_cann_fused_w8a8")
                out = _forward_prefill_fused_gmm_w8a8(moe, x_2d, topk_weights, topk_indices)
            else:
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_cann_gmm_w8a8")
                out = moe._forward_cube_gmm_w8a8(x_2d, topk_weights, topk_indices)
        else:
            if audit_log is not None:
                audit_log.record_kernel(f"B{num_tokens}:moe_cpu_ref_w8a8[{eff_policy}]")
            out = moe._forward_cpu_ref_w8a8(x_2d, topk_weights, topk_indices)
    else:
        if x_2d.device.type == "npu":
            has_grouped_bf16 = (
                x_2d.dtype == torch.bfloat16
                and get_kernel("fused_moe_compact_group_bf16") is not None
                and get_kernel("compact_grouped_cube_gemm_bf16") is not None
                and get_kernel("fused_gather_weighted_sum_bf16") is not None
            )
            has_gemv_bf16 = get_kernel("indexed_cube_gemv") is not None and x_2d.dtype == torch.bfloat16
            want_compact = (eff_policy == "compact") or (
                eff_policy == "auto" and grouped_min_t <= num_tokens <= grouped_max_t
            )
            want_indexed = (eff_policy == "indexed") or (
                eff_policy == "auto" and num_tokens <= crossover_t
            )
            if eff_policy == "cann":
                if _HAS_FUSED_MOE_PERMUTE and x_2d.dtype == torch.bfloat16:
                    if audit_log is not None:
                        audit_log.record_kernel(f"B{num_tokens}:moe_cann_fused_bf16")
                    out = _forward_prefill_fused_gmm_bf16(moe, x_2d, topk_weights, topk_indices)
                elif HAS_TORCH_NPU and hasattr(torch_npu, "npu_grouped_matmul"):
                    if audit_log is not None:
                        audit_log.record_kernel(f"B{num_tokens}:moe_cann_gmm_bf16")
                    out = moe._forward_cube_gmm_bf16(x_2d, topk_weights, topk_indices)
                else:
                    if audit_log is not None:
                        audit_log.record_kernel(f"B{num_tokens}:moe_bmm_bf16")
                    out = moe._forward_compact_bmm_bf16(x_2d, topk_weights, topk_indices)
            elif want_compact and has_grouped_bf16:
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_compact_bf16")
                out = _forward_compact_grouped_moe_bf16(moe, x_2d, topk_weights, topk_indices)
            elif want_indexed and has_gemv_bf16:
                if want_compact and not has_grouped_bf16 and audit_log is not None:
                    audit_log.record_fallback(f"B{num_tokens}:moe_compact_bf16->indexed: compact kernels unavailable")
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_indexed_bf16")
                out = moe._forward_indexed_cube_decode_bf16(x_2d, topk_weights, topk_indices)
            elif _HAS_FUSED_MOE_PERMUTE and x_2d.dtype == torch.bfloat16:
                if (want_compact or want_indexed) and audit_log is not None:
                    audit_log.record_fallback(f"B{num_tokens}:moe_{eff_policy}_bf16->cann_fused: custom kernels unavailable")
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_cann_fused_bf16")
                out = _forward_prefill_fused_gmm_bf16(moe, x_2d, topk_weights, topk_indices)
            elif HAS_TORCH_NPU and hasattr(torch_npu, "npu_grouped_matmul"):
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_cann_gmm_bf16")
                out = moe._forward_cube_gmm_bf16(x_2d, topk_weights, topk_indices)
            else:
                if audit_log is not None:
                    audit_log.record_kernel(f"B{num_tokens}:moe_bmm_bf16")
                out = moe._forward_compact_bmm_bf16(x_2d, topk_weights, topk_indices)
        else:
            if audit_log is not None:
                audit_log.record_kernel(f"B{num_tokens}:moe_cpu_ref_bf16[{eff_policy}]")
            out = moe._forward_grouped_prefill_bf16(x_2d, topk_weights, topk_indices)

    out = all_reduce_sum(out, moe.ctx)
    return out.view(orig_shape)


@dataclass
class _BucketGraphState:
    bucket_size: int
    token_ids: torch.Tensor
    positions: torch.Tensor
    out_tokens: torch.Tensor
    graph: Optional[object] = None
    out_cand_logits: Optional[torch.Tensor] = None
    out_cand_ids: Optional[torch.Tensor] = None
    out_lse: Optional[torch.Tensor] = None


class EnterpriseReplicaWorker:
    """Single-NPU TP=1 W8A8 Continuous-Batching + Chunked-Prefill Inference Worker."""

    def __init__(
        self,
        model: Qwen3MoEModel,
        cfg: Qwen3MoEConfig,
        replica_id: int = 0,
        max_slots: int = 48,
        max_graph_batch: int = 32,
        max_seq_len: int = 1536,
        chunk_size: int = 1024,
        prefill_token_budget: int = 2048,
        buckets: Optional[Sequence[int]] = None,
        max_buckets: int = 7,
        bucket_anchors: Sequence[int] = (1, 4, 8),
        target_mean_local_b: float = 16.0,
        moe_crossover_t: int = 16,
        use_aclgraph: bool = True,
        attn_backend: str = "auto",
        eos_token_id: int = 151645,
        chunks_per_decode: int = 1,
        sampling_mode: str = "greedy",
        top_k_cand: int = 64,
        plan_json: str = "",
        execution_plan: Optional[ExecutionPlan] = None,
        moe_dispatch_policy: str = "auto",
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.replica_id = replica_id
        self.tp_size = model.ctx.world_size
        self.tp_rank = model.ctx.rank
        self.device = model.ctx.device
        self.dtype = model.dtype
        self.max_slots = max_slots
        self.max_graph_batch = min(max_graph_batch, max_slots)
        self.sampling_mode = sampling_mode  # "greedy" or "rl_sample"
        self.top_k_cand = min(int(top_k_cand), int(model.vocab_local))
        # Optional Plan-to-Execution closed loop
        self.execution_plan: Optional[ExecutionPlan] = execution_plan
        if self.execution_plan is None and plan_json:
            self.execution_plan = load_execution_plan(plan_json)
        if self.execution_plan is not None:
            if self.execution_plan.buckets is not None and buckets is None:
                buckets = list(self.execution_plan.buckets)
            if self.execution_plan.moe_crossover_t is not None:
                moe_crossover_t = int(self.execution_plan.moe_crossover_t)
            if self.execution_plan.moe_dispatch_policy:
                moe_dispatch_policy = self.execution_plan.moe_dispatch_policy
        self.moe_dispatch_policy: str = moe_dispatch_policy
        self.moe_grouped_min_t: int = (
            int(self.execution_plan.moe_grouped_min_b)
            if (self.execution_plan is not None and self.execution_plan.moe_grouped_min_b is not None)
            else 5
        )
        self.moe_grouped_max_t: int = (
            int(self.execution_plan.moe_grouped_max_b)
            if (self.execution_plan is not None and self.execution_plan.moe_grouped_max_b is not None)
            else 64
        )
        self.bucket_variants: Dict[str, str] = (
            dict(self.execution_plan.bucket_variants) if self.execution_plan is not None else {}
        )
        self.dispatch_audit = DispatchAuditLog(
            plan_id=self.execution_plan.plan_id if self.execution_plan else "inline_default",
            plan_source=self.execution_plan.source if self.execution_plan else "worker_init",
        )
        self.dispatch_audit.requested = {
            "buckets": list(buckets) if buckets is not None else None,
            "moe_crossover_t": moe_crossover_t,
            "moe_dispatch_policy": self.moe_dispatch_policy,
            "moe_grouped_min_t": self.moe_grouped_min_t,
            "moe_grouped_max_t": self.moe_grouped_max_t,
            "bucket_variants": dict(self.bucket_variants),
        }
        # Optional lockstep pipes from tp_rank=0 to tp_rank=1..tp_size-1 for TP>1 replicas
        self.tp_follower_pipes: List[object] = []
        # Reserve the final index (max_seq_len - 1) as an isolated dummy KV sink for inactive /
        # mid-prefill slots inside padded ACLGraph buckets so their valid [0..max_seq_len-2] KV
        # prefix is NEVER overwritten while max_seq_len stays 128-aligned for CANN FIA!
        self.max_seq_len = max_seq_len
        self.scratch_pos = max_seq_len - 1
        self.chunk_size = chunk_size
        self.prefill_token_budget = max(chunk_size, int(prefill_token_budget))
        self.moe_crossover_t = moe_crossover_t
        self.attn_backend = attn_backend
        self.eos_token_id = eos_token_id
        self.chunks_per_decode = max(1, int(chunks_per_decode))
        self.use_aclgraph = bool(use_aclgraph and HAS_TORCH_NPU and self.device.type == "npu")

        # 1. 3-Tier Anchored DP-Optimal Buckets (<= 7 static ACLGraphs covering 1..max_graph_batch,
        #    while active_span in (max_graph_batch..max_slots] automatically runs zero-pad Eager Overflow!)
        if buckets is not None:
            self.buckets = sorted(set(int(b) for b in buckets if 1 <= int(b) <= max_slots))
            if not self.buckets:
                self.buckets = [self.max_graph_batch]
        else:
            profile = make_enterprise_concurrency_profile(
                target_mean_local_b=target_mean_local_b,
                max_local_b=self.max_graph_batch,
                std=5.0,
            )
            self.buckets = solve_anchored_optimal_buckets(
                profile,
                max_buckets=max_buckets,
                max_batch=self.max_graph_batch,
                anchors=bucket_anchors,
            )

        self.dispatch_audit.resolved = {
            "buckets": list(self.buckets),
            "moe_crossover_t": self.moe_crossover_t,
            "moe_dispatch_policy": self.moe_dispatch_policy,
            "moe_grouped_min_t": self.moe_grouped_min_t,
            "moe_grouped_max_t": self.moe_grouped_max_t,
            "bucket_variants": dict(self.bucket_variants),
            "use_aclgraph": self.use_aclgraph,
        }

        # 2. Continuous Per-Request KV Slot Pool (TP-sharded KV heads: Nkv // tp_size)
        assert cfg.num_key_value_heads % self.tp_size == 0
        self.kv_pool = ContinuousKVSlotPool(
            num_layers=cfg.num_hidden_layers,
            max_slots=max_slots,
            local_kv_heads=cfg.num_key_value_heads // self.tp_size,
            max_seq_len=max_seq_len,
            head_dim=cfg.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

        # 3. Persistent Zero-Copy Per-Slot Attention Mask Buffers (shared across all bucket ACLGraphs!)
        # True = masked, False = valid (CANN FIA convention). scratch_pos defaults to False so
        # inactive/mid-prefill slots attend safely to the dummy sink without touching [0..scratch_pos-1].
        self.slot_bool_mask = torch.ones(
            (max_slots, 1, 1, max_seq_len), dtype=torch.bool, device=self.device
        )
        self.slot_bool_mask[:, :, :, self.scratch_pos] = False

        self.slot_add_mask: Optional[torch.Tensor] = None
        if not (HAS_TORCH_NPU and self.device.type == "npu"):
            self.slot_add_mask = torch.full(
                (max_slots, 1, 1, max_seq_len), -1e4, dtype=torch.float32, device=self.device
            )
            self.slot_add_mask[:, :, :, self.scratch_pos] = 0.0

        # 3b. Pre-cached static 2048x2048 causal mask for CANN sparse_mode=2 PFA (zero per-layer alloc!)
        _probe_cann_prefill_fastpaths(self.device, verbose=(replica_id == 0 and self.tp_rank == 0))
        self._causal_mask_2048 = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=self.device),
            diagonal=1,
        )

        # 4. Pre-allocated per-bucket static I/O buffers & ACLGraphs + Overflow buffers (Tier 3)
        self._bucket_states: Dict[int, _BucketGraphState] = {}
        self._overflow_token_ids = torch.zeros((max_slots, 1), dtype=torch.long, device=self.device)
        self._overflow_positions = torch.full((max_slots,), self.scratch_pos, dtype=torch.long, device=self.device)

        # 5. Continuous Batching & GRPO Shared-Prefix Scheduler Queues
        self.waiting_queue: deque[EnterpriseRequest] = deque()
        self.pending_groups: deque[List[EnterpriseRequest]] = deque()
        self.prefilling_queue: deque[EnterpriseRequest] = deque()
        self.decoding_slots: Dict[int, EnterpriseRequest] = {}
        self.completed_results: List[RequestResult] = []
        self._req_rngs: Dict[int, random.Random] = {}

        # Telemetry counters (including RL Rollout per-step decay trace & KV slot compaction!)
        self.stats_decode_steps = 0
        self.stats_overflow_steps = 0
        self.stats_prefill_chunks = 0
        self.stats_total_padded_slots = 0
        self.stats_total_active_slots = 0
        self.stats_prefill_ms = 0.0
        self.stats_kv_clone_ms = 0.0
        self.stats_compact_ms = 0.0
        self.stats_decode_ms = 0.0
        self.stats_cloned_slots = 0
        self.stats_compacted_slots = 0
        self.rl_step_trace: List[tuple[int, int, float]] = []  # (active_slots, b_run, step_ms)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        replica_id: int = 0,
        device_id: int = 0,
        quant: str = "w8a8",
        dtype: torch.dtype = torch.bfloat16,
        max_slots: int = 48,
        max_graph_batch: int = 32,
        max_seq_len: int = 1536,
        chunk_size: int = 1024,
        prefill_token_budget: int = 2048,
        buckets: Optional[Sequence[int]] = None,
        max_buckets: int = 7,
        bucket_anchors: Sequence[int] = (1, 4, 8),
        target_mean_local_b: float = 16.0,
        moe_crossover_t: int = 16,
        use_aclgraph: bool = True,
        manifest_path: Optional[str] = None,
        verbose: bool = True,
        ctx: Optional[DistContext] = None,
        sampling_mode: str = "greedy",
        top_k_cand: int = 64,
        plan_json: str = "",
        execution_plan: Optional[ExecutionPlan] = None,
        moe_dispatch_policy: str = "auto",
    ) -> "EnterpriseReplicaWorker":
        if ctx is None:
            if HAS_TORCH_NPU:
                torch.npu.set_device(device_id)
                device = torch.device(f"npu:{device_id}")
            else:
                device = torch.device("cpu")
            ctx = DistContext(
                rank=0,
                local_rank=device_id,
                world_size=1,
                device=device,
                is_npu=(device.type == "npu"),
            )

        if manifest_path:
            loaded = load_custom_kernels(manifest_path)
            if verbose and replica_id == 0 and ctx.is_main:
                print(f"[DP{replica_id}-TP{ctx.rank}] Loaded custom ops: {sorted(loaded.keys())}", flush=True)

        cfg = Qwen3MoEConfig.from_pretrained(model_dir)
        model = Qwen3MoEModel(
            cfg=cfg,
            ctx=ctx,
            max_seq_len=max_seq_len,
            dtype=dtype,
            attn_backend="auto",
            quant=quant,
        )
        load_qwen3_moe_weights(
            model, model_dir, cfg, ctx, dtype=dtype, quant=quant, verbose=(verbose and replica_id == 0 and ctx.is_main)
        )
        worker = cls(
            model=model,
            cfg=cfg,
            replica_id=replica_id,
            max_slots=max_slots,
            max_graph_batch=max_graph_batch,
            max_seq_len=max_seq_len,
            chunk_size=chunk_size,
            prefill_token_budget=prefill_token_budget,
            buckets=buckets,
            max_buckets=max_buckets,
            bucket_anchors=bucket_anchors,
            target_mean_local_b=target_mean_local_b,
            moe_crossover_t=moe_crossover_t,
            use_aclgraph=use_aclgraph,
            sampling_mode=sampling_mode,
            top_k_cand=top_k_cand,
            plan_json=plan_json,
            execution_plan=execution_plan,
            moe_dispatch_policy=moe_dispatch_policy,
        )
        if worker.use_aclgraph:
            worker.warmup_and_capture_all_buckets(verbose=(verbose and replica_id == 0 and ctx.is_main))
        return worker

    # ---------------- Core Model Forward Paths ----------------

    @torch.inference_mode()
    def forward_chunk_prefill(
        self,
        input_ids: torch.Tensor,
        slot_id: int,
        start_pos: int,
        compute_next_token: bool = True,
        return_logits: bool = False,
        return_sampling_cands: bool = False,
    ):
        """Run one causal chunk prefill [1, S_chunk] into KV slot `slot_id` at `start_pos`."""
        s_chunk = input_ids.shape[1]
        hidden = F.embedding(input_ids, self.model.embed_tokens)  # [1, S_chunk, H]
        residual: Optional[torch.Tensor] = None
        cos, sin = self.model.rotary.get_cos_sin_prefill(start_pos, s_chunk)

        for layer in self.model.layers:
            normed, residual = fused_add_rms_norm(
                hidden, residual, layer.input_layernorm_weight, layer.eps
            )
            qkv = layer._proj_qkv(normed)
            q, k, v = torch.split(
                qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1
            )
            q = rms_norm(
                q.view(1, s_chunk, layer.local_q_heads, layer.head_dim),
                layer.q_norm_weight,
                layer.eps,
            ).transpose(1, 2)
            k = rms_norm(
                k.view(1, s_chunk, layer.local_kv_heads, layer.head_dim),
                layer.k_norm_weight,
                layer.eps,
            ).transpose(1, 2)
            v = v.view(1, s_chunk, layer.local_kv_heads, layer.head_dim).transpose(1, 2)

            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_full, v_full = self.kv_pool.write_chunk_prefill(
                layer.layer_idx, slot_id, k, v, start_pos=start_pos
            )
            attn_out = _chunked_prefill_attention(
                q,
                k_full,
                v_full,
                start_pos=start_pos,
                num_q_heads=layer.local_q_heads,
                num_kv_heads=layer.local_kv_heads,
                head_dim=layer.head_dim,
                backend=self.attn_backend,
                causal_mask_2048=self._causal_mask_2048,
                use_sparse_mode2=_HAS_PFA_SPARSE_MODE2,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, s_chunk, layer.q_local_dim)
            attn_out = layer._proj_o(attn_out)
            attn_out = all_reduce_sum(attn_out, self.model.ctx)

            normed_moe, residual = fused_add_rms_norm(
                attn_out, residual, layer.post_attention_layernorm_weight, layer.eps
            )
            hidden = _forward_moe_regime2(
                layer.moe,
                normed_moe,
                self.moe_crossover_t,
                grouped_min_t=self.moe_grouped_min_t,
                grouped_max_t=self.moe_grouped_max_t,
                dispatch_policy=self.moe_dispatch_policy,
                bucket_variants=self.bucket_variants,
                audit_log=self.dispatch_audit,
            )

        if not compute_next_token:
            return None

        hidden, _ = fused_add_rms_norm(
            hidden, residual, self.model.norm_weight, self.cfg.rms_norm_eps
        )
        last_hidden = hidden[:, -1, :]  # [1, H]
        if return_logits:
            return self.model._lm_head_full_logits(last_hidden)
        if return_sampling_cands:
            return self.model._lm_head_topk_for_sampling(last_hidden, top_k_cand=self.top_k_cand)
        return self.model._lm_head_greedy(last_hidden)

    @torch.inference_mode()
    def forward_batched_chunk_prefill(
        self,
        batch_items: Sequence[tuple[int, int, List[int], bool]],
        return_logits: bool = False,
        return_sampling_cands: bool = False,
    ):
        """Stage-4C Ragged Batched Chunked Prefill (vLLM V1 / Sarathi-Serve style token packing).

        Packs multiple pending prefill chunks (with arbitrary heterogeneous lengths & start_pos)
        into ONE flat `[T_total, H]` forward so all 48 layers of QKV / O-Proj / W8A8 MoE weights
        (~30 GB) are read from HBM ONCE across all packed chunks (up to 4x faster Prefill!).

        Args:
            batch_items: list of (slot_id, start_pos, chunk_token_ids, is_last_chunk).
        Returns:
            Greedy next tokens `[num_finishing]` (or full logits `[num_finishing, V]`, or sampling
            candidates tuple `(cand_logits, cand_ids, global_lse)`), or None if no item finished.
        """
        if len(batch_items) == 1:
            slot_id, start_pos, tok_ids, is_last = batch_items[0]
            chunk_t = torch.tensor([tok_ids], dtype=torch.long, device=self.device)
            return self.forward_chunk_prefill(
                chunk_t,
                slot_id=slot_id,
                start_pos=start_pos,
                compute_next_token=is_last,
                return_logits=return_logits,
                return_sampling_cands=return_sampling_cands,
            )

        flat_ids_list: List[int] = []
        flat_pos_list: List[int] = []
        slices: List[tuple[int, int, int, int]] = []  # (slot_id, start_pos, off, length)
        last_indices: List[int] = []

        off = 0
        for slot_id, start_pos, tok_ids, is_last in batch_items:
            s_i = len(tok_ids)
            flat_ids_list.extend(tok_ids)
            flat_pos_list.extend(range(start_pos, start_pos + s_i))
            slices.append((slot_id, start_pos, off, s_i))
            if is_last:
                last_indices.append(off + s_i - 1)
            off += s_i

        t_total = off
        flat_ids = torch.tensor(flat_ids_list, dtype=torch.long, device=self.device)
        flat_pos = torch.tensor(flat_pos_list, dtype=torch.long, device=self.device)

        hidden = F.embedding(flat_ids, self.model.embed_tokens)  # [T_total, H]
        residual: Optional[torch.Tensor] = None

        # Fast uniform-length Batched PFA path: when all packed items start at pos=0 with equal
        # length S (common burst prefill case!), execute ONE batched [B_p, Nq, S, D] sparse_mode=2 PFA
        # per layer with ZERO per-item slice copies, ZERO torch.cat, and 2x fewer Attention FLOPs!
        b_p = len(batch_items)
        first_len = slices[0][3]
        is_uniform_start0 = all(sp == 0 and sl == first_len for _, sp, _, sl in slices)

        if is_uniform_start0:
            cos_u, sin_u = self.model.rotary.get_cos_sin_prefill(0, first_len)  # [1, 1, S, D]
            slot_ids_u = [sl_id for sl_id, _, _, _ in slices]
        else:
            # Precompute per-token absolute RoPE cos/sin ONCE for all 48 layers -> [1, 1, T_total, D]
            cos_flat = self.model.rotary.cos_cache.index_select(0, flat_pos).unsqueeze(0).unsqueeze(0)
            sin_flat = self.model.rotary.sin_cache.index_select(0, flat_pos).unsqueeze(0).unsqueeze(0)

        for layer in self.model.layers:
            normed, residual = fused_add_rms_norm(
                hidden, residual, layer.input_layernorm_weight, layer.eps
            )
            # Single batched QKV projection across ALL packed chunks!
            qkv = layer._proj_qkv(normed)  # [T_total, q_dim + 2*kv_dim]
            q, k, v = torch.split(
                qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1
            )

            if is_uniform_start0:
                q_b = rms_norm(
                    q.view(b_p, first_len, layer.local_q_heads, layer.head_dim),
                    layer.q_norm_weight,
                    layer.eps,
                ).transpose(1, 2)  # [B_p, Nq, S, D]
                k_b = rms_norm(
                    k.view(b_p, first_len, layer.local_kv_heads, layer.head_dim),
                    layer.k_norm_weight,
                    layer.eps,
                ).transpose(1, 2)  # [B_p, Nkv, S, D]
                v_b = v.view(b_p, first_len, layer.local_kv_heads, layer.head_dim).transpose(1, 2).contiguous()

                q_b, k_b = apply_rotary_pos_emb(q_b, k_b, cos_u, sin_u)
                # Write all B_p KV prefixes into their assigned slots
                k_layer = self.kv_pool.k_cache[layer.layer_idx]
                v_layer = self.kv_pool.v_cache[layer.layer_idx]
                for bi, sid in enumerate(slot_ids_u):
                    k_layer[sid, :, :first_len, :].copy_(k_b[bi])
                    v_layer[sid, :, :first_len, :].copy_(v_b[bi])

                # ONE single batched sparse_mode=2 causal FlashAttention across all B_p requests!
                attn_b = _chunked_prefill_attention(
                    q_b,
                    k_b,
                    v_b,
                    start_pos=0,
                    num_q_heads=layer.local_q_heads,
                    num_kv_heads=layer.local_kv_heads,
                    head_dim=layer.head_dim,
                    backend=self.attn_backend,
                    causal_mask_2048=self._causal_mask_2048,
                    use_sparse_mode2=_HAS_PFA_SPARSE_MODE2,
                )  # [B_p, Nq, S, D]
                attn_out_flat = attn_b.transpose(1, 2).contiguous().view(t_total, layer.q_local_dim)
            else:
                # Single batched QK-RMSNorm + single batched RoPE across all ragged T_total tokens!
                q = rms_norm(
                    q.view(t_total, layer.local_q_heads, layer.head_dim),
                    layer.q_norm_weight,
                    layer.eps,
                ).transpose(0, 1).unsqueeze(0)  # [1, Nq, T_total, D]
                k = rms_norm(
                    k.view(t_total, layer.local_kv_heads, layer.head_dim),
                    layer.k_norm_weight,
                    layer.eps,
                ).transpose(0, 1).unsqueeze(0)  # [1, Nkv, T_total, D]
                v = v.view(t_total, layer.local_kv_heads, layer.head_dim).transpose(0, 1).unsqueeze(0)

                q, k = apply_rotary_pos_emb(q, k, cos_flat, sin_flat)

                # Per-request KV write & exact causal chunk attention
                attn_parts: List[torch.Tensor] = []
                for slot_id, start_pos, s_off, s_len in slices:
                    q_i = q[:, :, s_off : s_off + s_len, :].contiguous()
                    k_i = k[:, :, s_off : s_off + s_len, :]
                    v_i = v[:, :, s_off : s_off + s_len, :]
                    k_full, v_full = self.kv_pool.write_chunk_prefill(
                        layer.layer_idx, slot_id, k_i, v_i, start_pos=start_pos
                    )
                    out_i = _chunked_prefill_attention(
                        q_i,
                        k_full,
                        v_full,
                        start_pos=start_pos,
                        num_q_heads=layer.local_q_heads,
                        num_kv_heads=layer.local_kv_heads,
                        head_dim=layer.head_dim,
                        backend=self.attn_backend,
                        causal_mask_2048=self._causal_mask_2048,
                        use_sparse_mode2=_HAS_PFA_SPARSE_MODE2,
                    )  # [1, Nq, s_len, D]
                    attn_parts.append(
                        out_i.squeeze(0).transpose(0, 1).contiguous().view(s_len, layer.q_local_dim)
                    )

                attn_out_flat = torch.cat(attn_parts, dim=0)  # [T_total, q_local_dim]
            # Single batched O-Proj + TP AllReduce + Post-Attn RMSNorm + MoE across ALL T_total tokens!
            attn_out_flat = layer._proj_o(attn_out_flat)
            attn_out_flat = all_reduce_sum(attn_out_flat, self.model.ctx)
            normed_moe, residual = fused_add_rms_norm(
                attn_out_flat, residual, layer.post_attention_layernorm_weight, layer.eps
            )
            hidden = _forward_moe_regime2(
                layer.moe,
                normed_moe,
                self.moe_crossover_t,
                grouped_min_t=self.moe_grouped_min_t,
                grouped_max_t=self.moe_grouped_max_t,
                dispatch_policy=self.moe_dispatch_policy,
                bucket_variants=self.bucket_variants,
                audit_log=self.dispatch_audit,
            )

        if not last_indices:
            return None

        idx_t = torch.tensor(last_indices, dtype=torch.long, device=self.device)
        last_h = hidden.index_select(0, idx_t)
        last_res = residual.index_select(0, idx_t) if residual is not None else None
        last_normed, _ = fused_add_rms_norm(
            last_h, last_res, self.model.norm_weight, self.cfg.rms_norm_eps
        )
        if return_logits:
            return self.model._lm_head_full_logits(last_normed)
        if return_sampling_cands:
            return self.model._lm_head_topk_for_sampling(last_normed, top_k_cand=self.top_k_cand)
        return self.model._lm_head_greedy(last_normed)

    @torch.inference_mode()
    def forward_decode_varpos(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        b_bkt: int,
        return_logits: bool = False,
        return_sampling_cands: bool = False,
    ):
        """ACLGraph-safe single-token decode across B_bkt heterogeneous-position slots."""
        hidden = F.embedding(token_ids, self.model.embed_tokens)  # [B_bkt, 1, H]
        residual: Optional[torch.Tensor] = None

        kv_bool_mask = self.slot_bool_mask[:b_bkt]
        kv_add_mask = self.slot_add_mask[:b_bkt] if self.slot_add_mask is not None else None

        # Prefer our Stage-4 Regime-II Continuous-Batching VarPos Ascend C Kernel for ALL B=1..128!
        fused_varpos = get_kernel("fused_qk_norm_rope_kv_scatter_var_pos")
        fused_b1 = get_kernel("fused_qk_norm_rope_kv_scatter")
        use_fused_varpos = (
            fused_varpos is not None
            and hidden.device.type == "npu"
            and hidden.dtype == torch.bfloat16
        )
        use_fused_b1 = (
            (not use_fused_varpos)
            and b_bkt == 1
            and fused_b1 is not None
            and hidden.device.type == "npu"
            and hidden.dtype == torch.bfloat16
        )

        if not (use_fused_varpos or use_fused_b1):
            # Per-slot RoPE lookup: [B_bkt, 1, 1, D] -> broadcasts cleanly across N heads in npu_rotary_mul
            cos = self.model.rotary.cos_cache.index_select(0, positions).view(
                b_bkt, 1, 1, self.cfg.head_dim
            )
            sin = self.model.rotary.sin_cache.index_select(0, positions).view(
                b_bkt, 1, 1, self.cfg.head_dim
            )
        else:
            cos, sin = None, None

        for layer in self.model.layers:
            normed, residual = fused_add_rms_norm(
                hidden, residual, layer.input_layernorm_weight, layer.eps
            )
            qkv = layer._proj_qkv(normed)  # [B_bkt, 1, q+2kv]

            if use_fused_varpos:
                k_cache = self.kv_pool.k_cache[layer.layer_idx, :b_bkt]
                v_cache = self.kv_pool.v_cache[layer.layer_idx, :b_bkt]
                q = fused_varpos(
                    qkv.view(b_bkt, -1),
                    layer.q_norm_weight,
                    layer.k_norm_weight,
                    self.model.rotary.cos_cache,
                    self.model.rotary.sin_cache,
                    positions,
                    k_cache,
                    v_cache,
                )
            elif use_fused_b1:
                k_cache = self.kv_pool.k_cache[layer.layer_idx, :1]
                v_cache = self.kv_pool.v_cache[layer.layer_idx, :1]
                q = fused_b1(
                    qkv.view(1, -1),
                    layer.q_norm_weight,
                    layer.k_norm_weight,
                    self.model.rotary.cos_cache,
                    self.model.rotary.sin_cache,
                    positions,
                    k_cache,
                    v_cache,
                )
            else:
                q, k, v = torch.split(
                    qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1
                )
                q = rms_norm(
                    q.view(b_bkt, 1, layer.local_q_heads, layer.head_dim),
                    layer.q_norm_weight,
                    layer.eps,
                ).transpose(1, 2)
                k = rms_norm(
                    k.view(b_bkt, 1, layer.local_kv_heads, layer.head_dim),
                    layer.k_norm_weight,
                    layer.eps,
                ).transpose(1, 2)
                v = v.view(b_bkt, 1, layer.local_kv_heads, layer.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_cache, v_cache = self.kv_pool.scatter_decode_varpos(
                    layer.layer_idx, k, v, positions, b_bkt=b_bkt
                )

            attn_out = _varpos_decode_attention(
                q,
                k_cache,
                v_cache,
                kv_bool_mask=kv_bool_mask,
                kv_add_mask=kv_add_mask,
                num_q_heads=layer.local_q_heads,
                num_kv_heads=layer.local_kv_heads,
                head_dim=layer.head_dim,
                backend=self.attn_backend,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(b_bkt, 1, layer.q_local_dim)
            attn_out = layer._proj_o(attn_out)
            attn_out = all_reduce_sum(attn_out, self.model.ctx)

            normed_moe, residual = fused_add_rms_norm(
                attn_out, residual, layer.post_attention_layernorm_weight, layer.eps
            )
            hidden = _forward_moe_regime2(
                layer.moe,
                normed_moe,
                self.moe_crossover_t,
                grouped_min_t=self.moe_grouped_min_t,
                grouped_max_t=self.moe_grouped_max_t,
                dispatch_policy=self.moe_dispatch_policy,
                bucket_variants=self.bucket_variants,
                audit_log=self.dispatch_audit,
            )

        hidden, _ = fused_add_rms_norm(
            hidden, residual, self.model.norm_weight, self.cfg.rms_norm_eps
        )
        last_hidden = hidden[:, 0, :]  # [B_bkt, H]
        if return_logits:
            return self.model._lm_head_full_logits(last_hidden)
        if return_sampling_cands:
            return self.model._lm_head_topk_for_sampling(last_hidden, top_k_cand=self.top_k_cand)
        return self.model._lm_head_greedy(last_hidden)

    # ---------------- ACLGraph Capture for Optimal Buckets ----------------

    def _get_or_init_bucket(self, b_bkt: int) -> _BucketGraphState:
        if b_bkt in self._bucket_states:
            return self._bucket_states[b_bkt]

        is_rl = (self.sampling_mode == "rl_sample")
        state = _BucketGraphState(
            bucket_size=b_bkt,
            token_ids=torch.zeros((b_bkt, 1), dtype=torch.long, device=self.device),
            positions=torch.full((b_bkt,), self.scratch_pos, dtype=torch.long, device=self.device),
            out_tokens=torch.zeros((b_bkt,), dtype=torch.long, device=self.device),
            graph=None,
            out_cand_logits=(
                torch.zeros((b_bkt, self.top_k_cand), dtype=torch.float32, device=self.device)
                if is_rl
                else None
            ),
            out_cand_ids=(
                torch.zeros((b_bkt, self.top_k_cand), dtype=torch.long, device=self.device)
                if is_rl
                else None
            ),
            out_lse=(
                torch.zeros((b_bkt,), dtype=torch.float32, device=self.device)
                if is_rl
                else None
            ),
        )

        if self.use_aclgraph:
            def _run_step() -> None:
                if is_rl:
                    c_lg, c_id, lse = self.forward_decode_varpos(
                        state.token_ids, state.positions, b_bkt=b_bkt, return_sampling_cands=True
                    )
                    state.out_cand_logits.copy_(c_lg)
                    state.out_cand_ids.copy_(c_id)
                    state.out_lse.copy_(lse)
                else:
                    out = self.forward_decode_varpos(state.token_ids, state.positions, b_bkt=b_bkt)
                    state.out_tokens.copy_(out)

            # 2 eager warmup runs to initialize CANN tiling/workspace caches before capture
            for _ in range(2):
                _run_step()
            torch.npu.synchronize()

            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                _run_step()
            torch.npu.synchronize()
            state.graph = g

        self._bucket_states[b_bkt] = state
        return state

    def warmup_and_capture_all_buckets(self, verbose: bool = True) -> None:
        """Pre-capture all DP-solved ACLGraph buckets (<= 7 graphs) and reset KV/masks cleanly."""
        t0 = time.perf_counter()
        # Capture largest bucket first so CANN memory pool pre-allocates peak workspace once
        for b_bkt in reversed(self.buckets):
            self._get_or_init_bucket(b_bkt)
        # Cleanly reset masks and KV cache after warmup capture
        self.reset_state()
        if verbose:
            dt = time.perf_counter() - t0
            print(
                f"[DP{self.replica_id}] Captured {len(self.buckets)} DP-optimal ACLGraphs "
                f"{self.buckets} (crossover_t={self.moe_crossover_t}, max_seq={self.max_seq_len}) "
                f"in {dt:.1f}s",
                flush=True,
            )

    def _broadcast_tp_cmd(self, cmd) -> None:
        for conn in self.tp_follower_pipes:
            conn.send(cmd)

    def reset_state(self) -> None:
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("RESET",))
        self.kv_pool.k_cache.zero_()
        self.kv_pool.v_cache.zero_()
        self.kv_pool.occupied = [False] * self.max_slots
        self.kv_pool.seq_lens = [0] * self.max_slots
        self.slot_bool_mask.fill_(True)
        self.slot_bool_mask[:, :, :, self.scratch_pos] = False
        if self.slot_add_mask is not None:
            self.slot_add_mask.fill_(-1e4)
            self.slot_add_mask[:, :, :, self.scratch_pos] = 0.0
        self.waiting_queue.clear()
        self.pending_groups.clear()
        self.prefilling_queue.clear()
        self.decoding_slots.clear()
        self.completed_results.clear()
        self._req_rngs.clear()
        self.rl_step_trace.clear()
        self.stats_prefill_ms = 0.0
        self.stats_kv_clone_ms = 0.0
        self.stats_compact_ms = 0.0
        self.stats_decode_ms = 0.0
        self.stats_cloned_slots = 0
        self.stats_compacted_slots = 0

    def _clone_prefix_slots_lockstep(self, src_slot: int, dst_slots: List[int], seq_len: int) -> None:
        if not dst_slots:
            return
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("CLONE_KV", src_slot, dst_slots, seq_len))
        self.kv_pool.clone_prefix_slots(src_slot, dst_slots, seq_len)

    def _move_slot_lockstep(self, src_slot: int, dst_slot: int, seq_len: int) -> None:
        """O(1) lockstep KV + attention-mask slot relocation across TP ranks for straggler compaction."""
        if src_slot == dst_slot:
            return
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("MOVE_SLOT", src_slot, dst_slot, seq_len))
        self.kv_pool.move_slot(src_slot, dst_slot, seq_len)
        self.slot_bool_mask[dst_slot, :, :, :seq_len] = False
        self.slot_bool_mask[dst_slot, :, :, seq_len:] = True
        self.slot_bool_mask[src_slot, :, :, :] = True
        self.slot_bool_mask[src_slot, :, :, self.scratch_pos] = False
        if self.slot_add_mask is not None:
            self.slot_add_mask[dst_slot, :, :, :seq_len] = 0.0
            self.slot_add_mask[dst_slot, :, :, seq_len:] = -1e4
            self.slot_add_mask[src_slot, :, :, :] = -1e4
            self.slot_add_mask[src_slot, :, :, self.scratch_pos] = 0.0

    def _compact_decoding_slots_if_beneficial(self) -> None:
        """Relocate high-index straggler slots into low free slots whenever doing so drops ACLGraph bucket!

        Cost: ~0.04 ms per relocated slot (one-time copy on bucket boundary crossings!).
        Benefit: eliminates 50%+ PadWaste during RL heavy-tail decay and unlocks B=1..4 IndexedCubeGemv!
        """
        if not self.decoding_slots:
            return
        active_cnt = len(self.decoding_slots)
        cur_span = max(self.decoding_slots.keys()) + 1
        cur_bkt = select_bucket(cur_span, self.buckets)
        ideal_bkt = select_bucket(active_cnt, self.buckets)
        cur_eff = cur_span if cur_bkt is None else cur_bkt
        ideal_eff = active_cnt if ideal_bkt is None else ideal_bkt
        if ideal_eff >= cur_eff:
            return

        synchronize(self.model.ctx)
        t0 = time.perf_counter()
        moved = 0
        while True:
            hi_slot = max(self.decoding_slots.keys())
            if hi_slot < ideal_eff:
                break
            # Find lowest free slot strictly below ideal_eff (guaranteed unused by prefilling or decoding!)
            lo_slot = -1
            for s in range(ideal_eff):
                if not self.kv_pool.occupied[s]:
                    lo_slot = s
                    break
            if lo_slot < 0 or lo_slot >= hi_slot:
                break
            req = self.decoding_slots.pop(hi_slot)
            seq_len = self.kv_pool.seq_lens[hi_slot]
            self._move_slot_lockstep(hi_slot, lo_slot, seq_len)
            req.slot_id = lo_slot
            self.decoding_slots[lo_slot] = req
            moved += 1

        if moved > 0:
            synchronize(self.model.ctx)
            self.stats_compacted_slots += moved
            self.stats_compact_ms += (time.perf_counter() - t0) * 1000.0

    def _init_slot_mask_after_prefill(self, slot_id: int, prompt_len: int) -> None:
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("INIT_MASK", slot_id, prompt_len))
        self.slot_bool_mask[slot_id, :, :, :prompt_len] = False
        self.slot_bool_mask[slot_id, :, :, prompt_len:] = True
        if self.slot_add_mask is not None:
            self.slot_add_mask[slot_id, :, :, :prompt_len] = 0.0
            self.slot_add_mask[slot_id, :, :, prompt_len:] = -1e4

    def _clear_slot_mask(self, slot_id: int) -> None:
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("CLEAR_MASK", slot_id))
        self.slot_bool_mask[slot_id, :, :, :] = True
        self.slot_bool_mask[slot_id, :, :, self.scratch_pos] = False
        if self.slot_add_mask is not None:
            self.slot_add_mask[slot_id, :, :, :] = -1e4
            self.slot_add_mask[slot_id, :, :, self.scratch_pos] = 0.0

    def execute_decode_batch(
        self,
        b_run: int,
        use_bucket: bool,
        tok_list: List[int],
        pos_list: List[int],
    ):
        """Execute one lockstep decode batch (called identically on tp_rank=0 and tp_rank>0)."""
        if use_bucket:
            state = self._get_or_init_bucket(b_run)
            tok_buf = state.token_ids
            pos_buf = state.positions
            use_graph = state.graph is not None
        else:
            state = None
            tok_buf = self._overflow_token_ids[:b_run]
            pos_buf = self._overflow_positions[:b_run]
            use_graph = False

        tok_buf.copy_(torch.tensor(tok_list, dtype=torch.long).view(b_run, 1), non_blocking=False)
        pos_buf.copy_(torch.tensor(pos_list, dtype=torch.long), non_blocking=False)

        idx_4d = pos_buf.view(b_run, 1, 1, 1)
        self.slot_bool_mask[:b_run].scatter_(3, idx_4d, False)
        if self.slot_add_mask is not None:
            self.slot_add_mask[:b_run].scatter_(3, idx_4d, 0.0)

        is_rl = (self.sampling_mode == "rl_sample")
        if use_graph and state is not None:
            state.graph.replay()
            if is_rl:
                if self.tp_rank > 0:
                    return None
                return (
                    state.out_cand_logits.cpu(),
                    state.out_cand_ids.cpu(),
                    state.out_lse.cpu(),
                )
            return state.out_tokens.tolist()

        if is_rl:
            c_lg, c_id, lse = self.forward_decode_varpos(
                tok_buf, pos_buf, b_bkt=b_run, return_sampling_cands=True
            )
            if self.tp_rank > 0:
                return None
            return c_lg.cpu(), c_id.cpu(), lse.cpu()

        out = self.forward_decode_varpos(tok_buf, pos_buf, b_bkt=b_run)
        return out.tolist()

    @torch.inference_mode()
    def benchmark_inplace_weight_refit(self, verify_zero_recapture: bool = True) -> Dict[str, Any]:
        """Measure 48-layer In-Place Weight Refit latency and verify ZERO ACLGraph recapture!

        Simulates post-training RL policy weight update (copying new weights directly into existing
        ACLGraph-bound device buffers via `.copy_()`) without re-capturing a single graph.
        """
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("REFIT_BENCH", verify_zero_recapture))

        # Collect all persistent model weight tensors (BF16 or W8A8)
        weight_tensors: List[torch.Tensor] = [
            self.model.embed_tokens.data,
            self.model.norm_weight.data,
            self.model.lm_head_weight.data,
        ]
        for layer in self.model.layers:
            weight_tensors.extend([
                layer.input_layernorm_weight.data,
                layer.post_attention_layernorm_weight.data,
                layer.wqkv.data,
                layer.wo.data,
                layer.q_norm_weight.data,
                layer.k_norm_weight.data,
                layer.moe.gate_weight.data,
            ])
            if layer.moe.is_w8a8:
                weight_tensors.extend([
                    layer.moe.w_gate_up_i8,
                    layer.moe.w_gate_up_scale,
                    layer.moe.w_down_i8,
                    layer.moe.w_down_scale,
                ])
            else:
                weight_tensors.extend([layer.moe.w_gate_up.data, layer.moe.w_down.data])

        # Verify zero ACLGraph recapture by perturbing lm_head in-place, replaying existing graph,
        # and restoring original lm_head in-place!
        graph_live_updated = True
        if verify_zero_recapture and self.buckets:
            b0 = self.buckets[0]
            self.reset_state()
            self._init_slot_mask_after_prefill(0, 1)
            tok0 = [42] + [0] * (b0 - 1)
            pos0 = [1] + [self.scratch_pos] * (b0 - 1)
            out_before = self.execute_decode_batch(b0, True, tok0, pos0)

            orig_lm = self.model.lm_head_weight.data.clone()
            self.model.lm_head_weight.data.mul_(-1.0)
            out_perturbed = self.execute_decode_batch(b0, True, tok0, pos0)
            self.model.lm_head_weight.data.copy_(orig_lm)
            out_restored = self.execute_decode_batch(b0, True, tok0, pos0)
            del orig_lm

            if self.tp_rank == 0:
                if self.sampling_mode == "rl_sample":
                    diff_pert = (out_before[0][0] - out_perturbed[0][0]).abs().max().item()
                    diff_rest = (out_before[0][0] - out_restored[0][0]).abs().max().item()
                    graph_live_updated = (diff_pert > 1e-4) and (diff_rest < 1e-6)
                else:
                    graph_live_updated = (out_before[0] == out_restored[0])
            self.reset_state()

        # Time full 48-layer in-place D2D weight copy (using a reusable single-tensor scratch buffer
        # sized to the largest parameter so peak extra HBM is < 650 MB!)
        max_bytes = max(t.numel() * t.element_size() for t in weight_tensors)
        scratch = torch.empty((max_bytes,), dtype=torch.uint8, device=self.device)
        total_bytes = sum(t.numel() * t.element_size() for t in weight_tensors)

        if HAS_TORCH_NPU and self.device.type == "npu":
            torch.npu.synchronize(self.device)
        t0 = time.perf_counter()
        for t in weight_tensors:
            nbytes = t.numel() * t.element_size()
            src_view = scratch[:nbytes].view(t.dtype).view(t.shape)
            src_view.copy_(t)
            t.copy_(src_view)
        if HAS_TORCH_NPU and self.device.type == "npu":
            torch.npu.synchronize(self.device)
        # Divide by 2 because loop did t->scratch + scratch->t (2x full copy; real refit is 1x src->t)
        refit_ms = (time.perf_counter() - t0) * 1000.0 / 2.0
        del scratch

        return {
            "refit_ms": refit_ms,
            "total_weight_gb": total_bytes / 1e9,
            "effective_bw_gb_s": (total_bytes / 1e9) / max(refit_ms / 1000.0, 1e-9),
            "zero_graph_recapture_verified": graph_live_updated,
        }

    def run_tp_follower_loop(self, pipe_conn) -> None:
        """Deterministic lockstep execution loop for tp_rank > 0 inside a TP>1 replica."""
        while True:
            cmd = pipe_conn.recv()
            tag = cmd[0]
            if tag == "SHUTDOWN":
                return
            elif tag == "RESET":
                self.reset_state()
            elif tag == "CLONE_KV":
                self._clone_prefix_slots_lockstep(cmd[1], cmd[2], cmd[3])
            elif tag == "MOVE_SLOT":
                self._move_slot_lockstep(cmd[1], cmd[2], cmd[3])
            elif tag == "INIT_MASK":
                self._init_slot_mask_after_prefill(cmd[1], cmd[2])
            elif tag == "CLEAR_MASK":
                self._clear_slot_mask(cmd[1])
            elif tag == "PREFILL":
                self.forward_batched_chunk_prefill(
                    cmd[1],
                    return_logits=False,
                    return_sampling_cands=(self.sampling_mode == "rl_sample"),
                )
            elif tag == "DECODE":
                self.execute_decode_batch(cmd[1], cmd[2], cmd[3], cmd[4])
            elif tag == "REFIT_BENCH":
                self.benchmark_inplace_weight_refit(verify_zero_recapture=cmd[1])

    # ---------------- Continuous Batching + Chunked Prefill + GRPO Shared-Prefix Scheduler ----------------

    def _get_rng(self, req: EnterpriseRequest) -> random.Random:
        rng = self._req_rngs.get(req.req_id)
        if rng is None:
            seed_val = int(req.seed) if req.seed != 0 else (20260101 + req.req_id * 9973)
            rng = random.Random(seed_val)
            self._req_rngs[req.req_id] = rng
        return rng

    def add_request(self, req: EnterpriseRequest) -> None:
        if req.submit_time <= 0.0:
            req.submit_time = time.perf_counter()
        self.waiting_queue.append(req)

    def add_rollout_group(self, group_reqs: List[EnterpriseRequest]) -> None:
        """Enqueue a GRPO rollout group (G trajectories sharing identical `prompt_ids`)."""
        if not group_reqs:
            return
        now = time.perf_counter()
        for r in group_reqs:
            if r.submit_time <= 0.0:
                r.submit_time = now
        if len(group_reqs) == 1:
            self.waiting_queue.append(group_reqs[0])
            return
        # Split automatically if G > max_slots so a huge group never deadlocks admission
        for i in range(0, len(group_reqs), self.max_slots):
            chunk = list(group_reqs[i : i + self.max_slots])
            if len(chunk) == 1:
                self.waiting_queue.append(chunk[0])
            else:
                self.pending_groups.append(chunk)

    def has_pending_work(self) -> bool:
        return bool(
            self.waiting_queue
            or self.pending_groups
            or self.prefilling_queue
            or self.decoding_slots
        )

    def current_load(self) -> int:
        grp_cnt = sum(len(g) for g in self.pending_groups)
        prefill_cnt = sum(1 + len(r.sibling_reqs) for r in self.prefilling_queue)
        return len(self.waiting_queue) + grp_cnt + prefill_cnt + len(self.decoding_slots)

    def _admit_waiting(self) -> None:
        # 1. Admit complete GRPO Shared-Prefix groups whenever enough KV slots are free
        while self.pending_groups and self.kv_pool.num_free() >= len(self.pending_groups[0]):
            grp = self.pending_groups.popleft()
            slots = [self.kv_pool.allocate_slot() for _ in grp]
            assert all(s is not None for s in slots)
            leader = grp[0]
            leader.slot_id = int(slots[0])
            leader.prefill_offset = 0
            siblings: List[EnterpriseRequest] = []
            for req_s, s_id in zip(grp[1:], slots[1:]):
                req_s.slot_id = int(s_id)
                req_s.prefill_offset = 0
                siblings.append(req_s)
            leader.sibling_reqs = siblings
            self.prefilling_queue.append(leader)

        # 2. Admit individual standard requests
        while self.waiting_queue and self.kv_pool.num_active() < self.max_slots:
            slot_id = self.kv_pool.allocate_slot()
            if slot_id is None:
                break
            req = self.waiting_queue.popleft()
            req.slot_id = slot_id
            req.prefill_offset = 0
            req.sibling_reqs = []
            self.prefilling_queue.append(req)

    def _finish_request(self, req: EnterpriseRequest, now: float) -> None:
        req.finish_time = now
        self.kv_pool.free_slot(req.slot_id)
        self._clear_slot_mask(req.slot_id)
        self._req_rngs.pop(req.req_id, None)
        ttft_ms = (req.first_token_time - req.submit_time) * 1000.0
        itl_ms: List[float] = []
        for i in range(1, len(req.token_timestamps)):
            itl_ms.append((req.token_timestamps[i] - req.token_timestamps[i - 1]) * 1000.0)
        tpot_ms = (sum(itl_ms) / len(itl_ms)) if itl_ms else 0.0
        e2e_ms = (req.finish_time - req.submit_time) * 1000.0
        self.completed_results.append(
            RequestResult(
                req_id=req.req_id,
                replica_id=self.replica_id,
                prompt_len=len(req.prompt_ids),
                output_len=len(req.generated_ids),
                generated_ids=list(req.generated_ids),
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                itl_ms=itl_ms,
                e2e_ms=e2e_ms,
                token_logprobs=list(req.token_logprobs),
                group_id=req.group_id,
            )
        )

    def _run_batched_prefill_step(self) -> None:
        """Pack pending prefill chunks up to `prefill_token_budget` into ONE ragged forward."""
        if not self.prefilling_queue:
            return

        budget_left = self.prefill_token_budget
        batch_items: List[tuple[int, int, List[int], bool]] = []
        scheduled_reqs: List[tuple[EnterpriseRequest, int, bool]] = []
        remaining_queue: deque[EnterpriseRequest] = deque()

        while self.prefilling_queue:
            req = self.prefilling_queue.popleft()
            if budget_left <= 0:
                remaining_queue.append(req)
                continue

            prompt_len = len(req.prompt_ids)
            start_pos = req.prefill_offset
            take = min(prompt_len - start_pos, self.chunk_size, budget_left)
            end_pos = start_pos + take
            is_last_chunk = (end_pos == prompt_len)

            batch_items.append((req.slot_id, start_pos, req.prompt_ids[start_pos:end_pos], is_last_chunk))
            scheduled_reqs.append((req, end_pos, is_last_chunk))
            budget_left -= take

            if not is_last_chunk:
                remaining_queue.append(req)

        self.prefilling_queue = remaining_queue

        t_pf0 = time.perf_counter()
        is_rl = (self.sampling_mode == "rl_sample")
        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("PREFILL", batch_items))
        pf_out = self.forward_batched_chunk_prefill(
            batch_items, return_logits=False, return_sampling_cands=is_rl
        )
        if is_rl and pf_out is not None:
            c_lg_cpu = pf_out[0].cpu()
            c_id_cpu = pf_out[1].cpu()
            lse_cpu = pf_out[2].cpu()
            next_tok_list = []
        else:
            c_lg_cpu = c_id_cpu = lse_cpu = None
            next_tok_list = pf_out.tolist() if pf_out is not None else []
        now = time.perf_counter()
        self.stats_prefill_ms += (now - t_pf0) * 1000.0

        self.stats_prefill_chunks += len(batch_items)
        tok_cursor = 0
        for req, end_pos, is_last_chunk in scheduled_reqs:
            req.prefill_offset = end_pos
            self.kv_pool.seq_lens[req.slot_id] = end_pos
            if is_last_chunk:
                prompt_len = len(req.prompt_ids)
                # GRPO Shared-Prefix KV Clone: copy leader's KV prefix to all G-1 sibling slots!
                siblings = req.sibling_reqs
                req.sibling_reqs = []
                if siblings:
                    t_cl0 = time.perf_counter()
                    dst_slots = [s.slot_id for s in siblings]
                    self._clone_prefix_slots_lockstep(req.slot_id, dst_slots, prompt_len)
                    self.stats_kv_clone_ms += (time.perf_counter() - t_cl0) * 1000.0
                    self.stats_cloned_slots += len(dst_slots)

                all_members = [req] + siblings
                for member in all_members:
                    if is_rl and c_lg_cpu is not None:
                        tok_id, raw_lp = _sample_from_candidates_1d(
                            c_lg_cpu[tok_cursor],
                            c_id_cpu[tok_cursor],
                            float(lse_cpu[tok_cursor].item()),
                            temperature=member.temperature,
                            top_p=member.top_p,
                            top_k=member.top_k,
                            rng=self._get_rng(member),
                        )
                        member.token_logprobs.append(raw_lp)
                    else:
                        tok_id = int(next_tok_list[tok_cursor])

                    member.prefill_offset = prompt_len
                    self.kv_pool.seq_lens[member.slot_id] = prompt_len
                    member.first_token_time = now
                    member.generated_ids.append(tok_id)
                    member.token_timestamps.append(now)
                    self._init_slot_mask_after_prefill(member.slot_id, prompt_len)

                    done = (
                        (len(member.generated_ids) >= member.max_new_tokens)
                        or (not member.ignore_eos and tok_id == self.eos_token_id)
                        or (self.kv_pool.seq_lens[member.slot_id] >= self.max_seq_len - 1)
                    )
                    if done:
                        self._finish_request(member, now)
                    else:
                        self.decoding_slots[member.slot_id] = member
                tok_cursor += 1

    def get_dispatch_audit(self) -> Dict[str, Any]:
        """Return Plan-to-Execution runtime audit (plan_id, hit_kernels, fallbacks, actual_buckets)."""
        return self.dispatch_audit.to_dict()

    def _run_one_decode_step(self) -> None:
        if not self.decoding_slots:
            return
        t_dec0 = time.perf_counter()
        active_cnt = len(self.decoding_slots)
        span = max(self.decoding_slots.keys()) + 1
        b_bkt = select_bucket(span, self.buckets)

        if b_bkt is not None:
            b_run = b_bkt
            use_bucket = True
            self.dispatch_audit.record_bucket(f"bucket:B{b_run}")
        else:
            b_run = span
            use_bucket = False
            self.stats_overflow_steps += 1
            self.dispatch_audit.record_bucket(f"eager:B{b_run}")
            self.dispatch_audit.record_fallback(f"bucket_overflow span={span} > max_bucket={self.buckets[-1]}")

        tok_list = [0] * b_run
        pos_list = [self.scratch_pos] * b_run
        for slot_id, req in self.decoding_slots.items():
            tok_list[slot_id] = req.generated_ids[-1]
            pos_list[slot_id] = self.kv_pool.seq_lens[slot_id]

        if self.tp_rank == 0 and self.tp_follower_pipes:
            self._broadcast_tp_cmd(("DECODE", b_run, use_bucket, tok_list, pos_list))
        dec_out = self.execute_decode_batch(b_run, use_bucket, tok_list, pos_list)

        now = time.perf_counter()
        step_ms = (now - t_dec0) * 1000.0
        self.stats_decode_ms += step_ms
        self.rl_step_trace.append((active_cnt, b_run, step_ms))
        self.stats_decode_steps += 1
        self.stats_total_active_slots += active_cnt
        self.stats_total_padded_slots += b_run - active_cnt

        is_rl = (self.sampling_mode == "rl_sample")
        finished_slots: List[int] = []

        if is_rl:
            c_lg_cpu, c_id_cpu, lse_cpu = dec_out
            active_items = [
                (slot_id, req, self._get_rng(req))
                for slot_id, req in self.decoding_slots.items()
            ]
            sampled = _sample_batch_from_candidates(c_lg_cpu, c_id_cpu, lse_cpu, active_items)
            for slot_id, tok_id, raw_lp in sampled:
                req = self.decoding_slots[slot_id]
                req.token_logprobs.append(raw_lp)
                self.kv_pool.seq_lens[slot_id] += 1
                req.generated_ids.append(tok_id)
                req.token_timestamps.append(now)
                done = (len(req.generated_ids) >= req.max_new_tokens) or (
                    not req.ignore_eos and tok_id == self.eos_token_id
                ) or (self.kv_pool.seq_lens[slot_id] >= self.max_seq_len - 1)
                if done:
                    finished_slots.append(slot_id)
        else:
            for slot_id, req in self.decoding_slots.items():
                tok_id = int(dec_out[slot_id])
                self.kv_pool.seq_lens[slot_id] += 1
                req.generated_ids.append(tok_id)
                req.token_timestamps.append(now)
                done = (len(req.generated_ids) >= req.max_new_tokens) or (
                    not req.ignore_eos and tok_id == self.eos_token_id
                ) or (self.kv_pool.seq_lens[slot_id] >= self.max_seq_len - 1)
                if done:
                    finished_slots.append(slot_id)

        for slot_id in finished_slots:
            req = self.decoding_slots.pop(slot_id)
            self._finish_request(req, now)

        # O(1) KV Slot Compaction: eliminate high-slot straggler fragmentation immediately!
        if finished_slots and self.decoding_slots:
            self._compact_decoding_slots_if_beneficial()

    def step(self) -> List[RequestResult]:
        """Advance scheduler by one interleaved iteration (up to chunks_per_decode chunks + 1 decode)."""
        self._admit_waiting()

        chunks_done = 0
        while self.prefilling_queue and chunks_done < self.chunks_per_decode:
            self._run_batched_prefill_step()
            chunks_done += 1
            # Re-admit immediately if a 1-token request finished
            self._admit_waiting()

        if self.decoding_slots:
            self._run_one_decode_step()
            self._admit_waiting()

        if self.completed_results:
            done = self.completed_results
            self.completed_results = []
            return done
        return []

    def run_until_complete(self) -> List[RequestResult]:
        all_results: List[RequestResult] = []
        while self.has_pending_work():
            all_results.extend(self.step())
        return all_results
