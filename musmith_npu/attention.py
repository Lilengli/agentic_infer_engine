"""Qwen3-MoE Attention primitives: QK-RMSNorm, RoPE, Prefill & ACLGraph-safe Decode Attention."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import torch_npu
    HAS_TORCH_NPU = True
except Exception:
    torch_npu = None
    HAS_TORCH_NPU = False


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if HAS_TORCH_NPU and x.device.type == "npu":
        out, _ = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
        return out
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * weight.float()).to(orig_dtype)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (normed_x, updated_residual)."""
    if residual is None:
        return rms_norm(x, weight, eps), x
    if HAS_TORCH_NPU and x.device.type == "npu":
        y, _, new_res = torch_npu.npu_add_rms_norm(x, residual, weight, epsilon=eps)
        return y, new_res
    new_res = x + residual
    return rms_norm(new_res, weight, eps), new_res


class RotaryEmbedding:
    """Precomputed RoPE cos/sin cache on device (ACLGraph-safe via index_select)."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        rope_theta: float,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # [max_seq_len, head_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq_len, head_dim]
        self.cos_cache = emb.cos().to(dtype)
        self.sin_cache = emb.sin().to(dtype)

    def get_cos_sin_prefill(self, start_pos: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        # [1, 1, S, D] for BNSD layout
        cos = self.cos_cache[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cache[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin

    def get_cos_sin_decode(self, pos_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_index: [1] int64 device tensor -> [1, 1, 1, D]
        cos = self.cos_cache.index_select(0, pos_index).unsqueeze(0).unsqueeze(0)
        sin = self.sin_cache.index_select(0, pos_index).unsqueeze(0).unsqueeze(0)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply standard NeoX-style RoPE on BNSD tensors [B, N, S, D].

    Uses fused CANN `npu_rotary_mul` when B*N <= 128; automatically falls back to exact vector
    RoPE when B*N > 128 to avoid CANN `aclnnRotaryPositionEmbeddingV2` `DoRotateHalfTiling`
    EZ1008 failure on large BNSD batch*head products (e.g., B>=8 with N=32 on TP=1)!
    """
    use_npu_rotary = (
        HAS_TORCH_NPU
        and q.device.type == "npu"
        and hasattr(torch_npu, "npu_rotary_mul")
        and (q.shape[-1] % 16 == 0)
    )
    if use_npu_rotary and (q.shape[0] * q.shape[1] <= 128):
        q_embed = torch_npu.npu_rotary_mul(q, cos, sin)
    else:
        q_embed = (q * cos) + (_rotate_half(q) * sin)

    if use_npu_rotary and (k.shape[0] * k.shape[1] <= 128):
        k_embed = torch_npu.npu_rotary_mul(k, cos, sin)
    else:
        k_embed = (k * cos) + (_rotate_half(k) * sin)

    return q_embed, k_embed


_CACHED_CAUSAL_MASK_2048: dict[torch.device, torch.Tensor] = {}


def _get_cached_causal_mask_2048(device: torch.device) -> torch.Tensor:
    m = _CACHED_CAUSAL_MASK_2048.get(device)
    if m is None:
        m = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
        _CACHED_CAUSAL_MASK_2048[device] = m
    return m


def prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    backend: str = "auto",
) -> torch.Tensor:
    """Causal prefill attention on BNSD tensors: q [B, Nq, S, D], k/v [B, Nkv, S_kv, D]."""
    scale = 1.0 / math.sqrt(head_dim)
    bsz, _, s_q, _ = q.shape
    s_kv = k.shape[2]

    if backend in ("auto", "pfa") and HAS_TORCH_NPU and q.device.type == "npu":
        if hasattr(torch_npu, "npu_prompt_flash_attention") and s_kv >= s_q:
            if s_q == s_kv:
                # Scenario-1 V2 (Stage-5B backport): CANN sparse_mode=2 skips upper-triangle FLOPs (2x faster!)
                # using one cached 2048x2048 mask (eliminates 48 mask allocations per Prefill!).
                try:
                    return torch_npu.npu_prompt_flash_attention(
                        q,
                        k,
                        v,
                        atten_mask=_get_cached_causal_mask_2048(q.device),
                        num_heads=num_q_heads,
                        num_key_value_heads=num_kv_heads,
                        input_layout="BNSD",
                        scale_value=scale,
                        sparse_mode=2,
                    )
                except Exception:
                    pass
            # Exact causal mask for multi-token verify/chunked prefill (s_kv > s_q) or sparse_mode=2 fallback:
            # True means masked out in CANN PFA; query i attends to keys 0 .. (s_kv - s_q + i).
            atten_mask = torch.triu(
                torch.ones((s_q, s_kv), dtype=torch.bool, device=q.device),
                diagonal=(s_kv - s_q + 1),
            )
            return torch_npu.npu_prompt_flash_attention(
                q,
                k,
                v,
                atten_mask=atten_mask,
                num_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                scale_value=scale,
                sparse_mode=0,
            )

    # Exact PyTorch SDPA fallback (supports GQA natively via repeat_interleave)
    if num_q_heads != num_kv_heads:
        repeat = num_q_heads // num_kv_heads
        k_exp = k.repeat_interleave(repeat, dim=1)
        v_exp = v.repeat_interleave(repeat, dim=1)
    else:
        k_exp, v_exp = k, v

    if s_q == s_kv:
        return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
    if s_q == 1:
        return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=scale)
    # Multi-token verification / chunked prefill (1 < s_q < s_kv): exact causal offset mask (True = attend in PyTorch SDPA)
    sdpa_mask = ~torch.triu(
        torch.ones((s_q, s_kv), dtype=torch.bool, device=q.device),
        diagonal=(s_kv - s_q + 1),
    )
    return F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=sdpa_mask, scale=scale)


def decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_bool_mask_static: torch.Tensor,
    kv_mask_static: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    backend: str = "auto",
    kv_window: Optional[int] = None,
) -> torch.Tensor:
    """ACLGraph-safe single-token decode attention over static KV cache (zero D2H sync!).

    Args:
        q: [B, Nq, 1, D]
        k_cache, v_cache: [B, Nkv, max_seq_len, D]
        kv_bool_mask_static: [1, 1, 1, max_seq_len] bool NPU tensor (True = masked, False = valid).
        kv_mask_static: [1, 1, 1, max_seq_len] float32 additive mask (0 for valid, -1e4 for pad).
        kv_window: optional static host int bounding valid KV scan length (avoids scanning full 4096!).
    """
    scale = 1.0 / math.sqrt(head_dim)

    if backend in ("auto", "fia") and HAS_TORCH_NPU and q.device.type == "npu":
        if hasattr(torch_npu, "npu_fused_infer_attention_score"):
            kwargs = dict(
                atten_mask=kv_bool_mask_static,
                num_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                scale=scale,
                sparse_mode=0,
            )
            if kv_window is not None and kv_window < k_cache.shape[2]:
                # Static host Python list -> ZERO LocalScalarDenseNpu D2H sync, ACLGraph-safe!
                kwargs["actual_seq_lengths_kv"] = [int(kv_window)] * q.shape[0]
            out, _ = torch_npu.npu_fused_infer_attention_score(q, k_cache, v_cache, **kwargs)
            return out

    # Universal ACLGraph-safe exact GQA fallback (uses static kv_mask_static, zero dynamic shapes!)
    if num_q_heads != num_kv_heads:
        repeat = num_q_heads // num_kv_heads
        k_exp = k_cache.repeat_interleave(repeat, dim=1)
        v_exp = v_cache.repeat_interleave(repeat, dim=1)
    else:
        k_exp, v_exp = k_cache, v_cache

    scores = torch.matmul(q.float(), k_exp.float().transpose(-1, -2)) * scale
    scores = scores + kv_mask_static.float()
    probs = torch.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(probs, v_exp)
