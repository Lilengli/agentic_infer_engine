"""48-layer Qwen3-30B-A3B TP=4 Model (Specialized for Scenario 1: B=1..4)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
    decode_attention,
    fused_add_rms_norm,
    prefill_attention,
    rms_norm,
)
from .config import Qwen3MoEConfig
from .dist_utils import DistContext, all_gather_concat, all_reduce_sum
from .kernels import get_kernel, load_custom_kernels
from .kv_cache import StaticKVCache
from .moe import SpecializedQwen3MoE, dynamic_quant_per_token, quant_linear


class Qwen3MoELayer(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3MoEConfig,
        ctx: DistContext,
        dtype: torch.dtype,
        attn_backend: str = "auto",
        moe_decode_impl: str = "cube_gmm",
        quant: str = "bf16",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.ctx = ctx
        self.attn_backend = attn_backend
        self.quant = quant
        self.is_w8a8 = (quant == "w8a8")

        tp = ctx.world_size
        assert cfg.num_attention_heads % tp == 0
        assert cfg.num_key_value_heads % tp == 0

        self.local_q_heads = cfg.num_attention_heads // tp
        self.local_kv_heads = cfg.num_key_value_heads // tp
        self.head_dim = cfg.head_dim
        self.q_local_dim = self.local_q_heads * self.head_dim
        self.kv_local_dim = self.local_kv_heads * self.head_dim
        self.eps = cfg.rms_norm_eps

        dev = ctx.device
        # LayerNorms
        self.input_layernorm_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, dtype=dtype, device=dev), requires_grad=False
        )
        self.post_attention_layernorm_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, dtype=dtype, device=dev), requires_grad=False
        )

        # Keep tiny Attention QKV & O projections in BF16 (faster than W8A8 at B=1..4 on 910B2C!)
        self.wqkv = nn.Parameter(
            torch.empty(
                (self.q_local_dim + 2 * self.kv_local_dim, cfg.hidden_size),
                dtype=dtype,
                device=dev,
            ),
            requires_grad=False,
        )
        self.wo = nn.Parameter(
            torch.empty((cfg.hidden_size, self.q_local_dim), dtype=dtype, device=dev),
            requires_grad=False,
        )

        # Qwen3 per-head Q/K RMSNorm
        self.q_norm_weight = nn.Parameter(
            torch.empty(self.head_dim, dtype=dtype, device=dev), requires_grad=False
        )
        self.k_norm_weight = nn.Parameter(
            torch.empty(self.head_dim, dtype=dtype, device=dev), requires_grad=False
        )

        # Specialized MoE (BF16 or W8A8 — 95%+ of model weights!)
        self.moe = SpecializedQwen3MoE(
            hidden_size=cfg.hidden_size,
            moe_intermediate_size=cfg.moe_intermediate_size,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            norm_topk_prob=cfg.norm_topk_prob,
            ctx=ctx,
            dtype=dtype,
            decode_impl=moe_decode_impl,
            quant=quant,
        )

    def _proj_qkv(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.wqkv)

    def _proj_o(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.wo)

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: StaticKVCache,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape

        # 1. Input RMSNorm (fused with previous residual)
        normed, residual = fused_add_rms_norm(
            hidden_states, residual, self.input_layernorm_weight, self.eps
        )

        # 2. Fused QKV projection -> [B, S, q_local + 2*kv_local]
        qkv = self._proj_qkv(normed)
        q, k, v = torch.split(qkv, [self.q_local_dim, self.kv_local_dim, self.kv_local_dim], dim=-1)

        # Reshape to [B, S, N, D] for per-head QK-RMSNorm, then transpose to BNSD [B, N, S, D]
        q = rms_norm(q.view(bsz, seq_len, self.local_q_heads, self.head_dim), self.q_norm_weight, self.eps)
        k = rms_norm(k.view(bsz, seq_len, self.local_kv_heads, self.head_dim), self.k_norm_weight, self.eps)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.view(bsz, seq_len, self.local_kv_heads, self.head_dim).transpose(1, 2)

        # 3. RoPE + Static KV Cache Write
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k_full, v_full = kv_cache.update_prefill(self.layer_idx, k, v, start_pos=start_pos)

        # 4. Prefill Attention + O Proj + TP AllReduce
        attn_out = prefill_attention(
            q, k_full, v_full,
            num_q_heads=self.local_q_heads,
            num_kv_heads=self.local_kv_heads,
            head_dim=self.head_dim,
            backend=self.attn_backend,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_local_dim)
        attn_out = self._proj_o(attn_out)
        attn_out = all_reduce_sum(attn_out, self.ctx)

        # 5. Post-Attention RMSNorm + MoE
        normed_moe, residual = fused_add_rms_norm(
            attn_out, residual, self.post_attention_layernorm_weight, self.eps
        )
        moe_out = self.moe(normed_moe, is_decode=False)
        return moe_out, residual

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        kv_cache: StaticKVCache,
        pos_index: torch.Tensor,
        kv_bool_mask_static: torch.Tensor,
        kv_mask_static: torch.Tensor,
        kv_window: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ACLGraph-safe single-token decode layer forward (hidden_states: [B, 1, H])."""
        bsz = hidden_states.shape[0]

        # 1. Fused Add + Input RMSNorm
        normed, residual = fused_add_rms_norm(
            hidden_states, residual, self.input_layernorm_weight, self.eps
        )

        # 2. Fused QKV projection -> [B, 1, q_local + 2*kv_local]
        qkv = self._proj_qkv(normed)

        # 3. QK-Norm + RoPE + Static KV Scatter (Stage-2 Agent Fused Ascend C Kernel when available!)
        fused_qk_rope_kv = get_kernel("fused_qk_norm_rope_kv_scatter")
        if fused_qk_rope_kv is not None and qkv.device.type == "npu" and qkv.dtype == torch.bfloat16:
            k_cache = kv_cache.k_cache[self.layer_idx, :bsz]
            v_cache = kv_cache.v_cache[self.layer_idx, :bsz]
            q = fused_qk_rope_kv(
                qkv.view(bsz, -1),
                self.q_norm_weight,
                self.k_norm_weight,
                cos_table,
                sin_table,
                pos_index,
                k_cache,
                v_cache,
            )
        else:
            q, k, v = torch.split(qkv, [self.q_local_dim, self.kv_local_dim, self.kv_local_dim], dim=-1)
            q = rms_norm(q.view(bsz, 1, self.local_q_heads, self.head_dim), self.q_norm_weight, self.eps).transpose(1, 2)
            k = rms_norm(k.view(bsz, 1, self.local_kv_heads, self.head_dim), self.k_norm_weight, self.eps).transpose(1, 2)
            v = v.view(bsz, 1, self.local_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_cache, v_cache = kv_cache.update_decode_static(self.layer_idx, k, v, pos_index, bsz=bsz)

        # 4. Decode Attention + O Proj + TP AllReduce
        attn_out = decode_attention(
            q,
            k_cache,
            v_cache,
            kv_bool_mask_static=kv_bool_mask_static,
            kv_mask_static=kv_mask_static,
            num_q_heads=self.local_q_heads,
            num_kv_heads=self.local_kv_heads,
            head_dim=self.head_dim,
            backend=self.attn_backend,
            kv_window=kv_window,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.q_local_dim)
        attn_out = self._proj_o(attn_out)
        attn_out = all_reduce_sum(attn_out, self.ctx)

        # 5. Fused Add + Post-Attn RMSNorm + Zero-Skip Compact MoE
        normed_moe, residual = fused_add_rms_norm(
            attn_out, residual, self.post_attention_layernorm_weight, self.eps
        )
        moe_out = self.moe(normed_moe, is_decode=True)
        return moe_out, residual


class Qwen3MoEModel(nn.Module):
    def __init__(
        self,
        cfg: Qwen3MoEConfig,
        ctx: DistContext,
        max_seq_len: int = 8192,
        dtype: torch.dtype = torch.bfloat16,
        attn_backend: str = "auto",
        moe_decode_impl: str = "cube_gmm",
        quant: str = "bf16",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.ctx = ctx
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.quant = quant
        self.is_w8a8 = (quant == "w8a8")
        self.vocab_local = cfg.vocab_size // ctx.world_size

        dev = ctx.device
        self.embed_tokens = nn.Parameter(
            torch.empty((cfg.vocab_size, cfg.hidden_size), dtype=dtype, device=dev),
            requires_grad=False,
        )
        self.layers = nn.ModuleList(
            [
                Qwen3MoELayer(
                    layer_idx=i,
                    cfg=cfg,
                    ctx=ctx,
                    dtype=dtype,
                    attn_backend=attn_backend,
                    moe_decode_impl=moe_decode_impl,
                    quant=quant,
                )
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, dtype=dtype, device=dev), requires_grad=False
        )
        # Keep LM Head in BF16 (avoids CANN npu_quant_matmul N>65535 +4.86ms/+8.5ms bug!)
        self.lm_head_weight = nn.Parameter(
            torch.empty((self.vocab_local, cfg.hidden_size), dtype=dtype, device=dev),
            requires_grad=False,
        )

        self.rotary = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=max_seq_len,
            rope_theta=cfg.rope_theta,
            dtype=dtype,
            device=dev,
        )

    def _lm_head_local(self, last_hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(last_hidden, self.lm_head_weight)

    def _lm_head_greedy(self, last_hidden: torch.Tensor) -> torch.Tensor:
        """Vocab-sharded greedy argmax: exchanges only [B, 1] val+idx instead of 151K logits."""
        local_logits = self._lm_head_local(last_hidden)  # [B, vocab_local]
        local_vals, local_idx = local_logits.max(dim=-1, keepdim=True)
        global_idx = local_idx + (self.ctx.rank * self.vocab_local)

        if self.ctx.world_size == 1:
            return global_idx.squeeze(-1)

        all_vals = all_gather_concat(local_vals, self.ctx, dim=-1)  # [B, TP]
        all_idx = all_gather_concat(global_idx, self.ctx, dim=-1)   # [B, TP]
        best_rank = all_vals.argmax(dim=-1, keepdim=True)           # [B, 1]
        return all_idx.gather(-1, best_rank).squeeze(-1)            # [B]

    def _lm_head_full_logits(self, last_hidden: torch.Tensor) -> torch.Tensor:
        local_logits = self._lm_head_local(last_hidden)
        return all_gather_concat(local_logits, self.ctx, dim=-1)

    def _lm_head_topk_for_sampling(
        self,
        last_hidden: torch.Tensor,
        top_k_cand: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ACLGraph-safe vocab-sharded Top-K candidates + exact full-vocab logsumexp for RL sampling.

        Exchanges ONLY [B, top_k_cand] values/indices + [B, 1] logsumexp across TP ranks (~10 KB vs
        600 KB full-vocab all_gather!) while preserving the EXACT full-151,936-vocab logsumexp
        denominator for PPO/GRPO per-token logprobs!

        Returns:
            cand_logits: [B, k_eff] float32 descending logits
            cand_ids:    [B, k_eff] int64 global vocab token IDs
            global_lse:  [B] float32 exact logsumexp over full vocab_size
        """
        local_logits = self._lm_head_local(last_hidden).float()  # [B, vocab_local]
        k_eff = min(int(top_k_cand), int(local_logits.shape[-1]))
        local_lse = torch.logsumexp(local_logits, dim=-1, keepdim=True)  # [B, 1]
        local_vals, local_idx = torch.topk(local_logits, k=k_eff, dim=-1, sorted=True)
        global_idx = local_idx + (self.ctx.rank * self.vocab_local)

        if self.ctx.world_size == 1:
            return local_vals, global_idx, local_lse.squeeze(-1)

        all_lse = all_gather_concat(local_lse, self.ctx, dim=-1)     # [B, TP]
        global_lse = torch.logsumexp(all_lse, dim=-1)                # [B]
        all_vals = all_gather_concat(local_vals, self.ctx, dim=-1)   # [B, TP * k_eff]
        all_idx = all_gather_concat(global_idx, self.ctx, dim=-1)    # [B, TP * k_eff]
        top_vals, top_pos = torch.topk(all_vals, k=k_eff, dim=-1, sorted=True)
        top_ids = all_idx.gather(-1, top_pos)
        return top_vals, top_ids, global_lse

    @torch.inference_mode()
    def forward_prefill(
        self,
        input_ids: torch.Tensor,
        kv_cache: StaticKVCache,
        start_pos: int = 0,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Prefill forward: input_ids [B, S] -> next_token [B] (or full logits [B, V])."""
        seq_len = input_ids.shape[1]
        hidden = F.embedding(input_ids, self.embed_tokens)
        residual: Optional[torch.Tensor] = None
        cos, sin = self.rotary.get_cos_sin_prefill(start_pos, seq_len)

        for layer in self.layers:
            hidden, residual = layer.forward_prefill(
                hidden, residual, cos, sin, kv_cache, start_pos=start_pos
            )

        hidden, _ = fused_add_rms_norm(hidden, residual, self.norm_weight, self.cfg.rms_norm_eps)
        last_hidden = hidden[:, -1, :]  # [B, H]
        if return_logits:
            return self._lm_head_full_logits(last_hidden)
        return self._lm_head_greedy(last_hidden)

    @torch.inference_mode()
    def forward_decode(
        self,
        token_ids: torch.Tensor,
        kv_cache: StaticKVCache,
        pos_index: torch.Tensor,
        kv_bool_mask_static: torch.Tensor,
        kv_mask_static: torch.Tensor,
        return_logits: bool = False,
        kv_window: Optional[int] = None,
    ) -> torch.Tensor:
        """ACLGraph-safe single-token decode forward: token_ids [B, 1] -> next_token [B]."""
        hidden = F.embedding(token_ids, self.embed_tokens)
        residual: Optional[torch.Tensor] = None
        use_fused = get_kernel("fused_qk_norm_rope_kv_scatter") is not None and hidden.device.type == "npu"
        cos, sin = (None, None) if use_fused else self.rotary.get_cos_sin_decode(pos_index)

        for layer in self.layers:
            hidden, residual = layer.forward_decode(
                hidden,
                residual,
                cos,
                sin,
                self.rotary.cos_cache,
                self.rotary.sin_cache,
                kv_cache,
                pos_index=pos_index,
                kv_bool_mask_static=kv_bool_mask_static,
                kv_mask_static=kv_mask_static,
                kv_window=kv_window,
            )

        hidden, _ = fused_add_rms_norm(hidden, residual, self.norm_weight, self.cfg.rms_norm_eps)
        last_hidden = hidden[:, 0, :]  # [B, H]
        if return_logits:
            return self._lm_head_full_logits(last_hidden)
        return self._lm_head_greedy(last_hidden)
