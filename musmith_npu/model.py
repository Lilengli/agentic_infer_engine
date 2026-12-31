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
        attn_quant: str = "bf16",
        moe_grouped_min_b: int = 4,
        moe_layout: str = "kn",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.ctx = ctx
        self.attn_backend = attn_backend
        self.quant = quant
        self.is_w8a8 = (quant == "w8a8")
        self.attn_quant = attn_quant if self.is_w8a8 else "bf16"
        self.is_qkv_w8a8 = self.attn_quant in ("qkv_w8a8", "w8a8")
        self.is_o_w8a8 = self.attn_quant == "w8a8"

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

        # Attention QKV & O projections (bf16 | qkv_w8a8 | w8a8)
        # INT8 attention weights are stored [N, K] (K-contiguous, ZERO HBM stride in DenseCubeGemvInt8!)
        qkv_out_dim = self.q_local_dim + 2 * self.kv_local_dim
        if self.is_qkv_w8a8:
            self.register_buffer(
                "wqkv_i8", torch.empty((qkv_out_dim, cfg.hidden_size), dtype=torch.int8, device=dev)
            )
            self.register_buffer(
                "wqkv_scale", torch.empty((qkv_out_dim,), dtype=torch.float32, device=dev)
            )
        else:
            self.wqkv = nn.Parameter(
                torch.empty((qkv_out_dim, cfg.hidden_size), dtype=dtype, device=dev),
                requires_grad=False,
            )
        if self.is_o_w8a8:
            self.register_buffer(
                "wo_i8", torch.empty((cfg.hidden_size, self.q_local_dim), dtype=torch.int8, device=dev)
            )
            self.register_buffer(
                "wo_scale", torch.empty((cfg.hidden_size,), dtype=torch.float32, device=dev)
            )
        else:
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
            moe_grouped_min_b=moe_grouped_min_b,
            moe_layout=moe_layout,
        )

    def _proj_qkv(
        self,
        x: torch.Tensor,
        x_q: Optional[torch.Tensor] = None,
        x_sc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.is_qkv_w8a8:
            if x_q is None or x_sc is None:
                x_q, x_sc = dynamic_quant_per_token(x)
            return quant_linear(x_q, x_sc, self.wqkv_i8, self.wqkv_scale, x.dtype, weight_nk=True).view(
                *x.shape[:-1], -1
            )
        return F.linear(x, self.wqkv)

    def _proj_o(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_o_w8a8:
            x_q, x_sc = dynamic_quant_per_token(x)
            return quant_linear(x_q, x_sc, self.wo_i8, self.wo_scale, x.dtype, weight_nk=True)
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

        # 5. Fused Add + Post-Attn RMSNorm (+ DynQuant if W8A8!) + Zero-Skip Compact MoE
        fused_norm_dq = get_kernel("fused_add_rms_norm_dyn_quant") if self.is_w8a8 else None
        if (
            fused_norm_dq is not None
            and residual is not None
            and attn_out.device.type == "npu"
            and attn_out.dtype == torch.bfloat16
            and abs(self.eps - 1e-6) < 1e-9
            and self.cfg.hidden_size <= 4096
        ):
            normed_2d, res_2d, moe_xq, moe_xsc = fused_norm_dq(
                attn_out.view(bsz, -1),
                residual.view(bsz, -1),
                self.post_attention_layernorm_weight,
            )
            residual = res_2d.view(bsz, 1, -1)
            moe_out = self.moe(
                normed_2d.view(bsz, 1, -1),
                is_decode=True,
                pre_quant_xq=moe_xq,
                pre_quant_xsc=moe_xsc,
            )
        else:
            normed_moe, residual = fused_add_rms_norm(
                attn_out, residual, self.post_attention_layernorm_weight, self.eps
            )
            moe_out = self.moe(normed_moe, is_decode=True)
        return moe_out, residual

    def forward_decode_cross_layer_w8a8(
        self,
        normed_in: torch.Tensor,
        residual: torch.Tensor,
        normed_q: Optional[torch.Tensor],
        normed_scale: Optional[torch.Tensor],
        next_norm_weight: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        kv_cache: StaticKVCache,
        pos_index: torch.Tensor,
        kv_bool_mask_static: torch.Tensor,
        kv_mask_static: torch.Tensor,
        kv_window: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scenario-1 V2 Cross-Layer Fused Decode Layer (TP=1 W8A8):
        Receives pre-normalized (normed_in, residual, normed_q, normed_scale) from Layer[L-1]
        and fuses Layer[L].MoE_Tail + Layer[L+1].ResidualAdd + InputRMSNorm + DynQuant!
        Eliminates 96 kernel launches per token across all 48 layers!
        """
        bsz = normed_in.shape[0]

        # 1 + 2. Fused QKV projection + QK-Norm + RoPE + Static KV Scatter
        # Scenario-1 V2 Round-2: Pure-AIC DenseCubeGemvInt8 + FusedDequantQkNormRopeKvScatter
        # bypasses CANN npu_quant_matmul's M=1..4 cliff (24.4us -> ~8.5us) & halves WQKV HBM vs BF16!
        dense_i8 = get_kernel("dense_cube_gemv_int8")
        fused_deq_qk = get_kernel("fused_dequant_qk_norm_rope_kv_scatter")
        if (
            self.is_qkv_w8a8
            and dense_i8 is not None
            and fused_deq_qk is not None
            and normed_q is not None
            and normed_scale is not None
            and normed_in.device.type == "npu"
            and normed_in.dtype == torch.bfloat16
            and bsz <= 16
            and abs(self.eps - 1e-6) < 1e-9
        ):
            k_cache = kv_cache.k_cache[self.layer_idx, :bsz]
            v_cache = kv_cache.v_cache[self.layer_idx, :bsz]
            qkv_i32 = dense_i8(normed_q.view(bsz, -1), self.wqkv_i8)
            q = fused_deq_qk(
                qkv_i32,
                normed_scale.view(bsz),
                self.wqkv_scale,
                self.q_norm_weight,
                self.k_norm_weight,
                cos_table,
                sin_table,
                pos_index,
                k_cache,
                v_cache,
            )
        else:
            qkv = self._proj_qkv(normed_in, x_q=normed_q, x_sc=normed_scale)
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

        # 3 + 4. Decode Attention + O Proj + Post-Attn Add + RMSNorm + Per-Token DynQuant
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

        fused_deq_norm_dq = get_kernel("fused_dequant_add_rms_norm_dyn_quant")
        if (
            self.is_o_w8a8
            and dense_i8 is not None
            and fused_deq_norm_dq is not None
            and attn_out.device.type == "npu"
            and attn_out.dtype == torch.bfloat16
            and bsz <= 16
            and abs(self.eps - 1e-6) < 1e-9
            and self.cfg.hidden_size <= 3072
        ):
            ao_q, ao_sc = dynamic_quant_per_token(attn_out.view(bsz, -1))
            wo_i32 = dense_i8(ao_q, self.wo_i8)
            normed_moe_2d, res_2d, moe_xq, moe_xsc = fused_deq_norm_dq(
                wo_i32,
                ao_sc.view(bsz),
                self.wo_scale,
                residual.view(bsz, -1),
                self.post_attention_layernorm_weight,
            )
        else:
            attn_out = self._proj_o(attn_out)
            fused_norm_dq = get_kernel("fused_add_rms_norm_dyn_quant")
            if (
                fused_norm_dq is not None
                and attn_out.device.type == "npu"
                and attn_out.dtype == torch.bfloat16
                and abs(self.eps - 1e-6) < 1e-9
                and self.cfg.hidden_size <= 4096
            ):
                normed_moe_2d, res_2d, moe_xq, moe_xsc = fused_norm_dq(
                    attn_out.view(bsz, -1),
                    residual.view(bsz, -1),
                    self.post_attention_layernorm_weight,
                )
            else:
                normed_moe_3d, res_3d = fused_add_rms_norm(
                    attn_out, residual, self.post_attention_layernorm_weight, self.eps
                )
                normed_moe_2d = normed_moe_3d.view(bsz, -1)
                res_2d = res_3d.view(bsz, -1)
                moe_xq, moe_xsc = dynamic_quant_per_token(normed_moe_2d)

        # 5. Cross-Layer Fused MoE Tail + Next Layer ResidualAdd + InputRMSNorm + DynQuant (3 ops -> 1 op!)
        next_norm_2d, new_res_2d, next_q, next_sc = self.moe.forward_decode_w8a8_fused_cross_layer(
            x_2d=normed_moe_2d,
            residual_2d=res_2d,
            next_norm_weight=next_norm_weight,
            eps=self.eps,
            x_q=moe_xq,
            x_sc=moe_xsc,
        )
        return (
            next_norm_2d.view(bsz, 1, -1),
            new_res_2d.view(bsz, 1, -1),
            next_q.view(bsz, 1, -1),
            next_sc,
        )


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
        attn_quant: str = "bf16",
        moe_grouped_min_b: int = 4,
        enable_cross_layer_fusion: bool = True,
        moe_layout: str = "kn",
        lm_head_quant: str = "bf16",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.ctx = ctx
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.quant = quant
        self.is_w8a8 = (quant == "w8a8")
        self.attn_quant = attn_quant if self.is_w8a8 else "bf16"
        self.moe_grouped_min_b = int(moe_grouped_min_b)
        self.enable_cross_layer_fusion = bool(enable_cross_layer_fusion)
        self.moe_layout = moe_layout
        self.lm_head_quant = lm_head_quant if (self.is_w8a8 and ctx.world_size == 1) else "bf16"
        self.is_lm_head_w8a8 = (self.lm_head_quant == "w8a8")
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
                    attn_quant=self.attn_quant,
                    moe_grouped_min_b=moe_grouped_min_b,
                    moe_layout=moe_layout,
                )
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm_weight = nn.Parameter(
            torch.empty(cfg.hidden_size, dtype=dtype, device=dev), requires_grad=False
        )
        # LM Head: BF16 by default (exact logits) or zero-stride [V, H] Pure-AIC INT8 (--lm-head-quant w8a8, -0.28ms!)
        if self.is_lm_head_w8a8:
            self.register_buffer(
                "lm_head_i8", torch.empty((self.vocab_local, cfg.hidden_size), dtype=torch.int8, device=dev)
            )
            self.register_buffer(
                "lm_head_scale", torch.empty((self.vocab_local,), dtype=torch.float32, device=dev)
            )
        else:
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

    def _lm_head_local(
        self,
        last_hidden: torch.Tensor,
        x_q: Optional[torch.Tensor] = None,
        x_sc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.is_lm_head_w8a8:
            if x_q is None or x_sc is None:
                x_q, x_sc = dynamic_quant_per_token(last_hidden)
            dense_i8 = get_kernel("dense_cube_gemv_int8")
            if dense_i8 is not None and last_hidden.device.type == "npu" and last_hidden.shape[0] <= 16:
                logits_i32 = dense_i8(x_q, self.lm_head_i8)
                return (logits_i32.float() * self.lm_head_scale.unsqueeze(0) * x_sc.unsqueeze(-1)).to(last_hidden.dtype)
            return quant_linear(x_q, x_sc, self.lm_head_i8, self.lm_head_scale, last_hidden.dtype, weight_nk=True)
        return F.linear(last_hidden, self.lm_head_weight)

    def _lm_head_greedy(
        self,
        last_hidden: torch.Tensor,
        x_q: Optional[torch.Tensor] = None,
        x_sc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Vocab-sharded greedy argmax (or zero-BF16 Pure-AIC INT8 DenseCubeGemvInt8 + FusedDequantArgmax!)."""
        if self.is_lm_head_w8a8 and self.ctx.world_size == 1:
            dense_i8 = get_kernel("dense_cube_gemv_int8")
            deq_argmax = get_kernel("fused_dequant_argmax")
            if (
                dense_i8 is not None
                and deq_argmax is not None
                and last_hidden.device.type == "npu"
                and last_hidden.shape[0] <= 16
                and (self.vocab_local % 32) == 0
            ):
                if x_q is None:
                    x_q, _ = dynamic_quant_per_token(last_hidden)
                logits_i32 = dense_i8(x_q, self.lm_head_i8)
                return deq_argmax(logits_i32, self.lm_head_scale)

        local_logits = self._lm_head_local(last_hidden, x_q=x_q, x_sc=x_sc)  # [B, vocab_local]
        local_vals, local_idx = local_logits.max(dim=-1, keepdim=True)
        global_idx = local_idx + (self.ctx.rank * self.vocab_local)

        if self.ctx.world_size == 1:
            return global_idx.squeeze(-1)

        all_vals = all_gather_concat(local_vals, self.ctx, dim=-1)  # [B, TP]
        all_idx = all_gather_concat(global_idx, self.ctx, dim=-1)   # [B, TP]
        best_rank = all_vals.argmax(dim=-1, keepdim=True)           # [B, 1]
        return all_idx.gather(-1, best_rank).squeeze(-1)            # [B]

    def _lm_head_full_logits(
        self,
        last_hidden: torch.Tensor,
        x_q: Optional[torch.Tensor] = None,
        x_sc: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        local_logits = self._lm_head_local(last_hidden, x_q=x_q, x_sc=x_sc)
        return all_gather_concat(local_logits, self.ctx, dim=-1)

    def _lm_head_topk_for_sampling(
        self,
        last_hidden: torch.Tensor,
        top_k_cand: int = 64,
        packed_comm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ACLGraph-safe vocab-sharded Top-K candidates + exact full-vocab logsumexp for RL sampling.

        Contract: returns `cand_logits` (raw logits), `cand_ids` (global vocab IDs), and `global_lse`
        (exact full-151,936-vocab logsumexp denominator), so `raw_logprob = cand_logit - global_lse`.
        When `packed_comm=True` (default), packs `[local_lse, local_vals, global_idx_i32]` as raw
        `int32` bits (zero FTZ risk, 100% bit-exact for vocab < 2^31) into ONE single `all_gather`
        (`516 B/rank/row` -> `1,032 B/row` gathered on TP=2, vs `303,872 B` BF16 / `607,744 B` FP32
        full-vocab AllGather, cutting collectives from 3 -> 1!).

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

        if packed_comm:
            # Pack [local_lse (1), local_vals (k_eff), global_idx (k_eff)] into ONE int32 buffer
            # to avoid floating-point FTZ on subnormal bit patterns while using 1 collective launch!
            bsz = local_vals.shape[0]
            packed = torch.cat(
                [
                    local_lse.contiguous().view(torch.int32),
                    local_vals.contiguous().view(torch.int32),
                    global_idx.to(torch.int32),
                ],
                dim=-1,
            )  # [B, 1 + 2 * k_eff] int32
            gathered = all_gather_concat(packed, self.ctx, dim=-1).view(
                bsz, self.ctx.world_size, 1 + 2 * k_eff
            )
            all_lse = gathered[:, :, 0].contiguous().view(torch.float32)  # [B, TP]
            global_lse = torch.logsumexp(all_lse, dim=-1)                 # [B]
            all_vals = gathered[:, :, 1 : 1 + k_eff].contiguous().view(torch.float32).reshape(
                bsz, self.ctx.world_size * k_eff
            )
            all_idx = gathered[:, :, 1 + k_eff :].reshape(
                bsz, self.ctx.world_size * k_eff
            ).to(torch.long)
        else:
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
    def forward_verify_tokens(
        self,
        input_ids: torch.Tensor,
        kv_cache: StaticKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        """Exact lossless multi-token greedy verification for Speculative Decoding ([B, K+1] -> [B, K+1])."""
        seq_len = input_ids.shape[1]
        hidden = F.embedding(input_ids, self.embed_tokens)
        residual: Optional[torch.Tensor] = None
        cos, sin = self.rotary.get_cos_sin_prefill(start_pos, seq_len)

        for layer in self.layers:
            hidden, residual = layer.forward_prefill(
                hidden, residual, cos, sin, kv_cache, start_pos=start_pos
            )

        hidden, _ = fused_add_rms_norm(hidden, residual, self.norm_weight, self.cfg.rms_norm_eps)
        bsz = hidden.shape[0]
        flat = hidden.reshape(bsz * seq_len, -1)
        return self._lm_head_greedy(flat).view(bsz, seq_len)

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
        use_fused_qk = get_kernel("fused_qk_norm_rope_kv_scatter") is not None and hidden.device.type == "npu"
        cos, sin = (None, None) if use_fused_qk else self.rotary.get_cos_sin_decode(pos_index)

        # Scenario-1 V2 Cross-Layer Periodic Ring Fusion (TP=1 W8A8):
        # Cuts 96 kernel launches/token across all 48 layers (Layer[L].Tail -> Layer[L+1].Head + Final Norm!)
        use_cross_layer = (
            self.enable_cross_layer_fusion
            and self.is_w8a8
            and self.ctx.world_size == 1
            and (
                (hidden.device.type == "npu" and get_kernel("fused_dequant_gather_add_rms_norm") is not None)
                or hidden.device.type != "npu"
            )
        )
        if use_cross_layer:
            residual = hidden
            normed = rms_norm(hidden, self.layers[0].input_layernorm_weight, self.cfg.rms_norm_eps)
            normed_q, normed_sc = (
                dynamic_quant_per_token(normed) if self.attn_quant in ("qkv_w8a8", "w8a8") else (None, None)
            )
            num_layers = len(self.layers)
            for idx, layer in enumerate(self.layers):
                next_gamma = (
                    self.layers[idx + 1].input_layernorm_weight
                    if idx + 1 < num_layers
                    else self.norm_weight
                )
                normed, residual, normed_q, normed_sc = layer.forward_decode_cross_layer_w8a8(
                    normed_in=normed,
                    residual=residual,
                    normed_q=normed_q,
                    normed_scale=normed_sc,
                    next_norm_weight=next_gamma,
                    cos=cos,
                    sin=sin,
                    cos_table=self.rotary.cos_cache,
                    sin_table=self.rotary.sin_cache,
                    kv_cache=kv_cache,
                    pos_index=pos_index,
                    kv_bool_mask_static=kv_bool_mask_static,
                    kv_mask_static=kv_mask_static,
                    kv_window=kv_window,
                )
            last_hidden = normed[:, 0, :]
            last_q = normed_q[:, 0, :] if normed_q is not None else None
            if return_logits:
                return self._lm_head_full_logits(last_hidden, x_q=last_q, x_sc=normed_sc)
            return self._lm_head_greedy(last_hidden, x_q=last_q, x_sc=normed_sc)

        residual_opt: Optional[torch.Tensor] = None
        for layer in self.layers:
            hidden, residual_opt = layer.forward_decode(
                hidden,
                residual_opt,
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

        hidden, _ = fused_add_rms_norm(hidden, residual_opt, self.norm_weight, self.cfg.rms_norm_eps)
        last_hidden = hidden[:, 0, :]  # [B, H]
        if return_logits:
            return self._lm_head_full_logits(last_hidden)
        return self._lm_head_greedy(last_hidden)
