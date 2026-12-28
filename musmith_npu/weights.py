"""Fast TP=4 sharded Safetensors loader for Qwen3-30B-A3B.

Each rank opens ONLY the slices it owns, pre-fuses QKV and Gate+Up, and pre-transposes MoE
expert weights so runtime executes zero transposes and zero redundant memory copies.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open

from .config import Qwen3MoEConfig
from .dist_utils import DistContext


class ShardedSafetensorsReader:
    """Lazy indexed reader over HuggingFace safetensors shards."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = {}
        self._handles: Dict[str, object] = {}

        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.weight_map = data["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(
                    f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
                )
            with safe_open(str(single), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    self.weight_map[k] = single.name

    def _get_handle(self, filename: str):
        if filename not in self._handles:
            self._handles[filename] = safe_open(
                str(self.model_dir / filename), framework="pt", device="cpu"
            )
        return self._handles[filename]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get_tensor(self, key: str) -> torch.Tensor:
        sf = self._get_handle(self.weight_map[key])
        return sf.get_tensor(key)

    def get_row_slice(self, key: str, start: int, end: int) -> torch.Tensor:
        sf = self._get_handle(self.weight_map[key])
        return sf.get_slice(key)[start:end, :]

    def get_col_slice(self, key: str, start: int, end: int) -> torch.Tensor:
        sf = self._get_handle(self.weight_map[key])
        return sf.get_slice(key)[:, start:end]

    def close(self) -> None:
        self._handles.clear()


def _quantize_nk_to_kn_int8(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization: [N, K] -> ([K, N] int8, [N] float32)."""
    wf = w_nk.float()
    scale = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(wf / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return w_i8.transpose(0, 1).contiguous(), scale.contiguous()


def _quantize_nk_to_nk_int8(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization keeping K-contiguous [N, K] layout (zero HBM stride!)."""
    wf = w_nk.float()
    scale = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(wf / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return w_i8.contiguous(), scale.contiguous()


def load_qwen3_moe_weights(
    model,
    model_dir: str | Path,
    cfg: Qwen3MoEConfig,
    ctx: DistContext,
    dtype: torch.dtype,
    quant: str = "bf16",
    verbose: bool = True,
) -> None:
    """Load Qwen3-30B-A3B safetensors directly into TP-sharded NPU model parameters (BF16 or on-the-fly W8A8)."""
    t0 = time.perf_counter()
    reader = ShardedSafetensorsReader(model_dir)
    rank = ctx.rank
    tp = ctx.world_size
    dev = ctx.device
    is_w8a8 = (quant == "w8a8")
    attn_quant = getattr(model, "attn_quant", "bf16") if is_w8a8 else "bf16"
    is_qkv_w8a8 = attn_quant in ("qkv_w8a8", "w8a8")
    is_o_w8a8 = attn_quant == "w8a8"

    # 1. Embeddings & Final Norm & Vocab-Sharded LM Head
    emb = reader.get_tensor("model.embed_tokens.weight").to(dtype=dtype, device=dev)
    model.embed_tokens.copy_(emb)
    model.norm_weight.copy_(reader.get_tensor("model.norm.weight").to(dtype=dtype, device=dev))

    lm_key = "model.embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight"
    vocab_local = cfg.vocab_size // tp
    v_start, v_end = rank * vocab_local, (rank + 1) * vocab_local
    lm_w = reader.get_row_slice(lm_key, v_start, v_end)
    if getattr(model, "is_lm_head_w8a8", False):
        lm_i8, lm_sc = _quantize_nk_to_nk_int8(lm_w)
        model.lm_head_i8.copy_(lm_i8.to(device=dev))
        model.lm_head_scale.copy_(lm_sc.to(device=dev))
    else:
        model.lm_head_weight.copy_(lm_w.to(dtype=dtype, device=dev))

    # 2. Transformer Layers
    q_local_dim = (cfg.num_attention_heads // tp) * cfg.head_dim
    kv_local_dim = (cfg.num_key_value_heads // tp) * cfg.head_dim
    q_s, q_e = rank * q_local_dim, (rank + 1) * q_local_dim
    kv_s, kv_e = rank * kv_local_dim, (rank + 1) * kv_local_dim

    inter_local = cfg.moe_intermediate_size // tp
    i_s, i_e = rank * inter_local, (rank + 1) * inter_local

    for layer_idx, layer in enumerate(model.layers):
        prefix = f"model.layers.{layer_idx}"
        layer.input_layernorm_weight.copy_(
            reader.get_tensor(f"{prefix}.input_layernorm.weight").to(dtype=dtype, device=dev)
        )
        layer.post_attention_layernorm_weight.copy_(
            reader.get_tensor(f"{prefix}.post_attention_layernorm.weight").to(dtype=dtype, device=dev)
        )

        # Fused QKV: [q_local + 2*kv_local, hidden_size]
        def _load_row_bf16(base_key: str, s: int, e: int) -> torch.Tensor:
            w = reader.get_row_slice(f"{base_key}.weight", s, e)
            if w.dtype == torch.int8 and reader.has(f"{base_key}.weight_scale"):
                sc = reader.get_row_slice(f"{base_key}.weight_scale", s, e).float()
                if sc.ndim == 1:
                    sc = sc.unsqueeze(-1)
                w = w.float() * sc
            return w

        def _load_col_bf16(base_key: str, s: int, e: int) -> torch.Tensor:
            w = reader.get_col_slice(f"{base_key}.weight", s, e)
            if w.dtype == torch.int8 and reader.has(f"{base_key}.weight_scale"):
                sc = reader.get_tensor(f"{base_key}.weight_scale").float()
                if sc.ndim == 1:
                    sc = sc.unsqueeze(-1)
                w = w.float() * sc
            return w

        def _load_row_i8_nk(base_key: str, s: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
            w = reader.get_row_slice(f"{base_key}.weight", s, e)
            if w.dtype == torch.int8 and reader.has(f"{base_key}.weight_scale"):
                sc = reader.get_row_slice(f"{base_key}.weight_scale", s, e).float().reshape(-1)
                return w.contiguous(), sc.contiguous()
            return _quantize_nk_to_nk_int8(w)

        def _load_col_i8_nk(base_key: str, s: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
            w = reader.get_col_slice(f"{base_key}.weight", s, e)
            if w.dtype == torch.int8 and reader.has(f"{base_key}.weight_scale"):
                sc = reader.get_tensor(f"{base_key}.weight_scale").float().reshape(-1)
                return w.contiguous(), sc.contiguous()
            return _quantize_nk_to_nk_int8(w)

        if is_qkv_w8a8:
            q_i8, q_sc = _load_row_i8_nk(f"{prefix}.self_attn.q_proj", q_s, q_e)
            k_i8, k_sc = _load_row_i8_nk(f"{prefix}.self_attn.k_proj", kv_s, kv_e)
            v_i8, v_sc = _load_row_i8_nk(f"{prefix}.self_attn.v_proj", kv_s, kv_e)
            layer.wqkv_i8.copy_(torch.cat([q_i8, k_i8, v_i8], dim=0).contiguous().to(device=dev))
            layer.wqkv_scale.copy_(torch.cat([q_sc, k_sc, v_sc], dim=0).contiguous().to(device=dev))
        else:
            wq = _load_row_bf16(f"{prefix}.self_attn.q_proj", q_s, q_e)
            wk = _load_row_bf16(f"{prefix}.self_attn.k_proj", kv_s, kv_e)
            wv = _load_row_bf16(f"{prefix}.self_attn.v_proj", kv_s, kv_e)
            layer.wqkv.copy_(torch.cat([wq, wk, wv], dim=0).to(dtype=dtype, device=dev))

        if is_o_w8a8:
            wo_i8, wo_sc = _load_col_i8_nk(f"{prefix}.self_attn.o_proj", q_s, q_e)
            layer.wo_i8.copy_(wo_i8.to(device=dev))
            layer.wo_scale.copy_(wo_sc.to(device=dev))
        else:
            wo_nk = _load_col_bf16(f"{prefix}.self_attn.o_proj", q_s, q_e)
            layer.wo.copy_(wo_nk.to(dtype=dtype, device=dev))

        # Qwen3 per-head Q/K RMSNorm weights: [head_dim]
        layer.q_norm_weight.copy_(
            reader.get_tensor(f"{prefix}.self_attn.q_norm.weight").to(dtype=dtype, device=dev)
        )
        layer.k_norm_weight.copy_(
            reader.get_tensor(f"{prefix}.self_attn.k_norm.weight").to(dtype=dtype, device=dev)
        )

        # MoE Block (keep tiny 0.5 MB router gate in BF16 for exact routing!)
        moe = layer.moe
        moe.gate_weight.copy_(
            reader.get_tensor(f"{prefix}.mlp.gate.weight").to(dtype=dtype, device=dev)
        )

        # Stack all 128 experts per layer on CPU:
        #   - If checkpoint already stores ModelSlim W8A8_DYNAMIC (`int8` weight + `weight_scale`),
        #     load them directly with ZERO re-quantization (bit-for-bit identical to vllm-ascend!).
        #   - Otherwise quantize BF16 -> INT8 on-the-fly with the exact same symmetric per-channel rule.
        w13_list, w2_list = [], []
        s13_list, s2_list = [], []
        moe_is_nk = bool(getattr(moe, "is_nk", False))
        for e_idx in range(cfg.num_experts):
            ep = f"{prefix}.mlp.experts.{e_idx}"
            wg_key = f"{ep}.gate_proj.weight"
            wu_key = f"{ep}.up_proj.weight"
            wd_key = f"{ep}.down_proj.weight"
            wg = reader.get_row_slice(wg_key, i_s, i_e)   # [I_local, H]
            wu = reader.get_row_slice(wu_key, i_s, i_e)   # [I_local, H]
            wd = reader.get_col_slice(wd_key, i_s, i_e)   # [H, I_local]
            if is_w8a8:
                if wg.dtype == torch.int8 and reader.has(f"{ep}.gate_proj.weight_scale"):
                    sg = reader.get_row_slice(f"{ep}.gate_proj.weight_scale", i_s, i_e).float().reshape(-1)
                    su = reader.get_row_slice(f"{ep}.up_proj.weight_scale", i_s, i_e).float().reshape(-1)
                    sd = reader.get_tensor(f"{ep}.down_proj.weight_scale").float().reshape(-1)
                    w13_cat = torch.cat([wg, wu], dim=0)
                    q13 = w13_cat.contiguous() if moe_is_nk else w13_cat.transpose(0, 1).contiguous()
                    sc13 = torch.cat([sg, su], dim=0).contiguous()
                    q2 = wd.contiguous() if moe_is_nk else wd.transpose(0, 1).contiguous()
                    sc2 = sd.contiguous()
                else:
                    w13_nk = torch.cat([wg, wu], dim=0)
                    if moe_is_nk:
                        q13, sc13 = _quantize_nk_to_nk_int8(w13_nk)
                        q2, sc2 = _quantize_nk_to_nk_int8(wd)
                    else:
                        q13, sc13 = _quantize_nk_to_kn_int8(w13_nk)
                        q2, sc2 = _quantize_nk_to_kn_int8(wd)
                w13_list.append(q13)
                s13_list.append(sc13)
                w2_list.append(q2)
                s2_list.append(sc2)
            else:
                w13_nk = torch.cat([wg, wu], dim=0)
                if moe_is_nk:
                    w13_list.append(w13_nk.contiguous())
                    w2_list.append(wd.contiguous())
                else:
                    w13_list.append(w13_nk.transpose(0, 1).contiguous())
                    w2_list.append(wd.transpose(0, 1).contiguous())

        if is_w8a8:
            moe.w_gate_up_i8.copy_(torch.stack(w13_list, dim=0).to(device=dev))
            moe.w_gate_up_scale.copy_(torch.stack(s13_list, dim=0).to(device=dev))
            moe.w_down_i8.copy_(torch.stack(w2_list, dim=0).to(device=dev))
            moe.w_down_scale.copy_(torch.stack(s2_list, dim=0).to(device=dev))
        else:
            moe.w_gate_up.copy_(torch.stack(w13_list, dim=0).to(dtype=dtype, device=dev))
            moe.w_down.copy_(torch.stack(w2_list, dim=0).to(dtype=dtype, device=dev))

        if verbose and ctx.is_main and ((layer_idx + 1) % 12 == 0 or layer_idx == cfg.num_hidden_layers - 1):
            elapsed = time.perf_counter() - t0
            print(f"[weights][{quant}] Loaded {layer_idx + 1}/{cfg.num_hidden_layers} layers ({elapsed:.1f}s)", flush=True)

    reader.close()
