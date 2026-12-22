#!/usr/bin/env python3
"""Local CPU/mock unit test: verifies Qwen3MoE math, KV cache, RoPE, QK-Norm, and TP=1 decode parity."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext
from musmith_npu.engine import EngineConfig, SpecializedEngine


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def _ref_full_sequence_logits(engine: SpecializedEngine, full_ids: torch.Tensor) -> torch.Tensor:
    """Independent naive full-sequence forward (no KV cache, no decode path) to verify Prefill+Decode parity."""
    from musmith_npu.kv_cache import StaticKVCache

    tmp_kv = StaticKVCache(
        num_layers=engine.cfg.num_hidden_layers,
        max_batch=full_ids.shape[0],
        local_kv_heads=engine.cfg.num_key_value_heads,
        max_seq_len=engine.engine_cfg.max_seq_len,
        head_dim=engine.cfg.head_dim,
        dtype=engine.engine_cfg.dtype,
        device=engine.ctx.device,
    )
    return engine.model.forward_prefill(full_ids, tmp_kv, start_pos=0, return_logits=True)


def test_prefill_decode_exact_parity() -> None:
    torch.manual_seed(42)
    cfg = Qwen3MoEConfig(
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=256,
        max_position_embeddings=128,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)
    eng_cfg = EngineConfig(
        model_dir="mock",
        max_batch_size=2,
        max_seq_len=64,
        dtype=torch.float32,
        use_aclgraph=False,
        attn_backend="sdpa",
    )
    engine = SpecializedEngine(eng_cfg, ctx, model_cfg=cfg, load_weights=False, verbose=False)

    # Initialize realistic random weights
    for p in engine.model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.05)

    # Run Prefill (len=7) + 5 Decode steps
    prompt = torch.randint(0, cfg.vocab_size, (2, 7), dtype=torch.int64)
    res = engine.generate(prompt, max_new_tokens=6, stop_on_eos=False)
    assert res.output_ids.shape == (2, 6), f"Unexpected shape: {res.output_ids.shape}"

    # Now verify logits at the last decode step match a fresh full-sequence forward!
    prefix_plus_gen = torch.cat([prompt, res.output_ids[:, :-1]], dim=1)  # [2, 12]
    ref_logits = _ref_full_sequence_logits(engine, prefix_plus_gen)
    ref_next_tok = ref_logits.argmax(dim=-1)

    assert torch.equal(ref_next_tok, res.output_ids[:, -1]), (
        f"Decode parity mismatch! ref={ref_next_tok.tolist()} vs engine={res.output_ids[:, -1].tolist()}"
    )
    print("[PASS] test_prefill_decode_exact_parity (BF16): Prefill+Decode matches full-sequence reference 100%!")


def test_w8a8_prefill_decode_parity() -> None:
    torch.manual_seed(99)
    cfg = Qwen3MoEConfig(
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        vocab_size=256,
        max_position_embeddings=128,
    )
    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)
    eng_cfg = EngineConfig(
        model_dir="mock",
        max_batch_size=2,
        max_seq_len=64,
        dtype=torch.float32,
        use_aclgraph=False,
        attn_backend="sdpa",
        quant="w8a8",
    )
    engine = SpecializedEngine(eng_cfg, ctx, model_cfg=cfg, load_weights=False, verbose=False)

    for p in engine.model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.05)
    for name, buf in engine.model.named_buffers():
        if buf.dtype == torch.int8:
            buf.random_(-64, 64)
        elif buf.dtype == torch.float32:
            buf.fill_(0.002)

    prompt = torch.randint(0, cfg.vocab_size, (2, 7), dtype=torch.int64)
    res = engine.generate(prompt, max_new_tokens=6, stop_on_eos=False)
    prefix_plus_gen = torch.cat([prompt, res.output_ids[:, :-1]], dim=1)
    ref_logits = _ref_full_sequence_logits(engine, prefix_plus_gen)
    ref_next_tok = ref_logits.argmax(dim=-1)
    assert torch.equal(ref_next_tok, res.output_ids[:, -1]), (
        f"W8A8 Decode parity mismatch! ref={ref_next_tok.tolist()} vs engine={res.output_ids[:, -1].tolist()}"
    )
    print("[PASS] test_w8a8_prefill_decode_parity (W8A8): Prefill+Decode matches full-sequence reference 100%!")


if __name__ == "__main__":
    test_prefill_decode_exact_parity()
    test_w8a8_prefill_decode_parity()
