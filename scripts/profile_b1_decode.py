#!/usr/bin/env python3
"""Stage-1 Decode Profiler: breaks down exact per-op latency on 4× Ascend 910B2C for B=1..4.

This profiler identifies the exact hardware bottlenecks in Qwen3-30B-A3B Decode so our
Stage-2 Agent knows which Ascend C fused microkernels to generate first.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.attention import (
    apply_rotary_pos_emb,
    decode_attention,
    fused_add_rms_norm,
    rms_norm,
)
from musmith_npu.dist_utils import all_reduce_sum, barrier, destroy_distributed, init_distributed, synchronize
from musmith_npu.engine import EngineConfig, SpecializedEngine
from musmith_npu.kernels import get_kernel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-1 Decode Breakdown Profiler (Qwen3-30B-A3B)")
    p.add_argument("--model-dir", type=str, default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--kv-len", type=int, default=1024)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--attn-backend", type=str, default="auto", choices=["auto", "fia", "sdpa"])
    return p.parse_args()


def _timed(ctx, fn, iters: int) -> float:
    for _ in range(5):
        fn()
    synchronize(ctx)
    barrier(ctx)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    synchronize(ctx)
    return (time.perf_counter() - t0) * 1e6 / iters


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    ctx = init_distributed()

    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=args.batch_size,
        max_seq_len=max(4096, args.kv_len + 64),
        dtype=torch.bfloat16,
        use_aclgraph=False,
        attn_backend=args.attn_backend,
    )
    engine = SpecializedEngine(eng_cfg, ctx, verbose=True)
    layer = engine.model.layers[0]
    bsz = args.batch_size
    dev = ctx.device

    hidden = torch.randn((bsz, 1, engine.cfg.hidden_size), dtype=torch.bfloat16, device=dev)
    residual = torch.randn_like(hidden)
    pos_index = torch.tensor([args.kv_len], dtype=torch.int64, device=dev)
    kv_bool_mask = torch.ones((1, 1, 1, eng_cfg.max_seq_len), dtype=torch.bool, device=dev)
    kv_bool_mask[:, :, :, : args.kv_len + 1].fill_(False)
    kv_mask = torch.full((1, 1, 1, eng_cfg.max_seq_len), -1e4, dtype=torch.float32, device=dev)
    kv_mask[:, :, :, : args.kv_len + 1].zero_()
    cos, sin = engine.model.rotary.get_cos_sin_decode(pos_index)

    # Pre-compute intermediate shapes for isolated stage timing
    normed, _ = fused_add_rms_norm(hidden, residual, layer.input_layernorm_weight, layer.eps)
    qkv = F.linear(normed, layer.wqkv)
    q, k, v = torch.split(qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1)
    q_h = rms_norm(q.view(bsz, 1, layer.local_q_heads, layer.head_dim), layer.q_norm_weight, layer.eps).transpose(1, 2)
    k_h = rms_norm(k.view(bsz, 1, layer.local_kv_heads, layer.head_dim), layer.k_norm_weight, layer.eps).transpose(1, 2)
    v_h = v.view(bsz, 1, layer.local_kv_heads, layer.head_dim).transpose(1, 2)
    q_r, k_r = apply_rotary_pos_emb(q_h, k_h, cos, sin)
    k_cache, v_cache = engine.kv_cache.update_decode_static(0, k_r, v_h, pos_index, bsz=bsz)
    attn_o = decode_attention(
        q_r, k_cache, v_cache, kv_bool_mask, kv_mask,
        layer.local_q_heads, layer.local_kv_heads, layer.head_dim, backend=args.attn_backend
    )
    attn_flat = attn_o.transpose(1, 2).contiguous().view(bsz, 1, layer.q_local_dim)
    o_proj_out = F.linear(attn_flat, layer.wo)

    x_2d = normed.reshape(-1, engine.cfg.hidden_size)
    topk_w, topk_i = layer.moe._route(x_2d)

    timings = {}
    timings["1. Add+RMSNorm (x2)"] = 2.0 * _timed(
        ctx, lambda: fused_add_rms_norm(hidden, residual, layer.input_layernorm_weight, layer.eps), args.iters
    )
    timings["2. QKV Linear"] = _timed(ctx, lambda: F.linear(normed, layer.wqkv), args.iters)
    fused_qk_rope_kv = get_kernel("fused_qk_norm_rope_kv_scatter")
    if fused_qk_rope_kv is not None and qkv.device.type == "npu":
        k_layer_slice = engine.kv_cache.k_cache[0, :bsz]
        v_layer_slice = engine.kv_cache.v_cache[0, :bsz]
        timings["3. QK-Norm + RoPE + KV [FUSED]"] = _timed(
            ctx,
            lambda: fused_qk_rope_kv(
                qkv.view(bsz, -1),
                layer.q_norm_weight,
                layer.k_norm_weight,
                engine.model.rotary.cos_cache,
                engine.model.rotary.sin_cache,
                pos_index,
                k_layer_slice,
                v_layer_slice,
            ),
            args.iters,
        )
    else:
        timings["3. QK-Norm + RoPE + KV Copy"] = _timed(
            ctx,
            lambda: (
                engine.kv_cache.update_decode_static(
                    0,
                    *apply_rotary_pos_emb(
                        rms_norm(q.view(bsz, 1, layer.local_q_heads, layer.head_dim), layer.q_norm_weight, layer.eps).transpose(1, 2),
                        rms_norm(k.view(bsz, 1, layer.local_kv_heads, layer.head_dim), layer.k_norm_weight, layer.eps).transpose(1, 2),
                        cos, sin,
                    )[1:2],
                    v_h, pos_index, bsz=bsz
                )
            ),
            args.iters,
        )
    timings["4. Decode Attention"] = _timed(
        ctx,
        lambda: decode_attention(
            q_r, k_cache, v_cache, kv_bool_mask, kv_mask,
            layer.local_q_heads, layer.local_kv_heads, layer.head_dim, backend=args.attn_backend
        ),
        args.iters,
    )
    timings["5. O-Proj Linear"] = _timed(ctx, lambda: F.linear(attn_flat, layer.wo), args.iters)
    timings["6. Attn AllReduce (TP=4)"] = _timed(ctx, lambda: all_reduce_sum(o_proj_out.clone(), ctx), args.iters)
    timings["7. MoE Router (Top-8/128)"] = _timed(ctx, lambda: layer.moe._route(x_2d), args.iters)
    timings["8. MoE Compact BMM (8 exp)"] = _timed(
        ctx, lambda: layer.moe._forward_compact_bmm(x_2d, topk_w, topk_i), args.iters
    )
    timings["9. MoE AllReduce (TP=4)"] = _timed(ctx, lambda: all_reduce_sum(o_proj_out.clone(), ctx), args.iters)

    total_layer_us = sum(timings.values())
    if ctx.is_main:
        print(f"\n=== Stage-1 Single-Layer Decode Breakdown (B={bsz}, KV={args.kv_len}, TP={ctx.world_size}) ===")
        print(f"{'Component':<30} | {'1-Layer(us)':>12} | {'48-Layer(ms)':>13} | {'Share':>7}")
        print("-" * 72)
        for name, us in timings.items():
            ms48 = us * 48 / 1000.0
            pct = 100.0 * us / total_layer_us
            print(f"{name:<30} | {us:>12.1f} | {ms48:>13.2f} | {pct:>6.1f}%")
        print("-" * 72)
        print(f"{'TOTAL (Eager sum)':<30} | {total_layer_us:>12.1f} | {total_layer_us*48/1000.0:>13.2f} | 100.0%")

    destroy_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
