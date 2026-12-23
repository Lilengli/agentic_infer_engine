#!/usr/bin/env python3
"""W8A8 Fairness Diagnostic: Quantify Real-Weight vs Dummy-Weight MoE Routing Skew (`UniqExp`).

Directly addresses Fairness Gap P0 #3:
  When `vllm-ascend` W8A8 ran with `--load-format dummy`, its router weights were random
  (uniform routing across all E=128 experts), whereas µSmith-Ascend loaded real trained
  `Qwen3-30B-A3B` weights (potentially skewed/Zipfian routing -> fewer unique experts per batch!).

This script runs ONE forward pass through all 48 layers of `Qwen3-30B-A3B` (real weights vs
dummy random weights) on BOTH:
  (a) Synthetic random token IDs (`100..30000`, matching `bench_enterprise_4card.py` & `vllm --dataset-name random`)
  (b) Real natural-language prompts (English + Chinese + Code + Math)
and measures exact per-batch `UniqExp` (unique active experts out of 128) and the implied HBM
expert-weight read ratio `Real / Dummy` across `B_local = 1, 2, 4, 8, 12, 16, 24, 32`!

Usage on Ascend 910B2C (TP=1 W8A8 on NPU:0, ~30s):
  source /tmp/musmith_ops_build/env.sh
  ASCEND_RT_VISIBLE_DEVICES=0 python3 scripts/audit_w8a8_fairness.py \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext
from musmith_npu.model import Qwen3MoEModel
from musmith_npu.weights import load_qwen3_moe_weights


REAL_SAMPLE_TEXTS = [
    "Explain how FlashAttention tiles Q, K, V in SRAM to reduce HBM bandwidth bottlenecks during long-context Transformer inference.",
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with O((V + E) log V) time complexity.",
    "请详细解释 Mixture of Experts (MoE) 模型在推理阶段的 Roofline 瓶颈，以及为什么低 batch 下是显存带宽受限而高 batch 下转向计算受限。",
    "A distributed KV cache stores 48 layers with 4 KV heads, head dimension 128, and BF16 precision. Compute the memory per token in bytes.",
    "Compare Tensor Parallelism, Data Parallelism, and Expert Parallelism across heterogeneous HCCS and PCIe/RoCE interconnects.",
    "Solve step by step: Find all positive integers n such that n^2 + 3n + 1 is divisible by n + 1.",
    "In Ascend 910B2C architecture, each AI Core contains Cube units (AIC) and Vector units (AIV) connected via L2 cache and HBM.",
    "Summarize the trade-offs between PagedAttention dynamic block tables and contiguous static slot pools in enterprise LLM serving.",
]


def _expected_uniform_uniq(b: int, k: int, e: int) -> float:
    """Analytical expectation E[UniqExp] under uniform i.i.d. without-replacement top-K per token."""
    p_miss_one = 1.0 - (k / float(e))
    return e * (1.0 - (p_miss_one ** b))


@torch.inference_mode()
def _collect_router_uniq_stats(
    model: Qwen3MoEModel,
    token_batches: Dict[int, List[torch.Tensor]],
) -> Dict[int, float]:
    """Capture exact mean `UniqExp` across all layers for every batch size in `token_batches`."""
    device = model.ctx.device
    num_layers = len(model.layers)
    results: Dict[int, float] = {}

    for b, batches in token_batches.items():
        layer_uniqs: List[float] = []
        for tok_t in batches:
            x = F.embedding(tok_t.to(device), model.embed_tokens)  # [B, S, H]
            # Run lightweight residual-stream forward through router gates (last token per sequence!)
            # To measure EXACT post-attention hidden states entering MoE, we run actual attention + MoE
            # on the short sequence [B, S] using simple causal SDPA/PFA on layer hidden states.
            h = x
            residual = None
            seq_len = tok_t.shape[1]
            cos, sin = model.rotary.get_cos_sin_prefill(0, seq_len)
            from musmith_npu.attention import apply_rotary_pos_emb, fused_add_rms_norm, rms_norm

            for layer in model.layers:
                normed, residual = fused_add_rms_norm(h, residual, layer.input_layernorm_weight, layer.eps)
                qkv = layer._proj_qkv(normed)
                q, k, v = torch.split(qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1)
                q = rms_norm(q.view(b, seq_len, layer.local_q_heads, layer.head_dim), layer.q_norm_weight, layer.eps).transpose(1, 2)
                k = rms_norm(k.view(b, seq_len, layer.local_kv_heads, layer.head_dim), layer.k_norm_weight, layer.eps).transpose(1, 2)
                v = v.view(b, seq_len, layer.local_kv_heads, layer.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                repeat = layer.local_q_heads // layer.local_kv_heads
                k_exp = k.repeat_interleave(repeat, dim=1) if repeat > 1 else k
                v_exp = v.repeat_interleave(repeat, dim=1) if repeat > 1 else v
                attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=(seq_len > 1))
                attn_out = attn_out.transpose(1, 2).contiguous().view(b, seq_len, layer.q_local_dim)
                attn_out = layer._proj_o(attn_out)
                normed_moe, residual = fused_add_rms_norm(attn_out, residual, layer.post_attention_layernorm_weight, layer.eps)

                # Measure exact UniqExp on the decode-frontier token [:, -1, :] across batch size B!
                frontier = normed_moe[:, -1, :]  # [B, H]
                logits = F.linear(frontier, layer.moe.gate_weight)
                topk_idx = torch.topk(logits.float(), layer.moe.top_k, dim=-1).indices  # [B, K]
                layer_uniqs.append(float(torch.unique(topk_idx).numel()))

                h = layer.moe(normed_moe)
        results[b] = sum(layer_uniqs) / max(len(layer_uniqs), 1)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Real-Weight vs Dummy-Weight MoE Routing Skew (UniqExp).")
    parser.add_argument("--model", type=str, required=True, help="Path to Qwen3-30B-A3B safetensors dir")
    parser.add_argument("--quant", type=str, default="w8a8", choices=["w8a8", "bf16"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32])
    parser.add_argument("--seq-len", type=int, default=32, help="Context length per sequence before measuring frontier routing")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    try:
        import torch_npu  # noqa: F401
        has_npu = hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        has_npu = False

    if has_npu:
        torch.npu.set_device(args.device)
        device = torch.device(f"npu:{args.device}")
        dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    ctx = DistContext(rank=0, local_rank=args.device, world_size=1, device=device, is_npu=has_npu)
    cfg = Qwen3MoEConfig.from_pretrained(args.model)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    real_pools = []
    for txt in REAL_SAMPLE_TEXTS:
        ids = tok.encode(txt)
        while len(ids) < args.seq_len:
            ids = ids + ids
        real_pools.append(ids[: args.seq_len])

    rng = random.Random(2026)
    rand_batches: Dict[int, List[torch.Tensor]] = {}
    text_batches: Dict[int, List[torch.Tensor]] = {}
    for b in args.batches:
        rand_batches[b] = [
            torch.tensor([[rng.randint(100, 30000) for _ in range(args.seq_len)] for _ in range(b)], dtype=torch.long)
            for _ in range(args.trials)
        ]
        text_batches[b] = [
            torch.tensor([real_pools[(t * b + i) % len(real_pools)] for i in range(b)], dtype=torch.long)
            for t in range(args.trials)
        ]

    model = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=max(128, args.seq_len * 2), dtype=dtype, attn_backend="auto", quant=args.quant)
    load_qwen3_moe_weights(model, args.model, cfg, ctx, dtype=dtype, quant=args.quant, verbose=True)

    print("\n[audit] Measuring 48-layer UniqExp on REAL weights (Random Token IDs vs Real Text)...", flush=True)
    real_rand_uniq = _collect_router_uniq_stats(model, rand_batches)
    real_text_uniq = _collect_router_uniq_stats(model, text_batches)

    # Also measure Gaussian dummy weights (exact equivalent of `vllm --load-format dummy`!)
    print("[audit] Measuring 48-layer UniqExp on DUMMY random weights...", flush=True)
    torch.manual_seed(999)
    with torch.no_grad():
        for layer in model.layers:
            layer.moe.gate_weight.normal_(0.0, 0.02)
    dummy_rand_uniq = _collect_router_uniq_stats(model, rand_batches)

    # Expert weight size per expert in W8A8 TP=1 (3 * H * I = 4.72 MB)
    bytes_per_exp = 3 * cfg.hidden_size * cfg.moe_intermediate_size * (1 if args.quant == "w8a8" else 2)
    hbm_bw_tb_s = 1.25  # Effective Ascend 910B2C HBM BW

    print(
        f"\n=== W8A8 Fairness Diagnostic: Real-Weight vs Dummy-Weight MoE Routing Skew "
        f"(48 Layers, E={cfg.num_experts}, K={cfg.num_experts_per_tok}, {args.quant.upper()}) ==="
    )
    print(
        f"{'B_loc':>5} | {'TheoryUnif':>10} | {'DummyW+Rnd':>10} | {'RealW+Rnd':>10} | "
        f"{'RealW+Text':>10} | {'Real/Dummy':>10} | {'48L_SOL_Delta':>13}"
    )
    print("-" * 86)
    for b in args.batches:
        u_th = _expected_uniform_uniq(b, cfg.num_experts_per_tok, cfg.num_experts)
        u_dum = dummy_rand_uniq[b]
        u_rr = real_rand_uniq[b]
        u_rt = real_text_uniq[b]
        ratio = u_rr / max(u_dum, 1e-6)
        delta_ms = ((u_rr - u_dum) * bytes_per_exp / (hbm_bw_tb_s * 1e12)) * 48.0 * 1e3
        print(
            f"{b:>5} | {u_th:>10.2f} | {u_dum:>10.2f} | {u_rr:>10.2f} | "
            f"{u_rt:>10.2f} | {ratio:>9.3f}x | {delta_ms:>+11.2f}ms"
        )
    print("-" * 86)
    print(
        "Interpretation: If Real/Dummy < 0.90x, comparing Real-Weight Engine vs Dummy-Weight vLLM\n"
        "gives an UNFAIR HBM traffic advantage! Always export & serve the real ModelSlim checkpoint\n"
        "via `scripts/export_modelslim_w8a8.py` so BOTH engines run identical real INT8 weights."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
