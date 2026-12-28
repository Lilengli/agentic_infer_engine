#!/usr/bin/env python3
"""End-to-end 4-card Qwen3-30B-A3B generation & Scenario-1 (B=1,2,4) benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.dist_utils import destroy_distributed, init_distributed
from musmith_npu.engine import EngineConfig, SpecializedEngine


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="µSmith-Ascend 4-card Qwen3-30B-A3B Scenario-1 Runner")
    p.add_argument(
        "--model-dir",
        type=str,
        default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B",
    )
    p.add_argument("--prompt", type=str, default="Explain what FlashAttention is in three concise sentences.")
    p.add_argument("--batch-sizes", type=str, default="1,2,4", help="Comma-separated Scenario-1 batch sizes")
    p.add_argument("--prompt-len", type=int, default=1024, help="Synthetic prompt length for Scenario-1 bench")
    p.add_argument("--gen-len", type=int, default=128, help="Tokens to generate per benchmark run")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--no-aclgraph", action="store_true", help="Disable ACLGraph (run Eager mode)")
    p.add_argument("--attn-backend", type=str, default="auto", choices=["auto", "fia", "sdpa"])
    p.add_argument("--quant", type=str, default="bf16", choices=["bf16", "w8a8"])
    p.add_argument("--attn-quant", type=str, default="bf16", choices=["bf16", "qkv_w8a8", "w8a8"], help="Attention quant mode (w8a8 uses Pure-AIC DenseCubeGemvInt8 + FusedDequant epilogues!)")
    p.add_argument("--lm-head-quant", type=str, default="bf16", choices=["bf16", "w8a8"], help="LM Head quant mode: bf16 (exact) or w8a8 (zero-stride Pure-AIC INT8 + FusedDequantArgmax, -0.28ms!)")
    p.add_argument("--moe-layout", type=str, default="nk", choices=["kn", "nk"], help="MoE expert weight layout: nk=[E,N,K] zero-stride HBM bursts (default) vs kn=[E,K,N]")
    p.add_argument("--moe-grouped-min-b", type=int, default=0, help="0=auto (TP=1 W8A8 -> 2; TP>=2 BF16 -> 6)")
    p.add_argument("--graph-unroll", type=int, default=1, help="Multi-step in-graph unroll factor (auto-enables in-graph advance if > 1)")
    p.add_argument("--no-cross-layer-fusion", action="store_true", help="Disable L3 cross-layer fusion (for A/B ablation)")
    p.add_argument("--in-graph-advance", action="store_true", help="Opt-in in-graph step advance (default False: async host-step is faster on CANN)")
    p.add_argument("--no-in-graph-advance", action="store_true", help="Explicitly disable in-graph step advance (default)")
    p.add_argument("--spec-decode", type=str, default="off", choices=["off", "ngram"], help="Lossless Prompt-Lookup N-gram speculative decoding (B=1)")
    p.add_argument("--spec-k", type=int, default=4)
    p.add_argument("--skip-text-demo", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ctx = init_distributed()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    max_b = max(batch_sizes)

    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=max_b,
        max_seq_len=args.max_seq_len,
        dtype=torch.bfloat16,
        use_aclgraph=not args.no_aclgraph,
        attn_backend=args.attn_backend,
        quant=args.quant,
        attn_quant=args.attn_quant,
        lm_head_quant=args.lm_head_quant,
        moe_layout=args.moe_layout,
        moe_grouped_min_b=args.moe_grouped_min_b,
        enable_cross_layer_fusion=not args.no_cross_layer_fusion,
        graph_unroll=args.graph_unroll,
        in_graph_step_advance=bool((args.in_graph_advance or args.graph_unroll > 1) and not args.no_in_graph_advance),
        spec_decode=args.spec_decode,
        spec_k=args.spec_k,
    )
    engine = SpecializedEngine(eng_cfg, ctx)

    # 1. Real text generation sanity check (verifies weights + RoPE + QK-Norm + MoE routing!)
    if not args.skip_text_demo:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        ids = tokenizer.encode(args.prompt, return_tensors="pt")
        res = engine.generate(ids, max_new_tokens=64, stop_on_eos=True)
        if ctx.is_main:
            text = tokenizer.decode(res.output_ids[0].tolist(), skip_special_tokens=True)
            print("\n=== Text Generation Sanity Check (B=1) ===")
            print(f"Prompt : {args.prompt}")
            print(f"Output : {text}")
            print(f"Timing : TTFT={res.ttft_ms:.2f} ms | TPOT={res.tpot_ms:.2f} ms | {res.output_tok_per_sec:.1f} tok/s")

    # 2. Scenario-1 Standardized Benchmark (B = 1, 2, 4, fixed prompt_len & gen_len)
    if ctx.is_main:
        mode = "ACLGraph" if engine._aclgraph_active else "Eager"
        print(f"\n=== µSmith-Ascend Scenario-1 Benchmark (Qwen3-30B-A3B, TP={ctx.world_size}, {args.quant.upper()}, {mode}) ===")
        print(f"{'Batch':>5} | {'PromptL':>7} | {'GenL':>5} | {'TTFT(ms)':>10} | {'TPOT(ms)':>10} | {'OutTok/s':>10}")
        print("-" * 64)

    for bsz in batch_sizes:
        # Deterministic synthetic prompt IDs in valid vocab range (reproducible A/B MoE routing!)
        torch.manual_seed(42 + bsz)
        synth_ids = torch.randint(100, 10000, (bsz, args.prompt_len), dtype=torch.int64)
        # Warmup (also captures exact-batch ACLGraph for B)
        _ = engine.generate(synth_ids, max_new_tokens=8, stop_on_eos=False)
        # Timed run
        res = engine.generate(synth_ids, max_new_tokens=args.gen_len, stop_on_eos=False)
        if ctx.is_main:
            print(
                f"{bsz:>5} | {args.prompt_len:>7} | {args.gen_len:>5} | "
                f"{res.ttft_ms:>10.2f} | {res.tpot_ms:>10.2f} | {res.output_tok_per_sec:>10.2f}",
                flush=True,
            )

    destroy_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
