#!/usr/bin/env python3
"""Regime-II 4-Card Enterprise Serving Benchmark (DP=4 x TP=1 Hybrid W8A8-MoE, Zero-RoCE).

Apples-to-apples closed-loop Continuous Batching benchmark against 4-card official `vllm-ascend`:
  - Sweeps global concurrency C in [16, 32, 64, 65] (explicitly testing the 64 -> 65 cliff!).
  - Uses Chunked Prefill (chunk_size=512) + Workload-Aware DP-Solved ACLGraph Buckets (<= 7 graphs).
  - Prints full vllm-style TTFT/TPOT/ITL/tok-s tables + direct speedup comparison vs vllm-ascend.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_engine.server_dp4 import DP4Coordinator, ServingBenchmarkMetrics


# Verified 4-card official vllm-ascend baselines on 4x Ascend 910B2C
# (Qwen3-30B-A3B, input=1024, output=256):
VLLM_4CARD_DP4_W8A8_REF = {
    16: {"out_tok_s": 448.75, "tpot_ms": 33.16, "p99_ttft_ms": 982.50},
    19: {"out_tok_s": 535.05, "tpot_ms": 32.94, "p99_ttft_ms": 966.95},
    27: {"out_tok_s": 734.41, "tpot_ms": 33.95, "p99_ttft_ms": 1079.16},
    32: {"out_tok_s": 825.80, "tpot_ms": 35.77, "p99_ttft_ms": 1179.31},
    38: {"out_tok_s": 978.23, "tpot_ms": 35.73, "p99_ttft_ms": 1227.03},
    53: {"out_tok_s": 1303.74, "tpot_ms": 37.11, "p99_ttft_ms": 1413.90},
    64: {"out_tok_s": 1387.25, "tpot_ms": 41.93, "p99_ttft_ms": 2080.95},
    65: {"out_tok_s": 1226.04, "tpot_ms": 49.37, "p99_ttft_ms": 1469.44},
}

# Verified 4-card Full-Opt vllm-ascend DP=2 x TP=2 x EP=4 BF16 on exact same 2+2 HCCS node
# (with --async-scheduling, --enable-chunked-prefill, --max-num-batched-tokens 8192,
#  FULL_DECODE_ONLY + our exact 7-bucket [1,8,16,24,32,34,40]!)
VLLM_4CARD_DP2TP2_BF16_REF = {
    16: {"out_tok_s": 469.18, "tpot_ms": 30.33, "p99_ttft_ms": 1364.32},
    32: {"out_tok_s": 807.02, "tpot_ms": 35.20, "p99_ttft_ms": 1686.62},
    64: {"out_tok_s": 1334.14, "tpot_ms": 42.77, "p99_ttft_ms": 2645.49},
    65: {"out_tok_s": 1427.65, "tpot_ms": 41.33, "p99_ttft_ms": 1621.78},
}


def _print_vllm_style_block(m: ServingBenchmarkMetrics) -> None:
    print("============ Enterprise DP=4 Serving Benchmark Result ============")
    print(f"Successful requests:                     {m.num_prompts}")
    print(f"Maximum request concurrency:             {m.concurrency}")
    print(f"Benchmark duration (s):                  {m.duration_s:.2f}")
    print(f"Total input tokens:                      {m.total_input_tokens}")
    print(f"Total generated tokens:                  {m.total_output_tokens}")
    print(f"Request throughput (req/s):              {m.req_throughput:.2f}")
    print(f"Output token throughput (tok/s):         {m.output_tok_per_s:.2f}")
    print(f"Total token throughput (tok/s):          {m.total_tok_per_s:.2f}")
    print(f"ACLGraph bucket pad waste (%):           {m.pad_waste_pct:.2f}%  (buckets={m.buckets})")
    print("---------------Time to First Token----------------")
    print(f"Mean TTFT (ms):                          {m.mean_ttft_ms:.2f}")
    print(f"Median TTFT (ms):                        {m.median_ttft_ms:.2f}")
    print(f"P99 TTFT (ms):                           {m.p99_ttft_ms:.2f}")
    print("-----Time per Output Token (excl. 1st token)------")
    print(f"Mean TPOT (ms):                          {m.mean_tpot_ms:.2f}")
    print(f"Median TPOT (ms):                        {m.median_tpot_ms:.2f}")
    print(f"P99 TPOT (ms):                           {m.p99_tpot_ms:.2f}")
    print("---------------Inter-token Latency----------------")
    print(f"Mean ITL (ms):                           {m.mean_itl_ms:.2f}")
    print(f"Median ITL (ms):                         {m.median_itl_ms:.2f}")
    print(f"P99 ITL (ms):                            {m.p99_itl_ms:.2f}")
    print("==================================================================\n", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="4-Card DP=4 Enterprise Serving Benchmark (Qwen3-30B-A3B W8A8).")
    parser.add_argument("--model", type=str, required=True, help="Path to Qwen3-30B-A3B safetensors dir")
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--tp-size", type=int, default=1, help="TP size per DP replica (1 for DP=4xTP=1, 2 for DP=2xTP=2)")
    parser.add_argument("--quant", type=str, default="w8a8", choices=["w8a8", "bf16"])
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[16, 32, 64, 65])
    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--num-prompts-mult", type=int, default=2, help="num_prompts = max(C * mult, 32)")
    parser.add_argument("--max-slots", type=int, default=48, help="Max KV slots per DP replica (4x48=192)")
    parser.add_argument("--max-graph-batch", type=int, default=32, help="Max ACLGraph bucket per replica (4x32=128)")
    parser.add_argument("--max-seq-len", type=int, default=1536, help="128-aligned KV buffer length")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--prefill-token-budget", type=int, default=2048, help="Max ragged batched prefill tokens/step")
    parser.add_argument("--max-buckets", type=int, default=7, help="Ascend 910B Stream budget <= 7")
    parser.add_argument("--bucket-anchors", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--buckets", type=int, nargs="+", default=None, help="Optional manual bucket list override for ablation")
    parser.add_argument("--target-local-b", type=float, default=16.0)
    parser.add_argument("--moe-crossover-t", type=int, default=16)
    parser.add_argument("--no-aclgraph", action="store_true")
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    coord = DP4Coordinator(
        model_dir=args.model,
        device_ids=args.devices,
        tp_size=args.tp_size,
        quant=args.quant,
        max_slots_per_replica=args.max_slots,
        max_graph_batch=args.max_graph_batch,
        max_seq_len=args.max_seq_len,
        chunk_size=args.chunk_size,
        prefill_token_budget=args.prefill_token_budget,
        buckets=args.buckets,
        max_buckets=args.max_buckets,
        bucket_anchors=args.bucket_anchors,
        target_mean_local_b=args.target_local_b,
        moe_crossover_t=args.moe_crossover_t,
        use_aclgraph=not args.no_aclgraph,
        manifest_path=args.manifest if Path(args.manifest).exists() else None,
        verbose=True,
    )

    try:
        # 1. Text generation sanity check across all replicas
        if not args.skip_sanity:
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
                prompt_text = "Explain what FlashAttention is in two concise sentences."
                ids = tok.encode(prompt_text)
                sanity_prompts = [ids for _ in range(coord.num_replicas)]
                _, results = coord.run_closed_loop_benchmark(
                    prompts=sanity_prompts,
                    max_new_tokens=48,
                    max_concurrency=coord.num_replicas,
                    ignore_eos=False,
                )
                print(f"\n=== {coord.num_replicas}-Replica (TP={coord.tp_size}) Sanity Check ===")
                for r in results[:2]:
                    txt = tok.decode(r.generated_ids, skip_special_tokens=True).replace("\n", " ")
                    print(f"[DP{r.replica_id}] TTFT={r.ttft_ms:.1f}ms TPOT={r.tpot_ms:.2f}ms | {txt}")
                print("", flush=True)
            except Exception as exc:
                print(f"[sanity][WARN] Skipped tokenizer decode: {exc}", flush=True)

        # 2. Closed-loop concurrency sweep
        rng = random.Random(2026)
        all_metrics: List[ServingBenchmarkMetrics] = []

        for conc in args.concurrencies:
            num_prompts = max(conc * args.num_prompts_mult, 32)
            prompts = [
                [rng.randint(100, 30000) for _ in range(args.prompt_len)]
                for _ in range(num_prompts)
            ]
            print(
                f"[bench] Running DP={len(args.devices)} closed-loop benchmark: "
                f"conc={conc}, num_prompts={num_prompts}, in={args.prompt_len}, out={args.gen_len}...",
                flush=True,
            )
            m, _ = coord.run_closed_loop_benchmark(
                prompts=prompts,
                max_new_tokens=args.gen_len,
                max_concurrency=conc,
                ignore_eos=True,
            )
            all_metrics.append(m)
            _print_vllm_style_block(m)

        # 3. Summary Comparison Table
        ref_map = VLLM_4CARD_DP2TP2_BF16_REF if args.quant == "bf16" else VLLM_4CARD_DP4_W8A8_REF
        ref_col = "vs vLLM-FullOpt" if args.quant == "bf16" else "vs vLLM-DP4"
        print(
            f"=== µSmith-Ascend Regime-II Summary (Qwen3-30B-A3B, DP={coord.num_replicas} x TP={coord.tp_size} "
            f"{args.quant.upper()}, in={args.prompt_len}, out={args.gen_len}) ==="
        )
        print(
            f"{'Conc':>5} | {'OutTok/s':>9} | {'MeanTPOT':>9} | {'MeanTTFT':>9} | "
            f"{'P99TTFT':>9} | {'PadWaste':>8} | {ref_col:>15}"
        )
        print("-" * 82)
        for m in all_metrics:
            vs_str = "-"
            if m.concurrency in ref_map and args.prompt_len == 1024 and args.gen_len == 256:
                ref = ref_map[m.concurrency]
                sp = m.output_tok_per_s / ref["out_tok_s"]
                vs_str = f"{sp:.2f}x ({ref['out_tok_s']:.0f})"
            print(
                f"{m.concurrency:5d} | {m.output_tok_per_s:9.2f} | {m.mean_tpot_ms:7.2f}ms | "
                f"{m.mean_ttft_ms:7.2f}ms | {m.p99_ttft_ms:7.2f}ms | {m.pad_waste_pct:7.2f}% | {vs_str:>15}"
            )
        print("-" * 82)
    finally:
        coord.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
