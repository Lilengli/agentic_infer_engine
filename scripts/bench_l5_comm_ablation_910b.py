#!/usr/bin/env python3
"""Controlled L5 Interconnect Topology & Vocab-Sharded Sampling Ablations on Ascend 910B2C.

Directly implements GPT's two cleanest controlled L5 experiments (zero confounding variables!):
  - Exp L5-1 (P0-B Topology Sensitivity Isolation):
      Same `Qwen3-30B-A3B` BF16 weights, same `µSmith` engine, same `TP=2`, same inputs,
      swapping ONLY intra-island `HCCS` pair (e.g. `0,1`) vs cross-island `PHB/SYS` pair (e.g. `0,3`):
        (a) 96x AllReduce HCCL microbench across B = 1, 2, 4, 8, 16, 32 (48L * 2 AR/L, BF16 H=2048)
        (b) End-to-end TP=2 BF16 ACLGraph decode TPOT/TTFT across B = 1, 2, 4
  - Exp L5-2 (P1 LM Head Sampling Communication Ablation on TP=2 HCCS):
      Fixed hidden states `[B, 2048]` across B = 1, 4, 8, 16, 32 comparing:
        1. `Full_FP32_AllGather`           (607,744 B * B gathered, 1 collective)
        2. `Full_BF16_AllGather`           (303,872 B * B gathered, 1 collective)
        3. `Sharded_TopK64_LSE_3Col`       (1,544 B * B gathered, 3 collectives)
        4. `Sharded_TopK64_LSE_Packed1Col` (1,032 B * B gathered, 1 int32-packed collective!)
      verifying BOTH exact numerical parity (Top-64 ID match + max LSE abs err) AND wall-clock us!

Usage on Ascend 910B2C 3+1 node (`0,1,2`=HCCS, `3`=PHB):
  source /tmp/musmith_ops_build/env.sh
  python3 -u scripts/bench_l5_comm_ablation_910b.py --hccs-pair 0,1 --slow-pair 0,3
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _worker_topo_and_sampling(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from musmith_npu.dist_utils import (
        all_gather_concat,
        all_reduce_sum,
        barrier,
        destroy_distributed,
        init_distributed,
        synchronize,
    )
    from musmith_npu.engine import EngineConfig, SpecializedEngine

    ctx = init_distributed()
    results: Dict[str, Any] = {
        "pair_label": args.pair_label,
        "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""),
        "world_size": ctx.world_size,
    }

    # --- Part A: Pure 96x AllReduce HCCL Microbench (48L * 2 AR/L, BF16 H=2048) ---
    ar_rows = []
    for bsz in [1, 2, 4, 8, 16, 32]:
        buf = torch.randn((bsz, 1, 2048), dtype=torch.bfloat16, device=ctx.device)
        for _ in range(10):
            all_reduce_sum(buf, ctx)
        synchronize(ctx)
        barrier(ctx)
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            for _ in range(96):
                all_reduce_sum(buf, ctx)
        synchronize(ctx)
        ms_96 = (time.perf_counter() - t0) * 1000.0 / iters
        ar_rows.append(
            {
                "batch_size": bsz,
                "bytes_per_ar": bsz * 2048 * 2,
                "ms_per_step_96ar": round(ms_96, 3),
                "us_per_ar": round((ms_96 * 1000.0) / 96.0, 2),
            }
        )
    results["allreduce_96x_microbench"] = ar_rows

    # --- Part B: End-to-End TP=2 BF16 ACLGraph Benchmark (same engine, weights & prompts!) ---
    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=4,
        max_seq_len=1536,
        dtype=torch.bfloat16,
        use_aclgraph=True,
        quant="bf16",
    )
    engine = SpecializedEngine(eng_cfg, ctx, verbose=False)
    e2e_rows = []
    for bsz in [1, 2, 4]:
        torch.manual_seed(2027 + bsz)
        prompt_ids = torch.randint(100, 10000, (bsz, args.prompt_len), dtype=torch.int64)
        _ = engine.generate(prompt_ids, max_new_tokens=16, stop_on_eos=False)
        tpots = []
        ttfts = []
        for _ in range(args.repeats):
            res = engine.generate(prompt_ids, max_new_tokens=args.gen_len, stop_on_eos=False)
            tpots.append(float(res.tpot_ms))
            ttfts.append(float(res.ttft_ms))
        e2e_rows.append(
            {
                "batch_size": bsz,
                "ttft_mean_ms": round(statistics.mean(ttfts), 2),
                "tpot_mean_ms": round(statistics.mean(tpots), 3),
                "tpot_std_ms": round(statistics.stdev(tpots), 3) if len(tpots) > 1 else 0.0,
                "out_tok_s": round(1000.0 * bsz / max(statistics.mean(tpots), 1e-6), 2),
            }
        )
    results["e2e_tp2_bf16_aclgraph"] = e2e_rows

    # --- Part C (Optional, run on HCCS pair): P1 LM Head + Sampling Communication Ablation ---
    if args.run_sampling_ablation:
        samp_rows = []
        for bsz in [1, 4, 8, 16, 32]:
            torch.manual_seed(9000 + bsz)
            h = torch.randn((bsz, 2048), dtype=torch.bfloat16, device=ctx.device)

            # Verify exact parity between full logits, 3-col sharded, and packed 1-col sharded!
            full_bf16 = engine.model._lm_head_full_logits(h)
            ref_lse = torch.logsumexp(full_bf16.float(), dim=-1)
            ref_vals, ref_ids = torch.topk(full_bf16.float(), k=64, dim=-1, sorted=True)

            v3, id3, lse3 = engine.model._lm_head_topk_for_sampling(h, top_k_cand=64, packed_comm=False)
            v1, id1, lse1 = engine.model._lm_head_topk_for_sampling(h, top_k_cand=64, packed_comm=True)
            id3_match = float((id3 == ref_ids).float().mean().item()) * 100.0
            id1_match = float((id1 == ref_ids).float().mean().item()) * 100.0
            lse1_err = float((lse1 - ref_lse).abs().max().item())

            def _bench(fn, iters: int = 80) -> float:
                for _ in range(15):
                    fn()
                synchronize(ctx)
                barrier(ctx)
                t0 = time.perf_counter()
                for _ in range(iters):
                    fn()
                synchronize(ctx)
                return round((time.perf_counter() - t0) * 1e6 / iters, 2)

            us_full_fp32 = _bench(
                lambda: torch.topk(
                    all_gather_concat(engine.model._lm_head_local(h).float(), ctx, dim=-1),
                    k=64,
                    dim=-1,
                )
            )
            us_full_bf16 = _bench(
                lambda: torch.topk(
                    all_gather_concat(engine.model._lm_head_local(h), ctx, dim=-1).float(),
                    k=64,
                    dim=-1,
                )
            )
            us_3col = _bench(lambda: engine.model._lm_head_topk_for_sampling(h, top_k_cand=64, packed_comm=False))
            us_1col = _bench(lambda: engine.model._lm_head_topk_for_sampling(h, top_k_cand=64, packed_comm=True))

            samp_rows.append(
                {
                    "batch_size": bsz,
                    "full_fp32_us": us_full_fp32,
                    "full_bf16_us": us_full_bf16,
                    "sharded_3col_us": us_3col,
                    "sharded_packed1col_us": us_1col,
                    "speedup_1col_vs_full_bf16": round(us_full_bf16 / max(us_1col, 1e-6), 2),
                    "speedup_1col_vs_3col": round(us_3col / max(us_1col, 1e-6), 2),
                    "top64_id_match_3col_pct": round(id3_match, 2),
                    "top64_id_match_1col_pct": round(id1_match, 2),
                    "max_lse_abs_err_1col": round(lse1_err, 7),
                }
            )
        results["p1_sampling_comm_ablation"] = samp_rows

    if ctx.is_main:
        Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    destroy_distributed()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Controlled L5 Interconnect & Sampling Ablation on 910B2C")
    p.add_argument("--model-dir", type=str, default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B")
    p.add_argument("--hccs-pair", type=str, default="0,1", help="Intra-island HCCS device pair (e.g. 0,1)")
    p.add_argument("--slow-pair", type=str, default="0,3", help="Cross-island PHB/SYS device pair (e.g. 0,3)")
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--gen-len", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--master-port", type=int, default=29711)
    p.add_argument("--out-dir", type=str, default="/tmp/l5_comm_ablation_910b")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--pair-label", type=str, default="", help=argparse.SUPPRESS)
    p.add_argument("--out-json", type=str, default="", help=argparse.SUPPRESS)
    p.add_argument("--run-sampling-ablation", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        return _worker_topo_and_sampling(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [
        ("HCCS_intra_island", args.hccs_pair, True),
        ("PHB_cross_island", args.slow_pair, False),
    ]
    all_out: Dict[str, Any] = {}
    for idx, (label, devs, do_samp) in enumerate(pairs):
        out_json = out_dir / f"{label}.json"
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = devs
        env["HCCL_IF_BASE_PORT"] = str(60200 + idx * 100)
        cmd = [
            "torchrun",
            "--nproc_per_node=2",
            f"--master_port={args.master_port + idx}",
            str(Path(__file__).resolve()),
            "--worker",
            "--pair-label",
            label,
            "--model-dir",
            args.model_dir,
            "--prompt-len",
            str(args.prompt_len),
            "--gen-len",
            str(args.gen_len),
            "--repeats",
            str(args.repeats),
            "--out-json",
            str(out_json),
        ]
        if do_samp:
            cmd.append("--run-sampling-ablation")
        print(f"\n>>> [L5 Ablation] Running {label} on devices={devs} ...", flush=True)
        proc = subprocess.run(cmd, env=env, text=True)
        if proc.returncode != 0:
            return proc.returncode
        all_out[label] = json.loads(out_json.read_text(encoding="utf-8"))

    # Print clean P0-B and P1 tables
    hccs = all_out["HCCS_intra_island"]
    slow = all_out["PHB_cross_island"]

    print("\n" + "=" * 96)
    print("=== [Exp L5-1a] Controlled 96x AllReduce Microbench (48L*2, BF16 H=2048): HCCS vs Cross-Island ===")
    print("=" * 96)
    print(f"{'Batch':>5} | {'Bytes/AR':>9} | {'HCCS 96AR(ms)':>13} | {'Slow 96AR(ms)':>13} | {'Penalty(ms)':>11} | {'Slow/HCCS':>9}")
    print("-" * 96)
    for r_h, r_s in zip(hccs["allreduce_96x_microbench"], slow["allreduce_96x_microbench"]):
        pen = r_s["ms_per_step_96ar"] - r_h["ms_per_step_96ar"]
        ratio = r_s["ms_per_step_96ar"] / max(r_h["ms_per_step_96ar"], 1e-6)
        print(
            f"{r_h['batch_size']:5d} | {r_h['bytes_per_ar']:9d} | {r_h['ms_per_step_96ar']:13.3f} | "
            f"{r_s['ms_per_step_96ar']:13.3f} | {pen:+11.3f} | {ratio:8.2f}x"
        )

    print("\n" + "=" * 96)
    print("=== [Exp L5-1b] Controlled End-to-End TP=2 BF16 ACLGraph Decode: HCCS vs Cross-Island ===")
    print("=" * 96)
    print(f"{'Batch':>5} | {'HCCS TPOT(ms)':>13} | {'Slow TPOT(ms)':>13} | {'Delta(ms)':>10} | {'HCCS Tok/s':>10} | {'Slow Tok/s':>10}")
    print("-" * 96)
    for r_h, r_s in zip(hccs["e2e_tp2_bf16_aclgraph"], slow["e2e_tp2_bf16_aclgraph"]):
        d = r_s["tpot_mean_ms"] - r_h["tpot_mean_ms"]
        print(
            f"{r_h['batch_size']:5d} | {r_h['tpot_mean_ms']:13.3f} | {r_s['tpot_mean_ms']:13.3f} | "
            f"{d:+10.3f} | {r_h['out_tok_s']:10.2f} | {r_s['out_tok_s']:10.2f}"
        )

    print("\n" + "=" * 114)
    print("=== [Exp L5-2] P1 TP=2 HCCS LM Head + Sampling Comm Ablation (Full FP32/BF16 vs 3-Col vs Packed 1-Col) ===")
    print("=" * 114)
    print(
        f"{'Batch':>5} | {'FullFP32(us)':>12} | {'FullBF16(us)':>12} | {'3-Col(us)':>10} | {'Pack1Col(us)':>12} | "
        f"{'1C vs BF16':>10} | {'1C vs 3C':>8} | {'ID%':>6} | {'LSE_Err'}"
    )
    print("-" * 114)
    for r in hccs.get("p1_sampling_comm_ablation", []):
        print(
            f"{r['batch_size']:5d} | {r['full_fp32_us']:12.2f} | {r['full_bf16_us']:12.2f} | "
            f"{r['sharded_3col_us']:10.2f} | {r['sharded_packed1col_us']:12.2f} | "
            f"{r['speedup_1col_vs_full_bf16']:9.2f}x | {r['speedup_1col_vs_3col']:7.2f}x | "
            f"{r['top64_id_match_1col_pct']:5.1f}% | {r['max_lse_abs_err_1col']:.2e}"
        )
    print("=" * 114)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved L5 ablation summary -> {summary_path}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
