#!/usr/bin/env python3
"""Held-Out Shape & Trace Real-Hardware DP Verification on Ascend 910B2C (Driven via plan.json!).

Directly addresses the two priority verification experiments from independent DP audit:
  1. Experiment A (L3 Held-Out Shapes — DP Prediction vs Exhaustive Executable Plans):
       Runs executable Scenario-1 plans (driven via `ExecutionPlan` JSON with full `DispatchAuditLog`
       reporting `plan_id`, `hit_kernels`, `fallback_reasons`, `actual_buckets`) across held-out
       `(B, PromptL)` shapes, repeating `repeats` times to report `mean ± std`, Spearman rho,
       Kendall tau, and Regret vs Oracle Best (%).
  2. Experiment B (L4.2 Held-Out Concurrency Trace Replay — Fixed vs Padding DP vs Measured-Latency DP):
       Measures real single-step `ACLGraph` latency `T_meas(b)` across `b = 1..max_b` on 1x 910B2C,
       solves `solve_joint_dp_buckets` directly on REAL silicon latency measurements, and replays
       an independent held-out request concurrency trace (never used during planning!) comparing:
         - Fixed uniform-step buckets (`[1, 2, 4, 8, 16, 24, 32]`)
         - Padding-Only DP (`solve_anchored_optimal_buckets`)
         - Measured-Latency Joint DP (`solve_joint_dp_buckets` on real NPU timings)
       reporting total replay time, throughput, P50/P99 step latency, PadWaste, and fallback/overflow rate.

Usage on Ascend 910B2C:
  source /tmp/musmith_ops_build/env.sh
  ASCEND_RT_VISIBLE_DEVICES=0 python3 -u scripts/verify_dp_heldout_910b.py --exp both
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_engine.bucket_planner import (
    make_enterprise_concurrency_profile,
    select_bucket,
    solve_anchored_optimal_buckets,
)
from hw_opt_framework.l0_modeler import TOPO_PRESET_TEXTS, load_model_spec, parse_npu_smi_topo
from hw_opt_framework.l1_l5_planner import build_precision_ring_dag_s2, plan_parallelism_s1
from hw_opt_framework.l3_fusion_search import search_periodic_ring_fusion
from hw_opt_framework.l4_bucketing import WorkloadSample, solve_joint_dp_buckets
from hw_opt_framework.schemas import HardwareSpec, PrecisionSpec
from musmith_npu.plan_dispatch import ExecutionPlan


# Executable Scenario-1 candidate plans (each maps cleanly to a concrete ExecutionPlan JSON!)
EXECUTABLE_PLANS: List[Dict[str, Any]] = [
    {
        "plan_id": "P0_bf16attn_kn_nocross",
        "attn_quant": "bf16",
        "lm_head_quant": "bf16",
        "moe_layout": "kn",
        "cross_layer_fusion": False,
        "moe_dispatch_policy": "auto",
    },
    {
        "plan_id": "P1_bf16attn_kn_cross",
        "attn_quant": "bf16",
        "lm_head_quant": "bf16",
        "moe_layout": "kn",
        "cross_layer_fusion": True,
        "moe_dispatch_policy": "auto",
    },
    {
        "plan_id": "P2_w8attn_kn_cross",
        "attn_quant": "w8a8",
        "lm_head_quant": "bf16",
        "moe_layout": "kn",
        "cross_layer_fusion": True,
        "moe_dispatch_policy": "auto",
    },
    {
        "plan_id": "P3_w8attn_nk_nocross",
        "attn_quant": "w8a8",
        "lm_head_quant": "bf16",
        "moe_layout": "nk",
        "cross_layer_fusion": False,
        "moe_dispatch_policy": "auto",
    },
    {
        "plan_id": "P4_w8attn_nk_cross",
        "attn_quant": "w8a8",
        "lm_head_quant": "bf16",
        "moe_layout": "nk",
        "cross_layer_fusion": True,
        "moe_dispatch_policy": "auto",
    },
    {
        "plan_id": "P5_full_w8_nk_cross_indexed",
        "attn_quant": "w8a8",
        "lm_head_quant": "w8a8",
        "moe_layout": "nk",
        "cross_layer_fusion": True,
        "moe_dispatch_policy": "indexed",
    },
    {
        "plan_id": "P6_full_w8_nk_cross_auto",
        "attn_quant": "w8a8",
        "lm_head_quant": "w8a8",
        "moe_layout": "nk",
        "cross_layer_fusion": True,
        "moe_dispatch_policy": "auto",
    },
]


def _rank_list(vals: List[float]) -> List[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    rx = _rank_list(xs)
    ry = _rank_list(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 1e-12 else 0.0


def kendall_tau(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 1.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 or dy == 0:
                continue
            if dx * dy > 0:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return round((conc - disc) / tot, 4) if tot > 0 else 0.0


def predict_plan_latency_ms(plan: Dict[str, Any], bsz: int, seq_kv: int) -> float:
    """Predict full-model single-step decode latency via L0.1/L0.2/L1/L3 DP for a given executable plan.

    Directly feeds `moe_layout` (`nk` burst-contiguous vs `kn` strided) and `moe_dispatch_policy`
    (`indexed` B*K reads vs `auto`/`compact` deduplicated UniqE reads + compact-group overhead)
    into `PrecisionSpec -> build_precision_ring_dag_s2 -> search_periodic_ring_fusion`!
    """
    hw = HardwareSpec()
    model = load_model_spec("qwen3-30b-a3b")
    topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_1card"])
    aw = 8 if plan["attn_quant"] == "w8a8" else 16
    lm = 8 if plan["lm_head_quant"] == "w8a8" else 16
    prec = PrecisionSpec(
        name=plan["plan_id"],
        attn_weight_bits=aw,
        attn_act_bits=aw,
        moe_weight_bits=8,
        moe_act_bits=8,
        lm_head_bits=lm,
        moe_layout=str(plan.get("moe_layout", "nk")),
        moe_dispatch_policy=str(plan.get("moe_dispatch_policy", "auto")),
    )
    par = plan_parallelism_s1(hw=hw, topo=topo, model=model, precision=prec, force_dp=1, force_tp=1)
    nodes, _ = build_precision_ring_dag_s2(model, prec, par, hw, batch_local=bsz, seq_len=seq_kv, phase="decode")
    res = search_periodic_ring_fusion(nodes, hw, tp=1, comm_link="X", num_layers=model.num_layers)
    t_48l_ms = float(res["metrics"]["full_model_t_fused_with_launch_ms"])
    if not plan["cross_layer_fusion"]:
        # Without cross-layer #16: +1 extra kernel launch/layer (+1.2us * 48 = +0.058ms) + 84KB*B/layer HBM
        t_48l_ms += 48.0 * (hw.kernel_launch_overhead_us + (84 * 1024 * bsz) / (hw.hbm_bw_gbs * 1e3)) / 1e3
    lm_bytes = model.hidden_size * model.vocab_size * (lm / 8.0)
    t_lm_ms = (lm_bytes / (hw.hbm_bw_gbs * 1e6)) + hw.kernel_launch_overhead_us / 1e3
    return round(t_48l_ms + t_lm_ms, 4)


def generate_heldout_concurrency_trace(num_steps: int = 2000, max_b: int = 32, seed: int = 2027) -> List[int]:
    """Generate an independent held-out request-concurrency trace (never used by the bucket planner!).

    Models realistic bursty multi-user arrivals + heavy-tailed completion decay (mixture of
    low-traffic valley, medium-burst plateau, and occasional spike up to `max_b + 3`).
    """
    rng = random.Random(seed)
    trace: List[int] = []
    cur = 4
    for step in range(num_steps):
        phase = (step // 250) % 4
        if phase == 0:
            target = rng.choice([2, 3, 5, 6, 7])
        elif phase == 1:
            target = rng.choice([10, 12, 14, 15, 17, 19])
        elif phase == 2:
            target = rng.choice([20, 22, 25, 27, 30, 32, 34])
        else:
            target = max(1, cur - rng.choice([0, 1, 1, 2]))
        if cur < target:
            cur += rng.choice([1, 2])
        elif cur > target:
            cur -= rng.choice([1, 1, 2])
        cur = max(1, min(max_b + 3, cur))
        trace.append(cur)
    return trace


def _run_exp_a_worker(args: argparse.Namespace) -> int:
    import torch
    from musmith_npu.dist_utils import destroy_distributed, init_distributed, synchronize
    from musmith_npu.engine import EngineConfig, SpecializedEngine

    ctx = init_distributed()
    plan_file = Path(args.plan_file)
    shapes = [(int(s.split("x")[0]), int(s.split("x")[1])) for s in args.shapes.split(",")]
    max_b = max(b for b, _ in shapes)
    max_s = max(pl + 160 for _, pl in shapes)

    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=max_b,
        max_seq_len=max(2048, ((max_s + 255) // 256) * 256),
        dtype=torch.bfloat16,
        use_aclgraph=True,
        quant="w8a8",
        plan_json=str(plan_file),
    )
    engine = SpecializedEngine(eng_cfg, ctx, verbose=False)
    plan_dict = json.loads(plan_file.read_text(encoding="utf-8"))

    out_rows = []
    for bsz, prompt_len in shapes:
        torch.manual_seed(77 + bsz * 1000 + prompt_len)
        prompt_ids = torch.randint(100, 10000, (bsz, prompt_len), dtype=torch.int64)
        # Warmup once
        _ = engine.generate(prompt_ids, max_new_tokens=16, stop_on_eos=False)
        tpots = []
        for _ in range(args.repeats):
            res = engine.generate(prompt_ids, max_new_tokens=args.gen_len, stop_on_eos=False)
            tpots.append(float(res.tpot_ms))
        mean_ms = statistics.mean(tpots)
        std_ms = statistics.stdev(tpots) if len(tpots) > 1 else 0.0
        pred_ms = predict_plan_latency_ms(plan_dict, bsz=bsz, seq_kv=prompt_len + args.gen_len // 2)
        out_rows.append(
            {
                "plan_id": plan_dict["plan_id"],
                "batch_size": bsz,
                "prompt_len": prompt_len,
                "pred_ms": pred_ms,
                "meas_mean_ms": round(mean_ms, 3),
                "meas_std_ms": round(std_ms, 3),
                "samples_ms": [round(x, 3) for x in tpots],
            }
        )

    audit = engine.get_dispatch_audit()
    payload = {"plan_id": plan_dict["plan_id"], "rows": out_rows, "dispatch_audit": audit}
    Path(args.out_json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    destroy_distributed()
    return 0


def _run_exp_b_trace_replay(args: argparse.Namespace) -> int:
    """Measure real 910B2C latencies, solve DP, capture REAL ACLGraphs per policy, & replay held-out trace!"""
    import torch
    from musmith_npu.config import Qwen3MoEConfig
    from musmith_npu.dist_utils import destroy_distributed, init_distributed, synchronize
    from musmith_npu.kernels import load_custom_kernels
    from musmith_npu.model import Qwen3MoEModel
    from musmith_npu.weights import load_qwen3_moe_weights
    from enterprise_engine.worker import EnterpriseReplicaWorker

    ctx = init_distributed()
    load_custom_kernels(verbose=False)
    cfg = Qwen3MoEConfig.from_pretrained(args.model_dir)
    model = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=1536, dtype=torch.bfloat16, quant="w8a8")
    load_qwen3_moe_weights(model, args.model_dir, cfg, ctx, dtype=torch.bfloat16, quant="w8a8", verbose=False)

    max_b = args.max_b
    prefix_len = 512

    def _populate_real_kv_prefixes(w: EnterpriseReplicaWorker) -> None:
        """Populate real KV cache entries up to `prefix_len` across all slots so FIA scans real KV!"""
        torch.manual_seed(2027)
        prompt = torch.randint(100, 10000, (1, prefix_len), dtype=torch.long, device=ctx.device)
        w.reset_state()
        _ = w.forward_chunk_prefill(prompt, slot_id=0, start_pos=0, compute_next_token=False)
        for s in range(1, max_b + 4):
            w.kv_pool.clone_prefix_slots(0, [s], prefix_len)
        for s in range(max_b + 4):
            w._init_slot_mask_after_prefill(s, prefix_len)
        synchronize(ctx)

    # 1. Measure calibration latency table T_meas(b) (with real populated KV prefixes!) for B=1..max_b+3
    meas_table_ms: Dict[int, float] = {}
    probe_worker = EnterpriseReplicaWorker(
        model=model, cfg=cfg, max_slots=max_b + 4, max_graph_batch=max_b, max_seq_len=1536,
        buckets=[max_b], use_aclgraph=False,
    )
    _populate_real_kv_prefixes(probe_worker)
    print(f"\n>>> [Exp B] Calibrating real 910B2C Decode latency (real KV S={prefix_len}) for B=1..{max_b + 3} ...", flush=True)
    for b in range(1, max_b + 4):
        tok_list = [100 + i for i in range(b)]
        pos_list = [prefix_len for _ in range(b)]
        for _ in range(3):
            probe_worker.execute_decode_batch(b, False, tok_list, pos_list)
        synchronize(ctx)
        t0 = time.perf_counter()
        iters = 15
        for _ in range(iters):
            probe_worker.execute_decode_batch(b, False, tok_list, pos_list)
        synchronize(ctx)
        meas_table_ms[b] = round((time.perf_counter() - t0) * 1000.0 / iters, 3)

    # 2. Build 3 bucketing policies under IDENTICAL max_graphs=7 budget & matched anchors=(1,4,8)
    #    (plus unconstrained MeasuredLat_DP with anchor=(1,) to isolate objective vs anchor effect!)
    fixed_buckets = [1, 2, 4, 8, 16, 24, max_b]
    train_profile = make_enterprise_concurrency_profile(target_mean_local_b=16.0, max_local_b=max_b, std=5.0)
    pad_dp_buckets = solve_anchored_optimal_buckets(train_profile, max_buckets=7, max_batch=max_b, anchors=(1, 4, 8))
    train_samples = [WorkloadSample(batch=b, seq_kv=prefix_len, prob=p) for b, p in train_profile.items()]
    meas_dp_anchored = solve_joint_dp_buckets(
        samples=train_samples,
        moe_catalog={"Measured_910B_Step": lambda b, _s: meas_table_ms[b] * 1000.0},
        attn_catalog={"Zero": lambda _b, _s: 0.0},
        max_graphs=7,
        mandatory_buckets=[1, 4, 8],
    )
    meas_dp_free = solve_joint_dp_buckets(
        samples=train_samples,
        moe_catalog={"Measured_910B_Step": lambda b, _s: meas_table_ms[b] * 1000.0},
        attn_catalog={"Zero": lambda _b, _s: 0.0},
        max_graphs=7,
        mandatory_buckets=[1],
    )

    # 3. LIVE ACLGraph replay of independent held-out trace (400 live NPU steps per policy!)
    trace = generate_heldout_concurrency_trace(num_steps=args.trace_steps, max_b=max_b, seed=2027)
    policies = [
        ("Fixed_Step_7Bkt", fixed_buckets),
        ("Padding_DP_7Bkt", pad_dp_buckets),
        ("MeasLat_DP_Anch", [int(b) for b in meas_dp_anchored["optimal_buckets"]]),
        ("MeasLat_DP_Free", [int(b) for b in meas_dp_free["optimal_buckets"]]),
    ]

    print("\n" + "=" * 134)
    print(f"=== [Exp B] LIVE ACLGraph Held-Out Trace Replay ({len(trace)} real NPU steps, KV S={prefix_len}, max_graphs=7) ===")
    print("=" * 134)
    print(
        f"{'Policy':<18} | {'Buckets':<26} | {'Live(s)':>7} | {'Pred(s)':>7} | {'Tok/s':>7} | {'P50(ms)':>7} | {'P99(ms)':>7} | {'LatTax%':>7} | {'Pad%':>5} | {'Ovf%'}"
    )
    print("-" * 134)

    oracle_pred_s = sum(meas_table_ms[b_real] for b_real in trace) / 1000.0
    replay_summary = []
    for pname, bkts in policies:
        plan_obj = ExecutionPlan(plan_id=f"exp_b_{pname}", source="verify_dp_heldout_910b", buckets=bkts)
        w = EnterpriseReplicaWorker(
            model=model, cfg=cfg, max_slots=max_b + 4, max_graph_batch=max_b, max_seq_len=1536,
            use_aclgraph=True, execution_plan=plan_obj,
        )
        _populate_real_kv_prefixes(w)
        if w.use_aclgraph:
            w.warmup_and_capture_all_buckets(verbose=False)
        synchronize(ctx)

        live_ms_list = []
        pred_ms_list = []
        tot_real = 0
        tot_pad = 0
        ovf = 0
        for step_idx, b_real in enumerate(trace):
            b_bkt = select_bucket(b_real, bkts)
            if b_bkt is None:
                b_run = b_real
                use_graph = False
                ovf += 1
            else:
                b_run = b_bkt
                use_graph = True
            cur_pos = prefix_len + (step_idx % 128)
            tok_list = [100 + i for i in range(b_run)]
            pos_list = [cur_pos if i < b_real else w.scratch_pos for i in range(b_run)]
            synchronize(ctx)
            t0 = time.perf_counter()
            _ = w.execute_decode_batch(b_run, use_graph, tok_list, pos_list)
            synchronize(ctx)
            live_ms_list.append((time.perf_counter() - t0) * 1000.0)
            pred_ms_list.append(meas_table_ms[b_run])
            tot_real += b_real
            tot_pad += b_run - b_real

        tot_s = sum(live_ms_list) / 1000.0
        pred_s = sum(pred_ms_list) / 1000.0
        lat_tax_pct = max(0.0, 100.0 * (pred_s - oracle_pred_s) / max(oracle_pred_s, 1e-9))
        tok_s = tot_real / max(tot_s, 1e-9)
        s_sorted = sorted(live_ms_list)
        p50 = s_sorted[int(0.50 * len(s_sorted))]
        p99 = s_sorted[int(0.99 * len(s_sorted))]
        pad_pct = 100.0 * tot_pad / max(1, tot_real + tot_pad)
        ovf_pct = 100.0 * ovf / len(trace)
        print(
            f"{pname:<18} | {str(bkts):<26} | {tot_s:7.2f} | {pred_s:7.2f} | {tok_s:7.1f} | {p50:7.2f} | {p99:7.2f} | {lat_tax_pct:6.2f}% | {pad_pct:4.1f}% | {ovf_pct:4.1f}%"
        )
        replay_summary.append(
            {
                "policy": pname,
                "buckets": bkts,
                "live_total_s": round(tot_s, 3),
                "pred_total_s": round(pred_s, 3),
                "oracle_zero_pad_pred_s": round(oracle_pred_s, 3),
                "latency_pad_tax_pct": round(lat_tax_pct, 2),
                "tok_per_sec": round(tok_s, 2),
                "p50_ms": round(p50, 3),
                "p99_ms": round(p99, 3),
                "pad_waste_pct": round(pad_pct, 2),
                "overflow_pct": round(ovf_pct, 2),
                "dispatch_audit": w.get_dispatch_audit(),
            }
        )
        # Release ACLGraphs before capturing next policy to stay strictly under Ascend 910B Stream ceiling!
        w._bucket_graphs.clear()
        del w
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()
    print("=" * 134)

    out_path = Path(args.out_dir) / "exp_b_trace_replay.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"meas_table_ms": meas_table_ms, "replay_summary": replay_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[Saved Exp B live ACLGraph results -> {out_path}]", flush=True)
    destroy_distributed()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Held-Out Shape & Trace DP Verification on Ascend 910B2C")
    p.add_argument("--model-dir", type=str, default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B")
    p.add_argument("--exp", choices=["a", "b", "both"], default="both")
    p.add_argument("--shapes", type=str, default="1x512,1x1536,2x512,3x1024,5x1024")
    p.add_argument("--gen-len", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-b", type=int, default=32)
    p.add_argument("--trace-steps", type=int, default=400, help="Live ACLGraph replay steps per policy in Exp B")
    p.add_argument("--out-dir", type=str, default="/tmp/dp_heldout_910b")
    p.add_argument("--exp-a-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--plan-file", type=str, default="", help=argparse.SUPPRESS)
    p.add_argument("--out-json", type=str, default="", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.exp_a_worker:
        return _run_exp_a_worker(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.exp in ("a", "both"):
        all_rows: List[Dict[str, Any]] = []
        audits: Dict[str, Any] = {}
        for pl in EXECUTABLE_PLANS:
            plan_obj = ExecutionPlan(
                plan_id=pl["plan_id"],
                source="verify_dp_heldout_910b",
                cross_layer_fusion=pl["cross_layer_fusion"],
                attn_quant=pl["attn_quant"],
                lm_head_quant=pl["lm_head_quant"],
                moe_layout=pl["moe_layout"],
                moe_dispatch_policy=pl["moe_dispatch_policy"],
            )
            plan_file = plan_obj.save(out_dir / f"{pl['plan_id']}.json")
            res_json = out_dir / f"{pl['plan_id']}_result.json"
            print(f"\n>>> [Exp A] Running isolated plan {pl['plan_id']} via {plan_file} ...", flush=True)
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--exp-a-worker",
                "--model-dir", args.model_dir,
                "--plan-file", str(plan_file),
                "--out-json", str(res_json),
                "--shapes", args.shapes,
                "--gen-len", str(args.gen_len),
                "--repeats", str(args.repeats),
            ]
            proc = subprocess.run(cmd, env=os.environ.copy(), text=True)
            if proc.returncode != 0:
                return proc.returncode
            blob = json.loads(res_json.read_text(encoding="utf-8"))
            all_rows.extend(blob["rows"])
            audits[pl["plan_id"]] = blob["dispatch_audit"]

        # Aggregate per held-out shape: Regret vs Oracle Best, Spearman rho, Kendall tau
        by_shape: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for r in all_rows:
            by_shape.setdefault((r["batch_size"], r["prompt_len"]), []).append(r)

        print("\n" + "=" * 116)
        print("=== [Exp A] Held-Out Shapes: DP Predicted Ranking vs Exhaustive Executable Plans on Ascend 910B2C ===")
        print("=" * 116)
        print(
            f"{'Shape':<10} | {'DP_Pick':<26} | {'Oracle_Best':<26} | {'DP_ms':>7} | {'Best_ms':>7} | {'Regret%':>7} | {'Rho':>6} | {'Tau':>6}"
        )
        print("-" * 116)
        for (bsz, pl_len), rows in sorted(by_shape.items()):
            dp_pick = min(rows, key=lambda r: r["pred_ms"])
            oracle = min(rows, key=lambda r: r["meas_mean_ms"])
            regret_pct = 100.0 * (dp_pick["meas_mean_ms"] - oracle["meas_mean_ms"]) / max(1e-9, oracle["meas_mean_ms"])
            rho = spearman_rho([r["pred_ms"] for r in rows], [r["meas_mean_ms"] for r in rows])
            tau = kendall_tau([r["pred_ms"] for r in rows], [r["meas_mean_ms"] for r in rows])
            print(
                f"B{bsz}xS{pl_len:<5} | {dp_pick['plan_id']:<26} | {oracle['plan_id']:<26} | "
                f"{dp_pick['meas_mean_ms']:7.2f} | {oracle['meas_mean_ms']:7.2f} | {regret_pct:6.2f}% | {rho:6.3f} | {tau:6.3f}"
            )
        print("=" * 116)
        (out_dir / "exp_a_summary.json").write_text(
            json.dumps({"rows": all_rows, "dispatch_audits": audits}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[Saved Exp A results -> {out_dir / 'exp_a_summary.json'}]", flush=True)

    if args.exp in ("b", "both"):
        return _run_exp_b_trace_replay(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
