#!/usr/bin/env python3
"""Measure Real Ascend 910B2C Hardware Memory Traffic (PMU) vs L0.2 Theoretical Model across R0..R5!

Runs all 5 Scenario-1 V2 evolution stages (R0, R1, R3, R4, R5) in clean isolated single-card
subprocesses on the same Ascend 910B2C NPU (100% real weights, zero HBM leak between stages):
  - R0 (V1 Baseline) : W8A8 MoE [E,K,N] + BF16 Attn + BF16 LMHead, no cross-layer #16
  - R1 (+Cross #16)  : + Cross-layer 5-in-1 #16 (Tail -> Head)
  - R3 (+Attn W8 NK) : + Pure-AIC INT8 Attn [N,K] (#17/#18/#19), MoE still [E,K,N]
  - R4 (+MoE NK)     : + Zero-stride [E,N,K] MoE (#20/#21)
  - R5 (+LMHead I8)  : + Pure-AIC INT8 LM Head (#17 tileN=1024 + #24 FusedDequantArgmax)

For each stage:
  1. Computes exact L0.2 theoretical whole-model Q_DRAM (GB/step) via hw_opt_framework.
  2. Runs Prefill (PromptL=1024) + captures exact ACLGraph (B=1, kv_window=1280).
  3. Measures clean unprofiled ACLGraph TPOT (ms) over 100 pure-Decode steps.
  4. Runs torch_npu.profiler (AiCMetrics.MemoryAccess / Memory + l2_cache=True) strictly over
     pure-Decode steps (zero weight-load / zero prefill pollution!) to measure:
       - Hardware PMU Main-Memory Read / Write / Total (GB/step)
       - Hardware PMU L2 Cache Hit Rate (%)
       - Per-kernel-family hardware memory breakdown (revealing read amplification vs BW collapse!)
  5. Prints a complete side-by-side comparison table (Theory vs Hardware Measured) and saves JSON.

Usage (single command on Ascend 910B2C):
  source /tmp/musmith_ops_build/env.sh && ASCEND_RT_VISIBLE_DEVICES=0 \
    python3 -u scripts/profile_hbm_traffic_r0_r5.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw_opt_framework.l0_modeler import TOPO_PRESET_TEXTS, load_model_spec, parse_npu_smi_topo
from hw_opt_framework.l1_l5_planner import build_precision_ring_dag_s2, plan_parallelism_s1
from hw_opt_framework.l3_fusion_search import search_periodic_ring_fusion
from hw_opt_framework.schemas import HardwareSpec, PrecisionSpec


STAGES: List[Dict[str, Any]] = [
    {
        "id": "R0",
        "label": "R0 (V1 Baseline)",
        "attn_quant": "bf16",
        "moe_layout": "kn",
        "lm_head_quant": "bf16",
        "cross_layer": False,
    },
    {
        "id": "R1",
        "label": "R1 (+Cross #16)",
        "attn_quant": "bf16",
        "moe_layout": "kn",
        "lm_head_quant": "bf16",
        "cross_layer": True,
    },
    {
        "id": "R3",
        "label": "R3 (+Attn W8 NK)",
        "attn_quant": "w8a8",
        "moe_layout": "kn",
        "lm_head_quant": "bf16",
        "cross_layer": True,
    },
    {
        "id": "R4",
        "label": "R4 (+MoE NK)",
        "attn_quant": "w8a8",
        "moe_layout": "nk",
        "lm_head_quant": "bf16",
        "cross_layer": True,
    },
    {
        "id": "R5",
        "label": "R5 (+LMHead I8)",
        "attn_quant": "w8a8",
        "moe_layout": "nk",
        "lm_head_quant": "w8a8",
        "cross_layer": True,
    },
]


def compute_l02_theory_gb(stage: Dict[str, Any], batch_size: int = 1, seq_kv: int = 1088) -> Dict[str, float]:
    """Compute exact L0.2 theoretical whole-model DRAM traffic (GB/step) for a stage."""
    hw = HardwareSpec()
    model = load_model_spec("qwen3-30b-a3b")
    topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_1card"])
    aw = 8 if stage["attn_quant"] == "w8a8" else 16
    lm = 8 if stage["lm_head_quant"] == "w8a8" else 16
    prec = PrecisionSpec(
        name=stage["id"],
        attn_weight_bits=aw,
        attn_act_bits=aw,
        moe_weight_bits=8,
        moe_act_bits=8,
        lm_head_bits=lm,
    )
    par = plan_parallelism_s1(hw=hw, topo=topo, model=model, precision=prec, force_dp=1, force_tp=1)
    nodes, _ = build_precision_ring_dag_s2(
        model, prec, par, hw, batch_local=batch_size, seq_len=seq_kv, phase="decode"
    )
    res = search_periodic_ring_fusion(
        nodes, hw, tp=1, comm_link="X", num_layers=model.num_layers, allow_cv_mix_epilogue=True
    )
    m = res["metrics"]
    num_cv_mix_selected = sum(1 for g in res["selected_fused_subgraphs"] if g["unit"] == "CV_MIX")
    layer_b = int(m["layer_dram_bytes_fused_ref"])
    if not stage["cross_layer"]:
        # R0 lacks cross-layer #16 fusion (+84 KiB/layer * B)
        layer_b += 84 * 1024 * batch_size
    q_48l_b = layer_b * model.num_layers
    lm_w = int(model.hidden_size * model.vocab_size * (lm / 8.0))
    lm_extra = batch_size * model.vocab_size * (2 * 2 if lm == 16 else 4 * 2) + (
        model.vocab_size * 4 if lm == 8 else 0
    )
    q_lm_b = lm_w + lm_extra
    q_tot_b = q_48l_b + q_lm_b + 16384 * batch_size
    return {
        "theory_48l_gb": round(q_48l_b / 1e9, 4),
        "theory_lm_gb": round(q_lm_b / 1e9, 4),
        "theory_total_gb": round(q_tot_b / 1e9, 4),
        "theory_t_mem_ms": round(q_tot_b / (hw.hbm_bw_gbs * 1e6), 3),
        "num_cv_mix_selected": num_cv_mix_selected,
    }


def _safe_float(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s.upper() in ("N/A", "NA", "NONE", "NAN", "-"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _unit_scale_bytes(col_name: str, default_scale: float) -> float:
    low = col_name.lower()
    if "(kb)" in low or "_kb" in low:
        return 1e3
    if "(kib)" in low:
        return 1024.0
    if "(mb)" in low or "_mb" in low:
        return 1e6
    if "(gb)" in low or "_gb" in low:
        return 1e9
    if "(b)" in low or "byte" in low:
        return 1.0
    return default_scale


def _bw_unit_bytes_per_us(col_name: str) -> float:
    """Convert bandwidth column unit to Bytes/us (1 GB/s == 1e3 B/us, 1 MB/s == 1 B/us)."""
    low = col_name.lower()
    if "tb/s" in low:
        return 1e6
    if "gb/s" in low:
        return 1e3
    if "mb/s" in low:
        return 1.0
    if "kb/s" in low:
        return 1e-3
    # CANN default for *_bw columns is GB/s
    return 1e3


def parse_profiler_dir(prof_dir: Path, active_steps: int) -> Dict[str, Any]:
    """Parse Ascend CANN torch_npu.profiler exported CSVs for hardware PMU memory traffic & L2 hit rate."""
    csv_files = sorted(prof_dir.rglob("*.csv"))
    summary_files = [
        p
        for p in csv_files
        if any(k in p.name.lower() for k in ("kernel_details", "op_summary"))
    ]
    l2_files = [p for p in csv_files if "l2_cache" in p.name.lower()]
    hbm_files = [p for p in csv_files if p.name.lower().startswith("hbm")]

    read_bytes_total = 0.0
    write_bytes_total = 0.0
    total_task_dur_us = 0.0
    num_tasks = 0
    parse_mode = "none"
    detected_cols: List[str] = []
    source_file = ""
    per_op_bytes: Dict[str, float] = {}

    for sf in summary_files:
        with sf.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            fields = list(reader.fieldnames)
            low_map = {c.lower().strip(): c for c in fields}

            # Identify duration columns (us): general task duration + optional AIC/AIV split durations
            dur_col = None
            for cand in ("task duration(us)", "duration(us)", "aicore_time(us)", "task_duration(us)"):
                if cand in low_map:
                    dur_col = low_map[cand]
                    break
            if dur_col is None:
                for lc, orig in low_map.items():
                    if "duration" in lc and "us" in lc:
                        dur_col = orig
                        break
            aic_dur_col = next(
                (low_map[c] for c in ("aicore_time(us)", "aic_time(us)") if c in low_map),
                None,
            )
            aiv_dur_col = next(
                (low_map[c] for c in ("aiv_time(us)", "aiv_total_time(us)") if c in low_map),
                None,
            )

            # Prefer canonical Op Type so 48 layers aggregate cleanly into per-operator-family totals
            name_col = None
            for cand in ("type", "op type", "op_type", "name", "op name"):
                if cand in low_map:
                    name_col = low_map[cand]
                    break

            # Mode 1: Direct hardware data-volume counters (AiCMetrics.MemoryAccess)
            direct_read_cols = [
                orig
                for lc, orig in low_map.items()
                if "read_main_memory_datas" in lc
                or ("main_mem_read" in lc and "bw" not in lc and "ratio" not in lc)
            ]
            direct_write_cols = [
                orig
                for lc, orig in low_map.items()
                if "write_main_memory_datas" in lc
                or ("main_mem_write" in lc and "bw" not in lc and "ratio" not in lc)
            ]

            # Mode 2: Bandwidth * Duration counters (AiCMetrics.Memory)
            bw_read_cols = [
                orig
                for lc, orig in low_map.items()
                if "main_mem_read_bw" in lc or "gm_main_read_bw" in lc
            ]
            bw_write_cols = [
                orig
                for lc, orig in low_map.items()
                if "main_mem_write_bw" in lc or "gm_main_write_bw" in lc
            ]

            # On Ascend 910B2C CANN CSVs:
            #   Case A: BOTH aic_* and aiv_* exist -> sum aic_* + aiv_* (drop plain total if duplicated).
            #   Case B: plain (AI_CORE) + aiv_* (AI_VECTOR_CORE) exist (no aic_* prefix!) -> MUST keep BOTH!
            #   Case C: only plain (or only one prefix) -> keep all.
            def _dedup_cols(cols: List[str]) -> List[str]:
                aic_c = [c for c in cols if c.lower().startswith("aic_")]
                aiv_c = [c for c in cols if c.lower().startswith("aiv_")]
                if aic_c and aiv_c:
                    return aic_c + aiv_c
                return cols

            def _col_dur_us(row: Dict[str, Any], col: str, default_dur: float) -> float:
                lc = col.lower()
                if lc.startswith("aiv_") and aiv_dur_col:
                    v = _safe_float(row.get(aiv_dur_col))
                    if v > 0.0:
                        return v
                if (lc.startswith("aic_") or not lc.startswith("aiv_")) and aic_dur_col:
                    v = _safe_float(row.get(aic_dur_col))
                    if v > 0.0:
                        return v
                return default_dur

            if direct_read_cols or direct_write_cols:
                r_cols = _dedup_cols(direct_read_cols)
                w_cols = _dedup_cols(direct_write_cols)
                r_sum = 0.0
                w_sum = 0.0
                dur_sum = 0.0
                n_rows = 0
                op_map: Dict[str, float] = {}
                for row in reader:
                    n_rows += 1
                    d_us = _safe_float(row.get(dur_col)) if dur_col else 0.0
                    dur_sum += d_us
                    rb = sum(_safe_float(row.get(c)) * _unit_scale_bytes(c, 1e3) for c in r_cols)
                    wb = sum(_safe_float(row.get(c)) * _unit_scale_bytes(c, 1e3) for c in w_cols)
                    r_sum += rb
                    w_sum += wb
                    if name_col:
                        oname = str(row.get(name_col, "unknown")).strip() or "unknown"
                        op_map[oname] = op_map.get(oname, 0.0) + (rb + wb)
                if (r_sum + w_sum) > 0.0:
                    read_bytes_total = r_sum
                    write_bytes_total = w_sum
                    total_task_dur_us = dur_sum
                    num_tasks = n_rows
                    parse_mode = "direct_datas"
                    detected_cols = r_cols + w_cols
                    source_file = sf.name
                    per_op_bytes = op_map
                    break

            if (bw_read_cols or bw_write_cols) and dur_col is not None:
                r_cols = _dedup_cols(bw_read_cols)
                w_cols = _dedup_cols(bw_write_cols)
                r_sum = 0.0
                w_sum = 0.0
                dur_sum = 0.0
                n_rows = 0
                op_map = {}
                for row in reader:
                    n_rows += 1
                    d_us = _safe_float(row.get(dur_col))
                    dur_sum += d_us
                    rb = sum(
                        _safe_float(row.get(c)) * _bw_unit_bytes_per_us(c) * _col_dur_us(row, c, d_us)
                        for c in r_cols
                    )
                    wb = sum(
                        _safe_float(row.get(c)) * _bw_unit_bytes_per_us(c) * _col_dur_us(row, c, d_us)
                        for c in w_cols
                    )
                    r_sum += rb
                    w_sum += wb
                    if name_col:
                        oname = str(row.get(name_col, "unknown")).strip() or "unknown"
                        op_map[oname] = op_map.get(oname, 0.0) + (rb + wb)
                if (r_sum + w_sum) > 0.0:
                    read_bytes_total = r_sum
                    write_bytes_total = w_sum
                    total_task_dur_us = dur_sum
                    num_tasks = n_rows
                    parse_mode = "bw_x_duration"
                    detected_cols = [dur_col] + r_cols + w_cols
                    source_file = sf.name
                    per_op_bytes = op_map
                    break

            # Save available columns for diagnostics if nothing matched
            if not detected_cols:
                detected_cols = fields
                source_file = sf.name

    # Parse L2 Cache hit rate if l2_cache*.csv was emitted (or inline in summary CSV)
    l2_hit_pct: Optional[float] = None
    for lf in l2_files + summary_files:
        with lf.open("r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            low_map = {c.lower().strip(): c for c in reader.fieldnames}
            is_l2_file = "l2_cache" in lf.name.lower()
            hit_col = next(
                (
                    orig
                    for lc, orig in low_map.items()
                    if ("hit" in lc) and ("rate" not in lc) and ("ratio" not in lc) and (is_l2_file or "l2" in lc)
                ),
                None,
            )
            miss_col = next(
                (
                    orig
                    for lc, orig in low_map.items()
                    if ("miss" in lc) and ("rate" not in lc) and ("ratio" not in lc) and (is_l2_file or "l2" in lc)
                ),
                None,
            )
            rate_col = next(
                (
                    orig
                    for lc, orig in low_map.items()
                    if ("hit" in lc) and ("rate" in lc or "ratio" in lc) and (is_l2_file or "l2" in lc)
                ),
                None,
            )
            if not (hit_col and miss_col) and not rate_col:
                continue
            tot_hit = 0.0
            tot_miss = 0.0
            rates: List[float] = []
            for row in reader:
                if hit_col and miss_col:
                    tot_hit += _safe_float(row.get(hit_col))
                    tot_miss += _safe_float(row.get(miss_col))
                elif rate_col:
                    rv = _safe_float(row.get(rate_col))
                    if rv > 0.0:
                        rates.append(rv)
            if (tot_hit + tot_miss) > 0.0:
                l2_hit_pct = round(100.0 * tot_hit / (tot_hit + tot_miss), 2)
                break
            if rates:
                mean_r = sum(rates) / len(rates)
                l2_hit_pct = round(mean_r * 100.0 if mean_r <= 1.0 else mean_r, 2)
                break

    steps = max(1, int(active_steps))
    read_gb_step = (read_bytes_total / steps) / 1e9
    write_gb_step = (write_bytes_total / steps) / 1e9
    total_gb_step = read_gb_step + write_gb_step

    # Aggregate top-8 kernel types by per-step GB
    top_ops = sorted(
        ((k, round((v / steps) / 1e9, 4)) for k, v in per_op_bytes.items()),
        key=lambda x: -x[1],
    )[:8]

    return {
        "parse_mode": parse_mode,
        "source_file": source_file,
        "detected_cols": detected_cols,
        "csv_files_found": [p.name for p in csv_files],
        "hbm_csv_found": [p.name for p in hbm_files],
        "num_tasks_total": num_tasks,
        "tasks_per_step": round(num_tasks / steps, 1),
        "task_dur_ms_per_step": round((total_task_dur_us / steps) / 1e3, 3),
        "measured_read_gb_per_step": round(read_gb_step, 4),
        "measured_write_gb_per_step": round(write_gb_step, 4),
        "measured_total_gb_per_step": round(total_gb_step, 4),
        "l2_hit_rate_pct": l2_hit_pct,
        "top_ops_gb_per_step": top_ops,
    }


def _run_stage_worker(args: argparse.Namespace) -> int:
    """Isolated single-card worker for ONE stage: Prefill -> Clean TPOT -> Pure-Decode PMU Profile."""
    import torch
    import torch_npu
    from musmith_npu.dist_utils import destroy_distributed, init_distributed, synchronize
    from musmith_npu.engine import EngineConfig, SpecializedEngine

    stage = next(s for s in STAGES if s["id"] == args.stage)
    ctx = init_distributed()
    bsz = args.batch_size
    prompt_len = args.prompt_len
    kv_window = 1280 if (prompt_len + 200) <= 1280 else 2048

    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=bsz,
        max_seq_len=max(4096, kv_window),
        dtype=torch.bfloat16,
        use_aclgraph=True,
        attn_backend="auto",
        quant="w8a8",
        attn_quant=stage["attn_quant"],
        lm_head_quant=stage["lm_head_quant"],
        moe_layout=stage["moe_layout"],
        enable_cross_layer_fusion=stage["cross_layer"],
        in_graph_step_advance=False,
    )
    engine = SpecializedEngine(eng_cfg, ctx, verbose=False)

    # Fixed deterministic synthetic prompt of length PromptL (same across all 5 stages!)
    torch.manual_seed(42 + bsz)
    prompt_ids = torch.randint(100, 10000, (bsz, prompt_len), dtype=torch.int64)
    prompt_dev = prompt_ids.to(device=ctx.device, dtype=torch.int64)

    # 1. Capture exact ACLGraph + run Prefill ONCE to populate realistic KV cache (S_kv = prompt_len)
    use_graph = engine.capture_decode_graph(bsz, kv_window, unroll=1)
    slot = engine._get_or_create_slot(bsz, kv_window, for_graph=use_graph, unroll=1)
    engine.kv_cache.reset()
    first_tok = engine.model.forward_prefill(prompt_dev, engine.kv_cache, start_pos=0)
    engine._init_kv_mask_for_prefill(slot, prompt_len)
    synchronize(ctx)

    def _run_one_decode_step(cur_pos: int, tok: torch.Tensor, force_eager: bool = False) -> torch.Tensor:
        slot.token_ids[:, 0].copy_(tok)
        slot.pos_index.fill_(cur_pos)
        slot.kv_bool_mask[:, :, :, cur_pos].fill_(False)
        if not engine._uses_fia_only:
            slot.kv_mask[:, :, :, cur_pos].zero_()
        if use_graph and not force_eager:
            slot.graph.replay()
            return slot.next_token
        return engine.model.forward_decode(
            slot.token_ids,
            engine.kv_cache,
            pos_index=slot.pos_index,
            kv_bool_mask_static=slot.kv_bool_mask,
            kv_mask_static=slot.kv_mask,
            kv_window=kv_window,
        )

    # 2. Clean unprofiled ACLGraph TPOT benchmark over `clean_steps` (default 100 steps)
    tok = first_tok
    for s in range(5):
        tok = _run_one_decode_step(prompt_len + s, tok, force_eager=False)
    synchronize(ctx)

    t0 = time.perf_counter()
    clean_steps = args.clean_steps
    for s in range(clean_steps):
        tok = _run_one_decode_step(prompt_len + 5 + s, tok, force_eager=False)
    synchronize(ctx)
    clean_tpot_ms = (time.perf_counter() - t0) * 1000.0 / clean_steps

    # 3. Hardware PMU profiling strictly over pure-Decode steps (zero weight-load / zero Prefill!)
    stage_prof_root = Path(args.out_dir) / stage["id"]
    if stage_prof_root.exists():
        shutil.rmtree(stage_prof_root)
    stage_prof_root.mkdir(parents=True, exist_ok=True)

    active_steps = args.active_steps
    wait_steps = 2
    warmup_steps = 2
    total_prof_steps = wait_steps + warmup_steps + active_steps

    def _profile_decode(metric_name: str, force_eager: bool) -> Dict[str, Any]:
        sub_dir = stage_prof_root / f"{metric_name}_{'eager' if force_eager else 'graph'}"
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        metric_enum = getattr(torch_npu.profiler.AiCMetrics, metric_name)
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            export_type=[torch_npu.profiler.ExportType.Text],
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=metric_enum,
            l2_cache=True,
        )
        cur_tok = tok
        base_pos = prompt_len + 5 + clean_steps
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            schedule=torch_npu.profiler.schedule(
                wait=wait_steps, warmup=warmup_steps, active=active_steps, repeat=1
            ),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(sub_dir)),
            experimental_config=exp_cfg,
        ) as prof:
            for i in range(total_prof_steps):
                cur_tok = _run_one_decode_step(
                    min(base_pos + i, kv_window - 1), cur_tok, force_eager=force_eager
                )
                synchronize(ctx)
                prof.step()
        parsed = parse_profiler_dir(sub_dir, active_steps=active_steps)
        parsed["metric_used"] = metric_name
        parsed["profiled_exec_mode"] = "eager" if force_eager else "aclgraph"
        return parsed

    # Try MemoryAccess (exact KB counters) -> Memory (GB/s * us), ACLGraph first -> Eager fallback if graph hides per-op PMU
    metric_candidates: List[str] = []
    if hasattr(torch_npu.profiler.AiCMetrics, "MemoryAccess"):
        metric_candidates.append("MemoryAccess")
    if hasattr(torch_npu.profiler.AiCMetrics, "Memory"):
        metric_candidates.append("Memory")

    best_pmu: Dict[str, Any] = {}
    attempts = [(m, False) for m in metric_candidates] + [(m, True) for m in metric_candidates]
    for metric_name, force_eager in attempts:
        try:
            res = _profile_decode(metric_name, force_eager=force_eager)
            best_pmu = res
            if res["measured_total_gb_per_step"] > 0.0:
                break
        except Exception as e:
            best_pmu = {"error": f"{type(e).__name__}: {e}", "metric_used": metric_name}

    # Exact effective KV length across the ACTUAL profiler `active` steps:
    # `cur_pos` is 0-indexed, so after scattering the current token there are `cur_pos + 1` valid KV entries!
    active_base = prompt_len + 5 + clean_steps + wait_steps + warmup_steps
    active_positions = [min(active_base + i, kv_window - 1) for i in range(active_steps)]
    active_eff_lens = [p + 1 for p in active_positions]
    active_mean_seq_kv = int(round(sum(active_eff_lens) / len(active_eff_lens)))
    theory = compute_l02_theory_gb(stage, batch_size=bsz, seq_kv=active_mean_seq_kv)
    theory_window = compute_l02_theory_gb(stage, batch_size=bsz, seq_kv=kv_window)

    meas_tot = float(best_pmu.get("measured_total_gb_per_step", 0.0))
    ratio = round(meas_tot / theory["theory_total_gb"], 3) if theory["theory_total_gb"] > 0 and meas_tot > 0 else 0.0
    eff_bw_theory = round(theory["theory_total_gb"] / (clean_tpot_ms / 1e3), 1)
    eff_bw_meas = round(meas_tot / (clean_tpot_ms / 1e3), 1) if meas_tot > 0 else 0.0

    record = {
        "schema_v": 2,
        "stage_id": stage["id"],
        "label": stage["label"],
        "batch_size": bsz,
        "prompt_len": prompt_len,
        "kv_window": kv_window,
        "active_positions": active_positions,
        "active_mean_seq_kv": active_mean_seq_kv,
        "theory_at_kv_window_gb": theory_window["theory_total_gb"],
        "resolved_moe_layout": engine.model.moe_layout,
        "clean_aclgraph_tpot_ms": round(clean_tpot_ms, 2),
        **theory,
        "measured_read_gb_per_step": best_pmu.get("measured_read_gb_per_step", 0.0),
        "measured_write_gb_per_step": best_pmu.get("measured_write_gb_per_step", 0.0),
        "measured_total_gb_per_step": meas_tot,
        "measured_vs_theory_ratio": ratio,
        "l2_hit_rate_pct": best_pmu.get("l2_hit_rate_pct"),
        "eff_bw_theory_gbs": eff_bw_theory,
        "eff_bw_measured_gbs": eff_bw_meas,
        "pmu_parse_mode": best_pmu.get("parse_mode", "failed"),
        "pmu_metric_used": best_pmu.get("metric_used", "none"),
        "pmu_exec_mode": best_pmu.get("profiled_exec_mode", "unknown"),
        "tasks_per_step": best_pmu.get("tasks_per_step", 0),
        "detected_cols": best_pmu.get("detected_cols", []),
        "top_ops_gb_per_step": best_pmu.get("top_ops_gb_per_step", []),
        "error": best_pmu.get("error", ""),
    }

    out_json = stage_prof_root / "stage_result.json"
    out_json.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{stage['id']}] layout={record['resolved_moe_layout']} CleanTPOT={record['clean_aclgraph_tpot_ms']:.2f}ms | "
        f"Theory={record['theory_total_gb']:.3f}GB | "
        f"PMU_Read={record['measured_read_gb_per_step']:.3f}GB + "
        f"PMU_Write={record['measured_write_gb_per_step']:.3f}GB = "
        f"PMU_Tot={record['measured_total_gb_per_step']:.3f}GB "
        f"({record['measured_vs_theory_ratio']:.2f}x) | "
        f"L2Hit={record['l2_hit_rate_pct']}% | mode={record['pmu_metric_used']}/{record['pmu_exec_mode']}/{record['pmu_parse_mode']} | cols={record['detected_cols']}",
        flush=True,
    )
    destroy_distributed()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Profile Real Hardware HBM Traffic vs L0.2 Theory across R0..R5")
    p.add_argument(
        "--model-dir",
        type=str,
        default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B",
    )
    p.add_argument("--stages", type=str, default="R0,R1,R3,R4,R5", help="Comma-separated stages to profile")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--clean-steps", type=int, default=100, help="Unprofiled ACLGraph decode steps for exact TPOT")
    p.add_argument("--active-steps", type=int, default=5, help="Active pure-Decode steps inside PMU profiler")
    p.add_argument("--out-dir", type=str, default="/tmp/hbm_traffic_r0_r5")
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run all stages even if a valid stage_result.json already exists in --out-dir",
    )
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--stage", type=str, default="", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        return _run_stage_worker(args)

    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for st_id in wanted:
        existing_json = out_dir / st_id / "stage_result.json"
        if (not args.no_resume) and existing_json.is_file():
            try:
                cached = json.loads(existing_json.read_text(encoding="utf-8"))
                if (
                    cached.get("schema_v") == 2
                    and cached.get("batch_size") == args.batch_size
                    and cached.get("prompt_len") == args.prompt_len
                    and float(cached.get("measured_total_gb_per_step", 0.0)) > 0.0
                ):
                    print(
                        f"\n>>> Reusing completed stage {st_id} from {existing_json} "
                        f"(TPOT={cached['clean_aclgraph_tpot_ms']:.2f}ms, "
                        f"PMU={cached['measured_total_gb_per_step']:.3f}GB; pass --no-resume to force rerun)",
                        flush=True,
                    )
                    results.append(cached)
                    continue
            except Exception:
                pass
        print(f"\n>>> Running isolated single-card PMU stage: {st_id} ...", flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "--stage",
            st_id,
            "--model-dir",
            args.model_dir,
            "--batch-size",
            str(args.batch_size),
            "--prompt-len",
            str(args.prompt_len),
            "--clean-steps",
            str(args.clean_steps),
            "--active-steps",
            str(args.active_steps),
            "--out-dir",
            str(out_dir),
        ]
        proc = subprocess.run(cmd, env=os.environ.copy(), text=True)
        if proc.returncode != 0:
            print(f"[ERROR] Stage {st_id} failed with exit code {proc.returncode}", flush=True)
            return proc.returncode
        rec = json.loads((out_dir / st_id / "stage_result.json").read_text(encoding="utf-8"))
        results.append(rec)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 124)
    print(f"=== Ascend 910B2C Hardware PMU Memory Traffic vs L0.2 Theory (Qwen3-30B-A3B, 1-Card W8A8, B={args.batch_size}, PromptL={args.prompt_len}) ===")
    print("=" * 124)
    print(
        f"{'Stage':<18} | {'Theory(GB)':>10} | {'PMU_Rd(GB)':>10} | {'PMU_Wr(GB)':>10} | "
        f"{'PMU_Tot(GB)':>11} | {'Meas/Thry':>9} | {'L2_Hit%':>7} | {'TPOT(ms)':>8} | {'BW_Meas':>9} | {'PMU_Mode'}"
    )
    print("-" * 124)
    for r in results:
        l2_s = f"{r['l2_hit_rate_pct']:6.1f}%" if r["l2_hit_rate_pct"] is not None else "    N/A"
        print(
            f"{r['label']:<18} | {r['theory_total_gb']:10.3f} | {r['measured_read_gb_per_step']:10.3f} | "
            f"{r['measured_write_gb_per_step']:10.3f} | {r['measured_total_gb_per_step']:11.3f} | "
            f"{r['measured_vs_theory_ratio']:8.2f}x | {l2_s} | {r['clean_aclgraph_tpot_ms']:8.2f} | "
            f"{r['eff_bw_measured_gbs']:7.1f}G | {r['pmu_metric_used']}/{r['pmu_exec_mode']}"
        )
    print("=" * 124)

    print("\n--- Top Memory-Traffic Operators per Stage (Hardware PMU, GB/step) ---")
    for r in results:
        tops = ", ".join(f"{k}={v:.3f}GB" for k, v in r.get("top_ops_gb_per_step", [])[:5])
        print(f"  {r['stage_id']}: {tops or '(none parsed; cols=' + str(r.get('detected_cols', [])[:10]) + ')'}")
    print(f"\n[Saved full JSON summary to {summary_path}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
