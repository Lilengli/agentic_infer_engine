"""Unified CLI for the L0-L5 Hardware Inference Optimization Framework."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hw_opt_framework.gate_validator import diagnose_bottleneck, validate_gate
from hw_opt_framework.kv_cache_planner import KVCacheWorkloadConfig
from hw_opt_framework.l0_modeler import MODEL_PRESETS, TOPO_PRESET_TEXTS, run_l0_probe
from hw_opt_framework.l1_l5_planner import PRECISION_PRESETS, run_s1_s2_planning
from hw_opt_framework.l3_fusion_search import run_l3_search
from hw_opt_framework.l4_bucketing import SCENARIO_PLAYBOOKS, run_l4_planning
from hw_opt_framework.schemas import (
    GateResult,
    HardwareSpec,
    ModelSpec,
    ParallelPlan,
    PrecisionSpec,
    load_json,
)
from hw_opt_framework.spec_decode import DRAFT_SOURCES, SpecDecodeConfig, evaluate_speculative_decoding
from hw_opt_framework.technique_registry import run_technique_matrix_planning


def _print_gate(res: GateResult) -> None:
    status = "PASS" if res.passed else "FAIL"
    print(f"=== Hard Gate {res.gate_id}: [{status}] ===")
    for c in res.checks:
        mark = "OK  " if c.passed else "FAIL"
        line = f"  [{mark}] {c.name:<34} observed={c.observed}  (req: {c.threshold})"
        if c.detail:
            line += f" | {c.detail}"
        print(line)
    if not res.passed:
        print(f"  --> Rollback Target : {res.rollback_target}")
        for rem in res.remediation:
            print(f"  --> Remediation     : {rem}")


def _cmd_probe_l0(args: argparse.Namespace) -> int:
    prof = run_l0_probe(
        out_dir=args.out_dir,
        model_preset=args.model_preset,
        topo_preset=args.topo_preset,
        topo_file=args.topo_file,
        live_npu=args.live_npu,
        target_max_seq_len=args.max_seq_len,
    )
    hw = prof["hardware"]
    topo = prof["topology"]
    print(f"[S0/L0] Saved {Path(args.out_dir) / '00_hw_profile.json'}")
    print(
        f"  HW: {hw['name']} | AIC={hw['num_aic']} AIV={hw['num_aiv']} | "
        f"HBM={hw['hbm_capacity_gb']}GB @ {hw['hbm_bw_measured_gbs'] or hw['hbm_bw_gbs']} GB/s | "
        f"UB={hw['ub_bytes']//1024}KB L1={hw['l1_bytes']//1024}KB | G_max={hw['max_static_graphs']}"
    )
    print(
        f"  Topo ({topo['source']}): islands={topo['hccs_islands']} | asymmetric={topo['is_asymmetric']}"
    )
    for k, cap in prof["capacity_baselines"].items():
        print(
            f"  Cap[{k}]: weights={cap['weights_gb_per_rank']}GB, "
            f"kv_avail={cap['kv_avail_gb_per_rank']}GB, max_B@{cap['target_max_seq_len']}={cap['max_batch_at_target_seq']}"
        )
    return 0


def _cmd_plan_s1_s2(args: argparse.Namespace) -> int:
    prec_raw = getattr(args, "precision", None)
    precision_explicit = prec_raw is not None
    precision_name = prec_raw if precision_explicit else "w8a8"
    p1, p2 = run_s1_s2_planning(
        run_dir=args.run_dir,
        precision_name=precision_name,
        batch_local=args.batch_local,
        seq_len=args.seq_len,
        max_seq_len=args.max_seq_len,
        phase=args.phase,
        force_tp=args.force_tp,
        force_dp=args.force_dp,
        force_pp=args.force_pp,
        force_ep=args.force_ep,
        use_real_weights=not args.dummy_weights,
        lossless_only=bool(getattr(args, "lossless_only", False)),
        precision_explicit=precision_explicit,
    )
    pp = p1["parallel_plan"]
    ds = p2["dag_summary"]
    print(f"[S1/L5.1] DP={pp['dp']} x TP={pp['tp']} x PP={pp['pp']} x EP={pp['ep']} | groups={pp['replica_device_groups']}")
    print(
        f"  WorstLink={pp['intra_group_worst_link']} | CrossSlow={pp['crosses_slow_link']} | "
        f"Weights={pp['weights_gb_per_rank']}GB | KV_Avail={pp['kv_avail_gb_per_rank']}GB | "
        f"HCCL_Ports={pp['hccl_base_ports']}"
    )
    for w in pp["warnings"]:
        print(f"  [WARN] {w}")
    print(
        f"[S2/L1->L0] Precision={p2['precision']['name']} | Ops/Layer={ds['num_ops_per_layer']} | "
        f"PeriodicWrap=({ds['periodic_wrap_edge']})"
    )
    print(
        f"  Unfused 48L DRAM={ds['full_model_dram_gb_unfused']:.4f} GB | "
        f"T_SOL_serial={ds['full_model_t_sol_serial_ms']:.2f} ms | "
        f"T_SOL_pipe={ds['full_model_t_sol_pipe_ms']:.2f} ms | Comm/Layer={ds['layer_t_comm_us']:.1f} us"
    )
    return 0


def _cmd_search_l3(args: argparse.Namespace) -> int:
    res = run_l3_search(
        run_dir=args.run_dir,
        max_group_len=args.max_group_len,
        allow_cv_mix_epilogue=not args.no_cv_mix,
    )
    st = res["search_stats"]
    m = res["metrics"]
    print(
        f"[S3/L3] Periodic Ring Search: {st['num_segments']} segments | "
        f"raw={st['raw_candidate_subgraphs']} -> legal_pruned={st['legal_pruned_subgraphs']} candidate subgraphs"
    )
    print(
        f"  Launches/Layer : {st['unfused_kernel_launches_per_layer']} -> "
        f"{st['fused_kernel_launches_per_layer']} ({st['launch_reduction_ratio']}x fewer)"
    )
    print(
        f"  Full-Model DRAM: {m['full_model_dram_gb_unfused']:.4f} GB -> "
        f"{m['full_model_dram_gb_fused_ref']:.4f} GB (total saved {m['dram_reduction_pct']:.2f}%, "
        f"activation DRAM saved {m['activation_dram_reduction_pct']:.2f}%)"
    )
    print(
        f"  Peak Activation: {m['peak_act_bytes_unfused']/1e6:.2f} MB -> "
        f"{m['peak_act_bytes_fused']/1e6:.2f} MB (saved {m['peak_act_reduction_pct']:.2f}%)"
    )
    print(
        f"  Full-Model SOL : Unfused={m['full_model_t_unfused_ms']:.2f}ms -> "
        f"FusedSerial={m['full_model_t_fused_serial_ms']:.2f}ms | IdealPipe={m['full_model_t_fused_pipe_ms']:.2f}ms"
    )
    print(f"  Cross-Layer Fusions : {st['cross_layer_boundary_fusions']}")
    print("  Selected Multi-Op Fused Subgraphs:")
    for grp in res["selected_fused_subgraphs"]:
        if len(grp["op_ids"]) > 1:
            tag = " [CROSS-LAYER]" if grp["crosses_layer_boundary"] else ""
            print(
                f"    - ({grp['unit']}, {grp['sram_kind']}) {' + '.join(grp['op_names'])}{tag} "
                f"| saved {grp['dram_saved_bytes']/1e3:.1f} KB/layer"
            )
    return 0


def _print_spec_decode(sd: dict) -> None:
    state = "ON" if sd["active"] else "OFF"
    print(
        f"[SpecDecode Switch] mode={sd['mode']} | draft={sd['draft_source']} | active={state} | "
        f"K*={sd['optimal_k']} (verify_len={sd['verify_len']}) | tau={sd['mean_accepted_tokens']} | "
        f"speedup={sd['predicted_speedup']:.2f}x | B_sd_max={sd['max_beneficial_batch']} | "
        f"extra_HBM={sd['extra_hbm_gb']}GB"
    )
    print(f"  Verdict: {sd['decision_reason']}")
    reopt = sd.get("deployment_reoptimization_plan") or {}
    if reopt:
        print(f"  Cascade Deployment Re-Optimization (T_eff={reopt['effective_tokens_per_verify_step']}):")
        print(f"    - L0/L1 : {reopt['L0_L1_memory_and_precision']['action']}")
        print(f"    - L2    : {reopt['L2_kernel_microarch']['attention_kernel_upgrade']}")
        print(f"              {reopt['L2_kernel_microarch']['moe_regime_shift']}")
        print(f"    - L3    : {reopt['L3_fusion_research']['action']}")
        print(f"    - L4    : {reopt['L4_runtime_and_bucketing']['bucket_routing_policy']}")
        print(f"              {reopt['L4_runtime_and_bucketing']['kv_cache_rollback']}")
        print(
            f"    - L5    : draft_placement={reopt['L5_multi_card_deployment']['draft_placement'].get('placement')} | "
            f"{reopt['L5_multi_card_deployment']['comm_effect']}"
        )


def _cmd_eval_spec_decode(args: argparse.Namespace) -> int:
    rdir = Path(args.run_dir)
    prof = load_json(rdir / "00_hw_profile.json")
    p1 = load_json(rdir / "01_parallel_plan.json")
    p2 = load_json(rdir / "02_precision_dag.json")
    ds = p2.get("dag_summary", {})
    cfg = SpecDecodeConfig(
        mode=args.spec_decode,
        draft_source=args.draft_source,
        accept_rate=args.accept_rate,
        draft_params_b=args.draft_params_b,
    )
    sd = evaluate_speculative_decoding(
        hw=HardwareSpec(**prof["hardware"]),
        model=ModelSpec(**prof["model"]),
        precision=PrecisionSpec(**p2["precision"]),
        parallel=ParallelPlan(**p1["parallel_plan"]),
        batch_local=args.batch_local or int(ds.get("batch_local", 16)),
        seq_len=args.seq_len or int(ds.get("seq_len", 1024)),
        cfg=cfg,
    )
    _print_spec_decode(sd)
    return 0


def _cmd_plan_l4(args: argparse.Namespace) -> int:
    spec_cfg = SpecDecodeConfig(
        mode=getattr(args, "spec_decode", "off"),
        draft_source=getattr(args, "draft_source", "none"),
        accept_rate=getattr(args, "accept_rate", 0.75),
        draft_params_b=getattr(args, "draft_params_b", 0.6),
    )
    cfg = run_l4_planning(
        run_dir=args.run_dir,
        scenario=args.scenario,
        max_batch=args.max_batch,
        max_variants=args.max_variants,
        spec_cfg=spec_cfg,
    )
    bp = cfg["bucketing_plan"]
    msel = cfg["varlen_variant_selection"]["moe"]
    asel = cfg["varlen_variant_selection"]["decode_attention"]
    print(f"[S4/S6 L4.2] Scenario={cfg['scenario']} ({cfg['playbook']['name']})")
    _print_spec_decode(cfg["speculative_decoding"])
    print(
        f"  MoE Selected Variants  : {msel['selected_variants']} (regret={msel['regret_pct']}%)"
    )
    print(
        f"  Attn Selected Variants : {asel['selected_variants']} (regret={asel['regret_pct']}%)"
    )
    print(
        f"  DP-Optimal Buckets (<={bp['max_graphs']}): {bp['optimal_buckets']} | "
        f"Crossover={bp['detected_moe_crossover_points']} | PadWaste={bp['expected_pad_waste_pct']}%"
    )
    for b in bp["bucket_bindings"]:
        sd_tag = f" [SD q={b['verify_tokens_per_step']}, T_eff={b['effective_tokens_per_step']}]" if b.get("spec_decode_active") else ""
        print(
            f"    B={b['bucket_batch']:>2} covers {b['covered_range']:<8} (p={b['prob_mass']:.3f}) -> "
            f"MoE={b['bound_moe_variant']} | Attn={b['bound_attn_variant']}{sd_tag}"
        )
    return 0


def _cmd_validate_gate(args: argparse.Namespace) -> int:
    res = validate_gate(args.run_dir, args.gate, strict_live=bool(getattr(args, "strict_live", False)))
    _print_gate(res)
    return 0 if res.passed else 1


def _cmd_diagnose(args: argparse.Namespace) -> int:
    diag = diagnose_bottleneck(args.run_dir)
    tag = "CONVERGED" if diag.converged else f"ROLLBACK -> {diag.rollback_node} ({diag.layer_tag})"
    print(f"=== G6 Closed-Loop Bottleneck Diagnosis: [{tag}] ===")
    print(f"  Primary Bottleneck : {diag.primary_bottleneck}")
    print(f"  Telemetry Evidence : {diag.evidence}")
    for act in diag.recommended_actions:
        print(f"  Action             : {act}")
    return 0 if diag.converged else 1


def _cmd_plan_techniques(args: argparse.Namespace) -> int:
    rdir = Path(args.run_dir)
    p2 = load_json(rdir / "02_precision_dag.json")
    ds = p2.get("dag_summary", {})
    mean_s = int(getattr(args, "seq_len", None) or ds.get("seq_len", 1024))
    max_s = int(getattr(args, "max_seq_len", None) or max(mean_s, 4096))
    shared_g = int(getattr(args, "shared_group_size", 0) or (8 if args.scenario == "rl_rollout" else 1))

    kv_cfg = KVCacheWorkloadConfig(
        paged_mode=getattr(args, "paged_mode", "auto"),
        prefix_mode=getattr(args, "prefix_mode", "auto"),
        mean_seq_len=mean_s,
        max_seq_len=max_s,
        prefix_hit_ratio=float(getattr(args, "prefix_hit_ratio", 0.0)),
        batch_shared_group_size=shared_g,
    )
    spec_cfg = SpecDecodeConfig(
        mode=getattr(args, "spec_decode", "off"),
        draft_source=getattr(args, "draft_source", "none"),
        accept_rate=float(getattr(args, "accept_rate", 0.75)),
        draft_params_b=float(getattr(args, "draft_params_b", 0.6)),
    )
    tm = run_technique_matrix_planning(
        run_dir=rdir,
        scenario=args.scenario,
        kv_cfg=kv_cfg,
        spec_cfg=spec_cfg,
        lossless_only=bool(getattr(args, "lossless_only", False)),
        is_mla_native=bool(getattr(args, "mla_native", False)),
    )
    sc = tm["summary_counts"]
    kv = tm["kv_cache_and_radix_analysis"]
    print(
        f"[S1b Technique Matrix] Exact-Arch Invariant=True | Total={tm['total_registered_techniques']} "
        f"(ADOPTED={sc['ADOPTED']}, REJECTED={sc['REJECTED']}, BLOCKED={sc['BLOCKED']})"
    )
    print(
        f"  KV & Prefix: Paged={kv['use_paged_attention']} (block_size={kv['optimal_block_size']}) | "
        f"PrefixMode={kv['prefix_reuse_mode']} (TTFT speedup={kv['predicted_prefill_ttft_speedup']}x)"
    )
    if tm["dependency_resolutions"]:
        print("  Graph Resolutions:")
        for r in tm["dependency_resolutions"]:
            print(f"    * {r}")
    print("  Full 6-Axis Decision Matrix:")
    for row in tm["decision_matrix"]:
        print(
            f"    [{row['status']:<8}] {row['axis']:<16} | {row['tech_id']:<35} | {row['reason'][:85]}"
        )
    return 0


def _cmd_run_demo(args: argparse.Namespace) -> int:
    """Run full S0 -> S1/S2 -> S1b Technique Matrix -> S3 -> S4/S6 pipeline + Gate verification."""
    out_dir = Path(args.out_dir)
    _cmd_probe_l0(args)
    print()
    g0 = validate_gate(out_dir, "G0")
    _print_gate(g0)
    print()

    args.run_dir = str(out_dir)
    _cmd_plan_s1_s2(args)
    print()
    _cmd_plan_techniques(args)
    print()
    g1 = validate_gate(out_dir, "G1")
    _print_gate(g1)
    print()

    _cmd_search_l3(args)
    print()
    g2 = validate_gate(out_dir, "G2")
    _print_gate(g2)
    print()

    _cmd_plan_l4(args)
    print()
    g4 = validate_gate(out_dir, "G4")
    _print_gate(g4)
    return 0 if (g0.passed and g1.passed and g2.passed and g4.passed) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m hw_opt_framework",
        description="L0-L5 Bottom-Up Hardware Inference Optimization Framework CLI",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # probe-l0
    p0 = sub.add_parser("probe-l0", help="S0 (L0): Probe hardware, topo islands & capacity bounds")
    p0.add_argument("--out-dir", required=True)
    p0.add_argument("--model-preset", default="qwen3-30b-a3b", help=f"Preset ({sorted(MODEL_PRESETS)}) or config.json")
    p0.add_argument("--topo-preset", default="910b2c_4card_2x2", choices=sorted(TOPO_PRESET_TEXTS))
    p0.add_argument("--topo-file", default=None)
    p0.add_argument("--live-npu", action="store_true")
    p0.add_argument("--max-seq-len", type=int, default=4096)
    p0.set_defaults(func=_cmd_probe_l0)

    # plan-s1-s2
    p1 = sub.add_parser("plan-s1-s2", help="S1 (L5.1) + S2 (L1<->L0): Parallelism & Ring DAG injection")
    p1.add_argument("--run-dir", required=True)
    p1.add_argument("--precision", default="w8a8", choices=sorted(PRECISION_PRESETS))
    p1.add_argument("--batch-local", type=int, default=16)
    p1.add_argument("--seq-len", type=int, default=1280)
    p1.add_argument("--max-seq-len", type=int, default=4096)
    p1.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    p1.add_argument("--force-tp", type=int, default=None)
    p1.add_argument("--force-dp", type=int, default=None)
    p1.add_argument("--force-pp", type=int, default=None)
    p1.add_argument("--force-ep", type=int, default=None)
    p1.add_argument("--dummy-weights", action="store_true")
    p1.set_defaults(func=_cmd_plan_s1_s2)

    # plan-techniques
    pt = sub.add_parser(
        "plan-techniques",
        help="S1b: Full 6-axis exact-architecture technique matrix (PagedAttn, RadixTree, SpecDecode, CP, PD, etc.)",
    )
    pt.add_argument("--run-dir", required=True)
    pt.add_argument("--scenario", default="enterprise", choices=sorted(SCENARIO_PLAYBOOKS))
    pt.add_argument("--seq-len", type=int, default=None)
    pt.add_argument("--max-seq-len", type=int, default=None)
    pt.add_argument("--paged-mode", default="auto", choices=["off", "auto", "on"])
    pt.add_argument("--prefix-mode", default="auto", choices=["off", "auto", "static_clone", "radix_tree"])
    pt.add_argument("--prefix-hit-ratio", type=float, default=0.0)
    pt.add_argument("--shared-group-size", type=int, default=0)
    pt.add_argument("--spec-decode", default="off", choices=["off", "auto", "on"])
    pt.add_argument("--draft-source", default="none", choices=list(DRAFT_SOURCES))
    pt.add_argument("--accept-rate", type=float, default=0.75)
    pt.add_argument("--draft-params-b", type=float, default=0.6)
    pt.add_argument("--lossless-only", action="store_true")
    pt.add_argument("--mla-native", action="store_true")
    pt.set_defaults(func=_cmd_plan_techniques)

    # search-l3
    p3 = sub.add_parser("search-l3", help="S3 (L3): Periodic Ring DAG exhaustive fusion search")
    p3.add_argument("--run-dir", required=True)
    p3.add_argument("--max-group-len", type=int, default=6)
    p3.add_argument("--no-cv-mix", action="store_true")
    p3.set_defaults(func=_cmd_search_l3)

    # plan-l4
    p4 = sub.add_parser("plan-l4", help="S4/S6 (L4.2): Variable-length variant selection, DP bucketing & SpecDecode")
    p4.add_argument("--run-dir", required=True)
    p4.add_argument("--scenario", default="enterprise", choices=sorted(SCENARIO_PLAYBOOKS))
    p4.add_argument("--max-batch", type=int, default=32)
    p4.add_argument("--max-variants", type=int, default=2)
    p4.add_argument("--spec-decode", default="off", choices=["off", "auto", "on"])
    p4.add_argument("--draft-source", default="none", choices=list(DRAFT_SOURCES))
    p4.add_argument("--accept-rate", type=float, default=0.75)
    p4.add_argument("--draft-params-b", type=float, default=0.6)
    p4.set_defaults(func=_cmd_plan_l4)

    # eval-spec-decode
    psd = sub.add_parser("eval-spec-decode", help="Evaluate Speculative Decoding suitability & L0-L5 cascade plan")
    psd.add_argument("--run-dir", required=True)
    psd.add_argument("--spec-decode", default="auto", choices=["off", "auto", "on"])
    psd.add_argument("--draft-source", default="mtp_native", choices=list(DRAFT_SOURCES))
    psd.add_argument("--accept-rate", type=float, default=0.75)
    psd.add_argument("--draft-params-b", type=float, default=0.6)
    psd.add_argument("--batch-local", type=int, default=None)
    psd.add_argument("--seq-len", type=int, default=None)
    psd.set_defaults(func=_cmd_eval_spec_decode)

    # validate-gate
    pg = sub.add_parser("validate-gate", help="Validate Hard Gate G0..G6")
    pg.add_argument("--run-dir", required=True)
    pg.add_argument("--gate", required=True, choices=["G0", "G1", "G2", "G3", "G4", "G5", "G6"])
    pg.add_argument("--strict-live", action="store_true", help="Require live NPU hardware measurements (release mode)")
    pg.set_defaults(func=_cmd_validate_gate)

    # diagnose
    pd = sub.add_parser("diagnose", help="G6 Closed-Loop Bottleneck Diagnosis Router")
    pd.add_argument("--run-dir", required=True)
    pd.set_defaults(func=_cmd_diagnose)

    # run-demo
    pr = sub.add_parser("run-demo", help="Run full offline S0->S4/S6 planning + Gate verification")
    pr.add_argument("--out-dir", required=True)
    pr.add_argument("--model-preset", default="qwen3-30b-a3b")
    pr.add_argument("--topo-preset", default="910b2c_4card_2x2", choices=sorted(TOPO_PRESET_TEXTS))
    pr.add_argument("--topo-file", default=None)
    pr.add_argument("--live-npu", action="store_true")
    pr.add_argument("--precision", default=None, choices=sorted(PRECISION_PRESETS))
    pr.add_argument("--batch-local", type=int, default=16)
    pr.add_argument("--seq-len", type=int, default=1280)
    pr.add_argument("--max-seq-len", type=int, default=4096)
    pr.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    pr.add_argument("--force-tp", type=int, default=None)
    pr.add_argument("--force-dp", type=int, default=None)
    pr.add_argument("--force-pp", type=int, default=None)
    pr.add_argument("--force-ep", type=int, default=None)
    pr.add_argument("--dummy-weights", action="store_true")
    pr.add_argument("--max-group-len", type=int, default=6)
    pr.add_argument("--no-cv-mix", action="store_true")
    pr.add_argument("--scenario", default="enterprise", choices=sorted(SCENARIO_PLAYBOOKS))
    pr.add_argument("--max-batch", type=int, default=32)
    pr.add_argument("--max-variants", type=int, default=2)
    pr.add_argument("--spec-decode", default="off", choices=["off", "auto", "on"])
    pr.add_argument("--draft-source", default="none", choices=list(DRAFT_SOURCES))
    pr.add_argument("--accept-rate", type=float, default=0.75)
    pr.add_argument("--draft-params-b", type=float, default=0.6)
    pr.add_argument("--paged-mode", default="auto", choices=["off", "auto", "on"])
    pr.add_argument("--prefix-mode", default="auto", choices=["off", "auto", "static_clone", "radix_tree"])
    pr.add_argument("--prefix-hit-ratio", type=float, default=0.0)
    pr.add_argument("--shared-group-size", type=int, default=0)
    pr.add_argument("--lossless-only", action="store_true")
    pr.add_argument("--mla-native", action="store_true")
    pr.set_defaults(func=_cmd_run_demo)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
