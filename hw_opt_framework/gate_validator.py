"""Hard Gate Validator (G0-G6) & Closed-Loop Bottleneck Diagnosis Router."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from hw_opt_framework.schemas import (
    DiagnosisResult,
    GateCheckItem,
    GateResult,
    load_json,
)


def validate_g0(run_dir: str | Path) -> GateResult:
    """G0: Verify S0 (L0 hardware profile, HCCS islands, and capacity bounds)."""
    p = Path(run_dir) / "00_hw_profile.json"
    if not p.exists():
        return GateResult(
            gate_id="G0",
            passed=False,
            checks=[GateCheckItem("artifact_exists", False, "missing", "00_hw_profile.json")],
            rollback_target="S0",
            remediation=["Run `python -m hw_opt_framework probe-l0` first."],
        )
    d = load_json(p)
    hw = d["hardware"]
    topo = d["topology"]
    checks = [
        GateCheckItem(
            "hbm_bandwidth_positive",
            hw["hbm_bw_gbs"] > 0 and hw["hbm_capacity_gb"] > 0,
            f"BW={hw['hbm_bw_gbs']}GB/s, Cap={hw['hbm_capacity_gb']}GB",
            "> 0",
        ),
        GateCheckItem(
            "two_level_sram_defined",
            hw["ub_bytes"] > 0 and hw["l1_bytes"] > 0,
            f"UB={hw['ub_bytes']//1024}KB, L1={hw['l1_bytes']//1024}KB",
            "UB>0 & L1>0",
        ),
        GateCheckItem(
            "topology_islands_parsed",
            len(topo.get("devices", [])) >= 1 and len(topo.get("hccs_islands", [])) >= 1,
            f"devices={len(topo.get('devices', []))}, islands={topo.get('hccs_islands', [])}",
            ">=1 device & >=1 island",
        ),
        GateCheckItem(
            "runtime_graph_ceiling_set",
            hw.get("max_static_graphs", 0) >= 1,
            str(hw.get("max_static_graphs")),
            ">= 1",
        ),
    ]
    passed = all(c.passed for c in checks)
    return GateResult(
        gate_id="G0",
        passed=passed,
        checks=checks,
        rollback_target=None if passed else "S0",
        remediation=[] if passed else ["Re-run L0 probe with valid npu-smi topo & hardware specs."],
    )


def validate_g1(run_dir: str | Path) -> GateResult:
    """G1: Verify S1 (L5.1 parallelism & slow-link check) + S2 (L1 precision/cliffs/real-weights)."""
    rdir = Path(run_dir)
    p1_path = rdir / "01_parallel_plan.json"
    p2_path = rdir / "02_precision_dag.json"
    if not p1_path.exists() or not p2_path.exists():
        return GateResult(
            gate_id="G1",
            passed=False,
            checks=[
                GateCheckItem(
                    "artifacts_exist",
                    False,
                    f"p1={p1_path.exists()}, p2={p2_path.exists()}",
                    "both True",
                )
            ],
            rollback_target="S1",
            remediation=["Run `python -m hw_opt_framework plan-s1-s2` first."],
        )
    p1 = load_json(p1_path)["parallel_plan"]
    p2 = load_json(p2_path)
    cliffs = p2.get("vendor_shape_cliffs", [])
    qcheck = p2.get("quant_precheck", {})

    mem_ok = p1["peak_mem_fraction"] <= 0.92 and p1["kv_avail_gb_per_rank"] > 1.0
    topo_ok = not p1["crosses_slow_link"]
    cliff_ok = len(cliffs) == 0
    real_w_ok = bool(qcheck.get("use_real_weights", False))
    cossim_ok = float(qcheck.get("cossim", 0.0)) >= 0.99

    checks = [
        GateCheckItem(
            "hbm_capacity_within_safety",
            mem_ok,
            f"frac={p1['peak_mem_fraction']:.3f}, kv_avail={p1['kv_avail_gb_per_rank']}GB",
            "frac<=0.92 & kv_avail>1.0GB",
        ),
        GateCheckItem(
            "no_cross_slow_link_tp_ep",
            topo_ok,
            f"crosses_slow={p1['crosses_slow_link']}, worst_link={p1['intra_group_worst_link']}",
            "crosses_slow == False",
        ),
        GateCheckItem(
            "no_vendor_quant_shape_cliffs",
            cliff_ok,
            f"cliffs={len(cliffs)}",
            "0 cliffs",
            detail="; ".join(cliffs),
        ),
        GateCheckItem(
            "real_weights_enforced",
            real_w_ok,
            str(real_w_ok),
            "True (no dummy-weight routing bias)",
        ),
        GateCheckItem(
            "quant_precheck_cossim",
            cossim_ok,
            f"{qcheck.get('cossim', 0.0):.4f}",
            ">= 0.9900",
        ),
    ]
    # Optional S1b Technique Decision Matrix audit (when present)
    tm_path = rdir / "01b_technique_matrix.json"
    tm_ok = True
    if tm_path.exists():
        tm = load_json(tm_path)
        counts = tm.get("summary_counts", {})
        accounted = sum(int(counts.get(k, 0)) for k in ("ADOPTED", "REJECTED", "BLOCKED"))
        total = int(tm.get("total_registered_techniques", 0))
        arch_inv = bool(tm.get("exact_architecture_invariant", False))
        viols = tm.get("unresolved_violations", [])
        tm_ok = arch_inv and (accounted == total and total > 0) and (len(viols) == 0)
        checks.append(
            GateCheckItem(
                "technique_matrix_exact_arch_audit",
                tm_ok,
                f"exact_arch={arch_inv}, covered={accounted}/{total}, violations={len(viols)}",
                "exact_arch=True & 100% covered & 0 violations",
                detail="; ".join(viols),
            )
        )

    passed = all(c.passed for c in checks)
    rollback = None
    remediation: List[str] = []
    if not mem_ok or not topo_ok:
        rollback = "S1"
        remediation.append(
            "Adjust parallelism (S1) or enable quantization (S2): keep TP/EP strictly inside HCCS islands."
        )
    elif not cliff_ok or not real_w_ok or not cossim_ok or not tm_ok:
        rollback = "S2"
        remediation.append(
            "Fix L1 precision/cliffs or technique matrix dependency/architecture violations before proceeding to S3."
        )
    return GateResult(
        gate_id="G1",
        passed=passed,
        checks=checks,
        rollback_target=rollback,
        remediation=remediation,
    )


def validate_g2(run_dir: str | Path) -> GateResult:
    """G2: Verify S3 (L3 Periodic Ring DAG fusion drops DRAM traffic & respects SRAM/peak-act)."""
    rdir = Path(run_dir)
    p3_path = rdir / "03_fusion_plan.json"
    p0_path = rdir / "00_hw_profile.json"
    p1_path = rdir / "01_parallel_plan.json"
    if not p3_path.exists():
        return GateResult(
            gate_id="G2",
            passed=False,
            checks=[GateCheckItem("artifact_exists", False, "missing", "03_fusion_plan.json")],
            rollback_target="S3",
            remediation=["Run `python -m hw_opt_framework search-l3` first."],
        )
    p3 = load_json(p3_path)
    hw = load_json(p0_path)["hardware"]
    p1 = load_json(p1_path)["parallel_plan"]
    m = p3["metrics"]
    groups = p3["selected_fused_subgraphs"]

    dram_dropped = m["layer_dram_saved_bytes"] > 0 and m["layer_dram_bytes_fused_ref"] < m["layer_dram_bytes_unfused"]
    # Every fused subgraph must satisfy L0.2 SRAM working set
    ub_cap = int(hw["sram_usable_fraction"] * hw["ub_bytes"])
    l1_cap = int(hw["sram_usable_fraction"] * hw["l1_bytes"])
    sram_violations = []
    for g in groups:
        if len(g["op_ids"]) <= 1:
            continue
        cap = l1_cap + ub_cap if g["unit"] == "CV_MIX" else (l1_cap if g["sram_kind"] == "L1" else ub_cap)
        if g["sram_working_set_bytes"] > cap:
            sram_violations.append(f"{g['op_names']} ({g['sram_working_set_bytes']}B > {cap}B)")

    peak_act_gb = m["peak_act_bytes_fused"] / (1024**3)
    act_budget_gb = max(0.5, 0.25 * p1["kv_avail_gb_per_rank"])
    act_ok = peak_act_gb <= act_budget_gb

    checks = [
        GateCheckItem(
            "dram_traffic_strictly_reduced",
            dram_dropped,
            f"saved={m['dram_reduction_pct']:.2f}% ({m['full_model_dram_gb_unfused']}GB -> {m['full_model_dram_gb_fused_ref']}GB)",
            "saved > 0%",
        ),
        GateCheckItem(
            "all_fused_subgraphs_fit_sram",
            len(sram_violations) == 0,
            f"violations={len(sram_violations)}",
            "0 violations",
            detail="; ".join(sram_violations),
        ),
        GateCheckItem(
            "peak_activation_within_budget",
            act_ok,
            f"{peak_act_gb:.4f}GB",
            f"<= {act_budget_gb:.3f}GB",
        ),
    ]
    passed = all(c.passed for c in checks)
    return GateResult(
        gate_id="G2",
        passed=passed,
        checks=checks,
        rollback_target=None if passed else "S2",
        remediation=[] if passed else ["Refine fusion rules or precision granularity (S2/S3)."],
    )


def validate_g3(run_dir: str | Path) -> GateResult:
    """G3: Verify S4-S5 (L2 custom kernels: numerical parity, multi-iter stress, beats vendor, zero D2H)."""
    p4_path = Path(run_dir) / "04_kernel_bench.json"
    if not p4_path.exists():
        return GateResult(
            gate_id="G3",
            passed=False,
            checks=[GateCheckItem("artifact_exists", False, "missing", "04_kernel_bench.json")],
            rollback_target="S5",
            remediation=["Record kernel verification & microbench metrics in `04_kernel_bench.json`."],
        )
    p4 = load_json(p4_path)
    kernels = p4.get("kernels", [])
    if not kernels:
        return GateResult(
            gate_id="G3",
            passed=False,
            checks=[GateCheckItem("non_empty_kernels", False, "0 kernels", ">= 1 kernel")],
            rollback_target="S5",
            remediation=["Populate kernel benchmark entries in `04_kernel_bench.json`."],
        )

    num_bad = [k["name"] for k in kernels if float(k.get("cossim", 0.0)) < 0.995]
    stress_bad = [k["name"] for k in kernels if not k.get("boundary_multi_iter_stress_pass", False)]
    sync_bad = [k["name"] for k in kernels if not k.get("zero_d2h_sync", False)]
    speed_bad = [k["name"] for k in kernels if float(k.get("speedup_vs_vendor", 0.0)) < 1.0]

    checks = [
        GateCheckItem("single_kernel_numerical_parity", len(num_bad) == 0, f"failed={num_bad}", "all CosSim >= 0.995"),
        GateCheckItem("boundary_multi_iter_stress", len(stress_bad) == 0, f"failed={stress_bad}", "all PASS (0 race)"),
        GateCheckItem("aclgraph_zero_d2h_sync", len(sync_bad) == 0, f"failed={sync_bad}", "all True"),
        GateCheckItem("beats_vendor_in_target_regime", len(speed_bad) == 0, f"slower={speed_bad}", "all speedup >= 1.0x"),
    ]
    passed = all(c.passed for c in checks)
    return GateResult(
        gate_id="G3",
        passed=passed,
        checks=checks,
        rollback_target=None if passed else "S5",
        remediation=[]
        if passed
        else ["Fix failing L2 kernels: check Tile/N_buf, V_MTE2/MTE3_S/CrossCore sync barriers, or precision."],
    )


def validate_g4(run_dir: str | Path) -> GateResult:
    """G4: Verify S6 (L4 ACLGraph ceiling, PadWaste<=15%, Host bubble<=10%, 3-level e2e accuracy)."""
    rdir = Path(run_dir)
    p5_path = rdir / "05_runtime_config.json"
    p0_path = rdir / "00_hw_profile.json"
    if not p5_path.exists():
        return GateResult(
            gate_id="G4",
            passed=False,
            checks=[GateCheckItem("artifact_exists", False, "missing", "05_runtime_config.json")],
            rollback_target="S6",
            remediation=["Run `python -m hw_opt_framework plan-l4` and populate runtime verification."],
        )
    hw = load_json(p0_path)["hardware"]
    p5 = load_json(p5_path)
    rv = p5.get("runtime_verification", {})
    sd = p5.get("speculative_decoding", {})
    acc = rv.get("e2e_accuracy_3level", {})

    g_ok = int(rv.get("num_captured_graphs", 999)) <= int(hw["max_static_graphs"])
    sync_ok = bool(rv.get("aclgraph_zero_d2h_sync", False))
    pad_ok = float(rv.get("pad_waste_pct", 100.0)) <= 15.0
    host_ok = float(rv.get("host_bubble_pct", 100.0)) <= 10.0
    sd_active = bool(sd.get("active", False))
    sd_ok = (not sd_active) or (
        bool(sd.get("fits_hbm", False)) and float(sd.get("predicted_speedup", 0.0)) >= 1.0
    )
    acc_ok = (
        float(acc.get("level1_48layer_cossim", 0.0)) >= 0.992
        and bool(acc.get("level2_cb_invariance_passed", False))
        and float(acc.get("level3_vllm_step0_top1_match_pct", 0.0)) >= 90.0
    )

    checks = [
        GateCheckItem("captured_graphs_within_ceiling", g_ok, str(rv.get("num_captured_graphs")), f"<= {hw['max_static_graphs']}"),
        GateCheckItem("aclgraph_zero_d2h_sync", sync_ok, str(sync_ok), "True"),
        GateCheckItem("pad_waste_within_limit", pad_ok, f"{rv.get('pad_waste_pct')}%", "<= 15.0%"),
        GateCheckItem("host_bubble_within_limit", host_ok, f"{rv.get('host_bubble_pct')}%", "<= 10.0%"),
        GateCheckItem(
            "speculative_decoding_soundness",
            sd_ok,
            f"active={sd_active}, speedup={sd.get('predicted_speedup', 1.0)}x, fits_hbm={sd.get('fits_hbm', True)}",
            "inactive OR (speedup >= 1.0x & fits_hbm)",
            detail=str(sd.get("decision_reason", "")) if not sd_ok else "",
        ),
        GateCheckItem(
            "e2e_3level_accuracy_passed",
            acc_ok,
            f"L1_Cos={acc.get('level1_48layer_cossim')}, L2_CB={acc.get('level2_cb_invariance_passed')}, L3_Top1={acc.get('level3_vllm_step0_top1_match_pct')}%",
            "L1>=0.992 & L2=True & L3>=90%",
        ),
    ]
    passed = all(c.passed for c in checks)
    rollback = None
    remediation: List[str] = []
    if not acc_ok:
        rollback = "S5"
        remediation.append("End-to-end accuracy regression: roll back to S5 (L2) to isolate drifting kernel.")
    elif not sd_ok:
        rollback = "S6"
        remediation.append(
            "Speculative Decoding produces negative speedup or HBM overflow in this regime: "
            "set --spec-decode auto/off, increase accept_rate/task fit, or quantize draft model."
        )
    elif not passed:
        rollback = "S6"
        remediation.append("Runtime overhead/padding violation: re-run L4.2 DP bucketing or enable Slot Compaction.")
    return GateResult(
        gate_id="G4",
        passed=passed,
        checks=checks,
        rollback_target=rollback,
        remediation=remediation,
    )


def validate_g5(run_dir: str | Path) -> GateResult:
    """G5: Verify S7 (L5 fairness audit, replica load imbalance<=10%, zero cross-DP lockstep, SLA)."""
    p6_path = Path(run_dir) / "06_e2e_audit_report.json"
    if not p6_path.exists():
        return GateResult(
            gate_id="G5",
            passed=False,
            checks=[GateCheckItem("artifact_exists", False, "missing", "06_e2e_audit_report.json")],
            rollback_target="S7",
            remediation=["Run full multi-card benchmark + msprof audit and write `06_e2e_audit_report.json`."],
        )
    rep = load_json(p6_path)
    fair = rep.get("fairness_audit", {})
    mc = rep.get("multi_card_metrics", {})
    sla = rep.get("sla_check", {})

    fair_ok = bool(fair.get("both_engines_real_weights", False)) and bool(
        fair.get("same_workload_and_protocol", False)
    )
    imb_ok = float(mc.get("replica_load_imbalance_pct", 100.0)) <= 10.0
    no_lockstep = bool(mc.get("zero_cross_dp_lockstep", False))
    sla_ok = bool(sla.get("ttft_met", False)) and bool(sla.get("tpot_met", False))

    checks = [
        GateCheckItem("fairness_real_weights_and_protocol", fair_ok, str(fair), "both True"),
        GateCheckItem("replica_load_imbalance", imb_ok, f"{mc.get('replica_load_imbalance_pct')}%", "<= 10.0%"),
        GateCheckItem("zero_cross_dp_lockstep", no_lockstep, str(no_lockstep), "True"),
        GateCheckItem("target_sla_met", sla_ok, str(sla), "ttft_met & tpot_met == True"),
    ]
    passed = all(c.passed for c in checks)
    return GateResult(
        gate_id="G5",
        passed=passed,
        checks=checks,
        rollback_target=None if passed else "S7",
        remediation=[]
        if passed
        else ["Resolve fairness/multi-card imbalance/lockstep issues in S7 (L5.2-L5.3) before G6 diagnosis."],
    )


def diagnose_bottleneck(run_dir: str | Path) -> DiagnosisResult:
    """G6 Closed-Loop Bottleneck Diagnosis Router (Diagram C).

    Routes real Wall-Clock + msprof telemetry to the EXACT responsible layer/node:
      1. Comm / Sync / Replica idle > 15%            -> S1/S7 (L5)
      2. Host bubble > 10% | PadWaste > 15% | Tail   -> S6 (L4)
      3. msprof Q_actual > 1.15 * Q_DRAM_ref         -> S3 (L3)
      4. HBM BW util < 75% (or Compute util < 65%)   -> S5 (L2)
      5. Near L0 SOL yet SLA still unmet             -> S2/S6 (L1 quant / MTP / L5 scale-out)
      6. Otherwise                                   -> G6 CONVERGED
    """
    rdir = Path(run_dir)
    rep = load_json(rdir / "06_e2e_audit_report.json")
    p3 = load_json(rdir / "03_fusion_plan.json")

    tel = rep.get("telemetry", {})
    sla = rep.get("sla_check", {})
    q_ref_gb = float(p3["metrics"]["full_model_dram_gb_fused_ref"])

    comm_idle_pct = float(tel.get("comm_and_replica_idle_pct", 0.0))
    replica_imbalance_pct = float(
        rep.get("multi_card_metrics", {}).get("replica_load_imbalance_pct", 0.0)
    )
    host_bubble_pct = float(tel.get("host_bubble_pct", 0.0))
    pad_waste_pct = float(tel.get("pad_waste_pct", 0.0))
    straggler_pct = float(tel.get("straggler_tail_pct", 0.0))
    q_actual_gb = float(tel.get("msprof_actual_dram_gb_per_step", q_ref_gb))
    dram_ratio = q_actual_gb / max(1e-9, q_ref_gb)
    bw_util_pct = float(tel.get("effective_hbm_bw_util_pct", 80.0))
    compute_util_pct = float(tel.get("effective_compute_util_pct", 70.0))
    is_compute_bound = bool(tel.get("is_compute_bound", False))
    sla_met = bool(sla.get("ttft_met", True)) and bool(sla.get("tpot_met", True))

    evidence = {
        "comm_and_replica_idle_pct": comm_idle_pct,
        "replica_load_imbalance_pct": replica_imbalance_pct,
        "host_bubble_pct": host_bubble_pct,
        "pad_waste_pct": pad_waste_pct,
        "straggler_tail_pct": straggler_pct,
        "msprof_actual_dram_gb": round(q_actual_gb, 4),
        "l3_q_dram_ref_gb": round(q_ref_gb, 4),
        "dram_actual_over_ref": round(dram_ratio, 3),
        "effective_hbm_bw_util_pct": bw_util_pct,
        "effective_compute_util_pct": compute_util_pct,
        "sla_met": sla_met,
    }

    # Rule 1: Multi-card communication / sync / replica imbalance (L5)
    if comm_idle_pct > 15.0 or replica_imbalance_pct > 15.0:
        if replica_imbalance_pct > 15.0:
            return DiagnosisResult(
                converged=False,
                primary_bottleneck="Cross-replica or MoE expert load imbalance",
                rollback_node="S7",
                layer_tag="L5.3",
                evidence=evidence,
                recommended_actions=[
                    "Replace round-robin with multi-dim load-aware routing (KV/ActiveToken + Prefill - PrefixHit).",
                    "For offline/RL waves, apply LPT scheduling; if EP>1, balance/replicate hot Zipf experts.",
                ],
            )
        return DiagnosisResult(
            converged=False,
            primary_bottleneck="Cross-card communication or lockstep barrier overhead",
            rollback_node="S1",
            layer_tag="L5.1-L5.2",
            evidence=evidence,
            recommended_actions=[
                "Keep TP/EP strictly inside single HCCS islands (no SYS/PHB AllReduce).",
                "Eliminate hidden cross-DP lockstep barriers; enable micro-batch Ping-Pong overlap.",
            ],
        )

    # Rule 2: Runtime overhead / PadWaste / Straggler tail (L4)
    if host_bubble_pct > 10.0 or pad_waste_pct > 15.0 or straggler_pct > 15.0:
        return DiagnosisResult(
            converged=False,
            primary_bottleneck="Runtime dispatch bubble, bucket PadWaste, or straggler tail",
            rollback_node="S6",
            layer_tag="L4.1-L4.3",
            evidence=evidence,
            recommended_actions=[
                "Capture full-model static ACLGraph (Zero D2H Sync) and overlap Host sampling loop.",
                "Re-solve L4.2 joint DP buckets around B_cross; enable O(1) Bucket-Boundary Slot Compaction & Prefix Clone.",
            ],
        )

    # Rule 3: Excess DRAM traffic beyond L3 reference (L3)
    if dram_ratio > 1.15:
        return DiagnosisResult(
            converged=False,
            primary_bottleneck="Excess DRAM traffic (Q_actual > 1.15 * Q_DRAM_ref)",
            rollback_node="S3",
            layer_tag="L3",
            evidence=evidence,
            recommended_actions=[
                "Audit unfused intermediate activations against `03_fusion_plan.json` (especially cross-layer Tail->Head boundary).",
                "Check SRAM register/UB spills causing silent GM round-trips in msprof MemoryUB.",
            ],
        )

    # Rule 4: Single-kernel hardware efficiency gap (L2)
    if (not is_compute_bound and bw_util_pct < 75.0) or (is_compute_bound and compute_util_pct < 65.0):
        return DiagnosisResult(
            converged=False,
            primary_bottleneck="Intra-kernel hardware utilization below L0 SOL target",
            rollback_node="S5",
            layer_tag="L2.1-L2.4",
            evidence=evidence,
            recommended_actions=[
                "Co-tune Tile shape & N-stage Multi-Buffering (N_buf=2/3/4) under UB/L1 capacity.",
                "Upgrade AIC->AIV pipelines to symmetric 1:2 MIX_AIC_1_2; rebalance 24-AIC/48-AIV waves; relax over-tight sync flags.",
            ],
        )

    # Rule 5: Near L0 SOL ceiling already, but business SLA still unmet -> must lower SOL itself (L1/MTP/L5)
    if not sla_met:
        return DiagnosisResult(
            converged=False,
            primary_bottleneck="Hardware already near L0 SOL ceiling, but SLA requires lower theoretical SOL",
            rollback_node="S2",
            layer_tag="L1 / L4.4-MTP / L5",
            evidence=evidence,
            recommended_actions=[
                "Lower theoretical Q_DRAM via L1 quantization (W8A8 / W4A8-MoE / KV-C8).",
                "For low-batch memory-bound regime (T_cube << T_mem), activate Speculative Decoding / MTP.",
                "Or scale out intra-island TP / PD disaggregation (L5) to raise aggregate HBM bandwidth.",
            ],
        )

    # Rule 6: Converged!
    return DiagnosisResult(
        converged=True,
        primary_bottleneck="NONE (Converged near L0 SOL and all SLA gates met)",
        rollback_node=None,
        layer_tag="G6_CONVERGED",
        evidence=evidence,
        recommended_actions=["Archive `06_e2e_audit_report.json` and lock engine release."],
    )


def validate_gate(run_dir: str | Path, gate_id: str) -> GateResult:
    """Dispatch validation for G0..G6."""
    g = gate_id.upper()
    dispatch = {
        "G0": validate_g0,
        "G1": validate_g1,
        "G2": validate_g2,
        "G3": validate_g3,
        "G4": validate_g4,
        "G5": validate_g5,
    }
    if g == "G6":
        diag = diagnose_bottleneck(run_dir)
        return GateResult(
            gate_id="G6",
            passed=diag.converged,
            checks=[
                GateCheckItem(
                    "closed_loop_convergence",
                    diag.converged,
                    diag.primary_bottleneck,
                    "converged == True",
                    detail=str(diag.evidence),
                )
            ],
            rollback_target=diag.rollback_node,
            remediation=diag.recommended_actions,
        )
    if g not in dispatch:
        raise ValueError(f"Unknown gate_id '{gate_id}'. Expected G0..G6.")
    return dispatch[g](run_dir)
