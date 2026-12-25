"""L0-Grounded Speculative Decoding Suitability Gate & L0-L5 Cascade Re-Optimization Planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from hw_opt_framework.l0_modeler import comm_time_us, compute_op_timing, expected_active_experts
from hw_opt_framework.schemas import HardwareSpec, ModelSpec, ParallelPlan, PrecisionSpec, to_dict


DRAFT_SOURCES = ("none", "mtp_native", "eagle_head", "draft_model", "ngram_lookup")


@dataclass
class SpecDecodeConfig:
    """User/Agent switch & capability inputs for Speculative Decoding."""

    mode: str = "auto"  # "off" | "auto" | "on"
    draft_source: str = "none"  # none | mtp_native | eagle_head | draft_model | ngram_lookup
    accept_rate: float = 0.75  # per-token acceptance probability alpha in (0, 1)
    draft_params_b: float = 0.6  # used when draft_source == "draft_model"
    draft_weight_bits: int = 8  # draft model allows more aggressive quant (target guarantees exactness)
    # Within-sequence adjacent-token MoE routing locality (0=independent tokens, 1=identical experts)
    moe_seq_routing_locality: float = 0.25
    min_speedup_margin: float = 1.10  # require >=10% net speedup to offset scheduling/tree complexity


def mean_accepted_tokens(alpha: float, k_draft: int) -> float:
    """Expected accepted tokens per verify round (geometric acceptance, 1..K+1)."""
    if k_draft <= 0:
        return 1.0
    a = max(0.0, min(0.999, alpha))
    if abs(1.0 - a) < 1e-6:
        return float(k_draft + 1)
    return (1.0 - (a ** (k_draft + 1))) / (1.0 - a)


def _target_verify_step_us(
    hw: HardwareSpec,
    model: ModelSpec,
    precision: PrecisionSpec,
    parallel: ParallelPlan,
    batch_local: int,
    seq_len: int,
    verify_len: int,
    moe_seq_routing_locality: float = 0.25,
) -> Dict[str, float]:
    """L0.1 + L0.2 + L0.4 timing for Target Model verifying `verify_len` (= K+1) tokens per request.

    Captures four critical physical effects:
      1. Dense weights stay constant vs verify_len, whereas sparse MoE active experts expand
         from E_active(B) toward E_active(B * eff_verify_len)!
      2. Attention scans historical KV cache `[B, S_kv]` ONCE and amortizes it across all
         `verify_len` query tokens (huge KV-BW win at long S_kv!).
      3. Cube FLOPs scale linearly with `T = B * verify_len` (catching Compute-Bound ceiling!).
      4. TP AllReduce fixed latency alpha is amortized, while message bytes scale by `verify_len`.
    """
    tp = max(1, parallel.tp)
    ep = max(1, parallel.ep)
    pp = max(1, parallel.pp)
    layers_local = model.num_layers / pp
    h = model.hidden_size
    q_dim = (model.num_q_heads * model.head_dim) // tp
    kv_dim = max(1, model.num_kv_heads // tp) * model.head_dim
    t_total = batch_local * verify_len

    attn_w_b = precision.attn_weight_bits / 8.0
    moe_w_b = precision.moe_weight_bits / 8.0
    kv_b = precision.kv_cache_bits / 8.0
    act_b = 2.0

    # 1. Attention QKV + O projections (dense weights read once regardless of verify_len!)
    attn_proj_w = int((h * (q_dim + 2 * kv_dim) + q_dim * h) * attn_w_b)
    attn_proj_act = int(t_total * (2 * h + 2 * q_dim + 2 * kv_dim) * act_b)
    attn_proj_flops = float(2 * t_total * (h * (q_dim + 2 * kv_dim) + q_dim * h))

    # 2. Multi-Query / Tree-Mask Verification Attention (KV cache scanned ONCE per request!)
    kv_read_bytes = int(batch_local * seq_len * 2 * kv_dim * kv_b)
    attn_core_act = int(t_total * 2 * q_dim * act_b)
    attn_core_flops = float(4 * batch_local * verify_len * seq_len * q_dim)
    attn_core_vec = float(6 * batch_local * (model.num_q_heads // tp) * verify_len * seq_len)

    # 3. FFN / MoE (THE key Dense vs MoE physical divergence!)
    if model.is_moe:
        k_exp = model.num_experts_per_tok
        inter_local = model.moe_intermediate_size // tp
        # Adjacent tokens in same sequence share some experts (`moe_seq_routing_locality`)
        eff_verify_tokens = 1.0 + (verify_len - 1.0) * (1.0 - moe_seq_routing_locality)
        eff_routing_tokens = max(1.0, float(batch_local) * eff_verify_tokens)
        e_active = (
            expected_active_experts(
                model.num_experts,
                k_exp,
                eff_routing_tokens,
                skew_ratio=model.moe_routing_skew_ratio,
            )
            / ep
        )
        ffn_w = int(e_active * 3 * h * inter_local * moe_w_b)
        ffn_act = int(t_total * k_exp * (h + 2 * inter_local) * act_b)
        ffn_flops = float(2 * t_total * k_exp * 3 * h * inter_local)
        ffn_vec = float(10 * t_total * k_exp * inter_local)
    else:
        inter_local = model.dense_intermediate_size // tp
        e_active = 1.0
        ffn_w = int(3 * h * inter_local * moe_w_b)
        ffn_act = int(t_total * (2 * h + 2 * inter_local) * act_b)
        ffn_flops = float(2 * t_total * 3 * h * inter_local)
        ffn_vec = float(10 * t_total * inter_local)

    # Evaluate per-layer ideal 3-stage pipeline under L0.1
    cube_dtype = "int8" if precision.moe_weight_bits <= 8 else "bf16"
    t_proj, tm1, tc1, tv1, _ = compute_op_timing(
        attn_proj_w + attn_proj_act, attn_proj_flops, 0.0, k_tile=8, hw=hw, cube_dtype=cube_dtype
    )
    t_attn, tm2, tc2, tv2, _ = compute_op_timing(
        kv_read_bytes + attn_core_act, attn_core_flops, attn_core_vec, k_tile=8, hw=hw, cube_dtype="bf16"
    )
    t_ffn, tm3, tc3, tv3, _ = compute_op_timing(
        ffn_w + ffn_act, ffn_flops, ffn_vec, k_tile=max(4, int(e_active)), hw=hw, cube_dtype=cube_dtype
    )

    # TP AllReduce (2 per layer when TP > 1)
    t_comm_layer = (
        2.0
        * comm_time_us(
            msg_bytes=int(t_total * h * act_b),
            collective="allreduce",
            group_size=tp,
            link_type=parallel.intra_group_worst_link,
            hw=hw,
        )
        if tp > 1
        else 0.0
    )

    # LM-Head verify over `t_total` tokens (sharded across TP, BF16)
    lm_w = int((model.vocab_size * h * (precision.lm_head_bits / 8.0)) / tp)
    lm_flops = float(2 * t_total * h * (model.vocab_size // tp))
    t_lm, tm_lm, tc_lm, _, _ = compute_op_timing(
        lm_w + int(t_total * h * act_b), lm_flops, float(4 * t_total * (model.vocab_size // tp)), k_tile=8, hw=hw
    )

    total_us = layers_local * (t_proj + t_attn + t_ffn + t_comm_layer) + t_lm
    total_mem_us = layers_local * (tm1 + tm2 + tm3) + tm_lm
    total_cube_us = layers_local * (tc1 + tc2 + tc3) + tc_lm
    bound = "cube" if total_cube_us > total_mem_us else "memory"

    return {
        "total_us": total_us,
        "total_mem_us": total_mem_us,
        "total_cube_us": total_cube_us,
        "total_comm_us": layers_local * t_comm_layer,
        "active_experts": e_active,
        "dominant_bound": bound,
    }


def _draft_step_cost_us_and_hbm_gb(
    hw: HardwareSpec,
    model: ModelSpec,
    parallel: ParallelPlan,
    batch_local: int,
    seq_len: int,
    k_draft: int,
    cfg: SpecDecodeConfig,
) -> Tuple[float, float, Dict[str, object]]:
    """Estimate `T_draft(B, K)` (us), extra HBM (GB), and optimal draft placement advice."""
    if k_draft <= 0 or cfg.draft_source == "none":
        return 0.0, 0.0, {"placement": "none"}

    h = model.hidden_size
    bw_bytes_per_us = hw.effective_hbm_bw_gbs * 1e3
    extra_kv_gb = (
        batch_local
        * (k_draft + 1)
        * 2.0
        * model.num_layers
        * max(1, model.num_kv_heads // max(1, parallel.tp))
        * model.head_dim
        * 2.0
    ) / (1024**3)

    if cfg.draft_source == "ngram_lookup":
        # Pure CPU/trie suffix match: zero extra weights, tiny host lookup overhead (~35 us/step)
        return 35.0 + 4.0 * batch_local, extra_kv_gb, {
            "placement": "host_cpu_trie_zero_npu_weights",
            "replicated_tp1_faster_than_tp": False,
        }

    if cfg.draft_source in ("mtp_native", "eagle_head"):
        # 1 lightweight Transformer head + LM-head share; ~1.5% of Target weights per step
        head_w_bytes = int((4 * h * h + 3 * h * min(h * 2, 4096)) * (cfg.draft_weight_bits / 8.0))
        lm_w_bytes = int((model.vocab_size * h * 2.0) / max(1, parallel.tp))
        step_w_us = (head_w_bytes + lm_w_bytes) / bw_bytes_per_us
        step_launch_us = 45.0  # captured mini-graph overhead
        extra_w_gb = (head_w_bytes * (1 if cfg.draft_source == "eagle_head" else k_draft)) / (1024**3)
        return k_draft * (step_w_us + step_launch_us), extra_w_gb + extra_kv_gb, {
            "placement": "co_located_with_target_captured_in_graph",
            "replicated_tp1_faster_than_tp": False,
        }

    # draft_source == "draft_model" (e.g., 0.6B-1.5B small dense model)
    w_bytes = int(cfg.draft_params_b * 1e9 * (cfg.draft_weight_bits / 8.0))
    draft_layers = 24 if cfg.draft_params_b <= 1.0 else 28
    # Compare L5.1 placement: Replicated (TP_draft=1, zero AllReduce!) vs Sharded (TP_draft=Target TP)
    t_step_rep_us = (w_bytes / bw_bytes_per_us) + 120.0  # zero comm!
    tp = max(1, parallel.tp)
    if tp > 1:
        t_comm_sharded = 2.0 * draft_layers * comm_time_us(
            msg_bytes=batch_local * 1024 * 2,
            collective="allreduce",
            group_size=tp,
            link_type=parallel.intra_group_worst_link,
            hw=hw,
        )
        t_step_sharded_us = (w_bytes / tp) / bw_bytes_per_us + t_comm_sharded + 120.0
        prefer_replicated = t_step_rep_us <= t_step_sharded_us
    else:
        t_step_sharded_us = t_step_rep_us
        prefer_replicated = True

    t_step_best = min(t_step_rep_us, t_step_sharded_us)
    extra_w_gb = (w_bytes if prefer_replicated else w_bytes / tp) / (1024**3)
    draft_kv_gb = (batch_local * (seq_len + k_draft) * 2 * draft_layers * 2 * 128 * 2) / (1024**3)
    return k_draft * t_step_best, extra_w_gb + draft_kv_gb + extra_kv_gb, {
        "placement": "replicated_tp1_zero_comm" if prefer_replicated else f"sharded_tp{tp}",
        "replicated_tp1_step_us": round(t_step_rep_us, 1),
        "sharded_tp_step_us": round(t_step_sharded_us, 1),
        "replicated_tp1_faster_than_tp": prefer_replicated and tp > 1,
    }


def evaluate_speculative_decoding(
    hw: HardwareSpec,
    model: ModelSpec,
    precision: PrecisionSpec,
    parallel: ParallelPlan,
    batch_local: int,
    seq_len: int,
    cfg: SpecDecodeConfig,
    candidate_ks: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8),
) -> Dict[str, object]:
    """Evaluate suitability of Speculative Decoding and generate L0-L5 cascade re-optimization plan."""
    if cfg.mode not in ("off", "auto", "on"):
        raise ValueError(f"Invalid spec_decode mode: {cfg.mode}")
    if cfg.draft_source not in DRAFT_SOURCES:
        raise ValueError(f"Invalid draft_source: {cfg.draft_source}. Choices: {DRAFT_SOURCES}")

    base = _target_verify_step_us(
        hw, model, precision, parallel, batch_local, seq_len, verify_len=1,
        moe_seq_routing_locality=cfg.moe_seq_routing_locality,
    )

    if cfg.mode == "off":
        return {
            "mode": "off",
            "draft_source": cfg.draft_source,
            "should_enable": False,
            "active": False,
            "optimal_k": 0,
            "verify_len": 1,
            "predicted_speedup": 1.0,
            "mean_accepted_tokens": 1.0,
            "max_beneficial_batch": 0,
            "extra_hbm_gb": 0.0,
            "fits_hbm": True,
            "decision_reason": "Disabled explicitly via --spec-decode off.",
            "k_sweep": [],
            "deployment_reoptimization_plan": {},
        }

    if cfg.draft_source == "none":
        return {
            "mode": cfg.mode,
            "draft_source": "none",
            "should_enable": False,
            "active": False,
            "optimal_k": 0,
            "verify_len": 1,
            "predicted_speedup": 1.0,
            "mean_accepted_tokens": 1.0,
            "max_beneficial_batch": 0,
            "extra_hbm_gb": 0.0,
            "fits_hbm": True,
            "decision_reason": (
                "No draft source configured (`draft_source=none`). Specify `mtp_native`, "
                "`eagle_head`, `draft_model`, or model-agnostic `ngram_lookup` to evaluate."
            ),
            "k_sweep": [],
            "deployment_reoptimization_plan": {},
        }

    # Sweep draft length K
    sweep = []
    best_entry = None
    for k in candidate_ks:
        ver = _target_verify_step_us(
            hw, model, precision, parallel, batch_local, seq_len, verify_len=k + 1,
            moe_seq_routing_locality=cfg.moe_seq_routing_locality,
        )
        t_draft, extra_hbm_gb, draft_place = _draft_step_cost_us_and_hbm_gb(
            hw, model, parallel, batch_local, seq_len, k, cfg
        )
        tau = mean_accepted_tokens(cfg.accept_rate, k)
        speedup = (tau * base["total_us"]) / max(1e-6, t_draft + ver["total_us"])
        fits_hbm = (extra_hbm_gb + 1.0) <= parallel.kv_avail_gb_per_rank
        verify_inflation = ver["total_us"] / max(1e-6, base["total_us"])
        entry = {
            "k_draft": k,
            "verify_len": k + 1,
            "mean_accepted_tokens": round(tau, 3),
            "t_base_us": round(base["total_us"], 1),
            "t_draft_us": round(t_draft, 1),
            "t_verify_us": round(ver["total_us"], 1),
            "verify_cost_ratio": round(verify_inflation, 3),
            "base_active_experts": round(base["active_experts"], 1),
            "verify_active_experts": round(ver["active_experts"], 1),
            "verify_bound": ver["dominant_bound"],
            "extra_hbm_gb": round(extra_hbm_gb, 3),
            "fits_hbm": fits_hbm,
            "predicted_speedup": round(speedup, 3),
            "draft_placement": draft_place,
        }
        sweep.append(entry)
        if best_entry is None or (
            (fits_hbm, speedup) > (best_entry["fits_hbm"], best_entry["predicted_speedup"])
        ):
            best_entry = entry

    assert best_entry is not None
    opt_k = int(best_entry["k_draft"])
    opt_speedup = float(best_entry["predicted_speedup"])
    fits_hbm = bool(best_entry["fits_hbm"])
    should_enable = fits_hbm and (opt_speedup >= cfg.min_speedup_margin)
    active = should_enable if cfg.mode == "auto" else True

    # Diagnose clear physical reason
    if not fits_hbm:
        reason = (
            f"REJECT: Extra HBM ({best_entry['extra_hbm_gb']}GB) exceeds available KV headroom "
            f"({parallel.kv_avail_gb_per_rank}GB). Quantize draft model or free KV memory first."
        )
    elif should_enable:
        reason = (
            f"RECOMMEND ON (K*={opt_k}, tau={best_entry['mean_accepted_tokens']}, "
            f"speedup={opt_speedup:.2f}x >= {cfg.min_speedup_margin:.2f}x): "
            f"verify_ratio={best_entry['verify_cost_ratio']:.2f}x ({best_entry['verify_bound']}-bound)."
        )
    else:
        if model.is_moe and best_entry["verify_active_experts"] > best_entry["base_active_experts"] * 1.4:
            reason = (
                f"RECOMMEND OFF (MoE Expert Expansion Trap): verifying K+1={opt_k+1} tokens inflates "
                f"active experts {best_entry['base_active_experts']} -> {best_entry['verify_active_experts']} "
                f"(verify_ratio={best_entry['verify_cost_ratio']:.2f}x), eroding speedup to {opt_speedup:.2f}x "
                f"(< {cfg.min_speedup_margin:.2f}x) at alpha={cfg.accept_rate:.2f}."
            )
        elif best_entry["verify_bound"] == "cube":
            reason = (
                f"RECOMMEND OFF (Compute-Bound Regime): B*(K+1)={batch_local*(opt_k+1)} saturates Cube FLOPS "
                f"(verify_ratio={best_entry['verify_cost_ratio']:.2f}x), speedup={opt_speedup:.2f}x."
            )
        else:
            reason = (
                f"RECOMMEND OFF: predicted speedup {opt_speedup:.2f}x < safety margin {cfg.min_speedup_margin:.2f}x "
                f"(t_draft={best_entry['t_draft_us']}us, verify_ratio={best_entry['verify_cost_ratio']:.2f}x)."
            )

    # Find max_beneficial_batch B_sd_max across B=1..64 for L4.2 per-bucket auto-bypass!
    max_beneficial_batch = 0
    for b_probe in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]:
        b_base = _target_verify_step_us(
            hw, model, precision, parallel, b_probe, seq_len, verify_len=1,
            moe_seq_routing_locality=cfg.moe_seq_routing_locality,
        )
        b_ver = _target_verify_step_us(
            hw, model, precision, parallel, b_probe, seq_len, verify_len=opt_k + 1,
            moe_seq_routing_locality=cfg.moe_seq_routing_locality,
        )
        b_draft, b_hbm, _ = _draft_step_cost_us_and_hbm_gb(
            hw, model, parallel, b_probe, seq_len, opt_k, cfg
        )
        b_sp = (mean_accepted_tokens(cfg.accept_rate, opt_k) * b_base["total_us"]) / max(
            1e-6, b_draft + b_ver["total_us"]
        )
        if b_sp >= cfg.min_speedup_margin and (b_hbm + 1.0) <= parallel.kv_avail_gb_per_rank:
            max_beneficial_batch = b_probe

    # Build L0 -> L5 Cascade Deployment Re-Optimization Plan (what MUST change once SD is ON!)
    t_eff = batch_local * (opt_k + 1) if active else batch_local
    reopt_plan = {
        "effective_tokens_per_verify_step": t_eff,
        "L0_L1_memory_and_precision": {
            "extra_hbm_gb": best_entry["extra_hbm_gb"],
            "remaining_kv_avail_gb": round(parallel.kv_avail_gb_per_rank - best_entry["extra_hbm_gb"], 3),
            "action": (
                f"Reserve {best_entry['extra_hbm_gb']:.2f}GB for draft weights + {opt_k+1} lookahead KV slots; "
                "Draft Model can use aggressive INT8/INT4 quantization since Target rejection sampling preserves exact distribution."
            ),
        },
        "L2_kernel_microarch": {
            "attention_kernel_upgrade": f"Switch Decode Attn q_len=1 -> Multi-Query/Tree-Mask Verify Attention (q_len={opt_k+1}, 1x shared KV scan).",
            "moe_regime_shift": (
                f"Effective token count jumps {batch_local} -> {t_eff}: re-evaluate MoE variant crossover "
                "(may promote IndexedCubeGemv -> CompactGroupedCubeGemm to avoid duplicate expert reads)."
                if model.is_moe
                else f"Dense GEMM M-dimension jumps {batch_local} -> {t_eff}: improves Cube tile utilization."
            ),
            "lm_head_sampling": (
                f"Run vocab-sharded Top-K + rejection sampling inside graph over all {opt_k+1} verify positions; "
                "never AllGather full [B*(K+1), V] logits."
            ),
        },
        "L3_fusion_research": {
            "re_run_required": True,
            "new_effective_batch": t_eff,
            "action": (
                f"Re-run `search-l3` at T_eff={t_eff}: intermediate activation DRAM savings scale by {opt_k+1}x; "
                "re-verify UB/L1 SRAM tile budget so fused epilogues do not spill."
            ),
        },
        "L4_runtime_and_bucketing": {
            "verify_graph_shape": f"[B_bkt, {opt_k + 1}] (fix K*={opt_k} to prevent 2D graph explosion > G_max={hw.max_static_graphs})",
            "bucket_auto_bypass_threshold_B": max_beneficial_batch,
            "bucket_routing_policy": (
                f"Buckets with B <= {max_beneficial_batch} execute Speculative Verify Graph [B, {opt_k+1}]; "
                f"buckets with B > {max_beneficial_batch} auto-bypass to standard [B, 1] Decode Graph!"
            ),
            "draft_verify_overlap": (
                "Capture K-step draft loop + target verify + rejection sampling into static graph(s) to eliminate Host launch bubbles."
            ),
            "kv_cache_rollback": (
                f"Enable O(1) KV slot pointer rollback to reclaim rejected tokens (up to {opt_k} slots/req) with zero memory copy."
            ),
        },
        "L5_multi_card_deployment": {
            "draft_placement": best_entry["draft_placement"],
            "comm_effect": (
                f"Target TP={parallel.tp} AllReduce fixed latency alpha is amortized across tau={best_entry['mean_accepted_tokens']} accepted tokens."
                if parallel.tp > 1
                else "DP-only (TP=1): zero cross-card comm overhead for both Draft and Verify."
            ),
            "load_balancing": (
                "Variable per-request acceptance rates increase completion variance -> use dynamic active-token/remaining-step DP routing."
            ),
        },
    }

    return {
        "mode": cfg.mode,
        "draft_source": cfg.draft_source,
        "accept_rate": cfg.accept_rate,
        "should_enable": should_enable,
        "active": active,
        "optimal_k": opt_k if active else 0,
        "verify_len": (opt_k + 1) if active else 1,
        "predicted_speedup": opt_speedup,
        "mean_accepted_tokens": best_entry["mean_accepted_tokens"],
        "max_beneficial_batch": max_beneficial_batch,
        "extra_hbm_gb": best_entry["extra_hbm_gb"],
        "fits_hbm": fits_hbm,
        "decision_reason": reason,
        "k_sweep": sweep,
        "deployment_reoptimization_plan": reopt_plan if active else {},
    }
