"""L4.3/L0.3 Quantitative PagedAttention (910B2C block_size) & Prefill Radix Tree Solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from hw_opt_framework.l0_modeler import compute_capacity_roofline
from hw_opt_framework.schemas import HardwareSpec, ModelSpec, ParallelPlan, PrecisionSpec


@dataclass
class KVCacheWorkloadConfig:
    """Workload characteristics driving PagedAttention & Prefill Radix Tree decisions."""

    paged_mode: str = "auto"  # "off" | "auto" | "on"
    prefix_mode: str = "auto"  # "off" | "auto" | "static_clone" | "radix_tree"
    mean_seq_len: int = 1024
    max_seq_len: int = 4096
    prefix_hit_ratio: float = 0.0  # cross-request shared prefix fraction in [0, 1]
    prefix_working_set_tokens: int = 0  # 0 => auto-estimated from prefix_hit_ratio * mean_seq_len * branches
    active_prefix_branches: int = 8  # distinct hot system/agent prefix branches in Radix Tree
    batch_shared_group_size: int = 1  # >1 for intra-wave 1->G static sharing (e.g. GRPO G=8)
    spec_decode_active: bool = False


# Ascend 910B2C empirical MTE2 burst efficiency vs KV page block_size (16=4KB scatter, 64-128=tile aligned)
ASCEND_BLOCK_MTE2_EFFICIENCY: Dict[int, float] = {
    16: 0.68,
    32: 0.84,
    64: 0.95,
    128: 1.00,
}


def evaluate_kv_cache_and_radix_tree(
    hw: HardwareSpec,
    model: ModelSpec,
    precision: PrecisionSpec,
    parallel: ParallelPlan,
    batch_local: int,
    cfg: KVCacheWorkloadConfig,
) -> Dict[str, object]:
    """Quantitatively decide Contiguous vs PagedAttention, optimal block_size, and Prefix Reuse mode.

    Strictly semantics-preserving (100% Exact Attention — never drops or approximates KV tokens).
    """
    if cfg.paged_mode not in ("off", "auto", "on"):
        raise ValueError(f"Invalid paged_mode: {cfg.paged_mode}")
    if cfg.prefix_mode not in ("off", "auto", "static_clone", "radix_tree"):
        raise ValueError(f"Invalid prefix_mode: {cfg.prefix_mode}")

    cap = compute_capacity_roofline(
        model,
        precision,
        hw,
        tp=parallel.tp,
        pp=parallel.pp,
        ep=parallel.ep,
        target_max_seq_len=cfg.max_seq_len,
    )
    kv_b_per_tok = float(cap["kv_bytes_per_token_per_rank"])
    kv_avail_gb = float(parallel.kv_avail_gb_per_rank)

    mean_s = max(1, cfg.mean_seq_len)
    max_s = max(mean_s, cfg.max_seq_len)
    hit_ratio = max(0.0, min(0.95, cfg.prefix_hit_ratio))

    # --- 1. Prefix Reuse Decision (off | static_clone | radix_tree) ---
    if cfg.prefix_working_set_tokens > 0:
        ws_tokens = cfg.prefix_working_set_tokens
    else:
        ws_tokens = int(hit_ratio * mean_s * max(1, cfg.active_prefix_branches))
    prefix_ws_gb = (ws_tokens * kv_b_per_tok) / (1024**3)
    thrash_budget_gb = 0.60 * max(0.0, kv_avail_gb)
    fits_no_thrash = prefix_ws_gb <= thrash_budget_gb

    if cfg.prefix_mode == "off":
        active_prefix = "off"
        prefix_reason = "Disabled explicitly via prefix_mode=off."
    elif cfg.prefix_mode == "static_clone":
        active_prefix = "static_clone"
        prefix_reason = (
            f"Explicit static 1->G Shared-Prefix KV Clone (G={cfg.batch_shared_group_size}, zero Radix Tree overhead)."
        )
    elif cfg.prefix_mode == "radix_tree":
        active_prefix = "radix_tree"
        prefix_reason = (
            f"Explicit Radix Tree enabled (hit_ratio={hit_ratio:.0%}, ws={prefix_ws_gb:.2f}GB "
            f"vs thrash_limit={thrash_budget_gb:.2f}GB)."
        )
    else:  # auto
        if hit_ratio >= 0.15 and fits_no_thrash:
            active_prefix = "radix_tree"
            prefix_reason = (
                f"AUTO Radix Tree ON: cross-request prefix_hit={hit_ratio:.0%} >= 15% and "
                f"working_set={prefix_ws_gb:.2f}GB <= 60% KV headroom ({thrash_budget_gb:.2f}GB)."
            )
        elif hit_ratio >= 0.15 and not fits_no_thrash:
            active_prefix = "off"
            prefix_reason = (
                f"AUTO Radix Tree OFF (Thrashing Risk): hot prefix working set {prefix_ws_gb:.2f}GB "
                f"> 60% available KV HBM ({thrash_budget_gb:.2f}GB); LRU churn would negate cache gain."
            )
        elif cfg.batch_shared_group_size > 1:
            active_prefix = "static_clone"
            prefix_reason = (
                f"AUTO Static Clone ON: intra-batch 1->{cfg.batch_shared_group_size} sharing "
                "(e.g. RL Rollout/Best-of-N) needs zero-overhead KV Clone rather than global Radix Tree."
            )
        else:
            active_prefix = "off"
            prefix_reason = (
                f"AUTO Prefix Reuse OFF: low cross-request prefix_hit={hit_ratio:.0%} (< 15%) "
                "and single-trajectory requests (G=1)."
            )

    # --- 2. Contiguous vs PagedAttention Decision ---
    contig_kv_gb = (batch_local * max_s * kv_b_per_tok) / (1024**3)
    contig_ext_waste = 1.0 - (mean_s / max_s)
    paged_triggers: List[str] = []
    if contig_kv_gb > kv_avail_gb:
        paged_triggers.append(
            f"contiguous KV ({contig_kv_gb:.2f}GB) exceeds HBM KV headroom ({kv_avail_gb:.2f}GB)"
        )
    if contig_ext_waste > 0.25:
        paged_triggers.append(f"variable-length external waste {contig_ext_waste:.0%} > 25%")
    if active_prefix == "radix_tree":
        paged_triggers.append("REQUIRES from Prefill Radix Tree (zero-copy block refcount & LRU eviction)")
    if cfg.spec_decode_active:
        paged_triggers.append("SYNERGY with Speculative Decoding (O(1) rejected-token rollback)")
    if max_s >= 8192:
        paged_triggers.append(f"long-context max_seq_len={max_s} >= 8192")

    if cfg.paged_mode == "on":
        use_paged = True
        paged_reason = "Explicitly enabled via paged_mode=on."
    elif cfg.paged_mode == "off":
        use_paged = False
        paged_reason = "Explicitly disabled via paged_mode=off."
    else:
        use_paged = len(paged_triggers) > 0
        if use_paged:
            paged_reason = "AUTO PagedAttention ON: " + "; ".join(paged_triggers) + "."
        else:
            paged_reason = (
                f"AUTO Contiguous KV chosen: low external waste ({contig_ext_waste:.0%} <= 25%), "
                f"fits HBM easily ({contig_kv_gb:.2f}GB <= {kv_avail_gb:.2f}GB), no Radix Tree — "
                "eliminates block_table indirection for lowest single-stream TPOT."
            )

    # --- 3. Ascend 910B2C Optimal block_size Pareto Sweep (16, 32, 64, 128) ---
    block_sweep = []
    best_block = 64
    best_score = float("inf")
    for blk in (16, 32, 64, 128):
        mte2_eff = ASCEND_BLOCK_MTE2_EFFICIENCY[blk]
        # Latency penalty from scatter/gather bandwidth loss (1 / mte2_eff - 1)
        bw_penalty = (1.0 / mte2_eff) - 1.0
        # Average half-block internal fragmentation per active sequence
        internal_frag = (blk / 2.0) / mean_s
        # Radix Tree block-boundary alignment loss (unaligned prefix tail cannot be shared)
        align_loss = ((blk / 2.0) / mean_s) if active_prefix == "radix_tree" else 0.0
        eff_hit = max(0.0, hit_ratio - align_loss) if active_prefix == "radix_tree" else hit_ratio
        # Combined hardware-first cost score (weights MTE2 BW heavily for Ascend 910B2C!)
        score = 1.0 * bw_penalty + 0.5 * internal_frag + (1.2 * align_loss if active_prefix == "radix_tree" else 0.0)
        block_sweep.append(
            {
                "block_size": blk,
                "mte2_bw_efficiency": mte2_eff,
                "internal_frag_pct": round(100.0 * internal_frag, 2),
                "radix_effective_hit_pct": round(100.0 * eff_hit, 2),
                "combined_cost_score": round(score, 4),
            }
        )
        if score < best_score:
            best_score = score
            best_block = blk

    best_blk_row = next(r for r in block_sweep if r["block_size"] == best_block)
    if active_prefix == "radix_tree":
        eff_hit = best_blk_row["radix_effective_hit_pct"] / 100.0
        prefill_ttft_speedup = round(1.0 / max(0.10, 1.0 - eff_hit), 2)
    elif active_prefix == "static_clone":
        g = max(1, cfg.batch_shared_group_size)
        prefill_ttft_speedup = round(g / (1.0 + 0.03 * g), 2)
    else:
        prefill_ttft_speedup = 1.0

    # --- 4. L0 -> L5 Cascade Re-Optimization Plan ---
    cascade: Dict[str, str] = {}
    if use_paged:
        cascade["L0_L4_kv_pool"] = (
            f"Allocate Paged KV Pool with block_size={best_block} "
            f"(MTE2_eff={best_blk_row['mte2_bw_efficiency']:.2f}, internal_frag={best_blk_row['internal_frag_pct']}%)."
        )
        cascade["L2_decode_attn"] = (
            f"Use Block-Table PagedAttention aligned to block_size={best_block} (hides S_kv inside ACLGraph)."
        )
    else:
        cascade["L0_L4_kv_pool"] = "Allocate contiguous fixed-stride KV buffer (zero block_table indirection)."

    if active_prefix == "radix_tree":
        cascade["L2_prefill_attn"] = (
            "Upgrade Prefill Attention to Asymmetric Paged-KV Prefill Attention "
            "(S_q = S_miss << S_kv = S_hit + S_miss, reading cached prefix blocks via block_table)."
        )
        cascade["L4_prefill_scheduler"] = (
            "Upgrade Prefill queue from FCFS -> LPM (Longest Prefix Match) scheduling to group shared tree branches."
        )
        if parallel.dp > 1:
            cascade["L5_dp_routing"] = (
                f"CRITICAL (DP={parallel.dp}): Switch DP router to Radix-Aware Prefix-Affinity Routing "
                f"(prevents {parallel.dp}x hit-rate collapse and duplicate prefix caching across replicas)."
            )
    elif active_prefix == "static_clone":
        cascade["L4_prefill_scheduler"] = (
            f"Run 1x shared prompt Prefill + O(1) device KV Clone to {cfg.batch_shared_group_size - 1} sibling slots."
        )

    return {
        "use_paged_attention": use_paged,
        "paged_reason": paged_reason,
        "optimal_block_size": best_block if use_paged else 0,
        "contiguous_ext_waste_pct": round(100.0 * contig_ext_waste, 2),
        "block_size_sweep": block_sweep if use_paged else [],
        "prefix_reuse_mode": active_prefix,
        "prefix_reason": prefix_reason,
        "prefix_hit_ratio": hit_ratio,
        "prefix_working_set_gb": round(prefix_ws_gb, 3),
        "fits_no_thrash": fits_no_thrash,
        "predicted_prefill_ttft_speedup": prefill_ttft_speedup,
        "cascade_reoptimization": cascade,
    }
