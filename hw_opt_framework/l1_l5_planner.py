"""S1 (L5.1 Topology-Aware Parallelism) + S2 (L1 Precision/Layout <-> L0 Ring DAG Injection)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from hw_opt_framework.l0_modeler import (
    compute_capacity_roofline,
    evaluate_op_node,
    expected_active_experts,
    worst_link_in_group,
)
from hw_opt_framework.schemas import (
    HardwareSpec,
    ModelSpec,
    OpNode,
    ParallelPlan,
    PrecisionSpec,
    TopologyInfo,
    load_json,
    save_json,
    to_dict,
)


PRECISION_PRESETS: Dict[str, PrecisionSpec] = {
    "bf16": PrecisionSpec(
        name="bf16",
        attn_weight_bits=16,
        attn_act_bits=16,
        moe_weight_bits=16,
        moe_act_bits=16,
        router_norm_bits=16,
        lm_head_bits=16,
        kv_cache_bits=16,
        quant_scheme="none_bf16",
        weight_layout="packed_wqkv_wgateup_ekn_bf16",
        use_real_weights=True,
    ),
    "w8a8": PrecisionSpec(
        name="w8a8",
        attn_weight_bits=8,
        attn_act_bits=8,
        moe_weight_bits=8,
        moe_act_bits=8,
        router_norm_bits=16,
        lm_head_bits=16,
        kv_cache_bits=16,
        quant_scheme="modelslim_w8a8_dynamic",
        weight_layout="packed_wqkv_wgateup_ekn_int8_aligned128",
        use_real_weights=True,
    ),
    "w8a8_kvc8": PrecisionSpec(
        name="w8a8_kvc8",
        attn_weight_bits=8,
        attn_act_bits=8,
        moe_weight_bits=8,
        moe_act_bits=8,
        router_norm_bits=16,
        lm_head_bits=16,
        kv_cache_bits=8,
        quant_scheme="modelslim_w8a8_dynamic_kvc8",
        weight_layout="packed_wqkv_wgateup_ekn_int8_aligned128",
        use_real_weights=True,
    ),
    "w4a8_moe": PrecisionSpec(
        name="w4a8_moe",
        attn_weight_bits=8,
        attn_act_bits=8,
        moe_weight_bits=4,
        moe_act_bits=8,
        router_norm_bits=16,
        lm_head_bits=16,
        kv_cache_bits=16,
        quant_scheme="modelslim_w4a8_moe_w8a8_attn",
        weight_layout="packed_wqkv_int8_wgateup_int4_aligned128",
        use_real_weights=True,
    ),
}


def _pack_groups_within_islands(
    islands: List[List[str]], group_size: int, num_groups: int
) -> Tuple[List[List[str]], bool]:
    """Pack `num_groups` groups of `group_size` devices inside HCCS islands if physically possible."""
    if group_size == 1:
        flat = [d for isl in islands for d in isl]
        return [[d] for d in flat[:num_groups]], False

    groups: List[List[str]] = []
    leftovers: List[str] = []
    for isl in islands:
        k = len(isl) // group_size
        for i in range(k):
            groups.append(isl[i * group_size : (i + 1) * group_size])
        leftovers.extend(isl[k * group_size :])

    if len(groups) >= num_groups:
        return groups[:num_groups], False

    # Not enough full intra-island groups; remaining must span islands (cross-slow-link!)
    needed = num_groups - len(groups)
    for i in range(needed):
        groups.append(leftovers[i * group_size : (i + 1) * group_size])
    return groups, True


def plan_parallelism_s1(
    hw: HardwareSpec,
    topo: TopologyInfo,
    model: ModelSpec,
    precision: PrecisionSpec,
    target_batch_local: int = 16,
    target_max_seq_len: int = 4096,
    force_tp: Optional[int] = None,
    force_dp: Optional[int] = None,
    force_pp: Optional[int] = None,
    force_ep: Optional[int] = None,
) -> ParallelPlan:
    """S1 (L5.1): Topology-aware parallelism selection (DP > intra-island TP > EP > inter-island PP)."""
    n_dev = topo.num_devices
    max_island = max(len(isl) for isl in topo.hccs_islands)
    warnings: List[str] = []

    if topo.is_asymmetric:
        sizes = [len(isl) for isl in topo.hccs_islands]
        warnings.append(
            f"Asymmetric HCCS island topology detected (island sizes={sizes}); "
            "symmetric multi-replica TP>=2 may force slow-link SYS/PHB AllReduce!"
        )

    # Candidate enumeration ordered strictly by TRT-LLM priority:
    # 1) Maximize DP (zero comm)
    # 2) Intra-island TP (fits weights + increases single-stream HBM BW)
    # 3) Inter-island PP (last resort when 1 island cannot fit weights)
    candidates: List[Tuple[int, int, int, int]] = []
    if force_tp is not None or force_dp is not None or force_pp is not None or force_ep is not None:
        tp = force_tp or 1
        pp = force_pp or 1
        ep = force_ep or 1
        dp = force_dp or max(1, n_dev // max(1, tp * pp * ep))
        candidates.append((dp, tp, pp, ep))
    else:
        for pp in [1, 2, 4]:
            if n_dev % pp != 0:
                continue
            rem_after_pp = n_dev // pp
            for tp in [1, 2, 4, 8]:
                if rem_after_pp % tp != 0:
                    continue
                if model.num_kv_heads % tp != 0 and tp > model.num_kv_heads:
                    continue
                dp = rem_after_pp // tp
                candidates.append((dp, tp, pp, 1))

    best_plan: Optional[ParallelPlan] = None
    best_score: Optional[Tuple[int, int, int, int, float]] = None

    for dp, tp, pp, ep in candidates:
        if dp * tp * pp * ep > n_dev:
            continue
        cap = compute_capacity_roofline(
            model, precision, hw, tp=tp, pp=pp, ep=ep, target_max_seq_len=target_max_seq_len
        )
        fits_mem = (
            cap["kv_avail_gb_per_rank"] > 1.0
            and cap["weight_hbm_fraction"] <= 0.92
            and cap["max_batch_at_target_seq"] >= max(1, target_batch_local // 2)
        )
        groups, forced_cross_island = _pack_groups_within_islands(
            topo.hccs_islands, group_size=tp * ep, num_groups=dp * pp
        )
        worst = "X"
        for g in groups:
            w = worst_link_in_group(g, topo)
            if w != "X" and (worst == "X" or w != "HCCS"):
                worst = w
        crosses_slow = forced_cross_island or (tp * ep > 1 and worst not in ("X", "HCCS"))

        # Lexicographic preference (lower tuple is better):
        # 1. Fits memory (0 better than 1)
        # 2. Zero slow-link TP/EP (0 better than 1)
        # 3. Prefer PP == 1 over PP > 1 (DP/TP before PP)
        # 4. Higher DP preferred (so negative DP)
        # 5. Lower TP preferred once memory fits (DP first!)
        score = (
            0 if fits_mem else 1,
            0 if not crosses_slow else 1,
            0 if pp == 1 else pp,
            -dp,
            float(tp),
        )

        plan_warnings = list(warnings)
        if crosses_slow:
            plan_warnings.append(
                f"TP={tp},EP={ep} with DP={dp} crosses slow link ({worst})! "
                "Consider DP-only with W8A8 quantization or reducing replicas to fit inside HCCS islands."
            )
        if not fits_mem:
            plan_warnings.append(
                f"Memory capacity tight/exceeded: weights={cap['weights_gb_per_rank']}GB, "
                f"kv_avail={cap['kv_avail_gb_per_rank']}GB, max_B={cap['max_batch_at_target_seq']}."
            )

        hccl_ports = [
            hw.hccl_default_base_port + r * hw.hccl_port_stride for r in range(len(groups))
        ]
        numa_bindings = {d: topo.cpu_affinity.get(d, "unknown") for g in groups for d in g}

        rationale = (
            f"TRT-LLM priority (DP>{'intra-island TP' if tp>1 else 'TP'}>PP): "
            f"DP={dp}, TP={tp}, PP={pp}, EP={ep} across HCCS islands={topo.hccs_islands} "
            f"(max_island={max_island}, intra_group_worst_link={worst})."
        )
        plan = ParallelPlan(
            dp=dp,
            tp=tp,
            pp=pp,
            ep=ep,
            replica_device_groups=groups,
            intra_group_worst_link=worst,
            crosses_slow_link=crosses_slow,
            hccl_base_ports=hccl_ports,
            numa_bindings=numa_bindings,
            weights_gb_per_rank=cap["weights_gb_per_rank"],
            kv_avail_gb_per_rank=cap["kv_avail_gb_per_rank"],
            peak_mem_fraction=cap["weight_hbm_fraction"],
            max_batch_at_target_seq=cap["max_batch_at_target_seq"],
            warnings=plan_warnings,
            rationale=rationale,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_plan = plan

    assert best_plan is not None, "No candidate parallelism configuration generated."
    return best_plan


def check_vendor_quant_shape_cliffs(
    model: ModelSpec, precision: PrecisionSpec, tp: int
) -> List[str]:
    """L1.3 check for known Ascend CANN / vendor quantization op shape cliffs."""
    cliffs: List[str] = []
    if precision.lm_head_bits < 16 and (model.vocab_size // max(1, tp)) > 65535:
        cliffs.append(
            f"SHAPE_CLIFF: lm_head N={model.vocab_size // max(1, tp)} > 65535 with "
            f"{precision.lm_head_bits}-bit quant triggers Ascend CANN quant-matmul N-limit! Keep lm_head in BF16."
        )
    if precision.attn_weight_bits < 16 and (model.hidden_size % 32 != 0):
        cliffs.append(f"SHAPE_CLIFF: hidden_size={model.hidden_size} not 32-byte aligned for INT8.")
    if precision.router_norm_bits < 16:
        cliffs.append(
            "ACCURACY_RISK: Quantizing MoE router/norms below BF16/FP16 risks severe expert routing drift."
        )
    return cliffs


def build_precision_ring_dag_s2(
    model: ModelSpec,
    precision: PrecisionSpec,
    parallel: ParallelPlan,
    hw: HardwareSpec,
    batch_local: int = 16,
    seq_len: int = 1280,
    phase: str = "decode",
) -> Tuple[List[OpNode], Dict[str, object]]:
    """S2 (L1 <-> L0): Construct the Periodic Ring Transformer(+MoE) Layer DAG.

    Injects:
      - TP AllReduce hard barriers when parallel.tp > 1
      - Quant/Dequant nodes when L1 specifies W8A8 / W4A8
      - Periodic wrap-around edge from Layer[L].Tail -> Layer[L+1].Head
    """
    tp = max(1, parallel.tp)
    ep = max(1, parallel.ep)
    h = model.hidden_size
    q_dim = (model.num_q_heads * model.head_dim) // tp
    kv_dim = max(1, model.num_kv_heads // tp) * model.head_dim
    t_tokens = batch_local if phase == "decode" else batch_local * seq_len

    bf16_b = 2
    attn_a_b = precision.attn_act_bits // 8
    attn_w_b = precision.attn_weight_bits / 8.0
    moe_a_b = precision.moe_act_bits // 8
    moe_w_b = precision.moe_weight_bits / 8.0
    kv_b = precision.kv_cache_bits / 8.0

    nodes: List[OpNode] = []

    def add_node(**kwargs) -> OpNode:
        op_id = len(nodes)
        node = OpNode(op_id=op_id, **kwargs)
        nodes.append(node)
        return node

    # Helper tile working set estimate (per-core tile across 48 AIV / 24 AIC)
    tok_per_aiv = max(1, (t_tokens + hw.num_aiv - 1) // hw.num_aiv)
    tok_per_aic = max(1, (t_tokens + hw.num_aic - 1) // hw.num_aic)
    row_bf16_tile = min(tok_per_aiv, 4) * h * bf16_b

    # --- Attention Pre-Stage (receives cross-layer wrap edge from Layer[L-1].Tail!) ---
    add_node(
        name="residual_add_1",
        stage="attn_pre",
        unit="AIV",
        is_barrier=False,
        keep_out_in_dram=True,
        weight_bytes=0,
        in_act_bytes=t_tokens * h * bf16_b,
        extra_read_bytes=t_tokens * h * bf16_b,  # skip residual read
        out_act_bytes=t_tokens * h * bf16_b,
        vec_flops=float(t_tokens * h),
        vec_dtype="bf16",
        k_tile=max(1, tok_per_aiv),
        sram_tile_bytes=3 * row_bf16_tile,
        sram_kind="UB",
    )
    add_node(
        name="input_rmsnorm",
        stage="attn_pre",
        unit="AIV",
        is_barrier=False,
        weight_bytes=h * bf16_b,
        in_act_bytes=t_tokens * h * bf16_b,
        out_act_bytes=t_tokens * h * bf16_b,
        vec_flops=float(5 * t_tokens * h),
        vec_dtype="fp32",
        k_tile=max(1, tok_per_aiv),
        sram_tile_bytes=3 * row_bf16_tile,
        sram_kind="UB",
    )
    if precision.attn_act_bits == 8:
        add_node(
            name="attn_in_dyn_quant",
            stage="attn_pre",
            unit="AIV",
            is_barrier=False,
            weight_bytes=0,
            in_act_bytes=t_tokens * h * bf16_b,
            out_act_bytes=t_tokens * h * attn_a_b + t_tokens * 4,
            vec_flops=float(4 * t_tokens * h),
            vec_dtype="fp32",
            k_tile=max(1, tok_per_aiv),
            sram_tile_bytes=2 * row_bf16_tile,
            sram_kind="UB",
            notes="Injected by L1->L0 coupling",
        )
    qkv_out_dim = q_dim + 2 * kv_dim
    add_node(
        name="qkv_proj",
        stage="attn_pre",
        unit="AIC",
        is_barrier=False,
        is_gemm=True,
        weight_bytes=int(h * qkv_out_dim * attn_w_b),
        in_act_bytes=t_tokens * h * attn_a_b,
        out_act_bytes=t_tokens * qkv_out_dim * bf16_b,
        cube_flops=float(2 * t_tokens * h * qkv_out_dim),
        cube_dtype="int8" if precision.attn_weight_bits == 8 else "bf16",
        k_tile=max(2, qkv_out_dim // 128),
        sram_tile_bytes=128 * 128 * 2 + min(tok_per_aic, 16) * 128 * 2,
        sram_kind="L1",
    )
    add_node(
        name="qk_norm",
        stage="attn_pre",
        unit="AIV",
        is_barrier=False,
        weight_bytes=2 * model.head_dim * bf16_b,
        in_act_bytes=t_tokens * (q_dim + kv_dim) * bf16_b,
        out_act_bytes=t_tokens * (q_dim + kv_dim) * bf16_b,
        vec_flops=float(5 * t_tokens * (q_dim + kv_dim)),
        vec_dtype="fp32",
        k_tile=max(2, tok_per_aiv),
        sram_tile_bytes=min(tok_per_aiv, 4) * (q_dim + kv_dim) * bf16_b,
        sram_kind="UB",
    )
    add_node(
        name="rope",
        stage="attn_pre",
        unit="AIV",
        is_barrier=False,
        weight_bytes=0,
        in_act_bytes=t_tokens * (q_dim + kv_dim) * bf16_b,
        extra_read_bytes=t_tokens * model.head_dim * 2 * bf16_b,  # cos/sin
        out_act_bytes=t_tokens * (q_dim + kv_dim) * bf16_b,
        vec_flops=float(6 * t_tokens * (q_dim + kv_dim)),
        vec_dtype="fp32",
        k_tile=max(2, tok_per_aiv),
        sram_tile_bytes=min(tok_per_aiv, 4) * (q_dim + kv_dim) * bf16_b,
        sram_kind="UB",
    )
    add_node(
        name="kv_scatter",
        stage="attn_pre",
        unit="AIV",
        is_barrier=False,
        weight_bytes=0,
        in_act_bytes=t_tokens * (2 * kv_dim) * bf16_b,
        out_act_bytes=int(t_tokens * (2 * kv_dim) * kv_b),
        vec_flops=float(t_tokens * 2 * kv_dim),
        vec_dtype="bf16",
        k_tile=max(1, tok_per_aiv),
        sram_tile_bytes=min(tok_per_aiv, 4) * (2 * kv_dim) * bf16_b,
        sram_kind="UB",
    )

    # --- Hard Barrier 1: Attention (PagedAttention / FlashAttention) ---
    kv_read_bytes = int(batch_local * seq_len * 2 * kv_dim * kv_b)
    attn_cube_flops = float(
        4 * batch_local * (1 if phase == "decode" else seq_len) * seq_len * q_dim
    )
    attn_vec_flops = float(
        6 * batch_local * (model.num_q_heads // tp) * (1 if phase == "decode" else seq_len) * seq_len
    )
    add_node(
        name="attention",
        stage="attn",
        unit="ATTN_BARRIER",
        is_barrier=True,
        weight_bytes=0,
        in_act_bytes=t_tokens * q_dim * bf16_b,
        extra_read_bytes=kv_read_bytes,
        out_act_bytes=t_tokens * q_dim * bf16_b,
        cube_flops=attn_cube_flops,
        vec_flops=attn_vec_flops,
        cube_dtype="bf16",
        vec_dtype="fp32",
        k_tile=max(2, seq_len // 128),
        sram_tile_bytes=128 * 128 * 2,
        sram_kind="L1",
        notes="Hard barrier: global softmax over S_kv + Paged KV read",
    )

    # --- Attention Post-Stage ---
    if precision.attn_act_bits == 8:
        add_node(
            name="o_in_dyn_quant",
            stage="attn_post",
            unit="AIV",
            is_barrier=False,
            weight_bytes=0,
            in_act_bytes=t_tokens * q_dim * bf16_b,
            out_act_bytes=t_tokens * q_dim * attn_a_b + t_tokens * 4,
            vec_flops=float(4 * t_tokens * q_dim),
            vec_dtype="fp32",
            k_tile=max(1, tok_per_aiv),
            sram_tile_bytes=2 * min(tok_per_aiv, 4) * q_dim * bf16_b,
            sram_kind="UB",
            notes="Injected by L1->L0 coupling",
        )
    add_node(
        name="o_proj",
        stage="attn_post",
        unit="AIC",
        is_barrier=False,
        is_gemm=True,
        weight_bytes=int(q_dim * h * attn_w_b),
        in_act_bytes=t_tokens * q_dim * attn_a_b,
        out_act_bytes=t_tokens * h * bf16_b,
        cube_flops=float(2 * t_tokens * q_dim * h),
        cube_dtype="int8" if precision.attn_weight_bits == 8 else "bf16",
        k_tile=max(2, h // 128),
        sram_tile_bytes=128 * 128 * 2 + min(tok_per_aic, 16) * 128 * 2,
        sram_kind="L1",
    )
    if tp > 1:
        add_node(
            name="attn_tp_allreduce",
            stage="comm",
            unit="COMM",
            is_barrier=True,
            weight_bytes=0,
            in_act_bytes=t_tokens * h * bf16_b,
            out_act_bytes=t_tokens * h * bf16_b,
            comm_bytes=t_tokens * h * bf16_b,
            comm_collective="allreduce",
            notes=f"Hard barrier: TP={tp} AllReduce",
        )
    add_node(
        name="residual_add_2",
        stage="attn_post",
        unit="AIV",
        is_barrier=False,
        keep_out_in_dram=True,
        weight_bytes=0,
        in_act_bytes=t_tokens * h * bf16_b,
        extra_read_bytes=t_tokens * h * bf16_b,
        out_act_bytes=t_tokens * h * bf16_b,
        vec_flops=float(t_tokens * h),
        vec_dtype="bf16",
        k_tile=max(1, tok_per_aiv),
        sram_tile_bytes=3 * row_bf16_tile,
        sram_kind="UB",
    )
    add_node(
        name="post_attn_rmsnorm",
        stage="attn_post",
        unit="AIV",
        is_barrier=False,
        weight_bytes=h * bf16_b,
        in_act_bytes=t_tokens * h * bf16_b,
        out_act_bytes=t_tokens * h * bf16_b,
        vec_flops=float(5 * t_tokens * h),
        vec_dtype="fp32",
        k_tile=max(1, tok_per_aiv),
        sram_tile_bytes=3 * row_bf16_tile,
        sram_kind="UB",
    )

    # --- MoE or Dense FFN Stage ---
    if model.is_moe:
        k_exp = model.num_experts_per_tok
        inter_local = model.moe_intermediate_size // tp
        e_active = expected_active_experts(
            model.num_experts, k_exp, t_tokens, skew_ratio=model.moe_routing_skew_ratio
        ) / ep
        p_pairs = t_tokens * k_exp

        add_node(
            name="router_gate",
            stage="moe",
            unit="AIC",
            is_barrier=False,
            is_gemm=True,
            weight_bytes=h * model.num_experts * bf16_b,
            in_act_bytes=t_tokens * h * bf16_b,
            out_act_bytes=t_tokens * model.num_experts * bf16_b,
            cube_flops=float(2 * t_tokens * h * model.num_experts),
            cube_dtype="bf16",
            k_tile=max(1, model.num_experts // 64),
            sram_tile_bytes=min(tok_per_aic, 16) * model.num_experts * bf16_b + 64 * 64 * 2,
            sram_kind="L1",
        )
        add_node(
            name="topk_softmax_route_barrier",
            stage="moe",
            unit="MOE_ROUTE_BARRIER",
            is_barrier=True,
            weight_bytes=0,
            in_act_bytes=t_tokens * model.num_experts * bf16_b,
            out_act_bytes=p_pairs * 8,  # topk weights + expert indices
            vec_flops=float(12 * t_tokens * model.num_experts),
            vec_dtype="fp32",
            k_tile=max(1, tok_per_aiv),
            sram_tile_bytes=min(tok_per_aiv, 4) * model.num_experts * 4,
            sram_kind="UB",
            notes="Hard barrier: MoE dynamic routing / expert token grouping",
        )
        if precision.moe_act_bits == 8:
            add_node(
                name="moe_in_dyn_quant",
                stage="moe",
                unit="AIV",
                is_barrier=False,
                weight_bytes=0,
                in_act_bytes=t_tokens * h * bf16_b,
                out_act_bytes=t_tokens * h * moe_a_b + t_tokens * 4,
                vec_flops=float(4 * t_tokens * h),
                vec_dtype="fp32",
                k_tile=max(1, tok_per_aiv),
                sram_tile_bytes=2 * row_bf16_tile,
                sram_kind="UB",
                notes="Injected by L1->L0 coupling",
            )
        add_node(
            name="moe_gate_up_proj",
            stage="moe",
            unit="AIC",
            is_barrier=False,
            is_gemm=True,
            weight_bytes=int(e_active * h * (2 * inter_local) * moe_w_b),
            in_act_bytes=p_pairs * h * moe_a_b,
            out_act_bytes=p_pairs * (2 * inter_local) * (4 if precision.moe_weight_bits == 8 else bf16_b),
            cube_flops=float(2 * p_pairs * h * (2 * inter_local)),
            cube_dtype="int8" if precision.moe_weight_bits <= 8 else "bf16",
            k_tile=max(4, int(e_active)),
            sram_tile_bytes=128 * 128 * 2 + 16 * 128 * 2,
            sram_kind="L1",
            notes=f"Active unique experts={e_active:.1f}/{model.num_experts}",
        )
        if precision.moe_weight_bits <= 8:
            add_node(
                name="moe_dequant_gate_up",
                stage="moe",
                unit="AIV",
                is_barrier=False,
                weight_bytes=int(e_active * 2 * inter_local * 4),
                in_act_bytes=p_pairs * (2 * inter_local) * 4,
                out_act_bytes=p_pairs * (2 * inter_local) * bf16_b,
                vec_flops=float(2 * p_pairs * (2 * inter_local)),
                vec_dtype="fp32",
                k_tile=max(2, p_pairs // hw.num_aiv + 1),
                sram_tile_bytes=4 * (2 * inter_local) * 4,
                sram_kind="UB",
                notes="Injected by L1->L0 coupling",
            )
        add_node(
            name="moe_swiglu",
            stage="moe",
            unit="AIV",
            is_barrier=False,
            weight_bytes=0,
            in_act_bytes=p_pairs * (2 * inter_local) * bf16_b,
            out_act_bytes=p_pairs * inter_local * bf16_b,
            vec_flops=float(6 * p_pairs * inter_local),
            vec_dtype="fp32",
            k_tile=max(2, p_pairs // hw.num_aiv + 1),
            sram_tile_bytes=3 * (2 * inter_local) * bf16_b,
            sram_kind="UB",
        )
        if precision.moe_act_bits == 8:
            add_node(
                name="moe_mid_dyn_quant",
                stage="moe",
                unit="AIV",
                is_barrier=False,
                weight_bytes=0,
                in_act_bytes=p_pairs * inter_local * bf16_b,
                out_act_bytes=p_pairs * inter_local * moe_a_b + p_pairs * 4,
                vec_flops=float(4 * p_pairs * inter_local),
                vec_dtype="fp32",
                k_tile=max(2, p_pairs // hw.num_aiv + 1),
                sram_tile_bytes=2 * inter_local * 4,
                sram_kind="UB",
                notes="Injected by L1->L0 coupling",
            )
        add_node(
            name="moe_down_proj",
            stage="moe",
            unit="AIC",
            is_barrier=False,
            is_gemm=True,
            weight_bytes=int(e_active * inter_local * h * moe_w_b),
            in_act_bytes=p_pairs * inter_local * moe_a_b,
            out_act_bytes=p_pairs * h * (4 if precision.moe_weight_bits <= 8 else bf16_b),
            cube_flops=float(2 * p_pairs * inter_local * h),
            cube_dtype="int8" if precision.moe_weight_bits <= 8 else "bf16",
            k_tile=max(4, int(e_active)),
            sram_tile_bytes=128 * 128 * 2 + 16 * 128 * 2,
            sram_kind="L1",
        )
        if precision.moe_weight_bits <= 8:
            add_node(
                name="moe_dequant_down",
                stage="moe",
                unit="AIV",
                is_barrier=False,
                weight_bytes=int(e_active * h * 4),
                in_act_bytes=p_pairs * h * 4,
                out_act_bytes=p_pairs * h * bf16_b,
                vec_flops=float(2 * p_pairs * h),
                vec_dtype="fp32",
                k_tile=max(2, p_pairs // hw.num_aiv + 1),
                sram_tile_bytes=3 * h * 4,
                sram_kind="UB",
                notes="Injected by L1->L0 coupling",
            )
        add_node(
            name="moe_weighted_sum",
            stage="moe",
            unit="AIV",
            is_barrier=False,
            blocks_upstream_gemm_fuse=True,
            weight_bytes=0,
            in_act_bytes=p_pairs * h * bf16_b,
            extra_read_bytes=p_pairs * 4,
            out_act_bytes=t_tokens * h * bf16_b,
            vec_flops=float(2 * p_pairs * h),
            vec_dtype="fp32",
            k_tile=max(1, tok_per_aiv),
            sram_tile_bytes=3 * row_bf16_tile,
            sram_kind="UB",
        )
        if tp > 1:
            add_node(
                name="moe_tp_allreduce",
                stage="comm",
                unit="COMM",
                is_barrier=True,
                weight_bytes=0,
                in_act_bytes=t_tokens * h * bf16_b,
                out_act_bytes=t_tokens * h * bf16_b,
                comm_bytes=t_tokens * h * bf16_b,
                comm_collective="allreduce",
                notes=f"Hard barrier: TP={tp} AllReduce",
            )
    else:
        inter_local = model.dense_intermediate_size // tp
        if precision.moe_act_bits == 8:
            add_node(
                name="ffn_in_dyn_quant",
                stage="ffn",
                unit="AIV",
                is_barrier=False,
                weight_bytes=0,
                in_act_bytes=t_tokens * h * bf16_b,
                out_act_bytes=t_tokens * h * moe_a_b + t_tokens * 4,
                vec_flops=float(4 * t_tokens * h),
                vec_dtype="fp32",
                k_tile=max(1, tok_per_aiv),
                sram_tile_bytes=2 * row_bf16_tile,
                sram_kind="UB",
            )
        add_node(
            name="ffn_gate_up_proj",
            stage="ffn",
            unit="AIC",
            is_barrier=False,
            is_gemm=True,
            weight_bytes=int(h * 2 * inter_local * moe_w_b),
            in_act_bytes=t_tokens * h * moe_a_b,
            out_act_bytes=t_tokens * 2 * inter_local * (4 if precision.moe_weight_bits <= 8 else bf16_b),
            cube_flops=float(2 * t_tokens * h * 2 * inter_local),
            cube_dtype="int8" if precision.moe_weight_bits <= 8 else "bf16",
            k_tile=max(4, (2 * inter_local) // 128),
            sram_tile_bytes=128 * 128 * 2 + 16 * 128 * 2,
            sram_kind="L1",
        )
        if precision.moe_weight_bits <= 8:
            add_node(
                name="ffn_dequant_gate_up",
                stage="ffn",
                unit="AIV",
                is_barrier=False,
                weight_bytes=2 * inter_local * 4,
                in_act_bytes=t_tokens * 2 * inter_local * 4,
                out_act_bytes=t_tokens * 2 * inter_local * bf16_b,
                vec_flops=float(2 * t_tokens * 2 * inter_local),
                vec_dtype="fp32",
                k_tile=max(2, tok_per_aiv),
                sram_tile_bytes=4 * 1024 * 4,
                sram_kind="UB",
            )
        add_node(
            name="ffn_swiglu",
            stage="ffn",
            unit="AIV",
            is_barrier=False,
            weight_bytes=0,
            in_act_bytes=t_tokens * 2 * inter_local * bf16_b,
            out_act_bytes=t_tokens * inter_local * bf16_b,
            vec_flops=float(6 * t_tokens * inter_local),
            vec_dtype="fp32",
            k_tile=max(2, tok_per_aiv),
            sram_tile_bytes=3 * 1024 * 2,
            sram_kind="UB",
        )
        if precision.moe_act_bits == 8:
            add_node(
                name="ffn_mid_dyn_quant",
                stage="ffn",
                unit="AIV",
                is_barrier=False,
                weight_bytes=0,
                in_act_bytes=t_tokens * inter_local * bf16_b,
                out_act_bytes=t_tokens * inter_local * moe_a_b + t_tokens * 4,
                vec_flops=float(4 * t_tokens * inter_local),
                vec_dtype="fp32",
                k_tile=max(2, tok_per_aiv),
                sram_tile_bytes=2 * 1024 * 4,
                sram_kind="UB",
            )
        add_node(
            name="ffn_down_proj",
            stage="ffn",
            unit="AIC",
            is_barrier=False,
            is_gemm=True,
            weight_bytes=int(inter_local * h * moe_w_b),
            in_act_bytes=t_tokens * inter_local * moe_a_b,
            out_act_bytes=t_tokens * h * (4 if precision.moe_weight_bits <= 8 else bf16_b),
            cube_flops=float(2 * t_tokens * inter_local * h),
            cube_dtype="int8" if precision.moe_weight_bits <= 8 else "bf16",
            k_tile=max(4, h // 128),
            sram_tile_bytes=128 * 128 * 2 + 16 * 128 * 2,
            sram_kind="L1",
        )
        if precision.moe_weight_bits <= 8:
            add_node(
                name="ffn_dequant_down",
                stage="ffn",
                unit="AIV",
                is_barrier=False,
                weight_bytes=h * 4,
                in_act_bytes=t_tokens * h * 4,
                out_act_bytes=t_tokens * h * bf16_b,
                vec_flops=float(2 * t_tokens * h),
                vec_dtype="fp32",
                k_tile=max(2, tok_per_aiv),
                sram_tile_bytes=3 * row_bf16_tile,
                sram_kind="UB",
            )
        if tp > 1:
            add_node(
                name="ffn_tp_allreduce",
                stage="comm",
                unit="COMM",
                is_barrier=True,
                weight_bytes=0,
                in_act_bytes=t_tokens * h * bf16_b,
                out_act_bytes=t_tokens * h * bf16_b,
                comm_bytes=t_tokens * h * bf16_b,
                comm_collective="allreduce",
                notes=f"Hard barrier: TP={tp} AllReduce",
            )

    # Wire sequential edges + Periodic Ring wrap-around edge (Layer[L].Tail -> Layer[L+1].Head)
    n = len(nodes)
    for i in range(n - 1):
        nodes[i].successors.append(i + 1)
        nodes[i + 1].predecessors.append(i)
    nodes[n - 1].successors.append(0)
    nodes[n - 1].is_wrap_edge_out = True
    nodes[0].predecessors.append(n - 1)

    # Compute unfused L0.1/L0.2 baseline metrics
    evals = [evaluate_op_node(op, hw, tp=tp, comm_link=parallel.intra_group_worst_link) for op in nodes]
    layer_dram_unfused = sum(e["dram_bytes"] for e in evals)
    layer_t_serial_us = sum(e["t_op_us"] for e in evals)
    layer_t_comm_us = sum(e["t_comm_us"] for e in evals)
    layer_t_pipe_us = (
        max(
            sum(e["t_mem_us"] for e in evals),
            sum(e["t_cube_us"] for e in evals),
            sum(e["t_vec_us"] for e in evals),
        )
        + layer_t_comm_us
    )
    peak_act_unfused = max(op.in_act_bytes + op.out_act_bytes for op in nodes)

    summary = {
        "phase": phase,
        "batch_local": batch_local,
        "seq_len": seq_len,
        "num_ops_per_layer": n,
        "num_layers": model.num_layers,
        "periodic_wrap_edge": f"{nodes[-1].name} -> {nodes[0].name}",
        "layer_dram_bytes_unfused": layer_dram_unfused,
        "full_model_dram_gb_unfused": round(
            (layer_dram_unfused * model.num_layers) / (1024**3), 4
        ),
        "peak_act_bytes_unfused": peak_act_unfused,
        "layer_t_sol_serial_us": round(layer_t_serial_us, 2),
        "layer_t_sol_pipe_us": round(layer_t_pipe_us, 2),
        "layer_t_comm_us": round(layer_t_comm_us, 2),
        "full_model_t_sol_serial_ms": round((layer_t_serial_us * model.num_layers) / 1e3, 3),
        "full_model_t_sol_pipe_ms": round((layer_t_pipe_us * model.num_layers) / 1e3, 3),
        "op_timings": evals,
    }
    return nodes, summary


def run_s1_s2_planning(
    run_dir: str | Path,
    precision_name: str = "w8a8",
    batch_local: int = 16,
    seq_len: int = 1280,
    max_seq_len: int = 4096,
    phase: str = "decode",
    force_tp: Optional[int] = None,
    force_dp: Optional[int] = None,
    force_pp: Optional[int] = None,
    force_ep: Optional[int] = None,
    use_real_weights: bool = True,
    quant_precheck_cossim: float = 0.996,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Execute S1 (L5.1) + S2 (L1 <-> L0) and emit `01_parallel_plan.json` & `02_precision_dag.json`."""
    rdir = Path(run_dir)
    prof = load_json(rdir / "00_hw_profile.json")
    hw = HardwareSpec(**prof["hardware"])
    topo = TopologyInfo(**prof["topology"])
    model = ModelSpec(**prof["model"])

    if precision_name not in PRECISION_PRESETS:
        raise ValueError(
            f"Unknown precision preset '{precision_name}'. Choices: {sorted(PRECISION_PRESETS)}"
        )
    precision = PrecisionSpec(**to_dict(PRECISION_PRESETS[precision_name]))
    precision.use_real_weights = use_real_weights

    parallel = plan_parallelism_s1(
        hw=hw,
        topo=topo,
        model=model,
        precision=precision,
        target_batch_local=batch_local,
        target_max_seq_len=max_seq_len,
        force_tp=force_tp,
        force_dp=force_dp,
        force_pp=force_pp,
        force_ep=force_ep,
    )
    cliffs = check_vendor_quant_shape_cliffs(model, precision, parallel.tp)
    nodes, dag_summary = build_precision_ring_dag_s2(
        model=model,
        precision=precision,
        parallel=parallel,
        hw=hw,
        batch_local=batch_local,
        seq_len=seq_len,
        phase=phase,
    )

    p1 = {
        "schema_version": "1.0",
        "node": "S1",
        "parallel_plan": to_dict(parallel),
    }
    p2 = {
        "schema_version": "1.0",
        "node": "S2",
        "precision": to_dict(precision),
        "vendor_shape_cliffs": cliffs,
        "quant_precheck": {
            "cossim": quant_precheck_cossim if precision.attn_weight_bits < 16 or precision.moe_weight_bits < 16 else 1.0,
            "use_real_weights": precision.use_real_weights,
        },
        "dag_summary": dag_summary,
        "ring_dag_nodes": [to_dict(n) for n in nodes],
    }
    save_json(rdir / "01_parallel_plan.json", p1)
    save_json(rdir / "02_precision_dag.json", p2)
    return p1, p2
