"""L3 Periodic Ring DAG Exhaustive Fusion & HBM Traffic/Capacity Searcher."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from hw_opt_framework.l0_modeler import compute_op_timing, evaluate_op_node
from hw_opt_framework.schemas import (
    FusedSubgraphSpec,
    HardwareSpec,
    ModelSpec,
    OpNode,
    ParallelPlan,
    load_json,
    save_json,
    to_dict,
)


def segment_periodic_ring(nodes: List[OpNode]) -> List[Tuple[List[int], bool]]:
    """Split the Periodic Ring DAG (0..N-1 with wrap edge N-1 -> 0) at hard barriers.

    Returns a list of `(op_id_chain, crosses_layer_boundary)` tuples:
      - Each barrier is emitted as a singleton `([barrier_id], False)`.
      - Non-barrier chains wrap across `Layer[L].Tail -> Layer[L+1].Head` whenever the tail
        itself is NOT a hard barrier (e.g., TP=1 where `moe_weighted_sum` connects directly
        to `next_residual_add_1`).
    """
    n = len(nodes)
    barriers = [i for i, op in enumerate(nodes) if op.is_barrier]
    if not barriers:
        return [(list(range(n)), True)]

    segments: List[Tuple[List[int], bool]] = []
    num_b = len(barriers)
    for k in range(num_b):
        b_cur = barriers[k]
        b_next = barriers[(k + 1) % num_b]
        segments.append(([b_cur], False))

        chain: List[int] = []
        idx = (b_cur + 1) % n
        crossed_wrap = False
        while idx != b_next:
            if chain and idx == 0:
                crossed_wrap = True
            chain.append(idx)
            idx = (idx + 1) % n
        if chain:
            # Also detect wrap when chain starts at tail and continues to 0
            if not crossed_wrap and len(chain) >= 2:
                for p in range(len(chain) - 1):
                    if nodes[chain[p]].is_wrap_edge_out and chain[p + 1] == 0:
                        crossed_wrap = True
                        break
            segments.append((chain, crossed_wrap))
    return segments


def is_convex_subgraph(sub_ids: List[int], nodes: List[OpNode]) -> bool:
    """Verify convexity on the 2-layer unrolled DAG (Layer L: 0..N-1 -> Layer L+1: N..2N-1).

    Unrolling across 2 layers distinguishes `Layer[L].Tail` from `Layer[L+1].Head`, so a
    cross-layer boundary fusion (`moe_weighted_sum -> next_residual_add_1 -> ...`) is strictly
    convex while any genuine skip-connection cycle within a layer is still rejected.
    """
    if len(sub_ids) <= 1:
        return True
    n = len(nodes)

    # Map sub_ids onto unrolled 2-layer indices: after crossing the wrap edge (tail -> 0),
    # subsequent nodes belong to Layer L+1 (+n offset).
    unrolled_ids: List[int] = []
    offset = 0
    for idx, op_id in enumerate(sub_ids):
        if idx > 0 and nodes[sub_ids[idx - 1]].is_wrap_edge_out and op_id == 0:
            offset = n
        unrolled_ids.append(op_id + offset)

    sub_set = set(unrolled_ids)

    def unrolled_successors(u_unrolled: int) -> List[int]:
        layer = u_unrolled // n
        base = u_unrolled % n
        out = []
        for v in nodes[base].successors:
            if nodes[base].is_wrap_edge_out and v == 0:
                if layer == 0:
                    out.append(n + v)  # Layer L tail -> Layer L+1 head
            else:
                out.append(layer * n + v)
        return out

    external_starts = []
    for u in unrolled_ids:
        for v in unrolled_successors(u):
            if v not in sub_set:
                external_starts.append(v)

    visited = set(external_starts)
    q = deque(external_starts)
    while q:
        cur = q.popleft()
        for nxt in unrolled_successors(cur):
            if nxt in sub_set:
                return False
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return True


def _check_and_cost_subgraph(
    sub_ids: List[int],
    nodes: List[OpNode],
    hw: HardwareSpec,
    tp: int,
    comm_link: str,
    allow_cv_mix_epilogue: bool = True,
    allow_aiv_prologue_into_gemm: bool = False,
) -> Optional[FusedSubgraphSpec]:
    """Prune an illegal fused subgraph under L0.2 SRAM & hardware rules, else compute exact L0 cost."""
    ops = [nodes[i] for i in sub_ids]
    k = len(ops)

    # Singleton is always legal
    if k == 1:
        op = ops[0]
        ev = evaluate_op_node(op, hw, tp=tp, comm_link=comm_link)
        q_dram = int(ev["dram_bytes"])
        peak_act = op.in_act_bytes + op.out_act_bytes
        return FusedSubgraphSpec(
            group_id=-1,
            op_ids=list(sub_ids),
            op_names=[op.name],
            crosses_layer_boundary=False,
            unit=op.unit,
            sram_kind=op.sram_kind,
            n_buf=op.n_buf,
            sram_working_set_bytes=op.n_buf * op.sram_tile_bytes,
            dram_bytes_unfused=q_dram,
            dram_bytes_fused=q_dram,
            dram_saved_bytes=0,
            peak_act_bytes_unfused=peak_act,
            peak_act_bytes_fused=peak_act,
            t_op_us=round(float(ev["t_op_us"]), 3),
            t_mem_us=round(float(ev["t_mem_us"]), 3),
            t_cube_us=round(float(ev["t_cube_us"]), 3),
            t_vec_us=round(float(ev["t_vec_us"]), 3),
            dominant_bound=str(ev["dominant_bound"]),
        )

    # Hard barrier cannot be merged
    if any(op.is_barrier for op in ops):
        return None

    # Convexity check
    if not is_convex_subgraph(sub_ids, nodes):
        return None

    # Physical GEMM & AIC/AIV rules
    gemm_positions = [idx for idx, op in enumerate(ops) if op.is_gemm]
    if len(gemm_positions) >= 2:
        # Persistent multi-GEMM mega-kernel allowed ONLY if combined weights fit in L1/SRAM
        total_w = sum(op.weight_bytes for op in ops)
        if total_w > int(hw.sram_usable_fraction * hw.l1_bytes):
            return None

    if len(gemm_positions) == 1:
        gpos = gemm_positions[0]
        if not allow_cv_mix_epilogue:
            return None
        # Prologue AIV before GEMM (e.g. RMSNorm/DynQuant -> QKV) requires full-row sync across N-tiles
        if gpos > 0 and not allow_aiv_prologue_into_gemm:
            return None
        # Epilogue ops that require cross-expert reduction across AIC cores cannot fuse into GEMM directly
        if any(ops[idx].blocks_upstream_gemm_fuse for idx in range(gpos + 1, k)):
            return None

    # Determine hardware unit & two-level SRAM capacity check (L0.2: DRAM <-> UB / L1)
    has_aic = any(op.unit in ("AIC", "CV_MIX") for op in ops)
    has_aiv = any(op.unit in ("AIV", "CV_MIX") for op in ops)
    if has_aic and has_aiv:
        unit = "CV_MIX"
        sram_kind = "L1"
        l1_cap = int(hw.sram_usable_fraction * hw.l1_bytes)
        ub_cap = int(hw.sram_usable_fraction * hw.ub_bytes)
        aiv_ops = [op for op in ops if op.unit == "AIV"]
        aic_ops = [op for op in ops if op.unit == "AIC"]
        n_buf = 2
        # Check BOTH L1 working set (AIC + handoff) AND UB working set (AIV epilogue)
        aic_tile = max(op.sram_tile_bytes for op in aic_ops)
        aiv_tile = max(op.sram_tile_bytes for op in aiv_ops) + 4096 * max(0, len(aiv_ops) - 1)
        if n_buf * aic_tile > l1_cap or n_buf * aiv_tile > ub_cap:
            return None
        working_set = n_buf * (aic_tile + aiv_tile)
    elif has_aic:
        unit = "AIC"
        sram_kind = "L1"
        n_buf = 2
        working_set = n_buf * max(op.sram_tile_bytes for op in ops)
        if working_set > int(hw.sram_usable_fraction * hw.l1_bytes):
            return None
    else:
        unit = "AIV"
        sram_kind = "UB"
        n_buf = 2
        # Pure AIV chain reuses ping-pong tile buffer plus small extra register/UB pressure per stage
        base_tile = max(op.sram_tile_bytes for op in ops)
        extra_stage_pressure = int(0.15 * base_tile * (k - 1))
        working_set = n_buf * (base_tile + extra_stage_pressure)
        if working_set > int(hw.sram_usable_fraction * hw.ub_bytes):
            return None

    # Compute exact DRAM traffic before vs after fusion
    dram_unfused = sum(
        op.weight_bytes + op.in_act_bytes + op.out_act_bytes + op.extra_read_bytes for op in ops
    )
    dram_saved = 0
    for idx in range(k - 1):
        u_op = ops[idx]
        v_op = ops[idx + 1]
        handoff = min(u_op.out_act_bytes, v_op.in_act_bytes)
        if u_op.keep_out_in_dram:
            # Output still written once to DRAM for skip connection; eliminates consumer's DRAM read!
            dram_saved += handoff
        else:
            # Eliminates BOTH producer DRAM write AND consumer DRAM read!
            dram_saved += 2 * handoff

    dram_fused = max(0, dram_unfused - dram_saved)

    # Peak activation memory before vs after fusion
    peak_act_unfused = max(op.in_act_bytes + op.out_act_bytes for op in ops)
    # Boundary tensors + any internal skip-connection outputs that stay live in DRAM
    kept_internal = sum(op.out_act_bytes for op in ops[:-1] if op.keep_out_in_dram)
    peak_act_fused = ops[0].in_act_bytes + ops[-1].out_act_bytes + kept_internal

    # Unified L0.1 3-stage intra-op tile pipeline timing for the fused kernel
    total_cube_flops = sum(op.cube_flops for op in ops)
    total_vec_flops = sum(op.vec_flops for op in ops)
    k_tile = max(op.k_tile for op in ops)
    cube_dtype = next((op.cube_dtype for op in ops if op.cube_flops > 0), "bf16")
    vec_dtype = "fp32" if any(op.vec_dtype == "fp32" for op in ops if op.vec_flops > 0) else "bf16"

    t_op, t_mem, t_cube, t_vec, bound = compute_op_timing(
        q_dram_bytes=dram_fused,
        cube_flops=total_cube_flops,
        vec_flops=total_vec_flops,
        k_tile=k_tile,
        hw=hw,
        cube_dtype=cube_dtype,
        vec_dtype=vec_dtype,
    )

    crosses_layer = any(
        nodes[sub_ids[idx]].is_wrap_edge_out and sub_ids[idx + 1] == 0 for idx in range(k - 1)
    )

    return FusedSubgraphSpec(
        group_id=-1,
        op_ids=list(sub_ids),
        op_names=[op.name for op in ops],
        crosses_layer_boundary=crosses_layer,
        unit=unit,
        sram_kind=sram_kind,
        n_buf=n_buf,
        sram_working_set_bytes=working_set,
        dram_bytes_unfused=dram_unfused,
        dram_bytes_fused=dram_fused,
        dram_saved_bytes=dram_saved,
        peak_act_bytes_unfused=peak_act_unfused,
        peak_act_bytes_fused=peak_act_fused,
        t_op_us=round(t_op, 3),
        t_mem_us=round(t_mem, 3),
        t_cube_us=round(t_cube, 3),
        t_vec_us=round(t_vec, 3),
        dominant_bound=bound,
    )


def search_periodic_ring_fusion(
    nodes: List[OpNode],
    hw: HardwareSpec,
    tp: int = 1,
    comm_link: str = "HCCS",
    num_layers: int = 48,
    max_group_len: int = 6,
    allow_cv_mix_epilogue: bool = True,
    allow_aiv_prologue_into_gemm: bool = False,
) -> Dict[str, object]:
    """L3 exact DP solver over the Periodic Ring DAG.

    Enumerates all SRAM/convexity-legal candidate subgraphs inside each barrier-separated
    segment (including the Layer[L].Tail -> Layer[L+1].Head cross-layer wrap segment), then
    runs exact Dynamic Programming to find the globally optimal partition minimizing:
        (total DRAM bytes, total L0.1 fused latency T_op, number of kernel launches).
    """
    segments = segment_periodic_ring(nodes)
    total_raw_candidates = 0
    total_legal_candidates = 0
    segment_reports = []
    optimal_groups: List[FusedSubgraphSpec] = []

    for seg_idx, (chain, seg_crosses_wrap) in enumerate(segments):
        m = len(chain)
        legal_map: Dict[Tuple[int, int], FusedSubgraphSpec] = {}
        seg_raw = 0

        for i in range(m):
            for j in range(i, min(m, i + max_group_len)):
                seg_raw += 1
                sub_ids = chain[i : j + 1]
                cand = _check_and_cost_subgraph(
                    sub_ids=sub_ids,
                    nodes=nodes,
                    hw=hw,
                    tp=tp,
                    comm_link=comm_link,
                    allow_cv_mix_epilogue=allow_cv_mix_epilogue,
                    allow_aiv_prologue_into_gemm=allow_aiv_prologue_into_gemm,
                )
                if cand is not None:
                    legal_map[(i, j)] = cand

        total_raw_candidates += seg_raw
        total_legal_candidates += len(legal_map)

        # Exact DP over chain[0..m-1]
        # Objective tuple (lexicographic): (dram_bytes, t_op_us, num_kernels)
        inf_cost = (10**30, 1e30, 10**9)
        dp_cost: List[Tuple[int, float, int]] = [inf_cost] * (m + 1)
        dp_prev: List[Optional[Tuple[int, FusedSubgraphSpec]]] = [None] * (m + 1)
        dp_cost[0] = (0, 0.0, 0)

        for j in range(1, m + 1):
            for i in range(max(0, j - max_group_len), j):
                cand = legal_map.get((i, j - 1))
                if cand is None or dp_cost[i] == inf_cost:
                    continue
                new_cost = (
                    dp_cost[i][0] + cand.dram_bytes_fused,
                    round(dp_cost[i][1] + cand.t_op_us, 6),
                    dp_cost[i][2] + 1,
                )
                if new_cost < dp_cost[j]:
                    dp_cost[j] = new_cost
                    dp_prev[j] = (i, cand)

        # Reconstruct optimal partition for this segment
        seg_groups: List[FusedSubgraphSpec] = []
        cur = m
        while cur > 0:
            prev_entry = dp_prev[cur]
            assert prev_entry is not None, f"DP failed to cover segment {seg_idx} at pos {cur}"
            prev_i, grp = prev_entry
            seg_groups.append(grp)
            cur = prev_i
        seg_groups.reverse()

        for g in seg_groups:
            g.group_id = len(optimal_groups)
            optimal_groups.append(g)

        segment_reports.append(
            {
                "segment_id": seg_idx,
                "length": m,
                "crosses_layer_boundary": seg_crosses_wrap,
                "op_names": [nodes[i].name for i in chain],
                "raw_subgraphs": seg_raw,
                "legal_pruned_subgraphs": len(legal_map),
                "selected_groups": [g.op_names for g in seg_groups],
            }
        )

    # Aggregate 1-layer and full-model metrics
    layer_dram_unfused = sum(g.dram_bytes_unfused for g in optimal_groups)
    layer_dram_fused = sum(g.dram_bytes_fused for g in optimal_groups)
    layer_dram_saved = layer_dram_unfused - layer_dram_fused
    dram_reduction_pct = (100.0 * layer_dram_saved / max(1, layer_dram_unfused))
    layer_weight_bytes = sum(op.weight_bytes for op in nodes)
    layer_act_dram_unfused = max(1, layer_dram_unfused - layer_weight_bytes)
    act_dram_reduction_pct = 100.0 * layer_dram_saved / layer_act_dram_unfused

    layer_t_unfused_us = sum(
        float(evaluate_op_node(op, hw, tp=tp, comm_link=comm_link)["t_op_us"]) for op in nodes
    )
    layer_t_fused_serial_us = sum(g.t_op_us for g in optimal_groups)
    layer_t_comm_us = sum(g.t_op_us for g in optimal_groups if g.unit == "COMM")
    layer_t_fused_pipe_us = (
        max(
            sum(g.t_mem_us for g in optimal_groups if g.unit != "COMM"),
            sum(g.t_cube_us for g in optimal_groups if g.unit != "COMM"),
            sum(g.t_vec_us for g in optimal_groups if g.unit != "COMM"),
        )
        + layer_t_comm_us
    )

    peak_act_unfused = max(g.peak_act_bytes_unfused for g in optimal_groups)
    peak_act_fused = max(g.peak_act_bytes_fused for g in optimal_groups)

    cross_layer_fusions = [g.op_names for g in optimal_groups if g.crosses_layer_boundary]
    multi_op_fusions = [g.op_names for g in optimal_groups if len(g.op_ids) > 1]

    return {
        "schema_version": "1.0",
        "node": "S3",
        "search_stats": {
            "num_segments": len(segments),
            "raw_candidate_subgraphs": total_raw_candidates,
            "legal_pruned_subgraphs": total_legal_candidates,
            "unfused_kernel_launches_per_layer": len(nodes),
            "fused_kernel_launches_per_layer": len(optimal_groups),
            "launch_reduction_ratio": round(len(nodes) / max(1, len(optimal_groups)), 2),
            "cross_layer_boundary_fusions": cross_layer_fusions,
            "multi_op_fusions": multi_op_fusions,
        },
        "metrics": {
            "layer_dram_bytes_unfused": layer_dram_unfused,
            "layer_dram_bytes_fused_ref": layer_dram_fused,
            "layer_dram_saved_bytes": layer_dram_saved,
            "dram_reduction_pct": round(dram_reduction_pct, 2),
            "activation_dram_reduction_pct": round(act_dram_reduction_pct, 2),
            "full_model_dram_gb_unfused": round(
                (layer_dram_unfused * num_layers) / (1024**3), 4
            ),
            "full_model_dram_gb_fused_ref": round(
                (layer_dram_fused * num_layers) / (1024**3), 4
            ),
            "peak_act_bytes_unfused": peak_act_unfused,
            "peak_act_bytes_fused": peak_act_fused,
            "peak_act_reduction_pct": round(
                100.0 * (peak_act_unfused - peak_act_fused) / max(1, peak_act_unfused), 2
            ),
            "layer_t_unfused_us": round(layer_t_unfused_us, 2),
            "layer_t_fused_serial_us": round(layer_t_fused_serial_us, 2),
            "layer_t_fused_pipe_us": round(layer_t_fused_pipe_us, 2),
            "full_model_t_unfused_ms": round((layer_t_unfused_us * num_layers) / 1e3, 3),
            "full_model_t_fused_serial_ms": round(
                (layer_t_fused_serial_us * num_layers) / 1e3, 3
            ),
            "full_model_t_fused_pipe_ms": round((layer_t_fused_pipe_us * num_layers) / 1e3, 3),
        },
        "segments": segment_reports,
        "selected_fused_subgraphs": [to_dict(g) for g in optimal_groups],
    }


def run_l3_search(
    run_dir: str | Path,
    max_group_len: int = 6,
    allow_cv_mix_epilogue: bool = True,
) -> Dict[str, object]:
    """Execute Node S3 (L3) reading S0/S1/S2 outputs and writing `03_fusion_plan.json`."""
    rdir = Path(run_dir)
    prof = load_json(rdir / "00_hw_profile.json")
    p1 = load_json(rdir / "01_parallel_plan.json")
    p2 = load_json(rdir / "02_precision_dag.json")

    hw = HardwareSpec(**prof["hardware"])
    model = ModelSpec(**prof["model"])
    parallel = ParallelPlan(**p1["parallel_plan"])
    nodes = [OpNode(**n) for n in p2["ring_dag_nodes"]]

    result = search_periodic_ring_fusion(
        nodes=nodes,
        hw=hw,
        tp=parallel.tp,
        comm_link=parallel.intra_group_worst_link,
        num_layers=model.num_layers,
        max_group_len=max_group_len,
        allow_cv_mix_epilogue=allow_cv_mix_epilogue,
    )
    save_json(rdir / "03_fusion_plan.json", result)
    return result
