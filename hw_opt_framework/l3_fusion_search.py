"""L3 Multi-Branch Periodic Ring DAG Order-Ideal Exact Fusion & Latency/HBM Searcher."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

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


def _iter_outgoing_edges(op: OpNode) -> Iterable[Tuple[int, bool]]:
    """Yield `(dst_op_id, is_wrap)` edges from `op` using true tensor hyperedges (with legacy fallback)."""
    if op.produced_tensors:
        seen: Set[Tuple[int, bool]] = set()
        for t in op.produced_tensors:
            for c in t.get("consumers", []):
                edge = (int(c["dst"]), bool(c.get("wrap", False)))
                if edge not in seen:
                    seen.add(edge)
                    yield edge
    else:
        for v in op.successors:
            yield (int(v), bool(op.is_wrap_edge_out and v == 0))


def _unrolled_successors(u_unrolled: int, nodes: List[OpNode]) -> List[int]:
    """Successors on the 2-layer unrolled Periodic Ring DAG (Layer 0: 0..N-1, Layer 1: N..2N-1)."""
    n = len(nodes)
    layer = u_unrolled // n
    base = u_unrolled % n
    if layer > 1:
        return []
    out: List[int] = []
    for dst, is_wrap in _iter_outgoing_edges(nodes[base]):
        if is_wrap:
            if layer == 0:
                out.append(n + dst)
        else:
            out.append(layer * n + dst)
    return out


def _default_unroll_sub_ids(sub_ids: List[int], nodes: List[OpNode]) -> List[int]:
    """Map base op IDs onto 2-layer unrolled IDs when explicit segment unrolling is not provided."""
    n = len(nodes)
    unrolled: List[int] = []
    offset = 0
    for idx, op_id in enumerate(sub_ids):
        if idx > 0 and offset == 0:
            prev_id = sub_ids[idx - 1]
            has_wrap = any(
                dst == op_id and is_wrap for dst, is_wrap in _iter_outgoing_edges(nodes[prev_id])
            )
            if has_wrap or (op_id == 0 and nodes[prev_id].is_wrap_edge_out):
                offset = n
        unrolled.append(op_id + offset)
    return unrolled


def segment_periodic_ring(nodes: List[OpNode]) -> List[Tuple[List[int], bool]]:
    """Split the Periodic Ring DAG (0..N-1 wrapping N-1 -> 0) at hard barriers.

    Returns `(op_id_list, crosses_layer_boundary)` tuples:
      - Each hard barrier is emitted as a singleton `([barrier_id], False)`.
      - Barrier-free regions wrap across `Layer[L].Tail -> Layer[L+1].Head` whenever the
        tail itself is not a hard barrier (e.g. TP=1).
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
            if not crossed_wrap and len(chain) >= 2:
                for p in range(len(chain) - 1):
                    if chain[p + 1] == 0 and any(
                        is_wrap and dst == 0
                        for dst, is_wrap in _iter_outgoing_edges(nodes[chain[p]])
                    ):
                        crossed_wrap = True
                        break
            segments.append((chain, crossed_wrap))
    return segments


def is_convex_subgraph(
    sub_ids: List[int],
    nodes: List[OpNode],
    unrolled_ids: Optional[List[int]] = None,
) -> bool:
    """Verify convexity on the true multi-branch 2-layer unrolled DAG (Layer L -> Layer L+1).

    Rejects any candidate subgraph S for which a directed path leaves S (`u in S -> v not in S`)
    and subsequently re-enters S (`... -> w in S`), which would create a cyclic kernel dependency.
    """
    if len(sub_ids) <= 1:
        return True

    u_ids = list(unrolled_ids) if unrolled_ids is not None else _default_unroll_sub_ids(sub_ids, nodes)
    sub_set = set(u_ids)

    external_starts: List[int] = []
    for u in u_ids:
        for v in _unrolled_successors(u, nodes):
            if v not in sub_set:
                external_starts.append(v)

    visited = set(external_starts)
    q = deque(external_starts)
    while q:
        cur = q.popleft()
        for nxt in _unrolled_successors(cur, nodes):
            if nxt in sub_set:
                return False
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return True


def _reachable_within_subset(start_u: int, sub_set: Set[int], nodes: List[OpNode]) -> Set[int]:
    """Return all nodes inside `sub_set` reachable from `start_u` via directed edges inside `sub_set`."""
    seen: Set[int] = {start_u}
    q = deque([start_u])
    while q:
        cur = q.popleft()
        for nxt in _unrolled_successors(cur, nodes):
            if nxt in sub_set and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return seen


def _is_weakly_connected_bitmask(mask: int, undirected_adj: List[int], m: int) -> bool:
    """Check if non-empty subset `mask` (over 0..m-1) is weakly connected in `undirected_adj`."""
    if mask == 0 or (mask & (mask - 1)) == 0:
        return True
    lsb = mask & -mask
    start_idx = lsb.bit_length() - 1
    visited = lsb
    frontier = lsb
    while frontier:
        cur_lsb = frontier & -frontier
        idx = cur_lsb.bit_length() - 1
        frontier ^= cur_lsb
        nbrs = undirected_adj[idx] & mask & ~visited
        visited |= nbrs
        frontier |= nbrs
    return visited == mask


def _check_and_cost_subgraph(
    sub_ids: List[int],
    nodes: List[OpNode],
    hw: HardwareSpec,
    tp: int,
    comm_link: str,
    allow_cv_mix_epilogue: bool = True,
    allow_aiv_prologue_into_gemm: bool = False,
    unrolled_ids: Optional[List[int]] = None,
) -> Optional[FusedSubgraphSpec]:
    """Prune illegal fused subgraphs under 910B2C physics & compute exact multi-branch DRAM/latency cost."""
    n = len(nodes)
    ops = [nodes[i] for i in sub_ids]
    k = len(ops)
    u_ids = list(unrolled_ids) if unrolled_ids is not None else _default_unroll_sub_ids(sub_ids, nodes)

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
            t_launch_us=hw.kernel_launch_overhead_us,
            cv_mix_sync_us=0.0,
            l2_handoff_bytes=0,
        )

    # Hard barrier cannot be merged
    if any(op.is_barrier for op in ops):
        return None

    # True 2-layer unrolled DAG convexity check
    if not is_convex_subgraph(sub_ids, nodes, unrolled_ids=u_ids):
        return None

    sub_set = set(u_ids)
    l1_cap = int(hw.sram_usable_fraction * hw.l1_bytes)
    ub_cap = int(hw.sram_usable_fraction * hw.ub_bytes)

    # Physical GEMM, Parallel Split (M-split vs N-split), & Disaggregated AIC/AIV rules
    # Applied UNIFORMLY to both 1-GEMM and multi-GEMM candidate subgraphs!
    gemm_positions = [idx for idx, op in enumerate(ops) if op.is_gemm]
    has_aic = any(op.unit in ("AIC", "CV_MIX") for op in ops)
    has_aiv = any(op.unit in ("AIV", "CV_MIX") for op in ops)

    if len(gemm_positions) >= 2:
        # Persistent multi-GEMM mega-kernel allowed ONLY if combined weights fit in L1
        total_w = sum(op.weight_bytes for op in ops)
        if total_w > l1_cap:
            return None

    if has_aic and has_aiv and not allow_cv_mix_epilogue:
        return None

    if gemm_positions:
        all_gemm_u = {u_ids[gpos] for gpos in gemm_positions}
        union_gemm_descendants: Set[int] = set()
        for gpos in gemm_positions:
            g_op = ops[gpos]
            g_u = u_ids[gpos]
            g_desc = _reachable_within_subset(g_u, sub_set, nodes) - {g_u}
            union_gemm_descendants |= g_desc
            for idx, op in enumerate(ops):
                if u_ids[idx] not in g_desc:
                    continue
                # Cross-expert token reduction cannot fuse into multi-core GEMM
                if op.blocks_upstream_gemm_fuse or op.reduction_kind == "cross_expert_reduce":
                    return None
                # CRITICAL 910B2C RULE: An N-split GEMM partitions output columns across 24 AIC cores;
                # no core owns a full row [1, N], so a full-row reduction (RMSNorm / Per-Token amax DynQuant)
                # cannot execute as a tile-pipelined epilogue without a global GM barrier!
                if g_op.parallel_split == "n_split" and op.reduction_kind == "full_row_reduce":
                    return None

        # Non-GEMM nodes that are not descendants of ANY GEMM in S are AIV prologues or sibling branches
        non_descendants = sub_set - union_gemm_descendants - all_gemm_u
        if non_descendants:
            if not allow_aiv_prologue_into_gemm or any(
                ops[gpos].parallel_split == "n_split" for gpos in gemm_positions
            ):
                return None

    # Exact Multi-Consumer Tensor Hyperedge DRAM & L2 Handoff Accounting
    has_produced_meta = all(bool(op.produced_tensors) for op in ops[:-1])

    dram_unfused = sum(
        op.weight_bytes + op.in_act_bytes + op.out_act_bytes + op.extra_read_bytes for op in ops
    )
    dram_saved = 0
    internal_reads_eliminated = 0
    boundary_out_bytes = 0
    l2_handoff_bytes = 0
    num_internal_forks = 0

    if any(bool(op.produced_tensors) for op in ops):
        for idx, op in enumerate(ops):
            u_u = u_ids[idx]
            u_layer = u_u // n
            for t in op.produced_tensors:
                b_t = int(t["bytes"])
                persisted = bool(t.get("persisted", False))
                mapped_cons: List[int] = []
                for c in t.get("consumers", []):
                    dst = int(c["dst"])
                    is_wrap = bool(c.get("wrap", False))
                    if is_wrap:
                        v_u = (n + dst) if u_layer == 0 else (2 * n + dst)
                    else:
                        v_u = u_layer * n + dst
                    mapped_cons.append(v_u)

                in_cons = [v for v in mapped_cons if v in sub_set]
                out_cons = [v for v in mapped_cons if v not in sub_set]

                reads_saved = len(in_cons) * b_t
                write_saved = b_t if (len(out_cons) == 0 and not persisted and len(in_cons) > 0) else 0
                internal_reads_eliminated += reads_saved
                dram_saved += reads_saved + write_saved

                if len(out_cons) > 0 or persisted:
                    boundary_out_bytes += b_t
                if len(in_cons) >= 2:
                    num_internal_forks += 1
                if has_aic and has_aiv and op.unit in ("AIC", "CV_MIX"):
                    if any(nodes[v % n].unit in ("AIV", "CV_MIX") for v in in_cons):
                        l2_handoff_bytes += b_t
    elif not has_produced_meta:
        # Legacy fallback for synthetic sequential OpNodes without `produced_tensors`
        for idx in range(k - 1):
            u_op = ops[idx]
            v_op = ops[idx + 1]
            handoff = min(u_op.out_act_bytes, v_op.in_act_bytes)
            if u_op.keep_out_in_dram:
                dram_saved += handoff
                internal_reads_eliminated += handoff
                boundary_out_bytes += u_op.out_act_bytes
            else:
                dram_saved += 2 * handoff
                internal_reads_eliminated += handoff
            if has_aic and has_aiv and u_op.unit == "AIC" and v_op.unit == "AIV":
                l2_handoff_bytes += handoff
        boundary_out_bytes += ops[-1].out_act_bytes

    # Physical Two-Level SRAM + 910B2C Disaggregated L2 Workspace Feasibility Check
    n_buf = 2
    if has_aic and has_aiv:
        unit = "CV_MIX"
        sram_kind = "L1+UB_via_L2"
        aiv_ops = [op for op in ops if op.unit in ("AIV", "CV_MIX")]
        aic_ops = [op for op in ops if op.unit in ("AIC", "CV_MIX")]
        aic_ws = n_buf * max(op.sram_tile_bytes for op in aic_ops)
        aiv_hoisted_w = sum(op.weight_bytes for op in aiv_ops if 0 < op.weight_bytes <= 16 * 1024)
        aiv_ws = n_buf * max(op.sram_tile_bytes for op in aiv_ops) + aiv_hoisted_w + 4096 * num_internal_forks
        if aic_ws > l1_cap or aiv_ws > ub_cap or l2_handoff_bytes > int(0.5 * hw.l2_bytes):
            return None
        working_set = aic_ws + aiv_ws
    elif has_aic:
        unit = "AIC"
        sram_kind = "L1"
        working_set = n_buf * max(op.sram_tile_bytes for op in ops)
        if working_set > l1_cap:
            return None
    else:
        unit = "AIV"
        sram_kind = "UB"
        io_tile = max(op.sram_tile_bytes for op in ops)
        hoisted_w = sum(op.weight_bytes for op in ops if 0 < op.weight_bytes <= 16 * 1024)
        working_set = n_buf * io_tile + hoisted_w + 4096 * num_internal_forks
        if working_set > ub_cap:
            return None

    dram_fused = max(0, dram_unfused - dram_saved)

    # Exact peak boundary activation bytes before vs after fusion
    peak_act_unfused = max(op.in_act_bytes + op.out_act_bytes for op in ops)
    total_act_reads_unfused = sum(op.in_act_bytes + op.extra_read_bytes for op in ops)
    boundary_in_bytes = max(0, total_act_reads_unfused - internal_reads_eliminated)
    peak_act_fused = boundary_in_bytes + boundary_out_bytes

    # Unified L0.1 3-stage tile pipeline timing + layout BW efficiency + fixed micro-op overhead + CV_MIX L2/FFTS+ cost
    total_cube_flops = sum(op.cube_flops for op in ops)
    total_vec_flops = sum(op.vec_flops for op in ops)
    k_tile = max(op.k_tile for op in ops)
    cube_dtype = next((op.cube_dtype for op in ops if op.cube_flops > 0), "bf16")
    vec_dtype = "fp32" if any(op.vec_dtype == "fp32" for op in ops if op.vec_flops > 0) else "bf16"
    # DRAM-weighted effective layout bandwidth efficiency across ops in subgraph
    tot_op_dram = sum(
        op.weight_bytes + op.in_act_bytes + op.out_act_bytes + op.extra_read_bytes for op in ops
    )
    if tot_op_dram > 0:
        eff_bw_ratio = sum(
            (op.weight_bytes + op.in_act_bytes + op.out_act_bytes + op.extra_read_bytes) * op.bw_efficiency
            for op in ops
        ) / tot_op_dram
    else:
        eff_bw_ratio = 1.0

    t_op, t_mem, t_cube, t_vec, bound = compute_op_timing(
        q_dram_bytes=dram_fused,
        cube_flops=total_cube_flops,
        vec_flops=total_vec_flops,
        k_tile=k_tile,
        hw=hw,
        cube_dtype=cube_dtype,
        vec_dtype=vec_dtype,
        bw_efficiency=eff_bw_ratio,
    )
    t_op += sum(float(op.extra_overhead_us) for op in ops)

    cv_mix_sync_us = 0.0
    if unit == "CV_MIX":
        # Ascend 910B2C (`dav_c220`): AIC Fixpipe writes to GM/L2 workspace, syncs via FFTS+ flag, AIV reads into UB
        l2_bw_bytes_per_us = max(1.0, hw.l2_bw_gbs * 1e3)
        cv_mix_sync_us = hw.cv_mix_ffts_sync_us + (2.0 * l2_handoff_bytes / l2_bw_bytes_per_us)
        t_op += cv_mix_sync_us

    u_layers = {u // n for u in u_ids}
    crosses_layer = len(u_layers) > 1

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
        t_launch_us=hw.kernel_launch_overhead_us,
        cv_mix_sync_us=round(cv_mix_sync_us, 3),
        l2_handoff_bytes=l2_handoff_bytes,
    )


def _unroll_segment_chain(chain: List[int], nodes: List[OpNode]) -> List[int]:
    """Assign 2-layer unrolled IDs (`0..N-1` pre-wrap, `N..2N-1` post-wrap) across one ring segment."""
    n = len(nodes)
    u_chain: List[int] = []
    offset = 0
    for idx, op_id in enumerate(chain):
        if idx > 0 and op_id == 0:
            offset = n
        u_chain.append(op_id + offset)
    return u_chain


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
    """L3 exact Order-Ideal DP solver over the Multi-Branch Periodic Ring DAG.

    Enumerates all topological order ideals inside each barrier-separated DAG segment (including
    branching Q/K/V, parallel `post_attn_rmsnorm -> {moe_in_dyn_quant, router_gate}`, and the
    `Layer[L].Tail -> Layer[L+1].Head` wrap region), evaluates connected convex candidate subgraphs,
    and runs exact Dynamic Programming minimizing:
        1) Total predicted latency: sum(T_op + T_launch)
        2) Total fused DRAM traffic: sum(Q_DRAM_fused)
        3) Number of kernel launches
    """
    segments = segment_periodic_ring(nodes)
    has_barriers = any(op.is_barrier for op in nodes)
    has_wrap_edge = any(
        is_wrap for op in nodes for _, is_wrap in _iter_outgoing_edges(op)
    )

    def _solve_one_segment(
        chain: List[int], seg_crosses_wrap: bool
    ) -> Tuple[Tuple[float, int, int], List[FusedSubgraphSpec], int, int, int]:
        m = len(chain)
        u_chain = _unroll_segment_chain(chain, nodes)
        u_to_pos = {u_id: pos for pos, u_id in enumerate(u_chain)}

        # Build local DAG predecessor & undirected adjacency bitmasks for 0..m-1
        preds_mask = [0] * m
        undir_adj = [0] * m
        for p, u_src in enumerate(u_chain):
            for u_dst in _unrolled_successors(u_src, nodes):
                q = u_to_pos.get(u_dst)
                if q is not None and q != p:
                    preds_mask[q] |= 1 << p
                    undir_adj[p] |= 1 << q
                    undir_adj[q] |= 1 << p

        # BFS over the lattice of topological Order Ideals (downsets) of the segment DAG
        full_mask = (1 << m) - 1
        ideals: List[int] = [0]
        seen_ideals: Set[int] = {0}
        q_ideals = deque([0])
        while q_ideals:
            cur_mask = q_ideals.popleft()
            rem = full_mask ^ cur_mask
            while rem:
                lsb = rem & -rem
                p = lsb.bit_length() - 1
                rem ^= lsb
                if (preds_mask[p] & ~cur_mask) == 0:
                    nxt_mask = cur_mask | lsb
                    if nxt_mask not in seen_ideals:
                        seen_ideals.add(nxt_mask)
                        ideals.append(nxt_mask)
                        q_ideals.append(nxt_mask)

        ideals_by_size: Dict[int, List[int]] = {}
        for im in ideals:
            ideals_by_size.setdefault(im.bit_count(), []).append(im)

        # Evaluate every weakly-connected convex difference S = ideal_b \ ideal_a of size 1..max_group_len
        cand_cache: Dict[int, Optional[FusedSubgraphSpec]] = {}
        transitions: Dict[int, List[Tuple[int, FusedSubgraphSpec]]] = {im: [] for im in ideals}

        for sz_a in range(m):
            for ideal_a in ideals_by_size.get(sz_a, []):
                for sz_b in range(sz_a + 1, min(m, sz_a + max_group_len) + 1):
                    for ideal_b in ideals_by_size.get(sz_b, []):
                        if (ideal_a & ideal_b) != ideal_a:
                            continue
                        s_mask = ideal_b ^ ideal_a
                        if not _is_weakly_connected_bitmask(s_mask, undir_adj, m):
                            continue
                        if s_mask not in cand_cache:
                            positions = [p for p in range(m) if (s_mask >> p) & 1]
                            sub_ids = [chain[p] for p in positions]
                            sub_u_ids = [u_chain[p] for p in positions]
                            cand_cache[s_mask] = _check_and_cost_subgraph(
                                sub_ids=sub_ids,
                                nodes=nodes,
                                hw=hw,
                                tp=tp,
                                comm_link=comm_link,
                                allow_cv_mix_epilogue=allow_cv_mix_epilogue,
                                allow_aiv_prologue_into_gemm=allow_aiv_prologue_into_gemm,
                                unrolled_ids=sub_u_ids,
                            )
                        cand = cand_cache[s_mask]
                        if cand is not None:
                            transitions[ideal_a].append((ideal_b, cand))

        seg_raw = len(cand_cache)
        seg_legal = sum(1 for c in cand_cache.values() if c is not None)

        # Exact Latency-First DP over the Order-Ideal DAG:
        # Primary objective: predicted execution + dispatch latency `sum(t_op_us + t_launch_us)`
        # Tie-breakers     : `(dram_bytes_fused, num_kernels)`
        inf_cost = (1e30, 10**30, 10**9)
        dp_cost: Dict[int, Tuple[float, int, int]] = {im: inf_cost for im in ideals}
        dp_prev: Dict[int, Optional[Tuple[int, FusedSubgraphSpec]]] = {im: None for im in ideals}
        dp_cost[0] = (0.0, 0, 0)

        for sz_a in range(m):
            for ideal_a in ideals_by_size.get(sz_a, []):
                base_c = dp_cost[ideal_a]
                if base_c == inf_cost:
                    continue
                for ideal_b, cand in transitions[ideal_a]:
                    step_lat_us = cand.t_op_us + cand.t_launch_us
                    new_cost = (
                        round(base_c[0] + step_lat_us, 4),
                        base_c[1] + cand.dram_bytes_fused,
                        base_c[2] + 1,
                    )
                    if new_cost < dp_cost[ideal_b]:
                        dp_cost[ideal_b] = new_cost
                        dp_prev[ideal_b] = (ideal_a, cand)

        # Reconstruct optimal topological partition for this segment
        seg_groups: List[FusedSubgraphSpec] = []
        cur_mask = full_mask
        while cur_mask != 0:
            prev_entry = dp_prev[cur_mask]
            assert prev_entry is not None, f"Order-Ideal DP failed to cover segment at mask {cur_mask}"
            prev_mask, grp = prev_entry
            seg_groups.append(grp)
            cur_mask = prev_mask
        seg_groups.reverse()
        return dp_cost[full_mask], seg_groups, len(ideals), seg_raw, seg_legal

    total_raw_candidates = 0
    total_legal_candidates = 0
    segment_reports = []
    optimal_groups: List[FusedSubgraphSpec] = []

    if (not has_barriers) and has_wrap_edge and len(nodes) > 1:
        # Zero-barrier periodic ring: evaluate all cyclic cuts so `Tail -> Next-Layer Head` can fuse!
        n_ring = len(nodes)
        best_rot_res = None
        best_rot_chain: List[int] = list(range(n_ring))
        for rot in range(n_ring):
            rot_chain = [(rot + k) % n_ring for k in range(n_ring)]
            res_rot = _solve_one_segment(rot_chain, seg_crosses_wrap=(rot > 0))
            if best_rot_res is None or res_rot[0] < best_rot_res[0]:
                best_rot_res = res_rot
                best_rot_chain = rot_chain
        assert best_rot_res is not None
        _, seg_groups, n_ideals, seg_raw, seg_legal = best_rot_res
        total_raw_candidates += seg_raw
        total_legal_candidates += seg_legal
        for g in seg_groups:
            g.group_id = len(optimal_groups)
            optimal_groups.append(g)
        segment_reports.append(
            {
                "segment_id": 0,
                "length": n_ring,
                "num_order_ideals": n_ideals,
                "crosses_layer_boundary": any(g.crosses_layer_boundary for g in seg_groups),
                "op_names": [nodes[i].name for i in best_rot_chain],
                "raw_subgraphs": seg_raw,
                "legal_pruned_subgraphs": seg_legal,
                "selected_groups": [g.op_names for g in seg_groups],
            }
        )
    else:
        for seg_idx, (chain, seg_crosses_wrap) in enumerate(segments):
            _, seg_groups, n_ideals, seg_raw, seg_legal = _solve_one_segment(chain, seg_crosses_wrap)
            total_raw_candidates += seg_raw
            total_legal_candidates += seg_legal
            for g in seg_groups:
                g.group_id = len(optimal_groups)
                optimal_groups.append(g)
            segment_reports.append(
                {
                    "segment_id": seg_idx,
                    "length": len(chain),
                    "num_order_ideals": n_ideals,
                    "crosses_layer_boundary": seg_crosses_wrap,
                    "op_names": [nodes[i].name for i in chain],
                    "raw_subgraphs": seg_raw,
                    "legal_pruned_subgraphs": seg_legal,
                    "selected_groups": [g.op_names for g in seg_groups],
                }
            )

    # Aggregate 1-layer and full-model metrics
    layer_dram_unfused = sum(g.dram_bytes_unfused for g in optimal_groups)
    layer_dram_fused = sum(g.dram_bytes_fused for g in optimal_groups)
    layer_dram_saved = layer_dram_unfused - layer_dram_fused
    dram_reduction_pct = 100.0 * layer_dram_saved / max(1, layer_dram_unfused)
    layer_weight_bytes = sum(op.weight_bytes for op in nodes)
    layer_act_dram_unfused = max(1, layer_dram_unfused - layer_weight_bytes)
    act_dram_reduction_pct = 100.0 * layer_dram_saved / layer_act_dram_unfused

    layer_t_unfused_us = sum(
        float(evaluate_op_node(op, hw, tp=tp, comm_link=comm_link)["t_op_us"]) for op in nodes
    )
    layer_t_unfused_with_launch_us = layer_t_unfused_us + len(nodes) * hw.kernel_launch_overhead_us
    layer_t_fused_serial_us = sum(g.t_op_us for g in optimal_groups)
    layer_t_fused_with_launch_us = sum(g.t_op_us + g.t_launch_us for g in optimal_groups)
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
        "schema_version": "1.1",
        "node": "S3",
        "dp_objective": "latency_first_(t_op_plus_launch_us, dram_bytes_fused, num_kernels)",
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
            "dram_scope": "transformer_layers_only",
            "num_layers": num_layers,
            "layer_dram_bytes_unfused": layer_dram_unfused,
            "layer_dram_bytes_fused_ref": layer_dram_fused,
            "layer_dram_saved_bytes": layer_dram_saved,
            "full_model_layers_dram_bytes_unfused": int(layer_dram_unfused * num_layers),
            "full_model_layers_dram_bytes_fused_ref": int(layer_dram_fused * num_layers),
            "dram_reduction_pct": round(dram_reduction_pct, 2),
            "activation_dram_reduction_pct": round(act_dram_reduction_pct, 2),
            "full_model_dram_gb_unfused": round(
                (layer_dram_unfused * num_layers) / (1024**3), 4
            ),
            "full_model_dram_gb_fused_ref": round(
                (layer_dram_fused * num_layers) / (1024**3), 4
            ),
            "full_model_layers_dram_gb_decimal_ref": round(
                (layer_dram_fused * num_layers) / 1e9, 4
            ),
            "peak_act_bytes_unfused": peak_act_unfused,
            "peak_act_bytes_fused": peak_act_fused,
            "peak_act_reduction_pct": round(
                100.0 * (peak_act_unfused - peak_act_fused) / max(1, peak_act_unfused), 2
            ),
            "layer_t_unfused_us": round(layer_t_unfused_us, 2),
            "layer_t_unfused_with_launch_us": round(layer_t_unfused_with_launch_us, 2),
            "layer_t_fused_serial_us": round(layer_t_fused_serial_us, 2),
            "layer_t_fused_with_launch_us": round(layer_t_fused_with_launch_us, 2),
            "layer_t_fused_pipe_us": round(layer_t_fused_pipe_us, 2),
            "full_model_t_unfused_ms": round((layer_t_unfused_us * num_layers) / 1e3, 3),
            "full_model_t_unfused_with_launch_ms": round(
                (layer_t_unfused_with_launch_us * num_layers) / 1e3, 3
            ),
            "full_model_t_fused_serial_ms": round(
                (layer_t_fused_serial_us * num_layers) / 1e3, 3
            ),
            "full_model_t_fused_with_launch_ms": round(
                (layer_t_fused_with_launch_us * num_layers) / 1e3, 3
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
