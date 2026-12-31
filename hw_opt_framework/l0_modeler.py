"""L0 Hardware Profile, Zero-Fitting-Constant SOL Pipeline, 2-Level Memory & Topo Modeler."""

from __future__ import annotations

import math
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from hw_opt_framework.schemas import (
    HardwareSpec,
    ModelSpec,
    OpNode,
    PrecisionSpec,
    TopologyInfo,
    save_json,
    to_dict,
)


# Built-in model presets (matches musmith-ascend-qwen3 & common LLMs)
MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen3-30b-a3b": ModelSpec(
        name="Qwen3-30B-A3B",
        num_layers=48,
        hidden_size=2048,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=151936,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
        moe_routing_skew_ratio=0.80,
    ),
    "qwen3-235b-a22b": ModelSpec(
        name="Qwen3-235B-A22B",
        num_layers=94,
        hidden_size=4096,
        num_q_heads=64,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=151936,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=1536,
        moe_routing_skew_ratio=0.80,
    ),
    "llama3-70b-dense": ModelSpec(
        name="Llama3-70B-Dense",
        num_layers=80,
        hidden_size=8192,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        num_experts=1,
        num_experts_per_tok=1,
        dense_intermediate_size=28672,
    ),
    "qwen2.5-7b-dense": ModelSpec(
        name="Qwen2.5-7B-Dense",
        num_layers=28,
        hidden_size=3584,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
        num_experts=1,
        num_experts_per_tok=1,
        dense_intermediate_size=18944,
    ),
}

# Built-in topology presets (captured from real Ascend 910B2C cloud nodes)
TOPO_PRESET_TEXTS: Dict[str, str] = {
    "910b2c_1card": """
           NPU0       CPU Affinity
NPU0       X          0-47,96-143
""",
    "910b2c_4card_2x2": """
           NPU3       NPU5       NPU12      NPU14      CPU Affinity
NPU3       X          HCCS       SYS        SYS        0-47,96-143
NPU5       HCCS       X          PHB        PHB        48-95,144-191
NPU12      SYS        PHB        X          HCCS       48-95,144-191
NPU14      SYS        PHB        HCCS       X          48-95,144-191
""",
    "910b2c_4card_3x1": """
           NPU1       NPU2       NPU5       NPU14      CPU Affinity
NPU1       X          HCCS       HCCS       SYS        0-47,96-143
NPU2       HCCS       X          HCCS       SYS        0-47,96-143
NPU5       HCCS       HCCS       X          PHB        48-95,144-191
NPU14      SYS        SYS        PHB        X          48-95,144-191
""",
}


def _make_full_island_topo_text(island_sizes: List[int]) -> str:
    """Synthesize an npu-smi style topo matrix for N-island HCCS supernodes (e.g. 8+8)."""
    devices = [f"NPU{i}" for i in range(sum(island_sizes))]
    island_of: Dict[str, int] = {}
    idx = 0
    for isl_idx, sz in enumerate(island_sizes):
        for _ in range(sz):
            island_of[devices[idx]] = isl_idx
            idx += 1
    header = "           " + "  ".join(f"{d:<8}" for d in devices) + "CPU Affinity"
    lines = [header]
    for d1 in devices:
        cells = []
        for d2 in devices:
            if d1 == d2:
                cells.append("X")
            elif island_of[d1] == island_of[d2]:
                cells.append("HCCS")
            else:
                cells.append("SYS")
        aff = "0-47,96-143" if island_of[d1] == 0 else "48-95,144-191"
        lines.append(f"{d1:<10} " + "  ".join(f"{c:<8}" for c in cells) + aff)
    return "\n".join(lines)


TOPO_PRESET_TEXTS["910b2c_8card_full"] = _make_full_island_topo_text([8])
TOPO_PRESET_TEXTS["910b2c_16card_8x8"] = _make_full_island_topo_text([8, 8])


LINK_PRIORITY = {"X": 0, "HCCS": 1, "PIX": 2, "PXB": 3, "PHB": 4, "SYS": 5, "ROCE": 6, "NA": 7}


def load_model_spec(preset_or_config: str) -> ModelSpec:
    """Load a ModelSpec from a built-in preset name or a HuggingFace config.json path."""
    key = preset_or_config.lower()
    if key in MODEL_PRESETS:
        return MODEL_PRESETS[key]
    p = Path(preset_or_config)
    if p.exists():
        import json

        cfg = json.loads(p.read_text(encoding="utf-8"))
        n_q = int(cfg["num_attention_heads"])
        n_kv = int(cfg.get("num_key_value_heads", n_q))
        h = int(cfg["hidden_size"])
        head_dim = int(cfg.get("head_dim", h // n_q))
        num_experts = int(cfg.get("num_experts", cfg.get("num_local_experts", 1)))
        return ModelSpec(
            name=cfg.get("model_type", p.parent.name),
            num_layers=int(cfg["num_hidden_layers"]),
            hidden_size=h,
            num_q_heads=n_q,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            vocab_size=int(cfg["vocab_size"]),
            num_experts=num_experts,
            num_experts_per_tok=int(cfg.get("num_experts_per_tok", 1)),
            moe_intermediate_size=int(cfg.get("moe_intermediate_size", 0)),
            dense_intermediate_size=int(cfg.get("intermediate_size", 0)),
        )
    raise ValueError(f"Unknown model preset or config path: {preset_or_config}")


def parse_npu_smi_topo(topo_text: str, source: str = "npu-smi") -> TopologyInfo:
    """Parse `npu-smi info -t topo` output into HCCS islands, link matrix, and NUMA affinity."""
    lines = [ln.strip() for ln in topo_text.splitlines() if ln.strip()]
    header_devices: List[str] = []
    link_matrix: Dict[str, Dict[str, str]] = {}
    cpu_affinity: Dict[str, str] = {}

    for ln in lines:
        if ln.startswith("Legend"):
            break
        tokens = ln.split()
        if not header_devices and tokens and tokens[0].startswith("NPU"):
            header_devices = [t for t in tokens if re.fullmatch(r"NPU\d+", t)]
            continue
        if header_devices and tokens and re.fullmatch(r"NPU\d+", tokens[0]):
            row_dev = tokens[0]
            n = len(header_devices)
            if len(tokens) < 1 + n:
                continue
            row_links = tokens[1 : 1 + n]
            link_matrix[row_dev] = {
                header_devices[j]: row_links[j].upper() for j in range(n)
            }
            if len(tokens) > 1 + n:
                cpu_affinity[row_dev] = " ".join(tokens[1 + n :])
            else:
                cpu_affinity[row_dev] = "unknown"

    if not header_devices:
        raise ValueError("Failed to parse any NPU rows from npu-smi topo text.")

    # Extract HCCS connected components (validated as islands)
    visited = set()
    islands: List[List[str]] = []
    for d in header_devices:
        if d in visited:
            continue
        comp = []
        stack = [d]
        visited.add(d)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb, link in link_matrix.get(cur, {}).items():
                if link == "HCCS" and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comp.sort(key=lambda s: int(s[3:]))
        islands.append(comp)

    islands.sort(key=lambda isl: (-len(isl), int(isl[0][3:])))
    island_sizes = {len(isl) for isl in islands}
    is_asymmetric = len(island_sizes) > 1

    return TopologyInfo(
        devices=header_devices,
        link_matrix=link_matrix,
        hccs_islands=islands,
        cpu_affinity=cpu_affinity,
        is_asymmetric=is_asymmetric,
        source=source,
    )


def worst_link_in_group(devices: List[str], topo: TopologyInfo) -> str:
    """Return the slowest interconnect link among all distinct pairs in `devices`."""
    if len(devices) <= 1:
        return "X"
    worst = "HCCS"
    for i, d1 in enumerate(devices):
        for d2 in devices[i + 1 :]:
            lnk = topo.link_matrix.get(d1, {}).get(d2, "NA")
            if LINK_PRIORITY.get(lnk, 7) > LINK_PRIORITY.get(worst, 1):
                worst = lnk
    return worst


def comm_time_us(
    msg_bytes: int,
    collective: str,
    group_size: int,
    link_type: str,
    hw: HardwareSpec,
) -> float:
    """L0.4 Hockney alpha-beta collective communication time (0 us when group_size <= 1)."""
    if group_size <= 1 or msg_bytes <= 0 or collective == "none":
        return 0.0
    params = hw.link_params.get(link_type.upper(), hw.link_params["NA"])
    alpha = params["alpha_us"]
    bw_bytes_per_us = params["bw_gbs"] * 1e3  # GB/s == 1e9 B/s == 1e3 B/us

    if collective == "allreduce":
        # Min of latency-optimal tree/direct and bandwidth-optimal ring
        steps = max(1, math.ceil(math.log2(group_size)))
        t_tree = 2.0 * steps * alpha + 2.0 * steps * (msg_bytes / bw_bytes_per_us)
        t_ring = 2.0 * (group_size - 1) * alpha + 2.0 * ((group_size - 1) / group_size) * (
            msg_bytes / bw_bytes_per_us
        )
        return min(t_tree, t_ring)
    if collective == "allgather":
        # msg_bytes = total gathered tensor bytes across `group_size` ranks
        steps = max(1, math.ceil(math.log2(group_size)))
        transfer_bytes = ((group_size - 1) / group_size) * msg_bytes
        t_tree = steps * alpha + transfer_bytes / bw_bytes_per_us
        t_ring = (group_size - 1) * alpha + transfer_bytes / bw_bytes_per_us
        return min(t_tree, t_ring)
    if collective == "alltoall":
        return (group_size - 1) * alpha + ((group_size - 1) / group_size) * (
            msg_bytes / bw_bytes_per_us
        )
    if collective in ("p2p", "kv_xfer"):
        return alpha + (msg_bytes / bw_bytes_per_us)
    raise ValueError(f"Unsupported collective type: {collective}")


def compute_op_timing(
    q_dram_bytes: int,
    cube_flops: float,
    vec_flops: float,
    k_tile: int,
    hw: HardwareSpec,
    cube_dtype: str = "bf16",
    vec_dtype: str = "fp32",
    bw_efficiency: float = 1.0,
) -> Tuple[float, float, float, float, str]:
    """L0.1 zero-fitting-constant ideal 3-stage intra-op tile pipeline timing.

    Formula:
        T_op = max(T_mem, T_cube, T_vec)
             + (T_mem + T_cube + T_vec - max(T_mem, T_cube, T_vec)) / K_tile
    with layout-aware effective DMA bandwidth `BW_eff = BW_HBM * bw_efficiency`
    (preserving exact DRAM byte count while capturing [E,N,K] vs [E,K,N] burst efficiency).
    """
    eff_bw_gbs = hw.effective_hbm_bw_gbs * max(0.1, float(bw_efficiency))
    bw_bytes_per_us = eff_bw_gbs * 1e3
    t_mem_us = q_dram_bytes / bw_bytes_per_us if q_dram_bytes > 0 else 0.0

    cube_peak_flops_per_us = (
        hw.cube_int8_tops if cube_dtype == "int8" else hw.cube_bf16_tflops
    ) * 1e6  # 1 TFLOP/s = 1e6 FLOP/us
    vec_peak_flops_per_us = (
        hw.vec_bf16_tflops if vec_dtype in ("bf16", "fp16") else hw.vec_fp32_tflops
    ) * 1e6

    t_cube_us = cube_flops / cube_peak_flops_per_us if cube_flops > 0 else 0.0
    t_vec_us = vec_flops / vec_peak_flops_per_us if vec_flops > 0 else 0.0

    k = max(1, int(k_tile))
    t_max = max(t_mem_us, t_cube_us, t_vec_us)
    t_op_us = t_max + (t_mem_us + t_cube_us + t_vec_us - t_max) / k

    if t_max == 0.0:
        bound = "none"
    elif t_mem_us >= t_cube_us and t_mem_us >= t_vec_us:
        bound = "memory"
    elif t_cube_us >= t_vec_us:
        bound = "cube"
    else:
        bound = "vector"
    return t_op_us, t_mem_us, t_cube_us, t_vec_us, bound


def evaluate_op_node(
    op: OpNode,
    hw: HardwareSpec,
    tp: int = 1,
    comm_link: str = "HCCS",
) -> Dict[str, object]:
    """Evaluate a single OpNode under L0.1/L0.2/L0.4."""
    if op.unit == "COMM":
        t_comm = comm_time_us(op.comm_bytes, op.comm_collective, tp, comm_link, hw)
        return {
            "op_id": op.op_id,
            "name": op.name,
            "dram_bytes": op.in_act_bytes + op.out_act_bytes,
            "t_op_us": t_comm,
            "t_mem_us": 0.0,
            "t_cube_us": 0.0,
            "t_vec_us": 0.0,
            "t_comm_us": t_comm,
            "dominant_bound": "comm" if t_comm > 0 else "none",
        }
    q_dram = op.weight_bytes + op.in_act_bytes + op.out_act_bytes + op.extra_read_bytes
    t_op, t_mem, t_cube, t_vec, bound = compute_op_timing(
        q_dram_bytes=q_dram,
        cube_flops=op.cube_flops,
        vec_flops=op.vec_flops,
        k_tile=op.k_tile,
        hw=hw,
        cube_dtype=op.cube_dtype,
        vec_dtype=op.vec_dtype,
        bw_efficiency=op.bw_efficiency,
    )
    t_op += float(op.extra_overhead_us)
    return {
        "op_id": op.op_id,
        "name": op.name,
        "dram_bytes": q_dram,
        "t_op_us": t_op,
        "t_mem_us": t_mem,
        "t_cube_us": t_cube,
        "t_vec_us": t_vec,
        "t_comm_us": 0.0,
        "dominant_bound": bound,
    }


def expected_active_experts(
    num_experts: int,
    top_k: int,
    num_tokens: float,
    skew_ratio: float = 1.0,
) -> float:
    """Expected unique active experts for `num_tokens` under uniform or real-weight skewed routing.

    Smooth and strictly monotonic for continuous `num_tokens >= 1.0`, exact at `num_tokens == 1`.
    """
    if num_experts <= 1:
        return 1.0
    if num_tokens <= 0:
        return 0.0
    if num_tokens <= 1.0:
        return float(min(num_experts, top_k))
    uniform = num_experts * (1.0 - ((1.0 - top_k / num_experts) ** float(num_tokens)))
    # Smoothly apply routing skew to multi-token expert expansion beyond single-token top_k
    skewed = float(top_k) + max(0.0, uniform - float(top_k)) * skew_ratio
    return max(float(top_k), min(float(num_experts), skewed))


def compute_capacity_roofline(
    model: ModelSpec,
    precision: PrecisionSpec,
    hw: HardwareSpec,
    tp: int = 1,
    pp: int = 1,
    ep: int = 1,
    target_max_seq_len: int = 4096,
    safety_fraction: float = 0.92,
    runtime_overhead_gb: float = 3.0,
) -> Dict[str, float]:
    """L0.3 exact per-rank HBM memory capacity model & max concurrency bound."""
    layers_per_rank = model.num_layers / max(1, pp)
    h = model.hidden_size
    q_dim = model.num_q_heads * model.head_dim
    kv_dim = model.num_kv_heads * model.head_dim

    attn_bytes_per_param = precision.attn_weight_bits / 8.0
    moe_bytes_per_param = precision.moe_weight_bits / 8.0
    norm_bytes_per_param = precision.router_norm_bits / 8.0
    lm_bytes_per_param = precision.lm_head_bits / 8.0

    # Per-layer Attention weights (sharded by TP)
    attn_params_layer = (h * (q_dim + 2 * kv_dim) + q_dim * h) / tp
    attn_bytes_layer = attn_params_layer * attn_bytes_per_param
    if precision.attn_weight_bits < 16:
        attn_bytes_layer *= 1.015  # per-channel scales

    # Per-layer FFN / MoE weights (sharded by TP * EP)
    if model.is_moe:
        moe_params_layer = (
            model.num_experts * (h * 2 * model.moe_intermediate_size + model.moe_intermediate_size * h)
        ) / (tp * ep)
        router_bytes_layer = h * model.num_experts * norm_bytes_per_param
    else:
        moe_params_layer = (
            h * 2 * model.dense_intermediate_size + model.dense_intermediate_size * h
        ) / tp
        router_bytes_layer = 0.0
    moe_bytes_layer = moe_params_layer * moe_bytes_per_param
    if precision.moe_weight_bits < 16:
        moe_bytes_layer *= 1.015

    # Layer norms + QK norms
    norm_bytes_layer = (2 * h + 2 * model.head_dim) * norm_bytes_per_param

    # Embedding + LM Head (placed on first/last PP stage; conservatively budget worst stage)
    embed_bytes = (model.vocab_size * h * 2.0) / (pp if pp > 1 else 1)
    lm_head_bytes = (model.vocab_size * h * lm_bytes_per_param) / tp

    total_weight_bytes = (
        layers_per_rank * (attn_bytes_layer + moe_bytes_layer + router_bytes_layer + norm_bytes_layer)
        + embed_bytes
        + lm_head_bytes
    )
    weights_gb = total_weight_bytes / (1024**3)

    # KV cache bytes per token per rank
    kv_heads_local = max(1, model.num_kv_heads // tp)
    kv_bytes_per_token = (
        2.0
        * layers_per_rank
        * kv_heads_local
        * model.head_dim
        * (precision.kv_cache_bits / 8.0)
    )

    usable_hbm_gb = hw.hbm_capacity_gb * safety_fraction
    kv_avail_gb = usable_hbm_gb - weights_gb - runtime_overhead_gb
    max_kv_tokens = int(max(0.0, kv_avail_gb * (1024**3)) // max(1.0, kv_bytes_per_token))
    max_batch_at_target_seq = max_kv_tokens // max(1, target_max_seq_len)

    return {
        "weights_gb_per_rank": round(weights_gb, 3),
        "runtime_overhead_gb": round(runtime_overhead_gb, 3),
        "usable_hbm_gb": round(usable_hbm_gb, 3),
        "kv_avail_gb_per_rank": round(kv_avail_gb, 3),
        "kv_bytes_per_token_per_rank": round(kv_bytes_per_token, 1),
        "max_kv_tokens_per_rank": max_kv_tokens,
        "target_max_seq_len": target_max_seq_len,
        "max_batch_at_target_seq": max_batch_at_target_seq,
        "weight_hbm_fraction": round((weights_gb + runtime_overhead_gb) / hw.hbm_capacity_gb, 4),
    }


def query_ascend_stream_available_num() -> Optional[int]:
    """L0.5 runtime probe: query remaining Ascend ACL Streams via `aclrtGetStreamAvailableNum`.

    Tries official CANN Python binding `acl.rt.get_stream_available_num()` first, then falls back
    to `ctypes` `libascendcl.so:aclrtGetStreamAvailableNum`. Returns None cleanly on non-NPU hosts.
    """
    # 1. Official CANN Python ACL API (acl.rt.get_stream_available_num)
    try:
        import acl  # type: ignore

        if hasattr(acl, "rt") and hasattr(acl.rt, "get_stream_available_num"):
            res = acl.rt.get_stream_available_num()
            if isinstance(res, tuple) and len(res) >= 2:
                count, ret = res[0], res[1]
                if int(ret) == 0:
                    return int(count)
            elif isinstance(res, int) and res >= 0:
                return int(res)
    except Exception:
        pass

    # 2. Direct ctypes fallback to libascendcl.so: aclError aclrtGetStreamAvailableNum(uint32_t *streamCount)
    try:
        import ctypes

        for lib_name in ("libascendcl.so", "libascendcl.so.1"):
            try:
                lib = ctypes.CDLL(lib_name)
                fn = lib.aclrtGetStreamAvailableNum
                fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
                fn.restype = ctypes.c_int
                cnt = ctypes.c_uint32(0)
                ret = fn(ctypes.byref(cnt))
                if ret == 0:
                    return int(cnt.value)
            except OSError:
                continue
    except Exception:
        pass

    return None


def probe_live_npu_hardware(hw: HardwareSpec) -> Tuple[HardwareSpec, Optional[TopologyInfo]]:
    """Probe real Ascend NPU topology via npu-smi, HBM bandwidth via torch_npu, and L0.5 Stream budget."""
    topo: Optional[TopologyInfo] = None
    try:
        proc = subprocess.run(
            ["npu-smi", "info", "-t", "topo"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and "NPU" in proc.stdout:
            topo = parse_npu_smi_topo(proc.stdout, source="npu-smi-live")
    except (FileNotFoundError, subprocess.SubprocessError):
        topo = None

    try:
        import torch
        import torch_npu  # type: ignore  # noqa: F401

        if torch.npu.is_available():
            dev = torch.device("npu:0")
            props = torch.npu.get_device_properties(0)
            hw.hbm_capacity_gb = round(props.total_memory / (1024**3), 2)
            # 256 MB copy microbench (read + write = 512 MB HBM traffic)
            n_elems = 64 * 1024 * 1024
            src = torch.empty(n_elems, dtype=torch.float32, device=dev)
            dst = torch.empty_like(src)
            for _ in range(5):
                dst.copy_(src)
            torch.npu.synchronize()
            iters = 30
            t0 = time.perf_counter()
            for _ in range(iters):
                dst.copy_(src)
            torch.npu.synchronize()
            dt = time.perf_counter() - t0
            bytes_moved = iters * 2 * n_elems * 4
            hw.hbm_bw_measured_gbs = round((bytes_moved / dt) / 1e9, 2)

            # L0.5 runtime stream budget probe via aclrtGetStreamAvailableNum
            avail_streams = query_ascend_stream_available_num()
            if avail_streams is not None and avail_streams > 0:
                hw.streams_available = avail_streams
                hw.static_graph_budget_source = "live_probed_l05_streams"
            if hasattr(torch.npu, "mem_get_info"):
                free_b, _ = torch.npu.mem_get_info(0)
                hw.graph_hbm_available_mb = round((free_b / (1024**2)) * 0.15, 2)
    except Exception:
        pass

    return hw, topo


def run_l0_probe(
    out_dir: str | Path,
    model_preset: str = "qwen3-30b-a3b",
    topo_preset: str = "910b2c_4card_2x2",
    topo_file: Optional[str] = None,
    live_npu: bool = False,
    target_max_seq_len: int = 4096,
    graph_capacity_json: Optional[str] = None,
) -> Dict[str, object]:
    """Execute Node S0 (L0) and write `00_hw_profile.json`."""
    hw = HardwareSpec()
    model = load_model_spec(model_preset)
    topo: Optional[TopologyInfo] = None

    live_topo_ok = False
    if live_npu:
        hw, topo = probe_live_npu_hardware(hw)
        live_topo_ok = topo is not None and topo.source == "npu-smi-live"
    live_bw_ok = hw.hbm_bw_measured_gbs is not None

    # Optional ingestion of live L0.5 graph capacity probe (`scripts/probe_aclgraph_capacity_910b.py`)
    if graph_capacity_json:
        import json

        cap_blob = json.loads(Path(graph_capacity_json).read_text(encoding="utf-8"))
        if cap_blob.get("streams_available") is not None:
            hw.streams_available = int(cap_blob["streams_available"])
        if cap_blob.get("streams_per_graph") is not None:
            hw.streams_per_graph = max(1, int(cap_blob["streams_per_graph"]))
        if cap_blob.get("graph_hbm_available_mb") is not None:
            hw.graph_hbm_available_mb = float(cap_blob["graph_hbm_available_mb"])
        if cap_blob.get("graph_hbm_base_mb_per_graph") is not None:
            hw.graph_hbm_base_mb_per_graph = float(cap_blob["graph_hbm_base_mb_per_graph"])
        if cap_blob.get("graph_hbm_per_slot_mb") is not None:
            hw.graph_hbm_per_slot_mb = float(cap_blob["graph_hbm_per_slot_mb"])
        if cap_blob.get("max_verified_graphs") is not None:
            hw.max_static_graphs = int(cap_blob["max_verified_graphs"])
        hw.static_graph_budget_source = "live_probed_l05"

    if topo is None:
        if topo_file:
            topo = parse_npu_smi_topo(Path(topo_file).read_text(encoding="utf-8"), source=topo_file)
        else:
            if topo_preset not in TOPO_PRESET_TEXTS:
                raise ValueError(
                    f"Unknown topo_preset '{topo_preset}'. Choices: {sorted(TOPO_PRESET_TEXTS)}"
                )
            topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS[topo_preset], source=f"preset:{topo_preset}")

    # Baseline single-card BF16 & W8A8 capacity bounds for G0 quick visibility
    cap_bf16_tp1 = compute_capacity_roofline(
        model, PrecisionSpec(name="bf16", attn_weight_bits=16, attn_act_bits=16, moe_weight_bits=16, moe_act_bits=16),
        hw, tp=1, target_max_seq_len=target_max_seq_len,
    )
    cap_w8a8_tp1 = compute_capacity_roofline(
        model, PrecisionSpec(name="w8a8"), hw, tp=1, target_max_seq_len=target_max_seq_len,
    )

    missing_live: List[str] = []
    if live_npu:
        if not live_topo_ok:
            missing_live.append("npu-smi live topology")
        if not live_bw_ok:
            missing_live.append("torch_npu live HBM bandwidth")

    profile = {
        "schema_version": "1.2",
        "node": "S0",
        "probe_provenance": {
            "live_requested": bool(live_npu),
            "live_topo_ok": live_topo_ok,
            "live_bw_ok": live_bw_ok,
            "live_streams_ok": hw.streams_available is not None,
            "missing_live_items": missing_live,
            "source": "live_npu" if (live_topo_ok and live_bw_ok) else topo.source,
        },
        "l05_graph_resource_budget": {
            "budget_source": hw.static_graph_budget_source,
            "conservative_fallback_max_graphs": hw.max_static_graphs,
            "streams_available": hw.streams_available,
            "streams_per_graph": hw.streams_per_graph,
            "graph_hbm_available_mb": hw.graph_hbm_available_mb,
            "graph_hbm_base_mb_per_graph": hw.graph_hbm_base_mb_per_graph,
            "graph_hbm_per_slot_mb": hw.graph_hbm_per_slot_mb,
            "note": (
                "Probed live on Ascend NPU via aclrtGetStreamAvailableNum / graph capture probe."
                if hw.static_graph_budget_source != "conservative_unprobed_fallback"
                else "Conservative unprobed experimental budget (7); NOT a fixed Ascend 910B2C hardware ceiling. Run scripts/probe_aclgraph_capacity_910b.py to calibrate true Stream & HBM budgets."
            ),
        },
        "hardware": to_dict(hw),
        "topology": to_dict(topo),
        "model": to_dict(model),
        "capacity_baselines": {
            "single_card_bf16_tp1": cap_bf16_tp1,
            "single_card_w8a8_tp1": cap_w8a8_tp1,
        },
        "msprof_reconciliation_cmds": [
            "msprof --application=\"<cmd>\" --sys-hardware-mem=on --aic-metrics=Memory",
            "msprof --application=\"<cmd>\" --aic-metrics=L2Cache",
            "msprof --application=\"<cmd>\" --aic-metrics=PipeUtilization",
        ],
    }
    save_json(Path(out_dir) / "00_hw_profile.json", profile)
    return profile
