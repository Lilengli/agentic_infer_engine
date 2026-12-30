"""Structured state-bus schemas for the L0-L5 Agent Hardware Optimization Framework."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


STATE_FILES = {
    "S0": "00_hw_profile.json",
    "S1": "01_parallel_plan.json",
    "S2": "02_precision_dag.json",
    "S3": "03_fusion_plan.json",
    "S4": "04_kernel_bench.json",
    "S5": "04_kernel_bench.json",
    "S6": "05_runtime_config.json",
    "S7": "06_e2e_audit_report.json",
}


@dataclass
class HardwareSpec:
    """Physical hardware capabilities (zero empirical fitting constants)."""

    name: str = "Ascend-910B2C"
    num_aic: int = 24
    num_aiv: int = 48
    # Peak compute (first-principles spec, overridable by calibration)
    cube_bf16_tflops: float = 320.0
    cube_int8_tops: float = 640.0
    vec_fp32_tflops: float = 11.06  # 48 AIV * 1.8 GHz * 64 FP32 * 2 FMA
    vec_bf16_tflops: float = 22.12  # 48 AIV * 1.8 GHz * 128 BF16 * 2 FMA
    # Two-level memory model (L0.2): DRAM <-> On-Chip SRAM (L2 recorded for msprof reconciliation only)
    hbm_capacity_gb: float = 60.96
    hbm_bw_gbs: float = 1600.0
    hbm_bw_measured_gbs: Optional[float] = None
    ub_bytes: int = 192 * 1024
    l1_bytes: int = 512 * 1024
    l2_bytes: int = 192 * 1024 * 1024
    l2_bw_gbs: float = 4000.0
    sram_usable_fraction: float = 0.85
    # Ascend 910B2C Stars task dispatch, disaggregated AIC<->AIV FFTS+ sync,
    # layout burst-efficiency ([E,K,N] strided vs [E,N,K] contiguous), & MoE compact-group overhead
    kernel_launch_overhead_us: float = 1.2
    cv_mix_ffts_sync_us: float = 1.5
    kn_layout_bw_efficiency: float = 0.90
    moe_compact_group_overhead_us: float = 10.0
    # Runtime resource budgets (L0.5 — dynamically probed at runtime, NOT fixed hardware constants!)
    # `max_static_graphs=7` is strictly a conservative unprobed fallback until live L0.5 probing
    # (`aclrtGetStreamAvailableNum` + HBM delta measurement) calibrates the true resource budget.
    max_static_graphs: int = 7
    static_graph_budget_source: str = "conservative_unprobed_fallback"
    streams_available: Optional[int] = None
    streams_per_graph: int = 1
    graph_hbm_available_mb: Optional[float] = None
    graph_hbm_base_mb_per_graph: float = 0.0
    graph_hbm_per_slot_mb: float = 0.0
    hccl_default_base_port: int = 60000
    hccl_port_stride: int = 100
    # Interconnect Hockney alpha-beta parameters: (alpha_us, bw_gbs)
    link_params: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "HCCS": {"alpha_us": 12.0, "bw_gbs": 180.0},
            "PIX": {"alpha_us": 35.0, "bw_gbs": 28.0},
            "PXB": {"alpha_us": 45.0, "bw_gbs": 24.0},
            "PHB": {"alpha_us": 60.0, "bw_gbs": 22.0},
            "SYS": {"alpha_us": 140.0, "bw_gbs": 14.0},
            "ROCE": {"alpha_us": 180.0, "bw_gbs": 20.0},
            "NA": {"alpha_us": 200.0, "bw_gbs": 10.0},
        }
    )

    @property
    def effective_hbm_bw_gbs(self) -> float:
        return self.hbm_bw_measured_gbs if self.hbm_bw_measured_gbs else self.hbm_bw_gbs


@dataclass
class TopologyInfo:
    """Multi-card physical interconnect topology parsed from npu-smi info -t topo."""

    devices: List[str]
    link_matrix: Dict[str, Dict[str, str]]
    hccs_islands: List[List[str]]
    cpu_affinity: Dict[str, str]
    is_asymmetric: bool
    source: str = "preset"

    @property
    def num_devices(self) -> int:
        return len(self.devices)


@dataclass
class ModelSpec:
    """Transformer / MoE architectural specification."""

    name: str
    num_layers: int
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    # MoE parameters (num_experts == 1 implies Dense FFN)
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 0
    dense_intermediate_size: int = 0
    # Real-weight routing skew factor (Real_UniqExp / Uniform_Theory_UniqExp)
    moe_routing_skew_ratio: float = 0.80

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 1

    @property
    def ffn_intermediate_size(self) -> int:
        return self.moe_intermediate_size if self.is_moe else self.dense_intermediate_size


@dataclass
class PrecisionSpec:
    """L1 module-granularity mixed-precision & layout configuration."""

    name: str = "w8a8"
    attn_weight_bits: int = 8
    attn_act_bits: int = 8
    moe_weight_bits: int = 8
    moe_act_bits: int = 8
    router_norm_bits: int = 16
    lm_head_bits: int = 16
    kv_cache_bits: int = 16
    quant_scheme: str = "modelslim_w8a8_dynamic"
    weight_layout: str = "packed_wqkv_wgateup_ekn_aligned128"
    moe_layout: str = "nk"  # "nk" ([E,N,K] burst-contiguous, bw_eff=1.0) | "kn" ([E,K,N] strided, bw_eff=kn_layout_bw_efficiency)
    moe_dispatch_policy: str = "auto"  # "auto" | "indexed" (B*K reads, 0 group overhead) | "compact" (UniqE reads + group overhead)
    use_real_weights: bool = True


@dataclass
class ParallelPlan:
    """S1 (L5.1) topology-aware parallelism skeleton."""

    dp: int
    tp: int
    pp: int
    ep: int
    replica_device_groups: List[List[str]]
    intra_group_worst_link: str
    crosses_slow_link: bool
    hccl_base_ports: List[int]
    numa_bindings: Dict[str, str]
    weights_gb_per_rank: float
    kv_avail_gb_per_rank: float
    peak_mem_fraction: float
    max_batch_at_target_seq: int
    warnings: List[str] = field(default_factory=list)
    rationale: str = ""


@dataclass
class OpNode:
    """Single operator node inside the Periodic Ring Transformer(+MoE) DAG."""

    op_id: int
    name: str
    stage: str  # "attn_pre", "attn", "attn_post", "moe", "ffn", "comm"
    unit: str  # "AIC", "AIV", "CV_MIX", "COMM", "ATTN_BARRIER", "MOE_ROUTE_BARRIER"
    is_barrier: bool
    weight_bytes: int
    in_act_bytes: int
    out_act_bytes: int
    extra_read_bytes: int = 0  # residual / KV cache / router indices
    cube_flops: float = 0.0
    vec_flops: float = 0.0
    cube_dtype: str = "bf16"
    vec_dtype: str = "fp32"
    k_tile: int = 8
    sram_tile_bytes: int = 16 * 1024
    sram_kind: str = "UB"  # "UB" or "L1"
    n_buf: int = 2
    comm_bytes: int = 0
    comm_collective: str = "none"
    predecessors: List[int] = field(default_factory=list)
    successors: List[int] = field(default_factory=list)
    is_wrap_edge_out: bool = False
    is_gemm: bool = False
    keep_out_in_dram: bool = False  # e.g. multi-consumer / skip connection output live outside single consumer
    blocks_upstream_gemm_fuse: bool = False  # e.g. cross-expert token reduction cannot fuse directly into multi-core GEMM
    parallel_split: str = "m_split"  # "m_split" (row/token partitioned) | "n_split" (output-col partitioned across AICs)
    reduction_kind: str = "elementwise"  # "elementwise" | "head_wise" | "full_row_reduce" | "cross_expert_reduce"
    bw_efficiency: float = 1.0  # Layout DMA burst efficiency (1.0 for contiguous [E,N,K], <1.0 for strided [E,K,N])
    extra_overhead_us: float = 0.0  # Fixed non-HBM micro-op overhead (e.g. MoE compact sort/metadata kernel)
    produced_tensors: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""


@dataclass
class FusedSubgraphSpec:
    """An optimal fused subgraph selected by L3 Periodic Ring DAG search."""

    group_id: int
    op_ids: List[int]
    op_names: List[str]
    crosses_layer_boundary: bool
    unit: str
    sram_kind: str
    n_buf: int
    sram_working_set_bytes: int
    dram_bytes_unfused: int
    dram_bytes_fused: int
    dram_saved_bytes: int
    peak_act_bytes_unfused: int
    peak_act_bytes_fused: int
    t_op_us: float
    t_mem_us: float
    t_cube_us: float
    t_vec_us: float
    dominant_bound: str
    t_launch_us: float = 0.0
    cv_mix_sync_us: float = 0.0
    l2_handoff_bytes: int = 0


@dataclass
class GateCheckItem:
    """Single verifiable check inside a Hard Gate (G0-G6)."""

    name: str
    passed: bool
    observed: str
    threshold: str
    detail: str = ""


@dataclass
class GateResult:
    """Structured verdict for a Hard Gate (G0-G6)."""

    gate_id: str
    passed: bool
    checks: List[GateCheckItem]
    rollback_target: Optional[str] = None
    remediation: List[str] = field(default_factory=list)


@dataclass
class DiagnosisResult:
    """Output of the closed-loop bottleneck diagnosis router (G6)."""

    converged: bool
    primary_bottleneck: str
    rollback_node: Optional[str]
    layer_tag: str
    evidence: Dict[str, Any]
    recommended_actions: List[str]


def to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, list):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def save_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(to_dict(payload), f, indent=2, ensure_ascii=False)
    return p


def load_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
