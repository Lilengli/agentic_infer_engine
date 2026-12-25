"""Extensible Exact-Architecture Technique Registry, Dependency/Conflict Solver & Decision Matrix.

HARD INVARIANT (Exact-Architecture / Semantics-Preserving Rule):
  This registry ONLY accepts system, hardware, reuse, parallelism, scheduling, exact
  mathematical equivalence, rejection-sampled lossless speculative decoding, and
  gate-controlled standard quantization techniques. Any technique that modifies model
  architecture or approximates/prunes Exact Attention semantics (e.g. Sparse Attention,
  Token Eviction, Layer Skipping, Pruning) is strictly rejected at registration time!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from hw_opt_framework.kv_cache_planner import KVCacheWorkloadConfig, evaluate_kv_cache_and_radix_tree
from hw_opt_framework.schemas import (
    HardwareSpec,
    ModelSpec,
    ParallelPlan,
    PrecisionSpec,
    TopologyInfo,
    load_json,
    save_json,
    to_dict,
)
from hw_opt_framework.spec_decode import SpecDecodeConfig, evaluate_speculative_decoding


L0_PHYSICAL_AXES = (
    "Q_weight",
    "Q_kv",
    "Q_act",
    "N_tokens_steps",
    "Util_dispatch",
    "T_comm_imbalance",
)


@dataclass
class EvaluationContext:
    """Unified L0-L5 context passed to every registered Technique Card."""

    hw: HardwareSpec
    topo: TopologyInfo
    model: ModelSpec
    precision: PrecisionSpec
    parallel: ParallelPlan
    scenario: str
    batch_local: int
    mean_seq_len: int
    max_seq_len: int
    kv_cfg: KVCacheWorkloadConfig
    spec_cfg: SpecDecodeConfig
    lossless_only: bool = False
    is_mla_native: bool = False
    # Precomputed quantitative sub-solvers
    kv_eval: Dict[str, Any] = field(default_factory=dict)
    sd_eval: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TechniqueDecision:
    """Per-technique verdict in `01b_technique_matrix.json`."""

    tech_id: str
    name: str
    axis: str
    status: str  # "ADOPTED" | "REJECTED" | "BLOCKED"
    semantics: str  # "exact_lossless" | "precision_gated_quant"
    predicted_benefit: str
    reason: str
    cascade_layers: List[str] = field(default_factory=list)
    cascade_actions: List[str] = field(default_factory=list)
    requires: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    synergizes: List[str] = field(default_factory=list)
    priority: int = 50


@dataclass
class TechniqueCard:
    """Declarative plugin card for a verified architecture-preserving optimization technique."""

    tech_id: str
    name: str
    axis: str
    semantics: str  # "exact_lossless" | "precision_gated_quant"
    modifies_model_architecture: bool  # MUST be False!
    requires: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    synergizes: List[str] = field(default_factory=list)
    cascade_layers: List[str] = field(default_factory=list)
    priority: int = 50
    evaluator: Optional[Callable[[EvaluationContext], Tuple[str, str, str, List[str]]]] = None


class TechniqueRegistry:
    """Extensible catalog of verified exact-architecture inference optimization techniques."""

    def __init__(self) -> None:
        self._cards: Dict[str, TechniqueCard] = {}

    def register(self, card: TechniqueCard) -> None:
        if card.modifies_model_architecture:
            raise ValueError(
                f"ARCHITECTURE INVARIANT VIOLATION: '{card.tech_id}' modifies model architecture/semantics. "
                "Only architecture-preserving system/hardware/reuse techniques are permitted in this registry!"
            )
        if card.axis not in L0_PHYSICAL_AXES:
            raise ValueError(f"Unknown L0 axis '{card.axis}'. Allowed: {L0_PHYSICAL_AXES}")
        if card.semantics not in ("exact_lossless", "precision_gated_quant"):
            raise ValueError(f"Invalid semantics '{card.semantics}' for '{card.tech_id}'.")
        self._cards[card.tech_id] = card

    def all_cards(self) -> List[TechniqueCard]:
        return list(self._cards.values())

    def get(self, tech_id: str) -> TechniqueCard:
        return self._cards[tech_id]


def _build_default_registry() -> TechniqueRegistry:
    """Register all 24 verified architecture-preserving mainstream system/reuse techniques."""
    reg = TechniqueRegistry()

    # =========================================================================
    # Axis 1: Q_weight (Weight Memory Traffic — Zero Architecture Mutation)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="weight_prelayout_packing",
            name="Offline Weight Packing & Alignment (wqkv/w_gate_up/[E,K,N]/128B)",
            axis="Q_weight",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L1", "L2"],
            priority=95,
            evaluator=lambda ctx: (
                "ADOPTED",
                "1.15x-1.30x GEMM HBM BW efficiency + fewer launches",
                "Always beneficial lossless offline layout transform (packed wqkv, w_gate_up, 128B alignment).",
                ["Pack QKV & GateUp projections offline; align MoE weights to [E, K, N] 32B/128B boundaries."],
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="moe_sparse_expert_compaction",
            name="MoE Zero-Token Expert Compaction (IndexedGEMV / CompactGroupedGMM)",
            axis="Q_weight",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L2", "L4"],
            priority=92,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "1.3x-4.6x MoE speedup (skips 60%-94% empty experts with 100% exact Top-K)",
                    f"MoE model (E={ctx.model.num_experts}, K={ctx.model.num_experts_per_tok}): skips inactive experts without changing routing.",
                    ["Select IndexedCubeGemv (low B) / CompactGroupedCubeGemm (mid B) around B_cross."],
                )
                if ctx.model.is_moe
                else (
                    "REJECTED",
                    "N/A",
                    "Dense model (num_experts=1); MoE expert compaction does not apply.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="standard_weight_act_quant",
            name="Standard Module-Granularity Quantization (W8A8 / W4A8 / FP8)",
            axis="Q_weight",
            semantics="precision_gated_quant",
            modifies_model_architecture=False,
            cascade_layers=["L1", "L0", "L3"],
            priority=80,
            evaluator=lambda ctx: (
                (
                    "BLOCKED",
                    "0x (blocked by lossless_only)",
                    "lossless_only=True: keeping native BF16 weights with zero quantization.",
                    [],
                )
                if ctx.lossless_only
                else (
                    (
                        "ADOPTED",
                        f"~{16 / min(ctx.precision.attn_weight_bits, ctx.precision.moe_weight_bits):.1f}x weight DRAM & capacity reduction",
                        f"Precision '{ctx.precision.name}' active; keeps router/norms/lm_head BF16 and passes G1/G4 3-level accuracy gate.",
                        ["Inject Quant/Dequant nodes into L0 Ring DAG so L3 fuses them with SwiGLU/RMSNorm."],
                    )
                    if (ctx.precision.attn_weight_bits < 16 or ctx.precision.moe_weight_bits < 16)
                    else (
                        "REJECTED",
                        "N/A (native BF16 selected)",
                        "Precision preset is native BF16; weights fit current parallelism cleanly without quantization.",
                        [],
                    )
                )
            ),
        )
    )

    # =========================================================================
    # Axis 2: Q_kv (KV Cache Governance & Exact Algebraic Equivalence)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="paged_attention",
            name="PagedAttention (Physical KV Block Management + 910B2C block_size)",
            axis="Q_kv",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            conflicts=["contiguous_kv_layout"],
            cascade_layers=["L0", "L2", "L4"],
            priority=90,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    f"Eliminates {ctx.kv_eval['contiguous_ext_waste_pct']}% ext waste (block_size={ctx.kv_eval['optimal_block_size']})",
                    ctx.kv_eval["paged_reason"],
                    [ctx.kv_eval["cascade_reoptimization"].get("L0_L4_kv_pool", ""), ctx.kv_eval["cascade_reoptimization"].get("L2_decode_attn", "")],
                )
                if ctx.kv_eval["use_paged_attention"]
                else (
                    "REJECTED",
                    "N/A",
                    ctx.kv_eval["paged_reason"],
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="contiguous_kv_layout",
            name="Contiguous Fixed-Stride KV Layout (Zero Block-Table Indirection)",
            axis="Q_kv",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            conflicts=["paged_attention"],
            cascade_layers=["L2", "L4"],
            priority=60,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Lowest Decode Attn latency (zero block_table lookup)",
                    ctx.kv_eval["paged_reason"],
                    ["Allocate static contiguous KV pool; bind contiguous KV scatter & decode kernels."],
                )
                if not ctx.kv_eval["use_paged_attention"]
                else (
                    "REJECTED",
                    "N/A",
                    "Superseded by PagedAttention due to fragmentation, HBM pressure, Radix Tree, or long context.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="mla_weight_absorption",
            name="Native MLA Matrix-Associativity Absorption (DeepSeek Exact Identity)",
            axis="Q_kv",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L1", "L2", "L4"],
            priority=95,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "~10x-20x KV cache compression via exact (Q*W_UK^T)*C_KV associativity",
                    "Native MLA architecture detected: absorbs W_UK/W_UV mathematically with zero semantic change.",
                    ["Cache compressed latent C_KV instead of expanded K/V; absorb W_UK into Q projection."],
                )
                if ctx.is_mla_native
                else (
                    "REJECTED",
                    "N/A",
                    f"Model '{ctx.model.name}' uses standard GQA/MHA (not native MLA); architecture kept untouched.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="kv_cache_quant_c8",
            name="KV Cache INT8/FP8 Quantization (KV-C8, Precision-Gated)",
            axis="Q_kv",
            semantics="precision_gated_quant",
            modifies_model_architecture=False,
            cascade_layers=["L1", "L2", "L4"],
            priority=75,
            evaluator=lambda ctx: (
                (
                    "BLOCKED",
                    "0x (blocked by lossless_only)",
                    "lossless_only=True: retaining BF16 KV cache.",
                    [],
                )
                if ctx.lossless_only
                else (
                    (
                        "ADOPTED",
                        "2x KV capacity & ~1.8x long-context Decode Attention BW gain",
                        f"Enabled via kv_cache_bits={ctx.precision.kv_cache_bits} or long_context (max_S={ctx.max_seq_len} >= 16384).",
                        ["Quantize K/V in kv_scatter; run fused dequant inside PagedAttention/FlashDecoding."],
                    )
                    if (ctx.precision.kv_cache_bits <= 8 or ctx.max_seq_len >= 16384 or ctx.scenario == "long_context")
                    else (
                        "REJECTED",
                        "N/A",
                        f"Short/medium context (max_S={ctx.max_seq_len} < 16384) with ample KV headroom ({ctx.parallel.kv_avail_gb_per_rank}GB).",
                        [],
                    )
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="kv_offload_swap",
            name="Exact KV Cache Tiered Offload / Swap (Host DRAM / SSD)",
            axis="Q_kv",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            requires=["paged_attention"],
            cascade_layers=["L4"],
            priority=65,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Prevents OOM preemption & preserves long-horizon exact KV without dropping tokens",
                    f"Target concurrency B={ctx.batch_local} approaches/exceeds HBM KV cap (max_B={ctx.parallel.max_batch_at_target_seq}) or ultra-long context.",
                    ["Enable async H2D/D2H page swap with Swap-vs-Recompute L0.4 threshold."],
                )
                if (ctx.batch_local > ctx.parallel.max_batch_at_target_seq or ctx.max_seq_len >= 32768)
                else (
                    "REJECTED",
                    "N/A",
                    f"Active KV fits cleanly inside HBM (B={ctx.batch_local} <= max_B={ctx.parallel.max_batch_at_target_seq}).",
                    [],
                )
            ),
        )
    )

    # =========================================================================
    # Axis 3: Q_act (Activation Traffic & Exact Kernel Fusion)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="l3_periodic_ring_fusion",
            name="L3 Periodic Ring DAG Fusion (Intra-Layer + Cross-Layer Tail->Head)",
            axis="Q_act",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L3", "L2"],
            priority=96,
            evaluator=lambda ctx: (
                "ADOPTED",
                "1.5x-2.2x fewer kernel launches & up to 60% peak activation memory drop",
                "Always beneficial exact operator fusion solved via L3 DP under UB/L1 SRAM bounds.",
                ["Run `search-l3` on Periodic Ring DAG; implement only DP-selected multi-op subgraphs."],
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="flash_attention_and_split_kv",
            name="Exact FlashAttention & Split-KV FlashDecoding (Online Softmax)",
            axis="Q_act",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L2", "L4"],
            priority=95,
            evaluator=lambda ctx: (
                "ADOPTED",
                "O(S) HBM activation memory; Split-KV saturates all 48 AIV at small B / long S_kv",
                "Exact online-softmax attention; L4.2 selects Split-KV vs Non-Split GQA per (B, S_kv) regime.",
                ["Dispatch SplitKV_FlashDecoding when B*N_kv < 48 and S_kv >= 2048; NonSplit GQA otherwise."],
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="cv_mix_and_n_buffering",
            name="1:2 AIC-AIV CV-Mix Pipelining & N-Stage Multi-Buffering (N_buf=2..4)",
            axis="Q_act",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L2"],
            priority=90,
            evaluator=lambda ctx: (
                "ADOPTED",
                "Hides MTE2/Vector latency inside Cube execution; enforces tile-level sync hygiene",
                "Core Ascend 910B2C micro-architecture matching 24 AIC : 48 AIV hardware ratio.",
                ["Use symmetric 2-way AIV split per AIC tile; co-tune N_buf in {2,3,4} & Tile under UB/L1 cap."],
            ),
        )
    )

    # =========================================================================
    # Axis 4: N_tokens_steps (Exact Computation Reuse & Lossless Speculation)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="prefill_radix_tree",
            name="Prefill Radix Tree (Exact Cross-Request Prefix KV Cache + LPM)",
            axis="N_tokens_steps",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            requires=["paged_attention"],
            conflicts=["shared_prefix_kv_clone"],
            synergizes=["radix_aware_dp_routing"],
            cascade_layers=["L2", "L4", "L5"],
            priority=88,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    f"~{ctx.kv_eval['predicted_prefill_ttft_speedup']}x Prefill TTFT speedup (exact prefix reuse)",
                    ctx.kv_eval["prefix_reason"],
                    [
                        v
                        for k, v in ctx.kv_eval["cascade_reoptimization"].items()
                        if k in ("L2_prefill_attn", "L4_prefill_scheduler", "L5_dp_routing")
                    ],
                )
                if ctx.kv_eval["prefix_reuse_mode"] == "radix_tree"
                else (
                    "REJECTED",
                    "N/A",
                    ctx.kv_eval["prefix_reason"],
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="shared_prefix_kv_clone",
            name="Intra-Batch Shared-Prefix KV Clone (1->G Static Wave Reuse)",
            axis="N_tokens_steps",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            conflicts=["prefill_radix_tree"],
            cascade_layers=["L4"],
            priority=82,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    f"~{ctx.kv_eval['predicted_prefill_ttft_speedup']}x Prefill speedup across G={ctx.kv_cfg.batch_shared_group_size} trajectories",
                    ctx.kv_eval["prefix_reason"],
                    [ctx.kv_eval["cascade_reoptimization"].get("L4_prefill_scheduler", "")],
                )
                if ctx.kv_eval["prefix_reuse_mode"] == "static_clone"
                else (
                    "REJECTED",
                    "N/A",
                    "Not an intra-batch 1->G static-sharing wave (or handled by global Radix Tree).",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="speculative_decoding",
            name="Speculative Decoding (Target Rejection-Sampled Exact Lossless)",
            axis="N_tokens_steps",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            synergizes=["paged_attention"],
            cascade_layers=["L0", "L1", "L2", "L3", "L4", "L5"],
            priority=85,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    f"{ctx.sd_eval['predicted_speedup']:.2f}x decode speedup (K*={ctx.sd_eval['optimal_k']}, tau={ctx.sd_eval['mean_accepted_tokens']})",
                    ctx.sd_eval["decision_reason"],
                    [
                        f"Verify Graph [B, {ctx.sd_eval['verify_len']}], MultiQuery Verify Attn, O(1) KV rollback.",
                        f"Bucket auto-bypass above B_sd_max={ctx.sd_eval['max_beneficial_batch']}; re-run L3 at T_eff={ctx.batch_local * ctx.sd_eval['verify_len']}.",
                    ],
                )
                if ctx.sd_eval.get("active", False)
                else (
                    "REJECTED" if ctx.spec_cfg.draft_source != "none" else "BLOCKED",
                    "N/A",
                    ctx.sd_eval.get("decision_reason", "Speculative Decoding inactive."),
                    [],
                )
            ),
        )
    )

    # =========================================================================
    # Axis 5: Util_dispatch (Execution Graph, Shape Shaping & Scheduling)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="static_graph_and_dp_bucketing",
            name="Full-Layer Static Graph Capture (ACLGraph <= G_max) & VarLen DP Bucketing",
            axis="Util_dispatch",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L4"],
            priority=98,
            evaluator=lambda ctx: (
                "ADOPTED",
                "Eliminates 30%-60% Host launch bubbles while keeping PadWaste <= 15%",
                f"Mandatory on Ascend 910B2C within max_static_graphs={ctx.hw.max_static_graphs} ceiling.",
                ["Capture DP-optimal buckets <= G_max with Zero D2H Sync; enforce B_cross boundary."],
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="continuous_batching_chunked_prefill",
            name="Continuous Batching & Token-Budget Chunked Prefill Shaping",
            axis="Util_dispatch",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L4"],
            priority=86,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Eliminates P99 ITL prefill stalls & shapes ragged GEMMs to fixed Token-Budget",
                    f"Scenario '{ctx.scenario}' requires concurrent Prefill/Decode SLA balance.",
                    ["Pack ragged prefill chunks into fixed Token-Budget (1024-2048 tokens) for aligned Cube tiles."],
                )
                if ctx.scenario in ("enterprise", "long_context")
                else (
                    "REJECTED",
                    "N/A",
                    f"Scenario '{ctx.scenario}' prefers direct unchunked Prefill (avoids chunk overhead on short/wave prompts).",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="bucket_boundary_slot_compaction",
            name="O(1) Bucket-Boundary KV Slot Compaction (Straggler PadWaste Killer)",
            axis="Util_dispatch",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L4"],
            priority=84,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Cuts long-tail PadWaste from ~50% -> <10% at <0.2ms/move cost",
                    f"Multi-request scenario '{ctx.scenario}' experiences asynchronous completion slot holes.",
                    ["Relocate high-index active slots only when active count crosses a smaller bucket boundary."],
                )
                if ctx.scenario in ("rl_rollout", "enterprise", "long_context") and ctx.batch_local > 4
                else (
                    "REJECTED",
                    "N/A",
                    "Ultra-low concurrency (B <= 4): slot fragmentation is negligible.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="in_place_weight_refit",
            name="In-Place Zero-Recapture Weight Refit (RL Rollout Hot Reload)",
            axis="Util_dispatch",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L4"],
            priority=80,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "~50ms full 48-layer weight refresh with ZERO ACLGraph recapture",
                    "Post-Training RL Rollout requires frequent policy weight updates between waves.",
                    ["Keep static device pointers immutable and copy updated weights in-place."],
                )
                if ctx.scenario == "rl_rollout"
                else (
                    "REJECTED",
                    "N/A",
                    f"Online serving scenario '{ctx.scenario}' does not perform periodic RL weight refits.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="multi_step_async_scheduling",
            name="Multi-Step Async Execution & Host-Device Loop Overlap",
            axis="Util_dispatch",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L4"],
            priority=85,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Hides Python scheduler/sampling overhead inside device execution shadow",
                    f"High ROI for low-batch/RL regimes (B={ctx.batch_local}) where Host dispatch latency is visible.",
                    ["Overlap next-step metadata & sampling with current ACLGraph replay."],
                )
                if ctx.scenario in ("low_batch", "rl_rollout") or ctx.batch_local <= 16
                else (
                    "REJECTED",
                    "N/A",
                    "Large-batch step latency dominates Host loop; standard 1-step async suffices.",
                    [],
                )
            ),
        )
    )

    # =========================================================================
    # Axis 6: T_comm_imbalance (Multi-Card Topology, Parallelism & Routing)
    # =========================================================================
    reg.register(
        TechniqueCard(
            tech_id="topology_aware_dp_tp_pp",
            name="Topology-Aware Island Placement (DP > Intra-Island TP > Inter-Island PP)",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L5", "L0"],
            priority=99,
            evaluator=lambda ctx: (
                "ADOPTED",
                f"DP={ctx.parallel.dp}xTP={ctx.parallel.tp}xPP={ctx.parallel.pp} (zero slow-link TP/EP, zero cross-DP lockstep)",
                ctx.parallel.rationale,
                [f"Bind HCCL_IF_BASE_PORT={ctx.parallel.hccl_base_ports} and per-device CPU NUMA affinity."],
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="context_parallelism_ring_ulysses",
            name="Context Parallelism (Exact Ring / Ulysses Multi-Card Attention)",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L5", "L2"],
            priority=78,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Linearly scales ultra-long Exact Attention Prefill & KV memory across HCCS island",
                    f"Ultra-long context (max_S={ctx.max_seq_len} >= 32768) with multi-card HCCS island available.",
                    ["Shard sequence dimension across intra-island ranks using Ulysses All-to-All or Ring Attention."],
                )
                if (ctx.max_seq_len >= 32768 and max(len(i) for i in ctx.topo.hccs_islands) >= 2)
                else (
                    "REJECTED",
                    "N/A",
                    f"Context length (max_S={ctx.max_seq_len} < 32768) or single-card topology does not justify CP comm.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="dual_batch_overlap_pingpong",
            name="Dual-Batch Overlap (Ping-Pong Comm-Compute Dual-Stream Masking)",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L5", "L4"],
            priority=76,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Hides 30%-60% of large-message TP AllReduce / EP All-to-All behind concurrent compute",
                    f"TP={ctx.parallel.tp} > 1 with sufficient concurrency/prefill tokens (B={ctx.batch_local}) to split into 2 micro-batches.",
                    ["Split token batch into Half-0/Half-1 on dual streams overlapping AllReduce with GEMM/Attn."],
                )
                if (ctx.parallel.tp > 1 and (ctx.batch_local >= 16 or ctx.scenario == "enterprise"))
                else (
                    "REJECTED",
                    "N/A",
                    "TP=1 (zero AllReduce) or tiny batch where splitting half-batches hurts Cube utilization.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="pd_disaggregation",
            name="Prefill-Decode Disaggregation (Heterogeneous P/D Pool Separation)",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            requires=["paged_attention"],
            cascade_layers=["L5", "L4"],
            priority=74,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Eliminates Prefill->Decode interference; independent P (Compute) & D (BW) parallelism",
                    f"Cluster has {ctx.topo.num_devices} >= 8 devices with long-input dual-SLA workload.",
                    ["Split HCCS islands into Prefill (high DP) and Decode (high BW) pools with layer-pipelined KV xfer."],
                )
                if (ctx.topo.num_devices >= 8 and ctx.mean_seq_len >= 2048 and ctx.scenario in ("enterprise", "long_context"))
                else (
                    "BLOCKED" if ctx.topo.num_devices < 8 else "REJECTED",
                    "N/A",
                    f"Only {ctx.topo.num_devices} devices (<8) or short inputs (mean_S={ctx.mean_seq_len}): co-located Chunked Prefill preserves full Decode BW.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="radix_aware_dp_routing",
            name="Radix-Aware Multi-Dimensional DP Load Routing (Prefix Affinity + Load Balance)",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L5"],
            priority=88,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "Keeps replica imbalance <= 10% and preserves Radix Tree hit rate across DP replicas",
                    f"Multi-replica DP={ctx.parallel.dp} > 1: replaces blind round-robin with active-token + prefix-affinity scoring (or LPT for RL).",
                    ["Route by Score(r) = w1*KV_ActiveLoad + w2*PendingPrefill - w3*PrefixCacheHit."],
                )
                if ctx.parallel.dp > 1
                else (
                    "REJECTED",
                    "N/A",
                    "Single DP replica (DP=1); cross-replica routing not needed.",
                    [],
                )
            ),
        )
    )
    reg.register(
        TechniqueCard(
            tech_id="vocab_sharded_local_sampling",
            name="Vocab-Sharded Local Top-K & Exact Full-Vocab logsumexp Reduction",
            axis="T_comm_imbalance",
            semantics="exact_lossless",
            modifies_model_architecture=False,
            cascade_layers=["L5", "L4"],
            priority=89,
            evaluator=lambda ctx: (
                (
                    "ADOPTED",
                    "100x less logits comm & zero giant [B, V] host transfer (100% exact logprob)",
                    f"Large vocabulary V={ctx.model.vocab_size} (TP={ctx.parallel.tp}): computes exact local Top-K + logsumexp inside ACLGraph.",
                    ["Keep LM-Head sharded; reduce only scalar max/logsumexp + Top-K candidates across TP."],
                )
                if (ctx.parallel.tp > 1 or ctx.scenario == "rl_rollout" or ctx.sd_eval.get("active", False))
                else (
                    "REJECTED",
                    "N/A",
                    "TP=1 standard greedy/top-k decode without RL logprob or SpecDecode multi-token verify.",
                    [],
                )
            ),
        )
    )
    return reg


DEFAULT_REGISTRY = _build_default_registry()


def resolve_technique_matrix(
    ctx: EvaluationContext,
    registry: Optional[TechniqueRegistry] = None,
) -> Dict[str, object]:
    """Evaluate ALL registered techniques, resolve REQUIRES/CONFLICTS/SYNERGIZES, and output full Decision Matrix."""
    reg = registry or DEFAULT_REGISTRY
    cards = reg.all_cards()
    decisions: Dict[str, TechniqueDecision] = {}

    # 1. Run each card's quantitative evaluator
    for card in cards:
        assert not card.modifies_model_architecture, f"Architecture mutation blocked: {card.tech_id}"
        assert card.evaluator is not None
        status, benefit, reason, actions = card.evaluator(ctx)
        decisions[card.tech_id] = TechniqueDecision(
            tech_id=card.tech_id,
            name=card.name,
            axis=card.axis,
            status=status,
            semantics=card.semantics,
            predicted_benefit=benefit,
            reason=reason,
            cascade_layers=list(card.cascade_layers),
            cascade_actions=[a for a in actions if a],
            requires=list(card.requires),
            conflicts=list(card.conflicts),
            synergizes=list(card.synergizes),
            priority=card.priority,
        )

    resolutions: List[str] = []

    # 2. Enforce CONFLICTS (keep higher priority card)
    for tid, dec in list(decisions.items()):
        if dec.status != "ADOPTED":
            continue
        for cid in dec.conflicts:
            if cid in decisions and decisions[cid].status == "ADOPTED":
                other = decisions[cid]
                if dec.priority >= other.priority:
                    other.status = "REJECTED"
                    other.reason = f"Conflict resolved: superseded by higher-priority '{tid}'."
                    other.cascade_actions = []
                    resolutions.append(f"CONFLICT: '{tid}' superseded '{cid}'.")
                else:
                    dec.status = "REJECTED"
                    dec.reason = f"Conflict resolved: superseded by higher-priority '{cid}'."
                    dec.cascade_actions = []
                    resolutions.append(f"CONFLICT: '{cid}' superseded '{tid}'.")
                    break

    # 3. Enforce REQUIRES (auto-promote required dependency if not BLOCKED; else block parent)
    for tid, dec in list(decisions.items()):
        if dec.status != "ADOPTED":
            continue
        for req_id in dec.requires:
            if req_id not in decisions:
                dec.status = "BLOCKED"
                dec.reason = f"Missing required technique '{req_id}' in registry."
                resolutions.append(f"REQUIRES_FAIL: '{tid}' blocked (missing '{req_id}').")
                continue
            req_dec = decisions[req_id]
            if req_dec.status == "BLOCKED":
                dec.status = "BLOCKED"
                dec.reason = f"Required dependency '{req_id}' is BLOCKED ({req_dec.reason})."
                dec.cascade_actions = []
                resolutions.append(f"REQUIRES_FAIL: '{tid}' blocked because '{req_id}' is BLOCKED.")
            elif req_dec.status != "ADOPTED":
                req_dec.status = "ADOPTED"
                req_dec.reason = f"Auto-enabled via REQUIRES dependency from '{tid}'."
                resolutions.append(f"REQUIRES_AUTO_ENABLE: '{tid}' pulled in '{req_id}'.")
                # Deactivate any conflicts of the newly pulled-in dependency
                for cid in req_dec.conflicts:
                    if cid in decisions and decisions[cid].status == "ADOPTED":
                        decisions[cid].status = "REJECTED"
                        decisions[cid].reason = f"Disabled due to auto-enabled '{req_id}' (required by '{tid}')."
                        decisions[cid].cascade_actions = []
                        resolutions.append(f"CONFLICT: auto-enabled '{req_id}' disabled '{cid}'.")

    # 4. Record active SYNERGIZES notes
    for tid, dec in decisions.items():
        if dec.status != "ADOPTED":
            continue
        for syn_id in dec.synergizes:
            if syn_id in decisions and decisions[syn_id].status == "ADOPTED":
                resolutions.append(f"SYNERGY_ACTIVE: '{tid}' <-> '{syn_id}'.")

    # 5. Aggregate cascade actions grouped by L0..L5
    cascade_by_layer: Dict[str, List[str]] = {f"L{i}": [] for i in range(6)}
    for dec in decisions.values():
        if dec.status != "ADOPTED":
            continue
        for act in dec.cascade_actions:
            tag_layer = dec.cascade_layers[0] if dec.cascade_layers else "L4"
            cascade_by_layer.setdefault(tag_layer, []).append(f"[{dec.tech_id}] {act}")

    # Verify zero unresolved conflicts or unsatisfied requires
    unresolved_violations: List[str] = []
    for tid, dec in decisions.items():
        if dec.status != "ADOPTED":
            continue
        for req_id in dec.requires:
            if req_id not in decisions or decisions[req_id].status != "ADOPTED":
                unresolved_violations.append(f"Unsatisfied REQUIRES: {tid} -> {req_id}")
        for cid in dec.conflicts:
            if cid in decisions and decisions[cid].status == "ADOPTED":
                unresolved_violations.append(f"Unresolved CONFLICT: {tid} <-> {cid}")

    ordered_matrix = [
        to_dict(d)
        for d in sorted(decisions.values(), key=lambda x: (L0_PHYSICAL_AXES.index(x.axis), -x.priority))
    ]
    adopted = [d["tech_id"] for d in ordered_matrix if d["status"] == "ADOPTED"]
    rejected = [d["tech_id"] for d in ordered_matrix if d["status"] == "REJECTED"]
    blocked = [d["tech_id"] for d in ordered_matrix if d["status"] == "BLOCKED"]

    return {
        "schema_version": "1.0",
        "node": "S1b",
        "exact_architecture_invariant": True,
        "total_registered_techniques": len(cards),
        "summary_counts": {
            "ADOPTED": len(adopted),
            "REJECTED": len(rejected),
            "BLOCKED": len(blocked),
        },
        "adopted_ids": adopted,
        "rejected_ids": rejected,
        "blocked_ids": blocked,
        "dependency_resolutions": resolutions,
        "unresolved_violations": unresolved_violations,
        "kv_cache_and_radix_analysis": ctx.kv_eval,
        "speculative_decoding_analysis": ctx.sd_eval,
        "cascade_actions_by_layer": cascade_by_layer,
        "decision_matrix": ordered_matrix,
    }


def run_technique_matrix_planning(
    run_dir: str | Path,
    scenario: str = "enterprise",
    kv_cfg: Optional[KVCacheWorkloadConfig] = None,
    spec_cfg: Optional[SpecDecodeConfig] = None,
    lossless_only: bool = False,
    is_mla_native: bool = False,
    registry: Optional[TechniqueRegistry] = None,
) -> Dict[str, object]:
    """Run full 24-technique exact-architecture decision matrix and save `01b_technique_matrix.json`."""
    rdir = Path(run_dir)
    prof = load_json(rdir / "00_hw_profile.json")
    p1 = load_json(rdir / "01_parallel_plan.json")
    p2 = load_json(rdir / "02_precision_dag.json")

    hw = HardwareSpec(**prof["hardware"])
    topo = TopologyInfo(**prof["topology"])
    model = ModelSpec(**prof["model"])
    parallel = ParallelPlan(**p1["parallel_plan"])
    precision = PrecisionSpec(**p2["precision"])
    ds = p2.get("dag_summary", {})
    batch_local = int(ds.get("batch_local", 16))
    mean_seq_len = int(ds.get("seq_len", 1024))
    max_seq_len = int(prof["capacity_baselines"]["single_card_w8a8_tp1"]["target_max_seq_len"])

    eff_spec = spec_cfg or SpecDecodeConfig(mode="off")
    sd_eval = evaluate_speculative_decoding(
        hw=hw,
        model=model,
        precision=precision,
        parallel=parallel,
        batch_local=batch_local,
        seq_len=mean_seq_len,
        cfg=eff_spec,
    )

    eff_kv = kv_cfg or KVCacheWorkloadConfig(
        mean_seq_len=mean_seq_len,
        max_seq_len=max_seq_len,
        batch_shared_group_size=8 if scenario == "rl_rollout" else 1,
        spec_decode_active=bool(sd_eval.get("active", False)),
    )
    eff_kv.spec_decode_active = bool(sd_eval.get("active", False))
    kv_eval = evaluate_kv_cache_and_radix_tree(
        hw=hw,
        model=model,
        precision=precision,
        parallel=parallel,
        batch_local=batch_local,
        cfg=eff_kv,
    )

    ctx = EvaluationContext(
        hw=hw,
        topo=topo,
        model=model,
        precision=precision,
        parallel=parallel,
        scenario=scenario,
        batch_local=batch_local,
        mean_seq_len=eff_kv.mean_seq_len,
        max_seq_len=eff_kv.max_seq_len,
        kv_cfg=eff_kv,
        spec_cfg=eff_spec,
        lossless_only=lossless_only,
        is_mla_native=is_mla_native,
        kv_eval=kv_eval,
        sd_eval=sd_eval,
    )
    matrix = resolve_technique_matrix(ctx, registry=registry)
    save_json(rdir / "01b_technique_matrix.json", matrix)
    return matrix
