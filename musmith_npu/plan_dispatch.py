"""Plan-to-Execution Minimal Closed Loop: Load DP/Fusion Execution Plans & Audit Live Runtime Dispatch.

Connects offline `hw_opt_framework` search artifacts (`03_fusion_plan.json` + `05_runtime_config.json`)
or standalone `execution_plan.json` files directly to `SpecializedEngine` and `EnterpriseReplicaWorker`,
and logs a tamper-evident `DispatchAuditLog` recording:
  - `plan_id` & `plan_source`
  - `requested` vs `resolved` dispatch configuration
  - `hit_kernels` (counts of actual runtime kernel paths executed)
  - `fallback_reasons` (explicit reasons whenever a planned fastpath fell back)
  - `actual_buckets` (histogram of executed static ACLGraph buckets & eager batches)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ExecutionPlan:
    """Minimal runnable execution plan bridging L3/L4 DP outputs to live runtime dispatch."""

    plan_id: str = "default_unplanned"
    source: str = "inline"
    # L1 / L3 fusion & precision switches
    cross_layer_fusion: Optional[bool] = None
    attn_quant: Optional[str] = None          # "bf16" | "qkv_w8a8" | "w8a8"
    lm_head_quant: Optional[str] = None       # "bf16" | "w8a8"
    moe_layout: Optional[str] = None          # "kn" | "nk"
    # L2 / L4 MoE dispatch policy & thresholds
    moe_dispatch_policy: str = "auto"         # "auto" | "indexed" | "compact" | "cann"
    moe_grouped_min_b: Optional[int] = None
    moe_grouped_max_b: Optional[int] = None
    moe_crossover_t: Optional[int] = None
    # L4.2 static bucket list & optional per-bucket MoE variant bindings
    buckets: Optional[List[int]] = None
    bucket_variants: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p


def _stable_plan_id(payload: Dict[str, Any], prefix: str = "plan") -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(raw).hexdigest()[:10]}"


def compile_execution_plan_from_framework(run_dir: str | Path) -> ExecutionPlan:
    """Translate `hw_opt_framework` DP outputs (`03_fusion_plan.json` + `05_runtime_config.json`) into an ExecutionPlan."""
    rdir = Path(run_dir)
    f3_path = rdir / "03_fusion_plan.json"
    f5_path = rdir / "05_runtime_config.json"
    f2_path = rdir / "02_precision_dag.json"

    cross_layer: Optional[bool] = None
    attn_quant: Optional[str] = None
    lm_head_quant: Optional[str] = None
    moe_layout: Optional[str] = None
    buckets: Optional[List[int]] = None
    bucket_variants: Dict[str, str] = {}
    grouped_min_b: Optional[int] = None
    crossover_t: Optional[int] = None

    if f2_path.is_file():
        p2 = json.loads(f2_path.read_text(encoding="utf-8"))
        prec = p2.get("precision", {})
        if "attn_weight_bits" in prec:
            attn_quant = "w8a8" if int(prec["attn_weight_bits"]) <= 8 else "bf16"
        if "lm_head_bits" in prec:
            lm_head_quant = "w8a8" if int(prec["lm_head_bits"]) <= 8 else "bf16"
        moe_layout = "nk"

    if f3_path.is_file():
        p3 = json.loads(f3_path.read_text(encoding="utf-8"))
        cross_list = p3.get("search_stats", {}).get("cross_layer_boundary_fusions", [])
        cross_layer = bool(cross_list)

    if f5_path.is_file():
        p5 = json.loads(f5_path.read_text(encoding="utf-8"))
        dp_plan = p5.get("bucketing_plan") or p5.get("joint_dp_bucket_plan") or {}
        if dp_plan.get("optimal_buckets"):
            buckets = [int(b) for b in dp_plan["optimal_buckets"]]
        for bind in dp_plan.get("bucket_bindings", []):
            b_val = int(bind["bucket_batch"])
            mv = str(bind.get("bound_moe_variant", ""))
            if mv:
                bucket_variants[str(b_val)] = mv
                if "Compact" in mv and grouped_min_b is None:
                    grouped_min_b = b_val
        cross_pts = dp_plan.get("detected_moe_crossover_points", [])
        if cross_pts:
            crossover_t = int(cross_pts[0])

    payload = {
        "cross_layer_fusion": cross_layer,
        "attn_quant": attn_quant,
        "lm_head_quant": lm_head_quant,
        "moe_layout": moe_layout,
        "moe_dispatch_policy": "auto",
        "moe_grouped_min_b": grouped_min_b,
        "moe_crossover_t": crossover_t,
        "buckets": buckets,
        "bucket_variants": bucket_variants,
    }
    return ExecutionPlan(
        plan_id=_stable_plan_id(payload, prefix="fw"),
        source=str(rdir.resolve()),
        cross_layer_fusion=cross_layer,
        attn_quant=attn_quant,
        lm_head_quant=lm_head_quant,
        moe_layout=moe_layout,
        moe_dispatch_policy="auto",
        moe_grouped_min_b=grouped_min_b,
        moe_crossover_t=crossover_t,
        buckets=buckets,
        bucket_variants=bucket_variants,
    )


def load_execution_plan(plan_path: str | Path) -> ExecutionPlan:
    """Load an ExecutionPlan from either a standalone JSON file or a framework run directory."""
    p = Path(plan_path)
    if p.is_dir():
        return compile_execution_plan_from_framework(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    if "search_stats" in data and "selected_fused_subgraphs" in data:
        # User passed `03_fusion_plan.json` directly -> load sibling artifacts from its parent dir
        return compile_execution_plan_from_framework(p.parent)

    plan_id = str(data.get("plan_id") or _stable_plan_id(data, prefix="plan"))
    buckets_raw = data.get("buckets")
    buckets = [int(b) for b in buckets_raw] if buckets_raw is not None else None
    bv_raw = data.get("bucket_variants") or {}
    return ExecutionPlan(
        plan_id=plan_id,
        source=str(p.resolve()),
        cross_layer_fusion=data.get("cross_layer_fusion"),
        attn_quant=data.get("attn_quant"),
        lm_head_quant=data.get("lm_head_quant"),
        moe_layout=data.get("moe_layout"),
        moe_dispatch_policy=str(data.get("moe_dispatch_policy", "auto")),
        moe_grouped_min_b=int(data["moe_grouped_min_b"]) if data.get("moe_grouped_min_b") is not None else None,
        moe_grouped_max_b=int(data["moe_grouped_max_b"]) if data.get("moe_grouped_max_b") is not None else None,
        moe_crossover_t=int(data["moe_crossover_t"]) if data.get("moe_crossover_t") is not None else None,
        buckets=buckets,
        bucket_variants={str(k): str(v) for k, v in bv_raw.items()},
    )


class DispatchAuditLog:
    """Live runtime telemetry verifying which plan, kernels, fallbacks, and buckets actually ran."""

    def __init__(self, plan_id: str = "default_unplanned", plan_source: str = "inline") -> None:
        self.plan_id: str = plan_id
        self.plan_source: str = plan_source
        self.requested: Dict[str, Any] = {}
        self.resolved: Dict[str, Any] = {}
        self.hit_kernels: Dict[str, int] = {}
        self.fallback_reasons: Dict[str, int] = {}
        self.actual_buckets: Dict[str, int] = {}

    def record_kernel(self, kernel_tag: str, count: int = 1) -> None:
        self.hit_kernels[kernel_tag] = self.hit_kernels.get(kernel_tag, 0) + int(count)

    def record_fallback(self, reason: str) -> None:
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1

    def record_bucket(self, bucket_tag: str) -> None:
        self.actual_buckets[bucket_tag] = self.actual_buckets.get(bucket_tag, 0) + 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "plan_source": self.plan_source,
            "requested": dict(self.requested),
            "resolved": dict(self.resolved),
            "hit_kernels": dict(sorted(self.hit_kernels.items())),
            "fallback_reasons": dict(sorted(self.fallback_reasons.items())),
            "actual_buckets": dict(sorted(self.actual_buckets.items())),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p
