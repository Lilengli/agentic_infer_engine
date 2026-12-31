#!/usr/bin/env python3
"""L0.5 Live Ascend 910B2C ACLGraph Resource Capacity Probe (Streams + HBM + Time + Parity).

Directly executes the 4x7 real-hardware capacity matrix recommended by independent L4 audit
on `Qwen3-30B-A3B` to replace the unprobed conservative fallback (`max_static_graphs=7`) with
true L0.5 runtime resource budgets (`S_available`, `streams_per_graph`, `M_graph(B)`):

  Configurations:
    1. TP1_W8A8_FULL       (TP=1, W8A8, whole-model 1 NPUGraph / bucket)
    2. TP2_BF16_FULL       (TP=2, BF16, whole-model 1 NPUGraph / bucket + HCCL AllReduce)
    3. TP1_W8A8_PIECEWISE  (TP=1, W8A8, vLLM-Ascend-style 49 piecewise NPUGraphs / bucket split around Attention)
    4. TP2_BF16_PIECEWISE  (TP=2, BF16, vLLM-Ascend-style 49 piecewise NPUGraphs / bucket split around Attention)

  Target bucket counts tested cumulatively per isolated config process:
    4, 7, 8, 12, 16, 24, 32

  Metrics recorded at every checkpoint (and upon any failure):
    - Remaining ACL Streams via `aclrtGetStreamAvailableNum` (before, after, delta)
    - HBM increment (PyTorch allocated, PyTorch reserved, AND device `mem_get_info` delta in MB)
    - Capture time (cumulative seconds & ms/bucket)
    - Actual succeeded buckets (and total live NPUGraph objects)
    - Replay correctness vs eager reference (exact greedy token match across sampled buckets)
    - Full exception + CANN error code + traceback on failure

  Also emits `l05_budget_<config>.json` ingestible directly by `hw_opt_framework.l0_modeler.run_l0_probe(..., graph_capacity_json=...)`.

Usage on Ascend 910B2C:
  source /tmp/musmith_ops_build/env.sh
  python3 -u scripts/probe_aclgraph_capacity_910b.py --tp1-device 2 --tp2-devices 2,4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw_opt_framework.l0_modeler import query_ascend_stream_available_num


CONFIG_SPECS: Dict[str, Dict[str, Any]] = {
    "TP1_W8A8_FULL": {"tp": 1, "quant": "w8a8", "mode": "full"},
    "TP2_BF16_FULL": {"tp": 2, "quant": "bf16", "mode": "full"},
    "TP1_W8A8_PIECEWISE": {"tp": 1, "quant": "w8a8", "mode": "piecewise"},
    "TP2_BF16_PIECEWISE": {"tp": 2, "quant": "bf16", "mode": "piecewise"},
}


def _mem_snapshot_mb(device_idx: int = 0) -> Dict[str, Optional[float]]:
    import torch

    out: Dict[str, Optional[float]] = {
        "torch_allocated_mb": None,
        "torch_reserved_mb": None,
        "device_free_mb": None,
        "device_used_mb": None,
    }
    if hasattr(torch, "npu") and torch.npu.is_available():
        out["torch_allocated_mb"] = round(torch.npu.memory_allocated(device_idx) / (1024**2), 2)
        out["torch_reserved_mb"] = round(torch.npu.memory_reserved(device_idx) / (1024**2), 2)
        if hasattr(torch.npu, "mem_get_info"):
            free_b, total_b = torch.npu.mem_get_info(device_idx)
            out["device_free_mb"] = round(free_b / (1024**2), 2)
            out["device_used_mb"] = round((total_b - free_b) / (1024**2), 2)
    return out


def _extract_cann_error_code(err_text: str) -> Optional[str]:
    m = re.search(r"\b(E[A-Z0-9]\d{4}|EZ\d{4}|EE\d{4}|EL\d{4}|ERR\d{5})\b", err_text)
    return m.group(1) if m else None


class _PiecewiseBucketGraphs:
    """vLLM-Ascend-style Piecewise ACLGraph capture splitting around every layer's Attention.

    For an L-layer model (L=48), captures L+1=49 piecewise NPUGraphs per bucket:
      - piece 0:      embedding + layer[0].pre_attn (RMSNorm + QKV + QKNorm + RoPE + KVScatter)
      - piece 1..L-1: layer[i-1].post_attn (OProj + AR + Add + Norm + MoE) + layer[i].pre_attn
      - piece L:      layer[L-1].post_attn + final_norm + lm_head_greedy
    Between piece i and piece i+1, `_varpos_decode_attention` executes eagerly outside the graph!
    """

    def __init__(self, worker: Any, b_bkt: int) -> None:
        import torch

        self.worker = worker
        self.b_bkt = b_bkt
        self.num_layers = len(worker.model.layers)
        dev = worker.device
        dtype = worker.model.dtype
        cfg = worker.cfg
        layer0 = worker.model.layers[0]

        self.token_ids = torch.zeros((b_bkt, 1), dtype=torch.long, device=dev)
        self.positions = torch.full((b_bkt,), worker.scratch_pos, dtype=torch.long, device=dev)
        self.out_tokens = torch.zeros((b_bkt,), dtype=torch.long, device=dev)

        # Static boundary buffers connecting piecewise graphs <-> eager Attention
        self.hidden_buf = torch.empty((b_bkt, 1, cfg.hidden_size), dtype=dtype, device=dev)
        self.residual_buf = torch.empty((b_bkt, 1, cfg.hidden_size), dtype=dtype, device=dev)
        self.q_buf = torch.empty((b_bkt, layer0.local_q_heads, 1, layer0.head_dim), dtype=dtype, device=dev)
        self.attn_out_buf = torch.empty((b_bkt, layer0.local_q_heads, 1, layer0.head_dim), dtype=dtype, device=dev)
        self.graphs: List[Any] = []

    def _run_pre_attn(self, layer_idx: int) -> None:
        import torch
        import torch.nn.functional as F
        from musmith_npu.attention import apply_rotary_pos_emb, fused_add_rms_norm, rms_norm
        from musmith_npu.kernels import get_kernel

        w = self.worker
        b_bkt = self.b_bkt
        layer = w.model.layers[layer_idx]
        if layer_idx == 0:
            hidden = F.embedding(self.token_ids, w.model.embed_tokens)
            normed, residual = fused_add_rms_norm(hidden, None, layer.input_layernorm_weight, layer.eps)
        else:
            normed, residual = fused_add_rms_norm(
                self.hidden_buf, self.residual_buf, layer.input_layernorm_weight, layer.eps
            )
        self.residual_buf.copy_(residual)

        qkv = layer._proj_qkv(normed)
        fused_varpos = get_kernel("fused_qk_norm_rope_kv_scatter_var_pos")
        if fused_varpos is not None and normed.device.type == "npu" and normed.dtype == torch.bfloat16:
            k_cache = w.kv_pool.k_cache[layer.layer_idx, :b_bkt]
            v_cache = w.kv_pool.v_cache[layer.layer_idx, :b_bkt]
            q = fused_varpos(
                qkv.view(b_bkt, -1),
                layer.q_norm_weight,
                layer.k_norm_weight,
                w.model.rotary.cos_cache,
                w.model.rotary.sin_cache,
                self.positions,
                k_cache,
                v_cache,
            )
        else:
            cos = w.model.rotary.cos_cache.index_select(0, self.positions).view(b_bkt, 1, 1, w.cfg.head_dim)
            sin = w.model.rotary.sin_cache.index_select(0, self.positions).view(b_bkt, 1, 1, w.cfg.head_dim)
            q, k, v = torch.split(qkv, [layer.q_local_dim, layer.kv_local_dim, layer.kv_local_dim], dim=-1)
            q = rms_norm(q.view(b_bkt, 1, layer.local_q_heads, layer.head_dim), layer.q_norm_weight, layer.eps).transpose(1, 2)
            k = rms_norm(k.view(b_bkt, 1, layer.local_kv_heads, layer.head_dim), layer.k_norm_weight, layer.eps).transpose(1, 2)
            v = v.view(b_bkt, 1, layer.local_kv_heads, layer.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            w.kv_pool.scatter_decode_varpos(layer.layer_idx, k, v, self.positions, b_bkt=b_bkt)
        self.q_buf.copy_(q)

    def _run_post_attn(self, layer_idx: int) -> None:
        from musmith_npu.attention import fused_add_rms_norm
        from musmith_npu.dist_utils import all_reduce_sum
        from enterprise_engine.worker import _forward_moe_regime2

        w = self.worker
        b_bkt = self.b_bkt
        layer = w.model.layers[layer_idx]
        attn_flat = self.attn_out_buf.transpose(1, 2).contiguous().view(b_bkt, 1, layer.q_local_dim)
        attn_out = layer._proj_o(attn_flat)
        attn_out = all_reduce_sum(attn_out, w.model.ctx)
        normed_moe, residual = fused_add_rms_norm(
            attn_out, self.residual_buf, layer.post_attention_layernorm_weight, layer.eps
        )
        self.residual_buf.copy_(residual)
        hidden = _forward_moe_regime2(
            layer.moe,
            normed_moe,
            w.moe_crossover_t,
            grouped_min_t=w.moe_grouped_min_t,
            grouped_max_t=w.moe_grouped_max_t,
            dispatch_policy=w.moe_dispatch_policy,
            bucket_variants=w.bucket_variants,
            audit_log=w.dispatch_audit,
        )
        self.hidden_buf.copy_(hidden)

    def _run_piece(self, piece_idx: int) -> None:
        from musmith_npu.attention import fused_add_rms_norm

        if piece_idx == 0:
            self._run_pre_attn(0)
        elif piece_idx < self.num_layers:
            self._run_post_attn(piece_idx - 1)
            self._run_pre_attn(piece_idx)
        else:
            self._run_post_attn(self.num_layers - 1)
            hidden, _ = fused_add_rms_norm(
                self.hidden_buf, self.residual_buf, self.worker.model.norm_weight, self.worker.cfg.rms_norm_eps
            )
            out = self.worker.model._lm_head_greedy(hidden[:, 0, :])
            self.out_tokens.copy_(out)

    def _run_eager_attn(self, layer_idx: int) -> None:
        from enterprise_engine.worker import _varpos_decode_attention

        w = self.worker
        b_bkt = self.b_bkt
        layer = w.model.layers[layer_idx]
        k_cache = w.kv_pool.k_cache[layer.layer_idx, :b_bkt]
        v_cache = w.kv_pool.v_cache[layer.layer_idx, :b_bkt]
        kv_bool_mask = w.slot_bool_mask[:b_bkt]
        kv_add_mask = w.slot_add_mask[:b_bkt] if w.slot_add_mask is not None else None
        out = _varpos_decode_attention(
            self.q_buf,
            k_cache,
            v_cache,
            kv_bool_mask=kv_bool_mask,
            kv_add_mask=kv_add_mask,
            num_q_heads=layer.local_q_heads,
            num_kv_heads=layer.local_kv_heads,
            head_dim=layer.head_dim,
            backend=w.attn_backend,
        )
        self.attn_out_buf.copy_(out)

    def capture(self) -> int:
        import torch

        # Warmup eager full pass twice before capturing piecewise graphs
        for _ in range(2):
            for p_idx in range(self.num_layers + 1):
                self._run_piece(p_idx)
                if p_idx < self.num_layers:
                    self._run_eager_attn(p_idx)
        torch.npu.synchronize()

        self.graphs = []
        for p_idx in range(self.num_layers + 1):
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                self._run_piece(p_idx)
            self.graphs.append(g)
            if p_idx < self.num_layers:
                self._run_eager_attn(p_idx)
        torch.npu.synchronize()
        return len(self.graphs)

    def replay(self, tok_list: List[int], pos_list: List[int]) -> List[int]:
        import torch

        b = self.b_bkt
        self.token_ids.copy_(torch.tensor(tok_list, dtype=torch.long).view(b, 1), non_blocking=False)
        self.positions.copy_(torch.tensor(pos_list, dtype=torch.long), non_blocking=False)
        idx_4d = self.positions.view(b, 1, 1, 1)
        self.worker.slot_bool_mask[:b].scatter_(3, idx_4d, False)
        if self.worker.slot_add_mask is not None:
            self.worker.slot_add_mask[:b].scatter_(3, idx_4d, 0.0)

        for p_idx, g in enumerate(self.graphs):
            g.replay()
            if p_idx < self.num_layers:
                self._run_eager_attn(p_idx)
        return self.out_tokens.tolist()


def _run_config_worker(args: argparse.Namespace) -> int:
    import torch
    from musmith_npu.config import Qwen3MoEConfig
    from musmith_npu.dist_utils import destroy_distributed, init_distributed, synchronize
    from musmith_npu.kernels import load_custom_kernels
    from musmith_npu.model import Qwen3MoEModel
    from musmith_npu.weights import load_qwen3_moe_weights
    from enterprise_engine.worker import EnterpriseReplicaWorker

    spec = CONFIG_SPECS[args.config_name]
    targets = sorted(int(x) for x in args.targets.split(",") if x.strip())
    max_target = max(targets)
    prefix_len = int(args.prefix_len)
    max_seq_len = int(args.max_seq_len)

    ctx = init_distributed()
    load_custom_kernels(verbose=False)
    cfg = Qwen3MoEConfig.from_pretrained(args.model_dir)
    model = Qwen3MoEModel(
        cfg=cfg,
        ctx=ctx,
        max_seq_len=max_seq_len,
        dtype=torch.bfloat16,
        quant=spec["quant"],
    )
    load_qwen3_moe_weights(
        model,
        args.model_dir,
        cfg,
        ctx,
        dtype=torch.bfloat16,
        quant=spec["quant"],
        verbose=False,
    )

    worker = EnterpriseReplicaWorker(
        model=model,
        cfg=cfg,
        max_slots=max_target + 2,
        max_graph_batch=max_target,
        max_seq_len=max_seq_len,
        buckets=list(range(1, max_target + 1)),
        use_aclgraph=(spec["mode"] == "full"),
    )

    # Populate real prefix KV so eager & replayed outputs exercise realistic attention states
    torch.manual_seed(2027)
    prompt = torch.randint(100, 10000, (1, prefix_len), dtype=torch.long, device=ctx.device)
    worker.reset_state()
    _ = worker.forward_chunk_prefill(prompt, slot_id=0, start_pos=0, compute_next_token=False)
    for s in range(1, max_target + 2):
        worker.kv_pool.clone_prefix_slots(0, [s], prefix_len)
    for s in range(max_target + 2):
        worker._init_slot_mask_after_prefill(s, prefix_len)
    synchronize(ctx)

    # Flush transient prefill caching-allocator blocks before baseline HBM reading
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    synchronize(ctx)

    # Baseline resource readings right before capturing any graph
    streams_base = query_ascend_stream_available_num()
    mem_base = _mem_snapshot_mb(ctx.local_rank)

    piecewise_store: Dict[int, _PiecewiseBucketGraphs] = {}
    succeeded_buckets: List[int] = []
    total_npugraphs = 0
    cum_capture_s = 0.0
    per_bucket_metrics: List[Dict[str, Any]] = []
    checkpoints: List[Dict[str, Any]] = []
    failure_info: Optional[Dict[str, Any]] = None

    def _verify_replay(sample_buckets: List[int]) -> Dict[str, Any]:
        if not sample_buckets:
            return {"checked": 0, "passed": False, "exact_match_pct": 0.0}
        matched = 0
        total_toks = 0
        for b in sample_buckets:
            tok_list = [200 + i for i in range(b)]
            pos_list = [prefix_len for _ in range(b)]
            # Eager reference (without mutating KV state permanently: same pos overwritten cleanly)
            tok_t = torch.tensor(tok_list, dtype=torch.long, device=ctx.device).view(b, 1)
            pos_t = torch.tensor(pos_list, dtype=torch.long, device=ctx.device)
            idx_4d = pos_t.view(b, 1, 1, 1)
            worker.slot_bool_mask[:b].scatter_(3, idx_4d, False)
            if worker.slot_add_mask is not None:
                worker.slot_add_mask[:b].scatter_(3, idx_4d, 0.0)
            eager_out = worker.forward_decode_varpos(tok_t, pos_t, b_bkt=b).tolist()
            synchronize(ctx)

            if spec["mode"] == "full":
                graph_out = worker.execute_decode_batch(b, True, tok_list, pos_list)
            else:
                graph_out = piecewise_store[b].replay(tok_list, pos_list)
            synchronize(ctx)
            for a, c in zip(eager_out, graph_out):
                total_toks += 1
                if int(a) == int(c):
                    matched += 1
        pct = 100.0 * matched / max(1, total_toks)
        return {
            "checked_buckets": sample_buckets,
            "matched_tokens": matched,
            "total_tokens": total_toks,
            "exact_match_pct": round(pct, 2),
            "passed": matched == total_toks,
        }

    # Capture bucket sizes 1..max_target incrementally, recording every requested target checkpoint!
    next_b = 1
    for tgt in targets:
        if failure_info is None:
            while next_b <= tgt:
                t_b0 = time.perf_counter()
                s_before = query_ascend_stream_available_num()
                m_before = _mem_snapshot_mb(ctx.local_rank)
                try:
                    if spec["mode"] == "full":
                        worker._get_or_init_bucket(next_b)
                        n_objs = 1
                    else:
                        pw = _PiecewiseBucketGraphs(worker, next_b)
                        n_objs = pw.capture()
                        piecewise_store[next_b] = pw
                    synchronize(ctx)
                    dt_b = time.perf_counter() - t_b0
                    cum_capture_s += dt_b
                    succeeded_buckets.append(next_b)
                    total_npugraphs += n_objs
                    s_after = query_ascend_stream_available_num()
                    m_after = _mem_snapshot_mb(ctx.local_rank)
                    per_bucket_metrics.append(
                        {
                            "bucket": next_b,
                            "npugraph_objs_added": n_objs,
                            "capture_s": round(dt_b, 3),
                            "streams_remaining": s_after,
                            "streams_delta": (s_before - s_after) if (s_before is not None and s_after is not None) else None,
                            "torch_alloc_delta_mb": round((m_after["torch_allocated_mb"] or 0.0) - (m_before["torch_allocated_mb"] or 0.0), 2),
                            "device_used_delta_mb": round((m_after["device_used_mb"] or 0.0) - (m_before["device_used_mb"] or 0.0), 2),
                        }
                    )
                    next_b += 1
                except Exception as exc:
                    err_tb = traceback.format_exc()
                    err_str = f"{type(exc).__name__}: {exc}"
                    failure_info = {
                        "failed_at_bucket": next_b,
                        "succeeded_before_failure": len(succeeded_buckets),
                        "total_npugraphs_before_failure": total_npugraphs,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "cann_error_code": _extract_cann_error_code(err_str + "\n" + err_tb),
                        "streams_remaining_at_failure": query_ascend_stream_available_num(),
                        "mem_at_failure_mb": _mem_snapshot_mb(ctx.local_rank),
                        "traceback": err_tb,
                    }
                    break

        s_now = query_ascend_stream_available_num()
        m_now = _mem_snapshot_mb(ctx.local_rank)
        # Verify replay correctness on up to 3 representative captured buckets (smallest, mid, largest)
        if succeeded_buckets and failure_info is None:
            sample_bkts = sorted({succeeded_buckets[0], succeeded_buckets[len(succeeded_buckets) // 2], succeeded_buckets[-1]})
            parity = _verify_replay(sample_bkts)
        else:
            parity = {"checked_buckets": [], "passed": False, "exact_match_pct": 0.0, "skipped_due_to_failure": failure_info is not None}

        ckpt = {
            "config": args.config_name,
            "target_graphs": tgt,
            "succeeded_graphs": len(succeeded_buckets),
            "total_npugraph_objects": total_npugraphs,
            "status": "PASS" if (len(succeeded_buckets) >= tgt and parity.get("passed", False)) else "FAIL",
            "streams_before": streams_base,
            "streams_remaining": s_now,
            "streams_consumed_total": (streams_base - s_now) if (streams_base is not None and s_now is not None) else None,
            "hbm_torch_alloc_delta_mb": round((m_now["torch_allocated_mb"] or 0.0) - (mem_base["torch_allocated_mb"] or 0.0), 2),
            "hbm_torch_reserved_delta_mb": round((m_now["torch_reserved_mb"] or 0.0) - (mem_base["torch_reserved_mb"] or 0.0), 2),
            "hbm_device_used_delta_mb": round((m_now["device_used_mb"] or 0.0) - (mem_base["device_used_mb"] or 0.0), 2),
            "capture_time_s": round(cum_capture_s, 3),
            "replay_parity": parity,
            "failure_info": failure_info,
        }
        checkpoints.append(ckpt)
        if ctx.is_main:
            print(
                f"  [{args.config_name}] target={tgt:2d} | ok={ckpt['succeeded_graphs']:2d} (objs={total_npugraphs:4d}) | "
                f"streams={s_now} (used={ckpt['streams_consumed_total']}) | "
                f"dHBM_dev={ckpt['hbm_device_used_delta_mb']:7.1f}MB (alloc={ckpt['hbm_torch_alloc_delta_mb']:6.1f}MB) | "
                f"cap={cum_capture_s:6.1f}s | parity={parity.get('exact_match_pct', 0.0):5.1f}% | {ckpt['status']}",
                flush=True,
            )

    if ctx.is_main:
        # Derive calibrated L0.5 graph resource budget JSON directly ingestible by hw_opt_framework!
        max_ok = len(succeeded_buckets)
        streams_used_final = (
            (streams_base - checkpoints[-1]["streams_remaining"])
            if (streams_base is not None and checkpoints[-1]["streams_remaining"] is not None)
            else None
        )
        streams_per_bkt = (
            max(1, round(streams_used_final / max_ok))
            if (streams_used_final is not None and max_ok > 0 and streams_used_final > 0)
            else (49 if spec["mode"] == "piecewise" else 1)
        )
        dev_delta_final = checkpoints[-1]["hbm_device_used_delta_mb"] or 0.0
        mem_per_graph_est = round(max(0.0, dev_delta_final / max(1, max_ok)), 2)

        l05_budget = {
            "config": args.config_name,
            "budget_source": "live_probed_l05",
            "streams_available": streams_base,
            "streams_per_graph": streams_per_bkt,
            "graph_hbm_available_mb": round((mem_base["device_free_mb"] or 0.0) * 0.50, 2),
            "graph_hbm_base_mb_per_graph": mem_per_graph_est,
            "graph_hbm_per_slot_mb": 0.0,
            "max_verified_graphs": max_ok,
        }
        out_payload = {
            "config": args.config_name,
            "spec": spec,
            "streams_before_capture": streams_base,
            "mem_before_capture_mb": mem_base,
            "checkpoints": checkpoints,
            "per_bucket_metrics": per_bucket_metrics,
            "l05_calibrated_budget": l05_budget,
        }
        Path(args.out_json).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        budget_path = Path(args.out_json).parent / f"l05_budget_{args.config_name}.json"
        budget_path.write_text(json.dumps(l05_budget, indent=2, ensure_ascii=False), encoding="utf-8")

    destroy_distributed()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Ascend 910B2C L0.5 ACLGraph Resource Capacity Probe")
    p.add_argument("--model-dir", type=str, default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B")
    p.add_argument(
        "--configs",
        type=str,
        default="TP1_W8A8_FULL,TP2_BF16_FULL,TP1_W8A8_PIECEWISE,TP2_BF16_PIECEWISE",
        help="Comma-separated subset of: TP1_W8A8_FULL,TP2_BF16_FULL,TP1_W8A8_PIECEWISE,TP2_BF16_PIECEWISE",
    )
    p.add_argument("--targets", type=str, default="4,7,8,12,16,24,32")
    p.add_argument("--prefix-len", type=int, default=256)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--tp1-device", type=str, default="0", help="Visible NPU ID for TP=1 configs")
    p.add_argument("--tp2-devices", type=str, default="0,1", help="Two HCCS-connected NPU IDs for TP=2 configs (e.g. 2,4)")
    p.add_argument("--master-port", type=int, default=29611)
    p.add_argument("--out-dir", type=str, default="/tmp/aclgraph_cap_910b")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config-name", type=str, default="", help=argparse.SUPPRESS)
    p.add_argument("--out-json", type=str, default="", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker:
        return _run_config_worker(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    all_results: Dict[str, Any] = {}

    for idx, cname in enumerate(cfg_names):
        if cname not in CONFIG_SPECS:
            raise ValueError(f"Unknown config '{cname}'. Choices: {sorted(CONFIG_SPECS)}")
        spec = CONFIG_SPECS[cname]
        out_json = out_dir / f"{cname}.json"
        env = os.environ.copy()
        if spec["tp"] == 1:
            env["ASCEND_RT_VISIBLE_DEVICES"] = args.tp1_device
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                "--config-name",
                cname,
                "--model-dir",
                args.model_dir,
                "--targets",
                args.targets,
                "--prefix-len",
                str(args.prefix_len),
                "--max-seq-len",
                str(args.max_seq_len),
                "--out-json",
                str(out_json),
            ]
        else:
            env["ASCEND_RT_VISIBLE_DEVICES"] = args.tp2_devices
            env["HCCL_IF_BASE_PORT"] = str(60000 + idx * 100)
            cmd = [
                "torchrun",
                "--nproc_per_node=2",
                f"--master_port={args.master_port + idx}",
                str(Path(__file__).resolve()),
                "--worker",
                "--config-name",
                cname,
                "--model-dir",
                args.model_dir,
                "--targets",
                args.targets,
                "--prefix-len",
                str(args.prefix_len),
                "--max-seq-len",
                str(args.max_seq_len),
                "--out-json",
                str(out_json),
            ]

        print(f"\n>>> [L0.5 Probe] Running {cname} (TP={spec['tp']}, {spec['quant']}, {spec['mode']}, devs={env['ASCEND_RT_VISIBLE_DEVICES']}) ...", flush=True)
        proc = subprocess.run(cmd, env=env, text=True)
        if out_json.exists():
            all_results[cname] = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            all_results[cname] = {"config": cname, "error": f"Worker exited with code {proc.returncode} without writing JSON."}

    # Print consolidated summary table
    print("\n" + "=" * 132)
    print("=== Ascend 910B2C L0.5 ACLGraph Capacity Probe Summary (Qwen3-30B-A3B) ===")
    print("=" * 132)
    print(
        f"{'Config':<20} | {'Tgt':>3} | {'OK':>3} | {'Objs':>5} | {'StrmRem':>8} | {'StrmUsed':>8} | {'dHBM_Dev':>9} | {'dHBM_Alc':>9} | {'Cap(s)':>6} | {'Parity':>7} | {'Status / Error'}"
    )
    print("-" * 132)
    for cname in cfg_names:
        blob = all_results.get(cname, {})
        for ck in blob.get("checkpoints", []):
            fi = ck.get("failure_info")
            err_tag = ""
            if fi:
                code = fi.get("cann_error_code") or fi.get("error_type") or "ERR"
                err_tag = f" ({code} @b={fi.get('failed_at_bucket')})"
            par_pct = ck.get("replay_parity", {}).get("exact_match_pct", 0.0)
            print(
                f"{cname:<20} | {ck['target_graphs']:3d} | {ck['succeeded_graphs']:3d} | {ck['total_npugraph_objects']:5d} | "
                f"{str(ck['streams_remaining']):>8} | {str(ck['streams_consumed_total']):>8} | "
                f"{ck['hbm_device_used_delta_mb']:7.1f}MB | {ck['hbm_torch_alloc_delta_mb']:7.1f}MB | "
                f"{ck['capture_time_s']:6.1f} | {par_pct:6.1f}% | {ck['status']}{err_tag}"
            )
    print("=" * 132)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved full L0.5 capacity probe summary -> {summary_path}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
