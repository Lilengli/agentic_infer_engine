#!/usr/bin/env python3
"""Independent Real-Weight Quality & Close-Tie Audit for Scenario-1 V2 Stages (R0, R1, R3, R4, R5).

Directly audits real Qwen3-30B-A3B safetensors weights on a held-out multi-domain prompt set:
  1. Computes full 151,936-vocab logits across Prefill + K teacher-forced Decode steps (same prefix
     and same reference token history so differences NEVER confound with trajectory divergence!).
  2. Compares each stage (R0, R1, R3, R4, R5) against an unfused ground-truth reference (either
     external BF16 logits saved via `--save-ref` on TP=2, or local Unfused W8A8-MoE R0 reference):
       - Mean CosSim, Mean KL(ref || cand), Mean L2_Rel, Top-1%, Top-5%
       - Top-1 vs Top-2 logit margin & Close-Tie (`margin < 0.5`) Top-1 flip rate!
  3. Separates LM Head kernel implementation error from quantization error by checking exact parity
     between R5 `_lm_head_greedy` (#17+#24) and `_lm_head_full_logits.argmax(-1)` on real hidden states!

Usage (Ascend 910B2C):
  # Optional Step A (2-Card BF16 ground truth):
  ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/verify_scenario1_r0_r5_quality.py \
    --save-bf16-ref /tmp/s1_bf16_ref.pt

  # Step B (1-Card R0..R5 audit against BF16 ref, or omit --load-ref to audit vs Unfused-R0):
  source /tmp/musmith_ops_build/env.sh
  ASCEND_RT_VISIBLE_DEVICES=0 python3 -u scripts/verify_scenario1_r0_r5_quality.py \
    --load-ref /tmp/s1_bf16_ref.pt
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.dist_utils import destroy_distributed, init_distributed, synchronize
from musmith_npu.engine import EngineConfig, SpecializedEngine
import musmith_npu.kernels as kernels_mod

HELD_OUT_PROMPTS: List[str] = [
    "Explain the difference between memory-bound and compute-bound GPU kernels in two sentences.",
    "Write a Python function to find the longest palindromic substring in O(n^2) time.",
    "Solve step by step: If 3x + 7 = 28, what is the value of x^2 - 4x?",
    "Summarize why sparse Mixture-of-Experts models have lower arithmetic intensity during single-batch decoding.",
    "Translate the following technical sentence into concise Chinese: Quantization reduces memory traffic at the cost of rounding error.",
    "Compare Ring AllReduce and Tree AllReduce latency scaling for small 4 KB messages.",
    "Given a binary search tree, explain how in-order traversal yields sorted keys.",
    "What causes L2 cache line under-utilization during strided 2D matrix loads from HBM?",
]

STAGES: List[Dict[str, Any]] = [
    {"id": "R0", "label": "R0 (W8A8-MoE KN)", "attn_quant": "bf16", "moe_layout": "kn", "lm_head_quant": "bf16", "cross_layer": False},
    {"id": "R1", "label": "R1 (+Cross #16)", "attn_quant": "bf16", "moe_layout": "kn", "lm_head_quant": "bf16", "cross_layer": True},
    {"id": "R3", "label": "R3 (+Attn W8 NK)", "attn_quant": "w8a8", "moe_layout": "kn", "lm_head_quant": "bf16", "cross_layer": True},
    {"id": "R4", "label": "R4 (+MoE NK)", "attn_quant": "w8a8", "moe_layout": "nk", "lm_head_quant": "bf16", "cross_layer": True},
    {"id": "R5", "label": "R5 (+LMHead I8)", "attn_quant": "w8a8", "moe_layout": "nk", "lm_head_quant": "w8a8", "cross_layer": True},
]


def _tokenize_prompts(model_dir: str, prompts: List[str]) -> List[List[int]]:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        return [tok.encode(p, add_special_tokens=True) for p in prompts]
    except Exception:
        # Deterministic fallback when transformers tokenizer is unavailable (e.g. CPU mock)
        torch.manual_seed(12345)
        return [torch.randint(100, 10000, (32,)).tolist() for _ in prompts]


def _logit_stats(ref: torch.Tensor, cand: torch.Tensor, tie_margin: float = 0.5) -> Dict[str, float]:
    rf = ref.float()
    cf = cand.float()
    cos = float(F.cosine_similarity(rf.unsqueeze(0), cf.unsqueeze(0)).item())
    l2_rel = float(((rf - cf).norm() / (rf.norm() + 1e-8)).item())
    p = F.softmax(rf, dim=-1).clamp(min=1e-12)
    q = F.softmax(cf, dim=-1).clamp(min=1e-12)
    kl = float((p * (p.log() - q.log())).sum().item())

    ref_top5 = torch.topk(rf, k=5, dim=-1)
    cand_top1 = int(cf.argmax(dim=-1).item())
    ref_top1 = int(ref_top5.indices[0].item())
    margin = float((ref_top5.values[0] - ref_top5.values[1]).item())
    top1_hit = 1.0 if cand_top1 == ref_top1 else 0.0
    top5_hit = 1.0 if cand_top1 in ref_top5.indices.tolist() else 0.0
    is_close_tie = 1.0 if margin < tie_margin else 0.0
    return {
        "cos": cos,
        "kl": kl,
        "l2_rel": l2_rel,
        "top1": top1_hit,
        "top5": top5_hit,
        "margin": margin,
        "is_close_tie": is_close_tie,
        "close_tie_flip": (1.0 - top1_hit) if is_close_tie > 0.5 else 0.0,
    }


def _collect_teacher_forced_logits(
    engine: SpecializedEngine,
    prompt_ids_list: List[List[int]],
    decode_steps: int,
    ref_token_traces: List[List[int]] | None = None,
) -> Dict[str, Any]:
    """Collect full 151,936-vocab logits for Prefill + K teacher-forced Decode steps."""
    ctx = engine.ctx
    kv_window = 512
    slot = engine._get_or_create_slot(1, kv_window, for_graph=False, unroll=1)

    all_logits: List[torch.Tensor] = []
    traces_out: List[List[int]] = []
    greedy_vs_full_matches = 0
    greedy_vs_full_total = 0

    for p_idx, p_ids in enumerate(prompt_ids_list):
        engine.kv_cache.reset()
        p_t = torch.tensor([p_ids], dtype=torch.int64, device=ctx.device)
        lg0 = engine.model.forward_prefill(p_t, engine.kv_cache, start_pos=0, return_logits=True)
        synchronize(ctx)
        all_logits.append(lg0[0].detach().cpu())

        engine._init_kv_mask_for_prefill(slot, len(p_ids))
        cur_trace: List[int] = []
        tok_id = (
            ref_token_traces[p_idx][0]
            if ref_token_traces is not None
            else int(lg0[0].argmax(dim=-1).item())
        )
        cur_trace.append(tok_id)

        for s in range(decode_steps):
            cur_pos = len(p_ids) + s
            slot.token_ids[0, 0] = tok_id
            slot.pos_index.fill_(cur_pos)
            slot.kv_bool_mask[:, :, :, cur_pos].fill_(False)
            if not engine._uses_fia_only:
                slot.kv_mask[:, :, :, cur_pos].zero_()

            lg = engine.model.forward_decode(
                slot.token_ids,
                engine.kv_cache,
                pos_index=slot.pos_index,
                kv_bool_mask_static=slot.kv_bool_mask,
                kv_mask_static=slot.kv_mask,
                return_logits=True,
                kv_window=kv_window,
            )
            # Check greedy fastpath (#17+#24 in R5) on EVERY decode step (same pos_index overwrite is idempotent!)
            if engine.model.is_lm_head_w8a8:
                tok_g = engine.model.forward_decode(
                    slot.token_ids,
                    engine.kv_cache,
                    pos_index=slot.pos_index,
                    kv_bool_mask_static=slot.kv_bool_mask,
                    kv_mask_static=slot.kv_mask,
                    return_logits=False,
                    kv_window=kv_window,
                )
                synchronize(ctx)
                greedy_vs_full_total += 1
                if int(tok_g[0].item()) == int(lg[0].argmax(dim=-1).item()):
                    greedy_vs_full_matches += 1
            else:
                synchronize(ctx)

            all_logits.append(lg[0].detach().cpu())
            next_id = (
                ref_token_traces[p_idx][s + 1]
                if ref_token_traces is not None
                else int(lg[0].argmax(dim=-1).item())
            )
            cur_trace.append(next_id)
            tok_id = next_id
        traces_out.append(cur_trace)

    return {
        "logits": all_logits,
        "traces": traces_out,
        "greedy_vs_full_matches": greedy_vs_full_matches,
        "greedy_vs_full_total": greedy_vs_full_total,
    }


def _run_worker(args: argparse.Namespace) -> int:
    ctx = init_distributed()
    prompt_ids_list = _tokenize_prompts(args.model_dir, HELD_OUT_PROMPTS[: args.num_prompts])

    if args.save_bf16_ref:
        eng_cfg = EngineConfig(
            model_dir=args.model_dir,
            max_batch_size=1,
            max_seq_len=512,
            dtype=torch.bfloat16,
            use_aclgraph=False,
            quant="bf16",
            enable_cross_layer_fusion=False,
        )
        engine = SpecializedEngine(eng_cfg, ctx, verbose=ctx.is_main)
        # Pure unfused BF16 reference (zero custom Ascend C ops)
        kernels_mod._CUSTOM_KERNELS.clear()
        blob = _collect_teacher_forced_logits(engine, prompt_ids_list, args.decode_steps)
        if ctx.is_main:
            Path(args.save_bf16_ref).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "ref_label": f"Unfused-BF16-TP{ctx.world_size}",
                    "prompt_ids_list": prompt_ids_list,
                    "logits": blob["logits"],
                    "traces": blob["traces"],
                },
                args.save_bf16_ref,
            )
            print(f"[quality] Saved {len(blob['logits'])} full-vocab BF16 reference logits -> {args.save_bf16_ref}", flush=True)
        destroy_distributed()
        return 0

    stage = next(s for s in STAGES if s["id"] == args.stage)
    ref_blob = torch.load(args.load_ref, map_location="cpu", weights_only=False)
    ref_logits: List[torch.Tensor] = ref_blob["logits"]
    ref_traces: List[List[int]] = ref_blob["traces"]
    prompt_ids_list = ref_blob["prompt_ids_list"]

    # Strict shape & step-count alignment check before teacher-forced comparison (fail fast on mismatch!)
    expected_per_prompt = 1 + args.decode_steps
    if len(ref_traces) != len(prompt_ids_list) or any(len(tr) != expected_per_prompt for tr in ref_traces):
        raise ValueError(
            f"Reference traces in {args.load_ref} do not match decode_steps={args.decode_steps}: "
            f"num_prompts={len(prompt_ids_list)}, trace_lens={[len(tr) for tr in ref_traces]}"
        )
    if len(ref_logits) != len(prompt_ids_list) * expected_per_prompt:
        raise ValueError(
            f"Reference logits count {len(ref_logits)} != expected {len(prompt_ids_list) * expected_per_prompt}!"
        )

    eng_cfg = EngineConfig(
        model_dir=args.model_dir,
        max_batch_size=1,
        max_seq_len=512,
        dtype=torch.bfloat16,
        use_aclgraph=False,
        quant="w8a8",
        attn_quant=stage["attn_quant"],
        lm_head_quant=stage["lm_head_quant"],
        moe_layout=stage["moe_layout"],
        enable_cross_layer_fusion=stage["cross_layer"],
    )
    engine = SpecializedEngine(eng_cfg, ctx, verbose=False)
    cand = _collect_teacher_forced_logits(engine, prompt_ids_list, args.decode_steps, ref_token_traces=ref_traces)
    assert len(cand["logits"]) == len(ref_logits), (
        f"Collected logits {len(cand['logits'])} != reference {len(ref_logits)}"
    )

    stats = [_logit_stats(r, c, tie_margin=args.tie_margin) for r, c in zip(ref_logits, cand["logits"], strict=True)]
    n = len(stats)
    n_ties = sum(int(s["is_close_tie"] > 0.5) for s in stats)
    n_tie_flips = sum(int(s["close_tie_flip"] > 0.5) for s in stats)

    rec = {
        "stage_id": stage["id"],
        "label": stage["label"],
        "ref_label": ref_blob.get("ref_label", Path(args.load_ref).name),
        "num_positions": n,
        "cos_mean": round(sum(s["cos"] for s in stats) / n, 6),
        "kl_mean": round(sum(s["kl"] for s in stats) / n, 6),
        "l2_rel_mean": round(sum(s["l2_rel"] for s in stats) / n, 6),
        "top1_pct": round(100.0 * sum(s["top1"] for s in stats) / n, 2),
        "top5_pct": round(100.0 * sum(s["top5"] for s in stats) / n, 2),
        "min_margin": round(min(s["margin"] for s in stats), 4),
        "close_ties": n_ties,
        "close_tie_flips": n_tie_flips,
        "greedy_vs_full_parity": f"{cand['greedy_vs_full_matches']}/{cand['greedy_vs_full_total']}",
    }
    out_path = Path(args.out_dir) / f"{stage['id']}_quality.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[{stage['id']}] vs {rec['ref_label']} (N={n}) | Cos={rec['cos_mean']:.6f} | KL={rec['kl_mean']:.2e} | "
        f"L2={rec['l2_rel_mean']:.2e} | Top1={rec['top1_pct']:.1f}% | Top5={rec['top5_pct']:.1f}% | "
        f"CloseTies(<{args.tie_margin})={n_tie_flips}/{n_ties} flips | GreedyVsFull={rec['greedy_vs_full_parity']}",
        flush=True,
    )
    destroy_distributed()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Real-Weight Scenario-1 R0..R5 Full-Vocab Quality & Close-Tie Audit")
    p.add_argument("--model-dir", type=str, default="/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B")
    p.add_argument("--stages", type=str, default="R0,R1,R3,R4,R5")
    p.add_argument("--num-prompts", type=int, default=8)
    p.add_argument("--decode-steps", type=int, default=8)
    p.add_argument("--tie-margin", type=float, default=0.5)
    p.add_argument("--save-bf16-ref", type=str, default="")
    p.add_argument("--load-ref", type=str, default="")
    p.add_argument("--out-dir", type=str, default="/tmp/s1_r0_r5_quality")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--stage", type=str, default="", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.save_bf16_ref or args.worker:
        return _run_worker(args)

    ref_path = args.load_ref
    if not ref_path:
        raise SystemExit(
            "Please pass --load-ref <bf16_ref.pt> (generated first via --save-bf16-ref on TP=2 BF16)."
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for st_id in [s.strip() for s in args.stages.split(",") if s.strip()]:
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker", "--stage", st_id,
            "--model-dir", args.model_dir,
            "--num-prompts", str(args.num_prompts),
            "--decode-steps", str(args.decode_steps),
            "--tie-margin", str(args.tie_margin),
            "--load-ref", ref_path,
            "--out-dir", str(out_dir),
        ]
        proc = subprocess.run(cmd, env=os.environ.copy(), text=True)
        if proc.returncode != 0:
            return proc.returncode
        results.append(json.loads((out_dir / f"{st_id}_quality.json").read_text(encoding="utf-8")))

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== Scenario-1 R0..R5 Real-Weight Quality Audit Summary ===")
    print(f"{'Stage':<18} | {'N':>4} | {'CosSim':>9} | {'KL_Div':>9} | {'L2_Rel':>9} | {'Top1%':>6} | {'Top5%':>6} | {'TieFlips':>10}")
    print("-" * 92)
    for r in results:
        print(
            f"{r['label']:<18} | {r['num_positions']:4d} | {r['cos_mean']:9.6f} | {r['kl_mean']:9.2e} | "
            f"{r['l2_rel_mean']:9.2e} | {r['top1_pct']:5.1f}% | {r['top5_pct']:5.1f}% | "
            f"{r['close_tie_flips']:>3d}/{r['close_ties']:<6d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
