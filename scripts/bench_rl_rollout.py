#!/usr/bin/env python3
"""Post-Training RL Rollout (GRPO / PPO) Benchmark: µSmith-Ascend vs Independent Multi-Process vLLM.LLM.

100% Fair, Offline-API, Topology-Matched Comparison (Zero HTTP/SSE Gap, Zero Coupled --dp Tax!):
  - Both `--engine ours` and `--engine vllm-independent` run completely independent zero-RoCE
    replicas (matching `verl` / `OpenRLHF` production RL rollout deployment!):
      * 2+2 Dual-HCCS BF16 : DP=2 x TP=2 on (0,1) and (2,3)
      * 3+1 Asymmetric W8A8: DP=4 x TP=1 on (0), (1), (2), (3) using identical real ModelSlim weights
  - Both receive identical `prompt_token_ids` and `SamplingParams(temperature=0.7, top_p=0.95, top_k=20)`.
  - vLLM gets `enable_prefix_caching=True`, `enable_chunked_prefill=True`, AND our Decay-Aware 7-bucket
    ACLGraph list!

Workloads (`--workload`):
  - `lognormal` (W2 Controlled Heavy-Tail): M prompts x G rollouts with deterministic Log-Normal
    per-trajectory target lengths (`median~384, P90~1024, max=1280`, `ignore_eos=True`) so BOTH
    engines generate the EXACT same output length per trajectory -> zero sampling-length variance!
  - `math` (W1 Real Verifiable Reasoning): 16 GSM8K/MATH problems x G rollouts with real `EOS`
    termination (`ignore_eos=False`), grading exact `Pass@1` & `Pass@G` accuracy + real heavy tail!

Usage on Ascend 910B2C:
  # 1. Run µSmith-Ascend RL Rollout (DP=2 x TP=2 Lossless BF16):
  source /tmp/musmith_ops_build/env.sh
  unset HCCL_INTRA_ROCE_ENABLE || true
  python3 scripts/bench_rl_rollout.py --engine ours \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --devices 0 1 2 3 --tp-size 2 --quant bf16 \
      --workload lognormal --waves 8x8 16x8 --bench-refit

  # 2. Run 100% Fair Independent 2x vLLM.LLM(tp=2) BF16 Baseline (`verl` mode, zero --dp / zero HTTP!):
  unset HCCL_INTRA_ROCE_ENABLE || true
  python3 scripts/bench_rl_rollout.py --engine vllm-independent \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --devices 0 1 2 3 --tp-size 2 --quant bf16 \
      --workload lognormal --waves 8x8 16x8

  # 3. Real Reasoning Pass@1 / Pass@8 Quality + Real EOS Heavy-Tail Check:
  python3 scripts/bench_rl_rollout.py --engine ours \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --devices 0 1 2 3 --tp-size 2 --quant bf16 \
      --workload math --waves 8x8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_engine.bucket_planner import (
    make_rl_decay_concurrency_profile,
    solve_anchored_optimal_buckets,
)


# 16 curated GSM8K/MATH-style problems with exact verifiable integer answers (W1 Workload)
VERIFIABLE_MATH_PROBLEMS: List[Tuple[str, str, int]] = [
    ("m01", "Solve step by step and end with 'Final Answer: <integer>'. A train travels at 72 km/h for 2.5 hours and then 90 km/h for 1.5 hours. What is the total distance traveled in km?", 315),
    ("m02", "Solve step by step and end with 'Final Answer: <integer>'. Compute the exact value of (17 * 23) - (14 * 19).", 125),
    ("m03", "Solve step by step and end with 'Final Answer: <integer>'. Xiao Ming has 48 apples, gives one-third of them to Xiao Hong, and then eats 5 apples. How many apples does Xiao Ming have left?", 27),
    ("m04", "Solve step by step and end with 'Final Answer: <integer>'. A rectangle has perimeter 68 cm and its length is 6 cm longer than its width. What is its area in square cm?", 280),
    ("m05", "Solve step by step and end with 'Final Answer: <integer>'. If 3x + 7 = 52, what is the value of 5x - 11?", 64),
    ("m06", "Solve step by step and end with 'Final Answer: <integer>'. A factory produces 240 widgets per hour. After a 25% efficiency boost, how many widgets does it produce in 6 hours?", 1800),
    ("m07", "Solve step by step and end with 'Final Answer: <integer>'. What is the sum of all integers from 1 to 40 inclusive?", 820),
    ("m08", "Solve step by step and end with 'Final Answer: <integer>'. A bookstore sells notebooks for $7 each and pens for $3 each. If Maya buys 9 notebooks and 14 pens, how many dollars does she spend in total?", 105),
    ("m09", "Solve step by step and end with 'Final Answer: <integer>'. How many distinct 3-digit numbers can be formed using the digits 1, 2, 3, 4, 5 without repetition?", 60),
    ("m10", "Solve step by step and end with 'Final Answer: <integer>'. A tank holds 540 liters of water. Pipe A fills it at 18 liters/min and Pipe B drains it at 6 liters/min. Starting empty, how many minutes does it take to fill the tank?", 45),
    ("m11", "Solve step by step and end with 'Final Answer: <integer>'. What is the greatest common divisor (GCD) of 252 and 198?", 18),
    ("m12", "Solve step by step and end with 'Final Answer: <integer>'. A store discounts a $320 jacket by 15%, then applies an additional $22 coupon. What is the final price in dollars?", 250),
    ("m13", "Solve step by step and end with 'Final Answer: <integer>'. In a class of 36 students, 22 play soccer, 19 play basketball, and 9 play both. How many students play neither sport?", 4),
    ("m14", "Solve step by step and end with 'Final Answer: <integer>'. Find the 12th term of the arithmetic sequence 5, 11, 17, 23, ...", 71),
    ("m15", "Solve step by step and end with 'Final Answer: <integer>'. A cube has total surface area 294 square cm. What is its volume in cubic cm?", 343),
    ("m16", "Solve step by step and end with 'Final Answer: <integer>'. Two cars start 420 km apart and drive toward each other at 65 km/h and 75 km/h. After how many minutes do they meet?", 180),
]


def extract_final_integer(text: str) -> Optional[int]:
    m = re.search(r"Final Answer\s*[:：]\s*\**\s*\$?(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    boxed = re.findall(r"\\boxed\{(-?\d+)\}", text)
    if boxed:
        return int(boxed[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def generate_heavy_tail_lengths(
    num_prompts: int,
    group_size: int,
    median_len: int = 384,
    sigma: float = 0.65,
    min_len: int = 64,
    max_len: int = 1280,
    seed: int = 202604,
) -> List[int]:
    """Generate realistic Log-Normal heavy-tailed RL rollout response lengths (deterministic!)."""
    rng = random.Random(seed)
    mu = math.log(float(median_len))
    total = num_prompts * group_size
    lens: List[int] = []
    for _ in range(total):
        val = int(round(rng.lognormvariate(mu, sigma)))
        lens.append(max(min_len, min(max_len, val)))
    # Guarantee at least 1 realistic long straggler per 2 groups (mirrors real thinking RL waves!)
    for g in range(0, num_prompts, 2):
        idx = g * group_size + (group_size - 1)
        lens[idx] = max(lens[idx], int(max_len * 0.92))
    return lens


def parse_wave_spec(spec: str) -> Tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid wave spec '{spec}', expected MxG like '8x8' or '16x8'")
    return int(parts[0]), int(parts[1])


def _vllm_independent_worker_main(
    replica_id: int,
    dev_grp: List[int],
    model_dir: str,
    quant: str,
    max_model_len: int,
    buckets: List[int],
    waves_payload: List[Dict[str, Any]],
    ready_barrier,
    wave_barrier,
    out_q,
) -> None:
    """Dedicated independent `vllm.LLM(tp=len(dev_grp))` process (`verl` rollout worker parity!)."""
    os.environ.pop("HCCL_INTRA_ROCE_ENABLE", None)
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(d) for d in dev_grp)
    hccl_base = int(os.environ.get("HCCL_IF_BASE_PORT", "60000"))
    os.environ["HCCL_IF_BASE_PORT"] = str(hccl_base + replica_id * 100)

    try:
        from vllm import LLM, SamplingParams

        llm_kwargs: Dict[str, Any] = {
            "model": model_dir,
            "tensor_parallel_size": len(dev_grp),
            "trust_remote_code": True,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
            "max_num_batched_tokens": 8192,
            "compilation_config": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": list(buckets),
            },
        }
        if quant == "w8a8":
            llm_kwargs["quantization"] = "ascend"

        llm = LLM(**llm_kwargs)

        # Warmup 1 tiny rollout so JIT / prefix-cache allocator is warm before timed waves
        warm_sp = SamplingParams(temperature=0.7, top_p=0.95, top_k=20, max_tokens=16, ignore_eos=True)
        llm.generate([{"prompt_token_ids": [100, 200, 300, 400]}], warm_sp, use_tqdm=False)

        ready_barrier.wait()

        for wave in waves_payload:
            local_prompts = wave["prompts_by_replica"][replica_id]
            local_sp_dicts = wave["sp_by_replica"][replica_id]
            local_req_ids = wave["req_ids_by_replica"][replica_id]
            local_group_ids = wave["group_ids_by_replica"][replica_id]

            sp_list = [
                SamplingParams(
                    temperature=d["temperature"],
                    top_p=d["top_p"],
                    top_k=d["top_k"],
                    max_tokens=d["max_tokens"],
                    ignore_eos=d["ignore_eos"],
                    seed=d["seed"],
                    logprobs=1,
                )
                for d in local_sp_dicts
            ]

            wave_barrier.wait()
            t0 = time.perf_counter()
            outputs = llm.generate(local_prompts, sp_list, use_tqdm=False) if local_prompts else []
            t1 = time.perf_counter()

            recs = []
            for rid, gid, out in zip(local_req_ids, local_group_ids, outputs):
                cand = out.outputs[0]
                tok_ids = list(cand.token_ids)
                lps = []
                if cand.logprobs:
                    for tid, lp_dict in zip(tok_ids, cand.logprobs):
                        if lp_dict and tid in lp_dict:
                            entry = lp_dict[tid]
                            lps.append(float(entry.logprob if hasattr(entry, "logprob") else entry))
                recs.append(
                    {
                        "req_id": rid,
                        "group_id": gid,
                        "replica_id": replica_id,
                        "prompt_len": len(out.prompt_token_ids),
                        "output_len": len(tok_ids),
                        "generated_ids": tok_ids,
                        "text": cand.text,
                        "token_logprobs": lps,
                    }
                )
            out_q.put(("WAVE_DONE", replica_id, wave["spec"], t0, t1, recs))
    except Exception as exc:
        import traceback

        out_q.put(("ERROR", replica_id, f"{exc}\n{traceback.format_exc()}", 0.0, 0.0, []))


def _format_math_prompt_ids(tokenizer, question: str, use_chat_template: bool = True, enable_thinking: bool = True) -> List[int]:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        msgs = [{"role": "user", "content": question}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(rendered, add_special_tokens=False)
    return tokenizer.encode(question)


def _build_wave_inputs(
    workload: str,
    num_prompts: int,
    group_size: int,
    prompt_len: int,
    max_new_tokens: int,
    median_len: int,
    temperature: float,
    top_p: float,
    top_k: int,
    tokenizer,
    use_chat_template: bool = True,
    enable_thinking: bool = True,
    seed: int = 202604,
) -> Dict[str, Any]:
    if workload == "math":
        selected = [VERIFIABLE_MATH_PROBLEMS[i % len(VERIFIABLE_MATH_PROBLEMS)] for i in range(num_prompts)]
        prompt_ids_list = [
            _format_math_prompt_ids(tokenizer, q, use_chat_template=use_chat_template, enable_thinking=enable_thinking)
            for _, q, _ in selected
        ]
        answers = [ans for _, _, ans in selected]
        max_toks_per_traj = [max_new_tokens] * (num_prompts * group_size)
        ignore_eos = False
    else:
        rng = random.Random(seed + num_prompts * 31 + group_size)
        prompt_ids_list = [
            [rng.randint(100, 30000) for _ in range(prompt_len)] for _ in range(num_prompts)
        ]
        answers = None
        max_toks_per_traj = generate_heavy_tail_lengths(
            num_prompts=num_prompts,
            group_size=group_size,
            median_len=median_len,
            max_len=max_new_tokens,
            seed=seed + num_prompts * 17 + group_size,
        )
        ignore_eos = True

    return {
        "spec": f"{num_prompts}x{group_size}",
        "num_prompts": num_prompts,
        "group_size": group_size,
        "prompt_ids_list": prompt_ids_list,
        "answers": answers,
        "max_toks_per_traj": max_toks_per_traj,
        "ignore_eos": ignore_eos,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }


def _grade_math_pass_at_k(
    results: Sequence[Dict[str, Any]],
    answers: Sequence[int],
    group_size: int,
) -> Tuple[float, float]:
    by_group: Dict[int, List[bool]] = {}
    for r in results:
        gid = int(r["group_id"])
        pred = extract_final_integer(r["text"])
        ok = (pred is not None and pred == int(answers[gid]))
        by_group.setdefault(gid, []).append(ok)
    all_ok = [x for vals in by_group.values() for x in vals]
    pass1 = 100.0 * sum(all_ok) / max(len(all_ok), 1)
    pass_g = 100.0 * sum(1 for vals in by_group.values() if any(vals)) / max(len(by_group), 1)
    return pass1, pass_g


def main() -> int:
    parser = argparse.ArgumentParser(description="RL Rollout (GRPO/PPO) Benchmark: µSmith-Ascend vs Independent vLLM.")
    parser.add_argument("--engine", type=str, required=True, choices=["ours", "vllm-independent"])
    parser.add_argument("--model", type=str, required=True, help="HF model dir (BF16 or exported ModelSlim W8A8)")
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--tp-size", type=int, default=2, help="TP per replica (2 for DP=2xTP=2, 1 for DP=4xTP=1)")
    parser.add_argument("--quant", type=str, default="bf16", choices=["bf16", "w8a8"])
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--workload", type=str, default="lognormal", choices=["lognormal", "math"])
    parser.add_argument("--waves", type=str, nargs="+", default=["8x8", "16x8"], help="MxG wave specs (e.g. 4x8 8x8 16x8)")
    parser.add_argument("--prompt-len", type=int, default=512, help="Prompt len for W2 lognormal workload")
    parser.add_argument("--median-len", type=int, default=384, help="Median response len for W2 lognormal")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max response length per trajectory")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="KV cache max_seq_len (128-aligned)")
    parser.add_argument("--max-slots", type=int, default=64, help="Max KV slots per DP replica")
    parser.add_argument("--max-graph-batch", type=int, default=32, help="Max ACLGraph bucket per DP replica")
    parser.add_argument("--buckets", type=int, nargs="+", default=None, help="Optional bucket list override")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ablate-no-shared-prefix", action="store_true", help="Disable GRPO shared-prefix KV clone for ablation")
    parser.add_argument("--raw-prompt", action="store_true", help="Disable Qwen3 chat template for math workload")
    parser.add_argument("--no-thinking", action="store_true", help="Disable Qwen3 <think> mode in chat template (shorter math EOS)")
    parser.add_argument("--bench-refit", action="store_true", help="Benchmark 48-layer in-place weight refit (zero ACLGraph recapture)")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to save rollout results & metrics")
    args = parser.parse_args()

    num_replicas = len(args.devices) // args.tp_size
    assert len(args.devices) % args.tp_size == 0
    device_groups = [args.devices[i : i + args.tp_size] for i in range(0, len(args.devices), args.tp_size)]

    # Decay-Aware 7-Bucket ACLGraph Plan (tailored for RL Rollout heavy-tail B_local: max -> 1!)
    if args.buckets is not None:
        buckets = sorted(set(args.buckets))
    else:
        decay_prof = make_rl_decay_concurrency_profile(max_local_b=args.max_graph_batch)
        buckets = solve_anchored_optimal_buckets(
            decay_prof, max_buckets=7, max_batch=args.max_graph_batch, anchors=(1, 2, 4, 8)
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    wave_inputs = [
        _build_wave_inputs(
            workload=args.workload,
            num_prompts=m,
            group_size=g,
            prompt_len=args.prompt_len,
            max_new_tokens=args.max_new_tokens,
            median_len=args.median_len,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            tokenizer=tokenizer,
            use_chat_template=not args.raw_prompt,
            enable_thinking=not args.no_thinking,
        )
        for m, g in (parse_wave_spec(s) for s in args.waves)
    ]

    summary_rows: List[Dict[str, Any]] = []

    if args.engine == "ours":
        from enterprise_engine.server_dp4 import DP4Coordinator

        coord = DP4Coordinator(
            model_dir=args.model,
            device_ids=args.devices,
            tp_size=args.tp_size,
            quant=args.quant,
            max_slots_per_replica=args.max_slots,
            max_graph_batch=args.max_graph_batch,
            max_seq_len=args.max_seq_len,
            chunk_size=1024,
            prefill_token_budget=4096,
            buckets=buckets,
            moe_crossover_t=16,
            use_aclgraph=True,
            manifest_path=args.manifest if Path(args.manifest).exists() else None,
            verbose=True,
            sampling_mode="rl_sample",
            top_k_cand=max(64, args.top_k),
        )
        try:
            # Tiny warmup wave (not timed)
            coord.run_rl_rollout_wave(
                prompt_ids_list=[[100, 200, 300, 400]] * num_replicas,
                group_size=2,
                default_max_new_tokens=8,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                ignore_eos=True,
                use_shared_prefix=not args.ablate_no_shared_prefix,
            )

            if args.bench_refit:
                refit_res = coord.benchmark_inplace_weight_refit(verify_zero_recapture=True)
                print(
                    f"\n=== In-Place 48-Layer RL Weight Refit (DP={num_replicas} x TP={args.tp_size} {args.quant.upper()}) ===\n"
                    f"  Weight / Rank        : {refit_res['total_weight_gb_per_rank']:.2f} GB\n"
                    f"  Max Refit Latency    : {refit_res['max_refit_ms']:.2f} ms\n"
                    f"  Effective HBM BW     : {refit_res['avg_bw_gb_s']:.1f} GB/s\n"
                    f"  Zero Graph Recapture : {'PASS' if refit_res['zero_graph_recapture_verified'] else 'FAIL'}\n",
                    flush=True,
                )

            for w in wave_inputs:
                m, results = coord.run_rl_rollout_wave(
                    prompt_ids_list=w["prompt_ids_list"],
                    group_size=w["group_size"],
                    max_new_tokens_per_traj=w["max_toks_per_traj"],
                    default_max_new_tokens=args.max_new_tokens,
                    temperature=w["temperature"],
                    top_p=w["top_p"],
                    top_k=w["top_k"],
                    ignore_eos=w["ignore_eos"],
                    use_shared_prefix=not args.ablate_no_shared_prefix,
                )

                pass_str = "-"
                if w["answers"] is not None:
                    decoded_recs = [
                        {
                            "group_id": r.group_id,
                            "text": tokenizer.decode(r.generated_ids, skip_special_tokens=True),
                        }
                        for r in results
                    ]
                    p1, pg = _grade_math_pass_at_k(decoded_recs, w["answers"], w["group_size"])
                    pass_str = f"{p1:.1f}% / {pg:.1f}%"

                mean_lp = statistics.fmean(
                    lp for r in results for lp in r.token_logprobs
                ) if any(r.token_logprobs for r in results) else 0.0

                row = {
                    "engine": "ours",
                    "spec": w["spec"],
                    "trajs": m.total_trajectories,
                    "wave_s": m.wave_time_s,
                    "out_toks": m.total_output_tokens,
                    "out_tok_s": m.effective_out_tok_s,
                    "mean_len": m.mean_out_len,
                    "p90_len": m.p90_out_len,
                    "max_len": m.max_out_len,
                    "prefill_ms": m.prefill_ms,
                    "clone_ms": m.kv_clone_ms,
                    "main_ms": m.main_wave_ms,
                    "mid_ms": m.mid_decay_ms,
                    "tail_ms": m.straggler_tail_ms,
                    "tail_pct": m.straggler_share_pct,
                    "tail_ms_per_step": m.straggler_tail_ms / max(m.straggler_tail_steps, 1),
                    "main_ms_per_step": m.main_wave_ms / max(m.main_wave_steps, 1),
                    "pad_pct": m.pad_waste_pct,
                    "cloned_slots": m.cloned_slots,
                    "mean_logprob": mean_lp,
                    "pass_str": pass_str,
                }
                summary_rows.append(row)

                print(
                    f"\n=== µSmith-Ascend RL Rollout Wave {w['spec']} ({args.workload}, "
                    f"DP={num_replicas}xTP={args.tp_size} {args.quant.upper()}, shared_prefix={not args.ablate_no_shared_prefix}) ==="
                )
                print(
                    f"  Wave Wall-Clock Time : {m.wave_time_s:.2f} s | OutTok: {m.total_output_tokens} | "
                    f"Eff OutTok/s: {m.effective_out_tok_s:.2f}"
                )
                print(
                    f"  Response Len (M/P50/P90/Max): {m.mean_out_len:.0f} / {m.p50_out_len:.0f} / "
                    f"{m.p90_out_len:.0f} / {m.max_out_len:.0f} | PadWaste: {m.pad_waste_pct:.2f}% | "
                    f"Cloned: {m.cloned_slots} | Compacted: {m.compacted_slots} ({m.compact_ms:.1f} ms)"
                )
                print(
                    f"  Critical-Path Breakdown:\n"
                    f"    - Shared Prefill + KV Clone : {m.prefill_ms:7.1f} ms + {m.kv_clone_ms:5.1f} ms "
                    f"(Compact: {m.compact_ms:4.1f} ms)\n"
                    f"    - Main Wave  (B > 8,  Grp)  : {m.main_wave_ms:7.1f} ms ({m.main_wave_steps:4d} steps, "
                    f"{row['main_ms_per_step']:.2f} ms/step)\n"
                    f"    - Mid Decay  (B=5..8, Grp)  : {m.mid_decay_ms:7.1f} ms ({m.mid_decay_steps:4d} steps, "
                    f"{m.mid_decay_ms / max(m.mid_decay_steps, 1):.2f} ms/step)\n"
                    f"    - Straggler  (B=1..4, GEMV) : {m.straggler_tail_ms:7.1f} ms ({m.straggler_tail_steps:4d} steps, "
                    f"{row['tail_ms_per_step']:.2f} ms/step, {m.straggler_share_pct:.1f}% of wave!)"
                )
                print(f"  Mean Token Logprob   : {mean_lp:.4f} | Pass@1 / Pass@G: {pass_str}", flush=True)
        finally:
            coord.shutdown()
    else:
        import multiprocessing as mp

        mp_ctx = mp.get_context("spawn")
        ready_barrier = mp_ctx.Barrier(num_replicas)
        wave_barrier = mp_ctx.Barrier(num_replicas)
        out_q = mp_ctx.Queue()

        # Partition prompts cleanly across independent vLLM replicas (exact `verl` dp sharding!)
        waves_payload = []
        for w in wave_inputs:
            p_by_r: List[List[Dict[str, Any]]] = [[] for _ in range(num_replicas)]
            sp_by_r: List[List[Dict[str, Any]]] = [[] for _ in range(num_replicas)]
            rid_by_r: List[List[int]] = [[] for _ in range(num_replicas)]
            gid_by_r: List[List[int]] = [[] for _ in range(num_replicas)]
            req_id = 0
            for g_idx, p_ids in enumerate(w["prompt_ids_list"]):
                r_id = g_idx % num_replicas
                for _k in range(w["group_size"]):
                    p_by_r[r_id].append({"prompt_token_ids": list(p_ids)})
                    sp_by_r[r_id].append(
                        {
                            "temperature": w["temperature"],
                            "top_p": w["top_p"],
                            "top_k": w["top_k"],
                            "max_tokens": int(w["max_toks_per_traj"][req_id]),
                            "ignore_eos": w["ignore_eos"],
                            "seed": 202600 + req_id * 131 + 17,
                        }
                    )
                    rid_by_r[r_id].append(req_id)
                    gid_by_r[r_id].append(g_idx)
                    req_id += 1
            waves_payload.append(
                {
                    "spec": w["spec"],
                    "prompts_by_replica": p_by_r,
                    "sp_by_replica": sp_by_r,
                    "req_ids_by_replica": rid_by_r,
                    "group_ids_by_replica": gid_by_r,
                }
            )

        print(
            f"[vllm-indep] Launching {num_replicas} independent vllm.LLM(tp={args.tp_size}) "
            f"replicas on {device_groups} (zero --dp, zero RoCE, zero HTTP, buckets={buckets})...",
            flush=True,
        )
        procs = []
        for r_id, dev_grp in enumerate(device_groups):
            p = mp_ctx.Process(
                target=_vllm_independent_worker_main,
                args=(
                    r_id,
                    dev_grp,
                    args.model,
                    args.quant,
                    args.max_seq_len,
                    buckets,
                    waves_payload,
                    ready_barrier,
                    wave_barrier,
                    out_q,
                ),
            )
            p.start()
            procs.append(p)

        wave_map = {w["spec"]: w for w in wave_inputs}
        collected_by_wave: Dict[str, List[Tuple[int, float, float, List[Dict[str, Any]]]]] = {}
        expected_msgs = num_replicas * len(wave_inputs)
        got = 0
        while got < expected_msgs:
            tag, r_id, spec_or_err, t0, t1, recs = out_q.get()
            if tag == "ERROR":
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError(f"Independent vLLM replica {r_id} failed:\n{spec_or_err}")
            collected_by_wave.setdefault(spec_or_err, []).append((r_id, t0, t1, recs))
            got += 1

        for p in procs:
            p.join(timeout=30.0)

        for w in wave_inputs:
            entries = collected_by_wave[w["spec"]]
            wave_s = max(t1 for _, _, t1, _ in entries) - min(t0 for _, t0, _, _ in entries)
            all_recs = [r for _, _, _, recs in entries for r in recs]
            total_out = sum(int(r["output_len"]) for r in all_recs)
            lens = sorted(float(r["output_len"]) for r in all_recs)
            p90 = lens[int((len(lens) - 1) * 0.90)] if lens else 0.0
            pass_str = "-"
            if w["answers"] is not None:
                p1, pg = _grade_math_pass_at_k(all_recs, w["answers"], w["group_size"])
                pass_str = f"{p1:.1f}% / {pg:.1f}%"
            mean_lp = statistics.fmean(
                lp for r in all_recs for lp in r["token_logprobs"]
            ) if any(r["token_logprobs"] for r in all_recs) else 0.0
            row = {
                "engine": "vllm-independent",
                "spec": w["spec"],
                "trajs": len(all_recs),
                "wave_s": wave_s,
                "out_toks": total_out,
                "out_tok_s": total_out / max(wave_s, 1e-9),
                "mean_len": statistics.fmean(lens) if lens else 0.0,
                "p90_len": p90,
                "max_len": max(lens) if lens else 0.0,
                "mean_logprob": mean_lp,
                "pass_str": pass_str,
            }
            summary_rows.append(row)

    # Final Compact Summary Table
    print(
        f"\n=== RL Rollout Summary ({args.engine}, {args.workload}, DP={num_replicas}xTP={args.tp_size} "
        f"{args.quant.upper()}, buckets={buckets}) ==="
    )
    print(
        f"{'Wave':>6} | {'Trajs':>5} | {'WaveTime':>9} | {'OutToks':>8} | {'EffTok/s':>9} | "
        f"{'Mean/P90/Max':>14} | {'MeanLP':>8} | {'Pass@1/G':>13}"
    )
    print("-" * 90)
    for r in summary_rows:
        len_s = f"{r['mean_len']:.0f}/{r['p90_len']:.0f}/{r['max_len']:.0f}"
        print(
            f"{r['spec']:>6} | {r['trajs']:>5} | {r['wave_s']:>7.2f}s | {r['out_toks']:>8} | "
            f"{r['out_tok_s']:>9.2f} | {len_s:>14} | {r['mean_logprob']:>8.4f} | {r['pass_str']:>13}"
        )
    print("-" * 90, flush=True)

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
        print(f"[save] Wrote summary JSON to {args.save_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
