#!/usr/bin/env python3
"""Cross-Framework Accuracy Parity Auditor: vLLM-Ascend vs µSmith-Ascend (4-Card DP=2xTP=2 / DP=4xTP=1).

Eliminates any possibility of shared-codebase bugs by directly comparing our engine against a live
`vllm-ascend` server on the EXACT same 10 prompts (identical input `token_ids`, `temperature=0.0`,
`max_tokens=64`, `ignore_eos=True`) using a two-phase zero-OOM workflow:

  Phase 1 (while `vllm serve` is running on the 4 NPUs):
    python3 scripts/verify_vs_vllm_accuracy.py --collect-vllm \
      --url http://127.0.0.1:8000 \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --out /tmp/vllm_dp2_tp2_bf16_eval.json

  Phase 2 (after stopping `vllm serve`, run our 4-card DP=2 x TP=2 BF16 engine):
    source /tmp/musmith_ops_build/env.sh
    python3 scripts/verify_vs_vllm_accuracy.py --compare-ours \
      --vllm-json /tmp/vllm_dp2_tp2_bf16_eval.json \
      --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --devices 0 1 2 3 --tp-size 2 --quant bf16 \
      --manifest /tmp/musmith_ops_build/manifest.json \
      --ref-pt /tmp/qwen3_bf16_ref.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_e2e_accuracy import EVAL_PROMPTS


def _parse_token_id_str(tok_str: str) -> Optional[int]:
    if isinstance(tok_str, int):
        return tok_str
    if isinstance(tok_str, str) and tok_str.startswith("token_id:"):
        try:
            return int(tok_str.split(":", 1)[1])
        except ValueError:
            return None
    return None


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_served_model_id(base_url: str, fallback: str) -> str:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=10.0) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        models = info.get("data") or []
        if models and "id" in models[0]:
            return str(models[0]["id"])
    except Exception:
        pass
    return fallback


def collect_vllm_outputs(
    base_url: str,
    model_path: str,
    out_json: Path,
    gen_len: int = 64,
    served_model_name: str = "",
) -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model_id = served_model_name or _get_served_model_id(base_url, model_path)
    endpoint = f"{base_url.rstrip('/')}/v1/completions"

    print(f"[vllm-collect] Endpoint: {endpoint} | model_id={model_id} | gen_len={gen_len}", flush=True)
    records: List[Dict[str, Any]] = []

    for rid, (name, prompt_text) in enumerate(EVAL_PROMPTS):
        prompt_ids = tokenizer.encode(prompt_text)
        payload = {
            "model": model_id,
            "prompt": prompt_ids,
            "max_tokens": gen_len,
            "temperature": 0.0,
            "top_p": 1.0,
            "ignore_eos": True,
            "logprobs": 5,
            "return_tokens_as_token_ids": True,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        t0 = time.perf_counter()
        try:
            resp = _post_json(endpoint, payload)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM HTTP {e.code} on prompt '{name}': {body}") from e
        dt_ms = (time.perf_counter() - t0) * 1000.0

        choice = resp["choices"][0]
        text = choice.get("text", "")
        lp_obj = choice.get("logprobs") or {}

        # Extract exact token IDs (prefer explicit token_ids, fallback to logprobs token_id:<id>)
        gen_ids: List[int] = []
        if isinstance(choice.get("token_ids"), list) and choice["token_ids"]:
            gen_ids = [int(x) for x in choice["token_ids"]]
        elif isinstance(lp_obj.get("tokens"), list) and lp_obj["tokens"]:
            parsed = [_parse_token_id_str(t) for t in lp_obj["tokens"]]
            if all(x is not None for x in parsed):
                gen_ids = [int(x) for x in parsed]  # type: ignore[arg-type]
        if not gen_ids:
            gen_ids = tokenizer.encode(text, add_special_tokens=False)

        # Extract Step-0 (Prefill) Top-5 (token_id, logprob)
        step0_top5: List[List[Any]] = []
        top_lps = lp_obj.get("top_logprobs") or []
        if top_lps and isinstance(top_lps[0], dict):
            for k_str, lp_val in top_lps[0].items():
                tid = _parse_token_id_str(k_str)
                if tid is not None:
                    step0_top5.append([int(tid), float(lp_val)])
            step0_top5.sort(key=lambda x: x[1], reverse=True)

        records.append(
            {
                "req_id": rid,
                "name": name,
                "prompt_text": prompt_text,
                "prompt_ids": prompt_ids,
                "generated_ids": gen_ids[:gen_len],
                "decoded_text": text,
                "step0_top5": step0_top5,
                "latency_ms": dt_ms,
            }
        )
        preview = text.replace("\n", " ")[:90]
        print(
            f"  [{rid:2d}] {name:<8} | len={len(prompt_ids):2d} | gen={len(gen_ids):2d} | "
            f"{dt_ms:6.1f}ms | {preview}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "endpoint": endpoint,
                "model_id": model_id,
                "gen_len": gen_len,
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[vllm-collect] Saved {len(records)} vLLM reference outputs to {out_json}", flush=True)
    return 0


def _first_mismatch(a: List[int], b: List[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) == len(b) else min(len(a), len(b))


def compare_against_vllm(args: argparse.Namespace) -> int:
    vllm_blob = json.loads(Path(args.vllm_json).read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = vllm_blob["records"]
    gen_len = int(vllm_blob.get("gen_len", args.gen_len))
    prompts = [r["prompt_ids"] for r in records]

    tokenizer = None
    if args.model and Path(args.model).exists():
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        except Exception:
            tokenizer = None

    # 1. Optional instant Step-0 Top-5 Logprob comparison against saved pure-unfused BF16 ref (.pt)!
    if args.ref_pt and Path(args.ref_pt).is_file():
        ref_blob = torch.load(args.ref_pt, map_location="cpu", weights_only=False)
        ref_pf_logits: List[torch.Tensor] = ref_blob["ref_prefill_logits"]
        ref_gens: Dict[int, List[int]] = ref_blob["ref_gens"]
        print(
            f"\n=== [Part A] vLLM vs Saved Unfused Reference ({Path(args.ref_pt).name}): "
            f"Step-0 Top-5 Logprobs & 64-Tok Greedy ==="
        )
        print(
            f"{'Prompt':<10} | {'Top1':>5} | {'Top5Ov':>6} | {'MaxLpDiff':>9} | "
            f"{'PrefixEq':>8} | {'ExactTok':>13}"
        )
        print("-" * 68)
        t1_hits = 0
        t5_sum = 0.0
        lp_diffs = []
        tot_eq = 0
        tot_n = 0
        for r in records:
            rid = int(r["req_id"])
            v_ids = r["generated_ids"]
            u_ids = ref_gens[rid][: len(v_ids)]
            log_p = F.log_softmax(ref_pf_logits[rid].float(), dim=-1)
            u_top5 = torch.topk(log_p, 5)
            u_top1_id = int(u_top5.indices[0].item())
            u_top5_set = set(int(x) for x in u_top5.indices.tolist())

            v_top1_id = int(v_ids[0]) if v_ids else -1
            t1_ok = int(u_top1_id == v_top1_id)
            t1_hits += t1_ok

            v_step0 = r.get("step0_top5") or []
            if v_step0:
                v_top5_set = {int(tid) for tid, _ in v_step0[:5]}
                t5_ov = len(u_top5_set & v_top5_set) / 5.0
                common_diffs = [abs(float(lp) - float(log_p[int(tid)].item())) for tid, lp in v_step0[:5]]
                max_lp_diff = max(common_diffs) if common_diffs else float("nan")
                lp_diffs.append(max_lp_diff)
            else:
                t5_ov = float("nan")
                max_lp_diff = float("nan")
            t5_sum += (t5_ov if t5_ov == t5_ov else 0.0)

            pref = _first_mismatch(v_ids, u_ids)
            eq = sum(a == b for a, b in zip(v_ids, u_ids))
            tot_eq += eq
            tot_n += len(v_ids)
            print(
                f"{r['name']:<10} | {'YES' if t1_ok else 'NO':>5} | {t5_ov*100:>5.1f}% | "
                f"{max_lp_diff:>9.4f} | {pref:>3}/{len(v_ids):<4} | {eq:>3}/{len(v_ids):<3} ({100*eq/max(len(v_ids),1):5.1f}%)"
            )
        print("-" * 68)
        avg_lp = sum(lp_diffs) / max(len(lp_diffs), 1)
        print(
            f"{'TOTAL':<10} | {t1_hits:>2}/{len(records):<2} | {100*t5_sum/len(records):>5.1f}% | "
            f"{avg_lp:>9.4f} | {'-':>8} | {tot_eq:>3}/{tot_n:<3} ({100*tot_eq/max(tot_n,1):5.1f}%)\n",
            flush=True,
        )

    if args.ref_only:
        return 0

    # 2. Run LIVE 4-card µSmith-Ascend Engine (DP=2xTP=2 BF16 or DP=4xTP=1 W8A8) on exact same prompts!
    from enterprise_engine.server_dp4 import DP4Coordinator

    buckets = args.buckets
    if buckets is None:
        buckets = [1, 8, 16, 24, 32, 34, 40] if args.tp_size == 2 else None

    coord = DP4Coordinator(
        model_dir=args.model,
        device_ids=args.devices,
        tp_size=args.tp_size,
        quant=args.quant,
        max_slots_per_replica=args.max_slots,
        max_graph_batch=args.max_graph_batch,
        max_seq_len=args.max_seq_len,
        chunk_size=args.chunk_size,
        prefill_token_budget=args.prefill_token_budget,
        buckets=buckets,
        moe_crossover_t=args.moe_crossover_t,
        use_aclgraph=not args.no_aclgraph,
        manifest_path=args.manifest if args.manifest and Path(args.manifest).exists() else None,
        verbose=True,
    )

    try:
        # (A) Serial B=1 on our DPxTP engine
        _, res_b1 = coord.run_closed_loop_benchmark(
            prompts=prompts,
            max_new_tokens=gen_len,
            max_concurrency=1,
            ignore_eos=True,
        )
        ours_b1 = {r.req_id: r.generated_ids for r in res_b1}

        # (B) Concurrent Continuous Batching (conc=16 with 6 extra filler prompts) on our DPxTP engine!
        cb_prompts = list(prompts) + [prompts[i % len(prompts)][: max(8, len(prompts[i % len(prompts)]) - 3)] for i in range(6)]
        _, res_cb = coord.run_closed_loop_benchmark(
            prompts=cb_prompts,
            max_new_tokens=gen_len,
            max_concurrency=16,
            ignore_eos=True,
        )
        ours_cb = {r.req_id: r.generated_ids for r in res_cb if r.req_id < len(prompts)}
    finally:
        coord.shutdown()

    print(
        f"\n=== [Part B] Cross-Framework Parity: vLLM ({vllm_blob['model_id']}) vs "
        f"µSmith-Ascend (DP={coord.num_replicas}xTP={coord.tp_size} {args.quant.upper()}) ==="
    )
    print(
        f"{'Prompt':<10} | {'Len':>3} | {'Step0Top1':>9} | {'vLLM vs Ours-B1':>16} | "
        f"{'vLLM vs Ours-CB16':>17} | {'Ours B1 vs CB16':>16}"
    )
    print("-" * 86)

    tot_tok = 0
    tot_s0 = 0
    tot_b1 = 0
    tot_cb = 0
    tot_inv = 0

    for r in records:
        rid = int(r["req_id"])
        v_ids = r["generated_ids"]
        b1_ids = ours_b1[rid][: len(v_ids)]
        cb_ids = ours_cb[rid][: len(v_ids)]
        n = len(v_ids)
        s0_ok = int(n > 0 and v_ids[0] == cb_ids[0])
        m_b1 = sum(a == b for a, b in zip(v_ids, b1_ids))
        m_cb = sum(a == b for a, b in zip(v_ids, cb_ids))
        m_inv = sum(a == b for a, b in zip(b1_ids, cb_ids))

        tot_tok += n
        tot_s0 += s0_ok
        tot_b1 += m_b1
        tot_cb += m_cb
        tot_inv += m_inv
        print(
            f"{r['name']:<10} | {len(r['prompt_ids']):>3} | {'YES' if s0_ok else 'NO':>9} | "
            f"{m_b1:>3}/{n:<3} ({100*m_b1/max(n,1):5.1f}%) | "
            f"{m_cb:>3}/{n:<3} ({100*m_cb/max(n,1):5.1f}%)  | "
            f"{m_inv:>3}/{n:<3} ({100*m_inv/max(n,1):5.1f}%)"
        )
    print("-" * 86)
    print(
        f"{'TOTAL':<10} | {'-':>3} | {tot_s0:>2}/{len(records):<6} | "
        f"{tot_b1:>3}/{tot_tok:<3} ({100*tot_b1/max(tot_tok,1):5.1f}%) | "
        f"{tot_cb:>3}/{tot_tok:<3} ({100*tot_cb/max(tot_tok,1):5.1f}%)  | "
        f"{tot_inv:>3}/{tot_tok:<3} ({100*tot_inv/max(tot_tok,1):5.1f}%)"
    )

    if tokenizer is not None:
        print("\n--- Side-by-Side Decoded Outputs (ALL 10 Prompts: vLLM vs µSmith-Ascend CB16) ---")
        for r in records:
            rid = int(r["req_id"])
            v_txt = r["decoded_text"].replace("\n", " ")[:180]
            o_txt = tokenizer.decode(ours_cb[rid], skip_special_tokens=True).replace("\n", " ")[:180]
            same = "EXACT" if r["generated_ids"] == ours_cb[rid][: len(r["generated_ids"])] else "DIFF "
            print(f"[{r['name']:<7}][{same}][vLLM] {v_txt}")
            print(f"[{r['name']:<7}][{same}][OURS] {o_txt}\n")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-Framework Accuracy Parity: vLLM-Ascend vs µSmith-Ascend.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect-vllm", action="store_true", help="Phase 1: Collect greedy outputs & top-5 logprobs from vLLM")
    mode.add_argument("--compare-ours", action="store_true", help="Phase 2: Compare vLLM outputs against µSmith-Ascend")

    # Phase 1 args
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--served-model-name", type=str, default="")
    parser.add_argument("--out", type=Path, default=Path("/tmp/vllm_eval.json"))

    # Shared / Phase 2 args
    parser.add_argument("--model", type=str, required=True, help="Path to HF model directory")
    parser.add_argument("--vllm-json", type=Path, default=Path("/tmp/vllm_eval.json"))
    parser.add_argument("--ref-pt", type=str, default="", help="Optional saved Unfused-BF16-Ref .pt for instant Step-0 logprob diff")
    parser.add_argument("--ref-only", action="store_true", help="Only run Part A (--ref-pt) without booting NPU workers")
    parser.add_argument("--gen-len", type=int, default=64)
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--quant", type=str, default="bf16", choices=["bf16", "w8a8"])
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--max-slots", type=int, default=64)
    parser.add_argument("--max-graph-batch", type=int, default=40)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--prefill-token-budget", type=int, default=4096)
    parser.add_argument("--buckets", type=int, nargs="+", default=None)
    parser.add_argument("--moe-crossover-t", type=int, default=16)
    parser.add_argument("--no-aclgraph", action="store_true")
    args = parser.parse_args()

    if args.collect_vllm:
        return collect_vllm_outputs(
            base_url=args.url,
            model_path=args.model,
            out_json=args.out,
            gen_len=args.gen_len,
            served_model_name=args.served_model_name,
        )
    return compare_against_vllm(args)


if __name__ == "__main__":
    raise SystemExit(main())
