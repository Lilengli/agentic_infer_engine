#!/usr/bin/env python3
"""End-to-End 48-Layer Accuracy & Cross-Batch Invariance Auditor for µSmith-Ascend.

Verifies that our 14 Custom Ascend C Kernels (VarPos + CompactGroupedCubeGemm [BF16/W8A8] +
FusedTopkSoftmaxRenorm) + ACLGraph + Ragged Batched Chunked Prefill + Continuous Batching
preserve exact model quality on real 48-layer `Qwen3-30B-A3B` weights (loads weights ONCE!):

  Level 1 (Full-Vocab 151,936-D Logit Fidelity across 48 Layers):
    Compares Pure Unfused PyTorch/CANN Reference (zero custom ops, zero ACLGraph, unchunked B=1)
    vs Full Accelerated Engine at B=1, B=8, B=16, B=32 (directly testing CompactGroupedCubeGemm
    + VarPos + FusedTopkSoftmaxRenorm stacked through all 48 layers!):
      - Cosine Similarity, KL-Divergence KL(P_ref || P_acc), Top-1 & Top-5 Argmax Agreement.

  Level 2 (64-Token Greedy Text Parity + Cross-Batch Invariance):
    Runs 10 diverse prompts (math, Python coding, reasoning, Chinese & English) with:
      (A) Unfused B=1 Reference (no custom ops, no chunking, no batching)
      (B) Accelerated B=1 (custom ops + ACLGraph)
      (C) Accelerated Heterogeneous Continuous Batching (conc=16 with forced chunking + filler
          prompts of varying lengths -> proves zero KV slot leakage / scratch_pos contamination!)

Usage on Ascend 910B2C:
  # 1. Verify Lossless BF16 (TP=2 pure HCCS on NPU3+NPU5):
  source /tmp/musmith_ops_build/env.sh
  ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29801 \
    scripts/verify_e2e_accuracy.py \
    --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
    --quant bf16 --manifest /tmp/musmith_ops_build/manifest.json

  # 2. Verify Hybrid W8A8 (TP=1 on NPU0, compares vs unfused BF16 or W8A8 ref):
  source /tmp/musmith_ops_build/env.sh
  ASCEND_RT_VISIBLE_DEVICES=0 python3 scripts/verify_e2e_accuracy.py \
    --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
    --quant w8a8 --manifest /tmp/musmith_ops_build/manifest.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

import musmith_npu.kernels as kernels_mod
from enterprise_engine.worker import (
    EnterpriseReplicaWorker,
    EnterpriseRequest,
    get_cann_prefill_fastpaths,
    set_cann_prefill_fastpaths,
)
from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import (
    DistContext,
    barrier,
    destroy_distributed,
    init_distributed,
    synchronize,
)
from musmith_npu.model import Qwen3MoEModel
from musmith_npu.weights import load_qwen3_moe_weights


EVAL_PROMPTS: List[Tuple[str, str]] = [
    ("math_1", "Solve step by step and give the final integer answer: If a train travels at 72 km/h for 2.5 hours and then 90 km/h for 1.5 hours, what is the total distance traveled in km?"),
    ("math_2", "Compute the exact value of (17 * 23) - (14 * 19). Show the arithmetic briefly."),
    ("code_1", "Write a concise Python function `is_prime(n: int) -> bool` using trial division up to sqrt(n)."),
    ("code_2", "Write a Python function to reverse a singly linked list iteratively in O(n) time and O(1) space."),
    ("tech_1", "Explain what FlashAttention is and why it reduces HBM traffic in three concise sentences."),
    ("tech_2", "Explain the difference between Tensor Parallelism and Data Parallelism in LLM serving in two sentences."),
    ("zh_1", "请用三句话简洁解释什么是 Mixture of Experts (MoE) 模型以及它的主要优势。"),
    ("zh_2", "小明有 48 个苹果，给了小红三分之一，又吃掉了 5 个，请问小明还剩多少个苹果？请一步步计算。"),
    ("logic_1", "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Answer Yes or No and explain in one sentence."),
    ("fact_1", "List the 4 inner rocky planets of the Solar System in order from closest to farthest from the Sun."),
]


def _logit_metrics(logits_ref: torch.Tensor, logits_test: torch.Tensor) -> Dict[str, float]:
    r = logits_ref.float().reshape(-1)
    t = logits_test.float().reshape(-1)
    cos = F.cosine_similarity(r.unsqueeze(0), t.unsqueeze(0)).item()
    l2_rel = ((t - r).norm() / r.norm().clamp(min=1e-8)).item()
    max_abs = (t - r).abs().max().item()
    p_ref = F.softmax(r, dim=-1)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_test = F.log_softmax(t, dim=-1)
    kl = (p_ref * (log_p_ref - log_p_test)).sum().clamp(min=0.0).item()
    top1_match = float(int(r.argmax().item()) == int(t.argmax().item()))
    top5_ref = set(torch.topk(r, 5).indices.tolist())
    top5_test = set(torch.topk(t, 5).indices.tolist())
    top5_overlap = len(top5_ref & top5_test) / 5.0
    return {
        "cos": cos,
        "l2_rel": l2_rel,
        "max_abs": max_abs,
        "kl": kl,
        "top1": top1_match,
        "top5": top5_overlap,
    }


def _build_mock_model(ctx: DistContext, quant: str, max_seq_len: int) -> Tuple[Qwen3MoEModel, Qwen3MoEConfig]:
    torch.manual_seed(2026)
    cfg = Qwen3MoEConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=max_seq_len,
    )
    model = Qwen3MoEModel(
        cfg=cfg, ctx=ctx, max_seq_len=max_seq_len, dtype=torch.float32, attn_backend="sdpa", quant=quant
    )
    with torch.no_grad():
        model.embed_tokens.normal_(0, 0.05)
        model.norm_weight.fill_(1.0)
        model.lm_head_weight.normal_(0, 0.05)
        for layer in model.layers:
            layer.input_layernorm_weight.fill_(1.0)
            layer.post_attention_layernorm_weight.fill_(1.0)
            layer.wqkv.normal_(0, 0.05)
            layer.wo.normal_(0, 0.05)
            layer.q_norm_weight.fill_(1.0)
            layer.k_norm_weight.fill_(1.0)
            layer.moe.gate_weight.normal_(0, 0.1)
            if quant == "w8a8":
                layer.moe.w_gate_up_i8.random_(-64, 64)
                layer.moe.w_gate_up_scale.uniform_(0.002, 0.01)
                layer.moe.w_down_i8.random_(-64, 64)
                layer.moe.w_down_scale.uniform_(0.002, 0.01)
            else:
                layer.moe.w_gate_up.normal_(0, 0.05)
                layer.moe.w_down.normal_(0, 0.05)
    return model, cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-End 48-layer Accuracy & Invariance Auditor.")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--quant", type=str, default="bf16", choices=["bf16", "w8a8"])
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--gen-len", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--test-batches", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument(
        "--save-ref",
        type=str,
        default="",
        help="Save pure-unfused Pass-A reference logits & 64-tok greedy outputs to .pt (e.g. from BF16 TP=2)",
    )
    parser.add_argument(
        "--load-ref",
        type=str,
        default="",
        help="Load Pass-A reference .pt (e.g. BF16 ground truth) to audit W8A8 directly vs BF16!",
    )
    parser.add_argument("--mock-cpu", action="store_true", help="Run fast local CPU smoke check")
    args = parser.parse_args()

    ctx = init_distributed(force_cpu=args.mock_cpu)
    is_main = ctx.is_main
    dtype = torch.float32 if args.mock_cpu else torch.bfloat16

    if not args.mock_cpu and Path(args.manifest).is_file():
        kernels_mod.load_custom_kernels(args.manifest, verbose=is_main)

    saved_kernels = dict(kernels_mod._CUSTOM_KERNELS)
    if is_main:
        print(
            f"=== µSmith-Ascend E2E Accuracy Auditor (quant={args.quant.upper()}, TP={ctx.world_size}, "
            f"custom_ops={len(saved_kernels)}) ===",
            flush=True,
        )

    tokenizer = None
    if args.mock_cpu:
        model, cfg = _build_mock_model(ctx, args.quant, args.max_seq_len)
        prompt_ids_list = [
            [(i * 7 + j * 13) % 200 + 5 for j in range(12 + (i % 5) * 3)]
            for i in range(len(EVAL_PROMPTS))
        ]
    else:
        assert args.model, "--model is required unless --mock-cpu is set"
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        cfg = Qwen3MoEConfig.from_pretrained(args.model)
        model = Qwen3MoEModel(
            cfg=cfg,
            ctx=ctx,
            max_seq_len=args.max_seq_len,
            dtype=dtype,
            attn_backend="auto",
            quant=args.quant,
        )
        load_qwen3_moe_weights(model, args.model, cfg, ctx, dtype=dtype, quant=args.quant, verbose=is_main)
        prompt_ids_list = [tokenizer.encode(txt) for _, txt in EVAL_PROMPTS]

    max_b = max(max(args.test_batches), 16)
    worker = EnterpriseReplicaWorker(
        model=model,
        cfg=cfg,
        replica_id=0,
        max_slots=max_b + 4,
        max_graph_batch=max_b,
        max_seq_len=args.max_seq_len,
        chunk_size=1024,
        prefill_token_budget=4096,
        buckets=[1, 8, 16, max_b],
        use_aclgraph=False,  # Start eager for Level-1 reference pass
        moe_crossover_t=16,
    )

    saved_cann_fastpaths = get_cann_prefill_fastpaths()
    if is_main:
        print(
            f"[auditor] Probed Stage-5B CANN prefill fastpaths: {saved_cann_fastpaths} "
            f"(strictly DISABLED during Reference Pass A, ENABLED during Accelerated Pass B/C!)",
            flush=True,
        )

    # =========================================================================
    # LEVEL 1: Full-Vocab 48-Layer Logit Fidelity across Prefill + Decode B=1..32
    # =========================================================================
    if args.load_ref:
        ref_blob = torch.load(args.load_ref, map_location="cpu", weights_only=False)
        ref_label = ref_blob.get("ref_label", Path(args.load_ref).name)
        ref_prefill_logits = ref_blob["ref_prefill_logits"]
        ref_decode1_logits = ref_blob["ref_decode1_logits"]
        ref_first_toks = ref_blob["ref_first_toks"]
        ref_gens = ref_blob["ref_gens"]
        if is_main:
            print(f"[auditor] Loaded external ground-truth reference '{ref_label}' from {args.load_ref}", flush=True)
    else:
        ref_label = f"Unfused-{args.quant.upper()}-Ref"
        # Build PURE unfused reference logits: ZERO custom Ascend C ops AND ZERO Stage-5B CANN fastpaths!
        kernels_mod._CUSTOM_KERNELS.clear()
        set_cann_prefill_fastpaths(moe_permute=False, gating_topk=False, pfa_sparse_mode2=False)
        ref_prefill_logits = []
        ref_decode1_logits = []
        ref_first_toks = []

        for p_ids in prompt_ids_list:
            worker.reset_state()
            t_p = torch.tensor([p_ids], dtype=torch.long, device=ctx.device)
            lg0 = worker.forward_chunk_prefill(t_p, slot_id=0, start_pos=0, compute_next_token=True, return_logits=True)
            tok0 = int(lg0.argmax(dim=-1).item())
            worker._init_slot_mask_after_prefill(0, len(p_ids))

            tok_in = torch.tensor([[tok0]], dtype=torch.long, device=ctx.device)
            pos_in = torch.tensor([len(p_ids)], dtype=torch.long, device=ctx.device)
            worker.slot_bool_mask[:1].scatter_(3, pos_in.view(1, 1, 1, 1), False)
            if worker.slot_add_mask is not None:
                worker.slot_add_mask[:1].scatter_(3, pos_in.view(1, 1, 1, 1), 0.0)
            lg1 = worker.forward_decode_varpos(tok_in, pos_in, b_bkt=1, return_logits=True)

            ref_prefill_logits.append(lg0[0].detach().cpu())
            ref_decode1_logits.append(lg1[0].detach().cpu())
            ref_first_toks.append(tok0)
        synchronize(ctx)

    if is_main:
        print(
            f"\n--- [Level 1] 48-Layer Full-Vocab Logit Fidelity: {ref_label} vs Full Accelerated Engine ---"
        )
        print(
            f"{'Stage/B':>8} | {'N':>3} | {'Active Kernel / Fastpath':<28} | {'CosSim':>9} | {'KL_Div':>9} | "
            f"{'L2_Rel':>9} | {'Top1%':>6} | {'Top5%':>6}"
        )
        print("-" * 98)

    # Restore ALL custom Ascend C ops AND Stage-5B CANN prefill fastpaths!
    kernels_mod._CUSTOM_KERNELS.update(saved_kernels)
    set_cann_prefill_fastpaths(**saved_cann_fastpaths)

    # 1A. Directly audit Stage-5B Ragged Batched Prefill (incl. uniform sparse_mode=2 + fused MoE permute!)
    worker.reset_state()
    prefill_items = [(s, 0, prompt_ids_list[s], True) for s in range(len(prompt_ids_list))]
    lg0_acc = worker.forward_batched_chunk_prefill(prefill_items, return_logits=True).detach().cpu()
    synchronize(ctx)
    ms_pf = [_logit_metrics(ref_prefill_logits[s], lg0_acc[s]) for s in range(len(prompt_ids_list))]
    avg_pf = {k: sum(m[k] for m in ms_pf) / len(ms_pf) for k in ms_pf[0]}
    pf_label = "Stage5B-RaggedPrefill" if saved_cann_fastpaths["moe_permute"] else "RaggedPrefill"
    if is_main:
        print(
            f"{'Prefill':>8} | {len(prompt_ids_list):>3} | {pf_label:<28} | {avg_pf['cos']:>9.6f} | "
            f"{avg_pf['kl']:>9.2e} | {avg_pf['l2_rel']:>9.2e} | {avg_pf['top1']*100:>5.1f}% | "
            f"{avg_pf['top5']*100:>5.1f}%",
            flush=True,
        )

    # 1B. Audit Decode Step-1 across B = 1, 8, 16, 32 (for B < len(prompts), sweep ALL 10 prompts so N >= 10!)
    for b_test in args.test_batches:
        ms = []
        num_waves = (len(prompt_ids_list) + b_test - 1) // b_test if b_test < len(prompt_ids_list) else 1
        for wave in range(num_waves):
            worker.reset_state()
            batch_items = []
            tok_list = []
            pos_list = []
            src_indices = []
            for s in range(b_test):
                src_idx = (wave * b_test + s) % len(prompt_ids_list)
                src_indices.append(src_idx)
                batch_items.append((s, 0, prompt_ids_list[src_idx], True))
            _ = worker.forward_batched_chunk_prefill(batch_items, return_logits=False)
            for s, src_idx in enumerate(src_indices):
                p_len = len(prompt_ids_list[src_idx])
                worker._init_slot_mask_after_prefill(s, p_len)
                tok_list.append(ref_first_toks[src_idx])
                pos_list.append(p_len)

            tok_t = torch.tensor(tok_list, dtype=torch.long, device=ctx.device).view(b_test, 1)
            pos_t = torch.tensor(pos_list, dtype=torch.long, device=ctx.device)
            worker.slot_bool_mask[:b_test].scatter_(3, pos_t.view(b_test, 1, 1, 1), False)
            if worker.slot_add_mask is not None:
                worker.slot_add_mask[:b_test].scatter_(3, pos_t.view(b_test, 1, 1, 1), 0.0)

            lg1_acc = worker.forward_decode_varpos(tok_t, pos_t, b_bkt=b_test, return_logits=True).detach().cpu()
            synchronize(ctx)

            for s, src_idx in enumerate(src_indices):
                if wave * b_test + s < max(b_test, len(prompt_ids_list)):
                    ms.append(_logit_metrics(ref_decode1_logits[src_idx], lg1_acc[s]))

        avg = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}

        if args.mock_cpu:
            k_label = "CPU_Ref"
        elif b_test <= 4:
            k_label = "IndexedCubeGemv" + ("Int8" if args.quant == "w8a8" else "Bf16")
        else:
            k_label = "CompactGroupedCube" + ("Int8" if args.quant == "w8a8" else "Bf16")

        if is_main:
            print(
                f"{f'Dec-B{b_test}':>8} | {len(ms):>3} | {k_label:<28} | {avg['cos']:>9.6f} | {avg['kl']:>9.2e} | "
                f"{avg['l2_rel']:>9.2e} | {avg['top1']*100:>5.1f}% | {avg['top5']*100:>5.1f}%",
                flush=True,
            )

    # =========================================================================
    # LEVEL 2: 64-Token Greedy Text Parity & Cross-Batch Invariance (B=1 vs conc=16 CB)
    # =========================================================================
    if is_main:
        print(
            f"\n--- [Level 2] {args.gen_len}-Token Greedy Generation Parity & Continuous-Batching Invariance ---",
            flush=True,
        )

    # (A) Unfused B=1 Reference (zero custom ops, zero Stage-5B CANN fastpaths, no chunking, no ACLGraph)
    if not args.load_ref:
        kernels_mod._CUSTOM_KERNELS.clear()
        set_cann_prefill_fastpaths(moe_permute=False, gating_topk=False, pfa_sparse_mode2=False)
        worker.use_aclgraph = False
        worker.chunk_size = 1024
        ref_gens = {}
        for rid, p_ids in enumerate(prompt_ids_list):
            worker.reset_state()
            worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=args.gen_len, ignore_eos=True))
            res = worker.run_until_complete()
            ref_gens[rid] = res[0].generated_ids
        synchronize(ctx)

        if args.save_ref and is_main:
            Path(args.save_ref).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "ref_label": ref_label,
                    "quant": args.quant,
                    "ref_prefill_logits": ref_prefill_logits,
                    "ref_decode1_logits": ref_decode1_logits,
                    "ref_first_toks": ref_first_toks,
                    "ref_gens": ref_gens,
                },
                args.save_ref,
            )
            print(f"[auditor] Saved pure-unfused ground-truth reference to {args.save_ref}", flush=True)

    # (B) Accelerated B=1 (All 14 custom ops + Stage-5B CANN fastpaths + ACLGraph)
    kernels_mod._CUSTOM_KERNELS.update(saved_kernels)
    set_cann_prefill_fastpaths(**saved_cann_fastpaths)
    worker.use_aclgraph = bool((not args.mock_cpu) and ctx.is_npu)
    if worker.use_aclgraph:
        worker.warmup_and_capture_all_buckets(verbose=is_main)

    acc_b1_gens: Dict[int, List[int]] = {}
    for rid, p_ids in enumerate(prompt_ids_list):
        worker.reset_state()
        worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=args.gen_len, ignore_eos=True))
        res = worker.run_until_complete()
        acc_b1_gens[rid] = res[0].generated_ids
    synchronize(ctx)

    # (C) Accelerated Heterogeneous Continuous Batching (conc=16 with forced chunk_size=16 + 6 extra fillers!)
    worker.reset_state()
    worker.chunk_size = 16
    worker.prefill_token_budget = 64
    for rid, p_ids in enumerate(prompt_ids_list):
        worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=args.gen_len, ignore_eos=True))
    # Inject 6 heterogeneous filler requests so active batch crosses B=16 CompactGroupedCubeGemm!
    for f_i in range(6):
        src = prompt_ids_list[f_i]
        filler = src[: max(8, len(src) - 3)]
        worker.add_request(
            EnterpriseRequest(req_id=100 + f_i, prompt_ids=filler, max_new_tokens=args.gen_len, ignore_eos=True)
        )
    cb_results = worker.run_until_complete()
    acc_cb_gens = {r.req_id: r.generated_ids for r in cb_results if r.req_id < len(prompt_ids_list)}
    synchronize(ctx)

    if is_main:
        print(
            f"{'Prompt':<10} | {'Len':>3} | {'Ref vs Acc-B1':>14} | {'Ref vs Acc-CB16':>15} | {'Acc-B1 vs CB16':>15}"
        )
        print("-" * 72)
        tot_tok = 0
        tot_b1_match = 0
        tot_cb_match = 0
        tot_inv_match = 0
        for rid, (name, _) in enumerate(EVAL_PROMPTS):
            r_toks = ref_gens[rid]
            b1_toks = acc_b1_gens[rid]
            cb_toks = acc_cb_gens[rid]
            m_b1 = sum(a == b for a, b in zip(r_toks, b1_toks))
            m_cb = sum(a == b for a, b in zip(r_toks, cb_toks))
            m_inv = sum(a == b for a, b in zip(b1_toks, cb_toks))
            n = len(r_toks)
            tot_tok += n
            tot_b1_match += m_b1
            tot_cb_match += m_cb
            tot_inv_match += m_inv
            print(
                f"{name:<10} | {len(prompt_ids_list[rid]):>3} | "
                f"{m_b1:>3}/{n:<3} ({100*m_b1/n:5.1f}%) | "
                f"{m_cb:>3}/{n:<3} ({100*m_cb/n:5.1f}%) | "
                f"{m_inv:>3}/{n:<3} ({100*m_inv/n:5.1f}%)"
            )
        print("-" * 72)
        print(
            f"{'TOTAL':<10} | {'-':>3} | "
            f"{tot_b1_match:>3}/{tot_tok:<3} ({100*tot_b1_match/tot_tok:5.1f}%) | "
            f"{tot_cb_match:>3}/{tot_tok:<3} ({100*tot_cb_match/tot_tok:5.1f}%) | "
            f"{tot_inv_match:>3}/{tot_tok:<3} ({100*tot_inv_match/tot_tok:5.1f}%)"
        )

        if tokenizer is not None:
            print("\n--- Side-by-Side Decoded Output Samples (All Diverging Prompts + Core Samples) ---")
            show_rids = sorted(
                {0, 2, 6, 7}
                | {
                    rid
                    for rid in range(len(EVAL_PROMPTS))
                    if ref_gens[rid] != acc_cb_gens[rid] or acc_b1_gens[rid] != acc_cb_gens[rid]
                }
            )
            for rid in show_rids:
                name, _ = EVAL_PROMPTS[rid]
                txt_ref = tokenizer.decode(ref_gens[rid], skip_special_tokens=True).replace("\n", " ")[:200]
                txt_cb = tokenizer.decode(acc_cb_gens[rid], skip_special_tokens=True).replace("\n", " ")[:200]
                print(f"[{name}][REF ] {txt_ref}")
                print(f"[{name}][CB16] {txt_cb}\n")

    barrier(ctx)
    destroy_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
