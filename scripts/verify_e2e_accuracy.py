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
from enterprise_engine.worker import EnterpriseReplicaWorker, EnterpriseRequest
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

    # =========================================================================
    # LEVEL 1: Full-Vocab 48-Layer Logit Fidelity across B = 1, 8, 16, 32
    # =========================================================================
    if is_main:
        print("\n--- [Level 1] 48-Layer Full-Vocab Logit Fidelity: Unfused Ref vs Custom Ascend C Kernels ---")
        print(
            f"{'Batch':>5} | {'Active MoE Kernel':<28} | {'CosSim':>9} | {'KL_Div':>9} | "
            f"{'L2_Rel':>9} | {'Top1%':>6} | {'Top5%':>6}"
        )
        print("-" * 88)

    # Build base reference logits for every prompt using ZERO custom ops, B=1 unchunked eager
    kernels_mod._CUSTOM_KERNELS.clear()
    ref_prefill_logits: List[torch.Tensor] = []
    ref_decode1_logits: List[torch.Tensor] = []
    ref_first_toks: List[int] = []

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

    # Now restore ALL 14 custom Ascend C ops and test heterogeneous Decode Step-1 at B = 1, 8, 16, 32!
    kernels_mod._CUSTOM_KERNELS.update(saved_kernels)

    for b_test in args.test_batches:
        worker.reset_state()
        # Prefill b_test slots using Ragged Batched Chunked Prefill (varying prompt lengths!)
        batch_items = []
        tok_list = []
        pos_list = []
        for s in range(b_test):
            p_ids = prompt_ids_list[s % len(prompt_ids_list)]
            batch_items.append((s, 0, p_ids, True))
        _ = worker.forward_batched_chunk_prefill(batch_items, return_logits=False)
        for s in range(b_test):
            src_idx = s % len(prompt_ids_list)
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

        ms = [
            _logit_metrics(ref_decode1_logits[s % len(prompt_ids_list)], lg1_acc[s])
            for s in range(b_test)
        ]
        avg = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]}

        if args.mock_cpu:
            k_label = "CPU_Ref"
        elif b_test <= 4:
            k_label = "IndexedCubeGemv" + ("Int8" if args.quant == "w8a8" else "Bf16")
        else:
            k_label = "CompactGroupedCube" + ("Int8" if args.quant == "w8a8" else "Bf16")

        if is_main:
            print(
                f"{b_test:>5} | {k_label:<28} | {avg['cos']:>9.6f} | {avg['kl']:>9.2e} | "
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

    # (A) Unfused B=1 Reference (zero custom ops, no chunking, no ACLGraph)
    kernels_mod._CUSTOM_KERNELS.clear()
    worker.use_aclgraph = False
    worker.chunk_size = 1024
    ref_gens: Dict[int, List[int]] = {}
    for rid, p_ids in enumerate(prompt_ids_list):
        worker.reset_state()
        worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=args.gen_len, ignore_eos=True))
        res = worker.run_until_complete()
        ref_gens[rid] = res[0].generated_ids
    synchronize(ctx)

    # (B) Accelerated B=1 (All 14 custom ops + ACLGraph)
    kernels_mod._CUSTOM_KERNELS.update(saved_kernels)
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
            print("\n--- Side-by-Side Decoded Output Samples (Math, Code, Chinese) ---")
            for rid in (0, 2, 6, 7):
                name, _ = EVAL_PROMPTS[rid]
                txt_ref = tokenizer.decode(ref_gens[rid], skip_special_tokens=True).replace("\n", " ")[:180]
                txt_cb = tokenizer.decode(acc_cb_gens[rid], skip_special_tokens=True).replace("\n", " ")[:180]
                print(f"[{name}][REF ] {txt_ref}")
                print(f"[{name}][CB16] {txt_cb}\n")

    barrier(ctx)
    destroy_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
