"""CPU parity & correctness tests for Regime-II Enterprise Engine (`enterprise_engine/`).

Verifies:
  1. DP-optimal ACLGraph bucket planner strictly beats power-of-2 buckets and eliminates the 64->65 cliff.
  2. Chunked Prefill (chunk_size=4) matches full-sequence Prefill logits identically (< 1e-4).
  3. Interleaved Chunked Prefill + Heterogeneous Continuous Batching Decode (varying prompt lengths,
     varying gen lengths, mid-decode slot reuse, scratch_pos isolation) matches independent
     single-request reference generation 100% token-for-token!
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_engine.bucket_planner import (
    expected_pad_ratio,
    make_enterprise_concurrency_profile,
    select_bucket,
    solve_anchored_optimal_buckets,
)
from enterprise_engine.worker import EnterpriseReplicaWorker, EnterpriseRequest
from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext
from musmith_npu.model import Qwen3MoEModel


def _make_tiny_w8a8_model(max_seq_len: int = 64) -> tuple[Qwen3MoEModel, Qwen3MoEConfig]:
    torch.manual_seed(1234)
    cfg = Qwen3MoEConfig(
        vocab_size=128,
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
    ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)
    model = Qwen3MoEModel(
        cfg=cfg,
        ctx=ctx,
        max_seq_len=max_seq_len,
        dtype=torch.float32,
        attn_backend="sdpa",
        quant="w8a8",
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
            layer.moe.w_gate_up_i8.random_(-64, 64)
            layer.moe.w_gate_up_scale.uniform_(0.002, 0.01)
            layer.moe.w_down_i8.random_(-64, 64)
            layer.moe.w_down_scale.uniform_(0.002, 0.01)
    return model, cfg


def test_bucket_planner() -> None:
    profile = make_enterprise_concurrency_profile(target_mean_local_b=16.0, max_local_b=32, std=5.0)
    dp_buckets = solve_anchored_optimal_buckets(
        profile, max_buckets=7, max_batch=32, anchors=(1, 4, 8)
    )
    pow2_buckets = [1, 2, 4, 8, 16, 32]

    dp_waste = expected_pad_ratio(profile, dp_buckets)
    pow2_waste = expected_pad_ratio(profile, pow2_buckets)

    assert len(dp_buckets) <= 7
    assert dp_buckets[-1] == 32
    assert select_bucket(4, dp_buckets) == 4
    assert select_bucket(8, dp_buckets) == 8
    assert select_bucket(32, dp_buckets) == 32
    assert select_bucket(33, dp_buckets) is None  # Tier-3 Eager Overflow!
    assert dp_waste < pow2_waste * 0.5, f"Expected DP waste ({dp_waste:.3f}) << pow2 ({pow2_waste:.3f})"

    # Explicitly verify conc=65 -> local B=17 does NOT pad to 32!
    bkt_17 = select_bucket(17, dp_buckets)
    assert bkt_17 is not None and bkt_17 <= 20, f"B_local=17 should map tightly, got {bkt_17} from {dp_buckets}"
    print(
        f"[PASS] test_bucket_planner: dp_buckets={dp_buckets} (pad={dp_waste*100:.2f}% "
        f"vs pow2={pow2_waste*100:.2f}%, B=4->4, B=8->8, B=17->{bkt_17}, B=32->32, B=33->EagerOverflow)"
    )


def test_chunked_prefill_exact_parity() -> None:
    model, cfg = _make_tiny_w8a8_model(max_seq_len=64)
    worker_full = EnterpriseReplicaWorker(
        model, cfg, max_slots=4, max_seq_len=64, chunk_size=64, buckets=[1, 2, 4], use_aclgraph=False
    )
    worker_chunk = EnterpriseReplicaWorker(
        model, cfg, max_slots=4, max_seq_len=64, chunk_size=4, buckets=[1, 2, 4], use_aclgraph=False
    )

    prompt = [3, 17, 42, 9, 88, 11, 5, 102, 77, 19, 63, 4, 29]  # len = 13 -> chunks 4+4+4+1
    # 1. Full prefill
    full_ids = torch.tensor([prompt], dtype=torch.long)
    logits_full = worker_full.forward_chunk_prefill(
        full_ids, slot_id=0, start_pos=0, compute_next_token=True, return_logits=True
    )

    # 2. Chunked prefill (4 + 4 + 4 + 1)
    logits_chunk = None
    for off in range(0, len(prompt), 4):
        end = min(len(prompt), off + 4)
        c_ids = torch.tensor([prompt[off:end]], dtype=torch.long)
        logits_chunk = worker_chunk.forward_chunk_prefill(
            c_ids, slot_id=0, start_pos=off, compute_next_token=(end == len(prompt)), return_logits=True
        )

    assert logits_chunk is not None
    max_diff = (logits_full - logits_chunk).abs().max().item()
    assert max_diff < 1e-4, f"Chunked vs Full prefill logit diff too large: {max_diff}"
    assert int(logits_full.argmax(-1).item()) == int(logits_chunk.argmax(-1).item())
    print(f"[PASS] test_chunked_prefill_exact_parity: max_logit_diff={max_diff:.2e}")


def test_ragged_batched_chunked_prefill_parity() -> None:
    """Verify Stage-4C ragged batched chunked prefill matches single-request unchunked prefill identically."""
    model, cfg = _make_tiny_w8a8_model(max_seq_len=64)
    w_ref = EnterpriseReplicaWorker(
        model, cfg, max_slots=4, max_seq_len=64, chunk_size=64, prefill_token_budget=64,
        buckets=[1, 2, 4], use_aclgraph=False,
    )
    w_bat = EnterpriseReplicaWorker(
        model, cfg, max_slots=4, max_seq_len=64, chunk_size=5, prefill_token_budget=12,
        buckets=[1, 2, 4], use_aclgraph=False,
    )

    p0 = [3, 17, 42, 9, 88]                          # len=5 (1 full chunk)
    p1 = [7, 18, 29, 40, 51, 62, 73, 84, 95, 106, 117]  # len=11 (5 + 5 + 1 across 3 ragged steps!)
    p2 = [11, 22, 33, 44, 55, 66, 77]                # len=7 (5 + 2)

    ref_logits = []
    for slot, p in enumerate((p0, p1, p2)):
        lg = w_ref.forward_chunk_prefill(
            torch.tensor([p], dtype=torch.long), slot_id=slot, start_pos=0,
            compute_next_token=True, return_logits=True,
        )
        ref_logits.append(lg)

    # Step 1: pack p0[0:5] (last) + p1[0:5] (mid) + p2[0:2] (mid) -> heterogeneous ragged batch!
    lg_step1 = w_bat.forward_batched_chunk_prefill(
        [(0, 0, p0, True), (1, 0, p1[:5], False), (2, 0, p2[:2], False)],
        return_logits=True,
    )
    assert lg_step1 is not None and lg_step1.shape[0] == 1

    # Step 2: pack p1[5:10] (mid) + p2[2:7] (last, start_pos=2!)
    lg_step2 = w_bat.forward_batched_chunk_prefill(
        [(1, 5, p1[5:10], False), (2, 2, p2[2:], True)],
        return_logits=True,
    )
    assert lg_step2 is not None and lg_step2.shape[0] == 1

    # Step 3: finish p1[10:11] (last, start_pos=10)
    lg_step3 = w_bat.forward_batched_chunk_prefill(
        [(1, 10, p1[10:], True)],
        return_logits=True,
    )
    assert lg_step3 is not None and lg_step3.shape[0] == 1

    d0 = (lg_step1[0] - ref_logits[0][0]).abs().max().item()
    d1 = (lg_step3[0] - ref_logits[1][0]).abs().max().item()
    d2 = (lg_step2[0] - ref_logits[2][0]).abs().max().item()
    max_d = max(d0, d1, d2)
    assert max_d < 1e-4, f"Ragged batched prefill logit diff too large: {d0}, {d1}, {d2}"
    print(f"[PASS] test_ragged_batched_chunked_prefill_parity: max_logit_diff={max_d:.2e}")


def test_heterogeneous_continuous_batching_parity() -> None:
    model, cfg = _make_tiny_w8a8_model(max_seq_len=64)

    test_cases = [
        # (req_id, prompt_ids, max_new_tokens)
        (0, [10, 21, 32, 43, 54], 6),                        # L=5, gen=6
        (1, [7, 18, 29, 40, 51, 62, 73, 84, 95, 106, 117], 4),  # L=11, gen=4 (3 chunks!)
        (2, [3, 14, 25, 36, 47, 58, 69], 5),                 # L=7, gen=5
        (3, [99, 88, 77, 66, 55, 44], 5),                    # L=6, gen=5 (tests slot reuse when max_slots=3!)
    ]

    # 1. Independent single-request reference (no chunking, no batching, no slot reuse)
    ref_outputs = {}
    ref_worker = EnterpriseReplicaWorker(
        model, cfg, max_slots=1, max_seq_len=64, chunk_size=64, buckets=[1], use_aclgraph=False
    )
    for rid, p, gen_len in test_cases:
        ref_worker.reset_state()
        ref_worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p, max_new_tokens=gen_len))
        res = ref_worker.run_until_complete()
        assert len(res) == 1
        ref_outputs[rid] = res[0].generated_ids

    # 2. Interleaved Ragged Batched Chunked Prefill (chunk=4, budget=10) + Heterogeneous CB Decode
    cb_worker = EnterpriseReplicaWorker(
        model,
        cfg,
        max_slots=3,
        max_seq_len=64,
        chunk_size=4,
        prefill_token_budget=10,
        buckets=[1, 2, 3],
        use_aclgraph=False,
        chunks_per_decode=1,
    )
    # Submit req 0 and req 1 initially, step twice so req 0 is decoding while req 1 is mid-chunked-prefill,
    # then inject req 2 & req 3 (req 3 waits in waiting_queue and reuses first freed slot!).
    cb_worker.add_request(EnterpriseRequest(req_id=0, prompt_ids=test_cases[0][1], max_new_tokens=test_cases[0][2]))
    cb_worker.add_request(EnterpriseRequest(req_id=1, prompt_ids=test_cases[1][1], max_new_tokens=test_cases[1][2]))

    results = []
    results.extend(cb_worker.step())
    results.extend(cb_worker.step())
    cb_worker.add_request(EnterpriseRequest(req_id=2, prompt_ids=test_cases[2][1], max_new_tokens=test_cases[2][2]))
    cb_worker.add_request(EnterpriseRequest(req_id=3, prompt_ids=test_cases[3][1], max_new_tokens=test_cases[3][2]))
    results.extend(cb_worker.run_until_complete())

    assert len(results) == len(test_cases)
    got_outputs = {r.req_id: r.generated_ids for r in results}
    for rid in ref_outputs:
        assert got_outputs[rid] == ref_outputs[rid], (
            f"Mismatch on req_id={rid}!\n  got={got_outputs[rid]}\n  ref={ref_outputs[rid]}"
        )

    # 3. Verify Tier-3 Eager Overflow (max_slots=4, buckets=[1, 2] -> 4 active slots trigger overflow!)
    ov_worker = EnterpriseReplicaWorker(
        model,
        cfg,
        max_slots=4,
        max_graph_batch=2,
        max_seq_len=64,
        chunk_size=4,
        buckets=[1, 2],
        use_aclgraph=False,
        chunks_per_decode=2,
    )
    for rid, p, gen_len in test_cases:
        ov_worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p, max_new_tokens=gen_len))
    ov_res = ov_worker.run_until_complete()
    assert ov_worker.stats_overflow_steps > 0, "Expected Tier-3 overflow steps to trigger!"
    ov_outputs = {r.req_id: r.generated_ids for r in ov_res}
    for rid in ref_outputs:
        assert ov_outputs[rid] == ref_outputs[rid], f"Overflow mismatch on req_id={rid}!"

    print(
        f"[PASS] test_heterogeneous_continuous_batching_parity: all {len(test_cases)} heterogeneous "
        f"requests matched single-request reference 100% token-for-token! "
        f"(cb_steps={cb_worker.stats_decode_steps}, overflow_steps={ov_worker.stats_overflow_steps})"
    )


if __name__ == "__main__":
    test_bucket_planner()
    test_chunked_prefill_exact_parity()
    test_ragged_batched_chunked_prefill_parity()
    test_heterogeneous_continuous_batching_parity()
    print("\nALL ENTERPRISE ENGINE CPU TESTS PASSED!")
