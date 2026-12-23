"""CPU parity & correctness tests for Regime-II Enterprise Engine (`enterprise_engine/`).

Verifies:
  1. DP-optimal ACLGraph bucket planner strictly beats power-of-2 buckets and eliminates the 64->65 cliff.
  2. Chunked Prefill (chunk_size=4) matches full-sequence Prefill logits identically (< 1e-4).
  3. Interleaved Chunked Prefill + Heterogeneous Continuous Batching Decode (varying prompt lengths,
     varying gen lengths, mid-decode slot reuse, scratch_pos isolation) matches independent
     single-request reference generation 100% token-for-token!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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

    # Also explicitly test uniform start_pos==0 equal-length Batched PFA fastpath!
    w_bat.reset_state()
    p_u0 = [11, 22, 33, 44, 55, 66, 77]
    p_u1 = [77, 66, 55, 44, 33, 22, 11]
    lg_u_ref0 = w_ref.forward_chunk_prefill(torch.tensor([p_u0], dtype=torch.long), 0, 0, True, True)
    lg_u_ref1 = w_ref.forward_chunk_prefill(torch.tensor([p_u1], dtype=torch.long), 1, 0, True, True)
    lg_u_bat = w_bat.forward_batched_chunk_prefill([(0, 0, p_u0, True), (1, 0, p_u1, True)], return_logits=True)
    assert lg_u_bat is not None and lg_u_bat.shape[0] == 2
    du = max(
        (lg_u_bat[0] - lg_u_ref0[0]).abs().max().item(),
        (lg_u_bat[1] - lg_u_ref1[0]).abs().max().item(),
    )
    assert du < 1e-4, f"Uniform batched prefill logit diff too large: {du}"
    print(f"[PASS] test_ragged_batched_chunked_prefill_parity: ragged_diff={max_d:.2e}, uniform_diff={du:.2e}")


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


def _tp2_worker_entry(rank: int, port: int, state_dict_tp1: dict, test_cases: list, pipe_conn, out_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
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
            max_position_embeddings=64,
        )
        ctx = DistContext(rank=rank, local_rank=rank, world_size=2, device=torch.device("cpu"), is_npu=False)
        model = Qwen3MoEModel(
            cfg=cfg, ctx=ctx, max_seq_len=64, dtype=torch.float32, attn_backend="sdpa", quant="bf16"
        )
        # Shard TP=1 weights cleanly into TP=2 rank slices
        with torch.no_grad():
            model.embed_tokens.copy_(state_dict_tp1["embed_tokens"])
            model.norm_weight.copy_(state_dict_tp1["norm_weight"])
            v_loc = cfg.vocab_size // 2
            model.lm_head_weight.copy_(state_dict_tp1["lm_head_weight"][rank * v_loc : (rank + 1) * v_loc])
            for i, layer in enumerate(model.layers):
                p = f"layers.{i}."
                layer.input_layernorm_weight.copy_(state_dict_tp1[p + "input_layernorm_weight"])
                layer.post_attention_layernorm_weight.copy_(state_dict_tp1[p + "post_attention_layernorm_weight"])
                layer.q_norm_weight.copy_(state_dict_tp1[p + "q_norm_weight"])
                layer.k_norm_weight.copy_(state_dict_tp1[p + "k_norm_weight"])
                # Split fused wqkv [q_full + k_full + v_full, H] into rank's Q, K, V slices
                q_full = cfg.num_attention_heads * cfg.head_dim
                kv_full = cfg.num_key_value_heads * cfg.head_dim
                wq, wk, wv = torch.split(state_dict_tp1[p + "wqkv"], [q_full, kv_full, kv_full], dim=0)
                q_l, kv_l = q_full // 2, kv_full // 2
                layer.wqkv.copy_(
                    torch.cat(
                        [
                            wq[rank * q_l : (rank + 1) * q_l],
                            wk[rank * kv_l : (rank + 1) * kv_l],
                            wv[rank * kv_l : (rank + 1) * kv_l],
                        ],
                        dim=0,
                    )
                )
                layer.wo.copy_(state_dict_tp1[p + "wo"][:, rank * q_l : (rank + 1) * q_l])
                layer.moe.gate_weight.copy_(state_dict_tp1[p + "moe.gate_weight"])
                # w_gate_up is [E, H, 2*I_full] -> split gate and up halves along dim 2
                i_full = cfg.moe_intermediate_size
                i_l = i_full // 2
                wg, wu = torch.split(state_dict_tp1[p + "moe.w_gate_up"], [i_full, i_full], dim=2)
                layer.moe.w_gate_up.copy_(
                    torch.cat(
                        [wg[:, :, rank * i_l : (rank + 1) * i_l], wu[:, :, rank * i_l : (rank + 1) * i_l]],
                        dim=2,
                    )
                )
                layer.moe.w_down.copy_(state_dict_tp1[p + "moe.w_down"][:, rank * i_l : (rank + 1) * i_l, :])

        worker = EnterpriseReplicaWorker(
            model,
            cfg,
            replica_id=0,
            max_slots=3,
            max_graph_batch=2,
            max_seq_len=64,
            chunk_size=4,
            prefill_token_budget=10,
            buckets=[1, 2],
            use_aclgraph=False,
        )
        dist.barrier()

        if rank == 1:
            worker.run_tp_follower_loop(pipe_conn)
            return

        worker.tp_follower_pipes = [pipe_conn]
        for rid, p_ids, gen_len in test_cases:
            worker.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=gen_len))
        res = worker.run_until_complete()
        worker._broadcast_tp_cmd(("SHUTDOWN",))
        out_q.put({r.req_id: r.generated_ids for r in res})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_tp2_bf16_lockstep_parity() -> None:
    """Verify 2-process Gloo TP=2 BF16 lockstep replica matches TP=1 BF16 100% token-for-token!"""
    torch.manual_seed(5678)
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
        max_position_embeddings=64,
    )
    ctx1 = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)
    m1 = Qwen3MoEModel(cfg=cfg, ctx=ctx1, max_seq_len=64, dtype=torch.float32, attn_backend="sdpa", quant="bf16")
    with torch.no_grad():
        m1.embed_tokens.normal_(0, 0.05)
        m1.norm_weight.fill_(1.0)
        m1.lm_head_weight.normal_(0, 0.05)
        for layer in m1.layers:
            layer.input_layernorm_weight.fill_(1.0)
            layer.post_attention_layernorm_weight.fill_(1.0)
            layer.wqkv.normal_(0, 0.05)
            layer.wo.normal_(0, 0.05)
            layer.q_norm_weight.fill_(1.0)
            layer.k_norm_weight.fill_(1.0)
            layer.moe.gate_weight.normal_(0, 0.1)
            layer.moe.w_gate_up.normal_(0, 0.05)
            layer.moe.w_down.normal_(0, 0.05)

    test_cases = [
        (0, [10, 21, 32, 43, 54], 6),
        (1, [7, 18, 29, 40, 51, 62, 73, 84, 95, 106, 117], 4),
        (2, [3, 14, 25, 36, 47, 58, 69], 5),
        (3, [99, 88, 77, 66, 55, 44], 5),
    ]

    # Reference TP=1 BF16
    w1 = EnterpriseReplicaWorker(
        m1, cfg, max_slots=3, max_graph_batch=2, max_seq_len=64, chunk_size=4,
        prefill_token_budget=10, buckets=[1, 2], use_aclgraph=False,
    )
    for rid, p_ids, gen_len in test_cases:
        w1.add_request(EnterpriseRequest(req_id=rid, prompt_ids=p_ids, max_new_tokens=gen_len))
    ref_out = {r.req_id: r.generated_ids for r in w1.run_until_complete()}

    # Distributed 2-process Gloo TP=2 BF16
    sd = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    mp_ctx = mp.get_context("spawn")
    recv_conn, send_conn = mp_ctx.Pipe(duplex=False)
    out_q = mp_ctx.Queue()
    port = 29700 + (os.getpid() % 1000)

    p0 = mp_ctx.Process(target=_tp2_worker_entry, args=(0, port, sd, test_cases, send_conn, out_q))
    p1 = mp_ctx.Process(target=_tp2_worker_entry, args=(1, port, sd, test_cases, recv_conn, out_q))
    p0.start()
    p1.start()
    tp2_out = out_q.get(timeout=30.0)
    p0.join(timeout=15.0)
    p1.join(timeout=15.0)
    assert p0.exitcode == 0 and p1.exitcode == 0, f"TP=2 workers exited with {p0.exitcode}, {p1.exitcode}"

    for rid in ref_out:
        assert tp2_out[rid] == ref_out[rid], f"TP=2 mismatch on req {rid}: {tp2_out[rid]} vs {ref_out[rid]}"
    print("[PASS] test_tp2_bf16_lockstep_parity: 2-process Gloo TP=2 BF16 matched TP=1 100% token-for-token!")


def test_cann_prefill_fastpath_toggle() -> None:
    from enterprise_engine.worker import get_cann_prefill_fastpaths, set_cann_prefill_fastpaths

    prev = set_cann_prefill_fastpaths(moe_permute=True, gating_topk=True, pfa_sparse_mode2=True)
    cur = get_cann_prefill_fastpaths()
    assert cur == {"moe_permute": True, "gating_topk": True, "pfa_sparse_mode2": True}
    set_cann_prefill_fastpaths(moe_permute=False, gating_topk=False, pfa_sparse_mode2=False)
    assert get_cann_prefill_fastpaths() == {"moe_permute": False, "gating_topk": False, "pfa_sparse_mode2": False}
    set_cann_prefill_fastpaths(**prev)
    print("[PASS] test_cann_prefill_fastpath_toggle: Stage-5B CANN fastpath override & restore verified!")


def test_modelslim_w8a8_export_and_bit_exact_load() -> None:
    import json
    import tempfile
    from safetensors.torch import save_file
    from musmith_npu.weights import load_qwen3_moe_weights
    from scripts.export_modelslim_w8a8 import export_modelslim_w8a8

    torch.manual_seed(202612)
    cfg = Qwen3MoEConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=64,
    )

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "bf16_src"
        dst_hybrid = Path(td) / "w8a8_hybrid"
        dst_full = Path(td) / "w8a8_full"
        src.mkdir()

        # Build a realistic 2-shard BF16 HF checkpoint
        shard1, shard2 = {}, {}
        shard1["model.embed_tokens.weight"] = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16)
        shard1["model.norm.weight"] = torch.ones((cfg.hidden_size,), dtype=torch.bfloat16)
        shard2["lm_head.weight"] = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16)
        for li in range(cfg.num_hidden_layers):
            target = shard1 if li == 0 else shard2
            p = f"model.layers.{li}"
            target[f"{p}.input_layernorm.weight"] = torch.ones((cfg.hidden_size,), dtype=torch.bfloat16)
            target[f"{p}.post_attention_layernorm.weight"] = torch.ones((cfg.hidden_size,), dtype=torch.bfloat16)
            target[f"{p}.self_attn.q_proj.weight"] = torch.randn((cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size), dtype=torch.bfloat16)
            target[f"{p}.self_attn.k_proj.weight"] = torch.randn((cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), dtype=torch.bfloat16)
            target[f"{p}.self_attn.v_proj.weight"] = torch.randn((cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), dtype=torch.bfloat16)
            target[f"{p}.self_attn.o_proj.weight"] = torch.randn((cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim), dtype=torch.bfloat16)
            target[f"{p}.self_attn.q_norm.weight"] = torch.ones((cfg.head_dim,), dtype=torch.bfloat16)
            target[f"{p}.self_attn.k_norm.weight"] = torch.ones((cfg.head_dim,), dtype=torch.bfloat16)
            target[f"{p}.mlp.gate.weight"] = torch.randn((cfg.num_experts, cfg.hidden_size), dtype=torch.bfloat16)
            for ei in range(cfg.num_experts):
                ep = f"{p}.mlp.experts.{ei}"
                target[f"{ep}.gate_proj.weight"] = torch.randn((cfg.moe_intermediate_size, cfg.hidden_size), dtype=torch.bfloat16)
                target[f"{ep}.up_proj.weight"] = torch.randn((cfg.moe_intermediate_size, cfg.hidden_size), dtype=torch.bfloat16)
                target[f"{ep}.down_proj.weight"] = torch.randn((cfg.hidden_size, cfg.moe_intermediate_size), dtype=torch.bfloat16)

        save_file(shard1, str(src / "model-00001-of-00002.safetensors"))
        save_file(shard2, str(src / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
        (src / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8")

        # 1. Export HYBRID ModelSlim W8A8_DYNAMIC (exact parity with µSmith-Ascend!)
        export_modelslim_w8a8(src, dst_hybrid, scope="hybrid", verbose=False)
        qdesc_h = json.loads((dst_hybrid / "quant_model_description.json").read_text(encoding="utf-8"))
        assert qdesc_h["model_quant_type"] == "W8A8_DYNAMIC"
        assert qdesc_h["model.layers.0.mlp.experts.0.gate_proj.weight"] == "W8A8_DYNAMIC"
        assert qdesc_h["model.layers.0.mlp.experts.0.gate_proj.weight_scale"] == "W8A8_DYNAMIC"
        assert qdesc_h["model.layers.0.mlp.experts.0.gate_proj.weight_offset"] == "W8A8_DYNAMIC"
        assert qdesc_h["model.layers.0.self_attn.q_proj.weight"] == "FLOAT"
        assert qdesc_h["lm_head.weight"] == "FLOAT"
        assert (dst_hybrid / "config.json").is_symlink()

        # 2. Export FULL ModelSlim W8A8_DYNAMIC
        export_modelslim_w8a8(src, dst_full, scope="full", verbose=False)
        qdesc_f = json.loads((dst_full / "quant_model_description.json").read_text(encoding="utf-8"))
        assert qdesc_f["model.layers.0.self_attn.q_proj.weight"] == "W8A8_DYNAMIC"
        assert qdesc_f["model.layers.0.self_attn.q_proj.weight_scale"] == "W8A8_DYNAMIC"
        assert qdesc_f["lm_head.weight"] == "FLOAT"

        # 3. Verify BIT-FOR-BIT IDENTICAL loading between BF16 on-the-fly quant & ModelSlim hybrid checkpoint!
        ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)
        m_otf = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=64, dtype=torch.bfloat16, attn_backend="sdpa", quant="w8a8")
        m_ms = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=64, dtype=torch.bfloat16, attn_backend="sdpa", quant="w8a8")
        load_qwen3_moe_weights(m_otf, src, cfg, ctx, dtype=torch.bfloat16, quant="w8a8", verbose=False)
        load_qwen3_moe_weights(m_ms, dst_hybrid, cfg, ctx, dtype=torch.bfloat16, quant="w8a8", verbose=False)

        for li in range(cfg.num_hidden_layers):
            assert torch.equal(m_otf.layers[li].wqkv, m_ms.layers[li].wqkv)
            assert torch.equal(m_otf.layers[li].wo, m_ms.layers[li].wo)
            assert torch.equal(m_otf.layers[li].moe.w_gate_up_i8, m_ms.layers[li].moe.w_gate_up_i8)
            assert torch.equal(m_otf.layers[li].moe.w_gate_up_scale, m_ms.layers[li].moe.w_gate_up_scale)
            assert torch.equal(m_otf.layers[li].moe.w_down_i8, m_ms.layers[li].moe.w_down_i8)
            assert torch.equal(m_otf.layers[li].moe.w_down_scale, m_ms.layers[li].moe.w_down_scale)

        # Also verify full-scope checkpoint loads safely (dequantizes int8 attn cleanly)
        m_full = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=64, dtype=torch.bfloat16, attn_backend="sdpa", quant="w8a8")
        load_qwen3_moe_weights(m_full, dst_full, cfg, ctx, dtype=torch.bfloat16, quant="w8a8", verbose=False)
        assert (m_full.layers[0].wqkv.float() - m_otf.layers[0].wqkv.float()).abs().max().item() < 0.05

    print("[PASS] test_modelslim_w8a8_export_and_bit_exact_load: ModelSlim W8A8_DYNAMIC hybrid/full export & 0-bit-diff load verified!")


if __name__ == "__main__":
    test_bucket_planner()
    test_chunked_prefill_exact_parity()
    test_ragged_batched_chunked_prefill_parity()
    test_heterogeneous_continuous_batching_parity()
    test_tp2_bf16_lockstep_parity()
    test_cann_prefill_fastpath_toggle()
    test_modelslim_w8a8_export_and_bit_exact_load()
    print("\nALL ENTERPRISE ENGINE CPU TESTS PASSED!")
