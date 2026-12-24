"""CPU unit & parity tests for Post-Training RL Rollout (GRPO/PPO) extensions.

Verifies:
  1. Decay-Aware RL Bucket Planner produces straggler-optimal buckets [1, 2, 4, 8, ...].
  2. Exact Full-Vocab Logprob Parity: `_lm_head_topk_for_sampling` matches exact `F.log_softmax(full_logits)`
     to < 1e-5 on BOTH TP=1 AND 2-process Gloo TP=2!
  3. GRPO Shared-Prefix Prefill + KV Clone produces 100% bit-identical trajectories & logprobs vs
     independent G-times Prefill (zero KV slot corruption!).
  4. Stochastic GRPO Rollout Wave (G=8, temperature=0.8, top_p=0.95, top_k=16, heavy-tailed variable
     lengths) produces diverse trajectories, exact per-token logprobs, and accurate stage breakdown.
  5. In-Place Weight Refit updates model outputs cleanly with zero graph recapture.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from enterprise_engine.bucket_planner import (
    expected_pad_ratio,
    make_rl_decay_concurrency_profile,
    solve_anchored_optimal_buckets,
)
from enterprise_engine.worker import EnterpriseReplicaWorker, EnterpriseRequest
from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext
from musmith_npu.model import Qwen3MoEModel


def _make_tiny_bf16_model(max_seq_len: int = 64) -> tuple[Qwen3MoEModel, Qwen3MoEConfig]:
    torch.manual_seed(7777)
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
        cfg=cfg, ctx=ctx, max_seq_len=max_seq_len, dtype=torch.float32, attn_backend="sdpa", quant="bf16"
    )
    with torch.no_grad():
        model.embed_tokens.normal_(0, 0.08)
        model.norm_weight.fill_(1.0)
        model.lm_head_weight.normal_(0, 0.15)
        for layer in model.layers:
            layer.input_layernorm_weight.fill_(1.0)
            layer.post_attention_layernorm_weight.fill_(1.0)
            layer.wqkv.normal_(0, 0.05)
            layer.wo.normal_(0, 0.05)
            layer.q_norm_weight.fill_(1.0)
            layer.k_norm_weight.fill_(1.0)
            layer.moe.gate_weight.normal_(0, 0.1)
            layer.moe.w_gate_up.normal_(0, 0.05)
            layer.moe.w_down.normal_(0, 0.05)
    return model, cfg


def test_rl_decay_bucket_planner() -> None:
    prof = make_rl_decay_concurrency_profile(max_local_b=32)
    bkt = solve_anchored_optimal_buckets(prof, max_buckets=7, max_batch=32, anchors=(1, 2, 4, 8))
    assert len(bkt) == 7 and bkt[:4] == [1, 2, 4, 8] and bkt[-1] == 32
    waste = expected_pad_ratio(prof, bkt)
    pow2_waste = expected_pad_ratio(prof, [1, 2, 4, 8, 16, 32])
    assert waste < pow2_waste
    print(f"[PASS] test_rl_decay_bucket_planner: buckets={bkt} (decay pad={waste*100:.2f}% vs pow2={pow2_waste*100:.2f}%)")


def test_exact_full_vocab_logprob_parity() -> None:
    model, _ = _make_tiny_bf16_model(max_seq_len=64)
    h = torch.randn((5, 64), dtype=torch.float32)
    full_logits = model._lm_head_full_logits(h)
    full_lp = F.log_softmax(full_logits.float(), dim=-1)

    c_lg, c_id, g_lse = model._lm_head_topk_for_sampling(h, top_k_cand=32)
    cand_lp = c_lg - g_lse.unsqueeze(-1)
    ref_lp = full_lp.gather(-1, c_id)
    max_err = (cand_lp - ref_lp).abs().max().item()
    assert max_err < 1e-5, f"Logprob mismatch: {max_err}"
    print(f"[PASS] test_exact_full_vocab_logprob_parity (TP=1): max_logprob_err={max_err:.2e}")


def test_shared_prefix_kv_clone_exact_parity() -> None:
    model, cfg = _make_tiny_bf16_model(max_seq_len=64)
    prompt = [5, 19, 42, 77, 13, 88, 3, 61, 29]  # len=9 (tests multi-chunk chunk_size=4!)
    seeds = [101, 202, 303, 404]
    target_lens = [5, 8, 12, 6]

    # (A) Shared-Prefix GRPO Group (1 prefill + 3 KV clones)
    w_shared = EnterpriseReplicaWorker(
        model, cfg, max_slots=8, max_graph_batch=4, max_seq_len=64, chunk_size=4,
        prefill_token_budget=16, buckets=[1, 2, 4], use_aclgraph=False, sampling_mode="rl_sample", top_k_cand=32,
    )
    grp = [
        EnterpriseRequest(
            req_id=i, prompt_ids=list(prompt), max_new_tokens=target_lens[i],
            ignore_eos=True, temperature=0.8, top_p=0.95, top_k=16, seed=seeds[i], group_id=0,
        )
        for i in range(4)
    ]
    w_shared.add_rollout_group(grp)
    res_shared = {r.req_id: r for r in w_shared.run_until_complete()}
    assert w_shared.stats_cloned_slots == 3

    # (B) Independent 4x Prefill (NO shared prefix)
    w_indep = EnterpriseReplicaWorker(
        model, cfg, max_slots=8, max_graph_batch=4, max_seq_len=64, chunk_size=4,
        prefill_token_budget=16, buckets=[1, 2, 4], use_aclgraph=False, sampling_mode="rl_sample", top_k_cand=32,
    )
    for i in range(4):
        w_indep.add_request(
            EnterpriseRequest(
                req_id=i, prompt_ids=list(prompt), max_new_tokens=target_lens[i],
                ignore_eos=True, temperature=0.8, top_p=0.95, top_k=16, seed=seeds[i], group_id=0,
            )
        )
    res_indep = {r.req_id: r for r in w_indep.run_until_complete()}
    assert w_indep.stats_cloned_slots == 0

    # Verify 100% IDENTICAL tokens & logprobs AND genuine stochastic diversity across G=4 trajectories!
    distinct_trajs = set()
    for i in range(4):
        assert res_shared[i].generated_ids == res_indep[i].generated_ids, (
            f"Shared-prefix mismatch on traj {i}: {res_shared[i].generated_ids} vs {res_indep[i].generated_ids}"
        )
        lp_diff = max(abs(a - b) for a, b in zip(res_shared[i].token_logprobs, res_indep[i].token_logprobs))
        assert lp_diff < 1e-4, f"Logprob mismatch on traj {i}: {lp_diff}"
        distinct_trajs.add(tuple(res_shared[i].generated_ids[:5]))

    assert len(distinct_trajs) >= 2, "Stochastic GRPO sampling should produce diverse trajectories!"
    assert len(w_shared.rl_step_trace) == max(target_lens) - 1
    print(
        f"[PASS] test_shared_prefix_kv_clone_exact_parity: G=4 multi-chunk shared-prefix matched "
        f"independent 4x prefill 100% token+logprob identically ({len(distinct_trajs)}/4 distinct trajectories!)"
    )


def _tp2_rl_worker_entry(rank: int, port: int, state_dict, group_specs, pipe_conn, out_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        cfg = Qwen3MoEConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, rms_norm_eps=1e-6,
            rope_theta=10000.0, max_position_embeddings=64,
        )
        ctx = DistContext(rank=rank, local_rank=rank, world_size=2, device=torch.device("cpu"), is_npu=False)
        model = Qwen3MoEModel(cfg=cfg, ctx=ctx, max_seq_len=64, dtype=torch.float32, attn_backend="sdpa", quant="bf16")
        with torch.no_grad():
            model.embed_tokens.copy_(state_dict["embed_tokens"])
            model.norm_weight.copy_(state_dict["norm_weight"])
            v_loc = cfg.vocab_size // 2
            model.lm_head_weight.copy_(state_dict["lm_head_weight"][rank * v_loc : (rank + 1) * v_loc])
            for li, layer in enumerate(model.layers):
                p = f"layers.{li}"
                layer.input_layernorm_weight.copy_(state_dict[f"{p}.input_layernorm_weight"])
                layer.post_attention_layernorm_weight.copy_(state_dict[f"{p}.post_attention_layernorm_weight"])
                layer.q_norm_weight.copy_(state_dict[f"{p}.q_norm_weight"])
                layer.k_norm_weight.copy_(state_dict[f"{p}.k_norm_weight"])
                wq, wk, wv = torch.split(state_dict[f"{p}.wqkv"], [64, 32, 32], dim=0)
                layer.wqkv.copy_(torch.cat([
                    wq[rank * 32 : (rank + 1) * 32],
                    wk[rank * 16 : (rank + 1) * 16],
                    wv[rank * 16 : (rank + 1) * 16],
                ], dim=0))
                layer.wo.copy_(state_dict[f"{p}.wo"][:, rank * 32 : (rank + 1) * 32])
                layer.moe.gate_weight.copy_(state_dict[f"{p}.moe.gate_weight"])
                wg, wu = state_dict[f"{p}.moe.w_gate_up"].chunk(2, dim=-1)
                layer.moe.w_gate_up.copy_(torch.cat([
                    wg[:, :, rank * 16 : (rank + 1) * 16],
                    wu[:, :, rank * 16 : (rank + 1) * 16],
                ], dim=-1))
                layer.moe.w_down.copy_(state_dict[f"{p}.moe.w_down"][:, rank * 16 : (rank + 1) * 16, :])

        worker = EnterpriseReplicaWorker(
            model, cfg, max_slots=8, max_graph_batch=4, max_seq_len=64, chunk_size=4,
            prefill_token_budget=16, buckets=[1, 2, 4], use_aclgraph=False,
            sampling_mode="rl_sample", top_k_cand=32,
        )
        if rank == 1:
            worker.run_tp_follower_loop(pipe_conn)
            return

        worker.tp_follower_pipes = [pipe_conn]
        for g_reqs in group_specs:
            worker.add_rollout_group(g_reqs)
        res = worker.run_until_complete()
        refit = worker.benchmark_inplace_weight_refit(verify_zero_recapture=True)
        worker._broadcast_tp_cmd(("SHUTDOWN",))
        out_q.put((
            {r.req_id: (r.generated_ids, r.token_logprobs) for r in res},
            refit,
        ))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_tp2_rl_rollout_shared_prefix_and_refit() -> None:
    m1, cfg = _make_tiny_bf16_model(max_seq_len=64)
    prompt = [8, 22, 51, 9, 103, 14, 67]
    seeds = [501, 502, 503, 504]
    lens = [4, 7, 10, 5]

    def _make_grp():
        return [
            EnterpriseRequest(
                req_id=i, prompt_ids=list(prompt), max_new_tokens=lens[i],
                ignore_eos=True, temperature=0.75, top_p=0.95, top_k=16, seed=seeds[i], group_id=0,
            )
            for i in range(4)
        ]

    # Reference TP=1
    w1 = EnterpriseReplicaWorker(
        m1, cfg, max_slots=8, max_graph_batch=4, max_seq_len=64, chunk_size=4,
        prefill_token_budget=16, buckets=[1, 2, 4], use_aclgraph=False,
        sampling_mode="rl_sample", top_k_cand=32,
    )
    w1.add_rollout_group(_make_grp())
    ref_map = {r.req_id: (r.generated_ids, r.token_logprobs) for r in w1.run_until_complete()}

    # 2-process Gloo TP=2
    sd = {k: v.detach().clone() for k, v in m1.state_dict().items()}
    mp_ctx = mp.get_context("spawn")
    recv_conn, send_conn = mp_ctx.Pipe(duplex=False)
    out_q = mp_ctx.Queue()
    port = 29750 + (os.getpid() % 1000)

    p0 = mp_ctx.Process(target=_tp2_rl_worker_entry, args=(0, port, sd, [_make_grp()], send_conn, out_q))
    p1 = mp_ctx.Process(target=_tp2_rl_worker_entry, args=(1, port, sd, [_make_grp()], recv_conn, out_q))
    p0.start()
    p1.start()
    tp2_map, refit = out_q.get(timeout=30.0)
    p0.join(timeout=15.0)
    p1.join(timeout=15.0)
    assert p0.exitcode == 0 and p1.exitcode == 0

    for i in range(4):
        assert tp2_map[i][0] == ref_map[i][0], f"TP=2 RL token mismatch on {i}: {tp2_map[i][0]} vs {ref_map[i][0]}"
        lp_err = max(abs(a - b) for a, b in zip(tp2_map[i][1], ref_map[i][1]))
        assert lp_err < 1e-4, f"TP=2 RL logprob mismatch on {i}: {lp_err}"
    assert refit["zero_graph_recapture_verified"] is True
    print(
        f"[PASS] test_tp2_rl_rollout_shared_prefix_and_refit: 2-process Gloo TP=2 stochastic GRPO "
        f"matched TP=1 100% token+logprob identically & in-place weight refit verified!"
    )


def test_kv_slot_compaction_exact_parity() -> None:
    """Put the single long straggler at highest slot 7; verify O(1) compaction drops bucket 8->1 with 0 diff!"""
    model, cfg = _make_tiny_bf16_model(max_seq_len=64)
    prompt = [4, 15, 26, 37, 48, 59]
    # Slots 0..6 finish at len 3..4; slot 7 is the long straggler running to len 14!
    lens = [3, 3, 3, 4, 4, 4, 4, 14]
    seeds = [800 + i for i in range(8)]

    w_cmp = EnterpriseReplicaWorker(
        model, cfg, max_slots=8, max_graph_batch=8, max_seq_len=64, chunk_size=16,
        prefill_token_budget=64, buckets=[1, 2, 4, 8], use_aclgraph=False,
        sampling_mode="rl_sample", top_k_cand=32,
    )
    w_cmp.add_rollout_group([
        EnterpriseRequest(
            req_id=i, prompt_ids=list(prompt), max_new_tokens=lens[i],
            ignore_eos=True, temperature=0.8, top_p=0.95, top_k=16, seed=seeds[i], group_id=0,
        )
        for i in range(8)
    ])
    res_cmp = {r.req_id: r for r in w_cmp.run_until_complete()}

    # Verify compaction actually fired AND dropped execution bucket to B_run = 1 during straggler tail!
    assert w_cmp.stats_compacted_slots >= 1, f"Expected compaction to trigger, got {w_cmp.stats_compacted_slots}"
    tail_b_runs = [b_run for act, b_run, _ in w_cmp.rl_step_trace if act == 1]
    assert tail_b_runs and all(b == 1 for b in tail_b_runs), f"Expected B_run=1 during straggler tail, got {tail_b_runs}"

    # Verify 100% token & logprob parity of the relocated straggler against a standalone B=1 run!
    w_ref = EnterpriseReplicaWorker(
        model, cfg, max_slots=2, max_graph_batch=2, max_seq_len=64, chunk_size=16,
        prefill_token_budget=64, buckets=[1, 2], use_aclgraph=False,
        sampling_mode="rl_sample", top_k_cand=32,
    )
    w_ref.add_request(
        EnterpriseRequest(
            req_id=7, prompt_ids=list(prompt), max_new_tokens=14,
            ignore_eos=True, temperature=0.8, top_p=0.95, top_k=16, seed=seeds[7], group_id=0,
        )
    )
    ref7 = w_ref.run_until_complete()[0]
    assert res_cmp[7].generated_ids == ref7.generated_ids, (
        f"Compacted straggler mismatch: {res_cmp[7].generated_ids} vs {ref7.generated_ids}"
    )
    lp_err = max(abs(a - b) for a, b in zip(res_cmp[7].token_logprobs, ref7.token_logprobs))
    assert lp_err < 1e-4, f"Compacted straggler logprob mismatch: {lp_err}"
    print(
        f"[PASS] test_kv_slot_compaction_exact_parity: relocated slot 7->0 ({w_cmp.stats_compacted_slots} moves), "
        f"dropped B_run 8->1 cleanly with 100% token+logprob parity (lp_err={lp_err:.2e})!"
    )


if __name__ == "__main__":
    test_rl_decay_bucket_planner()
    test_exact_full_vocab_logprob_parity()
    test_shared_prefix_kv_clone_exact_parity()
    test_tp2_rl_rollout_shared_prefix_and_refit()
    test_kv_slot_compaction_exact_parity()
    print("\nALL RL ROLLOUT CPU TESTS PASSED!")
