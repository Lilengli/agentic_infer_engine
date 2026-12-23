#!/usr/bin/env python3
"""Empirical BF16 TP=2 MoE Crossover Sweep on 1x Ascend 910B2C (Qwen3-30B-A3B TP=2 slice: I=384).

Measures ACLGraph latency across local batch sizes B = 1, 2, 4, 8, 12, 16, 20, 24, 32, 36 comparing:
  1. Stage-2 Pure-AIC BF16 `IndexedCubeGemv` + `npu_swiglu` + `FusedMoeWeightedSum`
  2. CANN BF16 Token-Grouped `npu_grouped_matmul` (E=128)

Finds the exact BF16 TP=2 crossover `MOE_CROSSOVER_T` for DP=2 x TP=2 BF16 deployment!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

try:
    import torch_npu
except Exception as exc:
    raise RuntimeError("bench_crossover_bf16_tp2.py must run on an Ascend NPU node") from exc

from musmith_npu.kernels import get_kernel, load_custom_kernels


def time_aclgraph(fn, warmup: int = 5, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> int:
    parser = argparse.ArgumentParser(description="Find exact BF16 TP=2 MoE crossover T on Ascend 910B2C.")
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 20, 24, 32, 36])
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    loaded = load_custom_kernels(args.manifest)
    print(f"[crossover-bf16] Loaded custom ops: {sorted(loaded.keys())}", flush=True)

    gemv_bf16 = get_kernel("indexed_cube_gemv")
    wsum_bf16 = get_kernel("fused_moe_weighted_sum")
    assert gemv_bf16 is not None and wsum_bf16 is not None, "BF16 custom ops not loaded!"

    # Exact Qwen3-30B-A3B TP=2 BF16 MoE dimensions (I_local = 768 / 2 = 384 -> 4.72 MB/expert!)
    E, K, H, I = 128, 8, 2048, 384
    torch.manual_seed(42)
    w13 = (torch.randn((E, H, 2 * I), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()
    w2 = (torch.randn((E, I, H), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()

    print(
        f"\n=== BF16 TP=2 MoE Hardware Crossover Sweep (Qwen3-30B-A3B: E={E}, K={K}, H={H}, I_local={I}) ==="
    )
    print(
        f"{'B_local':>7} | {'UniqExp':>7} | {'AgentBF16(us)':>13} | {'CANN_GMM(us)':>12} | "
        f"{'Winner':>10} | {'Speedup':>8} | {'L2_Rel':>8}"
    )
    print("-" * 82)

    recommended = 0
    for b in args.batches:
        x = (torch.randn((b, H), dtype=dtype, device=dev) * 0.5).contiguous()
        logits = torch.randn((b, E), dtype=torch.float32, device=dev)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(dtype).contiguous()
        topk_idx = topk_idx.contiguous()
        flat_idx = topk_idx.reshape(-1)
        uniq_exp = int(torch.unique(flat_idx).numel())

        def run_agent():
            gu = gemv_bf16(x, w13, flat_idx)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = gemv_bf16(act, w2, flat_idx).view(b, K, H)
            return wsum_bf16(dn, topk_w)

        def run_gmm():
            _, order = torch.sort(flat_idx)
            tok_ids = torch.div(order, K, rounding_mode="floor")
            x_s = x.index_select(0, tok_ids)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            glist = torch.zeros(E, dtype=torch.int64, device=dev)
            glist.scatter_add_(0, flat_idx, ones)
            gu = torch_npu.npu_grouped_matmul(
                [x_s], [w13], bias=None, group_list=glist,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = torch_npu.npu_grouped_matmul(
                [act], [w2], bias=None, group_list=glist,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            w_s = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, (dn * w_s).to(dtype))
            return out

        y_ag = run_agent()
        y_gm = run_gmm()
        torch.npu.synchronize()
        l2_rel = ((y_ag.float() - y_gm.float()).norm() / (y_gm.float().norm() + 1e-8)).item()

        t_ag = time_aclgraph(run_agent, iters=args.iters)
        t_gm = time_aclgraph(run_gmm, iters=args.iters)
        if t_ag <= t_gm:
            winner, sp = "AgentBF16", t_gm / t_ag
            recommended = b
        else:
            winner, sp = "CANN_GMM", t_ag / t_gm

        print(
            f"{b:7d} | {uniq_exp:7d} | {t_ag:11.2f}us | {t_gm:10.2f}us | "
            f"{winner:>10} | {sp:7.2f}x | {l2_rel:8.2e}",
            flush=True,
        )

    print("-" * 82)
    print(f"[crossover-bf16] Recommended --moe-crossover-t {recommended} for TP=2 BF16!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
