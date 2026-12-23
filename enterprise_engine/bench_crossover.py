#!/usr/bin/env python3
"""Empirical Roofline Crossover Microbenchmark on 1x Ascend 910B2C (TP=1 Qwen3-30B-A3B W8A8 MoE).

Measures ACLGraph latency across local batch sizes B = 1, 2, 4, 8, 12, 16, 20, 24, 32 comparing:
  1. Custom Pure-AIC Zero-Copy W8A8 (`IndexedCubeGemvInt8` + `FusedDequantSwigluDynQuant` + `FusedDequantWeightedSum`)
  2. CANN Token-Grouped W8A8 (`npu_grouped_matmul` over E=128 experts + `npu_swiglu` + `npu_dynamic_quant`)

Automatically discovers the exact hardware crossover point `MOE_CROSSOVER_T` where CANN grouped
GEMM overtakes per-token indexed GEMV due to expert weight reuse (Regime I -> Regime II boundary)!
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
    raise RuntimeError("bench_crossover.py must run on an Ascend NPU node with torch_npu") from exc

from musmith_npu.kernels import get_kernel, load_custom_kernels
from musmith_npu.moe import dynamic_quant_per_token


def time_aclgraph(fn, warmup: int = 5, iters: int = 100) -> float:
    for _ in range(warmup):
        out = fn()
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = fn()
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
    parser = argparse.ArgumentParser(description="Find exact W8A8 MoE crossover T on Ascend 910B2C (TP=1).")
    parser.add_argument("--manifest", type=str, default="/tmp/musmith_ops_build/manifest.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 20, 24, 32])
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")

    loaded = load_custom_kernels(args.manifest)
    print(f"[crossover] Loaded custom ops: {loaded}", flush=True)

    gemv_i8 = get_kernel("indexed_cube_gemv_int8")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    deq_wsum = get_kernel("fused_dequant_weighted_sum")
    assert gemv_i8 is not None and deq_swi_q is not None and deq_wsum is not None, (
        "All 3 W8A8 custom kernels must be compiled in manifest!"
    )

    # Exact Qwen3-30B-A3B TP=1 MoE dimensions!
    E, K, H, I = 128, 8, 2048, 768
    torch.manual_seed(42)
    w13_i8 = torch.randint(-64, 64, (E, H, 2 * I), dtype=torch.int8, device=dev)
    w13_sc = (torch.rand((E, 2 * I), dtype=torch.float32, device=dev) * 0.01 + 0.002).contiguous()
    w13_sc_bf16 = w13_sc.to(torch.bfloat16).contiguous()
    w2_i8 = torch.randint(-64, 64, (E, I, H), dtype=torch.int8, device=dev)
    w2_sc = (torch.rand((E, H), dtype=torch.float32, device=dev) * 0.01 + 0.002).contiguous()
    w2_sc_bf16 = w2_sc.to(torch.bfloat16).contiguous()

    print(
        f"\n=== Regime I -> II Hardware Crossover Sweep (TP=1 Qwen3-30B-A3B W8A8 MoE: "
        f"E={E}, K={K}, H={H}, I={I}) ==="
    )
    print(
        f"{'B_local':>7} | {'UniqExp':>7} | {'AgentCube(us)':>13} | {'CANN_GMM(us)':>12} | "
        f"{'Winner':>10} | {'Speedup':>8} | {'L2_Rel':>8}"
    )
    print("-" * 82)

    recommended_crossover = 0

    for b in args.batches:
        x = (torch.randn((b, H), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        # Realistic uniform-ish routing across 128 experts (top-8 distinct per token)
        logits = torch.randn((b, E), dtype=torch.float32, device=dev)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16).contiguous()
        topk_idx = topk_idx.contiguous()
        flat_idx = topk_idx.reshape(-1)
        uniq_exp = int(torch.unique(flat_idx).numel())

        def run_agent_cube():
            xq, xsc = dynamic_quant_per_token(x)
            gu_i32 = gemv_i8(xq, w13_i8, flat_idx)
            act_i8, act_sc = deq_swi_q(gu_i32, xsc, w13_sc, flat_idx)
            dn_i32 = gemv_i8(act_i8, w2_i8, flat_idx).view(b, K, H)
            return deq_wsum(dn_i32, act_sc.view(b, K), w2_sc, topk_idx, topk_w)

        def run_cann_gmm():
            xq, xsc = dynamic_quant_per_token(x)
            _, order = torch.sort(flat_idx)
            tok_ids = torch.div(order, K, rounding_mode="floor")
            xq_s = xq.index_select(0, tok_ids)
            xsc_s = xsc.index_select(0, tok_ids)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            group_list = torch.zeros(E, dtype=torch.int64, device=dev)
            group_list.scatter_add_(0, flat_idx, ones)

            gu = torch_npu.npu_grouped_matmul(
                [xq_s], [w13_i8], bias=None,
                scale=[w13_sc_bf16], per_token_scale=[xsc_s],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=torch.bfloat16,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            aq, asc = dynamic_quant_per_token(act)
            dn = torch_npu.npu_grouped_matmul(
                [aq], [w2_i8], bias=None,
                scale=[w2_sc_bf16], per_token_scale=[asc],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=torch.bfloat16,
            )[0]
            w_s = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, (dn * w_s).to(torch.bfloat16))
            return out

        y_ag = run_agent_cube()
        y_gmm = run_cann_gmm()
        torch.npu.synchronize()
        l2_rel = (
            (y_ag.float() - y_gmm.float()).norm() / (y_gmm.float().norm() + 1e-8)
        ).item()

        t_ag = time_aclgraph(run_agent_cube, iters=args.iters)
        t_gmm = time_aclgraph(run_cann_gmm, iters=args.iters)

        if t_ag <= t_gmm:
            winner = "AgentCube"
            sp = t_gmm / t_ag
            recommended_crossover = b
        else:
            winner = "CANN_GMM"
            sp = t_ag / t_gmm

        print(
            f"{b:7d} | {uniq_exp:7d} | {t_ag:11.2f}us | {t_gmm:10.2f}us | "
            f"{winner:>10} | {sp:7.2f}x | {l2_rel:8.2e}",
            flush=True,
        )

    print("-" * 82)
    print(
        f"[crossover] Recommended --moe-crossover-t {recommended_crossover} "
        f"(use AgentCube for B_local <= {recommended_crossover}, CANN_GMM above!)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
