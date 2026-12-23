#!/usr/bin/env python3
"""10-Second Single-Layer Prefill Breakdown Profiler (T = 2048, 4096, 8192) on Ascend 910B2C.

Measures exact per-component Prefill cost (in us/layer & 48-layer ms) comparing:
  - Old serial PFA (sparse_mode=0) vs New Batched PFA (sparse_mode=2)
  - Old PyTorch sort/index_select/index_add_ GMM vs New CANN fused npu_moe_token_permute/unpermute GMM
"""

from __future__ import annotations

import argparse
import math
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
    raise RuntimeError("profile_prefill_ttft.py must run on an Ascend NPU node") from exc


def bench(fn, warmup=5, iters=30) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tp", type=int, default=2, choices=[1, 2])
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8])
    args = p.parse_args()

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    H, E, K, D = 2048, 128, 8, 128
    Nq, Nkv, I = 32 // args.tp, 4 // args.tp, 768 // args.tp
    S = args.seq_len

    torch.manual_seed(0)
    wqkv = (torch.randn((Nq * D + 2 * Nkv * D, H), device=dev) * 0.02).to(dtype)
    wo = (torch.randn((H, Nq * D), device=dev) * 0.02).to(dtype)
    wgate = (torch.randn((E, H), device=dev) * 0.02).to(dtype)
    w13 = (torch.randn((E, H, 2 * I), device=dev) * 0.02).to(dtype)
    w2 = (torch.randn((E, I, H), device=dev) * 0.02).to(dtype)
    m2048 = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
    mS = m2048[:S, :S]
    scale = 1.0 / math.sqrt(D)

    has_perm = hasattr(torch_npu, "npu_moe_token_permute") and hasattr(torch_npu, "npu_moe_token_unpermute")
    has_gating = hasattr(torch_npu, "npu_moe_gating_top_k_softmax")
    print(f"[profile] TP={args.tp} BF16 (Nq={Nq}, Nkv={Nkv}, I={I}) | fused_permute={has_perm}, fused_gating={has_gating}")

    for b in args.batches:
        T = b * S
        x = (torch.randn((T, H), device=dev) * 0.5).to(dtype)
        q = (torch.randn((b, Nq, S, D), device=dev) * 0.5).to(dtype)
        k = (torch.randn((b, Nkv, S, D), device=dev) * 0.5).to(dtype)
        v = (torch.randn((b, Nkv, S, D), device=dev) * 0.5).to(dtype)
        o_in = (torch.randn((T, Nq * D), device=dev) * 0.5).to(dtype)

        t_qkv = bench(lambda: F.linear(x, wqkv))
        t_o = bench(lambda: F.linear(o_in, wo))

        def pfa_serial_m0():
            out = []
            for bi in range(b):
                out.append(
                    torch_npu.npu_prompt_flash_attention(
                        q[bi : bi + 1], k[bi : bi + 1], v[bi : bi + 1],
                        atten_mask=mS, num_heads=Nq, num_key_value_heads=Nkv,
                        input_layout="BNSD", scale_value=scale, sparse_mode=0,
                    )
                )
            return out

        def pfa_batched_m2():
            return torch_npu.npu_prompt_flash_attention(
                q, k, v, atten_mask=m2048, num_heads=Nq, num_key_value_heads=Nkv,
                input_layout="BNSD", scale_value=scale, sparse_mode=2,
            )

        t_pfa_old = bench(pfa_serial_m0)
        t_pfa_new = bench(pfa_batched_m2)

        logits = F.linear(x, wgate)
        probs = F.softmax(logits.float(), dim=-1)
        tw, ti = torch.topk(probs, K, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(dtype)

        def moe_old():
            flat = ti.reshape(-1)
            _, order = torch.sort(flat)
            tids = torch.div(order, K, rounding_mode="floor")
            xs = x.index_select(0, tids)
            gl = torch.zeros(E, dtype=torch.int64, device=dev)
            gl.scatter_add_(0, flat, torch.ones_like(flat))
            gu = torch_npu.npu_grouped_matmul([xs], [w13], bias=None, group_list=gl, split_item=2, group_type=0, group_list_type=1)[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = torch_npu.npu_grouped_matmul([act], [w2], bias=None, group_list=gl, split_item=2, group_type=0, group_list_type=1)[0]
            ws = tw.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tids, (dn * ws).to(dtype))
            return out

        t_moe_old = bench(moe_old)
        if has_perm:
            def moe_new():
                i32 = ti.to(torch.int32)
                xp, ridx = torch_npu.npu_moe_token_permute(x, i32)
                gl = torch.bincount(i32.reshape(-1), minlength=E).to(torch.int64)
                gu = torch_npu.npu_grouped_matmul([xp], [w13], bias=None, group_list=gl, split_item=2, group_type=0, group_list_type=1)[0]
                act = torch_npu.npu_swiglu(gu, dim=-1)
                dn = torch_npu.npu_grouped_matmul([act], [w2], bias=None, group_list=gl, split_item=2, group_type=0, group_list_type=1)[0]
                return torch_npu.npu_moe_token_unpermute(dn, ridx, probs=tw)
            t_moe_new = bench(moe_new)
        else:
            t_moe_new = t_moe_old

        old_48 = (t_qkv + t_pfa_old + t_o + t_moe_old) * 48 / 1000.0
        new_48 = (t_qkv + t_pfa_new + t_o + t_moe_new) * 48 / 1000.0
        print(
            f"\n[T={T} ({b}x{S})] QKV={t_qkv:.0f}us | O={t_o:.0f}us | "
            f"PFA: {t_pfa_old:.0f}->{t_pfa_new:.0f}us ({t_pfa_old/t_pfa_new:.2f}x) | "
            f"MoE: {t_moe_old:.0f}->{t_moe_new:.0f}us ({t_moe_old/t_moe_new:.2f}x) | "
            f"48L Total: {old_48:.1f}->{new_48:.1f}ms ({old_48/new_48:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
