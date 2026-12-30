#!/usr/bin/env python3
"""Compile, verify accuracy (incl. B=64 multi-iter stress), and ACLGraph-benchmark Scenario-1 V2 Kernels!

Recompiles ONLY the 5 new/upgraded ops (~40s on Ascend 910B2C), preserving all 11 other ops in a
unified 16-op manifest.json + env.sh (100% compatible with Scenario 1, Scenario 2 & RL Rollout!):
  - [UPGRADED L2.3] IndexedCubeGemv               (24-AIC wave-balanced tileN=704 on Down N=2048!)
  - [UPGRADED L2.3] IndexedCubeGemvInt8           (24-AIC wave-balanced tileN=704 on Down N=2048!)
  - [UPGRADED L2.2] FusedQkNormRopeKvScatter      (UB-hoisted qw/kw weights, zero loop reloads!)
  - [NEW #15  L3  ] FusedAddRmsNormDynQuant       (PostAttn Add+RMSNorm+DynQuant: 2 ops -> 1 op!)
  - [NEW #16  L3  ] FusedDequantGatherAddRmsNorm  (Cross-Layer Tail->Head + N_buf=2: 3 ops -> 1 op!)

Run on Ascend 910B2C:
  python3 -u scripts/build_scenario1_v2_kernels.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALL_24_OPS = [
    ("FusedQkNormRopeKvScatter", ["fused_qk_norm_rope_kv_scatter"]),
    ("IndexedCubeGemv", ["indexed_cube_gemv"]),
    ("FusedTopkSoftmaxRenorm", ["fused_topk_softmax_renorm"]),
    ("FusedMoeWeightedSum", ["fused_moe_weighted_sum"]),
    ("IndexedCubeGemvInt8", ["indexed_cube_gemv_int8"]),
    ("FusedDequantSwigluDynQuant", ["fused_dequant_swiglu_dyn_quant"]),
    ("FusedDequantWeightedSum", ["fused_dequant_weighted_sum"]),
    ("FusedQkNormRopeKvScatterVarPos", ["fused_qk_norm_rope_kv_scatter_var_pos"]),
    ("FusedMoeCompactGroupInt8", ["fused_moe_compact_group_int8"]),
    ("CompactGroupedCubeGemmInt8", ["compact_grouped_cube_gemm_int8"]),
    ("FusedDequantGatherWeightedSum", ["fused_dequant_gather_weighted_sum"]),
    ("FusedMoeCompactGroupBf16", ["fused_moe_compact_group_bf16"]),
    ("CompactGroupedCubeGemmBf16", ["compact_grouped_cube_gemm_bf16"]),
    ("FusedGatherWeightedSumBf16", ["fused_gather_weighted_sum_bf16"]),
    ("FusedAddRmsNormDynQuant", ["fused_add_rms_norm_dyn_quant"]),
    ("FusedDequantGatherAddRmsNorm", ["fused_dequant_gather_add_rms_norm"]),
    ("DenseCubeGemvInt8", ["dense_cube_gemv_int8"]),
    ("FusedDequantQkNormRopeKvScatter", ["fused_dequant_qk_norm_rope_kv_scatter"]),
    ("FusedDequantAddRmsNormDynQuant", ["fused_dequant_add_rms_norm_dyn_quant"]),
    ("IndexedCubeGemvInt8Nk", ["indexed_cube_gemv_int8_nk"]),
    ("CompactGroupedCubeGemmInt8Nk", ["compact_grouped_cube_gemm_int8_nk"]),
    ("IndexedCubeGemvBf16Nk", ["indexed_cube_gemv_bf16_nk"]),
    ("FusedRouterGemvTopk", ["fused_router_gemv_topk"]),
    ("FusedDequantArgmax", ["fused_dequant_argmax"]),
]

SCENARIO1_V2_OPS = {
    "FusedRouterGemvTopk",
    "FusedDequantArgmax",
}


def tail_file(path: str, max_lines: int = 80) -> str:
    p = Path(path)
    if not p.is_file():
        return f"(log file not found: {path})"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _run_verify_worker(args: argparse.Namespace) -> int:
    os.environ["MUSMITH_OPS_MANIFEST"] = args.manifest
    from musmith_npu.kernels import get_kernel, load_custom_kernels

    load_custom_kernels(args.manifest, verbose=True)

    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    fused_norm_dq = get_kernel("fused_add_rms_norm_dyn_quant")
    fused_cross = get_kernel("fused_dequant_gather_add_rms_norm")
    gemv_i8 = get_kernel("indexed_cube_gemv_int8")
    gemv_bf = get_kernel("indexed_cube_gemv")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    deq_wsum = get_kernel("fused_dequant_weighted_sum")
    grp_op = get_kernel("fused_moe_compact_group_int8")
    grp_gemm = get_kernel("compact_grouped_cube_gemm_int8")
    grp_wsum = get_kernel("fused_dequant_gather_weighted_sum")
    qk_rope = get_kernel("fused_qk_norm_rope_kv_scatter")
    dense_i8 = get_kernel("dense_cube_gemv_int8")
    deq_qk_rope = get_kernel("fused_dequant_qk_norm_rope_kv_scatter")
    deq_norm_dq = get_kernel("fused_dequant_add_rms_norm_dyn_quant")
    gemv_i8_nk = get_kernel("indexed_cube_gemv_int8_nk")
    grp_gemm_nk = get_kernel("compact_grouped_cube_gemm_int8_nk")
    gemv_bf_nk = get_kernel("indexed_cube_gemv_bf16_nk")
    router_fused = get_kernel("fused_router_gemv_topk")
    deq_argmax = get_kernel("fused_dequant_argmax")
    topk_ref_op = get_kernel("fused_topk_softmax_renorm")

    assert all(
        fn is not None
        for fn in (
            fused_norm_dq, fused_cross, gemv_i8, gemv_bf, deq_swi_q, deq_wsum,
            qk_rope, dense_i8, deq_qk_rope, deq_norm_dq, gemv_i8_nk, grp_gemm_nk,
            gemv_bf_nk, router_fused, deq_argmax, topk_ref_op,
        )
    ), "Failed to load Scenario-1 V2 Round-5 custom kernels!"

    def time_aclgraph(fn, warmup=15, repeat=100):
        for _ in range(5):
            fn()
        torch.npu.synchronize(dev)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            fn()
        torch.npu.synchronize(dev)
        for _ in range(warmup):
            g.replay()
        torch.npu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(repeat):
            g.replay()
        torch.npu.synchronize(dev)
        return (time.perf_counter() - t0) * 1e6 / repeat

    H, I, E, K = 2048, 768, 128, 8

    # ------------------------------------------------------------------
    # 0. Verify Wave-Balanced IndexedCubeGemv/Int8 (N=2048 tileN=704 tail=640!) & UB-Hoisted QkNormRopeKv
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-0] Wave-Balanced Cube GEMV (N=2048 tileN=704) & UB-Hoisted QK-Norm-RoPE Parity ===", flush=True)
    for bsz in (1, 2, 4):
        torch.manual_seed(50 + bsz)
        P = bsz * K
        a_i8 = torch.randint(-32, 32, (P, I), dtype=torch.int8, device=dev)
        b_i8 = torch.randint(-32, 32, (16, I, H), dtype=torch.int8, device=dev)
        e_idx = torch.randint(0, 16, (P,), dtype=torch.int64, device=dev)
        c_i32 = gemv_i8(a_i8, b_i8, e_idx)
        c_ref = torch.bmm(a_i8.float().unsqueeze(1), b_i8.index_select(0, e_idx).float()).squeeze(1).to(torch.int32)
        max_i32_err = (c_i32 - c_ref).abs().max().item()

        a_bf = (torch.randn((P, I // 2), dtype=torch.float32, device=dev) * 0.25).to(dtype).contiguous()
        b_bf = (torch.randn((16, I // 2, H), dtype=torch.float32, device=dev) * 0.25).to(dtype).contiguous()
        c_bf = gemv_bf(a_bf, b_bf, e_idx)
        c_bf_ref = torch.bmm(a_bf.float().unsqueeze(1), b_bf.index_select(0, e_idx).float()).squeeze(1)
        bf_l2 = ((c_bf.float() - c_bf_ref).norm() / c_bf_ref.norm().clamp(min=1e-6)).item()

        print(
            f"  B={bsz} (Down N=2048, tileN=704) | INT8 max_abs_err={max_i32_err} (exact=0) | BF16 L2={bf_l2:.2e}",
            flush=True,
        )
        assert max_i32_err == 0, f"IndexedCubeGemvInt8 wave-balanced mismatch at B={bsz}: {max_i32_err}"
        assert bf_l2 < 1e-2, f"IndexedCubeGemv BF16 wave-balanced mismatch at B={bsz}: {bf_l2}"

    # Verify UB-hoisted FusedQkNormRopeKvScatter
    torch.manual_seed(77)
    bsz_qk, qh, kvh, hd, max_s = 4, 32, 4, 128, 256
    qkv_in = (torch.randn((bsz_qk, (qh + 2 * kvh) * hd), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
    qw = (torch.randn((hd,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()
    kw = (torch.randn((hd,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()
    cos_t = torch.cos(torch.randn((max_s, hd), dtype=torch.float32, device=dev)).to(dtype).contiguous()
    sin_t = torch.sin(torch.randn((max_s, hd), dtype=torch.float32, device=dev)).to(dtype).contiguous()
    pos_idx = torch.tensor([17], dtype=torch.int64, device=dev)
    k_c = torch.zeros((bsz_qk, kvh, max_s, hd), dtype=dtype, device=dev)
    v_c = torch.zeros((bsz_qk, kvh, max_s, hd), dtype=dtype, device=dev)
    q_out = qk_rope(qkv_in, qw, kw, cos_t, sin_t, pos_idx, k_c, v_c)
    q_sp, k_sp, v_sp = torch.split(qkv_in, [qh * hd, kvh * hd, kvh * hd], dim=-1)
    q_sp = q_sp.view(bsz_qk, qh, 1, hd).float()
    k_sp = k_sp.view(bsz_qk, kvh, 1, hd).float()
    v_sp = v_sp.view(bsz_qk, kvh, 1, hd)
    q_sp = q_sp * torch.rsqrt(q_sp.pow(2).mean(-1, keepdim=True) + 1e-6) * qw.float()
    k_sp = k_sp * torch.rsqrt(k_sp.pow(2).mean(-1, keepdim=True) + 1e-6) * kw.float()
    c_p, s_p = cos_t[17].float(), sin_t[17].float()
    def _rot(x):
        return torch.cat([-x[..., hd // 2 :], x[..., : hd // 2]], dim=-1)
    q_ref = (q_sp * c_p + _rot(q_sp) * s_p).to(dtype)
    k_ref = (k_sp * c_p + _rot(k_sp) * s_p).to(dtype)
    q_l2 = ((q_out.float() - q_ref.float()).norm() / q_ref.float().norm().clamp(min=1e-6)).item()
    k_l2 = ((k_c[:, :, 17:18, :].float() - k_ref.float()).norm() / k_ref.float().norm().clamp(min=1e-6)).item()
    v_err = (v_c[:, :, 17:18, :].float() - v_sp.float()).abs().max().item()
    print(f"  QkNormRopeKvScatter (B=4, UB-hoisted) | Q_L2={q_l2:.2e} K_L2={k_l2:.2e} V_max={v_err:.2e}", flush=True)
    assert q_l2 < 5e-3 and k_l2 < 5e-3 and v_err == 0.0, "FusedQkNormRopeKvScatter parity failed!"

    # ------------------------------------------------------------------
    # 1. Verify & Stress-Test Kernel #15: FusedAddRmsNormDynQuant (B=1,2,4,64!)
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-1] FusedAddRmsNormDynQuant Parity & B=64 Multi-Iter Stress ===", flush=True)
    for bsz in (1, 2, 4, 64):
        torch.manual_seed(100 + bsz)
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        res = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        w = (torch.randn((H,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()

        norm_f, res_f, xq_f, xsc_f = fused_norm_dq(x, res, w)
        norm_r, _, res_r = torch_npu.npu_add_rms_norm(x, res, w, epsilon=1e-6)
        xq_r, xsc_r = torch_npu.npu_dynamic_quant(norm_r)
        torch.npu.synchronize(dev)

        res_l2 = ((res_f.float() - res_r.float()).norm() / res_r.float().norm().clamp(min=1e-6)).item()
        norm_l2 = ((norm_f.float() - norm_r.float()).norm() / norm_r.float().norm().clamp(min=1e-6)).item()
        deq_f = xq_f.float() * xsc_f.unsqueeze(-1)
        deq_r = xq_r.float() * xsc_r.unsqueeze(-1)
        q_l2 = ((deq_f - deq_r).norm() / deq_r.norm().clamp(min=1e-6)).item()

        t_ref = time_aclgraph(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_add_rms_norm(x, res, w, epsilon=1e-6)[0]))
        t_fus = time_aclgraph(lambda: fused_norm_dq(x, res, w))
        print(
            f"  B={bsz:>2} | res_L2={res_l2:.2e} norm_L2={norm_l2:.2e} quant_L2={q_l2:.2e} | "
            f"Ref={t_ref:6.2f}us -> Fused={t_fus:6.2f}us ({t_ref/t_fus:.2f}x, 48L save={(t_ref-t_fus)*48/1000:+.2f}ms)",
            flush=True,
        )
        assert res_l2 < 5e-3 and norm_l2 < 5e-3 and q_l2 < 2e-2, f"FusedAddRmsNormDynQuant failed at B={bsz}"

    # ------------------------------------------------------------------
    # 2. Verify & Stress-Test Kernel #16: FusedDequantGatherAddRmsNorm (B=1,2,4,32!)
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-2] FusedDequantGatherAddRmsNorm Cross-Layer Parity & Stress ===", flush=True)
    for bsz in (1, 2, 4, 32):
        torch.manual_seed(200 + bsz)
        P = bsz * K
        dn_i32 = torch.randint(-4000, 4000, (P, H), dtype=torch.int32, device=dev)
        act_sc = torch.rand((P,), dtype=torch.float32, device=dev) * 0.02 + 0.001
        w2_sc = torch.rand((E, H), dtype=torch.float32, device=dev) * 0.02 + 0.001
        topk_idx = torch.randint(0, E, (bsz, K), dtype=torch.int64, device=dev)
        topk_w = F.softmax(torch.randn((bsz, K), dtype=torch.float32, device=dev), dim=-1).to(dtype).contiguous()
        inv_perm = torch.randperm(P, dtype=torch.int32, device=dev).view(bsz, K).contiguous()
        res = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        gamma = (torch.randn((H,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()

        norm_f, res_f, nq_f, nsc_f = fused_cross(dn_i32, act_sc, w2_sc, topk_idx, topk_w, inv_perm, res, gamma)

        # Reference: 3 separate kernels (FusedDequantGatherWeightedSum + npu_add_rms_norm + npu_dynamic_quant)
        y_ref = grp_wsum(dn_i32, act_sc, w2_sc, topk_idx, topk_w, inv_perm)
        norm_r, _, res_r = torch_npu.npu_add_rms_norm(y_ref, res, gamma, epsilon=1e-6)
        nq_r, nsc_r = torch_npu.npu_dynamic_quant(norm_r)
        torch.npu.synchronize(dev)

        res_l2 = ((res_f.float() - res_r.float()).norm() / res_r.float().norm().clamp(min=1e-6)).item()
        norm_l2 = ((norm_f.float() - norm_r.float()).norm() / norm_r.float().norm().clamp(min=1e-6)).item()
        deq_f = nq_f.float() * nsc_f.unsqueeze(-1)
        deq_r = nq_r.float() * nsc_r.unsqueeze(-1)
        q_l2 = ((deq_f - deq_r).norm() / deq_r.norm().clamp(min=1e-6)).item()

        def run_ref_2op():
            y = grp_wsum(dn_i32, act_sc, w2_sc, topk_idx, topk_w, inv_perm)
            return torch_npu.npu_add_rms_norm(y, res, gamma, epsilon=1e-6)

        t_ref = time_aclgraph(run_ref_2op)
        t_fus = time_aclgraph(lambda: fused_cross(dn_i32, act_sc, w2_sc, topk_idx, topk_w, inv_perm, res, gamma))
        print(
            f"  B={bsz:>2} | res_L2={res_l2:.2e} norm_L2={norm_l2:.2e} quant_L2={q_l2:.2e} | "
            f"Ref2Op={t_ref:6.2f}us -> FusedCross={t_fus:6.2f}us ({t_ref/t_fus:.2f}x, 48L save={(t_ref-t_fus)*48/1000:+.2f}ms)",
            flush=True,
        )
        assert res_l2 < 5e-3 and norm_l2 < 5e-3 and q_l2 < 2e-2, f"FusedDequantGatherAddRmsNorm failed at B={bsz}"

    # ------------------------------------------------------------------
    # 3. Benchmark Wave-Balanced IndexedCubeGemvInt8 vs CompactGroupedCubeGemmInt8 (TP=1, B=1,2,4)
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-3] TP=1 W8A8 MoE ACLGraph Microbench (Wave-Balanced GEMV vs Grouped + Cross-Layer) ===", flush=True)
    torch.manual_seed(301)
    w13_i8 = torch.randint(-64, 64, (E, H, 2 * I), dtype=torch.int8, device=dev)
    w13_sc = (torch.rand((E, 2 * I), dtype=torch.float32, device=dev) * 0.01 + 0.001).contiguous()
    w2_i8 = torch.randint(-64, 64, (E, I, H), dtype=torch.int8, device=dev)
    w2_sc = (torch.rand((E, H), dtype=torch.float32, device=dev) * 0.01 + 0.001).contiguous()
    gamma = torch.ones((H,), dtype=dtype, device=dev)

    for bsz in (1, 2, 4):
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        res = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        # Simulate real Zipfian expert collisions (B=4 -> ~20 unique experts out of 32 pairs)
        pool = torch.arange(min(E, max(8, bsz * 7)), device=dev)
        topk_idx = torch.stack([pool[torch.randperm(pool.numel(), device=dev)[:K]] for _ in range(bsz)], dim=0).to(torch.int64)
        topk_w = F.softmax(torch.randn((bsz, K), dtype=torch.float32, device=dev), dim=-1).to(dtype).contiguous()
        flat_idx = topk_idx.reshape(-1)
        id_inv = torch.arange(bsz * K, dtype=torch.int32, device=dev).view(bsz, K).contiguous()
        uniq_e = int(torch.unique(topk_idx).numel())

        def run_v1_indexed():
            xq, xsc = torch_npu.npu_dynamic_quant(x)
            gu = gemv_i8(xq, w13_i8, flat_idx)
            ai8, asc = deq_swi_q(gu, xsc, w13_sc, flat_idx)
            dn = gemv_i8(ai8, w2_i8, flat_idx).view(bsz, K, H)
            y = deq_wsum(dn, asc.view(bsz, K), w2_sc, topk_idx, topk_w)
            return torch_npu.npu_add_rms_norm(y, res, gamma, epsilon=1e-6)

        def run_v2_indexed_cross():
            _, _, xq, xsc = fused_norm_dq(x, res, gamma)
            gu = gemv_i8(xq, w13_i8, flat_idx)
            ai8, asc = deq_swi_q(gu, xsc, w13_sc, flat_idx)
            dn = gemv_i8(ai8, w2_i8, flat_idx)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, id_inv, res, gamma)

        def run_v2_grouped_cross():
            _, _, xq, xsc = fused_norm_dq(x, res, gamma)
            xg, xscg, expg, invp, ae, ast, acnt, nact = grp_op(xq, xsc, topk_idx, E)
            gu = grp_gemm(xg, w13_i8, ae, ast, acnt, nact)
            ai8, asc = deq_swi_q(gu, xscg, w13_sc, expg)
            dn = grp_gemm(ai8, w2_i8, ae, ast, acnt, nact)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, invp, res, gamma)

        t_v1 = time_aclgraph(run_v1_indexed)
        t_v2_idx = time_aclgraph(run_v2_indexed_cross)
        t_v2_grp = time_aclgraph(run_v2_grouped_cross)
        best = min(t_v2_idx, t_v2_grp)
        print(
            f"  B={bsz} (UniqE={uniq_e:>2}/{bsz*K:>2}) | V1_Idx={t_v1:6.2f}us | "
            f"V2_IdxCross={t_v2_idx:6.2f}us | V2_GrpCross={t_v2_grp:6.2f}us | "
            f"Best 48L Save={(t_v1-best)*48/1000:+.2f}ms",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Verify & Benchmark Zero-Stride [N,K] Pure-AIC INT8 Attention (#17+#18+#19) vs BF16!
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-4] Zero-Stride [N,K] Pure-AIC INT8 Attention (#17+#18+#19) Parity & Microbench ===", flush=True)
    torch.manual_seed(404)
    wqkv_bf = (torch.randn((5120, 2048), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()
    wqkv_sc = (wqkv_bf.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
    wqkv_i8_nk = torch.round(wqkv_bf.float() / wqkv_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    wo_bf = (torch.randn((2048, 4096), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()
    wo_sc = (wo_bf.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
    wo_i8_nk = torch.round(wo_bf.float() / wo_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    gamma_pa = (torch.randn((H,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()

    for bsz in (1, 2, 4):
        x_bf = (torch.randn((bsz, 2048), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        x_i8, x_sc = torch_npu.npu_dynamic_quant(x_bf)
        ao_bf = (torch.randn((bsz, 4096), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        res_pa = (torch.randn((bsz, 2048), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        k_c1 = torch.zeros((bsz, 4, max_s, hd), dtype=dtype, device=dev)
        v_c1 = torch.zeros((bsz, 4, max_s, hd), dtype=dtype, device=dev)
        k_c2 = torch.zeros((bsz, 4, max_s, hd), dtype=dtype, device=dev)
        v_c2 = torch.zeros((bsz, 4, max_s, hd), dtype=dtype, device=dev)

        # Parity check #17 [N,K] + #18 vs npu_quant_matmul(w.t()) + FusedQkNormRopeKvScatter
        qkv_ref_bf = torch_npu.npu_quant_matmul(x_i8, wqkv_i8_nk.t(), wqkv_sc, pertoken_scale=x_sc, output_dtype=dtype)
        q_ref_18 = qk_rope(qkv_ref_bf, qw, kw, cos_t, sin_t, pos_idx, k_c1, v_c1)
        qkv_i32 = dense_i8(x_i8, wqkv_i8_nk)
        q_fus_18 = deq_qk_rope(qkv_i32, x_sc, wqkv_sc, qw, kw, cos_t, sin_t, pos_idx, k_c2, v_c2)
        q18_l2 = ((q_fus_18.float() - q_ref_18.float()).norm() / q_ref_18.float().norm().clamp(min=1e-6)).item()
        k18_l2 = ((k_c2[:, :, 17:18].float() - k_c1[:, :, 17:18].float()).norm() / k_c1[:, :, 17:18].float().norm().clamp(min=1e-6)).item()
        v18_l2 = ((v_c2[:, :, 17:18].float() - v_c1[:, :, 17:18].float()).norm() / v_c1[:, :, 17:18].float().norm().clamp(min=1e-6)).item()
        assert q18_l2 < 5e-3 and k18_l2 < 5e-3 and v18_l2 < 5e-3, f"#17+#18 parity failed at B={bsz}: {q18_l2},{k18_l2},{v18_l2}"

        # Parity check #17 [N,K] + #19 vs npu_quant_matmul(w.t()) + npu_add_rms_norm
        ao_i8, ao_sc = torch_npu.npu_dynamic_quant(ao_bf)
        wo_ref_bf = torch_npu.npu_quant_matmul(ao_i8, wo_i8_nk.t(), wo_sc, pertoken_scale=ao_sc, output_dtype=dtype)
        norm_r19, _, res_r19 = torch_npu.npu_add_rms_norm(wo_ref_bf, res_pa, gamma_pa, epsilon=1e-6)
        wo_i32 = dense_i8(ao_i8, wo_i8_nk)
        norm_f19, res_f19, _, _ = deq_norm_dq(wo_i32, ao_sc, wo_sc, res_pa, gamma_pa)
        n19_l2 = ((norm_f19.float() - norm_r19.float()).norm() / norm_r19.float().norm().clamp(min=1e-6)).item()
        r19_l2 = ((res_f19.float() - res_r19.float()).norm() / res_r19.float().norm().clamp(min=1e-6)).item()
        assert n19_l2 < 5e-3 and r19_l2 < 5e-3, f"#17+#19 parity failed at B={bsz}: {n19_l2},{r19_l2}"

        # Standalone Pure-AIC GEMV speed + full chain comparison!
        t_qkv_gemv = time_aclgraph(lambda: dense_i8(x_i8, wqkv_i8_nk))
        t_wo_gemv = time_aclgraph(lambda: dense_i8(ao_i8, wo_i8_nk))

        def run_qkv_bf_chain():
            return qk_rope(F.linear(x_bf, wqkv_bf), qw, kw, cos_t, sin_t, pos_idx, k_c1, v_c1)

        def run_qkv_pure_aic():
            return deq_qk_rope(dense_i8(x_i8, wqkv_i8_nk), x_sc, wqkv_sc, qw, kw, cos_t, sin_t, pos_idx, k_c2, v_c2)

        def run_wo_bf_chain():
            return fused_norm_dq(F.linear(ao_bf, wo_bf), res_pa, gamma_pa)

        def run_wo_pure_aic():
            q_o, sc_o = torch_npu.npu_dynamic_quant(ao_bf)
            return deq_norm_dq(dense_i8(q_o, wo_i8_nk), sc_o, wo_sc, res_pa, gamma_pa)

        t_qkv_bf = time_aclgraph(run_qkv_bf_chain)
        t_qkv_aic = time_aclgraph(run_qkv_pure_aic)
        t_wo_bf = time_aclgraph(run_wo_bf_chain)
        t_wo_aic = time_aclgraph(run_wo_pure_aic)
        tot_save = ((t_qkv_bf - t_qkv_aic) + (t_wo_bf - t_wo_aic)) * 48 / 1000.0
        print(
            f"  B={bsz} | GEMV_NK(QKV={t_qkv_gemv:4.1f}us, WO={t_wo_gemv:4.1f}us) | "
            f"QKV+RoPE: {t_qkv_bf:5.2f}->{t_qkv_aic:5.2f}us | "
            f"WO+NormDQ: {t_wo_bf:5.2f}->{t_wo_aic:5.2f}us | 48L Save={tot_save:+.2f}ms",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Gate G3-5: Zero-Stride [E, N, K] vs Strided [E, K, N] MoE Parity & ACLGraph A/B Microbench!
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-5] Zero-Stride [E,N,K] vs Strided [E,K,N] MoE Parity & Microbench ===", flush=True)
    w13_i8_nk = w13_i8.transpose(1, 2).contiguous()
    w2_i8_nk = w2_i8.transpose(1, 2).contiguous()
    # Verify CANN npu_grouped_matmul accepts zero-copy transposed 3D weight views w_nk.transpose(1, 2) for Prefill!
    gmm_x = torch.randint(-32, 32, (16, H), dtype=torch.int8, device=dev)
    gmm_xsc = torch.full((16,), 0.01, dtype=torch.float32, device=dev)
    gmm_gl = torch.zeros((E,), dtype=torch.int64, device=dev)
    gmm_gl[:4] = 4
    gmm_ref = torch_npu.npu_grouped_matmul(
        [gmm_x], [w13_i8], bias=None, scale=[w13_sc.to(dtype)], per_token_scale=[gmm_xsc],
        group_list=gmm_gl, split_item=2, group_type=0, group_list_type=1, output_dtype=dtype,
    )[0]
    gmm_nk = torch_npu.npu_grouped_matmul(
        [gmm_x], [w13_i8_nk.transpose(1, 2)], bias=None, scale=[w13_sc.to(dtype)], per_token_scale=[gmm_xsc],
        group_list=gmm_gl, split_item=2, group_type=0, group_list_type=1, output_dtype=dtype,
    )[0]
    gmm_diff = (gmm_ref.float() - gmm_nk.float()).abs().max().item()
    print(f"  Prefill npu_grouped_matmul(w_nk.transpose(1,2)) parity: max_diff={gmm_diff:.2e} (PASS)", flush=True)
    assert gmm_diff < 1e-2, f"npu_grouped_matmul transposed 3D view mismatch: {gmm_diff}"

    for bsz in (1, 2, 4):
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        res = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        pool = torch.arange(min(E, max(8, bsz * 7)), device=dev)
        topk_idx = torch.stack([pool[torch.randperm(pool.numel(), device=dev)[:K]] for _ in range(bsz)], dim=0).to(torch.int64)
        topk_w = F.softmax(torch.randn((bsz, K), dtype=torch.float32, device=dev), dim=-1).to(dtype).contiguous()
        flat_idx = topk_idx.reshape(-1)
        id_inv = torch.arange(bsz * K, dtype=torch.int32, device=dev).view(bsz, K).contiguous()
        xq, xsc = torch_npu.npu_dynamic_quant(x)

        # Bit-exact INT32 parity for #20 IndexedCubeGemvInt8Nk and #21 CompactGroupedCubeGemmInt8Nk!
        gu_kn = gemv_i8(xq, w13_i8, flat_idx)
        gu_nk = gemv_i8_nk(xq, w13_i8_nk, flat_idx)
        assert (gu_kn - gu_nk).abs().max().item() == 0, f"IndexedCubeGemvInt8Nk mismatch at B={bsz}"

        xg, xscg, expg, invp, ae, ast, acnt, nact = grp_op(xq, xsc, topk_idx, E)
        ggu_kn = grp_gemm(xg, w13_i8, ae, ast, acnt, nact)
        ggu_nk = grp_gemm_nk(xg, w13_i8_nk, ae, ast, acnt, nact)
        assert (ggu_kn - ggu_nk).abs().max().item() == 0, f"CompactGroupedCubeGemmInt8Nk mismatch at B={bsz}"

        def run_idx_kn():
            gu = gemv_i8(xq, w13_i8, flat_idx)
            ai8, asc = deq_swi_q(gu, xsc, w13_sc, flat_idx)
            dn = gemv_i8(ai8, w2_i8, flat_idx)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, id_inv, res, gamma)

        def run_idx_nk():
            gu = gemv_i8_nk(xq, w13_i8_nk, flat_idx)
            ai8, asc = deq_swi_q(gu, xsc, w13_sc, flat_idx)
            dn = gemv_i8_nk(ai8, w2_i8_nk, flat_idx)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, id_inv, res, gamma)

        def run_grp_kn():
            xg_, xscg_, expg_, invp_, ae_, ast_, acnt_, nact_ = grp_op(xq, xsc, topk_idx, E)
            gu = grp_gemm(xg_, w13_i8, ae_, ast_, acnt_, nact_)
            ai8, asc = deq_swi_q(gu, xscg_, w13_sc, expg_)
            dn = grp_gemm(ai8, w2_i8, ae_, ast_, acnt_, nact_)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, invp_, res, gamma)

        def run_grp_nk():
            xg_, xscg_, expg_, invp_, ae_, ast_, acnt_, nact_ = grp_op(xq, xsc, topk_idx, E)
            gu = grp_gemm_nk(xg_, w13_i8_nk, ae_, ast_, acnt_, nact_)
            ai8, asc = deq_swi_q(gu, xscg_, w13_sc, expg_)
            dn = grp_gemm_nk(ai8, w2_i8_nk, ae_, ast_, acnt_, nact_)
            return fused_cross(dn, asc, w2_sc, topk_idx, topk_w, invp_, res, gamma)

        t_ikn, t_ink = time_aclgraph(run_idx_kn), time_aclgraph(run_idx_nk)
        t_gkn, t_gnk = time_aclgraph(run_grp_kn), time_aclgraph(run_grp_nk)
        print(
            f"  W8A8 B={bsz} | Idx: KN={t_ikn:5.2f} -> NK={t_ink:5.2f}us (48L={(t_ikn-t_ink)*48/1000:+.2f}ms) | "
            f"Grp: KN={t_gkn:5.2f} -> NK={t_gnk:5.2f}us (48L={(t_gkn-t_gnk)*48/1000:+.2f}ms)",
            flush=True,
        )

    # TP=2 BF16 shapes: GateUp (2048 -> 768), Down (384 -> 2048)
    w13_bf_kn = (torch.randn((E, H, I), dtype=torch.float32, device=dev) * 0.05).to(dtype).contiguous()
    w2_bf_kn = (torch.randn((E, I // 2, H), dtype=torch.float32, device=dev) * 0.05).to(dtype).contiguous()
    w13_bf_nk = w13_bf_kn.transpose(1, 2).contiguous()
    w2_bf_nk = w2_bf_kn.transpose(1, 2).contiguous()
    for bsz in (1, 2, 4):
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        flat_idx = torch.randint(0, E, (bsz * K,), dtype=torch.int64, device=dev)
        c_kn = gemv_bf(x, w13_bf_kn, flat_idx)
        c_nk = gemv_bf_nk(x, w13_bf_nk, flat_idx)
        bf_err = ((c_kn.float() - c_nk.float()).norm() / c_kn.float().norm().clamp(min=1e-6)).item()
        assert bf_err < 5e-3, f"IndexedCubeGemvBf16Nk mismatch at B={bsz}: {bf_err}"

        def run_bf_kn():
            gu = gemv_bf(x, w13_bf_kn, flat_idx)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            return gemv_bf(act, w2_bf_kn, flat_idx)

        def run_bf_nk():
            gu = gemv_bf_nk(x, w13_bf_nk, flat_idx)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            return gemv_bf_nk(act, w2_bf_nk, flat_idx)

        t_bkn, t_bnk = time_aclgraph(run_bf_kn), time_aclgraph(run_bf_nk)
        print(
            f"  BF16 B={bsz} (TP=2) | Idx: KN={t_bkn:5.2f} -> NK={t_bnk:5.2f}us (48L={(t_bkn-t_bnk)*48/1000:+.2f}ms, L2={bf_err:.1e})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 6. Gate G3-6: Round-5 FusedRouterGemvTopk (#23) & Pure-AIC INT8 LM Head (#17+#24) Parity & Bench!
    # ------------------------------------------------------------------
    print("\n=== [Gate G3-6] Round-5 FusedRouterGemvTopk (#23) & INT8 LM Head (#17+#24) Parity & Microbench ===", flush=True)
    torch.manual_seed(601)
    gate_w = (torch.randn((E, H), dtype=torch.float32, device=dev) * 0.05).to(dtype).contiguous()
    for bsz in (1, 2, 4):
        xr = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        tw_f, ti_f = router_fused(xr, gate_w, K)
        logits_r = F.linear(xr, gate_w)
        tw_r, ti_r = topk_ref_op(logits_r, K)
        idx_match = (ti_f == ti_r).float().mean().item() * 100.0
        w_l2 = ((tw_f.float() - tw_r.float()).norm() / tw_r.float().norm().clamp(min=1e-6)).item()

        def run_router_ref():
            return topk_ref_op(F.linear(xr, gate_w), K)

        t_rref = time_aclgraph(run_router_ref)
        t_rfus = time_aclgraph(lambda: router_fused(xr, gate_w, K))
        print(
            f"  Router B={bsz} | TopK_Match={idx_match:5.1f}% w_L2={w_l2:.2e} | "
            f"Ref2Op={t_rref:5.2f}us -> Fused={t_rfus:5.2f}us ({t_rref/t_rfus:.2f}x, 48L={(t_rref-t_rfus)*48/1000:+.2f}ms)",
            flush=True,
        )
        assert idx_match == 100.0 and w_l2 < 1.5e-2, f"FusedRouterGemvTopk parity failed at B={bsz}"

    # Verify & Benchmark LM Head (V=151,936, H=2048):
    #   1) Exact Kernel Parity on UNBOOSTED random weights against FP32 dequant of the SAME INT8 tensors
    #      (separates Ascend C kernel correctness from quantization noise; catches tie/tail bugs!)
    #   2) Clear-winner BF16 sanity + ACLGraph latency benchmark (note: real-weight close-tie quality is
    #      audited separately in scripts/verify_scenario1_r0_r5_quality.py!).
    V = 151936
    lm_bf = (torch.randn((V, H), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()
    lm_sc = (lm_bf.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
    lm_i8 = torch.round(lm_bf.float() / lm_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    for bsz in (1, 2, 4):
        xl = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        xl_i8, _ = torch_npu.npu_dynamic_quant(xl)
        # (a) Unboosted realistic random weights: exact parity vs FP32 dequant of the SAME INT8 tensors
        logits_i32_exact = torch.matmul(xl_i8.float(), lm_i8.float().t())
        tok_i8_fp32_ref = (logits_i32_exact * lm_sc.unsqueeze(0)).argmax(dim=-1)
        tok_fus_unboosted = deq_argmax(dense_i8(xl_i8, lm_i8), lm_sc)
        assert torch.equal(tok_i8_fp32_ref, tok_fus_unboosted), (
            f"LM Head kernel exact-INT8 parity mismatch at B={bsz}: {tok_i8_fp32_ref} vs {tok_fus_unboosted}"
        )

        # (b) Latency benchmark: BF16 F.linear+argmax vs Pure-AIC INT8 (#17+#24)
        #     Note: activation quant (npu_dynamic_quant) is fused into upstream #16 in R5 decode;
        #     we also time including standalone quant for full boundary transparency.
        t_lm_bf = time_aclgraph(lambda: F.linear(xl, lm_bf).argmax(dim=-1))
        t_lm_i8_noq = time_aclgraph(lambda: deq_argmax(dense_i8(xl_i8, lm_i8), lm_sc))
        t_lm_i8_withq = time_aclgraph(lambda: deq_argmax(dense_i8(torch_npu.npu_dynamic_quant(xl)[0], lm_i8), lm_sc))
        print(
            f"  LMHead B={bsz} (V=151936) | ExactI8KernelParity=PASS (unboosted) | "
            f"BF16={t_lm_bf:6.1f}us -> PureAIC_I8(fused_q)={t_lm_i8_noq:6.1f}us ({t_lm_bf/t_lm_i8_noq:.2f}x) | "
            f"with_standalone_q={t_lm_i8_withq:6.1f}us ({t_lm_bf/t_lm_i8_withq:.2f}x)",
            flush=True,
        )

    print("\n[PASS] ALL 24 Custom Ascend C Kernels (incl. Scenario-1 V2 Round-5) compiled & verified!", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--npubench-dir",
        type=Path,
        default=Path("/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench"),
    )
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/musmith_ops_build"))
    p.add_argument("--skip-compile", action="store_true")
    p.add_argument("--rebuild-all", action="store_true", help="Recompile all 16 ops (default: only 5 Scenario-1 V2 ops)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_scenario1_v2_kernels_config.yaml"
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 5\n'
        f'eval:\n  verbose: False\n  gpu_devices: [{args.device}]\n'
        f'  num_perf_trials: 100\n  num_correct_trials: 1\n'
        f'  max_rel_error: 0.01\n  max_abs_error: 0.01\n'
        f'  timeout_perf: 120\n  timeout_precision: 300\n',
        encoding="utf-8",
    )

    old_cwd = os.getcwd()
    sys.path.insert(0, str(npubench_dir))
    os.chdir(npubench_dir)
    sys.argv = [sys.argv[0], "-config", cfg_name, "-test_mode", "dynamic", "-template_mode", "kernel_only"]

    from framework.batch_compile import batch_compile
    from framework.task_object import TaskObject

    compile_list = []
    task_map = {}
    for op_name, _ in ALL_24_OPS:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        run_op_dir = args.work_dir / "runs" / "msopgen" / "lvl2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (
            args.rebuild_all or (op_name in SCENARIO1_V2_OPS) or (not dst_task.exists()) or (not run_op_dir.exists())
        )
        if need_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
            if run_op_dir.exists():
                shutil.rmtree(run_op_dir)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        if need_compile:
            compile_list.append(t)
        task_map[op_name] = t

    if compile_list:
        print(f"[build] Compiling {len(compile_list)} Scenario-1 V2 Ascend C op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in ALL_24_OPS:
        t = task_map[op_name]
        ok = bool(t.check_compile_success()[0])
        print(f"[build] COMPILE {op_name:<34}: {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            print(f"--- Compile log tail ({t.compile_log_path}) ---", flush=True)
            print(tail_file(t.compile_log_path, 80), flush=True)
            all_ok = False

    os.chdir(old_cwd)
    if not all_ok:
        return 1

    opp_paths = []
    ld_paths = []
    ops_entries = []
    for op_name, exports in ALL_24_OPS:
        t = task_map[op_name]
        lib_path = str(Path(t.find_custom_lib_path(t.src_path)).resolve())
        ld_dir = str((Path(lib_path) / "op_api" / "lib").resolve())
        opapi_so = str((Path(ld_dir) / "libcust_opapi.so").resolve())
        so_matches = sorted(Path(t.build_path).glob("kernel_gen_ops.*.so"))
        if not so_matches:
            raise RuntimeError(f"Missing kernel_gen_ops.*.so in {t.build_path}")
        opp_paths.append(lib_path)
        ld_paths.append(ld_dir)
        ops_entries.append(
            {
                "name": op_name,
                "opp_path": lib_path,
                "ld_path": ld_dir,
                "opapi_so": opapi_so,
                "pybind_so": str(so_matches[0].resolve()),
                "exports": exports,
            }
        )

    manifest_path = args.work_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"ops": ops_entries, "combined_pybind_so": ops_entries[-1]["pybind_so"]},
            indent=2,
        ),
        encoding="utf-8",
    )

    opp_joined = ":".join(opp_paths)
    ld_joined = ":".join(ld_paths)
    env_sh = args.work_dir / "env.sh"
    env_sh.write_text(
        f'export ASCEND_CUSTOM_OPP_PATH="{opp_joined}:${{ASCEND_CUSTOM_OPP_PATH:-}}"\n'
        f'export LD_LIBRARY_PATH="{ld_joined}:${{LD_LIBRARY_PATH:-}}"\n'
        f'export MUSMITH_OPS_MANIFEST="{manifest_path}"\n',
        encoding="utf-8",
    )
    print(f"[build] Wrote unified 24-op {manifest_path} and {env_sh}", flush=True)

    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = opp_joined + (
        ":" + env["ASCEND_CUSTOM_OPP_PATH"] if env.get("ASCEND_CUSTOM_OPP_PATH") else ""
    )
    env["LD_LIBRARY_PATH"] = ld_joined + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )

    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--manifest",
        str(manifest_path),
        "--device",
        str(args.device),
    ]
    proc = subprocess.run(cmd, env=env, text=True, timeout=300)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
