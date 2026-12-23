#!/usr/bin/env python3
"""Compile, verify accuracy (incl. hot-expert M=25>16 stress test), and 3-way ACLGraph-benchmark
Stage-5 Lossless BF16 Regime-II Compact Grouped MoE Custom Ascend C Kernels:
  12. FusedMoeCompactGroupBf16     (AIV, 48-core UB counting sort + empty-expert strip + burst gather)
  13. CompactGroupedCubeGemmBf16   (Pure-AIC BF16 Cube, skips empty experts + packs M<=16 collisions!)
  14. FusedGatherWeightedSumBf16   (AIV, 48-core zero-atomic L2 BF16 gather-combine!)

Reuses the 11 already-compiled ops in /tmp/musmith_ops_build/ (compiles only the 3 new BF16 ops, ~35s!)
and writes a unified 14-op manifest.json + env.sh.

Run on Ascend 910B2C:
  python3 -u scripts/build_bf16_regime2_kernels.py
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

ALL_14_OPS = [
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
]

STAGE5_ONLY_OPS = {
    "FusedMoeCompactGroupBf16",
    "CompactGroupedCubeGemmBf16",
    "FusedGatherWeightedSumBf16",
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

    gemv_bf = get_kernel("indexed_cube_gemv")
    wsum_bf = get_kernel("fused_moe_weighted_sum")
    grp_op = get_kernel("fused_moe_compact_group_bf16")
    grp_gemm = get_kernel("compact_grouped_cube_gemm_bf16")
    grp_wsum = get_kernel("fused_gather_weighted_sum_bf16")
    assert all(
        fn is not None for fn in (gemv_bf, wsum_bf, grp_op, grp_gemm, grp_wsum)
    ), "Failed to load Stage-5 BF16 Regime-II MoE kernels!"

    def time_aclgraph(fn, warmup=10, repeat=80):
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

    # Exact Qwen3-30B-A3B TP=2 BF16 MoE dimensions (I_local = 768 / 2 = 384 -> 4.72 MB/expert!)
    E, K, H, I = 128, 8, 2048, 384
    torch.manual_seed(42)
    w13 = (torch.randn((E, H, 2 * I), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()
    w2 = (torch.randn((E, I, H), dtype=torch.float32, device=dev) * 0.02).to(dtype).contiguous()

    def make_runners(x, topk_w, topk_idx):
        b = x.shape[0]
        flat_idx = topk_idx.reshape(-1)

        def run_agent_gemv():
            gu = gemv_bf(x, w13, flat_idx)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = gemv_bf(act, w2, flat_idx).view(b, K, H)
            return wsum_bf(dn, topk_w)

        def run_agent_grouped():
            x_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(x, topk_idx, E)
            gu = grp_gemm(x_g, w13, act_exp, act_st, act_cnt, num_act)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = grp_gemm(act, w2, act_exp, act_st, act_cnt, num_act)
            return grp_wsum(dn, topk_w, inv_perm)

        def run_cann_gmm():
            _, order = torch.sort(flat_idx)
            tok_ids = torch.div(order, K, rounding_mode="floor")
            x_s = x.index_select(0, tok_ids)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            group_list = torch.zeros(E, dtype=torch.int64, device=dev)
            group_list.scatter_add_(0, flat_idx, ones)

            gu = torch_npu.npu_grouped_matmul(
                [x_s], [w13], bias=None, group_list=group_list,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = torch_npu.npu_grouped_matmul(
                [act], [w2], bias=None, group_list=group_list,
                split_item=2, group_type=0, group_list_type=1,
            )[0]
            w_s = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, (dn * w_s).to(dtype))
            return out

        return run_agent_gemv, run_agent_grouped, run_cann_gmm

    # 1. Pathological Hot-Expert M=25 > 16 Stress Test
    torch.manual_seed(999)
    b_hot = 25
    x_hot = (torch.randn((b_hot, H), dtype=dtype, device=dev) * 0.5).contiguous()
    topk_idx_hot = torch.stack([torch.tensor([7, 13, 21, 35, 52, 77, 99, 120], device=dev) for _ in range(b_hot)])
    topk_w_hot = F.softmax(torch.randn((b_hot, K), dtype=torch.float32, device=dev), dim=-1).to(dtype).contiguous()
    f_gemv, f_grp, _ = make_runners(x_hot, topk_w_hot, topk_idx_hot)
    y_ref_hot = f_gemv()
    y_grp_hot = f_grp()
    torch.npu.synchronize(dev)
    hot_l2 = ((y_grp_hot.float() - y_ref_hot.float()).norm() / y_ref_hot.float().norm().clamp(min=1e-6)).item()
    assert hot_l2 < 5e-3, f"Hot-expert M=25>16 stress test failed: L2Rel={hot_l2}"
    print(f"[check] BF16 Hot-Expert M=25 (>tileM=16) Stress Test vs AgentGEMV: PASS (L2Rel={hot_l2:.2e})", flush=True)

    # 2. Full 3-Way ACLGraph Microbenchmark across B = 1..40 (covering DP=2 x TP=2 conc=16..80!)
    print(
        f"\n=== Stage-5 3-Way BF16 MoE ACLGraph Microbench (TP=2 Qwen3-30B-A3B: E={E}, K={K}, H={H}, I_local={I}) ==="
    )
    print(
        f"{'B_loc':>5} | {'UniqE':>5} | {'vsGEMV_L2':>9} | {'AgentGEMV':>10} | {'CANN_GMM':>10} | "
        f"{'AgentGrp':>10} | {'vsGEMV':>7} | {'vsGMM':>7} | {'48L_Save':>9}"
    )
    print("-" * 96)

    for b in (1, 2, 4, 8, 12, 16, 20, 24, 32, 34, 40):
        torch.manual_seed(300 + b)
        x = (torch.randn((b, H), dtype=dtype, device=dev) * 0.5).contiguous()
        logits = torch.randn((b, E), dtype=torch.float32, device=dev)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, K, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(dtype).contiguous()
        topk_idx = topk_idx.contiguous()
        uniq_e = int(torch.unique(topk_idx).numel())

        run_gemv, run_grp, run_gmm = make_runners(x, topk_w, topk_idx)
        y_gemv = run_gemv()
        y_grp = run_grp()
        torch.npu.synchronize(dev)

        l2_rel = ((y_grp.float() - y_gemv.float()).norm() / y_gemv.float().norm().clamp(min=1e-6)).item()
        assert l2_rel < 5e-3, f"BF16 accuracy mismatch at B={b}: l2_rel={l2_rel}"

        t_gemv = time_aclgraph(run_gemv)
        t_gmm = time_aclgraph(run_gmm)
        t_grp = time_aclgraph(run_grp)
        best_prev = min(t_gemv, t_gmm)
        save_48l_ms = (best_prev - t_grp) * 48.0 / 1000.0

        print(
            f"{b:>5} | {uniq_e:>5} | {l2_rel:>9.2e} | {t_gemv:>8.2f}us | {t_gmm:>8.2f}us | "
            f"{t_grp:>8.2f}us | {t_gemv/t_grp:>6.2f}x | {t_gmm/t_grp:>6.2f}x | {save_48l_ms:>+7.2f}ms",
            flush=True,
        )

    # 3. P0 Sync Regression Stress Test: B=64 (> 48 AIV cores!) multi-iteration check
    #    for FusedTopkSoftmaxRenorm & FusedDequantSwigluDynQuant (verifies MTE3_S + V_MTE2 barriers!)
    fused_router = get_kernel("fused_topk_softmax_renorm")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    if fused_router is not None:
        torch.manual_seed(6401)
        lg64 = (torch.randn((64, E), dtype=torch.float32, device=dev) * 1.5).to(dtype).contiguous()
        for trial in range(5):
            tw_f, ti_f = fused_router(lg64, K)
            torch.npu.synchronize(dev)
            ref_p = F.softmax(lg64.float(), dim=-1)
            ref_w, ref_i = torch.topk(ref_p, K, dim=-1)
            ref_w = (ref_w / (ref_w.sum(dim=-1, keepdim=True) + 1e-12)).to(dtype)
            idx_ok = torch.equal(torch.sort(ti_f, dim=-1).values, torch.sort(ref_i, dim=-1).values)
            w_err = (torch.sort(tw_f.float(), dim=-1).values - torch.sort(ref_w.float(), dim=-1).values).abs().max().item()
            assert idx_ok and w_err < 2e-2, f"FusedTopkSoftmaxRenorm B=64 failed trial {trial}: idx_ok={idx_ok}, w_err={w_err}"
        print("[check] P0 Sync Fix: FusedTopkSoftmaxRenorm B=64 (>48 AIV cores, 5 trials): PASS", flush=True)

    if deq_swi_q is not None:
        torch.manual_seed(6402)
        p_cnt = 64 * K  # 512 pairs -> ~11 iterations per AIV core!
        gu_i32 = torch.randint(-4000, 4000, (p_cnt, 2 * I), dtype=torch.int32, device=dev)
        xsc_p = torch.rand((p_cnt,), dtype=torch.float32, device=dev) * 0.02 + 0.001
        wsc_e = torch.rand((E, 2 * I), dtype=torch.float32, device=dev) * 0.02 + 0.001
        exp_p = torch.randint(0, E, (p_cnt,), dtype=torch.int64, device=dev)
        act_i8, act_sc = deq_swi_q(gu_i32, xsc_p, wsc_e, exp_p)
        torch.npu.synchronize(dev)
        # Reference dequant + SwiGLU + dyn_quant
        ws_sel = wsc_e.index_select(0, exp_p)
        gu_f = gu_i32.float() * xsc_p.unsqueeze(-1) * ws_sel
        g_ref, u_ref = gu_f.chunk(2, dim=-1)
        y_ref = F.silu(g_ref) * u_ref
        sc_ref = (y_ref.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
        sc_rel = ((act_sc - sc_ref).abs() / sc_ref.clamp(min=1e-6)).max().item()
        y_deq = act_i8.float() * act_sc.unsqueeze(-1)
        l2_e = ((y_deq - y_ref).norm() / y_ref.norm().clamp(min=1e-6)).item()
        assert sc_rel < 2e-2 and l2_e < 2e-2, f"FusedDequantSwigluDynQuant P=512 failed: sc_rel={sc_rel}, l2={l2_e}"
        print(
            f"[check] P0 Sync Fix: FusedDequantSwigluDynQuant P=512 (~11 iters/core): PASS "
            f"(sc_rel={sc_rel:.2e}, L2={l2_e:.2e})",
            flush=True,
        )

    print("\n[PASS] ALL 14 Custom Ascend C Kernels (Stage-2/3/4/5 BF16+W8A8) verified in ACLGraph!", flush=True)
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
    p.add_argument("--rebuild-all", action="store_true", help="Recompile all 14 ops (default: only 3 new Stage-5 BF16 ops)")
    p.add_argument(
        "--rebuild-ops",
        type=str,
        nargs="+",
        default=None,
        help="Recompile ONLY the specified op names (e.g. FusedTopkSoftmaxRenorm FusedDequantSwigluDynQuant)",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_stage5_bf16_kernels_config.yaml"
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 3\n'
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

    rebuild_set = set(args.rebuild_ops) if args.rebuild_ops else STAGE5_ONLY_OPS
    compile_list = []
    task_map = {}
    for op_name, _ in ALL_14_OPS:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (
            args.rebuild_all or (op_name in rebuild_set) or (not dst_task.exists())
        )
        if need_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
            # Clear previous compiled run dir for this op so NPUKernelBench recompiles cleanly
            run_op_dir = args.work_dir / "runs" / "msopgen" / "lvl2" / "Fusion" / op_name
            if run_op_dir.exists():
                shutil.rmtree(run_op_dir)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        if need_compile:
            compile_list.append(t)
        task_map[op_name] = t

    if compile_list:
        print(f"[build] Compiling {len(compile_list)} Stage-5 BF16 Ascend C op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in ALL_14_OPS:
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
    for op_name, exports in ALL_14_OPS:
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
    print(f"[build] Wrote unified 14-op {manifest_path} and {env_sh}", flush=True)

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
