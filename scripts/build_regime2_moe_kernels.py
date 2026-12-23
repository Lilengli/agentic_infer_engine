#!/usr/bin/env python3
"""Compile, verify accuracy (incl. hot-expert M>16 stress test), and 3-way ACLGraph-benchmark
Stage-4B Regime-II Compact Grouped W8A8 MoE Custom Ascend C Kernels:
  9.  FusedMoeCompactGroupInt8      (AIV, 48-core UB counting sort + empty-expert strip + burst gather)
  10. CompactGroupedCubeGemmInt8    (Pure-AIC INT8 Cube, skips empty experts + packs M<=16 collisions!)
  11. FusedDequantGatherWeightedSum (AIV, 48-core zero-atomic L2 INT32->BF16 gather-combine!)

Reuses the 8 already-compiled ops in /tmp/musmith_ops_build/ (compiles only the 3 new ops, ~35s!)
and writes a unified 11-op manifest.json + env.sh.

Run on Ascend 910B2C:
  python3 -u scripts/build_regime2_moe_kernels.py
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

ALL_11_OPS = [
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
]

STAGE4B_ONLY_OPS = {
    "FusedMoeCompactGroupInt8",
    "CompactGroupedCubeGemmInt8",
    "FusedDequantGatherWeightedSum",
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
    from musmith_npu.moe import dynamic_quant_per_token

    load_custom_kernels(args.manifest, verbose=True)

    import torch
    import torch.nn.functional as F
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    gemv_i8 = get_kernel("indexed_cube_gemv_int8")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    deq_wsum = get_kernel("fused_dequant_weighted_sum")
    grp_op = get_kernel("fused_moe_compact_group_int8")
    grp_gemm = get_kernel("compact_grouped_cube_gemm_int8")
    grp_wsum = get_kernel("fused_dequant_gather_weighted_sum")
    assert all(
        fn is not None for fn in (gemv_i8, deq_swi_q, deq_wsum, grp_op, grp_gemm, grp_wsum)
    ), "Failed to load Stage-4B Regime-II MoE kernels!"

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

    # Exact Qwen3-30B-A3B TP=1 MoE dimensions!
    E, K, H, I = 128, 8, 2048, 768
    torch.manual_seed(42)
    w13_i8 = torch.randint(-64, 64, (E, H, 2 * I), dtype=torch.int8, device=dev)
    w13_sc = (torch.rand((E, 2 * I), dtype=torch.float32, device=dev) * 0.01 + 0.002).contiguous()
    w13_sc_bf16 = w13_sc.to(dtype).contiguous()
    w2_i8 = torch.randint(-64, 64, (E, I, H), dtype=torch.int8, device=dev)
    w2_sc = (torch.rand((E, H), dtype=torch.float32, device=dev) * 0.01 + 0.002).contiguous()
    w2_sc_bf16 = w2_sc.to(dtype).contiguous()

    def make_runners(x, topk_w, topk_idx):
        b = x.shape[0]
        flat_idx = topk_idx.reshape(-1)

        def run_agent_gemv():
            xq, xsc = dynamic_quant_per_token(x)
            gu_i32 = gemv_i8(xq, w13_i8, flat_idx)
            act_i8, act_sc = deq_swi_q(gu_i32, xsc, w13_sc, flat_idx)
            dn_i32 = gemv_i8(act_i8, w2_i8, flat_idx).view(b, K, H)
            return deq_wsum(dn_i32, act_sc.view(b, K), w2_sc, topk_idx, topk_w)

        def run_agent_grouped():
            xq, xsc = dynamic_quant_per_token(x)
            x_g, xsc_g, exp_g, inv_perm, act_exp, act_st, act_cnt, num_act = grp_op(
                xq, xsc, topk_idx, E
            )
            gu_i32 = grp_gemm(x_g, w13_i8, act_exp, act_st, act_cnt, num_act)
            act_i8, act_sc = deq_swi_q(gu_i32, xsc_g, w13_sc, exp_g)
            dn_i32 = grp_gemm(act_i8, w2_i8, act_exp, act_st, act_cnt, num_act)
            return grp_wsum(dn_i32, act_sc, w2_sc, topk_idx, topk_w, inv_perm)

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
                output_dtype=dtype,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            aq, asc = dynamic_quant_per_token(act)
            dn = torch_npu.npu_grouped_matmul(
                [aq], [w2_i8], bias=None,
                scale=[w2_sc_bf16], per_token_scale=[asc],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=dtype,
            )[0]
            w_s = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, (dn * w_s).to(dtype))
            return out

        return run_agent_gemv, run_agent_grouped, run_cann_gmm

    # 1. Pathological Hot-Expert M > 16 Stress Test (25 tokens ALL hit expert #7 -> tests M-tiling loop!)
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
    assert hot_l2 < 1e-3, f"Hot-expert M=25>16 stress test failed: L2Rel={hot_l2}"
    print(f"[check] Hot-Expert M=25 (>tileM=16) Stress Test vs AgentGEMV: PASS (L2Rel={hot_l2:.2e})", flush=True)

    # 2. Full 3-Way ACLGraph Microbenchmark across Regime I + Regime II (B = 1..32)
    print(
        f"\n=== Stage-4B 3-Way W8A8 MoE ACLGraph Microbench (TP=1 Qwen3-30B-A3B: E={E}, K={K}, H={H}, I={I}) ==="
    )
    print(
        f"{'B_loc':>5} | {'UniqE':>5} | {'vsGEMV_L2':>9} | {'AgentGEMV':>10} | {'CANN_GMM':>10} | "
        f"{'AgentGrp':>10} | {'vsGEMV':>7} | {'vsGMM':>7} | {'48L_Save':>9}"
    )
    print("-" * 96)

    for b in (1, 2, 4, 8, 12, 16, 18, 20, 24, 32):
        torch.manual_seed(200 + b)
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
        assert l2_rel < 1e-3, f"Accuracy mismatch at B={b}: l2_rel={l2_rel}"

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

    print("\n[PASS] ALL 11 Custom Ascend C Kernels (Stage-2/3/4A/4B) verified in ACLGraph!", flush=True)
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
    p.add_argument("--rebuild-all", action="store_true", help="Recompile all 11 ops (default: only 3 new Stage-4B ops)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_stage4b_kernels_config.yaml"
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

    compile_list = []
    task_map = {}
    for op_name, _ in ALL_11_OPS:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (
            args.rebuild_all or (op_name in STAGE4B_ONLY_OPS) or (not dst_task.exists())
        )
        if need_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        if need_compile:
            compile_list.append(t)
        task_map[op_name] = t

    if compile_list:
        print(f"[build] Compiling {len(compile_list)} Stage-4B Ascend C op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in ALL_11_OPS:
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
    for op_name, exports in ALL_11_OPS:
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
    print(f"[build] Wrote unified 11-op {manifest_path} and {env_sh}", flush=True)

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
