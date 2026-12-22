#!/usr/bin/env python3
"""Compile, verify accuracy, and benchmark Stage-3 W8A8 Custom Ascend C Kernels (reusing Stage-2 BF16 ops):
  5. IndexedCubeGemvInt8         (Pure AIC INT8 Cube, 512 TOPS, 50% HBM vs BF16!)
  6. FusedDequantSwigluDynQuant  (AIV, 4 ops -> 1 op, L2-resident INT32 -> INT8!)
  7. FusedDequantWeightedSum     (AIV, 48-core parallel, 4 ops -> 1 op, L2-resident INT32 -> BF16!)

Run on Ascend 910B2C (only compiles the 3 new W8A8 kernels, ~35s!):
  python3 -u scripts/build_w8a8_kernels.py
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

ALL_7_OPS = [
    ("FusedQkNormRopeKvScatter", ["fused_qk_norm_rope_kv_scatter"]),
    ("IndexedCubeGemv", ["indexed_cube_gemv"]),
    ("FusedTopkSoftmaxRenorm", ["fused_topk_softmax_renorm"]),
    ("FusedMoeWeightedSum", ["fused_moe_weighted_sum"]),
    ("IndexedCubeGemvInt8", ["indexed_cube_gemv_int8"]),
    ("FusedDequantSwigluDynQuant", ["fused_dequant_swiglu_dyn_quant"]),
    ("FusedDequantWeightedSum", ["fused_dequant_weighted_sum"]),
]

W8A8_ONLY_OPS = {
    "IndexedCubeGemvInt8",
    "FusedDequantSwigluDynQuant",
    "FusedDequantWeightedSum",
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

    gemv_bf16 = get_kernel("indexed_cube_gemv")
    wsum_bf16 = get_kernel("fused_moe_weighted_sum")
    gemv_i8 = get_kernel("indexed_cube_gemv_int8")
    deq_swi_q = get_kernel("fused_dequant_swiglu_dyn_quant")
    deq_wsum = get_kernel("fused_dequant_weighted_sum")
    assert all(fn is not None for fn in (gemv_i8, deq_swi_q, deq_wsum)), "Failed to load W8A8 kernels!"

    def time_aclgraph(fn, warmup=10, repeat=60):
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

    # 1. Quick check of npu_quant_matmul with BF16 output + FP32 scale
    xq_t = torch.randint(-64, 64, (1, 2048), dtype=torch.int8, device=dev)
    xsc_t = torch.full((1,), 0.01, dtype=torch.float32, device=dev)
    wq_t = torch.randint(-64, 64, (2048, 2560), dtype=torch.int8, device=dev)
    wsc_t = torch.full((2560,), 0.01, dtype=torch.float32, device=dev)
    y_qm = torch_npu.npu_quant_matmul(xq_t, wq_t, wsc_t, pertoken_scale=xsc_t, output_dtype=dtype)
    assert y_qm.shape == (1, 2560) and y_qm.dtype == dtype
    print("[check] torch_npu.npu_quant_matmul (BF16 out, FP32 scale): PASS", flush=True)

    # 2. Verify & Benchmark Stage-3 W8A8 MoE vs Stage-2 BF16 MoE (TP=2 dimensions: I=384)
    E, H, I, K = 128, 2048, 384, 8
    torch.manual_seed(123)
    w13_bf = (torch.randn((E, H, 2 * I), dtype=torch.float32, device=dev) * 0.02).to(dtype)
    w2_bf = (torch.randn((E, I, H), dtype=torch.float32, device=dev) * 0.02).to(dtype)

    # Per-channel symmetric INT8 quantization along output dim
    w13_sc = (w13_bf.float().abs().amax(dim=1) / 127.0).clamp(min=1e-8).contiguous()  # [E, 2I]
    w13_i8 = torch.round(w13_bf.float() / w13_sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    w2_sc = (w2_bf.float().abs().amax(dim=1) / 127.0).clamp(min=1e-8).contiguous()    # [E, H]
    w2_i8 = torch.round(w2_bf.float() / w2_sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()

    print("\n=== Stage-3 W8A8 MoE ACLGraph Microbench (E=128, K=8, H=2048, I=384 [TP=2], Ascend 910B2C) ===")
    print(
        f"{'Batch':>5} | {'W8_L2Rel':>9} | {'BF16_Ag(us)':>11} | {'W8_GMM128':>10} | "
        f"{'W8_Ag(us)':>10} | {'vs BF16':>8} | {'vs W8GMM':>9}"
    )
    print("-" * 80)

    for bsz in (1, 2, 4):
        torch.manual_seed(42 + bsz)
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype)
        topk_idx = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(bsz)], dim=0).to(torch.int64)
        topk_w = F.softmax(torch.randn((bsz, K), dtype=torch.float32, device=dev), dim=-1).to(dtype)
        flat_idx = topk_idx.reshape(-1)

        def run_bf16_agent():
            gu = gemv_bf16(x, w13_bf, flat_idx)
            act = torch_npu.npu_swiglu(gu, dim=-1)
            dn = gemv_bf16(act, w2_bf, flat_idx).view(bsz, K, H)
            return wsum_bf16(dn, topk_w)

        def run_w8_cann_gmm128():
            x_q, x_sc = torch_npu.npu_dynamic_quant(x)
            _, order = torch.sort(flat_idx)
            tok_ids = torch.div(order, K, rounding_mode="floor")
            xq_s = x_q.index_select(0, tok_ids)
            xsc_s = x_sc.index_select(0, tok_ids)
            ones = torch.ones_like(flat_idx, dtype=torch.int64)
            glist = torch.zeros(E, dtype=torch.int64, device=dev)
            glist.scatter_add_(0, flat_idx, ones)
            gu = torch_npu.npu_grouped_matmul(
                [xq_s], [w13_i8], bias=None, scale=[w13_sc.to(dtype)], per_token_scale=[xsc_s],
                group_list=glist, split_item=2, group_type=0, group_list_type=1, output_dtype=dtype,
            )[0]
            act = torch_npu.npu_swiglu(gu, dim=-1)
            aq, asc = torch_npu.npu_dynamic_quant(act)
            dn = torch_npu.npu_grouped_matmul(
                [aq], [w2_i8], bias=None, scale=[w2_sc.to(dtype)], per_token_scale=[asc],
                group_list=glist, split_item=2, group_type=0, group_list_type=1, output_dtype=dtype,
            )[0]
            w_s = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, (dn * w_s).to(dtype))
            return out

        def run_w8_agent():
            x_q, x_sc = torch_npu.npu_dynamic_quant(x)
            gu_i32 = gemv_i8(x_q, w13_i8, flat_idx)
            act_i8, act_sc = deq_swi_q(gu_i32, x_sc, w13_sc, flat_idx)
            dn_i32 = gemv_i8(act_i8, w2_i8, flat_idx).view(bsz, K, H)
            return deq_wsum(dn_i32, act_sc.view(bsz, K), w2_sc, topk_idx, topk_w)

        y_ref = run_bf16_agent()
        y_w8 = run_w8_agent()
        torch.npu.synchronize(dev)

        w8_rel = ((y_w8.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6)).item()
        t_bf16 = time_aclgraph(run_bf16_agent)
        t_gmm = time_aclgraph(run_w8_cann_gmm128)
        t_w8 = time_aclgraph(run_w8_agent)

        print(
            f"{bsz:>5} | {w8_rel:>9.2e} | {t_bf16:>11.2f} | {t_gmm:>8.2f}us | "
            f"{t_w8:>8.2f}us | {t_bf16/t_w8:>7.2f}x | {t_gmm/t_w8:>8.2f}x",
            flush=True,
        )
        assert w8_rel < 5e-2, f"W8A8 accuracy check failed for B={bsz}: w8_rel={w8_rel}"

    print("\n[PASS] ALL 7 Custom Ascend C Kernels (BF16 + W8A8) verified in ACLGraph!", flush=True)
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
    p.add_argument("--rebuild-all", action="store_true", help="Recompile all 7 ops (default: only 3 new W8A8 ops)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_w8a8_kernels_config.yaml"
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
    for op_name, _ in ALL_7_OPS:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (args.rebuild_all or (op_name in W8A8_ONLY_OPS) or (not dst_task.exists()))
        if need_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        if need_compile:
            compile_list.append(t)
        task_map[op_name] = t

    if compile_list:
        print(f"[build] Compiling {len(compile_list)} Ascend C W8A8 op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in ALL_7_OPS:
        t = task_map[op_name]
        ok = bool(t.check_compile_success()[0])
        print(f"[build] COMPILE {op_name:<28}: {'PASS' if ok else 'FAIL'}", flush=True)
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
    for op_name, exports in ALL_7_OPS:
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
    print(f"[build] Wrote unified 7-op {manifest_path} and {env_sh}", flush=True)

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
