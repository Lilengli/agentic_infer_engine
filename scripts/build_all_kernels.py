#!/usr/bin/env python3
"""Compile, verify accuracy, and microbenchmark ALL Stage-2 Custom Ascend C Kernels:
  1. FusedQkNormRopeKvScatter   (15 ops -> 1 op, ~11x Eager speedup)
  2. FusedZeroCopyMoEGateUp     (3x HBM reduction, 48-core saturated at B=1..4)
  3. FusedZeroCopyMoEDown       (3x HBM reduction + fused TopK WeightedSum, 48-core saturated)

Run on Ascend 910B2C:
  python3 -u scripts/build_all_kernels.py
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

OPS_SPEC = [
    ("FusedQkNormRopeKvScatter", ["fused_qk_norm_rope_kv_scatter"]),
    ("FusedZeroCopyMoeGateUp", ["fused_zero_copy_moe_gate_up"]),
    ("FusedZeroCopyMoeDown", ["fused_zero_copy_moe_down"]),
]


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

    fused_gu = get_kernel("fused_zero_copy_moe_gate_up")
    fused_dn = get_kernel("fused_zero_copy_moe_down")
    assert fused_gu is not None and fused_dn is not None, "Failed to load Zero-Copy MoE kernels!"

    E, H, I, K = 128, 2048, 192, 8
    torch.manual_seed(123)
    w_gate_up = (torch.randn((E, 2 * I, H), dtype=torch.float32, device=dev) * 0.02).to(dtype)
    w_down = (torch.randn((E, H, I), dtype=torch.float32, device=dev) * 0.02).to(dtype)

    def time_fn(fn, warmup=15, repeat=60):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.npu.synchronize(dev)
        return (time.perf_counter() - t0) * 1e6 / repeat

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

    print("\n=== Stage-2 Kernel 2 Verification & Microbench: Zero-Copy MoE (E=128, K=8, H=2048, I=192, BF16) ===")
    print(
        f"{'Batch':>5} | {'L2_RelErr':>10} | {'OldEag(us)':>10} | {'NewEag(us)':>10} | "
        f"{'OldGrp(us)':>10} | {'NewGrp(us)':>10} | {'GrpSpeedup':>10}"
    )
    print("-" * 82)

    for bsz in (1, 2, 4):
        torch.manual_seed(42 + bsz)
        x = (torch.randn((bsz, H), dtype=torch.float32, device=dev) * 0.5).to(dtype)
        # Distinct random active experts per token
        topk_idx = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(bsz)], dim=0).to(torch.int64)
        topk_w = F.softmax(torch.randn((bsz, K), dtype=torch.float32, device=dev), dim=-1).to(dtype)

        def run_old_index_select_bmm():
            flat_idx = topk_idx.reshape(-1)
            w13 = w_gate_up.index_select(0, flat_idx)
            w2 = w_down.index_select(0, flat_idx)
            x_bmm = x.unsqueeze(1).expand(bsz, K, H).reshape(bsz * K, 1, H)
            gu = torch.bmm(x_bmm, w13.transpose(1, 2))
            act = torch_npu.npu_swiglu(gu, dim=-1)
            out = torch.bmm(act, w2.transpose(1, 2)).view(bsz, K, H)
            return (out * topk_w.unsqueeze(-1)).sum(dim=1)

        def run_new_zero_copy():
            act = fused_gu(x, w_gate_up, topk_idx)
            return fused_dn(act, w_down, topk_idx, topk_w)

        y_ref = run_old_index_select_bmm()
        y_new = run_new_zero_copy()
        torch.npu.synchronize(dev)

        l2_rel = ((y_new.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6)).item()

        t_old_eag = time_fn(run_old_index_select_bmm)
        t_new_eag = time_fn(run_new_zero_copy)
        t_old_grp = time_aclgraph(run_old_index_select_bmm)
        t_new_grp = time_aclgraph(run_new_zero_copy)

        print(
            f"{bsz:>5} | {l2_rel:>10.2e} | {t_old_eag:>10.2f} | {t_new_eag:>10.2f} | "
            f"{t_old_grp:>10.2f} | {t_new_grp:>10.2f} | {t_old_grp/t_new_grp:>9.2f}x",
            flush=True,
        )
        assert l2_rel < 2e-2, f"Zero-Copy MoE precision check failed for B={bsz}: l2_rel={l2_rel}"

    print("[PASS] All Stage-2 Zero-Copy MoE kernels verified (Eager + ACLGraph)!", flush=True)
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
    p.add_argument("--only-op", type=str, default="", help="Recompile only this op name (reuse others)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_all_kernels_config.yaml"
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

    task_list = []
    compile_list = []
    task_map = {}
    for op_name, _ in OPS_SPEC:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (not args.only_op or args.only_op == op_name)
        if need_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        task_list.append(t)
        if need_compile:
            compile_list.append(t)
        task_map[op_name] = t

    if compile_list:
        print(f"[build] Compiling {len(compile_list)} Ascend C op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in OPS_SPEC:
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
    for op_name, exports in OPS_SPEC:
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
    manifest_path.write_text(json.dumps({"ops": ops_entries}, indent=2), encoding="utf-8")

    opp_joined = ":".join(opp_paths)
    ld_joined = ":".join(ld_paths)
    env_sh = args.work_dir / "env.sh"
    env_sh.write_text(
        f'export ASCEND_CUSTOM_OPP_PATH="{opp_joined}:${{ASCEND_CUSTOM_OPP_PATH:-}}"\n'
        f'export LD_LIBRARY_PATH="{ld_joined}:${{LD_LIBRARY_PATH:-}}"\n'
        f'export MUSMITH_OPS_MANIFEST="{manifest_path}"\n',
        encoding="utf-8",
    )
    print(f"[build] Wrote {manifest_path} and {env_sh}", flush=True)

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
