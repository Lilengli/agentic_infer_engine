#!/usr/bin/env python3
"""Compile, verify accuracy, and microbenchmark Stage-2 Kernel 1 (FusedQkNormRopeKvScatter).

Run on Ascend 910B2C:
  python3 -u scripts/build_and_verify_kernel1.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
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

OP_NAME = "FusedQkNormRopeKvScatter"


def tail_file(path: str, max_lines: int = 80) -> str:
    p = Path(path)
    if not p.is_file():
        return f"(log file not found: {path})"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _run_verify_worker(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    opapi = manifest.get("opapi_so", "")
    if opapi and Path(opapi).is_file():
        ctypes.CDLL(opapi, mode=ctypes.RTLD_GLOBAL)

    import torch
    import torch_npu  # noqa: F401
    from musmith_npu.attention import RotaryEmbedding, apply_rotary_pos_emb, rms_norm

    spec = importlib.util.spec_from_file_location("kernel_gen_ops", manifest["pybind_so"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fused_fn = mod.fused_qk_norm_rope_kv_scatter

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    q_heads = 8
    kv_heads = 1
    head_dim = 128
    max_seq_len = 4096
    eps = 1e-6

    rotary = RotaryEmbedding(head_dim, max_seq_len, 1000000.0, dtype, dev)
    qw = (torch.randn(head_dim, dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype)
    kw = (torch.randn(head_dim, dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype)

    def time_fn(fn, warmup=20, repeat=100):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.npu.synchronize(dev)
        return (time.perf_counter() - t0) * 1e6 / repeat

    print(f"\n=== Stage-2 Kernel 1 Verification & Microbench: {OP_NAME} (BF16, TP=4 slice, Ascend 910B2C) ===")
    print(f"{'Batch':>5} | {'Pos':>5} | {'Q_L2Rel':>9} | {'Q_MaxAbs':>9} | {'K_L2Rel':>9} | {'V_MaxAbs':>9} | {'Unfused(us)':>11} | {'Fused(us)':>10} | {'Speedup':>8}")
    print("-" * 98)

    for bsz, pos_val in [(1, 1024), (2, 1024), (4, 1024)]:
        torch.manual_seed(42 + bsz)
        qkv = (torch.randn((bsz, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.float32, device=dev) * 0.5).to(dtype)
        pos_idx = torch.tensor([pos_val], dtype=torch.int64, device=dev)

        k_ref = torch.zeros((bsz, kv_heads, max_seq_len, head_dim), dtype=dtype, device=dev)
        v_ref = torch.zeros((bsz, kv_heads, max_seq_len, head_dim), dtype=dtype, device=dev)
        k_ag = torch.zeros_like(k_ref)
        v_ag = torch.zeros_like(v_ref)

        def run_unfused():
            q, k, v = torch.split(qkv, [q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim], dim=-1)
            cos, sin = rotary.get_cos_sin_decode(pos_idx)
            q_h = rms_norm(q.view(bsz, 1, q_heads, head_dim), qw, eps).transpose(1, 2)
            k_h = rms_norm(k.view(bsz, 1, kv_heads, head_dim), kw, eps).transpose(1, 2)
            v_h = v.view(bsz, 1, kv_heads, head_dim).transpose(1, 2)
            q_r, k_r = apply_rotary_pos_emb(q_h, k_h, cos, sin)
            k_ref.index_copy_(2, pos_idx, k_r)
            v_ref.index_copy_(2, pos_idx, v_h)
            return q_r

        def run_fused():
            return fused_fn(qkv, qw, kw, rotary.cos_cache, rotary.sin_cache, pos_idx, k_ag, v_ag)

        q_ref = run_unfused()
        q_ag = run_fused()
        torch.npu.synchronize(dev)

        q_diff = (q_ag.float() - q_ref.float())
        q_l2_rel = (q_diff.norm() / q_ref.float().norm().clamp(min=1e-6)).item()
        q_max_abs = q_diff.abs().max().item()
        k_diff = (k_ag[:, :, pos_val, :].float() - k_ref[:, :, pos_val, :].float())
        k_l2_rel = (k_diff.norm() / k_ref[:, :, pos_val, :].float().norm().clamp(min=1e-6)).item()
        v_abs = (v_ag[:, :, pos_val, :].float() - v_ref[:, :, pos_val, :].float()).abs().max().item()

        t_unfused = time_fn(run_unfused)
        t_fused = time_fn(run_fused)
        print(
            f"{bsz:>5} | {pos_val:>5} | {q_l2_rel:>9.2e} | {q_max_abs:>9.2e} | {k_l2_rel:>9.2e} | {v_abs:>9.2e} | "
            f"{t_unfused:>11.2f} | {t_fused:>10.2f} | {t_unfused/t_fused:>7.2f}x",
            flush=True,
        )
        assert q_l2_rel < 1e-2 and k_l2_rel < 1e-2 and v_abs < 1e-5, (
            f"Precision check failed for B={bsz}: q_l2_rel={q_l2_rel}, q_max_abs={q_max_abs}, k_l2_rel={k_l2_rel}, v_abs={v_abs}"
        )

    print("[PASS] Stage-2 Kernel 1 verified & ready for 4-card Qwen3-30B-A3B engine!", flush=True)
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
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_kernel1_config.yaml"
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 1\n'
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

    src_task = ROOT / "csrc" / OP_NAME
    dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / OP_NAME
    if not args.skip_compile:
        if dst_task.exists():
            shutil.rmtree(dst_task)
        shutil.copytree(src_task, dst_task)

    task = TaskObject(str(dst_task.resolve()), sample_id=0)
    if not args.skip_compile:
        print(f"[build] Compiling {OP_NAME} via Ascend C msopgen...", flush=True)
        batch_compile([task])

    ok = bool(task.check_compile_success()[0])
    print(f"[build] COMPILE {OP_NAME}: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        print(f"--- Compile log tail ({task.compile_log_path}) ---", flush=True)
        print(tail_file(task.compile_log_path, 80), flush=True)
        os.chdir(old_cwd)
        return 1

    os.chdir(old_cwd)

    lib_path = task.find_custom_lib_path(task.src_path)
    opapi_so = str((Path(lib_path) / "op_api" / "lib" / "libcust_opapi.so").resolve())
    so_matches = sorted(Path(task.build_path).glob("kernel_gen_ops.*.so"))
    if not so_matches:
        raise RuntimeError(f"Missing kernel_gen_ops.*.so in {task.build_path}")
    pybind_so = str(so_matches[0].resolve())

    manifest_path = args.work_dir / "manifest.json"
    manifest = {
        "opp_path": str(Path(lib_path).resolve()),
        "ld_path": str((Path(lib_path) / "op_api" / "lib").resolve()),
        "opapi_so": opapi_so,
        "pybind_so": pybind_so,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    env_sh = args.work_dir / "env.sh"
    env_sh.write_text(
        f'export ASCEND_CUSTOM_OPP_PATH="{manifest["opp_path"]}:${{ASCEND_CUSTOM_OPP_PATH:-}}"\n'
        f'export LD_LIBRARY_PATH="{manifest["ld_path"]}:${{LD_LIBRARY_PATH:-}}"\n'
        f'export MUSMITH_OPS_MANIFEST="{manifest_path}"\n',
        encoding="utf-8",
    )
    print(f"[build] Wrote {manifest_path} and {env_sh}", flush=True)

    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = manifest["opp_path"] + (
        ":" + env["ASCEND_CUSTOM_OPP_PATH"] if env.get("ASCEND_CUSTOM_OPP_PATH") else ""
    )
    env["LD_LIBRARY_PATH"] = manifest["ld_path"] + (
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
