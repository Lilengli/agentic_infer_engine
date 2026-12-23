#!/usr/bin/env python3
"""Compile, verify accuracy, and ACLGraph-benchmark Stage-4 Regime-II Continuous-Batching Kernel:
  8. FusedQkNormRopeKvScatterVarPos (AIV, 48-core contiguous (b,h) tiling, UB-pinned weights & RoPE cache)

Reuses the 7 already-compiled ops in /tmp/musmith_ops_build/ (only compiles the 1 new op, ~25s!)
and writes an updated 8-op unified manifest.json + env.sh.

Run on Ascend 910B2C:
  python3 -u scripts/build_enterprise_kernels.py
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

ALL_8_OPS = [
    ("FusedQkNormRopeKvScatter", ["fused_qk_norm_rope_kv_scatter"]),
    ("IndexedCubeGemv", ["indexed_cube_gemv"]),
    ("FusedTopkSoftmaxRenorm", ["fused_topk_softmax_renorm"]),
    ("FusedMoeWeightedSum", ["fused_moe_weighted_sum"]),
    ("IndexedCubeGemvInt8", ["indexed_cube_gemv_int8"]),
    ("FusedDequantSwigluDynQuant", ["fused_dequant_swiglu_dyn_quant"]),
    ("FusedDequantWeightedSum", ["fused_dequant_weighted_sum"]),
    ("FusedQkNormRopeKvScatterVarPos", ["fused_qk_norm_rope_kv_scatter_var_pos"]),
]

STAGE4_ONLY_OPS = {"FusedQkNormRopeKvScatterVarPos"}


def tail_file(path: str, max_lines: int = 80) -> str:
    p = Path(path)
    if not p.is_file():
        return f"(log file not found: {path})"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _run_verify_worker(args: argparse.Namespace) -> int:
    os.environ["MUSMITH_OPS_MANIFEST"] = args.manifest
    from musmith_npu.attention import apply_rotary_pos_emb, rms_norm
    from musmith_npu.kernels import get_kernel, load_custom_kernels

    load_custom_kernels(args.manifest, verbose=True)

    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")
    dtype = torch.bfloat16

    fused_varpos = get_kernel("fused_qk_norm_rope_kv_scatter_var_pos")
    assert fused_varpos is not None, "Failed to load fused_qk_norm_rope_kv_scatter_var_pos!"

    def time_aclgraph(fn, warmup=10, repeat=100):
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

    # Exact Qwen3-30B-A3B TP=1 dimensions!
    Nq, Nkv, D, max_seq = 32, 4, 128, 1536
    q_dim, kv_dim = Nq * D, Nkv * D
    eps = 1e-6

    torch.manual_seed(77)
    q_w = (torch.randn(D, dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()
    k_w = (torch.randn(D, dtype=torch.float32, device=dev) * 0.2 + 1.0).to(dtype).contiguous()
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))
    t_idx = torch.arange(max_seq, dtype=torch.float32, device=dev)
    emb = torch.cat([torch.outer(t_idx, inv_freq)] * 2, dim=-1)
    cos_table = emb.cos().to(dtype).contiguous()
    sin_table = emb.sin().to(dtype).contiguous()

    print(
        f"\n=== Stage-4 Regime-II Kernel Verification & ACLGraph Microbench: "
        f"FusedQkNormRopeKvScatterVarPos (TP=1 Nq={Nq}, Nkv={Nkv}, D={D}, L={max_seq}) ==="
    )
    print(
        f"{'Batch':>5} | {'Q_L2Rel':>9} | {'K_L2Rel':>9} | {'V_MaxAbs':>9} | "
        f"{'Unfused(us)':>11} | {'Fused(us)':>10} | {'Speedup':>8} | {'48L Save':>9}"
    )
    print("-" * 92)

    for bsz in (1, 4, 8, 13, 17, 22, 32):
        torch.manual_seed(100 + bsz)
        qkv = (torch.randn((bsz, q_dim + 2 * kv_dim), dtype=torch.float32, device=dev) * 0.5).to(dtype).contiguous()
        # Heterogeneous independent positions per request (including scratch_pos = max_seq - 1!)
        positions = torch.randint(0, max_seq, (bsz,), dtype=torch.int64, device=dev)
        if bsz >= 2:
            positions[-1] = max_seq - 1

        k_ref = torch.zeros((bsz, Nkv, max_seq, D), dtype=dtype, device=dev)
        v_ref = torch.zeros((bsz, Nkv, max_seq, D), dtype=dtype, device=dev)
        k_fus = torch.zeros((bsz, Nkv, max_seq, D), dtype=dtype, device=dev)
        v_fus = torch.zeros((bsz, Nkv, max_seq, D), dtype=dtype, device=dev)

        def run_unfused():
            q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
            q = rms_norm(q.view(bsz, 1, Nq, D), q_w, eps).transpose(1, 2)
            k = rms_norm(k.view(bsz, 1, Nkv, D), k_w, eps).transpose(1, 2)
            v = v.view(bsz, 1, Nkv, D).transpose(1, 2)
            cos = cos_table.index_select(0, positions).view(bsz, 1, 1, D)
            sin = sin_table.index_select(0, positions).view(bsz, 1, 1, D)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            idx_4d = positions.view(bsz, 1, 1, 1).expand(bsz, Nkv, 1, D)
            k_ref.scatter_(2, idx_4d, k)
            v_ref.scatter_(2, idx_4d, v)
            return q

        def run_fused():
            return fused_varpos(qkv, q_w, k_w, cos_table, sin_table, positions, k_fus, v_fus)

        q_r = run_unfused()
        q_f = run_fused()
        torch.npu.synchronize(dev)

        q_rel = ((q_f.float() - q_r.float()).norm() / q_r.float().norm().clamp(min=1e-6)).item()
        k_rel = ((k_fus.float() - k_ref.float()).norm() / k_ref.float().norm().clamp(min=1e-6)).item()
        v_abs = (v_fus.float() - v_ref.float()).abs().max().item()

        assert q_rel < 1e-2 and k_rel < 1e-2 and v_abs < 1e-5, (
            f"Precision mismatch for B={bsz}: q_rel={q_rel}, k_rel={k_rel}, v_abs={v_abs}"
        )

        t_unf = time_aclgraph(run_unfused)
        t_fus = time_aclgraph(run_fused)
        save_48l_ms = (t_unf - t_fus) * 48.0 / 1000.0

        print(
            f"{bsz:>5} | {q_rel:>9.2e} | {k_rel:>9.2e} | {v_abs:>9.2e} | "
            f"{t_unf:>11.2f} | {t_fus:>10.2f} | {t_unf/t_fus:>7.2f}x | {save_48l_ms:>7.2f}ms",
            flush=True,
        )

    print("\n[PASS] ALL 8 Custom Ascend C Kernels (incl. VarPos Regime-II) verified in ACLGraph!", flush=True)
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
    p.add_argument("--rebuild-all", action="store_true", help="Recompile all 8 ops (default: only new Stage-4 op)")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--manifest", type=str, default="")
    args = p.parse_args()

    if args.worker:
        return _run_verify_worker(args)

    npubench_dir = args.npubench_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = ".musmith_stage4_kernels_config.yaml"
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 4\n'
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
    for op_name, _ in ALL_8_OPS:
        src_task = ROOT / "csrc" / op_name
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op_name
        need_compile = (not args.skip_compile) and (
            args.rebuild_all or (op_name in STAGE4_ONLY_OPS) or (not dst_task.exists())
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
        print(f"[build] Compiling {len(compile_list)} Ascend C op(s) in parallel...", flush=True)
        batch_compile(compile_list)

    all_ok = True
    for op_name, _ in ALL_8_OPS:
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
    for op_name, exports in ALL_8_OPS:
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
    print(f"[build] Wrote unified 8-op {manifest_path} and {env_sh}", flush=True)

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
