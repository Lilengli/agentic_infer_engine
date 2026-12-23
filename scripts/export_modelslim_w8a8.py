#!/usr/bin/env python3
"""Streaming Real-Weight ModelSlim W8A8_DYNAMIC Checkpoint Exporter for vLLM-Ascend & µSmith-Ascend.

Solves Fairness Gap P0 #3 (eliminating `--load-format dummy` random weights in vLLM-Ascend W8A8!):
  - Streams BF16 safetensors shard-by-shard (~2-4 GB host RAM peak, ~30-60s for Qwen3-30B-A3B).
  - Applies the EXACT same per-output-channel symmetric INT8 quantization as `musmith_npu/weights.py`:
      scale = (w.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
      w_i8  = round(w.float() / scale).clamp(-127, 127).to(int8)
      offset = zeros_like(scale)
  - Writes a native ModelSlim `W8A8_DYNAMIC` directory (`quant_model_description.json` +
    `model.safetensors.index.json` + sharded INT8 `.safetensors` + symlinked config/tokenizer)
    directly loadable by BOTH:
      1. `vllm serve <dst> --quantization ascend` (NO `--load-format dummy`!), AND
      2. `musmith-ascend` (`musmith_npu/weights.py` loads INT8 + `weight_scale` bit-identically!).

Quantization Scope Options (`--scope`):
  - `hybrid` (default): 100% apples-to-apples scope parity with µSmith-Ascend Hybrid W8A8!
      * MoE experts (`*.mlp.experts.*.{gate,up,down}_proj.weight`) -> `W8A8_DYNAMIC`
      * Attention (`self_attn.{q,k,v,o}_proj.weight`), router gate, norms, embed, lm_head -> `FLOAT`
  - `full`: Standard ModelSlim W8A8_DYNAMIC scope
      * MoE experts AND Attention (`self_attn.{q,k,v,o}_proj.weight`) -> `W8A8_DYNAMIC`
      * Router gate, norms, embed, lm_head -> `FLOAT`

Usage on Ascend 910B2C:
  python3 scripts/export_modelslim_w8a8.py \
      --src /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
      --dst /tmp/qwen3_30b_a3b_w8a8_hybrid \
      --scope hybrid

  # Then launch REAL-WEIGHT vllm-ascend (zero --load-format dummy!):
  vllm serve /tmp/qwen3_30b_a3b_w8a8_hybrid --quantization ascend --tensor-parallel-size 1 ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


_EXPERT_PROJ_RE = re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$")
_ATTN_PROJ_RE = re.compile(r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$")


def should_quantize_key(key: str, scope: str) -> bool:
    if _EXPERT_PROJ_RE.match(key):
        return True
    if scope == "full" and _ATTN_PROJ_RE.match(key):
        return True
    return False


def quantize_weight_per_channel_sym(
    w_nk: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 quantization: [N, K] -> (int8 [N, K], scale [N, 1], offset [N, 1]).

    Matches `musmith_npu.weights._quantize_nk_to_kn_int8` bit-for-bit!
    """
    wf = w_nk.float()
    scale = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(wf / scale).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    w_scale = scale.to(dtype=scale_dtype).contiguous()
    w_offset = torch.zeros_like(w_scale)
    return w_i8, w_scale, w_offset


def export_modelslim_w8a8(
    src_dir: Path,
    dst_dir: Path,
    scope: str = "hybrid",
    scale_dtype_str: str = "float32",
    verbose: bool = True,
) -> Dict[str, object]:
    """Stream-convert a HuggingFace BF16 safetensors checkpoint into a ModelSlim W8A8_DYNAMIC directory."""
    t0 = time.perf_counter()
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    scale_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[scale_dtype_str]

    index_path = src_dir / "model.safetensors.index.json"
    shard_to_keys: Dict[str, List[str]] = defaultdict(list)

    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        for k, shard_name in index_data["weight_map"].items():
            shard_to_keys[shard_name].append(k)
        shard_names = sorted(shard_to_keys.keys())
    else:
        single = src_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No safetensors index or model.safetensors found in {src_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as sf:
            shard_to_keys[single.name] = list(sf.keys())
        shard_names = [single.name]

    quant_desc: Dict[str, str] = {"model_quant_type": "W8A8_DYNAMIC"}
    new_weight_map: Dict[str, str] = {}
    total_size_bytes = 0
    num_quant_tensors = 0
    num_float_tensors = 0

    for s_idx, shard_name in enumerate(shard_names, start=1):
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as sf:
            for key in shard_to_keys[shard_name]:
                tensor = sf.get_tensor(key)
                if should_quantize_key(key, scope):
                    w_i8, w_scale, w_offset = quantize_weight_per_channel_sym(
                        tensor, scale_dtype=scale_dtype
                    )
                    base = key[: -len(".weight")]
                    k_scale = f"{base}.weight_scale"
                    k_offset = f"{base}.weight_offset"

                    out_tensors[key] = w_i8
                    out_tensors[k_scale] = w_scale
                    out_tensors[k_offset] = w_offset

                    quant_desc[key] = "W8A8_DYNAMIC"
                    quant_desc[k_scale] = "W8A8_DYNAMIC"
                    quant_desc[k_offset] = "W8A8_DYNAMIC"

                    new_weight_map[key] = shard_name
                    new_weight_map[k_scale] = shard_name
                    new_weight_map[k_offset] = shard_name
                    num_quant_tensors += 1
                else:
                    out_tensors[key] = tensor.contiguous()
                    quant_desc[key] = "FLOAT"
                    new_weight_map[key] = shard_name
                    num_float_tensors += 1

        for t in out_tensors.values():
            total_size_bytes += t.numel() * t.element_size()

        out_shard_path = dst_dir / shard_name
        save_file(out_tensors, str(out_shard_path))
        if verbose:
            elapsed = time.perf_counter() - t0
            print(
                f"[export][{s_idx:>2}/{len(shard_names)}] Wrote {shard_name} "
                f"(quant={num_quant_tensors}, float={num_float_tensors}, {total_size_bytes / 1e9:.2f} GB, {elapsed:.1f}s)",
                flush=True,
            )

    # Write model.safetensors.index.json (when sharded or always for consistency)
    if len(shard_names) > 1 or index_path.is_file():
        out_index = {
            "metadata": {"total_size": total_size_bytes},
            "weight_map": new_weight_map,
        }
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(out_index, indent=2, sort_keys=True), encoding="utf-8"
        )

    # Write ModelSlim quant_model_description.json (read by vllm-ascend AscendModelSlimConfig!)
    (dst_dir / "quant_model_description.json").write_text(
        json.dumps(quant_desc, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Symlink config, tokenizer, and auxiliary JSON/TXT files (never symlink old safetensors/index)
    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name in (
            "model.safetensors.index.json",
            "quant_model_description.json",
        ):
            continue
        dst_item = dst_dir / item.name
        if dst_item.exists() or dst_item.is_symlink():
            dst_item.unlink()
        os.symlink(str(item), str(dst_item))

    summary = {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "scope": scope,
        "scale_dtype": scale_dtype_str,
        "num_quant_tensors": num_quant_tensors,
        "num_float_tensors": num_float_tensors,
        "total_size_gb": total_size_bytes / 1e9,
        "elapsed_s": time.perf_counter() - t0,
    }
    if verbose:
        print(
            f"\n[export] DONE! Scope={scope.upper()}, quantized={num_quant_tensors} tensors, "
            f"float={num_float_tensors} tensors, total={summary['total_size_gb']:.2f} GB "
            f"in {summary['elapsed_s']:.1f}s -> {dst_dir}",
            flush=True,
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export real BF16 Qwen3-30B-A3B to ModelSlim W8A8_DYNAMIC for fair vllm-ascend comparison."
    )
    parser.add_argument("--src", type=Path, required=True, help="Source BF16 HF safetensors directory")
    parser.add_argument("--dst", type=Path, required=True, help="Destination ModelSlim W8A8_DYNAMIC directory")
    parser.add_argument(
        "--scope",
        type=str,
        default="hybrid",
        choices=["hybrid", "full"],
        help="'hybrid' = MoE W8A8 + Attn/LMHead BF16 (exact parity with µSmith-Ascend); 'full' = MoE + Attn W8A8",
    )
    parser.add_argument(
        "--scale-dtype",
        type=str,
        default="float32",
        choices=["float32", "bfloat16"],
        help="Dtype for weight_scale and weight_offset (ModelSlim default: float32)",
    )
    args = parser.parse_args()
    export_modelslim_w8a8(args.src, args.dst, scope=args.scope, scale_dtype_str=args.scale_dtype, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
