"""Stage-2 custom Ascend C kernel loader & registry for µSmith-Ascend."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional

_CUSTOM_KERNELS: Dict[str, Callable] = {}
_LOADED = False


def load_custom_kernels(manifest_path: Optional[str] = None, verbose: bool = False) -> Dict[str, Callable]:
    """Load compiled Stage-2 Ascend C kernels from manifest.json if present."""
    global _LOADED
    if _LOADED:
        return _CUSTOM_KERNELS

    if os.environ.get("MUSMITH_DISABLE_CUSTOM_KERNELS", "0") == "1":
        _LOADED = True
        return _CUSTOM_KERNELS

    mpath = Path(
        manifest_path
        or os.environ.get("MUSMITH_OPS_MANIFEST", "/tmp/musmith_ops_build/manifest.json")
    )
    if not mpath.is_file():
        _LOADED = True
        return _CUSTOM_KERNELS

    try:
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        opapi_so = meta.get("opapi_so", "")
        if opapi_so and Path(opapi_so).is_file():
            ctypes.CDLL(opapi_so, mode=ctypes.RTLD_GLOBAL)

        pybind_so = meta.get("pybind_so", "")
        if pybind_so and Path(pybind_so).is_file():
            spec = importlib.util.spec_from_file_location("musmith_kernel_gen_ops", pybind_so)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "fused_qk_norm_rope_kv_scatter"):
                _CUSTOM_KERNELS["fused_qk_norm_rope_kv_scatter"] = mod.fused_qk_norm_rope_kv_scatter
            if verbose:
                print(f"[kernels] Loaded custom Ascend C ops: {sorted(_CUSTOM_KERNELS.keys())}", flush=True)
    except Exception as e:
        if verbose:
            print(f"[kernels][WARN] Could not load custom kernels from {mpath}: {e}", flush=True)

    _LOADED = True
    return _CUSTOM_KERNELS


def get_kernel(name: str) -> Optional[Callable]:
    if not _LOADED:
        load_custom_kernels()
    return _CUSTOM_KERNELS.get(name)


def list_kernels() -> list[str]:
    if not _LOADED:
        load_custom_kernels()
    return sorted(_CUSTOM_KERNELS.keys())
