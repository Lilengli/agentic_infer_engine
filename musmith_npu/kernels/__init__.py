"""Stage-2 custom Ascend C kernel loader & registry for µSmith-Ascend (supports multi-OPP SONAME patching)."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional

_CUSTOM_KERNELS: Dict[str, Callable] = {}
_LOADED = False


# Exclude 'i' so slot_idx=18 never collides with original "libcust_opapi.so" (slot_idx=0)!
_SLOT_CHARS = "0123456789abcdefghjklmnopqrstuvwxyz"


def _load_unique_opapi(opapi_path: str, slot_idx: int) -> None:
    """Load libcust_opapi.so with a unique DT_SONAME so glibc RTLD_GLOBAL exposes all custom aclnn* ops."""
    src_p = Path(opapi_path)
    if not src_p.is_file():
        return
    if slot_idx == 0:
        ctypes.CDLL(str(src_p), mode=ctypes.RTLD_GLOBAL)
        return
    assert slot_idx < len(_SLOT_CHARS), f"Too many custom ops ({slot_idx}) for 1-char SONAME suffix"
    tag = f"libcust_opap{_SLOT_CHARS[slot_idx]}.so".encode("ascii")
    assert len(tag) == len(b"libcust_opapi.so")
    patched_p = src_p.parent / tag.decode("ascii")
    need_write = (not patched_p.is_file()) or (
        patched_p.stat().st_mtime_ns < src_p.stat().st_mtime_ns
    )
    if need_write:
        tmp_p = src_p.parent / f".{tag.decode('ascii')}.{os.getpid()}.tmp"
        tmp_p.write_bytes(src_p.read_bytes().replace(b"libcust_opapi.so", tag))
        os.replace(tmp_p, patched_p)
    ctypes.CDLL(str(patched_p), mode=ctypes.RTLD_GLOBAL)


def load_custom_kernels(manifest_path: Optional[str] = None, verbose: bool = False) -> Dict[str, Callable]:
    """Load all compiled Stage-2 Ascend C kernels listed in manifest.json."""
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
        # Support both new multi-op manifest ("ops": [...]) and legacy single-op manifest
        ops_list = meta.get("ops")
        if ops_list is None:
            ops_list = [
                {
                    "name": "FusedQkNormRopeKvScatter",
                    "opapi_so": meta.get("opapi_so", ""),
                    "pybind_so": meta.get("pybind_so", ""),
                    "exports": ["fused_qk_norm_rope_kv_scatter"],
                }
            ]

        # 1. Load all custom libcust_opapi.so libraries with distinct SONAMEs into RTLD_GLOBAL
        for idx, entry in enumerate(ops_list):
            _load_unique_opapi(entry.get("opapi_so", ""), idx)

        # 2. Load the combined pybind extension (last entry exports all custom ops!)
        combined_so = meta.get("combined_pybind_so") or ops_list[-1].get("pybind_so", "")
        if combined_so and Path(combined_so).is_file():
            spec = importlib.util.spec_from_file_location("kernel_gen_ops", combined_so)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for entry in ops_list:
                for fn_name in entry.get("exports", []):
                    if hasattr(mod, fn_name):
                        _CUSTOM_KERNELS[fn_name] = getattr(mod, fn_name)

        if verbose and _CUSTOM_KERNELS:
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
