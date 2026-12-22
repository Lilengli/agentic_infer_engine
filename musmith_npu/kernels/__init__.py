"""Stage-2 custom Ascend C kernel registry (populated by Agent specialization passes)."""

from __future__ import annotations

from typing import Dict, Callable, Optional

_CUSTOM_KERNELS: Dict[str, Callable] = {}


def register_kernel(name: str, fn: Callable) -> None:
    _CUSTOM_KERNELS[name] = fn


def get_kernel(name: str) -> Optional[Callable]:
    return _CUSTOM_KERNELS.get(name)


def list_kernels() -> list[str]:
    return sorted(_CUSTOM_KERNELS.keys())
