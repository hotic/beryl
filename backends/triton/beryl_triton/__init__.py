"""Beryl Triton / PyTorch fused runtime sidecar for BGA v1 / v2 / v3."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BGARuntimeSidecar",
    "BGATable",
    "OverthinkRuntimeSidecar",
    "load_bga_tensor",
    "resolve_think_token_ids",
]


def __getattr__(name: str) -> Any:
    if name in ("BGARuntimeSidecar", "BGATable", "load_bga_tensor"):
        from beryl_triton import sidecar

        return getattr(sidecar, name)
    if name in ("OverthinkRuntimeSidecar", "resolve_think_token_ids"):
        from beryl_triton import bop_sidecar

        return getattr(bop_sidecar, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
