"""Beryl Triton / PyTorch fused runtime sidecar for BGA v1 / v2 / v3."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BGARuntimeSidecar",
    "BGATable",
    "BerylHFHandle",
    "LowRankRuntime",
    "LowRankSiteModule",
    "OverthinkRuntimeSidecar",
    "attach_hf_model",
    "launch_lowrank_orthorot_inplace",
    "launch_lowrank_silu_inplace",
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
    if name in (
        "LowRankRuntime",
        "LowRankSiteModule",
        "launch_lowrank_orthorot_inplace",
        "launch_lowrank_silu_inplace",
    ):
        from beryl_triton import lowrank

        return getattr(lowrank, name)
    if name in ("BerylHFHandle", "attach_hf_model"):
        from beryl_triton import hf_runtime

        return getattr(hf_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
