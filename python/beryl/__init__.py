"""Beryl: Engine-agnostic, 0-ULP runtime-gated activation steering (BGA v1-v3)."""

from beryl.calibration import (
    StreamingMoments,
    calibrate_zero_fpr_threshold,
    fit_fisher_lda,
    orthogonalize_axes,
)
from beryl.format import (
    BGA_EXT_MAGIC_V3,
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_DET,
    BGA_FLAG_HAS_EXT,
    BGA_MAGIC_V1,
    BGA_MAGIC_V2,
    BGA_MAGIC_V3,
    BGA_MAX_AXES_V2,
    BGA_MAX_AXES_V3,
    AggGateSpec,
    AxisMode,
    BGASidecar,
    StageMask,
    TokenGate,
    load_bga,
    pack_axis_modes,
    save_bga,
    unpack_axis_modes,
)
from beryl.ops import (
    AggGateTracker,
    SequenceStats,
    SiteStats,
    apply_bga_sequence,
    apply_bga_site,
    spherical_coeffs,
)

__all__ = [
    "AggGateSpec",
    "AggGateTracker",
    "AxisMode",
    "BGASidecar",
    "BGA_EXT_MAGIC_V3",
    "BGA_FLAG_GATE_RELU",
    "BGA_FLAG_HAS_DET",
    "BGA_FLAG_HAS_EXT",
    "BGA_MAGIC_V1",
    "BGA_MAGIC_V2",
    "BGA_MAGIC_V3",
    "BGA_MAX_AXES_V2",
    "BGA_MAX_AXES_V3",
    "SequenceStats",
    "SiteStats",
    "StageMask",
    "StreamingMoments",
    "TokenGate",
    "apply_bga_sequence",
    "apply_bga_site",
    "calibrate_zero_fpr_threshold",
    "fit_fisher_lda",
    "load_bga",
    "orthogonalize_axes",
    "pack_axis_modes",
    "save_bga",
    "spherical_coeffs",
    "unpack_axis_modes",
]

__version__ = "0.1.0"
