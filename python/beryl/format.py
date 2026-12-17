"""Wire-compatible binary codec for BGA (Beryl Gated Activation) v1 / v2 / v3 sidecars."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
import hashlib
from pathlib import Path
import struct
from typing import Sequence

import numpy as np

BGA_MAGIC_V1 = 0x31414742  # "BGA1"
BGA_MAGIC_V2 = 0x32414742  # "BGA2"
BGA_MAGIC_V3 = 0x33414742  # "BGA3"
BGA_VALID_MAGICS = (BGA_MAGIC_V1, BGA_MAGIC_V2, BGA_MAGIC_V3)

BGA_EXT_MAGIC_V3 = 0x33584742  # "BGX3"
BGA_EXT_VERSION = 1

BGA_FLAG_HAS_DET = 1 << 0
BGA_FLAG_GATE_RELU = 1 << 1
BGA_FLAG_HAS_EXT = 1 << 2
BGA_FLAG_HAS_BOP = 1 << 3
BGA_FLAG_HAS_BRL = 1 << 4
BGA_PROBE_TAIL_FLAGS = BGA_FLAG_HAS_BOP
BGA_CONTAINER_TAIL_FLAGS = BGA_FLAG_HAS_BOP | BGA_FLAG_HAS_BRL
BGA_SUPPORTED_FLAGS = (
    BGA_FLAG_HAS_DET
    | BGA_FLAG_GATE_RELU
    | BGA_FLAG_HAS_EXT
    | BGA_FLAG_HAS_BOP
    | BGA_FLAG_HAS_BRL
)

BGA_MAX_AXES_V2 = 4
BGA_MAX_AXES_V3 = 8


class AxisMode(IntEnum):
    """Per-axis 2-bit steering operator mode encoded in BGA3 hdr[7]."""

    LINEAR = 0
    SPHERICAL = 1
    LINEAR_THINK_ONLY = 2
    SPHERICAL_THINK_ONLY = 3

    @property
    def is_spherical(self) -> bool:
        return bool(int(self) & 1)

    @property
    def think_only(self) -> bool:
        return bool(int(self) & 2)


class StageMask(IntFlag):
    """Explicit generation stage allowlist used by BGA3 extension metadata."""

    NONE = 0x00
    PREFILL = 0x01
    THINK = 0x02
    ANSWER = 0x04
    DECODE = THINK | ANSWER
    ALL = PREFILL | THINK | ANSWER


class TokenGate(IntFlag):
    """Per-token uint8 gate bitmask passed into BGA runtime kernels."""

    BYPASS = 0x00
    ENABLE = 0x01
    IN_THINK = 0x02
    IN_PREFILL = 0x04
    IN_ANSWER = 0x08


@dataclass
class AggGateSpec:
    """Cross-layer multi-site and EMA gating definition for a BGA3 axis."""

    axis_id: int
    tap_sites: np.ndarray  # [K] uint32
    tap_mu: np.ndarray  # [K] float32
    tap_inv_sd: np.ndarray  # [K] float32
    ema_alpha: float = 0.25
    agg_thresh: float = 2.0
    k_consec: int = 1
    decay_rate: int = 1

    def __post_init__(self) -> None:
        self.tap_sites = np.ascontiguousarray(self.tap_sites, dtype=np.uint32)
        self.tap_mu = np.ascontiguousarray(self.tap_mu, dtype=np.float32)
        self.tap_inv_sd = np.ascontiguousarray(self.tap_inv_sd, dtype=np.float32)

    def validate(self, n_sites: int, n_axes: int) -> None:
        if not (0 <= self.axis_id < n_axes):
            raise ValueError(f"AggGateSpec axis_id={self.axis_id} out of range [0, {n_axes})")
        if self.tap_sites.ndim != 1 or self.tap_sites.size == 0:
            raise ValueError("AggGateSpec tap_sites must be a non-empty 1D array")
        if self.tap_mu.shape != self.tap_sites.shape or self.tap_inv_sd.shape != self.tap_sites.shape:
            raise ValueError("AggGateSpec tap_mu and tap_inv_sd must match tap_sites shape")
        if np.any(self.tap_sites >= n_sites):
            raise ValueError(f"AggGateSpec tap_sites contains site >= {n_sites}")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha}")
        if self.k_consec < 1 or self.decay_rate < 1:
            raise ValueError("k_consec and decay_rate must be >= 1")
        if not (
            np.all(np.isfinite(self.tap_mu))
            and np.all(np.isfinite(self.tap_inv_sd))
            and np.isfinite(self.agg_thresh)
        ):
            raise ValueError("AggGateSpec contains non-finite floating-point values")


def pack_axis_modes(modes: Sequence[AxisMode | int]) -> int:
    """Pack up to 8 per-axis 2-bit mode codes into a uint32 word."""
    if len(modes) > BGA_MAX_AXES_V3:
        raise ValueError(f"Cannot pack {len(modes)} axis modes (max {BGA_MAX_AXES_V3})")
    word = 0
    for idx, mode in enumerate(modes):
        val = int(mode)
        if not (0 <= val <= 3):
            raise ValueError(f"Invalid axis mode {val} at axis {idx}; expected 0..3")
        word |= val << (2 * idx)
    return word


def unpack_axis_modes(word: int, n_axes: int) -> list[AxisMode]:
    """Unpack n_axes 2-bit mode codes from a uint32 header word."""
    if not (1 <= n_axes <= BGA_MAX_AXES_V3):
        raise ValueError(f"Invalid n_axes={n_axes}")
    return [AxisMode((word >> (2 * idx)) & 0x3) for idx in range(n_axes)]


def pack_stage_masks(masks: Sequence[StageMask | int] | None, n_axes: int) -> int:
    """Pack up to 8 per-axis 3-bit StageMask codes into one uint32 (4 bits per axis)."""
    if not (1 <= n_axes <= BGA_MAX_AXES_V3):
        raise ValueError(f"Invalid n_axes={n_axes}")
    word = 0
    for idx in range(BGA_MAX_AXES_V3):
        if masks is not None and idx < len(masks):
            val = int(masks[idx]) & 0x7
        else:
            val = int(StageMask.ALL)
        word |= val << (4 * idx)
    return word


def unpack_stage_masks(word: int, n_axes: int) -> list[StageMask]:
    """Unpack n_axes 3-bit StageMask codes from a packed uint32 word."""
    if not (1 <= n_axes <= BGA_MAX_AXES_V3):
        raise ValueError(f"Invalid n_axes={n_axes}")
    return [StageMask((word >> (4 * idx)) & 0x7) for idx in range(n_axes)]


@dataclass
class BGASidecar:
    """In-memory representation of a BGA v1 / v2 / v3 sidecar."""

    version: int
    n_layers: int
    n_embd: int
    params4: np.ndarray  # [2*L, A, 4] float32: (w, c, floor, thresh)
    dir_v: np.ndarray  # [2*L, A, N] float32
    det_v: np.ndarray | None = None  # [2*L, A, N] float32 or None
    flags: int | None = None
    gen: int = 1
    axis_modes: list[AxisMode] = field(default_factory=list)
    axis_stage_masks: list[StageMask] | None = None
    agg_gates: list[AggGateSpec] = field(default_factory=list)
    magic: int = BGA_MAGIC_V1

    def __post_init__(self) -> None:
        self.params4 = np.ascontiguousarray(self.params4, dtype=np.float32)
        self.dir_v = np.ascontiguousarray(self.dir_v, dtype=np.float32)
        if self.det_v is not None:
            self.det_v = np.ascontiguousarray(self.det_v, dtype=np.float32)

        n_axes = self.params4.shape[1] if self.params4.ndim == 3 else 1
        if not self.axis_modes:
            self.axis_modes = [AxisMode.LINEAR] * n_axes
        else:
            self.axis_modes = [AxisMode(int(m)) for m in self.axis_modes]

        if self.axis_stage_masks is not None:
            self.axis_stage_masks = [StageMask(int(m)) for m in self.axis_stage_masks]

        if self.flags is None:
            f = BGA_FLAG_GATE_RELU
            if self.det_v is not None:
                f |= BGA_FLAG_HAS_DET
            if self.has_extension:
                f |= BGA_FLAG_HAS_EXT
            self.flags = f
        elif self.has_extension:
            self.flags |= BGA_FLAG_HAS_EXT

        self.validate()

    @property
    def n_sites(self) -> int:
        return 2 * self.n_layers

    @property
    def n_axes(self) -> int:
        return int(self.params4.shape[1])

    @property
    def has_det(self) -> bool:
        return bool((self.flags or 0) & BGA_FLAG_HAS_DET) and self.det_v is not None

    @property
    def has_extension(self) -> bool:
        return self.axis_stage_masks is not None or len(self.agg_gates) > 0

    @property
    def active_sites(self) -> list[bool]:
        return [bool(np.any(self.params4[s, :, 0] != 0.0)) for s in range(self.n_sites)]

    def validate(self) -> None:
        if self.magic not in BGA_VALID_MAGICS:
            raise ValueError(f"Unsupported BGA magic: {hex(self.magic)}")
        if self.version not in (1, 2, 3):
            raise ValueError(f"Unsupported BGA version: {self.version}")
        if self.n_layers <= 0 or self.n_embd <= 0:
            raise ValueError(f"Invalid geometry: n_layers={self.n_layers}, n_embd={self.n_embd}")

        if self.params4.ndim != 3 or self.params4.shape[0] != self.n_sites or self.params4.shape[2] != 4:
            raise ValueError(
                f"params4 shape {self.params4.shape} does not match expected ({self.n_sites}, A, 4)"
            )
        n_axes = self.n_axes
        max_axes = 1 if self.version == 1 else (BGA_MAX_AXES_V2 if self.version == 2 else BGA_MAX_AXES_V3)
        if not (1 <= n_axes <= max_axes):
            raise ValueError(f"BGA v{self.version} allows 1..{max_axes} axes, got {n_axes}")

        expected_vec_shape = (self.n_sites, n_axes, self.n_embd)
        if self.dir_v.shape != expected_vec_shape:
            raise ValueError(f"dir_v shape {self.dir_v.shape} != expected {expected_vec_shape}")

        flags = int(self.flags or 0)
        if flags & BGA_FLAG_HAS_DET:
            if self.det_v is None or self.det_v.shape != expected_vec_shape:
                raise ValueError(f"det_v required with shape {expected_vec_shape} when BGA_FLAG_HAS_DET is set")
        elif self.det_v is not None and self.det_v.shape != expected_vec_shape:
            raise ValueError(f"det_v shape {self.det_v.shape} != expected {expected_vec_shape}")

        if len(self.axis_modes) != n_axes:
            raise ValueError(f"axis_modes length {len(self.axis_modes)} != n_axes {n_axes}")
        if self.version < 3 and any(m != AxisMode.LINEAR for m in self.axis_modes):
            raise ValueError("Non-linear axis modes require BGA version 3")

        if self.has_extension and self.version < 3:
            raise ValueError("Stage masks and cross-layer aggregator gates require BGA version 3")

        if self.axis_stage_masks is not None and len(self.axis_stage_masks) != n_axes:
            raise ValueError(f"axis_stage_masks length {len(self.axis_stage_masks)} != n_axes {n_axes}")

        seen_agg_axes: set[int] = set()
        for agg in self.agg_gates:
            agg.validate(self.n_sites, n_axes)
            if agg.axis_id in seen_agg_axes:
                raise ValueError(f"Duplicate AggGateSpec for axis {agg.axis_id}")
            seen_agg_axes.add(agg.axis_id)

        if not np.all(np.isfinite(self.params4)):
            raise ValueError("params4 contains NaN or Inf")
        if not np.all(np.isfinite(self.dir_v)):
            raise ValueError("dir_v contains NaN or Inf")
        if self.det_v is not None and not np.all(np.isfinite(self.det_v)):
            raise ValueError("det_v contains NaN or Inf")

    @property
    def is_stateless_runtime_compatible(self) -> bool:
        """Return True iff every BGX3 AggGateSpec uses stateless intra-forward consensus."""
        return all(
            abs(float(g.ema_alpha) - 1.0) <= 1e-6 and int(g.k_consec) == 1
            for g in self.agg_gates
        )

    @property
    def is_stage_sensitive(self) -> bool:
        """Return True iff any axis gates on prefill/think/answer stage bits."""
        if any(m.think_only for m in self.axis_modes):
            return True
        if self.axis_stage_masks is not None and any(sm != StageMask.ALL for sm in self.axis_stage_masks):
            return True
        return False

    def residual_digest(self, length: int = 12) -> str:
        """Deterministic content hash over residual-axis parameters only.

        Excludes container tail flags (`BGA_FLAG_HAS_BOP`, `BGA_FLAG_HAS_BRL`) so
        `BGASidecar.residual_digest()` stays invariant to embedded read-only probes
        while `BerylBundle.residual_digest` folds in any embedded `BRL1` low-rank chunk.
        """
        eff_flags = int(self.flags or 0) & ~BGA_CONTAINER_TAIL_FLAGS
        axis_modes_word = pack_axis_modes(self.axis_modes) if self.version >= 3 else 0
        stage_masks_word = pack_stage_masks(self.axis_stage_masks, self.n_axes)
        agg_cfg, _ = compile_agg_cfg(self, require_stateless=False)

        h = hashlib.sha256()
        h.update(
            f"v{self.version}:{self.n_layers}:{self.n_embd}:{self.n_axes}:"
            f"{eff_flags}:{axis_modes_word}:{stage_masks_word}".encode("ascii")
        )
        h.update(np.ascontiguousarray(self.params4, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(self.dir_v, dtype="<f4").tobytes())
        if self.has_det and self.det_v is not None:
            h.update(np.ascontiguousarray(self.det_v, dtype="<f4").tobytes())
        h.update(np.ascontiguousarray(agg_cfg, dtype="<f4").tobytes())
        return h.hexdigest()[:length]

    def summary(self) -> dict[str, object]:
        per_axis_active = [int(np.count_nonzero(self.params4[:, a, 0] != 0.0)) for a in range(self.n_axes)]
        return {
            "version": self.version,
            "n_layers": self.n_layers,
            "n_sites": self.n_sites,
            "n_embd": self.n_embd,
            "n_axes": self.n_axes,
            "flags": int(self.flags or 0),
            "has_det": self.has_det,
            "gate_relu": bool(int(self.flags or 0) & BGA_FLAG_GATE_RELU),
            "has_extension": self.has_extension,
            "gen": self.gen,
            "active_sites": sum(self.active_sites),
            "per_axis_active_sites": per_axis_active,
            "axis_modes": [m.name for m in self.axis_modes],
            "axis_stage_masks": (
                [int(m) for m in self.axis_stage_masks] if self.axis_stage_masks is not None else None
            ),
            "n_agg_gates": len(self.agg_gates),
            "stateless_runtime_compatible": self.is_stateless_runtime_compatible,
            "residual_digest": self.residual_digest(),
        }


def validate_stateless_agg_gates(agg_gates: BGASidecar | Sequence[AggGateSpec]) -> None:
    """Enforce that all BGX3 consensus gates are stateless (`ema_alpha == 1.0`, `k_consec == 1`).

    Production serving runtimes (CUDA, Triton, vLLM, SGLang, Metal, MLX, llama.cpp) execute
    stateless intra-forward cross-layer consensus to preserve exact compatibility with prefix
    caching, speculative decoding rollback, and CUDA Graphs. Stateful cross-token EMA gates
    remain supported by the Python offline oracle (`beryl.ops.apply_bga_sequence`).
    """
    specs = agg_gates.agg_gates if isinstance(agg_gates, BGASidecar) else agg_gates
    for spec in specs:
        if abs(float(spec.ema_alpha) - 1.0) > 1e-6 or int(spec.k_consec) != 1:
            raise ValueError(
                f"Runtime backends only support stateless intra-forward BGX3 consensus "
                f"(ema_alpha=1.0, k_consec=1); axis {spec.axis_id} has "
                f"ema_alpha={spec.ema_alpha}, k_consec={spec.k_consec}. "
                f"Use beryl.ops.apply_bga_sequence for offline cross-token EMA experiments."
            )


def compile_agg_cfg(
    sidecar: BGASidecar,
    *,
    require_stateless: bool = True,
) -> tuple[np.ndarray, bool]:
    """Compile BGX3 AggGateSpec list into dense `[2*L, A, 4]` float32 runtime table.

    Shared single source of truth across Triton, vLLM, and MLX backends.
    Columns per `(site, axis)`: `(flags_f, tap_mu, tap_inv_sd, agg_thresh)` where
    `flags_f` packs bit0=`IS_TAP`, bit1=`IS_FIRST`, bit2=`REQ_CONSENSUS`.
    """
    if require_stateless and sidecar.agg_gates:
        validate_stateless_agg_gates(sidecar.agg_gates)

    cfg = np.zeros((sidecar.n_sites, sidecar.n_axes, 4), dtype=np.float32)
    if not sidecar.agg_gates:
        return cfg, False

    for spec in sidecar.agg_gates:
        a = int(spec.axis_id)
        taps = [int(s) for s in spec.tap_sites.tolist()]
        if not taps:
            continue
        first_tap = min(taps)
        for s_idx, mu, inv_sd in zip(taps, spec.tap_mu.tolist(), spec.tap_inv_sd.tolist()):
            f = 1 | (2 if s_idx == first_tap else 0)
            cfg[s_idx, a, 0] = float(f)
            cfg[s_idx, a, 1] = float(mu)
            cfg[s_idx, a, 2] = float(inv_sd)
        for s_idx in range(first_tap, sidecar.n_sites):
            f_prev = int(cfg[s_idx, a, 0])
            cfg[s_idx, a, 0] = float(f_prev | 4)
            cfg[s_idx, a, 3] = float(spec.agg_thresh)
    return cfg, True


def encode_bga_bytes(sidecar: BGASidecar, *, extra_flags: int = 0) -> bytes:
    """Serialize a validated BGASidecar into BGA v1 / v2 / v3 wire bytes."""
    sidecar.validate()
    flags = (int(sidecar.flags or 0) & ~BGA_CONTAINER_TAIL_FLAGS) | (int(extra_flags) & BGA_CONTAINER_TAIL_FLAGS)
    if sidecar.det_v is not None:
        flags |= BGA_FLAG_HAS_DET
    if sidecar.has_extension:
        flags |= BGA_FLAG_HAS_EXT

    hdr_axes = sidecar.n_axes if sidecar.version >= 2 else 0
    hdr_modes = pack_axis_modes(sidecar.axis_modes) if sidecar.version >= 3 else 0
    hdr = struct.pack(
        "<8I",
        sidecar.magic,
        sidecar.version,
        sidecar.n_layers,
        sidecar.n_embd,
        flags,
        sidecar.gen,
        hdr_axes,
        hdr_modes,
    )

    chunks: list[bytes] = [
        hdr,
        np.ascontiguousarray(sidecar.params4, dtype="<f4").tobytes(),
        np.ascontiguousarray(sidecar.dir_v, dtype="<f4").tobytes(),
    ]
    if flags & BGA_FLAG_HAS_DET:
        assert sidecar.det_v is not None
        chunks.append(np.ascontiguousarray(sidecar.det_v, dtype="<f4").tobytes())

    if flags & BGA_FLAG_HAS_EXT:
        stage_bytes = bytearray([int(StageMask.ALL)] * BGA_MAX_AXES_V3)
        if sidecar.axis_stage_masks is not None:
            for idx, mask in enumerate(sidecar.axis_stage_masks):
                stage_bytes[idx] = int(mask) & 0xFF
        chunks.append(struct.pack("<2I", BGA_EXT_MAGIC_V3, BGA_EXT_VERSION))
        chunks.append(bytes(stage_bytes))
        chunks.append(struct.pack("<I", len(sidecar.agg_gates)))
        for agg in sidecar.agg_gates:
            chunks.append(
                struct.pack(
                    "<2I2f2I",
                    agg.axis_id,
                    int(agg.tap_sites.size),
                    float(agg.ema_alpha),
                    float(agg.agg_thresh),
                    int(agg.k_consec),
                    int(agg.decay_rate),
                )
            )
            chunks.append(np.ascontiguousarray(agg.tap_sites, dtype="<u4").tobytes())
            chunks.append(np.ascontiguousarray(agg.tap_mu, dtype="<f4").tobytes())
            chunks.append(np.ascontiguousarray(agg.tap_inv_sd, dtype="<f4").tobytes())

    return b"".join(chunks)


def decode_bga_bytes(
    raw: bytes | memoryview,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    allow_probe_only: bool = False,
    allow_tail_only: bool = False,
    source_label: str = "",
) -> tuple[BGASidecar | None, int, int, int, int]:
    """Deserialize BGA core + optional BGX3 extension from raw bytes.

    Returns ``(sidecar_or_none, tail_offset, n_layers, n_embd, flags)``.
    When ``allow_tail_only=True`` (or ``allow_probe_only=True``) and ``version == 3, n_axes == 0``
    with container tail flags set (`BGA_FLAG_HAS_BOP` and/or `BGA_FLAG_HAS_BRL`), returns
    ``sidecar=None`` with ``tail_offset=32`` so `.bga` container loaders can unpack
    probe-only or lowrank-only `.bga` files.
    """
    suffix = f" in {source_label}" if source_label else ""
    if len(raw) < 32:
        raise ValueError(f"BGA file too small ({len(raw)} bytes){suffix}")

    magic, version, n_layers, n_embd, flags, gen, hdr_axes, hdr_modes = struct.unpack_from("<8I", raw, 0)
    if magic not in BGA_VALID_MAGICS:
        raise ValueError(f"Invalid BGA magic {hex(magic)}{suffix}")
    if version not in (1, 2, 3):
        raise ValueError(f"Unsupported BGA version {version}{suffix}")

    n_axes = 1 if version == 1 else hdr_axes
    max_axes = 1 if version == 1 else (BGA_MAX_AXES_V2 if version == 2 else BGA_MAX_AXES_V3)
    if n_layers <= 0 or n_embd <= 0:
        raise ValueError(f"Invalid BGA header geometry (L={n_layers}, N={n_embd}, A={hdr_axes}){suffix}")
    if flags & ~BGA_SUPPORTED_FLAGS:
        raise ValueError(f"Unsupported BGA header flags {hex(flags)}{suffix}")
    if version < 3 and ((flags & (BGA_FLAG_HAS_EXT | BGA_CONTAINER_TAIL_FLAGS)) != 0 or hdr_modes != 0):
        raise ValueError(f"BGA3 flags or axis_modes present in v{version} header{suffix}")
    if expected_layers is not None and n_layers != expected_layers:
        raise ValueError(f"Layer count mismatch: file has {n_layers}, expected {expected_layers}{suffix}")
    if expected_embd is not None and n_embd != expected_embd:
        raise ValueError(f"Hidden dim mismatch: file has {n_embd}, expected {expected_embd}{suffix}")

    if version == 3 and n_axes == 0 and (flags & BGA_CONTAINER_TAIL_FLAGS) != 0:
        if flags & BGA_FLAG_HAS_EXT:
            raise ValueError(f"Tail-only BGA container (n_axes=0) cannot carry BGX3 extension{suffix}")
        if not (allow_tail_only or allow_probe_only):
            raise ValueError(
                f"Tail-only BGA container (n_axes=0) requires beryl.load_bundle(){suffix}"
            )
        return None, 32, n_layers, n_embd, flags

    if not (1 <= n_axes <= max_axes):
        raise ValueError(f"Invalid BGA header geometry (L={n_layers}, N={n_embd}, A={n_axes}){suffix}")

    n_sites = 2 * n_layers
    p4_count = n_sites * n_axes * 4
    vec_count = n_sites * n_axes * n_embd
    has_det = bool(flags & BGA_FLAG_HAS_DET)
    core_bytes = 32 + (p4_count + vec_count + (vec_count if has_det else 0)) * 4
    if len(raw) < core_bytes:
        raise ValueError(f"Truncated BGA file{suffix}: got {len(raw)} bytes, need >= {core_bytes}")

    off = 32
    params4 = np.frombuffer(raw, dtype="<f4", count=p4_count, offset=off).reshape(n_sites, n_axes, 4).copy()
    off += p4_count * 4
    dir_v = np.frombuffer(raw, dtype="<f4", count=vec_count, offset=off).reshape(n_sites, n_axes, n_embd).copy()
    off += vec_count * 4

    det_v: np.ndarray | None = None
    if has_det:
        det_v = (
            np.frombuffer(raw, dtype="<f4", count=vec_count, offset=off)
            .reshape(n_sites, n_axes, n_embd)
            .copy()
        )
        off += vec_count * 4

    axis_modes = unpack_axis_modes(hdr_modes, n_axes) if version >= 3 else [AxisMode.LINEAR] * n_axes
    axis_stage_masks: list[StageMask] | None = None
    agg_gates: list[AggGateSpec] = []

    if version >= 3 and (flags & BGA_FLAG_HAS_EXT):
        if len(raw) < off + 20:
            raise ValueError(f"Truncated BGA3 extension header{suffix}")
        ext_magic, ext_ver = struct.unpack_from("<2I", raw, off)
        off += 8
        if ext_magic != BGA_EXT_MAGIC_V3 or ext_ver != BGA_EXT_VERSION:
            raise ValueError(f"Unsupported BGA3 extension header ({hex(ext_magic)}, v{ext_ver}){suffix}")
        raw_masks = raw[off : off + BGA_MAX_AXES_V3]
        off += BGA_MAX_AXES_V3
        axis_stage_masks = [StageMask(raw_masks[idx]) for idx in range(n_axes)]
        (n_agg_gates,) = struct.unpack_from("<I", raw, off)
        off += 4
        for _ in range(n_agg_gates):
            if len(raw) < off + 24:
                raise ValueError(f"Truncated AggGateSpec header{suffix}")
            axis_id, n_taps, ema_alpha, agg_thresh, k_consec, decay_rate = struct.unpack_from(
                "<2I2f2I", raw, off
            )
            off += 24
            need = n_taps * 12
            if len(raw) < off + need:
                raise ValueError(f"Truncated AggGateSpec payload{suffix}")
            tap_sites = np.frombuffer(raw, dtype="<u4", count=n_taps, offset=off).copy()
            off += n_taps * 4
            tap_mu = np.frombuffer(raw, dtype="<f4", count=n_taps, offset=off).copy()
            off += n_taps * 4
            tap_inv_sd = np.frombuffer(raw, dtype="<f4", count=n_taps, offset=off).copy()
            off += n_taps * 4
            agg_gates.append(
                AggGateSpec(
                    axis_id=axis_id,
                    tap_sites=tap_sites,
                    tap_mu=tap_mu,
                    tap_inv_sd=tap_inv_sd,
                    ema_alpha=ema_alpha,
                    agg_thresh=agg_thresh,
                    k_consec=k_consec,
                    decay_rate=decay_rate,
                )
            )

    sidecar = BGASidecar(
        version=version,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=params4,
        dir_v=dir_v,
        det_v=det_v,
        flags=flags,
        gen=gen,
        axis_modes=axis_modes,
        axis_stage_masks=axis_stage_masks,
        agg_gates=agg_gates,
        magic=magic,
    )
    return sidecar, off, n_layers, n_embd, flags


def save_bga(path: str | Path, sidecar: BGASidecar) -> Path:
    """Serialize a validated BGASidecar to disk in BGA v1 / v2 / v3 wire format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encode_bga_bytes(sidecar))
    return out_path


def load_bga(
    path: str | Path,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
) -> BGASidecar:
    """Deserialize and validate a BGA v1 / v2 / v3 binary file."""
    in_path = Path(path)
    sidecar, _, _, _, _ = decode_bga_bytes(
        in_path.read_bytes(),
        expected_layers=expected_layers,
        expected_embd=expected_embd,
        allow_probe_only=False,
        source_label=str(in_path),
    )
    assert sidecar is not None
    return sidecar
