"""Binary codec and reference controller for Beryl read-only overthinking probes (.bop / BOP1).

Wire-compatible with `backends/cuda/src/overthink_probe.cu` (BOP1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct

import numpy as np

BOP_MAGIC = 0x31504F42  # "BOP1"
BOP_MAX_PROBES = 16


@dataclass
class OverthinkConfig:
    """EMA and soft </think> logit-nudge controller parameters (8 float32 words)."""

    ema_alpha: float = 0.10
    thresh: float = 2.20
    k_consec: float = 32.0
    min_think_toks: float = 384.0
    bias_init: float = 2.0
    bias_step: float = 0.08
    max_bias: float = 12.0
    decay_rate: float = 2.0


@dataclass
class OverthinkProbeSpec:
    layer: int
    half: int
    mu: float
    inv_sd: float


@dataclass
class OverthinkProbe:
    """Read-only multi-site ATTN probe (.bop / BOP1)."""

    n_layers: int
    n_embd: int
    specs: list[OverthinkProbeSpec]
    vecs: np.ndarray  # [P, N] float32
    cfg: OverthinkConfig
    gen: int = 1

    def __post_init__(self) -> None:
        self.vecs = np.ascontiguousarray(self.vecs, dtype=np.float32)
        if self.n_layers <= 0 or self.n_embd <= 0:
            raise ValueError(f"Invalid BOP1 geometry: n_layers={self.n_layers}, n_embd={self.n_embd}")
        if not (1 <= len(self.specs) <= BOP_MAX_PROBES):
            raise ValueError(f"Expected 1..{BOP_MAX_PROBES} probes, got {len(self.specs)}")
        if self.vecs.shape != (len(self.specs), self.n_embd):
            raise ValueError(f"vecs shape {self.vecs.shape} != ({len(self.specs)}, {self.n_embd})")
        for sp in self.specs:
            if not (0 <= sp.layer < self.n_layers) or sp.half not in (0, 1):
                raise ValueError(f"Invalid BOP1 probe site (layer={sp.layer}, half={sp.half})")
            if not (math.isfinite(sp.mu) and math.isfinite(sp.inv_sd)):
                raise ValueError("BOP1 probe stats must be finite")
        if not np.all(np.isfinite(self.vecs)):
            raise ValueError("BOP1 probe vectors contain NaN or Inf")

    def summary(self) -> dict[str, object]:
        return {
            "magic": "BOP1",
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "n_probes": len(self.specs),
            "gen": self.gen,
            "sites": [2 * sp.layer + sp.half for sp in self.specs],
            "cfg": {
                "ema_alpha": self.cfg.ema_alpha,
                "thresh": self.cfg.thresh,
                "k_consec": self.cfg.k_consec,
                "min_think_toks": self.cfg.min_think_toks,
                "bias_init": self.cfg.bias_init,
                "bias_step": self.cfg.bias_step,
                "max_bias": self.cfg.max_bias,
                "decay_rate": self.cfg.decay_rate,
            },
        }


@dataclass
class OverthinkTracker:
    """Deterministic per-request EMA + streak controller (commits on accepted tokens only).

    Semantics match `backends/cuda/src/overthink_probe.cu:overthink_step` exactly.
    """

    think_toks: int = 0
    ema: float = 0.0
    streak: int = 0
    excess: int = 0

    def reset(self) -> None:
        self.think_toks = 0
        self.ema = 0.0
        self.streak = 0
        self.excess = 0

    def step(self, z_score: float, cfg: OverthinkConfig) -> float:
        if not math.isfinite(z_score):
            return 0.0
        self.think_toks += 1
        alpha = min(1.0, max(0.01, float(cfg.ema_alpha))) if math.isfinite(cfg.ema_alpha) else 0.15
        if self.think_toks == 1:
            self.ema = z_score
        else:
            self.ema = (1.0 - alpha) * self.ema + alpha * z_score

        if not math.isfinite(cfg.min_think_toks) or float(self.think_toks) < float(cfg.min_think_toks):
            return 0.0
        if not math.isfinite(cfg.thresh) or not math.isfinite(cfg.max_bias):
            return 0.0

        k_req = max(1, min(1_000_000, int(round(min(1_000_000.0, max(1.0, float(cfg.k_consec)))))))
        dec = max(1, min(1_000_000, int(round(min(1_000_000.0, max(1.0, float(cfg.decay_rate)))))))
        if self.ema > cfg.thresh:
            self.streak += 1
            if self.streak >= k_req:
                self.excess += 1
        else:
            self.streak = max(0, self.streak - dec)
            self.excess = max(0, self.excess - 1)

        if self.excess <= 0 or cfg.max_bias <= 0.0:
            return 0.0
        bi = max(0.0, float(cfg.bias_init)) if math.isfinite(cfg.bias_init) else 0.0
        bs = max(0.0, float(cfg.bias_step)) if math.isfinite(cfg.bias_step) else 0.0
        return float(min(cfg.max_bias, bi + bs * float(self.excess - 1)))


def bop_byte_size(n_probes: int, n_embd: int) -> int:
    """Return exact serialized byte size of a canonical BOP1 binary payload."""
    return 64 + n_probes * (16 + n_embd * 4)


def encode_bop_bytes(probe: OverthinkProbe) -> bytes:
    """Encode a BOP1 probe to canonical wire bytes matching `overthink_probe.cu`."""
    hdr = struct.pack(
        "<8I",
        BOP_MAGIC,
        1,
        probe.n_layers,
        probe.n_embd,
        len(probe.specs),
        int(probe.gen),
        0,
        0,
    )
    cfg_bytes = struct.pack(
        "<8f",
        probe.cfg.ema_alpha,
        probe.cfg.thresh,
        probe.cfg.k_consec,
        probe.cfg.min_think_toks,
        probe.cfg.bias_init,
        probe.cfg.bias_step,
        probe.cfg.max_bias,
        probe.cfg.decay_rate,
    )
    # Canonical wire layout interleaves (OverthinkProbeSpec[16B], vec[n_embd*4B]) per probe.
    vecs = np.ascontiguousarray(probe.vecs, dtype="<f4")
    parts: list[bytes] = [hdr, cfg_bytes]
    for idx, sp in enumerate(probe.specs):
        parts.append(struct.pack("<2i2f", sp.layer, sp.half, sp.mu, sp.inv_sd))
        parts.append(vecs[idx].tobytes())
    return b"".join(parts)


def decode_bop_bytes(
    raw: bytes | memoryview,
    offset: int = 0,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    source_label: str = "",
) -> tuple[OverthinkProbe, int]:
    """Decode a canonical BOP1 payload starting at `offset`, returning `(probe, next_offset)`."""
    suffix = f" in {source_label}" if source_label else ""
    if len(raw) - offset < 64:
        raise ValueError(f"BOP1 payload too small{suffix}")
    magic, ver, n_layers, n_embd, n_probes, gen, _, _ = struct.unpack_from("<8I", raw, offset)
    if magic != BOP_MAGIC or ver != 1:
        raise ValueError(f"Invalid BOP1 header ({hex(magic)}, v{ver}){suffix}")
    if n_layers <= 0 or n_embd <= 0 or not (1 <= n_probes <= BOP_MAX_PROBES):
        raise ValueError(f"Invalid BOP1 header dims (L={n_layers}, N={n_embd}, P={n_probes}){suffix}")
    if expected_layers is not None and n_layers != expected_layers:
        raise ValueError(f"BOP1 layer count mismatch: got {n_layers}, expected {expected_layers}{suffix}")
    if expected_embd is not None and n_embd != expected_embd:
        raise ValueError(f"BOP1 hidden dim mismatch: got {n_embd}, expected {expected_embd}{suffix}")

    total_need = bop_byte_size(n_probes, n_embd)
    if len(raw) - offset < total_need:
        raise ValueError(f"Truncated BOP1 payload{suffix}")

    cfg = OverthinkConfig(*struct.unpack_from("<8f", raw, offset + 32))
    pos = offset + 64
    specs: list[OverthinkProbeSpec] = []
    vecs = np.empty((n_probes, n_embd), dtype=np.float32)
    vec_bytes = n_embd * 4
    for idx in range(n_probes):
        layer, half, mu, inv_sd = struct.unpack_from("<2i2f", raw, pos)
        pos += 16
        specs.append(OverthinkProbeSpec(layer=layer, half=half, mu=mu, inv_sd=inv_sd))
        vecs[idx] = np.frombuffer(raw, dtype="<f4", count=n_embd, offset=pos)
        pos += vec_bytes
    return OverthinkProbe(n_layers=n_layers, n_embd=n_embd, specs=specs, vecs=vecs, cfg=cfg, gen=gen), pos


def save_bop(path: str | Path, probe: OverthinkProbe) -> Path:
    """Write a BOP1 binary file wire-compatible with `overthink_probe.cu`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encode_bop_bytes(probe))
    return out_path


def load_bop(
    path: str | Path,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
) -> OverthinkProbe:
    """Load and validate a BOP1 binary file."""
    in_path = Path(path)
    probe, _ = decode_bop_bytes(
        in_path.read_bytes(),
        0,
        expected_layers=expected_layers,
        expected_embd=expected_embd,
        source_label=str(in_path),
    )
    return probe
