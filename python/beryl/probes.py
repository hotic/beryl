"""Binary codecs and reference controllers for Beryl read-only probes (.bop / .bep).

Wire-compatible with `backends/cuda/src/overthink_probe.cu` (BOP1) and
`backends/cuda/src/entropy_probe.cu` (BEP1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct

import numpy as np

BOP_MAGIC = 0x31504F42  # "BOP1"
BEP_MAGIC = 0x31504542  # "BEP1"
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

    def __post_init__(self) -> None:
        self.vecs = np.ascontiguousarray(self.vecs, dtype=np.float32)
        if not (1 <= len(self.specs) <= BOP_MAX_PROBES):
            raise ValueError(f"Expected 1..{BOP_MAX_PROBES} probes, got {len(self.specs)}")
        if self.vecs.shape != (len(self.specs), self.n_embd):
            raise ValueError(f"vecs shape {self.vecs.shape} != ({len(self.specs)}, {self.n_embd})")


@dataclass
class OverthinkTracker:
    """Deterministic per-request EMA + streak controller (commits on accepted tokens only)."""

    think_toks: int = 0
    ema: float = 0.0
    streak: int = 0
    excess: int = 0

    def step(self, z_score: float, cfg: OverthinkConfig) -> float:
        self.think_toks += 1
        if not math.isfinite(z_score):
            return 0.0
        alpha = min(1.0, max(1e-4, float(cfg.ema_alpha)))
        if self.think_toks == 1:
            self.ema = z_score
        else:
            self.ema = (1.0 - alpha) * self.ema + alpha * z_score

        if self.think_toks < int(cfg.min_think_toks):
            return 0.0

        if self.ema > cfg.thresh:
            self.streak += 1
        else:
            self.streak = max(0, self.streak - max(1, int(cfg.decay_rate)))
            self.excess = 0

        if self.streak >= max(1, int(cfg.k_consec)):
            bias = min(cfg.max_bias, cfg.bias_init + cfg.bias_step * self.excess)
            self.excess += 1
            return float(bias)
        return 0.0


def save_bop(path: str | Path, probe: OverthinkProbe) -> Path:
    """Write a BOP1 binary file wire-compatible with `overthink_probe.cu`."""
    hdr = struct.pack(
        "<8I",
        BOP_MAGIC,
        1,
        probe.n_layers,
        probe.n_embd,
        len(probe.specs),
        0,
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
    spec_chunks = [
        struct.pack("<2i2f", sp.layer, sp.half, sp.mu, sp.inv_sd) for sp in probe.specs
    ]
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        b"".join([hdr, cfg_bytes, *spec_chunks, np.ascontiguousarray(probe.vecs, dtype="<f4").tobytes()])
    )
    return out_path


def load_bop(path: str | Path) -> OverthinkProbe:
    """Load and validate a BOP1 binary file."""
    raw = Path(path).read_bytes()
    if len(raw) < 64:
        raise ValueError(f"BOP1 file too small: {path}")
    magic, ver, n_layers, n_embd, n_probes, _, _, _ = struct.unpack_from("<8I", raw, 0)
    if magic != BOP_MAGIC or ver != 1:
        raise ValueError(f"Invalid BOP1 header ({hex(magic)}, v{ver})")
    if not (1 <= n_probes <= BOP_MAX_PROBES):
        raise ValueError(f"Invalid probe count {n_probes}")
    cfg_vals = struct.unpack_from("<8f", raw, 32)
    cfg = OverthinkConfig(*cfg_vals)
    off = 64
    specs: list[OverthinkProbeSpec] = []
    for _ in range(n_probes):
        layer, half, mu, inv_sd = struct.unpack_from("<2i2f", raw, off)
        specs.append(OverthinkProbeSpec(layer=layer, half=half, mu=mu, inv_sd=inv_sd))
        off += 16
    vec_count = n_probes * n_embd
    if len(raw) < off + vec_count * 4:
        raise ValueError(f"Truncated BOP1 payload in {path}")
    vecs = np.frombuffer(raw, dtype="<f4", count=vec_count, offset=off).reshape(n_probes, n_embd).copy()
    return OverthinkProbe(n_layers=n_layers, n_embd=n_embd, specs=specs, vecs=vecs, cfg=cfg)


@dataclass
class EntropyProbeRule:
    layer: int
    half: int
    thresh: float
    min_k: int
    apply_from_layer: int


@dataclass
class EntropyProbe:
    """Read-only shallow entropy probe (.bep / BEP1) for dynamic MoE Top-K reduction."""

    n_layers: int
    n_embd: int
    rules: list[EntropyProbeRule]
    vecs: np.ndarray  # [P, N] float32

    def __post_init__(self) -> None:
        self.vecs = np.ascontiguousarray(self.vecs, dtype=np.float32)
        if self.vecs.shape != (len(self.rules), self.n_embd):
            raise ValueError(f"vecs shape {self.vecs.shape} != ({len(self.rules)}, {self.n_embd})")


def save_bep(path: str | Path, probe: EntropyProbe) -> Path:
    """Write a BEP1 binary file wire-compatible with `entropy_probe.cu`."""
    hdr = struct.pack(
        "<8I",
        BEP_MAGIC,
        1,
        probe.n_layers,
        probe.n_embd,
        len(probe.rules),
        0,
        0,
        0,
    )
    rule_chunks = [
        struct.pack("<2if2i", r.layer, r.half, r.thresh, r.min_k, r.apply_from_layer)
        for r in probe.rules
    ]
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(
        b"".join([hdr, *rule_chunks, np.ascontiguousarray(probe.vecs, dtype="<f4").tobytes()])
    )
    return out_path


def load_bep(path: str | Path) -> EntropyProbe:
    """Load and validate a BEP1 binary file."""
    raw = Path(path).read_bytes()
    if len(raw) < 32:
        raise ValueError(f"BEP1 file too small: {path}")
    magic, ver, n_layers, n_embd, n_rules, _, _, _ = struct.unpack_from("<8I", raw, 0)
    if magic != BEP_MAGIC or ver != 1:
        raise ValueError(f"Invalid BEP1 header ({hex(magic)}, v{ver})")
    off = 32
    rules: list[EntropyProbeRule] = []
    for _ in range(n_rules):
        layer, half, thresh, min_k, apply_from = struct.unpack_from("<2if2i", raw, off)
        rules.append(EntropyProbeRule(layer, half, thresh, min_k, apply_from))
        off += 20
    vec_count = n_rules * n_embd
    if len(raw) < off + vec_count * 4:
        raise ValueError(f"Truncated BEP1 payload in {path}")
    vecs = np.frombuffer(raw, dtype="<f4", count=vec_count, offset=off).reshape(n_rules, n_embd).copy()
    return EntropyProbe(n_layers=n_layers, n_embd=n_embd, rules=rules, vecs=vecs)
