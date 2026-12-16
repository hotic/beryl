"""Reference FP32 semantics for BGA v1 / v2 / v3 gated activation steering.

This module serves as the golden numerical oracle for CUDA, Triton, and Metal
backends. Every unmodified token is preserved bit-for-bit (0-ULP bypass).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from beryl.format import AggGateSpec, AxisMode, BGA_FLAG_GATE_RELU, BGASidecar, StageMask, TokenGate

_HALF_PI = math.pi * 0.5
_PI = math.pi


def spherical_coeffs(tot_r: float, tot_y2: float, raw_theta: float) -> tuple[bool, float, float]:
    """Compute norm-preserving geodesic rotation coefficients (alpha, gamma).

    Produces y' = alpha * y + gamma * r with ||y'||_2 == ||y||_2 inside
    span(y, r), matching the CUDA kernel's pole-clamping guards.
    """
    if not (abs(raw_theta) > 1e-8) or not (tot_y2 > 1e-24):
        return False, 1.0, 0.0
    norm_y = math.sqrt(tot_y2)
    s_perp = math.sqrt(max(tot_y2 - tot_r * tot_r, 0.0))
    if not (s_perp > 1e-6 * norm_y):
        return False, 1.0, 0.0

    cos_phi = min(1.0, max(-1.0, tot_r / norm_y))
    phi = math.acos(cos_phi)
    theta = min(_HALF_PI, max(-_HALF_PI, raw_theta))
    if theta > 0.0:
        lim = max(0.0, phi - 1e-4)
        if theta > lim:
            theta = lim
    else:
        lim = max(0.0, _PI - phi - 1e-4)
        if -theta > lim:
            theta = -lim

    if not (abs(theta) > 1e-8):
        return False, 1.0, 0.0

    sn = math.sin(theta)
    cs = math.cos(theta)
    alpha = cs - (tot_r / s_perp) * sn
    gamma = (tot_y2 / s_perp) * sn
    return True, alpha, gamma


@dataclass
class SiteStats:
    """Telemetry returned by a single-site reference pass."""

    n_tokens: int
    n_modified: int
    per_axis_fires: list[int]


@dataclass
class SequenceStats:
    """Aggregate telemetry across a multi-site sequence pass."""

    n_tokens: int
    site_stats: dict[int, SiteStats]
    agg_fires_by_axis: dict[int, int]

    @property
    def total_site_modifications(self) -> int:
        return sum(st.n_modified for st in self.site_stats.values())


class AggGateTracker:
    """Per-request deterministic EMA + streak gate for cross-layer multi-site detection."""

    def __init__(self, spec: AggGateSpec) -> None:
        self.spec = spec
        self.ema: float = 0.0
        self.streak: int = 0
        self.initialized: bool = False

    def reset(self) -> None:
        self.ema = 0.0
        self.streak = 0
        self.initialized = False

    def step(self, z_score: float) -> bool:
        """Advance state by one committed token and return whether the gate opens."""
        if not math.isfinite(z_score):
            return False
        if not self.initialized:
            self.ema = z_score
            self.initialized = True
        else:
            alpha = self.spec.ema_alpha
            self.ema = (1.0 - alpha) * self.ema + alpha * z_score

        if self.ema > self.spec.agg_thresh:
            self.streak += 1
        else:
            self.streak = max(0, self.streak - self.spec.decay_rate)
        return self.streak >= self.spec.k_consec


def _stage_allowed(
    tg: int,
    mode: AxisMode,
    stage_mask: StageMask | None,
) -> bool:
    if (tg & int(TokenGate.ENABLE)) == 0:
        return False
    if mode.think_only and (tg & int(TokenGate.IN_THINK)) == 0:
        return False
    if stage_mask is not None and stage_mask != StageMask.ALL:
        in_prefill = bool(tg & int(TokenGate.IN_PREFILL))
        in_think = bool(tg & int(TokenGate.IN_THINK))
        in_answer = bool(tg & int(TokenGate.IN_ANSWER)) or (not in_prefill and not in_think)
        allowed = False
        if in_prefill and (stage_mask & StageMask.PREFILL):
            allowed = True
        if in_think and (stage_mask & StageMask.THINK):
            allowed = True
        if in_answer and (stage_mask & StageMask.ANSWER):
            allowed = True
        return allowed
    return True


def apply_bga_site(
    y: np.ndarray,
    sidecar: BGASidecar,
    site: int,
    token_gate: np.ndarray | None = None,
    agg_allow: np.ndarray | None = None,
    enabled: bool = True,
) -> tuple[np.ndarray, SiteStats]:
    """Apply a BGA v1/v2/v3 sidecar at a single sublayer write site.

    Args:
        y: Sublayer output tensor of shape ``[T, N]`` (or ``[N]``).
        sidecar: Loaded ``BGASidecar`` instance.
        site: Site index ``2 * layer + half``.
        token_gate: Optional ``uint8`` array of shape ``[T]`` encoding per-token
            enable and stage bits. Defaults to ``TokenGate.ENABLE`` for all tokens.
        agg_allow: Optional ``bool`` array of shape ``[T, n_axes]`` overriding
            axis gating from a cross-layer multi-site EMA aggregator.
        enabled: Global kill switch. When False, returns an exact copy untouched.

    Returns:
        ``(y_out, SiteStats)`` where unmodified rows are bit-for-bit identical to ``y``.
    """
    squeeze = y.ndim == 1
    y2d = y[None, :] if squeeze else y
    if y2d.ndim != 2 or y2d.shape[1] != sidecar.n_embd:
        raise ValueError(f"Expected activations shape [T, {sidecar.n_embd}], got {y.shape}")
    if not (0 <= site < sidecar.n_sites):
        raise ValueError(f"site={site} out of range [0, {sidecar.n_sites})")

    t_count = int(y2d.shape[0])
    n_axes = sidecar.n_axes
    per_axis_fires = [0] * n_axes
    out = y2d.copy()

    if not enabled or not sidecar.active_sites[site]:
        return (out[0] if squeeze else out), SiteStats(t_count, 0, per_axis_fires)

    if token_gate is None:
        gates = np.full(t_count, int(TokenGate.ENABLE), dtype=np.uint8)
    else:
        gates = np.asarray(token_gate, dtype=np.uint8).reshape(-1)
        if gates.shape[0] != t_count:
            raise ValueError(f"token_gate length {gates.shape[0]} != T={t_count}")

    if agg_allow is not None:
        agg_arr = np.asarray(agg_allow, dtype=bool)
        if agg_arr.shape != (t_count, n_axes):
            raise ValueError(f"agg_allow shape {agg_arr.shape} != ({t_count}, {n_axes})")
    else:
        agg_arr = None

    params_s = sidecar.params4[site]
    dir_s = sidecar.dir_v[site]
    det_s = sidecar.det_v[site] if sidecar.has_det else None
    gate_relu = bool((sidecar.flags or 0) & BGA_FLAG_GATE_RELU)
    stage_masks = sidecar.axis_stage_masks

    n_modified = 0
    for t in range(t_count):
        tg = int(gates[t])
        if (tg & int(TokenGate.ENABLE)) == 0:
            continue

        yf: np.ndarray | None = None
        modified = False

        for a in range(n_axes):
            w, c_mean, floor_v, thresh = (float(x) for x in params_s[a])
            if w == 0.0:
                continue
            mode = sidecar.axis_modes[a]
            smask = stage_masks[a] if stage_masks is not None else None
            if not _stage_allowed(tg, mode, smask):
                continue
            if agg_arr is not None and not bool(agg_arr[t, a]):
                continue

            if yf is None:
                yf = y2d[t].astype(np.float32, copy=True)

            dot_d = 0.0
            if det_s is not None:
                dot_d = float(np.dot(yf, det_s[a]))
                if agg_arr is None and not (dot_d > thresh):
                    continue

            r_vec = dir_s[a]
            dot_r = float(np.dot(yf, r_vec))
            if mode.is_spherical:
                dot_y2 = float(np.dot(yf, yf))
                sig = dot_d if det_s is not None else dot_r
                excess = max(sig - c_mean, floor_v) if gate_relu else (sig - c_mean)
                raw_theta = w * excess
                ok, alpha, gamma = spherical_coeffs(dot_r, dot_y2, raw_theta)
                if ok:
                    yf = np.float32(alpha) * yf + np.float32(gamma) * r_vec
                    modified = True
                    per_axis_fires[a] += 1
            else:
                excess = max(dot_r - c_mean, floor_v) if gate_relu else (dot_r - c_mean)
                coeff = w * excess
                if coeff != 0.0:
                    yf = yf - np.float32(coeff) * r_vec
                    modified = True
                    per_axis_fires[a] += 1

        # Strictly write back ONLY when at least one axis modified this token (0-ULP bypass).
        if modified and yf is not None:
            out[t] = yf.astype(out.dtype, copy=False)
            n_modified += 1

    return (out[0] if squeeze else out), SiteStats(t_count, n_modified, per_axis_fires)


def apply_bga_sequence(
    site_activations: Mapping[int, np.ndarray],
    sidecar: BGASidecar,
    token_gate: np.ndarray | None = None,
    enabled: bool = True,
) -> tuple[dict[int, np.ndarray], SequenceStats]:
    """Run a BGA3 sidecar across ordered sites with optional cross-layer EMA gating.

    When ``sidecar.agg_gates`` defines a cross-layer aggregator for axis ``a``,
    upstream ``tap_sites`` accumulate normalized detector z-scores into a
    per-axis ``AggGateTracker``; downstream sites only fire axis ``a`` on tokens
    where the EMA streak gate opens.
    """
    if not site_activations:
        return {}, SequenceStats(0, {}, {})

    first = next(iter(site_activations.values()))
    t_count = int(first.shape[0])
    n_axes = sidecar.n_axes

    agg_by_axis = {agg.axis_id: agg for agg in sidecar.agg_gates}
    agg_allow: np.ndarray | None = None
    agg_fires_by_axis: dict[int, int] = {}

    if agg_by_axis:
        agg_allow = np.ones((t_count, n_axes), dtype=bool)
        for axis_id, spec in agg_by_axis.items():
            tracker = AggGateTracker(spec)
            z_scores = np.zeros(t_count, dtype=np.float32)
            det_t = sidecar.det_v if sidecar.has_det else sidecar.dir_v
            assert det_t is not None
            for tap_site, mu, inv_sd in zip(spec.tap_sites, spec.tap_mu, spec.tap_inv_sd):
                s_idx = int(tap_site)
                if s_idx not in site_activations:
                    raise KeyError(f"AggGateSpec for axis {axis_id} requires missing tap site {s_idx}")
                acts = site_activations[s_idx].astype(np.float32, copy=False)
                dots = acts @ det_t[s_idx, axis_id]
                if float(inv_sd) < 0.0:
                    z_scores += (dots > np.float32(mu)).astype(np.float32)
                else:
                    z_scores += (dots - np.float32(mu)) * np.float32(inv_sd)

            opens = np.zeros(t_count, dtype=bool)
            for t in range(t_count):
                opens[t] = tracker.step(float(z_scores[t]))
            agg_allow[:, axis_id] = opens
            agg_fires_by_axis[axis_id] = int(np.count_nonzero(opens))

    out_map: dict[int, np.ndarray] = {}
    site_stats: dict[int, SiteStats] = {}
    for site in sorted(site_activations):
        out_s, st = apply_bga_site(
            site_activations[site],
            sidecar=sidecar,
            site=site,
            token_gate=token_gate,
            agg_allow=agg_allow,
            enabled=enabled,
        )
        out_map[site] = out_s
        site_stats[site] = st

    return out_map, SequenceStats(
        n_tokens=t_count,
        site_stats=site_stats,
        agg_fires_by_axis=agg_fires_by_axis,
    )
