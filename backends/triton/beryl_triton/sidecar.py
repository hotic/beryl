"""Engine-agnostic BGA v1 / v2 / v3 runtime sidecar for PyTorch, SGLang, and vLLM.

Key properties:
- Zero mutation of base model weights: reads an external 2-10 MB `.bga` sidecar.
- Exact mathematical parity with the Beryl FP32 oracle (`beryl.ops`) and CUDA/Metal backends:
  - Strict 0-ULP bitwise pass-through on disabled, stage-mismatched, or benign tokens.
  - Supports BGA1 (1 axis), BGA2 (1..4 linear axes), and BGA3 (1..8 axes with per-axis
    linear projection or norm-preserving spherical geodesic rotation + stage gating).
- CUDA Graph pointer invariance: `state_buf` and `token_gate_mask` reside in fixed-address
  GPU buffers updated in-place before replay with automatic padding tail zeroing.
- Tensor-parallel safety (`tp_size > 1`): rank-0 coefficient authority broadcast prevents
  threshold-boundary divergence across TP ranks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from beryl.format import (
    BGA_FLAG_HAS_DET,
    BGA_MAX_AXES_V3,
    AggGateSpec,
    AxisMode,
    StageMask,
    TokenGate,
    load_bga,
    pack_axis_modes,
    pack_stage_masks,
)

_FORCE_TORCH = os.environ.get("BERYL_FORCE_TORCH", "0") == "1"

try:
    if _FORCE_TORCH:
        raise ImportError("forced torch fallback")
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _bga3_fused_inplace_kernel(
        Y_ptr,
        P4_ptr,       # [n_axes, 4] float32: (w, c, floor, thresh)
        DIR_ptr,      # [n_axes, N] float32
        DET_ptr,      # [n_axes, N] float32 (valid if has_det)
        STATE_ptr,    # [2] int32: [0]=flags/axes/modes, [1]=packed 3-bit StageMasks (4 bits/axis)
        GATE_ptr,     # [gate_len] int32: bit0=ENABLE, bit1=IN_THINK, bit2=IN_PREFILL, bit3=IN_ANSWER
        TEL_ptr,      # [n_axes + 2] int64 (unused when TRACK_TELEMETRY=False)
        AGG_CFG_ptr,  # [n_axes, 4] float32: (flags_f, tap_mu, tap_inv_sd, agg_thresh)
        AGG_ACC_ptr,  # [gate_len, n_axes] float32 running cross-layer accumulator
        stride_yt,
        gate_offset,
        gate_len,
        HIDDEN_SIZE: tl.constexpr,
        MAX_AXES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TRACK_TELEMETRY: tl.constexpr = False,
        HAS_AGG: tl.constexpr = False,
    ):
        st = tl.load(STATE_ptr + 0)
        if (st & 1) == 0:
            return
        use_gate = (st >> 2) & 1
        row = tl.program_id(0).to(tl.int64)
        tg = tl.full((), 1, tl.int32)
        if use_gate != 0:
            g_idx = gate_offset + row
            tg = tl.load(GATE_ptr + g_idx, mask=g_idx < gate_len, other=0)
            if (tg & 1) == 0:
                return
        n_axes = (st >> 8) & 0xFF
        if n_axes <= 0:
            return
        st_masks = tl.load(STATE_ptr + 1)
        has_det = (st >> 1) & 1
        if TRACK_TELEMETRY:
            tl.atomic_add(TEL_ptr + 0, 1)

        in_prefill = tl.where((tg & 4) != 0, 1, 0)
        in_think = tl.where((tg & 2) != 0, 1, 0)
        in_answer = tl.where(((tg & 8) != 0) | ((in_prefill == 0) & (in_think == 0)), 1, 0)

        offs = tl.arange(0, BLOCK_N)
        d_mask = offs < HIDDEN_SIZE
        row_ptr = Y_ptr + row * stride_yt + offs
        y_orig = tl.load(row_ptr, mask=d_mask, other=0.0)
        yf = y_orig.to(tl.float32)
        modified = tl.zeros((), dtype=tl.int32)
        acc_row_ok = row < gate_len

        for a in tl.static_range(MAX_AXES):
            if a < n_axes:
                mode = (st >> (16 + 2 * a)) & 3
                stage_ok = tl.where(((mode & 2) == 0) | ((tg & 2) != 0), 1, 0)
                smask = (st_masks >> (4 * a)) & 7
                stage_ok_ext = tl.where(
                    (smask == 7)
                    | ((in_prefill != 0) & ((smask & 1) != 0))
                    | ((in_think != 0) & ((smask & 2) != 0))
                    | ((in_answer != 0) & ((smask & 4) != 0)),
                    1,
                    0,
                )
                stage_ok = stage_ok & stage_ok_ext

                p_base = a * 4
                w = tl.load(P4_ptr + p_base + 0)
                agg_flags = tl.zeros((), dtype=tl.int32)
                if HAS_AGG:
                    agg_flags = tl.load(AGG_CFG_ptr + p_base + 0).to(tl.int32)
                is_tap = tl.where((agg_flags & 1) != 0, 1, 0)
                need_eval = (stage_ok != 0) & ((w != 0.0) | (is_tap != 0))

                if need_eval:
                    c_mean = tl.load(P4_ptr + p_base + 1)
                    floor_v = tl.load(P4_ptr + p_base + 2)
                    thresh = tl.load(P4_ptr + p_base + 3)

                    fired = tl.where(w != 0.0, 1, 0)
                    dot_d = tl.full((), 0.0, tl.float32)
                    if (has_det != 0) | (is_tap != 0):
                        det_v = tl.load(DET_ptr + a * HIDDEN_SIZE + offs, mask=d_mask, other=0.0)
                        dot_d = tl.sum(yf * det_v, axis=0)
                        if has_det != 0:
                            fired = tl.where((w != 0.0) & (dot_d > thresh), 1, 0)

                    if HAS_AGG:
                        acc_idx = row * MAX_AXES + a
                        acc_val = tl.full((), 0.0, tl.float32)
                        if is_tap != 0:
                            is_first = (agg_flags & 2) != 0
                            prev_acc = tl.where(
                                is_first,
                                0.0,
                                tl.load(AGG_ACC_ptr + acc_idx, mask=acc_row_ok, other=0.0),
                            )
                            tap_mu = tl.load(AGG_CFG_ptr + p_base + 1)
                            tap_inv_sd = tl.load(AGG_CFG_ptr + p_base + 2)
                            delta = tl.where(
                                tap_inv_sd < 0.0,
                                tl.where(dot_d > tap_mu, 1.0, 0.0),
                                (dot_d - tap_mu) * tap_inv_sd,
                            )
                            acc_val = prev_acc + delta
                            tl.store(AGG_ACC_ptr + acc_idx, acc_val, mask=acc_row_ok)
                        elif (agg_flags & 4) != 0:
                            acc_val = tl.load(AGG_ACC_ptr + acc_idx, mask=acc_row_ok, other=0.0)

                        if (agg_flags & 4) != 0:
                            agg_th = tl.load(AGG_CFG_ptr + p_base + 3)
                            fired = tl.where((fired != 0) & (acc_val > agg_th), 1, 0)

                    if fired != 0:
                        dir_v = tl.load(DIR_ptr + a * HIDDEN_SIZE + offs, mask=d_mask, other=0.0)
                        dot_r = tl.sum(yf * dir_v, axis=0)
                        if (mode & 1) != 0:
                            # Norm-preserving spherical geodesic rotation inside span(yf, dir_v).
                            tot_y2 = tl.sum(yf * yf, axis=0)
                            sig = tl.where(has_det != 0, dot_d, dot_r)
                            raw_theta = w * tl.maximum(sig - c_mean, floor_v)
                            norm_y = tl.sqrt(tl.maximum(tot_y2, 1e-30))
                            s_perp = tl.sqrt(tl.maximum(tot_y2 - dot_r * dot_r, 0.0))
                            valid = (
                                (tl.abs(raw_theta) > 1e-8)
                                & (tot_y2 > 1e-24)
                                & (s_perp > 1e-6 * norm_y)
                            )
                            cos_phi = tl.minimum(1.0, tl.maximum(-1.0, dot_r / norm_y))
                            phi = libdevice.acos(cos_phi)
                            half_pi = 1.5707963267948966
                            pi_val = 3.1415926535897932
                            theta = tl.minimum(half_pi, tl.maximum(-half_pi, raw_theta))
                            lim_pos = tl.maximum(0.0, phi - 1e-4)
                            lim_neg = tl.maximum(0.0, pi_val - phi - 1e-4)
                            theta = tl.where(
                                theta > 0.0,
                                tl.minimum(theta, lim_pos),
                                tl.maximum(theta, -lim_neg),
                            )
                            valid = valid & (tl.abs(theta) > 1e-8)
                            if valid:
                                sn = tl.sin(theta)
                                cs = tl.cos(theta)
                                alpha = cs - (dot_r / s_perp) * sn
                                gamma = (tot_y2 / s_perp) * sn
                                yf = alpha * yf + gamma * dir_v
                                modified = 1
                                if TRACK_TELEMETRY:
                                    tl.atomic_add(TEL_ptr + 2 + a, 1)
                        else:
                            excess = tl.maximum(dot_r - c_mean, floor_v)
                            coeff = w * excess
                            if coeff != 0.0:
                                yf = yf - coeff * dir_v
                                modified = 1
                                if TRACK_TELEMETRY:
                                    tl.atomic_add(TEL_ptr + 2 + a, 1)

        if modified != 0:
            if TRACK_TELEMETRY:
                tl.atomic_add(TEL_ptr + 1, 1)
            tl.store(row_ptr, yf.to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _bga3_probe_coeffs_kernel(
        Y_ptr,
        P4_ptr,
        DIR_ptr,
        DET_ptr,
        STATE_ptr,
        GATE_ptr,
        COEFFS_ptr,   # [T, n_axes * 2] float32: (alpha_minus_1, gamma_or_neg_coeff)
        stride_yt,
        stride_cm,
        gate_offset,
        gate_len,
        HIDDEN_SIZE: tl.constexpr,
        MAX_AXES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_AUTHORITY: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        c_row_ptr = COEFFS_ptr + row * stride_cm

        if not IS_AUTHORITY:
            for a in tl.static_range(MAX_AXES):
                tl.store(c_row_ptr + 2 * a + 0, 0.0)
                tl.store(c_row_ptr + 2 * a + 1, 0.0)
            return

        st = tl.load(STATE_ptr + 0)
        n_axes = (st >> 8) & 0xFF
        if (st & 1) == 0 or n_axes <= 0:
            for a in tl.static_range(MAX_AXES):
                tl.store(c_row_ptr + 2 * a + 0, 0.0)
                tl.store(c_row_ptr + 2 * a + 1, 0.0)
            return

        use_gate = (st >> 2) & 1
        tg = tl.full((), 1, tl.int32)
        if use_gate != 0:
            g_idx = gate_offset + row
            tg = tl.load(GATE_ptr + g_idx, mask=g_idx < gate_len, other=0)
            if (tg & 1) == 0:
                for a in tl.static_range(MAX_AXES):
                    tl.store(c_row_ptr + 2 * a + 0, 0.0)
                    tl.store(c_row_ptr + 2 * a + 1, 0.0)
                return

        st_masks = tl.load(STATE_ptr + 1)
        in_prefill = tl.where((tg & 4) != 0, 1, 0)
        in_think = tl.where((tg & 2) != 0, 1, 0)
        in_answer = tl.where(((tg & 8) != 0) | ((in_prefill == 0) & (in_think == 0)), 1, 0)

        has_det = (st >> 1) & 1
        offs = tl.arange(0, BLOCK_N)
        d_mask = offs < HIDDEN_SIZE
        yf = tl.load(Y_ptr + row * stride_yt + offs, mask=d_mask, other=0.0).to(tl.float32)

        for a in tl.static_range(MAX_AXES):
            da = tl.full((), 0.0, tl.float32)  # alpha - 1.0 (0.0 for linear or no-op)
            dg = tl.full((), 0.0, tl.float32)  # gamma for spherical, -coeff for linear
            if a < n_axes:
                mode = (st >> (16 + 2 * a)) & 3
                stage_ok = tl.where(((mode & 2) == 0) | ((tg & 2) != 0), 1, 0)
                smask = (st_masks >> (4 * a)) & 7
                stage_ok_ext = tl.where(
                    (smask == 7)
                    | ((in_prefill != 0) & ((smask & 1) != 0))
                    | ((in_think != 0) & ((smask & 2) != 0))
                    | ((in_answer != 0) & ((smask & 4) != 0)),
                    1,
                    0,
                )
                stage_ok = stage_ok & stage_ok_ext
                p_base = a * 4
                w = tl.load(P4_ptr + p_base + 0)
                if (w != 0.0) & (stage_ok != 0):
                    c_mean = tl.load(P4_ptr + p_base + 1)
                    floor_v = tl.load(P4_ptr + p_base + 2)
                    thresh = tl.load(P4_ptr + p_base + 3)

                    fired = tl.full((), 1, tl.int32)
                    dot_d = tl.full((), 0.0, tl.float32)
                    if has_det != 0:
                        det_v = tl.load(DET_ptr + a * HIDDEN_SIZE + offs, mask=d_mask, other=0.0)
                        dot_d = tl.sum(yf * det_v, axis=0)
                        fired = tl.where(dot_d > thresh, 1, 0)

                    if fired != 0:
                        dir_v = tl.load(DIR_ptr + a * HIDDEN_SIZE + offs, mask=d_mask, other=0.0)
                        dot_r = tl.sum(yf * dir_v, axis=0)
                        if (mode & 1) != 0:
                            tot_y2 = tl.sum(yf * yf, axis=0)
                            sig = tl.where(has_det != 0, dot_d, dot_r)
                            raw_theta = w * tl.maximum(sig - c_mean, floor_v)
                            norm_y = tl.sqrt(tl.maximum(tot_y2, 1e-30))
                            s_perp = tl.sqrt(tl.maximum(tot_y2 - dot_r * dot_r, 0.0))
                            valid = (
                                (tl.abs(raw_theta) > 1e-8)
                                & (tot_y2 > 1e-24)
                                & (s_perp > 1e-6 * norm_y)
                            )
                            cos_phi = tl.minimum(1.0, tl.maximum(-1.0, dot_r / norm_y))
                            phi = libdevice.acos(cos_phi)
                            half_pi = 1.5707963267948966
                            pi_val = 3.1415926535897932
                            theta = tl.minimum(half_pi, tl.maximum(-half_pi, raw_theta))
                            lim_pos = tl.maximum(0.0, phi - 1e-4)
                            lim_neg = tl.maximum(0.0, pi_val - phi - 1e-4)
                            theta = tl.where(
                                theta > 0.0,
                                tl.minimum(theta, lim_pos),
                                tl.maximum(theta, -lim_neg),
                            )
                            valid = valid & (tl.abs(theta) > 1e-8)
                            if valid:
                                sn = tl.sin(theta)
                                cs = tl.cos(theta)
                                alpha = cs - (dot_r / s_perp) * sn
                                gamma = (tot_y2 / s_perp) * sn
                                da = alpha - 1.0
                                dg = gamma
                                yf = alpha * yf + gamma * dir_v
                        else:
                            excess = tl.maximum(dot_r - c_mean, floor_v)
                            coeff = w * excess
                            if coeff != 0.0:
                                dg = -coeff
                                yf = yf + dg * dir_v
            tl.store(c_row_ptr + 2 * a + 0, da)
            tl.store(c_row_ptr + 2 * a + 1, dg)

    @triton.jit
    def _bga3_apply_coeffs_inplace_kernel(
        Y_ptr,
        DIR_ptr,
        STATE_ptr,
        COEFFS_ptr,
        stride_yt,
        stride_cm,
        HIDDEN_SIZE: tl.constexpr,
        MAX_AXES: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        st = tl.load(STATE_ptr)
        n_axes = (st >> 8) & 0xFF
        if (st & 1) == 0 or n_axes <= 0:
            return

        row = tl.program_id(0).to(tl.int64)
        c_row_ptr = COEFFS_ptr + row * stride_cm
        any_nz = tl.zeros((), dtype=tl.int32)
        for a in tl.static_range(MAX_AXES):
            if a < n_axes:
                da = tl.load(c_row_ptr + 2 * a + 0)
                dg = tl.load(c_row_ptr + 2 * a + 1)
                if (da != 0.0) | (dg != 0.0):
                    any_nz = 1
        if any_nz == 0:
            return

        offs = tl.arange(0, BLOCK_N)
        d_mask = offs < HIDDEN_SIZE
        row_ptr = Y_ptr + row * stride_yt + offs
        yf = tl.load(row_ptr, mask=d_mask, other=0.0).to(tl.float32)

        for a in tl.static_range(MAX_AXES):
            if a < n_axes:
                da = tl.load(c_row_ptr + 2 * a + 0)
                dg = tl.load(c_row_ptr + 2 * a + 1)
                if (da != 0.0) | (dg != 0.0):
                    dir_v = tl.load(DIR_ptr + a * HIDDEN_SIZE + offs, mask=d_mask, other=0.0)
                    yf = (1.0 + da) * yf + dg * dir_v

        tl.store(row_ptr, yf.to(Y_ptr.dtype.element_ty), mask=d_mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _canonical_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _spherical_coeffs_torch(
    dot_r: torch.Tensor,
    tot_y2: torch.Tensor,
    raw_theta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch norm-preserving spherical geodesic coefficients."""
    norm_y = torch.sqrt(torch.clamp(tot_y2, min=1e-30))
    s_perp = torch.sqrt(torch.clamp(tot_y2 - dot_r * dot_r, min=0.0))
    valid = (torch.abs(raw_theta) > 1e-8) & (tot_y2 > 1e-24) & (s_perp > 1e-6 * norm_y)
    cos_phi = torch.clamp(dot_r / norm_y, -1.0, 1.0)
    phi = torch.acos(cos_phi)
    half_pi = math.pi * 0.5
    theta = torch.clamp(raw_theta, -half_pi, half_pi)
    lim_pos = torch.clamp(phi - 1e-4, min=0.0)
    lim_neg = torch.clamp(math.pi - phi - 1e-4, min=0.0)
    theta = torch.where(theta > 0.0, torch.minimum(theta, lim_pos), torch.maximum(theta, -lim_neg))
    valid = valid & (torch.abs(theta) > 1e-8)

    safe_perp = torch.where(valid, s_perp, torch.ones_like(s_perp))
    sn = torch.sin(theta)
    cs = torch.cos(theta)
    alpha = torch.where(valid, cs - (dot_r / safe_perp) * sn, torch.ones_like(dot_r))
    gamma = torch.where(valid, (tot_y2 / safe_perp) * sn, torch.zeros_like(dot_r))
    return valid, alpha, gamma


@dataclass
class BGATable:
    """Device-resident BGA v1/v2/v3 tensor table."""

    version: int
    n_layers: int
    n_embd: int
    n_axes: int
    flags: int
    gen: int
    axis_modes: list[AxisMode]
    axis_stage_masks: list[StageMask]
    agg_gates: list[AggGateSpec]
    params4: torch.Tensor       # [2*L, A, 4] float32
    dir_v: torch.Tensor         # [2*L, A, N] float32
    det_v: torch.Tensor | None  # [2*L, A, N] float32 or None
    agg_cfg: torch.Tensor       # [2*L, A, 4] float32: (flags_f, tap_mu, tap_inv_sd, agg_thresh)
    active_sites: list[bool]    # [2*L]

    @property
    def has_det(self) -> bool:
        return bool(self.flags & BGA_FLAG_HAS_DET) and self.det_v is not None

    @property
    def has_agg(self) -> bool:
        return len(self.agg_gates) > 0


def _build_agg_cfg(n_sites: int, n_axes: int, agg_gates: Sequence[AggGateSpec]) -> np.ndarray:
    """Compile BGX3 AggGateSpec list into dense per-site float32 table [2*L, A, 4]."""
    cfg = np.zeros((n_sites, n_axes, 4), dtype=np.float32)
    for spec in agg_gates:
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
        # Every site >= first_tap checks cross-layer consensus before steering.
        for s_idx in range(first_tap, n_sites):
            f_prev = int(cfg[s_idx, a, 0])
            cfg[s_idx, a, 0] = float(f_prev | 4)
            cfg[s_idx, a, 3] = float(spec.agg_thresh)
    return cfg


def load_bga_tensor(path: str | Path, device: torch.device | str = "cuda") -> BGATable:
    """Load any BGA v1/v2/v3 file (including optional BGX3 extensions) onto the target device."""
    sc = load_bga(path)
    dev = _canonical_device(device)
    stage_masks = (
        list(sc.axis_stage_masks)
        if sc.axis_stage_masks is not None
        else [StageMask.ALL] * sc.n_axes
    )
    agg_cfg_np = _build_agg_cfg(sc.n_sites, sc.n_axes, sc.agg_gates)
    # A site is active if any axis steers (w != 0) OR serves as a read-only cross-layer tap.
    active = [
        bool(sc.active_sites[s] or np.any((agg_cfg_np[s, :, 0].astype(np.int32) & 1) != 0))
        for s in range(sc.n_sites)
    ]
    return BGATable(
        version=sc.version,
        n_layers=sc.n_layers,
        n_embd=sc.n_embd,
        n_axes=sc.n_axes,
        flags=int(sc.flags or 0),
        gen=sc.gen,
        axis_modes=list(sc.axis_modes),
        axis_stage_masks=stage_masks,
        agg_gates=list(sc.agg_gates),
        params4=torch.from_numpy(sc.params4).to(dev),
        dir_v=torch.from_numpy(sc.dir_v).to(dev),
        det_v=torch.from_numpy(sc.det_v).to(dev) if sc.det_v is not None else None,
        agg_cfg=torch.from_numpy(agg_cfg_np).to(dev),
        active_sites=active,
    )


class BGARuntimeSidecar:
    """Zero-weight-mutation BGA v1-v3 runtime sidecar with per-request gating and CUDA Graph safety."""

    def __init__(
        self,
        bga_path: str | Path,
        device: torch.device | str = "cuda",
        cuda_graph_safe: bool = True,
        *,
        per_request_gate: bool = False,
        default_gate: int = int(TokenGate.ENABLE),
        max_gate_tokens: int = 65536,
        telemetry: bool | None = None,
    ) -> None:
        self.path = str(bga_path)
        self.device = _canonical_device(device)
        self.table = load_bga_tensor(bga_path, device=self.device)
        self.enabled = True
        self.cuda_graph_safe = cuda_graph_safe
        self.per_request_gate = bool(per_request_gate)
        self.default_gate = int(default_gate)
        self.max_gate_tokens = max(1024, int(max_gate_tokens))
        if telemetry is None:
            telemetry = os.environ.get("BERYL_TELEMETRY", "0").strip().lower() in ("1", "true", "yes", "on")
        self.telemetry_enabled = bool(telemetry)
        self._block_n = _next_pow2(self.table.n_embd)
        self._num_warps = 8 if self._block_n >= 4096 else 4
        self.use_triton = (
            _HAS_TRITON
            and self.device.type == "cuda"
            and os.environ.get("BERYL_USE_TRITON", "1") != "0"
            and 1 <= self.table.n_axes <= BGA_MAX_AXES_V3
        )

        # Pre-slice contiguous per-site tensors to avoid Python view overhead on every layer.
        n_sites = 2 * self.table.n_layers
        self._p4_sites = [self.table.params4[s].contiguous() for s in range(n_sites)]
        self._dir_sites = [self.table.dir_v[s].contiguous() for s in range(n_sites)]
        self._det_sites = (
            [self.table.det_v[s].contiguous() for s in range(n_sites)]
            if self.table.has_det and self.table.det_v is not None
            else None
        )
        self._agg_cfg_sites = [self.table.agg_cfg[s].contiguous() for s in range(n_sites)]

        # Fixed-address GPU state, token_gate, cross-layer accumulator, and telemetry buffers.
        self.state_buf = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self.token_gate_mask = torch.zeros((self.max_gate_tokens,), dtype=torch.int32, device=self.device)
        self.agg_accum_buf = torch.zeros(
            (self.max_gate_tokens, self.table.n_axes), dtype=torch.float32, device=self.device
        )
        self.telemetry_buf = torch.zeros((n_sites, self.table.n_axes + 2), dtype=torch.int64, device=self.device)
        self._tel_sites = [self.telemetry_buf[s] for s in range(n_sites)]
        self._gate_host_pin = (
            torch.zeros((self.max_gate_tokens,), dtype=torch.int32, pin_memory=True)
            if self.device.type == "cuda"
            else torch.zeros((self.max_gate_tokens,), dtype=torch.int32)
        )
        self._coeff_scratch = torch.zeros(
            (4096, self.table.n_axes * 2), dtype=torch.float32, device=self.device
        )
        self._last_gate_dirty = 0
        self._sync_state_buf()
        self._handles: list[Any] = []

    def _encode_state(self) -> int:
        val = 1 if self.enabled else 0
        if self.table.has_det:
            val |= 1 << 1
        if self.per_request_gate:
            val |= 1 << 2
        val |= (int(self.table.n_axes) & 0xFF) << 8
        val |= (pack_axis_modes(self.table.axis_modes) & 0xFFFF) << 16
        # Pack as signed 32-bit int for torch.int32 fill_.
        if val >= 0x80000000:
            val -= 0x100000000
        return val

    def _encode_stage_masks(self) -> int:
        val = pack_stage_masks(self.table.axis_stage_masks, self.table.n_axes)
        if val >= 0x80000000:
            val -= 0x100000000
        return val

    def _sync_state_buf(self) -> None:
        if _is_cuda_graph_capturing(self.device):
            return
        self.state_buf[0] = self._encode_state()
        self.state_buf[1] = self._encode_stage_masks()

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)
        self._sync_state_buf()

    def set_per_request(self, on: bool) -> None:
        self.per_request_gate = bool(on)
        self._sync_state_buf()

    def reset_telemetry(self) -> None:
        """Zero all fixed-address per-site / per-axis firing counters."""
        self.telemetry_buf.zero_()

    def get_telemetry(self, *, top_k: int = 16) -> dict[str, Any]:
        """Snapshot exact runtime token/site/axis firing counts from device memory."""
        counts = self.telemetry_buf.detach().to("cpu").numpy()
        n_sites = counts.shape[0]
        n_axes = self.table.n_axes
        total_evals = int(counts[:, 0].sum())
        total_fired = int(counts[:, 1].sum())
        axis_totals = [int(counts[:, 2 + a].sum()) for a in range(n_axes)]
        site_rows: list[dict[str, Any]] = []
        for s in range(n_sites):
            ev = int(counts[s, 0])
            fd = int(counts[s, 1])
            if ev == 0 and fd == 0:
                continue
            site_rows.append(
                {
                    "site": s,
                    "layer": s // 2,
                    "sublayer": "attn" if (s % 2 == 0) else "ffn",
                    "evaluated_tokens": ev,
                    "fired_tokens": fd,
                    "fire_rate": (fd / ev) if ev > 0 else 0.0,
                    "axis_fired": [int(counts[s, 2 + a]) for a in range(n_axes)],
                }
            )
        hot_sites = sorted(site_rows, key=lambda r: (r["fire_rate"], r["fired_tokens"]), reverse=True)[:top_k]
        return {
            "telemetry_enabled": self.telemetry_enabled,
            "n_layers": self.table.n_layers,
            "n_axes": n_axes,
            "active_sites": sum(1 for x in self.table.active_sites if x),
            "total_token_site_evals": total_evals,
            "total_token_site_fires": total_fired,
            "token_site_fire_rate": (total_fired / total_evals) if total_evals > 0 else 0.0,
            "axis_fires": axis_totals,
            "axis_fire_rates": [(c / total_evals) if total_evals > 0 else 0.0 for c in axis_totals],
            "top_sites": hot_sites,
        }

    def update_token_gate(
        self,
        gate_values: Sequence[int],
        *,
        total_rows: int | None = None,
    ) -> int:
        """Update fixed-address `token_gate_mask` in-place and zero CUDA Graph padding tail.

        Each entry is a bitmask: bit 0 = GATE_ENABLE, bit 1 = GATE_IN_THINK.
        Plain 0/1 values remain fully valid (1 == GATE_ENABLE).
        """
        if _is_cuda_graph_capturing(self.device):
            return 0
        n = min(len(gate_values), self.max_gate_tokens)
        clear_to = min(max(n, int(total_rows or 0), self._last_gate_dirty), self.max_gate_tokens)
        if clear_to <= 0:
            return 0
        host_slice = self._gate_host_pin[:clear_to]
        if n > 0:
            for i in range(n):
                host_slice[i] = int(gate_values[i]) & 0xFF
        if clear_to > n:
            host_slice[n:clear_to].zero_()
        self.token_gate_mask[:clear_to].copy_(host_slice, non_blocking=(self.device.type == "cuda"))
        self._last_gate_dirty = n
        return n

    def _apply_torch_fallback(
        self,
        y2d: torch.Tensor,
        site: int,
        *,
        gate_offset: int = 0,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
        tp_sync_mode: str = "rank0_coeff",
        is_sp: bool = False,
    ) -> torch.Tensor:
        t_rows = y2d.shape[0]
        if t_rows == 0 or not self.enabled:
            return y2d
        dev = y2d.device
        p4 = self._p4_sites[site].to(dev) if self._p4_sites[site].device != dev else self._p4_sites[site]
        dv = self._dir_sites[site].to(dev) if self._dir_sites[site].device != dev else self._dir_sites[site]
        detv = (
            (self._det_sites[site].to(dev) if self._det_sites[site].device != dev else self._det_sites[site])
            if self._det_sites is not None
            else None
        )

        gate_vals: torch.Tensor | None = None
        if self.per_request_gate:
            g_mask = self.token_gate_mask.to(dev) if self.token_gate_mask.device != dev else self.token_gate_mask
            gate_vals = torch.zeros((t_rows,), dtype=torch.int32, device=dev)
            if gate_offset < g_mask.shape[0]:
                take = min(t_rows, int(g_mask.shape[0]) - gate_offset)
                gate_vals[:take] = g_mask[gate_offset : gate_offset + take]

        n_axes = self.table.n_axes
        need_sync = (not is_sp) and tp_size > 1 and tp_sync_mode not in ("none", "sp_local")
        is_authority = (not need_sync) or (tp_sync_mode == "max_coeff") or (tp_rank == 0)

        agg_cfg = self._agg_cfg_sites[site].to(dev) if self._agg_cfg_sites[site].device != dev else self._agg_cfg_sites[site]
        has_agg = self.table.has_agg
        agg_acc = self.agg_accum_buf.to(dev) if (has_agg and self.agg_accum_buf.device != dev) else self.agg_accum_buf

        coeffs = torch.zeros((t_rows, n_axes * 2), dtype=torch.float32, device=dev)
        any_enabled = gate_vals is None or bool(torch.any((gate_vals & 1) != 0).item())
        if is_authority and any_enabled:
            y_mod = y2d.to(torch.float32).clone()
            g_eff = gate_vals if gate_vals is not None else torch.ones((t_rows,), dtype=torch.int32, device=dev)
            in_prefill = (g_eff & int(TokenGate.IN_PREFILL)) != 0
            in_think = (g_eff & int(TokenGate.IN_THINK)) != 0
            in_answer = ((g_eff & int(TokenGate.IN_ANSWER)) != 0) | (~in_prefill & ~in_think)
            for a in range(n_axes):
                w = float(p4[a, 0].item())
                agg_flags = int(agg_cfg[a, 0].item()) if has_agg else 0
                is_tap = (agg_flags & 1) != 0
                if w == 0.0 and not is_tap:
                    continue
                mode = self.table.axis_modes[a]
                smask = int(self.table.axis_stage_masks[a])
                c_mean = p4[a, 1]
                fl = p4[a, 2]
                th = p4[a, 3]

                stage_ok = (g_eff & int(TokenGate.ENABLE)) != 0
                if mode.think_only:
                    stage_ok = stage_ok & in_think
                if smask != int(StageMask.ALL):
                    st_ext = torch.zeros((t_rows,), dtype=torch.bool, device=dev)
                    if smask & int(StageMask.PREFILL):
                        st_ext = st_ext | in_prefill
                    if smask & int(StageMask.THINK):
                        st_ext = st_ext | in_think
                    if smask & int(StageMask.ANSWER):
                        st_ext = st_ext | in_answer
                    stage_ok = stage_ok & st_ext

                if not bool(torch.any(stage_ok).item()):
                    continue

                probe_v = detv[a] if detv is not None else dv[a]
                if detv is not None or is_tap:
                    dot_d = torch.matmul(y_mod, probe_v)
                else:
                    dot_d = torch.zeros((t_rows,), dtype=torch.float32, device=dev)

                fired = ((dot_d > th) & stage_ok) if (detv is not None and w != 0.0) else (stage_ok if w != 0.0 else torch.zeros((t_rows,), dtype=torch.bool, device=dev))

                if has_agg:
                    take_acc = min(t_rows, self.max_gate_tokens)
                    if is_tap:
                        is_first = (agg_flags & 2) != 0
                        prev_acc = (
                            torch.zeros((take_acc,), dtype=torch.float32, device=dev)
                            if is_first
                            else agg_acc[:take_acc, a].clone()
                        )
                        tap_mu = agg_cfg[a, 1]
                        tap_inv_sd = agg_cfg[a, 2]
                        if float(tap_inv_sd.item()) < 0.0:
                            delta = (dot_d[:take_acc] > tap_mu).to(torch.float32)
                        else:
                            delta = (dot_d[:take_acc] - tap_mu) * tap_inv_sd
                        new_acc = torch.where(stage_ok[:take_acc], prev_acc + delta, prev_acc)
                        agg_acc[:take_acc, a] = new_acc
                    if (agg_flags & 4) != 0:
                        agg_th = agg_cfg[a, 3]
                        acc_cur = torch.zeros((t_rows,), dtype=torch.float32, device=dev)
                        acc_cur[:take_acc] = agg_acc[:take_acc, a]
                        fired = fired & (acc_cur > agg_th)

                if w == 0.0 or not bool(torch.any(fired).item()):
                    continue

                dot_r = torch.matmul(y_mod, dv[a])
                if mode.is_spherical:
                    tot_y2 = torch.sum(y_mod * y_mod, dim=-1)
                    sig = dot_d if detv is not None else dot_r
                    raw_theta = w * torch.maximum(sig - c_mean, fl)
                    valid, alpha, gamma = _spherical_coeffs_torch(dot_r, tot_y2, raw_theta)
                    active = fired & valid
                    da = torch.where(active, alpha - 1.0, torch.zeros_like(alpha))
                    dg = torch.where(active, gamma, torch.zeros_like(gamma))
                    coeffs[:, 2 * a + 0] = da
                    coeffs[:, 2 * a + 1] = dg
                    if bool(torch.any(active).item()):
                        y_mod[active] = (
                            alpha[active].unsqueeze(-1) * y_mod[active]
                            + gamma[active].unsqueeze(-1) * dv[a].unsqueeze(0)
                        )
                else:
                    excess = torch.maximum(dot_r - c_mean, fl)
                    c_vec = torch.where(fired, w * excess, torch.zeros_like(excess))
                    nz = c_vec != 0.0
                    coeffs[:, 2 * a + 1] = -c_vec
                    if bool(torch.any(nz).item()):
                        y_mod[nz] = y_mod[nz] - c_vec[nz].unsqueeze(-1) * dv[a].unsqueeze(0)

        if need_sync:
            if tp_sync_mode == "rank0_coeff":
                if all_reduce_fn is not None:
                    all_reduce_fn(coeffs, op="sum")
                else:
                    import torch.distributed as dist

                    dist.all_reduce(coeffs, op=dist.ReduceOp.SUM, group=tp_group)
            elif tp_sync_mode == "max_coeff":
                if all_reduce_fn is not None:
                    all_reduce_fn(coeffs, op="max")
                else:
                    import torch.distributed as dist

                    dist.all_reduce(coeffs, op=dist.ReduceOp.MAX, group=tp_group)
            else:
                raise ValueError(f"Unsupported tp_sync_mode: {tp_sync_mode}")

        row_nz = torch.any(coeffs != 0.0, dim=1)
        if self.telemetry_enabled:
            gated_rows = (
                int(torch.sum((gate_vals & 1) != 0).item())
                if gate_vals is not None
                else int(t_rows)
            )
            self.telemetry_buf[site, 0] += gated_rows
            self.telemetry_buf[site, 1] += int(torch.sum(row_nz).item())
            for a in range(n_axes):
                a_nz = (coeffs[:, 2 * a + 0] != 0.0) | (coeffs[:, 2 * a + 1] != 0.0)
                self.telemetry_buf[site, 2 + a] += int(torch.sum(a_nz).item())
        if not bool(torch.any(row_nz).item()):
            return y2d
        idx = torch.nonzero(row_nz, as_tuple=False).squeeze(1)
        y_sub = y2d.index_select(0, idx).to(torch.float32)
        c_sub = coeffs.index_select(0, idx)
        for a in range(n_axes):
            da = c_sub[:, 2 * a + 0]
            dg = c_sub[:, 2 * a + 1]
            ma = (da != 0.0) | (dg != 0.0)
            if bool(torch.any(ma).item()):
                y_sub[ma] = (1.0 + da[ma]).unsqueeze(-1) * y_sub[ma] + dg[ma].unsqueeze(-1) * dv[a].unsqueeze(0)
        y2d.index_copy_(0, idx, y_sub.to(y2d.dtype))
        return y2d

    def apply_site(
        self,
        y: torch.Tensor,
        site: int,
        *,
        gate_offset: int = 0,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
        tp_sync_mode: str = "rank0_coeff",
        is_sp: bool = False,
    ) -> torch.Tensor:
        """Apply BGA v1-v3 steering at sublayer write site `site`. Benign/gated-off rows stay 0-ULP."""
        if not self.enabled or not self.table.active_sites[site]:
            return y
        orig_shape = y.shape
        n_embd = orig_shape[-1]
        if n_embd != self.table.n_embd:
            return y

        y2d = y.reshape(-1, n_embd)
        t_rows = y2d.shape[0]
        if t_rows == 0:
            return y

        if self.use_triton and y2d.is_cuda and y2d.stride(-1) == 1 and y2d.device == self.device:
            det_ptr = self._det_sites[site] if self._det_sites is not None else self._dir_sites[site]
            need_sync = (not is_sp) and tp_size > 1 and tp_sync_mode not in ("none", "sp_local")
            if not need_sync:
                _bga3_fused_inplace_kernel[(t_rows,)](
                    y2d,
                    self._p4_sites[site],
                    self._dir_sites[site],
                    det_ptr,
                    self.state_buf,
                    self.token_gate_mask,
                    self._tel_sites[site],
                    self._agg_cfg_sites[site],
                    self.agg_accum_buf,
                    y2d.stride(0),
                    int(gate_offset),
                    self.max_gate_tokens,
                    HIDDEN_SIZE=n_embd,
                    MAX_AXES=self.table.n_axes,
                    BLOCK_N=self._block_n,
                    TRACK_TELEMETRY=self.telemetry_enabled,
                    HAS_AGG=self.table.has_agg,
                    num_warps=self._num_warps,
                )
                return y

            cols = self.table.n_axes * 2
            if t_rows <= self._coeff_scratch.shape[0]:
                coeffs = self._coeff_scratch[:t_rows, :cols]
            else:
                coeffs = torch.empty((t_rows, cols), dtype=torch.float32, device=self.device)

            is_auth = (tp_rank == 0) if tp_sync_mode == "rank0_coeff" else True
            _bga3_probe_coeffs_kernel[(t_rows,)](
                y2d,
                self._p4_sites[site],
                self._dir_sites[site],
                det_ptr,
                self.state_buf,
                self.token_gate_mask,
                coeffs,
                y2d.stride(0),
                coeffs.stride(0),
                int(gate_offset),
                self.max_gate_tokens,
                HIDDEN_SIZE=n_embd,
                MAX_AXES=self.table.n_axes,
                BLOCK_N=self._block_n,
                IS_AUTHORITY=is_auth,
                num_warps=self._num_warps,
            )
            if tp_sync_mode == "rank0_coeff":
                if all_reduce_fn is not None:
                    all_reduce_fn(coeffs, op="sum")
                else:
                    import torch.distributed as dist

                    dist.all_reduce(coeffs, op=dist.ReduceOp.SUM, group=tp_group)
            elif tp_sync_mode == "max_coeff":
                if all_reduce_fn is not None:
                    all_reduce_fn(coeffs, op="max")
                else:
                    import torch.distributed as dist

                    dist.all_reduce(coeffs, op=dist.ReduceOp.MAX, group=tp_group)
            else:
                raise ValueError(f"Unsupported tp_sync_mode: {tp_sync_mode}")

            _bga3_apply_coeffs_inplace_kernel[(t_rows,)](
                y2d,
                self._dir_sites[site],
                self.state_buf,
                coeffs,
                y2d.stride(0),
                coeffs.stride(0),
                HIDDEN_SIZE=n_embd,
                MAX_AXES=self.table.n_axes,
                BLOCK_N=self._block_n,
                num_warps=self._num_warps,
            )
            return y

        out2d = self._apply_torch_fallback(
            y2d,
            site,
            gate_offset=gate_offset,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            all_reduce_fn=all_reduce_fn,
            tp_sync_mode=tp_sync_mode,
            is_sp=is_sp,
        )
        return out2d.reshape(orig_shape)

    def attach_hf_layers(self, layers: Sequence[Any]) -> int:
        """Attach BGA forward hooks to any list of HuggingFace decoder layers.

        Inspects `linear_attn` / `self_attn` for half=0 and `mlp` for half=1.
        """
        if len(layers) != self.table.n_layers:
            raise ValueError(f"Layer mismatch: model has {len(layers)}, sidecar has {self.table.n_layers}")
        attached = 0
        for l_idx, layer in enumerate(layers):
            attn_mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn", None)
            if attn_mod is not None and self.table.active_sites[2 * l_idx]:
                site0 = 2 * l_idx

                def _make_attn_hook(s: int):
                    def _hook(_mod, _inp, out):
                        if isinstance(out, tuple):
                            return (self.apply_site(out[0], s),) + out[1:]
                        return self.apply_site(out, s)
                    return _hook

                self._handles.append(attn_mod.register_forward_hook(_make_attn_hook(site0)))
                attached += 1

            mlp_mod = getattr(layer, "mlp", None)
            if mlp_mod is not None and self.table.active_sites[2 * l_idx + 1]:
                site1 = 2 * l_idx + 1

                def _make_mlp_hook(s: int):
                    def _hook(_mod, _inp, out):
                        if isinstance(out, tuple):
                            return (self.apply_site(out[0], s),) + out[1:]
                        return self.apply_site(out, s)
                    return _hook

                self._handles.append(mlp_mod.register_forward_hook(_make_mlp_hook(site1)))
                attached += 1
        return attached

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
