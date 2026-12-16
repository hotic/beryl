"""Fused Triton JIT kernels and PyTorch math helpers for BGA v1 / v2 / v3 (BGX3)."""

from __future__ import annotations

import math
import os

import torch

_FORCE_TORCH = os.environ.get("BERYL_FORCE_TORCH", "0") == "1"

try:
    if _FORCE_TORCH:
        raise ImportError("forced torch fallback")
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _triton_stage_ok(tg, mode, smask, in_prefill, in_think, in_answer):
        stage_ok = tl.where(((mode & 2) == 0) | ((tg & 2) != 0), 1, 0)
        stage_ok_ext = tl.where(
            (smask == 7)
            | ((in_prefill != 0) & ((smask & 1) != 0))
            | ((in_think != 0) & ((smask & 2) != 0))
            | ((in_answer != 0) & ((smask & 4) != 0)),
            1,
            0,
        )
        return stage_ok & stage_ok_ext

    @triton.jit
    def _triton_spherical_coeffs(dot_r, tot_y2, raw_theta):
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
        safe_perp = tl.where(valid, s_perp, 1.0)
        sn = tl.sin(theta)
        cs = tl.cos(theta)
        alpha = tl.where(valid, cs - (dot_r / safe_perp) * sn, 1.0)
        gamma = tl.where(valid, (tot_y2 / safe_perp) * sn, 0.0)
        return valid, alpha, gamma

    @triton.jit
    def _bga3_fused_inplace_kernel(
        Y_ptr,
        P4_ptr,       # [n_axes, 4] float32: (w, c, floor, thresh)
        DIR_ptr,      # [n_axes, N] float32
        DET_ptr,      # [n_axes, N] float32 (valid if has_det)
        STATE_ptr,    # [2] int32: [0]=en|has_det|use_gate|gate_relu|axes|modes, [1]=packed StageMasks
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
        gate_relu = (st >> 3) & 1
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
                smask = (st_masks >> (4 * a)) & 7
                stage_ok = _triton_stage_ok(tg, mode, smask, in_prefill, in_think, in_answer)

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
                            tot_y2 = tl.sum(yf * yf, axis=0)
                            sig = tl.where(has_det != 0, dot_d, dot_r)
                            excess = tl.where(gate_relu != 0, tl.maximum(sig - c_mean, floor_v), sig - c_mean)
                            raw_theta = w * excess
                            valid, alpha, gamma = _triton_spherical_coeffs(dot_r, tot_y2, raw_theta)
                            if valid:
                                yf = alpha * yf + gamma * dir_v
                                modified = 1
                                if TRACK_TELEMETRY:
                                    tl.atomic_add(TEL_ptr + 2 + a, 1)
                        else:
                            excess = tl.where(gate_relu != 0, tl.maximum(dot_r - c_mean, floor_v), dot_r - c_mean)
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
        AGG_CFG_ptr,  # [n_axes, 4] float32: (flags_f, tap_mu, tap_inv_sd, agg_thresh)
        AGG_ACC_ptr,  # [gate_len, n_axes] float32 running cross-layer accumulator
        stride_yt,
        stride_cm,
        gate_offset,
        gate_len,
        HIDDEN_SIZE: tl.constexpr,
        MAX_AXES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_AUTHORITY: tl.constexpr,
        HAS_AGG: tl.constexpr = False,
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
        gate_relu = (st >> 3) & 1
        offs = tl.arange(0, BLOCK_N)
        d_mask = offs < HIDDEN_SIZE
        yf = tl.load(Y_ptr + row * stride_yt + offs, mask=d_mask, other=0.0).to(tl.float32)
        acc_row_ok = row < gate_len

        for a in tl.static_range(MAX_AXES):
            da = tl.full((), 0.0, tl.float32)  # alpha - 1.0 (0.0 for linear or no-op)
            dg = tl.full((), 0.0, tl.float32)  # gamma for spherical, -coeff for linear
            if a < n_axes:
                mode = (st >> (16 + 2 * a)) & 3
                smask = (st_masks >> (4 * a)) & 7
                stage_ok = _triton_stage_ok(tg, mode, smask, in_prefill, in_think, in_answer)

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
                            tot_y2 = tl.sum(yf * yf, axis=0)
                            sig = tl.where(has_det != 0, dot_d, dot_r)
                            excess = tl.where(gate_relu != 0, tl.maximum(sig - c_mean, floor_v), sig - c_mean)
                            raw_theta = w * excess
                            valid, alpha, gamma = _triton_spherical_coeffs(dot_r, tot_y2, raw_theta)
                            if valid:
                                da = alpha - 1.0
                                dg = gamma
                                yf = alpha * yf + gamma * dir_v
                        else:
                            excess = tl.where(gate_relu != 0, tl.maximum(dot_r - c_mean, floor_v), dot_r - c_mean)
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
        TEL_ptr,
        stride_yt,
        stride_cm,
        HIDDEN_SIZE: tl.constexpr,
        MAX_AXES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TRACK_TELEMETRY: tl.constexpr = False,
    ):
        st = tl.load(STATE_ptr)
        n_axes = (st >> 8) & 0xFF
        if (st & 1) == 0 or n_axes <= 0:
            return

        row = tl.program_id(0).to(tl.int64)
        c_row_ptr = COEFFS_ptr + row * stride_cm
        if TRACK_TELEMETRY:
            tl.atomic_add(TEL_ptr + 0, 1)
        any_nz = tl.zeros((), dtype=tl.int32)
        for a in tl.static_range(MAX_AXES):
            if a < n_axes:
                da = tl.load(c_row_ptr + 2 * a + 0)
                dg = tl.load(c_row_ptr + 2 * a + 1)
                if (da != 0.0) | (dg != 0.0):
                    any_nz = 1
                    if TRACK_TELEMETRY:
                        tl.atomic_add(TEL_ptr + 2 + a, 1)
        if any_nz == 0:
            return

        if TRACK_TELEMETRY:
            tl.atomic_add(TEL_ptr + 1, 1)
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
