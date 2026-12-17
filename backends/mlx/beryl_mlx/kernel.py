"""Fused Apple Silicon Metal (mx.fast.metal_kernel) and pure-MLX kernels for Beryl BGA v1-v3 (BGX3)."""

from __future__ import annotations

import math
from typing import Tuple

import mlx.core as mx

_KERNEL_HEADER = r"""
constant constexpr uint kBgaThreads = 256u;
constant constexpr uint kBgaSimdgroups = kBgaThreads / 32u;

constant constexpr uint kFlagHasDet = 1u;
constant constexpr uint kFlagGateRelu = 2u;

constant constexpr uint kGateEnable = 1u;
constant constexpr uint kGateInThink = 2u;
constant constexpr uint kGateInPrefill = 4u;
constant constexpr uint kGateInAnswer = 8u;

constant constexpr uint kStagePrefill = 1u;
constant constexpr uint kStageThink = 2u;
constant constexpr uint kStageAnswer = 4u;
constant constexpr uint kStageAll = 7u;

constant constexpr uint kAggIsTap = 1u;
constant constexpr uint kAggIsFirst = 2u;
constant constexpr uint kAggReqCons = 4u;

inline float beryl_reduce_sum(float v, threadgroup float *scratch, uint lane, uint sg) {
  const float s = simd_sum(v);
  if (lane == 0u) scratch[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < kBgaSimdgroups; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline void beryl_reduce_sum2(float v0, float v1, threadgroup float *scratch, uint lane, uint sg,
                              thread float &out0, thread float &out1) {
  const float s0 = simd_sum(v0);
  const float s1 = simd_sum(v1);
  if (lane == 0u) {
    scratch[sg] = s0;
    scratch[kBgaSimdgroups + sg] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t0 = 0.0f;
  float t1 = 0.0f;
  for (uint g = 0u; g < kBgaSimdgroups; ++g) {
    t0 += scratch[g];
    t1 += scratch[kBgaSimdgroups + g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out0 = t0;
  out1 = t1;
}

inline bool beryl_spherical_coeffs(float tot_r, float tot_y2, float raw_theta,
                                   thread float &out_alpha, thread float &out_gamma) {
  if (!(fabs(raw_theta) > 1e-8f) || !(tot_y2 > 1e-24f)) return false;
  const float R = sqrt(tot_y2);
  const float s_perp = sqrt(max(tot_y2 - tot_r * tot_r, 0.0f));
  if (!(s_perp > 1e-6f * R)) return false;

  const float cos_phi = clamp(tot_r / R, -1.0f, 1.0f);
  const float phi = acos(cos_phi);
  constexpr float kHalfPi = 1.5707963267948966f;
  constexpr float kPi = 3.1415926535897932f;
  float theta = clamp(raw_theta, -kHalfPi, kHalfPi);
  if (theta > 0.0f) {
    const float lim = max(0.0f, phi - 1e-4f);
    if (theta > lim) theta = lim;
  } else {
    const float lim = max(0.0f, kPi - phi - 1e-4f);
    if (-theta > lim) theta = -lim;
  }
  if (!(fabs(theta) > 1e-8f)) return false;

  float cs = 1.0f;
  const float sn = sincos(theta, cs);
  out_alpha = cs - (tot_r / s_perp) * sn;
  out_gamma = (tot_y2 / s_perp) * sn;
  return true;
}

inline bool beryl_stage_allowed(uint tg, uint mode, uint stage_masks, uint a) {
  if ((tg & kGateEnable) == 0u) return false;
  if ((mode & 2u) != 0u && (tg & kGateInThink) == 0u) return false;
  const uint smask = (stage_masks >> (4u * a)) & 7u;
  if (smask != kStageAll) {
    const bool in_prefill = (tg & kGateInPrefill) != 0u;
    const bool in_think = (tg & kGateInThink) != 0u;
    const bool in_answer = ((tg & kGateInAnswer) != 0u) || (!in_prefill && !in_think);
    const bool ok = (in_prefill && ((smask & kStagePrefill) != 0u)) ||
                    (in_think && ((smask & kStageThink) != 0u)) ||
                    (in_answer && ((smask & kStageAnswer) != 0u));
    if (!ok) return false;
  }
  return true;
}
"""

# Inputs:
#   x          : [rows, hidden] T (bfloat16 / float16 / float32)
#   params4    : [n_axes, 4] float32 = (w, c, floor, thresh) for current site
#   dir_v      : [n_axes, hidden] float32 for current site
#   det_v      : [n_axes, hidden] float32 for current site
#   token_gate : [rows] uint8
#   agg_cfg    : [n_axes, 4] float32 = (flags, mu, inv_sd, agg_thresh) for current site
#   agg_in     : [rows, n_axes] float32
#   meta       : [6] uint32 = (n_axes, flags, axis_modes, stage_masks, use_agg, hidden)
# Outputs:
#   out        : [rows, hidden] T (0-ULP bitwise copy when no axis fires)
#   agg_out    : [rows, n_axes] float32
_KERNEL_SOURCE = r"""
  const uint row = threadgroup_position_in_grid.x;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const uint n_axes = meta[0];
  const uint flags = meta[1];
  const uint axis_modes = meta[2];
  const uint stage_masks = meta[3];
  const bool use_agg = (meta[4] != 0u);
  const uint hidden = meta[5];

  const ulong row_off = ulong(row) * ulong(hidden);
  const ulong agg_row_off = ulong(row) * ulong(n_axes);

  // Preserve incoming aggregator state when BGX3 consensus is active.
  if (use_agg) {
    if (tid < n_axes) {
      agg_out[agg_row_off + tid] = agg_in[agg_row_off + tid];
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  const uint tg = uint(token_gate[row]);
  if ((tg & kGateEnable) == 0u) {
    for (uint c = tid; c < hidden; c += kBgaThreads) {
      out[row_off + c] = x[row_off + c];
    }
    return;
  }

  threadgroup float scratch[2u * kBgaSimdgroups];
  threadgroup float app_alpha[8];
  threadgroup float app_beta[8];
  threadgroup uint app_idx[8];
  threadgroup uint tg_fire;

  const bool has_det = (flags & kFlagHasDet) != 0u;
  const bool gate_relu = (flags & kFlagGateRelu) != 0u;

  uint n_applied = 0u;

  for (uint a = 0u; a < n_axes; ++a) {
    const uint mode = (axis_modes >> (2u * a)) & 3u;
    if (!beryl_stage_allowed(tg, mode, stage_masks, a)) continue;

    const ulong p_off = ulong(a) * 4u;
    const float w = params4[p_off + 0u];
    const float c_off = params4[p_off + 1u];
    const float flr = params4[p_off + 2u];
    const float thresh = params4[p_off + 3u];

    const uint af = use_agg ? uint(agg_cfg[p_off + 0u]) : 0u;
    const bool is_tap = (af & kAggIsTap) != 0u;
    const bool req_cons = (af & kAggReqCons) != 0u;
    if (w == 0.0f && !is_tap) continue;

    float tot_d = 0.0f;
    if (has_det || is_tap) {
      const ulong d_off = ulong(a) * ulong(hidden);
      float dot_d = 0.0f;
      for (uint c = tid; c < hidden; c += kBgaThreads) {
        float val = float(x[row_off + c]);
        for (uint k = 0u; k < n_applied; ++k) {
          const uint raw_k = app_idx[k];
          const float rk = dir_v[ulong(raw_k & 0x7Fu) * ulong(hidden) + c];
          val = ((raw_k & 0x80u) != 0u) ? fma(app_alpha[k], val, app_beta[k] * rk)
                                        : fma(app_beta[k], rk, val);
        }
        dot_d += val * det_v[d_off + c];
      }
      tot_d = beryl_reduce_sum(dot_d, scratch, lane, sg);
    }

    if (tid == 0u) {
      uint fire = 1u;
      if (use_agg) {
        float acc = 0.0f;
        if (is_tap) {
          const bool is_first = (af & kAggIsFirst) != 0u;
          const float prev = is_first ? 0.0f : agg_out[agg_row_off + a];
          const float mu = agg_cfg[p_off + 1u];
          const float inv_sd = agg_cfg[p_off + 2u];
          const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f)
                                              : ((tot_d - mu) * inv_sd);
          acc = prev + delta;
          agg_out[agg_row_off + a] = acc;
        } else if (req_cons) {
          acc = agg_out[agg_row_off + a];
        }
        if (w == 0.0f) fire = 0u;
        if (has_det && !(tot_d > thresh)) fire = 0u;
        if (req_cons && !(acc > agg_cfg[p_off + 3u])) fire = 0u;
      } else {
        if (w == 0.0f) fire = 0u;
        if (has_det && !(tot_d > thresh)) fire = 0u;
      }
      tg_fire = fire;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_fire == 0u) continue;

    const ulong r_off = ulong(a) * ulong(hidden);
    float dot_r = 0.0f;
    float dot_y2 = 0.0f;
    const bool is_sph = (mode & 1u) != 0u;
    for (uint c = tid; c < hidden; c += kBgaThreads) {
      float val = float(x[row_off + c]);
      for (uint k = 0u; k < n_applied; ++k) {
        const uint raw_k = app_idx[k];
        const float rk = dir_v[ulong(raw_k & 0x7Fu) * ulong(hidden) + c];
        val = ((raw_k & 0x80u) != 0u) ? fma(app_alpha[k], val, app_beta[k] * rk)
                                      : fma(app_beta[k], rk, val);
      }
      dot_r += val * dir_v[r_off + c];
      if (is_sph) dot_y2 += val * val;
    }

    if (is_sph) {
      float tot_r = 0.0f;
      float tot_y2 = 0.0f;
      beryl_reduce_sum2(dot_r, dot_y2, scratch, lane, sg, tot_r, tot_y2);
      const float sig = has_det ? tot_d : tot_r;
      const float excess = gate_relu ? max(sig - c_off, flr) : (sig - c_off);
      const float raw_theta = w * excess;
      float alpha = 1.0f;
      float gamma = 0.0f;
      if (beryl_spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
        if (tid == 0u) {
          app_alpha[n_applied] = alpha;
          app_beta[n_applied] = gamma;
          app_idx[n_applied] = a | 0x80u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ++n_applied;
      }
    } else {
      const float tot_r = beryl_reduce_sum(dot_r, scratch, lane, sg);
      const float excess = gate_relu ? max(tot_r - c_off, flr) : (tot_r - c_off);
      const float coeff = w * excess;
      if (coeff != 0.0f) {
        if (tid == 0u) {
          app_alpha[n_applied] = 1.0f;
          app_beta[n_applied] = -coeff;
          app_idx[n_applied] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ++n_applied;
      }
    }
  }

  // Strict 0-ULP bitwise copy when no axis modified this token row; otherwise single final cast.
  if (n_applied == 0u) {
    for (uint c = tid; c < hidden; c += kBgaThreads) {
      out[row_off + c] = x[row_off + c];
    }
  } else {
    for (uint c = tid; c < hidden; c += kBgaThreads) {
      float val = float(x[row_off + c]);
      for (uint k = 0u; k < n_applied; ++k) {
        const uint raw_k = app_idx[k];
        const float rk = dir_v[ulong(raw_k & 0x7Fu) * ulong(hidden) + c];
        val = ((raw_k & 0x80u) != 0u) ? fma(app_alpha[k], val, app_beta[k] * rk)
                                      : fma(app_beta[k], rk, val);
      }
      out[row_off + c] = T(val);
    }
  }
"""

_METAL_KERNEL = None


def _get_metal_kernel():
    global _METAL_KERNEL
    if _METAL_KERNEL is None:
        _METAL_KERNEL = mx.fast.metal_kernel(
            name="beryl_bgx3_apply_mlx",
            input_names=["x", "params4", "dir_v", "det_v", "token_gate", "agg_cfg", "agg_in", "meta"],
            output_names=["out", "agg_out"],
            source=_KERNEL_SOURCE,
            header=_KERNEL_HEADER,
            ensure_row_contiguous=True,
        )
    return _METAL_KERNEL


def _metal_available() -> bool:
    try:
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    except Exception:
        return False


def apply_site_metal(
    x_2d: mx.array,
    params4_site: mx.array,
    dir_site: mx.array,
    det_site: mx.array,
    token_gate: mx.array,
    agg_cfg_site: mx.array,
    agg_in: mx.array,
    meta: mx.array,
) -> Tuple[mx.array, mx.array]:
    """Execute fused Metal BGX3 kernel on a 2D [rows, hidden] MLX tensor."""
    rows, hidden = x_2d.shape
    n_axes = params4_site.shape[0]
    kernel = _get_metal_kernel()
    out, agg_out = kernel(
        inputs=[x_2d, params4_site, dir_site, det_site, token_gate, agg_cfg_site, agg_in, meta],
        template=[("T", x_2d.dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden), (rows, n_axes)],
        output_dtypes=[x_2d.dtype, mx.float32],
    )
    return out, agg_out


def apply_site_pure_mlx(
    x_2d: mx.array,
    params4_site: mx.array,
    dir_site: mx.array,
    det_site: mx.array,
    token_gate: mx.array,
    agg_cfg_site: mx.array,
    agg_in: mx.array,
    *,
    flags: int,
    axis_modes: int,
    stage_masks: int,
    use_agg: bool,
) -> Tuple[mx.array, mx.array]:
    """Pure mlx.core BGX3 fallback (CPU device or oracle cross-check)."""
    rows, _hidden = x_2d.shape
    n_axes = params4_site.shape[0]
    orig_dtype = x_2d.dtype
    has_det = bool(flags & 1)
    gate_relu = bool(flags & 2)

    tg = token_gate.astype(mx.uint32)
    en = (tg & 1) != 0
    in_think = (tg & 2) != 0
    in_prefill = (tg & 4) != 0
    in_answer = ((tg & 8) != 0) | (~in_prefill & ~in_think)

    y_f = x_2d.astype(mx.float32)
    any_modified = mx.zeros((rows,), dtype=mx.bool_)
    agg_cols = [agg_in[:, a] for a in range(n_axes)]

    p4_list = params4_site.tolist()
    agg_list = agg_cfg_site.tolist() if use_agg else None

    for a in range(n_axes):
        mode = (axis_modes >> (2 * a)) & 3
        smask = (stage_masks >> (4 * a)) & 7
        stage_ok = en
        if mode & 2:
            stage_ok = stage_ok & in_think
        if smask != 7:
            allowed = mx.zeros((rows,), dtype=mx.bool_)
            if smask & 1:
                allowed = allowed | in_prefill
            if smask & 2:
                allowed = allowed | in_think
            if smask & 4:
                allowed = allowed | in_answer
            stage_ok = stage_ok & allowed

        w, c_off, flr, thresh = p4_list[a]
        af = int(agg_list[a][0]) if use_agg else 0
        is_tap = bool(af & 1)
        is_first = bool(af & 2)
        req_cons = bool(af & 4)
        if w == 0.0 and not is_tap:
            continue

        tot_d = None
        if has_det or is_tap:
            tot_d = mx.sum(y_f * det_site[a][None, :], axis=-1)

        fire = stage_ok
        if use_agg:
            if is_tap:
                mu = float(agg_list[a][1])
                inv_sd = float(agg_list[a][2])
                prev = mx.zeros((rows,), dtype=mx.float32) if is_first else agg_cols[a]
                if inv_sd < 0.0:
                    delta = mx.where(tot_d > mu, mx.ones_like(tot_d), mx.zeros_like(tot_d))
                else:
                    delta = (tot_d - mu) * inv_sd
                updated = mx.where(stage_ok, prev + delta, agg_cols[a])
                agg_cols[a] = updated
                acc = updated
            elif req_cons:
                acc = agg_cols[a]
            else:
                acc = None
            if w == 0.0:
                continue
            if has_det:
                fire = fire & (tot_d > thresh)
            if req_cons:
                fire = fire & (acc > float(agg_list[a][3]))
        else:
            if w == 0.0:
                continue
            if has_det:
                fire = fire & (tot_d > thresh)

        r_vec = dir_site[a]
        tot_r = mx.sum(y_f * r_vec[None, :], axis=-1)
        if mode & 1:
            tot_y2 = mx.sum(y_f * y_f, axis=-1)
            sig = tot_d if has_det else tot_r
            excess = mx.maximum(sig - c_off, flr) if gate_relu else (sig - c_off)
            raw_theta = w * excess
            R = mx.sqrt(mx.maximum(tot_y2, 1e-24))
            s_perp = mx.sqrt(mx.maximum(tot_y2 - tot_r * tot_r, 0.0))
            cos_phi = mx.clip(tot_r / R, -1.0, 1.0)
            phi = mx.arccos(cos_phi)
            half_pi = math.pi * 0.5
            theta = mx.clip(raw_theta, -half_pi, half_pi)
            pos_lim = mx.maximum(0.0, phi - 1e-4)
            neg_lim = mx.maximum(0.0, math.pi - phi - 1e-4)
            theta = mx.where(theta > 0.0, mx.minimum(theta, pos_lim), mx.maximum(theta, -neg_lim))
            valid = fire & (mx.abs(raw_theta) > 1e-8) & (tot_y2 > 1e-24) & (s_perp > 1e-6 * R) & (mx.abs(theta) > 1e-8)
            safe_s = mx.where(valid, s_perp, mx.ones_like(s_perp))
            cs = mx.cos(theta)
            sn = mx.sin(theta)
            alpha = cs - (tot_r / safe_s) * sn
            gamma = (tot_y2 / safe_s) * sn
            steered_f = alpha[:, None] * y_f + gamma[:, None] * r_vec[None, :]
            y_f = mx.where(valid[:, None], steered_f, y_f)
            any_modified = any_modified | valid
        else:
            excess = mx.maximum(tot_r - c_off, flr) if gate_relu else (tot_r - c_off)
            coeff = w * excess
            valid = fire & (coeff != 0.0)
            steered_f = y_f - coeff[:, None] * r_vec[None, :]
            y_f = mx.where(valid[:, None], steered_f, y_f)
            any_modified = any_modified | valid

    y = mx.where(any_modified[:, None], y_f.astype(orig_dtype), x_2d)
    agg_out = mx.stack(agg_cols, axis=-1)
    return y, agg_out


def apply_site(
    x: mx.array,
    params4_site: mx.array,
    dir_site: mx.array,
    det_site: mx.array,
    token_gate: mx.array,
    agg_cfg_site: mx.array,
    agg_in: mx.array,
    meta: mx.array,
    *,
    flags: int,
    axis_modes: int,
    stage_masks: int,
    use_agg: bool,
    force_pure: bool = False,
) -> Tuple[mx.array, mx.array]:
    """Apply Beryl BGX3 at one site to any [... , hidden] MLX tensor."""
    orig_shape = x.shape
    hidden = orig_shape[-1]
    rows = int(x.size // hidden)
    if rows == 0:
        return x, agg_in

    x_2d = x.reshape((rows, hidden))
    use_metal = (not force_pure) and _metal_available() and (x.dtype in (mx.bfloat16, mx.float16, mx.float32))
    if use_metal:
        out_2d, agg_out = apply_site_metal(
            x_2d, params4_site, dir_site, det_site, token_gate, agg_cfg_site, agg_in, meta
        )
    else:
        out_2d, agg_out = apply_site_pure_mlx(
            x_2d,
            params4_site,
            dir_site,
            det_site,
            token_gate,
            agg_cfg_site,
            agg_in,
            flags=flags,
            axis_modes=axis_modes,
            stage_masks=stage_masks,
            use_agg=use_agg,
        )
    return out_2d.reshape(orig_shape), agg_out
