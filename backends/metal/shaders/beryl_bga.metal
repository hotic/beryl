#include "beryl_metal/bga_abi.h"

#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kBgaThreads = BERYL_BGA_ROW_THREADS;
constant constexpr uint kBgaSimdgroups = kBgaThreads / 32u;

inline float beryl_reduce_sum(float v, threadgroup float *scratch, uint lane, uint sg) {
  const float s = simd_sum(v);
  if (lane == 0u) scratch[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < kBgaSimdgroups; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline float beryl_reduce_max(float v, threadgroup float *scratch, uint lane, uint sg) {
  const float m = simd_max(v);
  if (lane == 0u) scratch[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < kBgaSimdgroups; ++g) total = max(total, scratch[g]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline float beryl_silu(float x) {
  // Below -ln(FLT_MAX) ~= -88.722839, FP32 exp(-x) overflows to +inf so sigmoid(x) == 0.
  if (x <= -88.722839f) return 0.0f;
  if (x >= 0.0f) return x / (1.0f + exp(-x));
  const float ex = exp(x);
  return (x * ex) / (1.0f + ex);
}

inline bool beryl_f32_nonzero(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) != 0u;
}

// Exact norm-preserving geodesic rotation coefficients inside span(y, r):
//   y' = alpha * y + gamma * r,  ||y'||_2 == ||y||_2.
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
  if ((tg & BERYL_TOKEN_GATE_ENABLE) == 0u) return false;
  if ((mode & 2u) != 0u && (tg & BERYL_TOKEN_GATE_IN_THINK) == 0u) return false;
  const uint smask = (stage_masks >> (4u * a)) & 7u;
  if (smask != BERYL_STAGE_ALL) {
    const bool in_prefill = (tg & BERYL_TOKEN_GATE_IN_PREFILL) != 0u;
    const bool in_think = (tg & BERYL_TOKEN_GATE_IN_THINK) != 0u;
    const bool in_answer = ((tg & BERYL_TOKEN_GATE_IN_ANSWER) != 0u) || (!in_prefill && !in_think);
    const bool ok = (in_prefill && ((smask & BERYL_STAGE_PREFILL) != 0u)) ||
                    (in_think && ((smask & BERYL_STAGE_THINK) != 0u)) ||
                    (in_answer && ((smask & BERYL_STAGE_ANSWER) != 0u));
    if (!ok) return false;
  }
  return true;
}

// Single-thread (tid == 0) BGX3 cross-layer consensus update + firing decision,
// broadcast to the whole threadgroup via tg_fire.
inline bool beryl_eval_agg(bool use_agg, device const float4 *agg_cfg, device float *agg_accum,
                           uint idx, uint a, uint n_axes, uint row, float tot_d, bool has_det,
                           float thresh, float w, uint tid, threadgroup uint &tg_fire) {
  if (tid == 0u) {
    uint fire = 1u;
    if (use_agg) {
      const float4 ac = agg_cfg[idx];
      const uint af = uint(ac.x);
      const bool is_tap = (af & BERYL_BGA_AGG_IS_TAP) != 0u;
      const bool req_cons = (af & BERYL_BGA_AGG_REQ_CONS) != 0u;
      const ulong acc_i = ulong(row) * ulong(n_axes) + ulong(a);
      float acc = 0.0f;
      if (is_tap) {
        const bool is_first = (af & BERYL_BGA_AGG_IS_FIRST) != 0u;
        const float prev = is_first ? 0.0f : agg_accum[acc_i];
        const float mu = ac.y;
        const float inv_sd = ac.z;
        const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f) : ((tot_d - mu) * inv_sd);
        acc = prev + delta;
        agg_accum[acc_i] = acc;
      } else if (req_cons) {
        acc = agg_accum[acc_i];
      }
      if (w == 0.0f) fire = 0u;
      if (has_det && !(tot_d > thresh)) fire = 0u;
      if (req_cons && !(acc > ac.w)) fire = 0u;
    } else {
      if (w == 0.0f) fire = 0u;
      if (has_det && !(tot_d > thresh)) fire = 0u;
    }
    tg_fire = fire;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tg_fire != 0u;
}

template <typename T>
inline float beryl_eval_running_f32(device const T *row_ptr,
                                    device const float *dir_v,
                                    uint hidden,
                                    uint col,
                                    uint n_applied,
                                    threadgroup const float *app_alpha,
                                    threadgroup const float *app_beta,
                                    threadgroup const uint *app_idx) {
  float v = float(row_ptr[col]);
  for (uint j = 0u; j < n_applied; ++j) {
    const uint raw_j = app_idx[j];
    const float rj = dir_v[ulong(raw_j & 0x7FFFFFFFu) * hidden + col];
    if ((raw_j & 0x80000000u) != 0u) {
      v = fma(app_alpha[j], v, app_beta[j] * rj);
    } else {
      v = fma(app_beta[j], rj, v);
    }
  }
  return v;
}

template <typename T>
inline void beryl_bga_apply_generic_impl(device T *branch,
                                         device const float4 *params4,
                                         device const float *dir_v,
                                         device const float *det_v,
                                         device const uint8_t *token_gate,
                                         constant BerylBgaParams &p,
                                         device const float4 *agg_cfg,
                                         device float *agg_accum,
                                         threadgroup float *scratch,
                                         threadgroup uint &tg_fire,
                                         threadgroup float *app_alpha,
                                         threadgroup float *app_beta,
                                         threadgroup uint *app_idx,
                                         uint group, uint tid, uint lane, uint sg) {
  if (group >= p.rows) return;

  const bool use_tg = (p.use_token_gate & BERYL_BGA_CTRL_TOKEN_GATE) != 0u;
  const bool use_agg = (p.use_token_gate & BERYL_BGA_CTRL_AGG_GATES) != 0u;
  const uint tg = use_tg ? uint(token_gate[group]) : BERYL_TOKEN_GATE_ENABLE;
  if ((tg & BERYL_TOKEN_GATE_ENABLE) == 0u) return;

  device T *row_ptr = branch + ulong(group) * p.hidden;
  const bool has_det = (p.flags & BERYL_BGA_FLAG_HAS_DET) != 0u;
  const bool gate_relu = (p.flags & BERYL_BGA_FLAG_GATE_RELU) != 0u;
  const uint base_idx = p.site * p.n_axes;
  const uint max_axes = min(p.n_axes, uint(BERYL_BGA_MAX_AXES));
  uint n_applied = 0u;

  for (uint a = 0u; a < max_axes; ++a) {
    const uint mode = (p.axis_modes >> (2u * a)) & 3u;
    if (!beryl_stage_allowed(tg, mode, p.stage_masks, a)) continue;

    const uint idx = base_idx + a;
    const float4 ap = params4[idx];
    const uint af = use_agg ? uint(agg_cfg[idx].x) : 0u;
    const bool is_tap = (af & BERYL_BGA_AGG_IS_TAP) != 0u;
    if (ap.x == 0.0f && !is_tap) continue;

    float tot_d = 0.0f;
    if (has_det || is_tap) {
      device const float *d = det_v + ulong(idx) * p.hidden;
      float dot_d = 0.0f;
      for (uint c = tid; c < p.hidden; c += kBgaThreads) {
        dot_d += beryl_eval_running_f32(row_ptr, dir_v, p.hidden, c, n_applied,
                                        app_alpha, app_beta, app_idx) * d[c];
      }
      tot_d = beryl_reduce_sum(dot_d, scratch, lane, sg);
    }

    if (!beryl_eval_agg(use_agg, agg_cfg, agg_accum, idx, a, p.n_axes, group,
                        tot_d, has_det, ap.w, ap.x, tid, tg_fire)) {
      continue;
    }

    device const float *r = dir_v + ulong(idx) * p.hidden;
    float dot_r = 0.0f;
    float dot_y2 = 0.0f;
    for (uint c = tid; c < p.hidden; c += kBgaThreads) {
      const float v = beryl_eval_running_f32(row_ptr, dir_v, p.hidden, c, n_applied,
                                             app_alpha, app_beta, app_idx);
      dot_r += v * r[c];
      if ((mode & 1u) != 0u) dot_y2 += v * v;
    }
    const float tot_r = beryl_reduce_sum(dot_r, scratch, lane, sg);

    if ((mode & 1u) != 0u) {
      const float tot_y2 = beryl_reduce_sum(dot_y2, scratch, lane, sg);
      const float sig = has_det ? tot_d : tot_r;
      const float excess = gate_relu ? max(sig - ap.y, ap.z) : (sig - ap.y);
      const float raw_theta = ap.x * excess;
      float alpha = 1.0f;
      float gamma = 0.0f;
      if (beryl_spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
        if (tid == 0u) {
          app_alpha[n_applied] = alpha;
          app_beta[n_applied] = gamma;
          app_idx[n_applied] = idx | 0x80000000u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ++n_applied;
      }
    } else {
      const float excess = gate_relu ? max(tot_r - ap.y, ap.z) : (tot_r - ap.y);
      const float coeff = ap.x * excess;
      if (coeff != 0.0f) {
        if (tid == 0u) {
          app_alpha[n_applied] = 1.0f;
          app_beta[n_applied] = -coeff;
          app_idx[n_applied] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ++n_applied;
      }
    }
  }

  if (n_applied > 0u) {
    for (uint c = tid; c < p.hidden; c += kBgaThreads) {
      row_ptr[c] = T(beryl_eval_running_f32(row_ptr, dir_v, p.hidden, c, n_applied,
                                            app_alpha, app_beta, app_idx));
    }
  }
}

template <typename T>
inline void beryl_bop_observe_impl(device const T *branch,
                                   device const float *probe_vec,
                                   device float *scores,
                                   constant BerylBopSiteParams &p,
                                   threadgroup float *scratch,
                                   uint group, uint tid, uint lane, uint sg) {
  if (group >= p.rows) return;
  device const T *row_ptr = branch + ulong(group) * p.hidden;
  float acc = 0.0f;
  for (uint c = tid; c < p.hidden; c += kBgaThreads) {
    acc = fma(float(row_ptr[c]), probe_vec[c], acc);
  }
  const float tot = beryl_reduce_sum(acc, scratch, lane, sg);
  if (tid == 0u) {
    const float delta = (tot - p.mu) * p.inv_sd;
    scores[group] = (p.is_first != 0u) ? delta : (scores[group] + delta);
  }
}

template <typename T>
inline void beryl_brl_route_impl(device const T *branch,
                                 device const float *route_vec,
                                 device const int32_t *row_slots,
                                 device const uint8_t *is_boundary,
                                 device float *route_scores,
                                 device int32_t *slot_latched,
                                 constant BerylBrlRouteParams &p,
                                 threadgroup float *scratch,
                                 uint group, uint tid, uint lane, uint sg) {
  if (group >= p.rows) return;
  const int32_t slot = row_slots[group];
  if (is_boundary[group] == 0u || slot < 0 || uint(slot) >= p.max_slots) {
    if (tid == 0u && p.is_first_route != 0u) {
      route_scores[group] = 0.0f;
    }
    return;
  }

  device const T *row_ptr = branch + ulong(group) * p.hidden;
  float acc = 0.0f;
  for (uint c = tid; c < p.hidden; c += kBgaThreads) {
    acc = fma(float(row_ptr[c]), route_vec[c], acc);
  }
  const float tot = beryl_reduce_sum(acc, scratch, lane, sg);
  if (tid == 0u) {
    const float delta = (tot - p.mu) * p.inv_sd;
    const float score = (p.is_first_route != 0u) ? delta : (route_scores[group] + delta);
    route_scores[group] = score;
    if (p.is_last_route != 0u) {
      slot_latched[slot] = (score > p.thresh) ? 1 : 0;
    }
  }
}

template <typename T>
inline void beryl_brl_silu_impl(device T *branch,
                                device const float *B,
                                device const float *bias,
                                device const float *U_T,
                                device const int32_t *row_slots,
                                device const int32_t *slot_latched,
                                constant BerylBrlBlockParams &p,
                                threadgroup float *scratch,
                                threadgroup float *z_tg,
                                threadgroup uint &tg_nz,
                                uint group, uint tid, uint lane, uint sg) {
  if (group >= p.rows || p.rank == 0u || p.rank > BERYL_BRL_MAX_RANK) return;
  const int32_t slot = row_slots[group];
  if (slot < 0 || uint(slot) >= p.max_slots) return;
  if (slot_latched[slot] == 0) return;

  device T *row_ptr = branch + ulong(group) * p.hidden;
  float max_abs_z = 0.0f;
  for (uint r = 0u; r < p.rank; ++r) {
    device const float *b_row = B + ulong(r) * p.hidden;
    float acc = 0.0f;
    for (uint c = tid; c < p.hidden; c += kBgaThreads) {
      acc = fma(float(row_ptr[c]), b_row[c], acc);
    }
    const float tot = beryl_reduce_sum(acc, scratch, lane, sg);
    if (tid == 0u) {
      const float zr = beryl_silu(tot + bias[r]);
      z_tg[r] = zr;
      max_abs_z = max(max_abs_z, fabs(zr));
    }
  }
  if (tid == 0u) {
    tg_nz = beryl_f32_nonzero(max_abs_z) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_nz == 0u) return;

  for (uint c = tid; c < p.hidden; c += kBgaThreads) {
    float delta = 0.0f;
    for (uint r = 0u; r < p.rank; ++r) {
      delta = fma(z_tg[r], U_T[ulong(r) * p.hidden + c], delta);
    }
    if (beryl_f32_nonzero(delta)) {
      row_ptr[c] = T(float(row_ptr[c]) + delta);
    }
  }
}

template <typename T>
inline void beryl_brl_orthorot_impl(device T *branch,
                                    device const float *Q_T,
                                    device const float *M,
                                    device const int32_t *row_slots,
                                    device const int32_t *slot_latched,
                                    constant BerylBrlBlockParams &p,
                                    threadgroup float *scratch,
                                    threadgroup float *p_tg,
                                    threadgroup float *c_tg,
                                    uint group, uint tid, uint lane, uint sg) {
  if (group >= p.rows || p.rank < 2u || p.rank > BERYL_BRL_MAX_RANK) return;
  const int32_t slot = row_slots[group];
  if (slot < 0 || uint(slot) >= p.max_slots) return;
  if (slot_latched[slot] == 0) return;

  device T *row_ptr = branch + ulong(group) * p.hidden;
  for (uint r = 0u; r < p.rank; ++r) {
    device const float *q_row = Q_T + ulong(r) * p.hidden;
    float acc = 0.0f;
    for (uint c = tid; c < p.hidden; c += kBgaThreads) {
      acc = fma(float(row_ptr[c]), q_row[c], acc);
    }
    const float tot = beryl_reduce_sum(acc, scratch, lane, sg);
    if (tid == 0u) p_tg[r] = tot;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_max_abs = 0.0f;
  for (uint i = tid; i < p.rank; i += kBgaThreads) {
    device const float *m_row = M + ulong(i) * p.rank;
    float acc = 0.0f;
    for (uint j = 0u; j < p.rank; ++j) {
      acc = fma(m_row[j], p_tg[j], acc);
    }
    c_tg[i] = acc;
    local_max_abs = max(local_max_abs, fabs(acc));
  }
  const float max_abs_c = beryl_reduce_max(local_max_abs, scratch, lane, sg);
  if (!beryl_f32_nonzero(max_abs_c)) return;

  for (uint c = tid; c < p.hidden; c += kBgaThreads) {
    float delta = 0.0f;
    for (uint r = 0u; r < p.rank; ++r) {
      delta = fma(c_tg[r], Q_T[ulong(r) * p.hidden + c], delta);
    }
    if (beryl_f32_nonzero(delta)) {
      row_ptr[c] = T(float(row_ptr[c]) + delta);
    }
  }
}

} // namespace

// Fast register-resident path for hidden == 2048 (256 threads x 2 float4 = 2048 floats, BF16).
// Benign or gated-off tokens perform zero writes to `branch` (0-ULP bitwise pass-through).
kernel void beryl_bga_apply_2048(device bfloat *branch [[buffer(0)]],
                                 device const float4 *params4 [[buffer(1)]],
                                 device const float4 *dir_v [[buffer(2)]],
                                 device const float4 *det_v [[buffer(3)]],
                                 device const uint8_t *token_gate [[buffer(4)]],
                                 constant BerylBgaParams &p [[buffer(5)]],
                                 device const float4 *agg_cfg [[buffer(6)]],
                                 device float *agg_accum [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group >= p.rows) return;

  const bool use_tg = (p.use_token_gate & BERYL_BGA_CTRL_TOKEN_GATE) != 0u;
  const bool use_agg = (p.use_token_gate & BERYL_BGA_CTRL_AGG_GATES) != 0u;
  const uint tg = use_tg ? uint(token_gate[group]) : BERYL_TOKEN_GATE_ENABLE;
  if ((tg & BERYL_TOKEN_GATE_ENABLE) == 0u) return;

  constexpr uint kHidden = 2048u;
  constexpr uint kVec = kHidden / 4u;
  constexpr uint kPerThread = kVec / kBgaThreads;

  threadgroup float scratch[kBgaSimdgroups];
  threadgroup uint tg_fire;

  device bfloat *row_ptr = branch + ulong(group) * kHidden;
  float4 yv[kPerThread];
  for (uint k = 0u; k < kPerThread; ++k) {
    const uint c = (tid + k * kBgaThreads) * 4u;
    yv[k] = float4(float(row_ptr[c + 0u]), float(row_ptr[c + 1u]),
                   float(row_ptr[c + 2u]), float(row_ptr[c + 3u]));
  }

  const bool has_det = (p.flags & BERYL_BGA_FLAG_HAS_DET) != 0u;
  const bool gate_relu = (p.flags & BERYL_BGA_FLAG_GATE_RELU) != 0u;
  const uint base_idx = p.site * p.n_axes;
  bool any_fired = false;

  for (uint a = 0u; a < p.n_axes; ++a) {
    const uint mode = (p.axis_modes >> (2u * a)) & 3u;
    if (!beryl_stage_allowed(tg, mode, p.stage_masks, a)) continue;

    const uint idx = base_idx + a;
    const float4 ap = params4[idx]; // (w, c, floor, thresh)
    const uint af = use_agg ? uint(agg_cfg[idx].x) : 0u;
    const bool is_tap = (af & BERYL_BGA_AGG_IS_TAP) != 0u;
    if (ap.x == 0.0f && !is_tap) continue;

    float tot_d = 0.0f;
    if (has_det || is_tap) {
      device const float4 *d4 = det_v + ulong(idx) * kVec;
      float dot_d = 0.0f;
      for (uint k = 0u; k < kPerThread; ++k) {
        const uint vi = tid + k * kBgaThreads;
        dot_d += dot(yv[k], d4[vi]);
      }
      tot_d = beryl_reduce_sum(dot_d, scratch, lane, sg);
    }

    if (!beryl_eval_agg(use_agg, agg_cfg, agg_accum, idx, a, p.n_axes, group,
                        tot_d, has_det, ap.w, ap.x, tid, tg_fire)) {
      continue;
    }

    device const float4 *r4 = dir_v + ulong(idx) * kVec;
    float4 rv[kPerThread];
    float dot_r = 0.0f;
    float dot_y2 = 0.0f;
    for (uint k = 0u; k < kPerThread; ++k) {
      const uint vi = tid + k * kBgaThreads;
      rv[k] = r4[vi];
      dot_r += dot(yv[k], rv[k]);
      if ((mode & 1u) != 0u) dot_y2 += dot(yv[k], yv[k]);
    }
    const float tot_r = beryl_reduce_sum(dot_r, scratch, lane, sg);

    if ((mode & 1u) != 0u) {
      const float tot_y2 = beryl_reduce_sum(dot_y2, scratch, lane, sg);
      const float sig = has_det ? tot_d : tot_r;
      const float excess = gate_relu ? max(sig - ap.y, ap.z) : (sig - ap.y);
      const float raw_theta = ap.x * excess;
      float alpha = 1.0f;
      float gamma = 0.0f;
      if (beryl_spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
        for (uint k = 0u; k < kPerThread; ++k) {
          yv[k] = fma(alpha, yv[k], gamma * rv[k]);
        }
        any_fired = true;
      }
    } else {
      const float excess = gate_relu ? max(tot_r - ap.y, ap.z) : (tot_r - ap.y);
      const float coeff = ap.x * excess;
      if (coeff != 0.0f) {
        for (uint k = 0u; k < kPerThread; ++k) {
          yv[k] = fma(-coeff, rv[k], yv[k]);
        }
        any_fired = true;
      }
    }
  }

  if (any_fired) {
    for (uint k = 0u; k < kPerThread; ++k) {
      const uint c = (tid + k * kBgaThreads) * 4u;
      row_ptr[c + 0u] = bfloat(yv[k].x);
      row_ptr[c + 1u] = bfloat(yv[k].y);
      row_ptr[c + 2u] = bfloat(yv[k].z);
      row_ptr[c + 3u] = bfloat(yv[k].w);
    }
  }
}

// Generic BF16 path for arbitrary hidden dimensions (e.g. 2560, 3072, 4096, 5120, 7168).
kernel void beryl_bga_apply_generic(device bfloat *branch [[buffer(0)]],
                                    device const float4 *params4 [[buffer(1)]],
                                    device const float *dir_v [[buffer(2)]],
                                    device const float *det_v [[buffer(3)]],
                                    device const uint8_t *token_gate [[buffer(4)]],
                                    constant BerylBgaParams &p [[buffer(5)]],
                                    device const float4 *agg_cfg [[buffer(6)]],
                                    device float *agg_accum [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup uint tg_fire;
  threadgroup float app_alpha[BERYL_BGA_MAX_AXES];
  threadgroup float app_beta[BERYL_BGA_MAX_AXES];
  threadgroup uint app_idx[BERYL_BGA_MAX_AXES];
  beryl_bga_apply_generic_impl<bfloat>(branch, params4, dir_v, det_v, token_gate, p,
                                       agg_cfg, agg_accum, scratch, tg_fire,
                                       app_alpha, app_beta, app_idx, group, tid, lane, sg);
}

// Generic FP16 path (MLX float16 checkpoints / Apple Silicon half activations).
kernel void beryl_bga_apply_f16_generic(device half *branch [[buffer(0)]],
                                        device const float4 *params4 [[buffer(1)]],
                                        device const float *dir_v [[buffer(2)]],
                                        device const float *det_v [[buffer(3)]],
                                        device const uint8_t *token_gate [[buffer(4)]],
                                        constant BerylBgaParams &p [[buffer(5)]],
                                        device const float4 *agg_cfg [[buffer(6)]],
                                        device float *agg_accum [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup uint tg_fire;
  threadgroup float app_alpha[BERYL_BGA_MAX_AXES];
  threadgroup float app_beta[BERYL_BGA_MAX_AXES];
  threadgroup uint app_idx[BERYL_BGA_MAX_AXES];
  beryl_bga_apply_generic_impl<half>(branch, params4, dir_v, det_v, token_gate, p,
                                     agg_cfg, agg_accum, scratch, tg_fire,
                                     app_alpha, app_beta, app_idx, group, tid, lane, sg);
}

// Generic FP32 path (llama.cpp Metal intermediate activations and FP32 parity reference).
kernel void beryl_bga_apply_f32_generic(device float *branch [[buffer(0)]],
                                        device const float4 *params4 [[buffer(1)]],
                                        device const float *dir_v [[buffer(2)]],
                                        device const float *det_v [[buffer(3)]],
                                        device const uint8_t *token_gate [[buffer(4)]],
                                        constant BerylBgaParams &p [[buffer(5)]],
                                        device const float4 *agg_cfg [[buffer(6)]],
                                        device float *agg_accum [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup uint tg_fire;
  threadgroup float app_alpha[BERYL_BGA_MAX_AXES];
  threadgroup float app_beta[BERYL_BGA_MAX_AXES];
  threadgroup uint app_idx[BERYL_BGA_MAX_AXES];
  beryl_bga_apply_generic_impl<float>(branch, params4, dir_v, det_v, token_gate, p,
                                      agg_cfg, agg_accum, scratch, tg_fire,
                                      app_alpha, app_beta, app_idx, group, tid, lane, sg);
}

// Read-only BOP1 overthink probe kernels (strict 0-ULP on `branch`).
kernel void beryl_bop_observe_f32(device const float *branch [[buffer(0)]],
                                  device const float *probe_vec [[buffer(1)]],
                                  device float *scores [[buffer(2)]],
                                  constant BerylBopSiteParams &p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_bop_observe_impl<float>(branch, probe_vec, scores, p, scratch, group, tid, lane, sg);
}

kernel void beryl_bop_observe_f16(device const half *branch [[buffer(0)]],
                                  device const float *probe_vec [[buffer(1)]],
                                  device float *scores [[buffer(2)]],
                                  constant BerylBopSiteParams &p [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_bop_observe_impl<half>(branch, probe_vec, scores, p, scratch, group, tid, lane, sg);
}

kernel void beryl_bop_observe_bf16(device const bfloat *branch [[buffer(0)]],
                                   device const float *probe_vec [[buffer(1)]],
                                   device float *scores [[buffer(2)]],
                                   constant BerylBopSiteParams &p [[buffer(3)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_bop_observe_impl<bfloat>(branch, probe_vec, scores, p, scratch, group, tid, lane, sg);
}

// Read-only BRL1 AutoRoute boundary probe kernels (strict 0-ULP on `branch`).
kernel void beryl_brl_route_f32(device const float *branch [[buffer(0)]],
                                device const float *route_vec [[buffer(1)]],
                                device const int32_t *row_slots [[buffer(2)]],
                                device const uint8_t *is_boundary [[buffer(3)]],
                                device float *route_scores [[buffer(4)]],
                                device int32_t *slot_latched [[buffer(5)]],
                                constant BerylBrlRouteParams &p [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_brl_route_impl<float>(branch, route_vec, row_slots, is_boundary, route_scores,
                              slot_latched, p, scratch, group, tid, lane, sg);
}

kernel void beryl_brl_route_f16(device const half *branch [[buffer(0)]],
                                device const float *route_vec [[buffer(1)]],
                                device const int32_t *row_slots [[buffer(2)]],
                                device const uint8_t *is_boundary [[buffer(3)]],
                                device float *route_scores [[buffer(4)]],
                                device int32_t *slot_latched [[buffer(5)]],
                                constant BerylBrlRouteParams &p [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_brl_route_impl<half>(branch, route_vec, row_slots, is_boundary, route_scores,
                             slot_latched, p, scratch, group, tid, lane, sg);
}

kernel void beryl_brl_route_bf16(device const bfloat *branch [[buffer(0)]],
                                 device const float *route_vec [[buffer(1)]],
                                 device const int32_t *row_slots [[buffer(2)]],
                                 device const uint8_t *is_boundary [[buffer(3)]],
                                 device float *route_scores [[buffer(4)]],
                                 device int32_t *slot_latched [[buffer(5)]],
                                 constant BerylBrlRouteParams &p [[buffer(6)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  beryl_brl_route_impl<bfloat>(branch, route_vec, row_slots, is_boundary, route_scores,
                               slot_latched, p, scratch, group, tid, lane, sg);
}

// In-place BRL1 OP_LOWRANK_SILU kernels (strict 0-ULP on bypassed/unlatched/zero-delta entries).
kernel void beryl_brl_silu_f32(device float *branch [[buffer(0)]],
                               device const float *B [[buffer(1)]],
                               device const float *bias [[buffer(2)]],
                               device const float *U_T [[buffer(3)]],
                               device const int32_t *row_slots [[buffer(4)]],
                               device const int32_t *slot_latched [[buffer(5)]],
                               constant BerylBrlBlockParams &p [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float z_tg[BERYL_BRL_MAX_RANK];
  threadgroup uint tg_nz;
  beryl_brl_silu_impl<float>(branch, B, bias, U_T, row_slots, slot_latched, p,
                             scratch, z_tg, tg_nz, group, tid, lane, sg);
}

kernel void beryl_brl_silu_f16(device half *branch [[buffer(0)]],
                               device const float *B [[buffer(1)]],
                               device const float *bias [[buffer(2)]],
                               device const float *U_T [[buffer(3)]],
                               device const int32_t *row_slots [[buffer(4)]],
                               device const int32_t *slot_latched [[buffer(5)]],
                               constant BerylBrlBlockParams &p [[buffer(6)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float z_tg[BERYL_BRL_MAX_RANK];
  threadgroup uint tg_nz;
  beryl_brl_silu_impl<half>(branch, B, bias, U_T, row_slots, slot_latched, p,
                            scratch, z_tg, tg_nz, group, tid, lane, sg);
}

kernel void beryl_brl_silu_bf16(device bfloat *branch [[buffer(0)]],
                                device const float *B [[buffer(1)]],
                                device const float *bias [[buffer(2)]],
                                device const float *U_T [[buffer(3)]],
                                device const int32_t *row_slots [[buffer(4)]],
                                device const int32_t *slot_latched [[buffer(5)]],
                                constant BerylBrlBlockParams &p [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float z_tg[BERYL_BRL_MAX_RANK];
  threadgroup uint tg_nz;
  beryl_brl_silu_impl<bfloat>(branch, B, bias, U_T, row_slots, slot_latched, p,
                              scratch, z_tg, tg_nz, group, tid, lane, sg);
}

// In-place BRL1 OP_ORTHO_ROT kernels (norm-preserving rotation + strict 0-ULP bypass).
kernel void beryl_brl_orthorot_f32(device float *branch [[buffer(0)]],
                                   device const float *Q_T [[buffer(1)]],
                                   device const float *M [[buffer(2)]],
                                   device const int32_t *row_slots [[buffer(3)]],
                                   device const int32_t *slot_latched [[buffer(4)]],
                                   constant BerylBrlBlockParams &p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float p_tg[BERYL_BRL_MAX_RANK];
  threadgroup float c_tg[BERYL_BRL_MAX_RANK];
  beryl_brl_orthorot_impl<float>(branch, Q_T, M, row_slots, slot_latched, p,
                                 scratch, p_tg, c_tg, group, tid, lane, sg);
}

kernel void beryl_brl_orthorot_f16(device half *branch [[buffer(0)]],
                                   device const float *Q_T [[buffer(1)]],
                                   device const float *M [[buffer(2)]],
                                   device const int32_t *row_slots [[buffer(3)]],
                                   device const int32_t *slot_latched [[buffer(4)]],
                                   constant BerylBrlBlockParams &p [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float p_tg[BERYL_BRL_MAX_RANK];
  threadgroup float c_tg[BERYL_BRL_MAX_RANK];
  beryl_brl_orthorot_impl<half>(branch, Q_T, M, row_slots, slot_latched, p,
                                scratch, p_tg, c_tg, group, tid, lane, sg);
}

kernel void beryl_brl_orthorot_bf16(device bfloat *branch [[buffer(0)]],
                                    device const float *Q_T [[buffer(1)]],
                                    device const float *M [[buffer(2)]],
                                    device const int32_t *row_slots [[buffer(3)]],
                                    device const int32_t *slot_latched [[buffer(4)]],
                                    constant BerylBrlBlockParams &p [[buffer(5)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kBgaSimdgroups];
  threadgroup float p_tg[BERYL_BRL_MAX_RANK];
  threadgroup float c_tg[BERYL_BRL_MAX_RANK];
  beryl_brl_orthorot_impl<bfloat>(branch, Q_T, M, row_slots, slot_latched, p,
                                  scratch, p_tg, c_tg, group, tid, lane, sg);
}
