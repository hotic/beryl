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
