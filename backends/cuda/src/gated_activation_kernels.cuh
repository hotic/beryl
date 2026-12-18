#pragma once

// CUDA device helpers and BGX3 fused gated-activation kernels.
// Included inside beryl::cuda's anonymous namespace by gated_activation.cu.

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float f4_dot(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Compute exact norm-preserving spherical rotation coefficients (alpha, gamma) such that:
//   y' = alpha * y + gamma * r,  ||y'||_2 == ||y||_2,
// rotating y inside span(y, r) by angle raw_theta (positive toward +r, negative away from +r),
// clamped safely away from the poles to avoid division by zero or overshoot.
__device__ __forceinline__ bool spherical_coeffs(float tot_r, float tot_y2, float raw_theta,
                                                 float& out_alpha, float& out_gamma) {
    if (!(fabsf(raw_theta) > 1e-8f) || !(tot_y2 > 1e-24f)) return false;
    const float R = sqrtf(tot_y2);
    const float s_perp = sqrtf(fmaxf(tot_y2 - tot_r * tot_r, 0.0f));
    if (!(s_perp > 1e-6f * R)) return false;
    const float cos_phi = fminf(1.0f, fmaxf(-1.0f, tot_r / R));
    const float phi = acosf(cos_phi);
    constexpr float kHalfPi = 1.5707963267948966f;
    constexpr float kPi = 3.1415926535897932f;
    float theta = fminf(kHalfPi, fmaxf(-kHalfPi, raw_theta));
    if (theta > 0.0f) {
        const float lim = fmaxf(0.0f, phi - 1e-4f);
        if (theta > lim) theta = lim;
    } else {
        const float lim = fmaxf(0.0f, kPi - phi - 1e-4f);
        if (-theta > lim) theta = -lim;
    }
    if (!(fabsf(theta) > 1e-8f)) return false;
    float sn = 0.0f, cs = 1.0f;
    sincosf(theta, &sn, &cs);
    out_alpha = cs - (tot_r / s_perp) * sn;
    out_gamma = (tot_y2 / s_perp) * sn;
    return true;
}

__device__ __forceinline__ bool bga_stage_allowed(uint8_t tg, int mode, uint32_t stage_masks, int a) {
    if ((tg & kBgaGateEnable) == 0u) return false;
    if ((mode & 2) != 0 && (tg & kBgaGateInThink) == 0u) return false;
    const uint32_t smask = (stage_masks >> (4u * (uint32_t) a)) & 7u;
    if (smask != kBgaStageAll) {
        const bool in_prefill = (tg & kBgaGateInPrefill) != 0u;
        const bool in_think = (tg & kBgaGateInThink) != 0u;
        const bool in_answer = ((tg & kBgaGateInAnswer) != 0u) || (!in_prefill && !in_think);
        const bool ok = (in_prefill && ((smask & kBgaStagePrefill) != 0u)) ||
                        (in_think && ((smask & kBgaStageThink) != 0u)) ||
                        (in_answer && ((smask & kBgaStageAnswer) != 0u));
        if (!ok) return false;
    }
    return true;
}

// Single-thread (lane == 0) cross-layer consensus update + firing decision.
// Returns 1 if steering should proceed on this (row, site, axis), else 0 (0-ULP skip).
__device__ __forceinline__ int bga_eval_agg(const float4* agg_cfg, float* agg_accum, int idx, int a, int n_axes,
                                            unsigned row, float tot_d, bool has_det, float thresh, float w) {
    const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
    const bool is_tap = (af & 1) != 0;
    const bool req_cons = (af & 4) != 0;
    float acc = 0.0f;
    const bool row_ok = (agg_accum != nullptr) && (row < (unsigned) kBgaMaxAggTokens);
    const size_t acc_i = (size_t) row * (size_t) n_axes + (size_t) a;
    if (is_tap && row_ok) {
        const bool is_first = (af & 2) != 0;
        const float prev = is_first ? 0.0f : agg_accum[acc_i];
        const float mu = agg_cfg[idx].y;
        const float inv_sd = agg_cfg[idx].z;
        const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f) : ((tot_d - mu) * inv_sd);
        acc = prev + delta;
        agg_accum[acc_i] = acc;
    } else if (req_cons && row_ok) {
        acc = agg_accum[acc_i];
    }
    if (w == 0.0f) return 0;
    if (has_det && !(tot_d > thresh)) return 0;
    if (req_cons && !(acc > agg_cfg[idx].w)) return 0;
    return 1;
}

// One CTA per token: vectorized float4 fast path (n_embd <= 4096, multiple of 4).
// Supports 1..4 OR-gated axes in a single pass over bo kept in registers.
// On benign tokens (no axis fires), never loads dir and never stores bo (0-ULP bitwise untouched).
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_vec4_kernel(float* __restrict__ bo, const float4* __restrict__ params,
                              const float* __restrict__ dir, const float* __restrict__ det,
                              const int* __restrict__ state, const uint8_t* token_gate,
                              const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                              int site, int n_vec) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int base_idx = site * n_axes;
    bool any_active = false;
    for (int a = 0; a < n_axes; ++a) {
        const int am = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        const bool is_tap = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx + a].x & 1) != 0);
        if ((params[base_idx + a].x != 0.0f || is_tap) && bga_stage_allowed(tg, am, st_masks, a)) any_active = true;
    }
    if (!any_active) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }

    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* d4_all = has_det ? reinterpret_cast<const float4*>(det) : reinterpret_cast<const float4*>(dir);
    const float4* r4_all = reinterpret_cast<const float4*>(dir);

    // Stage axis-0 detector weights before pdl_wait (PDL2 overlap with producer tail).
    float4 dv0[kMaxV4];
    const bool tap0 = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx].x & 1) != 0);
    const int am0 = (int) ((static_cast<uint32_t>(st) >> 16u) & 3u);
    const bool stage0 = (has_det || tap0) && (params[base_idx].x != 0.0f || tap0) && bga_stage_allowed(tg, am0, st_masks, 0);
    if (stage0) {
        const float4* d4 = d4_all + (size_t) base_idx * (size_t) n_vec;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) dv0[k] = __ldg(d4 + i);
        }
    }

    pdl_wait();

    float4* y4 = reinterpret_cast<float4*>(bo) + (size_t) blockIdx.x * (size_t) n_vec;
    float4 yv[kMaxV4];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) yv[k] = y4[i];
    }

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;

    bool modified = false;
    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];  // x=w, y=c, z=floor, w=thresh
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;

        if (has_det || is_tap || req_cons) {
            float dot_d = 0.0f;
            if (has_det || is_tap) {
                if (a == 0 && stage0) {
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], dv0[k]);
                    }
                } else {
                    const float4* d4 = d4_all + (size_t) idx * (size_t) n_vec;
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], __ldg(d4 + i));
                    }
                }
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float4* r4 = r4_all + (size_t) idx * (size_t) n_vec;
        float4 rv[kMaxV4];
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) {
                float4 r = __ldg(r4 + i);
                rv[k] = r;
                dot_r += f4_dot(yv[k], r);
                if ((mode & 1) != 0) dot_y2 += f4_dot(yv[k], yv[k]);
            }
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    const bool gate_relu = (st & 4) != 0;
                    float sig = has_det ? s_dot_d : tot_r;
                    float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                    float raw_theta = ap.x * excess;
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    const bool gate_relu = (st & 4) != 0;
                    float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                    s_coeff = ap.x * excess;
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(-coeff, rv[k].x, yv[k].x), fmaf(-coeff, rv[k].y, yv[k].y),
                                        fmaf(-coeff, rv[k].z, yv[k].z), fmaf(-coeff, rv[k].w, yv[k].w));
                }
            }
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(alpha, yv[k].x, gamma * rv[k].x), fmaf(alpha, yv[k].y, gamma * rv[k].y),
                                        fmaf(alpha, yv[k].z, gamma * rv[k].z), fmaf(alpha, yv[k].w, gamma * rv[k].w));
                }
            }
        }
    }

    if (modified) {
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) y4[i] = yv[k];
        }
    }
    pdl_launch_dependents();
}

// Generic scalar fallback for arbitrary n_embd.
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_generic_kernel(float* __restrict__ bo, const float4* __restrict__ params,
                                 const float* __restrict__ dir, const float* __restrict__ det,
                                 const int* __restrict__ state, const uint8_t* token_gate,
                                 const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                 int site, int n_embd) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    pdl_wait();
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_launch_dependents();
        return;
    }
    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* y = bo + (size_t) blockIdx.x * (size_t) n_embd;
    const int base_idx = site * n_axes;

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;

    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;
        const size_t off = (size_t) idx * (size_t) n_embd;

        if (has_det || is_tap || req_cons) {
            if (has_det || is_tap) {
                const float* d = (has_det ? det : dir) + off;
                float dot_d = 0.0f;
                for (int i = tid; i < n_embd; i += kThreads) dot_d = fmaf(y[i], d[i], dot_d);
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float* r = dir + off;
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
        for (int i = tid; i < n_embd; i += kThreads) {
            const float yi = y[i];
            dot_r = fmaf(yi, r[i], dot_r);
            if ((mode & 1) != 0) dot_y2 = fmaf(yi, yi, dot_y2);
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    const bool gate_relu = (st & 4) != 0;
                    float sig = has_det ? s_dot_d : tot_r;
                    float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                    float raw_theta = ap.x * excess;
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    const bool gate_relu = (st & 4) != 0;
                    float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                    s_coeff = ap.x * excess;
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(-coeff, r[i], y[i]);
            __syncthreads();
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(alpha, y[i], gamma * r[i]);
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

// Fused runtime-gated multi-axis Fisher-LDA ablation + BF16 residual add (vec4 fast path).
// When disabled, inactive, or no detector fires, never loads dir and adds bo directly into x
// with __float2bfloat16_rn(__fadd_rn(__bfloat162float(x), bo)) (0-ULP identical to AddBf16).
__global__ void __launch_bounds__(kThreads)
gated_ablation_add_bf16_vec4_kernel(uint16_t* x, float* bo,
                                    const float4* __restrict__ params, const float* __restrict__ dir,
                                    const float* __restrict__ det, const int* state,
                                    const uint8_t* token_gate,
                                    const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                    int site, int n_vec) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    const bool enabled = (st & 1) != 0 && n_axes > 0 && (tg & 1u) != 0u;
    const int base_idx = site * n_axes;
    bool any_active = false;
    if (enabled) {
        for (int a = 0; a < n_axes; ++a) {
            const int am = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            const bool is_tap = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx + a].x & 1) != 0);
            if ((params[base_idx + a].x != 0.0f || is_tap) && bga_stage_allowed(tg, am, st_masks, a)) any_active = true;
        }
    }

    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* d4_all = has_det ? reinterpret_cast<const float4*>(det) : reinterpret_cast<const float4*>(dir);
    const float4* r4_all = reinterpret_cast<const float4*>(dir);

    float4 dv0[kMaxV4];
    const bool tap0 = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx].x & 1) != 0);
    const int am0 = (int) ((static_cast<uint32_t>(st) >> 16u) & 3u);
    const bool stage0 = any_active && (has_det || tap0) && (params[base_idx].x != 0.0f || tap0) && bga_stage_allowed(tg, am0, st_masks, 0);
    if (stage0) {
        const float4* d4 = d4_all + (size_t) base_idx * (size_t) n_vec;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) dv0[k] = __ldg(d4 + i);
        }
    }

    pdl_wait();

    float4* y4 = reinterpret_cast<float4*>(bo) + (size_t) blockIdx.x * (size_t) n_vec;
    float4 yv[kMaxV4];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) yv[k] = y4[i];
    }

    if (any_active) {
        __shared__ float sm[kWarps];
        __shared__ float sm2[kWarps];
        __shared__ float s_coeff;
        __shared__ float s_alpha;
        __shared__ float s_dot_d;
        __shared__ int s_fired;

        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
            const float4 ap = params[idx];  // x=w, y=c, z=floor, w=thresh
            const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
            const bool is_tap = (af & 1) != 0;
            const bool req_cons = (af & 4) != 0;
            if (ap.x == 0.0f && !is_tap) continue;

            if (has_det || is_tap || req_cons) {
                float dot_d = 0.0f;
                if (has_det || is_tap) {
                    if (a == 0 && stage0) {
#pragma unroll
                        for (int k = 0; k < kMaxV4; ++k) {
                            const int i = tid + k * kThreads;
                            if (i < n_vec) dot_d += f4_dot(yv[k], dv0[k]);
                        }
                    } else {
                        const float4* d4 = d4_all + (size_t) idx * (size_t) n_vec;
#pragma unroll
                        for (int k = 0; k < kMaxV4; ++k) {
                            const int i = tid + k * kThreads;
                            if (i < n_vec) dot_d += f4_dot(yv[k], __ldg(d4 + i));
                        }
                    }
                    dot_d = warp_sum(dot_d);
                    if (lane == 0) sm[warp] = dot_d;
                    __syncthreads();
                }
                if (warp == 0) {
                    float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                    if (lane == 0) {
                        s_dot_d = tot_d;
                        s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                    }
                }
                __syncthreads();
                if (s_fired == 0) continue;
            }

            const float4* r4 = r4_all + (size_t) idx * (size_t) n_vec;
            float4 rv[kMaxV4];
            float dot_r = 0.0f;
            float dot_y2 = 0.0f;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    float4 r = __ldg(r4 + i);
                    rv[k] = r;
                    dot_r += f4_dot(yv[k], r);
                    if ((mode & 1) != 0) dot_y2 += f4_dot(yv[k], yv[k]);
                }
            }
            dot_r = warp_sum(dot_r);
            if (lane == 0) sm[warp] = dot_r;
            if ((mode & 1) != 0) {
                dot_y2 = warp_sum(dot_y2);
                if (lane == 0) sm2[warp] = dot_y2;
            }
            __syncthreads();
            if (warp == 0) {
                float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
                float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    if ((mode & 1) != 0) {
                        const bool gate_relu = (st & 4) != 0;
                        float sig = has_det ? s_dot_d : tot_r;
                        float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                        float raw_theta = ap.x * excess;
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        const bool gate_relu = (st & 4) != 0;
                        float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                        s_coeff = ap.x * excess;
                        s_fired = (s_coeff != 0.0f) ? 1 : 0;
                    }
                }
            }
            __syncthreads();

            const int act_kind = s_fired;
            if (act_kind == 1) {
                const float coeff = s_coeff;
#pragma unroll
                for (int k = 0; k < kMaxV4; ++k) {
                    const int i = tid + k * kThreads;
                    if (i < n_vec) {
                        yv[k] = make_float4(fmaf(-coeff, rv[k].x, yv[k].x), fmaf(-coeff, rv[k].y, yv[k].y),
                                            fmaf(-coeff, rv[k].z, yv[k].z), fmaf(-coeff, rv[k].w, yv[k].w));
                    }
                }
            } else if (act_kind == 2) {
                const float alpha = s_alpha;
                const float gamma = s_coeff;
#pragma unroll
                for (int k = 0; k < kMaxV4; ++k) {
                    const int i = tid + k * kThreads;
                    if (i < n_vec) {
                        yv[k] = make_float4(fmaf(alpha, yv[k].x, gamma * rv[k].x), fmaf(alpha, yv[k].y, gamma * rv[k].y),
                                            fmaf(alpha, yv[k].z, gamma * rv[k].z), fmaf(alpha, yv[k].w, gamma * rv[k].w));
                    }
                }
            }
        }
    }

    uint2* x2 = reinterpret_cast<uint2*>(x) + (size_t) blockIdx.x * (size_t) n_vec;
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) {
            const uint2 cur = x2[i];
            const uint16_t h0 = (uint16_t) (cur.x & 0xffffu);
            const uint16_t h1 = (uint16_t) (cur.x >> 16);
            const uint16_t h2 = (uint16_t) (cur.y & 0xffffu);
            const uint16_t h3 = (uint16_t) (cur.y >> 16);
            const uint16_t r0 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h0)), yv[k].x)));
            const uint16_t r1 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h1)), yv[k].y)));
            const uint16_t r2 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h2)), yv[k].z)));
            const uint16_t r3 = __bfloat16_as_ushort(
                __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(h3)), yv[k].w)));
            x2[i] = make_uint2((uint32_t) r0 | ((uint32_t) r1 << 16), (uint32_t) r2 | ((uint32_t) r3 << 16));
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads)
gated_ablation_add_bf16_generic_kernel(uint16_t* x, float* bo,
                                       const float4* __restrict__ params, const float* __restrict__ dir,
                                       const float* __restrict__ det, const int* state,
                                       const uint8_t* token_gate,
                                       const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                       int site, int n_embd) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    const bool gate_on = (tg & 1u) != 0u;
    pdl_wait();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float* y = bo + (size_t) blockIdx.x * (size_t) n_embd;
    uint16_t* xr = x + (size_t) blockIdx.x * (size_t) n_embd;

    if (gate_on && (st & 1) != 0 && n_axes > 0) {
        const bool has_det = (st & 2) != 0 && det != nullptr;
        const int base_idx = site * n_axes;
        __shared__ float sm[kWarps];
        __shared__ float sm2[kWarps];
        __shared__ float s_coeff;
        __shared__ float s_alpha;
        __shared__ float s_dot_d;
        __shared__ int s_fired;

        for (int a = 0; a < n_axes; ++a) {
            const int idx = base_idx + a;
            const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
            if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
            const float4 ap = params[idx];
            const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
            const bool is_tap = (af & 1) != 0;
            const bool req_cons = (af & 4) != 0;
            if (ap.x == 0.0f && !is_tap) continue;
            const size_t off = (size_t) idx * (size_t) n_embd;

            if (has_det || is_tap || req_cons) {
                if (has_det || is_tap) {
                    const float* d = (has_det ? det : dir) + off;
                    float dot_d = 0.0f;
                    for (int i = tid; i < n_embd; i += kThreads) dot_d = fmaf(y[i], d[i], dot_d);
                    dot_d = warp_sum(dot_d);
                    if (lane == 0) sm[warp] = dot_d;
                    __syncthreads();
                }
                if (warp == 0) {
                    float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                    if (lane == 0) {
                        s_dot_d = tot_d;
                        s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                    }
                }
                __syncthreads();
                if (s_fired == 0) continue;
            }

            const float* r = dir + off;
            float dot_r = 0.0f;
            float dot_y2 = 0.0f;
            for (int i = tid; i < n_embd; i += kThreads) {
                const float yi = y[i];
                dot_r = fmaf(yi, r[i], dot_r);
                if ((mode & 1) != 0) dot_y2 = fmaf(yi, yi, dot_y2);
            }
            dot_r = warp_sum(dot_r);
            if (lane == 0) sm[warp] = dot_r;
            if ((mode & 1) != 0) {
                dot_y2 = warp_sum(dot_y2);
                if (lane == 0) sm2[warp] = dot_y2;
            }
            __syncthreads();
            if (warp == 0) {
                float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
                float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    if ((mode & 1) != 0) {
                        const bool gate_relu = (st & 4) != 0;
                        float sig = has_det ? s_dot_d : tot_r;
                        float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                        float raw_theta = ap.x * excess;
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        const bool gate_relu = (st & 4) != 0;
                        float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                        s_coeff = ap.x * excess;
                        s_fired = (s_coeff != 0.0f) ? 1 : 0;
                    }
                }
            }
            __syncthreads();

            const int act_kind = s_fired;
            if (act_kind == 1) {
                const float coeff = s_coeff;
                for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(-coeff, r[i], y[i]);
                __syncthreads();
            } else if (act_kind == 2) {
                const float alpha = s_alpha;
                const float gamma = s_coeff;
                for (int i = tid; i < n_embd; i += kThreads) y[i] = fmaf(alpha, y[i], gamma * r[i]);
                __syncthreads();
            }
        }
    }

    for (int i = tid; i < n_embd; i += kThreads) {
        xr[i] = __bfloat16_as_ushort(
            __float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(xr[i])), y[i])));
    }
    pdl_launch_dependents();
}


struct Bf16BoCodec {
    __device__ __forceinline__ static float load(uint16_t u) {
        return __bfloat162float(__ushort_as_bfloat16(u));
    }
    __device__ __forceinline__ static uint16_t store(float v) {
        return __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
};

struct Fp16BoCodec {
    __device__ __forceinline__ static float load(uint16_t u) {
        return __half2float(__ushort_as_half(u));
    }
    __device__ __forceinline__ static uint16_t store(float v) {
        return __half_as_ushort(__float2half_rn(v));
    }
};

// 16-bit (BF16/FP16) in-place variant of gated_ablation_bo (n_embd <= 6144, multiple of 4, 8-byte aligned).
// On benign or bypassed tokens, never loads dir and never stores bo (0-ULP bitwise untouched).
template <typename Codec>
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_u16_vec4_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
                                  const float* __restrict__ dir, const float* __restrict__ det,
                                  const int* __restrict__ state, const uint8_t* token_gate,
                                  const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                  int site, int n_vec) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }
    const int base_idx = site * n_axes;
    bool any_active = false;
    for (int a = 0; a < n_axes; ++a) {
        const int am = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        const bool is_tap = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx + a].x & 1) != 0);
        if ((params[base_idx + a].x != 0.0f || is_tap) && bga_stage_allowed(tg, am, st_masks, a)) any_active = true;
    }
    if (!any_active) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }

    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* d4_all = has_det ? reinterpret_cast<const float4*>(det) : reinterpret_cast<const float4*>(dir);
    const float4* r4_all = reinterpret_cast<const float4*>(dir);

    float4 dv0[kMaxV4];
    const bool tap0 = (agg_cfg != nullptr) && (((int) agg_cfg[base_idx].x & 1) != 0);
    const int am0 = (int) ((static_cast<uint32_t>(st) >> 16u) & 3u);
    const bool stage0 = (has_det || tap0) && (params[base_idx].x != 0.0f || tap0) && bga_stage_allowed(tg, am0, st_masks, 0);
    if (stage0) {
        const float4* d4 = d4_all + (size_t) base_idx * (size_t) n_vec;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) dv0[k] = __ldg(d4 + i);
        }
    }

    pdl_wait();

    uint2* y2 = reinterpret_cast<uint2*>(bo) + (size_t) blockIdx.x * (size_t) n_vec;
    float4 yv[kMaxV4];
#pragma unroll
    for (int k = 0; k < kMaxV4; ++k) {
        const int i = tid + k * kThreads;
        if (i < n_vec) {
            const uint2 u = y2[i];
            yv[k] = make_float4(Codec::load((uint16_t) (u.x & 0xffffu)),
                                Codec::load((uint16_t) (u.x >> 16)),
                                Codec::load((uint16_t) (u.y & 0xffffu)),
                                Codec::load((uint16_t) (u.y >> 16)));
        }
    }

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;

    bool modified = false;
    for (int a = 0; a < n_axes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];  // x=w, y=c, z=floor, w=thresh
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;

        if (has_det || is_tap || req_cons) {
            float dot_d = 0.0f;
            if (has_det || is_tap) {
                if (a == 0 && stage0) {
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], dv0[k]);
                    }
                } else {
                    const float4* d4 = d4_all + (size_t) idx * (size_t) n_vec;
#pragma unroll
                    for (int k = 0; k < kMaxV4; ++k) {
                        const int i = tid + k * kThreads;
                        if (i < n_vec) dot_d += f4_dot(yv[k], __ldg(d4 + i));
                    }
                }
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float4* r4 = r4_all + (size_t) idx * (size_t) n_vec;
        float4 rv[kMaxV4];
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) {
                float4 r = __ldg(r4 + i);
                rv[k] = r;
                dot_r += f4_dot(yv[k], r);
                if ((mode & 1) != 0) dot_y2 += f4_dot(yv[k], yv[k]);
            }
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    const bool gate_relu = (st & 4) != 0;
                    float sig = has_det ? s_dot_d : tot_r;
                    float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                    float raw_theta = ap.x * excess;
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    const bool gate_relu = (st & 4) != 0;
                    float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                    s_coeff = ap.x * excess;
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(-coeff, rv[k].x, yv[k].x), fmaf(-coeff, rv[k].y, yv[k].y),
                                        fmaf(-coeff, rv[k].z, yv[k].z), fmaf(-coeff, rv[k].w, yv[k].w));
                }
            }
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            modified = true;
#pragma unroll
            for (int k = 0; k < kMaxV4; ++k) {
                const int i = tid + k * kThreads;
                if (i < n_vec) {
                    yv[k] = make_float4(fmaf(alpha, yv[k].x, gamma * rv[k].x), fmaf(alpha, yv[k].y, gamma * rv[k].y),
                                        fmaf(alpha, yv[k].z, gamma * rv[k].z), fmaf(alpha, yv[k].w, gamma * rv[k].w));
                }
            }
        }
    }

    if (modified) {
#pragma unroll
        for (int k = 0; k < kMaxV4; ++k) {
            const int i = tid + k * kThreads;
            if (i < n_vec) {
                const uint16_t r0 = Codec::store(yv[k].x);
                const uint16_t r1 = Codec::store(yv[k].y);
                const uint16_t r2 = Codec::store(yv[k].z);
                const uint16_t r3 = Codec::store(yv[k].w);
                y2[i] = make_uint2((uint32_t) r0 | ((uint32_t) r1 << 16), (uint32_t) r2 | ((uint32_t) r3 << 16));
            }
        }
    }
    pdl_launch_dependents();
}

template <typename Codec>
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_u16_generic_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
                                     const float* __restrict__ dir, const float* __restrict__ det,
                                     const int* __restrict__ state, const uint8_t* token_gate,
                                     const float4* __restrict__ agg_cfg, float* __restrict__ agg_accum,
                                     int site, int n_embd) {
    const int st = state[0];
    const uint32_t st_masks = static_cast<uint32_t>(state[1]);
    const int n_axes = (st >> 8) & 0xff;
    pdl_wait();
    const uint8_t tg = (token_gate != nullptr) ? token_gate[blockIdx.x] : 1u;
    if ((st & 1) == 0 || n_axes <= 0 || (tg & 1u) == 0u) {
        pdl_launch_dependents();
        return;
    }
    const bool has_det = (st & 2) != 0 && det != nullptr;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint16_t* y = bo + (size_t) blockIdx.x * (size_t) n_embd;
    const int base_idx = site * n_axes;

    __shared__ float sm[kWarps];
    __shared__ float sm2[kWarps];
    __shared__ float s_coeff;
    __shared__ float s_alpha;
    __shared__ float s_dot_d;
    __shared__ int s_fired;
    __shared__ float s_app_alpha[kBgaMaxAxes];
    __shared__ float s_app_beta[kBgaMaxAxes];
    __shared__ uint32_t s_app_idx[kBgaMaxAxes];

    auto eval_running_f32 = [&](int col, int n_applied) -> float {
        float v = Codec::load(y[col]);
        for (int j = 0; j < n_applied; ++j) {
            const uint32_t raw_j = s_app_idx[j];
            const float rj = dir[(size_t) (raw_j & 0x7FFFFFFFu) * (size_t) n_embd + (size_t) col];
            if ((raw_j & 0x80000000u) != 0u) {
                v = fmaf(s_app_alpha[j], v, s_app_beta[j] * rj);
            } else {
                v = fmaf(s_app_beta[j], rj, v);
            }
        }
        return v;
    };

    int n_applied = 0;
    for (int a = 0; a < n_axes && a < (int) kBgaMaxAxes; ++a) {
        const int idx = base_idx + a;
        const int mode = (int) ((static_cast<uint32_t>(st) >> (16u + 2u * (uint32_t) a)) & 3u);
        if (!bga_stage_allowed(tg, mode, st_masks, a)) continue;
        const float4 ap = params[idx];
        const int af = (agg_cfg != nullptr) ? (int) agg_cfg[idx].x : 0;
        const bool is_tap = (af & 1) != 0;
        const bool req_cons = (af & 4) != 0;
        if (ap.x == 0.0f && !is_tap) continue;
        const size_t off = (size_t) idx * (size_t) n_embd;

        if (has_det || is_tap || req_cons) {
            if (has_det || is_tap) {
                const float* d = (has_det ? det : dir) + off;
                float dot_d = 0.0f;
                for (int i = tid; i < n_embd; i += kThreads)
                    dot_d = fmaf(eval_running_f32(i, n_applied), d[i], dot_d);
                dot_d = warp_sum(dot_d);
                if (lane == 0) sm[warp] = dot_d;
                __syncthreads();
            }
            if (warp == 0) {
                float tot_d = (has_det || is_tap) ? warp_sum(lane < kWarps ? sm[lane] : 0.0f) : 0.0f;
                if (lane == 0) {
                    s_dot_d = tot_d;
                    s_fired = bga_eval_agg(agg_cfg, agg_accum, idx, a, n_axes, blockIdx.x, tot_d, has_det, ap.w, ap.x);
                }
            }
            __syncthreads();
            if (s_fired == 0) continue;
        }

        const float* r = dir + off;
        float dot_r = 0.0f;
        float dot_y2 = 0.0f;
        for (int i = tid; i < n_embd; i += kThreads) {
            const float v = eval_running_f32(i, n_applied);
            dot_r = fmaf(v, r[i], dot_r);
            if ((mode & 1) != 0) dot_y2 = fmaf(v, v, dot_y2);
        }
        dot_r = warp_sum(dot_r);
        if (lane == 0) sm[warp] = dot_r;
        if ((mode & 1) != 0) {
            dot_y2 = warp_sum(dot_y2);
            if (lane == 0) sm2[warp] = dot_y2;
        }
        __syncthreads();
        if (warp == 0) {
            float tot_r = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
            float tot_y2 = ((mode & 1) != 0) ? warp_sum(lane < kWarps ? sm2[lane] : 0.0f) : 0.0f;
            if (lane == 0) {
                if ((mode & 1) != 0) {
                    const bool gate_relu = (st & 4) != 0;
                    float sig = has_det ? s_dot_d : tot_r;
                    float excess = gate_relu ? fmaxf(sig - ap.y, ap.z) : (sig - ap.y);
                    float raw_theta = ap.x * excess;
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    const bool gate_relu = (st & 4) != 0;
                    float excess = gate_relu ? fmaxf(tot_r - ap.y, ap.z) : (tot_r - ap.y);
                    s_coeff = ap.x * excess;
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1 || act_kind == 2) {
            if (tid == 0) {
                s_app_alpha[n_applied] = (act_kind == 2) ? s_alpha : 1.0f;
                s_app_beta[n_applied] = (act_kind == 2) ? s_coeff : -s_coeff;
                s_app_idx[n_applied] = static_cast<uint32_t>(idx) | ((act_kind == 2) ? 0x80000000u : 0u);
            }
            __syncthreads();
            ++n_applied;
        }
    }

    if (n_applied > 0) {
        for (int i = tid; i < n_embd; i += kThreads) {
            y[i] = Codec::store(eval_running_f32(i, n_applied));
        }
    }
    pdl_launch_dependents();
}

