// src/gated_activation.cu - runtime-gated multi-axis Fisher-LDA directional ablation on sublayer writes.
#include "beryl/gated_activation.hpp"
#include "beryl/pdl.hpp"
#include "beryl/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>

namespace beryl::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxV4 = 6;  // up to 6144 floats per row in registers (6 * 256 * 4)
constexpr int kDevices = 64;

struct DevTables {
    float4* params = nullptr;    // [2 * L * n_axes] = {w, c, floor, thresh}
    float* dir = nullptr;        // [2 * L * n_axes * N]
    float* det = nullptr;        // [2 * L * n_axes * N] (nullable when !has_det && !hot_reload)
    int* state = nullptr;        // [2]: [0]=enabled/has_det/n_axes/axis_modes, [1]=BGX3 stage_masks
    float4* agg_cfg = nullptr;   // [2 * L * n_axes] = {flags_f, mu, inv_sd, agg_thresh} (nullable)
    float* agg_accum = nullptr;  // [kBgaMaxAggTokens * cap_axes] (nullable)
    int64_t cap_axes = 0;
};

GatedAblation g_abl;
DevTables g_dev[kDevices];
std::atomic<bool> g_on_host{true};
std::atomic<bool> g_reload_poisoned{false};
std::mutex g_win_mu;
std::condition_variable g_win_cv;
int g_active_windows = 0;
bool g_reloading = false;
std::vector<float> g_params_host;

struct ReloadGate {
    ReloadGate() {
        std::unique_lock<std::mutex> lk(g_win_mu);
        g_win_cv.wait(lk, [] { return !g_reloading; });
        g_reloading = true;
        g_win_cv.wait(lk, [] { return g_active_windows == 0; });
    }
    ~ReloadGate() {
        {
            std::lock_guard<std::mutex> lk(g_win_mu);
            g_reloading = false;
        }
        g_win_cv.notify_all();
    }
};
std::vector<float> g_dir_host;
std::vector<float> g_det_host;
std::vector<float> g_agg_cfg_host;
std::string g_file_path;
std::filesystem::file_time_type g_file_mtime{};
uintmax_t g_file_size = 0;
uint32_t g_file_gen = 0;
std::mutex g_bga_mu;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

int host_state_word() {
    int v = g_on_host.load(std::memory_order_acquire) ? 1 : 0;
    if ((g_abl.flags & kBgaFlagHasDet) != 0u && !g_det_host.empty()) v |= 2;
    v |= ((int) g_abl.n_axes & 0xff) << 8;
    v = static_cast<int>(static_cast<uint32_t>(v) | ((g_abl.axis_modes & 0xffffu) << 16u));
    return v;
}

bool free_dev(DevTables& t) noexcept {
    bool ok = true;
    if (t.params) { if (cudaFree(t.params) != cudaSuccess) ok = false; }
    if (t.dir) { if (cudaFree(t.dir) != cudaSuccess) ok = false; }
    if (t.det) { if (cudaFree(t.det) != cudaSuccess) ok = false; }
    if (t.state) { if (cudaFree(t.state) != cudaSuccess) ok = false; }
    if (t.agg_cfg) { if (cudaFree(t.agg_cfg) != cudaSuccess) ok = false; }
    if (t.agg_accum) { if (cudaFree(t.agg_accum) != cudaSuccess) ok = false; }
    t = DevTables{};
    return ok;
}

bool upload_or_update_here(std::string& err, bool allow_realloc = true) {
    DevTables& t = g_dev[cur_device()];
    const size_t p_bytes = g_params_host.size() * sizeof(float);
    const size_t v_bytes = g_dir_host.size() * sizeof(float);
    const bool need_det = g_abl.hot_reload || ((g_abl.flags & kBgaFlagHasDet) != 0u && !g_det_host.empty());
    const bool need_agg = g_abl.hot_reload || (!g_agg_cfg_host.empty());
    const int st_words[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};

    if (t.params != nullptr &&
        (t.cap_axes < g_abl.n_axes || (need_det && t.det == nullptr) || (need_agg && t.agg_cfg == nullptr))) {
        if (!allow_realloc) {
            err = "gated ablation: hot-reload requires larger device buffers (would invalidate captured CUDA graphs)";
            return false;
        }
        free_dev(t);
    }
    if (t.params == nullptr) {
        // Reserve max axes when hot_reload is enabled so reloading 1..kBgaMaxAxes updates device buffers in-place
        // without ever freeing pointers baked into captured CUDA graphs.
        const int64_t alloc_axes = g_abl.hot_reload ? kBgaMaxAxes : g_abl.n_axes;
        const size_t alloc_entries = (size_t) (2 * g_abl.n_layers * alloc_axes);
        const size_t alloc_p_bytes = alloc_entries * 4 * sizeof(float);
        const size_t alloc_v_bytes = alloc_entries * (size_t) g_abl.n_embd * sizeof(float);
        const size_t alloc_acc_bytes = (size_t) kBgaMaxAggTokens * (size_t) alloc_axes * sizeof(float);
        if (cudaMalloc(&t.params, alloc_p_bytes) != cudaSuccess ||
            cudaMalloc(&t.dir, alloc_v_bytes) != cudaSuccess ||
            (need_det && cudaMalloc(&t.det, alloc_v_bytes) != cudaSuccess) ||
            cudaMalloc(&t.state, 2 * sizeof(int)) != cudaSuccess ||
            (need_agg && cudaMalloc(&t.agg_cfg, alloc_p_bytes) != cudaSuccess) ||
            (need_agg && cudaMalloc(&t.agg_accum, alloc_acc_bytes) != cudaSuccess)) {
            free_dev(t);
            err = "gated ablation: device allocation failed";
            return false;
        }
        if (t.agg_cfg != nullptr && cudaMemset(t.agg_cfg, 0, alloc_p_bytes) != cudaSuccess) {
            free_dev(t);
            err = "gated ablation: agg_cfg zero-init failed";
            return false;
        }
        if (t.agg_accum != nullptr && cudaMemset(t.agg_accum, 0, alloc_acc_bytes) != cudaSuccess) {
            free_dev(t);
            err = "gated ablation: agg_accum zero-init failed";
            return false;
        }
        t.cap_axes = alloc_axes;
    }
    if (cudaMemcpy(t.params, g_params_host.data(), p_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.dir, g_dir_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        (t.det != nullptr && !g_det_host.empty() &&
         cudaMemcpy(t.det, g_det_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (t.agg_cfg != nullptr && !g_agg_cfg_host.empty() &&
         cudaMemcpy(t.agg_cfg, g_agg_cfg_host.data(), g_agg_cfg_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemcpy(t.state, st_words, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "gated ablation: host-to-device copy failed";
        return false;
    }
    return true;
}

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
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    float excess = fmaxf(tot_r - ap.y, ap.z);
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
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    s_coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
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
                        float sig = has_det ? s_dot_d : tot_r;
                        float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        float excess = fmaxf(tot_r - ap.y, ap.z);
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
                        float sig = has_det ? s_dot_d : tot_r;
                        float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                        float alpha = 1.0f, gamma = 0.0f;
                        if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                            s_alpha = alpha;
                            s_coeff = gamma;
                            s_fired = 2;
                        } else {
                            s_fired = 0;
                        }
                    } else {
                        s_coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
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


// BF16 in-place variant of gated_ablation_bo (n_embd <= 6144, multiple of 4, 8-byte aligned).
// On benign or bypassed tokens, never loads dir and never stores bo (0-ULP bitwise untouched).
__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_bf16_vec4_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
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
            yv[k] = make_float4(__bfloat162float(__ushort_as_bfloat16((uint16_t) (u.x & 0xffffu))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.x >> 16))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.y & 0xffffu))),
                                __bfloat162float(__ushort_as_bfloat16((uint16_t) (u.y >> 16))));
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
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    float excess = fmaxf(tot_r - ap.y, ap.z);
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
                const uint16_t r0 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].x));
                const uint16_t r1 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].y));
                const uint16_t r2 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].z));
                const uint16_t r3 = __bfloat16_as_ushort(__float2bfloat16_rn(yv[k].w));
                y2[i] = make_uint2((uint32_t) r0 | ((uint32_t) r1 << 16), (uint32_t) r2 | ((uint32_t) r3 << 16));
            }
        }
    }
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads)
gated_ablation_bo_bf16_generic_kernel(uint16_t* __restrict__ bo, const float4* __restrict__ params,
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
                for (int i = tid; i < n_embd; i += kThreads)
                    dot_d = fmaf(__bfloat162float(__ushort_as_bfloat16(y[i])), d[i], dot_d);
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
            const float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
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
                    float sig = has_det ? s_dot_d : tot_r;
                    float raw_theta = ap.x * fmaxf(sig - ap.y, ap.z);
                    float alpha = 1.0f, gamma = 0.0f;
                    if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                        s_alpha = alpha;
                        s_coeff = gamma;
                        s_fired = 2;
                    } else {
                        s_fired = 0;
                    }
                } else {
                    s_coeff = ap.x * fmaxf(tot_r - ap.y, ap.z);
                    s_fired = (s_coeff != 0.0f) ? 1 : 0;
                }
            }
        }
        __syncthreads();

        const int act_kind = s_fired;
        if (act_kind == 1) {
            const float coeff = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) {
                float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
                y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(-coeff, r[i], v)));
            }
            __syncthreads();
        } else if (act_kind == 2) {
            const float alpha = s_alpha;
            const float gamma = s_coeff;
            for (int i = tid; i < n_embd; i += kThreads) {
                float v = __bfloat162float(__ushort_as_bfloat16(y[i]));
                y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(alpha, v, gamma * r[i])));
            }
            __syncthreads();
        }
    }
    pdl_launch_dependents();
}

bool parse_bga_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                    std::vector<float>& params4, std::vector<float>& dir, std::vector<float>& det,
                    int64_t& n_layers, int64_t& n_embd, int64_t& n_axes, uint32_t& flags, uint32_t& axis_modes,
                    uint32_t& stage_masks, std::vector<float>& agg_cfg, std::string& err) {
    stage_masks = kBgaStageMasksAll;
    agg_cfg.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "gated ablation: cannot open " + path;
        return false;
    }
    uint32_t hdr[8] = {};
    if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        err = "gated ablation: short header in " + path;
        return false;
    }
    if ((hdr[0] != kBgaMagic && hdr[0] != kBgaMagicV2 && hdr[0] != kBgaMagicV3) || (hdr[1] != 1u && hdr[1] != 2u && hdr[1] != 3u)) {
        err = "gated ablation: bad magic/version in " + path;
        return false;
    }
    n_layers = (int64_t) hdr[2];
    n_embd = (int64_t) hdr[3];
    flags = hdr[4];
    n_axes = hdr[1] >= 2u ? (int64_t) hdr[6] : 1;
    axis_modes = hdr[1] >= 3u ? (hdr[7] & 0xffffu) : 0u;
    for (int64_t a = 0; a < n_axes && a < kBgaMaxAxes; ++a) {
        const uint32_t m = (axis_modes >> (2 * a)) & 3u;
        if (m > kBgaAxisSphericalThinkOnly) {
            err = "gated ablation: unsupported axis mode in " + path;
            return false;
        }
    }
    if (n_layers <= 0 || n_embd <= 0 || n_axes <= 0 || n_axes > kBgaMaxAxes) {
        err = "gated ablation: invalid dimensions in " + path;
        return false;
    }
    if ((expected_layers > 0 && n_layers != expected_layers) ||
        (expected_embd > 0 && n_embd != expected_embd)) {
        err = "gated ablation: shape mismatch in " + path;
        return false;
    }
    const size_t n_sites = (size_t) (2 * n_layers);
    const size_t entries = n_sites * (size_t) n_axes;
    params4.resize(entries * 4);
    dir.resize(entries * (size_t) n_embd);
    if (!in.read(reinterpret_cast<char*>(params4.data()), (std::streamsize) (params4.size() * sizeof(float))) ||
        !in.read(reinterpret_cast<char*>(dir.data()), (std::streamsize) (dir.size() * sizeof(float)))) {
        err = "gated ablation: truncated params/dir in " + path;
        return false;
    }
    if ((flags & kBgaFlagHasDet) != 0u) {
        det.resize(entries * (size_t) n_embd);
        if (!in.read(reinterpret_cast<char*>(det.data()), (std::streamsize) (det.size() * sizeof(float)))) {
            err = "gated ablation: truncated det in " + path;
            return false;
        }
    } else {
        det.clear();
    }
    // Optional BGX3 extension block: per-axis stage masks and cross-layer consensus gates.
    if (hdr[1] >= 3u && (flags & kBgaFlagHasExt) != 0u && in.peek() != std::ifstream::traits_type::eof()) {
        uint32_t ext_hdr[2] = {};
        uint8_t raw_masks[8] = {};
        uint32_t n_agg = 0u;
        if (!in.read(reinterpret_cast<char*>(ext_hdr), sizeof(ext_hdr)) ||
            ext_hdr[0] != kBgaExtMagicV3 || ext_hdr[1] != kBgaExtVersion ||
            !in.read(reinterpret_cast<char*>(raw_masks), sizeof(raw_masks)) ||
            !in.read(reinterpret_cast<char*>(&n_agg), sizeof(n_agg)) ||
            n_agg > (uint32_t) n_axes) {
            err = "gated ablation: malformed BGX3 extension header in " + path;
            return false;
        }
        uint32_t packed = 0u;
        for (int64_t a = 0; a < kBgaMaxAxes; ++a) {
            const uint32_t m = (a < n_axes) ? ((uint32_t) raw_masks[a] & 7u) : kBgaStageAll;
            packed |= (m << (4u * (uint32_t) a));
        }
        stage_masks = packed;
        if (n_agg > 0u) {
            agg_cfg.assign(entries * 4, 0.0f);
            for (uint32_t g = 0u; g < n_agg; ++g) {
                uint32_t axis_id = 0u, n_taps = 0u, k_consec = 0u, decay = 0u;
                float ema_alpha = 0.0f, agg_thresh = 0.0f;
                if (!in.read(reinterpret_cast<char*>(&axis_id), 4) ||
                    !in.read(reinterpret_cast<char*>(&n_taps), 4) ||
                    !in.read(reinterpret_cast<char*>(&ema_alpha), 4) ||
                    !in.read(reinterpret_cast<char*>(&agg_thresh), 4) ||
                    !in.read(reinterpret_cast<char*>(&k_consec), 4) ||
                    !in.read(reinterpret_cast<char*>(&decay), 4) ||
                    axis_id >= (uint32_t) n_axes || n_taps == 0u) {
                    err = "gated ablation: malformed BGX3 AggGateSpec in " + path;
                    return false;
                }
                std::vector<uint32_t> taps(n_taps);
                std::vector<float> mus(n_taps), inv_sds(n_taps);
                if (!in.read(reinterpret_cast<char*>(taps.data()), (std::streamsize) (n_taps * 4u)) ||
                    !in.read(reinterpret_cast<char*>(mus.data()), (std::streamsize) (n_taps * 4u)) ||
                    !in.read(reinterpret_cast<char*>(inv_sds.data()), (std::streamsize) (n_taps * 4u))) {
                    err = "gated ablation: truncated BGX3 tap arrays in " + path;
                    return false;
                }
                uint32_t first_tap = (uint32_t) n_sites;
                for (uint32_t s : taps) {
                    if (s >= (uint32_t) n_sites) {
                        err = "gated ablation: BGX3 tap site out of range in " + path;
                        return false;
                    }
                    if (s < first_tap) first_tap = s;
                }
                for (uint32_t i = 0u; i < n_taps; ++i) {
                    const size_t base = ((size_t) taps[i] * (size_t) n_axes + (size_t) axis_id) * 4u;
                    const uint32_t f = 1u | (taps[i] == first_tap ? 2u : 0u);
                    agg_cfg[base + 0] = (float) f;
                    agg_cfg[base + 1] = mus[i];
                    agg_cfg[base + 2] = inv_sds[i];
                }
                for (size_t s = (size_t) first_tap; s < n_sites; ++s) {
                    const size_t base = (s * (size_t) n_axes + (size_t) axis_id) * 4u;
                    const uint32_t f_prev = (uint32_t) agg_cfg[base + 0];
                    agg_cfg[base + 0] = (float) (f_prev | 4u);
                    agg_cfg[base + 3] = agg_thresh;
                }
            }
        }
    }
    return true;
}

}  // namespace

const GatedAblation& gated_ablation() { return g_abl; }

bool gated_ablation_upload(const std::vector<float>& params4, const std::vector<float>& dir,
                           const std::vector<float>& det, int64_t n_layers, int64_t n_embd, uint32_t flags,
                           bool hot_reload, std::string& err, int64_t n_axes, uint32_t axis_modes,
                           uint32_t stage_masks, const std::vector<float>& agg_cfg) {
    if (n_layers <= 0 || n_embd <= 0 || n_axes <= 0 || n_axes > kBgaMaxAxes) {
        err = "gated ablation: invalid upload dimensions";
        return false;
    }
    const size_t sites = (size_t) (2 * n_layers);
    const size_t entries = sites * (size_t) n_axes;
    if (params4.size() != entries * 4 || dir.size() != entries * (size_t) n_embd) {
        err = "gated ablation: invalid upload buffer sizes";
        return false;
    }
    if ((flags & kBgaFlagHasDet) != 0u && det.size() != entries * (size_t) n_embd) {
        err = "gated ablation: detector buffer size mismatch";
        return false;
    }
    if (!agg_cfg.empty() && agg_cfg.size() != entries * 4) {
        err = "gated ablation: agg_cfg buffer size mismatch";
        return false;
    }
    std::vector<bool> new_active(sites, false);
    for (size_t s = 0; s < sites; ++s) {
        bool act = false;
        for (int64_t a = 0; a < n_axes; ++a) {
            const size_t base = (s * (size_t) n_axes + (size_t) a) * 4;
            if (params4[base] != 0.0f) act = true;
            if (!agg_cfg.empty() && (((int) agg_cfg[base] & 1) != 0)) act = true;
        }
        new_active[s] = act;
    }
    // Prepare all host copies BEFORE acquiring locks or touching devices so commit is noexcept move-only.
    std::vector<float> new_params = params4;
    std::vector<float> new_dir = dir;
    std::vector<float> new_det;
    if (!det.empty()) {
        new_det = det;
    } else if (hot_reload) {
        new_det.assign(entries * (size_t) n_embd, 0.0f);
    }
    std::vector<float> new_agg_cfg;
    if (!agg_cfg.empty()) {
        new_agg_cfg = agg_cfg;
    } else if (hot_reload) {
        new_agg_cfg.assign(entries * 4, 0.0f);
    }
    const bool need_det = hot_reload || ((flags & kBgaFlagHasDet) != 0u && !new_det.empty());
    const bool need_agg = hot_reload || !new_agg_cfg.empty();
    int new_st = 1;
    if ((flags & kBgaFlagHasDet) != 0u && !new_det.empty()) new_st |= 2;
    new_st |= ((int) n_axes & 0xff) << 8;
    new_st = static_cast<int>(static_cast<uint32_t>(new_st) | ((axis_modes & 0xffffu) << 16u));
    const int new_st2[2] = {new_st, static_cast<int>(stage_masks)};

    std::lock_guard<std::mutex> lk(g_bga_mu);
    ReloadGate reload_gate;

    // Never free/reallocate live device buffers (which may be baked into captured CUDA graphs); require reset() to resize.
    std::vector<int> existing_devs;
    existing_devs.reserve(kDevices);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params == nullptr) continue;
        if (g_abl.n_layers != n_layers || g_abl.n_embd != n_embd ||
            g_dev[d].cap_axes < n_axes || (need_det && g_dev[d].det == nullptr) ||
            (need_agg && g_dev[d].agg_cfg == nullptr) || g_dev[d].state == nullptr) {
            err = "gated ablation: upload would reallocate live device buffers (call gated_ablation_reset first)";
            return false;
        }
        existing_devs.push_back(d);
    }

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess || prev < 0 || prev >= kDevices) {
        err = "gated ablation: cudaGetDevice failed";
        return false;
    }

    std::vector<int> targets = existing_devs;
    if (std::find(targets.begin(), targets.end(), prev) == targets.end()) targets.insert(targets.begin(), prev);

    // If instance is poisoned (e.g. a previous window failed to drain), confirm every target device is drained BEFORE writing.
    if (g_reload_poisoned.load(std::memory_order_acquire)) {
        bool drained_all = true;
        for (int d : targets) {
            if (cudaSetDevice(d) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                drained_all = false;
                break;
            }
        }
        if (cudaSetDevice(prev) != cudaSuccess) drained_all = false;
        if (!drained_all) {
            err = "gated ablation: target device failed to drain while poisoned; upload refused";
            return false;
        }
    }

    // Noexcept POD error codes during device allocation/write/rollback (no std::string allocation can throw and skip rollback).
    enum UploadErr : int { kErrNone = 0, kErrSetDev = 1, kErrAlloc = 2, kErrCopySync = 3, kErrRestoreDev = 4 };
    auto copy_dev = [&](int d, const std::vector<float>& p, const std::vector<float>& dv,
                        const std::vector<float>& dt, const std::vector<float>& acfg,
                        const int st2[2], int& ec) noexcept -> bool {
        if (cudaSetDevice(d) != cudaSuccess) { ec = kErrSetDev; return false; }
        DevTables& t = g_dev[d];
        if (t.params == nullptr) {
            const int64_t alloc_axes = hot_reload ? kBgaMaxAxes : n_axes;
            const size_t alloc_entries = sites * (size_t) alloc_axes;
            const size_t alloc_acc_bytes = (size_t) kBgaMaxAggTokens * (size_t) alloc_axes * sizeof(float);
            if (cudaMalloc(&t.params, alloc_entries * 4 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&t.dir, alloc_entries * (size_t) n_embd * sizeof(float)) != cudaSuccess ||
                (need_det && cudaMalloc(&t.det, alloc_entries * (size_t) n_embd * sizeof(float)) != cudaSuccess) ||
                cudaMalloc(&t.state, 2 * sizeof(int)) != cudaSuccess ||
                (need_agg && cudaMalloc(&t.agg_cfg, alloc_entries * 4 * sizeof(float)) != cudaSuccess) ||
                (need_agg && cudaMalloc(&t.agg_accum, alloc_acc_bytes) != cudaSuccess)) {
                ec = kErrAlloc;
                return false;
            }
            if ((t.agg_cfg != nullptr && cudaMemset(t.agg_cfg, 0, alloc_entries * 4 * sizeof(float)) != cudaSuccess) ||
                (t.agg_accum != nullptr && cudaMemset(t.agg_accum, 0, alloc_acc_bytes) != cudaSuccess)) {
                ec = kErrAlloc;
                return false;
            }
            t.cap_axes = alloc_axes;
        }
        if (cudaMemcpy(t.params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(t.dir, dv.data(), dv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            (t.det != nullptr && !dt.empty() &&
             cudaMemcpy(t.det, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            (t.agg_cfg != nullptr && !acfg.empty() &&
             cudaMemcpy(t.agg_cfg, acfg.data(), acfg.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(t.state, st2, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ec = kErrCopySync;
            return false;
        }
        return true;
    };

    std::vector<int> touched;
    std::vector<int> newly_alloc;
    touched.reserve(targets.size());
    newly_alloc.reserve(targets.size());

    bool ok = true;
    int err_code = kErrNone;
    for (int d : targets) {
        if (cudaSetDevice(d) != cudaSuccess) { err_code = kErrSetDev; ok = false; break; }
        const bool was_live = (g_dev[d].params != nullptr);
        if (was_live) touched.push_back(d);
        else newly_alloc.push_back(d);
        if (!copy_dev(d, new_params, new_dir, new_det, new_agg_cfg, new_st2, err_code)) { ok = false; break; }
    }
    if (cudaSetDevice(prev) != cudaSuccess) {
        if (ok) err_code = kErrRestoreDev;
        ok = false;
    }
    if (!ok) {
        bool rb_ok = true;
        for (int d : newly_alloc) {
            if (g_dev[d].params == nullptr && g_dev[d].dir == nullptr && g_dev[d].det == nullptr &&
                g_dev[d].state == nullptr && g_dev[d].agg_cfg == nullptr && g_dev[d].agg_accum == nullptr)
                continue;
            if (cudaSetDevice(d) != cudaSuccess || !free_dev(g_dev[d])) rb_ok = false;
        }
        if (!touched.empty()) {
            if (g_params_host.empty()) {
                rb_ok = false;
            } else {
                const int old_st2[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};
                int rb_ec = kErrNone;
                for (int d : touched) {
                    if (!copy_dev(d, g_params_host, g_dir_host, g_det_host, g_agg_cfg_host, old_st2, rb_ec)) rb_ok = false;
                }
            }
        }
        if (cudaSetDevice(prev) != cudaSuccess) rb_ok = false;
        if (!rb_ok) {
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
        }
        err = err_code == kErrAlloc ? "gated ablation: device allocation failed"
            : err_code == kErrSetDev ? "gated ablation: cudaSetDevice failed"
            : err_code == kErrRestoreDev ? "gated ablation: failed to restore CUDA device"
            : "gated ablation: host-to-device copy/sync failed";
        return false;
    }

    g_abl.n_layers = n_layers;
    g_abl.n_embd = n_embd;
    g_abl.n_axes = n_axes;
    g_abl.flags = flags;
    g_abl.axis_modes = axis_modes & 0xffffu;
    g_abl.stage_masks = stage_masks;
    g_abl.has_agg_gates = !agg_cfg.empty();
    g_abl.hot_reload = hot_reload;
    g_abl.active = std::move(new_active);
    g_params_host = std::move(new_params);
    g_dir_host = std::move(new_dir);
    g_det_host = std::move(new_det);
    g_agg_cfg_host = std::move(new_agg_cfg);
    g_on_host.store(true, std::memory_order_release);
    g_reload_poisoned.store(false, std::memory_order_release);
    return true;
}

bool gated_ablation_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                              bool hot_reload, std::string& err) {
    std::vector<float> params4, dir, det, agg_cfg;
    int64_t nl = 0, ne = 0, na = 1;
    uint32_t flags = 0, axis_modes = 0, stage_masks = kBgaStageMasksAll;
    if (!parse_bga_file(path, expected_layers, expected_embd, params4, dir, det, nl, ne, na, flags, axis_modes, stage_masks, agg_cfg, err)) return false;
    if (!gated_ablation_upload(params4, dir, det, nl, ne, flags, hot_reload, err, na, axis_modes, stage_masks, agg_cfg)) return false;
    g_file_path = path;
    std::error_code ec;
    g_file_mtime = std::filesystem::last_write_time(path, ec);
    g_file_size = std::filesystem::file_size(path, ec);
    {
        std::ifstream h(path, std::ios::binary);
        uint32_t hdr[8] = {};
        if (h.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) g_file_gen = hdr[5];
    }
    int n_active = 0;
    for (bool a : g_abl.active) n_active += a ? 1 : 0;
    beryl::log::info("beryl-cuda",
                      "gated ablation loaded: %s (%d/%d active sites, axes=%d, axis_modes=0x%x, det=%d, relu=%d, hot_reload=%d, mode=%s, default_gate=%d)",
                      path.c_str(), n_active, (int) g_abl.active.size(), (int) na, (unsigned) axis_modes,
                      (flags & kBgaFlagHasDet) ? 1 : 0, (flags & kBgaFlagGateRelu) ? 1 : 0, hot_reload ? 1 : 0,
                      g_abl.per_request ? "per_request" : "global", g_abl.default_gate ? 1 : 0);
    return true;
}

namespace {
std::string lower_trim_env(const char* raw) {
    if (raw == nullptr) return {};
    std::string s(raw);
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
        out.push_back(c);
    }
    return out;
}
}  // namespace

bool gated_ablation_load_env(int64_t n_layers, int64_t n_embd, std::string& err) {
    // Read BERYL_BGA_PATH and per-request soft-gate configuration from environment.
    const char* qpath = std::getenv("BERYL_BGA_PATH");
    const char* bpath = std::getenv("BERYL_BGA_PATH");
    const char* env = (qpath != nullptr && qpath[0] != '\0') ? qpath : bpath;

    const std::string q_pr = lower_trim_env(std::getenv("BERYL_PER_REQUEST"));
    const std::string b_mode = lower_trim_env(std::getenv("BERYL_MODE"));
    const std::string q_mode = lower_trim_env(std::getenv("BERYL_MODE"));
    const bool per_req = (q_pr == "1" || q_pr == "true" || q_pr == "yes" || q_pr == "on" ||
                          b_mode == "per_request" || b_mode == "per-request" || b_mode == "request" ||
                          q_mode == "per_request" || q_mode == "per-request" || q_mode == "request");

    if (env == nullptr || env[0] == '\0') {
        if (per_req) {
            err = "gated ablation: per-request mode requires BERYL_BGA_PATH";
            return false;
        }
        return true;
    }

    const char* hr = std::getenv("BERYL_BGA_HOT_RELOAD");
    const char* qhr = std::getenv("BERYL_BGA_HOT_RELOAD");
    const bool hot = (hr != nullptr && hr[0] == '1') || (qhr != nullptr && qhr[0] == '1');

    const std::string q_def = lower_trim_env(std::getenv("BERYL_DEFAULT_GATE"));
    const std::string b_def = lower_trim_env(std::getenv("BERYL_DEFAULT_GATE"));
    const std::string def_env = !q_def.empty() ? q_def : b_def;
    bool def_gate = !per_req;  // Defaults to 1 in global mode and 0 in per-request mode.
    if (!def_env.empty()) {
        if (def_env == "0" || def_env == "false" || def_env == "off" || def_env == "no" || def_env == "stock") {
            def_gate = false;
        } else if (def_env == "1" || def_env == "true" || def_env == "on" || def_env == "yes" || def_env == "bga2") {
            def_gate = true;
        }
    }
    const std::string trace_env = lower_trim_env(std::getenv("BERYL_TRACE_BATCH"));
    const std::string btrace_env = lower_trim_env(std::getenv("BERYL_TRACE_BATCH"));
    g_abl.per_request = per_req;
    g_abl.default_gate = def_gate;
    g_abl.trace_batch = (trace_env == "1" || trace_env == "true" || btrace_env == "1" || btrace_env == "true");
    return gated_ablation_load_file(env, n_layers, n_embd, hot, err);
}

bool gated_ablation_replicate(std::string& err) {
    if (!g_abl.loaded()) return true;
    return upload_or_update_here(err);
}

void gated_ablation_maybe_reload() {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    if (!g_abl.loaded() || !g_abl.hot_reload || g_reload_poisoned.load(std::memory_order_acquire) || g_file_path.empty()) return;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(g_file_path, ec);
    if (ec) return;
    const auto sz = std::filesystem::file_size(g_file_path, ec);
    if (ec) return;
    uint32_t gen = g_file_gen;
    {
        std::ifstream h(g_file_path, std::ios::binary);
        uint32_t hdr[8] = {};
        if (h.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) gen = hdr[5];
    }
    if (mt == g_file_mtime && sz == g_file_size && gen == g_file_gen) return;

    std::vector<float> params4, dir, det, agg_cfg;
    int64_t nl = 0, ne = 0, na = 1;
    uint32_t flags = 0, axis_modes = 0, stage_masks = kBgaStageMasksAll;
    std::string err;
    if (!parse_bga_file(g_file_path, g_abl.n_layers, g_abl.n_embd, params4, dir, det, nl, ne, na, flags, axis_modes, stage_masks, agg_cfg, err)) {
        beryl::log::warn("beryl-cuda", "gated ablation hot-reload skipped: %s", err.c_str());
        return;
    }
    // Check in-place capacity on every already-replicated device BEFORE mutating any host or device state.
    std::vector<int> active_devs;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params == nullptr) continue;
        if (g_dev[d].cap_axes < na || g_dev[d].det == nullptr || g_dev[d].state == nullptr ||
            (!agg_cfg.empty() && g_dev[d].agg_cfg == nullptr)) {
            beryl::log::warn("beryl-cuda", "gated ablation hot-reload skipped: axes=%lld exceeds allocated cap=%lld on device %d",
                              (long long) na, (long long) g_dev[d].cap_axes, d);
            return;
        }
        active_devs.push_back(d);
    }
    const size_t sites = (size_t) (2 * nl);
    std::vector<bool> new_active(sites, false);
    for (size_t si = 0; si < sites; ++si) {
        bool act = false;
        for (int64_t a = 0; a < na; ++a) {
            const size_t base = (si * (size_t) na + (size_t) a) * 4;
            if (params4[base] != 0.0f) act = true;
            if (!agg_cfg.empty() && (((int) agg_cfg[base] & 1) != 0)) act = true;
        }
        new_active[si] = act;
    }
    std::vector<float> new_det = det.empty() ? std::vector<float>(sites * (size_t) na * (size_t) ne, 0.0f) : std::move(det);
    std::vector<float> new_agg_cfg = agg_cfg.empty() ? std::vector<float>(sites * (size_t) na * 4, 0.0f) : std::move(agg_cfg);
    // Pre-reserve rollback list BEFORE acquiring gate / writing devices so bad_alloc cannot skip rollback.
    std::vector<int> touched;
    touched.reserve(active_devs.size());
    // Block new CUDA graph launches and drain all in-flight windows before reading g_on_host or mutating any device table.
    ReloadGate reload_gate;
    if (g_reload_poisoned.load(std::memory_order_acquire)) return;
    int new_st = g_on_host.load(std::memory_order_acquire) ? 1 : 0;
    if ((flags & kBgaFlagHasDet) != 0u && !new_det.empty()) new_st |= 2;
    new_st |= ((int) na & 0xff) << 8;
    new_st = static_cast<int>(static_cast<uint32_t>(new_st) | ((axis_modes & 0xffffu) << 16u));
    const int new_st2[2] = {new_st, static_cast<int>(stage_masks)};
    const int old_st2[2] = {host_state_word(), static_cast<int>(g_abl.stage_masks)};

    // Noexcept POD error codes during write/rollback (never construct std::string before rollback/poison completes).
    enum ReloadErr : int { kRelNone = 0, kRelSetDev = 1, kRelCopySync = 2, kRelRestoreDev = 3 };
    auto write_dev = [](int d, const std::vector<float>& p, const std::vector<float>& dv,
                        const std::vector<float>& dt, const std::vector<float>& acfg,
                        const int st2[2], int& ec, int& edev) noexcept -> bool {
        if (cudaSetDevice(d) != cudaSuccess) { ec = kRelSetDev; edev = d; return false; }
        DevTables& t = g_dev[d];
        if (cudaMemcpy(t.params, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(t.dir, dv.data(), dv.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            (!dt.empty() && cudaMemcpy(t.det, dt.data(), dt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            (t.agg_cfg != nullptr && !acfg.empty() &&
             cudaMemcpy(t.agg_cfg, acfg.data(), acfg.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(t.state, st2, 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ec = kRelCopySync;
            edev = d;
            return false;
        }
        return true;
    };

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        beryl::log::warn("beryl-cuda", "gated ablation hot-reload skipped: cudaGetDevice failed");
        return;
    }
    bool ok = true;
    int fail_ec = kRelNone, fail_dev = -1;
    for (int d : active_devs) {
        if (cudaSetDevice(d) != cudaSuccess) {
            fail_ec = kRelSetDev;
            fail_dev = d;
            ok = false;
            break;
        }
        // Record device BEFORE first copy so a partial write (e.g. params copied, dir failed) is always rolled back.
        touched.push_back(d);
        if (!write_dev(d, params4, dir, new_det, new_agg_cfg, new_st2, fail_ec, fail_dev)) {
            ok = false;
            break;
        }
    }
    if (ok && cudaSetDevice(prev) != cudaSuccess) {
        fail_ec = kRelRestoreDev;
        fail_dev = prev;
        ok = false;
    }
    if (!ok) {
        // Transactional noexcept rollback: restore every touched device from untouched previous host tables.
        bool rb_ok = true;
        int rb_ec = kRelNone, rb_dev = -1;
        for (int d : touched) {
            if (!write_dev(d, g_params_host, g_dir_host, g_det_host, g_agg_cfg_host, old_st2, rb_ec, rb_dev)) rb_ok = false;
        }
        if (cudaSetDevice(prev) != cudaSuccess) {
            rb_ok = false;
            if (rb_ec == kRelNone) { rb_ec = kRelRestoreDev; rb_dev = prev; }
        }
        if (!rb_ok) {
            // Rollback failed: mark instance poisoned so callers refuse further CUDA graph launches,
            // and best-effort zero device state words across every active device.
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
            const int zero_st = 0;
            bool all_disabled = true;
            for (int d : active_devs) {
                if (cudaSetDevice(d) != cudaSuccess || g_dev[d].state == nullptr ||
                    cudaMemcpy(g_dev[d].state, &zero_st, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaDeviceSynchronize() != cudaSuccess) {
                    all_disabled = false;
                }
            }
            const bool prev_ok = (cudaSetDevice(prev) == cudaSuccess);
            beryl::log::error("beryl-cuda",
                               "gated ablation hot-reload rollback failed (ec=%d dev=%d; device_disable=%s; restore_dev=%s); instance poisoned",
                               rb_ec, rb_dev, all_disabled ? "ok" : "incomplete", prev_ok ? "ok" : "failed");
        } else {
            beryl::log::warn("beryl-cuda", "gated ablation hot-reload rolled back cleanly (ec=%d dev=%d)", fail_ec, fail_dev);
        }
        return;
    }

    // Commit host metadata only after every device has copied and synchronized cleanly.
    g_abl.n_axes = na;
    g_abl.flags = flags;
    g_abl.axis_modes = axis_modes & 0xffffu;
    g_abl.stage_masks = stage_masks;
    g_abl.has_agg_gates = !agg_cfg.empty();
    g_abl.active = std::move(new_active);
    g_params_host = std::move(params4);
    g_dir_host = std::move(dir);
    g_det_host = std::move(new_det);
    g_agg_cfg_host = std::move(new_agg_cfg);
    g_file_mtime = mt;
    g_file_size = sz;
    g_file_gen = gen;
}

void gated_ablation_set_enabled(bool on) {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    if (!g_abl.loaded() || g_reload_poisoned.load(std::memory_order_acquire) ||
        on == g_on_host.load(std::memory_order_acquire)) return;
    g_on_host.store(on, std::memory_order_release);
    const int st_word = host_state_word();
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].state == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            cudaMemcpy(g_dev[d].state, &st_word, sizeof(int), cudaMemcpyHostToDevice);
        }
    }
    cudaSetDevice(prev);
}

bool gated_ablation_enabled() { return g_abl.loaded() && g_on_host.load(std::memory_order_acquire) && !g_reload_poisoned.load(std::memory_order_acquire); }
bool gated_ablation_poisoned() { return g_reload_poisoned.load(std::memory_order_acquire); }

bool gated_ablation_window_begin() {
    std::unique_lock<std::mutex> lk(g_win_mu);
    g_win_cv.wait(lk, [] { return !g_reloading; });
    if (g_reload_poisoned.load(std::memory_order_acquire)) return false;
    ++g_active_windows;
    return true;
}

void gated_ablation_window_end(bool drained) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(g_win_mu);
        if (!drained) {
            g_reload_poisoned.store(true, std::memory_order_release);
            g_on_host.store(false, std::memory_order_release);
        }
        if (g_active_windows > 0 && --g_active_windows == 0) notify = true;
    }
    if (notify) g_win_cv.notify_all();
}
bool gated_ablation_per_request() { return g_abl.loaded() && g_abl.per_request; }
bool gated_ablation_default_gate() { return g_abl.loaded() && g_abl.default_gate; }
bool gated_ablation_trace_batch() { return g_abl.loaded() && g_abl.trace_batch; }
void gated_ablation_set_mode(bool per_request, bool default_gate) {
    g_abl.per_request = per_request;
    g_abl.default_gate = default_gate;
}

GatedAblationDeviceTables gated_ablation_device_tables() {
    const DevTables& t = g_dev[cur_device()];
    return {t.params, t.dir, t.det, t.state, t.agg_cfg, t.agg_accum};
}

void gated_ablation_bo(float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                       const uint8_t* token_gate) {
    if (T <= 0 || g_reload_poisoned.load(std::memory_order_acquire) || !g_abl.covers(layer, half)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_bo: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    if ((n_embd % 4) == 0 && n_embd <= kThreads * 4 * kMaxV4 && (((uintptr_t) bo & 15u) == 0u)) {
        launch_pdl(gated_ablation_bo_vec4_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) (n_embd / 4));
    } else {
        launch_pdl(gated_ablation_bo_generic_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) n_embd);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("gated_ablation_bo: launch failed");
}


void gated_ablation_bo_bf16(uint16_t* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                            const uint8_t* token_gate) {
    if (T <= 0 || g_reload_poisoned.load(std::memory_order_acquire) || !g_abl.covers(layer, half)) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_bo_bf16: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    if ((n_embd % 4) == 0 && n_embd <= kThreads * 4 * kMaxV4 && (((uintptr_t) bo & 7u) == 0u)) {
        launch_pdl(gated_ablation_bo_bf16_vec4_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) (n_embd / 4));
    } else {
        launch_pdl(gated_ablation_bo_bf16_generic_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) n_embd);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("gated_ablation_bo_bf16: launch failed");
}

void gated_ablation_add_bf16(uint16_t* x, float* bo, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream,
                             const uint8_t* token_gate) {
    if (T <= 0) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.params == nullptr || t.dir == nullptr || t.state == nullptr) {
        throw std::runtime_error("gated_ablation_add_bf16: tables not replicated on this device");
    }
    const int site = (int) (2 * layer + half);
    if ((n_embd % 4) == 0 && n_embd <= kThreads * 4 * kMaxV4 && (((uintptr_t) bo & 15u) == 0u) &&
        (((uintptr_t) x & 7u) == 0u)) {
        launch_pdl(gated_ablation_add_bf16_vec4_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   x, bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) (n_embd / 4));
    } else {
        launch_pdl(gated_ablation_add_bf16_generic_kernel, dim3((unsigned) T), dim3(kThreads), 0, (cudaStream_t) stream,
                   x, bo, t.params, t.dir, t.det, t.state, token_gate, t.agg_cfg, t.agg_accum, site, (int) n_embd);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("gated_ablation_add_bf16: launch failed");
}

void gated_ablation_reset() {
    std::lock_guard<std::mutex> lk(g_bga_mu);
    ReloadGate reload_gate;
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].params != nullptr || g_dev[d].state != nullptr) {
            if (cudaSetDevice(d) == cudaSuccess) free_dev(g_dev[d]);
        }
    }
    cudaSetDevice(prev);
    g_abl = GatedAblation{};
    g_on_host.store(true, std::memory_order_release);
    g_reload_poisoned.store(false, std::memory_order_release);
    g_params_host.clear();
    g_dir_host.clear();
    g_det_host.clear();
    g_agg_cfg_host.clear();
    g_file_path.clear();
    g_file_mtime = {};
    g_file_size = 0;
    g_file_gen = 0;
}

}  // namespace beryl::cuda
