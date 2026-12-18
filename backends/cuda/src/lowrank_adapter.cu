// src/lowrank_adapter.cu - CUDA kernels and graph-safe runtime for BRL1 low-rank adapters and AutoRoute.
#include "beryl/lowrank_adapter.hpp"
#include "beryl/log.hpp"
#include "beryl/pdl.hpp"
#include <beryl_common/bga_wire.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace beryl::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kRankTile = 8;
constexpr int kDevices = 64;
// Keep dynamic shared memory comfortably below the 48 KB default per-block limit.
constexpr size_t kMaxDynSmemBytes = 48u * 1024u - 1024u;

struct WriteBlockMeta {
    uint32_t site = 0u;
    uint16_t rank = 0u;
    uint8_t op_kind = beryl::common::kBrlOpLowrankSilu;
    size_t mat_a_off = 0u;  // float offset in d_mat_a (16-byte aligned)
    size_t aux_off = 0u;    // float offset in d_aux
    size_t mat_b_off = 0u;  // float offset in d_mat_b (16-byte aligned, SILU only)
};

struct HostLowRank {
    std::vector<WriteBlockMeta> blocks;
    std::vector<int> site_write_idx;  // [2 * L], -1 if inactive
    std::vector<int> site_route_idx;  // [2 * L], -1 if inactive

    std::vector<float> mat_a_packed;
    std::vector<float> aux_packed;
    std::vector<float> mat_b_packed;

    float route_thresh = 0.0f;
    std::vector<uint32_t> route_sites;
    std::vector<float> route_vecs;
    std::vector<float> route_mus;
    std::vector<float> route_inv_sds;
};

struct DevLowRank {
    float* mat_a = nullptr;
    float* aux = nullptr;
    float* mat_b = nullptr;
    float* route_vecs = nullptr;

    // Fixed-address runtime buffers for CUDA Graph capture & replay.
    int32_t* row_slots = nullptr;        // [kBrlMaxTokens]
    uint8_t* row_is_boundary = nullptr;  // [kBrlMaxTokens]
    float* route_scores = nullptr;       // [kBrlMaxTokens]
    int32_t* slot_latched = nullptr;     // [kBrlMaxSlots + 1] (index kBrlMaxSlots is internal sentinel)
    int32_t* enabled = nullptr;          // [1]
    uint64_t gen = 0ull;
    bool loaded = false;
};

static_assert((kBrlMaxSlots % 64) == 0, "kBrlMaxSlots must be a multiple of 64 for bitset validation");

LowRankAdapterState g_brl;
HostLowRank g_host;
DevLowRank g_dev[kDevices];
uint64_t g_brl_gen = 0ull;
std::atomic<bool> g_on_host{true};
std::shared_mutex g_brl_mu;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

size_t align_up_4(size_t n) noexcept {
    return (n + 3u) & ~size_t{3u};
}

void free_dev(DevLowRank& t) noexcept {
    if (t.mat_a != nullptr) cudaFree(t.mat_a);
    if (t.aux != nullptr) cudaFree(t.aux);
    if (t.mat_b != nullptr) cudaFree(t.mat_b);
    if (t.route_vecs != nullptr) cudaFree(t.route_vecs);
    if (t.row_slots != nullptr) cudaFree(t.row_slots);
    if (t.row_is_boundary != nullptr) cudaFree(t.row_is_boundary);
    if (t.route_scores != nullptr) cudaFree(t.route_scores);
    if (t.slot_latched != nullptr) cudaFree(t.slot_latched);
    if (t.enabled != nullptr) cudaFree(t.enabled);
    t = DevLowRank{};
}

bool dev_has_any_alloc(const DevLowRank& t) noexcept {
    return t.mat_a != nullptr || t.aux != nullptr || t.mat_b != nullptr || t.route_vecs != nullptr ||
           t.row_slots != nullptr || t.row_is_boundary != nullptr || t.route_scores != nullptr ||
           t.slot_latched != nullptr || t.enabled != nullptr;
}

void sync_if_not_capturing() noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(nullptr, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        return;
    }
    (void) cudaDeviceSynchronize();
}

void free_all_devices_locked() noexcept {
    int prev = 0;
    const bool has_prev = (cudaGetDevice(&prev) == cudaSuccess);
    for (int d = 0; d < kDevices; ++d) {
        if (!dev_has_any_alloc(g_dev[d])) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            sync_if_not_capturing();
            free_dev(g_dev[d]);
        }
    }
    if (has_prev) (void) cudaSetDevice(prev);
}

bool upload_here_locked(std::string& err) {
    DevLowRank& t = g_dev[cur_device()];
    if (dev_has_any_alloc(t)) {
        sync_if_not_capturing();
        free_dev(t);
    }

    const size_t mat_a_bytes = g_host.mat_a_packed.size() * sizeof(float);
    const size_t aux_bytes = g_host.aux_packed.size() * sizeof(float);
    const size_t mat_b_bytes = g_host.mat_b_packed.size() * sizeof(float);
    const size_t rvec_bytes = g_host.route_vecs.size() * sizeof(float);

    const size_t slots_bytes = static_cast<size_t>(kBrlMaxTokens) * sizeof(int32_t);
    const size_t bnd_bytes = static_cast<size_t>(kBrlMaxTokens) * sizeof(uint8_t);
    const size_t scores_bytes = static_cast<size_t>(kBrlMaxTokens) * sizeof(float);
    const size_t latched_bytes = static_cast<size_t>(kBrlMaxSlots + 1) * sizeof(int32_t);

    if ((mat_a_bytes > 0u && cudaMalloc(&t.mat_a, mat_a_bytes) != cudaSuccess) ||
        (aux_bytes > 0u && cudaMalloc(&t.aux, aux_bytes) != cudaSuccess) ||
        (mat_b_bytes > 0u && cudaMalloc(&t.mat_b, mat_b_bytes) != cudaSuccess) ||
        (rvec_bytes > 0u && cudaMalloc(&t.route_vecs, rvec_bytes) != cudaSuccess) ||
        cudaMalloc(&t.row_slots, slots_bytes) != cudaSuccess ||
        cudaMalloc(&t.row_is_boundary, bnd_bytes) != cudaSuccess ||
        cudaMalloc(&t.route_scores, scores_bytes) != cudaSuccess ||
        cudaMalloc(&t.slot_latched, latched_bytes) != cudaSuccess ||
        cudaMalloc(&t.enabled, sizeof(int32_t)) != cudaSuccess) {
        free_dev(t);
        err = "lowrank adapter: device allocation failed";
        return false;
    }

    const int32_t init_en = g_on_host.load(std::memory_order_acquire) ? 1 : 0;
    const int slot_fill_byte = g_brl.has_autoroute ? 0xFF : 0x00;  // -1 (bypass) with AutoRoute, 0 without
    std::vector<int32_t> init_latched(static_cast<size_t>(kBrlMaxSlots + 1), g_brl.has_autoroute ? 0 : 1);
    init_latched[static_cast<size_t>(kBrlMaxSlots)] = 0;  // internal sentinel never active

    if ((mat_a_bytes > 0u &&
         cudaMemcpy(t.mat_a, g_host.mat_a_packed.data(), mat_a_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (aux_bytes > 0u &&
         cudaMemcpy(t.aux, g_host.aux_packed.data(), aux_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (mat_b_bytes > 0u &&
         cudaMemcpy(t.mat_b, g_host.mat_b_packed.data(), mat_b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        (rvec_bytes > 0u &&
         cudaMemcpy(t.route_vecs, g_host.route_vecs.data(), rvec_bytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
        cudaMemset(t.row_slots, slot_fill_byte, slots_bytes) != cudaSuccess ||
        cudaMemset(t.row_is_boundary, 0, bnd_bytes) != cudaSuccess ||
        cudaMemset(t.route_scores, 0, scores_bytes) != cudaSuccess ||
        cudaMemcpy(t.slot_latched, init_latched.data(), latched_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.enabled, &init_en, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_dev(t);
        err = "lowrank adapter: host-to-device copy failed";
        return false;
    }
    t.gen = g_brl_gen;
    t.loaded = true;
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

__device__ __forceinline__ float brl_silu(float x) {
    // Exact numerically-stable SiLU matching Python/PyTorch/Triton/Metal (underflows to exact 0.0f for x < -88).
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }
    if (x < -88.0f) {
        return 0.0f;
    }
    const float ex = expf(x);
    return (x * ex) / (1.0f + ex);
}

struct Fp32ActCodec {
    using Elem = float;
    static constexpr uintptr_t kVecAlignMask = 15u;

    __device__ __forceinline__ static float load(float v) { return v; }
    __device__ __forceinline__ static float store(float v) { return v; }

    __device__ __forceinline__ static float4 load4(const float* base, int vec_i) {
        return reinterpret_cast<const float4*>(base)[vec_i];
    }

    __device__ __forceinline__ static void add_delta4(float* base, int vec_i,
                                                      float d0, float d1, float d2, float d3) {
        float4* p = reinterpret_cast<float4*>(base) + vec_i;
        const float4 cur = *p;
        // Bitwise uint32 select prevents --use_fast_math from folding -0.0 + 0.0 -> +0.0 on zero-delta lanes.
        const uint32_t u0 = (d0 != 0.0f) ? __float_as_uint(__fadd_rn(cur.x, d0)) : __float_as_uint(cur.x);
        const uint32_t u1 = (d1 != 0.0f) ? __float_as_uint(__fadd_rn(cur.y, d1)) : __float_as_uint(cur.y);
        const uint32_t u2 = (d2 != 0.0f) ? __float_as_uint(__fadd_rn(cur.z, d2)) : __float_as_uint(cur.z);
        const uint32_t u3 = (d3 != 0.0f) ? __float_as_uint(__fadd_rn(cur.w, d3)) : __float_as_uint(cur.w);
        *reinterpret_cast<uint4*>(p) = make_uint4(u0, u1, u2, u3);
    }
};

struct Bf16ActCodec {
    using Elem = uint16_t;
    static constexpr uintptr_t kVecAlignMask = 7u;

    __device__ __forceinline__ static float load(uint16_t u) {
        return __bfloat162float(__ushort_as_bfloat16(u));
    }
    __device__ __forceinline__ static uint16_t store(float v) {
        return __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }

    __device__ __forceinline__ static float4 load4(const uint16_t* base, int vec_i) {
        const uint2 u = reinterpret_cast<const uint2*>(base)[vec_i];
        return make_float4(load(static_cast<uint16_t>(u.x & 0xffffu)),
                           load(static_cast<uint16_t>(u.x >> 16u)),
                           load(static_cast<uint16_t>(u.y & 0xffffu)),
                           load(static_cast<uint16_t>(u.y >> 16u)));
    }

    __device__ __forceinline__ static void add_delta4(uint16_t* base, int vec_i,
                                                      float d0, float d1, float d2, float d3) {
        uint2* p = reinterpret_cast<uint2*>(base) + vec_i;
        const uint2 cur = *p;
        const uint16_t h0 = static_cast<uint16_t>(cur.x & 0xffffu);
        const uint16_t h1 = static_cast<uint16_t>(cur.x >> 16u);
        const uint16_t h2 = static_cast<uint16_t>(cur.y & 0xffffu);
        const uint16_t h3 = static_cast<uint16_t>(cur.y >> 16u);
        const uint16_t r0 = (d0 != 0.0f) ? store(__fadd_rn(load(h0), d0)) : h0;
        const uint16_t r1 = (d1 != 0.0f) ? store(__fadd_rn(load(h1), d1)) : h1;
        const uint16_t r2 = (d2 != 0.0f) ? store(__fadd_rn(load(h2), d2)) : h2;
        const uint16_t r3 = (d3 != 0.0f) ? store(__fadd_rn(load(h3), d3)) : h3;
        *p = make_uint2(static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                        static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
    }
};

struct Fp16ActCodec {
    using Elem = uint16_t;
    static constexpr uintptr_t kVecAlignMask = 7u;

    __device__ __forceinline__ static float load(uint16_t u) {
        return __half2float(__ushort_as_half(u));
    }
    __device__ __forceinline__ static uint16_t store(float v) {
        return __half_as_ushort(__float2half_rn(v));
    }

    __device__ __forceinline__ static float4 load4(const uint16_t* base, int vec_i) {
        const uint2 u = reinterpret_cast<const uint2*>(base)[vec_i];
        return make_float4(load(static_cast<uint16_t>(u.x & 0xffffu)),
                           load(static_cast<uint16_t>(u.x >> 16u)),
                           load(static_cast<uint16_t>(u.y & 0xffffu)),
                           load(static_cast<uint16_t>(u.y >> 16u)));
    }

    __device__ __forceinline__ static void add_delta4(uint16_t* base, int vec_i,
                                                      float d0, float d1, float d2, float d3) {
        uint2* p = reinterpret_cast<uint2*>(base) + vec_i;
        const uint2 cur = *p;
        const uint16_t h0 = static_cast<uint16_t>(cur.x & 0xffffu);
        const uint16_t h1 = static_cast<uint16_t>(cur.x >> 16u);
        const uint16_t h2 = static_cast<uint16_t>(cur.y & 0xffffu);
        const uint16_t h3 = static_cast<uint16_t>(cur.y >> 16u);
        const uint16_t r0 = (d0 != 0.0f) ? store(__fadd_rn(load(h0), d0)) : h0;
        const uint16_t r1 = (d1 != 0.0f) ? store(__fadd_rn(load(h1), d1)) : h1;
        const uint16_t r2 = (d2 != 0.0f) ? store(__fadd_rn(load(h2), d2)) : h2;
        const uint16_t r3 = (d3 != 0.0f) ? store(__fadd_rn(load(h3), d3)) : h3;
        *p = make_uint2(static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                        static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
    }
};

__global__ void brl_set_slot_latched_kernel(int32_t* __restrict__ slot_latched, int32_t slot, int32_t latched) {
    slot_latched[slot] = latched;
}

// Read-only AutoRoute accumulation kernel. Updates slot_latched[slot] directly on device at last_route_site.
template <typename Codec, bool kVec4>
__global__ void __launch_bounds__(kThreads)
brl_route_kernel(const typename Codec::Elem* __restrict__ y,
                 const float* __restrict__ route_vec,
                 const int32_t* __restrict__ d_enabled,
                 const int32_t* __restrict__ row_slots,
                 const uint8_t* __restrict__ row_is_boundary,
                 float* __restrict__ route_scores,
                 int32_t* __restrict__ slot_latched,
                 float mu, float inv_sd, float thresh,
                 int is_first, int is_last, int n_dim) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (d_enabled[0] == 0 || t >= static_cast<int>(kBrlMaxTokens)) {
        pdl_launch_dependents();
        return;
    }
    const int32_t slot = row_slots[t];
    const uint8_t is_bnd = row_is_boundary[t];
    if (is_bnd == 0u || slot < 0 || slot >= static_cast<int32_t>(kBrlMaxSlots)) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_elems = kVec4 ? (static_cast<size_t>(n_dim) * 4u) : static_cast<size_t>(n_dim);
    const typename Codec::Elem* y_row = y + static_cast<size_t>(t) * row_elems;

    float acc = 0.0f;
    if constexpr (kVec4) {
        const float4* v4 = reinterpret_cast<const float4*>(route_vec);
        for (int i = tid; i < n_dim; i += kThreads) {
            acc += f4_dot(Codec::load4(y_row, i), __ldg(v4 + i));
        }
    } else {
        for (int j = tid; j < n_dim; j += kThreads) {
            acc = fmaf(Codec::load(y_row[j]), __ldg(route_vec + j), acc);
        }
    }
    acc = warp_sum(acc);
    __shared__ float sm[kWarps];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
        if (lane == 0) {
            const float contrib = (tot - mu) * inv_sd;
            const float score = (is_first != 0) ? contrib : (route_scores[t] + contrib);
            route_scores[t] = score;
            if (is_last != 0) {
                slot_latched[slot] = (score > thresh) ? 1 : 0;
            }
        }
    }
    pdl_launch_dependents();
}

// OP_LOWRANK_SILU: z = SiLU(y @ B^T + b), delta = z @ U_T; strict 0-ULP when gated off or delta == 0.
template <typename Codec, bool kVec4>
__global__ void __launch_bounds__(kThreads)
brl_silu_kernel(typename Codec::Elem* __restrict__ y,
                const float* __restrict__ mat_b,
                const float* __restrict__ bias,
                const float* __restrict__ mat_ut,
                const int32_t* __restrict__ d_enabled,
                const int32_t* __restrict__ row_slots,
                const int32_t* __restrict__ slot_latched,
                int rank, int n_dim) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (d_enabled[0] == 0 || t >= static_cast<int>(kBrlMaxTokens)) {
        pdl_launch_dependents();
        return;
    }
    const int32_t slot = row_slots[t];
    if (slot < 0 || slot >= static_cast<int32_t>(kBrlMaxSlots) || slot_latched[slot] == 0) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ float s_z[];
    __shared__ float sm[kRankTile][kWarps];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_elems = kVec4 ? (static_cast<size_t>(n_dim) * 4u) : static_cast<size_t>(n_dim);
    typename Codec::Elem* y_row = y + static_cast<size_t>(t) * row_elems;

    for (int r0 = 0; r0 < rank; r0 += kRankTile) {
        const int r_cnt = (rank - r0 < kRankTile) ? (rank - r0) : kRankTile;
        float acc[kRankTile];
#pragma unroll
        for (int k = 0; k < kRankTile; ++k) acc[k] = 0.0f;

        if constexpr (kVec4) {
            const float4* b4 = reinterpret_cast<const float4*>(mat_b);
            for (int i = tid; i < n_dim; i += kThreads) {
                const float4 yv = Codec::load4(y_row, i);
                for (int k = 0; k < r_cnt; ++k) {
                    const float4 bv = __ldg(b4 + static_cast<size_t>(r0 + k) * static_cast<size_t>(n_dim) + i);
                    acc[k] += f4_dot(yv, bv);
                }
            }
        } else {
            for (int j = tid; j < n_dim; j += kThreads) {
                const float yv = Codec::load(y_row[j]);
                for (int k = 0; k < r_cnt; ++k) {
                    const float bv = __ldg(mat_b + static_cast<size_t>(r0 + k) * static_cast<size_t>(n_dim) + j);
                    acc[k] = fmaf(yv, bv, acc[k]);
                }
            }
        }

        for (int k = 0; k < r_cnt; ++k) {
            const float ws = warp_sum(acc[k]);
            if (lane == 0) sm[k][warp] = ws;
        }
        __syncthreads();
        if (warp < r_cnt) {
            const float tot = warp_sum(lane < kWarps ? sm[warp][lane] : 0.0f);
            if (lane == 0) {
                const int rk = r0 + warp;
                s_z[rk] = brl_silu(tot + __ldg(bias + rk));
            }
        }
        __syncthreads();
    }

    int local_nz = 0;
    for (int k = tid; k < rank; k += kThreads) {
        if (s_z[k] != 0.0f) local_nz = 1;
    }
    if (!__syncthreads_or(local_nz)) {
        pdl_launch_dependents();
        return;
    }

    if constexpr (kVec4) {
        const float4* u4 = reinterpret_cast<const float4*>(mat_ut);
        for (int i = tid; i < n_dim; i += kThreads) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k = 0; k < rank; ++k) {
                const float zk = s_z[k];
                if (zk == 0.0f) continue;
                const float4 uv = __ldg(u4 + static_cast<size_t>(k) * static_cast<size_t>(n_dim) + i);
                d0 = fmaf(zk, uv.x, d0);
                d1 = fmaf(zk, uv.y, d1);
                d2 = fmaf(zk, uv.z, d2);
                d3 = fmaf(zk, uv.w, d3);
            }
            if (d0 != 0.0f || d1 != 0.0f || d2 != 0.0f || d3 != 0.0f) {
                Codec::add_delta4(y_row, i, d0, d1, d2, d3);
            }
        }
    } else {
        for (int j = tid; j < n_dim; j += kThreads) {
            float dj = 0.0f;
            for (int k = 0; k < rank; ++k) {
                const float zk = s_z[k];
                if (zk == 0.0f) continue;
                dj = fmaf(zk, __ldg(mat_ut + static_cast<size_t>(k) * static_cast<size_t>(n_dim) + j), dj);
            }
            if (dj != 0.0f) {
                y_row[j] = Codec::store(__fadd_rn(Codec::load(y_row[j]), dj));
            }
        }
    }
    pdl_launch_dependents();
}

// OP_ORTHO_ROT: p = y @ Q_T^T, c = M @ p, delta = c @ Q_T; strict 0-ULP when gated off or delta == 0.
template <typename Codec, bool kVec4>
__global__ void __launch_bounds__(kThreads)
brl_ortho_kernel(typename Codec::Elem* __restrict__ y,
                 const float* __restrict__ mat_qt,
                 const float* __restrict__ mat_m,
                 const int32_t* __restrict__ d_enabled,
                 const int32_t* __restrict__ row_slots,
                 const int32_t* __restrict__ slot_latched,
                 int rank, int n_dim) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (d_enabled[0] == 0 || t >= static_cast<int>(kBrlMaxTokens)) {
        pdl_launch_dependents();
        return;
    }
    const int32_t slot = row_slots[t];
    if (slot < 0 || slot >= static_cast<int32_t>(kBrlMaxSlots) || slot_latched[slot] == 0) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ float s_buf[];
    float* s_p = s_buf;
    float* s_c = s_buf + rank;
    __shared__ float sm[kRankTile][kWarps];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row_elems = kVec4 ? (static_cast<size_t>(n_dim) * 4u) : static_cast<size_t>(n_dim);
    typename Codec::Elem* y_row = y + static_cast<size_t>(t) * row_elems;

    for (int r0 = 0; r0 < rank; r0 += kRankTile) {
        const int r_cnt = (rank - r0 < kRankTile) ? (rank - r0) : kRankTile;
        float acc[kRankTile];
#pragma unroll
        for (int k = 0; k < kRankTile; ++k) acc[k] = 0.0f;

        if constexpr (kVec4) {
            const float4* q4 = reinterpret_cast<const float4*>(mat_qt);
            for (int i = tid; i < n_dim; i += kThreads) {
                const float4 yv = Codec::load4(y_row, i);
                for (int k = 0; k < r_cnt; ++k) {
                    const float4 qv = __ldg(q4 + static_cast<size_t>(r0 + k) * static_cast<size_t>(n_dim) + i);
                    acc[k] += f4_dot(yv, qv);
                }
            }
        } else {
            for (int j = tid; j < n_dim; j += kThreads) {
                const float yv = Codec::load(y_row[j]);
                for (int k = 0; k < r_cnt; ++k) {
                    const float qv = __ldg(mat_qt + static_cast<size_t>(r0 + k) * static_cast<size_t>(n_dim) + j);
                    acc[k] = fmaf(yv, qv, acc[k]);
                }
            }
        }

        for (int k = 0; k < r_cnt; ++k) {
            const float ws = warp_sum(acc[k]);
            if (lane == 0) sm[k][warp] = ws;
        }
        __syncthreads();
        if (warp < r_cnt) {
            const float tot = warp_sum(lane < kWarps ? sm[warp][lane] : 0.0f);
            if (lane == 0) {
                s_p[r0 + warp] = tot;
            }
        }
        __syncthreads();
    }

    int local_nz = 0;
    for (int i = tid; i < rank; i += kThreads) {
        float ci = 0.0f;
        const float* m_row = mat_m + static_cast<size_t>(i) * static_cast<size_t>(rank);
        for (int k = 0; k < rank; ++k) {
            ci = fmaf(__ldg(m_row + k), s_p[k], ci);
        }
        s_c[i] = ci;
        if (ci != 0.0f) local_nz = 1;
    }
    if (!__syncthreads_or(local_nz)) {
        pdl_launch_dependents();
        return;
    }

    if constexpr (kVec4) {
        const float4* q4 = reinterpret_cast<const float4*>(mat_qt);
        for (int i = tid; i < n_dim; i += kThreads) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k = 0; k < rank; ++k) {
                const float ck = s_c[k];
                if (ck == 0.0f) continue;
                const float4 qv = __ldg(q4 + static_cast<size_t>(k) * static_cast<size_t>(n_dim) + i);
                d0 = fmaf(ck, qv.x, d0);
                d1 = fmaf(ck, qv.y, d1);
                d2 = fmaf(ck, qv.z, d2);
                d3 = fmaf(ck, qv.w, d3);
            }
            if (d0 != 0.0f || d1 != 0.0f || d2 != 0.0f || d3 != 0.0f) {
                Codec::add_delta4(y_row, i, d0, d1, d2, d3);
            }
        }
    } else {
        for (int j = tid; j < n_dim; j += kThreads) {
            float dj = 0.0f;
            for (int k = 0; k < rank; ++k) {
                const float ck = s_c[k];
                if (ck == 0.0f) continue;
                dj = fmaf(ck, __ldg(mat_qt + static_cast<size_t>(k) * static_cast<size_t>(n_dim) + j), dj);
            }
            if (dj != 0.0f) {
                y_row[j] = Codec::store(__fadd_rn(Codec::load(y_row[j]), dj));
            }
        }
    }
    pdl_launch_dependents();
}

template <typename Codec>
void apply_impl(typename Codec::Elem* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream) {
    std::shared_lock<std::shared_mutex> lk(g_brl_mu);
    if (y == nullptr || T <= 0 || !g_brl.covers(layer, half)) return;
    if (n_embd != g_brl.n_embd) {
        throw std::runtime_error("lowrank_adapter_apply: n_embd mismatch");
    }
    if (T > kBrlMaxTokens) {
        throw std::runtime_error("lowrank_adapter_apply: T exceeds kBrlMaxTokens");
    }
    const DevLowRank& t = g_dev[cur_device()];
    if (!t.loaded || t.gen != g_brl_gen || t.enabled == nullptr || t.row_slots == nullptr ||
        t.slot_latched == nullptr) {
        throw std::runtime_error("lowrank_adapter_apply: adapter not replicated on this device");
    }

    const size_t site = static_cast<size_t>(2 * layer + half);
    const bool use_vec4 = ((n_embd % 4) == 0) && ((reinterpret_cast<uintptr_t>(y) & Codec::kVecAlignMask) == 0u);
    const int n_dim = use_vec4 ? static_cast<int>(n_embd / 4) : static_cast<int>(n_embd);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    const int ridx = g_host.site_route_idx[site];
    if (ridx >= 0) {
        const size_t ri = static_cast<size_t>(ridx);
        const float* rvec = t.route_vecs + ri * static_cast<size_t>(n_embd);
        const int is_first = (ridx == 0) ? 1 : 0;
        const int is_last = (ri + 1u == g_host.route_sites.size()) ? 1 : 0;
        if (use_vec4) {
            launch_pdl(brl_route_kernel<Codec, true>, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, cu_stream,
                       y, rvec, t.enabled, t.row_slots, t.row_is_boundary, t.route_scores, t.slot_latched,
                       g_host.route_mus[ri], g_host.route_inv_sds[ri], g_host.route_thresh,
                       is_first, is_last, n_dim);
        } else {
            launch_pdl(brl_route_kernel<Codec, false>, dim3(static_cast<unsigned>(T)), dim3(kThreads), 0, cu_stream,
                       y, rvec, t.enabled, t.row_slots, t.row_is_boundary, t.route_scores, t.slot_latched,
                       g_host.route_mus[ri], g_host.route_inv_sds[ri], g_host.route_thresh,
                       is_first, is_last, n_dim);
        }
        if (cudaPeekAtLastError() != cudaSuccess) {
            throw std::runtime_error("lowrank_adapter_apply: route kernel launch failed");
        }
    }

    const int widx = g_host.site_write_idx[site];
    if (widx >= 0) {
        const WriteBlockMeta& blk = g_host.blocks[static_cast<size_t>(widx)];
        const int rank = static_cast<int>(blk.rank);
        const float* mat_a = t.mat_a + blk.mat_a_off;
        const float* aux = t.aux + blk.aux_off;
        if (blk.op_kind == beryl::common::kBrlOpLowrankSilu) {
            const float* mat_b = t.mat_b + blk.mat_b_off;
            const size_t smem = static_cast<size_t>(rank) * sizeof(float);
            if (use_vec4) {
                launch_pdl(brl_silu_kernel<Codec, true>, dim3(static_cast<unsigned>(T)), dim3(kThreads), smem,
                           cu_stream, y, mat_a, aux, mat_b, t.enabled, t.row_slots, t.slot_latched, rank, n_dim);
            } else {
                launch_pdl(brl_silu_kernel<Codec, false>, dim3(static_cast<unsigned>(T)), dim3(kThreads), smem,
                           cu_stream, y, mat_a, aux, mat_b, t.enabled, t.row_slots, t.slot_latched, rank, n_dim);
            }
        } else {
            const size_t smem = 2u * static_cast<size_t>(rank) * sizeof(float);
            if (use_vec4) {
                launch_pdl(brl_ortho_kernel<Codec, true>, dim3(static_cast<unsigned>(T)), dim3(kThreads), smem,
                           cu_stream, y, mat_a, aux, t.enabled, t.row_slots, t.slot_latched, rank, n_dim);
            } else {
                launch_pdl(brl_ortho_kernel<Codec, false>, dim3(static_cast<unsigned>(T)), dim3(kThreads), smem,
                           cu_stream, y, mat_a, aux, t.enabled, t.row_slots, t.slot_latched, rank, n_dim);
            }
        }
        if (cudaPeekAtLastError() != cudaSuccess) {
            throw std::runtime_error("lowrank_adapter_apply: write kernel launch failed");
        }
    }
}

bool load_bytes_impl(const uint8_t* brl_bytes, size_t size,
                     int64_t expected_layers, int64_t expected_embd,
                     const std::string& source_label, std::string& err) {
    beryl::common::ParsedBrl1 parsed;
    const uint32_t exp_l = expected_layers > 0 ? static_cast<uint32_t>(expected_layers) : 0u;
    const uint32_t exp_e = expected_embd > 0 ? static_cast<uint32_t>(expected_embd) : 0u;
    if (!beryl::common::parse_brl1_bytes(brl_bytes, size, parsed, err, exp_l, exp_e, source_label)) {
        err = "lowrank adapter: " + err;
        return false;
    }

    const size_t n_sites = 2u * static_cast<size_t>(parsed.n_layers);
    LowRankAdapterState next_state;
    next_state.n_layers = static_cast<int64_t>(parsed.n_layers);
    next_state.n_embd = static_cast<int64_t>(parsed.n_embd);
    next_state.has_autoroute = parsed.has_route_probe && !parsed.route_probe.sites.empty();
    next_state.active.assign(n_sites, false);

    HostLowRank next_host;
    next_host.site_write_idx.assign(n_sites, -1);
    next_host.site_route_idx.assign(n_sites, -1);
    next_host.blocks.reserve(parsed.blocks.size());

    for (const auto& blk : parsed.blocks) {
        const size_t need_smem = (blk.op_kind == beryl::common::kBrlOpOrthoRot ? 2u : 1u) *
                                 static_cast<size_t>(blk.rank) * sizeof(float);
        if (need_smem > kMaxDynSmemBytes) {
            err = "lowrank adapter: block rank exceeds per-block dynamic shared memory limit";
            return false;
        }
        WriteBlockMeta meta;
        meta.site = blk.site;
        meta.rank = blk.rank;
        meta.op_kind = blk.op_kind;

        const size_t a_off = align_up_4(next_host.mat_a_packed.size());
        next_host.mat_a_packed.resize(a_off + blk.mat_a.size(), 0.0f);
        std::memcpy(next_host.mat_a_packed.data() + a_off, blk.mat_a.data(), blk.mat_a.size() * sizeof(float));
        meta.mat_a_off = a_off;

        const size_t aux_off = next_host.aux_packed.size();
        next_host.aux_packed.insert(next_host.aux_packed.end(), blk.aux.begin(), blk.aux.end());
        meta.aux_off = aux_off;

        if (blk.op_kind == beryl::common::kBrlOpLowrankSilu) {
            const size_t b_off = align_up_4(next_host.mat_b_packed.size());
            next_host.mat_b_packed.resize(b_off + blk.mat_b.size(), 0.0f);
            std::memcpy(next_host.mat_b_packed.data() + b_off, blk.mat_b.data(), blk.mat_b.size() * sizeof(float));
            meta.mat_b_off = b_off;
        }

        const int idx = static_cast<int>(next_host.blocks.size());
        next_host.blocks.push_back(meta);
        next_host.site_write_idx[blk.site] = idx;
        next_state.active[blk.site] = true;
    }

    if (next_state.has_autoroute) {
        next_host.route_thresh = parsed.route_probe.thresh;
        next_host.route_sites = parsed.route_probe.sites;
        next_host.route_vecs = parsed.route_probe.vecs;
        next_host.route_mus = parsed.route_probe.mus;
        next_host.route_inv_sds = parsed.route_probe.inv_sds;
        for (size_t i = 0u; i < next_host.route_sites.size(); ++i) {
            const uint32_t s = next_host.route_sites[i];
            next_host.site_route_idx[s] = static_cast<int>(i);
            next_state.active[s] = true;
        }
    }

    std::unique_lock<std::shared_mutex> lk(g_brl_mu);
    free_all_devices_locked();
    ++g_brl_gen;
    g_brl = std::move(next_state);
    g_host = std::move(next_host);
    g_on_host.store(true, std::memory_order_release);

    if (!upload_here_locked(err)) {
        g_brl = LowRankAdapterState{};
        g_host = HostLowRank{};
        return false;
    }

    beryl::log::info("beryl-cuda",
                     "lowrank adapter loaded: %s (L=%lld, N=%lld, write_sites=%zu, route_sites=%zu, autoroute=%d)",
                     source_label.empty() ? "<bytes>" : source_label.c_str(),
                     (long long) g_brl.n_layers, (long long) g_brl.n_embd,
                     g_host.blocks.size(), g_host.route_sites.size(), g_brl.has_autoroute ? 1 : 0);
    return true;
}

}  // namespace

const LowRankAdapterState& lowrank_adapter() { return g_brl; }

bool lowrank_adapter_load_bytes(const uint8_t* brl_bytes, size_t size,
                                int64_t expected_layers, int64_t expected_embd,
                                std::string& err) {
    return load_bytes_impl(brl_bytes, size, expected_layers, expected_embd, {}, err);
}

bool lowrank_adapter_load_file(const std::string& bga_path,
                               int64_t expected_layers, int64_t expected_embd,
                               std::string& err) {
    beryl::common::ResolvedBundleBytes bundle;
    const uint32_t exp_l = expected_layers > 0 ? static_cast<uint32_t>(expected_layers) : 0u;
    const uint32_t exp_e = expected_embd > 0 ? static_cast<uint32_t>(expected_embd) : 0u;
    if (!beryl::common::resolve_bundle_path(bga_path, bundle, err, exp_l, exp_e)) {
        err = "lowrank adapter: " + err;
        return false;
    }
    if (!bundle.has_brl) {
        err = "lowrank adapter: no embedded BRL1 chunk found in " + bga_path;
        return false;
    }
    return load_bytes_impl(bundle.brl_bytes.data(), bundle.brl_bytes.size(),
                           expected_layers, expected_embd, bundle.brl_source, err);
}

bool lowrank_adapter_load_env(int64_t n_layers, int64_t n_embd, std::string& err) {
    const char* bga_env = std::getenv("BERYL_BGA_PATH");
    if (bga_env == nullptr || bga_env[0] == '\0') return true;
    beryl::common::ResolvedBundleBytes bundle;
    const uint32_t exp_l = n_layers > 0 ? static_cast<uint32_t>(n_layers) : 0u;
    const uint32_t exp_e = n_embd > 0 ? static_cast<uint32_t>(n_embd) : 0u;
    if (!beryl::common::resolve_bundle_path(bga_env, bundle, err, exp_l, exp_e)) {
        err = "lowrank adapter: " + err;
        return false;
    }
    if (!bundle.has_brl) return true;
    return load_bytes_impl(bundle.brl_bytes.data(), bundle.brl_bytes.size(),
                           n_layers, n_embd, bundle.brl_source, err);
}

bool lowrank_adapter_replicate(std::string& err) {
    std::unique_lock<std::shared_mutex> lk(g_brl_mu);
    if (!g_brl.loaded()) return true;
    DevLowRank& t = g_dev[cur_device()];
    if (t.loaded && t.gen == g_brl_gen) return true;
    return upload_here_locked(err);
}

void lowrank_adapter_set_enabled(bool on) {
    std::unique_lock<std::shared_mutex> lk(g_brl_mu);
    if (!g_brl.loaded()) return;
    g_on_host.store(on, std::memory_order_release);
    const int32_t val = on ? 1 : 0;
    int prev = 0;
    const bool has_prev = (cudaGetDevice(&prev) == cudaSuccess);
    for (int d = 0; d < kDevices; ++d) {
        if (!g_dev[d].loaded || g_dev[d].enabled == nullptr) continue;
        if (cudaSetDevice(d) == cudaSuccess) {
            (void) cudaMemcpy(g_dev[d].enabled, &val, sizeof(int32_t), cudaMemcpyHostToDevice);
        }
    }
    if (has_prev) (void) cudaSetDevice(prev);
}

bool lowrank_adapter_enabled() {
    std::shared_lock<std::shared_mutex> lk(g_brl_mu);
    return g_brl.loaded() && g_on_host.load(std::memory_order_acquire);
}

void lowrank_adapter_reset() {
    std::unique_lock<std::shared_mutex> lk(g_brl_mu);
    free_all_devices_locked();
    g_brl = LowRankAdapterState{};
    g_host = HostLowRank{};
    g_on_host.store(true, std::memory_order_release);
}

bool lowrank_adapter_configure_batch(const int32_t* host_row_slots,
                                     const uint8_t* host_row_is_boundary,
                                     int64_t T, void* stream) {
    std::shared_lock<std::shared_mutex> lk(g_brl_mu);
    if (T <= 0) return true;
    if (T > kBrlMaxTokens || !g_brl.loaded()) return false;
    const DevLowRank& t = g_dev[cur_device()];
    if (!t.loaded || t.gen != g_brl_gen || t.row_slots == nullptr || t.row_is_boundary == nullptr) return false;

    // Validate slot bounds [0, kBrlMaxSlots) and reject duplicate AutoRoute boundaries per slot before H2D copy.
    if (host_row_slots != nullptr) {
        uint64_t seen_bnd[static_cast<size_t>(kBrlMaxSlots) / 64u] = {};
        for (int64_t i = 0; i < T; ++i) {
            const int32_t slot = host_row_slots[i];
            if (slot >= static_cast<int32_t>(kBrlMaxSlots)) {
                beryl::log::error("beryl-cuda",
                                  "lowrank_adapter_configure_batch: row %lld slot %d out of range (must be < %lld)",
                                  (long long) i, (int) slot, (long long) kBrlMaxSlots);
                return false;
            }
            if (host_row_is_boundary != nullptr && host_row_is_boundary[i] != 0u && slot >= 0) {
                const size_t word = static_cast<size_t>(slot) >> 6u;
                const uint64_t bit = uint64_t{1u} << (static_cast<unsigned>(slot) & 63u);
                if ((seen_bnd[word] & bit) != 0ull) {
                    beryl::log::error("beryl-cuda",
                                      "lowrank_adapter_configure_batch: duplicate AutoRoute boundary for slot %d at row %lld",
                                      (int) slot, (long long) i);
                    return false;
                }
                seen_bnd[word] |= bit;
            }
        }
    } else if (!g_brl.has_autoroute && host_row_is_boundary != nullptr) {
        int bnd_count = 0;
        for (int64_t i = 0; i < T; ++i) {
            if (host_row_is_boundary[i] != 0u && ++bnd_count > 1) {
                beryl::log::error("beryl-cuda",
                                  "lowrank_adapter_configure_batch: duplicate boundary for default slot 0 at row %lld",
                                  (long long) i);
                return false;
            }
        }
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const size_t slots_bytes = static_cast<size_t>(T) * sizeof(int32_t);
    const size_t bnd_bytes = static_cast<size_t>(T) * sizeof(uint8_t);

    cudaError_t e1 = cudaSuccess;
    if (host_row_slots != nullptr) {
        e1 = cudaMemcpyAsync(t.row_slots, host_row_slots, slots_bytes, cudaMemcpyHostToDevice, cu_stream);
    } else {
        const int fill = g_brl.has_autoroute ? 0xFF : 0x00;
        e1 = cudaMemsetAsync(t.row_slots, fill, slots_bytes, cu_stream);
    }
    if (e1 != cudaSuccess) return false;

    cudaError_t e2 = cudaSuccess;
    if (host_row_is_boundary != nullptr) {
        e2 = cudaMemcpyAsync(t.row_is_boundary, host_row_is_boundary, bnd_bytes, cudaMemcpyHostToDevice, cu_stream);
    } else {
        e2 = cudaMemsetAsync(t.row_is_boundary, 0, bnd_bytes, cu_stream);
    }
    return e2 == cudaSuccess;
}

void lowrank_adapter_set_slot_latched(int32_t slot, int32_t latched, void* stream) {
    std::shared_lock<std::shared_mutex> lk(g_brl_mu);
    if (!g_brl.loaded()) return;
    if (slot < 0 || slot >= static_cast<int32_t>(kBrlMaxSlots)) {
        beryl::log::error("beryl-cuda",
                          "lowrank_adapter_set_slot_latched: invalid slot %d (valid [0, %lld))",
                          (int) slot, (long long) kBrlMaxSlots);
        return;
    }
    const DevLowRank& t = g_dev[cur_device()];
    if (!t.loaded || t.gen != g_brl_gen || t.slot_latched == nullptr) return;
    const int32_t val = (latched != 0) ? 1 : 0;
    // Device-side 1-thread write is stream-ordered and safe even inside CUDA Graph capture.
    brl_set_slot_latched_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(t.slot_latched, slot, val);
}

void lowrank_adapter_apply_f32(float* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream) {
    apply_impl<Fp32ActCodec>(y, layer, half, T, n_embd, stream);
}

void lowrank_adapter_apply_bf16(uint16_t* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream) {
    apply_impl<Bf16ActCodec>(y, layer, half, T, n_embd, stream);
}

void lowrank_adapter_apply_f16(uint16_t* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream) {
    apply_impl<Fp16ActCodec>(y, layer, half, T, n_embd, stream);
}

}  // namespace beryl::cuda
