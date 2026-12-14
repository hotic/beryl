// src/entropy_probe.cu - shallow entropy probe & dynamic Top-K router pruning kernels.
#include "beryl/entropy_probe.hpp"
#include "beryl/pdl.hpp"
#include "beryl/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace beryl::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kDevices = 64;

struct DevProbe {
    float* vecs = nullptr;             // [n_probes * n_embd]
    int32_t* tok_k = nullptr;          // [kBepMaxTokens]
    unsigned long long* stats = nullptr;  // [4]
    int n_probes = 0;
    int64_t n_embd = 0;
};

EntropyProbeState g_ep;
DevProbe g_dev[kDevices];
std::vector<float> g_vecs_host;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_dev(DevProbe& t) {
    if (t.vecs) cudaFree(t.vecs);
    if (t.tok_k) cudaFree(t.tok_k);
    if (t.stats) cudaFree(t.stats);
    t = DevProbe{};
}

bool upload_here(std::string& err) {
    DevProbe& t = g_dev[cur_device()];
    if (t.vecs != nullptr) free_dev(t);
    const size_t v_bytes = g_vecs_host.size() * sizeof(float);
    if (cudaMalloc(&t.vecs, v_bytes) != cudaSuccess ||
        cudaMalloc(&t.tok_k, (size_t) kBepMaxTokens * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&t.stats, 4 * sizeof(unsigned long long)) != cudaSuccess) {
        free_dev(t);
        err = "entropy probe: device allocation failed";
        return false;
    }
    if (cudaMemcpy(t.vecs, g_vecs_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(t.stats, 0, 4 * sizeof(unsigned long long)) != cudaSuccess) {
        free_dev(t);
        err = "entropy probe: H2D upload failed";
        return false;
    }
    t.n_probes = g_ep.n_probes;
    t.n_embd = g_ep.n_embd;
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void entropy_reset_kernel(int32_t* __restrict__ tok_k, int n_tokens, int full_k) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t < n_tokens) tok_k[t] = full_k;
    pdl_launch_dependents();
}

__global__ void entropy_copy_k_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int n_tokens) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t < n_tokens) dst[t] = src[t];
    pdl_launch_dependents();
}

// One CTA per token: dot(bo[t], w) <= thresh -> tok_k[t] = min(tok_k[t], k_low).
__global__ void __launch_bounds__(kThreads)
entropy_eval_kernel(const float* __restrict__ bo, const float* __restrict__ w, int32_t* __restrict__ tok_k,
                    int n_embd, int k_low, float thresh) {
    pdl_wait();
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* y = bo + (size_t) t * (size_t) n_embd;

    float acc = 0.0f;
    if ((n_embd & 3) == 0 && (((uintptr_t) y & 15u) == 0u) && (((uintptr_t) w & 15u) == 0u)) {
        const int n4 = n_embd >> 2;
        const float4* y4 = reinterpret_cast<const float4*>(y);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = tid; i < n4; i += kThreads) {
            const float4 a = y4[i];
            const float4 b = __ldg(w4 + i);
            acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
        }
    } else {
        for (int i = tid; i < n_embd; i += kThreads) acc = fmaf(y[i], __ldg(w + i), acc);
    }
    acc = warp_sum(acc);
    __shared__ float sm[kWarps];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
        if (lane == 0 && tot <= thresh) {
            const int cur = tok_k[t];
            if (k_low < cur) tok_k[t] = k_low;
        }
    }
    pdl_launch_dependents();
}

// One block, one thread per token (up to kBepMaxTokens): drops lowest-weight entries beyond k_eff and renormalizes.
// High-entropy tokens (k_eff >= k) are 0-ULP bitwise untouched.
__global__ void __launch_bounds__(kBepMaxTokens)
entropy_prune_topk_kernel(int32_t* __restrict__ ids, float* __restrict__ weights, const int32_t* __restrict__ tok_k,
                          int n_tokens, int k, unsigned long long* __restrict__ stats) {
    pdl_wait();
    const int t = threadIdx.x;
    unsigned long long local_pruned = 0;
    unsigned long long local_dropped = 0;
    if (t < n_tokens) {
        const int k_eff = tok_k[t];
        if (k_eff > 0 && k_eff < k) {
            int32_t* tid_ptr = ids + (size_t) t * (size_t) k;
            float* tw_ptr = weights + (size_t) t * (size_t) k;
            float wloc[16];
            int32_t idloc[16];
            float orig_sum = 0.0f;
            int valid_cnt = 0;
            for (int j = 0; j < k; ++j) {
                idloc[j] = tid_ptr[j];
                wloc[j] = (idloc[j] >= 0) ? tw_ptr[j] : 0.0f;
                if (idloc[j] >= 0) {
                    orig_sum += wloc[j];
                    ++valid_cnt;
                }
            }
            if (valid_cnt > k_eff) {
                float kept_sum = 0.0f;
                int dropped = 0;
                uint8_t keep[16] = {};
                for (int j = 0; j < k; ++j) {
                    if (idloc[j] < 0) continue;
                    int rank = 0;
                    for (int q = 0; q < k; ++q) {
                        if (idloc[q] < 0) continue;
                        if (wloc[q] > wloc[j] || (wloc[q] == wloc[j] && q < j)) ++rank;
                    }
                    if (rank < k_eff) {
                        keep[j] = 1;
                        kept_sum += wloc[j];
                    } else {
                        ++dropped;
                    }
                }
                if (dropped > 0 && kept_sum > 0.0f) {
                    const float scale = orig_sum / kept_sum;
                    for (int j = 0; j < k; ++j) {
                        if (keep[j]) {
                            tw_ptr[j] = wloc[j] * scale;
                        } else {
                            tid_ptr[j] = -1;
                            tw_ptr[j] = 0.0f;
                        }
                    }
                    local_pruned = 1;
                    local_dropped = (unsigned long long) dropped;
                }
            }
        }
    }
    if (stats != nullptr) {
        __shared__ unsigned long long s_pruned;
        __shared__ unsigned long long s_dropped;
        if (t == 0) { s_pruned = 0; s_dropped = 0; }
        __syncthreads();
        if (local_pruned) atomicAdd(&s_pruned, local_pruned);
        if (local_dropped) atomicAdd(&s_dropped, local_dropped);
        __syncthreads();
        if (t == 0) {
            atomicAdd(&stats[0], (unsigned long long) n_tokens);
            atomicAdd(&stats[1], s_pruned);
            atomicAdd(&stats[2], s_dropped);
            atomicAdd(&stats[3], (unsigned long long) n_tokens * (unsigned long long) k);
        }
    }
    pdl_launch_dependents();
}

}  // namespace

const EntropyProbeState& entropy_probe() { return g_ep; }

bool entropy_probe_upload(const std::vector<EntropyProbeSpec>& specs, const std::vector<float>& vecs,
                          int64_t n_layers, int64_t n_embd, std::string& err) {
    if (n_layers <= 0 || n_embd <= 0 || specs.empty() || (int) specs.size() > kBepMaxProbes) {
        err = "entropy probe: invalid upload dimensions";
        return false;
    }
    if (vecs.size() != specs.size() * (size_t) n_embd) {
        err = "entropy probe: vector buffer size mismatch";
        return false;
    }
    g_ep.n_layers = n_layers;
    g_ep.n_embd = n_embd;
    g_ep.n_probes = (int) specs.size();
    g_ep.probes = specs;
    g_ep.site_probe.assign((size_t) (2 * n_layers), -1);
    g_ep.first_prune_layer = (int) n_layers;
    for (int i = 0; i < g_ep.n_probes; ++i) {
        const auto& sp = specs[(size_t) i];
        if (sp.layer < 0 || sp.layer >= n_layers || (sp.half != 0 && sp.half != 1) || sp.k_low < 1 || !std::isfinite(sp.thresh)) {
            err = "entropy probe: invalid probe site or k_low";
            return false;
        }
        g_ep.site_probe[(size_t) (2 * sp.layer + sp.half)] = i;
        const int prune_from = (sp.half == 0) ? (int) sp.layer : (int) sp.layer + 1;
        g_ep.first_prune_layer = std::min(g_ep.first_prune_layer, prune_from);
    }
    g_vecs_host = vecs;
    return upload_here(err);
}

bool entropy_probe_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "entropy probe: cannot open " + path; return false; }
    uint32_t hdr[8] = {};
    if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) { err = "entropy probe: short header"; return false; }
    if (hdr[0] != kBepMagic || hdr[1] != 1u) { err = "entropy probe: bad magic/version"; return false; }
    const int64_t nl = (int64_t) hdr[2], ne = (int64_t) hdr[3];
    const int np = (int) hdr[4];
    if (nl <= 0 || ne <= 0 || np <= 0 || np > kBepMaxProbes) { err = "entropy probe: invalid header dims"; return false; }
    if ((expected_layers > 0 && nl != expected_layers) || (expected_embd > 0 && ne != expected_embd)) {
        err = "entropy probe: model geometry mismatch";
        return false;
    }
    std::vector<EntropyProbeSpec> specs((size_t) np);
    std::vector<float> vecs((size_t) np * (size_t) ne);
    for (int i = 0; i < np; ++i) {
        if (!in.read(reinterpret_cast<char*>(&specs[(size_t) i]), sizeof(EntropyProbeSpec)) ||
            !in.read(reinterpret_cast<char*>(vecs.data() + (size_t) i * (size_t) ne), (std::streamsize) (ne * sizeof(float)))) {
            err = "entropy probe: truncated probe body";
            return false;
        }
    }
    if (!entropy_probe_upload(specs, vecs, nl, ne, err)) return false;
    beryl::log::info("beryl-cuda", "entropy probe loaded: %s (%d probes, first_prune_layer=%d)",
                      path.c_str(), np, g_ep.first_prune_layer);
    return true;
}

bool entropy_probe_load_env(int64_t n_layers, int64_t n_embd, std::string& err) {
    const char* env = std::getenv("BERYL_ENTROPY_PROBE");
    if (env == nullptr || env[0] == '\0') return true;
    return entropy_probe_load_file(env, n_layers, n_embd, err);
}

bool entropy_probe_replicate(std::string& err) {
    if (!g_ep.loaded()) return true;
    return upload_here(err);
}

void entropy_probe_reset(int n_tokens, int full_k, void* stream, int32_t* d_tok_k) {
    if (!g_ep.loaded() || n_tokens <= 0 || n_tokens > kBepMaxTokens) return;
    int32_t* tk = d_tok_k != nullptr ? d_tok_k : g_dev[cur_device()].tok_k;
    if (tk == nullptr) return;
    launch_pdl(entropy_reset_kernel, dim3(1), dim3((unsigned) n_tokens), 0, (cudaStream_t) stream, tk, n_tokens, full_k);
}

void entropy_probe_publish_k(int32_t* m_tok_k, int n_tokens, void* stream, const int32_t* d_tok_k) {
    if (!g_ep.loaded() || m_tok_k == nullptr || n_tokens <= 0 || n_tokens > kBepMaxTokens) return;
    const int32_t* tk = d_tok_k != nullptr ? d_tok_k : g_dev[cur_device()].tok_k;
    if (tk == nullptr) return;
    launch_pdl(entropy_copy_k_kernel, dim3(1), dim3((unsigned) n_tokens), 0, (cudaStream_t) stream, m_tok_k, tk, n_tokens);
}

void entropy_probe_load_k(const int32_t* m_tok_k, int n_tokens, void* stream, int32_t* d_tok_k) {
    if (!g_ep.loaded() || m_tok_k == nullptr || n_tokens <= 0 || n_tokens > kBepMaxTokens) return;
    int32_t* tk = d_tok_k != nullptr ? d_tok_k : g_dev[cur_device()].tok_k;
    if (tk == nullptr) return;
    launch_pdl(entropy_copy_k_kernel, dim3(1), dim3((unsigned) n_tokens), 0, (cudaStream_t) stream, tk, m_tok_k, n_tokens);
}

void entropy_probe_eval(const float* bo, int64_t layer, int half, int n_tokens, int64_t n_embd, void* stream, int32_t* d_tok_k) {
    if (!g_ep.covers(layer, half) || n_tokens <= 0 || n_tokens > kBepMaxTokens) return;
    const DevProbe& t = g_dev[cur_device()];
    int32_t* tk = d_tok_k != nullptr ? d_tok_k : t.tok_k;
    if (t.vecs == nullptr || tk == nullptr) return;
    const int pi = g_ep.site_probe[(size_t) (2 * layer + half)];
    const auto& sp = g_ep.probes[(size_t) pi];
    const float* w = t.vecs + (size_t) pi * (size_t) n_embd;
    launch_pdl(entropy_eval_kernel, dim3((unsigned) n_tokens), dim3(kThreads), 0, (cudaStream_t) stream,
               bo, w, tk, (int) n_embd, (int) sp.k_low, sp.thresh);
}

void entropy_probe_prune_topk(int32_t* ids, float* weights, int n_tokens, int k, void* stream, const int32_t* d_tok_k) {
    if (!g_ep.loaded() || n_tokens <= 0 || n_tokens > kBepMaxTokens || k < 2 || k > 16) return;
    const DevProbe& t = g_dev[cur_device()];
    const int32_t* tk = d_tok_k != nullptr ? d_tok_k : t.tok_k;
    if (tk == nullptr) return;
    launch_pdl(entropy_prune_topk_kernel, dim3(1), dim3((unsigned) std::min(n_tokens, kBepMaxTokens)), 0,
               (cudaStream_t) stream, ids, weights, tk, n_tokens, k, t.stats);
}

bool entropy_probe_read_stats(unsigned long long out4[4]) {
    const DevProbe& t = g_dev[cur_device()];
    if (t.stats == nullptr) return false;
    return cudaMemcpy(out4, t.stats, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost) == cudaSuccess;
}

void entropy_probe_reset_all() {
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].vecs != nullptr) {
            if (cudaSetDevice(d) == cudaSuccess) free_dev(g_dev[d]);
        }
    }
    cudaSetDevice(prev);
    g_ep = EntropyProbeState{};
    g_vecs_host.clear();
}

}  // namespace beryl::cuda
