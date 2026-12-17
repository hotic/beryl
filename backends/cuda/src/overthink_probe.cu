// src/overthink_probe.cu - read-only multi-site overthink probe and soft </think> logit bias kernels.
#include "beryl/overthink_probe.hpp"
#include "beryl/pdl.hpp"
#include "beryl/log.hpp"
#include <beryl_common/bga_wire.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

namespace beryl::cuda {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kDevices = 64;

struct DevOverthink {
    float* vecs = nullptr;          // [n_probes * n_embd]
    float2* params = nullptr;       // [n_probes] = {mu, inv_sd} (device-resident for CUDA Graph invariance)
    float* scores = nullptr;        // [kBopMaxTokens]
    float* saved_logits = nullptr;  // [kBopMaxTokens] pre-bias exact scalars for 0-ULP restore
    int n_probes = 0;
    int64_t n_embd = 0;
};

OverthinkProbeState g_op;
DevOverthink g_dev[kDevices];
std::vector<float> g_vecs_host;
std::atomic<bool> g_ot_poisoned{false};
std::mutex g_ot_mu;
std::string g_file_path;
std::filesystem::file_time_type g_file_mtime{};
uintmax_t g_file_size = 0;
uint32_t g_file_gen = 0;
std::FILE* g_trace_fp = nullptr;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_dev(DevOverthink& t) {
    if (t.vecs) cudaFree(t.vecs);
    if (t.params) cudaFree(t.params);
    if (t.scores) cudaFree(t.scores);
    if (t.saved_logits) cudaFree(t.saved_logits);
    t = DevOverthink{};
}

std::vector<float2> pack_probe_params(const std::vector<OverthinkProbeSpec>& specs) {
    std::vector<float2> out(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        out[i] = make_float2(specs[i].mu, specs[i].inv_sd);
    }
    return out;
}

bool upload_here(std::string& err) {
    DevOverthink& t = g_dev[cur_device()];
    if (t.vecs != nullptr || t.params != nullptr) free_dev(t);
    const size_t v_bytes = g_vecs_host.size() * sizeof(float);
    const std::vector<float2> h_params = pack_probe_params(g_op.probes);
    const size_t p_bytes = h_params.size() * sizeof(float2);
    if (cudaMalloc(&t.vecs, v_bytes) != cudaSuccess ||
        cudaMalloc(&t.params, p_bytes) != cudaSuccess ||
        cudaMalloc(&t.scores, (size_t) kBopMaxTokens * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.saved_logits, (size_t) kBopMaxTokens * sizeof(float)) != cudaSuccess) {
        free_dev(t);
        err = "overthink probe: device allocation failed";
        return false;
    }
    if (cudaMemcpy(t.vecs, g_vecs_host.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(t.params, h_params.data(), p_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(t.scores, 0, (size_t) kBopMaxTokens * sizeof(float)) != cudaSuccess ||
        cudaMemset(t.saved_logits, 0, (size_t) kBopMaxTokens * sizeof(float)) != cudaSuccess) {
        free_dev(t);
        err = "overthink probe: H2D upload failed";
        return false;
    }
    t.n_probes = g_op.n_probes;
    t.n_embd = g_op.n_embd;
    return true;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void ot_reset_kernel(float* __restrict__ scores, int n_tokens) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t < n_tokens) scores[t] = 0.0f;
    pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads)
ot_accum_kernel(const float* __restrict__ bo, const float* __restrict__ w,
                const float2* __restrict__ d_param, float* __restrict__ scores,
                int n_embd) {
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
        const float tot = warp_sum(lane < kWarps ? sm[lane] : 0.0f);
        if (lane == 0) {
            const float2 pm = __ldg(d_param);
            scores[t] += (tot - pm.x) * pm.y;
        }
    }
    pdl_launch_dependents();
}

__global__ void ot_publish_kernel(const float* __restrict__ scores, float* __restrict__ dst, int n_tokens) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t < n_tokens) dst[t] = scores[t];
    pdl_launch_dependents();
}

__global__ void ot_add_bias_kernel(float* __restrict__ logits, float* __restrict__ saved,
                                   int n_tokens, int64_t n_vocab, int32_t target_id, OverthinkRowBias row_bias) {
    const int t = threadIdx.x;
    if (t < n_tokens) {
        const float b = row_bias.b[t];
        if (b != 0.0f) {
            const size_t idx = (size_t) t * (size_t) n_vocab + (size_t) target_id;
            const float orig = logits[idx];
            if (saved != nullptr) saved[t] = orig;
            logits[idx] = orig + b;
        }
    }
}

__global__ void ot_restore_bias_kernel(float* __restrict__ logits, const float* __restrict__ saved,
                                       int n_tokens, int64_t n_vocab, int32_t target_id, OverthinkRowBias row_bias) {
    const int t = threadIdx.x;
    if (t < n_tokens && saved != nullptr) {
        if (row_bias.b[t] != 0.0f) {
            logits[(size_t) t * (size_t) n_vocab + (size_t) target_id] = saved[t];
        }
    }
}

bool sanitize_cfg(OverthinkCfg& cfg) {
    if (!std::isfinite(cfg.ema_alpha) || !std::isfinite(cfg.thresh) || !std::isfinite(cfg.k_consec) ||
        !std::isfinite(cfg.min_think_toks) || !std::isfinite(cfg.bias_init) || !std::isfinite(cfg.bias_step) ||
        !std::isfinite(cfg.max_bias) || !std::isfinite(cfg.decay_rate)) {
        return false;
    }
    cfg.ema_alpha = std::clamp(cfg.ema_alpha, 0.01f, 1.0f);
    cfg.k_consec = std::clamp(cfg.k_consec, 1.0f, 1000000.0f);
    cfg.min_think_toks = std::clamp(cfg.min_think_toks, 0.0f, 10000000.0f);
    cfg.bias_init = std::clamp(cfg.bias_init, 0.0f, 1000.0f);
    cfg.bias_step = std::clamp(cfg.bias_step, 0.0f, 1000.0f);
    cfg.max_bias = std::clamp(cfg.max_bias, 0.0f, 1000.0f);
    cfg.decay_rate = std::clamp(cfg.decay_rate, 1.0f, 1000000.0f);
    return true;
}

void apply_cfg_env_override(OverthinkCfg& cfg) {
    const char* s = std::getenv("BERYL_OVERTHINK_CFG");
    if (s == nullptr || s[0] == 0) return;
    float v[8] = {cfg.ema_alpha, cfg.thresh, cfg.k_consec, cfg.min_think_toks,
                  cfg.bias_init, cfg.bias_step, cfg.max_bias, cfg.decay_rate};
    const char* p = s;
    for (int i = 0; i < 8 && *p != 0; ++i) {
        char* end = nullptr;
        const float val = std::strtof(p, &end);
        if (end != p && std::isfinite(val)) v[i] = val;
        while (*end == 44 || *end == 32) ++end;
        p = end;
    }
    cfg.ema_alpha = v[0];
    cfg.thresh = v[1];
    cfg.k_consec = v[2];
    cfg.min_think_toks = v[3];
    cfg.bias_init = v[4];
    cfg.bias_step = v[5];
    cfg.max_bias = v[6];
    cfg.decay_rate = v[7];
    (void) sanitize_cfg(cfg);
}

}  // namespace

const OverthinkProbeState& overthink_probe() { return g_op; }

OverthinkCfg overthink_probe_cfg() {
    std::lock_guard<std::mutex> lk(g_ot_mu);
    return g_op.cfg;
}

float overthink_step(OverthinkTracker& st, float score, const OverthinkCfg& cfg) {
    if (!std::isfinite(score)) return 0.0f;
    st.think_toks += 1;
    const float a = std::clamp(std::isfinite(cfg.ema_alpha) ? cfg.ema_alpha : 0.15f, 0.01f, 1.0f);
    st.ema = (st.think_toks == 1) ? score : (a * score + (1.0f - a) * st.ema);
    if (!std::isfinite(cfg.min_think_toks) || (float) st.think_toks < cfg.min_think_toks) return 0.0f;
    if (!std::isfinite(cfg.thresh) || !std::isfinite(cfg.max_bias)) return 0.0f;

    const int k_req = std::clamp((int) std::lround((double) std::clamp(cfg.k_consec, 1.0f, 1000000.0f)), 1, 1000000);
    const int dec = std::clamp((int) std::lround((double) std::clamp(cfg.decay_rate, 1.0f, 1000000.0f)), 1, 1000000);
    if (st.ema > cfg.thresh) {
        st.streak += 1;
        if (st.streak >= k_req) st.excess += 1;
    } else {
        st.streak = std::max(0, st.streak - dec);
        st.excess = std::max(0, st.excess - 1);
    }
    if (st.excess <= 0 || cfg.max_bias <= 0.0f) return 0.0f;
    const float bi = std::max(0.0f, std::isfinite(cfg.bias_init) ? cfg.bias_init : 0.0f);
    const float bs = std::max(0.0f, std::isfinite(cfg.bias_step) ? cfg.bias_step : 0.0f);
    return std::min(cfg.max_bias, bi + bs * (float) (st.excess - 1));
}

bool overthink_trace_enabled() {
    std::lock_guard<std::mutex> lk(g_ot_mu);
    return g_trace_fp != nullptr;
}

void overthink_trace_write(int64_t pos, float score, const OverthinkTracker& st, float bias, int32_t tok) {
    std::lock_guard<std::mutex> lk(g_ot_mu);
    if (g_trace_fp == nullptr) return;
    std::fprintf(g_trace_fp, "%lld %lld %.4f %.4f %d %d %.3f %d\n",
                 (long long) pos, (long long) st.think_toks, (double) score, (double) st.ema,
                 (int) st.streak, (int) st.excess, (double) bias, (int) tok);
    std::fflush(g_trace_fp);
}

bool overthink_probe_upload(const std::vector<OverthinkProbeSpec>& specs, const std::vector<float>& vecs,
                            int64_t n_layers, int64_t n_embd, const OverthinkCfg& cfg_in, std::string& err) {
    if (n_layers <= 0 || n_embd <= 0 || specs.empty() || (int) specs.size() > kBopMaxProbes) {
        err = "overthink probe: invalid dimensions";
        return false;
    }
    if (vecs.size() != specs.size() * (size_t) n_embd) {
        err = "overthink probe: vector buffer size mismatch";
        return false;
    }
    OverthinkCfg cfg = cfg_in;
    if (!sanitize_cfg(cfg)) {
        err = "overthink probe: non-finite controller configuration";
        return false;
    }
    for (int i = 0; i < (int) specs.size(); ++i) {
        const auto& sp = specs[(size_t) i];
        if (sp.layer < 0 || sp.layer >= n_layers || (sp.half != 0 && sp.half != 1) ||
            !std::isfinite(sp.mu) || !std::isfinite(sp.inv_sd)) {
            err = "overthink probe: invalid site or non-finite probe stats";
            return false;
        }
    }
    std::lock_guard<std::mutex> lk(g_ot_mu);
    g_ot_poisoned.store(false, std::memory_order_release);
    g_op.n_layers = n_layers;
    g_op.n_embd = n_embd;
    g_op.n_probes = (int) specs.size();
    g_op.cfg = cfg;
    g_op.probes = specs;
    g_op.site_probe.assign((size_t) (2 * n_layers), -1);
    for (int i = 0; i < g_op.n_probes; ++i) {
        const auto& sp = specs[(size_t) i];
        g_op.site_probe[(size_t) (2 * sp.layer + sp.half)] = i;
    }
    g_vecs_host = vecs;
    return upload_here(err);
}

bool overthink_probe_load_bytes(const uint8_t* raw, size_t raw_size, const std::string& source_label,
                                int64_t expected_layers, int64_t expected_embd, std::string& err) {
    if (raw == nullptr || raw_size < sizeof(uint32_t) * 8 + sizeof(OverthinkCfg)) {
        err = "overthink probe: short payload in " + source_label;
        return false;
    }
    uint32_t hdr[8] = {};
    std::memcpy(hdr, raw, sizeof(hdr));
    if (hdr[0] != kBopMagic || hdr[1] != 1u) { err = "overthink probe: bad magic/version"; return false; }
    const int64_t nl = (int64_t) hdr[2], ne = (int64_t) hdr[3];
    const int np = (int) hdr[4];
    if (nl <= 0 || ne <= 0 || np <= 0 || np > kBopMaxProbes) { err = "overthink probe: invalid header dims"; return false; }
    if ((expected_layers > 0 && nl != expected_layers) || (expected_embd > 0 && ne != expected_embd)) {
        err = "overthink probe: model geometry mismatch";
        return false;
    }
    OverthinkCfg cfg{};
    std::memcpy(&cfg, raw + sizeof(hdr), sizeof(OverthinkCfg));
    if (!sanitize_cfg(cfg)) {
        err = "overthink probe: non-finite cfg values";
        return false;
    }
    apply_cfg_env_override(cfg);
    size_t off = sizeof(hdr) + sizeof(OverthinkCfg);
    const size_t body_need = (size_t) np * (sizeof(OverthinkProbeSpec) + (size_t) ne * sizeof(float));
    if (raw_size - off < body_need) {
        err = "overthink probe: truncated probe body";
        return false;
    }
    std::vector<OverthinkProbeSpec> specs((size_t) np);
    std::vector<float> vecs((size_t) np * (size_t) ne);
    for (int i = 0; i < np; ++i) {
        std::memcpy(&specs[(size_t) i], raw + off, sizeof(OverthinkProbeSpec));
        off += sizeof(OverthinkProbeSpec);
        std::memcpy(vecs.data() + (size_t) i * (size_t) ne, raw + off, (size_t) ne * sizeof(float));
        off += (size_t) ne * sizeof(float);
    }
    if (!overthink_probe_upload(specs, vecs, nl, ne, cfg, err)) return false;
    {
        std::lock_guard<std::mutex> lk(g_ot_mu);
        const size_t hash_pos = source_label.find('#');
        g_file_path = (hash_pos == std::string::npos) ? source_label : source_label.substr(0, hash_pos);
        g_file_gen = hdr[5];
        std::error_code ec;
        if (!g_file_path.empty()) {
            g_file_mtime = std::filesystem::last_write_time(g_file_path, ec);
            g_file_size = std::filesystem::file_size(g_file_path, ec);
        }
        const char* hr = std::getenv("BERYL_OVERTHINK_HOT_RELOAD");
        g_op.hot_reload = hr != nullptr && hr[0] != 0 && std::strcmp(hr, "0") != 0;
        const char* tr = std::getenv("BERYL_OVERTHINK_TRACE");
        if (tr != nullptr && tr[0] != 0) {
            if (g_trace_fp != nullptr) std::fclose(g_trace_fp);
            g_trace_fp = std::fopen(tr, "w");
        }
    }
    beryl::log::info("beryl-cuda",
                      "overthink probe loaded: %s (%d probes, alpha=%.2f thresh=%.2f k=%g min_tok=%g bias=%.1f+%.2f/tok cap=%.1f, hot_reload=%d)",
                      source_label.c_str(), np, (double) cfg.ema_alpha, (double) cfg.thresh, (double) cfg.k_consec,
                      (double) cfg.min_think_toks, (double) cfg.bias_init, (double) cfg.bias_step,
                      (double) cfg.max_bias, g_op.hot_reload ? 1 : 0);
    return true;
}

bool overthink_probe_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                               std::string& err) {
    beryl::common::ResolvedBundleBytes bundle;
    if (!beryl::common::resolve_bundle_path(path, bundle, err,
                                            expected_layers > 0 ? static_cast<uint32_t>(expected_layers) : 0u,
                                            expected_embd > 0 ? static_cast<uint32_t>(expected_embd) : 0u)) {
        err = "overthink probe: " + err;
        return false;
    }
    if (!bundle.has_bop) {
        err = "overthink probe: no embedded BOP1 chunk found in " + path;
        return false;
    }
    return overthink_probe_load_bytes(bundle.bop_bytes.data(), bundle.bop_bytes.size(),
                                      bundle.bop_source, expected_layers, expected_embd, err);
}

bool overthink_probe_load_env(int64_t n_layers, int64_t n_embd, std::string& err) {
    const char* bga_env = std::getenv("BERYL_BGA_PATH");
    if (bga_env == nullptr || bga_env[0] == 0) return true;
    beryl::common::ResolvedBundleBytes bundle;
    if (!beryl::common::resolve_bundle_path(bga_env, bundle, err,
                                            n_layers > 0 ? static_cast<uint32_t>(n_layers) : 0u,
                                            n_embd > 0 ? static_cast<uint32_t>(n_embd) : 0u)) {
        return false;
    }
    if (!bundle.has_bop) return true;
    return overthink_probe_load_bytes(bundle.bop_bytes.data(), bundle.bop_bytes.size(),
                                      bundle.bop_source, n_layers, n_embd, err);
}

bool overthink_probe_replicate(std::string& err) {
    std::lock_guard<std::mutex> lk(g_ot_mu);
    if (!g_op.loaded()) return true;
    return upload_here(err);
}

void overthink_probe_maybe_reload_cfg() {
    if (!g_op.loaded() || !g_op.hot_reload) return;
    std::lock_guard<std::mutex> lk(g_ot_mu);
    if (g_file_path.empty()) return;
    std::error_code ec;
    const auto mt = std::filesystem::last_write_time(g_file_path, ec);
    if (ec) return;
    const auto sz = std::filesystem::file_size(g_file_path, ec);
    if (ec || (mt == g_file_mtime && sz == g_file_size)) return;
    beryl::common::ResolvedBundleBytes bundle;
    std::string rerr;
    if (!beryl::common::resolve_bundle_path(g_file_path, bundle, rerr,
                                            static_cast<uint32_t>(g_op.n_layers),
                                            static_cast<uint32_t>(g_op.n_embd)) ||
        bundle.has_brl || !bundle.has_bop ||
        bundle.bop_bytes.size() < sizeof(uint32_t) * 8 + sizeof(OverthinkCfg)) {
        return;
    }
    uint32_t hdr[8] = {};
    std::memcpy(hdr, bundle.bop_bytes.data(), sizeof(hdr));
    if (hdr[0] != kBopMagic || hdr[1] != 1u) return;
    if ((int64_t) hdr[2] != g_op.n_layers || (int64_t) hdr[3] != g_op.n_embd || (int) hdr[4] != g_op.n_probes) return;
    const int np = g_op.n_probes;
    const size_t ne = static_cast<size_t>(g_op.n_embd);
    const size_t body_need = static_cast<size_t>(np) * (sizeof(OverthinkProbeSpec) + ne * sizeof(float));
    size_t off = sizeof(hdr) + sizeof(OverthinkCfg);
    if (bundle.bop_bytes.size() - off < body_need) return;

    OverthinkCfg cfg{};
    std::memcpy(&cfg, bundle.bop_bytes.data() + sizeof(hdr), sizeof(OverthinkCfg));
    if (!sanitize_cfg(cfg)) return;
    apply_cfg_env_override(cfg);

    std::vector<OverthinkProbeSpec> specs(static_cast<size_t>(np));
    std::vector<float> vecs(static_cast<size_t>(np) * ne);
    for (int i = 0; i < np; ++i) {
        std::memcpy(&specs[static_cast<size_t>(i)], bundle.bop_bytes.data() + off, sizeof(OverthinkProbeSpec));
        off += sizeof(OverthinkProbeSpec);
        std::memcpy(vecs.data() + static_cast<size_t>(i) * ne, bundle.bop_bytes.data() + off, ne * sizeof(float));
        off += ne * sizeof(float);
        const auto& sp = specs[static_cast<size_t>(i)];
        if (sp.layer < 0 || sp.layer >= g_op.n_layers || (sp.half != 0 && sp.half != 1) ||
            !std::isfinite(sp.mu) || !std::isfinite(sp.inv_sd)) {
            return;
        }
        // Reject graph-topology site moves during in-place hot-reload; update mu/inv_sd & vecs only when sites match.
        if (sp.layer != g_op.probes[static_cast<size_t>(i)].layer ||
            sp.half != g_op.probes[static_cast<size_t>(i)].half) {
            return;
        }
    }
    for (float v : vecs) {
        if (!std::isfinite(v)) return;
    }

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) return;
    const size_t v_bytes = vecs.size() * sizeof(float);
    const std::vector<float2> h_params = pack_probe_params(specs);
    const size_t p_bytes = h_params.size() * sizeof(float2);
    bool touched_any_device = false;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].vecs == nullptr || g_dev[d].params == nullptr) continue;
        if (cudaSetDevice(d) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            if (touched_any_device) {
                g_ot_poisoned.store(true, std::memory_order_release);
            }
            cudaSetDevice(prev);
            return;
        }
        touched_any_device = true;
        if (cudaMemcpy(g_dev[d].vecs, vecs.data(), v_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(g_dev[d].params, h_params.data(), p_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            g_ot_poisoned.store(true, std::memory_order_release);
            cudaSetDevice(prev);
            return;
        }
    }
    cudaSetDevice(prev);

    g_op.cfg = cfg;
    g_op.probes = std::move(specs);
    g_vecs_host = std::move(vecs);
    g_file_mtime = mt;
    g_file_size = sz;
    g_file_gen = hdr[5];
}

inline void check_ot_not_poisoned() {
    if (g_ot_poisoned.load(std::memory_order_acquire)) {
        throw std::runtime_error("overthink_probe: poisoned after partial device reload failure");
    }
}

void overthink_probe_reset(int n_tokens, void* stream, float* d_scores) {
    check_ot_not_poisoned();
    if (!g_op.loaded() || n_tokens <= 0 || n_tokens > kBopMaxTokens) return;
    float* sc = d_scores != nullptr ? d_scores : g_dev[cur_device()].scores;
    if (sc == nullptr) return;
    launch_pdl(ot_reset_kernel, dim3(1), dim3((unsigned) n_tokens), 0, (cudaStream_t) stream, sc, n_tokens);
}

void overthink_probe_accum(const float* bo, int64_t layer, int half, int n_tokens, int64_t n_embd, void* stream, float* d_scores) {
    check_ot_not_poisoned();
    if (!g_op.covers(layer, half) || n_tokens <= 0 || n_tokens > kBopMaxTokens) return;
    const DevOverthink& t = g_dev[cur_device()];
    float* sc = d_scores != nullptr ? d_scores : t.scores;
    if (t.vecs == nullptr || t.params == nullptr || sc == nullptr) return;
    const int pi = g_op.site_probe[(size_t) (2 * layer + half)];
    const float* w = t.vecs + (size_t) pi * (size_t) n_embd;
    const float2* d_param = t.params + (size_t) pi;
    launch_pdl(ot_accum_kernel, dim3((unsigned) n_tokens), dim3(kThreads), 0, (cudaStream_t) stream,
               bo, w, d_param, sc, (int) n_embd);
}

void overthink_probe_publish(float* m_scores, int n_tokens, void* stream, const float* d_scores) {
    check_ot_not_poisoned();
    if (!g_op.loaded() || m_scores == nullptr || n_tokens <= 0 || n_tokens > kBopMaxTokens) return;
    const float* sc = d_scores != nullptr ? d_scores : g_dev[cur_device()].scores;
    if (sc == nullptr) return;
    launch_pdl(ot_publish_kernel, dim3(1), dim3((unsigned) n_tokens), 0, (cudaStream_t) stream,
               sc, m_scores, n_tokens);
}

void overthink_probe_add_bias(float* logits, int n_tokens, int64_t n_vocab, int32_t target_id,
                              const OverthinkRowBias& row_bias, void* stream, float* saved_logits) {
    check_ot_not_poisoned();
    if (logits == nullptr || n_tokens <= 0 || n_tokens > kBopMaxTokens || target_id < 0 || target_id >= n_vocab) return;
    float* dst = saved_logits != nullptr ? saved_logits : g_dev[cur_device()].saved_logits;
    ot_add_bias_kernel<<<1, (unsigned) n_tokens, 0, (cudaStream_t) stream>>>(logits, dst, n_tokens, n_vocab, target_id, row_bias);
}

void overthink_probe_restore_bias(float* logits, int n_tokens, int64_t n_vocab, int32_t target_id,
                                  const OverthinkRowBias& row_bias, void* stream, const float* saved_logits) {
    if (logits == nullptr || n_tokens <= 0 || n_tokens > kBopMaxTokens || target_id < 0 || target_id >= n_vocab) return;
    const float* src = saved_logits != nullptr ? saved_logits : g_dev[cur_device()].saved_logits;
    if (src == nullptr) return;
    ot_restore_bias_kernel<<<1, (unsigned) n_tokens, 0, (cudaStream_t) stream>>>(logits, src, n_tokens, n_vocab, target_id, row_bias);
}

void overthink_probe_reset_all() {
    std::lock_guard<std::mutex> lk(g_ot_mu);
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].vecs != nullptr || g_dev[d].saved_logits != nullptr) {
            if (cudaSetDevice(d) == cudaSuccess) free_dev(g_dev[d]);
        }
    }
    cudaSetDevice(prev);
    if (g_trace_fp != nullptr) { std::fclose(g_trace_fp); g_trace_fp = nullptr; }
    g_op = OverthinkProbeState{};
    g_ot_poisoned.store(false, std::memory_order_release);
    g_vecs_host.clear();
    g_file_path.clear();
    g_file_size = 0;
    g_file_gen = 0;
}

}  // namespace beryl::cuda
