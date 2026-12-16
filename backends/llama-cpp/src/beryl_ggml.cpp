#include "beryl_llama/beryl_ggml.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_set>

#ifdef BERYL_LLAMA_ENABLE_CUDA
#include "beryl/gated_activation.hpp"
#include <cuda_runtime.h>
#endif

namespace beryl::llama {
namespace {

template <typename T>
bool read_pod(const std::vector<uint8_t>& raw, size_t& off, T& out) noexcept {
    if (off + sizeof(T) > raw.size()) return false;
    std::memcpy(&out, raw.data() + off, sizeof(T));
    off += sizeof(T);
    return true;
}

inline bool env_bool(const char* name, bool def = false) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

// IEEE-754 BF16 <-> FP32 conversions (round-to-nearest-even).
inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// IEEE-754 FP16 <-> FP32 conversions (round-to-nearest-even).
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            // Subnormal FP16 -> normalized FP32.
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky = mant & (round_bit - 1u);
        uint32_t out_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (out_m & 1u))) ++out_m;
        return static_cast<uint16_t>(sign | out_m);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t out_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_m & 1u))) {
        ++out_m;
        if (out_m == 0x0400u) {
            out_m = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | out_m);
}

inline bool stage_allowed(uint8_t tg, uint32_t mode, uint32_t stage_masks, uint32_t a) noexcept {
    if ((tg & kGateEnable) == 0u) return false;
    if ((mode & 2u) != 0u && (tg & kGateInThink) == 0u) return false;
    const uint32_t smask = (stage_masks >> (4u * a)) & 7u;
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

inline bool spherical_coeffs(float tot_r, float tot_y2, float raw_theta,
                             float& out_alpha, float& out_gamma) noexcept {
    if (!(std::fabs(raw_theta) > 1e-8f) || !(tot_y2 > 1e-24f)) return false;
    const float R = std::sqrt(tot_y2);
    const float s_perp = std::sqrt(std::max(tot_y2 - tot_r * tot_r, 0.0f));
    if (!(s_perp > 1e-6f * R)) return false;

    const float cos_phi = std::min(1.0f, std::max(-1.0f, tot_r / R));
    const float phi = std::acos(cos_phi);
    constexpr float kHalfPi = 1.5707963267948966f;
    constexpr float kPi = 3.1415926535897932f;
    float theta = std::min(kHalfPi, std::max(-kHalfPi, raw_theta));
    if (theta > 0.0f) {
        const float lim = std::max(0.0f, phi - 1e-4f);
        if (theta > lim) theta = lim;
    } else {
        const float lim = std::max(0.0f, kPi - phi - 1e-4f);
        if (-theta > lim) theta = -lim;
    }
    if (!(std::fabs(theta) > 1e-8f)) return false;
    const float sn = std::sin(theta);
    const float cs = std::cos(theta);
    out_alpha = cs - (tot_r / s_perp) * sn;
    out_gamma = (tot_y2 / s_perp) * sn;
    return true;
}

// Generic row-wise BGX3 steering core operating on a host FP32 copy of one token row.
// Returns true iff at least one axis modified `row_f`.
bool steer_row_f32(float* row_f, size_t row_idx, const SidecarTable& table, uint32_t site,
                   uint8_t tg, std::vector<float>& agg_accum) {
    if ((tg & kGateEnable) == 0u) return false;
    const uint32_t N = table.n_embd;
    const uint32_t A = table.n_axes;
    const bool has_det = table.has_det();
    const bool gate_relu = (table.flags & kBgaFlagGateRelu) != 0u;
    const bool use_agg = table.has_agg_gates && !table.agg_cfg.empty();
    const size_t base_idx = static_cast<size_t>(site) * A;
    bool modified = false;

    for (uint32_t a = 0u; a < A; ++a) {
        const uint32_t mode = (table.axis_modes >> (2u * a)) & 3u;
        if (!stage_allowed(tg, mode, table.stage_masks, a)) continue;

        const size_t idx = base_idx + a;
        const float* p4 = table.params4.data() + idx * 4u;
        const float w = p4[0];
        const float c_off = p4[1];
        const float flr = p4[2];
        const float thresh = p4[3];

        const uint32_t af = use_agg ? static_cast<uint32_t>(table.agg_cfg[idx * 4u + 0u]) : 0u;
        const bool is_tap = (af & kAggIsTap) != 0u;
        const bool req_cons = (af & kAggReqCons) != 0u;
        if (w == 0.0f && !is_tap) continue;

        float tot_d = 0.0f;
        if (has_det || is_tap) {
            const float* d_vec = (has_det ? table.det_v.data() : table.dir_v.data()) + idx * N;
            double acc_d = 0.0;
            for (uint32_t c = 0u; c < N; ++c) acc_d += static_cast<double>(row_f[c]) * d_vec[c];
            tot_d = static_cast<float>(acc_d);
        }

        if (use_agg) {
            const size_t acc_i = row_idx * A + a;
            float acc = 0.0f;
            if (is_tap) {
                const bool is_first = (af & kAggIsFirst) != 0u;
                const float prev = is_first ? 0.0f : agg_accum[acc_i];
                const float mu = table.agg_cfg[idx * 4u + 1u];
                const float inv_sd = table.agg_cfg[idx * 4u + 2u];
                const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f)
                                                    : ((tot_d - mu) * inv_sd);
                acc = prev + delta;
                agg_accum[acc_i] = acc;
            } else if (req_cons) {
                acc = agg_accum[acc_i];
            }
            if (w == 0.0f) continue;
            if (has_det && !(tot_d > thresh)) continue;
            if (req_cons && !(acc > table.agg_cfg[idx * 4u + 3u])) continue;
        } else {
            if (w == 0.0f) continue;
            if (has_det && !(tot_d > thresh)) continue;
        }

        const float* r_vec = table.dir_v.data() + idx * N;
        double acc_r = 0.0;
        double acc_y2 = 0.0;
        for (uint32_t c = 0u; c < N; ++c) {
            const double v = row_f[c];
            acc_r += v * r_vec[c];
            if ((mode & 1u) != 0u) acc_y2 += v * v;
        }
        const float tot_r = static_cast<float>(acc_r);

        if ((mode & 1u) != 0u) {
            const float tot_y2 = static_cast<float>(acc_y2);
            const float sig = has_det ? tot_d : tot_r;
            const float excess = gate_relu ? std::max(sig - c_off, flr) : (sig - c_off);
            const float raw_theta = w * excess;
            float alpha = 1.0f;
            float gamma = 0.0f;
            if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                for (uint32_t c = 0u; c < N; ++c) {
                    row_f[c] = std::fma(alpha, row_f[c], gamma * r_vec[c]);
                }
                modified = true;
            }
        } else {
            const float excess = gate_relu ? std::max(tot_r - c_off, flr) : (tot_r - c_off);
            const float coeff = w * excess;
            if (coeff != 0.0f) {
                for (uint32_t c = 0u; c < N; ++c) {
                    row_f[c] = std::fma(-coeff, r_vec[c], row_f[c]);
                }
                modified = true;
            }
        }
    }
    return modified;
}

// Parse "<prefix>-<nonneg_int>" strictly (e.g. "ffn_out-12" -> prefix="ffn_out", layer=12).
bool parse_layer_name(const char* name, std::string& prefix, uint32_t& layer) {
    if (!name || !name[0]) return false;
    const char* dash = std::strrchr(name, '-');
    if (!dash || dash == name || !dash[1]) return false;
    uint32_t val = 0u;
    for (const char* p = dash + 1; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        val = val * 10u + static_cast<uint32_t>(*p - '0');
    }
    prefix.assign(name, static_cast<size_t>(dash - name));
    layer = val;
    return true;
}

bool is_residual_stream_name(const char* name) {
    if (!name || !name[0]) return false;
    if (std::strcmp(name, "inp_embd") == 0 || std::strcmp(name, "embd") == 0 ||
        std::strcmp(name, "inp_scaled") == 0) return true;
    if (std::strncmp(name, "l_out-", 6) == 0) return true;
    if (std::strncmp(name, "ffn_inp-", 8) == 0) return true;
    if (std::strncmp(name, "sa_out-", 7) == 0) return true;
    if (std::strncmp(name, "attn_residual-", 14) == 0) return true;
    return false;
}

// Dynamic ggml C API function table resolved via dlsym(RTLD_DEFAULT, ...) so libberyl_ggml
// works seamlessly across both upstream llama.cpp and Ollama's libggml-base.so without link-time coupling.
struct GgmlDynApi {
    bool resolved = false;
    int (*graph_n_nodes)(struct ggml_cgraph*) = nullptr;
    struct ggml_tensor* (*graph_node)(struct ggml_cgraph*, int) = nullptr;
    const char* (*get_name)(const struct ggml_tensor*) = nullptr;
    void* (*get_data)(const struct ggml_tensor*) = nullptr;
    int64_t (*nelements)(const struct ggml_tensor*) = nullptr;
    int64_t (*nrows)(const struct ggml_tensor*) = nullptr;
    size_t (*nbytes)(const struct ggml_tensor*) = nullptr;
    bool (*is_contiguous)(const struct ggml_tensor*) = nullptr;
    bool (*buffer_is_host)(void*) = nullptr;
    const char* (*buffer_name)(void*) = nullptr;
    void (*tensor_get)(const struct ggml_tensor*, void*, size_t, size_t) = nullptr;
    void (*tensor_set)(struct ggml_tensor*, const void*, size_t, size_t) = nullptr;

    void ensure() {
        if (resolved) return;
        graph_n_nodes = reinterpret_cast<decltype(graph_n_nodes)>(dlsym(RTLD_DEFAULT, "ggml_graph_n_nodes"));
        graph_node = reinterpret_cast<decltype(graph_node)>(dlsym(RTLD_DEFAULT, "ggml_graph_node"));
        get_name = reinterpret_cast<decltype(get_name)>(dlsym(RTLD_DEFAULT, "ggml_get_name"));
        get_data = reinterpret_cast<decltype(get_data)>(dlsym(RTLD_DEFAULT, "ggml_get_data"));
        nelements = reinterpret_cast<decltype(nelements)>(dlsym(RTLD_DEFAULT, "ggml_nelements"));
        nrows = reinterpret_cast<decltype(nrows)>(dlsym(RTLD_DEFAULT, "ggml_nrows"));
        nbytes = reinterpret_cast<decltype(nbytes)>(dlsym(RTLD_DEFAULT, "ggml_nbytes"));
        is_contiguous = reinterpret_cast<decltype(is_contiguous)>(dlsym(RTLD_DEFAULT, "ggml_is_contiguous"));
        buffer_is_host = reinterpret_cast<decltype(buffer_is_host)>(dlsym(RTLD_DEFAULT, "ggml_backend_buffer_is_host"));
        buffer_name = reinterpret_cast<decltype(buffer_name)>(dlsym(RTLD_DEFAULT, "ggml_backend_buffer_name"));
        tensor_get = reinterpret_cast<decltype(tensor_get)>(dlsym(RTLD_DEFAULT, "ggml_backend_tensor_get"));
        tensor_set = reinterpret_cast<decltype(tensor_set)>(dlsym(RTLD_DEFAULT, "ggml_backend_tensor_set"));
        resolved = true;
    }
};

GgmlDynApi g_ggml;

struct LoadedEntry {
    SidecarTable table;
    std::filesystem::file_time_type mtime{};
    uintmax_t file_size = 0;
};

std::mutex g_rt_mu;
std::vector<LoadedEntry> g_entries;
std::atomic<bool> g_env_inited{false};
std::atomic<bool> g_enabled{true};
std::atomic<bool> g_in_think{false};
bool g_hot_reload = false;
bool g_trace = false;
bool g_force_cpu_fallback = false;

#ifdef BERYL_LLAMA_ENABLE_CUDA
std::mutex g_cuda_mu;
std::string g_cuda_loaded_path;
uint32_t g_cuda_loaded_gen = 0;
uint64_t g_cuda_dev_mask = 0;
uint8_t* g_cuda_tg_dev[64] = {};
size_t g_cuda_tg_cap[64] = {};

bool ensure_cuda_sidecar_on_device(const SidecarTable& table, int dev) {
    if (dev < 0 || dev >= 64) return false;
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (g_cuda_loaded_path != table.path || g_cuda_loaded_gen != table.gen ||
        !beryl::cuda::gated_ablation().loaded()) {
        std::string err;
        if (!beryl::cuda::gated_ablation_upload(table.params4, table.dir_v, table.det_v,
                                                table.n_layers, table.n_embd, table.flags,
                                                /*hot_reload=*/false, err, table.n_axes,
                                                table.axis_modes, table.stage_masks, table.agg_cfg)) {
            std::fprintf(stderr, "[beryl-llama] CUDA upload failed: %s\n", err.c_str());
            return false;
        }
        g_cuda_loaded_path = table.path;
        g_cuda_loaded_gen = table.gen;
        g_cuda_dev_mask = (1ull << dev);
        return true;
    }
    if ((g_cuda_dev_mask & (1ull << dev)) == 0ull) {
        std::string err;
        if (!beryl::cuda::gated_ablation_replicate(err)) {
            std::fprintf(stderr, "[beryl-llama] CUDA replicate to dev %d failed: %s\n", dev, err.c_str());
            return false;
        }
        g_cuda_dev_mask |= (1ull << dev);
    }
    return true;
}

const uint8_t* upload_cuda_token_gate(int dev, const std::vector<uint8_t>& tg) {
    if (tg.empty() || dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (g_cuda_tg_cap[dev] < tg.size()) {
        if (g_cuda_tg_dev[dev]) cudaFree(g_cuda_tg_dev[dev]);
        g_cuda_tg_dev[dev] = nullptr;
        g_cuda_tg_cap[dev] = 0;
        const size_t alloc_n = std::max<size_t>(tg.size(), 1024u);
        if (cudaMalloc(&g_cuda_tg_dev[dev], alloc_n) != cudaSuccess) return nullptr;
        g_cuda_tg_cap[dev] = alloc_n;
    }
    if (cudaMemcpy(g_cuda_tg_dev[dev], tg.data(), tg.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        return nullptr;
    }
    return g_cuda_tg_dev[dev];
}
#endif

std::vector<std::string> parse_env_sidecar_paths() {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& p) {
        if (p.empty()) return;
        if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
    };
    if (const char* single = std::getenv("BERYL_BGA_PATH"); single && single[0]) {
        push_unique(single);
    }
    if (const char* raw_map = std::getenv("BERYL_BGA_MAP"); raw_map && raw_map[0]) {
        std::string s(raw_map);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            if (comma == std::string::npos) comma = s.size();
            std::string entry = s.substr(pos, comma - pos);
            pos = comma + 1;
            const size_t eq = entry.find('=');
            if (eq != std::string::npos) entry = entry.substr(eq + 1);
            while (!entry.empty() && (entry.front() == ' ' || entry.front() == '\t')) entry.erase(entry.begin());
            while (!entry.empty() && (entry.back() == ' ' || entry.back() == '\t')) entry.pop_back();
            push_unique(entry);
        }
    }
    return out;
}

} // namespace

bool load_bga_file(const std::string& path, SidecarTable& out, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "failed to open BGA sidecar: " + path;
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < 32) {
        err = "BGA file too small (< 32 bytes): " + path;
        return false;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(raw.data()), fsize)) {
        err = "failed to read BGA sidecar: " + path;
        return false;
    }

    uint32_t hdr[8]{};
    std::memcpy(hdr, raw.data(), sizeof(hdr));
    const uint32_t magic = hdr[0];
    const uint32_t ver = hdr[1];
    const uint32_t n_layers = hdr[2];
    const uint32_t n_embd = hdr[3];
    const uint32_t flags = hdr[4];
    const uint32_t gen = hdr[5];
    const uint32_t n_axes = (ver == 1u) ? 1u : hdr[6];
    const uint32_t axis_modes = (ver >= 3u) ? (hdr[7] & 0xFFFFu) : 0u;

    if (magic != kBgaMagicV1 && magic != kBgaMagicV2 && magic != kBgaMagicV3) {
        err = "invalid BGA magic in " + path;
        return false;
    }
    if (ver < 1u || ver > 3u) {
        err = "unsupported BGA version " + std::to_string(ver);
        return false;
    }
    const uint32_t max_axes = (ver == 1u) ? 1u : (ver == 2u ? 4u : kBgaMaxAxes);
    if (n_layers == 0u || n_embd == 0u || n_axes == 0u || n_axes > max_axes) {
        err = "invalid BGA geometry in " + path;
        return false;
    }

    const uint64_t n_sites = uint64_t{2u} * n_layers;
    const bool has_det = (flags & kBgaFlagHasDet) != 0u;
    const uint64_t p4_elems = n_sites * n_axes * 4u;
    const uint64_t vec_elems = n_sites * n_axes * n_embd;
    const uint64_t core_bytes = 32u + (p4_elems + vec_elems * (has_det ? 2u : 1u)) * sizeof(float);
    if (static_cast<uint64_t>(fsize) < core_bytes) {
        err = "truncated BGA payload in " + path;
        return false;
    }

    SidecarTable t;
    t.path = path;
    t.version = ver;
    t.n_layers = n_layers;
    t.n_embd = n_embd;
    t.n_axes = n_axes;
    t.flags = flags;
    t.gen = gen;
    t.axis_modes = axis_modes;
    t.stage_masks = kStageMasksAll;

    t.params4.resize(static_cast<size_t>(p4_elems));
    t.dir_v.resize(static_cast<size_t>(vec_elems));
    size_t off = 32u;
    std::memcpy(t.params4.data(), raw.data() + off, static_cast<size_t>(p4_elems * sizeof(float)));
    off += static_cast<size_t>(p4_elems * sizeof(float));
    std::memcpy(t.dir_v.data(), raw.data() + off, static_cast<size_t>(vec_elems * sizeof(float)));
    off += static_cast<size_t>(vec_elems * sizeof(float));
    if (has_det) {
        t.det_v.resize(static_cast<size_t>(vec_elems));
        std::memcpy(t.det_v.data(), raw.data() + off, static_cast<size_t>(vec_elems * sizeof(float)));
        off += static_cast<size_t>(vec_elems * sizeof(float));
    }

    if (ver >= 3u && (flags & kBgaFlagHasExt) != 0u && off < raw.size()) {
        uint32_t ext_magic = 0u, ext_ver = 0u;
        if (!read_pod(raw, off, ext_magic) || !read_pod(raw, off, ext_ver) ||
            ext_magic != kBgaExtMagicV3 || ext_ver != kBgaExtVersion) {
            err = "invalid BGX3 extension header in " + path;
            return false;
        }
        if (off + 8u > raw.size()) {
            err = "truncated BGX3 stage masks in " + path;
            return false;
        }
        uint32_t packed = 0u;
        for (uint32_t a = 0u; a < kBgaMaxAxes; ++a) {
            const uint32_t m = (a < n_axes) ? (static_cast<uint32_t>(raw[off + a]) & 7u) : kStageAll;
            packed |= (m << (4u * a));
        }
        off += 8u;
        t.stage_masks = packed;

        uint32_t n_agg = 0u;
        if (!read_pod(raw, off, n_agg) || n_agg > n_axes) {
            err = "invalid BGX3 n_agg_gates in " + path;
            return false;
        }
        if (n_agg > 0u) {
            t.has_agg_gates = true;
            t.agg_cfg.assign(static_cast<size_t>(p4_elems), 0.0f);
            for (uint32_t g = 0u; g < n_agg; ++g) {
                uint32_t axis_id = 0u, n_taps = 0u, k_consec = 0u, decay = 0u;
                float ema_alpha = 0.0f, agg_thresh = 0.0f;
                if (!read_pod(raw, off, axis_id) || !read_pod(raw, off, n_taps) ||
                    !read_pod(raw, off, ema_alpha) || !read_pod(raw, off, agg_thresh) ||
                    !read_pod(raw, off, k_consec) || !read_pod(raw, off, decay) ||
                    axis_id >= n_axes || n_taps == 0u) {
                    err = "malformed BGX3 AggGateSpec in " + path;
                    return false;
                }
                std::vector<uint32_t> taps(n_taps);
                std::vector<float> mus(n_taps), inv_sds(n_taps);
                const size_t tb = static_cast<size_t>(n_taps) * sizeof(uint32_t);
                const size_t fb = static_cast<size_t>(n_taps) * sizeof(float);
                if (off + tb + 2u * fb > raw.size()) {
                    err = "truncated BGX3 tap arrays in " + path;
                    return false;
                }
                std::memcpy(taps.data(), raw.data() + off, tb); off += tb;
                std::memcpy(mus.data(), raw.data() + off, fb); off += fb;
                std::memcpy(inv_sds.data(), raw.data() + off, fb); off += fb;

                uint32_t first_tap = static_cast<uint32_t>(n_sites);
                for (uint32_t s : taps) {
                    if (s >= n_sites) {
                        err = "BGX3 tap site out of range in " + path;
                        return false;
                    }
                    first_tap = std::min(first_tap, s);
                }
                for (uint32_t i = 0u; i < n_taps; ++i) {
                    const uint32_t s = taps[i];
                    const size_t base = (static_cast<size_t>(s) * n_axes + axis_id) * 4u;
                    const uint32_t f = kAggIsTap | (s == first_tap ? kAggIsFirst : 0u);
                    t.agg_cfg[base + 0u] = static_cast<float>(f);
                    t.agg_cfg[base + 1u] = mus[i];
                    t.agg_cfg[base + 2u] = inv_sds[i];
                }
                for (uint32_t s = first_tap; s < n_sites; ++s) {
                    const size_t base = (static_cast<size_t>(s) * n_axes + axis_id) * 4u;
                    const uint32_t f_prev = static_cast<uint32_t>(t.agg_cfg[base + 0u]);
                    t.agg_cfg[base + 0u] = static_cast<float>(f_prev | kAggReqCons);
                    t.agg_cfg[base + 3u] = agg_thresh;
                }
            }
        }
    }

    t.active_site.assign(static_cast<size_t>(n_sites), 0u);
    for (uint32_t s = 0u; s < n_sites; ++s) {
        for (uint32_t a = 0u; a < n_axes; ++a) {
            const size_t base = (static_cast<size_t>(s) * n_axes + a) * 4u;
            const bool w_act = t.params4[base] != 0.0f;
            const bool tap_act = t.has_agg_gates &&
                ((static_cast<uint32_t>(t.agg_cfg[base]) & kAggIsTap) != 0u);
            if (w_act || tap_act) {
                t.active_site[s] = 1u;
                break;
            }
        }
    }

    out = std::move(t);
    return true;
}

void build_default_token_gate(size_t rows, bool in_think, std::vector<uint8_t>& out) {
    out.resize(rows);
    if (rows == 0u) return;
    const uint8_t dec_flag = kGateEnable | (in_think ? kGateInThink : kGateInAnswer);
    if (rows == 1u) {
        out[0] = dec_flag;
        return;
    }
    const uint8_t pf_flag = kGateEnable | kGateInPrefill;
    std::fill(out.begin(), out.end() - 1, pf_flag);
    out.back() = dec_flag;
}

size_t apply_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    std::vector<float> tmp(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        float* row_ptr = y + r * N;
        std::memcpy(tmp.data(), row_ptr, N * sizeof(float));
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            std::memcpy(row_ptr, tmp.data(), N * sizeof(float));
            ++modified;
        }
    }
    return modified;
}

size_t apply_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    std::vector<float> tmp(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) tmp[c] = f16_to_f32(row_ptr[c]);
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            for (uint32_t c = 0u; c < N; ++c) row_ptr[c] = f32_to_f16(tmp[c]);
            ++modified;
        }
    }
    return modified;
}

size_t apply_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                       const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    std::vector<float> tmp(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) tmp[c] = bf16_to_f32(row_ptr[c]);
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            for (uint32_t c = 0u; c < N; ++c) row_ptr[c] = f32_to_bf16(tmp[c]);
            ++modified;
        }
    }
    return modified;
}

ResolvedGraphPlan resolve_graph_nodes(const void* const* nodes, int n_nodes, TensorNameFn get_name_fn,
                                      uint32_t expected_layers, uint32_t expected_embd) {
    ResolvedGraphPlan plan;
    if (!nodes || n_nodes <= 0 || !get_name_fn) return plan;

    uint32_t max_layer = 0u;
    bool saw_layer = false;
    uint32_t embd = expected_embd;

    std::unordered_map<uint32_t, const GgmlTensorView*> ffn_inp_nodes;
    std::unordered_map<uint32_t, const GgmlTensorView*> l_out_nodes;
    std::unordered_set<uint32_t> mapped_sites;
    std::unordered_set<const void*> residual_ptrs;

    // Pass 1: discover explicit site names, residual markers, and model geometry (L, N).
    std::string prefix;
    for (int i = 0; i < n_nodes; ++i) {
        const auto* tv = static_cast<const GgmlTensorView*>(nodes[i]);
        if (!tv) continue;
        const char* name = get_name_fn(tv);
        if (!name || !name[0]) continue;

        if (std::strcmp(name, "inp_embd") == 0 || std::strcmp(name, "embd") == 0) {
            residual_ptrs.insert(tv);
            if (embd == 0u && tv->ne[0] > 0) embd = static_cast<uint32_t>(tv->ne[0]);
            continue;
        }

        uint32_t il = 0u;
        if (!parse_layer_name(name, prefix, il)) continue;

        const bool is_layer_node =
            (prefix == "l_out" || prefix == "ffn_inp" || prefix == "sa_out" ||
             prefix == "ffn_out" || prefix == "ffn_moe_out" || prefix == "attn_out" ||
             prefix == "attn_output" || prefix == "attn_post_norm" ||
             prefix == "linear_attn_out" || prefix == "ssm_out" || prefix == "attn_norm" ||
             prefix == "ffn_norm");
        if (!is_layer_node) continue;

        saw_layer = true;
        max_layer = std::max(max_layer, il);
        if (embd == 0u && tv->ne[0] > 0) embd = static_cast<uint32_t>(tv->ne[0]);

        if (prefix == "ffn_inp" || prefix == "sa_out") {
            ffn_inp_nodes[il] = tv;
            residual_ptrs.insert(tv);
        } else if (prefix == "l_out") {
            l_out_nodes[il] = tv;
            residual_ptrs.insert(tv);
        } else if (prefix == "attn_out" || prefix == "attn_output" ||
                   prefix == "attn_post_norm" || prefix == "linear_attn_out" ||
                   prefix == "ssm_out") {
            if (expected_embd == 0u || static_cast<uint32_t>(tv->ne[0]) == expected_embd) {
                const uint32_t site = 2u * il;
                if (mapped_sites.insert(site).second) {
                    plan.tensor_to_site[tv] = site;
                }
            }
        } else if (prefix == "ffn_out" || prefix == "ffn_moe_out") {
            if (expected_embd == 0u || static_cast<uint32_t>(tv->ne[0]) == expected_embd) {
                const uint32_t site = 2u * il + 1u;
                if (mapped_sites.insert(site).second) {
                    plan.tensor_to_site[tv] = site;
                }
            }
        }
    }

    plan.inferred_layers = expected_layers ? expected_layers : (saw_layer ? (max_layer + 1u) : 0u);
    plan.inferred_embd = embd;

    // Pass 2: topology fallback for models that omit explicit cb("attn_out") / cb("ffn_out")
    // (e.g. Qwen3, Qwen3-MoE, Gemma3 where build_attn returns directly into ggml_add(cur, inpSA) -> ffn_inp-il).
    auto pick_branch_operand = [&](const GgmlTensorView* add_node) -> const GgmlTensorView* {
        if (!add_node) return nullptr;
        const GgmlTensorView* s0 = add_node->src[0];
        const GgmlTensorView* s1 = add_node->src[1];
        if (!s0 || !s1) return nullptr;
        if (embd > 0u && (static_cast<uint32_t>(s0->ne[0]) != embd || static_cast<uint32_t>(s1->ne[0]) != embd)) {
            return nullptr;
        }
        auto is_res = [&](const GgmlTensorView* cand) {
            if (residual_ptrs.count(cand) > 0u) return true;
            if (is_residual_stream_name(get_name_fn(cand))) return true;
            // Final-layer get_rows(inpSA, inp_out_ids) has residual stream as src[0].
            if (cand->src[0] && (residual_ptrs.count(cand->src[0]) > 0u ||
                                 is_residual_stream_name(get_name_fn(cand->src[0])))) {
                return true;
            }
            return false;
        };
        const bool r0 = is_res(s0);
        const bool r1 = is_res(s1);
        if (r1 && !r0) return s0;
        if (r0 && !r1) return s1;
        // Standard llama.cpp convention: ggml_add(ctx0, cur, inpSA) puts branch in src[0].
        return s0;
    };

    for (const auto& [il, add_node] : ffn_inp_nodes) {
        const uint32_t site = 2u * il;
        if (mapped_sites.count(site) > 0u) continue;
        if (const GgmlTensorView* branch = pick_branch_operand(add_node)) {
            if (plan.tensor_to_site.count(branch) == 0u) {
                plan.tensor_to_site[branch] = site;
                mapped_sites.insert(site);
            }
        }
    }

    for (const auto& [il, out_node] : l_out_nodes) {
        const uint32_t site = 2u * il + 1u;
        if (mapped_sites.count(site) > 0u) continue;
        if (const GgmlTensorView* branch = pick_branch_operand(out_node)) {
            if (plan.tensor_to_site.count(branch) == 0u) {
                plan.tensor_to_site[branch] = site;
                mapped_sites.insert(site);
            }
        }
    }

    return plan;
}

RuntimeEngine& RuntimeEngine::instance() {
    static RuntimeEngine inst;
    return inst;
}

void RuntimeEngine::init_from_env() {
    if (g_env_inited.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    if (g_env_inited.load(std::memory_order_relaxed)) return;

    g_hot_reload = env_bool("BERYL_BGA_HOT_RELOAD", false);
    g_trace = env_bool("BERYL_TRACE", false);
    g_force_cpu_fallback = env_bool("BERYL_LLAMA_FORCE_CPU_FALLBACK", false);
    if (const char* en = std::getenv("BERYL_DEFAULT_GATE"); en && en[0]) {
        g_enabled.store(env_bool("BERYL_DEFAULT_GATE", true), std::memory_order_release);
    }

    const auto paths = parse_env_sidecar_paths();
    for (const auto& p : paths) {
        LoadedEntry e;
        std::string err;
        if (load_bga_file(p, e.table, err)) {
            std::error_code ec;
            e.mtime = std::filesystem::last_write_time(p, ec);
            e.file_size = std::filesystem::file_size(p, ec);
            std::fprintf(stderr,
                         "[beryl-llama] loaded v%u sidecar %s (%uL x %uD, %u axes, bgx3_agg=%d)\n",
                         e.table.version, p.c_str(), e.table.n_layers, e.table.n_embd,
                         e.table.n_axes, e.table.has_agg_gates ? 1 : 0);
            g_entries.push_back(std::move(e));
        } else {
            std::fprintf(stderr, "[beryl-llama] warning: %s\n", err.c_str());
        }
    }
    g_env_inited.store(true, std::memory_order_release);
}

bool RuntimeEngine::load_single_file(const std::string& path, std::string& err) {
    LoadedEntry e;
    if (!load_bga_file(path, e.table, err)) return false;
    std::error_code ec;
    e.mtime = std::filesystem::last_write_time(path, ec);
    e.file_size = std::filesystem::file_size(path, ec);
    std::lock_guard<std::mutex> lk(g_rt_mu);
    // Replace any existing sidecar with the same geometry, else append.
    for (auto& existing : g_entries) {
        if (existing.table.n_layers == e.table.n_layers && existing.table.n_embd == e.table.n_embd) {
            existing = std::move(e);
            g_env_inited.store(true, std::memory_order_release);
            return true;
        }
    }
    g_entries.push_back(std::move(e));
    g_env_inited.store(true, std::memory_order_release);
    return true;
}

void RuntimeEngine::clear() {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    g_entries.clear();
    g_env_inited.store(false, std::memory_order_release);
}

bool RuntimeEngine::has_any_sidecar() const noexcept {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    return !g_entries.empty();
}

bool RuntimeEngine::enabled() const noexcept { return g_enabled.load(std::memory_order_acquire); }
void RuntimeEngine::set_enabled(bool on) noexcept { g_enabled.store(on, std::memory_order_release); }
void RuntimeEngine::set_in_think(bool on) noexcept { g_in_think.store(on, std::memory_order_release); }

void RuntimeEngine::maybe_reload() {
    if (!g_hot_reload) return;
    std::lock_guard<std::mutex> lk(g_rt_mu);
    for (auto& e : g_entries) {
        std::error_code ec;
        const auto mt = std::filesystem::last_write_time(e.table.path, ec);
        if (ec) continue;
        const auto sz = std::filesystem::file_size(e.table.path, ec);
        if (ec || (mt == e.mtime && sz == e.file_size)) continue;
        SidecarTable fresh;
        std::string err;
        if (load_bga_file(e.table.path, fresh, err)) {
            if (fresh.n_layers == e.table.n_layers && fresh.n_embd == e.table.n_embd) {
                fresh.gen = e.table.gen + 1u;
                e.table = std::move(fresh);
                e.mtime = mt;
                e.file_size = sz;
                std::fprintf(stderr, "[beryl-llama] hot-reloaded %s (gen=%u)\n",
                             e.table.path.c_str(), e.table.gen);
            }
        }
    }
}

const SidecarTable* RuntimeEngine::match_sidecar(uint32_t n_layers, uint32_t n_embd) const noexcept {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    for (const auto& e : g_entries) {
        if (e.table.n_layers == n_layers && e.table.n_embd == n_embd) return &e.table;
    }
    return nullptr;
}

bool RuntimeEngine::prepare_graph_eval(struct ggml_cgraph* graph, ActiveEvalState& state) {
    state.sidecar = nullptr;
    state.active_tensors.clear();
    state.agg_accum.clear();
    state.sites_applied = 0;
    state.cuda_applied = 0;
    state.rows_modified = 0;

    if (!graph || !enabled()) return false;
    init_from_env();
    if (!has_any_sidecar()) return false;
    maybe_reload();

    g_ggml.ensure();
    if (!g_ggml.graph_n_nodes || !g_ggml.graph_node || !g_ggml.get_name) return false;

    const int n_nodes = g_ggml.graph_n_nodes(graph);
    if (n_nodes <= 0) return false;

    std::vector<const void*> nodes(static_cast<size_t>(n_nodes));
    for (int i = 0; i < n_nodes; ++i) nodes[static_cast<size_t>(i)] = g_ggml.graph_node(graph, i);

    auto name_trampoline = [](const void* ptr) -> const char* {
        return g_ggml.get_name(static_cast<const struct ggml_tensor*>(ptr));
    };

    const ResolvedGraphPlan plan = resolve_graph_nodes(nodes.data(), n_nodes, name_trampoline);
    if (plan.inferred_layers == 0u || plan.inferred_embd == 0u) return false;

    const SidecarTable* sc = match_sidecar(plan.inferred_layers, plan.inferred_embd);
    if (!sc) return false;

    for (const auto& [ptr, site] : plan.tensor_to_site) {
        if (sc->site_active(site)) {
            state.active_tensors[ptr] = site;
        }
    }
    if (state.active_tensors.empty()) return false;

    state.sidecar = sc;
    state.in_think = g_in_think.load(std::memory_order_acquire);
    state.trace = g_trace;
    return true;
}

bool RuntimeEngine::apply_tensor_inplace(struct ggml_tensor* t, uint32_t site, ActiveEvalState& state) {
    const SidecarTable* sc = state.sidecar;
    if (!sc || !t) return true;
    const auto* tv = reinterpret_cast<const GgmlTensorView*>(t);
    if (static_cast<uint32_t>(tv->ne[0]) != sc->n_embd) return true;

    const int64_t total_elems = g_ggml.nelements ? g_ggml.nelements(t) : (tv->ne[0] * tv->ne[1]);
    if (total_elems <= 0 || (total_elems % sc->n_embd) != 0) return true;
    const size_t rows = static_cast<size_t>(total_elems / sc->n_embd);
    if (rows == 0u) return true;

    if (g_ggml.is_contiguous && !g_ggml.is_contiguous(t)) return true;

    build_default_token_gate(rows, state.in_think, state.token_gate);
    void* data = g_ggml.get_data ? g_ggml.get_data(t) : nullptr;
    const bool is_host = (!tv->buffer) || (g_ggml.buffer_is_host && g_ggml.buffer_is_host(tv->buffer));
    const char* buf_name = (tv->buffer && g_ggml.buffer_name) ? g_ggml.buffer_name(tv->buffer) : "CPU";

#ifdef BERYL_LLAMA_ENABLE_CUDA
    if (!g_force_cpu_fallback && !is_host && data && buf_name && std::strstr(buf_name, "CUDA") != nullptr &&
        (tv->type == kGgmlTypeF32 || tv->type == kGgmlTypeBF16)) {
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, data) == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
            if (ensure_cuda_sidecar_on_device(*sc, attr.device)) {
                const bool need_tg = (sc->stage_masks != kStageMasksAll) || ((sc->axis_modes & 0xAAAAu) != 0u);
                const uint8_t* d_tg = need_tg ? upload_cuda_token_gate(attr.device, state.token_gate) : nullptr;
                const int64_t layer = static_cast<int64_t>(site / 2u);
                const int half = static_cast<int>(site & 1u);
                if (tv->type == kGgmlTypeF32) {
                    beryl::cuda::gated_ablation_bo(static_cast<float*>(data), layer, half,
                                                   static_cast<int64_t>(rows), sc->n_embd, nullptr, d_tg);
                } else {
                    beryl::cuda::gated_ablation_bo_bf16(static_cast<uint16_t*>(data), layer, half,
                                                        static_cast<int64_t>(rows), sc->n_embd, nullptr, d_tg);
                }
                cudaStreamSynchronize(nullptr);
                ++state.sites_applied;
                ++state.cuda_applied;
                return true;
            }
        }
    }
#endif

    // Host zero-copy in-place path (CPU tensors or unified memory host buffers).
    if (is_host && data) {
        size_t mod = 0u;
        if (tv->type == kGgmlTypeF32) {
            mod = apply_site_f32(static_cast<float*>(data), rows, *sc, site, state.token_gate.data(),
                                 state.agg_accum);
        } else if (tv->type == kGgmlTypeF16) {
            mod = apply_site_f16(static_cast<uint16_t*>(data), rows, *sc, site, state.token_gate.data(),
                                 state.agg_accum);
        } else if (tv->type == kGgmlTypeBF16) {
            mod = apply_site_bf16(static_cast<uint16_t*>(data), rows, *sc, site, state.token_gate.data(),
                                  state.agg_accum);
        }
        ++state.sites_applied;
        state.rows_modified += mod;
        return true;
    }

    // Universal device fallback (Metal / Vulkan / ROCm / SYCL): read -> BGX3 -> write back ONLY if modified (0-ULP!).
    if (g_ggml.tensor_get && g_ggml.tensor_set && g_ggml.nbytes) {
        const size_t nb = g_ggml.nbytes(t);
        if (nb == 0u) return true;
        if (state.scratch.size() < nb) state.scratch.resize(nb);
        g_ggml.tensor_get(t, state.scratch.data(), 0u, nb);
        size_t mod = 0u;
        if (tv->type == kGgmlTypeF32) {
            mod = apply_site_f32(reinterpret_cast<float*>(state.scratch.data()), rows, *sc, site,
                                 state.token_gate.data(), state.agg_accum);
        } else if (tv->type == kGgmlTypeF16) {
            mod = apply_site_f16(reinterpret_cast<uint16_t*>(state.scratch.data()), rows, *sc, site,
                                 state.token_gate.data(), state.agg_accum);
        } else if (tv->type == kGgmlTypeBF16) {
            mod = apply_site_bf16(reinterpret_cast<uint16_t*>(state.scratch.data()), rows, *sc, site,
                                  state.token_gate.data(), state.agg_accum);
        }
        if (mod > 0u) {
            g_ggml.tensor_set(t, state.scratch.data(), 0u, nb);
        }
        ++state.sites_applied;
        state.rows_modified += mod;
    }
    (void) buf_name;
    return true;
}

bool RuntimeEngine::eval_callback(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* state = static_cast<ActiveEvalState*>(user_data);
    if (!state) return true;

    const auto it = state->active_tensors.find(t);
    const bool beryl_need = (it != state->active_tensors.end());

    if (ask) {
        bool chained_need = false;
        if (state->chained_cb) {
            chained_need = state->chained_cb(t, true, state->chained_user_data);
        }
        return beryl_need || chained_need;
    }

    if (beryl_need) {
        instance().apply_tensor_inplace(t, it->second, *state);
    }
    if (state->chained_cb) {
        return state->chained_cb(t, false, state->chained_user_data);
    }
    return true;
}

} // namespace beryl::llama

extern "C" {

int beryl_llama_init_from_env(void) {
    beryl::llama::RuntimeEngine::instance().init_from_env();
    return beryl::llama::RuntimeEngine::instance().has_any_sidecar() ? 1 : 0;
}

int beryl_llama_load_file(const char* path) {
    if (!path || !path[0]) return 0;
    std::string err;
    if (!beryl::llama::RuntimeEngine::instance().load_single_file(path, err)) {
        std::fprintf(stderr, "[beryl-llama] %s\n", err.c_str());
        return 0;
    }
    return 1;
}

void beryl_llama_set_enabled(int enabled) {
    beryl::llama::RuntimeEngine::instance().set_enabled(enabled != 0);
}

int beryl_llama_is_enabled(void) {
    return beryl::llama::RuntimeEngine::instance().enabled() ? 1 : 0;
}

void beryl_llama_set_in_think(int in_think) {
    beryl::llama::RuntimeEngine::instance().set_in_think(in_think != 0);
}

} // extern "C"
