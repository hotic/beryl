#include "beryl_llama/beryl_ggml.hpp"

#include <beryl_common/bga_wire.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef BERYL_LLAMA_ENABLE_CUDA
#include "beryl/gated_activation.hpp"
#include "beryl/lowrank_adapter.hpp"
#include <cuda_runtime.h>
#endif

namespace beryl::llama {
namespace {

inline bool env_bool(const char* name, bool def = false) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

inline int32_t env_nonneg_i32(const char* name, int32_t def = -1) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 0 || parsed > std::numeric_limits<int32_t>::max()) {
        return def;
    }
    return static_cast<int32_t>(parsed);
}

template <typename Fn>
inline void resolve_host_fn(const char* name, Fn& out) noexcept {
#ifdef _WIN32
    if (HMODULE main_mod = GetModuleHandleA(nullptr)) {
        if (FARPROC p = GetProcAddress(main_mod, name)) {
            out = reinterpret_cast<Fn>(p);
            return;
        }
    }
    static const char* const kDllNames[] = {"ggml-base.dll", "ggml.dll", "llama.dll"};
    for (const char* dll : kDllNames) {
        if (HMODULE h = GetModuleHandleA(dll)) {
            if (FARPROC p = GetProcAddress(h, name)) {
                out = reinterpret_cast<Fn>(p);
                return;
            }
        }
    }
    out = nullptr;
#else
    out = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, name));
#endif
}

inline float scalar_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t scalar_f32_to_bf16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline float scalar_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t scalar_f32_to_f16(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16u) & 0x8000u);
    const int exp = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u));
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
    uint32_t out_m = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_m & 1u))) {
        ++out_m;
        if (out_m == 0x0400u) {
            out_m = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | out_m);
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

// Dynamic ggml C API function table resolved at runtime so libberyl_ggml works across
// upstream llama.cpp and Ollama without link-time coupling.
struct GgmlDynApi {
    bool resolved = false;
    int (*graph_n_nodes)(struct ggml_cgraph*) = nullptr;
    struct ggml_tensor* (*graph_node)(struct ggml_cgraph*, int) = nullptr;
    struct ggml_tensor* (*graph_get_tensor)(const struct ggml_cgraph*, const char*) = nullptr;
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
        resolve_host_fn("ggml_graph_n_nodes", graph_n_nodes);
        resolve_host_fn("ggml_graph_node", graph_node);
        resolve_host_fn("ggml_graph_get_tensor", graph_get_tensor);
        resolve_host_fn("ggml_get_name", get_name);
        resolve_host_fn("ggml_get_data", get_data);
        resolve_host_fn("ggml_nelements", nelements);
        resolve_host_fn("ggml_nrows", nrows);
        resolve_host_fn("ggml_nbytes", nbytes);
        resolve_host_fn("ggml_is_contiguous", is_contiguous);
        resolve_host_fn("ggml_backend_buffer_is_host", buffer_is_host);
        resolve_host_fn("ggml_backend_buffer_name", buffer_name);
        resolve_host_fn("ggml_backend_tensor_get", tensor_get);
        resolve_host_fn("ggml_backend_tensor_set", tensor_set);
        resolved = true;
    }
};

GgmlDynApi g_ggml;

bool read_tensor_i32(const void* ptr, std::vector<int32_t>& out) {
    out.clear();
    if (!ptr) return false;
    const auto* t = static_cast<const struct ggml_tensor*>(ptr);
    const auto* tv = reinterpret_cast<const GgmlTensorView*>(t);
    if (tv->type != kGgmlTypeI32) return false;

    const int64_t elems = g_ggml.nelements ? g_ggml.nelements(t) : tv->ne[0];
    if (elems <= 0) return false;
    const size_t count = static_cast<size_t>(elems);
    const size_t bytes = count * sizeof(int32_t);
    if (g_ggml.nbytes) {
        const size_t nb = g_ggml.nbytes(t);
        if (nb < bytes) return false;
    }

    void* data = g_ggml.get_data ? g_ggml.get_data(t) : nullptr;
    const bool is_host = (!tv->buffer) || (g_ggml.buffer_is_host && g_ggml.buffer_is_host(tv->buffer));
    if (is_host && data) {
        out.resize(count);
        std::memcpy(out.data(), data, bytes);
        return true;
    }
    if (g_ggml.tensor_get) {
        out.resize(count);
        g_ggml.tensor_get(t, out.data(), 0u, bytes);
        return true;
    }
    return false;
}

size_t tensor_row_count(const void* ptr, uint32_t n_embd) {
    if (!ptr || n_embd == 0u) return 0u;
    const auto* t = static_cast<const struct ggml_tensor*>(ptr);
    const auto* tv = reinterpret_cast<const GgmlTensorView*>(t);
    if (static_cast<uint32_t>(tv->ne[0]) != n_embd) return 0u;
    const int64_t elems = g_ggml.nelements ? g_ggml.nelements(t) : (tv->ne[0] * tv->ne[1]);
    if (elems <= 0 || (elems % n_embd) != 0) return 0u;
    return static_cast<size_t>(elems / n_embd);
}

struct LoadedEntry {
    SidecarTable table;
    std::filesystem::file_time_type mtime{};
    uintmax_t file_size = 0;
};

struct SchedSlotDomain {
    std::unordered_map<int32_t, SlotTrackingState> slots;
    uint64_t use_counter = 0u;
};

std::mutex g_rt_mu;
std::vector<LoadedEntry> g_entries;
std::atomic<bool> g_env_inited{false};
std::atomic<bool> g_enabled{true};
std::atomic<bool> g_in_think{false};
std::atomic<int32_t> g_think_start_id{-1};
std::atomic<int32_t> g_think_end_id{-1};
bool g_think_ids_explicit = false;
bool g_hot_reload = false;
bool g_trace = false;
bool g_force_cpu_fallback = false;

std::mutex g_slot_mu;
std::unordered_map<const void*, SchedSlotDomain> g_sched_domains;
std::vector<uint8_t> g_custom_token_gates;
ExplicitBatchMeta g_explicit_batch_meta;

#ifdef BERYL_LLAMA_ENABLE_CUDA
// Graph-eval-scoped mutex protecting shared CUDA global device buffers (gated_ablation agg_accum
// and lowrank_adapter row_slots/route_accum) across concurrent ggml_backend_sched instances.
std::mutex g_cuda_eval_mu;
std::mutex g_cuda_mu;
std::string g_cuda_loaded_path;
uint32_t g_cuda_loaded_gen = 0;
uint64_t g_cuda_dev_mask = 0;
uint8_t* g_cuda_tg_dev[64] = {};
size_t g_cuda_tg_cap[64] = {};

std::string g_cuda_brl_loaded_path;
uint32_t g_cuda_brl_loaded_gen = 0;
uint64_t g_cuda_brl_dev_mask = 0;

struct CudaDevRestoreGuard {
    bool active = false;
    int dev = 0;
    ~CudaDevRestoreGuard() {
        if (active) (void) cudaSetDevice(dev);
    }
};

bool ensure_cuda_sidecar_on_device(const SidecarTable& table, int dev) {
    if (dev < 0 || dev >= 64 || !table.has_residual) return false;
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    CudaDevRestoreGuard restore_guard{has_prev && prev_dev != dev, prev_dev};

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

bool ensure_cuda_brl_on_device(const SidecarTable& table, int dev) {
    if (dev < 0 || dev >= 64 || !table.has_brl || table.brl_raw_bytes.empty()) return false;
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    CudaDevRestoreGuard restore_guard{has_prev && prev_dev != dev, prev_dev};

    if (cudaSetDevice(dev) != cudaSuccess) return false;
    if (g_cuda_brl_loaded_path != table.path || g_cuda_brl_loaded_gen != table.gen ||
        g_cuda_brl_dev_mask == 0ull || !beryl::cuda::lowrank_adapter().loaded()) {
        std::string err;
        if (!beryl::cuda::lowrank_adapter_load_bytes(table.brl_raw_bytes.data(), table.brl_raw_bytes.size(),
                                                     static_cast<int64_t>(table.n_layers),
                                                     static_cast<int64_t>(table.n_embd), err)) {
            std::fprintf(stderr, "[beryl-llama] CUDA BRL1 upload failed: %s\n", err.c_str());
            return false;
        }
        g_cuda_brl_loaded_path = table.path;
        g_cuda_brl_loaded_gen = table.gen;
        g_cuda_brl_dev_mask = (1ull << dev);
        return true;
    }
    if ((g_cuda_brl_dev_mask & (1ull << dev)) == 0ull) {
        std::string err;
        if (!beryl::cuda::lowrank_adapter_replicate(err)) {
            std::fprintf(stderr, "[beryl-llama] CUDA BRL1 replicate to dev %d failed: %s\n", dev, err.c_str());
            return false;
        }
        g_cuda_brl_dev_mask |= (1ull << dev);
    }
    return true;
}

void cuda_reset_slot_latched_all_devs(int32_t slot) {
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (g_cuda_brl_dev_mask == 0ull || slot < 0) return;
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    CudaDevRestoreGuard restore_guard{has_prev, prev_dev};
    for (int dev = 0; dev < 64; ++dev) {
        if ((g_cuda_brl_dev_mask & (1ull << dev)) == 0ull) continue;
        if (cudaSetDevice(dev) == cudaSuccess) {
            beryl::cuda::lowrank_adapter_set_slot_latched(slot, 0, nullptr);
        }
    }
}

const uint8_t* upload_cuda_token_gate(int dev, const uint8_t* tg, size_t n) {
    if (!tg || n == 0u || dev < 0 || dev >= 64) return nullptr;
    std::lock_guard<std::mutex> lk(g_cuda_mu);
    if (g_cuda_tg_cap[dev] < n) {
        if (g_cuda_tg_dev[dev]) cudaFree(g_cuda_tg_dev[dev]);
        g_cuda_tg_dev[dev] = nullptr;
        g_cuda_tg_cap[dev] = 0;
        const size_t alloc_n = std::max<size_t>(n, 1024u);
        if (cudaMalloc(reinterpret_cast<void**>(&g_cuda_tg_dev[dev]), alloc_n) != cudaSuccess) return nullptr;
        g_cuda_tg_cap[dev] = alloc_n;
    }
    if (cudaMemcpy(g_cuda_tg_dev[dev], tg, n, cudaMemcpyHostToDevice) != cudaSuccess) {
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

void observe_bop_dispatch(const void* buf, int32_t dtype, size_t rows, const SidecarTable& sc, uint32_t site,
                          const uint8_t* tg, std::vector<float>& bop_scores, bool& bop_observed,
                          const std::vector<size_t>* row_to_batch) {
    if (!sc.site_has_bop(site) || !buf || rows == 0u) return;
    bop_observed = true;
    if (!row_to_batch) {
        if (dtype == kGgmlTypeF32) {
            observe_bop_site_f32(static_cast<const float*>(buf), rows, sc, site, tg, bop_scores);
        } else if (dtype == kGgmlTypeF16) {
            observe_bop_site_f16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, bop_scores);
        } else if (dtype == kGgmlTypeBF16) {
            observe_bop_site_bf16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, bop_scores);
        }
        return;
    }
    std::vector<float> sub_scores(rows, 0.0f);
    if (dtype == kGgmlTypeF32) {
        observe_bop_site_f32(static_cast<const float*>(buf), rows, sc, site, tg, sub_scores);
    } else if (dtype == kGgmlTypeF16) {
        observe_bop_site_f16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, sub_scores);
    } else if (dtype == kGgmlTypeBF16) {
        observe_bop_site_bf16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, sub_scores);
    }
    for (size_t r = 0u; r < rows; ++r) {
        const size_t bi = (*row_to_batch)[r];
        if (bi >= bop_scores.size()) bop_scores.resize(bi + 1u, 0.0f);
        bop_scores[bi] += sub_scores[r];
    }
}

void observe_brl_route_dispatch(const void* buf, int32_t dtype, size_t rows, const SidecarTable& sc, uint32_t site,
                                const uint8_t* tg, const int32_t* brl_row_slots, const uint8_t* row_is_boundary,
                                std::vector<float>& route_accum, const std::vector<size_t>* row_to_batch,
                                const void* sched_key) {
    if (sc.site_brl_route(site) < 0 || !buf || rows == 0u) return;
    std::unordered_map<int32_t, bool> latched_updates;
    if (dtype == kGgmlTypeF32) {
        observe_brl_route_f32(static_cast<const float*>(buf), rows, sc, site, tg, brl_row_slots,
                              row_is_boundary, route_accum, latched_updates, row_to_batch);
    } else if (dtype == kGgmlTypeF16) {
        observe_brl_route_f16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, brl_row_slots,
                              row_is_boundary, route_accum, latched_updates, row_to_batch);
    } else if (dtype == kGgmlTypeBF16) {
        observe_brl_route_bf16(static_cast<const uint16_t*>(buf), rows, sc, site, tg, brl_row_slots,
                               row_is_boundary, route_accum, latched_updates, row_to_batch);
    }
    if (!latched_updates.empty()) {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        auto& domain = g_sched_domains[sched_key];
        for (const auto& [sid, latched] : latched_updates) {
            domain.slots[sid].brl_latched = latched;
        }
    }
}

size_t apply_residual_dispatch(void* buf, int32_t dtype, size_t rows, const SidecarTable& sc, uint32_t site,
                               const uint8_t* tg, std::vector<float>& agg_accum,
                               const std::vector<size_t>* row_to_batch) {
    if (!sc.site_has_residual(site) || !buf || rows == 0u) return 0u;
    if (!row_to_batch || !sc.has_agg_gates) {
        if (dtype == kGgmlTypeF32) {
            return apply_site_f32(static_cast<float*>(buf), rows, sc, site, tg, agg_accum);
        }
        if (dtype == kGgmlTypeF16) {
            return apply_site_f16(static_cast<uint16_t*>(buf), rows, sc, site, tg, agg_accum);
        }
        if (dtype == kGgmlTypeBF16) {
            return apply_site_bf16(static_cast<uint16_t*>(buf), rows, sc, site, tg, agg_accum);
        }
        return 0u;
    }

    const uint32_t A = sc.n_axes;
    std::vector<float> sub_agg(rows * A, 0.0f);
    for (size_t r = 0u; r < rows; ++r) {
        const size_t bi = (*row_to_batch)[r];
        if ((bi + 1u) * A <= agg_accum.size()) {
            std::memcpy(sub_agg.data() + r * A, agg_accum.data() + bi * A, A * sizeof(float));
        }
    }
    size_t mod = 0u;
    if (dtype == kGgmlTypeF32) {
        mod = apply_site_f32(static_cast<float*>(buf), rows, sc, site, tg, sub_agg);
    } else if (dtype == kGgmlTypeF16) {
        mod = apply_site_f16(static_cast<uint16_t*>(buf), rows, sc, site, tg, sub_agg);
    } else if (dtype == kGgmlTypeBF16) {
        mod = apply_site_bf16(static_cast<uint16_t*>(buf), rows, sc, site, tg, sub_agg);
    }
    for (size_t r = 0u; r < rows; ++r) {
        const size_t bi = (*row_to_batch)[r];
        if ((bi + 1u) * A > agg_accum.size()) {
            agg_accum.resize((bi + 1u) * A, 0.0f);
        }
        std::memcpy(agg_accum.data() + bi * A, sub_agg.data() + r * A, A * sizeof(float));
    }
    return mod;
}

size_t apply_brl_dispatch(void* buf, int32_t dtype, size_t rows, const SidecarTable& sc, uint32_t site,
                          const uint8_t* tg, const int32_t* brl_row_slots, const void* sched_key) {
    if (sc.site_brl_block(site) < 0 || !buf || rows == 0u) return 0u;
    std::unordered_map<int32_t, bool> latched_snapshot;
    if (sc.brl.has_route_probe) {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        const auto dom_it = g_sched_domains.find(sched_key);
        if (dom_it != g_sched_domains.end()) {
            for (const auto& [sid, st] : dom_it->second.slots) {
                if (st.brl_latched) latched_snapshot[sid] = true;
            }
        }
    }
    const auto* latched_ptr = sc.brl.has_route_probe ? &latched_snapshot : nullptr;
    if (dtype == kGgmlTypeF32) {
        return apply_brl_site_f32(static_cast<float*>(buf), rows, sc, site, tg, brl_row_slots, latched_ptr);
    }
    if (dtype == kGgmlTypeF16) {
        return apply_brl_site_f16(static_cast<uint16_t*>(buf), rows, sc, site, tg, brl_row_slots, latched_ptr);
    }
    if (dtype == kGgmlTypeBF16) {
        return apply_brl_site_bf16(static_cast<uint16_t*>(buf), rows, sc, site, tg, brl_row_slots, latched_ptr);
    }
    return 0u;
}

} // namespace

ResolvedGraphPlan resolve_graph_nodes(const void* const* nodes, int n_nodes, TensorNameFn get_name_fn,
                                      uint32_t expected_layers, uint32_t expected_embd) {
    ResolvedGraphPlan plan;
    if (!nodes || n_nodes <= 0 || !get_name_fn) return plan;

    uint32_t max_layer = 0u;
    bool saw_layer = false;
    uint32_t embd = expected_embd;
    bool saw_exact_result_output = false;
    bool saw_exact_out_ids = false;
    bool saw_exact_embd_hint = false;
    uint32_t hint_min_layer = std::numeric_limits<uint32_t>::max();

    std::unordered_map<uint32_t, const GgmlTensorView*> ffn_inp_nodes;
    std::unordered_map<uint32_t, const GgmlTensorView*> l_out_nodes;
    std::unordered_map<uint32_t, const GgmlTensorView*> site_to_tensor;
    std::unordered_set<uint32_t> mapped_sites;
    std::unordered_set<uint32_t> post_norm_sites;
    std::unordered_set<const void*> residual_ptrs;

    auto inspect_aux_tensor = [&](const GgmlTensorView* cand) {
        if (!cand) return;
        const char* cname = get_name_fn(cand);
        if (!cname || !cname[0]) return;
        if (std::strcmp(cname, "inp_tokens") == 0) {
            plan.inp_tokens_tensor = cand;
        } else if (std::strcmp(cname, "inp_pos") == 0) {
            plan.inp_pos_tensor = cand;
        } else if (std::strcmp(cname, "out_ids") == 0) {
            // Upstream llama.cpp build_inp_out_ids() names the output row index tensor "out_ids".
            plan.inp_out_ids_tensor = cand;
            saw_exact_out_ids = true;
        } else if (std::strcmp(cname, "inp_out_ids") == 0 && !saw_exact_out_ids) {
            plan.inp_out_ids_tensor = cand;
        } else if (std::strcmp(cname, "result_output") == 0) {
            plan.result_output_tensor = cand;
            saw_exact_result_output = true;
        } else if (std::strcmp(cname, "logits") == 0 && !saw_exact_result_output) {
            plan.result_output_tensor = cand;
        }
    };

    auto bind_site = [&](uint32_t site, const GgmlTensorView* tv, bool is_post_norm) {
        const auto existing = site_to_tensor.find(site);
        if (existing != site_to_tensor.end()) {
            // Post-sublayer RMSNorm (e.g. Gemma 2/3 attn_post_norm / ffn_post_norm) sits right before
            // residual addition and MUST take precedence over pre-norm attn_out / ffn_out nodes.
            if (!is_post_norm || post_norm_sites.count(site) > 0u) return;
            plan.tensor_to_site.erase(existing->second);
        }
        site_to_tensor[site] = tv;
        mapped_sites.insert(site);
        if (is_post_norm) post_norm_sites.insert(site);
        plan.tensor_to_site[tv] = site;
    };

    // Pass 1: discover explicit site names, auxiliary batch/output nodes, residual markers, and geometry (L, N).
    std::string prefix;
    for (int i = 0; i < n_nodes; ++i) {
        const auto* tv = static_cast<const GgmlTensorView*>(nodes[i]);
        if (!tv) continue;

        inspect_aux_tensor(tv);
        for (int k = 0; k < 10; ++k) {
            if (tv->src[k]) inspect_aux_tensor(tv->src[k]);
        }

        const char* name = get_name_fn(tv);
        if (!name || !name[0]) continue;

        if (std::strcmp(name, "inp_embd") == 0 || std::strcmp(name, "embd") == 0) {
            residual_ptrs.insert(tv);
            if (embd == 0u && tv->ne[0] > 0) embd = static_cast<uint32_t>(tv->ne[0]);
            if (!saw_exact_embd_hint && tv->ne[0] > 0) {
                plan.full_batch_hint_tensor = tv;
                saw_exact_embd_hint = true;
            }
            continue;
        }

        uint32_t il = 0u;
        if (!parse_layer_name(name, prefix, il)) continue;

        const bool is_layer_node =
            (prefix == "l_out" || prefix == "ffn_inp" || prefix == "sa_out" ||
             prefix == "ffn_out" || prefix == "ffn_moe_out" || prefix == "ffn_post_norm" ||
             prefix == "attn_out" || prefix == "attn_output" || prefix == "attn_post_norm" ||
             prefix == "linear_attn_out" || prefix == "ssm_out" || prefix == "attn_norm" ||
             prefix == "ffn_norm");
        if (!is_layer_node) continue;

        saw_layer = true;
        max_layer = std::max(max_layer, il);
        if (embd == 0u && tv->ne[0] > 0) embd = static_cast<uint32_t>(tv->ne[0]);
        if (!saw_exact_embd_hint && il < hint_min_layer && tv->ne[0] > 0 &&
            (expected_embd == 0u || static_cast<uint32_t>(tv->ne[0]) == expected_embd)) {
            plan.full_batch_hint_tensor = tv;
            hint_min_layer = il;
        }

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
                bind_site(2u * il, tv, prefix == "attn_post_norm");
            }
        } else if (prefix == "ffn_out" || prefix == "ffn_moe_out" || prefix == "ffn_post_norm") {
            if (expected_embd == 0u || static_cast<uint32_t>(tv->ne[0]) == expected_embd) {
                bind_site(2u * il + 1u, tv, prefix == "ffn_post_norm");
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
            // Final-layer get_rows(inpSA, out_ids) has residual stream as src[0].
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

    auto is_unnumbered_post_norm = [&](const GgmlTensorView* cand, const char* exact_name) -> bool {
        if (!cand) return false;
        const char* nm = get_name_fn(cand);
        return nm != nullptr && std::strcmp(nm, exact_name) == 0;
    };

    for (const auto& [il, add_node] : ffn_inp_nodes) {
        const uint32_t site = 2u * il;
        if (post_norm_sites.count(site) > 0u) continue;
        if (const GgmlTensorView* branch = pick_branch_operand(add_node)) {
            if (is_unnumbered_post_norm(branch, "attn_post_norm")) {
                bind_site(site, branch, /*is_post_norm=*/true);
            } else if (mapped_sites.count(site) == 0u && plan.tensor_to_site.count(branch) == 0u) {
                bind_site(site, branch, /*is_post_norm=*/false);
            }
        }
    }

    for (const auto& [il, out_node] : l_out_nodes) {
        const uint32_t site = 2u * il + 1u;
        if (post_norm_sites.count(site) > 0u) continue;
        if (const GgmlTensorView* branch = pick_branch_operand(out_node)) {
            if (is_unnumbered_post_norm(branch, "ffn_post_norm")) {
                bind_site(site, branch, /*is_post_norm=*/true);
            } else if (mapped_sites.count(site) == 0u && plan.tensor_to_site.count(branch) == 0u) {
                bind_site(site, branch, /*is_post_norm=*/false);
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
    if (!g_think_ids_explicit) {
        g_think_start_id.store(env_nonneg_i32("BERYL_THINK_START_ID", -1), std::memory_order_release);
        g_think_end_id.store(env_nonneg_i32("BERYL_THINK_END_ID", -1), std::memory_order_release);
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
                         "[beryl-llama] loaded v%u sidecar %s (%uL x %uD, axes=%u, bgx3_agg=%d, bop=%d, brl=%d)\n",
                         e.table.version, p.c_str(), e.table.n_layers, e.table.n_embd,
                         e.table.n_axes, e.table.has_agg_gates ? 1 : 0,
                         e.table.has_bop ? 1 : 0, e.table.has_brl ? 1 : 0);
            g_entries.push_back(std::move(e));
        } else {
            // Mandatory fail-closed invariant: never fall back to stock inference silently when
            // BERYL_BGA_PATH / BERYL_BGA_MAP points to a corrupt or invalid artifact.
            std::fprintf(stderr, "[beryl-llama] fatal: %s\n", err.c_str());
            std::_Exit(1);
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
    {
        std::lock_guard<std::mutex> lk(g_rt_mu);
        g_entries.clear();
        g_env_inited.store(false, std::memory_order_release);
        g_think_ids_explicit = false;
        g_think_start_id.store(-1, std::memory_order_release);
        g_think_end_id.store(-1, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        g_sched_domains.clear();
        g_custom_token_gates.clear();
        g_explicit_batch_meta = ExplicitBatchMeta{};
    }
#ifdef BERYL_LLAMA_ENABLE_CUDA
    {
        std::lock_guard<std::mutex> lk(g_cuda_mu);
        g_cuda_loaded_path.clear();
        g_cuda_loaded_gen = 0u;
        g_cuda_dev_mask = 0ull;
        g_cuda_brl_loaded_path.clear();
        g_cuda_brl_loaded_gen = 0u;
        g_cuda_brl_dev_mask = 0ull;
    }
#endif
}

bool RuntimeEngine::has_any_sidecar() const noexcept {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    return !g_entries.empty();
}

bool RuntimeEngine::enabled() const noexcept { return g_enabled.load(std::memory_order_acquire); }
void RuntimeEngine::set_enabled(bool on) noexcept { g_enabled.store(on, std::memory_order_release); }
void RuntimeEngine::set_in_think(bool on) noexcept { g_in_think.store(on, std::memory_order_release); }

void RuntimeEngine::set_think_ids(int32_t start_id, int32_t end_id) noexcept {
    std::lock_guard<std::mutex> lk(g_rt_mu);
    g_think_start_id.store(start_id, std::memory_order_release);
    g_think_end_id.store(end_id, std::memory_order_release);
    g_think_ids_explicit = true;
}

int32_t RuntimeEngine::think_start_id() const noexcept {
    return g_think_start_id.load(std::memory_order_acquire);
}

int32_t RuntimeEngine::think_end_id() const noexcept {
    return g_think_end_id.load(std::memory_order_acquire);
}

void RuntimeEngine::set_token_gates(const uint8_t* gates, size_t n_tokens) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    if (!gates || n_tokens == 0u) {
        g_custom_token_gates.clear();
    } else {
        g_custom_token_gates.assign(gates, gates + n_tokens);
    }
}

void RuntimeEngine::set_batch_meta(const int32_t* seq_ids, const uint8_t* is_prompt_boundary,
                                   const uint8_t* is_prefill, size_t n_tokens) {
    std::lock_guard<std::mutex> lk(g_slot_mu);
    g_explicit_batch_meta = ExplicitBatchMeta{};
    if (n_tokens == 0u || (!seq_ids && !is_prompt_boundary && !is_prefill)) {
        return;
    }
    g_explicit_batch_meta.n_tokens = n_tokens;
    if (seq_ids) {
        g_explicit_batch_meta.seq_ids.assign(seq_ids, seq_ids + n_tokens);
    }
    if (is_prompt_boundary) {
        g_explicit_batch_meta.is_prompt_boundary.assign(is_prompt_boundary, is_prompt_boundary + n_tokens);
    }
    if (is_prefill) {
        g_explicit_batch_meta.is_prefill.assign(is_prefill, is_prefill + n_tokens);
    }
}

void RuntimeEngine::reset_slot(uint32_t slot) {
    const int32_t sid = static_cast<int32_t>(slot);
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        for (auto& [sched_ptr, dom] : g_sched_domains) {
            (void) sched_ptr;
            dom.slots.erase(sid);
        }
    }
#ifdef BERYL_LLAMA_ENABLE_CUDA
    cuda_reset_slot_latched_all_devs(sid);
#endif
}

void RuntimeEngine::reset_sched_slots(const void* sched_key) {
    std::vector<int32_t> cleared_slots;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        const auto it = g_sched_domains.find(sched_key);
        if (it != g_sched_domains.end()) {
            cleared_slots.reserve(it->second.slots.size());
            for (const auto& [sid, st] : it->second.slots) {
                (void) st;
                cleared_slots.push_back(sid);
            }
            g_sched_domains.erase(it);
        }
    }
#ifdef BERYL_LLAMA_ENABLE_CUDA
    for (int32_t sid : cleared_slots) {
        cuda_reset_slot_latched_all_devs(sid);
    }
#else
    (void) cleared_slots;
#endif
}

void RuntimeEngine::reset_all_slots() {
    std::unordered_set<int32_t> cleared_slots;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        for (const auto& [sched_ptr, dom] : g_sched_domains) {
            (void) sched_ptr;
            for (const auto& [sid, st] : dom.slots) {
                (void) st;
                cleared_slots.insert(sid);
            }
        }
        g_sched_domains.clear();
    }
#ifdef BERYL_LLAMA_ENABLE_CUDA
    for (int32_t sid : cleared_slots) {
        cuda_reset_slot_latched_all_devs(sid);
    }
#else
    (void) cleared_slots;
#endif
}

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

void RuntimeEngine::finish_graph_eval(ActiveEvalState& state) {
    if (state.cuda_eval_lock.owns_lock()) {
        state.cuda_eval_lock.unlock();
    }
}

void RuntimeEngine::check_brl_cuda_eligibility(ActiveEvalState& state) {
    if (state.brl_cuda_checked) return;
    const SidecarTable* sc = state.sidecar;
    if (!sc || !sc->has_brl) {
        state.brl_cuda_checked = true;
        state.allow_cuda_brl = false;
        return;
    }
#ifndef BERYL_LLAMA_ENABLE_CUDA
    state.brl_cuda_checked = true;
    state.allow_cuda_brl = false;
#else
    if (g_force_cpu_fallback) {
        state.brl_cuda_checked = true;
        state.allow_cuda_brl = false;
        return;
    }

    const size_t expected_brl_sites =
        sc->brl.blocks.size() + (sc->brl.has_route_probe ? sc->brl.route_probe.sites.size() : 0u);
    size_t found_brl_sites = 0u;
    int single_dev = -1;
    bool all_cuda_single_dev = true;

    for (const auto& [ptr, site] : state.active_tensors) {
        if (sc->site_brl_route(site) < 0 && sc->site_brl_block(site) < 0) continue;
        ++found_brl_sites;
        const auto* t = static_cast<const struct ggml_tensor*>(ptr);
        const auto* tv = reinterpret_cast<const GgmlTensorView*>(t);
        void* data = g_ggml.get_data ? g_ggml.get_data(t) : nullptr;
        if (!tv->buffer && !data) {
            // Graph buffers not allocated yet; defer eligibility check until first BRL1 site callback.
            return;
        }
        const bool is_host = (!tv->buffer) || (g_ggml.buffer_is_host && g_ggml.buffer_is_host(tv->buffer));
        const char* buf_name = (tv->buffer && g_ggml.buffer_name) ? g_ggml.buffer_name(tv->buffer) : "CPU";
        if (is_host || !data || !buf_name || std::strstr(buf_name, "CUDA") == nullptr ||
            (tv->type != kGgmlTypeF32 && tv->type != kGgmlTypeF16 && tv->type != kGgmlTypeBF16)) {
            all_cuda_single_dev = false;
            break;
        }
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, data) != cudaSuccess || attr.type != cudaMemoryTypeDevice ||
            attr.device < 0 || attr.device >= 64) {
            all_cuda_single_dev = false;
            break;
        }
        if (single_dev < 0) {
            single_dev = attr.device;
        } else if (attr.device != single_dev) {
            // Multi-GPU split across route/write sites: fall back to host path so latch stays unified.
            all_cuda_single_dev = false;
            break;
        }
    }

    state.brl_cuda_checked = true;
    state.allow_cuda_brl = all_cuda_single_dev && (single_dev >= 0) && (found_brl_sites == expected_brl_sites);
    state.cuda_brl_device = state.allow_cuda_brl ? single_dev : -1;
#endif
}

bool RuntimeEngine::prepare_graph_eval(struct ggml_cgraph* graph, ActiveEvalState& state,
                                       const void* sched_key) {
    finish_graph_eval(state);

    state.sidecar = nullptr;
    state.sched_key = sched_key;
    state.active_tensors.clear();
    state.result_output_tensor = nullptr;
    state.inp_tokens_tensor = nullptr;
    state.inp_pos_tensor = nullptr;
    state.inp_out_ids_tensor = nullptr;
    state.full_batch_hint_tensor = nullptr;
    state.has_out_ids_tensor = false;
    state.inp_pos.clear();
    state.inp_tokens.clear();
    state.out_ids.clear();
    state.custom_gates.clear();
    state.batch_meta = ExplicitBatchMeta{};
    state.batch_ctx = GraphBatchContext{};
    state.full_batch_rows = 0u;
    state.batch_ctx_built = false;
    state.brl_cuda_checked = false;
    state.allow_cuda_brl = false;
    state.cuda_brl_device = -1;
    state.cuda_brl_configured = false;
    state.cuda_brl_configured_dev = -1;
    state.cuda_brl_reset_dev_mask = 0u;
    state.agg_accum.clear();
    state.bop_scores.clear();
    state.bop_observed = false;
    state.brl_route_accum.clear();
    state.token_gate.clear();
    state.sites_applied = 0u;
    state.cuda_applied = 0u;
    state.rows_modified = 0u;
    state.bop_biases_applied = 0u;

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

    ResolvedGraphPlan plan = resolve_graph_nodes(nodes.data(), n_nodes, name_trampoline);
    if (plan.inferred_layers == 0u || plan.inferred_embd == 0u) return false;

    // Fallback leaf lookup via ggml_graph_get_tensor when available in host libggml.
    if (g_ggml.graph_get_tensor) {
        if (!plan.inp_tokens_tensor) plan.inp_tokens_tensor = g_ggml.graph_get_tensor(graph, "inp_tokens");
        if (!plan.inp_pos_tensor) plan.inp_pos_tensor = g_ggml.graph_get_tensor(graph, "inp_pos");
        if (!plan.inp_out_ids_tensor) {
            plan.inp_out_ids_tensor = g_ggml.graph_get_tensor(graph, "out_ids");
            if (!plan.inp_out_ids_tensor) {
                plan.inp_out_ids_tensor = g_ggml.graph_get_tensor(graph, "inp_out_ids");
            }
        }
        if (!plan.result_output_tensor) {
            plan.result_output_tensor = g_ggml.graph_get_tensor(graph, "result_output");
            if (!plan.result_output_tensor) {
                plan.result_output_tensor = g_ggml.graph_get_tensor(graph, "logits");
            }
        }
        if (!plan.full_batch_hint_tensor) {
            plan.full_batch_hint_tensor = g_ggml.graph_get_tensor(graph, "inp_embd");
            if (!plan.full_batch_hint_tensor) {
                plan.full_batch_hint_tensor = g_ggml.graph_get_tensor(graph, "embd");
            }
        }
    }

    const SidecarTable* sc = match_sidecar(plan.inferred_layers, plan.inferred_embd);
    if (!sc) return false;

    for (const auto& [ptr, site] : plan.tensor_to_site) {
        if (sc->site_active(site)) {
            state.active_tensors[ptr] = site;
        }
    }
    if (sc->has_bop && plan.result_output_tensor) {
        state.result_output_tensor = plan.result_output_tensor;
    }
    if (state.active_tensors.empty() && !state.result_output_tensor) return false;

    state.sidecar = sc;
    state.inp_tokens_tensor = plan.inp_tokens_tensor;
    state.inp_pos_tensor = plan.inp_pos_tensor;
    state.inp_out_ids_tensor = plan.inp_out_ids_tensor;
    state.full_batch_hint_tensor = plan.full_batch_hint_tensor;
    state.has_out_ids_tensor = (plan.inp_out_ids_tensor != nullptr);
    state.in_think = g_in_think.load(std::memory_order_acquire);
    state.think_start_id = g_think_start_id.load(std::memory_order_acquire);
    state.think_end_id = g_think_end_id.load(std::memory_order_acquire);
    state.trace = g_trace;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        state.custom_gates = g_custom_token_gates;
        state.batch_meta = g_explicit_batch_meta;
    }

    // Eagerly determine full_batch_rows from graph metadata / earliest unsliced layer tensor BEFORE
    // any active site callback executes (handles graphs whose first active site is already get_rows-sliced).
    read_tensor_i32(state.inp_pos_tensor, state.inp_pos);
    read_tensor_i32(state.inp_tokens_tensor, state.inp_tokens);
    read_tensor_i32(state.inp_out_ids_tensor, state.out_ids);

    size_t inferred_full_rows = 0u;
    if (!state.inp_tokens.empty()) {
        inferred_full_rows = state.inp_tokens.size();
    } else if (const size_t hint_rows = tensor_row_count(state.full_batch_hint_tensor, sc->n_embd);
               hint_rows > 0u) {
        inferred_full_rows = hint_rows;
    } else if (!state.batch_meta.empty()) {
        inferred_full_rows = state.batch_meta.n_tokens;
    } else if (!state.inp_pos.empty()) {
        inferred_full_rows = state.inp_pos.size();
    }

    if (inferred_full_rows > 0u) {
        ensure_batch_context(inferred_full_rows, state);
    }

    if (sc->has_brl) {
        check_brl_cuda_eligibility(state);
    }
    return true;
}

void RuntimeEngine::ensure_batch_context(size_t rows, ActiveEvalState& state) {
    if (state.batch_ctx_built || rows == 0u) return;
    if (state.inp_pos.empty() && state.inp_pos_tensor) {
        read_tensor_i32(state.inp_pos_tensor, state.inp_pos);
    }
    if (state.inp_tokens.empty() && state.inp_tokens_tensor) {
        read_tensor_i32(state.inp_tokens_tensor, state.inp_tokens);
    }
    if (state.out_ids.empty() && state.inp_out_ids_tensor) {
        read_tensor_i32(state.inp_out_ids_tensor, state.out_ids);
    }

    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        auto& domain = g_sched_domains[state.sched_key];
        build_graph_token_gates(
            rows,
            state.inp_pos.empty() ? nullptr : state.inp_pos.data(), state.inp_pos.size(),
            state.inp_tokens.empty() ? nullptr : state.inp_tokens.data(), state.inp_tokens.size(),
            state.out_ids.empty() ? nullptr : state.out_ids.data(), state.out_ids.size(),
            state.in_think, state.think_start_id, state.think_end_id,
            state.custom_gates.empty() ? nullptr : state.custom_gates.data(), state.custom_gates.size(),
            domain.slots, domain.use_counter, state.batch_ctx,
            state.has_out_ids_tensor,
            state.batch_meta.empty() ? nullptr : &state.batch_meta);
    }
    state.full_batch_rows = rows;
    state.token_gate = state.batch_ctx.token_gate;
    if (state.sidecar && state.sidecar->has_bop && state.bop_scores.size() < rows) {
        state.bop_scores.assign(rows, 0.0f);
    }
    state.batch_ctx_built = true;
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

    if (!state.batch_ctx_built) {
        ensure_batch_context(rows, state);
    }

    // Resolve row mapping for llama.cpp's final-layer get_rows(cur, out_ids) row slicing.
    const uint8_t* eff_tg = state.batch_ctx.token_gate.data();
    const int32_t* eff_brl_slots = state.batch_ctx.brl_row_slots.data();
    const uint8_t* eff_boundary = state.batch_ctx.row_is_boundary.data();
    std::vector<uint8_t> sub_tg;
    std::vector<int32_t> sub_brl_slots;
    std::vector<uint8_t> sub_boundary;
    std::vector<size_t> row_to_batch;
    const std::vector<size_t>* row_to_batch_ptr = nullptr;

    if (rows != state.full_batch_rows) {
        if (!state.out_ids.empty() && rows == state.out_ids.size()) {
            sub_tg.resize(rows, 0u);
            sub_brl_slots.resize(rows, -1);
            sub_boundary.resize(rows, 0u);
            row_to_batch.resize(rows, 0u);
            for (size_t o = 0u; o < rows; ++o) {
                const int32_t bi = state.out_ids[o];
                if (bi < 0 || static_cast<size_t>(bi) >= state.full_batch_rows) {
                    // Invalid out_ids entry: fail-closed (0-ULP skip).
                    return true;
                }
                const size_t idx = static_cast<size_t>(bi);
                sub_tg[o] = state.batch_ctx.token_gate[idx];
                sub_brl_slots[o] = state.batch_ctx.brl_row_slots[idx];
                sub_boundary[o] = state.batch_ctx.row_is_boundary[idx];
                row_to_batch[o] = idx;
            }
            eff_tg = sub_tg.data();
            eff_brl_slots = sub_brl_slots.data();
            eff_boundary = sub_boundary.data();
            row_to_batch_ptr = &row_to_batch;
        } else if (rows == 1u && !state.has_out_ids_tensor &&
                   state.batch_ctx.segment_last_rows.size() == 1u &&
                   state.full_batch_rows > 1u) {
            const size_t idx = state.batch_ctx.segment_last_rows[0];
            sub_tg = {state.batch_ctx.token_gate[idx]};
            sub_brl_slots = {state.batch_ctx.brl_row_slots[idx]};
            sub_boundary = {state.batch_ctx.row_is_boundary[idx]};
            row_to_batch = {idx};
            eff_tg = sub_tg.data();
            eff_brl_slots = sub_brl_slots.data();
            eff_boundary = sub_boundary.data();
            row_to_batch_ptr = &row_to_batch;
        } else {
            // Unmapped row-sliced tensor (e.g. rows < full_batch_rows without valid out_ids):
            // NEVER default-bind rows to slot 0; conservatively fail-closed (0-ULP skip).
            return true;
        }
    }

    const bool need_bop = sc->site_has_bop(site);
    const bool need_residual = sc->site_has_residual(site);
    const bool need_brl_route = (sc->site_brl_route(site) >= 0);
    const bool need_brl_write = (sc->site_brl_block(site) >= 0);
    const bool need_brl = need_brl_route || need_brl_write;
    if (!need_bop && !need_residual && !need_brl) return true;

    if (need_brl && !state.brl_cuda_checked) {
        check_brl_cuda_eligibility(state);
    }

    void* data = g_ggml.get_data ? g_ggml.get_data(t) : nullptr;
    const bool is_host = (!tv->buffer) || (g_ggml.buffer_is_host && g_ggml.buffer_is_host(tv->buffer));
    const char* buf_name = (tv->buffer && g_ggml.buffer_name) ? g_ggml.buffer_name(tv->buffer) : "CPU";

    bool bop_done = !need_bop;
    bool residual_done = !need_residual;
    bool brl_done = !need_brl;

#ifdef BERYL_LLAMA_ENABLE_CUDA
    if (!g_force_cpu_fallback && !is_host && data && buf_name && std::strstr(buf_name, "CUDA") != nullptr &&
        (tv->type == kGgmlTypeF32 || tv->type == kGgmlTypeF16 || tv->type == kGgmlTypeBF16)) {
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, data) == cudaSuccess && attr.type == cudaMemoryTypeDevice) {
            // 1. Read-only BOP1 observation BEFORE any steering (tensor_get only, 0-ULP).
            if (need_bop && g_ggml.tensor_get && g_ggml.nbytes) {
                const size_t nb = g_ggml.nbytes(t);
                if (nb > 0u) {
                    if (state.scratch.size() < nb) state.scratch.resize(nb);
                    g_ggml.tensor_get(t, state.scratch.data(), 0u, nb);
                    observe_bop_dispatch(state.scratch.data(), tv->type, rows, *sc, site, eff_tg,
                                         state.bop_scores, state.bop_observed, row_to_batch_ptr);
                    bop_done = true;
                }
            }

            const bool use_cuda_brl = need_brl && state.allow_cuda_brl && (attr.device == state.cuda_brl_device);
            if (need_residual || use_cuda_brl) {
                // Acquire graph-eval-scoped CUDA lock on first CUDA kernel site; released in finish_graph_eval().
                if (!state.cuda_eval_lock.owns_lock()) {
                    state.cuda_eval_lock = std::unique_lock<std::mutex>(g_cuda_eval_mu);
                }

                int prev_dev = 0;
                const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
                CudaDevRestoreGuard dev_guard{has_prev && prev_dev != attr.device, prev_dev};
                const bool dev_ok = (attr.device >= 0 && attr.device < 64) &&
                                    (cudaSetDevice(attr.device) == cudaSuccess);

                const int64_t layer = static_cast<int64_t>(site / 2u);
                const int half = static_cast<int>(site & 1u);
                const int64_t embd_i64 = static_cast<int64_t>(sc->n_embd);
                bool launched_cuda_kernel = false;

                // 2. BGA / BGX3 residual steering.
                if (dev_ok && need_residual && ensure_cuda_sidecar_on_device(*sc, attr.device)) {
                    const bool need_tg = !state.custom_gates.empty() || (sc->stage_masks != kStageMasksAll) ||
                                         ((sc->axis_modes & 0xAAAAu) != 0u);
                    const uint8_t* d_tg = need_tg ? upload_cuda_token_gate(attr.device, eff_tg, rows) : nullptr;
                    if (tv->type == kGgmlTypeF32) {
                        beryl::cuda::gated_ablation_bo(static_cast<float*>(data), layer, half,
                                                       static_cast<int64_t>(rows), embd_i64, nullptr, d_tg);
                    } else if (tv->type == kGgmlTypeF16) {
                        beryl::cuda::gated_ablation_bo_f16(static_cast<uint16_t*>(data), layer, half,
                                                           static_cast<int64_t>(rows), embd_i64, nullptr, d_tg);
                    } else {
                        beryl::cuda::gated_ablation_bo_bf16(static_cast<uint16_t*>(data), layer, half,
                                                            static_cast<int64_t>(rows), embd_i64, nullptr, d_tg);
                    }
                    residual_done = true;
                    launched_cuda_kernel = true;
                }

                // 3. BRL1 (route + write) strictly AFTER BGA/BGX3, consuming brl_row_slots (-1 on prefill body).
                if (dev_ok && use_cuda_brl && ensure_cuda_brl_on_device(*sc, attr.device)) {
                    const uint64_t dev_bit = 1ull << attr.device;
                    if ((state.cuda_brl_reset_dev_mask & dev_bit) == 0ull) {
                        for (int32_t reset_sid : state.batch_ctx.reset_slots) {
                            beryl::cuda::lowrank_adapter_set_slot_latched(reset_sid, 0, nullptr);
                        }
                        state.cuda_brl_reset_dev_mask |= dev_bit;
                    }
                    bool brl_batch_ok = true;
                    if (!state.cuda_brl_configured || state.cuda_brl_configured_dev != attr.device ||
                        rows != state.full_batch_rows) {
                        std::vector<int32_t> cuda_slots(rows, -1);
                        std::vector<uint8_t> cuda_boundary(rows, 0u);
                        for (size_t r = 0u; r < rows; ++r) {
                            if ((eff_tg[r] & kGateEnable) != 0u && eff_brl_slots[r] >= 0 &&
                                eff_brl_slots[r] < beryl::cuda::kBrlMaxSlots) {
                                cuda_slots[r] = eff_brl_slots[r];
                                cuda_boundary[r] = eff_boundary[r];
                            }
                        }
                        brl_batch_ok = beryl::cuda::lowrank_adapter_configure_batch(
                            cuda_slots.data(), cuda_boundary.data(), static_cast<int64_t>(rows), nullptr);
                        if (brl_batch_ok) {
                            state.cuda_brl_configured = (rows == state.full_batch_rows);
                            state.cuda_brl_configured_dev = attr.device;
                        }
                    }

                    if (brl_batch_ok) {
                        if (tv->type == kGgmlTypeF32) {
                            beryl::cuda::lowrank_adapter_apply_f32(static_cast<float*>(data), layer, half,
                                                                   static_cast<int64_t>(rows), embd_i64, nullptr);
                        } else if (tv->type == kGgmlTypeF16) {
                            beryl::cuda::lowrank_adapter_apply_f16(static_cast<uint16_t*>(data), layer, half,
                                                                   static_cast<int64_t>(rows), embd_i64, nullptr);
                        } else {
                            beryl::cuda::lowrank_adapter_apply_bf16(static_cast<uint16_t*>(data), layer, half,
                                                                    static_cast<int64_t>(rows), embd_i64, nullptr);
                        }
                        brl_done = true;
                        launched_cuda_kernel = true;
                    }
                }

                if (launched_cuda_kernel) {
                    cudaStreamSynchronize(nullptr);
                    ++state.cuda_applied;
                }
            }
            if (bop_done && residual_done && brl_done) {
                ++state.sites_applied;
                return true;
            }
        }
    }
#endif

    // Host zero-copy in-place path: unified order BOP1 (read-only) -> BGA/BGX3 -> BRL1 (route + write).
    if (is_host && data) {
        if (!bop_done) {
            observe_bop_dispatch(data, tv->type, rows, *sc, site, eff_tg, state.bop_scores,
                                 state.bop_observed, row_to_batch_ptr);
        }
        size_t mod = 0u;
        if (!residual_done) {
            mod += apply_residual_dispatch(data, tv->type, rows, *sc, site, eff_tg, state.agg_accum,
                                           row_to_batch_ptr);
        }
        if (!brl_done) {
            if (need_brl_route) {
                observe_brl_route_dispatch(data, tv->type, rows, *sc, site, eff_tg, eff_brl_slots,
                                           eff_boundary, state.brl_route_accum, row_to_batch_ptr,
                                           state.sched_key);
            }
            if (need_brl_write) {
                mod += apply_brl_dispatch(data, tv->type, rows, *sc, site, eff_tg, eff_brl_slots,
                                          state.sched_key);
            }
        }
        ++state.sites_applied;
        state.rows_modified += mod;
        return true;
    }

    // Universal device fallback (Metal / Vulkan / ROCm / SYCL / mixed offload):
    // Unified order BOP1 -> BGA/BGX3 -> BRL1 (route + write); tensor_set ONLY if mod > 0 (strict 0-ULP).
    if (g_ggml.tensor_get && g_ggml.nbytes) {
        const size_t nb = g_ggml.nbytes(t);
        if (nb == 0u) return true;
        if (state.scratch.size() < nb) state.scratch.resize(nb);
        g_ggml.tensor_get(t, state.scratch.data(), 0u, nb);

        if (!bop_done) {
            observe_bop_dispatch(state.scratch.data(), tv->type, rows, *sc, site, eff_tg, state.bop_scores,
                                 state.bop_observed, row_to_batch_ptr);
        }
        size_t mod = 0u;
        if (!residual_done) {
            mod += apply_residual_dispatch(state.scratch.data(), tv->type, rows, *sc, site, eff_tg,
                                           state.agg_accum, row_to_batch_ptr);
        }
        if (!brl_done) {
            if (need_brl_route) {
                observe_brl_route_dispatch(state.scratch.data(), tv->type, rows, *sc, site, eff_tg,
                                           eff_brl_slots, eff_boundary, state.brl_route_accum,
                                           row_to_batch_ptr, state.sched_key);
            }
            if (need_brl_write) {
                mod += apply_brl_dispatch(state.scratch.data(), tv->type, rows, *sc, site, eff_tg,
                                          eff_brl_slots, state.sched_key);
            }
        }
        if (mod > 0u && g_ggml.tensor_set) {
            g_ggml.tensor_set(t, state.scratch.data(), 0u, nb);
        }
        ++state.sites_applied;
        state.rows_modified += mod;
    }
    (void) buf_name;
    return true;
}

void RuntimeEngine::apply_bop_logits_bias(struct ggml_tensor* t, ActiveEvalState& state) {
    const SidecarTable* sc = state.sidecar;
    if (!sc || !sc->has_bop || !t || state.think_end_id < 0 || !state.bop_observed || state.bop_scores.empty()) {
        return;
    }

    const auto* tv = reinterpret_cast<const GgmlTensorView*>(t);
    const int64_t n_vocab = tv->ne[0];
    if (n_vocab <= 0 || static_cast<int64_t>(state.think_end_id) >= n_vocab) return;
    if (tv->type != kGgmlTypeF32 && tv->type != kGgmlTypeF16 && tv->type != kGgmlTypeBF16) return;

    const int64_t total_elems = g_ggml.nelements ? g_ggml.nelements(t) : (tv->ne[0] * tv->ne[1]);
    if (total_elems <= 0 || (total_elems % n_vocab) != 0) return;
    const size_t n_out = static_cast<size_t>(total_elems / n_vocab);
    if (n_out == 0u) return;

    // If graph explicitly had an empty out_ids tensor, do not fabricate row mappings.
    if (state.has_out_ids_tensor && state.out_ids.empty()) return;

    const size_t n_batch = state.bop_scores.size();
    std::vector<float> out_biases(n_out, 0.0f);
    bool any_bias = false;

    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        auto& domain = g_sched_domains[state.sched_key];
        for (size_t o = 0u; o < n_out; ++o) {
            size_t batch_row = n_batch;
            if (!state.out_ids.empty() && o < state.out_ids.size()) {
                if (state.out_ids[o] >= 0 && static_cast<size_t>(state.out_ids[o]) < n_batch) {
                    batch_row = static_cast<size_t>(state.out_ids[o]);
                }
            } else if (n_out == n_batch) {
                batch_row = o;
            } else if (n_out == 1u && state.batch_ctx.segment_last_rows.size() == 1u) {
                batch_row = state.batch_ctx.segment_last_rows[0];
            } else if (n_out == state.batch_ctx.segment_last_rows.size()) {
                batch_row = state.batch_ctx.segment_last_rows[o];
            }
            if (batch_row >= n_batch) continue;

            const uint8_t tg = (batch_row < state.batch_ctx.token_gate.size())
                                   ? state.batch_ctx.token_gate[batch_row]
                                   : 0u;
            if ((tg & kGateEnable) == 0u) continue;
            const int32_t slot = (batch_row < state.batch_ctx.row_slots.size())
                                     ? state.batch_ctx.row_slots[batch_row]
                                     : -1;
            if (slot < 0) continue;

            auto& tracker = domain.slots[slot].overthink;
            if ((tg & kGateInThink) != 0u) {
                const float bias = tracker.step(state.bop_scores[batch_row], sc->bop.cfg);
                if (bias > 0.0f) {
                    out_biases[o] = bias;
                    any_bias = true;
                }
            } else if (tracker.think_toks > 0) {
                tracker.reset();
            }
        }
    }

    // Strict 0-ULP: never read or touch result_output when all biases are zero.
    if (!any_bias) return;

    void* data = g_ggml.get_data ? g_ggml.get_data(t) : nullptr;
    const bool is_host = (!tv->buffer) || (g_ggml.buffer_is_host && g_ggml.buffer_is_host(tv->buffer));
    const size_t vocab_sz = static_cast<size_t>(n_vocab);
    const size_t target_col = static_cast<size_t>(state.think_end_id);

    if (is_host && data) {
        for (size_t o = 0u; o < n_out; ++o) {
            const float bias = out_biases[o];
            if (!(bias > 0.0f)) continue;
            const size_t elem_idx = o * vocab_sz + target_col;
            if (tv->type == kGgmlTypeF32) {
                static_cast<float*>(data)[elem_idx] += bias;
            } else if (tv->type == kGgmlTypeF16) {
                auto* ptr = static_cast<uint16_t*>(data);
                ptr[elem_idx] = scalar_f32_to_f16(scalar_f16_to_f32(ptr[elem_idx]) + bias);
            } else if (tv->type == kGgmlTypeBF16) {
                auto* ptr = static_cast<uint16_t*>(data);
                ptr[elem_idx] = scalar_f32_to_bf16(scalar_bf16_to_f32(ptr[elem_idx]) + bias);
            }
            ++state.bop_biases_applied;
        }
        return;
    }

    if (g_ggml.tensor_get && g_ggml.tensor_set) {
        const size_t elem_bytes = (tv->type == kGgmlTypeF32) ? sizeof(float) : sizeof(uint16_t);
        for (size_t o = 0u; o < n_out; ++o) {
            const float bias = out_biases[o];
            if (!(bias > 0.0f)) continue;
            const size_t byte_off = (o * vocab_sz + target_col) * elem_bytes;
            if (tv->type == kGgmlTypeF32) {
                float val = 0.0f;
                g_ggml.tensor_get(t, &val, byte_off, sizeof(float));
                val += bias;
                g_ggml.tensor_set(t, &val, byte_off, sizeof(float));
            } else if (tv->type == kGgmlTypeF16) {
                uint16_t val = 0u;
                g_ggml.tensor_get(t, &val, byte_off, sizeof(uint16_t));
                val = scalar_f32_to_f16(scalar_f16_to_f32(val) + bias);
                g_ggml.tensor_set(t, &val, byte_off, sizeof(uint16_t));
            } else if (tv->type == kGgmlTypeBF16) {
                uint16_t val = 0u;
                g_ggml.tensor_get(t, &val, byte_off, sizeof(uint16_t));
                val = scalar_f32_to_bf16(scalar_bf16_to_f32(val) + bias);
                g_ggml.tensor_set(t, &val, byte_off, sizeof(uint16_t));
            }
            ++state.bop_biases_applied;
        }
    }
}

bool RuntimeEngine::eval_callback(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* state = static_cast<ActiveEvalState*>(user_data);
    if (!state) return true;

    const auto it = state->active_tensors.find(t);
    const bool is_site = (it != state->active_tensors.end());
    const bool is_logits = (state->result_output_tensor != nullptr && t == state->result_output_tensor);
    const bool beryl_need = is_site || is_logits;

    if (ask) {
        bool chained_need = false;
        if (state->chained_cb) {
            chained_need = state->chained_cb(t, true, state->chained_user_data);
        }
        return beryl_need || chained_need;
    }

    if (is_site) {
        instance().apply_tensor_inplace(t, it->second, *state);
    }
    if (is_logits) {
        instance().apply_bop_logits_bias(t, *state);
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

void beryl_llama_set_think_ids(int32_t start_id, int32_t end_id) {
    beryl::llama::RuntimeEngine::instance().set_think_ids(start_id, end_id);
}

void beryl_llama_set_token_gates(const uint8_t* gates, size_t n_tokens) {
    beryl::llama::RuntimeEngine::instance().set_token_gates(gates, n_tokens);
}

void beryl_llama_set_batch_meta(const int32_t* seq_ids,
                                const uint8_t* is_prompt_boundary,
                                const uint8_t* is_prefill,
                                size_t n_tokens) {
    beryl::llama::RuntimeEngine::instance().set_batch_meta(seq_ids, is_prompt_boundary, is_prefill, n_tokens);
}

void beryl_llama_reset_slot(uint32_t slot) {
    beryl::llama::RuntimeEngine::instance().reset_slot(slot);
}

void beryl_llama_reset_all_slots(void) {
    beryl::llama::RuntimeEngine::instance().reset_all_slots();
}

} // extern "C"
