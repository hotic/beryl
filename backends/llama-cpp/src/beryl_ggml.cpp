#include "beryl_llama/beryl_ggml.hpp"

#include <beryl_common/bga_wire.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#include <unordered_set>

#ifdef BERYL_LLAMA_ENABLE_CUDA
#include "beryl/gated_activation.hpp"
#include <cuda_runtime.h>
#endif

namespace beryl::llama {
namespace {

inline bool env_bool(const char* name, bool def = false) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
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
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    struct RestoreDev {
        bool active;
        int dev;
        ~RestoreDev() { if (active) (void) cudaSetDevice(dev); }
    } restore_guard{has_prev && prev_dev != dev, prev_dev};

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

ResolvedGraphPlan resolve_graph_nodes(const void* const* nodes, int n_nodes, TensorNameFn get_name_fn,
                                      uint32_t expected_layers, uint32_t expected_embd) {
    ResolvedGraphPlan plan;
    if (!nodes || n_nodes <= 0 || !get_name_fn) return plan;

    uint32_t max_layer = 0u;
    bool saw_layer = false;
    uint32_t embd = expected_embd;

    std::unordered_map<uint32_t, const GgmlTensorView*> ffn_inp_nodes;
    std::unordered_map<uint32_t, const GgmlTensorView*> l_out_nodes;
    std::unordered_map<uint32_t, const GgmlTensorView*> site_to_tensor;
    std::unordered_set<uint32_t> mapped_sites;
    std::unordered_set<uint32_t> post_norm_sites;
    std::unordered_set<const void*> residual_ptrs;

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
             prefix == "ffn_out" || prefix == "ffn_moe_out" || prefix == "ffn_post_norm" ||
             prefix == "attn_out" || prefix == "attn_output" || prefix == "attn_post_norm" ||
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
                // Upstream Gemma 2 style: cb(cur, "attn_post_norm", -1) without layer suffix.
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
                // Upstream Gemma 2 style: cb(cur, "ffn_post_norm", -1) supersedes pre-norm ffn_out-il!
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
            // Mandatory fail-closed invariant: never fall back to stock inference silently when
            // BERYL_BGA_PATH / BERYL_BGA_MAP points to a corrupt or unsupported (.bop/.brl) artifact.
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
