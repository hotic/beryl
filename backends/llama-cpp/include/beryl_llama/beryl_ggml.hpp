#pragma once

// Portable Beryl BGA v1 / v2 / v3 (BGX3) runtime backend for llama.cpp, ggml, and Ollama.
// Works both via zero-fork LD_PRELOAD / DYLD_INSERT_LIBRARIES interposition and direct
// llama_context_params::cb_eval embedding without modifying upstream llama.cpp source.

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_tensor;
struct ggml_cgraph;
struct ggml_backend_sched;

namespace beryl::llama {

constexpr uint32_t kBgaMagicV1 = 0x31414742u;    // "BGA1"
constexpr uint32_t kBgaMagicV2 = 0x32414742u;    // "BGA2"
constexpr uint32_t kBgaMagicV3 = 0x33414742u;    // "BGA3"
constexpr uint32_t kBgaExtMagicV3 = 0x33584742u; // "BGX3"
constexpr uint32_t kBgaExtVersion = 1u;

constexpr uint32_t kBgaMaxAxes = 8u;

constexpr uint32_t kBgaFlagHasDet = 1u << 0;
constexpr uint32_t kBgaFlagGateRelu = 1u << 1;
constexpr uint32_t kBgaFlagHasExt = 1u << 2;

constexpr uint8_t kGateEnable = 0x01u;
constexpr uint8_t kGateInThink = 0x02u;
constexpr uint8_t kGateInPrefill = 0x04u;
constexpr uint8_t kGateInAnswer = 0x08u;

constexpr uint32_t kStagePrefill = 0x01u;
constexpr uint32_t kStageThink = 0x02u;
constexpr uint32_t kStageAnswer = 0x04u;
constexpr uint32_t kStageAll = 0x07u;
constexpr uint32_t kStageMasksAll = 0x77777777u;

constexpr uint32_t kAggIsTap = 1u << 0;
constexpr uint32_t kAggIsFirst = 1u << 1;
constexpr uint32_t kAggReqCons = 1u << 2;

// Minimal ABI-stable view matching ggml_tensor's public header layout across ggml 0.13..0.27+.
// Dynamic loaders resolve ggml_get_name / ggml_get_data / ggml_nbytes / ggml_nelements via dlsym.
struct GgmlTensorView {
    int32_t type;
    void* buffer;
    int64_t ne[4];
    size_t nb[4];
    int32_t op;
    int32_t op_params[16];
    int32_t flags;
    GgmlTensorView* src[10];
};

constexpr int32_t kGgmlTypeF32 = 0;
constexpr int32_t kGgmlTypeF16 = 1;
constexpr int32_t kGgmlTypeBF16 = 30;

struct SidecarTable {
    std::string path;
    uint32_t version = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_axes = 1;
    uint32_t flags = 0;
    uint32_t gen = 1;
    uint32_t axis_modes = 0;
    uint32_t stage_masks = kStageMasksAll;
    bool has_agg_gates = false;

    std::vector<float> params4;       // [2*L, A, 4] = (w, c, floor, thresh)
    std::vector<float> dir_v;         // [2*L, A, N]
    std::vector<float> det_v;         // [2*L, A, N] (empty if !has_det)
    std::vector<float> agg_cfg;       // [2*L, A, 4] = (flags_f, mu, inv_sd, agg_thresh)
    std::vector<uint8_t> active_site; // [2*L]

    [[nodiscard]] uint32_t n_sites() const noexcept { return 2u * n_layers; }
    [[nodiscard]] bool has_det() const noexcept { return (flags & kBgaFlagHasDet) != 0u && !det_v.empty(); }
    [[nodiscard]] bool site_active(uint32_t site) const noexcept {
        return site < active_site.size() && active_site[site] != 0u;
    }
};

// Load and validate a BGA v1 / v2 / v3 (BGX3) sidecar file from disk.
bool load_bga_file(const std::string& path, SidecarTable& out, std::string& err);

// CPU reference / host in-place BGX3 executors.
// Returns the number of token rows modified; unmodified rows are strictly 0-ULP bitwise untouched.
size_t apply_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum);
size_t apply_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum);
size_t apply_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                       const uint8_t* token_gate, std::vector<float>& agg_accum);

// Build default [rows] TokenGate array for prefill (rows > 1: [0..rows-2]=PREFILL, last=ANSWER/THINK)
// or single-token decode (rows == 1: ANSWER/THINK).
void build_default_token_gate(size_t rows, bool in_think, std::vector<uint8_t>& out);

// Graph topology resolution result for one ggml_cgraph execution.
struct ResolvedGraphPlan {
    uint32_t inferred_layers = 0;
    uint32_t inferred_embd = 0;
    // Map from ggml_tensor* to Beryl site index (2*layer + 0 for attn/SSM, 2*layer + 1 for FFN/MoE).
    std::unordered_map<const void*, uint32_t> tensor_to_site;
};

// Inspect a list of graph nodes to infer (n_layers, n_embd) and map sublayer output tensors
// (both explicitly named `attn_out-<l>` / `ffn_out-<l>` and topology-inferred `ffn_inp-<l>` / `l_out-<l>`
// residual-add operands) to Beryl site indices.
using TensorNameFn = const char* (*)(const void* tensor);
ResolvedGraphPlan resolve_graph_nodes(const void* const* nodes, int n_nodes, TensorNameFn get_name_fn,
                                      uint32_t expected_layers = 0, uint32_t expected_embd = 0);

// Runtime manager holding loaded sidecars (BERYL_BGA_PATH / BERYL_BGA_MAP), hot-reload tracking,
// per-forward BGX3 accumulator state, and CUDA/host/fallback execution dispatch.
class RuntimeEngine {
public:
    static RuntimeEngine& instance();

    // Load sidecar(s) from BERYL_BGA_PATH and/or BERYL_BGA_MAP (idempotent; no-op if unset).
    void init_from_env();
    bool load_single_file(const std::string& path, std::string& err);
    void clear();

    [[nodiscard]] bool has_any_sidecar() const noexcept;
    [[nodiscard]] bool enabled() const noexcept;
    void set_enabled(bool on) noexcept;
    void set_in_think(bool on) noexcept;
    void maybe_reload();

    // Match the sidecar whose (n_layers, n_embd) matches the given graph geometry (nullptr if none).
    const SidecarTable* match_sidecar(uint32_t n_layers, uint32_t n_embd) const noexcept;

    // Prepare active site map for an upcoming graph compute; returns nullptr if no active sites.
    struct ActiveEvalState {
        const SidecarTable* sidecar = nullptr;
        std::unordered_map<const void*, uint32_t> active_tensors;
        std::vector<float> agg_accum;
        std::vector<uint8_t> token_gate;
        std::vector<uint8_t> scratch;
        bool in_think = false;
        bool trace = false;
        uint64_t sites_applied = 0;
        uint64_t cuda_applied = 0;
        uint64_t rows_modified = 0;
        bool (*chained_cb)(struct ggml_tensor*, bool, void*) = nullptr;
        void* chained_user_data = nullptr;
    };

    bool prepare_graph_eval(struct ggml_cgraph* graph, ActiveEvalState& state);

    // ggml_backend_sched_eval_callback compatible entry point.
    static bool eval_callback(struct ggml_tensor* t, bool ask, void* user_data);

private:
    RuntimeEngine() = default;
    bool apply_tensor_inplace(struct ggml_tensor* t, uint32_t site, ActiveEvalState& state);
};

} // namespace beryl::llama

extern "C" {
// C API for direct llama.cpp embedders (e.g., attaching to llama_context_params::cb_eval).
int beryl_llama_init_from_env(void);
int beryl_llama_load_file(const char* path);
void beryl_llama_set_enabled(int enabled);
int beryl_llama_is_enabled(void);
void beryl_llama_set_in_think(int in_think);
}
