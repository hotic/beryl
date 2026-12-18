#pragma once

// Portable Beryl BGA v1 / v2 / v3 (BGX3) + BOP1 + BRL1 runtime backend for llama.cpp, ggml, and Ollama.
// Works both via zero-fork LD_PRELOAD / DYLD_INSERT_LIBRARIES interposition and direct
// llama_context_params::cb_eval embedding without modifying upstream llama.cpp source.

#include <beryl_common/bga_wire.hpp>

#include <cstddef>
#include <cstdint>
#include <mutex>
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
constexpr uint32_t kBgaFlagHasBop = 1u << 3;
constexpr uint32_t kBgaFlagHasBrl = 1u << 4;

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
// Dynamic loaders resolve ggml_get_name / ggml_get_data / ggml_nbytes / ggml_nelements at runtime.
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
constexpr int32_t kGgmlTypeI32 = 26;
constexpr int32_t kGgmlTypeBF16 = 30;

struct SidecarTable {
    std::string path;
    uint32_t version = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_axes = 0;
    uint32_t flags = 0;
    uint32_t gen = 1;
    uint32_t axis_modes = 0;
    uint32_t stage_masks = kStageMasksAll;
    bool has_agg_gates = false;

    bool has_residual = false;
    bool has_bop = false;
    bool has_brl = false;

    std::vector<float> params4;               // [2*L, A, 4] = (w, c, floor, thresh)
    std::vector<float> dir_v;                 // [2*L, A, N]
    std::vector<float> det_v;                 // [2*L, A, N] (empty if !has_det)
    std::vector<float> agg_cfg;               // [2*L, A, 4] = (flags_f, mu, inv_sd, agg_thresh)
    std::vector<uint8_t> residual_active_site; // [2*L] directional/BGX3 sites
    std::vector<uint8_t> bop_active_site;      // [2*L] read-only BOP1 probe sites
    std::vector<int32_t> brl_site_block;       // [2*L] index into brl.blocks or -1
    std::vector<int32_t> brl_site_route;       // [2*L] index into brl.route_probe.sites or -1
    std::vector<uint8_t> active_site;          // [2*L] union of BGA + BOP1 + BRL1 active sites

    beryl::common::ParsedBop1 bop;
    beryl::common::ParsedBrl1 brl;
    std::vector<uint8_t> brl_raw_bytes;       // verbatim BRL1 chunk for CUDA fast path upload

    [[nodiscard]] uint32_t n_sites() const noexcept { return 2u * n_layers; }
    [[nodiscard]] bool has_det() const noexcept {
        return has_residual && (flags & kBgaFlagHasDet) != 0u && !det_v.empty();
    }
    [[nodiscard]] bool site_active(uint32_t site) const noexcept {
        return site < active_site.size() && active_site[site] != 0u;
    }
    [[nodiscard]] bool site_has_residual(uint32_t site) const noexcept {
        return has_residual && site < residual_active_site.size() && residual_active_site[site] != 0u;
    }
    [[nodiscard]] bool site_has_bop(uint32_t site) const noexcept {
        return has_bop && site < bop_active_site.size() && bop_active_site[site] != 0u;
    }
    [[nodiscard]] int32_t site_brl_block(uint32_t site) const noexcept {
        return (has_brl && site < brl_site_block.size()) ? brl_site_block[site] : -1;
    }
    [[nodiscard]] int32_t site_brl_route(uint32_t site) const noexcept {
        return (has_brl && site < brl_site_route.size()) ? brl_site_route[site] : -1;
    }
};

// Load and validate a single-format `.bga` container (any combination of BGA v1-v3, BOP1, BRL1).
bool load_bga_file(const std::string& path, SidecarTable& out, std::string& err);

// CPU reference / host in-place BGX3 executors.
// Returns the number of token rows modified; unmodified rows are strictly 0-ULP bitwise untouched.
size_t apply_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum);
size_t apply_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum);
size_t apply_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                       const uint8_t* token_gate, std::vector<float>& agg_accum);

// Read-only BOP1 overthinking probe observers (strictly 0-ULP: never writes to y).
void observe_bop_site_f32(const float* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, std::vector<float>& bop_scores);
void observe_bop_site_f16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, std::vector<float>& bop_scores);
void observe_bop_site_bf16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, std::vector<float>& bop_scores);

// Read-only BRL1 AutoRoute observers: accumulates boundary scores across route sites (with optional
// row_to_batch gather/scatter across get_rows() row slicing) and latches slot_latched[slot] at the final route site.
void observe_brl_route_f32(const float* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                           std::unordered_map<int32_t, bool>& slot_latched,
                           const std::vector<size_t>* row_to_batch = nullptr);
void observe_brl_route_f16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                           std::unordered_map<int32_t, bool>& slot_latched,
                           const std::vector<size_t>* row_to_batch = nullptr);
void observe_brl_route_bf16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                            const uint8_t* token_gate, const int32_t* brl_row_slots,
                            const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                            std::unordered_map<int32_t, bool>& slot_latched,
                            const std::vector<size_t>* row_to_batch = nullptr);

// CPU reference / host in-place BRL1 write executors (OP_LOWRANK_SILU + OP_ORTHO_ROT).
// Preserves 0-ULP (including -0.0) on disabled/unlatched/non-boundary-prefill rows and zero-delta coordinates.
size_t apply_brl_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, const int32_t* brl_row_slots,
                          const std::unordered_map<int32_t, bool>* slot_latched);
size_t apply_brl_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, const int32_t* brl_row_slots,
                          const std::unordered_map<int32_t, bool>* slot_latched);
size_t apply_brl_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const std::unordered_map<int32_t, bool>* slot_latched);

// Per-slot persistent state across forward passes (scoped per ggml_backend_sched).
struct SlotTrackingState {
    bool in_think = false;
    bool brl_latched = false;
    int32_t last_pos = -1;
    uint64_t last_use_seq = 0;
    beryl::common::OverthinkTrackerState overthink{};
};

// Optional explicit per-token batch metadata injected by embedders via beryl_llama_set_batch_meta().
struct ExplicitBatchMeta {
    std::vector<int32_t> seq_ids;
    std::vector<uint8_t> is_prompt_boundary;
    std::vector<uint8_t> is_prefill;
    size_t n_tokens = 0u;

    [[nodiscard]] bool empty() const noexcept { return n_tokens == 0u; }
};

// Resolved per-batch routing metadata built from inp_pos / inp_tokens / out_ids / ExplicitBatchMeta.
struct GraphBatchContext {
    std::vector<uint8_t> token_gate;       // [rows]
    std::vector<int32_t> row_slots;        // [rows] logical slot ID per token (BOP1 / <think>)
    std::vector<int32_t> brl_row_slots;    // [rows] BRL1 slot ID (-1 on non-boundary prefill body & disabled rows)
    std::vector<uint8_t> row_is_boundary;  // [rows] 1 on prompt-boundary last token (<=1 per slot), 0 otherwise
    std::vector<size_t> segment_last_rows; // last batch row index of each segment
    std::vector<int32_t> reset_slots;      // slots cleared/reset in this batch (need CUDA latch reset)
};

// Build default [rows] TokenGate array for prefill (rows > 1: [0..rows-2]=PREFILL, last=ANSWER/THINK)
// or single-token decode (rows == 1: ANSWER/THINK).
void build_default_token_gate(size_t rows, bool in_think, std::vector<uint8_t>& out);

// Build continuous-batching-aware per-token gates, slot IDs, BRL1 slot masks, and prompt boundaries.
// Falls back cleanly to build_default_token_gate() when inp_pos and ExplicitBatchMeta are unavailable.
void build_graph_token_gates(size_t rows,
                             const int32_t* inp_pos, size_t n_pos,
                             const int32_t* inp_tokens, size_t n_tokens,
                             const int32_t* inp_out_ids, size_t n_out_ids,
                             bool default_in_think,
                             int32_t think_start_id, int32_t think_end_id,
                             const uint8_t* custom_gates, size_t n_custom_gates,
                             std::unordered_map<int32_t, SlotTrackingState>& slot_states,
                             uint64_t& use_counter,
                             GraphBatchContext& out,
                             bool has_out_ids_tensor = false,
                             const ExplicitBatchMeta* batch_meta = nullptr);

// Graph topology resolution result for one ggml_cgraph execution.
struct ResolvedGraphPlan {
    uint32_t inferred_layers = 0;
    uint32_t inferred_embd = 0;
    // Map from ggml_tensor* to Beryl site index (2*layer + 0 for attn/SSM, 2*layer + 1 for FFN/MoE).
    std::unordered_map<const void*, uint32_t> tensor_to_site;
    const void* result_output_tensor = nullptr;
    const void* inp_tokens_tensor = nullptr;
    const void* inp_pos_tensor = nullptr;
    const void* inp_out_ids_tensor = nullptr;
    const void* full_batch_hint_tensor = nullptr;
};

// Inspect a list of graph nodes to infer (n_layers, n_embd), map sublayer output tensors to Beryl sites,
// and locate auxiliary batch metadata / logits output tensors.
using TensorNameFn = const char* (*)(const void* tensor);
ResolvedGraphPlan resolve_graph_nodes(const void* const* nodes, int n_nodes, TensorNameFn get_name_fn,
                                      uint32_t expected_layers = 0, uint32_t expected_embd = 0);

// Runtime manager holding loaded sidecars (BERYL_BGA_PATH / BERYL_BGA_MAP), hot-reload tracking,
// per-scheduler slot tracking state, and CUDA/host/fallback execution dispatch.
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
    void set_think_ids(int32_t start_id, int32_t end_id) noexcept;
    [[nodiscard]] int32_t think_start_id() const noexcept;
    [[nodiscard]] int32_t think_end_id() const noexcept;
    void set_token_gates(const uint8_t* gates, size_t n_tokens);
    void set_batch_meta(const int32_t* seq_ids, const uint8_t* is_prompt_boundary,
                        const uint8_t* is_prefill, size_t n_tokens);
    void reset_slot(uint32_t slot);
    void reset_sched_slots(const void* sched_key);
    void reset_all_slots();
    void maybe_reload();

    // Match the sidecar whose (n_layers, n_embd) matches the given graph geometry (nullptr if none).
    const SidecarTable* match_sidecar(uint32_t n_layers, uint32_t n_embd) const noexcept;

    // Per-graph evaluation context attached to ggml_backend_sched_set_eval_callback.
    struct ActiveEvalState {
        const SidecarTable* sidecar = nullptr;
        const void* sched_key = nullptr;
        std::unordered_map<const void*, uint32_t> active_tensors;
        const void* result_output_tensor = nullptr;
        const void* inp_tokens_tensor = nullptr;
        const void* inp_pos_tensor = nullptr;
        const void* inp_out_ids_tensor = nullptr;
        const void* full_batch_hint_tensor = nullptr;

        bool has_out_ids_tensor = false;
        std::vector<int32_t> inp_pos;
        std::vector<int32_t> inp_tokens;
        std::vector<int32_t> out_ids;
        std::vector<uint8_t> custom_gates;
        ExplicitBatchMeta batch_meta;
        GraphBatchContext batch_ctx;
        size_t full_batch_rows = 0;
        bool batch_ctx_built = false;

        bool brl_cuda_checked = false;
        bool allow_cuda_brl = false;
        int cuda_brl_device = -1;
        bool cuda_brl_configured = false;
        int cuda_brl_configured_dev = -1;
        uint64_t cuda_brl_reset_dev_mask = 0u;
        std::unique_lock<std::mutex> cuda_eval_lock;

        std::vector<float> agg_accum;
        std::vector<float> bop_scores;
        bool bop_observed = false;
        std::vector<float> brl_route_accum;
        std::vector<uint8_t> token_gate;
        std::vector<uint8_t> scratch;
        bool in_think = false;
        int32_t think_start_id = -1;
        int32_t think_end_id = -1;
        bool trace = false;
        uint64_t sites_applied = 0;
        uint64_t cuda_applied = 0;
        uint64_t rows_modified = 0;
        uint64_t bop_biases_applied = 0;
        bool (*chained_cb)(struct ggml_tensor*, bool, void*) = nullptr;
        void* chained_user_data = nullptr;
    };

    bool prepare_graph_eval(struct ggml_cgraph* graph, ActiveEvalState& state,
                            const void* sched_key = nullptr);
    void finish_graph_eval(ActiveEvalState& state);

    // ggml_backend_sched_eval_callback compatible entry point.
    static bool eval_callback(struct ggml_tensor* t, bool ask, void* user_data);

private:
    RuntimeEngine() = default;
    void ensure_batch_context(size_t rows, ActiveEvalState& state);
    void check_brl_cuda_eligibility(ActiveEvalState& state);
    bool apply_tensor_inplace(struct ggml_tensor* t, uint32_t site, ActiveEvalState& state);
    void apply_bop_logits_bias(struct ggml_tensor* t, ActiveEvalState& state);
};

} // namespace beryl::llama

extern "C" {
// C API for direct llama.cpp embedders (e.g., attaching to llama_context_params::cb_eval).
int beryl_llama_init_from_env(void);
int beryl_llama_load_file(const char* path);
void beryl_llama_set_enabled(int enabled);
int beryl_llama_is_enabled(void);
void beryl_llama_set_in_think(int in_think);
void beryl_llama_set_think_ids(int32_t start_id, int32_t end_id);
void beryl_llama_set_token_gates(const uint8_t* gates, size_t n_tokens);
void beryl_llama_set_batch_meta(const int32_t* seq_ids,
                                const uint8_t* is_prompt_boundary,
                                const uint8_t* is_prefill,
                                size_t n_tokens);
void beryl_llama_reset_slot(uint32_t slot);
void beryl_llama_reset_all_slots(void);
}
