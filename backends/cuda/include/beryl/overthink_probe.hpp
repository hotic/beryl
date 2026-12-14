// include/beryl/overthink_probe.hpp - read-only multi-site Fisher-LDA overthink detector + soft </think> logit bias.
//
// Evaluates lightweight dot(bo[t], w_i) probes across selected sublayer writes (default: ATTN-only half=0, leaving all
// transformer activations 0-ULP untouched and preserving MoE comb_def fusion). Accumulates a per-token overthink z-score
// into pinned host memory, advances a deterministic EMA + consecutive-streak controller strictly inside <think>, and
// applies a bounded soft logit bias ONLY to the </think> token when sustained overthinking is detected.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace beryl::cuda {

constexpr uint32_t kBopMagic = 0x31504F42u;  // "BOP1"
constexpr int kBopMaxProbes = 16;
constexpr int kBopMaxTokens = 256;

struct OverthinkProbeSpec {
    int32_t layer = 0;
    int32_t half = 0;      // 0 = ATTN/GDN (read-only, zero comb_def impact), 1 = MoE
    float mu = 0.0f;       // valid_think projection mean
    float inv_sd = 1.0f;   // 1 / (valid_think_sd * n_probes) so sum across sites == mean z-score
};

struct OverthinkCfg {
    float ema_alpha = 0.15f;       // EMA smoothing factor in (0, 1]
    float thresh = 1.80f;          // EMA z-score threshold to count as overthinking
    float k_consec = 16.0f;        // consecutive tokens above thresh before nudging begins
    float min_think_toks = 128.0f; // warmup grace tokens inside <think> before detector activates
    float bias_init = 3.0f;        // initial soft logit nudge on </think>
    float bias_step = 0.25f;       // additional soft bias per excess token
    float max_bias = 20.0f;        // ceiling on soft </think> logit bias
    float decay_rate = 2.0f;       // streak decay when ema <= thresh
};

struct OverthinkTracker {
    int64_t think_toks = 0;
    float ema = 0.0f;
    int32_t streak = 0;
    int32_t excess = 0;
};

struct OverthinkRowBias {
    float b[kBopMaxTokens] = {};
};

struct OverthinkProbeState {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int n_probes = 0;
    OverthinkCfg cfg{};
    bool hot_reload = false;
    std::vector<OverthinkProbeSpec> probes;
    std::vector<int> site_probe;  // size 2 * n_layers, -1 if inactive else probe index

    bool loaded() const { return n_layers > 0 && n_embd > 0 && n_probes > 0 && !site_probe.empty(); }
    bool covers(int64_t layer, int half) const {
        if (!loaded() || layer < 0 || layer >= n_layers || (half != 0 && half != 1)) return false;
        return site_probe[(size_t) (2 * layer + half)] >= 0;
    }
};

const OverthinkProbeState& overthink_probe();
/// Thread-safe snapshot of current controller configuration (safe under hot-reload).
OverthinkCfg overthink_probe_cfg();

bool overthink_probe_upload(const std::vector<OverthinkProbeSpec>& specs, const std::vector<float>& vecs,
                            int64_t n_layers, int64_t n_embd, const OverthinkCfg& cfg, std::string& err);
bool overthink_probe_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd,
                               std::string& err);
bool overthink_probe_load_env(int64_t n_layers, int64_t n_embd, std::string& err);
bool overthink_probe_replicate(std::string& err);
void overthink_probe_maybe_reload_cfg();

/// Deterministic single-token tracker advance; returns soft logit bias >= 0 to add to </think>.
float overthink_step(OverthinkTracker& st, float score, const OverthinkCfg& cfg);

/// Optional trace sink (BERYL_OVERTHINK_TRACE=<path>) for inspecting live score/EMA/bias curves.
bool overthink_trace_enabled();
void overthink_trace_write(int64_t pos, float score, const OverthinkTracker& st, float bias, int32_t tok);

/// Reset per-window device score accumulator d_scores[0..n_tokens-1] = 0 (pass verifier-owned d_scores to avoid A/B races).
void overthink_probe_reset(int n_tokens, void* stream, float* d_scores = nullptr);
/// Read-only projection at (layer, half): d_scores[t] += inv_sd * (dot(bo[t], w) - mu).
void overthink_probe_accum(const float* bo, int64_t layer, int half, int n_tokens, int64_t n_embd, void* stream, float* d_scores = nullptr);
/// Copy d_scores[0..n_tokens-1] into pinned mapped host buffer m_scores[0..n_tokens-1].
void overthink_probe_publish(float* m_scores, int n_tokens, void* stream, const float* d_scores = nullptr);
/// Add row_bias.b[t] ONLY to logits[t * n_vocab + target_id] for rows with non-zero bias.
/// Pass a stream/verifier-owned device buffer `saved_logits` (>= n_tokens floats) to prevent cross-stream races.
void overthink_probe_add_bias(float* logits, int n_tokens, int64_t n_vocab, int32_t target_id,
                              const OverthinkRowBias& row_bias, void* stream, float* saved_logits = nullptr);
/// Restore the exact 0-ULP pre-bias logits saved by the matching overthink_probe_add_bias call using the same `saved_logits`.
void overthink_probe_restore_bias(float* logits, int n_tokens, int64_t n_vocab, int32_t target_id,
                                  const OverthinkRowBias& row_bias, void* stream, const float* saved_logits = nullptr);

void overthink_probe_reset_all();

}  // namespace beryl::cuda
