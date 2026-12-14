// include/beryl/entropy_probe.hpp - shallow residual-stream entropy probe for dynamic MoE Top-K shrinking.
//
// Reads a compact .bep ("BEP1") binary file configured via BERYL_ENTROPY_PROBE:
//   - At configured shallow probe site(s) (layer, half), computes dot(w, bo[t]) in registers.
//   - If dot(w, bo[t]) <= thresh (low-entropy autopilot token), reduces d_tok_k[t] = min(d_tok_k[t], k_low).
//   - At subsequent MoE routers, drops the lowest-weight (k - k_eff) experts (id=-1, weight=0) and renormalizes
//     the surviving k_eff weights to the original sum. High-entropy tokens (k_eff == k) remain 0-ULP untouched.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace beryl::cuda {

constexpr uint32_t kBepMagic = 0x31504542u;  // "BEP1"
constexpr int kBepMaxProbes = 8;
constexpr int kBepMaxTokens = 256;

struct EntropyProbeSpec {
    int32_t layer = -1;
    int32_t half = 0;   // 0 = attn/GDN bo, 1 = MoE bo
    int32_t k_low = 4;  // target Top-K when dot(w, bo) <= thresh
    float thresh = 0.0f;
};

struct EntropyProbeState {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    int n_probes = 0;
    int first_prune_layer = 1 << 30;
    std::vector<EntropyProbeSpec> probes;
    std::vector<int> site_probe;  // [2 * n_layers] -> probe index or -1

    bool loaded() const { return n_probes > 0 && n_layers > 0 && n_embd > 0; }
    bool covers(int64_t layer, int half) const {
        if (!loaded() || layer < 0 || layer >= n_layers || (half != 0 && half != 1)) return false;
        return site_probe[(size_t) (2 * layer + half)] >= 0;
    }
    bool prunes(int64_t layer) const { return loaded() && layer >= first_prune_layer; }
};

const EntropyProbeState& entropy_probe();

/// Upload probe specs and unit vectors [n_probes * n_embd] to the current CUDA device.
bool entropy_probe_upload(const std::vector<EntropyProbeSpec>& specs, const std::vector<float>& vecs,
                          int64_t n_layers, int64_t n_embd, std::string& err);

/// Load a BEP1 binary file from disk.
bool entropy_probe_load_file(const std::string& path, int64_t expected_layers, int64_t expected_embd, std::string& err);

/// If BERYL_ENTROPY_PROBE is set, load the file. No-op returning true when unset.
bool entropy_probe_load_env(int64_t n_layers, int64_t n_embd, std::string& err);

/// Replicate loaded probe tables onto the current CUDA device.
bool entropy_probe_replicate(std::string& err);

/// Reset per-token Top-K budget to full_k at the start of a decode window (pass verifier-owned d_tok_k to avoid A/B races).
void entropy_probe_reset(int n_tokens, int full_k, void* stream, int32_t* d_tok_k = nullptr);
/// Multi-stage layer-split handoff: publish d_tok_k[0..n_tokens-1] to portable mapped pinned memory.
void entropy_probe_publish_k(int32_t* m_tok_k, int n_tokens, void* stream, const int32_t* d_tok_k = nullptr);
/// Multi-stage layer-split handoff: load d_tok_k[0..n_tokens-1] from previous stage mapped pinned memory.
void entropy_probe_load_k(const int32_t* m_tok_k, int n_tokens, void* stream, int32_t* d_tok_k = nullptr);

/// Evaluate probe at (layer, half) on bo[n_tokens, n_embd] and shrink d_tok_k[t] on low-entropy tokens.
void entropy_probe_eval(const float* bo, int64_t layer, int half, int n_tokens, int64_t n_embd, void* stream, int32_t* d_tok_k = nullptr);

/// Prune router outputs (ids, weights)[n_tokens, k] to d_tok_k[t] per token, renormalizing surviving weights.
void entropy_probe_prune_topk(int32_t* ids, float* weights, int n_tokens, int k, void* stream, const int32_t* d_tok_k = nullptr);

/// Read cumulative device stats: [0]=router_tokens, [1]=pruned_tokens, [2]=entries_dropped, [3]=entries_total.
bool entropy_probe_read_stats(unsigned long long out4[4]);

/// Release all device allocations and reset state (unit tests).
void entropy_probe_reset_all();

}  // namespace beryl::cuda
