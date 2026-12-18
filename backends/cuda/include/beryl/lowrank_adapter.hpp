// include/beryl/lowrank_adapter.hpp - CUDA runtime for embedded BRL1 low-rank residual adapters + AutoRoute.
//
// Concurrency & lifecycle invariants:
// - Valid request slot IDs are strictly in [0, kBrlMaxSlots); negative slots bypass (0-ULP), and
//   slot == kBrlMaxSlots is reserved as an internal sentinel.
// - Per-device fixed runtime buffers (row_slots, row_is_boundary, route_scores) assume at most one
//   in-flight forward pass per CUDA device at any time.
// - lowrank_adapter_load_*() and lowrank_adapter_reset() reallocate/free device tables and must only
//   be called at lifecycle boundaries after all previously captured CUDA Graphs referencing adapter
//   buffers have been retired and no forward passes are in flight.
// - lowrank_adapter_replicate() is idempotent when the current device already holds the current
//   adapter generation, preserving captured CUDA Graph pointers and live slot_latched state.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace beryl::cuda {

constexpr int64_t kBrlMaxTokens = 65536;
constexpr int64_t kBrlMaxSlots = 4096;

struct LowRankAdapterState {
    int64_t n_layers = 0;
    int64_t n_embd = 0;
    bool has_autoroute = false;
    std::vector<bool> active;  // size 2 * n_layers (route sites | write sites)
    bool loaded() const { return n_layers > 0 && n_embd > 0 && !active.empty(); }
    bool covers(int64_t layer, int half) const {
        if (!loaded() || layer < 0 || layer >= n_layers || (half != 0 && half != 1)) return false;
        return active[static_cast<size_t>(2 * layer + half)];
    }
};

const LowRankAdapterState& lowrank_adapter();
bool lowrank_adapter_load_bytes(const uint8_t* brl_bytes, size_t size,
                                int64_t expected_layers, int64_t expected_embd,
                                std::string& err);
bool lowrank_adapter_load_file(const std::string& bga_path,
                               int64_t expected_layers, int64_t expected_embd,
                               std::string& err);
bool lowrank_adapter_load_env(int64_t n_layers, int64_t n_embd, std::string& err);
bool lowrank_adapter_replicate(std::string& err);
void lowrank_adapter_set_enabled(bool on);
bool lowrank_adapter_enabled();
void lowrank_adapter_reset();

bool lowrank_adapter_configure_batch(const int32_t* host_row_slots,
                                     const uint8_t* host_row_is_boundary,
                                     int64_t T, void* stream = nullptr);
void lowrank_adapter_set_slot_latched(int32_t slot, int32_t latched, void* stream = nullptr);

void lowrank_adapter_apply_f32(float* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream);
void lowrank_adapter_apply_bf16(uint16_t* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream);
void lowrank_adapter_apply_f16(uint16_t* y, int64_t layer, int half, int64_t T, int64_t n_embd, void* stream);

}  // namespace beryl::cuda
