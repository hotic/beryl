#pragma once

// Pure C++20 public interface for the Apple Silicon Metal (MSL 3.1+) Beryl runtime.
// Supports full `.bga` containers: BGA1-3/BGX3 directional & spherical steering,
// BOP1 read-only overthinking probes, and BRL1 low-rank subspace + AutoRoute blocks.
#include "beryl_metal/bga_abi.h"
#include "bga_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace beryl::metal {

enum class ActivationDtype : uint32_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
};

struct MetalRuntimeConfig {
  std::string shader_path;           // Optional override path to beryl_bga.metal
  std::string include_dir;           // Optional include directory containing beryl_metal/bga_abi.h
  std::string metallib_path;         // Optional precompiled .metallib path
  void *mtl_device = nullptr;        // Optional borrowed id<MTLDevice>
  void *mtl_command_queue = nullptr; // Optional borrowed id<MTLCommandQueue>
  uint32_t max_tokens = 16384;       // Capacity for shared per-token buffers
  uint32_t max_slots = 4096;         // Capacity for BRL1 concurrent request slots
};

// RAII wrapper for a Metal MTLResourceStorageModeShared buffer accessible from pure C++.
class SharedBuffer {
 public:
  SharedBuffer() noexcept = default;
  ~SharedBuffer();
  SharedBuffer(const SharedBuffer &) = delete;
  SharedBuffer &operator=(const SharedBuffer &) = delete;
  SharedBuffer(SharedBuffer &&other) noexcept;
  SharedBuffer &operator=(SharedBuffer &&other) noexcept;

  [[nodiscard]] void *contents() const noexcept;
  [[nodiscard]] void *mtl_buffer() const noexcept; // borrowed id<MTLBuffer>
  [[nodiscard]] uint64_t size_bytes() const noexcept;
  [[nodiscard]] explicit operator bool() const noexcept { return impl_ != nullptr; }

 private:
  friend class MetalRuntime;
  struct Impl;
  Impl *impl_ = nullptr;
};

class MetalRuntime {
 public:
  explicit MetalRuntime(const MetalRuntimeConfig &config = {});
  ~MetalRuntime();
  MetalRuntime(const MetalRuntime &) = delete;
  MetalRuntime &operator=(const MetalRuntime &) = delete;
  MetalRuntime(MetalRuntime &&) noexcept;
  MetalRuntime &operator=(MetalRuntime &&) noexcept;

  [[nodiscard]] std::string device_name() const;
  [[nodiscard]] void *mtl_device() const noexcept;        // borrowed id<MTLDevice>
  [[nodiscard]] void *mtl_command_queue() const noexcept; // borrowed id<MTLCommandQueue>

  [[nodiscard]] SharedBuffer allocate_shared_buffer(uint64_t bytes) const;
  [[nodiscard]] SharedBuffer allocate_shared_buffer(const void *data, uint64_t bytes) const;

  // Upload a parsed HostBgaTable (or load directly from a `.bga` file) into shared Metal buffers.
  void load_table(const HostBgaTable &table);
  void load_bga_file(const std::string &path, uint32_t expected_layers = 0,
                     uint32_t expected_hidden = 0);

  [[nodiscard]] const HostBgaTable &table() const noexcept;
  [[nodiscard]] bool has_residual() const noexcept;
  [[nodiscard]] bool has_bop() const noexcept;
  [[nodiscard]] bool has_brl() const noexcept;
  [[nodiscard]] bool site_active(uint32_t site) const noexcept;

  // Zero BGX3 cross-layer consensus accumulators (optional; first tap overwrites automatically).
  void reset_bga_agg();

  // Apply BGA1-3 / BGX3 steering in-place on `branch_mtl_buffer` (zero-copy).
  // When `command_buffer` is nullptr, submits on the internal queue and waits until completed.
  void apply_bga(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows, uint32_t site,
                 ActivationDtype dtype, const uint8_t *token_gate = nullptr,
                 void *command_buffer = nullptr);

  // Strictly read-only BOP1 observation on `branch_mtl_buffer` (0-ULP on branch).
  void observe_bop(const void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows,
                   uint32_t site, ActivationDtype dtype, void *command_buffer = nullptr);

  // Unified-memory pointer to the latest BOP1 per-row z-scores (`rows` entries after sync).
  [[nodiscard]] const float *bop_scores() const noexcept;
  [[nodiscard]] uint32_t bop_last_rows() const noexcept;

  // Step per-request OverthinkTrackerState using GPU `bop_scores()` and add soft bias ONLY to
  // `logits[row * vocab_size + think_end_id]`. Rows with empty `req_ids[row]` or `!in_think[row]`
  // remain strictly 0-ULP untouched. Returns applied bias per row.
  std::vector<float> step_bop_logits(float *logits, uint32_t rows, uint32_t vocab_size,
                                     int32_t think_end_id,
                                     const std::vector<std::string> &req_ids,
                                     const std::vector<uint8_t> &in_think);

  // Single-request overload using an explicit tracker and z-score.
  float step_bop_logits(float *logits, uint32_t vocab_size, int32_t think_end_id,
                        beryl::common::OverthinkTrackerState &tracker, bool in_think,
                        float z_score) const;

  [[nodiscard]] const beryl::common::OverthinkTrackerState *
  find_bop_tracker(const std::string &req_id) const noexcept;

  // Configure per-row BRL1 request slots and prompt-boundary flags for the upcoming forward step.
  // Empty `row_req_ids[i]` maps to slot -1 (strict 0-ULP bypass for disabled / prompt-body rows).
  std::vector<int32_t> configure_brl_batch(const std::vector<std::string> &row_req_ids,
                                           const std::vector<uint8_t> &row_is_boundary);

  // Low-level slot configuration for engines managing request slots externally.
  void configure_brl_batch_slots(const int32_t *row_slots, const uint8_t *row_is_boundary,
                                 uint32_t rows);

  // Execute read-only BRL1 AutoRoute probing and/or fused low-rank write at `site`.
  void apply_brl(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows, uint32_t site,
                 ActivationDtype dtype, void *command_buffer = nullptr);

  // Execute the full `.bga` pipeline at `site` in canonical order: BOP1 -> BGA -> BRL1.
  void apply_site(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows, uint32_t site,
                  ActivationDtype dtype, const uint8_t *token_gate = nullptr,
                  void *command_buffer = nullptr);

  // Request lifecycle and BRL1 state inspection helpers.
  // When async command buffers are in flight, finish_request defers slot clearing/recycling
  // until the last in-flight batch completes; reset_all_requests fails closed while in flight.
  void finish_request(const std::string &req_id);
  void reset_all_requests();
  [[nodiscard]] uint64_t in_flight_async_batches() const noexcept;
  [[nodiscard]] int32_t brl_request_slot(const std::string &req_id) const noexcept;
  [[nodiscard]] int32_t brl_slot_latched(int32_t slot) const noexcept;
  void set_brl_slot_latched(int32_t slot, int32_t value);
  [[nodiscard]] const float *brl_route_scores() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace beryl::metal
