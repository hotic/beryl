#pragma once

// Engine-agnostic host loader for BGA v1 / v2 / v3 tables targeting Apple Silicon Metal buffers.
#include "beryl_metal/bga_abi.h"

#include <cstdint>
#include <string>
#include <vector>

namespace beryl::metal {

struct HostBgaTable {
  uint32_t version = 0;
  uint32_t layers = 0;
  uint32_t hidden = 0;
  uint32_t axes = 0;
  uint32_t flags = 0;
  uint32_t gen = 0;
  uint32_t axis_modes = 0;
  uint32_t stage_masks = BERYL_STAGE_MASKS_ALL;
  bool has_agg_gates = false;

  // Contiguous 16-byte-aligned backing slab ready for single-allocation MTLBuffer copy.
  std::vector<uint8_t> packed_storage;
  uint64_t params4_offset = 0;
  uint64_t params4_bytes = 0;
  uint64_t dir_offset = 0;
  uint64_t dir_bytes = 0;
  uint64_t det_offset = 0;
  uint64_t det_bytes = 0;
  uint64_t agg_cfg_offset = 0;
  uint64_t agg_cfg_bytes = 0;
  std::vector<float> agg_cfg; // optional [2*L*A*4] BGX3 cross-layer consensus table
  std::vector<uint8_t> active_sites;

  [[nodiscard]] bool has_det() const noexcept { return (flags & BERYL_BGA_FLAG_HAS_DET) != 0u; }
  [[nodiscard]] bool site_active(uint32_t site) const noexcept {
    return site < active_sites.size() && active_sites[site] != 0u;
  }

  [[nodiscard]] BerylBgaParams make_dispatch_params(uint32_t rows, uint32_t site,
                                                    bool use_token_gate = false) const noexcept {
    uint32_t ctrl = use_token_gate ? BERYL_BGA_CTRL_TOKEN_GATE : 0u;
    if (has_agg_gates) ctrl |= BERYL_BGA_CTRL_AGG_GATES;
    return BerylBgaParams{
        rows, hidden, site, axes, flags, axis_modes, ctrl, stage_masks,
    };
  }
};

// Load and validate a BGA v1 / v2 / v3 file into a 16-byte-aligned host slab.
// Throws std::runtime_error on malformed or dimension-mismatched files.
HostBgaTable load_bga_file(const std::string &path, uint32_t expected_layers = 0,
                           uint32_t expected_hidden = 0);

} // namespace beryl::metal
