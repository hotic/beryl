#pragma once

// Engine-agnostic host loader for full `.bga` containers (BGA v1-v3 / BGX3 + BOP1 + BRL1)
// targeting Apple Silicon Metal buffers.
#include "beryl_metal/bga_abi.h"

#include <beryl_common/bga_wire.hpp>

#include <cstddef>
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

  bool has_residual = false;
  bool has_bop = false;
  bool has_brl = false;

  // Contiguous 16-byte-aligned backing slab ready for single-allocation MTLBuffer copy
  // (populated when `has_residual` is true; empty for tail-only BOP1/BRL1 containers).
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
  std::vector<uint8_t> active_sites;     // union of BGA / BOP1 / BRL1 (route + write)
  std::vector<uint8_t> bga_active_sites; // BGA1-3 / BGX3 sites only

  beryl::common::ParsedBop1 bop;
  beryl::common::ParsedBrl1 brl;

  [[nodiscard]] bool has_det() const noexcept {
    return has_residual && (flags & BERYL_BGA_FLAG_HAS_DET) != 0u;
  }
  [[nodiscard]] bool site_active(uint32_t site) const noexcept {
    return site < active_sites.size() && active_sites[site] != 0u;
  }
  [[nodiscard]] bool bga_site_active(uint32_t site) const noexcept {
    return has_residual && site < bga_active_sites.size() && bga_active_sites[site] != 0u;
  }
  [[nodiscard]] bool bop_site_active(uint32_t site) const noexcept {
    if (!has_bop) return false;
    for (const auto &sp : bop.specs) {
      if (sp.site() == site) return true;
    }
    return false;
  }
  [[nodiscard]] bool brl_site_active(uint32_t site) const noexcept {
    if (!has_brl) return false;
    if (brl.has_route_probe) {
      for (uint32_t rs : brl.route_probe.sites) {
        if (rs == site) return true;
      }
    }
    for (const auto &blk : brl.blocks) {
      if (blk.site == site) return true;
    }
    return false;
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

// Parse and validate a `.bga` container from memory into a Metal-ready host table.
// Supports directional-only, probe-only (BOP1), low-rank-only (BRL1), and 3-in-1 `.bga`.
// Throws std::runtime_error on malformed or dimension-mismatched payloads.
HostBgaTable load_bga_bytes(const uint8_t *data, size_t size, uint32_t expected_layers = 0,
                            uint32_t expected_hidden = 0, const std::string &source_label = {});

// Load and validate a `.bga` file (BGA v1-v3 / BGX3 + optional BOP1 / BRL1 chunks).
// Throws std::runtime_error on malformed or dimension-mismatched files.
HostBgaTable load_bga_file(const std::string &path, uint32_t expected_layers = 0,
                           uint32_t expected_hidden = 0);

} // namespace beryl::metal
