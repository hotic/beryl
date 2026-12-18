#include "bga_loader.hpp"

#include <cstring>
#include <stdexcept>

namespace beryl::metal {
namespace {

uint64_t align16(uint64_t bytes) noexcept { return (bytes + 15u) & ~uint64_t{15u}; }

HostBgaTable build_host_table(beryl::common::ParsedBgaFile &parsed,
                              const std::string &source_label) {
  HostBgaTable t;
  t.version = parsed.version;
  t.layers = parsed.n_layers;
  t.hidden = parsed.n_embd;
  t.axes = parsed.n_axes;
  t.flags = parsed.flags;
  t.gen = parsed.gen;
  t.axis_modes = parsed.axis_modes;
  t.stage_masks = parsed.stage_masks;
  t.has_agg_gates = parsed.has_agg_gates;
  t.has_residual = parsed.has_residual();

  const size_t n_sites = static_cast<size_t>(parsed.n_sites());
  t.bga_active_sites = parsed.active_site;
  if (t.bga_active_sites.size() < n_sites) {
    t.bga_active_sites.resize(n_sites, 0u);
  }
  t.active_sites = t.bga_active_sites;

  if (parsed.has_residual()) {
    const bool has_det = parsed.has_det();
    const uint64_t p4_bytes = parsed.params4.size() * sizeof(float);
    const uint64_t vec_bytes = parsed.dir_v.size() * sizeof(float);

    const uint64_t p4_off = 0u;
    const uint64_t dir_off = align16(p4_off + p4_bytes);
    const uint64_t det_off = align16(dir_off + vec_bytes);
    uint64_t total_bytes = has_det ? align16(det_off + vec_bytes) : align16(dir_off + vec_bytes);

    t.params4_offset = p4_off;
    t.params4_bytes = p4_bytes;
    t.dir_offset = dir_off;
    t.dir_bytes = vec_bytes;
    t.det_offset = has_det ? det_off : dir_off;
    t.det_bytes = vec_bytes;

    uint64_t agg_off = 0u;
    uint64_t agg_bytes = 0u;
    if (parsed.has_agg_gates && !parsed.agg_cfg.empty()) {
      agg_off = align16(total_bytes);
      agg_bytes = parsed.agg_cfg.size() * sizeof(float);
      total_bytes = align16(agg_off + agg_bytes);
    }

    // Pack all BGA arrays into one 16-byte-aligned slab for single-MTLBuffer upload.
    t.packed_storage.assign(static_cast<size_t>(total_bytes), 0u);
    if (p4_bytes > 0u) {
      std::memcpy(t.packed_storage.data() + p4_off, parsed.params4.data(),
                  static_cast<size_t>(p4_bytes));
    }
    if (vec_bytes > 0u) {
      std::memcpy(t.packed_storage.data() + dir_off, parsed.dir_v.data(),
                  static_cast<size_t>(vec_bytes));
      if (has_det) {
        std::memcpy(t.packed_storage.data() + det_off, parsed.det_v.data(),
                    static_cast<size_t>(vec_bytes));
      }
    }
    if (agg_bytes > 0u) {
      std::memcpy(t.packed_storage.data() + agg_off, parsed.agg_cfg.data(),
                  static_cast<size_t>(agg_bytes));
      t.agg_cfg_offset = agg_off;
      t.agg_cfg_bytes = agg_bytes;
    }
    t.agg_cfg = std::move(parsed.agg_cfg);
  }

  std::string err;
  if (parsed.has_bop()) {
    const std::string bop_label = source_label.empty() ? std::string("BOP1") : (source_label + "#BOP1");
    if (!beryl::common::parse_bop1_bytes(parsed.bop_chunk.data(), parsed.bop_chunk.size(), t.bop,
                                         err, parsed.n_layers, parsed.n_embd, bop_label)) {
      throw std::runtime_error("beryl-metal: " + err);
    }
    t.has_bop = true;
    for (const auto &sp : t.bop.specs) {
      const uint32_t s = sp.site();
      if (s < t.active_sites.size()) {
        t.active_sites[s] = 1u;
      }
    }
  }

  if (parsed.has_brl()) {
    const std::string brl_label = source_label.empty() ? std::string("BRL1") : (source_label + "#BRL1");
    if (!beryl::common::parse_brl1_bytes(parsed.brl_chunk.data(), parsed.brl_chunk.size(), t.brl,
                                         err, parsed.n_layers, parsed.n_embd, brl_label)) {
      throw std::runtime_error("beryl-metal: " + err);
    }
    t.has_brl = true;
    if (t.brl.has_route_probe) {
      for (uint32_t rs : t.brl.route_probe.sites) {
        if (rs < t.active_sites.size()) {
          t.active_sites[rs] = 1u;
        }
      }
    }
    for (const auto &blk : t.brl.blocks) {
      if (blk.site < t.active_sites.size()) {
        t.active_sites[blk.site] = 1u;
      }
    }
  }

  return t;
}

} // namespace

HostBgaTable load_bga_bytes(const uint8_t *data, size_t size, uint32_t expected_layers,
                            uint32_t expected_hidden, const std::string &source_label) {
  beryl::common::ParsedBgaFile parsed;
  std::string err;
  if (!beryl::common::parse_bga_bytes(data, size, parsed, err, expected_layers, expected_hidden,
                                      source_label, /*allow_probe_only=*/true)) {
    throw std::runtime_error("beryl-metal: " + err);
  }
  return build_host_table(parsed, source_label);
}

HostBgaTable load_bga_file(const std::string &path, uint32_t expected_layers,
                           uint32_t expected_hidden) {
  beryl::common::ParsedBgaFile parsed;
  std::string err;
  if (!beryl::common::load_bga_file(path, parsed, err, expected_layers, expected_hidden,
                                     /*allow_probe_only=*/true)) {
    throw std::runtime_error("beryl-metal: " + err);
  }
  return build_host_table(parsed, path);
}

} // namespace beryl::metal
