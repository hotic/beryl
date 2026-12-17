#include "bga_loader.hpp"

#include <beryl_common/bga_wire.hpp>

#include <cstring>
#include <stdexcept>

namespace beryl::metal {
namespace {

uint64_t align16(uint64_t bytes) noexcept { return (bytes + 15u) & ~uint64_t{15u}; }

} // namespace

HostBgaTable load_bga_file(const std::string &path, uint32_t expected_layers,
                           uint32_t expected_hidden) {
  beryl::common::ParsedBgaFile parsed;
  std::string err;
  if (!beryl::common::load_bga_file(path, parsed, err, expected_layers, expected_hidden)) {
    throw std::runtime_error("beryl-metal: " + err);
  }
  if (parsed.has_brl()) {
    throw std::runtime_error("beryl-metal: embedded BRL1 low-rank chunk is not supported by beryl-metal yet");
  }
  if (parsed.has_bop()) {
    throw std::runtime_error("beryl-metal: embedded BOP1 read-only probe chunk is not supported by beryl-metal yet");
  }

  const bool has_det = parsed.has_det();
  const uint64_t p4_bytes = parsed.params4.size() * sizeof(float);
  const uint64_t vec_bytes = parsed.dir_v.size() * sizeof(float);

  const uint64_t p4_off = 0u;
  const uint64_t dir_off = align16(p4_off + p4_bytes);
  const uint64_t det_off = align16(dir_off + vec_bytes);
  uint64_t total_bytes = has_det ? align16(det_off + vec_bytes) : align16(dir_off + vec_bytes);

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

  // Pack all arrays into one 16-byte-aligned slab for zero-copy single-MTLBuffer upload.
  t.packed_storage.assign(static_cast<size_t>(total_bytes), 0u);
  std::memcpy(t.packed_storage.data() + p4_off, parsed.params4.data(), static_cast<size_t>(p4_bytes));
  std::memcpy(t.packed_storage.data() + dir_off, parsed.dir_v.data(), static_cast<size_t>(vec_bytes));
  if (has_det) {
    std::memcpy(t.packed_storage.data() + det_off, parsed.det_v.data(), static_cast<size_t>(vec_bytes));
  }
  if (agg_bytes > 0u) {
    std::memcpy(t.packed_storage.data() + agg_off, parsed.agg_cfg.data(), static_cast<size_t>(agg_bytes));
    t.agg_cfg_offset = agg_off;
    t.agg_cfg_bytes = agg_bytes;
  }

  t.agg_cfg = std::move(parsed.agg_cfg);
  t.active_sites = std::move(parsed.active_site);
  return t;
}

} // namespace beryl::metal
