#include "bga_loader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace beryl::metal {
namespace {

constexpr uint32_t kBgaMagicV1 = 0x31414742u;
constexpr uint32_t kBgaMagicV2 = 0x32414742u;
constexpr uint32_t kBgaMagicV3 = 0x33414742u;

uint64_t align16(uint64_t bytes) noexcept { return (bytes + 15u) & ~uint64_t{15u}; }

} // namespace

HostBgaTable load_bga_file(const std::string &path, uint32_t expected_layers,
                           uint32_t expected_hidden) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("beryl-metal: failed to open " + path);
  const std::streamsize file_size = in.tellg();
  if (file_size < 32) throw std::runtime_error("beryl-metal: file too small: " + path);
  in.seekg(0, std::ios::beg);

  std::vector<uint8_t> raw(static_cast<size_t>(file_size));
  if (!in.read(reinterpret_cast<char *>(raw.data()), file_size)) {
    throw std::runtime_error("beryl-metal: failed to read " + path);
  }

  uint32_t hdr[8]{};
  std::memcpy(hdr, raw.data(), sizeof(hdr));
  const uint32_t magic = hdr[0];
  const uint32_t ver = hdr[1];
  const uint32_t n_layers = hdr[2];
  const uint32_t n_embd = hdr[3];
  const uint32_t flags = hdr[4];
  const uint32_t gen = hdr[5];
  const uint32_t n_axes = (ver == 1u) ? 1u : hdr[6];
  const uint32_t axis_modes = (ver >= 3u) ? (hdr[7] & 0xFFFFu) : 0u;

  if (magic != kBgaMagicV1 && magic != kBgaMagicV2 && magic != kBgaMagicV3) {
    throw std::runtime_error("beryl-metal: invalid BGA magic");
  }
  if (ver < 1u || ver > 3u) {
    throw std::runtime_error("beryl-metal: unsupported BGA version " + std::to_string(ver));
  }
  const uint32_t max_axes = (ver == 1u) ? 1u : (ver == 2u ? 4u : BERYL_BGA_MAX_AXES);
  if (n_layers == 0u || n_embd == 0u || n_axes == 0u || n_axes > max_axes) {
    throw std::runtime_error("beryl-metal: invalid header geometry");
  }
  if ((expected_layers != 0u && n_layers != expected_layers) ||
      (expected_hidden != 0u && n_embd != expected_hidden)) {
    throw std::runtime_error("beryl-metal: model shape mismatch");
  }

  const uint64_t n_sites = uint64_t{2u} * n_layers;
  const bool has_det = (flags & BERYL_BGA_FLAG_HAS_DET) != 0u;
  const uint64_t p4_bytes = n_sites * n_axes * 4u * sizeof(float);
  const uint64_t vec_bytes = n_sites * n_axes * n_embd * sizeof(float);
  const uint64_t core_bytes = 32u + p4_bytes + vec_bytes + (has_det ? vec_bytes : 0u);
  if (static_cast<uint64_t>(file_size) < core_bytes) {
    throw std::runtime_error("beryl-metal: truncated payload in " + path);
  }

  const uint64_t p4_off = 0u;
  const uint64_t dir_off = align16(p4_off + p4_bytes);
  const uint64_t det_off = align16(dir_off + vec_bytes);
  const uint64_t total_bytes = has_det ? align16(det_off + vec_bytes) : align16(dir_off + vec_bytes);

  HostBgaTable t;
  t.version = ver;
  t.layers = n_layers;
  t.hidden = n_embd;
  t.axes = n_axes;
  t.flags = flags;
  t.gen = gen;
  t.axis_modes = axis_modes;
  t.params4_offset = p4_off;
  t.params4_bytes = p4_bytes;
  t.dir_offset = dir_off;
  t.dir_bytes = vec_bytes;
  t.det_offset = has_det ? det_off : dir_off;
  t.det_bytes = vec_bytes;
  t.packed_storage.assign(static_cast<size_t>(total_bytes), 0u);

  const uint8_t *src_p4 = raw.data() + 32u;
  const uint8_t *src_dir = src_p4 + p4_bytes;
  const uint8_t *src_det = src_dir + vec_bytes;
  std::memcpy(t.packed_storage.data() + p4_off, src_p4, static_cast<size_t>(p4_bytes));
  std::memcpy(t.packed_storage.data() + dir_off, src_dir, static_cast<size_t>(vec_bytes));
  if (has_det) {
    std::memcpy(t.packed_storage.data() + det_off, src_det, static_cast<size_t>(vec_bytes));
  }

  t.active_sites.assign(static_cast<size_t>(n_sites), 0u);
  const auto *p4_floats = reinterpret_cast<const float *>(t.packed_storage.data() + p4_off);
  for (uint32_t s = 0u; s < n_sites; ++s) {
    for (uint32_t a = 0u; a < n_axes; ++a) {
      if (p4_floats[(uint64_t{s} * n_axes + a) * 4u] != 0.0f) {
        t.active_sites[s] = 1u;
        break;
      }
    }
  }
  return t;
}

} // namespace beryl::metal
