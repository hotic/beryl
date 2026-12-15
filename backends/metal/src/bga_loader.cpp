#include "bga_loader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace beryl::metal {
namespace {

constexpr uint32_t kBgaMagicV1 = 0x31414742u;
constexpr uint32_t kBgaMagicV2 = 0x32414742u;
constexpr uint32_t kBgaMagicV3 = 0x33414742u;
constexpr uint32_t kBgaExtMagicV3 = 0x33584742u; // "BGX3"
constexpr uint32_t kBgaExtVersion = 1u;

uint64_t align16(uint64_t bytes) noexcept { return (bytes + 15u) & ~uint64_t{15u}; }

template <typename T>
bool read_pod(const std::vector<uint8_t> &raw, size_t &off, T &out) noexcept {
  if (off + sizeof(T) > raw.size()) return false;
  std::memcpy(&out, raw.data() + off, sizeof(T));
  off += sizeof(T);
  return true;
}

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

  // Optional BGX3 extension block: explicit per-axis stage masks & cross-layer aggregator gates.
  if (ver >= 3u && (flags & BERYL_BGA_FLAG_HAS_EXT) != 0u &&
      static_cast<uint64_t>(file_size) > core_bytes) {
    size_t off = static_cast<size_t>(core_bytes);
    uint32_t ext_magic = 0u, ext_ver = 0u;
    if (!read_pod(raw, off, ext_magic) || !read_pod(raw, off, ext_ver) ||
        ext_magic != kBgaExtMagicV3 || ext_ver != kBgaExtVersion) {
      throw std::runtime_error("beryl-metal: invalid BGX3 extension header in " + path);
    }
    if (off + 8u > raw.size()) {
      throw std::runtime_error("beryl-metal: truncated BGX3 stage masks in " + path);
    }
    uint32_t packed_masks = 0u;
    for (uint32_t a = 0u; a < BERYL_BGA_MAX_AXES; ++a) {
      const uint32_t m = (a < n_axes) ? (uint32_t(raw[off + a]) & 0x7u) : BERYL_STAGE_ALL;
      packed_masks |= (m << (4u * a));
    }
    off += 8u;
    t.stage_masks = packed_masks;

    uint32_t n_agg = 0u;
    if (!read_pod(raw, off, n_agg) || n_agg > n_axes) {
      throw std::runtime_error("beryl-metal: invalid BGX3 n_agg_gates in " + path);
    }
    if (n_agg > 0u) {
      t.has_agg_gates = true;
      t.agg_cfg.assign(static_cast<size_t>(n_sites * n_axes * 4u), 0.0f);
      for (uint32_t g = 0u; g < n_agg; ++g) {
        uint32_t axis_id = 0u, n_taps = 0u, k_consec = 0u, decay = 0u;
        float ema_alpha = 0.0f, agg_thresh = 0.0f;
        if (!read_pod(raw, off, axis_id) || !read_pod(raw, off, n_taps) ||
            !read_pod(raw, off, ema_alpha) || !read_pod(raw, off, agg_thresh) ||
            !read_pod(raw, off, k_consec) || !read_pod(raw, off, decay) ||
            axis_id >= n_axes || n_taps == 0u) {
          throw std::runtime_error("beryl-metal: malformed BGX3 AggGateSpec header");
        }
        std::vector<uint32_t> taps(n_taps);
        std::vector<float> mus(n_taps), inv_sds(n_taps);
        const size_t t_bytes = size_t(n_taps) * sizeof(uint32_t);
        const size_t f_bytes = size_t(n_taps) * sizeof(float);
        if (off + t_bytes + 2u * f_bytes > raw.size()) {
          throw std::runtime_error("beryl-metal: truncated BGX3 tap arrays");
        }
        std::memcpy(taps.data(), raw.data() + off, t_bytes); off += t_bytes;
        std::memcpy(mus.data(), raw.data() + off, f_bytes); off += f_bytes;
        std::memcpy(inv_sds.data(), raw.data() + off, f_bytes); off += f_bytes;
        uint32_t first_tap = static_cast<uint32_t>(n_sites);
        for (uint32_t s : taps) {
          if (s >= n_sites) throw std::runtime_error("beryl-metal: BGX3 tap site out of range");
          if (s < first_tap) first_tap = s;
        }
        for (uint32_t i = 0u; i < n_taps; ++i) {
          const uint32_t s = taps[i];
          const size_t base = (size_t(s) * n_axes + axis_id) * 4u;
          const uint32_t f = 1u | (s == first_tap ? 2u : 0u);
          t.agg_cfg[base + 0u] = static_cast<float>(f);
          t.agg_cfg[base + 1u] = mus[i];
          t.agg_cfg[base + 2u] = inv_sds[i];
        }
        for (uint32_t s = first_tap; s < n_sites; ++s) {
          const size_t base = (size_t(s) * n_axes + axis_id) * 4u;
          const uint32_t f_prev = static_cast<uint32_t>(t.agg_cfg[base + 0u]);
          t.agg_cfg[base + 0u] = static_cast<float>(f_prev | 4u);
          t.agg_cfg[base + 3u] = agg_thresh;
        }
      }
      // Append agg_cfg to packed_storage so single-MTLBuffer callers can bind it zero-copy.
      const uint64_t agg_off = align16(t.packed_storage.size());
      const uint64_t agg_bytes = t.agg_cfg.size() * sizeof(float);
      t.packed_storage.resize(static_cast<size_t>(align16(agg_off + agg_bytes)), 0u);
      std::memcpy(t.packed_storage.data() + agg_off, t.agg_cfg.data(), static_cast<size_t>(agg_bytes));
      t.agg_cfg_offset = agg_off;
      t.agg_cfg_bytes = agg_bytes;
    }
  }

  t.active_sites.assign(static_cast<size_t>(n_sites), 0u);
  const auto *p4_floats = reinterpret_cast<const float *>(t.packed_storage.data() + p4_off);
  for (uint32_t s = 0u; s < n_sites; ++s) {
    for (uint32_t a = 0u; a < n_axes; ++a) {
      const bool w_act = p4_floats[(uint64_t{s} * n_axes + a) * 4u] != 0.0f;
      const bool tap_act = t.has_agg_gates &&
          ((static_cast<uint32_t>(t.agg_cfg[(size_t(s) * n_axes + a) * 4u]) & 1u) != 0u);
      if (w_act || tap_act) {
        t.active_sites[s] = 1u;
        break;
      }
    }
  }
  return t;
}

} // namespace beryl::metal
