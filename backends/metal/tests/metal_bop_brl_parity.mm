// macOS Apple Silicon Metal GPU parity & 0-ULP test suite for full `.bga` containers:
// BOP1 read-only probes + OverthinkTrackerState logit nudging, BRL1 (OP_LOWRANK_SILU +
// OP_ORTHO_ROT + continuous-batch AutoRoute), and 3-in-1 `.bga` execution via MetalRuntime.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "beryl_metal/bga_abi.h"
#include "beryl_metal/metal_runtime.hpp"

#include <beryl_common/bga_wire.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using beryl::metal::ActivationDtype;
using beryl::metal::MetalRuntime;
using beryl::metal::MetalRuntimeConfig;
using beryl::metal::SharedBuffer;

void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void write_u16(std::vector<uint8_t> &buf, uint16_t v) {
  const size_t off = buf.size();
  buf.resize(off + 2);
  std::memcpy(buf.data() + off, &v, 2);
}

void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
  const size_t off = buf.size();
  buf.resize(off + 4);
  std::memcpy(buf.data() + off, &v, 4);
}

void write_i32(std::vector<uint8_t> &buf, int32_t v) {
  const size_t off = buf.size();
  buf.resize(off + 4);
  std::memcpy(buf.data() + off, &v, 4);
}

void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
  const size_t off = buf.size();
  buf.resize(off + 8);
  std::memcpy(buf.data() + off, &v, 8);
}

void write_f32(std::vector<uint8_t> &buf, float v) {
  const size_t off = buf.size();
  buf.resize(off + 4);
  std::memcpy(buf.data() + off, &v, 4);
}

uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, 4);
  return x;
}

uint16_t f32_to_f16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  uint32_t mant = u & 0x007FFFFFu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | (mant ? (0x7E00u | (mant >> 13)) : 0x7C00u));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (exp < -14) {
    if (exp < -24) return sign;
    mant |= 0x00800000u;
    const int shift = -14 - exp + 13;
    const uint32_t round_bit = 1u << (shift - 1);
    const uint32_t sticky = mant & (round_bit - 1u);
    uint32_t out_m = mant >> shift;
    if ((mant & round_bit) && (sticky || (out_m & 1u))) ++out_m;
    return static_cast<uint16_t>(sign | out_m);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15);
  uint32_t out_m = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (out_m & 1u))) {
    ++out_m;
    if (out_m == 0x0400u) {
      out_m = 0u;
      ++h_exp;
      if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | out_m);
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint32_t crc32_brl1(const std::vector<uint8_t> &chunk) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0u; i < chunk.size(); ++i) {
    const uint8_t byte = (i >= 32u && i < 36u) ? 0u : chunk[i];
    crc ^= static_cast<uint32_t>(byte);
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
  }
  return ~crc;
}

void append_matrix(std::vector<uint8_t> &out, const std::vector<float> &vals, uint16_t dtype_code) {
  if (dtype_code == beryl::common::kBrlDtypeFp32) {
    const size_t off = out.size();
    out.resize(off + vals.size() * 4u);
    std::memcpy(out.data() + off, vals.data(), vals.size() * 4u);
  } else if (dtype_code == beryl::common::kBrlDtypeFp16) {
    for (float v : vals) write_u16(out, f32_to_f16(v));
  } else {
    for (float v : vals) write_u16(out, f32_to_bf16(v));
  }
}

std::vector<uint8_t> encode_bop1_chunk(const beryl::common::ParsedBop1 &bop) {
  std::vector<uint8_t> out;
  write_u32(out, beryl::common::kBopMagic);
  write_u32(out, 1u);
  write_u32(out, bop.n_layers);
  write_u32(out, bop.n_embd);
  write_u32(out, static_cast<uint32_t>(bop.specs.size()));
  write_u32(out, bop.gen);
  write_u32(out, 0u);
  write_u32(out, 0u);

  write_f32(out, bop.cfg.ema_alpha);
  write_f32(out, bop.cfg.thresh);
  write_f32(out, bop.cfg.k_consec);
  write_f32(out, bop.cfg.min_think_toks);
  write_f32(out, bop.cfg.bias_init);
  write_f32(out, bop.cfg.bias_step);
  write_f32(out, bop.cfg.max_bias);
  write_f32(out, bop.cfg.decay_rate);

  for (size_t i = 0u; i < bop.specs.size(); ++i) {
    const auto &sp = bop.specs[i];
    write_i32(out, sp.layer);
    write_i32(out, sp.half);
    write_f32(out, sp.mu);
    write_f32(out, sp.inv_sd);
    const size_t off = out.size();
    out.resize(off + size_t(bop.n_embd) * 4u);
    std::memcpy(out.data() + off, bop.vecs.data() + i * bop.n_embd, size_t(bop.n_embd) * 4u);
  }
  return out;
}

std::vector<uint8_t> encode_brl1_chunk(const beryl::common::ParsedBrl1 &brl) {
  uint64_t caps = 0ull;
  for (const auto &blk : brl.blocks) {
    caps |= (blk.op_kind == beryl::common::kBrlOpLowrankSilu) ? beryl::common::kBrlCapLowrankSilu
                                                              : beryl::common::kBrlCapOrthoRot;
  }
  const uint16_t n_route =
      brl.has_route_probe ? static_cast<uint16_t>(brl.route_probe.sites.size()) : 0u;
  if (n_route > 0u) caps |= beryl::common::kBrlCapAutoRoute;

  std::vector<uint8_t> out;
  write_u32(out, beryl::common::kBrlMagic);
  write_u16(out, beryl::common::kBrlVersion);
  write_u16(out, brl.dtype_code);
  write_u32(out, brl.n_layers);
  write_u32(out, brl.n_embd);
  write_u16(out, static_cast<uint16_t>(brl.blocks.size()));
  write_u16(out, n_route);
  write_u16(out, n_route > 0u ? 1u : 0u);
  write_u16(out, 0u);
  write_u64(out, caps);
  write_u32(out, 0u); // crc32 placeholder
  write_u32(out, 0u); // reserved
  out.insert(out.end(), brl.model_fingerprint, brl.model_fingerprint + 24);

  for (const auto &blk : brl.blocks) {
    write_u32(out, blk.site);
    write_u16(out, blk.rank);
    out.push_back(blk.op_kind);
    out.push_back(0u);
    if (blk.op_kind == beryl::common::kBrlOpLowrankSilu) {
      append_matrix(out, blk.mat_a, brl.dtype_code);
      append_matrix(out, blk.aux, beryl::common::kBrlDtypeFp32);
      append_matrix(out, blk.mat_b, brl.dtype_code);
    } else {
      append_matrix(out, blk.mat_a, brl.dtype_code);
      append_matrix(out, blk.aux, beryl::common::kBrlDtypeFp32);
    }
  }

  if (n_route > 0u) {
    const auto &rp = brl.route_probe;
    write_f32(out, rp.thresh);
    for (uint32_t rs : rp.sites) write_u32(out, rs);
    append_matrix(out, rp.vecs, brl.dtype_code);
    append_matrix(out, rp.mus, beryl::common::kBrlDtypeFp32);
    append_matrix(out, rp.inv_sds, beryl::common::kBrlDtypeFp32);
  }

  const uint32_t crc = crc32_brl1(out);
  std::memcpy(out.data() + 32u, &crc, 4u);
  return out;
}

std::string write_temp_file(const std::string &path, const std::vector<uint8_t> &raw) {
  std::ofstream out(path, std::ios::binary);
  require(static_cast<bool>(out), "failed to open temp .bga file for writing");
  out.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
  require(static_cast<bool>(out), "failed to write temp .bga file");
  return path;
}

std::vector<uint8_t> make_tail_only_bga(uint32_t n_layers, uint32_t n_embd,
                                        const std::vector<uint8_t> *bop_chunk,
                                        const std::vector<uint8_t> *brl_chunk) {
  uint32_t flags = 0u;
  if (bop_chunk != nullptr) flags |= beryl::common::kBgaFlagHasBop;
  if (brl_chunk != nullptr) flags |= beryl::common::kBgaFlagHasBrl;
  std::vector<uint8_t> raw;
  write_u32(raw, beryl::common::kBgaMagicV3);
  write_u32(raw, 3u);
  write_u32(raw, n_layers);
  write_u32(raw, n_embd);
  write_u32(raw, flags);
  write_u32(raw, 1u);
  write_u32(raw, 0u); // n_axes = 0 (tail-only container)
  write_u32(raw, 0u);
  if (bop_chunk != nullptr) raw.insert(raw.end(), bop_chunk->begin(), bop_chunk->end());
  if (brl_chunk != nullptr) raw.insert(raw.end(), brl_chunk->begin(), brl_chunk->end());
  return raw;
}

// Build orthonormal Q_T [rank, hidden] (with column `zero_col` zeroed) and M = R - I (R in SO(rank)).
void make_ortho_rot_weights(uint32_t rank, uint32_t hidden, uint32_t zero_col,
                            std::vector<float> &Q_T, std::vector<float> &M) {
  Q_T.assign(size_t(rank) * hidden, 0.0f);
  for (uint32_t r = 0u; r < rank; ++r) {
    for (uint32_t c = 0u; c < hidden; ++c) {
      if (c == zero_col) continue;
      const double phase = double(r + 1u) * 0.137 + double(c + 1u) * 0.029 * double((r % 5u) + 1u);
      Q_T[size_t(r) * hidden + c] = static_cast<float>(std::sin(phase) + 0.5 * std::cos(phase * 1.7));
    }
    // Modified Gram-Schmidt in FP64 for accurate orthonormality.
    for (uint32_t p = 0u; p < r; ++p) {
      double dot = 0.0;
      for (uint32_t c = 0u; c < hidden; ++c) {
        dot += double(Q_T[size_t(r) * hidden + c]) * double(Q_T[size_t(p) * hidden + c]);
      }
      for (uint32_t c = 0u; c < hidden; ++c) {
        Q_T[size_t(r) * hidden + c] =
            static_cast<float>(double(Q_T[size_t(r) * hidden + c]) - dot * Q_T[size_t(p) * hidden + c]);
      }
    }
    double n2 = 0.0;
    for (uint32_t c = 0u; c < hidden; ++c) {
      const double v = Q_T[size_t(r) * hidden + c];
      n2 += v * v;
    }
    const double inv = 1.0 / std::sqrt(n2);
    for (uint32_t c = 0u; c < hidden; ++c) {
      Q_T[size_t(r) * hidden + c] = static_cast<float>(double(Q_T[size_t(r) * hidden + c]) * inv);
    }
    Q_T[size_t(r) * hidden + zero_col] = 0.0f;
  }

  // Block-diagonal Givens rotation in SO(rank): exact orthogonal R with det(R) = +1.
  M.assign(size_t(rank) * rank, 0.0f);
  for (uint32_t i = 0u; i + 1u < rank; i += 2u) {
    const double theta = 0.35 + 0.18 * double(i);
    const double cs = std::cos(theta);
    const double sn = std::sin(theta);
    M[size_t(i) * rank + i] = static_cast<float>(cs - 1.0);
    M[size_t(i) * rank + (i + 1u)] = static_cast<float>(-sn);
    M[size_t(i + 1u) * rank + i] = static_cast<float>(sn);
    M[size_t(i + 1u) * rank + (i + 1u)] = static_cast<float>(cs - 1.0);
  }
}

// Quantize host float32 data into a Metal SharedBuffer of `dtype` and return exact decoded FP64 view.
SharedBuffer upload_typed_rows(const MetalRuntime &rt, const std::vector<float> &src_f32,
                               const std::vector<size_t> &neg_zero_indices, ActivationDtype dtype,
                               std::vector<double> &out_exact_f64,
                               std::vector<uint8_t> &out_raw_bytes) {
  const size_t n = src_f32.size();
  out_exact_f64.resize(n);
  if (dtype == ActivationDtype::F32) {
    std::vector<float> buf = src_f32;
    for (size_t idx : neg_zero_indices) {
      const uint32_t nz = 0x80000000u;
      std::memcpy(&buf[idx], &nz, 4);
    }
    for (size_t i = 0u; i < n; ++i) out_exact_f64[i] = double(buf[i]);
    out_raw_bytes.resize(n * 4u);
    std::memcpy(out_raw_bytes.data(), buf.data(), n * 4u);
    return rt.allocate_shared_buffer(buf.data(), n * 4u);
  }
  std::vector<uint16_t> buf(n);
  for (size_t i = 0u; i < n; ++i) {
    buf[i] = (dtype == ActivationDtype::F16) ? f32_to_f16(src_f32[i]) : f32_to_bf16(src_f32[i]);
  }
  for (size_t idx : neg_zero_indices) buf[idx] = 0x8000u;
  for (size_t i = 0u; i < n; ++i) {
    out_exact_f64[i] =
        double((dtype == ActivationDtype::F16) ? f16_to_f32(buf[i]) : bf16_to_f32(buf[i]));
  }
  out_raw_bytes.resize(n * 2u);
  std::memcpy(out_raw_bytes.data(), buf.data(), n * 2u);
  return rt.allocate_shared_buffer(buf.data(), n * 2u);
}

std::vector<double> decode_typed_buffer(const SharedBuffer &buf, size_t count, ActivationDtype dtype) {
  std::vector<double> out(count);
  if (dtype == ActivationDtype::F32) {
    const auto *p = static_cast<const float *>(buf.contents());
    for (size_t i = 0u; i < count; ++i) out[i] = double(p[i]);
  } else {
    const auto *p = static_cast<const uint16_t *>(buf.contents());
    for (size_t i = 0u; i < count; ++i) {
      out[i] = double((dtype == ActivationDtype::F16) ? f16_to_f32(p[i]) : bf16_to_f32(p[i]));
    }
  }
  return out;
}

bool is_neg_zero_at(const SharedBuffer &buf, size_t idx, ActivationDtype dtype) {
  if (dtype == ActivationDtype::F32) {
    uint32_t bits = 0u;
    std::memcpy(&bits, static_cast<const uint8_t *>(buf.contents()) + idx * 4u, 4u);
    return bits == 0x80000000u;
  }
  uint16_t bits = 0u;
  std::memcpy(&bits, static_cast<const uint8_t *>(buf.contents()) + idx * 2u, 2u);
  return bits == 0x8000u;
}

bool row_bits_equal(const SharedBuffer &buf, const std::vector<uint8_t> &ref_bytes, uint32_t row,
                    uint32_t hidden, ActivationDtype dtype) {
  const size_t elem_bytes = (dtype == ActivationDtype::F32) ? 4u : 2u;
  const size_t off = size_t(row) * hidden * elem_bytes;
  return std::memcmp(static_cast<const uint8_t *>(buf.contents()) + off, ref_bytes.data() + off,
                     size_t(hidden) * elem_bytes) == 0;
}

const char *dtype_name(ActivationDtype dt) {
  switch (dt) {
    case ActivationDtype::F32:
      return "F32";
    case ActivationDtype::F16:
      return "F16";
    case ActivationDtype::BF16:
      return "BF16";
  }
  return "?";
}

void test_container_loader_modes() {
  const uint32_t n_layers = 4u;
  const uint32_t hidden = 64u;

  beryl::common::ParsedBop1 bop;
  bop.n_layers = n_layers;
  bop.n_embd = hidden;
  bop.n_probes = 2u;
  bop.specs = {{0, 0, 0.25f, 0.5f}, {2, 1, -0.5f, 1.25f}};
  bop.vecs.assign(2u * hidden, 0.0f);
  bop.vecs[0 * hidden + 0] = 1.0f;
  bop.vecs[1 * hidden + 1] = 1.0f;
  const auto bop_bytes = encode_bop1_chunk(bop);

  beryl::common::ParsedBrl1 brl;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = true;
  brl.route_probe.thresh = 1.0f;
  brl.route_probe.sites = {1u};
  brl.route_probe.vecs.assign(hidden, 0.0f);
  brl.route_probe.vecs[0] = 1.0f;
  brl.route_probe.mus = {0.0f};
  brl.route_probe.inv_sds = {1.0f};
  beryl::common::ParsedBrl1Block blk;
  blk.site = 6u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.05f);
  blk.aux.assign(2u, 0.0f);
  blk.mat_b.assign(2u * hidden, 0.05f);
  brl.blocks = {blk};

  // 1. Pure probe `.bga`
  {
    const std::string p = write_temp_file("/tmp/beryl_metal_probe_only.bga",
                                          make_tail_only_bga(n_layers, hidden, &bop_bytes, nullptr));
    auto t = beryl::metal::load_bga_file(p, n_layers, hidden);
    require(!t.has_residual && t.has_bop && !t.has_brl, "probe-only flags mismatch");
    require(t.packed_storage.empty(), "probe-only packed_storage must be empty");
    require(t.site_active(0) && t.site_active(5) && !t.site_active(1) && !t.site_active(6),
            "probe-only active_sites mismatch");
    std::remove(p.c_str());
  }

  // 2. Pure low-rank `.bga` across FP16, BF16, and FP32 wire dtypes
  for (uint16_t dt : {beryl::common::kBrlDtypeFp16, beryl::common::kBrlDtypeBf16,
                      beryl::common::kBrlDtypeFp32}) {
    brl.dtype_code = dt;
    const auto brl_bytes = encode_brl1_chunk(brl);
    const std::string p = write_temp_file("/tmp/beryl_metal_brl_only.bga",
                                          make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
    auto t = beryl::metal::load_bga_file(p, n_layers, hidden);
    require(!t.has_residual && !t.has_bop && t.has_brl, "brl-only flags mismatch");
    require(t.packed_storage.empty(), "brl-only packed_storage must be empty");
    require(t.site_active(1) && t.site_active(6) && !t.site_active(0),
            "brl-only active_sites must cover route + write sites");
    std::remove(p.c_str());
  }

  // 3. Combined probe + low-rank tail-only `.bga`
  {
    brl.dtype_code = beryl::common::kBrlDtypeFp32;
    const auto brl_bytes = encode_brl1_chunk(brl);
    const std::string p = write_temp_file(
        "/tmp/beryl_metal_bop_brl.bga",
        make_tail_only_bga(n_layers, hidden, &bop_bytes, &brl_bytes));
    auto t = beryl::metal::load_bga_file(p, n_layers, hidden);
    require(!t.has_residual && t.has_bop && t.has_brl, "bop+brl flags mismatch");
    require(t.site_active(0) && t.site_active(1) && t.site_active(5) && t.site_active(6),
            "bop+brl active_sites must be union of BOP1 + BRL1(route+write)");
    std::remove(p.c_str());
  }

  std::printf("[PASS] HostBgaTable container loader modes (probe-only, brl-only fp16/bf16/fp32, combined)\n");
}

void test_bop1_parity_and_overthink_logits(MetalRuntime &rt) {
  const uint32_t n_layers = 4u;
  const uint32_t hidden = 2560u;
  const uint32_t rows = 6u;

  beryl::common::ParsedBop1 bop;
  bop.n_layers = n_layers;
  bop.n_embd = hidden;
  bop.n_probes = 3u;
  bop.cfg.ema_alpha = 0.5f;
  bop.cfg.thresh = 1.5f;
  bop.cfg.k_consec = 2.0f;
  bop.cfg.min_think_toks = 2.0f;
  bop.cfg.bias_init = 2.0f;
  bop.cfg.bias_step = 0.5f;
  bop.cfg.max_bias = 3.0f;
  bop.cfg.decay_rate = 1.0f;
  // Unsorted wire site order (5, 0, 2) to verify runtime selects first_site == 0.
  bop.specs = {
      {2, 1, 0.30f, 0.40f},  // site 5
      {0, 0, -0.20f, 0.60f}, // site 0 (first!)
      {1, 0, 0.15f, 0.50f},  // site 2
  };
  bop.vecs.resize(3u * hidden);
  for (uint32_t p = 0u; p < 3u; ++p) {
    for (uint32_t c = 0u; c < hidden; ++c) {
      bop.vecs[size_t(p) * hidden + c] =
          static_cast<float>(0.02 * std::sin(double(p + 1u) * 0.7 + double(c) * 0.031));
    }
  }

  const auto bop_bytes = encode_bop1_chunk(bop);
  const auto container = make_tail_only_bga(n_layers, hidden, &bop_bytes, nullptr);
  const std::string path = write_temp_file("/tmp/beryl_metal_bop_parity.bga", container);
  rt.load_bga_file(path, n_layers, hidden);
  require(!rt.has_residual() && rt.has_bop() && !rt.has_brl(), "BOP1 runtime load flags mismatch");

  // Prepare distinct site activations with -0.0 canaries on every row.
  std::vector<std::vector<float>> site_acts(3);
  std::vector<size_t> canaries;
  for (uint32_t r = 0u; r < rows; ++r) canaries.push_back(size_t(r) * hidden + 7u);
  for (uint32_t s_i = 0u; s_i < 3u; ++s_i) {
    site_acts[s_i].resize(size_t(rows) * hidden);
    for (uint32_t r = 0u; r < rows; ++r) {
      const float scale = (r == 0u || r == 1u) ? 2.5f : ((r == 2u) ? -1.5f : 0.4f * float(r));
      for (uint32_t c = 0u; c < hidden; ++c) {
        site_acts[s_i][size_t(r) * hidden + c] =
            scale * static_cast<float>(std::sin(double(s_i + 1u) * 0.7 + double(c) * 0.031)) +
            0.1f * static_cast<float>(std::cos(double(r + 1u) * 0.3 + double(c) * 0.017));
      }
    }
  }

  const uint32_t probe_sites[3] = {0u, 2u, 5u};
  const uint32_t spec_idx_for_site[3] = {1u, 2u, 0u};

  for (ActivationDtype dt : {ActivationDtype::F32, ActivationDtype::F16, ActivationDtype::BF16}) {
    std::vector<double> ref_scores(rows, 0.0);

    for (uint32_t k = 0u; k < 3u; ++k) {
      std::vector<double> exact_f64;
      std::vector<uint8_t> raw_before;
      SharedBuffer buf = upload_typed_rows(rt, site_acts[k], canaries, dt, exact_f64, raw_before);

      rt.observe_bop(buf.mtl_buffer(), 0u, rows, probe_sites[k], dt);

      // Strict 0-ULP: `branch` must be byte-for-byte identical (including -0.0 canaries!).
      require(std::memcmp(buf.contents(), raw_before.data(), raw_before.size()) == 0,
              "BOP1 observe_bop must leave branch 0-ULP byte-for-byte identical");
      for (uint32_t r = 0u; r < rows; ++r) {
        require(is_neg_zero_at(buf, size_t(r) * hidden + 7u, dt),
                "BOP1 observe_bop must preserve -0.0 canary");
      }

      const uint32_t si = spec_idx_for_site[k];
      for (uint32_t r = 0u; r < rows; ++r) {
        double dot = 0.0;
        for (uint32_t c = 0u; c < hidden; ++c) {
          dot += exact_f64[size_t(r) * hidden + c] * double(bop.vecs[size_t(si) * hidden + c]);
        }
        ref_scores[r] += (dot - double(bop.specs[si].mu)) * double(bop.specs[si].inv_sd);
      }
    }

    const float *got_scores = rt.bop_scores();
    require(got_scores != nullptr && rt.bop_last_rows() == rows, "BOP1 scores buffer missing");
    double max_err = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
      max_err = std::max(max_err, std::fabs(double(got_scores[r]) - ref_scores[r]));
    }
    require(max_err < 1e-4, "BOP1 GPU scores diverged from CPU FP64 reference");
    std::printf("[PASS] BOP1 observe_%s 2560D parity + 0-ULP (max_abs_err=%.2e)\n",
                dtype_name(dt), max_err);
  }

  // Test OverthinkTrackerState logit nudging over 6 decode steps on 4 rows:
  //   row 0: "req_hi", in_think=1 (high z > 1.5 -> triggers after min_think_toks=2 & k_consec=2)
  //   row 1: "req_ans", in_think=0 (same high z, NOT in_think -> 0-ULP untouched!)
  //   row 2: "req_lo", in_think=1 (low z < 1.5 -> 0 bias, 0-ULP untouched!)
  //   row 3: "", in_think=1 (bypassed empty req_id -> 0-ULP untouched!)
  rt.reset_all_requests();
  const uint32_t vocab = 32u;
  const int32_t think_end_id = 19;
  const std::vector<std::string> req_ids = {"req_hi", "req_ans", "req_lo", ""};
  const std::vector<uint8_t> in_think = {1u, 0u, 1u, 1u};
  beryl::common::OverthinkTrackerState ref_hi;
  beryl::common::OverthinkTrackerState ref_lo;

  // Observe 4 rows using F32 activations constructed above (rows 0..3).
  std::vector<float> act_step(4u * hidden, 0.0f);
  for (uint32_t r = 0u; r < 4u; ++r) {
    const float sc = (r == 0u || r == 1u) ? 4.0f : -2.0f;
    for (uint32_t c = 0u; c < hidden; ++c) {
      act_step[size_t(r) * hidden + c] = sc * bop.vecs[1u * hidden + c];
    }
  }
  SharedBuffer step_buf = rt.allocate_shared_buffer(act_step.data(), act_step.size() * 4u);

  for (int step = 0; step < 6; ++step) {
    rt.observe_bop(step_buf.mtl_buffer(), 0u, 4u, 0u, ActivationDtype::F32);
    rt.observe_bop(step_buf.mtl_buffer(), 0u, 4u, 2u, ActivationDtype::F32);
    rt.observe_bop(step_buf.mtl_buffer(), 0u, 4u, 5u, ActivationDtype::F32);

    const float z0 = rt.bop_scores()[0];
    const float z2 = rt.bop_scores()[2];
    const float want_b0 = ref_hi.step(z0, rt.table().bop.cfg);
    const float want_b2 = ref_lo.step(z2, rt.table().bop.cfg);

    std::vector<float> logits(4u * vocab, 1.25f);
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t nz = 0x80000000u;
      std::memcpy(&logits[r * vocab + think_end_id], &nz, 4);
      std::memcpy(&logits[r * vocab + 3u], &nz, 4);
    }
    const std::vector<float> logits_before = logits;

    const auto biases =
        rt.step_bop_logits(logits.data(), 4u, vocab, think_end_id, req_ids, in_think);
    require(std::fabs(biases[0] - want_b0) == 0.0f, "BOP1 req_hi bias mismatch vs OverthinkTrackerState");
    require(biases[1] == 0.0f && biases[2] == want_b2 && biases[2] == 0.0f && biases[3] == 0.0f,
            "BOP1 non-triggering rows must have 0 bias");

    // Check row 0: ONLY think_end_id changed when want_b0 > 0; untouched when want_b0 == 0.
    for (uint32_t v = 0u; v < vocab; ++v) {
      if (int32_t(v) == think_end_id && want_b0 > 0.0f) {
        require(std::fabs(logits[v] - want_b0) < 1e-6f, "BOP1 think_end_id logit nudge mismatch");
      } else {
        uint32_t a = 0u, b = 0u;
        std::memcpy(&a, &logits[v], 4);
        std::memcpy(&b, &logits_before[v], 4);
        require(a == b, "BOP1 must leave non-target logits 0-ULP untouched");
      }
    }
    // Rows 1, 2, 3 must be 100% bit-for-bit identical (including -0.0 canaries!).
    require(std::memcmp(logits.data() + vocab, logits_before.data() + vocab, 3u * vocab * 4u) == 0,
            "BOP1 non-nudged rows must be 0-ULP untouched");
  }
  require(ref_hi.excess >= 3 && std::fabs(ref_hi.step(rt.bop_scores()[0], rt.table().bop.cfg) - 3.0f) < 1e-6f,
          "BOP1 OverthinkTrackerState should ramp and cap at max_bias=3.0");

  std::remove(path.c_str());
  std::printf("[PASS] BOP1 OverthinkTrackerState multi-step </think> logit nudging + 0-ULP\n");
}

void test_brl1_autoroute_silu_orthorot_parity(MetalRuntime &rt) {
  const uint32_t n_layers = 4u;
  const uint32_t hidden = 2560u;
  const uint32_t rank = 8u;
  const uint32_t zero_col = 17u; // Zero weight column to verify per-coord -0.0 canary on firing rows!

  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = true;
  brl.route_probe.thresh = 1.5f;
  brl.route_probe.sites = {0u, 1u};
  brl.route_probe.vecs.assign(2u * hidden, 0.0f);
  brl.route_probe.vecs[0u * hidden + 0u] = 1.0f;
  brl.route_probe.vecs[1u * hidden + 1u] = 1.0f;
  brl.route_probe.mus = {0.5f, 0.5f};
  brl.route_probe.inv_sds = {1.0f, 1.0f};

  // Block 0 (site 2): OP_LOWRANK_SILU with zero_col zeroed in U_T.
  beryl::common::ParsedBrl1Block blk_silu;
  blk_silu.site = 2u;
  blk_silu.rank = rank;
  blk_silu.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk_silu.mat_a.resize(size_t(rank) * hidden);
  blk_silu.aux.resize(rank);
  blk_silu.mat_b.resize(size_t(rank) * hidden);
  for (uint32_t r = 0u; r < rank; ++r) {
    blk_silu.aux[r] = -0.15f + 0.08f * float(r);
    for (uint32_t c = 0u; c < hidden; ++c) {
      blk_silu.mat_a[size_t(r) * hidden + c] =
          static_cast<float>(0.025 * std::sin(double(r + 1u) * 0.41 + double(c) * 0.019));
      blk_silu.mat_b[size_t(r) * hidden + c] =
          (c == zero_col)
              ? 0.0f
              : static_cast<float>(0.03 * std::cos(double(r + 1u) * 0.53 + double(c) * 0.023));
    }
  }

  // Block 1 (site 3): OP_ORTHO_ROT with orthonormal Q_T (zero_col zeroed) and R in SO(rank).
  beryl::common::ParsedBrl1Block blk_ortho;
  blk_ortho.site = 3u;
  blk_ortho.rank = rank;
  blk_ortho.op_kind = beryl::common::kBrlOpOrthoRot;
  make_ortho_rot_weights(rank, hidden, zero_col, blk_ortho.mat_a, blk_ortho.aux);

  // Block 2 (site 4): zero-delta SILU (B = 0, b = 0 -> max(|z|) == 0 -> strict 0-ULP even when latched!)
  beryl::common::ParsedBrl1Block blk_zero_silu;
  blk_zero_silu.site = 4u;
  blk_zero_silu.rank = 4u;
  blk_zero_silu.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk_zero_silu.mat_a.assign(4u * hidden, 0.0f);
  blk_zero_silu.aux.assign(4u, 0.0f);
  blk_zero_silu.mat_b.assign(4u * hidden, 0.5f);

  // Block 3 (site 5): identity ORTHO_ROT (M = 0 -> max(|c|) == 0 -> strict 0-ULP even when latched!)
  beryl::common::ParsedBrl1Block blk_zero_ortho;
  blk_zero_ortho.site = 5u;
  blk_zero_ortho.rank = 4u;
  blk_zero_ortho.op_kind = beryl::common::kBrlOpOrthoRot;
  blk_zero_ortho.mat_a.assign(4u * hidden, 0.0f);
  for (uint32_t r = 0u; r < 4u; ++r) blk_zero_ortho.mat_a[size_t(r) * hidden + r] = 1.0f;
  blk_zero_ortho.aux.assign(4u * 4u, 0.0f);

  brl.blocks = {blk_silu, blk_ortho, blk_zero_silu, blk_zero_ortho};

  const auto brl_bytes = encode_brl1_chunk(brl);
  const std::string path = write_temp_file(
      "/tmp/beryl_metal_brl_parity.bga",
      make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
  rt.load_bga_file(path, n_layers, hidden);
  require(!rt.has_residual() && !rt.has_bop() && rt.has_brl(), "BRL1 runtime load flags mismatch");

  auto cpu_silu_row = [&](const std::vector<double> &in_row,
                          const beryl::common::ParsedBrl1Block &blk) {
    std::vector<double> z(blk.rank, 0.0);
    for (uint32_t r = 0u; r < blk.rank; ++r) {
      double dot = double(blk.aux[r]);
      for (uint32_t c = 0u; c < hidden; ++c) {
        dot += in_row[c] * double(blk.mat_a[size_t(r) * hidden + c]);
      }
      z[r] = dot / (1.0 + std::exp(-dot));
    }
    std::vector<double> out = in_row;
    for (uint32_t c = 0u; c < hidden; ++c) {
      double delta = 0.0;
      for (uint32_t r = 0u; r < blk.rank; ++r) {
        delta += z[r] * double(blk.mat_b[size_t(r) * hidden + c]);
      }
      out[c] += delta;
    }
    return out;
  };

  auto cpu_ortho_row = [&](const std::vector<double> &in_row,
                           const beryl::common::ParsedBrl1Block &blk) {
    std::vector<double> p(blk.rank, 0.0);
    for (uint32_t r = 0u; r < blk.rank; ++r) {
      double dot = 0.0;
      for (uint32_t c = 0u; c < hidden; ++c) {
        dot += in_row[c] * double(blk.mat_a[size_t(r) * hidden + c]);
      }
      p[r] = dot;
    }
    std::vector<double> cv(blk.rank, 0.0);
    for (uint32_t i = 0u; i < blk.rank; ++i) {
      double s = 0.0;
      for (uint32_t j = 0u; j < blk.rank; ++j) {
        s += double(blk.aux[size_t(i) * blk.rank + j]) * p[j];
      }
      cv[i] = s;
    }
    std::vector<double> out = in_row;
    for (uint32_t c = 0u; c < hidden; ++c) {
      double delta = 0.0;
      for (uint32_t r = 0u; r < blk.rank; ++r) {
        delta += cv[r] * double(blk.mat_a[size_t(r) * hidden + c]);
      }
      out[c] += delta;
    }
    return out;
  };

  for (ActivationDtype dt : {ActivationDtype::F32, ActivationDtype::F16, ActivationDtype::BF16}) {
    rt.reset_all_requests();

    // --- Step A: Mixed multi-request prefill batch (6 rows) ---
    //   row 0: "" (prompt body of req_pos, bnd=0 -> bypass 0-ULP)
    //   row 1: "req_pos" (bnd=1, score = (2.0-0.5)+(1.5-0.5) = 2.5 > 1.5 -> LATCH 1)
    //   row 2: "" (prompt body of req_neg, bnd=0 -> bypass 0-ULP)
    //   row 3: "req_neg" (bnd=1, score = (0.75-0.5)+(0.75-0.5) = 0.5 <= 1.5 -> LATCH 0)
    //   row 4: "" (disabled request with bnd=1 -> bypass 0-ULP)
    //   row 5: "req_eq"  (bnd=1, score = (1.5-0.5)+(1.0-0.5) = 1.5 <= 1.5 -> LATCH 0)
    const uint32_t p_rows = 6u;
    const auto slots_a = rt.configure_brl_batch({"", "req_pos", "", "req_neg", "", "req_eq"},
                                                {0u, 1u, 0u, 1u, 1u, 1u});
    require(slots_a[0] == -1 && slots_a[1] >= 0 && slots_a[2] == -1 && slots_a[3] >= 0 &&
                slots_a[4] == -1 && slots_a[5] >= 0,
            "BRL1 configure_brl_batch slot assignment mismatch");

    std::vector<float> pre_f32(size_t(p_rows) * hidden);
    std::vector<size_t> canaries;
    for (uint32_t r = 0u; r < p_rows; ++r) {
      canaries.push_back(size_t(r) * hidden + zero_col);
      for (uint32_t c = 0u; c < hidden; ++c) {
        pre_f32[size_t(r) * hidden + c] =
            0.35f * static_cast<float>(std::sin(double(r + 1u) * 0.5 + double(c) * 0.013));
      }
    }
    // Set exact dyadic values at cols 0 & 1 so F32/F16/BF16 represent them identically!
    pre_f32[0u * hidden + 0u] = 4.0f; pre_f32[0u * hidden + 1u] = 4.0f;
    pre_f32[1u * hidden + 0u] = 2.0f; pre_f32[1u * hidden + 1u] = 1.5f;   // score = 2.5
    pre_f32[2u * hidden + 0u] = 4.0f; pre_f32[2u * hidden + 1u] = 4.0f;
    pre_f32[3u * hidden + 0u] = 0.75f; pre_f32[3u * hidden + 1u] = 0.75f; // score = 0.5
    pre_f32[4u * hidden + 0u] = 4.0f; pre_f32[4u * hidden + 1u] = 4.0f;
    pre_f32[5u * hidden + 0u] = 1.5f; pre_f32[5u * hidden + 1u] = 1.0f;   // score = 1.5 (exact tie!)

    std::vector<double> exact_f64;
    std::vector<uint8_t> raw_before;
    SharedBuffer buf = upload_typed_rows(rt, pre_f32, canaries, dt, exact_f64, raw_before);

    // Run AutoRoute sites 0 and 1 (read-only: branch MUST stay 0-ULP).
    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 0u, dt);
    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 1u, dt);
    require(std::memcmp(buf.contents(), raw_before.data(), raw_before.size()) == 0,
            "BRL1 AutoRoute must be strictly read-only (0-ULP)");
    require(std::fabs(rt.brl_route_scores()[1] - 2.5f) < 1e-5f, "BRL1 req_pos route score mismatch");
    require(std::fabs(rt.brl_route_scores()[3] - 0.5f) < 1e-5f, "BRL1 req_neg route score mismatch");
    require(std::fabs(rt.brl_route_scores()[5] - 1.5f) < 1e-5f, "BRL1 req_eq route score mismatch");
    require(rt.brl_slot_latched(slots_a[1]) == 1, "BRL1 req_pos must latch to 1");
    require(rt.brl_slot_latched(slots_a[3]) == 0, "BRL1 req_neg must latch to 0");
    require(rt.brl_slot_latched(slots_a[5]) == 0, "BRL1 req_eq exact tie must latch to 0");

    // Run site 2 (OP_LOWRANK_SILU) and verify parity + 0-ULP + zero_col -0.0 canary.
    std::vector<double> row1_in(exact_f64.begin() + hidden, exact_f64.begin() + 2 * hidden);
    const std::vector<double> ref_after_silu = cpu_silu_row(row1_in, blk_silu);
    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 2u, dt);

    const auto after_silu = decode_typed_buffer(buf, size_t(p_rows) * hidden, dt);
    double silu_max_err = 0.0;
    for (uint32_t c = 0u; c < hidden; ++c) {
      silu_max_err = std::max(silu_max_err, std::fabs(after_silu[size_t(1u) * hidden + c] - ref_after_silu[c]));
    }
    const double silu_tol = (dt == ActivationDtype::F32) ? 1e-4 : (dt == ActivationDtype::F16 ? 2e-3 : 2e-2);
    require(silu_max_err < silu_tol, "BRL1 OP_LOWRANK_SILU parity failed");
    require(is_neg_zero_at(buf, size_t(1u) * hidden + zero_col, dt),
            "BRL1 SILU firing row must preserve -0.0 canary at zero-delta col");
    for (uint32_t r : {0u, 2u, 3u, 4u, 5u}) {
      require(row_bits_equal(buf, raw_before, r, hidden, dt),
              "BRL1 SILU bypassed/unlatched rows must be 0-ULP");
    }

    // Run site 3 (OP_ORTHO_ROT) on the post-SILU tensor and verify parity + L2 norm + 0-ULP.
    std::vector<double> row1_pre_ortho(after_silu.begin() + hidden, after_silu.begin() + 2 * hidden);
    double norm_before = 0.0;
    for (double v : row1_pre_ortho) norm_before += v * v;
    norm_before = std::sqrt(norm_before);
    const std::vector<double> ref_after_ortho = cpu_ortho_row(row1_pre_ortho, blk_ortho);

    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 3u, dt);
    const auto after_ortho = decode_typed_buffer(buf, size_t(p_rows) * hidden, dt);
    double ortho_max_err = 0.0;
    double norm_after = 0.0;
    for (uint32_t c = 0u; c < hidden; ++c) {
      const double got = after_ortho[size_t(1u) * hidden + c];
      norm_after += got * got;
      ortho_max_err = std::max(ortho_max_err, std::fabs(got - ref_after_ortho[c]));
    }
    norm_after = std::sqrt(norm_after);
    const double ortho_tol = (dt == ActivationDtype::F32) ? 1e-4 : (dt == ActivationDtype::F16 ? 3e-3 : 2.5e-2);
    require(ortho_max_err < ortho_tol, "BRL1 OP_ORTHO_ROT parity failed");
    if (dt == ActivationDtype::F32) {
      require(std::fabs(norm_after - norm_before) / norm_before < 1e-5,
              "BRL1 FP32 OP_ORTHO_ROT must preserve L2 norm < 1e-5");
    }
    require(is_neg_zero_at(buf, size_t(1u) * hidden + zero_col, dt),
            "BRL1 ORTHO_ROT firing row must preserve -0.0 canary at zero-delta col");
    for (uint32_t r : {0u, 2u, 3u, 4u, 5u}) {
      require(row_bits_equal(buf, raw_before, r, hidden, dt),
              "BRL1 ORTHO_ROT bypassed/unlatched rows must be 0-ULP");
    }

    // Run sites 4 & 5 (zero-delta SILU & identity ORTHO_ROT): MUST be 0-ULP even on latched row 1!
    std::vector<uint8_t> snap_before_zero(buf.size_bytes());
    std::memcpy(snap_before_zero.data(), buf.contents(), snap_before_zero.size());
    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 4u, dt);
    rt.apply_brl(buf.mtl_buffer(), 0u, p_rows, 5u, dt);
    require(std::memcmp(buf.contents(), snap_before_zero.data(), snap_before_zero.size()) == 0,
            "BRL1 zero-delta SILU/ORTHO_ROT must perform zero writes (0-ULP)");

    // --- Step B: Decode step (is_boundary = 0) verifying slot latch persistence! ---
    //   row 0: "req_pos" (bnd=0, LOW route signal -> must KEEP latch=1 and fire!)
    //   row 1: "req_neg" (bnd=0, HIGH route signal -> must KEEP latch=0 and stay 0-ULP!)
    //   row 2: ""        (bnd=0, bypassed -> 0-ULP!)
    const uint32_t d_rows = 3u;
    rt.configure_brl_batch({"req_pos", "req_neg", ""}, {0u, 0u, 0u});

    std::vector<float> dec_f32(size_t(d_rows) * hidden);
    std::vector<size_t> dec_canaries;
    for (uint32_t r = 0u; r < d_rows; ++r) {
      dec_canaries.push_back(size_t(r) * hidden + zero_col);
      for (uint32_t c = 0u; c < hidden; ++c) {
        dec_f32[size_t(r) * hidden + c] =
            0.4f * static_cast<float>(std::cos(double(r + 1u) * 0.8 + double(c) * 0.021));
      }
    }
    dec_f32[0u * hidden + 0u] = -3.0f; dec_f32[0u * hidden + 1u] = -3.0f; // LOW signal on latched-ON req_pos
    dec_f32[1u * hidden + 0u] = 5.0f;  dec_f32[1u * hidden + 1u] = 5.0f;  // HIGH signal on latched-OFF req_neg

    std::vector<double> dec_exact_f64;
    std::vector<uint8_t> dec_raw_before;
    SharedBuffer dec_buf = upload_typed_rows(rt, dec_f32, dec_canaries, dt, dec_exact_f64, dec_raw_before);

    // Route sites on decode MUST NOT overwrite slot_latched!
    rt.apply_brl(dec_buf.mtl_buffer(), 0u, d_rows, 0u, dt);
    rt.apply_brl(dec_buf.mtl_buffer(), 0u, d_rows, 1u, dt);
    require(rt.brl_slot_latched(slots_a[1]) == 1 && rt.brl_slot_latched(slots_a[3]) == 0,
            "BRL1 decode step must preserve latched AutoRoute state");

    std::vector<double> dec_row0_in(dec_exact_f64.begin(), dec_exact_f64.begin() + hidden);
    const std::vector<double> dec_ref_silu = cpu_silu_row(dec_row0_in, blk_silu);
    rt.apply_brl(dec_buf.mtl_buffer(), 0u, d_rows, 2u, dt);

    const auto dec_after = decode_typed_buffer(dec_buf, size_t(d_rows) * hidden, dt);
    double dec_err = 0.0;
    for (uint32_t c = 0u; c < hidden; ++c) {
      dec_err = std::max(dec_err, std::fabs(dec_after[c] - dec_ref_silu[c]));
    }
    require(dec_err < silu_tol, "BRL1 decode latched-ON req_pos SILU parity failed");
    require(is_neg_zero_at(dec_buf, zero_col, dt),
            "BRL1 decode firing row must preserve -0.0 canary at zero-delta col");
    require(row_bits_equal(dec_buf, dec_raw_before, 1u, hidden, dt) &&
                row_bits_equal(dec_buf, dec_raw_before, 2u, hidden, dt),
            "BRL1 decode latched-OFF / bypassed rows must be 0-ULP");

    rt.finish_request("req_pos");
    require(rt.brl_request_slot("req_pos") == -1 && rt.brl_slot_latched(slots_a[1]) == 0,
            "finish_request must release and zero BRL1 slot");

    std::printf(
        "[PASS] BRL1 %s AutoRoute + SILU + ORTHO_ROT + decode latch + 0-ULP (silu_err=%.2e, ortho_err=%.2e)\n",
        dtype_name(dt), silu_max_err, ortho_max_err);
  }

  std::remove(path.c_str());
}

void test_brl1_explicit_routing(MetalRuntime &rt) {
  const uint32_t n_layers = 2u;
  const uint32_t hidden = 128u;
  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = false;

  beryl::common::ParsedBrl1Block blk;
  blk.site = 2u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.0f);
  blk.mat_a[0] = 1.0f;
  blk.aux = {0.0f, 0.0f};
  blk.mat_b.assign(2u * hidden, 0.0f);
  blk.mat_b[1] = 1.0f;
  brl.blocks = {blk};

  const auto brl_bytes = encode_brl1_chunk(brl);
  const std::string path = write_temp_file(
      "/tmp/beryl_metal_brl_explicit.bga",
      make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
  rt.load_bga_file(path, n_layers, hidden);

  const auto slots = rt.configure_brl_batch({"req_on", ""}, {0u, 0u});
  require(slots[0] >= 0 && rt.brl_slot_latched(slots[0]) == 1 && slots[1] == -1,
          "explicit-routing BRL1 must initialize allocated slot latched=1");

  std::vector<float> y(2u * hidden, 0.0f);
  y[0u * hidden + 0u] = 2.0f;
  y[1u * hidden + 0u] = 2.0f;
  const uint32_t nz = 0x80000000u;
  std::memcpy(&y[1u * hidden + 5u], &nz, 4);
  std::vector<uint8_t> raw_before(y.size() * 4u);
  std::memcpy(raw_before.data(), y.data(), raw_before.size());

  SharedBuffer buf = rt.allocate_shared_buffer(y.data(), y.size() * 4u);
  rt.apply_brl(buf.mtl_buffer(), 0u, 2u, 2u, ActivationDtype::F32);

  const auto *got = static_cast<const float *>(buf.contents());
  const float want_delta = 2.0f / (1.0f + std::exp(-2.0f));
  require(std::fabs(got[1] - want_delta) < 1e-5f, "explicit-routing BRL1 firing row mismatch");
  require(row_bits_equal(buf, raw_before, 1u, hidden, ActivationDtype::F32),
          "explicit-routing BRL1 bypassed row must be 0-ULP");

  std::remove(path.c_str());
  std::printf("[PASS] BRL1 explicit-routing (no AutoRoute) + 0-ULP\n");
}

void test_three_in_one_bga_async_pipeline(MetalRuntime &rt) {
  const uint32_t n_layers = 2u; // 4 sites: 0, 1, 2, 3
  const uint32_t hidden = 2048u;
  const uint32_t n_axes = 1u;

  // BGA3 core: site 1 axis 0 linear removal along e_0 (w=1.0, thresh=0.5)
  const uint32_t flags = BERYL_BGA_FLAG_HAS_DET | BERYL_BGA_FLAG_GATE_RELU |
                         BERYL_BGA_FLAG_HAS_BOP | BERYL_BGA_FLAG_HAS_BRL;
  std::vector<uint8_t> raw;
  write_u32(raw, beryl::common::kBgaMagicV3);
  write_u32(raw, 3u);
  write_u32(raw, n_layers);
  write_u32(raw, hidden);
  write_u32(raw, flags);
  write_u32(raw, 1u);
  write_u32(raw, n_axes);
  write_u32(raw, BERYL_BGA_MODE_LINEAR);

  std::vector<float> p4(4u * 1u * 4u, 0.0f);
  p4[(1u * 1u + 0u) * 4u + 0u] = 1.0f; // site 1: w=1.0
  p4[(1u * 1u + 0u) * 4u + 3u] = 0.5f; // site 1: thresh=0.5
  std::vector<float> dir_v(4u * 1u * hidden, 0.0f);
  std::vector<float> det_v(4u * 1u * hidden, 0.0f);
  dir_v[1u * hidden + 0u] = 1.0f;
  det_v[1u * hidden + 0u] = 1.0f;
  append_matrix(raw, p4, beryl::common::kBrlDtypeFp32);
  append_matrix(raw, dir_v, beryl::common::kBrlDtypeFp32);
  append_matrix(raw, det_v, beryl::common::kBrlDtypeFp32);

  // BOP1 probe at site 1 (same site as BGA3! Must observe PRE-BGA e_0 value because BOP1 runs first!)
  beryl::common::ParsedBop1 bop;
  bop.n_layers = n_layers;
  bop.n_embd = hidden;
  bop.n_probes = 1u;
  bop.specs = {{0, 1, 0.0f, 1.0f}}; // site 1
  bop.vecs.assign(hidden, 0.0f);
  bop.vecs[0] = 1.0f;
  const auto bop_bytes = encode_bop1_chunk(bop);
  raw.insert(raw.end(), bop_bytes.begin(), bop_bytes.end());

  // BRL1: AutoRoute at site 0 (along e_2, thresh=1.0), write SILU at site 2 (reads e_3, adds to e_4).
  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp16;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = true;
  brl.route_probe.thresh = 1.0f;
  brl.route_probe.sites = {0u};
  brl.route_probe.vecs.assign(hidden, 0.0f);
  brl.route_probe.vecs[2] = 1.0f;
  brl.route_probe.mus = {0.0f};
  brl.route_probe.inv_sds = {1.0f};

  beryl::common::ParsedBrl1Block blk;
  blk.site = 2u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.0f);
  blk.mat_a[0u * hidden + 3u] = 1.0f;
  blk.aux = {0.0f, 0.0f};
  blk.mat_b.assign(2u * hidden, 0.0f);
  blk.mat_b[0u * hidden + 4u] = 1.0f;
  brl.blocks = {blk};
  const auto brl_bytes = encode_brl1_chunk(brl);
  raw.insert(raw.end(), brl_bytes.begin(), brl_bytes.end());

  const std::string path = write_temp_file("/tmp/beryl_metal_3in1.bga", raw);
  rt.load_bga_file(path, n_layers, hidden);
  require(rt.has_residual() && rt.has_bop() && rt.has_brl(), "3-in-1 container flags mismatch");
  require(rt.site_active(0) && rt.site_active(1) && rt.site_active(2) && !rt.site_active(3),
          "3-in-1 active_sites union mismatch");

  // 3 rows in BF16 (exercises 2048D fast path + BOP1 + BRL1 on ONE async MTLCommandBuffer!):
  //   row 0: BGA ENABLE, BRL req_pos (e_0=2.0, e_2=2.0, e_3=2.0) -> BOP sees 2.0, BGA zeroes e_0, BRL writes e_4
  //   row 1: BGA ENABLE, BRL req_neg (e_0=2.0, e_2=0.25, e_3=2.0) -> BOP sees 2.0, BGA zeroes e_0, BRL 0-ULP on e_4
  //   row 2: BGA BYPASS, BRL ""      (e_0=2.0, e_2=2.0, e_3=2.0, -0.0 canary at e_5) -> BOP sees 2.0, entire row 0-ULP!
  const uint32_t rows = 3u;
  uint8_t tg[3] = {BERYL_TOKEN_GATE_ENABLE, BERYL_TOKEN_GATE_ENABLE, 0u};
  rt.configure_brl_batch({"req_pos", "req_neg", ""}, {1u, 1u, 0u});

  std::vector<uint16_t> init_bf(size_t(rows) * hidden, 0u);
  for (uint32_t r = 0u; r < rows; ++r) {
    init_bf[size_t(r) * hidden + 0u] = f32_to_bf16(2.0f);
    init_bf[size_t(r) * hidden + 2u] = f32_to_bf16(r == 1u ? 0.25f : 2.0f);
    init_bf[size_t(r) * hidden + 3u] = f32_to_bf16(2.0f);
    init_bf[size_t(r) * hidden + 5u] = 0x8000u; // BF16 -0.0 canary
  }
  std::vector<uint8_t> raw_before(init_bf.size() * 2u);
  std::memcpy(raw_before.data(), init_bf.data(), raw_before.size());
  SharedBuffer buf = rt.allocate_shared_buffer(init_bf.data(), raw_before.size());

  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)rt.mtl_command_queue();
  id<MTLCommandBuffer> cb = [q commandBuffer];
  for (uint32_t s = 0u; s < 2u * n_layers; ++s) {
    rt.apply_site(buf.mtl_buffer(), 0u, rows, s, ActivationDtype::BF16, tg, (__bridge void *)cb);
  }
  [cb commit];
  [cb waitUntilCompleted];
  require([cb status] == MTLCommandBufferStatusCompleted, "async 3-in-1 command buffer failed");

  // BOP1 observed PRE-BGA e_0 == 2.0 on all 3 rows!
  for (uint32_t r = 0u; r < rows; ++r) {
    require(std::fabs(rt.bop_scores()[r] - 2.0f) < 1e-4f,
            "3-in-1 BOP1 must observe activation BEFORE BGA mutates e_0");
  }

  const auto *got = static_cast<const uint16_t *>(buf.contents());
  const float want_e4 = 2.0f / (1.0f + std::exp(-2.0f));
  // Row 0: BGA zeroed e_0, BRL wrote e_4, -0.0 canary at e_5 preserved!
  require(std::fabs(bf16_to_f32(got[0u * hidden + 0u])) < 1e-3f, "3-in-1 row 0 BGA failed");
  require(std::fabs(bf16_to_f32(got[0u * hidden + 4u]) - want_e4) < 2e-2f, "3-in-1 row 0 BRL failed");
  require(got[0u * hidden + 5u] == 0x8000u, "3-in-1 row 0 -0.0 canary must be preserved");
  // Row 1: BGA zeroed e_0, BRL stayed 0-ULP on e_4!
  require(std::fabs(bf16_to_f32(got[1u * hidden + 0u])) < 1e-3f, "3-in-1 row 1 BGA failed");
  require(got[1u * hidden + 4u] == 0u, "3-in-1 row 1 unlatched BRL must not write e_4");
  // Row 2: completely bypassed -> 100% 0-ULP!
  require(row_bits_equal(buf, raw_before, 2u, hidden, ActivationDtype::BF16),
          "3-in-1 bypassed row 2 must be 100% 0-ULP");

  std::remove(path.c_str());
  std::printf("[PASS] 3-in-1 `.bga` (BGA3 2048D BF16 + BOP1 + BRL1) single-command-buffer async pipeline\n");
}

template <typename Fn>
bool expect_throws(Fn &&fn) {
  try {
    fn();
    return false;
  } catch (const std::exception &) {
    return true;
  }
}

void test_async_brl_multi_batch_isolation_and_deferred_slot_recycle(MetalRuntime &rt) {
  const uint32_t n_layers = 2u;
  const uint32_t hidden = 128u;
  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = true;
  brl.route_probe.thresh = 1.5f;
  brl.route_probe.sites = {0u, 1u};
  brl.route_probe.vecs.assign(2u * hidden, 0.0f);
  brl.route_probe.vecs[0u * hidden + 0u] = 1.0f;
  brl.route_probe.vecs[1u * hidden + 1u] = 1.0f;
  brl.route_probe.mus = {0.0f, 0.0f};
  brl.route_probe.inv_sds = {1.0f, 1.0f};

  beryl::common::ParsedBrl1Block blk;
  blk.site = 2u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.0f);
  blk.mat_a[0u * hidden + 2u] = 1.0f;
  blk.aux = {0.0f, 0.0f};
  blk.mat_b.assign(2u * hidden, 0.0f);
  blk.mat_b[0u * hidden + 4u] = 1.0f;
  brl.blocks = {blk};

  const auto brl_bytes = encode_brl1_chunk(brl);
  const std::string path = write_temp_file(
      "/tmp/beryl_metal_async_isolation.bga",
      make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
  rt.load_bga_file(path, n_layers, hidden);

  // Batch A: row 0 = req_a_pos (score=3.0 -> latch 1), row 1 = req_a_neg (score=0.0 -> latch 0).
  const auto slots_a = rt.configure_brl_batch({"req_a_pos", "req_a_neg"}, {1u, 1u});
  std::vector<float> ya(2u * hidden, 0.0f);
  ya[0u * hidden + 0u] = 1.5f; ya[0u * hidden + 1u] = 1.5f; ya[0u * hidden + 2u] = 2.0f;
  ya[1u * hidden + 0u] = 0.0f; ya[1u * hidden + 1u] = 0.0f; ya[1u * hidden + 2u] = 2.0f;
  const uint32_t nz = 0x80000000u;
  std::memcpy(&ya[0u * hidden + 7u], &nz, 4);
  std::memcpy(&ya[1u * hidden + 7u], &nz, 4);
  std::vector<uint8_t> ya_before(ya.size() * 4u);
  std::memcpy(ya_before.data(), ya.data(), ya_before.size());
  SharedBuffer buf_a = rt.allocate_shared_buffer(ya.data(), ya_before.size());

  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)rt.mtl_command_queue();
  id<MTLCommandBuffer> cb_a = [q commandBuffer];
  rt.apply_brl(buf_a.mtl_buffer(), 0u, 2u, 0u, ActivationDtype::F32, (__bridge void *)cb_a);
  rt.apply_brl(buf_a.mtl_buffer(), 0u, 2u, 1u, ActivationDtype::F32, (__bridge void *)cb_a);
  rt.apply_brl(buf_a.mtl_buffer(), 0u, 2u, 2u, ActivationDtype::F32, (__bridge void *)cb_a);
  require(rt.in_flight_async_batches() == 1u, "expected 1 in-flight async batch after cb_a encode");
  require(expect_throws([&]() { rt.reset_all_requests(); }),
          "reset_all_requests must fail closed while async batches are in flight");
  require(expect_throws([&]() { rt.load_table(rt.table()); }),
          "load_table must fail closed while async batches are in flight");

  // Finish batch A requests BEFORE cb_a commits/completes: slots MUST defer recycling!
  rt.finish_request("req_a_pos");
  rt.finish_request("req_a_neg");

  // Batch B (inverted roles, reusing request name "req_a_pos" on row 1):
  //   row 0 = req_b_neg (score=0.0 -> latch 0), row 1 = req_a_pos (score=3.0 -> latch 1).
  const auto slots_b = rt.configure_brl_batch({"req_b_neg", "req_a_pos"}, {1u, 1u});
  require(slots_b[0] != slots_a[0] && slots_b[0] != slots_a[1] &&
              slots_b[1] != slots_a[0] && slots_b[1] != slots_a[1],
          "deferred slot recycling must prevent batch B from colliding with in-flight batch A slots");

  std::vector<float> yb(2u * hidden, 0.0f);
  yb[0u * hidden + 0u] = 0.0f; yb[0u * hidden + 1u] = 0.0f; yb[0u * hidden + 2u] = 2.0f;
  yb[1u * hidden + 0u] = 2.0f; yb[1u * hidden + 1u] = 1.0f; yb[1u * hidden + 2u] = 2.0f;
  std::memcpy(&yb[0u * hidden + 7u], &nz, 4);
  std::memcpy(&yb[1u * hidden + 7u], &nz, 4);
  std::vector<uint8_t> yb_before(yb.size() * 4u);
  std::memcpy(yb_before.data(), yb.data(), yb_before.size());
  SharedBuffer buf_b = rt.allocate_shared_buffer(yb.data(), yb_before.size());

  id<MTLCommandBuffer> cb_b = [q commandBuffer];
  rt.apply_brl(buf_b.mtl_buffer(), 0u, 2u, 0u, ActivationDtype::F32, (__bridge void *)cb_b);
  rt.apply_brl(buf_b.mtl_buffer(), 0u, 2u, 1u, ActivationDtype::F32, (__bridge void *)cb_b);
  rt.apply_brl(buf_b.mtl_buffer(), 0u, 2u, 2u, ActivationDtype::F32, (__bridge void *)cb_b);
  require(rt.in_flight_async_batches() == 2u, "expected 2 in-flight async batches");

  [cb_a commit];
  [cb_b commit];
  [cb_a waitUntilCompleted];
  [cb_b waitUntilCompleted];
  require([cb_a status] == MTLCommandBufferStatusCompleted &&
              [cb_b status] == MTLCommandBufferStatusCompleted,
          "async command buffers cb_a/cb_b failed");

  const float want = 2.0f / (1.0f + std::exp(-2.0f));
  const auto *ga = static_cast<const float *>(buf_a.contents());
  const auto *gb = static_cast<const float *>(buf_b.contents());
  require(std::fabs(ga[0u * hidden + 4u] - want) < 1e-5f, "batch A row 0 should fire without contamination");
  require(is_neg_zero_at(buf_a, 0u * hidden + 7u, ActivationDtype::F32), "batch A row 0 -0.0 canary");
  require(row_bits_equal(buf_a, ya_before, 1u, hidden, ActivationDtype::F32),
          "batch A row 1 must stay 0-ULP despite batch B row 1 firing");

  require(row_bits_equal(buf_b, yb_before, 0u, hidden, ActivationDtype::F32),
          "batch B row 0 must stay 0-ULP despite batch A row 0 firing");
  require(std::fabs(gb[1u * hidden + 4u] - want) < 1e-5f, "batch B row 1 should fire without contamination");
  require(is_neg_zero_at(buf_b, 1u * hidden + 7u, ActivationDtype::F32), "batch B row 1 -0.0 canary");

  // Once all in-flight batches finish, deferred slots must be cleared and reset_all_requests unlocked.
  require(rt.in_flight_async_batches() == 0u, "in-flight count must drop to 0 after completion");
  require(rt.brl_slot_latched(slots_a[0]) == 0 && rt.brl_slot_latched(slots_a[1]) == 0,
          "deferred slots from batch A must be cleared back to 0 once in-flight drains");
  require(rt.brl_slot_latched(slots_b[1]) == 1 && rt.brl_slot_latched(slots_b[0]) == 0,
          "batch B active slots must retain their latched states");
  rt.reset_all_requests();

  std::remove(path.c_str());
  std::printf("[PASS] Async BRL1 multi-batch isolation + deferred slot recycling + in-flight guards\n");
}

void test_unretained_command_buffer_fail_closed(MetalRuntime &rt) {
  const uint32_t n_layers = 2u;
  const uint32_t hidden = 64u;
  const uint32_t n_axes = 1u;

  // Build 3-in-1 container with active BGA at site 0 and active BRL at site 2.
  const uint32_t flags = BERYL_BGA_FLAG_HAS_DET | BERYL_BGA_FLAG_GATE_RELU | BERYL_BGA_FLAG_HAS_BRL;
  std::vector<uint8_t> raw;
  write_u32(raw, beryl::common::kBgaMagicV3);
  write_u32(raw, 3u);
  write_u32(raw, n_layers);
  write_u32(raw, hidden);
  write_u32(raw, flags);
  write_u32(raw, 1u);
  write_u32(raw, n_axes);
  write_u32(raw, BERYL_BGA_MODE_LINEAR);

  std::vector<float> p4(4u * 1u * 4u, 0.0f);
  p4[0] = 1.0f; p4[3] = 0.5f;
  std::vector<float> dv(4u * 1u * hidden, 0.0f);
  dv[0] = 1.0f;
  append_matrix(raw, p4, beryl::common::kBrlDtypeFp32);
  append_matrix(raw, dv, beryl::common::kBrlDtypeFp32);
  append_matrix(raw, dv, beryl::common::kBrlDtypeFp32);

  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  beryl::common::ParsedBrl1Block blk;
  blk.site = 2u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.0f);
  blk.aux.assign(2u, 0.0f);
  blk.mat_b.assign(2u * hidden, 0.0f);
  brl.blocks = {blk};
  const auto brl_bytes = encode_brl1_chunk(brl);
  raw.insert(raw.end(), brl_bytes.begin(), brl_bytes.end());

  const std::string path = write_temp_file("/tmp/beryl_metal_unretained_test.bga", raw);
  rt.load_bga_file(path, n_layers, hidden);

  id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)rt.mtl_command_queue();
  const uint32_t big_rows = 4097u;
  SharedBuffer big_buf = rt.allocate_shared_buffer(size_t(big_rows) * hidden * sizeof(float));
  std::memset(big_buf.contents(), 0, big_buf.size_bytes());
  std::vector<uint8_t> big_tg(big_rows, BERYL_TOKEN_GATE_ENABLE);

  // 1. Unretained CB on BGA with rows > 4096 (needs temporary token_gate MTLBuffer) -> fail closed!
  id<MTLCommandBuffer> cb_unret1 = [q commandBufferWithUnretainedReferences];
  require(![cb_unret1 retainedReferences], "expected unretained command buffer");
  require(expect_throws([&]() {
            rt.apply_bga(big_buf.mtl_buffer(), 0u, big_rows, 0u, ActivationDtype::F32,
                         big_tg.data(), (__bridge void *)cb_unret1);
          }),
          "apply_bga must reject unretained CB when rows > 4096 needs temporary buffer");
  require(rt.in_flight_async_batches() == 0u, "rejected unretained CB must not leak in_flight");

  // 2. Unretained CB on BRL (needs per-dispatch snapshot buffers) -> fail closed!
  id<MTLCommandBuffer> cb_unret2 = [q commandBufferWithUnretainedReferences];
  require(expect_throws([&]() {
            rt.apply_brl(big_buf.mtl_buffer(), 0u, 2u, 2u, ActivationDtype::F32,
                         (__bridge void *)cb_unret2);
          }),
          "apply_brl must reject unretained CB");
  require(expect_throws([&]() {
            rt.apply_site(big_buf.mtl_buffer(), 0u, 2u, 2u, ActivationDtype::F32, nullptr,
                          (__bridge void *)cb_unret2);
          }),
          "apply_site must reject unretained CB when BRL site is active");
  require(rt.in_flight_async_batches() == 0u, "rejected unretained BRL CB must not leak in_flight");

  std::remove(path.c_str());
  std::printf("[PASS] Unretained MTLCommandBuffer fail-closed guards (BGA >4096 & BRL snapshots)\n");
}

void test_safe_math_zero_delta_neg_zero_and_silu_negative_tail(MetalRuntime &rt) {
  const uint32_t n_layers = 2u;
  const uint32_t hidden = 128u;
  const uint32_t c_zero_weight = 5u;
  const uint32_t c_exact_cancel = 9u;

  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = false;

  // Site 0: OP_LOWRANK_SILU with non-zero z[0] == z[1] > 0:
  //   col c_zero_weight: U_T[:, c] == 0 -> delta == 0.0f
  //   col c_exact_cancel: U_T[0, c] = +0.5f, U_T[1, c] = -0.5f -> exact cancellation delta == 0.0f
  //   col 20: U_T[0, 20] = +0.5f, U_T[1, 20] = +0.5f -> active non-zero update!
  beryl::common::ParsedBrl1Block blk_silu;
  blk_silu.site = 0u;
  blk_silu.rank = 2u;
  blk_silu.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk_silu.mat_a.assign(2u * hidden, 0.0f);
  blk_silu.mat_a[0u * hidden + 0u] = 1.0f;
  blk_silu.mat_a[1u * hidden + 0u] = 1.0f;
  blk_silu.aux = {0.5f, 0.5f};
  blk_silu.mat_b.assign(2u * hidden, 0.0f);
  blk_silu.mat_b[0u * hidden + c_exact_cancel] = 0.5f;
  blk_silu.mat_b[1u * hidden + c_exact_cancel] = -0.5f;
  blk_silu.mat_b[0u * hidden + 20u] = 0.5f;
  blk_silu.mat_b[1u * hidden + 20u] = 0.5f;

  // Site 1: OP_ORTHO_ROT with non-zero c != 0 and zero weight at c_zero_weight:
  //   Q_T[0] = e_0, Q_T[1] = e_1 -> orthonormal, zero on all other cols including c_zero_weight.
  beryl::common::ParsedBrl1Block blk_ortho;
  blk_ortho.site = 1u;
  blk_ortho.rank = 2u;
  blk_ortho.op_kind = beryl::common::kBrlOpOrthoRot;
  blk_ortho.mat_a.assign(2u * hidden, 0.0f);
  blk_ortho.mat_a[0u * hidden + 0u] = 1.0f;
  blk_ortho.mat_a[1u * hidden + 1u] = 1.0f;
  const float cs = std::cos(0.6f);
  const float sn = std::sin(0.6f);
  blk_ortho.aux = {cs - 1.0f, -sn, sn, cs - 1.0f};

  // Site 2: OP_LOWRANK_SILU negative tail (bias = -100, B = 0, U_T = 1, y = 0 -> exact 0-ULP skip).
  beryl::common::ParsedBrl1Block blk_neg_tail;
  blk_neg_tail.site = 2u;
  blk_neg_tail.rank = 2u;
  blk_neg_tail.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk_neg_tail.mat_a.assign(2u * hidden, 0.0f);
  blk_neg_tail.aux = {-100.0f, -100.0f};
  blk_neg_tail.mat_b.assign(2u * hidden, 1.0f);

  brl.blocks = {blk_silu, blk_ortho, blk_neg_tail};
  const auto brl_bytes = encode_brl1_chunk(brl);
  const std::string path = write_temp_file(
      "/tmp/beryl_metal_safe_math_neg_zero.bga",
      make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
  rt.load_bga_file(path, n_layers, hidden);

  const int32_t active_slot[1] = {0};
  const uint8_t bnd_zero[1] = {0u};
  rt.configure_brl_batch_slots(active_slot, bnd_zero, 1u);

  for (ActivationDtype dt : {ActivationDtype::F32, ActivationDtype::F16, ActivationDtype::BF16}) {
    // 1. Firing row with non-zero intermediate state preserves -0.0 on zero-delta columns.
    std::vector<float> y(hidden, 0.0f);
    y[0] = 1.5f;
    y[1] = 1.0f;
    std::vector<double> exact_f64;
    std::vector<uint8_t> raw_before;
    SharedBuffer buf = upload_typed_rows(rt, y, {c_zero_weight, c_exact_cancel}, dt, exact_f64, raw_before);

    rt.apply_brl(buf.mtl_buffer(), 0u, 1u, 0u, dt); // SILU
    auto dec0 = decode_typed_buffer(buf, hidden, dt);
    require(std::fabs(dec0[20]) > 0.5, "SILU active column 20 must update");
    require(is_neg_zero_at(buf, c_zero_weight, dt),
            "SILU firing row must preserve -0.0 on zero-weight column");
    require(is_neg_zero_at(buf, c_exact_cancel, dt),
            "SILU firing row must preserve -0.0 on exact-cancellation delta==0 column");

    rt.apply_brl(buf.mtl_buffer(), 0u, 1u, 1u, dt); // ORTHO_ROT
    auto dec1 = decode_typed_buffer(buf, hidden, dt);
    require(std::fabs(dec1[0] - 1.5) > 0.2, "ORTHO_ROT active column 0 must rotate");
    require(is_neg_zero_at(buf, c_zero_weight, dt) && is_neg_zero_at(buf, c_exact_cancel, dt),
            "ORTHO_ROT firing row must preserve -0.0 on zero-delta columns");

    // 2. Negative tail: bias=-100, B=0, U_T=1, y=0 (with -0.0 canaries) -> exact 0-ULP skip!
    std::vector<float> y_zero(hidden, 0.0f);
    std::vector<size_t> tail_canaries = {0u, 1u, c_zero_weight, c_exact_cancel, hidden - 1u};
    std::vector<double> tail_f64;
    std::vector<uint8_t> tail_before;
    SharedBuffer tail_buf = upload_typed_rows(rt, y_zero, tail_canaries, dt, tail_f64, tail_before);
    rt.apply_brl(tail_buf.mtl_buffer(), 0u, 1u, 2u, dt);
    require(std::memcmp(tail_buf.contents(), tail_before.data(), tail_before.size()) == 0,
            "SILU negative tail (bias=-100, B=0, U_T=1, y=0) must be exact 0-ULP skip");
  }

  std::remove(path.c_str());
  std::printf("[PASS] Safe math -0.0 bit preservation on firing zero-delta cols & bias=-100 0-ULP skip (F32/F16/BF16)\n");
}

void test_brl1_validation_and_direct_slots_no_autoroute(MetalRuntime &rt) {
  const uint32_t n_layers = 2u;
  const uint32_t hidden = 64u;
  beryl::common::ParsedBrl1 brl;
  brl.dtype_code = beryl::common::kBrlDtypeFp32;
  brl.n_layers = n_layers;
  brl.n_embd = hidden;
  brl.has_route_probe = false;

  beryl::common::ParsedBrl1Block blk;
  blk.site = 1u;
  blk.rank = 2u;
  blk.op_kind = beryl::common::kBrlOpLowrankSilu;
  blk.mat_a.assign(2u * hidden, 0.0f);
  blk.mat_a[0] = 1.0f;
  blk.aux = {0.0f, 0.0f};
  blk.mat_b.assign(2u * hidden, 0.0f);
  blk.mat_b[1] = 1.0f;
  brl.blocks = {blk};

  const auto brl_bytes = encode_brl1_chunk(brl);
  const std::string path = write_temp_file(
      "/tmp/beryl_metal_brl_direct_slots.bga",
      make_tail_only_bga(n_layers, hidden, nullptr, &brl_bytes));
  rt.load_bga_file(path, n_layers, hidden);

  // 1. Reject slot >= max_slots (default max_slots = 4096).
  const int32_t oob_slots[2] = {0, 4096};
  const uint8_t bnd_none[2] = {0u, 0u};
  require(expect_throws([&]() { rt.configure_brl_batch_slots(oob_slots, bnd_none, 2u); }),
          "configure_brl_batch_slots must reject slot >= max_slots");

  // 2. Reject duplicate boundary for the same slot >= 0 in one batch.
  const int32_t dup_slots[2] = {7, 7};
  const uint8_t dup_bnds[2] = {1u, 1u};
  require(expect_throws([&]() { rt.configure_brl_batch_slots(dup_slots, dup_bnds, 2u); }),
          "configure_brl_batch_slots must reject duplicate boundary on same slot");
  require(expect_throws([&]() { rt.configure_brl_batch({"dup_req", "dup_req"}, {1u, 1u}); }),
          "configure_brl_batch must reject duplicate boundary on same request");
  require(rt.brl_request_slot("dup_req") == -1,
          "rejected configure_brl_batch must not leak newly allocated slot");

  // 3. Multiple disabled rows (-1) with bnd=1 and multiple non-boundary rows on same slot are valid.
  const int32_t ok_slots[4] = {-1, -1, 7, 7};
  const uint8_t ok_bnds[4] = {1u, 1u, 1u, 0u};
  rt.configure_brl_batch_slots(ok_slots, ok_bnds, 4u);

  // 4. Without AutoRoute, direct configure_brl_batch_slots works immediately (default latch == 1)!
  const int32_t direct_slots[2] = {42, -1};
  const uint8_t direct_bnds[2] = {0u, 0u};
  rt.configure_brl_batch_slots(direct_slots, direct_bnds, 2u);
  require(rt.brl_slot_latched(42) == 1, "no-AutoRoute slot must default to latched=1");

  std::vector<float> y(2u * hidden, 0.0f);
  y[0u * hidden + 0u] = 2.0f;
  y[1u * hidden + 0u] = 2.0f;
  const uint32_t nz = 0x80000000u;
  std::memcpy(&y[1u * hidden + 3u], &nz, 4);
  std::vector<uint8_t> raw_before(y.size() * 4u);
  std::memcpy(raw_before.data(), y.data(), raw_before.size());

  SharedBuffer buf = rt.allocate_shared_buffer(y.data(), raw_before.size());
  rt.apply_brl(buf.mtl_buffer(), 0u, 2u, 1u, ActivationDtype::F32);

  const auto *got = static_cast<const float *>(buf.contents());
  const float want = 2.0f / (1.0f + std::exp(-2.0f));
  require(std::fabs(got[1] - want) < 1e-5f,
          "no-AutoRoute direct configure_brl_batch_slots slot=42 must fire");
  require(row_bits_equal(buf, raw_before, 1u, hidden, ActivationDtype::F32),
          "no-AutoRoute direct configure_brl_batch_slots slot=-1 must be 0-ULP");

  // 5. Failed load_table must leave previously loaded table intact (atomic publish).
  {
    beryl::metal::HostBgaTable bad = rt.table();
    bad.brl.blocks[0].rank = BERYL_BRL_MAX_RANK + 1u;
    require(expect_throws([&]() { rt.load_table(bad); }),
            "load_table must reject BRL1 rank > BERYL_BRL_MAX_RANK");
    require(rt.has_brl() && rt.table().hidden == hidden && rt.brl_slot_latched(42) == 1,
            "failed load_table must preserve previous valid table state");
  }

  std::remove(path.c_str());
  std::printf("[PASS] BRL1 duplicate-boundary / OOB slot rejection, atomic load_table & no-AutoRoute direct slots default latch=1\n");
}

} // namespace

int main() {
  @autoreleasepool {
    test_container_loader_modes();

    MetalRuntime rt(MetalRuntimeConfig{});
    std::printf("[beryl-metal] Runtime GPU: %s\n", rt.device_name().c_str());

    test_bop1_parity_and_overthink_logits(rt);
    test_brl1_autoroute_silu_orthorot_parity(rt);
    test_brl1_explicit_routing(rt);
    test_three_in_one_bga_async_pipeline(rt);
    test_async_brl_multi_batch_isolation_and_deferred_slot_recycle(rt);
    test_unretained_command_buffer_fail_closed(rt);
    test_safe_math_zero_delta_neg_zero_and_silu_negative_tail(rt);
    test_brl1_validation_and_direct_slots_no_autoroute(rt);

    std::printf("[PASS] All Apple Silicon Metal BOP1 + BRL1 + 3-in-1 parity tests passed.\n");
    return 0;
  }
}
