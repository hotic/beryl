#pragma once

// Header-only C++20 wire codec for single-format `.bga` containers
// (BGA v1-v3 core + optional BGX3 extension + optional embedded BOP1 / BRL1 chunks).
// Shared across CUDA, Apple Metal, and llama.cpp/ggml backends.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace beryl::common {

constexpr uint32_t kBgaMagicV1 = 0x31414742u;    // "BGA1"
constexpr uint32_t kBgaMagicV2 = 0x32414742u;    // "BGA2"
constexpr uint32_t kBgaMagicV3 = 0x33414742u;    // "BGA3"
constexpr uint32_t kBgaExtMagicV3 = 0x33584742u; // "BGX3"
constexpr uint32_t kBgaExtVersion = 1u;

constexpr uint32_t kBopMagic = 0x31504F42u;      // "BOP1"
constexpr uint32_t kBopMaxProbes = 16u;

constexpr uint32_t kBrlMagic = 0x314C5242u;      // "BRL1"
constexpr uint16_t kBrlVersion = 1u;

constexpr uint32_t kBgaMaxAxes = 8u;

constexpr uint32_t kBgaFlagHasDet = 1u << 0;
constexpr uint32_t kBgaFlagGateRelu = 1u << 1;
constexpr uint32_t kBgaFlagHasExt = 1u << 2;
constexpr uint32_t kBgaFlagHasBop = 1u << 3;
constexpr uint32_t kBgaFlagHasBrl = 1u << 4;
constexpr uint32_t kBgaProbeTailFlags = kBgaFlagHasBop;
constexpr uint32_t kBgaContainerTailFlags = kBgaFlagHasBop | kBgaFlagHasBrl;

constexpr uint32_t kBgaAxisLinear = 0u;
constexpr uint32_t kBgaAxisSpherical = 1u;
constexpr uint32_t kBgaAxisLinearThinkOnly = 2u;
constexpr uint32_t kBgaAxisSphericalThinkOnly = 3u;

constexpr uint32_t kBgaStagePrefill = 0x01u;
constexpr uint32_t kBgaStageThink = 0x02u;
constexpr uint32_t kBgaStageAnswer = 0x04u;
constexpr uint32_t kBgaStageAll = 0x07u;
constexpr uint32_t kBgaStageMasksAll = 0x77777777u;

constexpr uint32_t kBgaAggIsTap = 1u << 0;
constexpr uint32_t kBgaAggIsFirst = 1u << 1;
constexpr uint32_t kBgaAggReqCons = 1u << 2;

struct ParsedBgaFile {
    uint32_t version = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_axes = 1;
    uint32_t flags = 0;
    uint32_t gen = 1;
    uint32_t axis_modes = 0;
    uint32_t stage_masks = kBgaStageMasksAll;
    bool has_agg_gates = false;

    std::vector<float> params4;       // [2*L, A, 4] = (w, c, floor, thresh)
    std::vector<float> dir_v;         // [2*L, A, N]
    std::vector<float> det_v;         // [2*L, A, N] (empty when !has_det)
    std::vector<float> agg_cfg;       // [2*L, A, 4] = (flags_f, mu, inv_sd, agg_thresh)
    std::vector<uint8_t> active_site; // [2*L]

    // Optional embedded trailing chunks inside `.bga`.
    std::vector<uint8_t> bop_chunk;
    std::vector<uint8_t> brl_chunk;

    [[nodiscard]] uint32_t n_sites() const noexcept { return 2u * n_layers; }
    [[nodiscard]] bool has_residual() const noexcept { return n_axes > 0u; }
    [[nodiscard]] bool has_det() const noexcept { return (flags & kBgaFlagHasDet) != 0u && !det_v.empty(); }
    [[nodiscard]] bool has_bop() const noexcept { return !bop_chunk.empty(); }
    [[nodiscard]] bool has_brl() const noexcept { return !brl_chunk.empty(); }
};

struct ResolvedBundleBytes {
    bool has_bga = false;
    bool has_bop = false;
    bool has_brl = false;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;

    std::string bga_path;
    std::string bop_source;
    std::string brl_source;
    std::vector<uint8_t> bga_bytes;
    std::vector<uint8_t> bop_bytes;
    std::vector<uint8_t> brl_bytes;
};

namespace detail {

template <typename T>
inline bool read_pod(const uint8_t* data, size_t size, size_t& off, T& out) noexcept {
    if (off > size || size - off < sizeof(T)) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

inline std::string with_source(const std::string& msg, const std::string& source_label) {
    if (source_label.empty()) return msg;
    return msg + " in " + source_label;
}

inline bool is_bga_magic(uint32_t magic) noexcept {
    return magic == kBgaMagicV1 || magic == kBgaMagicV2 || magic == kBgaMagicV3;
}

inline bool read_file_bytes(const std::filesystem::path& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "failed to open file: " + path.string();
        return false;
    }
    const std::streamsize fsize = in.tellg();
    if (fsize < 0) {
        err = "failed to stat file: " + path.string();
        return false;
    }
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(fsize));
    if (fsize > 0 && !in.read(reinterpret_cast<char*>(out.data()), fsize)) {
        err = "failed to read file: " + path.string();
        return false;
    }
    return true;
}

inline bool peek_magic(const std::filesystem::path& path, uint32_t& magic) noexcept {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t m = 0u;
    if (!in.read(reinterpret_cast<char*>(&m), sizeof(m))) return false;
    magic = m;
    return true;
}

inline bool measure_brl1_chunk(const uint8_t* data, size_t size, size_t off,
                               uint32_t n_layers, uint32_t n_embd,
                               size_t& chunk_len, std::string& err, const std::string& source_label) {
    if (size - off < 64u) {
        err = with_source("truncated embedded BRL1 header", source_label);
        return false;
    }
    size_t pos = off;
    uint32_t magic = 0u;
    uint16_t ver = 0u, dtype_code = 0u;
    uint32_t clayers = 0u, cembd = 0u;
    uint16_t n_write = 0u, n_route = 0u, bk = 0u, cflags = 0u;
    uint64_t req_caps = 0u;
    uint32_t crc32 = 0u, resv = 0u;

    if (!read_pod(data, size, pos, magic) ||
        !read_pod(data, size, pos, ver) ||
        !read_pod(data, size, pos, dtype_code) ||
        !read_pod(data, size, pos, clayers) ||
        !read_pod(data, size, pos, cembd) ||
        !read_pod(data, size, pos, n_write) ||
        !read_pod(data, size, pos, n_route) ||
        !read_pod(data, size, pos, bk) ||
        !read_pod(data, size, pos, cflags) ||
        !read_pod(data, size, pos, req_caps) ||
        !read_pod(data, size, pos, crc32) ||
        !read_pod(data, size, pos, resv)) {
        err = with_source("truncated embedded BRL1 header", source_label);
        return false;
    }
    (void) req_caps;
    (void) crc32;
    pos += 24u; // 24-byte model_fingerprint

    if (magic != kBrlMagic || ver != kBrlVersion || cflags != 0u || resv != 0u ||
        clayers != n_layers || cembd != n_embd || n_write == 0u || dtype_code > 2u) {
        err = with_source("invalid embedded BRL1 chunk header", source_label);
        return false;
    }
    if ((n_route > 0u && bk != 1u) || (n_route == 0u && bk != 0u)) {
        err = with_source("invalid embedded BRL1 route_boundary_k", source_label);
        return false;
    }

    const uint64_t elem_bytes = (dtype_code == 2u) ? 4u : 2u;
    for (uint16_t i = 0u; i < n_write; ++i) {
        uint32_t site = 0u;
        uint16_t rank = 0u;
        uint8_t op_kind = 0u, blk_resv = 0u;
        if (!read_pod(data, size, pos, site) ||
            !read_pod(data, size, pos, rank) ||
            !read_pod(data, size, pos, op_kind) ||
            !read_pod(data, size, pos, blk_resv)) {
            err = with_source("truncated embedded BRL1 block header", source_label);
            return false;
        }
        if (blk_resv != 0u || site >= 2u * n_layers || rank == 0u || rank > n_embd) {
            err = with_source("invalid embedded BRL1 block header", source_label);
            return false;
        }
        uint64_t body = 0u;
        if (op_kind == 0u) {
            body = 2u * elem_bytes * uint64_t{rank} * uint64_t{n_embd} + 4u * uint64_t{rank};
        } else if (op_kind == 1u) {
            if (rank < 2u) {
                err = with_source("invalid embedded BRL1 ORTHO_ROT rank < 2", source_label);
                return false;
            }
            body = elem_bytes * uint64_t{rank} * uint64_t{n_embd} + 4u * uint64_t{rank} * uint64_t{rank};
        } else {
            err = with_source("unsupported embedded BRL1 op_kind", source_label);
            return false;
        }
        if (static_cast<uint64_t>(size - pos) < body) {
            err = with_source("truncated embedded BRL1 block payload", source_label);
            return false;
        }
        pos += static_cast<size_t>(body);
    }

    if (n_route > 0u) {
        const uint64_t rbytes = 4u + 4u * uint64_t{n_route} +
                                elem_bytes * uint64_t{n_route} * uint64_t{n_embd} +
                                8u * uint64_t{n_route};
        if (static_cast<uint64_t>(size - pos) < rbytes) {
            err = with_source("truncated embedded BRL1 AutoRoute payload", source_label);
            return false;
        }
        pos += static_cast<size_t>(rbytes);
    }

    chunk_len = pos - off;
    return true;
}

inline bool parse_tail_chunks(const uint8_t* data, size_t size, size_t off,
                              uint32_t n_layers, uint32_t n_embd, uint32_t flags,
                              std::vector<uint8_t>& bop_chunk,
                              std::vector<uint8_t>& brl_chunk,
                              std::string& err, const std::string& source_label) {
    while (off < size) {
        if (size - off < 32u) {
            err = with_source("truncated trailing chunk header", source_label);
            return false;
        }
        uint32_t cmagic = 0u;
        std::memcpy(&cmagic, data + off, sizeof(cmagic));
        if (cmagic == kBopMagic) {
            if (!bop_chunk.empty()) {
                err = with_source("duplicate embedded BOP1 chunk", source_label);
                return false;
            }
            uint32_t chdr[8]{};
            std::memcpy(chdr, data + off, sizeof(chdr));
            const uint32_t cver = chdr[1];
            const uint32_t clayers = chdr[2];
            const uint32_t cembd = chdr[3];
            const uint32_t ccount = chdr[4];
            if (cver != 1u || clayers != n_layers || cembd != n_embd ||
                ccount == 0u || ccount > kBopMaxProbes) {
                err = with_source("invalid embedded BOP1 chunk header", source_label);
                return false;
            }
            const uint64_t need = uint64_t{64u} + uint64_t{ccount} * (uint64_t{16u} + uint64_t{cembd} * 4u);
            if (static_cast<uint64_t>(size - off) < need) {
                err = with_source("truncated embedded BOP1 chunk payload", source_label);
                return false;
            }
            bop_chunk.assign(data + off, data + off + static_cast<size_t>(need));
            off += static_cast<size_t>(need);
        } else if (cmagic == kBrlMagic) {
            if (!brl_chunk.empty()) {
                err = with_source("duplicate embedded BRL1 chunk", source_label);
                return false;
            }
            size_t clen = 0u;
            if (!measure_brl1_chunk(data, size, off, n_layers, n_embd, clen, err, source_label)) {
                return false;
            }
            brl_chunk.assign(data + off, data + off + clen);
            off += clen;
        } else {
            err = with_source("unknown trailing chunk magic", source_label);
            return false;
        }
    }
    if ((flags & kBgaFlagHasBop) != 0u && bop_chunk.empty()) {
        err = with_source("BGA header sets BGA_FLAG_HAS_BOP without BOP1 chunk", source_label);
        return false;
    }
    if (!bop_chunk.empty() && (flags & kBgaFlagHasBop) == 0u) {
        err = with_source("embedded BOP1 chunk present without BGA_FLAG_HAS_BOP", source_label);
        return false;
    }
    if ((flags & kBgaFlagHasBrl) != 0u && brl_chunk.empty()) {
        err = with_source("BGA header sets BGA_FLAG_HAS_BRL without BRL1 chunk", source_label);
        return false;
    }
    if (!brl_chunk.empty() && (flags & kBgaFlagHasBrl) == 0u) {
        err = with_source("embedded BRL1 chunk present without BGA_FLAG_HAS_BRL", source_label);
        return false;
    }
    return true;
}

} // namespace detail

inline bool parse_bga_bytes(const uint8_t* data, size_t size, ParsedBgaFile& out, std::string& err,
                            uint32_t expected_layers = 0u, uint32_t expected_embd = 0u,
                            const std::string& source_label = {}, bool allow_probe_only = false) {
    if (data == nullptr || size < 32u) {
        err = detail::with_source("BGA file too small (< 32 bytes)", source_label);
        return false;
    }

    uint32_t hdr[8]{};
    std::memcpy(hdr, data, sizeof(hdr));
    const uint32_t magic = hdr[0];
    const uint32_t ver = hdr[1];
    const uint32_t n_layers = hdr[2];
    const uint32_t n_embd = hdr[3];
    const uint32_t flags = hdr[4];
    const uint32_t gen = hdr[5];
    const uint32_t n_axes = (ver == 1u) ? 1u : hdr[6];
    const uint32_t axis_modes = (ver >= 3u) ? (hdr[7] & 0xFFFFu) : 0u;

    if (!detail::is_bga_magic(magic)) {
        err = detail::with_source("invalid BGA magic", source_label);
        return false;
    }
    if (ver < 1u || ver > 3u) {
        err = detail::with_source("unsupported BGA version " + std::to_string(ver), source_label);
        return false;
    }
    if (n_layers == 0u || n_embd == 0u) {
        err = detail::with_source("invalid BGA header geometry", source_label);
        return false;
    }
    if ((expected_layers != 0u && n_layers != expected_layers) ||
        (expected_embd != 0u && n_embd != expected_embd)) {
        err = detail::with_source("BGA model shape mismatch", source_label);
        return false;
    }

    // Tail-only BGA3 container (n_axes == 0 with embedded BOP1 and/or BRL1 chunks).
    if (ver == 3u && n_axes == 0u && (flags & kBgaContainerTailFlags) != 0u) {
        if (!allow_probe_only) {
            err = detail::with_source("tail-only BGA container (n_axes=0) has no directional axes", source_label);
            return false;
        }
        ParsedBgaFile parsed;
        parsed.version = ver;
        parsed.n_layers = n_layers;
        parsed.n_embd = n_embd;
        parsed.n_axes = 0u;
        parsed.flags = flags;
        parsed.gen = gen;
        parsed.axis_modes = 0u;
        parsed.stage_masks = kBgaStageMasksAll;
        parsed.active_site.assign(static_cast<size_t>(2u * n_layers), 0u);
        if (!detail::parse_tail_chunks(data, size, 32u, n_layers, n_embd, flags,
                                       parsed.bop_chunk, parsed.brl_chunk, err, source_label)) {
            return false;
        }
        out = std::move(parsed);
        return true;
    }

    const uint32_t max_axes = (ver == 1u) ? 1u : (ver == 2u ? 4u : kBgaMaxAxes);
    if (n_axes == 0u || n_axes > max_axes) {
        err = detail::with_source("invalid BGA header geometry", source_label);
        return false;
    }
    for (uint32_t a = 0u; a < n_axes && a < kBgaMaxAxes; ++a) {
        const uint32_t mode = (axis_modes >> (2u * a)) & 3u;
        if (mode > kBgaAxisSphericalThinkOnly) {
            err = detail::with_source("unsupported BGA axis mode", source_label);
            return false;
        }
    }

    const uint64_t n_sites = uint64_t{2u} * n_layers;
    const bool has_det = (flags & kBgaFlagHasDet) != 0u;
    const uint64_t p4_elems = n_sites * n_axes * 4u;
    const uint64_t vec_elems = n_sites * n_axes * n_embd;
    const uint64_t p4_bytes = p4_elems * sizeof(float);
    const uint64_t vec_bytes = vec_elems * sizeof(float);
    const uint64_t core_bytes = 32u + p4_bytes + vec_bytes + (has_det ? vec_bytes : 0u);
    if (static_cast<uint64_t>(size) < core_bytes) {
        err = detail::with_source("truncated BGA payload", source_label);
        return false;
    }

    ParsedBgaFile parsed;
    parsed.version = ver;
    parsed.n_layers = n_layers;
    parsed.n_embd = n_embd;
    parsed.n_axes = n_axes;
    parsed.flags = flags;
    parsed.gen = gen;
    parsed.axis_modes = axis_modes;
    parsed.stage_masks = kBgaStageMasksAll;

    parsed.params4.resize(static_cast<size_t>(p4_elems));
    parsed.dir_v.resize(static_cast<size_t>(vec_elems));

    size_t off = 32u;
    std::memcpy(parsed.params4.data(), data + off, static_cast<size_t>(p4_bytes));
    off += static_cast<size_t>(p4_bytes);
    std::memcpy(parsed.dir_v.data(), data + off, static_cast<size_t>(vec_bytes));
    off += static_cast<size_t>(vec_bytes);
    if (has_det) {
        parsed.det_v.resize(static_cast<size_t>(vec_elems));
        std::memcpy(parsed.det_v.data(), data + off, static_cast<size_t>(vec_bytes));
        off += static_cast<size_t>(vec_bytes);
    }

    // Optional BGX3 extension block: per-axis stage masks & stateless cross-layer consensus gates.
    if (ver >= 3u && (flags & kBgaFlagHasExt) != 0u && off < size) {
        uint32_t ext_magic = 0u;
        uint32_t ext_ver = 0u;
        if (!detail::read_pod(data, size, off, ext_magic) ||
            !detail::read_pod(data, size, off, ext_ver) ||
            ext_magic != kBgaExtMagicV3 || ext_ver != kBgaExtVersion) {
            err = detail::with_source("invalid BGX3 extension header", source_label);
            return false;
        }
        if (size - off < 8u) {
            err = detail::with_source("truncated BGX3 stage masks", source_label);
            return false;
        }
        uint32_t packed_masks = 0u;
        for (uint32_t a = 0u; a < kBgaMaxAxes; ++a) {
            const uint32_t m = (a < n_axes) ? (static_cast<uint32_t>(data[off + a]) & 0x7u) : kBgaStageAll;
            packed_masks |= (m << (4u * a));
        }
        off += 8u;
        parsed.stage_masks = packed_masks;

        uint32_t n_agg = 0u;
        if (!detail::read_pod(data, size, off, n_agg) || n_agg > n_axes) {
            err = detail::with_source("invalid BGX3 n_agg_gates", source_label);
            return false;
        }
        if (n_agg > 0u) {
            parsed.has_agg_gates = true;
            parsed.agg_cfg.assign(static_cast<size_t>(p4_elems), 0.0f);
            for (uint32_t g = 0u; g < n_agg; ++g) {
                uint32_t axis_id = 0u;
                uint32_t n_taps = 0u;
                uint32_t k_consec = 0u;
                uint32_t decay = 0u;
                float ema_alpha = 0.0f;
                float agg_thresh = 0.0f;
                if (!detail::read_pod(data, size, off, axis_id) ||
                    !detail::read_pod(data, size, off, n_taps) ||
                    !detail::read_pod(data, size, off, ema_alpha) ||
                    !detail::read_pod(data, size, off, agg_thresh) ||
                    !detail::read_pod(data, size, off, k_consec) ||
                    !detail::read_pod(data, size, off, decay) ||
                    axis_id >= n_axes || n_taps == 0u) {
                    err = detail::with_source("malformed BGX3 AggGateSpec", source_label);
                    return false;
                }
                if (!std::isfinite(ema_alpha) || std::fabs(ema_alpha - 1.0f) > 1e-6f || k_consec != 1u) {
                    err = detail::with_source(
                        "unsupported stateful BGX3 AggGateSpec (runtime requires ema_alpha==1.0 and k_consec==1)",
                        source_label);
                    return false;
                }
                const uint64_t tap_bytes = uint64_t{n_taps} * sizeof(uint32_t);
                const uint64_t flt_bytes = uint64_t{n_taps} * sizeof(float);
                if (uint64_t{size - off} < tap_bytes + 2u * flt_bytes) {
                    err = detail::with_source("truncated BGX3 tap arrays", source_label);
                    return false;
                }
                std::vector<uint32_t> taps(n_taps);
                std::vector<float> mus(n_taps);
                std::vector<float> inv_sds(n_taps);
                std::memcpy(taps.data(), data + off, static_cast<size_t>(tap_bytes));
                off += static_cast<size_t>(tap_bytes);
                std::memcpy(mus.data(), data + off, static_cast<size_t>(flt_bytes));
                off += static_cast<size_t>(flt_bytes);
                std::memcpy(inv_sds.data(), data + off, static_cast<size_t>(flt_bytes));
                off += static_cast<size_t>(flt_bytes);

                uint32_t first_tap = static_cast<uint32_t>(n_sites);
                for (uint32_t s : taps) {
                    if (s >= n_sites) {
                        err = detail::with_source("BGX3 tap site out of range", source_label);
                        return false;
                    }
                    first_tap = std::min(first_tap, s);
                }
                for (uint32_t i = 0u; i < n_taps; ++i) {
                    const uint32_t s = taps[i];
                    const size_t base = (static_cast<size_t>(s) * n_axes + axis_id) * 4u;
                    const uint32_t f = kBgaAggIsTap | (s == first_tap ? kBgaAggIsFirst : 0u);
                    parsed.agg_cfg[base + 0u] = static_cast<float>(f);
                    parsed.agg_cfg[base + 1u] = mus[i];
                    parsed.agg_cfg[base + 2u] = inv_sds[i];
                }
                for (uint32_t s = first_tap; s < n_sites; ++s) {
                    const size_t base = (static_cast<size_t>(s) * n_axes + axis_id) * 4u;
                    const uint32_t f_prev = static_cast<uint32_t>(parsed.agg_cfg[base + 0u]);
                    parsed.agg_cfg[base + 0u] = static_cast<float>(f_prev | kBgaAggReqCons);
                    parsed.agg_cfg[base + 3u] = agg_thresh;
                }
            }
        }
    }

    // Optional tail-appended BOP1 / BRL1 chunks.
    if (off < size || (flags & kBgaContainerTailFlags) != 0u) {
        if (!detail::parse_tail_chunks(data, size, off, n_layers, n_embd, flags,
                                       parsed.bop_chunk, parsed.brl_chunk, err, source_label)) {
            return false;
        }
    }

    parsed.active_site.assign(static_cast<size_t>(n_sites), 0u);
    for (uint32_t s = 0u; s < n_sites; ++s) {
        for (uint32_t a = 0u; a < n_axes; ++a) {
            const size_t base = (static_cast<size_t>(s) * n_axes + a) * 4u;
            const bool w_act = parsed.params4[base] != 0.0f;
            const bool tap_act = parsed.has_agg_gates &&
                ((static_cast<uint32_t>(parsed.agg_cfg[base]) & kBgaAggIsTap) != 0u);
            if (w_act || tap_act) {
                parsed.active_site[s] = 1u;
                break;
            }
        }
    }

    out = std::move(parsed);
    return true;
}

inline bool load_bga_file(const std::string& path, ParsedBgaFile& out, std::string& err,
                          uint32_t expected_layers = 0u, uint32_t expected_embd = 0u,
                          bool allow_probe_only = false) {
    std::vector<uint8_t> raw;
    if (!detail::read_file_bytes(std::filesystem::path(path), raw, err)) {
        return false;
    }
    return parse_bga_bytes(raw.data(), raw.size(), out, err, expected_layers, expected_embd,
                           path, allow_probe_only);
}

// Single-format `.bga` container resolver matching Python `beryl.bundle.load_bundle`.
// Rejects non-`.bga` files and directories (fail-closed).
inline bool resolve_bundle_path(const std::string& path_str, ResolvedBundleBytes& out, std::string& err,
                                uint32_t expected_layers = 0u, uint32_t expected_embd = 0u) {
    namespace fs = std::filesystem;
    out = ResolvedBundleBytes{};
    const fs::path p(path_str);
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        err = "Beryl .bga file not found: " + path_str;
        return false;
    }
    if (!fs::is_regular_file(p, ec)) {
        err = "Beryl expects a single .bga file path: " + path_str;
        return false;
    }

    uint32_t magic = 0u;
    if (!detail::peek_magic(p, magic) || !detail::is_bga_magic(magic)) {
        err = "expected a .bga file (magic BGA1/BGA2/BGA3): " + path_str;
        return false;
    }

    std::vector<uint8_t> raw;
    if (!detail::read_file_bytes(p, raw, err)) return false;

    ParsedBgaFile parsed;
    if (!parse_bga_bytes(raw.data(), raw.size(), parsed, err, expected_layers, expected_embd,
                         p.string(), /*allow_probe_only=*/true)) {
        return false;
    }

    out.n_layers = parsed.n_layers;
    out.n_embd = parsed.n_embd;
    if (parsed.has_residual()) {
        out.has_bga = true;
        out.bga_path = p.string();
        out.bga_bytes = std::move(raw);
    }
    if (parsed.has_bop()) {
        out.has_bop = true;
        out.bop_source = p.string() + "#BOP1";
        out.bop_bytes = std::move(parsed.bop_chunk);
    }
    if (parsed.has_brl()) {
        out.has_brl = true;
        out.brl_source = p.string() + "#BRL1";
        out.brl_bytes = std::move(parsed.brl_chunk);
    }
    return true;
}

} // namespace beryl::common
