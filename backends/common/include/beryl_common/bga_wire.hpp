#pragma once

// Header-only C++20 wire codec for single-format `.bga` containers
// (BGA v1-v3 core + optional BGX3 extension + optional embedded BOP1 / BRL1 chunks).
// Shared across CUDA, Apple Metal, and llama.cpp/ggml backends.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace beryl::common {

static_assert(std::endian::native == std::endian::little,
              "Beryl .bga binary wire format requires a little-endian target architecture");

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
constexpr uint32_t kBgaSupportedFlags =
    kBgaFlagHasDet | kBgaFlagGateRelu | kBgaFlagHasExt | kBgaFlagHasBop | kBgaFlagHasBrl;

constexpr uint64_t kBrlCapLowrankSilu = 1ull << 0;
constexpr uint64_t kBrlCapOrthoRot = 1ull << 1;
constexpr uint64_t kBrlCapAutoRoute = 1ull << 2;
constexpr uint64_t kBrlSupportedCaps = kBrlCapLowrankSilu | kBrlCapOrthoRot | kBrlCapAutoRoute;

constexpr uint16_t kBrlDtypeFp16 = 0u;
constexpr uint16_t kBrlDtypeBf16 = 1u;
constexpr uint16_t kBrlDtypeFp32 = 2u;

constexpr uint8_t kBrlOpLowrankSilu = 0u;
constexpr uint8_t kBrlOpOrthoRot = 1u;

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

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool all_finite(const std::vector<float>& vals) noexcept {
    for (float v : vals) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

// IEEE 802.3 CRC-32 over a BRL1 chunk with header CRC field [32..36) zeroed.
inline uint32_t compute_brl1_crc32(const uint8_t* chunk, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t byte = (i >= 32u && i < 36u) ? 0u : chunk[i];
        crc ^= static_cast<uint32_t>(byte);
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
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

inline bool is_finite_brl_tensor(const uint8_t* ptr, uint64_t count, uint16_t dtype_code) noexcept {
    if (dtype_code == 0u) {
        // IEEE-754 binary16: exponent bits [14..10] == 0x1F indicates Inf or NaN.
        for (uint64_t i = 0u; i < count; ++i) {
            uint16_t u = 0u;
            std::memcpy(&u, ptr + i * 2u, 2u);
            if ((u & 0x7C00u) == 0x7C00u) return false;
        }
        return true;
    }
    if (dtype_code == 1u) {
        // bfloat16: exponent bits [14..7] == 0xFF indicates Inf or NaN.
        for (uint64_t i = 0u; i < count; ++i) {
            uint16_t u = 0u;
            std::memcpy(&u, ptr + i * 2u, 2u);
            if ((u & 0x7F80u) == 0x7F80u) return false;
        }
        return true;
    }
    for (uint64_t i = 0u; i < count; ++i) {
        float f = 0.0f;
        std::memcpy(&f, ptr + i * 4u, 4u);
        if (!std::isfinite(f)) return false;
    }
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
    pos += 24u; // 24-byte model_fingerprint

    if (magic != kBrlMagic || ver != kBrlVersion || cflags != 0u || resv != 0u ||
        clayers != n_layers || cembd != n_embd || n_write == 0u || dtype_code > 2u) {
        err = with_source("invalid embedded BRL1 chunk header", source_label);
        return false;
    }
    if ((req_caps & ~kBrlSupportedCaps) != 0ull) {
        err = with_source("unsupported must-understand BRL1 capabilities", source_label);
        return false;
    }
    if ((n_route > 0u && bk != 1u) || (n_route == 0u && bk != 0u)) {
        err = with_source("invalid embedded BRL1 route_boundary_k", source_label);
        return false;
    }

    const uint64_t max_sites = uint64_t{2u} * uint64_t{n_layers};
    const uint64_t elem_bytes = (dtype_code == 2u) ? 4u : 2u;
    uint64_t seen_caps = 0ull;
    uint32_t first_write_site = 0u;
    uint32_t prev_write_site = 0u;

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
        if (blk_resv != 0u || uint64_t{site} >= max_sites || rank == 0u || rank > n_embd) {
            err = with_source("invalid embedded BRL1 block header", source_label);
            return false;
        }
        if (i == 0u) {
            first_write_site = site;
        } else if (site <= prev_write_site) {
            err = with_source("BRL1 write sites must be strictly ascending", source_label);
            return false;
        }
        prev_write_site = site;

        uint64_t body = 0u;
        if (op_kind == 0u) {
            seen_caps |= kBrlCapLowrankSilu;
            body = 2u * elem_bytes * uint64_t{rank} * uint64_t{n_embd} + 4u * uint64_t{rank};
        } else if (op_kind == 1u) {
            seen_caps |= kBrlCapOrthoRot;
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
        if (op_kind == 0u) {
            const uint64_t mat_elems = uint64_t{rank} * uint64_t{n_embd};
            const size_t b_off = pos + static_cast<size_t>(elem_bytes * mat_elems);
            const size_t ut_off = b_off + static_cast<size_t>(4u * uint64_t{rank});
            if (!is_finite_brl_tensor(data + pos, mat_elems, dtype_code) ||
                !is_finite_brl_tensor(data + b_off, rank, 2u) ||
                !is_finite_brl_tensor(data + ut_off, mat_elems, dtype_code)) {
                err = with_source("non-finite weight in embedded BRL1 LOWRANK_SILU block", source_label);
                return false;
            }
        } else {
            const uint64_t q_elems = uint64_t{rank} * uint64_t{n_embd};
            const size_t m_off = pos + static_cast<size_t>(elem_bytes * q_elems);
            if (!is_finite_brl_tensor(data + pos, q_elems, dtype_code) ||
                !is_finite_brl_tensor(data + m_off, uint64_t{rank} * uint64_t{rank}, 2u)) {
                err = with_source("non-finite weight in embedded BRL1 ORTHO_ROT block", source_label);
                return false;
            }
        }
        pos += static_cast<size_t>(body);
    }

    if (n_route > 0u) {
        seen_caps |= kBrlCapAutoRoute;
        const uint64_t rbytes = 4u + 4u * uint64_t{n_route} +
                                elem_bytes * uint64_t{n_route} * uint64_t{n_embd} +
                                8u * uint64_t{n_route};
        if (static_cast<uint64_t>(size - pos) < rbytes) {
            err = with_source("truncated embedded BRL1 AutoRoute payload", source_label);
            return false;
        }
        size_t rpos = pos;
        float r_thresh = 0.0f;
        if (!read_pod(data, size, rpos, r_thresh) || !std::isfinite(r_thresh)) {
            err = with_source("non-finite BRL1 AutoRoute threshold", source_label);
            return false;
        }
        uint32_t prev_rs = 0u;
        uint32_t last_rs = 0u;
        for (uint16_t i = 0u; i < n_route; ++i) {
            uint32_t rs = 0u;
            if (!read_pod(data, size, rpos, rs) || uint64_t{rs} >= max_sites) {
                err = with_source("BRL1 route site out of range", source_label);
                return false;
            }
            if (i > 0u && rs <= prev_rs) {
                err = with_source("BRL1 route sites must be strictly ascending", source_label);
                return false;
            }
            prev_rs = rs;
            last_rs = rs;
        }
        if (last_rs >= first_write_site) {
            err = with_source("BRL1 causality violation: max(route_sites) >= min(write_sites)", source_label);
            return false;
        }
        const uint64_t rvec_elems = uint64_t{n_route} * uint64_t{n_embd};
        if (!is_finite_brl_tensor(data + rpos, rvec_elems, dtype_code)) {
            err = with_source("non-finite BRL1 AutoRoute vector element", source_label);
            return false;
        }
        rpos += static_cast<size_t>(elem_bytes * rvec_elems);
        for (uint16_t i = 0u; i < n_route; ++i) {
            float mu = 0.0f;
            if (!read_pod(data, size, rpos, mu) || !std::isfinite(mu)) {
                err = with_source("non-finite BRL1 AutoRoute mu", source_label);
                return false;
            }
        }
        for (uint16_t i = 0u; i < n_route; ++i) {
            float inv_sd = 0.0f;
            if (!read_pod(data, size, rpos, inv_sd) || !std::isfinite(inv_sd) || !(inv_sd > 0.0f)) {
                err = with_source("invalid BRL1 AutoRoute inv_sd", source_label);
                return false;
            }
        }
        pos += static_cast<size_t>(rbytes);
    }

    if ((req_caps & seen_caps) != seen_caps) {
        err = with_source("BRL1 required_caps missing used feature bits", source_label);
        return false;
    }

    const size_t total_len = pos - off;
    const uint32_t actual_crc = compute_brl1_crc32(data + off, total_len);
    if (actual_crc != crc32) {
        err = with_source("BRL1 CRC32 integrity mismatch", source_label);
        return false;
    }

    chunk_len = total_len;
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
    if ((flags & ~kBgaSupportedFlags) != 0u) {
        err = detail::with_source("unsupported BGA header flags", source_label);
        return false;
    }
    if (ver < 3u && ((flags & (kBgaFlagHasExt | kBgaContainerTailFlags)) != 0u || hdr[7] != 0u)) {
        err = detail::with_source("BGA3 flags or axis_modes present in pre-v3 header", source_label);
        return false;
    }
    if ((expected_layers != 0u && n_layers != expected_layers) ||
        (expected_embd != 0u && n_embd != expected_embd)) {
        err = detail::with_source("BGA model shape mismatch", source_label);
        return false;
    }

    // Tail-only BGA3 container (n_axes == 0 with embedded BOP1 and/or BRL1 chunks).
    if (ver == 3u && n_axes == 0u && (flags & kBgaContainerTailFlags) != 0u) {
        if ((flags & kBgaFlagHasExt) != 0u) {
            err = detail::with_source("tail-only BGA container (n_axes=0) cannot carry BGX3", source_label);
            return false;
        }
        if (!allow_probe_only) {
            err = detail::with_source("tail-only BGA container (n_axes=0) has no directional axes", source_label);
            return false;
        }
        uint64_t n_sites_tail = 0u;
        if (!detail::checked_mul_u64(2u, n_layers, n_sites_tail) ||
            n_sites_tail > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            err = detail::with_source("BGA layer count overflow", source_label);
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
        parsed.active_site.assign(static_cast<size_t>(n_sites_tail), 0u);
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

    uint64_t n_sites = 0u;
    uint64_t site_axes = 0u;
    uint64_t p4_elems = 0u;
    uint64_t vec_elems = 0u;
    uint64_t p4_bytes = 0u;
    uint64_t vec_bytes = 0u;
    uint64_t core_bytes = 32u;
    const bool has_det = (flags & kBgaFlagHasDet) != 0u;
    if (!detail::checked_mul_u64(2u, n_layers, n_sites) ||
        !detail::checked_mul_u64(n_sites, n_axes, site_axes) ||
        !detail::checked_mul_u64(site_axes, 4u, p4_elems) ||
        !detail::checked_mul_u64(site_axes, n_embd, vec_elems) ||
        !detail::checked_mul_u64(p4_elems, sizeof(float), p4_bytes) ||
        !detail::checked_mul_u64(vec_elems, sizeof(float), vec_bytes) ||
        !detail::checked_add_u64(core_bytes, p4_bytes, core_bytes) ||
        !detail::checked_add_u64(core_bytes, vec_bytes, core_bytes) ||
        (has_det && !detail::checked_add_u64(core_bytes, vec_bytes, core_bytes)) ||
        core_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = detail::with_source("BGA tensor byte size overflow", source_label);
        return false;
    }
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

    if (!detail::all_finite(parsed.params4) || !detail::all_finite(parsed.dir_v) ||
        (has_det && !detail::all_finite(parsed.det_v))) {
        err = detail::with_source("BGA payload contains NaN or Inf", source_label);
        return false;
    }

    // Optional BGX3 extension block: MUST fail closed when kBgaFlagHasExt is set even if truncated at core_bytes.
    if ((flags & kBgaFlagHasExt) != 0u) {
        uint32_t ext_magic = 0u;
        uint32_t ext_ver = 0u;
        if (!detail::read_pod(data, size, off, ext_magic) ||
            !detail::read_pod(data, size, off, ext_ver) ||
            ext_magic != kBgaExtMagicV3 || ext_ver != kBgaExtVersion) {
            err = detail::with_source("invalid or truncated BGX3 extension header", source_label);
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
            uint32_t seen_axes_mask = 0u;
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
                    axis_id >= n_axes || n_taps == 0u || decay == 0u || !std::isfinite(agg_thresh)) {
                    err = detail::with_source("malformed BGX3 AggGateSpec", source_label);
                    return false;
                }
                if ((seen_axes_mask & (1u << axis_id)) != 0u) {
                    err = detail::with_source("duplicate BGX3 AggGateSpec for axis", source_label);
                    return false;
                }
                seen_axes_mask |= (1u << axis_id);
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

                if (!detail::all_finite(mus) || !detail::all_finite(inv_sds)) {
                    err = detail::with_source("BGX3 tap parameters contain NaN or Inf", source_label);
                    return false;
                }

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

struct ParsedBop1ProbeSpec {
    int32_t layer = 0;
    int32_t half = 0;
    float mu = 0.0f;
    float inv_sd = 1.0f;

    [[nodiscard]] uint32_t site() const noexcept {
        return 2u * static_cast<uint32_t>(layer) + static_cast<uint32_t>(half);
    }
};

struct ParsedBop1Config {
    float ema_alpha = 0.10f;
    float thresh = 2.20f;
    float k_consec = 32.0f;
    float min_think_toks = 384.0f;
    float bias_init = 2.0f;
    float bias_step = 0.08f;
    float max_bias = 12.0f;
    float decay_rate = 2.0f;
};

struct ParsedBop1 {
    uint32_t version = 1u;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    uint32_t n_probes = 0u;
    uint32_t gen = 1u;
    ParsedBop1Config cfg{};
    std::vector<ParsedBop1ProbeSpec> specs;
    std::vector<float> vecs; // [n_probes, n_embd] row-major FP32
};

struct OverthinkTrackerState {
    int32_t think_toks = 0;
    float ema = 0.0f;
    int32_t streak = 0;
    int32_t excess = 0;

    void reset() noexcept {
        think_toks = 0;
        ema = 0.0f;
        streak = 0;
        excess = 0;
    }

    // Matches Python `beryl.probes.OverthinkTracker.step` and CUDA `overthink_step`.
    float step(float z_score, const ParsedBop1Config& cfg) noexcept {
        if (!std::isfinite(z_score)) return 0.0f;
        ++think_toks;
        const float alpha = std::isfinite(cfg.ema_alpha)
                                ? std::min(1.0f, std::max(0.01f, cfg.ema_alpha))
                                : 0.15f;
        if (think_toks == 1) {
            ema = z_score;
        } else {
            ema = (1.0f - alpha) * ema + alpha * z_score;
        }
        if (!std::isfinite(cfg.min_think_toks) || static_cast<float>(think_toks) < cfg.min_think_toks) {
            return 0.0f;
        }
        if (!std::isfinite(cfg.thresh) || !std::isfinite(cfg.max_bias)) {
            return 0.0f;
        }
        const float k_clamped = std::isfinite(cfg.k_consec)
                                    ? std::min(1000000.0f, std::max(1.0f, cfg.k_consec))
                                    : 1.0f;
        const float d_clamped = std::isfinite(cfg.decay_rate)
                                    ? std::min(1000000.0f, std::max(1.0f, cfg.decay_rate))
                                    : 1.0f;
        const int32_t k_req = std::max<int32_t>(1, std::min<int32_t>(1000000, static_cast<int32_t>(std::lround(k_clamped))));
        const int32_t dec = std::max<int32_t>(1, std::min<int32_t>(1000000, static_cast<int32_t>(std::lround(d_clamped))));
        if (ema > cfg.thresh) {
            ++streak;
            if (streak >= k_req) {
                ++excess;
            }
        } else {
            streak = std::max<int32_t>(0, streak - dec);
            excess = std::max<int32_t>(0, excess - 1);
        }
        if (excess <= 0 || cfg.max_bias <= 0.0f) {
            return 0.0f;
        }
        const float bi = std::isfinite(cfg.bias_init) ? std::max(0.0f, cfg.bias_init) : 0.0f;
        const float bs = std::isfinite(cfg.bias_step) ? std::max(0.0f, cfg.bias_step) : 0.0f;
        return std::min(cfg.max_bias, bi + bs * static_cast<float>(excess - 1));
    }
};

struct ParsedBrl1Block {
    uint32_t site = 0u;
    uint16_t rank = 0u;
    uint8_t op_kind = kBrlOpLowrankSilu;
    std::vector<float> mat_a; // LOWRANK_SILU: B [rank, n_embd]; ORTHO_ROT: Q_T [rank, n_embd]
    std::vector<float> aux;   // LOWRANK_SILU: b [rank]; ORTHO_ROT: M [rank, rank]
    std::vector<float> mat_b; // LOWRANK_SILU: U_T [rank, n_embd]; ORTHO_ROT: empty
};

struct ParsedBrl1RouteProbe {
    float thresh = 0.0f;
    std::vector<uint32_t> sites;
    std::vector<float> vecs;    // [n_route, n_embd] row-major FP32
    std::vector<float> mus;     // [n_route]
    std::vector<float> inv_sds; // [n_route]
};

struct ParsedBrl1 {
    uint16_t version = kBrlVersion;
    uint16_t dtype_code = kBrlDtypeFp16;
    uint32_t n_layers = 0u;
    uint32_t n_embd = 0u;
    uint64_t required_caps = 0ull;
    uint8_t model_fingerprint[24] = {};
    std::vector<ParsedBrl1Block> blocks;
    bool has_route_probe = false;
    ParsedBrl1RouteProbe route_probe;
};

namespace detail {

inline float wire_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float wire_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bool decode_brl_matrix_f32(const uint8_t* data, size_t size, size_t& pos,
                                  size_t count, uint16_t dtype_code, std::vector<float>& out) noexcept {
    const size_t elem_bytes = (dtype_code == kBrlDtypeFp32) ? 4u : 2u;
    if (pos > size || (size - pos) / elem_bytes < count) return false;
    out.resize(count);
    if (dtype_code == kBrlDtypeFp32) {
        std::memcpy(out.data(), data + pos, count * 4u);
    } else if (dtype_code == kBrlDtypeFp16) {
        for (size_t i = 0u; i < count; ++i) {
            uint16_t u = 0u;
            std::memcpy(&u, data + pos + i * 2u, 2u);
            out[i] = wire_fp16_to_f32(u);
        }
    } else if (dtype_code == kBrlDtypeBf16) {
        for (size_t i = 0u; i < count; ++i) {
            uint16_t u = 0u;
            std::memcpy(&u, data + pos + i * 2u, 2u);
            out[i] = wire_bf16_to_f32(u);
        }
    } else {
        return false;
    }
    pos += count * elem_bytes;
    return all_finite(out);
}

} // namespace detail

inline bool parse_bop1_bytes(const uint8_t* data, size_t size, ParsedBop1& out, std::string& err,
                             uint32_t expected_layers = 0u, uint32_t expected_embd = 0u,
                             const std::string& source_label = {}) {
    if (!data || size < 64u) {
        err = detail::with_source("BOP1 chunk too small (< 64 bytes)", source_label);
        return false;
    }
    uint32_t hdr[8]{};
    std::memcpy(hdr, data, sizeof(hdr));
    if (hdr[0] != kBopMagic || hdr[1] != 1u) {
        err = detail::with_source("invalid BOP1 magic or version", source_label);
        return false;
    }
    const uint32_t n_layers = hdr[2];
    const uint32_t n_embd = hdr[3];
    const uint32_t n_probes = hdr[4];
    const uint32_t gen = hdr[5];
    if (n_layers == 0u || n_layers > (std::numeric_limits<uint32_t>::max() / 2u) ||
        n_embd == 0u || n_probes == 0u || n_probes > kBopMaxProbes) {
        err = detail::with_source("invalid BOP1 geometry or probe count", source_label);
        return false;
    }
    if ((expected_layers != 0u && n_layers != expected_layers) ||
        (expected_embd != 0u && n_embd != expected_embd)) {
        err = detail::with_source("BOP1 model shape mismatch", source_label);
        return false;
    }
    const uint64_t expected_bytes = uint64_t{64u} + uint64_t{n_probes} * (uint64_t{16u} + uint64_t{n_embd} * 4u);
    if (static_cast<uint64_t>(size) < expected_bytes) {
        err = detail::with_source("truncated BOP1 chunk payload", source_label);
        return false;
    }

    float cfg_f[8]{};
    std::memcpy(cfg_f, data + 32u, sizeof(cfg_f));
    for (float v : cfg_f) {
        if (!std::isfinite(v)) {
            err = detail::with_source("non-finite value in BOP1 config", source_label);
            return false;
        }
    }

    ParsedBop1 parsed;
    parsed.version = hdr[1];
    parsed.n_layers = n_layers;
    parsed.n_embd = n_embd;
    parsed.n_probes = n_probes;
    parsed.gen = gen;
    parsed.cfg.ema_alpha = cfg_f[0];
    parsed.cfg.thresh = cfg_f[1];
    parsed.cfg.k_consec = cfg_f[2];
    parsed.cfg.min_think_toks = cfg_f[3];
    parsed.cfg.bias_init = cfg_f[4];
    parsed.cfg.bias_step = cfg_f[5];
    parsed.cfg.max_bias = cfg_f[6];
    parsed.cfg.decay_rate = cfg_f[7];
    parsed.specs.resize(n_probes);
    parsed.vecs.resize(static_cast<size_t>(n_probes) * static_cast<size_t>(n_embd));

    size_t pos = 64u;
    for (uint32_t i = 0u; i < n_probes; ++i) {
        ParsedBop1ProbeSpec sp{};
        if (!detail::read_pod(data, size, pos, sp.layer) ||
            !detail::read_pod(data, size, pos, sp.half) ||
            !detail::read_pod(data, size, pos, sp.mu) ||
            !detail::read_pod(data, size, pos, sp.inv_sd)) {
            err = detail::with_source("truncated BOP1 probe spec", source_label);
            return false;
        }
        if (sp.layer < 0 || static_cast<uint32_t>(sp.layer) >= n_layers || (sp.half != 0 && sp.half != 1) ||
            !std::isfinite(sp.mu) || !std::isfinite(sp.inv_sd)) {
            err = detail::with_source("invalid BOP1 probe site or stats", source_label);
            return false;
        }
        parsed.specs[i] = sp;
        const size_t v_bytes = static_cast<size_t>(n_embd) * sizeof(float);
        std::memcpy(parsed.vecs.data() + static_cast<size_t>(i) * static_cast<size_t>(n_embd), data + pos, v_bytes);
        pos += v_bytes;
    }
    if (!detail::all_finite(parsed.vecs)) {
        err = detail::with_source("non-finite value in BOP1 probe vectors", source_label);
        return false;
    }
    out = std::move(parsed);
    return true;
}

inline bool parse_brl1_bytes(const uint8_t* data, size_t size, ParsedBrl1& out, std::string& err,
                             uint32_t expected_layers = 0u, uint32_t expected_embd = 0u,
                             const std::string& source_label = {}) {
    if (!data || size < 64u) {
        err = detail::with_source("BRL1 chunk too small (< 64 bytes)", source_label);
        return false;
    }
    uint32_t hdr_layers = 0u;
    uint32_t hdr_embd = 0u;
    std::memcpy(&hdr_layers, data + 8u, sizeof(hdr_layers));
    std::memcpy(&hdr_embd, data + 12u, sizeof(hdr_embd));
    if (hdr_layers == 0u || hdr_layers > (std::numeric_limits<uint32_t>::max() / 2u) || hdr_embd == 0u) {
        err = detail::with_source("invalid BRL1 geometry", source_label);
        return false;
    }
    if ((expected_layers != 0u && hdr_layers != expected_layers) ||
        (expected_embd != 0u && hdr_embd != expected_embd)) {
        err = detail::with_source("BRL1 model shape mismatch", source_label);
        return false;
    }

    size_t chunk_len = 0u;
    if (!detail::measure_brl1_chunk(data, size, 0u, hdr_layers, hdr_embd, chunk_len, err, source_label)) {
        return false;
    }

    size_t pos = 0u;
    uint32_t magic = 0u;
    uint16_t ver = 0u, dtype_code = 0u;
    uint32_t n_layers = 0u, n_embd = 0u;
    uint16_t n_write = 0u, n_route = 0u, bk = 0u, cflags = 0u;
    uint64_t req_caps = 0ull;
    uint32_t crc32 = 0u, resv = 0u;
    if (!detail::read_pod(data, chunk_len, pos, magic) ||
        !detail::read_pod(data, chunk_len, pos, ver) ||
        !detail::read_pod(data, chunk_len, pos, dtype_code) ||
        !detail::read_pod(data, chunk_len, pos, n_layers) ||
        !detail::read_pod(data, chunk_len, pos, n_embd) ||
        !detail::read_pod(data, chunk_len, pos, n_write) ||
        !detail::read_pod(data, chunk_len, pos, n_route) ||
        !detail::read_pod(data, chunk_len, pos, bk) ||
        !detail::read_pod(data, chunk_len, pos, cflags) ||
        !detail::read_pod(data, chunk_len, pos, req_caps) ||
        !detail::read_pod(data, chunk_len, pos, crc32) ||
        !detail::read_pod(data, chunk_len, pos, resv)) {
        err = detail::with_source("truncated BRL1 header", source_label);
        return false;
    }
    (void) magic;
    (void) bk;
    (void) cflags;
    (void) crc32;
    (void) resv;

    ParsedBrl1 parsed;
    parsed.version = ver;
    parsed.dtype_code = dtype_code;
    parsed.n_layers = n_layers;
    parsed.n_embd = n_embd;
    parsed.required_caps = req_caps;
    std::memcpy(parsed.model_fingerprint, data + pos, 24u);
    pos += 24u;

    parsed.blocks.reserve(n_write);
    for (uint16_t i = 0u; i < n_write; ++i) {
        uint32_t site = 0u;
        uint16_t rank = 0u;
        uint8_t op_kind = 0u, blk_resv = 0u;
        if (!detail::read_pod(data, chunk_len, pos, site) ||
            !detail::read_pod(data, chunk_len, pos, rank) ||
            !detail::read_pod(data, chunk_len, pos, op_kind) ||
            !detail::read_pod(data, chunk_len, pos, blk_resv)) {
            err = detail::with_source("truncated BRL1 block header", source_label);
            return false;
        }
        (void) blk_resv;
        ParsedBrl1Block blk;
        blk.site = site;
        blk.rank = rank;
        blk.op_kind = op_kind;
        const size_t mat_elems = static_cast<size_t>(rank) * static_cast<size_t>(n_embd);
        if (op_kind == kBrlOpLowrankSilu) {
            if (!detail::decode_brl_matrix_f32(data, chunk_len, pos, mat_elems, dtype_code, blk.mat_a) ||
                !detail::decode_brl_matrix_f32(data, chunk_len, pos, rank, kBrlDtypeFp32, blk.aux) ||
                !detail::decode_brl_matrix_f32(data, chunk_len, pos, mat_elems, dtype_code, blk.mat_b)) {
                err = detail::with_source("failed to decode BRL1 LOWRANK_SILU block", source_label);
                return false;
            }
        } else if (op_kind == kBrlOpOrthoRot) {
            const size_t m_elems = static_cast<size_t>(rank) * static_cast<size_t>(rank);
            if (!detail::decode_brl_matrix_f32(data, chunk_len, pos, mat_elems, dtype_code, blk.mat_a) ||
                !detail::decode_brl_matrix_f32(data, chunk_len, pos, m_elems, kBrlDtypeFp32, blk.aux)) {
                err = detail::with_source("failed to decode BRL1 ORTHO_ROT block", source_label);
                return false;
            }
        } else {
            err = detail::with_source("unsupported BRL1 op_kind", source_label);
            return false;
        }
        parsed.blocks.push_back(std::move(blk));
    }

    if (n_route > 0u) {
        parsed.has_route_probe = true;
        auto& rp = parsed.route_probe;
        if (!detail::read_pod(data, chunk_len, pos, rp.thresh)) {
            err = detail::with_source("truncated BRL1 route threshold", source_label);
            return false;
        }
        rp.sites.resize(n_route);
        for (uint16_t i = 0u; i < n_route; ++i) {
            if (!detail::read_pod(data, chunk_len, pos, rp.sites[i])) {
                err = detail::with_source("truncated BRL1 route sites", source_label);
                return false;
            }
        }
        const size_t vec_elems = static_cast<size_t>(n_route) * static_cast<size_t>(n_embd);
        if (!detail::decode_brl_matrix_f32(data, chunk_len, pos, vec_elems, dtype_code, rp.vecs) ||
            !detail::decode_brl_matrix_f32(data, chunk_len, pos, n_route, kBrlDtypeFp32, rp.mus) ||
            !detail::decode_brl_matrix_f32(data, chunk_len, pos, n_route, kBrlDtypeFp32, rp.inv_sds)) {
            err = detail::with_source("failed to decode BRL1 AutoRoute payload", source_label);
            return false;
        }
    }

    out = std::move(parsed);
    return true;
}

} // namespace beryl::common
