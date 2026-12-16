#pragma once

// Header-only C++20 wire codec and bundle resolver for Beryl BGA v1-v3 (BGX3) and BOP1 probes.
// Shared across CUDA, Apple Metal, and llama.cpp/ggml backends to keep binary parsing,
// stateless consensus enforcement, and single-entry BERYL_BGA_PATH auto-discovery unified.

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

constexpr uint32_t kBgaMaxAxes = 8u;

constexpr uint32_t kBgaFlagHasDet = 1u << 0;
constexpr uint32_t kBgaFlagGateRelu = 1u << 1;
constexpr uint32_t kBgaFlagHasExt = 1u << 2;
constexpr uint32_t kBgaFlagHasBop = 1u << 3;
constexpr uint32_t kBgaProbeTailFlags = kBgaFlagHasBop;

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

    // Optional embedded read-only probe payload (byte-for-byte valid standalone BOP1).
    std::vector<uint8_t> bop_chunk;

    [[nodiscard]] uint32_t n_sites() const noexcept { return 2u * n_layers; }
    [[nodiscard]] bool has_residual() const noexcept { return n_axes > 0u; }
    [[nodiscard]] bool has_det() const noexcept { return (flags & kBgaFlagHasDet) != 0u && !det_v.empty(); }
    [[nodiscard]] bool has_bop() const noexcept { return !bop_chunk.empty(); }
};

struct ResolvedBundleBytes {
    bool has_bga = false;
    bool has_bop = false;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;

    std::string bga_path;
    std::string bop_source;
    std::vector<uint8_t> bga_bytes;
    std::vector<uint8_t> bop_bytes;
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

inline bool parse_tail_probe_chunks(const uint8_t* data, size_t size, size_t off,
                                    uint32_t n_layers, uint32_t n_embd, uint32_t flags,
                                    std::vector<uint8_t>& bop_chunk,
                                    std::string& err, const std::string& source_label) {
    while (off < size) {
        if (size - off < 32u) {
            err = with_source("truncated trailing chunk header", source_label);
            return false;
        }
        uint32_t chdr[8]{};
        std::memcpy(chdr, data + off, sizeof(chdr));
        const uint32_t cmagic = chdr[0];
        const uint32_t cver = chdr[1];
        const uint32_t clayers = chdr[2];
        const uint32_t cembd = chdr[3];
        const uint32_t ccount = chdr[4];
        if (cmagic == kBopMagic) {
            if (!bop_chunk.empty()) {
                err = with_source("duplicate embedded BOP1 chunk", source_label);
                return false;
            }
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
        } else {
            err = with_source("unknown trailing chunk magic", source_label);
            return false;
        }
    }
    if ((flags & kBgaFlagHasBop) != 0u && bop_chunk.empty()) {
        err = with_source("BGA header sets BGA_FLAG_HAS_BOP without BOP1 chunk", source_label);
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

    // Probe-only BGA3 container (n_axes == 0 with embedded BOP1 tail chunk).
    if (ver == 3u && n_axes == 0u && (flags & kBgaProbeTailFlags) != 0u) {
        if (!allow_probe_only) {
            err = detail::with_source("probe-only BGA container (n_axes=0) has no residual axes", source_label);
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
        if (!detail::parse_tail_probe_chunks(data, size, 32u, n_layers, n_embd, flags,
                                             parsed.bop_chunk, err, source_label)) {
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
                // Runtime backends strictly enforce stateless intra-forward consensus (ema_alpha==1, k_consec==1).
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

    // Optional tail-appended BOP1 read-only probe chunk.
    if (off < size || (flags & kBgaProbeTailFlags) != 0u) {
        if (!detail::parse_tail_probe_chunks(data, size, off, n_layers, n_embd, flags,
                                             parsed.bop_chunk, err, source_label)) {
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

// Single-entry auto-discovery matching Python `beryl.bundle.load_bundle`:
// supports super `.bga`, companion `<bga>.bop`, standalone `.bop`, or bundle dir.
inline bool resolve_bundle_path(const std::string& path_str, ResolvedBundleBytes& out, std::string& err,
                                uint32_t expected_layers = 0u, uint32_t expected_embd = 0u) {
    namespace fs = std::filesystem;
    out = ResolvedBundleBytes{};
    const fs::path p(path_str);
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        err = "Beryl artifact path not found: " + path_str;
        return false;
    }

    auto load_bga_into = [&](const fs::path& fp) -> bool {
        std::vector<uint8_t> raw;
        if (!detail::read_file_bytes(fp, raw, err)) return false;
        ParsedBgaFile parsed;
        if (!parse_bga_bytes(raw.data(), raw.size(), parsed, err, expected_layers, expected_embd,
                             fp.string(), /*allow_probe_only=*/true)) {
            return false;
        }
        out.n_layers = parsed.n_layers;
        out.n_embd = parsed.n_embd;
        if (parsed.has_residual()) {
            out.has_bga = true;
            out.bga_path = fp.string();
            out.bga_bytes = std::move(raw);
        }
        if (parsed.has_bop()) {
            out.has_bop = true;
            out.bop_source = fp.string() + "#BOP1";
            out.bop_bytes = std::move(parsed.bop_chunk);
        }
        return true;
    };

    auto load_bop_into = [&](const fs::path& fp) -> bool {
        std::vector<uint8_t> raw;
        if (!detail::read_file_bytes(fp, raw, err)) return false;
        if (raw.size() < 32u) {
            err = "probe file too small: " + fp.string();
            return false;
        }
        uint32_t hdr[8]{};
        std::memcpy(hdr, raw.data(), sizeof(hdr));
        if (hdr[0] != kBopMagic || hdr[1] != 1u) {
            err = "invalid probe header in " + fp.string();
            return false;
        }
        if ((expected_layers != 0u && hdr[2] != expected_layers) ||
            (expected_embd != 0u && hdr[3] != expected_embd)) {
            err = "probe model shape mismatch in " + fp.string();
            return false;
        }
        if (out.n_layers != 0u && (hdr[2] != out.n_layers || hdr[3] != out.n_embd)) {
            err = "bundle geometry mismatch in " + fp.string();
            return false;
        }
        out.n_layers = hdr[2];
        out.n_embd = hdr[3];
        out.has_bop = true;
        out.bop_source = fp.string();
        out.bop_bytes = std::move(raw);
        return true;
    };

    if (fs::is_regular_file(p, ec)) {
        uint32_t magic = 0u;
        if (!detail::peek_magic(p, magic)) {
            err = "failed to read artifact magic: " + path_str;
            return false;
        }
        if (detail::is_bga_magic(magic)) {
            if (!load_bga_into(p)) return false;
            const fs::path comp_bop(path_str + ".bop");
            if (fs::is_regular_file(comp_bop, ec)) {
                if (!load_bop_into(comp_bop)) return false;
            }
            return true;
        }
        if (magic == kBopMagic) return load_bop_into(p);
        err = "unrecognized Beryl artifact magic in " + path_str;
        return false;
    }

    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> bgas, bops;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string fname = entry.path().filename().string();
            if (!fname.empty() && fname[0] == '.') continue;
            uint32_t m = 0u;
            if (!detail::peek_magic(entry.path(), m)) continue;
            if (detail::is_bga_magic(m)) bgas.push_back(entry.path());
            else if (m == kBopMagic) bops.push_back(entry.path());
        }
        if (bgas.size() > 1u || bops.size() > 1u) {
            err = "ambiguous Beryl bundle directory (multiple artifacts of same type): " + path_str;
            return false;
        }
        if (bgas.empty() && bops.empty()) {
            err = "no Beryl artifacts found in directory: " + path_str;
            return false;
        }
        if (!bgas.empty() && !load_bga_into(bgas[0])) return false;
        if (!bops.empty() && !load_bop_into(bops[0])) return false;
        return true;
    }

    err = "unsupported Beryl artifact path: " + path_str;
    return false;
}

} // namespace beryl::common
