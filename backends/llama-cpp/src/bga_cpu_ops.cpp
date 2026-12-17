#include "beryl_llama/beryl_ggml.hpp"

#include <beryl_common/bga_wire.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace beryl::llama {
namespace {

// IEEE-754 BF16 <-> FP32 conversions (round-to-nearest-even).
inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// IEEE-754 FP16 <-> FP32 conversions (round-to-nearest-even).
inline float f16_to_f32(uint16_t h) noexcept {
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
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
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

inline bool stage_allowed(uint8_t tg, uint32_t mode, uint32_t stage_masks, uint32_t a) noexcept {
    if ((tg & kGateEnable) == 0u) return false;
    if ((mode & 2u) != 0u && (tg & kGateInThink) == 0u) return false;
    const uint32_t smask = (stage_masks >> (4u * a)) & 7u;
    if (smask != kStageAll) {
        const bool in_prefill = (tg & kGateInPrefill) != 0u;
        const bool in_think = (tg & kGateInThink) != 0u;
        const bool in_answer = ((tg & kGateInAnswer) != 0u) || (!in_prefill && !in_think);
        const bool ok = (in_prefill && ((smask & kStagePrefill) != 0u)) ||
                        (in_think && ((smask & kStageThink) != 0u)) ||
                        (in_answer && ((smask & kStageAnswer) != 0u));
        if (!ok) return false;
    }
    return true;
}

inline bool spherical_coeffs(float tot_r, float tot_y2, float raw_theta,
                             float& out_alpha, float& out_gamma) noexcept {
    if (!(std::fabs(raw_theta) > 1e-8f) || !(tot_y2 > 1e-24f)) return false;
    const float R = std::sqrt(tot_y2);
    const float s_perp = std::sqrt(std::max(tot_y2 - tot_r * tot_r, 0.0f));
    if (!(s_perp > 1e-6f * R)) return false;

    const float cos_phi = std::min(1.0f, std::max(-1.0f, tot_r / R));
    const float phi = std::acos(cos_phi);
    constexpr float kHalfPi = 1.5707963267948966f;
    constexpr float kPi = 3.1415926535897932f;
    float theta = std::min(kHalfPi, std::max(-kHalfPi, raw_theta));
    if (theta > 0.0f) {
        const float lim = std::max(0.0f, phi - 1e-4f);
        if (theta > lim) theta = lim;
    } else {
        const float lim = std::max(0.0f, kPi - phi - 1e-4f);
        if (-theta > lim) theta = -lim;
    }
    if (!(std::fabs(theta) > 1e-8f)) return false;
    const float sn = std::sin(theta);
    const float cs = std::cos(theta);
    out_alpha = cs - (tot_r / s_perp) * sn;
    out_gamma = (tot_y2 / s_perp) * sn;
    return true;
}

// Generic row-wise BGX3 steering core operating on a host FP32 copy of one token row.
// Returns true iff at least one axis modified `row_f`.
bool steer_row_f32(float* row_f, size_t row_idx, const SidecarTable& table, uint32_t site,
                   uint8_t tg, std::vector<float>& agg_accum) {
    if ((tg & kGateEnable) == 0u) return false;
    const uint32_t N = table.n_embd;
    const uint32_t A = table.n_axes;
    const bool has_det = table.has_det();
    const bool gate_relu = (table.flags & kBgaFlagGateRelu) != 0u;
    const bool use_agg = table.has_agg_gates && !table.agg_cfg.empty();
    const size_t base_idx = static_cast<size_t>(site) * A;
    bool modified = false;

    for (uint32_t a = 0u; a < A; ++a) {
        const uint32_t mode = (table.axis_modes >> (2u * a)) & 3u;
        if (!stage_allowed(tg, mode, table.stage_masks, a)) continue;

        const size_t idx = base_idx + a;
        const float* p4 = table.params4.data() + idx * 4u;
        const float w = p4[0];
        const float c_off = p4[1];
        const float flr = p4[2];
        const float thresh = p4[3];

        const uint32_t af = use_agg ? static_cast<uint32_t>(table.agg_cfg[idx * 4u + 0u]) : 0u;
        const bool is_tap = (af & kAggIsTap) != 0u;
        const bool req_cons = (af & kAggReqCons) != 0u;
        if (w == 0.0f && !is_tap) continue;

        float tot_d = 0.0f;
        if (has_det || is_tap) {
            const float* d_vec = (has_det ? table.det_v.data() : table.dir_v.data()) + idx * N;
            double acc_d = 0.0;
            for (uint32_t c = 0u; c < N; ++c) acc_d += static_cast<double>(row_f[c]) * d_vec[c];
            tot_d = static_cast<float>(acc_d);
        }

        if (use_agg) {
            const size_t acc_i = row_idx * A + a;
            float acc = 0.0f;
            if (is_tap) {
                const bool is_first = (af & kAggIsFirst) != 0u;
                const float prev = is_first ? 0.0f : agg_accum[acc_i];
                const float mu = table.agg_cfg[idx * 4u + 1u];
                const float inv_sd = table.agg_cfg[idx * 4u + 2u];
                const float delta = (inv_sd < 0.0f) ? ((tot_d > mu) ? 1.0f : 0.0f)
                                                    : ((tot_d - mu) * inv_sd);
                acc = prev + delta;
                agg_accum[acc_i] = acc;
            } else if (req_cons) {
                acc = agg_accum[acc_i];
            }
            if (w == 0.0f) continue;
            if (has_det && !(tot_d > thresh)) continue;
            if (req_cons && !(acc > table.agg_cfg[idx * 4u + 3u])) continue;
        } else {
            if (w == 0.0f) continue;
            if (has_det && !(tot_d > thresh)) continue;
        }

        const float* r_vec = table.dir_v.data() + idx * N;
        double acc_r = 0.0;
        double acc_y2 = 0.0;
        for (uint32_t c = 0u; c < N; ++c) {
            const double v = row_f[c];
            acc_r += v * r_vec[c];
            if ((mode & 1u) != 0u) acc_y2 += v * v;
        }
        const float tot_r = static_cast<float>(acc_r);

        if ((mode & 1u) != 0u) {
            const float tot_y2 = static_cast<float>(acc_y2);
            const float sig = has_det ? tot_d : tot_r;
            const float excess = gate_relu ? std::max(sig - c_off, flr) : (sig - c_off);
            const float raw_theta = w * excess;
            float alpha = 1.0f;
            float gamma = 0.0f;
            if (spherical_coeffs(tot_r, tot_y2, raw_theta, alpha, gamma)) {
                for (uint32_t c = 0u; c < N; ++c) {
                    row_f[c] = std::fma(alpha, row_f[c], gamma * r_vec[c]);
                }
                modified = true;
            }
        } else {
            const float excess = gate_relu ? std::max(tot_r - c_off, flr) : (tot_r - c_off);
            const float coeff = w * excess;
            if (coeff != 0.0f) {
                for (uint32_t c = 0u; c < N; ++c) {
                    row_f[c] = std::fma(-coeff, r_vec[c], row_f[c]);
                }
                modified = true;
            }
        }
    }
    return modified;
}

} // namespace

bool load_bga_file(const std::string& path, SidecarTable& out, std::string& err) {
    beryl::common::ParsedBgaFile parsed;
    if (!beryl::common::load_bga_file(path, parsed, err)) return false;
    if (parsed.has_brl()) {
        err = "beryl-llama: embedded BRL1 low-rank chunk is not supported by beryl-llama yet in " + path;
        return false;
    }
    if (parsed.has_bop()) {
        err = "beryl-llama: embedded BOP1 read-only probe chunk is not supported by beryl-llama yet in " + path;
        return false;
    }

    SidecarTable t;
    t.path = path;
    t.version = parsed.version;
    t.n_layers = parsed.n_layers;
    t.n_embd = parsed.n_embd;
    t.n_axes = parsed.n_axes;
    t.flags = parsed.flags;
    t.gen = parsed.gen;
    t.axis_modes = parsed.axis_modes;
    t.stage_masks = parsed.stage_masks;
    t.has_agg_gates = parsed.has_agg_gates;
    t.params4 = std::move(parsed.params4);
    t.dir_v = std::move(parsed.dir_v);
    t.det_v = std::move(parsed.det_v);
    t.agg_cfg = std::move(parsed.agg_cfg);
    t.active_site = std::move(parsed.active_site);

    out = std::move(t);
    return true;
}

void build_default_token_gate(size_t rows, bool in_think, std::vector<uint8_t>& out) {
    out.resize(rows);
    if (rows == 0u) return;
    const uint8_t dec_flag = kGateEnable | (in_think ? kGateInThink : kGateInAnswer);
    if (rows == 1u) {
        out[0] = dec_flag;
        return;
    }
    size_t tail_k = 1u;
    if (const char* raw_k = std::getenv("BERYL_PREFILL_TAIL_TOKENS"); raw_k && raw_k[0]) {
        char* end = nullptr;
        const long parsed_k = std::strtol(raw_k, &end, 10);
        if (end != raw_k && *end == '\0' && parsed_k >= 0 && parsed_k <= 64) {
            tail_k = static_cast<size_t>(parsed_k);
        }
    }
    const uint8_t pf_flag = kGateEnable | kGateInPrefill;
    const size_t keep_dec = std::min(rows, tail_k);
    const size_t n_pf = rows - keep_dec;
    std::fill(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n_pf), pf_flag);
    std::fill(out.begin() + static_cast<std::ptrdiff_t>(n_pf), out.end(), dec_flag);
}

size_t apply_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> tmp;
    if (tmp.size() < N) tmp.resize(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        float* row_ptr = y + r * N;
        std::memcpy(tmp.data(), row_ptr, N * sizeof(float));
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            std::memcpy(row_ptr, tmp.data(), N * sizeof(float));
            ++modified;
        }
    }
    return modified;
}

size_t apply_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> tmp;
    if (tmp.size() < N) tmp.resize(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) tmp[c] = f16_to_f32(row_ptr[c]);
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            for (uint32_t c = 0u; c < N; ++c) row_ptr[c] = f32_to_f16(tmp[c]);
            ++modified;
        }
    }
    return modified;
}

size_t apply_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                       const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_active(site) || rows == 0u) return 0u;
    const size_t need_agg = rows * table.n_axes;
    if (table.has_agg_gates && agg_accum.size() < need_agg) {
        agg_accum.assign(need_agg, 0.0f);
    }
    size_t modified = 0u;
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> tmp;
    if (tmp.size() < N) tmp.resize(N);
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) tmp[c] = bf16_to_f32(row_ptr[c]);
        if (steer_row_f32(tmp.data(), r, table, site, tg, agg_accum)) {
            for (uint32_t c = 0u; c < N; ++c) row_ptr[c] = f32_to_bf16(tmp[c]);
            ++modified;
        }
    }
    return modified;
}

} // namespace beryl::llama
