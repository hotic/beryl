#include "beryl_llama/beryl_ggml.hpp"

#include <beryl_common/bga_wire.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace beryl::llama {
namespace {

constexpr size_t kMaxTrackedSlots = 256u;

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

inline size_t read_prefill_tail_k() noexcept {
    size_t tail_k = 1u;
    if (const char* raw_k = std::getenv("BERYL_PREFILL_TAIL_TOKENS"); raw_k && raw_k[0]) {
        char* end = nullptr;
        const long parsed_k = std::strtol(raw_k, &end, 10);
        if (end != raw_k && *end == '\0' && parsed_k >= 0 && parsed_k <= 64) {
            tail_k = static_cast<size_t>(parsed_k);
        }
    }
    return tail_k;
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

// Compute FP32 delta vector for one row of a BRL1 write block.
// Returns true iff at least one coordinate has delta[c] != 0.0f.
bool compute_brl_row_delta(const float* row_f, uint32_t N, const beryl::common::ParsedBrl1Block& blk,
                           std::vector<float>& hidden_buf, std::vector<float>& rot_buf,
                           std::vector<float>& delta_out) {
    const uint16_t rank = blk.rank;
    if (hidden_buf.size() < rank) hidden_buf.resize(rank);
    if (delta_out.size() < N) delta_out.resize(N);

    if (blk.op_kind == beryl::common::kBrlOpLowrankSilu) {
        const float* B = blk.mat_a.data();
        const float* b = blk.aux.data();
        const float* U_T = blk.mat_b.data();
        for (uint16_t k = 0u; k < rank; ++k) {
            const float* b_row = B + static_cast<size_t>(k) * N;
            double acc = static_cast<double>(b[k]);
            for (uint32_t c = 0u; c < N; ++c) {
                acc += static_cast<double>(row_f[c]) * static_cast<double>(b_row[c]);
            }
            const float z = static_cast<float>(acc);
            const float z_clip = std::min(60.0f, std::max(-60.0f, z));
            hidden_buf[k] = z / (1.0f + std::exp(-z_clip));
        }
        bool any_nonzero = false;
        for (uint32_t c = 0u; c < N; ++c) {
            double d = 0.0;
            for (uint16_t k = 0u; k < rank; ++k) {
                d += static_cast<double>(hidden_buf[k]) * static_cast<double>(U_T[static_cast<size_t>(k) * N + c]);
            }
            const float df = static_cast<float>(d);
            delta_out[c] = df;
            if (df != 0.0f) any_nonzero = true;
        }
        return any_nonzero;
    }

    if (blk.op_kind == beryl::common::kBrlOpOrthoRot) {
        const float* Q_T = blk.mat_a.data();
        const float* M = blk.aux.data();
        if (rot_buf.size() < rank) rot_buf.resize(rank);
        for (uint16_t k = 0u; k < rank; ++k) {
            const float* q_row = Q_T + static_cast<size_t>(k) * N;
            double acc = 0.0;
            for (uint32_t c = 0u; c < N; ++c) {
                acc += static_cast<double>(row_f[c]) * static_cast<double>(q_row[c]);
            }
            hidden_buf[k] = static_cast<float>(acc);
        }
        // rot_delta = proj @ M.T => rot_delta[i] = sum_j proj[j] * M[i, j]
        for (uint16_t i = 0u; i < rank; ++i) {
            const float* m_row = M + static_cast<size_t>(i) * rank;
            double acc = 0.0;
            for (uint16_t j = 0u; j < rank; ++j) {
                acc += static_cast<double>(hidden_buf[j]) * static_cast<double>(m_row[j]);
            }
            rot_buf[i] = static_cast<float>(acc);
        }
        bool any_nonzero = false;
        for (uint32_t c = 0u; c < N; ++c) {
            double d = 0.0;
            for (uint16_t k = 0u; k < rank; ++k) {
                d += static_cast<double>(rot_buf[k]) * static_cast<double>(Q_T[static_cast<size_t>(k) * N + c]);
            }
            const float df = static_cast<float>(d);
            delta_out[c] = df;
            if (df != 0.0f) any_nonzero = true;
        }
        return any_nonzero;
    }
    return false;
}

inline bool brl_row_enabled(const SidecarTable& table, uint8_t tg, int32_t brl_slot,
                            const std::unordered_map<int32_t, bool>* slot_latched) noexcept {
    if ((tg & kGateEnable) == 0u || brl_slot < 0) return false;
    if (!table.brl.has_route_probe) return true;
    if (!slot_latched) return false;
    const auto it = slot_latched->find(brl_slot);
    return it != slot_latched->end() && it->second;
}

void push_unique_reset(std::vector<int32_t>& resets, int32_t sid) {
    if (sid < 0) return;
    if (std::find(resets.begin(), resets.end(), sid) == resets.end()) {
        resets.push_back(sid);
    }
}

// Enforce at most one boundary token per slot inside a single batch (keeping the last boundary row).
void enforce_single_boundary_per_slot(GraphBatchContext& ctx) {
    const size_t rows = ctx.row_is_boundary.size();
    std::unordered_map<int32_t, size_t> last_bd_row;
    for (size_t r = 0u; r < rows; ++r) {
        if (ctx.row_is_boundary[r] == 0u) continue;
        const int32_t sid = (r < ctx.row_slots.size()) ? ctx.row_slots[r] : -1;
        if (sid < 0) {
            ctx.row_is_boundary[r] = 0u;
            continue;
        }
        const auto it = last_bd_row.find(sid);
        if (it != last_bd_row.end()) {
            const size_t prev_r = it->second;
            ctx.row_is_boundary[prev_r] = 0u;
            if (prev_r < ctx.brl_row_slots.size()) {
                ctx.brl_row_slots[prev_r] = -1;
            }
        }
        last_bd_row[sid] = r;
    }
}

void apply_custom_token_gates(size_t rows, const uint8_t* custom_gates, size_t n_custom_gates,
                              GraphBatchContext& ctx) {
    if (!custom_gates || n_custom_gates == 0u || rows == 0u) return;
    for (size_t r = 0u; r < rows; ++r) {
        uint8_t cg = 0u;
        if (n_custom_gates == 1u) {
            cg = custom_gates[0];
        } else if (r < n_custom_gates) {
            cg = custom_gates[r];
        } else {
            // Fail-closed for rows beyond an explicit multi-token gate array.
            ctx.token_gate[r] = 0u;
            ctx.brl_row_slots[r] = -1;
            ctx.row_is_boundary[r] = 0u;
            continue;
        }
        if ((cg & kGateEnable) == 0u) {
            ctx.token_gate[r] = 0u;
            ctx.brl_row_slots[r] = -1;
            ctx.row_is_boundary[r] = 0u;
        } else if ((cg & (kGateInThink | kGateInPrefill | kGateInAnswer)) == 0u) {
            // Plain 0/1 toggle: keep automatically inferred stage bits while enabling.
            ctx.token_gate[r] = static_cast<uint8_t>(ctx.token_gate[r] | kGateEnable);
        } else {
            ctx.token_gate[r] = cg;
        }
    }
}

int32_t allocate_fresh_slot(std::unordered_map<int32_t, SlotTrackingState>& slot_states,
                            const std::unordered_set<int32_t>& used_in_batch) {
    for (int32_t cand = 0; cand < static_cast<int32_t>(kMaxTrackedSlots); ++cand) {
        if (used_in_batch.count(cand) > 0u) continue;
        if (slot_states.find(cand) == slot_states.end()) {
            return cand;
        }
    }
    int32_t lru_slot = -1;
    uint64_t lru_seq = std::numeric_limits<uint64_t>::max();
    for (const auto& [sid, st] : slot_states) {
        if (used_in_batch.count(sid) > 0u) continue;
        if (st.last_use_seq < lru_seq) {
            lru_seq = st.last_use_seq;
            lru_slot = sid;
        }
    }
    if (lru_slot >= 0) return lru_slot;
    int32_t next_id = static_cast<int32_t>(kMaxTrackedSlots);
    while (used_in_batch.count(next_id) > 0u) ++next_id;
    return next_id;
}

void apply_explicit_prefill_boundary_overrides(size_t rows, const ExplicitBatchMeta* batch_meta,
                                               const std::vector<uint8_t>& row_in_think,
                                               GraphBatchContext& out) {
    if (!batch_meta || batch_meta->n_tokens != rows) return;
    const bool has_pf = (batch_meta->is_prefill.size() == rows);
    const bool has_bd = (batch_meta->is_prompt_boundary.size() == rows);
    if (!has_pf && !has_bd) return;

    for (size_t r = 0u; r < rows; ++r) {
        const int32_t sid = out.row_slots[r];
        const bool bd = has_bd ? (batch_meta->is_prompt_boundary[r] != 0u) : (out.row_is_boundary[r] != 0u);
        const bool pf = has_pf ? (batch_meta->is_prefill[r] != 0u)
                               : ((out.token_gate[r] & kGateInPrefill) != 0u);
        out.row_is_boundary[r] = bd ? 1u : 0u;
        if (pf && !bd) {
            out.token_gate[r] = kGateEnable | kGateInPrefill;
            out.brl_row_slots[r] = -1;
        } else {
            out.token_gate[r] = kGateEnable | (row_in_think[r] ? kGateInThink : kGateInAnswer);
            out.brl_row_slots[r] = sid;
        }
    }
}

} // namespace

bool load_bga_file(const std::string& path, SidecarTable& out, std::string& err) {
    beryl::common::ParsedBgaFile parsed;
    if (!beryl::common::load_bga_file(path, parsed, err, /*expected_layers=*/0u, /*expected_embd=*/0u,
                                      /*allow_probe_only=*/true)) {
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
    t.has_residual = parsed.has_residual();

    t.params4 = std::move(parsed.params4);
    t.dir_v = std::move(parsed.dir_v);
    t.det_v = std::move(parsed.det_v);
    t.agg_cfg = std::move(parsed.agg_cfg);

    const size_t n_sites = static_cast<size_t>(t.n_sites());
    t.residual_active_site = parsed.active_site;
    if (t.residual_active_site.size() != n_sites) {
        t.residual_active_site.assign(n_sites, 0u);
    }
    t.bop_active_site.assign(n_sites, 0u);
    t.brl_site_block.assign(n_sites, -1);
    t.brl_site_route.assign(n_sites, -1);
    t.active_site = t.residual_active_site;

    if (parsed.has_bop()) {
        if (!beryl::common::parse_bop1_bytes(parsed.bop_chunk.data(), parsed.bop_chunk.size(), t.bop, err,
                                             t.n_layers, t.n_embd, path + "#BOP1")) {
            return false;
        }
        t.has_bop = true;
        for (const auto& sp : t.bop.specs) {
            const uint32_t s = sp.site();
            if (s < n_sites) {
                t.bop_active_site[s] = 1u;
                t.active_site[s] = 1u;
            }
        }
    }

    if (parsed.has_brl()) {
        if (!beryl::common::parse_brl1_bytes(parsed.brl_chunk.data(), parsed.brl_chunk.size(), t.brl, err,
                                             t.n_layers, t.n_embd, path + "#BRL1")) {
            return false;
        }
        t.has_brl = true;
        t.brl_raw_bytes = std::move(parsed.brl_chunk);
        for (size_t i = 0u; i < t.brl.blocks.size(); ++i) {
            const uint32_t s = t.brl.blocks[i].site;
            if (s < n_sites) {
                t.brl_site_block[s] = static_cast<int32_t>(i);
                t.active_site[s] = 1u;
            }
        }
        if (t.brl.has_route_probe) {
            for (size_t i = 0u; i < t.brl.route_probe.sites.size(); ++i) {
                const uint32_t s = t.brl.route_probe.sites[i];
                if (s < n_sites) {
                    t.brl_site_route[s] = static_cast<int32_t>(i);
                    t.active_site[s] = 1u;
                }
            }
        }
    }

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
    const size_t tail_k = read_prefill_tail_k();
    const uint8_t pf_flag = kGateEnable | kGateInPrefill;
    const size_t keep_dec = std::min(rows, tail_k);
    const size_t n_pf = rows - keep_dec;
    std::fill(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n_pf), pf_flag);
    std::fill(out.begin() + static_cast<std::ptrdiff_t>(n_pf), out.end(), dec_flag);
}

void build_graph_token_gates(size_t rows,
                             const int32_t* inp_pos, size_t n_pos,
                             const int32_t* inp_tokens, size_t n_tokens,
                             const int32_t* inp_out_ids, size_t n_out_ids,
                             bool default_in_think,
                             int32_t think_start_id, int32_t think_end_id,
                             const uint8_t* custom_gates, size_t n_custom_gates,
                             std::unordered_map<int32_t, SlotTrackingState>& slot_states,
                             uint64_t& use_counter,
                             GraphBatchContext& out,
                             bool has_out_ids_tensor,
                             const ExplicitBatchMeta* batch_meta) {
    out.token_gate.clear();
    out.row_slots.clear();
    out.brl_row_slots.clear();
    out.row_is_boundary.clear();
    out.segment_last_rows.clear();
    out.reset_slots.clear();
    if (rows == 0u) return;

    const size_t tail_k = read_prefill_tail_k();
    const bool has_valid_pos = (inp_pos != nullptr) && (n_pos == rows || n_pos == rows * 4u);
    const bool is_mrope = (inp_pos != nullptr) && (n_pos == rows * 4u);
    const bool has_valid_tokens = (inp_tokens != nullptr) && (n_tokens == rows);
    const bool track_think = has_valid_tokens && (think_end_id >= 0);

    std::unordered_set<size_t> out_id_set;
    if (inp_out_ids && n_out_ids > 0u) {
        out_id_set.reserve(n_out_ids);
        for (size_t i = 0u; i < n_out_ids; ++i) {
            if (inp_out_ids[i] >= 0 && static_cast<size_t>(inp_out_ids[i]) < rows) {
                out_id_set.insert(static_cast<size_t>(inp_out_ids[i]));
            }
        }
    }
    const bool empty_out_ids_chunk = has_out_ids_tensor && out_id_set.empty();

    // Path 1: Explicit embedder-supplied seq_ids (exact per-request identity, zero ambiguity).
    if (batch_meta && batch_meta->n_tokens == rows && batch_meta->seq_ids.size() == rows) {
        out.token_gate.assign(rows, 0u);
        out.row_slots.assign(rows, 0);
        out.brl_row_slots.assign(rows, -1);
        out.row_is_boundary.assign(rows, 0u);
        std::vector<uint8_t> row_in_think(rows, 0u);

        std::unordered_map<int32_t, size_t> seq_counts;
        std::unordered_map<int32_t, size_t> seq_last_row;
        for (size_t r = 0u; r < rows; ++r) {
            const int32_t sid = batch_meta->seq_ids[r];
            ++seq_counts[sid];
            seq_last_row[sid] = r;
        }

        const bool has_pf = (batch_meta->is_prefill.size() == rows);
        const bool has_bd = (batch_meta->is_prompt_boundary.size() == rows);
        std::unordered_set<int32_t> seen_seq;

        for (size_t r = 0u; r < rows; ++r) {
            const int32_t sid = batch_meta->seq_ids[r];
            out.row_slots[r] = sid;
            auto& st = slot_states[sid];
            const bool is_fresh = has_valid_pos && (inp_pos[r] == 0);
            if (is_fresh) {
                st.in_think = track_think ? ((think_start_id < 0) ? default_in_think : false) : default_in_think;
                st.brl_latched = false;
                st.overthink.reset();
                push_unique_reset(out.reset_slots, sid);
            } else if (!track_think && seen_seq.count(sid) == 0u) {
                st.in_think = default_in_think;
            }
            seen_seq.insert(sid);
            if (has_valid_pos) st.last_pos = inp_pos[r];
            st.last_use_seq = ++use_counter;

            if (track_think) {
                const int32_t tok = inp_tokens[r];
                if (think_start_id >= 0 && tok == think_start_id) {
                    st.in_think = true;
                } else if (tok == think_end_id) {
                    st.in_think = false;
                }
                row_in_think[r] = st.in_think ? 1u : 0u;
            } else {
                row_in_think[r] = default_in_think ? 1u : 0u;
            }

            const bool is_last_of_seq = (seq_last_row[sid] == r);
            const bool pf = has_pf ? (batch_meta->is_prefill[r] != 0u)
                                   : (seq_counts[sid] > 1u || is_fresh || empty_out_ids_chunk);
            bool bd = false;
            if (has_bd) {
                bd = (batch_meta->is_prompt_boundary[r] != 0u);
            } else if (pf && is_last_of_seq && !empty_out_ids_chunk) {
                bd = (!has_out_ids_tensor) || (out_id_set.count(r) > 0u);
            }

            out.row_is_boundary[r] = bd ? 1u : 0u;
            if (pf && !bd) {
                out.token_gate[r] = kGateEnable | kGateInPrefill;
                out.brl_row_slots[r] = -1;
            } else {
                out.token_gate[r] = kGateEnable | (row_in_think[r] ? kGateInThink : kGateInAnswer);
                out.brl_row_slots[r] = sid;
            }
            if (is_last_of_seq) {
                out.segment_last_rows.push_back(r);
            }
        }

        enforce_single_boundary_per_slot(out);
        apply_custom_token_gates(rows, custom_gates, n_custom_gates, out);
        return;
    }

    // Path 2: Fallback when inp_pos is absent (minimal synthetic graph).
    if (!has_valid_pos) {
        build_default_token_gate(rows, default_in_think, out.token_gate);
        out.row_slots.assign(rows, 0);
        out.brl_row_slots.assign(rows, -1);
        out.row_is_boundary.assign(rows, 0u);
        out.segment_last_rows.push_back(rows - 1u);
        std::vector<uint8_t> row_in_think(rows, default_in_think ? 1u : 0u);

        if (track_think) {
            auto& st = slot_states[0];
            st.last_use_seq = ++use_counter;
            const size_t keep_dec = (rows == 1u) ? 1u : std::min(rows, tail_k);
            const size_t n_pf = rows - keep_dec;
            for (size_t r = 0u; r < rows; ++r) {
                const int32_t tok = inp_tokens[r];
                if (think_start_id >= 0 && tok == think_start_id) {
                    st.in_think = true;
                } else if (tok == think_end_id) {
                    st.in_think = false;
                }
                row_in_think[r] = st.in_think ? 1u : 0u;
                if (r >= n_pf) {
                    out.token_gate[r] = kGateEnable | (st.in_think ? kGateInThink : kGateInAnswer);
                }
            }
        }

        if (empty_out_ids_chunk) {
            // Intermediate prefill chunk with empty out_ids: pure prefill, zero boundary, BRL1 disabled.
            std::fill(out.token_gate.begin(), out.token_gate.end(), static_cast<uint8_t>(kGateEnable | kGateInPrefill));
        } else if (rows == 1u) {
            out.brl_row_slots[0] = 0;
        } else {
            // Multi-row prefill fallback: only the final boundary token enters BRL1 (never prefill body / tail_k > 1).
            out.row_is_boundary[rows - 1u] = 1u;
            out.brl_row_slots[rows - 1u] = 0;
        }

        apply_explicit_prefill_boundary_overrides(rows, batch_meta, row_in_think, out);
        enforce_single_boundary_per_slot(out);
        apply_custom_token_gates(rows, custom_gates, n_custom_gates, out);
        return;
    }

    // Path 3: Automatic segmentation from inp_pos (1D RoPE vs 4-plane M-RoPE) + optional out_ids.
    struct Segment {
        size_t start = 0u;
        size_t end = 0u;
    };
    std::vector<Segment> segs;
    size_t seg_start = 0u;
    for (size_t r = 1u; r < rows; ++r) {
        bool is_new = false;
        if (is_mrope) {
            // 4-plane M-RoPE allows equal text/vision positions (e.g. [7, 7, 7]); split only on reset/decrease.
            if (inp_pos[r] == 0 || inp_pos[r] < inp_pos[r - 1u]) {
                is_new = true;
            } else if (!out_id_set.empty() && out_id_set.count(r - 1u) > 0u &&
                       (out_id_set.size() < rows || inp_pos[seg_start] > 0)) {
                is_new = true;
            }
        } else {
            // 1D RoPE: new sequence on pos==0, pos<=prev, or gapped concurrent decode positions.
            if (inp_pos[r] == 0 || inp_pos[r] != inp_pos[r - 1u] + 1) {
                is_new = true;
            } else if (!out_id_set.empty() && out_id_set.count(r - 1u) > 0u &&
                       (out_id_set.size() < rows || inp_pos[seg_start] > 0)) {
                is_new = true;
            }
        }
        if (is_new) {
            segs.push_back(Segment{seg_start, r - 1u});
            seg_start = r;
        }
    }
    segs.push_back(Segment{seg_start, rows - 1u});

    // Two-pass slot assignment with ambiguity detection:
    // If multiple active slots share the same last_pos == start_pos - 1 (or multiple segments compete for it),
    // conservatively clear in_think / brl_latched / overthink on those ambiguous slots instead of cross-contaminating.
    std::unordered_map<int32_t, std::vector<int32_t>> prev_pos_to_slots;
    for (const auto& [sid, st] : slot_states) {
        if (st.last_pos >= 0) {
            prev_pos_to_slots[st.last_pos].push_back(sid);
        }
    }
    for (auto& [pos_k, vec] : prev_pos_to_slots) {
        (void) pos_k;
        std::sort(vec.begin(), vec.end());
    }

    std::unordered_map<int32_t, size_t> req_prev_counts;
    for (size_t s = 0u; s < segs.size(); ++s) {
        const int32_t start_pos = inp_pos[segs[s].start];
        if (start_pos > 0) {
            ++req_prev_counts[start_pos - 1];
        }
    }

    std::vector<int32_t> seg_slots(segs.size(), -1);
    std::vector<uint8_t> seg_ambiguous(segs.size(), 0u);
    std::unordered_set<int32_t> used_in_batch;

    for (size_t s = 0u; s < segs.size(); ++s) {
        const int32_t start_pos = inp_pos[segs[s].start];
        if (start_pos <= 0) continue;
        const int32_t target_prev = start_pos - 1;
        const auto it = prev_pos_to_slots.find(target_prev);
        if (it == prev_pos_to_slots.end() || it->second.empty()) continue;

        const bool ambiguous = (it->second.size() > 1u) || (req_prev_counts[target_prev] > 1u);
        if (ambiguous) {
            seg_ambiguous[s] = 1u;
            for (int32_t cand_sid : it->second) {
                auto& cst = slot_states[cand_sid];
                cst.in_think = false;
                cst.brl_latched = false;
                cst.overthink.reset();
                push_unique_reset(out.reset_slots, cand_sid);
            }
            continue;
        }
        const int32_t sid = it->second[0];
        if (used_in_batch.count(sid) == 0u) {
            seg_slots[s] = sid;
            used_in_batch.insert(sid);
        }
    }

    for (size_t s = 0u; s < segs.size(); ++s) {
        if (seg_slots[s] >= 0) continue;
        int32_t chosen = -1;
        if (seg_ambiguous[s]) {
            const int32_t target_prev = inp_pos[segs[s].start] - 1;
            const auto it = prev_pos_to_slots.find(target_prev);
            if (it != prev_pos_to_slots.end()) {
                for (int32_t cand_sid : it->second) {
                    if (used_in_batch.count(cand_sid) == 0u) {
                        chosen = cand_sid;
                        break;
                    }
                }
            }
        }
        if (chosen < 0) {
            chosen = allocate_fresh_slot(slot_states, used_in_batch);
        }
        seg_slots[s] = chosen;
        used_in_batch.insert(chosen);
        auto& st = slot_states[chosen];
        st = SlotTrackingState{};
        push_unique_reset(out.reset_slots, chosen);
    }

    out.token_gate.assign(rows, 0u);
    out.row_slots.assign(rows, 0);
    out.brl_row_slots.assign(rows, -1);
    out.row_is_boundary.assign(rows, 0u);
    out.segment_last_rows.reserve(segs.size());
    std::vector<uint8_t> row_in_think(rows, 0u);

    for (size_t s = 0u; s < segs.size(); ++s) {
        const Segment& seg = segs[s];
        const int32_t sid = seg_slots[s];
        const int32_t start_pos = inp_pos[seg.start];
        const int32_t end_pos = inp_pos[seg.end];
        const size_t seg_len = seg.end - seg.start + 1u;

        auto& st = slot_states[sid];
        if (seg_ambiguous[s]) {
            st.in_think = false;
            st.brl_latched = false;
            st.overthink.reset();
        } else if (start_pos == 0) {
            st.in_think = track_think ? ((think_start_id < 0) ? default_in_think : false) : default_in_think;
            st.brl_latched = false;
            st.overthink.reset();
        } else if (!track_think) {
            st.in_think = default_in_think;
        }
        st.last_pos = end_pos;
        st.last_use_seq = ++use_counter;

        for (size_t r = seg.start; r <= seg.end; ++r) {
            out.row_slots[r] = sid;
            if (track_think) {
                const int32_t tok = inp_tokens[r];
                if (think_start_id >= 0 && tok == think_start_id) {
                    st.in_think = true;
                } else if (tok == think_end_id) {
                    st.in_think = false;
                }
                row_in_think[r] = st.in_think ? 1u : 0u;
            } else {
                row_in_think[r] = seg_ambiguous[s] ? 0u : (default_in_think ? 1u : 0u);
            }
        }

        if (empty_out_ids_chunk) {
            // Graph explicitly has an empty out_ids tensor -> intermediate chunked prefill (zero outputs).
            for (size_t r = seg.start; r <= seg.end; ++r) {
                out.token_gate[r] = kGateEnable | kGateInPrefill;
                out.brl_row_slots[r] = -1;
                out.row_is_boundary[r] = 0u;
            }
        } else if (seg_len == 1u && start_pos > 0) {
            // Concurrent decode token: never misclassify as IN_PREFILL.
            out.token_gate[seg.start] =
                kGateEnable | (row_in_think[seg.start] ? kGateInThink : kGateInAnswer);
            out.row_is_boundary[seg.start] = 0u;
            out.brl_row_slots[seg.start] = sid;
        } else {
            bool has_boundary = !has_out_ids_tensor;
            if (!has_boundary && !out_id_set.empty()) {
                if (out_id_set.count(seg.end) > 0u) {
                    has_boundary = true;
                } else {
                    for (size_t r = seg.start; r <= seg.end; ++r) {
                        if (out_id_set.count(r) > 0u) {
                            has_boundary = true;
                            break;
                        }
                    }
                }
            }
            if (!has_boundary) {
                // Intermediate chunked-prefill slice: pure prefill, no prompt boundary, BRL1 disabled.
                for (size_t r = seg.start; r <= seg.end; ++r) {
                    out.token_gate[r] = kGateEnable | kGateInPrefill;
                    out.brl_row_slots[r] = -1;
                    out.row_is_boundary[r] = 0u;
                }
            } else {
                const size_t keep_dec = std::min(seg_len, tail_k);
                const size_t n_pf = seg_len - keep_dec;
                for (size_t off = 0u; off < n_pf; ++off) {
                    out.token_gate[seg.start + off] = kGateEnable | kGateInPrefill;
                }
                for (size_t off = n_pf; off < seg_len; ++off) {
                    const size_t r = seg.start + off;
                    out.token_gate[r] = kGateEnable | (row_in_think[r] ? kGateInThink : kGateInAnswer);
                }
                // BRL1 MUST ignore all non-boundary prefill body rows (even if prefill_tail_k > 1).
                for (size_t r = seg.start; r < seg.end; ++r) {
                    out.row_is_boundary[r] = 0u;
                    out.brl_row_slots[r] = -1;
                }
                out.row_is_boundary[seg.end] = 1u;
                out.brl_row_slots[seg.end] = sid;
            }
        }
        out.segment_last_rows.push_back(seg.end);
    }

    apply_explicit_prefill_boundary_overrides(rows, batch_meta, row_in_think, out);
    enforce_single_boundary_per_slot(out);
    apply_custom_token_gates(rows, custom_gates, n_custom_gates, out);
}

size_t apply_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                      const uint8_t* token_gate, std::vector<float>& agg_accum) {
    if (!table.site_has_residual(site) || rows == 0u) return 0u;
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
    if (!table.site_has_residual(site) || rows == 0u) return 0u;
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
    if (!table.site_has_residual(site) || rows == 0u) return 0u;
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

void observe_bop_site_f32(const float* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, std::vector<float>& bop_scores) {
    if (!table.site_has_bop(site) || rows == 0u || !y) return;
    if (bop_scores.size() < rows) bop_scores.resize(rows, 0.0f);
    const uint32_t N = table.n_embd;
    for (uint32_t p = 0u; p < table.bop.n_probes; ++p) {
        const auto& sp = table.bop.specs[p];
        if (sp.site() != site) continue;
        const float* vec = table.bop.vecs.data() + static_cast<size_t>(p) * N;
        for (size_t r = 0u; r < rows; ++r) {
            const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
            if ((tg & kGateEnable) == 0u) continue;
            const float* row_ptr = y + r * N;
            double dot = 0.0;
            for (uint32_t c = 0u; c < N; ++c) {
                dot += static_cast<double>(row_ptr[c]) * static_cast<double>(vec[c]);
            }
            bop_scores[r] += static_cast<float>((dot - static_cast<double>(sp.mu)) *
                                                static_cast<double>(sp.inv_sd));
        }
    }
}

void observe_bop_site_f16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, std::vector<float>& bop_scores) {
    if (!table.site_has_bop(site) || rows == 0u || !y) return;
    if (bop_scores.size() < rows) bop_scores.resize(rows, 0.0f);
    const uint32_t N = table.n_embd;
    for (uint32_t p = 0u; p < table.bop.n_probes; ++p) {
        const auto& sp = table.bop.specs[p];
        if (sp.site() != site) continue;
        const float* vec = table.bop.vecs.data() + static_cast<size_t>(p) * N;
        for (size_t r = 0u; r < rows; ++r) {
            const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
            if ((tg & kGateEnable) == 0u) continue;
            const uint16_t* row_ptr = y + r * N;
            double dot = 0.0;
            for (uint32_t c = 0u; c < N; ++c) {
                dot += static_cast<double>(f16_to_f32(row_ptr[c])) * static_cast<double>(vec[c]);
            }
            bop_scores[r] += static_cast<float>((dot - static_cast<double>(sp.mu)) *
                                                static_cast<double>(sp.inv_sd));
        }
    }
}

void observe_bop_site_bf16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, std::vector<float>& bop_scores) {
    if (!table.site_has_bop(site) || rows == 0u || !y) return;
    if (bop_scores.size() < rows) bop_scores.resize(rows, 0.0f);
    const uint32_t N = table.n_embd;
    for (uint32_t p = 0u; p < table.bop.n_probes; ++p) {
        const auto& sp = table.bop.specs[p];
        if (sp.site() != site) continue;
        const float* vec = table.bop.vecs.data() + static_cast<size_t>(p) * N;
        for (size_t r = 0u; r < rows; ++r) {
            const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
            if ((tg & kGateEnable) == 0u) continue;
            const uint16_t* row_ptr = y + r * N;
            double dot = 0.0;
            for (uint32_t c = 0u; c < N; ++c) {
                dot += static_cast<double>(bf16_to_f32(row_ptr[c])) * static_cast<double>(vec[c]);
            }
            bop_scores[r] += static_cast<float>((dot - static_cast<double>(sp.mu)) *
                                                static_cast<double>(sp.inv_sd));
        }
    }
}

void observe_brl_route_f32(const float* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                           std::unordered_map<int32_t, bool>& slot_latched,
                           const std::vector<size_t>* row_to_batch) {
    const int32_t route_idx = table.site_brl_route(site);
    if (route_idx < 0 || !table.brl.has_route_probe || rows == 0u || !y || !row_is_boundary) return;
    const auto& rp = table.brl.route_probe;
    const size_t idx = static_cast<size_t>(route_idx);
    const bool is_first = (idx == 0u);
    const bool is_last = (idx + 1u == rp.sites.size());
    const uint32_t N = table.n_embd;
    const float* vec = rp.vecs.data() + idx * N;
    const double mu = static_cast<double>(rp.mus[idx]);
    const double inv_sd = static_cast<double>(rp.inv_sds[idx]);
    std::unordered_set<int32_t> seen_slots;

    for (size_t r = 0u; r < rows; ++r) {
        if (row_is_boundary[r] == 0u) continue;
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (slot < 0 || seen_slots.count(slot) > 0u) continue;
        seen_slots.insert(slot);

        const size_t b_row = (row_to_batch && r < row_to_batch->size()) ? (*row_to_batch)[r] : r;
        if (b_row >= route_accum.size()) route_accum.resize(b_row + 1u, 0.0f);

        const float* row_ptr = y + r * N;
        double dot = 0.0;
        for (uint32_t c = 0u; c < N; ++c) {
            dot += static_cast<double>(row_ptr[c]) * static_cast<double>(vec[c]);
        }
        const float contrib = static_cast<float>((dot - mu) * inv_sd);
        route_accum[b_row] = is_first ? contrib : (route_accum[b_row] + contrib);
        if (is_last) {
            slot_latched[slot] = (route_accum[b_row] > rp.thresh);
        }
    }
}

void observe_brl_route_f16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                           std::unordered_map<int32_t, bool>& slot_latched,
                           const std::vector<size_t>* row_to_batch) {
    const int32_t route_idx = table.site_brl_route(site);
    if (route_idx < 0 || !table.brl.has_route_probe || rows == 0u || !y || !row_is_boundary) return;
    const auto& rp = table.brl.route_probe;
    const size_t idx = static_cast<size_t>(route_idx);
    const bool is_first = (idx == 0u);
    const bool is_last = (idx + 1u == rp.sites.size());
    const uint32_t N = table.n_embd;
    const float* vec = rp.vecs.data() + idx * N;
    const double mu = static_cast<double>(rp.mus[idx]);
    const double inv_sd = static_cast<double>(rp.inv_sds[idx]);
    std::unordered_set<int32_t> seen_slots;

    for (size_t r = 0u; r < rows; ++r) {
        if (row_is_boundary[r] == 0u) continue;
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (slot < 0 || seen_slots.count(slot) > 0u) continue;
        seen_slots.insert(slot);

        const size_t b_row = (row_to_batch && r < row_to_batch->size()) ? (*row_to_batch)[r] : r;
        if (b_row >= route_accum.size()) route_accum.resize(b_row + 1u, 0.0f);

        const uint16_t* row_ptr = y + r * N;
        double dot = 0.0;
        for (uint32_t c = 0u; c < N; ++c) {
            dot += static_cast<double>(f16_to_f32(row_ptr[c])) * static_cast<double>(vec[c]);
        }
        const float contrib = static_cast<float>((dot - mu) * inv_sd);
        route_accum[b_row] = is_first ? contrib : (route_accum[b_row] + contrib);
        if (is_last) {
            slot_latched[slot] = (route_accum[b_row] > rp.thresh);
        }
    }
}

void observe_brl_route_bf16(const uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                            const uint8_t* token_gate, const int32_t* brl_row_slots,
                            const uint8_t* row_is_boundary, std::vector<float>& route_accum,
                            std::unordered_map<int32_t, bool>& slot_latched,
                            const std::vector<size_t>* row_to_batch) {
    const int32_t route_idx = table.site_brl_route(site);
    if (route_idx < 0 || !table.brl.has_route_probe || rows == 0u || !y || !row_is_boundary) return;
    const auto& rp = table.brl.route_probe;
    const size_t idx = static_cast<size_t>(route_idx);
    const bool is_first = (idx == 0u);
    const bool is_last = (idx + 1u == rp.sites.size());
    const uint32_t N = table.n_embd;
    const float* vec = rp.vecs.data() + idx * N;
    const double mu = static_cast<double>(rp.mus[idx]);
    const double inv_sd = static_cast<double>(rp.inv_sds[idx]);
    std::unordered_set<int32_t> seen_slots;

    for (size_t r = 0u; r < rows; ++r) {
        if (row_is_boundary[r] == 0u) continue;
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        if ((tg & kGateEnable) == 0u) continue;
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (slot < 0 || seen_slots.count(slot) > 0u) continue;
        seen_slots.insert(slot);

        const size_t b_row = (row_to_batch && r < row_to_batch->size()) ? (*row_to_batch)[r] : r;
        if (b_row >= route_accum.size()) route_accum.resize(b_row + 1u, 0.0f);

        const uint16_t* row_ptr = y + r * N;
        double dot = 0.0;
        for (uint32_t c = 0u; c < N; ++c) {
            dot += static_cast<double>(bf16_to_f32(row_ptr[c])) * static_cast<double>(vec[c]);
        }
        const float contrib = static_cast<float>((dot - mu) * inv_sd);
        route_accum[b_row] = is_first ? contrib : (route_accum[b_row] + contrib);
        if (is_last) {
            slot_latched[slot] = (route_accum[b_row] > rp.thresh);
        }
    }
}

size_t apply_brl_site_f32(float* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, const int32_t* brl_row_slots,
                          const std::unordered_map<int32_t, bool>* slot_latched) {
    const int32_t blk_idx = table.site_brl_block(site);
    if (blk_idx < 0 || rows == 0u || !y) return 0u;
    const auto& blk = table.brl.blocks[static_cast<size_t>(blk_idx)];
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> hidden_buf;
    thread_local std::vector<float> rot_buf;
    thread_local std::vector<float> delta_buf;

    size_t modified = 0u;
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (!brl_row_enabled(table, tg, slot, slot_latched)) continue;
        float* row_ptr = y + r * N;
        if (!compute_brl_row_delta(row_ptr, N, blk, hidden_buf, rot_buf, delta_buf)) continue;
        bool row_changed = false;
        for (uint32_t c = 0u; c < N; ++c) {
            if (delta_buf[c] != 0.0f) {
                row_ptr[c] = row_ptr[c] + delta_buf[c];
                row_changed = true;
            }
        }
        if (row_changed) ++modified;
    }
    return modified;
}

size_t apply_brl_site_f16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                          const uint8_t* token_gate, const int32_t* brl_row_slots,
                          const std::unordered_map<int32_t, bool>* slot_latched) {
    const int32_t blk_idx = table.site_brl_block(site);
    if (blk_idx < 0 || rows == 0u || !y) return 0u;
    const auto& blk = table.brl.blocks[static_cast<size_t>(blk_idx)];
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> row_f;
    thread_local std::vector<float> hidden_buf;
    thread_local std::vector<float> rot_buf;
    thread_local std::vector<float> delta_buf;
    if (row_f.size() < N) row_f.resize(N);

    size_t modified = 0u;
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (!brl_row_enabled(table, tg, slot, slot_latched)) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) row_f[c] = f16_to_f32(row_ptr[c]);
        if (!compute_brl_row_delta(row_f.data(), N, blk, hidden_buf, rot_buf, delta_buf)) continue;
        bool row_changed = false;
        for (uint32_t c = 0u; c < N; ++c) {
            if (delta_buf[c] != 0.0f) {
                row_ptr[c] = f32_to_f16(row_f[c] + delta_buf[c]);
                row_changed = true;
            }
        }
        if (row_changed) ++modified;
    }
    return modified;
}

size_t apply_brl_site_bf16(uint16_t* y, size_t rows, const SidecarTable& table, uint32_t site,
                           const uint8_t* token_gate, const int32_t* brl_row_slots,
                           const std::unordered_map<int32_t, bool>* slot_latched) {
    const int32_t blk_idx = table.site_brl_block(site);
    if (blk_idx < 0 || rows == 0u || !y) return 0u;
    const auto& blk = table.brl.blocks[static_cast<size_t>(blk_idx)];
    const uint32_t N = table.n_embd;
    thread_local std::vector<float> row_f;
    thread_local std::vector<float> hidden_buf;
    thread_local std::vector<float> rot_buf;
    thread_local std::vector<float> delta_buf;
    if (row_f.size() < N) row_f.resize(N);

    size_t modified = 0u;
    for (size_t r = 0u; r < rows; ++r) {
        const uint8_t tg = token_gate ? token_gate[r] : (kGateEnable | kGateInAnswer);
        const int32_t slot = brl_row_slots ? brl_row_slots[r] : 0;
        if (!brl_row_enabled(table, tg, slot, slot_latched)) continue;
        uint16_t* row_ptr = y + r * N;
        for (uint32_t c = 0u; c < N; ++c) row_f[c] = bf16_to_f32(row_ptr[c]);
        if (!compute_brl_row_delta(row_f.data(), N, blk, hidden_buf, rot_buf, delta_buf)) continue;
        bool row_changed = false;
        for (uint32_t c = 0u; c < N; ++c) {
            if (delta_buf[c] != 0.0f) {
                row_ptr[c] = f32_to_bf16(row_f[c] + delta_buf[c]);
                row_changed = true;
            }
        }
        if (row_changed) ++modified;
    }
    return modified;
}

} // namespace beryl::llama
