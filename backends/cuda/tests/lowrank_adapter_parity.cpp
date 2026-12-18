// tests/lowrank_adapter_parity.cpp - GPU parity, AutoRoute isolation, 0-ULP, and CUDA Graph tests for BRL1.
#include "beryl/lowrank_adapter.hpp"
#include "beryl/pdl.hpp"
#include <beryl_common/bga_wire.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace k = beryl::cuda;
namespace wire = beryl::common;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

uint16_t f32_to_bf16(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
float bf16_to_f32(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}
uint16_t f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}
float f16_to_f32(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

float make_neg_zero_f32() {
    uint32_t u = 0x80000000u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

constexpr uint16_t kNegZeroU16 = 0x8000u;

struct TestBlock {
    uint32_t site = 0u;
    uint16_t rank = 0u;
    uint8_t op_kind = wire::kBrlOpLowrankSilu;
    std::vector<float> mat_a;  // B or Q_T [rank, N]
    std::vector<float> aux;    // b [rank] or M [rank, rank]
    std::vector<float> mat_b;  // U_T [rank, N] (SILU only)
};

struct TestRoute {
    float thresh = 0.0f;
    std::vector<uint32_t> sites;
    std::vector<float> vecs;     // [m, N]
    std::vector<float> mus;      // [m]
    std::vector<float> inv_sds;  // [m]
};

void append_matrix(std::vector<uint8_t>& out, const std::vector<float>& vals, uint16_t dtype_code) {
    if (dtype_code == wire::kBrlDtypeFp32) {
        const auto* p = reinterpret_cast<const uint8_t*>(vals.data());
        out.insert(out.end(), p, p + vals.size() * sizeof(float));
    } else if (dtype_code == wire::kBrlDtypeBf16) {
        for (float v : vals) {
            uint16_t h = f32_to_bf16(v);
            const auto* p = reinterpret_cast<const uint8_t*>(&h);
            out.insert(out.end(), p, p + sizeof(h));
        }
    } else {
        for (float v : vals) {
            uint16_t h = f32_to_f16(v);
            const auto* p = reinterpret_cast<const uint8_t*>(&h);
            out.insert(out.end(), p, p + sizeof(h));
        }
    }
}

std::vector<uint8_t> build_brl1_chunk(uint32_t n_layers, uint32_t n_embd, uint16_t dtype_code,
                                      const std::vector<TestBlock>& blocks, const TestRoute* route = nullptr) {
    std::vector<uint8_t> buf;
    auto put = [&](const auto& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };

    uint64_t caps = 0ull;
    for (const auto& blk : blocks) {
        caps |= (blk.op_kind == wire::kBrlOpLowrankSilu) ? wire::kBrlCapLowrankSilu : wire::kBrlCapOrthoRot;
    }
    const uint16_t n_route = (route != nullptr && !route->sites.empty())
                                 ? static_cast<uint16_t>(route->sites.size())
                                 : uint16_t{0u};
    const uint16_t bk = (n_route > 0u) ? uint16_t{1u} : uint16_t{0u};
    if (n_route > 0u) caps |= wire::kBrlCapAutoRoute;

    put(wire::kBrlMagic);
    put(wire::kBrlVersion);
    put(dtype_code);
    put(n_layers);
    put(n_embd);
    put(static_cast<uint16_t>(blocks.size()));
    put(n_route);
    put(bk);
    put(uint16_t{0u});  // flags
    put(caps);
    put(uint32_t{0u});  // crc32 placeholder at offset 32
    put(uint32_t{0u});  // reserved
    buf.insert(buf.end(), 24u, 0x42u);  // deterministic fingerprint

    for (const auto& blk : blocks) {
        put(blk.site);
        put(blk.rank);
        put(blk.op_kind);
        put(uint8_t{0u});
        if (blk.op_kind == wire::kBrlOpLowrankSilu) {
            append_matrix(buf, blk.mat_a, dtype_code);
            append_matrix(buf, blk.aux, wire::kBrlDtypeFp32);
            append_matrix(buf, blk.mat_b, dtype_code);
        } else {
            append_matrix(buf, blk.mat_a, dtype_code);
            append_matrix(buf, blk.aux, wire::kBrlDtypeFp32);
        }
    }

    if (n_route > 0u) {
        put(route->thresh);
        for (uint32_t s : route->sites) put(s);
        append_matrix(buf, route->vecs, dtype_code);
        append_matrix(buf, route->mus, wire::kBrlDtypeFp32);
        append_matrix(buf, route->inv_sds, wire::kBrlDtypeFp32);
    }

    const uint32_t crc = wire::detail::compute_brl1_crc32(buf.data(), buf.size());
    std::memcpy(buf.data() + 32u, &crc, sizeof(crc));
    return buf;
}

// Orthonormal [r, N] matrix via Gram-Schmidt on non-zero columns [0..active_cols).
std::vector<float> make_orthonormal_qt(int r, int N, int active_cols, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> q((size_t) r * (size_t) N, 0.0);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < active_cols; ++j) q[(size_t) i * (size_t) N + (size_t) j] = nd(rng);
        for (int prev = 0; prev < i; ++prev) {
            double dot = 0.0;
            for (int j = 0; j < active_cols; ++j) {
                dot += q[(size_t) i * (size_t) N + (size_t) j] * q[(size_t) prev * (size_t) N + (size_t) j];
            }
            for (int j = 0; j < active_cols; ++j) {
                q[(size_t) i * (size_t) N + (size_t) j] -= dot * q[(size_t) prev * (size_t) N + (size_t) j];
            }
        }
        double nrm = 0.0;
        for (int j = 0; j < active_cols; ++j) {
            const double v = q[(size_t) i * (size_t) N + (size_t) j];
            nrm += v * v;
        }
        const double inv = 1.0 / std::sqrt(nrm);
        for (int j = 0; j < active_cols; ++j) q[(size_t) i * (size_t) N + (size_t) j] *= inv;
    }
    std::vector<float> out(q.size());
    for (size_t i = 0; i < q.size(); ++i) out[i] = static_cast<float>(q[i]);
    return out;
}

// Build M = R - I_r where R in SO(r) via block-2x2 Givens rotations (guaranteed orthogonal, det = +1).
std::vector<float> make_so_r_minus_eye(int r, double base_angle) {
    std::vector<double> R((size_t) r * (size_t) r, 0.0);
    for (int i = 0; i < r; ++i) R[(size_t) i * (size_t) r + (size_t) i] = 1.0;

    auto apply_givens = [&](int a, int b, double theta) {
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        for (int col = 0; col < r; ++col) {
            const double ra = R[(size_t) a * (size_t) r + (size_t) col];
            const double rb = R[(size_t) b * (size_t) r + (size_t) col];
            R[(size_t) a * (size_t) r + (size_t) col] = c * ra - s * rb;
            R[(size_t) b * (size_t) r + (size_t) col] = s * ra + c * rb;
        }
    };
    for (int i = 0; i + 1 < r; ++i) {
        apply_givens(i, i + 1, base_angle * (0.7 + 0.13 * (double) (i % 5)));
    }
    std::vector<float> M((size_t) r * (size_t) r, 0.0f);
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            const double eye = (i == j) ? 1.0 : 0.0;
            M[(size_t) i * (size_t) r + (size_t) j] = static_cast<float>(R[(size_t) i * (size_t) r + (size_t) j] - eye);
        }
    }
    return M;
}

void cpu_ref_silu(std::vector<double>& y_row, int r, int N,
                  const std::vector<float>& B, const std::vector<float>& b, const std::vector<float>& UT) {
    std::vector<double> z((size_t) r, 0.0);
    double max_z = 0.0;
    for (int i = 0; i < r; ++i) {
        double h = (double) b[(size_t) i];
        for (int j = 0; j < N; ++j) h += y_row[(size_t) j] * (double) B[(size_t) i * (size_t) N + (size_t) j];
        if (h >= 0.0) {
            z[(size_t) i] = h / (1.0 + std::exp(-h));
        } else if (h < -88.0) {
            z[(size_t) i] = 0.0;
        } else {
            const double eh = std::exp(h);
            z[(size_t) i] = (h * eh) / (1.0 + eh);
        }
        max_z = std::max(max_z, std::abs(z[(size_t) i]));
    }
    if (max_z == 0.0) return;
    for (int j = 0; j < N; ++j) {
        double d = 0.0;
        for (int i = 0; i < r; ++i) d += z[(size_t) i] * (double) UT[(size_t) i * (size_t) N + (size_t) j];
        y_row[(size_t) j] += d;
    }
}

void cpu_ref_ortho(std::vector<double>& y_row, int r, int N,
                   const std::vector<float>& QT, const std::vector<float>& M) {
    std::vector<double> p((size_t) r, 0.0);
    for (int i = 0; i < r; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += y_row[(size_t) j] * (double) QT[(size_t) i * (size_t) N + (size_t) j];
        p[(size_t) i] = s;
    }
    std::vector<double> c((size_t) r, 0.0);
    double max_c = 0.0;
    for (int i = 0; i < r; ++i) {
        double s = 0.0;
        for (int j = 0; j < r; ++j) s += (double) M[(size_t) i * (size_t) r + (size_t) j] * p[(size_t) j];
        c[(size_t) i] = s;
        max_c = std::max(max_c, std::abs(s));
    }
    if (max_c == 0.0) return;
    for (int j = 0; j < N; ++j) {
        double d = 0.0;
        for (int i = 0; i < r; ++i) d += c[(size_t) i] * (double) QT[(size_t) i * (size_t) N + (size_t) j];
        y_row[(size_t) j] += d;
    }
}

void run_ops_parity_for_shape(int64_t N, int rank_silu, int rank_ortho, const char* tag) {
    std::mt19937 rng(20261217u + static_cast<uint32_t>(N + rank_silu));
    std::normal_distribution<float> nd(0.0f, 0.15f);
    constexpr int64_t L = 2;
    constexpr int64_t T = 4;

    // Leave column 1 (inside first vec4!) strictly zero in U_T and Q_T to test per-element -0.0 preservation.
    TestBlock blk_silu;
    blk_silu.site = 1u;  // layer 0, half 1
    blk_silu.rank = static_cast<uint16_t>(rank_silu);
    blk_silu.op_kind = wire::kBrlOpLowrankSilu;
    blk_silu.mat_a.resize((size_t) rank_silu * (size_t) N);
    blk_silu.aux.resize((size_t) rank_silu);
    blk_silu.mat_b.resize((size_t) rank_silu * (size_t) N);
    for (float& v : blk_silu.mat_a) v = nd(rng);
    for (float& v : blk_silu.aux) v = nd(rng) * 0.5f;
    for (float& v : blk_silu.mat_b) v = nd(rng);
    for (int i = 0; i < rank_silu; ++i) blk_silu.mat_b[(size_t) i * (size_t) N + 1u] = 0.0f;

    TestBlock blk_ortho;
    blk_ortho.site = 2u;  // layer 1, half 0
    blk_ortho.rank = static_cast<uint16_t>(rank_ortho);
    blk_ortho.op_kind = wire::kBrlOpOrthoRot;
    // Build orthonormal Q_T over columns [0..N-4) and keep tail columns [N-4..N) zero for -0.0 canary.
    const int active_cols = (int) N - 4;
    blk_ortho.mat_a = make_orthonormal_qt(rank_ortho, (int) N, active_cols, rng);
    blk_ortho.aux = make_so_r_minus_eye(rank_ortho, 0.42);
    // Zero column 1 as well? Keep orthonormal over [0..active_cols); tail column N-1 is strictly 0 in Q_T!

    const auto chunk = build_brl1_chunk((uint32_t) L, (uint32_t) N, wire::kBrlDtypeFp32, {blk_silu, blk_ortho});
    std::string err;
    k::lowrank_adapter_reset();
    const std::string lbl_load = std::string(tag) + " load_bytes succeeds";
    check(k::lowrank_adapter_load_bytes(chunk.data(), chunk.size(), L, N, err), lbl_load.c_str());

    // Build inputs: row 0..2 random with -0.0 canaries on zero-delta cols, row 3 bypassed via slot = -1.
    std::vector<float> y_f32((size_t) (T * N));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < N; ++j) y_f32[(size_t) (t * N + j)] = nd(rng) * 3.0f;
        y_f32[(size_t) (t * N + 1)] = make_neg_zero_f32();
        y_f32[(size_t) (t * N + N - 1)] = make_neg_zero_f32();
    }
    std::vector<uint16_t> y_bf16((size_t) (T * N));
    std::vector<uint16_t> y_f16((size_t) (T * N));
    for (size_t i = 0; i < y_f32.size(); ++i) {
        uint32_t u = 0u;
        std::memcpy(&u, &y_f32[i], 4u);
        if (u == 0x80000000u) {
            y_bf16[i] = kNegZeroU16;
            y_f16[i] = kNegZeroU16;
        } else {
            y_bf16[i] = f32_to_bf16(y_f32[i]);
            y_f16[i] = f32_to_f16(y_f32[i]);
        }
    }

    const int32_t slots[T] = {0, 1, 2, -1};
    check(k::lowrank_adapter_configure_batch(slots, nullptr, T, nullptr),
          (std::string(tag) + " configure_batch succeeds").c_str());

    // FP32 test (both SILU and ORTHO_ROT)
    {
        float* d_y = nullptr;
        ck(cudaMalloc(&d_y, y_f32.size() * sizeof(float)), "malloc d_y f32");
        ck(cudaMemcpy(d_y, y_f32.data(), y_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d f32");
        k::lowrank_adapter_apply_f32(d_y, 0, 1, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync f32 silu");
        std::vector<float> got_silu(y_f32.size());
        ck(cudaMemcpy(got_silu.data(), d_y, y_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h f32 silu");

        double max_err_silu = 0.0;
        bool col1_neg0_ok = true;
        bool bypass_0ulp = std::memcmp(y_f32.data() + 3 * N, got_silu.data() + 3 * N, (size_t) N * 4u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            uint32_t u1 = 0u;
            std::memcpy(&u1, &got_silu[(size_t) (t * N + 1)], 4u);
            if (u1 != 0x80000000u) col1_neg0_ok = false;
            std::vector<double> ref((size_t) N);
            for (int64_t j = 0; j < N; ++j) ref[(size_t) j] = (double) y_f32[(size_t) (t * N + j)];
            cpu_ref_silu(ref, rank_silu, (int) N, blk_silu.mat_a, blk_silu.aux, blk_silu.mat_b);
            for (int64_t j = 0; j < N; ++j) {
                max_err_silu = std::max(max_err_silu, std::abs((double) got_silu[(size_t) (t * N + j)] - ref[(size_t) j]));
            }
        }
        std::printf("    %s FP32 SILU max_err = %.3g\n", tag, max_err_silu);
        check(max_err_silu < 1e-4 && col1_neg0_ok && bypass_0ulp,
              (std::string(tag) + " FP32 OP_LOWRANK_SILU parity + col1 -0.0 + bypass 0-ULP").c_str());

        // ORTHO_ROT on fresh y_f32
        ck(cudaMemcpy(d_y, y_f32.data(), y_f32.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d f32 ortho");
        k::lowrank_adapter_apply_f32(d_y, 1, 0, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync f32 ortho");
        std::vector<float> got_ortho(y_f32.size());
        ck(cudaMemcpy(got_ortho.data(), d_y, y_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h f32 ortho");

        double max_err_ortho = 0.0;
        double max_norm_rel = 0.0;
        bool tail_neg0_ok = true;
        bool ortho_bypass_0ulp = std::memcmp(y_f32.data() + 3 * N, got_ortho.data() + 3 * N, (size_t) N * 4u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            uint32_t u_tail = 0u;
            std::memcpy(&u_tail, &got_ortho[(size_t) (t * N + N - 1)], 4u);
            if (u_tail != 0x80000000u) tail_neg0_ok = false;
            std::vector<double> ref((size_t) N);
            double n_in = 0.0, n_out = 0.0;
            for (int64_t j = 0; j < N; ++j) {
                ref[(size_t) j] = (double) y_f32[(size_t) (t * N + j)];
                n_in += ref[(size_t) j] * ref[(size_t) j];
            }
            cpu_ref_ortho(ref, rank_ortho, (int) N, blk_ortho.mat_a, blk_ortho.aux);
            for (int64_t j = 0; j < N; ++j) {
                const double g = (double) got_ortho[(size_t) (t * N + j)];
                n_out += g * g;
                max_err_ortho = std::max(max_err_ortho, std::abs(g - ref[(size_t) j]));
            }
            max_norm_rel = std::max(max_norm_rel, std::abs(std::sqrt(n_out) - std::sqrt(n_in)) / std::sqrt(n_in));
        }
        std::printf("    %s FP32 ORTHO max_err = %.3g norm_rel = %.3g\n", tag, max_err_ortho, max_norm_rel);
        check(max_err_ortho < 1e-4 && max_norm_rel < 1e-5 && tail_neg0_ok && ortho_bypass_0ulp,
              (std::string(tag) + " FP32 OP_ORTHO_ROT parity + L2 norm + -0.0 + bypass 0-ULP").c_str());
        cudaFree(d_y);
    }

    // BF16 test (SILU + ORTHO_ROT)
    {
        uint16_t* d_y = nullptr;
        ck(cudaMalloc(&d_y, y_bf16.size() * sizeof(uint16_t)), "malloc d_y bf16");
        ck(cudaMemcpy(d_y, y_bf16.data(), y_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d bf16");
        k::lowrank_adapter_apply_bf16(d_y, 0, 1, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync bf16 silu");
        std::vector<uint16_t> got_s(y_bf16.size());
        ck(cudaMemcpy(got_s.data(), d_y, y_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h bf16 silu");

        double err_s = 0.0;
        bool c1_ok = true;
        bool bp_s = std::memcmp(y_bf16.data() + 3 * N, got_s.data() + 3 * N, (size_t) N * 2u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            if (got_s[(size_t) (t * N + 1)] != kNegZeroU16) c1_ok = false;
            std::vector<double> ref((size_t) N);
            for (int64_t j = 0; j < N; ++j) ref[(size_t) j] = (double) bf16_to_f32(y_bf16[(size_t) (t * N + j)]);
            cpu_ref_silu(ref, rank_silu, (int) N, blk_silu.mat_a, blk_silu.aux, blk_silu.mat_b);
            for (int64_t j = 0; j < N; ++j) {
                const double g = (double) bf16_to_f32(got_s[(size_t) (t * N + j)]);
                const double w = (double) bf16_to_f32(f32_to_bf16((float) ref[(size_t) j]));
                err_s = std::max(err_s, std::abs(g - w));
            }
        }
        ck(cudaMemcpy(d_y, y_bf16.data(), y_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d bf16 ortho");
        k::lowrank_adapter_apply_bf16(d_y, 1, 0, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync bf16 ortho");
        std::vector<uint16_t> got_o(y_bf16.size());
        ck(cudaMemcpy(got_o.data(), d_y, y_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h bf16 ortho");

        double err_o = 0.0;
        bool tail_ok = true;
        bool bp_o = std::memcmp(y_bf16.data() + 3 * N, got_o.data() + 3 * N, (size_t) N * 2u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            if (got_o[(size_t) (t * N + N - 1)] != kNegZeroU16) tail_ok = false;
            std::vector<double> ref((size_t) N);
            for (int64_t j = 0; j < N; ++j) ref[(size_t) j] = (double) bf16_to_f32(y_bf16[(size_t) (t * N + j)]);
            cpu_ref_ortho(ref, rank_ortho, (int) N, blk_ortho.mat_a, blk_ortho.aux);
            for (int64_t j = 0; j < N; ++j) {
                const double g = (double) bf16_to_f32(got_o[(size_t) (t * N + j)]);
                const double w = (double) bf16_to_f32(f32_to_bf16((float) ref[(size_t) j]));
                err_o = std::max(err_o, std::abs(g - w));
            }
        }
        std::printf("    %s BF16 silu_err=%.3g ortho_err=%.3g\n", tag, err_s, err_o);
        check(err_s <= 2e-2 && err_o <= 2e-2 && c1_ok && tail_ok && bp_s && bp_o,
              (std::string(tag) + " BF16 SILU & ORTHO_ROT parity + -0.0 + bypass 0-ULP").c_str());
        cudaFree(d_y);
    }

    // FP16 test (SILU + ORTHO_ROT)
    {
        uint16_t* d_y = nullptr;
        ck(cudaMalloc(&d_y, y_f16.size() * sizeof(uint16_t)), "malloc d_y f16");
        ck(cudaMemcpy(d_y, y_f16.data(), y_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d f16");
        k::lowrank_adapter_apply_f16(d_y, 0, 1, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync f16 silu");
        std::vector<uint16_t> got_s(y_f16.size());
        ck(cudaMemcpy(got_s.data(), d_y, y_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h f16 silu");

        double err_s = 0.0;
        bool c1_ok = true;
        bool bp_s = std::memcmp(y_f16.data() + 3 * N, got_s.data() + 3 * N, (size_t) N * 2u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            if (got_s[(size_t) (t * N + 1)] != kNegZeroU16) c1_ok = false;
            std::vector<double> ref((size_t) N);
            for (int64_t j = 0; j < N; ++j) ref[(size_t) j] = (double) f16_to_f32(y_f16[(size_t) (t * N + j)]);
            cpu_ref_silu(ref, rank_silu, (int) N, blk_silu.mat_a, blk_silu.aux, blk_silu.mat_b);
            for (int64_t j = 0; j < N; ++j) {
                const double g = (double) f16_to_f32(got_s[(size_t) (t * N + j)]);
                const double w = (double) f16_to_f32(f32_to_f16((float) ref[(size_t) j]));
                err_s = std::max(err_s, std::abs(g - w));
            }
        }
        ck(cudaMemcpy(d_y, y_f16.data(), y_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d f16 ortho");
        k::lowrank_adapter_apply_f16(d_y, 1, 0, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync f16 ortho");
        std::vector<uint16_t> got_o(y_f16.size());
        ck(cudaMemcpy(got_o.data(), d_y, y_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h f16 ortho");

        double err_o = 0.0;
        bool tail_ok = true;
        bool bp_o = std::memcmp(y_f16.data() + 3 * N, got_o.data() + 3 * N, (size_t) N * 2u) == 0;
        for (int64_t t = 0; t < 3; ++t) {
            if (got_o[(size_t) (t * N + N - 1)] != kNegZeroU16) tail_ok = false;
            std::vector<double> ref((size_t) N);
            for (int64_t j = 0; j < N; ++j) ref[(size_t) j] = (double) f16_to_f32(y_f16[(size_t) (t * N + j)]);
            cpu_ref_ortho(ref, rank_ortho, (int) N, blk_ortho.mat_a, blk_ortho.aux);
            for (int64_t j = 0; j < N; ++j) {
                const double g = (double) f16_to_f32(got_o[(size_t) (t * N + j)]);
                const double w = (double) f16_to_f32(f32_to_f16((float) ref[(size_t) j]));
                err_o = std::max(err_o, std::abs(g - w));
            }
        }
        std::printf("    %s FP16 silu_err=%.3g ortho_err=%.3g\n", tag, err_s, err_o);
        check(err_s <= 5e-3 && err_o <= 5e-3 && c1_ok && tail_ok && bp_s && bp_o,
              (std::string(tag) + " FP16 SILU & ORTHO_ROT parity + -0.0 + bypass 0-ULP").c_str());
        cudaFree(d_y);
    }
}

}  // namespace

int main() {
    // 1. Core operator parity across vec4 (N=2048, r=16/12), large rank > 64 (N=256, r=72), and generic (N=257, r=6)
    run_ops_parity_for_shape(2048, 16, 12, "vec4 N=2048 r=16/12");
    run_ops_parity_for_shape(256, 72, 68, "large-rank N=256 r=72/68");
    run_ops_parity_for_shape(257, 6, 5, "generic N=257 r=6/5");

    // 2. Zero-delta guard: max(|z|) == 0 (SILU) and M == 0 (ORTHO_ROT) preserve -0.0 strictly 0-ULP
    {
        constexpr int64_t L = 2, N = 128, T = 2;
        std::mt19937 rng(777);
        TestBlock b_silu;
        b_silu.site = 0u;
        b_silu.rank = 4u;
        b_silu.op_kind = wire::kBrlOpLowrankSilu;
        b_silu.mat_a.assign((size_t) (4 * N), 1.0f);
        b_silu.aux.assign(4u, 0.0f);
        b_silu.mat_b.assign((size_t) (4 * N), 1.0f);

        TestBlock b_ortho;
        b_ortho.site = 1u;
        b_ortho.rank = 4u;
        b_ortho.op_kind = wire::kBrlOpOrthoRot;
        b_ortho.mat_a = make_orthonormal_qt(4, (int) N, (int) N, rng);
        b_ortho.aux.assign(16u, 0.0f);  // M = 0 (identity rotation)

        const auto chunk = build_brl1_chunk((uint32_t) L, (uint32_t) N, wire::kBrlDtypeFp32, {b_silu, b_ortho});
        std::string err;
        k::lowrank_adapter_reset();
        check(k::lowrank_adapter_load_bytes(chunk.data(), chunk.size(), L, N, err), "zero-delta guard load succeeds");

        std::vector<float> y_neg0((size_t) (T * N), make_neg_zero_f32());
        float* d_y = nullptr;
        ck(cudaMalloc(&d_y, y_neg0.size() * sizeof(float)), "malloc d_y neg0");
        ck(cudaMemcpy(d_y, y_neg0.data(), y_neg0.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d neg0");
        k::lowrank_adapter_apply_f32(d_y, 0, 0, T, N, nullptr);  // y=-0.0, b=0 -> z=0 -> 0-ULP!
        k::lowrank_adapter_apply_f32(d_y, 0, 1, T, N, nullptr);  // M=0 -> c=0 -> 0-ULP!
        ck(cudaDeviceSynchronize(), "sync neg0");
        std::vector<float> got(y_neg0.size());
        ck(cudaMemcpy(got.data(), d_y, y_neg0.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h neg0");
        check(std::memcmp(y_neg0.data(), got.data(), y_neg0.size() * sizeof(float)) == 0,
              "zero-delta guard (max(|z|)==0 & M==0): FP32 -0.0 strictly 0-ULP preserved");

        // Also test M == 0 with non-zero input values + -0.0 canaries in FP16
        std::vector<uint16_t> y16((size_t) (T * N), kNegZeroU16);
        y16[0] = f32_to_f16(2.5f);
        y16[N + 3] = f32_to_f16(-1.75f);
        uint16_t* d_y16 = nullptr;
        ck(cudaMalloc(&d_y16, y16.size() * sizeof(uint16_t)), "malloc d_y16 neg0");
        ck(cudaMemcpy(d_y16, y16.data(), y16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d y16 neg0");
        k::lowrank_adapter_apply_f16(d_y16, 0, 1, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync y16 neg0");
        std::vector<uint16_t> got16(y16.size());
        ck(cudaMemcpy(got16.data(), d_y16, y16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h y16 neg0");
        check(std::memcmp(y16.data(), got16.data(), y16.size() * sizeof(uint16_t)) == 0,
              "zero-delta guard (M==0): FP16 non-zero + -0.0 strictly 0-ULP preserved");
        // Also test negative-tail exact SiLU underflow: B=0, bias=-100, U_T=1, y=0/-0.0 -> exact 0.0f -> 0-ULP!
        {
            TestBlock b_neg_tail;
            b_neg_tail.site = 0u;
            b_neg_tail.rank = 4u;
            b_neg_tail.op_kind = wire::kBrlOpLowrankSilu;
            b_neg_tail.mat_a.assign((size_t) (4 * N), 0.0f);
            b_neg_tail.aux.assign(4u, -100.0f);
            b_neg_tail.mat_b.assign((size_t) (4 * N), 1.0f);
            const auto tail_chunk = build_brl1_chunk((uint32_t) L, (uint32_t) N, wire::kBrlDtypeFp32, {b_neg_tail});
            k::lowrank_adapter_reset();
            check(k::lowrank_adapter_load_bytes(tail_chunk.data(), tail_chunk.size(), L, N, err),
                  "negative-tail bias=-100 SILU load succeeds");

            ck(cudaMemcpy(d_y, y_neg0.data(), y_neg0.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d neg100 f32");
            k::lowrank_adapter_apply_f32(d_y, 0, 0, T, N, nullptr);
            ck(cudaDeviceSynchronize(), "sync neg100 f32");
            ck(cudaMemcpy(got.data(), d_y, y_neg0.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h neg100 f32");

            ck(cudaMemcpy(d_y16, y16.data(), y16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d neg100 bf16");
            k::lowrank_adapter_apply_bf16(d_y16, 0, 0, T, N, nullptr);
            ck(cudaDeviceSynchronize(), "sync neg100 bf16");
            std::vector<uint16_t> got_bf(y16.size());
            ck(cudaMemcpy(got_bf.data(), d_y16, y16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h neg100 bf16");

            ck(cudaMemcpy(d_y16, y16.data(), y16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d neg100 f16");
            k::lowrank_adapter_apply_f16(d_y16, 0, 0, T, N, nullptr);
            ck(cudaDeviceSynchronize(), "sync neg100 f16");
            ck(cudaMemcpy(got16.data(), d_y16, y16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h neg100 f16");

            check(std::memcmp(y_neg0.data(), got.data(), y_neg0.size() * sizeof(float)) == 0 &&
                      std::memcmp(y16.data(), got_bf.data(), y16.size() * sizeof(uint16_t)) == 0 &&
                      std::memcmp(y16.data(), got16.data(), y16.size() * sizeof(uint16_t)) == 0,
                  "SILU negative tail (B=0, bias=-100, U_T=1): exact 0-ULP skip (FP32/BF16/FP16)");
        }
        cudaFree(d_y16);
        cudaFree(d_y);
    }

    // 3. AutoRoute multi-site boundary routing + slot_latched isolation + decode persistence + CUDA Graph replay
    {
        constexpr int64_t L = 3, N = 512, T = 4;
        std::mt19937 rng(999);
        std::normal_distribution<float> nd(0.0f, 0.2f);

        // Two route sites: site 0 (L0.ATTN) and site 1 (L0.FFN), thresh = 1.5
        TestRoute route;
        route.thresh = 1.5f;
        route.sites = {0u, 1u};
        route.vecs.assign((size_t) (2 * N), 0.0f);
        route.vecs[0 * N + 0] = 1.0f;  // site 0 reads dim 0
        route.vecs[1 * N + 1] = 1.0f;  // site 1 reads dim 1
        route.mus = {0.5f, 0.5f};
        route.inv_sds = {0.5f, 0.5f};
        // score(y0, y1) = 0.5 * (y0[0] - 0.5) + 0.5 * (y1[1] - 0.5)

        // Two write sites: site 2 (L1.ATTN, SILU) and site 4 (L2.ATTN, ORTHO_ROT)
        TestBlock w_silu;
        w_silu.site = 2u;
        w_silu.rank = 4u;
        w_silu.op_kind = wire::kBrlOpLowrankSilu;
        w_silu.mat_a.resize((size_t) (4 * N));
        w_silu.aux.assign(4u, 0.25f);
        w_silu.mat_b.resize((size_t) (4 * N));
        for (float& v : w_silu.mat_a) v = nd(rng);
        for (float& v : w_silu.mat_b) v = nd(rng);

        TestBlock w_ortho;
        w_ortho.site = 4u;
        w_ortho.rank = 4u;
        w_ortho.op_kind = wire::kBrlOpOrthoRot;
        w_ortho.mat_a = make_orthonormal_qt(4, (int) N, (int) N, rng);
        w_ortho.aux = make_so_r_minus_eye(4, 0.55);

        // Encode in wire FP16 to verify FP16 wire decoding + CRC32 + container file load!
        const auto brl_chunk = build_brl1_chunk((uint32_t) L, (uint32_t) N, wire::kBrlDtypeFp16,
                                                {w_silu, w_ortho}, &route);
        const std::string bga_path = "/tmp/test_brl1_autoroute.bga";
        {
            std::ofstream out(bga_path, std::ios::binary | std::ios::trunc);
            uint32_t hdr[8] = {wire::kBgaMagicV3, 3u, (uint32_t) L, (uint32_t) N,
                               wire::kBgaFlagHasBrl, 1u, 0u, 0u};
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(brl_chunk.data()), (std::streamsize) brl_chunk.size());
        }

        k::lowrank_adapter_reset();
        std::string err;
        check(k::lowrank_adapter_load_file(bga_path, L, N, err), "BRL1 AutoRoute .bga (FP16 wire) load_file succeeds");
        check(k::lowrank_adapter().has_autoroute &&
                  k::lowrank_adapter().covers(0, 0) && k::lowrank_adapter().covers(0, 1) &&
                  k::lowrank_adapter().covers(1, 0) && !k::lowrank_adapter().covers(1, 1) &&
                  k::lowrank_adapter().covers(2, 0) && !k::lowrank_adapter().covers(2, 1),
              "covers() marks exact union of route sites and write sites");

        // Batch of T=4:
        // row 0: slot=10, is_boundary=1, y0[0]=3.0, y1[1]=2.0 -> score = 0.5*(2.5)+0.5*(1.5)=2.0 > 1.5 -> LATCHES 1!
        // row 1: slot=20, is_boundary=1, y0[0]=1.0, y1[1]=1.0 -> score = 0.5*(0.5)+0.5*(0.5)=0.5 <= 1.5 -> LATCHES 0!
        // row 2: slot=-1 (bypass), is_boundary=1, y0[0]=9.0, y1[1]=9.0 -> NEVER writes!
        // row 3: slot=10, is_boundary=0, y0[0]=-9.0, y1[1]=-9.0 -> non-boundary does NOT overwrite slot 10; fired at write sites!
        const int32_t pref_slots[T] = {10, 20, -1, 10};
        const uint8_t pref_bnd[T] = {1u, 1u, 1u, 0u};
        check(k::lowrank_adapter_configure_batch(pref_slots, pref_bnd, T, nullptr),
              "AutoRoute prefill configure_batch succeeds");

        std::vector<float> y_r0((size_t) (T * N), make_neg_zero_f32());
        std::vector<float> y_r1((size_t) (T * N), make_neg_zero_f32());
        std::vector<float> y_w((size_t) (T * N));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t j = 0; j < N; ++j) y_w[(size_t) (t * N + j)] = (j % 7 == 0) ? make_neg_zero_f32() : (nd(rng) * 2.0f);
        }
        y_r0[0 * N + 0] = 3.0f; y_r1[0 * N + 1] = 2.0f;
        y_r0[1 * N + 0] = 1.0f; y_r1[1 * N + 1] = 1.0f;
        y_r0[2 * N + 0] = 9.0f; y_r1[2 * N + 1] = 9.0f;
        y_r0[3 * N + 0] = -9.0f; y_r1[3 * N + 1] = -9.0f;

        float *d_r0 = nullptr, *d_r1 = nullptr, *d_w = nullptr;
        ck(cudaMalloc(&d_r0, y_r0.size() * 4u), "malloc d_r0");
        ck(cudaMalloc(&d_r1, y_r1.size() * 4u), "malloc d_r1");
        ck(cudaMalloc(&d_w, y_w.size() * 4u), "malloc d_w");
        ck(cudaMemcpy(d_r0, y_r0.data(), y_r0.size() * 4u, cudaMemcpyHostToDevice), "h2d r0");
        ck(cudaMemcpy(d_r1, y_r1.data(), y_r1.size() * 4u, cudaMemcpyHostToDevice), "h2d r1");
        ck(cudaMemcpy(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice), "h2d w");

        k::lowrank_adapter_apply_f32(d_r0, 0, 0, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_r1, 0, 1, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_w, 1, 0, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_w, 2, 0, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync autoroute prefill");

        std::vector<float> r0_out(y_r0.size()), r1_out(y_r1.size()), w_out(y_w.size());
        ck(cudaMemcpy(r0_out.data(), d_r0, y_r0.size() * 4u, cudaMemcpyDeviceToHost), "d2h r0");
        ck(cudaMemcpy(r1_out.data(), d_r1, y_r1.size() * 4u, cudaMemcpyDeviceToHost), "d2h r1");
        ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h w");

        check(std::memcmp(y_r0.data(), r0_out.data(), y_r0.size() * 4u) == 0 &&
                  std::memcmp(y_r1.data(), r1_out.data(), y_r1.size() * 4u) == 0,
              "AutoRoute route sites are strictly read-only (0-ULP incl. -0.0)");

        auto row_eq = [&](const std::vector<float>& a, const std::vector<float>& b, int64_t row) {
            return std::memcmp(a.data() + row * N, b.data() + row * N, (size_t) N * 4u) == 0;
        };
        check(!row_eq(y_w, w_out, 0) && !row_eq(y_w, w_out, 3),
              "AutoRoute prefill: latched slot 10 (boundary & non-boundary rows) fires cleanly");
        check(row_eq(y_w, w_out, 1) && row_eq(y_w, w_out, 2),
              "AutoRoute prefill: unlatched slot 20 & bypass slot -1 strictly 0-ULP (incl. -0.0)");

        // Decode step (is_boundary = all 0): latched slots persist without host sync!
        const int32_t dec_slots[T] = {20, 10, -1, 10};
        check(k::lowrank_adapter_configure_batch(dec_slots, nullptr, T, nullptr),
              "AutoRoute decode configure_batch(is_boundary=nullptr) succeeds");
        ck(cudaMemcpy(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice), "h2d w decode");
        // Route sites still called during decode with low values -> must NOT clobber slot_latched!
        k::lowrank_adapter_apply_f32(d_r1, 0, 0, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_r1, 0, 1, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_w, 1, 0, T, N, nullptr);
        k::lowrank_adapter_apply_f32(d_w, 2, 0, T, N, nullptr);
        ck(cudaDeviceSynchronize(), "sync autoroute decode");
        ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h w decode");
        check(row_eq(y_w, w_out, 0) && !row_eq(y_w, w_out, 1) && row_eq(y_w, w_out, 2) && !row_eq(y_w, w_out, 3),
              "AutoRoute decode persistence: slot 10 stays active, slot 20 & -1 stay 0-ULP");

        // 4. CUDA Graph capture + multi-replay (slot_latched flip, row_slots swap, in-graph AutoRoute, set_enabled)
        cudaStream_t cap_stream = nullptr;
        ck(cudaStreamCreate(&cap_stream), "stream create");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;

        ck(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), "begin capture");
        k::lowrank_adapter_apply_f32(d_r0, 0, 0, T, N, cap_stream);
        k::lowrank_adapter_apply_f32(d_r1, 0, 1, T, N, cap_stream);
        k::lowrank_adapter_apply_f32(d_w, 1, 0, T, N, cap_stream);
        k::lowrank_adapter_apply_f32(d_w, 2, 0, T, N, cap_stream);
        ck(cudaStreamEndCapture(cap_stream, &graph), "end capture");
        ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "graph instantiate");

        // Replay A: manual slot_latched override (slot 10 -> 0, slot 20 -> 1), is_boundary=0
        const int32_t g_slots_a[T] = {10, 20, -1, 20};
        check(k::lowrank_adapter_configure_batch(g_slots_a, nullptr, T, cap_stream),
              "CUDA Graph replay A configure_batch succeeds");
        k::lowrank_adapter_set_slot_latched(10, 0, cap_stream);
        k::lowrank_adapter_set_slot_latched(20, 1, cap_stream);
        ck(cudaMemcpyAsync(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice, cap_stream), "h2d graph A");
        ck(cudaGraphLaunch(graph_exec, cap_stream), "graph launch A");
        ck(cudaStreamSynchronize(cap_stream), "sync graph A");
        ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h graph A");
        check(row_eq(y_w, w_out, 0) && !row_eq(y_w, w_out, 1) && row_eq(y_w, w_out, 2) && !row_eq(y_w, w_out, 3),
              "CUDA Graph replay A (slot_latched flip 10=0, 20=1): exact isolation");

        // Replay B (SAME graph_exec!): re-enable in-graph AutoRoute latching (row 0 slot 10 latches 1, row 1 slot 20 latches 0)
        const int32_t g_slots_b[T] = {10, 20, -1, 10};
        const uint8_t g_bnd_b[T] = {1u, 1u, 1u, 0u};
        check(k::lowrank_adapter_configure_batch(g_slots_b, g_bnd_b, T, cap_stream),
              "CUDA Graph replay B configure_batch succeeds");
        ck(cudaMemcpyAsync(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice, cap_stream), "h2d graph B");
        ck(cudaGraphLaunch(graph_exec, cap_stream), "graph launch B");
        ck(cudaStreamSynchronize(cap_stream), "sync graph B");
        ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h graph B");
        check(!row_eq(y_w, w_out, 0) && row_eq(y_w, w_out, 1) && row_eq(y_w, w_out, 2) && !row_eq(y_w, w_out, 3),
              "CUDA Graph replay B (in-graph AutoRoute re-latches 10=1, 20=0): exact match");

        // Replay C (SAME graph_exec!): global disable via set_enabled(false) -> all rows 0-ULP
        k::lowrank_adapter_set_enabled(false);
        ck(cudaMemcpyAsync(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice, cap_stream), "h2d graph C");
        ck(cudaGraphLaunch(graph_exec, cap_stream), "graph launch C");
        ck(cudaStreamSynchronize(cap_stream), "sync graph C");
        ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h graph C");
        check(std::memcmp(y_w.data(), w_out.data(), y_w.size() * 4u) == 0,
              "CUDA Graph replay C (set_enabled(false)): all rows strictly 0-ULP");
        k::lowrank_adapter_set_enabled(true);

        // Replay C2: idempotent lowrank_adapter_replicate() must preserve captured graph pointers & live slot_latched!
        {
            // From Replay B, slot 10 is latched=1 and slot 20 is latched=0.
            std::string rep_idem_err;
            const bool rep1 = k::lowrank_adapter_replicate(rep_idem_err);
            const bool rep2 = k::lowrank_adapter_replicate(rep_idem_err);
            const int32_t g_slots_idem[T] = {10, 20, -1, 10};
            check(rep1 && rep2 && k::lowrank_adapter_configure_batch(g_slots_idem, nullptr, T, cap_stream),
                  "repeated replicate() on same device succeeds idempotently");
            ck(cudaMemcpyAsync(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice, cap_stream), "h2d graph idem");
            ck(cudaGraphLaunch(graph_exec, cap_stream), "graph launch after replicate");
            ck(cudaStreamSynchronize(cap_stream), "sync graph after replicate");
            ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h graph idem");
            check(!row_eq(y_w, w_out, 0) && row_eq(y_w, w_out, 1) && row_eq(y_w, w_out, 2) && !row_eq(y_w, w_out, 3),
                  "repeated replicate() preserves captured graph addresses & live slot_latched");
        }

        // Fail-closed validation: duplicate boundary per slot & slot >= kBrlMaxSlots rejection
        {
            const int32_t dup_slots[T] = {10, 10, 20, -1};
            const uint8_t dup_bnd[T] = {1u, 1u, 1u, 1u};
            check(!k::lowrank_adapter_configure_batch(dup_slots, dup_bnd, T, cap_stream),
                  "configure_batch rejects duplicate AutoRoute boundary for same slot");

            const int32_t bypass_dup_slots[T] = {-1, -1, 10, 20};
            const uint8_t bypass_dup_bnd[T] = {1u, 1u, 1u, 0u};
            check(k::lowrank_adapter_configure_batch(bypass_dup_slots, bypass_dup_bnd, T, cap_stream),
                  "configure_batch allows multiple bypass (-1) boundary rows");

            const int32_t oob_exact[T] = {static_cast<int32_t>(k::kBrlMaxSlots), 0, -1, 1};
            const int32_t oob_above[T] = {static_cast<int32_t>(k::kBrlMaxSlots + 7), 0, -1, 1};
            check(!k::lowrank_adapter_configure_batch(oob_exact, nullptr, T, cap_stream) &&
                      !k::lowrank_adapter_configure_batch(oob_above, nullptr, T, cap_stream),
                  "configure_batch rejects slot >= kBrlMaxSlots (sentinel reserved)");

            // Verify set_slot_latched rejects sentinel slot == kBrlMaxSlots safely and accepts kBrlMaxSlots - 1.
            k::lowrank_adapter_set_slot_latched(static_cast<int32_t>(k::kBrlMaxSlots), 1, cap_stream);
            const int32_t max_valid_slot = static_cast<int32_t>(k::kBrlMaxSlots - 1);
            const int32_t edge_slots[T] = {max_valid_slot, -1, -1, -1};
            k::lowrank_adapter_set_slot_latched(max_valid_slot, 1, cap_stream);
            check(k::lowrank_adapter_configure_batch(edge_slots, nullptr, T, cap_stream),
                  "configure_batch accepts max valid slot kBrlMaxSlots - 1");
            ck(cudaMemcpyAsync(d_w, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice, cap_stream), "h2d edge slot");
            ck(cudaGraphLaunch(graph_exec, cap_stream), "graph launch edge slot");
            ck(cudaStreamSynchronize(cap_stream), "sync edge slot");
            ck(cudaMemcpy(w_out.data(), d_w, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h edge slot");
            check(!row_eq(y_w, w_out, 0) && row_eq(y_w, w_out, 1),
                  "slot == kBrlMaxSlots - 1 fires cleanly & sentinel set_slot_latched rejected safely");
        }

        // Replay D: BF16 & FP16 AutoRoute + write chain under Blackwell/Hopper PDL (griddepcontrol)
        {
            std::vector<uint16_t> r0_16(y_r0.size()), r1_16(y_r1.size()), w_16(y_w.size());
            auto fill_u16 = [](const std::vector<float>& src, std::vector<uint16_t>& dst, bool fp16) {
                for (size_t i = 0; i < src.size(); ++i) {
                    uint32_t u = 0u;
                    std::memcpy(&u, &src[i], 4u);
                    if (u == 0x80000000u) dst[i] = kNegZeroU16;
                    else dst[i] = fp16 ? f32_to_f16(src[i]) : f32_to_bf16(src[i]);
                }
            };
            uint16_t *dr0_16 = nullptr, *dr1_16 = nullptr, *dw_16 = nullptr;
            ck(cudaMalloc(&dr0_16, r0_16.size() * 2u), "malloc dr0_16");
            ck(cudaMalloc(&dr1_16, r1_16.size() * 2u), "malloc dr1_16");
            ck(cudaMalloc(&dw_16, w_16.size() * 2u), "malloc dw_16");

            for (int mode = 0; mode < 2; ++mode) {
                const bool is_f16 = (mode == 1);
                fill_u16(y_r0, r0_16, is_f16);
                fill_u16(y_r1, r1_16, is_f16);
                fill_u16(y_w, w_16, is_f16);
                ck(cudaMemcpy(dr0_16, r0_16.data(), r0_16.size() * 2u, cudaMemcpyHostToDevice), "h2d r0_16");
                ck(cudaMemcpy(dr1_16, r1_16.data(), r1_16.size() * 2u, cudaMemcpyHostToDevice), "h2d r1_16");
                ck(cudaMemcpy(dw_16, w_16.data(), w_16.size() * 2u, cudaMemcpyHostToDevice), "h2d w_16");
                k::lowrank_adapter_set_slot_latched(10, 0, cap_stream);
                k::lowrank_adapter_set_slot_latched(20, 1, cap_stream);
                check(k::lowrank_adapter_configure_batch(pref_slots, pref_bnd, T, cap_stream),
                      is_f16 ? "PDL FP16 AutoRoute configure_batch succeeds" : "PDL BF16 AutoRoute configure_batch succeeds");
                {
                    k::PdlScope pdl_guard(true);
                    if (is_f16) {
                        k::lowrank_adapter_apply_f16(dr0_16, 0, 0, T, N, cap_stream);
                        k::lowrank_adapter_apply_f16(dr1_16, 0, 1, T, N, cap_stream);
                        k::lowrank_adapter_apply_f16(dw_16, 1, 0, T, N, cap_stream);
                        k::lowrank_adapter_apply_f16(dw_16, 2, 0, T, N, cap_stream);
                    } else {
                        k::lowrank_adapter_apply_bf16(dr0_16, 0, 0, T, N, cap_stream);
                        k::lowrank_adapter_apply_bf16(dr1_16, 0, 1, T, N, cap_stream);
                        k::lowrank_adapter_apply_bf16(dw_16, 1, 0, T, N, cap_stream);
                        k::lowrank_adapter_apply_bf16(dw_16, 2, 0, T, N, cap_stream);
                    }
                }
                ck(cudaStreamSynchronize(cap_stream), "sync pdl u16");
                std::vector<uint16_t> out_r0(r0_16.size()), out_w(w_16.size());
                ck(cudaMemcpy(out_r0.data(), dr0_16, r0_16.size() * 2u, cudaMemcpyDeviceToHost), "d2h r0_16");
                ck(cudaMemcpy(out_w.data(), dw_16, w_16.size() * 2u, cudaMemcpyDeviceToHost), "d2h w_16");
                auto row16_eq = [&](int64_t r) {
                    return std::memcmp(w_16.data() + r * N, out_w.data() + r * N, (size_t) N * 2u) == 0;
                };
                const bool ok_u16 = (std::memcmp(r0_16.data(), out_r0.data(), r0_16.size() * 2u) == 0) &&
                                    !row16_eq(0) && row16_eq(1) && row16_eq(2) && !row16_eq(3);
                check(ok_u16, is_f16 ? "PDL FP16 AutoRoute + write chain: exact latching & 0-ULP isolation"
                                     : "PDL BF16 AutoRoute + write chain: exact latching & 0-ULP isolation");
            }
            cudaFree(dw_16);
            cudaFree(dr1_16);
            cudaFree(dr0_16);
        }

        // 5. Env loading + fail-closed CRC check + multi-GPU replicate
        {
            const char* prev = std::getenv("BERYL_BGA_PATH");
            const std::string saved = prev ? std::string(prev) : std::string();
            const bool had = (prev != nullptr);
            setenv("BERYL_BGA_PATH", bga_path.c_str(), 1);
            k::lowrank_adapter_reset();
            check(k::lowrank_adapter_load_env(L, N, err) && k::lowrank_adapter().loaded(),
                  "lowrank_adapter_load_env loads BRL1 from BERYL_BGA_PATH");
            if (had) setenv("BERYL_BGA_PATH", saved.c_str(), 1);
            else unsetenv("BERYL_BGA_PATH");

            // Corrupted CRC32 must fail closed without destroying live adapter!
            std::vector<uint8_t> bad_chunk = brl_chunk;
            bad_chunk[50] ^= 0x01u;
            std::string bad_err;
            check(!k::lowrank_adapter_load_bytes(bad_chunk.data(), bad_chunk.size(), L, N, bad_err) &&
                      k::lowrank_adapter().loaded(),
                  "corrupted BRL1 CRC32 fails closed while preserving live adapter");

            int dev_count = 0;
            if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count >= 2) {
                ck(cudaSetDevice(1), "setDevice 1");
                std::string rep_err;
                check(k::lowrank_adapter_replicate(rep_err), "multi-GPU lowrank_adapter_replicate(dev 1) succeeds");
                float* d1_y = nullptr;
                ck(cudaMalloc(&d1_y, y_w.size() * 4u), "malloc dev1");
                ck(cudaMemcpy(d1_y, y_w.data(), y_w.size() * 4u, cudaMemcpyHostToDevice), "h2d dev1");
                const int32_t d1_slots[T] = {0, -1, 0, -1};
                check(k::lowrank_adapter_configure_batch(d1_slots, nullptr, T, nullptr),
                      "multi-GPU dev 1 configure_batch succeeds");
                k::lowrank_adapter_set_slot_latched(0, 1, nullptr);
                k::lowrank_adapter_apply_f32(d1_y, 1, 0, T, N, nullptr);
                ck(cudaDeviceSynchronize(), "sync dev1");
                std::vector<float> d1_out(y_w.size());
                ck(cudaMemcpy(d1_out.data(), d1_y, y_w.size() * 4u, cudaMemcpyDeviceToHost), "d2h dev1");
                check(!row_eq(y_w, d1_out, 0) && row_eq(y_w, d1_out, 1),
                      "multi-GPU dev 1 write & bypass 0-ULP verified");
                cudaFree(d1_y);
                ck(cudaSetDevice(0), "restore dev0");
            }
        }

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        cudaStreamDestroy(cap_stream);
        cudaFree(d_w);
        cudaFree(d_r1);
        cudaFree(d_r0);
        std::remove(bga_path.c_str());
    }

    k::lowrank_adapter_reset();
    return g_fail ? 1 : 0;
}
