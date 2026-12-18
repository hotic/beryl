#include "beryl_llama/beryl_ggml.hpp"
#include <beryl_common/bga_wire.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define BERYL_TEST_EXPORT extern "C" __declspec(dllexport)
#else
#define BERYL_TEST_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Minimal mock ggml C API for full end-to-end RuntimeEngine::prepare_graph_eval + eval_callback tests.
struct MockBuffer {
    bool is_host = true;
    std::string name = "CPU";
    uint64_t get_calls = 0;
    uint64_t set_calls = 0;
};

struct MockTensor {
    beryl::llama::GgmlTensorView view{};
    std::string name;
    void* data = nullptr;
    size_t nbytes = 0;
    MockBuffer* buf = nullptr;
};

struct ggml_cgraph {
    std::vector<MockTensor*> nodes;
    std::unordered_map<std::string, MockTensor*> named;
};

namespace {
std::unordered_map<const void*, MockTensor*> g_mock_registry;
} // namespace

BERYL_TEST_EXPORT int ggml_graph_n_nodes(struct ggml_cgraph* cgraph) {
    return cgraph ? static_cast<int>(cgraph->nodes.size()) : 0;
}

BERYL_TEST_EXPORT struct ggml_tensor* ggml_graph_node(struct ggml_cgraph* cgraph, int i) {
    if (!cgraph || i < 0 || static_cast<size_t>(i) >= cgraph->nodes.size()) return nullptr;
    return reinterpret_cast<struct ggml_tensor*>(&cgraph->nodes[static_cast<size_t>(i)]->view);
}

BERYL_TEST_EXPORT struct ggml_tensor* ggml_graph_get_tensor(const struct ggml_cgraph* cgraph, const char* name) {
    if (!cgraph || !name) return nullptr;
    const auto it = cgraph->named.find(name);
    if (it == cgraph->named.end() || !it->second) return nullptr;
    return reinterpret_cast<struct ggml_tensor*>(&it->second->view);
}

BERYL_TEST_EXPORT const char* ggml_get_name(const struct ggml_tensor* t) {
    const auto it = g_mock_registry.find(t);
    return (it != g_mock_registry.end()) ? it->second->name.c_str() : "";
}

BERYL_TEST_EXPORT void* ggml_get_data(const struct ggml_tensor* t) {
    const auto it = g_mock_registry.find(t);
    return (it != g_mock_registry.end()) ? it->second->data : nullptr;
}

BERYL_TEST_EXPORT int64_t ggml_nelements(const struct ggml_tensor* t) {
    if (!t) return 0;
    const auto* tv = reinterpret_cast<const beryl::llama::GgmlTensorView*>(t);
    if (tv->ne[0] <= 0) return 0;
    int64_t n = tv->ne[0];
    for (int i = 1; i < 4; ++i) n *= (tv->ne[i] > 0 ? tv->ne[i] : 1);
    return n;
}

BERYL_TEST_EXPORT int64_t ggml_nrows(const struct ggml_tensor* t) {
    if (!t) return 0;
    const auto* tv = reinterpret_cast<const beryl::llama::GgmlTensorView*>(t);
    return (tv->ne[1] > 0 ? tv->ne[1] : 1) * (tv->ne[2] > 0 ? tv->ne[2] : 1) * (tv->ne[3] > 0 ? tv->ne[3] : 1);
}

BERYL_TEST_EXPORT size_t ggml_nbytes(const struct ggml_tensor* t) {
    const auto it = g_mock_registry.find(t);
    return (it != g_mock_registry.end()) ? it->second->nbytes : 0u;
}

BERYL_TEST_EXPORT bool ggml_is_contiguous(const struct ggml_tensor*) {
    return true;
}

BERYL_TEST_EXPORT bool ggml_backend_buffer_is_host(void* buffer) {
    if (!buffer) return true;
    return static_cast<MockBuffer*>(buffer)->is_host;
}

BERYL_TEST_EXPORT const char* ggml_backend_buffer_name(void* buffer) {
    if (!buffer) return "CPU";
    return static_cast<MockBuffer*>(buffer)->name.c_str();
}

BERYL_TEST_EXPORT void ggml_backend_tensor_get(const struct ggml_tensor* t, void* dst, size_t offset, size_t size) {
    const auto it = g_mock_registry.find(t);
    if (it == g_mock_registry.end() || !it->second->data || !dst) return;
    if (it->second->buf) ++it->second->buf->get_calls;
    std::memcpy(dst, static_cast<const uint8_t*>(it->second->data) + offset, size);
}

BERYL_TEST_EXPORT void ggml_backend_tensor_set(struct ggml_tensor* t, const void* src, size_t offset, size_t size) {
    const auto it = g_mock_registry.find(t);
    if (it == g_mock_registry.end() || !it->second->data || !src) return;
    if (it->second->buf) ++it->second->buf->set_calls;
    std::memcpy(static_cast<uint8_t*>(it->second->data) + offset, src, size);
}

namespace {

using namespace beryl::llama;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::string temp_file(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

void write_u16(std::vector<uint8_t>& buf, uint16_t v) {
    const size_t off = buf.size();
    buf.resize(off + 2u);
    std::memcpy(buf.data() + off, &v, 2u);
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t off = buf.size();
    buf.resize(off + 4u);
    std::memcpy(buf.data() + off, &v, 4u);
}

void write_i32(std::vector<uint8_t>& buf, int32_t v) {
    const size_t off = buf.size();
    buf.resize(off + 4u);
    std::memcpy(buf.data() + off, &v, 4u);
}

void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const size_t off = buf.size();
    buf.resize(off + 8u);
    std::memcpy(buf.data() + off, &v, 8u);
}

void write_f32(std::vector<uint8_t>& buf, float v) {
    const size_t off = buf.size();
    buf.resize(off + 4u);
    std::memcpy(buf.data() + off, &v, 4u);
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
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
    if (exp == 128) return static_cast<uint16_t>(sign | (mant ? 0x7E00u : 0x7C00u));
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp < -14) {
        if (exp < -24) return sign;
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        uint32_t out_m = mant >> shift;
        const uint32_t rb = 1u << (shift - 1);
        if ((mant & rb) && ((mant & (rb - 1u)) || (out_m & 1u))) ++out_m;
        return static_cast<uint16_t>(sign | out_m);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t out_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out_m & 1u))) {
        ++out_m;
        if (out_m == 0x0400u) {
            out_m = 0;
            ++h_exp;
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | out_m);
}

float f16_to_f32(uint16_t h) {
    return beryl::common::detail::wire_fp16_to_f32(h);
}

uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

std::vector<uint8_t> build_bgx3_bytes(uint32_t n_layers, uint32_t hidden, float axis0_w = 1.0f) {
    const uint32_t n_sites = 2u * n_layers;
    const uint32_t n_axes = 2u;
    const uint32_t flags = kBgaFlagHasDet | kBgaFlagGateRelu | kBgaFlagHasExt;
    const uint32_t axis_modes = (0u << 0) | (1u << 2); // axis 0 LINEAR, axis 1 SPHERICAL

    std::vector<uint8_t> raw;
    write_u32(raw, kBgaMagicV3);
    write_u32(raw, 3u);
    write_u32(raw, n_layers);
    write_u32(raw, hidden);
    write_u32(raw, flags);
    write_u32(raw, 1u);
    write_u32(raw, n_axes);
    write_u32(raw, axis_modes);

    std::vector<float> p4(size_t(n_sites) * n_axes * 4u, 0.0f);
    std::vector<float> dv(size_t(n_sites) * n_axes * hidden, 0.0f);
    std::vector<float> dt(size_t(n_sites) * n_axes * hidden, 0.0f);

    // Axis 0: LINEAR, ALL stages, vote consensus 2-of-3 across sites 0, 1, 2 -> steers at site 2.
    {
        const size_t idx = (2u * n_axes + 0u) * 4u;
        p4[idx + 0] = axis0_w;
        p4[idx + 1] = 0.0f;
        p4[idx + 2] = 0.0f;
        p4[idx + 3] = 0.5f;
    }
    for (uint32_t s : {0u, 1u, 2u}) {
        dv[(size_t(s) * n_axes + 0u) * hidden + 0u] = 1.0f;
        dt[(size_t(s) * n_axes + 0u) * hidden + 0u] = 1.0f;
    }
    // Axis 1: SPHERICAL, THINK stage only, steers at site 3.
    {
        const size_t idx = (3u * n_axes + 1u) * 4u;
        p4[idx + 0] = 0.5f;
        p4[idx + 1] = 0.0f;
        p4[idx + 2] = 0.0f;
        p4[idx + 3] = 0.5f;
        dv[(3u * n_axes + 1u) * hidden + 1u] = 1.0f;
        dt[(3u * n_axes + 1u) * hidden + 1u] = 1.0f;
    }

    auto append_f = [&](const std::vector<float>& v) {
        const size_t off = raw.size();
        raw.resize(off + v.size() * sizeof(float));
        std::memcpy(raw.data() + off, v.data(), v.size() * sizeof(float));
    };
    append_f(p4);
    append_f(dv);
    append_f(dt);

    // BGX3 extension block
    write_u32(raw, kBgaExtMagicV3);
    write_u32(raw, kBgaExtVersion);
    uint8_t masks[8] = {static_cast<uint8_t>(kStageAll), static_cast<uint8_t>(kStageThink), 7, 7, 7, 7, 7, 7};
    raw.insert(raw.end(), masks, masks + 8);
    write_u32(raw, 1u);
    write_u32(raw, 0u);
    write_u32(raw, 3u);
    write_f32(raw, 1.0f);
    write_f32(raw, 1.5f);
    write_u32(raw, 1u);
    write_u32(raw, 1u);
    write_u32(raw, 0u);
    write_u32(raw, 1u);
    write_u32(raw, 2u);
    write_f32(raw, 0.5f);
    write_f32(raw, 0.5f);
    write_f32(raw, 0.5f);
    write_f32(raw, -1.0f);
    write_f32(raw, -1.0f);
    write_f32(raw, -1.0f);
    return raw;
}

std::string write_bytes_file(const std::string& path, const std::vector<uint8_t>& raw) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return path;
}

std::string write_bgx3_fixture(const std::string& path, uint32_t n_layers, uint32_t hidden,
                               float axis0_w = 1.0f) {
    return write_bytes_file(path, build_bgx3_bytes(n_layers, hidden, axis0_w));
}

// Build a canonical BOP1 chunk with two probes at site 0 (dim 4) and site 2 (dim 5).
std::vector<uint8_t> build_bop1_chunk(uint32_t n_layers, uint32_t hidden) {
    std::vector<uint8_t> chunk;
    write_u32(chunk, beryl::common::kBopMagic);
    write_u32(chunk, 1u);
    write_u32(chunk, n_layers);
    write_u32(chunk, hidden);
    write_u32(chunk, 2u); // 2 probes: site 0 and site 2
    write_u32(chunk, 1u);
    write_u32(chunk, 0u);
    write_u32(chunk, 0u);
    // OverthinkCfg: ema_alpha, thresh, k_consec, min_think_toks, bias_init, bias_step, max_bias, decay_rate
    write_f32(chunk, 1.0f); // ema_alpha = 1.0 for exact deterministic score tracking
    write_f32(chunk, 1.5f); // thresh
    write_f32(chunk, 2.0f); // k_consec
    write_f32(chunk, 2.0f); // min_think_toks
    write_f32(chunk, 2.5f); // bias_init
    write_f32(chunk, 0.5f); // bias_step
    write_f32(chunk, 4.0f); // max_bias
    write_f32(chunk, 1.0f); // decay_rate

    // Probe 0: layer 0, half 0 (site 0), vec = e_4, mu = 0.0, inv_sd = 0.5
    write_i32(chunk, 0);
    write_i32(chunk, 0);
    write_f32(chunk, 0.0f);
    write_f32(chunk, 0.5f);
    for (uint32_t j = 0; j < hidden; ++j) write_f32(chunk, j == 4u ? 1.0f : 0.0f);

    // Probe 1: layer 1, half 0 (site 2), vec = e_5, mu = 0.0, inv_sd = 0.5
    write_i32(chunk, 1);
    write_i32(chunk, 0);
    write_f32(chunk, 0.0f);
    write_f32(chunk, 0.5f);
    for (uint32_t j = 0; j < hidden; ++j) write_f32(chunk, j == 5u ? 1.0f : 0.0f);
    return chunk;
}

// Build a canonical BRL1 chunk with:
//   - Write block 0 at site 2: OP_LOWRANK_SILU (rank=2, dim 7 strictly zero in U_T for -0.0 canary)
//   - Write block 1 at site 3: OP_ORTHO_ROT (rank=2, 90-degree SO(2) rotation on dims (8, 9), dim 7 zero)
//   - Optional 2-site AutoRoute on route sites (0, 1), vecs e_10 and e_11, thresh=1.5
std::vector<uint8_t> build_brl1_chunk(uint32_t n_layers, uint32_t hidden, bool with_autoroute,
                                      uint16_t dtype_code = beryl::common::kBrlDtypeFp32) {
    auto append_matrix = [&](std::vector<uint8_t>& out, const std::vector<float>& vals) {
        if (dtype_code == beryl::common::kBrlDtypeFp32) {
            for (float v : vals) write_f32(out, v);
        } else if (dtype_code == beryl::common::kBrlDtypeFp16) {
            for (float v : vals) write_u16(out, f32_to_f16(v));
        } else {
            for (float v : vals) write_u16(out, f32_to_bf16(v));
        }
    };

    const uint64_t caps = beryl::common::kBrlCapLowrankSilu | beryl::common::kBrlCapOrthoRot |
                          (with_autoroute ? beryl::common::kBrlCapAutoRoute : 0ull);
    std::vector<uint8_t> chunk;
    write_u32(chunk, beryl::common::kBrlMagic);
    write_u16(chunk, beryl::common::kBrlVersion);
    write_u16(chunk, dtype_code);
    write_u32(chunk, n_layers);
    write_u32(chunk, hidden);
    write_u16(chunk, 2u);                          // n_write
    write_u16(chunk, with_autoroute ? 2u : 0u);    // n_route
    write_u16(chunk, with_autoroute ? 1u : 0u);    // route_boundary_k
    write_u16(chunk, 0u);                          // flags
    write_u64(chunk, caps);
    write_u32(chunk, 0u);                          // crc32 placeholder
    write_u32(chunk, 0u);                          // reserved
    chunk.resize(chunk.size() + 24u, 0u);          // fingerprint

    // Block 0: site 2, rank 2, OP_LOWRANK_SILU
    // B[0, 6] = 1.0, B[1, 12] = 0.5; b = [0.25, -0.5]; U_T[0, 6] = 0.5, U_T[1, 13] = 0.75 (col 7 strictly 0!)
    write_u32(chunk, 2u);
    write_u16(chunk, 2u);
    chunk.push_back(beryl::common::kBrlOpLowrankSilu);
    chunk.push_back(0u);
    std::vector<float> B(2u * hidden, 0.0f);
    B[0u * hidden + 6u] = 1.0f;
    B[1u * hidden + 12u] = 0.5f;
    std::vector<float> b = {0.25f, -0.5f};
    std::vector<float> U_T(2u * hidden, 0.0f);
    U_T[0u * hidden + 6u] = 0.5f;
    U_T[1u * hidden + 13u] = 0.75f;
    append_matrix(chunk, B);
    for (float v : b) write_f32(chunk, v);
    append_matrix(chunk, U_T);

    // Block 1: site 3, rank 2, OP_ORTHO_ROT on dims (8, 9) by theta = pi/2:
    // R = [[0, -1], [1, 0]], M = R - I = [[-1, -1], [1, -1]].
    write_u32(chunk, 3u);
    write_u16(chunk, 2u);
    chunk.push_back(beryl::common::kBrlOpOrthoRot);
    chunk.push_back(0u);
    std::vector<float> Q_T(2u * hidden, 0.0f);
    Q_T[0u * hidden + 8u] = 1.0f;
    Q_T[1u * hidden + 9u] = 1.0f;
    std::vector<float> M = {-1.0f, -1.0f, 1.0f, -1.0f};
    append_matrix(chunk, Q_T);
    for (float v : M) write_f32(chunk, v);

    if (with_autoroute) {
        write_f32(chunk, 1.5f); // thresh
        write_u32(chunk, 0u);   // route site 0
        write_u32(chunk, 1u);   // route site 1
        std::vector<float> rvecs(2u * hidden, 0.0f);
        rvecs[0u * hidden + 10u] = 1.0f;
        rvecs[1u * hidden + 11u] = 1.0f;
        append_matrix(chunk, rvecs);
        write_f32(chunk, 0.0f); // mu[0]
        write_f32(chunk, 0.0f); // mu[1]
        write_f32(chunk, 0.5f); // inv_sd[0]
        write_f32(chunk, 0.5f); // inv_sd[1]
    }

    const uint32_t crc = beryl::common::detail::compute_brl1_crc32(chunk.data(), chunk.size());
    std::memcpy(chunk.data() + 32u, &crc, sizeof(crc));
    return chunk;
}

std::vector<uint8_t> build_tail_only_bga(uint32_t n_layers, uint32_t hidden,
                                         const std::vector<uint8_t>* bop_chunk,
                                         const std::vector<uint8_t>* brl_chunk) {
    uint32_t flags = 0u;
    if (bop_chunk && !bop_chunk->empty()) flags |= kBgaFlagHasBop;
    if (brl_chunk && !brl_chunk->empty()) flags |= kBgaFlagHasBrl;
    std::vector<uint8_t> raw;
    write_u32(raw, kBgaMagicV3);
    write_u32(raw, 3u);
    write_u32(raw, n_layers);
    write_u32(raw, hidden);
    write_u32(raw, flags);
    write_u32(raw, 1u);
    write_u32(raw, 0u); // n_axes = 0
    write_u32(raw, 0u);
    if (bop_chunk) raw.insert(raw.end(), bop_chunk->begin(), bop_chunk->end());
    if (brl_chunk) raw.insert(raw.end(), brl_chunk->begin(), brl_chunk->end());
    return raw;
}

std::vector<uint8_t> build_combined_bga(uint32_t n_layers, uint32_t hidden,
                                        const std::vector<uint8_t>* bop_chunk,
                                        const std::vector<uint8_t>* brl_chunk) {
    std::vector<uint8_t> raw = build_bgx3_bytes(n_layers, hidden);
    uint32_t flags = 0u;
    std::memcpy(&flags, raw.data() + 16u, sizeof(flags));
    if (bop_chunk && !bop_chunk->empty()) flags |= kBgaFlagHasBop;
    if (brl_chunk && !brl_chunk->empty()) flags |= kBgaFlagHasBrl;
    std::memcpy(raw.data() + 16u, &flags, sizeof(flags));
    if (bop_chunk) raw.insert(raw.end(), bop_chunk->begin(), bop_chunk->end());
    if (brl_chunk) raw.insert(raw.end(), brl_chunk->begin(), brl_chunk->end());
    return raw;
}

// Helper to run one mock ggml_cgraph through RuntimeEngine::prepare_graph_eval + eval_callback.
struct MockGraphHarness {
    ggml_cgraph graph;
    std::vector<MockTensor*> owned;

    ~MockGraphHarness() {
        for (MockTensor* mt : owned) {
            g_mock_registry.erase(&mt->view);
            delete mt;
        }
    }

    MockTensor* add_tensor(const std::string& name, int32_t type, int64_t ne0, int64_t ne1,
                           void* data, size_t nbytes, MockBuffer* buf, bool add_as_node = true,
                           MockTensor* s0 = nullptr, MockTensor* s1 = nullptr) {
        auto* mt = new MockTensor{};
        mt->name = name;
        mt->data = data;
        mt->nbytes = nbytes;
        mt->buf = buf;
        mt->view.type = type;
        mt->view.buffer = buf;
        mt->view.ne[0] = ne0;
        mt->view.ne[1] = ne1;
        mt->view.ne[2] = 1;
        mt->view.ne[3] = 1;
        mt->view.src[0] = s0 ? &s0->view : nullptr;
        mt->view.src[1] = s1 ? &s1->view : nullptr;
        g_mock_registry[&mt->view] = mt;
        if (add_as_node) graph.nodes.push_back(mt);
        graph.named[name] = mt;
        owned.push_back(mt);
        return mt;
    }

    bool run(RuntimeEngine::ActiveEvalState& st, const void* sched_key = nullptr) {
        auto& rt = RuntimeEngine::instance();
        if (!rt.prepare_graph_eval(&graph, st, sched_key)) return false;
        for (MockTensor* mt : graph.nodes) {
            auto* gt = reinterpret_cast<struct ggml_tensor*>(&mt->view);
            if (RuntimeEngine::eval_callback(gt, /*ask=*/true, &st)) {
                RuntimeEngine::eval_callback(gt, /*ask=*/false, &st);
            }
        }
        rt.finish_graph_eval(st);
        return true;
    }
};

void test_bgx3_cpu_parity_and_0ulp() {
    const std::string path = write_bgx3_fixture(temp_file("beryl_ggml_test_bgx3.bga"), 2u, 64u);
    SidecarTable tbl;
    std::string err;
    require(load_bga_file(path, tbl, err), "load_bga_file must succeed");
    require(tbl.has_residual && !tbl.has_bop && !tbl.has_brl, "plain BGX3 flags");
    require(tbl.has_agg_gates && tbl.site_active(0) && tbl.site_active(1) && tbl.site_active(2) && tbl.site_active(3),
            "all 4 tap/steer sites must be active");

    const size_t rows = 4;
    const uint32_t N = 64;
    std::vector<float> y(rows * N, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        y[r * N + 2] = 3.0f;
        y[r * N + 3] = -0.0f;
    }
    y[0 * N + 0] = 2.0f;
    y[0 * N + 1] = 1.5f;
    y[1 * N + 0] = 0.1f;
    y[1 * N + 1] = 1.2f;
    y[2 * N + 0] = 0.2f;
    y[3 * N + 0] = 5.0f;

    uint8_t tg[4] = {
        kGateEnable | kGateInAnswer,
        kGateEnable | kGateInThink,
        kGateEnable | kGateInAnswer,
        0u,
    };
    std::vector<float> agg;
    require(apply_site_f32(y.data(), rows, tbl, 0, tg, agg) == 0u, "tap-only site 0 modifies 0 rows");
    require(apply_site_f32(y.data(), rows, tbl, 1, tg, agg) == 0u, "tap-only site 1 modifies 0 rows");

    y[1 * N + 0] = 2.0f;
    std::vector<uint32_t> r1_before(N);
    std::memcpy(r1_before.data(), &y[1 * N], N * sizeof(float));

    const size_t mod_s2 = apply_site_f32(y.data(), rows, tbl, 2, tg, agg);
    require(mod_s2 == 1u, "only row 0 should fire at site 2");
    require(std::fabs(y[0 * N + 0]) < 1e-6f, "row 0 dim 0 linear ablation");
    std::vector<uint32_t> r1_after(N);
    std::memcpy(r1_after.data(), &y[1 * N], N * sizeof(float));
    require(r1_before == r1_after, "row 1 consensus veto must be 0-ULP");

    const float r1_norm_before = std::sqrt(2.0f * 2.0f + 1.2f * 1.2f + 3.0f * 3.0f);
    std::vector<uint32_t> r0_before_s3(N);
    std::memcpy(r0_before_s3.data(), &y[0 * N], N * sizeof(float));
    const size_t mod_s3 = apply_site_f32(y.data(), rows, tbl, 3, tg, agg);
    require(mod_s3 == 1u, "only row 1 (THINK) should fire at site 3");
    std::vector<uint32_t> r0_after_s3(N);
    std::memcpy(r0_after_s3.data(), &y[0 * N], N * sizeof(float));
    require(r0_before_s3 == r0_after_s3, "row 0 (ANSWER) must be 0-ULP untouched at site 3");

    double n2 = 0.0;
    for (uint32_t c = 0; c < N; ++c) n2 += double(y[1 * N + c]) * y[1 * N + c];
    const float r1_norm_after = static_cast<float>(std::sqrt(n2));
    require(std::fabs(r1_norm_after - r1_norm_before) / r1_norm_before < 1e-6f,
            "spherical rotation norm preservation < 1e-6");

    for (size_t r : {size_t(2), size_t(3)}) {
        require(f32_bits(y[r * N + 3]) == 0x80000000u, "FP32 benign/bypass -0.0 canary must be 0-ULP");
    }

    std::vector<uint16_t> y_bf(rows * N, 0u);
    std::vector<uint16_t> y_fp(rows * N, 0u);
    for (size_t r = 0; r < rows; ++r) {
        y_bf[r * N + 3] = 0x8000u;
        y_fp[r * N + 3] = 0x8000u;
    }
    y_bf[0 * N + 0] = f32_to_bf16(2.0f);
    y_fp[0 * N + 0] = 0x4000u;
    y_bf[2 * N + 0] = f32_to_bf16(0.2f);
    y_fp[2 * N + 0] = 0x3266u;

    agg.clear();
    apply_site_bf16(y_bf.data(), rows, tbl, 0, tg, agg);
    apply_site_bf16(y_bf.data(), rows, tbl, 1, tg, agg);
    require(apply_site_bf16(y_bf.data(), rows, tbl, 2, tg, agg) == 1u, "BF16 row 0 fires");
    require(std::fabs(bf16_to_f32(y_bf[0 * N + 0])) < 1e-3f, "BF16 row 0 ablated");
    require(y_bf[2 * N + 3] == 0x8000u && y_bf[3 * N + 3] == 0x8000u, "BF16 -0.0 canary 0-ULP");

    agg.clear();
    apply_site_f16(y_fp.data(), rows, tbl, 0, tg, agg);
    apply_site_f16(y_fp.data(), rows, tbl, 1, tg, agg);
    require(apply_site_f16(y_fp.data(), rows, tbl, 2, tg, agg) == 1u, "FP16 row 0 fires");
    require(y_fp[0 * N + 0] == 0x0000u, "FP16 row 0 ablated");
    require(y_fp[2 * N + 3] == 0x8000u && y_fp[3 * N + 3] == 0x8000u, "FP16 -0.0 canary 0-ULP");

    std::remove(path.c_str());
    std::printf("[PASS] BGX3 CPU parity + FP32/FP16/BF16 0-ULP canary\n");
}

void test_graph_topology_discovery() {
    static std::unordered_map<const void*, std::string> names;
    names.clear();
    std::vector<GgmlTensorView*> all_allocs;
    auto make_node = [&](const std::string& nm, int64_t embd, int32_t dtype = kGgmlTypeF32,
                         GgmlTensorView* s0 = nullptr, GgmlTensorView* s1 = nullptr) {
        auto* t = new GgmlTensorView{};
        t->type = dtype;
        t->ne[0] = embd;
        t->ne[1] = 4;
        t->src[0] = s0;
        t->src[1] = s1;
        names[t] = nm;
        all_allocs.push_back(t);
        return t;
    };

    // Auxiliary leaf tensors (attached via src[], not even required to be in nodes[]!).
    auto* inp_tokens = make_node("inp_tokens", 4, kGgmlTypeI32);
    auto* inp_pos = make_node("inp_pos", 4, kGgmlTypeI32);
    auto* inp_out_ids = make_node("inp_out_ids", 2, kGgmlTypeI32);
    auto* tok_embd = make_node("tok_embd", 256);

    auto* inp_embd = make_node("inp_embd", 256, kGgmlTypeF32, tok_embd, inp_tokens);
    auto* l0_rope = make_node("Qcur-0", 256, kGgmlTypeF32, inp_embd, inp_pos);
    auto* l0_attn_unnamed = make_node("node_42", 256, kGgmlTypeF32, l0_rope);
    auto* l0_ffn_inp = make_node("ffn_inp-0", 256, kGgmlTypeF32, l0_attn_unnamed, inp_embd);
    auto* l0_ffn_out = make_node("ffn_out-0", 256);
    auto* l0_out = make_node("l_out-0", 256, kGgmlTypeF32, l0_ffn_out, l0_ffn_inp);

    auto* l1_attn = make_node("linear_attn_out-1", 256);
    auto* l1_ffn_inp = make_node("ffn_inp-1", 256, kGgmlTypeF32, l1_attn, l0_out);
    auto* l1_ffn_unnamed = make_node("node_99", 256);
    auto* l1_out = make_node("l_out-1", 256, kGgmlTypeF32, l1_ffn_unnamed, l1_ffn_inp);

    auto* l2_attn_pre = make_node("attn_out-2", 256);
    auto* l2_attn_post = make_node("attn_post_norm-2", 256, kGgmlTypeF32, l2_attn_pre);
    auto* l2_sa_out = make_node("sa_out-2", 256, kGgmlTypeF32, l2_attn_post, l1_out);
    auto* l2_ffn_pre = make_node("ffn_out-2", 256);
    auto* l2_ffn_post = make_node("ffn_post_norm-2", 256, kGgmlTypeF32, l2_ffn_pre);
    auto* l2_out = make_node("l_out-2", 256, kGgmlTypeF32, l2_ffn_post, l2_sa_out);

    auto* l3_attn_pre = make_node("attn_out-3", 256);
    auto* l3_attn_post_unnum = make_node("attn_post_norm", 256, kGgmlTypeF32, l3_attn_pre);
    auto* l3_ffn_inp = make_node("ffn_inp-3", 256, kGgmlTypeF32, l3_attn_post_unnum, l2_out);
    auto* l3_ffn_pre = make_node("ffn_out-3", 256);
    auto* l3_ffn_post_unnum = make_node("ffn_post_norm", 256, kGgmlTypeF32, l3_ffn_pre);
    auto* l3_out = make_node("l_out-3", 256, kGgmlTypeF32, l3_ffn_post_unnum, l3_ffn_inp);
    auto* sliced_out = make_node("get_rows_out", 256, kGgmlTypeF32, l3_out, inp_out_ids);
    auto* logits_fallback = make_node("logits", 32000, kGgmlTypeF32, sliced_out);
    auto* result_output = make_node("result_output", 32000, kGgmlTypeF32, logits_fallback);
    auto* mtp_attn = make_node("mtp_attn_out-5", 256);

    const void* nodes[] = {
        inp_embd, l0_rope, l0_attn_unnamed, l0_ffn_inp, l0_ffn_out, l0_out,
        l1_attn, l1_ffn_inp, l1_ffn_unnamed, l1_out,
        l2_attn_pre, l2_attn_post, l2_sa_out, l2_ffn_pre, l2_ffn_post, l2_out,
        l3_attn_pre, l3_attn_post_unnum, l3_ffn_inp, l3_ffn_pre, l3_ffn_post_unnum, l3_out,
        sliced_out, logits_fallback, result_output, mtp_attn,
    };
    auto getter = [](const void* p) -> const char* {
        auto it = names.find(p);
        return (it != names.end()) ? it->second.c_str() : "";
    };

    const ResolvedGraphPlan plan = resolve_graph_nodes(nodes, static_cast<int>(std::size(nodes)), getter);
    require(plan.inferred_layers == 4u, "inferred_layers must be 4 (ignoring mtp_attn_out-5)");
    require(plan.inferred_embd == 256u, "inferred_embd must be 256");
    require(plan.tensor_to_site.at(l0_attn_unnamed) == 0u, "unnamed Qwen3 attn branch resolved via ffn_inp-0");
    require(plan.tensor_to_site.at(l0_ffn_out) == 1u, "explicit ffn_out-0 resolved to site 1");
    require(plan.tensor_to_site.at(l1_attn) == 2u, "explicit linear_attn_out-1 resolved to site 2");
    require(plan.tensor_to_site.at(l1_ffn_unnamed) == 3u, "unnamed FFN branch resolved via l_out-1");
    require(plan.tensor_to_site.count(l2_attn_pre) == 0u, "pre-norm attn_out-2 must yield to attn_post_norm-2");
    require(plan.tensor_to_site.at(l2_attn_post) == 4u, "Gemma3 attn_post_norm-2 resolved to site 4");
    require(plan.tensor_to_site.count(l2_ffn_pre) == 0u, "pre-norm ffn_out-2 must yield to ffn_post_norm-2");
    require(plan.tensor_to_site.at(l2_ffn_post) == 5u, "Gemma3 ffn_post_norm-2 resolved to site 5");
    require(plan.tensor_to_site.count(l3_attn_pre) == 0u, "Gemma2 pre-norm attn_out-3 must yield to unnumbered attn_post_norm");
    require(plan.tensor_to_site.at(l3_attn_post_unnum) == 6u, "Gemma2 unnumbered attn_post_norm resolved to site 6");
    require(plan.tensor_to_site.count(l3_ffn_pre) == 0u, "Gemma2 pre-norm ffn_out-3 must yield to unnumbered ffn_post_norm");
    require(plan.tensor_to_site.at(l3_ffn_post_unnum) == 7u, "Gemma2 unnumbered ffn_post_norm resolved to site 7");
    require(plan.tensor_to_site.count(mtp_attn) == 0u, "mtp_attn_out-5 must not be mapped");

    require(plan.inp_tokens_tensor == inp_tokens, "inp_tokens leaf discovered via src[]");
    require(plan.inp_pos_tensor == inp_pos, "inp_pos leaf discovered via src[]");
    require(plan.inp_out_ids_tensor == inp_out_ids, "inp_out_ids leaf discovered via src[]");
    require(plan.result_output_tensor == result_output, "result_output takes precedence over logits");

    // Verify logits fallback when result_output is absent.
    const void* nodes_no_res[] = {inp_embd, l0_ffn_out, l0_out, logits_fallback};
    const ResolvedGraphPlan plan_logits = resolve_graph_nodes(nodes_no_res, 4, getter);
    require(plan_logits.result_output_tensor == logits_fallback, "logits fallback recognized");

    for (auto* p : all_allocs) delete p;
    std::printf("[PASS] Universal ggml_cgraph topology + auxiliary metadata/logits discovery\n");
}

void test_multimodel_matching() {
    auto& rt = RuntimeEngine::instance();
    rt.clear();
    const std::string p1 = write_bgx3_fixture(temp_file("beryl_ggml_m1.bga"), 2u, 64u);
    const std::string p2 = write_bgx3_fixture(temp_file("beryl_ggml_m2.bga"), 4u, 128u);
    std::string err;
    require(rt.load_single_file(p1, err), "load m1");
    require(rt.load_single_file(p2, err), "load m2");
    require(rt.match_sidecar(2u, 64u) != nullptr, "match 2x64");
    require(rt.match_sidecar(4u, 128u) != nullptr, "match 4x128");
    require(rt.match_sidecar(32u, 4096u) == nullptr, "unmatched geometry returns nullptr");
    rt.clear();
    std::remove(p1.c_str());
    std::remove(p2.c_str());
    std::printf("[PASS] Multi-model sidecar geometry routing\n");
}

void test_common_wire_stateless_rejection_and_super_bga_bundle() {
    namespace fs = std::filesystem;
    const std::string p_ok = write_bgx3_fixture(temp_file("beryl_ggml_wire_ok.bga"), 2u, 64u);

    std::vector<uint8_t> raw;
    std::string err;
    require(beryl::common::detail::read_file_bytes(fs::path(p_ok), raw, err), "read fixture");
    size_t bgx_pos = 0;
    for (size_t i = 32; i + 4 <= raw.size(); i += 4) {
        uint32_t m = 0;
        std::memcpy(&m, raw.data() + i, 4);
        if (m == beryl::common::kBgaExtMagicV3) { bgx_pos = i; break; }
    }
    require(bgx_pos > 0, "found BGX3 magic");
    std::vector<uint8_t> stateful = raw;
    const float bad_alpha = 0.25f;
    std::memcpy(stateful.data() + bgx_pos + 28, &bad_alpha, 4);
    beryl::common::ParsedBgaFile bad_parsed;
    require(!beryl::common::parse_bga_bytes(stateful.data(), stateful.size(), bad_parsed, err),
            "C++ wire codec must reject stateful ema_alpha != 1.0");

    const std::vector<uint8_t> bop_chunk = build_bop1_chunk(2u, 64u);
    const std::vector<uint8_t> brl_chunk = build_brl1_chunk(2u, 64u, /*with_autoroute=*/true,
                                                            beryl::common::kBrlDtypeFp16);

    const std::string p_super = write_bytes_file(
        temp_file("beryl_ggml_super_bga_bop.bga"),
        build_combined_bga(2u, 64u, &bop_chunk, nullptr));
    const std::string p_probe_bga = write_bytes_file(
        temp_file("beryl_ggml_probe_only.bga"),
        build_tail_only_bga(2u, 64u, &bop_chunk, nullptr));
    const std::string p_brl_bga = write_bytes_file(
        temp_file("beryl_ggml_lowrank_only.bga"),
        build_tail_only_bga(2u, 64u, nullptr, &brl_chunk));
    const std::string p_3in1 = write_bytes_file(
        temp_file("beryl_ggml_3in1.bga"),
        build_combined_bga(2u, 64u, &bop_chunk, &brl_chunk));

    beryl::common::ResolvedBundleBytes resolved;
    require(beryl::common::resolve_bundle_path(p_super, resolved, err, 2u, 64u),
            "resolve_bundle_path must unpack super .bga");
    require(resolved.has_bga && resolved.has_bop && resolved.bop_bytes == bop_chunk,
            "super .bga must expose embedded BOP1 bytes verbatim");

    const std::string p_raw_bop = write_bytes_file(temp_file("beryl_ggml_standalone.bop"), bop_chunk);
    require(!beryl::common::resolve_bundle_path(p_raw_bop, resolved, err, 2u, 64u),
            "resolve_bundle_path must reject standalone BOP1 files");
    require(!beryl::common::resolve_bundle_path(std::filesystem::temp_directory_path().string(), resolved, err, 2u, 64u),
            "resolve_bundle_path must reject directories");

    // Verify llama::load_bga_file loads ALL valid .bga combinations cleanly.
    {
        SidecarTable t_super, t_bop, t_brl, t_3in1;
        require(load_bga_file(p_super, t_super, err), "load BGA+BOP1 .bga");
        require(t_super.has_residual && t_super.has_bop && !t_super.has_brl, "BGA+BOP1 flags");

        require(load_bga_file(p_probe_bga, t_bop, err), "load BOP1-only .bga");
        require(!t_bop.has_residual && t_bop.has_bop && !t_bop.has_brl, "BOP1-only flags");
        require(t_bop.site_active(0) && !t_bop.site_active(1) && t_bop.site_active(2) && !t_bop.site_active(3),
                "BOP1-only active_site matches probe sites");

        require(load_bga_file(p_brl_bga, t_brl, err), "load BRL1-only .bga");
        require(!t_brl.has_residual && !t_brl.has_bop && t_brl.has_brl, "BRL1-only flags");
        require(t_brl.brl_raw_bytes == brl_chunk, "BRL1 raw bytes preserved for CUDA upload");
        require(t_brl.site_active(0) && t_brl.site_active(1) && t_brl.site_active(2) && t_brl.site_active(3),
                "BRL1-only active_site covers route + write sites");

        require(load_bga_file(p_3in1, t_3in1, err), "load 3-in-1 .bga");
        require(t_3in1.has_residual && t_3in1.has_bop && t_3in1.has_brl, "3-in-1 flags");
        require(t_3in1.site_has_bop(0) && t_3in1.site_brl_route(0) == 0 && t_3in1.site_brl_block(2) == 0 &&
                t_3in1.site_brl_block(3) == 1 && t_3in1.site_has_residual(2),
                "3-in-1 per-component site tables populated");
    }

    // Hardened fail-closed regression checks (corrupt CRC32, uint64 overflow, truncated BGX3, NaN).
    {
        std::vector<uint8_t> bad_brl_bga;
        require(beryl::common::detail::read_file_bytes(fs::path(p_brl_bga), bad_brl_bga, err), "read brl bga");
        bad_brl_bga.back() ^= 0x01u;
        const std::string p_bad = write_bytes_file(temp_file("beryl_ggml_bad_crc.bga"), bad_brl_bga);
        SidecarTable tmp_tbl;
        require(!load_bga_file(p_bad, tmp_tbl, err), "corrupted BRL1 CRC32 must fail closed in load_bga_file");
        std::remove(p_bad.c_str());
    }
    {
        std::vector<uint8_t> ovf;
        write_u32(ovf, beryl::common::kBgaMagicV3);
        write_u32(ovf, 3u);
        write_u32(ovf, 0x04000000u);
        write_u32(ovf, 0x7FFFFFFEu);
        write_u32(ovf, beryl::common::kBgaFlagHasDet);
        write_u32(ovf, 1u);
        write_u32(ovf, 8u);
        write_u32(ovf, 0u);
        require(!beryl::common::parse_bga_bytes(ovf.data(), ovf.size(), bad_parsed, err),
                "uint64 wrap-around BGA header must fail closed");
    }
    {
        require(!beryl::common::parse_bga_bytes(raw.data(), bgx_pos, bad_parsed, err),
                "truncated BGX3 extension with kBgaFlagHasExt set must fail closed");
    }
    {
        std::vector<uint8_t> nan_raw = raw;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(nan_raw.data() + 32u, &qnan, sizeof(qnan));
        require(!beryl::common::parse_bga_bytes(nan_raw.data(), nan_raw.size(), bad_parsed, err),
                "NaN inside BGA params4 must fail closed");
    }

    std::remove(p_ok.c_str());
    std::remove(p_super.c_str());
    std::remove(p_raw_bop.c_str());
    std::remove(p_probe_bga.c_str());
    std::remove(p_brl_bga.c_str());
    std::remove(p_3in1.c_str());
    std::printf("[PASS] C++20 bga_wire + single-format .bga (BGA/BOP1/BRL1/3-in-1) + fail-closed checks\n");
}

void test_bop1_end_to_end_and_0ulp() {
    constexpr uint32_t L = 2u;
    constexpr uint32_t N = 64u;
    constexpr int64_t kVocab = 32;
    constexpr int32_t kThinkStart = 10;
    constexpr int32_t kThinkEnd = 11;

    const auto bop_chunk = build_bop1_chunk(L, N);
    const std::string p_bop = write_bytes_file(
        temp_file("beryl_ggml_e2e_bop.bga"),
        build_tail_only_bga(L, N, &bop_chunk, nullptr));

    SidecarTable tbl;
    std::string err;
    require(load_bga_file(p_bop, tbl, err), "load BOP1-only table");

    // 1. Direct F32/F16/BF16 read-only observer check with -0.0 canary.
    {
        std::vector<float> a0(N, 0.0f), a2(N, 0.0f);
        a0[4] = 2.0f; a0[7] = -0.0f;
        a2[5] = 2.0f; a2[7] = -0.0f;
        std::vector<float> sc;
        const uint8_t tg = kGateEnable | kGateInThink;
        observe_bop_site_f32(a0.data(), 1u, tbl, 0u, &tg, sc);
        observe_bop_site_f32(a2.data(), 1u, tbl, 2u, &tg, sc);
        require(sc.size() == 1u && std::fabs(sc[0] - 2.0f) < 1e-6f, "BOP1 F32 score = 0.5*2 + 0.5*2 = 2.0");
        require(f32_bits(a0[7]) == 0x80000000u && f32_bits(a2[7]) == 0x80000000u, "BOP1 F32 -0.0 0-ULP");

        std::vector<uint16_t> a0_f16(N, 0u), a2_bf16(N, 0u);
        a0_f16[4] = f32_to_f16(2.0f); a0_f16[7] = 0x8000u;
        a2_bf16[5] = f32_to_bf16(2.0f); a2_bf16[7] = 0x8000u;
        sc.clear();
        observe_bop_site_f16(a0_f16.data(), 1u, tbl, 0u, &tg, sc);
        observe_bop_site_bf16(a2_bf16.data(), 1u, tbl, 2u, &tg, sc);
        require(sc.size() == 1u && std::fabs(sc[0] - 2.0f) < 1e-3f, "BOP1 F16/BF16 score parity");
        require(a0_f16[7] == 0x8000u && a2_bf16[7] == 0x8000u, "BOP1 F16/BF16 -0.0 0-ULP");
    }

    // 2. End-to-end RuntimeEngine with simulated non-host device buffers:
    //    verify tap sites NEVER call tensor_set, and result_output ONLY calls tensor_set when bias > 0.
    auto& rt = RuntimeEngine::instance();
    rt.clear();
    require(rt.load_single_file(p_bop, err), "RuntimeEngine load BOP1");
    beryl_llama_set_think_ids(kThinkStart, kThinkEnd);

    MockBuffer dev_act_buf{false, "Metal0", 0, 0};
    MockBuffer dev_logits_buf{false, "Metal0", 0, 0};
    MockBuffer host_meta_buf{true, "CPU", 0, 0};

    auto run_step = [&](int32_t pos_val, int32_t tok_val, float act_val,
                        std::vector<float>& logits_io, uint64_t& out_act_sets, uint64_t& out_logit_sets) {
        std::vector<float> a0(N, 0.0f), a2(N, 0.0f), f0(N, 0.0f), f1(N, 0.0f);
        a0[4] = act_val; a0[7] = -0.0f;
        a2[5] = act_val; a2[7] = -0.0f;
        int32_t pos_arr[1] = {pos_val};
        int32_t tok_arr[1] = {tok_val};
        int32_t out_arr[1] = {0};

        dev_act_buf.get_calls = 0; dev_act_buf.set_calls = 0;
        dev_logits_buf.get_calls = 0; dev_logits_buf.set_calls = 0;

        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 1, 1, pos_arr, sizeof(pos_arr), &host_meta_buf, false);
        auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 1, 1, tok_arr, sizeof(tok_arr), &host_meta_buf, false);
        auto* t_oid = h.add_tensor("inp_out_ids", kGgmlTypeI32, 1, 1, out_arr, sizeof(out_arr), &host_meta_buf, false);
        auto* t_emb = h.add_tensor("inp_embd", kGgmlTypeF32, N, 1, f0.data(), N * 4u, &dev_act_buf, true, nullptr, t_tok);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 1, a0.data(), N * 4u, &dev_act_buf, true, t_emb, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 1, f0.data(), N * 4u, &dev_act_buf, true, t_a0);
        auto* t_a2 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, a2.data(), N * 4u, &dev_act_buf, true, t_f0);
        auto* t_f1 = h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1.data(), N * 4u, &dev_act_buf, true, t_a2, t_oid);
        h.add_tensor("result_output", kGgmlTypeF32, kVocab, 1, logits_io.data(), kVocab * 4u, &dev_logits_buf, true, t_f1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "BOP1 graph eval must activate");
        require(f32_bits(a0[7]) == 0x80000000u && f32_bits(a2[7]) == 0x80000000u,
                "BOP1 tap activation -0.0 canary untouched");
        out_act_sets = dev_act_buf.set_calls;
        out_logit_sets = dev_logits_buf.set_calls;
    };

    std::vector<float> logits(kVocab, 0.25f);
    logits[3] = -0.0f; // untouched vocab canary
    uint64_t act_sets = 99, logit_sets = 99;

    // Step 1 (pos=0, tok=<think>, score=2.0): think_toks=1 < min_think_toks=2 -> bias=0, 0-ULP!
    run_step(0, kThinkStart, 2.0f, logits, act_sets, logit_sets);
    require(act_sets == 0u && logit_sets == 0u, "step 1 warmup: zero device writes (0-ULP)");
    require(logits[kThinkEnd] == 0.25f && f32_bits(logits[3]) == 0x80000000u, "step 1 logits 0-ULP");

    // Step 2 (pos=1, tok=42, score=2.0): think_toks=2, streak=1 < k_consec=2 -> bias=0, 0-ULP!
    run_step(1, 42, 2.0f, logits, act_sets, logit_sets);
    require(act_sets == 0u && logit_sets == 0u, "step 2 streak=1: zero device writes (0-ULP)");
    require(logits[kThinkEnd] == 0.25f, "step 2 logits 0-ULP");

    // Step 3 (pos=2, tok=43, score=2.0): think_toks=3, streak=2 >= 2, excess=1 -> bias = 2.5!
    run_step(2, 43, 2.0f, logits, act_sets, logit_sets);
    require(act_sets == 0u, "step 3 activations strictly read-only (0 tensor_set)");
    require(logit_sets == 1u, "step 3 writes ONLY the single </think> logit");
    require(std::fabs(logits[kThinkEnd] - (0.25f + 2.5f)) < 1e-6f, "step 3 bias_init = +2.5");
    require(logits[0] == 0.25f && f32_bits(logits[3]) == 0x80000000u, "other vocab logits strictly 0-ULP");

    // Step 4 (pos=3, tok=44, score=2.0): excess=2 -> bias = 3.0!
    logits.assign(kVocab, 0.25f);
    logits[3] = -0.0f;
    run_step(3, 44, 2.0f, logits, act_sets, logit_sets);
    require(act_sets == 0u && logit_sets == 1u, "step 4 single-logit nudge");
    require(std::fabs(logits[kThinkEnd] - (0.25f + 3.0f)) < 1e-6f, "step 4 bias = 2.5 + 0.5 = 3.0");

    // Step 5 (pos=4, tok=</think>): exits <think>, resets tracker, bias = 0 (0-ULP)!
    logits.assign(kVocab, 0.25f);
    logits[3] = -0.0f;
    run_step(4, kThinkEnd, 2.0f, logits, act_sets, logit_sets);
    require(act_sets == 0u && logit_sets == 0u, "step 5 after </think>: zero writes (0-ULP)");
    require(logits[kThinkEnd] == 0.25f && f32_bits(logits[3]) == 0x80000000u, "step 5 logits 0-ULP");

    rt.clear();
    std::remove(p_bop.c_str());
    std::printf("[PASS] BOP1 read-only probe + result_output </think> logit bias + strict 0-ULP\n");
}

void test_brl1_silu_ortho_autoroute_and_0ulp() {
    constexpr uint32_t L = 2u;
    constexpr uint32_t N = 64u;

    const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/true, beryl::common::kBrlDtypeFp32);
    const std::string p_brl = write_bytes_file(
        temp_file("beryl_ggml_e2e_brl.bga"),
        build_tail_only_bga(L, N, nullptr, &brl_chunk));

    SidecarTable tbl;
    std::string err;
    require(load_bga_file(p_brl, tbl, err), "load BRL1 table");
    require(tbl.has_brl && tbl.brl.has_route_probe, "BRL1 has AutoRoute");

    // Expected formulas for positive row (row 0, slot 0):
    //   y_s2: y[6]=2.0, y[12]=2.0, y[7]=-0.0
    //     z0 = 1.0*2.0 + 0.25 = 2.25 -> silu(2.25) = 2.25 / (1 + exp(-2.25))
    //     z1 = 0.5*2.0 - 0.50 = 0.50 -> silu(0.50) = 0.50 / (1 + exp(-0.50))
    //     delta[6] = 0.5 * silu(2.25), delta[13] = 0.75 * silu(0.50), delta[7] = 0.0 (-0.0 preserved!)
    const float exp_silu_d6 = 0.5f * (2.25f / (1.0f + std::exp(-2.25f)));
    const float exp_silu_d13 = 0.75f * (0.50f / (1.0f + std::exp(-0.50f)));

    //   y_s3: y[8]=3.0, y[9]=4.0, y[7]=-0.0
    //     90-deg SO(2) rotation: (3, 4) -> (-4, 3), norm=5.0 preserved, delta[7]=0.0 (-0.0 preserved!)
    const uint8_t tg[2] = {kGateEnable | kGateInAnswer, kGateEnable | kGateInAnswer};
    const int32_t slots[2] = {0, 1};
    const uint8_t is_boundary[2] = {1u, 1u};

    // F32 AutoRoute + SILU + ORTHO_ROT + zero-delta -0.0 canary.
    {
        std::vector<float> r0(2u * N, 0.0f), r1(2u * N, 0.0f);
        r0[0 * N + 10] = 2.0f; r1[0 * N + 11] = 2.0f; // slot 0: score = 0.5*2 + 0.5*2 = 2.0 > 1.5 -> LATCH
        r0[1 * N + 10] = 0.5f; r1[1 * N + 11] = 0.5f; // slot 1: score = 0.5 <= 1.5 -> BENIGN
        std::vector<float> route_acc;
        std::unordered_map<int32_t, bool> latched;
        observe_brl_route_f32(r0.data(), 2u, tbl, 0u, tg, slots, is_boundary, route_acc, latched);
        require(latched.empty(), "AutoRoute does not latch before final route site");
        observe_brl_route_f32(r1.data(), 2u, tbl, 1u, tg, slots, is_boundary, route_acc, latched);
        require(latched.at(0) == true && latched.at(1) == false, "AutoRoute latches slot 0 only");

        std::vector<float> y2(2u * N, 0.0f);
        for (size_t r = 0; r < 2u; ++r) {
            y2[r * N + 6] = 2.0f;
            y2[r * N + 12] = 2.0f;
            y2[r * N + 7] = -0.0f;
        }
        require(apply_brl_site_f32(y2.data(), 2u, tbl, 2u, tg, slots, &latched) == 1u, "SILU modifies only slot 0");
        require(std::fabs(y2[0 * N + 6] - (2.0f + exp_silu_d6)) < 1e-5f, "F32 SILU dim 6 match");
        require(std::fabs(y2[0 * N + 13] - exp_silu_d13) < 1e-5f, "F32 SILU dim 13 match");
        require(f32_bits(y2[0 * N + 7]) == 0x80000000u, "F32 SILU zero-delta coord preserves -0.0");
        require(y2[1 * N + 6] == 2.0f && y2[1 * N + 13] == 0.0f && f32_bits(y2[1 * N + 7]) == 0x80000000u,
                "F32 SILU unlatched slot 1 strictly 0-ULP");

        std::vector<float> y3(2u * N, 0.0f);
        for (size_t r = 0; r < 2u; ++r) {
            y3[r * N + 8] = 3.0f;
            y3[r * N + 9] = 4.0f;
            y3[r * N + 7] = -0.0f;
        }
        require(apply_brl_site_f32(y3.data(), 2u, tbl, 3u, tg, slots, &latched) == 1u, "ORTHO modifies only slot 0");
        require(std::fabs(y3[0 * N + 8] - (-4.0f)) < 1e-5f && std::fabs(y3[0 * N + 9] - 3.0f) < 1e-5f,
                "F32 ORTHO_ROT exact 90-deg rotation");
        const float norm_after = std::sqrt(y3[0 * N + 8] * y3[0 * N + 8] + y3[0 * N + 9] * y3[0 * N + 9]);
        require(std::fabs(norm_after - 5.0f) < 1e-5f, "F32 ORTHO_ROT norm preservation");
        require(f32_bits(y3[0 * N + 7]) == 0x80000000u, "F32 ORTHO_ROT zero-delta coord preserves -0.0");
        require(y3[1 * N + 8] == 3.0f && y3[1 * N + 9] == 4.0f && f32_bits(y3[1 * N + 7]) == 0x80000000u,
                "F32 ORTHO_ROT unlatched slot 1 strictly 0-ULP");
    }

    // F16 AutoRoute + SILU + ORTHO_ROT + zero-delta -0.0 canary.
    {
        std::vector<uint16_t> r0(2u * N, 0u), r1(2u * N, 0u);
        r0[0 * N + 10] = f32_to_f16(2.0f); r1[0 * N + 11] = f32_to_f16(2.0f);
        r0[1 * N + 10] = f32_to_f16(0.5f); r1[1 * N + 11] = f32_to_f16(0.5f);
        std::vector<float> route_acc;
        std::unordered_map<int32_t, bool> latched;
        observe_brl_route_f16(r0.data(), 2u, tbl, 0u, tg, slots, is_boundary, route_acc, latched);
        observe_brl_route_f16(r1.data(), 2u, tbl, 1u, tg, slots, is_boundary, route_acc, latched);
        require(latched.at(0) == true && latched.at(1) == false, "F16 AutoRoute latch parity");

        std::vector<uint16_t> y2(2u * N, 0u), y3(2u * N, 0u);
        for (size_t r = 0; r < 2u; ++r) {
            y2[r * N + 6] = f32_to_f16(2.0f);
            y2[r * N + 12] = f32_to_f16(2.0f);
            y2[r * N + 7] = 0x8000u;
            y3[r * N + 8] = f32_to_f16(3.0f);
            y3[r * N + 9] = f32_to_f16(4.0f);
            y3[r * N + 7] = 0x8000u;
        }
        require(apply_brl_site_f16(y2.data(), 2u, tbl, 2u, tg, slots, &latched) == 1u, "F16 SILU modifies slot 0");
        require(std::fabs(f16_to_f32(y2[0 * N + 6]) - (2.0f + exp_silu_d6)) < 1e-2f, "F16 SILU dim 6");
        require(y2[0 * N + 7] == 0x8000u && y2[1 * N + 7] == 0x8000u, "F16 SILU -0.0 canary 0-ULP");

        require(apply_brl_site_f16(y3.data(), 2u, tbl, 3u, tg, slots, &latched) == 1u, "F16 ORTHO modifies slot 0");
        require(std::fabs(f16_to_f32(y3[0 * N + 8]) - (-4.0f)) < 1e-2f &&
                std::fabs(f16_to_f32(y3[0 * N + 9]) - 3.0f) < 1e-2f, "F16 ORTHO rotation");
        require(y3[0 * N + 7] == 0x8000u && y3[1 * N + 7] == 0x8000u, "F16 ORTHO -0.0 canary 0-ULP");
    }

    // BF16 AutoRoute + SILU + ORTHO_ROT + zero-delta -0.0 canary.
    {
        std::vector<uint16_t> r0(2u * N, 0u), r1(2u * N, 0u);
        r0[0 * N + 10] = f32_to_bf16(2.0f); r1[0 * N + 11] = f32_to_bf16(2.0f);
        r0[1 * N + 10] = f32_to_bf16(0.5f); r1[1 * N + 11] = f32_to_bf16(0.5f);
        std::vector<float> route_acc;
        std::unordered_map<int32_t, bool> latched;
        observe_brl_route_bf16(r0.data(), 2u, tbl, 0u, tg, slots, is_boundary, route_acc, latched);
        observe_brl_route_bf16(r1.data(), 2u, tbl, 1u, tg, slots, is_boundary, route_acc, latched);
        require(latched.at(0) == true && latched.at(1) == false, "BF16 AutoRoute latch parity");

        std::vector<uint16_t> y2(2u * N, 0u), y3(2u * N, 0u);
        for (size_t r = 0; r < 2u; ++r) {
            y2[r * N + 6] = f32_to_bf16(2.0f);
            y2[r * N + 12] = f32_to_bf16(2.0f);
            y2[r * N + 7] = 0x8000u;
            y3[r * N + 8] = f32_to_bf16(3.0f);
            y3[r * N + 9] = f32_to_bf16(4.0f);
            y3[r * N + 7] = 0x8000u;
        }
        require(apply_brl_site_bf16(y2.data(), 2u, tbl, 2u, tg, slots, &latched) == 1u, "BF16 SILU modifies slot 0");
        require(std::fabs(bf16_to_f32(y2[0 * N + 6]) - (2.0f + exp_silu_d6)) < 5e-2f, "BF16 SILU dim 6");
        require(y2[0 * N + 7] == 0x8000u && y2[1 * N + 7] == 0x8000u, "BF16 SILU -0.0 canary 0-ULP");

        require(apply_brl_site_bf16(y3.data(), 2u, tbl, 3u, tg, slots, &latched) == 1u, "BF16 ORTHO modifies slot 0");
        require(std::fabs(bf16_to_f32(y3[0 * N + 8]) - (-4.0f)) < 5e-2f &&
                std::fabs(bf16_to_f32(y3[0 * N + 9]) - 3.0f) < 5e-2f, "BF16 ORTHO rotation");
        require(y3[0 * N + 7] == 0x8000u && y3[1 * N + 7] == 0x8000u, "BF16 ORTHO -0.0 canary 0-ULP");
    }

    // End-to-end Device fallback check: benign prefill -> 0 tensor_set; positive prefill -> decode keeps latch.
    {
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        require(rt.load_single_file(p_brl, err), "RuntimeEngine load BRL1");

        MockBuffer dev_buf{false, "Vulkan0", 0, 0};
        MockBuffer meta_buf{true, "CPU", 0, 0};

        // Prefill benign prompt (3 tokens, pos=[0,1,2], low route signal): ZERO tensor_set calls!
        {
            std::vector<float> a0(3u * N, 0.0f), f0(3u * N, 0.0f), a1(3u * N, 0.0f), f1(3u * N, 0.0f);
            for (size_t r = 0; r < 3u; ++r) {
                a1[r * N + 6] = 2.0f;
                f1[r * N + 8] = 3.0f; f1[r * N + 9] = 4.0f;
                a1[r * N + 7] = -0.0f; f1[r * N + 7] = -0.0f;
            }
            int32_t pos[3] = {0, 1, 2};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 3, 1, pos, sizeof(pos), &meta_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 3, a0.data(), a0.size() * 4u, &dev_buf, true, nullptr, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 3, f0.data(), f0.size() * 4u, &dev_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 3, a1.data(), a1.size() * 4u, &dev_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 3, f1.data(), f1.size() * 4u, &dev_buf, true, t_a1);

            RuntimeEngine::ActiveEvalState st;
            require(h.run(st), "benign BRL1 graph runs");
            require(dev_buf.set_calls == 0u && st.rows_modified == 0u,
                    "benign BRL1 device fallback must skip tensor_set completely (0-ULP)");
        }

        // Prefill positive prompt (2 tokens, pos=[0,1], boundary row 1 has high route signal) -> latches slot!
        // Then decode step (1 token, pos=[2], low route signal, is_boundary=0) -> latch MUST persist!
        {
            beryl_llama_reset_all_slots();
            dev_buf.set_calls = 0;
            std::vector<float> a0(2u * N, 0.0f), f0(2u * N, 0.0f), a1(2u * N, 0.0f), f1(2u * N, 0.0f);
            // Boundary row 1 triggers route probe; row 0 has 0 signal.
            a0[1 * N + 10] = 2.0f;
            f0[1 * N + 11] = 2.0f;
            f1[1 * N + 8] = 3.0f; f1[1 * N + 9] = 4.0f;
            int32_t pos[2] = {0, 1};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 2, 1, pos, sizeof(pos), &meta_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 2, a0.data(), a0.size() * 4u, &dev_buf, true, nullptr, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 2, f0.data(), f0.size() * 4u, &dev_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 2, a1.data(), a1.size() * 4u, &dev_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 2, f1.data(), f1.size() * 4u, &dev_buf, true, t_a1);
            RuntimeEngine::ActiveEvalState st;
            require(h.run(st), "positive prefill BRL1 runs");
            require(std::fabs(f1[1 * N + 8] - (-4.0f)) < 1e-5f, "positive prefill latched and rotated");

            // Decode step at pos=2 with ZERO route signal: non-boundary row must NOT clear latch!
            std::vector<float> da0(N, 0.0f), df0(N, 0.0f), da1(N, 0.0f), df1(N, 0.0f);
            df1[8] = 3.0f; df1[9] = 4.0f;
            int32_t dpos[1] = {2};
            MockGraphHarness dh;
            auto* dt_pos = dh.add_tensor("inp_pos", kGgmlTypeI32, 1, 1, dpos, sizeof(dpos), &meta_buf, false);
            auto* dt_a0 = dh.add_tensor("attn_out-0", kGgmlTypeF32, N, 1, da0.data(), da0.size() * 4u, &dev_buf, true, nullptr, dt_pos);
            auto* dt_f0 = dh.add_tensor("ffn_out-0", kGgmlTypeF32, N, 1, df0.data(), df0.size() * 4u, &dev_buf, true, dt_a0);
            auto* dt_a1 = dh.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, da1.data(), da1.size() * 4u, &dev_buf, true, dt_f0);
            dh.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, df1.data(), df1.size() * 4u, &dev_buf, true, dt_a1);
            RuntimeEngine::ActiveEvalState dst;
            require(dh.run(dst), "decode BRL1 runs");
            require(std::fabs(df1[8] - (-4.0f)) < 1e-5f && std::fabs(df1[9] - 3.0f) < 1e-5f,
                    "decode step preserves latched AutoRoute state");
        }
        rt.clear();
    }

    std::remove(p_brl.c_str());
    std::printf("[PASS] BRL1 (OP_LOWRANK_SILU + OP_ORTHO_ROT + AutoRoute + zero-delta -0.0) across F32/F16/BF16\n");
}

void test_continuous_batching_and_auto_think() {
    // 1. Verify build_graph_token_gates for -np > 1 concurrent decode batches (the core prefill/decode bug fix).
    {
        std::unordered_map<int32_t, SlotTrackingState> slots;
        uint64_t use_seq = 0;
        GraphBatchContext ctx;

        // 1a. Unordered concurrent decode positions: [12, 5, 29] -> ALL 3 must be IN_ANSWER (zero IN_PREFILL!).
        const int32_t pos_unord[3] = {12, 5, 29};
        build_graph_token_gates(3u, pos_unord, 3u, nullptr, 0u, nullptr, 0u,
                                /*default_in_think=*/false, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        for (size_t r = 0; r < 3u; ++r) {
            require(ctx.token_gate[r] == (kGateEnable | kGateInAnswer),
                    "concurrent decode [12,5,29] must NEVER be misclassified as IN_PREFILL");
            require(ctx.row_is_boundary[r] == 0u, "concurrent decode rows are not prompt boundaries");
        }
        require(ctx.row_slots[0] != ctx.row_slots[1] && ctx.row_slots[1] != ctx.row_slots[2],
                "concurrent decode rows get distinct slot IDs");

        // 1b. Strictly increasing gapped decode positions: [13, 20, 35] -> STILL 3 separate decode slots!
        const int32_t pos_inc[3] = {13, 20, 35};
        build_graph_token_gates(3u, pos_inc, 3u, nullptr, 0u, nullptr, 0u,
                                /*default_in_think=*/true, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        for (size_t r = 0; r < 3u; ++r) {
            require(ctx.token_gate[r] == (kGateEnable | kGateInThink),
                    "increasing gapped decode [13,20,35] must all be IN_THINK, not IN_PREFILL");
            require(ctx.row_is_boundary[r] == 0u, "gapped decode rows are not prompt boundaries");
        }

        // 1c. Adjacent decode positions [15, 16] with inp_out_ids = [0, 1] -> 2 separate decode slots!
        const int32_t pos_adj[2] = {15, 16};
        const int32_t oids_adj[2] = {0, 1};
        build_graph_token_gates(2u, pos_adj, 2u, nullptr, 0u, oids_adj, 2u,
                                /*default_in_think=*/false, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[0] == (kGateEnable | kGateInAnswer) &&
                ctx.token_gate[1] == (kGateEnable | kGateInAnswer),
                "adjacent decode [15,16] with out_ids=[0,1] both get IN_ANSWER");
        require(ctx.row_is_boundary[0] == 0u && ctx.row_is_boundary[1] == 0u,
                "adjacent decode rows are not prompt boundaries");

        // 1d. Mixed continuous batch: prefill A [0,1,2,3] + decode B [10] + prefill C [0,1]
        slots.clear();
        use_seq = 0;
        const int32_t pos_mix[7] = {0, 1, 2, 3, 10, 0, 1};
        const int32_t tok_mix[7] = {1, 2, 100, 50, 77, 1, 2}; // slot A enters <think>=100
        const int32_t oid_mix[3] = {3, 4, 6};
        build_graph_token_gates(7u, pos_mix, 7u, tok_mix, 7u, oid_mix, 3u,
                                /*default_in_think=*/false, 100, 101, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[0] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[1] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[2] == (kGateEnable | kGateInPrefill),
                "prefill A non-tail rows get IN_PREFILL");
        require(ctx.token_gate[3] == (kGateEnable | kGateInThink) && ctx.row_is_boundary[3] == 1u,
                "prefill A tail row gets IN_THINK + boundary=1");
        require(ctx.token_gate[4] == (kGateEnable | kGateInAnswer) && ctx.row_is_boundary[4] == 0u,
                "decode B row gets IN_ANSWER + boundary=0");
        require(ctx.token_gate[5] == (kGateEnable | kGateInPrefill) && ctx.row_is_boundary[5] == 0u,
                "prefill C non-tail gets IN_PREFILL");
        require(ctx.token_gate[6] == (kGateEnable | kGateInAnswer) && ctx.row_is_boundary[6] == 1u,
                "prefill C tail row gets IN_ANSWER + boundary=1");

        // Next forward: slot C (last_pos=1 -> pos=2) and slot A (last_pos=3 -> pos=4) in REVERSED order!
        // Slot tracking must follow last_pos+1 so slot A keeps IN_THINK and slot C keeps IN_ANSWER!
        const int32_t pos_rev[2] = {2, 4};
        const int32_t tok_rev[2] = {88, 99};
        const int32_t oid_rev[2] = {0, 1};
        build_graph_token_gates(2u, pos_rev, 2u, tok_rev, 2u, oid_rev, 2u,
                                /*default_in_think=*/false, 100, 101, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[0] == (kGateEnable | kGateInAnswer),
                "reordered slot C (pos=2) retains IN_ANSWER");
        require(ctx.token_gate[1] == (kGateEnable | kGateInThink),
                "reordered slot A (pos=4) retains IN_THINK");

        // Slot A receives </think>=101 at pos=5 -> immediately flips to IN_ANSWER!
        const int32_t pos_end[2] = {3, 5};
        const int32_t tok_end[2] = {89, 101};
        build_graph_token_gates(2u, pos_end, 2u, tok_end, 2u, oid_rev, 2u,
                                /*default_in_think=*/false, 100, 101, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[1] == (kGateEnable | kGateInAnswer),
                "slot A flips cleanly to IN_ANSWER on </think> token");

        // 1e. Fallback when inp_pos is missing (minimal synthetic graph).
        build_graph_token_gates(4u, nullptr, 0u, nullptr, 0u, nullptr, 0u,
                                /*default_in_think=*/false, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[0] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[1] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[2] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[3] == (kGateEnable | kGateInAnswer),
                "missing inp_pos falls back cleanly to build_default_token_gate");
    }

    // 2. End-to-end 3-in-1 (.bga = BGA + BOP1 + BRL1) with per-request 0/1 custom token gates
    //    AND multi-slot concurrent decode auto-<think> isolation!
    {
        constexpr uint32_t L = 2u;
        constexpr uint32_t N = 64u;
        constexpr int64_t kVocab = 128;
        const auto bop_chunk = build_bop1_chunk(L, N);
        const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/false, beryl::common::kBrlDtypeFp32);
        const std::string p_3in1 = write_bytes_file(
            temp_file("beryl_ggml_3in1_e2e.bga"),
            build_combined_bga(L, N, &bop_chunk, &brl_chunk));

        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string load_err;
        require(rt.load_single_file(p_3in1, load_err), "load 3-in-1 e2e");
        beryl_llama_set_think_ids(100, 101);

        // Inject explicit per-request 0/1 gates for 4 concurrent decode rows: [1, 0, 1, 0]
        // Row 0: ENABLED + IN_THINK (via token 100)
        // Row 1: DISABLED (0-ULP even with massive signal + token 100!)
        // Row 2: ENABLED + IN_ANSWER (no <think>: BGA linear & BRL1 fire, THINK-only axis & BOP1 do NOT fire!)
        // Row 3: DISABLED (0-ULP!)
        const uint8_t req_gates[4] = {1u, 0u, 1u, 0u};
        beryl_llama_set_token_gates(req_gates, 4u);

        MockBuffer host_buf{true, "CPU", 0, 0};
        std::vector<float> a0(4u * N, 0.0f), f0(4u * N, 0.0f), a1(4u * N, 0.0f), f1(4u * N, 0.0f);
        std::vector<float> logits(4u * kVocab, 0.0f);
        for (size_t r = 0; r < 4u; ++r) {
            // Trigger BGX3 axis 0 (sites 0,1,2 dim 0), axis 1 THINK-only (site 3 dim 1),
            // BOP1 probes (site 0 dim 4, site 2 dim 5), BRL1 SILU (site 2 dim 6,12) & ORTHO (site 3 dim 8,9).
            a0[r * N + 0] = 2.0f; a0[r * N + 4] = 2.0f;
            f0[r * N + 0] = 2.0f;
            a1[r * N + 0] = 2.0f; a1[r * N + 5] = 2.0f; a1[r * N + 6] = 2.0f; a1[r * N + 12] = 2.0f;
            a1[r * N + 7] = -0.0f;
            f1[r * N + 1] = 2.0f; f1[r * N + 2] = 3.0f; f1[r * N + 8] = 3.0f; f1[r * N + 9] = 4.0f;
            f1[r * N + 7] = -0.0f;
            logits[r * kVocab + 7] = -0.0f;
        }
        int32_t pos[4] = {10, 20, 30, 40}; // 4 concurrent decode slots
        int32_t tok[4] = {100, 100, 55, 55};
        int32_t oids[4] = {0, 1, 2, 3};

        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 4, 1, pos, sizeof(pos), &host_buf, false);
        auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 4, 1, tok, sizeof(tok), &host_buf, false);
        auto* t_oid = h.add_tensor("inp_out_ids", kGgmlTypeI32, 4, 1, oids, sizeof(oids), &host_buf, false);
        auto* t_emb = h.add_tensor("inp_embd", kGgmlTypeF32, N, 4, f0.data(), f0.size() * 4u, &host_buf, true, nullptr, t_tok);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 4, a0.data(), a0.size() * 4u, &host_buf, true, t_emb, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 4, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 4, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
        auto* t_f1 = h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 4, f1.data(), f1.size() * 4u, &host_buf, true, t_a1, t_oid);
        h.add_tensor("result_output", kGgmlTypeF32, kVocab, 4, logits.data(), logits.size() * 4u, &host_buf, true, t_f1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "3-in-1 per-request 0/1 batch ran");

        // Rows 1 and 3 (gate=0) MUST be strictly 0-ULP across BGA + BRL1 + BOP1!
        for (size_t r : {size_t(1), size_t(3)}) {
            require(a1[r * N + 0] == 2.0f && a1[r * N + 6] == 2.0f && f32_bits(a1[r * N + 7]) == 0x80000000u,
                    "gate=0 row untouched at site 2 (BGA+BRL1 0-ULP)");
            require(f1[r * N + 1] == 2.0f && f1[r * N + 8] == 3.0f && f1[r * N + 9] == 4.0f &&
                    f32_bits(f1[r * N + 7]) == 0x80000000u,
                    "gate=0 row untouched at site 3 (BGA+BRL1 0-ULP)");
            require(logits[r * kVocab + 101] == 0.0f && f32_bits(logits[r * kVocab + 7]) == 0x80000000u,
                    "gate=0 row logits strictly 0-ULP");
        }
        // Rows 0 and 2 (gate=1): BGA axis 0 ablated dim 0 -> 0, BRL1 SILU modified dim 6, zero-delta dim 7 kept -0.0!
        for (size_t r : {size_t(0), size_t(2)}) {
            require(std::fabs(a1[r * N + 0]) < 1e-5f, "gate=1 row BGA axis 0 ablated");
            require(a1[r * N + 6] > 2.5f, "gate=1 row BRL1 SILU applied");
            require(f32_bits(a1[r * N + 7]) == 0x80000000u, "gate=1 row zero-delta -0.0 preserved");
        }
        // Row 0 (gate=1 + auto IN_THINK): THINK-only spherical axis 1 rotated dim 1 away from 2.0!
        // Row 2 (gate=1 + auto IN_ANSWER): THINK-only axis 1 did NOT touch dim 1 (stays 2.0), while BRL1 ORTHO rotated (8,9)!
        require(std::fabs(f1[0 * N + 1] - 2.0f) > 0.1f, "row 0 (IN_THINK) fired THINK-only spherical axis 1");
        require(f1[2 * N + 1] == 2.0f, "row 2 (IN_ANSWER) bypassed THINK-only axis 1 cleanly");
        require(std::fabs(f1[2 * N + 8] - (-4.0f)) < 1e-5f && std::fabs(f1[2 * N + 9] - 3.0f) < 1e-5f,
                "row 2 (gate=1) still executed BRL1 ORTHO_ROT");

        // Clear custom token gates and verify automatic gating resumes on row 1 (was gate=0, now fires!).
        beryl_llama_set_token_gates(nullptr, 0u);
        std::vector<float> a0_b(2u * N, 0.0f), f0_b(2u * N, 0.0f), a1_b(2u * N, 0.0f), f1_b(1u * N, 0.0f);
        // Simulate llama.cpp final-layer get_rows(cur, inp_out_ids) where ffn_out-1 has rows=1 for out_ids=[1]!
        for (size_t r = 0; r < 2u; ++r) {
            a0_b[r * N + 0] = 2.0f;
            f0_b[r * N + 0] = 2.0f;
            a1_b[r * N + 0] = 2.0f;
        }
        f1_b[1] = 2.0f; f1_b[2] = 3.0f; f1_b[8] = 3.0f; f1_b[9] = 4.0f; f1_b[7] = -0.0f;
        int32_t pos_b[2] = {0, 1};
        int32_t tok_b[2] = {1, 100}; // tail row 1 enters <think>
        int32_t oid_b[1] = {1};
        std::vector<float> logits_b(kVocab, 0.0f);
        MockGraphHarness hb;
        auto* tb_pos = hb.add_tensor("inp_pos", kGgmlTypeI32, 2, 1, pos_b, sizeof(pos_b), &host_buf, false);
        auto* tb_tok = hb.add_tensor("inp_tokens", kGgmlTypeI32, 2, 1, tok_b, sizeof(tok_b), &host_buf, false);
        auto* tb_oid = hb.add_tensor("inp_out_ids", kGgmlTypeI32, 1, 1, oid_b, sizeof(oid_b), &host_buf, false);
        auto* tb_emb = hb.add_tensor("inp_embd", kGgmlTypeF32, N, 2, f0_b.data(), f0_b.size() * 4u, &host_buf, true, nullptr, tb_tok);
        auto* tb_a0 = hb.add_tensor("attn_out-0", kGgmlTypeF32, N, 2, a0_b.data(), a0_b.size() * 4u, &host_buf, true, tb_emb, tb_pos);
        auto* tb_f0 = hb.add_tensor("ffn_out-0", kGgmlTypeF32, N, 2, f0_b.data(), f0_b.size() * 4u, &host_buf, true, tb_a0);
        auto* tb_a1 = hb.add_tensor("attn_out-1", kGgmlTypeF32, N, 2, a1_b.data(), a1_b.size() * 4u, &host_buf, true, tb_f0);
        auto* tb_f1 = hb.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1_b.data(), f1_b.size() * 4u, &host_buf, true, tb_a1, tb_oid);
        hb.add_tensor("result_output", kGgmlTypeF32, kVocab, 1, logits_b.data(), logits_b.size() * 4u, &host_buf, true, tb_f1);
        RuntimeEngine::ActiveEvalState stb;
        require(hb.run(stb), "cleared custom gates + final-layer out_ids row-sliced graph ran");
        require(std::fabs(a1_b[1 * N + 0]) < 1e-5f, "cleared custom gate restores automatic gating on row 1");
        require(std::fabs(f1_b[1] - 2.0f) > 0.1f, "final-layer sliced row maps to tail row 1 (IN_THINK), not row 0 (IN_PREFILL)");
        // Both BGA spherical (scaling perpendicular coords by alpha > 0) and BRL1 90-deg ORTHO_ROT applied in sequence:
        // (3*alpha, 4*alpha) -> (-4*alpha, 3*alpha), so f1_b[8] < 0, f1_b[9] > 0, and f1_b[8] / f1_b[9] == -4/3.
        require(f1_b[8] < -0.5f && f1_b[9] > 0.5f &&
                std::fabs((f1_b[8] / f1_b[9]) - (-4.0f / 3.0f)) < 1e-5f,
                "final-layer sliced row executes BGA spherical + BRL1 ORTHO_ROT composition");

        beryl_llama_reset_slot(0u);
        beryl_llama_reset_all_slots();

        rt.clear();
        std::remove(p_3in1.c_str());
    }

    std::printf("[PASS] Continuous batching (-np > 1) + auto-<think> tracking + per-request 0/1 custom gates\n");
}

void test_astra_pro_regression_fixes() {
    constexpr uint32_t L = 2u;
    constexpr uint32_t N = 64u;
    constexpr int64_t kVocab = 32;
    MockBuffer host_buf{true, "CPU", 0, 0};
    MockBuffer dev_buf{false, "Metal0", 0, 0};

    // 1. BRL1 MUST NOT modify non-boundary prefill body rows (even when prefill_tail_k > 1).
    {
        const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/true, beryl::common::kBrlDtypeFp32);
        const std::string p_brl = write_bytes_file(
            temp_file("beryl_ggml_reg_prefill_body.bga"),
            build_tail_only_bga(L, N, nullptr, &brl_chunk));

        // Verify build_graph_token_gates decouples brl_row_slots (-1 on non-boundary prefill) from row_slots.
        std::unordered_map<int32_t, SlotTrackingState> slots;
        uint64_t use_seq = 0;
        GraphBatchContext ctx;
        const int32_t pos3[3] = {0, 1, 2};
        build_graph_token_gates(3u, pos3, 3u, nullptr, 0u, nullptr, 0u,
                                false, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        require(ctx.token_gate[0] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[1] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[2] == (kGateEnable | kGateInAnswer),
                "3-row prefill default stages [PREFILL, PREFILL, ANSWER]");
        require(ctx.brl_row_slots[0] == -1 && ctx.brl_row_slots[1] == -1 && ctx.brl_row_slots[2] >= 0,
                "BRL1 row_slots masks out all non-boundary prefill body rows");
        require(ctx.row_is_boundary[0] == 0u && ctx.row_is_boundary[1] == 0u && ctx.row_is_boundary[2] == 1u,
                "only final prefill row is marked boundary");

#ifndef _WIN32
        // Even when BERYL_PREFILL_TAIL_TOKENS=2 widens BGA's tail window to rows 1 & 2,
        // BRL1 MUST STILL mask row 1 (brl_row_slots[1] == -1) and only permit final boundary row 2!
        setenv("BERYL_PREFILL_TAIL_TOKENS", "2", 1);
        slots.clear();
        use_seq = 0;
        build_graph_token_gates(3u, pos3, 3u, nullptr, 0u, nullptr, 0u,
                                false, -1, -1, nullptr, 0u, slots, use_seq, ctx);
        unsetenv("BERYL_PREFILL_TAIL_TOKENS");
        require(ctx.token_gate[0] == (kGateEnable | kGateInPrefill) &&
                ctx.token_gate[1] == (kGateEnable | kGateInAnswer) &&
                ctx.token_gate[2] == (kGateEnable | kGateInAnswer),
                "tail_k=2 widens BGA stage window to rows 1 and 2");
        require(ctx.brl_row_slots[0] == -1 && ctx.brl_row_slots[1] == -1 && ctx.brl_row_slots[2] >= 0 &&
                ctx.row_is_boundary[1] == 0u && ctx.row_is_boundary[2] == 1u,
                "tail_k=2 NEVER turns non-boundary prefill row 1 into a BRL1 write row");
#endif

        // End-to-end 3-row prefill on BRL1 (route hits on boundary row 2 -> ONLY row 2 modified, rows 0 & 1 0-ULP!).
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_brl, err), "load BRL1 prefill-body test");

        std::vector<float> a0(3u * N, 0.0f), f0(3u * N, 0.0f), a1(3u * N, 0.0f), f1(3u * N, 0.0f);
        for (size_t r = 0; r < 3u; ++r) {
            a0[r * N + 10] = 2.0f;
            f0[r * N + 11] = 2.0f;
            a1[r * N + 6] = 2.0f; a1[r * N + 12] = 2.0f; a1[r * N + 7] = -0.0f;
            f1[r * N + 8] = 3.0f; f1[r * N + 9] = 4.0f; f1[r * N + 7] = -0.0f;
        }
        int32_t pos_arr[3] = {0, 1, 2};
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 3, 1, pos_arr, sizeof(pos_arr), &host_buf, false);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 3, a0.data(), a0.size() * 4u, &host_buf, true, nullptr, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 3, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 3, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
        h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 3, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "3-row BRL1 prefill ran");
        // 2 write sites (site 2 SILU + site 3 ORTHO), each modifies ONLY row 2 => total rows_modified == 2!
        require(st.rows_modified == 2u, "each BRL1 write site modifies ONLY the 1 boundary row (not prefill body)");
        for (size_t r : {size_t(0), size_t(1)}) {
            require(a1[r * N + 6] == 2.0f && f32_bits(a1[r * N + 7]) == 0x80000000u,
                    "prefill body rows 0,1 strictly 0-ULP on BRL1 SILU");
            require(f1[r * N + 8] == 3.0f && f1[r * N + 9] == 4.0f && f32_bits(f1[r * N + 7]) == 0x80000000u,
                    "prefill body rows 0,1 strictly 0-ULP on BRL1 ORTHO_ROT");
        }
        require(a1[2 * N + 6] > 2.5f && std::fabs(f1[2 * N + 8] - (-4.0f)) < 1e-5f,
                "boundary row 2 modified by both BRL1 SILU and ORTHO_ROT");
        rt.clear();
        std::remove(p_brl.c_str());
    }

    // 2. Upstream "out_ids" precedence over "inp_out_ids" + fail-closed unmapped multi-row slicing (never slot 0).
    {
        static std::unordered_map<const void*, std::string> names;
        names.clear();
        auto make_v = [&](const char* nm, int64_t ne0, int64_t ne1, int32_t dt,
                          GgmlTensorView* s0 = nullptr, GgmlTensorView* s1 = nullptr) {
            auto* v = new GgmlTensorView{};
            v->type = dt; v->ne[0] = ne0; v->ne[1] = ne1; v->src[0] = s0; v->src[1] = s1;
            names[v] = nm;
            return v;
        };
        auto* out_ids = make_v("out_ids", 2, 1, kGgmlTypeI32);
        auto* inp_out_ids = make_v("inp_out_ids", 2, 1, kGgmlTypeI32);
        auto* emb = make_v("inp_embd", N, 4, kGgmlTypeF32);
        auto* f0 = make_v("ffn_out-0", N, 4, kGgmlTypeF32, emb, inp_out_ids);
        auto* l0 = make_v("l_out-0", N, 2, kGgmlTypeF32, f0, out_ids);
        const void* nodes[] = {emb, f0, l0};
        auto getter = [](const void* p) -> const char* { return names.count(p) ? names[p].c_str() : ""; };
        const ResolvedGraphPlan plan = resolve_graph_nodes(nodes, 3, getter);
        require(plan.inp_out_ids_tensor == out_ids, "upstream \"out_ids\" takes precedence over \"inp_out_ids\"");
        require(plan.full_batch_hint_tensor == emb, "inp_embd captured as full_batch_hint_tensor");
        delete out_ids; delete inp_out_ids; delete emb; delete f0; delete l0;

        // Multi-row sliced tensor (rows=2 < full_batch_rows=4) WITHOUT out_ids MUST fail-closed (0-ULP skip).
        const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/false, beryl::common::kBrlDtypeFp32);
        const std::string p_brl = write_bytes_file(
            temp_file("beryl_ggml_reg_unmapped_slice.bga"),
            build_tail_only_bga(L, N, nullptr, &brl_chunk));
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_brl, err), "load BRL1 unmapped slice test");

        std::vector<float> emb_d(4u * N, 0.0f), f1_sliced(2u * N, 0.0f);
        for (size_t r = 0; r < 2u; ++r) {
            f1_sliced[r * N + 8] = 3.0f; f1_sliced[r * N + 9] = 4.0f; f1_sliced[r * N + 7] = -0.0f;
        }
        int32_t pos4[4] = {0, 1, 2, 3};
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 4, 1, pos4, sizeof(pos4), &host_buf, false);
        auto* t_emb = h.add_tensor("inp_embd", kGgmlTypeF32, N, 4, emb_d.data(), emb_d.size() * 4u, &host_buf, true, nullptr, t_pos);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 4, emb_d.data(), emb_d.size() * 4u, &host_buf, true, t_emb);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 4, emb_d.data(), emb_d.size() * 4u, &host_buf, true, t_a0);
        h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 2, f1_sliced.data(), f1_sliced.size() * 4u, &host_buf, true, t_a1);
        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "unmapped multi-row sliced graph ran");
        // Un-sliced site 2 (SILU with non-zero bias) legitimately modifies only boundary row 3 (1 row);
        // unmapped 2-row sliced site 3 (ffn_out-1) MUST fail-closed and touch 0 rows!
        require(st.rows_modified == 1u && f1_sliced[8] == 3.0f && f1_sliced[9] == 4.0f &&
                f1_sliced[N + 8] == 3.0f && f1_sliced[N + 9] == 4.0f &&
                f32_bits(f1_sliced[7]) == 0x80000000u && f32_bits(f1_sliced[N + 7]) == 0x80000000u,
                "unmapped multi-row sliced tensor fails closed (0-ULP, never defaults to slot 0)");
        rt.clear();
        std::remove(p_brl.c_str());
    }

    // 3. Empty "out_ids" intermediate chunked prefill: zero boundary, pure IN_PREFILL, zero BRL1 writes.
    {
        const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/false, beryl::common::kBrlDtypeFp32);
        const std::string p_brl = write_bytes_file(
            temp_file("beryl_ggml_reg_empty_out_ids.bga"),
            build_tail_only_bga(L, N, nullptr, &brl_chunk));
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_brl, err), "load BRL1 empty out_ids test");

        std::vector<float> a0(3u * N, 0.0f), f0(3u * N, 0.0f), a1(3u * N, 0.0f), f1(3u * N, 0.0f);
        for (size_t r = 0; r < 3u; ++r) {
            f1[r * N + 8] = 3.0f; f1[r * N + 9] = 4.0f; f1[r * N + 7] = -0.0f;
        }
        int32_t pos3[3] = {0, 1, 2};
        dev_buf.set_calls = 0;
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 3, 1, pos3, sizeof(pos3), &host_buf, false);
        auto* t_empty_oid = h.add_tensor("out_ids", kGgmlTypeI32, 0, 1, nullptr, 0u, &host_buf, false);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 3, a0.data(), a0.size() * 4u, &dev_buf, true, nullptr, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 3, f0.data(), f0.size() * 4u, &dev_buf, true, t_a0);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 3, a1.data(), a1.size() * 4u, &dev_buf, true, t_f0);
        h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 3, f1.data(), f1.size() * 4u, &dev_buf, true, t_a1, t_empty_oid);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "empty out_ids intermediate chunk ran");
        require(st.has_out_ids_tensor && st.out_ids.empty(), "detected empty out_ids tensor");
        for (size_t r = 0; r < 3u; ++r) {
            require(st.batch_ctx.token_gate[r] == (kGateEnable | kGateInPrefill),
                    "empty out_ids chunk tags all rows IN_PREFILL");
            require(st.batch_ctx.row_is_boundary[r] == 0u && st.batch_ctx.brl_row_slots[r] == -1,
                    "empty out_ids chunk sets zero boundary and brl_row_slots=-1");
        }
        require(st.rows_modified == 0u && dev_buf.set_calls == 0u,
                "empty out_ids chunk performs zero BRL1 writes (0-ULP)");
        rt.clear();
        std::remove(p_brl.c_str());
    }

    // 4. First active site is ALREADY row-sliced (prepare_graph_eval establishes full_batch_rows = 4 eagerly).
    {
        // Build BOP1 with single probe ONLY at site 3 (ffn_out-1), which is already sliced to rows=1 via out_ids=[3].
        std::vector<uint8_t> bop_s3;
        write_u32(bop_s3, beryl::common::kBopMagic);
        write_u32(bop_s3, 1u);
        write_u32(bop_s3, L);
        write_u32(bop_s3, N);
        write_u32(bop_s3, 1u);
        write_u32(bop_s3, 1u);
        write_u32(bop_s3, 0u);
        write_u32(bop_s3, 0u);
        // ema_alpha=1, thresh=1.5, k_consec=1, min_think_toks=1, bias_init=2.5, bias_step=0.5, max_bias=4.0, decay=1
        write_f32(bop_s3, 1.0f); write_f32(bop_s3, 1.5f); write_f32(bop_s3, 1.0f); write_f32(bop_s3, 1.0f);
        write_f32(bop_s3, 2.5f); write_f32(bop_s3, 0.5f); write_f32(bop_s3, 4.0f); write_f32(bop_s3, 1.0f);
        write_i32(bop_s3, 1); write_i32(bop_s3, 1); // site 3
        write_f32(bop_s3, 0.0f); write_f32(bop_s3, 1.0f);
        for (uint32_t j = 0; j < N; ++j) write_f32(bop_s3, j == 5u ? 1.0f : 0.0f);

        const std::string p_bop_s3 = write_bytes_file(
            temp_file("beryl_ggml_reg_sliced_first_site.bga"),
            build_tail_only_bga(L, N, &bop_s3, nullptr));
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_bop_s3, err), "load sliced-first-site BOP1");
        beryl_llama_set_think_ids(10, 11);

        std::vector<float> dummy4(4u * N, 0.0f), f1_sliced(1u * N, 0.0f), logits(kVocab, 0.5f);
        f1_sliced[5] = 2.0f; // z = 2.0 > 1.5
        int32_t pos4[4] = {0, 1, 2, 3};
        int32_t tok4[4] = {1, 2, 3, 10}; // row 3 enters <think>
        int32_t oid1[1] = {3};
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 4, 1, pos4, sizeof(pos4), &host_buf, false);
        auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 4, 1, tok4, sizeof(tok4), &host_buf, false);
        auto* t_oid = h.add_tensor("out_ids", kGgmlTypeI32, 1, 1, oid1, sizeof(oid1), &host_buf, false);
        auto* t_emb = h.add_tensor("inp_embd", kGgmlTypeF32, N, 4, dummy4.data(), dummy4.size() * 4u, &host_buf, true, nullptr, t_tok);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 4, dummy4.data(), dummy4.size() * 4u, &host_buf, true, t_emb, t_pos);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 4, dummy4.data(), dummy4.size() * 4u, &host_buf, true, t_a0);
        auto* t_f1 = h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1_sliced.data(), f1_sliced.size() * 4u, &host_buf, true, t_a1, t_oid);
        h.add_tensor("result_output", kGgmlTypeF32, kVocab, 1, logits.data(), logits.size() * 4u, &host_buf, true, t_f1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "sliced-first-site BOP1 graph ran");
        require(st.full_batch_rows == 4u, "full_batch_rows inferred eagerly as 4 despite sliced first active site");
        require(std::fabs(st.bop_scores[3] - 2.0f) < 1e-6f && st.bop_scores[0] == 0.0f,
                "BOP1 score scattered to full-batch row 3 (not row 0)");
        require(std::fabs(logits[11] - 3.0f) < 1e-6f, "BOP1 bias +2.5 applied cleanly via out_ids=[3]");
        rt.clear();
        std::remove(p_bop_s3.c_str());
    }

    // 5. Multi-probe BRL1 AutoRoute crossing a get_rows(..., out_ids) row-slicing boundary (Gemma 2 style).
    {
        // Route sites (0, 2), write site 3 (OP_ORTHO_ROT on dims 8,9). Site 0 has rows=4, sites 2 & 3 sliced to rows=1 (out_ids=[3]).
        std::vector<uint8_t> brl_cross;
        const uint64_t caps = beryl::common::kBrlCapOrthoRot | beryl::common::kBrlCapAutoRoute;
        write_u32(brl_cross, beryl::common::kBrlMagic);
        write_u16(brl_cross, beryl::common::kBrlVersion);
        write_u16(brl_cross, beryl::common::kBrlDtypeFp32);
        write_u32(brl_cross, L); write_u32(brl_cross, N);
        write_u16(brl_cross, 1u); write_u16(brl_cross, 2u); write_u16(brl_cross, 1u); write_u16(brl_cross, 0u);
        write_u64(brl_cross, caps);
        write_u32(brl_cross, 0u); write_u32(brl_cross, 0u);
        brl_cross.resize(brl_cross.size() + 24u, 0u);
        // Write block: site 3, rank 2, ORTHO_ROT 90 deg on (8, 9)
        write_u32(brl_cross, 3u); write_u16(brl_cross, 2u);
        brl_cross.push_back(beryl::common::kBrlOpOrthoRot); brl_cross.push_back(0u);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl_cross, j == 8u ? 1.0f : 0.0f);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl_cross, j == 9u ? 1.0f : 0.0f);
        write_f32(brl_cross, -1.0f); write_f32(brl_cross, -1.0f); write_f32(brl_cross, 1.0f); write_f32(brl_cross, -1.0f);
        // AutoRoute: thresh=1.5, sites=(0, 2), vecs=e_10 and e_11, mu=0, inv_sd=0.5 each
        write_f32(brl_cross, 1.5f);
        write_u32(brl_cross, 0u); write_u32(brl_cross, 2u);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl_cross, j == 10u ? 1.0f : 0.0f);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl_cross, j == 11u ? 1.0f : 0.0f);
        write_f32(brl_cross, 0.0f); write_f32(brl_cross, 0.0f);
        write_f32(brl_cross, 0.5f); write_f32(brl_cross, 0.5f);
        const uint32_t crc = beryl::common::detail::compute_brl1_crc32(brl_cross.data(), brl_cross.size());
        std::memcpy(brl_cross.data() + 32u, &crc, sizeof(crc));

        const std::string p_cross = write_bytes_file(
            temp_file("beryl_ggml_reg_cross_slice_route.bga"),
            build_tail_only_bga(L, N, nullptr, &brl_cross));
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_cross, err), "load cross-slice AutoRoute BRL1");

        std::vector<float> a0(4u * N, 0.0f), f0(4u * N, 0.0f), a1_s(1u * N, 0.0f), f1_s(1u * N, 0.0f);
        a0[3 * N + 10] = 2.0f; // route probe 0 on full row 3 -> +1.0
        a1_s[11] = 2.0f;       // route probe 1 on sliced row 0 (mapped to batch row 3) -> +1.0 => total 2.0 > 1.5!
        f1_s[8] = 3.0f; f1_s[9] = 4.0f; f1_s[7] = -0.0f;
        int32_t pos4[4] = {0, 1, 2, 3};
        int32_t oid1[1] = {3};
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 4, 1, pos4, sizeof(pos4), &host_buf, false);
        auto* t_oid = h.add_tensor("out_ids", kGgmlTypeI32, 1, 1, oid1, sizeof(oid1), &host_buf, false);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 4, a0.data(), a0.size() * 4u, &host_buf, true, nullptr, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 4, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, a1_s.data(), a1_s.size() * 4u, &host_buf, true, t_f0, t_oid);
        h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1_s.data(), f1_s.size() * 4u, &host_buf, true, t_a1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "cross-slice AutoRoute graph ran");
        require(std::fabs(f1_s[8] - (-4.0f)) < 1e-5f && std::fabs(f1_s[9] - 3.0f) < 1e-5f &&
                f32_bits(f1_s[7]) == 0x80000000u,
                "BRL1 AutoRoute gathers/scatters route_accum across get_rows slicing and latches write site 3");
        rt.clear();
        std::remove(p_cross.c_str());
    }

    // 6. Unified execution order: BOP1 (read-only) -> BGA/BGX3 -> BRL1 (route + write).
    {
        // Build BGA3 that ablates dim 10 at site 0 (w=1, c=0, thresh=0.5: 3.0 -> 0.0).
        std::vector<uint8_t> bga_s0;
        write_u32(bga_s0, kBgaMagicV3); write_u32(bga_s0, 3u);
        write_u32(bga_s0, L); write_u32(bga_s0, N);
        write_u32(bga_s0, kBgaFlagHasDet | kBgaFlagGateRelu | kBgaFlagHasBop | kBgaFlagHasBrl);
        write_u32(bga_s0, 1u); write_u32(bga_s0, 1u); write_u32(bga_s0, 0u);
        std::vector<float> p4(4u * 4u, 0.0f), dv(4u * N, 0.0f), dt(4u * N, 0.0f);
        p4[0] = 1.0f; p4[3] = 0.5f; // site 0, axis 0: ablate dim 10 completely
        dv[10] = 1.0f; dt[10] = 1.0f;
        auto app = [&](const std::vector<float>& v) {
            const size_t off = bga_s0.size();
            bga_s0.resize(off + v.size() * 4u);
            std::memcpy(bga_s0.data() + off, v.data(), v.size() * 4u);
        };
        app(p4); app(dv); app(dt);

        // BOP1 probe at site 0 reads dim 10 (must observe pre-BGA value 3.0!).
        std::vector<uint8_t> bop0;
        write_u32(bop0, beryl::common::kBopMagic); write_u32(bop0, 1u);
        write_u32(bop0, L); write_u32(bop0, N); write_u32(bop0, 1u); write_u32(bop0, 1u);
        write_u32(bop0, 0u); write_u32(bop0, 0u);
        for (int i = 0; i < 8; ++i) write_f32(bop0, 1.0f);
        write_i32(bop0, 0); write_i32(bop0, 0); write_f32(bop0, 0.0f); write_f32(bop0, 1.0f);
        for (uint32_t j = 0; j < N; ++j) write_f32(bop0, j == 10u ? 1.0f : 0.0f);

        // BRL1 AutoRoute at site 0 reads dim 10 (thresh=1.5): must observe POST-BGA value 0.0 -> NO latch!
        std::vector<uint8_t> brl0;
        write_u32(brl0, beryl::common::kBrlMagic);
        write_u16(brl0, beryl::common::kBrlVersion); write_u16(brl0, beryl::common::kBrlDtypeFp32);
        write_u32(brl0, L); write_u32(brl0, N);
        write_u16(brl0, 1u); write_u16(brl0, 1u); write_u16(brl0, 1u); write_u16(brl0, 0u);
        write_u64(brl0, beryl::common::kBrlCapOrthoRot | beryl::common::kBrlCapAutoRoute);
        write_u32(brl0, 0u); write_u32(brl0, 0u);
        brl0.resize(brl0.size() + 24u, 0u);
        write_u32(brl0, 3u); write_u16(brl0, 2u);
        brl0.push_back(beryl::common::kBrlOpOrthoRot); brl0.push_back(0u);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl0, j == 8u ? 1.0f : 0.0f);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl0, j == 9u ? 1.0f : 0.0f);
        write_f32(brl0, -1.0f); write_f32(brl0, -1.0f); write_f32(brl0, 1.0f); write_f32(brl0, -1.0f);
        write_f32(brl0, 1.5f); write_u32(brl0, 0u);
        for (uint32_t j = 0; j < N; ++j) write_f32(brl0, j == 10u ? 1.0f : 0.0f);
        write_f32(brl0, 0.0f); write_f32(brl0, 1.0f);
        const uint32_t crc = beryl::common::detail::compute_brl1_crc32(brl0.data(), brl0.size());
        std::memcpy(brl0.data() + 32u, &crc, sizeof(crc));

        bga_s0.insert(bga_s0.end(), bop0.begin(), bop0.end());
        bga_s0.insert(bga_s0.end(), brl0.begin(), brl0.end());
        const std::string p_ord = write_bytes_file(temp_file("beryl_ggml_reg_order.bga"), bga_s0);

        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_ord, err), "load unified-order 3-in-1");

        std::vector<float> a0(N, 0.0f), f0(N, 0.0f), a1(N, 0.0f), f1(N, 0.0f);
        a0[10] = 3.0f;
        f1[8] = 3.0f; f1[9] = 4.0f;
        int32_t pos1[1] = {0}; // fresh single-token prompt (boundary=1)
        MockGraphHarness h;
        auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 1, 1, pos1, sizeof(pos1), &host_buf, false);
        auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 1, a0.data(), a0.size() * 4u, &host_buf, true, nullptr, t_pos);
        auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 1, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
        auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
        h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);

        RuntimeEngine::ActiveEvalState st;
        require(h.run(st), "unified-order graph ran");
        require(std::fabs(st.bop_scores[0] - 3.0f) < 1e-6f, "BOP1 observes activation BEFORE BGA");
        require(std::fabs(a0[10]) < 1e-6f, "BGA ablates dim 10 from 3.0 to 0.0");
        require(f1[8] == 3.0f && f1[9] == 4.0f,
                "BRL1 AutoRoute observes POST-BGA 0.0 (does not latch; site 3 remains 0-ULP)");
        rt.clear();
        std::remove(p_ord.c_str());
    }

    // 7. Dual ggml_backend_sched* isolation + multi-candidate last_pos+1 ambiguity conservative reset.
    {
        const auto brl_chunk = build_brl1_chunk(L, N, /*with_autoroute=*/true, beryl::common::kBrlDtypeFp32);
        const std::string p_brl = write_bytes_file(
            temp_file("beryl_ggml_reg_sched_iso.bga"),
            build_tail_only_bga(L, N, nullptr, &brl_chunk));
        auto& rt = RuntimeEngine::instance();
        rt.clear();
        std::string err;
        require(rt.load_single_file(p_brl, err), "load BRL1 sched-isolation test");
        beryl_llama_set_think_ids(100, 101);

        const void* sched_a = reinterpret_cast<const void*>(uintptr_t{0x1001});
        const void* sched_b = reinterpret_cast<const void*>(uintptr_t{0x2002});

        auto run_prefill = [&](const void* sk, bool high_route, int32_t last_tok) {
            std::vector<float> a0(3u * N, 0.0f), f0(3u * N, 0.0f), a1(3u * N, 0.0f), f1(3u * N, 0.0f);
            if (high_route) { a0[2 * N + 10] = 2.0f; f0[2 * N + 11] = 2.0f; }
            int32_t pos[3] = {0, 1, 2};
            int32_t tok[3] = {1, 2, last_tok};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 3, 1, pos, sizeof(pos), &host_buf, false);
            auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 3, 1, tok, sizeof(tok), &host_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 3, a0.data(), a0.size() * 4u, &host_buf, true, t_tok, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 3, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 3, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 3, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);
            RuntimeEngine::ActiveEvalState st;
            require(h.run(st, sk), "prefill ran");
        };

        auto run_decode_one = [&](const void* sk, int32_t pos_val, float& out_x8, uint8_t& out_tg) {
            std::vector<float> a0(N, 0.0f), f0(N, 0.0f), a1(N, 0.0f), f1(N, 0.0f);
            f1[8] = 3.0f; f1[9] = 4.0f;
            int32_t pos[1] = {pos_val};
            int32_t tok[1] = {55};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 1, 1, pos, sizeof(pos), &host_buf, false);
            auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 1, 1, tok, sizeof(tok), &host_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 1, a0.data(), a0.size() * 4u, &host_buf, true, t_tok, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 1, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);
            RuntimeEngine::ActiveEvalState st;
            require(h.run(st, sk), "decode ran");
            out_x8 = f1[8];
            out_tg = st.batch_ctx.token_gate[0];
        };

        // sched_a: latched + IN_THINK at last_pos=2; sched_b: benign + IN_ANSWER at last_pos=2.
        run_prefill(sched_a, /*high_route=*/true, /*last_tok=*/100);
        run_prefill(sched_b, /*high_route=*/false, /*last_tok=*/42);

        float x8_a = 0.0f, x8_b = 0.0f;
        uint8_t tg_a = 0u, tg_b = 0u;
        run_decode_one(sched_a, 3, x8_a, tg_a);
        run_decode_one(sched_b, 3, x8_b, tg_b);
        require(std::fabs(x8_a - (-4.0f)) < 1e-5f && tg_a == (kGateEnable | kGateInThink),
                "sched_a keeps isolated latch + IN_THINK despite sched_b sharing same last_pos=2");
        require(x8_b == 3.0f && tg_b == (kGateEnable | kGateInAnswer),
                "sched_b stays isolated benign + IN_ANSWER (zero cross-scheduler bleed)");

        // Same scheduler ambiguity: TWO slots inside sched_a both end at last_pos=2 (one latched+think, one benign).
        rt.reset_sched_slots(sched_a);
        {
            std::vector<float> a0(6u * N, 0.0f), f0(6u * N, 0.0f), a1(6u * N, 0.0f), f1(6u * N, 0.0f);
            a0[2 * N + 10] = 2.0f; f0[2 * N + 11] = 2.0f; // slot 0 positive; slot 1 benign
            int32_t pos6[6] = {0, 1, 2, 0, 1, 2};
            int32_t tok6[6] = {1, 2, 100, 1, 2, 42};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 6, 1, pos6, sizeof(pos6), &host_buf, false);
            auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 6, 1, tok6, sizeof(tok6), &host_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 6, a0.data(), a0.size() * 4u, &host_buf, true, t_tok, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 6, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 6, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 6, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);
            RuntimeEngine::ActiveEvalState st;
            require(h.run(st, sched_a), "dual equal-length prefill ran");
        }
        // Pure LD_PRELOAD decode at pos=3 without seq_id: 2 ambiguous candidates at last_pos=2 -> conservatively reset!
        run_decode_one(sched_a, 3, x8_a, tg_a);
        require(x8_a == 3.0f && tg_a == (kGateEnable | kGateInAnswer),
                "ambiguous last_pos+1 match inside same sched conservatively clears in_think and brl_latched");

        // 8 & 9. M-RoPE [7,7,7] single segment + explicit beryl_llama_set_batch_meta (exact seq_id + prefix-hit boundary).
        {
            std::unordered_map<int32_t, SlotTrackingState> mslots;
            uint64_t muse = 0;
            GraphBatchContext mctx;
            // 4-plane M-RoPE (rows=3, n_pos=12): text plane = [7, 7, 7] must stay ONE single segment!
            const int32_t mrope_pos[12] = {7, 7, 7,  0, 1, 2,  0, 0, 0,  0, 0, 0};
            build_graph_token_gates(3u, mrope_pos, 12u, nullptr, 0u, nullptr, 0u,
                                    false, -1, -1, nullptr, 0u, mslots, muse, mctx);
            require(mctx.segment_last_rows.size() == 1u && mctx.segment_last_rows[0] == 2u,
                    "M-RoPE [7,7,7] remains a single segment (never split into 3 decode slots)");
            require(mctx.token_gate[0] == (kGateEnable | kGateInPrefill) &&
                    mctx.token_gate[1] == (kGateEnable | kGateInPrefill) &&
                    mctx.token_gate[2] == (kGateEnable | kGateInAnswer),
                    "M-RoPE [7,7,7] single prefill segment stages");
            require(mctx.brl_row_slots[0] == -1 && mctx.brl_row_slots[1] == -1 && mctx.brl_row_slots[2] >= 0 &&
                    mctx.row_is_boundary[2] == 1u,
                    "M-RoPE [7,7,7] sets boundary only on last token");
        }

        // Explicit beryl_llama_set_batch_meta resolves same-position multi-slot ambiguity AND 1-token prefix-hit boundary!
        rt.reset_sched_slots(sched_a);
        {
            // Two equal-length slots with explicit seq_ids = [10, 10, 10, 20, 20, 20]
            const int32_t seq6[6] = {10, 10, 10, 20, 20, 20};
            const uint8_t bd6[6] = {0, 0, 1, 0, 0, 1};
            const uint8_t pf6[6] = {1, 1, 1, 1, 1, 1};
            beryl_llama_set_batch_meta(seq6, bd6, pf6, 6u);

            std::vector<float> a0(6u * N, 0.0f), f0(6u * N, 0.0f), a1(6u * N, 0.0f), f1(6u * N, 0.0f);
            a0[2 * N + 10] = 2.0f; f0[2 * N + 11] = 2.0f; // seq 10 positive; seq 20 benign
            int32_t pos6[6] = {0, 1, 2, 0, 1, 2};
            int32_t tok6[6] = {1, 2, 100, 1, 2, 42};
            MockGraphHarness h;
            auto* t_pos = h.add_tensor("inp_pos", kGgmlTypeI32, 6, 1, pos6, sizeof(pos6), &host_buf, false);
            auto* t_tok = h.add_tensor("inp_tokens", kGgmlTypeI32, 6, 1, tok6, sizeof(tok6), &host_buf, false);
            auto* t_a0 = h.add_tensor("attn_out-0", kGgmlTypeF32, N, 6, a0.data(), a0.size() * 4u, &host_buf, true, t_tok, t_pos);
            auto* t_f0 = h.add_tensor("ffn_out-0", kGgmlTypeF32, N, 6, f0.data(), f0.size() * 4u, &host_buf, true, t_a0);
            auto* t_a1 = h.add_tensor("attn_out-1", kGgmlTypeF32, N, 6, a1.data(), a1.size() * 4u, &host_buf, true, t_f0);
            h.add_tensor("ffn_out-1", kGgmlTypeF32, N, 6, f1.data(), f1.size() * 4u, &host_buf, true, t_a1);
            RuntimeEngine::ActiveEvalState st;
            require(h.run(st, sched_a), "explicit batch_meta dual prefill ran");

            // Next decode at identical pos=[3, 3] with explicit seq_ids=[20, 10] (reversed!) -> ZERO ambiguity!
            const int32_t seq2[2] = {20, 10};
            const uint8_t bd2[2] = {0, 0};
            const uint8_t pf2[2] = {0, 0};
            beryl_llama_set_batch_meta(seq2, bd2, pf2, 2u);
            std::vector<float> da0(2u * N, 0.0f), df0(2u * N, 0.0f), da1(2u * N, 0.0f), df1(2u * N, 0.0f);
            df1[0 * N + 8] = 3.0f; df1[0 * N + 9] = 4.0f;
            df1[1 * N + 8] = 3.0f; df1[1 * N + 9] = 4.0f;
            int32_t dpos2[2] = {3, 3};
            int32_t dtok2[2] = {55, 66};
            MockGraphHarness dh;
            auto* dt_pos = dh.add_tensor("inp_pos", kGgmlTypeI32, 2, 1, dpos2, sizeof(dpos2), &host_buf, false);
            auto* dt_tok = dh.add_tensor("inp_tokens", kGgmlTypeI32, 2, 1, dtok2, sizeof(dtok2), &host_buf, false);
            auto* dt_a0 = dh.add_tensor("attn_out-0", kGgmlTypeF32, N, 2, da0.data(), da0.size() * 4u, &host_buf, true, dt_tok, dt_pos);
            auto* dt_f0 = dh.add_tensor("ffn_out-0", kGgmlTypeF32, N, 2, df0.data(), df0.size() * 4u, &host_buf, true, dt_a0);
            auto* dt_a1 = dh.add_tensor("attn_out-1", kGgmlTypeF32, N, 2, da1.data(), da1.size() * 4u, &host_buf, true, dt_f0);
            dh.add_tensor("ffn_out-1", kGgmlTypeF32, N, 2, df1.data(), df1.size() * 4u, &host_buf, true, dt_a1);
            RuntimeEngine::ActiveEvalState dst;
            require(dh.run(dst, sched_a), "explicit batch_meta equal-pos decode ran");
            require(df1[0 * N + 8] == 3.0f && dst.batch_ctx.token_gate[0] == (kGateEnable | kGateInAnswer),
                    "explicit seq_id=20 stays benign + IN_ANSWER despite equal pos=3");
            require(std::fabs(df1[1 * N + 8] - (-4.0f)) < 1e-5f &&
                    dst.batch_ctx.token_gate[1] == (kGateEnable | kGateInThink),
                    "explicit seq_id=10 retains latch + IN_THINK despite equal pos=3 and reversed order");

            // Single-token prefix-cache-hit prompt tail (len=1, pos=50): explicit boundary latches AutoRoute!
            const int32_t seq_hit[1] = {30};
            const uint8_t bd_hit[1] = {1};
            const uint8_t pf_hit[1] = {1};
            beryl_llama_set_batch_meta(seq_hit, bd_hit, pf_hit, 1u);
            std::vector<float> pa0(N, 0.0f), pf0(N, 0.0f), pa1(N, 0.0f), pf1(N, 0.0f);
            pa0[10] = 2.0f; pf0[11] = 2.0f;
            pf1[8] = 3.0f; pf1[9] = 4.0f;
            int32_t ppos[1] = {50};
            MockGraphHarness ph;
            auto* pt_pos = ph.add_tensor("inp_pos", kGgmlTypeI32, 1, 1, ppos, sizeof(ppos), &host_buf, false);
            auto* pt_a0 = ph.add_tensor("attn_out-0", kGgmlTypeF32, N, 1, pa0.data(), pa0.size() * 4u, &host_buf, true, nullptr, pt_pos);
            auto* pt_f0 = ph.add_tensor("ffn_out-0", kGgmlTypeF32, N, 1, pf0.data(), pf0.size() * 4u, &host_buf, true, pt_a0);
            auto* pt_a1 = ph.add_tensor("attn_out-1", kGgmlTypeF32, N, 1, pa1.data(), pa1.size() * 4u, &host_buf, true, pt_f0);
            ph.add_tensor("ffn_out-1", kGgmlTypeF32, N, 1, pf1.data(), pf1.size() * 4u, &host_buf, true, pt_a1);
            RuntimeEngine::ActiveEvalState pst;
            require(ph.run(pst, sched_a), "single-token prefix-hit prompt boundary ran");
            require(pst.batch_ctx.row_is_boundary[0] == 1u && std::fabs(pf1[8] - (-4.0f)) < 1e-5f,
                    "single-token pos=50 prefix-cache-hit boundary latches AutoRoute via set_batch_meta");

            // Clear explicit batch_meta cleanly.
            beryl_llama_set_batch_meta(nullptr, nullptr, nullptr, 0u);
        }

        rt.clear();
        std::remove(p_brl.c_str());
    }

    std::printf("[PASS] All Astra Pro llama.cpp upstream regression fixes (BRL1 body mask, out_ids, empty chunk, sliced-first/cross-slice route, order, sched isolation, ambiguity reset, M-RoPE, set_batch_meta)\n");
}

} // namespace

int main() {
    test_bgx3_cpu_parity_and_0ulp();
    test_graph_topology_discovery();
    test_multimodel_matching();
    test_common_wire_stateless_rejection_and_super_bga_bundle();
    test_bop1_end_to_end_and_0ulp();
    test_brl1_silu_ortho_autoroute_and_0ulp();
    test_continuous_batching_and_auto_think();
    test_astra_pro_regression_fixes();
    std::printf("[PASS] All Beryl llama.cpp / ggml backend tests passed.\n");
    return 0;
}
