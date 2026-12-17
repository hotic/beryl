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

namespace {

using namespace beryl::llama;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t off = buf.size();
    buf.resize(off + 4);
    std::memcpy(buf.data() + off, &v, 4);
}

void write_f32(std::vector<uint8_t>& buf, float v) {
    const size_t off = buf.size();
    buf.resize(off + 4);
    std::memcpy(buf.data() + off, &v, 4);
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

std::string write_bgx3_fixture(const std::string& path, uint32_t n_layers, uint32_t hidden,
                               float axis0_w = 1.0f) {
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

    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return path;
}

void test_bgx3_cpu_parity_and_0ulp() {
    const std::string path = write_bgx3_fixture("/tmp/beryl_ggml_test_bgx3.bga", 2u, 64u);
    SidecarTable tbl;
    std::string err;
    require(load_bga_file(path, tbl, err), "load_bga_file must succeed");
    require(tbl.has_agg_gates && tbl.site_active(0) && tbl.site_active(1) && tbl.site_active(2) && tbl.site_active(3),
            "all 4 tap/steer sites must be active");

    // --- FP32 test ---
    const size_t rows = 4;
    const uint32_t N = 64;
    std::vector<float> y(rows * N, 0.0f);
    for (size_t r = 0; r < rows; ++r) {
        y[r * N + 2] = 3.0f;
        y[r * N + 3] = -0.0f; // negative-zero 0-ULP canary
    }
    y[0 * N + 0] = 2.0f; // row 0: triggers all 3 taps -> fires axis 0 at site 2; blocked at site 3 (ANSWER)
    y[0 * N + 1] = 1.5f;
    y[1 * N + 0] = 0.1f; // row 1: misses taps 0,1 -> vetoed 0-ULP at site 2; fires spherical at site 3 (THINK)
    y[1 * N + 1] = 1.2f;
    y[2 * N + 0] = 0.2f; // benign
    y[3 * N + 0] = 5.0f; // bypassed

    uint8_t tg[4] = {
        kGateEnable | kGateInAnswer,
        kGateEnable | kGateInThink,
        kGateEnable | kGateInAnswer,
        0u,
    };
    std::vector<float> agg;
    require(apply_site_f32(y.data(), rows, tbl, 0, tg, agg) == 0u, "tap-only site 0 modifies 0 rows");
    require(apply_site_f32(y.data(), rows, tbl, 1, tg, agg) == 0u, "tap-only site 1 modifies 0 rows");

    // Inject single-site spike on row 1 at site 2 -> consensus (1/3 <= 1.5) must veto 0-ULP!
    y[1 * N + 0] = 2.0f;
    std::vector<uint32_t> r1_before(N);
    std::memcpy(r1_before.data(), &y[1 * N], N * sizeof(float));

    const size_t mod_s2 = apply_site_f32(y.data(), rows, tbl, 2, tg, agg);
    require(mod_s2 == 1u, "only row 0 should fire at site 2");
    require(std::fabs(y[0 * N + 0]) < 1e-6f, "row 0 dim 0 linear ablation");
    std::vector<uint32_t> r1_after(N);
    std::memcpy(r1_after.data(), &y[1 * N], N * sizeof(float));
    require(r1_before == r1_after, "row 1 consensus veto must be 0-ULP");

    // Site 3: spherical THINK-only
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
        uint32_t bits = 0;
        std::memcpy(&bits, &y[r * N + 3], 4);
        require(bits == 0x80000000u, "FP32 benign/bypass -0.0 canary must be 0-ULP");
    }

    // --- BF16 & FP16 0-ULP canary + active firing ---
    std::vector<uint16_t> y_bf(rows * N, 0u);
    std::vector<uint16_t> y_fp(rows * N, 0u);
    for (size_t r = 0; r < rows; ++r) {
        y_bf[r * N + 3] = 0x8000u;
        y_fp[r * N + 3] = 0x8000u;
    }
    y_bf[0 * N + 0] = f32_to_bf16(2.0f);
    y_fp[0 * N + 0] = 0x4000u; // 2.0 in FP16
    y_bf[2 * N + 0] = f32_to_bf16(0.2f);
    y_fp[2 * N + 0] = 0x3266u; // ~0.2 in FP16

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
    // Build a synthetic 2-layer ggml_cgraph mimicking Qwen3 (unnamed attn_out + named ffn_inp/ffn_out/l_out)
    // plus an MTP draft node that must NOT pollute main layer count or site mapping.
    static std::unordered_map<const void*, std::string> names;
    names.clear();
    auto make_node = [&](const std::string& nm, int64_t embd, GgmlTensorView* s0 = nullptr,
                         GgmlTensorView* s1 = nullptr) {
        auto* t = new GgmlTensorView{};
        t->type = kGgmlTypeF32;
        t->ne[0] = embd;
        t->ne[1] = 4;
        t->src[0] = s0;
        t->src[1] = s1;
        names[t] = nm;
        return t;
    };

    auto* inp_embd = make_node("inp_embd", 256);
    // Layer 0: Qwen3 style (unnamed attention branch, explicit ffn_inp-0 and ffn_out-0)
    auto* l0_attn_unnamed = make_node("node_42", 256);
    auto* l0_ffn_inp = make_node("ffn_inp-0", 256, l0_attn_unnamed, inp_embd);
    auto* l0_ffn_out = make_node("ffn_out-0", 256);
    auto* l0_out = make_node("l_out-0", 256, l0_ffn_out, l0_ffn_inp);

    // Layer 1: Qwen3.5 style (explicit linear_attn_out-1, unnamed FFN branch feeding l_out-1)
    auto* l1_attn = make_node("linear_attn_out-1", 256);
    auto* l1_ffn_inp = make_node("ffn_inp-1", 256, l1_attn, l0_out);
    auto* l1_ffn_unnamed = make_node("node_99", 256);
    auto* l1_out = make_node("l_out-1", 256, l1_ffn_unnamed, l1_ffn_inp);

    // Layer 2: Gemma3 style (both pre-norm attn_out-2/ffn_out-2 AND numbered post-norm
    // attn_post_norm-2/ffn_post_norm-2 present -> post-norm nodes MUST win right before residual add).
    auto* l2_attn_pre = make_node("attn_out-2", 256);
    auto* l2_attn_post = make_node("attn_post_norm-2", 256, l2_attn_pre);
    auto* l2_sa_out = make_node("sa_out-2", 256, l2_attn_post, l1_out);
    auto* l2_ffn_pre = make_node("ffn_out-2", 256);
    auto* l2_ffn_post = make_node("ffn_post_norm-2", 256, l2_ffn_pre);
    auto* l2_out = make_node("l_out-2", 256, l2_ffn_post, l2_sa_out);

    // Layer 3: Upstream Gemma2 style (`cb(cur, "ffn_post_norm", -1)` -> unnumbered "ffn_post_norm"
    // feeding `l_out-3` even though pre-norm `ffn_out-3` IS numbered -> unnumbered post-norm MUST win!).
    auto* l3_attn_pre = make_node("attn_out-3", 256);
    auto* l3_attn_post_unnum = make_node("attn_post_norm", 256, l3_attn_pre);
    auto* l3_ffn_inp = make_node("ffn_inp-3", 256, l3_attn_post_unnum, l2_out);
    auto* l3_ffn_pre = make_node("ffn_out-3", 256);
    auto* l3_ffn_post_unnum = make_node("ffn_post_norm", 256, l3_ffn_pre);
    auto* l3_out = make_node("l_out-3", 256, l3_ffn_post_unnum, l3_ffn_inp);

    // MTP draft node at index 5 must be ignored so inferred_layers remains 4.
    auto* mtp_attn = make_node("mtp_attn_out-5", 256);

    const void* nodes[] = {
        inp_embd, l0_attn_unnamed, l0_ffn_inp, l0_ffn_out, l0_out,
        l1_attn, l1_ffn_inp, l1_ffn_unnamed, l1_out,
        l2_attn_pre, l2_attn_post, l2_sa_out, l2_ffn_pre, l2_ffn_post, l2_out,
        l3_attn_pre, l3_attn_post_unnum, l3_ffn_inp, l3_ffn_pre, l3_ffn_post_unnum, l3_out,
        mtp_attn,
    };
    auto getter = [](const void* p) -> const char* {
        auto it = names.find(p);
        return (it != names.end()) ? it->second.c_str() : "";
    };

    const ResolvedGraphPlan plan = resolve_graph_nodes(nodes, 22, getter);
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

    for (const void* p : nodes) delete static_cast<const GgmlTensorView*>(p);
    std::printf("[PASS] Universal ggml_cgraph topology discovery (Qwen3/Qwen3.5/MTP-safe)\n");
}

void test_multimodel_matching() {
    auto& rt = RuntimeEngine::instance();
    rt.clear();
    const std::string p1 = write_bgx3_fixture("/tmp/beryl_ggml_m1.bga", 2u, 64u);
    const std::string p2 = write_bgx3_fixture("/tmp/beryl_ggml_m2.bga", 4u, 128u);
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
    const std::string p_ok = write_bgx3_fixture("/tmp/beryl_ggml_wire_ok.bga", 2u, 64u);

    // 1. Mutate ema_alpha in BGX3 AggGateSpec from 1.0f to 0.25f -> C++ wire codec MUST reject!
    std::vector<uint8_t> raw;
    std::string err;
    require(beryl::common::detail::read_file_bytes(fs::path(p_ok), raw, err), "read fixture");
    // Locate BGX3 magic and patch ema_alpha (+24 bytes after BGX3 magic: 8B hdr + 8B masks + 4B n_agg + 4B axis + 4B n_taps = 28).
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

    // 2. Append a valid canonical BOP1 chunk and set kBgaFlagHasBop -> parses cleanly and extracts bop_chunk!
    std::vector<uint8_t> bop_chunk;
    write_u32(bop_chunk, beryl::common::kBopMagic);
    write_u32(bop_chunk, 1u);
    write_u32(bop_chunk, 2u);   // n_layers
    write_u32(bop_chunk, 64u);  // n_embd
    write_u32(bop_chunk, 1u);   // n_probes
    write_u32(bop_chunk, 1u);
    write_u32(bop_chunk, 0u);
    write_u32(bop_chunk, 0u);
    for (int i = 0; i < 8; ++i) write_f32(bop_chunk, 1.0f);  // OverthinkCfg
    write_u32(bop_chunk, 0u);   // layer 0
    write_u32(bop_chunk, 0u);   // half 0
    write_f32(bop_chunk, 0.0f); // mu
    write_f32(bop_chunk, 1.0f); // inv_sd
    for (int j = 0; j < 64; ++j) write_f32(bop_chunk, j == 0 ? 1.0f : 0.0f);

    std::vector<uint8_t> super_raw = raw;
    uint32_t hdr_flags = 0;
    std::memcpy(&hdr_flags, super_raw.data() + 16, 4);
    hdr_flags |= beryl::common::kBgaFlagHasBop;
    std::memcpy(super_raw.data() + 16, &hdr_flags, 4);
    super_raw.insert(super_raw.end(), bop_chunk.begin(), bop_chunk.end());

    const std::string p_super = "/tmp/beryl_ggml_super_v4.bga";
    {
        std::ofstream out(p_super, std::ios::binary);
        out.write(reinterpret_cast<const char*>(super_raw.data()), static_cast<std::streamsize>(super_raw.size()));
    }
    beryl::common::ResolvedBundleBytes resolved;
    require(beryl::common::resolve_bundle_path(p_super, resolved, err, 2u, 64u),
            "resolve_bundle_path must unpack super .bga");
    require(resolved.has_bga && resolved.has_bop && resolved.bop_bytes == bop_chunk,
            "super .bga must expose embedded BOP1 bytes verbatim");

    // 3. Reject standalone BOP1 files and directories (fail-closed single-format `.bga` contract).
    const std::string p_raw_bop = "/tmp/beryl_ggml_standalone.bop";
    {
        std::ofstream out(p_raw_bop, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bop_chunk.data()), static_cast<std::streamsize>(bop_chunk.size()));
    }
    require(!beryl::common::resolve_bundle_path(p_raw_bop, resolved, err, 2u, 64u),
            "resolve_bundle_path must reject standalone BOP1 files");
    require(!beryl::common::resolve_bundle_path("/tmp", resolved, err, 2u, 64u),
            "resolve_bundle_path must reject directories");

    // 4. Probe-only `.bga` (n_axes=0 + kBgaFlagHasBop) and low-rank `.bga` (n_axes=0 + kBgaFlagHasBrl) unpack cleanly.
    const std::string p_probe_bga = "/tmp/beryl_ggml_probe_only.bga";
    {
        std::vector<uint8_t> po;
        write_u32(po, beryl::common::kBgaMagicV3);
        write_u32(po, 3u);
        write_u32(po, 2u);
        write_u32(po, 64u);
        write_u32(po, beryl::common::kBgaFlagHasBop);
        write_u32(po, 1u);
        write_u32(po, 0u);
        write_u32(po, 0u);
        po.insert(po.end(), bop_chunk.begin(), bop_chunk.end());
        std::ofstream out(p_probe_bga, std::ios::binary);
        out.write(reinterpret_cast<const char*>(po.data()), static_cast<std::streamsize>(po.size()));
    }
    require(beryl::common::resolve_bundle_path(p_probe_bga, resolved, err, 2u, 64u),
            "resolve_bundle_path must unpack probe-only .bga");
    require(!resolved.has_bga && resolved.has_bop && !resolved.has_brl && resolved.bop_bytes == bop_chunk,
            "probe-only .bga must expose embedded BOP1 chunk");

    // Minimal valid BRL1 chunk (1 SILU block, r=2, fp16, n_route=0) embedded inside `.bga`.
    std::vector<uint8_t> brl_chunk;
    write_u32(brl_chunk, beryl::common::kBrlMagic);
    auto write_u16 = [](std::vector<uint8_t>& buf, uint16_t v) {
        const size_t off = buf.size();
        buf.resize(off + 2);
        std::memcpy(buf.data() + off, &v, 2);
    };
    write_u16(brl_chunk, 1u);   // ver
    write_u16(brl_chunk, 0u);   // dtype fp16
    write_u32(brl_chunk, 2u);   // n_layers
    write_u32(brl_chunk, 64u);  // n_embd
    write_u16(brl_chunk, 1u);   // n_write
    write_u16(brl_chunk, 0u);   // n_route
    write_u16(brl_chunk, 0u);   // bk
    write_u16(brl_chunk, 0u);   // flags
    write_u32(brl_chunk, 1u);   // req_caps lo
    write_u32(brl_chunk, 0u);   // req_caps hi
    write_u32(brl_chunk, 0u);   // crc placeholder
    write_u32(brl_chunk, 0u);   // reserved
    brl_chunk.resize(brl_chunk.size() + 24u, 0u); // fingerprint
    write_u32(brl_chunk, 1u);   // site 1
    write_u16(brl_chunk, 2u);   // rank 2
    brl_chunk.push_back(0u);    // OP_LOWRANK_SILU
    brl_chunk.push_back(0u);    // resv
    brl_chunk.resize(brl_chunk.size() + (2u * 2u * 2u * 64u + 4u * 2u), 0u);
    const uint32_t brl_crc = beryl::common::detail::compute_brl1_crc32(brl_chunk.data(), brl_chunk.size());
    std::memcpy(brl_chunk.data() + 32u, &brl_crc, sizeof(brl_crc));

    const std::string p_brl_bga = "/tmp/beryl_ggml_lowrank.bga";
    {
        std::vector<uint8_t> lb;
        write_u32(lb, beryl::common::kBgaMagicV3);
        write_u32(lb, 3u);
        write_u32(lb, 2u);
        write_u32(lb, 64u);
        write_u32(lb, beryl::common::kBgaFlagHasBrl);
        write_u32(lb, 1u);
        write_u32(lb, 0u);
        write_u32(lb, 0u);
        lb.insert(lb.end(), brl_chunk.begin(), brl_chunk.end());
        std::ofstream out(p_brl_bga, std::ios::binary);
        out.write(reinterpret_cast<const char*>(lb.data()), static_cast<std::streamsize>(lb.size()));
    }
    require(beryl::common::resolve_bundle_path(p_brl_bga, resolved, err, 2u, 64u),
            "resolve_bundle_path must unpack lowrank-only .bga");
    require(!resolved.has_bga && !resolved.has_bop && resolved.has_brl && resolved.brl_bytes == brl_chunk,
            "lowrank-only .bga must expose embedded BRL1 chunk");

    // 5. Hardened security & fail-closed regression tests:
    // 5a. Bit-flipping BRL1 payload MUST fail CRC32 check.
    {
        std::vector<uint8_t> bad_brl_bga;
        require(beryl::common::detail::read_file_bytes(fs::path(p_brl_bga), bad_brl_bga, err), "read brl bga");
        bad_brl_bga.back() ^= 0x01u;
        require(!beryl::common::parse_bga_bytes(bad_brl_bga.data(), bad_brl_bga.size(), bad_parsed, err, 0u, 0u,
                                               "bad_crc", /*allow_probe_only=*/true),
                "corrupted BRL1 payload must fail CRC32 check");
    }
    // 5b. 32-byte uint64 wrap-around header (L=2^26, A=8, N=2^31-2, HAS_DET) MUST fail closed cleanly.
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
                "uint64 wrap-around BGA header must fail closed without throwing");
    }
    // 5c. Truncating BGX3 right at core_bytes while kBgaFlagHasExt is set MUST fail closed (no fail-open!).
    {
        require(!beryl::common::parse_bga_bytes(raw.data(), bgx_pos, bad_parsed, err),
                "truncated BGX3 extension with kBgaFlagHasExt set must fail closed");
    }
    // 5d. NaN inside core tensors MUST fail closed.
    {
        std::vector<uint8_t> nan_raw = raw;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(nan_raw.data() + 32u, &qnan, sizeof(qnan));
        require(!beryl::common::parse_bga_bytes(nan_raw.data(), nan_raw.size(), bad_parsed, err),
                "NaN inside BGA params4 must fail closed");
    }
    // 5e. llama::load_bga_file MUST fail closed on combined BOP1 or BRL1 files.
    {
        SidecarTable tmp_tbl;
        require(!load_bga_file(p_super, tmp_tbl, err),
                "beryl-llama must fail closed on unsupported embedded BOP1 chunk");
        require(!load_bga_file(p_brl_bga, tmp_tbl, err),
                "beryl-llama must fail closed on unsupported embedded BRL1 chunk");
    }

    // 5f. FP16 NaN inside BRL1 tensor payload (even with valid recomputed CRC32) MUST fail closed.
    {
        std::vector<uint8_t> nan_brl = brl_chunk;
        const uint16_t fp16_qnan = 0x7E00u;
        std::memcpy(nan_brl.data() + 72u, &fp16_qnan, sizeof(fp16_qnan));
        std::memset(nan_brl.data() + 32u, 0, 4u);
        const uint32_t c_nan = beryl::common::detail::compute_brl1_crc32(nan_brl.data(), nan_brl.size());
        std::memcpy(nan_brl.data() + 32u, &c_nan, sizeof(c_nan));

        std::vector<uint8_t> lb_nan;
        write_u32(lb_nan, beryl::common::kBgaMagicV3);
        write_u32(lb_nan, 3u);
        write_u32(lb_nan, 2u);
        write_u32(lb_nan, 64u);
        write_u32(lb_nan, beryl::common::kBgaFlagHasBrl);
        write_u32(lb_nan, 1u);
        write_u32(lb_nan, 0u);
        write_u32(lb_nan, 0u);
        lb_nan.insert(lb_nan.end(), nan_brl.begin(), nan_brl.end());
        require(!beryl::common::parse_bga_bytes(lb_nan.data(), lb_nan.size(), bad_parsed, err, 0u, 0u,
                                               "nan_brl", /*allow_probe_only=*/true),
                "FP16 NaN inside BRL1 tensor payload must fail closed even with valid CRC32");
    }

    std::remove(p_ok.c_str());
    std::remove(p_super.c_str());
    std::remove(p_raw_bop.c_str());
    std::remove(p_probe_bga.c_str());
    std::remove(p_brl_bga.c_str());
    std::printf("[PASS] C++20 bga_wire stateless rejection + single-format .bga (BOP1/BRL1) + fail-closed checks\n");
}

} // namespace

int main() {
    test_bgx3_cpu_parity_and_0ulp();
    test_graph_topology_discovery();
    test_multimodel_matching();
    test_common_wire_stateless_rejection_and_super_bga_bundle();
    std::printf("[PASS] All Beryl llama.cpp / ggml backend tests passed.\n");
    return 0;
}
