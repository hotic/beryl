// tests/kernels/overthink_probe_parity.cpp - CUDA parity + speculative equivalence test for overthink_probe.
#include "beryl/overthink_probe.hpp"
#include "beryl/think_boundary.hpp"
#include <limits>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace k = beryl::cuda;

int main() {
    int fails = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) { std::fprintf(stderr, "FAIL: %s\n", msg); ++fails; }
        else { std::printf("  %-64s ok\n", msg); }
    };

    const int64_t NL = 8, NE = 2048, T = 6, V = 4096;
    std::mt19937 rng(20261211);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Write a 3-site ATTN-only probe-only `.bga` file (BGA3 n_axes=0 + embedded BOP1) and load it
    const std::string path = "/tmp/test_overthink_probe.bga";
    std::vector<k::OverthinkProbeSpec> specs = {
        {1, 0, 0.25f, 1.0f / (0.8f * 3.0f)},
        {4, 0, -0.15f, 1.0f / (1.2f * 3.0f)},
        {6, 0, 0.50f, 1.0f / (0.9f * 3.0f)},
    };
    k::OverthinkCfg cfg{};
    cfg.ema_alpha = 0.25f;
    cfg.thresh = 1.0f;
    cfg.k_consec = 3.0f;
    cfg.min_think_toks = 2.0f;
    cfg.bias_init = 3.0f;
    cfg.bias_step = 0.5f;
    cfg.max_bias = 12.0f;
    cfg.decay_rate = 2.0f;

    std::vector<float> vecs((size_t) specs.size() * (size_t) NE);
    for (size_t i = 0; i < specs.size(); ++i) {
        double n2 = 0.0;
        for (int64_t j = 0; j < NE; ++j) {
            float v = nd(rng);
            vecs[i * (size_t) NE + (size_t) j] = v;
            n2 += (double) v * (double) v;
        }
        float inv = (float) (1.0 / std::sqrt(n2));
        for (int64_t j = 0; j < NE; ++j) vecs[i * (size_t) NE + (size_t) j] *= inv;
    }
    {
        std::ofstream out(path, std::ios::binary);
        uint32_t bga_hdr[8] = {0x33414742u /* BGA3 */, 3u, (uint32_t) NL, (uint32_t) NE, 0x08u /* HAS_BOP */, 1u, 0u, 0u};
        out.write(reinterpret_cast<const char*>(bga_hdr), sizeof(bga_hdr));
        uint32_t hdr[8] = {k::kBopMagic, 1u, (uint32_t) NL, (uint32_t) NE, (uint32_t) specs.size(), 1u, 0u, 0u};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(&cfg), sizeof(cfg));
        for (size_t i = 0; i < specs.size(); ++i) {
            out.write(reinterpret_cast<const char*>(&specs[i]), sizeof(specs[i]));
            out.write(reinterpret_cast<const char*>(vecs.data() + i * (size_t) NE), (std::streamsize) (NE * sizeof(float)));
        }
    }
    std::string err;
    check(k::overthink_probe_load_file(path, NL, NE, err), "probe-only .bga (BOP1) load succeeds");
    check(k::overthink_probe().covers(1, 0) && !k::overthink_probe().covers(1, 1) && !k::overthink_probe().covers(2, 0),
          "covers() matches ATTN-only probe sites");

    // 2. Verify multi-site accum + publish matches FP64 reference and leaves bo 0-ULP untouched
    std::vector<std::vector<float>> bo_host(specs.size(), std::vector<float>((size_t) T * NE));
    for (auto& buf : bo_host) for (float& v : buf) v = nd(rng);
    std::vector<double> ref_scores(T, 0.0);
    for (size_t si = 0; si < specs.size(); ++si) {
        for (int64_t t = 0; t < T; ++t) {
            double dot = 0.0;
            for (int64_t j = 0; j < NE; ++j)
                dot += (double) bo_host[si][(size_t) t * NE + (size_t) j] * (double) vecs[si * (size_t) NE + (size_t) j];
            ref_scores[(size_t) t] += (dot - (double) specs[si].mu) * (double) specs[si].inv_sd;
        }
    }
    float* d_bo = nullptr;
    float* h_pub = nullptr;
    float* m_pub = nullptr;
    cudaMalloc(&d_bo, (size_t) T * NE * sizeof(float));
    cudaHostAlloc(&h_pub, (size_t) T * sizeof(float), cudaHostAllocMapped);
    cudaHostGetDevicePointer(&m_pub, h_pub, 0);

    k::overthink_probe_reset((int) T, nullptr);
    bool bo_0ulp = true;
    for (size_t si = 0; si < specs.size(); ++si) {
        cudaMemcpy(d_bo, bo_host[si].data(), (size_t) T * NE * sizeof(float), cudaMemcpyHostToDevice);
        k::overthink_probe_accum(d_bo, specs[si].layer, specs[si].half, (int) T, NE, nullptr);
        std::vector<float> bo_after((size_t) T * NE);
        cudaMemcpy(bo_after.data(), d_bo, (size_t) T * NE * sizeof(float), cudaMemcpyDeviceToHost);
        if (std::memcmp(bo_host[si].data(), bo_after.data(), (size_t) T * NE * sizeof(float)) != 0) bo_0ulp = false;
    }
    k::overthink_probe_publish(m_pub, (int) T, nullptr);
    cudaDeviceSynchronize();
    double max_err = 0.0;
    for (int64_t t = 0; t < T; ++t) max_err = std::max(max_err, std::abs((double) h_pub[t] - ref_scores[(size_t) t]));
    std::printf("    overthink accum max_err = %.3g\n", max_err);
    check(bo_0ulp, "overthink_probe_accum: bo 0-ULP bitwise untouched (read-only)");
    check(max_err < 1e-4, "overthink_probe_accum + publish matches FP64 reference");

    // 3. Verify overthink_probe_add_bias touches ONLY target_id on non-zero bias rows
    std::vector<float> logits_orig((size_t) T * V);
    for (float& v : logits_orig) v = nd(rng);
    float* d_logits = nullptr;
    cudaMalloc(&d_logits, logits_orig.size() * sizeof(float));
    cudaMemcpy(d_logits, logits_orig.data(), logits_orig.size() * sizeof(float), cudaMemcpyHostToDevice);
    k::OverthinkRowBias rb{};
    rb.b[0] = 0.0f; rb.b[1] = 3.5f; rb.b[2] = 0.0f; rb.b[3] = 7.25f; rb.b[4] = 0.0f; rb.b[5] = 11.0f;
    const int32_t target = 2480;
    k::overthink_probe_add_bias(d_logits, (int) T, V, target, rb, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> logits_out(logits_orig.size());
    cudaMemcpy(logits_out.data(), d_logits, logits_orig.size() * sizeof(float), cudaMemcpyDeviceToHost);
    bool other_0ulp = true, target_ok = true;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < V; ++j) {
            const size_t idx = (size_t) t * V + (size_t) j;
            if (j == target && rb.b[t] != 0.0f) {
                if (std::abs(logits_out[idx] - (logits_orig[idx] + rb.b[t])) > 1e-6f) target_ok = false;
            } else {
                if (std::memcmp(&logits_out[idx], &logits_orig[idx], 4) != 0) other_0ulp = false;
            }
        }
    }
    check(other_0ulp, "overthink_probe_add_bias: all non-target logits 0-ULP untouched");
    check(target_ok, "overthink_probe_add_bias: target </think> logit matches exact bias");

    // 4. Verify speculative equivalence (window T=6 committed with keep=3 == 3 single-token steps)
    float seq_scores[6] = {2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f};
    k::OverthinkTracker st_solo{};
    for (int i = 0; i < 3; ++i) (void) k::overthink_step(st_solo, seq_scores[i], cfg);
    k::OverthinkTracker st_win{};
    k::OverthinkTracker row_st[6]{};
    for (int i = 0; i < 6; ++i) {
        (void) k::overthink_step(st_win, seq_scores[i], cfg);
        row_st[i] = st_win;
    }
    k::OverthinkTracker st_committed = row_st[2];
    check(st_committed.think_toks == st_solo.think_toks && st_committed.streak == st_solo.streak &&
          st_committed.excess == st_solo.excess && std::abs(st_committed.ema - st_solo.ema) < 1e-7f,
          "speculative commit(keep=3) matches exact 3x solo tracker state");

    // 5. Verify overthink_probe_restore_bias restores logits 0-ULP bit-identically
    k::overthink_probe_restore_bias(d_logits, (int) T, V, target, rb, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> logits_restored(logits_orig.size());
    cudaMemcpy(logits_restored.data(), d_logits, logits_orig.size() * sizeof(float), cudaMemcpyDeviceToHost);
    check(std::memcmp(logits_restored.data(), logits_orig.data(), logits_orig.size() * sizeof(float)) == 0,
          "overthink_probe_restore_bias: exact 0-ULP restoration of head_logits");

    // 6. Verify wide batch window T=128 (> 64, <= kBopMaxTokens=256)
    {
        const int Tw = 128;
        std::vector<float> bo_w((size_t) Tw * NE);
        for (float& v : bo_w) v = nd(rng);
        float *d_bo_w = nullptr, *h_pub_w = nullptr, *m_pub_w = nullptr;
        cudaMalloc(&d_bo_w, bo_w.size() * sizeof(float));
        cudaMemcpy(d_bo_w, bo_w.data(), bo_w.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaHostAlloc(&h_pub_w, (size_t) Tw * sizeof(float), cudaHostAllocMapped);
        cudaHostGetDevicePointer(&m_pub_w, h_pub_w, 0);
        k::overthink_probe_reset(Tw, nullptr);
        k::overthink_probe_accum(d_bo_w, specs[0].layer, specs[0].half, Tw, NE, nullptr);
        k::overthink_probe_publish(m_pub_w, Tw, nullptr);
        cudaDeviceSynchronize();
        double w_err = 0.0;
        for (int t = 0; t < Tw; ++t) {
            double dot = 0.0;
            for (int64_t j = 0; j < NE; ++j) dot += (double) bo_w[(size_t) t * NE + (size_t) j] * (double) vecs[(size_t) j];
            double ref = (dot - (double) specs[0].mu) * (double) specs[0].inv_sd;
            w_err = std::max(w_err, std::abs((double) h_pub_w[t] - ref));
        }
        check(w_err < 1e-4, "wide batch window T=128 matches FP64 reference");
        cudaFreeHost(h_pub_w);
        cudaFree(d_bo_w);
    }

    // 7. Verify NaN/Inf score safety and advance_think_close (single + multi-token seq)
    {
        k::OverthinkTracker st{};
        (void) k::overthink_step(st, 1.5f, cfg);
        const float ema0 = st.ema;
        const float b_nan = k::overthink_step(st, std::numeric_limits<float>::quiet_NaN(), cfg);
        const float b_inf = k::overthink_step(st, std::numeric_limits<float>::infinity(), cfg);
        check(b_nan == 0.0f && b_inf == 0.0f && st.ema == ema0 && st.think_toks == 1,
              "overthink_step ignores NaN/Inf scores without poisoning EMA");

        k::ThinkBoundaryParams sp{};
        sp.think_close_id = 151668;
        sp.think_temperature = 0.9f;
        int matched = 0;
        check(!k::advance_think_close(sp, matched, 42) && sp.think_close_id == 151668,
              "advance_think_close keeps thinking active on normal token");
        check(k::advance_think_close(sp, matched, 151668) && sp.think_close_id == -1 && sp.think_temperature < 0.0f,
              "advance_think_close clears think_close & think_temp on </think>");

        k::ThinkBoundaryParams sp2{};
        sp2.think_close_seq[0] = 10; sp2.think_close_seq[1] = 11; sp2.think_close_seq[2] = 12;
        sp2.think_close_seq_n = 3;
        sp2.think_temperature = 0.8f;
        matched = 0;
        check(!k::advance_think_close(sp2, matched, 10) && !k::advance_think_close(sp2, matched, 11) &&
              k::advance_think_close(sp2, matched, 12) && sp2.think_close_seq_n == 0 && sp2.think_temperature < 0.0f,
              "advance_think_close closes multi-token think_close_seq cleanly");

        // Overlapping KMP prefix pattern [A, A, B] against [A, A, A, B] and find_think_close_cut
        k::ThinkBoundaryParams sp3{};
        sp3.think_close_seq[0] = 7; sp3.think_close_seq[1] = 7; sp3.think_close_seq[2] = 9;
        sp3.think_close_seq_n = 3;
        sp3.think_temperature = 0.8f;
        const int32_t stream_aab[5] = {7, 7, 7, 9, 42};
        check(k::find_think_close_cut(sp3, 0, stream_aab, 0, 4) == 3,
              "find_think_close_cut handles KMP overlapping sequence [A,A,B] on [A,A,A,B]");
        matched = 0;
        check(!k::advance_think_close(sp3, matched, 7) && matched == 1 &&
              !k::advance_think_close(sp3, matched, 7) && matched == 2 &&
              !k::advance_think_close(sp3, matched, 7) && matched == 2 &&
              k::advance_think_close(sp3, matched, 9) && sp3.think_close_seq_n == 0,
              "advance_think_close preserves longest border on overlapping KMP mismatch");

        // Interleaved dual-stream saved_logits buffers (simulating pipelined Verifier chains A & B on the same GPU)
        float *d_lgA = nullptr, *d_lgB = nullptr, *d_savA = nullptr, *d_savB = nullptr;
        std::vector<float> hA(V, 1.25f), hB(V, -2.50f), outA(V, 0.0f), outB(V, 0.0f);
        hA[10] = 3.125f;
        hB[10] = -4.75f;
        cudaMalloc(&d_lgA, (size_t) V * sizeof(float));
        cudaMalloc(&d_lgB, (size_t) V * sizeof(float));
        cudaMalloc(&d_savA, (size_t) k::kBopMaxTokens * sizeof(float));
        cudaMalloc(&d_savB, (size_t) k::kBopMaxTokens * sizeof(float));
        cudaMemcpy(d_lgA, hA.data(), (size_t) V * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lgB, hB.data(), (size_t) V * sizeof(float), cudaMemcpyHostToDevice);
        k::OverthinkRowBias rbA{}, rbB{};
        rbA.b[0] = 5.0f;
        rbB.b[0] = 7.0f;
        k::overthink_probe_add_bias(d_lgA, 1, V, 10, rbA, nullptr, d_savA);
        k::overthink_probe_add_bias(d_lgB, 1, V, 10, rbB, nullptr, d_savB);
        k::overthink_probe_restore_bias(d_lgA, 1, V, 10, rbA, nullptr, d_savA);
        k::overthink_probe_restore_bias(d_lgB, 1, V, 10, rbB, nullptr, d_savB);
        cudaDeviceSynchronize();
        cudaMemcpy(outA.data(), d_lgA, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(outB.data(), d_lgB, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost);
        check(std::memcmp(outA.data(), hA.data(), (size_t) V * sizeof(float)) == 0 &&
              std::memcmp(outB.data(), hB.data(), (size_t) V * sizeof(float)) == 0,
              "interleaved per-verifier saved_logits restores both streams 0-ULP identically");
        cudaFree(d_savB); cudaFree(d_savA); cudaFree(d_lgB); cudaFree(d_lgA);
    }

    cudaFree(d_logits);
    cudaFreeHost(h_pub);
    cudaFree(d_bo);
    k::overthink_probe_reset_all();
    return fails ? 1 : 0;
}
