// tests/kernels/entropy_probe_parity.cpp - unit test for shallow entropy probe & dynamic Top-K pruning.
#include "beryl/entropy_probe.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace k = beryl::cuda;

int main() {
    constexpr int64_t L = 40, N = 2048;
    constexpr int T = 6, K = 8;

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<k::EntropyProbeSpec> specs = {
        {6, 0, 5, -1.0f},
        {18, 1, 4, 0.5f},
    };
    std::vector<float> vecs(2 * N, 0.0f);
    for (int p = 0; p < 2; ++p) {
        double nrm = 0.0;
        for (int64_t j = 0; j < N; ++j) {
            vecs[(size_t) p * N + j] = nd(rng);
            nrm += (double) vecs[(size_t) p * N + j] * vecs[(size_t) p * N + j];
        }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) vecs[(size_t) p * N + j] = (float) (vecs[(size_t) p * N + j] / nrm);
    }

    const std::string tmp = "/tmp/test_entropy_probe.bep";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        uint32_t hdr[8] = {k::kBepMagic, 1u, (uint32_t) L, (uint32_t) N, (uint32_t) specs.size(), 0u, 0u, 0u};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        for (size_t i = 0; i < specs.size(); ++i) {
            out.write(reinterpret_cast<const char*>(&specs[i]), sizeof(k::EntropyProbeSpec));
            out.write(reinterpret_cast<const char*>(vecs.data() + i * (size_t) N), (std::streamsize) (N * sizeof(float)));
        }
    }
    std::string err;
    if (!k::entropy_probe_load_file(tmp, L, N, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 2;
    }
    std::remove(tmp.c_str());

    if (!k::entropy_probe().covers(6, 0) || !k::entropy_probe().covers(18, 1) || k::entropy_probe().covers(5, 0) ||
        !k::entropy_probe().prunes(6) || k::entropy_probe().prunes(5)) {
        std::fprintf(stderr, "site/prune cover mismatch\n");
        return 1;
    }

    std::vector<float> bo6((size_t) (T * N), 0.0f), bo18((size_t) (T * N), 0.0f);
    const float target6[T] = {-3.0f, -2.0f, 2.0f, 1.0f, 3.0f, 4.0f};
    const float target18[T] = {-1.0f, 2.0f, -0.5f, 0.0f, 3.0f, 2.5f};
    for (int t = 0; t < T; ++t) {
        for (int64_t j = 0; j < N; ++j) {
            bo6[(size_t) t * N + j] = target6[t] * vecs[(size_t) j];
            bo18[(size_t) t * N + j] = target18[t] * vecs[(size_t) N + j];
        }
    }
    const int expect_k[T] = {4, 5, 4, 4, 8, 8};

    std::vector<int32_t> ids(T * K);
    std::vector<float> w(T * K);
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int j = 0; j < K; ++j) {
            ids[t * K + j] = (t * 17 + j * 11) % 256;
            w[t * K + j] = 0.02f + 0.05f * (float) ((j * 3 + t) % K);
            s += w[t * K + j];
        }
        for (int j = 0; j < K; ++j) w[t * K + j] /= s;
    }

    float *d_bo6 = nullptr, *d_bo18 = nullptr, *d_w = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_bo6, bo6.size() * 4);
    cudaMalloc(&d_bo18, bo18.size() * 4);
    cudaMalloc(&d_ids, ids.size() * 4);
    cudaMalloc(&d_w, w.size() * 4);
    cudaMemcpy(d_bo6, bo6.data(), bo6.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo18, bo18.data(), bo18.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);

    k::entropy_probe_reset(T, K, nullptr);
    k::entropy_probe_eval(d_bo6, 6, 0, T, N, nullptr);
    k::entropy_probe_eval(d_bo18, 18, 1, T, N, nullptr);
    k::entropy_probe_prune_topk(d_ids, d_w, T, K, nullptr);
    cudaDeviceSynchronize();

    std::vector<int32_t> gids(ids.size());
    std::vector<float> gw(w.size());
    cudaMemcpy(gids.data(), d_ids, ids.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gw.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost);

    int fail = 0;
    for (int t = 0; t < T; ++t) {
        int kept = 0;
        float wsum = 0.0f;
        for (int j = 0; j < K; ++j) {
            if (gids[t * K + j] >= 0) { ++kept; wsum += gw[t * K + j]; }
            else if (gw[t * K + j] != 0.0f) ++fail;
        }
        if (kept != expect_k[t]) {
            std::fprintf(stderr, "token %d: kept=%d expected=%d\n", t, kept, expect_k[t]);
            ++fail;
        }
        if (std::fabs(wsum - 1.0f) > 1e-5f) {
            std::fprintf(stderr, "token %d: renorm sum=%.6f\n", t, wsum);
            ++fail;
        }
        if (expect_k[t] == K) {
            if (std::memcmp(gids.data() + t * K, ids.data() + t * K, K * 4) != 0 ||
                std::memcmp(gw.data() + t * K, w.data() + t * K, K * 4) != 0) {
                std::fprintf(stderr, "token %d: high-entropy token not 0-ULP!\n", t);
                ++fail;
            }
        }
    }
    unsigned long long st[4] = {};
    k::entropy_probe_read_stats(st);
    std::printf("entropy_probe_parity: pruned=%llu/%llu tokens, dropped=%llu/%llu entries, fail=%d\n",
                st[1], st[0], st[2], st[3], fail);
    if (st[0] != T || st[1] != 4 || st[2] != 15) ++fail;

    // Multi-stage layer-split handoff check: publish_k -> reset -> load_k preserves per-token budgets.
    {
        int32_t *h_k = nullptr, *m_k = nullptr;
        cudaHostAlloc(&h_k, (size_t) T * sizeof(int32_t), cudaHostAllocMapped);
        cudaHostGetDevicePointer(&m_k, h_k, 0);
        k::entropy_probe_publish_k(m_k, T, nullptr);
        k::entropy_probe_reset(T, K, nullptr);
        k::entropy_probe_load_k(m_k, T, nullptr);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        k::entropy_probe_prune_topk(d_ids, d_w, T, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids2(ids.size());
        cudaMemcpy(gids2.data(), d_ids, gids2.size() * 4, cudaMemcpyDeviceToHost);
        if (gids2 != gids) {
            std::fprintf(stderr, "FAIL: entropy_probe publish_k/load_k handoff mismatch\n");
            ++fail;
        }
        cudaFreeHost(h_k);
    }
    cudaFree(d_bo6); cudaFree(d_bo18); cudaFree(d_ids); cudaFree(d_w);
    k::entropy_probe_reset_all();
    return fail == 0 ? 0 : 1;
}
