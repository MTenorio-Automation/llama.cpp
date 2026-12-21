// SPDX-License-Identifier: MIT
// test-apple-sme2-smallm.cpp
// Parity + multi-layer MoE CPU-offload benchmark for ggml_cpu_apple_sme2_smallm.hpp.
// Build (macOS arm64):
//   clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK -framework Accelerate tests/test-apple-sme2-smallm.cpp -o test-apple-sme2-smallm

#include "../ggml/src/ggml-cpu/arch/arm/apple_sme2_smallm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if defined(__APPLE__) || defined(__unix__)
  #include <sys/resource.h>
#endif

static double sqnr_db(const std::vector<float>& ref, const std::vector<float>& got, float* max_err) {
    double sig = 0.0;
    double err = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = static_cast<double>(ref[i]);
        double d = r - static_cast<double>(got[i]);
        sig += r * r;
        err += d * d;
        float ae = static_cast<float>(std::fabs(d));
        if (ae > mx) mx = ae;
    }
    if (max_err) *max_err = mx;
    if (err <= 1e-30) return 140.0;
    if (sig <= 1e-30) return 0.0;
    return 10.0 * std::log10(sig / err);
}

static long current_rss_kb() {
#if defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<long>(ru.ru_maxrss / 1024L);
    }
#elif defined(__unix__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<long>(ru.ru_maxrss);
    }
#endif
    return 0;
}

int main() {
    using namespace ggml_apple_sme2;
    const auto feat = query_apple_features_uncached();
    const bool env_on = ggml_apple_sme2_env_enabled();
    const bool has_sme2 = ggml_apple_has_sme2();

    const int K = 2048;
    const int N = 512;
    const int m_buckets[] = {1, 2, 4, 8, 16};
    const int iters = 25;

    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    std::vector<float> B(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (auto& x : B) x = dist(rng);

    std::printf("{\"features\":{\"sme\":%s,\"sme2\":%s,\"bf16\":%s,\"env_enabled\":%s},\"parity\":[",
                feat.has_sme ? "true" : "false",
                has_sme2 ? "true" : "false",
                feat.has_bf16 ? "true" : "false",
                env_on ? "true" : "false");

    bool all_ok = true;
    for (size_t mi = 0; mi < 5; ++mi) {
        const int M = m_buckets[mi];
        std::vector<float> A(static_cast<size_t>(M) * static_cast<size_t>(K));
        for (auto& x : A) x = dist(rng);
        std::vector<float> C_ref(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        std::vector<float> C_got(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);

        // Reference NEON/scalar baseline
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            ggml_apple_sme2_sgemm_smallm(M, N, K, A.data(), K, B.data(), K, C_ref.data(), N, true);
        }
        auto t1 = std::chrono::steady_clock::now();
        double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // Dispatched path (Accelerate SME2 when env=1 & supported; fallback otherwise)
        bool used_sme2 = false;
        t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            used_sme2 = ggml_apple_sme2_sgemm_smallm(M, N, K, A.data(), K, B.data(), K, C_got.data(), N, false);
        }
        t1 = std::chrono::steady_clock::now();
        double got_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        float max_err = 0.0f;
        double snr = sqnr_db(C_ref, C_got, &max_err);
        if (max_err > 1e-5f || snr < 120.0) {
            all_ok = false;
        }
        if (!used_sme2 && max_err != 0.0f) {
            all_ok = false;
        }
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        const double gflops = (flops / (got_ms * 1e-3)) / 1e9;
        std::printf("%s{\"M\":%d,\"used_sme2\":%s,\"ref_ms\":%.4f,\"got_ms\":%.4f,\"speedup_x\":%.3f,\"gflops\":%.2f,\"max_abs_err\":%.8f,\"sqnr_db\":%.2f}",
                    (mi > 0) ? "," : "", M, used_sme2 ? "true" : "false",
                    ref_ms, got_ms, ref_ms / std::max(got_ms, 1e-9), gflops, max_err, snr);
    }

    // Multi-layer MoE CPU-offload simulation: 40 layers x k=8 active experts, M=4 tokens
    const int n_layers = 40;
    const int k_active = 8;
    const int m_moe = 4;
    std::vector<float> A_moe(static_cast<size_t>(m_moe) * static_cast<size_t>(K), 0.02f);
    std::vector<float> C_moe(static_cast<size_t>(m_moe) * static_cast<size_t>(N), 0.0f);

    auto run_moe = [&](bool force_ref) -> double {
        auto s0 = std::chrono::steady_clock::now();
        for (int l = 0; l < n_layers; ++l) {
            for (int e = 0; e < k_active; ++e) {
                ggml_apple_sme2_sgemm_smallm(m_moe, N, K, A_moe.data(), K, B.data(), K, C_moe.data(), N, force_ref);
            }
        }
        auto s1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(s1 - s0).count();
    };
    const double moe_ref_ms = run_moe(true);
    const double moe_got_ms = run_moe(false);
    const double moe_flops = static_cast<double>(n_layers * k_active) * 2.0 * m_moe * N * K;
    const double moe_gflops = (moe_flops / (moe_got_ms * 1e-3)) / 1e9;
    const double moe_tok_s = (static_cast<double>(m_moe) / (moe_got_ms * 1e-3));

    std::printf("],\"moe_40x8_m4\":{\"ref_ms\":%.3f,\"got_ms\":%.3f,\"speedup_x\":%.3f,\"tok_s\":%.2f,\"gflops\":%.2f,\"rss_kb\":%ld},\"ok\":%s}\n",
                moe_ref_ms, moe_got_ms, moe_ref_ms / std::max(moe_got_ms, 1e-9),
                moe_tok_s, moe_gflops, current_rss_kb(), all_ok ? "true" : "false");
    return all_ok ? 0 : 2;
}
