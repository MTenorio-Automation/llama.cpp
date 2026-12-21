// SPDX-License-Identifier: MIT
#pragma once
// apple_sme2_smallm.hpp
// Header-only opt-in Apple Silicon ARMv9 SME2 / Accelerate small-M SGEMM helper
// for CPU-offloaded MoE and auxiliary dense projections (M <= 16).
//
// Opt-in gate:
//   GGML_CPU_APPLE_SME2=0 (default OFF; zero behavior change when unset or "0").
//   Set GGML_CPU_APPLE_SME2=1 to route eligible M <= 16 matmuls through
//   Apple Accelerate cblas_sgemm.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
  #ifndef ACCELERATE_NEW_LAPACK
  #define ACCELERATE_NEW_LAPACK
  #endif
  #include <Accelerate/Accelerate.h>
  #include <sys/sysctl.h>
#endif

#if defined(__ARM_NEON)
  #include <arm_neon.h>
#endif

namespace ggml_apple_sme2 {

inline constexpr int kMaxSmallM = 16;

struct AppleArmFeatures {
    bool has_sme = false;
    bool has_sme2 = false;
    bool has_bf16 = false;
};

inline AppleArmFeatures query_apple_features_uncached() {
    AppleArmFeatures f{};
#if defined(__APPLE__)
    auto q = [](const char* name) -> bool {
        int val = 0;
        size_t sz = sizeof(val);
        return (sysctlbyname(name, &val, &sz, nullptr, 0) == 0) && (val != 0);
    };
    f.has_sme = q("hw.optional.arm.FEAT_SME");
    f.has_sme2 = q("hw.optional.arm.FEAT_SME2");
    f.has_bf16 = q("hw.optional.arm.FEAT_BF16");
#endif
    return f;
}

// Runtime detection cached atomically once; always returns false off Apple platforms.
inline bool ggml_apple_has_sme2() {
    static std::atomic<int> cached_state{-1};  // -1 unknown, 0 false, 1 true
    int st = cached_state.load(std::memory_order_relaxed);
    if (st >= 0) {
        return st == 1;
    }
    const bool detected = query_apple_features_uncached().has_sme2;
    cached_state.store(detected ? 1 : 0, std::memory_order_relaxed);
    return detected;
}

// Strict default-OFF environment gate (GGML_CPU_APPLE_SME2=0 by default).
inline bool ggml_apple_sme2_env_enabled() {
    const char* v = std::getenv("GGML_CPU_APPLE_SME2");
    if (!v || !*v) {
        return false;
    }
    return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0);
}

inline void sgemm_nt_ref_fallback(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc) {
    for (int m = 0; m < M; ++m) {
        const float* a_row = A + static_cast<size_t>(m) * static_cast<size_t>(lda);
        float* c_row = C + static_cast<size_t>(m) * static_cast<size_t>(ldc);
        for (int n = 0; n < N; ++n) {
            const float* b_row = B + static_cast<size_t>(n) * static_cast<size_t>(ldb);
#if defined(__ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                acc0 = vfmaq_f32(acc0, vld1q_f32(a_row + k), vld1q_f32(b_row + k));
                acc1 = vfmaq_f32(acc1, vld1q_f32(a_row + k + 4), vld1q_f32(b_row + k + 4));
            }
            float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            for (; k < K; ++k) {
                sum += a_row[k] * b_row[k];
            }
#else
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += a_row[k] * b_row[k];
            }
#endif
            c_row[n] = sum;
        }
    }
}

// Compute row-major C[M, N] = A[M, K] @ B[N, K]^T.
// Uses Apple Accelerate cblas_sgemm only when:
//   - compiled on macOS (__APPLE__),
//   - !force_neon_ref,
//   - GGML_CPU_APPLE_SME2 is enabled (default OFF = 0),
//   - runtime FEAT_SME2 is present,
//   - 1 <= M <= kMaxSmallM (16).
// Otherwise executes the exact portable NEON/scalar fallback.
// Returns true if dispatched to Accelerate SME2, false if fallback ran.
inline bool ggml_apple_sme2_sgemm_smallm(
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    bool force_neon_ref = false) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || lda < K || ldb < K || ldc < N) {
        return false;
    }
#if defined(__APPLE__)
    if (!force_neon_ref && M <= kMaxSmallM && ggml_apple_sme2_env_enabled() && ggml_apple_has_sme2()) {
        if (M == 1) {
            cblas_sgemv(
                CblasRowMajor,
                CblasNoTrans,
                N, K,
                1.0f,
                B, ldb,
                A, 1,
                0.0f,
                C, 1);
        } else {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                M, N, K,
                1.0f,
                A, lda,
                B, ldb,
                0.0f,
                C, ldc);
        }
        return true;
    }
#else
    (void)force_neon_ref;
#endif
    sgemm_nt_ref_fallback(M, N, K, A, lda, B, ldb, C, ldc);
    return false;
}

}  // namespace ggml_apple_sme2
