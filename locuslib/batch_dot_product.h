#pragma once

#include "locuslib/dot_product.h"
#include "locuslib/vector_types.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__SSE__) || defined(__SSE2__)
#include <emmintrin.h>
#include <xmmintrin.h>
#endif

namespace Locus {

#if defined(__AVX2__)
inline float hsum256_dot(__m256 v) noexcept {
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 lo = _mm256_castps256_ps128(v);

  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);

  return _mm_cvtss_f32(sum);
}
#endif

#if defined(__AVX2__)

template <int BATCH>
inline void DotBatchedAvx2(const float_t *q, const float_t *const *bases,
                           dim_t padded_dim, float *out_dots) noexcept {
  __m256 acc[BATCH];

#pragma unroll
  for (int k = 0; k < BATCH; ++k)
    acc[k] = _mm256_setzero_ps();

  for (dim_t i = 0; i < padded_dim; i += 8) {
    __m256 vq = _mm256_loadu_ps(q + i);

#pragma unroll
    for (int k = 0; k < BATCH; ++k) {
      __m256 vb = _mm256_loadu_ps(bases[k] + i);

      acc[k] = _mm256_fmadd_ps(vq, vb, acc[k]);
    }
  }

#pragma unroll
  for (int k = 0; k < BATCH; ++k) {
    out_dots[k] = hsum256_dot(acc[k]);
  }
}

#endif

#if defined(__SSE__) || defined(__SSE2__)

template <int BATCH>
inline void DotBatchedSse(const float_t *q, const float_t *const *bases,
                          dim_t padded_dim, float *out_dots) noexcept {
  __m128 acc[BATCH];

#pragma unroll
  for (int k = 0; k < BATCH; ++k)
    acc[k] = _mm_setzero_ps();

  for (dim_t i = 0; i < padded_dim; i += 4) {
    __m128 vq = _mm_loadu_ps(q + i);

#pragma unroll
    for (int k = 0; k < BATCH; ++k) {
      __m128 vb = _mm_loadu_ps(bases[k] + i);

      acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(vq, vb));
    }
  }

#pragma unroll
  for (int k = 0; k < BATCH; ++k) {
    out_dots[k] = ReduceM128ToFloatPortable(acc[k]);
  }
}

#endif

template <int BATCH>
inline void DotBatched(const float_t *q, const float_t *const *bases,
                       dim_t padded_dim, float *out_dots) noexcept {
#if defined(__AVX2__)

  if (padded_dim % 8 == 0) {
    DotBatchedAvx2<BATCH>(q, bases, padded_dim, out_dots);

    return;
  }

#endif

#if defined(__SSE__) || defined(__SSE2__)

  if (padded_dim % 4 == 0) {
    DotBatchedSse<BATCH>(q, bases, padded_dim, out_dots);

    return;
  }

#endif

  for (int k = 0; k < BATCH; ++k) {
    out_dots[k] = DotRef(q, bases[k], padded_dim);
  }
}

} // namespace Locus
