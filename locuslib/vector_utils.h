#pragma once

#include "locuslib/norm_backend.h"
#include "locuslib/vector_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <omp.h>

namespace Locus {

inline dim_t PaddedDimFor(dim_t dim, dim_t simd_width) {
  if (simd_width == 0) {
    return dim;
  }
  return ((dim + simd_width - 1) / simd_width) * simd_width;
}

inline void CopyAndPad(float_t *dst, const float_t *src, dim_t dim,
                       dim_t padded_dim) {
  std::memcpy(dst, src, sizeof(float_t) * dim);
  if (padded_dim > dim) {
    std::memset(dst + dim, 0, sizeof(float_t) * (padded_dim - dim));
  }
}

inline void PrepareQueries(const float *queries, float *out, size_t nq,
                           size_t dim, size_t padded_dim,
                           MetricType metric_type, bool need_normalize) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < nq; ++i) {
    const float *src = queries + i * dim;

    float *dst = out + i * padded_dim;

    std::memset(dst, 0, padded_dim * sizeof(float));

    std::memcpy(dst, src, dim * sizeof(float));

    if (metric_type == MetricType::COSINE && need_normalize == true) {
      NormalizeInplace(dst, padded_dim);
    }
  }
}

} // namespace Locus
