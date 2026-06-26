#pragma once

#include "locuslib/batch_dot_product.h"
#include "locuslib/dot_product.h"
#include "locuslib/norm_backend.h"
#include "locuslib/vector_types.h"

#include <cassert>

namespace Locus {

// cosine for normalized vectors

inline float CosineDistanceNormed(const float_t *a_norm, const float_t *b_norm,
                                  dim_t padded_dim) noexcept {
  float dot = Dot(a_norm, b_norm, padded_dim);
  return 1.0f - dot;
}

// cosine for NOT normalized

inline float CosineDistanceWithNorms(const float_t *a, const float_t *b,
                                     float norm_a, float norm_b,
                                     dim_t padded_dim) noexcept {
#ifdef KBEST_ENABLE_CHECKS
  assert(norm_a > 0.0f);
  assert(norm_b > 0.0f);
#endif

  float dot = Dot(a, b, padded_dim);
  float denom = norm_a * norm_b;
  if (denom <= 1e-12f)
    denom = 1e-12f;

  return 1.0f - (dot / denom);
}

// convenience wrapper

inline float cosine_distance_auto(const float_t *a, const float_t *b, dim_t dim,
                                  dim_t padded_dim) noexcept {
  float norm_a = ComputeNorm(a, dim);
  float norm_b = ComputeNorm(b, dim);

  return CosineDistanceWithNorms(a, b, norm_a, norm_b, padded_dim);
}

template <int BATCH>
inline void CosineDistanceNormedBatched(const float_t *q_norm,
                                        const float_t *const *bases_norm,
                                        dim_t padded_dim,
                                        float *out_dists) noexcept {
  float dots[BATCH];
  DotBatched<BATCH>(q_norm, bases_norm, padded_dim, dots);

  // Cosine distance = 1 - dot
  for (int k = 0; k < BATCH; ++k) {
    out_dists[k] = 1.0f - dots[k];
  }
}

} // namespace Locus
