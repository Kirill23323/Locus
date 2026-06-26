#pragma once

#include "locuslib/aligned_alloc.h"
#include "locuslib/norm_backend.h"
#include "locuslib/vector_types.h"
#include "locuslib/vector_utils.h"

#include <stdexcept>
#include <vector>

namespace Locus {

inline dim_t DetectSimdWidth() noexcept {
#if defined(__AVX512F__)
  return 16; // 512-bit → 16 float
#elif defined(__AVX2__)
  return 8; // 256-bit → 8 float
#elif defined(__SSE__) || defined(__SSE2__)
  return 4; // 128-bit → 4 float
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
  return 4; // NEON 128-bit
#else
  return 1; // fallback
#endif
}

class VectorStorage {
public:
  VectorStorage(dim_t dim, std::size_t max_elements, MetricType metric_type,
                bool need_normalize, dim_t simd_width = 0);
  ~VectorStorage();

  VectorStorage(const VectorStorage &) = delete;
  VectorStorage &operator=(const VectorStorage &) = delete;
  VectorStorage(VectorStorage &&) = delete;
  VectorStorage &operator=(VectorStorage &&) = delete;

  void AddVector(internal_id id, const float_t *vector_data);
  void AddBatch(internal_id start_id, const float_t *contiguous_data,
                std::size_t N);

  const float_t *GetVectorPtr(internal_id id) const;

  dim_t GetDim() const noexcept { return dim_; }
  dim_t GetPaddedDim() const noexcept { return padded_dim_; }
  MetricType GetMetricType() const noexcept { return metric_type_; }
  std::size_t GetCapacity() const noexcept { return max_elements_; }
  const std::vector<uint8_t> &GetOccupied() const noexcept { return occupied_; }
  bool HasId(internal_id id) const;
  void ReplaceDataBlock(float_t *new_data,
                        std::vector<uint8_t> new_occupied) noexcept;

private:
  inline std::size_t OffsetFor(internal_id id) const noexcept {
    return static_cast<std::size_t>(id) * static_cast<std::size_t>(padded_dim_);
  }

  void WriteVectorInternal(internal_id id, const float_t *src);

  dim_t dim_;
  std::size_t max_elements_;
  dim_t simd_width_;
  dim_t padded_dim_;
  float_t *data_;
  std::vector<uint8_t> occupied_;
  MetricType metric_type_;
  bool need_normalize_;
};

} // namespace Locus
