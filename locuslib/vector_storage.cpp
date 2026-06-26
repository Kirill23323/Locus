#include "vector_storage.h"
#include <iostream>
#include <omp.h>

namespace Locus {

// VectorStorage

VectorStorage::VectorStorage(dim_t dim, std::size_t max_elements,
                             MetricType metric_type, bool need_normalize,
                             dim_t simd_width)
    : dim_{dim}, max_elements_{max_elements}, metric_type_{metric_type},
      need_normalize_{need_normalize},
      simd_width_{simd_width ? simd_width : DetectSimdWidth()},
      padded_dim_{PaddedDimFor(dim, simd_width_)}, data_{nullptr},
      occupied_(max_elements, 0) {

  if (max_elements > 0) {
    const std::size_t total_size =
        max_elements_ * padded_dim_ * sizeof(float_t);
    data_ = static_cast<float_t *>(AlignedMalloc(total_size, 64));
    if (!data_) {
      throw std::bad_alloc();
    }
  }
}

VectorStorage::~VectorStorage() {
  if (data_) {
    AlignedFree(data_);
    data_ = nullptr;
  }
}

void VectorStorage::AddVector(internal_id id, const float_t *vector_data) {
  if (id < 0 || static_cast<std::size_t>(id) >= max_elements_) {
    throw std::out_of_range("Vector id out of range");
  }
  if (!vector_data) {
    throw std::invalid_argument("Null pointer for vector data");
  }
  WriteVectorInternal(id, vector_data);
  occupied_[id] = 1;
}

void VectorStorage::AddBatch(internal_id start_id,
                             const float_t *contiguous_data, std::size_t N) {
  if (N == 0) {
    return;
  }
  if (!contiguous_data) {
    throw std::invalid_argument("Null pointer for vector data");
  }
  if (start_id < 0 || static_cast<std::size_t>(start_id) + N > max_elements_) {
    throw std::out_of_range("Batch ids out of range");
  }

#pragma omp parallel for schedule(static)
  for (std::size_t i = 0; i < N; ++i) {
    internal_id id = start_id + static_cast<internal_id>(i);
    const float_t *src = contiguous_data + i * dim_;
    WriteVectorInternal(id, src);
  }

  for (std::size_t i = 0; i < N; ++i) {
    occupied_[start_id + static_cast<internal_id>(i)] = 1;
  }
}

const float_t *VectorStorage::GetVectorPtr(internal_id id) const {
  if (!HasId(id)) {
    throw std::out_of_range("Vector id not found");
  }
  return data_ + OffsetFor(id);
}

bool VectorStorage::HasId(internal_id id) const {
  return (id >= 0 && static_cast<std::size_t>(id) < max_elements_ &&
          occupied_[id]);
}

void VectorStorage::ReplaceDataBlock(
    float_t *new_data, std::vector<uint8_t> new_occupied) noexcept {

  if (data_) {
    AlignedFree(data_);
  }
  data_ = new_data;
  occupied_.swap(new_occupied);
}

void VectorStorage::WriteVectorInternal(internal_id id, const float_t *src) {
  const std::size_t offset = OffsetFor(id);
  float_t *dst = data_ + offset;

  // Copy and pad the vector
  CopyAndPad(dst, src, dim_, padded_dim_);

  // Normalize vector in storage
  if (metric_type_ == MetricType::COSINE && need_normalize_ == true) {
    NormalizeInplace(dst, padded_dim_);
  }
}

} // namespace Locus
