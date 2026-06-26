#include "locuslib/distance_computer.h"

namespace Locus {

StorageDistanceComputer::StorageDistanceComputer(const VectorStorage &storage)
    : storage_(&storage), query_(nullptr) {}

void StorageDistanceComputer::SetQuery(float_t *query) { query_ = query; }

// L2DistanceComputer
float L2DistanceComputer::Compute(internal_id id) const {
  const float_t *vec = storage_->GetVectorPtr(id);
  return L2Sqr(query_, vec, storage_->GetPaddedDim());
}

float L2DistanceComputer::ComputeSymmetricDist(internal_id vec_a_id,
                                               internal_id vec_b_id) const {
  const float *vec_a = storage_->GetVectorPtr(vec_a_id);
  const float *vec_b = storage_->GetVectorPtr(vec_b_id);
  return L2Sqr(vec_a, vec_b, storage_->GetPaddedDim());
}

void L2DistanceComputer::ComputeBatch(const internal_id *ids, int count,
                                      int batch_size, float *out_dists) const {
  const dim_t pdim = storage_->GetPaddedDim();

  const float_t *bases[16];
  for (int k = 0; k < count; k++) {
    bases[k] = storage_->GetVectorPtr(ids[k]);
  }

  if (count == batch_size) {
    switch (batch_size) {
    case 4:
      L2SqrBatched<4>(query_, bases, pdim, out_dists);
      break;
    case 8:
      L2SqrBatched<8>(query_, bases, pdim, out_dists);
      break;
    case 16:
      L2SqrBatched<16>(query_, bases, pdim, out_dists);
      break;
    default:
      for (int k = 0; k < count; k++)
        out_dists[k] = L2Sqr(query_, bases[k], pdim);
      break;
    }
  } else {
    for (int k = 0; k < count; k++)
      out_dists[k] = L2Sqr(query_, bases[k], pdim);
  }
}

// CosineDistanceComputer
float CosineDistanceComputer::Compute(internal_id id) const {
  const float_t *vec = storage_->GetVectorPtr(id);
  return CosineDistanceNormed(query_, vec, storage_->GetPaddedDim());
}

float CosineDistanceComputer::ComputeSymmetricDist(internal_id vec_a_id,
                                                   internal_id vec_b_id) const {
  const float *vec_a = storage_->GetVectorPtr(vec_a_id);
  const float *vec_b = storage_->GetVectorPtr(vec_b_id);
  return CosineDistanceNormed(vec_a, vec_b, storage_->GetPaddedDim());
}

void CosineDistanceComputer::ComputeBatch(const internal_id *ids, int count,
                                          int batch_size,
                                          float *out_dots) const {
  const dim_t pdim = storage_->GetPaddedDim();

  const float_t *bases[16];
  for (int k = 0; k < count; k++) {
    bases[k] = storage_->GetVectorPtr(ids[k]);
  }

  if (count == batch_size) {
    switch (batch_size) {
    case 4:
      CosineDistanceNormedBatched<4>(query_, bases, pdim, out_dots);
      break;
    case 8:
      CosineDistanceNormedBatched<8>(query_, bases, pdim, out_dots);
      break;
    case 16:
      CosineDistanceNormedBatched<16>(query_, bases, pdim, out_dots);
      break;
    default:
      for (int k = 0; k < count; k++)
        out_dots[k] = CosineDistanceNormed(query_, bases[k], pdim);
      break;
    }
  } else {
    for (int k = 0; k < count; k++)
      out_dots[k] = CosineDistanceNormed(query_, bases[k], pdim);
  }
}

} // namespace Locus
