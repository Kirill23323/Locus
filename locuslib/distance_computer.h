#pragma once

#include "locuslib/batch_distance_l2.h"
#include "locuslib/batch_dot_product.h"
#include "locuslib/distance_cosine.h"
#include "locuslib/distance_l2.h"
#include "locuslib/dot_product.h"
#include "locuslib/vector_storage.h"
#include "locuslib/vector_types.h"

namespace Locus {

class DistanceComputer {
public:
  virtual ~DistanceComputer() = default;
  virtual void SetQuery(float_t *query) = 0;
  virtual float Compute(internal_id id) const = 0;
  virtual float ComputeSymmetricDist(internal_id vec_a_id,
                                     internal_id vec_b_id) const = 0;
  virtual void ComputeBatch(const internal_id *ids, int count, int batch_size,
                            float *out_dists) const = 0;
  virtual const float_t *GetVectorPtr(internal_id id) const = 0;
};

class StorageDistanceComputer : public DistanceComputer {
public:
  explicit StorageDistanceComputer(const VectorStorage &storage);
  void SetQuery(float_t *query) override;

  float Compute(internal_id id) const override = 0;
  float ComputeSymmetricDist(internal_id vec_a_id,
                             internal_id vec_b_id) const override = 0;
  void ComputeBatch(const internal_id *ids, int count, int batch_size,
                    float *out_dists) const override = 0;

  const float_t *GetVectorPtr(internal_id id) const override {
    return storage_->GetVectorPtr(id);
  }

protected:
  const VectorStorage *storage_;
  float_t *query_;
};

class L2DistanceComputer : public StorageDistanceComputer {
public:
  using StorageDistanceComputer::StorageDistanceComputer;

  float Compute(internal_id id) const override;
  float ComputeSymmetricDist(internal_id vec_a_id,
                             internal_id vec_b_id) const override;
  void ComputeBatch(const internal_id *ids, int count, int batch_size,
                    float *out_dists) const override;
};

class CosineDistanceComputer : public StorageDistanceComputer {
public:
  using StorageDistanceComputer::StorageDistanceComputer;

  float Compute(internal_id id) const override;
  float ComputeSymmetricDist(internal_id vec_a_id,
                             internal_id vec_b_id) const override;
  void ComputeBatch(const internal_id *ids, int count, int batch_size,
                    float *out_dots) const override;
};

} // namespace Locus
