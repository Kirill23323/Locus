#pragma once
#include "locuslib/vector_storage.h"
#include "locuslib/vector_types.h"

#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace Locus {

struct BaseIndex {

  BaseIndex(dim_t dim, std::size_t max_elements, MetricType metric_type,
            bool need_normalize)
      : dim(dim), storage(dim, max_elements, metric_type, need_normalize),
        metric_type(metric_type), ntotal(0), is_trained(false) {}

  virtual ~BaseIndex() = default;

  virtual void Add(size_t n, const float_t *vecs_data) = 0;

  virtual void Reset() = 0;

  virtual void Train(size_t n, const float *x) = 0;

  virtual void Search(size_t nq, const float_t *queries, size_t k,
                      float_t *distances, internal_id *labels) const = 0;

  dim_t dim;
  VectorStorage storage;
  size_t ntotal;
  bool is_trained;
  MetricType metric_type;
};

} // namespace Locus
