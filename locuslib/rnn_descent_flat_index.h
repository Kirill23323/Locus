#pragma once

#include "locuslib/base_index.h"
#include "locuslib/distance_computer.h"
#include "locuslib/interrupt_callback.h"
#include "locuslib/rnn_descent.h"
#include "locuslib/vector_storage.h"
#include "locuslib/vector_types.h"
#include "locuslib/visited_table.h"

#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace Locus {

struct RNNDescentFlatIndex : public BaseIndex {

  RNNDescentFlatIndex(dim_t dim, std::size_t max_elements,
                      MetricType metric_type, bool need_normalize);

  void Add(size_t n, const float_t *vecs_data) override;
  void Reset() override;
  void Train(size_t n, const float *x) override;

  void Search(size_t nq, const float_t *queries, size_t k, float_t *distances,
              internal_id *labels) const override;

  void GraphNodeReordering(int entry_node);
  void ApplyReorderingChanges(const std::vector<int> &S);
  std::vector<int> BuildUndirectedPrimMST(int root);

  RNNDescent rnndescent;
  std::vector<int> reorder_map;
};

} // namespace Locus
