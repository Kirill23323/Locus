#pragma once

#include "locuslib/base_index.h"
#include "locuslib/distance_computer.h"
#include "locuslib/neighbor.h"
#include "locuslib/vector_types.h"
#include "locuslib/visited_table.h"

#include <algorithm>
#include <random>
#include <vector>

namespace Locus {

constexpr int MAX_BATCH_SIZE = 16;

struct RNNDescent {

  using KNNGraph = std::vector<Nhood>;

  explicit RNNDescent(int d);
  ~RNNDescent() = default;

  void BuildGraph(DistanceComputer &qdis, int n);
  void Search(DistanceComputer &qdis, int topk, internal_id *indices,
              float *dists, VisitedTable &vt) const;
  void Reset();

  bool has_built = false;
  int T1 = 4;        // outer iterations
  int T2 = 15;       // inner iterations
  int S = 16;        // initial graph degree
  int R = 96;        // max degree after refinement
  int search_L = 0;  // candidate pool size in search (0 = auto)
  int search_K = 64; // dynamic out-degree limitation in search
  int random_seed = 2026;
  int d;     // dimensionality
  int tau_max = 30;
  int t = 30;
  int refine_iters = 0; // Number of refinement iterations (0 = disabled, 1-2 for GloVe)
  float refine_alpha = 1.2f; // RNG relaxation factor (1.0 = strict RNG, >1.0 =
                             // bridge preserving)
  int entry_point = 0;       // entry point
  int batch_size = 8;

  int InsertIntoPool(Neighbor *addr, int size, Neighbor nearest_neighbor) const;
  void GenerateRandomGraph(DistanceComputer &qdis);
  void UpdateNeighbors(DistanceComputer &qdis);
  void AddReverseEdges();
  void InsertNearestNeighbor(int id, int nn_id, float distance, bool flag);
  void RefineNeighbors(DistanceComputer &qdis, float alpha);

  int ntotal = 0;
  KNNGraph graph;
  std::vector<int> final_graph;
  std::vector<int> offsets;
  std::vector<float> final_graph_weights;
};

} // namespace Locus
