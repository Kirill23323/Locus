#include "locuslib/rnn_descent_flat_index.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>

namespace Locus {

// RNNDescentFlatIndex

RNNDescentFlatIndex::RNNDescentFlatIndex(dim_t dim, std::size_t max_elements,
                                         MetricType metric_type,
                                         bool need_normalize)
    : BaseIndex(dim, max_elements, metric_type, need_normalize),
      rnndescent(dim), reorder_map() {}

void RNNDescentFlatIndex::Add(size_t n, const float_t *vecs_data) {
  storage.AddBatch(0, vecs_data, n);
  ntotal = n;

  std::unique_ptr<DistanceComputer> qdis;
  switch (metric_type) {
  case MetricType::L2:
    qdis = std::make_unique<L2DistanceComputer>(storage);
    break;
  case MetricType::COSINE:
    qdis = std::make_unique<CosineDistanceComputer>(storage);
    break;
  default:
    throw std::runtime_error("Unsupported metric");
  }

  rnndescent.BuildGraph(*qdis, ntotal);

  int best_entry = 0;
  size_t max_degree = 0;
  for (int i = 0; i < ntotal; ++i) {
    size_t deg = rnndescent.offsets[i + 1] - rnndescent.offsets[i];
    if (deg > max_degree) {
      max_degree = deg;
      best_entry = i;
    }
  }
  rnndescent.entry_point = best_entry;
  std::cout << "Graph center found (max degree " << max_degree
            << ") at index: " << best_entry << std::endl;

  GraphNodeReordering(best_entry);

  rnndescent.entry_point = 0;
}

void RNNDescentFlatIndex::Reset() { ntotal = 0; }

void RNNDescentFlatIndex::Train(size_t n, const float *x) {
  // since it's a flat index we don't do anything
  is_trained = true;
}

void RNNDescentFlatIndex::Search(size_t nq, const float_t *queries, size_t k,
                                 float_t *distances,
                                 internal_id *labels) const {
  if (ntotal == 0) {
    throw std::runtime_error("Index is empty");
  }

#pragma omp parallel
  {
    VisitedTable vt(ntotal);
    L2DistanceComputer l2(storage);
    CosineDistanceComputer cos(storage);

#pragma omp for schedule(dynamic, 64)
    for (size_t i = 0; i < nq; ++i) {
      const float *q = queries + i * storage.GetPaddedDim();

      if (metric_type == MetricType::L2) {
        l2.SetQuery((float *)q);
        rnndescent.Search(static_cast<DistanceComputer &>(l2), k,
                          labels + i * k, distances + i * k, vt);
      } else {
        cos.SetQuery((float *)q);
        rnndescent.Search(static_cast<DistanceComputer &>(cos), k,
                          labels + i * k, distances + i * k, vt);
      }

      if (i % 100 == 0) {
        InterruptCallback::Check();
      }
    }
  }
}

std::vector<int> RNNDescentFlatIndex::BuildUndirectedPrimMST(int root) {
  if (ntotal == 0) {
    throw std::runtime_error("Graph is empty");
  }

  std::vector<std::vector<std::pair<int, float>>> undirected_adj(ntotal);

  for (int u = 0; u < ntotal; ++u) {
    for (int i = rnndescent.offsets[u]; i < rnndescent.offsets[u + 1]; ++i) {
      int v = rnndescent.final_graph[i];
      float w = rnndescent.final_graph_weights[i];

      undirected_adj[u].emplace_back(v, w);
      undirected_adj[v].emplace_back(u, w);
    }
  }

#pragma omp parallel for schedule(dynamic, 256)
  for (int v = 0; v < ntotal; ++v) {
    auto &neighbors = undirected_adj[v];

    std::sort(neighbors.begin(), neighbors.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });

    std::vector<std::pair<int, float>> unique_neighbors;
    unique_neighbors.reserve(neighbors.size());

    for (size_t i = 0; i < neighbors.size(); ++i) {
      if (unique_neighbors.empty() ||
          unique_neighbors.back().first != neighbors[i].first) {
        unique_neighbors.push_back(neighbors[i]);
      } else {
        unique_neighbors.back().second =
            std::min(unique_neighbors.back().second, neighbors[i].second);
      }
    }

    undirected_adj[v] = std::move(unique_neighbors);
  }

  std::vector<int> parent(ntotal, -1);
  std::vector<float> min_dist(ntotal, std::numeric_limits<float>::infinity());
  std::vector<bool> in_mst(ntotal, false);

  using Edge = std::pair<float, int>;
  std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> pq;

  min_dist[root] = 0.0f;
  pq.push({0.0f, root});

  while (!pq.empty()) {
    auto [dist, u] = pq.top();
    pq.pop();

    if (in_mst[u])
      continue;
    in_mst[u] = true;

    for (auto &[v, w] : undirected_adj[u]) {
      if (!in_mst[v] && w < min_dist[v]) {
        min_dist[v] = w;
        parent[v] = u;
        pq.push({w, v});
      }
    }
  }

  int reachable_count = 0;
  for (int v = 0; v < ntotal; ++v) {
    if (in_mst[v])
      reachable_count++;
  }

  if (reachable_count < ntotal) {
    std::cout << "Warning: Only " << reachable_count << " of " << ntotal
              << " vertices are reachable from root " << root << std::endl;

    for (int v = 0; v < ntotal; ++v) {
      if (!in_mst[v]) {
        parent[v] = root;
      }
    }
  }

  return parent;
}

void RNNDescentFlatIndex::ApplyReorderingChanges(const std::vector<int> &S) {

  if (ntotal == 0)
    return;
  if (rnndescent.offsets.size() != static_cast<std::size_t>(ntotal) + 1) {
    throw std::invalid_argument("offsets size mismatch");
  }
  if (storage.GetCapacity() < static_cast<std::size_t>(ntotal)) {
    throw std::invalid_argument("VectorStorage capacity too small");
  }

  // invS[old_id] = new_pos (O(N))
  std::vector<int> invS(ntotal);
  for (int i = 0; i < ntotal; ++i) {
    if (S[i] < 0 || S[i] >= ntotal) {
      throw std::out_of_range("Invalid permutation S");
    }
    invS[S[i]] = i;
  }

  const dim_t padded_dim = storage.GetPaddedDim();
  const std::size_t vec_bytes =
      static_cast<std::size_t>(padded_dim) * sizeof(float_t);
  const std::size_t total_vec_bytes =
      static_cast<std::size_t>(ntotal) * vec_bytes;

  float_t *new_data =
      static_cast<float_t *>(AlignedMalloc(total_vec_bytes, 64));
  if (!new_data)
    throw std::bad_alloc();
  std::vector<uint8_t> new_occupied(ntotal, 0);

  bool data_owned = false;
  try {
#pragma omp parallel for schedule(static)
    for (int new_pos = 0; new_pos < ntotal; ++new_pos) {
      const int old_id = S[new_pos];
      const float_t *src = storage.GetVectorPtr(old_id);
      PrefetchL1(src);
      float_t *dst = new_data + static_cast<std::size_t>(new_pos) * padded_dim;
      std::memcpy(dst, src, vec_bytes);
      new_occupied[new_pos] = storage.GetOccupied()[old_id];
    }
    data_owned = true;

    // CSR change
    std::vector<int> new_offsets(ntotal + 1);
    new_offsets[0] = 0;
    for (int i = 0; i < ntotal; ++i) {
      int old_id = S[i];
      int deg = rnndescent.offsets[old_id + 1] - rnndescent.offsets[old_id];
      new_offsets[i + 1] = new_offsets[i] + deg;
    }

    const int total_edges = new_offsets.back();
    std::vector<int> new_graph(total_edges);
    std::vector<float> new_weights(total_edges);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < ntotal; ++i) {
      int old_id = S[i];
      int start = rnndescent.offsets[old_id];
      int end = rnndescent.offsets[old_id + 1];
      int dst_start = new_offsets[i];

      for (int j = start; j < end; ++j) {
        int old_neighbor = rnndescent.final_graph[j];
        new_graph[dst_start] = invS[old_neighbor];
        new_weights[dst_start] = rnndescent.final_graph_weights[j];
        ++dst_start;
      }
    }

    storage.ReplaceDataBlock(new_data, std::move(new_occupied));
    rnndescent.offsets.swap(new_offsets);
    rnndescent.final_graph.swap(new_graph);
    rnndescent.final_graph_weights.swap(new_weights);
    reorder_map = S;

  } catch (...) {
    if (data_owned) {
      AlignedFree(new_data);
    }
    throw;
  }
}

void RNNDescentFlatIndex::GraphNodeReordering(int entry_node) {

  auto parent = BuildUndirectedPrimMST(entry_node);

  std::vector<std::vector<int>> children(ntotal);
  for (int v = 0; v < ntotal; ++v) {
    if (parent[v] != -1) {
      children[parent[v]].push_back(v);
    }
  }

  std::vector<int> met(ntotal, 1);
  std::vector<int> order;
  order.reserve(ntotal);
  std::vector<int> stack = {entry_node};
  std::vector<bool> seen(ntotal, false);
  seen[entry_node] = true;
  while (!stack.empty()) {
    int u = stack.back();
    stack.pop_back();
    order.push_back(u);
    for (int ch : children[u]) {
      if (!seen[ch]) {
        seen[ch] = true;
        stack.push_back(ch);
      }
    }
  }
  for (int i = (int)order.size() - 1; i >= 0; --i) {
    int u = order[i];
    if (parent[u] != -1) {
      met[parent[u]] += met[u];
    }
  }

  std::priority_queue<std::pair<int, int>> pq;
  pq.push({met[entry_node], entry_node});

  std::vector<int> S;
  S.reserve(ntotal);

  while (!pq.empty()) {
    auto [m, u] = pq.top();
    pq.pop();
    S.push_back(u);

    for (int v : children[u]) {
      pq.push({met[v], v});
    }
  }

  ApplyReorderingChanges(S);
}

} // namespace Locus
