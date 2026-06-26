#include "rnn_descent.h"
#include <cstring>
#include <iostream>
#include <mutex>
#include <omp.h>

namespace Locus {

RNNDescent::RNNDescent(int d) : d(d) {}

void RNNDescent::BuildGraph(DistanceComputer &qdis, int n) {
  ntotal = n;
  GenerateRandomGraph(qdis);

  for (int t1 = 0; t1 < T1; ++t1) {
    for (int t2 = 0; t2 < T2; ++t2) {
      UpdateNeighbors(qdis);
    }
    if (t1 != T1 - 1) {
      AddReverseEdges();
    }
  }

  if (refine_iters > 0) {
    for (int i = 0; i < refine_iters; ++i) {
      RefineNeighbors(qdis, refine_alpha);
    }
  }

#pragma omp parallel for
  for (int u = 0; u < n; u++) {
    auto &pool = graph[u].pool;
    std::sort(pool.begin(), pool.end());
    pool.erase(
        std::unique(pool.begin(), pool.end(),
                    [](Neighbor &a, Neighbor &b) { return a.id == b.id; }),
        pool.end());
  }

  offsets.resize(ntotal + 1);
  offsets[0] = 0;
  for (int u = 0; u < ntotal; ++u) {
    offsets[u + 1] = offsets[u] + static_cast<int>(graph[u].pool.size());
  }

  final_graph.resize(offsets.back(), -1);
  final_graph_weights.resize(offsets.back(), 0);
#pragma omp parallel for
  for (int u = 0; u < n; ++u) {
    auto &pool = graph[u].pool;
    int offset = offsets[u];
    for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
      final_graph[offset + i] = pool[i].id;
      float dist = qdis.ComputeSymmetricDist(u, pool[i].id);
      final_graph_weights[offset + i] = dist;
    }
  }

  std::cout << "knn graph bytes = " << graph.size() * sizeof(Nhood)
            << std::endl;
  std::vector<Nhood>().swap(graph);
  has_built = true;
}

void RNNDescent::Search(DistanceComputer &qdis, int topk, internal_id *indices,
                        float *dists, VisitedTable &vt) const {
  const int L = std::max(search_L, topk);
  std::vector<bool> recent_bad(tau_max, false);
  int bad_count = 0;
  int et_idx = 0;

  auto UpdateEt = [&](int pos) {
    bool is_bad = (pos > t);
    if (recent_bad[et_idx])
      bad_count--;
    recent_bad[et_idx] = is_bad;
    if (is_bad)
      bad_count++;
    et_idx = (et_idx + 1) % tau_max;
  };
  auto CheckEarlyTerm = [&]() { return bad_count >= tau_max; };

  std::vector<Neighbor> Q;
  Q.reserve(L + 1);

  float dist = qdis.Compute(entry_point);
  Q.emplace_back(entry_point, dist, true);
  vt.Set(entry_point);

  internal_id batch_ids[MAX_BATCH_SIZE];
  const float_t *batch_ptrs[MAX_BATCH_SIZE];
  float batch_dists[MAX_BATCH_SIZE];
  int batch_count = 0;

  const int BATCH = batch_size;

  auto ProcessBatch = [&]() {
    if (batch_count == 0)
      return;

    for (int b = 0; b < batch_count; b++)
      PrefetchL1(batch_ptrs[b]);

    if (batch_count == BATCH)
      qdis.ComputeBatch(batch_ids, BATCH, BATCH, batch_dists);
    else {
      for (int b = 0; b < batch_count; b++)
        batch_dists[b] = qdis.Compute(batch_ids[b]);
    }

    for (int b = 0; b < batch_count; b++) {
      float d = batch_dists[b];
      internal_id u = batch_ids[b];

      if ((int)Q.size() < L) {
        auto it = std::lower_bound(Q.begin(), Q.end(), Neighbor(u, d, true));
        int pos = std::distance(Q.begin(), it);
        Q.insert(it, Neighbor(u, d, true));
        UpdateEt(pos);
      } else if (d < Q.back().distance) {
        auto it = std::lower_bound(Q.begin(), Q.end(), Neighbor(u, d, true));
        int pos = std::distance(Q.begin(), it);
        Q.pop_back();
        Q.insert(it, Neighbor(u, d, true));
        UpdateEt(pos);
      } else {
        UpdateEt(L);
      }
    }
    batch_count = 0;
  };

  auto ExpandVertex = [&](int v) {
    int start = offsets[v];
    int end = offsets[v + 1];

    int limit = std::min(end, start + search_K);

    for (int i = start; i < limit; i++) {
      int u = final_graph[i];
      if (!vt.Get(u))
        PrefetchL1(qdis.GetVectorPtr(u));
    }

    for (int i = start; i < limit; i++) {
      int u = final_graph[i];
      if (vt.Get(u))
        continue;
      vt.Set(u);

      batch_ids[batch_count] = u;
      batch_ptrs[batch_count] = qdis.GetVectorPtr(u);
      batch_count++;

      if (batch_count == BATCH)
        ProcessBatch();
    }
  };

  ExpandVertex(entry_point);
  ProcessBatch();

  while (true) {
    int best_idx = -1;
    for (int i = 0; i < (int)Q.size(); i++) {
      if (Q[i].flag) {
        best_idx = i;
        break;
      }
    }
    if (best_idx == -1)
      break;

    Q[best_idx].flag = false;
    int v = Q[best_idx].id;

    ExpandVertex(v);
    ProcessBatch();

    // Early Termination
    if (CheckEarlyTerm())
      break;
  }

  for (int i = 0; i < topk && i < (int)Q.size(); i++) {
    indices[i] = Q[i].id;
    dists[i] = Q[i].distance;
  }
  vt.Advance();
}

void RNNDescent::Reset() {
  has_built = false;
  ntotal = 0;
  final_graph.clear();
  offsets.clear();
  graph.clear();
  final_graph_weights.clear();
}

int RNNDescent::InsertIntoPool(Neighbor *addr, int size,
                               Neighbor nearest_neighbor) const {
  int left = 0;
  int right = size - 1;

  if (addr[left].distance > nearest_neighbor.distance) {
    memmove(&addr[left + 1], &addr[left], (size - left) * sizeof(Neighbor));
    addr[left] = nearest_neighbor;
    return left;
  }
  if (addr[right].distance < nearest_neighbor.distance) {
    addr[size] = nearest_neighbor;
    return size;
  }
  while (left < right - 1) {
    int mid = (left + right) / 2;
    if (addr[mid].distance > nearest_neighbor.distance) {
      right = mid;
    } else {
      left = mid;
    }
  }
  while (left > 0) {
    if (addr[left].distance < nearest_neighbor.distance) {
      break;
    }
    if (addr[left].id == nearest_neighbor.id) {
      return size + 1;
    }
    left--;
  }
  if (addr[left].id == nearest_neighbor.id ||
      addr[right].id == nearest_neighbor.id) {
    memmove(&addr[right + 1], &addr[right], (size - right) * sizeof(Neighbor));
  }
  addr[right] = nearest_neighbor;
  return right;
}

void RNNDescent::GenerateRandomGraph(DistanceComputer &qdis) {
  graph.reserve(ntotal);
  std::mt19937 rng(random_seed * 7777);
  for (int i = 0; i < ntotal; ++i) {
    graph.emplace_back(S);
  }

#pragma omp parallel
  {
    std::mt19937 rng_local(random_seed * 7741 + omp_get_thread_num());
#pragma omp for
    for (int i = 0; i < ntotal; ++i) {
      std::vector<int> tmp(S);
      FillAnArrayWithRandomNums(rng_local, tmp.data(), S, ntotal);
      for (int j = 0; j < S; ++j) {
        int id = tmp[j];
        if (id == i)
          continue;
        float dist = qdis.ComputeSymmetricDist(i, id);
        graph[i].pool.emplace_back(id, dist, true);
      }
      std::make_heap(graph[i].pool.begin(), graph[i].pool.end());
      graph[i].pool.reserve(R * 2);
      // graph[i].pool.reserve(L);
    }
  }
}

void RNNDescent::UpdateNeighbors(DistanceComputer &qdis) {
#pragma omp parallel for schedule(dynamic, 256)
  for (int u = 0; u < ntotal; ++u) {
    auto &nhood = graph[u];
    auto &pool = nhood.pool;
    std::vector<Neighbor> new_pool;
    std::vector<Neighbor> old_pool;

    {
      std::lock_guard<std::mutex> guard(nhood.lock);
      old_pool = pool;
      pool.clear();
    }

    std::sort(old_pool.begin(), old_pool.end());
    old_pool.erase(
        std::unique(old_pool.begin(), old_pool.end(),
                    [](Neighbor &a, Neighbor &b) { return a.id == b.id; }),
        old_pool.end());

    for (auto &&nearest_neighbor : old_pool) {
      bool ok = true;
      for (auto &&other : new_pool) {
        if (!nearest_neighbor.flag && !other.flag)
          continue;
        if (nearest_neighbor.id == other.id) {
          ok = false;
          break;
        }
        float distance =
            qdis.ComputeSymmetricDist(other.id, nearest_neighbor.id);
        if (distance < nearest_neighbor.distance) {
          ok = false;
          InsertNearestNeighbor(other.id, nearest_neighbor.id, distance, true);
          break;
        }
      }
      if (ok) {
        new_pool.emplace_back(nearest_neighbor);
      }
    }

    for (auto &&nearest_neighbor : new_pool) {
      nearest_neighbor.flag = false;
    }

    {
      std::lock_guard<std::mutex> guard(nhood.lock);
      pool.insert(pool.end(), new_pool.begin(), new_pool.end());
    }
  }
}

void RNNDescent::AddReverseEdges() {
  const int N = ntotal;

  std::vector<int> indegree(N, 0);

#pragma omp parallel for schedule(dynamic, 256)
  for (int u = 0; u < N; ++u) {
    const auto &pool = graph[u].pool;
    for (const auto &nn : pool) {
#pragma omp atomic
      indegree[nn.id]++;
    }
  }

  std::vector<int> offset(N + 1, 0);
  for (int i = 0; i < N; ++i)
    offset[i + 1] = offset[i] + indegree[i];

  const int M = offset[N];

  std::vector<Neighbor> reverse_edges(M);
  std::vector<int> cursor = offset;

#pragma omp parallel for schedule(dynamic, 256)
  for (int u = 0; u < N; ++u) {
    const auto &pool = graph[u].pool;
    for (const auto &nn : pool) {
      int v = nn.id;
      int pos;
#pragma omp atomic capture
      pos = cursor[v]++;
      reverse_edges[pos] = {u, nn.distance, nn.flag};
    }
  }

#pragma omp parallel for schedule(dynamic, 256)
  for (int u = 0; u < N; ++u) {
    auto &pool = graph[u].pool;
    for (auto &nn : pool)
      nn.flag = true;

    int begin = offset[u];
    int end = offset[u + 1];

    for (int i = begin; i < end; ++i)
      pool.push_back(reverse_edges[i]);

    std::sort(pool.begin(), pool.end());
    pool.erase(std::unique(pool.begin(), pool.end(),
                           [](const Neighbor &a, const Neighbor &b) {
                             return a.id == b.id;
                           }),
               pool.end());

    if (pool.size() > static_cast<size_t>(R))
      pool.resize(R);

    pool.shrink_to_fit();
  }
}

void RNNDescent::InsertNearestNeighbor(int id, int nn_id, float distance,
                                       bool flag) {
  auto &nhood = graph[id];
  {
    std::lock_guard<std::mutex> guard(nhood.lock);
    nhood.pool.emplace_back(nn_id, distance, flag);
  }
}

void RNNDescent::RefineNeighbors(DistanceComputer &qdis, float alpha) {
  const int max_candidates = std::min(200, R * 2);
  const int expand_k = std::min(16, R / 2);

#pragma omp parallel
  {
    std::vector<Neighbor> local_cands;
    std::vector<int> hop1_ids;
    std::vector<int> hop2_raw;

    local_cands.reserve(max_candidates);
    hop1_ids.reserve(128);
    hop2_raw.reserve(max_candidates);

#pragma omp for schedule(dynamic, 256)
    for (int u = 0; u < ntotal; ++u) {
      auto &pool = graph[u].pool;
      if (pool.empty())
        continue;

      local_cands.clear();
      hop1_ids.clear();
      hop2_raw.clear();

      for (const auto &n1 : pool) {
        hop1_ids.push_back(n1.id);
        local_cands.push_back(n1);
      }
      std::sort(hop1_ids.begin(), hop1_ids.end());

      for (const auto &n1 : pool) {
        int v = n1.id;
        std::lock_guard<std::mutex> guard(graph[v].lock);
        int limit = std::min(static_cast<int>(graph[v].pool.size()), expand_k);
        for (int i = 0; i < limit; ++i) {
          int w = graph[v].pool[i].id;
          if (w != u) {
            hop2_raw.push_back(w);
          }
        }
      }

      std::sort(hop2_raw.begin(), hop2_raw.end());
      auto last = std::unique(hop2_raw.begin(), hop2_raw.end());
      hop2_raw.erase(last, hop2_raw.end());

      for (int w : hop2_raw) {
        if (w < 0 || w >= ntotal)
          continue;
        if (std::binary_search(hop1_ids.begin(), hop1_ids.end(), w)) {
          continue;
        }
        float dist = qdis.ComputeSymmetricDist(u, w);
        local_cands.emplace_back(w, dist, true);
      }

      if (local_cands.size() > static_cast<size_t>(max_candidates)) {
        std::nth_element(local_cands.begin(),
                         local_cands.begin() + max_candidates,
                         local_cands.end());
        local_cands.resize(max_candidates);
        std::sort(local_cands.begin(), local_cands.end());
      } else {
        std::sort(local_cands.begin(), local_cands.end());
      }

      std::vector<Neighbor> selected;
      selected.reserve(pool.size());

      for (const auto &cand : local_cands) {
        if (cand.id < 0 || cand.id >= ntotal)
          continue;
        bool keep = true;
        for (const auto &sel : selected) {
          if (sel.id < 0 || sel.id >= ntotal)
            continue;
          float dist_v_w = qdis.ComputeSymmetricDist(cand.id, sel.id);
          if (cand.distance >= alpha * dist_v_w) {
            keep = false;
            break;
          }
        }
        if (keep) {
          selected.push_back(cand);
          if (selected.size() >= static_cast<size_t>(R)) {
            break;
          }
        }
      }

      pool = std::move(selected);
      pool.shrink_to_fit();
    }
  }
}

} // namespace Locus
