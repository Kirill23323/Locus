#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <queue>
#include <unordered_set>
#include <vector>

#include "fvecs_loader.h"
#include "locuslib/rnn_descent_flat_index.h"

using namespace Locus;

// ============================================================
// Utils
// ============================================================

template <typename IdType>
double ComputeRecall(const std::vector<IdType> &result_ids,
                     const IVecsDataset &gt, size_t nq, int K) {
  size_t gt_count = std::min(static_cast<size_t>(K), gt.k);
  size_t total_matches = 0;

#pragma omp parallel for reduction(+ : total_matches) schedule(dynamic)
  for (size_t q = 0; q < nq; ++q) {
    std::unordered_set<int> gt_set(gt.data.data() + q * gt.k,
                                   gt.data.data() + q * gt.k + gt_count);

    const IdType *ann = result_ids.data() + q * K;
    for (int i = 0; i < K; ++i) {
      if (gt_set.count(static_cast<int>(ann[i]))) {
        total_matches++;
      }
    }
  }
  return static_cast<double>(total_matches) / (nq * gt_count);
}

template <typename SearchFn>
double BenchmarkSearch(SearchFn search_fn, int warmup_runs = 1,
                       int measure_runs = 3) {
  for (int i = 0; i < warmup_runs; ++i) {
    search_fn();
  }

  std::vector<double> times;
  times.reserve(measure_runs);

  for (int i = 0; i < measure_runs; ++i) {
    auto t1 = std::chrono::high_resolution_clock::now();
    search_fn();
    auto t2 = std::chrono::high_resolution_clock::now();
    times.push_back(std::chrono::duration<double>(t2 - t1).count());
  }

  std::sort(times.begin(), times.end());
  return times[measure_runs / 2];
}

struct BenchResult {
  std::string method;
  int param_value;
  int param_t;
  int param_tau;
  double recall;
  double qps;
  double latency_ms;
};

// ============================================================
// MAIN
// ============================================================

int main() {
#pragma omp parallel
  {
#pragma omp single
    std::cout << "Threads in parallel region = " << omp_get_num_threads()
              << std::endl;
  }

  constexpr int K = 100;
  constexpr int WARMUP_RUNS = 1;
  constexpr int MEASURE_RUNS = 3;

  std::cout << "Loading datasets..." << std::endl;
  auto base = LoadFVecs(
      "benches/datasets/fashion/fashion-mnist-784-euclidean_base.fvecs", 60000);
  auto query = LoadFVecs(
      "benches/datasets/fashion/fashion-mnist-784-euclidean_query.fvecs",
      10000);
  auto gt = LoadIVecs(
      "benches/datasets/fashion/fashion-mnist-784-euclidean_groundtruth.ivecs",
      10000);

  std::cout << "Base: " << base.count << " x " << base.dim << std::endl;
  std::cout << "Queries: " << query.count << std::endl;
  std::cout << "Ground truth k: " << gt.k << std::endl;

  const size_t nq = query.count;

  std::cout << "\n========== BUILDING LOCUS INDEX ==========" << std::endl;

  RNNDescentFlatIndex rnn_index(base.dim, base.count, MetricType::L2, false);

  rnn_index.rnndescent.random_seed = 42;
  rnn_index.rnndescent.S = 16;
  rnn_index.rnndescent.R = 64;
  rnn_index.rnndescent.T1 = 3;
  rnn_index.rnndescent.T2 = 10;
  rnn_index.rnndescent.refine_iters = 0;
  rnn_index.rnndescent.refine_alpha = 1.3f;
  rnn_index.rnndescent.batch_size = 8;
  rnn_index.rnndescent.search_K = 64;
  rnn_index.rnndescent.search_L = 600;
  rnn_index.rnndescent.tau_max = 400;
  rnn_index.rnndescent.t = 500;

  auto build_start = std::chrono::high_resolution_clock::now();
  rnn_index.Add(base.count, base.data.data());
  auto build_end = std::chrono::high_resolution_clock::now();
  double rnn_build_sec =
      std::chrono::duration<double>(build_end - build_start).count();
  std::cout << "Locus Build time: " << rnn_build_sec << " sec" << std::endl;

  std::vector<float> prepared_queries(nq * rnn_index.storage.GetPaddedDim());
  PrepareQueries(query.data.data(), prepared_queries.data(), nq, query.dim,
                 rnn_index.storage.GetPaddedDim(), rnn_index.metric_type,
                 false);

  std::vector<BenchResult> results;

  struct LocusConfig {
    int search_L;
    int t;
    int tau_max;
  };

  std::vector<LocusConfig> locus_configs = {
      {200, 170, 110}, {400, 340, 220},  {600, 510, 330},
      {800, 680, 440}, {1000, 850, 550},
  };

  std::cout << "\n========== LOCUS SEARCH BENCHMARK ==========" << std::endl;
  std::vector<internal_id> rnn_labels_flat(nq * K);
  std::vector<float> rnn_dists_flat(nq * K);

  for (const auto &cfg : locus_configs) {
    rnn_index.rnndescent.search_L = cfg.search_L;
    rnn_index.rnndescent.t = cfg.t;
    rnn_index.rnndescent.tau_max = cfg.tau_max;

    auto search_fn = [&]() {
      rnn_index.Search(nq, prepared_queries.data(), K, rnn_dists_flat.data(),
                       rnn_labels_flat.data());
    };

    double search_sec = BenchmarkSearch(search_fn, WARMUP_RUNS, MEASURE_RUNS);

    std::vector<internal_id> reordered(nq * K);
    for (size_t q = 0; q < nq; ++q) {
      for (int i = 0; i < K; ++i) {
        internal_id id = rnn_labels_flat[q * K + i];
        if (!rnn_index.reorder_map.empty() && id >= 0 &&
            static_cast<size_t>(id) < rnn_index.reorder_map.size()) {
          reordered[q * K + i] = rnn_index.reorder_map[id];
        } else {
          reordered[q * K + i] = id;
        }
      }
    }

    double recall = ComputeRecall(reordered, gt, nq, K);
    double qps = nq / search_sec;
    double latency = search_sec * 1000.0 / nq;

    results.push_back(
        {"Locus", cfg.search_L, cfg.t, cfg.tau_max, recall, qps, latency});

    std::cout << "  search_L=" << std::setw(4) << cfg.search_L
              << " t=" << std::setw(4) << cfg.t << " tau=" << std::setw(3)
              << cfg.tau_max << " | Recall=" << std::fixed
              << std::setprecision(4) << recall << " | QPS=" << std::setw(8)
              << std::setprecision(1) << qps
              << " | Latency=" << std::setprecision(3) << latency << " ms"
              << std::endl;
  }

  std::cout << "\n" << std::string(95, '=') << std::endl;
  std::cout << "COMPARISON TABLE" << std::endl;
  std::cout << std::string(95, '=') << std::endl;
  std::cout << std::left << std::setw(15) << "Method" << std::right
            << std::setw(8) << "Param" << std::setw(6) << "t" << std::setw(6)
            << "tau" << std::setw(12) << "Recall@100" << std::setw(10) << "QPS"
            << std::setw(12) << "Latency(ms)" << std::setw(10) << "Build(s)"
            << std::endl;
  std::cout << std::string(95, '-') << std::endl;

  for (const auto &r : results) {
    std::cout << std::left << std::setw(15) << r.method << std::right
              << std::setw(8) << r.param_value << std::setw(6) << r.param_t
              << std::setw(6) << r.param_tau << std::setw(12) << std::fixed
              << std::setprecision(4) << r.recall << std::setw(10)
              << std::setprecision(1) << r.qps << std::setw(12)
              << std::setprecision(3) << r.latency_ms;

    std::cout << std::setw(10) << std::setprecision(2) << rnn_build_sec;
    std::cout << std::endl;
  }
  std::cout << std::string(95, '=') << std::endl;

  std::ofstream csv("benchmark_results.csv");
  csv << "method,param,t,tau_max,recall,qps,latency_ms,build_sec\n";
  for (const auto &r : results) {
    double build = rnn_build_sec;
    csv << r.method << "," << r.param_value << "," << r.param_t << ","
        << r.param_tau << "," << r.recall << "," << r.qps << "," << r.latency_ms
        << "," << build << "\n";
  }
  csv.close();
  std::cout << "\nResults saved to benchmark_results.csv" << std::endl;

  return 0;
}
