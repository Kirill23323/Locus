#pragma once

#include "locuslib/vector_storage.h"
#include "locuslib/vector_types.h"

#include <algorithm>
#include <mutex>
#include <random>
#include <vector>

namespace Locus {

using LockGuard = std::lock_guard<std::mutex>;

struct Neighbor {
  Neighbor();
  Neighbor(int id, float distance, bool flag);

  bool operator<(const Neighbor &other);

  int id;
  float distance;
  bool flag;
};

inline void FillAnArrayWithRandomNums(std::mt19937 &rng, int *addr,
                                      const int size, const int N) {

  if (size < 0) {
    throw std::invalid_argument("Invalid size/N: size is negative");
  }

  if (size == 0) {
    return;
  }

  if (size > N) {
    return;
  }

  if (size == N) {
    for (int i = 0; i < size; ++i) {
      addr[i] = i;
    }
    // Fisher-Yates shuffle
    for (int i = size - 1; i > 0; --i) {
      std::uniform_int_distribution<int> dist(0, i);
      int j = dist(rng);
      std::swap(addr[i], addr[j]);
    }
    return;
  }

  for (int i = 0; i < size; ++i) {
    addr[i] = rng() % (N - size);
  }
  std::sort(addr, addr + size);
  for (int i = 1; i < size; ++i) {
    if (addr[i] <= addr[i - 1]) {
      addr[i] = addr[i - 1] + 1;
    }
  }
  int off = rng() % N;
  for (int i = 0; i < size; ++i) {
    addr[i] = (addr[i] + off) % N;
  }
}

struct Nhood {
  std::mutex lock;
  std::vector<Neighbor> pool; // candidate pool (a max heap)
  int M;                      // number of new neighbors to be operated
  size_t max_pool_size;

  Nhood();
  Nhood(int s);
  Nhood &operator=(const Nhood &other);
  Nhood(const Nhood &other);

  void Insert(int id, float dist);
};

} // namespace Locus
