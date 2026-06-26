#include "locuslib/neighbor.h"

namespace Locus {

// Neighbor

Neighbor::Neighbor() : id(0), distance(0.0f), flag(false) {}

Neighbor::Neighbor(int id, float distance, bool flag)
    : id(id), distance(distance), flag(flag) {}

bool Neighbor::operator<(const Neighbor &other) {
  return distance < other.distance;
}

// Nhood

Nhood::Nhood() : M(0), max_pool_size(0), pool() {}

Nhood::Nhood(int s) : M(s), max_pool_size(std::max(64, s * 2)), pool() {

  pool.reserve(max_pool_size);
}

Nhood::Nhood(const Nhood &other)
    : M(other.M), max_pool_size(other.max_pool_size), pool(other.pool) {}

Nhood &Nhood::operator=(const Nhood &other) {
  if (this != &other) {
    M = other.M;
    max_pool_size = other.max_pool_size;
    pool = other.pool;
  }
  return *this;
}

void Nhood::Insert(int id, float dist) {
  LockGuard guard(lock);

  for (size_t i = 0; i < pool.size(); ++i) {
    if (id == pool[i].id)
      return;
  }

  if (pool.size() < max_pool_size) {
    pool.emplace_back(id, dist, true);
    std::push_heap(pool.begin(), pool.end());
    return;
  }

  if (pool.empty() || dist >= pool.front().distance) {
    return;
  }

  std::pop_heap(pool.begin(), pool.end());
  pool.back() = Neighbor(id, dist, true);
  std::push_heap(pool.begin(), pool.end());
}

} // namespace Locus
