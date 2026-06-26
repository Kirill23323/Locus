#pragma once

#include <stdint.h>
#include <unordered_set>
#include <vector>

#include "locuslib/prefetch.h"

namespace Locus {

/// A fast, reusable Visited Set for graph search algorithms.
struct VisitedTable {

  static constexpr size_t threshold_size_for_hashset_mode = 500000;

  explicit VisitedTable(size_t size);

  /// set flag #no to true, return whether this changed it.
  bool Set(size_t no);

  /// get flag #no
  bool Get(size_t no) const;

  void Prefetch(size_t no) const;

  /// reset all flags to false
  void Advance();

private:
  std::vector<uint8_t> visited;
  std::unordered_set<size_t> visited_set;
  uint8_t visno;
};

} // namespace Locus
