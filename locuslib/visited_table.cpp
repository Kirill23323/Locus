#include "visited_table.h"
#include <cstring>

namespace Locus {

// VisitedTable

VisitedTable::VisitedTable(size_t size)
    : visno((size >= threshold_size_for_hashset_mode) ? 0 : 1) {
  if (visno != 0) {
    visited.resize(size, 0);
  }
}

bool VisitedTable::Set(size_t no) {
  if (visno == 0) {
    return visited_set.insert(no).second;
  } else if (visited[no] == visno) {
    return false;
  } else {
    visited[no] = visno;
    return true;
  }
}

bool VisitedTable::Get(size_t no) const {
  if (visno == 0) {
    return visited_set.count(no) != 0;
  } else {
    return visited[no] == visno;
  }
}

void VisitedTable::Prefetch(size_t no) const {
  if (visno != 0) {
    PrefetchL2(&visited[no]);
  }
}

void VisitedTable::Advance() {
  if (visno == 0) {
    visited_set.clear();
  } else if (visno < 254) {
    ++visno;
  } else {
    memset(visited.data(), 0, sizeof(visited[0]) * visited.size());
    visno = 1;
  }
}

} // namespace Locus
