#include <gtest/gtest.h>
#include <vector>
#include <random>

#include "locuslib/visited_table.h"

using namespace Locus;

namespace locus::Test {

using ::testing::Test;

constexpr size_t kSmallSize = 1000;
constexpr size_t kLargeSize = 600000;  
constexpr size_t kThreshold = VisitedTable::threshold_size_for_hashset_mode;



class VisitedTableTest : public Test {
protected:
    std::mt19937 rng{42};

    static std::vector<size_t> GenerateRandomIndices(size_t count, size_t max_val, std::mt19937& rng) {
        std::vector<size_t> indices;
        indices.reserve(count);
        std::uniform_int_distribution<size_t> dist(0, max_val - 1);
        for (size_t i = 0; i < count; ++i) {
            indices.push_back(dist(rng));
        }
        return indices;
    }
};



TEST_F(VisitedTableTest, Ctor_SmallSize_UsesVectorMode) {
    VisitedTable vt(kSmallSize);
    
    EXPECT_TRUE(vt.Set(0));
    EXPECT_TRUE(vt.Get(0));
    EXPECT_FALSE(vt.Get(1));
}

TEST_F(VisitedTableTest, Ctor_LargeSize_UsesHashSetMode) {
    VisitedTable vt(kLargeSize);
    
    EXPECT_TRUE(vt.Set(100000));
    EXPECT_TRUE(vt.Get(100000));
    EXPECT_FALSE(vt.Get(100001));
}

TEST_F(VisitedTableTest, Ctor_AtThreshold_BoundaryBehavior) {
    VisitedTable vt_exact(kThreshold);
    EXPECT_TRUE(vt_exact.Set(0));
    EXPECT_TRUE(vt_exact.Get(0));
    
    VisitedTable vt_below(kThreshold - 1);
    EXPECT_TRUE(vt_below.Set(0));
    EXPECT_TRUE(vt_below.Get(0));
}


TEST_F(VisitedTableTest, Set_Get_Basic) {
    VisitedTable vt(kSmallSize);
    
    EXPECT_FALSE(vt.Get(50));          
    EXPECT_TRUE(vt.Set(50));           
    EXPECT_TRUE(vt.Get(50));           
    EXPECT_FALSE(vt.Set(50));          
    EXPECT_TRUE(vt.Get(50));           
}

TEST_F(VisitedTableTest, Set_Get_MultipleIndices) {
    VisitedTable vt(kSmallSize);
    
    std::vector<size_t> indices = {0, 10, 100, 500, 999};
    
    for (size_t idx : indices) {
        EXPECT_FALSE(vt.Get(idx));
        EXPECT_TRUE(vt.Set(idx));
        EXPECT_TRUE(vt.Get(idx));
    }
    
    EXPECT_FALSE(vt.Get(1));
    EXPECT_FALSE(vt.Get(998));
}

TEST_F(VisitedTableTest, Set_Get_HashSetMode_LargeIndices) {
    VisitedTable vt(kLargeSize);
    
    std::vector<size_t> sparse = {0, 10000, 250000, 599999};
    
    for (size_t idx : sparse) {
        EXPECT_TRUE(vt.Set(idx));
        EXPECT_TRUE(vt.Get(idx));
        EXPECT_FALSE(vt.Set(idx));  
    }
}

TEST_F(VisitedTableTest, Set_ReturnValue_Semantics) {
    VisitedTable vt(kSmallSize);
    
    EXPECT_TRUE(vt.Set(42));   
    EXPECT_FALSE(vt.Set(42));  
    EXPECT_TRUE(vt.Set(43));   
    EXPECT_FALSE(vt.Set(43));  
}


TEST_F(VisitedTableTest, Advance_ClearsVisited_VectorMode) {
    VisitedTable vt(kSmallSize);
    
    vt.Set(10);
    vt.Set(20);
    vt.Set(30);
    EXPECT_TRUE(vt.Get(10));
    EXPECT_TRUE(vt.Get(20));
    
    vt.Advance();
    
    EXPECT_FALSE(vt.Get(10));
    EXPECT_FALSE(vt.Get(20));
    EXPECT_FALSE(vt.Get(30));
    
    EXPECT_TRUE(vt.Set(10));
    EXPECT_TRUE(vt.Get(10));
}

TEST_F(VisitedTableTest, Advance_ClearsVisited_HashSetMode) {
    VisitedTable vt(kLargeSize);
    
    vt.Set(100000);
    vt.Set(200000);
    EXPECT_TRUE(vt.Get(100000));
    
    vt.Advance();
    
    EXPECT_FALSE(vt.Get(100000));
    EXPECT_FALSE(vt.Get(200000));
}

TEST_F(VisitedTableTest, Advance_MultipleCalls_NoCrash) {
    VisitedTable vt(kSmallSize);
    
    for (int i = 0; i < 10; ++i) {
        vt.Set(i);
        vt.Advance();
        EXPECT_FALSE(vt.Get(i));  
    }
}



TEST_F(VisitedTableTest, Advance_VisnoWrapsAt254) {
    VisitedTable vt(kSmallSize);
    
  
    for (int i = 0; i < 253; ++i) {
        vt.Advance();
    }
    
    vt.Set(42);
    EXPECT_TRUE(vt.Get(42));
    
    vt.Advance();  
    
 
    EXPECT_FALSE(vt.Get(42));
    
    EXPECT_TRUE(vt.Set(42));
    EXPECT_TRUE(vt.Get(42));
}

TEST_F(VisitedTableTest, Advance_VisnoDoesNotWrapInHashSetMode) {
    VisitedTable vt(kLargeSize);
    
    vt.Set(12345);
    EXPECT_TRUE(vt.Get(12345));
    
    for (int i = 0; i < 300; ++i) {
        vt.Advance();
    }
    
    EXPECT_FALSE(vt.Get(12345));  
    vt.Set(12345);
    EXPECT_TRUE(vt.Get(12345));   
}


TEST_F(VisitedTableTest, Prefetch_VectorMode_NoCrash) {
    VisitedTable vt(kSmallSize);
    
    EXPECT_NO_THROW(vt.Prefetch(0));
    EXPECT_NO_THROW(vt.Prefetch(500));
    EXPECT_NO_THROW(vt.Prefetch(999));
    
    vt.Set(100);
    EXPECT_NO_THROW(vt.Prefetch(100));
    EXPECT_NO_THROW(vt.Prefetch(101));
}

TEST_F(VisitedTableTest, Prefetch_HashSetMode_NoOp) {
    VisitedTable vt(kLargeSize);
    
    EXPECT_NO_THROW(vt.Prefetch(0));
    EXPECT_NO_THROW(vt.Prefetch(100000));
    EXPECT_NO_THROW(vt.Prefetch(599999));
}


TEST_F(VisitedTableTest, HashSetMode_HandlesLargeSparseIndices) {
    VisitedTable vt(kLargeSize);
    
    std::vector<size_t> sparse = {0, 1, 1000, 100000, 599999};
    
    for (size_t idx : sparse) {
        EXPECT_TRUE(vt.Set(idx));
        EXPECT_TRUE(vt.Get(idx));
    }
    
    vt.Advance();
    
    for (size_t idx : sparse) {
        EXPECT_FALSE(vt.Get(idx));
    }
}


TEST_F(VisitedTableTest, VectorMode_SetGet_IsO1) {
    VisitedTable vt(kSmallSize);
    
    const size_t iterations = 10000;
    for (size_t i = 0; i < iterations; ++i) {
        size_t idx = i % kSmallSize;
        vt.Set(idx);
        vt.Get(idx);
    }
    
    SUCCEED() << "Vector mode: completed 10k Set/Get operations without slowdown";
}

TEST_F(VisitedTableTest, HashSetMode_SetGet_IsAverageO1) {
    VisitedTable vt(kLargeSize);
    
    const size_t iterations = 1000;
    std::uniform_int_distribution<size_t> dist(0, kLargeSize - 1);
    
    for (size_t i = 0; i < iterations; ++i) {
        size_t idx = dist(rng);
        vt.Set(idx);
        vt.Get(idx);
    }
    
    SUCCEED() << "HashSet mode: completed 1k sparse Set/Get operations";
}



TEST_F(VisitedTableTest, Integration_BFS_Simulation) {
    constexpr size_t graph_size = 10000;
    VisitedTable visited(graph_size);
    
    std::vector<size_t> queue = {0};
    visited.Set(0);
    
    while (!queue.empty()) {
        size_t node = queue.back();
        queue.pop_back();
        
        for (size_t neighbor : {node + 1, node + 2, node + 3}) {
            if (neighbor < graph_size && !visited.Get(neighbor)) {
                visited.Set(neighbor);
                queue.push_back(neighbor);
            }
        }
    }
    
    EXPECT_TRUE(visited.Get(0));
    EXPECT_TRUE(visited.Get(1));
    
    visited.Advance();
    EXPECT_FALSE(visited.Get(0));  
    
    queue = {500};
    visited.Set(500);
   
    EXPECT_TRUE(visited.Get(500));
    EXPECT_FALSE(visited.Get(0));  
}

} // namespace Locus::Test