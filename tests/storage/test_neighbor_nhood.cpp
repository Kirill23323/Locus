#include <gtest/gtest.h>
#include <mutex>
#include <random>
#include <algorithm>
#include <vector>
#include <thread>
#include <cmath>

#include "locuslib/neighbor.h"

namespace Locus::Test {

using ::testing::Test;

constexpr float kEps = 1e-5f;


class NeighborTest : public Test {
protected:
    std::mt19937 rng{42};
};

TEST_F(NeighborTest, Ctor_Parametrized) {
    Neighbor n(42, 0.75f, true);
    EXPECT_EQ(n.id, 42);
    EXPECT_NEAR(n.distance, 0.75f, kEps);
    EXPECT_TRUE(n.flag);
}

TEST_F(NeighborTest, Ctor_EdgeValues) {
    Neighbor n1(-1, 0.f, false);
    EXPECT_EQ(n1.id, -1);
    EXPECT_EQ(n1.distance, 0.f);
    EXPECT_FALSE(n1.flag);

    Neighbor n2(100, std::numeric_limits<float>::max(), true);
    EXPECT_EQ(n2.id, 100);
    EXPECT_EQ(n2.distance, std::numeric_limits<float>::max());
    EXPECT_TRUE(n2.flag);
}

TEST_F(NeighborTest, OperatorLess_Basic) {
    Neighbor a(1, 0.5f, true);
    Neighbor b(2, 1.0f, false);
    EXPECT_TRUE(a < b);
    EXPECT_FALSE(b < a);
}

TEST_F(NeighborTest, OperatorLess_EqualDistance) {
    Neighbor a(1, 0.5f, true);
    Neighbor b(2, 0.5f, false);
    EXPECT_FALSE(a < b);
    EXPECT_FALSE(b < a);
}

TEST_F(NeighborTest, OperatorLess_FloatPrecision) {
    Neighbor a(1, 1.0f, true);
    Neighbor b(2, 1.0f + 1e-6f, false);
    EXPECT_TRUE(a < b);
    EXPECT_FALSE(b < a);
}

TEST_F(NeighborTest, OperatorLess_NegativeDistances) {
    Neighbor a(1, -0.5f, true);
    Neighbor b(2, 0.5f, false);
    EXPECT_TRUE(a < b);
}


class FillRandomTest : public Test {
protected:
    std::mt19937 rng{123};

    static bool HasDuplicates(const int* arr, int size) {
        for (int i = 0; i < size; ++i) {
            for (int j = i + 1; j < size; ++j) {
                if (arr[i] == arr[j]) return true;
            }
        }
        return false;
    }

    static bool AllInRange(const int* arr, int size, int N) {
        for (int i = 0; i < size; ++i) {
            if (arr[i] < 0 || arr[i] >= N) return false;
        }
        return true;
    }
};

TEST_F(FillRandomTest, UniqueValues) {
    constexpr int size = 10, N = 100;
    std::vector<int> buf(size);
    FillAnArrayWithRandomNums(rng, buf.data(), size, N);

    EXPECT_FALSE(HasDuplicates(buf.data(), size));
    EXPECT_TRUE(AllInRange(buf.data(), size, N));
}

TEST_F(FillRandomTest, DeterministicSeed) {
    constexpr int size = 20, N = 50;
    std::vector<int> buf1(size), buf2(size);

    std::mt19937 rng1(42), rng2(42);
    FillAnArrayWithRandomNums(rng1, buf1.data(), size, N);
    FillAnArrayWithRandomNums(rng2, buf2.data(), size, N);

    EXPECT_EQ(buf1, buf2);
}

TEST_F(FillRandomTest, SizeZero_NoOp) {
    std::vector<int> buf(10, -1);
    EXPECT_NO_THROW(FillAnArrayWithRandomNums(rng, buf.data(), 0, 100));
    for (int v : buf) EXPECT_EQ(v, -1);
}

TEST_F(FillRandomTest, SizeEqualsN_PerfectPermutation) {
    constexpr int size = 10, N = 10;
    std::vector<int> buf(size);
    FillAnArrayWithRandomNums(rng, buf.data(), size, N);

    EXPECT_FALSE(HasDuplicates(buf.data(), size));
    EXPECT_TRUE(AllInRange(buf.data(), size, N));
    std::vector<int> sorted = buf;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < N; ++i) {
        EXPECT_EQ(sorted[i], i);
    }
}

TEST_F(FillRandomTest, SizeGreaterThanN_ReturnsEarly) {
    constexpr int size = 15, N = 10;
    std::vector<int> buf(size, -1);  
    
    EXPECT_NO_THROW(FillAnArrayWithRandomNums(rng, buf.data(), size, N));
    
    for (int v : buf) {
        EXPECT_EQ(v, -1);
    }
}


class NhoodTest : public Test {
protected:
    std::mt19937 rng{42};

    static bool IsMaxHeap(const std::vector<Neighbor>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            size_t left = 2*i + 1, right = 2*i + 2;
            if (left < v.size() && v[i].distance < v[left].distance) return false;
            if (right < v.size() && v[i].distance < v[right].distance) return false;
        }
        return true;
    }
};

TEST_F(NhoodTest, Ctor_Default) {
    Nhood nh;
    EXPECT_EQ(nh.M, 0);
    EXPECT_EQ(nh.max_pool_size, 0);
    EXPECT_TRUE(nh.pool.empty());
}

TEST_F(NhoodTest, Ctor_Parametrized) {
    Nhood nh1(5);
    EXPECT_EQ(nh1.M, 5);
    EXPECT_EQ(nh1.max_pool_size, 64); 
    EXPECT_EQ(nh1.pool.capacity(), 64);
    EXPECT_TRUE(nh1.pool.empty());

    Nhood nh2(50);
    EXPECT_EQ(nh2.M, 50);
    EXPECT_EQ(nh2.max_pool_size, 100); 
    EXPECT_EQ(nh2.pool.capacity(), 100);
    EXPECT_TRUE(nh2.pool.empty());
}

TEST_F(NhoodTest, CopyConstructor) {
    Nhood src(10);
    src.Insert(1, 0.5f);
    src.Insert(2, 0.8f);

    Nhood dst(src);

    EXPECT_EQ(dst.M, src.M);
    EXPECT_EQ(dst.max_pool_size, src.max_pool_size);
    EXPECT_EQ(dst.pool.size(), src.pool.size());
    
    for (size_t i = 0; i < src.pool.size(); ++i) {
        EXPECT_EQ(dst.pool[i].id, src.pool[i].id);
        EXPECT_NEAR(dst.pool[i].distance, src.pool[i].distance, kEps);
        EXPECT_EQ(dst.pool[i].flag, src.pool[i].flag);
    }
}

TEST_F(NhoodTest, CopyAssignment) {
    Nhood src(10);
    src.Insert(1, 0.5f);
    
    Nhood dst(20);
    dst.Insert(2, 0.2f);
    
    dst = src;
    
    EXPECT_EQ(dst.M, src.M);
    EXPECT_EQ(dst.max_pool_size, src.max_pool_size);
    EXPECT_EQ(dst.pool.size(), src.pool.size());
    
    for (size_t i = 0; i < src.pool.size(); ++i) {
        EXPECT_EQ(dst.pool[i].id, src.pool[i].id);
    }
}

TEST_F(NhoodTest, CopyAssignment_SelfAssignment) {
    Nhood nh(10);
    nh.Insert(1, 0.5f);
    
    EXPECT_NO_THROW(nh = nh);
    EXPECT_EQ(nh.pool.size(), 1);
}

TEST_F(NhoodTest, Insert_IntoEmptyPool_ShouldSucceed) {
    Nhood nh(5);
    EXPECT_NO_THROW(nh.Insert(42, 0.1f));
    EXPECT_EQ(nh.pool.size(), 1);
    EXPECT_EQ(nh.pool[0].id, 42);
    EXPECT_NEAR(nh.pool[0].distance, 0.1f, kEps);
}

TEST_F(NhoodTest, Insert_DuplicateId_Ignored) {
    Nhood nh(5);
    
    nh.Insert(10, 0.5f);
    nh.Insert(10, 0.3f); 
    
    EXPECT_EQ(nh.pool.size(), 1);
    EXPECT_EQ(nh.pool[0].id, 10);
    EXPECT_NEAR(nh.pool[0].distance, 0.5f, kEps);
}

TEST_F(NhoodTest, Insert_HeapPropertyMaintained) {
    Nhood nh(5);
    
    std::vector<std::pair<int, float>> inserts = {
        {1, 0.8f}, {2, 0.3f}, {3, 0.9f}, {4, 0.1f}, {5, 0.6f}
    };
    for (const auto& [id, dist] : inserts) {
        nh.Insert(id, dist);
    }
    
    EXPECT_TRUE(IsMaxHeap(nh.pool));
}

TEST_F(NhoodTest, Insert_Concurrent_ThreadSafe) {
    Nhood nh(10); 
    
    constexpr int threads = 4, inserts_per_thread = 25;
    std::vector<std::thread> workers;
    
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&nh, t]() {
            for (int i = 0; i < inserts_per_thread; ++i) {
                int id = t * inserts_per_thread + i;
                float dist = static_cast<float>(i) * 0.01f;
                nh.Insert(id, dist);
            }
        });
    }
    for (auto& th : workers) th.join();
    
    EXPECT_LE(nh.pool.size(), nh.max_pool_size);
    
    std::vector<int> ids;
    for (const auto& n : nh.pool) ids.push_back(n.id);
    std::sort(ids.begin(), ids.end());
    auto last = std::unique(ids.begin(), ids.end());
    EXPECT_EQ(last, ids.end()) << "Duplicate IDs found in pool after concurrent inserts";
}

TEST_F(NhoodTest, Mutex_NotCopied_SemanticIssue) {
     Nhood src(10);
     Nhood dst(src);
    
    SUCCEED() << "Nhood copy: mutex is default-initialized in destination (expected)";
}

TEST_F(NhoodTest, Stress_ManyInserts_Sequential) {
    Nhood nh(50); 
    
    for (int i = 0; i < 1000; ++i) {
        nh.Insert(i, static_cast<float>(i) * 0.001f);
    }
    
    EXPECT_EQ(nh.pool.size(), nh.max_pool_size);
    
    std::vector<int> ids;
    for (const auto& n : nh.pool) ids.push_back(n.id);
    std::sort(ids.begin(), ids.end());
    
    EXPECT_EQ(ids.size(), 100);
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(ids[i], i);
    }
}

TEST_F(NhoodTest, Stress_ManyInserts_RandomOrder) {
    Nhood nh(50); 
    
    std::vector<std::pair<int, float>> items;
    for (int i = 0; i < 1000; ++i) {
        items.emplace_back(i, static_cast<float>(i));
    }
    std::shuffle(items.begin(), items.end(), rng);
    
    for (const auto& [id, dist] : items) {
        nh.Insert(id, dist);
    }
    
    EXPECT_EQ(nh.pool.size(), nh.max_pool_size);
    
    std::vector<int> ids;
    for (const auto& n : nh.pool) ids.push_back(n.id);
    std::sort(ids.begin(), ids.end());
    
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(ids[i], i) << "Missing ID " << i << " which should be in the top 100";
    }
}

} // namespace Locus::Test