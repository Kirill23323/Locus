#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <cstring>

#include "locuslib/batch_distance_l2.h"
#include "locuslib/distance_l2.h"
#include "locuslib/aligned_alloc.h"

namespace Locus {
namespace {

class AlignedFloatArray {
public:
    AlignedFloatArray() : size_(0), alignment_(64), data_(nullptr) {}
    
    explicit AlignedFloatArray(size_t size, size_t alignment = 64) 
        : size_(size), alignment_(alignment), data_(nullptr) {
        data_ = static_cast<float_t*>(Locus::AlignedMalloc(size * sizeof(float_t), alignment));
        if (!data_) throw std::bad_alloc();
        std::memset(data_, 0, size * sizeof(float_t));
    }
    
    ~AlignedFloatArray() {
        if (data_) Locus::AlignedFree(data_);
    }
    
    float_t* data() { return data_; }
    const float_t* data() const { return data_; }
    size_t size() const { return size_; }
    
    AlignedFloatArray(const AlignedFloatArray&) = delete;
    AlignedFloatArray& operator=(const AlignedFloatArray&) = delete;
    
    AlignedFloatArray(AlignedFloatArray&& other) noexcept 
        : size_(other.size_), alignment_(other.alignment_), data_(other.data_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    
    AlignedFloatArray& operator=(AlignedFloatArray&& other) noexcept {
        if (this != &other) {
            if (data_) Locus::AlignedFree(data_);
            size_ = other.size_;
            alignment_ = other.alignment_;
            data_ = other.data_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
    
private:
    float_t* data_;
    size_t size_;
    size_t alignment_;
};

// Шаблонная функция для теста корректности
template<int BATCH>
void TestBatchedCorrectness(dim_t dim) {
    AlignedFloatArray q(dim);
    AlignedFloatArray bases_arr[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k] = AlignedFloatArray(dim);
    }
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    
    for (dim_t i = 0; i < dim; ++i) {
        q.data()[i] = dist(rng);
        for (int k = 0; k < BATCH; ++k) {
            bases_arr[k].data()[i] = dist(rng);
        }
    }
    
    float out_dists[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    L2SqrBatched<BATCH>(q.data(), bases, dim, out_dists);
    
    const float epsilon = 1e-4f;
    for (int k = 0; k < BATCH; ++k) {
        float ref_dist = L2SqrRef(q.data(), bases[k], dim);
        EXPECT_NEAR(out_dists[k], ref_dist, epsilon) << "Mismatch for b" << k;
    }
}

// ============ Тесты для BATCH=4 ============
TEST(L2Batched4Test, Dim8)  { TestBatchedCorrectness<4>(8); }
TEST(L2Batched4Test, Dim16) { TestBatchedCorrectness<4>(16); }
TEST(L2Batched4Test, Dim32) { TestBatchedCorrectness<4>(32); }
TEST(L2Batched4Test, Dim64) { TestBatchedCorrectness<4>(64); }
TEST(L2Batched4Test, Dim128) { TestBatchedCorrectness<4>(128); }
TEST(L2Batched4Test, Dim256) { TestBatchedCorrectness<4>(256); }

// ============ Тесты для BATCH=8 ============
TEST(L2Batched8Test, Dim8)  { TestBatchedCorrectness<8>(8); }
TEST(L2Batched8Test, Dim16) { TestBatchedCorrectness<8>(16); }
TEST(L2Batched8Test, Dim32) { TestBatchedCorrectness<8>(32); }
TEST(L2Batched8Test, Dim64) { TestBatchedCorrectness<8>(64); }
TEST(L2Batched8Test, Dim128) { TestBatchedCorrectness<8>(128); }
TEST(L2Batched8Test, Dim256) { TestBatchedCorrectness<8>(256); }

// ============ Тесты для BATCH=16 ============
TEST(L2Batched16Test, Dim8)  { TestBatchedCorrectness<16>(8); }
TEST(L2Batched16Test, Dim16) { TestBatchedCorrectness<16>(16); }
TEST(L2Batched16Test, Dim32) { TestBatchedCorrectness<16>(32); }
TEST(L2Batched16Test, Dim64) { TestBatchedCorrectness<16>(64); }
TEST(L2Batched16Test, Dim128) { TestBatchedCorrectness<16>(128); }
TEST(L2Batched16Test, Dim256) { TestBatchedCorrectness<16>(256); }

// ============ Специальные случаи ============
TEST(L2BatchedSpecialTest, AllZeros) {
    constexpr int BATCH = 8;
    const dim_t dim = 128;
    
    AlignedFloatArray q(dim);
    AlignedFloatArray bases_arr[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k] = AlignedFloatArray(dim);
    }
    
    float out_dists[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    L2SqrBatched<BATCH>(q.data(), bases, dim, out_dists);
    
    for (int k = 0; k < BATCH; ++k) {
        EXPECT_FLOAT_EQ(out_dists[k], 0.0f);
    }
}

TEST(L2BatchedSpecialTest, IdenticalVectors) {
    constexpr int BATCH = 8;
    const dim_t dim = 128;
    
    AlignedFloatArray q(dim);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float_t> dist(-1.0f, 1.0f);
    for (dim_t i = 0; i < dim; ++i) {
        q.data()[i] = dist(rng);
    }
    
    AlignedFloatArray bases_arr[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k] = AlignedFloatArray(dim);
        std::memcpy(bases_arr[k].data(), q.data(), dim * sizeof(float_t));
    }
    
    float out_dists[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    L2SqrBatched<BATCH>(q.data(), bases, dim, out_dists);
    
    for (int k = 0; k < BATCH; ++k) {
        EXPECT_FLOAT_EQ(out_dists[k], 0.0f);
    }
}


} // namespace
} // namespace Locus