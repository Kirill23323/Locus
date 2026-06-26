#include <gtest/gtest.h>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>
#include <cstring>

#include "locuslib/batch_dot_product.h"
#include "locuslib/dot_product.h"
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

template<int BATCH>
void TestDotBatchedCorrectness(dim_t dim) {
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
    
    float out_dots[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    DotBatched<BATCH>(q.data(), bases, dim, out_dots);
    
    const float epsilon = 1e-4f;
    for (int k = 0; k < BATCH; ++k) {
        float ref_dot = DotRef(q.data(), bases[k], dim);
        EXPECT_NEAR(out_dots[k], ref_dot, epsilon) << "Mismatch for b" << k;
    }
}


TEST(DotBatched4Test, Dim8)  { TestDotBatchedCorrectness<4>(8); }
TEST(DotBatched4Test, Dim16) { TestDotBatchedCorrectness<4>(16); }
TEST(DotBatched4Test, Dim32) { TestDotBatchedCorrectness<4>(32); }
TEST(DotBatched4Test, Dim64) { TestDotBatchedCorrectness<4>(64); }
TEST(DotBatched4Test, Dim128) { TestDotBatchedCorrectness<4>(128); }


TEST(DotBatched8Test, Dim8)  { TestDotBatchedCorrectness<8>(8); }
TEST(DotBatched8Test, Dim16) { TestDotBatchedCorrectness<8>(16); }
TEST(DotBatched8Test, Dim32) { TestDotBatchedCorrectness<8>(32); }
TEST(DotBatched8Test, Dim64) { TestDotBatchedCorrectness<8>(64); }
TEST(DotBatched8Test, Dim128) { TestDotBatchedCorrectness<8>(128); }


TEST(DotBatched16Test, Dim8)  { TestDotBatchedCorrectness<16>(8); }
TEST(DotBatched16Test, Dim16) { TestDotBatchedCorrectness<16>(16); }
TEST(DotBatched16Test, Dim32) { TestDotBatchedCorrectness<16>(32); }
TEST(DotBatched16Test, Dim64) { TestDotBatchedCorrectness<16>(64); }
TEST(DotBatched16Test, Dim128) { TestDotBatchedCorrectness<16>(128); }


TEST(DotBatchedSpecialTest, AllZeros) {
    constexpr int BATCH = 8;
    const dim_t dim = 128;
    
    AlignedFloatArray q(dim);
    AlignedFloatArray bases_arr[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k] = AlignedFloatArray(dim);
    }
    
    float out_dots[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    DotBatched<BATCH>(q.data(), bases, dim, out_dots);
    
    for (int k = 0; k < BATCH; ++k) {
        EXPECT_FLOAT_EQ(out_dots[k], 0.0f);
    }
}

TEST(DotBatchedSpecialTest, OrthogonalVectors) {
    constexpr int BATCH = 4;
    const dim_t dim = 8;
    
    AlignedFloatArray q(dim);
    q.data()[0] = 1.0f;
    
    AlignedFloatArray bases_arr[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k] = AlignedFloatArray(dim);
    }
    for (int k = 0; k < BATCH; ++k) {
        bases_arr[k].data()[1 + k] = 1.0f;
    }
    
    float out_dots[BATCH];
    const float_t* bases[BATCH];
    for (int k = 0; k < BATCH; ++k) {
        bases[k] = bases_arr[k].data();
    }
    
    DotBatched<BATCH>(q.data(), bases, dim, out_dots);
    
    for (int k = 0; k < BATCH; ++k) {
        EXPECT_FLOAT_EQ(out_dots[k], 0.0f);
    }
}

} // namespace
} // namespace Locus