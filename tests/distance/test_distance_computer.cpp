#include <gtest/gtest.h>
#include <cmath>
#include <numeric>
#include <vector>
#include <limits>

#include "locuslib/distance_computer.h"
#include "locuslib/vector_storage.h"

namespace Locus::Test {

using ::testing::Test;

constexpr float kEps = 1e-5f;
constexpr dim_t kTestDim = 16;
constexpr std::size_t kTestCapacity = 100;



class DistanceComputerFixture : public Test {
protected:
    VectorStorage storage_{kTestDim, kTestCapacity, MetricType::COSINE,true};
    std::vector<float_t> query_;

    void SetUp() override {
        query_.resize(kTestDim);
        std::iota(query_.begin(), query_.end(), 1.0f);
    }

    static float ComputeL2Squared(const float* a, const float* b, dim_t dim) {
        float sum = 0.f;
        for (dim_t i = 0; i < dim; ++i) {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum;
    }

    static float ComputeCosine(const float* a, const float* b, dim_t dim) {
        float dot = 0.f, norm_a = 0.f, norm_b = 0.f;
        for (dim_t i = 0; i < dim; ++i) {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }
        float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
        return (denom > kEps) ? 1.f - dot / denom : 0.f;
    }
};



class L2DistanceComputerTest : public Test {
protected:
    VectorStorage storage_{kTestDim, kTestCapacity, MetricType::L2,false};
    L2DistanceComputer l2_dc_{storage_};
};

TEST_F(L2DistanceComputerTest, Compute_OrthogonalVectors) {
    std::vector<float> vec_a(kTestDim, 1.0f);
    std::vector<float> vec_b(kTestDim, 0.0f);
    vec_b[0] = 1.0f;

    storage_.AddVector(0, vec_a.data());
    l2_dc_.SetQuery(vec_b.data());

    // L2^2 = (1-1)^2 + (kTestDim-1)*(0-1)^2 = kTestDim - 1
    float expected = static_cast<float>(kTestDim - 1);
    
    float actual = l2_dc_.Compute(0);
    EXPECT_NEAR(actual, expected, kEps);
}

TEST_F(L2DistanceComputerTest, ComputeSymmetricDist_Symmetry) {
    std::vector<float> vec_a(kTestDim), vec_b(kTestDim);
    std::iota(vec_a.begin(), vec_a.end(), 0.1f);
    std::iota(vec_b.begin(), vec_b.end(), 1.1f);

    storage_.AddVector(0, vec_a.data());
    storage_.AddVector(1, vec_b.data());

    float d_ab = l2_dc_.ComputeSymmetricDist(0, 1);
    float d_ba = l2_dc_.ComputeSymmetricDist(1, 0);

    EXPECT_NEAR(d_ab, d_ba, kEps);
}

TEST_F(L2DistanceComputerTest, Compute_InvalidId_Throws) {
    std::vector<float> vec(kTestDim);
    storage_.AddVector(5, vec.data());
    l2_dc_.SetQuery(vec.data());

    EXPECT_THROW(l2_dc_.Compute(999), std::out_of_range);
    EXPECT_THROW(l2_dc_.Compute(-1), std::out_of_range);
}



class CosineDistanceComputerTest : public DistanceComputerFixture {
protected:
    CosineDistanceComputer cosine_dc_{storage_};
};

TEST_F(CosineDistanceComputerTest, Compute_SameDirection_ZeroDistance) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 2.0f);
    storage_.AddVector(0, vec.data());
    
    std::vector<float> query(pdim, 4.0f);
    
    float norm = 0.0f;
    for (float v : query) norm += v * v;
    norm = std::sqrt(norm);
    for (float& v : query) v /= norm;

    cosine_dc_.SetQuery(query.data());

    float dist = cosine_dc_.Compute(0);
    EXPECT_NEAR(dist, 0.f, kEps);
}

TEST_F(CosineDistanceComputerTest, Compute_OrthogonalVectors_MaxDistance) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec_a(pdim, 0.0f);
    std::vector<float> vec_b(pdim, 0.0f);
    vec_a[0] = 1.0f;
    vec_b[1] = 1.0f;

    storage_.AddVector(0, vec_a.data());
    cosine_dc_.SetQuery(vec_b.data());

    float dist = cosine_dc_.Compute(0);
    EXPECT_NEAR(dist, 1.f, kEps);
}

TEST_F(CosineDistanceComputerTest, Compute_OppositeDirections_MaxDistance) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 1.0f);
    std::vector<float> query(pdim, -1.0f);

    storage_.AddVector(0, vec.data());
    
    float norm = 0.0f;
    for (float v : query) norm += v * v;
    norm = std::sqrt(norm);
    for (float& v : query) v /= norm;

    cosine_dc_.SetQuery(query.data());

    float dist = cosine_dc_.Compute(0);
    EXPECT_NEAR(dist, 2.f, kEps);
}


TEST_F(CosineDistanceComputerTest, ComputeSymmetricDist_Symmetry) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec_a(pdim), vec_b(pdim);
    std::iota(vec_a.begin(), vec_a.end(), 0.1f);
    std::iota(vec_b.begin(), vec_b.end(), 1.1f);

    storage_.AddVector(0, vec_a.data());
    storage_.AddVector(1, vec_b.data());

    float d_ab = cosine_dc_.ComputeSymmetricDist(0, 1);
    float d_ba = cosine_dc_.ComputeSymmetricDist(1, 0);

    EXPECT_NEAR(d_ab, d_ba, kEps);
}

TEST_F(CosineDistanceComputerTest, Compute_QueryNormalization_Persists) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 1.0f);
    storage_.AddVector(0, vec.data());

    std::vector<float> query(pdim, 3.0f);
    
    float norm = 0.0f;
    for (float v : query) norm += v * v;
    norm = std::sqrt(norm);
    for (float& v : query) v /= norm;

    cosine_dc_.SetQuery(query.data());

    float dist = cosine_dc_.Compute(0);
    EXPECT_NEAR(dist, 0.f, kEps);
}

TEST_F(CosineDistanceComputerTest, Compute_InvalidId_Throws) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim);
    storage_.AddVector(5, vec.data());
    cosine_dc_.SetQuery(vec.data());

    EXPECT_THROW(cosine_dc_.Compute(999), std::out_of_range);
}


TEST_F(DistanceComputerFixture, L2_Compute_NullQuery_UndefinedBehavior) {
    L2DistanceComputer l2_dc(storage_);
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim);
    storage_.AddVector(0, vec.data());
    
    SUCCEED() << "Compute with nullptr query: documented UB, not tested for safety";
}

TEST_F(DistanceComputerFixture, Cosine_SetQuery_EmptyVector) {
    CosineDistanceComputer cosine_dc(storage_);
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> zero_query(pdim, 0.f);
    
    EXPECT_NO_THROW(cosine_dc.SetQuery(zero_query.data()));
}

TEST_F(DistanceComputerFixture, L2_ComputeSymmetricDist_SameId) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 5.0f);
    storage_.AddVector(10, vec.data());

    L2DistanceComputer l2_dc(storage_);
    float dist = l2_dc.ComputeSymmetricDist(10, 10);
    
    EXPECT_NEAR(dist, 0.f, kEps);
}

TEST_F(DistanceComputerFixture, Cosine_ComputeSymmetricDist_SameId) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 1.0f);
    storage_.AddVector(10, vec.data());

    CosineDistanceComputer cosine_dc(storage_);
    float dist = cosine_dc.ComputeSymmetricDist(10, 10);
    
    EXPECT_NEAR(dist, 0.f, kEps);
}


TEST_F(L2DistanceComputerTest, L2_LargeValues_NoOverflow) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 1e4f);
    storage_.AddVector(0, vec.data());
    
    std::vector<float> query(pdim, 1e4f + 1.f);
    l2_dc_.SetQuery(query.data());

    float dist = l2_dc_.Compute(0);
    EXPECT_NEAR(dist, static_cast<float>(pdim), kEps * 1e4f);
}

TEST_F(CosineDistanceComputerTest, Cosine_SmallValues_NoUnderflow) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec(pdim, 1e-6f);
    storage_.AddVector(0, vec.data());
    
    std::vector<float> query(pdim, 2e-6f);
    
    float norm = 0.0f;
    for (float v : query) norm += v * v;
    norm = std::sqrt(norm);
    for (float& v : query) v /= norm;

    cosine_dc_.SetQuery(query.data());

    float dist = cosine_dc_.Compute(0);
    EXPECT_NEAR(dist, 0.f, kEps);
}


TEST_F(L2DistanceComputerTest, L2_FullWorkflow_MultipleQueries) {
    constexpr int n_vectors = 10;
    const dim_t pdim = storage_.GetPaddedDim();
    
    for (int i = 0; i < n_vectors; ++i) {
        std::vector<float> vec(pdim);
        std::iota(vec.begin(), vec.end(), static_cast<float>(i));
        storage_.AddVector(i, vec.data());
    }

    std::vector<float> query(pdim);
    std::iota(query.begin(), query.end(), 5.0f);
    l2_dc_.SetQuery(query.data());

    internal_id best_id = -1;
    float best_dist = std::numeric_limits<float>::max();

    for (int i = 0; i < n_vectors; ++i) {
        float d = l2_dc_.Compute(i);
        if (d < best_dist) {
            best_dist = d;
            best_id = i;
        }
    }

    EXPECT_EQ(best_id, 5);
    EXPECT_NEAR(best_dist, 0.f, kEps);
}

TEST_F(CosineDistanceComputerTest, Cosine_FullWorkflow_Clustering) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> cluster_a(pdim, 1.0f);
    std::vector<float> cluster_b(pdim, -1.0f);

    storage_.AddVector(0, cluster_a.data());
    storage_.AddVector(1, cluster_a.data());
    storage_.AddVector(2, cluster_b.data());
    storage_.AddVector(3, cluster_b.data());

    std::vector<float> query_a(pdim, 2.0f);
    
    float norm = 0.0f;
    for (float v : query_a) norm += v * v;
    norm = std::sqrt(norm);
    for (float& v : query_a) v /= norm;

    cosine_dc_.SetQuery(query_a.data());

    EXPECT_NEAR(cosine_dc_.Compute(0), 0.f, kEps);
    EXPECT_NEAR(cosine_dc_.Compute(1), 0.f, kEps);
    EXPECT_NEAR(cosine_dc_.Compute(2), 2.f, kEps);
    EXPECT_NEAR(cosine_dc_.Compute(3), 2.f, kEps);
}


TEST_F(L2DistanceComputerTest, SetQuery_StoresPointer_CanBeReused) {
    const dim_t pdim = storage_.GetPaddedDim();
    std::vector<float> vec1(pdim, 1.0f);
    std::vector<float> vec2(pdim, 2.0f);
    storage_.AddVector(0, vec1.data());

    l2_dc_.SetQuery(vec1.data());
    float d1 = l2_dc_.Compute(0);
    EXPECT_NEAR(d1, 0.f, kEps);

    l2_dc_.SetQuery(vec2.data());
    float d2 = l2_dc_.Compute(0);
    EXPECT_GT(d2, d1);
}

} // namespace Locus::Test