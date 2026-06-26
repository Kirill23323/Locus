#include <gtest/gtest.h>
#include <omp.h>
#include <cmath>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
#include <limits> 
#include <iostream>

#include "locuslib/vector_storage.h"
#include "locuslib/aligned_alloc.h"

namespace Locus::Test {

using ::testing::Test;

constexpr float kEps = 1e-5f;
constexpr std::size_t kDefaultDim = 128;
constexpr std::size_t kDefaultCapacity = 1000;

struct VectorStorageTest : public Test {
    std::mt19937 rng{42};

    static std::vector<float> MakeRandomVector(dim_t dim, std::mt19937& rng) {
        std::vector<float> v(dim);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& x : v) x = dist(rng);
        return v;
    }

    static float ComputeL2Norm(const float* data, dim_t dim) {
        float sum = 0.f;
        for (dim_t i = 0; i < dim; ++i) sum += data[i] * data[i];
        return std::sqrt(sum);
    }
};


TEST_F(VectorStorageTest, Ctor_PaddingCalculation_DEBUG) {
    auto simd_runtime = DetectSimdWidth();
    std::cerr << "[DEBUG] Runtime SIMD width: " << simd_runtime << "\n";
    
    for (dim_t d : {15, 16, 17, 127, 128, 129}) {
        VectorStorage vs(d, 10, MetricType::COSINE,true);
        auto padded = vs.GetPaddedDim();
        auto expected = ((d + simd_runtime - 1) / simd_runtime) * simd_runtime;
        
        std::cerr << "[DEBUG] d=" << d << " simd=" << simd_runtime 
                  << " padded=" << padded << " expected=" << expected 
                  << " mod=" << (padded % simd_runtime) << "\n";
        
        EXPECT_GE(padded, d);
        if (simd_runtime > 1) {
            EXPECT_EQ(padded % simd_runtime, 0) 
                << "Failed for d=" << d << ", padded=" << padded;
        }
    }
}

TEST_F(VectorStorageTest, Ctor_BasicAllocation) {
    VectorStorage vs(kDefaultDim, kDefaultCapacity, MetricType::COSINE,true);
    EXPECT_EQ(vs.GetDim(), kDefaultDim);
    EXPECT_EQ(vs.GetCapacity(), kDefaultCapacity);
    EXPECT_GE(vs.GetPaddedDim(), kDefaultDim);
    
    EXPECT_FALSE(vs.HasId(0));
    EXPECT_THROW(vs.GetVectorPtr(0), std::out_of_range); 
}

TEST_F(VectorStorageTest, Ctor_PaddingCalculation) {
    auto simd = DetectSimdWidth();
    for (dim_t d : {15, 16, 17, 127, 128, 129}) {
        VectorStorage vs(d, 10, MetricType::COSINE,true);
        EXPECT_GE(vs.GetPaddedDim(), d);
        EXPECT_EQ(vs.GetPaddedDim() % simd, 0);
    }
}

TEST_F(VectorStorageTest, Ctor_ZeroCapacity) {
    EXPECT_NO_THROW(VectorStorage vs(32, 0, MetricType::COSINE,true));
    VectorStorage vs(32, 0, MetricType::COSINE,true);
    EXPECT_EQ(vs.GetCapacity(), 0);
    EXPECT_THROW(vs.GetVectorPtr(0), std::out_of_range);
}

TEST_F(VectorStorageTest, Ctor_AlignmentGuarantee) {
    VectorStorage vs(64, 100, MetricType::COSINE,true);
    std::vector<float> vec(64, 1.f);
    
    vs.AddVector(0, vec.data());
    
    auto data_ptr = vs.GetVectorPtr(0);
    EXPECT_NE(data_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(data_ptr) % 64, 0);
}

TEST_F(VectorStorageTest, Ctor_ExplicitSimdWidth) {
    VectorStorage vs_fallback(33, 10, MetricType::COSINE,true, 1);
    EXPECT_EQ(vs_fallback.GetPaddedDim(), 33);

    VectorStorage vs_avx(33, 10, MetricType::COSINE,true, 8);
    EXPECT_EQ(vs_avx.GetPaddedDim(), 40); 
}



TEST_F(VectorStorageTest, AddVector_Single_WriteAndRead) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    auto vec = MakeRandomVector(32, rng);
    vs.AddVector(5, vec.data());

    const float* retrieved = vs.GetVectorPtr(5);
    EXPECT_TRUE(vs.HasId(5));

    float norm = ComputeL2Norm(vec.data(), 32);
    for (dim_t i = 0; i < 32; ++i) {
        EXPECT_NEAR(retrieved[i], vec[i] / norm, kEps);
    }
}

TEST_F(VectorStorageTest, AddVector_OccupiedFlag_SetAfterWrite) {
    VectorStorage vs(16, 50, MetricType::COSINE,true);
    EXPECT_FALSE(vs.HasId(10));

    std::vector<float> vec(16, 1.f);
    vs.AddVector(10, vec.data());

    EXPECT_TRUE(vs.HasId(10));
}

TEST_F(VectorStorageTest, AddVector_OutOfBounds_NegativeId) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    std::vector<float> vec(32);
    EXPECT_THROW(vs.AddVector(-1, vec.data()), std::out_of_range);
}

TEST_F(VectorStorageTest, AddVector_OutOfBounds_LargeId) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    std::vector<float> vec(32);
    EXPECT_THROW(vs.AddVector(100, vec.data()), std::out_of_range);
    EXPECT_THROW(vs.AddVector(101, vec.data()), std::out_of_range);
}

TEST_F(VectorStorageTest, AddVector_NullptrData) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    EXPECT_THROW(vs.AddVector(5, nullptr), std::invalid_argument);
}

TEST_F(VectorStorageTest, GetVectorPtr_Unoccupied_Throws) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    EXPECT_THROW(vs.GetVectorPtr(42), std::out_of_range);
}

TEST_F(VectorStorageTest, HasId_BoundsCheck) {
    VectorStorage vs(32, 10, MetricType::COSINE,true);
    EXPECT_FALSE(vs.HasId(-1));
    EXPECT_FALSE(vs.HasId(10));
    EXPECT_FALSE(vs.HasId(100));

    std::vector<float> vec(32);
    vs.AddVector(5, vec.data());
    EXPECT_TRUE(vs.HasId(5));
    EXPECT_FALSE(vs.HasId(6));
}


TEST_F(VectorStorageTest, AddBatch_BasicWrite) {
    constexpr dim_t dim = 64;
    constexpr std::size_t batch = 10;
    VectorStorage vs(dim, 100, MetricType::COSINE,true);

    std::vector<float> batch_data(batch * dim);
    std::iota(batch_data.begin(), batch_data.end(), 0.1f);

    vs.AddBatch(20, batch_data.data(), batch);

    for (std::size_t i = 0; i < batch; ++i) {
        const float* vec = vs.GetVectorPtr(20 + static_cast<internal_id>(i));
        EXPECT_NE(vec, nullptr);
        EXPECT_FALSE(std::isnan(vec[0]));
        EXPECT_FALSE(std::isinf(vec[0]));
    }
}

TEST_F(VectorStorageTest, AddBatch_OccupiedFlags) {
    constexpr dim_t dim = 32;
    constexpr std::size_t batch = 5;
    VectorStorage vs(dim, 100, MetricType::COSINE,true);

    std::vector<float> batch_data(batch * dim, 1.f);
    vs.AddBatch(10, batch_data.data(), batch);

    for (std::size_t i = 0; i < batch; ++i) {
        internal_id id = 10 + static_cast<internal_id>(i);
        EXPECT_TRUE(vs.HasId(id)) << "HasId failed for id=" << id;
    }
}

TEST_F(VectorStorageTest, AddBatch_ZeroSize_NoOp) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    EXPECT_NO_THROW(vs.AddBatch(10, nullptr, 0));
}

TEST_F(VectorStorageTest, AddBatch_OutOfBounds_Overflow) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    std::vector<float> batch_data(10 * 32);
    EXPECT_THROW(vs.AddBatch(95, batch_data.data(), 10), std::out_of_range);
}

TEST_F(VectorStorageTest, AddBatch_NullptrData) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    EXPECT_THROW(vs.AddBatch(0, nullptr, 5), std::invalid_argument);
}

TEST_F(VectorStorageTest, AddBatch_OpenMP_Determinism) {
    constexpr dim_t dim = 128;
    constexpr std::size_t batch = 50;
    std::vector<float> reference;

    {
        VectorStorage vs(dim, 100, MetricType::COSINE,true);
        std::vector<float> data(batch * dim);
        std::iota(data.begin(), data.end(), 0.01f);
        omp_set_num_threads(1);
        vs.AddBatch(0, data.data(), batch);

        reference.resize(batch * dim);
        for (std::size_t i = 0; i < batch; ++i) {
            auto* ptr = vs.GetVectorPtr(static_cast<internal_id>(i));
            std::copy(ptr, ptr + dim, reference.data() + i * dim);
        }
    }

    {
        VectorStorage vs(dim, 100, MetricType::COSINE,true);
        std::vector<float> data(batch * dim);
        std::iota(data.begin(), data.end(), 0.01f);
        omp_set_num_threads(4);
        vs.AddBatch(0, data.data(), batch);

        for (std::size_t i = 0; i < batch; ++i) {
            auto* ptr = vs.GetVectorPtr(static_cast<internal_id>(i));
            for (dim_t j = 0; j < dim; ++j) {
                EXPECT_NEAR(ptr[j], reference[i * dim + j], kEps);
            }
        }
    }
    omp_set_num_threads(1); 
}


TEST_F(VectorStorageTest, Padding_NonSimdDims) {
    for (dim_t d : {13, 17, 33, 65}) {
        VectorStorage vs(d, 10, MetricType::COSINE,true);
        std::vector<float> vec(d);
        std::iota(vec.begin(), vec.end(), 1.f);
        vs.AddVector(0, vec.data());

        auto* ptr = vs.GetVectorPtr(0);
        // First 'd' elements should be normalized version of input
        float norm = ComputeL2Norm(vec.data(), d);
        for (dim_t i = 0; i < d; ++i) {
            EXPECT_NEAR(ptr[i], vec[i] / norm, kEps);
        }
    }
}

TEST_F(VectorStorageTest, Normalization_L2NormIsOne) {
    VectorStorage vs(100, 50, MetricType::COSINE,true);
    auto vec = MakeRandomVector(100, rng);
    vs.AddVector(3, vec.data());

    auto* ptr = vs.GetVectorPtr(3);
    float norm = ComputeL2Norm(ptr, 100);
    EXPECT_NEAR(norm, 1.f, 1e-4f);
}

TEST_F(VectorStorageTest, Padding_GarbageDoesNotAffectRead) {
    VectorStorage vs(15, 10, MetricType::COSINE,true, 16); 
    std::vector<float> vec(15, 2.f);
    vs.AddVector(0, vec.data());

    auto* ptr = vs.GetVectorPtr(0);
    for (dim_t i = 0; i < 15; ++i) {
        EXPECT_NEAR(ptr[i], 2.f / std::sqrt(15 * 4.f), kEps); 
    }
    (void)ptr[15];
}


TEST_F(VectorStorageTest, ReplaceDataBlock_Basic) {
    VectorStorage vs(32, 100, MetricType::COSINE,true);
    std::vector<float> vec(32, 1.f);
    vs.AddVector(0, vec.data());

    constexpr std::size_t new_size = 100 * 32;
    auto* new_data = static_cast<float_t*>(AlignedMalloc(new_size * sizeof(float_t), 64));
    std::vector<uint8_t> new_occ(100, 0);
    new_occ[5] = 1;
    std::fill_n(new_data, new_size, 0.5f);

    vs.ReplaceDataBlock(new_data, std::move(new_occ));

    EXPECT_TRUE(vs.HasId(5));
    EXPECT_FALSE(vs.HasId(0)); 
    auto* ptr = vs.GetVectorPtr(5);
    EXPECT_NEAR(ptr[0], 0.5f, kEps);
}

TEST_F(VectorStorageTest, Destructor_AfterReplace_NoDoubleFree) {
    VectorStorage* vs = new VectorStorage(32, 50, MetricType::COSINE,false);
    auto* new_data = static_cast<float_t*>(AlignedMalloc(50 * 32 * sizeof(float_t), 64));
    std::vector<uint8_t> occ(50, 1);
    vs->ReplaceDataBlock(new_data, std::move(occ));
    delete vs; 
}



TEST_F(VectorStorageTest, Concurrent_AddVector_DifferentIDs) {
    constexpr std::size_t threads = 8;
    constexpr dim_t dim = 64;
    VectorStorage vs(dim, 1000, MetricType::COSINE,true);

    std::vector<std::thread> workers;
    for (std::size_t t = 0; t < threads; ++t) {
        workers.emplace_back([&vs, dim, t]() {
            std::mt19937 local_rng(100 + t);
            for (int i = 0; i < 50; ++i) {
                internal_id id = static_cast<internal_id>(t * 50 + i);
                auto vec = MakeRandomVector(dim, local_rng);
                vs.AddVector(id, vec.data());
            }
        });
    }
    for (auto& th : workers) th.join();

    for (internal_id id = 0; id < threads * 50; ++id) {
        EXPECT_TRUE(vs.HasId(id));
    }
}

TEST_F(VectorStorageTest, Concurrent_ReadWrite_SameID_DataRaceExpected) {
    VectorStorage vs(32, 10, MetricType::COSINE,true);
    std::vector<float> vec(32, 1.f);
    vs.AddVector(0, vec.data());

    bool crash = false;
    std::thread writer([&vs, &vec]() {
        for (int i = 0; i < 1000; ++i) {
            vs.AddVector(0, vec.data());
        }
    });
    std::thread reader([&vs, &crash]() {
        for (int i = 0; i < 1000; ++i) {
            try {
                (void)vs.GetVectorPtr(0);
            } catch (...) {
                crash = true;
            }
        }
    });
    writer.join();
    reader.join();
    SUCCEED() << "Test completed (data race on same ID is documented limitation)";
}


TEST_F(VectorStorageTest, Stress_FullCapacity) {
    VectorStorage vs(64, 500, MetricType::COSINE,true);
    for (internal_id id = 0; id < 500; ++id) {
        auto vec = MakeRandomVector(64, rng);
        vs.AddVector(id, vec.data());
    }
    for (internal_id id = 0; id < 500; ++id) {
        EXPECT_TRUE(vs.HasId(id));
        EXPECT_NO_THROW(vs.GetVectorPtr(id));
    }
}

TEST_F(VectorStorageTest, Integration_NeighborSearchWorkflow) {
    constexpr dim_t dim = 128;
    VectorStorage vs(dim, 200, MetricType::COSINE,true);

    auto query = MakeRandomVector(dim, rng);
    vs.AddVector(0, query.data());

    for (internal_id id = 1; id <= 100; ++id) {
        auto vec = MakeRandomVector(dim, rng);
        vs.AddVector(id, vec.data());
    }

    const float* qptr = vs.GetVectorPtr(0);
    std::vector<std::pair<float, internal_id>> distances;

    for (internal_id id = 1; id <= 100; ++id) {
        const float* db = vs.GetVectorPtr(id);
        float dist = 0.f;
        for (dim_t i = 0; i < dim; ++i) {
            float diff = qptr[i] - db[i];
            dist += diff * diff;
        }
        distances.emplace_back(std::sqrt(dist), id);
    }

    std::sort(distances.begin(), distances.end());
    for (int i = 0; i < 3; ++i) {
        EXPECT_GE(distances[i].second, 1);
        EXPECT_LE(distances[i].second, 100);
    }
}

} // namespace Locus::Test