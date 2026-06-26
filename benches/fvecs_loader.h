#pragma once
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>

struct FVecsDataset
{   
    std::vector<float> data;
    size_t count = 0;
    size_t dim = 0;
};

struct IVecsDataset
{
    std::vector<int> data;
    size_t count = 0;
    size_t k = 0;
};

inline FVecsDataset LoadFVecs(const std::string& filename,size_t max_vectors = SIZE_MAX)
{
    std::ifstream file(filename, std::ios::binary);

    
    if (!file)
    {
        throw std::runtime_error(
            "Cannot open file: " + filename);
    }

    FVecsDataset ds;

    while (file && ds.count < max_vectors)
    {
        int dim;

        file.read(
            reinterpret_cast<char*>(&dim),
            sizeof(int));

        if (!file)
            break;

        if (ds.count == 0)
            ds.dim = static_cast<size_t>(dim);

        std::vector<float> vec(dim);

        file.read(
            reinterpret_cast<char*>(vec.data()),
            dim * sizeof(float));

        ds.data.insert(
            ds.data.end(),
            vec.begin(),
            vec.end());

        ds.count++;
    }

    return ds;
    
}

inline IVecsDataset LoadIVecs(const std::string& filename, size_t max_vectors = SIZE_MAX)
{
    std::ifstream file(filename, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot open file: " + filename);
    }

    IVecsDataset ds;

    while (file && ds.count < max_vectors)
    {
        int k;

        file.read(
            reinterpret_cast<char*>(&k),
            sizeof(int));

        if (!file)
            break;

        if (ds.count == 0)
            ds.k = static_cast<size_t>(k);

        std::vector<int> ids(k);

        file.read(
            reinterpret_cast<char*>(ids.data()),
            k * sizeof(int));

        ds.data.insert(
            ds.data.end(),
            ids.begin(),
            ids.end());

        ds.count++;
    }

    return ds;

}
