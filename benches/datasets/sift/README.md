# SIFT Dataset

128-dimensional SIFT descriptors from [ann-benchmarks.com](http://ann-benchmarks.com).

## Metric

Euclidean distance (L2)

## Files

- sift-128-euclidean_base.fvecs - 1,000,000 vectors × 128D
- sift-128-euclidean_query.fvecs - 10,000 query vectors
- sift-128-euclidean_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

