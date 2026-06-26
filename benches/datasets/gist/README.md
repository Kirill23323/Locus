# GIST Dataset

960-dimensional GIST image descriptors.

## Metric

Euclidean distance (L2)

## Files

- gist-960-euclidean_base.fvecs - 1,000,000 vectors × 960D
- gist-960-euclidean_query.fvecs - 1,000 query vectors
- gist-960-euclidean_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

