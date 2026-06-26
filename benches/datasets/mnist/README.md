# MNIST Dataset

Handwritten digits (28×28 = 784 dimensions).

## Metric

Euclidean distance (L2)


## Files

- mnist-784-euclidean_base.fvecs - 60,000 vectors × 784D
- mnist-784-euclidean_query.fvecs - 10,000 query vectors
- mnist-784-euclidean_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

