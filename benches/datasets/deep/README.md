# DEEP10M Dataset

96-dimensional image descriptors from GoogLeNet.

## Metric

Angular distance (cosine similarity)


## Files

- deep-image-96-angular_base.fvecs - 10,000,000 vectors × 96D
- deep-image-96-angular_query.fvecs - 10,000 query vectors
- deep-image-96-angular_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

