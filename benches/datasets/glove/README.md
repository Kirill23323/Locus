# GloVe Dataset

Word embeddings from [ann-benchmarks.com](http://ann-benchmarks.com).

## Metric

Angular distance (cosine similarity)

## Files

- glove-25-angular_base.fvecs - 1,183,514 vectors × 25D
- glove-50-angular_base.fvecs - 1,183,514 vectors × 50D
- glove-100-angular_base.fvecs - 1,183,514 vectors × 100D
- glove-200-angular_base.fvecs - 1,183,514 vectors × 200D
- *_query.fvecs - 10,000 query vectors
- *_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

