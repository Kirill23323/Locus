# NYTimes Dataset

New York Times articles (256-dimensional topic vectors).

## Metric

Angular distance (cosine similarity)

## Files

- nytimes-256-angular_base.fvecs - 290,000 vectors × 256D
- nytimes-256-angular_query.fvecs - 10,000 query vectors
- nytimes-256-angular_groundtruth.ivecs - Top-100 nearest neighbors

## Download

```bash
bash download.sh
```

## Convert to fvecs

```bash
python3 convert.py
```

