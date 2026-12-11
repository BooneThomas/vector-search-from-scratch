# Data Card

## Datasets

### Fashion-MNIST-784-Euclidean

| Property | Value |
|----------|-------|
| Source | [ann-benchmarks.com](http://ann-benchmarks.com/) |
| File | `fashion-mnist-784-euclidean.hdf5` |
| SHA-256 | `7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07` |
| Licence | MIT (Zalando Research) |
| Base vectors | 60,000 (full train set) |
| Query vectors | 10,000 (test set); first 1,000 used in benchmark |
| Dimensions | 784 |
| Metric | L2 (Euclidean) |
| Dtype | float32 |
| Value range | 0.0 – 255.0 |
| Norm range | 548.9 – 5,839.7 (mean 3,098.8) |
| Zero vectors | 0 |
| Exact duplicate rows | 0 |
| Ground truth | Supplied in HDF5 (`neighbors` key), 100 nearest per query |
| Ground truth verification | Brute-force check on 200 queries: 200/200 exact match (as sets of top-10) |

### GloVe-25-Angular

| Property | Value |
|----------|-------|
| Source | [ann-benchmarks.com](http://ann-benchmarks.com/) (original: Stanford NLP GloVe) |
| File | `glove-25-angular.hdf5` |
| SHA-256 | `51004cb0ae962159f0db507a51fec2b395de14b166f55976c89f16bd2f8b6391` |
| Licence | Public Domain Dedication and License v1.0 (PDDL) |
| Full base vectors | 1,183,514 |
| **Subset used** | **First 100,000** base vectors |
| Query vectors | 10,000 (test set); first 1,000 used in benchmark |
| Dimensions | 25 |
| Metric | Angular (cosine distance = 1 − cos_sim) |
| Dtype | float32 |
| Value range | −10.05 – 10.10 |
| Norm range | 0.075 – 17.08 (mean 4.78) |
| Zero vectors | 0 |
| Exact duplicate rows | 0 |
| Ground truth | **Computed by own flat index** on the 100k subset (k=100) |
| Ground truth file | `data/glove-25-100k-gt.npz` (gitignored) |
| Ground truth SHA-256 | `83750f51ee94a6a9c93978cf8cf5d01f36c37429b0e6c71e01258b711571d1ee` |

## Subset Rule

Subsets use the **first N rows** of the train and test arrays. This is deterministic
without a seed or ID file: row 0 through row N−1, in the order they appear in the HDF5
file.

The supplied GloVe ground truth (`neighbors` key in the HDF5) refers to indices in the
full 1.18M base set and is therefore **invalid** for the 100k subset. The own ground truth
was computed by brute-force angular distance on the 100k subset.

## HDF5 Keys

| Key | Shape (Fashion-MNIST) | Shape (GloVe-25) |
|-----|----------------------|-------------------|
| `train` | (60000, 784) | (1183514, 25) |
| `test` | (10000, 784) | (10000, 25) |
| `neighbors` | (10000, 100) | (10000, 100) |
| `distances` | (10000, 100) | (10000, 100) |

## Deviations From the Plan

| Item | Expected | Actual |
|------|----------|--------|
| Download URL | `http://ann-benchmarks.com/...` | Same URL, but Python urllib got 403; used curl instead |
| Fashion-MNIST norms | Not specified | Very large (549–5840), because pixel values are 0–255, not normalised |
