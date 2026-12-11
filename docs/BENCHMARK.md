# Benchmark Results

All numbers were measured on the build machine (ARM aarch64, 2 cores, 7.6 GiB RAM).
Single-threaded execution (`OMP_NUM_THREADS=1`). Numbers will vary with VM load.

## Fashion-MNIST (20,000 × 784, L2)

Ground truth: brute-force flat search (own implementation). 1,000 queries, k=10.
3 measurement repeats, 100 warm-up queries.

### Recall@10 vs QPS

| Method | Params | Recall@10 | QPS (median) | p50 (ms) | p95 (ms) | Build (s) |
|--------|--------|-----------|-------------|----------|----------|-----------|
| flat | — | 1.000 | 85 | 11.4 | 13.6 | 0.01 |
| hnsw_simple | ef=10 | 0.915 | 1,812 | 0.53 | 0.71 | 344.6 |
| hnsw_simple | ef=20 | 0.947 | 1,202 | 0.74 | 1.02 | 344.6 |
| hnsw_simple | ef=40 | 0.965 | 818 | 1.15 | 1.53 | 344.6 |
| hnsw_simple | ef=80 | 0.978 | 520 | 1.85 | 2.69 | 344.6 |
| hnsw_simple | ef=160 | 0.985 | 304 | 3.12 | 4.08 | 344.6 |
| hnsw_simple | ef=320 | 0.988 | 173 | 5.42 | 7.82 | 344.6 |
| hnsw_heuristic | ef=10 | 0.948 | 1,862 | 0.53 | 0.64 | 131.0 |
| hnsw_heuristic | ef=20 | 0.988 | 1,322 | 0.75 | 0.87 | 131.0 |
| hnsw_heuristic | ef=40 | 0.997 | 813 | 1.17 | 1.34 | 131.0 |
| hnsw_heuristic | ef=80 | 0.999 | 499 | 1.94 | 2.23 | 131.0 |
| hnsw_heuristic | ef=160 | 1.000 | 293 | 3.32 | 3.84 | 131.0 |
| hnsw_heuristic | ef=320 | 1.000 | 169 | 5.77 | 6.89 | 131.0 |
| ivf | nprobe=1 | 0.501 | 594 | 0.32 | 10.3 | 201.8 |
| ivf | nprobe=2 | 0.711 | 646 | 0.36 | 10.4 | 201.8 |
| ivf | nprobe=4 | 0.880 | 544 | 0.45 | 10.6 | 201.8 |
| ivf | nprobe=8 | 0.966 | 407 | 0.62 | 12.9 | 201.8 |
| ivf | nprobe=16 | 0.993 | 225 | 1.02 | 33.3 | 201.8 |
| ivf | nprobe=32 | 0.999 | 156 | 1.84 | 29.4 | 201.8 |
| ivf | nprobe=64 | 1.000 | 88 | 3.65 | 35.3 | 201.8 |
| hnswlib | ef=10 | 0.950 | 5,167 | 0.12 | 0.16 | 14.7 |
| hnswlib | ef=20 | 0.988 | 3,761 | 0.16 | 0.22 | 14.7 |
| hnswlib | ef=40 | 0.998 | 2,792 | 0.24 | 0.32 | 14.7 |
| hnswlib | ef=80 | 0.999 | 1,935 | 0.36 | 0.49 | 14.7 |
| hnswlib | ef=160 | 1.000 | 922 | 0.56 | 3.93 | 14.7 |
| hnswlib | ef=320 | 1.000 | 722 | 0.88 | 5.77 | 14.7 |

FAISS could not be benchmarked: `numpy.distutils` was removed in NumPy 2.x and the
installed `faiss-cpu` relies on it. Recorded as a limitation.

### Analysis

**Heuristic selection is strictly better than simple selection** on this dataset. At every
ef_search value, heuristic achieves higher recall (up to +3.3 percentage points at ef=10)
with similar or slightly better QPS. It also builds 2.6× faster (131s vs 345s). The
heuristic promotes graph diversity by keeping connections that "reach" different parts of
the space (ADR-006).

**Our HNSW matches hnswlib's recall curve.** At ef=20, both reach recall ≈ 0.988. At
ef=320, both hit 1.000. This confirms our algorithm implementation is correct.

**hnswlib is 3–4× faster on QPS.** This is expected: hnswlib is a C++ library with SIMD
distance computation. Our implementation uses Python loops with batched NumPy distances.
The gap would narrow with a Cython or C extension for the graph traversal.

**IVF reaches high recall but has high p95 latency.** The p95 spikes (10–35 ms) come from
queries whose nearest clusters contain large inverted lists. HNSW has more predictable
latency because every query follows a similar-length graph path.

**Build times are dominated by graph construction.** Flat is instant (0.01s), IVF takes
202s (mostly k-means), HNSW simple takes 345s and heuristic 131s. hnswlib builds in 15s.

### HNSW Profile (5,000 vectors)

Profiled 200 queries on a 5,000-vector index (Fashion-MNIST, M=16, ef_construction=100).

**Graph structure:** 3 layers. Layer 0: 5,000 nodes. Layer 1: 305 nodes. Layer 2: 19 nodes.
The exponential decay matches the theoretical mL = 1/ln(16) ≈ 0.36.

| Selection | ef | Recall@10 | p50 (ms) | p95 (ms) |
|-----------|---:|----------:|---------:|---------:|
| simple | 10 | 0.973 | 0.45 | 12.17 |
| simple | 20 | 0.991 | 0.65 | 13.40 |
| simple | 40 | 0.993 | 1.01 | 20.93 |
| simple | 80 | 0.996 | 1.67 | 31.86 |
| simple | 160 | 0.999 | 2.94 | 40.00 |
| heuristic | 10 | 0.981 | 0.44 | 2.09 |
| heuristic | 20 | 0.996 | 0.64 | 12.11 |
| heuristic | 40 | 0.999 | 1.03 | 10.95 |
| heuristic | 80 | 1.000 | 1.75 | 20.17 |
| heuristic | 160 | 1.000 | 2.99 | 22.48 |

The heuristic selection produces a better-connected graph: it reaches perfect recall at
ef=80 (5,000 vectors) compared to 0.996 for simple. Build time was also lower: 73s vs 250s.

## GloVe-25 (100,000 × 25, angular)

Ground truth: brute-force flat search. 1,000 queries, k=10. 3 repeats, 100 warm-up.

### Recall@10 vs QPS

| Method | Params | Recall@10 | QPS (median) | p50 (ms) | p95 (ms) | Build (s) |
|--------|--------|-----------|-------------|----------|----------|-----------|
| flat | — | 1.000 | 117 | 8.55 | 8.69 | 0.03 |
| hnsw_simple | ef=10 | 0.751 | 3,224 | 0.30 | 0.42 | 557.3 |
| hnsw_simple | ef=20 | 0.855 | 2,189 | 0.44 | 0.62 | 557.3 |
| hnsw_simple | ef=40 | 0.927 | 1,400 | 0.71 | 0.95 | 557.3 |
| hnsw_simple | ef=80 | 0.965 | 823 | 1.21 | 1.52 | 557.3 |
| hnsw_simple | ef=160 | 0.984 | 466 | 2.15 | 2.64 | 557.3 |
| hnsw_simple | ef=320 | 0.993 | 250 | 4.01 | 4.99 | 557.3 |
| hnsw_heuristic | ef=10 | 0.785 | 3,294 | 0.30 | 0.39 | 289.8 |
| hnsw_heuristic | ef=20 | 0.892 | 2,262 | 0.44 | 0.54 | 289.8 |
| hnsw_heuristic | ef=40 | 0.957 | 1,397 | 0.71 | 0.83 | 289.8 |
| hnsw_heuristic | ef=80 | 0.987 | 812 | 1.25 | 1.42 | 289.8 |
| hnsw_heuristic | ef=160 | 0.997 | 453 | 2.22 | 2.53 | 289.8 |
| hnsw_heuristic | ef=320 | 0.999 | 239 | 4.20 | 4.87 | 289.8 |
| ivf | nprobe=1 | 0.411 | 8,120 | 0.11 | 0.23 | 111.2 |
| ivf | nprobe=2 | 0.554 | 6,495 | 0.13 | 0.31 | 111.2 |
| ivf | nprobe=4 | 0.693 | 4,620 | 0.17 | 0.47 | 111.2 |
| ivf | nprobe=8 | 0.805 | 3,074 | 0.26 | 0.76 | 111.2 |
| ivf | nprobe=16 | 0.884 | 1,832 | 0.46 | 1.14 | 111.2 |
| ivf | nprobe=32 | 0.943 | 1,046 | 0.84 | 1.80 | 111.2 |
| ivf | nprobe=64 | 0.977 | 559 | 1.66 | 3.08 | 111.2 |
| hnswlib | ef=10 | 0.772 | 36,012 | 0.03 | 0.04 | 14.1 |
| hnswlib | ef=20 | 0.881 | 22,728 | 0.04 | 0.06 | 14.1 |
| hnswlib | ef=40 | 0.953 | 13,538 | 0.07 | 0.09 | 14.1 |
| hnswlib | ef=80 | 0.986 | 7,825 | 0.13 | 0.16 | 14.1 |
| hnswlib | ef=160 | 0.997 | 4,409 | 0.23 | 0.28 | 14.1 |
| hnswlib | ef=320 | 0.999 | 2,415 | 0.42 | 0.52 | 14.1 |

### Analysis

**Angular (cosine) metric confirms the same patterns as L2.** Heuristic selection is
strictly better: higher recall at every ef value, 1.9× faster build (290s vs 557s).

**hnswlib is ~10× faster on GloVe-25.** The gap is wider than on Fashion-MNIST (3–4×)
because GloVe's low dimensionality (25 vs 784) makes distance computation cheap, exposing
the Python graph traversal overhead more. At ef=40: our heuristic 1,397 QPS vs hnswlib
13,538 QPS. hnswlib's C++ loop dominates the speedup.

**IVF excels at low dimensions.** At nprobe=1, IVF achieves 8,120 QPS — higher than any
own HNSW configuration. The small vectors make centroid distance computation extremely
fast. However, recall at nprobe=1 is only 0.411 on this dataset.

**Our recall curve matches hnswlib.** At ef=40, both heuristic and hnswlib reach recall
~0.955. At ef=320, both reach 0.999. The algorithm is correct on angular data too.

**100k vectors stress-test build time.** Our HNSW simple takes 557s (9.3 min) for 100k
vectors, heuristic 290s (4.8 min). hnswlib builds in 14s — a 20× build speed gap, wider
than the query gap because graph construction is O(n·log(n)) with Python loop overhead.

## Limitations

1. **Single machine, shared VM.** QPS numbers depend on the VM's current load. The
   `environment()` metadata records load average for each run.
2. **20k Fashion-MNIST, 100k GloVe-25.** Our HNSW build takes ~345s for 20k Fashion-MNIST
   (784-D); extrapolating to 60k would exceed the 30-minute budget. GloVe-25 runs at full
   100k (25-D vectors build faster).
3. **No FAISS comparison.** The installed faiss-cpu package is incompatible with NumPy 2.x.
4. **Python overhead.** Our implementations are pure Python with NumPy for distance
   computation. The C++ libraries (hnswlib, FAISS) have fundamentally lower overhead.
5. **No multi-threaded benchmarks.** All measurements are single-threaded.

## Reproducing

```bash
# Quick (synthetic, ~30 seconds)
uv run python bench/run_benchmark.py --config bench/configs/quick.json

# Full Fashion-MNIST (~15 minutes)
uv run python bench/run_benchmark.py --config bench/configs/full.json --dataset fashion-mnist

# GloVe-25 (~18 minutes)
uv run python bench/run_benchmark.py --config bench/configs/glove.json --dataset glove-25

# Generate plots
uv run python bench/plot_results.py bench/results/fashion-mnist/results.json

# Profile HNSW
uv run python bench/profile_hnsw.py
```

## Plots

- `bench/results/fashion-mnist/fashion-mnist_recall_vs_qps.png` — Fashion-MNIST recall@10 vs QPS (log scale)
- `bench/results/fashion-mnist/fashion-mnist_build_time.png` — Fashion-MNIST index build times
- `bench/results/glove-25/glove-25_recall_vs_qps.png` — GloVe-25 recall@10 vs QPS (log scale)
- `bench/results/glove-25/glove-25_build_time.png` — GloVe-25 index build times
