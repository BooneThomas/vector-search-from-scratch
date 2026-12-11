# ADR-008: Benchmark Design

**Status:** Accepted (Phase 6). Proposed by the builder; owner review pending.

## Context

We need to compare our own implementations (Flat, HNSW simple/heuristic, IVF) against
reference libraries (hnswlib, FAISS) on real datasets. The benchmark must produce
reproducible numbers on a shared cloud VM with limited resources.

## Options Considered

### Option A: Use ann-benchmarks framework as-is
- Pros: Standard, well-known.
- Cons: Heavy Docker setup, overkill for two datasets. Does not benchmark our own code.

### Option B: Custom runner with matching parameters (chosen)
- Pros: Measure exactly what we want; same M/ef/nprobe for own and reference; JSON output
  for easy plotting; flock guard prevents double runs.
- Cons: More code to maintain.

### Option C: Notebooks only
- Pros: Interactive exploration.
- Cons: Not reproducible from the command line, harder to version.

## Decision

Option B. Custom benchmark runner (`bench/run_benchmark.py`) with:

- **Single-threaded** execution (OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1) for fair
  comparison on shared hardware.
- **Matching parameters**: M=16, ef_construction=100, same ef_search sweep [10..320] for
  HNSW; same nprobe sweep [1..64] for IVF.
- **Subset sizes**: Fashion-MNIST 20k (HNSW build ~5 min), GloVe-25 100k (time permitting).
- **Ground truth**: computed by brute-force flat search (not from HDF5, since subsets
  invalidate the shipped neighbours).
- **Metrics**: recall@10, QPS (median of 3 runs, 100 warm-up), p50/p95 latency, build time.
- **Output**: JSON per dataset + CSV summary + PNG plots.

## Consequences

- Benchmarks take 15–30 min on this hardware. The flock guard prevents accidental parallel runs.
- Results are deterministic given the same seed and hardware, but absolute QPS varies
  with VM load. The `environment()` metadata captures load average and hardware.

## When I Would Choose Differently

If the project targeted a production audience rather than learning, I would use the
ann-benchmarks Docker framework (Option A) for wider comparability: its results are
directly comparable with the leaderboard. I would also add multi-threaded benchmarks
and batch query measurements, since those reflect real deployment patterns. For more
than two datasets, a configuration DSL or YAML would scale better than hand-written JSON.
