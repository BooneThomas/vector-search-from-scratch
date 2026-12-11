# ADR-003: Datasets and Subsets

**Status:** Accepted (Phase 1). Proposed by the builder; owner review pending.

## Context

The project benchmarks vector search on public ann-benchmarks datasets. The full GloVe
dataset has 1.18M vectors, which would make the own Python HNSW build prohibitively slow.

## Options Considered

### Option A: Fashion-MNIST full (60k) + GloVe first 100k
- Pros: Both datasets fit in memory; HNSW build is feasible within budget; Fashion-MNIST
  uses the original ground truth; GloVe subset gets own ground truth.
- Cons: GloVe subset ground truth must be computed separately.

### Option B: Both datasets full
- Pros: Uses original ground truth for both.
- Cons: GloVe at 1.18M vectors would take hours for HNSW build in Python.

### Option C: Both datasets subsetted to 20k
- Pros: Fast builds.
- Cons: Too small for meaningful benchmark; Fashion-MNIST works fine at 60k.

## Decision

Fashion-MNIST: full 60,000 base vectors, first 1,000 queries (from 10,000 test).
GloVe-25: first 100,000 base vectors, first 1,000 queries.

Subsets use the first-N rule (deterministic, no seed needed). The supplied GloVe ground
truth is invalid for the subset (indices refer to the full set), so ground truth is
computed by own brute-force flat index (angular distance, k=100).

## Consequences

- **Measured:** GloVe ground truth computed in ~30s for 1,000 queries × 100k base.
- **Negative:** The GloVe ground truth file is not committed (781 KB .npz, gitignored);
  it must be recomputed by `reproduce.sh`.
- **Risks:** None; the brute-force computation is exact and fast.

## When I Would Choose Differently

If the own HNSW build were fast enough (e.g., with C extensions), using the full GloVe
dataset with the supplied ground truth would be simpler.
