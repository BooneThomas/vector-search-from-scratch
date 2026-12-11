# ADR-007: k-means and IVF Parameters

**Status:** Accepted (Phase 5). Proposed by the builder; owner review pending.

## Context

IVF-Flat needs k-means to partition the space. The number of clusters (nlist) and the
training sample size affect quality and speed.

## Options Considered

### Option A: nlist = round(4 * sqrt(n)), sample = min(n, 50*nlist)
- Pros: Standard heuristic (FAISS documentation recommends similar); scales with data size;
  sample large enough for good centroids.
- Cons: May under-partition for very large datasets.

### Option B: Fixed nlist (e.g., 256)
- Pros: Simple.
- Cons: Too many clusters for small data, too few for large.

## Decision

- `nlist = round(4 * sqrt(n))` by default (can be overridden).
- Training sample: `min(n, 50 * nlist)` vectors, using the first rows after a seeded shuffle.
- k-means++ initialisation (seeded), Lloyd iterations, max 25 iterations or convergence < 1e-4.
- Empty cluster handling: re-seed with the point farthest from its centroid.
- `train()` must be called before `add()`; calling `add()` first raises RuntimeError.

## Consequences

- **Measured:** k-means recovers 3 well-separated clusters exactly; IVF with nprobe=nlist
  returns the same result as flat search; recall rises monotonically with nprobe.
- **Negative:** The training step is an extra API call that HNSW doesn't need.
- **Risks:** None for this project's scale.

## When I Would Choose Differently

For streaming data where the distribution shifts, online k-means or a train-on-first-N
approach would be better.
