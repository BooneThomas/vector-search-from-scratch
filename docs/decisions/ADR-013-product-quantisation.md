# ADR-013: Product quantisation

**Status:** Accepted (Phase X2). Proposed by the builder; owner review pending.

## Context

Storing raw float32 vectors uses 4 bytes per dimension. For 5000 vectors at 64-D,
that is 1.28 MB. At scale (millions of vectors, hundreds of dimensions), memory becomes
the bottleneck. Product Quantisation (PQ) compresses vectors by splitting each into M
sub-vectors and encoding each sub-vector as a byte index into a learned codebook.

## Options Considered

### A. Scalar quantisation (uint8 per dimension)
- Pro: simple, 4× compression, no training
- Con: limited compression, recall loss on high-dimensional data

### B. Product quantisation (chosen)
- Pro: configurable compression (5× to 23× in our tests), well-understood tradeoff
- Con: requires training step (k-means per sub-space), lossy

### C. OPQ (Optimized PQ with rotation)
- Pro: better recall than PQ at the same compression
- Con: more complex (requires SVD or orthogonal Procrustes rotation)

## Decision

Implement standard PQ with ADC (Asymmetric Distance Computation). The query is NOT
quantised; instead, a distance lookup table is precomputed per sub-vector, then
distances are summed across codes. This gives better recall than symmetric DC.

## Results (5000 vectors, 64-D, L2, 200 queries, k=10)

| Config | Recall@10 | QPS | Compression | Build |
|--------|-----------|-----|-------------|-------|
| M=4, K=256 | 0.131 | 2534 | 15.0× | 5.3s |
| M=8, K=256 | 0.302 | 2065 | 12.1× | 7.0s |
| M=16, K=256 | 0.581 | 1469 | 8.8× | 9.9s |
| M=32, K=256 | 0.862 | 920 | 5.7× | 20.3s |
| M=8, K=64 | 0.167 | 2160 | 22.7× | 0.8s |
| M=8, K=128 | 0.238 | 2108 | 17.6× | 1.8s |

## Consequences

- More sub-vectors = higher recall but lower compression and slower build
- More centroids per sub-space = higher recall (K=256 >> K=64)
- At M=32 (sub_dim=2), recall reaches 0.862 at 5.7× compression
- PQ alone is too lossy for high recall; in practice it is paired with IVF (IVF-PQ)
  to scan only relevant clusters, or with HNSW as a re-ranker
- ADC search is fast (table lookups + additions) — higher QPS than raw flat at high compression

## When I Would Choose Differently

For recall > 0.95 at reasonable compression, use IVF-PQ or HNSW + PQ re-ranking. For
very low dimensions (< 32), scalar quantisation or no compression at all is simpler
and sufficient.
