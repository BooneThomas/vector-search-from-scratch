# ADR-012: Filtered search strategy

**Status:** Accepted (Phase X1). Proposed by the builder; owner review pending.

## Context

Users often need to combine nearest-neighbour search with metadata filters (e.g. "find
similar images where category = shoes"). There are two strategies:

- **Pre-filter**: exclude non-matching vectors before or during search
- **Post-filter**: search the full index, then discard non-matching results

The choice affects recall (correctness) and QPS (throughput), and the tradeoff depends
on the index type and the **selectivity** (fraction of vectors that pass the filter).

## Options Considered

### A. Pre-filtering only
- **Flat**: apply a boolean mask before distance computation. Exact results.
- **HNSW**: skip non-matching nodes during graph traversal.
- Pro: fast when few vectors match (fewer distances computed)
- Con: HNSW graph connectivity is disrupted; recall drops at low selectivity

### B. Post-filtering only
- Search the full index with over-fetch (multiply ef by an expansion factor), then discard
  results that don't match the filter.
- Pro: graph connectivity is preserved; recall stays high
- Con: wasted computation on non-matching results; QPS does not improve with selectivity

### C. Both strategies, user-selectable (chosen)
- Expose `strategy="pre"` and `strategy="post"` parameters
- Default: `pre` for Flat (always exact), `post` for HNSW (higher recall)

## Decision

Implement both strategies. Default Flat to pre-filter and HNSW to post-filter.

## Results (5000 vectors, 32-D, L2, 200 queries, k=10)

| Index | Strategy | Selectivity | Recall@10 | QPS |
|-------|----------|-------------|-----------|-----|
| Flat  | pre      | 10%         | 1.000     | 1361 |
| Flat  | post     | 10%         | 1.000     | 1160 |
| HNSW  | post     | 10%         | 0.993     | 189 |
| HNSW  | pre      | 10%         | 0.938     | 292 |
| Flat  | pre      | 50%         | 1.000     | 1064 |
| Flat  | post     | 50%         | 1.000     | 1021 |
| HNSW  | post     | 50%         | 0.999     | 189 |
| HNSW  | pre      | 50%         | 0.994     | 236 |
| Flat  | pre      | 90%         | 1.000     | 894 |
| Flat  | post     | 90%         | 1.000     | 932 |
| HNSW  | post     | 90%         | 1.000     | 189 |
| HNSW  | pre      | 90%         | 0.997     | 220 |

## Consequences

- Flat pre-filter is always exact and faster at low selectivity (17% gain at 10% pass)
- HNSW post-filter maintains recall > 0.99 at all selectivities but constant QPS
- HNSW pre-filter trades recall for speed: 54% faster at 10% selectivity but recall drops to 0.938
- At high selectivity (90%) the strategies converge
- The expansion factor (default 4–6) is the main tuning knob for post-filter

## When I Would Choose Differently

If the filter is always very selective (< 5% pass), a pre-filtered flat scan may outperform
HNSW entirely. For highly selective filters on large datasets, a specialised structure like
a partitioned HNSW (one graph per category) would be better.
