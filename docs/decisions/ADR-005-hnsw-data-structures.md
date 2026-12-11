# ADR-005: HNSW Data Structures and Batching Rule

**Status:** Accepted (Phase 3). Proposed by the builder; owner review pending.

## Context

HNSW needs data structures for the layered graph and an efficient way to compute
distances during search. The choice affects readability, performance, and persistence.

## Options Considered

### Option A: Python lists (links[node][layer] = [neighbours])
- Pros: Simple, readable, easy to modify during insert; direct mapping to the paper's
  pseudocode.
- Cons: Higher memory per node than packed arrays; slower iteration than numpy.

### Option B: Packed CSR arrays from the start
- Pros: Lower memory, faster iteration.
- Cons: Hard to modify during insert (CSR is immutable-ish); less readable; premature
  optimisation.

## Decision

Python lists for the in-memory graph. CSR packing only for persistence (save/load).

**Batching rule:** distances to all unvisited neighbours of the popped node are computed
in one `compute_distances()` call. This is the main performance lever — it replaces N
individual numpy calls with one batched call, reducing Python-level overhead.

## Consequences

- **Measured:** HNSW build of 2,000 × 32 vectors in ~1.3s; recall@10 ≥ 0.95 at
  ef_search=200; all structural invariants pass (degree limits, no self-links,
  no duplicates, entry point on top layer).
- **Negative:** Python lists use more memory than packed arrays. This is measured and
  reported separately as "process peak RSS" in the benchmark.
- **Risks:** Very large indexes (>100k) will use significant memory. For this project's
  scale (60k–100k), it is acceptable.

## When I Would Choose Differently

For a production library or indexes above 1M vectors, packed arrays or a Rust/C++
implementation would be necessary.
