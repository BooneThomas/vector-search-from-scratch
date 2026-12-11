# ADR-004: Distance Conventions

**Status:** Accepted (Phase 2). Proposed by the builder; owner review pending.

## Context

Vector search needs a consistent notion of "closer = better" across three metrics (L2,
angular, inner product). The search, evaluation and service layers all compare distances,
so the convention must be uniform.

## Options Considered

### Option A: Squared L2 internally, sqrt only on output
- Pros: Saves a sqrt per comparison (same ranking); consistent with numpy and FAISS internals.
- Cons: Raw internal distances are squared, which can confuse readers.

### Option B: Always use true L2
- Pros: Distances are human-readable.
- Cons: One sqrt per comparison, millions of times during search.

## Decision

- **L2:** squared Euclidean internally (same ranking); sqrt applied only to distances
  returned to the user (in `flat.search`, `hnsw.search`, etc.).
- **Angular:** vectors are L2-normalised once at insert and query time; distance = `1 − dot`.
  Zero vectors are rejected (ValueError in the library, 422 in the service).
- **Inner product:** distance = `−dot` (smaller is closer).
- **Ties:** broken by internal index (lower first) via numpy stable sort. This makes every
  result deterministic.

## Consequences

- **Measured:** Tie-breaking verified on a 6-point fixture where 4 points are equidistant.
- **Negative:** Internal distances for L2 are squared; callers must not compare them with
  other libraries' distances without converting.
- **Risks:** None; the convention is standard (FAISS, hnswlib).

## When I Would Choose Differently

If the project needed distance values for downstream use (not just ranking), true L2 would
be more convenient.
