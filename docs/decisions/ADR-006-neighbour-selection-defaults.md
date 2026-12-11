# ADR-006: Neighbour Selection Defaults

**Status:** Accepted (Phase 4). Proposed by the builder; owner review pending.

## Context

HNSW has two neighbour selection rules: simple (Algorithm 3, closest M) and heuristic
(Algorithm 4, diversity-aware). The choice affects graph quality and recall.

## Options Considered

### Option A: Default to heuristic, extendCandidates=False, keepPrunedConnections=False
- Pros: Matches hnswlib defaults; better recall in clustered data; produces more diverse
  connections.
- Cons: Slightly slower insert (extra distance computations for the diversity check).

### Option B: Default to simple
- Pros: Simpler to understand; slightly faster insert.
- Cons: Worse recall in clustered data where many close neighbours are redundant.

## Decision

Both rules are implemented and switchable via `selection="simple"|"heuristic"`. The
benchmark tests both. extendCandidates=False, keepPrunedConnections=False (matching
hnswlib's choices).

## Consequences

- **Measured:** Both pass all invariant and correctness tests.
- **Negative:** The heuristic rule is harder to explain (requires understanding why
  diversity helps).
- **Risks:** None; both are well-tested.

## When I Would Choose Differently

If only one rule were allowed by time, heuristic is the better default for clustered data.
