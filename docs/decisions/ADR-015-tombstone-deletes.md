# ADR-015: Tombstone deletes for HNSW and Flat indexes

**Status:** Accepted (Phase X4). Proposed by the builder; owner review pending.

## Context

Vector indexes often need to delete entries. The question is whether to remove the vector
from the graph (which requires reconnecting neighbours) or to mark it as deleted (tombstone)
and filter it from results.

## Options Considered

### A. Physical delete (remove from graph)
- Pro: no memory waste, no recall degradation over time
- Con: expensive for HNSW — must reconnect neighbours, may break connectivity

### B. Tombstone delete (chosen)
- Pro: O(1) delete, graph connectivity preserved, simple implementation
- Con: wasted memory, gradual recall degradation as tombstones accumulate

### C. Lazy physical delete (mark + periodic compaction)
- Pro: best of both — fast deletes, clean index after compaction
- Con: more complex to implement

## Decision

Implement tombstone deletes. The `_deleted` set stores internal indices of deleted nodes.
Search traverses deleted nodes for connectivity but excludes them from results.

## Results (2000 vectors, 32-D, L2, HNSW heuristic, M=12, ef=40)

| Delete % | Live | Recall@10 |
|----------|------|-----------|
| 0% | 2000 | 0.968 |
| 10% | 1800 | 0.966 |
| 20% | 1600 | 0.964 |
| 30% | 1400 | 0.958 |
| 40% | 1200 | 0.950 |
| 50% | 1000 | 0.946 |
| 60% | 800 | 0.932 |
| 70% | 600 | 0.922 |
| 80% | 400 | 0.765 |

## Consequences

- Recall degrades gracefully: only 2.2% loss at 30% deletion, 3.6% at 50%
- Sharp cliff at 80%: recall drops to 0.765 as most graph paths go through tombstones
- In production, trigger a rebuild when the tombstone ratio exceeds ~50%
- Memory is not reclaimed — deleted vectors and their links remain allocated
- The tombstone set is not persisted (lost on save/load) — a production system
  would need to store it

## When I Would Choose Differently

For high-delete workloads (> 50% churn), use lazy physical delete with periodic compaction.
For append-only workloads (the common case), tombstones are unnecessary overhead.
