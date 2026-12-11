# ADR-010: Service Scope

**Status:** Accepted (Phase 7). Proposed by the builder; owner review pending.

## Context

The project plan calls for a FastAPI service that wraps the vector search library. We need
to decide which index types the service supports and how persistence works.

## Options Considered

### Option A: Support flat and HNSW only (chosen)
- Pros: Both support incremental insert. Simple insert-as-you-go API.
- Cons: IVF requires a train step before queries work, which does not fit an insert-as-you-go API.

### Option B: Support all three index types
- Pros: Complete coverage.
- Cons: IVF's train step complicates the API; either the user must call a train endpoint or
  inserts silently fail until training completes. Confusing UX.

### Option C: Flat only
- Pros: Simplest.
- Cons: Misses the most interesting index type (HNSW).

## Decision

Option A. The service supports `flat` and `hnsw` collections. IVF is available through
the library and CLI but not the HTTP API.

**Persistence:** every successful write saves the entire collection to disk under
`VECSEARCH_DATA_DIR` (default `./vecsearch-data`). This is O(n) per write — a known
weakness, acceptable for a teaching project.

**Concurrency:** one `threading.Lock` per collection. Writes are serialised.

## Consequences

- Users who need IVF must use the CLI or Python API directly.
- The O(n) write cost means the service slows down as collections grow. For a production
  system, we would switch to append-only writes with periodic compaction.
- The per-collection lock prevents concurrent writes to the same collection but does not
  block queries. Under heavy write load, this could cause contention.

## When I Would Choose Differently

If the service were a user-facing product, I would support all index types (Option B)
and add an explicit `/train` endpoint or auto-train trigger for IVF. The O(n) save-on-write
would need to become append-only or write-ahead logging. For concurrent access beyond
a single process, I would use a proper database backend or at least a reader-writer lock
instead of a mutex.
