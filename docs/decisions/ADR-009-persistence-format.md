# ADR-009: Persistence Format

**Status:** Accepted (Phase 4). Proposed by the builder; owner review pending.

## Context

Indexes need to be saved to and loaded from disk for the CLI, service, and benchmarking.
The format must support flat, HNSW, and IVF indexes.

## Options Considered

### Option A: Directory with meta.json + arrays.npz
- Pros: Human-readable metadata; numpy's npz is efficient for arrays; one directory per
  index is easy to manage; format version in metadata enables migration.
- Cons: Two files per index.

### Option B: Single pickle file
- Pros: Simple.
- Cons: Pickle is a security risk; not human-readable; version changes break silently;
  loads arbitrary code.

### Option C: SQLite database
- Pros: Single file, queryable.
- Cons: Over-engineered for this use case; arrays don't map naturally to tables.

## Decision

One directory per index containing:
- `meta.json`: format version (integer), index type, metric, dim, parameters, seed,
  id list, counts.
- `arrays.npz`: vectors; for HNSW: levels + links packed as CSR (offsets/targets per
  layer); for IVF: centroids + list offsets/members.

Format version starts at 1. Loading an unsupported version raises a clear error.

## Consequences

- **Measured:** Round-trip test: identical search results before and after save/load for
  flat and HNSW (both selection rules).
- **Negative:** Two files; CSR packing adds complexity to persist.py.
- **Risks:** Format version changes require migration code; for now, only version 1 exists.

## When I Would Choose Differently

For a production system with millions of vectors, a memory-mapped format (like FAISS's
`.faissindex`) would be faster. For this project's scale, npz is fine.
