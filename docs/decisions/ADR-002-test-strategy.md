# ADR-002: Test Strategy

**Status:** Accepted (Phase 0). Proposed by the builder; owner review pending.

## Context

The project implements non-trivial algorithms (HNSW, IVF, k-means) where subtle bugs can
lower recall without raising exceptions. A strong test strategy is needed to catch these.

## Options Considered

### Option A: Four test layers (unit, fixture, interface, data)
- Pros: Unit tests for small functions; fixture tests with hand-computed answers for
  algorithm correctness; interface tests for CLI and API; data tests on real datasets for
  end-to-end validation. The `data` marker lets CI skip real-dataset tests.
- Cons: More test infrastructure.

### Option B: Two layers (unit + integration)
- Pros: Simpler.
- Cons: No hand-computed fixture tests; harder to pinpoint algorithm bugs; real-dataset
  tests mixed with unit tests.

## Decision

Four test layers in `tests/`:
1. `tests/unit/` — distance functions, selection rules, evaluation metrics, validation.
2. `tests/fixture/` — hand-made datasets with hand-computed expected results.
3. `tests/interface/` — CLI and FastAPI TestClient.
4. `tests/data/` — real datasets, marked with `@pytest.mark.data`.

Coverage threshold: 80% on `src/vecsearch`. hypothesis for property-based testing of
search correctness.

## Consequences

- **Measured:** Test infrastructure runs in <1s with the placeholder test.
- **Negative:** More files to maintain.
- **Risks:** None significant; the fixture tests are the main defence against subtle bugs.

## When I Would Choose Differently

For a simple CRUD application, two layers would suffice. The four-layer approach is
justified by the algorithmic complexity of HNSW and IVF.
