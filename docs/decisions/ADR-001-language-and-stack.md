# ADR-001: Language and Stack

**Status:** Accepted (Phase 0). Proposed by the builder; owner review pending.

## Context

The project builds a vector search engine from scratch for a portfolio project. The owner
needs to explain every line in interviews. The build environment is a CPU-only Linux VM
with 2 cores and 7.6 GiB RAM.

## Options Considered

### Option A: Python 3.12 + numpy
- Pros: Owner's strongest language; readable; numpy provides vectorised maths; large
  ecosystem for testing and web frameworks; fast to develop.
- Cons: Slower than compiled languages for graph traversal; higher memory overhead.

### Option B: Rust
- Pros: Fast, memory-safe, no GC pauses.
- Cons: Owner would need to learn Rust; slower development; harder to explain in interviews;
  no numpy equivalent as mature.

### Option C: C++
- Pros: Maximum performance; hnswlib and FAISS are written in C++.
- Cons: Memory management complexity; slower development; harder to explain.

## Decision

Python 3.12 with numpy for vectorised distance computation. The speed gap with C++
libraries is expected, measured, and explained — not hidden.

Stack: numpy, h5py, pytest/hypothesis, ruff, mypy, FastAPI, matplotlib, hnswlib and
faiss-cpu (benchmark only). All pinned exactly in `pyproject.toml`.

## Consequences

- **Measured:** Python 3.12.16 installed via uv; all dependencies installed in ~30s.
- **Negative:** The own HNSW will be 1–2 orders of magnitude slower than hnswlib (H1).
  This is a known, accepted weakness.
- **Risks:** If numpy vectorisation is not enough for the benchmark budget, we may need to
  subset the data (ADR-008 budget rule).

## When I Would Choose Differently

If the goal were a production library competing on speed, Rust or C++ would be the right
choice. For a portfolio project where explainability and development speed matter, Python
is correct.
