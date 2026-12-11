# Open Decisions

Decisions taken during the build that were not settled by the plan. The owner should review these.

| # | Decision | Chosen | Main alternative | ADR | Effort to reverse |
|---|----------|--------|------------------|-----|-------------------|
| 1 | Language and stack | Python 3.12, numpy, h5py, pytest, ruff, mypy, FastAPI | Rust/C++ | ADR-001 | High (full rewrite) |
| 2 | Test strategy | Four layers, `data` marker, 80% coverage | Two layers (unit + integration) | ADR-002 | Medium |
| 3 | Datasets and subsets | Fashion-MNIST full + GloVe first 100k | Both full | ADR-003 | Low (change subset size) |
| 4 | Distance conventions | Squared L2 internally, sqrt on output; ties by index | True L2 everywhere | ADR-004 | Low |
| 5 | HNSW data structures | Python lists + batched distances | CSR arrays from the start | ADR-005 | Medium (rewrite graph code) |
| 6 | Neighbour selection | Both simple + heuristic, switchable | Only heuristic | ADR-006 | Low |
| 7 | k-means and IVF params | nlist=4*sqrt(n), sample=50*nlist, 25 iter | Fixed nlist | ADR-007 | Low |
| 8 | Benchmark design | Custom runner, single-threaded, matched params | ann-benchmarks Docker | ADR-008 | Low |
| 9 | Persistence format | meta.json + arrays.npz per index | Pickle | ADR-009 | Medium |
| 10 | Service scope | Flat + HNSW only; IVF via CLI | All three in API | ADR-010 | Low |
| 11 | Static site | Vanilla HTML/CSS/JS, inline SVG | React SPA or D3 | ADR-011 | Low |
| 12 | Filtered search | Both pre and post, user-selectable | Only post-filter | ADR-012 | Low |
| 13 | Product quantisation | PQ with ADC, configurable M and K | Scalar quantisation | ADR-013 | Low |
| 14 | Semantic demo model | all-MiniLM-L6-v2 (Apache 2.0, 384-D) | mpnet-base-v2 | ADR-014 | Low |
| 15 | Delete strategy | Tombstone (mark + filter) | Physical delete | ADR-015 | Low |
