# Glossary

Terms used in this project, each with an example from the codebase.

---

**Vector embedding** — A fixed-length array of floats that represents an item (image, word,
document) in a continuous space where similar items are close together. In this project,
Fashion-MNIST images are 784-dimensional vectors and GloVe words are 25-dimensional.

**Ground truth** — The correct answer for a query, computed by exhaustive (exact) search.
Used to measure whether an approximate method returns the right neighbours. In this project,
ground truth is computed by `flat.py` or verified from the ann-benchmarks HDF5 file.

**Recall@k** — The fraction of the true top-k neighbours that an approximate method actually
returns, averaged over all queries. `recall@10 = 0.95` means 9.5 out of 10 true neighbours
are found on average. Computed by `eval.py`.

**QPS** — Queries per second. Measured as `n_queries / wall_clock_seconds`, single-threaded,
one query per call. In this project, 100 warm-up queries are discarded before measuring.
Computed by `eval.measure_queries()`.

**p95 latency** — The 95th percentile of per-query latency in milliseconds. 95% of queries
complete within this time. Useful for understanding the worst-case user experience.

**Angular distance** — A distance metric between vectors: `1 − cos(θ)`, equivalent to
`1 − dot(a/‖a‖, b/‖b‖)`. Zero for identical directions, 1 for orthogonal vectors, 2 for
opposite. In this project, vectors are L2-normalised once at insert time, then distance is
`1 − dot`. GloVe-25 uses angular distance.
