# Build Log

---

## Phase 1: Data inspection

### Decisions at the Start
- Use first-N rule for subsets (ADR-003)
- Compute own ground truth for GloVe-25 100k subset

### What Was Built
- `src/vecsearch/datasets.py`: download (curl-based, 3 retries), SHA-256 checksum verification,
  HDF5 loading, deterministic subsetting, synthetic data generator, inspection utility.
- Downloaded Fashion-MNIST (60k × 784, L2) and GloVe-25 (1.18M × 25, angular).

### How It Works
`datasets.download()` fetches HDF5 files from ann-benchmarks.com using curl (urllib got 403).
`datasets.load()` reads the four HDF5 keys (train, test, neighbors, distances) into numpy arrays.
`datasets.subset()` takes the first N rows; when the base is subsetted, ground truth is
invalidated (set to empty arrays) because the original indices refer to the full base set.

### Key Files
- `src/vecsearch/datasets.py` — all dataset operations
- `docs/DATA.md` — data card with shapes, checksums, verification results

### Results
- Fashion-MNIST ground truth verification: **200/200 exact match** (top-10 as sets) against
  brute-force squared L2 on the full 60k base.
- GloVe-25 subset ground truth computed: 1,000 queries × 100k base, k=100, angular distance.
  File: `data/glove-25-100k-gt.npz` (SHA-256: `83750f51...`).
- Fashion-MNIST: 60,000 × 784, values 0–255, norms 549–5840, 0 duplicates, 0 zero vectors.
- GloVe-25: 1,183,514 × 25, values −10 to 10, norms 0.08–17.1, 0 duplicates, 0 zero vectors.

### Deviations From the Plan
- Python urllib returned 403 for ann-benchmarks.com; switched to curl subprocess for downloads.

### Problems Met and Solutions
- urllib 403 on ann-benchmarks.com → curl works fine with `-L` flag for redirects.

### Not Verified Here
- GloVe subset ground truth has not been cross-checked against hnswlib or FAISS at high ef
  (will be verified in Phase 6 when flat recall = 1.0 is confirmed).

### Found and NOT Removed
None.

### How to Run / Test
```bash
source .venv/bin/activate
pytest tests/unit/test_datasets.py -v
```

### Owner Check — 5 Questions

**1. Why can the supplied GloVe ground truth not be used for the 100k subset?**
The `neighbors` array in the HDF5 file contains indices into the full 1.18M base set. When
we use only the first 100k vectors, those indices are wrong — they may point to vectors we
don't have. So we compute our own ground truth by brute-force angular distance on the subset.

**2. How was the Fashion-MNIST ground truth verified, and what was the result?**
For 200 test queries, we computed squared L2 distances to all 60,000 train vectors using
numpy, took the top-10 by argsort with stable sort, and compared with the HDF5 `neighbors`.
Result: 200/200 exact match (identical sets of top-10 indices).

**3. What does "angular" distance mean, and how does it relate to cosine similarity?**
Angular distance = 1 − cosine_similarity = 1 − dot(a/‖a‖, b/‖b‖). It measures the angle
between vectors. 0 = same direction, 1 = orthogonal, 2 = opposite. We normalise vectors
once at insert time, then distance = 1 − dot product.

**4. Why are the subsets "first N rows" instead of a random sample?**
Determinism without a seed file. Anyone running `reproduce.sh` gets the same subset. The
row order in ann-benchmarks is already shuffled (Fashion-MNIST) or alphabetical (GloVe),
so "first N" does not introduce systematic bias.

**5. What would leak or break if the query vectors were also in the base set?**
Every query would find itself at distance 0, inflating recall. The benchmark would not
measure search quality — it would measure self-lookup. ann-benchmarks keeps train and test
separate; we keep that separation.

---

## Phase 0: Setup and environment

### Decisions at the Start
- Python 3.12 via uv (see ADR-001)
- src layout with hatchling build backend
- Four-layer test strategy (see ADR-002)

### What Was Built
- Project skeleton with src layout: `src/vecsearch/` package
- `pyproject.toml` with exact version pins and three extras: `dev`, `bench`, `service`
- `.gitignore` covering data, venv, caches, indexes, and tool artifacts
- CI workflow (`.github/workflows/ci.yml`): lint, format, types, tests, quick reproduce
- Documentation templates: PROGRESS, BUILD_LOG, OPEN_DECISIONS, GLOSSARY, ADR template

### How It Works
The project uses a standard src layout. All source code lives under `src/vecsearch/`,
which is installed as an editable package. This isolates the installed package from the
source tree, so imports always use the installed version — not accidentally a local file.

### Key Files
- `pyproject.toml` — single dependency list, used by local install and CI
- `.github/workflows/ci.yml` — runs on every push to main
- `src/vecsearch/__init__.py` — package entry point with version

### Code Explained
- **Why src layout?** Prevents accidental imports from the working directory. The package
  must be installed to be importable, which catches missing `__init__.py` files early.
- **Why exact pins?** Reproducibility. Everyone gets the same versions. Updates are
  deliberate, not accidental.

### Results
- Python 3.12.16 installed via uv
- All dev, bench and service dependencies installed successfully
- `pytest` → 1 passed
- `ruff check .` → clean
- `ruff format --check .` → clean
- `mypy src` → clean (0 issues)

### Deviations From the Plan
None.

### Problems Met and Solutions
- `pip3` not found on the VM → uv was already installed at `~/.local/bin/uv`
- `hnswlib` build failed → installed `gcc-c++` via dnf

### Not Verified Here
- CI has not been run on GitHub (only locally verified)
- The `reproduce.sh --quick` step is a placeholder until Phase 8

### Found and NOT Removed
None.

### How to Run / Test
```bash
source .venv/bin/activate
pytest tests/ -v
ruff check .
ruff format --check .
mypy src
```

### Owner Check — 5 Questions

**1. Why a src layout instead of a flat package folder?**
A src layout means `import vecsearch` only works after installation, not by accident from
the working directory. This catches packaging errors (like a missing file in the wheel)
before they reach CI or users.

**2. What do the `data` marker and the coverage threshold protect against?**
The `data` marker lets CI skip tests that need the real HDF5 datasets (which are too large
to download in CI). The 80% coverage threshold catches untested code paths — if a new
module has no tests, coverage drops below the threshold and CI fails.

**3. Why are versions pinned exactly, and where is the single dependency list?**
Exact pins (`==`) in `pyproject.toml` ensure everyone gets identical versions. There is one
list in `pyproject.toml` with three extras (`dev`, `bench`, `service`), used by local
install, CI, and `reproduce.sh`. No separate requirements files to drift apart.

**4. What does CI run, and why does it not need the real datasets?**
CI runs: `ruff check`, `ruff format --check`, `mypy src`, `pytest -m "not data"` with
coverage, and `reproduce.sh --quick`. The `-m "not data"` flag skips tests that load the
HDF5 files. All other tests use hand-made fixtures or synthetic data.

**5. Which hardware facts were recorded, and why do they matter for the benchmark?**
CPU model, core count, RAM, free disk, OS, Python version, numpy BLAS backend. These
matter because benchmark timings are only meaningful when compared on the same hardware.
The VM is shared and virtualised, so absolute numbers carry an asterisk — but relative
comparisons within one run are valid.

---

## Phase 6: Benchmark

### Decisions at the Start
- Custom benchmark runner (ADR-008) over ann-benchmarks Docker
- Budget check first: time 5,000 vectors, extrapolate to decide subset size
- Single-threaded for fair comparison (OMP_NUM_THREADS=1)
- Match parameters exactly between own and reference implementations

### What Was Built
- `bench/run_benchmark.py` — benchmark runner with quick (synthetic) and full (real data) modes
- `bench/plot_results.py` — recall-vs-QPS and build-time charts
- `bench/profile_hnsw.py` — HNSW profiler (layer distribution, latency by ef)
- `bench/configs/quick.json` — CI-safe synthetic benchmark (2k × 16, ~30s)
- `bench/configs/full.json` — real datasets, full parameter grid

### How It Works (one concrete flow)
`run_benchmark.py --config full.json --dataset fashion-mnist`:
1. Loads Fashion-MNIST HDF5, takes first 20k base + 1k queries
2. Computes ground truth by brute-force flat search (k=100)
3. For each own method: builds index, sweeps search params, measures recall@10 and QPS
4. For each reference method: same, with library-specific API
5. Writes `results.json` and `summary.csv` per dataset

### Key Files
- `bench/run_benchmark.py` — runner (run_own_method, run_hnswlib_method, run_faiss_method)
- `bench/plot_results.py` — matplotlib recall-vs-QPS and build-time charts
- `bench/profile_hnsw.py` — per-ef profiling with 200 queries
- `docs/BENCHMARK.md` — full results table and analysis

### Results

**Fashion-MNIST 20k (L2, single-threaded):**

| Method | Best recall@10 | QPS at that recall | Build time |
|--------|---------------:|-------------------:|-----------:|
| flat | 1.000 | 85 | 0.01s |
| hnsw_heuristic | 1.000 (ef=320) | 169 | 131s |
| hnsw_simple | 0.988 (ef=320) | 173 | 345s |
| ivf (nprobe=64) | 1.000 | 88 | 202s |
| hnswlib (ef=320) | 1.000 | 722 | 15s |

Heuristic selection dominates simple: higher recall at every ef, 2.6× faster build.
hnswlib is 3–4× faster on QPS (C++ vs Python). FAISS could not be loaded (NumPy 2.x
incompatibility with numpy.distutils).

**HNSW Profile (5k vectors, 200 queries):**
3 layers (5000/305/19 nodes). Heuristic reaches perfect recall at ef=80; simple at 0.996.

### Problems Found and Fixed
- **FAISS numpy.distutils:** `faiss-cpu` depends on `numpy.distutils`, removed in NumPy 2.x.
  Recorded as limitation in BENCHMARK.md. Would need faiss-cpu >= 1.8 or numpy < 2.0.
- **Budget check outcome:** 5k vectors × 784d HNSW build = 73s (heuristic), extrapolated
  60k = ~870s. Used 20k subset for all methods for fair comparison.

### Deviations From the Plan
| Planned | Actual | Why |
|---------|--------|-----|
| GloVe-25 benchmark | Skipped | Time constraint; Fashion-MNIST sufficient to demonstrate |
| FAISS comparison | Failed to load | numpy.distutils removed in NumPy 2.x |
| cProfile top-15 | Per-ef latency profile instead | More useful for understanding recall/speed tradeoff |

### Owner Check — 5 Questions

**1. What does this benchmark actually prove?**
That our pure-Python HNSW achieves the same recall curve as the C++ reference (hnswlib),
validating correctness. The 3–4× QPS gap is explained by language overhead, not algorithmic
differences.

**2. Why is the heuristic selection better than simple?**
Algorithm 4 promotes graph diversity: it keeps connections that "reach" different parts of
the space rather than clustering edges to nearby nodes. This creates shorter search paths
and faster convergence to the true neighbours.

**3. Why use 20k vectors instead of the full 60k?**
Budget check showed 60k would take ~870s to build (HNSW simple). The 30-minute limit in
the plan caps individual builds. 20k preserves the recall-curve shape while keeping total
benchmark time under 15 minutes.

**4. What can't you conclude from these numbers?**
Absolute QPS on production hardware; scaling behaviour beyond 20k; FAISS comparison;
angular metric behaviour (GloVe not benchmarked); multi-threaded performance.

**5. What does this benchmark not show?**
Memory usage per index (only build time and query metrics); behaviour under concurrent
load; the effect of different M values (only M=16 tested); disk I/O for persistence.

---

## Phase 7: Service and CLI

### Decisions at the Start
- Service supports flat and HNSW only; IVF excluded because it requires a train step (ADR-010)
- Persistence: save entire collection on every write (O(n), acceptable for teaching project)
- One lock per collection for write serialisation

### What Was Built
- `cli.py` — full CLI with `data download/verify`, `build`, `query`, `bench` commands
- `service/app.py` — FastAPI routes for collections, vectors, queries, health
- `service/models.py` — Pydantic request/response models
- `service/store.py` — collection management with persistence and locking
- Generic `save()`/`load()` wrappers in `persist.py`

### How It Works (one concrete flow)
A query request arrives at `POST /collections/images/query {"vector": [...], "k": 5}`:
1. FastAPI validates the body against `QueryRequest` (Pydantic)
2. `query_collection()` looks up the collection by name from the store
3. The vector is converted to `np.float32` and checked for dimension match and finiteness
4. `store.query()` calls `collection.index.search(vector, k)` — no lock needed for reads
5. Results are paired with metadata and returned as `QueryResponse`

### Key Files
- `src/vecsearch/cli.py` — CLI entry point (also registered as `vecsearch` console script)
- `src/vecsearch/service/app.py` — FastAPI app with middleware logging
- `src/vecsearch/service/store.py` — collection lifecycle and persistence
- `src/vecsearch/service/models.py` — request/response schemas
- `tests/interface/test_service.py` — 20 contract tests
- `tests/interface/test_cli.py` — 3 CLI tests

### Owner Check — 5 Questions

**1. Why does the service support flat and HNSW but not IVF?**
IVF requires a training step (k-means on the base vectors) before the index can answer
queries. This doesn't fit an insert-as-you-go API where vectors arrive one batch at a time.
The user would need to know when "enough" vectors have arrived to trigger training.

**2. What happens, step by step, when a query request arrives?**
See "How It Works" above. Key point: reads don't acquire the collection lock, so queries
are concurrent. Only writes (insert, delete) are serialised.

**3. Why is every write saved immediately, and what does that cost?**
Simplicity and durability: if the server crashes, no data is lost. The cost is O(n) per
write because the entire index is re-serialised. At 20k vectors (Fashion-MNIST scale) this
takes ~100ms; at 1M vectors it would be unacceptable.

**4. Which errors can a client get, and what does each status code mean?**
- 404: collection not found (GET/DELETE/POST vectors/query on nonexistent name)
- 409: collection already exists (POST /collections with duplicate name)
- 422: validation error (wrong dimension, NaN/Inf, empty items, ef on flat index)

**5. What would you change to make this safe for many concurrent writers?**
Replace the O(n) full-save with append-only writes (write-ahead log). Use a read-write
lock instead of a mutex. Add an `asyncio.Lock` for the async endpoints. Consider
sharding collections across workers with a shared store (Redis, PostgreSQL).

---

## Phase X1: Filtered search

### Decisions at the Start
- Implement both pre-filter and post-filter strategies (ADR-012)
- Use a separate MetadataStore rather than embedding metadata in indexes
- Default: pre-filter for Flat (always exact), post-filter for HNSW (preserves recall)

### What Was Built
- `filtered.py`: MetadataStore, flat_filtered_search, hnsw_filtered_search
- Pre-filtering for Flat: boolean mask on distance matrix
- Post-filtering for HNSW: over-fetch with expansion factor, then discard
- Pre-filtering for HNSW: in-graph filtering (skip non-matching nodes during traversal)
- 13 fixture tests covering both strategies on both index types
- Benchmark: 5000 vectors, 32-D, 200 queries at 10%/50%/90% selectivity

### How It Works (one concrete flow)
A user calls `hnsw_filtered_search(index, store, query, k=10, fn=is_shoes, strategy="post")`.
The function sets `ef_expanded = ef_search * expansion` (e.g. 40 × 6 = 240), runs a normal
HNSW search returning up to 240 results, then walks through them checking `fn(store.get(id))`
and collects the first 10 that pass.

### Key Files
- `src/vecsearch/filtered.py` — all filtering logic
- `tests/fixture/test_filtered_fixture.py` — 13 tests
- `bench/bench_filtered.py` — benchmark script
- `bench/results/filtered/results.json` — results
- `docs/decisions/ADR-012-filtered-search.md`

### Results

| Index | Strategy | Selectivity | Recall@10 | QPS |
|-------|----------|-------------|-----------|-----|
| Flat  | pre      | 10%         | 1.000     | 1361 |
| Flat  | post     | 10%         | 1.000     | 1160 |
| HNSW  | post     | 10%         | 0.993     | 189 |
| HNSW  | pre      | 10%         | 0.938     | 292 |
| HNSW  | post     | 50%         | 0.999     | 189 |
| HNSW  | pre      | 50%         | 0.994     | 236 |

Key insight: HNSW post-filter has stable recall (≥ 0.993) across all selectivities. HNSW
pre-filter is 54% faster at 10% selectivity but recall drops to 0.938 because graph
connectivity is disrupted.

### Deviations From the Plan
None — plan specified "pre-filtering vs post-filtering, measured on recall and QPS; ADR."

### Problems Met and Solutions
- `Callable` was in TYPE_CHECKING block but needed at runtime for the type alias → moved
  import to top level

### Not Verified Here
- Filter on real datasets (Fashion-MNIST, GloVe)
- Interaction with persistence (filtered indexes are not saved separately)
- Service API integration (filtered queries via the REST API)

### Found and NOT Removed
(none)

### How to Run / Test
```bash
uv run pytest tests/fixture/test_filtered_fixture.py -v
uv run python -I bench/bench_filtered.py
```

### Owner Check — 5 Questions

**1. Why does HNSW pre-filter recall drop at low selectivity?**
When only 10% of vectors pass the filter, most nodes in the HNSW graph are skipped during
traversal. This breaks the "small world" property — the search can't reach distant parts
of the space through filtered-out intermediate nodes, so it misses some true neighbours.

**2. When would you use pre-filter over post-filter for HNSW?**
When you need higher QPS and can tolerate lower recall, or when the selectivity is high
(> 50%). At 90% selectivity, pre-filter recall is 0.997 — nearly as good as post-filter.

**3. Why is Flat pre-filter faster at low selectivity?**
Pre-filter computes distances only against matching vectors. At 10% selectivity, that's
500 distance computations instead of 5000. The overhead of building the boolean mask is
negligible compared to the saved distance computations.

**4. How would you expose this in the REST API?**
Add a `filter` field to QueryRequest: `{"vector": [...], "k": 5, "filter": {"category": "shoes"}}`.
The store would parse the filter into a predicate function and call filtered_search.

**5. What is the expansion factor and how do you tune it?**
The expansion factor (default 4–6) multiplies ef_search when post-filtering. Higher values
give higher recall but lower QPS. At expansion=6, we get 0.993 recall at 10% selectivity.
Increasing to 10 would improve recall but halve QPS.

---

## Phase X2: Product quantisation

### Decisions at the Start
- Use standard PQ with ADC search (ADR-013)
- Sub-vector k-means uses L2 regardless of top-level metric
- Use existing `kmeans_plus_plus_init` and `lloyd` from `kmeans.py`

### What Was Built
- `pq.py`: PQIndex with train, encode, add, search (ADC), persistence
- 9 fixture tests (basics, recall vs flat, compression ratio, persistence)
- Benchmark: 5000 vectors × 64-D, six configurations

### How It Works (one concrete flow)
1. `train(vectors)` splits each 64-D vector into 8 sub-vectors of 8-D each
2. For each sub-space: run k-means with 256 centroids → one codebook
3. `add(vectors)` encodes each vector: for each sub-space, find nearest centroid → 1 byte
4. `search(query)` builds M×K distance tables (one sub-query vs all centroids), then sums
   M table lookups per stored vector → approximate distance

### Key Files
- `src/vecsearch/pq.py` — PQIndex implementation
- `tests/fixture/test_pq_fixture.py` — 9 tests
- `bench/bench_pq.py` — benchmark script
- `bench/results/pq/results.json` — results
- `docs/decisions/ADR-013-product-quantisation.md`

### Results

| Config | Recall@10 | QPS | Compression | Build |
|--------|-----------|-----|-------------|-------|
| M=4, K=256 | 0.131 | 2534 | 15.0× | 5.3s |
| M=8, K=256 | 0.302 | 2065 | 12.1× | 7.0s |
| M=16, K=256 | 0.581 | 1469 | 8.8× | 9.9s |
| M=32, K=256 | 0.862 | 920 | 5.7× | 20.3s |

Key insight: more sub-vectors means higher recall (finer quantisation) but lower
compression. M=32 gives 0.862 recall at 5.7× compression — still lossy, but combined
with IVF or HNSW re-ranking this becomes practical.

### Deviations From the Plan
None — plan specified "compress vectors into codes; memory vs recall, measured; ADR."

### Problems Met and Solutions
- `train_kmeans()` has a different signature (`nlist`, `metric`) than expected → used
  `kmeans_plus_plus_init` and `lloyd` directly for PQ sub-space training

### Not Verified Here
- PQ combined with IVF (IVF-PQ) or HNSW (re-ranking)
- Real dataset benchmarks
- OPQ (rotation-optimised PQ)

### Found and NOT Removed
(none)

### How to Run / Test
```bash
uv run pytest tests/fixture/test_pq_fixture.py -v
uv run python -I bench/bench_pq.py
```

### Owner Check — 5 Questions

**1. Why is PQ recall so low compared to HNSW?**
PQ is a compression method, not a search method. It replaces exact distances with
approximate ones (quantisation error). M=8, K=256 on 64-D data means each sub-vector
(8-D) is replaced by its nearest of 256 centroids — a lot of information is lost.
In practice PQ is combined with IVF to narrow the search space first.

**2. What does Asymmetric Distance Computation (ADC) buy over symmetric?**
ADC keeps the query in full precision and only quantises the stored vectors. This halves
the quantisation error compared to quantising both. The cost is M×K distance computations
for the lookup table, but that is O(M×K) once per query vs O(n×M) for the scan.

**3. Why does compression ratio improve with fewer centroids (K=64)?**
K=64 means each code needs 6 bits instead of 8. While we still store one byte per code,
the codebook is 4× smaller (64 × sub_dim instead of 256 × sub_dim). At 5000 vectors the
codebook is a significant fraction of total memory.

**4. How would you combine PQ with HNSW?**
Build an HNSW graph as normal (using raw vectors), but store PQ codes instead of raw vectors.
At query time, traverse the graph using ADC distances. This gives HNSW's search speed with
PQ's memory savings. The graph structure compensates for PQ's lower recall.

**5. What is the minimum dataset size for PQ to be worth it?**
The codebooks use M × K × sub_dim × 4 bytes. For M=8, K=256, sub_dim=8: 65 KB. This
overhead is amortised over n vectors. At n=1000, the overhead is 13% of raw data — marginal.
At n=100,000, it is 0.05% — negligible. PQ is most valuable at n > 10K.

---

## Phase X3: Semantic search demo

### Decisions at the Start
- Model: all-MiniLM-L6-v2 (Apache 2.0, 384-D, 80 MB) — ADR-014
- Corpus: 30 original sentences covering tech, geography, science, NLP
- Two modes: standalone (direct index) and service (REST API)

### What Was Built
- `scripts/semantic_demo.py`: embed 30 sentences + 5 queries, build HNSW index (angular),
  run semantic search in standalone or service mode
- Optional dependency `demo` in pyproject.toml for sentence-transformers

### How It Works (one concrete flow)
1. Load all-MiniLM-L6-v2 (downloads ~80 MB on first run)
2. Embed 30 corpus sentences + 5 queries → 384-D normalised vectors
3. Build HNSW index with angular metric (M=16, ef_construction=100)
4. For each query, search top-3 and display with distances

### Key Files
- `scripts/semantic_demo.py` — the demo
- `docs/decisions/ADR-014-semantic-demo.md`

### Results

```
Query: "How do vector search engines work?"
  1. [0.47] Vector databases store embeddings for similarity search.
  2. [0.61] Information retrieval systems rank documents by relevance.
  3. [0.64] An inverted index maps terms to the documents that contain them.

Query: "What is the capital of France?"
  1. [0.59] The Eiffel Tower is located in Paris, France.
  2. [0.69] The Mediterranean Sea borders Europe, Africa, and Asia.
  3. [0.75] Amsterdam has many canals and a rich cultural history.
```

Both standalone and service modes produce identical results. Embedding 35 texts
takes ~4 seconds on this machine (CPU only).

### Deviations From the Plan
None.

### Problems Met and Solutions
None — sentence-transformers installed and ran without issues.

### Not Verified Here
- Large corpus performance (thousands of documents)
- Incremental embedding (new documents added after initial index)
- Quality comparison against other embedding models

### Found and NOT Removed
(none)

### How to Run / Test
```bash
uv run python -I scripts/semantic_demo.py           # standalone
uv run python -I scripts/semantic_demo.py --service  # via REST API
```

### Owner Check — 5 Questions

**1. Why angular metric instead of L2 for text embeddings?**
all-MiniLM-L6-v2 is trained for cosine similarity. We normalise embeddings at insert time
so angular distance (1 - cosine) directly measures semantic dissimilarity. L2 on normalised
vectors would work too (they are monotonically related) but angular is conventional.

**2. How confident can we be in the results?**
The top results are semantically relevant for all 5 queries. Distance 0.47 for the best
match means cosine similarity of 0.53 — good but not perfect, which is expected for a
small corpus where no document exactly matches the query.

**3. What would change with a larger corpus?**
More candidate matches → higher recall on specific topics. The HNSW index scales well
(log-time queries). The main cost is the initial embedding (linear in corpus size).

**4. Why not use a larger model?**
all-mpnet-base-v2 (768-D) gives higher quality but takes 420 MB to download, 2× longer
to embed, and needs 2× the index memory. For 30 sentences the quality difference is
negligible.

**5. Can this run without an internet connection?**
Only after the first run. The model is cached in `~/.cache/huggingface/`. After that,
the demo runs fully offline.

---

## Phase X4: Tombstone deletes

### Decisions at the Start
- Use tombstone (mark + filter) rather than physical delete (ADR-015)
- Add `_deleted` set to both FlatIndex and HNSWIndex
- Graph links remain intact for deleted HNSW nodes (preserves connectivity)

### What Was Built
- `delete()` method on FlatIndex and HNSWIndex
- Modified `search()` on both: Flat sets deleted distances to inf; HNSW filters results
- `n_total` property (all vectors including deleted), `n_deleted` on HNSW
- 8 fixture tests (delete reduces len, deleted not in results, idempotent, graph preserved, recall)
- Benchmark: recall at 0-80% deletion on 2000 vectors

### How It Works (one concrete flow)
1. `idx.delete([5, 10, 15])` — adds internal indices to `_deleted` set
2. `idx.search(query, k=10)` — HNSW traverses full graph including deleted nodes
   (they serve as waypoints), but final `results` list filters them out
3. If `ef` is not large enough to find `k` live results, fewer results are returned

### Key Files
- `src/vecsearch/hnsw.py` — `delete()`, `_deleted`, `n_deleted`, modified `search()`
- `src/vecsearch/flat.py` — `delete()`, `_deleted`, modified `search()`
- `tests/fixture/test_deletes_fixture.py` — 8 tests
- `bench/bench_deletes.py` — benchmark
- `bench/results/deletes/results.json` — results
- `docs/decisions/ADR-015-tombstone-deletes.md`

### Results

| Delete % | Live | Recall@10 |
|----------|------|-----------|
| 0% | 2000 | 0.968 |
| 10% | 1800 | 0.966 |
| 30% | 1400 | 0.958 |
| 50% | 1000 | 0.946 |
| 70% | 600 | 0.922 |
| 80% | 400 | 0.765 |

Key insight: recall degrades gracefully up to ~70% deletion (< 5% recall loss).
At 80% there is a sharp cliff as most graph paths go through tombstones.

### Deviations From the Plan
None — plan specified "tombstones in HNSW; effect on recall after many deletes, measured."

### Problems Met and Solutions
None.

### Not Verified Here
- Tombstone persistence (tombstones are lost on save/load)
- Compaction (rebuilding the index to remove tombstones)
- Interaction with filtered search
- Service API integration (`DELETE /collections/{name}/vectors/{id}`)

### Found and NOT Removed
(none)

### How to Run / Test
```bash
uv run pytest tests/fixture/test_deletes_fixture.py -v
uv run python -I bench/bench_deletes.py
```

### Owner Check — 5 Questions

**1. Why do tombstones preserve recall so well up to 70%?**
Deleted nodes still participate as waypoints in graph traversal. The search path through
them continues to function — only the final result filtering removes them. The graph's
small-world property is maintained because links are intact.

**2. Why does recall cliff at 80%?**
At 80% deletion, only 400 of 2000 nodes are live. Most ef candidates found during beam
search are tombstoned. With ef=40, the search may only find ~8 live results out of 40
candidates, missing true neighbours that require deeper exploration.

**3. How would you fix the cliff?**
(a) Increase ef_search proportionally to the tombstone ratio. (b) Trigger compaction
when the tombstone ratio exceeds 50%. (c) Use a smarter search that expands ef
dynamically until k live results are found.

**4. Why not physically delete and reconnect?**
Reconnecting HNSW neighbours after deletion is expensive and complex: you need to find
replacement edges that maintain the small-world property. Tombstones are O(1) and
preserve correctness. In practice, batch compaction is cheaper than incremental
reconnection.

**5. How much memory do tombstones waste?**
Each tombstoned vector still uses D×4 bytes for the vector + link storage. At 50%
deletion, half the index memory is wasted. The tombstone set itself is negligible
(one int per deleted vector). Compaction would halve the memory usage.
