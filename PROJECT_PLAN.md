# Project Plan — Vector Search from Scratch

**Status:** PLANNING — no code has been written yet.
**Owner:** Thomas Boone · **Repository:** `BooneThomas/vector-search-from-scratch` · **Branch:** `main`

---

## 0. Required fields

| Field | Value |
|---|---|
| **Goal** | A vector search engine written from scratch in Python — exact search, HNSW and IVF-Flat — with an honest benchmark against brute force and against two reference libraries (hnswlib, FAISS), a small database service and CLI around it, and documentation that lets the owner explain every line. |
| **Done when** | Phases 0–10 are complete; tests, lint and type checks pass; `scripts/reproduce.sh` regenerates every reported number; every README command has been run from a clean clone; the showcase site builds and is ready for GitHub Pages. |
| **Deadline** | 2026-12-11, 12:15 Europe/Brussels: everything committed and pushed. The build environment is temporary and disappears after that. |
| **Audience** | Job interviews (data / AI / ML engineering) and the MSc Applied IT at Fontys. Portfolio project on GitHub. |
| **Project type** | Mixed: algorithms library + benchmark (research-style honesty) + small API. |
| **Hardware** | One shared cloud VM, CPU only, no GPU. Real specs recorded in Phase 0 (`docs/ENVIRONMENT.md`). Budget per benchmark run: at most 20 minutes. |
| **Data** | Public ann-benchmarks datasets (HDF5, with precomputed ground-truth neighbours): `fashion-mnist-784-euclidean` and `glove-25-angular`. No personal data. Licences verified in Phase 1. |
| **Owner's experience** | Strong: Python, SQL, testing, CI/CD, benchmarking method (an earlier project compared Neo4j and PostgreSQL with warm/cold runs and p50/p95), FastAPI. **New:** approximate nearest-neighbour (ANN) search, HNSW, IVF, k-means internals, quantisation. BUILD_LOG and STUDY_GUIDE therefore explain these step by step with small worked examples. |
| **Git host and branch** | GitHub, `main`. |
| **Language** | All files, code and commit messages in English, except `docs/STUDY_GUIDE.md` (Dutch, simple words). |
| **Presentation part** | On (study guide, §14 of the working method). |

---

## 1. Summary

Vector databases power semantic search and retrieval-augmented generation (RAG). Most engineers
use them as a black box. This project builds the core of one from first principles, so the
owner can explain *how* approximate nearest-neighbour search works, *why* it is fast, and *what
it costs in recall*, with measured numbers.

The engine has three index types behind one interface:

1. **Flat (exact):** compares the query with every vector. Always correct, slow for large data.
   It is the baseline and computes the ground truth.
2. **HNSW** (Hierarchical Navigable Small World, Malkov & Yashunin, arXiv:1603.09320): a layered
   proximity graph searched greedily from the top layer down. Both neighbour-selection rules from
   the paper are implemented (simple and heuristic) and compared.
3. **IVF-Flat** (inverted file): k-means splits the space into clusters; a query only scans the
   `nprobe` nearest clusters.

A benchmark measures recall@10 against speed (queries per second), build time and memory, for
the own implementations and for hnswlib and FAISS on the same data, under the same conditions.
A small FastAPI service and a CLI turn the library into a tiny database. A static showcase site
(GitHub Pages) explains HNSW visually with real search traces exported from the own
implementation, and shows the benchmark results interactively.

### Goals
- G1. Correct, readable implementations of flat search, HNSW (simple and heuristic selection) and
  IVF-Flat, with tests that prove correctness on hand-made data.
- G2. An honest, reproducible benchmark: recall@10 vs QPS curves, build time, memory, with spread
  over repeats and the environment recorded.
- G3. An explanation of the speed gap with the C++ libraries, based on profiling, not guessing.
- G4. A minimal database service (collections, insert, query, persistence) and a CLI.
- G5. Documentation that makes every decision and number traceable, and a Dutch study guide.
- G6. A static showcase site on GitHub Pages: an interactive HNSW explainer driven by real traces
  from the own implementation, and the benchmark results, with their limitations visible.

### Non-Goals
- Distributed or multi-node operation, sharding, replication.
- GPU support.
- Concurrent writers, transactions, crash-safe storage.
- Authentication or multi-tenancy.
- Beating hnswlib or FAISS on speed. They are optimised C++; the aim is correctness,
  understanding and an honest account of the gap.
- Deleting or updating vectors (optional phase X4 only).
- A web application frontend for the service. The showcase site is static: it only reads exported
  JSON and never calls the API.
- Running Python in the browser.

---

## 2. Architecture and approach

```
                 ┌───────────────────────────── vecsearch (library) ─────────────────────────────┐
  data/*.hdf5 ──▶│ datasets.py ──▶ distance.py ◀── flat.py ◀── hnsw.py ◀── ivf.py (+ kmeans.py)   │
                 │                        ▲              ▲          ▲           ▲                  │
                 │                        └──── index.py (common Index protocol, id mapping) ────┘ │
                 │                 eval.py (recall@k, QPS, latency, memory)   persist.py (save/load) │
                 └──────────────▲──────────────────────────▲──────────────────────────▲───────────┘
                                │                          │                          │
                         cli.py (vecsearch)        bench/run_benchmark.py      service/app.py (FastAPI)
                                                           │                          │
                                                  bench/results/*.json/csv/png   VECSEARCH_DATA_DIR
                                                           │
                              bench/export_site_data.py ───┴──▶ site/data/*.json ──▶ site/ (static, GitHub Pages)
```

**Flow of one HNSW query (the flow traced in BUILD_LOG and STUDY_GUIDE):**
1. The query vector is validated (dimension, finite values) and, for the angular metric, normalised.
2. Search starts at the entry point on the top layer.
3. On every layer above 0, a greedy search (beam width 1) moves to the closest neighbour until no
   neighbour is closer; the result becomes the entry point for the next layer down.
4. On layer 0, a beam search with width `ef_search` keeps a candidate heap and a result heap,
   expanding the closest unexpanded candidate until no candidate can improve the results.
5. The `k` closest results are mapped from internal indices to external ids and returned with
   their distances.

**Responsibilities:**

| Component | Responsibility |
|---|---|
| `datasets.py` | Download, checksum and load ann-benchmarks HDF5 files; deterministic subsets; synthetic generator (clearly labelled) for tests and fallback. |
| `distance.py` | The only place with metric logic: squared L2, inner product, angular (via normalised vectors). Batched numpy functions. |
| `index.py` | `Index` protocol, external-id ↔ internal-index mapping, input validation shared by all indexes. |
| `flat.py` | Exact search; ground-truth computation in chunks (bounded memory). |
| `hnsw.py` | HNSW insert and search (paper algorithms 1–5). |
| `kmeans.py` | Seeded k-means++ initialisation and Lloyd iterations. |
| `ivf.py` | IVF-Flat on top of `kmeans.py`. |
| `persist.py` | Save/load of every index type (`.npz` + JSON metadata with a format version). |
| `eval.py` | recall@k, QPS, latency percentiles, build time, memory; written once, reused everywhere. |
| `cli.py` | `vecsearch` command line. |
| `service/` | FastAPI app: collections, insert, query, persistence. |
| `bench/` | Benchmark runner, configs, results, plots; export of the site data. |
| `site/` | Static showcase page (HTML, CSS, plain JavaScript, SVG); reads only `site/data/*.json`. |

---

## 3. Stack

| Choice | What | Why | Alternatives | Why not |
|---|---|---|---|---|
| Python 3.12 (fallback: newest 3.x ≥ 3.10 on the VM) | Language | Owner's strongest language; readable; numpy for vector maths | Rust, C++ | Faster, but harder to explain and slower to build; the point is understanding |
| numpy | Arrays, batched distances | Standard; vectorised maths hides the per-element Python cost | Pure Python lists | Orders of magnitude slower |
| h5py | Read ann-benchmarks HDF5 | The datasets' native format | Converting to `.npy` first | Extra step, extra files |
| pytest, pytest-cov, hypothesis | Tests, coverage, property tests | Owner knows pytest; hypothesis finds edge cases in search code | unittest | Less expressive |
| ruff, mypy | Lint/format, types | Fast, one tool for lint and format; types catch shape mistakes | flake8 + black | Two tools |
| FastAPI, uvicorn, pydantic v2, httpx | Service and its tests | Owner used FastAPI before; automatic OpenAPI docs | Flask | No built-in validation or docs |
| matplotlib | Plots | Standard, static PNGs for the README | plotly | Interactive output not needed |
| hnswlib, faiss-cpu | **Reference implementations in the benchmark only** | The two most used ANN libraries; the honest comparison point | Annoy, ScaNN | Fewer people know them; two references are enough |
| argparse | CLI | No extra dependency | typer, click | One more library for little gain |
| GitHub Actions | CI and Pages deployment | Repository host | — | — |
| Plain HTML/CSS/JavaScript + SVG | Showcase site | No build step, no dependencies, works on GitHub Pages as is, easy to explain | React + a chart library | A build pipeline and dependencies for two small interactive views |

**Pinning:** exact versions (`==`) in `pyproject.toml`, in optional extras `dev`, `bench` and
`service`. One dependency list, used by every install path (local, CI, reproduce script).
numba or C extensions are **not** planned; they are only allowed with an ADR and a measurement
that shows pure numpy cannot finish the benchmark within budget.

**Honest weaknesses:**
- Pure Python + numpy has a high fixed cost per operation; HNSW's many small graph steps suffer
  from it, so the own HNSW will be far slower than hnswlib. This is expected and is measured and
  explained, not hidden.
- Python lists of neighbour lists use much more memory than packed arrays; memory numbers for the
  own implementation are therefore reported separately as "payload" (vectors + link integers) and
  "process peak".
- Single-query timing in Python includes interpreter overhead for every library, including the
  C++ ones; this is stated in the benchmark limitations.
- The VM is shared and virtualised; absolute timings are only comparable within one run.

---

## 4. Data and evaluation protocol

### 4.1 Datasets
| Dataset | File | Base vectors | Queries | Dim | Metric | Ground truth |
|---|---|---|---|---|---|---|
| Fashion-MNIST | `fashion-mnist-784-euclidean.hdf5` | full train: 60,000 | first 1,000 of test | 784 | L2 | supplied file (`neighbors`), verified |
| GloVe-25 | `glove-25-angular.hdf5` | **first 100,000** of train | first 1,000 of test | 25 | angular | **computed by the own flat index** (the supplied ground truth refers to the full 1.18M set, so it is invalid for the subset) |

- Source URL pattern: `http://ann-benchmarks.com/<name>.hdf5`. HDF5 keys: `train`, `test`,
  `neighbors`, `distances`.
- Files go to `data/` (gitignored). SHA-256 checksums are recorded in `docs/DATA.md` and checked
  on every load.
- Subsets use a deterministic rule (first N rows), so no seed or ID file is needed. The rule is
  recorded in `docs/DATA.md`.
- Licences (verify from the original sources in Phase 1 and record): Fashion-MNIST (Zalando
  Research, expected MIT); GloVe (Stanford NLP, expected Public Domain Dedication and License).
- **Fallback** if the downloads fail: `datasets.synthetic_clustered(n, dim, clusters, seed)` —
  Gaussian clusters, labelled **SYNTHETIC** in every doc, result file and plot.

### 4.2 Distance conventions (ADR-004)
- **L2:** squared Euclidean internally (same ranking, no square root per comparison); the square
  root is applied only to distances that are returned.
- **Angular:** vectors are L2-normalised once at insert and at query time; distance = `1 − dot`.
  Zero vectors are rejected (422 in the service, `ValueError` in the library).
- **Inner product:** distance = `−dot` (so that "smaller is closer" holds for every metric).
- Ties are broken by internal index (lower first), so every result is deterministic.

### 4.3 Metrics (implemented once in `eval.py`, Phase 2)
- **recall@k** = |returned ∩ true top-k| / k, averaged over queries. k = 10 everywhere in the
  benchmark.
- **QPS** = queries / wall-clock seconds, single-threaded, one query per call.
- **Latency** p50 and p95 per query (ms).
- **Build time** (s).
- **Memory:** (a) payload bytes computed analytically (vectors + link integers / centroids + list
  ids); (b) peak RSS of a separate process that only builds the index (`resource.getrusage`).
- **Spread:** each configuration is run 3 times; report the median QPS and the min–max range.

### 4.4 Protocol rules
- Ground truth is computed or verified before any ANN result is reported.
- The same base vectors, query set and k are used for every method on a dataset.
- Every method runs single-threaded (hnswlib `set_num_threads(1)`, `faiss.omp_set_num_threads(1)`,
  `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` for the whole benchmark process).
- Warm runs only: 100 warm-up queries per configuration are discarded. This is stated.
- Timings that appear in docs come only from `bench/run_benchmark.py`, run through
  `scripts/reproduce.sh`; never from an interactive session.
- Every result file records: git commit, dataset and subset, method, parameters, library versions,
  Python and numpy versions, `nproc`, CPU model, total RAM, load average before the run, date, and
  the note "shared cloud VM".

### 4.5 Hypotheses (Hypothesis — not a result)
- H1. The own HNSW is 1–2 orders of magnitude slower in QPS than hnswlib at equal recall.
- H2. Heuristic neighbour selection reaches higher recall at the same `ef_search` than simple
  selection, and the difference is larger on GloVe (clustered) than on Fashion-MNIST.
- H3. IVF-Flat needs a large `nprobe` (relative to `nlist`) to reach recall 0.9 on GloVe.
- H4. Most of the own HNSW's search time is spent in Python-level graph bookkeeping (heaps,
  visited set, list access), not in distance computation.

---

## 5. Algorithms

### 5.1 Common `Index` protocol (`index.py`)
```python
class Index(Protocol):
    metric: Metric            # "l2" | "angular" | "ip"
    dim: int
    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None: ...
    def search(self, query: np.ndarray, k: int, **params) -> tuple[list[str | int], np.ndarray]: ...
    def search_batch(self, queries: np.ndarray, k: int, **params) -> tuple[list[list[str | int]], np.ndarray]: ...
    def __len__(self) -> int: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "Index": ...
```
- Validation shared by all indexes: 2-D float32 arrays with the right dimension, finite values,
  unique ids within a batch and against existing ids, `1 ≤ k`. If `k > len(index)`, return all.
- Vectors are stored as `float32` in a growing array (capacity doubles when full).

### 5.2 Flat (`flat.py`)
- Search: batched distances to all vectors, `np.argpartition` then a stable sort of the top k.
- Ground truth: queries processed in chunks so memory stays bounded (chunk size chosen so a
  distance block stays below ~256 MB).

### 5.3 HNSW (`hnsw.py`) — follows the paper's algorithm numbers
**Parameters:** `M` (default 16), `M0 = 2·M` (layer 0), `ef_construction` (default 100),
`ef_search` (default 50, per query), `selection` = `"heuristic"` | `"simple"`, `seed`.
`mL = 1 / ln(M)`.

**Data structures (ADR-005):** `levels: list[int]` (top layer per node);
`links: list[list[list[int]]]` with `links[node][layer]` = neighbour indices; `entry_point`,
`max_level`. Chosen for readability; packed into CSR arrays only when saving.

**Algorithm 1 — INSERT(q):**
1. Draw level `l = floor(−ln(U) · mL)`, `U ~ Uniform(0, 1]` from a seeded `numpy.random.Generator`.
2. If the index is empty: `q` becomes the entry point with level `l`; done.
3. From the top layer down to `l + 1`: greedy search with `ef = 1`; the closest node found becomes
   the entry point for the next layer.
4. For each layer from `min(l, max_level)` down to 0:
   `W = SEARCH-LAYER(q, entry_points, ef_construction, layer)`;
   `neighbours = SELECT(q, W, M_layer)` where `M_layer = M0` on layer 0, else `M`;
   add the links in both directions; if a neighbour now has more than `M_layer` links, shrink its
   list with the same `SELECT` rule (relative to that neighbour); `entry_points = W`.
5. If `l > max_level`: `q` becomes the new entry point.

**Algorithm 2 — SEARCH-LAYER(q, entry_points, ef, layer):** a min-heap of candidates and a
max-heap of results (negated distances), a `visited` set. Pop the closest candidate; stop when it
is farther than the farthest result and the result heap holds `ef` items. **Distances to all
unvisited neighbours of the popped node are computed in one batched numpy call** (main
performance rule, ADR-005).

**Algorithm 3 — SELECT-SIMPLE:** the `M` closest candidates.

**Algorithm 4 — SELECT-HEURISTIC:** walk candidates from closest to farthest; keep candidate `e`
only if it is closer to `q` than to every already kept neighbour. `extendCandidates = False`,
`keepPrunedConnections = False` (the choices hnswlib makes; ADR-006).

**Algorithm 5 — K-NN-SEARCH(q, k, ef_search):** greedy descent to layer 1, then
`SEARCH-LAYER(q, ep, max(ef_search, k), 0)`, return the k closest.

**Invariants (tested):** degree ≤ `M` on upper layers and ≤ `M0` on layer 0; no self-links; no
duplicate links; the entry point lives on the top layer; every node is reachable from the entry
point on layer 0; the same seed and insertion order give an identical graph.

### 5.4 k-means and IVF-Flat (`kmeans.py`, `ivf.py`)
- **k-means:** k-means++ initialisation (seeded), Lloyd iterations, stop after 25 iterations or
  when centroid movement < 1e-4 (relative). Empty cluster → re-seed it with the point farthest
  from its centroid. Training sample: `min(n, 50 · nlist)` vectors, first rows after a seeded
  shuffle.
- **IVF:** `nlist` default `round(4 · sqrt(n))`; each vector is assigned to its nearest centroid;
  inverted lists store internal indices and vectors contiguously per list. Search: find the
  `nprobe` nearest centroids, scan those lists exactly, merge the top k.
- `train()` is required before `add()`; calling `add()` first raises a clear error.

### 5.5 Persistence (`persist.py`, ADR-009)
- One folder per index: `meta.json` (format version, index type, metric, dim, parameters, seed,
  id list, counts) and `arrays.npz` (vectors; for HNSW levels + links packed per layer as CSR
  `offsets`/`targets`; for IVF centroids + list offsets/members).
- Round-trip test: identical search results before and after save/load.

---

## 6. Interfaces: CLI and service API

### 6.1 CLI (`vecsearch`)
```
vecsearch data download --dataset fashion-mnist|glove-25|all
vecsearch data verify   --dataset ...
vecsearch build  --dataset fashion-mnist --index flat|hnsw|ivf [--M 16 --ef-construction 100 | --nlist N] --out indexes/<name>
vecsearch query  --index indexes/<name> --dataset fashion-mnist --n 5 --k 10 [--ef 50 | --nprobe 8]
vecsearch bench  --config bench/configs/<name>.json
```
Exit codes: 0 success, 1 user error (message on stderr), 2 internal error.

### 6.2 Service (FastAPI, `service/app.py`)
Scope (ADR-010): collections with index type `flat` or `hnsw`. IVF is library- and CLI-only
(it needs a training step that does not fit an insert-as-you-go API); the service answers 422
with an explanation.

| Method | Path | Body / query | Success | Errors |
|---|---|---|---|---|
| GET | `/health` | — | 200 `{"status":"healthy","version":...,"collections":n}` | — |
| POST | `/collections` | `{"name","dim","metric","index","params"}` | 201 collection info | 409 exists · 422 invalid |
| GET | `/collections` | — | 200 list | — |
| GET | `/collections/{name}` | — | 200 info (count, params) | 404 |
| DELETE | `/collections/{name}` | — | 204 | 404 |
| POST | `/collections/{name}/vectors` | `{"items":[{"id","vector","metadata"}]}` (max 1,000 per request) | 200 `{"inserted": n}` | 404 · 409 duplicate id · 422 dimension/NaN/zero vector (angular) |
| POST | `/collections/{name}/query` | `{"vector","k","ef"?}` | 200 `{"results":[{"id","distance","metadata"}]}` | 404 · 422 |

- **Error shape** for every error: `{"detail": "...", "status_code": N}`; 422 also lists the
  invalid fields.
- **Persistence:** directory from `VECSEARCH_DATA_DIR` (default `./vecsearch-data`, gitignored).
  Every successful write saves the collection (simple; O(n) per write — a known weakness).
  All collections are loaded at startup.
- **Concurrency:** one lock per collection; writes are serialised.
- **Logging:** one line per request, key=value (`method`, `path`, `status`, `duration_ms`).

---

## 7. Benchmark design (`bench/`)

**Configurations** (`bench/configs/full.json`; `quick.json` for CI):

| Method | Build parameters | Search sweep |
|---|---|---|
| flat (own) | — | — |
| HNSW own, simple | M=16, ef_construction=100, seed=42 | ef_search ∈ {10, 20, 40, 80, 160, 320} |
| HNSW own, heuristic | same | same |
| IVF-Flat own | nlist = round(4·√n), seed=42 | nprobe ∈ {1, 2, 4, 8, 16, 32, 64} |
| hnswlib | M=16, ef_construction=100, random_seed=42 | same ef grid |
| FAISS HNSWFlat | M=16, efConstruction=100 | same ef grid |
| FAISS IVFFlat | same nlist | same nprobe grid |

- Angular in the libraries: hnswlib `space="cosine"`; FAISS on normalised vectors with inner
  product.
- Each method's build runs in its own subprocess, so peak RSS belongs to that build only.
- **Budget rule (ADR-008):** before the full run, time the own HNSW build on the first 5,000
  base vectors and extrapolate. If the full Fashion-MNIST build would exceed 30 minutes, use the
  first 20,000 base vectors with own ground truth, for **all** methods, and record it as a
  deviation.
- **Profiling:** `cProfile` on 200 own-HNSW queries; the top 15 functions by cumulative time go
  into `docs/BENCHMARK.md` (tests H4).
- **Outputs:** `bench/results/<dataset>/<method>.json`, `bench/results/summary.csv`,
  `bench/results/recall_vs_qps_<dataset>.png` (QPS on a log scale), `build_time_<dataset>.png`.
- **Quick mode** (`--quick`, CI): synthetic 2,000 × 16, two configurations per method, under one
  minute, written to a temporary folder (not committed).

### 7.1 Showcase site (`site/`, GitHub Pages)
- **Section "How HNSW works":** an SVG view of a small 2-D HNSW index (about 300 seeded points,
  M=6, built by the own `hnsw.py`). Controls: show layer 0 / 1 / 2…, pick one of 5 example
  queries, pick `ef_search` ∈ {1, 5, 20}, "Play" animates the **recorded** search: the greedy path
  through the upper layers, the nodes expanded on layer 0, the final results, and the true
  neighbours from the flat index, with recall shown. The traces come from an optional
  `trace` callback in `hnsw.search` (no cost when not used); nothing is simulated in JavaScript.
- **Section "Benchmark":** recall@10 vs QPS drawn in SVG from `site/data/benchmark_summary.json`
  (log scale for QPS), a dataset toggle, a legend, the results table, the environment block and a
  visible **Limitations** box. If the data is synthetic, a banner says so.
- **Section "About":** what the project is, links to the repository, README and BENCHMARK.md.
- Data: `bench/export_site_data.py` writes `site/data/hnsw_demo.json` and
  `site/data/benchmark_summary.json` from the code and committed result files (small: < 1 MB).
- Relative paths only (the site is served under `/vector-search-from-scratch/`). No external
  scripts, fonts or trackers. Readable on a phone (≥ 360 px wide). Colours are never the only
  carrier of meaning (labels and line styles too).
- Deployment: `.github/workflows/pages.yml` uploads `site/` with the official Pages actions on
  every push to `main` and on manual dispatch. It is separate from `ci.yml`, so a Pages problem
  never turns CI red. **Pages must be enabled once by the owner** (Settings → Pages → Source:
  GitHub Actions); on a free account the repository must be public for Pages to work, or the
  account needs GitHub Pro (included in the GitHub Student Developer Pack).

---

## 8. Repository structure

```
vector-search-from-scratch/
├── README.md                     What, why, quick start, results, limitations, attribution
├── PROJECT_PLAN.md               This plan
├── pyproject.toml                Package, exact pins, extras dev/bench/service, tool config
├── .gitignore                    data/, .venv/, caches, indexes/, vecsearch-data/, *.hdf5
├── .github/workflows/ci.yml      Lint, format check, types, tests, quick benchmark
├── .github/workflows/pages.yml   Deploys site/ to GitHub Pages
├── src/vecsearch/
│   ├── __init__.py               Public API and version
│   ├── datasets.py               Download, checksum, load, subsets, synthetic generator
│   ├── distance.py               Metrics (squared L2, angular, inner product), batched
│   ├── index.py                  Index protocol, id mapping, shared validation
│   ├── flat.py                   Exact search and ground truth
│   ├── hnsw.py                   HNSW (paper algorithms 1–5)
│   ├── kmeans.py                 k-means++ and Lloyd iterations
│   ├── ivf.py                    IVF-Flat
│   ├── persist.py                Save/load for all index types
│   ├── eval.py                   recall@k, QPS, latency, memory, environment capture
│   ├── cli.py                    `vecsearch` command
│   └── service/
│       ├── __init__.py
│       ├── app.py                FastAPI app, routes, error handlers, logging middleware
│       ├── models.py             Pydantic request/response models
│       └── store.py              Collection registry, locks, persistence
├── bench/
│   ├── run_benchmark.py          Runs a config, writes results
│   ├── plot_results.py           Plots from results files
│   ├── profile_hnsw.py           cProfile of own HNSW search
│   ├── export_site_data.py       Writes site/data/*.json (demo traces, benchmark summary)
│   ├── configs/full.json         Full benchmark configuration
│   ├── configs/quick.json        CI configuration
│   └── results/                  Committed result files and plots (small)
├── site/
│   ├── index.html                Showcase page (How HNSW works, Benchmark, About)
│   ├── style.css                 Layout and colours
│   ├── app.js                    Loading data, controls, animation
│   ├── charts.js                 Pure functions: scales, axes, SVG paths (unit-tested)
│   └── data/                     hnsw_demo.json, benchmark_summary.json (generated, committed)
├── scripts/
│   └── reproduce.sh              One command: download/verify → tests → benchmark → plots → site data
├── tests/
│   ├── conftest.py               Fixtures, `data` marker (skipped when data is missing)
│   ├── unit/                     distance, select rules, kmeans, eval, validation
│   ├── interface/                CLI and API (FastAPI TestClient)
│   ├── fixture/                  Hand-made datasets with hand-computed answers
│   └── data/                     Real datasets (skipped in CI)
└── docs/
    ├── PROGRESS.md               Phase and task checklist
    ├── BUILD_LOG.md              What was built, how it works, results, owner checks
    ├── OPEN_DECISIONS.md         Decisions taken during the build, for review afterwards
    ├── ENVIRONMENT.md            VM specs and reachability checks
    ├── DATA.md                   Data card
    ├── BENCHMARK.md              Method, results, analysis, profiling, limitations
    ├── GLOSSARY.md               Terms with examples from this project
    ├── STUDY_GUIDE.md            Interview study guide (Dutch)
    └── decisions/ADR-000-template.md … ADR-NNN-*.md
```

---

## 9. Phases

Time estimates are for time-boxing. The order is the priority order. **Cut lines (§9.11)** say
what to drop when time runs short.

### Phase 0: Setup and environment (≈30 min)
**Goal:** a working, tested, empty project with CI and documentation templates.
**Tasks:**
- [ ] Create `.venv` with the chosen Python; `pyproject.toml` with src layout, exact pins and
      extras `dev`, `bench`, `service`; `pip install -e ".[dev,bench,service]"`.
- [ ] `.gitignore` (data/, .venv/, `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`,
      `.ruff_cache/`, indexes/, vecsearch-data/, `*.hdf5`, `.env`).
- [ ] ruff, mypy (strict on `src/`), pytest config with markers (`data`, `slow`) and coverage
      threshold 80% on `src/vecsearch`.
- [ ] `src/vecsearch/__init__.py` with `__version__ = "0.1.0"`; one placeholder test.
- [ ] `.github/workflows/ci.yml`: Python setup, install, `ruff check`, `ruff format --check`,
      `mypy src`, `pytest -m "not data"` with coverage, `scripts/reproduce.sh --quick`
      (added in Phase 8; until then a placeholder step).
- [ ] Doc templates: PROGRESS, BUILD_LOG, OPEN_DECISIONS, GLOSSARY, `ADR-000-template.md`.
- [ ] `docs/ENVIRONMENT.md`: `nproc`, CPU model, RAM, free disk, OS, Python, numpy BLAS info,
      reachability of `ann-benchmarks.com` and PyPI (HTTP status).
- [ ] ADR-001 language and stack; ADR-002 test strategy (four layers, `data` marker, coverage).
**Deliverables:** installable package, CI file, doc templates, two ADRs.
**Acceptance criteria:** `pytest` → 1 passed; `ruff check .` and `ruff format --check .` clean;
`mypy src` clean; the CI commands run locally with the same environment variables.
**Tests:** placeholder test.
**Docs to write:** BUILD_LOG (Phase 0), PROGRESS, ENVIRONMENT, ADR-001, ADR-002.
**Questions the owner must be able to answer after this phase:**
1. Why a src layout instead of a flat package folder?
2. What do the `data` marker and the coverage threshold protect against?
3. Why are versions pinned exactly, and where is the single dependency list?
4. What does CI run, and why does it not need the real datasets?
5. Which hardware facts were recorded, and why do they matter for the benchmark?

### Phase 1: Data inspection (≈45 min)
**Goal:** know the data before building on it; fix the subsets and verify the ground truth.
**Tasks:**
- [ ] `datasets.py`: download with retries (max 3, backoff), SHA-256 check, `load(name)` returning
      `train`, `test`, `neighbors`, `distances`; `subset(name, n_base, n_queries)` with the
      first-N rule; `synthetic_clustered(...)`.
- [ ] Download both datasets under the shared lock (`flock /tmp/heavy-jobs.lock …`).
- [ ] Inspection script output into `docs/DATA.md`: shapes, dtypes, value ranges, vector norms,
      exact duplicate vectors in train, zero vectors, licence and source per dataset.
- [ ] **Verify the supplied Fashion-MNIST ground truth** against a numpy brute-force check on 200
      queries (expected: identical top-10 up to ties); record the result.
- [ ] Compute GloVe-25 subset ground truth (100k base, 1,000 queries, k=100) with a chunked
      numpy brute force; cache it in `data/` (gitignored); record its checksum.
- [ ] "Deviations From the Plan" table (file names, keys, sizes, anything unexpected).
- [ ] ADR-003 datasets and subsets.
**Deliverables:** `datasets.py`, `docs/DATA.md`, cached ground truth.
**Acceptance criteria:** `vecsearch data verify --dataset all` (or the equivalent function until the
CLI exists) passes the checksums; the ground-truth check is recorded with its numbers.
**Tests:** unit tests for the subset rule and checksum logic (tiny temporary HDF5 file);
`data`-marked test that loads both datasets.
**Docs to write:** DATA.md, BUILD_LOG, PROGRESS, ADR-003, GLOSSARY (vector embedding, ground truth,
recall).
**Questions the owner must be able to answer after this phase:**
1. Why can the supplied GloVe ground truth not be used for the 100k subset?
2. How was the Fashion-MNIST ground truth verified, and what was the result?
3. What does "angular" distance mean, and how does it relate to cosine similarity?
4. Why are the subsets "first N rows" instead of a random sample?
5. What would leak or break if the query vectors were also in the base set?

### Phase 2: Exact baseline and evaluation harness (≈30 min)
**Goal:** a correct exact index and one tested evaluation module, reused by everything after.
**Tasks:**
- [ ] `distance.py` (squared L2, angular with normalisation, inner product; batched).
- [ ] `index.py` (protocol, id mapping, validation).
- [ ] `flat.py` (search, search_batch, chunked ground truth).
- [ ] `eval.py`: `recall_at_k`, `measure_queries` (warm-up, repeats, QPS, p50/p95),
      `measure_build`, `environment()` (nproc, CPU, RAM, load average, versions, git commit).
- [ ] ADR-004 distance conventions.
**Deliverables:** working flat index and evaluation harness.
**Acceptance criteria:** flat recall@10 = 1.0 against the verified ground truth on 200
Fashion-MNIST queries (`data` test); all fixture tests pass.
**Tests:** fixture: 6 points in 2-D with hand-computed neighbours and distances for every metric;
hypothesis property: flat search equals a full numpy argsort on random data; recall@k on
hand-made id lists; validation errors (wrong dimension, NaN, zero vector for angular, duplicate ids).
**Docs to write:** BUILD_LOG, PROGRESS, ADR-004, GLOSSARY (QPS, p95, recall@k).
**Questions the owner must be able to answer after this phase:**
1. Why is squared L2 used internally, and when is the square root applied?
2. How is recall@k computed, and why is it averaged over queries?
3. Why are there warm-up queries, and what does that hide?
4. How are ties broken, and why does that matter for tests?
5. Why is the evaluation code written once and reused?

### Phase 3: HNSW core with simple selection (≈90 min)
**Goal:** a correct HNSW index following algorithms 1, 2, 3 and 5 of the paper.
**Tasks:**
- [ ] `hnsw.py`: level drawing, greedy descent, `search_layer` with batched distances, insert with
      bidirectional links and shrinking, `select_simple`, `search`/`search_batch`.
- [ ] Docstrings that reference the paper's algorithm numbers and explain each step.
- [ ] ADR-005 HNSW data structures and the batching rule.
**Deliverables:** HNSW index with simple selection.
**Acceptance criteria:**
- fixture: on a hand-made 2-D set of ~12 points, search returns the hand-computed neighbours;
- invariants of §5.3 hold after inserting 2,000 seeded random 32-d vectors;
- level distribution: share of nodes with level ≥ 1 within ±0.02 of `1/M` (seeded, n=20,000);
- **acceptance threshold (a test, not a reported result):** recall@10 ≥ 0.95 on 2,000 seeded random
  32-d vectors, 100 queries, M=16, ef_construction=100, ef_search=200;
- determinism: same seed and order → identical `links`.
**Tests:** the above, plus hypothesis: for n ≤ 150 and ef_search ≥ n, HNSW returns exactly the
flat result.
**Docs to write:** BUILD_LOG with "How It Works" tracing one insert and one query on the 12-point
fixture, PROGRESS, ADR-005, GLOSSARY (proximity graph, greedy search, beam search, entry point,
`ef`, `M`, small world).
**Questions the owner must be able to answer after this phase:**
1. Why do higher layers have fewer nodes, and what does `mL = 1/ln(M)` do?
2. Walk through one query from the top layer to layer 0.
3. What do `ef_construction` and `ef_search` trade off?
4. Why are links added in both directions, and what happens when a node has too many?
5. Why are distances to all unvisited neighbours computed in one numpy call?

### Phase 4: Heuristic selection, persistence, parameter sweeps (≈60 min)
**Goal:** the paper's heuristic selection, saving and loading, and a first view of the parameters.
**Tasks:**
- [ ] `select_heuristic` (algorithm 4) as a switchable rule; ADR-006 (defaults and choices).
- [ ] `persist.py` for flat and HNSW (format of §5.5); ADR-009.
- [ ] Small sweep on the first 10,000 Fashion-MNIST vectors (own ground truth): M ∈ {8, 16, 32},
      ef_construction ∈ {50, 100, 200}, ef_search grid of §7; both selection rules; results to
      `bench/results/sweeps/`, one table in BUILD_LOG.
**Deliverables:** heuristic selection, persistence, sweep results.
**Acceptance criteria:** save/load round trip gives identical results; heuristic passes every
Phase 3 test; sweep results file exists with its environment block.
**Tests:** round-trip for both index types; a hand-made 2-D case where the heuristic provably
drops a redundant neighbour (computed by hand in the test's docstring).
**Docs to write:** BUILD_LOG, PROGRESS, ADR-006, ADR-009, GLOSSARY (neighbour selection heuristic,
CSR).
**Questions the owner must be able to answer after this phase:**
1. What does the heuristic do differently from "take the M closest", and why does that help?
2. What did the sweep show about M and ef_construction (real numbers)?
3. Why are links stored as CSR arrays on disk but as lists in memory?
4. How does the round-trip test prove persistence is correct?
5. Which parameter would you tune first for higher recall, and what does it cost?

### Phase 5: k-means and IVF-Flat (≈45 min)
**Goal:** a second, very different ANN method to compare against HNSW.
**Tasks:**
- [ ] `kmeans.py` (k-means++, Lloyd, empty-cluster handling, seeded).
- [ ] `ivf.py` (train, add, search with `nprobe`), persistence support; ADR-007.
**Deliverables:** IVF-Flat index.
**Acceptance criteria:** k-means recovers 3 well-separated hand-made 2-D clusters exactly;
same seed → same centroids; IVF with `nprobe = nlist` equals the flat result; recall rises
monotonically (non-strictly) with `nprobe` on seeded random data.
**Tests:** the above; error when `add()` is called before `train()`.
**Docs to write:** BUILD_LOG, PROGRESS, ADR-007, GLOSSARY (k-means, centroid, inverted list,
nprobe, Voronoi cell).
**Questions the owner must be able to answer after this phase:**
1. How does IVF decide which vectors to scan for a query?
2. Why can IVF miss a true neighbour, and what does `nprobe` change?
3. Why is k-means++ initialisation better than random centroids?
4. Why does IVF need a training step and HNSW does not?
5. When would you choose IVF over HNSW?

### Phase 6: Benchmark (≈75 min, runs under the shared lock)
**Goal:** the honest comparison of §7, with analysis.
**Tasks:**
- [ ] `bench/run_benchmark.py`, `bench/plot_results.py`, `bench/profile_hnsw.py`,
      `bench/configs/full.json` and `quick.json`.
- [ ] Budget check of §7 (5,000-vector build, extrapolation), then the full run for Fashion-MNIST,
      then GloVe-25.
- [ ] Profile 200 own-HNSW queries.
- [ ] `docs/BENCHMARK.md`: protocol, environment, results tables (recall@10, median QPS with
      range, p50/p95, build time, payload and peak memory), plots, the speed gap explained from
      the profile, H1–H4 each marked supported / not supported / not tested, limitations.
- [ ] ADR-008 benchmark method.
**Deliverables:** result files, plots, BENCHMARK.md.
**Acceptance criteria:** every number in BENCHMARK.md appears in a committed result file; result
files contain the environment block; the flat method reports recall 1.0.
**Tests:** quick-mode run in the test suite (synthetic, < 1 min) checks that result files are
written with all required fields.
**Docs to write:** BENCHMARK.md, BUILD_LOG, PROGRESS, ADR-008, GLOSSARY (recall–QPS curve,
Pareto front, warm vs cold).
**Questions the owner must be able to answer after this phase:**
1. At recall 0.9 on Fashion-MNIST, how many QPS did the own HNSW, hnswlib and FAISS reach?
2. Where does the own HNSW spend its time, according to the profile?
3. Why was every method forced to one thread?
4. Which hypotheses were supported, and which were not?
5. What does this benchmark not show?

### Phase 7: Service and CLI (≈45 min)
**Goal:** a tiny vector database around the library.
**Tasks:**
- [ ] `cli.py` with the commands of §6.1.
- [ ] `service/` with the routes, error shape, persistence, locks and logging of §6.2; ADR-010.
**Deliverables:** working CLI and API (`uvicorn vecsearch.service.app:app`).
**Acceptance criteria:** contract tests for every route and every error code; a persistence test
(create, insert, stop, start, query → same results); the CLI builds and queries a small index.
**Tests:** interface layer with FastAPI TestClient and `tmp_path`; CLI via `subprocess` or `main(argv)`.
**Docs to write:** BUILD_LOG, PROGRESS, ADR-010, README section "Service", GLOSSARY (upsert,
collection).
**Questions the owner must be able to answer after this phase:**
1. Why does the service support flat and HNSW but not IVF?
2. What happens, step by step, when a query request arrives?
3. Why is every write saved immediately, and what does that cost?
4. Which errors can a client get, and what does each status code mean?
5. What would you change to make this safe for many concurrent writers?

### Phase 8: Hardening and reproducibility (≈30 min)
**Goal:** clear errors, logs and one command that reproduces every number.
**Tasks:**
- [ ] Review all inputs: dimension mismatch, NaN/inf, empty index, k larger than the index,
      unknown metric, corrupt or wrong-version index folder.
- [ ] key=value logging in library entry points (opt-in level via `VECSEARCH_LOG_LEVEL`).
- [ ] `scripts/reproduce.sh [--quick]`: create venv if missing, install pinned deps, verify data,
      run tests, run the benchmark config, make the plots; prints total time.
- [ ] Check every pin; run the CI commands locally with CI's environment variables.
**Deliverables:** hardened library, reproduce script.
**Acceptance criteria:** `scripts/reproduce.sh --quick` succeeds from a clean clone in `/tmp`;
every error case has a test with its message checked.
**Tests:** error-path tests; quick reproduce in CI.
**Docs to write:** BUILD_LOG, PROGRESS, README "Reproduce" section.
**Questions the owner must be able to answer after this phase:**
1. What does `reproduce.sh` do, in order?
2. What happens if someone loads an index saved by an older format version?
3. Which environment variables does CI set, and why do they matter?
4. Which inputs are rejected, and where is that checked?
5. How long does the full reproduction take on this VM (real number)?

### Phase 9: Showcase site for GitHub Pages (≈40 min, strictly time-boxed)
**Goal:** a public page that explains HNSW visually and shows the benchmark, as specified in §7.1.
**Tasks:**
- [ ] Optional `trace` callback in `hnsw.search` (records layer, expanded node, candidates);
      zero cost when `None`.
- [ ] `bench/export_site_data.py`: builds the 2-D demo index (seed 42, ~300 points, M=6),
      records traces for 5 queries × ef ∈ {1, 5, 20} with true neighbours and recall; converts
      `bench/results/summary.csv` into `benchmark_summary.json` with the environment block and
      the synthetic flag.
- [ ] `site/index.html`, `style.css`, `charts.js` (pure functions), `app.js`.
- [ ] `.github/workflows/pages.yml` (official `configure-pages`, `upload-pages-artifact`,
      `deploy-pages` actions; triggers: push to `main`, `workflow_dispatch`).
- [ ] ADR-011 static site without a framework.
**Deliverables:** working static site and Pages workflow.
**Acceptance criteria:** `python -m http.server -d site` serves `index.html` and both JSON files
with HTTP 200; both JSON files validate against the schema test; the traces in `hnsw_demo.json`
are identical when exported twice (determinism); no absolute URLs and no external requests in
`site/` (checked by a test that scans the files).
**Tests:** Python tests for the export (schema, determinism, recall values match a direct
recomputation); if Node.js is available, `node --test` for `charts.js`; otherwise record it under
"Not Verified Here".
**Docs to write:** BUILD_LOG, PROGRESS, ADR-011, README section "Showcase site", owner tasks in
PROGRESS:
- `- [ ] Owner: Settings → Pages → Source: GitHub Actions; make the repository public (or use Pro); run the "pages" workflow; open https://boonethomas.github.io/vector-search-from-scratch/`
- `- [ ] Owner: check the page on a laptop and a phone; take two screenshots for the README`
**Questions the owner must be able to answer after this phase:**
1. Why does the site replay recorded traces instead of running HNSW in JavaScript?
2. What does the animation show on the upper layers, and what on layer 0?
3. Why does recall change when `ef_search` goes from 1 to 20 in the demo?
4. Why is the Pages workflow separate from CI?
5. What does the site deliberately not show or claim?

### Phase 10: Final polish and study guide (≈75 min)
**Goal:** a project a stranger can run, and an owner who can explain it.
**Tasks:**
- [ ] README: link to the showcase site at the top
      (`https://boonethomas.github.io/vector-search-from-scratch/`, marked "after Pages is
      enabled"); what and why; quick start; results table and the Fashion-MNIST plot; a Mermaid
      diagram of the HNSW layers; how to run the service and CLI; reproduce; limitations; data
      attribution and licences.
- [ ] Run every README command from a fresh clone in `/tmp`; fix what fails.
- [ ] Review all docs: numbers against result files, links, stale text; GLOSSARY complete.
- [ ] "Found and NOT Removed" table for unused or duplicate items.
- [ ] `docs/STUDY_GUIDE.md` in Dutch (§14): pitch of 30 s and 2 min; architecture and one query
      traced through the layers; ADR table (problem / chosen / rejected / choose differently if);
      20 likely interview questions with first-person model answers and real numbers; weak points
      and how to say them; numbers to know; demo script (command / expected output measured /
      what to say); basics of ANN search explained with this project's code and 3 small exercises
      with checked answers; one-page cheat sheet.
**Deliverables:** final README, reviewed docs, study guide.
**Acceptance criteria:** clean-clone run of the README succeeds; every number in README and
STUDY_GUIDE is traceable to a result file or BUILD_LOG.
**Docs to write:** README, STUDY_GUIDE, BUILD_LOG, PROGRESS.
**Questions the owner must be able to answer after this phase:**
1. Give the 30-second pitch.
2. Explain HNSW to a non-specialist in three sentences.
3. What is the most important lesson from the benchmark?
4. What would you do differently with more time?
5. How does this project relate to RAG systems used in industry?

### Phase X: Optional extensions (only after Phase 10 is committed and pushed), in this order
- **X1 Filtered search:** metadata filter; pre-filtering vs post-filtering, measured on recall and
  QPS; ADR.
- **X2 Product quantisation:** compress vectors into codes; memory vs recall, measured; ADR.
- **X3 Semantic search demo:** a small public text corpus embedded with sentence-transformers
  (ADR for model and licence), searched through the service.
- **X4 Deletes:** tombstones in HNSW; effect on recall after many deletes, measured.

### 9.11 Cut lines (Europe/Brussels time)
- **06:30** — Phase 4 not finished: keep the sweep to M=16 and ef_construction=100 only.
- **07:45** — Phase 5 not finished: fixed `nlist`, sweep only `nprobe`.
- **09:15** — Phase 6 not finished: benchmark Fashion-MNIST only; GloVe goes to "next steps".
- **09:45** — Phase 7 not finished: drop the service, keep the CLI; record it in PROGRESS.
- **10:00** — Phase 9 (site) starts at the latest at this time.
- **10:45** — Phase 10 (polish and study guide) starts at the latest at this time, whatever is
  unfinished; an unfinished site keeps only the sections that work, and the rest goes to
  "next steps".
- **12:15** — everything committed and pushed.

---

## 10. Documentation system

| File | Purpose | When updated |
|---|---|---|
| `PROJECT_PLAN.md` | Intentions | Now; later only "Update" notes |
| `README.md` | Run, test, reproduce, results | When commands or results change; verified in Phase 10 |
| `docs/PROGRESS.md` | Checklist of all phases and tasks | After each task |
| `docs/BUILD_LOG.md` | What was built, how it works, real results, problems, owner checks | During each phase |
| `docs/OPEN_DECISIONS.md` | Every decision not settled by this plan: decision, chosen, main alternative, ADR, effort to reverse | At the moment of the decision |
| `docs/decisions/ADR-NNN-*.md` | One per non-trivial decision | At the moment of the decision |
| `docs/ENVIRONMENT.md` | Hardware and software of the build machine | Phase 0, and when it changes |
| `docs/DATA.md` | Data card | Phase 1 |
| `docs/BENCHMARK.md` | Benchmark method, results, analysis, limitations | Phase 6; addendum when re-measured |
| `docs/GLOSSARY.md` | Terms in 2–4 sentences with an example from this project | When a term is first used |
| `docs/STUDY_GUIDE.md` | Interview preparation (Dutch) | Phase 10 |

**ADR format:** Status · Context (with real numbers) · Options Considered (pros/cons) · Decision ·
Consequences (measured / negative / risks) · When I Would Choose Differently. Status line for
decisions taken during the build: `Accepted (Phase N). Proposed by the builder; owner review pending.`

**BUILD_LOG headings per phase:** Decisions at the Start · What Was Built · How It Works (one
concrete flow) · Key Files · Code Explained (why, not what) · Results (real, with the command) ·
Deviations From the Plan · Problems Met and Solutions · Not Verified Here · Found and NOT Removed ·
How to Run / Test · Owner Check — 5 Questions (with model answers using the real results).

**Planned ADRs:** 001 stack · 002 test strategy · 003 datasets and subsets · 004 distance
conventions · 005 HNSW data structures and batching · 006 neighbour selection defaults ·
007 k-means and IVF parameters · 008 benchmark method and budget rule · 009 persistence format ·
010 service scope · 011 static showcase site without a framework.

---

## 11. Working rules

- One phase at a time, in order; the phase's acceptance criteria must pass before the next starts.
- Decisions this plan does not settle: weigh 2–4 options, choose the recommended one, write the
  ADR and add a row to `docs/OPEN_DECISIONS.md`.
- Only real numbers from repeatable runs; hypotheses labelled; "Not Verified Here" in every phase.
- Tests are written with the code; the suite is green at the end of every phase.
- No libraries outside §3 without an ADR with a measured reason. Non-goals stay non-goals.
- Report before removing: candidates go into the "Found and NOT Removed" table.
- Explainable beats clever: small functions, type hints, comments for the *why*.
- Heavy commands (downloads, benchmarks, full data tests) run under
  `flock /tmp/heavy-jobs.lock`, because the build machine is shared.
- **Git:** commit at the end of every phase and at least every hour; `git status -uall` first;
  explicit paths (never `git add .` or `git add -A`); short imperative messages without emojis;
  code and docs in separate commits where natural; push to `origin main`; never `--force`, never
  rewrite history.
- Never in git: data, `.hdf5` files, built indexes, `.venv`, caches, `.env`, secrets, files above
  5 MB without a written reason.

---

## 12. Risks and mitigations

| # | Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|---|
| R1 | Dataset download blocked or slow | High | Low | Retries; synthetic fallback, labelled; blocker recorded |
| R2 | Own HNSW build too slow for 60k × 784 | High | Medium | Budget rule of §7 (5k extrapolation → 20k subset for all methods) |
| R3 | faiss-cpu or hnswlib wheels unavailable for the Python version | Medium | Low | Use the newest Python with wheels; if one library fails, benchmark the other and record it |
| R4 | Shared VM distorts timings | Medium | Medium | Shared lock for heavy runs; load average recorded; 3 repeats with spread; comparisons only within one run |
| R5 | Running out of time | High | Medium | Priority order and cut lines (§9.11); commits every phase |
| R6 | Memory pressure during ground-truth computation | Medium | Low | Chunked brute force with bounded block size |
| R7 | A subtle HNSW bug lowers recall without failing | High | Medium | Invariant tests, exactness property for ef ≥ n, comparison with hnswlib recall at the same parameters |
| R8 | CI differs from local runs | Medium | Medium | Same commands and environment variables locally before every push |
| R9 | GitHub Pages not available while the repository is private on a free account | Low | High | Site works locally; Pages workflow is separate from CI; enabling Pages is an owner task after review |

---

## 13. Open questions for the owner — answered in planning

| Question | Answer |
|---|---|
| Datasets? | Fashion-MNIST (full) and GloVe-25 (first 100k), as in §4.1 |
| Which libraries to compare with? | hnswlib and FAISS, benchmark only |
| Is a frontend needed? | No application frontend; yes, a static showcase site on GitHub Pages (§7.1, Phase 9) |
| Service scope? | Flat and HNSW collections; IVF library/CLI only |
| Time budget? | Until 2026-12-11 12:15 Europe/Brussels, with the cut lines of §9.11 |
| Operating system / tools? | Linux cloud VM; Python venv; no Docker required |
| Language of the files? | English; study guide in Dutch |
| Branching? | `main` only, commit per phase |
| Audience? | Job interviews and the Fontys MSc; study guide on |
