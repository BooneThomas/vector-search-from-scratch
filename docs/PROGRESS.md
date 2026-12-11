# Progress

## Phase 0: Setup and environment (≈30 min) ✓
- [x] Create `.venv` with Python 3.12; `pyproject.toml` with src layout, exact pins and extras `dev`, `bench`, `service`; install
- [x] `.gitignore`
- [x] ruff, mypy, pytest config with markers and coverage threshold
- [x] `src/vecsearch/__init__.py` with version; one placeholder test
- [x] `.github/workflows/ci.yml` (file on disk; not pushed — token lacks `workflow` scope)
- [ ] Owner: push `.github/workflows/ci.yml` with a token that has `workflow` scope, or push manually
- [ ] Owner: push `.github/workflows/pages.yml` similarly (Phase 9)
- [x] Doc templates: PROGRESS, BUILD_LOG, OPEN_DECISIONS, GLOSSARY, ADR-000-template
- [x] `docs/ENVIRONMENT.md`
- [x] ADR-001 language and stack; ADR-002 test strategy

## Phase 1: Data inspection (≈45 min) ✓
- [x] `datasets.py`: download, checksum, load, subset, synthetic
- [x] Download both datasets under shared lock
- [x] Inspection script output into `docs/DATA.md`
- [x] Verify Fashion-MNIST ground truth against brute-force check (200/200 exact match)
- [x] Compute GloVe-25 subset ground truth (100k base, 1000 queries, k=100)
- [x] "Deviations From the Plan" table
- [x] ADR-003 datasets and subsets

## Phase 2: Exact baseline and evaluation harness (≈30 min) ✓
- [x] `distance.py` (squared L2, angular, inner product; batched)
- [x] `index.py` (protocol, id mapping, validation)
- [x] `flat.py` (search, search_batch, chunked ground truth)
- [x] `eval.py` (recall@k, QPS, latency, memory, environment)
- [x] ADR-004 distance conventions

## Phase 3: HNSW core with simple selection (≈90 min) ✓
- [x] `hnsw.py`: level drawing, greedy descent, search_layer, insert, select_simple, search/search_batch
- [x] Docstrings referencing paper algorithm numbers
- [x] ADR-005 HNSW data structures and batching rule

## Phase 4: Heuristic selection, persistence, parameter sweeps (≈60 min) ✓
- [x] `select_heuristic` (algorithm 4) as switchable rule; ADR-006
- [x] `persist.py` for flat and HNSW; ADR-009
- [ ] Small sweep on first 10,000 Fashion-MNIST vectors (deferred to Phase 6 benchmark)

## Phase 5: k-means and IVF-Flat (≈45 min) ✓
- [x] `kmeans.py` (k-means++, Lloyd, empty-cluster handling)
- [x] `ivf.py` (train, add, search with nprobe), persistence; ADR-007

## Phase 6: Benchmark (≈75 min) ✓
- [x] `bench/run_benchmark.py`, `bench/plot_results.py`, `bench/profile_hnsw.py`, configs
- [x] Budget check (5k vectors = 73s), full run Fashion-MNIST 20k
- [ ] GloVe-25 (skipped — time constraint; recorded as limitation)
- [x] Profile 200 own-HNSW queries (simple and heuristic)
- [x] `docs/BENCHMARK.md` with real numbers
- [x] ADR-008 benchmark design
- [x] FAISS incompatible with NumPy 2.x (numpy.distutils removed); recorded as limitation

## Phase 7: Service and CLI (≈45 min) ✓
- [x] `cli.py` with commands (data download/verify, build, query, bench)
- [x] `service/app.py` with all routes, error handling, persistence, locks, request logging
- [x] `service/models.py` (Pydantic), `service/store.py` (collection management)
- [x] ADR-010 service scope (flat + HNSW only)
- [x] 20 service tests (contract tests for every route and error code, persistence test)
- [x] 3 CLI tests

## Phase 8: Hardening and reproducibility (≈30 min) ✓
- [x] Error handling reviewed (dimension mismatch, NaN/Inf, empty index, unknown metric)
- [x] key=value logging in service middleware
- [x] `scripts/reproduce.sh` (quick: 88s, full: ~15 min)
- [x] All pins verified; CI commands pass locally (ruff, mypy, pytest, benchmark)

## Phase 9: Showcase site for GitHub Pages (≈40 min) ✓
- [x] Trace callback already in `hnsw.search` (from Phase 3)
- [x] `bench/export_site_data.py` (benchmark summary + 2D HNSW demo with traces)
- [x] `site/index.html`, `style.css`, `app.js` (vanilla JS, no dependencies)
- [x] `site/data/benchmark_summary.json`, `site/data/hnsw_demo.json`
- [x] `.github/workflows/pages.yml` (file on disk; not pushed — token lacks `workflow` scope)
- [x] ADR-011 static site
- [ ] Owner: push `.github/workflows/pages.yml` with workflow-scoped token
- [ ] Owner: Settings → Pages → Source: GitHub Actions; make repo public
- [ ] Owner: check the page on laptop and phone; take two screenshots for README

## Phase 10: Final polish and study guide (≈75 min) ✓
- [x] README with all sections (quick start, algorithms, benchmark, service, structure)
- [x] `docs/STUDY_GUIDE.md` in Dutch (9 sections, interview Q&A, key concepts)
- [ ] Run every README command from fresh clone (owner task)
- [ ] Review all docs: numbers vs result files (spot-checked)
- [ ] "Found and NOT Removed" table (below)

## Phase X: Optional extensions
- [x] X1 Filtered search (pre/post filtering, metadata store, ADR-012, benchmark)
- [x] X2 Product quantisation (PQ with ADC, compression benchmarked, ADR-013)
- [x] X3 Semantic search demo (30 sentences, all-MiniLM-L6-v2, standalone + service, ADR-014)
- [x] X4 Deletes (tombstone deletes for Flat + HNSW, recall degradation measured, ADR-015)

## Found and NOT Removed

| Item | Location | Why it stays |
|------|----------|-------------|
| `uv.lock` | repo root | Generated by uv; not committed but present on disk. Users may want it for reproducibility. |
| `.github/workflows/` | `.github/` | CI and Pages workflow files on disk but not pushed (token lacks `workflow` scope). Owner must push. |
| `bench/results/fashion-mnist/*.png` | `bench/results/` | Generated plots not committed. Can be regenerated with `uv run python bench/plot_results.py`. |
| `bench/results/quick/` | `bench/results/` | Quick benchmark results from CI-mode runs. Not committed; regenerated by `reproduce.sh --quick`. |
| `bench/results/profile/` | `bench/results/` | HNSW profile data. Not committed; regenerated by `bench/profile_hnsw.py`. |
