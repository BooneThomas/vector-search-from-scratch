# Progress

## Phase 0: Setup and environment (≈30 min)
- [ ] Create `.venv` with Python 3.12; `pyproject.toml` with src layout, exact pins and extras `dev`, `bench`, `service`; install
- [ ] `.gitignore`
- [ ] ruff, mypy, pytest config with markers and coverage threshold
- [ ] `src/vecsearch/__init__.py` with version; one placeholder test
- [ ] `.github/workflows/ci.yml`
- [ ] Doc templates: PROGRESS, BUILD_LOG, OPEN_DECISIONS, GLOSSARY, ADR-000-template
- [ ] `docs/ENVIRONMENT.md`
- [ ] ADR-001 language and stack; ADR-002 test strategy

## Phase 1: Data inspection (≈45 min)
- [ ] `datasets.py`: download, checksum, load, subset, synthetic
- [ ] Download both datasets under shared lock
- [ ] Inspection script output into `docs/DATA.md`
- [ ] Verify Fashion-MNIST ground truth against brute-force check
- [ ] Compute GloVe-25 subset ground truth
- [ ] "Deviations From the Plan" table
- [ ] ADR-003 datasets and subsets

## Phase 2: Exact baseline and evaluation harness (≈30 min)
- [ ] `distance.py` (squared L2, angular, inner product; batched)
- [ ] `index.py` (protocol, id mapping, validation)
- [ ] `flat.py` (search, search_batch, chunked ground truth)
- [ ] `eval.py` (recall@k, QPS, latency, memory, environment)
- [ ] ADR-004 distance conventions

## Phase 3: HNSW core with simple selection (≈90 min)
- [ ] `hnsw.py`: level drawing, greedy descent, search_layer, insert, select_simple, search/search_batch
- [ ] Docstrings referencing paper algorithm numbers
- [ ] ADR-005 HNSW data structures and batching rule

## Phase 4: Heuristic selection, persistence, parameter sweeps (≈60 min)
- [ ] `select_heuristic` (algorithm 4) as switchable rule; ADR-006
- [ ] `persist.py` for flat and HNSW; ADR-009
- [ ] Small sweep on first 10,000 Fashion-MNIST vectors

## Phase 5: k-means and IVF-Flat (≈45 min)
- [ ] `kmeans.py` (k-means++, Lloyd, empty-cluster handling)
- [ ] `ivf.py` (train, add, search with nprobe), persistence; ADR-007

## Phase 6: Benchmark (≈75 min)
- [ ] `bench/run_benchmark.py`, `bench/plot_results.py`, `bench/profile_hnsw.py`, configs
- [ ] Budget check, full run Fashion-MNIST, then GloVe-25
- [ ] Profile 200 own-HNSW queries
- [ ] `docs/BENCHMARK.md`
- [ ] ADR-008 benchmark method

## Phase 7: Service and CLI (≈45 min)
- [ ] `cli.py` with commands
- [ ] `service/` with routes, errors, persistence, locks, logging; ADR-010

## Phase 8: Hardening and reproducibility (≈30 min)
- [ ] Review all inputs for error cases
- [ ] key=value logging
- [ ] `scripts/reproduce.sh`
- [ ] Check pins; run CI commands locally

## Phase 9: Showcase site for GitHub Pages (≈40 min)
- [ ] Optional trace callback in `hnsw.search`
- [ ] `bench/export_site_data.py`
- [ ] `site/index.html`, `style.css`, `charts.js`, `app.js`
- [ ] `.github/workflows/pages.yml`
- [ ] ADR-011 static site
- [ ] Owner: Settings → Pages → Source: GitHub Actions; make repo public; run "pages" workflow; open https://boonethomas.github.io/vector-search-from-scratch/
- [ ] Owner: check the page on laptop and phone; take two screenshots for README

## Phase 10: Final polish and study guide (≈75 min)
- [ ] README with all sections
- [ ] Run every README command from fresh clone
- [ ] Review all docs: numbers vs result files
- [ ] "Found and NOT Removed" table
- [ ] `docs/STUDY_GUIDE.md` in Dutch

## Phase X: Optional extensions
- [ ] X1 Filtered search
- [ ] X2 Product quantisation
- [ ] X3 Semantic search demo
- [ ] X4 Deletes
