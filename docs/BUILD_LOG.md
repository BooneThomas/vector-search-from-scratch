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
