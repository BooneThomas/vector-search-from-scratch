# Build Log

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
