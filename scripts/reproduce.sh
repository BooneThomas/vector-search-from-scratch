#!/usr/bin/env bash
set -euo pipefail

# Reproduce all results from a clean state.
# Usage:
#   scripts/reproduce.sh          # full run
#   scripts/reproduce.sh --quick  # CI: synthetic data only

START=$(date +%s)

QUICK=false
if [[ "${1:-}" == "--quick" ]]; then
    QUICK=true
fi

echo "=== reproduce.sh (quick=$QUICK) ==="

# 1. Install dependencies
if [[ ! -d .venv ]]; then
    echo "Creating virtual environment..."
    uv venv .venv
fi
echo "Installing dependencies..."
uv sync --all-extras --quiet

# 2. Lint and type checks
echo "Running ruff check..."
uv run ruff check src/ tests/
echo "Running ruff format check..."
uv run ruff format --check src/ tests/
echo "Running mypy..."
uv run mypy src/

# 3. Tests
echo "Running tests..."
if $QUICK; then
    uv run pytest tests/ -m "not data" -x -q --tb=short
else
    uv run pytest tests/ -x -q --tb=short
fi

# 4. Benchmark
if $QUICK; then
    echo "Running quick benchmark..."
    uv run python bench/run_benchmark.py --config bench/configs/quick.json
else
    echo "Verifying datasets..."
    uv run python -c "
from vecsearch.datasets import verify_checksum
verify_checksum('fashion-mnist')
print('fashion-mnist OK')
verify_checksum('glove-25')
print('glove-25 OK')
"
    echo "Running full benchmark (Fashion-MNIST 20k)..."
    flock -n /tmp/bench.lock uv run python bench/run_benchmark.py \
        --config bench/configs/full.json --dataset fashion-mnist
    echo "Generating Fashion-MNIST plots..."
    uv run python bench/plot_results.py bench/results/fashion-mnist/results.json

    echo "Running GloVe-25 benchmark (100k)..."
    flock -n /tmp/bench.lock uv run python bench/run_benchmark.py \
        --config bench/configs/glove.json --dataset glove-25
    echo "Generating GloVe-25 plots..."
    uv run python bench/plot_results.py bench/results/glove-25/results.json

    echo "Running parameter sweep (10k)..."
    uv run python bench/run_sweep.py

    echo "Profiling HNSW..."
    uv run python bench/profile_hnsw.py

    echo "Exporting site data..."
    uv run python bench/export_site_data.py
fi

END=$(date +%s)
ELAPSED=$((END - START))
echo ""
echo "=== reproduce.sh completed in ${ELAPSED}s ==="
