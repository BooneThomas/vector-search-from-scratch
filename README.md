# Vector Search from Scratch

> **Showcase site:** [boonethomas.github.io/vector-search-from-scratch](https://boonethomas.github.io/vector-search-from-scratch/) *(after GitHub Pages is enabled)*

Pure-Python implementations of **flat** (exact), **HNSW** (Hierarchical Navigable Small
World), **IVF-Flat** (Inverted File) and **Product Quantisation** (PQ) indexes for
approximate nearest neighbour search. Benchmarked against
[hnswlib](https://github.com/nmslib/hnswlib) on real datasets (Fashion-MNIST and GloVe-25).

Includes **filtered search** (pre/post-filter), **tombstone deletes**, a **FastAPI service**,
**CLI**, **semantic search demo**, and a **static showcase site** with an interactive HNSW demo.

## Quick start

```bash
# Clone and install
git clone https://github.com/BooneThomas/vector-search-from-scratch
cd vector-search-from-scratch
uv sync --all-extras

# Run tests (103 tests, ~80 seconds)
uv run pytest

# Download datasets
uv run vecsearch data download --dataset all

# Build an index
uv run vecsearch build --dataset fashion-mnist --index hnsw --out indexes/fmnist-hnsw

# Query it
uv run vecsearch query --index indexes/fmnist-hnsw --dataset fashion-mnist --n 5 --k 10
```

## Algorithms

### Flat (exact search)
Brute-force search over all vectors. Always returns the true nearest neighbours.
Used as the ground truth baseline.

### HNSW
Implements algorithms 1–5 from [Malkov & Yashunin (2018)](https://arxiv.org/abs/1603.09320):
- Layered proximity graph with exponentially decreasing node density per layer
- Greedy search on upper layers, beam search on layer 0
- Both **simple** and **heuristic** neighbour selection (Algorithm 3 and 4)
- Parameters: `M=16`, `ef_construction=100`, `ef_search` adjustable at query time

```mermaid
graph TD
    subgraph "Layer 2 (~75 nodes)"
        EP((entry point))
    end
    subgraph "Layer 1 (~1,200 nodes)"
        L1A(( )) --- L1B(( )) --- L1C(( ))
    end
    subgraph "Layer 0 (20,000 nodes)"
        L0A(( )) --- L0B(( )) --- L0C(( )) --- L0D(( )) --- L0E(( ))
    end
    EP -->|greedy ef=1| L1B
    L1B -->|greedy ef=1| L0C
    L0C -->|beam search ef_search| L0D
    style EP fill:#e74c3c,color:white
    style L0D fill:#2ecc71,color:white
```

A query starts at the **entry point** on the top layer. Greedy descent (beam width 1)
finds a good starting node, then beam search on layer 0 explores `ef_search` candidates
to find the k nearest neighbours.

### IVF-Flat
Inverted file index with flat quantisation:
- k-means++ initialization, Lloyd iterations with empty-cluster re-seeding
- `nlist = round(4 * sqrt(n))` clusters by default
- `nprobe` controls the recall/speed tradeoff at query time

### Product Quantisation (PQ)
Vector compression via sub-vector clustering:
- Splits each vector into M sub-vectors, encodes each as a byte via learned codebooks
- Asymmetric Distance Computation (ADC): query stays in full precision
- 5.7–23× compression ratio depending on configuration

### Extensions
- **Filtered search**: metadata-aware queries with pre-filter (mask before search) and
  post-filter (over-fetch, then discard) strategies
- **Tombstone deletes**: O(1) delete with graceful recall degradation (< 5% loss at 50% deletion)

## Benchmark highlights (Fashion-MNIST 20k, L2)

| Method | Recall@10 | QPS | Build time |
|--------|-----------|-----|------------|
| Flat (exact) | 1.000 | 85 | 0.01s |
| HNSW heuristic (ef=40) | 0.997 | 813 | 131s |
| hnswlib (ef=40) | 0.998 | 2,792 | 15s |
| IVF (nprobe=8) | 0.966 | 407 | 202s |

Our HNSW matches hnswlib's recall curve; hnswlib is 3–4× faster on 784-D data, ~10× on 25-D (C++ vs Python).

### GloVe-25 (100k, angular)

| Method | Recall@10 | QPS | Build time |
|--------|-----------|-----|------------|
| HNSW heuristic (ef=40) | 0.957 | 1,397 | 290s |
| hnswlib (ef=40) | 0.953 | 13,538 | 14s |
| IVF (nprobe=8) | 0.805 | 3,074 | 111s |

Full results: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Service

```bash
# Start the API
uv run uvicorn vecsearch.service.app:app --reload

# Create a collection
curl -X POST http://localhost:8000/collections \
  -H 'Content-Type: application/json' \
  -d '{"name": "demo", "dim": 3, "metric": "l2", "index": "hnsw"}'

# Insert vectors
curl -X POST http://localhost:8000/collections/demo/vectors \
  -H 'Content-Type: application/json' \
  -d '{"items": [{"id": "v1", "vector": [1.0, 0.0, 0.0]}]}'

# Query
curl -X POST http://localhost:8000/collections/demo/query \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.9, 0.1, 0.0], "k": 5}'
```

API endpoints: `GET /health`, `POST /collections`, `GET /collections`,
`GET /collections/{name}`, `DELETE /collections/{name}`,
`POST /collections/{name}/vectors`, `POST /collections/{name}/query`.

## Project structure

```
src/vecsearch/
├── __init__.py          # version
├── distance.py          # squared L2, angular, inner product (batched)
├── index.py             # Index protocol, IdMap, validation
├── flat.py              # exact search, ground truth computation
├── hnsw.py              # HNSW algorithms 1–5
├── kmeans.py            # k-means++ and Lloyd
├── ivf.py               # IVF-Flat (train, add, search)
├── pq.py                # Product Quantisation with ADC search
├── filtered.py          # pre/post-filter metadata search
├── persist.py           # save/load (meta.json + arrays.npz)
├── eval.py              # recall@k, QPS, latency, environment
├── datasets.py          # download, checksum, load, subset
├── cli.py               # CLI entry point
└── service/
    ├── app.py           # FastAPI routes
    ├── models.py        # Pydantic schemas
    └── store.py         # collection management
bench/
├── configs/             # quick.json (CI), full.json (real data)
├── run_benchmark.py     # benchmark runner
├── plot_results.py      # matplotlib charts
├── profile_hnsw.py      # HNSW profiler
└── export_site_data.py  # export data for the showcase site
site/                    # static showcase site (GitHub Pages)
docs/
├── BENCHMARK.md         # results, analysis, limitations
├── BUILD_LOG.md         # per-phase build documentation
├── STUDY_GUIDE.md       # interview preparation (Dutch)
└── decisions/           # ADR-001 through ADR-015
```

## Reproduce

```bash
# Quick (lint + tests + synthetic benchmark, ~90 seconds)
scripts/reproduce.sh --quick

# Full (includes Fashion-MNIST benchmark, ~15 minutes)
scripts/reproduce.sh
```

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management
- ~2 GB disk for datasets (Fashion-MNIST + GloVe-25)

## Documentation

- [BENCHMARK.md](docs/BENCHMARK.md) — full results and analysis
- [BUILD_LOG.md](docs/BUILD_LOG.md) — per-phase build documentation
- [STUDY_GUIDE.md](docs/STUDY_GUIDE.md) — interview preparation (Dutch)
- [GLOSSARY.md](docs/GLOSSARY.md) — terms and definitions
- [decisions/](docs/decisions/) — Architecture Decision Records (ADR-001–015)

## Data attribution

- **Fashion-MNIST**: Zalando Research ([MIT License](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE)).
  Xiao, Han, Kashif Rasul, and Roland Vollgraf. "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms." arXiv:1708.07747.
- **GloVe-25**: Stanford NLP ([Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/)).
  Jeffrey Pennington, Richard Socher, and Christopher D. Manning. "GloVe: Global Vectors for Word Representation." EMNLP 2014.
- Both datasets obtained via [ann-benchmarks.com](http://ann-benchmarks.com/).

## Limitations

- Pure Python + NumPy: 3–4× slower than C++ (hnswlib) on 784-D data, ~10× on 25-D.
- Benchmarked on 20k vectors (Fashion-MNIST, 784-D) and 100k vectors (GloVe-25, 25-D); no results above 100k.
- No FAISS comparison (incompatible with NumPy 2.x).
- No multi-threaded benchmarks; all measurements single-threaded on a shared cloud VM.
- Service persistence is O(n) per write; not crash-safe.

## License

MIT
