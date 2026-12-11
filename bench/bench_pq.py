"""Benchmark: Product Quantisation memory vs recall tradeoff.

Measures recall@10 and compression ratio at different n_subvectors settings.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vecsearch.flat import FlatIndex
from vecsearch.pq import PQIndex


def run_benchmark() -> list[dict[str, object]]:
    rng = np.random.default_rng(42)
    n, dim, n_queries, k = 5000, 64, 200, 10
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((n_queries, dim)).astype(np.float32)

    flat = FlatIndex(dim=dim, metric="l2")
    flat.add(list(range(n)), vectors)

    gt_ids_all: list[set[int | str]] = []
    for i in range(n_queries):
        ids, _ = flat.search(queries[i], k)
        gt_ids_all.append(set(ids))

    raw_bytes = vectors.nbytes
    configs = [
        {"n_subvectors": 4, "n_centroids": 256},
        {"n_subvectors": 8, "n_centroids": 256},
        {"n_subvectors": 16, "n_centroids": 256},
        {"n_subvectors": 32, "n_centroids": 256},
        {"n_subvectors": 8, "n_centroids": 64},
        {"n_subvectors": 8, "n_centroids": 128},
    ]

    results: list[dict[str, object]] = []
    for cfg in configs:
        nsub = cfg["n_subvectors"]
        ncent = cfg["n_centroids"]
        label = f"M={nsub},K={ncent}"
        print(f"Training {label}...", end=" ", flush=True)

        idx = PQIndex(
            dim=dim,
            metric="l2",
            n_subvectors=nsub,
            n_centroids=ncent,
            seed=42,
        )
        t0 = time.perf_counter()
        idx.train(vectors, n_iter=20)
        idx.add(list(range(n)), vectors)
        build_time = time.perf_counter() - t0

        total_recall = 0.0
        t0 = time.perf_counter()
        for i in range(n_queries):
            pq_ids, _ = idx.search(queries[i], k)
            total_recall += len(set(pq_ids) & gt_ids_all[i]) / k
        search_time = time.perf_counter() - t0

        avg_recall = total_recall / n_queries
        qps = n_queries / search_time
        pq_bytes = idx.memory_bytes()
        ratio = raw_bytes / pq_bytes

        row: dict[str, object] = {
            "config": label,
            "n_subvectors": nsub,
            "n_centroids": ncent,
            "recall_at_10": round(avg_recall, 4),
            "qps": round(qps, 1),
            "build_s": round(build_time, 2),
            "pq_bytes": pq_bytes,
            "raw_bytes": raw_bytes,
            "compression_ratio": round(ratio, 1),
        }
        results.append(row)
        print(
            f"recall={avg_recall:.4f}  QPS={qps:.1f}  "
            f"compress={ratio:.1f}x  build={build_time:.1f}s"
        )

    return results


def main() -> None:
    results = run_benchmark()
    out = Path("bench/results/pq")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out / 'results.json'}")

    print("\n| Config | Recall@10 | QPS | Compression | Build |")
    print("|--------|-----------|-----|-------------|-------|")
    for r in results:
        print(
            f"| {r['config']:12s} | {r['recall_at_10']:.4f}    "
            f"| {r['qps']:>7.1f} | {r['compression_ratio']:>5.1f}x"
            f"      | {r['build_s']:>5.1f}s |"
        )


if __name__ == "__main__":
    main()
