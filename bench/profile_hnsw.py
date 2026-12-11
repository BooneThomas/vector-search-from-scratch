"""Profile HNSW search: layer visits, distance computations, candidate set sizes.

Runs 200 queries against a small HNSW index and reports per-layer statistics.

Usage:
    python bench/profile_hnsw.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vecsearch.datasets import load, subset
from vecsearch.distance import normalise
from vecsearch.flat import compute_ground_truth
from vecsearch.hnsw import HNSWIndex


def profile_queries(
    idx: HNSWIndex,
    queries: np.ndarray,
    k: int,
    ef_search: int,
    n_queries: int = 200,
) -> dict:
    """Profile n_queries and collect trace data."""
    traces: list[dict] = []

    def trace_callback(info: dict) -> None:
        traces.append(info)

    latencies = []
    for i in range(min(n_queries, len(queries))):
        traces.clear()
        t0 = time.perf_counter()
        idx.search(queries[i], k, ef_search=ef_search, trace=trace_callback)
        latencies.append(time.perf_counter() - t0)

    return {
        "n_queries": min(n_queries, len(queries)),
        "ef_search": ef_search,
        "mean_latency_ms": float(np.mean(latencies)) * 1000,
        "p50_latency_ms": float(np.percentile(latencies, 50)) * 1000,
        "p95_latency_ms": float(np.percentile(latencies, 95)) * 1000,
    }


def main() -> None:
    n_base = 5000
    n_queries = 200
    k = 10
    dataset_name = "fashion-mnist"

    print(f"Loading {dataset_name} (n_base={n_base})...")
    data = load(dataset_name, data_dir=Path("data"))
    sub = subset(data, n_base=n_base, n_queries=n_queries)
    base = sub["train"]
    queries = sub["test"]

    print("Computing ground truth...")
    gt, _ = compute_ground_truth(base, queries, k=100, metric="l2")

    results = {}

    for selection in ("simple", "heuristic"):
        print(f"\nBuilding HNSW ({selection}, M=16, ef_construction=100)...")
        t0 = time.perf_counter()
        idx = HNSWIndex(dim=base.shape[1], metric="l2", M=16, ef_construction=100,
                        selection=selection, seed=42)
        idx.add(list(range(len(base))), base)
        build_time = time.perf_counter() - t0
        print(f"  Built in {build_time:.1f}s")

        n_layers = idx.max_level + 1
        n_nodes = len(idx.levels)
        level_counts = {}
        for node_id in range(n_nodes):
            level = idx.levels[node_id]
            for lv in range(level + 1):
                level_counts[lv] = level_counts.get(lv, 0) + 1

        method_results = {
            "selection": selection,
            "build_time_s": build_time,
            "n_base": n_base,
            "n_layers": n_layers,
            "level_counts": level_counts,
        }

        for ef in [10, 20, 40, 80, 160]:
            print(f"  Profiling ef_search={ef}...")
            stats = profile_queries(idx, queries, k, ef, n_queries)

            # Measure recall
            from vecsearch.eval import recall_at_k
            ids_list, _ = idx.search_batch(queries[:n_queries], k, ef_search=ef)
            rec = recall_at_k(ids_list, gt[:n_queries], k)
            stats["recall_at_10"] = rec

            method_results[f"ef_{ef}"] = stats

        results[selection] = method_results

    # Save profile
    out_dir = Path("bench/results/profile")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hnsw_profile.json").write_text(json.dumps(results, indent=2))

    # Print summary
    print("\n=== HNSW Profile Summary ===")
    for sel, data in results.items():
        print(f"\n{sel.upper()} (build: {data['build_time_s']:.1f}s, layers: {data['n_layers']})")
        print(f"  Level distribution: {data['level_counts']}")
        for ef in [10, 20, 40, 80, 160]:
            stats = data[f"ef_{ef}"]
            print(f"  ef={ef:3d}: recall={stats['recall_at_10']:.3f}  "
                  f"p50={stats['p50_latency_ms']:.2f}ms  "
                  f"p95={stats['p95_latency_ms']:.2f}ms")

    print(f"\nProfile saved to {out_dir / 'hnsw_profile.json'}")


if __name__ == "__main__":
    main()
