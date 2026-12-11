"""Export benchmark and HNSW demo data for the showcase site.

Outputs:
  site/data/benchmark_summary.json — benchmark results for the chart
  site/data/hnsw_demo.json — small 2D HNSW index with search traces
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


def export_benchmark_summary(out_dir: Path) -> None:
    """Export benchmark results as a lightweight JSON for the site chart."""
    results_dir = Path("bench/results")
    all_data: dict[str, list[dict]] = {}

    for dataset_dir in results_dir.iterdir():
        if not dataset_dir.is_dir():
            continue
        results_file = dataset_dir / "results.json"
        if not results_file.exists():
            continue
        data = json.loads(results_file.read_text())
        if not data or "method" not in data[0]:
            continue
        ds_name = dataset_dir.name
        summary = []
        for r in data:
            summary.append(
                {
                    "method": r["method"],
                    "params": r.get("params", "{}"),
                    "recall_at_10": round(r["recall_at_10"], 4),
                    "qps_median": round(r["qps_median"], 1),
                    "p50_ms": round(r["p50_ms"], 3),
                    "p95_ms": round(r["p95_ms"], 3),
                    "build_time_s": round(r["build_time_s"], 1),
                }
            )
        all_data[ds_name] = summary

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(all_data, indent=2))
    total = sum(len(v) for v in all_data.values())
    print(f"Exported {total} benchmark results to {out_dir / 'benchmark_summary.json'}")


def export_hnsw_demo(out_dir: Path) -> None:
    """Build a small 2D HNSW index and export it with search traces."""
    rng = np.random.default_rng(42)
    n_points = 300
    points = rng.standard_normal((n_points, 2)).astype(np.float32)

    # Cluster the points into 5 groups for visual interest
    centers = np.array([[-2, -2], [2, -2], [0, 2], [-3, 1], [3, 1]], dtype=np.float32)
    assignments = rng.integers(0, len(centers), size=n_points)
    for i in range(n_points):
        points[i] = points[i] * 0.4 + centers[assignments[i]]

    # Build HNSW
    idx = HNSWIndex(dim=2, metric="l2", M=6, ef_construction=50, selection="heuristic", seed=42)
    idx.add(list(range(n_points)), points)

    # Build flat for ground truth
    flat = FlatIndex(dim=2, metric="l2")
    flat.add(list(range(n_points)), points)

    # Export graph structure (layer 0 only for the demo)
    edges: list[list[int]] = []
    for node_id in range(n_points):
        if len(idx.links[node_id]) > 0:
            edges.append(list(idx.links[node_id][0]))
        else:
            edges.append([])

    # Pick 5 example queries
    query_indices = [0, 50, 100, 150, 200]
    queries = []
    for qi in query_indices:
        q = points[qi] + rng.standard_normal(2).astype(np.float32) * 0.3

        for ef_search in [1, 5, 20]:
            trace_data: list[dict] = []

            def trace_cb(info: dict, _td: list[dict] = trace_data) -> None:
                _td.append(info)

            ids, dists = idx.search(q, k=10, ef_search=ef_search, trace=trace_cb)

            # Ground truth
            gt_ids, gt_dists = flat.search(q, k=10)

            queries.append(
                {
                    "query": q.tolist(),
                    "ef_search": ef_search,
                    "result_ids": ids,
                    "result_dists": [round(float(d), 4) for d in dists],
                    "gt_ids": gt_ids,
                    "gt_dists": [round(float(d), 4) for d in gt_dists],
                    "trace": trace_data,
                }
            )

    demo = {
        "points": points.tolist(),
        "edges": edges,
        "n_layers": idx.max_level + 1,
        "entry_point": idx.entry_point,
        "queries": queries,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hnsw_demo.json").write_text(json.dumps(demo))
    size_kb = (out_dir / "hnsw_demo.json").stat().st_size / 1024
    print(
        f"Exported HNSW demo ({n_points} points, {len(queries)} traces) "
        f"to {out_dir / 'hnsw_demo.json'} ({size_kb:.0f} KB)"
    )


def main() -> None:
    out_dir = Path("site/data")
    export_benchmark_summary(out_dir)
    export_hnsw_demo(out_dir)


if __name__ == "__main__":
    main()
