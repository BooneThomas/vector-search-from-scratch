"""Benchmark: effect of tombstone deletes on HNSW recall.

Measures recall@10 at increasing delete percentages (0-80%).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


def run_benchmark() -> list[dict[str, object]]:
    rng = np.random.default_rng(42)
    n, dim, n_queries, k = 2000, 32, 100, 10
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((n_queries, dim)).astype(np.float32)
    ids = list(range(n))

    delete_pcts = [0, 10, 20, 30, 40, 50, 60, 70, 80]
    results: list[dict[str, object]] = []

    for pct in delete_pcts:
        hnsw = HNSWIndex(
            dim=dim,
            metric="l2",
            M=12,
            ef_construction=80,
            ef_search=40,
            selection="heuristic",
        )
        hnsw.add(ids, vectors)

        n_delete = int(n * pct / 100)
        delete_ids = list(range(n_delete))
        if delete_ids:
            hnsw.delete(delete_ids)

        live_ids = list(range(n_delete, n))
        flat = FlatIndex(dim=dim, metric="l2")
        if live_ids:
            flat.add(live_ids, vectors[n_delete:])

        total_recall = 0.0
        for i in range(n_queries):
            gt_ids, _ = flat.search(queries[i], k)
            gt_set = set(gt_ids)
            if not gt_set:
                continue
            hnsw_ids, _ = hnsw.search(queries[i], k, ef_search=40)
            hnsw_set = set(hnsw_ids)
            total_recall += len(gt_set & hnsw_set) / min(k, len(gt_set))

        avg_recall = total_recall / n_queries if n_queries > 0 else 0
        row: dict[str, object] = {
            "delete_pct": pct,
            "n_deleted": n_delete,
            "n_live": n - n_delete,
            "recall_at_10": round(avg_recall, 4),
        }
        results.append(row)
        print(
            f"Delete {pct:2d}%: {n_delete:4d} deleted, "
            f"{n - n_delete:4d} live, recall={avg_recall:.4f}"
        )

    return results


def main() -> None:
    results = run_benchmark()
    out = Path("bench/results/deletes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out / 'results.json'}")

    print("\n| Delete % | Live | Recall@10 |")
    print("|----------|------|-----------|")
    for r in results:
        print(f"| {r['delete_pct']:>7d}% | {r['n_live']:>4d} | {r['recall_at_10']:.4f}    |")


if __name__ == "__main__":
    main()
