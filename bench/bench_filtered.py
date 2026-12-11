"""Benchmark: pre-filter vs post-filter on Flat and HNSW indexes.

Measures recall@k and QPS at different filter selectivities (10%, 50%, 90% pass).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vecsearch.filtered import (
    MetadataStore,
    flat_filtered_search,
    hnsw_filtered_search,
)
from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


def build_data(
    n: int, dim: int, seed: int = 42
) -> tuple[np.ndarray, list[int], list[dict[str, object]]]:
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    ids = list(range(n))
    meta: list[dict[str, object]] = [{"group": int(i % 10)} for i in range(n)]
    return vectors, ids, meta


def ground_truth_filtered(
    flat: FlatIndex,
    store: MetadataStore,
    queries: np.ndarray,
    k: int,
    fn: object,
) -> list[set[int | str]]:
    gt: list[set[int | str]] = []
    for i in range(len(queries)):
        ids, _ = flat_filtered_search(flat, store, queries[i], k, fn, strategy="pre")  # type: ignore[arg-type]
        gt.append(set(ids))
    return gt


def measure(
    search_fn: object,
    queries: np.ndarray,
    k: int,
    repeats: int = 3,
) -> tuple[float, list[list[int | str]]]:
    """Returns (QPS, list of result id-lists)."""
    all_ids: list[list[int | str]] = []
    best_elapsed = float("inf")
    for _ in range(repeats):
        result_ids: list[list[int | str]] = []
        t0 = time.perf_counter()
        for i in range(len(queries)):
            ids, _ = search_fn(queries[i])  # type: ignore[misc]
            result_ids.append(ids)
        elapsed = time.perf_counter() - t0
        if elapsed < best_elapsed:
            best_elapsed = elapsed
            all_ids = result_ids
    qps = len(queries) / best_elapsed if best_elapsed > 0 else 0
    return qps, all_ids


def recall_from_sets(results: list[list[int | str]], ground: list[set[int | str]]) -> float:
    total = 0.0
    for res, gt in zip(results, ground, strict=False):
        if len(gt) == 0:
            continue
        total += len(set(res) & gt) / len(gt)
    return total / len(ground)


def run_benchmark() -> list[dict[str, object]]:
    n, dim, n_queries, k = 5000, 32, 200, 10
    selectivities = [0.1, 0.5, 0.9]

    vectors, ids, meta = build_data(n, dim)
    queries_rng = np.random.default_rng(99)
    queries = queries_rng.standard_normal((n_queries, dim)).astype(np.float32)

    flat = FlatIndex(dim=dim, metric="l2")
    flat.add(ids, vectors)

    hnsw = HNSWIndex(
        dim=dim,
        metric="l2",
        M=12,
        ef_construction=80,
        ef_search=40,
        selection="heuristic",
    )
    hnsw.add(ids, vectors)

    store = MetadataStore()
    store.set_batch(ids, meta)

    results: list[dict[str, object]] = []

    for sel in selectivities:
        n_groups = max(1, int(10 * sel))
        passing_groups = set(range(n_groups))
        fn = lambda m, _pg=passing_groups: m.get("group", -1) in _pg  # noqa: E731
        label = f"{int(sel * 100)}% pass"

        gt = ground_truth_filtered(flat, store, queries, k, fn)

        for strategy in ("pre", "post"):
            _fn = fn  # bind for closure

            qps, res_ids = measure(
                lambda q, s=strategy, f=_fn: flat_filtered_search(
                    flat, store, q, k, f, strategy=s
                ),
                queries,
                k,
            )
            rec = recall_from_sets(res_ids, gt)
            row = {
                "index": "flat",
                "strategy": strategy,
                "selectivity": label,
                "recall": round(rec, 4),
                "qps": round(qps, 1),
            }
            results.append(row)
            print(f"Flat {strategy:4s} {label}: recall={rec:.4f}  QPS={qps:.1f}")

        for strategy in ("post", "pre"):
            _fn = fn  # bind for closure

            qps, res_ids = measure(
                lambda q, s=strategy, f=_fn: hnsw_filtered_search(
                    hnsw, store, q, k, f, strategy=s, expansion=6
                ),
                queries,
                k,
            )
            rec = recall_from_sets(res_ids, gt)
            row = {
                "index": "hnsw",
                "strategy": strategy,
                "selectivity": label,
                "recall": round(rec, 4),
                "qps": round(qps, 1),
            }
            results.append(row)
            print(f"HNSW {strategy:4s} {label}: recall={rec:.4f}  QPS={qps:.1f}")

    return results


def main() -> None:
    results = run_benchmark()
    out = Path("bench/results/filtered")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out / 'results.json'}")

    # Summary table
    print("\n| Index | Strategy | Selectivity | Recall@10 | QPS |")
    print("|-------|----------|-------------|-----------|-----|")
    for r in results:
        idx = r["index"]
        strat = r["strategy"]
        sel = r["selectivity"]
        rec = r["recall"]
        qps_val = r["qps"]
        print(f"| {idx:5s} | {strat:8s} | {sel:11s} | {rec:.4f}    | {qps_val:>7.1f} |")


if __name__ == "__main__":
    main()
