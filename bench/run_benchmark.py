"""Benchmark runner: measures recall@10 vs QPS for all methods on real datasets.

Usage:
    python bench/run_benchmark.py --config bench/configs/full.json --dataset fashion-mnist
    python bench/run_benchmark.py --config bench/configs/quick.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

# Single-threaded for fair comparison
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from typing import TYPE_CHECKING

from vecsearch.datasets import (
    load,
    subset,
    synthetic_clustered,
)
from vecsearch.distance import normalise
from vecsearch.eval import environment, measure_queries, recall_at_k
from vecsearch.flat import FlatIndex, compute_ground_truth
from vecsearch.hnsw import HNSWIndex
from vecsearch.ivf import IVFIndex

if TYPE_CHECKING:
    import numpy as np


def run_own_method(
    method: dict,  # noqa: ANN401
    base: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    metric: str,
    k: int,
    n_repeats: int,
    n_warmup: int,
) -> list[dict]:  # noqa: ANN401
    """Run one own method and return results for each search param config."""
    results = []
    mtype = method["type"]
    params = method.get("params", {})
    dim = base.shape[1]

    if mtype == "flat":
        t0 = time.perf_counter()
        idx = FlatIndex(dim=dim, metric=metric)
        idx.add(list(range(len(base))), base)
        build_time = time.perf_counter() - t0

        def search_fn(q: np.ndarray, k: int) -> tuple:  # noqa: ANN401
            return idx.search(q, k)

        qm = measure_queries(search_fn, queries, k, n_warmup=n_warmup, n_repeats=n_repeats)
        ids_list, _ = idx.search_batch(queries, k)
        rec = recall_at_k(ids_list, gt, k)

        results.append(
            {
                "method": method["name"],
                "params": "{}",
                "recall_at_10": rec,
                "build_time_s": build_time,
                **qm,
            }
        )

    elif mtype == "hnsw":
        t0 = time.perf_counter()
        idx = HNSWIndex(dim=dim, metric=metric, **params)
        idx.add(list(range(len(base))), base)
        build_time = time.perf_counter() - t0

        for sp in method.get("search_params", [{}]):
            ef = sp.get("ef_search", idx.ef_search)

            def search_fn(q: np.ndarray, k: int, _ef: int = ef) -> tuple:  # noqa: ANN401
                return idx.search(q, k, ef_search=_ef)

            qm = measure_queries(search_fn, queries, k, n_warmup=n_warmup, n_repeats=n_repeats)
            ids_list, _ = idx.search_batch(queries, k, ef_search=ef)
            rec = recall_at_k(ids_list, gt, k)

            results.append(
                {
                    "method": method["name"],
                    "params": json.dumps(sp),
                    "recall_at_10": rec,
                    "build_time_s": build_time,
                    **qm,
                }
            )

    elif mtype == "ivf":
        nlist = params.get("nlist", round(4 * math.sqrt(len(base))))
        seed = params.get("seed", 42)

        t0 = time.perf_counter()
        idx = IVFIndex(dim=dim, metric=metric, nlist=nlist, seed=seed)
        idx.train(base)
        idx.add(list(range(len(base))), base)
        build_time = time.perf_counter() - t0

        for sp in method.get("search_params", [{}]):
            nprobe = sp.get("nprobe", 1)

            def search_fn(q: np.ndarray, k: int, _np: int = nprobe) -> tuple:  # noqa: ANN401
                return idx.search(q, k, nprobe=_np)

            qm = measure_queries(search_fn, queries, k, n_warmup=n_warmup, n_repeats=n_repeats)
            ids_list, _ = idx.search_batch(queries, k, nprobe=nprobe)
            rec = recall_at_k(ids_list, gt, k)

            results.append(
                {
                    "method": method["name"],
                    "params": json.dumps(sp),
                    "recall_at_10": rec,
                    "build_time_s": build_time,
                    **qm,
                }
            )

    return results


def run_hnswlib_method(
    method: dict,  # noqa: ANN401
    base: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    metric: str,
    k: int,
    n_repeats: int,
    n_warmup: int,
) -> list[dict]:  # noqa: ANN401
    """Run hnswlib benchmark."""
    import hnswlib

    results = []
    params = method.get("params", {})
    dim = base.shape[1]
    space = "cosine" if metric == "angular" else "l2"

    t0 = time.perf_counter()
    idx = hnswlib.Index(space=space, dim=dim)
    idx.init_index(
        max_elements=len(base),
        M=params.get("M", 16),
        ef_construction=params.get("ef_construction", 100),
        random_seed=params.get("random_seed", 42),
    )
    idx.set_num_threads(1)
    idx.add_items(base, list(range(len(base))))
    build_time = time.perf_counter() - t0

    for sp in method.get("search_params", [{}]):
        ef = sp.get("ef", 50)
        idx.set_ef(ef)

        def search_fn(q: np.ndarray, k: int) -> tuple:  # noqa: ANN401
            labels, dists = idx.knn_query(q.reshape(1, -1), k=k)
            return labels[0].tolist(), dists[0]

        qm = measure_queries(search_fn, queries, k, n_warmup=n_warmup, n_repeats=n_repeats)

        idx.set_ef(ef)
        labels, _ = idx.knn_query(queries, k=k)
        ids_list = [row.tolist() for row in labels]
        rec = recall_at_k(ids_list, gt, k)

        results.append(
            {
                "method": method["name"],
                "params": json.dumps(sp),
                "recall_at_10": rec,
                "build_time_s": build_time,
                **qm,
            }
        )

    return results


def run_faiss_method(
    method: dict,  # noqa: ANN401
    base: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    metric: str,
    k: int,
    n_repeats: int,
    n_warmup: int,
) -> list[dict]:  # noqa: ANN401
    """Run FAISS benchmark (HNSW or IVF)."""
    import faiss

    faiss.omp_set_num_threads(1)
    results = []
    params = method.get("params", {})
    dim = base.shape[1]
    mtype = method["type"]

    if metric == "angular":
        base_norm = normalise(base)
        queries_norm = normalise(queries)
    else:
        base_norm = base
        queries_norm = queries

    if mtype == "faiss_hnsw":
        M = params.get("M", 16)
        t0 = time.perf_counter()
        idx = faiss.IndexHNSWFlat(dim, M)
        idx.hnsw.efConstruction = params.get("efConstruction", 100)
        idx.add(base_norm)
        build_time = time.perf_counter() - t0

        for sp in method.get("search_params", [{}]):
            ef = sp.get("efSearch", 50)
            idx.hnsw.efSearch = ef

            def search_fn(q: np.ndarray, k: int) -> tuple:  # noqa: ANN401
                dists_r, ids_r = idx.search(q.reshape(1, -1), k)
                return ids_r[0].tolist(), dists_r[0]

            qm = measure_queries(
                search_fn,
                queries_norm,
                k,
                n_warmup=n_warmup,
                n_repeats=n_repeats,
            )

            idx.hnsw.efSearch = ef
            dists_all, ids_all = idx.search(queries_norm, k)
            ids_list = [row.tolist() for row in ids_all]
            rec = recall_at_k(ids_list, gt, k)

            results.append(
                {
                    "method": method["name"],
                    "params": json.dumps(sp),
                    "recall_at_10": rec,
                    "build_time_s": build_time,
                    **qm,
                }
            )

    elif mtype == "faiss_ivf":
        nlist = round(4 * math.sqrt(len(base)))
        t0 = time.perf_counter()
        quantizer = faiss.IndexFlatL2(dim) if metric == "l2" else faiss.IndexFlatIP(dim)
        idx = faiss.IndexIVFFlat(quantizer, dim, nlist)
        idx.train(base_norm)
        idx.add(base_norm)
        build_time = time.perf_counter() - t0

        for sp in method.get("search_params", [{}]):
            nprobe = sp.get("nprobe", 1)
            idx.nprobe = nprobe

            def search_fn(q: np.ndarray, k: int) -> tuple:  # noqa: ANN401
                dists_r, ids_r = idx.search(q.reshape(1, -1), k)
                return ids_r[0].tolist(), dists_r[0]

            qm = measure_queries(
                search_fn,
                queries_norm,
                k,
                n_warmup=n_warmup,
                n_repeats=n_repeats,
            )

            idx.nprobe = nprobe
            dists_all, ids_all = idx.search(queries_norm, k)
            ids_list = [row.tolist() for row in ids_all]
            rec = recall_at_k(ids_list, gt, k)

            results.append(
                {
                    "method": method["name"],
                    "params": json.dumps(sp),
                    "recall_at_10": rec,
                    "build_time_s": build_time,
                    **qm,
                }
            )

    return results


def run_benchmark(
    config_path: str,
    dataset_name: str | None = None,
    output_dir: str | None = None,
) -> None:
    """Run the full benchmark from a config file."""
    config = json.loads(Path(config_path).read_text())
    env = environment()

    if config.get("synthetic"):
        # Quick mode: synthetic data
        n_base = config["n_base"]
        n_queries = config.get("n_queries", 100)
        dim = config["dim"]
        k = config["k"]
        seed = config.get("seed", 42)
        n_repeats = config.get("n_repeats", 1)
        n_warmup = config.get("n_warmup", 10)

        base, queries = synthetic_clustered(n_base, dim, seed=seed, n_queries=n_queries)
        metric = "l2"

        # Compute ground truth
        gt, _ = compute_ground_truth(base, queries, k=100, metric=metric)

        out = Path(output_dir) if output_dir else Path("bench/results/quick")
        out.mkdir(parents=True, exist_ok=True)

        all_results = []
        for method in config["methods"]:
            print(f"  Running {method['name']}...")
            results = run_own_method(method, base, queries, gt, metric, k, n_repeats, n_warmup)
            all_results.extend(results)

        # Save results
        for r in all_results:
            r["environment"] = env
            r["dataset"] = "synthetic"
            r["n_base"] = n_base
            r["synthetic"] = True

        (out / "results.json").write_text(json.dumps(all_results, indent=2))
        print(f"Quick benchmark done: {len(all_results)} results in {out}")
        return

    # Full mode
    datasets = [dataset_name] if dataset_name else config.get("datasets", [])
    k = config["k"]
    n_repeats = config.get("n_repeats", 3)
    n_warmup = config.get("n_warmup", 100)

    for ds_name in datasets:
        ds_config = config["dataset_configs"][ds_name]
        n_base = ds_config["n_base"]
        n_queries = ds_config["n_queries"]
        metric = ds_config["metric"]

        print(f"\n=== Dataset: {ds_name} (n_base={n_base}, metric={metric}) ===")

        data = load(ds_name, data_dir=Path("data"))
        sub = subset(data, n_base=n_base, n_queries=n_queries)
        base = sub["train"]
        queries = sub["test"]

        if metric == "angular":
            base = normalise(base)
            queries_norm = normalise(queries)
        else:
            queries_norm = queries

        # Compute ground truth
        print("Computing ground truth...")
        q_vecs = queries_norm if metric == "angular" else queries
        gt, _ = compute_ground_truth(base, q_vecs, k=100, metric=metric)

        out = Path(output_dir) if output_dir else Path(f"bench/results/{ds_name}")
        out.mkdir(parents=True, exist_ok=True)

        all_results: list[dict] = []

        # Own methods
        for method in config["methods"]["own"]:
            print(f"  Running {method['name']}...")
            t0 = time.perf_counter()
            results = run_own_method(
                method,
                base,
                q_vecs,
                gt,
                metric,
                k,
                n_repeats,
                n_warmup,
            )
            elapsed = time.perf_counter() - t0
            print(f"    Done in {elapsed:.1f}s")
            all_results.extend(results)

        # Reference methods
        for method in config["methods"]["reference"]:
            print(f"  Running {method['name']}...")
            t0 = time.perf_counter()
            try:
                if method["type"] == "hnswlib":
                    results = run_hnswlib_method(
                        method,
                        base,
                        q_vecs,
                        gt,
                        metric,
                        k,
                        n_repeats,
                        n_warmup,
                    )
                elif method["type"] in ("faiss_hnsw", "faiss_ivf"):
                    results = run_faiss_method(
                        method,
                        base,
                        q_vecs,
                        gt,
                        metric,
                        k,
                        n_repeats,
                        n_warmup,
                    )
                else:
                    print(f"    Unknown reference type: {method['type']}")
                    continue
                elapsed = time.perf_counter() - t0
                print(f"    Done in {elapsed:.1f}s")
                all_results.extend(results)
            except Exception as e:
                print(f"    FAILED: {e}")

        # Save results
        for r in all_results:
            r["environment"] = env
            r["dataset"] = ds_name
            r["n_base"] = n_base
            r["synthetic"] = False

        (out / "results.json").write_text(json.dumps(all_results, indent=2))

        # Also write summary CSV
        with open(out / "summary.csv", "w", newline="") as f:
            if all_results:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "method",
                        "params",
                        "recall_at_10",
                        "qps_median",
                        "qps_min",
                        "qps_max",
                        "p50_ms",
                        "p95_ms",
                        "build_time_s",
                        "n_base",
                        "dataset",
                    ],
                )
                writer.writeheader()
                for r in all_results:
                    writer.writerow({k: r.get(k, "") for k in writer.fieldnames})

        print(f"Results saved to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vector search benchmark")
    parser.add_argument("--config", required=True, help="Path to benchmark config JSON")
    parser.add_argument("--dataset", default=None, help="Dataset name (for full benchmark)")
    parser.add_argument("--output", default=None, help="Output directory")
    args = parser.parse_args()
    run_benchmark(args.config, args.dataset, args.output)


if __name__ == "__main__":
    main()
