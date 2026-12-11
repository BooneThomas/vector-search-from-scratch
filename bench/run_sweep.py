"""Parameter sweep on 10k Fashion-MNIST: M × ef_construction × selection rule."""

import json
import time
from pathlib import Path

from vecsearch.datasets import load
from vecsearch.eval import environment, recall_at_k
from vecsearch.flat import compute_ground_truth
from vecsearch.hnsw import HNSWIndex


def main() -> None:
    n_base = 10_000
    n_queries = 200
    k = 10
    seed = 42

    print("Loading Fashion-MNIST...")
    ds = load("fashion-mnist")
    base = ds["train"][:n_base]
    queries = ds["test"][:n_queries]

    print("Computing ground truth...")
    gt_ids, _ = compute_ground_truth(base, queries, k=k, metric="l2")

    M_values = [8, 16, 32]
    ef_construction_values = [50, 100, 200]
    ef_search_values = [10, 20, 40, 80, 160, 320]
    selections = ["simple", "heuristic"]

    results = []
    env = environment()

    for selection in selections:
        for M in M_values:
            for ef_c in ef_construction_values:
                print(f"  {selection} M={M} ef_c={ef_c}...", flush=True)
                t0 = time.perf_counter()
                idx = HNSWIndex(
                    dim=base.shape[1],
                    M=M,
                    ef_construction=ef_c,
                    metric="l2",
                    selection=selection,
                    seed=seed,
                )
                ids_build = [str(i) for i in range(len(base))]
                idx.add(ids_build, base)
                build_time = time.perf_counter() - t0

                for ef_s in ef_search_values:
                    idx.ef_search = ef_s
                    ids_list = []
                    t0 = time.perf_counter()
                    for q in queries:
                        result_ids, _ = idx.search(q, k)
                        ids_list.append([int(x) for x in result_ids])
                    search_time = time.perf_counter() - t0

                    recall = recall_at_k(ids_list, gt_ids, k)
                    qps = n_queries / search_time

                    results.append(
                        {
                            "selection": selection,
                            "M": M,
                            "ef_construction": ef_c,
                            "ef_search": ef_s,
                            "recall_at_10": round(float(recall), 4),
                            "qps": round(qps, 1),
                            "build_time_s": round(build_time, 1),
                            "n_base": n_base,
                            "environment": env,
                        }
                    )

    out_dir = Path("bench/results/sweeps")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {len(results)} results to {out_path}")

    print("\n=== Best configs per selection rule (recall >= 0.99) ===")
    for sel in selections:
        sel_results = [r for r in results if r["selection"] == sel]
        high_recall = [r for r in sel_results if r["recall_at_10"] >= 0.99]
        if high_recall:
            best = max(high_recall, key=lambda r: r["qps"])
            print(
                f"  {sel}: M={best['M']} ef_c={best['ef_construction']} "
                f"ef_s={best['ef_search']} → recall={best['recall_at_10']} "
                f"QPS={best['qps']} build={best['build_time_s']}s"
            )


if __name__ == "__main__":
    main()
