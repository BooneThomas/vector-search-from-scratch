"""Command-line interface for vecsearch.

Usage:
    vecsearch data download --dataset fashion-mnist|glove-25|all
    vecsearch data verify   --dataset ...
    vecsearch build  --dataset ... --index flat|hnsw|ivf --out ...
    vecsearch query  --index ... --dataset ... --n 5 --k 10
    vecsearch bench  --config bench/configs/<name>.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path


def cmd_download(args: argparse.Namespace) -> int:
    from vecsearch.datasets import DATASETS, download

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [_resolve_dataset(args.dataset)]
    for name in datasets:
        print(f"Downloading {name}...")
        download(name, data_dir=Path(args.data_dir))
        print(f"  Saved to {args.data_dir}/{name}.hdf5")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    from vecsearch.datasets import DATASETS, verify_checksum

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [_resolve_dataset(args.dataset)]
    ok = True
    for name in datasets:
        try:
            digest = verify_checksum(name, data_dir=Path(args.data_dir))
            print(f"OK: {name} ({digest[:12]}...)")
        except FileNotFoundError:
            print(f"MISSING: {name}", file=sys.stderr)
            ok = False
        except ValueError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


def cmd_build(args: argparse.Namespace) -> int:
    from vecsearch.datasets import DATASETS as DS_INFO
    from vecsearch.datasets import _resolve_name, load, subset
    from vecsearch.distance import normalise
    from vecsearch.flat import FlatIndex
    from vecsearch.hnsw import HNSWIndex
    from vecsearch.ivf import IVFIndex
    from vecsearch.persist import save

    ds_name = _resolve_dataset(args.dataset)
    full_name = _resolve_name(ds_name)
    data = load(ds_name, data_dir=Path(args.data_dir))
    n_base = args.n_base or len(data["train"])
    sub = subset(data, n_base=n_base)
    base = sub["train"]
    metric = DS_INFO.get(full_name, {}).get("metric", "l2")
    dim = base.shape[1]

    if metric == "angular":
        base = normalise(base)

    print(f"Building {args.index} index on {len(base)} vectors (dim={dim}, metric={metric})...")
    t0 = time.perf_counter()

    idx: FlatIndex | HNSWIndex | IVFIndex
    if args.index == "flat":
        idx = FlatIndex(dim=dim, metric=metric)
        idx.add(list(range(len(base))), base)
    elif args.index == "hnsw":
        idx = HNSWIndex(
            dim=dim,
            metric=metric,
            M=args.M,
            ef_construction=args.ef_construction,
            selection=args.selection,
            seed=42,
        )
        idx.add(list(range(len(base))), base)
    elif args.index == "ivf":
        nlist = args.nlist or round(4 * math.sqrt(len(base)))
        idx = IVFIndex(dim=dim, metric=metric, nlist=nlist, seed=42)
        idx.train(base)
        idx.add(list(range(len(base))), base)
    else:
        print(f"Unknown index type: {args.index}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    print(f"Built in {elapsed:.1f}s ({len(base)} vectors)")

    out = Path(args.out)
    save(idx, out)
    print(f"Saved to {out}")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from typing import Any

    from vecsearch.datasets import load, subset
    from vecsearch.distance import normalise
    from vecsearch.eval import recall_at_k
    from vecsearch.flat import compute_ground_truth
    from vecsearch.persist import load as load_index

    idx: Any = load_index(Path(args.index))
    ds_name = _resolve_dataset(args.dataset)
    data = load(ds_name, data_dir=Path(args.data_dir))

    n_queries = args.n
    sub = subset(data, n_base=len(data["train"]), n_queries=n_queries)
    queries = sub["test"]
    metric = getattr(idx, "metric", "l2")

    if metric == "angular":
        queries = normalise(queries)

    k = args.k
    search_kwargs = {}
    if args.ef is not None:
        search_kwargs["ef_search"] = args.ef
    if args.nprobe is not None:
        search_kwargs["nprobe"] = args.nprobe

    print(f"Querying {n_queries} vectors (k={k})...")
    t0 = time.perf_counter()
    ids_list, dists_list = idx.search_batch(queries, k, **search_kwargs)
    elapsed = time.perf_counter() - t0

    for i in range(min(5, len(ids_list))):
        print(
            f"  Query {i}: top-{k} ids={ids_list[i][:5]}{'...' if k > 5 else ''} "
            f"dists={[f'{d:.4f}' for d in dists_list[i][:5]]}"
        )

    qps = len(queries) / elapsed if elapsed > 0 else 0
    print(f"\n{len(queries)} queries in {elapsed:.2f}s ({qps:.0f} QPS)")

    if args.recall:
        print("Computing ground truth for recall...")
        gt, _ = compute_ground_truth(
            data["train"][: len(data["train"])],
            queries,
            k=k,
            metric=metric,
        )
        rec = recall_at_k(ids_list, gt, k)
        print(f"Recall@{k}: {rec:.4f}")

    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    import importlib

    mod = importlib.import_module("bench.run_benchmark")
    mod.run_benchmark(args.config, args.dataset)
    return 0


def _resolve_dataset(name: str) -> str:
    """Pass through — datasets module handles aliases internally."""
    return name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vecsearch", description="Vector search from scratch")
    parser.add_argument("--data-dir", default="data", help="Data directory (default: data)")
    sub = parser.add_subparsers(dest="command")

    # data download / verify
    data_parser = sub.add_parser("data", help="Dataset operations")
    data_sub = data_parser.add_subparsers(dest="data_command")

    dl = data_sub.add_parser("download", help="Download datasets")
    dl.add_argument("--dataset", required=True, help="Dataset name or 'all'")

    vf = data_sub.add_parser("verify", help="Verify dataset checksums")
    vf.add_argument("--dataset", required=True, help="Dataset name or 'all'")

    # build
    build_parser = sub.add_parser("build", help="Build an index")
    build_parser.add_argument("--dataset", required=True, help="Dataset name")
    build_parser.add_argument("--index", required=True, choices=["flat", "hnsw", "ivf"])
    build_parser.add_argument("--out", required=True, help="Output directory")
    build_parser.add_argument("--n-base", type=int, default=None, help="Number of base vectors")
    build_parser.add_argument("--M", type=int, default=16, help="HNSW M parameter")
    build_parser.add_argument("--ef-construction", type=int, default=100)
    build_parser.add_argument("--selection", default="heuristic", choices=["simple", "heuristic"])
    build_parser.add_argument("--nlist", type=int, default=None, help="IVF nlist")

    # query
    query_parser = sub.add_parser("query", help="Query an index")
    query_parser.add_argument("--index", required=True, help="Index directory")
    query_parser.add_argument("--dataset", required=True, help="Dataset for queries")
    query_parser.add_argument("--n", type=int, default=5, help="Number of queries")
    query_parser.add_argument("--k", type=int, default=10)
    query_parser.add_argument("--ef", type=int, default=None, help="HNSW ef_search")
    query_parser.add_argument("--nprobe", type=int, default=None, help="IVF nprobe")
    query_parser.add_argument("--recall", action="store_true", help="Compute recall")

    # bench
    bench_parser = sub.add_parser("bench", help="Run benchmark")
    bench_parser.add_argument("--config", required=True, help="Benchmark config file")
    bench_parser.add_argument("--dataset", default=None, help="Dataset name")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "data":
        if args.data_command == "download":
            return cmd_download(args)
        elif args.data_command == "verify":
            return cmd_verify(args)
        else:
            data_parser.print_help()
            return 1
    elif args.command == "build":
        return cmd_build(args)
    elif args.command == "query":
        return cmd_query(args)
    elif args.command == "bench":
        return cmd_bench(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
