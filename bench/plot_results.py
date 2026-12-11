"""Generate recall-vs-QPS and build-time bar charts from benchmark results.

Usage:
    python bench/plot_results.py bench/results/fashion-mnist/results.json
    python bench/plot_results.py .../fashion-mnist/results.json .../glove-25/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARKERS = ["o", "s", "^", "D", "v", "<", ">", "p", "*", "h"]
COLOURS_OWN = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
COLOURS_REF = ["#ff7f0e", "#8c564b", "#e377c2"]


def load_results(paths: list[str]) -> dict[str, list[dict]]:
    """Load results grouped by dataset."""
    by_dataset: dict[str, list[dict]] = {}
    for p in paths:
        data = json.loads(Path(p).read_text())
        for r in data:
            ds = r.get("dataset", "unknown")
            by_dataset.setdefault(ds, []).append(r)
    return by_dataset


def plot_recall_vs_qps(results: list[dict], dataset: str, out_dir: Path) -> None:
    """Plot recall@10 vs QPS for all methods on one dataset."""
    fig, ax = plt.subplots(figsize=(10, 6))

    methods: dict[str, list[dict]] = {}
    for r in results:
        methods.setdefault(r["method"], []).append(r)

    own_methods = [m for m in methods if not any(m.startswith(p) for p in ("hnswlib", "faiss"))]
    ref_methods = [m for m in methods if any(m.startswith(p) for p in ("hnswlib", "faiss"))]

    for i, name in enumerate(own_methods):
        pts = sorted(methods[name], key=lambda r: r["recall_at_10"])
        recalls = [r["recall_at_10"] for r in pts]
        qps_vals = [r["qps_median"] for r in pts]
        colour = COLOURS_OWN[i % len(COLOURS_OWN)]
        marker = MARKERS[i % len(MARKERS)]
        ax.plot(
            recalls,
            qps_vals,
            marker=marker,
            color=colour,
            label=name,
            linewidth=2,
            markersize=8,
        )

    for i, name in enumerate(ref_methods):
        pts = sorted(methods[name], key=lambda r: r["recall_at_10"])
        recalls = [r["recall_at_10"] for r in pts]
        qps_vals = [r["qps_median"] for r in pts]
        colour = COLOURS_REF[i % len(COLOURS_REF)]
        marker = MARKERS[(len(own_methods) + i) % len(MARKERS)]
        ax.plot(
            recalls,
            qps_vals,
            marker=marker,
            color=colour,
            label=name,
            linewidth=2,
            markersize=8,
            linestyle="--",
        )

    ax.set_xlabel("Recall@10", fontsize=12)
    ax.set_ylabel("QPS (queries/sec)", fontsize=12)
    ax.set_title(f"Recall vs QPS — {dataset}", fontsize=14)
    ax.legend(fontsize=10)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)

    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_recall_vs_qps.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / f'{dataset}_recall_vs_qps.png'}")


def plot_build_time(results: list[dict], dataset: str, out_dir: Path) -> None:
    """Bar chart of build times."""
    seen: dict[str, float] = {}
    for r in results:
        name = r["method"]
        if name not in seen:
            seen[name] = r["build_time_s"]

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(seen.keys())
    times = [seen[n] for n in names]
    bars = ax.bar(
        names,
        times,
        color=["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2"][
            : len(names)
        ],
    )

    for bar, t in zip(bars, times, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{t:.1f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylabel("Build time (seconds)", fontsize=12)
    ax.set_title(f"Index Build Time — {dataset}", fontsize=14)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(out_dir / f"{dataset}_build_time.png", dpi=150)
    plt.close(fig)
    print(f"Saved {out_dir / f'{dataset}_build_time.png'}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python bench/plot_results.py <results.json> [results.json ...]")
        sys.exit(1)

    by_dataset = load_results(sys.argv[1:])

    for dataset, results in by_dataset.items():
        out_dir = Path(f"bench/results/{dataset}")
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_recall_vs_qps(results, dataset, out_dir)
        plot_build_time(results, dataset, out_dir)


if __name__ == "__main__":
    main()
