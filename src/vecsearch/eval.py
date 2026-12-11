"""Evaluation metrics and measurement utilities.

Written once, reused by all indexes and the benchmark.
"""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable


def recall_at_k(
    returned_ids: list[list[int | str]],
    true_ids: np.ndarray,
    k: int,
) -> float:
    """Compute recall@k averaged over queries.

    returned_ids: list of lists of returned ids (length n_queries, each at most k).
    true_ids: (n_queries, >=k) array of ground truth neighbour indices.

    recall@k = |returned ∩ true_top_k| / k, averaged over queries.
    """
    n = len(returned_ids)
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(n):
        true_set = set(int(x) for x in true_ids[i, :k])
        returned_set = set(int(x) for x in returned_ids[i][:k])
        total += len(true_set & returned_set) / k
    return total / n


def measure_queries(
    search_fn: Callable[[np.ndarray, int], tuple[list[int | str], np.ndarray]],
    queries: np.ndarray,
    k: int,
    n_warmup: int = 100,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Measure QPS and latency of a search function.

    search_fn: a function that takes (query_vector, k) and returns (ids, distances).

    Returns dict with: qps_median, qps_min, qps_max, p50_ms, p95_ms, n_queries, n_repeats.
    """
    n_queries = len(queries)

    # Warm-up
    for i in range(min(n_warmup, n_queries)):
        search_fn(queries[i], k)

    all_qps: list[float] = []
    all_latencies: list[list[float]] = []

    for _ in range(n_repeats):
        latencies = []
        start_total = time.perf_counter()
        for i in range(n_queries):
            t0 = time.perf_counter()
            search_fn(queries[i], k)
            latencies.append(time.perf_counter() - t0)
        elapsed = time.perf_counter() - start_total

        qps = n_queries / elapsed if elapsed > 0 else 0.0
        all_qps.append(qps)
        all_latencies.append(latencies)

    # Aggregate
    qps_arr = np.array(all_qps)
    # Use all latencies from all repeats for percentiles
    flat_latencies = np.array([lat for repeat in all_latencies for lat in repeat]) * 1000  # ms

    return {
        "qps_median": float(np.median(qps_arr)),
        "qps_min": float(np.min(qps_arr)),
        "qps_max": float(np.max(qps_arr)),
        "p50_ms": float(np.percentile(flat_latencies, 50)),
        "p95_ms": float(np.percentile(flat_latencies, 95)),
        "n_queries": n_queries,
        "n_repeats": n_repeats,
    }


def measure_build(
    build_fn: Callable[[], Any],
) -> dict[str, float]:
    """Measure build time and peak RSS."""
    resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    result = build_fn()
    elapsed = time.perf_counter() - t0
    ru_after = resource.getrusage(resource.RUSAGE_SELF)

    # maxrss is in KB on Linux
    peak_rss_kb = ru_after.ru_maxrss

    return {
        "build_time_s": elapsed,
        "peak_rss_kb": peak_rss_kb,
        "result": result,
    }


def environment() -> dict[str, str]:
    """Capture the execution environment for reproducibility."""
    import numpy as np

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except FileNotFoundError:
        git_commit = "unknown"

    try:
        cpu_model = ""
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    cpu_model = line.split(":")[1].strip()
                    break
        if not cpu_model:
            cpu_model = platform.machine()
    except FileNotFoundError:
        cpu_model = platform.machine()

    try:
        load_avg = ", ".join(f"{x:.2f}" for x in os.getloadavg())
    except OSError:
        load_avg = "unavailable"

    return {
        "nproc": str(os.cpu_count() or "unknown"),
        "cpu": cpu_model,
        "ram_gb": f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1 << 30):.1f}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "git_commit": git_commit,
        "platform": platform.platform(),
        "load_average": load_avg,
        "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "note": "shared cloud VM",
    }
