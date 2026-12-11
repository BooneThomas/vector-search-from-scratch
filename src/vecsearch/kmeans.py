"""k-means clustering: k-means++ initialisation and Lloyd iterations.

Used by IVF-Flat to partition the vector space into Voronoi cells.
"""

from __future__ import annotations

import numpy as np

from vecsearch.distance import Metric, compute_distances, validate_metric


def kmeans_plus_plus_init(
    data: np.ndarray,
    k: int,
    rng: np.random.Generator,
    metric: Metric,
) -> np.ndarray:
    """k-means++ initialisation: pick k centroids with probability proportional to distance."""
    n = len(data)
    centroids = np.empty((k, data.shape[1]), dtype=np.float32)

    # First centroid: random
    idx = rng.integers(0, n)
    centroids[0] = data[idx]

    for c in range(1, k):
        dists = compute_distances(data, centroids[:c], metric)  # (n, c)
        min_dists = dists.min(axis=1)  # (n,)
        np.maximum(min_dists, 0.0, out=min_dists)
        total = min_dists.sum()
        probs = np.ones(n, dtype=np.float32) / n if total <= 0 else min_dists / total
        idx = rng.choice(n, p=probs)
        centroids[c] = data[idx]

    return centroids


def lloyd(
    data: np.ndarray,
    centroids: np.ndarray,
    metric: Metric,
    max_iter: int = 25,
    tol: float = 1e-4,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's algorithm: assign, update, repeat.

    Returns (centroids, assignments). Stops after max_iter or when relative
    centroid movement < tol. Empty clusters are re-seeded with the point
    farthest from its centroid.
    """
    k = len(centroids)
    centroids = centroids.copy()

    for _ in range(max_iter):
        # Assign each point to nearest centroid
        dists = compute_distances(data, centroids, metric)  # (n, k)
        assignments = dists.argmin(axis=1)  # (n,)

        # Update centroids
        new_centroids = np.empty_like(centroids)
        for c in range(k):
            mask = assignments == c
            if mask.sum() == 0:
                # Empty cluster: re-seed with farthest point
                point_dists = dists[np.arange(len(data)), assignments]
                farthest = point_dists.argmax()
                new_centroids[c] = data[farthest]
            else:
                new_centroids[c] = data[mask].mean(axis=0)

        # Check convergence
        movement = np.linalg.norm(new_centroids - centroids) / (np.linalg.norm(centroids) + 1e-10)
        centroids = new_centroids
        if movement < tol:
            break

    # Final assignments
    dists = compute_distances(data, centroids, metric)
    assignments = dists.argmin(axis=1)

    return centroids, assignments


def train_kmeans(
    data: np.ndarray,
    nlist: int,
    metric: str,
    seed: int = 42,
    max_sample: int | None = None,
) -> np.ndarray:
    """Train k-means on data, returning centroids.

    Uses a training sample of min(n, max_sample or 50*nlist) vectors.
    """
    metric_typed = validate_metric(metric)
    rng = np.random.default_rng(seed)

    # Training sample
    if max_sample is None:
        max_sample = 50 * nlist
    n = len(data)
    if n > max_sample:
        perm = rng.permutation(n)[:max_sample]
        sample = data[perm]
    else:
        sample = data

    centroids = kmeans_plus_plus_init(sample, nlist, rng, metric_typed)
    centroids, _ = lloyd(sample, centroids, metric_typed, rng=rng)
    return centroids
