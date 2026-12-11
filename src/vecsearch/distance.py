"""Distance functions for vector search.

The only place with metric logic. All functions operate on numpy arrays
and are batched for performance (one numpy call per distance block).

Conventions (ADR-004):
- L2: squared Euclidean internally (same ranking); sqrt only on returned distances.
- Angular: vectors are L2-normalised once; distance = 1 - dot.
- Inner product: distance = -dot (smaller is closer).
- Ties are broken by internal index (lower first).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

Metric = Literal["l2", "angular", "ip"]

VALID_METRICS: frozenset[Metric] = frozenset({"l2", "angular", "ip"})


def validate_metric(metric: str) -> Metric:
    """Validate and return a Metric literal."""
    if metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric: {metric!r}. Valid: {sorted(VALID_METRICS)}")
    return metric  # type: ignore[return-value]


def squared_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between row vectors in a and b.

    a: (m, d) or (d,)
    b: (n, d) or (d,)
    Returns: (m, n) or (m,) or (n,) or scalar
    """
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a . b
    a_sq = np.sum(a**2, axis=1, keepdims=True)  # (m, 1)
    b_sq = np.sum(b**2, axis=1, keepdims=True)  # (n, 1)
    result = a_sq + b_sq.T - 2.0 * (a @ b.T)
    return np.maximum(result, 0.0)  # clamp numerical noise


def angular_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angular distance: 1 - dot(a_norm, b_norm).

    Expects already-normalised vectors. If not normalised, call normalise() first.
    """
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return 1.0 - (a @ b.T)


def inner_product_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Inner product distance: -dot(a, b). Smaller is closer."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    return -(a @ b.T)


def normalise(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise vectors. Raises ValueError for zero vectors."""
    vectors = np.atleast_2d(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot normalise zero vector(s) for angular metric")
    return vectors / norms


def compute_distances(queries: np.ndarray, base: np.ndarray, metric: Metric) -> np.ndarray:
    """Compute pairwise distances. Returns shape (n_queries, n_base)."""
    if metric == "l2":
        return squared_l2(queries, base)
    elif metric == "angular":
        return angular_distance(queries, base)
    elif metric == "ip":
        return inner_product_distance(queries, base)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def sqrt_l2(distances: np.ndarray) -> np.ndarray:
    """Apply sqrt to squared L2 distances for external reporting."""
    return np.sqrt(np.maximum(distances, 0.0))
