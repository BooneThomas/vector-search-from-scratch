"""Exact (flat) search index and ground-truth computation.

Compares the query with every vector. Always correct, slow for large data.
Used as the baseline and to compute ground truth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vecsearch.distance import Metric, compute_distances, sqrt_l2, validate_metric
from vecsearch.index import IdMap, validate_k, validate_query, validate_vectors

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class FlatIndex:
    """Exact nearest-neighbour search by exhaustive comparison."""

    def __init__(self, dim: int, metric: str = "l2") -> None:
        self.dim = dim
        self.metric: Metric = validate_metric(metric)
        self._vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._id_map = IdMap()
        self._deleted: set[int] = set()

    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None:
        """Add vectors with external ids."""
        vectors = validate_vectors(vectors, self.dim, self.metric)
        if len(ids) != len(vectors):
            raise ValueError(f"ids length {len(ids)} != vectors length {len(vectors)}")
        self._id_map.add_batch(ids)
        self._vectors = np.concatenate([self._vectors, vectors], axis=0)

    def search(
        self, query: np.ndarray, k: int, **params: object
    ) -> tuple[list[str | int], np.ndarray]:
        """Search for the k nearest neighbours of a single query."""
        k = validate_k(k, len(self))
        if len(self) == 0:
            return [], np.array([], dtype=np.float32)

        query = validate_query(query, self.dim, self.metric)
        dists = compute_distances(query, self._vectors, self.metric)[0]  # (n_base,)

        if self._deleted:
            dists[list(self._deleted)] = np.inf

        # Stable argsort: ties broken by index (lower first)
        top_idx = np.argsort(dists, kind="stable")[:k]

        result_dists = dists[top_idx]
        if self.metric == "l2":
            result_dists = sqrt_l2(result_dists)

        return self._id_map.to_external(top_idx.tolist()), result_dists

    def search_batch(
        self, queries: np.ndarray, k: int, **params: object
    ) -> tuple[list[list[str | int]], np.ndarray]:
        """Search for the k nearest neighbours of multiple queries."""
        all_ids: list[list[str | int]] = []
        all_dists: list[np.ndarray] = []
        for i in range(len(queries)):
            ids, dists = self.search(queries[i], k, **params)
            all_ids.append(ids)
            all_dists.append(dists)
        return all_ids, np.array(all_dists)

    def delete(self, ids: Sequence[str | int]) -> int:
        """Mark vectors as deleted (tombstone). Returns count of newly deleted."""
        count = 0
        for eid in ids:
            internal = self._id_map.to_internal([eid])
            idx = internal[0]
            if idx not in self._deleted:
                self._deleted.add(idx)
                count += 1
        return count

    def __len__(self) -> int:
        return len(self._id_map) - len(self._deleted)

    @property
    def n_total(self) -> int:
        return len(self._id_map)

    def save(self, path: Path) -> None:
        """Save index to a directory."""
        # Implemented in persist.py
        from vecsearch.persist import save_flat

        save_flat(self, path)

    @classmethod
    def load(cls, path: Path) -> FlatIndex:
        """Load index from a directory."""
        from vecsearch.persist import load_flat

        return load_flat(path)  # type: ignore[return-value]


def compute_ground_truth(
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    chunk_size: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ground truth in chunks to bound memory.

    The chunk size is chosen so that the distance block stays below ~256 MB:
    chunk_size * n_base * 4 bytes < 256 MB.

    Returns (neighbors, distances) arrays of shape (n_queries, k).
    """
    metric_typed = validate_metric(metric)
    n_queries = len(queries)
    n_base = len(base)

    # Adjust chunk size to bound memory: each chunk uses chunk * n_base * 4 bytes
    max_chunk = max(1, (256 * 1024 * 1024) // (n_base * 4))
    chunk_size = min(chunk_size, max_chunk)

    all_neighbors = np.empty((n_queries, k), dtype=np.int32)
    all_distances = np.empty((n_queries, k), dtype=np.float32)

    # Normalise once for angular metric
    if metric_typed == "angular":
        from vecsearch.distance import normalise

        base = normalise(base)
        queries = normalise(queries)

    for start in range(0, n_queries, chunk_size):
        end = min(start + chunk_size, n_queries)
        batch = queries[start:end]
        dists = compute_distances(batch, base, metric_typed)  # (batch, n_base)

        for i in range(end - start):
            row = dists[i]
            top_idx = np.argsort(row, kind="stable")[:k]
            result_dists = row[top_idx]
            if metric_typed == "l2":
                result_dists = sqrt_l2(result_dists)

            all_neighbors[start + i] = top_idx[:k]
            all_distances[start + i] = result_dists[:k]

    return all_neighbors, all_distances
