"""IVF-Flat index: inverted file with flat (exact) scanning per list.

k-means splits the space into nlist clusters (Voronoi cells). At query time,
only the nprobe nearest clusters are scanned, trading recall for speed.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from vecsearch.distance import Metric, compute_distances, sqrt_l2, validate_metric
from vecsearch.index import IdMap, validate_k, validate_query, validate_vectors
from vecsearch.kmeans import train_kmeans

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class IVFIndex:
    """IVF-Flat index with k-means clustering."""

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        nlist: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.metric: Metric = validate_metric(metric)
        self.nlist = nlist  # set during train if None
        self.seed = seed

        self._id_map = IdMap()
        self._vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._trained = False
        self._centroids: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._inverted_lists: list[list[int]] = []

    def train(self, vectors: np.ndarray) -> None:
        """Train k-means on a set of vectors to find cluster centroids."""
        vectors = validate_vectors(vectors, self.dim, self.metric)

        if self.nlist is None:
            self.nlist = round(4 * math.sqrt(len(vectors)))

        self._centroids = train_kmeans(vectors, self.nlist, self.metric, self.seed)
        self._inverted_lists = [[] for _ in range(self.nlist)]
        self._trained = True

    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None:
        """Add vectors to the index. train() must be called first."""
        if not self._trained:
            raise RuntimeError("Call train() before add()")

        vectors = validate_vectors(vectors, self.dim, self.metric)
        if len(ids) != len(vectors):
            raise ValueError(f"ids length {len(ids)} != vectors length {len(vectors)}")

        internal_indices = self._id_map.add_batch(ids)
        self._vectors = np.concatenate([self._vectors, vectors], axis=0)

        # Assign each vector to nearest centroid
        dists = compute_distances(vectors, self._centroids, self.metric)
        assignments = dists.argmin(axis=1)

        for vec_idx, cluster_id in zip(internal_indices, assignments, strict=True):
            self._inverted_lists[cluster_id].append(vec_idx)

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        nprobe: int = 1,
        **params: object,
    ) -> tuple[list[str | int], np.ndarray]:
        """Search the nprobe nearest clusters for the k nearest neighbours."""
        k = validate_k(k, len(self))
        if len(self) == 0:
            return [], np.array([], dtype=np.float32)
        if not self._trained:
            raise RuntimeError("Call train() before search()")

        query = validate_query(query, self.dim, self.metric)
        q = query[0]

        # Find nprobe nearest centroids
        centroid_dists = compute_distances(q.reshape(1, -1), self._centroids, self.metric)[0]
        nearest_clusters = np.argsort(centroid_dists, kind="stable")[:nprobe]

        # Gather candidates from selected clusters
        candidates: list[int] = []
        for cluster_id in nearest_clusters:
            candidates.extend(self._inverted_lists[cluster_id])

        if not candidates:
            return [], np.array([], dtype=np.float32)

        # Compute distances to all candidates
        candidate_arr = np.array(candidates, dtype=np.int64)
        cand_vectors = self._vectors[candidate_arr]
        cand_dists = compute_distances(q.reshape(1, -1), cand_vectors, self.metric)[0]

        # Top-k with stable sort for deterministic tie-breaking
        actual_k = min(k, len(candidates))
        top_indices = np.argsort(cand_dists, kind="stable")[:actual_k]

        result_internal = candidate_arr[top_indices].tolist()
        result_dists = cand_dists[top_indices]
        if self.metric == "l2":
            result_dists = sqrt_l2(result_dists)

        ids = self._id_map.to_external(result_internal)
        return ids, result_dists

    def search_batch(
        self,
        queries: np.ndarray,
        k: int,
        *,
        nprobe: int = 1,
        **params: object,
    ) -> tuple[list[list[str | int]], np.ndarray]:
        """Batch search."""
        all_ids: list[list[str | int]] = []
        all_dists: list[np.ndarray] = []
        for i in range(len(queries)):
            r_ids, r_dists = self.search(queries[i], k, nprobe=nprobe)
            all_ids.append(r_ids)
            all_dists.append(r_dists)
        # Pad to uniform length for numpy array
        max_len = max(len(d) for d in all_dists) if all_dists else 0
        padded = np.full((len(queries), max_len), np.inf, dtype=np.float32)
        for i, d in enumerate(all_dists):
            padded[i, : len(d)] = d
        return all_ids, padded

    def __len__(self) -> int:
        return len(self._id_map)

    def save(self, path: Path) -> None:
        """Save to directory."""
        from vecsearch.persist import save_ivf

        save_ivf(self, path)

    @classmethod
    def load(cls, path: Path) -> IVFIndex:
        """Load from directory."""
        from vecsearch.persist import load_ivf

        return load_ivf(path)  # type: ignore[return-value]
