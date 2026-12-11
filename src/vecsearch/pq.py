"""Product Quantisation (PQ) for vector compression.

Splits D-dimensional vectors into M sub-vectors of D/M dimensions each.
Each sub-vector is quantised to the nearest of K centroids (default 256).
A vector is then represented as M bytes instead of D*4 bytes.

Search uses Asymmetric Distance Computation (ADC): the query is NOT
quantised, but distances to each centroid are precomputed in a lookup table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vecsearch.distance import Metric, validate_metric
from vecsearch.index import IdMap, validate_k, validate_query, validate_vectors
from vecsearch.kmeans import kmeans_plus_plus_init, lloyd

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class PQIndex:
    """Product Quantisation index with ADC search."""

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        n_subvectors: int = 8,
        n_centroids: int = 256,
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.metric: Metric = validate_metric(metric)
        self.n_subvectors = n_subvectors
        self.n_centroids = n_centroids
        self.seed = seed

        if dim % n_subvectors != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_subvectors ({n_subvectors})")
        self.sub_dim = dim // n_subvectors

        self._id_map = IdMap()
        self._trained = False
        self.codebooks: np.ndarray = np.empty(
            (n_subvectors, n_centroids, self.sub_dim), dtype=np.float32
        )
        self.codes: np.ndarray = np.empty((0, n_subvectors), dtype=np.uint8)

    def train(self, vectors: np.ndarray, n_iter: int = 20) -> None:
        """Train the codebooks using k-means on sub-vector slices."""
        vectors = validate_vectors(vectors, self.dim, self.metric)
        rng = np.random.default_rng(self.seed)

        for m in range(self.n_subvectors):
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub = vectors[:, start:end].copy()

            sub_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
            init = kmeans_plus_plus_init(sub, self.n_centroids, sub_rng, "l2")
            centroids, _ = lloyd(sub, init, "l2", max_iter=n_iter, rng=sub_rng)
            self.codebooks[m] = centroids

        self._trained = True

    def _encode(self, vectors: np.ndarray) -> np.ndarray:
        """Encode vectors to PQ codes (n, n_subvectors) uint8."""
        n = len(vectors)
        codes = np.empty((n, self.n_subvectors), dtype=np.uint8)
        for m in range(self.n_subvectors):
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub = vectors[:, start:end]
            dists = _sub_distances(sub, self.codebooks[m], self.metric)
            codes[:, m] = np.argmin(dists, axis=1).astype(np.uint8)
        return codes

    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None:
        """Add vectors (encodes them to PQ codes)."""
        if not self._trained:
            raise RuntimeError("Must call train() before add()")

        vectors = validate_vectors(vectors, self.dim, self.metric)
        if len(ids) != len(vectors):
            raise ValueError(f"ids length {len(ids)} != vectors length {len(vectors)}")
        self._id_map.add_batch(ids)
        new_codes = self._encode(vectors)
        if len(self.codes) == 0:
            self.codes = new_codes
        else:
            self.codes = np.concatenate([self.codes, new_codes], axis=0)

    def search(
        self, query: np.ndarray, k: int, **params: object
    ) -> tuple[list[str | int], np.ndarray]:
        """ADC search: precompute distance tables, then scan codes."""
        k = validate_k(k, len(self))
        if len(self) == 0:
            return [], np.array([], dtype=np.float32)

        query = validate_query(query, self.dim, self.metric)
        q = query[0]

        dist_tables = self._build_distance_tables(q)
        approx_dists = self._adc_distances(dist_tables)

        top_idx = np.argsort(approx_dists, kind="stable")[:k]
        result_dists = approx_dists[top_idx]

        if self.metric == "l2":
            result_dists = np.sqrt(result_dists)

        return self._id_map.to_external(top_idx.tolist()), result_dists

    def search_batch(
        self, queries: np.ndarray, k: int, **params: object
    ) -> tuple[list[list[str | int]], np.ndarray]:
        all_ids: list[list[str | int]] = []
        all_dists: list[np.ndarray] = []
        for i in range(len(queries)):
            ids, dists = self.search(queries[i], k, **params)
            all_ids.append(ids)
            all_dists.append(dists)
        return all_ids, np.array(all_dists)

    def _build_distance_tables(self, q: np.ndarray) -> np.ndarray:
        """Build (n_subvectors, n_centroids) distance lookup tables."""
        tables = np.empty((self.n_subvectors, self.n_centroids), dtype=np.float32)
        for m in range(self.n_subvectors):
            start = m * self.sub_dim
            end = start + self.sub_dim
            sub_q = q[start:end]
            tables[m] = _sub_distances(sub_q.reshape(1, -1), self.codebooks[m], self.metric)[0]
        return tables

    def _adc_distances(self, dist_tables: np.ndarray) -> np.ndarray:
        """Sum precomputed distances across sub-vectors for all stored codes."""
        n = len(self.codes)
        dists = np.zeros(n, dtype=np.float32)
        for m in range(self.n_subvectors):
            dists += dist_tables[m, self.codes[:, m]]
        return dists

    def memory_bytes(self) -> int:
        """Estimated memory for codes + codebooks."""
        code_bytes = self.codes.nbytes
        codebook_bytes = self.codebooks.nbytes
        return code_bytes + codebook_bytes

    def __len__(self) -> int:
        return len(self._id_map)

    def save(self, path: Path) -> None:
        from vecsearch.persist import save_pq

        save_pq(self, path)

    @classmethod
    def load(cls, path: Path) -> PQIndex:
        from vecsearch.persist import load_pq

        return load_pq(path)  # type: ignore[return-value]


def _sub_distances(a: np.ndarray, b: np.ndarray, metric: Metric) -> np.ndarray:
    """Squared distances between rows of a and rows of b."""
    if metric == "l2":
        diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
        return np.sum(diff**2, axis=2)
    elif metric == "angular":
        dots = a @ b.T
        return 1.0 - dots
    else:
        return -(a @ b.T)
