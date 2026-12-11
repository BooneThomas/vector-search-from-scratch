"""Fixture tests for Product Quantisation index."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from vecsearch.pq import PQIndex

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def pq_setup() -> tuple[PQIndex, np.ndarray, np.ndarray]:
    """500 vectors in 32-D, 8 sub-vectors, 32 centroids."""
    rng = np.random.default_rng(42)
    n, dim = 500, 32
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    queries = rng.standard_normal((20, dim)).astype(np.float32)

    idx = PQIndex(dim=dim, metric="l2", n_subvectors=8, n_centroids=32, seed=42)
    idx.train(vectors)
    idx.add(list(range(n)), vectors)

    return idx, vectors, queries


class TestPQBasics:
    def test_encode_shape(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        idx, _, _ = pq_setup
        assert idx.codes.shape == (500, 8)
        assert idx.codes.dtype == np.uint8

    def test_search_returns_k(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        idx, _, queries = pq_setup
        ids, dists = idx.search(queries[0], k=5)
        assert len(ids) == 5
        assert len(dists) == 5

    def test_distances_sorted(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        idx, _, queries = pq_setup
        _, dists = idx.search(queries[0], k=10)
        assert all(dists[i] <= dists[i + 1] for i in range(len(dists) - 1))

    def test_search_batch(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        idx, _, queries = pq_setup
        all_ids, all_dists = idx.search_batch(queries[:5], k=3)
        assert len(all_ids) == 5
        assert all_dists.shape == (5, 3)

    def test_add_before_train_raises(self) -> None:
        idx = PQIndex(dim=16, metric="l2", n_subvectors=4, n_centroids=8)
        with pytest.raises(RuntimeError, match="train"):
            idx.add([0], np.zeros((1, 16), dtype=np.float32))

    def test_dim_not_divisible(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            PQIndex(dim=10, metric="l2", n_subvectors=3)


class TestPQRecall:
    def test_recall_vs_flat(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        """PQ recall@10 against flat ground truth should be non-trivial."""
        from vecsearch.flat import FlatIndex

        idx, vectors, queries = pq_setup
        flat = FlatIndex(dim=idx.dim, metric="l2")
        flat.add(list(range(len(vectors))), vectors)

        total_recall = 0.0
        k = 10
        for i in range(len(queries)):
            gt_ids, _ = flat.search(queries[i], k)
            pq_ids, _ = idx.search(queries[i], k)
            gt_set = set(gt_ids)
            pq_set = set(pq_ids)
            total_recall += len(gt_set & pq_set) / k

        avg_recall = total_recall / len(queries)
        assert avg_recall >= 0.3  # PQ is lossy; 32 centroids per subspace is small


class TestPQMemory:
    def test_compression_ratio(self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray]) -> None:
        idx, vectors, _ = pq_setup
        raw_bytes = vectors.nbytes
        pq_bytes = idx.memory_bytes()
        ratio = raw_bytes / pq_bytes
        assert ratio > 1.0  # must actually compress


class TestPQPersist:
    def test_round_trip(
        self, pq_setup: tuple[PQIndex, np.ndarray, np.ndarray], tmp_path: Path
    ) -> None:
        idx, _, queries = pq_setup
        save_path = tmp_path / "pq_index"

        idx.save(save_path)
        loaded = PQIndex.load(save_path)

        assert len(loaded) == len(idx)
        ids_orig, dists_orig = idx.search(queries[0], k=5)
        ids_loaded, dists_loaded = loaded.search(queries[0], k=5)
        assert ids_orig == ids_loaded
        np.testing.assert_allclose(dists_orig, dists_loaded, atol=1e-5)
