"""Fixture tests for tombstone deletes on Flat and HNSW indexes."""

from __future__ import annotations

import numpy as np
import pytest

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


@pytest.fixture()
def flat_with_data() -> tuple[FlatIndex, np.ndarray]:
    rng = np.random.default_rng(42)
    n, dim = 100, 8
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    idx = FlatIndex(dim=dim, metric="l2")
    idx.add(list(range(n)), vectors)
    return idx, vectors


@pytest.fixture()
def hnsw_with_data() -> tuple[HNSWIndex, np.ndarray]:
    rng = np.random.default_rng(42)
    n, dim = 200, 8
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    idx = HNSWIndex(dim=dim, metric="l2", M=8, ef_construction=50, ef_search=30)
    idx.add(list(range(n)), vectors)
    return idx, vectors


class TestFlatDeletes:
    def test_delete_reduces_len(self, flat_with_data: tuple[FlatIndex, np.ndarray]) -> None:
        idx, _ = flat_with_data
        assert len(idx) == 100
        idx.delete([0, 1, 2])
        assert len(idx) == 97
        assert idx.n_total == 100

    def test_deleted_not_in_results(self, flat_with_data: tuple[FlatIndex, np.ndarray]) -> None:
        idx, vectors = flat_with_data
        deleted_ids = [0, 1, 2, 3, 4]
        idx.delete(deleted_ids)
        query = vectors[0]
        ids, _ = idx.search(query, k=10)
        for eid in ids:
            assert eid not in deleted_ids

    def test_delete_idempotent(self, flat_with_data: tuple[FlatIndex, np.ndarray]) -> None:
        idx, _ = flat_with_data
        assert idx.delete([0]) == 1
        assert idx.delete([0]) == 0
        assert len(idx) == 99

    def test_delete_all(self, flat_with_data: tuple[FlatIndex, np.ndarray]) -> None:
        idx, _ = flat_with_data
        idx.delete(list(range(100)))
        assert len(idx) == 0
        ids, dists = idx.search(np.zeros(8, dtype=np.float32), k=5)
        assert ids == []


class TestHNSWDeletes:
    def test_delete_reduces_len(self, hnsw_with_data: tuple[HNSWIndex, np.ndarray]) -> None:
        idx, _ = hnsw_with_data
        assert len(idx) == 200
        idx.delete([0, 1, 2])
        assert len(idx) == 197
        assert idx.n_total == 200
        assert idx.n_deleted == 3

    def test_deleted_not_in_results(self, hnsw_with_data: tuple[HNSWIndex, np.ndarray]) -> None:
        idx, vectors = hnsw_with_data
        deleted_ids = list(range(50))
        idx.delete(deleted_ids)
        query = vectors[0]
        ids, _ = idx.search(query, k=10, ef_search=100)
        for eid in ids:
            assert eid not in deleted_ids

    def test_graph_connectivity_preserved(
        self, hnsw_with_data: tuple[HNSWIndex, np.ndarray]
    ) -> None:
        """After deleting 25% of nodes, graph links still exist for deleted nodes."""
        idx, _ = hnsw_with_data
        deleted_ids = list(range(50))
        idx.delete(deleted_ids)
        for internal_idx in range(50):
            assert len(idx.links[internal_idx][0]) > 0

    def test_recall_after_deletes(self, hnsw_with_data: tuple[HNSWIndex, np.ndarray]) -> None:
        """Recall should remain reasonable after deleting 25% of vectors."""
        idx, vectors = hnsw_with_data
        rng = np.random.default_rng(99)

        live_ids = list(range(50, 200))
        deleted_ids = list(range(50))
        idx.delete(deleted_ids)

        flat = FlatIndex(dim=idx.dim, metric="l2")
        flat.add(live_ids, vectors[50:])

        queries = rng.standard_normal((50, 8)).astype(np.float32)
        total_recall = 0.0
        k = 10
        for i in range(len(queries)):
            gt_ids, _ = flat.search(queries[i], k)
            hnsw_ids, _ = idx.search(queries[i], k, ef_search=50)
            gt_set = set(gt_ids)
            hnsw_set = set(hnsw_ids)
            total_recall += len(gt_set & hnsw_set) / k

        avg_recall = total_recall / len(queries)
        assert avg_recall >= 0.7
