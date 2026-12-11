"""Fixture tests for filtered search on Flat and HNSW indexes."""

from __future__ import annotations

import numpy as np
import pytest

from vecsearch.filtered import (
    MetadataStore,
    flat_filtered_search,
    hnsw_filtered_search,
)
from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


def _cat_eq(val: int) -> object:
    def _fn(m: dict[str, object]) -> bool:
        return m.get("category") == val

    return _fn


def _always_true(m: dict[str, object]) -> bool:
    return True


@pytest.fixture()
def flat_setup() -> tuple[FlatIndex, MetadataStore, np.ndarray]:
    """100 vectors in 8-D with category metadata (0=even, 1=odd)."""
    rng = np.random.default_rng(42)
    n, dim = 100, 8
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    ids = list(range(n))
    meta = [{"category": i % 2} for i in range(n)]

    idx = FlatIndex(dim=dim, metric="l2")
    idx.add(ids, vectors)

    store = MetadataStore()
    store.set_batch(ids, meta)

    query = rng.standard_normal(dim).astype(np.float32)
    return idx, store, query


@pytest.fixture()
def hnsw_setup() -> tuple[HNSWIndex, MetadataStore, np.ndarray]:
    """200 vectors in 8-D with category metadata."""
    rng = np.random.default_rng(99)
    n, dim = 200, 8
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    ids = list(range(n))
    meta = [{"category": i % 3} for i in range(n)]

    idx = HNSWIndex(dim=dim, metric="l2", M=8, ef_construction=50, ef_search=30)
    idx.add(ids, vectors)

    store = MetadataStore()
    store.set_batch(ids, meta)

    query = rng.standard_normal(dim).astype(np.float32)
    return idx, store, query


class TestMetadataStore:
    def test_set_and_get(self) -> None:
        store = MetadataStore()
        store.set("a", {"color": "red"})
        assert store.get("a") == {"color": "red"}
        assert store.get("missing") == {}

    def test_set_batch(self) -> None:
        store = MetadataStore()
        store.set_batch(["a", "b"], [{"x": 1}, {"x": 2}])
        assert len(store) == 2

    def test_set_batch_mismatch(self) -> None:
        store = MetadataStore()
        with pytest.raises(ValueError, match="length"):
            store.set_batch(["a"], [{"x": 1}, {"x": 2}])


class TestFlatFiltered:
    def test_pre_filter_returns_only_matching(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(0)
        ids, dists = flat_filtered_search(idx, store, query, k=5, fn=fn, strategy="pre")
        assert len(ids) == 5
        for eid in ids:
            assert int(eid) % 2 == 0

    def test_post_filter_returns_only_matching(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(1)
        ids, dists = flat_filtered_search(idx, store, query, k=5, fn=fn, strategy="post")
        assert len(ids) == 5
        for eid in ids:
            assert int(eid) % 2 == 1

    def test_pre_and_post_agree(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(0)
        ids_pre, d_pre = flat_filtered_search(idx, store, query, k=10, fn=fn, strategy="pre")
        ids_post, d_post = flat_filtered_search(idx, store, query, k=10, fn=fn, strategy="post")
        assert ids_pre == ids_post
        np.testing.assert_allclose(d_pre, d_post, atol=1e-5)

    def test_no_match_returns_empty(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(999)
        ids, dists = flat_filtered_search(idx, store, query, k=5, fn=fn, strategy="pre")
        assert ids == []

    def test_k_larger_than_matches(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(0)
        ids, dists = flat_filtered_search(idx, store, query, k=100, fn=fn, strategy="pre")
        assert len(ids) == 50  # exactly half match

    def test_distances_sorted(
        self, flat_setup: tuple[FlatIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = flat_setup
        fn = _cat_eq(0)
        _, dists = flat_filtered_search(idx, store, query, k=10, fn=fn, strategy="pre")
        assert all(dists[i] <= dists[i + 1] for i in range(len(dists) - 1))


class TestHNSWFiltered:
    def test_post_filter_returns_only_matching(
        self, hnsw_setup: tuple[HNSWIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = hnsw_setup
        fn = _cat_eq(0)
        ids, dists = hnsw_filtered_search(idx, store, query, k=5, fn=fn, strategy="post")
        assert len(ids) == 5
        for eid in ids:
            assert int(eid) % 3 == 0

    def test_pre_filter_returns_only_matching(
        self, hnsw_setup: tuple[HNSWIndex, MetadataStore, np.ndarray]
    ) -> None:
        idx, store, query = hnsw_setup
        fn = _cat_eq(1)
        ids, dists = hnsw_filtered_search(idx, store, query, k=5, fn=fn, strategy="pre")
        assert len(ids) == 5
        for eid in ids:
            assert int(eid) % 3 == 1

    def test_post_filter_recall_vs_exact(
        self, hnsw_setup: tuple[HNSWIndex, MetadataStore, np.ndarray]
    ) -> None:
        """Post-filtered HNSW should have reasonable recall vs flat ground truth."""
        idx, store, query = hnsw_setup
        fn = _cat_eq(0)

        # Ground truth from flat
        flat = FlatIndex(dim=idx.dim, metric="l2")
        flat.add(list(range(len(idx))), idx._vectors.copy())
        gt_ids, _ = flat_filtered_search(flat, store, query, k=10, fn=fn, strategy="pre")
        gt_set = set(gt_ids)

        # HNSW post-filter
        hnsw_ids, _ = hnsw_filtered_search(
            idx, store, query, k=10, fn=fn, strategy="post", expansion=8
        )
        hnsw_set = set(hnsw_ids)

        recall = len(gt_set & hnsw_set) / len(gt_set)
        assert recall >= 0.5  # generous threshold for small data

    def test_empty_index(self) -> None:
        idx = HNSWIndex(dim=4, metric="l2")
        store = MetadataStore()
        fn = _always_true
        ids, dists = hnsw_filtered_search(idx, store, np.zeros(4, dtype=np.float32), k=5, fn=fn)
        assert ids == []
