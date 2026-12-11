"""Tests for persistence: save/load round trip."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex

if TYPE_CHECKING:
    from pathlib import Path


class TestFlatPersist:
    def test_round_trip(self, tmp_path: Path) -> None:
        idx = FlatIndex(dim=4, metric="l2")
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((50, 4)).astype(np.float32)
        idx.add(list(range(50)), vectors)

        query = rng.standard_normal(4).astype(np.float32)
        ids_before, dists_before = idx.search(query, k=5)

        idx.save(tmp_path / "flat_idx")
        loaded = FlatIndex.load(tmp_path / "flat_idx")

        ids_after, dists_after = loaded.search(query, k=5)
        assert ids_before == ids_after
        np.testing.assert_array_equal(dists_before, dists_after)


class TestHNSWPersist:
    def test_round_trip(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((200, 8)).astype(np.float32)

        idx = HNSWIndex(dim=8, metric="l2", M=8, ef_construction=50, seed=42)
        idx.add(list(range(200)), vectors)

        query = rng.standard_normal(8).astype(np.float32)
        ids_before, dists_before = idx.search(query, k=10)

        idx.save(tmp_path / "hnsw_idx")
        loaded = HNSWIndex.load(tmp_path / "hnsw_idx")

        ids_after, dists_after = loaded.search(query, k=10)
        assert ids_before == ids_after
        np.testing.assert_array_equal(dists_before, dists_after)

    def test_round_trip_heuristic(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((100, 8)).astype(np.float32)

        idx = HNSWIndex(
            dim=8, metric="l2", M=8, ef_construction=50, selection="heuristic", seed=42
        )
        idx.add(list(range(100)), vectors)

        query = rng.standard_normal(8).astype(np.float32)
        ids_before, dists_before = idx.search(query, k=5)

        idx.save(tmp_path / "hnsw_heur")
        loaded = HNSWIndex.load(tmp_path / "hnsw_heur")

        ids_after, dists_after = loaded.search(query, k=5)
        assert ids_before == ids_after
        np.testing.assert_array_equal(dists_before, dists_after)
