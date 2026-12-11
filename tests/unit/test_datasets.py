"""Tests for the datasets module (subset rule, checksum, synthetic)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

from vecsearch.datasets import (
    DatasetArrays,
    sha256_file,
    subset,
    synthetic_clustered,
)


class TestSubsetRule:
    """The subset rule takes the first N rows, deterministically."""

    def test_subset_base(self) -> None:
        data = DatasetArrays(
            train=np.arange(100, dtype=np.float32).reshape(25, 4),
            test=np.arange(20, dtype=np.float32).reshape(5, 4),
            neighbors=np.zeros((5, 10), dtype=np.int32),
            distances=np.zeros((5, 10), dtype=np.float32),
        )
        sub = subset(data, n_base=10)
        assert sub["train"].shape == (10, 4)
        # Ground truth is invalidated when base is subsetted
        assert sub["neighbors"].shape[1] == 0

    def test_subset_queries(self) -> None:
        data = DatasetArrays(
            train=np.arange(100, dtype=np.float32).reshape(25, 4),
            test=np.arange(20, dtype=np.float32).reshape(5, 4),
            neighbors=np.zeros((5, 10), dtype=np.int32),
            distances=np.zeros((5, 10), dtype=np.float32),
        )
        sub = subset(data, n_queries=3)
        assert sub["test"].shape == (3, 4)
        assert sub["neighbors"].shape[0] == 3

    def test_subset_preserves_first_n(self) -> None:
        """First N rows, not random rows."""
        train = np.arange(40, dtype=np.float32).reshape(10, 4)
        data = DatasetArrays(
            train=train,
            test=np.zeros((2, 4), dtype=np.float32),
            neighbors=np.zeros((2, 5), dtype=np.int32),
            distances=np.zeros((2, 5), dtype=np.float32),
        )
        sub = subset(data, n_base=3)
        np.testing.assert_array_equal(sub["train"], train[:3])

    def test_full_base_keeps_ground_truth(self) -> None:
        neighbors = np.arange(50, dtype=np.int32).reshape(5, 10)
        data = DatasetArrays(
            train=np.zeros((25, 4), dtype=np.float32),
            test=np.zeros((5, 4), dtype=np.float32),
            neighbors=neighbors,
            distances=np.zeros((5, 10), dtype=np.float32),
        )
        sub = subset(data, n_base=25, n_queries=3)
        assert sub["neighbors"].shape == (3, 10)
        np.testing.assert_array_equal(sub["neighbors"], neighbors[:3])


class TestChecksum:
    def test_sha256_file(self, tmp_path: Path) -> None:
        p = tmp_path / "test.bin"
        p.write_bytes(b"hello world")
        digest = sha256_file(p)
        assert len(digest) == 64
        assert digest == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"


class TestSyntheticClustered:
    def test_shape(self) -> None:
        base, queries = synthetic_clustered(500, 16, clusters=5, seed=0, n_queries=50)
        assert base.shape == (500, 16)
        assert queries.shape == (50, 16)
        assert base.dtype == np.float32

    def test_deterministic(self) -> None:
        b1, q1 = synthetic_clustered(100, 8, seed=42)
        b2, q2 = synthetic_clustered(100, 8, seed=42)
        np.testing.assert_array_equal(b1, b2)
        np.testing.assert_array_equal(q1, q2)

    def test_different_seeds_differ(self) -> None:
        b1, _ = synthetic_clustered(100, 8, seed=0)
        b2, _ = synthetic_clustered(100, 8, seed=1)
        assert not np.array_equal(b1, b2)
