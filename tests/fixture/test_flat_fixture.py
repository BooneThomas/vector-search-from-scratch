"""Fixture tests: 6 points in 2-D with hand-computed neighbours for every metric.

Points (float32):
  0: (0, 0)
  1: (1, 0)
  2: (0, 1)
  3: (1, 1)
  4: (2, 0)
  5: (0, 2)

L2 distances from query (0.5, 0.5):
  to 0: sqrt(0.5)  = 0.707
  to 1: sqrt(0.5)  = 0.707
  to 2: sqrt(0.5)  = 0.707
  to 3: sqrt(0.5)  = 0.707
  to 4: sqrt(2.5)  = 1.581
  to 5: sqrt(2.5)  = 1.581

Top-3 by L2: {0, 1, 2, 3} all tied at distance 0.707; tie-breaking by index → [0, 1, 2].
"""

from __future__ import annotations

import numpy as np

from vecsearch.flat import FlatIndex


def _make_points() -> np.ndarray:
    return np.array(
        [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [0, 2]],
        dtype=np.float32,
    )


class TestFlatL2:
    def test_top3_with_ties(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        points = _make_points()
        idx.add(list(range(6)), points)
        query = np.array([0.5, 0.5], dtype=np.float32)
        ids, dists = idx.search(query, k=3)
        # Tie-breaking by index: 0, 1, 2 (all at distance sqrt(0.5))
        assert ids == [0, 1, 2]
        np.testing.assert_allclose(dists, [0.7071068] * 3, atol=1e-5)

    def test_top1(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        idx.add([10, 20], np.array([[0, 0], [3, 4]], dtype=np.float32))
        ids, dists = idx.search(np.array([0.1, 0.0], dtype=np.float32), k=1)
        assert ids == [10]
        np.testing.assert_allclose(dists, [0.1], atol=1e-5)

    def test_k_larger_than_index(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        idx.add([0, 1], np.array([[0, 0], [1, 1]], dtype=np.float32))
        ids, dists = idx.search(np.array([0.0, 0.0], dtype=np.float32), k=10)
        assert len(ids) == 2
        assert ids == [0, 1]


class TestFlatAngular:
    """Angular distance on the 6-point fixture.

    Vectors are normalised first. Zero vector (point 0) cannot be used.
    Points for angular: 1:(1,0) 2:(0,1) 3:(1,1) 4:(2,0) 5:(0,2)

    Query: (1, 1) normalised = (0.707, 0.707).
    angular distance to normalised(1,0) = 1 - 0.707 = 0.293
    angular distance to normalised(0,1) = 1 - 0.707 = 0.293
    angular distance to normalised(1,1) = 1 - 1.0 = 0.0
    angular distance to normalised(2,0) = 1 - 0.707 = 0.293
    angular distance to normalised(0,2) = 1 - 0.707 = 0.293

    Top-1: id 3 at distance 0.0.
    """

    def test_angular_top1(self) -> None:
        idx = FlatIndex(dim=2, metric="angular")
        points = np.array([[1, 0], [0, 1], [1, 1], [2, 0], [0, 2]], dtype=np.float32)
        idx.add(list(range(5)), points)
        query = np.array([1.0, 1.0], dtype=np.float32)
        ids, dists = idx.search(query, k=1)
        assert ids == [2]
        np.testing.assert_allclose(dists[0], 0.0, atol=1e-5)


class TestFlatIP:
    """Inner product distance: -dot(a, b)."""

    def test_ip_basic(self) -> None:
        idx = FlatIndex(dim=2, metric="ip")
        idx.add([0, 1, 2], np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32))
        # query (1, 1): dot with (1,0)=1, (0,1)=1, (1,1)=2
        # ip_dist: -1, -1, -2. Closest = id 2 at -2.
        ids, dists = idx.search(np.array([1.0, 1.0], dtype=np.float32), k=1)
        assert ids == [2]
        np.testing.assert_allclose(dists[0], -2.0, atol=1e-5)


class TestFlatValidation:
    def test_wrong_dimension(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        try:
            idx.add([0], np.array([[1, 2, 3]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "dimension" in str(e).lower()

    def test_nan_vector(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        try:
            idx.add([0], np.array([[1, float("nan")]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "NaN" in str(e) or "finite" in str(e).lower()

    def test_zero_vector_angular(self) -> None:
        idx = FlatIndex(dim=2, metric="angular")
        try:
            idx.add([0], np.array([[0.0, 0.0]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "zero" in str(e).lower()

    def test_duplicate_ids(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        idx.add([0], np.array([[1, 2]], dtype=np.float32))
        try:
            idx.add([0], np.array([[3, 4]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "Duplicate" in str(e)

    def test_duplicate_ids_within_batch(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        try:
            idx.add([0, 0], np.array([[1, 2], [3, 4]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "Duplicate" in str(e)

    def test_invalid_k(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        idx.add([0], np.array([[1, 2]], dtype=np.float32))
        try:
            idx.search(np.array([1, 2], dtype=np.float32), k=0)
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "k" in str(e).lower()

    def test_empty_index_search(self) -> None:
        idx = FlatIndex(dim=2, metric="l2")
        ids, dists = idx.search(np.array([1, 2], dtype=np.float32), k=5)
        assert ids == []
        assert len(dists) == 0
