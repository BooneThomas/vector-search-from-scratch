"""Unit tests for distance functions."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vecsearch.distance import (
    angular_distance,
    inner_product_distance,
    normalise,
    sqrt_l2,
    squared_l2,
)


class TestSquaredL2:
    def test_same_point(self) -> None:
        a = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        d = squared_l2(a, a)
        np.testing.assert_allclose(d, [[0.0]], atol=1e-6)

    def test_known_distance(self) -> None:
        a = np.array([[0.0, 0.0]], dtype=np.float32)
        b = np.array([[3.0, 4.0]], dtype=np.float32)
        d = squared_l2(a, b)
        np.testing.assert_allclose(d, [[25.0]], atol=1e-5)

    def test_batch(self) -> None:
        a = np.array([[0, 0], [1, 0]], dtype=np.float32)
        b = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
        d = squared_l2(a, b)
        assert d.shape == (2, 3)
        np.testing.assert_allclose(d[0], [0, 1, 2], atol=1e-5)
        np.testing.assert_allclose(d[1], [1, 2, 1], atol=1e-5)


class TestAngular:
    def test_same_direction(self) -> None:
        a = normalise(np.array([[1.0, 0.0]], dtype=np.float32))
        d = angular_distance(a, a)
        np.testing.assert_allclose(d, [[0.0]], atol=1e-6)

    def test_orthogonal(self) -> None:
        a = normalise(np.array([[1.0, 0.0]], dtype=np.float32))
        b = normalise(np.array([[0.0, 1.0]], dtype=np.float32))
        d = angular_distance(a, b)
        np.testing.assert_allclose(d, [[1.0]], atol=1e-6)


class TestIP:
    def test_basic(self) -> None:
        a = np.array([[1.0, 2.0]], dtype=np.float32)
        b = np.array([[3.0, 4.0]], dtype=np.float32)
        d = inner_product_distance(a, b)
        np.testing.assert_allclose(d, [[-11.0]], atol=1e-5)


class TestNormalise:
    def test_unit_vector(self) -> None:
        v = normalise(np.array([[3.0, 4.0]], dtype=np.float32))
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-6)

    def test_zero_vector_raises(self) -> None:
        try:
            normalise(np.array([[0.0, 0.0]], dtype=np.float32))
            raise AssertionError("Should have raised")
        except ValueError as e:
            assert "zero" in str(e).lower()


class TestSqrtL2:
    def test_basic(self) -> None:
        d = sqrt_l2(np.array([4.0, 9.0, 0.0]))
        np.testing.assert_allclose(d, [2.0, 3.0, 0.0], atol=1e-6)


class TestHypothesisFlat:
    """Property: flat search returns the same as a full numpy argsort."""

    @given(
        data=st.data(),
    )
    @settings(max_examples=20, deadline=5000)
    def test_flat_equals_argsort(self, data: st.DataObject) -> None:
        from vecsearch.flat import FlatIndex

        dim = data.draw(st.integers(min_value=2, max_value=16))
        n = data.draw(st.integers(min_value=1, max_value=50))
        k = data.draw(st.integers(min_value=1, max_value=n))

        rng = np.random.default_rng(42)
        base = rng.standard_normal((n, dim)).astype(np.float32)
        query = rng.standard_normal(dim).astype(np.float32)

        idx = FlatIndex(dim=dim, metric="l2")
        idx.add(list(range(n)), base)
        ids, _ = idx.search(query, k=k)

        # numpy reference
        dists = np.sum((base - query) ** 2, axis=1)
        expected = np.argsort(dists, kind="stable")[:k].tolist()

        assert ids == expected


class TestRecallAtK:
    def test_perfect_recall(self) -> None:
        from vecsearch.eval import recall_at_k

        returned = [[0, 1, 2], [3, 4, 5]]
        true = np.array([[0, 1, 2, 10], [3, 4, 5, 20]])
        assert recall_at_k(returned, true, k=3) == 1.0

    def test_partial_recall(self) -> None:
        from vecsearch.eval import recall_at_k

        returned = [[0, 1, 99], [3, 4, 99]]
        true = np.array([[0, 1, 2, 10], [3, 4, 5, 20]])
        assert recall_at_k(returned, true, k=3) == 2 / 3

    def test_zero_recall(self) -> None:
        from vecsearch.eval import recall_at_k

        returned = [[97, 98, 99]]
        true = np.array([[0, 1, 2]])
        assert recall_at_k(returned, true, k=3) == 0.0
