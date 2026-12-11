"""HNSW fixture tests with hand-made and seeded data.

12-point 2-D fixture for testing correctness of search results.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex


def _make_12_points() -> np.ndarray:
    """12 points in 2-D, spread out to have clear nearest neighbours."""
    return np.array(
        [
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
            [5, 5],
            [6, 5],
            [5, 6],
            [6, 6],
            [10, 0],
            [11, 0],
            [10, 1],
            [11, 1],
        ],
        dtype=np.float32,
    )


class TestHNSWFixture:
    """Search on the 12-point fixture should return hand-computed neighbours."""

    def test_search_cluster_1(self) -> None:
        """Query near (0.5, 0.5) should find points 0,1,2,3."""
        idx = HNSWIndex(dim=2, metric="l2", M=4, ef_construction=50, ef_search=50, seed=42)
        points = _make_12_points()
        idx.add(list(range(12)), points)

        ids, dists = idx.search(np.array([0.5, 0.5], dtype=np.float32), k=4)
        assert set(ids) == {0, 1, 2, 3}

    def test_search_cluster_2(self) -> None:
        """Query near (5.5, 5.5) should find points 4,5,6,7."""
        idx = HNSWIndex(dim=2, metric="l2", M=4, ef_construction=50, ef_search=50, seed=42)
        points = _make_12_points()
        idx.add(list(range(12)), points)

        ids, dists = idx.search(np.array([5.5, 5.5], dtype=np.float32), k=4)
        assert set(ids) == {4, 5, 6, 7}


class TestHeuristicDropsRedundant:
    """Hand-made 2-D case where heuristic provably drops a redundant neighbour.

    Setup: query q=(0,0), candidates c1=(1,0), c2=(1.1,0), c3=(0,5).
    c1 and c2 are almost in the same direction from q; c3 is far away in a
    different direction. With M=2 and simple selection, we'd keep c1 and c2
    (the two closest). With heuristic selection, c2 is closer to c1 (d=0.1)
    than to q (d=1.1), so the heuristic drops c2 and instead keeps c3,
    which provides diversity (a connection in a different direction).

    Expected: heuristic keeps {c1, c3}, simple keeps {c1, c2}.
    """

    def test_heuristic_drops_cluster_mate(self) -> None:
        idx = HNSWIndex(
            dim=2, metric="l2", M=2, ef_construction=50, selection="heuristic", seed=42
        )
        q = np.array([0.0, 0.0], dtype=np.float32)
        candidates = [
            (1.0, 0),  # c1 at (1, 0)
            (1.21, 1),  # c2 at (1.1, 0) — d(q,c2) = 1.1^2 = 1.21
            (25.0, 2),  # c3 at (0, 5) — d(q,c3) = 25
        ]
        idx._vectors = np.array([[1, 0], [1.1, 0], [0, 5]], dtype=np.float32)
        result = idx._select_heuristic(q, candidates, m=2)
        assert 0 in result, "c1 should always be kept (closest)"
        assert 2 in result, "c3 should be kept for diversity"
        assert 1 not in result, "c2 should be dropped (redundant with c1)"

    def test_simple_keeps_closest(self) -> None:
        idx = HNSWIndex(dim=2, metric="l2", M=2, ef_construction=50, selection="simple", seed=42)
        q = np.array([0.0, 0.0], dtype=np.float32)
        candidates = [
            (1.0, 0),  # c1
            (1.21, 1),  # c2
            (25.0, 2),  # c3
        ]
        result = idx._select_simple(q, candidates, m=2)
        assert result == [0, 1], "Simple selection keeps the 2 closest"


class TestHNSWInvariants:
    """Structural invariants after building a graph."""

    def test_degree_limits(self) -> None:
        """No node has more than M connections on upper layers or M0 on layer 0."""
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((2000, 32)).astype(np.float32)
        idx = HNSWIndex(dim=32, metric="l2", M=16, ef_construction=100, seed=42)
        idx.add(list(range(2000)), vectors)

        for node in range(len(idx)):
            for layer in range(len(idx.links[node])):
                m = idx.M0 if layer == 0 else idx.M
                assert (
                    len(idx.links[node][layer]) <= m
                ), f"Node {node} layer {layer}: {len(idx.links[node][layer])} > {m}"

    def test_no_self_links(self) -> None:
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((500, 16)).astype(np.float32)
        idx = HNSWIndex(dim=16, metric="l2", M=8, ef_construction=50, seed=42)
        idx.add(list(range(500)), vectors)

        for node in range(len(idx)):
            for layer in range(len(idx.links[node])):
                assert (
                    node not in idx.links[node][layer]
                ), f"Self-link at node {node} layer {layer}"

    def test_no_duplicate_links(self) -> None:
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((500, 16)).astype(np.float32)
        idx = HNSWIndex(dim=16, metric="l2", M=8, ef_construction=50, seed=42)
        idx.add(list(range(500)), vectors)

        for node in range(len(idx)):
            for layer in range(len(idx.links[node])):
                neighbours = idx.links[node][layer]
                assert len(neighbours) == len(
                    set(neighbours)
                ), f"Duplicate links at node {node} layer {layer}"

    def test_entry_point_on_top_layer(self) -> None:
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((500, 16)).astype(np.float32)
        idx = HNSWIndex(dim=16, metric="l2", M=8, ef_construction=50, seed=42)
        idx.add(list(range(500)), vectors)

        ep = idx.entry_point
        assert idx.levels[ep] == idx.max_level


class TestHNSWDeterminism:
    def test_same_seed_same_graph(self) -> None:
        rng = np.random.default_rng(0)
        vectors = rng.standard_normal((200, 8)).astype(np.float32)

        idx1 = HNSWIndex(dim=8, metric="l2", M=8, ef_construction=50, seed=42)
        idx1.add(list(range(200)), vectors)

        idx2 = HNSWIndex(dim=8, metric="l2", M=8, ef_construction=50, seed=42)
        idx2.add(list(range(200)), vectors)

        for node in range(200):
            assert idx1.levels[node] == idx2.levels[node]
            for layer in range(len(idx1.links[node])):
                assert idx1.links[node][layer] == idx2.links[node][layer]


class TestHNSWLevelDistribution:
    def test_level_distribution(self) -> None:
        """Share of nodes with level >= 1 should be within ±0.02 of 1/M."""
        M = 16
        idx = HNSWIndex(dim=4, metric="l2", M=M, ef_construction=10, seed=42)
        rng = np.random.default_rng(42)
        n = 20000
        vectors = rng.standard_normal((n, 4)).astype(np.float32)
        idx.add(list(range(n)), vectors)

        expected_fraction = 1.0 / M
        actual_fraction = sum(1 for lev in idx.levels if lev >= 1) / n
        assert (
            abs(actual_fraction - expected_fraction) < 0.02
        ), f"Expected ~{expected_fraction:.4f}, got {actual_fraction:.4f}"


class TestHNSWRecall:
    def test_acceptance_threshold(self) -> None:
        """recall@10 >= 0.95 on 2000 seeded random 32-d vectors."""
        rng = np.random.default_rng(42)
        base = rng.standard_normal((2000, 32)).astype(np.float32)
        queries = rng.standard_normal((100, 32)).astype(np.float32)

        # Build flat for ground truth
        flat = FlatIndex(dim=32, metric="l2")
        flat.add(list(range(2000)), base)
        gt_ids_list, _ = flat.search_batch(queries, k=10)
        gt_ids = np.array(gt_ids_list)

        # Build HNSW
        hnsw = HNSWIndex(dim=32, metric="l2", M=16, ef_construction=100, ef_search=200, seed=42)
        hnsw.add(list(range(2000)), base)
        hnsw_ids_list, _ = hnsw.search_batch(queries, k=10)

        from vecsearch.eval import recall_at_k

        recall = recall_at_k(hnsw_ids_list, gt_ids, k=10)
        assert recall >= 0.95, f"recall@10 = {recall:.4f}, expected >= 0.95"


class TestHNSWExactness:
    """Property: for ef_search >= n, HNSW returns exactly the flat result."""

    @given(data=st.data())
    @settings(max_examples=10, deadline=10000)
    def test_exact_at_full_ef(self, data: st.DataObject) -> None:
        n = data.draw(st.integers(min_value=5, max_value=100))
        dim = data.draw(st.integers(min_value=2, max_value=8))
        k = data.draw(st.integers(min_value=1, max_value=min(n, 10)))

        rng = np.random.default_rng(42)
        base = rng.standard_normal((n, dim)).astype(np.float32)
        query = rng.standard_normal(dim).astype(np.float32)

        flat = FlatIndex(dim=dim, metric="l2")
        flat.add(list(range(n)), base)
        flat_ids, _ = flat.search(query, k=k)

        hnsw = HNSWIndex(
            dim=dim, metric="l2", M=min(16, n - 1), ef_construction=n, ef_search=n, seed=42
        )
        hnsw.add(list(range(n)), base)
        hnsw_ids, _ = hnsw.search(query, k=k, ef_search=n)

        assert set(hnsw_ids) == set(flat_ids), f"HNSW {hnsw_ids} != Flat {flat_ids}"
