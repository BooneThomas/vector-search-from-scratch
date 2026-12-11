"""Fixture tests for k-means and IVF-Flat."""

from __future__ import annotations

import numpy as np
import pytest

from vecsearch.eval import recall_at_k
from vecsearch.flat import FlatIndex
from vecsearch.ivf import IVFIndex
from vecsearch.kmeans import kmeans_plus_plus_init, lloyd


class TestKMeans:
    def test_recover_3_clusters(self) -> None:
        """k-means should recover 3 well-separated 2-D clusters exactly."""
        rng = np.random.default_rng(42)
        c1 = rng.standard_normal((50, 2)).astype(np.float32) + np.array([0, 0])
        c2 = rng.standard_normal((50, 2)).astype(np.float32) + np.array([20, 0])
        c3 = rng.standard_normal((50, 2)).astype(np.float32) + np.array([0, 20])
        data = np.concatenate([c1, c2, c3]).astype(np.float32)

        init = kmeans_plus_plus_init(data, 3, rng, "l2")
        centroids, assignments = lloyd(data, init, "l2")

        # Each cluster should have exactly 50 members
        for c in range(3):
            assert (assignments == c).sum() == 50, f"Cluster {c}: {(assignments == c).sum()}"

    def test_deterministic(self) -> None:
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        data = np.random.default_rng(0).standard_normal((100, 4)).astype(np.float32)

        c1 = kmeans_plus_plus_init(data, 5, rng1, "l2")
        c2 = kmeans_plus_plus_init(data, 5, rng2, "l2")
        np.testing.assert_array_equal(c1, c2)


class TestIVF:
    def test_full_nprobe_equals_flat(self) -> None:
        """With nprobe = nlist, IVF should return the same result as flat search."""
        rng = np.random.default_rng(42)
        base = rng.standard_normal((200, 8)).astype(np.float32)
        query = rng.standard_normal(8).astype(np.float32)

        flat = FlatIndex(dim=8, metric="l2")
        flat.add(list(range(200)), base)
        flat_ids, _ = flat.search(query, k=10)

        nlist = 10
        ivf = IVFIndex(dim=8, metric="l2", nlist=nlist, seed=42)
        ivf.train(base)
        ivf.add(list(range(200)), base)
        ivf_ids, _ = ivf.search(query, k=10, nprobe=nlist)

        assert set(ivf_ids) == set(flat_ids)

    def test_recall_increases_with_nprobe(self) -> None:
        """Recall should rise (non-strictly) with nprobe."""
        rng = np.random.default_rng(42)
        base = rng.standard_normal((500, 16)).astype(np.float32)
        queries = rng.standard_normal((50, 16)).astype(np.float32)

        flat = FlatIndex(dim=16, metric="l2")
        flat.add(list(range(500)), base)
        gt_ids, _ = flat.search_batch(queries, k=10)
        gt = np.array(gt_ids)

        nlist = 20
        ivf = IVFIndex(dim=16, metric="l2", nlist=nlist, seed=42)
        ivf.train(base)
        ivf.add(list(range(500)), base)

        prev_recall = 0.0
        for nprobe in [1, 2, 4, 8, 16, 20]:
            ids, _ = ivf.search_batch(queries, k=10, nprobe=nprobe)
            r = recall_at_k(ids, gt, k=10)
            assert (
                r >= prev_recall - 0.001
            ), f"Recall dropped at nprobe={nprobe}: {r:.4f} < {prev_recall:.4f}"
            prev_recall = r

    def test_add_before_train_raises(self) -> None:
        ivf = IVFIndex(dim=4, metric="l2", nlist=5)
        with pytest.raises(RuntimeError, match="train"):
            ivf.add([0], np.array([[1, 2, 3, 4]], dtype=np.float32))

    def test_persistence_round_trip(self, tmp_path: object) -> None:
        from pathlib import Path

        tmp = Path(str(tmp_path))
        rng = np.random.default_rng(42)
        base = rng.standard_normal((100, 8)).astype(np.float32)
        query = rng.standard_normal(8).astype(np.float32)

        ivf = IVFIndex(dim=8, metric="l2", nlist=5, seed=42)
        ivf.train(base)
        ivf.add(list(range(100)), base)
        ids_before, dists_before = ivf.search(query, k=5, nprobe=5)

        ivf.save(tmp / "ivf_idx")
        loaded = IVFIndex.load(tmp / "ivf_idx")
        ids_after, dists_after = loaded.search(query, k=5, nprobe=5)

        assert ids_before == ids_after
        np.testing.assert_array_equal(dists_before, dists_after)
