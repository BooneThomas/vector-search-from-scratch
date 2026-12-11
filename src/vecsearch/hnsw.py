"""HNSW index — Hierarchical Navigable Small World graph.

Implements algorithms 1–5 from Malkov & Yashunin (arXiv:1603.09320).

Parameters:
  M       — max connections per node per layer (default 16; layer 0 uses M0 = 2*M)
  ef_construction — beam width during insert (default 100)
  ef_search       — beam width during query (default 50, per query)
  selection       — "simple" or "heuristic" neighbour selection rule
  seed            — for deterministic level assignment
  mL = 1 / ln(M) — controls the level distribution
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np

from vecsearch.distance import Metric, compute_distances, sqrt_l2, validate_metric
from vecsearch.index import IdMap, validate_k, validate_query, validate_vectors

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


# Type alias for the trace callback
TraceCallback = Callable[[dict[str, object]], None] | None


class HNSWIndex:
    """Hierarchical Navigable Small World index.

    Data structures (ADR-005):
      levels[i]      — the top layer for node i
      links[i][l]    — list of neighbour indices for node i on layer l
      entry_point    — the index of the entry-point node
      max_level      — the highest layer in the graph
    """

    def __init__(
        self,
        dim: int,
        metric: str = "l2",
        M: int = 16,
        ef_construction: int = 100,
        ef_search: int = 50,
        selection: Literal["simple", "heuristic"] = "simple",
        seed: int = 42,
    ) -> None:
        self.dim = dim
        self.metric: Metric = validate_metric(metric)
        self.M = M
        self.M0 = 2 * M  # max connections on layer 0
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.selection = selection
        self.seed = seed
        self.mL = 1.0 / math.log(M)

        self._rng = np.random.default_rng(seed)
        self._id_map = IdMap()
        self._vectors: np.ndarray = np.empty((0, dim), dtype=np.float32)

        # Graph structure
        self.levels: list[int] = []  # top layer per node
        self.links: list[list[list[int]]] = []  # links[node][layer] = [neighbours]
        self.entry_point: int = -1
        self.max_level: int = -1
        self._deleted: set[int] = set()  # tombstoned internal indices

    def _draw_level(self) -> int:
        """Algorithm 1, step 1: random level l = floor(-ln(U) * mL)."""
        u = self._rng.uniform(0.0, 1.0)
        # Clamp u away from 0 to avoid log(0)
        u = max(u, 1e-10)
        return int(-math.log(u) * self.mL)

    def _distance(self, a_idx: int, b: np.ndarray) -> float:
        """Distance between stored vector at a_idx and vector b."""
        return float(
            compute_distances(self._vectors[a_idx : a_idx + 1], b.reshape(1, -1), self.metric)[
                0, 0
            ]
        )

    def _distances_batch(self, indices: list[int], q: np.ndarray) -> np.ndarray:
        """Batched distances from q to multiple stored vectors."""
        if not indices:
            return np.array([], dtype=np.float32)
        return compute_distances(q.reshape(1, -1), self._vectors[indices], self.metric)[0]

    def _search_layer(
        self,
        q: np.ndarray,
        entry_points: list[int],
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """Algorithm 2: search on a single layer.

        Returns up to ef nearest nodes as (distance, node_index) pairs,
        sorted by distance ascending.
        """
        # Initialize visited set, candidate min-heap, result max-heap
        visited: set[int] = set(entry_points)

        # Compute initial distances in one batch
        init_dists = self._distances_batch(entry_points, q)

        # candidates: min-heap (dist, node)
        candidates: list[tuple[float, int]] = []
        # results: max-heap (neg_dist, node) — we negate because heapq is a min-heap
        results: list[tuple[float, int]] = []

        for ep, d in zip(entry_points, init_dists, strict=False):
            heapq.heappush(candidates, (float(d), ep))
            heapq.heappush(results, (-float(d), ep))

        while candidates:
            # Pop closest candidate
            c_dist, c_node = heapq.heappop(candidates)

            # Farthest result distance
            f_dist = -results[0][0]
            if c_dist > f_dist and len(results) >= ef:
                break

            # Get unvisited neighbours
            neighbours = self.links[c_node][layer]
            unvisited = [n for n in neighbours if n not in visited]
            visited.update(unvisited)

            if not unvisited:
                continue

            # Batched distance computation (main performance rule, ADR-005)
            n_dists = self._distances_batch(unvisited, q)

            for n_node, n_dist in zip(unvisited, n_dists, strict=False):
                f_dist = -results[0][0]
                n_dist_f = float(n_dist)

                if n_dist_f < f_dist or len(results) < ef:
                    heapq.heappush(candidates, (n_dist_f, n_node))
                    heapq.heappush(results, (-n_dist_f, n_node))
                    if len(results) > ef:
                        heapq.heappop(results)

        # Convert results to sorted list (ascending distance)
        result_list = [(-neg_d, node) for neg_d, node in results]
        result_list.sort(key=lambda x: (x[0], x[1]))  # ties by index
        return result_list

    def _select_simple(
        self, q: np.ndarray, candidates: list[tuple[float, int]], m: int
    ) -> list[int]:
        """Algorithm 3: select the M closest candidates."""
        candidates.sort(key=lambda x: (x[0], x[1]))
        return [node for _, node in candidates[:m]]

    def _select_heuristic(
        self, q: np.ndarray, candidates: list[tuple[float, int]], m: int
    ) -> list[int]:
        """Algorithm 4: heuristic neighbour selection.

        Walk candidates from closest to farthest; keep candidate e only if it
        is closer to q than to every already-kept neighbour.
        """
        candidates.sort(key=lambda x: (x[0], x[1]))
        result: list[int] = []
        for d_q, node in candidates:
            if len(result) >= m:
                break
            # Check if node is closer to q than to any already-selected neighbour
            if result:
                d_to_kept = self._distances_batch(result, self._vectors[node])
                if np.any(d_to_kept <= d_q):
                    continue
            result.append(node)
        return result

    def _select_neighbours(
        self, q: np.ndarray, candidates: list[tuple[float, int]], m: int
    ) -> list[int]:
        """Select neighbours using the configured rule."""
        if self.selection == "heuristic":
            return self._select_heuristic(q, candidates, m)
        return self._select_simple(q, candidates, m)

    def _m_for_layer(self, layer: int) -> int:
        """Max connections: M0 on layer 0, M on higher layers."""
        return self.M0 if layer == 0 else self.M

    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None:
        """Insert vectors one by one (Algorithm 1)."""
        vectors = validate_vectors(vectors, self.dim, self.metric)
        if len(ids) != len(vectors):
            raise ValueError(f"ids length {len(ids)} != vectors length {len(vectors)}")

        for i, eid in enumerate(ids):
            self._insert_one(eid, vectors[i])

    def _insert_one(self, eid: str | int, vector: np.ndarray) -> None:
        """Algorithm 1: INSERT a single vector."""
        idx = self._id_map.add(eid)

        # Grow vectors array
        if idx == 0:
            self._vectors = vector.reshape(1, -1)
        else:
            self._vectors = np.concatenate([self._vectors, vector.reshape(1, -1)], axis=0)

        # Draw random level
        level = self._draw_level()
        self.levels.append(level)
        self.links.append([[] for _ in range(level + 1)])

        q = vector

        # First node: becomes the entry point
        if self.entry_point < 0:
            self.entry_point = idx
            self.max_level = level
            return

        ep = self.entry_point

        # Phase 1: greedy descent from top to level+1
        for lc in range(self.max_level, level, -1):
            results = self._search_layer(q, [ep], ef=1, layer=lc)
            if results:
                ep = results[0][1]

        # Phase 2: insert on layers min(level, max_level) down to 0
        entry_points = [ep]
        for lc in range(min(level, self.max_level), -1, -1):
            W = self._search_layer(q, entry_points, self.ef_construction, layer=lc)
            m = self._m_for_layer(lc)

            neighbours = self._select_neighbours(q, list(W), m)

            # Add bidirectional links
            self.links[idx][lc] = neighbours
            for n_node in neighbours:
                self.links[n_node][lc].append(idx)
                # Shrink if over capacity
                if len(self.links[n_node][lc]) > m:
                    n_candidates = [
                        (self._distance(nb, self._vectors[n_node]), nb)
                        for nb in self.links[n_node][lc]
                    ]
                    self.links[n_node][lc] = self._select_neighbours(
                        self._vectors[n_node], n_candidates, m
                    )

            entry_points = [node for _, node in W[:1]] if W else entry_points

        # Update entry point if new node has a higher level
        if level > self.max_level:
            self.entry_point = idx
            self.max_level = level

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        ef_search: int | None = None,
        trace: TraceCallback = None,
        **params: object,
    ) -> tuple[list[str | int], np.ndarray]:
        """Algorithm 5: K-NN search.

        Greedy descent from the top layer, then beam search on layer 0.
        """
        k = validate_k(k, len(self))
        if len(self) == 0:
            return [], np.array([], dtype=np.float32)

        ef = ef_search if ef_search is not None else self.ef_search
        ef = max(ef, k)

        query = validate_query(query, self.dim, self.metric)
        q = query[0]

        ep = self.entry_point

        # Phase 1: greedy descent from top layer to layer 1
        for lc in range(self.max_level, 0, -1):
            results = self._search_layer(q, [ep], ef=1, layer=lc)
            if results:
                if trace is not None:
                    trace(
                        {
                            "type": "greedy",
                            "layer": lc,
                            "visited": [node for _, node in results],
                            "best": results[0][1],
                        }
                    )
                ep = results[0][1]

        # Phase 2: beam search on layer 0
        results = self._search_layer(q, [ep], ef=ef, layer=0)

        if trace is not None:
            trace(
                {
                    "type": "beam",
                    "layer": 0,
                    "expanded": [node for _, node in results],
                    "top_k": [node for _, node in results[:k]],
                }
            )

        # Return the k closest, excluding tombstoned nodes
        live = [(d, node) for d, node in results if node not in self._deleted]
        top_k = live[:k]
        ids = self._id_map.to_external([node for _, node in top_k])
        dists = np.array([d for d, _ in top_k], dtype=np.float32)
        if self.metric == "l2":
            dists = sqrt_l2(dists)

        return ids, dists

    def search_batch(
        self,
        queries: np.ndarray,
        k: int,
        *,
        ef_search: int | None = None,
        **params: object,
    ) -> tuple[list[list[str | int]], np.ndarray]:
        """Batch search: calls search() per query."""
        all_ids: list[list[str | int]] = []
        all_dists: list[np.ndarray] = []
        for i in range(len(queries)):
            r_ids, r_dists = self.search(queries[i], k, ef_search=ef_search)
            all_ids.append(r_ids)
            all_dists.append(r_dists)
        return all_ids, np.array(all_dists)

    def delete(self, ids: Sequence[str | int]) -> int:
        """Mark vectors as deleted (tombstone). Returns count of newly deleted."""
        count = 0
        for eid in ids:
            internal = self._id_map.to_internal([eid])
            idx = internal[0]
            if idx not in self._deleted:
                self._deleted.add(idx)
                count += 1
        return count

    @property
    def n_deleted(self) -> int:
        return len(self._deleted)

    def __len__(self) -> int:
        return len(self._id_map) - len(self._deleted)

    @property
    def n_total(self) -> int:
        return len(self._id_map)

    def save(self, path: Path) -> None:
        """Save to directory (implemented in persist.py)."""
        from vecsearch.persist import save_hnsw

        save_hnsw(self, path)

    @classmethod
    def load(cls, path: Path) -> HNSWIndex:
        """Load from directory (implemented in persist.py)."""
        from vecsearch.persist import load_hnsw

        return load_hnsw(path)  # type: ignore[return-value]
