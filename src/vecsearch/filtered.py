"""Filtered search — metadata-aware nearest-neighbour queries.

Two strategies:
  pre-filter  — exclude non-matching vectors before distance computation
  post-filter — search the full index with over-fetch, then discard mismatches

For Flat indexes pre-filtering is a boolean mask on the distance matrix.
For HNSW post-filtering over-fetches by multiplying ef by an expansion factor.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from vecsearch.distance import compute_distances, sqrt_l2, validate_metric
from vecsearch.index import validate_query

if TYPE_CHECKING:
    from vecsearch.flat import FlatIndex
    from vecsearch.hnsw import HNSWIndex

FilterFn = Callable[[dict[str, object]], bool]
Strategy = Literal["pre", "post"]


class MetadataStore:
    """Per-vector metadata keyed by external id."""

    def __init__(self) -> None:
        self._meta: dict[str | int, dict[str, object]] = {}

    def set(self, eid: str | int, metadata: dict[str, object]) -> None:
        self._meta[eid] = metadata

    def set_batch(self, ids: Sequence[str | int], metas: Sequence[dict[str, object]]) -> None:
        if len(ids) != len(metas):
            raise ValueError(f"ids length {len(ids)} != metadata length {len(metas)}")
        for eid, m in zip(ids, metas, strict=False):
            self._meta[eid] = m

    def get(self, eid: str | int) -> dict[str, object]:
        return self._meta.get(eid, {})

    def __len__(self) -> int:
        return len(self._meta)

    def __contains__(self, eid: str | int) -> bool:
        return eid in self._meta


def _build_mask(
    id_map_ids: list[str | int],
    store: MetadataStore,
    fn: FilterFn,
) -> np.ndarray:
    """Boolean mask: True for vectors whose metadata passes the filter."""
    return np.array([fn(store.get(eid)) for eid in id_map_ids], dtype=bool)


def flat_filtered_search(
    index: FlatIndex,
    store: MetadataStore,
    query: np.ndarray,
    k: int,
    fn: FilterFn,
    strategy: Strategy = "pre",
) -> tuple[list[str | int], np.ndarray]:
    """Filtered search on a FlatIndex.

    pre  — mask before distance computation (fewer distances, always correct)
    post — compute all distances, filter, take top-k
    """
    n = len(index)
    if n == 0:
        return [], np.array([], dtype=np.float32)

    metric = validate_metric(index.metric)
    query = validate_query(query, index.dim, metric)
    mask = _build_mask(index._id_map.ids, store, fn)

    n_match = int(mask.sum())
    if n_match == 0:
        return [], np.array([], dtype=np.float32)
    k = min(k, n_match)

    if strategy == "pre":
        matching_indices = np.where(mask)[0]
        dists = compute_distances(query, index._vectors[matching_indices], metric)[0]
        order = np.argsort(dists, kind="stable")[:k]
        result_indices = matching_indices[order]
        result_dists = dists[order]
    else:
        dists = compute_distances(query, index._vectors, metric)[0]
        dists[~mask] = np.inf
        order = np.argsort(dists, kind="stable")[:k]
        result_indices = order
        result_dists = dists[order]

    if metric == "l2":
        result_dists = sqrt_l2(result_dists)

    ids = index._id_map.to_external(result_indices.tolist())
    return ids, result_dists


def hnsw_filtered_search(
    index: HNSWIndex,
    store: MetadataStore,
    query: np.ndarray,
    k: int,
    fn: FilterFn,
    strategy: Strategy = "post",
    *,
    ef_search: int | None = None,
    expansion: int = 4,
) -> tuple[list[str | int], np.ndarray]:
    """Filtered search on an HNSWIndex.

    post — over-fetch with ef_search * expansion, then filter results
    pre  — in-graph filtering: skip non-matching nodes during traversal
    """
    n = len(index)
    if n == 0:
        return [], np.array([], dtype=np.float32)

    mask = _build_mask(index._id_map.ids, store, fn)
    n_match = int(mask.sum())
    if n_match == 0:
        return [], np.array([], dtype=np.float32)
    k_clamped = min(k, n_match)

    if strategy == "post":
        ef = ef_search if ef_search is not None else index.ef_search
        ef_expanded = max(ef * expansion, k_clamped * expansion)
        ids, dists = index.search(query, min(ef_expanded, n), ef_search=ef_expanded)
        filtered_ids: list[str | int] = []
        filtered_dists: list[float] = []
        for eid, d in zip(ids, dists, strict=False):
            if fn(store.get(eid)):
                filtered_ids.append(eid)
                filtered_dists.append(float(d))
                if len(filtered_ids) >= k_clamped:
                    break
        return filtered_ids, np.array(filtered_dists, dtype=np.float32)
    else:
        return _hnsw_prefilter_search(index, store, query, k_clamped, fn, mask, ef_search)


def _hnsw_prefilter_search(
    index: HNSWIndex,
    store: MetadataStore,
    query: np.ndarray,
    k: int,
    fn: FilterFn,
    mask: np.ndarray,
    ef_search: int | None,
) -> tuple[list[str | int], np.ndarray]:
    """In-graph pre-filtering: traverse the HNSW graph but only collect matching nodes."""
    import heapq

    metric = validate_metric(index.metric)
    query = validate_query(query, index.dim, metric)
    q = query[0]

    ef = ef_search if ef_search is not None else index.ef_search
    ef = max(ef, k)

    ep = index.entry_point
    if ep < 0:
        return [], np.array([], dtype=np.float32)

    # Greedy descent on upper layers (same as normal search)
    for lc in range(index.max_level, 0, -1):
        results = index._search_layer(q, [ep], ef=1, layer=lc)
        if results:
            ep = results[0][1]

    # Modified beam search on layer 0: expand all nodes but only collect matching ones
    visited: set[int] = {ep}
    d_ep = index._distance(ep, q)

    candidates: list[tuple[float, int]] = [(d_ep, ep)]
    # results collects only matching nodes
    results_matched: list[tuple[float, int]] = []
    if mask[ep]:
        results_matched.append((d_ep, ep))

    max_candidates = ef * 4  # expand more since we filter
    expanded_count = 0

    while candidates and expanded_count < max_candidates:
        c_dist, c_node = heapq.heappop(candidates)

        if len(results_matched) >= ef and c_dist > results_matched[-1][0]:
            break

        neighbours = index.links[c_node][0]
        unvisited = [n for n in neighbours if n not in visited]
        visited.update(unvisited)

        if not unvisited:
            continue

        n_dists = index._distances_batch(unvisited, q)
        expanded_count += 1

        for n_node, n_dist in zip(unvisited, n_dists, strict=False):
            n_dist_f = float(n_dist)
            heapq.heappush(candidates, (n_dist_f, n_node))

            if mask[n_node]:
                results_matched.append((n_dist_f, n_node))

    results_matched.sort(key=lambda x: (x[0], x[1]))
    top_k = results_matched[:k]

    ids = index._id_map.to_external([node for _, node in top_k])
    dists = np.array([d for d, _ in top_k], dtype=np.float32)
    if metric == "l2":
        dists = sqrt_l2(dists)

    return ids, dists
