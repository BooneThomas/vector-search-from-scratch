"""Common Index protocol, id mapping, and shared validation.

Every index type implements the Index protocol. This module provides:
- The Protocol definition (for type checking)
- An IdMap for external-id <-> internal-index mapping
- Shared validation functions
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from vecsearch.distance import Metric, normalise

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@runtime_checkable
class Index(Protocol):
    """Protocol that all index types must satisfy."""

    metric: Metric
    dim: int

    def add(self, ids: Sequence[str | int], vectors: np.ndarray) -> None: ...

    def search(
        self, query: np.ndarray, k: int, **params: object
    ) -> tuple[list[str | int], np.ndarray]: ...

    def search_batch(
        self, queries: np.ndarray, k: int, **params: object
    ) -> tuple[list[list[str | int]], np.ndarray]: ...

    def __len__(self) -> int: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> Index: ...


class IdMap:
    """Bidirectional mapping between external ids (str/int) and internal indices."""

    def __init__(self) -> None:
        self._id_to_idx: dict[str | int, int] = {}
        self._idx_to_id: list[str | int] = []

    def add(self, external_id: str | int) -> int:
        """Add an external id and return the internal index."""
        if external_id in self._id_to_idx:
            raise ValueError(f"Duplicate id: {external_id}")
        idx = len(self._idx_to_id)
        self._id_to_idx[external_id] = idx
        self._idx_to_id.append(external_id)
        return idx

    def add_batch(self, ids: Sequence[str | int]) -> list[int]:
        """Add a batch of external ids. Raises on duplicates within batch or against existing."""
        seen: set[str | int] = set()
        for eid in ids:
            if eid in seen:
                raise ValueError(f"Duplicate id within batch: {eid}")
            if eid in self._id_to_idx:
                raise ValueError(f"Duplicate id: {eid}")
            seen.add(eid)
        return [self.add(eid) for eid in ids]

    def to_external(self, indices: list[int] | np.ndarray) -> list[str | int]:
        """Convert internal indices to external ids."""
        return [self._idx_to_id[i] for i in indices]

    def to_internal(self, ids: Sequence[str | int]) -> list[int]:
        """Convert external ids to internal indices."""
        return [self._id_to_idx[eid] for eid in ids]

    @property
    def ids(self) -> list[str | int]:
        return list(self._idx_to_id)

    def __len__(self) -> int:
        return len(self._idx_to_id)


def validate_vectors(
    vectors: np.ndarray,
    dim: int,
    metric: Metric,
) -> np.ndarray:
    """Validate and prepare vectors for indexing.

    - Must be 2-D float32 with the correct dimension.
    - All values must be finite.
    - For angular metric, normalises the vectors and rejects zero vectors.
    """
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.ndim != 2:
        raise ValueError(f"Vectors must be 2-D, got {vectors.ndim}-D")
    if vectors.shape[1] != dim:
        raise ValueError(f"Expected dimension {dim}, got {vectors.shape[1]}")

    vectors = vectors.astype(np.float32, copy=False)

    if not np.all(np.isfinite(vectors)):
        raise ValueError("Vectors contain NaN or infinite values")

    if metric == "angular":
        vectors = normalise(vectors)

    return vectors


def validate_query(query: np.ndarray, dim: int, metric: Metric) -> np.ndarray:
    """Validate a single query vector. Returns (1, dim) float32 array."""
    if query.ndim == 1:
        query = query.reshape(1, -1)
    return validate_vectors(query, dim, metric)


def validate_k(k: int, n: int) -> int:
    """Validate k and clamp to index size."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return min(k, n)
