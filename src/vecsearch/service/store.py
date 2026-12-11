"""Collection store: manages in-memory indexes with persistence."""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

from vecsearch.flat import FlatIndex
from vecsearch.hnsw import HNSWIndex
from vecsearch.persist import load as load_index
from vecsearch.persist import save as save_index

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np


class Collection:
    """A named collection of vectors backed by an index."""

    def __init__(
        self,
        name: str,
        dim: int,
        metric: str,
        index_type: str,
        params: dict[str, Any],
        index: FlatIndex | HNSWIndex | None = None,
    ) -> None:
        self.name = name
        self.dim = dim
        self.metric = metric
        self.index_type = index_type
        self.params = params
        self.lock = threading.Lock()
        self.metadata: dict[str | int, dict[str, Any]] = {}

        if index is not None:
            self.index = index
        elif index_type == "flat":
            self.index = FlatIndex(dim=dim, metric=metric)
        elif index_type == "hnsw":
            self.index = HNSWIndex(dim=dim, metric=metric, **params)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dim": self.dim,
            "metric": self.metric,
            "index": self.index_type,
            "count": len(self.index),
            "params": self.params,
        }


class Store:
    """Manages collections with persistence to disk."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.collections: dict[str, Collection] = {}
        self._load_all()

    def _load_all(self) -> None:
        """Load all persisted collections at startup."""
        for meta_path in self.data_dir.glob("*/collection.json"):
            try:
                meta = json.loads(meta_path.read_text())
                name = meta["name"]
                col_dir = meta_path.parent
                loaded = load_index(col_dir / "index")
                assert isinstance(loaded, FlatIndex | HNSWIndex)
                col = Collection(
                    name=name,
                    dim=meta["dim"],
                    metric=meta["metric"],
                    index_type=meta["index"],
                    params=meta.get("params", {}),
                    index=loaded,
                )
                # Load metadata
                md_path = col_dir / "metadata.json"
                if md_path.exists():
                    col.metadata = json.loads(md_path.read_text())
                self.collections[name] = col
            except Exception:
                pass

    def _save_collection(self, col: Collection) -> None:
        """Persist a collection to disk."""
        col_dir = self.data_dir / col.name
        col_dir.mkdir(parents=True, exist_ok=True)

        meta = {
            "name": col.name,
            "dim": col.dim,
            "metric": col.metric,
            "index": col.index_type,
            "params": col.params,
        }
        (col_dir / "collection.json").write_text(json.dumps(meta, indent=2))

        save_index(col.index, col_dir / "index")

        # Save metadata
        str_metadata = {str(k): v for k, v in col.metadata.items()}
        (col_dir / "metadata.json").write_text(json.dumps(str_metadata))

    def create(
        self, name: str, dim: int, metric: str, index_type: str, params: dict[str, Any]
    ) -> Collection:
        if name in self.collections:
            raise KeyError(f"Collection '{name}' already exists")
        col = Collection(name=name, dim=dim, metric=metric, index_type=index_type, params=params)
        self.collections[name] = col
        self._save_collection(col)
        return col

    def get(self, name: str) -> Collection:
        if name not in self.collections:
            raise KeyError(f"Collection '{name}' not found")
        return self.collections[name]

    def delete(self, name: str) -> None:
        if name not in self.collections:
            raise KeyError(f"Collection '{name}' not found")
        del self.collections[name]
        col_dir = self.data_dir / name
        if col_dir.exists():
            import shutil

            shutil.rmtree(col_dir)

    def list_collections(self) -> list[dict[str, Any]]:
        return [col.info() for col in self.collections.values()]

    def insert(
        self,
        name: str,
        ids: list[str | int],
        vectors: np.ndarray,
        metadatas: list[dict[str, Any]],
    ) -> int:
        col = self.get(name)
        with col.lock:
            col.index.add(ids, vectors)
            for eid, md in zip(ids, metadatas, strict=False):
                col.metadata[eid] = md
            self._save_collection(col)
        return len(ids)

    def query(
        self,
        name: str,
        vector: np.ndarray,
        k: int,
        **search_kwargs: Any,
    ) -> tuple[list[str | int], np.ndarray, list[dict[str, Any]]]:
        col = self.get(name)
        ids, dists = col.index.search(vector, k, **search_kwargs)
        mds = [col.metadata.get(eid, {}) for eid in ids]
        return ids, dists, mds
