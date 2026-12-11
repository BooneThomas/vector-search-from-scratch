"""Save and load indexes to/from disk.

Format (ADR-009): one directory per index containing:
  - meta.json: format version, index type, metric, dim, parameters, id list
  - arrays.npz: vectors and graph/cluster data

HNSW links are packed into CSR format per layer for compact storage.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

FORMAT_VERSION = 1


def save_flat(index: object, path: Path) -> None:
    """Save a FlatIndex to a directory."""
    from vecsearch.flat import FlatIndex

    assert isinstance(index, FlatIndex)
    path.mkdir(parents=True, exist_ok=True)

    meta = {
        "format_version": FORMAT_VERSION,
        "index_type": "flat",
        "metric": index.metric,
        "dim": index.dim,
        "ids": index._id_map.ids,
        "count": len(index),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    np.savez(path / "arrays.npz", vectors=index._vectors)


def load_flat(path: Path) -> object:
    """Load a FlatIndex from a directory."""
    from vecsearch.flat import FlatIndex

    meta = json.loads((path / "meta.json").read_text())
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format version {meta['format_version']}, expected {FORMAT_VERSION}"
        )
    if meta["index_type"] != "flat":
        raise ValueError(f"Expected flat index, got {meta['index_type']}")

    arrays = np.load(path / "arrays.npz")
    idx = FlatIndex(dim=meta["dim"], metric=meta["metric"])
    idx._vectors = arrays["vectors"]
    for eid in meta["ids"]:
        idx._id_map.add(eid)
    return idx


def save_hnsw(index: object, path: Path) -> None:
    """Save an HNSWIndex to a directory.

    Links are packed into CSR format per layer: for each layer, store
    offsets (n_nodes + 1) and targets (sum of degrees).
    """
    from vecsearch.hnsw import HNSWIndex

    assert isinstance(index, HNSWIndex)
    path.mkdir(parents=True, exist_ok=True)

    meta = {
        "format_version": FORMAT_VERSION,
        "index_type": "hnsw",
        "metric": index.metric,
        "dim": index.dim,
        "M": index.M,
        "ef_construction": index.ef_construction,
        "ef_search": index.ef_search,
        "selection": index.selection,
        "seed": index.seed,
        "ids": index._id_map.ids,
        "count": len(index),
        "entry_point": index.entry_point,
        "max_level": index.max_level,
        "levels": index.levels,
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))

    # Pack links as CSR per layer
    arrays: dict[str, np.ndarray] = {"vectors": index._vectors}

    n_nodes = len(index)
    for layer in range(index.max_level + 1):
        offsets = [0]
        targets = []
        for node in range(n_nodes):
            neighbours = index.links[node][layer] if layer < len(index.links[node]) else []
            targets.extend(neighbours)
            offsets.append(len(targets))
        arrays[f"layer_{layer}_offsets"] = np.array(offsets, dtype=np.int32)
        arrays[f"layer_{layer}_targets"] = np.array(targets, dtype=np.int32)

    np.savez(path / "arrays.npz", **arrays)


def load_hnsw(path: Path) -> object:
    """Load an HNSWIndex from a directory."""
    from vecsearch.hnsw import HNSWIndex

    meta = json.loads((path / "meta.json").read_text())
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format version {meta['format_version']}, expected {FORMAT_VERSION}"
        )
    if meta["index_type"] != "hnsw":
        raise ValueError(f"Expected hnsw index, got {meta['index_type']}")

    arrays = np.load(path / "arrays.npz")

    idx = HNSWIndex(
        dim=meta["dim"],
        metric=meta["metric"],
        M=meta["M"],
        ef_construction=meta["ef_construction"],
        ef_search=meta["ef_search"],
        selection=meta["selection"],
        seed=meta["seed"],
    )
    idx._vectors = arrays["vectors"]
    idx.entry_point = meta["entry_point"]
    idx.max_level = meta["max_level"]
    idx.levels = meta["levels"]

    for eid in meta["ids"]:
        idx._id_map.add(eid)

    # Unpack CSR links
    n_nodes = meta["count"]
    idx.links = []
    for node in range(n_nodes):
        node_level = idx.levels[node]
        node_links: list[list[int]] = []
        for layer in range(node_level + 1):
            offsets = arrays[f"layer_{layer}_offsets"]
            targets = arrays[f"layer_{layer}_targets"]
            start = offsets[node]
            end = offsets[node + 1]
            node_links.append(targets[start:end].tolist())
        idx.links.append(node_links)

    return idx


def save_ivf(index: object, path: Path) -> None:
    """Save an IVFIndex to a directory."""
    from vecsearch.ivf import IVFIndex

    assert isinstance(index, IVFIndex)
    path.mkdir(parents=True, exist_ok=True)

    meta = {
        "format_version": FORMAT_VERSION,
        "index_type": "ivf",
        "metric": index.metric,
        "dim": index.dim,
        "nlist": index.nlist,
        "seed": index.seed,
        "ids": index._id_map.ids,
        "count": len(index),
        "trained": index._trained,
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))

    arrays: dict[str, np.ndarray] = {
        "vectors": index._vectors,
    }
    if index._trained:
        arrays["centroids"] = index._centroids
        # Store inverted lists as offsets + members
        offsets = [0]
        members: list[int] = []
        for lst in index._inverted_lists:
            members.extend(lst)
            offsets.append(len(members))
        arrays["list_offsets"] = np.array(offsets, dtype=np.int32)
        arrays["list_members"] = np.array(members, dtype=np.int32)

    np.savez(path / "arrays.npz", **arrays)


def load_ivf(path: Path) -> object:
    """Load an IVFIndex from a directory."""
    from vecsearch.ivf import IVFIndex

    meta = json.loads((path / "meta.json").read_text())
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format version {meta['format_version']}, expected {FORMAT_VERSION}"
        )
    if meta["index_type"] != "ivf":
        raise ValueError(f"Expected ivf index, got {meta['index_type']}")

    arrays = np.load(path / "arrays.npz")

    idx = IVFIndex(
        dim=meta["dim"],
        metric=meta["metric"],
        nlist=meta["nlist"],
        seed=meta["seed"],
    )
    idx._vectors = arrays["vectors"]
    idx._trained = meta["trained"]

    for eid in meta["ids"]:
        idx._id_map.add(eid)

    if idx._trained:
        idx._centroids = arrays["centroids"]
        offsets = arrays["list_offsets"]
        members = arrays["list_members"]
        idx._inverted_lists = []
        for i in range(meta["nlist"]):
            start = offsets[i]
            end = offsets[i + 1]
            idx._inverted_lists.append(members[start:end].tolist())

    return idx


def save_pq(index: object, path: Path) -> None:
    """Save a PQIndex to a directory."""
    from vecsearch.pq import PQIndex

    assert isinstance(index, PQIndex)
    path.mkdir(parents=True, exist_ok=True)

    meta = {
        "format_version": FORMAT_VERSION,
        "index_type": "pq",
        "metric": index.metric,
        "dim": index.dim,
        "n_subvectors": index.n_subvectors,
        "n_centroids": index.n_centroids,
        "seed": index.seed,
        "ids": index._id_map.ids,
        "count": len(index),
        "trained": index._trained,
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    np.savez(
        path / "arrays.npz",
        codebooks=index.codebooks,
        codes=index.codes,
    )


def load_pq(path: Path) -> object:
    """Load a PQIndex from a directory."""
    from vecsearch.pq import PQIndex

    meta = json.loads((path / "meta.json").read_text())
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format version {meta['format_version']}, expected {FORMAT_VERSION}"
        )
    if meta["index_type"] != "pq":
        raise ValueError(f"Expected pq index, got {meta['index_type']}")

    arrays = np.load(path / "arrays.npz")

    idx = PQIndex(
        dim=meta["dim"],
        metric=meta["metric"],
        n_subvectors=meta["n_subvectors"],
        n_centroids=meta["n_centroids"],
        seed=meta["seed"],
    )
    idx.codebooks = arrays["codebooks"]
    idx.codes = arrays["codes"]
    idx._trained = meta["trained"]

    for eid in meta["ids"]:
        idx._id_map.add(eid)

    return idx


def save(index: object, path: Path) -> None:
    """Save any supported index type to a directory."""
    from vecsearch.flat import FlatIndex
    from vecsearch.hnsw import HNSWIndex
    from vecsearch.ivf import IVFIndex
    from vecsearch.pq import PQIndex

    if isinstance(index, FlatIndex):
        save_flat(index, path)
    elif isinstance(index, HNSWIndex):
        save_hnsw(index, path)
    elif isinstance(index, IVFIndex):
        save_ivf(index, path)
    elif isinstance(index, PQIndex):
        save_pq(index, path)
    else:
        raise TypeError(f"Cannot save index of type {type(index).__name__}")


def load(path: Path) -> object:
    """Load any supported index type from a directory."""
    from pathlib import Path as _Path

    meta_path = _Path(path) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta.json in {path}")

    meta = json.loads(meta_path.read_text())
    index_type = meta.get("index_type", "flat")

    if index_type == "flat":
        return load_flat(path)
    elif index_type == "hnsw":
        return load_hnsw(path)
    elif index_type == "ivf":
        return load_ivf(path)
    elif index_type == "pq":
        return load_pq(path)
    else:
        raise ValueError(f"Unknown index type: {index_type}")
