"""Download, checksum, load and subset ann-benchmarks datasets."""

from __future__ import annotations

import hashlib
import logging
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import h5py
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# SHA-256 checksums verified after first download
DATASETS: dict[str, dict[str, str]] = {
    "fashion-mnist-784-euclidean": {
        "url": "http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5",
        "sha256": "7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07",
        "metric": "l2",
    },
    "glove-25-angular": {
        "url": "http://ann-benchmarks.com/glove-25-angular.hdf5",
        "sha256": "51004cb0ae962159f0db507a51fec2b395de14b166f55976c89f16bd2f8b6391",
        "metric": "angular",
    },
}

# Friendly aliases
ALIASES: dict[str, str] = {
    "fashion-mnist": "fashion-mnist-784-euclidean",
    "glove-25": "glove-25-angular",
}

DEFAULT_DATA_DIR = Path("data")


class DatasetArrays(TypedDict):
    train: NDArray[np.float32]
    test: NDArray[np.float32]
    neighbors: NDArray[np.int32]
    distances: NDArray[np.float32]


def _resolve_name(name: str) -> str:
    return ALIASES.get(name, name)


def _data_path(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    return data_dir / f"{name}.hdf5"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(
    name: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    max_retries: int = 3,
) -> Path:
    """Download a dataset with retries and backoff. Returns the file path."""
    name = _resolve_name(name)
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Known: {sorted(DATASETS)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    path = _data_path(name, data_dir)

    if path.exists():
        logger.info("Dataset %s already exists at %s", name, path)
        return path

    url = DATASETS[name]["url"]
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)", url, attempt, max_retries)
            subprocess.run(
                ["curl", "-fSL", "-o", str(path), url],
                capture_output=True,
                text=True,
                check=True,
            )
            logger.info("Downloaded %s (%d MB)", name, path.stat().st_size // (1 << 20))
            return path
        except Exception:
            if path.exists():
                path.unlink()
            if attempt == max_retries:
                raise
            wait = 2**attempt
            logger.warning("Download failed, retrying in %ds", wait)
            time.sleep(wait)

    raise RuntimeError("Unreachable")


def verify_checksum(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> str:
    """Verify the SHA-256 checksum of a dataset. Returns the hex digest."""
    name = _resolve_name(name)
    path = _data_path(name, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    actual = sha256_file(path)
    expected = DATASETS[name]["sha256"]
    if expected and actual != expected:
        raise ValueError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
    return actual


def load(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> DatasetArrays:
    """Load a dataset from an HDF5 file. Returns dict with train, test, neighbors, distances."""
    name = _resolve_name(name)
    path = _data_path(name, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}. Run download first.")

    with h5py.File(path, "r") as f:
        return DatasetArrays(
            train=np.array(f["train"], dtype=np.float32),
            test=np.array(f["test"], dtype=np.float32),
            neighbors=np.array(f["neighbors"], dtype=np.int32),
            distances=np.array(f["distances"], dtype=np.float32),
        )


def subset(
    data: DatasetArrays,
    n_base: int | None = None,
    n_queries: int | None = None,
) -> DatasetArrays:
    """Take the first n_base train vectors and first n_queries test vectors.

    The ground-truth neighbors and distances are invalidated (set to empty)
    when subsetting the base, because the original neighbors refer to indices
    in the full base set.
    """
    train = data["train"][:n_base] if n_base is not None else data["train"]
    test = data["test"][:n_queries] if n_queries is not None else data["test"]

    # Ground truth is only valid if we keep the full base set
    base_changed = n_base is not None and n_base < len(data["train"])
    if base_changed:
        neighbors = np.empty((len(test), 0), dtype=np.int32)
        distances = np.empty((len(test), 0), dtype=np.float32)
    else:
        neighbors = data["neighbors"][:n_queries] if n_queries is not None else data["neighbors"]
        distances = data["distances"][:n_queries] if n_queries is not None else data["distances"]

    return DatasetArrays(
        train=train,
        test=test,
        neighbors=neighbors,
        distances=distances,
    )


def synthetic_clustered(
    n: int,
    dim: int,
    clusters: int = 10,
    seed: int = 42,
    n_queries: int = 100,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Generate synthetic clustered data for testing and fallback.

    Returns (base_vectors, query_vectors). Labelled SYNTHETIC everywhere it is used.
    """
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim)).astype(np.float32) * 10
    assignments = rng.integers(0, clusters, size=n)
    base = centers[assignments] + rng.standard_normal((n, dim)).astype(np.float32)

    q_assignments = rng.integers(0, clusters, size=n_queries)
    queries = centers[q_assignments] + rng.standard_normal((n_queries, dim)).astype(np.float32)

    return base.astype(np.float32), queries.astype(np.float32)


def inspect_dataset(name: str, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Return summary statistics for a dataset, used for DATA.md."""
    name = _resolve_name(name)
    data = load(name, data_dir)

    train = data["train"]
    test = data["test"]
    neighbors = data["neighbors"]

    norms = np.linalg.norm(train, axis=1)
    test_norms = np.linalg.norm(test, axis=1)

    # Check for exact duplicate rows
    _, counts = np.unique(train, axis=0, return_counts=True)
    n_duplicates = int(np.sum(counts > 1))

    # Check for zero vectors
    n_zero = int(np.sum(norms == 0.0))

    return {
        "name": name,
        "metric": DATASETS[name]["metric"],
        "train_shape": train.shape,
        "test_shape": test.shape,
        "neighbors_shape": neighbors.shape,
        "train_dtype": str(train.dtype),
        "train_norm_min": float(norms.min()),
        "train_norm_max": float(norms.max()),
        "train_norm_mean": float(norms.mean()),
        "test_norm_min": float(test_norms.min()),
        "test_norm_max": float(test_norms.max()),
        "train_value_min": float(train.min()),
        "train_value_max": float(train.max()),
        "n_duplicate_rows": n_duplicates,
        "n_zero_vectors": n_zero,
    }
