"""Tests for the FastAPI vector search service."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fastapi.testclient import TestClient

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    os.environ["VECSEARCH_DATA_DIR"] = str(tmp_path / "vecsearch-data")
    # Re-import to pick up the new data dir
    import importlib

    import vecsearch.service.app as app_module
    import vecsearch.service.store as store_module

    importlib.reload(store_module)
    importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert data["collections"] == 0


def test_create_collection(client: TestClient) -> None:
    r = client.post(
        "/collections",
        json={
            "name": "test",
            "dim": 4,
            "metric": "l2",
            "index": "flat",
        },
    )
    assert r.status_code == 201
    data = r.json()
    assert data["name"] == "test"
    assert data["dim"] == 4
    assert data["count"] == 0


def test_create_collection_duplicate(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 4})
    r = client.post("/collections", json={"name": "test", "dim": 4})
    assert r.status_code == 409


def test_list_collections(client: TestClient) -> None:
    client.post("/collections", json={"name": "a", "dim": 4})
    client.post("/collections", json={"name": "b", "dim": 8})
    r = client.get("/collections")
    assert r.status_code == 200
    names = {c["name"] for c in r.json()}
    assert names == {"a", "b"}


def test_get_collection(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 4})
    r = client.get("/collections/test")
    assert r.status_code == 200
    assert r.json()["name"] == "test"


def test_get_collection_not_found(client: TestClient) -> None:
    r = client.get("/collections/nonexistent")
    assert r.status_code == 404


def test_delete_collection(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 4})
    r = client.delete("/collections/test")
    assert r.status_code == 204
    r = client.get("/collections/test")
    assert r.status_code == 404


def test_delete_collection_not_found(client: TestClient) -> None:
    r = client.delete("/collections/nonexistent")
    assert r.status_code == 404


def test_insert_and_query(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 3, "metric": "l2", "index": "flat"})

    vectors = [
        {"id": "a", "vector": [1.0, 0.0, 0.0], "metadata": {"label": "x"}},
        {"id": "b", "vector": [0.0, 1.0, 0.0], "metadata": {"label": "y"}},
        {"id": "c", "vector": [0.0, 0.0, 1.0], "metadata": {"label": "z"}},
    ]
    r = client.post("/collections/test/vectors", json={"items": vectors})
    assert r.status_code == 200
    assert r.json()["inserted"] == 3

    r = client.post("/collections/test/query", json={"vector": [1.0, 0.0, 0.0], "k": 2})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 2
    assert results[0]["id"] == "a"
    assert results[0]["distance"] == pytest.approx(0.0)
    assert results[0]["metadata"] == {"label": "x"}


def test_insert_dimension_mismatch(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 3})
    r = client.post(
        "/collections/test/vectors",
        json={
            "items": [{"id": "a", "vector": [1.0, 2.0]}],
        },
    )
    assert r.status_code == 422


def test_insert_empty_items(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 2})
    r = client.post("/collections/test/vectors", json={"items": []})
    assert r.status_code == 422


def test_query_dimension_mismatch(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 3})
    r = client.post("/collections/test/query", json={"vector": [1.0, 2.0], "k": 1})
    assert r.status_code == 422


def test_query_collection_not_found(client: TestClient) -> None:
    r = client.post("/collections/nonexistent/query", json={"vector": [1.0], "k": 1})
    assert r.status_code == 404


def test_insert_to_nonexistent_collection(client: TestClient) -> None:
    r = client.post(
        "/collections/nonexistent/vectors",
        json={
            "items": [{"id": "a", "vector": [1.0]}],
        },
    )
    assert r.status_code == 404


def test_hnsw_collection_with_ef(client: TestClient) -> None:
    client.post(
        "/collections",
        json={
            "name": "test",
            "dim": 3,
            "index": "hnsw",
            "params": {"M": 4, "ef_construction": 20},
        },
    )

    rng = np.random.default_rng(42)
    vectors = [{"id": str(i), "vector": list(rng.random(3))} for i in range(20)]
    client.post("/collections/test/vectors", json={"items": vectors})

    r = client.post("/collections/test/query", json={"vector": [0.5, 0.5, 0.5], "k": 5, "ef": 50})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 5


def test_ef_on_flat_collection(client: TestClient) -> None:
    client.post("/collections", json={"name": "test", "dim": 3, "index": "flat"})
    client.post(
        "/collections/test/vectors",
        json={
            "items": [{"id": "a", "vector": [1.0, 0.0, 0.0]}],
        },
    )
    r = client.post("/collections/test/query", json={"vector": [1.0, 0.0, 0.0], "k": 1, "ef": 50})
    assert r.status_code == 422


def test_persistence(client: TestClient, tmp_path: Path) -> None:
    """Create, insert, reload, query — same results."""
    data_dir = tmp_path / "vecsearch-data"

    client.post("/collections", json={"name": "persist", "dim": 3, "index": "flat"})
    client.post(
        "/collections/persist/vectors",
        json={
            "items": [
                {"id": "v1", "vector": [1.0, 0.0, 0.0], "metadata": {"tag": "first"}},
                {"id": "v2", "vector": [0.0, 1.0, 0.0], "metadata": {"tag": "second"}},
            ],
        },
    )

    # Simulate restart by recreating the store
    import importlib

    os.environ["VECSEARCH_DATA_DIR"] = str(data_dir)
    import vecsearch.service.app as app_module
    import vecsearch.service.store as store_module

    importlib.reload(store_module)
    importlib.reload(app_module)
    client2 = TestClient(app_module.app)

    r = client2.get("/collections/persist")
    assert r.status_code == 200
    assert r.json()["count"] == 2

    r = client2.post("/collections/persist/query", json={"vector": [1.0, 0.0, 0.0], "k": 1})
    assert r.status_code == 200
    assert r.json()["results"][0]["id"] == "v1"
    assert r.json()["results"][0]["metadata"] == {"tag": "first"}
