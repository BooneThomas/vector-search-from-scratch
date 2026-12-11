"""FastAPI vector search service."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response

from vecsearch import __version__
from vecsearch.service.models import (
    CollectionInfo,
    CreateCollectionRequest,
    HealthResponse,
    InsertRequest,
    InsertResponse,
    QueryRequest,
    QueryResponse,
    QueryResult,
)
from vecsearch.service.store import Store

logger = logging.getLogger("vecsearch.service")

DATA_DIR = Path(os.environ.get("VECSEARCH_DATA_DIR", "./vecsearch-data"))

app = FastAPI(title="vecsearch", version=__version__)
store = Store(DATA_DIR)


@app.middleware("http")
async def log_requests(request: Request, call_next: object) -> Response:
    t0 = time.perf_counter()
    response = await call_next(request)  # type: ignore[misc]
    duration_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        "method=%s path=%s status=%d duration_ms=%.1f",
        request.method, request.url.path, response.status_code, duration_ms,
    )
    return response  # type: ignore[return-value]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version=__version__,
        collections=len(store.collections),
    )


@app.post("/collections", response_model=CollectionInfo, status_code=201)
def create_collection(req: CreateCollectionRequest) -> CollectionInfo:
    if req.index not in ("flat", "hnsw"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Index type '{req.index}' not supported. "
                "Use 'flat' or 'hnsw'."
            ),
        )
    try:
        col = store.create(req.name, req.dim, req.metric, req.index, req.params)
    except KeyError as exc:
        raise HTTPException(
            status_code=409, detail=f"Collection '{req.name}' already exists"
        ) from exc
    return CollectionInfo(**col.info())


@app.get("/collections", response_model=list[CollectionInfo])
def list_collections() -> list[CollectionInfo]:
    return [CollectionInfo(**c) for c in store.list_collections()]


@app.get("/collections/{name}", response_model=CollectionInfo)
def get_collection(name: str) -> CollectionInfo:
    try:
        col = store.get(name)
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"Collection '{name}' not found"
        ) from exc
    return CollectionInfo(**col.info())


@app.delete("/collections/{name}", status_code=204, response_model=None)
def delete_collection(name: str) -> None:
    try:
        store.delete(name)
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"Collection '{name}' not found"
        ) from exc


@app.post("/collections/{name}/vectors", response_model=InsertResponse)
def insert_vectors(name: str, req: InsertRequest) -> InsertResponse:
    try:
        col = store.get(name)
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"Collection '{name}' not found"
        ) from exc

    ids = [item.id for item in req.items]
    vectors = np.array([item.vector for item in req.items], dtype=np.float32)
    metadatas = [item.metadata for item in req.items]

    if vectors.shape[1] != col.dim:
        raise HTTPException(
            status_code=422,
            detail=f"Dimension mismatch: expected {col.dim}, got {vectors.shape[1]}",
        )

    if not np.all(np.isfinite(vectors)):
        raise HTTPException(
            status_code=422, detail="Vectors contain NaN or Inf values"
        )

    try:
        n = store.insert(name, ids, vectors, metadatas)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return InsertResponse(inserted=n)


@app.post("/collections/{name}/query", response_model=QueryResponse)
def query_collection(name: str, req: QueryRequest) -> QueryResponse:
    try:
        col = store.get(name)
    except KeyError as exc:
        raise HTTPException(
            status_code=404, detail=f"Collection '{name}' not found"
        ) from exc

    vector = np.array(req.vector, dtype=np.float32)
    if vector.shape[0] != col.dim:
        raise HTTPException(
            status_code=422,
            detail=f"Dimension mismatch: expected {col.dim}, got {vector.shape[0]}",
        )

    if not np.all(np.isfinite(vector)):
        raise HTTPException(
            status_code=422,
            detail="Query vector contains NaN or Inf values",
        )

    search_kwargs = {}
    if req.ef is not None:
        if col.index_type != "hnsw":
            raise HTTPException(
                status_code=422,
                detail="'ef' parameter only valid for HNSW indexes",
            )
        search_kwargs["ef_search"] = req.ef

    try:
        ids, dists, mds = store.query(name, vector, req.k, **search_kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results = [
        QueryResult(id=eid, distance=float(d), metadata=md)
        for eid, d, md in zip(ids, dists, mds, strict=False)
    ]
    return QueryResponse(results=results)
