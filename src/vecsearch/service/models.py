"""Pydantic models for the vector search API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateCollectionRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    dim: int = Field(..., gt=0, le=10000)
    metric: str = Field(default="l2", pattern=r"^(l2|angular|ip)$")
    index: str = Field(default="flat", pattern=r"^(flat|hnsw)$")
    params: dict[str, Any] = Field(default_factory=dict)


class CollectionInfo(BaseModel):
    name: str
    dim: int
    metric: str
    index: str
    count: int
    params: dict[str, Any]


class VectorItem(BaseModel):
    id: str | int
    vector: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class InsertRequest(BaseModel):
    items: list[VectorItem] = Field(..., min_length=1, max_length=1000)


class InsertResponse(BaseModel):
    inserted: int


class QueryRequest(BaseModel):
    vector: list[float]
    k: int = Field(default=10, gt=0, le=1000)
    ef: int | None = Field(default=None, gt=0)


class QueryResult(BaseModel):
    id: str | int
    distance: float
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    results: list[QueryResult]


class HealthResponse(BaseModel):
    status: str
    version: str
    collections: int


class ErrorResponse(BaseModel):
    detail: str
    status_code: int
