from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestResult(BaseModel):
    collection_name: str
    document_id: str
    chunks_ingested: int
    source_path: str | None = None


class FolderIngestResult(BaseModel):
    collection_name: str
    files_found: int
    files_ingested: int
    chunks_ingested: int


class JsonlIngestResult(BaseModel):
    collection_name: str
    rows_read: int
    rows_skipped: int = 0
    documents_ingested: int
    chunks_ingested: int


class QueryMatch(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    distance: float | None = None


class QueryResult(BaseModel):
    collection_name: str
    query: str
    matches: list[QueryMatch]


class ListCollectionsResult(BaseModel):
    collections: list[str]


class CountResult(BaseModel):
    collection_name: str
    count: int


class DeleteDocumentResult(BaseModel):
    collection_name: str
    document_id: str
    deleted: bool


class DeleteCollectionResult(BaseModel):
    deleted: str
