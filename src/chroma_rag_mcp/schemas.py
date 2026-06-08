from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SearchTarget = Literal[
    "chunks",
    "chunks_with_metadata",
    "group_summaries",
    "document_summaries",
]
QueryMode = Literal["auto", "fast", "deep", "summary_first"]
AnswerMode = Literal["concise", "detailed", "bullet"]
Confidence = Literal["high", "medium", "low", "insufficient_context"]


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


class SearchResult(BaseModel):
    collection_name: str
    query: str
    search_target: SearchTarget = "chunks_with_metadata"
    results: list[QueryMatch]


class SourceRecord(BaseModel):
    chunk_id: str
    document_id: str = ""
    title: str = ""
    group_path: str = ""
    source_path: str = ""
    text_preview: str = ""


class SearchTrace(BaseModel):
    query: str
    target: SearchTarget
    result_count: int
    reason: str = ""


class SmartQueryResult(BaseModel):
    answer: str
    sources: list[SourceRecord] = Field(default_factory=list)
    searches: list[SearchTrace] = Field(default_factory=list)
    confidence: Confidence


class SmartQueryError(BaseModel):
    error: str
    fallback: str
    message: str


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
