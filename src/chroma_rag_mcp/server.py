from __future__ import annotations

import logging
from typing import Any

from fastmcp import FastMCP

from . import service
from .config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = FastMCP("Chroma RAG MCP")


@mcp.tool
def ingest_text(
    collection_name: str,
    document_id: str,
    text: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str = "character",
) -> dict[str, Any]:
    """Ingest raw text into a ChromaDB collection."""
    return service.ingest_text(
        collection_name, document_id, text, metadata, chunk_size, chunk_overlap, chunk_mode
    ).model_dump()


@mcp.tool
def ingest_file(
    collection_name: str,
    file_path: str,
    document_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str = "hierarchical",
) -> dict[str, Any]:
    """Ingest one local text-like file into a ChromaDB collection."""
    return service.ingest_file(
        collection_name, file_path, document_id, metadata, chunk_size, chunk_overlap, chunk_mode
    ).model_dump()


@mcp.tool
def ingest_folder(
    collection_name: str,
    folder_path: str,
    glob_pattern: str = "**/*",
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str = "hierarchical",
) -> dict[str, Any]:
    """Ingest all supported files matching a glob from a folder."""
    return service.ingest_folder(
        collection_name, folder_path, glob_pattern, metadata, chunk_size, chunk_overlap, chunk_mode
    ).model_dump()


@mcp.tool
def ingest_jsonl(
    collection_name: str,
    file_path: str,
    text_field: str,
    id_field: str,
    metadata_fields: list[str] | None = None,
    chunk_size: int | None = 0,
    chunk_overlap: int | None = 0,
    chunk_mode: str = "none",
) -> dict[str, Any]:
    """Ingest JSONL rows using configurable text, ID, and metadata fields."""
    return service.ingest_jsonl(
        collection_name,
        file_path,
        text_field,
        id_field,
        metadata_fields,
        chunk_size,
        chunk_overlap,
        chunk_mode,
    ).model_dump()


@mcp.tool
def search_collection(
    collection_name: str,
    query: str,
    n_results: int | None = None,
    where: dict[str, Any] | None = None,
    search_target: str = "chunks_with_metadata",
) -> dict[str, Any]:
    """Search a logical collection using semantic similarity. Returns raw records only."""
    return service.search_collection(
        collection_name,
        query,
        n_results,
        where,
        search_target,  # type: ignore[arg-type]
    ).model_dump()


@mcp.tool
def query_collection(
    collection_name: str,
    query: str,
    n_results: int | None = None,
    where: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deprecated alias for search_collection."""
    return service.query_collection(collection_name, query, n_results, where).model_dump()


@mcp.tool
def ask_collection(
    collection_name: str,
    question: str,
    where: dict[str, Any] | None = None,
    max_searches: int = 3,
    n_results_per_search: int = 5,
    answer_mode: str = "detailed",
    include_sources: bool = True,
    query_mode: str = "auto",
) -> dict[str, Any]:
    """Ask a natural-language question over a collection and return a grounded answer."""
    return service.ask_collection(
        collection_name,
        question,
        where,
        max_searches,
        n_results_per_search,
        answer_mode,  # type: ignore[arg-type]
        include_sources,
        query_mode,  # type: ignore[arg-type]
    ).model_dump()


@mcp.tool
def list_collections() -> dict[str, Any]:
    """List available ChromaDB collections."""
    return service.list_collections().model_dump()


@mcp.tool
def collection_count(collection_name: str) -> dict[str, Any]:
    """Count stored chunks in a collection."""
    return service.collection_count(collection_name).model_dump()


@mcp.tool
def delete_document(collection_name: str, document_id: str) -> dict[str, Any]:
    """Delete all chunks belonging to a logical document."""
    return service.delete_document(collection_name, document_id).model_dump()


@mcp.tool
def delete_collection(collection_name: str) -> dict[str, Any]:
    """Delete an entire collection."""
    return service.delete_collection(collection_name).model_dump()


def main() -> None:
    settings = get_settings()
    logger.info("Starting Chroma RAG MCP server")
    logger.info("ChromaDB path: %s", settings.chroma_path)
    logger.info("Embedding model: %s", settings.embedding_model)
    mcp.run()


if __name__ == "__main__":
    main()
