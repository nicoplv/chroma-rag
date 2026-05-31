from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from .chroma_store import get_store
from .chunking import ChunkMode, chunk_text, parse_chunk_mode
from .config import get_settings
from .docling_chunking import (
    HIERARCHICAL_FILE_EXTENSIONS,
    hierarchical_chunks_from_file,
    hierarchical_chunks_from_text,
)
from .loaders import find_files, load_file
from .metadata import clean_metadata
from .schemas import (
    CountResult,
    DeleteCollectionResult,
    DeleteDocumentResult,
    FolderIngestResult,
    IngestResult,
    JsonlIngestResult,
    ListCollectionsResult,
    QueryResult,
)

logger = logging.getLogger(__name__)


def ingest_text(
    collection_name: str,
    document_id: str,
    text: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str | ChunkMode | None = None,
) -> IngestResult:
    mode = parse_chunk_mode(chunk_mode, ChunkMode.CHARACTER)
    chunks = _chunks_for_text(text, document_id, chunk_size, chunk_overlap, mode)
    logger.info("Ingesting text document %s into %s", document_id, collection_name)
    return _upsert_chunks(collection_name, document_id, chunks, metadata, "text", mode)


def ingest_file(
    collection_name: str,
    file_path: str,
    document_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str | ChunkMode | None = None,
) -> IngestResult:
    mode = parse_chunk_mode(chunk_mode, ChunkMode.HIERARCHICAL)
    path = Path(file_path)
    if mode is ChunkMode.HIERARCHICAL:
        _validate_hierarchical_file(path)
        text_chunks = [
            (chunk.text, chunk.metadata)
            for chunk in hierarchical_chunks_from_file(path)
        ]
        resolved_document_id = document_id or path.stem
    else:
        record = load_file(file_path)
        resolved_document_id = document_id or record.path.stem
        text_chunks = _chunks_for_text(
            record.text, resolved_document_id, chunk_size, chunk_overlap, mode
        )
    file_metadata = {
        **(metadata or {}),
        "source_type": "file",
        "source_path": str(path),
        "source_name": path.name,
        "source_extension": path.suffix.lower(),
    }
    result = _upsert_chunks(collection_name, resolved_document_id, text_chunks, file_metadata, "file", mode)
    return result.model_copy(update={"source_path": str(path)})


def ingest_folder(
    collection_name: str,
    folder_path: str,
    glob_pattern: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    chunk_mode: str | ChunkMode | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> FolderIngestResult:
    mode = parse_chunk_mode(chunk_mode, ChunkMode.HIERARCHICAL)
    folder = Path(folder_path)
    extensions = HIERARCHICAL_FILE_EXTENSIONS if mode is ChunkMode.HIERARCHICAL else None
    files = find_files(folder, glob_pattern, supported_extensions=extensions)
    seen_stems: dict[str, int] = {}
    files_ingested = 0
    chunks_ingested = 0
    if progress_callback is not None:
        progress_callback(0, len(files))

    for file in files:
        document_id = _document_id_for_folder_file(folder, file, seen_stems)
        result = ingest_file(
            collection_name=collection_name,
            file_path=str(file),
            document_id=document_id,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_mode=mode,
        )
        files_ingested += 1
        chunks_ingested += result.chunks_ingested
        if progress_callback is not None:
            progress_callback(files_ingested, len(files))

    return FolderIngestResult(
        collection_name=collection_name,
        files_found=len(files),
        files_ingested=files_ingested,
        chunks_ingested=chunks_ingested,
    )


def ingest_jsonl(
    collection_name: str,
    file_path: str,
    text_field: str,
    id_field: str,
    metadata_fields: list[str] | None = None,
    chunk_size: int | None = 0,
    chunk_overlap: int | None = 0,
    chunk_mode: str | ChunkMode | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> JsonlIngestResult:
    mode = parse_chunk_mode(chunk_mode, ChunkMode.NONE)
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    rows_read = 0
    rows_skipped = 0
    documents_ingested = 0
    chunks_ingested = 0
    fields = metadata_fields or []
    total_rows = _count_lines(path)
    if progress_callback is not None:
        progress_callback(0, total_rows)

    def update_progress() -> None:
        if progress_callback is not None:
            progress_callback(rows_read, total_rows)

    logger.info("Ingesting JSONL %s into %s", path, collection_name)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows_read += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rows_skipped += 1
                update_progress()
                continue
            if not isinstance(row, dict):
                rows_skipped += 1
                update_progress()
                continue
            text = row.get(text_field)
            document_id = row.get(id_field)
            if not isinstance(text, str) or not text.strip() or document_id in (None, ""):
                rows_skipped += 1
                update_progress()
                continue

            metadata = {
                field: row[field]
                for field in fields
                if field in row and field not in {text_field, id_field}
            }
            metadata.update(
                {
                    "source_type": "jsonl",
                    "source_path": str(path),
                    "source_name": path.name,
                    "source_extension": path.suffix.lower(),
                }
            )
            chunks = _chunks_for_text(text, str(document_id), chunk_size, chunk_overlap, mode)
            result = _upsert_chunks(
                collection_name,
                str(document_id),
                chunks,
                metadata,
                "jsonl",
                mode,
            )
            documents_ingested += 1
            chunks_ingested += result.chunks_ingested
            update_progress()

    return JsonlIngestResult(
        collection_name=collection_name,
        rows_read=rows_read,
        rows_skipped=rows_skipped,
        documents_ingested=documents_ingested,
        chunks_ingested=chunks_ingested,
    )


def query_collection(
    collection_name: str,
    query: str,
    n_results: int | None = None,
    where: dict[str, Any] | None = None,
) -> QueryResult:
    top_k = get_settings().default_top_k if n_results is None else n_results
    cleaned_where = clean_metadata(where)
    return get_store().query(collection_name, query, top_k, cleaned_where or None)


def list_collections() -> ListCollectionsResult:
    return ListCollectionsResult(collections=get_store().list_collections())


def collection_count(collection_name: str) -> CountResult:
    return CountResult(collection_name=collection_name, count=get_store().count(collection_name))


def delete_document(collection_name: str, document_id: str) -> DeleteDocumentResult:
    deleted = get_store().delete_document(collection_name, document_id)
    return DeleteDocumentResult(
        collection_name=collection_name,
        document_id=document_id,
        deleted=deleted,
    )


def delete_collection(collection_name: str) -> DeleteCollectionResult:
    return DeleteCollectionResult(deleted=get_store().delete_collection(collection_name))


def _document_id_for_folder_file(folder: Path, file: Path, seen_stems: dict[str, int]) -> str:
    stem = file.stem
    count = seen_stems.get(stem, 0)
    seen_stems[stem] = count + 1
    if count == 0:
        return stem
    relative = file.relative_to(folder).with_suffix("")
    safe_relative = "__".join(relative.parts)
    return safe_relative.replace(" ", "_")


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def _chunks_for_text(
    text: str,
    document_id: str,
    chunk_size: int | None,
    chunk_overlap: int | None,
    mode: ChunkMode,
) -> list[tuple[str, dict[str, Any]]]:
    settings = get_settings()
    if mode is ChunkMode.HIERARCHICAL:
        return [
            (chunk.text, chunk.metadata)
            for chunk in hierarchical_chunks_from_text(text, document_id)
        ]
    resolved_chunk_size = 0 if mode is ChunkMode.NONE else (
        settings.default_chunk_size if chunk_size is None else chunk_size
    )
    resolved_chunk_overlap = 0 if mode is ChunkMode.NONE else (
        settings.default_chunk_overlap if chunk_overlap is None else chunk_overlap
    )
    return [
        (chunk, {})
        for chunk in chunk_text(text, resolved_chunk_size, resolved_chunk_overlap)
    ]


def _upsert_chunks(
    collection_name: str,
    document_id: str,
    chunks: list[tuple[str, dict[str, Any]]],
    metadata: dict[str, Any] | None,
    source_type: str,
    mode: ChunkMode,
) -> IngestResult:
    chunk_count = len(chunks)
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for index, (chunk_text_value, chunk_metadata) in enumerate(chunks):
        base_metadata = {
            **chunk_metadata,
            **(metadata or {}),
            "document_id": document_id,
            "chunk_index": index,
            "chunk_count": chunk_count,
            "source_type": (metadata or {}).get("source_type", source_type),
            "chunk_mode": mode.value,
        }
        if mode is ChunkMode.HIERARCHICAL:
            base_metadata["chunker"] = "docling_hierarchical"
        ids.append(f"{document_id}::chunk_{index}")
        documents.append(chunk_text_value)
        metadatas.append(clean_metadata(base_metadata))

    chunks_ingested = get_store().upsert(collection_name, ids, documents, metadatas)
    return IngestResult(
        collection_name=collection_name,
        document_id=document_id,
        chunks_ingested=chunks_ingested,
    )


def _validate_hierarchical_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() not in HIERARCHICAL_FILE_EXTENSIONS:
        raise ValueError(f"Unsupported file type for hierarchical chunking: {path.suffix}")
