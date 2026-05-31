from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .chroma_store import get_store
from .chunking import ChunkMode, chunk_text, parse_chunk_mode
from .collections import (
    chunks_collection,
    document_summaries_collection,
    group_summaries_collection,
    logical_collection_names,
    metadata_collection,
    physical_collections,
)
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
    result = _upsert_chunks(
        collection_name,
        resolved_document_id,
        text_chunks,
        file_metadata,
        "file",
        mode,
    )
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
    result = get_store().query(
        chunks_collection(collection_name),
        query,
        top_k,
        cleaned_where or None,
    )
    return result.model_copy(update={"collection_name": collection_name})


def list_collections() -> ListCollectionsResult:
    collections = logical_collection_names(get_store().list_collections())
    return ListCollectionsResult(collections=collections)


def collection_count(collection_name: str) -> CountResult:
    return CountResult(
        collection_name=collection_name,
        count=get_store().count(chunks_collection(collection_name)),
    )


def delete_document(collection_name: str, document_id: str) -> DeleteDocumentResult:
    store = get_store()
    existing = set(store.list_collections())
    for physical_name in physical_collections(collection_name):
        if physical_name in existing:
            store.delete_document(physical_name, document_id)
    return DeleteDocumentResult(
        collection_name=collection_name,
        document_id=document_id,
        deleted=True,
    )


def delete_collection(collection_name: str) -> DeleteCollectionResult:
    store = get_store()
    existing = set(store.list_collections())
    for physical_name in physical_collections(collection_name):
        if physical_name in existing:
            store.delete_collection(physical_name)
    return DeleteCollectionResult(deleted=collection_name)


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
    user_metadata = metadata or {}
    doc_metadata = _document_metadata(
        collection_name,
        document_id,
        chunks,
        user_metadata,
        source_type,
        mode,
    )
    groups = _groups_for_chunks(document_id, chunks, mode)
    groups_by_id = {group["group_id"]: group for group in groups}

    chunk_ids: list[str] = []
    chunk_documents: list[str] = []
    chunk_metadatas: list[dict[str, Any]] = []

    for index, (chunk_text_value, chunk_metadata) in enumerate(chunks):
        group = groups_by_id[_group_id_for_chunk(document_id, index, chunk_metadata, mode)]
        base_metadata = {
            **chunk_metadata,
            **user_metadata,
            "kind": "chunk",
            "collection_id": collection_name,
            "doc_id": document_id,
            "document_id": document_id,
            "group_id": group["group_id"],
            "chunk_id": f"{document_id}::chunk_{index}",
            "chunk_index": index,
            "global_chunk_index": index,
            "chunk_count": chunk_count,
            "file_name": doc_metadata.get("file_name", ""),
            "title": doc_metadata.get("title", ""),
            "source_type": user_metadata.get("source_type", source_type),
            "group_title": group["group_title"],
            "group_path": group["group_path"],
            "page_start": group.get("page_start", ""),
            "page_end": group.get("page_end", ""),
            "chunk_mode": mode.value,
        }
        if mode is ChunkMode.HIERARCHICAL:
            base_metadata["chunker"] = "docling_hierarchical"
        chunk_ids.append(f"{document_id}::chunk_{index}")
        chunk_documents.append(_contextual_chunk_text(chunk_text_value, doc_metadata, group))
        chunk_metadatas.append(clean_metadata(base_metadata))

    store = get_store()
    chunks_ingested = store.upsert(
        chunks_collection(collection_name),
        chunk_ids,
        chunk_documents,
        chunk_metadatas,
    )
    _upsert_group_summaries(store, collection_name, document_id, groups)
    _upsert_document_summary(store, collection_name, document_id, doc_metadata, groups)
    _upsert_metadata_records(
        store,
        collection_name,
        document_id,
        doc_metadata,
        groups,
        chunk_count,
    )
    return IngestResult(
        collection_name=collection_name,
        document_id=document_id,
        chunks_ingested=chunks_ingested,
    )


def _document_metadata(
    collection_name: str,
    document_id: str,
    chunks: list[tuple[str, dict[str, Any]]],
    metadata: dict[str, Any],
    source_type: str,
    mode: ChunkMode,
) -> dict[str, Any]:
    source_path = metadata.get("source_path")
    source_name = metadata.get("source_name") or metadata.get("file_name") or document_id
    source_extension = metadata.get("source_extension") or (
        Path(str(source_name)).suffix.lower() if source_name else ""
    )
    title = metadata.get("title") or Path(str(source_name)).stem or document_id
    mime_type = mimetypes.guess_type(str(source_name))[0] or ""
    text = "\n".join(chunk_text_value for chunk_text_value, _ in chunks)
    return {
        **metadata,
        "kind": "document_metadata",
        "collection_id": collection_name,
        "doc_id": document_id,
        "document_id": document_id,
        "file_name": source_name,
        "source_path": source_path or "",
        "source_type": metadata.get("source_type", source_type),
        "mime_type": metadata.get("mime_type", mime_type),
        "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "title": title,
        "author": metadata.get("author", ""),
        "language": metadata.get("language", ""),
        "page_count": metadata.get("page_count", ""),
        "parser": "docling" if mode is ChunkMode.HIERARCHICAL else "plain_text",
        "chunker": "docling_hierarchical" if mode is ChunkMode.HIERARCHICAL else mode.value,
        "ingestion_version": "v1",
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "source_extension": source_extension,
    }


def _groups_for_chunks(
    document_id: str,
    chunks: list[tuple[str, dict[str, Any]]],
    mode: ChunkMode,
) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for index, (chunk_text_value, chunk_metadata) in enumerate(chunks):
        group_id = _group_id_for_chunk(document_id, index, chunk_metadata, mode)
        if group_id in groups:
            page_end = _metadata_value(chunk_metadata, "page_end", "page_no", "page")
            if page_end:
                groups[group_id]["page_end"] = page_end
            continue
        group_title = _group_title(
            chunk_metadata,
            document_id if mode is not ChunkMode.HIERARCHICAL else "Section",
        )
        group_path = _group_path(chunk_metadata, group_title)
        groups[group_id] = {
            "kind": "group_metadata",
            "doc_id": document_id,
            "document_id": document_id,
            "group_id": group_id,
            "group_index": len(groups),
            "group_type": "section" if mode is ChunkMode.HIERARCHICAL else "document",
            "group_title": group_title,
            "group_path": group_path,
            "page_start": _metadata_value(chunk_metadata, "page_start", "page_no", "page"),
            "page_end": _metadata_value(chunk_metadata, "page_end", "page_no", "page"),
            "summary": _summary_excerpt(chunk_text_value),
            "keywords": _keywords(group_path),
        }
    if groups:
        return list(groups.values())
    return [
        {
            "kind": "group_metadata",
            "doc_id": document_id,
            "document_id": document_id,
            "group_id": f"{document_id}::group_0",
            "group_index": 0,
            "group_type": "document",
            "group_title": document_id,
            "group_path": document_id,
            "page_start": "",
            "page_end": "",
            "summary": "",
            "keywords": [],
        }
    ]


def _group_id_for_chunk(
    document_id: str,
    chunk_index: int,
    chunk_metadata: dict[str, Any],
    mode: ChunkMode,
) -> str:
    if mode is not ChunkMode.HIERARCHICAL:
        return f"{document_id}::group_0"
    group_key = _group_path(chunk_metadata, "")
    if not group_key:
        group_key = str(chunk_index)
    digest = hashlib.sha1(group_key.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}::group_{digest}"


def _group_title(chunk_metadata: dict[str, Any], default: str) -> str:
    value = _metadata_value(chunk_metadata, "group_title", "heading", "section", "title")
    if value:
        return value
    headings = chunk_metadata.get("headings")
    if isinstance(headings, list) and headings:
        return str(headings[-1])
    return default


def _group_path(chunk_metadata: dict[str, Any], default: str) -> str:
    value = _metadata_value(chunk_metadata, "group_path", "heading", "section", "title")
    if value:
        return value
    headings = chunk_metadata.get("headings")
    if isinstance(headings, list) and headings:
        return " > ".join(str(heading) for heading in headings)
    return default


def _metadata_value(chunk_metadata: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = chunk_metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _summary_excerpt(text: str) -> str:
    normalized = " ".join(text.split())
    return normalized[:240]


def _keywords(text: str) -> list[str]:
    words = []
    for raw_word in text.replace(">", " ").replace("/", " ").split():
        word = raw_word.strip(".,:;()[]{}").lower()
        if len(word) >= 4 and word not in words:
            words.append(word)
        if len(words) == 8:
            break
    return words


def _contextual_chunk_text(
    chunk_text_value: str,
    doc_metadata: dict[str, Any],
    group: dict[str, Any],
) -> str:
    keywords = ", ".join(str(keyword) for keyword in group.get("keywords", []))
    return (
        f"Document title: {doc_metadata.get('title', '')}\n"
        f"Document type: {doc_metadata.get('source_type', '')}\n"
        f"Group path: {group.get('group_path', '')}\n"
        f"Group summary: {group.get('summary', '')}\n"
        f"Keywords: {keywords}\n\n"
        f"Content:\n{chunk_text_value}"
    )


def _upsert_group_summaries(
    store: Any,
    collection_name: str,
    document_id: str,
    groups: list[dict[str, Any]],
) -> None:
    ids = [f"{document_id}::group_{group['group_index']}::summary" for group in groups]
    documents = [
        (
            f"Group title: {group['group_title']}\n"
            f"Group path: {group['group_path']}\n"
            f"Summary: {group['summary']}\n"
            f"Keywords: {', '.join(str(keyword) for keyword in group['keywords'])}"
        )
        for group in groups
    ]
    metadatas = [
        clean_metadata(
            {
                "kind": "group_summary",
                "collection_id": collection_name,
                "doc_id": document_id,
                "document_id": document_id,
                "group_id": group["group_id"],
                "group_title": group["group_title"],
                "group_path": group["group_path"],
                "page_start": group["page_start"],
                "page_end": group["page_end"],
            }
        )
        for group in groups
    ]
    store.upsert(group_summaries_collection(collection_name), ids, documents, metadatas)


def _upsert_document_summary(
    store: Any,
    collection_name: str,
    document_id: str,
    doc_metadata: dict[str, Any],
    groups: list[dict[str, Any]],
) -> None:
    main_topics = _keywords(" ".join(str(group["group_path"]) for group in groups))
    summary = " ".join(str(group["summary"]) for group in groups if group["summary"])
    summary = _summary_excerpt(summary)
    document = (
        f"Title: {doc_metadata.get('title', '')}\n"
        f"Summary: {summary}\n"
        f"Main topics: {', '.join(main_topics)}"
    )
    store.upsert(
        document_summaries_collection(collection_name),
        [f"{document_id}::document_summary"],
        [document],
        [
            clean_metadata(
                {
                    "kind": "document_summary",
                    "collection_id": collection_name,
                    "doc_id": document_id,
                    "document_id": document_id,
                    "title": doc_metadata.get("title", ""),
                    "file_name": doc_metadata.get("file_name", ""),
                    "source_type": doc_metadata.get("source_type", ""),
                    "main_topics": main_topics,
                }
            )
        ],
    )


def _upsert_metadata_records(
    store: Any,
    collection_name: str,
    document_id: str,
    doc_metadata: dict[str, Any],
    groups: list[dict[str, Any]],
    chunk_count: int,
) -> None:
    ids = [f"{document_id}::metadata", f"{document_id}::ingestion_log"]
    documents = [
        f"Document metadata for {document_id}",
        f"Ingestion log for {document_id}: {chunk_count} chunks",
    ]
    metadatas = [
        clean_metadata(doc_metadata),
        clean_metadata(
            {
                "kind": "ingestion_log",
                "collection_id": collection_name,
                "doc_id": document_id,
                "document_id": document_id,
                "chunks_ingested": chunk_count,
                "groups_ingested": len(groups),
                "ingested_at": doc_metadata.get("ingested_at", ""),
                "ingestion_version": "v1",
            }
        ),
    ]
    for group in groups:
        ids.append(f"{document_id}::group_{group['group_index']}::metadata")
        documents.append(f"Group metadata for {group['group_path']}")
        metadatas.append(clean_metadata({"collection_id": collection_name, **group}))
    store.upsert(metadata_collection(collection_name), ids, documents, metadatas)


def _validate_hierarchical_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() not in HIERARCHICAL_FILE_EXTENSIONS:
        raise ValueError(f"Unsupported file type for hierarchical chunking: {path.suffix}")
