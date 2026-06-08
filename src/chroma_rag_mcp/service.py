from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .chroma_store import get_store
from .chunking import ChunkMode, chunk_text, parse_chunk_mode
from .collections import (
    chunks_collection,
    chunks_with_metadata_collection,
    document_summaries_collection,
    group_summaries_collection,
    logical_collection_names,
    physical_collections,
)
from .config import get_settings
from .docling_chunking import (
    HIERARCHICAL_FILE_EXTENSIONS,
    hierarchical_chunks_from_file,
    hierarchical_chunks_from_text,
)
from .loaders import find_files, load_file
from .llm_client import LLMClient, LLMTask, LLMUnavailableError
from .metadata import clean_metadata
from .schemas import (
    AnswerMode,
    CountResult,
    DeleteCollectionResult,
    DeleteDocumentResult,
    FolderIngestResult,
    IngestResult,
    JsonlIngestResult,
    ListCollectionsResult,
    QueryResult,
    QueryMode,
    SearchResult,
    SearchTarget,
    SearchTrace,
    SmartQueryError,
    SmartQueryResult,
    SourceRecord,
)

logger = logging.getLogger(__name__)

ENRICHMENT_TEXT_MAX_CHARS = 6000
ENRICHMENT_LIST_MAX_ITEMS = 8
DEFAULT_INGESTION_LLM_BATCH_SIZE = 8
DEFAULT_INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS = 4
SMART_QUERY_LLM_MAX_ATTEMPTS = 3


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


def search_collection(
    collection_name: str,
    query: str,
    n_results: int | None = None,
    where: dict[str, Any] | None = None,
    search_target: SearchTarget = "chunks_with_metadata",
) -> SearchResult:
    top_k = get_settings().default_top_k if n_results is None else n_results
    cleaned_where = clean_metadata(where)
    result = get_store().query(
        _physical_collection_for_search_target(collection_name, search_target),
        query,
        top_k,
        cleaned_where or None,
    )
    return SearchResult(
        collection_name=collection_name,
        query=query,
        search_target=search_target,
        results=result.matches,
    )


def query_collection(
    collection_name: str,
    query: str,
    n_results: int | None = None,
    where: dict[str, Any] | None = None,
) -> QueryResult:
    result = search_collection(collection_name, query, n_results, where)
    return QueryResult(
        collection_name=result.collection_name,
        query=result.query,
        matches=result.results,
    )


def ask_collection(
    collection_name: str,
    question: str,
    where: dict[str, Any] | None = None,
    max_searches: int = 3,
    n_results_per_search: int = 5,
    answer_mode: AnswerMode = "detailed",
    include_sources: bool = True,
    query_mode: QueryMode = "auto",
) -> SmartQueryResult | SmartQueryError:
    settings = get_settings()
    if not settings.smart_query_enabled:
        return _llm_fallback("Smart query is disabled. Use search_collection or set SMART_QUERY_ENABLED=true.")

    provider = settings.llm_provider.strip().lower()
    if provider == "none":
        return _llm_fallback(
            "Smart query requires a configured LLM provider. Use search_collection or configure LLM_PROVIDER."
        )

    search_limit = _search_limit(max_searches, settings.smart_query_max_searches)
    try:
        planner_llm = LLMClient(settings, LLMTask.QUERY_PLANNER)
        planned_searches = _plan_searches(planner_llm, question, query_mode, search_limit)
    except LLMUnavailableError as exc:
        return _llm_fallback(str(exc))

    searches: list[SearchTrace] = []
    matches_by_id: dict[str, Any] = {}
    for planned in planned_searches[:search_limit]:
        result = search_collection(
            collection_name=collection_name,
            query=planned["query"],
            n_results=n_results_per_search,
            where=where,
            search_target=planned["target"],
        )
        searches.append(
            SearchTrace(
                query=planned["query"],
                target=planned["target"],
                result_count=len(result.results),
                reason=planned.get("reason", ""),
            )
        )
        for match in result.results:
            existing = matches_by_id.get(match.id)
            if existing is None or _distance_sort_key(match.distance) < _distance_sort_key(existing.distance):
                matches_by_id[match.id] = match

    matches = sorted(matches_by_id.values(), key=lambda match: _distance_sort_key(match.distance))
    matches = _limit_context_matches(matches, settings.smart_query_context_max_tokens)
    if not matches:
        return SmartQueryResult(
            answer="I could not find relevant information in this collection.",
            sources=[],
            searches=searches,
            confidence="insufficient_context",
        )

    sources = [_source_record(match) for match in matches]
    try:
        answer_llm = LLMClient(settings, LLMTask.QUERY_ANSWER)
        answer_payload = _generate_answer(answer_llm, question, matches, answer_mode, include_sources)
    except LLMUnavailableError as exc:
        return _llm_fallback(str(exc))

    return SmartQueryResult(
        answer=answer_payload["answer"],
        sources=sources if include_sources else [],
        searches=searches,
        confidence=answer_payload["confidence"],
    )


def _physical_collection_for_search_target(
    collection_name: str,
    search_target: SearchTarget,
) -> str:
    targets = {
        "chunks": chunks_collection,
        "chunks_with_metadata": chunks_with_metadata_collection,
        "group_summaries": group_summaries_collection,
        "document_summaries": document_summaries_collection,
    }
    try:
        return targets[search_target](collection_name)
    except KeyError as exc:
        raise ValueError(f"Invalid search_target: {search_target}") from exc


def _llm_fallback(message: str) -> SmartQueryError:
    return SmartQueryError(
        error="LLM provider unavailable",
        fallback="search_collection",
        message=message,
    )


def _search_limit(requested: int, configured: int) -> int:
    return max(1, min(requested, configured))


def _plan_searches(
    llm: LLMClient,
    question: str,
    query_mode: QueryMode,
    max_searches: int,
) -> list[dict[str, Any]]:
    if query_mode == "fast":
        return _default_planned_searches(question, query_mode, 1)

    schema = {
        "type": "object",
        "properties": {
            "searches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "target": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["query", "target"],
                },
            }
        },
        "required": ["searches"],
    }
    response = _generate_json_with_retries(
        llm,
        [
            {
                "role": "system",
                "content": (
                    "Plan bounded semantic searches for a Chroma-backed RAG system. "
                    "Return JSON only. Use only these targets: chunks, chunks_with_metadata, "
                    "group_summaries, document_summaries."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Mode: {query_mode}\n"
                    f"Maximum searches: {max_searches}"
                ),
            },
        ],
        schema,
        "Return exactly one JSON object with a searches array. Do not return a list, prose, markdown, or code fences.",
    )
    planned = _planned_searches_from_response(response, max_searches)
    if planned:
        return planned
    return _default_planned_searches(question, query_mode, max_searches)


def _planned_searches_from_response(response: dict[str, Any], max_searches: int) -> list[dict[str, Any]]:
    raw_searches = response.get("searches")
    if not isinstance(raw_searches, list):
        return []
    planned: list[dict[str, Any]] = []
    for item in raw_searches:
        if not isinstance(item, dict):
            continue
        query = item.get("query")
        target = item.get("target", "chunks_with_metadata")
        if not isinstance(query, str) or not query.strip() or not _valid_search_target(target):
            continue
        reason = item.get("reason", "")
        planned.append(
            {
                "query": query.strip(),
                "target": target,
                "reason": reason if isinstance(reason, str) else "",
            }
        )
        if len(planned) == max_searches:
            break
    return planned


def _default_planned_searches(
    question: str,
    query_mode: QueryMode,
    max_searches: int,
) -> list[dict[str, Any]]:
    if query_mode == "summary_first":
        searches = [
            ("document_summaries", "Find document-level context for the question."),
            ("group_summaries", "Find relevant sections before chunk retrieval."),
            ("chunks_with_metadata", "Find detailed supporting chunks."),
        ]
    elif query_mode == "deep":
        searches = [
            ("document_summaries", "Find broad document-level context."),
            ("group_summaries", "Find relevant section summaries."),
            ("chunks_with_metadata", "Find detailed supporting chunks."),
        ]
    else:
        searches = [("chunks_with_metadata", "Find relevant contextualized chunks.")]
    return [
        {"query": question, "target": target, "reason": reason}
        for target, reason in searches[:max_searches]
    ]


def _valid_search_target(value: Any) -> bool:
    return value in {
        "chunks",
        "chunks_with_metadata",
        "group_summaries",
        "document_summaries",
    }


def _distance_sort_key(distance: float | None) -> float:
    return float("inf") if distance is None else distance


def _limit_context_matches(matches: list[Any], max_tokens: int) -> list[Any]:
    limited: list[Any] = []
    used_tokens = 0
    for match in matches:
        token_count = max(1, len(match.text) // 4)
        if limited and used_tokens + token_count > max_tokens:
            break
        limited.append(match)
        used_tokens += token_count
    return limited


def _source_record(match: Any) -> SourceRecord:
    metadata = match.metadata or {}
    text_preview = " ".join(match.text.split())[:240]
    return SourceRecord(
        chunk_id=str(metadata.get("chunk_id") or match.id),
        document_id=str(metadata.get("document_id") or metadata.get("doc_id") or ""),
        title=str(metadata.get("title") or metadata.get("group_title") or ""),
        group_path=str(metadata.get("group_path") or ""),
        source_path=str(metadata.get("source_path") or ""),
        text_preview=text_preview,
    )


def _format_context(matches: list[Any]) -> str:
    blocks: list[str] = []
    for index, match in enumerate(matches, start=1):
        metadata = match.metadata or {}
        blocks.append(
            "\n".join(
                [
                    f"[SOURCE {index}]",
                    f"chunk_id: {metadata.get('chunk_id') or match.id}",
                    f"document_id: {metadata.get('document_id') or metadata.get('doc_id') or ''}",
                    f"title: {metadata.get('title') or metadata.get('group_title') or ''}",
                    f"group_path: {metadata.get('group_path') or ''}",
                    f"source_path: {metadata.get('source_path') or ''}",
                    "text:",
                    match.text,
                ]
            )
        )
    return "\n\n".join(blocks)


def _generate_answer(
    llm: LLMClient,
    question: str,
    matches: list[Any],
    answer_mode: AnswerMode,
    include_sources: bool,
) -> dict[str, Any]:
    source_instruction = (
        "Include source references like [SOURCE 1] where useful."
        if include_sources
        else "Do not include source references in the answer text."
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer using only the supplied context. If the context is incomplete, "
                "say so clearly. Return JSON with answer and confidence. Confidence must be "
                "one of high, medium, low, insufficient_context."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n"
                f"Answer mode: {answer_mode}\n"
                f"{source_instruction}\n\n"
                f"Context:\n{_format_context(matches)}"
            ),
        },
    ]
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "string"},
        },
        "required": ["answer", "confidence"],
    }
    last_error: LLMUnavailableError | None = None
    for attempt in range(SMART_QUERY_LLM_MAX_ATTEMPTS):
        try:
            response = llm.generate_json(messages, schema)
            answer = response.get("answer")
            confidence = response.get("confidence", "medium")
            if not isinstance(answer, str) or not answer.strip():
                raise LLMUnavailableError("LLM did not return an answer")
            if confidence not in {"high", "medium", "low", "insufficient_context"}:
                confidence = "medium"
            return {"answer": answer.strip(), "confidence": confidence}
        except LLMUnavailableError as exc:
            if not _retryable_llm_response_error(exc) or attempt == SMART_QUERY_LLM_MAX_ATTEMPTS - 1:
                raise
            last_error = exc
            messages = _messages_with_json_retry_instruction(
                messages,
                (
                    f"Previous response was invalid: {exc}. Return exactly one JSON object "
                    "with string fields answer and confidence. Do not return a list, prose, "
                    "markdown, or code fences."
                ),
            )
    raise last_error or LLMUnavailableError("LLM did not return a valid answer")


def _generate_json_with_retries(
    llm: LLMClient,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    retry_instruction: str,
) -> dict[str, Any]:
    current_messages = messages
    for attempt in range(SMART_QUERY_LLM_MAX_ATTEMPTS):
        try:
            return llm.generate_json(current_messages, schema)
        except LLMUnavailableError as exc:
            if not _retryable_llm_response_error(exc) or attempt == SMART_QUERY_LLM_MAX_ATTEMPTS - 1:
                raise
            current_messages = _messages_with_json_retry_instruction(
                current_messages,
                f"Previous response was invalid: {exc}. {retry_instruction}",
            )
    raise LLMUnavailableError("LLM did not return valid JSON")


def _retryable_llm_response_error(error: LLMUnavailableError) -> bool:
    message = str(error)
    return (
        "invalid JSON" in message
        or "JSON response must be an object" in message
        or "did not return an answer" in message
    )


def _messages_with_json_retry_instruction(
    messages: list[dict[str, str]],
    instruction: str,
) -> list[dict[str, str]]:
    return [
        *messages,
        {
            "role": "user",
            "content": instruction,
        },
    ]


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
    document_enrichment = _enrich_ingest_metadata(doc_metadata, groups, chunks, mode)
    chunk_enrichments = _enrich_chunks_metadata(doc_metadata, chunks)
    groups_by_id = {group["group_id"]: group for group in groups}

    chunk_ids: list[str] = []
    chunk_documents: list[str] = []
    contextual_chunk_documents: list[str] = []
    chunk_metadatas: list[dict[str, Any]] = []

    for index, (chunk_text_value, chunk_metadata) in enumerate(chunks):
        group = groups_by_id[
            _group_id_for_chunk(document_id, index, chunk_metadata, mode, chunk_text_value)
        ]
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
            "group_summary": group.get("summary", ""),
            "keywords": group.get("keywords", []),
            "group_tags": group.get("tags", []),
            "page_start": group.get("page_start", ""),
            "page_end": group.get("page_end", ""),
            "chunk_mode": mode.value,
        }
        _apply_chunk_enrichment_metadata(base_metadata, chunk_enrichments.get(index, {}))
        if group.get("tags") and "tags" not in user_metadata and "tags" not in chunk_metadata:
            base_metadata["tags"] = group["tags"]
        if mode is ChunkMode.HIERARCHICAL:
            base_metadata["chunker"] = "docling_hierarchical"
        chunk_ids.append(f"{document_id}::chunk_{index}")
        chunk_documents.append(chunk_text_value)
        contextual_chunk_documents.append(
            _contextual_chunk_text(chunk_text_value, doc_metadata, group)
        )
        chunk_metadatas.append(clean_metadata(base_metadata))

    store = get_store()
    chunks_ingested = store.upsert(
        chunks_collection(collection_name),
        chunk_ids,
        chunk_documents,
        chunk_metadatas,
    )
    store.upsert(
        chunks_with_metadata_collection(collection_name),
        chunk_ids,
        contextual_chunk_documents,
        chunk_metadatas,
    )
    _upsert_group_summaries(store, collection_name, document_id, groups)
    _upsert_document_summary(
        store,
        collection_name,
        document_id,
        doc_metadata,
        groups,
        document_enrichment,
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
        group_id = _group_id_for_chunk(document_id, index, chunk_metadata, mode, chunk_text_value)
        if group_id in groups:
            page_end = _metadata_value(chunk_metadata, "page_end", "page_no", "page")
            if page_end:
                groups[group_id]["page_end"] = page_end
            continue
        group_title = _group_title(
            chunk_metadata,
            _inferred_group_title(chunk_text_value, document_id),
        )
        group_path = _group_path(chunk_metadata, group_title, chunk_text_value)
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
    chunk_text_value: str = "",
) -> str:
    if mode is not ChunkMode.HIERARCHICAL:
        return f"{document_id}::group_0"
    group_key = _group_path(chunk_metadata, "", chunk_text_value)
    if not group_key:
        group_key = str(chunk_index)
    digest = hashlib.sha1(group_key.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}::group_{digest}"


def _group_title(chunk_metadata: dict[str, Any], default: str) -> str:
    value = _metadata_value(chunk_metadata, "group_title", "heading", "section", "title")
    if value:
        return value
    headings = _metadata_list(chunk_metadata.get("headings"))
    if headings:
        return headings[-1]
    return default


def _group_path(chunk_metadata: dict[str, Any], default: str, chunk_text_value: str = "") -> str:
    value = _metadata_value(chunk_metadata, "group_path", "heading", "section", "title")
    if value:
        return value
    headings = _metadata_list(chunk_metadata.get("headings"))
    if headings:
        return " > ".join(headings)
    inferred_title = _inferred_group_title(chunk_text_value, "")
    if inferred_title:
        return inferred_title
    return default


def _metadata_value(chunk_metadata: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = chunk_metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def _metadata_list(value: Any) -> list[str]:
    if isinstance(value, list | tuple):
        return [_metadata_label(item) for item in value if _metadata_label(item)]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _metadata_label(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "title", "name", "label"):
            item = value.get(key)
            if isinstance(item, str) and item.strip():
                return item.strip()
    return str(value).strip() if value not in (None, "") else ""


def _inferred_group_title(chunk_text_value: str, default: str) -> str:
    for line in chunk_text_value.splitlines():
        normalized = line.strip().strip("#").strip()
        if normalized:
            return normalized[:120]
    return default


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


def _enrich_ingest_metadata(
    doc_metadata: dict[str, Any],
    groups: list[dict[str, Any]],
    chunks: list[tuple[str, dict[str, Any]]],
    mode: ChunkMode,
) -> dict[str, Any]:
    fallback = _fallback_document_enrichment(groups)
    settings = get_settings()
    if not settings.llm_ingest_enrichment_enabled:
        return fallback
    if settings.llm_provider.strip().lower() == "none":
        return fallback
    try:
        group_llm = LLMClient(settings, LLMTask.GROUP_ENRICHMENT)
        document_llm = LLMClient(settings, LLMTask.DOCUMENT_ENRICHMENT)
    except LLMUnavailableError as exc:
        logger.info("Skipping LLM ingest enrichment: %s", exc)
        return fallback

    chunk_texts_by_group = _chunk_texts_by_group(doc_metadata["document_id"], chunks, mode)
    for group in groups:
        text = "\n\n".join(chunk_texts_by_group.get(group["group_id"], []))
        try:
            payload = _generate_group_enrichment(group_llm, doc_metadata, group, text)
        except LLMUnavailableError as exc:
            logger.info("Skipping LLM group enrichment for %s: %s", group["group_id"], exc)
            continue
        _apply_group_enrichment(group, payload)

    try:
        return _validated_document_enrichment(
            _generate_document_enrichment(document_llm, doc_metadata, groups),
            fallback,
        )
    except LLMUnavailableError as exc:
        logger.info("Skipping LLM document enrichment for %s: %s", doc_metadata["document_id"], exc)
        return _fallback_document_enrichment(groups)


def _chunk_texts_by_group(
    document_id: str,
    chunks: list[tuple[str, dict[str, Any]]],
    mode: ChunkMode,
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for index, (chunk_text_value, chunk_metadata) in enumerate(chunks):
        group_id = _group_id_for_chunk(document_id, index, chunk_metadata, mode, chunk_text_value)
        grouped.setdefault(group_id, []).append(chunk_text_value)
    return grouped


def _enrich_chunks_metadata(
    doc_metadata: dict[str, Any],
    chunks: list[tuple[str, dict[str, Any]]],
) -> dict[int, dict[str, Any]]:
    settings = get_settings()
    if not settings.llm_ingest_enrichment_enabled:
        return {}
    if settings.llm_provider.strip().lower() == "none":
        return {}
    try:
        llm = LLMClient(settings, LLMTask.CHUNK_ENRICHMENT)
    except LLMUnavailableError as exc:
        logger.info("Skipping LLM chunk enrichment: %s", exc)
        return {}

    batch_size = max(
        1,
        int(getattr(settings, "ingestion_llm_batch_size", DEFAULT_INGESTION_LLM_BATCH_SIZE)),
    )
    max_workers = max(
        1,
        int(
            getattr(
                settings,
                "ingestion_max_concurrent_fast_llm_calls",
                DEFAULT_INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS,
            )
        ),
    )
    batches = [
        (offset, chunks[offset : offset + batch_size])
        for offset in range(0, len(chunks), batch_size)
    ]
    if max_workers == 1 or len(batches) <= 1:
        return _enrich_chunk_batches(llm, doc_metadata, batches)

    enrichments: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_generate_chunk_enrichment_batch, llm, doc_metadata, offset, batch)
            for offset, batch in batches
        ]
        for future in as_completed(futures):
            try:
                enrichments.update(future.result())
            except LLMUnavailableError as exc:
                logger.info("Skipping LLM chunk enrichment batch: %s", exc)
    return enrichments


def _enrich_chunk_batches(
    llm: LLMClient,
    doc_metadata: dict[str, Any],
    batches: list[tuple[int, list[tuple[str, dict[str, Any]]]]],
) -> dict[int, dict[str, Any]]:
    enrichments: dict[int, dict[str, Any]] = {}
    for offset, batch in batches:
        try:
            enrichments.update(_generate_chunk_enrichment_batch(llm, doc_metadata, offset, batch))
        except LLMUnavailableError as exc:
            logger.info("Skipping LLM chunk enrichment batch: %s", exc)
    return enrichments


def _generate_chunk_enrichment_batch(
    llm: LLMClient,
    doc_metadata: dict[str, Any],
    offset: int,
    batch: list[tuple[str, dict[str, Any]]],
) -> dict[int, dict[str, Any]]:
    chunk_blocks = []
    for batch_index, (chunk_text_value, chunk_metadata) in enumerate(batch):
        chunk_blocks.append(
            "\n".join(
                [
                    f"[CHUNK {batch_index}]",
                    f"Existing title: {_metadata_value(chunk_metadata, 'title', 'heading', 'section')}",
                    f"Text: {_bounded_text(chunk_text_value, 2000)}",
                ]
            )
        )
    payload = llm.generate_json(
        [
            {
                "role": "system",
                "content": (
                    "Create concise retrieval metadata for each ingested chunk. "
                    "Return JSON only with a chunks array. Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document title: {doc_metadata.get('title', '')}\n"
                    f"Source path: {doc_metadata.get('source_path', '')}\n\n"
                    f"Chunks:\n{chr(10).join(chunk_blocks)}"
                ),
            },
        ],
        {
            "type": "object",
            "properties": {
                "chunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "title": {"type": "string"},
                            "description": {"type": "string"},
                            "keywords": {"type": "array", "items": {"type": "string"}},
                            "topics": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["index", "title", "description"],
                    },
                }
            },
            "required": ["chunks"],
        },
    )
    return _validated_chunk_enrichment_batch(payload, offset, len(batch))


def _validated_chunk_enrichment_batch(
    payload: dict[str, Any],
    offset: int,
    batch_count: int,
) -> dict[int, dict[str, Any]]:
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list):
        raise LLMUnavailableError("LLM chunk enrichment response must include chunks")
    enrichments: dict[int, dict[str, Any]] = {}
    for item in raw_chunks:
        if not isinstance(item, dict):
            continue
        raw_index = item.get("index")
        if not isinstance(raw_index, int) or raw_index < 0 or raw_index >= batch_count:
            continue
        enrichment = {
            "chunk_title": _validated_text(item.get("title")),
            "chunk_description": _validated_text(item.get("description")),
            "chunk_keywords": _validated_list(item.get("keywords")),
            "chunk_topics": _validated_list(item.get("topics")),
        }
        enrichments[offset + raw_index] = {
            key: value for key, value in enrichment.items() if value
        }
    return enrichments


def _apply_chunk_enrichment_metadata(
    metadata: dict[str, Any],
    enrichment: dict[str, Any],
) -> None:
    for key in ("chunk_title", "chunk_description", "chunk_keywords", "chunk_topics"):
        value = enrichment.get(key)
        if value and key not in metadata:
            metadata[key] = value


def _generate_group_enrichment(
    llm: LLMClient,
    doc_metadata: dict[str, Any],
    group: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    return llm.generate_json(
        [
            {
                "role": "system",
                "content": (
                    "Create grounded retrieval metadata for one ingested document section. "
                    "Return JSON only with summary, keywords, and tags. Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document title: {doc_metadata.get('title', '')}\n"
                    f"Source path: {doc_metadata.get('source_path', '')}\n"
                    f"Group title: {group.get('group_title', '')}\n"
                    f"Group path: {group.get('group_path', '')}\n\n"
                    f"Text:\n{_bounded_text(text)}"
                ),
            },
        ],
        {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "keywords": {"type": "array", "items": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "keywords"],
        },
    )


def _generate_document_enrichment(
    llm: LLMClient,
    doc_metadata: dict[str, Any],
    groups: list[dict[str, Any]],
) -> dict[str, Any]:
    group_context = "\n".join(
        f"- {group['group_path']}: {group.get('summary', '')}" for group in groups
    )
    return llm.generate_json(
        [
            {
                "role": "system",
                "content": (
                    "Create grounded retrieval metadata for one ingested document. "
                    "Return JSON only with summary, main_topics, and tags. Do not invent facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document title: {doc_metadata.get('title', '')}\n"
                    f"Source type: {doc_metadata.get('source_type', '')}\n"
                    f"Source path: {doc_metadata.get('source_path', '')}\n\n"
                    f"Group summaries:\n{_bounded_text(group_context)}"
                ),
            },
        ],
        {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "main_topics": {"type": "array", "items": {"type": "string"}},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "main_topics"],
        },
    )


def _apply_group_enrichment(group: dict[str, Any], payload: dict[str, Any]) -> None:
    summary = _validated_text(payload.get("summary"))
    if summary:
        group["summary"] = summary
    keywords = _validated_list(payload.get("keywords"))
    if keywords:
        group["keywords"] = keywords
    tags = _validated_list(payload.get("tags"))
    if tags:
        group["tags"] = tags


def _validated_document_enrichment(
    payload: dict[str, Any],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    summary = _validated_text(payload.get("summary")) or fallback["summary"]
    main_topics = _validated_list(payload.get("main_topics")) or fallback["main_topics"]
    tags = _validated_list(payload.get("tags")) or fallback.get("tags", [])
    return {"summary": summary, "main_topics": main_topics, "tags": tags}


def _fallback_document_enrichment(groups: list[dict[str, Any]]) -> dict[str, Any]:
    main_topics = _keywords(" ".join(str(group["group_path"]) for group in groups))
    summary = " ".join(str(group["summary"]) for group in groups if group["summary"])
    return {
        "summary": _summary_excerpt(summary),
        "main_topics": main_topics,
        "tags": [],
    }


def _validated_text(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return ""


def _validated_list(value: Any) -> list[str]:
    if not isinstance(value, list | tuple):
        return []
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            continue
        normalized = item.strip()
        if normalized not in items:
            items.append(normalized)
        if len(items) == ENRICHMENT_LIST_MAX_ITEMS:
            break
    return items


def _bounded_text(text: str, max_chars: int = ENRICHMENT_TEXT_MAX_CHARS) -> str:
    normalized = text.strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rsplit(" ", 1)[0]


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
                "summary": group.get("summary", ""),
                "keywords": group.get("keywords", []),
                "tags": group.get("tags", []),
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
    document_enrichment: dict[str, Any],
) -> None:
    main_topics = document_enrichment["main_topics"]
    summary = document_enrichment["summary"]
    tags = document_enrichment.get("tags", [])
    document = (
        f"Title: {doc_metadata.get('title', '')}\n"
        f"Summary: {summary}\n"
        f"Main topics: {', '.join(main_topics)}\n"
        f"Tags: {', '.join(tags)}"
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
                    "summary": summary,
                    "tags": tags,
                }
            )
        ],
    )


def _validate_hierarchical_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() not in HIERARCHICAL_FILE_EXTENSIONS:
        raise ValueError(f"Unsupported file type for hierarchical chunking: {path.suffix}")
