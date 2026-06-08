from pathlib import Path

from chroma_rag_mcp import service
from chroma_rag_mcp.docling_chunking import HierarchicalChunk
from chroma_rag_mcp.llm_client import LLMTask, LLMUnavailableError
from chroma_rag_mcp.schemas import QueryMatch, QueryResult, SmartQueryResult


class FakeStore:
    def __init__(self) -> None:
        self.upserts: list[tuple[str, list[str], list[str], list[dict[str, object]]]] = []
        self.deleted_documents: list[tuple[str, str]] = []
        self.deleted_collections: list[str] = []
        self.collections = [
            "docs__chunks",
            "docs__chunks_with_metadata",
            "docs__group_summaries",
            "docs__document_summaries",
            "other__chunks",
        ]
        self.counted_collections: list[str] = []
        self.queried_collections: list[str] = []

    def upsert(
        self,
        collection_name: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, object]],
    ) -> int:
        self.upserts.append((collection_name, ids, documents, metadatas))
        return len(ids)

    def query(
        self,
        collection_name: str,
        query: str,
        n_results: int,
        where: dict[str, object] | None = None,
    ) -> QueryResult:
        self.queried_collections.append(collection_name)
        return QueryResult(collection_name=collection_name, query=query, matches=[])

    def list_collections(self) -> list[str]:
        return self.collections

    def count(self, collection_name: str) -> int:
        self.counted_collections.append(collection_name)
        return 3

    def delete_document(self, collection_name: str, document_id: str) -> bool:
        self.deleted_documents.append((collection_name, document_id))
        return True

    def delete_collection(self, collection_name: str) -> str:
        self.deleted_collections.append(collection_name)
        return collection_name


class FakeIngestSettings:
    default_chunk_size = 1000
    default_chunk_overlap = 150
    llm_ingest_enrichment_enabled = False
    llm_provider = "none"
    llm_model = "test-model"
    llm_base_url = "http://localhost:11434"
    llm_api_key = ""


def test_ingest_text_builds_stable_chunk_ids(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)

    result = service.ingest_text("docs", "note", "abcdef", chunk_size=4, chunk_overlap=2)

    assert result.chunks_ingested == 2
    assert result.collection_name == "docs"
    assert fake.upserts[0][0] == "docs__chunks"
    assert fake.upserts[0][1] == ["note::chunk_0", "note::chunk_1"]
    assert fake.upserts[0][2] == ["abcd", "cdef"]
    assert fake.upserts[1][0] == "docs__chunks_with_metadata"
    assert "Content:\nabcd" in fake.upserts[1][2][0]
    assert fake.upserts[0][3][0]["document_id"] == "note"
    assert fake.upserts[0][3][0]["doc_id"] == "note"
    assert fake.upserts[0][3][0]["collection_id"] == "docs"
    assert fake.upserts[0][3][0]["chunk_count"] == 2
    assert {upsert[0] for upsert in fake.upserts} == {
        "docs__chunks",
        "docs__chunks_with_metadata",
        "docs__group_summaries",
        "docs__document_summaries",
    }


def test_ingest_text_supports_hierarchical_mode(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(
        service,
        "hierarchical_chunks_from_text",
        lambda text, name: [HierarchicalChunk("smart chunk", {"heading": "Title"})],
    )

    result = service.ingest_text("docs", "note", "# Title", chunk_mode="hierarchical")

    assert result.chunks_ingested == 1
    assert fake.upserts[0][2] == ["smart chunk"]
    assert "Content:\nsmart chunk" in fake.upserts[1][2][0]
    assert fake.upserts[0][3][0]["chunk_mode"] == "hierarchical"
    assert fake.upserts[0][3][0]["chunker"] == "docling_hierarchical"
    assert fake.upserts[0][3][0]["heading"] == "Title"
    assert fake.upserts[0][3][0]["group_title"] == "Title"


def test_hierarchical_group_path_falls_back_to_chunk_text(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(
        service,
        "hierarchical_chunks_from_text",
        lambda text, name: [HierarchicalChunk("Real Section\nBody text", {})],
    )

    service.ingest_text("docs", "note", "Body text", chunk_mode="hierarchical")

    assert fake.upserts[0][3][0]["group_title"] == "Real Section"
    assert fake.upserts[0][3][0]["group_path"] == "Real Section"
    assert "Group path: Real Section" in fake.upserts[1][2][0]


def test_hierarchical_group_path_supports_structured_headings(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(
        service,
        "hierarchical_chunks_from_text",
        lambda text, name: [
            HierarchicalChunk(
                "ignored fallback",
                {"headings": [{"text": "Chapter"}, {"text": "Part"}]},
            )
        ],
    )

    service.ingest_text("docs", "note", "Body text", chunk_mode="hierarchical")

    assert fake.upserts[0][3][0]["group_title"] == "Part"
    assert fake.upserts[0][3][0]["group_path"] == "Chapter > Part"


def test_ingest_file_defaults_to_hierarchical(tmp_path: Path, monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(
        service,
        "hierarchical_chunks_from_file",
        lambda path: [HierarchicalChunk("file chunk", {"section": "Intro"})],
    )
    file = tmp_path / "paper.pdf"
    file.write_text("not a real pdf for this mocked test", encoding="utf-8")

    result = service.ingest_file("docs", str(file))

    assert result.chunks_ingested == 1
    assert result.collection_name == "docs"
    assert fake.upserts[0][1] == ["paper::chunk_0"]
    assert fake.upserts[0][2] == ["file chunk"]
    assert "Content:\nfile chunk" in fake.upserts[1][2][0]
    assert fake.upserts[0][3][0]["chunk_mode"] == "hierarchical"


def test_ingest_file_character_mode_preserves_character_chunking(
    tmp_path: Path, monkeypatch
) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    file = tmp_path / "note.md"
    file.write_text("abcdef", encoding="utf-8")

    result = service.ingest_file(
        "docs",
        str(file),
        chunk_size=4,
        chunk_overlap=2,
        chunk_mode="character",
    )

    assert result.chunks_ingested == 2
    assert fake.upserts[0][1] == ["note::chunk_0", "note::chunk_1"]
    assert fake.upserts[0][3][0]["chunk_mode"] == "character"


def test_ingest_jsonl_skips_invalid_rows(tmp_path: Path, monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    file = tmp_path / "data.jsonl"
    file.write_text(
        "\n".join(
            [
                '{"id": "a", "text": "hello", "tags": ["one", "two"]}',
                '{"id": "b", "text": ""}',
                '{"id": "c"}',
                'not json',
            ]
        ),
        encoding="utf-8",
    )

    result = service.ingest_jsonl(
        "corpus",
        str(file),
        text_field="text",
        id_field="id",
        metadata_fields=["tags"],
        chunk_size=0,
        chunk_overlap=0,
    )

    assert result.rows_read == 4
    assert result.rows_skipped == 3
    assert result.documents_ingested == 1
    assert result.chunks_ingested == 1
    assert fake.upserts[0][0] == "corpus__chunks"
    assert fake.upserts[1][0] == "corpus__chunks_with_metadata"
    assert fake.upserts[0][1] == ["a::chunk_0"]
    assert fake.upserts[0][2] == ["hello"]
    assert "Content:\nhello" in fake.upserts[1][2][0]
    assert fake.upserts[0][3][0]["tags"] == "one,two"
    assert fake.upserts[0][3][0]["chunk_mode"] == "none"


def test_ingest_enrichment_enabled_uses_llm_metadata(monkeypatch) -> None:
    fake = FakeStore()

    class EnabledSettings(FakeIngestSettings):
        llm_ingest_enrichment_enabled = True
        llm_provider = "ollama"

    class FakeLLM:
        tasks: list[LLMTask | None] = []

        def __init__(self, settings, task=None) -> None:
            self.task = task
            FakeLLM.tasks.append(task)

        def generate_json(self, messages, schema):
            if self.task is LLMTask.CHUNK_ENRICHMENT:
                return {
                    "chunks": [
                        {
                            "index": 0,
                            "title": "Generated chunk title",
                            "description": "Generated chunk description.",
                            "keywords": ["chunk"],
                            "topics": ["retrieval"],
                        }
                    ]
                }
            if self.task is LLMTask.GROUP_ENRICHMENT:
                return {
                    "summary": "Generated group summary.",
                    "keywords": ["retrieval", "chroma"],
                    "tags": ["rag", "local"],
                }
            return {
                "summary": "Generated document summary.",
                "main_topics": ["smart query", "ingest enrichment"],
                "tags": ["knowledge-base"],
            }

    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(service, "get_settings", lambda: EnabledSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)

    service.ingest_text(
        "docs",
        "note",
        "RAG stores chunks so smart query can retrieve grounded context.",
        chunk_mode="none",
    )

    assert fake.upserts[0][2] == [
        "RAG stores chunks so smart query can retrieve grounded context."
    ]
    assert fake.upserts[0][3][0]["chunk_title"] == "Generated chunk title"
    assert fake.upserts[0][3][0]["chunk_description"] == "Generated chunk description."
    assert fake.upserts[0][3][0]["chunk_keywords"] == "chunk"
    assert fake.upserts[0][3][0]["chunk_topics"] == "retrieval"
    assert "Generated group summary." in fake.upserts[1][2][0]
    assert "Keywords: retrieval, chroma" in fake.upserts[1][2][0]
    assert "Generated group summary." in fake.upserts[2][2][0]
    assert fake.upserts[2][3][0]["keywords"] == "retrieval,chroma"
    assert fake.upserts[2][3][0]["tags"] == "rag,local"
    assert "Generated document summary." in fake.upserts[3][2][0]
    assert "smart query, ingest enrichment" in fake.upserts[3][2][0]
    assert fake.upserts[3][3][0]["main_topics"] == "smart query,ingest enrichment"
    assert fake.upserts[3][3][0]["tags"] == "knowledge-base"
    assert FakeLLM.tasks == [
        LLMTask.GROUP_ENRICHMENT,
        LLMTask.DOCUMENT_ENRICHMENT,
        LLMTask.CHUNK_ENRICHMENT,
    ]


def test_ingest_enrichment_disabled_keeps_fallback_metadata(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(service, "get_settings", lambda: FakeIngestSettings())

    service.ingest_text("docs", "note", "Fallback summary text.", chunk_mode="none")

    assert "Group summary: Fallback summary text." in fake.upserts[1][2][0]
    assert "Generated" not in fake.upserts[2][2][0]
    assert "Summary: Fallback summary text." in fake.upserts[3][2][0]


def test_chunk_enrichment_does_not_overwrite_existing_metadata(monkeypatch) -> None:
    fake = FakeStore()

    class EnabledSettings(FakeIngestSettings):
        llm_ingest_enrichment_enabled = True
        llm_provider = "ollama"

    class FakeLLM:
        def __init__(self, settings, task=None) -> None:
            self.task = task

        def generate_json(self, messages, schema):
            if self.task is LLMTask.CHUNK_ENRICHMENT:
                return {
                    "chunks": [
                        {
                            "index": 0,
                            "title": "Generated title",
                            "description": "Generated description.",
                            "keywords": ["generated"],
                            "topics": ["generated topic"],
                        }
                    ]
                }
            if self.task is LLMTask.GROUP_ENRICHMENT:
                return {"summary": "Group.", "keywords": ["group"], "tags": []}
            return {"summary": "Document.", "main_topics": ["topic"], "tags": []}

    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(service, "get_settings", lambda: EnabledSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)

    service.ingest_text(
        "docs",
        "note",
        "Existing metadata should win.",
        metadata={
            "chunk_title": "Existing title",
            "chunk_description": "Existing description.",
        },
        chunk_mode="none",
    )

    metadata = fake.upserts[0][3][0]
    assert metadata["chunk_title"] == "Existing title"
    assert metadata["chunk_description"] == "Existing description."
    assert metadata["chunk_keywords"] == "generated"
    assert metadata["chunk_topics"] == "generated topic"


def test_chunk_enrichment_failure_keeps_ingest_successful(monkeypatch) -> None:
    fake = FakeStore()

    class EnabledSettings(FakeIngestSettings):
        llm_ingest_enrichment_enabled = True
        llm_provider = "ollama"

    class FakeLLM:
        def __init__(self, settings, task=None) -> None:
            self.task = task

        def generate_json(self, messages, schema):
            if self.task is LLMTask.CHUNK_ENRICHMENT:
                raise LLMUnavailableError("chunk model offline")
            if self.task is LLMTask.GROUP_ENRICHMENT:
                return {"summary": "Group.", "keywords": ["group"], "tags": []}
            return {"summary": "Document.", "main_topics": ["topic"], "tags": []}

    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(service, "get_settings", lambda: EnabledSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)

    result = service.ingest_text("docs", "note", "Chunk enrichment can fail.", chunk_mode="none")

    assert result.chunks_ingested == 1
    assert "chunk_title" not in fake.upserts[0][3][0]
    assert "Summary: Document." in fake.upserts[3][2][0]


def test_ingest_enrichment_falls_back_when_llm_unavailable(monkeypatch) -> None:
    fake = FakeStore()

    class EnabledSettings(FakeIngestSettings):
        llm_ingest_enrichment_enabled = True
        llm_provider = "ollama"

    class BrokenLLM:
        def __init__(self, settings, task=None) -> None:
            raise LLMUnavailableError("offline")

    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(service, "get_settings", lambda: EnabledSettings())
    monkeypatch.setattr(service, "LLMClient", BrokenLLM)

    service.ingest_text("docs", "note", "Fallback summary text.", chunk_mode="none")

    assert "Group summary: Fallback summary text." in fake.upserts[1][2][0]
    assert "Summary: Fallback summary text." in fake.upserts[3][2][0]


def test_ingest_jsonl_supports_hierarchical_mode(tmp_path: Path, monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    monkeypatch.setattr(
        service,
        "hierarchical_chunks_from_text",
        lambda text, name: [HierarchicalChunk("jsonl chunk", {"heading": name})],
    )
    file = tmp_path / "data.jsonl"
    file.write_text('{"id": "a", "text": "# Title"}\n', encoding="utf-8")

    result = service.ingest_jsonl(
        "corpus",
        str(file),
        text_field="text",
        id_field="id",
        chunk_mode="hierarchical",
    )

    assert result.chunks_ingested == 1
    assert fake.upserts[0][2] == ["jsonl chunk"]
    assert "Content:\njsonl chunk" in fake.upserts[1][2][0]
    assert fake.upserts[0][3][0]["chunk_mode"] == "hierarchical"


def test_invalid_chunk_mode_raises() -> None:
    try:
        service.ingest_text("docs", "note", "text", chunk_mode="bad")
    except ValueError as exc:
        assert "Invalid chunk_mode" in str(exc)
    else:
        raise AssertionError("Expected invalid chunk mode to raise")


def test_ingest_jsonl_reports_progress(tmp_path: Path, monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)
    file = tmp_path / "data.jsonl"
    file.write_text('{"id": "a", "text": "hello"}\nnot json\n', encoding="utf-8")
    progress: list[tuple[int, int]] = []

    service.ingest_jsonl(
        "corpus",
        str(file),
        text_field="text",
        id_field="id",
        chunk_size=0,
        chunk_overlap=0,
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert progress == [(0, 2), (1, 2), (2, 2)]


def test_search_collection_supports_all_targets(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)

    assert service.search_collection("docs", "hello").results == []
    assert service.search_collection("docs", "hello", search_target="chunks").results == []
    assert service.search_collection("docs", "hello", search_target="group_summaries").results == []
    assert service.search_collection("docs", "hello", search_target="document_summaries").results == []

    assert fake.queried_collections == [
        "docs__chunks_with_metadata",
        "docs__chunks",
        "docs__group_summaries",
        "docs__document_summaries",
    ]


def test_query_collection_remains_deprecated_alias(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_search_collection(*args, **kwargs):
        calls.append(args)
        return service.SearchResult(
            collection_name="docs",
            query="hello",
            search_target="chunks_with_metadata",
            results=[],
        )

    monkeypatch.setattr(service, "search_collection", fake_search_collection)

    result = service.query_collection("docs", "hello", 2, {"kind": "chunk"})

    assert result.matches == []
    assert calls == [("docs", "hello", 2, {"kind": "chunk"})]


def test_ask_collection_disabled_returns_fallback(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = False
        llm_provider = "none"
        smart_query_max_searches = 3
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())

    result = service.ask_collection("docs", "What is RAG?")

    assert result.error == "LLM provider unavailable"
    assert result.fallback == "search_collection"


def test_ask_collection_provider_none_returns_fallback(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = True
        llm_provider = "none"
        smart_query_max_searches = 3
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())

    result = service.ask_collection("docs", "What is RAG?")

    assert result.error == "LLM provider unavailable"
    assert result.fallback == "search_collection"


def test_ask_collection_no_results_returns_insufficient_context(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = True
        llm_provider = "ollama"
        smart_query_max_searches = 3
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    class FakeLLM:
        tasks: list[LLMTask | None] = []

        def __init__(self, settings, task=None) -> None:
            FakeLLM.tasks.append(task)
            pass

        def generate_json(self, messages, schema):
            return {"searches": [{"query": "rag", "target": "chunks_with_metadata"}]}

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)
    monkeypatch.setattr(
        service,
        "search_collection",
        lambda *args, **kwargs: service.SearchResult(
            collection_name="docs",
            query="rag",
            search_target="chunks_with_metadata",
            results=[],
        ),
    )

    result = service.ask_collection("docs", "What is RAG?")

    assert isinstance(result, SmartQueryResult)
    assert result.confidence == "insufficient_context"
    assert result.sources == []
    assert FakeLLM.tasks == [LLMTask.QUERY_PLANNER]


def test_ask_collection_caps_deduplicates_and_returns_sources(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = True
        llm_provider = "ollama"
        smart_query_max_searches = 2
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    class FakeLLM:
        tasks: list[LLMTask | None] = []

        def __init__(self, settings, task=None) -> None:
            FakeLLM.tasks.append(task)
            pass

        def generate_json(self, messages, schema):
            content = messages[-1]["content"]
            if "Maximum searches" in content:
                return {
                    "searches": [
                        {"query": "first", "target": "chunks_with_metadata", "reason": "one"},
                        {"query": "second", "target": "chunks_with_metadata", "reason": "two"},
                        {"query": "third", "target": "chunks_with_metadata", "reason": "three"},
                    ]
                }
            return {"answer": "Grounded answer.", "confidence": "high"}

    calls: list[str] = []

    def fake_search_collection(collection_name, query, n_results, where, search_target):
        calls.append(query)
        match = QueryMatch(
            id="chunk-1",
            text=f"text for {query}",
            metadata={
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "title": "Doc",
                "group_path": "Section",
                "source_path": "/tmp/doc.md",
            },
            distance=0.2 if query == "first" else 0.1,
        )
        return service.SearchResult(
            collection_name="docs",
            query=query,
            search_target="chunks_with_metadata",
            results=[match],
        )

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)
    monkeypatch.setattr(service, "search_collection", fake_search_collection)

    result = service.ask_collection("docs", "What is RAG?", max_searches=3)

    assert isinstance(result, SmartQueryResult)
    assert calls == ["first", "second"]
    assert result.answer == "Grounded answer."
    assert result.confidence == "high"
    assert len(result.sources) == 1
    assert result.sources[0].chunk_id == "chunk-1"
    assert [search.query for search in result.searches] == ["first", "second"]
    assert FakeLLM.tasks == [LLMTask.QUERY_PLANNER, LLMTask.QUERY_ANSWER]


def test_ask_collection_retries_invalid_planning_json(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = True
        llm_provider = "ollama"
        smart_query_max_searches = 3
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    class FakeLLM:
        calls = 0

        def __init__(self, settings, task=None) -> None:
            pass

        def generate_json(self, messages, schema):
            FakeLLM.calls += 1
            if FakeLLM.calls == 1:
                raise LLMUnavailableError("LLM JSON response must be an object")
            if "Maximum searches" in messages[1]["content"]:
                return {"searches": [{"query": "rag", "target": "chunks_with_metadata"}]}
            return {"answer": "Grounded answer.", "confidence": "medium"}

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)
    monkeypatch.setattr(
        service,
        "search_collection",
        lambda *args, **kwargs: service.SearchResult(
            collection_name="docs",
            query="rag",
            search_target="chunks_with_metadata",
            results=[QueryMatch(id="chunk-1", text="retrieved text", metadata={}, distance=0.1)],
        ),
    )

    result = service.ask_collection("docs", "What is RAG?")

    assert isinstance(result, SmartQueryResult)
    assert result.answer == "Grounded answer."
    assert FakeLLM.calls == 3


def test_ask_collection_retries_invalid_answer_json(monkeypatch) -> None:
    class FakeSettings:
        smart_query_enabled = True
        llm_provider = "ollama"
        smart_query_max_searches = 3
        smart_query_context_max_tokens = 12000
        smart_query_default_mode = "auto"

    class FakeLLM:
        answer_calls = 0

        def __init__(self, settings, task=None) -> None:
            pass

        def generate_json(self, messages, schema):
            if "Maximum searches" in messages[1]["content"]:
                return {"searches": [{"query": "rag", "target": "chunks_with_metadata"}]}
            FakeLLM.answer_calls += 1
            if FakeLLM.answer_calls == 1:
                raise LLMUnavailableError("LLM returned invalid JSON")
            return {"answer": "Grounded answer after retry.", "confidence": "high"}

    monkeypatch.setattr(service, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(service, "LLMClient", FakeLLM)
    monkeypatch.setattr(
        service,
        "search_collection",
        lambda *args, **kwargs: service.SearchResult(
            collection_name="docs",
            query="rag",
            search_target="chunks_with_metadata",
            results=[QueryMatch(id="chunk-1", text="retrieved text", metadata={}, distance=0.1)],
        ),
    )

    result = service.ask_collection("docs", "What is RAG?")

    assert isinstance(result, SmartQueryResult)
    assert result.answer == "Grounded answer after retry."
    assert result.confidence == "high"
    assert FakeLLM.answer_calls == 2


def test_query_list_count_and_delete_use_store(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)

    result = service.query_collection("docs", "hello")
    assert result.matches == []
    assert result.collection_name == "docs"
    assert fake.queried_collections == ["docs__chunks_with_metadata"]
    assert service.list_collections().collections == ["docs", "other"]
    assert service.collection_count("docs").count == 3
    assert fake.counted_collections == ["docs__chunks"]
    assert service.delete_document("docs", "note").deleted is True
    assert fake.deleted_documents == [
        ("docs__chunks", "note"),
        ("docs__chunks_with_metadata", "note"),
        ("docs__group_summaries", "note"),
        ("docs__document_summaries", "note"),
    ]
    assert service.delete_collection("docs").deleted == "docs"
    assert fake.deleted_collections == [
        "docs__chunks",
        "docs__chunks_with_metadata",
        "docs__group_summaries",
        "docs__document_summaries",
    ]
