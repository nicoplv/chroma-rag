from pathlib import Path

from chroma_rag_mcp import service
from chroma_rag_mcp.docling_chunking import HierarchicalChunk
from chroma_rag_mcp.schemas import QueryResult


class FakeStore:
    def __init__(self) -> None:
        self.upserts: list[tuple[str, list[str], list[str], list[dict[str, object]]]] = []
        self.deleted_documents: list[tuple[str, str]] = []
        self.deleted_collections: list[str] = []
        self.collections = [
            "docs__chunks",
            "docs__metadata",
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


def test_ingest_text_builds_stable_chunk_ids(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)

    result = service.ingest_text("docs", "note", "abcdef", chunk_size=4, chunk_overlap=2)

    assert result.chunks_ingested == 2
    assert result.collection_name == "docs"
    assert fake.upserts[0][0] == "docs__chunks"
    assert fake.upserts[0][1] == ["note::chunk_0", "note::chunk_1"]
    assert "Content:\nabcd" in fake.upserts[0][2][0]
    assert fake.upserts[0][3][0]["document_id"] == "note"
    assert fake.upserts[0][3][0]["doc_id"] == "note"
    assert fake.upserts[0][3][0]["collection_id"] == "docs"
    assert fake.upserts[0][3][0]["chunk_count"] == 2
    assert {upsert[0] for upsert in fake.upserts} == {
        "docs__chunks",
        "docs__group_summaries",
        "docs__document_summaries",
        "docs__metadata",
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
    assert "Content:\nsmart chunk" in fake.upserts[0][2][0]
    assert fake.upserts[0][3][0]["chunk_mode"] == "hierarchical"
    assert fake.upserts[0][3][0]["chunker"] == "docling_hierarchical"
    assert fake.upserts[0][3][0]["heading"] == "Title"
    assert fake.upserts[0][3][0]["group_title"] == "Title"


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
    assert "Content:\nfile chunk" in fake.upserts[0][2][0]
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
    assert fake.upserts[0][1] == ["a::chunk_0"]
    assert fake.upserts[0][3][0]["tags"] == "one,two"
    assert fake.upserts[0][3][0]["chunk_mode"] == "none"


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
    assert "Content:\njsonl chunk" in fake.upserts[0][2][0]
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


def test_query_list_count_and_delete_use_store(monkeypatch) -> None:
    fake = FakeStore()
    monkeypatch.setattr(service, "get_store", lambda: fake)

    result = service.query_collection("docs", "hello")
    assert result.matches == []
    assert result.collection_name == "docs"
    assert fake.queried_collections == ["docs__chunks"]
    assert service.list_collections().collections == ["docs", "other"]
    assert service.collection_count("docs").count == 3
    assert fake.counted_collections == ["docs__chunks"]
    assert service.delete_document("docs", "note").deleted is True
    assert fake.deleted_documents == [
        ("docs__chunks", "note"),
        ("docs__group_summaries", "note"),
        ("docs__document_summaries", "note"),
        ("docs__metadata", "note"),
    ]
    assert service.delete_collection("docs").deleted == "docs"
    assert fake.deleted_collections == [
        "docs__chunks",
        "docs__group_summaries",
        "docs__document_summaries",
        "docs__metadata",
    ]
