from pathlib import Path

import pytest

from chroma_rag_mcp.chroma_inspector import ChromaInspector


def test_chroma_inspector_lists_and_reads_records(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    collection = inspector.client.get_or_create_collection(name="docs__chunks")
    collection.upsert(
        ids=["note::chunk_0"],
        documents=["hello world"],
        metadatas=[{"kind": "chunk", "source_name": "note.md"}],
    )

    assert inspector.list_collections()[0].name == "docs__chunks"
    assert inspector.list_collections()[0].count == 1

    records = inspector.get_records("docs__chunks")
    assert records[0].id == "note::chunk_0"
    assert records[0].document == "hello world"
    assert records[0].metadata["kind"] == "chunk"


def test_chroma_inspector_deletes_collection(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    inspector.client.get_or_create_collection(name="docs__chunks")

    inspector.delete_collection("docs__chunks")

    assert inspector.list_collections() == []


def test_chroma_inspector_groups_logical_partial_and_raw_collections(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    chunks = inspector.client.get_or_create_collection(name="docs__chunks")
    chunks.upsert(ids=["chunk"], documents=["hello"], metadatas=[{"kind": "chunk"}])
    inspector.client.get_or_create_collection(name="docs__group_summaries")
    inspector.client.get_or_create_collection(name="legacy")

    targets = inspector.list_collection_targets()

    assert [(target.name, target.kind, target.member_names, target.count) for target in targets] == [
        ("docs", "logical", ["docs__chunks", "docs__group_summaries"], 1),
        ("legacy", "raw", ["legacy"], 0),
    ]


def test_chroma_inspector_renames_logical_target_preserving_suffixes(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    inspector.client.get_or_create_collection(name="docs__chunks")
    inspector.client.get_or_create_collection(name="docs__document_summaries")
    target = inspector.list_collection_targets()[0]

    renames = inspector.rename_collection_target(target, "notes")

    assert renames == [
        ("docs__chunks", "notes__chunks"),
        ("docs__document_summaries", "notes__document_summaries"),
    ]
    assert [collection.name for collection in inspector.list_collections()] == [
        "notes__chunks",
        "notes__document_summaries",
    ]


def test_chroma_inspector_renames_raw_target_exactly(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    inspector.client.get_or_create_collection(name="legacy")
    target = inspector.list_collection_targets()[0]

    renames = inspector.rename_collection_target(target, "archive")

    assert renames == [("legacy", "archive")]
    assert [collection.name for collection in inspector.list_collections()] == ["archive"]


def test_chroma_inspector_rename_rejects_destination_collision(tmp_path: Path) -> None:
    inspector = ChromaInspector(path=tmp_path / "chroma")
    inspector.client.get_or_create_collection(name="docs__chunks")
    inspector.client.get_or_create_collection(name="notes__chunks")
    target = next(target for target in inspector.list_collection_targets() if target.name == "docs")

    with pytest.raises(ValueError, match="Destination collection already exists: notes__chunks"):
        inspector.plan_rename_collection_target(target, "notes")
