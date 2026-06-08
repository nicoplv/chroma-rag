from chroma_rag_mcp.collections import (
    chunks_collection,
    chunks_with_metadata_collection,
    document_summaries_collection,
    group_summaries_collection,
    logical_collection_name,
    logical_collection_names,
    physical_collections,
)


def test_physical_collection_names() -> None:
    assert chunks_collection("docs") == "docs__chunks"
    assert chunks_with_metadata_collection("docs") == "docs__chunks_with_metadata"
    assert group_summaries_collection("docs") == "docs__group_summaries"
    assert document_summaries_collection("docs") == "docs__document_summaries"
    assert physical_collections("docs") == [
        "docs__chunks",
        "docs__chunks_with_metadata",
        "docs__group_summaries",
        "docs__document_summaries",
    ]


def test_logical_collection_name_strips_only_known_suffixes() -> None:
    assert logical_collection_name("docs__chunks") == "docs"
    assert logical_collection_name("docs__chunks_with_metadata") == "docs"
    assert logical_collection_name("docs__group_summaries") == "docs"
    assert logical_collection_name("docs__document_summaries") == "docs"
    assert logical_collection_name("docs__metadata") == "docs__metadata"
    assert logical_collection_name("docs__unknown") == "docs__unknown"


def test_logical_collection_names_deduplicate_and_sort() -> None:
    assert logical_collection_names(
        [
            "zeta__chunks",
            "docs__chunks",
            "docs__chunks_with_metadata",
            "docs__group_summaries",
        ]
    ) == ["docs", "zeta"]
