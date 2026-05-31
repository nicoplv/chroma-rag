from chroma_rag_mcp.metadata import clean_metadata


def test_clean_metadata_converts_nested_values() -> None:
    assert clean_metadata(
        {
            "tags": ["rag", "local"],
            "nested": {"b": 2, "a": 1},
            "none": None,
            "ok": True,
        }
    ) == {
        "tags": "rag,local",
        "nested": '{"a": 1, "b": 2}',
        "ok": True,
    }
