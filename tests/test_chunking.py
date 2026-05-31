import pytest

from chroma_rag_mcp.chunking import ChunkMode, chunk_text, parse_chunk_mode


def test_chunk_text_with_overlap() -> None:
    assert chunk_text("abcdef", chunk_size=4, chunk_overlap=2) == ["abcd", "cdef"]


def test_chunk_text_disabled() -> None:
    assert chunk_text("abcdef", chunk_size=0, chunk_overlap=0) == ["abcdef"]


def test_chunk_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_text("abcdef", chunk_size=4, chunk_overlap=4)


def test_parse_chunk_mode() -> None:
    assert parse_chunk_mode("hierarchical", ChunkMode.CHARACTER) is ChunkMode.HIERARCHICAL
    assert parse_chunk_mode(None, ChunkMode.NONE) is ChunkMode.NONE
    with pytest.raises(ValueError, match="Invalid chunk_mode"):
        parse_chunk_mode("bad", ChunkMode.CHARACTER)
