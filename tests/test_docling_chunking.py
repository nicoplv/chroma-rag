from pathlib import Path

from chroma_rag_mcp import docling_chunking
from chroma_rag_mcp.docling_chunking import HierarchicalChunk


def test_hierarchical_chunks_from_text_uses_temporary_markdown(monkeypatch) -> None:
    seen_paths: list[Path] = []

    def fake_chunks(source: Path) -> list[HierarchicalChunk]:
        seen_paths.append(source)
        assert source.exists()
        assert source.suffix == ".md"
        return [HierarchicalChunk(text="chunk", metadata={"heading": "Title"})]

    monkeypatch.setattr(docling_chunking, "_hierarchical_chunks_from_source", fake_chunks)

    chunks = docling_chunking.hierarchical_chunks_from_text("# Title", "note")

    assert chunks == [HierarchicalChunk(text="chunk", metadata={"heading": "Title"})]
    assert len(seen_paths) == 1
    assert not seen_paths[0].exists()


def test_hierarchical_chunks_from_file_reads_plain_text_as_markdown(
    tmp_path: Path, monkeypatch
) -> None:
    file = tmp_path / "note.txt"
    file.write_text("hello", encoding="utf-8")
    calls: list[tuple[str, str]] = []

    def fake_text_chunks(text: str, name: str) -> list[HierarchicalChunk]:
        calls.append((text, name))
        return [HierarchicalChunk(text="chunk", metadata={})]

    monkeypatch.setattr(docling_chunking, "hierarchical_chunks_from_text", fake_text_chunks)

    assert docling_chunking.hierarchical_chunks_from_file(file)[0].text == "chunk"
    assert calls == [("hello", "note")]
