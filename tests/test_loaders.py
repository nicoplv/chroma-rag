from pathlib import Path

import pytest

from chroma_rag_mcp.loaders import find_files, load_file


def test_load_file_supported_extension(tmp_path: Path) -> None:
    file = tmp_path / "notes.md"
    file.write_text("hello", encoding="utf-8")

    record = load_file(file)

    assert record.path == file
    assert record.text == "hello"


def test_load_file_rejects_unsupported_extension(tmp_path: Path) -> None:
    file = tmp_path / "notes.pdf"
    file.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(file)


def test_find_files_filters_supported_extensions(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("a", encoding="utf-8")
    (tmp_path / "b.pdf").write_text("b", encoding="utf-8")

    assert find_files(tmp_path, "**/*") == [tmp_path / "a.md"]
