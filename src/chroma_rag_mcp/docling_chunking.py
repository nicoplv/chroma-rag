from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TEXT_AS_MARKDOWN_EXTENSIONS = {".txt", ".json", ".jsonl"}
DOCLING_FILE_EXTENSIONS = {
    ".adoc",
    ".asciidoc",
    ".csv",
    ".docx",
    ".html",
    ".htm",
    ".md",
    ".pdf",
    ".pptx",
    ".xlsx",
    ".xml",
}
HIERARCHICAL_FILE_EXTENSIONS = DOCLING_FILE_EXTENSIONS | TEXT_AS_MARKDOWN_EXTENSIONS


@dataclass(frozen=True)
class HierarchicalChunk:
    text: str
    metadata: dict[str, Any]


def hierarchical_chunks_from_file(file_path: str | Path) -> list[HierarchicalChunk]:
    path = Path(file_path)
    if path.suffix.lower() in TEXT_AS_MARKDOWN_EXTENSIONS:
        return hierarchical_chunks_from_text(path.read_text(encoding="utf-8"), path.stem)
    return _hierarchical_chunks_from_source(path)


def hierarchical_chunks_from_text(text: str, name: str = "text") -> list[HierarchicalChunk]:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".md",
        prefix=f"{_safe_name(name)}_",
        delete=True,
    ) as handle:
        handle.write(text)
        handle.flush()
        return _hierarchical_chunks_from_source(Path(handle.name))


def warm_docling() -> None:
    hierarchical_chunks_from_text("# Warmup\n\nDocling hierarchical chunking warmup.", "warmup")


def _hierarchical_chunks_from_source(source: Path) -> list[HierarchicalChunk]:
    try:
        from docling.chunking import HierarchicalChunker
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError(
            "Docling is required for hierarchical chunking. Install project dependencies first."
        ) from exc

    converter = DocumentConverter()
    chunker = HierarchicalChunker()
    try:
        document = converter.convert(source).document
        chunks = list(chunker.chunk(document))
    except Exception as exc:
        raise RuntimeError(f"Docling hierarchical chunking failed for {source}: {exc}") from exc

    results: list[HierarchicalChunk] = []
    for chunk in chunks:
        text = chunker.contextualize(chunk).strip()
        if not text:
            continue
        results.append(HierarchicalChunk(text=text, metadata=_chunk_metadata(chunk)))
    return results


def _chunk_metadata(chunk: object) -> dict[str, Any]:
    metadata = getattr(chunk, "meta", None) or getattr(chunk, "metadata", None)
    if metadata is None:
        return {}
    if isinstance(metadata, dict):
        return metadata
    if hasattr(metadata, "model_dump"):
        dumped = metadata.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {"docling_metadata": dumped}
    if hasattr(metadata, "dict"):
        dumped = metadata.dict()
        return dumped if isinstance(dumped, dict) else {"docling_metadata": dumped}
    if hasattr(metadata, "__dict__"):
        return dict(metadata.__dict__)
    return {"docling_metadata": str(metadata)}


def _safe_name(name: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)
    return safe[:48] or "text"
