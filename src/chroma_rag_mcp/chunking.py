from __future__ import annotations

from enum import StrEnum


class ChunkMode(StrEnum):
    HIERARCHICAL = "hierarchical"
    CHARACTER = "character"
    NONE = "none"


def parse_chunk_mode(value: str | ChunkMode | None, default: ChunkMode) -> ChunkMode:
    if value is None:
        return default
    if isinstance(value, ChunkMode):
        return value
    try:
        return ChunkMode(value)
    except ValueError as exc:
        allowed = ", ".join(mode.value for mode in ChunkMode)
        raise ValueError(f"Invalid chunk_mode '{value}'. Expected one of: {allowed}") from exc


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size <= 0:
        return [text]
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = end - chunk_overlap
    return chunks or [""]
