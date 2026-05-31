from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

DEFAULT_CHROMA_PATH = "./storage/chroma"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5


@dataclass(frozen=True)
class Settings:
    chroma_path: Path
    embedding_model: str
    default_chunk_size: int
    default_chunk_overlap: int
    default_top_k: int


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def get_settings() -> Settings:
    return Settings(
        chroma_path=Path(os.getenv("CHROMA_PATH", DEFAULT_CHROMA_PATH)),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        default_chunk_size=_int_env("DEFAULT_CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
        default_chunk_overlap=_int_env("DEFAULT_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        default_top_k=_int_env("DEFAULT_TOP_K", DEFAULT_TOP_K),
    )
