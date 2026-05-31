from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import (
    DEFAULT_CHROMA_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
)
from .embeddings import get_embedding_function
from .docling_chunking import warm_docling


ENV_KEYS = (
    "CHROMA_PATH",
    "EMBEDDING_MODEL",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_TOP_K",
    "HF_TOKEN",
)


@dataclass(frozen=True)
class SetupValues:
    chroma_path: str = DEFAULT_CHROMA_PATH
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    default_chunk_size: int = DEFAULT_CHUNK_SIZE
    default_chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    default_top_k: int = DEFAULT_TOP_K
    hf_token: str = ""

    def as_env(self) -> dict[str, str]:
        return {
            "CHROMA_PATH": self.chroma_path,
            "EMBEDDING_MODEL": self.embedding_model,
            "DEFAULT_CHUNK_SIZE": str(self.default_chunk_size),
            "DEFAULT_CHUNK_OVERLAP": str(self.default_chunk_overlap),
            "DEFAULT_TOP_K": str(self.default_top_k),
            "HF_TOKEN": self.hf_token,
        }


def write_env_file(values: SetupValues, env_path: str | Path = ".env") -> Path:
    path = Path(env_path)
    lines = [f"{key}={value}" for key, value in values.as_env().items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def download_model(model_name: str) -> str:
    embedding_function = get_embedding_function(model_name)
    embedding_function(["model cache warmup"])
    return model_name


def warm_docling_assets() -> None:
    warm_docling()
