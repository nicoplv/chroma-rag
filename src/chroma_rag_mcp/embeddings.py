from __future__ import annotations

from functools import lru_cache

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from .config import get_settings


@lru_cache(maxsize=4)
def get_embedding_function(model_name: str | None = None) -> SentenceTransformerEmbeddingFunction:
    settings = get_settings()
    return SentenceTransformerEmbeddingFunction(model_name=model_name or settings.embedding_model)
