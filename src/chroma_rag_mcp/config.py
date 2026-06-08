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
DEFAULT_SMART_QUERY_ENABLED = False
DEFAULT_LLM_INGEST_ENRICHMENT_ENABLED = False
DEFAULT_LLM_PROVIDER = "none"
DEFAULT_LLM_MODEL = "qwen3:8b"
DEFAULT_LLM_BASE_URL = "http://localhost:11434"
DEFAULT_INGESTION_LLM_BATCH_SIZE = 8
DEFAULT_INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS = 4
DEFAULT_SMART_QUERY_MAX_SEARCHES = 3
DEFAULT_SMART_QUERY_CONTEXT_MAX_TOKENS = 12000
DEFAULT_SMART_QUERY_DEFAULT_MODE = "auto"


@dataclass(frozen=True)
class Settings:
    chroma_path: Path
    embedding_model: str
    default_chunk_size: int
    default_chunk_overlap: int
    default_top_k: int
    smart_query_enabled: bool
    llm_ingest_enrichment_enabled: bool
    llm_provider: str
    llm_model: str
    ingestion_fast_model: str
    ingestion_quality_model: str
    smart_query_model: str
    llm_base_url: str
    llm_api_key: str
    ingestion_llm_batch_size: int
    ingestion_max_concurrent_fast_llm_calls: int
    smart_query_max_searches: int
    smart_query_context_max_tokens: int
    smart_query_default_mode: str


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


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
        smart_query_enabled=_bool_env("SMART_QUERY_ENABLED", DEFAULT_SMART_QUERY_ENABLED),
        llm_ingest_enrichment_enabled=_bool_env(
            "LLM_INGEST_ENRICHMENT_ENABLED",
            DEFAULT_LLM_INGEST_ENRICHMENT_ENABLED,
        ),
        llm_provider=os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER),
        llm_model=os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        ingestion_fast_model=os.getenv(
            "INGESTION_FAST_MODEL",
            os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        ),
        ingestion_quality_model=os.getenv(
            "INGESTION_QUALITY_MODEL",
            os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        ),
        smart_query_model=os.getenv(
            "SMART_QUERY_MODEL",
            os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL),
        ),
        llm_base_url=os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        ingestion_llm_batch_size=_int_env(
            "INGESTION_LLM_BATCH_SIZE",
            DEFAULT_INGESTION_LLM_BATCH_SIZE,
        ),
        ingestion_max_concurrent_fast_llm_calls=_int_env(
            "INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS",
            DEFAULT_INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS,
        ),
        smart_query_max_searches=_int_env(
            "SMART_QUERY_MAX_SEARCHES",
            DEFAULT_SMART_QUERY_MAX_SEARCHES,
        ),
        smart_query_context_max_tokens=_int_env(
            "SMART_QUERY_CONTEXT_MAX_TOKENS",
            DEFAULT_SMART_QUERY_CONTEXT_MAX_TOKENS,
        ),
        smart_query_default_mode=os.getenv(
            "SMART_QUERY_DEFAULT_MODE",
            DEFAULT_SMART_QUERY_DEFAULT_MODE,
        ),
    )
