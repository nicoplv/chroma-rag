from __future__ import annotations

import json
from enum import Enum
from typing import Any

from .config import Settings


SUPPORTED_PROVIDERS = {"ollama", "openai-compatible", "lmstudio", "mlx-server"}


class LLMUnavailableError(RuntimeError):
    pass


class LLMTask(str, Enum):
    CHUNK_ENRICHMENT = "chunk_enrichment"
    GROUP_ENRICHMENT = "group_enrichment"
    DOCUMENT_ENRICHMENT = "document_enrichment"
    QUERY_PLANNER = "query_planner"
    QUERY_ANSWER = "query_answer"


def model_for_task(settings: Settings, task: LLMTask | None) -> str:
    fallback = settings.llm_model
    if task is LLMTask.CHUNK_ENRICHMENT:
        return getattr(settings, "ingestion_fast_model", fallback) or fallback
    if task in {LLMTask.GROUP_ENRICHMENT, LLMTask.DOCUMENT_ENRICHMENT}:
        return getattr(settings, "ingestion_quality_model", fallback) or fallback
    if task in {LLMTask.QUERY_PLANNER, LLMTask.QUERY_ANSWER}:
        return getattr(settings, "smart_query_model", fallback) or fallback
    return fallback


class LLMClient:
    def __init__(self, settings: Settings, task: LLMTask | None = None) -> None:
        provider = settings.llm_provider.strip().lower()
        if provider == "none":
            raise LLMUnavailableError("LLM provider is disabled")
        if provider not in SUPPORTED_PROVIDERS:
            raise LLMUnavailableError(f"Unsupported LLM provider: {settings.llm_provider}")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMUnavailableError("OpenAI SDK is not installed") from exc

        self.model = model_for_task(settings, task)
        self.client = OpenAI(
            api_key=settings.llm_api_key or "local-llm",
            base_url=_normalize_base_url(provider, settings.llm_base_url),
        )

    def generate_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            raise LLMUnavailableError(f"LLM request failed: {exc}") from exc
        content = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMUnavailableError("LLM returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise LLMUnavailableError("LLM JSON response must be an object")
        return parsed

    def generate_text(self, messages: list[dict[str, str]]) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
            )
        except Exception as exc:
            raise LLMUnavailableError(f"LLM request failed: {exc}") from exc
        return response.choices[0].message.content or ""


def _normalize_base_url(provider: str, base_url: str) -> str:
    resolved = base_url.strip() or "http://localhost:11434"
    if provider == "ollama" and not resolved.rstrip("/").endswith("/v1"):
        return f"{resolved.rstrip('/')}/v1"
    return resolved
