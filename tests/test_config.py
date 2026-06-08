from chroma_rag_mcp.config import get_settings
from chroma_rag_mcp.llm_client import LLMTask, model_for_task


def test_llm_ingest_enrichment_enabled_defaults_false(monkeypatch) -> None:
    monkeypatch.delenv("LLM_INGEST_ENRICHMENT_ENABLED", raising=False)

    assert get_settings().llm_ingest_enrichment_enabled is False


def test_llm_ingest_enrichment_enabled_reads_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_INGEST_ENRICHMENT_ENABLED", "true")

    assert get_settings().llm_ingest_enrichment_enabled is True


def test_llm_task_models_fall_back_to_llm_model(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "fallback-model")
    monkeypatch.delenv("INGESTION_FAST_MODEL", raising=False)
    monkeypatch.delenv("INGESTION_QUALITY_MODEL", raising=False)
    monkeypatch.delenv("SMART_QUERY_MODEL", raising=False)

    settings = get_settings()

    assert settings.ingestion_fast_model == "fallback-model"
    assert settings.ingestion_quality_model == "fallback-model"
    assert settings.smart_query_model == "fallback-model"
    assert model_for_task(settings, LLMTask.CHUNK_ENRICHMENT) == "fallback-model"
    assert model_for_task(settings, LLMTask.GROUP_ENRICHMENT) == "fallback-model"
    assert model_for_task(settings, LLMTask.QUERY_ANSWER) == "fallback-model"


def test_llm_task_models_read_profile_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "fallback-model")
    monkeypatch.setenv("INGESTION_FAST_MODEL", "fast-model")
    monkeypatch.setenv("INGESTION_QUALITY_MODEL", "quality-model")
    monkeypatch.setenv("SMART_QUERY_MODEL", "query-model")

    settings = get_settings()

    assert model_for_task(settings, LLMTask.CHUNK_ENRICHMENT) == "fast-model"
    assert model_for_task(settings, LLMTask.GROUP_ENRICHMENT) == "quality-model"
    assert model_for_task(settings, LLMTask.DOCUMENT_ENRICHMENT) == "quality-model"
    assert model_for_task(settings, LLMTask.QUERY_PLANNER) == "query-model"
    assert model_for_task(settings, LLMTask.QUERY_ANSWER) == "query-model"
