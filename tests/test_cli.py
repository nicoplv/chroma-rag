from __future__ import annotations

import pytest

from chroma_rag_mcp import cli
from chroma_rag_mcp.cli import format_elapsed, parse_key_values, parse_scalar
from chroma_rag_mcp.schemas import (
    FolderIngestResult,
    IngestResult,
    JsonlIngestResult,
    QueryMatch,
    SearchResult,
    SmartQueryResult,
)
from chroma_rag_mcp.setup import SetupValues, write_env_file


def test_parse_scalar() -> None:
    assert parse_scalar("true") is True
    assert parse_scalar("42") == 42
    assert parse_scalar("1.5") == 1.5
    assert parse_scalar("docs") == "docs"


def test_parse_key_values() -> None:
    assert parse_key_values(["category=docs", "enabled=true"]) == {
        "category": "docs",
        "enabled": True,
    }


def test_parse_key_values_rejects_invalid_input() -> None:
    try:
        parse_key_values(["category"])
    except ValueError as exc:
        assert "Expected key=value" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_format_elapsed() -> None:
    assert format_elapsed(0.123) == "123ms"
    assert format_elapsed(2.34) == "2.3s"
    assert format_elapsed(65.0) == "1m 5.0s"


def test_prompt_csv_values(monkeypatch) -> None:
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "a=b, enabled=true, ")

    assert cli.prompt_csv_values("Metadata:") == ["a=b", "enabled=true"]


def test_run_action_loop_dispatches_selected_action(monkeypatch) -> None:
    actions = iter([cli.ACTION_LIST_COLLECTIONS, cli.ACTION_EXIT])
    handled: list[str] = []
    monkeypatch.setattr(cli, "prompt_select", lambda *args, **kwargs: next(actions))
    monkeypatch.setattr(cli, "handle_action", handled.append)

    cli.run_action_loop()

    assert handled == [cli.ACTION_LIST_COLLECTIONS]


def test_write_env_file(tmp_path) -> None:
    path = write_env_file(
        SetupValues(
            chroma_path="./db",
            embedding_model="test/model",
            default_chunk_size=200,
            default_chunk_overlap=20,
            default_top_k=8,
            hf_token="hf_test",
        ),
        tmp_path / ".env",
    )

    assert path.read_text(encoding="utf-8") == (
        "CHROMA_PATH=./db\n"
        "EMBEDDING_MODEL=test/model\n"
        "DEFAULT_CHUNK_SIZE=200\n"
        "DEFAULT_CHUNK_OVERLAP=20\n"
        "DEFAULT_TOP_K=8\n"
        "HF_TOKEN=hf_test\n"
    )


def test_setup_flow_writes_env_without_download(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    db_path = tmp_path / "db"
    texts = iter([str(env_path), str(db_path), "test/model", ""])
    ints = iter([200, 20, 8])
    downloads: list[str] = []
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: next(texts))
    monkeypatch.setattr(cli, "prompt_int", lambda *args, **kwargs: next(ints))
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)
    monkeypatch.setattr(cli, "warm_runtime_assets", downloads.append)

    cli.setup_flow()

    content = env_path.read_text(encoding="utf-8")
    assert f"CHROMA_PATH={db_path}\n" in content
    assert "EMBEDDING_MODEL=test/model\n" in content
    assert "HF_TOKEN=\n" in content
    assert downloads == []


def test_download_model_flow_uses_prompted_model(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "test/model")
    monkeypatch.setattr(cli, "warm_runtime_assets", calls.append)

    cli.download_model_flow()

    assert calls == ["test/model"]


def test_ingest_text_flow_defaults_to_character(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    texts = iter(["note", "hello"])
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: next(texts))
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)

    def fake_ingest_text(*args, **kwargs):
        calls.append(args)
        return IngestResult(collection_name="docs", document_id="note", chunks_ingested=1)

    monkeypatch.setattr(cli.service, "ingest_text", fake_ingest_text)

    cli.ingest_text_flow()

    assert calls[0][6] == "character"


def test_ingest_file_flow_defaults_to_hierarchical(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_path", lambda *args, **kwargs: "note.md")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)

    def fake_ingest_file(*args, **kwargs):
        calls.append(args)
        return IngestResult(
            collection_name="docs",
            document_id="note",
            chunks_ingested=1,
            source_path="note.md",
        )

    monkeypatch.setattr(cli.service, "ingest_file", fake_ingest_file)

    cli.ingest_file_flow()

    assert calls[0][6] == "hierarchical"


def test_ingest_file_flow_uses_advanced_options(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_path", lambda *args, **kwargs: "note.md")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: True)
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "custom-id")
    monkeypatch.setattr(cli, "prompt_key_values", lambda *args, **kwargs: {"source": "test"})
    monkeypatch.setattr(cli, "prompt_chunk_options", lambda *args, **kwargs: (200, 20, "character"))

    def fake_ingest_file(*args, **kwargs):
        calls.append(args)
        return IngestResult(
            collection_name="docs",
            document_id="custom-id",
            chunks_ingested=1,
            source_path="note.md",
        )

    monkeypatch.setattr(cli.service, "ingest_file", fake_ingest_file)

    cli.ingest_file_flow()

    assert calls[0][2] == "custom-id"
    assert calls[0][3] == {"source": "test"}
    assert calls[0][4:7] == (200, 20, "character")


def test_ingest_folder_flow_defaults_to_hierarchical(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_path", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "**/*")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)

    def fake_ingest_folder(*args, **kwargs):
        calls.append(args)
        return FolderIngestResult(
            collection_name="docs",
            files_found=1,
            files_ingested=1,
            chunks_ingested=1,
        )

    monkeypatch.setattr(cli.service, "ingest_folder", fake_ingest_folder)

    cli.ingest_folder_flow()

    assert calls[0][6] == "hierarchical"


def test_ingest_jsonl_flow_defaults_to_none(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    texts = iter(["text", "id"])
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_path", lambda *args, **kwargs: "data.jsonl")
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: next(texts))
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)

    def fake_ingest_jsonl(*args, **kwargs):
        calls.append(args)
        return JsonlIngestResult(
            collection_name="docs",
            rows_read=1,
            rows_skipped=0,
            documents_ingested=1,
            chunks_ingested=1,
        )

    monkeypatch.setattr(cli.service, "ingest_jsonl", fake_ingest_jsonl)

    cli.ingest_jsonl_flow()

    assert calls[0][7] == "none"


def test_query_flow_passes_advanced_options(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    confirms = iter([True, True])
    selects = iter(["chunks"])
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "rag")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: next(confirms))
    monkeypatch.setattr(cli, "prompt_optional_int", lambda *args, **kwargs: 3)
    monkeypatch.setattr(cli, "prompt_key_values", lambda *args, **kwargs: {"kind": "chunk"})
    monkeypatch.setattr(cli, "prompt_select", lambda *args, **kwargs: next(selects))

    def fake_search_collection(*args, **kwargs):
        calls.append(args)
        return SearchResult(collection_name="docs", query="rag", search_target="chunks", results=[])

    rendered: list[bool] = []
    monkeypatch.setattr(cli.service, "search_collection", fake_search_collection)
    monkeypatch.setattr(cli, "render_query_result", lambda result, json_output: rendered.append(json_output))

    cli.query_flow()

    assert calls == [("docs", "rag", 3, {"kind": "chunk"}, "chunks")]
    assert rendered == [True]


def test_ask_flow_passes_advanced_options(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []
    confirms = iter([True, True, True])
    ints = iter([2, 4])
    selects = iter(["deep", "concise"])
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_text", lambda *args, **kwargs: "What is RAG?")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: next(confirms))
    monkeypatch.setattr(cli, "prompt_select", lambda *args, **kwargs: next(selects))
    monkeypatch.setattr(cli, "prompt_int", lambda *args, **kwargs: next(ints))
    monkeypatch.setattr(cli, "prompt_key_values", lambda *args, **kwargs: {"kind": "chunk"})

    def fake_ask_collection(*args, **kwargs):
        calls.append(args)
        return SmartQueryResult(answer="answer", sources=[], searches=[], confidence="high")

    rendered: list[bool] = []
    monkeypatch.setattr(cli.service, "ask_collection", fake_ask_collection)
    monkeypatch.setattr(
        cli,
        "render_smart_query_result",
        lambda result, json_output: rendered.append(json_output),
    )

    cli.ask_flow()

    assert calls == [("docs", "What is RAG?", {"kind": "chunk"}, 2, 4, "concise", True, "deep")]
    assert rendered == [True]


def test_render_query_result_supports_search_result(monkeypatch) -> None:
    printed: list[object] = []
    monkeypatch.setattr(cli.console, "print", lambda value, *args, **kwargs: printed.append(value))

    cli.render_query_result(
        SearchResult(
            collection_name="docs",
            query="rag",
            search_target="chunks",
            results=[QueryMatch(id="1", text="hello", metadata={}, distance=0.1)],
        ),
        json_output=False,
    )

    assert printed


def test_delete_collection_requires_confirmation(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "prompt_collection", lambda *args, **kwargs: "docs")
    monkeypatch.setattr(cli, "prompt_confirm", lambda *args, **kwargs: False)
    monkeypatch.setattr(cli.service, "delete_collection", calls.append)

    cli.delete_collection_flow()

    assert calls == []


def test_inspect_db_flow_runs_inquirer_inspector(monkeypatch) -> None:
    from chroma_rag_mcp import inspector_cli

    calls: list[object] = []
    monkeypatch.setattr(
        cli,
        "prompt_text",
        lambda *args, **kwargs: pytest.fail("inspect_db_flow should not prompt for a DB path"),
    )
    monkeypatch.setattr(inspector_cli, "run_inspector", lambda *args: calls.append(args))

    cli.inspect_db_flow()

    assert calls == [()]
