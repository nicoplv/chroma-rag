from typer.testing import CliRunner

from chroma_rag_mcp import cli
from chroma_rag_mcp.cli import app, format_elapsed, parse_key_values, parse_scalar
from chroma_rag_mcp.schemas import FolderIngestResult, IngestResult, JsonlIngestResult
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


def test_format_elapsed() -> None:
    assert format_elapsed(0.123) == "123ms"
    assert format_elapsed(2.34) == "2.3s"
    assert format_elapsed(65.0) == "1m 5.0s"


def test_cli_help_smoke() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "setup" in result.output
    assert "download-model" in result.output
    assert "ingest-file" in result.output
    assert "tui" not in result.output


def test_ingestion_help_exposes_chunk_mode() -> None:
    runner = CliRunner()

    for command in ["ingest-text", "ingest-file", "ingest-folder", "ingest-jsonl"]:
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0
        assert "--chunk-mode" in result.output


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


def test_setup_command_writes_env_without_download(tmp_path) -> None:
    runner = CliRunner()
    env_path = tmp_path / ".env"
    db_path = tmp_path / "db"
    result = runner.invoke(
        app,
        ["setup", "--env-file", str(env_path)],
        input=f"{db_path}\ntest/model\n200\n20\n8\n\nn\n",
    )

    assert result.exit_code == 0
    content = env_path.read_text(encoding="utf-8")
    assert f"CHROMA_PATH={db_path}\n" in content
    assert "EMBEDDING_MODEL=test/model\n" in content
    assert "HF_TOKEN=\n" in content


def test_download_model_command_uses_explicit_model(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("chroma_rag_mcp.cli.warm_runtime_assets", calls.append)

    result = CliRunner().invoke(app, ["download-model", "--model", "test/model"])

    assert result.exit_code == 0
    assert calls == ["test/model"]


def test_setup_download_warms_runtime_assets(tmp_path, monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("chroma_rag_mcp.cli.warm_runtime_assets", calls.append)
    env_path = tmp_path / ".env"
    db_path = tmp_path / "db"

    result = CliRunner().invoke(
        app,
        ["setup", "--env-file", str(env_path), "--download-model"],
        input=f"{db_path}\ntest/model\n200\n20\n8\n\n",
    )

    assert result.exit_code == 0
    assert calls == ["test/model"]


def test_ingest_file_cli_defaults_to_hierarchical(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_ingest_file(*args, **kwargs):
        calls.append(args)
        return IngestResult(
            collection_name="docs",
            document_id="note",
            chunks_ingested=1,
            source_path="note.md",
        )

    monkeypatch.setattr(cli.service, "ingest_file", fake_ingest_file)

    result = CliRunner().invoke(
        app,
        ["ingest-file", "--collection", "docs", "--file", "note.md"],
    )

    assert result.exit_code == 0
    assert calls[0][6] == "hierarchical"
    assert " in " in result.output


def test_ingest_text_cli_defaults_to_character(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_ingest_text(*args, **kwargs):
        calls.append(args)
        return IngestResult(collection_name="docs", document_id="note", chunks_ingested=1)

    monkeypatch.setattr(cli.service, "ingest_text", fake_ingest_text)

    result = CliRunner().invoke(
        app,
        ["ingest-text", "--collection", "docs", "--id", "note", "--text", "hello"],
    )

    assert result.exit_code == 0
    assert calls[0][6] == "character"
    assert " in " in result.output


def test_ingest_jsonl_cli_defaults_to_none(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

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

    result = CliRunner().invoke(
        app,
        [
            "ingest-jsonl",
            "--collection",
            "docs",
            "--file",
            "data.jsonl",
            "--text-field",
            "text",
            "--id-field",
            "id",
        ],
    )

    assert result.exit_code == 0
    assert calls[0][7] == "none"
    assert " in " in result.output


def test_ingest_folder_cli_defaults_to_hierarchical(monkeypatch) -> None:
    calls: list[tuple[object, ...]] = []

    def fake_ingest_folder(*args, **kwargs):
        calls.append(args)
        return FolderIngestResult(
            collection_name="docs",
            files_found=1,
            files_ingested=1,
            chunks_ingested=1,
        )

    monkeypatch.setattr(cli.service, "ingest_folder", fake_ingest_folder)

    result = CliRunner().invoke(
        app,
        ["ingest-folder", "--collection", "docs", "--folder", "docs"],
    )

    assert result.exit_code == 0
    assert calls[0][6] == "hierarchical"
    assert " in " in result.output
