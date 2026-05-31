from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Annotated, Callable, TypeVar

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import service
from .config import get_settings
from .setup import SetupValues, download_model, warm_docling_assets, write_env_file

app = typer.Typer(help="Local ChromaDB RAG MCP/CLI tools.")
console = Console()
T = TypeVar("T")


@app.command("setup")
def setup_command(
    env_file: Annotated[str, typer.Option("--env-file")] = ".env",
    force: Annotated[bool, typer.Option("--force")] = False,
    download: Annotated[bool, typer.Option("--download-model")] = False,
) -> None:
    settings = get_settings()
    path = Path(env_file)
    if path.exists() and not force:
        typer.confirm(f"{path} already exists. Overwrite it?", abort=True)

    chroma_path = typer.prompt("Chroma storage path", default=str(settings.chroma_path))
    embedding_model = typer.prompt("Embedding model", default=settings.embedding_model)
    default_chunk_size = typer.prompt(
        "Default chunk size",
        default=settings.default_chunk_size,
        type=int,
    )
    default_chunk_overlap = typer.prompt(
        "Default chunk overlap",
        default=settings.default_chunk_overlap,
        type=int,
    )
    default_top_k = typer.prompt("Default top-k", default=settings.default_top_k, type=int)
    hf_token = typer.prompt(
        "Hugging Face token for higher rate limits (optional)",
        default="",
        show_default=False,
    )

    values = SetupValues(
        chroma_path=chroma_path,
        embedding_model=embedding_model,
        default_chunk_size=default_chunk_size,
        default_chunk_overlap=default_chunk_overlap,
        default_top_k=default_top_k,
        hf_token=hf_token,
    )
    written = write_env_file(values, path)
    os.environ.update(values.as_env())
    Path(chroma_path).mkdir(parents=True, exist_ok=True)
    console.print(f"Wrote [bold]{written}[/bold].")

    if download or typer.confirm("Download/cache the embedding model now?", default=False):
        run_with_spinner(
            f"Downloading/caching model and Docling assets",
            lambda: warm_runtime_assets(embedding_model),
        )
        console.print(f"Downloaded/cached model [bold]{embedding_model}[/bold] and Docling assets.")


@app.command("download-model")
def download_model_command(
    model: Annotated[str | None, typer.Option("--model")] = None,
) -> None:
    model_name = model or get_settings().embedding_model
    run_with_spinner(
        f"Downloading/caching model and Docling assets",
        lambda: warm_runtime_assets(model_name),
    )
    console.print(f"Downloaded/cached model [bold]{model_name}[/bold] and Docling assets.")


@app.command("ingest-text")
def ingest_text_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    document_id: Annotated[str, typer.Option("--id")],
    text: Annotated[str | None, typer.Option("--text")] = None,
    metadata: Annotated[list[str] | None, typer.Option("--metadata")] = None,
    chunk_size: Annotated[int | None, typer.Option("--chunk-size")] = None,
    chunk_overlap: Annotated[int | None, typer.Option("--chunk-overlap")] = None,
    chunk_mode: Annotated[str, typer.Option("--chunk-mode")] = "character",
) -> None:
    resolved_text = text
    if resolved_text is None and not sys.stdin.isatty():
        resolved_text = sys.stdin.read()
    if resolved_text is None:
        raise typer.BadParameter("Provide --text or pipe text through stdin")
    result, elapsed = timed_operation(
        f"Ingesting text into {collection}",
        lambda: service.ingest_text(
            collection,
            document_id,
            resolved_text,
            parse_key_values(metadata),
            chunk_size,
            chunk_overlap,
            chunk_mode,
        ),
    )
    console.print(
        f"Ingested {result.chunks_ingested} chunks into [bold]{collection}[/bold] "
        f"in {format_elapsed(elapsed)}."
    )


@app.command("ingest-file")
def ingest_file_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    file: Annotated[str, typer.Option("--file", "-f")],
    document_id: Annotated[str | None, typer.Option("--id")] = None,
    metadata: Annotated[list[str] | None, typer.Option("--metadata")] = None,
    chunk_size: Annotated[int | None, typer.Option("--chunk-size")] = None,
    chunk_overlap: Annotated[int | None, typer.Option("--chunk-overlap")] = None,
    chunk_mode: Annotated[str, typer.Option("--chunk-mode")] = "hierarchical",
) -> None:
    result, elapsed = timed_operation(
        f"Ingesting file {file}",
        lambda: service.ingest_file(
            collection,
            file,
            document_id,
            parse_key_values(metadata),
            chunk_size,
            chunk_overlap,
            chunk_mode,
        ),
    )
    console.print(
        f"Ingested {result.chunks_ingested} chunks from [bold]{result.source_path}[/bold] "
        f"in {format_elapsed(elapsed)}."
    )


@app.command("ingest-folder")
def ingest_folder_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    folder: Annotated[str, typer.Option("--folder")],
    glob: Annotated[str, typer.Option("--glob")] = "**/*",
    metadata: Annotated[list[str] | None, typer.Option("--metadata")] = None,
    chunk_size: Annotated[int | None, typer.Option("--chunk-size")] = None,
    chunk_overlap: Annotated[int | None, typer.Option("--chunk-overlap")] = None,
    chunk_mode: Annotated[str, typer.Option("--chunk-mode")] = "hierarchical",
) -> None:
    start = time.perf_counter()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} files"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Ingesting folder {folder}", total=1)

        def update(completed: int, total: int) -> None:
            progress.update(task_id, total=total or 1, completed=completed)

        result = service.ingest_folder(
            collection,
            folder,
            glob,
            parse_key_values(metadata),
            chunk_size,
            chunk_overlap,
            chunk_mode,
            progress_callback=update,
        )
    elapsed = time.perf_counter() - start
    console.print(
        f"Found {result.files_found} files, ingested {result.files_ingested} files "
        f"and {result.chunks_ingested} chunks in {format_elapsed(elapsed)}."
    )


@app.command("ingest-jsonl")
def ingest_jsonl_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    file: Annotated[str, typer.Option("--file", "-f")],
    text_field: Annotated[str, typer.Option("--text-field")],
    id_field: Annotated[str, typer.Option("--id-field")],
    metadata_fields: Annotated[str, typer.Option("--metadata-fields")] = "",
    chunk_size: Annotated[int | None, typer.Option("--chunk-size")] = 0,
    chunk_overlap: Annotated[int | None, typer.Option("--chunk-overlap")] = 0,
    chunk_mode: Annotated[str, typer.Option("--chunk-mode")] = "none",
) -> None:
    fields = [field.strip() for field in metadata_fields.split(",") if field.strip()]
    start = time.perf_counter()
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} rows"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Ingesting JSONL {file}", total=1)

        def update(completed: int, total: int) -> None:
            progress.update(task_id, total=total or 1, completed=completed)

        result = service.ingest_jsonl(
            collection,
            file,
            text_field,
            id_field,
            fields,
            chunk_size,
            chunk_overlap,
            chunk_mode,
            progress_callback=update,
        )
    elapsed = time.perf_counter() - start
    console.print(
        f"Read {result.rows_read} rows, skipped {result.rows_skipped}, "
        f"ingested {result.documents_ingested} documents and {result.chunks_ingested} chunks "
        f"in {format_elapsed(elapsed)}."
    )


@app.command("query")
def query_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    query: Annotated[str, typer.Option("--query", "-q")],
    top_k: Annotated[int | None, typer.Option("--top-k")] = None,
    where: Annotated[list[str] | None, typer.Option("--where")] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    result = run_with_spinner(
        f"Querying {collection}",
        lambda: service.query_collection(collection, query, top_k, parse_key_values(where)),
    )
    if json_output:
        console.print(json.dumps(result.model_dump(), indent=2))
        return
    for index, match in enumerate(result.matches, start=1):
        source = match.metadata.get("source_name") or match.metadata.get("source_path") or ""
        body = (
            f"ID: {match.id}\n"
            f"Distance: {match.distance}\n"
            f"Source: {source}\n\n"
            f"{match.text}"
        )
        console.print(Panel(body, title=f"Result {index}", expand=False))


@app.command("list-collections")
def list_collections_command(
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    result = service.list_collections()
    if json_output:
        console.print(json.dumps(result.model_dump(), indent=2))
        return
    table = Table("Collections")
    for name in result.collections:
        table.add_row(name)
    console.print(table)


@app.command("count")
def count_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    result = service.collection_count(collection)
    if json_output:
        console.print(json.dumps(result.model_dump(), indent=2))
        return
    console.print(f"{result.collection_name}: {result.count}")


@app.command("delete-document")
def delete_document_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    document_id: Annotated[str, typer.Option("--id")],
) -> None:
    result = service.delete_document(collection, document_id)
    console.print(f"Deleted {result.document_id} from {result.collection_name}.")


@app.command("delete-collection")
def delete_collection_command(
    collection: Annotated[str, typer.Option("--collection", "-c")],
    yes: Annotated[bool, typer.Option("--yes")] = False,
) -> None:
    if not yes:
        typer.confirm(f"Delete collection '{collection}'?", abort=True)
    result = service.delete_collection(collection)
    console.print(f"Deleted collection {result.deleted}.")


def parse_key_values(values: list[str] | None) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for item in values or []:
        if "=" not in item:
            raise typer.BadParameter(f"Expected key=value, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"Expected non-empty key in: {item}")
        parsed[key] = parse_scalar(value.strip())
    return parsed


def parse_scalar(value: str) -> object:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def warm_runtime_assets(model_name: str) -> None:
    download_model(model_name)
    warm_docling_assets()


def run_with_spinner(description: str, operation: Callable[[], T]) -> T:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task(description, total=None)
        return operation()


def timed_operation(description: str, operation: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    result = run_with_spinner(description, operation)
    return result, time.perf_counter() - start


def format_elapsed(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining = divmod(seconds, 60)
    return f"{int(minutes)}m {remaining:.1f}s"
