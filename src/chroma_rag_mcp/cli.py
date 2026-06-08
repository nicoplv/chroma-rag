from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import service
from .chunking import ChunkMode
from .config import get_settings
from .setup import SetupValues, download_model, warm_docling_assets, write_env_file

console = Console()
T = TypeVar("T")

ACTION_SETUP = "Setup environment"
ACTION_DOWNLOAD = "Download/cache model"
ACTION_INGEST_TEXT = "Ingest text"
ACTION_INGEST_FILE = "Ingest file"
ACTION_INGEST_FOLDER = "Ingest folder"
ACTION_INGEST_JSONL = "Ingest JSONL"
ACTION_QUERY = "Raw semantic search"
ACTION_ASK = "Smart ask"
ACTION_LIST_COLLECTIONS = "List collections"
ACTION_COUNT = "Count collection"
ACTION_INSPECT_DB = "Inspect DB"
ACTION_DELETE_DOCUMENT = "Delete document"
ACTION_DELETE_COLLECTION = "Delete collection"
ACTION_EXIT = "Exit"

ACTIONS = [
    ACTION_SETUP,
    ACTION_DOWNLOAD,
    ACTION_INGEST_TEXT,
    ACTION_INGEST_FILE,
    ACTION_INGEST_FOLDER,
    ACTION_INGEST_JSONL,
    ACTION_QUERY,
    ACTION_ASK,
    ACTION_LIST_COLLECTIONS,
    ACTION_COUNT,
    ACTION_INSPECT_DB,
    ACTION_DELETE_DOCUMENT,
    ACTION_DELETE_COLLECTION,
    ACTION_EXIT,
]

MANUAL_COLLECTION = "Enter collection name manually"


def main() -> None:
    run_action_loop()


def run_action_loop() -> None:
    while True:
        try:
            action = prompt_select("Choose an action:", ACTIONS)
        except KeyboardInterrupt:
            console.print("\nGoodbye.")
            return

        if action == ACTION_EXIT:
            console.print("Goodbye.")
            return

        try:
            handle_action(action)
        except KeyboardInterrupt:
            console.print("\nAction cancelled.")


def handle_action(action: str) -> None:
    handlers: dict[str, Callable[[], None]] = {
        ACTION_SETUP: setup_flow,
        ACTION_DOWNLOAD: download_model_flow,
        ACTION_INGEST_TEXT: ingest_text_flow,
        ACTION_INGEST_FILE: ingest_file_flow,
        ACTION_INGEST_FOLDER: ingest_folder_flow,
        ACTION_INGEST_JSONL: ingest_jsonl_flow,
        ACTION_QUERY: query_flow,
        ACTION_ASK: ask_flow,
        ACTION_LIST_COLLECTIONS: list_collections_flow,
        ACTION_COUNT: count_flow,
        ACTION_INSPECT_DB: inspect_db_flow,
        ACTION_DELETE_DOCUMENT: delete_document_flow,
        ACTION_DELETE_COLLECTION: delete_collection_flow,
    }
    handler = handlers.get(action)
    if handler is None:
        raise ValueError(f"Unknown action: {action}")
    handler()


def setup_flow() -> None:
    settings = get_settings()
    env_file = prompt_text("Environment file:", default=".env")
    path = Path(env_file)
    if path.exists() and not prompt_confirm(f"{path} already exists. Overwrite it?", default=False):
        console.print("Setup cancelled.")
        return

    chroma_path = prompt_text("Chroma storage path:", default=str(settings.chroma_path))
    embedding_model = prompt_text("Embedding model:", default=settings.embedding_model)
    default_chunk_size = prompt_int(
        "Default chunk size:",
        default=settings.default_chunk_size,
    )
    default_chunk_overlap = prompt_int(
        "Default chunk overlap:",
        default=settings.default_chunk_overlap,
    )
    default_top_k = prompt_int("Default top-k:", default=settings.default_top_k)
    hf_token = prompt_text(
        "Hugging Face token for higher rate limits (optional):",
        default="",
        required=False,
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

    if prompt_confirm("Download/cache the embedding model now?", default=False):
        run_with_spinner(
            "Downloading/caching model and Docling assets",
            lambda: warm_runtime_assets(embedding_model),
        )
        console.print(f"Downloaded/cached model [bold]{embedding_model}[/bold] and Docling assets.")


def download_model_flow() -> None:
    model_name = prompt_text("Embedding model:", default=get_settings().embedding_model)
    run_with_spinner(
        "Downloading/caching model and Docling assets",
        lambda: warm_runtime_assets(model_name),
    )
    console.print(f"Downloaded/cached model [bold]{model_name}[/bold] and Docling assets.")


def ingest_text_flow() -> None:
    collection = prompt_collection()
    document_id = prompt_text("Document ID:")
    text = prompt_text("Text:", multiline=True)
    metadata, chunk_size, chunk_overlap, chunk_mode = prompt_ingest_options(
        default_chunk_mode=ChunkMode.CHARACTER.value,
    )
    result, elapsed = timed_operation(
        f"Ingesting text into {collection}",
        lambda: service.ingest_text(
            collection,
            document_id,
            text,
            metadata,
            chunk_size,
            chunk_overlap,
            chunk_mode,
        ),
    )
    console.print(
        f"Ingested {result.chunks_ingested} chunks into [bold]{collection}[/bold] "
        f"in {format_elapsed(elapsed)}."
    )


def ingest_file_flow() -> None:
    collection = prompt_collection()
    file = prompt_path("File:", only_files=True)
    document_id = None
    metadata: dict[str, object] = {}
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    chunk_mode = ChunkMode.HIERARCHICAL.value
    if prompt_confirm("Advanced options?", default=False):
        document_id = prompt_text("Document ID (optional):", default="", required=False) or None
        metadata = prompt_key_values("Metadata key=value pairs (comma-separated, optional):")
        chunk_size, chunk_overlap, chunk_mode = prompt_chunk_options(chunk_mode)

    result, elapsed = timed_operation(
        f"Ingesting file {file}",
        lambda: service.ingest_file(
            collection,
            file,
            document_id,
            metadata,
            chunk_size,
            chunk_overlap,
            chunk_mode,
        ),
    )
    console.print(
        f"Ingested {result.chunks_ingested} chunks from [bold]{result.source_path}[/bold] "
        f"in {format_elapsed(elapsed)}."
    )


def ingest_folder_flow() -> None:
    collection = prompt_collection()
    folder = prompt_path("Folder:", only_directories=True)
    glob_pattern = prompt_text("Glob pattern:", default="**/*")
    metadata, chunk_size, chunk_overlap, chunk_mode = prompt_ingest_options(
        default_chunk_mode=ChunkMode.HIERARCHICAL.value,
    )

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
            glob_pattern,
            metadata,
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


def ingest_jsonl_flow() -> None:
    collection = prompt_collection()
    file = prompt_path("JSONL file:", only_files=True)
    text_field = prompt_text("Text field:")
    id_field = prompt_text("ID field:")
    metadata_fields: list[str] = []
    chunk_size: int | None = 0
    chunk_overlap: int | None = 0
    chunk_mode = ChunkMode.NONE.value
    if prompt_confirm("Advanced options?", default=False):
        metadata_fields = prompt_csv_values("Metadata fields (comma-separated, optional):")
        chunk_size, chunk_overlap, chunk_mode = prompt_chunk_options(chunk_mode, 0, 0)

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
            metadata_fields,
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


def query_flow() -> None:
    collection = prompt_collection()
    query = prompt_text("Query:")
    top_k: int | None = None
    where: dict[str, object] = {}
    search_target = "chunks_with_metadata"
    json_output = False
    if prompt_confirm("Advanced options?", default=False):
        top_k = prompt_optional_int("Top-k (optional):")
        where = prompt_key_values("Where filters key=value pairs (comma-separated, optional):")
        search_target = prompt_select(
            "Search target:",
            ["chunks", "chunks_with_metadata", "group_summaries", "document_summaries"],
            default=search_target,
        )
        json_output = prompt_confirm("Print JSON output?", default=False)

    result = run_with_spinner(
        f"Searching {collection}",
        lambda: service.search_collection(
            collection,
            query,
            top_k,
            where,
            search_target,  # type: ignore[arg-type]
        ),
    )
    render_query_result(result, json_output)


def ask_flow() -> None:
    collection = prompt_collection()
    question = prompt_text("Question:")
    where: dict[str, object] = {}
    max_searches = 3
    n_results_per_search = 5
    answer_mode = "detailed"
    include_sources = True
    query_mode = get_settings().smart_query_default_mode
    json_output = False
    if prompt_confirm("Advanced options?", default=False):
        query_mode = prompt_select(
            "Query mode:",
            ["auto", "fast", "deep", "summary_first"],
            default=query_mode,
        )
        answer_mode = prompt_select(
            "Answer mode:",
            ["concise", "detailed", "bullet"],
            default=answer_mode,
        )
        max_searches = prompt_int("Max searches:", default=max_searches)
        n_results_per_search = prompt_int("Results per search:", default=n_results_per_search)
        where = prompt_key_values("Where filters key=value pairs (comma-separated, optional):")
        include_sources = prompt_confirm("Include sources?", default=include_sources)
        json_output = prompt_confirm("Print JSON output?", default=False)

    result = run_with_spinner(
        f"Asking {collection}",
        lambda: service.ask_collection(
            collection,
            question,
            where,
            max_searches,
            n_results_per_search,
            answer_mode,  # type: ignore[arg-type]
            include_sources,
            query_mode,  # type: ignore[arg-type]
        ),
    )
    render_smart_query_result(result, json_output)


def list_collections_flow() -> None:
    result = service.list_collections()
    table = Table("Collections")
    for name in result.collections:
        table.add_row(name)
    console.print(table)


def count_flow() -> None:
    collection = prompt_collection()
    result = service.collection_count(collection)
    console.print(f"{result.collection_name}: {result.count}")


def inspect_db_flow() -> None:
    from .inspector_cli import run_inspector

    run_inspector()


def delete_document_flow() -> None:
    collection = prompt_collection()
    document_id = prompt_text("Document ID:")
    if not prompt_confirm(f"Delete document '{document_id}' from '{collection}'?", default=False):
        console.print("Delete cancelled.")
        return
    result = service.delete_document(collection, document_id)
    console.print(f"Deleted {result.document_id} from {result.collection_name}.")


def delete_collection_flow() -> None:
    collection = prompt_collection()
    if not prompt_confirm(f"Delete collection '{collection}'?", default=False):
        console.print("Delete cancelled.")
        return
    result = service.delete_collection(collection)
    console.print(f"Deleted collection {result.deleted}.")


def prompt_ingest_options(default_chunk_mode: str) -> tuple[dict[str, object], int | None, int | None, str]:
    if not prompt_confirm("Advanced options?", default=False):
        return {}, None, None, default_chunk_mode
    metadata = prompt_key_values("Metadata key=value pairs (comma-separated, optional):")
    chunk_size, chunk_overlap, chunk_mode = prompt_chunk_options(default_chunk_mode)
    return metadata, chunk_size, chunk_overlap, chunk_mode


def prompt_chunk_options(
    default_mode: str,
    default_chunk_size: int | None = None,
    default_chunk_overlap: int | None = None,
) -> tuple[int | None, int | None, str]:
    chunk_mode = prompt_select(
        "Chunk mode:",
        [mode.value for mode in ChunkMode],
        default=default_mode,
    )
    chunk_size = prompt_optional_int("Chunk size (optional):", default=default_chunk_size)
    chunk_overlap = prompt_optional_int("Chunk overlap (optional):", default=default_chunk_overlap)
    return chunk_size, chunk_overlap, chunk_mode


def prompt_collection(message: str = "Collection:") -> str:
    collections = available_collections()
    if not collections:
        return prompt_text(message)
    choice = prompt_select(message, [*collections, MANUAL_COLLECTION])
    if choice == MANUAL_COLLECTION:
        return prompt_text("Collection name:")
    return choice


def available_collections() -> list[str]:
    try:
        return service.list_collections().collections
    except Exception:
        return []


def prompt_key_values(message: str) -> dict[str, object]:
    return parse_key_values(prompt_csv_values(message))


def prompt_csv_values(message: str) -> list[str]:
    raw = prompt_text(message, default="", required=False)
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_key_values(values: list[str] | None) -> dict[str, object]:
    parsed: dict[str, object] = {}
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"Expected key=value, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Expected non-empty key in: {item}")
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


def render_query_result(result: object, json_output: bool) -> None:
    if json_output:
        console.print(json.dumps(result.model_dump(), indent=2))
        return
    matches = getattr(result, "results", getattr(result, "matches", []))
    for index, match in enumerate(matches, start=1):
        source = match.metadata.get("source_name") or match.metadata.get("source_path") or ""
        body = (
            f"ID: {match.id}\n"
            f"Distance: {match.distance}\n"
            f"Source: {source}\n\n"
            f"{match.text}"
        )
        console.print(Panel(body, title=f"Result {index}", expand=False))


def render_smart_query_result(result: object, json_output: bool) -> None:
    if json_output:
        console.print(json.dumps(result.model_dump(), indent=2))
        return
    if hasattr(result, "error"):
        console.print(f"{result.error}: {result.message}")
        console.print(f"Fallback: {result.fallback}")
        return
    console.print(Panel(result.answer, title=f"Answer ({result.confidence})", expand=False))
    if result.sources:
        table = Table("Chunk ID", "Document", "Title", "Source")
        for source in result.sources:
            table.add_row(source.chunk_id, source.document_id, source.title, source.source_path)
        console.print(table)
    if result.searches:
        table = Table("Query", "Target", "Results", "Reason")
        for search in result.searches:
            table.add_row(search.query, search.target, str(search.result_count), search.reason)
        console.print(table)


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


def prompt_select(message: str, choices: list[str], default: str | None = None) -> str:
    from InquirerPy import inquirer

    return str(inquirer.select(message=message, choices=choices, default=default).execute())


def prompt_text(
    message: str,
    default: str = "",
    required: bool = True,
    multiline: bool = False,
) -> str:
    from InquirerPy import inquirer

    value = inquirer.text(
        message=message,
        default=default,
        validate=(lambda result: bool(str(result).strip()) or not required),
        invalid_message="This field is required.",
        multiline=multiline,
    ).execute()
    return str(value)


def prompt_confirm(message: str, default: bool = False) -> bool:
    from InquirerPy import inquirer

    return bool(inquirer.confirm(message=message, default=default).execute())


def prompt_path(
    message: str,
    only_files: bool = False,
    only_directories: bool = False,
) -> str:
    from InquirerPy import inquirer
    from InquirerPy.validator import PathValidator

    return str(
        inquirer.filepath(
            message=message,
            only_files=only_files,
            only_directories=only_directories,
            validate=PathValidator(
                is_file=only_files,
                is_dir=only_directories,
                message="Path does not match the expected type.",
            ),
        ).execute()
    )


def prompt_int(message: str, default: int) -> int:
    value = prompt_text(message, default=str(default))
    return int(value)


def prompt_optional_int(message: str, default: int | None = None) -> int | None:
    value = prompt_text(
        message,
        default="" if default is None else str(default),
        required=False,
    ).strip()
    return int(value) if value else None


if __name__ == "__main__":
    main()
