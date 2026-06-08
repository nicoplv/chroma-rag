from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .chroma_inspector import ChromaInspector, CollectionSummary, CollectionTarget, DbRecord

ACTION_BROWSE = "Browse collection"
ACTION_RENAME = "Rename collection"
ACTION_DELETE = "Delete collection"
ACTION_REFRESH = "Refresh"
ACTION_EXIT = "Exit inspectdb"

PAGE_EXIT = "Exit"
PAGE_PREVIOUS = "Prev"
PAGE_NEXT = "Next"

DEFAULT_PAGE_SIZE = 25

console = Console()


def run_inspector(path: str | Path | None = None) -> None:
    inspector = ChromaInspector(path)
    while True:
        console.print(f"\n[bold]Chroma DB:[/bold] {inspector.path}")
        action = prompt_select(
            "Inspect DB:",
            [
                ACTION_BROWSE,
                ACTION_RENAME,
                ACTION_DELETE,
                ACTION_REFRESH,
                ACTION_EXIT,
            ],
        )
        if action == ACTION_EXIT:
            return
        if action == ACTION_REFRESH:
            inspector = ChromaInspector(inspector.path)
            continue
        if action == ACTION_BROWSE:
            browse_collection(inspector)
        if action == ACTION_RENAME:
            rename_collection(inspector)
        if action == ACTION_DELETE:
            delete_collection(inspector)


def browse_collection(inspector: ChromaInspector) -> None:
    target = prompt_collection_target(inspector)
    if target is None:
        return

    member = prompt_physical_member(target)
    if member is None:
        return

    page_size = DEFAULT_PAGE_SIZE
    offset = 0
    while True:
        records = inspector.get_records(member.name, limit=page_size, offset=offset)
        record_labels = {_record_label(record): record for record in records}
        choices = [PAGE_EXIT, PAGE_PREVIOUS]
        choices.extend(record_labels)
        if len(records) == page_size:
            choices.append(PAGE_NEXT)

        action = prompt_select(f"{member.name} records:", choices)
        if action == PAGE_EXIT:
            return
        if action == PAGE_NEXT:
            offset += page_size
            continue
        if action == PAGE_PREVIOUS:
            offset = max(0, offset - page_size)
            continue
        record = record_labels[action]
        console.print(Panel(_record_preview_text(record), title="Record", expand=False))


def rename_collection(inspector: ChromaInspector) -> None:
    target = prompt_collection_target(inspector)
    if target is None:
        return

    new_name = prompt_text("New collection name:")
    try:
        renames = inspector.plan_rename_collection_target(target, new_name)
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        return

    render_rename_plan(renames)
    if not prompt_confirm("Rename these collections?", default=False):
        console.print("Rename cancelled.")
        return

    try:
        inspector.rename_collection_target(target, new_name)
    except (RuntimeError, ValueError) as error:
        console.print(f"[red]{error}[/red]")
        return
    console.print(f"Renamed collection [bold]{target.name}[/bold] to [bold]{new_name.strip()}[/bold].")


def delete_collection(inspector: ChromaInspector) -> None:
    target = prompt_collection_target(inspector)
    if target is None:
        return

    render_delete_plan(target)
    if not prompt_confirm("Delete these collections?", default=False):
        console.print("Delete cancelled.")
        return

    deleted = inspector.delete_collection_target(target)
    console.print(f"Deleted {len(deleted)} collection(s).")


def prompt_collection_target(inspector: ChromaInspector) -> CollectionTarget | None:
    targets = inspector.list_collection_targets()
    if not targets:
        console.print(f"No collections found in {inspector.path}.")
        return None

    labels = {_target_label(target): target for target in targets}
    choice = prompt_select("Collection:", list(labels))
    return labels[choice]


def prompt_physical_member(target: CollectionTarget) -> CollectionSummary | None:
    if len(target.members) == 1:
        return target.members[0]

    labels = {_member_label(member): member for member in target.members}
    choice = prompt_select("Physical collection:", list(labels))
    return labels[choice]


def render_rename_plan(renames: list[tuple[str, str]]) -> None:
    table = Table(title="Rename plan")
    table.add_column("Current")
    table.add_column("New")
    for old_name, new_name in renames:
        table.add_row(old_name, new_name)
    console.print(table)


def render_delete_plan(target: CollectionTarget) -> None:
    table = Table(title=f"Delete {target.name}")
    table.add_column("Physical collection")
    table.add_column("Records")
    for member in target.members:
        table.add_row(member.name, str(member.count))
    console.print(table)


def prompt_select(message: str, choices: list[str], default: str | None = None) -> str:
    from InquirerPy import inquirer

    return str(inquirer.select(message=message, choices=choices, default=default).execute())


def prompt_text(message: str, default: str = "", required: bool = True) -> str:
    from InquirerPy import inquirer

    value = inquirer.text(
        message=message,
        default=default,
        validate=(lambda result: bool(str(result).strip()) or not required),
        invalid_message="This field is required.",
    ).execute()
    return str(value)


def prompt_confirm(message: str, default: bool = False) -> bool:
    from InquirerPy import inquirer

    return bool(inquirer.confirm(message=message, default=default).execute())


def _target_label(target: CollectionTarget) -> str:
    members = ", ".join(target.member_names)
    return f"{target.name} [{target.kind}, {target.count} records] - {members}"


def _member_label(member: CollectionSummary) -> str:
    return f"{member.name} [{member.count} records]"


def _record_label(record: DbRecord) -> str:
    return f"{record.id} - {_preview(record.document, 80)}"


def _record_preview_text(record: DbRecord) -> str:
    metadata = json.dumps(record.metadata, indent=2, sort_keys=True)
    return f"ID: {record.id}\n\nMetadata:\n{metadata}\n\nDocument:\n{record.document}"


def _preview(value: str, limit: int = 120) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 1]}..."
