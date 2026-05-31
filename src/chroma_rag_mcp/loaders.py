from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".jsonl", ".csv"}


@dataclass(frozen=True)
class FileRecord:
    path: Path
    text: str


def load_file(file_path: str | Path) -> FileRecord:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return FileRecord(path=path, text=path.read_text(encoding="utf-8"))


def find_files(
    folder_path: str | Path,
    glob_pattern: str,
    supported_extensions: set[str] | None = None,
) -> list[Path]:
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")

    extensions = supported_extensions or SUPPORTED_EXTENSIONS
    files = [
        path
        for path in folder.glob(glob_pattern)
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(files)
