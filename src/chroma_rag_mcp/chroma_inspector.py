from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from .collections import COLLECTION_SUFFIXES, logical_collection_name
from .config import get_settings


@dataclass(frozen=True)
class CollectionSummary:
    name: str
    count: int


@dataclass(frozen=True)
class CollectionTarget:
    name: str
    kind: str
    members: tuple[CollectionSummary, ...]

    @property
    def count(self) -> int:
        return sum(member.count for member in self.members)

    @property
    def member_names(self) -> list[str]:
        return [member.name for member in self.members]


@dataclass(frozen=True)
class DbRecord:
    id: str
    document: str
    metadata: dict[str, Any]


class ChromaInspector:
    def __init__(self, path: str | Path | None = None) -> None:
        settings = get_settings()
        self.path = Path(path) if path is not None else settings.chroma_path
        self.client = chromadb.PersistentClient(path=str(self.path))

    def list_collections(self) -> list[CollectionSummary]:
        summaries: list[CollectionSummary] = []
        for collection_ref in self.client.list_collections():
            name = collection_ref if isinstance(collection_ref, str) else collection_ref.name
            collection = self.client.get_collection(name=name)
            summaries.append(CollectionSummary(name=name, count=int(collection.count())))
        return sorted(summaries, key=lambda item: item.name)

    def list_collection_targets(self) -> list[CollectionTarget]:
        grouped: dict[tuple[str, str], list[CollectionSummary]] = {}
        for collection in self.list_collections():
            if _has_logical_suffix(collection.name):
                key = ("logical", logical_collection_name(collection.name))
            else:
                key = ("raw", collection.name)
            grouped.setdefault(key, []).append(collection)

        targets = [
            CollectionTarget(
                name=name,
                kind=kind,
                members=tuple(sorted(members, key=lambda item: item.name)),
            )
            for (kind, name), members in grouped.items()
        ]
        return sorted(targets, key=lambda item: (item.name, item.kind))

    def get_records(
        self,
        collection_name: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DbRecord]:
        collection = self.client.get_collection(name=collection_name)
        result = collection.get(
            limit=limit,
            offset=offset,
            include=["documents", "metadatas"],
        )
        ids = result.get("ids", [])
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        records: list[DbRecord] = []
        for index, record_id in enumerate(ids):
            document = documents[index] if index < len(documents) else ""
            metadata = metadatas[index] if index < len(metadatas) else {}
            records.append(
                DbRecord(
                    id=record_id,
                    document=document or "",
                    metadata=metadata or {},
                )
            )
        return records

    def delete_collection(self, collection_name: str) -> None:
        self.client.delete_collection(name=collection_name)

    def delete_collection_target(self, target: CollectionTarget) -> list[str]:
        deleted: list[str] = []
        for member_name in target.member_names:
            self.delete_collection(member_name)
            deleted.append(member_name)
        return deleted

    def rename_collection_target(self, target: CollectionTarget, new_name: str) -> list[tuple[str, str]]:
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("New collection name is required.")

        renames = self.plan_rename_collection_target(target, new_name)
        for old_name, renamed_name in renames:
            collection = self.client.get_collection(name=old_name)
            modify = getattr(collection, "modify", None)
            if modify is None:
                raise RuntimeError("This ChromaDB version does not support collection rename.")
            modify(name=renamed_name)
        return renames

    def plan_rename_collection_target(self, target: CollectionTarget, new_name: str) -> list[tuple[str, str]]:
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("New collection name is required.")

        if target.kind == "logical":
            renames = [
                (member.name, f"{new_name}{member.name[len(target.name):]}")
                for member in target.members
            ]
        else:
            renames = [(target.name, new_name)]

        existing = {collection.name for collection in self.list_collections()}
        original = {old_name for old_name, _ in renames}
        collisions = sorted(
            renamed_name
            for _, renamed_name in renames
            if renamed_name in existing and renamed_name not in original
        )
        if collisions:
            raise ValueError(f"Destination collection already exists: {', '.join(collisions)}")
        return renames


def _has_logical_suffix(collection_name: str) -> bool:
    return any(collection_name.endswith(suffix) for suffix in COLLECTION_SUFFIXES)
