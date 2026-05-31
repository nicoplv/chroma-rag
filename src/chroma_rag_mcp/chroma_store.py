from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb

from .config import get_settings
from .embeddings import get_embedding_function
from .schemas import QueryMatch, QueryResult

logger = logging.getLogger(__name__)


class ChromaStore:
    def __init__(self, path: str | Path | None = None) -> None:
        settings = get_settings()
        self.path = Path(path) if path is not None else settings.chroma_path
        self.path.mkdir(parents=True, exist_ok=True)
        logger.info("Using ChromaDB path: %s", self.path)
        self.client = chromadb.PersistentClient(path=str(self.path))

    def get_collection(self, collection_name: str):
        _validate_collection_name(collection_name)
        return self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=get_embedding_function(),
        )

    def upsert(
        self,
        collection_name: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> int:
        if not ids:
            return 0
        collection = self.get_collection(collection_name)
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Upserted %s chunks into %s", len(ids), collection_name)
        return len(ids)

    def query(
        self,
        collection_name: str,
        query: str,
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> QueryResult:
        collection = self.get_collection(collection_name)
        result = collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        matches = [
            QueryMatch(
                id=item_id,
                text=documents[index] or "",
                metadata=metadatas[index] or {},
                distance=distances[index] if index < len(distances) else None,
            )
            for index, item_id in enumerate(ids)
        ]
        logger.info("Queried %s with top-k=%s", collection_name, n_results)
        return QueryResult(collection_name=collection_name, query=query, matches=matches)

    def list_collections(self) -> list[str]:
        collections = self.client.list_collections()
        names: list[str] = []
        for collection in collections:
            names.append(collection if isinstance(collection, str) else collection.name)
        return sorted(names)

    def count(self, collection_name: str) -> int:
        return int(self.get_collection(collection_name).count())

    def delete_document(self, collection_name: str, document_id: str) -> bool:
        collection = self.get_collection(collection_name)
        collection.delete(where={"document_id": document_id})
        logger.info("Deleted document %s from %s", document_id, collection_name)
        return True

    def delete_collection(self, collection_name: str) -> str:
        _validate_collection_name(collection_name)
        self.client.delete_collection(name=collection_name)
        logger.info("Deleted collection %s", collection_name)
        return collection_name


def _validate_collection_name(collection_name: str) -> None:
    if not collection_name or not collection_name.strip():
        raise ValueError("collection_name is required")


_store: ChromaStore | None = None


def get_store() -> ChromaStore:
    global _store
    if _store is None:
        _store = ChromaStore()
    return _store


def set_store(store: ChromaStore | None) -> None:
    global _store
    _store = store
