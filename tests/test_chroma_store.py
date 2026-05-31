from pathlib import Path

import numpy as np

from chroma_rag_mcp.chroma_store import ChromaStore


class TinyEmbeddingFunction:
    def name(self) -> str:
        return "default"

    def __call__(self, input):
        return self._embed(input)

    def embed_query(self, input):
        return self._embed(input)

    def embed_documents(self, input):
        return self._embed(input)

    def _embed(self, input):
        vectors = []
        for text in input:
            value = float(len(text))
            vowels = float(sum(1 for char in text.lower() if char in "aeiou"))
            vectors.append(np.array([value, vowels], dtype=np.float32))
        return vectors


def test_chroma_store_round_trip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "chroma_rag_mcp.chroma_store.get_embedding_function",
        lambda: TinyEmbeddingFunction(),
    )
    store = ChromaStore(path=tmp_path / "chroma")

    store.upsert(
        "docs",
        ["a::chunk_0", "b::chunk_0"],
        ["alpha", "zzzzzz"],
        [{"document_id": "a"}, {"document_id": "b"}],
    )

    assert store.list_collections() == ["docs"]
    assert store.count("docs") == 2
    assert store.query("docs", "alpha", 1).matches[0].id == "a::chunk_0"

    assert store.delete_document("docs", "a") is True
    assert store.count("docs") == 1
    assert store.delete_collection("docs") == "docs"
    assert store.list_collections() == []
