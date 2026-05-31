from chroma_rag_mcp import setup


def test_download_model_uses_chroma_embedding_function(monkeypatch) -> None:
    calls: list[object] = []

    class FakeEmbeddingFunction:
        def __call__(self, texts):
            calls.append(texts)

    monkeypatch.setattr(
        setup,
        "get_embedding_function",
        lambda model_name: FakeEmbeddingFunction(),
    )

    assert setup.download_model("test/model") == "test/model"
    assert calls == [["model cache warmup"]]


def test_warm_docling_assets_uses_docling_warmup(monkeypatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(setup, "warm_docling", lambda: calls.append(True))

    setup.warm_docling_assets()

    assert calls == [True]
