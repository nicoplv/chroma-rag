from chroma_rag_mcp import inspector_cli
from chroma_rag_mcp.chroma_inspector import CollectionSummary, CollectionTarget, DbRecord
from chroma_rag_mcp.inspector_cli import _preview, _record_preview_text


def test_record_preview_text_includes_full_record() -> None:
    record = DbRecord(
        id="note::chunk_0",
        document="hello world",
        metadata={"kind": "chunk", "source_name": "note.md"},
    )

    preview = _record_preview_text(record)

    assert "ID: note::chunk_0" in preview
    assert '"kind": "chunk"' in preview
    assert "Document:\nhello world" in preview


def test_preview_truncates_long_documents() -> None:
    preview = _preview("a" * 130, limit=12)

    assert preview == "aaaaaaaaaaa..."


def test_browse_collection_lists_navigation_and_records_without_table(monkeypatch) -> None:
    target = CollectionTarget(
        name="docs",
        kind="logical",
        members=(CollectionSummary(name="docs__chunks", count=50),),
    )
    first_page = [
        DbRecord(id=f"entry-{index}", document=f"document {index}", metadata={})
        for index in range(1, 26)
    ]
    second_page = [
        DbRecord(id=f"entry-{index}", document=f"document {index}", metadata={})
        for index in range(26, 28)
    ]

    class FakeInspector:
        def get_records(self, collection_name: str, limit: int, offset: int) -> list[DbRecord]:
            assert collection_name == "docs__chunks"
            assert limit == 25
            return first_page if offset == 0 else second_page

    prompts: list[list[str]] = []
    actions = iter([inspector_cli.PAGE_NEXT, inspector_cli.PAGE_PREVIOUS, inspector_cli.PAGE_EXIT])
    monkeypatch.setattr(inspector_cli, "prompt_collection_target", lambda inspector: target)
    monkeypatch.setattr(inspector_cli, "prompt_physical_member", lambda selected: selected.members[0])
    monkeypatch.setattr(inspector_cli, "prompt_select", lambda message, choices, default=None: prompts.append(choices) or next(actions))

    inspector_cli.browse_collection(FakeInspector())

    assert not hasattr(inspector_cli, "render_records")
    assert prompts[0][0:2] == [inspector_cli.PAGE_EXIT, inspector_cli.PAGE_PREVIOUS]
    assert prompts[0][2].startswith("entry-1 - document 1")
    assert prompts[0][-1] == inspector_cli.PAGE_NEXT
    assert prompts[1][0:2] == [inspector_cli.PAGE_EXIT, inspector_cli.PAGE_PREVIOUS]
    assert prompts[1][2].startswith("entry-26 - document 26")
    assert prompts[1][-1].startswith("entry-27 - document 27")
