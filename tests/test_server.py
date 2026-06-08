import asyncio


def test_server_registers_expected_tools() -> None:
    from chroma_rag_mcp import server

    expected = {
        "ingest_text",
        "ingest_file",
        "ingest_folder",
        "ingest_jsonl",
        "search_collection",
        "query_collection",
        "ask_collection",
        "list_collections",
        "collection_count",
        "delete_document",
        "delete_collection",
    }

    actual = {tool.name for tool in asyncio.run(server.mcp.list_tools())}
    assert expected <= actual
