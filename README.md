# Chroma RAG MCP

Local-first ChromaDB-backed RAG tools exposed through an MCP server and CLI.

This project only stores and retrieves text chunks:

```text
load data -> chunk -> embed -> store in ChromaDB -> retrieve relevant chunks
```

It does not generate answers, call chat/completion APIs, or include project-specific extraction logic.

## Install

```bash
uv sync
```

The first ingestion or query may download the configured Sentence Transformers model.
Hierarchical file ingestion uses Docling and may initialize format-specific assets on first use.

## Configuration

Copy `.env.example` or export values directly:

```bash
CHROMA_PATH=./storage/chroma
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
DEFAULT_CHUNK_SIZE=1000
DEFAULT_CHUNK_OVERLAP=150
DEFAULT_TOP_K=5
HF_TOKEN=
```

## CLI

Create a local `.env` interactively:

```bash
uv run chroma-rag setup
```

Download or refresh the configured embedding model cache and warm Docling:

```bash
uv run chroma-rag download-model
uv run chroma-rag download-model --model sentence-transformers/all-MiniLM-L6-v2
```

```bash
uv run chroma-rag ingest-file --collection docs --file ./notes.md
uv run chroma-rag ingest-file --collection docs --file ./paper.pdf
uv run chroma-rag ingest-file --collection docs --file ./notes.md --chunk-mode character --chunk-size 1000
uv run chroma-rag ingest-file --collection docs --file ./notes.md --chunk-mode none
uv run chroma-rag ingest-folder --collection docs --folder ./documents --glob "**/*.md"
uv run chroma-rag ingest-jsonl --collection corpus --file ./chunks.jsonl --text-field text --id-field chunk_id
uv run chroma-rag ingest-jsonl --collection corpus --file ./chunks.jsonl --text-field text --id-field chunk_id --chunk-mode hierarchical
uv run chroma-rag query --collection docs --query "What does this say about RAG?" --top-k 5
uv run chroma-rag list-collections
uv run chroma-rag count --collection docs
```

Raw text can be passed directly or through stdin:

```bash
echo "Some text" | uv run chroma-rag ingest-text --collection docs --id stdin_note
uv run chroma-rag ingest-text --collection docs --id note --text "# Title" --chunk-mode hierarchical
```

Use JSON output where supported:

```bash
uv run chroma-rag query --collection docs --query "RAG" --json
```

## MCP Server

```bash
uv run chroma-rag-mcp
```

or:

```bash
uv run python -m chroma_rag_mcp.server
```

Available tools:

- `ingest_text`
- `ingest_file`
- `ingest_folder`
- `ingest_jsonl`
- `query_collection`
- `list_collections`
- `collection_count`
- `delete_document`
- `delete_collection`

## Supported Inputs

File and folder ingestion use Docling hierarchical chunking by default.
Use `--chunk-mode character` for the original character chunking behavior, or `--chunk-mode none` to store the full input as a single chunk.

Raw text ingestion defaults to character chunking. JSONL ingestion defaults to no chunking, which is recommended for pre-chunked datasets.

Hierarchical file ingestion supports Docling-backed formats such as `.md`, `.html`, `.csv`, `.pdf`, `.docx`, `.pptx`, `.xlsx`, and simple text-like files including `.txt`, `.json`, and `.jsonl`.
