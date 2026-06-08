# Chroma RAG MCP

Local-first ChromaDB-backed RAG tools exposed through an MCP server and CLI.

By default, this project stores and retrieves text chunks:

```text
load data -> chunk -> embed -> store in ChromaDB -> retrieve relevant chunks
```

It can also optionally answer questions through `ask_collection` when a local or
OpenAI-compatible LLM provider is configured.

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
SMART_QUERY_ENABLED=false
LLM_INGEST_ENRICHMENT_ENABLED=false
LLM_PROVIDER=none
LLM_MODEL=qwen3:8b
LLM_BASE_URL=http://localhost:11434
LLM_API_KEY=
INGESTION_FAST_MODEL=
INGESTION_QUALITY_MODEL=
SMART_QUERY_MODEL=
INGESTION_LLM_BATCH_SIZE=8
INGESTION_MAX_CONCURRENT_FAST_LLM_CALLS=4
SMART_QUERY_MAX_SEARCHES=3
SMART_QUERY_CONTEXT_MAX_TOKENS=12000
SMART_QUERY_DEFAULT_MODE=auto
```

## CLI

Start the interactive CLI:

```bash
uv run chroma-rag
```

The menu guides you through setup, model downloads, text/file/folder/JSONL ingestion,
raw semantic searches, smart asks, collection inspection, counts, deletes, and the
database explorer. Required fields are prompted first; optional metadata, filters,
chunking settings, top-k, search targets, and JSON output are available from each flow's
advanced options prompt.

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
- `search_collection`
- `query_collection`
- `ask_collection`
- `list_collections`
- `collection_count`
- `delete_document`
- `delete_collection`

## Supported Inputs

File and folder ingestion use Docling hierarchical chunking by default.
Use `--chunk-mode character` for the original character chunking behavior, or `--chunk-mode none` to store the full input as a single chunk.

Raw text ingestion defaults to character chunking. JSONL ingestion defaults to no chunking, which is recommended for pre-chunked datasets.

Hierarchical file ingestion supports Docling-backed formats such as `.md`, `.html`, `.csv`, `.pdf`, `.docx`, `.pptx`, `.xlsx`, and simple text-like files including `.txt`, `.json`, and `.jsonl`.

## LLM Ingest Enrichment

Set `LLM_INGEST_ENRICHMENT_ENABLED=true` with a configured LLM provider to generate
chunk titles, chunk descriptions, chunk keywords, chunk topics, real group summaries,
keywords, tags, document summaries, and main topics during ingestion. Enrichment is
best-effort: if the provider is disabled, unavailable, or
returns invalid JSON, ingest still succeeds with deterministic fallback summaries.

You can route ingestion and smart-query tasks to different models on the same
OpenAI-compatible server. `LLM_PROVIDER`, `LLM_BASE_URL`, and `LLM_API_KEY` remain
shared; only the model name changes per task:

```bash
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_MODEL=<fallback-model>
INGESTION_FAST_MODEL=<small-3b-or-4b-instruct-model>
INGESTION_QUALITY_MODEL=mlx-community/Qwen3.5-9B-OptiQ-4bit
SMART_QUERY_MODEL=mlx-community/Qwen3.5-9B-OptiQ-4bit
```

Unset task-specific model values fall back to `LLM_MODEL`. The fast ingestion model
is used for chunk-level enrichment; the quality model is used for group and document
summaries; the smart-query model is used for `ask_collection` planning and answers.

LLM enrichment adds model calls to ingestion, so it can increase local runtime or
provider cost. Raw chunk storage remains unchanged.
