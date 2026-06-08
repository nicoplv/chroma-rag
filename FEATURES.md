# Chroma RAG MCP Features

This project provides a local-first retrieval layer backed by ChromaDB. It exposes the same core service through two user interfaces:

- an MCP server for agent/tool clients
- an interactive CLI for local setup, ingestion, querying, maintenance, and inspection

The project stores and retrieves text chunks by default. It can also optionally generate grounded answers through `ask_collection` when a local or OpenAI-compatible LLM provider is configured.

## Core Pipeline

The system follows this flow:

```text
load input -> chunk text -> embed chunks -> store in ChromaDB -> retrieve matching chunks
```

Ingested content is stored locally in a persistent ChromaDB database. The default storage path is `./storage/chroma`, configurable through `CHROMA_PATH`.

## Installation

Install dependencies with:

```bash
uv sync
```

The first ingestion or query may download the configured Sentence Transformers embedding model. Hierarchical file ingestion uses Docling and may also initialize Docling assets the first time it runs.

## Configuration

Configuration is read from environment variables and `.env` files.

| Variable | Default | Purpose |
| --- | --- | --- |
| `CHROMA_PATH` | `./storage/chroma` | Persistent ChromaDB directory. |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | Sentence Transformers model used for embeddings. |
| `DEFAULT_CHUNK_SIZE` | `1000` | Default character chunk size when character chunking is used. |
| `DEFAULT_CHUNK_OVERLAP` | `150` | Default character overlap between adjacent chunks. |
| `DEFAULT_TOP_K` | `5` | Default number of query matches returned. |
| `HF_TOKEN` | empty | Optional Hugging Face token for model download rate limits or private access. |
| `SMART_QUERY_ENABLED` | `false` | Enables or disables LLM-backed smart asking. |
| `LLM_INGEST_ENRICHMENT_ENABLED` | `false` | Enables best-effort LLM-generated ingest summaries, keywords, tags, and topics. |
| `LLM_PROVIDER` | `none` | LLM backend: `ollama`, `openai-compatible`, `lmstudio`, `mlx-server`, or `none`. |
| `LLM_MODEL` | `qwen3:8b` | Chat model used for smart query planning and answering. |
| `LLM_BASE_URL` | `http://localhost:11434` | Base URL for the configured OpenAI-compatible provider. |
| `LLM_API_KEY` | empty | Optional API key; local providers can leave it empty. |
| `SMART_QUERY_MAX_SEARCHES` | `3` | Maximum internal searches for one smart ask. |
| `SMART_QUERY_CONTEXT_MAX_TOKENS` | `12000` | Approximate maximum retrieved context sent to the LLM. |
| `SMART_QUERY_DEFAULT_MODE` | `auto` | Default smart query mode. |

The CLI setup flow can write these values to an `.env` file.

## MCP Server

Start the MCP server with:

```bash
uv run chroma-rag-mcp
```

or:

```bash
uv run python -m chroma_rag_mcp.server
```

The server is implemented with FastMCP and exposes local ChromaDB operations as MCP tools.

### MCP Tools

#### `ingest_text`

Ingest raw text into a logical collection.

Inputs:

- `collection_name`: logical collection name
- `document_id`: logical document identifier
- `text`: text to store
- `metadata`: optional metadata object
- `chunk_size`: optional chunk size override
- `chunk_overlap`: optional overlap override
- `chunk_mode`: `character`, `hierarchical`, or `none`; defaults to `character`

Returns the collection name, document ID, and number of chunks ingested.

#### `ingest_file`

Ingest one local file into a logical collection.

Inputs:

- `collection_name`: logical collection name
- `file_path`: path to the local file
- `document_id`: optional document ID; defaults to the file stem
- `metadata`: optional metadata object
- `chunk_size`: optional chunk size override
- `chunk_overlap`: optional overlap override
- `chunk_mode`: `hierarchical`, `character`, or `none`; defaults to `hierarchical`

Hierarchical file ingestion uses Docling for supported document formats. Character and no-chunk modes use the plain text loader.

#### `ingest_folder`

Ingest all supported files in a local folder that match a glob.

Inputs:

- `collection_name`: logical collection name
- `folder_path`: local folder path
- `glob_pattern`: glob pattern, defaulting to `**/*`
- `metadata`: optional metadata applied to each file
- `chunk_size`: optional chunk size override
- `chunk_overlap`: optional overlap override
- `chunk_mode`: `hierarchical`, `character`, or `none`; defaults to `hierarchical`

Folder ingestion derives document IDs from file stems. If duplicate stems are found, it uses the relative path to avoid collisions.

#### `ingest_jsonl`

Ingest JSONL rows using configurable text, ID, and metadata fields.

Inputs:

- `collection_name`: logical collection name
- `file_path`: path to a JSONL file
- `text_field`: field containing the text to ingest
- `id_field`: field containing the document ID
- `metadata_fields`: optional list of row fields to copy into metadata
- `chunk_size`: optional chunk size override; defaults to `0`
- `chunk_overlap`: optional overlap override; defaults to `0`
- `chunk_mode`: `none`, `character`, or `hierarchical`; defaults to `none`

Rows are skipped when they are invalid JSON, not objects, missing text, have blank text, or have a missing document ID.

#### `search_collection`

Search a logical collection with semantic similarity.

Inputs:

- `collection_name`: logical collection name
- `query`: search text
- `n_results`: optional result count; defaults to `DEFAULT_TOP_K`
- `where`: optional Chroma metadata filter
- `search_target`: `chunks`, `chunks_with_metadata`, `group_summaries`, or `document_summaries`; defaults to `chunks_with_metadata`

Raw searches do not call an LLM or generate a final answer. The default target searches the contextual chunk collection, so each returned document includes retrieval context such as document title, group path, group summary, and keywords.

#### `query_collection`

Deprecated alias for `search_collection` using the default `chunks_with_metadata` target. It remains available for compatibility during migration.

#### `ask_collection`

Ask a natural-language question over a collection and receive an LLM-generated answer grounded in retrieved Chroma context.

Inputs:

- `collection_name`: logical collection name
- `question`: natural-language question
- `where`: optional Chroma metadata filter
- `max_searches`: maximum internal searches; capped by `SMART_QUERY_MAX_SEARCHES`
- `n_results_per_search`: Chroma results requested for each planned search
- `answer_mode`: `concise`, `detailed`, or `bullet`
- `include_sources`: whether to include source records
- `query_mode`: `auto`, `fast`, `deep`, or `summary_first`

Smart asking uses a bounded workflow: plan searches with the configured LLM, call internal raw search, deduplicate and rank retrieved context, then ask the LLM to answer using only that context. If smart querying is disabled or the provider is unavailable, the tool returns a structured fallback pointing callers to `search_collection`.

#### `list_collections`

List logical collection names. Physical Chroma collections are grouped back into the logical names users created.

#### `collection_count`

Count stored chunks for a logical collection. This counts the plain chunk collection.

#### `delete_document`

Delete all records for a document ID from every physical collection that belongs to the logical collection.

#### `delete_collection`

Delete every physical Chroma collection that belongs to the logical collection.

## Interactive CLI

Start the CLI with:

```bash
uv run chroma-rag
```

The CLI is menu-driven and wraps the same service used by the MCP server. It is useful for local setup, manual ingestion, quick queries, and database maintenance.

### CLI Actions

| Action | Purpose |
| --- | --- |
| `Setup environment` | Write an `.env` file with Chroma path, embedding model, chunk defaults, top-k, and optional Hugging Face token. |
| `Download/cache model` | Warm the embedding model and Docling assets before first use. |
| `Ingest text` | Prompt for collection, document ID, text, and optional metadata/chunking. |
| `Ingest file` | Prompt for collection and file path, with optional document ID, metadata, and chunking. |
| `Ingest folder` | Prompt for collection, folder, glob pattern, metadata, and chunking, with progress display. |
| `Ingest JSONL` | Prompt for JSONL path, text field, ID field, optional metadata fields, and chunking, with progress display. |
| `Raw semantic search` | Search a collection and render rich result panels or JSON output. |
| `Smart ask` | Generate a grounded answer with sources and search trace when smart querying is configured. |
| `List collections` | Show logical collections. |
| `Count collection` | Show the number of chunks in a collection. |
| `Inspect DB` | Browse, rename, delete, and refresh Chroma collections directly. |
| `Delete document` | Delete one document ID from a logical collection after confirmation. |
| `Delete collection` | Delete a logical collection after confirmation. |
| `Exit` | Leave the CLI. |

When collections already exist, the CLI offers them as selectable choices and also allows manual entry of a new collection name.

### Advanced CLI Options

Most ingest and query flows have an advanced options prompt.

For ingestion, advanced options can include:

- custom metadata as comma-separated `key=value` pairs
- chunk mode selection
- chunk size override
- chunk overlap override
- optional document ID for file ingestion

For raw searches, advanced options can include:

- custom top-k
- metadata filters as comma-separated `key=value` pairs
- search target selection
- JSON output

For smart asks, advanced options can include:

- query mode
- answer mode
- maximum searches
- results per search
- metadata filters as comma-separated `key=value` pairs
- source inclusion
- JSON output

CLI scalar parsing converts `true` and `false` to booleans, integers to `int`, floating-point values to `float`, and leaves other values as strings.

## Database Inspector

The CLI includes an inspector for direct ChromaDB exploration.

Inspector actions:

- browse collections
- page through records
- preview record ID, metadata, and document text
- rename raw or logical collection targets
- delete raw or logical collection targets
- refresh the Chroma client view

Logical targets are groups of related physical collections. Renaming a logical target renames each physical collection with the same logical prefix. Delete actions show the affected physical collections and record counts before requiring confirmation.

## Chunking Modes

### `hierarchical`

Uses Docling conversion and Docling's hierarchical chunker. This is the default for file and folder ingestion.

Hierarchical chunks include structure-aware metadata when available, such as headings, group path, page information, and section-like grouping. Plain text passed through hierarchical mode is temporarily treated as Markdown so Docling can chunk it.

### `character`

Splits text by character count using chunk size and overlap. This is the default for raw text ingestion.

Validation rules:

- `chunk_size <= 0` stores the full text as one chunk
- `chunk_overlap` must be greater than or equal to `0`
- `chunk_overlap` must be smaller than `chunk_size`

### `none`

Stores each input document as a single chunk. This is the default for JSONL ingestion because JSONL files often contain already prepared records.

## Supported Inputs

Hierarchical ingestion supports Docling-backed formats plus simple text-like files:

- `.adoc`
- `.asciidoc`
- `.csv`
- `.docx`
- `.html`
- `.htm`
- `.json`
- `.jsonl`
- `.md`
- `.pdf`
- `.pptx`
- `.txt`
- `.xlsx`
- `.xml`

Character and no-chunk file loading support the plain text loader formats:

- `.txt`
- `.md`
- `.json`
- `.jsonl`
- `.csv`

## Storage Model

Each user-facing collection is a logical collection. In ChromaDB, one logical collection is stored as four physical collections:

| Physical suffix | Purpose |
| --- | --- |
| `__chunks` | Original chunk text and chunk metadata. |
| `__chunks_with_metadata` | Contextualized chunk text used for semantic queries. |
| `__group_summaries` | Section or document-level group summaries derived from chunk structure or LLM enrichment. |
| `__document_summaries` | Document-level summary records derived from ingested chunks or LLM enrichment. |

For example, a logical collection named `docs` creates these physical collections:

- `docs__chunks`
- `docs__chunks_with_metadata`
- `docs__group_summaries`
- `docs__document_summaries`

The MCP and main CLI mostly operate on logical names. The inspector can show and operate on the physical collections.

## Metadata

Every chunk stores system metadata such as:

- collection ID
- document ID
- chunk ID
- chunk index
- chunk count
- source type
- source path and file name when available
- source extension
- chunk mode
- group ID
- group title
- group path
- page range when available

Hierarchical chunks also store `chunker=docling_hierarchical`.

When `LLM_INGEST_ENRICHMENT_ENABLED=true` and an LLM provider is configured, ingestion
generates real group summaries, keywords, tags, document summaries, and main topics.
The enrichment is best-effort: provider errors or invalid JSON fall back to deterministic
excerpt-based summaries and keyword extraction, and raw chunk text is unchanged. Enrichment
adds model calls during ingestion, so it can increase runtime or provider cost.

Document summary records include metadata such as title, file name, source type, main topics, parser, chunker, ingestion version, content hash, and ingestion timestamp.

User-provided metadata is merged into stored metadata. Metadata is cleaned before it is sent to ChromaDB.

## Query Behavior

Raw searches embed the query text with the configured embedding model and search one physical collection for the logical collection.

Each result contains:

- `id`: chunk ID
- `text`: contextual chunk document returned from ChromaDB
- `metadata`: stored metadata
- `distance`: ChromaDB similarity distance

The CLI can render results as panels or print the raw JSON response.

Smart asks use the configured LLM provider through an OpenAI-compatible chat completions API. The workflow is bounded and never runs an unbounded agent loop.

## Maintenance Behavior

Deleting a document removes matching `document_id` records from all physical collections for the logical collection.

Deleting a collection removes all physical collections for that logical collection when they exist.

Renaming is available through the inspector. It checks for destination name collisions before applying the rename.

## What This Project Does Not Do

This project does not:

- implement agent behavior
- run unbounded retrieval or tool-use loops
- crawl remote websites
- sync with hosted vector databases
- provide authentication or multi-user access control
- perform domain-specific extraction beyond Docling conversion and chunk metadata

It is intended to be the local ingestion, storage, and retrieval layer that another application, agent, or MCP client can call.
