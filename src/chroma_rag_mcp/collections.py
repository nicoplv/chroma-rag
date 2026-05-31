from __future__ import annotations


CHUNKS_SUFFIX = "__chunks"
GROUP_SUMMARIES_SUFFIX = "__group_summaries"
DOCUMENT_SUMMARIES_SUFFIX = "__document_summaries"
METADATA_SUFFIX = "__metadata"

COLLECTION_SUFFIXES = (
    CHUNKS_SUFFIX,
    GROUP_SUMMARIES_SUFFIX,
    DOCUMENT_SUMMARIES_SUFFIX,
    METADATA_SUFFIX,
)


def chunks_collection(collection_name: str) -> str:
    return f"{collection_name}{CHUNKS_SUFFIX}"


def group_summaries_collection(collection_name: str) -> str:
    return f"{collection_name}{GROUP_SUMMARIES_SUFFIX}"


def document_summaries_collection(collection_name: str) -> str:
    return f"{collection_name}{DOCUMENT_SUMMARIES_SUFFIX}"


def metadata_collection(collection_name: str) -> str:
    return f"{collection_name}{METADATA_SUFFIX}"


def physical_collections(collection_name: str) -> list[str]:
    return [
        chunks_collection(collection_name),
        group_summaries_collection(collection_name),
        document_summaries_collection(collection_name),
        metadata_collection(collection_name),
    ]


def logical_collection_name(collection_name: str) -> str:
    for suffix in COLLECTION_SUFFIXES:
        if collection_name.endswith(suffix):
            return collection_name[: -len(suffix)]
    return collection_name


def logical_collection_names(collection_names: list[str]) -> list[str]:
    return sorted({logical_collection_name(name) for name in collection_names})
