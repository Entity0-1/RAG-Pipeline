"""Readable, validated JSON persistence for local search indexes."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from .indexing import Posting, SearchIndex
from .models import Chunk, MetadataValue
from .tokenization import TOKENIZER_VERSION


INDEX_FORMAT = "grounded-search-index"
INDEX_SCHEMA_VERSION = 1


class IndexFormatError(ValueError):
    """Raised when a saved index is invalid or incompatible."""


def save_index(index: SearchIndex, path: Path) -> None:
    """Atomically save *index* as human-readable JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _index_to_payload(index)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(
                payload,
                temporary_file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def load_index(path: Path) -> SearchIndex:
    """Load an index and validate its schema, tokenizer, and statistics."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Index does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected an index file: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexFormatError(f"Index is not valid UTF-8 JSON: {path}") from exc

    try:
        return _index_from_payload(payload)
    except IndexFormatError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise IndexFormatError(f"Index contains invalid data: {exc}") from exc


def _index_to_payload(index: SearchIndex) -> dict[str, Any]:
    return {
        "format": INDEX_FORMAT,
        "schema_version": INDEX_SCHEMA_VERSION,
        "tokenizer_version": index.tokenizer_version,
        "summary": {
            "document_count": index.document_count,
            "vocabulary_size": index.vocabulary_size,
            "average_document_length": index.average_document_length,
        },
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "location": chunk.location,
                "text": chunk.text,
                "chunk_index": chunk.chunk_index,
                "word_start": chunk.word_start,
                "word_end": chunk.word_end,
                "metadata": chunk.metadata,
            }
            for chunk in index.chunks
        ],
        "document_lengths": list(index.document_lengths),
        "postings": {
            term: [
                [posting.document_index, posting.term_frequency]
                for posting in term_postings
            ]
            for term, term_postings in index.postings.items()
        },
    }


def _index_from_payload(payload: object) -> SearchIndex:
    if not isinstance(payload, dict):
        raise IndexFormatError("Index root must be a JSON object")
    if payload.get("format") != INDEX_FORMAT:
        raise IndexFormatError(f"Unsupported index format: {payload.get('format')!r}")
    if payload.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise IndexFormatError(
            f"Unsupported index schema version: {payload.get('schema_version')!r}"
        )

    tokenizer_version = _require_int(payload.get("tokenizer_version"), "tokenizer_version")
    if tokenizer_version != TOKENIZER_VERSION:
        raise IndexFormatError(
            "Index tokenizer version does not match this application; rebuild the index"
        )

    chunks_value = payload.get("chunks")
    if not isinstance(chunks_value, list):
        raise IndexFormatError("chunks must be a JSON array")
    chunks = tuple(_chunk_from_payload(value) for value in chunks_value)

    lengths_value = payload.get("document_lengths")
    if not isinstance(lengths_value, list):
        raise IndexFormatError("document_lengths must be a JSON array")
    document_lengths = tuple(
        _require_int(value, f"document_lengths[{position}]")
        for position, value in enumerate(lengths_value)
    )

    postings_value = payload.get("postings")
    if not isinstance(postings_value, dict):
        raise IndexFormatError("postings must be a JSON object")
    postings: dict[str, tuple[Posting, ...]] = {}
    for term, values in postings_value.items():
        if not isinstance(term, str) or not term:
            raise IndexFormatError("posting terms must be non-empty strings")
        if not isinstance(values, list):
            raise IndexFormatError(f"postings[{term!r}] must be a JSON array")
        postings[term] = tuple(
            _posting_from_payload(value, term=term, position=position)
            for position, value in enumerate(values)
        )

    index = SearchIndex(
        chunks=chunks,
        postings=postings,
        document_lengths=document_lengths,
        tokenizer_version=tokenizer_version,
    )
    _validate_summary(payload.get("summary"), index)
    return index


def _chunk_from_payload(value: object) -> Chunk:
    if not isinstance(value, dict):
        raise IndexFormatError("Each chunk must be a JSON object")

    metadata_value = value.get("metadata")
    if not isinstance(metadata_value, dict):
        raise IndexFormatError("Chunk metadata must be a JSON object")
    metadata: dict[str, MetadataValue] = {}
    for key, item in metadata_value.items():
        if not isinstance(key, str) or not isinstance(item, (str, int, float, bool)):
            raise IndexFormatError("Chunk metadata must contain scalar values")
        metadata[key] = item

    return Chunk(
        chunk_id=_require_string(value.get("chunk_id"), "chunk_id"),
        source=_require_string(value.get("source"), "source"),
        location=_require_string(value.get("location"), "location"),
        text=_require_string(value.get("text"), "text"),
        chunk_index=_require_int(value.get("chunk_index"), "chunk_index"),
        word_start=_require_int(value.get("word_start"), "word_start"),
        word_end=_require_int(value.get("word_end"), "word_end"),
        metadata=metadata,
    )


def _posting_from_payload(value: object, *, term: str, position: int) -> Posting:
    if not isinstance(value, list) or len(value) != 2:
        raise IndexFormatError(
            f"postings[{term!r}][{position}] must contain a document index and frequency"
        )
    return Posting(
        document_index=_require_int(value[0], "posting document index"),
        term_frequency=_require_int(value[1], "posting term frequency"),
    )


def _validate_summary(value: object, index: SearchIndex) -> None:
    if not isinstance(value, dict):
        raise IndexFormatError("summary must be a JSON object")
    if value.get("document_count") != index.document_count:
        raise IndexFormatError("summary document count does not match the index")
    if value.get("vocabulary_size") != index.vocabulary_size:
        raise IndexFormatError("summary vocabulary size does not match the index")

    average = value.get("average_document_length")
    if isinstance(average, bool) or not isinstance(average, (int, float)):
        raise IndexFormatError("summary average document length must be numeric")
    if not math.isclose(float(average), index.average_document_length):
        raise IndexFormatError("summary average document length does not match the index")


def _require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise IndexFormatError(f"{field_name} must be a string")
    return value


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IndexFormatError(f"{field_name} must be an integer")
    return value
