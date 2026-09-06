"""Split loaded document sections into deterministic overlapping windows."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

from .models import Chunk, DocumentSection


DEFAULT_MAX_WORDS = 180
DEFAULT_OVERLAP_WORDS = 30
_WORD = re.compile(r"\S+")


def chunk_sections(
    sections: Iterable[DocumentSection],
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Chunk several sections while preserving their original order."""

    _validate_window(max_words=max_words, overlap_words=overlap_words)
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(
            chunk_section(
                section,
                max_words=max_words,
                overlap_words=overlap_words,
            )
        )
    return chunks


def chunk_section(
    section: DocumentSection,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    """Split one section into word windows with a repeated context overlap."""

    _validate_window(max_words=max_words, overlap_words=overlap_words)
    word_matches = list(_WORD.finditer(section.text))
    if not word_matches:
        return []

    chunks: list[Chunk] = []
    word_start = 0
    chunk_index = 0

    while word_start < len(word_matches):
        word_end = min(word_start + max_words, len(word_matches))
        character_start = word_matches[word_start].start()
        character_end = word_matches[word_end - 1].end()
        chunk_text = section.text[character_start:character_end].strip()
        chunk_id = _make_chunk_id(
            source=section.source,
            location=section.location,
            chunk_index=chunk_index,
            text=chunk_text,
        )

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                source=section.source,
                location=section.location,
                text=chunk_text,
                chunk_index=chunk_index,
                word_start=word_start,
                word_end=word_end,
                metadata=dict(section.metadata),
            )
        )

        if word_end == len(word_matches):
            break
        word_start = word_end - overlap_words
        chunk_index += 1

    return chunks


def _validate_window(*, max_words: int, overlap_words: int) -> None:
    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")


def _make_chunk_id(
    *,
    source: str,
    location: str,
    chunk_index: int,
    text: str,
) -> str:
    """Create a reproducible identifier from a chunk's origin and content."""

    identity = "\x1f".join((source, location, str(chunk_index), text))
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return f"chunk_{digest}"
