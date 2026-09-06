"""Shared data structures passed between retrieval pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias


MetadataValue: TypeAlias = str | int | float | bool


@dataclass(frozen=True, slots=True)
class DocumentSection:
    """A source-aware block of text produced by a document loader."""

    source: str
    location: str
    text: str
    metadata: dict[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("DocumentSection.source cannot be empty")
        if not self.location.strip():
            raise ValueError("DocumentSection.location cannot be empty")
        if not self.text.strip():
            raise ValueError("DocumentSection.text cannot be empty")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A searchable text window derived from one document section."""

    chunk_id: str
    source: str
    location: str
    text: str
    chunk_index: int
    word_start: int
    word_end: int
    metadata: dict[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id.strip():
            raise ValueError("Chunk.chunk_id cannot be empty")
        if not self.source.strip():
            raise ValueError("Chunk.source cannot be empty")
        if not self.location.strip():
            raise ValueError("Chunk.location cannot be empty")
        if not self.text.strip():
            raise ValueError("Chunk.text cannot be empty")
        if self.chunk_index < 0:
            raise ValueError("Chunk.chunk_index cannot be negative")
        if self.word_start < 0 or self.word_end <= self.word_start:
            raise ValueError("Chunk word range must be non-empty and increasing")

    @property
    def word_count(self) -> int:
        """Return the number of whitespace-delimited words in this chunk."""

        return self.word_end - self.word_start

    @property
    def citation(self) -> str:
        """Return a compact human-readable source reference."""

        return f"{self.source} ({self.location})"
