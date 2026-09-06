"""Application-level orchestration for building and searching a corpus."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS, chunk_sections
from .indexing import SearchIndex, build_index
from .loaders import discover_documents, load_directory
from .retrieval import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_TFIDF_WEIGHT,
    SearchResult,
    search,
)
from .storage import load_index, save_index


DEFAULT_DOCUMENTS_DIRECTORY = Path("data/documents")
DEFAULT_INDEX_PATH = Path("data/index/search-index.json")


@dataclass(frozen=True, slots=True)
class BuildReport:
    """Counts and settings from a successful corpus build."""

    document_count: int
    section_count: int
    chunk_count: int
    vocabulary_size: int
    max_words: int
    overlap_words: int
    index_path: Path


@dataclass(frozen=True, slots=True)
class CorpusSummary:
    """A small inspection view of an already-built index."""

    source_count: int
    chunk_count: int
    vocabulary_size: int
    average_chunk_tokens: float
    tokenizer_version: int
    sources: tuple[str, ...]


def build_corpus(
    documents_directory: Path = DEFAULT_DOCUMENTS_DIRECTORY,
    index_path: Path = DEFAULT_INDEX_PATH,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    recursive: bool = True,
) -> BuildReport:
    """Load, chunk, index, and persist every supported source document."""

    documents_directory = Path(documents_directory)
    index_path = Path(index_path)
    documents = discover_documents(documents_directory, recursive=recursive)
    if not documents:
        raise ValueError(f"No supported documents found in {documents_directory}")

    sections = load_directory(documents_directory, recursive=recursive)
    chunks = chunk_sections(
        sections,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    index = build_index(chunks)
    save_index(index, index_path)
    return BuildReport(
        document_count=len(documents),
        section_count=len(sections),
        chunk_count=index.document_count,
        vocabulary_size=index.vocabulary_size,
        max_words=max_words,
        overlap_words=overlap_words,
        index_path=index_path,
    )


def search_corpus(
    query: str,
    index_path: Path = DEFAULT_INDEX_PATH,
    *,
    limit: int = 5,
    min_score: float = 0.0,
    tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    bm25_k1: float = DEFAULT_BM25_K1,
    bm25_b: float = DEFAULT_BM25_B,
) -> list[SearchResult]:
    """Load a persisted index and return evidence ranked for *query*."""

    index = load_index(Path(index_path))
    return search(
        index,
        query,
        limit=limit,
        min_score=min_score,
        tfidf_weight=tfidf_weight,
        bm25_weight=bm25_weight,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )


def inspect_corpus(index_path: Path = DEFAULT_INDEX_PATH) -> CorpusSummary:
    """Load an index and summarize its searchable contents."""

    index: SearchIndex = load_index(Path(index_path))
    sources = tuple(sorted({chunk.source for chunk in index.chunks}, key=str.casefold))
    return CorpusSummary(
        source_count=len(sources),
        chunk_count=index.document_count,
        vocabulary_size=index.vocabulary_size,
        average_chunk_tokens=index.average_document_length,
        tokenizer_version=index.tokenizer_version,
        sources=sources,
    )
