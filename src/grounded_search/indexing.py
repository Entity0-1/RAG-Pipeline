"""Build and validate an inverted index from document chunks."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .models import Chunk
from .tokenization import TOKENIZER_VERSION, tokenize


@dataclass(frozen=True, slots=True)
class Posting:
    """The frequency of one term in one indexed chunk."""

    document_index: int
    term_frequency: int

    def __post_init__(self) -> None:
        if self.document_index < 0:
            raise ValueError("Posting.document_index cannot be negative")
        if self.term_frequency <= 0:
            raise ValueError("Posting.term_frequency must be positive")


@dataclass(frozen=True, slots=True)
class SearchIndex:
    """A validated lexical index consumed by retrieval algorithms."""

    chunks: tuple[Chunk, ...]
    postings: dict[str, tuple[Posting, ...]]
    document_lengths: tuple[int, ...]
    tokenizer_version: int = TOKENIZER_VERSION

    def __post_init__(self) -> None:
        if not self.chunks:
            raise ValueError("SearchIndex requires at least one chunk")
        if self.tokenizer_version <= 0:
            raise ValueError("SearchIndex.tokenizer_version must be positive")
        if len(self.document_lengths) != len(self.chunks):
            raise ValueError("Each indexed chunk must have one document length")
        if any(length <= 0 for length in self.document_lengths):
            raise ValueError("Indexed document lengths must be positive")

        chunk_ids = [chunk.chunk_id for chunk in self.chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("SearchIndex chunk IDs must be unique")

        reconstructed_lengths = [0] * len(self.chunks)
        for term, term_postings in self.postings.items():
            if not term:
                raise ValueError("SearchIndex terms cannot be empty")
            if not term_postings:
                raise ValueError(f"SearchIndex term {term!r} has no postings")

            previous_document_index = -1
            for posting in term_postings:
                if posting.document_index >= len(self.chunks):
                    raise ValueError(
                        f"Posting for {term!r} points outside the chunk collection"
                    )
                if posting.document_index <= previous_document_index:
                    raise ValueError(
                        f"Postings for {term!r} must use increasing document indexes"
                    )
                reconstructed_lengths[posting.document_index] += posting.term_frequency
                previous_document_index = posting.document_index

        if tuple(reconstructed_lengths) != self.document_lengths:
            raise ValueError("Postings do not reproduce the stored document lengths")

    @property
    def document_count(self) -> int:
        return len(self.chunks)

    @property
    def vocabulary_size(self) -> int:
        return len(self.postings)

    @property
    def average_document_length(self) -> float:
        return sum(self.document_lengths) / self.document_count

    def document_frequency(self, term: str) -> int:
        """Return how many chunks contain *term*."""

        return len(self.postings.get(term, ()))


def build_index(chunks: Iterable[Chunk]) -> SearchIndex:
    """Create a deterministic inverted index from searchable chunks."""

    chunk_list = list(chunks)
    if not chunk_list:
        raise ValueError("Cannot build an index without chunks")

    duplicate_ids = [
        chunk_id
        for chunk_id, count in Counter(chunk.chunk_id for chunk in chunk_list).items()
        if count > 1
    ]
    if duplicate_ids:
        duplicate_list = ", ".join(sorted(duplicate_ids))
        raise ValueError(f"Cannot index duplicate chunk IDs: {duplicate_list}")

    posting_lists: dict[str, list[Posting]] = defaultdict(list)
    document_lengths: list[int] = []

    for document_index, chunk in enumerate(chunk_list):
        term_counts = Counter(tokenize(chunk.text))
        if not term_counts:
            raise ValueError(f"Chunk {chunk.chunk_id!r} contains no searchable terms")

        document_lengths.append(sum(term_counts.values()))
        for term in sorted(term_counts):
            posting_lists[term].append(
                Posting(
                    document_index=document_index,
                    term_frequency=term_counts[term],
                )
            )

    postings = {
        term: tuple(posting_lists[term])
        for term in sorted(posting_lists)
    }
    return SearchIndex(
        chunks=tuple(chunk_list),
        postings=postings,
        document_lengths=tuple(document_lengths),
    )
