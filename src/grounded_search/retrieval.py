"""Rank indexed chunks with model-free keyword, TF-IDF, and BM25 scoring."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .indexing import SearchIndex
from .models import Chunk
from .tokenization import tokenize


DEFAULT_TFIDF_WEIGHT = 0.45
DEFAULT_BM25_WEIGHT = 0.55
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75


@dataclass(frozen=True, slots=True)
class SearchResult:
    """One ranked chunk together with an inspectable score breakdown."""

    rank: int
    chunk: Chunk
    score: float
    tfidf_score: float
    bm25_score: float
    matched_terms: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("SearchResult.rank must be positive")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("SearchResult.score must be between zero and one")
        if not 0.0 <= self.tfidf_score <= 1.0:
            raise ValueError("TF-IDF cosine similarity must be between zero and one")
        if self.bm25_score < 0.0:
            raise ValueError("BM25 score cannot be negative")

    @property
    def citation(self) -> str:
        return self.chunk.citation


def search(
    index: SearchIndex,
    query: str,
    *,
    limit: int = 5,
    min_score: float = 0.0,
    tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    bm25_k1: float = DEFAULT_BM25_K1,
    bm25_b: float = DEFAULT_BM25_B,
) -> list[SearchResult]:
    """Return the highest-ranked chunks that contain at least one query term."""

    _validate_search_parameters(
        query=query,
        limit=limit,
        min_score=min_score,
        tfidf_weight=tfidf_weight,
        bm25_weight=bm25_weight,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )
    query_terms = tokenize(query)
    if not query_terms:
        raise ValueError("Query must contain at least one searchable term")

    known_terms = [term for term in query_terms if term in index.postings]
    if not known_terms:
        return []

    tfidf = _tfidf_scores(index, known_terms)
    bm25 = _bm25_scores(index, known_terms, k1=bm25_k1, b=bm25_b)
    normalized_tfidf = _normalize_scores(tfidf)
    normalized_bm25 = _normalize_scores(bm25)
    weight_total = tfidf_weight + bm25_weight
    tfidf_share = tfidf_weight / weight_total
    bm25_share = bm25_weight / weight_total

    matched_terms_by_document: dict[int, set[str]] = {}
    for term in dict.fromkeys(known_terms):
        for posting in index.postings[term]:
            matched_terms_by_document.setdefault(posting.document_index, set()).add(term)

    candidates: list[tuple[int, float]] = []
    for document_index in matched_terms_by_document:
        combined_score = (
            tfidf_share * normalized_tfidf[document_index]
            + bm25_share * normalized_bm25[document_index]
        )
        if combined_score >= min_score:
            candidates.append((document_index, combined_score))

    candidates.sort(
        key=lambda item: (
            -item[1],
            -tfidf[item[0]],
            -bm25[item[0]],
            item[0],
        )
    )

    ordered_unique_terms = tuple(dict.fromkeys(known_terms))
    results: list[SearchResult] = []
    for rank, (document_index, combined_score) in enumerate(
        candidates[:limit],
        start=1,
    ):
        matched = matched_terms_by_document[document_index]
        results.append(
            SearchResult(
                rank=rank,
                chunk=index.chunks[document_index],
                score=combined_score,
                tfidf_score=tfidf[document_index],
                bm25_score=bm25[document_index],
                matched_terms=tuple(
                    term for term in ordered_unique_terms if term in matched
                ),
            )
        )
    return results


def tfidf_scores(index: SearchIndex, query: str) -> tuple[float, ...]:
    """Return TF-IDF cosine similarity for every indexed chunk."""

    query_terms = tokenize(query)
    if not query_terms:
        raise ValueError("Query must contain at least one searchable term")
    known_terms = [term for term in query_terms if term in index.postings]
    return _tfidf_scores(index, known_terms)


def keyword_scores(index: SearchIndex, query: str) -> tuple[float, ...]:
    """Return exact keyword coverage for every indexed chunk.

    Each unique query term contributes an equal share of the score. Unknown
    query terms stay in the denominator, so a document receives a perfect score
    only when it contains every requested keyword.
    """

    query_terms = tuple(dict.fromkeys(tokenize(query)))
    if not query_terms:
        raise ValueError("Query must contain at least one searchable term")

    scores = [0.0] * index.document_count
    term_weight = 1.0 / len(query_terms)
    for term in query_terms:
        for posting in index.postings.get(term, ()):
            scores[posting.document_index] += term_weight
    return tuple(scores)


def bm25_scores(
    index: SearchIndex,
    query: str,
    *,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> tuple[float, ...]:
    """Return BM25 relevance for every indexed chunk."""

    _validate_bm25_parameters(k1=k1, b=b)
    query_terms = tokenize(query)
    if not query_terms:
        raise ValueError("Query must contain at least one searchable term")
    known_terms = [term for term in query_terms if term in index.postings]
    return _bm25_scores(index, known_terms, k1=k1, b=b)


def _tfidf_scores(index: SearchIndex, query_terms: list[str]) -> tuple[float, ...]:
    scores = [0.0] * index.document_count
    if not query_terms:
        return tuple(scores)

    idf = {
        term: math.log((index.document_count + 1) / (index.document_frequency(term) + 1))
        + 1.0
        for term in index.postings
    }
    document_norm_squares = [0.0] * index.document_count
    for term, postings in index.postings.items():
        inverse_document_frequency = idf[term]
        for posting in postings:
            weight = _sublinear_term_frequency(posting.term_frequency) * inverse_document_frequency
            document_norm_squares[posting.document_index] += weight * weight

    query_counts = Counter(query_terms)
    query_weights = {
        term: _sublinear_term_frequency(frequency) * idf[term]
        for term, frequency in query_counts.items()
    }
    query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))

    for term, query_weight in query_weights.items():
        for posting in index.postings[term]:
            document_weight = (
                _sublinear_term_frequency(posting.term_frequency) * idf[term]
            )
            scores[posting.document_index] += query_weight * document_weight

    for document_index, dot_product in enumerate(scores):
        if dot_product:
            document_norm = math.sqrt(document_norm_squares[document_index])
            scores[document_index] = dot_product / (query_norm * document_norm)
    return tuple(scores)


def _bm25_scores(
    index: SearchIndex,
    query_terms: list[str],
    *,
    k1: float,
    b: float,
) -> tuple[float, ...]:
    scores = [0.0] * index.document_count
    query_counts = Counter(query_terms)

    for term, query_frequency in query_counts.items():
        document_frequency = index.document_frequency(term)
        inverse_document_frequency = math.log(
            1.0
            + (index.document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )
        for posting in index.postings[term]:
            document_length = index.document_lengths[posting.document_index]
            length_ratio = document_length / index.average_document_length
            denominator = posting.term_frequency + k1 * (1.0 - b + b * length_ratio)
            term_score = (
                inverse_document_frequency
                * posting.term_frequency
                * (k1 + 1.0)
                / denominator
            )
            scores[posting.document_index] += query_frequency * term_score
    return tuple(scores)


def _sublinear_term_frequency(frequency: int) -> float:
    return 1.0 + math.log(frequency)


def _normalize_scores(scores: tuple[float, ...]) -> tuple[float, ...]:
    maximum = max(scores, default=0.0)
    if maximum <= 0.0:
        return tuple(0.0 for _ in scores)
    return tuple(score / maximum for score in scores)


def _validate_search_parameters(
    *,
    query: str,
    limit: int,
    min_score: float,
    tfidf_weight: float,
    bm25_weight: float,
    bm25_k1: float,
    bm25_b: float,
) -> None:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between zero and one")
    if tfidf_weight < 0.0 or bm25_weight < 0.0:
        raise ValueError("retrieval weights cannot be negative")
    if tfidf_weight + bm25_weight <= 0.0:
        raise ValueError("at least one retrieval weight must be positive")
    _validate_bm25_parameters(k1=bm25_k1, b=bm25_b)


def _validate_bm25_parameters(*, k1: float, b: float) -> None:
    if k1 <= 0.0:
        raise ValueError("BM25 k1 must be greater than zero")
    if not 0.0 <= b <= 1.0:
        raise ValueError("BM25 b must be between zero and one")
