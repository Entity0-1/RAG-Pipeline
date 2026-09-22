"""Load reproducible retrieval benchmarks and compare ranking strategies."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from .evaluation import (
    EvaluationCase,
    EvaluationSummary,
    QueryMetrics,
    RelevanceJudgment,
    evaluate_ranking,
    summarize_metrics,
)
from .indexing import SearchIndex, build_index
from .models import Chunk
from .retrieval import bm25_scores, keyword_scores, search, tfidf_scores


BENCHMARK_SCHEMA_VERSION = 1
DEFAULT_BENCHMARK_PATH = (
    Path(__file__).with_name("benchmark_data") / "general_software_engineering.json"
)
StrategyName: TypeAlias = Literal["keyword", "tfidf", "bm25", "hybrid"]
SUPPORTED_STRATEGIES: tuple[StrategyName, ...] = (
    "keyword",
    "tfidf",
    "bm25",
    "hybrid",
)


@dataclass(frozen=True, slots=True)
class BenchmarkDocument:
    """One explicitly identified document in a benchmark corpus."""

    document_id: str
    title: str
    text: str

    def __post_init__(self) -> None:
        for field_name, value in (
            ("document_id", self.document_id),
            ("title", self.title),
            ("text", self.text),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"BenchmarkDocument.{field_name} cannot be empty")


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    """A versioned corpus and its human-authored query judgments."""

    name: str
    description: str
    documents: tuple[BenchmarkDocument, ...]
    cases: tuple[EvaluationCase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("BenchmarkDataset.name cannot be empty")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("BenchmarkDataset.description cannot be empty")
        if not self.documents:
            raise ValueError("BenchmarkDataset requires at least one document")
        if not self.cases:
            raise ValueError("BenchmarkDataset requires at least one evaluation case")

        document_ids: set[str] = set()
        for document in self.documents:
            if not isinstance(document, BenchmarkDocument):
                raise TypeError("BenchmarkDataset.documents must contain BenchmarkDocument values")
            if document.document_id in document_ids:
                raise ValueError(
                    f"BenchmarkDataset contains duplicate document {document.document_id!r}"
                )
            document_ids.add(document.document_id)

        case_ids: set[str] = set()
        for case in self.cases:
            if not isinstance(case, EvaluationCase):
                raise TypeError("BenchmarkDataset.cases must contain EvaluationCase values")
            if case.case_id in case_ids:
                raise ValueError(f"BenchmarkDataset contains duplicate case {case.case_id!r}")
            case_ids.add(case.case_id)

            unknown_items = sorted(
                judgment.item_id
                for judgment in case.judgments
                if judgment.item_id not in document_ids
            )
            if unknown_items:
                unknown_list = ", ".join(unknown_items)
                raise ValueError(
                    f"Evaluation case {case.case_id!r} judges unknown documents: "
                    f"{unknown_list}"
                )


@dataclass(frozen=True, slots=True)
class BenchmarkQueryResult:
    """The ranking and quality measurements produced for one benchmark query."""

    case_id: str
    query: str
    ranked_document_ids: tuple[str, ...]
    metrics: QueryMetrics


@dataclass(frozen=True, slots=True)
class StrategyEvaluation:
    """All per-query and aggregate results for one retrieval strategy."""

    strategy: StrategyName
    query_results: tuple[BenchmarkQueryResult, ...]
    summary: EvaluationSummary


def load_benchmark(path: Path) -> BenchmarkDataset:
    """Load and validate a versioned JSON benchmark dataset."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, dict):
        raise ValueError("Benchmark root must be a JSON object")
    schema_version = payload.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != BENCHMARK_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Benchmark schema_version must be {BENCHMARK_SCHEMA_VERSION}"
        )

    raw_documents = _require_list(payload, "documents")
    documents = tuple(_parse_document(value) for value in raw_documents)
    raw_cases = _require_list(payload, "queries")
    cases = tuple(_parse_case(value) for value in raw_cases)
    return BenchmarkDataset(
        name=_require_string(payload, "name"),
        description=_require_string(payload, "description"),
        documents=documents,
        cases=cases,
    )


def build_benchmark_index(dataset: BenchmarkDataset) -> SearchIndex:
    """Build an in-memory index whose chunk IDs equal benchmark document IDs."""

    chunks = []
    for document in dataset.documents:
        word_count = len(document.text.split())
        chunks.append(
            Chunk(
                chunk_id=document.document_id,
                source=f"benchmark/{document.document_id}.txt",
                location=document.title,
                text=document.text,
                chunk_index=0,
                word_start=0,
                word_end=word_count,
                metadata={"benchmark": True},
            )
        )
    return build_index(chunks)


def rank_index(
    index: SearchIndex,
    query: str,
    *,
    strategy: StrategyName,
    limit: int,
) -> tuple[str, ...]:
    """Rank positive-scoring documents using one named retrieval strategy."""

    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if strategy not in SUPPORTED_STRATEGIES:
        supported = ", ".join(SUPPORTED_STRATEGIES)
        raise ValueError(f"Unknown retrieval strategy {strategy!r}; choose from {supported}")

    if strategy == "hybrid":
        return tuple(
            result.chunk.chunk_id for result in search(index, query, limit=limit)
        )

    if strategy == "keyword":
        scores = keyword_scores(index, query)
    elif strategy == "tfidf":
        scores = tfidf_scores(index, query)
    else:
        scores = bm25_scores(index, query)

    ranked_indexes = sorted(
        (document_index for document_index, score in enumerate(scores) if score > 0.0),
        key=lambda document_index: (-scores[document_index], document_index),
    )
    return tuple(
        index.chunks[document_index].chunk_id
        for document_index in ranked_indexes[:limit]
    )


def compare_strategies(
    dataset: BenchmarkDataset,
    *,
    cutoff: int = 5,
    strategies: Sequence[StrategyName] = SUPPORTED_STRATEGIES,
) -> tuple[StrategyEvaluation, ...]:
    """Evaluate several retrievers against the same corpus and judgments."""

    selected_strategies = tuple(strategies)
    if not selected_strategies:
        raise ValueError("At least one retrieval strategy is required")
    if len(set(selected_strategies)) != len(selected_strategies):
        raise ValueError("Retrieval strategies cannot be repeated")

    index = build_benchmark_index(dataset)
    evaluations = []
    for strategy in selected_strategies:
        query_results = []
        for case in dataset.cases:
            ranking = rank_index(
                index,
                case.query,
                strategy=strategy,
                limit=cutoff,
            )
            metrics = evaluate_ranking(case, ranking, cutoff=cutoff)
            query_results.append(
                BenchmarkQueryResult(
                    case_id=case.case_id,
                    query=case.query,
                    ranked_document_ids=ranking,
                    metrics=metrics,
                )
            )

        query_result_tuple = tuple(query_results)
        evaluations.append(
            StrategyEvaluation(
                strategy=strategy,
                query_results=query_result_tuple,
                summary=summarize_metrics(
                    result.metrics for result in query_result_tuple
                ),
            )
        )
    return tuple(evaluations)


def _parse_document(value: object) -> BenchmarkDocument:
    if not isinstance(value, dict):
        raise ValueError("Each benchmark document must be a JSON object")
    return BenchmarkDocument(
        document_id=_require_string(value, "id"),
        title=_require_string(value, "title"),
        text=_require_string(value, "text"),
    )


def _parse_case(value: object) -> EvaluationCase:
    if not isinstance(value, dict):
        raise ValueError("Each benchmark query must be a JSON object")
    raw_relevance = value.get("relevance")
    if not isinstance(raw_relevance, dict) or not raw_relevance:
        raise ValueError("Benchmark query relevance must be a non-empty JSON object")

    judgments = tuple(
        RelevanceJudgment(item_id=document_id, relevance=grade)
        for document_id, grade in raw_relevance.items()
    )
    return EvaluationCase(
        case_id=_require_string(value, "id"),
        query=_require_string(value, "query"),
        judgments=judgments,
    )


def _require_string(value: dict[str, object], key: str) -> str:
    field = value.get(key)
    if not isinstance(field, str) or not field.strip():
        raise ValueError(f"Benchmark field {key!r} must be a non-empty string")
    return field


def _require_list(value: dict[str, object], key: str) -> list[object]:
    field = value.get(key)
    if not isinstance(field, list) or not field:
        raise ValueError(f"Benchmark field {key!r} must be a non-empty array")
    return field
