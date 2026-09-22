"""Deterministic information-retrieval metrics for benchmark rankings."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RelevanceJudgment:
    """The expected relevance grade for one retrievable item."""

    item_id: str
    relevance: int

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id.strip():
            raise ValueError("RelevanceJudgment.item_id cannot be empty")
        if (
            isinstance(self.relevance, bool)
            or not isinstance(self.relevance, int)
            or self.relevance < 0
        ):
            raise ValueError("RelevanceJudgment.relevance must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """A benchmark query and its human-authored relevance judgments."""

    case_id: str
    query: str
    judgments: tuple[RelevanceJudgment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("EvaluationCase.case_id cannot be empty")
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("EvaluationCase.query cannot be empty")
        if not self.judgments:
            raise ValueError("EvaluationCase must include relevance judgments")

        item_ids: set[str] = set()
        has_relevant_item = False
        for judgment in self.judgments:
            if not isinstance(judgment, RelevanceJudgment):
                raise TypeError("EvaluationCase.judgments must contain RelevanceJudgment values")
            if judgment.item_id in item_ids:
                raise ValueError(
                    f"EvaluationCase contains duplicate judgment for {judgment.item_id!r}"
                )
            item_ids.add(judgment.item_id)
            has_relevant_item = has_relevant_item or judgment.relevance > 0

        if not has_relevant_item:
            raise ValueError("EvaluationCase must identify at least one relevant item")


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    """Retrieval-quality measurements for one query at a fixed cutoff."""

    case_id: str
    query: str
    cutoff: int
    returned_count: int
    relevant_count: int
    relevant_retrieved: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank_at_k: float
    ndcg_at_k: float


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Macro-averaged retrieval metrics across multiple benchmark queries."""

    cutoff: int
    query_count: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_reciprocal_rank_at_k: float
    mean_ndcg_at_k: float


def evaluate_ranking(
    case: EvaluationCase,
    ranked_item_ids: Sequence[str],
    *,
    cutoff: int = 5,
) -> QueryMetrics:
    """Measure one ranked result list against its relevance judgments.

    Precision uses the conventional fixed cutoff denominator, so a system that
    returns fewer than *cutoff* items receives no credit for the missing ranks.
    Relevance grades greater than zero count as binary hits for precision,
    recall, and reciprocal rank. nDCG preserves the full graded judgments.
    """

    _validate_cutoff(cutoff)
    ranking = _validate_ranking(ranked_item_ids)
    relevance_by_item = {
        judgment.item_id: judgment.relevance for judgment in case.judgments
    }
    relevant_count = sum(grade > 0 for grade in relevance_by_item.values())
    top_items = ranking[:cutoff]
    relevant_retrieved = sum(
        relevance_by_item.get(item_id, 0) > 0 for item_id in top_items
    )

    reciprocal_rank = 0.0
    for rank, item_id in enumerate(top_items, start=1):
        if relevance_by_item.get(item_id, 0) > 0:
            reciprocal_rank = 1.0 / rank
            break

    actual_grades = [relevance_by_item.get(item_id, 0) for item_id in top_items]
    ideal_grades = sorted(relevance_by_item.values(), reverse=True)[:cutoff]
    actual_dcg = _discounted_cumulative_gain(actual_grades)
    ideal_dcg = _discounted_cumulative_gain(ideal_grades)

    return QueryMetrics(
        case_id=case.case_id,
        query=case.query,
        cutoff=cutoff,
        returned_count=len(ranking),
        relevant_count=relevant_count,
        relevant_retrieved=relevant_retrieved,
        precision_at_k=relevant_retrieved / cutoff,
        recall_at_k=relevant_retrieved / relevant_count,
        reciprocal_rank_at_k=reciprocal_rank,
        ndcg_at_k=actual_dcg / ideal_dcg,
    )


def summarize_metrics(metrics: Iterable[QueryMetrics]) -> EvaluationSummary:
    """Macro-average per-query measurements into one benchmark summary."""

    collected = tuple(metrics)
    if not collected:
        raise ValueError("At least one QueryMetrics value is required")
    cutoff = collected[0].cutoff
    if any(metric.cutoff != cutoff for metric in collected):
        raise ValueError("All QueryMetrics values must use the same cutoff")

    query_count = len(collected)
    return EvaluationSummary(
        cutoff=cutoff,
        query_count=query_count,
        mean_precision_at_k=math.fsum(
            metric.precision_at_k for metric in collected
        )
        / query_count,
        mean_recall_at_k=math.fsum(metric.recall_at_k for metric in collected)
        / query_count,
        mean_reciprocal_rank_at_k=math.fsum(
            metric.reciprocal_rank_at_k for metric in collected
        )
        / query_count,
        mean_ndcg_at_k=math.fsum(metric.ndcg_at_k for metric in collected)
        / query_count,
    )


def _discounted_cumulative_gain(relevance_grades: Sequence[int]) -> float:
    return math.fsum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(relevance_grades, start=1)
        if grade > 0
    )


def _validate_cutoff(cutoff: int) -> None:
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff <= 0:
        raise ValueError("cutoff must be a positive integer")


def _validate_ranking(ranked_item_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(ranked_item_ids, (str, bytes)):
        raise TypeError("ranked_item_ids must be a sequence of item identifiers")

    ranking = tuple(ranked_item_ids)
    seen: set[str] = set()
    for item_id in ranking:
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Ranked item identifiers cannot be empty")
        if item_id in seen:
            raise ValueError(f"Ranking contains duplicate item {item_id!r}")
        seen.add(item_id)
    return ranking
