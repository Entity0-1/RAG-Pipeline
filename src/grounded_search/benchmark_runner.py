"""Measure benchmark quality, latency, index size, and Python memory use."""

from __future__ import annotations

import json
import os
import platform
import statistics
import tempfile
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from .benchmarking import (
    SUPPORTED_STRATEGIES,
    BenchmarkDataset,
    StrategyEvaluation,
    StrategyName,
    build_benchmark_index,
    compare_strategies,
    rank_index,
)
from .indexing import SearchIndex
from .storage import save_index


REPORT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class StrategyBenchmark:
    """Retrieval quality plus repeated query-latency measurements."""

    evaluation: StrategyEvaluation
    latency_sample_count: int
    median_query_latency_ms: float
    p95_query_latency_ms: float


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """A complete, serializable record of one benchmark run."""

    created_at_utc: str
    benchmark_name: str
    dataset_path: Path
    cutoff: int
    measured_runs_per_query: int
    warmup_runs_per_query: int
    document_count: int
    query_count: int
    vocabulary_size: int
    build_time_ms: float
    index_size_bytes: int
    peak_traced_memory_bytes: int
    python_version: str
    platform: str
    strategies: tuple[StrategyBenchmark, ...]


def run_benchmark(
    dataset: BenchmarkDataset,
    dataset_path: Path,
    *,
    cutoff: int = 3,
    measured_runs_per_query: int = 50,
    warmup_runs_per_query: int = 5,
    strategies: Sequence[StrategyName] = SUPPORTED_STRATEGIES,
) -> BenchmarkReport:
    """Run quality and efficiency measurements for selected retrievers."""

    _validate_run_count(measured_runs_per_query, "measured_runs_per_query", minimum=1)
    _validate_run_count(warmup_runs_per_query, "warmup_runs_per_query", minimum=0)
    selected_strategies = tuple(strategies)

    build_started = perf_counter_ns()
    index = build_benchmark_index(dataset)
    build_time_ms = _elapsed_ms(build_started, perf_counter_ns())

    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_index = Path(temporary_directory) / "benchmark-index.json"
        save_index(index, temporary_index)
        index_size_bytes = temporary_index.stat().st_size

    quality_evaluations = compare_strategies(
        dataset,
        cutoff=cutoff,
        strategies=selected_strategies,
    )
    strategy_benchmarks = []
    for evaluation in quality_evaluations:
        latency_samples = _measure_query_latencies(
            index,
            dataset,
            strategy=evaluation.strategy,
            cutoff=cutoff,
            measured_runs_per_query=measured_runs_per_query,
            warmup_runs_per_query=warmup_runs_per_query,
        )
        strategy_benchmarks.append(
            StrategyBenchmark(
                evaluation=evaluation,
                latency_sample_count=len(latency_samples),
                median_query_latency_ms=statistics.median(latency_samples),
                p95_query_latency_ms=_nearest_rank_percentile(latency_samples, 0.95),
            )
        )

    peak_traced_memory_bytes = _measure_peak_memory(
        dataset,
        cutoff=cutoff,
        strategies=selected_strategies,
    )
    return BenchmarkReport(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        benchmark_name=dataset.name,
        dataset_path=Path(dataset_path).resolve(),
        cutoff=cutoff,
        measured_runs_per_query=measured_runs_per_query,
        warmup_runs_per_query=warmup_runs_per_query,
        document_count=index.document_count,
        query_count=len(dataset.cases),
        vocabulary_size=index.vocabulary_size,
        build_time_ms=build_time_ms,
        index_size_bytes=index_size_bytes,
        peak_traced_memory_bytes=peak_traced_memory_bytes,
        python_version=platform.python_version(),
        platform=platform.platform(),
        strategies=tuple(strategy_benchmarks),
    )


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    """Convert a report into a stable JSON-compatible object."""

    return {
        "format": "grounded-search-benchmark",
        "schema_version": REPORT_SCHEMA_VERSION,
        "created_at_utc": report.created_at_utc,
        "benchmark": {
            "name": report.benchmark_name,
            "dataset_path": str(report.dataset_path),
            "cutoff": report.cutoff,
            "measured_runs_per_query": report.measured_runs_per_query,
            "warmup_runs_per_query": report.warmup_runs_per_query,
            "document_count": report.document_count,
            "query_count": report.query_count,
        },
        "environment": {
            "python_version": report.python_version,
            "platform": report.platform,
        },
        "index": {
            "vocabulary_size": report.vocabulary_size,
            "build_time_ms": report.build_time_ms,
            "serialized_size_bytes": report.index_size_bytes,
            "peak_traced_memory_bytes": report.peak_traced_memory_bytes,
        },
        "strategies": [
            _strategy_to_dict(strategy) for strategy in report.strategies
        ],
    }


def write_report(report: BenchmarkReport, path: Path) -> None:
    """Atomically write a benchmark report as readable JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
                report_to_dict(report),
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


def _measure_query_latencies(
    index: SearchIndex,
    dataset: BenchmarkDataset,
    *,
    strategy: StrategyName,
    cutoff: int,
    measured_runs_per_query: int,
    warmup_runs_per_query: int,
) -> tuple[float, ...]:
    for _ in range(warmup_runs_per_query):
        for case in dataset.cases:
            rank_index(index, case.query, strategy=strategy, limit=cutoff)

    samples = []
    for _ in range(measured_runs_per_query):
        for case in dataset.cases:
            started = perf_counter_ns()
            rank_index(index, case.query, strategy=strategy, limit=cutoff)
            samples.append(_elapsed_ms(started, perf_counter_ns()))
    return tuple(samples)


def _measure_peak_memory(
    dataset: BenchmarkDataset,
    *,
    cutoff: int,
    strategies: tuple[StrategyName, ...],
) -> int:
    tracing_was_active = tracemalloc.is_tracing()
    if not tracing_was_active:
        tracemalloc.start()
    starting_memory, _ = tracemalloc.get_traced_memory()
    try:
        index = build_benchmark_index(dataset)
        for strategy in strategies:
            for case in dataset.cases:
                rank_index(index, case.query, strategy=strategy, limit=cutoff)
        _, peak_memory = tracemalloc.get_traced_memory()
        return max(0, peak_memory - starting_memory)
    finally:
        if not tracing_was_active:
            tracemalloc.stop()


def _strategy_to_dict(strategy: StrategyBenchmark) -> dict[str, Any]:
    summary = strategy.evaluation.summary
    return {
        "name": strategy.evaluation.strategy,
        "quality": {
            "precision_at_k": summary.mean_precision_at_k,
            "recall_at_k": summary.mean_recall_at_k,
            "mrr_at_k": summary.mean_reciprocal_rank_at_k,
            "ndcg_at_k": summary.mean_ndcg_at_k,
        },
        "latency": {
            "sample_count": strategy.latency_sample_count,
            "median_ms": strategy.median_query_latency_ms,
            "p95_ms": strategy.p95_query_latency_ms,
        },
        "queries": [
            {
                "case_id": result.case_id,
                "query": result.query,
                "ranked_document_ids": list(result.ranked_document_ids),
                "metrics": {
                    "returned_count": result.metrics.returned_count,
                    "relevant_count": result.metrics.relevant_count,
                    "relevant_retrieved": result.metrics.relevant_retrieved,
                    "precision_at_k": result.metrics.precision_at_k,
                    "recall_at_k": result.metrics.recall_at_k,
                    "reciprocal_rank_at_k": result.metrics.reciprocal_rank_at_k,
                    "ndcg_at_k": result.metrics.ndcg_at_k,
                },
            }
            for result in strategy.evaluation.query_results
        ],
    }


def _nearest_rank_percentile(samples: Sequence[float], percentile: float) -> float:
    if not samples:
        raise ValueError("At least one latency sample is required")
    ordered = sorted(samples)
    rank = max(1, ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def _elapsed_ms(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000


def _validate_run_count(value: int, field_name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        comparison = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{field_name} must be a {comparison} integer")
