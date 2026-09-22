"""Tests for benchmark efficiency measurements and JSON reports."""

import json
import tempfile
import unittest
from pathlib import Path

from grounded_search.benchmark_runner import (
    REPORT_SCHEMA_VERSION,
    report_to_dict,
    run_benchmark,
    write_report,
)
from grounded_search.benchmarking import BenchmarkDataset, BenchmarkDocument
from grounded_search.evaluation import EvaluationCase, RelevanceJudgment


def make_dataset() -> BenchmarkDataset:
    return BenchmarkDataset(
        name="Runner test",
        description="A small dataset for measurement tests.",
        documents=(
            BenchmarkDocument("api", "API", "Python API authentication tokens"),
            BenchmarkDocument("database", "Database", "PostgreSQL backup recovery"),
        ),
        cases=(
            EvaluationCase(
                "find-api",
                "Python API tokens",
                (RelevanceJudgment("api", 3),),
            ),
        ),
    )


class BenchmarkRunnerTests(unittest.TestCase):
    def test_run_measures_quality_latency_index_and_memory(self) -> None:
        report = run_benchmark(
            make_dataset(),
            Path("runner-test.json"),
            cutoff=2,
            measured_runs_per_query=2,
            warmup_runs_per_query=1,
        )

        self.assertEqual(report.benchmark_name, "Runner test")
        self.assertEqual(report.document_count, 2)
        self.assertEqual(report.query_count, 1)
        self.assertGreater(report.vocabulary_size, 0)
        self.assertGreaterEqual(report.build_time_ms, 0.0)
        self.assertGreater(report.index_size_bytes, 0)
        self.assertGreater(report.peak_traced_memory_bytes, 0)
        self.assertEqual(len(report.strategies), 4)
        for strategy in report.strategies:
            with self.subTest(strategy=strategy.evaluation.strategy):
                self.assertEqual(strategy.latency_sample_count, 2)
                self.assertGreaterEqual(strategy.median_query_latency_ms, 0.0)
                self.assertGreaterEqual(
                    strategy.p95_query_latency_ms,
                    strategy.median_query_latency_ms,
                )
                self.assertEqual(
                    strategy.evaluation.query_results[0].ranked_document_ids[0],
                    "api",
                )

    def test_report_is_machine_readable_and_written_atomically(self) -> None:
        report = run_benchmark(
            make_dataset(),
            Path("runner-test.json"),
            measured_runs_per_query=1,
            warmup_runs_per_query=0,
        )
        payload = report_to_dict(report)

        self.assertEqual(payload["format"], "grounded-search-benchmark")
        self.assertEqual(payload["schema_version"], REPORT_SCHEMA_VERSION)
        self.assertEqual(len(payload["strategies"]), 4)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "nested" / "report.json"
            write_report(report, output_path)
            saved_payload = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(saved_payload, payload)

    def test_invalid_measurement_counts_are_rejected(self) -> None:
        invalid_calls = (
            lambda: run_benchmark(
                make_dataset(),
                Path("dataset.json"),
                measured_runs_per_query=0,
            ),
            lambda: run_benchmark(
                make_dataset(),
                Path("dataset.json"),
                warmup_runs_per_query=-1,
            ),
        )

        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises(ValueError):
                    invalid_call()


if __name__ == "__main__":
    unittest.main()
