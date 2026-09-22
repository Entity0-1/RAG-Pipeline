"""Tests for benchmark loading and retrieval-strategy comparison."""

import json
import tempfile
import unittest
from pathlib import Path

from grounded_search.benchmarking import (
    SUPPORTED_STRATEGIES,
    BenchmarkDataset,
    BenchmarkDocument,
    build_benchmark_index,
    compare_strategies,
    load_benchmark,
    rank_index,
)
from grounded_search.evaluation import EvaluationCase, RelevanceJudgment


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_BENCHMARK = (
    PROJECT_ROOT
    / "src"
    / "grounded_search"
    / "benchmark_data"
    / "general_software_engineering.json"
)


def make_dataset() -> BenchmarkDataset:
    return BenchmarkDataset(
        name="Test benchmark",
        description="A compact benchmark used by unit tests.",
        documents=(
            BenchmarkDocument("primary", "Primary", "Python API Python authentication"),
            BenchmarkDocument("related", "Related", "Python language guide"),
            BenchmarkDocument("unrelated", "Unrelated", "Garden soil and flowers"),
        ),
        cases=(
            EvaluationCase(
                "python-api",
                "Python API",
                (
                    RelevanceJudgment("primary", 3),
                    RelevanceJudgment("related", 1),
                ),
            ),
        ),
    )


class BenchmarkingTests(unittest.TestCase):
    def test_shipped_benchmark_is_valid_and_fully_referenced(self) -> None:
        dataset = load_benchmark(SHIPPED_BENCHMARK)

        self.assertEqual(dataset.name, "General software engineering retrieval challenge")
        self.assertEqual(len(dataset.documents), 32)
        self.assertEqual(len(dataset.cases), 35)
        document_ids = {document.document_id for document in dataset.documents}
        self.assertEqual(len(document_ids), 32)
        judged_ids = set()
        for case in dataset.cases:
            self.assertTrue(
                all(judgment.item_id in document_ids for judgment in case.judgments)
            )
            self.assertTrue(any(judgment.relevance == 3 for judgment in case.judgments))
            judged_ids.update(judgment.item_id for judgment in case.judgments)
        self.assertEqual(judged_ids, document_ids)
        self.assertGreater(
            sum(len(case.judgments) > 1 for case in dataset.cases),
            len(dataset.cases) // 2,
        )

    def test_benchmark_index_preserves_explicit_document_ids(self) -> None:
        dataset = make_dataset()

        index = build_benchmark_index(dataset)

        self.assertEqual(
            tuple(chunk.chunk_id for chunk in index.chunks),
            ("primary", "related", "unrelated"),
        )
        self.assertTrue(all(chunk.metadata["benchmark"] for chunk in index.chunks))

    def test_shipped_benchmark_compares_real_retrievers(self) -> None:
        dataset = load_benchmark(SHIPPED_BENCHMARK)

        evaluations = compare_strategies(dataset, cutoff=3)
        self.assertEqual(
            tuple(evaluation.strategy for evaluation in evaluations),
            SUPPORTED_STRATEGIES,
        )
        for evaluation in evaluations:
            with self.subTest(strategy=evaluation.strategy):
                self.assertEqual(evaluation.summary.query_count, 35)
                self.assertEqual(len(evaluation.query_results), 35)
                self.assertLess(evaluation.summary.mean_ndcg_at_k, 1.0)
                self.assertTrue(
                    any(
                        result.metrics.reciprocal_rank_at_k < 1.0
                        for result in evaluation.query_results
                    )
                )

    def test_all_strategies_use_the_same_cases_and_metrics(self) -> None:
        evaluations = compare_strategies(make_dataset(), cutoff=2)

        self.assertEqual(
            tuple(evaluation.strategy for evaluation in evaluations),
            SUPPORTED_STRATEGIES,
        )
        for evaluation in evaluations:
            with self.subTest(strategy=evaluation.strategy):
                self.assertEqual(len(evaluation.query_results), 1)
                result = evaluation.query_results[0]
                self.assertEqual(result.ranked_document_ids, ("primary", "related"))
                self.assertEqual(result.metrics.recall_at_k, 1.0)
                self.assertEqual(result.metrics.ndcg_at_k, 1.0)
                self.assertEqual(evaluation.summary.query_count, 1)

    def test_strategy_and_dataset_errors_are_rejected(self) -> None:
        dataset = make_dataset()
        index = build_benchmark_index(dataset)

        with self.assertRaisesRegex(ValueError, "Unknown retrieval strategy"):
            rank_index(index, "Python", strategy="unknown", limit=2)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "positive integer"):
            rank_index(index, "Python", strategy="keyword", limit=0)
        with self.assertRaisesRegex(ValueError, "cannot be repeated"):
            compare_strategies(dataset, strategies=("keyword", "keyword"))
        with self.assertRaisesRegex(ValueError, "unknown documents"):
            BenchmarkDataset(
                name="Invalid",
                description="Contains an invalid relevance target.",
                documents=(BenchmarkDocument("known", "Known", "known text"),),
                cases=(
                    EvaluationCase(
                        "case",
                        "query",
                        (RelevanceJudgment("missing", 1),),
                    ),
                ),
            )

    def test_loader_rejects_an_incompatible_schema(self) -> None:
        payload = {
            "schema_version": 999,
            "name": "Future format",
            "description": "Not supported by this version.",
            "documents": [{"id": "one", "title": "One", "text": "text"}],
            "queries": [
                {"id": "query", "query": "text", "relevance": {"one": 1}}
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "benchmark.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_benchmark(path)


if __name__ == "__main__":
    unittest.main()
