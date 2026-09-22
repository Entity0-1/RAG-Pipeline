"""Tests for deterministic retrieval-quality evaluation metrics."""

import math
import unittest

from grounded_search.evaluation import (
    EvaluationCase,
    RelevanceJudgment,
    evaluate_ranking,
    summarize_metrics,
)


def make_case(
    case_id: str = "query-1",
    query: str = "example query",
    grades: tuple[tuple[str, int], ...] = (("a", 3), ("b", 2), ("c", 1)),
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        query=query,
        judgments=tuple(
            RelevanceJudgment(item_id=item_id, relevance=relevance)
            for item_id, relevance in grades
        ),
    )


class EvaluationTests(unittest.TestCase):
    def test_metrics_match_hand_calculated_graded_ranking(self) -> None:
        case = make_case()

        metrics = evaluate_ranking(case, ["unknown", "b", "a", "other", "c"], cutoff=3)

        expected_dcg = 3 / math.log2(3) + 7 / math.log2(4)
        expected_ideal_dcg = 7 + 3 / math.log2(3) + 1 / math.log2(4)
        self.assertEqual(metrics.case_id, "query-1")
        self.assertEqual(metrics.query, "example query")
        self.assertEqual(metrics.cutoff, 3)
        self.assertEqual(metrics.returned_count, 5)
        self.assertEqual(metrics.relevant_count, 3)
        self.assertEqual(metrics.relevant_retrieved, 2)
        self.assertAlmostEqual(metrics.precision_at_k, 2 / 3)
        self.assertAlmostEqual(metrics.recall_at_k, 2 / 3)
        self.assertAlmostEqual(metrics.reciprocal_rank_at_k, 1 / 2)
        self.assertAlmostEqual(metrics.ndcg_at_k, expected_dcg / expected_ideal_dcg)

    def test_no_relevant_results_produces_zero_scores(self) -> None:
        metrics = evaluate_ranking(make_case(), ["unknown", "other"], cutoff=2)

        self.assertEqual(metrics.relevant_retrieved, 0)
        self.assertEqual(metrics.precision_at_k, 0.0)
        self.assertEqual(metrics.recall_at_k, 0.0)
        self.assertEqual(metrics.reciprocal_rank_at_k, 0.0)
        self.assertEqual(metrics.ndcg_at_k, 0.0)

    def test_short_ranking_uses_the_fixed_precision_cutoff(self) -> None:
        metrics = evaluate_ranking(make_case(), ["a"], cutoff=5)

        self.assertEqual(metrics.returned_count, 1)
        self.assertAlmostEqual(metrics.precision_at_k, 1 / 5)
        self.assertAlmostEqual(metrics.recall_at_k, 1 / 3)
        self.assertEqual(metrics.reciprocal_rank_at_k, 1.0)

    def test_summary_macro_averages_queries(self) -> None:
        first = evaluate_ranking(make_case(), ["unknown", "b", "a"], cutoff=3)
        second = evaluate_ranking(
            make_case("query-2", "second query", (("answer", 1),)),
            ["answer"],
            cutoff=3,
        )

        summary = summarize_metrics([first, second])

        self.assertEqual(summary.cutoff, 3)
        self.assertEqual(summary.query_count, 2)
        self.assertAlmostEqual(
            summary.mean_precision_at_k,
            (first.precision_at_k + second.precision_at_k) / 2,
        )
        self.assertAlmostEqual(
            summary.mean_recall_at_k,
            (first.recall_at_k + second.recall_at_k) / 2,
        )
        self.assertAlmostEqual(summary.mean_reciprocal_rank_at_k, 0.75)
        self.assertAlmostEqual(
            summary.mean_ndcg_at_k,
            (first.ndcg_at_k + second.ndcg_at_k) / 2,
        )

    def test_invalid_judgments_and_cases_are_rejected(self) -> None:
        invalid_judgments = [
            lambda: RelevanceJudgment("", 1),
            lambda: RelevanceJudgment("item", -1),
            lambda: RelevanceJudgment("item", True),
        ]
        for invalid_judgment in invalid_judgments:
            with self.subTest(judgment=invalid_judgment):
                with self.assertRaises(ValueError):
                    invalid_judgment()

        with self.assertRaisesRegex(ValueError, "relevance judgments"):
            EvaluationCase("case", "query", ())
        with self.assertRaisesRegex(ValueError, "duplicate judgment"):
            make_case(grades=(("same", 1), ("same", 2)))
        with self.assertRaisesRegex(ValueError, "at least one relevant"):
            make_case(grades=(("irrelevant", 0),))

    def test_invalid_rankings_and_summaries_are_rejected(self) -> None:
        case = make_case()
        invalid_calls = [
            lambda: evaluate_ranking(case, ["a"], cutoff=0),
            lambda: evaluate_ranking(case, "a"),
            lambda: evaluate_ranking(case, ["a", "a"]),
            lambda: evaluate_ranking(case, [""]),
            lambda: summarize_metrics([]),
        ]
        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises((TypeError, ValueError)):
                    invalid_call()

        cutoff_one = evaluate_ranking(case, ["a"], cutoff=1)
        cutoff_two = evaluate_ranking(case, ["a"], cutoff=2)
        with self.assertRaisesRegex(ValueError, "same cutoff"):
            summarize_metrics([cutoff_one, cutoff_two])


if __name__ == "__main__":
    unittest.main()
