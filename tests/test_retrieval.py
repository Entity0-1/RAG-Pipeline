"""Tests for TF-IDF, BM25, and combined search ranking."""

import math
import unittest

from grounded_search.indexing import build_index
from grounded_search.models import Chunk
from grounded_search.retrieval import bm25_scores, keyword_scores, search, tfidf_scores


def make_chunk(chunk_id: str, source: str, text: str) -> Chunk:
    word_count = len(text.split())
    return Chunk(
        chunk_id=chunk_id,
        source=source,
        location="document",
        text=text,
        chunk_index=0,
        word_start=0,
        word_end=word_count,
    )


class RetrievalTests(unittest.TestCase):
    def test_keyword_scores_measure_unique_query_term_coverage(self) -> None:
        index = build_index(
            [
                make_chunk("two_terms", "two.txt", "Python Python API"),
                make_chunk("one_term", "one.txt", "Python SQL"),
            ]
        )

        scores = keyword_scores(index, "python python API missing")

        self.assertAlmostEqual(scores[0], 2 / 3)
        self.assertAlmostEqual(scores[1], 1 / 3)

    def test_tfidf_cosine_matches_a_hand_calculated_example(self) -> None:
        index = build_index(
            [
                make_chunk("chunk_1", "one.txt", "rare common"),
                make_chunk("chunk_2", "two.txt", "common common"),
            ]
        )

        scores = tfidf_scores(index, "rare")

        rare_idf = math.log(3 / 2) + 1
        expected = rare_idf / math.sqrt(rare_idf**2 + 1)
        self.assertAlmostEqual(scores[0], expected)
        self.assertEqual(scores[1], 0.0)

    def test_bm25_matches_a_hand_calculated_example(self) -> None:
        index = build_index(
            [
                make_chunk("chunk_1", "one.txt", "rare common"),
                make_chunk("chunk_2", "two.txt", "common common"),
            ]
        )

        scores = bm25_scores(index, "rare")

        self.assertAlmostEqual(scores[0], math.log(2))
        self.assertEqual(scores[1], 0.0)

    def test_combined_search_ranks_and_cites_relevant_chunks(self) -> None:
        index = build_index(
            [
                make_chunk("backend", "backend.md", "Python Flask backend API"),
                make_chunk("frontend", "frontend.md", "React TypeScript frontend interface"),
                make_chunk("data", "data.md", "Python pandas data analysis"),
            ]
        )

        results = search(index, "API Python backend API", limit=3)

        self.assertEqual([result.chunk.chunk_id for result in results], ["backend", "data"])
        self.assertEqual([result.rank for result in results], [1, 2])
        self.assertEqual(results[0].score, 1.0)
        self.assertGreater(results[0].tfidf_score, results[1].tfidf_score)
        self.assertGreater(results[0].bm25_score, results[1].bm25_score)
        self.assertEqual(results[0].matched_terms, ("api", "python", "backend"))
        self.assertEqual(results[0].citation, "backend.md (document)")

    def test_limit_and_threshold_filter_results(self) -> None:
        index = build_index(
            [
                make_chunk("best", "best.txt", "python api backend"),
                make_chunk("partial", "partial.txt", "python testing tools"),
            ]
        )

        self.assertEqual(len(search(index, "python backend", limit=1)), 1)
        self.assertEqual(
            [result.chunk.chunk_id for result in search(index, "python backend", min_score=0.99)],
            ["best"],
        )

    def test_unknown_vocabulary_returns_no_evidence(self) -> None:
        index = build_index([make_chunk("known", "known.txt", "python service")])

        self.assertEqual(search(index, "cobol mainframe"), [])
        self.assertEqual(keyword_scores(index, "cobol"), (0.0,))
        self.assertEqual(tfidf_scores(index, "cobol"), (0.0,))
        self.assertEqual(bm25_scores(index, "cobol"), (0.0,))

    def test_invalid_search_parameters_are_rejected(self) -> None:
        index = build_index([make_chunk("known", "known.txt", "python service")])
        invalid_calls = [
            lambda: search(index, "---"),
            lambda: keyword_scores(index, "---"),
            lambda: search(index, "python", limit=0),
            lambda: search(index, "python", min_score=1.1),
            lambda: search(index, "python", tfidf_weight=0, bm25_weight=0),
            lambda: search(index, "python", tfidf_weight=-1),
            lambda: search(index, "python", bm25_k1=0),
            lambda: search(index, "python", bm25_b=1.1),
        ]

        for invalid_call in invalid_calls:
            with self.subTest(call=invalid_call):
                with self.assertRaises((TypeError, ValueError)):
                    invalid_call()


if __name__ == "__main__":
    unittest.main()
