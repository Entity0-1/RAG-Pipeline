"""Regression tests for the repository's fictional demonstration corpus."""

import tempfile
import unittest
from pathlib import Path

from grounded_search.pipeline import build_corpus, search_corpus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DOCUMENTS = PROJECT_ROOT / "examples" / "sample_documents"


class ExampleCorpusTests(unittest.TestCase):
    def test_profile_query_prefers_profile_experience(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "example.json"
            build_corpus(EXAMPLE_DOCUMENTS, index_path)

            results = search_corpus("Python deployment pipeline", index_path)

        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].chunk.source, "fictional_profile.md")
        self.assertEqual(results[0].chunk.location, "section: Experience")

    def test_operations_query_prefers_runbook(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "example.json"
            build_corpus(EXAMPLE_DOCUMENTS, index_path)

            results = search_corpus("incident roll back PostgreSQL", index_path)

        self.assertGreater(len(results), 0)
        self.assertEqual(results[0].chunk.source, "project_runbook.txt")


if __name__ == "__main__":
    unittest.main()
