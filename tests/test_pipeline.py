"""End-to-end tests for corpus building, inspection, and search."""

import tempfile
import unittest
from pathlib import Path

from grounded_search.pipeline import build_corpus, inspect_corpus, search_corpus


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.root = Path(temporary_directory.name)
        self.documents = self.root / "documents"
        self.index_path = self.root / "index" / "corpus.json"
        (self.documents / "projects").mkdir(parents=True)

        (self.documents / "profile.md").write_text(
            "# Experience\nBuilt Python API services.\n\n"
            "## Skills\nPython SQL Docker",
            encoding="utf-8",
        )
        (self.documents / "projects" / "frontend.txt").write_text(
            "React TypeScript interfaces",
            encoding="utf-8",
        )

    def test_build_inspect_and_search_round_trip(self) -> None:
        report = build_corpus(
            self.documents,
            self.index_path,
            max_words=10,
            overlap_words=2,
        )

        self.assertEqual(report.document_count, 2)
        self.assertEqual(report.section_count, 3)
        self.assertEqual(report.chunk_count, 3)
        self.assertGreater(report.vocabulary_size, 0)
        self.assertEqual(report.index_path, self.index_path)
        self.assertTrue(self.index_path.is_file())

        summary = inspect_corpus(self.index_path)
        self.assertEqual(summary.source_count, 2)
        self.assertEqual(summary.chunk_count, 3)
        self.assertEqual(
            summary.sources,
            ("profile.md", "projects/frontend.txt"),
        )

        results = search_corpus("Python API", self.index_path)
        self.assertEqual(results[0].chunk.source, "profile.md")
        self.assertEqual(results[0].chunk.location, "section: Experience")
        self.assertIn("Built Python API services.", results[0].chunk.text)

    def test_empty_document_directory_is_rejected(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()

        with self.assertRaisesRegex(ValueError, "No supported documents"):
            build_corpus(empty, self.index_path)

    def test_non_recursive_build_ignores_nested_documents(self) -> None:
        (self.documents / "profile.md").unlink()

        with self.assertRaisesRegex(ValueError, "No supported documents"):
            build_corpus(self.documents, self.index_path, recursive=False)


if __name__ == "__main__":
    unittest.main()
